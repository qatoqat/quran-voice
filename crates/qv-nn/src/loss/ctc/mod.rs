//! CTC forward-backward in f64, ported from qv-model's ctc.rs: optional delay penalty, losses that
//! start after an unlabelled prefix and free edges (`Edges`).
//!
//! Each alignment π is weighted by exp(−λ·Σᵤ tᵤ(π)), tᵤ the frame unit u is first emitted at (Yao
//! et al. 2023, delay-penalized CTC); λ = 0 is ordinary CTC. dNLL/d(lp) = −γ, the state occupancy.

mod batch;
#[cfg(test)]
mod tests;

pub use batch::{CtcItem, ctc};

use crate::real::Real;

fn lse(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// What an alignment may leave unlabelled. Frames before `from` carry no loss: a prefix the model
/// only hears as context. With `free`, a lead state before the first unit and a trail state after
/// the last (log-emission 0, self-loop, no occupancy) take any number of frames at no cost, so
/// speech outside the labelled ayah is not trained to blank.
#[derive(Clone, Copy, Debug, Default)]
pub struct Edges {
    pub from: usize,
    pub free: bool,
}

/// `lp`: log-probs [t, c] of one utterance, blank = 0. Adds `scale`·γ of frames `from..t` to
/// `gamma` (rows from..t only: `gamma` starts at row `from`) and returns the NLL of the weighted
/// alignment sum (penalty centred on the middle aligned frame), or `None` if no alignment exists.
#[allow(clippy::too_many_arguments)]
pub fn occupancies<T: Real>(lp: &[T], t: usize, c: usize, target: &[u8], lambda: f64, scale: f64, gamma: Option<&mut [T]>, edges: Edges) -> Option<f64> {
    let mid = (t as f64 - 1.0 + edges.from as f64) / 2.0;
    occupancies_with(lp, t, c, target, &|f, _| lambda * (mid - f as f64), scale, gamma, edges)
}

/// Bounded variant: unit u emitted at frame f earns λ·clamp(onset_u − f, −window, window).
#[allow(clippy::too_many_arguments)]
pub fn occupancies_bounded<T: Real>(lp: &[T], t: usize, c: usize, target: &[u8], onsets: &[usize], lambda: f64, window: f64, scale: f64, gamma: Option<&mut [T]>, edges: Edges) -> Option<f64> {
    occupancies_with(lp, t, c, target, &|f, u| lambda * (onsets[u] as f64 - f as f64).clamp(-window, window), scale, gamma, edges)
}

/// First frame of each target unit on the best CTC alignment.
pub fn viterbi_onsets<T: Real>(lp: &[T], t: usize, c: usize, target: &[u8]) -> Option<Vec<usize>> {
    let l = target.len();
    let s_n = 2 * l + 1;
    if t == 0 || l == 0 {
        return None;
    }
    let unit = |s: usize| if s % 2 == 1 { target[s / 2] as usize } else { 0 };
    let skip = |s: usize| s % 2 == 1 && s >= 3 && target[s / 2] != target[s / 2 - 1];
    let ninf = f64::NEG_INFINITY;
    let (mut score, mut next) = (vec![ninf; s_n], vec![ninf; s_n]);
    let mut back = vec![0u8; t * s_n];
    score[0] = lp[0].f64();
    score[1] = lp[unit(1)].f64();
    for f in 1..t {
        let row = &lp[f * c..(f + 1) * c];
        for s in 0..s_n {
            let (mut best, mut from) = (score[s], 0u8);
            if s >= 1 && score[s - 1] > best {
                (best, from) = (score[s - 1], 1);
            }
            if skip(s) && score[s - 2] > best {
                (best, from) = (score[s - 2], 2);
            }
            next[s] = best + row[unit(s)].f64();
            back[f * s_n + s] = from;
        }
        std::mem::swap(&mut score, &mut next);
    }
    let mut s = if s_n >= 2 && score[s_n - 2] > score[s_n - 1] { s_n - 2 } else { s_n - 1 };
    if score[s] == ninf {
        return None;
    }
    let mut onsets = vec![0usize; l];
    for f in (0..t).rev() {
        if s % 2 == 1 {
            onsets[s / 2] = f;
        }
        s -= back[f * s_n + s] as usize;
    }
    Some(onsets)
}

/// As `occupancies`, with an arbitrary reward `pen(frame, unit index)` on first emissions.
#[allow(clippy::too_many_arguments)]
pub fn occupancies_with<T: Real>(lp: &[T], t: usize, c: usize, target: &[u8], pen: &dyn Fn(usize, usize) -> f64, scale: f64, gamma: Option<&mut [T]>, edges: Edges) -> Option<f64> {
    let l = target.len();
    let s_n = 2 * l + 1;
    let f0 = edges.from;
    if t <= f0 || l == 0 {
        return None;
    }
    let n = t - f0;
    let unit = |s: usize| if s % 2 == 1 { target[s / 2] as usize } else { 0 };
    let skip = |s: usize| s % 2 == 1 && s >= 3 && target[s / 2] != target[s / 2 - 1];
    let pen = |f: usize, s: usize| if s % 2 == 1 { pen(f, s / 2) } else { 0.0 };
    let em = |f: usize, s: usize| lp[f * c + unit(s)].f64();
    let ninf = f64::NEG_INFINITY;
    // The free states emit with probability 1: the lead's forward weight stays 0, as does the
    // trail's backward weight. Only the trail's forward weight accumulates.
    let free = if edges.free { 0.0 } else { ninf };
    let mut trail = ninf;
    let mut alpha = vec![ninf; n * s_n];
    alpha[0] = em(f0, 0);
    alpha[1] = em(f0, 1) + pen(f0, 1);
    for k in 1..n {
        let f = f0 + k;
        let (prev, cur) = alpha[(k - 1) * s_n..(k + 1) * s_n].split_at_mut(s_n);
        // States reachable at frame f and still able to finish.
        let lo = s_n.saturating_sub(2 * (n - k));
        let hi = (2 * k + 2).min(s_n);
        for s in lo..hi {
            let mut enter = if s >= 1 { prev[s - 1] } else { ninf };
            if skip(s) {
                enter = lse(enter, prev[s - 2]);
            }
            if s <= 1 {
                enter = lse(enter, free);
            }
            cur[s] = lse(prev[s], enter + pen(f, s)) + em(f, s);
        }
        if edges.free {
            trail = lse(trail, lse(prev[s_n - 1], prev[s_n - 2]));
        }
    }
    let last = &alpha[(n - 1) * s_n..];
    let log_z = lse(lse(last[s_n - 1], if s_n >= 2 { last[s_n - 2] } else { ninf }), trail);
    if !log_z.is_finite() {
        return None;
    }
    let Some(gamma) = gamma else { return Some(-log_z) };
    let (mut beta, mut next) = (vec![ninf; s_n], vec![ninf; s_n]);
    next[s_n - 1] = 0.0;
    if s_n >= 2 {
        next[s_n - 2] = 0.0;
    }
    for k in (0..n).rev() {
        let f = f0 + k;
        if k + 1 < n {
            for s in 0..s_n {
                let mut b = next[s] + em(f + 1, s);
                if s + 1 < s_n {
                    b = lse(b, next[s + 1] + em(f + 1, s + 1) + pen(f + 1, s + 1));
                }
                if s + 2 < s_n && skip(s + 2) {
                    b = lse(b, next[s + 2] + em(f + 1, s + 2) + pen(f + 1, s + 2));
                }
                if s + 2 >= s_n {
                    b = lse(b, free);
                }
                beta[s] = b;
            }
            std::mem::swap(&mut beta, &mut next);
        }
        let a = &alpha[k * s_n..(k + 1) * s_n];
        let g = &mut gamma[k * c..(k + 1) * c];
        for s in 0..s_n {
            let v = a[s] + next[s] - log_z;
            if v > -30.0 {
                g[unit(s)] += T::of(scale * v.exp());
            }
        }
    }
    Some(-log_z)
}
