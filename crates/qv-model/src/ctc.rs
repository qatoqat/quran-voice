//! CTC forward-backward in plain Rust, with an optional delay penalty.
//!
//! Each alignment π is weighted by exp(-λ · Σ_u t_u(π)), where t_u is the frame at which unit u is
//! first emitted (Yao et al. 2023, "Delay-penalized CTC implemented based on finite state
//! transducer"). Among alignments the model finds almost equally likely, the earlier one is the
//! target, so spikes move towards each unit's onset. λ = 0 is ordinary CTC.
//!
//! The gradient of the loss with respect to the log-probabilities is minus the state occupancy γ,
//! so training uses the surrogate `-(γ · logp).sum()` with γ held constant.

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

/// `lp`: log-probs [t, c] of one utterance (row-major), blank = 0. Adds the occupancies to
/// `gamma` ([t, c], scaled by `scale`) and returns the negative log-likelihood of the weighted
/// alignment sum (penalty centred on the middle frame), or `None` if no alignment exists.
pub fn occupancies(lp: &[f32], t: usize, c: usize, target: &[u8], lambda: f64, scale: f32, gamma: Option<&mut [f32]>) -> Option<f64> {
    let mid = (t as f64 - 1.0) / 2.0;
    occupancies_with(lp, t, c, target, &|f, _| lambda * (mid - f as f64), scale, gamma)
}

/// Bounded variant: unit u emitted at frame f earns λ · clamp(onset_u − f, −window, window), where
/// `onsets` are reference emission frames (the model's own best alignment). Emitting a little
/// earlier than now is rewarded; emitting much earlier earns nothing more, so the degenerate
/// "emit everything at the start" solution of the unbounded penalty has no pull.
pub fn occupancies_bounded(lp: &[f32], t: usize, c: usize, target: &[u8], onsets: &[usize], lambda: f64, window: f64, scale: f32, gamma: Option<&mut [f32]>) -> Option<f64> {
    occupancies_with(lp, t, c, target, &|f, u| lambda * (onsets[u] as f64 - f as f64).clamp(-window, window), scale, gamma)
}

/// First frame of each target unit on the best CTC alignment.
pub fn viterbi_onsets(lp: &[f32], t: usize, c: usize, target: &[u8]) -> Option<Vec<usize>> {
    let l = target.len();
    let s_n = 2 * l + 1;
    if t == 0 || l == 0 {
        return None;
    }
    let unit = |s: usize| if s % 2 == 1 { target[s / 2] as usize } else { 0 };
    let skip = |s: usize| s % 2 == 1 && s >= 3 && target[s / 2] != target[s / 2 - 1];
    let ninf = f32::NEG_INFINITY;
    let mut score = vec![ninf; s_n];
    let mut next = vec![ninf; s_n];
    let mut back = vec![0u8; t * s_n];
    score[0] = lp[0];
    score[1] = lp[unit(1)];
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
            next[s] = best + row[unit(s)];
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
pub fn occupancies_with(lp: &[f32], t: usize, c: usize, target: &[u8], pen: &dyn Fn(usize, usize) -> f64, scale: f32, gamma: Option<&mut [f32]>) -> Option<f64> {
    let l = target.len();
    let s_n = 2 * l + 1;
    if t == 0 || l == 0 {
        return None;
    }
    let unit = |s: usize| if s % 2 == 1 { target[s / 2] as usize } else { 0 };
    let skip = |s: usize| s % 2 == 1 && s >= 3 && target[s / 2] != target[s / 2 - 1];
    let pen = |f: usize, s: usize| if s % 2 == 1 { pen(f, s / 2) } else { 0.0 };
    let ninf = f64::NEG_INFINITY;
    let mut alpha = vec![ninf; t * s_n];
    alpha[0] = lp[0] as f64;
    alpha[1] = lp[unit(1)] as f64 + pen(0, 1);
    for f in 1..t {
        let (prev, cur) = alpha[(f - 1) * s_n..(f + 1) * s_n].split_at_mut(s_n);
        let row = &lp[f * c..(f + 1) * c];
        // States reachable at frame f and still able to finish.
        let lo = s_n.saturating_sub(2 * (t - f));
        let hi = (2 * f + 2).min(s_n);
        for s in lo..hi {
            let mut enter = ninf;
            if s >= 1 {
                enter = prev[s - 1];
            }
            if skip(s) {
                enter = lse(enter, prev[s - 2]);
            }
            cur[s] = lse(prev[s], enter + pen(f, s)) + row[unit(s)] as f64;
        }
    }
    let last = &alpha[(t - 1) * s_n..];
    let log_z = lse(last[s_n - 1], if s_n >= 2 { last[s_n - 2] } else { ninf });
    if !log_z.is_finite() {
        return None;
    }
    let Some(gamma) = gamma else { return Some(-log_z) };
    let mut beta = vec![ninf; s_n];
    let mut next = vec![ninf; s_n];
    next[s_n - 1] = 0.0;
    if s_n >= 2 {
        next[s_n - 2] = 0.0;
    }
    for f in (0..t).rev() {
        if f + 1 < t {
            let row = &lp[(f + 1) * c..(f + 2) * c];
            for s in 0..s_n {
                let mut b = next[s] + row[unit(s)] as f64;
                if s + 1 < s_n {
                    b = lse(b, next[s + 1] + row[unit(s + 1)] as f64 + pen(f + 1, s + 1));
                }
                if s + 2 < s_n && skip(s + 2) {
                    b = lse(b, next[s + 2] + row[unit(s + 2)] as f64 + pen(f + 1, s + 2));
                }
                beta[s] = b;
            }
            std::mem::swap(&mut beta, &mut next);
        }
        let a = &alpha[f * s_n..(f + 1) * s_n];
        let g = &mut gamma[f * c..(f + 1) * c];
        for s in 0..s_n {
            let v = a[s] + next[s] - log_z;
            if v > -30.0 {
                g[unit(s)] += scale * v.exp() as f32;
            }
        }
    }
    Some(-log_z)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_softmax_rows(z: &[f32], c: usize) -> Vec<f32> {
        z.chunks(c).flat_map(|r| {
            let m = r.iter().cloned().fold(f32::MIN, f32::max);
            let n = m + r.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
            r.iter().map(move |v| v - n).collect::<Vec<_>>()
        }).collect()
    }

    /// Brute force over all alignments of a tiny problem.
    fn brute(lp: &[f32], t: usize, c: usize, target: &[u8], lambda: f64) -> f64 {
        let mid = (t as f64 - 1.0) / 2.0;
        let mut total = 0f64;
        let mut path = vec![0usize; t];
        loop {
            let mut collapsed = Vec::new();
            let mut w = 0f64;
            let mut prev = 0;
            for (f, &k) in path.iter().enumerate() {
                if k != 0 && k != prev {
                    collapsed.push(k as u8);
                    w += lambda * (mid - f as f64);
                }
                prev = k;
                w += lp[f * c + k] as f64;
            }
            if collapsed == target {
                total += w.exp();
            }
            let mut i = 0;
            loop {
                if i == t {
                    return -total.ln();
                }
                path[i] += 1;
                if path[i] < c {
                    break;
                }
                path[i] = 0;
                i += 1;
            }
        }
    }

    #[test]
    fn viterbi_and_bounded() {
        // Spikes for units 1, 2 at frames 2 and 4.
        let (t, c) = (6, 3);
        let mut lp = vec![-5f32; t * c];
        for f in 0..t {
            lp[f * c + match f { 2 => 1, 4 => 2, _ => 0 }] = -0.01;
        }
        let on = viterbi_onsets(&lp, t, c, &[1, 2]).unwrap();
        assert_eq!(on, vec![2, 4]);
        let mut g0 = vec![0f32; t * c];
        let mut g1 = vec![0f32; t * c];
        occupancies_bounded(&lp, t, c, &[1, 2], &on, 0.0, 2.0, 1.0, Some(&mut g0)).unwrap();
        occupancies_bounded(&lp, t, c, &[1, 2], &on, 1.0, 2.0, 1.0, Some(&mut g1)).unwrap();
        // The penalty moves occupancy of unit 1 towards frame 1, away from frame 3.
        assert!(g1[c + 1] > g0[c + 1] && g1[3 * c + 1] <= g0[3 * c + 1]);
    }

    #[test]
    fn matches_brute_force_and_gradient() {
        let (t, c) = (6, 4);
        let z: Vec<f32> = (0..t * c).map(|i| ((i * 7919) % 13) as f32 / 7.0 - 0.8).collect();
        for target in [vec![1u8, 2], vec![2, 2, 1], vec![3]] {
            for lambda in [0.0, 0.3] {
                let lp = log_softmax_rows(&z, c);
                let mut g = vec![0f32; t * c];
                let nll = occupancies(&lp, t, c, &target, lambda, 1.0, Some(&mut g)).unwrap();
                assert!((nll - brute(&lp, t, c, &target, lambda)).abs() < 1e-5, "nll {nll}");
                for f in 0..t {
                    assert!((g[f * c..(f + 1) * c].iter().sum::<f32>() - 1.0).abs() < 1e-4);
                }
                // d nll / d lp[i] = -gamma[i], with lp treated as free variables.
                for i in 0..t * c {
                    let mut p = lp.clone();
                    p[i] += 1e-2;
                    let mut m = lp.clone();
                    m[i] -= 1e-2;
                    let num = (brute(&p, t, c, &target, lambda) - brute(&m, t, c, &target, lambda)) / 2e-2;
                    assert!((num + g[i] as f64).abs() < 2e-3, "i {i}: numeric {num} gamma {}", g[i]);
                }
            }
        }
    }
}
