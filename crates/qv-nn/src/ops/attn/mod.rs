//! Multi-head self-attention with RoPE over a packed batch. `qkv` rows×3d hold q, k and v side by
//! side, head h at columns h·dh.. of each (Burn's reshape [t, 3, h, dh]); the context comes out
//! rows×d in the same head order. Each query attends to one contiguous key range of its own
//! segment (`Mask`), so cost is O(rows·span), not O(T²). Saves rotated q, k and the probabilities.

mod bwd;
mod fast;
#[cfg(test)]
mod tests;

use super::par::{Out, blocks, sum};
use super::rope::Rope;
use super::{Cx, Seg};
use crate::real::Real;

/// Which keys a query at segment position q sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mask {
    /// Keys in [q − left, q + right]: frame-synchronous with `right` frames of lookahead.
    Band { left: usize, right: usize },
    /// The query's chunk of `size` frames and `left` chunks before it (G-B's streaming mask).
    Chunk { size: usize, left: usize },
}

impl Mask {
    pub const FULL: Mask = Mask::Band { left: usize::MAX, right: usize::MAX };

    /// The key range [lo, hi) of query `q` in a segment of `len`.
    #[inline]
    pub fn keys(&self, q: usize, len: usize) -> (usize, usize) {
        match *self {
            Mask::Band { left, right } => (q.saturating_sub(left), q.saturating_add(right).saturating_add(1).min(len)),
            Mask::Chunk { size, left } => {
                let c = q / size;
                (c.saturating_sub(left) * size, ((c + 1) * size).min(len))
            }
        }
    }

    /// Most keys any query of a segment up to `max_len` sees.
    pub fn span(&self, max_len: usize) -> usize {
        let s = match *self {
            Mask::Band { left, right } => left.saturating_add(right).saturating_add(1),
            Mask::Chunk { size, left } => (left + 1).saturating_mul(size),
        };
        s.min(max_len)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Attn {
    pub d: usize,
    pub heads: usize,
    pub mask: Mask,
}

/// What the backward needs: rotated q and k (rows×d) and each (row, head)'s probabilities over its
/// key range, `span` slots from the range's start.
#[derive(Clone, Debug, Default)]
pub struct Saved<T> {
    pub q: Vec<T>,
    pub k: Vec<T>,
    pub p: Vec<T>,
    pub span: usize,
}

impl Attn {
    pub fn dh(&self) -> usize {
        self.d / self.heads
    }

    fn inv_scale(&self) -> f64 {
        (self.dh() as f64).sqrt()
    }

    /// Rotates q and k of every row into `s.q`, `s.k`, by its position in its segment.
    fn rotate<T: Real>(&self, cx: &Cx, qkv: &[T], segs: &[Seg], rope: &Rope<T>, s: &mut Saved<T>) {
        let (d, dh) = (self.d, self.dh());
        let max = segs.iter().map(|g| g.len).max().unwrap_or(0);
        assert!(rope.dh == dh && rope.max_pos() >= max, "rope table of {} positions, dh {}, for segments up to {max}, dh {dh}", rope.max_pos(), rope.dh);
        let (qo, ko) = (Out::new(&mut s.q), Out::new(&mut s.k));
        for g in segs {
            blocks(cx, g.len, 64, &|lo, hi| {
                for i in lo..hi {
                    let r = g.start + i;
                    // SAFETY: each row is written by one task.
                    let (q, k) = unsafe { (qo.slice(r * d, d), ko.slice(r * d, d)) };
                    let x = &qkv[r * 3 * d..][..2 * d];
                    for h in 0..self.heads {
                        rope.apply(i, &x[h * dh..][..dh], &mut q[h * dh..][..dh], false);
                        rope.apply(i, &x[d + h * dh..][..dh], &mut k[h * dh..][..dh], false);
                    }
                }
            });
        }
    }

    /// `qkv` rows×3d → `out` rows×d; fills `s` for the backward.
    pub fn fwd<T: Real>(&self, cx: &Cx, qkv: &[T], segs: &[Seg], rope: &Rope<T>, out: &mut [T], s: &mut Saved<T>) {
        crate::ops::assert_disjoint(segs);
        let (d, dh, heads) = (self.d, self.dh(), self.heads);
        let rows = qkv.len() / (3 * d);
        let span = self.mask.span(segs.iter().map(|g| g.len).max().unwrap_or(0));
        s.span = span;
        s.q.resize(rows * d, T::ZERO);
        s.k.resize(rows * d, T::ZERO);
        s.p.resize(rows * heads * span, T::ZERO);
        self.rotate(cx, qkv, segs, rope, s);
        let (q, k, sq) = (&s.q, &s.k, T::of(self.inv_scale()));
        let (oo, po) = (Out::new(out), Out::new(&mut s.p));
        let fast = fast::ok::<T>(dh);
        cx.run(segs.len() * heads, &|task| {
            let (g, h) = (segs[task / heads], task % heads);
            let kt = transposed(k, d, h * dh, dh, g);
            let mut i = 0;
            while i < g.len {
                if fast {
                    let done = self.fwd_block(g, h, i, q, &kt, qkv, span, oo, po);
                    if done > 0 {
                        i += done;
                        continue;
                    }
                }
                let r = g.start + i;
                let (lo, hi) = self.mask.keys(i, g.len);
                // SAFETY: (row, head) pieces belong to this task alone.
                let (o, p) = unsafe { (oo.slice(r * d + h * dh, dh), po.slice((r * heads + h) * span, span)) };
                scores(&q[r * d + h * dh..][..dh], &kt, g.len, lo, hi, p);
                softmax(p, hi - lo, sq);
                o.fill(T::ZERO);
                for (&pj, j) in p.iter().zip(lo..hi) {
                    super::par::axpy(pj, &qkv[(g.start + j) * 3 * d + 2 * d + h * dh..][..dh], o);
                }
                i += 1;
            }
        });
    }

    /// Up to four queries from `i0` through the fast products; 0 if their keys are too wide.
    #[allow(clippy::too_many_arguments)]
    fn fwd_block<T: Real>(&self, g: Seg, h: usize, i0: usize, q: &[T], kt: &[T], qkv: &[T], span: usize, oo: Out<T>, po: Out<T>) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            use fast::{KEYS, QB};
            let (d, dh, heads, sq) = (self.d, self.dh(), self.heads, T::of(self.inv_scale()));
            let n = QB.min(g.len - i0);
            let ix = |b: usize| i0 + b.min(n - 1);
            let rng: [(usize, usize); QB] = std::array::from_fn(|b| self.mask.keys(ix(b), g.len));
            let (l, u) = (rng[0].0, rng[QB - 1].1 - rng[0].0);
            if u > KEYS {
                return 0;
            }
            let mut sc = [[0f32; KEYS]; QB];
            let qp = std::array::from_fn(|b| q[(g.start + ix(b)) * d + h * dh..].as_ptr().cast::<f32>());
            // SAFETY: fast::ok checked T = f32, dh and AVX-512; kt is dh rows of g.len.
            unsafe { fast::scores(qp, kt.as_ptr().cast(), g.len, l, u, &mut sc) };
            let mut pp = [std::ptr::null::<f32>(); QB];
            let mut op = [std::ptr::null_mut::<f32>(); QB];
            for b in 0..n {
                let (r, (lo, hi)) = (g.start + i0 + b, rng[b]);
                // SAFETY: (row, head) pieces belong to this task alone.
                let (o, p) = unsafe { (oo.slice(r * d + h * dh, dh), po.slice((r * heads + h) * span, span)) };
                for (p, &s) in p.iter_mut().zip(&sc[b][lo - l..hi - l]) {
                    *p = T::of(s as f64);
                }
                softmax(p, hi - lo, sq);
                (pp[b], op[b]) = (p.as_ptr().cast(), o.as_mut_ptr().cast());
            }
            let (lo, hi) = (rng.map(|r| r.0), rng.map(|r| r.1));
            let v = |j: usize| qkv[(g.start + j) * 3 * d + 2 * d + h * dh..].as_ptr().cast::<f32>();
            // SAFETY: as above; every key row of the ranges lies in the segment.
            unsafe { fast::x86::pv(n, pp, lo, hi, &v, op) };
            n
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (g, h, i0, q, kt, qkv, span, oo, po);
            0
        }
    }
}

/// Max-subtracted softmax of the first n scaled scores; zeros past them.
fn softmax<T: Real>(p: &mut [T], n: usize, sq: T) {
    let max = p[..n].iter().fold(T::of(f64::NEG_INFINITY), |m, &v| m.max(v / sq));
    p[..n].iter_mut().for_each(|v| *v = (*v / sq - max).exp());
    let inv = T::ONE / sum(&p[..n]);
    p[..n].iter_mut().for_each(|v| *v *= inv);
    p[n..].fill(T::ZERO);
}

/// Columns off..off+dh of segment `g`'s rows of a rows×ld matrix, transposed to dh×len.
fn transposed<T: Real>(x: &[T], ld: usize, off: usize, dh: usize, g: Seg) -> Vec<T> {
    let mut t = vec![T::ZERO; dh * g.len];
    for i in 0..g.len {
        for (c, &v) in x[(g.start + i) * ld + off..][..dh].iter().enumerate() {
            t[c * g.len + i] = v;
        }
    }
    t
}

/// out[j − lo] = Σ_c a[c]·bt[c][j] for keys lo..hi of a dh×len transposed matrix: one ascending-c
/// chain per key, vectorised across keys.
#[inline]
fn scores<T: Real>(a: &[T], bt: &[T], len: usize, lo: usize, hi: usize, out: &mut [T]) {
    let out = &mut out[..hi - lo];
    out.fill(T::ZERO);
    for (c, &ac) in a.iter().enumerate() {
        for (o, &b) in out.iter_mut().zip(&bt[c * len + lo..c * len + hi]) {
            *o = ac.fma(b, *o);
        }
    }
}
