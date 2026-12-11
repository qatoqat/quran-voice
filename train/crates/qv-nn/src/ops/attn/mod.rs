//! Multi-head self-attention with RoPE over a packed batch. `qkv` rows×3d hold q, k and v side by
//! side, head h at columns h·dh.. of each (Burn's reshape [t, 3, h, dh]); the context comes out
//! rows×d in the same head order. Each query attends to one contiguous key range of its own
//! segment (`Mask`), so cost is O(rows·span), not O(T²). Saves rotated q, k and the probabilities.

mod bwd;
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
        cx.run(segs.len() * heads, &|task| {
            let (g, h) = (segs[task / heads], task % heads);
            let kt = transposed(k, d, h * dh, dh, g);
            for i in 0..g.len {
                let r = g.start + i;
                let (lo, hi) = self.mask.keys(i, g.len);
                // SAFETY: (row, head) pieces belong to this task alone.
                let (o, p) = unsafe { (oo.slice(r * d + h * dh, dh), po.slice((r * heads + h) * span, span)) };
                let n = hi - lo;
                scores(&q[r * d + h * dh..][..dh], &kt, g.len, lo, hi, p);
                let max = p[..n].iter().fold(T::of(f64::NEG_INFINITY), |m, &v| m.max(v / sq));
                p[..n].iter_mut().for_each(|v| *v = (*v / sq - max).exp());
                let inv = T::ONE / sum(&p[..n]);
                p[..n].iter_mut().for_each(|v| *v *= inv);
                p[n..].fill(T::ZERO);
                o.fill(T::ZERO);
                for (&pj, j) in p.iter().zip(lo..hi) {
                    super::par::axpy(pj, &qkv[(g.start + j) * 3 * d + 2 * d + h * dh..][..dh], o);
                }
            }
        });
    }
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
