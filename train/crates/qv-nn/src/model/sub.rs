//! Layers over the flat parameter arena: Linear and LayerNorm by their ranges, dropout that is
//! skipped at p = 0, and persistent buffers that grow but are never reallocated per step.

use super::layout::{Lin, Ln};
use crate::ops::act::Dropout;
use crate::ops::{Cx, linear, norm};
use crate::real::Real;
use std::ops::Range;

/// `v` resized to `n`; contents unspecified (every caller overwrites it).
pub(crate) fn fit<T: Real>(v: &mut Vec<T>, n: usize) -> &mut [T] {
    v.resize(n, T::ZERO);
    &mut v[..n]
}

pub(crate) fn zeroed<T: Real>(v: &mut Vec<T>, n: usize) -> &mut [T] {
    let s = fit(v, n);
    s.fill(T::ZERO);
    s
}

/// Two disjoint ranges of `g` mutably at once.
pub(crate) fn two<'a, T>(g: &'a mut [T], a: &Range<usize>, b: &Range<usize>) -> (&'a mut [T], &'a mut [T]) {
    assert!(a.end <= b.start, "ranges {a:?} and {b:?} out of order");
    let (lo, hi) = g.split_at_mut(b.start);
    (&mut lo[a.clone()], &mut hi[..b.len()])
}

impl Lin {
    pub(crate) fn fwd<T: Real>(&self, cx: &Cx, p: &[T], x: &[T], y: &mut [T]) {
        linear::fwd(cx, x, self.k, &p[self.w.clone()], Some(&p[self.b.clone()]), y);
    }

    /// Adds dW, db and (when wanted) dx.
    pub(crate) fn bwd<T: Real>(&self, cx: &Cx, p: &[T], g: &mut [T], x: &[T], dy: &[T], dx: Option<&mut [T]>) {
        let (dw, db) = two(g, &self.w, &self.b);
        linear::bwd(cx, x, self.k, &p[self.w.clone()], dy, dx, dw, Some(db));
    }
}

/// A LayerNorm's output and the statistics its backward needs.
#[derive(Default)]
pub struct NormS<T> {
    pub y: Vec<T>,
    pub mean: Vec<T>,
    pub rstd: Vec<T>,
}

impl Ln {
    pub(crate) fn fwd<T: Real>(&self, cx: &Cx, p: &[T], x: &[T], s: &mut NormS<T>) {
        let d = self.g.len();
        let rows = x.len() / d;
        let (y, mean, rstd) = (fit(&mut s.y, rows * d), fit(&mut s.mean, rows), fit(&mut s.rstd, rows));
        norm::fwd(cx, x, d, &p[self.g.clone()], &p[self.b.clone()], y, mean, rstd);
    }

    /// Adds dx, dγ and dβ.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bwd<T: Real>(&self, cx: &Cx, p: &[T], g: &mut [T], x: &[T], s: &NormS<T>, dy: &[T], dx: &mut [T]) {
        let d = self.g.len();
        let (dg, db) = two(g, &self.g, &self.b);
        norm::bwd(cx, x, d, &p[self.g.clone()], &s.mean, &s.rstd, dy, dx, dg, db);
    }
}

/// Dropout of one training step: `seed` draws the masks, each site (block × place) its own.
#[derive(Clone, Copy, Debug)]
pub struct Drop {
    pub p: f64,
    pub seed: u64,
}

impl Drop {
    pub const OFF: Drop = Drop { p: 0.0, seed: 0 };

    /// In place, forward or backward alike.
    pub(crate) fn apply<T: Real>(&self, cx: &Cx, site: u64, width: usize, x: &mut [T]) {
        if self.p > 0.0 {
            Dropout { p: self.p, seed: self.seed, site }.in_place(cx, 0, width, x);
        }
    }
}
