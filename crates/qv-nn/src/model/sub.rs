//! Layers over the flat parameter arena: Linear and LayerNorm by their ranges, dropout that is
//! skipped at p = 0, and persistent buffers that grow but are never reallocated per step.

use super::layout::{Lin, Ln};
use crate::ops::act::Dropout;
use crate::ops::{Cx, linear, norm};
use crate::real::Real;
use std::ops::Range;

/// A buffer that only `fit` sizes. The Vec is private, so every slot below its capacity was
/// written when the capacity grew, and growing within it needs no zero-fill.
#[derive(Default)]
pub struct Grow<T>(Vec<T>);

impl<T> Grow<T> {
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

/// For a caller that supplies the values (say a device's log-probs): the spare capacity is
/// written first, so `fit` may later grow into it.
impl<T: Real> From<Vec<T>> for Grow<T> {
    fn from(mut v: Vec<T>) -> Grow<T> {
        let n = v.len();
        v.resize(v.capacity(), T::ZERO);
        v.truncate(n);
        Grow(v)
    }
}

impl<T> std::ops::Deref for Grow<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> std::ops::DerefMut for Grow<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

/// `v` resized to `n`; contents unspecified (every caller overwrites it).
pub(crate) fn fit<T: Real>(g: &mut Grow<T>, n: usize) -> &mut [T] {
    let v = &mut g.0;
    if n > v.capacity() {
        v.clear();
        v.reserve_exact(n);
        v.resize(v.capacity(), T::ZERO);
    } else if n > v.len() {
        // SAFETY: Grow's Vec is touched only here, which initialises its whole capacity whenever
        // the capacity grows; truncate never de-initialises, and T is plain data.
        unsafe { v.set_len(n) }
    }
    v.truncate(n);
    &mut v[..n]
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

    /// x·W without the bias, for a caller that adds it in a fused pass.
    pub(crate) fn fwd_nobias<T: Real>(&self, cx: &Cx, p: &[T], x: &[T], y: &mut [T]) {
        linear::fwd(cx, x, self.k, &p[self.w.clone()], None, y);
    }

    /// Adds dW and db; writes dx (when wanted).
    pub(crate) fn bwd<T: Real>(&self, cx: &Cx, p: &[T], g: &mut [T], x: &[T], dy: &[T], dx: Option<&mut [T]>) {
        let (dw, db) = two(g, &self.w, &self.b);
        linear::bwd_set(cx, x, self.k, &p[self.w.clone()], dy, dx, dw, Some(db));
    }
}

/// A LayerNorm's output and the statistics its backward needs.
#[derive(Default)]
pub struct NormS<T> {
    pub y: Grow<T>,
    pub mean: Grow<T>,
    pub rstd: Grow<T>,
}

impl Ln {
    pub(crate) fn fwd<T: Real>(&self, cx: &Cx, p: &[T], x: &[T], s: &mut NormS<T>) {
        let d = self.g.len();
        let rows = x.len() / d;
        let (y, mean, rstd) = (fit(&mut s.y, rows * d), fit(&mut s.mean, rows), fit(&mut s.rstd, rows));
        norm::fwd(cx, x, d, &p[self.g.clone()], &p[self.b.clone()], y, mean, rstd);
    }

    /// Adds dγ and dβ; adds dx (`acc`) or writes it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bwd<T: Real>(&self, cx: &Cx, p: &[T], g: &mut [T], x: &[T], s: &NormS<T>, dy: &[T], dx: &mut [T], acc: bool) {
        let d = self.g.len();
        let (dg, db) = two(g, &self.g, &self.b);
        let f = if acc { norm::bwd } else { norm::bwd_set };
        f(cx, x, d, &p[self.g.clone()], &s.mean, &s.rstd, dy, dx, dg, db);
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

    /// The dropout of `site`, None when off.
    pub(crate) fn at(&self, site: u64) -> Option<Dropout> {
        (self.p > 0.0).then_some(Dropout { p: self.p, seed: self.seed, site })
    }

    /// In place, forward or backward alike.
    pub(crate) fn apply<T: Real>(&self, cx: &Cx, site: u64, width: usize, x: &mut [T]) {
        if self.p > 0.0 {
            Dropout { p: self.p, seed: self.seed, site }.in_place(cx, 0, width, x);
        }
    }

    /// `y = mask ⊙ x·k`: a residual branch's gradient, scaled, through the branch's dropout.
    pub(crate) fn scaled<T: Real>(&self, cx: &Cx, site: u64, width: usize, k: f64, x: &[T], y: &mut Grow<T>) {
        let y = fit(y, x.len());
        if self.p > 0.0 {
            Dropout { p: self.p, seed: self.seed, site }.scaled(cx, 0, width, k, x, y);
        } else {
            let k = T::of(k);
            crate::ops::par::zip(cx, x, y, &|x, y| y.iter_mut().zip(x).for_each(|(y, &x)| *y = x * k));
        }
    }
}

#[cfg(test)]
#[test]
fn grow_reuses_its_capacity() {
    let mut g: Grow<f32> = Vec::with_capacity(64).into();
    fit(&mut g, 3).copy_from_slice(&[1.0, 2.0, 3.0]);
    assert_eq!((g.0.capacity(), &g[..]), (64, &[1.0, 2.0, 3.0][..]));
    let p = g.as_ptr();
    assert_eq!(fit(&mut g, 64).len(), 64);
    fit(&mut g, 2);
    assert_eq!((g.len(), g.as_ptr()), (2, p));
    assert_eq!(fit(&mut g, 100).len(), 100);
}

