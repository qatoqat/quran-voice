//! Parallel loops with fixed work splits, so every result is independent of the thread count.

use super::Cx;
use crate::real::Real;

/// A raw slice pool tasks write disjoint parts of while its owner holds the unique borrow.
pub(crate) struct Out<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Clone for Out<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Out<T> {}

// SAFETY: only used for disjoint writes inside one pool run, as above.
unsafe impl<T: Send> Send for Out<T> {}
unsafe impl<T: Send> Sync for Out<T> {}

impl<T> Out<T> {
    pub(crate) fn new(s: &mut [T]) -> Self {
        Out { ptr: s.as_mut_ptr(), len: s.len() }
    }

    /// # Safety
    /// No other live slice of the same `Out` may overlap `start..start + len`.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice<'a>(self, start: usize, len: usize) -> &'a mut [T] {
        assert!(start + len <= self.len, "slice {start}+{len} past {}", self.len);
        // SAFETY: in bounds, and disjoint by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }
}

/// Elements per task of an elementwise loop.
pub(crate) const ELEMS: usize = 1 << 14;
/// Rows per partial of a column reduction.
pub(crate) const RCHUNK: usize = 256;

/// `f(lo, hi)` over `0..n` cut into fixed blocks of `block`.
pub(crate) fn blocks(cx: &Cx, n: usize, block: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    cx.run(n.div_ceil(block), &|i| f(i * block, ((i + 1) * block).min(n)));
}

/// `f(x[lo..hi], y[lo..hi])` over fixed element blocks; x and y have the same length.
pub(crate) fn zip<T: Real>(cx: &Cx, x: &[T], y: &mut [T], f: &(dyn Fn(&[T], &mut [T]) + Sync)) {
    assert_eq!(x.len(), y.len());
    let out = Out::new(y);
    // SAFETY: blocks are disjoint.
    blocks(cx, x.len(), ELEMS, &|lo, hi| f(&x[lo..hi], unsafe { out.slice(lo, hi - lo) }));
}

pub(crate) type Ew3<'a, T> = &'a (dyn Fn(&[T], &[T], &mut [T]) + Sync);

/// `f(a[lo..hi], b[lo..hi], y[lo..hi])` over fixed element blocks.
pub(crate) fn zip3<T: Real>(cx: &Cx, a: &[T], b: &[T], y: &mut [T], f: Ew3<T>) {
    assert!(a.len() == y.len() && b.len() == y.len());
    let out = Out::new(y);
    // SAFETY: blocks are disjoint.
    blocks(cx, y.len(), ELEMS, &|lo, hi| f(&a[lo..hi], &b[lo..hi], unsafe { out.slice(lo, hi - lo) }));
}

/// `out[..width] +=` the sum over rows `0..n` of per-row contributions: `f(lo, hi, partial)` adds
/// rows lo..hi into a zeroed partial of RCHUNK rows, and partials are added in row order.
pub(crate) fn reduce<T: Real>(cx: &Cx, n: usize, width: usize, out: &mut [T], f: &(dyn Fn(usize, usize, &mut [T]) + Sync)) {
    let chunks = n.div_ceil(RCHUNK);
    let mut parts = vec![T::ZERO; chunks * width];
    let p = Out::new(&mut parts);
    // SAFETY: one partial per chunk.
    blocks(cx, n, RCHUNK, &|lo, hi| f(lo, hi, unsafe { p.slice(lo / RCHUNK * width, width) }));
    for part in parts.chunks_exact(width.max(1)).take(chunks) {
        for (o, &v) in out[..width].iter_mut().zip(part) {
            *o += v;
        }
    }
}

/// `out +=` the column sums of the rows×width matrix `x`.
pub(crate) fn col_sum<T: Real>(cx: &Cx, x: &[T], width: usize, out: &mut [T]) {
    reduce(cx, x.len() / width.max(1), width, out, &|lo, hi, part| {
        for row in x[lo * width..hi * width].chunks_exact(width) {
            add(row, part);
        }
    });
}

/// `x` as f32 when T is f32, for explicit-SIMD paths.
#[cfg(target_arch = "x86_64")]
pub(crate) fn f32s<T: 'static>(x: &[T]) -> Option<&[f32]> {
    // SAFETY: T is f32.
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>()).then(|| unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) })
}

/// `*d += v`, or `*d = v` when not accumulating: the backward variants that overwrite a fresh
/// buffer give the same bits as adding into zeros (up to the sign of a zero).
#[inline(always)]
pub(crate) fn put<T: Real, const ACC: bool>(d: &mut T, v: T) {
    *d = if ACC { *d + v } else { v };
}

/// `y += x`.
#[inline]
pub fn add<T: Real>(x: &[T], y: &mut [T]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += x;
    }
}

/// `y += a·x`.
#[inline]
pub fn axpy<T: Real>(a: T, x: &[T], y: &mut [T]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y = a.fma(x, *y);
    }
}

/// Σ f(aᵢ, bᵢ, acc) in 8 lanes, then halving: vectorises, in a fixed order.
#[inline(always)]
fn lanes<T: Real>(a: &[T], b: &[T], f: impl Fn(T, T, T) -> T) -> T {
    debug_assert_eq!(a.len(), b.len());
    let ((ca, ta), (cb, tb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut l = [T::ZERO; 8];
    for (x, y) in ca.iter().zip(cb) {
        for ((l, &x), &y) in l.iter_mut().zip(x).zip(y) {
            *l = f(x, y, *l);
        }
    }
    for ((l, &x), &y) in l.iter_mut().zip(ta).zip(tb) {
        *l = f(x, y, *l);
    }
    let mut w = 8;
    while w > 1 {
        w /= 2;
        for i in 0..w {
            let v = l[i + w];
            l[i] += v;
        }
    }
    l[0]
}

/// Σ aᵢbᵢ.
#[inline]
pub fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    lanes(a, b, |x, y, s| x.fma(y, s))
}

/// Σ aᵢ.
#[inline]
pub fn sum<T: Real>(a: &[T]) -> T {
    lanes(a, a, |x, _, s| s + x)
}

/// Σ (aᵢ − c)².
#[inline]
pub fn sum_sq_dev<T: Real>(a: &[T], c: T) -> T {
    lanes(a, a, |x, _, s| (x - c).fma(x - c, s))
}
