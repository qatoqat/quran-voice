//! Elementwise activations: exact GELU (erf), SiLU and GLU; dropout lives in `dropout`.

use super::Cx;
use super::par::{Out, blocks, put, zip, zip3};
pub use super::dropout::Dropout;
use crate::real::Real;

/// burn-flex's sigmoid: `e = exp(−|x|)` never overflows.
#[inline(always)]
pub fn sigmoid<T: Real>(x: T) -> T {
    let e = (-x.abs()).exp();
    let s = T::ONE / (T::ONE + e);
    if x >= T::ZERO { s } else { e * s }
}

#[inline(always)]
fn phi<T: Real>(x: T) -> T {
    T::of(0.5) * (T::ONE + (x * T::of(std::f64::consts::FRAC_1_SQRT_2)).erf())
}

pub fn gelu_fwd<T: Real>(cx: &Cx, x: &[T], y: &mut [T]) {
    zip(cx, x, y, &|x, y| y.iter_mut().zip(x).for_each(|(y, &x)| *y = x * phi(x)));
}

/// dx += dy·(Φ(x) + x·φ(x)).
pub fn gelu_bwd<T: Real>(cx: &Cx, x: &[T], dy: &[T], dx: &mut [T]) {
    gelu_bwd_to::<T, true>(cx, x, dy, dx);
}

/// As gelu_bwd, overwriting dx.
pub fn gelu_bwd_set<T: Real>(cx: &Cx, x: &[T], dy: &[T], dx: &mut [T]) {
    gelu_bwd_to::<T, false>(cx, x, dy, dx);
}

fn gelu_bwd_to<T: Real, const ACC: bool>(cx: &Cx, x: &[T], dy: &[T], dx: &mut [T]) {
    let c = T::of(1.0 / (2.0 * std::f64::consts::PI).sqrt());
    zip3(cx, x, dy, dx, &|x, dy, dx| {
        for ((dx, &x), &dy) in dx.iter_mut().zip(x).zip(dy) {
            put::<T, ACC>(dx, dy * (phi(x) + x * c * (T::of(-0.5) * x * x).exp()));
        }
    });
}

pub fn silu_fwd<T: Real>(cx: &Cx, x: &[T], y: &mut [T]) {
    zip(cx, x, y, &|x, y| y.iter_mut().zip(x).for_each(|(y, &x)| *y = x * sigmoid(x)));
}

/// dx += dy·σ(x)·(1 + x·(1 − σ(x))).
pub fn silu_bwd<T: Real>(cx: &Cx, x: &[T], dy: &[T], dx: &mut [T]) {
    silu_bwd_to::<T, true>(cx, x, dy, dx);
}

/// As silu_bwd, overwriting dx.
pub fn silu_bwd_set<T: Real>(cx: &Cx, x: &[T], dy: &[T], dx: &mut [T]) {
    silu_bwd_to::<T, false>(cx, x, dy, dx);
}

fn silu_bwd_to<T: Real, const ACC: bool>(cx: &Cx, x: &[T], dy: &[T], dx: &mut [T]) {
    zip3(cx, x, dy, dx, &|x, dy, dx| {
        for ((dx, &x), &dy) in dx.iter_mut().zip(x).zip(dy) {
            let s = sigmoid(x);
            put::<T, ACC>(dx, dy * s * (T::ONE + x * (T::ONE - s)));
        }
    });
}

/// The FFN's first activation in one pass over rows×width: h ← h + b, s = SiLU(h), then `drop`
/// on s (global rows from 0), the same operations as linear's bias, silu_fwd and Dropout in turn.
pub fn bias_silu_drop<T: Real>(cx: &Cx, h: &mut [T], b: &[T], s: &mut [T], drop: Option<Dropout>) {
    let w = b.len();
    assert_eq!(h.len(), s.len());
    let (ho, so) = (Out::new(h), Out::new(s));
    blocks(cx, ho_rows(s.len(), w), 64, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let (h, s) = unsafe { (ho.slice(lo * w, (hi - lo) * w), so.slice(lo * w, (hi - lo) * w)) };
        for (r, (h, s)) in h.chunks_exact_mut(w).zip(s.chunks_exact_mut(w)).enumerate() {
            super::par::add(b, h);
            s.iter_mut().zip(&*h).for_each(|(s, &x)| *s = x * sigmoid(x));
            if let Some(d) = drop {
                d.row_in_place(lo + r, s);
            }
        }
    });
}

/// Its backward in one pass: ds ← `drop` applied to ds, dh = ds·σ(h)·(1 + h·(1 − σ(h))).
pub fn drop_silu_bwd<T: Real>(cx: &Cx, h: &[T], ds: &mut [T], dh: &mut [T], w: usize, drop: Option<Dropout>) {
    assert!(h.len() == ds.len() && h.len() == dh.len());
    let (so, ho) = (Out::new(ds), Out::new(dh));
    blocks(cx, ho_rows(h.len(), w), 64, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let (ds, dh) = unsafe { (so.slice(lo * w, (hi - lo) * w), ho.slice(lo * w, (hi - lo) * w)) };
        for (r, (ds, dh)) in ds.chunks_exact_mut(w).zip(dh.chunks_exact_mut(w)).enumerate() {
            if let Some(d) = drop {
                d.row_in_place(lo + r, ds);
            }
            for ((dh, &x), &dy) in dh.iter_mut().zip(&h[(lo + r) * w..][..w]).zip(&*ds) {
                let s = sigmoid(x);
                *dh = dy * s * (T::ONE + x * (T::ONE - s));
            }
        }
    });
}

fn ho_rows(len: usize, w: usize) -> usize {
    len / w.max(1)
}

/// Burn's GLU over the last dimension: `x` rows×2c → `y` rows×c = a ⊙ σ(b), a the first half.
pub fn glu_fwd<T: Real>(cx: &Cx, x: &[T], c: usize, y: &mut [T]) {
    let out = Out::new(y);
    blocks(cx, x.len() / (2 * c), 64, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let y = unsafe { out.slice(lo * c, (hi - lo) * c) };
        for (y, x) in y.chunks_exact_mut(c).zip(x[lo * 2 * c..].chunks_exact(2 * c)) {
            let (a, b) = x.split_at(c);
            y.iter_mut().zip(a).zip(b).for_each(|((y, &a), &b)| *y = a * sigmoid(b));
        }
    });
}

/// da += dy·σ(b), db += dy·a·σ(b)·(1 − σ(b)).
pub fn glu_bwd<T: Real>(cx: &Cx, x: &[T], c: usize, dy: &[T], dx: &mut [T]) {
    glu_bwd_to::<T, true>(cx, x, c, dy, dx);
}

/// As glu_bwd, overwriting dx.
pub fn glu_bwd_set<T: Real>(cx: &Cx, x: &[T], c: usize, dy: &[T], dx: &mut [T]) {
    glu_bwd_to::<T, false>(cx, x, c, dy, dx);
}

fn glu_bwd_to<T: Real, const ACC: bool>(cx: &Cx, x: &[T], c: usize, dy: &[T], dx: &mut [T]) {
    let out = Out::new(dx);
    blocks(cx, x.len() / (2 * c), 64, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let dx = unsafe { out.slice(lo * 2 * c, (hi - lo) * 2 * c) };
        for (r, dx) in dx.chunks_exact_mut(2 * c).enumerate() {
            let (x, dy) = (&x[(lo + r) * 2 * c..][..2 * c], &dy[(lo + r) * c..][..c]);
            let (a, b) = x.split_at(c);
            let (da, db) = dx.split_at_mut(c);
            for i in 0..c {
                let s = sigmoid(b[i]);
                put::<T, ACC>(&mut da[i], dy[i] * s);
                put::<T, ACC>(&mut db[i], dy[i] * a[i] * s * (T::ONE - s));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};

    type Pair<T> = (fn(&Cx, &[T], &mut [T]), fn(&Cx, &[T], &[T], &mut [T]));

    fn case<T: Real>() {
        let n = 300;
        let mut x = randn::<T>(n, 2.5, 7);
        x[0] = T::ZERO;
        let pairs: [(&str, Pair<T>); 2] = [("gelu", (gelu_fwd, gelu_bwd)), ("silu", (silu_fwd, silu_bwd))];
        for (name, (f, b)) in pairs {
            let fwd = |cx: &Cx, v: &[Vec<T>]| {
                let mut y = vec![T::ZERO; n];
                f(cx, &v[0], &mut y);
                y
            };
            let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
                let mut dx = vec![T::ZERO; n];
                b(cx, &v[0], dy, &mut dx);
                vec![dx]
            };
            grad_check(name, &[x.clone()], &[0], &fwd, &bwd);
        }
        let (rows, c) = (70, 5);
        let fwd = |cx: &Cx, v: &[Vec<T>]| {
            let mut y = vec![T::ZERO; rows * c];
            glu_fwd(cx, &v[0], c, &mut y);
            y
        };
        let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
            let mut dx = vec![T::ZERO; rows * 2 * c];
            glu_bwd(cx, &v[0], c, dy, &mut dx);
            vec![dx]
        };
        grad_check("glu", &[randn(rows * 2 * c, 2.0, 8)], &[0], &fwd, &bwd);
    }

    #[test]
    fn activation_gradients() {
        case::<f64>();
        case::<f32>();
    }
}
