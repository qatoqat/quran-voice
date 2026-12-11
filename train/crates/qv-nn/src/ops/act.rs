//! Elementwise activations: exact GELU (erf), SiLU, GLU, and dropout with counter-hashed masks
//! that the backward regenerates instead of storing.

use super::Cx;
use super::par::{Out, blocks, zip, zip3};
use crate::real::Real;
use crate::rng::hash4;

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
    let c = T::of(1.0 / (2.0 * std::f64::consts::PI).sqrt());
    zip3(cx, x, dy, dx, &|x, dy, dx| {
        for ((dx, &x), &dy) in dx.iter_mut().zip(x).zip(dy) {
            *dx += dy * (phi(x) + x * c * (T::of(-0.5) * x * x).exp());
        }
    });
}

pub fn silu_fwd<T: Real>(cx: &Cx, x: &[T], y: &mut [T]) {
    zip(cx, x, y, &|x, y| y.iter_mut().zip(x).for_each(|(y, &x)| *y = x * sigmoid(x)));
}

/// dx += dy·σ(x)·(1 + x·(1 − σ(x))).
pub fn silu_bwd<T: Real>(cx: &Cx, x: &[T], dy: &[T], dx: &mut [T]) {
    zip3(cx, x, dy, dx, &|x, dy, dx| {
        for ((dx, &x), &dy) in dx.iter_mut().zip(x).zip(dy) {
            let s = sigmoid(x);
            *dx += dy * s * (T::ONE + x * (T::ONE - s));
        }
    });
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
                da[i] += dy[i] * s;
                db[i] += dy[i] * a[i] * s * (T::ONE - s);
            }
        }
    });
}

/// Inverted dropout: kept values are scaled by 1/(1 − p). The mask of element (row, col) is a hash
/// of (seed, site, global row, col), so a forward, its backward and a recompute agree on any thread.
#[derive(Clone, Copy, Debug)]
pub struct Dropout {
    pub p: f64,
    pub seed: u64,
    /// Which dropout in the network; distinct sites draw independent masks.
    pub site: u64,
}

impl Dropout {
    /// One hash serves four columns, 16 bits each.
    #[inline(always)]
    fn keep(&self, threshold: u32, row: usize, col: usize) -> bool {
        let h = hash4(self.seed, self.site, row as u64, (col / 4) as u64);
        ((h >> (16 * (col % 4))) & 0xFFFF) as u32 >= threshold
    }

    fn apply<T: Real>(&self, cx: &Cx, row0: usize, width: usize, x: &[T], y: &mut [T], acc: bool) {
        let scale = T::of(1.0 / (1.0 - self.p));
        let threshold = (self.p * 65536.0).round() as u32;
        let out = Out::new(y);
        blocks(cx, x.len() / width, 64, &|lo, hi| {
            // SAFETY: blocks of rows are disjoint.
            let y = unsafe { out.slice(lo * width, (hi - lo) * width) };
            for (r, y) in y.chunks_exact_mut(width).enumerate() {
                let x = &x[(lo + r) * width..][..width];
                for (col, (y, &x)) in y.iter_mut().zip(x).enumerate() {
                    let v = if self.keep(threshold, row0 + lo + r, col) { x * scale } else { T::ZERO };
                    *y = if acc { *y + v } else { v };
                }
            }
        });
    }

    /// `x`, `y` rows×width; `row0` is the global index of the first row.
    pub fn fwd<T: Real>(&self, cx: &Cx, row0: usize, width: usize, x: &[T], y: &mut [T]) {
        self.apply(cx, row0, width, x, y, false);
    }

    /// dx += mask ⊙ dy / (1 − p).
    pub fn bwd<T: Real>(&self, cx: &Cx, row0: usize, width: usize, dy: &[T], dx: &mut [T]) {
        self.apply(cx, row0, width, dy, dx, true);
    }

    /// x ← mask ⊙ x / (1 − p): the forward in place, or the backward of a gradient in place.
    pub fn in_place<T: Real>(&self, cx: &Cx, row0: usize, width: usize, x: &mut [T]) {
        let scale = T::of(1.0 / (1.0 - self.p));
        let threshold = (self.p * 65536.0).round() as u32;
        let rows = x.len() / width.max(1);
        let out = Out::new(x);
        blocks(cx, rows, 64, &|lo, hi| {
            // SAFETY: blocks of rows are disjoint.
            let x = unsafe { out.slice(lo * width, (hi - lo) * width) };
            for (r, x) in x.chunks_exact_mut(width).enumerate() {
                for (col, x) in x.iter_mut().enumerate() {
                    *x = if self.keep(threshold, row0 + lo + r, col) { *x * scale } else { T::ZERO };
                }
            }
        });
    }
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
        let drop = Dropout { p: 0.3, seed: 9, site: 2 };
        let (rows, w) = (130, 7);
        let fwd = |cx: &Cx, v: &[Vec<T>]| {
            let mut y = vec![T::ZERO; rows * w];
            drop.fwd(cx, 11, w, &v[0], &mut y);
            y
        };
        let bwd = |cx: &Cx, _: &[Vec<T>], dy: &[T]| {
            let mut dx = vec![T::ZERO; rows * w];
            drop.bwd(cx, 11, w, dy, &mut dx);
            vec![dx]
        };
        grad_check("dropout", &[randn(rows * w, 1.0, 10)], &[0], &fwd, &bwd);
    }

    #[test]
    fn activation_gradients() {
        case::<f64>();
        case::<f32>();
    }

    #[test]
    fn dropout_rate_and_rows() {
        let drop = Dropout { p: 0.1, seed: 1, site: 0 };
        let (rows, w) = (2000, 96);
        let x = vec![1f32; rows * w];
        let mut y = vec![0f32; rows * w];
        drop.fwd(&Cx::serial(), 0, w, &x, &mut y);
        let kept = y.iter().filter(|&&v| v != 0.0).count() as f64 / (rows * w) as f64;
        assert!((kept - 0.9).abs() < 0.003, "kept {kept}");
        assert!(y.iter().all(|&v| v == 0.0 || (v - 1.0 / 0.9).abs() < 1e-6));
        // A row's mask depends on its global index only.
        let mut tail = vec![0f32; 10 * w];
        drop.fwd(&Cx::serial(), 1990, w, &x[..10 * w], &mut tail);
        assert_eq!(tail[..], y[1990 * w..]);
        let mut z = x.clone();
        drop.in_place(&Cx::serial(), 0, w, &mut z);
        assert_eq!(z, y);
    }
}
