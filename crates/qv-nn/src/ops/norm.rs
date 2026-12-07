//! LayerNorm over the last dimension, as Burn computes it: biased variance, (x − μ)/√(σ² + ε)·γ + β.

use super::Cx;
use super::par::{Out, blocks, put, reduce, sum, sum_sq_dev};
use crate::real::Real;

/// Burn's LayerNormConfig default.
pub const EPS: f64 = 1e-5;
const ROWS: usize = 32;

/// `x`, `y` rows×d; saves each row's mean and 1/√(σ² + ε) for the backward.
#[allow(clippy::too_many_arguments)]
pub fn fwd<T: Real>(cx: &Cx, x: &[T], d: usize, gamma: &[T], beta: &[T], y: &mut [T], mean: &mut [T], rstd: &mut [T]) {
    let rows = x.len() / d;
    let (yo, mo, ro) = (Out::new(y), Out::new(mean), Out::new(rstd));
    let (inv_d, eps) = (T::of(1.0 / d as f64), T::of(EPS));
    blocks(cx, rows, ROWS, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let (y, mean, rstd) = unsafe { (yo.slice(lo * d, (hi - lo) * d), mo.slice(lo, hi - lo), ro.slice(lo, hi - lo)) };
        for (r, y) in y.chunks_exact_mut(d).enumerate() {
            let x = &x[(lo + r) * d..][..d];
            let mu = sum(x) * inv_d;
            let var = sum_sq_dev(x, mu) * inv_d;
            let rs = T::ONE / (var + eps).sqrt();
            for (((y, &x), &g), &b) in y.iter_mut().zip(x).zip(gamma).zip(beta) {
                *y = ((x - mu) * rs).fma(g, b);
            }
            (mean[r], rstd[r]) = (mu, rs);
        }
    });
}

/// Adds dx = rstd·(ĝ − mean(ĝ) − x̂·mean(ĝ·x̂)) with ĝ = γ⊙dy, dγ = Σ dy⊙x̂ and dβ = Σ dy.
#[allow(clippy::too_many_arguments)]
pub fn bwd<T: Real>(cx: &Cx, x: &[T], d: usize, gamma: &[T], mean: &[T], rstd: &[T], dy: &[T], dx: &mut [T], dgamma: &mut [T], dbeta: &mut [T]) {
    bwd_to::<T, true>(cx, x, d, gamma, mean, rstd, dy, dx, dgamma, dbeta);
}

/// As bwd, overwriting dx (dγ and dβ are still added).
#[allow(clippy::too_many_arguments)]
pub fn bwd_set<T: Real>(cx: &Cx, x: &[T], d: usize, gamma: &[T], mean: &[T], rstd: &[T], dy: &[T], dx: &mut [T], dgamma: &mut [T], dbeta: &mut [T]) {
    bwd_to::<T, false>(cx, x, d, gamma, mean, rstd, dy, dx, dgamma, dbeta);
}

#[allow(clippy::too_many_arguments)]
fn bwd_to<T: Real, const ACC: bool>(cx: &Cx, x: &[T], d: usize, gamma: &[T], mean: &[T], rstd: &[T], dy: &[T], dx: &mut [T], dgamma: &mut [T], dbeta: &mut [T]) {
    let rows = x.len() / d;
    let xo = Out::new(dx);
    let inv_d = T::of(1.0 / d as f64);
    blocks(cx, rows, ROWS, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let dx = unsafe { xo.slice(lo * d, (hi - lo) * d) };
        for (r, dx) in dx.chunks_exact_mut(d).enumerate() {
            let i = lo + r;
            let (x, dy, mu, rs) = (&x[i * d..][..d], &dy[i * d..][..d], mean[i], rstd[i]);
            let (mut sg, mut sgx) = (T::ZERO, T::ZERO);
            for ((&x, &dy), &g) in x.iter().zip(dy).zip(gamma) {
                let gh = dy * g;
                sg += gh;
                sgx = gh.fma((x - mu) * rs, sgx);
            }
            let (mg, mgx) = (sg * inv_d, sgx * inv_d);
            for (((dx, &x), &dy), &g) in dx.iter_mut().zip(x).zip(dy).zip(gamma) {
                put::<T, ACC>(dx, rs * (dy * g - mg - (x - mu) * rs * mgx));
            }
        }
    });
    let mut both = vec![T::ZERO; 2 * d];
    reduce(cx, rows, 2 * d, &mut both, &|lo, hi, part| {
        let (pg, pb) = part.split_at_mut(d);
        for i in lo..hi {
            let (x, dy, mu, rs) = (&x[i * d..][..d], &dy[i * d..][..d], mean[i], rstd[i]);
            for (((pg, pb), &x), &dy) in pg.iter_mut().zip(pb.iter_mut()).zip(x).zip(dy) {
                *pg = dy.fma((x - mu) * rs, *pg);
                *pb += dy;
            }
        }
    });
    super::par::add(&both[..d], dgamma);
    super::par::add(&both[d..], dbeta);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};

    fn case<T: Real>() {
        for (rows, d) in [(3, 5), (300, 16)] {
            let mut x = randn::<T>(rows * d, 1.0, 4);
            x.iter_mut().enumerate().for_each(|(i, v)| *v += T::of((i / d % 7) as f64 * 0.3));
            let inputs = vec![x, randn(d, 0.5, 5), randn(d, 0.5, 6)];
            let fwd = |cx: &Cx, v: &[Vec<T>]| {
                let (mut y, mut m, mut r) = (vec![T::ZERO; rows * d], vec![T::ZERO; rows], vec![T::ZERO; rows]);
                fwd(cx, &v[0], d, &v[1], &v[2], &mut y, &mut m, &mut r);
                y
            };
            let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
                let (mut y, mut m, mut r) = (vec![T::ZERO; rows * d], vec![T::ZERO; rows], vec![T::ZERO; rows]);
                super::fwd(cx, &v[0], d, &v[1], &v[2], &mut y, &mut m, &mut r);
                let (mut dx, mut dg, mut db) = (vec![T::ZERO; rows * d], vec![T::ZERO; d], vec![T::ZERO; d]);
                bwd(cx, &v[0], d, &v[1], &m, &r, dy, &mut dx, &mut dg, &mut db);
                vec![dx, dg, db]
            };
            grad_check("layer_norm", &inputs, &[0, 1, 2], &fwd, &bwd);
        }
    }

    #[test]
    fn layer_norm_gradients() {
        case::<f64>();
        case::<f32>();
    }
}
