//! Row log-softmax as Burn computes it: s = z − max, y = s − ln Σ exp(s). Every loss writes
//! dL/d(log-prob); this one backward turns their sum into dL/dz.

use super::Cx;
use super::par::{Out, blocks, put, sum};
use crate::real::Real;

/// `z`, `y` rows×c.
pub fn log_softmax_fwd<T: Real>(cx: &Cx, z: &[T], c: usize, y: &mut [T]) {
    let out = Out::new(y);
    blocks(cx, z.len() / c, 64, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let y = unsafe { out.slice(lo * c, (hi - lo) * c) };
        for (y, z) in y.chunks_exact_mut(c).zip(z[lo * c..].chunks_exact(c)) {
            let max = z.iter().fold(T::of(f64::NEG_INFINITY), |a, &b| a.max(b));
            y.iter_mut().zip(z).for_each(|(y, &z)| *y = (z - max).exp());
            let lse = sum(y).ln();
            y.iter_mut().zip(z).for_each(|(y, &z)| *y = z - max - lse);
        }
    });
}

/// dz += dy − softmax·Σdy, with softmax = exp(y).
pub fn log_softmax_bwd<T: Real>(cx: &Cx, y: &[T], c: usize, dy: &[T], dz: &mut [T]) {
    log_softmax_bwd_to::<T, true>(cx, y, c, dy, dz);
}

/// As log_softmax_bwd, overwriting dz.
pub fn log_softmax_bwd_set<T: Real>(cx: &Cx, y: &[T], c: usize, dy: &[T], dz: &mut [T]) {
    log_softmax_bwd_to::<T, false>(cx, y, c, dy, dz);
}

fn log_softmax_bwd_to<T: Real, const ACC: bool>(cx: &Cx, y: &[T], c: usize, dy: &[T], dz: &mut [T]) {
    let out = Out::new(dz);
    blocks(cx, y.len() / c, 64, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let dz = unsafe { out.slice(lo * c, (hi - lo) * c) };
        for (r, dz) in dz.chunks_exact_mut(c).enumerate() {
            let (y, dy) = (&y[(lo + r) * c..][..c], &dy[(lo + r) * c..][..c]);
            let s = sum(dy);
            for ((dz, &y), &dy) in dz.iter_mut().zip(y).zip(dy) {
                put::<T, ACC>(dz, dy - y.exp() * s);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};

    fn case<T: Real>() {
        let (rows, c) = (90, 7);
        let fwd = |cx: &Cx, v: &[Vec<T>]| {
            let mut y = vec![T::ZERO; rows * c];
            log_softmax_fwd(cx, &v[0], c, &mut y);
            y
        };
        let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
            let mut y = vec![T::ZERO; rows * c];
            log_softmax_fwd(cx, &v[0], c, &mut y);
            let mut dz = vec![T::ZERO; rows * c];
            log_softmax_bwd(cx, &y, c, dy, &mut dz);
            vec![dz]
        };
        grad_check("log_softmax", &[randn(rows * c, 3.0, 51)], &[0], &fwd, &bwd);
    }

    #[test]
    fn log_softmax_gradients() {
        case::<f64>();
        case::<f32>();
    }
}
