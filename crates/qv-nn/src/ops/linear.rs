//! Linear: y = x·W + b, with W stored [in, out] as Burn's Linear stores it.

use super::Cx;
use super::par::{Out, blocks, col_sum};
use crate::gemm::Dims;
use crate::real::{Real, View};

/// `x` rows×k, `w` k×n, `b` n, `y` rows×n.
pub fn fwd<T: Real>(cx: &Cx, x: &[T], k: usize, w: &[T], b: Option<&[T]>, y: &mut [T]) {
    let n = w.len() / k;
    let m = x.len() / k;
    T::gemm(cx, Dims { m, n, k }, View::n(x, k), View::n(w, n), y, n, false);
    if let Some(b) = b {
        let out = Out::new(y);
        // SAFETY: blocks of rows are disjoint.
        blocks(cx, m, 64, &|lo, hi| {
            for row in unsafe { out.slice(lo * n, (hi - lo) * n) }.chunks_exact_mut(n) {
                super::par::add(b, row);
            }
        });
    }
}

/// Adds dx = dy·Wᵀ (when wanted), dW = xᵀ·dy and db = Σ dy.
#[allow(clippy::too_many_arguments)]
pub fn bwd<T: Real>(cx: &Cx, x: &[T], k: usize, w: &[T], dy: &[T], dx: Option<&mut [T]>, dw: &mut [T], db: Option<&mut [T]>) {
    bwd_to(cx, x, k, w, dy, dx, true, dw, db);
}

/// As bwd, overwriting dx (dW and db are still added).
#[allow(clippy::too_many_arguments)]
pub fn bwd_set<T: Real>(cx: &Cx, x: &[T], k: usize, w: &[T], dy: &[T], dx: Option<&mut [T]>, dw: &mut [T], db: Option<&mut [T]>) {
    bwd_to(cx, x, k, w, dy, dx, false, dw, db);
}

#[allow(clippy::too_many_arguments)]
fn bwd_to<T: Real>(cx: &Cx, x: &[T], k: usize, w: &[T], dy: &[T], dx: Option<&mut [T]>, dx_acc: bool, dw: &mut [T], db: Option<&mut [T]>) {
    let n = w.len() / k;
    let m = x.len() / k;
    if let Some(dx) = dx {
        T::gemm(cx, Dims { m, n: k, k: n }, View::n(dy, n), View::t(w, n), dx, k, dx_acc);
    }
    T::gemm(cx, Dims { m: k, n, k: m }, View::t(x, k), View::n(dy, n), dw, n, true);
    if let Some(db) = db {
        col_sum(cx, dy, n, db);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};

    fn case<T: Real>() {
        for (m, k, n) in [(5, 3, 4), (37, 19, 33), (300, 8, 6)] {
            let inputs = vec![randn::<T>(m * k, 1.0, 1), randn(k * n, 0.5, 2), randn(n, 0.5, 3)];
            let fwd = |cx: &Cx, v: &[Vec<T>]| {
                let mut y = vec![T::ZERO; m * n];
                fwd(cx, &v[0], k, &v[1], Some(&v[2]), &mut y);
                y
            };
            let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
                let (mut dx, mut dw, mut db) = (vec![T::ZERO; m * k], vec![T::ZERO; k * n], vec![T::ZERO; n]);
                bwd(cx, &v[0], k, &v[1], dy, Some(&mut dx), &mut dw, Some(&mut db));
                vec![dx, dw, db]
            };
            grad_check("linear", &inputs, &[0, 1, 2], &fwd, &bwd);
        }
    }

    #[test]
    fn linear_gradients() {
        case::<f64>();
        case::<f32>();
    }
}
