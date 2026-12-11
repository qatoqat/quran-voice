//! Causal depthwise Conv1d along time: y[t] = b + Σⱼ w[·, j] ⊙ x[t − (k−1) + j], zero before each
//! segment's start (Burn's Conv1d with groups = channels on a (k−1)-frame left zero pad). The weight
//! is stored [c, k] (Burn's [c, 1, k]).

use super::par::{Out, blocks, col_sum, reduce};
use super::{Cx, Seg, seg_rows};
use crate::real::Real;

const ROWS: usize = 32;

fn taps<T: Real>(w: &[T], c: usize, k: usize) -> Vec<T> {
    (0..k * c).map(|i| w[(i % c) * k + i / c]).collect()
}

/// `x`, `y` rows×c, `w` c×k, `b` c.
pub fn fwd<T: Real>(cx: &Cx, x: &[T], c: usize, segs: &[Seg], w: &[T], b: &[T], y: &mut [T]) {
    let (rows, k) = (x.len() / c, w.len() / c);
    let (wt, se) = (taps(w, c, k), seg_rows(segs, rows));
    let out = Out::new(y);
    blocks(cx, rows, ROWS, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let y = unsafe { out.slice(lo * c, (hi - lo) * c) };
        for (r, y) in y.chunks_exact_mut(c).enumerate() {
            let t = lo + r;
            y.fill(T::ZERO);
            for j in 0..k {
                let Some(src) = (t + j).checked_sub(k - 1).filter(|&s| s >= se[t].0) else { continue };
                for ((y, &w), &x) in y.iter_mut().zip(&wt[j * c..][..c]).zip(&x[src * c..][..c]) {
                    *y = w.fma(x, *y);
                }
            }
            super::par::add(b, y);
        }
    });
}

/// Adds dx (the flipped-kernel correlation of dy), dw and db.
#[allow(clippy::too_many_arguments)]
pub fn bwd<T: Real>(cx: &Cx, x: &[T], c: usize, segs: &[Seg], w: &[T], dy: &[T], dx: &mut [T], dw: &mut [T], db: &mut [T]) {
    bwd_to::<T, true>(cx, x, c, segs, w, dy, dx, dw, db);
}

/// As bwd, overwriting dx.
#[allow(clippy::too_many_arguments)]
pub fn bwd_set<T: Real>(cx: &Cx, x: &[T], c: usize, segs: &[Seg], w: &[T], dy: &[T], dx: &mut [T], dw: &mut [T], db: &mut [T]) {
    bwd_to::<T, false>(cx, x, c, segs, w, dy, dx, dw, db);
}

#[allow(clippy::too_many_arguments)]
fn bwd_to<T: Real, const ACC: bool>(cx: &Cx, x: &[T], c: usize, segs: &[Seg], w: &[T], dy: &[T], dx: &mut [T], dw: &mut [T], db: &mut [T]) {
    let (rows, k) = (x.len() / c, w.len() / c);
    let (wt, se) = (taps(w, c, k), seg_rows(segs, rows));
    let out = Out::new(dx);
    blocks(cx, rows, ROWS, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let dx = unsafe { out.slice(lo * c, (hi - lo) * c) };
        for (r, dx) in dx.chunks_exact_mut(c).enumerate() {
            let s = lo + r;
            if !ACC {
                dx.fill(T::ZERO);
            }
            for j in 0..k {
                let t = s + (k - 1) - j;
                if t >= se[s].1 {
                    continue;
                }
                for ((dx, &w), &dy) in dx.iter_mut().zip(&wt[j * c..][..c]).zip(&dy[t * c..][..c]) {
                    *dx = w.fma(dy, *dx);
                }
            }
        }
    });
    let mut dwt = vec![T::ZERO; k * c];
    reduce(cx, rows, k * c, &mut dwt, &|lo, hi, part| {
        for t in lo..hi {
            for j in 0..k {
                let Some(src) = (t + j).checked_sub(k - 1).filter(|&s| s >= se[t].0) else { continue };
                for ((p, &dy), &x) in part[j * c..][..c].iter_mut().zip(&dy[t * c..][..c]).zip(&x[src * c..][..c]) {
                    *p = dy.fma(x, *p);
                }
            }
        }
    });
    for (i, &v) in dwt.iter().enumerate() {
        dw[(i % c) * k + i / c] += v;
    }
    col_sum(cx, dy, c, db);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};
    use crate::ops::packed;

    fn case<T: Real>() {
        let (c, k) = (6, 15);
        for lens in [vec![9usize], vec![20, 3, 17], vec![300, 1, 40]] {
            let segs = packed(&lens);
            let rows = lens.iter().sum::<usize>();
            let inputs = vec![randn::<T>(rows * c, 1.0, 11), randn(c * k, 0.4, 12), randn(c, 0.4, 13)];
            let fwd = |cx: &Cx, v: &[Vec<T>]| {
                let mut y = vec![T::ZERO; rows * c];
                fwd(cx, &v[0], c, &segs, &v[1], &v[2], &mut y);
                y
            };
            let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
                let (mut dx, mut dw, mut db) = (vec![T::ZERO; rows * c], vec![T::ZERO; c * k], vec![T::ZERO; c]);
                bwd(cx, &v[0], c, &segs, &v[1], dy, &mut dx, &mut dw, &mut db);
                vec![dx, dw, db]
            };
            grad_check("dwconv", &inputs, &[0, 1, 2], &fwd, &bwd);
        }
    }

    #[test]
    fn dwconv_gradients() {
        case::<f64>();
        case::<f32>();
    }

    #[test]
    fn causal_and_segment_local() {
        let (c, k) = (3, 15);
        let segs = packed(&[10, 12]);
        let x = randn::<f64>(22 * c, 1.0, 1);
        let (w, b) = (randn::<f64>(c * k, 1.0, 2), randn::<f64>(c, 1.0, 3));
        let run = |x: &[f64]| {
            let mut y = vec![0.0; 22 * c];
            fwd(&Cx::serial(), x, c, &segs, &w, &b, &mut y);
            y
        };
        let base = run(&x);
        let mut x2 = x.clone();
        x2[5 * c + 1] += 1.0;
        let y2 = run(&x2);
        // Only frames 5..10 of the first segment, and only channel 1, see the change.
        for (i, (a, b)) in base.iter().zip(&y2).enumerate() {
            let (t, ch) = (i / c, i % c);
            assert_eq!(a != b, (5..10).contains(&t) && ch == 1, "row {t} channel {ch}");
        }
    }
}
