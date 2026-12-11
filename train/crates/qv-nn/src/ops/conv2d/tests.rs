use super::*;
use crate::check::{grad_check, randn};
use crate::ops::{packed, total};

/// Burn's NCHW conv: out[co][t][f] = b[co] + Σ w[co][ci][kt][kf]·x[ci][2t+kt][2f+kf].
fn naive(x: &[f64], len: usize, cv: &Conv2d, w: &[f64], b: &[f64]) -> Vec<f64> {
    let (fo, fi, ci, co) = (cv.f_out(), cv.f_in, cv.cin, cv.cout);
    let mut y = vec![0.0; out_len(len) * fo * co];
    for t in 0..out_len(len) {
        for f in 0..fo {
            for o in 0..co {
                let mut s = b[o];
                for c in 0..ci {
                    for kt in 0..3 {
                        for kf in 0..3 {
                            s += w[((o * ci + c) * 3 + kt) * 3 + kf] * x[(2 * t + kt) * fi * ci + (2 * f + kf) * ci + c];
                        }
                    }
                }
                y[(t * fo + f) * co + o] = s;
            }
        }
    }
    y
}

#[test]
fn matches_naive_conv() {
    let cv = Conv2d { block: 3, ..Conv2d::new(3, 4, 11) };
    let segs = packed(&[2, 15, 3, 8]);
    let rows = total(&segs);
    let (x, w, b) = (randn::<f64>(rows * 11 * 3, 1.0, 1), randn::<f64>(4 * 27, 1.0, 2), randn::<f64>(4, 1.0, 3));
    let outs = Conv2d::out_segs(&segs);
    let mut y = vec![0.0; total(&outs) * cv.f_out() * 4];
    cv.fwd(&Cx::serial(), &x, &segs, &w, &b, &mut y);
    for (g, o) in segs.iter().zip(&outs) {
        let want = naive(&x[g.start * 33..g.end() * 33], g.len, &cv, &w, &b);
        let got = &y[o.start * cv.f_out() * 4..o.end() * cv.f_out() * 4];
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}

fn case<T: Real>() {
    for (cv, lens) in [(Conv2d { block: 2, ..Conv2d::new(2, 3, 9) }, vec![7usize, 2, 12, 3]), (Conv2d::new(1, 4, 7), vec![9])] {
        let segs = packed(&lens);
        let rows = total(&segs);
        let orows = total(&Conv2d::out_segs(&segs));
        let (kx, ky) = (cv.f_in * cv.cin, cv.f_out() * cv.cout);
        let inputs = vec![randn::<T>(rows * kx, 1.0, 61), randn(cv.cout * cv.cin * 9, 0.4, 62), randn(cv.cout, 0.4, 63)];
        let fwd = |cx: &Cx, v: &[Vec<T>]| {
            let mut y = vec![T::ZERO; orows * ky];
            cv.fwd(cx, &v[0], &segs, &v[1], &v[2], &mut y);
            y
        };
        let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
            let (mut dx, mut dw, mut db) = (vec![T::ZERO; rows * kx], vec![T::ZERO; v[1].len()], vec![T::ZERO; cv.cout]);
            cv.bwd(cx, &v[0], &segs, &v[1], dy, Some(&mut dx), &mut dw, &mut db);
            vec![dx, dw, db]
        };
        grad_check("conv2d", &inputs, &[0, 1, 2], &fwd, &bwd);
    }
}

#[test]
fn conv2d_gradients() {
    case::<f64>();
    case::<f32>();
}
