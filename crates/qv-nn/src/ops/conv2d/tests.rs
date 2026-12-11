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

/// The direct one-channel kernels and the parallel col2im give the GEMM path's and the serial
/// scatter's bits.
#[test]
fn fast_paths_match_reference_bits() {
    use crate::pool::Pool;
    let pool = Pool::new(3);
    let cx = Cx::new(Some(&pool));
    for (cin, co, fi) in [(1, 32, 20), (3, 16, 11)] {
        let cv = Conv2d { block: 5, ..Conv2d::new(cin, co, fi) };
        let segs = packed(&[13, 2, 30, 4, 9]);
        let (rows, orows, fo, k) = (total(&segs), total(&Conv2d::out_segs(&segs)), cv.f_out(), cin * 9);
        let (x, w, b) = (randn::<f32>(rows * fi * cin, 1.0, 1), randn::<f32>(co * k, 0.5, 2), randn::<f32>(co, 0.5, 3));
        let (mut y1, mut y2) = (vec![0f32; orows * fo * co], vec![0f32; orows * fo * co]);
        cv.fwd(&cx, &x, &segs, &w, &b, &mut y1);
        cv.fwd_gemm(&cx, &x, &segs, &w, &b, &mut y2, &mut Vec::new());
        assert_eq!(y1, y2);
        let dy = randn::<f32>(orows * fo * co, 1.0, 4);
        let (mut dw1, mut db) = (randn::<f32>(co * k, 0.1, 5), vec![0f32; co]);
        let mut dw2 = dw1.clone();
        let mut dx1 = vec![f32::NAN; rows * fi * cin];
        cv.bwd_buf(&cx, &x, &segs, &w, &dy, Some((&mut dx1, false)), &mut dw1, &mut db, [&mut Vec::new(), &mut Vec::new()]);
        let mut dx2 = vec![0f32; rows * fi * cin];
        let (mut cols, mut dcols) = (vec![0f32; cv.block * fo * k], vec![0f32; cv.block * fo * k]);
        for (g, o, t0, n) in cv.plan(&segs) {
            let np = n * fo;
            let dyb = &dy[(o.start + t0) * fo * co..][..np * co];
            cv.im2col(&cx, &x, g, t0, n, &mut cols);
            f32::gemm(&cx, Dims { m: co, n: k, k: np }, View::t(dyb, co), View::n(&cols, k), &mut dw2, k, true);
            f32::gemm(&cx, Dims { m: np, n: k, k: co }, View::n(dyb, co), View::n(&w, k), &mut dcols, k, false);
            for (p, col) in dcols[..np * k].chunks_exact(k).enumerate() {
                let (t, f) = (t0 + p / fo, p % fo);
                for kt in 0..3 {
                    for kf in 0..3 {
                        let dst = &mut dx2[(g.start + 2 * t + kt) * fi * cin + (2 * f + kf) * cin..][..cin];
                        for (c, d) in dst.iter_mut().enumerate() {
                            *d += col[c * 9 + kt * 3 + kf];
                        }
                    }
                }
            }
        }
        assert_eq!(dw1, dw2);
        assert_eq!(dx1, dx2);
    }
}

/// Empty segments (first, middle, last) change no bits of y, dW, db or dx.
#[test]
fn empty_segments_are_skipped() {
    for (cin, co, fi) in [(1, 16, 11), (3, 16, 11)] {
        let cv = Conv2d::new(cin, co, fi);
        let run = |lens: &[usize]| {
            let segs = packed(lens);
            let (rows, orows, fo) = (total(&segs), total(&Conv2d::out_segs(&segs)), cv.f_out());
            let (x, w, b) = (randn::<f32>(rows * fi * cin, 1.0, 1), randn::<f32>(co * cin * 9, 0.5, 2), randn::<f32>(co, 0.5, 3));
            let mut y = vec![0f32; orows * fo * co];
            cv.fwd(&Cx::serial(), &x, &segs, &w, &b, &mut y);
            let dy = randn::<f32>(y.len(), 1.0, 4);
            let (mut dw, mut db, mut dx) = (vec![0f32; w.len()], vec![0f32; co], vec![0f32; x.len()]);
            cv.bwd(&Cx::serial(), &x, &segs, &w, &dy, Some(&mut dx), &mut dw, &mut db);
            (y, dw, db, dx)
        };
        assert_eq!(run(&[0, 9, 0, 7, 0]), run(&[9, 7]), "cin {cin}");
    }
}
