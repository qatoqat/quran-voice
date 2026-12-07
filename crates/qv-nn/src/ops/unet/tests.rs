use super::*;
use crate::check::{grad_check, randn};
use crate::ops::{packed, total};

fn case<T: Real>() {
    let segs = packed(&[5, 4, 1, 8]);
    let (rows, d) = (total(&segs), 3);
    let prows = total(&pooled(&segs));
    let fwd = |cx: &Cx, v: &[Vec<T>]| {
        let mut y = vec![T::ZERO; prows * d];
        pool2_fwd(cx, &v[0], d, &segs, &mut y);
        y
    };
    let bwd = |cx: &Cx, _: &[Vec<T>], dy: &[T]| {
        let mut dx = vec![T::ZERO; rows * d];
        pool2_bwd(cx, dy, d, &segs, &mut dx);
        vec![dx]
    };
    grad_check("pool2", &[randn(rows * d, 1.0, 31)], &[0], &fwd, &bwd);
    for mode in [Up::Aligned, Up::Shifted] {
        let fwd = |cx: &Cx, v: &[Vec<T>]| {
            let mut y = vec![T::ZERO; rows * d];
            up2_fwd(cx, &v[0], d, &segs, mode, &mut y);
            y
        };
        let bwd = |cx: &Cx, _: &[Vec<T>], dy: &[T]| {
            let mut dx = vec![T::ZERO; prows * d];
            up2_bwd(cx, dy, d, &segs, mode, &mut dx);
            vec![dx]
        };
        grad_check(&format!("up2 {mode:?}"), &[randn(prows * d, 1.0, 32)], &[0], &fwd, &bwd);
    }
    let widths = [3, 1, 4];
    let n = 70;
    let fwd = |cx: &Cx, v: &[Vec<T>]| {
        let mut y = vec![T::ZERO; n * 8];
        concat_fwd(cx, &[&v[0], &v[1], &v[2]], &widths, &mut y);
        y
    };
    let bwd = |cx: &Cx, _: &[Vec<T>], dy: &[T]| {
        let mut g: Vec<Vec<T>> = widths.iter().map(|w| vec![T::ZERO; n * w]).collect();
        let mut refs: Vec<&mut [T]> = g.iter_mut().map(|v| &mut v[..]).collect();
        concat_bwd(cx, dy, &widths, &mut refs);
        g
    };
    let inputs: Vec<Vec<T>> = widths.iter().enumerate().map(|(i, w)| randn(n * w, 1.0, 40 + i as u64)).collect();
    grad_check("concat", &inputs, &[0, 1, 2], &fwd, &bwd);
}

#[test]
fn unet_gradients() {
    case::<f64>();
    case::<f32>();
}

#[test]
fn pooling_and_shift_layout() {
    let segs = packed(&[5]);
    let x: Vec<f64> = (0..5).map(|v| v as f64).collect();
    let mut p = vec![0.0; 3];
    pool2_fwd(&Cx::serial(), &x, 1, &segs, &mut p);
    assert_eq!(p, [0.5, 2.5, 4.0]);
    let (mut a, mut s) = (vec![0.0; 5], vec![0.0; 5]);
    up2_fwd(&Cx::serial(), &p, 1, &segs, Up::Aligned, &mut a);
    up2_fwd(&Cx::serial(), &p, 1, &segs, Up::Shifted, &mut s);
    assert_eq!(a, [0.5, 0.5, 2.5, 2.5, 4.0]);
    // Pooled row j = mean(2j, 2j+1) is complete at frame 2j+1 and first used there.
    assert_eq!(s, [0.0, 0.5, 0.5, 2.5, 2.5]);
}
