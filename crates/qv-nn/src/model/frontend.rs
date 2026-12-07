//! fbank → conv1 (1→C, 3×3 stride 2) → GELU → conv2 (C→C) → GELU → proj → LayerNorm, channels
//! last throughout.

use super::layout::NetP;
use super::sub::{Grow, NormS, fit, two};
use super::Config;
use crate::ops::conv2d::Conv2d;
use crate::ops::{Cx, Seg, act, total};
use crate::real::Real;

#[derive(Default)]
pub struct FrontS<T> {
    c1: Grow<T>,
    g1: Grow<T>,
    c2: Grow<T>,
    g2: Grow<T>,
    p: Grow<T>,
    /// `n.y` is the frontend's output.
    pub n: NormS<T>,
    d1: Grow<T>,
    d2: Grow<T>,
    cols: Vec<T>,
    dcols: Vec<T>,
}

fn convs(c: &Config) -> (Conv2d, Conv2d) {
    let c1 = Conv2d::new(1, c.channels, c.n_mels);
    let c2 = Conv2d::new(c.channels, c.channels, c1.f_out());
    (c1, c2)
}

/// `x` fbank rows×n_mels in segments `segs` (10 ms) → `s.n.y` rows×d (40 ms).
pub(crate) fn fwd<T: Real>(cx: &Cx, c: &Config, np: &NetP, p: &[T], x: &[T], segs: &[Seg], s: &mut FrontS<T>) {
    let (k1, k2) = convs(c);
    let s1 = Conv2d::out_segs(segs);
    let n1 = total(&s1) * k1.f_out() * c.channels;
    k1.fwd_buf(cx, x, segs, &p[np.conv1.w.clone()], &p[np.conv1.b.clone()], fit(&mut s.c1, n1), &mut s.cols);
    act::gelu_fwd(cx, &s.c1, fit(&mut s.g1, n1));
    let s2 = Conv2d::out_segs(&s1);
    let n2 = total(&s2) * k2.f_out() * c.channels;
    k2.fwd_buf(cx, &s.g1, &s1, &p[np.conv2.w.clone()], &p[np.conv2.b.clone()], fit(&mut s.c2, n2), &mut s.cols);
    act::gelu_fwd(cx, &s.c2, fit(&mut s.g2, n2));
    np.proj.fwd(cx, p, &s.g2, fit(&mut s.p, total(&s2) * c.d));
    np.in_norm.fwd(cx, p, &s.p, &mut s.n);
}

/// Adds the frontend's parameter gradients from dL/d(output) `dh`; the fbank needs none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bwd<T: Real>(cx: &Cx, c: &Config, np: &NetP, p: &[T], g: &mut [T], x: &[T], segs: &[Seg], s: &mut FrontS<T>, dh: &[T]) {
    let (k1, k2) = convs(c);
    let s1 = Conv2d::out_segs(segs);
    let dp = fit(&mut s.d2, s.p.len());
    np.in_norm.bwd(cx, p, g, &s.p, &s.n, dh, dp, false);
    let dg2 = fit(&mut s.d1, s.g2.len());
    np.proj.bwd(cx, p, g, &s.g2, dp, Some(&mut *dg2));
    let dc2 = fit(&mut s.d2, s.c2.len());
    act::gelu_bwd_set(cx, &s.c2, dg2, dc2);
    let dg1 = fit(&mut s.d1, s.g1.len());
    let (dw, db) = two(g, &np.conv2.w, &np.conv2.b);
    k2.bwd_buf(cx, &s.g1, &s1, &p[np.conv2.w.clone()], dc2, Some((&mut *dg1, false)), dw, db, [&mut s.cols, &mut s.dcols]);
    let dc1 = fit(&mut s.d2, s.c1.len());
    act::gelu_bwd_set(cx, &s.c1, dg1, dc1);
    let (dw, db) = two(g, &np.conv1.w, &np.conv1.b);
    k1.bwd_buf(cx, x, segs, &p[np.conv1.w.clone()], dc1, None, dw, db, [&mut s.cols, &mut s.dcols]);
}
