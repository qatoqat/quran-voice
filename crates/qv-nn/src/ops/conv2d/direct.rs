//! The one-channel conv (conv1) without im2col: 9 taps per position, vectorised across output
//! channels, each output one ascending chain as the GEMM path computes it, so results match it
//! bit for bit.

use super::super::par::{Out, blocks};
#[cfg(target_arch = "x86_64")]
use super::super::par::f32s;
use super::super::{Cx, Seg};
use super::Conv2d;
use crate::real::Real;

/// The 9 input values under output position (t, f) of segment `g`.
#[inline(always)]
fn taps<T: Real>(x: &[T], fi: usize, g: Seg, t: usize, f: usize) -> [T; 9] {
    std::array::from_fn(|j| x[(g.start + 2 * t + j / 3) * fi + 2 * f + j % 3])
}

/// y[pos][co] = (Σⱼ tapⱼ·w[co][j]) + b[co], parallel over output rows.
pub(super) fn fwd<T: Real>(cv: &Conv2d, cx: &Cx, x: &[T], segs: &[Seg], w: &[T], b: &[T], y: &mut [T]) {
    let (fo, fi, co) = (cv.f_out(), cv.f_in, cv.cout);
    let wt: Vec<T> = (0..9 * co).map(|i| w[(i % co) * 9 + i / co]).collect();
    let out = Out::new(y);
    for (g, o) in segs.iter().zip(Conv2d::out_segs(segs)) {
        blocks(cx, o.len, 16, &|lo, hi| {
            // SAFETY: blocks of output rows are disjoint.
            let y = unsafe { out.slice((o.start + lo) * fo * co, (hi - lo) * fo * co) };
            for (p, yr) in y.chunks_exact_mut(co).enumerate() {
                let tp = taps(x, fi, *g, lo + p / fo, p % fo);
                #[cfg(target_arch = "x86_64")]
                if simd::<T>(co) {
                    let (t, w, b) = (f32s(&tp).unwrap(), f32s(&wt).unwrap(), f32s(b).unwrap());
                    // SAFETY: T is f32 (simd), AVX-512F present, co a multiple of 16.
                    unsafe { x86::fwd_pos(t.try_into().unwrap(), w, b, yr.as_mut_ptr().cast(), co) };
                    continue;
                }
                yr.fill(T::ZERO);
                for (j, &tj) in tp.iter().enumerate() {
                    for (o, &w) in yr.iter_mut().zip(&wt[j * co..][..co]) {
                        *o = tj.fma(w, *o);
                    }
                }
                super::super::par::add(b, yr);
            }
        });
    }
}

/// dw[co][j] += Σ over positions in order of dy[pos][co]·tapⱼ, one task per 16 channels.
pub(super) fn dw<T: Real>(cv: &Conv2d, cx: &Cx, x: &[T], segs: &[Seg], dy: &[T], dw: &mut [T]) {
    let co = cv.cout;
    if co.is_multiple_of(16) {
        dw_chunks::<T, 16>(cv, cx, x, segs, dy, dw);
    } else {
        dw_chunks::<T, 1>(cv, cx, x, segs, dy, dw);
    }
}

fn dw_chunks<T: Real, const C: usize>(cv: &Conv2d, cx: &Cx, x: &[T], segs: &[Seg], dy: &[T], dw: &mut [T]) {
    let (fo, fi, co) = (cv.f_out(), cv.f_in, cv.cout);
    let outs = Conv2d::out_segs(segs);
    let out = Out::new(dw);
    cx.run(co / C, &|task| {
        let c0 = task * C;
        // SAFETY: each task owns channels c0..c0 + C, rows of dw.
        let dw = unsafe { out.slice(c0 * 9, C * 9) };
        let mut acc: [[T; C]; 9] = std::array::from_fn(|j| std::array::from_fn(|c| dw[c * 9 + j]));
        #[cfg(target_arch = "x86_64")]
        if C == 16 && simd::<T>(co) {
            let (x, dy) = (f32s(x).unwrap(), f32s(dy).unwrap());
            // SAFETY: as in fwd; acc is 9×16 f32.
            unsafe { x86::dw16(x, fi, fo, co, c0, segs, &outs, dy, acc.as_mut_ptr().cast()) };
        } else {
            dw_scalar(x, fi, fo, co, c0, segs, &outs, dy, &mut acc);
        }
        #[cfg(not(target_arch = "x86_64"))]
        dw_scalar(x, fi, fo, co, c0, segs, &outs, dy, &mut acc);
        for (j, a) in acc.iter().enumerate() {
            for (c, &v) in a.iter().enumerate() {
                dw[c * 9 + j] = v;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn dw_scalar<T: Real, const C: usize>(x: &[T], fi: usize, fo: usize, co: usize, c0: usize, segs: &[Seg], outs: &[Seg], dy: &[T], acc: &mut [[T; C]; 9]) {
        for (g, o) in segs.iter().zip(outs) {
            for t in 0..o.len {
                for f in 0..fo {
                    let tp = taps(x, fi, *g, t, f);
                    let d: &[T; C] = dy[((o.start + t) * fo + f) * co + c0..][..C].try_into().unwrap();
                    for (a, &tj) in acc.iter_mut().zip(&tp) {
                        for (a, &d) in a.iter_mut().zip(d) {
                            *a = d.fma(tj, *a);
                        }
                    }
                }
            }
        }
}

#[cfg(target_arch = "x86_64")]
fn simd<T: 'static>(co: usize) -> bool {
    co.is_multiple_of(16) && f32s::<T>(&[]).is_some() && is_x86_feature_detected!("avx512f")
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::super::Seg;
    use std::arch::x86_64::*;

    /// One output position: 16 channels at a time, the 9-tap chain in a register, then + b.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn fwd_pos(tp: &[f32; 9], wt: &[f32], b: &[f32], y: *mut f32, co: usize) {
        assert!(wt.len() >= 9 * co && b.len() >= co);
        for c in (0..co).step_by(16) {
            // SAFETY: wt holds 9 rows of co, b and y co values.
            unsafe {
                let mut v = _mm512_setzero_ps();
                for (j, &t) in tp.iter().enumerate() {
                    v = _mm512_fmadd_ps(_mm512_set1_ps(t), _mm512_loadu_ps(wt.as_ptr().add(j * co + c)), v);
                }
                _mm512_storeu_ps(y.add(c), _mm512_add_ps(v, _mm512_loadu_ps(b.as_ptr().add(c))));
            }
        }
    }

    /// Channels c0..c0+16 of dw as 9 accumulators [j][16] over every position in order.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn dw16(x: &[f32], fi: usize, fo: usize, co: usize, c0: usize, segs: &[Seg], outs: &[Seg], dy: &[f32], acc: *mut f32) {
        unsafe {
            let mut a: [__m512; 9] = std::array::from_fn(|j| _mm512_loadu_ps(acc.add(16 * j)));
            for (g, o) in segs.iter().zip(outs).filter(|(_, o)| o.len > 0) {
                assert!((g.start + 2 * o.len + 1) * fi <= x.len() && (o.end() * fo) * co <= dy.len());
                for t in 0..o.len {
                    let xr = x.as_ptr().add((g.start + 2 * t) * fi);
                    let dr = dy.as_ptr().add((o.start + t) * fo * co + c0);
                    for f in 0..fo {
                        let d = _mm512_loadu_ps(dr.add(f * co));
                        for (j, a) in a.iter_mut().enumerate() {
                            *a = _mm512_fmadd_ps(d, _mm512_set1_ps(*xr.add((j / 3) * fi + 2 * f + j % 3)), *a);
                        }
                    }
                }
            }
            for (j, a) in a.iter().enumerate() {
                _mm512_storeu_ps(acc.add(16 * j), *a);
            }
        }
    }
}
