//! The BF16 tile and the f32 → bf16 pair conversions.

use super::{MR, NR};
use std::arch::x86_64::*;
use std::mem::transmute;

pub(super) type Tile = unsafe fn(usize, *const u32, *const u32, *mut f32, usize, bool);

/// R rows × 32 columns: per k pair, two zmm of B pairs and one broadcast A pair per row.
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn tile<const R: usize>(kp: usize, a: *const u32, b: *const u32, c: *mut f32, ldc: usize, acc: bool) {
    unsafe {
        let mut t = [[_mm512_setzero_ps(); 2]; R];
        if acc {
            for (i, v) in t.iter_mut().enumerate() {
                *v = [_mm512_loadu_ps(c.add(i * ldc)), _mm512_loadu_ps(c.add(i * ldc + 16))];
            }
        }
        for p in 0..kp {
            let w0: __m512bh = transmute(_mm512_loadu_si512(b.add(p * NR).cast()));
            let w1: __m512bh = transmute(_mm512_loadu_si512(b.add(p * NR + 16).cast()));
            for (i, v) in t.iter_mut().enumerate() {
                let x: __m512bh = transmute(_mm512_set1_epi32(*a.add(p * MR + i) as i32));
                v[0] = _mm512_dpbf16_ps(v[0], x, w0);
                v[1] = _mm512_dpbf16_ps(v[1], x, w1);
            }
        }
        for (i, v) in t.iter().enumerate() {
            _mm512_storeu_ps(c.add(i * ldc), v[0]);
            _mm512_storeu_ps(c.add(i * ldc + 16), v[1]);
        }
    }
}

/// 2n consecutive values → n pairs (bf16 in memory order is pair order).
#[target_feature(enable = "avx512f,avx512bf16")]
pub(super) unsafe fn convert(src: &[f32], dst: &mut [u32]) {
    assert!(src.len() == 2 * dst.len() && dst.len().is_multiple_of(16));
    for (i, d) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        unsafe {
            let s = src.as_ptr().add(32 * i);
            let v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(s.add(16)), _mm512_loadu_ps(s));
            _mm512_storeu_si512(d.as_mut_ptr().cast(), transmute::<__m512bh, __m512i>(v));
        }
    }
}

/// dst[c] = pair(s0[c], s1[c]) for 16·m columns.
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
pub(super) unsafe fn interleave(s0: &[f32], s1: &[f32], dst: &mut [u32]) {
    assert!(s0.len() == dst.len() && s1.len() == dst.len() && dst.len().is_multiple_of(16));
    let idx = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8, 23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    for c in (0..dst.len()).step_by(16) {
        unsafe {
            let v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(s1.as_ptr().add(c)), _mm512_loadu_ps(s0.as_ptr().add(c)));
            let v = _mm512_permutexvar_epi16(idx, transmute::<__m512bh, __m512i>(v));
            _mm512_storeu_si512(dst.as_mut_ptr().add(c).cast(), v);
        }
    }
}

pub(super) fn tiles(r: usize) -> Tile {
    [tile::<1>, tile::<2>, tile::<3>, tile::<4>, tile::<5>, tile::<6>, tile::<7>, tile::<8>][r - 1]
}
