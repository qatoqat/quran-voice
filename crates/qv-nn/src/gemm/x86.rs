//! AVX-512F and AVX2+FMA register tiles. Each output is one fused multiply-add chain in ascending k,
//! started from zero or from C, so tiles, k blocks, thread counts and these two ISAs all give the
//! same bits.

use super::{Kern, NR};
use std::arch::x86_64::*;

pub(crate) const MR512: usize = 8;
pub(crate) const MR256: usize = 3;

/// R rows × P panels of 32 columns, two zmm per panel row. `a` is [k][MR512]; row p of panel j
/// of B is the 32 values at `b + j·bs + p·bk`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile512<const R: usize, const P: usize>(k: usize, a: *const f32, b: *const f32, bs: usize, bk: usize, c: *mut f32, ldc: usize, acc: bool) {
    unsafe {
        let mut t = [[[_mm512_setzero_ps(); 2]; P]; R];
        if acc {
            for (i, row) in t.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    let p = c.add(i * ldc + j * NR);
                    *v = [_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16))];
                }
            }
        }
        for p in 0..k {
            let mut w = [[_mm512_setzero_ps(); 2]; P];
            for (j, w) in w.iter_mut().enumerate() {
                let q = b.add(j * bs + p * bk);
                *w = [_mm512_loadu_ps(q), _mm512_loadu_ps(q.add(16))];
            }
            for (i, row) in t.iter_mut().enumerate() {
                let x = _mm512_set1_ps(*a.add(p * MR512 + i));
                for (v, w) in row.iter_mut().zip(&w) {
                    v[0] = _mm512_fmadd_ps(x, w[0], v[0]);
                    v[1] = _mm512_fmadd_ps(x, w[1], v[1]);
                }
            }
        }
        for (i, row) in t.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let p = c.add(i * ldc + j * NR);
                _mm512_storeu_ps(p, v[0]);
                _mm512_storeu_ps(p.add(16), v[1]);
            }
        }
    }
}

/// Eight rows of A (`ld` apart) × columns 0..kc packed as [kc][8]: 8×16 blocks transposed in
/// registers, the last kc % 16 columns one by one.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_n8(a: &[f32], ld: usize, kc: usize, dst: &mut [f32]) {
    assert!(a.len() >= 7 * ld + kc && dst.len() >= kc * 8);
    let full = kc / 16 * 16;
    unsafe {
        let (s, d) = (a.as_ptr(), dst.as_mut_ptr());
        for p in (0..full).step_by(16) {
            let r: [__m512; 8] = std::array::from_fn(|i| _mm512_loadu_ps(s.add(i * ld + p)));
            let t: [__m512d; 8] = std::array::from_fn(|i| {
                let (x, y) = (r[2 * (i / 2 % 4)], r[2 * (i / 2 % 4) + 1]);
                _mm512_castps_pd(if i % 2 == 0 { _mm512_unpacklo_ps(x, y) } else { _mm512_unpackhi_ps(x, y) })
            });
            // u[j] (j < 4): column 4l + j of rows 0..4 in lane l; u[4 + j]: rows 4..8.
            let mut u = [_mm512_setzero_ps(); 8];
            for h in 0..2 {
                let (a0, a1, b0, b1) = (t[4 * h], t[4 * h + 2], t[4 * h + 1], t[4 * h + 3]);
                u[4 * h] = _mm512_castpd_ps(_mm512_unpacklo_pd(a0, a1));
                u[4 * h + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(a0, a1));
                u[4 * h + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(b0, b1));
                u[4 * h + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(b0, b1));
            }
            for j in [0, 2] {
                let (lo, hi) = (u[j], u[4 + j]);
                let (lo1, hi1) = (u[j + 1], u[5 + j]);
                let x01 = _mm512_shuffle_f32x4::<0x44>(lo, hi);
                let y01 = _mm512_shuffle_f32x4::<0x44>(lo1, hi1);
                let x23 = _mm512_shuffle_f32x4::<0xEE>(lo, hi);
                let y23 = _mm512_shuffle_f32x4::<0xEE>(lo1, hi1);
                // Columns 4m + j and 4m + j + 1 land at d + (p + 4m + j)·8.
                let q = d.add((p + j) * 8);
                _mm512_storeu_ps(q, _mm512_shuffle_f32x4::<0x88>(x01, y01));
                _mm512_storeu_ps(q.add(32), _mm512_shuffle_f32x4::<0xDD>(x01, y01));
                _mm512_storeu_ps(q.add(64), _mm512_shuffle_f32x4::<0x88>(x23, y23));
                _mm512_storeu_ps(q.add(96), _mm512_shuffle_f32x4::<0xDD>(x23, y23));
            }
        }
        for p in full..kc {
            for i in 0..8 {
                *d.add(p * 8 + i) = *s.add(i * ld + p);
            }
        }
    }
}

/// As tile512 with four ymm per panel row and `a` as [k][MR256].
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile256<const R: usize, const P: usize>(k: usize, a: *const f32, b: *const f32, bs: usize, bk: usize, c: *mut f32, ldc: usize, acc: bool) {
    unsafe {
        let mut t = [[[_mm256_setzero_ps(); 4]; P]; R];
        if acc {
            for (i, row) in t.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    let p = c.add(i * ldc + j * NR);
                    *v = std::array::from_fn(|h| _mm256_loadu_ps(p.add(8 * h)));
                }
            }
        }
        for p in 0..k {
            let mut w = [[_mm256_setzero_ps(); 4]; P];
            for (j, w) in w.iter_mut().enumerate() {
                let q = b.add(j * bs + p * bk);
                *w = std::array::from_fn(|h| _mm256_loadu_ps(q.add(8 * h)));
            }
            for (i, row) in t.iter_mut().enumerate() {
                let x = _mm256_set1_ps(*a.add(p * MR256 + i));
                for (v, w) in row.iter_mut().zip(&w) {
                    for h in 0..4 {
                        v[h] = _mm256_fmadd_ps(x, w[h], v[h]);
                    }
                }
            }
        }
        for (i, row) in t.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let p = c.add(i * ldc + j * NR);
                for (h, &v) in v.iter().enumerate() {
                    _mm256_storeu_ps(p.add(8 * h), v);
                }
            }
        }
    }
}

/// The tile for `r` rows with the most panels its accumulators allow, its panel count, and the
/// one-panel tile for leftover panels.
pub(crate) fn kernels512(r: usize) -> (Kern, usize, Kern) {
    match r {
        1 => (tile512::<1, 4>, 4, tile512::<1, 1>),
        2 => (tile512::<2, 2>, 2, tile512::<2, 1>),
        3 => (tile512::<3, 2>, 2, tile512::<3, 1>),
        4 => (tile512::<4, 1>, 1, tile512::<4, 1>),
        5 => (tile512::<5, 1>, 1, tile512::<5, 1>),
        6 => (tile512::<6, 1>, 1, tile512::<6, 1>),
        7 => (tile512::<7, 1>, 1, tile512::<7, 1>),
        8 => (tile512::<8, 1>, 1, tile512::<8, 1>),
        _ => unreachable!("tile of {r} rows"),
    }
}

pub(crate) fn kernels256(r: usize) -> (Kern, usize, Kern) {
    match r {
        1 => (tile256::<1, 2>, 2, tile256::<1, 1>),
        2 => (tile256::<2, 1>, 1, tile256::<2, 1>),
        3 => (tile256::<3, 1>, 1, tile256::<3, 1>),
        _ => unreachable!("tile of {r} rows"),
    }
}
