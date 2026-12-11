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
