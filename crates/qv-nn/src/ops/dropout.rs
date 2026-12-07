//! Inverted dropout with counter-hashed masks that the backward regenerates instead of storing.
//! f32 rows hash 32 columns per AVX-512 step; every path gives the same mask bits.

use super::Cx;
use super::par::{Out, blocks};
use crate::real::Real;
use crate::rng::hash4;
#[cfg(target_arch = "x86_64")]
use crate::rng::splitmix64;
#[cfg(target_arch = "x86_64")]
use std::any::TypeId;

/// Inverted dropout: kept values are scaled by 1/(1 − p). The mask of element (row, col) is a hash
/// of (seed, site, global row, col), so a forward, its backward and a recompute agree on any thread.
#[derive(Clone, Copy, Debug)]
pub struct Dropout {
    pub p: f64,
    pub seed: u64,
    /// Which dropout in the network; distinct sites draw independent masks.
    pub site: u64,
}

/// How a row is written: `y = v`, `y += v` or `x ← v` in place.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Set,
    Add,
    InPlace,
}

impl Dropout {
    /// One hash serves four columns, 16 bits each.
    #[inline(always)]
    fn keep(&self, threshold: u32, row: usize, col: usize) -> bool {
        let h = hash4(self.seed, self.site, row as u64, (col / 4) as u64);
        ((h >> (16 * (col % 4))) & 0xFFFF) as u32 >= threshold
    }

    #[cfg(target_arch = "x86_64")]
    /// hash4 up to its last level, which only the column changes.
    fn row_hash(&self, row: usize) -> u64 {
        splitmix64(splitmix64(splitmix64(self.seed) ^ self.site) ^ row as u64)
    }

    /// Rows×width from global row `row0`: v = mask ⊙ (x·k)/(1 − p), written per `mode` (`x` is
    /// unused in place).
    #[allow(clippy::too_many_arguments)]
    fn run<T: Real>(&self, cx: &Cx, row0: usize, width: usize, k: f64, x: &[T], y: &mut [T], mode: Mode) {
        let rows = y.len() / width.max(1);
        let out = Out::new(y);
        blocks(cx, rows, 64, &|lo, hi| {
            // SAFETY: blocks of rows are disjoint.
            let y = unsafe { out.slice(lo * width, (hi - lo) * width) };
            for (r, y) in y.chunks_exact_mut(width).enumerate() {
                let src: &[T] = if mode == Mode::InPlace { &[] } else { &x[(lo + r) * width..][..width] };
                self.row(row0 + lo + r, k, src, y, mode);
            }
        });
    }

    /// One row of `run`.
    fn row<T: Real>(&self, row: usize, k: f64, src: &[T], y: &mut [T], mode: Mode) {
        let (width, scale) = (y.len(), T::of(1.0 / (1.0 - self.p)));
        let threshold = (self.p * 65536.0).round() as u32;
        let (kt, scaled) = (T::of(k), k != 1.0);
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut done = 0;
        #[cfg(target_arch = "x86_64")]
        if threshold <= 0xFFFF && simd_ok::<T>() {
            let sp = if mode == Mode::InPlace { y.as_ptr() } else { src.as_ptr() };
            // SAFETY: T is f32 (simd_ok) and the CPU has AVX-512 F/DQ/BW; both rows hold `width`.
            done = unsafe { x86::row(self.row_hash(row), threshold as u16, scale.f64() as f32, kt.f64() as f32, scaled, sp.cast(), y.as_mut_ptr().cast(), width, mode == Mode::Add) };
        }
        for col in done..width {
            let s = if mode == Mode::InPlace { y[col] } else { src[col] };
            let s = if scaled { s * kt } else { s };
            let v = if self.keep(threshold, row, col) { s * scale } else { T::ZERO };
            y[col] = if mode == Mode::Add { y[col] + v } else { v };
        }
    }

    /// `x` (one row, global index `row`) ← mask ⊙ x / (1 − p), for loops that fuse it.
    pub(crate) fn row_in_place<T: Real>(&self, row: usize, x: &mut [T]) {
        self.row(row, 1.0, &[], x, Mode::InPlace);
    }

    /// `x`, `y` rows×width; `row0` is the global index of the first row.
    pub fn fwd<T: Real>(&self, cx: &Cx, row0: usize, width: usize, x: &[T], y: &mut [T]) {
        assert_eq!(x.len(), y.len());
        self.run(cx, row0, width, 1.0, x, y, Mode::Set);
    }

    /// dx += mask ⊙ dy / (1 − p).
    pub fn bwd<T: Real>(&self, cx: &Cx, row0: usize, width: usize, dy: &[T], dx: &mut [T]) {
        assert_eq!(dy.len(), dx.len());
        self.run(cx, row0, width, 1.0, dy, dx, Mode::Add);
    }

    /// y = mask ⊙ (x·k) / (1 − p): a scaled residual gradient through the mask in one pass.
    pub fn scaled<T: Real>(&self, cx: &Cx, row0: usize, width: usize, k: f64, x: &[T], y: &mut [T]) {
        assert_eq!(x.len(), y.len());
        self.run(cx, row0, width, k, x, y, Mode::Set);
    }

    /// x ← mask ⊙ x / (1 − p): the forward in place, or the backward of a gradient in place.
    pub fn in_place<T: Real>(&self, cx: &Cx, row0: usize, width: usize, x: &mut [T]) {
        self.run(cx, row0, width, 1.0, &[], x, Mode::InPlace);
    }
}

#[cfg(target_arch = "x86_64")]
fn simd_ok<T: 'static>() -> bool {
    TypeId::of::<T>() == TypeId::of::<f32>() && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq") && is_x86_feature_detected!("avx512bw")
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// 32 columns per step: 8 lanes of the last splitmix64 level give 32 16-bit draws in column
    /// order. Returns how many columns were done (a multiple of 32).
    #[target_feature(enable = "avx512f,avx512dq,avx512bw")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn row(hr: u64, threshold: u16, scale: f32, k: f32, scaled: bool, src: *const f32, dst: *mut f32, width: usize, add: bool) -> usize {
        let full = width / 32 * 32;
        let (c0, m1, m2) = (_mm512_set1_epi64(0x9E37_79B9_7F4A_7C15u64 as i64), _mm512_set1_epi64(0xBF58_476D_1CE4_E5B9u64 as i64), _mm512_set1_epi64(0x94D0_49BB_1331_11EBu64 as i64));
        let (hv, lane, th) = (_mm512_set1_epi64(hr as i64), _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi16(threshold as i16));
        let (sv, kv) = (_mm512_set1_ps(scale), _mm512_set1_ps(k));
        for c in (0..full).step_by(32) {
            let col4 = _mm512_add_epi64(_mm512_set1_epi64((c / 4) as i64), lane);
            let mut x = _mm512_add_epi64(_mm512_xor_si512(hv, col4), c0);
            x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64::<30>(x)), m1);
            x = _mm512_mullo_epi64(_mm512_xor_si512(x, _mm512_srli_epi64::<27>(x)), m2);
            x = _mm512_xor_si512(x, _mm512_srli_epi64::<31>(x));
            let keep = _mm512_cmpge_epu16_mask(x, th);
            for h in 0..2 {
                let m = (keep >> (16 * h)) as __mmask16;
                // SAFETY (caller): both rows hold `width` floats.
                unsafe {
                    let mut v = _mm512_loadu_ps(src.add(c + 16 * h));
                    if scaled {
                        v = _mm512_mul_ps(v, kv);
                    }
                    v = _mm512_maskz_mul_ps(m, v, sv);
                    let d = dst.add(c + 16 * h);
                    if add {
                        v = _mm512_add_ps(_mm512_loadu_ps(d), v);
                    }
                    _mm512_storeu_ps(d, v);
                }
            }
        }
        full
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};

    fn case<T: Real>() {
        let drop = Dropout { p: 0.3, seed: 9, site: 2 };
        for (rows, w) in [(130, 7), (40, 96)] {
            let fwd = |cx: &Cx, v: &[Vec<T>]| {
                let mut y = vec![T::ZERO; rows * w];
                drop.fwd(cx, 11, w, &v[0], &mut y);
                y
            };
            let bwd = |cx: &Cx, _: &[Vec<T>], dy: &[T]| {
                let mut dx = vec![T::ZERO; rows * w];
                drop.bwd(cx, 11, w, dy, &mut dx);
                vec![dx]
            };
            grad_check("dropout", &[randn(rows * w, 1.0, 10)], &[0], &fwd, &bwd);
        }
    }

    #[test]
    fn dropout_gradients() {
        case::<f64>();
        case::<f32>();
    }

    #[test]
    fn dropout_rate_and_rows() {
        let drop = Dropout { p: 0.1, seed: 1, site: 0 };
        let (rows, w) = (2000, 96);
        let x = vec![1f32; rows * w];
        let mut y = vec![0f32; rows * w];
        drop.fwd(&Cx::serial(), 0, w, &x, &mut y);
        let kept = y.iter().filter(|&&v| v != 0.0).count() as f64 / (rows * w) as f64;
        assert!((kept - 0.9).abs() < 0.003, "kept {kept}");
        assert!(y.iter().all(|&v| v == 0.0 || (v - 1.0 / 0.9).abs() < 1e-6));
        // A row's mask depends on its global index only.
        let mut tail = vec![0f32; 10 * w];
        drop.fwd(&Cx::serial(), 1990, w, &x[..10 * w], &mut tail);
        assert_eq!(tail[..], y[1990 * w..]);
        let mut z = x.clone();
        drop.in_place(&Cx::serial(), 0, w, &mut z);
        assert_eq!(z, y);
    }

    /// Every path against the per-element definition, for widths with and without a scalar tail.
    #[test]
    fn masks_match_hash4() {
        for (w, k) in [(768, 1.0), (192, 0.5), (45, 0.5), (16, 1.0)] {
            let drop = Dropout { p: 0.1, seed: 77, site: 5 };
            let rows = 9;
            let x = randn::<f32>(rows * w, 1.0, 3);
            let (thr, s) = ((0.1f64 * 65536.0).round() as u32, (1.0 / 0.9) as f32);
            let want: Vec<f32> = (0..rows * w).map(|i| if drop.keep(thr, 3 + i / w, i % w) { x[i] * k as f32 * s } else { 0.0 }).collect();
            let mut y = vec![0f32; rows * w];
            drop.scaled(&Cx::serial(), 3, w, k, &x, &mut y);
            assert_eq!(y, want);
            if k == 1.0 {
                let mut acc = x.clone();
                drop.bwd(&Cx::serial(), 3, w, &x, &mut acc);
                assert_eq!(acc, x.iter().zip(&want).map(|(&a, &v)| a + v).collect::<Vec<_>>());
            }
        }
    }
}
