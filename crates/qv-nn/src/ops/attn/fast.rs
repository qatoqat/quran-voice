//! Attention's products for f32 heads of 48 on AVX-512, four queries at a time: key rows loaded
//! once for the block, accumulators in registers. Every output keeps the generic path's chain
//! (ascending head channel for scores, ascending key for P·V and dQ, ascending query for dK and
//! dV), so results are bit-identical to it.

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use std::any::TypeId;

pub(super) const DH: usize = 48;
/// Widest key union of a block of four queries.
pub(super) const KEYS: usize = 80;
pub(super) const QB: usize = 4;

#[cfg(test)]
thread_local! {
    pub(super) static OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the fast path runs for these heads.
pub(super) fn ok<T: 'static>(dh: usize) -> bool {
    #[cfg(test)]
    if OFF.with(|c| c.get()) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        dh == DH && TypeId::of::<T>() == TypeId::of::<f32>() && is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dh, TypeId::of::<T>());
        false
    }
}

/// out[q][j − l] = Σ_c a_q[c]·bt[c][j] for keys j in [l, l + u), u ≤ KEYS: one ascending-c chain
/// per (query, key) as `scores` computes it.
///
/// # Safety
/// `ok` held; a_q hold DH values; bt holds DH rows of `len` with l + u ≤ len.
#[cfg(target_arch = "x86_64")]
pub(super) unsafe fn scores(a: [*const f32; QB], bt: *const f32, len: usize, l: usize, u: usize, out: &mut [[f32; KEYS]; QB]) {
    unsafe {
        match u.div_ceil(16) {
            0 | 1 => x86::scores::<1>(a, bt, len, l, u, out),
            2 => x86::scores::<2>(a, bt, len, l, u, out),
            3 => x86::scores::<3>(a, bt, len, l, u, out),
            4 => x86::scores::<4>(a, bt, len, l, u, out),
            _ => x86::scores::<5>(a, bt, len, l, u, out),
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod x86 {
    use super::{DH, KEYS, QB};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn scores<const NC: usize>(a: [*const f32; QB], bt: *const f32, len: usize, l: usize, u: usize, out: &mut [[f32; KEYS]; QB]) {
        unsafe {
            let masks: [__mmask16; NC] = std::array::from_fn(|ch| ((1u32 << u.saturating_sub(16 * ch).min(16)) - 1) as u16);
            let mut acc = [[_mm512_setzero_ps(); NC]; QB];
            for c in 0..DH {
                let row = bt.add(c * len + l);
                let kv: [__m512; NC] = std::array::from_fn(|ch| _mm512_maskz_loadu_ps(masks[ch], row.add(16 * ch)));
                for (q, acc) in acc.iter_mut().enumerate() {
                    let x = _mm512_set1_ps(*a[q].add(c));
                    for (v, &k) in acc.iter_mut().zip(&kv) {
                        *v = _mm512_fmadd_ps(x, k, *v);
                    }
                }
            }
            for (o, acc) in out.iter_mut().zip(&acc) {
                for (ch, &v) in acc.iter().enumerate() {
                    _mm512_storeu_ps(o.as_mut_ptr().add(16 * ch), v);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn load3(p: *const f32) -> [__m512; 3] {
        unsafe { [_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16)), _mm512_loadu_ps(p.add(32))] }
    }

    #[inline(always)]
    unsafe fn store3(p: *mut f32, v: [__m512; 3]) {
        unsafe {
            for (h, v) in v.into_iter().enumerate() {
                _mm512_storeu_ps(p.add(16 * h), v);
            }
        }
    }

    /// o_q = Σ_{j ∈ [lo_q, hi_q)} p_q[j − lo_q]·v_j in ascending j, for the first `n` queries.
    ///
    /// # Safety
    /// v(j) points at DH values for every key in the ranges; p_q holds hi_q − lo_q values; o_q DH.
    #[target_feature(enable = "avx512f")]
    pub(in super::super) unsafe fn pv(n: usize, p: [*const f32; QB], lo: [usize; QB], hi: [usize; QB], v: &dyn Fn(usize) -> *const f32, o: [*mut f32; QB]) {
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 3]; QB];
            for j in lo[0]..hi[n - 1] {
                let vj = load3(v(j));
                for q in 0..n {
                    if j >= lo[q] && j < hi[q] {
                        let x = _mm512_set1_ps(*p[q].add(j - lo[q]));
                        for (a, &w) in acc[q].iter_mut().zip(&vj) {
                            *a = _mm512_fmadd_ps(x, w, *a);
                        }
                    }
                }
            }
            for q in 0..n {
                store3(o[q], acc[q]);
            }
        }
    }

    /// For the first `n` queries in order and their keys: dq_q += c·k_j (ascending j, from zero),
    /// dk_j += c·q_q and dv_j += p·do_q (ascending q); `c`, `p` per query from its lo.
    ///
    /// # Safety
    /// As `pv`; dk(j), dv(j) point at DH writable values no other task touches.
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) unsafe fn bwd(n: usize, c: [*const f32; QB], p: [*const f32; QB], lo: [usize; QB], hi: [usize; QB], k: &dyn Fn(usize) -> *const f32, q: [*const f32; QB], dout: [*const f32; QB], dk: *mut f32, dv: *mut f32, dq: [*mut f32; QB]) {
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 3]; QB];
            for j in lo[0]..hi[n - 1] {
                let kj = load3(k(j));
                let (dkp, dvp) = (dk.add(j * DH), dv.add(j * DH));
                let (mut dkj, mut dvj) = (load3(dkp), load3(dvp));
                for i in 0..n {
                    if j >= lo[i] && j < hi[i] {
                        let cx = _mm512_set1_ps(*c[i].add(j - lo[i]));
                        let px = _mm512_set1_ps(*p[i].add(j - lo[i]));
                        let (qi, di) = (load3(q[i]), load3(dout[i]));
                        for h in 0..3 {
                            acc[i][h] = _mm512_fmadd_ps(cx, kj[h], acc[i][h]);
                            dkj[h] = _mm512_fmadd_ps(cx, qi[h], dkj[h]);
                            dvj[h] = _mm512_fmadd_ps(px, di[h], dvj[h]);
                        }
                    }
                }
                store3(dkp, dkj);
                store3(dvp, dvj);
            }
            for i in 0..n {
                store3(dq[i], acc[i]);
            }
        }
    }
}
