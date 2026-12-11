//! The BF16 variant (Prec::Bf16): A and B rounded to bfloat16 (RNE) and packed as k pairs, the
//! 8×32 tile accumulating pairs with vdpbf16ps into f32. Same blocking rules as the f32 path (fixed
//! k blocks, one ascending chain of pairs per output), so results do not depend on the thread
//! count or tiling either; they differ from f32 by bf16 rounding (‖Δ‖/‖C‖ ≈ 2e-3).

use super::{Batch, Dims, Gemm, Mat, MatMut, NR, Op};
use crate::buf::AVec;
use crate::pool::SyncPtr as Ptr;
use std::cell::RefCell;

/// k values per packed A block (pairs: half that).
const KCB: usize = 512;
const MR: usize = 8;

thread_local! {
    static ABUF: RefCell<AVec> = RefCell::default();
    static TBUF: RefCell<AVec> = RefCell::default();
    static BBUF: RefCell<AVec> = RefCell::default();
}

/// Whether this CPU runs the BF16 tile.
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512bf16")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// f32 → bf16 bits as vcvtne2ps2bf16 rounds: nearest even, denormals to signed zero, NaN quiet.
#[inline(always)]
pub(crate) fn bf(x: f32) -> u32 {
    let b = x.to_bits();
    if x.is_nan() {
        (b >> 16) | 0x40
    } else if b & 0x7F80_0000 == 0 {
        (b >> 16) & 0x8000
    } else {
        b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16
    }
}

/// Two k-adjacent values as one 32-bit pair: the even k in the low half.
#[inline(always)]
fn pair(lo: f32, hi: f32) -> u32 {
    bf(lo) | bf(hi) << 16
}

fn u32s(v: &mut AVec, n: usize) -> &mut [u32] {
    let s = v.reserve_len(n);
    // SAFETY: f32 and u32 have the same size and alignment; the bits are only read as u32.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), n) }
}

fn with<R>(key: &'static std::thread::LocalKey<RefCell<AVec>>, f: impl FnOnce(&mut AVec) -> R) -> R {
    key.with(|cell| match cell.try_borrow_mut() {
        Ok(mut b) => f(&mut b),
        Err(_) => f(&mut AVec::default()),
    })
}

/// Panel j of op(B) (k×n) as [⌈k/2⌉][NR] pairs, zeros past column n and past k.
fn pack_b(b: &[f32], ld: usize, op: Op, k: usize, n: usize, j: usize, dst: &mut [u32]) {
    let (c0, kp) = (j * NR, k.div_ceil(2));
    let w = NR.min(n - c0);
    let at = |kk: usize, c: usize| if kk >= k { 0.0 } else if op == Op::N { b[kk * ld + c0 + c] } else { b[(c0 + c) * ld + kk] };
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut p0 = 0;
    #[cfg(target_arch = "x86_64")]
    if op == Op::N && w == NR {
        p0 = k / 2;
        for p in 0..p0 {
            let (s0, s1) = (&b[2 * p * ld + c0..][..NR], &b[(2 * p + 1) * ld + c0..][..NR]);
            // SAFETY: BF16 checked by available(); rows and dst hold 32 values.
            unsafe { x86::interleave(s0, s1, &mut dst[p * NR..][..NR]) };
        }
    }
    for (p, d) in dst[..kp * NR].as_chunks_mut::<NR>().0.iter_mut().enumerate().skip(p0) {
        for (c, d) in d.iter_mut().enumerate() {
            *d = if c < w { pair(at(2 * p, c), at(2 * p + 1, c)) } else { 0 };
        }
    }
}

/// Rows [r0, r0+rows) × k [kb, kb+kc) of op(A) as groups of 8 rows, each [⌈kc/2⌉][8] pairs.
#[allow(clippy::too_many_arguments)]
fn pack_a(a: &[f32], ld: usize, op: Op, r0: usize, rows: usize, kb: usize, kc: usize, dst: &mut [u32], tmp: &mut AVec) {
    let kcp = kc.div_ceil(2);
    match op {
        Op::N => {
            let t = u32s(tmp, MR * kcp);
            for g in 0..rows.div_ceil(MR) {
                let n = MR.min(rows - g * MR);
                for i in 0..n {
                    let src = &a[(r0 + g * MR + i) * ld + kb..][..kc];
                    let row = &mut t[i * kcp..][..kcp];
                    #[cfg(target_arch = "x86_64")]
                    let done = {
                        let d = kc / 32 * 16;
                        // SAFETY: BF16 checked by available(); src holds 2·d values.
                        unsafe { x86::convert(&src[..2 * d], &mut row[..d]) };
                        d
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let done = 0;
                    for (p, d) in row.iter_mut().enumerate().skip(done) {
                        *d = pair(src[2 * p], src.get(2 * p + 1).copied().unwrap_or(0.0));
                    }
                }
                let grp = &mut dst[g * kcp * MR..][..kcp * MR];
                #[cfg(target_arch = "x86_64")]
                if n == MR {
                    // SAFETY: AVX-512F is present with BF16; the pairs move as 32-bit lanes.
                    unsafe {
                        let f = |s: &[u32]| std::slice::from_raw_parts(s.as_ptr().cast::<f32>(), s.len());
                        let g = std::slice::from_raw_parts_mut(grp.as_mut_ptr().cast::<f32>(), grp.len());
                        super::x86::pack_n8(f(t), kcp, kcp, g);
                    }
                    continue;
                }
                for i in 0..n {
                    for (p, d) in grp[i..].iter_mut().step_by(MR).enumerate() {
                        *d = t[i * kcp + p];
                    }
                }
            }
        }
        Op::T => {
            #[cfg(target_arch = "x86_64")]
            let mut tmp = [0u32; 16];
            for p in 0..kcp {
                let s0 = &a[(kb + 2 * p) * ld + r0..][..rows];
                let s1 = (2 * p + 1 < kc).then(|| &a[(kb + 2 * p + 1) * ld + r0..][..rows]);
                #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
                let mut done = 0;
                #[cfg(target_arch = "x86_64")]
                if let Some(s1) = s1 {
                    done = rows / 16 * 16;
                    for r in (0..done).step_by(16) {
                        // SAFETY: BF16 checked by available(); 16 values each.
                        unsafe { x86::interleave(&s0[r..r + 16], &s1[r..r + 16], &mut tmp) };
                        for (h, part) in tmp.as_chunks::<MR>().0.iter().enumerate() {
                            dst[(((r + h * MR) / MR) * kcp + p) * MR..][..MR].copy_from_slice(part);
                        }
                    }
                }
                for (r, &lo) in s0.iter().enumerate().skip(done) {
                    dst[((r / MR) * kcp + p) * MR + r % MR] = pair(lo, s1.map_or(0.0, |s| s[r]));
                }
            }
        }
    }
}

/// C (+)= op(A)·op(B) in BF16 with f32 accumulation; called by drive::run after validation.
pub(crate) fn run(g: &Gemm, d: Dims, bt: Batch, a: Mat, b: Mat, c: MatMut, acc: bool) {
    let Dims { m, n, k } = d;
    let pool = g.pool.filter(|p| p.threads() > 1 && 2 * m * n * k * bt.count >= super::drive::PAR_FLOPS);
    let tasks = |count: usize, f: &(dyn Fn(usize) + Sync)| match pool {
        Some(p) => p.run(count, f),
        None => (0..count).for_each(f),
    };
    let (np, kp) = (n.div_ceil(NR), k.div_ceil(2));
    let panel = kp * NR;
    with(&BBUF, |bbuf| {
        let bb = Ptr(u32s(bbuf, bt.count * np * panel).as_mut_ptr().cast());
        tasks(bt.count * np, &|t| {
            // SAFETY: panel t of the buffer, written by this task only.
            let dst = unsafe { std::slice::from_raw_parts_mut(bb.at(t * panel).cast::<u32>(), panel) };
            pack_b(&b.data[t / np * bt.sb..], b.ld, b.op, k, n, t % np, dst);
        });
        let (mb, nb) = super::drive::split(m, np, bt.count, pool.map_or(1, |p| p.threads()), MR);
        let (rb, cb, nk, gt) = (m.div_ceil(mb), np.div_ceil(nb), k.div_ceil(KCB), m.div_ceil(MR));
        // All of op(A) packed once, k block by k block: [item][kblock][group][kcp][8].
        let kblock = gt * KCB.min(k).div_ceil(2) * MR;
        with(&ABUF, |abuf| {
            let ab = Ptr(u32s(abuf, bt.count * nk * kblock).as_mut_ptr().cast());
            tasks(bt.count * rb * nk, &|t| {
                let (item, ri, kbi) = (t / (rb * nk), t / nk % rb, t % nk);
                let (r0, kb) = (ri * mb, kbi * KCB);
                let (rows, kc) = (mb.min(m - r0), KCB.min(k - kb));
                let len = rows.div_ceil(MR) * kc.div_ceil(2) * MR;
                let at = (item * nk + kbi) * kblock + r0 / MR * kc.div_ceil(2) * MR;
                // SAFETY: this task's groups of this k block, disjoint from every other task's.
                let dst = unsafe { std::slice::from_raw_parts_mut(ab.at(at).cast::<u32>(), len) };
                with(&TBUF, |tmp| pack_a(&a.data[item * bt.sa..], a.ld, a.op, r0, rows, kb, kc, dst, tmp));
            });
            let cp = Ptr(c.data.as_mut_ptr());
            tasks(bt.count * rb * cb, &|t| {
                let (item, ri, ci) = (t / (rb * cb), t / cb % rb, t % cb);
                let (r0, j0) = (ri * mb, ci * nb);
                let rows = mb.min(m - r0);
                let bp = bb.at(item * np * panel).cast::<u32>().cast_const();
                let c0 = cp.at(item * bt.sc);
                for (kbi, kb) in (0..k).step_by(KCB).enumerate() {
                    let kcp = KCB.min(k - kb).div_ceil(2);
                    for gi in 0..rows.div_ceil(MR) {
                        let r = MR.min(rows - gi * MR);
                        let ap = ab.at((item * nk + kbi) * kblock + (r0 / MR + gi) * kcp * MR).cast::<u32>().cast_const();
                        for j in j0..(j0 + nb).min(np) {
                            // SAFETY: the buffers hold the k block, panel and tile read and written.
                            unsafe {
                                let bj = bp.add(j * panel + kb / 2 * NR);
                                let cij = c0.add((r0 + gi * MR) * c.ld + j * NR);
                                tile(r, n - j * NR, kcp, ap, bj, cij, c.ld, acc || kb > 0);
                            }
                        }
                    }
                }
            });
        });
    });
}

/// An r-row tile; a partial last panel (w < 32 columns) goes through a scratch tile.
#[allow(clippy::too_many_arguments)]
unsafe fn tile(r: usize, w: usize, kp: usize, a: *const u32, b: *const u32, c: *mut f32, ldc: usize, acc: bool) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let f = x86::tiles(r);
        if w >= NR {
            return f(kp, a, b, c, ldc, acc);
        }
        let mut tmp = [0f32; MR * NR];
        for i in 0..r {
            if acc {
                std::ptr::copy_nonoverlapping(c.add(i * ldc), tmp.as_mut_ptr().add(i * NR), w);
            }
        }
        f(kp, a, b, tmp.as_mut_ptr(), NR, acc);
        for i in 0..r {
            std::ptr::copy_nonoverlapping(tmp.as_ptr().add(i * NR), c.add(i * ldc), w);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (r, w, kp, a, b, c, ldc, acc);
        unreachable!("BF16 tiles exist on x86_64 only");
    }
}

#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(test)]
mod tests;
