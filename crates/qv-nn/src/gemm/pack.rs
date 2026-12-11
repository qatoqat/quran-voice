//! Packing into the tiles' layouts; transposes are folded in here, so every product form runs the
//! same tiles.

use super::{Isa, NR, Op};

/// Rows [r0, r0+rows) × columns [kb, kb+kc) of op(A) as groups of `mr` rows, each [kc][mr]:
/// `dst[(g·kc + p)·mr + i]`. Slots past `rows` in the last group are left as they were.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_a(isa: Isa, a: &[f32], ld: usize, op: Op, r0: usize, rows: usize, kb: usize, kc: usize, mr: usize, dst: &mut [f32]) {
    match op {
        Op::N => {
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut g0 = 0;
            #[cfg(target_arch = "x86_64")]
            if isa == Isa::Avx512 && kc > 0 {
                g0 = rows / mr;
                for g in 0..g0 {
                    let src = &a[(r0 + g * mr) * ld + kb..][..(mr - 1) * ld + kc];
                    // SAFETY: AVX-512F was checked with the Gemm; mr is MR512.
                    unsafe { super::x86::pack_n8(src, ld, kc, &mut dst[g * kc * mr..][..kc * mr]) };
                }
            }
            let _ = isa;
            for g in g0..rows.div_ceil(mr) {
                let n = mr.min(rows - g * mr);
                let grp = &mut dst[g * kc * mr..][..kc * mr];
                for i in 0..n {
                    let src = &a[(r0 + g * mr + i) * ld + kb..][..kc];
                    for (d, &v) in grp[i..].iter_mut().step_by(mr).zip(src) {
                        *d = v;
                    }
                }
            }
        }
        Op::T if mr == 8 => {
            for p in 0..kc {
                let src = &a[(kb + p) * ld + r0..][..rows];
                let (whole, tail) = src.as_chunks::<8>();
                for (g, part) in whole.iter().enumerate() {
                    let d: &mut [f32; 8] = (&mut dst[(g * kc + p) * 8..][..8]).try_into().unwrap();
                    *d = *part;
                }
                if !tail.is_empty() {
                    dst[(whole.len() * kc + p) * 8..][..tail.len()].copy_from_slice(tail);
                }
            }
        }
        Op::T => {
            for p in 0..kc {
                let src = &a[(kb + p) * ld + r0..][..rows];
                for (g, part) in src.chunks(mr).enumerate() {
                    dst[(g * kc + p) * mr..][..part.len()].copy_from_slice(part);
                }
            }
        }
    }
}

/// Panel `j` of op(B) (logical k×n): columns [j·NR, j·NR+NR) as [k][NR], zeros past column n.
pub(crate) fn pack_b(b: &[f32], ld: usize, op: Op, k: usize, n: usize, j: usize, dst: &mut [f32]) {
    let c0 = j * NR;
    let w = NR.min(n - c0);
    let dst = &mut dst[..k * NR];
    match op {
        Op::N => {
            for (p, d) in dst.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                d[..w].copy_from_slice(&b[p * ld + c0..][..w]);
                d[w..].fill(0.0);
            }
        }
        Op::T => {
            if w < NR {
                dst.fill(0.0);
            }
            for c in 0..w {
                let src = &b[(c0 + c) * ld..][..k];
                for (d, &v) in dst[c..].iter_mut().step_by(NR).zip(src) {
                    *d = v;
                }
            }
        }
    }
}
