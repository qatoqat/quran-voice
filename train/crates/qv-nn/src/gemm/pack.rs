//! Packing into the tiles' layouts; transposes are folded in here, so every product form runs the
//! same tiles.

use super::{NR, Op};

/// Rows [r0, r0+rows) × columns [kb, kb+kc) of op(A) as groups of `mr` rows, each [kc][mr]:
/// `dst[(g·kc + p)·mr + i]`. Slots past `rows` in the last group are left as they were.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_a(a: &[f32], ld: usize, op: Op, r0: usize, rows: usize, kb: usize, kc: usize, mr: usize, dst: &mut [f32]) {
    match op {
        Op::N => {
            for i in 0..rows {
                let src = &a[(r0 + i) * ld + kb..][..kc];
                let grp = &mut dst[i / mr * kc * mr..][..kc * mr];
                for (d, &v) in grp.iter_mut().skip(i % mr).step_by(mr).zip(src) {
                    *d = v;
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
