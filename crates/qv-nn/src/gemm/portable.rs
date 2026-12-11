//! The tile every target can run: plain loops the compiler vectorises for the build target. Fused
//! where the target has FMA (then bit-identical to the x86 tiles), two roundings elsewhere, where
//! `mul_add` would be a libm call.

use super::{Kern, NR};

pub(crate) const MR: usize = 4;
const FMA: bool = cfg!(any(target_feature = "fma", target_arch = "aarch64"));

#[allow(clippy::too_many_arguments)]
unsafe fn tile<const R: usize>(k: usize, a: *const f32, b: *const f32, _bs: usize, bk: usize, c: *mut f32, ldc: usize, acc: bool) {
    unsafe {
        let mut t = [[0f32; NR]; R];
        if acc {
            for (i, row) in t.iter_mut().enumerate() {
                row.copy_from_slice(std::slice::from_raw_parts(c.add(i * ldc), NR));
            }
        }
        let a = std::slice::from_raw_parts(a, k * MR);
        for (p, x) in a.as_chunks::<MR>().0.iter().enumerate() {
            let w = &*b.add(p * bk).cast::<[f32; NR]>();
            for (row, &x) in t.iter_mut().zip(x) {
                for (v, &w) in row.iter_mut().zip(w) {
                    *v = if FMA { x.mul_add(w, *v) } else { x * w + *v };
                }
            }
        }
        for (i, row) in t.iter().enumerate() {
            std::slice::from_raw_parts_mut(c.add(i * ldc), NR).copy_from_slice(row);
        }
    }
}

pub(crate) fn kernels(r: usize) -> (Kern, usize, Kern) {
    match r {
        1 => (tile::<1>, 1, tile::<1>),
        2 => (tile::<2>, 1, tile::<2>),
        3 => (tile::<3>, 1, tile::<3>),
        4 => (tile::<4>, 1, tile::<4>),
        _ => unreachable!("tile of {r} rows"),
    }
}
