//! One task of a product: its rows and panels, k block by k block.

use super::drive::{Panels, with_buf, ABUF};
use super::pack::pack_a;
use super::{Gemm, KC, Kern, Mat, NR};
use crate::pool::SyncPtr as Ptr;

pub(crate) struct Task<'a> {
    pub(crate) g: &'a Gemm<'a>,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) mr: usize,
    pub(crate) a: Mat<'a>,
    pub(crate) item: usize,
    pub(crate) sa: usize,
    pub(crate) b: Panels,
    pub(crate) c: Ptr,
    pub(crate) ldc: usize,
    pub(crate) sc: usize,
    pub(crate) acc: bool,
    /// Pre-packed A: buffer, this item's offset, k block stride.
    pub(crate) pre: Option<(Ptr, usize, usize)>,
}

impl Task<'_> {
    /// Rows [r0, r0+rows) × panels [j0, j1): for each k block, pack the rows, then run every row
    /// group (in L1) across the task's panels (in L2).
    pub(crate) fn run(&self, r0: usize, rows: usize, j0: usize, j1: usize) {
        let (k, mr) = (self.k, self.mr);
        let groups = rows.div_ceil(mr);
        let full = self.n / NR;
        with_buf(&ABUF, |abuf| {
            let buf = abuf.reserve_len(if self.pre.is_some() { 0 } else { groups * mr * KC.min(k) });
            for kb in (0..k).step_by(KC) {
                let kc = KC.min(k - kb);
                let buf: &[f32] = match self.pre {
                    // SAFETY: the pre-pack wrote these groups of this k block before this run.
                    Some((p, item, kblock)) => unsafe { std::slice::from_raw_parts(p.at(item + kb / KC * kblock + r0 * kc), groups * mr * kc) },
                    None => {
                        pack_a(self.g.isa, &self.a.data[self.item * self.sa..], self.a.ld, self.a.op, r0, rows, kb, kc, mr, buf);
                        buf
                    }
                };
                let acc = self.acc || kb > 0;
                for gi in 0..groups {
                    let r = mr.min(rows - gi * mr);
                    let (wide, p, one) = self.g.isa.kernels(r);
                    let ap = buf[gi * kc * mr..].as_ptr();
                    let crow = self.c.at(self.item * self.sc + (r0 + gi * mr) * self.ldc);
                    let mut j = j0;
                    while j < j1 {
                        let (bp, bk) = self.b.at(self.item, j, kb);
                        // SAFETY: the ISA was checked when the Gemm was built; A, B and C hold
                        // the k block, the panels and the tile the tile reads and writes.
                        unsafe {
                            if j + p <= j1.min(full) {
                                wide(kc, ap, bp, self.b.bs, bk, crow.add(j * NR), self.ldc, acc);
                                j += p;
                            } else if j < full {
                                one(kc, ap, bp, self.b.bs, bk, crow.add(j * NR), self.ldc, acc);
                                j += 1;
                            } else {
                                self.edge(one, r, kc, ap, (bp, bk), crow.add(j * NR), acc);
                                j += 1;
                            }
                        }
                    }
                }
            }
        });
    }

    /// The last, partial panel through a full-width scratch tile.
    #[allow(clippy::too_many_arguments)]
    unsafe fn edge(&self, one: Kern, r: usize, kc: usize, ap: *const f32, (bp, bk): (*const f32, usize), c: *mut f32, acc: bool) {
        let w = self.n % NR;
        let mut tmp = [0f32; 8 * NR];
        unsafe {
            for i in 0..r {
                if acc {
                    std::ptr::copy_nonoverlapping(c.add(i * self.ldc), tmp.as_mut_ptr().add(i * NR), w);
                }
            }
            one(kc, ap, bp, self.b.bs, bk, tmp.as_mut_ptr(), NR, acc);
            for i in 0..r {
                std::ptr::copy_nonoverlapping(tmp.as_ptr().add(i * NR), c.add(i * self.ldc), w);
            }
        }
    }
}
