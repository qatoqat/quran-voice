//! Validation, B packing, the task split and the per-task block loop.

use super::pack::{pack_a, pack_b};
use super::{Batch, Dims, Gemm, KC, Kern, Mat, MatMut, NR, Op, PackedB};
use crate::buf::AVec;
use crate::pool::SyncPtr as Ptr;
use std::cell::RefCell;

/// Below this many flops a product stays on the caller's thread.
const PAR_FLOPS: usize = 1 << 18;
/// Rows per task before splitting for parallelism.
const MB: usize = 96;
/// Panels per task before splitting for parallelism.
const NB: usize = 8;

pub(crate) enum BSrc<'a> {
    Mat(Mat<'a>),
    Packed(&'a PackedB),
}

thread_local! {
    static ABUF: RefCell<AVec> = RefCell::default();
    static BBUF: RefCell<AVec> = RefCell::default();
}

/// Runs `f` on this thread's scratch, or on a fresh buffer if a nested call already holds it.
fn with_buf<R>(key: &'static std::thread::LocalKey<RefCell<AVec>>, f: impl FnOnce(&mut AVec) -> R) -> R {
    key.with(|cell| match cell.try_borrow_mut() {
        Ok(mut b) => f(&mut b),
        Err(_) => f(&mut AVec::default()),
    })
}

pub(crate) fn run(g: &Gemm, d: Dims, bt: Batch, a: Mat, b: BSrc, c: MatMut, acc: bool) {
    assert!(g.isa.available(), "{:?} is not available on this CPU", g.isa);
    let Dims { m, n, k } = d;
    assert!(c.ld >= n, "ldc {} < n {n}", c.ld);
    if m == 0 || n == 0 || bt.count == 0 {
        return;
    }
    let last = bt.count - 1;
    assert!(a.data.len() >= last * bt.sa + a.span(m, k), "A is shorter than {} items of {m}×{k}", bt.count);
    let c_span = (m - 1) * c.ld + n;
    assert!(c.data.len() >= last * bt.sc + c_span, "C is shorter than {} items of {m}×{n}", bt.count);
    assert!(bt.count == 1 || bt.sc >= c_span, "batched C items overlap");
    match &b {
        BSrc::Mat(b) => assert!(b.data.len() >= last * bt.sb + b.span(k, n), "B is shorter than {} items of {k}×{n}", bt.count),
        BSrc::Packed(p) => assert!(p.k == k && p.n == n && (bt.count == 1 || bt.sb == 0), "packed B is {}×{}, not {k}×{n}", p.k, p.n),
    }
    if k == 0 {
        if !acc {
            for item in 0..bt.count {
                c.data[item * bt.sc..][..c_span].chunks_mut(c.ld).for_each(|r| {
                    let w = n.min(r.len());
                    r[..w].fill(0.0)
                });
            }
        }
        return;
    }
    let pool = g.pool.filter(|p| p.threads() > 1 && 2 * m * n * k * bt.count >= PAR_FLOPS);
    let tasks = |count: usize, f: &(dyn Fn(usize) + Sync)| match pool {
        Some(p) => p.run(count, f),
        None => (0..count).for_each(f),
    };
    let np = n.div_ceil(NR);
    let panel = k * NR;
    with_buf(&BBUF, |bbuf| {
        let panels = match b {
            BSrc::Packed(p) => Panels { main: Ptr(p.data.as_ptr().cast_mut()), item: 0, bs: panel, bk: NR, full: np, edge: Ptr(std::ptr::null_mut()), edge_item: 0 },
            BSrc::Mat(bm) if direct(&bm) => {
                let full = n / NR;
                let buf = bbuf.reserve_len(if full < np { bt.count * panel } else { 0 });
                for (item, dst) in buf.chunks_exact_mut(panel).enumerate() {
                    pack_b(&bm.data[item * bt.sb..], bm.ld, bm.op, k, n, full, dst);
                }
                let edge = Ptr(buf.as_mut_ptr());
                Panels { main: Ptr(bm.data.as_ptr().cast_mut()), item: bt.sb, bs: NR, bk: bm.ld, full, edge, edge_item: panel }
            }
            BSrc::Mat(bm) => {
                let buf = bbuf.reserve_len(bt.count * np * panel);
                let ptr = Ptr(buf.as_mut_ptr());
                tasks(bt.count * np, &|t| {
                    // SAFETY: panel t of the buffer, written by this task only.
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.at(t * panel), panel) };
                    pack_b(&bm.data[t / np * bt.sb..], bm.ld, bm.op, k, n, t % np, dst);
                });
                Panels { main: ptr, item: np * panel, bs: panel, bk: NR, full: np, edge: Ptr(std::ptr::null_mut()), edge_item: 0 }
            }
        };
        let mr = g.isa.mr();
        let (mb, nb) = split(m, np, bt.count, pool.map_or(1, |p| p.threads()), mr);
        let (rb, cb) = (m.div_ceil(mb), np.div_ceil(nb));
        let cp = Ptr(c.data.as_mut_ptr());
        tasks(bt.count * rb * cb, &|t| {
            let (item, ri, ci) = (t / (rb * cb), t / cb % rb, t % cb);
            let r0 = ri * mb;
            let j0 = ci * nb;
            let task = Task { g, k, n, mr, a, item, sa: bt.sa, b: panels, c: cp, ldc: c.ld, sc: bt.sc, acc };
            task.run(r0, mb.min(m - r0), j0, (j0 + nb).min(np));
        });
    });
}

/// Whether the tiles read op(B) in place: untransposed, and rows not 4 KiB apart, which would
/// put a panel's rows in a handful of L1 sets.
fn direct(b: &Mat) -> bool {
    b.op == Op::N && !(b.ld * 4).is_multiple_of(4096)
}

/// Where panel j of an item's op(B) lies: whole panels at `main` (k stride `bk`, panel stride
/// `bs`), and from panel `full` on, the zero-padded copy at `edge`.
#[derive(Clone, Copy)]
struct Panels {
    main: Ptr,
    item: usize,
    bs: usize,
    bk: usize,
    full: usize,
    edge: Ptr,
    edge_item: usize,
}

impl Panels {
    /// Panel j of `item` from k = kb on, and its k stride.
    fn at(&self, item: usize, j: usize, kb: usize) -> (*const f32, usize) {
        if j < self.full {
            (self.main.at(item * self.item + j * self.bs + kb * self.bk), self.bk)
        } else {
            (self.edge.at(item * self.edge_item + kb * NR), NR)
        }
    }
}

/// Rows per task (a multiple of `mr`) and panels per task, split until there are at least two
/// tasks per thread where the shape allows.
fn split(m: usize, np: usize, count: usize, threads: usize, mr: usize) -> (usize, usize) {
    let (mut mg, mut nb) = ((MB / mr).max(1), NB);
    while threads > 1 && count * m.div_ceil(mg * mr) * np.div_ceil(nb) < 2 * threads {
        if nb > 4 {
            nb /= 2;
        } else if mg * mr < m && mg > 1 {
            mg = mg.div_ceil(2);
        } else if nb > 1 {
            nb /= 2;
        } else {
            break;
        }
    }
    (mg * mr, nb)
}

struct Task<'a> {
    g: &'a Gemm<'a>,
    k: usize,
    n: usize,
    mr: usize,
    a: Mat<'a>,
    item: usize,
    sa: usize,
    b: Panels,
    c: Ptr,
    ldc: usize,
    sc: usize,
    acc: bool,
}

impl Task<'_> {
    /// Rows [r0, r0+rows) × panels [j0, j1): for each k block, pack the rows, then run every row
    /// group (in L1) across the task's panels (in L2).
    fn run(&self, r0: usize, rows: usize, j0: usize, j1: usize) {
        let (k, mr) = (self.k, self.mr);
        let groups = rows.div_ceil(mr);
        let full = self.n / NR;
        with_buf(&ABUF, |abuf| {
            let buf = abuf.reserve_len(groups * mr * KC.min(k));
            for kb in (0..k).step_by(KC) {
                let kc = KC.min(k - kb);
                pack_a(&self.a.data[self.item * self.sa..], self.a.ld, self.a.op, r0, rows, kb, kc, mr, buf);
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
