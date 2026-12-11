//! What both GEMM kernels share: the parameter head (item bases, k of this item, tile origin), and
//! the global → register staging of one operand tile per K stage. Staging uses float4 loads where
//! the group is in range and the operand is 16-byte aligned (`vec`), predicated scalar loads at
//! ragged edges, and zeros outside, so no tail needs a separate path.

use super::plan::{Shape, Tile};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Imm, Kb, Reg};

pub struct Head {
    pub a: Reg,
    pub b: Reg,
    pub c: Reg,
    pub m: Reg,
    pub n: Reg,
    pub k: Reg,
    pub lda: Reg,
    pub ldb: Reg,
    pub ldc: Reg,
    pub beta: Reg,
    /// Column bias pointer (0: none).
    pub bias: Reg,
    pub tid: Reg,
    pub m0: Reg,
    pub n0: Reg,
}

/// Params a, b, c, m, n, k, k_last, count, lda, ldb, ldc, sa, sb, sc, beta, bias. Item z = ctaid.z has
/// k = k_last when it is the last item (split-K's ragged slice), else k.
pub fn head(b: &mut Kb, s: Shape) -> Head {
    let (a, bp, c) = (b.ptr(), b.ptr(), b.ptr());
    let [m, n, k, k_last, count, lda, ldb, ldc] = [(); 8].map(|_| b.param(PTy::U32));
    let [sa, sb, sc] = [(); 3].map(|_| b.param(PTy::U64));
    let beta = b.param(PTy::U32);
    let bias = b.param(PTy::U64);
    let tid = b.sreg("%tid.x");
    let (bm, bn, z) = (b.sreg("%ctaid.x"), b.sreg("%ctaid.y"), b.sreg("%ctaid.z"));
    let last = b.u32("sub.u32", count, 1);
    let is_last = b.setp("eq.u32", z, last);
    let k = b.op3("selp.b32", Class::R, k_last, k, is_last);
    let z64 = b.op1("cvt.u64.u32", Class::Rd, z);
    let mut item = |p: Reg, stride: Reg| {
        let e = b.op2("mul.lo.u64", Class::Rd, z64, stride);
        let bytes = b.op2("shl.b64", Class::Rd, e, 2);
        b.add_u64(p, bytes)
    };
    let (a, bp, c) = (item(a, sa), item(bp, sb), item(c, sc));
    let m0 = b.u32("mul.lo.u32", bm, s.bm);
    let n0 = b.u32("mul.lo.u32", bn, s.bn);
    Head { a, b: bp, c, m, n, k, lda, ldb, ldc, beta, bias, tid, m0, n0 }
}

/// The loop-carried state of one operand's staging.
pub struct Stage {
    pub tile: Tile,
    pub kcontig: bool,
    vec: bool,
    ptrs: Vec<Reg>,
    step: String,
    rows_ok: Vec<Reg>,
    pub cg4: Reg,
    rowk: Vec<Reg>,
    full: Option<Reg>,
    part: Option<[Reg; 4]>,
    /// The CTA's whole mn range of the tile is in bounds.
    mn_full: Reg,
    bk: u32,
    /// This thread's first storage row and float4 group within the tile.
    pub r0: Reg,
    pub cg: Reg,
}

/// `kcontig`: storage rows run along mn (rows = mn, cols = k); else rows run along k.
#[allow(clippy::too_many_arguments)]
pub fn setup(b: &mut Kb, tile: Tile, kcontig: bool, vec: bool, base: Reg, ld: Reg, mn0: Reg, ext: Reg, tid: Reg, bk: u32) -> Stage {
    assert!(tile.valid(), "{tile:?}");
    let g = tile.groups();
    let r0 = b.u32("shr.u32", tid, g.trailing_zeros());
    let cg = b.u32("and.b32", tid, g - 1);
    let cg4 = b.u32("shl.b32", cg, 2);
    let rs = tile.row_step();
    let inc = b.wide(ld, rs * 4);
    let (first, step, rows_ok, rowk, full, part) = if kcontig {
        let row = b.u32("add.u32", mn0, r0);
        let first = b.op3("mad.lo.u32", Class::R, row, ld, cg4);
        let rows_ok = (0..tile.loads())
            .map(|i| {
                let r = b.u32("add.u32", row, i * rs);
                b.setp("lt.u32", r, ext)
            })
            .collect();
        (first, (bk * 4).to_string(), rows_ok, vec![], None, None)
    } else {
        let col = b.u32("add.u32", mn0, cg4);
        let first = b.op3("mad.lo.u32", Class::R, r0, ld, col);
        let rowk = (0..tile.loads()).map(|i| b.u32("add.u32", r0, i * rs)).collect();
        let step = b.wide(ld, bk * 4).to_string();
        let q: [Reg; 4] = std::array::from_fn(|e| {
            let ce = b.u32("add.u32", col, e);
            b.setp("lt.u32", ce, ext)
        });
        let part = if vec {
            let not_full = b.not_p(q[3]);
            q.map(|qe| b.and_p(qe, not_full))
        } else {
            q
        };
        (first, step, vec![], rowk, vec.then_some(q[3]), Some(part))
    };
    let mn_end = b.u32("add.u32", mn0, if kcontig { tile.rows } else { tile.cols });
    let mn_full = b.setp("le.u32", mn_end, ext);
    let mut ptrs = vec![b.index(base, first, 4)];
    for _ in 1..tile.loads() {
        let p = b.add_u64(*ptrs.last().unwrap(), inc);
        ptrs.push(p);
    }
    Stage { tile, kcontig, vec, ptrs, step, rows_ok, cg4, rowk, full, part, mn_full, bk, r0, cg }
}

impl Stage {
    /// Loads the stage at `k0` (values in storage order, four per float4 group), then advances.
    /// A tile wholly in bounds (CTA-uniform) takes unpredicated loads; edge tiles zero-fill.
    pub fn load(&self, b: &mut Kb, k0: Reg, k_item: Reg) -> Vec<[Reg; 4]> {
        let out: Vec<[Reg; 4]> = self.ptrs.iter().map(|_| std::array::from_fn(|_| b.reg(Class::F))).collect();
        let k_end = b.u32("add.u32", k0, self.bk);
        let k_full = b.setp("le.u32", k_end, k_item);
        let inner = b.and_p(self.mn_full, k_full);
        let (edge, join) = (b.label(), b.label());
        b.bra_uni(Some(Guard(inner, true)), edge);
        for (v, &ptr) in out.iter().zip(&self.ptrs) {
            if self.vec {
                b.emit(format_args!("ld.global.v4.f32 {{{}, {}, {}, {}}}, [{ptr}]", v[0], v[1], v[2], v[3]));
            } else {
                for (e, x) in v.iter().enumerate() {
                    b.emit(format_args!("ld.global.f32 {x}, [{ptr}+{}]", e * 4));
                }
            }
        }
        b.bra_uni(None, join);
        b.place(edge);
        self.load_edge(b, k0, k_item, &out);
        b.place(join);
        for &ptr in &self.ptrs {
            b.to2("add.u64", ptr, ptr, &self.step);
        }
        out
    }

    fn load_edge(&self, b: &mut Kb, k0: Reg, k_item: Reg, out: &[[Reg; 4]]) {
        let mut kpart = [k0; 4];
        let mut kfull = None;
        if self.kcontig {
            let kk = b.u32("add.u32", k0, self.cg4);
            let pk: [Reg; 4] = std::array::from_fn(|e| {
                let ke = b.u32("add.u32", kk, e);
                b.setp("lt.u32", ke, k_item)
            });
            kpart = if self.vec {
                let not_full = b.not_p(pk[3]);
                pk.map(|p| b.and_p(p, not_full))
            } else {
                pk
            };
            kfull = self.vec.then_some(pk[3]);
        }
        for (i, (v, &ptr)) in out.iter().zip(&self.ptrs).enumerate() {
            for x in v {
                b.emit(format_args!("mov.f32 {x}, {}", Imm(0.0)));
            }
            let (ok, full, part) = if self.kcontig {
                let ok = self.rows_ok[i];
                (ok, kfull.map(|f| b.and_p(ok, f)), kpart)
            } else {
                let kr = b.u32("add.u32", k0, self.rowk[i]);
                let ok = b.setp("lt.u32", kr, k_item);
                (ok, self.full.map(|f| b.and_p(ok, f)), self.part.unwrap())
            };
            if let Some(f) = full {
                b.pemit(Some(Guard(f, false)), format_args!("ld.global.v4.f32 {{{}, {}, {}, {}}}, [{ptr}]", v[0], v[1], v[2], v[3]));
            }
            for e in 0..4 {
                let pe = b.and_p(ok, part[e]);
                b.pemit(Some(Guard(pe, false)), format_args!("ld.global.f32 {}, [{ptr}+{}]", v[e], e * 4));
            }
        }
    }
}

/// `n` f32 registers set to zero.
pub fn zero(b: &mut Kb, n: usize) -> Vec<Reg> {
    (0..n).map(|_| b.op1("mov.f32", Class::F, Imm(0.0))).collect()
}
