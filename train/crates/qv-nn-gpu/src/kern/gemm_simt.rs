//! fp32 SIMT GEMM (sm_60 and up): C (+)= op(A)·op(B), 128×64 CTA tile, 256 threads of 8×4, K stage
//! 16, two stages. Shared tiles are always [k][m] and [k][n] (rows padded by 4); each output is one
//! ascending-k `fma.rn` chain that starts from C under beta, which is exactly qv-nn's CPU order,
//! so the result is bitwise equal to `qv_nn::Gemm`.

use super::Out;
use super::plan::{SIMT, operand, simt_slot};
use super::stage::{self, Stage};
use crate::ptx::build::{Class, Guard, Kb, Kernel, Reg};
use qv_nn::Op;

const LDA: u32 = SIMT.bm + 4;
const LDB: u32 = SIMT.bn + 4;
const A_BYTES: u32 = SIMT.bk * LDA * 4;
const STAGE: u32 = A_BYTES + SIMT.bk * LDB * 4;

pub fn name(ta: Op, tb: Op, vec: bool) -> String {
    super::gemm_name("simt", ta, tb, vec)
}

/// Thread base of this operand's stores: k-contiguous loads are transposed into [k][mn].
fn store_base(b: &mut Kb, st: &Stage, smem: Reg, ld: u32, base: u32) -> Reg {
    let off = if st.kcontig { b.op3("mad.lo.u32", Class::R, st.cg4, ld, st.r0) } else { b.op3("mad.lo.u32", Class::R, st.r0, ld, st.cg4) };
    let off = b.u32("shl.b32", off, 2);
    let off = b.u32("add.u32", off, base);
    b.u32("add.u32", smem, off)
}

fn store(b: &mut Kb, st: &Stage, base: Reg, ld: u32, vals: &[[Reg; 4]], cur: Reg) {
    let addr = b.u32("add.u32", base, cur);
    let rs = st.tile.row_step();
    for (i, v) in vals.iter().enumerate() {
        let i = i as u32;
        if st.kcontig {
            for (e, x) in v.iter().enumerate() {
                b.emit(format_args!("st.shared.f32 [{addr}+{}], {x}", (i * rs + e as u32 * ld) * 4));
            }
        } else {
            b.emit(format_args!("st.shared.v4.f32 [{addr}+{}], {{{}, {}, {}, {}}}", i * rs * ld * 4, v[0], v[1], v[2], v[3]));
        }
    }
}

pub fn emit(ta: Op, tb: Op, vec: bool) -> Kernel {
    let s = SIMT;
    let mut b = Kb::new(&name(ta, tb, vec), s.threads);
    let h = stage::head(&mut b, s);
    let (ka, kb) = (ta == Op::N, tb == Op::T);
    let sa = stage::setup(&mut b, operand(s, true, ka), ka, vec, h.a, h.lda, h.m0, h.m, h.tid, s.bk);
    let sb = stage::setup(&mut b, operand(s, false, kb), kb, vec, h.b, h.ldb, h.n0, h.n, h.tid, s.bk);
    let smem = b.smem(2 * STAGE);
    let sta = store_base(&mut b, &sa, smem, LDA, 0);
    let stb = store_base(&mut b, &sb, smem, LDB, A_BYTES);

    let tm = b.u32("shr.u32", h.tid, 4);
    let tn = b.u32("and.b32", h.tid, 15);
    let ra = b.u32("shl.b32", tm, 4);
    let ra = b.u32("add.u32", smem, ra);
    let rb = b.u32("shl.b32", tn, 4);
    let rb = b.u32("add.u32", rb, A_BYTES);
    let rb = b.u32("add.u32", smem, rb);

    let rows = b.u32("shl.b32", tm, 2);
    let row0 = b.u32("add.u32", h.m0, rows);
    let cols = b.u32("shl.b32", tn, 2);
    let col0 = b.u32("add.u32", h.n0, cols);
    let slots: Vec<(u32, u32)> = (0..32).map(simt_slot).collect();
    let out = Out::new(&mut b, &h, row0, col0, &slots);
    let acc = stage::zero(&mut b, 32);
    for (j, &x) in acc.iter().enumerate() {
        let (ptr, _, with_c) = out.slot(&mut b, j);
        b.pemit(Some(Guard(with_c, false)), format_args!("ld.global.f32 {x}, [{ptr}]"));
    }

    let k0 = b.op1("mov.u32", Class::R, 0);
    let cur = b.op1("mov.u32", Class::R, 0);
    let t = b.op1("mov.u32", Class::R, 0);
    let kt = b.u32("add.u32", h.k, s.bk - 1);
    let tiles = b.u32("shr.u32", kt, s.bk.trailing_zeros());
    let va = sa.load(&mut b, k0, h.k);
    let vb = sb.load(&mut b, k0, h.k);
    store(&mut b, &sa, sta, LDA, &va, cur);
    store(&mut b, &sb, stb, LDB, &vb, cur);
    b.bar();

    let (top, end) = (b.label(), b.label());
    b.place(top);
    let done = b.setp("ge.u32", t, tiles);
    b.bra_uni(Some(Guard(done, false)), end);
    b.to2("add.u32", k0, k0, s.bk);
    let va = sa.load(&mut b, k0, h.k);
    let vb = sb.load(&mut b, k0, h.k);
    let pa = b.u32("add.u32", ra, cur);
    let pb = b.u32("add.u32", rb, cur);
    for kk in 0..s.bk {
        let lo: [Reg; 4] = std::array::from_fn(|_| b.reg(Class::F));
        let hi: [Reg; 4] = std::array::from_fn(|_| b.reg(Class::F));
        let w: [Reg; 4] = std::array::from_fn(|_| b.reg(Class::F));
        let v4 = |r: &[Reg; 4]| format!("{{{}, {}, {}, {}}}", r[0], r[1], r[2], r[3]);
        b.emit(format_args!("ld.shared.v4.f32 {}, [{pa}+{}]", v4(&lo), kk * LDA * 4));
        b.emit(format_args!("ld.shared.v4.f32 {}, [{pa}+{}]", v4(&hi), kk * LDA * 4 + 256));
        b.emit(format_args!("ld.shared.v4.f32 {}, [{pb}+{}]", v4(&w), kk * LDB * 4));
        for (j, &x) in acc.iter().enumerate() {
            let r = j / 4;
            let a = if r < 4 { lo[r] } else { hi[r - 4] };
            b.to3("fma.rn.f32", x, a, w[j % 4], x);
        }
    }
    let nxt = b.u32("xor.b32", cur, STAGE);
    store(&mut b, &sa, sta, LDA, &va, nxt);
    store(&mut b, &sb, stb, LDB, &vb, nxt);
    b.bar();
    b.emit(format_args!("mov.b32 {cur}, {nxt}"));
    b.to2("add.u32", t, t, 1);
    b.bra_uni(None, top);
    b.place(end);

    for (j, &x) in acc.iter().enumerate() {
        let (ptr, ok, _) = out.slot(&mut b, j);
        out.add_bias(&mut b, j, x);
        b.pemit(Some(Guard(ok, false)), format_args!("st.global.f32 [{ptr}], {x}"));
    }
    b.finish()
}
