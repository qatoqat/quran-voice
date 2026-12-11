//! fp16 tensor-core GEMM for sm_75: C (+)= scale_c · op(A)·op(B), operands staged from f32 times
//! power-of-two scales, rounded to fp16 in shared memory (rows padded by 8 halves, so ldmatrix is
//! conflict-free), fed by ldmatrix (`.trans` when the operand runs mn-contiguous) to
//! mma.m16n8k8 with f32 accumulators. 128×64 CTA tile, 4 warps of 64×32, K stage 32, two stages.

use super::Out;
use super::plan::{TC, TC3, operand, tc_slot};
use super::stage::{self, Stage};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Imm, Kb, Kernel, Reg};
use qv_nn::Op;

fn lds(tile_cols: u32) -> u32 {
    tile_cols + 8
}

/// Bytes of one operand's tile in shared memory.
fn bytes(st: &Stage) -> u32 {
    st.tile.rows * lds(st.tile.cols) * 2
}

/// Offset of (mn, k) in an operand tile: k-contiguous tiles are [mn][k], others [k][mn].
fn at(st: &Stage, mn: u32, k: u32) -> u32 {
    let l = lds(st.tile.cols);
    if st.kcontig { (mn * l + k) * 2 } else { (k * l + mn) * 2 }
}

pub fn name(ta: Op, tb: Op, vec: bool, split: bool) -> String {
    super::gemm_name(if split { "tc3" } else { "tc" }, ta, tb, vec)
}

/// `split`: each operand is staged as hi = fp16(x) and lo = fp16(x − hi), and C accumulates
/// hi·hi + hi·lo + lo·hi (three MMAs; only lo·lo, about u² of each product, is dropped), on K
/// stages of 16 so the four tiles fit shared memory as two did.
pub fn emit(ta: Op, tb: Op, vec: bool, split: bool) -> Kernel {
    let s = if split { TC3 } else { TC };
    let mut b = Kb::new(&name(ta, tb, vec, split), s.threads);
    let h = stage::head(&mut b, s);
    let [scale_a, scale_b, scale_c] = [(); 3].map(|_| b.param(PTy::F32));
    let [amax_a, amax_b] = [(); 2].map(|_| b.param(PTy::U64));
    let (scale_a, inv_a) = dev_scale(&mut b, amax_a, scale_a);
    let (scale_b, inv_b) = dev_scale(&mut b, amax_b, scale_b);
    let scale_c = b.op2("mul.rn.f32", Class::F, scale_c, inv_a);
    let scale_c = b.op2("mul.rn.f32", Class::F, scale_c, inv_b);
    let (ka, kb) = (ta == Op::N, tb == Op::T);
    let sa = stage::setup(&mut b, operand(s, true, ka), ka, vec, h.a, h.lda, h.m0, h.m, h.tid, s.bk);
    let sb = stage::setup(&mut b, operand(s, false, kb), kb, vec, h.b, h.ldb, h.n0, h.n, h.tid, s.bk);
    let tiles_per = if split { 2 } else { 1 };
    let a_bytes = bytes(&sa).next_multiple_of(16);
    let b_bytes = bytes(&sb).next_multiple_of(16);
    let b_off = tiles_per * a_bytes;
    let stage_bytes = (b_off + tiles_per * b_bytes).next_multiple_of(16);
    let smem = b.smem(2 * stage_bytes);

    let store_base = |b: &mut Kb, st: &Stage, base: u32| {
        let off = b.op3("mad.lo.u32", Class::R, st.r0, lds(st.tile.cols), st.cg4);
        let off = b.u32("shl.b32", off, 1);
        let off = b.u32("add.u32", off, base);
        b.u32("add.u32", smem, off)
    };
    let (sta, stb) = (store_base(&mut b, &sa, 0), store_base(&mut b, &sb, b_off));

    let warp = b.u32("shr.u32", h.tid, 5);
    let lane = b.u32("and.b32", h.tid, 31);
    let wm = b.u32("shr.u32", warp, 1);
    let wn = b.u32("and.b32", warp, 1);
    let q = b.u32("shr.u32", lane, 3);
    let rr = b.u32("and.b32", lane, 7);
    let q_lo = b.u32("and.b32", q, 1);
    let q_hi = b.u32("shr.u32", q, 1);
    // ldmatrix: lane l addresses row l%8 of matrix q = l/8; A's matrices step m first, B's k first.
    let ldm_base = |b: &mut Kb, st: &Stage, wtile: Reg, wsize: u32, qm: Reg, qk: Reg, base: u32| {
        let mnw = b.u32("mul.lo.u32", wtile, wsize);
        let mn = b.op3("mad.lo.u32", Class::R, qm, 8, mnw);
        let k = b.u32("shl.b32", qk, 3);
        let (row, col) = if st.kcontig { (b.u32("add.u32", mn, rr), k) } else { (b.u32("add.u32", k, rr), mn) };
        let off = b.op3("mad.lo.u32", Class::R, row, lds(st.tile.cols), col);
        let off = b.u32("shl.b32", off, 1);
        let off = b.u32("add.u32", off, base);
        b.u32("add.u32", smem, off)
    };
    let lda_base = ldm_base(&mut b, &sa, wm, 64, q_lo, q_hi, 0);
    let ldb_base = ldm_base(&mut b, &sb, wn, 32, q_hi, q_lo, b_off);

    let acc = stage::zero(&mut b, 64);
    let k0 = b.op1("mov.u32", Class::R, 0);
    let cur = b.op1("mov.u32", Class::R, 0);
    let t = b.op1("mov.u32", Class::R, 0);
    let kt = b.u32("add.u32", h.k, s.bk - 1);
    let tiles = b.u32("shr.u32", kt, s.bk.trailing_zeros());

    let unit_a = b.setp("eq.f32", scale_a, Imm(1.0));
    let unit_b = b.setp("eq.f32", scale_b, Imm(1.0));
    // Converts and stores one operand's stage; scales of 1 (CTA-uniform) skip the multiply.
    let store = |b: &mut Kb, st: &Stage, base: Reg, vals: &[[Reg; 4]], at_off: Reg, scale: Reg, unit: Reg, lo_off: u32| {
        let addr = b.u32("add.u32", base, at_off);
        let step = st.tile.row_step() * lds(st.tile.cols) * 2;
        let (scaled, done) = (b.label(), b.label());
        b.bra_uni(Some(Guard(unit, true)), scaled);
        for mul in [false, true] {
            for (i, v) in vals.iter().enumerate() {
                let (mut hs, mut ls) = (vec![], vec![]);
                for &x in v {
                    let y = if mul { b.op2("mul.rn.f32", Class::F, x, scale) } else { x };
                    let h = b.op1("cvt.rn.f16.f32", Class::H, y);
                    if split {
                        let hf = b.op1("cvt.f32.f16", Class::F, h);
                        let r = b.op2("sub.rn.f32", Class::F, y, hf);
                        ls.push(b.op1("cvt.rn.f16.f32", Class::H, r));
                    }
                    hs.push(h);
                }
                for (vs, off) in [(&hs, 0), (&ls, lo_off)].into_iter().filter(|p| !p.0.is_empty()) {
                    let lo = b.op1("mov.b32", Class::R, format_args!("{{{}, {}}}", vs[0], vs[1]));
                    let hi = b.op1("mov.b32", Class::R, format_args!("{{{}, {}}}", vs[2], vs[3]));
                    b.emit(format_args!("st.shared.v2.b32 [{addr}+{}], {{{lo}, {hi}}}", off + i as u32 * step));
                }
            }
            if !mul {
                b.bra_uni(None, done);
                b.place(scaled);
            }
        }
        b.place(done);
    };
    let va = sa.load(&mut b, k0, h.k);
    let vb = sb.load(&mut b, k0, h.k);
    store(&mut b, &sa, sta, &va, cur, scale_a, unit_a, a_bytes);
    store(&mut b, &sb, stb, &vb, cur, scale_b, unit_b, b_bytes);
    b.bar();

    let (top, end) = (b.label(), b.label());
    b.place(top);
    let done = b.setp("ge.u32", t, tiles);
    b.bra_uni(Some(Guard(done, false)), end);
    b.to2("add.u32", k0, k0, s.bk);
    let va = sa.load(&mut b, k0, h.k);
    let vb = sb.load(&mut b, k0, h.k);
    let abase = b.u32("add.u32", lda_base, cur);
    let bbase = b.u32("add.u32", ldb_base, cur);
    for ks in 0..s.bk / 16 {
        let frags = |b: &mut Kb, lo: u32| -> (Vec<[Reg; 4]>, Vec<[Reg; 4]>) {
            let a = (0..4).map(|mt| ldmatrix(b, !sa.kcontig, abase, lo * a_bytes + at(&sa, mt * 16, ks * 16))).collect();
            let q = (0..2).map(|np| ldmatrix(b, !sb.kcontig, bbase, lo * b_bytes + at(&sb, np * 16, ks * 16))).collect();
            (a, q)
        };
        let hi = frags(&mut b, 0);
        let lo = if split { Some(frags(&mut b, 1)) } else { None };
        // Small terms first: lo·hi, hi·lo, then hi·hi.
        let pairs: Vec<(&Vec<[Reg; 4]>, &Vec<[Reg; 4]>)> = match &lo {
            Some(l) => vec![(&l.0, &hi.1), (&hi.0, &l.1), (&hi.0, &hi.1)],
            None => vec![(&hi.0, &hi.1)],
        };
        for half in 0..2 {
            for mt in 0..4 {
                for nt in 0..4 {
                    let d = &acc[mt * 16 + nt * 4..][..4];
                    let dl = format!("{{{}, {}, {}, {}}}", d[0], d[1], d[2], d[3]);
                    for (afr, bq) in &pairs {
                        let bf = bq[nt / 2][(nt % 2) * 2 + half];
                        let (a0, a1) = (afr[mt][2 * half], afr[mt][2 * half + 1]);
                        b.emit(format_args!("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {dl}, {{{a0}, {a1}}}, {{{bf}}}, {dl}"));
                    }
                }
            }
        }
    }
    let nxt = b.u32("xor.b32", cur, stage_bytes);
    store(&mut b, &sa, sta, &va, nxt, scale_a, unit_a, a_bytes);
    store(&mut b, &sb, stb, &vb, nxt, scale_b, unit_b, b_bytes);
    b.bar();
    b.emit(format_args!("mov.b32 {cur}, {nxt}"));
    b.to2("add.u32", t, t, 1);
    b.bra_uni(None, top);
    b.place(end);

    // Epilogue: thread base (rb, cb) = tc_base(tid); slots add tc_slot offsets.
    let g = b.u32("shr.u32", lane, 2);
    let rb = b.op3("mad.lo.u32", Class::R, wm, 64, g);
    let cb = b.u32("and.b32", lane, 3);
    let cb = b.u32("shl.b32", cb, 1);
    let cb = b.op3("mad.lo.u32", Class::R, wn, 32, cb);
    let row0 = b.u32("add.u32", h.m0, rb);
    let col0 = b.u32("add.u32", h.n0, cb);
    let out = Out::new(&mut b, &h, row0, col0, &(0..64).map(tc_slot).collect::<Vec<_>>());
    for (j, &x) in acc.iter().enumerate() {
        let (ptr, ok, with_c) = out.slot(&mut b, j);
        let cv = b.f32(0.0);
        b.pemit(Some(Guard(with_c, false)), format_args!("ld.global.f32 {cv}, [{ptr}]"));
        let y = b.op3("fma.rn.f32", Class::F, x, scale_c, cv);
        out.add_bias(&mut b, j, y);
        b.pemit(Some(Guard(ok, false)), format_args!("st.global.f32 [{ptr}], {y}"));
    }
    b.finish()
}

/// Target of the device scale: an operand's amax lands in [2^AMAX_EXP, 2^(AMAX_EXP+1)), leaving
/// fp16 one binade of headroom above it and 29 normal binades below.
pub const AMAX_EXP: i32 = 14;

/// The power of two 2^s, s = AMAX_EXP − ⌊log2 amax⌋ clamped to ±63, from the f32 amax bits at
/// `slot` (0: no slot); `scale`·2^s and 2^−s. A zero, inf or NaN amax (or no slot) gives s = 0.
fn dev_scale(b: &mut Kb, slot: Reg, scale: Reg) -> (Reg, Reg) {
    let has = b.setp("ne.u64", slot, 0);
    let w = b.op1("mov.u32", Class::R, 0);
    b.pemit(Some(Guard(has, false)), format_args!("ld.global.u32 {w}, [{slot}]"));
    let e = b.u32("shr.u32", w, 23);
    let top = b.op1("mov.u32", Class::R, 127 + AMAX_EXP);
    let s = b.op2("sub.s32", Class::R, top, e);
    let s = b.op2("max.s32", Class::R, s, -63);
    let s = b.op2("min.s32", Class::R, s, 63);
    let nz = b.setp("ne.u32", w, 0);
    let fin = b.setp("lt.u32", w, 0x7F80_0000);
    let ok = b.and_p(nz, fin);
    let s = b.op3("selp.b32", Class::R, s, 0, ok);
    let up = b.u32("add.u32", s, 127);
    let up = b.u32("shl.b32", up, 23);
    let bias = b.op1("mov.u32", Class::R, 127);
    let dn = b.op2("sub.s32", Class::R, bias, s);
    let dn = b.u32("shl.b32", dn, 23);
    let (up, dn) = (b.op1("mov.b32", Class::F, up), b.op1("mov.b32", Class::F, dn));
    (b.op2("mul.rn.f32", Class::F, scale, up), dn)
}

fn ldmatrix(b: &mut Kb, trans: bool, base: Reg, off: u32) -> [Reg; 4] {
    let r: [Reg; 4] = std::array::from_fn(|_| b.reg(Class::R));
    let tr = if trans { ".trans" } else { "" };
    b.emit(format_args!("ldmatrix.sync.aligned.m8n8.x4{tr}.shared.b16 {{{}, {}, {}, {}}}, [{base}+{off}]", r[0], r[1], r[2], r[3]));
    r
}
