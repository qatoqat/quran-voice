//! LayerNorm and log-softmax in qv-nn's exact order: `ops::norm` (8-lane mean and variance; serial
//! Σ in the backward; 256-row partials for dγ and dβ) and `ops::softmax` (one thread per row).

use super::grid::{at, item, range, range_n, range_step, tree8};
use super::math::{Imm, add, div, fma, ld, mul, st, sub};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel};

pub const ROW_BLOCK: u32 = 128;
/// Rows per dγ/dβ partial (qv-nn's RCHUNK).
pub const CHUNK: u32 = 256;

/// Rows per CTA of `ln_fwd`: eight threads a row, thread l summing elements l, l + 8, … in
/// order (qv-nn's lane l), then the lanes' tree through shuffles.
pub const FWD_ROWS: u32 = 32;
/// Rows per CTA of `ln_dx`: one warp per 32 rows, one thread per row for the serial sums, which
/// read rows staged through shared tiles of 32 columns so global loads stay coalesced.
pub const DX_ROWS: u32 = 64;
const DX_WARP_FLOATS: u32 = 2 * 32 * 33 + 4 * 32;

/// (rows, x, gamma, beta, y, mean, rstd, d, inv_d, eps).
fn fwd() -> Kernel {
    let mut b = Kb::new("ln_fwd", FWD_ROWS * 8);
    let rows = b.param(PTy::U32);
    let [x, g, be, y, mean, rstd] = [(); 6].map(|_| b.ptr());
    let d = b.param(PTy::U32);
    let (inv_d, eps) = (b.param(PTy::F32), b.param(PTy::F32));
    let tid = b.sreg("%tid.x");
    let cta = b.sreg("%ctaid.x");
    let l = b.u32("and.b32", tid, 7);
    let rr = b.u32("shr.u32", tid, 3);
    let r = b.op3("mad.lo.u32", Class::R, cta, FWD_ROWS, rr);
    let ok = b.setp("lt.u32", r, rows);
    let hi = b.op3("selp.b32", Class::R, d, 0, ok);
    let row = b.u32("mul.lo.u32", r, d);
    let s = b.f32(0.0);
    range_step(&mut b, l, hi, 8, 4, |b, j| {
        let p = at(b, x, row, 1, j);
        let v = ld(b, p);
        b.to2("add.rn.f32", s, s, v);
    });
    let s = tree8(&mut b, s);
    let mu = mul(&mut b, s, inv_d);
    let ss = b.f32(0.0);
    range_step(&mut b, l, hi, 8, 4, |b, j| {
        let p = at(b, x, row, 1, j);
        let v = ld(b, p);
        let dv = sub(b, v, mu);
        b.to3("fma.rn.f32", ss, dv, dv, ss);
    });
    let ss = tree8(&mut b, ss);
    let var = mul(&mut b, ss, inv_d);
    let ve = add(&mut b, var, eps);
    let sq = b.op1("sqrt.rn.f32", Class::F, ve);
    let rs = div(&mut b, Imm(1.0), sq);
    range_step(&mut b, l, hi, 8, 4, |b, j| {
        let p = at(b, x, row, 1, j);
        let v = ld(b, p);
        let xh = sub(b, v, mu);
        let xh = mul(b, xh, rs);
        let (pg, pb) = (b.index(g, j, 4), b.index(be, j, 4));
        let (gv, bv) = (ld(b, pg), ld(b, pb));
        let o = fma(b, xh, gv, bv);
        let py = at(b, y, row, 1, j);
        st(b, py, o);
    });
    let first = b.setp("eq.u32", l, 0);
    let w = b.and_p(first, ok);
    let (pm, pr) = (b.index(mean, r, 4), b.index(rstd, r, 4));
    b.pemit(Some(Guard(w, false)), format_args!("st.global.f32 [{pm}], {mu}"));
    b.pemit(Some(Guard(w, false)), format_args!("st.global.f32 [{pr}], {rs}"));
    b.finish()
}

/// (rows, x, gamma, mean, rstd, dy, dx, d, inv_d, acc): dx (+)= rs·(dy·γ − mg − x̂·mgx), with
/// mg = Σ dy·γ / d and mgx = Σ (dy·γ)·x̂ / d as serial ascending sums (qv-nn's order).
fn dx() -> Kernel {
    let mut b = Kb::new("ln_dx", DX_ROWS);
    let rows = b.param(PTy::U32);
    let [x, g, mean, rstd, dy, dx] = [(); 6].map(|_| b.ptr());
    let d = b.param(PTy::U32);
    let inv_d = b.param(PTy::F32);
    let accp = b.param(PTy::U32);
    let acc = b.setp("ne.u32", accp, 0);
    let smem = b.smem(DX_ROWS / 32 * DX_WARP_FLOATS * 4);
    let tid = b.sreg("%tid.x");
    let cta = b.sreg("%ctaid.x");
    let lane = b.u32("and.b32", tid, 31);
    let wp = b.u32("shr.u32", tid, 5);
    let wr = b.u32("shl.b32", wp, 5);
    let r0 = b.op3("mad.lo.u32", Class::R, cta, DX_ROWS, wr);
    let wb = b.op3("mad.lo.u32", Class::R, wp, DX_WARP_FLOATS * 4, smem);
    const XH: u32 = 32 * 33 * 4;
    const ST: u32 = 2 * XH;
    let lane4 = b.u32("shl.b32", lane, 2);
    let col = b.u32("add.u32", wb, lane4);
    let mine = b.op3("mad.lo.u32", Class::R, lane, 33 * 4, wb);
    let my = b.u32("add.u32", r0, lane);
    let my_ok = b.setp("lt.u32", my, rows);
    let (pm, pr) = (b.index(mean, my, 4), b.index(rstd, my, 4));
    let (mu, rs) = (b.f32(0.0), b.f32(0.0));
    b.pemit(Some(Guard(my_ok, false)), format_args!("ld.global.f32 {mu}, [{pm}]"));
    b.pemit(Some(Guard(my_ok, false)), format_args!("ld.global.f32 {rs}, [{pr}]"));
    b.emit(format_args!("st.shared.f32 [{col}+{ST}], {mu}"));
    b.emit(format_args!("st.shared.f32 [{col}+{}], {rs}", ST + 128));
    b.bar();
    let (sg, sgx) = (b.f32(0.0), b.f32(0.0));
    let j0 = b.op1("mov.u32", Class::R, 0);
    let (top, done) = (b.label(), b.label());
    b.place(top);
    let fin = b.setp("ge.u32", j0, d);
    b.bra_uni(Some(Guard(fin, false)), done);
    let j = b.u32("add.u32", j0, lane);
    let cok = b.setp("lt.u32", j, d);
    let gv = b.f32(0.0);
    let pg = b.index(g, j, 4);
    b.pemit(Some(Guard(cok, false)), format_args!("ld.global.f32 {gv}, [{pg}]"));
    for i in 0..32u32 {
        let row = b.u32("add.u32", r0, i);
        let rok = b.setp("lt.u32", row, rows);
        let ok = b.and_p(rok, cok);
        let (xv, dyv) = (b.f32(0.0), b.f32(0.0));
        let (px, pdy) = (at(&mut b, x, row, d, j), at(&mut b, dy, row, d, j));
        b.pemit(Some(Guard(ok, false)), format_args!("ld.global.f32 {xv}, [{px}]"));
        b.pemit(Some(Guard(ok, false)), format_args!("ld.global.f32 {dyv}, [{pdy}]"));
        let m = b.op1("ld.shared.f32", Class::F, format_args!("[{wb}+{}]", ST + 4 * i));
        let r = b.op1("ld.shared.f32", Class::F, format_args!("[{wb}+{}]", ST + 128 + 4 * i));
        let gh = mul(&mut b, dyv, gv);
        let xh = sub(&mut b, xv, m);
        let xh = mul(&mut b, xh, r);
        b.emit(format_args!("st.shared.f32 [{col}+{}], {gh}", i * 132));
        b.emit(format_args!("st.shared.f32 [{col}+{}], {xh}", XH + i * 132));
    }
    b.bar();
    let left = b.u32("sub.u32", d, j0);
    for jj in 0..32u32 {
        let on = b.setp("gt.u32", left, jj);
        let gd = Some(Guard(on, false));
        let (gh, xh) = (b.reg(Class::F), b.reg(Class::F));
        b.pemit(gd, format_args!("ld.shared.f32 {gh}, [{mine}+{}]", 4 * jj));
        b.pemit(gd, format_args!("ld.shared.f32 {xh}, [{mine}+{}]", XH + 4 * jj));
        b.pemit(gd, format_args!("add.rn.f32 {sg}, {sg}, {gh}"));
        b.pemit(gd, format_args!("fma.rn.f32 {sgx}, {gh}, {xh}, {sgx}"));
    }
    b.bar();
    b.to2("add.u32", j0, j0, 32);
    b.bra_uni(None, top);
    b.place(done);
    let mg = mul(&mut b, sg, inv_d);
    let mgx = mul(&mut b, sgx, inv_d);
    b.emit(format_args!("st.shared.f32 [{col}+{}], {mg}", ST + 256));
    b.emit(format_args!("st.shared.f32 [{col}+{}], {mgx}", ST + 384));
    b.bar();
    let past = b.u32("min.u32", r0, rows);
    let left = b.u32("sub.u32", rows, past);
    let iend = b.u32("min.u32", left, 32);
    range(&mut b, 0, iend, |b, i| {
        let row = b.u32("add.u32", r0, i);
        let i4 = b.u32("shl.b32", i, 2);
        let sa = b.u32("add.u32", wb, i4);
        let [m, r, mg, mgx] = [0, 128, 256, 384].map(|o| b.op1("ld.shared.f32", Class::F, format_args!("[{sa}+{}]", ST + o)));
        range_step(b, lane, d, 32, 3, |b, j| {
            let (px, pdy, pg) = (at(b, x, row, d, j), at(b, dy, row, d, j), b.index(g, j, 4));
            let (xv, dyv, gv) = (ld(b, px), ld(b, pdy), ld(b, pg));
            let xh = sub(b, xv, m);
            let xh = mul(b, xh, r);
            let gh = mul(b, dyv, gv);
            let t = sub(b, gh, mg);
            let u = mul(b, xh, mgx);
            let t = sub(b, t, u);
            let t = mul(b, r, t);
            let p = at(b, dx, row, d, j);
            let o = b.f32(0.0);
            b.pemit(Some(Guard(acc, false)), format_args!("ld.global.f32 {o}, [{p}]"));
            let o = add(b, o, t);
            st(b, p, o);
        });
    });
    b.finish()
}

/// Partials over CHUNK rows: (rows, x, mean, rstd, dy, part, d); part[c·2d + j] = Σ dy·x̂ (fma),
/// part[c·2d + d + j] = Σ dy, rows ascending. Grid (⌈d/128⌉, chunks).
fn part() -> Kernel {
    let mut b = Kb::new("ln_part", ROW_BLOCK);
    let rows = b.param(PTy::U32);
    let [x, mean, rstd, dy, part] = [(); 5].map(|_| b.ptr());
    let d = b.param(PTy::U32);
    let (j, end) = item(&mut b, d);
    let c = b.sreg("%ctaid.y");
    let r0 = b.u32("mul.lo.u32", c, CHUNK);
    let r1 = b.u32("add.u32", r0, CHUNK);
    let r1 = b.u32("min.u32", r1, rows);
    let (pg, pb) = (b.f32(0.0), b.f32(0.0));
    range_n(&mut b, r0, r1, 4, |b, r| {
        let (pm, pr) = (b.index(mean, r, 4), b.index(rstd, r, 4));
        let (mu, rs) = (ld(b, pm), ld(b, pr));
        let (px, pdy) = (at(b, x, r, d, j), at(b, dy, r, d, j));
        let (xv, dyv) = (ld(b, px), ld(b, pdy));
        let xh = sub(b, xv, mu);
        let xh = mul(b, xh, rs);
        b.to3("fma.rn.f32", pg, dyv, xh, pg);
        b.to2("add.rn.f32", pb, pb, dyv);
    });
    let d2 = b.u32("shl.b32", d, 1);
    let o = at(&mut b, part, c, d2, j);
    st(&mut b, o, pg);
    let jd = b.u32("add.u32", j, d);
    let o = at(&mut b, part, c, d2, jd);
    st(&mut b, o, pb);
    b.place(end);
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    vec![fwd(), dx(), part(), super::softmax::lsm_fwd(), super::softmax::lsm_bwd()]
}
