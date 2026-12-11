//! AdamW as qv-nn's `optim` computes it, over its CHUNK pieces (tensor-local ranges of at most
//! 2^14 values): `adam_sumsq` sums g² in f64 per piece, serially as qv-nn's iterator sum does, after
//! undoing the loss scale (a power of two, so exact); the host adds the pieces per tensor and
//! derives the clip coefficients; `adam_update` applies Burn's update with them.

use super::grid::{item, ld_u32, range_n};
use super::math::{add, div, ld, mul, st, sub};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel};

/// (pieces, g, ranges [a, b] u32 pairs, out f64 per piece, 1/S).
fn sumsq() -> Kernel {
    let mut b = Kb::new("adam_sumsq", 64);
    let n = b.param(PTy::U32);
    let (g, ranges, out) = (b.ptr(), b.ptr(), b.ptr());
    let inv_s = b.param(PTy::F32);
    let (c, end) = item(&mut b, n);
    let c2 = b.u32("shl.b32", c, 1);
    let lo = ld_u32(&mut b, ranges, c2);
    let c3 = b.u32("add.u32", c2, 1);
    let hi = ld_u32(&mut b, ranges, c3);
    let s = b.op1("mov.f64", Class::Fd, "0d0000000000000000");
    range_n(&mut b, lo, hi, 16, |b, i| {
        let a = b.index(g, i, 4);
        let v = ld(b, a);
        let v = mul(b, v, inv_s);
        let d = b.op1("cvt.f64.f32", Class::Fd, v);
        let sq = b.op2("mul.rn.f64", Class::Fd, d, d);
        b.to2("add.rn.f64", s, s, sq);
    });
    let o = b.index(out, c, 8);
    b.emit(format_args!("st.global.f64 [{o}], {s}"));
    b.place(end);
    b.finish()
}

pub const UPDATE_BLOCK: u32 = 256;

/// One CTA per row of `table` [lo, hi, coef bits, keep bits] (a piece cut into 256-value runs):
/// (p, g, m, v, table, 1/S, lr, β1, 1−β1, β2, 1−β2, bc1, bc2, ε).
fn update() -> Kernel {
    let mut b = Kb::new("adam_update", UPDATE_BLOCK);
    let [p, g, m, v, table] = [(); 5].map(|_| b.ptr());
    let [inv_s, lr, b1, omb1, b2, omb2, bc1, bc2, eps] = [(); 9].map(|_| b.param(PTy::F32));
    let z = b.sreg("%ctaid.x");
    let z4 = b.u32("shl.b32", z, 2);
    let tp = b.index(table, z4, 4);
    let lo = b.op1("ld.global.u32", Class::R, format_args!("[{tp}]"));
    let hi = b.op1("ld.global.u32", Class::R, format_args!("[{tp}+4]"));
    let coef = b.op1("ld.global.f32", Class::F, format_args!("[{tp}+8]"));
    let keep = b.op1("ld.global.f32", Class::F, format_args!("[{tp}+12]"));
    let tid = b.sreg("%tid.x");
    let i = b.u32("add.u32", lo, tid);
    let end = b.label();
    let out = b.setp("ge.u32", i, hi);
    b.bra(Some(Guard(out, false)), end);
    let [pa, ga, ma, va] = [p, g, m, v].map(|x| b.index(x, i, 4));
    let gv = ld(&mut b, ga);
    let gv = mul(&mut b, gv, inv_s);
    let gv = mul(&mut b, gv, coef);
    let mv = ld(&mut b, ma);
    let t1 = mul(&mut b, mv, b1);
    let t2 = mul(&mut b, gv, omb1);
    let mv = add(&mut b, t1, t2);
    let vv = ld(&mut b, va);
    let t1 = mul(&mut b, vv, b2);
    let gg = mul(&mut b, gv, gv);
    let t2 = mul(&mut b, gg, omb2);
    let vv = add(&mut b, t1, t2);
    let pv = ld(&mut b, pa);
    let mh = div(&mut b, mv, bc1);
    let vh = div(&mut b, vv, bc2);
    let sq = b.op1("sqrt.rn.f32", Class::F, vh);
    let den = add(&mut b, sq, eps);
    let u = div(&mut b, mh, den);
    let u = mul(&mut b, lr, u);
    let pk = mul(&mut b, pv, keep);
    let pn = sub(&mut b, pk, u);
    st(&mut b, ma, mv);
    st(&mut b, va, vv);
    st(&mut b, pa, pn);
    b.place(end);
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    vec![sumsq(), update()]
}
