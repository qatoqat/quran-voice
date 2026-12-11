//! Attention with RoPE, f32 SIMT on both architectures, in qv-nn's `ops::attn` order:
//! - `rope_rot`: rotated q and k (rows×d) by each row's position in its segment;
//! - `attn_fwd_{dh}`: one thread per (row, head): scores as one ascending-c chain per key, the
//!   max-subtracted exp32 softmax with an 8-lane sum, P saved in `span` slots, ctx = Σ p·v;
//! - `attn_dq_{dh}`: dS chains, P·dS 8-lane dot, c = p(ds − pd)/√dh saved over dS, dq = Σ c·k
//!   rotated back by −θ and added into dqkv;
//! - spans up to `attn8::SPAN_MAX` take `attn8`'s kernels (same order, eight lanes per item), and
//!   dk = Σ c·q, dv = Σ p·dO always does.
//!
//! Masks come as (kind, a, b): kind 0 is Band { left: a, right: b }, kind 1 Chunk { size: a, left: b }.

use super::grid::{NEG_INF, item, lanes, ld_u32, range_n};
use super::math::{self, Imm, add, div, fma, ld, mul, st, sub};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Kb, Kernel, Reg};

pub const BLOCK: u32 = 128;

/// (lo, hi) of query `i`'s keys in a segment of `len`.
pub(super) fn keys(b: &mut Kb, m: &Mask, i: Reg, len: Reg) -> (Reg, Reg) {
    let t = b.u32("min.u32", i, m.a);
    let blo = b.u32("sub.u32", i, t);
    let bhi = b.u32("add.u32", i, m.b);
    let bhi = b.u32("add.u32", bhi, 1);
    let bhi = b.u32("min.u32", bhi, len);
    let size = b.u32("max.u32", m.a, 1);
    let c = b.u32("div.u32", i, size);
    let t = b.u32("min.u32", c, m.b);
    let t = b.u32("sub.u32", c, t);
    let clo = b.u32("mul.lo.u32", t, size);
    let c1 = b.u32("add.u32", c, 1);
    let chi = b.u32("mul.lo.u32", c1, size);
    let chi = b.u32("min.u32", chi, len);
    let lo = b.op3("selp.b32", Class::R, clo, blo, m.chunk);
    let hi = b.op3("selp.b32", Class::R, chi, bhi, m.chunk);
    (lo, hi)
}

/// [qlo, qhi) of the queries that see key `j`.
pub(super) fn queries(b: &mut Kb, m: &Mask, j: Reg, len: Reg) -> (Reg, Reg) {
    let t = b.u32("min.u32", j, m.b);
    let blo = b.u32("sub.u32", j, t);
    let bhi = b.u32("add.u32", j, m.a);
    let bhi = b.u32("add.u32", bhi, 1);
    let bhi = b.u32("min.u32", bhi, len);
    let size = b.u32("max.u32", m.a, 1);
    let c = b.u32("div.u32", j, size);
    let clo = b.u32("mul.lo.u32", c, size);
    let c1 = b.u32("add.u32", c, m.b);
    let c1 = b.u32("add.u32", c1, 1);
    // (c + left + 1)·size can pass 2^32 (left up to 2^30); past the last chunk it is len anyway.
    let last = b.u32("div.u32", len, size);
    let last = b.u32("add.u32", last, 1);
    let c1 = b.u32("min.u32", c1, last);
    let chi = b.u32("mul.lo.u32", c1, size);
    let chi = b.u32("min.u32", chi, len);
    let lo = b.op3("selp.b32", Class::R, clo, blo, m.chunk);
    let hi = b.op3("selp.b32", Class::R, chi, bhi, m.chunk);
    (lo, hi)
}

pub(super) struct Mask {
    chunk: Reg,
    a: Reg,
    b: Reg,
}

pub(super) fn mask(b: &mut Kb) -> Mask {
    let kind = b.param(PTy::U32);
    let (a, bb) = (b.param(PTy::U32), b.param(PTy::U32));
    let chunk = b.setp("ne.u32", kind, 0);
    Mask { chunk, a, b: bb }
}

/// dh floats from element `idx` (a multiple of 4) on, as float4 loads.
pub(super) fn ld_vec(b: &mut Kb, base: Reg, idx: Reg, dh: usize) -> Vec<Reg> {
    let a = b.index(base, idx, 4);
    let mut v = vec![];
    for q in 0..dh / 4 {
        let r: Vec<Reg> = (0..4).map(|_| b.reg(Class::F)).collect();
        b.emit(format_args!("ld.global.v4.f32 {{{}, {}, {}, {}}}, [{a}+{}]", r[0], r[1], r[2], r[3], 16 * q));
        v.extend(r);
    }
    v
}

/// dh floats from element `idx` on, four at a time, each consumed by `f(b, c, value)` as it lands
/// (short live ranges: the head vectors already held stay the only large register sets).
pub(super) fn ld_each(b: &mut Kb, base: Reg, idx: Reg, dh: usize, mut f: impl FnMut(&mut Kb, usize, Reg)) {
    let a = b.index(base, idx, 4);
    for q in 0..dh / 4 {
        let r = [(); 4].map(|_| b.reg(Class::F));
        b.emit(format_args!("ld.global.v4.f32 {{{}, {}, {}, {}}}, [{a}+{}]", r[0], r[1], r[2], r[3], 16 * q));
        for (k, &v) in r.iter().enumerate() {
            f(b, 4 * q + k, v);
        }
    }
}

/// The thread's row, head, segment start and position: t = row·heads + head.
pub(super) fn row_head(b: &mut Kb, t: Reg, heads: Reg, sstart: Reg) -> (Reg, Reg, Reg, Reg) {
    let r = b.u32("div.u32", t, heads);
    let h = b.u32("rem.u32", t, heads);
    let gs = ld_u32(b, sstart, r);
    let i = b.u32("sub.u32", r, gs);
    (r, h, gs, i)
}

/// Element index of (row, head, c = 0) in a matrix of width `ld` with the head block at `off`.
pub(super) fn head_at(b: &mut Kb, row: Reg, ld: impl std::fmt::Display, off: impl std::fmt::Display, h: Reg, dh: usize) -> Reg {
    let x = b.op3("mad.lo.u32", Class::R, h, dh as u32, off);
    b.op3("mad.lo.u32", Class::R, row, ld, x)
}

/// (n = rows·d/2, qkv, q, k, sstart, cos, sin, d, half): rotation by each row's position.
fn rope_rot() -> Kernel {
    let mut b = Kb::new("rope_rot", 256);
    let n = b.param(PTy::U32);
    let [qkv, q, k, sstart, cos, sin] = [(); 6].map(|_| b.ptr());
    let (d, half) = (b.param(PTy::U32), b.param(PTy::U32));
    let (t, end) = item(&mut b, n);
    let hd = b.u32("shr.b32", d, 1);
    let r = b.u32("div.u32", t, hd);
    let rem = b.u32("rem.u32", t, hd);
    let h = b.u32("div.u32", rem, half);
    let i = b.u32("rem.u32", rem, half);
    let gs = ld_u32(&mut b, sstart, r);
    let pos = b.u32("sub.u32", r, gs);
    let ti = b.op3("mad.lo.u32", Class::R, pos, half, i);
    let (pc, ps) = (b.index(cos, ti, 4), b.index(sin, ti, 4));
    let (cs, sn) = (ld(&mut b, pc), ld(&mut b, ps));
    let dh = b.u32("shl.b32", half, 1);
    let col = b.op3("mad.lo.u32", Class::R, h, dh, i);
    let d3 = b.u32("mul.lo.u32", d, 3);
    for (dst, off) in [(q, None), (k, Some(d))] {
        let c = match off {
            Some(o) => b.u32("add.u32", col, o),
            None => col,
        };
        let s1 = b.op3("mad.lo.u32", Class::R, r, d3, c);
        let s2 = b.u32("add.u32", s1, half);
        let (p1, p2) = (b.index(qkv, s1, 4), b.index(qkv, s2, 4));
        let (x1, x2) = (ld(&mut b, p1), ld(&mut b, p2));
        let o1 = b.op3("mad.lo.u32", Class::R, r, d, col);
        let o2 = b.u32("add.u32", o1, half);
        let (a, c2) = (mul(&mut b, x1, cs), mul(&mut b, x2, sn));
        let y1 = sub(&mut b, a, c2);
        let (a, c2) = (mul(&mut b, x1, sn), mul(&mut b, x2, cs));
        let y2 = add(&mut b, a, c2);
        let (p1, p2) = (b.index(dst, o1, 4), b.index(dst, o2, 4));
        st(&mut b, p1, y1);
        st(&mut b, p2, y2);
    }
    b.place(end);
    b.finish()
}

/// (n = rows·heads, qkv, q, k, sstart, slen, p, out, d, heads, span, kind, a, b, √dh).
fn fwd(dh: usize) -> Kernel {
    let mut b = Kb::new(&format!("attn_fwd_{dh}"), BLOCK);
    let n = b.param(PTy::U32);
    let [qkv, q, k, sstart, slen, p, out] = [(); 7].map(|_| b.ptr());
    let [d, heads, span] = [(); 3].map(|_| b.param(PTy::U32));
    let m = mask(&mut b);
    let sq = b.param(PTy::F32);
    let (t, end) = item(&mut b, n);
    let (r, h, gs, i) = row_head(&mut b, t, heads, sstart);
    let gl = ld_u32(&mut b, slen, r);
    let (lo, hi) = keys(&mut b, &m, i, gl);
    let cnt = b.u32("sub.u32", hi, lo);
    let qi = head_at(&mut b, r, d, 0, h, dh);
    let qv = ld_vec(&mut b, q, qi, dh);
    let pb = b.op3("mad.lo.u32", Class::R, t, span, 0);
    let pa = b.index(p, pb, 4);
    let d3 = b.u32("mul.lo.u32", d, 3);
    let slot = |b: &mut Kb, u: Reg| {
        let a = b.wide(u, 4);
        b.add_u64(pa, a)
    };
    range_n(&mut b, 0, cnt, 2, |b, u| {
        let j = b.u32("add.u32", lo, u);
        let kr = b.u32("add.u32", gs, j);
        let ki = head_at(b, kr, d, 0, h, dh);
        let mut s = b.f32(0.0);
        ld_each(b, k, ki, dh, |b, c, v| s = fma(b, qv[c], v, s));
        let a = slot(b, u);
        st(b, a, s);
    });
    let mx = b.op1("mov.f32", Class::F, NEG_INF);
    range_n(&mut b, 0, cnt, 2, |b, u| {
        let a = slot(b, u);
        let v = ld(b, a);
        let v = div(b, v, sq);
        b.to2("max.f32", mx, mx, v);
    });
    let sum = lanes(&mut b, cnt, &mut |b, u, l| {
        let a = slot(b, u);
        let v = ld(b, a);
        let v = div(b, v, sq);
        let v = sub(b, v, mx);
        let e = math::exp32(b, v);
        st(b, a, e);
        add(b, l, e)
    });
    let inv = div(&mut b, Imm(1.0), sum);
    let o: Vec<Reg> = (0..dh).map(|_| b.f32(0.0)).collect();
    range_n(&mut b, 0, cnt, 2, |b, u| {
        let a = slot(b, u);
        let v = ld(b, a);
        let pv = mul(b, v, inv);
        st(b, a, pv);
        let j = b.u32("add.u32", lo, u);
        let vr = b.u32("add.u32", gs, j);
        let d2 = b.u32("shl.b32", d, 1);
        let vi = head_at(b, vr, d3, d2, h, dh);
        ld_each(b, qkv, vi, dh, |b, c, v| b.to3("fma.rn.f32", o[c], pv, v, o[c]));
    });
    let zero = b.f32(0.0);
    range_n(&mut b, cnt, span, 2, |b, u| {
        let a = slot(b, u);
        st(b, a, zero);
    });
    let oa = b.index(out, qi, 4);
    for (c, v) in o.iter().enumerate() {
        b.emit(format_args!("st.global.f32 [{oa}+{}], {v}", 4 * c));
    }
    b.place(end);
    b.finish()
}

/// dqkv[base + c] (+)= rotation of `x` (dh values) by −θ at `pos` (into zeros unless `acc`).
pub(super) fn add_unrotated(b: &mut Kb, x: &[Reg], pos: Reg, cos: Reg, sin: Reg, dst: Reg, acc: Reg) {
    let half = x.len() / 2;
    let ti = b.u32("mul.lo.u32", pos, half as u32);
    let (pc, ps) = (b.index(cos, ti, 4), b.index(sin, ti, 4));
    for t in 0..half {
        let cs = b.op1("ld.global.f32", Class::F, format_args!("[{pc}+{}]", 4 * t));
        let sn = b.op1("ld.global.f32", Class::F, format_args!("[{ps}+{}]", 4 * t));
        let ns = b.op1("neg.f32", Class::F, sn);
        let (a, c) = (mul(b, x[t], cs), mul(b, x[half + t], ns));
        let y1 = sub(b, a, c);
        let (a, c) = (mul(b, x[t], ns), mul(b, x[half + t], cs));
        let y2 = add(b, a, c);
        for (off, y) in [(t, y1), (half + t, y2)] {
            let o = b.f32(0.0);
            b.pemit(Some(crate::ptx::build::Guard(acc, false)), format_args!("ld.global.f32 {o}, [{dst}+{}]", 4 * off));
            let o = add(b, o, y);
            b.emit(format_args!("st.global.f32 [{dst}+{}], {o}", 4 * off));
        }
    }
}

pub fn all(dhs: &[usize]) -> Vec<Kernel> {
    let mut v = vec![rope_rot()];
    for &dh in dhs {
        v.extend([fwd(dh), super::attn_bwd::dq(dh)]);
    }
    v
}
