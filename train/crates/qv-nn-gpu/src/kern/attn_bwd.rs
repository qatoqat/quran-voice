//! Attention backward kernel for spans past `attn8::SPAN_MAX` (see `attn`): `attn_dq_{dh}` per
//! (query row, head) in qv-nn's `ops::attn::bwd` summation order; `attn8_dkv_{dh}` follows it.

use super::attn::{BLOCK, add_unrotated, head_at, keys, ld_each, ld_vec, mask, row_head};
use super::grid::{item, lanes, ld_u32, range_n};
use super::math::{div, fma, ld, mul, st, sub};
use crate::ptx::args::PTy;
use crate::ptx::build::{Kb, Kernel, Reg};

/// (n = rows·heads, qkv, k, dout, sstart, slen, p, ds, dqkv, cos, sin, d, heads, span, kind, a, b, √dh,
/// acc).
/// Leaves c = p·(ds − P·dS)/√dh in `ds` for `attn_dkv`.
pub fn dq(dh: usize) -> Kernel {
    let mut b = Kb::new(&format!("attn_dq_{dh}"), BLOCK);
    let n = b.param(PTy::U32);
    let [qkv, k, dout, sstart, slen, p, ds, dqkv, cos, sin] = [(); 10].map(|_| b.ptr());
    let [d, heads, span] = [(); 3].map(|_| b.param(PTy::U32));
    let m = mask(&mut b);
    let sq = b.param(PTy::F32);
    let accp = b.param(PTy::U32);
    let acc = b.setp("ne.u32", accp, 0);
    let (t, end) = item(&mut b, n);
    let (r, h, gs, i) = row_head(&mut b, t, heads, sstart);
    let gl = ld_u32(&mut b, slen, r);
    let (lo, hi) = keys(&mut b, &m, i, gl);
    let cnt = b.u32("sub.u32", hi, lo);
    let oi = head_at(&mut b, r, d, 0, h, dh);
    let dor = ld_vec(&mut b, dout, oi, dh);
    let pb = b.u32("mul.lo.u32", t, span);
    let (pa, da) = (b.index(p, pb, 4), b.index(ds, pb, 4));
    let d3 = b.u32("mul.lo.u32", d, 3);
    let d2 = b.u32("shl.b32", d, 1);
    let at = |b: &mut Kb, base: Reg, u: Reg| {
        let o = b.wide(u, 4);
        b.add_u64(base, o)
    };
    range_n(&mut b, 0, cnt, 2, |b, u| {
        let j = b.u32("add.u32", lo, u);
        let vr = b.u32("add.u32", gs, j);
        let vi = head_at(b, vr, d3, d2, h, dh);
        let mut s = b.f32(0.0);
        ld_each(b, qkv, vi, dh, |b, c, v| s = fma(b, dor[c], v, s));
        let a = at(b, da, u);
        st(b, a, s);
    });
    let pd = lanes(&mut b, cnt, &mut |b, u, l| {
        let (a1, a2) = (at(b, pa, u), at(b, da, u));
        let (pv, sv) = (ld(b, a1), ld(b, a2));
        fma(b, pv, sv, l)
    });
    let dq: Vec<Reg> = (0..dh).map(|_| b.f32(0.0)).collect();
    range_n(&mut b, 0, cnt, 2, |b, u| {
        let (a1, a2) = (at(b, pa, u), at(b, da, u));
        let (pv, sv) = (ld(b, a1), ld(b, a2));
        let c = sub(b, sv, pd);
        let c = mul(b, pv, c);
        let c = div(b, c, sq);
        st(b, a2, c);
        let j = b.u32("add.u32", lo, u);
        let kr = b.u32("add.u32", gs, j);
        let ki = head_at(b, kr, d, 0, h, dh);
        ld_each(b, k, ki, dh, |b, cc, v| b.to3("fma.rn.f32", dq[cc], c, v, dq[cc]));
    });
    let gi = head_at(&mut b, r, d3, 0, h, dh);
    let dst = b.index(dqkv, gi, 4);
    add_unrotated(&mut b, &dq, i, cos, sin, dst, acc);
    b.place(end);
    b.finish()
}
