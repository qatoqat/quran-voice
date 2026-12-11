//! The backward kernels of `attn8`: `attn8_dq_{dh}` per (query row, head) and `attn8_dkv_{dh}`
//! per (key row, head), eight lanes each, in qv-nn's `ops::attn::bwd` order.

use super::attn::{Mask, head_at, keys, ld_each, ld_vec, mask, queries, row_head};
use super::attn8::{ITEMS, SPAN_MAX, BLOCK, MS, add_unrot, lane, lane_addr, ld_pairs, pairs, slot, slot_products};
use super::grid::{ld_u32, range_n, tree8};
use super::math::{self, add, div, fma, mul, sub};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel, Reg};

/// (n = rows·heads, qkv, k, dout, sstart, slen, p, ds, dqkv, cos, sin, d, heads, span, kind, a, b, √dh,
/// acc): dqkv (+)= (into zeros unless acc).
pub(super) fn dq(dh: usize) -> Kernel {
    let mut b = Kb::new(&format!("attn8_dq_{dh}"), BLOCK);
    let n = b.param(PTy::U32);
    let [qkv, k, dout, sstart, slen, p, ds, dqkv, cos, sin] = [(); 10].map(|_| b.ptr());
    let [d, heads, span] = [(); 3].map(|_| b.param(PTy::U32));
    let m = mask(&mut b);
    let sq = b.param(PTy::F32);
    let accp = b.param(PTy::U32);
    let acc = b.setp("ne.u32", accp, 0);
    let smem = b.smem(ITEMS * SPAN_MAX as u32 * 4);
    let ln = lane(&mut b, n, Some(smem));
    let (r, h, gs, i) = row_head(&mut b, ln.t, heads, sstart);
    let gl = ld_u32(&mut b, slen, r);
    let (lo, hi) = keys(&mut b, &m, i, gl);
    let cnt = b.u32("sub.u32", hi, lo);
    let oi = head_at(&mut b, r, d, 0, h, dh);
    let dor = ld_vec(&mut b, dout, oi, dh);
    let d3 = b.u32("mul.lo.u32", d, 3);
    let d2 = b.u32("shl.b32", d, 1);
    let pb = b.u32("mul.lo.u32", ln.t, span);
    let (pa, da) = (b.index(p, pb, 4), b.index(ds, pb, 4));
    let pdl = b.f32(0.0);
    let mut sl = vec![];
    for mi in 0..MS {
        let (u, valid, vr) = slot(&mut b, &ln, mi, lo, cnt, gs);
        let vi = head_at(&mut b, vr, d3, d2, h, dh);
        let mut s = b.f32(0.0);
        ld_each(&mut b, qkv, vi, dh, |b, c, v| s = fma(b, dor[c], v, s));
        let o = b.wide(u, 4);
        let (a1, a2) = (b.add_u64(pa, o), b.add_u64(da, o));
        let pv = b.f32(0.0);
        b.pemit(Some(Guard(valid, false)), format_args!("ld.global.f32 {pv}, [{a1}]"));
        let f = fma(&mut b, pv, s, pdl);
        b.to3("selp.f32", pdl, f, pdl, valid);
        sl.push((u, valid, s, pv, a2));
    }
    let pd = tree8(&mut b, pdl);
    for &(u, valid, s, pv, a2) in &sl {
        let c = sub(&mut b, s, pd);
        let c = mul(&mut b, pv, c);
        let c = div(&mut b, c, sq);
        let w = b.and_p(valid, ln.ok);
        b.pemit(Some(Guard(w, false)), format_args!("st.global.f32 [{a2}], {c}"));
        let u4 = b.u32("shl.b32", u, 2);
        let sa = b.u32("add.u32", ln.srow, u4);
        b.pemit(Some(Guard(valid, false)), format_args!("st.shared.f32 [{sa}], {c}"));
    }
    b.bar();
    let pr = pairs(&mut b, ln.l, dh);
    let zero = b.op1("mov.u32", Class::R, 0);
    let dqv = slot_products(&mut b, &ln, cnt, lo, gs, k, d, zero, h, &pr, dh);
    let gi = head_at(&mut b, r, d3, 0, h, dh);
    let dst = b.index(dqkv, gi, 4);
    add_unrot(&mut b, &dqv, &pr, ln.ok, acc, ln.l, i, cos, sin, dst, dh);
    b.finish()
}

/// (n = rows·heads, q, dout, sstart, slen, p, ds, dqkv, cos, sin, d, heads, span, kind, a, b, acc).
pub(super) fn dkv(dh: usize) -> Kernel {
    let mut b = Kb::new(&format!("attn8_dkv_{dh}"), BLOCK);
    let n = b.param(PTy::U32);
    let [q, dout, sstart, slen, p, ds, dqkv, cos, sin] = [(); 9].map(|_| b.ptr());
    let [d, heads, span] = [(); 3].map(|_| b.param(PTy::U32));
    let m: Mask = mask(&mut b);
    let accp = b.param(PTy::U32);
    let acc = b.setp("ne.u32", accp, 0);
    let ln = lane(&mut b, n, None);
    let (r, h, gs, j) = row_head(&mut b, ln.t, heads, sstart);
    let gl = ld_u32(&mut b, slen, r);
    let (qlo, qhi) = queries(&mut b, &m, j, gl);
    let pr = pairs(&mut b, ln.l, dh);
    let dk: Vec<(Reg, Reg)> = pr.iter().map(|_| (b.f32(0.0), b.f32(0.0))).collect();
    let dv: Vec<(Reg, Reg)> = pr.iter().map(|_| (b.f32(0.0), b.f32(0.0))).collect();
    range_n(&mut b, qlo, qhi, 2, |b, i| {
        let (lo, _) = keys(b, &m, i, gl);
        let sl = b.u32("sub.u32", j, lo);
        let qr = b.u32("add.u32", gs, i);
        let qt = b.op3("mad.lo.u32", Class::R, qr, heads, h);
        let idx = b.op3("mad.lo.u32", Class::R, qt, span, sl);
        let (pa, da) = (b.index(p, idx, 4), b.index(ds, idx, 4));
        let (pv, cv) = (math::ld(b, pa), math::ld(b, da));
        let qi = head_at(b, qr, d, 0, h, dh);
        let qa = lane_addr(b, q, qi, ln.l);
        for (&(x, y), (v1, v2)) in dk.iter().zip(ld_pairs(b, qa, &pr, dh)) {
            b.to3("fma.rn.f32", x, cv, v1, x);
            b.to3("fma.rn.f32", y, cv, v2, y);
        }
        let oa = lane_addr(b, dout, qi, ln.l);
        for (&(x, y), (v1, v2)) in dv.iter().zip(ld_pairs(b, oa, &pr, dh)) {
            b.to3("fma.rn.f32", x, pv, v1, x);
            b.to3("fma.rn.f32", y, pv, v2, y);
        }
    });
    let d3 = b.u32("mul.lo.u32", d, 3);
    let gi = head_at(&mut b, r, d3, d, h, dh);
    let dst = b.index(dqkv, gi, 4);
    add_unrot(&mut b, &dk, &pr, ln.ok, acc, ln.l, j, cos, sin, dst, dh);
    let d2 = b.u32("shl.b32", d, 1);
    let gi = head_at(&mut b, r, d3, d2, h, dh);
    let dst = lane_addr(&mut b, dqkv, gi, ln.l);
    for (kk, (&(x, y), p)) in dv.iter().zip(&pr).enumerate() {
        let gp = p.map_or(ln.ok, |p| b.and_p(p, ln.ok));
        let (g, ga) = (Some(Guard(gp, false)), Some(Guard(b.and_p(gp, acc), false)));
        for (off, v) in [(32 * kk, x), (32 * kk + 2 * dh, y)] {
            let o = b.f32(0.0);
            b.pemit(ga, format_args!("ld.global.f32 {o}, [{dst}+{off}]"));
            let o = add(&mut b, o, v);
            b.pemit(g, format_args!("st.global.f32 [{dst}+{off}], {o}"));
        }
    }
    b.finish()
}

