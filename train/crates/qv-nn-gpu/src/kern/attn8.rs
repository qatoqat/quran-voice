//! Attention with eight lanes per (row, head), in the same order as `attn` (qv-nn's): lane l owns
//! the key slots u ≡ l (mod 8), which are exactly qv-nn's 8-lane sum lanes, so each score stays one
//! ascending-c chain, the softmax sum and P·dS run per lane and then the lanes' tree (shuffles),
//! and the products over keys (ctx, dq) read the slots back from shared memory as one ascending
//! chain per output column. A lane owns the columns t, t + dh/2 with t ≡ l (mod 8), so RoPE's
//! inverse rotation stays within the lane. Slots are held in registers: spans up to `SPAN_MAX`.
//! - `attn8_fwd_{dh}`, `attn8_dq_{dh}`: the parameters of `attn_fwd_{dh}` and `attn_dq_{dh}`;
//! - `attn8_dkv_{dh}`: one (key row, head) per eight lanes, queries ascending, any span.

use super::attn::{head_at, keys, ld_each, ld_vec, mask, row_head};
use super::grid::{NEG_INF, gid, ld_u32, range_n, shfl_xor, tree8};
use super::math::{self, Imm, add, div, fma, mul, sub};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel, Reg};

/// Key slots per lane.
pub const MS: u32 = 12;
pub const SPAN_MAX: usize = 8 * MS as usize;
pub const BLOCK: u32 = 256;
pub(super) const ITEMS: u32 = BLOCK / 8;

pub(super) struct Lane {
    pub t: Reg,
    pub ok: Reg,
    pub l: Reg,
    /// This item's row of the shared slot table.
    pub srow: Reg,
}

pub(super) fn lane(b: &mut Kb, n: Reg, smem: Option<Reg>) -> Lane {
    let g = gid(b);
    let t = b.u32("shr.u32", g, 3);
    let l = b.u32("and.b32", g, 7);
    let ok = b.setp("lt.u32", t, n);
    let last = b.u32("sub.u32", n, 1);
    let t = b.u32("min.u32", t, last);
    let tid = b.sreg("%tid.x");
    let it = b.u32("shr.u32", tid, 3);
    let srow = match smem {
        Some(s) => b.op3("mad.lo.u32", Class::R, it, SPAN_MAX as u32 * 4, s),
        None => it,
    };
    Lane { t, ok, l, srow }
}

/// Column pairs (t, t + half) of lane l: t = l + 8k; `None` when every lane has all of them.
pub(super) fn pairs(b: &mut Kb, l: Reg, dh: usize) -> Vec<Option<Reg>> {
    let half = dh / 2;
    (0..half.div_ceil(8))
        .map(|k| {
            (!half.is_multiple_of(8)).then(|| {
                let c = b.u32("add.u32", l, 8 * k as u32);
                b.setp("lt.u32", c, half as u32)
            })
        })
        .collect()
}

/// The pair values at `addr + 4l` (row of dh floats): (x[t], x[t + half]) per pair.
pub(super) fn ld_pairs(b: &mut Kb, a: Reg, pr: &[Option<Reg>], dh: usize) -> Vec<(Reg, Reg)> {
    let half = dh / 2;
    pr.iter()
        .enumerate()
        .map(|(k, p)| {
            let (x, y) = (b.f32(0.0), b.f32(0.0));
            let g = p.map(|p| Guard(p, false));
            b.pemit(g, format_args!("ld.global.f32 {x}, [{a}+{}]", 32 * k));
            b.pemit(g, format_args!("ld.global.f32 {y}, [{a}+{}]", 32 * k + 4 * half));
            (x, y)
        })
        .collect()
}

pub(super) fn lane_addr(b: &mut Kb, base: Reg, idx: Reg, l: Reg) -> Reg {
    let a = b.index(base, idx, 4);
    let o = b.wide(l, 4);
    b.add_u64(a, o)
}

/// dst[t] += y1, dst[t + half] += y2 for the lane's pairs, (y1, y2) the rotation of the pair by −θ
/// at `pos` (`attn::add_unrotated`'s arithmetic). `dst` points at the head's column 0.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_unrot(b: &mut Kb, x: &[(Reg, Reg)], pr: &[Option<Reg>], ok: Reg, acc: Reg, l: Reg, pos: Reg, cos: Reg, sin: Reg, dst: Reg, dh: usize) {
    let half = dh / 2;
    let ti = b.u32("mul.lo.u32", pos, half as u32);
    let (pc, ps, pd) = (lane_addr(b, cos, ti, l), lane_addr(b, sin, ti, l), { let o = b.wide(l, 4); b.add_u64(dst, o) });
    for (k, (&(a1, a2), p)) in x.iter().zip(pr).enumerate() {
        let g = Guard(p.map_or(ok, |p| b.and_p(p, ok)), false);
        let (cs, sn) = (b.f32(0.0), b.f32(0.0));
        b.pemit(Some(g), format_args!("ld.global.f32 {cs}, [{pc}+{}]", 32 * k));
        b.pemit(Some(g), format_args!("ld.global.f32 {sn}, [{ps}+{}]", 32 * k));
        let ns = b.op1("neg.f32", Class::F, sn);
        let (a, c) = (mul(b, a1, cs), mul(b, a2, ns));
        let y1 = sub(b, a, c);
        let (a, c) = (mul(b, a1, ns), mul(b, a2, cs));
        let y2 = add(b, a, c);
        let ga = Guard(b.and_p(g.0, acc), false);
        for (off, y) in [(32 * k, y1), (32 * k + 4 * half, y2)] {
            let o = b.f32(0.0);
            b.pemit(Some(ga), format_args!("ld.global.f32 {o}, [{pd}+{off}]"));
            let o = add(b, o, y);
            b.pemit(Some(g), format_args!("st.global.f32 [{pd}+{off}], {o}"));
        }
    }
}

/// Lane-slot `m`: (u, valid, key row clamped into range).
pub(super) fn slot(b: &mut Kb, ln: &Lane, m: u32, lo: Reg, cnt: Reg, gs: Reg) -> (Reg, Reg, Reg) {
    let u = b.u32("add.u32", ln.l, 8 * m);
    let valid = b.setp("lt.u32", u, cnt);
    let j = b.u32("add.u32", lo, u);
    let j = b.op3("selp.b32", Class::R, j, lo, valid);
    (u, valid, b.u32("add.u32", gs, j))
}

/// Σ over a row's slots `u` in 0..cnt, ascending, of `slots[u] · row(lo + u)` for the lane's pairs.
#[allow(clippy::too_many_arguments)]
pub(super) fn slot_products(b: &mut Kb, ln: &Lane, cnt: Reg, lo: Reg, gs: Reg, base: Reg, ld: Reg, off: Reg, h: Reg, pr: &[Option<Reg>], dh: usize) -> Vec<(Reg, Reg)> {
    let acc: Vec<(Reg, Reg)> = pr.iter().map(|_| (b.f32(0.0), b.f32(0.0))).collect();
    range_n(b, 0, cnt, 2, |b, u| {
        let u4 = b.u32("shl.b32", u, 2);
        let sa = b.u32("add.u32", ln.srow, u4);
        let w = b.op1("ld.shared.f32", Class::F, format_args!("[{sa}]"));
        let j = b.u32("add.u32", lo, u);
        let jr = b.u32("add.u32", gs, j);
        let idx = head_at(b, jr, ld, off, h, dh);
        let a = lane_addr(b, base, idx, ln.l);
        for (&(x, y), (v1, v2)) in acc.iter().zip(ld_pairs(b, a, pr, dh)) {
            b.to3("fma.rn.f32", x, w, v1, x);
            b.to3("fma.rn.f32", y, w, v2, y);
        }
    });
    acc
}

/// (n = rows·heads, qkv, q, k, sstart, slen, p, out, d, heads, span, kind, a, b, √dh).
fn fwd(dh: usize) -> Kernel {
    let mut b = Kb::new(&format!("attn8_fwd_{dh}"), BLOCK);
    let n = b.param(PTy::U32);
    let [qkv, q, k, sstart, slen, p, out] = [(); 7].map(|_| b.ptr());
    let [d, heads, span] = [(); 3].map(|_| b.param(PTy::U32));
    let m = mask(&mut b);
    let sq = b.param(PTy::F32);
    let smem = b.smem(ITEMS * SPAN_MAX as u32 * 4);
    let ln = lane(&mut b, n, Some(smem));
    let (r, h, gs, i) = row_head(&mut b, ln.t, heads, sstart);
    let gl = ld_u32(&mut b, slen, r);
    let (lo, hi) = keys(&mut b, &m, i, gl);
    let cnt = b.u32("sub.u32", hi, lo);
    let qi = head_at(&mut b, r, d, 0, h, dh);
    let qv = ld_vec(&mut b, q, qi, dh);
    let mut sl = vec![];
    for mi in 0..MS {
        let (u, valid, kr) = slot(&mut b, &ln, mi, lo, cnt, gs);
        let ki = head_at(&mut b, kr, d, 0, h, dh);
        let mut s = b.f32(0.0);
        ld_each(&mut b, k, ki, dh, |b, c, v| s = fma(b, qv[c], v, s));
        let v = div(&mut b, s, sq);
        let v = math::sel(&mut b, v, NEG_INF, valid);
        sl.push((u, valid, v));
    }
    let mx = b.op1("mov.f32", Class::F, NEG_INF);
    for &(_, _, v) in &sl {
        b.to2("max.f32", mx, mx, v);
    }
    for w in [4, 2, 1] {
        let o = shfl_xor(&mut b, mx, w);
        b.to2("max.f32", mx, mx, o);
    }
    let acc = b.f32(0.0);
    let es: Vec<Reg> = sl
        .iter()
        .map(|&(_, valid, v)| {
            let v = sub(&mut b, v, mx);
            let e = math::exp32(&mut b, v);
            let s = add(&mut b, acc, e);
            b.to3("selp.f32", acc, s, acc, valid);
            e
        })
        .collect();
    let sum = tree8(&mut b, acc);
    let inv = div(&mut b, Imm(1.0), sum);
    let pb = b.u32("mul.lo.u32", ln.t, span);
    let pa = b.index(p, pb, 4);
    for (&(u, valid, _), &e) in sl.iter().zip(&es) {
        let pv = mul(&mut b, e, inv);
        let w = b.and_p(valid, ln.ok);
        let a = { let o = b.wide(u, 4); b.add_u64(pa, o) };
        b.pemit(Some(Guard(w, false)), format_args!("st.global.f32 [{a}], {pv}"));
        let ge = b.setp("ge.u32", u, cnt);
        let lt = b.setp("lt.u32", u, span);
        let z = b.and_p(ge, lt);
        let z = b.and_p(z, ln.ok);
        b.pemit(Some(Guard(z, false)), format_args!("st.global.f32 [{a}], {}", Imm(0.0)));
        let u4 = b.u32("shl.b32", u, 2);
        let sa = b.u32("add.u32", ln.srow, u4);
        b.pemit(Some(Guard(valid, false)), format_args!("st.shared.f32 [{sa}], {pv}"));
    }
    b.bar();
    let pr = pairs(&mut b, ln.l, dh);
    let d3 = b.u32("mul.lo.u32", d, 3);
    let d2 = b.u32("shl.b32", d, 1);
    let o = slot_products(&mut b, &ln, cnt, lo, gs, qkv, d3, d2, h, &pr, dh);
    let oa = lane_addr(&mut b, out, qi, ln.l);
    for (kk, (&(x, y), p)) in o.iter().zip(&pr).enumerate() {
        let g = Guard(p.map_or(ln.ok, |p| b.and_p(p, ln.ok)), false);
        b.pemit(Some(g), format_args!("st.global.f32 [{oa}+{}], {x}", 32 * kk));
        b.pemit(Some(g), format_args!("st.global.f32 [{oa}+{}], {y}", 32 * kk + 2 * dh));
    }
    b.finish()
}

pub fn all(dhs: &[usize]) -> Vec<Kernel> {
    dhs.iter().flat_map(|&dh| [fwd(dh), super::attn8_bwd::dq(dh), super::attn8_bwd::dkv(dh)]).collect()
}
