//! The temporal U-Net's resampling as row gathers through host-built u32 tables (the row maps
//! follow qv-nn's `ops::unet` exactly, including Burn's repeated last row at an odd end), so each
//! output sums its terms in qv-nn's order.

use super::grid::{at, each, ld_u32};
use super::math::{Imm, add, fma, ld, mul, sel, st};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Kb, Kernel};

/// pool2: (n = rows·w, dst, src, map, w); dst[r] = (src[map[2r]] + src[map[2r+1]])·½.
fn pair_mean() -> Kernel {
    let mut b = Kb::new("unet_pool", 256);
    let n = b.param(PTy::U32);
    let (dst, src, map) = (b.ptr(), b.ptr(), b.ptr());
    let w = b.param(PTy::U32);
    each(&mut b, n, |b, i| {
        let r = b.u32("div.u32", i, w);
        let j = b.u32("rem.u32", i, w);
        let r2 = b.u32("shl.b32", r, 1);
        let sa = ld_u32(b, map, r2);
        let r3 = b.u32("add.u32", r2, 1);
        let sb = ld_u32(b, map, r3);
        let (pa, pb) = (at(b, src, sa, w, j), at(b, src, sb, w, j));
        let (va, vb) = (ld(b, pa), ld(b, pb));
        let s = add(b, va, vb);
        let y = mul(b, s, Imm(0.5));
        let pd = b.index(dst, i, 4);
        st(b, pd, y);
    });
    b.finish()
}

/// Rows gathered through a u32 table: (n = rows·w, dst, src, map, w); dst row r takes src row
/// map[r], or zeros where map[r] = u32::MAX (the shifted U-Net's first frame).
fn gather() -> Kernel {
    let mut b = Kb::new("unet_gather", 256);
    let n = b.param(PTy::U32);
    let (dst, src, map) = (b.ptr(), b.ptr(), b.ptr());
    let w = b.param(PTy::U32);
    each(&mut b, n, |b, i| {
        let r = b.u32("div.u32", i, w);
        let j = b.u32("rem.u32", i, w);
        let s = ld_u32(b, map, r);
        let none = b.setp("eq.u32", s, u32::MAX);
        let s0 = b.op3("selp.b32", Class::R, 0, s, none);
        let ps = at(b, src, s0, w, j);
        let v = ld(b, ps);
        let v = sel(b, Imm(0.0), v, none);
        let pd = b.index(dst, i, 4);
        st(b, pd, v);
    });
    b.finish()
}

/// dx[r] = fma(dy[map[2r]], k, dx[r]) then with map[2r + 1] (u32::MAX: no term): (n = rows·w, dx,
/// dy, map, w, k). pool2's backward (k = ½, one or two terms) and up2's (k = 1 would round; see
/// `unet_gather_add`).
fn gather_fma(add_only: bool) -> Kernel {
    let mut b = Kb::new(if add_only { "unet_gather_add" } else { "unet_gather_fma" }, 256);
    let n = b.param(PTy::U32);
    let (dx, dy, map) = (b.ptr(), b.ptr(), b.ptr());
    let w = b.param(PTy::U32);
    let k = b.param(PTy::F32);
    each(&mut b, n, |b, i| {
        let r = b.u32("div.u32", i, w);
        let j = b.u32("rem.u32", i, w);
        let pd = b.index(dx, i, 4);
        let acc = ld(b, pd);
        for t in 0..2u32 {
            let r2 = b.u32("shl.b32", r, 1);
            let r2 = b.u32("add.u32", r2, t);
            let s = ld_u32(b, map, r2);
            let has = b.setp("ne.u32", s, u32::MAX);
            let s0 = b.op3("selp.b32", Class::R, s, 0, has);
            let ps = at(b, dy, s0, w, j);
            let v = ld(b, ps);
            let nv = if add_only { add(b, acc, v) } else { fma(b, v, k, acc) };
            b.emit(format_args!("selp.f32 {acc}, {nv}, {acc}, {has}"));
        }
        st(b, pd, acc);
    });
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    vec![pair_mean(), gather(), gather_fma(false), gather_fma(true)]
}
