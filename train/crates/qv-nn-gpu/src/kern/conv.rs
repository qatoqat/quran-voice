//! The frontend's 3×3 stride-2 convs as im2col + GEMM (columns (ci, kt, kf), as qv-nn's
//! `ops::conv2d`) with a col2im gather for dx, and the causal depthwise conv (`ops::dwconv`).
//! Segment edges come from host u32 tables: `src[t]`, the input row of output row t's first tap,
//! and per-row segment starts and ends.

use super::grid::{at, each, ld_u32, range_n};
use super::math::{add, fma, ld, st};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel, Reg};

/// (n = positions·k, x, cols, src, t0, fo, fi, ci): cols[p·k + c·9 + kt·3 + kf] = x[src[t] + kt,
/// 2f + kf, c] with t = t0 + p / fo, f = p % fo, k = 9·ci.
fn im2col() -> Kernel {
    let mut b = Kb::new("conv_im2col", 256);
    let n = b.param(PTy::U32);
    let (x, cols, src) = (b.ptr(), b.ptr(), b.ptr());
    let [t0, fo, fi, ci] = [(); 4].map(|_| b.param(PTy::U32));
    each(&mut b, n, |b, i| {
        let k = b.u32("mul.lo.u32", ci, 9);
        let p = b.u32("div.u32", i, k);
        let col = b.u32("rem.u32", i, k);
        let c = b.u32("div.u32", col, 9);
        let rem = b.u32("rem.u32", col, 9);
        let kt = b.u32("div.u32", rem, 3);
        let kf = b.u32("rem.u32", rem, 3);
        let tl = b.u32("div.u32", p, fo);
        let f = b.u32("rem.u32", p, fo);
        let t = b.u32("add.u32", t0, tl);
        let s = ld_u32(b, src, t);
        let s = b.u32("add.u32", s, kt);
        let q = b.op3("mad.lo.u32", Class::R, f, 2, kf);
        let qc = b.op3("mad.lo.u32", Class::R, q, ci, c);
        let w = b.u32("mul.lo.u32", fi, ci);
        let a = at(b, x, s, w, qc);
        let v = ld(b, a);
        let o = b.index(cols, i, 4);
        st(b, o, v);
    });
    b.finish()
}

/// col2im of one block of output rows [t0, t1): (n = rows·fi·ci, dx, dcols, src, cand, s0, t0, t1,
/// fo, fi, ci). Input row s = s0 + i / (fi·ci) adds its at most 2×2 taps in output-position order
/// (t, then f ascending); cand[2s], cand[2s+1] are its output rows (u32::MAX: none).
fn col2im() -> Kernel {
    let mut b = Kb::new("conv_col2im", 256);
    let n = b.param(PTy::U32);
    let [dx, dcols, src, cand] = [(); 4].map(|_| b.ptr());
    let [s0, t0, t1, fo, fi, ci] = [(); 6].map(|_| b.param(PTy::U32));
    each(&mut b, n, |b, i| {
        let w = b.u32("mul.lo.u32", fi, ci);
        let sl = b.u32("div.u32", i, w);
        let s = b.u32("add.u32", s0, sl);
        let rem = b.u32("rem.u32", i, w);
        let q = b.u32("div.u32", rem, ci);
        let c = b.u32("rem.u32", rem, ci);
        let k = b.u32("mul.lo.u32", ci, 9);
        let pd = at(b, dx, s, w, rem);
        let acc = ld(b, pd);
        // Frequency taps: (f, kf) = (q/2 − 1, 2) when q is even and ≥ 2, then (⌊q/2⌋, q mod 2).
        let qh = b.u32("shr.b32", q, 1);
        let odd = b.u32("and.b32", q, 1);
        let even = b.setp("eq.u32", odd, 0);
        let ge2 = b.setp("ge.u32", q, 2);
        let fa = b.u32("sub.u32", qh, 1);
        let fa_in = b.setp("lt.u32", fa, fo);
        let fa_ok = b.and_p(even, ge2);
        let fa_ok = b.and_p(fa_ok, fa_in);
        let fb_ok = b.setp("lt.u32", qh, fo);
        let ftaps: [(Reg, bool, Reg); 2] = [(fa, true, fa_ok), (qh, false, fb_ok)];
        for ct in 0..2u32 {
            let s2 = b.u32("shl.b32", s, 1);
            let s2 = b.u32("add.u32", s2, ct);
            let t = ld_u32(b, cand, s2);
            let lo = b.setp("ge.u32", t, t0);
            let hi = b.setp("lt.u32", t, t1);
            let t_ok = b.and_p(lo, hi);
            let ts = b.op3("selp.b32", Class::R, t, t0, t_ok);
            let base = ld_u32(b, src, ts);
            let kt = b.u32("sub.u32", s, base);
            let tl = b.u32("sub.u32", ts, t0);
            for &(f, first, f_ok) in &ftaps {
                let ok = b.and_p(t_ok, f_ok);
                // kf = 2 for the first tap; for the second it is q mod 2.
                let kf = if first { b.op1("mov.u32", Class::R, 2) } else { odd };
                let p = b.op3("mad.lo.u32", Class::R, tl, fo, f);
                let col = b.op3("mad.lo.u32", Class::R, c, 9, kf);
                let col = b.op3("mad.lo.u32", Class::R, kt, 3, col);
                let a = at(b, dcols, p, k, col);
                let v = b.reg(Class::F);
                b.pemit(Some(Guard(ok, false)), format_args!("ld.global.f32 {v}, [{a}]"));
                b.pemit(Some(Guard(ok, false)), format_args!("add.rn.f32 {acc}, {acc}, {v}"));
            }
        }
        st(b, pd, acc);
    });
    b.finish()
}

/// Causal depthwise conv over rows×c: (n = rows·c, x, w [c, k], bias, y, sstart, c, k).
fn dw_fwd() -> Kernel {
    let mut b = Kb::new("dw_fwd", 256);
    let n = b.param(PTy::U32);
    let [x, w, bias, y, sstart] = [(); 5].map(|_| b.ptr());
    let (c, k) = (b.param(PTy::U32), b.param(PTy::U32));
    each(&mut b, n, |b, i| {
        let t = b.u32("div.u32", i, c);
        let ch = b.u32("rem.u32", i, c);
        let gs = ld_u32(b, sstart, t);
        let acc = b.f32(0.0);
        let km1 = b.u32("sub.u32", k, 1);
        range_n(b, 0, k, 4, |b, j| {
            let tj = b.u32("add.u32", t, j);
            let ok1 = b.setp("ge.u32", tj, km1);
            let s = b.u32("sub.u32", tj, km1);
            let ok2 = b.setp("ge.u32", s, gs);
            let ok = b.and_p(ok1, ok2);
            let s = b.op3("selp.b32", Class::R, s, t, ok);
            let (pw, px) = (at(b, w, ch, k, j), at(b, x, s, c, ch));
            let (wv, xv) = (ld(b, pw), ld(b, px));
            let nv = fma(b, wv, xv, acc);
            b.emit(format_args!("selp.f32 {acc}, {nv}, {acc}, {ok}"));
        });
        let pb = b.index(bias, ch, 4);
        let bv = ld(b, pb);
        let o = add(b, acc, bv);
        let py = b.index(y, i, 4);
        st(b, py, o);
    });
    b.finish()
}

/// (n = rows·c, w, dy, dx, send, c, k, acc): dx[s] (+)= Σ_j w[j]·dy[s + k − 1 − j] within the
/// segment, the chain starting from dx (or zero).
fn dw_dx() -> Kernel {
    let mut b = Kb::new("dw_dx", 256);
    let n = b.param(PTy::U32);
    let [w, dy, dx, send] = [(); 4].map(|_| b.ptr());
    let (c, k) = (b.param(PTy::U32), b.param(PTy::U32));
    let accp = b.param(PTy::U32);
    let beta = b.setp("ne.u32", accp, 0);
    each(&mut b, n, |b, i| {
        let s = b.u32("div.u32", i, c);
        let ch = b.u32("rem.u32", i, c);
        let ge = ld_u32(b, send, s);
        let pd = b.index(dx, i, 4);
        let acc = b.f32(0.0);
        b.pemit(Some(crate::ptx::build::Guard(beta, false)), format_args!("ld.global.f32 {acc}, [{pd}]"));
        let km1 = b.u32("sub.u32", k, 1);
        range_n(b, 0, k, 4, |b, j| {
            let t = b.u32("add.u32", s, km1);
            let t = b.u32("sub.u32", t, j);
            let ok = b.setp("lt.u32", t, ge);
            let t = b.op3("selp.b32", Class::R, t, s, ok);
            let (pw, pg) = (at(b, w, ch, k, j), at(b, dy, t, c, ch));
            let (wv, gv) = (ld(b, pw), ld(b, pg));
            let nv = fma(b, wv, gv, acc);
            b.emit(format_args!("selp.f32 {acc}, {nv}, {acc}, {ok}"));
        });
        st(b, pd, acc);
    });
    b.finish()
}

/// dW partials over 256-row chunks, in dw's [c, k] layout: (rows, x, dy, part, sstart, c, k);
/// grid (⌈c·k/256⌉, chunks); part[chunk·c·k + ch·k + j] = Σ_t dy[t, ch]·x[t + j − k + 1, ch].
fn dw_part() -> Kernel {
    let mut b = Kb::new("dw_part", 256);
    let rows = b.param(PTy::U32);
    let [x, dy, part, sstart] = [(); 4].map(|_| b.ptr());
    let (c, k) = (b.param(PTy::U32), b.param(PTy::U32));
    let ck = b.u32("mul.lo.u32", c, k);
    let (idx, end) = super::grid::item(&mut b, ck);
    let ch = b.u32("div.u32", idx, k);
    let j = b.u32("rem.u32", idx, k);
    let z = b.sreg("%ctaid.y");
    let r0 = b.u32("mul.lo.u32", z, 256);
    let r1 = b.u32("add.u32", r0, 256);
    let r1 = b.u32("min.u32", r1, rows);
    let acc = b.f32(0.0);
    let km1 = b.u32("sub.u32", k, 1);
    range_n(&mut b, r0, r1, 4, |b, t| {
        let gs = ld_u32(b, sstart, t);
        let tj = b.u32("add.u32", t, j);
        let ok1 = b.setp("ge.u32", tj, km1);
        let s = b.u32("sub.u32", tj, km1);
        let ok2 = b.setp("ge.u32", s, gs);
        let ok = b.and_p(ok1, ok2);
        let s = b.op3("selp.b32", Class::R, s, t, ok);
        let (pg, px) = (at(b, dy, t, c, ch), at(b, x, s, c, ch));
        let (gv, xv) = (ld(b, pg), ld(b, px));
        let nv = fma(b, gv, xv, acc);
        b.emit(format_args!("selp.f32 {acc}, {nv}, {acc}, {ok}"));
    });
    let o = at(&mut b, part, z, ck, idx);
    st(&mut b, o, acc);
    b.place(end);
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    vec![im2col(), col2im(), dw_fwd(), dw_dx(), dw_part()]
}
