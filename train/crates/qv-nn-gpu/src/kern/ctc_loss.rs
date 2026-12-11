//! The second half of the device CTC (see `ctc`): `ctc_gamma` (occupancies into dlp) and
//! `ctc_cost` (the train.rs assembly per item).

use super::ctc::{GAMMA_BLOCK, job, ld64, unit};
use super::f64m::exp64;
use super::grid::{gid, ld_u32};
use super::math::F64;
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel};

/// (jobs, targets, ws, logz, weights f64, dlp, c); grid (⌈max n/128⌉, jobs).
pub(super) fn gamma() -> Kernel {
    let mut b = Kb::new("ctc_gamma", GAMMA_BLOCK);
    let [jobs, targ, ws, logz, wts, dlp] = [(); 6].map(|_| b.ptr());
    let c = b.param(PTy::U32);
    let j = b.sreg("%ctaid.y");
    let jb = job(&mut b, jobs, j, targ, ws);
    let k = gid(&mut b);
    let end = b.label();
    let inn = b.setp("lt.u32", k, jb.n);
    let go = b.and_p(inn, jb.ok);
    let z = ld64(&mut b, logz, j, Some(go));
    let za = b.op1("abs.f64", Class::Fd, z);
    let fz = b.setp("lt.f64", za, F64(f64::INFINITY));
    let go = b.and_p(go, fz);
    b.bra(Some(Guard(go, true)), end);
    let w = ld64(&mut b, wts, j, None);
    let sc = b.op1("neg.f64", Class::Fd, w);
    let base = b.u32("mul.lo.u32", k, jb.sn);
    let r = b.u32("add.u32", jb.row0, jb.f0);
    let r = b.u32("add.u32", r, k);
    let row = b.u32("mul.lo.u32", r, c);
    let s = b.op1("mov.u32", Class::R, 0);
    let (top, fin) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("ge.u32", s, jb.sn);
    b.bra(Some(Guard(out, false)), fin);
    let i = b.u32("add.u32", base, s);
    let (a, bb) = (ld64(&mut b, jb.alpha, i, None), ld64(&mut b, jb.beta, i, None));
    let v = b.op2("add.rn.f64", Class::Fd, a, bb);
    let v = b.op2("sub.rn.f64", Class::Fd, v, z);
    let big = b.setp("gt.f64", v, F64(-30.0));
    let e = exp64(&mut b, v);
    let g = b.op2("mul.rn.f64", Class::Fd, sc, e);
    let g = b.op1("cvt.rn.f32.f64", Class::F, g);
    let (u, _) = unit(&mut b, &jb, s);
    let ri = b.u32("add.u32", row, u);
    let pa = b.index(dlp, ri, 4);
    let o = b.reg(Class::F);
    b.pemit(Some(Guard(big, false)), format_args!("ld.global.f32 {o}, [{pa}]"));
    b.pemit(Some(Guard(big, false)), format_args!("add.rn.f32 {o}, {o}, {g}"));
    b.pemit(Some(Guard(big, false)), format_args!("st.global.f32 [{pa}], {o}"));
    b.to2("add.u32", s, s, 1);
    b.bra(None, top);
    b.place(fin);
    b.place(end);
    b.finish()
}

/// (items, costs, logz, lp, dlp, deltas f32×2, out f64×3, c, pause_w bits); one CTA per item.
pub(super) fn cost() -> Kernel {
    let mut b = Kb::new("ctc_cost", 128);
    let [items, costs, logz, lp, dlp, deltas, out] = [(); 7].map(|_| b.ptr());
    let c = b.param(PTy::U32);
    let pw = b.param(PTy::U64);
    let pw = b.op1("mov.b64", Class::Fd, pw);
    let smem = b.smem(8);
    let it = b.sreg("%ctaid.x");
    let base = b.u32("shl.b32", it, 3);
    let f = |b: &mut Kb, k: u32| {
        let i = b.u32("add.u32", base, k);
        ld_u32(b, items, i)
    };
    let (j0, j1, row0, rows, c0, c1) = (f(&mut b, 0), f(&mut b, 1), f(&mut b, 2), f(&mut b, 3), f(&mut b, 4), f(&mut b, 5));
    let tid = b.sreg("%tid.x");
    let first = b.setp("eq.u32", tid, 0);
    let item = b.op1("mov.f64", Class::Fd, F64(0.0));
    let j = b.op1("mov.u32", Class::R, 0);
    b.emit(format_args!("mov.u32 {j}, {j0}"));
    let (top, fin) = (b.label(), b.label());
    b.place(top);
    let out_ = b.setp("ge.u32", j, j1);
    b.bra(Some(Guard(out_, false)), fin);
    let z = ld64(&mut b, logz, j, None);
    let nz = b.op1("neg.f64", Class::Fd, z);
    b.to2("add.rn.f64", item, item, nz);
    b.to2("add.u32", j, j, 1);
    b.bra(None, top);
    b.place(fin);
    b.pemit(Some(Guard(first, false)), format_args!("st.shared.f64 [{smem}], {item}"));
    b.bar();
    let item = b.op1("ld.shared.f64", Class::Fd, format_args!("[{smem}]"));
    let ia = b.op1("abs.f64", Class::Fd, item);
    let ok = b.setp("lt.f64", ia, F64(f64::INFINITY));
    let pr = b.u32("mul.lo.u32", row0, c);
    let nr = b.u32("mul.lo.u32", rows, c);
    let o3 = b.u32("mul.lo.u32", it, 3);
    let po = b.index(out, o3, 8);
    let (zero, done) = (b.label(), b.label());
    b.bra_uni(Some(Guard(ok, true)), zero);
    b.bra(Some(Guard(first, true)), done);
    let (d0, d1) = (b.op1("mov.f32", Class::F, "0f00000000"), b.reg(Class::F));
    let i2 = b.u32("shl.b32", it, 1);
    let pd = b.index(deltas, i2, 4);
    b.emit(format_args!("ld.global.f32 {d0}, [{pd}]"));
    b.emit(format_args!("ld.global.f32 {d1}, [{pd}+4]"));
    let (h0, h1) = (b.op1("mov.u32", Class::R, 0), b.op1("mov.u32", Class::R, 0));
    let e = b.op1("mov.u32", Class::R, 0);
    b.emit(format_args!("mov.u32 {e}, {c0}"));
    let (top, fin) = (b.label(), b.label());
    b.place(top);
    let out_ = b.setp("ge.u32", e, c1);
    b.bra(Some(Guard(out_, false)), fin);
    let code = ld_u32(&mut b, costs, e);
    let fr = b.u32("and.b32", code, 0x7FFF_FFFF);
    let hb = b.u32("shr.u32", code, 31);
    let blank = b.setp("ne.u32", hb, 0);
    let w = b.op3("selp.f64", Class::Fd, pw, F64(1.0), blank);
    let delta = b.op3("selp.f32", Class::F, d1, d0, blank);
    let r = b.op3("mad.lo.u32", Class::R, fr, c, pr);
    let pl = b.index(lp, r, 4);
    let bl = b.op1("ld.global.f32", Class::F, format_args!("[{pl}]"));
    let bd = b.op1("cvt.f64.f32", Class::Fd, bl);
    let t = b.op2("mul.rn.f64", Class::Fd, w, bd);
    b.to2("sub.rn.f64", item, item, t);
    let pg = b.index(dlp, r, 4);
    let g = b.op1("ld.global.f32", Class::F, format_args!("[{pg}]"));
    let g = b.op2("sub.rn.f32", Class::F, g, delta);
    b.emit(format_args!("st.global.f32 [{pg}], {g}"));
    let low = b.setp("lt.f64", bd, F64(-std::f64::consts::LN_2));
    let hl = b.and_p(low, blank);
    b.pemit(Some(Guard(hl, false)), format_args!("add.u32 {h0}, {h0}, 1"));
    b.pemit(Some(Guard(blank, false)), format_args!("add.u32 {h1}, {h1}, 1"));
    b.to2("add.u32", e, e, 1);
    b.bra(None, top);
    b.place(fin);
    let (f0, f1) = (b.op1("cvt.rn.f64.u32", Class::Fd, h0), b.op1("cvt.rn.f64.u32", Class::Fd, h1));
    b.emit(format_args!("st.global.f64 [{po}], {item}"));
    b.emit(format_args!("st.global.f64 [{po}+8], {f0}"));
    b.emit(format_args!("st.global.f64 [{po}+16], {f1}"));
    b.bra(None, done);
    b.place(zero);
    let nan = F64(f64::NAN);
    b.pemit(Some(Guard(first, false)), format_args!("st.global.f64 [{po}], {nan}"));
    let i = b.op1("mov.u32", Class::R, 0);
    b.emit(format_args!("mov.u32 {i}, {tid}"));
    let (top, fin) = (b.label(), b.label());
    b.place(top);
    let out_ = b.setp("ge.u32", i, nr);
    b.bra(Some(Guard(out_, false)), fin);
    let a = b.u32("add.u32", pr, i);
    let pa = b.index(dlp, a, 4);
    b.emit(format_args!("st.global.f32 [{pa}], 0f00000000"));
    b.to2("add.u32", i, i, 128);
    b.bra(None, top);
    b.place(fin);
    b.place(done);
    b.finish()
}

