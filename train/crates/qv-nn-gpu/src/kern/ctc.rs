//! The train.rs CTC loss on the device, in qv-nn's `loss::ctc` and `model::loss` order, f64:
//! - `ctc_ab`: one CTA per alignment job: α over frames (states in parallel, a barrier per frame)
//!   into the workspace, log Z, then β the same way (skipped when log Z is not finite);
//! - `ctc_gamma`: one thread per (job, frame): dlp[row][unit(s)] += f32(−w·e^(α+β−log Z)) over
//!   states s ascending where the exponent passes −30, as `occupancies`;
//! - `ctc_cost`: one CTA per item: an item with an unaligned clip has its rows of dlp zeroed;
//!   otherwise its NLL (clips in order) less w·lp_blank over the pause and blank frames in the
//!   host's order, those frames' dlp blanks less f32(w·scale), and the heard counts.
//!
//! Jobs: [row0, t, from, free, l, target offset, workspace offset, 0] (u32); items: [job0, job1,
//! row0, rows, cost0, cost1, 0, 0]; a cost is a frame, bit 31 set for a blank range (weight
//! pause_w) rather than a pause (weight 1).

use super::f64m::{NEG_INF, lse};
use super::grid::ld_u32;
use super::math::F64;
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel, Reg};

pub const BLOCK: u32 = 256;
pub const GAMMA_BLOCK: u32 = 128;

pub(super) struct Job {
    pub row0: Reg,
    pub f0: Reg,
    pub n: Reg,
    pub sn: Reg,
    pub free: Reg,
    pub targ: Reg,
    pub alpha: Reg,
    pub beta: Reg,
    pub ok: Reg,
}

pub(super) fn job(b: &mut Kb, jobs: Reg, j: Reg, targ: Reg, ws: Reg) -> Job {
    let base = b.u32("shl.b32", j, 3);
    let f = |b: &mut Kb, k: u32| {
        let i = b.u32("add.u32", base, k);
        ld_u32(b, jobs, i)
    };
    let (row0, t, f0, fr, l, to, wo) = (f(b, 0), f(b, 1), f(b, 2), f(b, 3), f(b, 4), f(b, 5), f(b, 6));
    let ok1 = b.setp("gt.u32", t, f0);
    let ok2 = b.setp("ne.u32", l, 0);
    let ok = b.and_p(ok1, ok2);
    let n = b.u32("sub.u32", t, f0);
    let sn = b.op3("mad.lo.u32", Class::R, l, 2, 1);
    let isfree = b.setp("ne.u32", fr, 0);
    let free = b.op3("selp.f64", Class::Fd, F64(0.0), NEG_INF, isfree);
    let targ = b.index(targ, to, 4);
    let alpha = b.index(ws, wo, 8);
    let ns = b.u32("mul.lo.u32", n, sn);
    let beta = b.index(alpha, ns, 8);
    Job { row0, f0, n, sn, free, targ, alpha, beta, ok }
}

/// (unit(s), skip(s)) for state s.
pub(super) fn unit(b: &mut Kb, jb: &Job, s: Reg) -> (Reg, Reg) {
    let odd = b.u32("and.b32", s, 1);
    let is_odd = b.setp("ne.u32", odd, 0);
    let h = b.u32("shr.u32", s, 1);
    let hm = b.u32("max.u32", h, 1);
    let hm = b.u32("sub.u32", hm, 1);
    let u = b.op1("mov.u32", Class::R, 0);
    let pu = b.index(jb.targ, h, 4);
    b.pemit(Some(Guard(is_odd, false)), format_args!("ld.global.u32 {u}, [{pu}]"));
    let pp = b.index(jb.targ, hm, 4);
    let up = b.op1("mov.u32", Class::R, 0);
    b.pemit(Some(Guard(is_odd, false)), format_args!("ld.global.u32 {up}, [{pp}]"));
    let ge3 = b.setp("ge.u32", s, 3);
    let ne = b.setp("ne.u32", u, up);
    let sk = b.and_p(is_odd, ge3);
    (u, b.and_p(sk, ne))
}

/// lp[row0 + f, u] as f64.
pub(super) fn em(b: &mut Kb, lp: Reg, jb: &Job, f: Reg, u: Reg, c: Reg) -> Reg {
    let r = b.u32("add.u32", jb.row0, f);
    let i = b.op3("mad.lo.u32", Class::R, r, c, u);
    let a = b.index(lp, i, 4);
    let v = b.op1("ld.global.f32", Class::F, format_args!("[{a}]"));
    b.op1("cvt.f64.f32", Class::Fd, v)
}

pub(super) fn ld64(b: &mut Kb, base: Reg, i: Reg, ok: Option<Reg>) -> Reg {
    let a = b.index(base, i, 8);
    let v = b.op1("mov.f64", Class::Fd, NEG_INF);
    b.pemit(ok.map(|p| Guard(p, false)), format_args!("ld.global.f64 {v}, [{a}]"));
    v
}

fn st64(b: &mut Kb, base: Reg, i: Reg, v: Reg) {
    let a = b.index(base, i, 8);
    b.emit(format_args!("st.global.f64 [{a}], {v}"));
}

/// `for s in tid..sn step BLOCK`.
fn states(b: &mut Kb, sn: Reg, body: impl FnOnce(&mut Kb, Reg)) {
    let s = b.sreg("%tid.x");
    let (top, end) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("ge.u32", s, sn);
    b.bra(Some(Guard(out, false)), end);
    body(b, s);
    b.to2("add.u32", s, s, BLOCK);
    b.bra(None, top);
    b.place(end);
}

/// (jobs, lp, targets, ws, logz, c).
fn ab() -> Kernel {
    let mut b = Kb::new("ctc_ab", BLOCK);
    let [jobs, lp, targ, ws, logz] = [(); 5].map(|_| b.ptr());
    let c = b.param(PTy::U32);
    let smem = b.smem(8);
    let j = b.sreg("%ctaid.x");
    let jb = job(&mut b, jobs, j, targ, ws);
    let tid = b.sreg("%tid.x");
    let first = b.setp("eq.u32", tid, 0);
    let done = b.label();
    let pz = b.index(logz, j, 8);
    let bad = b.not_p(jb.ok);
    let g0 = b.and_p(bad, first);
    b.pemit(Some(Guard(g0, false)), format_args!("st.global.f64 [{pz}], {NEG_INF}"));
    b.bra_uni(Some(Guard(jb.ok, true)), done);
    states(&mut b, jb.sn, |b, s| {
        let (u, _) = unit(b, &jb, s);
        let e = em(b, lp, &jb, jb.f0, u, c);
        let lt2 = b.setp("lt.u32", s, 2);
        let v = b.op3("selp.f64", Class::Fd, e, NEG_INF, lt2);
        st64(b, jb.alpha, s, v);
    });
    b.bar();
    let trail = b.op1("mov.f64", Class::Fd, NEG_INF);
    let k = b.op1("mov.u32", Class::R, 1);
    let (top, fin) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("ge.u32", k, jb.n);
    b.bra_uni(Some(Guard(out, false)), fin);
    let km = b.u32("sub.u32", k, 1);
    let prev = b.u32("mul.lo.u32", km, jb.sn);
    let cur = b.u32("add.u32", prev, jb.sn);
    let f = b.u32("add.u32", jb.f0, k);
    let left = b.u32("sub.u32", jb.n, k);
    let left = b.u32("shl.b32", left, 1);
    let lo = b.u32("max.u32", jb.sn, left);
    let lo = b.u32("sub.u32", lo, left);
    let hi = b.op3("mad.lo.u32", Class::R, k, 2, 2);
    let hi = b.u32("min.u32", hi, jb.sn);
    states(&mut b, jb.sn, |b, s| {
        let (u, sk) = unit(b, &jb, s);
        let ge = b.setp("ge.u32", s, lo);
        let lt = b.setp("lt.u32", s, hi);
        let on = b.and_p(ge, lt);
        let ps = b.u32("add.u32", prev, s);
        let p0 = ld64(b, jb.alpha, ps, Some(on));
        let s1 = b.setp("ge.u32", s, 1);
        let g1 = b.and_p(on, s1);
        let i1 = b.u32("sub.u32", ps, 1);
        let i1 = b.op3("selp.b32", Class::R, i1, ps, s1);
        let e1 = ld64(b, jb.alpha, i1, Some(g1));
        let g2 = b.and_p(on, sk);
        let i2 = b.u32("sub.u32", ps, 2);
        let i2 = b.op3("selp.b32", Class::R, i2, ps, sk);
        let e2 = ld64(b, jb.alpha, i2, Some(g2));
        let enter = lse(b, e1, e2);
        let le1 = b.setp("le.u32", s, 1);
        let e3 = b.op3("selp.f64", Class::Fd, jb.free, NEG_INF, le1);
        let enter = lse(b, enter, e3);
        let v = lse(b, p0, enter);
        let e = em(b, lp, &jb, f, u, c);
        let v = b.op2("add.rn.f64", Class::Fd, v, e);
        let v = b.op3("selp.f64", Class::Fd, v, NEG_INF, on);
        let cs = b.u32("add.u32", cur, s);
        st64(b, jb.alpha, cs, v);
    });
    let gt = b.and_p(first, jb.ok);
    let free_on = b.setp("eq.f64", jb.free, F64(0.0));
    let gt = b.and_p(gt, free_on);
    let last = b.u32("add.u32", prev, jb.sn);
    let l1 = b.u32("sub.u32", last, 1);
    let l2 = b.u32("sub.u32", last, 2);
    let (a1, a2) = (ld64(&mut b, jb.alpha, l1, Some(gt)), ld64(&mut b, jb.alpha, l2, Some(gt)));
    let t = lse(&mut b, a1, a2);
    let t = lse(&mut b, trail, t);
    b.emit(format_args!("selp.f64 {trail}, {t}, {trail}, {gt}"));
    b.bar();
    b.to2("add.u32", k, k, 1);
    b.bra_uni(None, top);
    b.place(fin);
    let nm = b.u32("sub.u32", jb.n, 1);
    let last = b.u32("mul.lo.u32", nm, jb.sn);
    let end = b.u32("add.u32", last, jb.sn);
    let (l1, l2) = (b.u32("sub.u32", end, 1), b.u32("sub.u32", end, 2));
    let (a1, a2) = (ld64(&mut b, jb.alpha, l1, None), ld64(&mut b, jb.alpha, l2, None));
    let z = lse(&mut b, a1, a2);
    let z = lse(&mut b, z, trail);
    b.pemit(Some(Guard(first, false)), format_args!("st.global.f64 [{pz}], {z}"));
    b.pemit(Some(Guard(first, false)), format_args!("st.shared.f64 [{smem}], {z}"));
    b.bar();
    let z = b.op1("ld.shared.f64", Class::Fd, format_args!("[{smem}]"));
    let za = b.op1("abs.f64", Class::Fd, z);
    let fin_z = b.setp("lt.f64", za, F64(f64::INFINITY));
    b.bra_uni(Some(Guard(fin_z, true)), done);
    let top_s = b.u32("sub.u32", jb.sn, 2);
    states(&mut b, jb.sn, |b, s| {
        let hi = b.setp("ge.u32", s, top_s);
        let v = b.op3("selp.f64", Class::Fd, F64(0.0), NEG_INF, hi);
        let i = b.u32("add.u32", last, s);
        st64(b, jb.beta, i, v);
    });
    b.bar();
    let k = b.op1("mov.u32", Class::R, 0);
    b.emit(format_args!("mov.u32 {k}, {nm}"));
    let (top, fin) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("eq.u32", k, 0);
    b.bra_uni(Some(Guard(out, false)), fin);
    b.to2("sub.u32", k, k, 1);
    let row = b.u32("mul.lo.u32", k, jb.sn);
    let nxt = b.u32("add.u32", row, jb.sn);
    let f1 = b.u32("add.u32", jb.f0, k);
    let f1 = b.u32("add.u32", f1, 1);
    states(&mut b, jb.sn, |b, s| {
        let ns = b.u32("add.u32", nxt, s);
        let (u0, _) = unit(b, &jb, s);
        let n0 = ld64(b, jb.beta, ns, None);
        let e0 = em(b, lp, &jb, f1, u0, c);
        let mut acc = b.op2("add.rn.f64", Class::Fd, n0, e0);
        for dsn in [1u32, 2] {
            let s2 = b.u32("add.u32", s, dsn);
            let inr = b.setp("lt.u32", s2, jb.sn);
            let s2c = b.op3("selp.b32", Class::R, s2, s, inr);
            let (u2, sk2) = unit(b, &jb, s2c);
            let on = if dsn == 2 { b.and_p(inr, sk2) } else { inr };
            let i = b.u32("add.u32", nxt, s2c);
            let nv = ld64(b, jb.beta, i, None);
            let e = em(b, lp, &jb, f1, u2, c);
            let t = b.op2("add.rn.f64", Class::Fd, nv, e);
            let t = b.op3("selp.f64", Class::Fd, t, NEG_INF, on);
            acc = lse(b, acc, t);
        }
        let s2 = b.u32("add.u32", s, 2);
        let tail = b.setp("ge.u32", s2, jb.sn);
        let t = b.op3("selp.f64", Class::Fd, jb.free, NEG_INF, tail);
        let v = lse(b, acc, t);
        let i = b.u32("add.u32", row, s);
        st64(b, jb.beta, i, v);
    });
    b.bar();
    b.bra_uni(None, top);
    b.place(fin);
    b.place(done);
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    vec![ab(), super::ctc_loss::gamma(), super::ctc_loss::cost()]
}
