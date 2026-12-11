//! Reductions in a fixed order, with no float atomics, so results repeat bit for bit:
//! - `red_slices`: out[i] (+)= Σ_z ws[z·stride + i], z ascending (split-K and partial reduce); beta 1
//!   starts the sum at out[i], beta 2 adds the sum from zero to out[i] (qv-nn's reduce then add);
//! - `red_cols`: part[c·n + j] = Σ x[r·ld + j] over rows r of chunk c, ascending (bias gradients);
//! - `red_sumsq`: part[c] = Σ x² in f64 over chunk c, per-thread strided sums then a fixed tree.

use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel};

pub const BLOCK: u32 = 256;

fn slices() -> Kernel {
    let mut b = Kb::new("red_slices", BLOCK);
    let (out, ws) = (b.ptr(), b.ptr());
    let [n, count, stride, beta] = [(); 4].map(|_| b.param(PTy::U32));
    let tid = b.sreg("%tid.x");
    let (ntid, cta, ncta) = (b.sreg("%ntid.x"), b.sreg("%ctaid.x"), b.sreg("%nctaid.x"));
    let i = b.op3("mad.lo.u32", Class::R, cta, ntid, tid);
    let gs = b.u32("mul.lo.u32", ntid, ncta);
    let step = b.wide(stride, 4);
    let with_c = b.setp("eq.u32", beta, 1);
    let post = b.setp("eq.u32", beta, 2);
    let (top, end, inner, inner_end) = (b.label(), b.label(), b.label(), b.label());
    b.place(top);
    let past = b.setp("ge.u32", i, n);
    b.bra(Some(Guard(past, false)), end);
    let o = b.index(out, i, 4);
    let s = b.f32(0.0);
    b.pemit(Some(Guard(with_c, false)), format_args!("ld.global.f32 {s}, [{o}]"));
    let p = b.index(ws, i, 4);
    let z = b.op1("mov.u32", Class::R, 0);
    b.place(inner);
    let fin = b.setp("ge.u32", z, count);
    b.bra(Some(Guard(fin, false)), inner_end);
    let v = b.op1("ld.global.f32", Class::F, format_args!("[{p}]"));
    b.to2("add.rn.f32", s, s, v);
    b.to2("add.u64", p, p, step);
    b.to2("add.u32", z, z, 1);
    b.bra(None, inner);
    b.place(inner_end);
    let t = b.f32(0.0);
    b.pemit(Some(Guard(post, false)), format_args!("ld.global.f32 {t}, [{o}]"));
    b.pemit(Some(Guard(post, false)), format_args!("add.rn.f32 {s}, {t}, {s}"));
    b.emit(format_args!("st.global.f32 [{o}], {s}"));
    b.to2("add.u32", i, i, gs);
    b.bra(None, top);
    b.place(end);
    b.finish()
}

fn cols() -> Kernel {
    let mut b = Kb::new("red_cols", BLOCK);
    let (part, x) = (b.ptr(), b.ptr());
    let [rows, n, ld, chunk] = [(); 4].map(|_| b.param(PTy::U32));
    let tid = b.sreg("%tid.x");
    let (cta, c) = (b.sreg("%ctaid.x"), b.sreg("%ctaid.y"));
    let j = b.op3("mad.lo.u32", Class::R, cta, BLOCK, tid);
    let end = b.label();
    let past = b.setp("ge.u32", j, n);
    b.bra(Some(Guard(past, false)), end);
    let r = b.u32("mul.lo.u32", c, chunk);
    let r1 = b.u32("add.u32", r, chunk);
    let r1 = b.u32("min.u32", r1, rows);
    let idx = b.op3("mad.lo.u32", Class::R, r, ld, j);
    let p = b.index(x, idx, 4);
    let step = b.wide(ld, 4);
    let s = b.f32(0.0);
    let (top, done) = (b.label(), b.label());
    b.place(top);
    let fin = b.setp("ge.u32", r, r1);
    b.bra(Some(Guard(fin, false)), done);
    let v = b.op1("ld.global.f32", Class::F, format_args!("[{p}]"));
    b.to2("add.rn.f32", s, s, v);
    b.to2("add.u64", p, p, step);
    b.to2("add.u32", r, r, 1);
    b.bra(None, top);
    b.place(done);
    let o = b.op3("mad.lo.u32", Class::R, c, n, j);
    let o = b.index(part, o, 4);
    b.emit(format_args!("st.global.f32 [{o}], {s}"));
    b.place(end);
    b.finish()
}

fn sumsq() -> Kernel {
    let mut b = Kb::new("red_sumsq", BLOCK);
    let (part, x) = (b.ptr(), b.ptr());
    let [n, chunk] = [(); 2].map(|_| b.param(PTy::U32));
    let tid = b.sreg("%tid.x");
    let c = b.sreg("%ctaid.x");
    let smem = b.smem(BLOCK * 8);
    let i0 = b.u32("mul.lo.u32", c, chunk);
    let i1 = b.u32("add.u32", i0, chunk);
    let i1 = b.u32("min.u32", i1, n);
    let i = b.u32("add.u32", i0, tid);
    let s = b.op1("mov.f64", Class::Fd, "0d0000000000000000");
    let (top, done) = (b.label(), b.label());
    b.place(top);
    let fin = b.setp("ge.u32", i, i1);
    b.bra(Some(Guard(fin, false)), done);
    let p = b.index(x, i, 4);
    let v = b.op1("ld.global.f32", Class::F, format_args!("[{p}]"));
    let d = b.op1("cvt.f64.f32", Class::Fd, v);
    b.to3("fma.rn.f64", s, d, d, s);
    b.to2("add.u32", i, i, BLOCK);
    b.bra(None, top);
    b.place(done);
    let off = b.u32("shl.b32", tid, 3);
    let me = b.u32("add.u32", smem, off);
    b.emit(format_args!("st.shared.f64 [{me}], {s}"));
    b.bar();
    let mut w = BLOCK / 2;
    while w > 0 {
        let act = b.setp("lt.u32", tid, w);
        let g = Some(Guard(act, false));
        let (u, v) = (b.reg(Class::Fd), b.reg(Class::Fd));
        b.pemit(g, format_args!("ld.shared.f64 {u}, [{me}]"));
        b.pemit(g, format_args!("ld.shared.f64 {v}, [{me}+{}]", w * 8));
        b.pemit(g, format_args!("add.rn.f64 {u}, {u}, {v}"));
        b.pemit(g, format_args!("st.shared.f64 [{me}], {u}"));
        b.bar();
        w /= 2;
    }
    let first = b.setp("eq.u32", tid, 0);
    let t = b.op1("ld.shared.f64", Class::Fd, format_args!("[{smem}]"));
    let o = b.index(part, c, 8);
    b.pemit(Some(Guard(first, false)), format_args!("st.global.f64 [{o}], {t}"));
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    vec![slices(), cols(), sumsq()]
}

/// Host references with the kernels' exact order.
pub fn slices_ref(out: &mut [f32], ws: &[f32], count: usize, stride: usize, beta: u32) {
    for (i, o) in out.iter_mut().enumerate() {
        let mut s = if beta == 1 { *o } else { 0.0 };
        for z in 0..count {
            s += ws[z * stride + i];
        }
        *o = if beta == 2 { *o + s } else { s };
    }
}

pub fn sumsq_ref(x: &[f32], chunk: usize) -> Vec<f64> {
    let b = BLOCK as usize;
    x.chunks(chunk)
        .map(|c| {
            let mut t: Vec<f64> = (0..b).map(|l| c.iter().skip(l).step_by(b).fold(0.0, |s, &v| (v as f64).mul_add(v as f64, s))).collect();
            let mut w = b / 2;
            while w > 0 {
                for l in 0..w {
                    t[l] += t[l + w];
                }
                w /= 2;
            }
            t[0]
        })
        .collect()
}
