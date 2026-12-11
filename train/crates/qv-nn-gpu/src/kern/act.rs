//! The model's elementwise kernels, each the same operation order as qv-nn's `ops::act` and
//! `model::block` helpers: GELU, SiLU and their backward (which add into dx, or with `0` into
//! zeros), the residual `x + y·k`, copies, dropout in place, GLU, and column-block copies for the
//! U-Net's concatenation.

use super::ew::{Mode::*, Spec};
use super::grid::{at, each};
use super::math::{self, Imm, add, ld, mul, sel, st, sub};
use crate::ptx::args::PTy;
use crate::ptx::build::{Kb, Kernel, Reg};

fn gelu_bwd(b: &mut Kb, x: &[Reg], s: &[Reg]) -> Vec<Reg> {
    let (xv, dy, dx) = (x[0], x[1], x[2]);
    let p = math::phi(b, xv);
    let xc = mul(b, xv, s[0]);
    let h = mul(b, Imm(-0.5), xv);
    let h = mul(b, h, xv);
    let e = math::exp32(b, h);
    let t = mul(b, xc, e);
    let v = add(b, p, t);
    let g = mul(b, dy, v);
    vec![add(b, dx, g)]
}

/// dy·SiLU'(x), qv-nn's order.
pub fn silu_grad(b: &mut Kb, xv: Reg, dy: Reg) -> Reg {
    let s = math::sigmoid(b, xv);
    let ds = mul(b, dy, s);
    let om = sub(b, Imm(1.0), s);
    let xo = mul(b, xv, om);
    let f = add(b, Imm(1.0), xo);
    mul(b, ds, f)
}

fn silu_bwd(b: &mut Kb, x: &[Reg], _: &[Reg]) -> Vec<Reg> {
    let g = silu_grad(b, x[0], x[1]);
    vec![add(b, x[2], g)]
}

pub const SPECS: &[Spec] = &[
    Spec {
        name: "act_gelu",
        io: &[Read, Write],
        scalars: 0,
        body: |b, x, _| {
            let p = math::phi(b, x[0]);
            vec![mul(b, x[0], p)]
        },
    },
    Spec { name: "act_gelu_bwd", io: &[Read, Read, ReadWrite], scalars: 1, body: gelu_bwd },
    Spec {
        name: "act_silu",
        io: &[Read, Write],
        scalars: 0,
        body: |b, x, _| {
            let s = math::sigmoid(b, x[0]);
            vec![mul(b, x[0], s)]
        },
    },
    Spec { name: "act_silu_bwd", io: &[Read, Read, ReadWrite], scalars: 0, body: silu_bwd },
    Spec {
        name: "act_silu_bwd0",
        io: &[Read, Read, Write],
        scalars: 0,
        body: |b, x, _| {
            let g = silu_grad(b, x[0], x[1]);
            vec![add(b, Imm(0.0), g)]
        },
    },
    Spec {
        name: "act_residual",
        io: &[Read, Read, Write],
        scalars: 1,
        body: |b, x, s| {
            let t = mul(b, x[1], s[0]);
            vec![add(b, x[0], t)]
        },
    },
    Spec { name: "act_copy", io: &[Read, Write], scalars: 0, body: |_, x, _| vec![x[0]] },
];

/// (n, x, width, key, threshold, scale): x ← keep(row, col) ? x·scale : 0, row = i / width.
fn dropout() -> Kernel {
    let mut b = Kb::new("act_dropout", 256);
    let n = b.param(PTy::U32);
    let x = b.ptr();
    let width = b.param(PTy::U32);
    let key = b.param(PTy::U64);
    let thr = b.param(PTy::U32);
    let scale = b.param(PTy::F32);
    each(&mut b, n, |b, i| {
        let row = b.u32("div.u32", i, width);
        let col = b.u32("rem.u32", i, width);
        let k = math::keep(b, key, row, col, thr);
        let a = b.index(x, i, 4);
        let v = ld(b, a);
        let s = mul(b, v, scale);
        let o = sel(b, s, Imm(0.0), k);
        st(b, a, o);
    });
    b.finish()
}

/// GLU over rows×2c: (n = rows·c, x, y, c) or, backward, (n, x, dy, dx, c, acc): dx (+)= ….
fn glu(bwd: bool) -> Kernel {
    let mut b = Kb::new(if bwd { "act_glu_bwd" } else { "act_glu" }, 256);
    let n = b.param(PTy::U32);
    let x = b.ptr();
    let (dy, out) = if bwd { (Some(b.ptr()), b.ptr()) } else { (None, b.ptr()) };
    let c = b.param(PTy::U32);
    let acc = if bwd {
        let a = b.param(PTy::U32);
        Some(b.setp("ne.u32", a, 0))
    } else {
        None
    };
    each(&mut b, n, |b, i| {
        let r = b.u32("div.u32", i, c);
        let j = b.u32("rem.u32", i, c);
        let w = b.u32("shl.b32", c, 1);
        let pa = at(b, x, r, w, j);
        let jb = b.u32("add.u32", j, c);
        let pb = at(b, x, r, w, jb);
        let (av, bv) = (ld(b, pa), ld(b, pb));
        let s = math::sigmoid(b, bv);
        match dy {
            None => {
                let y = mul(b, av, s);
                let o = b.index(out, i, 4);
                st(b, o, y);
            }
            Some(dy) => {
                let pg = b.index(dy, i, 4);
                let g = ld(b, pg);
                let (da, db) = (at(b, out, r, w, j), at(b, out, r, w, jb));
                let g0 = Some(crate::ptx::build::Guard(acc.unwrap(), false));
                let t = mul(b, g, s);
                let v = b.f32(0.0);
                b.pemit(g0, format_args!("ld.global.f32 {v}, [{da}]"));
                let v = add(b, v, t);
                st(b, da, v);
                let t = mul(b, g, av);
                let t = mul(b, t, s);
                let om = sub(b, Imm(1.0), s);
                let t = mul(b, t, om);
                let v = b.f32(0.0);
                b.pemit(g0, format_args!("ld.global.f32 {v}, [{db}]"));
                let v = add(b, v, t);
                st(b, db, v);
            }
        }
    });
    b.finish()
}

/// Column blocks: (n = rows·w, dst, src, w, ld_dst, ld_src, off_dst, off_src);
/// dst[r, off_dst + j] (+)= src[r, off_src + j].
fn cols(acc: bool) -> Kernel {
    let mut b = Kb::new(if acc { "act_cols_add" } else { "act_cols_copy" }, 256);
    let n = b.param(PTy::U32);
    let (dst, src) = (b.ptr(), b.ptr());
    let [w, ldd, lds, offd, offs] = [(); 5].map(|_| b.param(PTy::U32));
    each(&mut b, n, |b, i| {
        let r = b.u32("div.u32", i, w);
        let j = b.u32("rem.u32", i, w);
        let jd = b.u32("add.u32", j, offd);
        let js = b.u32("add.u32", j, offs);
        let (pd, ps) = (at(b, dst, r, ldd, jd), at(b, src, r, lds, js));
        let v = ld(b, ps);
        let v = if acc {
            let o = ld(b, pd);
            add(b, o, v)
        } else {
            v
        };
        st(b, pd, v);
    });
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    let mut v: Vec<Kernel> = SPECS.iter().map(super::ew::emit).collect();
    v.extend([dropout(), glu(false), glu(true), cols(false), cols(true)]);
    v
}
