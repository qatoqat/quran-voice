//! Elementwise chains that end or start in a dropout, as one pass in the operation order of the
//! separate kernels (`act`): each element's row and column feed qv-nn's dropout hash, so the mask
//! and every rounding equal the unfused sequence. Params: n, one pointer per operand, width, key,
//! threshold, the dropout scale, then the f32 scalars.
//! - `fz_silu_drop` (h, s): s = drop(SiLU(h));
//! - `fz_drop_residual` (x, y, out; k): out = x + drop(y)·k;
//! - `fz_scale_drop` (x, t; k): t = drop(x·k);
//! - `fz_drop_silu_bwd` (h, ds, dh): dh = 0 + drop(ds)·SiLU'(h).

use super::act::silu_grad;
use super::ew::Mode::{self, *};
use super::grid::each;
use super::math::{self, Imm, add, mul, sel};
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Kb, Kernel, Reg};

/// (inputs, keep, dropout scale, scalars) → one value per written operand.
type Body = fn(&mut Kb, &[Reg], Reg, Reg, &[Reg]) -> Vec<Reg>;

struct Spec {
    name: &'static str,
    io: &'static [Mode],
    scalars: usize,
    body: Body,
}

fn drop(b: &mut Kb, v: Reg, keep: Reg, scale: Reg) -> Reg {
    let s = mul(b, v, scale);
    sel(b, s, Imm(0.0), keep)
}

const SPECS: &[Spec] = &[
    Spec {
        name: "fz_silu_drop",
        io: &[Read, Write],
        scalars: 0,
        body: |b, x, k, ds, _| {
            let s = math::sigmoid(b, x[0]);
            let s = mul(b, x[0], s);
            vec![drop(b, s, k, ds)]
        },
    },
    Spec {
        name: "fz_drop_residual",
        io: &[Read, Read, Write],
        scalars: 1,
        body: |b, x, k, ds, s| {
            let y = drop(b, x[1], k, ds);
            let t = mul(b, y, s[0]);
            vec![add(b, x[0], t)]
        },
    },
    Spec {
        name: "fz_scale_drop",
        io: &[Read, Write],
        scalars: 1,
        body: |b, x, k, ds, s| {
            let t = mul(b, x[0], s[0]);
            vec![drop(b, t, k, ds)]
        },
    },
    Spec {
        name: "fz_drop_silu_bwd",
        io: &[Read, Read, Write],
        scalars: 0,
        body: |b, x, k, ds, _| {
            let g = drop(b, x[1], k, ds);
            let g = silu_grad(b, x[0], g);
            vec![add(b, Imm(0.0), g)]
        },
    },
];

fn emit(s: &Spec) -> Kernel {
    let mut b = Kb::new(s.name, 256);
    let n = b.param(PTy::U32);
    let ptrs: Vec<Reg> = s.io.iter().map(|_| b.ptr()).collect();
    let width = b.param(PTy::U32);
    let key = b.param(PTy::U64);
    let thr = b.param(PTy::U32);
    let ds = b.param(PTy::F32);
    let sc: Vec<Reg> = (0..s.scalars).map(|_| b.param(PTy::F32)).collect();
    each(&mut b, n, |b, i| {
        let row = b.u32("div.u32", i, width);
        let col = b.u32("rem.u32", i, width);
        let keep = math::keep(b, key, row, col, thr);
        let addrs: Vec<Reg> = ptrs.iter().map(|&p| b.index(p, i, 4)).collect();
        let ins: Vec<Reg> = s.io.iter().zip(&addrs).filter(|(m, _)| **m != Write).map(|(_, &a)| b.op1("ld.global.f32", Class::F, format_args!("[{a}]"))).collect();
        let outs = (s.body)(b, &ins, keep, ds, &sc);
        let writes = s.io.iter().zip(&addrs).filter(|(m, _)| matches!(m, Write | ReadWrite));
        for ((_, a), v) in writes.zip(outs) {
            b.emit(format_args!("st.global.f32 [{a}], {v}"));
        }
    });
    b.finish()
}

pub fn all() -> Vec<Kernel> {
    SPECS.iter().map(emit).collect()
}
