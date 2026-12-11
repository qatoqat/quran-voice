//! Elementwise kernel template: a grid-stride loop over `n` elements that loads each input
//! (f32, or f16 widened to f32), runs a straight-line body, and stores the outputs. Params are
//! n, then one pointer per operand, then the f32 scalars.

use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel, Reg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Read,
    Write,
    ReadWrite,
    /// Read as f16.
    ReadHalf,
}

pub type Body = fn(&mut Kb, &[Reg], &[Reg]) -> Vec<Reg>;

pub struct Spec {
    pub name: &'static str,
    pub io: &'static [Mode],
    pub scalars: usize,
    /// (loaded inputs in operand order, scalars) → one value per written operand.
    pub body: Body,
}

pub const BLOCK: u32 = 256;

pub fn emit(s: &Spec) -> Kernel {
    let mut b = Kb::new(s.name, BLOCK);
    let n = b.param(PTy::U32);
    let ptrs: Vec<Reg> = s.io.iter().map(|_| b.ptr()).collect();
    let sc: Vec<Reg> = (0..s.scalars).map(|_| b.param(PTy::F32)).collect();
    let tid = b.sreg("%tid.x");
    let (ntid, cta, ncta) = (b.sreg("%ntid.x"), b.sreg("%ctaid.x"), b.sreg("%nctaid.x"));
    let i = b.op3("mad.lo.u32", Class::R, cta, ntid, tid);
    let stride = b.u32("mul.lo.u32", ntid, ncta);
    let (top, end) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("ge.u32", i, n);
    b.bra(Some(Guard(out, false)), end);
    let mut ins = vec![];
    let mut addrs = vec![];
    for (&m, &p) in s.io.iter().zip(&ptrs) {
        let a = b.index(p, i, if m == Mode::ReadHalf { 2 } else { 4 });
        match m {
            Mode::Read | Mode::ReadWrite => ins.push(b.op1("ld.global.f32", Class::F, format_args!("[{a}]"))),
            Mode::ReadHalf => {
                let h = b.op1("ld.global.b16", Class::H, format_args!("[{a}]"));
                ins.push(b.op1("cvt.f32.f16", Class::F, h));
            }
            Mode::Write => {}
        }
        addrs.push(a);
    }
    let outs = (s.body)(&mut b, &ins, &sc);
    let writes: Vec<Reg> = s.io.iter().zip(&addrs).filter(|(m, _)| matches!(m, Mode::Write | Mode::ReadWrite)).map(|(_, &a)| a).collect();
    assert_eq!(outs.len(), writes.len(), "{}: body returns one value per written operand", s.name);
    for (a, v) in writes.iter().zip(outs) {
        b.emit(format_args!("st.global.f32 [{a}], {v}"));
    }
    b.to2("add.u32", i, i, stride);
    b.bra(None, top);
    b.place(end);
    b.finish()
}

use Mode::*;

pub const SPECS: &[Spec] = &[
    Spec { name: "ew_fill", io: &[Write], scalars: 1, body: |_, _, s| vec![s[0]] },
    Spec { name: "ew_scale", io: &[Read, Write], scalars: 1, body: |b, x, s| vec![b.op2("mul.rn.f32", Class::F, x[0], s[0])] },
    Spec { name: "ew_axpy", io: &[Read, ReadWrite], scalars: 1, body: |b, x, s| vec![b.op3("fma.rn.f32", Class::F, s[0], x[0], x[1])] },
    Spec { name: "ew_add", io: &[Read, Read, Write], scalars: 0, body: |b, x, _| vec![b.op2("add.rn.f32", Class::F, x[0], x[1])] },
    Spec { name: "ew_mul", io: &[Read, Read, Write], scalars: 0, body: |b, x, _| vec![b.op2("mul.rn.f32", Class::F, x[0], x[1])] },
    Spec { name: "ew_h2f", io: &[ReadHalf, Write], scalars: 0, body: |_, x, _| vec![x[0]] },
];

pub fn all() -> Vec<Kernel> {
    SPECS.iter().map(emit).collect()
}

/// The host reference of each spec, for tests and the device check.
pub fn reference(name: &str, ins: &[&[f32]], s: &[f32], i: usize) -> Vec<f32> {
    match name {
        "ew_fill" => vec![s[0]],
        "ew_scale" => vec![ins[0][i] * s[0]],
        "ew_axpy" => vec![s[0].mul_add(ins[0][i], ins[1][i])],
        "ew_add" => vec![ins[0][i] + ins[1][i]],
        "ew_mul" => vec![ins[0][i] * ins[1][i]],
        "ew_h2f" => vec![ins[0][i]],
        _ => panic!("no reference for {name}"),
    }
}
