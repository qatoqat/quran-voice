//! PTX text builder: typed virtual registers (ptxas allocates the physical ones), one instruction
//! per line, labels, parameters and one shared buffer per kernel. Loops are unrolled in Rust.

use super::args::PTy;
use std::fmt::{self, Display, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    P,
    R,
    Rd,
    F,
    Fd,
    H,
}

const CLASSES: [Class; 6] = [Class::P, Class::R, Class::Rd, Class::F, Class::Fd, Class::H];

impl Class {
    fn prefix(self) -> &'static str {
        match self {
            Class::P => "%p",
            Class::R => "%r",
            Class::Rd => "%rd",
            Class::F => "%f",
            Class::Fd => "%fd",
            Class::H => "%rs",
        }
    }

    fn decl(self) -> &'static str {
        match self {
            Class::P => ".pred",
            Class::R => ".b32",
            Class::Rd => ".b64",
            Class::F => ".f32",
            Class::Fd => ".f64",
            Class::H => ".b16",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reg {
    pub class: Class,
    pub n: u32,
}

impl Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", self.class.prefix(), self.n)
    }
}

/// An f32 immediate in PTX's exact hex form.
#[derive(Clone, Copy)]
pub struct Imm(pub f32);

impl Display for Imm {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "0f{:08X}", self.0.to_bits())
    }
}

/// A predicate guard: `@p` or, negated, `@!p`.
#[derive(Clone, Copy)]
pub struct Guard(pub Reg, pub bool);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(u32);

impl Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "$L{}", self.0)
    }
}

/// One emitted kernel: its PTX (shared declaration plus `.entry`) and launch facts.
#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    pub block: u32,
    pub smem: u32,
    pub params: Vec<PTy>,
    pub text: String,
}

pub struct Kb {
    name: String,
    block: u32,
    params: Vec<PTy>,
    body: String,
    next: [u32; 6],
    labels: u32,
    smem: u32,
}

impl Kb {
    pub fn new(name: &str, block: u32) -> Kb {
        Kb { name: name.into(), block, params: vec![], body: String::new(), next: [0; 6], labels: 0, smem: 0 }
    }

    pub fn reg(&mut self, c: Class) -> Reg {
        let i = CLASSES.iter().position(|&x| x == c).unwrap();
        self.next[i] += 1;
        Reg { class: c, n: self.next[i] - 1 }
    }

    pub fn emit(&mut self, s: impl Display) {
        writeln!(self.body, "\t{s};").unwrap();
    }

    pub fn pemit(&mut self, g: Option<Guard>, s: impl Display) {
        match g {
            Some(Guard(p, neg)) => writeln!(self.body, "\t@{}{p} {s};", if neg { "!" } else { "" }).unwrap(),
            None => self.emit(s),
        }
    }

    pub fn label(&mut self) -> Label {
        self.labels += 1;
        Label(self.labels - 1)
    }

    pub fn place(&mut self, l: Label) {
        writeln!(self.body, "{l}:").unwrap();
    }

    /// Loads parameter `ty` into a fresh register; pointers also go through `cvta.to.global`.
    pub fn param(&mut self, ty: PTy) -> Reg {
        let i = self.params.len();
        self.params.push(ty);
        let r = self.reg(match ty {
            PTy::U32 => Class::R,
            PTy::U64 => Class::Rd,
            PTy::F32 => Class::F,
        });
        let line = format!("ld.param.{} {r}, [{}_param_{i}]", ty.ptx(), self.name);
        self.emit(line);
        r
    }

    pub fn ptr(&mut self) -> Reg {
        let p = self.param(PTy::U64);
        self.op1("cvta.to.global.u64", Class::Rd, p)
    }

    /// The kernel's shared buffer (16-byte aligned) as a 32-bit shared-window address.
    pub fn smem(&mut self, bytes: u32) -> Reg {
        assert!(self.smem == 0, "one shared buffer per kernel");
        self.smem = bytes;
        let name = format!("{}_smem", self.name);
        self.op1("mov.u32", Class::R, name)
    }

    pub fn op1(&mut self, op: &str, c: Class, a: impl Display) -> Reg {
        let d = self.reg(c);
        self.emit(format_args!("{op} {d}, {a}"));
        d
    }

    pub fn op2(&mut self, op: &str, c: Class, a: impl Display, b: impl Display) -> Reg {
        let d = self.reg(c);
        self.emit(format_args!("{op} {d}, {a}, {b}"));
        d
    }

    pub fn op3(&mut self, op: &str, c: Class, a: impl Display, b: impl Display, x: impl Display) -> Reg {
        let d = self.reg(c);
        self.emit(format_args!("{op} {d}, {a}, {b}, {x}"));
        d
    }

    /// `op d, a, b` into an existing register: loop-carried values are updated in place.
    pub fn to2(&mut self, op: &str, d: Reg, a: impl Display, b: impl Display) {
        self.emit(format_args!("{op} {d}, {a}, {b}"));
    }

    pub fn to3(&mut self, op: &str, d: Reg, a: impl Display, b: impl Display, x: impl Display) {
        self.emit(format_args!("{op} {d}, {a}, {b}, {x}"));
    }

    pub fn sreg(&mut self, name: &str) -> Reg {
        self.op1("mov.u32", Class::R, name)
    }

    pub fn u32(&mut self, op: &str, a: impl Display, b: impl Display) -> Reg {
        self.op2(op, Class::R, a, b)
    }

    pub fn add_u64(&mut self, a: impl Display, b: impl Display) -> Reg {
        self.op2("add.u64", Class::Rd, a, b)
    }

    pub fn wide(&mut self, a: impl Display, b: impl Display) -> Reg {
        self.op2("mul.wide.u32", Class::Rd, a, b)
    }

    /// `base + idx·scale` bytes, idx a u32.
    pub fn index(&mut self, base: Reg, idx: impl Display, scale: u32) -> Reg {
        let off = self.wide(idx, scale);
        self.add_u64(base, off)
    }

    pub fn setp(&mut self, cmp: &str, a: impl Display, b: impl Display) -> Reg {
        self.op2(&format!("setp.{cmp}"), Class::P, a, b)
    }

    pub fn and_p(&mut self, a: Reg, b: Reg) -> Reg {
        self.op2("and.pred", Class::P, a, b)
    }

    pub fn not_p(&mut self, a: Reg) -> Reg {
        self.op1("not.pred", Class::P, a)
    }

    pub fn f32(&mut self, v: f32) -> Reg {
        self.op1("mov.f32", Class::F, Imm(v))
    }

    /// A branch threads of a warp may take differently.
    pub fn bra(&mut self, g: Option<Guard>, l: Label) {
        self.pemit(g, format_args!("bra {l}"));
    }

    /// A branch every thread of the CTA takes the same way.
    pub fn bra_uni(&mut self, g: Option<Guard>, l: Label) {
        self.pemit(g, format_args!("bra.uni {l}"));
    }

    pub fn bar(&mut self) {
        self.emit("bar.sync 0");
    }

    pub fn finish(mut self) -> Kernel {
        self.emit("ret");
        let mut t = String::new();
        if self.smem > 0 {
            writeln!(t, ".shared .align 16 .b8 {}_smem[{}];", self.name, self.smem).unwrap();
        }
        writeln!(t, ".visible .entry {}(", self.name).unwrap();
        let n = self.params.len();
        for (i, p) in self.params.iter().enumerate() {
            let sep = if i + 1 < n { "," } else { "" };
            writeln!(t, "\t.param .{} {}_param_{i}{sep}", p.ptx(), self.name).unwrap();
        }
        writeln!(t, ")\n.maxntid {}, 1, 1\n{{", self.block).unwrap();
        for (c, &k) in CLASSES.iter().zip(&self.next) {
            if k > 0 {
                writeln!(t, "\t.reg {} {}<{k}>;", c.decl(), c.prefix()).unwrap();
            }
        }
        t.push_str(&self.body);
        t.push_str("}\n");
        Kernel { name: self.name, block: self.block, smem: self.smem, params: self.params, text: t }
    }
}
