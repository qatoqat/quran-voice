//! Loop and indexing shapes shared by the model kernels: one thread per item, grid-stride loops,
//! counted loops, and qv-nn's 8-lane fixed-order sums (`ops::par::lanes`: element u of a row goes
//! to lane u % 8, then lanes halve 4, 2, 1), so row reductions equal the CPU's bit for bit.

use super::math::{Imm, add};
use crate::ptx::build::{Class, Guard, Kb, Label, Reg};

/// The flat thread index ctaid.x·ntid + tid.
pub fn gid(b: &mut Kb) -> Reg {
    let tid = b.sreg("%tid.x");
    let (ntid, cta) = (b.sreg("%ntid.x"), b.sreg("%ctaid.x"));
    b.op3("mad.lo.u32", Class::R, cta, ntid, tid)
}

/// One thread per item of `0..n`: returns the item and the label to place before `finish`.
pub fn item(b: &mut Kb, n: Reg) -> (Reg, Label) {
    let i = gid(b);
    let end = b.label();
    let out = b.setp("ge.u32", i, n);
    b.bra(Some(Guard(out, false)), end);
    (i, end)
}

/// A grid-stride loop over `0..n`.
pub fn each(b: &mut Kb, n: Reg, body: impl FnOnce(&mut Kb, Reg)) {
    let i = gid(b);
    let (ntid, ncta) = (b.sreg("%ntid.x"), b.sreg("%nctaid.x"));
    let stride = b.u32("mul.lo.u32", ntid, ncta);
    let (top, end) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("ge.u32", i, n);
    b.bra(Some(Guard(out, false)), end);
    body(b, i);
    b.to2("add.u32", i, i, stride);
    b.bra(None, top);
    b.place(end);
}

/// `for j in lo..hi` (per-thread bounds); `body` must update loop-carried registers in place.
pub fn range(b: &mut Kb, lo: impl std::fmt::Display, hi: Reg, body: impl FnMut(&mut Kb, Reg)) {
    range_n(b, lo, hi, 1, body)
}

/// `range` with `u` items per trip (then one at a time): still ascending, but `u` bodies share a
/// basic block, so ptxas can issue their loads together.
pub fn range_n(b: &mut Kb, lo: impl std::fmt::Display, hi: Reg, u: u32, mut body: impl FnMut(&mut Kb, Reg)) {
    let j = b.op1("mov.u32", Class::R, lo);
    if u > 1 {
        let (top, end) = (b.label(), b.label());
        b.place(top);
        let next = b.u32("add.u32", j, u);
        let out = b.setp("gt.u32", next, hi);
        b.bra(Some(Guard(out, false)), end);
        for k in 0..u {
            let jk = b.u32("add.u32", j, k);
            body(b, jk);
        }
        b.to2("add.u32", j, j, u);
        b.bra(None, top);
        b.place(end);
    }
    let (top, end) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("ge.u32", j, hi);
    b.bra(Some(Guard(out, false)), end);
    body(b, j);
    b.to2("add.u32", j, j, 1);
    b.bra(None, top);
    b.place(end);
}

/// Zeroed f32 accumulators.
pub fn zeros(b: &mut Kb, n: usize) -> Vec<Reg> {
    (0..n).map(|_| b.f32(0.0)).collect()
}

/// Eight accumulators over `0..n`: `f(b, u, acc)` returns lane (u % 8)'s next value for item u;
/// then the fixed halving tree. Returns the sum.
pub fn lanes(b: &mut Kb, n: Reg, f: &mut dyn FnMut(&mut Kb, Reg, Reg) -> Reg) -> Reg {
    let l = zeros(b, 8);
    let u0 = b.op1("mov.u32", Class::R, 0);
    let (top, tail, done) = (b.label(), b.label(), b.label());
    b.place(top);
    let next = b.u32("add.u32", u0, 8);
    let short = b.setp("gt.u32", next, n);
    b.bra(Some(Guard(short, false)), tail);
    for (k, &acc) in l.iter().enumerate() {
        let u = b.u32("add.u32", u0, k as u32);
        let v = f(b, u, acc);
        b.emit(format_args!("mov.f32 {acc}, {v}"));
    }
    b.to2("add.u32", u0, u0, 8);
    b.bra(None, top);
    b.place(tail);
    for &acc in &l[..7] {
        let past = b.setp("ge.u32", u0, n);
        b.bra(Some(Guard(past, false)), done);
        let v = f(b, u0, acc);
        b.emit(format_args!("mov.f32 {acc}, {v}"));
        b.to2("add.u32", u0, u0, 1);
    }
    b.place(done);
    tree(b, &l)
}

/// l[i] += l[i + w] for w = 4, 2, 1.
pub fn tree(b: &mut Kb, l: &[Reg]) -> Reg {
    let mut l = l.to_vec();
    let mut w = l.len();
    while w > 1 {
        w /= 2;
        for i in 0..w {
            l[i] = add(b, l[i], l[i + w]);
        }
    }
    l[0]
}

/// Address of f32 element `r·ld + c` of `base` (32-bit element index).
pub fn at(b: &mut Kb, base: Reg, r: impl std::fmt::Display, ld: impl std::fmt::Display, c: impl std::fmt::Display) -> Reg {
    let idx = b.op3("mad.lo.u32", Class::R, r, ld, c);
    b.index(base, idx, 4)
}

/// `ld.global.u32` of element `i` of a u32 table.
pub fn ld_u32(b: &mut Kb, base: Reg, i: impl std::fmt::Display) -> Reg {
    let a = b.index(base, i, 4);
    b.op1("ld.global.u32", Class::R, format_args!("[{a}]"))
}

pub const NEG_INF: Imm = Imm(f32::NEG_INFINITY);

/// `for j in (lo..hi).step_by(step)`, `u` bodies per trip (then one at a time), ascending.
pub fn range_step(b: &mut Kb, lo: impl std::fmt::Display, hi: Reg, step: u32, u: u32, mut body: impl FnMut(&mut Kb, Reg)) {
    let j = b.op1("mov.u32", Class::R, lo);
    if u > 1 {
        let (top, end) = (b.label(), b.label());
        b.place(top);
        let last = b.u32("add.u32", j, (u - 1) * step);
        let out = b.setp("ge.u32", last, hi);
        b.bra(Some(Guard(out, false)), end);
        for k in 0..u {
            let jk = b.u32("add.u32", j, k * step);
            body(b, jk);
        }
        b.to2("add.u32", j, j, u * step);
        b.bra(None, top);
        b.place(end);
    }
    let (top, end) = (b.label(), b.label());
    b.place(top);
    let out = b.setp("ge.u32", j, hi);
    b.bra(Some(Guard(out, false)), end);
    body(b, j);
    b.to2("add.u32", j, j, step);
    b.bra(None, top);
    b.place(end);
}

/// `x` from lane `lane ^ m` of the warp (every lane must arrive).
pub fn shfl_xor(b: &mut Kb, x: Reg, m: u32) -> Reg {
    let r = b.op1("mov.b32", Class::R, x);
    let o = b.reg(Class::R);
    b.emit(format_args!("shfl.sync.bfly.b32 {o}, {r}, {m}, 31, 0xffffffff"));
    b.op1("mov.b32", Class::F, o)
}

/// qv-nn's 8-lane tree over the lanes l..l+7 of an aligned group (l[i] += l[i + w], w = 4, 2, 1):
/// every lane of the group ends with the sum.
pub fn tree8(b: &mut Kb, s: Reg) -> Reg {
    let mut s = s;
    for m in [4, 2, 1] {
        let o = shfl_xor(b, s, m);
        s = add(b, s, o);
    }
    s
}
