//! f64 exp, ln and log-sum-exp for the device CTC. Not bitwise glibc (qv-nn's CTC uses the
//! platform's exp and ln): each is within a few ulp, so alignments agree to about 1e-13.

use super::math::F64;
use crate::ptx::build::{Class, Kb, Reg};

pub const NEG_INF: F64 = F64(f64::NEG_INFINITY);
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

fn op2(b: &mut Kb, op: &str, x: impl std::fmt::Display, y: impl std::fmt::Display) -> Reg {
    b.op2(op, Class::Fd, x, y)
}

fn fma(b: &mut Kb, x: impl std::fmt::Display, y: impl std::fmt::Display, z: impl std::fmt::Display) -> Reg {
    b.op3("fma.rn.f64", Class::Fd, x, y, z)
}

/// e^x for x ≤ 700 (0 below −708): x = n·ln2 + r, |r| ≤ ln2/2, a degree-13 Taylor polynomial
/// (error below 1e-17), times 2^n through the exponent bits.
pub fn exp64(b: &mut Kb, x: Reg) -> Reg {
    let magic = 6_755_399_441_055_744.0f64;
    let xc = op2(b, "max.f64", x, F64(-708.0));
    let xc = op2(b, "min.f64", xc, F64(700.0));
    let t = fma(b, xc, F64(std::f64::consts::LOG2_E), F64(magic));
    let nf = op2(b, "sub.rn.f64", t, F64(magic));
    let tb = b.op1("mov.b64", Class::Rd, t);
    let n = b.op1("cvt.u32.u64", Class::R, tb);
    let r = fma(b, nf, F64(-LN2_HI), xc);
    let r = fma(b, nf, F64(-LN2_LO), r);
    let mut p = b.op1("mov.f64", Class::Fd, F64(1.0 / 6_227_020_800.0));
    let mut fact = 6_227_020_800.0f64;
    for k in (0..13).rev() {
        fact /= (k + 1) as f64;
        p = fma(b, p, r, F64(1.0 / fact));
    }
    let e = b.op2("add.s32", Class::R, n, 1023);
    let e = b.op1("cvt.u64.u32", Class::Rd, e);
    let e = b.op2("shl.b64", Class::Rd, e, 52);
    let s = b.op1("mov.b64", Class::Fd, e);
    let y = op2(b, "mul.rn.f64", p, s);
    let low = b.setp("lt.f64", x, F64(-708.0));
    b.op3("selp.f64", Class::Fd, F64(0.0), y, low)
}

/// ln x for x in [1, 2]: x = 2^e·m, m in [√½, √2), ln m = 2·atanh((m−1)/(m+1)) (as `ln32`).
pub fn ln12(b: &mut Kb, x: Reg) -> Reg {
    let big = b.setp("gt.f64", x, F64(std::f64::consts::SQRT_2));
    let mh = op2(b, "mul.rn.f64", x, F64(0.5));
    let m = b.op3("selp.f64", Class::Fd, mh, x, big);
    let e = b.op3("selp.f64", Class::Fd, F64(1.0), F64(0.0), big);
    let num = op2(b, "sub.rn.f64", m, F64(1.0));
    let den = op2(b, "add.rn.f64", m, F64(1.0));
    let s = op2(b, "div.rn.f64", num, den);
    let s2 = op2(b, "mul.rn.f64", s, s);
    let mut p = b.op1("mov.f64", Class::Fd, F64(1.0 / 23.0));
    for k in (0..11).rev() {
        p = fma(b, p, s2, F64(1.0 / (2 * k + 1) as f64));
    }
    let s2x = op2(b, "add.rn.f64", s, s);
    let lm = op2(b, "mul.rn.f64", s2x, p);
    let lo = fma(b, e, F64(LN2_LO), lm);
    fma(b, e, F64(LN2_HI), lo)
}

/// qv-nn's `lse`: either −∞ returns the other, else m + ln(e^(a−m) + e^(b−m)).
pub fn lse(b: &mut Kb, x: Reg, y: Reg) -> Reg {
    let m = op2(b, "max.f64", x, y);
    let dx = op2(b, "sub.rn.f64", x, m);
    let dy = op2(b, "sub.rn.f64", y, m);
    let ex = exp64(b, dx);
    let ey = exp64(b, dy);
    let s = op2(b, "add.rn.f64", ex, ey);
    let l = ln12(b, s);
    let v = op2(b, "add.rn.f64", m, l);
    let xi = b.setp("eq.f64", x, NEG_INF);
    let yi = b.setp("eq.f64", y, NEG_INF);
    let v = b.op3("selp.f64", Class::Fd, x, v, yi);
    b.op3("selp.f64", Class::Fd, y, v, xi)
}
