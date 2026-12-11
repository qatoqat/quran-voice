//! Scalar math emitted op for op from qv-nn's `math.rs` and `ops/act.rs` (exp32, erf32, sigmoid,
//! GELU's Φ, the dropout hash), so device results equal the CPU's bit for bit. Every instruction is
//! IEEE-exact (`.rn` add/mul/fma/div/sqrt), which also makes the interpreter bit-exact. `ln32` has
//! no CPU twin to copy (glibc's logf); it evaluates in f64 and rounds once.

use crate::ptx::build::{Class, Kb, Reg};
use std::fmt::Display;

pub struct F64(pub f64);

impl Display for F64 {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "0d{:016X}", self.0.to_bits())
    }
}

pub use crate::ptx::build::Imm;

pub fn add(b: &mut Kb, x: impl Display, y: impl Display) -> Reg {
    b.op2("add.rn.f32", Class::F, x, y)
}

pub fn sub(b: &mut Kb, x: impl Display, y: impl Display) -> Reg {
    b.op2("sub.rn.f32", Class::F, x, y)
}

pub fn mul(b: &mut Kb, x: impl Display, y: impl Display) -> Reg {
    b.op2("mul.rn.f32", Class::F, x, y)
}

pub fn div(b: &mut Kb, x: impl Display, y: impl Display) -> Reg {
    b.op2("div.rn.f32", Class::F, x, y)
}

/// `x·y + z`, one rounding (qv-nn's `fma32` on an FMA target).
pub fn fma(b: &mut Kb, x: impl Display, y: impl Display, z: impl Display) -> Reg {
    b.op3("fma.rn.f32", Class::F, x, y, z)
}

/// `p ? x : y`.
pub fn sel(b: &mut Kb, x: impl Display, y: impl Display, p: Reg) -> Reg {
    b.op3("selp.f32", Class::F, x, y, p)
}

pub fn ld(b: &mut Kb, addr: impl Display) -> Reg {
    b.op1("ld.global.f32", Class::F, format_args!("[{addr}]"))
}

pub fn st(b: &mut Kb, addr: impl Display, v: Reg) {
    b.emit(format_args!("st.global.f32 [{addr}], {v}"));
}

fn bits(b: &mut Kb, x: Reg) -> Reg {
    b.op1("mov.b32", Class::R, x)
}

fn from_bits(b: &mut Kb, r: Reg) -> Reg {
    b.op1("mov.b32", Class::F, r)
}

/// burn-flex's `exp_f32`.
pub fn exp32(b: &mut Kb, x: Reg) -> Reg {
    let magic = 12_582_912.0f32;
    let xc = b.op2("max.f32", Class::F, x, Imm(-104.0));
    let xc = b.op2("min.f32", Class::F, xc, Imm(89.0));
    let t = mul(b, xc, Imm(std::f32::consts::LOG2_E));
    let t = add(b, t, Imm(magic));
    let nf = sub(b, t, Imm(magic));
    let tb = bits(b, t);
    let n = b.op2("sub.s32", Class::R, tb, magic.to_bits());
    let r1 = mul(b, nf, Imm(0.693_359_4));
    let r = sub(b, xc, r1);
    let r2 = mul(b, nf, Imm(-2.121_944_4e-4));
    let r = sub(b, r, r2);
    let mut p = b.f32(1.987_569_1e-4);
    for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_6e-1, 0.5] {
        p = fma(b, p, r, Imm(c));
    }
    let rr = mul(b, r, r);
    let y = fma(b, p, rr, r);
    let y = add(b, y, Imm(1.0));
    let n1 = b.op2("shr.s32", Class::R, n, 1);
    let n2 = b.op2("sub.s32", Class::R, n, n1);
    let mut out = y;
    for k in [n1, n2] {
        let e = b.op2("add.s32", Class::R, k, 127);
        let e = b.op2("shl.b32", Class::R, e, 23);
        let s = from_bits(b, e);
        out = mul(b, out, s);
    }
    let nan = b.setp("nan.f32", x, x);
    sel(b, x, out, nan)
}

fn horner(b: &mut Kb, x: Reg, c: &[f32]) -> Reg {
    let mut p = b.f32(c[0]);
    for &ci in &c[1..] {
        p = fma(b, p, x, Imm(ci));
    }
    p
}

/// burn-flex's `erf_f32`: every rational piece evaluated, then selected.
#[allow(clippy::excessive_precision)]
pub fn erf32(b: &mut Kb, x: Reg) -> Reg {
    let a = b.op1("abs.f32", Class::F, x);
    let z = mul(b, a, a);
    let p_small = horner(b, z, &[-2.3763017452e-05, -5.7702702470e-03, -2.8481749818e-02, -3.2504209876e-01, 1.2837916613e-01]);
    let q_small = horner(b, z, &[-3.9602282413e-06, 1.3249473704e-04, 5.0813062117e-03, 6.5022252500e-02, 3.9791721106e-01, 1.0]);
    let s = sub(b, a, Imm(1.0));
    let p_mid = horner(b, s, &[-2.1663755178e-03, 3.5478305072e-02, -1.1089469492e-01, 3.1834661961e-01, -3.7220788002e-01, 4.1485610604e-01, -2.3621185683e-03]);
    let q_mid = horner(b, s, &[1.1984500103e-02, 1.3637083583e-02, 1.2617121637e-01, 7.1828655899e-02, 5.4039794207e-01, 1.0642088205e-01, 1.0]);
    let inv_a = div(b, Imm(1.0), a);
    let t = mul(b, inv_a, inv_a);
    let r_near = horner(b, t, &[-9.8143291473e+00, -8.1287437439e+01, -1.8460508728e+02, -1.6239666748e+02, -6.2375331879e+01, -1.0558626175e+01, -6.9385856390e-01, -9.8649440333e-03]);
    let s_near = horner(b, t, &[-6.0424413532e-02, 6.5702495575e+00, 1.0863500214e+02, 4.2900814819e+02, 6.4538726807e+02, 4.3456588745e+02, 1.3765776062e+02, 1.9651271820e+01, 1.0]);
    let r_far = horner(b, t, &[-4.8351919556e+02, -1.0250950928e+03, -6.3756646729e+02, -1.6063638306e+02, -1.7757955551e+01, -7.9928326607e-01, -9.8649431020e-03]);
    let s_far = horner(b, t, &[-2.2440952301e+01, 4.7452853394e+02, 2.5530502930e+03, 3.1998581543e+03, 1.5367296143e+03, 3.2579251099e+02, 3.0338060379e+01, 1.0]);
    let near = b.setp("lt.f32", a, Imm(f32::from_bits(0x4036_db6d)));
    let small = b.setp("lt.f32", a, Imm(0.84375));
    let head = b.setp("lt.f32", a, Imm(1.25));
    let r_tail = sel(b, r_near, r_far, near);
    let s_tail = sel(b, s_near, s_far, near);
    let pn = sel(b, p_small, p_mid, small);
    let qn = sel(b, q_small, q_mid, small);
    let num = sel(b, pn, r_tail, head);
    let den = sel(b, qn, s_tail, head);
    let q = div(b, num, den);
    let hs = fma(b, q, a, a);
    let hm = add(b, q, Imm(8.4506291151e-01));
    let hv = sel(b, hs, hm, small);
    let e = sub(b, q, z);
    let e = sub(b, e, Imm(0.5625));
    let e = exp32(b, e);
    let e = mul(b, e, inv_a);
    let tail = sub(b, Imm(1.0), e);
    let y = sel(b, hv, tail, head);
    let yb = bits(b, y);
    let xb = bits(b, x);
    let sign = b.op2("and.b32", Class::R, xb, i32::MIN);
    let yb = b.op2("or.b32", Class::R, yb, sign);
    from_bits(b, yb)
}

/// `(σ(x), e^(−|x|))`, burn-flex's overflow-free sigmoid.
pub fn sigmoid(b: &mut Kb, x: Reg) -> Reg {
    let a = b.op1("abs.f32", Class::F, x);
    let na = b.op1("neg.f32", Class::F, a);
    let e = exp32(b, na);
    let d = add(b, Imm(1.0), e);
    let s = div(b, Imm(1.0), d);
    let es = mul(b, e, s);
    let pos = b.setp("ge.f32", x, Imm(0.0));
    sel(b, s, es, pos)
}

/// Φ(x) = ½(1 + erf(x/√2)).
pub fn phi(b: &mut Kb, x: Reg) -> Reg {
    let u = mul(b, x, Imm(std::f64::consts::FRAC_1_SQRT_2 as f32));
    let e = erf32(b, u);
    let s = add(b, Imm(1.0), e);
    mul(b, Imm(0.5), s)
}

/// ln of a positive normal f32: x = 2^e·m with m in [√½, √2), ln m = 2·atanh(s), s = (m−1)/(m+1),
/// a 12-term series in f64 (|s| ≤ 0.172, error below 1e-17), rounded once to f32.
pub fn ln32(b: &mut Kb, x: Reg) -> Reg {
    let xd = b.op1("cvt.f64.f32", Class::Fd, x);
    let xb = b.op1("mov.b64", Class::Rd, xd);
    let hi = b.op2("shr.u64", Class::Rd, xb, 52);
    let e = b.op1("cvt.u32.u64", Class::R, hi);
    let e = b.op2("sub.s32", Class::R, e, 1023);
    let mb = b.op2("and.b64", Class::Rd, xb, 0x000F_FFFF_FFFF_FFFFu64);
    let mb = b.op2("or.b64", Class::Rd, mb, 0x3FF0_0000_0000_0000u64);
    let m = b.op1("mov.b64", Class::Fd, mb);
    let big = b.setp("gt.f64", m, F64(std::f64::consts::SQRT_2));
    let mh = b.op2("mul.rn.f64", Class::Fd, m, F64(0.5));
    let m = b.op3("selp.f64", Class::Fd, mh, m, big);
    let e1 = b.op2("add.s32", Class::R, e, 1);
    let e = b.op3("selp.b32", Class::R, e1, e, big);
    let num = b.op2("sub.rn.f64", Class::Fd, m, F64(1.0));
    let den = b.op2("add.rn.f64", Class::Fd, m, F64(1.0));
    let s = b.op2("div.rn.f64", Class::Fd, num, den);
    let s2 = b.op2("mul.rn.f64", Class::Fd, s, s);
    let mut p = b.op1("mov.f64", Class::Fd, F64(1.0 / 23.0));
    for k in (0..11).rev() {
        p = b.op3("fma.rn.f64", Class::Fd, p, s2, F64(1.0 / (2 * k + 1) as f64));
    }
    let s2x = b.op2("add.rn.f64", Class::Fd, s, s);
    let lm = b.op2("mul.rn.f64", Class::Fd, s2x, p);
    let ed = b.op1("cvt.rn.f64.s32", Class::Fd, e);
    let lo = b.op3("fma.rn.f64", Class::Fd, ed, F64(LN2_LO), lm);
    let r = b.op3("fma.rn.f64", Class::Fd, ed, F64(LN2_HI), lo);
    b.op1("cvt.rn.f32.f64", Class::F, r)
}

const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

/// SplitMix64's finaliser on a 64-bit register (signed-typed ops: the constants are negative as i64,
/// and the low 64 bits of add and mul.lo do not depend on signedness).
pub fn splitmix(b: &mut Kb, x: Reg) -> Reg {
    let k = |v: u64| v as i64;
    let x = b.op2("add.s64", Class::Rd, x, k(0x9E37_79B9_7F4A_7C15));
    let mut x = x;
    for (sh, m) in [(30, 0xBF58_476D_1CE4_E5B9u64), (27, 0x94D0_49BB_1331_11EB)] {
        let s = b.op2("shr.u64", Class::Rd, x, sh);
        let y = b.op2("xor.b64", Class::Rd, x, s);
        x = b.op2("mul.lo.s64", Class::Rd, y, k(m));
    }
    let s = b.op2("shr.u64", Class::Rd, x, 31);
    b.op2("xor.b64", Class::Rd, x, s)
}

/// The host half of `hash4(seed, site, row, col/4)`: splitmix(splitmix(seed) ^ site).
pub fn drop_key(seed: u64, site: u64) -> u64 {
    qv_nn::rng::splitmix64(qv_nn::rng::splitmix64(seed) ^ site)
}

/// qv-nn's dropout keep test for (row, col) given the host key: 16 bits of the hash ≥ threshold.
pub fn keep(b: &mut Kb, key: Reg, row: Reg, col: Reg, threshold: Reg) -> Reg {
    let r = b.op1("cvt.u64.u32", Class::Rd, row);
    let h = b.op2("xor.b64", Class::Rd, key, r);
    let h = splitmix(b, h);
    let c4 = b.u32("shr.b32", col, 2);
    let c = b.op1("cvt.u64.u32", Class::Rd, c4);
    let h = b.op2("xor.b64", Class::Rd, h, c);
    let h = splitmix(b, h);
    let lane = b.u32("and.b32", col, 3);
    let sh = b.u32("shl.b32", lane, 4);
    let f = b.op2("shr.u64", Class::Rd, h, sh);
    let f = b.op1("cvt.u32.u64", Class::R, f);
    let f = b.u32("and.b32", f, 0xFFFF);
    b.setp("ge.u32", f, threshold)
}
