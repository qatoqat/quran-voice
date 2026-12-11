//! Per-tensor amax for the tensor-core GEMMs' operand scales: `slot` (f32 bits as a u32) becomes
//! max(slot, max |x| bits) over n elements, inf and NaN included (the GEMM then leaves the operand
//! unscaled). Integer max does not depend on order, so the word repeats bit for bit: a grid-stride
//! pass per thread, a shared-memory tree per CTA, one `red.global.max.u32` per CTA.

use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Guard, Kb, Kernel};

pub const BLOCK: u32 = 256;
/// CTAs of a launch at most (4 per T4 SM); the grid-stride loop covers the rest.
pub const MAX_CTAS: usize = 160;

pub fn emit() -> Kernel {
    let mut b = Kb::new("amax", BLOCK);
    let n = b.param(PTy::U32);
    let (x, slot) = (b.ptr(), b.ptr());
    let tid = b.sreg("%tid.x");
    let (cta, ncta) = (b.sreg("%ctaid.x"), b.sreg("%nctaid.x"));
    let i = b.op3("mad.lo.u32", Class::R, cta, BLOCK, tid);
    let gs = b.u32("mul.lo.u32", ncta, BLOCK);
    let m = b.op1("mov.u32", Class::R, 0);
    let (top, done) = (b.label(), b.label());
    b.place(top);
    let fin = b.setp("ge.u32", i, n);
    b.bra(Some(Guard(fin, false)), done);
    let p = b.index(x, i, 4);
    let v = b.op1("ld.global.b32", Class::R, format_args!("[{p}]"));
    let v = b.u32("and.b32", v, 0x7FFF_FFFF);
    b.to2("max.u32", m, m, v);
    b.to2("add.u32", i, i, gs);
    b.bra(None, top);
    b.place(done);
    let smem = b.smem(BLOCK * 4);
    let off = b.u32("shl.b32", tid, 2);
    let me = b.u32("add.u32", smem, off);
    b.emit(format_args!("st.shared.u32 [{me}], {m}"));
    b.bar();
    let mut w = BLOCK / 2;
    while w > 0 {
        let g = Some(Guard(b.setp("lt.u32", tid, w), false));
        let (u, v) = (b.reg(Class::R), b.reg(Class::R));
        b.pemit(g, format_args!("ld.shared.u32 {u}, [{me}]"));
        b.pemit(g, format_args!("ld.shared.u32 {v}, [{me}+{}]", w * 4));
        b.pemit(g, format_args!("max.u32 {u}, {u}, {v}"));
        b.pemit(g, format_args!("st.shared.u32 [{me}], {u}"));
        b.bar();
        w /= 2;
    }
    let first = b.setp("eq.u32", tid, 0);
    let t = b.op1("ld.shared.u32", Class::R, format_args!("[{smem}]"));
    b.pemit(Some(Guard(first, false)), format_args!("red.global.max.u32 [{slot}], {t}"));
    b.finish()
}

pub fn grid(n: usize) -> [u32; 3] {
    [n.div_ceil(BLOCK as usize).clamp(1, MAX_CTAS) as u32, 1, 1]
}

/// The host reference: max |x| as f32 bits.
pub fn amax_ref(x: &[f32]) -> u32 {
    x.iter().map(|v| v.to_bits() & 0x7FFF_FFFF).max().unwrap_or(0)
}

/// The power of two the tensor-core GEMM multiplies an operand of this amax by (as `dev_scale`).
pub fn scale_of(amax_bits: u32) -> f32 {
    if amax_bits == 0 || amax_bits >= 0x7F80_0000 {
        return 1.0;
    }
    let s = (127 + super::gemm_tc::AMAX_EXP - (amax_bits >> 23) as i32).clamp(-63, 63);
    f32::from_bits(((s + 127) as u32) << 23)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::{Buf, Exec};
    use crate::ptx::args::Arg;
    use crate::sim::Sim;

    #[test]
    fn amax_matches_the_host_and_folds_into_the_slot() {
        let sim = Sim::new(crate::Arch::Sm60).unwrap();
        let mut x: Vec<f32> = (0..70_001).map(|i| ((i * 7919 % 1000) as f32 - 500.0) * 1e-6).collect();
        x[54_321] = -3.75e-3;
        let (dx, slot) = (Buf::from_f32(&sim, &x).unwrap(), Buf::from_f32(&sim, &[f32::from_bits(5)]).unwrap());
        sim.launch("amax", grid(x.len()), &[Arg::U32(x.len() as u32), dx.arg(), slot.arg()]).unwrap();
        let got = slot.to_f32().unwrap()[0].to_bits();
        assert_eq!(got, amax_ref(&x));
        assert_eq!(f32::from_bits(got), 3.75e-3);
        assert_eq!(scale_of(got), 8_388_608.0, "3.75e-3 is in [2^-9, 2^-8): 2^(14+9)");
        assert_eq!(scale_of(0), 1.0);
        assert_eq!(scale_of(f32::NAN.to_bits()), 1.0);
        assert_eq!(scale_of(1e30f32.to_bits()), 2f32.powi(-63));
    }
}
