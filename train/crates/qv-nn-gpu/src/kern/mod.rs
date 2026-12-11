//! The kernels and the module they are JIT-compiled from: one PTX module per architecture, with
//! the tensor-core GEMMs only in sm_75's.

pub mod act;
pub mod adamw;
pub mod amax;
pub mod attn;
pub mod attn8;
mod attn8_bwd;
mod attn_bwd;
pub mod conv;
pub mod ctc;
mod ctc_loss;
pub mod ew;
pub mod f64m;
pub mod fused;
pub mod gemm_simt;
pub mod gemm_tc;
pub mod grid;
pub mod math;
pub mod norm;
pub mod plan;
#[cfg(test)]
mod ptxas;
pub mod reduce;
mod softmax;
pub mod stage;
#[cfg(test)]
mod tests;
pub mod unet;

use crate::ptx::build::{Class, Kb, Kernel, Reg};
use qv_nn::Op;
use stage::Head;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// P100 and up: fp32 SIMT kernels only.
    Sm60,
    /// T4 and up: adds the fp16 tensor-core GEMMs.
    Sm75,
}

impl Arch {
    pub fn target(self) -> &'static str {
        match self {
            Arch::Sm60 => "sm_60",
            Arch::Sm75 => "sm_75",
        }
    }

    pub fn from_cc(major: i32, minor: i32) -> Option<Arch> {
        match (major, minor) {
            (m, n) if m > 7 || (m == 7 && n >= 5) => Some(Arch::Sm75),
            (m, _) if m >= 6 => Some(Arch::Sm60),
            _ => None,
        }
    }

    pub fn has_mma(self) -> bool {
        self == Arch::Sm75
    }
}

pub const FORMS: [(Op, Op); 4] = [(Op::N, Op::N), (Op::N, Op::T), (Op::T, Op::N), (Op::T, Op::T)];

pub fn gemm_name(path: &str, ta: Op, tb: Op, vec: bool) -> String {
    let f = |o: Op| if o == Op::N { 'n' } else { 't' };
    format!("gemm_{path}_{}{}_{}", f(ta), f(tb), if vec { 'v' } else { 's' })
}

/// Every kernel of `arch`'s module.
pub fn all(arch: Arch) -> Vec<Kernel> {
    let mut v = vec![];
    for (ta, tb) in FORMS {
        for vec in [true, false] {
            v.push(gemm_simt::emit(ta, tb, vec));
            if arch.has_mma() {
                v.push(gemm_tc::emit(ta, tb, vec, false));
                v.push(gemm_tc::emit(ta, tb, vec, true));
            }
        }
    }
    v.extend(ew::all());
    v.extend(reduce::all());
    v.extend(act::all());
    v.extend(fused::all());
    v.extend(unet::all());
    v.extend(norm::all());
    v.extend(conv::all());
    v.extend(attn::all(DHS));
    v.extend(attn8::all(DHS));
    v.extend(adamw::all());
    v.extend(ctc::all());
    v.push(amax::emit());
    v
}

/// Head widths the attention kernels are emitted for (registers hold one head vector): G-B's 48
/// and the tests' 8.
pub const DHS: &[usize] = &[8, 48];

pub fn module(arch: Arch, kernels: &[Kernel]) -> String {
    let mut t = String::new();
    writeln!(t, "//\n// qv-nn-gpu kernels for {}\n//\n.version 7.0\n.target {}\n.address_size 64\n", arch.target(), arch.target()).unwrap();
    for k in kernels {
        t.push_str(&k.text);
        t.push('\n');
    }
    t
}

/// Output addressing for a thread owning outputs (row0 + dr, col0 + dc) over its slots: one row
/// pointer and bound per distinct dr, one column bound per distinct dc.
pub struct Out {
    rows: Vec<(u32, Reg, Reg)>,
    cols: Vec<(u32, Reg)>,
    slots: Vec<(u32, u32)>,
    beta: Reg,
    /// bias[col] per distinct column offset, when the kernel got a bias (else unused zeros).
    bias: Vec<(u32, Reg)>,
    pub has_bias: Reg,
}

impl Out {
    pub fn new(b: &mut Kb, h: &Head, row0: Reg, col0: Reg, slots: &[(u32, u32)]) -> Out {
        let mut drs: Vec<u32> = slots.iter().map(|s| s.0).collect();
        let mut dcs: Vec<u32> = slots.iter().map(|s| s.1).collect();
        drs.sort();
        drs.dedup();
        dcs.sort();
        dcs.dedup();
        let rows = drs
            .into_iter()
            .map(|dr| {
                let r = b.u32("add.u32", row0, dr);
                let ok = b.setp("lt.u32", r, h.m);
                let idx = b.op3("mad.lo.u32", Class::R, r, h.ldc, col0);
                (dr, b.index(h.c, idx, 4), ok)
            })
            .collect();
        let has_bias = b.setp("ne.u64", h.bias, 0);
        let mut bias = vec![];
        let cols = dcs
            .into_iter()
            .map(|dc| {
                let c = b.u32("add.u32", col0, dc);
                let ok = b.setp("lt.u32", c, h.n);
                let p = b.index(h.bias, c, 4);
                let v = b.f32(0.0);
                let g = b.and_p(ok, has_bias);
                b.pemit(Some(crate::ptx::build::Guard(g, false)), format_args!("ld.global.f32 {v}, [{p}]"));
                bias.push((dc, v));
                (dc, ok)
            })
            .collect();
        let beta = b.setp("ne.u32", h.beta, 0);
        Out { rows, cols, slots: slots.to_vec(), beta, bias, has_bias }
    }

    /// `y + bias[col]` for slot j when the kernel has a bias (qv-nn adds it after the product).
    pub fn add_bias(&self, b: &mut Kb, j: usize, y: Reg) {
        let dc = self.slots[j].1;
        let &(_, v) = self.bias.iter().find(|c| c.0 == dc).unwrap();
        b.pemit(Some(crate::ptx::build::Guard(self.has_bias, false)), format_args!("add.rn.f32 {y}, {y}, {v}"));
    }

    /// Slot j's address, in-range predicate, and in-range-and-beta predicate.
    pub fn slot(&self, b: &mut Kb, j: usize) -> (String, Reg, Reg) {
        let (dr, dc) = self.slots[j];
        let &(_, ptr, rok) = self.rows.iter().find(|r| r.0 == dr).unwrap();
        let &(_, cok) = self.cols.iter().find(|c| c.0 == dc).unwrap();
        let ok = b.and_p(rok, cok);
        let with_c = b.and_p(ok, self.beta);
        (format!("{ptr}+{}", dc * 4), ok, with_c)
    }
}
