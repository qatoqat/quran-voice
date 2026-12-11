//! The model's GEMMs. Each takes the path `Prec` gives its name (`Ops::named`) and role; on the
//! tensor-core path the operands the policy scales get their amax computed on the device first, so
//! the kernel stages them times a power of two. With taps on, each tensor-core GEMM also runs
//! alone on both paths into scratch, and the two products are compared.

use super::{Ops, u};
use crate::dev::{self, T};
use crate::error::Result;
use crate::gemm::{DMat, Gemm, Path, Scales, Split, split_bytes};
use crate::kern::amax;
use crate::prec::Role;
use qv_nn::Dims;

const SLOTS: usize = 256;

/// One GEMM's own error: the tensor-core product against SIMT on the same operands.
#[derive(Clone, Debug)]
pub struct GemmTap {
    pub name: String,
    pub role: Role,
    pub dims: Dims,
    pub rel_l2: f64,
    /// max |Δ| / max |SIMT|.
    pub max_rel: f64,
    /// Per operand: amax, and the shares of its nonzero elements that are fp16 subnormal or
    /// rounded to zero once staged (times the scale the kernel used).
    pub amax: [f32; 2],
    pub sub: [f64; 2],
    pub zero: [f64; 2],
}

#[derive(Default)]
pub struct Taps {
    pub gemms: Vec<GemmTap>,
    pub tensors: Vec<(String, Vec<f32>)>,
}

fn span(x: &DMat) -> T {
    T { ptr: x.ptr, len: x.bytes / 4 }
}

/// (amax, subnormal share, zero share) of `x` staged with `scale`.
fn operand_stats(x: &[f32], scale: f32) -> (f32, f64, f64) {
    let (mut nz, mut sub, mut zero) = (0usize, 0usize, 0usize);
    for &v in x.iter().filter(|v| **v != 0.0) {
        let a = (v * scale).abs();
        nz += 1;
        sub += (a < 2f32.powi(-14)) as usize;
        zero += (a <= 2f32.powi(-25)) as usize;
    }
    let f = |c: usize| c as f64 / nz.max(1) as f64;
    (f32::from_bits(amax::amax_ref(x)), f(sub), f(zero))
}

impl Ops<'_> {
    /// Names the GEMMs that follow (their weight's name without `.weight`).
    pub fn named(&self, name: &str) {
        *self.tag.borrow_mut() = name.to_string();
    }

    /// With taps on, keeps a host copy of `t` under `name`.
    pub fn tap(&self, name: &str, t: T) -> Result<()> {
        if self.taps.borrow().is_some() {
            let v = dev::read(self.e, t)?;
            self.taps.borrow_mut().as_mut().unwrap().tensors.push((name.to_string(), v));
        }
        Ok(())
    }

    /// A fresh device word holding amax |x| (f32 bits).
    pub fn amax(&self, x: T) -> Result<u64> {
        let slots = self.scratch.get("amax.slots", SLOTS)?;
        let i = self.slot.get();
        self.slot.set((i + 1) % SLOTS);
        if i == 0 {
            self.fill(slots, 0.0)?;
        }
        let s = slots.at(i, 1);
        self.launch("amax", amax::grid(x.len), &[u(x.len), x.arg(), s.arg()])?;
        Ok(s.ptr)
    }

    fn scales(&self, path: Path, role: Role, ab: [&DMat; 2], grads: [bool; 2]) -> Result<Scales> {
        let mut s = Scales::default();
        if path != Path::Simt {
            for (i, x) in ab.into_iter().enumerate() {
                if (role == Role::Fwd && self.prec.scale_fwd) || (grads[i] && self.prec.scale_bwd) {
                    let t = span(x);
                    let slot = match self.memo.get() {
                        Some((p, n, slot)) if grads[i] && (p, n) == (t.ptr, t.len) => slot,
                        _ => self.amax(t)?,
                    };
                    if grads[i] {
                        self.memo.set(Some((t.ptr, t.len, slot)));
                    }
                    if i == 0 { s.amax_a = slot } else { s.amax_b = slot }
                }
            }
        }
        Ok(s)
    }

    fn tap_gemm(&self, path: Path, role: Role, d: Dims, a: DMat, b: DMat, s: Scales) -> Result<()> {
        let n = d.m * d.n;
        let (tc, rf) = (self.scratch.get("tap.tc", n)?, self.scratch.get("tap.ref", n)?);
        Gemm { e: self.e, path, scales: s }.gemm(d, a, b, tc.n(d.n), false)?;
        Gemm::new(self.e, Path::Simt).gemm(d, a, b, rf.n(d.n), false)?;
        let (x, y) = (dev::read(self.e, tc)?, dev::read(self.e, rf)?);
        let (mut e2, mut r2, mut emax, mut rmax) = (0f64, 0f64, 0f64, 0f64);
        for (&p, &q) in x.iter().zip(&y) {
            let dd = (p as f64 - q as f64).abs();
            (e2, r2) = (e2 + dd * dd, r2 + (q as f64).powi(2));
            (emax, rmax) = (emax.max(dd), rmax.max((q as f64).abs()));
        }
        let mut st = [(0f32, 0f64, 0f64); 2];
        for (i, (x, slot)) in [(a, s.amax_a), (b, s.amax_b)].into_iter().enumerate() {
            let v = dev::read(self.e, span(&x))?;
            let sc = if slot != 0 { amax::scale_of(amax::amax_ref(&v)) } else { 1.0 };
            st[i] = operand_stats(&v, sc);
        }
        let name = self.tag.borrow().clone();
        let t = GemmTap { name, role, dims: d, rel_l2: (e2 / r2.max(1e-300)).sqrt(), max_rel: emax / rmax.max(1e-300), amax: [st[0].0, st[1].0], sub: [st[0].1, st[1].1], zero: [st[0].2, st[1].2] };
        self.taps.borrow_mut().as_mut().unwrap().gemms.push(t);
        Ok(())
    }

    /// C (+)= op(A)·op(B) as GEMM `role` of the current name; `grads` marks gradient operands.
    /// Weight gradients split k when configured.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mm(&self, role: Role, d: Dims, a: DMat, b: DMat, c: DMat, acc: bool, grads: [bool; 2]) -> Result<()> {
        self.mm_bias(role, d, a, b, c, acc, grads, None)
    }

    /// `mm` with an optional bias epilogue (C = op(A)·op(B) + bias; not with `acc` or split-K).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mm_bias(&self, role: Role, d: Dims, a: DMat, b: DMat, c: DMat, acc: bool, grads: [bool; 2], bias: Option<T>) -> Result<()> {
        let path = self.prec.path(&self.tag.borrow(), role);
        let scales = self.scales(path, role, [&a, &b], grads)?;
        if path != Path::Simt && self.taps.borrow().is_some() {
            self.tap_gemm(path, role, d, a, b, scales)?;
        }
        let g = Gemm { e: self.e, path, scales };
        match self.split {
            Some(slice) if role == Role::Dw && d.k > slice => {
                let ws = self.scratch.get("split.ws", split_bytes(d, slice) / 4)?;
                g.gemm_split(d, a, b, c, acc, Split { slice, ws: ws.n(d.n) })
            }
            _ => match bias {
                Some(bv) => {
                    assert!(!acc && bv.len >= d.n, "bias epilogue overwrites C with n biases");
                    g.gemm_bias(d, a, b, c, bv.ptr)
                }
                None => g.gemm(d, a, b, c, acc),
            },
        }
    }

    /// `y = x·W + b` with x rows×k, W k×n (`head`: the GEMM is named `head`).
    pub fn linear_fwd(&self, x: T, k: usize, w: T, b: T, y: T, head: bool) -> Result<()> {
        if head {
            self.named("head");
        }
        let (n, m) = (w.len / k, x.len / k);
        self.mm_bias(Role::Fwd, Dims { m, n, k }, x.n(k), w.n(n), y.n(n), false, [false; 2], Some(b))
    }

    /// Adds dW, db and (with `dx`) dX.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bwd(&self, x: T, k: usize, w: T, dy: T, dx: Option<T>, dw: T, db: T, head: bool) -> Result<()> {
        self.linear_bwd_to(x, k, w, dy, dx.map(|t| (t, true)), dw, db, head)
    }

    /// `linear_bwd` with dX added into (`true`) or written over (`false`, as into zeros) `dx`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bwd_to(&self, x: T, k: usize, w: T, dy: T, dx: Option<(T, bool)>, dw: T, db: T, head: bool) -> Result<()> {
        self.memo.set(None);
        if head {
            self.named("head");
        }
        let (n, m) = (w.len / k, x.len / k);
        if let Some((dx, acc)) = dx {
            self.mm(Role::Dx, Dims { m, n: k, k: n }, dy.n(n), w.t(n), dx.n(k), acc, [true, false])?;
        }
        self.mm(Role::Dw, Dims { m: k, n, k: m }, x.t(k), dy.n(n), dw.n(n), true, [false, true])?;
        self.col_sum(dy, n, db)
    }
}
