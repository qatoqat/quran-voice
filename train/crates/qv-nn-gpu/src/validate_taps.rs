//! Layer taps for the tensor-core path's accuracy. A run of some policy is set against the SIMT
//! path on the same input (bitwise qv-nn's f32 arithmetic, docs/latency/gpu-kaggle-2.md): every
//! saved activation of the forward, every block's input gradient and every parameter gradient of
//! the backward; and each tensor-core GEMM against SIMT on its own operands (`GemmTap`).

use crate::error::Result;
use crate::exec::Exec;
use crate::net::Model;
use crate::op::{GemmTap, Taps};
use crate::prec::Prec;
use crate::train::Trainer;
use qv_nn::model::{Batch, Config, Drop};
use qv_nn::{AdamWConfig, Cx, ParamSet, Seg};

#[derive(Clone, Debug)]
pub struct Diff {
    pub name: String,
    pub rel_l2: f64,
    /// max |Δ| / max |reference|.
    pub max_rel: f64,
}

pub fn diff(name: &str, got: &[f32], want: &[f32]) -> Diff {
    let (mut e2, mut r2, mut emax, mut rmax) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g as f64 - w as f64).abs();
        let d = if d.is_nan() { f64::INFINITY } else { d };
        (e2, r2, emax, rmax) = (e2 + d * d, r2 + (w as f64).powi(2), emax.max(d), rmax.max((w as f64).abs()));
    }
    Diff { name: name.to_string(), rel_l2: (e2 / r2.max(1e-300)).sqrt(), max_rel: emax / rmax.max(1e-300) }
}

/// Log-prob error statistics against a reference.
#[derive(Clone, Copy, Debug)]
pub struct LpStats {
    pub max: f64,
    /// max |Δ| where either lp > −5.
    pub near: f64,
    /// rms and 99.9th percentile of |Δ| where either lp > −5.
    pub rms: f64,
    pub p999: f64,
    /// Share of frames whose argmax agrees.
    pub agree: f64,
}

impl std::fmt::Display for LpStats {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "max |Δ| {:.2e}, where lp > −5 {:.2e} (rms {:.2e}, p99.9 {:.2e}), argmax {:.5}", self.max, self.near, self.rms, self.p999, self.agree)
    }
}

pub fn lp_stats(a: &[f32], b: &[f32], c: usize) -> LpStats {
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max);
    let mut near: Vec<f64> = a.iter().zip(b).filter(|(x, y)| x.max(**y) > -5.0).map(|(x, y)| (x - y).abs() as f64).collect();
    near.sort_by(f64::total_cmp);
    let rms = (near.iter().map(|d| d * d).sum::<f64>() / near.len().max(1) as f64).sqrt();
    let p999 = near.get((near.len() as f64 * 0.999) as usize).or(near.last()).copied().unwrap_or(0.0);
    let arg = |r: &[f32]| r.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).map(|p| p.0);
    let same = a.chunks(c).zip(b.chunks(c)).filter(|(x, y)| arg(x) == arg(y)).count();
    LpStats { max, near: near.last().copied().unwrap_or(0.0), rms, p999, agree: same as f64 / (a.len() / c).max(1) as f64 }
}

const FIELDS: &[&str] = &[
    "f1.n.y", "f1.h", "f1.s", "x1", "an.y", "qkv", "att.q", "att.k", "att.p", "ctx", "x2", "cn.y", "u", "g", "c", "dn.y", "s", "x3", "f2.n.y", "f2.h", "f2.s", "x4", "fin.y",
];
const FRONT: &[&str] = &["front.c1", "front.g1", "front.c2", "front.g2", "front.p", "front.n.y"];

/// Forward order of the saved activations a forward of `cfg` keeps.
pub fn act_names(cfg: &Config) -> Vec<String> {
    let mut v: Vec<String> = FRONT.iter().map(|s| s.to_string()).collect();
    for i in 0..cfg.blocks() {
        if i == cfg.n_outer {
            v.push("pooled".into());
        }
        if i == cfg.n_outer + cfg.n_inner {
            v.extend(["up", "cat", "merged"].map(String::from));
        }
        v.extend(FIELDS.iter().map(|f| format!("b{i}.{f}")));
    }
    v.extend(["z", "lp"].map(String::from));
    v
}

/// Every saved activation of `m`'s last forward against `r`'s.
pub fn acts(r: &Model, m: &Model) -> Result<Vec<Diff>> {
    let (rs, ms) = (r.st.spans(), m.st.spans());
    let find = |v: &[(String, crate::dev::T)], n: &str| v.iter().find(|x| x.0 == n).map(|x| x.1);
    let mut out = vec![];
    for name in act_names(&r.cfg) {
        if let (Some(a), Some(b)) = (find(&ms, &name), find(&rs, &name)) {
            let e = r.exec();
            out.push(diff(&name, &crate::dev::read(e, a)?, &crate::dev::read(e, b)?));
        }
    }
    Ok(out)
}

/// The forward of `prec` against SIMT: activations, its GEMM taps, and the log-prob stats.
pub fn forward(e: &dyn Exec, cfg: Config, ps: &ParamSet, x: &[f32], segs: &[Seg], prec: Prec) -> Result<(Vec<Diff>, Vec<GemmTap>, LpStats)> {
    let mut r = Model::with(e, cfg, &ps.data, Prec::simt(), None)?;
    r.forward(x, segs, Drop::OFF)?;
    let mut m = Model::with(e, cfg, &ps.data, prec, None)?;
    *m.o.taps.borrow_mut() = Some(Taps::default());
    m.forward(x, segs, Drop::OFF)?;
    let lp = lp_stats(&m.lp()?, &r.lp()?, cfg.classes);
    let a = acts(&r, &m)?;
    let taps = m.o.taps.borrow_mut().take().unwrap_or_default();
    Ok((a, taps.gemms, lp))
}

/// The SIMT forward's log-probs, for sweeps that compare many policies against one reference.
pub fn reference_lp(e: &dyn Exec, cfg: Config, ps: &ParamSet, x: &[f32], segs: &[Seg]) -> Result<Vec<f32>> {
    let mut r = Model::with(e, cfg, &ps.data, Prec::simt(), None)?;
    r.forward(x, segs, Drop::OFF)?;
    r.lp()
}

pub fn lp_of(e: &dyn Exec, cfg: Config, ps: &ParamSet, x: &[f32], segs: &[Seg], prec: Prec) -> Result<Vec<f32>> {
    let mut m = Model::with(e, cfg, &ps.data, prec, None)?;
    m.forward(x, segs, Drop::OFF)?;
    m.lp()
}

/// One forward, loss and backward per path with loss scale `scale` on the policy's side.
pub struct Bwd {
    /// Per parameter tensor.
    pub grads: Vec<Diff>,
    /// dL/d(input of block i), unscaled.
    pub blocks: Vec<Diff>,
    pub gemms: Vec<GemmTap>,
    pub loss: [f64; 2],
}

fn run_bwd(e: &dyn Exec, cx: &Cx, cfg: Config, ps: &ParamSet, b: &Batch, pause_w: f64, prec: Prec, scale: f32) -> Result<(Vec<f32>, Taps, f64)> {
    let mut tr = Trainer::with(e, cfg, ps.clone(), AdamWConfig::default(), pause_w, prec, None)?;
    tr.scale = scale;
    *tr.m.o.taps.borrow_mut() = Some(Taps::default());
    let loss = tr.loss(cx, b, Drop::OFF, true)?.loss;
    let mut taps = tr.m.o.taps.borrow_mut().take().unwrap_or_default();
    for (_, v) in &mut taps.tensors {
        v.iter_mut().for_each(|x| *x /= scale);
    }
    Ok((tr.grads()?, taps, loss))
}

pub fn backward(e: &dyn Exec, cx: &Cx, cfg: Config, ps: &ParamSet, b: &Batch, pause_w: f64, prec: Prec, scale: f32) -> Result<Bwd> {
    let (g0, t0, l0) = run_bwd(e, cx, cfg, ps, b, pause_w, Prec::simt(), 1.0)?;
    let (g1, t1, l1) = run_bwd(e, cx, cfg, ps, b, pause_w, prec, scale)?;
    let grads = ps.specs.iter().map(|s| diff(&s.name, &g1[s.offset..][..s.len], &g0[s.offset..][..s.len])).collect();
    let blocks = t1.tensors.iter().zip(&t0.tensors).map(|((n, a), (_, r))| diff(n, a, r)).collect();
    Ok(Bwd { grads, blocks, gemms: t1.gemms, loss: [l0, l1] })
}

#[cfg(test)]
mod tests;
