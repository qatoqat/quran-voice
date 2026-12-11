//! The whole network and one training step on the device against qv-nn, for the tests (a tiny
//! config on the interpreter) and `qv-nn-gpu` on Kaggle (G-B and the step fixture).
//!
//! Bitwise comparisons hand qv-nn the device's log-probs before its backward (`State::lp` is
//! public): log-softmax's ln is the one op that is not bit-exact (see `validate_ops`), and with it
//! aligned every other forward value, gradient, norm and AdamW update must match exactly on SIMT.

use crate::error::Result;
use crate::exec::Exec;
use crate::gemm::Path;
use crate::net::Model;
use crate::train::Trainer;
use crate::validate_ops::{Report, Tol, compare, randn};
use qv_nn::model::loss::ctc_loss;
use qv_nn::model::{Batch, Config, Drop, Item, MaskCfg, Net, State};
use qv_nn::ops::unet::Up;
use qv_nn::{AdamW, AdamWConfig, Checkpoint, Cx, ParamSet, Pool, Seg};

#[cfg(test)]
mod tests;

/// A small network with every part of G-B's (two blocks at 40 ms, one at 80 ms).
pub fn tiny(mask: MaskCfg, up: Up) -> Config {
    Config { classes: 7, n_mels: 16, d: 16, heads: 2, ff: 32, kernel: 5, n_outer: 1, n_inner: 1, channels: 4, dropout: 0.1, mask, up, rope_f32: true }
}

/// Random weights of `cfg` (qv-nn's `init_random`).
pub fn weights(cfg: &Config, seed: u64) -> ParamSet {
    let (mut ps, _) = qv_nn::model::layout(cfg);
    qv_nn::model::layout::init_random(&mut ps, seed);
    ps
}

/// Two items, one strict with a pause frame asked blank, one free-edged after a context prefix.
pub fn tiny_batch(n_mels: usize, classes: usize) -> Batch {
    let a = Item { rows: 60, targets: vec![1, 3, 3], loss_from: 0, free: false, clips: vec![(0..12, 3)], blank: std::iter::once(12..14).collect() };
    let unit = (classes - 1) as u8;
    let b = Item { rows: 31, targets: vec![2, unit], loss_from: 1, free: true, clips: vec![(1..7, 2)], blank: vec![] };
    Batch { n_mels, feats: randn(91 * n_mels, 1.0, 77), items: vec![a, b] }
}

/// Per-tensor comparison of two arenas of `ps`'s layout.
fn tensors(what: &str, ps: &ParamSet, got: &[f32], want: &[f32], tol: Tol) -> Vec<Report> {
    ps.specs.iter().map(|s| compare(&format!("{what} {}", s.name), &got[s.offset..][..s.len], &want[s.offset..][..s.len], tol)).collect()
}

/// The forward's log-probs and every gradient against qv-nn's `Net`, from dL/d(log-prob) `dlp`.
#[allow(clippy::too_many_arguments)]
pub fn net_parity(e: &dyn Exec, cx: &Cx, path: Path, cfg: Config, ps: &ParamSet, x: &[f32], segs: &[Seg], drop: Drop, dlp_scale: f32) -> Result<Vec<Report>> {
    let (net, _) = Net::new(cfg);
    let mut st = State::default();
    net.forward(cx, &ps.data, x, segs, drop, &mut st);
    let mut m = Model::new(e, cfg, &ps.data, path, None)?;
    m.forward(x, segs, drop)?;
    let lp = m.lp()?;
    let mut out = vec![compare("log-probs", &lp, &st.lp, if path == Path::Simt { Tol::Rel(1e-6) } else { Tol::Rel(5e-2) })];
    let dlp = randn(lp.len(), dlp_scale, 99);
    st.lp = lp;
    let mut g = ps.zeros_like();
    net.backward(cx, &ps.data, &mut g, x, segs, drop, &mut st, &dlp);
    m.o.fill(m.g, 0.0)?;
    m.backward(&dlp)?;
    let got = crate::dev::read(e, m.g)?;
    out.extend(tensors("grad", ps, &got, &g, if path == Path::Simt { Tol::Exact } else { Tol::RelL2(3e-2) }));
    Ok(out)
}

/// One `Trainer::step` on the device against qv-nn's own pieces on the same log-probs: the loss,
/// aligned count, gradients, norms and weights after AdamW, all exact on SIMT.
#[allow(clippy::too_many_arguments)]
pub fn step_parity(e: &dyn Exec, cx: &Cx, cfg: Config, ps: &ParamSet, b: &Batch, lr: f32, pause_w: f64, drop: Drop) -> Result<Vec<Report>> {
    let mut tr = Trainer::new(e, cfg, ps.clone(), AdamWConfig::default(), pause_w, Path::Simt, None)?;
    let got = tr.step(cx, b, lr, drop)?;
    let lp = tr.m.lp()?;
    let (net, _) = Net::new(cfg);
    let mut st = State::default();
    let segs = b.segs();
    net.forward(cx, &ps.data, &b.feats, &segs, drop, &mut st);
    st.lp = lp;
    let mut dlp = vec![0f32; st.lp.len()];
    let want = ctc_loss(cx, &st.lp, cfg.classes, &st.segs, &b.items, pause_w, Some(&mut dlp));
    let mut g = ps.zeros_like();
    net.backward(cx, &ps.data, &mut g, &b.feats, &segs, drop, &mut st, &dlp);
    let mut p = ps.clone();
    let mut opt = AdamW::new(AdamWConfig::default(), &p);
    let norms = opt.step(&mut p, &g, lr, None);
    let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let mut out = vec![
        compare("loss", &f(&[got.loss.loss]), &f(&[want.loss]), Tol::Exact),
        compare("aligned, heard", &[got.loss.aligned as f32, got.loss.heard[0] as f32, got.loss.heard[1] as f32], &[want.aligned as f32, want.heard[0] as f32, want.heard[1] as f32], Tol::Exact),
        compare("norms", &f(&got.norms), &f(&norms), Tol::Exact),
    ];
    out.extend(tensors("grad", ps, &tr.grads()?, &g, Tol::Exact));
    out.extend(tensors("after", ps, &tr.weights()?, &p.data, Tol::Exact));
    Ok(out)
}

/// The same step against qv-nn's `Trainer` end to end (its own forward, so its log-probs): loss
/// rel 1e-6, gradients, norms and first moments rel-L2 1e-4 per tensor (second moments 2e-4), the
/// update (after − before)/lr rel-L2 1e-4, for fp32; 1e-2 (2e-2) and `sign_agreement` of the
/// update for fp16, whose first step g/(|g| + eps) amplifies fp16 noise in small gradients.
/// Norms and moments come from the device, so the loss scale's 1/S in adam_sumsq and adam_update
/// is checked directly (without it they are off by S).
#[allow(clippy::too_many_arguments)]
pub fn trainer_parity(e: &dyn Exec, pool: Option<&Pool>, path: Path, cfg: Config, ps: &ParamSet, b: &Batch, lr: f32, pause_w: f64) -> Result<Vec<Report>> {
    let cx = Cx::new(pool);
    let mut tr = Trainer::new(e, cfg, ps.clone(), AdamWConfig::default(), pause_w, path, None)?;
    let got = tr.step(&cx, b, lr, Drop::OFF)?;
    let (net, _) = Net::new(cfg);
    let mut cpu = qv_nn::model::train::Trainer::new(net, ps.clone(), AdamWConfig::default(), pause_w);
    let want = cpu.step(&cx, pool, b, lr, Drop::OFF);
    let fp32 = path == Path::Simt;
    let (r1, r2, ru) = if fp32 { (1e-4, 2e-4, 1e-4) } else { (1e-2, 2e-2, 0.2) };
    let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let mut out = vec![
        compare("loss", &f(&[got.loss.loss]), &f(&[want.loss.loss]), Tol::Rel(if fp32 { 1e-6 } else { 1e-2 })),
        compare("norms", &f(&got.norms), &f(&want.norms), Tol::RelL2(r1)),
    ];
    out.extend(tensors("grad", ps, &tr.grads()?, &cpu.grads, Tol::RelL2(r1)));
    let (mut gk, mut ck) = (Checkpoint::default(), Checkpoint::default());
    tr.save(&mut gk)?;
    cpu.save(&mut ck);
    let io = |e: std::io::Error| crate::Error::Invalid(e.to_string());
    for (pre, r) in [("adam.m/", r1), ("adam.v/", r2)] {
        let (mut a, mut b) = (ps.zeros_like(), ps.zeros_like());
        ps.import(&mut a, pre, &gk).map_err(io)?;
        ps.import(&mut b, pre, &ck).map_err(io)?;
        out.extend(tensors(pre, ps, &a, &b, Tol::RelL2(r)));
    }
    let delta = |v: &[f32]| v.iter().zip(ps.data.iter()).map(|(&x, &p)| (x - p) / lr).collect::<Vec<_>>();
    let (ug, uw) = (delta(&tr.weights()?), delta(&cpu.params.data));
    if fp32 {
        out.extend(tensors("update/lr", ps, &ug, &uw, Tol::RelL2(ru)));
    } else {
        out.extend(sign_agreement(ps, &tr.grads()?, &cpu.grads, &ug, &uw));
    }
    Ok(out)
}

/// One distillation step (CTC + KD toward a teacher's log-probs) on the device against qv-nn's
/// `Trainer::step_kd` on the same batch and teacher: loss and KD rel 1e-6 (fp32) or 1e-2 (fp16),
/// gradients and norms rel-L2 1e-4 or 1e-2, and the teacher's own device forward against qv-nn's.
#[allow(clippy::too_many_arguments)]
pub fn kd_parity(e: &dyn Exec, path: Path, cfg: Config, ps: &ParamSet, tcfg: Config, tps: &ParamSet, b: &Batch, kd: qv_nn::model::loss::Kd) -> Result<Vec<Report>> {
    let cx = Cx::serial();
    let (tnet, _) = Net::new(tcfg);
    let mut teacher = qv_nn::model::train::Teacher::new(tnet, tps.clone());
    let tlp = teacher.run(&cx, b).to_vec();
    let mut tm = Model::new(e, tcfg, &tps.data, path, None)?;
    tm.forward(&b.feats, &b.segs(), Drop::OFF)?;
    let fp32 = path == Path::Simt;
    let mut out = vec![compare("teacher log-probs", &tm.lp()?, &tlp, if fp32 { Tol::Rel(1e-6) } else { Tol::Rel(5e-2) })];
    let mut tr = Trainer::new(e, cfg, ps.clone(), AdamWConfig::default(), 1.0, path, None)?;
    tr.kd = Some(kd);
    let got = tr.step_kd(&cx, &[(b, Drop::OFF)], &[&tlp], 1e-3)?;
    let (net, _) = Net::new(cfg);
    let mut cpu = qv_nn::model::train::Trainer::new(net, ps.clone(), AdamWConfig::default(), 1.0);
    cpu.kd = Some(kd);
    let want = cpu.step_kd(&cx, None, &[(b, Drop::OFF)], &[&tlp], 1e-3);
    let r = if fp32 { 1e-4 } else { 1e-2 };
    let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    out.push(compare("kd loss", &f(&[got.loss.loss, got.loss.kd]), &f(&[want.loss.loss, want.loss.kd]), Tol::Rel(if fp32 { 1e-6 } else { 1e-2 })));
    out.push(compare("kd norms", &f(&got.norms), &f(&want.norms), Tol::RelL2(r)));
    out.extend(tensors("kd grad", ps, &tr.grads()?, &cpu.grads, Tol::RelL2(r)));
    if !(got.loss.kd > 0.0 && got.loss.kd.is_finite()) {
        out.push(Report { name: format!("kd term {} > 0", got.loss.kd), ok: false, err: 1.0, tol: Tol::Exact });
    }
    Ok(out)
}

/// AdamW's first step moves each weight by about −lr·sign(g) (g/(|g| + eps), plus a small decay),
/// so a gradient element whose size is within the fp16 noise flips its update by ±lr: a relative
/// error of the update says nothing. The test: per tensor, the noise σ = rms(g_got − g_want) (the
/// rel-L2 bar keeps it ≤ 1e-2 of the gradient's rms); elements with |g_want| > 4σ are significant
/// (Gaussian noise crosses 4σ with probability 3e-5), and their updates must agree in sign at
/// 99.9% or more. A tensor none of whose elements is significant has a gradient that is all noise
/// at this precision (`near-zero`) and is reported, not tested. `err` is the disagreeing share.
pub fn sign_agreement(ps: &ParamSet, g: &[f32], gw: &[f32], u: &[f32], uw: &[f32]) -> Vec<Report> {
    ps.specs
        .iter()
        .map(|s| {
            let r = s.offset..s.offset + s.len;
            let n2: f64 = g[r.clone()].iter().zip(&gw[r.clone()]).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
            let sigma = (n2 / s.len.max(1) as f64).sqrt();
            let sig: Vec<usize> = r.filter(|&i| (gw[i] as f64).abs() > 4.0 * sigma).collect();
            let bad = sig.iter().filter(|&&i| (u[i] > 0.0) != (uw[i] > 0.0)).count();
            let err = bad as f64 / sig.len().max(1) as f64;
            let name = if sig.is_empty() { format!("sign near-zero {}", s.name) } else { format!("sign {}", s.name) };
            Report { name, ok: err <= 1e-3, err, tol: Tol::Rel(1e-3) }
        })
        .collect()
}

/// (passed, total, worst) over reports whose names start with `prefix`.
pub fn summary<'a>(r: &'a [Report], prefix: &str) -> (usize, usize, Option<&'a Report>) {
    let v: Vec<&Report> = r.iter().filter(|x| x.name.starts_with(prefix)).collect();
    let worst = v.iter().copied().max_by(|a, b| a.err.total_cmp(&b.err));
    (v.iter().filter(|x| x.ok).count(), v.len(), worst)
}
