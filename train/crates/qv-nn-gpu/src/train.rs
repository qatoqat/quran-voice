//! One training step on the device with qv-nn's `Trainer` API: forward, the train.rs loss, backward,
//! AdamW with per-tensor clipping. The CTC and its assembly run on the host through qv-nn's own
//! `model::loss::ctc_loss` (f64, as qv-nn; about 1 MB of log-probs each way per step); everything
//! else stays on the device. A dynamic power-of-two loss scale S multiplies dL/d(log-prob) before
//! the backward (f32 math is linear in it and exact, so the SIMT path is unaffected), and a step
//! whose gradients overflow is skipped and S halved; the fp16 range of each backward GEMM operand
//! is the per-tensor scales' job (`Prec::scale_bwd`), so S only guards the f32 side. Distillation
//! (`kd`, toward teacher log-probs each part brings) runs on the host on the downloaded log-probs
//! (qv-nn's `kd_loss`, about 0.6 MB each way per part) and is added to dL/d(log-prob) before S.

use crate::dev::{self, T};
use crate::error::{Result, invalid};
use crate::exec::Exec;
use crate::gemm::Path;
use crate::kern::adamw::UPDATE_BLOCK;
use crate::net::Model;
use crate::prec::Prec;
use crate::ptx::args::Arg;
use qv_nn::model::loss::{Kd, LossOut, ctc_loss, kd_loss};
use qv_nn::model::train::StepOut;
use qv_nn::model::{Batch, Config, Drop};
use qv_nn::ops::conv2d::Conv2d;
use qv_nn::{AdamWConfig, Checkpoint, Cx, ParamSet};
use std::io;
use std::time::Instant;

#[cfg(test)]
mod tests;

/// qv-nn's optimizer piece size (`optim::CHUNK`).
pub const PIECE: usize = 1 << 14;

pub struct Trainer<'e> {
    pub m: Model<'e>,
    /// The layout (names, shapes, offsets); `data` is not kept in sync with the device.
    pub params: ParamSet,
    pub opt: AdamWConfig,
    /// AdamW steps taken.
    pub t: u64,
    pub pause_w: f64,
    /// Loss scale (a power of two), doubled after `grow` clean steps; checkpointed with `skipped`.
    pub scale: f32,
    pub grow: usize,
    clean: usize,
    pub skipped: u64,
    mv: [T; 2],
    pieces: Vec<(usize, usize, usize)>,
    ranges: T,
    /// Seconds of the last forward + loss and backward.
    pub secs: [f64; 2],
    /// Seconds of the last step's host work inside `secs[0]`: lp download and CTC (zero with
    /// `ctc_dev`).
    pub host: [f64; 2],
    /// The loss on the device (`op::ctc`, f64 within 1e-9 of qv-nn's) rather than qv-nn's host
    /// `ctc_loss` (the exact mode); on by default on the tensor-core path.
    pub ctc_dev: bool,
    /// Distillation toward the teacher log-probs of `step_kd`'s parts.
    pub kd: Option<Kd>,
}

impl<'e> Trainer<'e> {
    pub fn new(e: &'e dyn Exec, cfg: Config, params: ParamSet, opt: AdamWConfig, pause_w: f64, path: Path, split: Option<usize>) -> Result<Trainer<'e>> {
        Trainer::with(e, cfg, params, opt, pause_w, Prec::of(path), split)
    }

    pub fn with(e: &'e dyn Exec, cfg: Config, params: ParamSet, opt: AdamWConfig, pause_w: f64, prec: Prec, split: Option<usize>) -> Result<Trainer<'e>> {
        let path = prec.path;
        let m = Model::with(e, cfg, &params.data, prec, split)?;
        let n = params.data.len();
        let mv = [m.st.put("adam.m", &vec![0.0; n])?, m.st.put("adam.v", &vec![0.0; n])?];
        let mut pieces = vec![];
        for (i, s) in params.specs.iter().enumerate() {
            for a in (0..s.len).step_by(PIECE) {
                pieces.push((i, s.offset + a, s.offset + (a + PIECE).min(s.len)));
            }
        }
        let flat: Vec<u32> = pieces.iter().flat_map(|&(_, a, b)| [a as u32, b as u32]).collect();
        let ranges = m.st.put_u32("adam.ranges", &flat)?;
        let scale = if path == Path::Tc { 1024.0 } else { 1.0 };
        Ok(Trainer { m, params, opt, t: 0, pause_w, scale, grow: 1000, clean: 0, skipped: 0, mv, pieces, ranges, secs: [0.0; 2], host: [0.0; 2], ctc_dev: path != Path::Simt, kd: None })
    }

    fn sync(&self) -> Result<()> {
        self.m.exec().sync()
    }

    /// Forward and loss; with `backward`, S·dL/dθ into the gradient span (overwritten).
    pub fn loss(&mut self, cx: &Cx, b: &Batch, drop: Drop, backward: bool) -> Result<LossOut> {
        if backward {
            self.m.o.fill(self.m.g, 0.0)?;
        }
        self.loss_into(cx, b, drop, backward.then_some(1.0), None)
    }

    /// Forward and loss; with `w`, adds w·S·dL/dθ into the gradient span.
    fn loss_into(&mut self, cx: &Cx, b: &Batch, drop: Drop, w: Option<f32>, tlp: Option<&[f32]>) -> Result<LossOut> {
        if self.ctc_dev {
            return self.loss_dev(cx, b, drop, w, tlp);
        }
        let t = Instant::now();
        self.m.forward(&b.feats, &b.segs(), drop)?;
        self.sync()?;
        let t1 = Instant::now();
        let lp = self.m.lp()?;
        let c = self.m.cfg.classes;
        let mut dlp = vec![0f32; if w.is_some() { lp.len() } else { 0 }];
        let t2 = Instant::now();
        let mut out = ctc_loss(cx, &lp, c, &self.m.segs(), &b.items, self.pause_w, w.is_some().then_some(&mut dlp[..]));
        if let (Some(k), Some(t)) = (self.kd, tlp) {
            if t.len() != lp.len() {
                return invalid(format!("teacher log-probs {} for {} of the student", t.len(), lp.len()));
            }
            out.kd = kd_loss(cx, &lp, t, c, &self.m.segs(), &b.items, k, w.is_some().then_some(&mut dlp[..]));
        }
        self.host = [t2.duration_since(t1).as_secs_f64(), t2.elapsed().as_secs_f64()];
        self.secs[0] = t.elapsed().as_secs_f64();
        if let Some(w) = w {
            let t = Instant::now();
            let k = w * self.scale;
            dlp.iter_mut().for_each(|v| *v *= k);
            self.m.backward(&dlp)?;
            self.sync()?;
            self.secs[1] = t.elapsed().as_secs_f64();
        }
        Ok(out)
    }

    /// `loss` with the CTC on the device: no host round trip before the backward.
    fn loss_dev(&mut self, cx: &Cx, b: &Batch, drop: Drop, w: Option<f32>, tlp: Option<&[f32]>) -> Result<LossOut> {
        let t = Instant::now();
        let segs = Conv2d::out_segs(&Conv2d::out_segs(&b.segs()));
        let run = self.m.o.ctc_prep(&segs, &b.items, self.pause_w)?;
        self.m.forward(&b.feats, &b.segs(), drop)?;
        let c = self.m.cfg.classes;
        let rows = segs.iter().map(|g| g.len).sum::<usize>();
        let (lp, dlp) = (self.m.st.get("lp", rows * c)?, self.m.st.get("dlp", rows * c)?);
        self.m.o.ctc_launch(&run, lp, c, dlp)?;
        self.host = [0.0; 2];
        let mut kd = 0.0;
        if let (Some(k), Some(t)) = (self.kd, tlp) {
            if t.len() != rows * c {
                return invalid(format!("teacher log-probs {} for {} of the student", t.len(), rows * c));
            }
            let t0 = Instant::now();
            self.sync()?;
            let lph = dev::read(self.m.exec(), lp)?;
            let mut g = vec![0f32; if w.is_some() { lph.len() } else { 0 }];
            kd = kd_loss(cx, &lph, t, c, &segs, &b.items, k, w.is_some().then_some(&mut g[..]));
            if w.is_some() {
                let gt = self.m.st.put("dlp.kd", &g)?;
                self.m.o.add(gt, dlp)?;
            }
            self.host = [0.0, t0.elapsed().as_secs_f64()];
        }
        self.secs[0] = t.elapsed().as_secs_f64();
        if let Some(w) = w {
            let t = Instant::now();
            self.m.o.scale(dlp, w * self.scale, dlp)?;
            self.m.backward_dev(dlp)?;
            self.sync()?;
            self.secs[1] = t.elapsed().as_secs_f64();
        }
        let mut out = self.m.o.ctc_read(&run)?;
        out.kd = kd;
        Ok(out)
    }

    /// Per-tensor norms of the unscaled gradients, as qv-nn's `optim::grad_norms`.
    pub fn grad_norms(&self) -> Result<Vec<f64>> {
        let e = self.m.exec();
        let sums = self.m.st.get("adam.sums", 2 * self.pieces.len())?;
        let args = [Arg::U32(self.pieces.len() as u32), self.m.g.arg(), self.ranges.arg(), sums.arg(), Arg::F32(1.0 / self.scale)];
        e.launch("adam_sumsq", [self.pieces.len().div_ceil(64) as u32, 1, 1], &args)?;
        let s = dev::read_f64(e, sums.ptr, self.pieces.len())?;
        let mut norms = vec![0f64; self.params.specs.len()];
        for (&(i, _, _), v) in self.pieces.iter().zip(s) {
            norms[i] += v;
        }
        Ok(norms.iter().map(|s| s.sqrt()).collect())
    }

    /// One AdamW update at `lr`; `None` when the gradients overflowed (the step is skipped).
    pub fn update(&mut self, lr: f32) -> Result<Option<Vec<f64>>> {
        let norms = self.grad_norms()?;
        if norms.iter().any(|n| !n.is_finite()) {
            self.scale = (self.scale / 2.0).max(1.0);
            self.clean = 0;
            self.skipped += 1;
            return Ok(None);
        }
        self.t += 1;
        let c = self.opt;
        let t = self.t.min(i32::MAX as u64) as i32;
        let (bc1, bc2) = (1.0 - c.beta1.powi(t), 1.0 - c.beta2.powi(t));
        let mut table = Vec::with_capacity(4 * self.pieces.len());
        let run = UPDATE_BLOCK as usize;
        for &(i, a, b) in &self.pieces {
            let coef = c.clip.map_or(1.0, |cl| (cl / (norms[i] as f32 + f32::MIN_POSITIVE)).min(1.0));
            let keep = if self.params.specs[i].decay { (1.0 - lr as f64 * c.weight_decay as f64) as f32 } else { 1.0 };
            for lo in (a..b).step_by(run) {
                table.extend([lo as u32, (lo + run).min(b) as u32, coef.to_bits(), keep.to_bits()]);
            }
        }
        let tab = self.m.st.put_u32("adam.table", &table)?;
        let f = Arg::F32;
        let [p, g, m, v] = [self.m.p, self.m.g, self.mv[0], self.mv[1]].map(|x| x.arg());
        let args = [p, g, m, v, tab.arg(), f(1.0 / self.scale), f(lr), f(c.beta1), f(1.0 - c.beta1), f(c.beta2), f(1.0 - c.beta2), f(bc1), f(bc2), f(c.eps)];
        self.m.exec().launch("adam_update", [(table.len() / 4) as u32, 1, 1], &args)?;
        self.clean += 1;
        if self.clean >= self.grow && self.scale < 65536.0 && self.m.o.prec.path == Path::Tc {
            self.scale *= 2.0;
            self.clean = 0;
        }
        Ok(Some(norms))
    }

    pub fn step(&mut self, cx: &Cx, b: &Batch, lr: f32, drop: Drop) -> Result<StepOut> {
        self.step_accum(cx, &[(b, drop)], lr)
    }

    /// qv-nn's `step_accum`: one update on the mean of the parts' losses, gradients summed.
    pub fn step_accum(&mut self, cx: &Cx, parts: &[(&Batch, Drop)], lr: f32) -> Result<StepOut> {
        self.step_kd(cx, parts, &[], lr)
    }

    /// `step_accum` with `self.kd` toward `teacher[i]`, part i's teacher log-probs (none: CTC alone).
    pub fn step_kd(&mut self, cx: &Cx, parts: &[(&Batch, Drop)], teacher: &[&[f32]], lr: f32) -> Result<StepOut> {
        self.m.o.fill(self.m.g, 0.0)?;
        let (k, mut loss, mut secs) = (parts.len(), LossOut::default(), [0.0; 3]);
        for (i, &(b, drop)) in parts.iter().enumerate() {
            let o = self.loss_into(cx, b, drop, Some(1.0 / k as f32), teacher.get(i).copied())?;
            loss.loss += o.loss / k as f64;
            loss.kd += o.kd / k as f64;
            loss.aligned += o.aligned;
            loss.heard.iter_mut().zip(o.heard).for_each(|(a, h)| *a += h);
            secs[0] += self.secs[0];
            secs[1] += self.secs[1];
        }
        let t = Instant::now();
        let norms = self.update(lr)?.unwrap_or_default();
        self.sync()?;
        secs[2] = t.elapsed().as_secs_f64();
        Ok(StepOut { loss, norms, secs })
    }

    pub fn weights(&self) -> Result<Vec<f32>> {
        dev::read(self.m.exec(), self.m.p)
    }

    /// Unscaled gradients of the last backward.
    pub fn grads(&self) -> Result<Vec<f32>> {
        let inv = 1.0 / self.scale;
        Ok(dev::read(self.m.exec(), self.m.g)?.into_iter().map(|g| g * inv).collect())
    }

    /// Weights, moments and step as qv-nn's `Trainer::save` writes them.
    pub fn save(&self, ck: &mut Checkpoint) -> Result<()> {
        self.m.cfg.to_meta(ck);
        let e = self.m.exec();
        self.params.export(&self.weights()?, "", ck);
        self.params.export(&dev::read(e, self.mv[0])?, "adam.m/", ck);
        self.params.export(&dev::read(e, self.mv[1])?, "adam.v/", ck);
        ck.set_meta("adam.t", self.t);
        for (k, v) in [("loss.scale", self.scale as f64), ("loss.clean", self.clean as f64), ("loss.skipped", self.skipped as f64)] {
            ck.set_meta(k, v);
        }
        Ok(())
    }

    /// The state `save` (or qv-nn's) wrote; a missing tensor or moment is an error.
    pub fn restore(&mut self, ck: &Checkpoint) -> Result<()> {
        let io = |e: io::Error| crate::Error::Invalid(e.to_string());
        let e = self.m.exec();
        for (prefix, t) in [("", self.m.p), ("adam.m/", self.mv[0]), ("adam.v/", self.mv[1])] {
            let mut data = self.params.zeros_like();
            self.params.import(&mut data, prefix, ck).map_err(io)?;
            dev::write(e, t, &data)?;
        }
        self.t = ck.meta("adam.t").and_then(|t| t.parse().ok()).ok_or_else(|| crate::Error::Invalid("no adam.t".into()))?;
        let m = |k: &str| ck.meta(k).and_then(|v| v.parse::<f64>().ok());
        self.scale = m("loss.scale").map_or(self.scale, |s| s as f32);
        (self.clean, self.skipped) = (m("loss.clean").unwrap_or(0.0) as usize, m("loss.skipped").unwrap_or(0.0) as u64);
        Ok(())
    }

    pub fn set_weights(&self, data: &[f32]) -> Result<()> {
        if data.len() != self.m.p.len {
            return invalid("weights of another layout");
        }
        dev::write(self.m.exec(), self.m.p, data)
    }
}
