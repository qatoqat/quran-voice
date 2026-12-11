//! One training step: forward, the train.rs loss (plus distillation toward a frozen teacher's log-probs),
//! backward, AdamW.

use super::batch::Batch;
use super::loss::{Kd, LossOut, ctc_loss, kd_loss};
use super::net::{Net, State};
use super::sub::Drop;
use super::Config;
use crate::buf::AVec;
use crate::ckpt::Checkpoint;
use crate::ops::Cx;
use crate::optim::{AdamW, AdamWConfig};
use crate::params::ParamSet;
use crate::pool::Pool;
use std::io;
use std::time::Instant;

/// The network and weights of a `.qvw` (shapes from its `model.*` meta); `cfg` gives the masks.
pub fn load(ck: &Checkpoint, mask: Option<super::MaskCfg>) -> io::Result<(Net, ParamSet)> {
    let mut cfg = Config::from_meta(ck)?;
    if let Some(m) = mask {
        cfg.mask = m;
    }
    let (net, mut ps) = Net::new(cfg);
    let mut data = std::mem::take(&mut ps.data);
    ps.import(&mut data, "", ck)?;
    ps.data = data;
    Ok((net, ps))
}

/// A frozen network whose log-probs on each batch (no dropout) a student is distilled toward.
pub struct Teacher {
    pub net: Net,
    pub params: ParamSet,
    st: State<f32>,
    lp: Vec<f32>,
    /// fbank rows per forward: items are run in groups this big (at least one item), which keeps
    /// their bits and bounds its activations.
    pub piece: usize,
}

impl Teacher {
    pub fn new(net: Net, params: ParamSet) -> Teacher {
        Teacher { net, params, st: State::eval(), lp: Vec::new(), piece: 4000 }
    }

    /// Log-probs of the batch's items, in their order.
    pub fn run(&mut self, cx: &Cx, b: &Batch) -> &[f32] {
        self.lp.clear();
        let (mut i, n) = (0, b.n_mels);
        while i < b.items.len() {
            let (mut j, mut rows) = (i + 1, b.items[i].rows);
            while j < b.items.len() && rows + b.items[j].rows <= self.piece {
                rows += b.items[j].rows;
                j += 1;
            }
            let at: usize = b.items[..i].iter().map(|it| it.rows).sum();
            let segs = crate::ops::packed(&b.items[i..j].iter().map(|it| it.rows).collect::<Vec<_>>());
            self.net.forward(cx, &self.params.data, &b.feats[at * n..(at + rows) * n], &segs, Drop::OFF, &mut self.st);
            self.lp.extend_from_slice(&self.st.lp);
            i = j;
        }
        &self.lp
    }
}

pub struct Trainer {
    pub net: Net,
    pub params: ParamSet,
    pub grads: AVec,
    pub opt: AdamW,
    pub st: State<f32>,
    /// `--pause-blank`'s weight.
    pub pause_w: f64,
    /// Distillation toward the teacher log-probs each part brings (`step_kd`).
    pub kd: Option<Kd>,
    dlp: Vec<f32>,
    /// Seconds of the last forward + loss and backward.
    pub secs: [f64; 2],
}

#[derive(Clone, Debug, Default)]
pub struct StepOut {
    pub loss: LossOut,
    /// Per-tensor gradient norms before clipping.
    pub norms: Vec<f64>,
    /// Seconds in forward + loss, backward, optimizer.
    pub secs: [f64; 3],
}

impl Trainer {
    pub fn new(net: Net, params: ParamSet, opt: AdamWConfig, pause_w: f64) -> Trainer {
        let grads = params.zeros_like();
        let opt = AdamW::new(opt, &params);
        Trainer { net, params, grads, opt, st: State::default(), pause_w, kd: None, dlp: Vec::new(), secs: [0.0; 2] }
    }

    /// Forward and loss; with `backward`, the gradients into `self.grads` (overwritten).
    pub fn loss(&mut self, cx: &Cx, b: &Batch, drop: Drop, backward: bool) -> LossOut {
        if backward {
            self.grads.fill(0.0);
        }
        self.loss_into(cx, b, drop, backward.then_some(1.0), None)
    }

    /// Forward and loss; with `scale`, adds `scale` × the gradients into `self.grads`.
    fn loss_into(&mut self, cx: &Cx, b: &Batch, drop: Drop, scale: Option<f32>, tlp: Option<&[f32]>) -> LossOut {
        let t = Instant::now();
        let segs = b.segs();
        self.net.forward(cx, &self.params.data, &b.feats, &segs, drop, &mut self.st);
        let c = self.net.cfg.classes;
        self.dlp.clear();
        self.dlp.resize(self.st.lp.len(), 0.0);
        let mut out = ctc_loss(cx, &self.st.lp, c, &self.st.segs, &b.items, self.pause_w, scale.is_some().then_some(&mut self.dlp[..]));
        if let (Some(k), Some(t)) = (self.kd, tlp) {
            assert_eq!(t.len(), self.st.lp.len(), "teacher frames or classes");
            out.kd = kd_loss(cx, &self.st.lp, t, c, &self.st.segs, &b.items, k, scale.is_some().then_some(&mut self.dlp[..]));
        }
        self.secs[0] = t.elapsed().as_secs_f64();
        if let Some(s) = scale {
            let t = Instant::now();
            if s != 1.0 {
                self.dlp.iter_mut().for_each(|d| *d *= s);
            }
            self.net.backward(cx, &self.params.data, &mut self.grads, &b.feats, &segs, drop, &mut self.st, &self.dlp);
            self.secs[1] = t.elapsed().as_secs_f64();
        }
        out
    }

    /// Weights (under their layout names), AdamW moments and step, and the shapes as `model.*` meta.
    pub fn save(&self, ck: &mut Checkpoint) {
        self.net.cfg.to_meta(ck);
        self.params.export(&self.params.data, "", ck);
        self.opt.save(&self.params, ck);
    }

    /// The state `save` wrote: a missing tensor or moment is an error, never a fresh start.
    pub fn restore(&mut self, ck: &Checkpoint) -> io::Result<()> {
        let mut data = self.params.zeros_like();
        self.params.import(&mut data, "", ck)?;
        self.params.data = data;
        self.opt = AdamW::load(self.opt.cfg, &self.params, ck)?;
        Ok(())
    }

    pub fn step(&mut self, cx: &Cx, pool: Option<&Pool>, b: &Batch, lr: f32, drop: Drop) -> StepOut {
        self.step_accum(cx, pool, &[(b, drop)], lr)
    }

    /// One AdamW step on the mean of the parts' losses: a forward and backward per part, gradients summed.
    pub fn step_accum(&mut self, cx: &Cx, pool: Option<&Pool>, parts: &[(&Batch, Drop)], lr: f32) -> StepOut {
        self.step_kd(cx, pool, parts, &[], lr)
    }

    /// `step_accum` with `self.kd` toward `teacher[i]`, part i's teacher log-probs (none: CTC alone).
    pub fn step_kd(&mut self, cx: &Cx, pool: Option<&Pool>, parts: &[(&Batch, Drop)], teacher: &[&[f32]], lr: f32) -> StepOut {
        self.grads.fill(0.0);
        let (k, mut loss, mut secs) = (parts.len(), LossOut::default(), [0.0; 3]);
        for (i, &(b, drop)) in parts.iter().enumerate() {
            let o = self.loss_into(cx, b, drop, Some(1.0 / k as f32), teacher.get(i).copied());
            loss.loss += o.loss / k as f64;
            loss.kd += o.kd / k as f64;
            loss.aligned += o.aligned;
            loss.heard.iter_mut().zip(o.heard).for_each(|(a, h)| *a += h);
            secs[0] += self.secs[0];
            secs[1] += self.secs[1];
        }
        let t = Instant::now();
        let norms = self.opt.step(&mut self.params, &self.grads, lr, pool);
        secs[2] = t.elapsed().as_secs_f64();
        StepOut { loss, norms, secs }
    }
}
