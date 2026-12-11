//! The training loss of crates/qv/src/train.rs `own_ctc` (λ = 0, no bonus): per item, CTC over each
//! clip (free edges for free items), blank on a free item's frames no clip holds, and blank with
//! weight `pause_w` on a strict item's pause frames; an item none of whose clips can align is
//! skipped whole. Each item counts 1/U of its units, averaged over the batch (skipped items too).

use super::batch::Item;
use crate::loss::{CtcItem, Edges, KdSeg, ctc, delayed, kd};
use crate::ops::{Cx, Seg};
use crate::real::Real;

#[derive(Clone, Copy, Debug, Default)]
pub struct LossOut {
    /// What train.rs logs: Σ over aligned items of (CTC + blank costs)/U, over the batch size.
    pub loss: f64,
    pub aligned: usize,
    /// Pause frames asked to be blank where blank was under ½, of how many.
    pub heard: [usize; 2],
    /// The distillation term, already weighted (not in `loss`).
    pub kd: f64,
}

/// Frame distillation from a teacher's log-probs (`--kd W --kd-lag L --kd-delay D`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kd {
    pub weight: f64,
    pub lag: usize,
    pub delay: usize,
}

/// `lp` rows×c log-probs over the items' model-frame segments `segs`; adds dL/d(lp) into `dlp`.
pub fn ctc_loss<T: Real>(cx: &Cx, lp: &[T], c: usize, segs: &[Seg], items: &[Item], pause_w: f64, mut dlp: Option<&mut [T]>) -> LossOut {
    assert_eq!(segs.len(), items.len(), "one segment per item");
    let b = items.len();
    let mut jobs = Vec::new();
    let mut owner = Vec::new();
    for (i, (it, g)) in items.iter().zip(segs).enumerate() {
        let scale = 1.0 / (b * it.targets.len().max(1)) as f64;
        let mut first = 0;
        for (frames, units) in &it.clips {
            let target = &it.targets[first.min(it.targets.len())..(first + units).min(it.targets.len())];
            first += units;
            let rows = Seg { start: g.start, len: frames.end.min(g.len) };
            jobs.push(CtcItem { rows, target, edges: Edges { from: frames.start, free: it.free }, weight: scale });
            owner.push(i);
        }
    }
    let nll = ctc(cx, lp, c, &jobs, dlp.as_deref_mut());
    let mut per = vec![Some(0.0); b];
    for (&i, v) in owner.iter().zip(&nll) {
        per[i] = per[i].zip(*v).map(|(a, v)| a + v);
    }
    let mut out = LossOut::default();
    let ln_half = -std::f64::consts::LN_2;
    for (i, (it, g)) in items.iter().zip(segs).enumerate() {
        let Some(mut item) = per[i] else {
            if let Some(d) = dlp.as_deref_mut() {
                d[g.start * c..g.end() * c].fill(T::ZERO);
            }
            continue;
        };
        let scale = 1.0 / (b * it.targets.len().max(1)) as f64;
        let blank = |f: usize| lp[(g.start + f) * c].f64();
        let pauses = (it.loss_from..g.len).filter(|f| !it.clips.iter().any(|(r, _)| r.contains(f)));
        let mut cost = |f: usize, w: f64, d: &mut Option<&mut [T]>| {
            item -= w * blank(f);
            if let Some(d) = d.as_deref_mut() {
                d[(g.start + f) * c] -= T::of(w * scale);
            }
        };
        for f in pauses {
            cost(f, 1.0, &mut dlp);
        }
        for f in it.blank.iter().flat_map(|r| r.start..r.end.min(g.len)) {
            cost(f, pause_w, &mut dlp);
            out.heard[0] += (blank(f) < ln_half) as usize;
            out.heard[1] += 1;
        }
        out.loss += item / it.targets.len().max(1) as f64;
        out.aligned += 1;
    }
    out.loss /= b.max(1) as f64;
    out
}

/// Distillation from teacher log-probs `tlp` (same rows): each item's frames from `loss_from` on
/// count `weight`/U, averaged over the batch as the CTC is; the student may lag `lag` frames behind
/// the teacher delayed by `delay`.
#[allow(clippy::too_many_arguments)]
pub fn kd_loss<T: Real>(cx: &Cx, lp: &[T], tlp: &[T], c: usize, segs: &[Seg], items: &[Item], k: Kd, dlp: Option<&mut [T]>) -> f64 {
    assert_eq!(segs.len(), items.len(), "one segment per item");
    let b = items.len().max(1);
    let ks: Vec<KdSeg> = items.iter().zip(segs).map(|(it, &seg)| KdSeg { seg, from: it.loss_from, weight: k.weight / (b * it.targets.len().max(1)) as f64 }).collect();
    let t = delayed(tlp, c, segs, k.delay);
    kd(cx, lp, &t, c, &ks, k.lag, dlp)
}
