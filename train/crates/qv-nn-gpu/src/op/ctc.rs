//! Host side of the device CTC (`kern::ctc`): the job, item and cost tables of qv-nn's
//! `model::loss::ctc_loss` for one batch, the three launches, and the loss read back later (the
//! backward needs only dlp, so the read can wait until the step's end).

use super::{Ops, u};
use crate::dev::T;
use crate::error::Result;
use crate::kern::ctc::GAMMA_BLOCK;
use crate::ptx::args::Arg;
use qv_nn::model::Item;
use qv_nn::model::loss::LossOut;
use qv_nn::ops::Seg;

/// One batch's tables on the device (uploads sync the stream, so they go before the forward),
/// then what reading the loss needs.
pub struct CtcRun {
    t: [T; 8],
    sizes: [usize; 4],
    pause_w: f64,
    out: T,
    units: Vec<usize>,
}

fn f64_words(v: &[f64]) -> Vec<u32> {
    v.iter().flat_map(|x| {
        let b = x.to_bits();
        [b as u32, (b >> 32) as u32]
    }).collect()
}

impl Ops<'_> {
    /// dlp = dL/d(lp) of the train.rs loss (overwritten), lp rows×c on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn ctc_dev(&self, lp: T, c: usize, segs: &[Seg], items: &[Item], pause_w: f64, dlp: T) -> Result<CtcRun> {
        let run = self.ctc_prep(segs, items, pause_w)?;
        self.ctc_launch(&run, lp, c, dlp)?;
        Ok(run)
    }

    /// The tables of `ctc_dev` for model-frame segments `segs`.
    pub fn ctc_prep(&self, segs: &[Seg], items: &[Item], pause_w: f64) -> Result<CtcRun> {
        assert_eq!(segs.len(), items.len(), "one segment per item");
        let b = items.len();
        let (mut jobs, mut targ, mut wts, mut it_tab, mut costs, mut deltas) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut ws, mut max_n) = (0usize, 0usize);
        for (it, g) in items.iter().zip(segs) {
            let scale = 1.0 / (b * it.targets.len().max(1)) as f64;
            let j0 = jobs.len() / 8;
            let mut first = 0;
            for (frames, units) in &it.clips {
                let n_t = it.targets.len();
                let target = &it.targets[first.min(n_t)..(first + units).min(n_t)];
                first += units;
                let t = frames.end.min(g.len);
                let n = t.saturating_sub(frames.start);
                jobs.extend([g.start, t, frames.start, it.free as usize, target.len(), targ.len(), ws, 0].map(|v| v as u32));
                targ.extend(target.iter().map(|&x| x as u32));
                ws += 2 * n * (2 * target.len() + 1);
                max_n = max_n.max(n);
                wts.push(scale);
            }
            let c0 = costs.len();
            costs.extend((it.loss_from..g.len).filter(|f| !it.clips.iter().any(|(r, _)| r.contains(f))).map(|f| f as u32));
            costs.extend(it.blank.iter().flat_map(|r| r.start..r.end.min(g.len)).map(|f| f as u32 | 1 << 31));
            it_tab.extend([j0, jobs.len() / 8, g.start, g.len, c0, costs.len(), 0, 0].map(|v| v as u32));
            deltas.extend([scale as f32, (pause_w * scale) as f32]);
        }
        let nj = jobs.len() / 8;
        let st = &self.scratch;
        let put = |name: &str, v: &[u32]| st.put_u32(name, if v.is_empty() { &[0] } else { v });
        let (jt, tt, wt, itt, ct) = (put("ctc.jobs", &jobs)?, put("ctc.targ", &targ)?, put("ctc.w", &f64_words(&wts))?, put("ctc.items", &it_tab)?, put("ctc.costs", &costs)?);
        let dt = st.put("ctc.deltas", &deltas)?;
        let wsb = st.get("ctc.ws", 2 * ws.max(1))?;
        let logz = st.get("ctc.logz", 2 * nj.max(1))?;
        let out = st.get("ctc.out", 6 * b.max(1))?;
        let units = items.iter().map(|it| it.targets.len().max(1)).collect();
        Ok(CtcRun { t: [jt, tt, wt, itt, ct, dt, wsb, logz], sizes: [nj, max_n, b, 0], pause_w, out, units })
    }

    /// Queues the loss of `run`'s batch over log-probs `lp` into `dlp`.
    pub fn ctc_launch(&self, run: &CtcRun, lp: T, c: usize, dlp: T) -> Result<()> {
        let [jt, tt, wt, itt, ct, dt, wsb, logz] = run.t;
        let [nj, max_n, b, _] = run.sizes;
        self.fill(dlp, 0.0)?;
        if nj > 0 {
            self.launch("ctc_ab", [nj as u32, 1, 1], &[jt.arg(), lp.arg(), tt.arg(), wsb.arg(), logz.arg(), u(c)])?;
            if max_n > 0 {
                let grid = [max_n.div_ceil(GAMMA_BLOCK as usize) as u32, nj as u32, 1];
                self.launch("ctc_gamma", grid, &[jt.arg(), tt.arg(), wsb.arg(), logz.arg(), wt.arg(), dlp.arg(), u(c)])?;
            }
        }
        if b > 0 {
            let args = [itt.arg(), ct.arg(), logz.arg(), lp.arg(), dlp.arg(), dt.arg(), run.out.arg(), u(c), Arg::U64(run.pause_w.to_bits())];
            self.launch("ctc_cost", [b as u32, 1, 1], &args)?;
        }
        Ok(())
    }

    /// The loss of a queued `ctc_dev` (synchronises).
    pub fn ctc_read(&self, r: &CtcRun) -> Result<LossOut> {
        let v = crate::dev::read_f64(self.e, r.out.ptr, 3 * r.units.len())?;
        let mut out = LossOut::default();
        for (i, &u) in r.units.iter().enumerate() {
            if v[3 * i].is_nan() {
                continue;
            }
            out.loss += v[3 * i] / u as f64;
            out.aligned += 1;
            out.heard[0] += v[3 * i + 1] as usize;
            out.heard[1] += v[3 * i + 2] as usize;
        }
        out.loss /= r.units.len().max(1) as f64;
        Ok(out)
    }
}
