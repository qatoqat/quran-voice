//! Blank offset (QV_X_BLANK, QV_X_CAL). On a voice, microphone or model the acoustic model hears poorly,
//! its phone spikes are weak and blank wins nearly every frame, so the tracker lacks the evidence it needs
//! to advance. Subtracting `d` nats from each frame's blank log-posterior (and renormalising) lifts them.
//! `d` is measured without labels: `c` plus the median margin, log p(blank) − max log p(phone), over spike
//! candidates (frames where the margin is a local minimum in time and below `tau`). Unlike a percentile
//! over voiced frames, that statistic does not fall with a slow reader's longer blanks.
use crate::C;

/// Subtracts `d` from the blank's log-posterior and renormalises: the same as subtracting `d` from the
/// blank logit before the softmax (what `mkcal.py` bakes into a model's head).
pub fn offset(logp: &[f32], d: f32, out: &mut [f32]) {
    let (l0, d) = (f64::from(logp[0]), f64::from(d));
    // ln Z = ln(1 − p0 + p0·e^(−d)), with both terms positive (no cancellation when p0 ≈ 1).
    let lnz = (-l0.exp_m1() + (l0 - d).exp()).ln();
    out[0] = (l0 - d - lnz) as f32;
    for (o, &l) in out[1..].iter_mut().zip(&logp[1..]) {
        *o = (f64::from(l) - lnz) as f32;
    }
}

/// log p(blank) − max log p(phone) of one frame.
pub fn margin(logp: &[f32]) -> f32 {
    logp[0] - logp[1..C.min(logp.len())].iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// A fixed offset (QV_X_BLANK=d).
    Fixed(f32),
    /// Median margin over spike candidates (QV_X_CAL=pk).
    Spikes,
    /// 15th percentile of the margin over energy-voiced frames (QV_X_CAL=q15): the control arm, which
    /// follows reading pace as much as the voice.
    Voiced,
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub mode: Mode,
    /// d = clip(statistic + c, min, max).
    pub c: f32,
    /// Spike candidates lie below this margin.
    pub tau: f32,
    /// Prior: its value and weight, in observations (candidates; voiced frames for `Voiced`).
    pub d0: f32,
    pub n0: f32,
    pub min: f32,
    pub max: f32,
    /// The histogram and the prior's weight decay by 1 − 1/mem per observation.
    pub mem: f32,
    /// Largest change of d per 40 ms frame.
    pub slew: f32,
    /// Observations before the data counts.
    pub nmin: f32,
    /// Only the emissions read the shifted row; peak, phones, speech level and fit keep the raw one
    /// (QV_X_CAL_EMIT=1).
    pub emit_only: bool,
    /// After this many quiet frames d = 0 and no candidate is taken until the voice is back (QV_X_CAL_GATE; 0 =
    /// off): lifted room noise decodes as phones at a high d and would also pull d up.
    pub gate: u32,
    /// The gate reads the energy VAD even where the quiet guard's voice level is known (QV_X_CAL_VAD=1).
    pub gate_vad: bool,
    /// Candidates only while a place is followed, not while searching (QV_X_CAL_LOCKED=1).
    pub locked: bool,
    /// QV_X_CAL_TRACE: 1 = a line a second on stderr, 2 = also every frame's margin.
    pub trace: u8,
}

impl Params {
    /// The reviewed values (DESIGN §33): `tau` 1.0 keeps room and white noise, whose candidates sit at +1.65–1.8,
    /// out; `mem` 200 re-adapts in about 40 s after another voice; a 10-frame pause gate on the measured offset.
    pub fn new(mode: Mode) -> Self {
        let voiced = mode == Mode::Voiced;
        Params {
            mode,
            c: if voiced { 3.6 } else { 3.4 },
            tau: 1.0,
            d0: 2.0,
            n0: if voiced { 60.0 } else { 15.0 },
            min: 0.0,
            max: 3.0,
            mem: if voiced { 2000.0 } else { 200.0 },
            slew: 0.01,
            nmin: if voiced { 32.0 } else { 8.0 },
            emit_only: false,
            gate: if mode == Mode::Spikes { 10 } else { 0 },
            gate_vad: false,
            locked: false,
            trace: 0,
        }
    }

    /// The knobs; `None` when neither QV_X_CAL (pk, q15) nor QV_X_BLANK is set (or QV_X_CAL=off).
    pub fn from_env() -> Option<Self> {
        let var = |k: &str| std::env::var(k).ok();
        let num = |k: &str| var(k).map(|v| v.parse::<f32>().unwrap_or_else(|_| panic!("{k}={v}: not a number")));
        let mode = match var("QV_X_CAL").as_deref() {
            Some("pk") => Mode::Spikes,
            Some("q15") => Mode::Voiced,
            None | Some("off") => Mode::Fixed(num("QV_X_BLANK")?),
            Some(v) => panic!("QV_X_CAL={v}: pk, q15 or off"),
        };
        let mut p = Params::new(mode);
        for (k, f) in [("C", &mut p.c), ("TAU", &mut p.tau), ("D0", &mut p.d0), ("N0", &mut p.n0), ("MIN", &mut p.min), ("MAX", &mut p.max), ("MEM", &mut p.mem), ("SLEW", &mut p.slew), ("NMIN", &mut p.nmin)] {
            if let Some(v) = num(&format!("QV_X_CAL_{k}")) {
                *f = v;
            }
        }
        p.emit_only = var("QV_X_CAL_EMIT").is_some_and(|v| v == "1");
        p.gate = num("QV_X_CAL_GATE").map_or(p.gate, |v| v as u32);
        p.gate_vad = var("QV_X_CAL_VAD").is_some_and(|v| v == "1");
        p.locked = var("QV_X_CAL_LOCKED").is_some_and(|v| v == "1");
        p.trace = num("QV_X_CAL_TRACE").map_or(0, |v| v as u8);
        Some(p)
    }
}

/// Margins from −8 nats in 0.25-nat bins (lower values into the first).
const LO: f64 = -8.0;
const BW: f64 = 0.25;

/// The running estimate: a decayed histogram of the statistic's observations, pulled towards a prior.
pub struct Calib {
    p: Params,
    hist: Vec<f64>,
    n: f64,
    d0: f64,
    w0: f64,
    /// The last two margins (a candidate is the previous frame's).
    m1: f32,
    m2: f32,
    d: f64,
    stat: f64,
    target: f64,
    /// Frames since the voice was last present.
    quiet: u32,
    frame: u64,
    /// Candidates taken this session, undecayed.
    taken: u64,
}

impl Calib {
    pub fn new(p: Params) -> Self {
        let top = if p.mode == Mode::Voiced { 24.0 } else { f64::from(p.tau).max(LO + BW) };
        let d = match p.mode {
            Mode::Fixed(d) => f64::from(d),
            _ => f64::from(p.d0.clamp(p.min, p.max)),
        };
        Calib {
            p,
            hist: vec![0.0; ((top - LO) / BW).round() as usize],
            n: 0.0,
            d0: f64::from(p.d0),
            w0: f64::from(p.n0),
            m1: f32::INFINITY,
            m2: f32::INFINITY,
            d,
            stat: f64::NAN,
            target: d,
            quiet: 0,
            frame: 0,
            taken: 0,
        }
    }

    pub fn params(&self) -> &Params {
        &self.p
    }

    /// Feeds one frame's raw log-posteriors (`present`: the voice is sounding, by the quiet guard or the energy
    /// VAD; `intake`: candidates may be taken); returns the offset to apply.
    pub fn observe(&mut self, logp: &[f32], present: bool, intake: bool) -> f32 {
        self.quiet = if present { 0 } else { self.quiet.saturating_add(1) };
        let gated = self.p.gate > 0 && self.quiet >= self.p.gate;
        let take = intake && !gated;
        let m = margin(logp);
        match self.p.mode {
            Mode::Fixed(_) => {}
            Mode::Spikes => {
                if take && self.m1 < self.m2 && self.m1 <= m && self.m1 < self.p.tau {
                    self.add(self.m1);
                }
                (self.m2, self.m1) = (self.m1, m);
                self.retarget(0.5);
            }
            Mode::Voiced => {
                if take && present {
                    self.add(m);
                }
                self.retarget(0.15);
            }
        }
        let applied = if gated { 0.0 } else { self.d as f32 };
        if self.p.trace >= 2 {
            eprintln!("calm {} {m:.6} {:.6} {applied:.6}", self.frame, self.d);
        }
        if self.p.trace >= 1 && self.frame.is_multiple_of(25) {
            eprintln!("cal t {:.2} T {:+.3} n {:.1} w0 {:.1} target {:.3} d {:.3}", self.frame as f32 * crate::FRAME_SECS, self.stat, self.n, self.w0, self.target, self.d);
        }
        self.frame += 1;
        applied
    }

    fn add(&mut self, m: f32) {
        let rho = 1.0 - 1.0 / f64::from(self.p.mem);
        self.hist.iter_mut().for_each(|h| *h *= rho);
        self.w0 *= rho;
        let b = ((f64::from(m) - LO) / BW).floor().clamp(0.0, (self.hist.len() - 1) as f64) as usize;
        self.hist[b] += 1.0;
        self.n = self.hist.iter().sum();
        self.taken += 1;
    }

    /// The `q` quantile of the histogram, interpolated inside its bin.
    fn quantile(&self, q: f64) -> f64 {
        let t = q * self.n;
        let mut acc = 0.0;
        for (b, &h) in self.hist.iter().enumerate() {
            if acc + h >= t {
                return LO + BW * (b as f64 + (t - acc) / h.max(1e-9));
            }
            acc += h;
        }
        LO + BW * self.hist.len() as f64
    }

    fn retarget(&mut self, q: f64) {
        let (min, max) = (f64::from(self.p.min), f64::from(self.p.max));
        let target = if self.n >= f64::from(self.p.nmin) {
            self.stat = self.quantile(q);
            let data = (self.stat + f64::from(self.p.c)).clamp(min, max);
            (self.w0 * self.d0 + self.n * data) / (self.w0 + self.n)
        } else {
            self.d0
        };
        self.target = target.clamp(min, max);
        let slew = f64::from(self.p.slew);
        self.d += (self.target - self.d).clamp(-slew, slew);
    }

    /// The offset now and the evidence behind it (decayed observations).
    pub fn value(&self) -> (f32, f32) {
        (self.d as f32, self.n as f32)
    }

    /// Observations taken this session (the decayed count stays under `mem`).
    pub fn taken(&self) -> u64 {
        self.taken
    }

    /// Starts from `d`, worth `weight` observations (a value remembered from an earlier session). A value that is
    /// not a number, or a negative weight (a damaged state file), is ignored: it would poison d for the session.
    pub fn set_prior(&mut self, d: f32, weight: f32) {
        if matches!(self.p.mode, Mode::Fixed(_)) || !d.is_finite() || weight.is_nan() || weight < 0.0 || !weight.is_finite() {
            return;
        }
        self.d0 = f64::from(d);
        self.w0 = f64::from(weight);
        self.d = f64::from(d.clamp(self.p.min, self.p.max));
        self.target = self.d;
    }
}

impl Drop for Calib {
    fn drop(&mut self) {
        if self.p.trace >= 1 {
            eprintln!("cal end t {:.2} T {:+.3} n {:.1} w0 {:.1} target {:.3} d {:.3}", self.frame as f32 * crate::FRAME_SECS, self.stat, self.n, self.w0, self.target, self.d);
        }
    }
}

/// The offset for a whole recording at once (enrollment labelling): `c` plus the median margin over every
/// spike candidate, clipped; the prior with fewer than `nmin` candidates.
pub fn whole<'a>(rows: impl IntoIterator<Item = &'a [f32]>, p: &Params) -> f32 {
    let m: Vec<f32> = rows.into_iter().map(margin).collect();
    let at = |i: Option<usize>| i.and_then(|i| m.get(i)).copied().unwrap_or(f32::INFINITY);
    let mut cand: Vec<f32> = (0..m.len()).filter(|&i| m[i] < at(i.checked_sub(1)) && m[i] <= at(Some(i + 1)) && m[i] < p.tau).map(|i| m[i]).collect();
    if (cand.len() as f32) < p.nmin {
        return p.d0.clamp(p.min, p.max);
    }
    cand.sort_by(f32::total_cmp);
    let k = cand.len();
    let median = if k % 2 == 1 { cand[k / 2] } else { (cand[k / 2 - 1] + cand[k / 2]) / 2.0 };
    (median + p.c).clamp(p.min, p.max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_softmax(z: &[f32]) -> Vec<f32> {
        let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + z.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        z.iter().map(|v| v - lse).collect()
    }

    /// A frame whose margin is `m`: blank logit 0, one phone at −m, the rest far below.
    fn row(m: f32) -> Vec<f32> {
        let mut z = vec![-40.0; C];
        z[0] = 0.0;
        z[3] = -m;
        log_softmax(&z)
    }

    fn feed(c: &mut Calib, margins: impl IntoIterator<Item = f32>) -> f32 {
        let mut d = 0.0;
        for m in margins {
            d = c.observe(&row(m), true, true);
        }
        d
    }

    #[test]
    fn offset_is_the_shifted_logit_softmax() {
        let mut s = 0x9e3779b97f4a7c15u64;
        for &d in &[0.25f32, 1.0, 2.5, 3.0] {
            for _ in 0..50 {
                let z: Vec<f32> = (0..C).map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32 / (1u64 << 24) as f32 * 16.0 - 8.0
                }).collect();
                let mut shifted = z.clone();
                shifted[0] -= d;
                let want = log_softmax(&shifted);
                let mut got = vec![0.0; C];
                offset(&log_softmax(&z), d, &mut got);
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() < 2e-5, "d {d}: {a} vs {b}");
                }
            }
        }
        let mut got = vec![0.0; C];
        offset(&row(-30.0), 3.0, &mut got);
        assert!(got.iter().all(|v| v.is_finite()) && (got[0] - row(-33.0)[0]).abs() < 1e-5);
    }

    #[test]
    fn margin_of_a_row() {
        assert!((margin(&row(-1.5)) + 1.5).abs() < 1e-5);
        assert!((margin(&row(4.0)) - 4.0).abs() < 1e-5);
    }

    #[test]
    fn strong_spikes_drive_the_offset_to_its_floor_and_weak_ones_to_its_cap() {
        let alternating = |m: f32| (0..4000).map(move |i| if i % 2 == 0 { m } else { 8.0 });
        let mut c = Calib::new(Params::new(Mode::Spikes));
        assert!(feed(&mut c, alternating(-5.0)) < 0.05, "{:?}", c.value());
        let mut c = Calib::new(Params::new(Mode::Spikes));
        assert!(feed(&mut c, alternating(0.0)) > 2.95, "{:?}", c.value());
        assert!(c.value().0 <= 3.0);
    }

    #[test]
    fn no_candidates_leave_the_prior() {
        // A flat margin has no local minimum but its first frame (as in the reference).
        let mut c = Calib::new(Params::new(Mode::Spikes));
        assert_eq!(feed(&mut c, std::iter::repeat_n(-3.0, 500)), 2.0);
        assert!(c.value().1 <= 1.0);
        // Local minima above tau are no candidates.
        let mut c = Calib::new(Params::new(Mode::Spikes));
        assert_eq!(feed(&mut c, (0..500).map(|i| if i % 2 == 0 { 3.0 } else { 6.0 })), 2.0);
        assert_eq!(c.value().1, 0.0);
    }

    #[test]
    fn moves_at_most_slew_per_frame_and_not_before_nmin() {
        let mut c = Calib::new(Params::new(Mode::Spikes));
        let mut last = 2.0;
        for i in 0..400 {
            let d = c.observe(&row(if i % 2 == 0 { -6.0 } else { 8.0 }), true, true);
            assert!((d - last).abs() <= 0.01 + 1e-6);
            if i < 16 {
                assert_eq!(d, 2.0, "frame {i}");
            }
            last = d;
        }
        assert!(last < 1.0);
    }

    #[test]
    fn set_prior_starts_there() {
        let mut c = Calib::new(Params::new(Mode::Spikes));
        c.set_prior(1.0, 60.0);
        assert_eq!(c.value().0, 1.0);
        assert_eq!(feed(&mut c, std::iter::repeat_n(5.0, 100)), 1.0);
        let mut f = Calib::new(Params::new(Mode::Fixed(1.5)));
        f.set_prior(0.5, 60.0);
        assert_eq!(feed(&mut f, (0..100).map(|i| if i % 2 == 0 { -5.0 } else { 8.0 })), 1.5);
    }

    #[test]
    fn set_prior_ignores_what_is_not_a_value() {
        for (d, w) in [(f32::NAN, 60.0), (f32::INFINITY, 60.0), (1.0, -1.0), (1.0, f32::NAN), (1.0, f32::INFINITY)] {
            let mut c = Calib::new(Params::new(Mode::Spikes));
            c.set_prior(d, w);
            assert_eq!(c.value(), (2.0, 0.0), "{d} {w}");
            assert_eq!(feed(&mut c, std::iter::repeat_n(5.0, 50)), 2.0, "{d} {w}");
        }
    }

    #[test]
    fn gate_zeroes_the_offset_in_long_silence() {
        let mut p = Params::new(Mode::Fixed(2.0));
        p.gate = 12;
        let mut c = Calib::new(p);
        for i in 0..30 {
            let d = c.observe(&row(8.0), false, true);
            assert_eq!(d, if i + 1 >= 12 { 0.0 } else { 2.0 }, "frame {i}");
        }
        assert_eq!(c.observe(&row(8.0), true, true), 2.0);
    }

    #[test]
    fn no_candidate_is_taken_in_a_gated_pause_or_without_intake() {
        let spikes = |i: usize| row(if i.is_multiple_of(2) { 0.5 } else { 8.0 });
        let mut c = Calib::new(Params::new(Mode::Spikes));
        for i in 0..200 {
            c.observe(&spikes(i), i < 5, true);
        }
        // Candidates until the gate closed (10 quiet frames after the first 5), none after.
        let n = c.value().1;
        assert!(n > 0.0 && n < 8.0, "{n}");
        let mut c = Calib::new(Params::new(Mode::Spikes));
        for i in 0..200 {
            c.observe(&spikes(i), true, false);
        }
        assert_eq!(c.value(), (2.0, 0.0));
    }

    #[test]
    fn a_fixed_offset_is_the_tracker_fed_shifted_rows() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let Ok(r) = qv_text::reference::Reference::load(&path) else { return };
        let ch = crate::Chain::new(&r);
        let w = ch.loc.iter().position(|&l| l == (2, 2, 1)).unwrap();
        let units: Vec<u8> = ch.unit[ch.word_start[w] as usize..ch.word_start[w + 12] as usize].to_vec();
        let mut a = crate::Tracker::new(ch.clone(), crate::Options::default());
        let mut b = crate::Tracker::new(ch, crate::Options::default());
        a.set_blank_offset(1.5);
        let mut frames: Vec<([f32; C], f32)> = vec![([(0.001f32).ln(); C], 0.0); 20];
        frames.iter_mut().for_each(|f| f.0[0] = 0.96f32.ln());
        for u in units {
            for k in 0..4 {
                let mut lp = [(0.004f32).ln(); C];
                lp[0] = if k == 0 { 0.7f32 } else { 0.85 }.ln();
                lp[u as usize] = if k == 0 { 0.15f32 } else { 0.01 }.ln();
                frames.push((lp, 6.0));
            }
        }
        for (lp, e) in frames {
            let mut s = [0f32; C];
            offset(&lp, 1.5, &mut s);
            assert_eq!(a.push(&lp, e), b.push(&s, e));
        }
        assert_eq!(a.current(), b.current());
        assert_eq!(a.calibration(), (1.5, 0.0));
    }

    #[test]
    fn whole_recording_median() {
        let p = Params::new(Mode::Spikes);
        let rows: Vec<Vec<f32>> = [-1.0f32, 5.0, -2.0, 5.0, -3.0, 5.0].iter().cycle().take(60).map(|&m| row(m)).collect();
        let d = whole(rows.iter().map(|r| r.as_slice()), &p);
        assert!((d - 1.4).abs() < 1e-4, "{d}");
        assert_eq!(whole(rows[..4].iter().map(|r| r.as_slice()), &p), 2.0);
    }
}
