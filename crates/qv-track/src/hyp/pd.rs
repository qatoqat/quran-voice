//! M1, prompted decisions over H (docs/latency/prompted/plan.md §1 tracker uses 1-3, §3), no training, each use off by
//! default (`pd_opts`). H's windows are scored by S1 over sessions of frames. An onset's (or a search's) session lands
//! mass where a clear winner says the reader is. Follow sessions, started every few sounding frames from the place
//! then shown, veto a lock another window beats, call the reader lost when no window explains the audio (shown
//! Tentative, `Tracker::lost`), and open the jump mass when none comes near (the escape).
use super::{Hyp, Kind, Score, W};
use crate::{Chain, State, Tracker};

pub use super::pd_opts::{Land, Opts, Sess, Veto};

/// The escape's frames and their jump mass (Searching's).
const ESCAPE_FRAMES: u32 = 10;
const ESCAPE_LT: f32 = 0.05;
/// A frame whose strongest phone has P above 0.3 is sounding: sessions start there.
const PHONE: f32 = -1.203_972_8;

/// What the last frame did.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Events {
    pub landed: bool,
    pub vetoed: bool,
    pub escaping: bool,
    /// Locked was held at Tentative because the reader is lost.
    pub lost: bool,
}

/// A session's verdict (the harness traces them): totals in nats over `frames` frames.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub open: bool,
    pub frames: usize,
    pub filler: f32,
    /// The best member: kind, places, total, where it says the reader is now.
    pub best: (Kind, Vec<usize>, f32, usize),
    /// The runner-up's total (NEG alone), H's first member's (the top's window) and the best other one's (each more
    /// than a word from the best's place, or the top's).
    pub second: f32,
    pub cont: f32,
    pub alt: Option<(Vec<usize>, f32)>,
}

impl Decision {
    /// The best window's score over filler, per frame.
    pub fn llr(&self) -> f32 {
        (self.best.2 - self.filler) / self.frames as f32
    }
}

struct Session {
    h: Vec<Hyp>,
    sc: Vec<Score>,
    open: bool,
}

impl Session {
    fn new(ch: &Chain, h: Vec<Hyp>, open: Option<f32>, s: Sess) -> Self {
        let units = |a: usize| (a..(a + s.len).min(ch.len())).map(|j| (ch.unit[j], ch.alt[j], ch.opt[j])).collect::<Vec<_>>();
        let sc = h.iter().map(|x| open.map_or_else(|| Score::held(&units(x.anchor), s.skip), |pen| Score::waiting(&units(x.anchor), pen))).collect();
        Session { h, sc, open: open.is_some() }
    }

    fn push(&mut self, row: &[f32]) {
        self.sc.iter_mut().for_each(|s| _ = s.push(row));
    }

    fn frames(&self) -> usize {
        self.sc.first().map_or(0, Score::frames)
    }

    /// The runner-up and the alternative to the top's window are members saying the reader is more than a word away.
    fn decide(&self, ch: &Chain) -> Decision {
        let tot: Vec<f32> = self.sc.iter().map(Score::total).collect();
        let word = |k: usize| ch.word[(self.h[k].anchor + self.sc[k].offset()).min(ch.len() - 1)];
        let best = |ks: &mut dyn Iterator<Item = usize>| ks.max_by(|&x, &y| tot[x].total_cmp(&tot[y]).then(y.cmp(&x)));
        let b = best(&mut (0..tot.len())).unwrap_or(0);
        let away = |k: usize, of: usize| word(k).abs_diff(word(of)) > 1;
        let second = (0..tot.len()).filter(|&k| away(k, b)).map(|k| tot[k]).fold(-1e30, f32::max);
        let alt = best(&mut (1..tot.len()).filter(|&k| away(k, 0))).map(|k| (self.h[k].places().collect(), tot[k]));
        let at = self.h[b].anchor + self.sc[b].offset();
        Decision { open: self.open, frames: self.frames(), filler: self.sc[0].filler(), best: (self.h[b].kind, self.h[b].places().collect(), tot[b], at), second, cont: tot[0], alt }
    }

    /// Softmax over H's totals, each member's share split over its places at its offset; shares under 1e-3 dropped.
    fn targets(&self, n: usize) -> Vec<(usize, f32)> {
        let best = self.sc.iter().map(Score::total).fold(-1e30, f32::max);
        let w: Vec<f32> = self.sc.iter().map(|s| (s.total() - best).exp()).collect();
        let z: f32 = w.iter().sum();
        let mut out = Vec::new();
        for ((h, s), &w) in self.h.iter().zip(&self.sc).zip(&w) {
            if w / z >= 1e-3 {
                let k = 1 + h.equiv.len();
                out.extend(h.places().map(|p| p + s.offset()).filter(|&p| p < n).map(|p| (p, w / z / k as f32)));
            }
        }
        out
    }
}

pub struct Engine {
    pub opts: Opts,
    open: Option<Session>,
    follow: Vec<Session>,
    since: u32,
    veto_run: u32,
    pub(super) lost: bool,
    escape: u32,
    pub(super) land: Vec<(usize, f32)>,
    pub(super) events: Events,
    pub(super) decisions: Vec<Decision>,
}

impl Engine {
    pub fn new(opts: Opts) -> Self {
        Engine { opts, open: None, follow: Vec::new(), since: u32::MAX, veto_run: 0, lost: false, escape: 0, land: Vec::new(), events: Events::default(), decisions: Vec::new() }
    }

    /// Frame `row` with the tracker as the last frame left it: sessions scored, started and decided.
    pub(super) fn frame(&mut self, tk: &Tracker, row: &[f32]) {
        self.events = Events::default();
        self.decisions.clear();
        self.land.clear();
        let ch = tk.chain();
        let phone = row[1..].iter().copied().fold(f32::NEG_INFINITY, f32::max) > PHONE;
        let searching = matches!(tk.state, None | Some(State::Searching));
        let set = |cold: bool| {
            let mut h = Vec::new();
            tk.hypotheses(&mut h);
            if h.is_empty() && cold {
                tk.cold_set(&mut h);
            }
            h
        };
        if let Some(l) = self.opts.land {
            if let Some(s) = &mut self.open {
                s.push(row);
            } else if phone && (searching || tk.silent_frames >= 8 || tk.armed || tk.fire) {
                let h = set(l.cold);
                if !h.is_empty() {
                    let mut s = Session::new(ch, h, Some(l.pen), self.opts.sess());
                    s.push(row);
                    self.open = Some(s);
                }
            }
            if let Some(s) = self.open.as_ref().filter(|s| s.frames() >= l.min.max(1)) {
                let d = s.decide(ch);
                let clear = d.best.2 - d.second >= l.margin && d.llr() >= l.fill;
                if clear {
                    self.land = s.targets(ch.len());
                    self.events.landed = true;
                }
                if clear || s.frames() >= W {
                    self.open = None;
                }
                self.decisions.push(d);
            }
        }
        if self.opts.follows() {
            let ss = self.opts.sess();
            self.follow.iter_mut().for_each(|s| s.push(row));
            self.since = self.since.saturating_add(1);
            if phone && self.since >= ss.every {
                let h = set(true);
                if !h.is_empty() {
                    let mut s = Session::new(ch, h, None, ss);
                    s.push(row);
                    self.follow.push(s);
                    self.since = 0;
                }
            }
            while let Some(i) = self.follow.iter().position(|s| s.frames() >= ss.frames) {
                let d = self.follow.remove(i).decide(ch);
                self.judge(&d, searching);
                self.decisions.push(d);
            }
        }
    }

    fn judge(&mut self, d: &Decision, searching: bool) {
        if let Some(v) = self.opts.veto {
            self.veto_run = if d.alt.as_ref().is_some_and(|a| a.1 - d.cont >= v.tau) { self.veto_run + 1 } else { 0 };
        }
        if let Some(t) = self.opts.lost {
            self.lost = d.llr() < t;
        }
        if let Some(th) = self.opts.escape
            && d.llr() < -th
            && self.escape == 0
            && !searching
        {
            self.escape = ESCAPE_FRAMES;
        }
    }

    /// The frame's jump mass under an escape.
    pub(super) fn lt(&mut self, lt: f32) -> f32 {
        if self.escape == 0 {
            return lt;
        }
        self.escape -= 1;
        self.events.escaping = true;
        if self.opts.dry { lt } else { lt.max(ESCAPE_LT) }
    }

    /// Locked held at Tentative under a veto or while lost.
    pub(super) fn cap(&mut self, state: State) -> State {
        let veto = self.opts.veto.is_some_and(|v| self.veto_run >= v.k);
        if state != State::Locked || !(veto || self.lost) {
            return state;
        }
        self.events.vetoed |= veto;
        self.events.lost |= self.lost;
        if self.opts.dry { state } else { State::Tentative }
    }
}
