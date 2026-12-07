//! N3 (docs/research/nn-frontier.md): one model's rows at two lookaheads, switched frame by frame on the tracker's
//! belief. Frame f comes from the fast (smaller R) rows while the place shown after frame f − 1 is sure, from the
//! slow rows otherwise. A switch waits until the gate has wanted it for `hyst` frames and both streams were blank over
//! the last `quiet` frames each has out by then, so a CTC spike is neither taken twice nor lost at the seam. Each row
//! comes out by its own stream's release law.
use crate::latency_replay::{Display, Follow, Law, Row, Trace};
use qv_track::{Chain, Pointer, State, Tracker};
use std::path::PathBuf;

/// `gate=TAU[,HYST[,QUIET[,STATES]]]` after a `--post-arm`'s step: sure is shown in STATES (l: Locked; lp: Locked or
/// Paused) with top-cluster margin 2c − 1 ≥ TAU (c = `Pointer::confidence`). The fast rows' dir and R lead the arm's
/// `DIR_FAST|DIR_SLOW` and `R_FAST|R_SLOW`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gate {
    pub fast_dir: PathBuf,
    pub fast_r: usize,
    pub tau: f32,
    pub hyst: usize,
    pub quiet: usize,
    pub paused: bool,
}

impl Gate {
    pub fn parse(spec: &str, fast_dir: &str, fast_r: usize) -> Result<Gate, String> {
        let bad = || format!("gate={spec}: TAU[,HYST[,QUIET[,l|lp]]]");
        let v: Vec<&str> = spec.split(',').collect();
        let num = |k: usize, d: usize| v.get(k).map_or(Ok(d), |s| s.parse().map_err(|_| bad()));
        let paused = match v.get(3).copied() {
            None | Some("l") => false,
            Some("lp") => true,
            _ => return Err(bad()),
        };
        if v.len() > 4 {
            return Err(bad());
        }
        Ok(Gate { fast_dir: fast_dir.into(), fast_r, tau: v[0].parse().map_err(|_| bad())?, hyst: num(1, 3)?, quiet: num(2, 1)?, paused })
    }

    pub fn sure(&self, p: Option<Pointer>) -> bool {
        p.is_some_and(|p| (p.state == State::Locked || (self.paused && p.state == State::Paused)) && 2.0 * p.confidence - 1.0 >= self.tau)
    }

    pub fn spell(&self) -> String {
        format!("gate={},{},{},{}", self.tau, self.hyst, self.quiet, if self.paused { "lp" } else { "l" })
    }
}

fn blank(r: &Row) -> bool {
    r[0] > 0.5f32.ln()
}

/// The source chosen frame by frame; starts slow (nothing is sure before the first lock).
pub struct Switch<'a> {
    gate: &'a Gate,
    /// Frames the slow rows trail the fast ones by in release (R_slow − R_fast).
    lag: usize,
    pub fast: bool,
    run: usize,
}

impl<'a> Switch<'a> {
    pub fn new(gate: &'a Gate, slow_r: usize) -> Self {
        Switch { gate, lag: slow_r - gate.fast_r, fast: false, run: 0 }
    }

    /// Frame f's source: `want` the gate's wish from the tracker after frame f − 1. Fast rows < f and slow rows
    /// ≤ f − lag are out by the time fast frame f is.
    pub fn next(&mut self, f: usize, want: bool, fast: &[Row], slow: &[Row]) -> bool {
        self.run = if want == self.fast { 0 } else { self.run + 1 };
        let quiet = (1..=self.gate.quiet).all(|k| f.checked_sub(k).is_none_or(|g| fast.get(g).is_none_or(blank)) && f.checked_sub(k + self.lag - 1).is_none_or(|g| blank(&slow[g])));
        if self.run >= self.gate.hyst.max(1) && quiet {
            (self.fast, self.run) = (want, 0);
        }
        self.fast &= f < fast.len();
        self.fast
    }
}

/// The gated arm through the live tracker, `seen` after each frame; frames out in order, none before the one before.
pub fn follow(chain: &Chain, (fast, slow): (&[Row], &[Row]), (energy, voice): (&[f32], &[f32]), (gate, slow_r): (&Gate, usize), (piece, heard_all, display): (usize, usize, Display), mut seen: impl FnMut(usize, &Tracker)) -> Trace {
    let (fl, sl) = (Law::Frame { r: gate.fast_r }, Law::Frame { r: slow_r });
    let mut follow = Follow::new(chain, piece, display);
    let mut sw = Switch::new(gate, slow_r);
    let mut group: Option<(usize, usize)> = None;
    for f in 0..slow.len().min(energy.len()) {
        let quick = sw.next(f, gate.sure(follow.tracker().current()), fast, slow);
        let needed = if quick { fl.needed(f) } else { sl.needed(f) };
        if needed > heard_all {
            break;
        }
        let heard = (needed.div_ceil(piece) * piece).min(heard_all).max(group.map_or(0, |g| g.0));
        if let Some((h, nd)) = group
            && h != heard
        {
            follow.release(h, nd);
        }
        follow.frame(if quick { &fast[f] } else { &slow[f] }, energy[f], voice[f], heard);
        seen(f, follow.tracker());
        group = Some((heard, needed));
    }
    if let Some((h, nd)) = group {
        follow.release(h, nd);
    }
    follow.trace
}

/// Per frame of a gated replay: taken from the fast rows (where the two differ).
fn sources(tr: &Trace, fast: &[Row], slow: &[Row]) -> Vec<bool> {
    tr.logp.iter().enumerate().map(|(f, r)| fast.get(f).is_some_and(|x| x == r && slow[f] != *r)).collect()
}

/// Frames a gated replay took from the fast rows, and its switches.
pub fn usage(tr: &Trace, fast: &[Row], slow: &[Row]) -> (usize, usize) {
    let src = sources(tr, fast, slow);
    (src.iter().filter(|&&x| x).count(), src.windows(2).filter(|w| w[0] != w[1]).count())
}

/// With QV_GATE_STATS set: a line per gated replay on stderr (arm, mode, item, frames, fast frames, switches, onsets
/// whose first 0.4 s came mostly from the fast rows, onsets).
pub fn log(what: &[&str], tr: &Trace, (fast, slow): (&[Row], &[Row]), onsets: &[f32]) {
    if std::env::var_os("QV_GATE_STATS").is_some() {
        let (src, (q, sw)) = (sources(tr, fast, slow), usage(tr, fast, slow));
        let on = |t: f32| (t / 0.04) as usize;
        let quick = onsets.iter().filter(|&&t| src.get(on(t)..(on(t) + 10).min(src.len())).is_some_and(|w| 2 * w.iter().filter(|&&x| x).count() > w.len())).count();
        eprintln!("gate\t{}\t{}\t{q}\t{sw}\t{quick}\t{}", what.join("\t"), tr.logp.len(), onsets.len());
    }
}

#[cfg(test)]
#[path = "latency_gate_tests.rs"]
mod tests;
