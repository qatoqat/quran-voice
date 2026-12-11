//! The hypothesis set H(t) of the prompted line (docs/latency/prompted/plan.md §1): chain windows the reader may be
//! in next, built from the tracker's state after a frame and the chain alone. Building it reads the tracker and
//! changes nothing.
use crate::{BLOCK, Chain, State, Tracker};
use std::ops::Range;

mod more;
pub mod pd;
mod pd_opts;
mod pd_tracker;
mod s1;
#[cfg(test)]
mod more_tests;
#[cfg(test)]
mod pd_tests;
#[cfg(test)]
pub(crate) mod tests;

pub use more::Opts;
pub use s1::{Score, W, score};

/// Chain positions a window holds from its anchor.
pub const L: usize = 12;
/// Size caps after dedup: while following, and at an onset or while Searching.
pub const K_LOCKED: usize = 24;
pub const K_OPEN: usize = 40;
/// At most this many look-alike continuations, live modes, and jump landings.
const TWINS: usize = 4;
const MODES: usize = 4;
const JUMPS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Cont,
    SkipWord,
    Repeat,
    BackWord,
    Restart,
    NextAyah,
    SkipAyah,
    BackAyah,
    Twin,
    Mode,
    Formula,
    Jump,
    /// The switchable members (`Opts`): a surah opening after the basmala, the same phrase said nearby, an ayah holding
    /// filter mass.
    Opening,
    Echo,
    Massed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hyp {
    pub kind: Kind,
    pub anchor: usize,
    /// Other places whose window reads the same: audio cannot separate them, so they share one score ("equivalent").
    pub equiv: Vec<usize>,
}

impl Hyp {
    pub fn places(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(self.anchor).chain(self.equiv.iter().copied())
    }

    /// The scorer's units from the anchor: (unit, second unit, optional).
    pub fn units(&self, ch: &Chain) -> Vec<(u8, u8, bool)> {
        window(ch, self.anchor).map(|j| (ch.unit[j], ch.alt[j], ch.opt[j])).collect()
    }
}

pub fn window(ch: &Chain, anchor: usize) -> Range<usize> {
    anchor..(anchor + L).min(ch.len())
}

impl Tracker {
    /// H for the next frame (`out` cleared first), with the switchable members QV_X_HYP_* turn on. Empty before
    /// anything was ever Locked (a true cold start).
    pub fn hypotheses(&self, out: &mut Vec<Hyp>) {
        self.hypotheses_with(&self.exp.hyp, out);
    }

    /// `hypotheses` with these switchable members instead.
    pub fn hypotheses_with(&self, o: &Opts, out: &mut Vec<Hyp>) {
        out.clear();
        if self.last_locked.is_none() || self.chain.is_empty() {
            return;
        }
        let ch = &self.chain;
        let (j, n) = (self.top, ch.len());
        let w = ch.word[j] as usize;
        let v = ch.verse[w] as usize;
        let searching = matches!(self.state, None | Some(State::Searching));
        let onset = self.silent_frames >= 8 || self.armed || self.fire;
        let open = searching || onset;
        let mut set = Set { ch, ctx: &self.ctx, out, cap: if open { K_OPEN } else { K_LOCKED }, formula: ch.loc[w].0 == 0 };
        set.add(Kind::Cont, j);
        let ws = |w: usize| ch.word_start.get(w).map(|&p| p as usize);
        let vs = |v: usize| ch.verse_first_word.get(v).and_then(|&w| ws(w as usize));
        // The start form after a pause reads hamzat al-wasl; read on without one, the word starts after it.
        let wasl_form = |p: usize| (p..n).find(|&k| !ch.wasl[k] || ch.word[k] != ch.word[p]).unwrap_or(p);
        for (kind, p) in [(Kind::SkipWord, ws(w + 2)), (Kind::SkipWord, ws(w + 3)), (Kind::Repeat, ws(w)), (Kind::BackWord, w.checked_sub(1).and_then(ws)), (Kind::Restart, vs(v))] {
            set.chain_add(kind, p);
        }
        for (kind, p) in [(Kind::NextAyah, vs(v + 1)), (Kind::SkipAyah, vs(v + 2))] {
            set.chain_add(kind, p);
            set.chain_add(kind, p.map(wasl_form));
        }
        for back in 1..=3 {
            set.chain_add(Kind::BackAyah, v.checked_sub(back).and_then(vs));
        }
        for p in self.twins_near(j) {
            set.add(Kind::Twin, p);
        }
        for p in self.modes(j) {
            set.add(Kind::Mode, p);
        }
        if self.end_pause.is_some() {
            // As `jumps`: the basmala and the takbir only at a surah's end.
            let s = ch.loc[w].0;
            let surah_end = ch.verse_first_word.get(v + 1).is_none_or(|&x| ch.loc[x as usize].0 != s);
            let basmala = (surah_end && ch.loc[ch.word[self.basmala_start] as usize] == (1, 1, 1)).then_some(self.basmala_start);
            let takbir = self.takbirs.iter().filter(|_| surah_end && s >= 92).map(|t| t.0);
            for p in self.closings.iter().copied().chain(self.ist.map(|i| i.0)).chain(basmala).chain(takbir) {
                set.add(Kind::Formula, p);
            }
        }
        if open {
            let mut js = Vec::new();
            self.jumps(w as u32, 1.0, searching, onset, &mut js);
            js.sort_unstable_by_key(|x| x.0);
            let mut merged: Vec<(usize, f32)> = Vec::new();
            for (p, m) in js {
                match merged.last_mut() {
                    Some(last) if last.0 == p => last.1 += m,
                    _ => merged.push((p, m)),
                }
            }
            merged.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            // The heaviest landings the set does not hold yet.
            let mut added = 0;
            for &(p, _) in &merged {
                if added == JUMPS {
                    break;
                }
                added += usize::from(set.add(Kind::Jump, p));
            }
        }
        self.more(o, &mut set, (j, w, v));
    }

    /// Look-alike continuations of a shared run ending within 24 positions of `j` (or 4 behind it), by the twin's
    /// entry prior.
    fn twins_near(&self, j: usize) -> Vec<usize> {
        let (lo, hi) = (j.saturating_sub(4) as u32, (j + 24) as u32);
        let from = self.slides.partition_point(|s| s.0 < lo);
        let mut t: Vec<usize> = self.slides[from..].iter().take_while(|s| s.0 <= hi).map(|s| s.1 as usize).collect();
        let entry = |p: usize| self.chain.entry[self.chain.word[p] as usize];
        t.sort_by(|&a, &b| entry(b).total_cmp(&entry(a)).then(a.cmp(&b)));
        t.dedup();
        t.truncate(TWINS);
        t
    }

    /// The shown place's equivalent words (at their best position), then the filter's other modes: each block's
    /// largest alpha above 1e-4, more than 30 positions from `j`, those reading as `j` so far first, then largest.
    fn modes(&self, j: usize) -> Vec<usize> {
        let ch = &self.chain;
        let best_in = |w: u32| {
            let s = ch.word_start[w as usize] as usize;
            let e = ch.word_start.get(w as usize + 1).map_or(ch.len(), |&x| x as usize);
            (s..e).max_by(|&a, &b| self.alpha[a].total_cmp(&self.alpha[b]).then(b.cmp(&a))).unwrap_or(s)
        };
        let mut out: Vec<usize> = self.shown.map_or(vec![], |p| p.alts[..p.n_alts as usize].iter().map(|&w| best_in(w)).collect());
        let mut cands: Vec<(f32, usize)> = Vec::new();
        for (b, &hi) in self.block_max.iter().enumerate() {
            if hi <= 1e-4f32.to_bits() {
                continue;
            }
            let from = b * BLOCK;
            let to = (from + BLOCK).min(ch.len());
            if let Some(p) = self.alpha[from..to].iter().rposition(|a| a.to_bits() == hi).map(|k| from + k)
                && p.abs_diff(j) > 30
            {
                cands.push((self.alpha[p], p));
            }
        }
        // Equivalents (the top's context) first.
        let eq = |p: usize| self.ctx[p] == self.ctx[j];
        cands.sort_by(|a, b| eq(b.1).cmp(&eq(a.1)).then(b.0.total_cmp(&a.0)).then(a.1.cmp(&b.1)));
        for (_, p) in cands {
            if !out.contains(&p) {
                out.push(p);
            }
        }
        out.truncate(MODES);
        out
    }
}

/// H being built: windows deduplicated by context hash and text, up to `cap` distinct ones.
struct Set<'a> {
    ch: &'a Chain,
    ctx: &'a [u64],
    out: &'a mut Vec<Hyp>,
    cap: usize,
    /// The top is on a formula outside the mushaf: chain neighbours there are not the reading's.
    formula: bool,
}

impl Set<'_> {
    /// A place from the chain's geometry: none into a formula from the mushaf.
    fn chain_add(&mut self, kind: Kind, p: Option<usize>) {
        if let Some(p) = p.filter(|&p| p < self.ch.len() && (self.formula || self.ch.loc[self.ch.word[p] as usize].0 != 0)) {
            self.add(kind, p);
        }
    }

    /// Whether `p` made a new hypothesis.
    fn add(&mut self, kind: Kind, p: usize) -> bool {
        let ch = self.ch;
        if p >= ch.len() {
            return false;
        }
        let a = window(ch, p);
        let text = |r: Range<usize>| r.map(move |k| (ch.unit[k], ch.alt[k]));
        let same = |q: usize| {
            let b = window(ch, q);
            b.len() == a.len() && self.ctx[b.end - 1] == self.ctx[a.end - 1] && text(b).eq(text(a.clone()))
        };
        if let Some(h) = self.out.iter_mut().find(|h| same(h.anchor)) {
            if h.places().all(|q| q != p) {
                h.equiv.push(p);
            }
            false
        } else if self.out.len() < self.cap {
            self.out.push(Hyp { kind, anchor: p, equiv: Vec::new() });
            true
        } else {
            false
        }
    }
}
