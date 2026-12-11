//! The matrix's oracle arms (docs/latency/prompted/plan.md §2c): an arm's posteriors replayed through Follow with
//! qv_track's test-only hooks. The oracle knows the truth's identity only, the words recited by the end of each
//! frame's own audio (`Now`), and acts only at the tracker's own events: a landing where its jump lands (its onset, or
//! Searching), a veto where it would show Locked, an escape or an emitted first unit after its own state says so.
use crate::latency_arms::{Arm, PostArm, Src};
use crate::latency_replay::{Display, Law, Row, Trace, follow_law_hooked};
use crate::listen::last_sample;
use qv_track::hyp::{self, Hyp, Kind, W};
use qv_track::{Chain, State, Tracker};
use std::cell::RefCell;
use std::collections::VecDeque;

#[path = "latency_oracle_truth.rs"]
mod truth;
pub use truth::Truth;
use truth::Now;

/// O-escape's frames of Searching's jump mass.
const ESCAPE: u32 = 10;
/// O-emit: frames after the tracker's onset after a pause (until the first unit comes out at P ≥ 0.5), and the
/// onehot's share at weight 1.
const EMIT: u32 = 6;
const EMIT_MIX: f32 = 0.5;
/// O-veto lets a top this many words outside the truth's window lock: its error is timing, not the place chosen.
const TIMING: u32 = 3;

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Kinds {
    pub land: bool,
    /// O-set: land only when the truth is in H.
    pub set: bool,
    pub veto: bool,
    pub escape: bool,
    pub emit: bool,
    /// O-wrong: landing and emission fed H's strongest distractor.
    pub wrong: bool,
    /// Land and emit before anything was Locked too (H is empty there).
    pub cold: bool,
}

#[derive(Clone)]
pub struct Spec {
    pub kinds: Kinds,
    /// The landing's share and (× 0.5) the emission's.
    pub weight: f32,
    pub base: Src,
}

/// `--oracle KINDS[@W][/BASE]`: KINDS joined by '+' from land, set, veto, escape, emit, wrong, cold; BASE a `--post-arm` or
/// A1 (the first post-arm when left out). Each becomes arm O-<spec> after `arms`, replaying the base's posteriors.
pub fn add(specs: &[String], arms: &mut Vec<Arm>, posts: &[PostArm]) -> Result<Vec<Spec>, String> {
    let mut out = Vec::new();
    for s in specs {
        let bad = |why: &str| format!("--oracle {s}: {why}");
        let (rest, base) = s.split_once('/').map_or((s.as_str(), None), |(a, b)| (a, Some(b)));
        let (kinds, weight) = rest.split_once('@').map_or((rest, Ok(1.0)), |(a, w)| (a, w.parse::<f32>()));
        let weight = weight.map_err(|_| bad("@W is a number"))?;
        let mut k = Kinds::default();
        for x in kinds.split('+') {
            let f = match x {
                "land" => &mut k.land,
                "set" => &mut k.set,
                "veto" => &mut k.veto,
                "escape" => &mut k.escape,
                "emit" => &mut k.emit,
                "wrong" => &mut k.wrong,
                "cold" => &mut k.cold,
                _ => return Err(bad("kinds are land, set, veto, escape, emit, wrong, cold")),
            };
            *f = true;
        }
        if k.wrong && !(k.land || k.set || k.emit) {
            (k.land, k.emit) = (true, true);
        }
        let name = base.or(posts.first().map(|p| p.name.as_str())).unwrap_or("A1");
        let at = arms.iter().position(|a| a.name == name && !a.ant_tent && a.blank.is_none() && matches!(a.src, Src::C8 | Src::Post(_))).ok_or_else(|| bad(&format!("no c8 or post arm {name}")))?;
        let b = arms[at].clone();
        let spec_name: &'static str = Box::leak(format!("O-{s}").into_boxed_str());
        let note: &'static str = Box::leak(format!("oracle {kinds} at weight {weight} on {name}'s posteriors (plan.md §2c)").into_boxed_str());
        arms.push(Arm { name: spec_name, src: Src::Oracle(out.len()), note, reuse: None, ..b });
        out.push(Spec { kinds: k, weight, base: b.src });
    }
    Ok(out)
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Counts {
    pub landed: u32,
    pub emitted: u32,
    pub vetoes: u32,
    /// Vetoes of a place shown that was right.
    pub veto_wrong: u32,
    pub escapes: u32,
    /// Frames a lock was shown Tentative as lost (M1's arms, latency_pd).
    pub lost: u32,
}

struct Run<'a> {
    chain: &'a Chain,
    spec: &'a Spec,
    truth: Option<&'a Truth>,
    h: Vec<Hyp>,
    /// The last `W` rows (S1's, ranking O-wrong's distractors).
    rows: VecDeque<Row>,
    /// Emission window: frames left and the unit.
    emit: (u32, u8),
    t: f32,
    vetoed: bool,
    counts: Counts,
}

impl Run<'_> {
    fn before(&mut self, f: usize, t: f32, tk: &mut Tracker, row: &Row) -> Option<Row> {
        self.t = t;
        if self.rows.len() == W {
            self.rows.pop_front();
        }
        self.rows.push_back(*row);
        let (ch, k) = (self.chain, self.spec.kinds);
        // The truth's identity at the end of the frame's own audio, the window at its release.
        let heard = (last_sample(f + 1) as f32 / 16000.0).min(t);
        let now = self.truth?.now(ch, heard, t)?;
        let state = tk.state();
        let searching = matches!(state, None | Some(State::Searching));
        let peak = row[1..].iter().copied().fold(f32::NEG_INFINITY, f32::max) > 0.3f32.ln();
        let lands = (k.land || k.set) && (searching || tk.onset_pending());
        let emits = k.emit && self.emit.0 == 0 && tk.after_pause() && peak;
        // The escape judges the last frame's top, the veto the frame's own (a lock may come straight from Searching).
        let escape = k.escape && now.wrong(tk.best_word()) && matches!(state, Some(State::Locked | State::Tentative)) && !tk.escaping();
        if lands || emits || k.veto || escape {
            tk.hypotheses(&mut self.h);
            let held = held(ch, &self.h, &now);
            // Before anything was Locked H is empty by design: no prompt unless `cold`.
            let warm = k.cold || !self.h.is_empty();
            let target = if k.wrong {
                distractor(ch, &self.h, &now, self.rows.make_contiguous())
            } else {
                (!k.set || held).then(|| ch.word_start[now.aim(tk.best_word()) as usize] as usize)
            };
            let target = target.filter(|_| warm);
            if let Some(p) = target.filter(|_| lands) {
                tk.set_landing(vec![(p, 1.0)], self.spec.weight);
            }
            if let Some(p) = target.filter(|_| emits) {
                self.emit = (EMIT, ch.unit[p]);
            }
            if k.veto && held {
                tk.set_lock_veto(Some((now.ok.0.saturating_sub(TIMING), now.ok.1 + TIMING)));
            }
            if escape && !self.h.iter().flat_map(Hyp::places).any(|q| now.holds(ch.word[q])) {
                tk.set_escape(ESCAPE);
                self.counts.escapes += 1;
            }
        }
        // Until the first unit comes out on its own: what is recovered is a deleted one.
        if row[self.emit.1 as usize] >= 0.5f32.ln() {
            self.emit.0 = 0;
        }
        if self.emit.0 == 0 {
            return None;
        }
        self.emit.0 -= 1;
        let fed = mix(row, self.emit.1, EMIT_MIX * self.spec.weight);
        self.counts.emitted += u32::from(fed.is_some());
        fed
    }

    fn after(&mut self, tk: &Tracker) {
        let e = tk.oracle_events();
        self.counts.landed += u32::from(e.landed);
        if e.vetoed && !self.vetoed {
            self.counts.vetoes += 1;
            let shown = tk.current().map(|p| p.word);
            let right = self.truth.and_then(|tr| tr.now(self.chain, self.t, self.t)).zip(shown).is_some_and(|(now, w)| !now.wrong(w));
            self.counts.veto_wrong += u32::from(right);
        }
        self.vetoed = e.vetoed;
    }
}

/// The truth is a hypothesis audio can tell from the top: held by a member other than the top's (whose equivalents
/// read as the top), every place of it on the truth (equivalents read alike; none can be picked).
fn held(ch: &Chain, h: &[Hyp], now: &Now) -> bool {
    h.iter().filter(|x| x.kind != Kind::Cont).any(|x| x.places().all(|q| now.holds(ch.word[q])))
}

/// H's strongest member by S1 over the last `W` rows, other than the top's and any holding the truth.
fn distractor(ch: &Chain, h: &[Hyp], now: &Now, rows: &[Row]) -> Option<usize> {
    let other = |x: &&Hyp| x.kind != Kind::Cont && !x.places().any(|q| now.holds(ch.word[q]));
    let scored = h.iter().filter(other).map(|x| (hyp::score(&x.units(ch), rows).llr(), x.anchor));
    scored.fold(None, |b: Option<(f32, usize)>, x| if b.is_none_or(|b| x.0 > b.0) { Some(x) } else { b }).map(|x| x.1)
}

/// p' = (1 − e) p + e · onehot(u) where the frame carries non-blank mass above 0.3 (None elsewhere).
fn mix(row: &Row, u: u8, e: f32) -> Option<Row> {
    (1.0 - row[0].exp() > 0.3).then(|| std::array::from_fn(|c| ((1.0 - e) * row[c].exp() + if c == u as usize { e } else { 0.0 }).ln()))
}

/// `spec` over `rows` released by `law`, the truth read from `truth` (none: the base arm's replay); `seen` as
/// follow_law_with's.
pub fn follow(chain: &Chain, rows: &[Row], levels: (&[f32], &[f32]), law: Law, feed: (usize, usize, Display), (spec, truth): (&Spec, Option<&Truth>), mut seen: impl FnMut(usize, &Tracker)) -> (Trace, Counts) {
    let run = RefCell::new(Run { chain, spec, truth, h: Vec::new(), rows: VecDeque::with_capacity(W), emit: (0, 0), t: 0.0, vetoed: false, counts: Counts::default() });
    let tr = follow_law_hooked(chain, rows, levels, law, feed, |f, t, tk, row| run.borrow_mut().before(f, t, tk, row), |f, tk| {
        run.borrow_mut().after(tk);
        seen(f, tk);
    });
    (tr, run.into_inner().counts)
}

#[cfg(test)]
#[path = "latency_oracle_tests.rs"]
mod tests;
