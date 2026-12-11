//! The matrix's hypothesis-set columns (docs/latency/prompted/plan.md §2): whether the first lock after an onset is on
//! its word (land-ok), whether H holds the truth just before each onset and at each wrong episode's start and 0.5 s
//! before it (cover, from a second replay that builds H at those frames only), and the oracles' counts.
use crate::latency_arms::Arm;
use crate::latency_cause::{self as cause, BEFORE};
use crate::latency_items::Item;
use crate::latency_msrc::Streams;
use crate::latency_mtrace::{print, same};
use crate::latency_oracle::{Counts, Truth};
use crate::latency_replay::{Display, Trace};
use crate::latency_truth::Recording;
use qv_track::hyp::Hyp;
use qv_track::{Chain, Pointer, State};
use std::collections::{BTreeMap, HashMap};

/// Frames an onset's lock is looked for in (2 s), as latency_onset.
const SPAN: usize = 50;

/// (a window reaches the truth ±1, an anchor is on it); None where H is empty.
pub type Cover = Option<(bool, bool)>;

#[derive(Default)]
pub struct HypM {
    /// Per onset: the first word shown Locked after it, other than the one Locked before it, is its word (or up to 3
    /// on, as latency_onset); already Locked on it before: true; no such lock in 2 s: None.
    pub land: Vec<Option<bool>>,
    /// Per onset, H at its last frame out before it: (a window reaches the word ±1, an anchor is on it); None where
    /// H is empty (nothing Locked yet, or no frame out: empty by design, left out of cover).
    pub onsets: Option<Vec<Cover>>,
    /// Per wrong episode: the same at its start and `BEFORE` it.
    pub wrong: Option<Vec<[Cover; 2]>>,
    /// The replay building H showed and sent what the scored one did.
    pub same: bool,
    pub oracle: Option<Counts>,
}

/// Chain words of a recording's words.
fn words(rec: &Recording, chain: &Chain) -> Vec<Option<u32>> {
    let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    rec.words.iter().map(|w| at.get(&w.loc).copied()).collect()
}

pub fn land(rec: &Recording, tr: &Trace) -> Vec<Option<bool>> {
    let idx: HashMap<(u16, u16, u16), usize> = rec.words.iter().enumerate().map(|(i, w)| (w.loc, i)).collect();
    let n = tr.shown.len();
    let locked = |j: usize| tr.shown[j].filter(|p| p.state == State::Locked);
    let on = |p: &Pointer, i: usize| idx.get(&p.loc).is_some_and(|&w| (i..=i + 3).contains(&w));
    rec.onsets
        .iter()
        .map(|o| {
            let j0 = ((((f64::from(o.t) - 0.12) / 0.04).max(0.0)) as usize).min(n);
            let before = (0..j0).rev().find_map(locked);
            if before.is_some_and(|p| on(&p, o.word)) {
                return Some(true);
            }
            (j0..(j0 + SPAN).min(n)).find_map(|j| locked(j).filter(|p| before.is_none_or(|b| b.word != p.word))).map(|p| on(&p, o.word))
        })
        .collect()
}

/// The cover columns of arm `a`'s replay `tr` (messages `msgs`), shown as `d`: the replay redone with H built at the
/// frames sampled. None for the hybrid, which takes no hook.
pub fn cover(s: &Streams, it: &Item, a: &Arm, d: Display, truth: Option<&Truth>, (tr, msgs): (&Trace, &[(usize, Pointer)])) -> Option<HypM> {
    let ch = s.chain;
    let at = |t: f32| cause::frame_at(tr, t);
    let onsets: Vec<(Option<usize>, Option<u32>)> = it.rec.as_ref().map_or(vec![], |r| {
        let w = words(r, ch);
        r.onsets.iter().map(|o| (at(o.t), w[o.word])).collect()
    });
    let starts = if it.precise && !it.spans.is_empty() { cause::starts(msgs, &it.spans, ch, it.surah, it.end) } else { vec![] };
    let frames = onsets.iter().map(|o| o.0).chain(starts.iter().flat_map(|e| [at(e.0), at(e.0 - BEFORE)])).flatten();
    let mut sets: BTreeMap<usize, Vec<Hyp>> = frames.map(|f| (f, Vec::new())).collect();
    let mut seen = |f: usize, t: &qv_track::Tracker| {
        if let Some(h) = sets.get_mut(&f) {
            t.hypotheses(h);
        }
    };
    let (again, _) = s.replay(a, d, truth, Some(&mut seen))?;
    let hit = |f: Option<usize>, truth: (u32, u32)| f.and_then(|f| sets.get(&f)).and_then(|h| cause::covers(ch, h, truth));
    let onsets = onsets.iter().map(|&(f, w)| match w {
        Some(w) => hit(f, (w, w)),
        None => f.and_then(|f| sets.get(&f)).filter(|h| !h.is_empty()).map(|_| (false, false)),
    });
    let onsets = onsets.collect();
    let wrong = starts.iter().map(|e| [hit(at(e.0), cause::truth_at(&it.spans, e.0)), hit(at(e.0 - BEFORE), cause::truth_at(&it.spans, e.0))]).collect();
    Some(HypM { onsets: Some(onsets), wrong: Some(wrong), same: print(&again) == print(tr) && same(&again, tr), ..HypM::default() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency_truth::{Onset, Word};

    #[test]
    fn the_first_new_lock_after_an_onset_decides_its_landing() {
        let loc = |w: u16| (2, 1, w);
        let words = (1..=9).map(|w| Word { loc: loc(w), start: 0.0, end: 0.0 }).collect();
        let on = |t: f32, word: usize| Onset { t, word, pause: 0.5, first: vec![1] };
        let rec = Recording { name: String::new(), samples: vec![], words, onsets: vec![on(1.0, 3), on(3.0, 6), on(5.0, 8), on(7.0, 7)] };
        let p = |w: u16, state: State| Some(Pointer { alts: [0; 6], n_alts: 0, word: u32::from(w), loc: loc(w), letter: 0, state, confidence: 1.0, speed: 10.0, slid: None });
        let mut shown = vec![p(4, State::Locked); 250];
        // 1 s (2:1:4): Locked on it before the onset. 3 s (2:1:7): Locked before on 2:1:5, Paused, Locked on it again
        // (no new lock), then on 2:1:7. 5 s (2:1:9): the next lock is far off. 7 s (2:1:8): nothing new Locked in 2 s.
        shown[60..70].fill(p(5, State::Locked));
        shown[70..80].fill(p(5, State::Paused));
        shown[80..85].fill(p(5, State::Locked));
        shown[85..120].fill(p(7, State::Locked));
        shown[120..135].fill(p(1, State::Tentative));
        shown[135..250].fill(p(3, State::Locked));
        let tr = Trace { shown, ..Trace::default() };
        assert_eq!(land(&rec, &tr), vec![Some(true), Some(true), Some(false), None]);
    }
}
