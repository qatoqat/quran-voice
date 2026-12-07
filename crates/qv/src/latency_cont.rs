//! Continuous-word latency and cold start (critic A.5). Zaib word stamps run late; each reciter's bias is the median
//! of (stamp − energy onset) over its onsets after silence, and every stamped word start, inside running recitation
//! too, is re-timed by it. Cold start: from a recording's first sound to the first correct Locked place.
use crate::latency_replay::Trace;
use crate::latency_truth::{Loc, Word, onsets};
use qv_track::{Pointer, State};
use std::collections::HashMap;

const F: f64 = 0.04;
/// Frames searched after a word start: 2 s.
const SPAN: usize = 50;
/// The latency a word not Locked within the span is counted at (s).
pub const MISSED: f64 = SPAN as f64 * F;

/// Each energy onset after ≥ 250 ms of silence paired with the stamped word starting nearest it in [o − 0.2, o + 1.0]
/// (`known` words only): the stamps' lateness (start − onset, s), and which words start after a pause.
pub fn offsets(e: &[f32], words: &[Word], known: impl Fn(Loc) -> bool) -> (Vec<f32>, Vec<bool>) {
    let mut paused = vec![false; words.len()];
    let mut late = Vec::new();
    for (f, _) in onsets(e) {
        let o = f as f32 / 100.0;
        let near = words.iter().enumerate().filter(|(_, w)| o - 0.2 <= w.start && w.start <= o + 1.0 && known(w.loc));
        if let Some((i, w)) = near.min_by(|a, b| (a.1.start - o).abs().total_cmp(&(b.1.start - o).abs())) {
            late.push(w.start - o);
            paused[i] = true;
        }
    }
    (late, paused)
}

/// Median and quartiles of a reciter's offsets (s).
pub fn bias(late: &[f32]) -> (f32, f32, f32) {
    if late.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let q = |p| crate::latency_truth::percentile(late, p);
    (q(50.0), q(25.0), q(75.0))
}

/// Latency (s) from each re-timed word start to the first frame out with the place shown Locked on that word or up
/// to 3 on, and whether the word starts after a pause, for every word: one shown already before its start (`pre`)
/// waited 0, one not Locked within 2 s (`missed`) is counted at 2 s.
#[derive(Default)]
pub struct Cont {
    pub lat: Vec<(f64, bool)>,
    pub pre: usize,
    pub missed: usize,
    pub words: usize,
}

pub fn continuous(tr: &Trace, words: &[Word], paused: &[bool], bias: f32, known: impl Fn(Loc) -> bool) -> Cont {
    let idx: HashMap<Loc, usize> = words.iter().enumerate().map(|(i, w)| (w.loc, i)).collect();
    let n = tr.shown.len();
    let on = |j: usize, i: usize| tr.shown[j].is_some_and(|p| p.state == State::Locked && idx.get(&p.loc).is_some_and(|&w| (i..=i + 3).contains(&w)));
    let mut c = Cont::default();
    for (i, w) in words.iter().enumerate().filter(|(_, w)| w.start.is_finite() && known(w.loc)) {
        let t = f64::from(w.start - bias);
        let j0 = (((t - 0.12) / F).max(0.0) as usize).min(n);
        if j0 >= n {
            continue;
        }
        c.words += 1;
        if j0 > 0 && on(j0 - 1, i) {
            c.pre += 1;
            c.lat.push((0.0, paused[i]));
            continue;
        }
        match (j0..(j0 + SPAN).min(n)).find(|&j| on(j, i)) {
            Some(j) => c.lat.push((tr.release[j] as f64 / 16000.0 - t, paused[i])),
            None => {
                c.missed += 1;
                c.lat.push((MISSED, paused[i]));
            }
        }
    }
    c
}

/// Seconds from `first` (the first sound) to the first frame out shown Locked on a place `correct` at its release
/// time (s); None if never.
pub fn cold(tr: &Trace, first: f32, correct: impl Fn(f32, &Pointer) -> bool) -> Option<f64> {
    tr.shown.iter().zip(&tr.release).find_map(|(p, &r)| {
        let t = r as f32 / 16000.0;
        p.filter(|p| p.state == State::Locked && t >= first && correct(t, p)).map(|_| f64::from(t - first))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qv_track::Pointer;

    fn at(word: u16, state: State) -> Option<Pointer> {
        Some(Pointer { alts: [0; 6], n_alts: 0, word: u32::from(word), loc: (1, 1, word), letter: 0, state, confidence: 1.0, speed: 10.0, slid: None })
    }

    fn trace(shown: Vec<Option<Pointer>>, lag: usize) -> Trace {
        let n = shown.len();
        Trace { release: (0..n).map(|f| (f + 1 + lag) * 640).collect(), changed: vec![true; n], best: vec![0; n], logp: vec![], msgs: vec![], shown }
    }

    fn word(w: u16, start: f32) -> Word {
        Word { loc: (1, 1, w), start, end: start + 0.4 }
    }

    #[test]
    fn stamps_late_by_the_bias_are_re_timed_and_words_shown_early_are_pre() {
        // Word 1 starts at 0.4 s (stamped 0.64), word 2 at 0.8 (stamped 1.04); Locked on 1 from frame 15, on 2 from 25.
        let words = [word(1, 0.64), word(2, 1.04)];
        let shown: Vec<_> = (0..40).map(|f| if f < 15 { at(9, State::Searching) } else if f < 25 { at(1, State::Locked) } else { at(2, State::Locked) }).collect();
        let c = continuous(&trace(shown.clone(), 0), &words, &[true, false], 0.24, |_| true);
        assert_eq!((c.words, c.pre, c.missed), (2, 0, 0));
        assert!((c.lat[0].0 - (16.0 * 0.04 - 0.4)).abs() < 1e-6 && c.lat[0].1);
        assert!((c.lat[1].0 - (26.0 * 0.04 - 0.8)).abs() < 1e-6 && !c.lat[1].1);
        let early = continuous(&trace(shown, 0), &words, &[true, false], 0.0, |_| true);
        assert_eq!(early.pre, 0, "a later stamp only lengthens the wait");
        let ahead: Vec<_> = (0..40).map(|_| at(2, State::Locked)).collect();
        let pre = continuous(&trace(ahead, 0), &words, &[true, false], 0.24, |_| true);
        assert_eq!((pre.pre, pre.lat.iter().map(|l| l.0).collect::<Vec<_>>()), (2, vec![0.0, 0.0]), "shown early: no wait");
        let never: Vec<_> = (0..90).map(|_| at(9, State::Locked)).collect();
        let m = continuous(&trace(never, 0), &words, &[true, false], 0.24, |_| true);
        assert_eq!((m.missed, m.lat.iter().map(|l| l.0).collect::<Vec<_>>()), (2, vec![MISSED, MISSED]), "missed: counted at 2 s");
    }

    #[test]
    fn cold_start_waits_for_a_correct_lock() {
        let shown: Vec<_> = (0..30).map(|f| if f < 10 { at(5, State::Locked) } else if f < 20 { at(1, State::Tentative) } else { at(1, State::Locked) }).collect();
        let tr = trace(shown, 2);
        let got = cold(&tr, 0.2, |_, p| p.loc.2 == 1).unwrap();
        assert!((got - (23.0 * 0.04 - 0.2)).abs() < 1e-6, "{got}");
        assert_eq!(cold(&tr, 0.2, |_, p| p.loc.2 == 3), None);
    }

    #[test]
    fn offsets_pair_onsets_with_the_nearest_known_stamp() {
        let mut e = vec![0.0f32; 40];
        e.extend(vec![60.0; 100]);
        let words = [word(1, 0.1), word(2, 0.65), word(3, 1.2)];
        let (late, paused) = offsets(&e, &words, |_| true);
        assert_eq!(paused, vec![false, true, false]);
        assert!((late[0] - 0.25).abs() < 1e-6);
        assert_eq!(bias(&[0.1, 0.3, 0.2]).0, 0.2);
    }
}
