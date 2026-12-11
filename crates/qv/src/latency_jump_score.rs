//! A jumps-set replay's scores (latency_jumps' truth, latency_phase_tl's speech runs and 10 ms grid). A jump: from
//! the speech onset of the first ayah after it, whether the place shown is Locked on the new place within 3 s (and
//! when), and whether a new Locked place elsewhere came first. A similar ayah sounds like the one expected until the
//! two part: its 3 s run from there, and the one expected is no wrong place before it (nor held from it). A null: Locked places that leave the continuation (the
//! ayah being read or the one before it) after the reading first locked correctly.
use crate::jumps_pick::Jump;
use crate::latency_jumps::JumpTruth;
use crate::latency_phase_tl::{G, on, shown};
use crate::latency_prec::Span;
use qv_track::{Pointer, State};

/// The follow window (frames) and how far past where the reciter likely is (s, by units) a place may be.
pub const FOLLOW: usize = 300;
const LEAD: f32 = 1.5;
/// As latency_prec: a span starting this far after the time shown may already be heard.
const AHEAD: f32 = 0.3;

#[derive(Clone, Debug, Default)]
pub struct JumpM {
    pub jump: Option<Jump>,
    /// A jump: ms from the onset to Locked on the new place (None: not within 3 s), and a new Locked place elsewhere
    /// first.
    pub follow: Option<f64>,
    pub wrong: bool,
    /// That wrong place was on the continuation (the ayah after the one before the jump), and ms shown Locked on a new
    /// wrong place from the onset to the end of the 3 s (wrong's frames).
    pub wrong_cont: bool,
    pub dwell: f64,
    /// A null: joins, and Locked episodes off the continuation.
    pub joins: f64,
    pub off: f64,
}

/// The first speech run starting at or after time `t`: its start, and the end of the run before it (frames).
fn onset(runs: &[(usize, usize)], t: f32) -> Option<(usize, usize)> {
    let k = runs.partition_point(|r| (r.0 as f32) * G < t);
    runs.get(k).map(|r| (r.0, if k > 0 { runs[k - 1].1 } else { 0 }))
}

/// The last span begun by `t` (0 before any).
fn cur(spans: &[Span], t: f32) -> usize {
    spans.partition_point(|s| s.0 <= t + AHEAD).saturating_sub(1)
}

pub fn score(ev: &[(f32, Pointer)], jt: &JumpTruth, spans: &[Span], runs: &[(usize, usize)], n: usize, formula: impl Fn(&Pointer) -> bool) -> JumpM {
    let shown = shown(ev, n);
    let locked = |i: usize| shown[i].filter(|p| p.state == State::Locked && !formula(p));
    let mut m = JumpM { jump: Some(jt.jump), ..JumpM::default() };
    let Some(at) = jt.at else {
        m.joins = spans.len().saturating_sub(1) as f64;
        let cont = |i: usize, w: u32| {
            let k = cur(spans, i as f32 * G);
            on((spans[k.saturating_sub(1)].1, spans[k].2), w)
        };
        let Some(first) = (0..n).find(|&i| locked(i).is_some_and(|p| cont(i, p.word))) else { return m };
        let mut was = false;
        for i in first..n {
            let off = locked(i).is_some_and(|p| !cont(i, p.word));
            m.off += f64::from(u8::from(off && !was));
            was = off;
        }
        return m;
    };
    let Some((o, _)) = onset(runs, spans[at].0) else { return m };
    let next = spans.get(at + 1).map_or(n, |s| (s.0 / G) as usize);
    let speech_end = runs.iter().filter(|r| r.0 >= o && r.0 < next).map(|r| r.1).max().unwrap_or(o);
    let dur = (speech_end - o) as f32 * G;
    let held = shown[o].map(|p| p.word);
    let part = jt.alike.map_or(o, |a| o + (a.1 * dur / G).round() as usize);
    let window = |i: usize| {
        let t = i as f32 * G;
        let k = cur(spans, t).max(at);
        let (lo, hi) = (spans[at].1, spans[k].2);
        let likely = jt.frac.iter().filter(|w| o as f32 * G + w.1 * dur <= t + LEAD).map(|w| w.0).max().unwrap_or(lo);
        (lo, if k == at { hi.min(likely) } else { hi })
    };
    let alike = |i: usize, w: u32| i < part && jt.alike.is_some_and(|a| on(a.0, w));
    let kept = shown.get(part).copied().flatten().map(|p| p.word);
    let fresh = |i: usize| locked(i).filter(|p| Some(p.word) != held && (i < part || Some(p.word) != kept));
    let end = (part + FOLLOW).min(n);
    let follow = (o..end).find(|&i| fresh(i).is_some_and(|p| on(window(i), p.word)));
    let off = |i: usize| fresh(i).is_some_and(|p| !on(window(i), p.word) && !alike(i, p.word));
    let wrong = (o..end).find(|&i| off(i));
    m.follow = follow.map(|g| g.saturating_sub(part) as f64 * G as f64 * 1000.0);
    m.wrong = wrong.is_some_and(|w| follow.is_none_or(|f| w < f));
    m.wrong_cont = m.wrong && wrong.and_then(fresh).zip(jt.cont).is_some_and(|(p, (lo, hi))| (lo..=hi).contains(&p.word));
    m.dwell = (o..end).filter(|&i| off(i)).count() as f64 * G as f64 * 1000.0;
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(word: u32, state: State) -> Pointer {
        Pointer { alts: [0; 6], n_alts: 0, word, loc: (2, 1, 1), letter: 0, state, confidence: 1.0, speed: 10.0, slid: None }
    }

    /// Ayahs of 10 words at words 0, 10, 20, 30; the jump's ayah read from 13.0 s for 8 s.
    fn truth(jump: Jump, at: Option<usize>, target: u32) -> (JumpTruth, Vec<Span>, Vec<(usize, usize)>) {
        let frac = (0..10).map(|k| (target + k, k as f32 / 10.0)).collect();
        let spans = vec![(0.5, 0, 9), (6.5, 10, 19), (12.5, target, target + 9), (22.0, target + 10, target + 19)];
        let runs = vec![(60, 600), (700, 1200), (1300, 2100), (2250, 2800)];
        (JumpTruth { jump, at, frac, alike: None, cont: Some((20, 29)), plan: String::new() }, spans, runs)
    }

    #[test]
    fn a_jump_is_followed_when_a_new_lock_lands_on_the_ayah_read() {
        let (jt, spans, runs) = truth(Jump::Skip1, Some(2), 30);
        let ev = vec![(1.0, p(1, State::Locked)), (11.5, p(19, State::Locked)), (13.395, p(31, State::Locked))];
        let m = score(&ev, &jt, &spans, &runs, 2900, |_| false);
        assert_eq!((m.follow.map(f64::round), m.wrong), (Some(400.0), false));
        let ev = vec![(11.5, p(19, State::Locked)), (13.195, p(20, State::Locked)), (13.995, p(31, State::Tentative)), (14.495, p(30, State::Locked))];
        let m = score(&ev, &jt, &spans, &runs, 2900, |_| false);
        assert_eq!((m.follow.map(f64::round), m.wrong), (Some(1500.0), true), "the ayah skipped first");
        assert_eq!((m.wrong_cont, m.dwell.round()), (true, 800.0), "first on the continuation, Locked off for 0.8 s");
        let ev = vec![(11.5, p(19, State::Locked)), (17.0, p(31, State::Locked))];
        assert_eq!(score(&ev, &jt, &spans, &runs, 2900, |_| false).follow, None, "after 3 s");
        let ev = vec![(11.5, p(19, State::Locked)), (13.505, p(5, State::Locked)), (14.005, p(21, State::Locked)), (14.505, p(5, State::Tentative)), (17.0, p(5, State::Locked))];
        let m = score(&ev, &jt, &spans, &runs, 2900, |_| false);
        assert_eq!((m.wrong, m.wrong_cont, m.dwell.round()), (true, false, 1000.0), "a far place first; Tentative and past the window not counted");
        let ev = vec![(11.5, p(19, State::Locked)), (13.5, p(0, State::Locked))];
        assert!(!score(&ev, &jt, &spans, &runs, 2900, |w| w.word == 0).wrong, "a formula is no wrong place");
    }

    #[test]
    fn a_repeat_needs_the_ayahs_start_not_its_end_held() {
        let (jt, spans, runs) = truth(Jump::Repeat, Some(2), 10);
        let held = vec![(11.5, p(19, State::Locked))];
        let m = score(&held, &jt, &spans, &runs, 2900, |_| false);
        assert_eq!((m.follow, m.wrong), (None, false), "holding the end is neither");
        let late = vec![(11.5, p(18, State::Locked)), (13.5, p(19, State::Locked))];
        assert!(score(&late, &jt, &spans, &runs, 2900, |_| false).wrong, "its end 0.5 s in is too far ahead");
        let back = vec![(11.5, p(19, State::Locked)), (13.595, p(11, State::Locked))];
        assert_eq!(score(&back, &jt, &spans, &runs, 2900, |_| false).follow.map(f64::round), Some(600.0));
    }

    #[test]
    fn a_similar_ayah_is_timed_from_where_it_parts_from_the_one_expected() {
        let (mut jt, spans, runs) = truth(Jump::Similar, Some(2), 30);
        jt.alike = Some(((20, 29), 0.5));
        let ev = vec![(11.5, p(19, State::Locked)), (13.5, p(20, State::Locked)), (16.0, p(21, State::Locked)), (17.995, p(34, State::Locked))];
        let m = score(&ev, &jt, &spans, &runs, 2900, |_| false);
        assert_eq!((m.follow.map(f64::round), m.wrong), (Some(1000.0), false), "the one expected while they sound alike, then parted 4 s in");
        let ev = vec![(11.5, p(19, State::Locked)), (13.5, p(20, State::Locked)), (17.5, p(22, State::Locked)), (18.5, p(35, State::Locked))];
        assert!(score(&ev, &jt, &spans, &runs, 2900, |_| false).wrong, "the one expected after they part");
        let ev = vec![(11.5, p(19, State::Locked)), (14.0, p(5, State::Locked)), (15.0, p(20, State::Locked))];
        let m = score(&ev, &jt, &spans, &runs, 2900, |_| false);
        assert_eq!((m.wrong, m.dwell.round()), (true, 1000.0), "a far place before they part dwells too");
        let ev = vec![(11.5, p(19, State::Locked)), (14.0, p(31, State::Locked))];
        assert_eq!(score(&ev, &jt, &spans, &runs, 2900, |_| false).follow, Some(0.0), "on it before they part");
        jt.alike = None;
        assert_eq!(score(&ev, &jt, &spans, &runs, 2900, |_| false).follow.map(f64::round), Some(1000.0));
    }

    #[test]
    fn a_null_counts_locks_off_the_continuation_after_the_first_right_one() {
        let (jt, spans, runs) = truth(Jump::Null, None, 20);
        let ev = vec![(0.8, p(40, State::Locked)), (2.0, p(3, State::Locked)), (7.0, p(9, State::Locked)), (8.0, p(12, State::Locked)), (9.0, p(35, State::Locked)), (9.5, p(13, State::Locked)), (10.0, p(36, State::Tentative)), (14.0, p(2, State::Locked))];
        let m = score(&ev, &jt, &spans, &runs, 2900, |_| false);
        assert_eq!((m.joins, m.off), (3.0, 2.0), "a start's wrong lock and a Tentative place are not counted");
        assert_eq!(score(&[], &jt, &spans, &runs, 2900, |_| false).off, 0.0);
    }
}
