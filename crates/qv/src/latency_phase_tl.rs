//! Reading phases' timeline, labelled from the truth and the harness's own energy, never from an arm's output: speech
//! runs on 10 ms energy frames (latency_truth's silence and speech thresholds), sessions split by >= 2 s of silence,
//! the pauses and resumes between runs, the place shown at every frame, and the words read since a silence.
use crate::latency_items::Item;
use crate::latency_prec::Span;
use crate::latency_truth::{energy, thresholds};
use qv_track::Pointer;

/// Grid step (s): one energy frame.
pub const G: f32 = 0.01;
/// A silence this long (frames) ends a session; one at least `PAUSE` long is a pause, and its end a resume.
pub const LONG: usize = 200;
pub const PAUSE: usize = 50;
/// As latency_prec: a stamp up to this far after the time shown may already be heard.
const AHEAD: f32 = 0.3;
/// Words begun this long before a silence (s) still count as read before it (stamps run late, clips start early).
const SLACK: f32 = 0.25;

/// Speech runs [a, b) in frames: frames at or over the silence threshold, at least 60 ms of them, reaching speech level.
pub fn speech(e: &[f32]) -> Vec<(usize, usize)> {
    if e.is_empty() {
        return vec![];
    }
    let (sil, on) = thresholds(e);
    let mut out = Vec::new();
    let mut i = 0;
    while i < e.len() {
        if e[i] < sil {
            i += 1;
            continue;
        }
        let a = i;
        while i < e.len() && e[i] >= sil {
            i += 1;
        }
        if i - a >= 6 && e[a..i].iter().any(|&v| v > on) {
            out.push((a, i));
        }
    }
    out
}

/// Speech after >= 2 s of silence (or the recording's first): its first frame, the end of its last run, the next
/// session's first frame (or the end), and the time words read before it stop (s; −∞ for the first).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Session {
    pub at: usize,
    pub end: usize,
    pub next: usize,
    pub from: f32,
}

/// Sessions, and the silences between runs inside them and between them, [a, b) frames.
pub fn layout(runs: &[(usize, usize)], n: usize) -> (Vec<Session>, Vec<(usize, usize)>) {
    let gaps: Vec<(usize, usize)> = runs.windows(2).map(|w| (w[0].1, w[1].0)).collect();
    let mut sessions: Vec<Session> = Vec::new();
    for (k, r) in runs.iter().enumerate() {
        match sessions.last_mut() {
            Some(s) if gaps[k - 1].1 - gaps[k - 1].0 < LONG => s.end = r.1,
            last => {
                if let Some(s) = last {
                    s.next = r.0;
                }
                let from = if k == 0 { f32::NEG_INFINITY } else { since_from(gaps[k - 1].0) };
                sessions.push(Session { at: r.0, end: r.1, next: n, from });
            }
        }
    }
    (sessions, gaps)
}

/// Words begun from this time on are read after a silence starting at frame `a`.
pub fn since_from(a: usize) -> f32 {
    a as f32 * G - SLACK
}

/// The place shown at each of `n` frames: the last event at or before it.
pub fn shown(ev: &[(f32, Pointer)], n: usize) -> Vec<Option<Pointer>> {
    let (mut k, mut cur) = (0, None);
    (0..n)
        .map(|i| {
            while k < ev.len() && ev[k].0 <= i as f32 * G {
                cur = Some(ev[k].1);
                k += 1;
            }
            cur
        })
        .collect()
}

/// The first span read after a silence that ended at `at` (s; words begun after `from`), and whether speech resumed
/// inside the ayah span before it (it goes on).
fn after(truth: &[Span], from: f32, at: f32) -> (usize, bool) {
    let a = truth.partition_point(|w| w.0 <= from);
    (a, a > 0 && truth[a - 1].2 > truth[a - 1].1 && truth.get(a).is_none_or(|w| w.0 > at + AHEAD))
}

/// The words read after a silence: spans starting in (`from`, `t` + 0.3], or, before any, the next to start; with
/// them the ayah span in progress when the speech resumed at `at` (s) inside it. None after the last word.
pub fn since(truth: &[Span], from: f32, at: f32, t: f32) -> Option<(u32, u32)> {
    let (a, inside) = after(truth, from, at);
    let b = truth.partition_point(|w| w.0 <= t + AHEAD).max(a + 1).min(truth.len());
    let a = a - usize::from(inside);
    (a < b).then(|| truth[a..b].iter().fold((u32::MAX, 0), |(lo, hi), w| (lo.min(w.1), hi.max(w.2))))
}

/// When the words read after a silence begin (s): the first one's start, or `at` when speech resumed inside an ayah
/// span, after the last word, or after that start.
pub fn resume_at(truth: &[Span], from: f32, at: f32) -> f32 {
    match after(truth, from, at) {
        (_, true) => at,
        (a, false) => truth.get(a).map_or(at, |w| w.0.max(at)),
    }
}

/// A word on the window or a word either side.
pub fn on((lo, hi): (u32, u32), word: u32) -> bool {
    word + 1 >= lo && word <= hi + 1
}

pub type Input = (Vec<Span>, Vec<(usize, usize)>, usize);

/// A recording's phase inputs: its truth spans, speech runs and frames; None without truth (EveryAyah's onset-set
/// files, whose words are stamped only at each ayah's first) or for an amateur reading whose clips do not all hold
/// their ayah.
pub fn input(it: &Item, x: &[f32]) -> Option<Input> {
    if (it.kind.amateur() && !it.precise) || it.spans.is_empty() {
        return None;
    }
    let e = energy(x);
    Some((it.spans.clone(), speech(&e), e.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 10 ms energy frames: `segs` of (frames, speech?).
    fn energy_of(segs: &[(usize, bool)]) -> Vec<f32> {
        segs.iter().flat_map(|&(n, s)| std::iter::repeat_n(if s { 60.0 } else { 0.0 }, n)).collect()
    }

    #[test]
    fn speech_runs_split_into_sessions_at_two_seconds_of_silence() {
        let e = energy_of(&[(100, false), (300, true), (80, false), (200, true), (250, false), (150, true), (3, false), (3, true), (400, false)]);
        let runs = speech(&e);
        assert_eq!(runs, vec![(100, 400), (480, 680), (930, 1080)], "a 30 ms blip is no speech");
        let (s, gaps) = layout(&runs, e.len());
        assert_eq!(gaps, vec![(400, 480), (680, 930)]);
        assert_eq!(s.len(), 2, "0.8 s is a pause, 2.5 s a new session");
        assert_eq!((s[0].at, s[0].end, s[0].next, s[0].from), (100, 680, 930, f32::NEG_INFINITY));
        assert_eq!((s[1].at, s[1].end, s[1].next), (930, 1080, e.len()));
        assert!((s[1].from - (6.8 - SLACK)).abs() < 1e-5);
        assert!(speech(&[]).is_empty() && layout(&[], 5).0.is_empty());
    }

    #[test]
    fn the_words_since_a_silence_are_the_next_ones_until_heard() {
        let truth = [(0.0, 10, 10), (1.0, 11, 11), (3.0, 12, 12), (3.5, 13, 13)];
        assert_eq!(since(&truth, 1.5, 2.0, 2.0), Some((12, 12)), "not yet heard: the next word");
        assert_eq!(since(&truth, 1.5, 2.0, 3.4), Some((12, 13)));
        assert_eq!(since(&truth, f32::NEG_INFINITY, 0.1, 0.5), Some((10, 10)));
        assert_eq!(since(&truth, 4.0, 4.5, 5.0), None);
        let ayahs = [(0.0, 10, 14), (5.0, 15, 19)];
        assert_eq!(since(&ayahs, 2.0, 2.5, 2.6), Some((10, 19)), "a pause inside an ayah: it goes on");
        assert_eq!(since(&ayahs, 4.6, 5.2, 5.3), Some((15, 19)), "at its end: the next");
        assert_eq!(since(&ayahs, 6.0, 7.0, 7.0), Some((15, 19)), "inside the last");
        assert_eq!((resume_at(&truth, f32::NEG_INFINITY, 0.4), resume_at(&truth, 1.5, 3.2), resume_at(&truth, 4.0, 4.5)), (0.4, 3.2, 4.5));
        assert_eq!(resume_at(&truth, 1.5, 2.0), 3.0, "the next word's start");
        assert_eq!((resume_at(&ayahs, 2.0, 2.5), resume_at(&ayahs, 4.6, 4.9)), (2.5, 5.0), "inside an ayah: at once");
        assert!(on((12, 13), 11) && on((12, 13), 14) && !on((12, 13), 10) && !on((12, 13), 15));
    }
}
