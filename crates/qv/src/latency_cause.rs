//! Why the place shown is Locked on a wrong word (docs/latency/prompted/plan.md §2, E0 (a)(b)): each latency_prec
//! wrong episode gets one cause, and the hypothesis set (`qv_track::hyp`) built at its start and 0.5 s before it is
//! checked for the truth.
use crate::latency_prec::{self as prec, Span};
use crate::latency_replay::Trace;
use qv_track::hyp::{Hyp, window};
use qv_track::{Chain, Pointer, State};

/// As latency_prec: a stamp up to this far after the time shown may already be heard.
const AHEAD: f32 = 0.3;
/// A wrong lock this soon after a jump (s) is the jump's.
const AFTER_JUMP: f32 = 2.0;
/// Coverage is sampled at the episode's start and this long before it (s).
pub const BEFORE: f32 = 0.5;

/// Tested in this order; the first that holds is the episode's cause.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cause {
    /// The stamps stepped back (a reciter's restart) and the place shown is on the words read again: right, scored
    /// wrong by latency_prec's window (a truth artifact).
    Restart,
    /// The display ran past the filter's best word, which is right (the lead, a forecast).
    Ahead,
    /// The words shown read as the truth's over the last 12 units, or a look-alike continuation joins them.
    Twin,
    NextAyah,
    PrevAyah,
    /// The truth's ayah, more than a word off.
    SameAyah,
    /// Within 2 s after the filter's best word jumped (more than 2 words) or a place was found from Searching.
    AfterJump,
    Other,
}

pub const CAUSES: [Cause; 8] = [Cause::NextAyah, Cause::PrevAyah, Cause::SameAyah, Cause::Twin, Cause::AfterJump, Cause::Ahead, Cause::Other, Cause::Restart];

impl Cause {
    pub fn name(self) -> &'static str {
        match self {
            Cause::Restart => "restart (artifact)",
            Cause::Ahead => "running ahead",
            Cause::Twin => "twin / equal text",
            Cause::NextAyah => "adjacent ayah ahead",
            Cause::PrevAyah => "adjacent ayah behind",
            Cause::SameAyah => "same ayah >1 word",
            Cause::AfterJump => "<=2 s after a jump",
            Cause::Other => "other",
        }
    }
}

/// The chain's context hashes and look-alike edges (both ways, by first word), computed once.
pub struct Text {
    pub ctx: Vec<u64>,
    edges: Vec<(u32, u32)>,
}

impl Text {
    pub fn new(chain: &Chain) -> Self {
        let (e, _) = chain.slide_edges();
        let mut edges: Vec<(u32, u32)> = e.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect();
        edges.sort_unstable();
        Text { ctx: chain.context_hashes(), edges }
    }

    fn linked(&self, a: std::ops::RangeInclusive<u32>, b: std::ops::RangeInclusive<u32>) -> bool {
        let from = self.edges.partition_point(|e| e.0 < *a.start());
        self.edges[from..].iter().take_while(|e| e.0 <= *a.end()).any(|e| b.contains(&e.1))
    }
}

/// Words being recited at `t`: the span last begun by `t` + 0.3 s.
pub fn truth_at(spans: &[Span], t: f32) -> (u32, u32) {
    let s = spans[spans.partition_point(|s| s.0 <= t + AHEAD).saturating_sub(1)];
    (s.1, s.2)
}

fn positions(chain: &Chain, words: std::ops::RangeInclusive<u32>) -> std::ops::Range<usize> {
    let at = |w: u32| chain.word_start.get(w as usize).map_or(chain.len(), |&x| x as usize);
    at(*words.start())..at(words.end() + 1)
}

/// The episodes latency_prec counts: (time, place shown) where the 40 ms grid first finds the place Locked and wrong.
pub fn starts(msgs: &[(usize, Pointer)], truth: &[Span], chain: &Chain, surah: u16, end: f32) -> Vec<(f32, Pointer)> {
    let ev: Vec<(f32, Pointer)> = msgs.iter().map(|m| (m.0 as f32 / 16000.0, m.1)).collect();
    let (mut k, mut cur, mut was, mut g, mut out) = (0, None::<Pointer>, false, truth[0].0, Vec::new());
    while g <= end {
        while k < ev.len() && ev[k].0 <= g {
            cur = Some(ev[k].1);
            k += 1;
        }
        let wrong = cur.filter(|p| p.state == State::Locked && !prec::formula(chain, p, surah)).is_some_and(|p| prec::off(truth, g, p.word) > 0);
        if wrong && !was {
            out.push((g, cur.unwrap()));
        }
        was = wrong;
        g += 0.04;
    }
    out
}

/// The last frame out by `t` (s).
pub fn frame_at(tr: &Trace, t: f32) -> Option<usize> {
    tr.release.partition_point(|&r| r as f32 / 16000.0 <= t).checked_sub(1)
}

/// Times (s) the filter's best word jumped or a place was found after Searching.
pub fn jumps(tr: &Trace) -> Vec<f32> {
    let searching = |f: usize| tr.shown[f].is_none_or(|p| p.state == State::Searching);
    (1..tr.best.len()).filter(|&f| tr.best[f].abs_diff(tr.best[f - 1]) > 2 || (searching(f - 1) && !searching(f))).map(|f| tr.release[f] as f32 / 16000.0).collect()
}

/// The episode at `t` shown `p`: its cause, and whether its text (12 units to the end of the word shown) differs from
/// the truth's at every position of the words heard.
pub fn classify(chain: &Chain, text: &Text, spans: &[Span], tr: &Trace, jumps: &[f32], (t, p): (f32, &Pointer)) -> (Cause, bool) {
    let (tf, tl) = truth_at(spans, t);
    let heard = tf.saturating_sub(1)..=tl;
    // The word shown read through: at its first unit an ayah's opening would hold one unit of context.
    let h = text.ctx[positions(chain, p.word..=p.word).end - 1];
    let distinct = !positions(chain, heard.clone()).any(|k| text.ctx[k] == h);
    let best = frame_at(tr, t).map(|f| tr.best[f]);
    let ws = p.word;
    let near = |w: u32| w.saturating_sub(3)..=w + 3;
    let (sv, tv) = (chain.verse[ws as usize], chain.verse[tl as usize]);
    let cause = if prec::off_restart(spans, t, ws) == 0 {
        Cause::Restart
    } else if best.is_some_and(|b| ws > b && prec::off(spans, t, b) == 0) {
        Cause::Ahead
    } else if !distinct || text.linked(tf.saturating_sub(3)..=tl + 3, near(ws)) || text.linked(near(ws), tf.saturating_sub(3)..=tl + 3) {
        Cause::Twin
    } else if sv == tv + 1 {
        Cause::NextAyah
    } else if sv + 1 == tv {
        Cause::PrevAyah
    } else if sv == tv {
        Cause::SameAyah
    } else if jumps.iter().any(|&j| j <= t && j > t - AFTER_JUMP) {
        Cause::AfterJump
    } else {
        Cause::Other
    };
    (cause, distinct)
}

/// Whether some window of `h` reaches the truth's words ±1, and whether some anchor is on them; None for an empty
/// H (nothing Locked yet: a true cold start, empty by design).
pub fn covers(chain: &Chain, h: &[Hyp], (tf, tl): (u32, u32)) -> Option<(bool, bool)> {
    if h.is_empty() {
        return None;
    }
    let ok = |w: u32| w + 1 >= tf && w <= tl + 1;
    let places = || h.iter().flat_map(Hyp::places);
    Some((places().any(|q| window(chain, q).any(|k| ok(chain.word[k]))), places().any(|q| ok(chain.word[q]))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ptr(word: u32, state: State) -> Pointer {
        Pointer { alts: [0; 6], n_alts: 0, word, loc: (2, 1, 1), letter: 0, state, confidence: 1.0, speed: 10.0, slid: None }
    }

    fn chain() -> Option<Chain> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        Some(Chain::new(&qv_text::reference::Reference::load(&p).ok()?))
    }

    #[test]
    fn episodes_are_latency_precs_and_get_one_cause_each() {
        let Some(ch) = chain() else { return };
        let w = |l: (u16, u16, u16)| ch.loc.iter().position(|&x| x == l).unwrap() as u32;
        let base = w((2, 2, 1));
        assert_eq!(w((2, 3, 1)), base + 7);
        let truth: Vec<Span> = (0..20u32).map(|k| (k as f32, base + k, base + k)).collect();
        let at = |s: f32| (s * 16000.0) as usize;
        let l = |word: u32, state: State| Pointer { loc: ch.loc[word as usize], ..ptr(word, state) };
        let shown = [(0.5, base), (2.0, base + 2), (3.0, w((2, 2, 7))), (5.0, w((2, 3, 1))), (6.0, base + 6), (7.0, w((2, 5, 1)))];
        let mut msgs: Vec<(usize, Pointer)> = shown.iter().map(|&(t, word)| (at(t), l(word, State::Locked))).collect();
        msgs.insert(3, (at(4.0), l(base + 4, State::Searching)));
        let s = starts(&msgs, &truth, &ch, 2, 9.0);
        assert_eq!(s.len() as f64, prec::tally(&msgs, &truth, &ch, 2, 9.0).wrong, "the same episodes as latency_prec");
        assert_eq!(s.iter().map(|e| e.1.word).collect::<Vec<_>>(), vec![base + 6, base + 7, w((2, 5, 1))]);
        let tr = Trace { release: (0..250).map(|f| at(f as f32 * 0.04)).collect(), best: vec![base + 15; 250], shown: vec![None; 250], ..Trace::default() };
        let text = Text::new(&ch);
        let cause = |e: &(f32, Pointer), jumps: &[f32]| classify(&ch, &text, &truth, &tr, jumps, (e.0, &e.1)).0;
        assert_eq!(cause(&s[0], &[]), Cause::SameAyah, "2:2:7 while 2:2:4 is read");
        assert_eq!(cause(&s[1], &[]), Cause::NextAyah);
        assert_eq!((cause(&s[2], &[]), cause(&s[2], &[5.5])), (Cause::Other, Cause::AfterJump), "2:5 while 2:3 is read");
        let mut led = tr;
        led.best = vec![base + 3; 250];
        assert_eq!(classify(&ch, &text, &truth, &led, &[], (s[0].0, &s[0].1)).0, Cause::Ahead, "the filter is right");
        assert_eq!(truth_at(&truth, 3.0), (base + 3, base + 3), "the word begun by t + 0.3 s");
        let h = [Hyp { kind: qv_track::hyp::Kind::Cont, anchor: ch.word_start[base as usize + 2] as usize, equiv: vec![] }];
        assert_eq!(covers(&ch, &h, (base + 3, base + 3)), Some((true, true)));
        assert_eq!(covers(&ch, &h, (base + 8, base + 8)), Some((false, false)));
        assert_eq!(covers(&ch, &[], (base + 3, base + 3)), None, "an empty H is no miss");
        let found = Trace { release: vec![0, 640, 1280], best: vec![base, base + 1, base + 9], shown: vec![None, Some(l(base, State::Tentative)), Some(l(base, State::Tentative))], ..Trace::default() };
        assert_eq!(jumps(&found), vec![0.04, 0.08], "found after Searching, then a jump of 8 words");
    }

    #[test]
    fn a_place_on_words_read_again_is_a_restart() {
        let Some(ch) = chain() else { return };
        let base = ch.loc.iter().position(|&x| x == (2, 2, 1)).unwrap() as u32;
        let mut truth: Vec<Span> = (0..6u32).map(|k| (k as f32, base + k, base + k)).collect();
        truth.push((6.0, base + 2, base + 2));
        let p = Pointer { loc: ch.loc[base as usize + 2], ..ptr(base + 2, State::Locked) };
        let s = starts(&[((6.5 * 16000.0) as usize, p)], &truth, &ch, 2, 7.0);
        assert_eq!(s.len(), 1, "latency_prec scores it wrong");
        let tr = Trace { release: vec![0], best: vec![base + 2], shown: vec![None], ..Trace::default() };
        assert_eq!(classify(&ch, &Text::new(&ch), &truth, &tr, &[], (s[0].0, &s[0].1)).0, Cause::Restart);
    }

    #[test]
    fn equal_openings_are_twins() {
        let Some(ch) = chain() else { return };
        let w = |l: (u16, u16, u16)| ch.loc.iter().position(|&x| x == l).unwrap() as u32;
        let (b, c) = (w((2, 1, 1)), w((3, 1, 1)));
        let truth: Vec<Span> = vec![(0.0, b, b), (5.0, b + 1, b + 1)];
        let tr = Trace { release: vec![0, 16000], best: vec![c, c], shown: vec![None, None], ..Trace::default() };
        let p = Pointer { loc: ch.loc[c as usize], ..ptr(c, State::Locked) };
        assert_eq!(classify(&ch, &Text::new(&ch), &truth, &tr, &[], (2.0, &p)), (Cause::Twin, false), "الٓمٓ opens both");
    }
}
