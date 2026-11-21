//! The tajweed-timed plan (QV_X_PLAN, DESIGN §34): where the reader is when a message is shown and how the next half
//! second goes. From the top's letter and the frame it was last entered on, each letter is crossed in its expected time
//! at the reader's beat (`timing::Tempo`); a held letter (a long madd, a ghunnah) is crept across and the path stops at
//! its end until the next letter is heard, or, with QV_X_HOLD_RELEASE r, inside a word past its first letter and for a
//! class the reader has been heard holding, may enter the next letter only, after r times its time. It never runs past
//! the ayah's last word nor, for a reader who stops at them, past a waqf mark. Display only: the filter never reads it.

use crate::presence::Presence;
use crate::{Chain, FRAME_SECS, Pointer, State, timing};
use qv_text::phonemize::{HOLD_GHUNNAH, HOLD_SHADDAH};
use std::collections::VecDeque;

/// Positions the top may step back before its visit to the ayah starts over (a restart, not a flicker).
const STEP_BACK: usize = 8;
/// Letters a visit remembers the entry frame of.
const LETTERS: usize = 8;
/// How long after the top last moved on the plan still assumes the reader flows (s): a block and a little more.
const FLOW_AGE: f32 = 0.32;
/// Silent frames on a waqf word's last letter that count as a stop there: the energy VAD's, or the voice band's (a
/// clear reader's breath at a mark is seldom silent to the VAD, which judges by the quietest of the last 10 s).
const WAQF_STOP: u32 = 8;
/// Corners a message carries at most.
const KNOTS: usize = 6;

/// Where the reader is and how the next half second goes, for a message (`Tracker::plan`). Positions are in words:
/// word `w`'s letter `l` of `n` spans `w + 0.95 l / n` to `w + 0.95 (l + 1) / n`, so a word ends at `w + 0.95` and the
/// step to the next word's start is instantaneous.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Grows when the top passes the furthest place of its visit, or a visit starts: a client keeps a running plan
    /// while it is the same (flips at a word boundary do not count).
    pub seq: u32,
    /// Seconds from the top's last forward progress to the moment `now` describes: with the time since the message, how
    /// stale the evidence is.
    pub age: f32,
    /// The top's word and letter: no display lead, no anticipation.
    pub ev: (u32, u16),
    /// Where the top's letter ends.
    pub ev_end: f32,
    /// Where the reader is when the message is shown.
    pub now: f32,
    /// The path's corners after `now`, as (seconds, words) from it; where it ends the reader is waited for.
    pub knots: Vec<(f32, f32)>,
    /// A held letter in the path: when it starts and when its expected time is up, seconds from `now`.
    pub hold: Option<(f32, f32)>,
}

impl Plan {
    /// The path `secs` after the message is shown: from `now` along the knots, waiting where they end.
    pub fn position(&self, secs: f32) -> f32 {
        let mut prev = (0.0, 0.0);
        for &(t, dx) in &self.knots {
            if secs <= t {
                return self.now + if t > prev.0 { prev.1 + (dx - prev.1) * (secs - prev.0) / (t - prev.0) } else { dx };
            }
            prev = (t, dx);
        }
        self.now + prev.1
    }
}

/// What a listener sends at a block's end: the pointer when the place shown changed in the block, with the plan made at
/// the block's end; or the plan alone when only its seq is new, in a message older clients do not read (`qv listen`'s
/// `{"replan":..}`, `Engine::replan`). Old clients so get exactly the pointers they got before plans existed.
pub enum Out {
    Pointer(Pointer, Option<Plan>),
    Replan(Plan),
}

/// The seq last sent, for `Out`.
#[derive(Default)]
pub struct Sender {
    seq: Option<u32>,
}

impl Sender {
    /// `changed`: the last pointer the block's frames returned (the place shown changed); `plan`: `Tracker::plan()`.
    pub fn block(&mut self, changed: Option<Pointer>, plan: Option<Plan>) -> Option<Out> {
        let news = plan.as_ref().is_some_and(|p| Some(p.seq) != self.seq);
        if let Some(p) = &plan {
            self.seq = Some(p.seq);
        }
        match (changed, plan) {
            (Some(c), plan) => Some(Out::Pointer(c, plan)),
            (None, Some(p)) if news => Some(Out::Replan(p)),
            _ => None,
        }
    }
}

/// The plan's settings (QV_X_PLAN_HORIZON, QV_X_HOLD_RELEASE, QV_X_WAQF_GATE).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knobs {
    /// Seconds of flow planned past the moment a message is shown (time inside held letters does not count).
    pub horizon: f32,
    /// A held letter inside a word, past its first letter, is left after this many times its expected time (0: only on
    /// evidence).
    pub release: f32,
    pub waqf_gate: bool,
}

/// A visit: the top Locked inside one ayah, with no step back of more than `STEP_BACK` positions.
struct Visit {
    verse: u32,
    furthest: usize,
    /// Frames pushed when the top last passed `furthest`.
    progress: u64,
    /// Letters entered (by their first position), with the frames pushed when the top last came onto each from an
    /// earlier letter.
    letters: VecDeque<(usize, u64)>,
    /// The mid-ayah waqf word the top is on, and whether the reader stopped on its last letter.
    waqf: Option<(u32, bool)>,
}

/// The plan's bookkeeping, kept frame by frame while QV_X_PLAN is on.
pub(crate) struct Planner {
    visit: Option<Visit>,
    seq: u32,
    /// Mid-ayah waqf words passed while Locked, and the stops seen at them.
    waqf_passed: u32,
    waqf_stops: u32,
    /// The voice band's presence (`presence::Presence` at its defaults), and frames it has been absent in a row.
    voice: Presence,
    absent: u32,
}

impl Default for Planner {
    fn default() -> Self {
        Planner { visit: None, seq: 0, waqf_passed: 0, waqf_stops: 0, voice: Presence::new(0.35, 5, 0.0), absent: 0 }
    }
}

impl Planner {
    /// After each frame: the filter's top and state, frames pushed, silent frames in a row (the energy VAD and the
    /// phones), the frame's voice-band level (NaN: not known).
    pub fn note(&mut self, ch: &Chain, top: usize, state: Option<State>, frames: u64, silent: u32, voice: f32) {
        if voice.is_finite() {
            self.absent = if self.voice.push(voice) { 0 } else { self.absent + 1 };
        }
        let w = ch.word[top];
        let verse = ch.verse[w as usize];
        if self.visit.as_ref().is_some_and(|v| state == Some(State::Searching) || v.verse != verse || top + STEP_BACK < v.furthest) {
            self.visit = None;
        }
        if self.visit.is_none() {
            if state != Some(State::Locked) {
                return;
            }
            self.seq += 1;
            self.visit = Some(Visit { verse, furthest: top, progress: frames, letters: VecDeque::new(), waqf: None });
        }
        let v = self.visit.as_mut().unwrap();
        if top > v.furthest {
            v.furthest = top;
            v.progress = frames;
            self.seq += 1;
        }
        let a = letter(ch, top).start;
        // Back on an earlier letter (a hesitation, a word read again, a flicker at a boundary), the letters after it are
        // heard anew: a plan from their first entry ran on by the whole excursion.
        v.letters.retain(|&(p, _)| p <= a);
        if !v.letters.iter().any(|&(p, _)| p == a) {
            if v.letters.len() == LETTERS {
                v.letters.pop_front();
            }
            v.letters.push_back((a, frames));
        }
        // A waqf mark is passed when the top moves into the next word while Locked; a stop there is a silence on its
        // last letter.
        if let Some((ww, stopped)) = v.waqf
            && ww != w
        {
            if w > ww && state == Some(State::Locked) {
                self.waqf_passed += 1;
                self.waqf_stops += u32::from(stopped);
            }
            v.waqf = None;
        }
        if v.waqf.is_none() && ch.waqf[w as usize] && w != last_word(ch, w) {
            v.waqf = Some((w, false));
        }
        if let Some((_, stopped)) = v.waqf.as_mut()
            && silent.max(self.absent) >= WAQF_STOP
            && top >= letter(ch, word_end(ch, w) - 1).start
        {
            *stopped = true;
        }
    }

    /// The plan at the frame last noted (the end of a block), the display lead (`lead`: latency, capture and spike
    /// delay) ahead.
    pub fn plan(&self, ch: &Chain, tempo: &timing::Tempo, top: usize, frames: u64, lead: f32, k: Knobs) -> Option<Plan> {
        let v = self.visit.as_ref()?;
        let first = |p: usize| v.letters.iter().find(|&&(q, _)| q == p).map(|&(_, f)| f as f32 * FRAME_SECS);
        let cur = letter(ch, top);
        let mut t0 = first(cur.start)?;
        // A held consonant (a ghunnah, a shaddah) sounds before its spike: it began once the letter before had its time.
        if cur.start > 0 && !vowel(ch.unit[cur.start]) && matches!(ch.hold[cur.start], HOLD_GHUNNAH | HOLD_SHADDAH) {
            let prev = letter(ch, cur.start - 1);
            if ch.verse[ch.word[prev.start] as usize] == v.verse
                && let Some(tp) = first(prev.start)
            {
                t0 = t0.min(tp + letter_secs(ch, prev.clone(), tempo));
            }
        }
        // Nor did it begin longer before the top last got further than the letter takes.
        let progress = v.progress as f32 * FRAME_SECS;
        t0 = t0.max(progress - letter_secs(ch, cur.clone(), tempo));
        let block_end = frames as f32 * FRAME_SECS;
        let t_eval = block_end.min(progress + FLOW_AGE) + lead;
        let last_w = last_word(ch, ch.word[top]);
        let gate = k.waqf_gate && (2 + self.waqf_stops) as f32 / (3 + self.waqf_passed) as f32 >= 0.4;
        let mut path = vec![(t0, x(ch, cur.start, false))];
        let (mut t, mut l) = (t0, cur.clone());
        let mut flow_stop = t_eval + k.horizon;
        let (mut gated, mut hold) = (false, None);
        loop {
            let secs = letter_secs(ch, l.clone(), tempo);
            let mut t2 = t + secs;
            path.push((t2, x(ch, l.start, true)));
            let w = ch.word[l.start];
            let next = next_letter(ch, l.end);
            if let Some(class) = held_class(ch, l.clone(), tempo) {
                flow_stop += (t2 - t.max(t_eval)).max(0.0);
                if hold.is_none() && t2 > t_eval {
                    hold = Some((t - t_eval, t2 - t_eval));
                }
                let word_end = next.as_ref().is_none_or(|n| ch.word[n.start] != w);
                // A word's first letter held is mostly a junction ghunnah (a noon merged into it), as long as the reader
                // likes: the next letter waits for its evidence.
                let opening = (ch.word_start[w as usize] as usize..l.start).all(|p| ch.wasl[p]);
                if gated || word_end || opening || tempo.samples(class) < 2 || k.release <= 0.0 {
                    break;
                }
                flow_stop += secs * (k.release - 1.0);
                t2 = t + secs * k.release;
                path.push((t2, x(ch, l.start, true)));
                gated = true;
            } else if gated {
                break;
            }
            let Some(n) = next else { break };
            let nw = ch.word[n.start];
            if t2 >= flow_stop || nw > last_w || (gate && nw != w && ch.waqf[w as usize] && w != last_w) {
                break;
            }
            path.push((t2, x(ch, n.start, false)));
            (t, l) = (t2, n);
        }
        let t_stop = flow_stop.min(path.last().map_or(t_eval, |p| p.0));
        let now = at(&path, t_eval);
        let mut knots: Vec<(f32, f32)> = path.iter().filter(|p| p.0 > t_eval && p.0 < t_stop).map(|p| (p.0 - t_eval, p.1 - now)).collect();
        if t_stop > t_eval {
            knots.push((t_stop - t_eval, at(&path, t_stop) - now));
        }
        knots.dedup();
        knots.truncate(KNOTS);
        Some(Plan { seq: self.seq, age: block_end + lead - progress, ev: (ch.word[top], ch.letter[top]), ev_end: x(ch, cur.start, true), now, knots, hold })
    }
}

/// The path at time `t`: piecewise linear between its points, a vertical step where two share a time.
fn at(path: &[(f32, f32)], t: f32) -> f32 {
    if t <= path[0].0 {
        return path[0].1;
    }
    for s in path.windows(2) {
        let ((t0, x0), (t1, x1)) = (s[0], s[1]);
        if t <= t1 {
            return if t1 > t0 { x0 + (x1 - x0) * (t - t0) / (t1 - t0) } else { x1 };
        }
    }
    path[path.len() - 1].1
}

fn vowel(u: u8) -> bool {
    matches!(qv_text::units::name(u), "a" | "i" | "u" | "A" | "I" | "U")
}

/// The positions of `p`'s letter: one word, one letter ordinal, the wasl prefix apart.
pub(crate) fn letter(ch: &Chain, p: usize) -> std::ops::Range<usize> {
    let same = |q: usize| ch.word[q] == ch.word[p] && ch.letter[q] == ch.letter[p] && ch.wasl[q] == ch.wasl[p];
    let mut a = p;
    while a > 0 && same(a - 1) {
        a -= 1;
    }
    let mut b = p + 1;
    while b < ch.len() && same(b) {
        b += 1;
    }
    a..b
}

/// The letter starting at `end`, past a wasl prefix (which takes no time); none at the chain's end.
fn next_letter(ch: &Chain, mut end: usize) -> Option<std::ops::Range<usize>> {
    while end < ch.len() {
        let l = letter(ch, end);
        if !ch.wasl[l.start] {
            return Some(l);
        }
        end = l.end;
    }
    None
}

fn word_end(ch: &Chain, w: u32) -> usize {
    ch.word_start.get(w as usize + 1).map_or(ch.len(), |&x| x as usize)
}

/// The last word of `w`'s ayah.
pub(crate) fn last_word(ch: &Chain, w: u32) -> u32 {
    let v = ch.verse[w as usize] as usize;
    ch.verse_first_word.get(v + 1).map_or(ch.words() as u32, |&x| x) - 1
}

/// Where the letter at position `p` starts (or ends, `end`), in words.
pub(crate) fn x(ch: &Chain, p: usize, end: bool) -> f32 {
    let w = ch.word[p];
    if ch.wasl[p] {
        return w as f32;
    }
    w as f32 + 0.95 * (f32::from(ch.letter[p]) + f32::from(u8::from(end))) / f32::from(ch.word_letters(w).max(1))
}

/// The time the reader is expected to spend on unit `j` (s): an onset consonant or a short vowel half a beat, a
/// consonant with no vowel after it the coda, a long vowel half a beat and its kind's extra, a marked consonant its
/// shaddah or ghunnah extra; the wasl prefix nothing.
pub(crate) fn unit_secs(ch: &Chain, j: usize, tempo: &timing::Tempo) -> f32 {
    if ch.wasl[j] {
        return 0.0;
    }
    let half = 0.5 * tempo.beat();
    let base = if vowel(ch.unit[j]) {
        half + if timing::natural(ch, j) { tempo.natural() } else { 0.0 }
    } else if qv_text::units::name(ch.unit[j]) != "N" && j + 1 < ch.len() && ch.word[j + 1] == ch.word[j] && vowel(ch.unit[j + 1]) {
        half
    } else {
        tempo.coda()
    };
    base + timing::kind(ch, j).map_or(0.0, |k| tempo.hold(k))
}

pub(crate) fn letter_secs(ch: &Chain, l: std::ops::Range<usize>, tempo: &timing::Tempo) -> f32 {
    l.map(|j| unit_secs(ch, j, tempo)).sum()
}

/// A unit whose sound is held at the reader's tempo: a long madd (the 'arid only at the ayah's end), a ghunnah; its class.
pub(crate) fn held_unit(ch: &Chain, j: usize, tempo: &timing::Tempo) -> Option<usize> {
    timing::kind(ch, j).filter(|&k| k != timing::SHADDAH && tempo.held(k))
}

/// The class of the letter's held unit, if it has one.
fn held_class(ch: &Chain, l: std::ops::Range<usize>, tempo: &timing::Tempo) -> Option<usize> {
    l.into_iter().find_map(|j| held_unit(ch, j, tempo))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::{NASAL, Saved, Tempo};

    fn chain() -> Option<Chain> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        Some(Chain::new(&qv_text::reference::Reference::load(&p).ok()?))
    }

    /// First position of the word at `loc`.
    fn at(ch: &Chain, loc: (u16, u16, u16)) -> usize {
        ch.word_start[ch.loc.iter().position(|&l| l == loc).unwrap()] as usize
    }

    fn knobs(horizon: f32) -> Knobs {
        Knobs { horizon, release: 1.25, waqf_gate: true }
    }

    /// A planner that has followed `tops` (position, frames pushed when the top got there) while Locked.
    fn followed(ch: &Chain, tops: &[(usize, u64)], until: u64) -> Planner {
        let mut pl = Planner::default();
        for (i, &(p, f)) in tops.iter().enumerate() {
            let end = tops.get(i + 1).map_or(until + 1, |t| t.1);
            for g in f..end {
                pl.note(ch, p, Some(State::Locked), g, 0, f32::NAN);
            }
        }
        pl
    }

    #[test]
    fn the_plan_is_made_at_the_block_end() {
        let Some(ch) = chain() else { return };
        let tempo = Tempo::new(0.2, 0);
        // 36:30:4 مَا: the natural madd entered 1 or 3 frames before the block ends.
        let m = at(&ch, (36, 30, 4));
        let now = |entered: u64| followed(&ch, &[(m, 100), (m + 1, entered)], 108).plan(&ch, &tempo, m + 1, 108, 0.1, knobs(0.44)).unwrap().now;
        let pace = (x(&ch, m + 1, true) - x(&ch, m + 1, false)) / letter_secs(&ch, letter(&ch, m + 1), &tempo);
        let (early, late) = (now(105), now(107));
        // Positions near word 57,000 are f32 to 0.004.
        assert!(((early - late) - pace * 2.0 * FRAME_SECS).abs() < 0.01, "{early} {late}");
    }

    #[test]
    fn a_held_letter_at_a_word_end_stops_the_path() {
        let Some(ch) = chain() else { return };
        let tempo = Tempo::new(0.2, 0);
        // 36:16:4 إِنَّآ: the top on its munfasil madd, the word's last letter.
        let w = at(&ch, (36, 16, 4));
        let p = followed(&ch, &[(w, 100), (w + 2, 104), (w + 3, 110)], 112).plan(&ch, &tempo, w + 3, 112, 0.1, knobs(0.44)).unwrap();
        let far = p.knots.iter().fold(p.now, |m, k| m.max(p.now + k.1));
        assert!(far <= p.ev_end + 1e-4 && (p.ev_end - (ch.word[w] as f32 + 0.95)).abs() < 1e-4, "{p:?}");
        assert!(p.hold.is_some_and(|(a, b)| a < 0.0 && b > 0.5), "{p:?}");
    }

    #[test]
    fn a_held_letter_inside_a_word_is_left_after_its_time_only_once_learned() {
        let Some(ch) = chain() else { return };
        // The top on إِنَّآ's ghunnah, its madd after it in the word.
        let w = at(&ch, (36, 16, 4));
        let fol = followed(&ch, &[(w, 100), (w + 2, 104)], 106);
        let far = |p: &Plan| p.knots.iter().fold(p.now, |m, k| m.max(p.now + k.1));
        let unheard = fol.plan(&ch, &Tempo::new(0.2, 0), w + 2, 106, 0.1, knobs(2.0)).unwrap();
        assert!(far(&unheard) <= x(&ch, w + 2, true) + 1e-4, "an unlearned class waits for evidence: {unheard:?}");
        let mut learned = Tempo::new(0.2, 0);
        let mut holds: [Vec<f32>; 6] = Default::default();
        holds[NASAL] = vec![3.0, 3.0, 3.0];
        learned.restore(&Saved { beat: 0.2, holds, held: [true, true, true, true, true, false], ..Saved::default() });
        let p = fol.plan(&ch, &learned, w + 2, 106, 0.1, knobs(2.0)).unwrap();
        let (t_end, wait) = (p.hold.unwrap().1, 0.25 * letter_secs(&ch, letter(&ch, w + 2), &learned));
        assert!(far(&p) > x(&ch, w + 2, true) + 0.1 && far(&p) <= ch.word[w] as f32 + 0.95 + 1e-4, "the next letter, and no further: {p:?}");
        let leave = p.knots.iter().find(|k| p.now + k.1 > x(&ch, w + 2, true) + 1e-3).unwrap().0;
        assert!(leave >= t_end + wait - 0.05, "left at {leave}, its time is up at {t_end} and the wait is {wait}");
    }

    #[test]
    fn the_plan_never_passes_the_ayah_end() {
        let Some(ch) = chain() else { return };
        let tempo = Tempo::new(0.2, 0);
        // 36:16:6, the ayah's last word, with a horizon long enough to read past it.
        let w = at(&ch, (36, 16, 6));
        let p = followed(&ch, &[(w, 100)], 102).plan(&ch, &tempo, w, 102, 0.1, knobs(5.0)).unwrap();
        let far = p.knots.iter().fold(p.now, |m, k| m.max(p.now + k.1));
        assert!(far <= ch.word[w] as f32 + 0.95 + 1e-4, "{p:?}");
    }

    #[test]
    fn a_letter_heard_again_is_timed_from_its_new_entry() {
        let Some(ch) = chain() else { return };
        let tempo = Tempo::new(0.2, 0);
        // 36:30:3 ٱلۡعِبَادِ, its waqf mark aside: the top on a letter of two units, back on the word's first letter, on
        // that letter again, then on its second unit, a second apart. The excursion leaves no trace: the plan is that of
        // a reader who came to the letter once, not one timed from its first entry 3 s before.
        let w = at(&ch, (36, 30, 3));
        let first = (w..).find(|&p| !ch.wasl[p]).unwrap();
        let l = (first + 1..).map(|p| letter(&ch, p)).find(|l| l.len() >= 2 && l.start > first).unwrap();
        let tops = |from: usize| [(first, 100), (l.start, 125), (first, 150), (l.start, 175), (l.start + 1, 200)][from..].to_vec();
        let k = Knobs { waqf_gate: false, ..knobs(0.44) };
        let plan = |from: usize| followed(&ch, &tops(from), 205).plan(&ch, &tempo, l.start + 1, 205, 0.1, k).unwrap();
        let (again, once) = (plan(0), plan(2));
        assert_eq!((again.now, &again.knots, again.hold), (once.now, &once.knots, once.hold));
        assert!(again.now < ch.word[w] as f32 + 1.5, "now {} words past the evidence", again.now - ch.word[w] as f32);
    }

    #[test]
    fn a_new_seq_alone_goes_out_as_a_plan_old_clients_do_not_read() {
        let p = Pointer { alts: [0; 6], n_alts: 0, word: 5, loc: (1, 2, 1), letter: 0, state: State::Locked, confidence: 1.0, speed: 5.0, slid: None };
        let plan = |seq| Plan { seq, age: 0.2, ev: (5, 0), ev_end: 5.3, now: 5.2, knots: vec![(0.1, 0.1)], hold: None };
        let mut s = Sender::default();
        assert!(matches!(s.block(Some(p), Some(plan(1))), Some(Out::Pointer(q, Some(_))) if q == p));
        assert!(s.block(None, Some(plan(1))).is_none(), "the same seq is no news");
        assert!(matches!(s.block(None, Some(plan(2))), Some(Out::Replan(pl)) if pl.seq == 2));
        assert!(s.block(None, None).is_none());
        assert!(matches!(s.block(Some(p), None), Some(Out::Pointer(_, None))), "a pointer without a plan, as before plans");
    }

    #[test]
    fn seq_counts_forward_progress_only() {
        let Some(ch) = chain() else { return };
        // 36:16:3 into 36:16:4 and back and forth across the boundary: news only when the top first gets further.
        let w = at(&ch, (36, 16, 4));
        let mut pl = Planner::default();
        let mut seqs = Vec::new();
        for (f, p) in [w - 1, w, w - 1, w, w - 1, w, w + 1].into_iter().enumerate() {
            pl.note(&ch, p, Some(State::Locked), f as u64, 0, f32::NAN);
            seqs.push(pl.seq);
        }
        assert_eq!(seqs, [1, 2, 2, 2, 2, 2, 3]);
    }

    #[test]
    fn a_reader_who_does_not_stop_at_waqf_marks_loses_the_waqf_gate() {
        let Some(ch) = chain() else { return };
        let tempo = Tempo::new(0.2, 0);
        // 36:30:3 ٱلۡعِبَادِ‌ۚ: the top on its last letter.
        let w = at(&ch, (36, 30, 3));
        let last = word_end(&ch, ch.word[w]) - 2;
        let far = |pl: &Planner| {
            let p = pl.plan(&ch, &tempo, last, 2000, 0.1, knobs(1.0)).unwrap();
            p.knots.iter().fold(p.now, |m, k| m.max(p.now + k.1))
        };
        let mut pl = Planner::default();
        let mut frame = 0;
        let mut read = |pl: &mut Planner, stop: u32| {
            for (p, n) in [(last, 1), (last, stop), (last + 2, 1)] {
                for _ in 0..n.max(1) {
                    pl.note(&ch, p, Some(State::Locked), frame, if p == last { stop } else { 0 }, f32::NAN);
                    frame += 1;
                }
            }
            pl.note(&ch, last + 2, Some(State::Searching), frame, 0, f32::NAN);
        };
        read(&mut pl, 0);
        pl.note(&ch, last, Some(State::Locked), 2000, 0, f32::NAN);
        assert!(far(&pl) <= ch.word[w] as f32 + 0.95 + 1e-4, "the gate starts on");
        for _ in 0..2 {
            read(&mut pl, 0);
        }
        pl.note(&ch, last, Some(State::Locked), 2000, 0, f32::NAN);
        assert!(far(&pl) > ch.word[w] as f32 + 1.0, "three marks read through turn it off");
        for _ in 0..4 {
            read(&mut pl, WAQF_STOP);
        }
        pl.note(&ch, last, Some(State::Locked), 2000, 0, f32::NAN);
        assert!(far(&pl) <= ch.word[w] as f32 + 0.95 + 1e-4, "stops at them turn it on again");
    }
}
