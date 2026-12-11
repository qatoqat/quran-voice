//! Precision on long public recordings (critic A.1/A.2): how often the place shown is Locked on a wrong word, with
//! `qv listen`'s block messages and with a message at every frame's change (stamped when that frame came out), and how
//! often the place shown moves.
use crate::latency_stats::{paired, rate};
use crate::latency_truth::Word;
use qv_track::{Chain, Pointer, State};
use std::collections::HashMap;

/// A timestamp up to this far after the time shown may already be heard (zaib stamps run ~0.24 s late).
const AHEAD: f32 = 0.3;
/// The place shown may trail the last word begun this long before (s), and a word either side.
const BEHIND: f32 = 1.5;
/// eval-pointer's wrong jump: more than this many words off.
const FAR: u32 = 5;

/// Per file and cadence: minutes, messages, word changes, moves back, wrong episodes (Locked, more than a word
/// outside the truth window), wrong Locked seconds, far-wrong episodes.
#[derive(Clone, Copy, Default)]
pub struct Tally {
    pub minutes: f64,
    pub msgs: f64,
    pub flips: f64,
    pub backs: f64,
    pub wrong: f64,
    pub wrong_secs: f64,
    pub far: f64,
}

/// Truth: from `start` (s) on, words `first..=last` (chain indices) are being recited; by start.
pub type Span = (f32, u32, u32);

/// Word-level truth from timestamps.
pub fn truth(words: &[Word], chain: &Chain) -> Vec<Span> {
    let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    let mut v: Vec<Span> = words.iter().filter_map(|w| at.get(&w.loc).map(|&i| (w.start, i, i))).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v
}

/// The window of words heard by time `t`: the first and last chain word.
pub fn window(truth: &[Span], t: f32) -> (u32, u32) {
    let upto = |s: f32| truth.partition_point(|w| w.0 <= s);
    let hi = truth[..upto(t + AHEAD).max(1)].iter().map(|w| w.2).max().unwrap();
    (truth[upto(t - BEHIND).saturating_sub(1)].1, hi)
}

/// `window`, its first word taken back to the lowest begun since the stamps last stepped back inside it: after a
/// reciter's restart the place shown may be on the words read again (scored wrong by `off`, a truth artifact).
pub fn window_restart(truth: &[Span], t: f32) -> (u32, u32) {
    let (lo, hi) = window(truth, t);
    let upto = |s: f32| truth.partition_point(|w| w.0 <= s);
    let (a, b) = (upto(t - BEHIND).saturating_sub(1), upto(t + AHEAD).max(1));
    let back = (a + 1..b).rev().find(|&k| truth[k].1 < truth[k - 1].1);
    (back.map_or(lo, |r| truth[r..b].iter().map(|w| w.1).fold(lo, u32::min)), hi)
}

/// `off` against `window_restart`.
pub fn off_restart(truth: &[Span], t: f32, word: u32) -> u32 {
    let (lo, hi) = window_restart(truth, t);
    if word + 1 < lo { lo - word - 1 } else { word.saturating_sub(hi + 1) }
}

/// How far (in words) `p` is outside the window of words heard by time `t`; 0 inside it or a word either side.
pub fn off(truth: &[Span], t: f32, word: u32) -> u32 {
    let (lo, hi) = window(truth, t);
    if word + 1 < lo { lo - word - 1 } else { word.saturating_sub(hi + 1) }
}

/// Formulas (isti'adha, a basmala opening another surah) are no wrong place.
pub fn formula(chain: &Chain, p: &Pointer, surah: u16) -> bool {
    p.loc.0 == 0 || (surah != 1 && (p.loc.0, p.loc.1) == (1, 1)) || chain.loc.get(p.word as usize).is_none()
}

/// Scores events (time shown, pointer) on a 40 ms grid from the first word to the last word's end.
fn score(events: &[(f32, Pointer)], truth: &[Span], chain: &Chain, surah: u16, end: f32) -> Tally {
    let start = truth[0].0;
    let mut t = Tally { minutes: f64::from(end - start) / 60.0, ..Tally::default() };
    let mut prev: Option<Pointer> = None;
    for (_, p) in events.iter().filter(|e| e.0 >= start && e.0 <= end) {
        t.msgs += 1.0;
        if let Some(q) = prev
            && q.word != p.word
        {
            t.flips += 1.0;
            t.backs += f64::from(u8::from(p.word < q.word));
        }
        prev = Some(*p);
    }
    let (mut k, mut cur, mut was, mut was_far) = (0, None::<Pointer>, false, false);
    let mut g = start;
    while g <= end {
        while k < events.len() && events[k].0 <= g {
            cur = Some(events[k].1);
            k += 1;
        }
        let d = cur.filter(|p| p.state == State::Locked && !formula(chain, p, surah)).map_or(0, |p| off(truth, g, p.word));
        let (wrong, far) = (d > 0, d > FAR);
        t.wrong += f64::from(u8::from(wrong && !was));
        t.far += f64::from(u8::from(far && !was_far));
        t.wrong_secs += if wrong { 0.04 } else { 0.0 };
        (was, was_far) = (wrong, far);
        g += 0.04;
    }
    t
}

/// Messages (samples heard when sent, pointer) scored: `Trace::msgs` (block cadence) or `Trace::frame_msgs`.
pub fn tally(msgs: &[(usize, Pointer)], truth: &[Span], chain: &Chain, surah: u16, end: f32) -> Tally {
    let ev: Vec<(f32, Pointer)> = msgs.iter().map(|m| (m.0 as f32 / 16000.0, m.1)).collect();
    score(&ev, truth, chain, surah, end)
}

fn pick(v: &[Tally], f: impl Fn(&Tally) -> f64) -> Vec<(f64, f64)> {
    v.iter().map(|t| (f(t), t.minutes)).collect()
}

/// Rates a minute over files, 95% intervals resampling files.
pub fn line(name: &str, v: &[Tally]) -> String {
    let r = |f: &dyn Fn(&Tally) -> f64| {
        let (x, lo, hi) = rate(&pick(v, f));
        format!("{x:6.3} [{lo:.3} {hi:.3}]")
    };
    let mins: f64 = v.iter().map(|t| t.minutes).sum();
    format!(
        "{name:<22} {mins:6.1} min | wrong/min {} | wrong s/min {} | far/min {} | msgs/min {} | flips/min {} | backs/min {}",
        r(&|t| t.wrong),
        r(&|t| t.wrong_secs),
        r(&|t| t.far),
        r(&|t| t.msgs),
        r(&|t| t.flips),
        r(&|t| t.backs)
    )
}

/// b − a on the same files, paired.
pub fn diff(name: &str, a: &[Tally], b: &[Tally]) -> String {
    let d = |f: &dyn Fn(&Tally) -> f64| {
        let (x, lo, hi) = paired(&pick(a, f), &pick(b, f));
        format!("{x:+.3} [{lo:+.3} {hi:+.3}]")
    };
    format!("{name:<22} wrong/min {} | wrong s/min {} | far/min {} | flips/min {}", d(&|t| t.wrong), d(&|t| t.wrong_secs), d(&|t| t.far), d(&|t| t.flips))
}

#[cfg(test)]
mod tests {
    use super::off;

    #[test]
    fn a_place_a_word_behind_or_ahead_of_the_words_heard_is_right() {
        let truth = [(0.0, 10, 10), (1.0, 11, 11), (2.0, 12, 12), (3.0, 13, 13)];
        assert_eq!(off(&truth, 2.1, 12), 0);
        assert_eq!(off(&truth, 2.1, 13), 0, "a word ahead");
        assert_eq!(off(&truth, 2.1, 14), 1);
        assert_eq!(off(&truth, 2.1, 9), 0, "a word behind the word begun 1.5 s before");
        assert_eq!(off(&truth, 2.1, 8), 1);
        assert_eq!(off(&truth, 2.8, 14), 0, "a stamp 0.3 s ahead may be heard");
        assert_eq!(off(&truth, 0.0, 30), 19);
        let ayahs = [(0.0, 10, 14), (5.0, 15, 19)];
        assert_eq!(off(&ayahs, 1.0, 14), 0, "an ayah span allows all its words from its start");
        assert_eq!(off(&ayahs, 1.0, 16), 1);
        assert_eq!(off(&ayahs, 6.0, 10), 0, "the ayah before for 1.5 s");
        assert_eq!(off(&ayahs, 7.0, 13), 1);
    }

    #[test]
    fn after_a_restart_the_words_read_again_are_right() {
        use super::{off_restart, window, window_restart};
        let truth = [(0.0, 10, 10), (1.0, 11, 11), (2.0, 12, 12), (2.5, 10, 10), (3.0, 11, 11), (5.0, 12, 12)];
        assert_eq!((off(&truth, 3.2, 9), off_restart(&truth, 3.2, 9)), (1, 0), "10 read again at 2.5 s");
        assert_eq!(off_restart(&truth, 3.2, 8), 1);
        assert_eq!(window_restart(&truth, 1.2), window(&truth, 1.2), "no step back, the same window");
        assert_eq!(window_restart(&truth, 6.0), window(&truth, 6.0), "the step back left the window");
    }
}
