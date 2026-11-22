//! The reader's tempo (QV_X_TEMPO, DESIGN §33): the beat, a consonant and short vowel from spike to spike, and how
//! long they hold each timed class, learned from clean runs of the filter's top. Canonical counts do not give
//! seconds (one reader's munfasil is 6 of their own short syllables, another's 4), so holds are learned per
//! class; they are kept in beats, so a change of tempo rescales every hold at once, and their floor is the natural
//! madd, so a reader who shortens one (qasr al-munfasil) is followed. Measured only: nothing reads it yet.

use crate::Chain;
use qv_text::phonemize::{HOLD_ARID, HOLD_GHUNNAH, HOLD_LAZIM, HOLD_MUNFASIL, HOLD_MUTTASIL, HOLD_NATURAL, HOLD_SHADDAH};
use std::collections::VecDeque;

pub const MUNFASIL: usize = 0;
pub const MUTTASIL: usize = 1;
pub const LAZIM: usize = 2;
/// The 'arid madd at an ayah's last word, where the reader stops.
pub const ARID: usize = 3;
pub const NASAL: usize = 4;
pub const SHADDAH: usize = 5;
pub const NAMES: [&str; 6] = ["munfasil", "muttasil", "lazim", "arid", "nasal", "shaddah"];
/// Each class's hold over a plain unit, in beats, before any is heard.
const PRIOR: [f32; 6] = [6.0, 6.5, 8.0, 3.0, 3.0, 0.5];
const BEAT: f32 = 0.22;
/// A natural madd's extra and a consonant with no vowel after it, in beats, before any is heard.
const NATURAL: f32 = 0.7;
const CODA: f32 = 0.65;
/// Hold samples kept per class, and beat samples looked at for a change of tempo.
const KEEP: usize = 7;
const RECENT_BEATS: usize = 8;

/// What a session leaves for the next (the state file): the beat, the natural and coda extras, each class's
/// recent holds in beats and whether it is held.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Saved {
    pub beat: f32,
    pub n_beat: u32,
    pub natural: Option<f32>,
    pub n_natural: u32,
    pub coda: Option<f32>,
    pub n_coda: u32,
    pub holds: [Vec<f32>; 6],
    pub held: [bool; 6],
}

pub struct Tempo {
    s: Saved,
    beats: VecDeque<f32>,
    hold_min: f32,
    /// QV_X_TEMPO_TRACE: 1 = the table every 10 s, 2 = also every sample.
    trace: u8,
    secs: f32,
}

impl Tempo {
    pub fn new(hold_min: f32, trace: u8) -> Self {
        let mut t = Tempo { s: Saved::default(), beats: VecDeque::new(), hold_min, trace, secs: 0.0 };
        t.reset();
        t
    }

    /// Back to the priors.
    pub fn reset(&mut self) {
        self.s = Saved { beat: BEAT, ..Saved::default() };
        self.s.held = std::array::from_fn(|k| self.is_held(PRIOR[k]));
        self.beats.clear();
    }

    pub fn beat(&self) -> f32 {
        self.s.beat
    }

    /// Extra time of a natural madd over a short vowel, s.
    pub fn natural(&self) -> f32 {
        self.s.natural.unwrap_or(NATURAL * self.s.beat)
    }

    pub fn coda(&self) -> f32 {
        self.s.coda.unwrap_or(CODA * self.s.beat)
    }

    /// Class `k`'s hold over a plain unit, s: the median of its recent holds and the prior, in beats, times the
    /// beat now. Lazim before it is heard: at least a quarter longer than the muttasil learned.
    pub fn hold(&self, k: usize) -> f32 {
        let r = &self.s.holds[k];
        let beats = median(r.iter().copied().chain([PRIOR[k]]));
        if k == LAZIM && r.is_empty() && !self.s.holds[MUTTASIL].is_empty() {
            return (PRIOR[LAZIM] * self.s.beat).max(1.25 * self.hold(MUTTASIL));
        }
        beats * self.s.beat
    }

    /// Whether class `k` is held: its hold is at least a natural madd and 1.5 beats, and `hold_min` (QV_X_HOLD_MIN).
    pub fn held(&self, k: usize) -> bool {
        self.s.held[k]
    }

    /// Holds of class `k` heard so far (at most the last seven).
    pub fn samples(&self, k: usize) -> usize {
        self.s.holds[k].len()
    }

    fn is_held(&self, beats: f32) -> bool {
        let secs = beats * self.s.beat;
        secs >= self.natural() + 1.5 * self.s.beat && secs >= self.hold_min
    }

    pub fn saved(&self) -> Saved {
        self.s.clone()
    }

    /// Starts from a remembered tempo (values out of range are not taken).
    pub fn restore(&mut self, s: &Saved) {
        if (0.08..=0.6).contains(&s.beat) && s.holds.iter().flatten().all(|v| v.is_finite() && *v >= 0.0) {
            self.s = s.clone();
            self.beats.clear();
        }
    }

    fn see_beat(&mut self, d: f32) {
        if !(0.08..=0.6).contains(&d) {
            return;
        }
        self.sample("beat", d);
        if self.beats.len() == RECENT_BEATS {
            self.beats.pop_front();
        }
        self.beats.push_back(d);
        let cur = self.s.beat;
        // The start counts as two samples; later samples are kept within 0.4–2.5 times the beat.
        let n = self.s.n_beat + 2;
        let obs = if n >= 3 { d.clamp(0.4 * cur, 2.5 * cur) } else { d };
        let mut k = (1.0 / (n + 1) as f32).max(0.06);
        // A tempo change: the recent samples sit more than a quarter off.
        if self.beats.len() == RECENT_BEATS && (median(self.beats.iter().copied()) / cur - 1.0).abs() > 0.25 {
            k = k.max(0.2);
        }
        self.s.beat = (cur.ln() + (obs.ln() - cur.ln()) * k).exp();
        self.s.n_beat += 1;
    }

    fn see_natural(&mut self, extra: f32) {
        self.sample("natural", extra);
        self.s.natural = Some(ema(self.s.natural, self.s.n_natural, extra.max(0.02), (0.02, 0.5), 0.06));
        self.s.n_natural += 1;
    }

    fn see_coda(&mut self, d: f32) {
        self.sample("coda", d);
        self.s.coda = Some(ema(self.s.coda, self.s.n_coda, d, (0.04, 0.4), 0.04));
        self.s.n_coda += 1;
    }

    /// A hold of class `k`, s over plain units. One far above its prior had a pause ride on it.
    fn see_hold(&mut self, k: usize, extra: f32) {
        let beat = self.s.beat;
        if extra > 2.5 * PRIOR[k] * beat {
            return;
        }
        self.sample(NAMES[k], extra);
        let floor = if k == SHADDAH { 0.02 } else { self.natural() };
        let r = &mut self.s.holds[k];
        if r.len() == KEEP {
            r.remove(0);
        }
        r.push(extra.max(floor) / beat);
        // The held test switches only after three samples in a row agree with the median.
        let want = self.is_held(median(self.s.holds[k].iter().copied().chain([PRIOR[k]])));
        let last = &self.s.holds[k][self.s.holds[k].len().saturating_sub(3)..];
        if want != self.s.held[k] && last.len() == 3 && last.iter().all(|&v| self.is_held(v) == want) {
            self.s.held[k] = want;
        }
    }

    /// Learns from three consecutive clean changes of the top, to positions `a`, `b`, `c` (frames `fa`, `fc` at
    /// `a` and `c`; `quiet`: the energy VAD heard a pause between them), each a forward step that skips only
    /// optional units. Nothing held: a consonant, short vowel, consonant is one beat; a natural madd there its
    /// extra; two consonants before a vowel a coda. A held `b` between plain neighbours: its hold, which may carry
    /// a pause (a weak microphone loses a ghunnah to the floor).
    pub fn learn(&mut self, ch: &Chain, (a, b, c): (usize, usize, usize), secs: f32, quiet: bool) {
        let step = |x: usize, y: usize| y > x && y - x <= 4 && (x + 1..y).all(|k| ch.opt[k]);
        if !(step(a, b) && step(b, c)) {
            return;
        }
        let v = |j: usize| matches!(qv_text::units::name(ch.unit[j]), "a" | "i" | "u" | "A" | "I" | "U");
        let (ka, kb, kc) = (kind(ch, a), kind(ch, b), kind(ch, c));
        match kb {
            None if ka.is_none() && kc.is_none() => {
                if quiet {
                    return;
                }
                if !v(a) && v(b) && !v(c) {
                    if natural(ch, b) {
                        self.see_natural(secs - self.s.beat);
                    } else if qv_text::units::is_short_vowel(ch.unit[b]) {
                        self.see_beat(secs);
                    }
                } else if !v(a) && !v(b) && v(c) {
                    self.see_coda((secs - 0.5 * self.s.beat).max(0.04));
                }
            }
            // A held consonant before a madd keeps its hold before its own spike, so the madd's gap stays clean.
            Some(k) if matches!(kc, None | Some(SHADDAH)) && (matches!(ka, None | Some(SHADDAH)) || (v(b) && !v(a))) => {
                let plain = |x: usize, y: usize| match (v(x), v(y)) {
                    (true, true) => 0.06,
                    (false, false) => self.coda(),
                    _ => 0.5 * self.s.beat,
                };
                let extra = secs - plain(a, b) - plain(b, c);
                self.see_hold(k, extra);
            }
            _ => {}
        }
    }

    fn sample(&self, what: &str, secs: f32) {
        if self.trace >= 2 {
            eprintln!("tempo sample t {:.2} {what} {secs:.3}", self.secs);
        }
    }

    /// The trace (QV_X_TEMPO_TRACE): a line every 10 s of audio and one at the end.
    pub fn tick(&mut self, frame: u64) {
        self.secs = frame as f32 * crate::FRAME_SECS;
        if self.trace >= 1 && frame > 0 && frame.is_multiple_of(250) {
            eprintln!("tempo t {:.1} {}", self.secs, self.line());
        }
    }

    /// The table: beat, natural and coda extras, each class's hold (samples, held), and the munfasil madd against a
    /// natural one (beside check.rs's tariq, for comparison only).
    pub fn line(&self) -> String {
        let s = &self.s;
        let holds: Vec<String> = (0..6).map(|k| format!("{} {:.3} ({}{})", NAMES[k], self.hold(k), s.holds[k].len(), if s.held[k] { ", held" } else { "" })).collect();
        let vowel = 0.5 * s.beat;
        format!(
            "beat {:.3} ({}) natural {:.3} ({}) coda {:.3} ({}) | {} | munfasil/natural {:.2}",
            s.beat,
            s.n_beat,
            self.natural(),
            s.n_natural,
            self.coda(),
            s.n_coda,
            holds.join(" "),
            (vowel + self.hold(MUNFASIL)) / (vowel + self.natural())
        )
    }
}

impl Drop for Tempo {
    fn drop(&mut self) {
        if self.trace >= 1 {
            eprintln!("tempo end t {:.1} {}", self.secs, self.line());
        }
    }
}

/// The timed class of chain position `j`, if any (`Chain::hold`).
pub(crate) fn kind(ch: &Chain, j: usize) -> Option<usize> {
    match ch.hold[j] {
        HOLD_MUNFASIL => Some(MUNFASIL),
        HOLD_MUTTASIL => Some(MUTTASIL),
        HOLD_LAZIM => Some(LAZIM),
        HOLD_ARID if last_of_ayah(ch, j) => Some(ARID),
        HOLD_GHUNNAH => Some(NASAL),
        HOLD_SHADDAH => Some(SHADDAH),
        _ => None,
    }
}

/// A natural madd, or an 'arid one inside the ayah (read through, it is natural).
pub(crate) fn natural(ch: &Chain, j: usize) -> bool {
    ch.hold[j] == HOLD_NATURAL || (ch.hold[j] == HOLD_ARID && !last_of_ayah(ch, j))
}

pub(crate) fn last_of_ayah(ch: &Chain, j: usize) -> bool {
    let w = ch.word[j] as usize;
    ch.verse.get(w + 1).is_none_or(|&v| v != ch.verse[w])
}

/// Log-domain moving average from `cur` towards `obs` (clamped to `lo..hi`, and to 0.4–2.5 times `cur` once three
/// samples are in), at rate max(1 / (n + 1), `kmin`).
fn ema(cur: Option<f32>, n: u32, obs: f32, (lo, hi): (f32, f32), kmin: f32) -> f32 {
    let obs = obs.clamp(lo, hi);
    let Some(cur) = cur else { return obs };
    let obs = if n >= 3 { obs.clamp(0.4 * cur, 2.5 * cur) } else { obs };
    let k = (1.0 / (n + 1) as f32).max(kmin);
    (cur.ln() + (obs.ln() - cur.ln()) * k).exp()
}

fn median(v: impl Iterator<Item = f32>) -> f32 {
    let mut v: Vec<f32> = v.collect();
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempo() -> Tempo {
        Tempo::new(0.20, 0)
    }

    #[test]
    fn spikes_learn_the_beat_and_a_munfasil() {
        let mut t = tempo();
        for _ in 0..60 {
            t.see_beat(0.165);
        }
        assert!((t.beat() - 0.165).abs() < 0.005, "{}", t.beat());
        for _ in 0..7 {
            t.see_hold(MUNFASIL, 1.0);
        }
        assert!((t.hold(MUNFASIL) - 1.0).abs() < 0.01, "{}", t.hold(MUNFASIL));
        assert!(t.held(MUNFASIL));
    }

    #[test]
    fn a_pause_riding_on_a_hold_is_dropped() {
        let mut t = tempo();
        let before = t.hold(MUNFASIL);
        t.see_hold(MUNFASIL, 3.0 + 6.0 * BEAT * 2.5);
        assert_eq!(t.hold(MUNFASIL), before);
        assert!(t.saved().holds[MUNFASIL].is_empty());
    }

    #[test]
    fn a_new_tempo_rescales_every_hold() {
        let mut t = tempo();
        for _ in 0..60 {
            t.see_beat(0.26);
        }
        for k in [MUNFASIL, NASAL] {
            for _ in 0..7 {
                t.see_hold(k, if k == MUNFASIL { 1.6 } else { 0.9 });
            }
        }
        let (m, n, b) = (t.hold(MUNFASIL), t.hold(NASAL), t.beat());
        for _ in 0..60 {
            t.see_beat(0.13);
        }
        let r = t.beat() / b;
        assert!((r - 0.5).abs() < 0.02, "{r}");
        assert!((t.hold(MUNFASIL) / m - r).abs() < 1e-4 && (t.hold(NASAL) / n - r).abs() < 1e-4);
    }

    #[test]
    fn a_qasr_reader_stops_holding_the_munfasil_after_three_samples() {
        let mut t = tempo();
        for _ in 0..60 {
            t.see_beat(0.2);
        }
        let short = t.natural();
        for i in 1..=3 {
            assert!(t.held(MUNFASIL), "sample {i}");
            t.see_hold(MUNFASIL, short);
        }
        assert!(!t.held(MUNFASIL));
        assert!((t.hold(MUNFASIL) - short).abs() < 1e-4, "{} {short}", t.hold(MUNFASIL));
    }

    #[test]
    fn a_tempo_step_is_followed() {
        // Samples until the beat is within 10% of the new tempo: a usual change either way, and a large one (half
        // again as slow), which the slow average alone would take 22 samples over.
        for (to, most) in [(0.23, 6), (0.17, 9), (0.3, 18)] {
            let mut t = tempo();
            for _ in 0..80 {
                t.see_beat(0.2);
            }
            let mut n = 0;
            while (t.beat() / to - 1.0).abs() > 0.1 {
                t.see_beat(to);
                n += 1;
            }
            assert!(n <= most, "{to}: {n}");
        }
    }
}
