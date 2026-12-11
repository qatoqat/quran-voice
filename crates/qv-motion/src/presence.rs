//! Whether the reader is sounding, from the voice levels a listener sends (dB, one per 40 ms frame, at its audio time;
//! DESIGN §35): the tracker's `presence`, as quran-eg's link thread reads it. The floor is the 10th percentile of the last 10 s and the reader's
//! level is followed over the levels above the middle of that range, so a quiet microphone and a loud one read alike.
//! Present while a level of the last `carry` s stood `thr` of the way up; once absent, only so many such levels in a row
//! bring it back, and a silence ends only once the levels that brought it back span so long: the dim's delay goes on
//! counting through a short return (`Params::quiet_return`, `Params::quiet_blip`).

use std::collections::VecDeque;

/// Seconds the floor is taken over, and seconds of levels before which the voice counts as present.
const WINDOW: f64 = 10.0;
const WARMUP: f64 = 3.0;
/// The least floor-to-speech range (dB): on a clean recording the floor is digital silence.
const MIN_RANGE: f32 = 12.0;

#[derive(Default)]
pub struct Presence {
    /// The last `WINDOW` s of levels: when each came, and its dB.
    hist: VecDeque<(f64, f32)>,
    sorted: Vec<f32>,
    speech: Option<f32>,
    first: Option<f64>,
    /// Loud levels in a row and when the run began; the last loud level counted, and when the levels that brought the
    /// voice back began.
    run: (u32, f64),
    loud: Option<f64>,
    back: f64,
    present: bool,
    quiet: bool,
}

impl Presence {
    /// A frame's level at audio time `now`: a level stands `thr` of the way from the floor to the reader's level
    /// (counted once `back` came in a row), and the voice is present for `carry` s after one, and in the first `WARMUP`
    /// s; a silence ends once the levels that brought the voice back span `blip` s.
    pub fn push(&mut self, db: f32, now: f64, (thr, carry): (f32, f64), (back, blip): (u32, f64)) {
        while self.hist.front().is_some_and(|h| now - h.0 >= WINDOW) {
            self.hist.pop_front();
        }
        self.sorted.clear();
        self.sorted.extend(self.hist.iter().map(|h| h.1));
        self.sorted.push(db);
        self.sorted.sort_unstable_by(f32::total_cmp);
        let k = 0.1 * (self.sorted.len() - 1) as f32;
        let (i, frac) = (k as usize, k.fract());
        let floor = self.sorted[i] + frac * (self.sorted[(i + 1).min(self.sorted.len() - 1)] - self.sorted[i]);
        let speech = self.speech.get_or_insert(db);
        if db > floor + 0.5 * (speech.max(floor + 1e-6) - floor) {
            *speech += 0.05 * (db - *speech);
        }
        let loud = (db - floor) / (*speech - floor).max(MIN_RANGE) > thr;
        self.hist.push_back((now, db));
        let warm = now - *self.first.get_or_insert(now) < WARMUP;
        self.run = if !loud { (0, now) } else if self.run.0 == 0 { (1, now) } else { (self.run.0 + 1, self.run.1) };
        if loud && (self.present || warm || self.run.0 >= back) {
            self.loud = Some(now);
        }
        let was = self.present;
        self.present = warm || self.loud.is_some_and(|l| now - l < carry);
        if was && !self.present {
            self.quiet = true;
        } else if !was && self.present {
            self.back = self.run.1;
        }
        if self.present && self.loud.is_some_and(|l| l - self.back >= blip) {
            self.quiet = false;
        }
    }

    /// Whether any level has come: without them the voice is always present.
    pub fn heard(&self) -> bool {
        self.first.is_some()
    }

    /// Whether the voice is present after the last level.
    pub fn present(&self) -> bool {
        self.present
    }

    /// Whether the reader is in a silence: from the voice going absent until it is back for the blip.
    pub fn quiet(&self) -> bool {
        self.quiet
    }

    /// The reader's level over the floor (dB), once the floor has 3 s of levels behind it.
    pub fn range(&self) -> Option<f32> {
        let (first, speech) = (self.first?, self.speech?);
        let last = self.hist.back()?.0;
        (last - first >= WARMUP).then(|| speech - self.sorted[(0.1 * (self.sorted.len() - 1) as f32) as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 12 s of reading (a consonant at the floor in every third frame), then a pause; a level every 40 ms; `loud` frames
    /// of the pause loud. Whether the voice is present after each, and whether the reader is in a silence.
    fn read(loud: impl Fn(usize) -> bool) -> (Presence, Vec<(bool, bool)>) {
        let mut p = Presence::default();
        let states = (0..400)
            .map(|f| {
                p.push(if (f < 300 && f % 3 != 0) || loud(f) { -30.0 } else { -52.0 }, f as f64 * 0.04, (0.35, 0.2), (2, 0.07));
                (p.present(), p.quiet())
            })
            .collect();
        (p, states)
    }

    #[test]
    fn a_pause_is_not_present_and_a_consonant_at_the_floor_is_carried() {
        let (p, s) = read(|_| false);
        assert!(s[..300].iter().all(|&x| x == (true, false)), "warm-up and reading");
        assert!(s[305..].iter().all(|&x| x == (false, true)), "the pause, once the carry is over");
        assert!(p.range().is_some_and(|r| (r - 22.0).abs() < 2.0), "{:?}", p.range());
    }

    #[test]
    fn a_click_does_not_bring_the_voice_back_nor_a_short_return_end_the_silence() {
        let (_, s) = read(|f| [340, 360, 361].contains(&f));
        assert!(s[320..360].iter().all(|&x| x == (false, true)), "a click");
        assert!(s[361].0 && s[365].0 && !s[367].0, "two in a row, carried");
        assert!(s[320..].iter().all(|x| x.1), "0.04 s of voice: the silence goes on");
        // The reader again from frame 370: present at its second frame, the silence over once its levels span 0.07 s.
        let (_, s) = read(|f| f >= 370);
        assert!(!s[370].0 && s[371] == (true, true) && s[372] == (true, false), "{:?}", &s[369..377]);
    }
}
