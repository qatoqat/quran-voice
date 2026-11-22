//! Whether the reader is sounding, from the voice-band level alone (QV_X_QUIET, DESIGN §33). The tracker's energy
//! (the mean of all 80 log-mels) has little range on a quiet microphone: pauses sit about 1.3 nats under speech,
//! so a gate at 3 nats below the speech level never closes. The voice band, judged against its own floor and
//! the reader's level in it, does; it is still a second opinion to the model's phones, since a weak consonant
//! falls to the floor as well.

/// Frames the floor is taken over (10 s), and frames before which the voice counts as present.
const WINDOW: usize = 250;
const WARMUP: u32 = 75;
/// Frames the level's range is taken over (1 s) for the modulation test.
const MOD_FRAMES: usize = 25;
/// Smallest floor-to-speech range (12 dB): on a clean recording the floor is digital silence.
const MIN_RANGE: f32 = 2.76;

pub struct Presence {
    hist: Vec<f32>,
    pos: usize,
    sorted: Vec<f32>,
    speech: Option<f32>,
    /// Frames since one was above `thr` of the floor-to-speech range.
    since: u32,
    frames: u32,
    thr: f32,
    carry: u32,
    /// Least range of the level over the last second (nats; 0 = no such test): a reader's syllables modulate it,
    /// a steady room or hum does not.
    modulation: f32,
}

impl Presence {
    pub fn new(thr: f32, carry: u32, modulation: f32) -> Self {
        let hist = Vec::with_capacity(WINDOW);
        Presence { hist, pos: 0, sorted: Vec::with_capacity(WINDOW), speech: None, since: u32::MAX, frames: 0, thr, carry, modulation }
    }

    /// Feeds one frame's voice-band level; whether the voice is present: a frame of the last `carry` stood
    /// `thr` of the way from the floor (the 10th percentile of the last 10 s) to the reader's level (followed
    /// over frames above the middle of that range), or the history is still short; and, with the modulation
    /// test, the level ranged at least that much over the last second.
    pub fn push(&mut self, v: f32) -> bool {
        if self.hist.len() < WINDOW {
            self.hist.push(v);
        } else {
            self.hist[self.pos] = v;
        }
        self.pos = (self.pos + 1) % WINDOW;
        self.sorted.clear();
        self.sorted.extend_from_slice(&self.hist);
        self.sorted.sort_unstable_by(f32::total_cmp);
        let k = 0.1 * (self.sorted.len() - 1) as f32;
        let (i, frac) = (k as usize, k.fract());
        let floor = self.sorted[i] + frac * (self.sorted[(i + 1).min(self.sorted.len() - 1)] - self.sorted[i]);
        let speech = self.speech.get_or_insert(v);
        if v > floor + 0.5 * (speech.max(floor + 1e-6) - floor) {
            *speech += 0.05 * (v - *speech);
        }
        let r = (v - floor) / (*speech - floor).max(MIN_RANGE);
        self.since = if r > self.thr { 0 } else { self.since.saturating_add(1) };
        self.frames += 1;
        let present = self.frames <= WARMUP || self.since < self.carry;
        present && (self.modulation <= 0.0 || self.range() >= self.modulation)
    }

    /// Range of the level over the last second.
    fn range(&self) -> f32 {
        let last = (0..MOD_FRAMES.min(self.hist.len())).map(|k| self.hist[(self.pos + WINDOW - 1 - k) % WINDOW]);
        let (lo, hi) = last.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| (lo.min(x), hi.max(x)));
        hi - lo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_frames_near_the_floor_are_not_present() {
        let mut p = Presence::new(0.35, 5, 0.0);
        let mut s = 0x2545f4914f6cdd1du64;
        let mut jitter = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        // Reading (spikes at the speech level, consonants at the floor), then a pause.
        let mut present = Vec::new();
        for f in 0..400 {
            let level = if f < 300 && f % 3 != 0 { 2.0 } else { -3.0 };
            let v = level + jitter();
            present.push(p.push(v));
        }
        assert!(present[..75].iter().all(|&x| x), "warm-up");
        assert!(present[75..300].iter().all(|&x| x), "a consonant at the floor is carried");
        assert!(present[305..].iter().all(|&x| !x), "the pause");
        assert!(p.push(2.0), "the voice back");
    }

    #[test]
    fn a_steady_sound_is_not_the_voice_with_the_modulation_test() {
        let (mut plain, mut modulated) = (Presence::new(0.35, 5, 0.0), Presence::new(0.35, 5, 2.0));
        // 6 s of reading, a 2 s pause, then a steady hum (a fan) 60% of the way up to the reader's level.
        let level = |f: usize| match f {
            0..150 if !f.is_multiple_of(3) => 2.0,
            0..200 => -3.0,
            _ => 0.0,
        };
        let (a, b): (Vec<bool>, Vec<bool>) = (0..240).map(|f| (plain.push(level(f)), modulated.push(level(f)))).unzip();
        assert!(a[80..150].iter().chain(&b[80..150]).all(|&x| x), "reading");
        assert!(a[205..].iter().all(|&x| x), "the hum is the voice by its level alone");
        assert!(b[225..].iter().all(|&x| !x), "not once it has stayed steady for a second");
    }
}
