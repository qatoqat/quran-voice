//! The live level match and the voice-band level (DESIGN §33). Offline tools match a whole recording's level
//! at once (`Listener::match_level`); live, `qv listen` and qv-engine take the mean of the louder half of the last
//! 10 s of filterbank rows. A silence drags that down, so a few seconds into a pause the room is raised towards
//! the reader's level and the energy VAD calls it speech. Held (QV_X_LEVEL_HOLD), the level is the running one
//! while the model hears phones; otherwise it stays where they were last heard, leaking slowly: never under the
//! running level, never over it by more than `QV_X_LEVEL_CAP`, and over where they were last heard only with it.
//! A loud noise no phone is heard in is then matched as without the hold and leaves nothing held behind it.

use super::fbank::N_MELS;

/// Rows the running level is taken over: 10 s.
const ROWS: usize = 1000;
/// Mel bins centred within 150–3000 Hz (80 bins over 20 Hz–8 kHz).
const VOICE_BINS: std::ops::RangeInclusive<usize> = 5..=52;

pub struct Level {
    rows: Vec<f32>,
    hold: Option<Hold>,
    held: Option<f32>,
    /// The running level when the model last heard phones.
    heard_at: Option<f32>,
}

/// The held level's leak (nats per second), and the most it stands above the running level (nats): a pause needs
/// up to 2.5 on the user's microphone.
#[derive(Clone, Copy)]
struct Hold {
    leak: f32,
    cap: f32,
}

impl Default for Level {
    fn default() -> Self {
        Self::new()
    }
}

impl Level {
    pub fn new() -> Self {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        let hold = num("QV_X_LEVEL_HOLD").map(|leak| Hold { leak, cap: num("QV_X_LEVEL_CAP").unwrap_or(2.5) });
        Level { rows: Vec::new(), hold, held: None, heard_at: None }
    }

    /// The shift that brings the new filterbank rows to `target`, the training speech level (`heard`: the model
    /// hears phones now, `Tracker::hearing`).
    pub fn shift(&mut self, new: &[f32], target: f32, heard: bool) -> f32 {
        self.rows.extend(new.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32));
        if self.rows.len() > ROWS {
            self.rows.drain(..self.rows.len() - ROWS);
        }
        let mut sorted = self.rows.clone();
        sorted.sort_by(f32::total_cmp);
        let half = sorted.len() / 2;
        let speech = sorted[half..].iter().sum::<f32>() / (sorted.len() - half) as f32;
        let Some(Hold { leak, cap }) = self.hold else { return target - speech };
        let secs = (new.len() / N_MELS) as f32 * 0.01;
        if heard {
            self.heard_at = Some(speech);
        }
        // A short window is not held: a bump of noise in the first seconds is half of what it takes.
        let held = match (self.held, self.heard_at) {
            (Some(h), Some(at)) if !heard && self.rows.len() == ROWS => speech.max((h - leak * secs).min(at)).min(speech + cap),
            _ => speech,
        };
        self.held = Some(held);
        target - held
    }
}

/// Voice-band level of one filterbank row: ln of the mean mel power of the bins centred within 150–3000 Hz.
/// A constant level shift moves it by that constant, which the tracker's presence test ignores.
pub fn voice(row: &[f32]) -> f32 {
    let bins = &row[VOICE_BINS];
    (bins.iter().map(|&v| f64::from(v).exp()).sum::<f64>() / bins.len() as f64).ln() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(level: f32, n: usize) -> Vec<f32> {
        vec![level; n * N_MELS]
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    fn held(leak: f32, cap: f32) -> Level {
        Level { rows: Vec::new(), hold: Some(Hold { leak, cap }), held: None, heard_at: None }
    }

    fn copy(l: &Level) -> Level {
        Level { rows: l.rows.clone(), hold: l.hold, held: l.held, heard_at: l.heard_at }
    }

    /// The running level: the mean of the louder half of the window.
    fn running(l: &Level) -> f32 {
        let mut s = l.rows.clone();
        s.sort_by(f32::total_cmp);
        s[s.len() / 2..].iter().sum::<f32>() / (s.len() - s.len() / 2) as f32
    }

    #[test]
    fn without_the_hold_it_is_the_louder_half() {
        let mut l = Level { rows: Vec::new(), hold: None, held: None, heard_at: None };
        assert!(near(l.shift(&rows(1.0, 600), -3.64, false), -4.64));
        // 400 quiet rows: the louder half is still the reading.
        assert!(near(l.shift(&rows(-5.0, 400), -3.64, false), -4.64));
        // 300 more: the louder half takes in the quiet rows, and the room is raised by 2.4 nats.
        assert!(near(l.shift(&rows(-5.0, 300), -3.64, false), -2.24));
    }

    /// Steps of 100 rows (1 s) at `level`; the last shift.
    fn steps(l: &mut Level, level: f32, n: usize, heard: bool) -> f32 {
        (0..n).map(|_| l.shift(&rows(level, 100), 0.0, heard)).last().unwrap()
    }

    #[test]
    fn held_it_follows_a_voice_heard_and_leaks_in_silence() {
        let mut l = held(0.02, 2.5);
        assert!(near(l.shift(&rows(1.0, 1000), 0.0, true), -1.0));
        // 10 s of a room 2 nats down: the louder half falls to it, the held level 0.1 nats (once that half has fallen).
        assert!(near(steps(&mut l, -1.0, 10, false), -0.9));
        assert!(near(l.shift(&rows(3.0, 1000), 0.0, true), -3.0));
        let mut quiet = copy(&l);
        // A quieter reading: followed at once while phones are heard, else leaked.
        assert!(near(steps(&mut l, 0.0, 6, true), -2.4));
        assert!(near(steps(&mut quiet, 0.0, 6, false), -2.98));
    }

    #[test]
    fn a_short_bump_is_not_held() {
        // 0.3 s of noise 6 nats over the reader, at a session's start or after 10 s of reading, then the reader, never
        // heard: the held level is never 0.5 nat over the running level, and both are back by 10 s.
        for before in [false, true] {
            let mut l = held(0.02, 2.5);
            if before {
                l.shift(&rows(0.0, 1000), 0.0, true);
            }
            l.shift(&rows(6.0, 30), 0.0, false);
            for k in 1..=300 {
                let s = l.shift(&rows(0.0, 10), 0.0, false);
                assert!(-s - running(&l) < 0.5, "{before} {k}: held {} running {}", -s, running(&l));
                assert!(k < 97 || s.abs() < 0.5, "{before} {k}: held {}", -s);
            }
        }
    }

    #[test]
    fn noise_is_held_no_higher_than_the_reader_was_last_heard_at() {
        // 5 s of noise 4 nats over the reader, no phone heard in it, fill the louder half: as it leaves the window the
        // reader is back at their level, as without the hold, heard or not.
        let mut l = held(0.02, 2.5);
        l.shift(&rows(0.0, 1000), 0.0, true);
        assert!(near(steps(&mut l, 4.0, 5, false), -4.0));
        assert!(near(steps(&mut l, 0.0, 10, false), -0.0));
        // 1 s of it the model hears phones in raises the louder half 0.8 nats: the reader, no longer heard, stays
        // shifted down by that at most; heard, by nothing.
        let mut l = held(0.02, 2.5);
        l.shift(&rows(0.0, 1000), 0.0, true);
        assert!(near(steps(&mut l, 4.0, 1, true), -0.8));
        let mut heard = copy(&l);
        assert!(near(steps(&mut l, 0.0, 10, false), -0.78));
        assert!(near(steps(&mut heard, 0.0, 10, true), 0.0));
    }

    #[test]
    fn it_stands_no_more_than_the_cap_over_the_running_level() {
        // A pause deeper than the cap: the room is raised by the rest.
        let mut l = held(0.02, 2.5);
        l.shift(&rows(1.0, 1000), 0.0, true);
        assert!(near(steps(&mut l, -5.0, 10, false), 2.5));
    }

    #[test]
    fn voice_band() {
        let mut row = vec![-15.0f32; N_MELS];
        row[VOICE_BINS].iter_mut().for_each(|v| *v = 2.0);
        assert!((voice(&row) - 2.0).abs() < 1e-5);
    }
}
