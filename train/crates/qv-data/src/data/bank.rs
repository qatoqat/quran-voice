//! `--noise-bank S`: `noise_rows`' noise made once per process instead of per utterance. Each of 60 entries is
//! S seconds of one noise as `noise_wave` and `fbank_power` make it (pink, brown and hiss 4 each; the fan at 32
//! pole frequencies over its 300-2000 Hz; the hum at 50 and 60 Hz, 8 harmonic phases each), and an utterance
//! takes its rows from a random offset of the entry its draws pick, wrapping round. The waveform, band limit
//! and fbank were three fifths of the loader's time; the rest of the augmentation is unchanged, but its draws
//! after the first noise differ from the per-utterance path's.
use super::{N_MELS, Rng, fbank_power, noise_wave};

pub const FANS: usize = 32;
const EACH: usize = 4;
const HUMS: usize = 8;

pub struct NoiseBank {
    /// Rows per entry (a multiple of 10, so every hum harmonic stays in phase across the wrap).
    pub rows: usize,
    plain: [Vec<Vec<f32>>; 3],
    fan: Vec<Vec<f32>>,
    hum: [Vec<Vec<f32>>; 2],
}

fn entry(kind: usize, fc: f32, f0: f32, rows: usize, seed: u64) -> Vec<f32> {
    fbank_power(&noise_wave(kind, fc, f0, (rows - 1) * 160 + 528, &mut Rng(0x5DEE_CE66_D1CE_4E5B ^ seed)))
}

impl NoiseBank {
    pub fn new(secs: f32) -> NoiseBank {
        let rows = ((secs * 100.0) as usize).div_ceil(10).max(1) * 10;
        let mut jobs: Vec<(usize, f32, f32)> = vec![];
        for k in [0, 1, 3] {
            jobs.extend((0..EACH).map(|_| (k, 0.0, 0.0)));
        }
        jobs.extend((0..FANS).map(|i| (2, Self::fan_hz(i), 0.0)));
        for f0 in [50.0, 60.0] {
            jobs.extend((0..HUMS).map(|_| (4, 0.0, f0)));
        }
        let made = crate::par::par_map(&jobs.iter().enumerate().collect::<Vec<_>>(), |&(i, &(k, fc, f0))| entry(k, fc, f0, rows, i as u64));
        let mut it = made.into_iter();
        let mut take = |n: usize| it.by_ref().take(n).collect::<Vec<_>>();
        let plain = [take(EACH), take(EACH), take(EACH)];
        let fan = take(FANS);
        let hum = [take(HUMS), take(HUMS)];
        NoiseBank { rows, plain, fan, hum }
    }

    fn fan_hz(i: usize) -> f32 {
        300.0 + 1700.0 * (i as f32 + 0.5) / FANS as f32
    }

    /// `n` rows of the noise `kind`, `fc` and `f0` select (`noise_rows`' draws), from a random offset.
    pub fn rows(&self, kind: usize, fc: f32, f0: f32, n: usize, rng: &mut Rng) -> Vec<f32> {
        let e = match kind {
            0 => &self.plain[0][rng.below(EACH)],
            1 => &self.plain[1][rng.below(EACH)],
            2 => &self.fan[(((fc - 300.0) / 1700.0 * FANS as f32) as usize).min(FANS - 1)],
            3 => &self.plain[2][rng.below(EACH)],
            _ => &self.hum[(f0 != 50.0) as usize][rng.below(HUMS)],
        };
        let mut out = Vec::with_capacity(n * N_MELS);
        let mut at = rng.below(self.rows);
        while out.len() < n * N_MELS {
            let k = (n - out.len() / N_MELS).min(self.rows - at);
            out.extend_from_slice(&e[at * N_MELS..(at + k) * N_MELS]);
            at = 0;
        }
        out
    }

    pub fn bytes(&self) -> usize {
        (3 * EACH + FANS + 2 * HUMS) * self.rows * N_MELS * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_rows_wrap_and_match_their_entry() {
        let b = NoiseBank::new(0.5);
        assert_eq!(b.rows, 50);
        assert!(b.fan.iter().all(|e| e.len() == 50 * N_MELS) && b.hum[1].len() == HUMS);
        let mut rng = Rng(3);
        let r = b.rows(2, 2000.0, 50.0, 120, &mut rng);
        assert_eq!(r.len(), 120 * N_MELS);
        let e = &b.fan[FANS - 1];
        let at = (0..50).find(|&a| e[a * N_MELS..(a + 1) * N_MELS] == r[..N_MELS]).unwrap();
        for t in 0..120 {
            assert_eq!(r[t * N_MELS..(t + 1) * N_MELS], e[(at + t) % 50 * N_MELS..((at + t) % 50 + 1) * N_MELS]);
        }
        assert!(r.iter().all(|v| v.is_finite() && *v > 0.0));
        assert_eq!(NoiseBank::new(0.5).plain[0][1], b.plain[0][1]);
    }
}
