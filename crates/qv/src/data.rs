use anyhow::Result;
use qv_audio::fbank::N_MELS;
use qv_audio::store::Shard;
use std::path::Path;

pub struct Corpus {
    pub shards: Vec<Shard>,
    /// Targets derived from the reference per (shard, utterance), so phonemizer fixes need no re-prep.
    pub units: Vec<Vec<Vec<u8>>>,
    /// (shard, utterance)
    pub train: Vec<(usize, usize)>,
    pub valid: Vec<(usize, usize)>,
    /// Shard paths without extension, parallel to `shards`.
    pub stems: Vec<std::path::PathBuf>,
    /// Probability that a training batch gets the room augmentation (noise, reverb, channel).
    pub room_aug: f32,
    /// Range of the tempo change applied to each training utterance (rate > 1 is faster).
    pub tempo: (f32, f32),
    /// SNR range (dB) of the room augmentation's added noise.
    pub noise_snr: (f32, f32),
    /// Probability that a room-augmented utterance gets 1-3 s of mumbling (500 Hz low-pass, -10 dB).
    pub mumble: f32,
    /// Shift every utterance to the training speech level, as `Listener::match_level` does at
    /// inference. Phone and learner clips are 10–25 dB quieter than studio audio; without this the
    /// model learns them at a level it never sees live. Also set by `QV_LEVEL_MATCH=1` (for eval-per).
    pub level_match: bool,
}

pub struct Batch {
    pub feats: Vec<f32>,
    pub b: usize,
    pub t: usize,
    pub lens: Vec<usize>,
    pub targets: Vec<Vec<u8>>,
}

/// xorshift64* — deterministic, dependency-free randomness for augmentation and shuffling.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

impl Corpus {
    pub fn open(dir: &Path, valid_reciters: &[String], reference: &qv_text::reference::Reference) -> Result<Self> {
        // `dir` may list several directories separated by commas.
        let mut stems: Vec<std::path::PathBuf> = Vec::new();
        for d in dir.to_string_lossy().split(',') {
            stems.extend(
                std::fs::read_dir(d)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|e| e == "json"))
                    .map(|p| p.with_extension("")),
            );
        }
        stems.sort();
        let mut c = Corpus { shards: vec![], units: vec![], train: vec![], valid: vec![], stems: vec![], room_aug: 0.0, tempo: (0.9, 1.1), noise_snr: (5.0, 30.0), mumble: 0.0, level_match: std::env::var("QV_LEVEL_MATCH").is_ok() };
        for s in stems {
            let shard = Shard::open(&s)?;
            let si = c.shards.len();
            let units: Vec<Vec<u8>> = shard
                .index
                .iter()
                .map(|u| reference.span_units(u.surah, u.ayah_from, u.ayah_to).unwrap_or_default())
                .collect();
            for (ui, u) in shard.index.iter().enumerate() {
                let n = units[ui].len();
                if n == 0 || qv_model_frames(u.frames as usize) < n * 12 / 10 + 2 {
                    continue;
                }
                // `hash5`: hold out ~20% of learner speakers (UUID ids) by a stable hash.
                let hashed = valid_reciters.iter().any(|r| r == "hash5")
                    && u.reciter.len() == 36
                    && u.reciter.bytes().fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)) % 5 == 0;
                if hashed || valid_reciters.iter().any(|r| *r == u.reciter || r == "*") {
                    c.valid.push((si, ui));
                } else {
                    c.train.push((si, ui));
                }
            }
            c.shards.push(shard);
            c.units.push(units);
            c.stems.push(s);
        }
        Ok(c)
    }

    pub fn frames(&self, (s, u): (usize, usize)) -> usize {
        self.shards[s].index[u].frames as usize
    }

    /// Global per-bin mean and std over a sample of training utterances.
    pub fn norm_stats(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut sum = vec![0f64; N_MELS];
        let mut sq = vec![0f64; N_MELS];
        let mut count = 0f64;
        let step = (self.train.len() / n.max(1)).max(1);
        for &(s, u) in self.train.iter().step_by(step) {
            let f = self.shards[s].feats(&self.shards[s].index[u]);
            for row in f.chunks(N_MELS) {
                for (i, v) in row.iter().enumerate() {
                    let v = v.to_f32() as f64;
                    sum[i] += v;
                    sq[i] += v * v;
                }
                count += 1.0;
            }
        }
        let mean: Vec<f32> = sum.iter().map(|s| (s / count) as f32).collect();
        let std = sq.iter().zip(&mean).map(|(q, m)| ((q / count - (*m as f64).powi(2)).max(1e-6).sqrt()) as f32).collect();
        (mean, std)
    }

    /// Length-bucketed batches whose padded size stays under `max_frames` (10 ms frames).
    pub fn batches(&self, items: &[(usize, usize)], max_frames: usize, rng: &mut Rng) -> Vec<Vec<(usize, usize)>> {
        let mut v = items.to_vec();
        rng.shuffle(&mut v);
        let mut out = Vec::new();
        for window in v.chunks_mut(2000) {
            window.sort_by_key(|&k| self.frames(k));
            let mut cur: Vec<(usize, usize)> = Vec::new();
            for &k in window.iter() {
                let longest = self.frames(k);
                if !cur.is_empty() && longest * (cur.len() + 1) > max_frames {
                    out.push(std::mem::take(&mut cur));
                }
                cur.push(k);
            }
            if !cur.is_empty() {
                out.push(cur);
            }
        }
        rng.shuffle(&mut out);
        out
    }

    fn normalized(&self, (s, u): (usize, usize), norm: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let raw = self.shards[s].feats(&self.shards[s].index[u]);
        let mut shift = 0.0;
        if self.level_match {
            // Mean log-mel of the louder half of frames -> -3.64 (see `Listener::match_level`).
            let mut e: Vec<f32> = raw.chunks(N_MELS).map(|r| r.iter().map(|v| v.to_f32()).sum::<f32>() / N_MELS as f32).collect();
            e.sort_by(f32::total_cmp);
            let n = e.len();
            if n > 0 {
                shift = -3.64 - e[n / 2..].iter().sum::<f32>() / (n - n / 2) as f32;
            }
        }
        raw.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v.to_f32() + shift - norm.0[i]) / norm.1[i])).collect()
    }

    /// Quietest frame of an utterance, used as its noise floor for synthetic pauses.
    fn floor_frame(x: &[f32]) -> Vec<f32> {
        x.chunks(N_MELS).min_by(|a, b| a.iter().sum::<f32>().total_cmp(&b.iter().sum::<f32>())).unwrap_or(&[0.0; N_MELS]).to_vec()
    }

    fn pause(floor: &[f32], frames: usize, rng: &mut Rng, out: &mut Vec<f32>) {
        for _ in 0..frames {
            out.extend(floor.iter().map(|v| v + 0.1 * (rng.f() - 0.5)));
        }
    }

    pub fn make_batch(&self, keys: &[(usize, usize)], norm: &(Vec<f32>, Vec<f32>), aug: Option<&mut Rng>) -> Batch {
        let mut aug = aug;
        let budget = keys.iter().map(|&k| self.frames(k)).max().unwrap_or(0);
        let mut items = Vec::with_capacity(keys.len());
        // Drawn only when enabled, so runs without it keep their random stream.
        let room = self.room_aug > 0.0 && aug.as_deref_mut().is_some_and(|rng| rng.f() < self.room_aug);
        for &(s, u) in keys {
            let mut x = self.normalized((s, u), norm);
            let mut target = self.units[s][u].clone();
            if let Some(rng) = aug.as_deref_mut() {
                let floor = Self::floor_frame(&x);
                // Consecutive ayahs of the same reciter with pauses, within the batch's padded length.
                if rng.f() < 0.35 {
                    let mut next = u + 1;
                    while next < self.shards[s].index.len() && next <= u + 3 {
                        let (prev, cur) = (&self.shards[s].index[next - 1], &self.shards[s].index[next]);
                        let gap = 10 + rng.below(90);
                        if (cur.surah, cur.ayah_from) != (prev.surah, prev.ayah_to + 1) || x.len() / N_MELS + gap + cur.frames as usize > budget || self.units[s][next].is_empty() {
                            break;
                        }
                        Self::pause(&floor, gap, rng, &mut x);
                        x.extend(self.normalized((s, next), norm));
                        let add = &self.units[s][next];
                        let skip = (target.last() == add.first()) as usize;
                        target.extend_from_slice(&add[skip..]);
                        next += 1;
                    }
                }
                if rng.f() < 0.5 {
                    let room = budget.saturating_sub(x.len() / N_MELS);
                    let (pre, post) = (rng.below(room.min(150) + 1), rng.below(room.min(150) + 1));
                    let (pre, post) = if pre + post > room { (room / 2, room - room / 2) } else { (pre, post) };
                    let mut y = Vec::with_capacity(x.len() + (pre + post) * N_MELS);
                    Self::pause(&floor, pre, rng, &mut y);
                    y.extend_from_slice(&x);
                    Self::pause(&floor, post, rng, &mut y);
                    x = y;
                }
                let rate = self.tempo.0 + (self.tempo.1 - self.tempo.0) * rng.f();
                let stretched = tempo(&x, rate);
                if qv_model_frames(stretched.len() / N_MELS) >= target.len() * 12 / 10 + 2 {
                    x = stretched;
                }
                vtlp(&mut x, 0.88 + 0.24 * rng.f());
                // Random recording level: a raw log-mel shift of ±2 nats (about ±9 dB), applied in
                // the normalized domain as shift / std per bin.
                // Studio recordings only: phone and learner clips already carry a real room.
                let reciter = &self.shards[s].index[u].reciter;
                if room && reciter != "tlog" && reciter.len() != 36 {
                    room_augment(&mut x, norm, rng, self.noise_snr, self.mumble);
                }
                let gain = (rng.f() - 0.5) * if self.room_aug > 0.0 { 4.6 } else { 4.0 };
                for frame in x.chunks_mut(N_MELS) {
                    for (b, v) in frame.iter_mut().enumerate() {
                        *v += gain / norm.1[b];
                    }
                }
                spec_augment(&mut x, rng);
            }
            items.push((x, target));
        }
        let t = items.iter().map(|(x, _)| x.len() / N_MELS).max().unwrap_or(0);
        let b = items.len();
        let mut feats = vec![0f32; b * t * N_MELS];
        let mut lens = Vec::with_capacity(b);
        let mut targets = Vec::with_capacity(b);
        for (i, (x, units)) in items.into_iter().enumerate() {
            feats[i * t * N_MELS..i * t * N_MELS + x.len()].copy_from_slice(&x);
            lens.push(x.len() / N_MELS);
            targets.push(units);
        }
        Batch { feats, b, t, lens, targets }
    }
}

fn qv_model_frames(t: usize) -> usize {
    qv_model::out_frames(t)
}

/// Time-stretch features by linear interpolation between frames (rate > 1 = faster).
fn tempo(x: &[f32], rate: f32) -> Vec<f32> {
    let n = x.len() / N_MELS;
    let m = ((n as f32) / rate).floor() as usize;
    let mut out = Vec::with_capacity(m * N_MELS);
    for j in 0..m {
        let p = j as f32 * rate;
        let i = (p as usize).min(n - 1);
        let k = (i + 1).min(n - 1);
        let w = p - i as f32;
        for b in 0..N_MELS {
            out.push(x[i * N_MELS + b] * (1.0 - w) + x[k * N_MELS + b] * w);
        }
    }
    out
}

/// Vocal-tract length perturbation: warp the mel axis by `alpha` with linear interpolation.
fn vtlp(x: &mut [f32], alpha: f32) {
    let mut row = [0f32; N_MELS];
    for frame in x.chunks_mut(N_MELS) {
        for (f, r) in row.iter_mut().enumerate() {
            let p = (f as f32 * alpha).min((N_MELS - 1) as f32);
            let i = p as usize;
            let k = (i + 1).min(N_MELS - 1);
            let w = p - i as f32;
            *r = frame[i] * (1.0 - w) + frame[k] * w;
        }
        frame.copy_from_slice(&row);
    }
}

/// Centre frequency (Hz) of mel bin `b` (80 bins over 20 Hz–8 kHz, as `qv_audio::fbank`).
fn mel_hz(b: usize) -> f32 {
    let mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(20.0), mel(8000.0));
    700.0 * (((lo + (hi - lo) * (b + 1) as f32 / (N_MELS + 1) as f32) / 1127.0).exp() - 1.0)
}

/// Power per mel band of a synthetic stationary noise, summing to 1. Band power is the spectral
/// density at the band centre times the band width (∝ 700 + f); nothing above the 5.9 kHz band limit.
fn noise_shape(rng: &mut Rng) -> [f32; N_MELS] {
    let kind = rng.below(5);
    let fc = 300.0 + 1700.0 * rng.f();
    let mut shape = [0f32; N_MELS];
    for (b, v) in shape.iter_mut().enumerate() {
        let f = mel_hz(b);
        let density = match kind {
            0 => 1.0 / f,                          // pink
            1 => 1.0 / (f * f),                    // brown
            2 => 1.0 / (1.0 + (f / fc).powi(2)),   // fan, air conditioner
            3 => 1.0,                              // hiss
            _ => 0.02 / f,                         // hum: a pink bed under the harmonics below
        };
        // Microphones and rooms roll off below ~150 Hz; without this brown noise and hum put all
        // their power into the two lowest bands, far outside anything recorded.
        let rolloff = (f / (f + 150.0)).powi(2);
        *v = if f < 5900.0 { density * rolloff * (700.0 + f) } else { 0.0 };
    }
    let sum: f32 = shape.iter().sum();
    shape.iter_mut().for_each(|v| *v /= sum);
    if kind == 4 {
        let f0 = if rng.below(2) == 0 { 50.0 } else { 60.0 };
        for h in 1..=8 {
            let b = (0..N_MELS).min_by(|&a, &c| (mel_hz(a) - f0 * h as f32).abs().total_cmp(&(mel_hz(c) - f0 * h as f32).abs())).unwrap();
            shape[b] += 0.6f32.powi(h) * (f0 * h as f32 / (f0 * h as f32 + 150.0)).powi(2);
        }
        let sum: f32 = shape.iter().sum();
        shape.iter_mut().for_each(|v| *v /= sum);
    }
    shape
}

/// Room and device simulation on normalized log-mel features (DESIGN §7.3): late reverberation as
/// an exponential tail on each band's power envelope (T60 0.2–0.8 s), additive stationary noise at
/// 5–30 dB SNR, and a smooth microphone response (±6 dB) with an optional narrow-band cutoff.
fn room_augment(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng, snr: (f32, f32), mumble: f32) {
    let n = x.len() / N_MELS;
    if n == 0 {
        return;
    }
    let mut p: Vec<f32> = x.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(b, v)| (v * norm.1[b] + norm.0[b]).exp())).collect();
    if rng.f() < 0.5 {
        let t60 = 0.2 + 0.6 * rng.f();
        let decay = 10f32.powf(-6.0 * 0.01 / t60);
        // Reverberant-to-direct energy between -10 and 0 dB.
        let ratio = 10f32.powf(-rng.f());
        let c = ratio * (1.0 - decay) / decay;
        for b in 0..N_MELS {
            let mut tail = 0f32;
            for t in 0..n {
                let direct = p[t * N_MELS + b];
                p[t * N_MELS + b] = direct + tail;
                tail = decay * (tail + c * direct);
            }
        }
    }
    // Mumbling: 1-3 s of the speech low-passed at ~500 Hz and 10 dB quieter (heard, but not its
    // consonants). Drawn only when enabled, so runs without it keep their random stream.
    if mumble > 0.0 && rng.f() < mumble {
        let len = (100 + rng.below(201)).min(n);
        let t0 = rng.below(n - len + 1);
        let cut = (0..N_MELS).find(|&b| mel_hz(b) > 500.0).unwrap_or(N_MELS);
        for frame in p.chunks_mut(N_MELS).skip(t0).take(len) {
            for (b, v) in frame.iter_mut().enumerate() {
                *v *= if b >= cut { 1e-3 } else { 0.1 };
            }
        }
    }
    if rng.f() < 0.8 {
        let mut level: Vec<f32> = p.chunks(N_MELS).map(|r| r.iter().sum()).collect();
        level.sort_by(f32::total_cmp);
        let speech = level[n / 2..].iter().sum::<f32>() / (n - n / 2) as f32;
        let snr_db = snr.0 + (snr.1 - snr.0) * rng.f();
        let noise = speech / 10f32.powf(snr_db / 10.0);
        let shape = noise_shape(rng);
        let mut drift = 0f32;
        for frame in p.chunks_mut(N_MELS) {
            drift = (drift + 0.1 * (rng.f() - 0.5)).clamp(-0.35, 0.35);
            let g = noise * drift.exp();
            for (v, s) in frame.iter_mut().zip(&shape) {
                *v += g * s * (0.6 + 0.8 * rng.f());
            }
        }
    }
    let mut curve = [0f32; N_MELS];
    let mut cutoff = N_MELS;
    if rng.f() < 0.5 {
        for _ in 0..2 {
            let (amp, k, phase) = (0.69 * (2.0 * rng.f() - 1.0), 0.5 + 2.5 * rng.f(), 6.283 * rng.f());
            for (b, c) in curve.iter_mut().enumerate() {
                *c += amp * (k * 3.1416 * b as f32 / N_MELS as f32 + phase).cos();
            }
        }
        if rng.f() < 0.3 {
            let fc = 3400.0 + 2500.0 * rng.f();
            cutoff = (0..N_MELS).find(|&b| mel_hz(b) > fc).unwrap_or(N_MELS);
        }
    }
    let floor: Vec<f32> = (0..N_MELS).map(|b| p.iter().skip(b).step_by(N_MELS).cloned().fold(f32::MAX, f32::min)).collect();
    // Bands above the 5.9 kHz band limit sit at the floor with a tiny variance; leave them alone.
    let top = (0..N_MELS).find(|&b| mel_hz(b) >= 5900.0).unwrap_or(N_MELS);
    for (t, frame) in x.chunks_mut(N_MELS).enumerate() {
        for (b, v) in frame.iter_mut().enumerate().take(top) {
            let e = if b >= cutoff { floor[b] } else { p[t * N_MELS + b] };
            // Never above what loud speech reaches in a band (about +3 after normalization).
            *v = ((e.max(f32::EPSILON).ln() + curve[b] - norm.0[b]) / norm.1[b]).min(v.max(3.0));
        }
    }
}

fn spec_augment(x: &mut [f32], rng: &mut Rng) {
    let n = x.len() / N_MELS;
    for _ in 0..2 {
        let w = rng.below(15);
        let f0 = rng.below(N_MELS - w);
        for t in 0..n {
            x[t * N_MELS + f0..t * N_MELS + f0 + w].fill(0.0);
        }
    }
    let masks = (n / 100).min(10);
    for _ in 0..masks {
        let w = rng.below((n / 20).clamp(1, 40));
        let t0 = rng.below(n.saturating_sub(w).max(1));
        x[t0 * N_MELS..(t0 + w).min(n) * N_MELS].fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_augment_is_finite_and_bounded() {
        let norm = (vec![-6.0f32; N_MELS], vec![3.0f32; N_MELS]);
        let mut rng = Rng(7);
        for _ in 0..200 {
            // 2 s of "speech" bursts over a quiet floor.
            let clean: Vec<f32> = (0..200 * N_MELS).map(|i| if (i / N_MELS / 20) % 2 == 0 { 1.0 + 0.3 * rng.f() } else { -2.0 + 0.1 * rng.f() }).collect();
            let mut x = clean.clone();
            room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.5);
            assert!(x.iter().all(|v| v.is_finite()));
            // Total power of the loud frames grows by at most reverb (x2), noise at 5 dB with its
            // modulation (x1.7) and the microphone curve (x4): 2.6 nats; a cutoff can only lower it.
            let power = |v: &[f32]| v.iter().take(20 * N_MELS).map(|a| (a * 3.0 - 6.0).exp()).sum::<f32>().ln();
            let d = power(&x) - power(&clean);
            assert!(d < 2.7, "loud frames gained {d} nats");
        }
        let s = noise_shape(&mut rng);
        assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-3 && s[N_MELS - 1] == 0.0);
    }

    /// Debug on real features: `cargo test --release -p qv room_real -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn room_real() {
        let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open("../../runs/v5/norm.json").unwrap()).unwrap();
        let mut rng = Rng(11);
        let (mut worst, mut bad) = (0f32, 0);
        for dir in ["feats", "feats-site", "feats-zaib"] {
            for e in std::fs::read_dir(format!("../../data/{dir}")).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "json")) {
                let shard = Shard::open(&e.path().with_extension("")).unwrap();
                for u in shard.index.iter().step_by(shard.index.len() / 60 + 1) {
                    let raw = shard.feats(u);
                    let clean: Vec<f32> = raw.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v.to_f32() - norm.0[i]) / norm.1[i])).collect();
                    let mut x = clean.clone();
                    room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.5);
                    let nonfinite = x.iter().filter(|v| !v.is_finite()).count();
                    let d = x.iter().zip(&clean).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    if nonfinite > 0 || d > 8.0 {
                        bad += 1;
                        let k = x.iter().zip(&clean).position(|(a, b)| !a.is_finite() || (a - b).abs() > 8.0).unwrap();
                        println!("{:?} frames {} nonfinite {nonfinite} max|d| {d} at bin {} clean {} raw {}", e.file_name(), u.frames, k % N_MELS, clean[k], raw[k].to_f32());
                    }
                    worst = worst.max(d);
                }
            }
        }
        println!("bad {bad}/200, worst mean |delta| {worst} (normalized units), norm std range {:?}", (norm.1.iter().cloned().fold(f32::MAX, f32::min), norm.1.iter().cloned().fold(f32::MIN, f32::max)));
    }
}
