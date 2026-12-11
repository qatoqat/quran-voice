//! Round 2's acoustic pack (docs: scout's ordered list), each part behind its own flag and drawing
//! from its own stream per (batch, item, part), so an arm with one part on sees the batches of the
//! arm without it but for that part, and no part takes a draw from the batch's own stream. Every
//! part transforms one item's features in place, frame for frame: lengths, order, labels and pauses
//! never change, and nothing is cut, spliced, reordered or mixed with another recording.
//!
//! The features are level-matched raw log-mel minus `norm`; the front end's floor ln(f32::EPSILON)
//! sits at `fl` = FLOOR + the item's level-match shift (`Corpus::level_shift`) in that domain.
//!   level_floor  the recording d nats quieter at the ADC: raw − d, clamped at the floor
//!   agc          a phone's AGC: a per-frame gain toward the loud half (fast attack, slow release)
//!   noise_tail   `mic_noise` at a lower contrast than `--mic-noise` draws, for items it skipped
//!   rir          late reverb on any source: slower decay low, faster high, Exp(1) fluctuation, ripple
//!   phone        an 8 kHz channel: nothing above fc (the floor), µ-law noise 35-40 dB under each frame
use super::{N_MELS, Rng, Stream, band_top, bins, mel_hz, mic_noise, mix, power};

/// ln(f32::EPSILON): where the fbank clamps power on [-1, 1] samples.
pub const FLOOR: f32 = -15.942385;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pack {
    /// (p, lo, hi, tlog lo, tlog hi) nats.
    pub level_floor: Option<(f32, f32, f32, f32, f32)>,
    /// (p, max gain nats, release lo, release hi frames).
    pub agc: Option<(f32, f32, f32, f32)>,
    /// (p, lo, hi) dB of contrast.
    pub noise_tail: Option<(f32, f32, f32)>,
    /// (p, T60 lo, T60 hi) s.
    pub rir: Option<(f32, f32, f32)>,
    pub phone: Option<f32>,
}

/// The parts, in the order they act (each its own stream).
#[derive(Clone, Copy)]
enum Part {
    Rir = 1,
    Tail,
    Floor,
    Agc,
    Phone,
}

fn on<T>(p: Option<T>, prob: impl Fn(&T) -> f32) -> Option<T> {
    p.filter(|v| prob(v) > 0.0)
}

impl Pack {
    pub fn from_lists(level_floor: &[f32], agc: &[f32], tail: &[f32], rir: &[f32], phone: f32) -> anyhow::Result<Pack> {
        let lf = match *level_floor {
            [] => None,
            [p, lo, hi] => Some((p, lo, hi, 0.0, 3.0)),
            [p, lo, hi, tl, th] => Some((p, lo, hi, tl, th)),
            _ => anyhow::bail!("--level-floor takes P,lo,hi[,tlog lo,tlog hi] (nats)"),
        };
        let agc = match *agc {
            [] => None,
            [p, g, lo, hi] => Some((p, g, lo.min(hi).max(1.0), hi.max(lo).max(1.0))),
            _ => anyhow::bail!("--agc takes P,max_gain_nats,release_lo,release_hi (frames)"),
        };
        let tail = match *tail {
            [] => None,
            [p, lo, hi] => Some((p, lo.min(hi), hi.max(lo))),
            _ => anyhow::bail!("--mic-noise-tail takes P,lo_db,hi_db"),
        };
        let rir = match *rir {
            [] => None,
            [p, lo, hi] => Some((p, lo.min(hi).max(0.05), hi.max(lo).max(0.05))),
            _ => anyhow::bail!("--rir takes P,t60_lo,t60_hi (s)"),
        };
        Ok(Pack { level_floor: on(lf, |v| v.0), agc: on(agc, |v| v.0), noise_tail: on(tail, |v| v.0), rir: on(rir, |v| v.0), phone: (phone > 0.0).then_some(phone.min(1.0)) })
    }

    pub fn any(&self) -> bool {
        *self != Pack::default()
    }

    /// rir, before `--mic-noise`; whether it acted (the caller then level-matches again).
    pub(super) fn before_noise(&self, x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), fl: f32, seed: u64, item: usize) -> bool {
        let Some((p, lo, hi)) = self.rir else { return false };
        let mut r = stream(seed, Part::Rir, item);
        if r.f() >= p {
            return false;
        }
        let t60 = lo + (hi - lo) * r.f();
        let hf = 0.5 + 0.3 * r.f();
        let drr = -10.0 + 10.0 * r.f();
        rir(x, norm, fl, t60, hf, drr, &mut r);
        true
    }

    /// After `--mic-noise` (`mic`: it acted): noise tail, floor, AGC, phone; whether any acted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn after_noise(&self, x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), fl: f32, seed: u64, item: usize, mic: bool, studio: bool, channel: Option<&([f32; N_MELS], usize)>, bank: Option<&super::bank::NoiseBank>) -> bool {
        let mut acted = false;
        if let Some((p, lo, hi)) = self.noise_tail {
            let mut r = stream(seed, Part::Tail, item);
            if r.f() < p && !mic {
                let target = lo + (hi - lo) * r.f();
                mic_noise(x, norm, &mut r, target, channel, bank);
                acted = true;
            }
        }
        if let Some((p, lo, hi, tlo, thi)) = self.level_floor {
            let mut r = stream(seed, Part::Floor, item);
            if r.f() < p {
                let (a, b) = if studio { (lo, hi) } else { (tlo, thi) };
                quieter(x, norm, fl, a + (b - a) * r.f());
                acted = true;
            }
        }
        if let Some((p, g, lo, hi)) = self.agc {
            let mut r = stream(seed, Part::Agc, item);
            if r.f() < p {
                let attack = 1.0 + 2.0 * r.f();
                let release = lo + (hi - lo) * r.f();
                agc(x, norm, fl, g, attack, release);
                acted = true;
            }
        }
        if let Some(p) = self.phone {
            let mut r = stream(seed, Part::Phone, item);
            if r.f() < p {
                let fc = if r.f() < 0.8 { 3400.0 + 600.0 * r.f() } else { 4700.0 + 600.0 * r.f() };
                let q = 35.0 + 5.0 * r.f();
                phone(x, norm, fl, fc, q, &mut r);
                acted = true;
            }
        }
        acted
    }
}

/// Part `part`'s stream for item `item` of the batch whose pack seed is `seed`.
fn stream(seed: u64, part: Part, item: usize) -> Rng {
    Rng(mix(seed ^ (part as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), Stream::Pack, item) | 1)
}

fn raw(v: f32, norm: &(Vec<f32>, Vec<f32>), b: usize) -> f32 {
    v * norm.1[b] + norm.0[b]
}

fn put(r: f32, norm: &(Vec<f32>, Vec<f32>), b: usize) -> f32 {
    (r - norm.0[b]) / norm.1[b]
}

/// The recording `d` nats quieter before the front end's floor: every bin's raw log-mel − d, never
/// under `fl`, so quiet bins pile up on the floor as a quiet microphone's do.
pub fn quieter(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), fl: f32, d: f32) {
    for (i, v) in x.iter_mut().enumerate() {
        let b = i % N_MELS;
        *v = put((raw(*v, norm, b) - d).max(fl), norm, b);
    }
}

/// Bins centred within 150–3000 Hz (data.rs's `VOICE`).
const VOICE: std::ops::Range<usize> = 5..53;

/// Each frame's AGC gain (nats): toward the voice-band level of the louder half of the frames, in
/// [0, gmax], following a lower target within `attack` frames and a higher one within `release`.
pub fn agc_gains(x: &[f32], norm: &(Vec<f32>, Vec<f32>), gmax: f32, attack: f32, release: f32) -> Vec<f32> {
    let level: Vec<f32> = x.chunks(N_MELS).map(|r| VOICE.map(|b| raw(r[b], norm, b)).sum::<f32>() / VOICE.len() as f32).collect();
    let mut sorted = level.clone();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return vec![];
    }
    let loud = sorted[n / 2..].iter().sum::<f32>() / (n - n / 2) as f32;
    let mut g = (loud - level[0]).clamp(0.0, gmax);
    level
        .iter()
        .map(|l| {
            let want = (loud - l).clamp(0.0, gmax);
            g += (want - g) / if want < g { attack } else { release };
            g
        })
        .collect()
}

/// A phone's AGC: `agc_gains` added to every bin under the 5.9 kHz band limit, floor included (a
/// digital gain lifts the pauses' noise with them).
pub fn agc(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), fl: f32, gmax: f32, attack: f32, release: f32) {
    let gains = agc_gains(x, norm, gmax, attack, release);
    let top = band_top();
    for (frame, g) in x.chunks_mut(N_MELS).zip(gains) {
        for (b, v) in frame.iter_mut().enumerate().take(top) {
            *v = put((raw(*v, norm, b) + g).max(fl), norm, b);
        }
    }
}

/// T60 per bin: `t60` up to 1 kHz, × `hf` from 4 kHz, linear in between.
pub fn t60s(t60: f32, hf: f32) -> [f32; N_MELS] {
    std::array::from_fn(|b| t60 * (1.0 - (1.0 - hf) * ((mel_hz(b) - 1000.0) / 3000.0).clamp(0.0, 1.0)))
}

/// Late reverberation on mel power rows `p` (in place): each band's exponential tail at its T60,
/// `drr` dB of reverberant to direct energy, every tail value times an Exp(1) draw (a tail is
/// diffuse noise, not a smooth envelope). Causal: frame t only gets the tails of frames < t.
pub fn reverb(p: &mut [f32], t60: &[f32; N_MELS], drr: f32, rng: &mut Rng) {
    let n = p.len() / N_MELS;
    let ratio = 10f32.powf(drr / 10.0);
    for b in 0..N_MELS {
        let decay = 10f32.powf(-6.0 * 0.01 / t60[b]);
        let c = ratio * (1.0 - decay) / decay;
        let mut tail = 0f32;
        for t in 0..n {
            let direct = p[t * N_MELS + b];
            p[t * N_MELS + b] = direct + tail * -(1.0 - rng.f()).ln();
            tail = decay * (tail + c * direct);
        }
    }
}

/// `reverb` on the bins under the band limit, then early reflections' comb ripple (±2-4 dB at a
/// 1-3 ms delay, smoothed by each band's width); never under `fl`.
pub fn rir(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), fl: f32, t60: f32, hf: f32, drr: f32, rng: &mut Rng) {
    let mut p = power(x, norm);
    reverb(&mut p, &t60s(t60, hf), drr, rng);
    let (amp, tau, phase) = ((2.0 + 2.0 * rng.f()) / 8.686, 0.001 + 0.002 * rng.f(), std::f32::consts::TAU * rng.f());
    let ripple: [f32; N_MELS] = std::array::from_fn(|b| {
        let width = 0.5 * (mel_hz(b + 1) - mel_hz(b.saturating_sub(1)));
        amp * (1.0 - width * tau).max(0.0) * (std::f32::consts::TAU * mel_hz(b) * tau + phase).cos()
    });
    let top = band_top();
    for (i, v) in x.iter_mut().enumerate() {
        let b = i % N_MELS;
        if b < top {
            *v = put((p[i].max(f32::MIN_POSITIVE).ln() + ripple[b]).max(fl), norm, b);
        }
    }
}

/// Mean mel power per bin of white noise through the front end, summing to 1 under `fc`.
fn white_under(fc: f32) -> [f32; N_MELS] {
    let w = super::WHITE.with(|w| *w);
    let sum: f32 = (0..N_MELS).filter(|&b| mel_hz(b) < fc).map(|b| w[b]).sum();
    std::array::from_fn(|b| if mel_hz(b) < fc { w[b] / sum } else { 0.0 })
}

/// An 8 kHz channel: bins centred over `fc` lose power over 200 Hz and sit on the floor beyond it;
/// under `fc`, µ-law noise `q` dB under each frame's power, white through the front end.
pub fn phone(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), fl: f32, fc: f32, q: f32, rng: &mut Rng) {
    let p = power(x, norm);
    let white = white_under(fc);
    let under = bins(0.0, fc);
    let k = 10f32.powf(-q / 10.0);
    for (t, frame) in x.chunks_mut(N_MELS).enumerate() {
        let row = &p[t * N_MELS..(t + 1) * N_MELS];
        let level: f32 = row[under.clone()].iter().sum();
        for (b, v) in frame.iter_mut().enumerate() {
            let f = mel_hz(b);
            let r = if f >= fc + 200.0 {
                fl
            } else {
                let cut = if f > fc { 30.0 * (f - fc) / 200.0 } else { 0.0 };
                let noise = k * level * white[b] * -(1.0 - rng.f()).ln();
                ((row[b] * (-cut).exp() + noise).max(f32::MIN_POSITIVE).ln()).max(fl)
            };
            *v = put(r, norm, b);
        }
    }
}

#[cfg(test)]
#[path = "pack_tests.rs"]
mod tests;
