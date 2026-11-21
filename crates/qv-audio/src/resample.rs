use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

/// The training audio (tarteel-ai/everyayah) is band-limited at about 6 kHz, so every input is
/// low-passed to this before features; otherwise the top mel bins are far out of distribution.
pub const BAND_LIMIT_HZ: f64 = 5900.0;

/// Windowed-sinc resampler to 16 kHz with the band limit (Hann window, 24 zero crossings per side).
pub fn to_16k(x: &[f32], from: u32) -> Vec<f32> {
    resample_lp(x, from, crate::SAMPLE_RATE, Some(BAND_LIMIT_HZ))
}

pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    resample_lp(x, from, to, None)
}

/// Resample, low-passing at `cutoff_hz` (or just below the lower Nyquist when `None`).
pub fn resample_lp(x: &[f32], from: u32, to: u32, cutoff_hz: Option<f64>) -> Vec<f32> {
    if (from == to && cutoff_hz.is_none()) || x.is_empty() {
        return x.to_vec();
    }
    let Some(k) = Kernel::get(from, to, cutoff_hz) else { return resample_direct(x, from, to, cutoff_hz) };
    let n_out = (x.len() as f64 * to as f64 / from as f64).floor() as usize;
    let h = k.half as usize;
    // Zeros around the signal stand for the samples outside it.
    let mut xp = vec![0.0f32; x.len() + 2 * h + 1];
    xp[h..h + x.len()].copy_from_slice(x);
    (0..n_out as u64)
        .map(|j| {
            let (c, phase) = ((j * k.q / k.p) as usize, (j * k.q % k.p) as usize);
            dot(k.phase(phase), &xp[c + 1..c + 1 + 2 * h])
        })
        .collect()
}

/// The windowed-sinc kernel (Hann window, 24 zero crossings per side) tabulated per phase: for a
/// rate ratio p/q in lowest terms, output j sits at input j·q/p, whose fraction is one of p values,
/// so every output sample is one dot product with precomputed taps.
struct Kernel {
    p: u64,
    q: u64,
    half: i64,
    taps: Vec<f32>,
}

/// Rate pairs whose phase count exceeds this are resampled directly (slowly) instead.
const MAX_PHASES: u64 = 4096;

impl Kernel {
    fn get(from: u32, to: u32, cutoff_hz: Option<f64>) -> Option<Arc<Kernel>> {
        static CACHE: OnceLock<Mutex<HashMap<(u32, u32, u64), Arc<Kernel>>>> = OnceLock::new();
        let key = (from, to, cutoff_hz.map_or(u64::MAX, f64::to_bits));
        let cache = CACHE.get_or_init(Default::default);
        if let Some(k) = cache.lock().unwrap().get(&key) {
            return Some(k.clone());
        }
        let g = gcd(from as u64, to as u64);
        let (p, q) = (to as u64 / g, from as u64 / g);
        if p > MAX_PHASES {
            return None;
        }
        let cutoff = cutoff_of(from, to, cutoff_hz);
        let half = (ZC / cutoff).ceil() as i64;
        let mut taps = Vec::with_capacity(p as usize * 2 * half as usize);
        for phase in 0..p {
            let frac = phase as f64 / p as f64;
            for i in 0..2 * half {
                taps.push(tap((frac + (half - 1 - i) as f64) * cutoff, cutoff) as f32);
            }
        }
        let k = Arc::new(Kernel { p, q, half, taps });
        cache.lock().unwrap().insert(key, k.clone());
        Some(k)
    }

    fn phase(&self, phase: usize) -> &[f32] {
        let n = 2 * self.half as usize;
        &self.taps[phase * n..(phase + 1) * n]
    }
}

const ZC: f64 = 24.0;

fn cutoff_of(from: u32, to: u32, cutoff_hz: Option<f64>) -> f64 {
    let ratio = to as f64 / from as f64;
    let cutoff = ratio.min(1.0) * 0.95;
    cutoff_hz.map_or(cutoff, |hz| cutoff.min(hz / (from as f64 / 2.0)))
}

/// The kernel at `d` input samples (scaled by the cutoff) from the output's position.
fn tap(d: f64, cutoff: f64) -> f64 {
    if d.abs() > ZC {
        return 0.0;
    }
    let s = if d.abs() < 1e-9 { 1.0 } else { (PI * d).sin() / (PI * d) };
    s * (0.5 + 0.5 * (PI * d / ZC).cos()) * cutoff
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Eight running sums, so the compiler vectorises it.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ac.zip(bc) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// The kernel evaluated afresh for every output sample (sin and cos per tap): for rate pairs with
/// too many phases to tabulate, and as the reference the tabulated form is tested against.
pub fn resample_direct(x: &[f32], from: u32, to: u32, cutoff_hz: Option<f64>) -> Vec<f32> {
    let ratio = to as f64 / from as f64;
    let cutoff = cutoff_of(from, to, cutoff_hz);
    let half = (ZC / cutoff).ceil() as i64;
    let n_out = (x.len() as f64 * ratio).floor() as usize;
    let mut out = Vec::with_capacity(n_out);
    for j in 0..n_out {
        let t = j as f64 / ratio;
        let c = t.floor() as i64;
        let mut acc = 0.0f64;
        for k in (c - half + 1)..=(c + half) {
            if k < 0 || k as usize >= x.len() {
                continue;
            }
            acc += x[k as usize] as f64 * tap((t - k as f64) * cutoff, cutoff);
        }
        out.push(acc as f32);
    }
    out
}

/// Streaming form of [`to_16k`] for live input: callers push chunks of any size and get the same
/// samples a whole-signal resample would give. Resampling each chunk on its own instead clicks at
/// every boundary and drops fractional samples, which garbles microphone input.
pub struct Stream16k {
    kernel: Option<Arc<Kernel>>,
    from: u32,
    buf: Vec<f32>,
    /// Absolute input index of `buf[0]` (negative: the zeros before the stream).
    start: i64,
    /// Next output sample to produce.
    next: u64,
}

impl Stream16k {
    pub fn new(from: u32) -> Self {
        let kernel = Kernel::get(from, crate::SAMPLE_RATE, Some(BAND_LIMIT_HZ));
        let half = kernel.as_ref().map_or_else(|| (ZC / cutoff_of(from, crate::SAMPLE_RATE, Some(BAND_LIMIT_HZ))).ceil() as i64, |k| k.half);
        Self { kernel, from, buf: vec![0.0; half as usize], start: -half, next: 0 }
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        self.buf.extend_from_slice(x);
        let end = self.start + self.buf.len() as i64;
        let mut out = Vec::new();
        let Some(k) = self.kernel.clone() else {
            // No table for this rate: resample what is buffered directly, the old slow way.
            return self.push_direct(end);
        };
        let h = k.half;
        loop {
            let (c, phase) = ((self.next * k.q / k.p) as i64, (self.next * k.q % k.p) as usize);
            if c + h >= end {
                break;
            }
            let from = (c - h + 1 - self.start) as usize;
            out.push(dot(k.phase(phase), &self.buf[from..from + 2 * h as usize]));
            self.next += 1;
        }
        let keep_from = ((self.next * k.q / k.p) as i64 - h + 1).max(self.start);
        self.drain_to(keep_from);
        out
    }

    fn push_direct(&mut self, end: i64) -> Vec<f32> {
        let ratio = crate::SAMPLE_RATE as f64 / self.from as f64;
        let cutoff = cutoff_of(self.from, crate::SAMPLE_RATE, Some(BAND_LIMIT_HZ));
        let half = (ZC / cutoff).ceil() as i64;
        let mut out = Vec::new();
        loop {
            let t = self.next as f64 / ratio;
            let c = t.floor() as i64;
            if c + half >= end {
                break;
            }
            let mut acc = 0.0f64;
            for k in (c - half + 1)..=(c + half) {
                acc += self.buf[(k - self.start) as usize] as f64 * tap((t - k as f64) * cutoff, cutoff);
            }
            out.push(acc as f32);
            self.next += 1;
        }
        let keep_from = ((self.next as f64 / ratio).floor() as i64 - half + 1).max(self.start);
        self.drain_to(keep_from);
        out
    }

    fn drain_to(&mut self, keep_from: i64) {
        let drop = (keep_from - self.start) as usize;
        if drop > 0 {
            self.buf.drain(..drop);
            self.start = keep_from;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn stream_matches_whole_signal() {
        let x: Vec<f32> = (0..48000).map(|i| ((i as f32) * 0.037).sin() * 0.5 + ((i as f32) * 0.0011).cos() * 0.3).collect();
        let whole = super::to_16k(&x, 48000);
        let mut st = super::Stream16k::new(48000);
        let mut got = Vec::new();
        let mut i = 0;
        for n in [441usize, 480, 1024, 7, 960, 333].iter().cycle() {
            if i >= x.len() { break; }
            let j = (i + n).min(x.len());
            got.extend(st.push(&x[i..j]));
            i = j;
        }
        let n = got.len().min(whole.len() - 200);
        assert!(n > 15000, "{n}");
        let err = got[..n].iter().zip(&whole[..n]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err < 1e-5, "max err {err}");
    }

    #[test]
    fn tabulated_kernel_matches_the_direct_one() {
        for from in [8000u32, 16000, 22050, 24000, 44100, 48000] {
            let x: Vec<f32> = (0..from as usize).map(|i| ((i as f32) * 0.0731).sin() * 0.4 + ((i * 7 % 13) as f32 - 6.0) * 0.01).collect();
            let fast = super::to_16k(&x, from);
            let slow = super::resample_direct(&x, from, 16000, Some(super::BAND_LIMIT_HZ));
            assert_eq!(fast.len(), slow.len(), "{from}");
            let err = fast.iter().zip(&slow).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(err < 2e-5, "{from}: max err {err}");
        }
    }

    #[test]
    fn keeps_frequency_and_length() {
        let sr = 22050.0;
        let x: Vec<f32> = (0..22050).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr).sin()).collect();
        let y = super::resample(&x, 22050, 16000);
        let lp = super::to_16k(&x, 22050);
        let rms_lp = (lp[1000..15000].iter().map(|v| v * v).sum::<f32>() / 14000.0).sqrt();
        assert!((rms_lp - 0.707).abs() < 0.03, "1 kHz must pass the band limit: {rms_lp}");
        let hi: Vec<f32> = (0..22050).map(|i| (2.0 * std::f32::consts::PI * 7000.0 * i as f32 / 22050.0).sin()).collect();
        let hi_lp = super::to_16k(&hi, 22050);
        let rms_hi = (hi_lp[1000..15000].iter().map(|v| v * v).sum::<f32>() / 14000.0).sqrt();
        assert!(rms_hi < 0.02, "7 kHz must be removed: {rms_hi}");
        assert!((y.len() as i64 - 16000).abs() <= 1, "len {}", y.len());
        let crossings = y.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        assert!((crossings as i64 - 1000).abs() <= 2, "crossings {crossings}");
        let rms = (y[1000..15000].iter().map(|v| v * v).sum::<f32>() / 14000.0).sqrt();
        assert!((rms - 0.707).abs() < 0.03, "rms {rms}");
    }
}
