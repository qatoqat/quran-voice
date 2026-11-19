use std::f64::consts::PI;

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
    let ratio = to as f64 / from as f64;
    let mut cutoff = ratio.min(1.0) * 0.95;
    if let Some(hz) = cutoff_hz {
        cutoff = cutoff.min(hz / (from as f64 / 2.0));
    }
    let zc = 24.0;
    let half = (zc / cutoff).ceil() as i64;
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
            let d = (t - k as f64) * cutoff;
            let s = if d.abs() < 1e-9 { 1.0 } else { (PI * d).sin() / (PI * d) };
            let w = 0.5 + 0.5 * (PI * d / zc).cos();
            if d.abs() <= zc {
                acc += x[k as usize] as f64 * s * w * cutoff;
            }
        }
        out.push(acc as f32);
    }
    out
}

/// Streaming form of [`to_16k`] for live input: callers push chunks of any size and get the same
/// samples a whole-signal resample would give. Resampling each chunk on its own instead clicks at
/// every boundary and drops fractional samples, which garbles microphone input.
pub struct Stream16k {
    ratio: f64,
    cutoff: f64,
    half: i64,
    buf: Vec<f32>,
    /// Absolute input index of `buf[0]`.
    start: i64,
    /// Next output sample to produce.
    next: u64,
}

impl Stream16k {
    pub fn new(from: u32) -> Self {
        let ratio = crate::SAMPLE_RATE as f64 / from as f64;
        let cutoff = (ratio.min(1.0) * 0.95).min(BAND_LIMIT_HZ / (from as f64 / 2.0));
        let half = (24.0 / cutoff).ceil() as i64;
        Self { ratio, cutoff, half, buf: Vec::new(), start: 0, next: 0 }
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        self.buf.extend_from_slice(x);
        let end = self.start + self.buf.len() as i64;
        let zc = 24.0;
        let mut out = Vec::new();
        loop {
            let t = self.next as f64 / self.ratio;
            let c = t.floor() as i64;
            if c + self.half >= end {
                break;
            }
            let mut acc = 0.0f64;
            for k in (c - self.half + 1)..=(c + self.half) {
                if k < self.start.max(0) {
                    continue;
                }
                let d = (t - k as f64) * self.cutoff;
                if d.abs() > zc {
                    continue;
                }
                let s = if d.abs() < 1e-9 { 1.0 } else { (PI * d).sin() / (PI * d) };
                let w = 0.5 + 0.5 * (PI * d / zc).cos();
                acc += self.buf[(k - self.start) as usize] as f64 * s * w * self.cutoff;
            }
            out.push(acc as f32);
            self.next += 1;
        }
        let keep_from = ((self.next as f64 / self.ratio).floor() as i64 - self.half).max(self.start);
        let drop = (keep_from - self.start) as usize;
        if drop > 0 {
            self.buf.drain(..drop);
            self.start = keep_from;
        }
        out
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
