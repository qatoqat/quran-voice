use rustfft::{FftPlanner, num_complex::Complex32};

pub const N_MELS: usize = 80;
const WIN: usize = 400;
const HOP: usize = 160;
const NFFT: usize = 512;

/// Kaldi-style log-mel filterbank: 25 ms Povey window, 10 ms hop, 80 bins over 20 Hz–8 kHz.
pub struct Fbank {
    window: Vec<f32>,
    mel: Vec<(usize, Vec<f32>)>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

fn hz_to_mel(f: f32) -> f32 {
    1127.0 * (1.0 + f / 700.0).ln()
}

impl Default for Fbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Fbank {
    pub fn new() -> Self {
        let window = (0..WIN)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (WIN - 1) as f32).cos()).powf(0.85))
            .collect();
        let (lo, hi) = (hz_to_mel(20.0), hz_to_mel(8000.0));
        let step = (hi - lo) / (N_MELS + 1) as f32;
        let bin_hz = 16000.0 / NFFT as f32;
        let mel = (0..N_MELS)
            .map(|m| {
                let (l, c, r) = (lo + m as f32 * step, lo + (m + 1) as f32 * step, lo + (m + 2) as f32 * step);
                let mut first = usize::MAX;
                let mut w = Vec::new();
                for k in 0..NFFT / 2 + 1 {
                    let mk = hz_to_mel(k as f32 * bin_hz);
                    let v = if mk > l && mk < c { (mk - l) / (c - l) } else if mk >= c && mk < r { (r - mk) / (r - c) } else { 0.0 };
                    if v > 0.0 {
                        if first == usize::MAX {
                            first = k;
                        }
                        w.push(v);
                    } else if first != usize::MAX {
                        break;
                    }
                }
                (first, w)
            })
            .collect();
        Self { window, mel, fft: FftPlanner::new().plan_fft_forward(NFFT) }
    }

    pub fn num_frames(n_samples: usize) -> usize {
        if n_samples < WIN { 0 } else { 1 + (n_samples - WIN) / HOP }
    }

    /// Returns frames × 80 log-mel energies, row-major.
    pub fn compute(&self, x: &[f32]) -> Vec<f32> {
        let n = Self::num_frames(x.len());
        let mut out = vec![0.0f32; n * N_MELS];
        let mut buf = vec![Complex32::new(0.0, 0.0); NFFT];
        let mut frame = [0.0f32; WIN];
        let mut power = vec![0.0f32; NFFT / 2 + 1];
        for f in 0..n {
            frame.copy_from_slice(&x[f * HOP..f * HOP + WIN]);
            let mean = frame.iter().sum::<f32>() / WIN as f32;
            frame.iter_mut().for_each(|v| *v -= mean);
            for i in (1..WIN).rev() {
                frame[i] -= 0.97 * frame[i - 1];
            }
            frame[0] -= 0.97 * frame[0];
            for (i, b) in buf.iter_mut().enumerate() {
                *b = Complex32::new(if i < WIN { frame[i] * self.window[i] } else { 0.0 }, 0.0);
            }
            self.fft.process(&mut buf);
            for (p, b) in power.iter_mut().zip(&buf) {
                *p = b.norm_sqr();
            }
            for (m, (first, w)) in self.mel.iter().enumerate() {
                let e: f32 = w.iter().enumerate().map(|(i, wi)| wi * power[first + i]).sum();
                out[f * N_MELS + m] = e.max(f32::EPSILON).ln();
            }
        }
        out
    }
}
