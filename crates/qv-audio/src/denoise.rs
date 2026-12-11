//! Noise reduction ahead of the front end, on trial for a quiet or far microphone (`QV_X_DENOISE`, decoded audio):
//! RNNoise (nnnoiseless) or WebRTC's noise suppressor and high-pass filter (sonora), on 10 ms frames at 48 kHz. The
//! denoiser's own delay is taken out, so its output lines up with the input (live it would add that delay), and
//! RNNoise's output is mixed with the input by a wet share.

use nnnoiseless::DenoiseState;
use sonora::config::{HighPassFilter, NoiseSuppression, NoiseSuppressionLevel};
use sonora::{AudioProcessing, Config, StreamConfig};

use crate::resample;

const RATE: u32 = 48_000;
const FRAME: usize = 480;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Method {
    /// RNNoise, its output making `wet` (0..=1) of the mix.
    Rnn { wet: f32 },
    /// WebRTC's noise suppressor at a level (none: off), and its high-pass filter.
    WebRtc { level: Option<NoiseSuppressionLevel>, high_pass: bool },
}

impl Method {
    /// Samples (at 48 kHz) its output lags its input by.
    pub fn delay(self) -> usize {
        match self {
            Method::Rnn { .. } => RNN_DELAY,
            Method::WebRtc { .. } => WEBRTC_DELAY,
        }
    }
}

/// Measured by `delays_line_up` below.
const RNN_DELAY: usize = 480;
const WEBRTC_DELAY: usize = 558;

/// `QV_X_DENOISE`: `rnn` or `rnn:<wet>`; `ns:<low|moderate|high|veryhigh>`, `+hp` for the high-pass filter too; `hp`.
pub fn from_env() -> Option<Method> {
    std::env::var("QV_X_DENOISE").ok().and_then(|v| parse(&v))
}

pub fn parse(v: &str) -> Option<Method> {
    let (name, arg) = v.split_once(':').unwrap_or((v, ""));
    match name {
        "rnn" => Some(Method::Rnn { wet: if arg.is_empty() { 1.0 } else { arg.parse().ok()? } }),
        "hp" => Some(Method::WebRtc { level: None, high_pass: true }),
        "ns" => {
            let (level, high_pass) = arg.strip_suffix("+hp").map_or((arg, false), |l| (l, true));
            let level = match level {
                "low" => NoiseSuppressionLevel::Low,
                "moderate" => NoiseSuppressionLevel::Moderate,
                "high" => NoiseSuppressionLevel::High,
                "veryhigh" => NoiseSuppressionLevel::VeryHigh,
                _ => return None,
            };
            Some(Method::WebRtc { level: Some(level), high_pass })
        }
        _ => None,
    }
}

/// `x` (mono at `rate`) through `method` at 48 kHz, back at `rate`, lined up with `x`.
pub fn apply(x: &[f32], rate: u32, method: Method) -> Vec<f32> {
    let at48 = if rate == RATE { x.to_vec() } else { resample::resample(x, rate, RATE) };
    let raw = match method {
        Method::Rnn { .. } => rnn(&at48),
        Method::WebRtc { level, high_pass } => webrtc(&at48, level, high_pass),
    };
    let mut y: Vec<f32> = raw.into_iter().skip(method.delay()).chain(std::iter::repeat(0.0)).take(at48.len()).collect();
    if let Method::Rnn { wet } = method {
        for (y, x) in y.iter_mut().zip(&at48) {
            *y = wet * *y + (1.0 - wet) * x;
        }
    }
    let mut y = if rate == RATE { y } else { resample::resample(&y, RATE, rate) };
    y.resize(x.len(), 0.0);
    y
}

/// RNNoise over `x` in 10 ms frames, one more to bring out what its delay holds back.
fn rnn(x: &[f32]) -> Vec<f32> {
    let mut state = DenoiseState::new();
    let (mut input, mut output) = ([0.0f32; FRAME], [0.0f32; FRAME]);
    let mut out = Vec::with_capacity(x.len() + FRAME);
    for chunk in x.chunks(FRAME).chain(std::iter::once(&[0.0; FRAME][..])) {
        input.fill(0.0);
        // It works in 16-bit sample units.
        input.iter_mut().zip(chunk).for_each(|(i, s)| *i = s * 32768.0);
        state.process_frame(&mut output, &input);
        out.extend(output.iter().map(|v| v / 32768.0));
    }
    out
}

/// WebRTC's capture processing over `x`, with only its noise suppressor and high-pass filter on.
fn webrtc(x: &[f32], level: Option<NoiseSuppressionLevel>, high_pass: bool) -> Vec<f32> {
    let config = Config {
        noise_suppression: level.map(|level| NoiseSuppression { level, ..Default::default() }),
        high_pass_filter: high_pass.then(HighPassFilter::default),
        ..Default::default()
    };
    let mut apm = AudioProcessing::builder().config(config).capture_config(StreamConfig::new(RATE, 1)).build();
    let (mut src, mut dest) = (vec![0.0f32; FRAME], vec![0.0f32; FRAME]);
    let mut out = Vec::with_capacity(x.len() + FRAME);
    for chunk in x.chunks(FRAME).chain(std::iter::once(&[0.0; FRAME][..])) {
        src.fill(0.0);
        src[..chunk.len()].copy_from_slice(chunk);
        if apm.process_capture_f32(&[&src], &mut [&mut dest]).is_err() {
            dest.copy_from_slice(&src);
        }
        out.extend_from_slice(&dest);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A voiced sound: a pitch gliding about 140 Hz (so no lag but the true one lines it up), its loudness rising and
    /// falling every half second (a speaker's syllables).
    fn voice(secs: f32) -> Vec<f32> {
        let mut phase = 0.0f64;
        (0..(secs * RATE as f32) as usize)
            .map(|n| {
                let t = n as f64 / f64::from(RATE);
                phase += std::f64::consts::TAU * (140.0 + 50.0 * (std::f64::consts::TAU * 0.7 * t).sin()) / f64::from(RATE);
                let env = 0.5 - 0.5 * (std::f64::consts::TAU * 2.0 * t).cos();
                let pulses: f64 = (1..30).map(|k| (phase * f64::from(k)).sin() / f64::from(k)).sum();
                (0.05 * env * pulses) as f32
            })
            .collect()
    }

    /// The lag (samples) at which `y` best matches `x`, within `max`.
    fn lag(x: &[f32], y: &[f32], max: usize) -> usize {
        let score = |d: usize| x.iter().zip(&y[d..]).map(|(a, b)| a * b).sum::<f32>();
        (0..max).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap()
    }

    #[test]
    fn delays_line_up() {
        let x = voice(3.0);
        let (rnn, ns) = (rnn(&x), webrtc(&x, Some(NoiseSuppressionLevel::Moderate), true));
        let second = &x[RATE as usize..2 * RATE as usize];
        let lags = (lag(second, &rnn[RATE as usize..], 1200), lag(second, &ns[RATE as usize..], 1200));
        assert!(lags.0.abs_diff(RNN_DELAY) <= 2 && lags.1.abs_diff(WEBRTC_DELAY) <= 2, "{lags:?}");
    }

    #[test]
    fn methods_parse() {
        assert_eq!(parse("rnn:0.5"), Some(Method::Rnn { wet: 0.5 }));
        assert_eq!(parse("ns:low+hp"), Some(Method::WebRtc { level: Some(NoiseSuppressionLevel::Low), high_pass: true }));
        assert_eq!(parse("hp"), Some(Method::WebRtc { level: None, high_pass: true }));
        assert_eq!(parse("dfn"), None);
    }
}
