//! The input of `qv listen`: the microphone (with small buffers, and the delay the device adds) or a
//! file played in real time; and what the pages hear of it besides the pointer: the device, its level
//! about 15 times a second, and trouble (no samples, or a capture error) until the next level.

use anyhow::Result;
use serde::Serialize;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

/// A raw sample this near full scale, on any channel, is clipping.
const CLIP: f32 = 0.999;
/// Levels a second: one each time this fraction of a second of frames has come.
const LEVELS: u64 = 15;
/// Longer than this without samples is a stall.
const STALL: Duration = Duration::from_secs(1);
/// How often the capture latency goes to the log.
const REPORT: Duration = Duration::from_secs(10);
/// A played file's step, as a device's buffer.
const STEP: Duration = Duration::from_millis(10);
/// A played file's pieces at 16 kHz: `STEP`'s worth.
pub const PIECE: usize = 160;
/// How soon the microphone is opened again after its stream ended or would not open.
#[cfg(feature = "mic")]
const RETRY: Duration = Duration::from_secs(2);

/// 16 kHz mono audio for the pointer, and how long (s) the device held it before our callback, when
/// the backend says.
pub struct Chunk {
    pub samples: Vec<f32>,
    pub lag: Option<f32>,
}

/// What happened at the input, for the pages.
pub enum News {
    /// The input, as soon as it is known (a device's stream can take long to start).
    Mic(Device),
    Level(Level),
    Stalled,
    /// cpal's error callback, or the microphone failing to open, with its text.
    #[cfg_attr(not(feature = "mic"), allow(dead_code))]
    Error(String),
}

/// The input as each page is told of it first: cpal's device name ("file: <name>" for a file), and
/// the stream's rate (Hz) and channels.
#[derive(Clone)]
pub struct Device {
    pub name: String,
    pub rate: u32,
    pub channels: u16,
}

/// `{"mic":{..}}` and `{"level":{..}}`, fields in this order.
#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum Msg<'a> {
    Mic { name: &'a str, rate: u32, channels: u16 },
    Level { rms: f64, peak: f64, clip: bool },
}

/// `{"audio":"stalled"}` and `{"audio":"error","detail":".."}`.
#[derive(Serialize)]
struct Audio<'a> {
    audio: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<&'a str>,
}

fn json(msg: &impl Serialize) -> String {
    serde_json::to_string(msg).expect("plain fields serialize")
}

impl Device {
    pub fn json(&self) -> String {
        json(&Msg::Mic { name: &self.name, rate: self.rate, channels: self.channels })
    }
}

/// The raw input since the last level: RMS and peak of its mono mix in dBFS, and whether any sample
/// of any channel reached full scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub rms: f64,
    pub peak: f64,
    pub clip: bool,
}

impl Level {
    pub fn json(&self) -> String {
        json(&Msg::Level { rms: self.rms, peak: self.peak, clip: self.clip })
    }
}

/// dBFS of an amplitude to a tenth (no "-0.0"), floored at -120 for silence and held within ±120
/// so that it is never NaN or infinite, which JSON cannot carry.
fn db(amplitude: f64) -> f64 {
    let d = 20.0 * amplitude.log10();
    let d = if d.is_nan() { -120.0 } else { d.clamp(-120.0, 120.0) };
    (d * 10.0).round() / 10.0 + 0.0
}

/// Levels of the raw input (before resampling and level matching), one each time `rate / 15` frames
/// have come, over every frame since the last.
pub struct Meter {
    every: u64,
    frames: u64,
    squares: f64,
    peak: f32,
    clip: bool,
}

impl Meter {
    pub fn new(rate: u32) -> Self {
        Meter { every: u64::from(rate).div_ceil(LEVELS).max(1), frames: 0, squares: 0.0, peak: 0.0, clip: false }
    }

    /// Takes interleaved frames of `channels` samples; returns a level when one is due.
    pub fn push(&mut self, data: &[f32], channels: usize) -> Option<Level> {
        for frame in data.chunks_exact(channels) {
            self.clip |= frame.iter().any(|x| x.abs() >= CLIP);
            let m = frame.iter().sum::<f32>() / channels as f32;
            self.squares += f64::from(m) * f64::from(m);
            self.peak = self.peak.max(m.abs());
            self.frames += 1;
        }
        if self.frames < self.every {
            return None;
        }
        let level = Level { rms: db((self.squares / self.frames as f64).sqrt()), peak: db(f64::from(self.peak)), clip: self.clip };
        (self.frames, self.squares, self.peak, self.clip) = (0, 0.0, 0.0, false);
        Some(level)
    }
}

/// Trouble the pages were told of; it stands until the next level.
enum Trouble {
    Stalled,
    Error(String),
}

impl Trouble {
    fn json(&self) -> String {
        match self {
            Trouble::Stalled => json(&Audio { audio: "stalled", detail: None }),
            Trouble::Error(e) => json(&Audio { audio: "error", detail: Some(e) }),
        }
    }
}

/// What the pages are told of the input: the device once known (again only if it changes), every
/// level, and each trouble once until the next level, a stall never over an error.
#[derive(Default)]
pub struct Status {
    mic: Option<String>,
    trouble: Option<Trouble>,
}

impl Status {
    /// The message `news` makes for every page, if any.
    pub fn tell(&mut self, news: News) -> Option<String> {
        let trouble = match news {
            News::Mic(device) => {
                let m = device.json();
                return (self.mic.as_ref() != Some(&m)).then(|| self.mic.insert(m).clone());
            }
            News::Level(level) => {
                self.trouble = None;
                return Some(level.json());
            }
            News::Stalled if self.trouble.is_some() => return None,
            News::Error(_) if matches!(self.trouble, Some(Trouble::Error(_))) => return None,
            News::Stalled => Trouble::Stalled,
            News::Error(e) => Trouble::Error(e),
        };
        let msg = trouble.json();
        self.trouble = Some(trouble);
        Some(msg)
    }

    /// What a page that connects is told first: the device once known, then the trouble that stands.
    pub fn greeting(&self) -> impl Iterator<Item = String> {
        self.mic.clone().into_iter().chain(self.trouble.as_ref().map(Trouble::json))
    }
}

/// Notices the samples stopping: more than a second without any, told once until they come again.
pub struct Stall {
    last: Instant,
    told: bool,
}

impl Stall {
    pub fn new(now: Instant) -> Self {
        Stall { last: now, told: false }
    }

    pub fn heard(&mut self, now: Instant) {
        *self = Stall::new(now);
    }

    /// Whether the samples have stalled, the first time it is so.
    pub fn check(&mut self, now: Instant) -> bool {
        let stalled = !self.told && now.duration_since(self.last) > STALL;
        self.told |= stalled;
        stalled
    }
}

/// Running estimate of the capture latency (s): how long the device holds audio before our callback,
/// from cpal's timestamps.
pub struct Lag {
    secs: Option<f32>,
    report: Instant,
    said_none: bool,
}

impl Lag {
    pub fn new(now: Instant) -> Self {
        Lag { secs: None, report: now + REPORT, said_none: false }
    }

    pub fn note(&mut self, lag: Option<f32>) {
        if let Some(l) = lag {
            self.secs = Some(self.secs.map_or(l, |s| s + (l - s) * 0.05));
        }
    }

    /// The estimate; 0 while the backend has given no usable timestamp.
    pub fn secs(&self) -> f32 {
        self.secs.unwrap_or(0.0)
    }

    /// A line for the log every ~10 s; without usable timestamps, one saying so, once.
    pub fn report(&mut self, now: Instant) -> Option<String> {
        if now < self.report {
            return None;
        }
        self.report = now + REPORT;
        match self.secs {
            Some(s) => Some(format!("capture latency {:.1} ms", s * 1000.0)),
            None if !self.said_none => {
                self.said_none = true;
                Some("capture latency: the audio backend gives no usable timestamps; counting 0".into())
            }
            None => None,
        }
    }
}

/// Captures from the default input on a thread of its own for as long as the listener runs, so that
/// neither the pages nor the stall timer wait on the device (PipeWire's blocks until a source is
/// linked to it). A stream that is over (its device gone) or will not open is tried again 2 s later;
/// the pages hear of the failure as an error, which stands until the next level.
#[cfg(feature = "mic")]
pub fn keep(tx: Sender<Chunk>, news: Sender<News>) -> Result<()> {
    std::thread::spawn(move || {
        // The last failure, said once in the log.
        let mut said = String::new();
        loop {
            let (over, ended) = std::sync::mpsc::channel();
            match open(&tx, &news, over) {
                // Until cpal says it is over, or its worker stops and drops the callbacks.
                Ok(_stream) => {
                    said.clear();
                    let _ = ended.recv();
                }
                Err(e) => {
                    let e = format!("{e:#}");
                    if e != said {
                        eprintln!("mic error, trying again every {} s: {e}", RETRY.as_secs());
                    }
                    let _ = news.send(News::Error(e.clone()));
                    said = e;
                }
            }
            std::thread::sleep(RETRY);
        }
    });
    Ok(())
}

#[cfg(not(feature = "mic"))]
pub fn keep(_tx: Sender<Chunk>, _news: Sender<News>) -> Result<()> {
    anyhow::bail!("built without the `mic` feature; use --file")
}

/// Opens the default input device with ~10 ms buffers when its range allows them (its default
/// otherwise, or if those fail to start), telling the pages the device before its stream starts. Each
/// callback meters the raw input for the pages and sends its 16 kHz mono mix, with how long the device
/// held it, to the pointer; errors go to the pages, and to `over` when the stream is over.
#[cfg(feature = "mic")]
fn open(tx: &Sender<Chunk>, news: &Sender<News>, over: Sender<()>) -> Result<cpal::Stream> {
    use anyhow::Context;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    let dev = cpal::default_host().default_input_device().context("no input device")?;
    let cfg = dev.default_input_config()?;
    let input = Device { name: dev.description().map(|d| d.name().to_string()).unwrap_or_default(), rate: cfg.sample_rate(), channels: cfg.channels() };
    let _ = news.send(News::Mic(input.clone()));
    let start = |buffer_size| -> Result<cpal::Stream> {
        let (to_pages, over) = (news.clone(), over.clone());
        let errors = move |e: cpal::Error| {
            eprintln!("mic error: {e}");
            let _ = to_pages.send(News::Error(e.to_string()));
            // The device gone (ALSA's worker stops there), or a stream to be built anew.
            if matches!(e.kind(), cpal::ErrorKind::DeviceNotAvailable | cpal::ErrorKind::StreamInvalidated) {
                let _ = over.send(());
            }
        };
        let stream = dev.build_input_stream(cpal::StreamConfig { buffer_size, ..cfg.config() }, capture(&input, tx.clone(), news.clone()), errors, None)?;
        stream.play()?;
        Ok(stream)
    };
    // QV_MIC_FRAMES overrides the ~10 ms buffer (latency experiments; PIPEWIRE_LATENCY sets the graph's quantum).
    let small = std::env::var("QV_MIC_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| small_buffer(input.rate));
    let (stream, why) = match *cfg.buffer_size() {
        cpal::SupportedBufferSize::Range { min, max } if (min..=max).contains(&small) => match start(cpal::BufferSize::Fixed(small)) {
            Ok(s) => (s, String::new()),
            Err(e) => (start(cpal::BufferSize::Default)?, format!(", the device's default ({small} frames failed: {e})")),
        },
        cpal::SupportedBufferSize::Range { min, max } => (start(cpal::BufferSize::Default)?, format!(", the device's default ({small} frames is outside {min}..={max})")),
        cpal::SupportedBufferSize::Unknown => (start(cpal::BufferSize::Default)?, ", the device's default (it gives no range)".into()),
    };
    let buffer = stream.buffer_size().map_or_else(|_| "unknown".into(), |n| format!("{n} frames ({:.1} ms)", n as f32 * 1000.0 / input.rate as f32));
    println!("mic: {}, {} Hz, {} ch, buffer {buffer}{why}", input.name, input.rate, input.channels);
    Ok(stream)
}

/// About 2.5 ms of frames, as the nearest power of two (128 at 48 kHz): ALSA's default device here
/// is PipeWire, which takes the period as the latency to run its whole graph at, in power-of-two
/// quanta by default. Measured on a USB mic (27 Nov 2026): 512 frames and the default quantum gave
/// 26.7 ms of capture latency, 128 frames with PIPEWIRE_LATENCY=128/48000 6.7 ms, no xruns under load.
#[cfg_attr(not(feature = "mic"), allow(dead_code))]
fn small_buffer(rate: u32) -> u32 {
    let n = u64::from(rate / 400);
    let p = n.next_power_of_two();
    (if p * p <= 2 * n * n { p } else { p / 2 }) as u32
}

/// The data callback: levels of the raw input to the pages, its 16 kHz mono mix to the pointer.
#[cfg(feature = "mic")]
fn capture(input: &Device, tx: Sender<Chunk>, news: Sender<News>) -> impl FnMut(&[f32], &cpal::InputCallbackInfo) + Send + 'static {
    let ch = usize::from(input.channels);
    let mut meter = Meter::new(input.rate);
    let mut rs = qv_audio::resample::Stream16k::new(input.rate);
    move |data: &[f32], info: &cpal::InputCallbackInfo| {
        if let Some(level) = meter.push(data, ch) {
            let _ = news.send(News::Level(level));
        }
        let mono: Vec<f32> = data.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
        let samples = rs.push(&mono);
        if !samples.is_empty() {
            // A capture instant of zero is the backend not knowing (its delay reaches back before the stream).
            let t = info.timestamp();
            let lag = t.callback.checked_duration_since(t.capture).filter(|_| t.capture != cpal::StreamInstant::ZERO).map(|d| d.as_secs_f32());
            let _ = tx.send(Chunk { samples, lag });
        }
    }
}

/// Plays a decoded file (`x`, mono at `rate`; `y`, it at 16 kHz) as a device would, 10 ms at a time from now (all at
/// once with `fast`): the pages get levels of `x`, the pointer each 10 ms of `y` once it has been played. (Until 26 Nov
/// the pointer got 100 ms pieces, which held a step up to 90 ms past its last sample.)
pub fn play(x: &[f32], rate: u32, y: &[f32], fast: bool, tx: &Sender<Chunk>, news: &Sender<News>) {
    let mut meter = Meter::new(rate);
    // Where the file is after `n` steps.
    let at = |n: usize| ((n as u64 * u64::from(rate) / 100) as usize).min(x.len());
    let start = Instant::now();
    for (n, piece) in y.chunks(PIECE).enumerate() {
        if !fast {
            std::thread::sleep((start + STEP * (n as u32 + 1)).saturating_duration_since(Instant::now()));
        }
        if let Some(level) = meter.push(&x[at(n)..at(n + 1)], 1) {
            let _ = news.send(News::Level(level));
        }
        if tx.send(Chunk { samples: piece.to_vec(), lag: None }).is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn sine(amplitude: f64, rate: u32, frames: usize) -> Vec<f32> {
        (0..frames).map(|n| (amplitude * (2.0 * PI * 1000.0 * n as f64 / f64::from(rate)).sin()) as f32).collect()
    }

    #[test]
    fn silence_is_the_floor() {
        let level = Meter::new(48000).push(&[0.0; 2 * 3200], 2).unwrap();
        assert_eq!(level, Level { rms: -120.0, peak: -120.0, clip: false });
        assert_eq!(level.json(), r#"{"level":{"rms":-120.0,"peak":-120.0,"clip":false}}"#);
    }

    #[test]
    fn a_sine_is_3_db_under_its_peak() {
        let full = Meter::new(48000).push(&sine(1.0, 48000, 4800), 1).unwrap();
        assert_eq!(full, Level { rms: -3.0, peak: 0.0, clip: true });
        let half = Meter::new(48000).push(&sine(0.5, 48000, 4800), 1).unwrap();
        assert_eq!(half, Level { rms: -9.0, peak: -6.0, clip: false });
    }

    #[test]
    fn any_raw_sample_near_full_scale_clips_before_the_mono_mix() {
        let mut meter = Meter::new(16000);
        let opposite = meter.push(&[0.999, -0.999].repeat(1067), 2).unwrap();
        assert_eq!(opposite, Level { rms: -120.0, peak: -120.0, clip: true }, "the channels cancel in the mix");
        assert!(!meter.push(&[0.998, -0.998].repeat(1067), 2).unwrap().clip);
        let mut quiet = vec![0.01; 2 * 1067];
        quiet[1001] = -0.9995;
        assert!(meter.push(&quiet, 2).unwrap().clip, "one sample of one channel");
        assert!(!meter.push(&vec![0.01; 2 * 1067], 2).unwrap().clip, "counted afresh");
    }

    #[test]
    fn levels_are_written_to_a_tenth() {
        // 20·log10(0.0425) = -27.43
        let level = Meter::new(16000).push(&[0.0425; 1067], 1).unwrap();
        assert_eq!(level.json(), r#"{"level":{"rms":-27.4,"peak":-27.4,"clip":false}}"#);
        assert_eq!([0.0, 1.0, 0.5, f64::NAN, f64::INFINITY].map(db), [-120.0, 0.0, -6.0, -120.0, 120.0]);
        let near_full = Level { rms: db(0.99999), peak: db(0.99999), clip: true };
        assert_eq!(near_full.json(), r#"{"level":{"rms":0.0,"peak":0.0,"clip":true}}"#);
    }

    #[test]
    fn a_level_each_time_a_fifteenth_of_a_second_of_frames_has_come() {
        for (rate, every) in [(48000, 3200), (44100, 2940)] {
            let mut meter = Meter::new(rate);
            assert!(meter.push(&vec![0.1; every - 1], 1).is_none());
            assert!(meter.push(&[0.1], 1).is_some());
            assert!(meter.push(&vec![0.1; 2 * (every - 1)], 2).is_none(), "{rate}: counted afresh, in frames");
            // A second of 10 ms stereo buffers: a level every 7.
            let mut meter = Meter::new(rate);
            let buffer = vec![0.1; 2 * rate as usize / 100];
            assert_eq!((0..100).filter(|_| meter.push(&buffer, 2).is_some()).count(), 14, "{rate}");
        }
    }

    #[test]
    fn the_small_buffer_is_a_power_of_two_near_2_5_ms() {
        assert_eq!([48000, 44100, 96000, 16000, 8000].map(small_buffer), [128, 128, 256, 32, 16]);
    }

    #[test]
    fn device_names_are_escaped() {
        let device = Device { name: r#"USB "Mic" \ 2"#.into(), rate: 44100, channels: 1 };
        assert_eq!(device.json(), r#"{"mic":{"name":"USB \"Mic\" \\ 2","rate":44100,"channels":1}}"#);
        let back: serde_json::Value = serde_json::from_str(&device.json()).unwrap();
        assert_eq!(back["mic"]["name"], r#"USB "Mic" \ 2"#);
    }

    #[test]
    fn a_stall_is_told_once_until_samples_come() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let mut stall = Stall::new(t0);
        assert!(!stall.check(at(1000)), "a second is not yet a stall");
        assert!(stall.check(at(1001)));
        assert!(!stall.check(at(5000)), "once");
        stall.heard(at(5100));
        assert!(!stall.check(at(6100)));
        assert!(stall.check(at(6200)), "again after samples came");
    }

    #[test]
    fn trouble_is_told_once_until_a_level_and_a_stall_never_over_an_error() {
        let mut status = Status::default();
        let level = || News::Level(Level { rms: -30.0, peak: -20.0, clip: false });
        assert_eq!(status.tell(News::Stalled).as_deref(), Some(r#"{"audio":"stalled"}"#));
        assert_eq!(status.tell(News::Stalled), None);
        assert_eq!(status.greeting().collect::<Vec<_>>(), [r#"{"audio":"stalled"}"#]);
        let error = status.tell(News::Error(r#"device "hw:1" gone \"#.into())).unwrap();
        assert_eq!(error, r#"{"audio":"error","detail":"device \"hw:1\" gone \\"}"#);
        assert_eq!(status.tell(News::Error("again".into())), None, "once per episode");
        assert_eq!(status.tell(News::Stalled), None, "never over an error");
        assert_eq!(status.greeting().collect::<Vec<_>>(), [error]);
        assert_eq!(status.tell(level()).as_deref(), Some(r#"{"level":{"rms":-30.0,"peak":-20.0,"clip":false}}"#));
        assert_eq!(status.greeting().count(), 0, "a level ends it");
        assert!(status.tell(News::Stalled).is_some(), "the next episode");
    }

    #[test]
    fn the_device_is_told_once_known_and_again_only_if_it_changes() {
        let mut status = Status::default();
        let usb = || News::Mic(Device { name: "USB".into(), rate: 48000, channels: 1 });
        let stalled = status.tell(News::Stalled).unwrap();
        let mic = status.tell(usb()).unwrap();
        assert_eq!(mic, r#"{"mic":{"name":"USB","rate":48000,"channels":1}}"#);
        assert_eq!(status.tell(usb()), None, "the same device, opened again");
        assert_eq!(status.greeting().collect::<Vec<_>>(), [mic, stalled], "the device first");
        let other = News::Mic(Device { name: "USB".into(), rate: 44100, channels: 1 });
        assert_eq!(status.tell(other).as_deref(), Some(r#"{"mic":{"name":"USB","rate":44100,"channels":1}}"#));
    }

    #[test]
    fn the_capture_latency_follows_usable_timestamps() {
        let t0 = Instant::now();
        let mut lag = Lag::new(t0);
        lag.note(None);
        assert_eq!((lag.secs(), lag.report(t0 + REPORT / 2)), (0.0, None));
        assert!(lag.report(t0 + REPORT).unwrap().contains("no usable timestamps"));
        assert_eq!(lag.report(t0 + 2 * REPORT), None, "said once");
        lag.note(Some(0.02));
        lag.note(Some(0.04));
        assert!((lag.secs() - 0.021).abs() < 1e-6);
        assert_eq!(lag.report(t0 + 3 * REPORT).as_deref(), Some("capture latency 21.0 ms"));
    }
}
