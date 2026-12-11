//! The streaming listener: mono audio at any rate in, the reader's place out. Model, filterbank and
//! tracker are the ones `qv listen` uses. Input is band-limited and resampled to 16 kHz here, as every
//! training input was (`qv_audio::resample::to_16k`): the browser (qv-web) and quran-eg drive it.
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::DeviceType;
use qv_model::{FastModel, FastStream, ModelConfig};
use qv_track::plan::{Out, Sender};
use qv_track::{Options, Tracker};

pub use qv_track::{Chain, State};
pub use qv_track::plan::Plan;

#[path = "../../qv-audio/src/fbank.rs"]
mod fbank;
#[path = "../../qv-audio/src/level.rs"]
mod level;
#[allow(dead_code)]
#[path = "../../qv-audio/src/resample.rs"]
mod resample;
use fbank::{Fbank, N_MELS};
use level::Level;
use resample::Stream16k;

/// The model's sample rate (`resample.rs` resamples to it).
const SAMPLE_RATE: u32 = 16000;
const CLASSES: usize = qv_text::units::NUM_CLASSES;
const CHUNK: usize = 8;
const LEFT: usize = 8;
const SPEECH_LEVEL: f32 = -3.64;

/// A word: (surah, ayah, word); surah 0 is the isti'adha.
pub type Loc = (u16, u16, u16);

/// Where the reader is.
#[derive(Clone, Debug, PartialEq)]
pub struct Heard {
    /// Word index in the whole Quran (`Engine::loc` gives its location).
    pub word: u32,
    pub loc: Loc,
    /// Base letter being read, of `letters` in the word.
    pub letter: u16,
    pub letters: u16,
    pub state: State,
    pub conf: f32,
    /// Reading speed, units per second.
    pub speed: f32,
    /// Seconds of audio heard when this was decided.
    pub t: f32,
    /// Other places recited identically so far.
    pub alts: Vec<Loc>,
    /// Slid into a look-alike ayah: the last shared word and where the reader went.
    pub slid: Option<(Loc, Loc)>,
    /// Where the reader is and how the next half second goes (QV_X_PLAN, DESIGN §34), at the end of the audio heard. A
    /// newer plan while the place shown stays comes from `Engine::replan`.
    pub plan: Option<Plan>,
}

/// One 40 ms frame as a mistake checker reads it (`Engine::record`): what the model heard and where the filter was.
#[derive(Clone, Debug)]
pub struct Frame {
    pub logp: [f32; CLASSES],
    pub energy: f32,
    /// How well the tracker explains the audio (0..1), and how hard it is being pushed on.
    pub q: f32,
    pub push: f32,
    /// Spectral flatness (geometric over arithmetic mean of the mel energies): noise is flatter than speech.
    pub flatness: f32,
    pub state: State,
    /// The filter's best word, without the display's lead.
    pub word: u32,
}

/// Voice levels kept for `Engine::voice` at most (10 s): a host that never asks keeps no more.
const VOICE_KEEP: usize = 250;

pub struct Engine {
    model: FastModel,
    norm: (Vec<f32>, Vec<f32>),
    fbank: Fbank,
    tracker: Tracker,
    stream: FastStream,
    resampler: Option<(u32, Stream16k)>,
    /// 16 kHz samples from absolute index `sample_base` on.
    samples: Vec<f32>,
    sample_base: usize,
    /// Filterbank rows from absolute frame `feat_base` on, and each one's voice-band level before the level match.
    feats: Vec<f32>,
    voices: Vec<f32>,
    feat_base: usize,
    level: Level,
    band_limit: bool,
    heard: usize,
    /// Model output frames processed.
    done: usize,
    /// Each 40 ms frame's voice level (audio time at its end, dB) not yet taken (`voice`); frames sent; the plan's seq
    /// last returned, and a plan no `Heard` carried (`replan`).
    voice_out: std::collections::VecDeque<(f32, f32)>,
    voice_next: usize,
    sender: Sender,
    replan: Option<Plan>,
    /// Frames for a checker (`record`), not yet taken.
    record: bool,
    recorded: Vec<Frame>,
}

impl Engine {
    /// `model`: burnpack bytes; `config`, `norm`: the run's JSON files; `reference`: data/ref.json.
    pub fn new(model: Vec<u8>, config: &str, norm: &str, reference: &[u8]) -> Result<Engine, String> {
        let cfg: ModelConfig = serde_json::from_str(config).map_err(|e| format!("config: {e}"))?;
        let device = Device::enumerate(DeviceType::Flex)[0].clone();
        let record = burn::store::ModuleRecord::from_bytes(burn::tensor::Bytes::from_bytes_vec(model)).map_err(|e| format!("model: {e:?}"))?;
        // Burn only reads the weights: steps run on the packed copy, and the Burn model is dropped.
        let model = cfg.init(&device).try_load_record(record).map_err(|e| format!("model: {e:?}"))?.fast();
        let r: qv_text::reference::Reference = serde_json::from_slice(reference).map_err(|e| format!("reference: {e}"))?;
        let tracker = Tracker::new(Chain::new(&r), Options { lead_secs: 0.2, ..Options::default() });
        Ok(Engine {
            model,
            norm: serde_json::from_str(norm).map_err(|e| format!("norm: {e}"))?,
            fbank: Fbank::new(),
            tracker,
            stream: FastStream::new(LEFT),
            resampler: None,
            samples: Vec::new(),
            sample_base: 0,
            feats: Vec::new(),
            voices: Vec::new(),
            feat_base: 0,
            level: Level::new(),
            band_limit: true,
            heard: 0,
            done: 0,
            voice_out: std::collections::VecDeque::new(),
            voice_next: 0,
            sender: Sender::default(),
            replan: None,
            record: false,
            recorded: Vec::new(),
        })
    }

    /// Feeds mono audio at `rate` Hz; returns the newest place, if one is due (every 320 ms of audio).
    /// `latency`: seconds from this audio being captured to the place being shown.
    pub fn push(&mut self, pcm: &[f32], rate: u32, latency: f32) -> Option<Heard> {
        if self.resampler.as_ref().is_none_or(|(r, _)| *r != rate) {
            self.resampler = Some((rate, Stream16k::new(rate)));
        }
        let x = match self.resampler.as_mut() {
            Some((16000, _)) if !self.band_limit => pcm.to_vec(),
            Some((_, s)) => s.push(pcm),
            None => Vec::new(),
        };
        self.heard += x.len();
        self.samples.extend_from_slice(&x);
        let have = Fbank::num_frames(self.sample_base + self.samples.len());
        let computed = self.feat_base + self.feats.len() / N_MELS;
        if have > computed {
            let (from, to) = (computed * 160 - self.sample_base, (have - 1) * 160 + 400 - self.sample_base);
            let mut new = self.fbank.compute(&self.samples[from..to]);
            self.voices.extend(new.chunks(N_MELS).map(level::voice));
            while 4 * self.voice_next + 4 <= self.frames() {
                let db = self.frame_voice(self.voice_next) * 4.343;
                if self.voice_out.len() == VOICE_KEEP {
                    self.voice_out.pop_front();
                }
                self.voice_out.push_back(((self.voice_next + 1) as f32 * qv_track::FRAME_SECS, db));
                self.voice_next += 1;
            }
            // Running level match over the last 10 s, as in `qv listen`.
            let shift = self.level.shift(&new, SPEECH_LEVEL, self.tracker.hearing());
            new.iter_mut().for_each(|v| *v += shift);
            self.feats.extend(new);
            // The next filterbank frame starts at sample `have * 160`.
            let keep = have * 160 - self.sample_base;
            self.samples.drain(..keep.min(self.samples.len()));
            self.sample_base = have * 160;
        }
        self.tracker.set_lead(latency);
        let (mut last, mut stepped) = (None, false);
        // The step reads rows `4·done..4·(done + CHUNK) + 3`: it runs as soon as they exist (`qv listen`'s `step_ready`).
        while 4 * (self.done + CHUNK) + 3 <= self.frames() {
            stepped = true;
            for (k, row) in self.step().iter().enumerate() {
                let (e, v) = (self.frame_energy(self.done + k), self.frame_voice(self.done + k));
                if let Some(p) = self.tracker.push_frame(row, e, v) {
                    last = Some(p);
                }
                if self.record {
                    let (q, push) = self.tracker.quality();
                    let state = self.tracker.current().map_or(State::Searching, |p| p.state);
                    let (flatness, word) = (self.frame_flatness(self.done + k), self.tracker.best_word());
                    self.recorded.push(Frame { logp: *row, energy: e, q, push, flatness, state, word });
                }
            }
            self.done += CHUNK;
            // Earlier rows are in the model's streaming state now.
            let drop = (4 * self.done).saturating_sub(self.feat_base).min(self.feats.len() / N_MELS);
            self.feats.drain(..drop * N_MELS);
            self.voices.drain(..drop);
            self.feat_base += drop;
        }
        let t = self.done as f32 * qv_track::FRAME_SECS;
        // The plan at the last block's end; a new seq while the place shown stays waits for `replan`.
        let plan = if stepped { self.tracker.plan() } else { None };
        let (p, plan) = match self.sender.block(last, plan) {
            Some(Out::Pointer(p, plan)) => (p, plan),
            Some(Out::Replan(pl)) => {
                self.replan = Some(pl);
                return None;
            }
            None => return None,
        };
        self.replan = None;
        let chain = self.tracker.chain();
        Some(Heard {
            word: p.word,
            loc: p.loc,
            letter: p.letter,
            letters: chain.word_letters(p.word),
            state: p.state,
            conf: p.confidence,
            speed: p.speed,
            t,
            alts: p.alts[..p.n_alts as usize].iter().map(|&w| chain.loc[w as usize]).collect(),
            slid: p.slid.map(|(a, b)| (chain.loc[a as usize], chain.loc[b as usize])),
            plan,
        })
    }

    /// A new plan (QV_X_PLAN) the last `push` made while the place shown stayed, which no `Heard` carried: the top got
    /// further. Kept until taken or until a `Heard` comes, so a host that never asks sees `push` exactly as before plans.
    pub fn replan(&mut self) -> Option<Plan> {
        self.replan.take()
    }

    /// Whether the tracker makes plans (QV_X_PLAN): `push` then carries them, and a display follows them and `voice`.
    pub fn plans(&self) -> bool {
        self.tracker.plans()
    }

    /// The voice level of each 40 ms frame heard since the last call, as (audio time at its end, dB): the number the
    /// tracker reads, for a display that follows the voice between places (the last 10 s at most).
    pub fn voice(&mut self) -> Vec<(f32, f32)> {
        self.voice_out.drain(..).collect()
    }

    /// The words on screen, a relocation prior.
    pub fn set_visible(&mut self, first: Loc, last: Loc) {
        self.set_page(first, last, false);
    }

    /// The words on screen; `by_reader`: the reader opened them (not the pointer's own navigation), so a
    /// search starts there (`Tracker::set_page`).
    pub fn set_page(&mut self, first: Loc, last: Loc, by_reader: bool) {
        let find = |l: Loc| self.tracker.chain().loc.iter().position(|&x| x == l).map(|i| i as u32);
        if let (Some(a), Some(b)) = (find(first), find(last)) {
            self.tracker.set_page(a.min(b)..a.max(b) + 1, by_reader);
        }
    }

    /// The blank offset now and the evidence behind it, in spike candidates ((0, 0) unless QV_X_CAL or
    /// QV_X_BLANK is set): what a host keeps per model and microphone when a session ends.
    pub fn calibration(&self) -> (f32, f32) {
        self.tracker.calibration()
    }

    /// Starts the measured blank offset at a value remembered from an earlier session, worth `weight`
    /// candidates; the session's own evidence takes over as it comes.
    pub fn set_calibration(&mut self, d: f32, weight: f32) {
        self.tracker.set_calibration(d, weight);
    }

    /// For comparison only: 16 kHz input goes in as it is, without the band limit training audio had
    /// (how the browser engine ran until 19 Nov).
    #[doc(hidden)]
    pub fn without_band_limit(mut self) -> Self {
        self.band_limit = false;
        self
    }

    /// Makes plans from now on (`Tracker::start_plans`), without the QV_X_PLAN switch: a browser has no environment.
    pub fn start_plans(&mut self) {
        self.tracker.start_plans();
    }

    /// Keeps every frame for `take_frames`, for a host that checks the recitation as well as following it.
    pub fn record(&mut self, on: bool) {
        self.record = on;
        self.recorded.clear();
    }

    /// The frames heard since the last call, oldest first (empty unless `record` is on).
    pub fn take_frames(&mut self) -> Vec<Frame> {
        std::mem::take(&mut self.recorded)
    }

    /// The chain the tracker walks, for aligning frames against the text.
    pub fn chain(&self) -> &Chain {
        self.tracker.chain()
    }

    /// Seconds of audio heard so far.
    pub fn heard(&self) -> f32 {
        self.heard as f32 / SAMPLE_RATE as f32
    }

    /// Every word's location, by word index.
    pub fn locs(&self) -> &[Loc] {
        &self.tracker.chain().loc
    }

    fn step(&mut self) -> Vec<[f32; CLASSES]> {
        let n = 4 * CHUNK + 3;
        let from = 4 * self.done - self.feat_base;
        let x: Vec<f32> = self.feats[from * N_MELS..(from + n) * N_MELS]
            .chunks(N_MELS)
            .flat_map(|r| r.iter().enumerate().map(|(i, v)| (v - self.norm.0[i]) / self.norm.1[i]))
            .collect();
        self.stream.step(&self.model, &x, n).as_chunks::<CLASSES>().0.to_vec()
    }

    /// Filterbank frames computed so far (absolute).
    fn frames(&self) -> usize {
        self.feat_base + self.feats.len() / N_MELS
    }

    /// The four rows behind model frame `f`, as indices into the rows kept.
    fn frame_rows(&self, f: usize) -> std::ops::Range<usize> {
        let frames = self.frames();
        let a = (f * 4).min(frames.saturating_sub(1)).max(self.feat_base) - self.feat_base;
        let b = (f * 4 + 4).min(frames).max(self.feat_base) - self.feat_base;
        a..b.max(a)
    }

    /// Mean filterbank energy of the four rows behind model frame `f`.
    fn frame_energy(&self, f: usize) -> f32 {
        let r = self.frame_rows(f);
        let rows = &self.feats[r.start * N_MELS..r.end * N_MELS];
        rows.iter().sum::<f32>() / rows.len().max(1) as f32
    }

    /// Mean spectral flatness of the four rows behind model frame `f`.
    fn frame_flatness(&self, f: usize) -> f32 {
        let r = self.frame_rows(f);
        let rows = &self.feats[r.start * N_MELS..r.end * N_MELS];
        let n = N_MELS as f32;
        let flat: f32 = rows.chunks(N_MELS).map(|m| (m.iter().sum::<f32>() / n - (m.iter().map(|v| v.exp()).sum::<f32>() / n).ln()).exp()).sum();
        flat / r.len().max(1) as f32
    }

    /// Mean voice-band level of the four rows behind model frame `f`.
    fn frame_voice(&self, f: usize) -> f32 {
        let rows = &self.voices[self.frame_rows(f)];
        rows.iter().sum::<f32>() / rows.len().max(1) as f32
    }
}
