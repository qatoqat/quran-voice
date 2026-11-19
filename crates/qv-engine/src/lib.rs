//! The streaming listener: mono audio at any rate in, the reader's place out. Model, filterbank and
//! tracker are the ones `qv listen` uses. Input is band-limited and resampled to 16 kHz here, as every
//! training input was (`qv_audio::resample::to_16k`): the browser (qv-web) and quran-eg drive it.
use burn::module::Module;
use burn::prelude::*;
use burn::tensor::DeviceType;
use qv_model::{ModelConfig, StreamState};
use qv_track::{Chain, Options, Tracker};

pub use qv_track::State;

#[path = "../../qv-audio/src/fbank.rs"]
mod fbank;
#[allow(dead_code)]
#[path = "../../qv-audio/src/resample.rs"]
mod resample;
use fbank::{Fbank, N_MELS};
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
}

pub struct Engine {
    model: qv_model::Model,
    norm: (Vec<f32>, Vec<f32>),
    device: Device,
    fbank: Fbank,
    tracker: Tracker,
    stream: StreamState,
    resampler: Option<(u32, Stream16k)>,
    /// 16 kHz samples from absolute index `sample_base` on.
    samples: Vec<f32>,
    sample_base: usize,
    /// Filterbank rows from absolute frame `feat_base` on.
    feats: Vec<f32>,
    feat_base: usize,
    levels: Vec<f32>,
    band_limit: bool,
    heard: usize,
    /// Model output frames processed.
    done: usize,
}

impl Engine {
    /// `model`: burnpack bytes; `config`, `norm`: the run's JSON files; `reference`: data/ref.json.
    pub fn new(model: Vec<u8>, config: &str, norm: &str, reference: &[u8]) -> Result<Engine, String> {
        let cfg: ModelConfig = serde_json::from_str(config).map_err(|e| format!("config: {e}"))?;
        let device = Device::enumerate(DeviceType::Flex)[0].clone();
        let record = burn::store::ModuleRecord::from_bytes(burn::tensor::Bytes::from_bytes_vec(model)).map_err(|e| format!("model: {e:?}"))?;
        let model = cfg.init(&device).try_load_record(record).map_err(|e| format!("model: {e:?}"))?;
        let r: qv_text::reference::Reference = serde_json::from_slice(reference).map_err(|e| format!("reference: {e}"))?;
        let tracker = Tracker::new(Chain::new(&r), Options { lead_secs: 0.2, ..Options::default() });
        Ok(Engine {
            model,
            norm: serde_json::from_str(norm).map_err(|e| format!("norm: {e}"))?,
            device,
            fbank: Fbank::new(),
            tracker,
            stream: StreamState::new(LEFT),
            resampler: None,
            samples: Vec::new(),
            sample_base: 0,
            feats: Vec::new(),
            feat_base: 0,
            levels: Vec::new(),
            band_limit: true,
            heard: 0,
            done: 0,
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
            self.levels.extend(new.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32));
            if self.levels.len() > 1000 {
                self.levels.drain(..self.levels.len() - 1000);
            }
            // Running level match over the last 10 s, as in `qv listen`.
            let mut sorted = self.levels.clone();
            sorted.sort_by(f32::total_cmp);
            let half = sorted.len() / 2;
            let speech = sorted[half..].iter().sum::<f32>() / (sorted.len() - half) as f32;
            let shift = SPEECH_LEVEL - speech;
            new.iter_mut().for_each(|v| *v += shift);
            self.feats.extend(new);
            // The next filterbank frame starts at sample `have * 160`.
            let keep = have * 160 - self.sample_base;
            self.samples.drain(..keep.min(self.samples.len()));
            self.sample_base = have * 160;
        }
        self.tracker.set_lead(latency);
        let mut last = None;
        while qv_model::out_frames(self.frames()) > self.done + CHUNK && 4 * self.done + 4 * CHUNK + 3 <= self.frames() {
            for (k, row) in self.step().iter().enumerate() {
                let e = self.frame_energy(self.done + k);
                if let Some(p) = self.tracker.push(row, e) {
                    last = Some(p);
                }
            }
            self.done += CHUNK;
            // Earlier rows are in the model's streaming state now.
            let drop = (4 * self.done).saturating_sub(self.feat_base).min(self.feats.len() / N_MELS);
            self.feats.drain(..drop * N_MELS);
            self.feat_base += drop;
        }
        let t = self.done as f32 * qv_track::FRAME_SECS;
        let chain = self.tracker.chain();
        last.map(|p| Heard {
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
        })
    }

    /// The words on screen, a relocation prior.
    pub fn set_visible(&mut self, first: Loc, last: Loc) {
        let find = |l: Loc| self.tracker.chain().loc.iter().position(|&x| x == l).map(|i| i as u32);
        if let (Some(a), Some(b)) = (find(first), find(last)) {
            self.tracker.set_visible(a.min(b)..a.max(b) + 1);
        }
    }

    /// For comparison only: 16 kHz input goes in as it is, without the band limit training audio had
    /// (how the browser engine ran until 19 Nov).
    #[doc(hidden)]
    pub fn without_band_limit(mut self) -> Self {
        self.band_limit = false;
        self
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
        let t = Tensor::<1>::from_data(TensorData::new(x, [n * N_MELS]), &self.device).reshape([1, n, N_MELS]);
        let lp = self.model.forward_stream(t, &mut self.stream);
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().expect("model output is f32");
        data.chunks(CLASSES)
            .map(|c| {
                let mut row = [0f32; CLASSES];
                row.copy_from_slice(c);
                row
            })
            .collect()
    }

    /// Filterbank frames computed so far (absolute).
    fn frames(&self) -> usize {
        self.feat_base + self.feats.len() / N_MELS
    }

    /// Mean filterbank energy of the four rows behind model frame `f`.
    fn frame_energy(&self, f: usize) -> f32 {
        let frames = self.frames();
        let a = (f * 4).min(frames.saturating_sub(1)).max(self.feat_base) - self.feat_base;
        let b = (f * 4 + 4).min(frames).max(self.feat_base) - self.feat_base;
        let rows = &self.feats[a * N_MELS..b.max(a) * N_MELS];
        rows.iter().sum::<f32>() / rows.len().max(1) as f32
    }
}
