use anyhow::Result;
use burn::module::Module;
use burn::prelude::*;
use qv_audio::fbank::{Fbank, N_MELS};
use qv_model::{FastModel, FastStream, Model, ModelConfig};
use std::path::Path;

pub const CLASSES: usize = qv_text::units::NUM_CLASSES;

/// The model steps a `Listener` takes, in 40 ms frames: 8 (320 ms), the only one models before run F were trained
/// on, or 4 (160 ms), which run F trains too (`--chunks 4,8 --lefts 8,16`). QV_CHUNK picks it for every command's
/// streaming listener (`Listener::load`), `qv listen --chunk` for the live one.
const CHUNKS: [usize; 2] = [4, 8];
/// Left context in 40 ms frames (2.56 s) at either step: `CONTEXT / chunk` chunks.
const CONTEXT: usize = 64;

pub struct Listener {
    /// The weights packed for `FastStream`, which every streaming step runs on.
    fast: FastModel,
    /// Burn's model, for the block path and whole-recording debugging: kept only by `load_burn` and
    /// under QV_BLOCK=1, so streaming holds one copy of the weights.
    model: Option<Model>,
    norm: (Vec<f32>, Vec<f32>),
    device: Device,
    fbank: Fbank,
    /// Attention chunk and left context, in 40 ms frames and chunks.
    pub chunk: usize,
    pub left: usize,
    /// Mean log-mel level of speech frames in training (target of `match_level`).
    pub speech_level: f32,
    /// QV_BLOCK=1: `run` takes the block path, for comparisons with results computed on it.
    block: bool,
}

pub struct Posteriors {
    pub logp: Vec<[f32; CLASSES]>,
    /// Mean raw log-mel energy per 40 ms frame (VAD input).
    pub energy: Vec<f32>,
    /// Voice-band level per 40 ms frame (`qv_audio::level::voice`; the tracker's quiet guard).
    pub voice: Vec<f32>,
}

impl Listener {
    pub fn load(run: &Path, checkpoint: Option<&Path>) -> Result<Self> {
        Self::open(run, checkpoint, false)
    }

    /// `load`, also keeping Burn's model for `run_block` and `run_whole` whatever QV_BLOCK says, at chunk 8 whatever
    /// QV_CHUNK says: the forced-alignment fixtures (bench-drift's and bench-hold's aligner, bench-slides' cuts) stay put.
    pub fn load_burn(run: &Path, checkpoint: Option<&Path>) -> Result<Self> {
        Self::open(run, checkpoint, true)
    }

    fn open(run: &Path, checkpoint: Option<&Path>, keep_burn: bool) -> Result<Self> {
        let cfg = ModelConfig::load(run.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let device = crate::train::device("flex");
        let ckpt = checkpoint.map(|p| p.to_path_buf()).unwrap_or(run.join("model.bpk"));
        let err = |e: &dyn std::fmt::Debug| anyhow::anyhow!("{}: {e:?}", ckpt.display());
        // Read whole: a record loaded from the path reads each tensor from the file on first use, so a
        // checkpoint rewritten since (training saves in place) would reach Burn's model but not `fast`.
        let bytes = std::fs::read(&ckpt).map_err(|e| err(&e))?;
        let record = burn::store::ModuleRecord::from_bytes(burn::tensor::Bytes::from_bytes_vec(bytes)).map_err(|e| err(&e))?;
        let burn = cfg.init(&device).try_load_record(record).map_err(|e| err(&e))?;
        let fast = burn.fast();
        let norm = serde_json::from_reader(std::fs::File::open(run.join("norm.json"))?)?;
        let speech_level = std::env::var("QV_LEVEL").ok().and_then(|v| v.parse().ok()).unwrap_or(-3.64);
        let block = std::env::var("QV_BLOCK").is_ok_and(|v| v == "1");
        let model = (block || keep_burn).then_some(burn);
        let mut listener = Self { fast, model, norm, device, fbank: Fbank::new(), chunk: 8, left: 8, speech_level, block };
        if !keep_burn && let Some(v) = std::env::var("QV_CHUNK").ok().filter(|v| !v.is_empty()) {
            listener.set_chunk(v.parse().map_err(|e| anyhow::anyhow!("QV_CHUNK={v}: {e}"))?)?;
        }
        Ok(listener)
    }

    /// Steps of `chunk` 40 ms frames (4 or 8) with the same left context in time.
    pub fn set_chunk(&mut self, chunk: usize) -> Result<()> {
        anyhow::ensure!(CHUNKS.contains(&chunk), "chunk {chunk}: the model steps {CHUNKS:?} frames");
        (self.chunk, self.left) = (chunk, CONTEXT / chunk);
        Ok(())
    }

    fn model(&self) -> &Model {
        self.model.as_ref().expect("Burn's model is kept only by Listener::load_burn or under QV_BLOCK=1")
    }

    pub fn fbank(&self, samples: &[f32]) -> Vec<f32> {
        let mut f = self.fbank.compute(samples);
        self.match_level(&mut f);
        f
    }

    /// Shifts log-mel features so the recording's level matches the training average. Training
    /// audio has consistent levels, so the model is not gain-invariant; a loud microphone or a
    /// louder recording otherwise moves every feature out of distribution. Uses the louder half of
    /// frames (speech) so silence does not bias the estimate.
    pub fn match_level(&self, f: &mut [f32]) {
        let n = f.len() / N_MELS;
        if n == 0 {
            return;
        }
        let mut e: Vec<f32> = f.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32).collect();
        e.sort_by(f32::total_cmp);
        let speech = e[n / 2..].iter().sum::<f32>() / (n - n / 2) as f32;
        let shift = self.speech_level - speech;
        f.iter_mut().for_each(|v| *v += shift);
    }

    /// Fbank rows normalized with the run's statistics, as the model was trained on them.
    fn normalized(&self, rows: &[f32]) -> Vec<f32> {
        rows.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v - self.norm.0[i]) / self.norm.1[i])).collect()
    }

    /// Output frames `start..end` from a masked forward over them and up to `chunk · left` frames
    /// before. Close to streaming but not equal: those context frames lose their own left context
    /// (another argmax in 2–5% of frames).
    pub fn block(&self, feats: &[f32], start: usize, end: usize) -> Vec<[f32; CLASSES]> {
        let frames = feats.len() / N_MELS;
        let ctx = (self.chunk * self.left).min(start) & !1;
        let in_from = (start - ctx) * 4;
        let in_to = ((end * 4) + 3).min(frames);
        let n = in_to - in_from;
        let x = self.normalized(&feats[in_from * N_MELS..in_to * N_MELS]);
        let t = Tensor::<1>::from_data(TensorData::new(x, [n * N_MELS]), &self.device).reshape([1, n, N_MELS]);
        let (lp, olens) = self.model().forward(t, &[n], Some((self.chunk, self.left)));
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        (ctx..(ctx + end - start).min(olens[0])).map(|f| data[f * CLASSES..(f + 1) * CLASSES].try_into().unwrap()).collect()
    }

    /// One streaming step: output frames `start..start+chunk` from fbank frames
    /// `[4·start, 4·start + 4·chunk + 3)`, reusing the left context kept in `st`.
    pub fn stream_block(&self, feats: &[f32], start: usize, st: &mut FastStream) -> Vec<[f32; CLASSES]> {
        let n = 4 * self.chunk + 3;
        self.step(&feats[4 * start * N_MELS..(4 * start + n) * N_MELS], st)
    }

    pub(crate) fn step(&self, window: &[f32], st: &mut FastStream) -> Vec<[f32; CLASSES]> {
        rows(&st.step(&self.fast, &self.normalized(window), window.len() / N_MELS))
    }

    /// Posteriors from one forward pass over the whole recording (debugging the block path).
    pub fn run_whole(&self, feats: &[f32], chunk: Option<(usize, usize)>) -> Vec<[f32; CLASSES]> {
        let n = feats.len() / N_MELS;
        let t = Tensor::<1>::from_data(TensorData::new(self.normalized(feats), [n * N_MELS]), &self.device).reshape([1, n, N_MELS]);
        let (lp, olens) = self.model().forward(t, &[n], chunk);
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        rows(&data[..olens[0] * CLASSES])
    }

    /// Posteriors over a whole recording from the `FastStream` steps `qv listen` runs, over the same
    /// windows (QV_BLOCK=1: `run_block`). Only the model step is the live one: `fbank` matches the
    /// whole recording's level (live keeps a running 10 s level), the last frames are computed although
    /// live would still wait for audio (a complete last chunk, and a partial one padded with the
    /// quietest row), and offline trackers run without the live display lead.
    pub fn run(&self, feats: &[f32]) -> Posteriors {
        if self.block {
            return self.run_block(feats);
        }
        // The last step's missing frames repeat the quietest row, the nearest thing to silence.
        let Some(quiet) = feats.as_chunks::<N_MELS>().0.iter().min_by(|a, b| a.iter().sum::<f32>().total_cmp(&b.iter().sum())) else {
            return Posteriors { logp: vec![], energy: vec![], voice: vec![] };
        };
        let total = qv_model::out_frames(feats.len() / N_MELS);
        let n = 4 * self.chunk + 3;
        let mut st = FastStream::new(self.left);
        let mut logp = Vec::with_capacity(total);
        for start in (0..total).step_by(self.chunk) {
            let from = 4 * start * N_MELS;
            if from + n * N_MELS <= feats.len() {
                logp.extend(self.stream_block(feats, start, &mut st));
            } else {
                let mut window = feats[from..].to_vec();
                while window.len() < n * N_MELS {
                    window.extend_from_slice(quiet);
                }
                logp.extend(self.step(&window, &mut st).into_iter().take(total - start));
            }
        }
        with_levels(feats, logp)
    }

    /// Posteriors over a whole recording, block by block through Burn's masked forward.
    pub fn run_block(&self, feats: &[f32]) -> Posteriors {
        let frames = feats.len() / N_MELS;
        let total_out = qv_model::out_frames(frames);
        let mut logp = Vec::with_capacity(total_out);
        let mut start = 0;
        while start < total_out {
            let end = (start + self.chunk * 4).min(total_out);
            let rows = self.block(feats, start, end);
            let short = rows.len() < end - start;
            logp.extend(rows);
            if short {
                break;
            }
            start = end;
        }
        with_levels(feats, logp)
    }
}

/// The posteriors with each frame's energy and voice-band level.
fn with_levels(feats: &[f32], logp: Vec<[f32; CLASSES]>) -> Posteriors {
    let energy = (0..logp.len()).map(|f| frame_energy(feats, f)).collect();
    let voices: Vec<f32> = feats.chunks(N_MELS).map(qv_audio::level::voice).collect();
    let voice = (0..logp.len()).map(|f| frame_voice(&voices, f)).collect();
    Posteriors { logp, energy, voice }
}

fn rows(flat: &[f32]) -> Vec<[f32; CLASSES]> {
    flat.as_chunks::<CLASSES>().0.to_vec()
}

/// Mean voice-band level (`qv_audio::level::voice` of each row) of the four 10 ms frames under 40 ms output frame
/// `f`, as `frame_energy` takes them.
pub fn frame_voice(voices: &[f32], f: usize) -> f32 {
    let n = voices.len();
    let rows = &voices[(f * 4).min(n.saturating_sub(1))..(f * 4 + 4).min(n)];
    rows.iter().sum::<f32>() / rows.len().max(1) as f32
}

/// Mean raw log-mel energy of the four 10 ms frames under 40 ms output frame `f`.
pub fn frame_energy(feats: &[f32], f: usize) -> f32 {
    let frames = feats.len() / N_MELS;
    let rows = &feats[(f * 4).min(frames.saturating_sub(1)) * N_MELS..((f * 4 + 4).min(frames)) * N_MELS];
    rows.iter().sum::<f32>() / rows.len().max(1) as f32
}
