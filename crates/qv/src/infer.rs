use anyhow::Result;
use burn::module::Module;
use burn::prelude::*;
use qv_audio::fbank::{Fbank, N_MELS};
use qv_model::{Model, ModelConfig};
use std::path::Path;

pub const CLASSES: usize = qv_text::units::NUM_CLASSES;

pub struct Listener {
    model: Model,
    norm: (Vec<f32>, Vec<f32>),
    device: Device,
    fbank: Fbank,
    /// Attention chunk and left context, in 40 ms frames and chunks.
    pub chunk: usize,
    pub left: usize,
    /// Mean log-mel level of speech frames in training (target of `match_level`).
    pub speech_level: f32,
}

pub struct Posteriors {
    pub logp: Vec<[f32; CLASSES]>,
    /// Mean raw log-mel energy per 40 ms frame (VAD input).
    pub energy: Vec<f32>,
}

impl Listener {
    pub fn load(run: &Path, checkpoint: Option<&Path>) -> Result<Self> {
        let cfg = ModelConfig::load(run.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let device = crate::train::device("flex");
        let ckpt = checkpoint.map(|p| p.to_path_buf()).unwrap_or(run.join("model.bpk"));
        let model = cfg.init(&device).load_file(&ckpt);
        let norm = serde_json::from_reader(std::fs::File::open(run.join("norm.json"))?)?;
        let speech_level = std::env::var("QV_LEVEL").ok().and_then(|v| v.parse().ok()).unwrap_or(-3.64);
        Ok(Self { model, norm, device, fbank: Fbank::new(), chunk: 8, left: 8, speech_level })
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

    /// Output frames `start..end` with limited left context, matching streaming.
    pub fn block(&self, feats: &[f32], start: usize, end: usize) -> Vec<[f32; CLASSES]> {
        let frames = feats.len() / N_MELS;
        let ctx = (self.chunk * self.left).min(start) & !1;
        let in_from = (start - ctx) * 4;
        let in_to = ((end * 4) + 3).min(frames);
        let n = in_to - in_from;
        let x: Vec<f32> = feats[in_from * N_MELS..in_to * N_MELS]
            .chunks(N_MELS)
            .flat_map(|r| r.iter().enumerate().map(|(i, v)| (v - self.norm.0[i]) / self.norm.1[i]))
            .collect();
        let t = Tensor::<1>::from_data(TensorData::new(x, [n * N_MELS]), &self.device).reshape([1, n, N_MELS]);
        let (lp, olens) = self.model.forward(t, &[n], Some((self.chunk, self.left)));
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        (ctx..(ctx + end - start).min(olens[0]))
            .map(|f| {
                let mut row = [0f32; CLASSES];
                row.copy_from_slice(&data[f * CLASSES..(f + 1) * CLASSES]);
                row
            })
            .collect()
    }

    /// One cached streaming step: output frames `start..start+chunk` from fbank frames
    /// `[4·start, 4·start + 4·chunk + 3)`, reusing the left context kept in `st` (≈9× less compute
    /// than `block`, identical output; see qv-model's streaming test).
    pub fn stream_block(&self, feats: &[f32], start: usize, st: &mut qv_model::StreamState) -> Vec<[f32; CLASSES]> {
        let n = 4 * self.chunk + 3;
        let from = 4 * start;
        let x: Vec<f32> = feats[from * N_MELS..(from + n) * N_MELS]
            .chunks(N_MELS)
            .flat_map(|r| r.iter().enumerate().map(|(i, v)| (v - self.norm.0[i]) / self.norm.1[i]))
            .collect();
        let t = Tensor::<1>::from_data(TensorData::new(x, [n * N_MELS]), &self.device).reshape([1, n, N_MELS]);
        let lp = self.model.forward_stream(t, st);
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        data.chunks(CLASSES).map(|c| {
            let mut row = [0f32; CLASSES];
            row.copy_from_slice(c);
            row
        }).collect()
    }

    /// Posteriors from one forward pass over the whole recording (debugging the block path).
    pub fn run_whole(&self, feats: &[f32], chunk: Option<(usize, usize)>) -> Vec<[f32; CLASSES]> {
        let n = feats.len() / N_MELS;
        let x: Vec<f32> = feats.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v - self.norm.0[i]) / self.norm.1[i])).collect();
        let t = Tensor::<1>::from_data(TensorData::new(x, [n * N_MELS]), &self.device).reshape([1, n, N_MELS]);
        let (lp, olens) = self.model.forward(t, &[n], chunk);
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        (0..olens[0]).map(|f| { let mut r = [0f32; CLASSES]; r.copy_from_slice(&data[f * CLASSES..(f + 1) * CLASSES]); r }).collect()
    }

    /// Posteriors over a whole recording, block by block as streaming would compute them.
    pub fn run(&self, feats: &[f32]) -> Posteriors {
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
        let energy = (0..logp.len()).map(|f| frame_energy(feats, f)).collect();
        Posteriors { logp, energy }
    }
}

/// Mean raw log-mel energy of the four 10 ms frames under 40 ms output frame `f`.
pub fn frame_energy(feats: &[f32], f: usize) -> f32 {
    let frames = feats.len() / N_MELS;
    let rows = &feats[(f * 4).min(frames.saturating_sub(1)) * N_MELS..((f * 4 + 4).min(frames)) * N_MELS];
    rows.iter().sum::<f32>() / rows.len().max(1) as f32
}
