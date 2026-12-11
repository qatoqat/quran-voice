//! The one-time bridge from Burn to qv-nn (`qv export-weights`): a run's `.bpk` as a `.qvw` under
//! Burn's module paths, and reference posteriors of public recordings to check qv-nn's forward
//! against: `FastStream` as `qv listen` runs it, and Burn's masked forward over short recordings.

use crate::infer::Listener;
use anyhow::{Context, Result, ensure};
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::prelude::*;
use qv_model::{Model, ModelConfig};
use qv_nn::{Checkpoint, Tensor as Qt};
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct ExportArgs {
    /// Run folder with config.json and norm.json.
    #[arg(long)]
    pub run: PathBuf,
    /// The weights (default: <run>/model.bpk).
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,
    /// Where to write the .qvw.
    #[arg(long)]
    pub out: PathBuf,
    /// Public recordings whose reference posteriors to write into --post-dir as <stem>.qvw.
    #[arg(long, num_args = 1..)]
    pub posteriors: Vec<PathBuf>,
    #[arg(long, default_value = ".")]
    pub post_dir: PathBuf,
}

/// Every float parameter with its module path, in visiting order.
#[derive(Default)]
pub struct Named {
    path: Vec<String>,
    pub params: Vec<(String, Vec<usize>, ParamId, Vec<f32>)>,
}

impl ModuleVisitor for Named {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let t = param.val();
        let dims = t.dims().to_vec();
        self.params.push((self.path.join("."), dims, param.id, floats(t)));
    }
}

pub fn floats<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 tensor")
}

/// A Burn tensor in qv-nn's layout: proj's input rows go from c·f_sub + f (Burn flattens conv2's
/// [c][f]) to f·channels + c (qv-nn's frontend is channels last).
pub fn to_own(name: &str, dims: &[usize], v: &[f32], channels: usize) -> Qt {
    if name != "proj.weight" {
        return Qt::from_slice(dims, v);
    }
    let (k, n) = (dims[0], dims[1]);
    let f_sub = k / channels;
    let mut out = vec![0f32; v.len()];
    for c in 0..channels {
        for f in 0..f_sub {
            out[(f * channels + c) * n..][..n].copy_from_slice(&v[(c * f_sub + f) * n..][..n]);
        }
    }
    Qt::from_slice(dims, &out)
}

pub fn load_model(run: &Path, checkpoint: &Path, cfg: &ModelConfig, device: &Device) -> Result<Model> {
    let bytes = std::fs::read(checkpoint).with_context(|| checkpoint.display().to_string())?;
    let record = burn::store::ModuleRecord::from_bytes(burn::tensor::Bytes::from_bytes_vec(bytes)).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    cfg.init(device).try_load_record(record).map_err(|e| anyhow::anyhow!("{}: {e:?}", run.display()))
}

fn config(run: &Path) -> Result<ModelConfig> {
    ModelConfig::load(run.join("config.json")).map_err(|e| anyhow::anyhow!("{}: {e:?}", run.display()))
}

/// The model's config as qv-nn meta, and its normalization.
pub fn header(run: &Path, cfg: &ModelConfig, ck: &mut Checkpoint) -> Result<(Vec<f32>, Vec<f32>)> {
    let pairs = [
        ("num_classes", cfg.num_classes),
        ("n_mels", cfg.n_mels),
        ("d_model", cfg.d_model),
        ("heads", cfg.heads),
        ("d_ff", cfg.d_ff),
        ("kernel", cfg.kernel),
        ("n_outer", cfg.n_outer),
        ("n_inner", cfg.n_inner),
        ("sub_channels", cfg.sub_channels),
    ];
    for (k, v) in pairs {
        ck.set_meta(&format!("model.{k}"), v);
    }
    ck.set_meta("model.dropout", cfg.dropout);
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(run.join("norm.json"))?)?;
    ck.insert("norm.mean", Qt::from_slice(&[norm.0.len()], &norm.0));
    ck.insert("norm.std", Qt::from_slice(&[norm.1.len()], &norm.1));
    Ok(norm)
}

pub fn run(a: ExportArgs) -> Result<()> {
    let cfg = config(&a.run)?;
    let ckpt = a.checkpoint.clone().unwrap_or(a.run.join("model.bpk"));
    let device = crate::train::device("flex");
    let model = load_model(&a.run, &ckpt, &cfg, &device)?;
    let mut ck = Checkpoint::default();
    header(&a.run, &cfg, &mut ck)?;
    ck.set_meta("source", ckpt.display());
    let mut named = Named::default();
    model.visit(&mut named);
    for (name, dims, _, v) in &named.params {
        ck.insert(name, to_own(name, dims, v, cfg.sub_channels));
    }
    // qv-nn's layout must take every tensor, and only those.
    let (_, ps) = qv_nn::model::train::load(&ck, None).map_err(|e| anyhow::anyhow!("qv-nn rejects the export: {e}"))?;
    ensure!(ps.specs.len() == named.params.len(), "{} Burn parameters, {} in qv-nn's layout", named.params.len(), ps.specs.len());
    ck.save(&a.out)?;
    println!("{} tensors, {} values -> {}", named.params.len(), ps.count(), a.out.display());
    if a.posteriors.is_empty() {
        return Ok(());
    }
    let listener = Listener::load_burn(&a.run, Some(&ckpt))?;
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(a.run.join("norm.json"))?)?;
    for wav in &a.posteriors {
        let out = a.post_dir.join(wav.file_stem().context("recording name")?).with_extension("qvw");
        posteriors(&listener, &norm, wav, &out)?;
    }
    Ok(())
}

/// Whole steps only: the recording cut to 32k + 3 fbank rows, k chunks of 8 frames, so no step
/// is padded. `fast`: `Listener::run` (FastStream); `burn`: Burn's whole-recording forward with
/// the same chunk mask, for recordings of up to 2000 frames.
fn posteriors(l: &Listener, norm: &(Vec<f32>, Vec<f32>), wav: &Path, out: &Path) -> Result<()> {
    const M: usize = qv_audio::fbank::N_MELS;
    let mut feats = l.fbank(&qv_audio::decode_file_16k(wav)?);
    let step = 4 * l.chunk;
    let rows = feats.len() / M;
    ensure!(rows >= step + 3, "{} is too short", wav.display());
    let keep = (rows - 3) / step * step + 3;
    feats.truncate(keep * M);
    let fast: Vec<f32> = l.run(&feats).logp.concat();
    let frames = fast.len() / crate::infer::CLASSES;
    let mut ck = Checkpoint::default();
    let x: Vec<f32> = feats.chunks(M).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v - norm.0[i]) / norm.1[i])).collect();
    ck.insert("feats", Qt::from_slice(&[keep, M], &x));
    ck.insert("fast", Qt::from_slice(&[frames, crate::infer::CLASSES], &fast));
    if frames <= 2000 {
        let burn: Vec<f32> = l.run_whole(&feats, Some((l.chunk, l.left))).concat();
        ck.insert("burn", Qt::from_slice(&[frames, crate::infer::CLASSES], &burn));
    }
    ck.set_meta("chunk", l.chunk);
    ck.set_meta("left", l.left);
    ck.set_meta("source", wav.display());
    ck.save(out)?;
    println!("{}: {keep} fbank rows, {frames} frames -> {}", wav.display(), out.display());
    Ok(())
}
