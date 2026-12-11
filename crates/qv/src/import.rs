//! The way back from the GPU trainer to the listener's chunked model (`qv import-weights`): a `.qvw` as a run folder with
//! `model.bpk`, `config.json` and `norm.json`. `qv export-weights` is the other direction; `to_own` undone.
use crate::export::{Named, load_model};
use anyhow::{Context, Result, ensure};
use burn::module::{Module, ModuleMapper, Param};
use burn::prelude::*;
use qv_model::ModelConfig;
use qv_nn::Checkpoint;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct ImportArgs {
    /// The trained weights (a checkpoint or an average), trained with the chunk mask the listener runs.
    #[arg(long)]
    pub weights: PathBuf,
    /// The run folder to write.
    #[arg(long)]
    pub out: PathBuf,
}

/// Puts a checkpoint's tensors into a Burn model by module path.
struct Fill<'a> {
    path: Vec<String>,
    ck: &'a Checkpoint,
    channels: usize,
    wrong: Vec<String>,
    filled: usize,
}

impl Fill<'_> {
    /// `to_own`'s inverse: proj's input rows go from f·channels + c back to c·f_sub + f.
    fn burns(&self, name: &str, dims: &[usize], v: &[f32]) -> Vec<f32> {
        if name != "proj.weight" {
            return v.to_vec();
        }
        let (n, f_sub) = (dims[1], dims[0] / self.channels);
        let mut out = vec![0f32; v.len()];
        for c in 0..self.channels {
            for f in 0..f_sub {
                out[(c * f_sub + f) * n..][..n].copy_from_slice(&v[(f * self.channels + c) * n..][..n]);
            }
        }
        out
    }
}

impl ModuleMapper for Fill<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let name = self.path.join(".");
        let dims = param.val().dims();
        match self.ck.get(&name) {
            Some(t) if t.to_vec().len() == dims.iter().product::<usize>() => {
                self.filled += 1;
                let v = self.burns(&name, &dims, &t.to_vec());
                param.map(|old| Tensor::from_data(TensorData::new(v, dims), &old.device()))
            }
            _ => {
                self.wrong.push(name);
                param
            }
        }
    }
}

pub fn run(a: ImportArgs) -> Result<()> {
    let ck = Checkpoint::load(&a.weights).with_context(|| a.weights.display().to_string())?;
    let shape = |k: &str| -> Result<f64> { ck.meta(&format!("model.{k}")).with_context(|| format!("no model.{k}"))?.parse().with_context(|| format!("model.{k}")) };
    let mut cfg = serde_json::Map::new();
    for k in ["num_classes", "n_mels", "d_model", "heads", "d_ff", "kernel", "n_outer", "n_inner", "sub_channels"] {
        cfg.insert(k.into(), (shape(k)? as usize).into());
    }
    cfg.insert("dropout".into(), shape("dropout")?.into());
    std::fs::create_dir_all(&a.out)?;
    std::fs::write(a.out.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
    let norm = ["norm.mean", "norm.std"].map(|n| ck.get(n).map(|t| t.to_vec()));
    std::fs::write(a.out.join("norm.json"), serde_json::to_vec(&norm)?)?;
    let cfg = ModelConfig::load(a.out.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let device = crate::train::device("flex");
    let mut fill = Fill { path: vec![], ck: &ck, channels: cfg.sub_channels, wrong: vec![], filled: 0 };
    let model = cfg.init(&device).map(&mut fill);
    ensure!(fill.wrong.is_empty(), "tensors missing or of another shape: {:?}", fill.wrong);
    let file = a.out.join("model.bpk");
    let _ = std::fs::remove_file(&file);
    model.save_file(&file).map_err(|e| anyhow::anyhow!("{}: {e:?}", file.display()))?;
    // Read back as the listener reads it, every value must be the checkpoint's.
    let back = load_model(&a.out, &a.out.join("model.bpk"), &cfg, &device)?;
    let mut named = Named::default();
    back.visit(&mut named);
    for (name, dims, _, v) in &named.params {
        let own = crate::export::to_own(name, dims, v, cfg.sub_channels);
        ensure!(Some(own.to_vec()) == ck.get(name).map(|t| t.to_vec()), "{name} changed on the way");
    }
    println!("{} tensors -> {} (mask {})", fill.filled, a.out.display(), ck.meta("nn.mask").unwrap_or("band, not the listener's chunks"));
    Ok(())
}
