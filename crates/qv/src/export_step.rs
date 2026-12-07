//! `qv export-step`: one real training batch as the trainer's loader makes it (public shards, the
//! given train flags and seed), and Burn's training step on it (forward at a fixed chunk mask, no
//! dropout, `own_ctc` with the run's pause blank, backward, AdamW at --lr): loss, log-probs, every
//! gradient, the weights after the step and the loss after it, for qv-nn's step to match.
//!
//! Items whose frame count is odd lose their last frame (4 fbank rows): Burn's U-Net pools such an
//! item's last frame with a padding frame of the batch, which a packed batch does not have.

use crate::data::Batch;
use crate::export::{Named, floats, load_model, to_own};
use anyhow::{Context, Result};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{Module, ParamId};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::Config;
use qv_model::ModelConfig;
use qv_nn::model::{Batch as NnBatch, Item};
use qv_nn::{Checkpoint, Tensor as Qt};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct StepArgs {
    /// Run folder of the starting weights (config.json, norm.json, model.bpk).
    #[arg(long)]
    pub weights: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    /// Which batch of the seed's plan.
    #[arg(long, default_value_t = 0)]
    pub batch: usize,
    /// The step's attention, `CHUNK,LEFT`.
    #[arg(long, value_delimiter = ',', default_value = "8,8")]
    pub attn: Vec<usize>,
    /// Only the batch, no Burn step (sizes Burn cannot hold in memory).
    #[arg(long)]
    pub batch_only: bool,
    #[command(flatten)]
    pub train: crate::train::TrainArgs,
}

pub(crate) fn to_nn(b: &Batch) -> NnBatch {
    const M: usize = qv_audio::fbank::N_MELS;
    let mut feats = Vec::new();
    let mut items = Vec::new();
    for i in 0..b.b {
        feats.extend_from_slice(&b.feats[i * b.t * M..(i * b.t + b.lens[i]) * M]);
        items.push(Item {
            rows: b.lens[i],
            targets: b.targets[i].clone(),
            loss_from: b.loss_from[i],
            free: b.free[i],
            clips: b.clips[i].iter().map(|c| (c.frames.clone(), c.units)).collect(),
            blank: b.blank[i].clone(),
        });
    }
    NnBatch { n_mels: M, feats, items }
}

fn grad_of(g: &GradientsParams, id: ParamId, rank: usize) -> Option<Vec<f32>> {
    match rank {
        1 => g.get::<1>(id).map(floats),
        2 => g.get::<2>(id).map(floats),
        3 => g.get::<3>(id).map(floats),
        4 => g.get::<4>(id).map(floats),
        _ => None,
    }
}

pub fn run(a: StepArgs) -> Result<()> {
    let t = &a.train;
    let corpus = crate::train::open_corpus(t)?;
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(a.weights.join("norm.json"))?)?;
    let mut loader = crate::data::Loader::new(&corpus, t.max_frames, t.seed, a.batch);
    let (g, items, _) = loader.next_items().context("the plan has no batch")?;
    let mut batch = loader.build(g, &items, &norm, !t.no_aug);
    for l in &mut batch.lens {
        let n = qv_model::out_frames(*l);
        if n % 2 == 1 {
            *l = 4 * (n - 1) + 3;
        }
    }
    let pause_w = corpus.pause_blank.map_or(0.0, |p| p.0);
    let nn = to_nn(&batch);
    let mut ck = Checkpoint::default();
    nn.write(&mut ck, "batch.");
    ck.set_meta("pause_w", pause_w);
    ck.set_meta("batch", a.batch);
    ck.set_meta("seed", t.seed.map_or("none".into(), |s| s.to_string()));
    println!("batch {}: {} items, {} fbank rows (padded {}x{}), {} with blank pauses", a.batch, batch.b, nn.rows(), batch.b, batch.t, batch.blank.iter().filter(|b| !b.is_empty()).count());
    if a.batch_only {
        ck.save(&a.out)?;
        println!("-> {}", a.out.display());
        return Ok(());
    }
    let (chunk, left) = (a.attn[0], a.attn[1]);
    ck.set_meta("chunk", chunk);
    ck.set_meta("left", left);
    ck.set_meta("lr", t.lr);
    let cfg = ModelConfig::load(a.weights.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?.with_dropout(0.0);
    let device = crate::train::device("flex").autodiff();
    let mut model = load_model(&a.weights, &a.weights.join("model.bpk"), &cfg, &device)?;
    let step = |model: &qv_model::Model| {
        let (lp, olens) = model.forward(crate::train::tensors(&batch, &device), &batch.lens, Some((chunk, left)));
        let out = crate::train::own_ctc(lp.clone(), &olens, &batch, 0.0, 0.0, 0.0, pause_w, &device);
        (lp, olens, out)
    };
    let (lp, olens, (loss, value, _, heard)) = step(&model);
    let [_, tt, c] = lp.dims();
    let all = floats(lp);
    let valid: Vec<f32> = olens.iter().enumerate().flat_map(|(i, &n)| all[i * tt * c..(i * tt + n) * c].to_vec()).collect();
    ck.insert("burn.lp", Qt::from_slice(&[valid.len() / c, c], &valid));
    ck.set_meta("burn.loss", value);
    ck.set_meta("burn.heard", format!("{},{}", heard[0], heard[1]));
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    let mut named = Named::default();
    model.visit(&mut named);
    for (name, dims, id, _) in &named.params {
        let g = grad_of(&grads, *id, dims.len()).with_context(|| format!("no gradient for {name}"))?;
        ck.insert(&format!("grad.{name}"), to_own(name, dims, &g, cfg.sub_channels));
    }
    let mut optim = AdamWConfig::new().with_weight_decay(1e-2).with_grad_clipping(Some(GradientClippingConfig::Norm(5.0))).init();
    model = optim.step(t.lr, model, grads);
    let mut after = Named::default();
    model.visit(&mut after);
    for (name, dims, _, v) in &after.params {
        ck.insert(&format!("after.{name}"), to_own(name, dims, v, cfg.sub_channels));
    }
    let (_, _, (_, value_after, _, _)) = step(&model);
    ck.set_meta("burn.loss_after", value_after);
    ck.save(&a.out)?;
    println!("Burn: loss {value:.6} -> {value_after:.6} after one AdamW step at lr {}; -> {}", t.lr, a.out.display());
    Ok(())
}
