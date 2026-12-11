//! `qv nn-loss`: a model's loss on fixed unaugmented batches at each lookahead, without dropout (the smoke
//! test's before/after); `qv nn-average`: the mean of checkpoints.
use crate::nn_data;
use crate::nn_post::Model;
use crate::train::TrainArgs;
use anyhow::{Context, Result};
use qv_nn::model::Drop;
use qv_nn::model::train::Trainer;
use qv_nn::{AdamWConfig, Checkpoint, Cx, Pool};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct NnLossArgs {
    #[arg(long)]
    pub weights: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "1,2")]
    pub r: Vec<usize>,
    #[arg(long, default_value_t = 64)]
    pub band: usize,
    /// `FROM,N`: batches FROM..FROM+N of the seed's plan (FROM past the steps trained: utterances not seen yet).
    #[arg(long, value_delimiter = ',', default_value = "5000,24")]
    pub batches: Vec<usize>,
    #[arg(long, default_value_t = 6)]
    pub threads: usize,
    /// Batches of the never-trained validation split (the bench reciters' utterances) instead of the plan's.
    #[arg(long)]
    pub held_out: bool,
    /// train.rs's data flags, --seed and --max-frames, as `qv nn-train` takes them.
    #[command(flatten)]
    pub train: TrainArgs,
}

pub fn loss(a: NnLossArgs) -> Result<()> {
    let t = &a.train;
    let (&[from, n], Some(seed)) = (&a.batches[..], t.seed) else { anyhow::bail!("--batches FROM,N and --seed") };
    let dirs: Vec<String> = nn_data::X6.iter().map(|s| s.to_string()).collect();
    let (corpus, _) = nn_data::open(t, &dirs)?;
    let norm = crate::nn_train::norm_of(&Checkpoint::load(&a.weights)?)?;
    let batches: Vec<_> = if a.held_out {
        let plan = corpus.batches(&corpus.valid, t.max_frames, &mut crate::data::Rng(seed));
        plan.get(from..from + n).context("the held-out plan ran out")?.iter().map(|items| crate::export_step::to_nn(&corpus.make_batch(items, &norm, None))).collect()
    } else {
        let mut loader = crate::data::Loader::new(&corpus, t.max_frames, Some(seed), from);
        (0..n).map(|_| loader.next_items().map(|(g, items, _)| crate::export_step::to_nn(&loader.build(g, &items, &norm, false)))).collect::<Option<_>>().context("the plan ran out")?
    };
    let what = if a.held_out { "held-out batches" } else { "batches" };
    let pool = Pool::new(a.threads);
    let cx = Cx::new(Some(&pool));
    let pause_w = corpus.pause_blank.map_or(0.0, |p| p.0 as f64);
    for &r in &a.r {
        let m = Model::load(&a.weights, r, a.band)?;
        let mut tr = Trainer::new(m.net, m.ps, AdamWConfig::default(), pause_w);
        let (mut sum, mut heard, mut rows) = (0.0, [0usize; 2], 0);
        for b in &batches {
            let l = tr.loss(&cx, b, Drop::OFF, false);
            sum += l.loss;
            heard.iter_mut().zip(l.heard).for_each(|(a, h)| *a += h);
            rows += b.rows();
        }
        println!("{} R={r}: loss {:.4} over {what} {from}..{} ({:.1} min of audio, unaugmented, no dropout), pause {:.2}%", a.weights.display(), sum / n as f64, from + n, rows as f64 / 6000.0, 100.0 * heard[0] as f64 / heard[1].max(1) as f64);
    }
    Ok(())
}

#[derive(clap::Args)]
pub struct NnAverageArgs {
    #[arg(long)]
    pub out: PathBuf,
    /// Checkpoints (.qvw) to average; AdamW moments are left out.
    pub ckpts: Vec<PathBuf>,
}

pub fn average(a: NnAverageArgs) -> Result<()> {
    let cks: Vec<Checkpoint> = a.ckpts.iter().map(|p| Checkpoint::load(p).with_context(|| p.display().to_string()).map(|mut c| {
        c.tensors.retain(|(n, _)| !n.starts_with("adam."));
        c
    })).collect::<Result<_>>()?;
    let mut avg = Checkpoint::average(&cks)?;
    avg.set_meta("averaged.from", a.ckpts.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(","));
    avg.save(&a.out)?;
    println!("{} checkpoints -> {}", cks.len(), a.out.display());
    Ok(())
}
