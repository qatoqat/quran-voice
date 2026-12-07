//! `qv nn-train`: qv-nn's frame-synchronous fine-tune (banded mask, R drawn per step, shifted U-Net) on the
//! X6 data from a `.qvw`, train.rs's schedule, AdamW and loss, checkpoints that resume bit for bit.
use crate::nn_data;
use crate::train::TrainArgs;
use anyhow::{Context, Result};
use qv_nn::model::sched::{RDraw, Schedule, drop_seed};
use qv_nn::model::train::{Teacher, Trainer, load};
use qv_nn::model::MaskCfg;
use qv_nn::model::Drop;
use qv_nn::ops::unet::Up;
use qv_nn::{AdamWConfig, Checkpoint, Cx, Pool};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(clap::Args)]
pub struct NnTrainArgs {
    /// Run folder: data.txt, log.txt, ckpt-<step>.qvw (weights, AdamW moments, step), step.
    #[arg(long)]
    pub dir: PathBuf,
    /// Lookaheads R (40 ms frames) of the first post block, one drawn per step.
    #[arg(long, value_delimiter = ',', default_value = "1,2")]
    pub r: Vec<usize>,
    /// Their weights (default even).
    #[arg(long, value_delimiter = ',')]
    pub r_weights: Vec<f64>,
    /// Left context of the banded mask in 40 ms frames (half at 80 ms).
    #[arg(long, default_value_t = 64)]
    pub band: usize,
    #[arg(long, default_value_t = 6)]
    pub threads: usize,
    /// Threads building batches ahead.
    #[arg(long, default_value_t = 2)]
    pub producers: usize,
    #[arg(long, default_value_t = 500)]
    pub ckpt_every: usize,
    /// Batches of --max-frames rows per step, their gradients averaged (batch g = step × accum + j).
    #[arg(long, default_value_t = 1)]
    pub accum: usize,
    #[arg(long, default_value_t = 10)]
    pub log_every: usize,
    /// Distillation weight (per unit, as the CTC): KL from the frozen --teacher at chunk 8 to the student.
    #[arg(long, default_value_t = 0.0)]
    pub kd: f64,
    /// Frames the student may lag the teacher (frame f matches the best teacher frame in [f − lag, f]).
    #[arg(long, default_value_t = 2)]
    pub kd_lag: usize,
    /// The teacher's .qvw (default --init), run with G-B's live mask (chunk 8, 8 left) and aligned U-Net.
    #[arg(long)]
    pub teacher: Option<PathBuf>,
    /// Data folders instead of the X6 list.
    #[arg(long, value_delimiter = ',')]
    pub dirs: Vec<String>,
    /// Stop when the anonymous resident set passes this (MB).
    #[arg(long, default_value_t = 3072.0)]
    pub max_rss_mb: f64,
    /// Only print the data table and exit.
    #[arg(long)]
    pub data_only: bool,
    /// train.rs's flags: --init (the starting .qvw), --steps, --lr, --warmup, --anneal-hours, --max-frames,
    /// --seed, --resume and the data flags. --run, --feats and --valid-reciters are not read.
    #[command(flatten)]
    pub train: TrainArgs,
}

/// /proc/self/status's VmRSS, RssAnon, RssFile, VmHWM in MB.
pub fn rss_mb() -> [f64; 4] {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    ["VmRSS:", "RssAnon:", "RssFile:", "VmHWM:"].map(|k| s.lines().find_map(|l| l.strip_prefix(k)).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok()).map_or(f64::NAN, |kb| kb / 1024.0))
}

/// The run's fbank normalization as the checkpoint keeps it.
pub fn norm_of(ck: &Checkpoint) -> Result<(Vec<f32>, Vec<f32>)> {
    let t = |n: &str| ck.get(n).map(|t| t.to_vec()).with_context(|| format!("no {n} in the checkpoint"));
    Ok((t("norm.mean")?, t("norm.std")?))
}

fn save(dir: &Path, tr: &Trainer, init: &Checkpoint, meta: &[(&str, String)]) -> Result<PathBuf> {
    let mut ck = Checkpoint::default();
    tr.save(&mut ck);
    for n in ["norm.mean", "norm.std"] {
        ck.insert(n, init.get(n).context("norm")?.clone());
    }
    meta.iter().for_each(|(k, v)| ck.set_meta(k, v));
    let step = meta.iter().find(|m| m.0 == "step").context("step")?.1.clone();
    let path = dir.join(format!("ckpt-{step}.qvw"));
    ck.save(&dir.join("ckpt.part"))?;
    std::fs::rename(dir.join("ckpt.part"), &path)?;
    std::fs::write(dir.join("step.part"), &step)?;
    std::fs::rename(dir.join("step.part"), dir.join("step"))?;
    Ok(path)
}

pub fn run(a: NnTrainArgs) -> Result<()> {
    let t = &a.train;
    let seed = t.seed.context("--seed: a run is a function of (seed, step)")?;
    std::fs::create_dir_all(&a.dir)?;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(a.dir.join("log.txt"))?;
    let mut say = |s: String| {
        println!("{s}");
        let _ = writeln!(log, "{s}");
    };
    let dirs: Vec<String> = if a.dirs.is_empty() { nn_data::X6.iter().map(|s| s.to_string()).collect() } else { a.dirs.clone() };
    let (corpus, table) = nn_data::open(t, &dirs)?;
    std::fs::write(a.dir.join("data.txt"), &table)?;
    say(table);
    if a.data_only {
        return Ok(());
    }
    let init_path = t.init.as_deref().context("--init: the starting .qvw")?;
    let init = Checkpoint::load(init_path).with_context(|| init_path.display().to_string())?;
    let norm = norm_of(&init)?;
    let (mut net, ps) = load(&init, None)?;
    let at = net.cfg.n_outer + net.cfg.n_inner;
    let draw = RDraw::new(a.r.clone(), a.r_weights.clone(), a.band, at).map_err(anyhow::Error::msg)?;
    (net.cfg.up, net.cfg.mask) = (Up::Shifted, draw.mask(draw.rs[0]));
    let dropout = net.cfg.dropout;
    let pause_w = corpus.pause_blank.map_or(0.0, |p| p.0 as f64);
    let mut tr = Trainer::new(net, ps, AdamWConfig::default(), pause_w);
    let tpath = a.teacher.as_deref().unwrap_or(init_path);
    if a.kd > 0.0 {
        let (tnet, tps) = load(&Checkpoint::load(tpath).with_context(|| tpath.display().to_string())?, Some(MaskCfg::Chunk { size: 8, left: 8 }))?;
        anyhow::ensure!(tnet.cfg.up == Up::Aligned, "teacher config {:?}", tnet.cfg);
        tr.teacher = Some(Teacher::new(tnet, tps, a.kd, a.kd_lag));
    }
    let kd_meta = format!("{}:{}:{}", a.kd, a.kd_lag, if a.kd > 0.0 { tpath.display().to_string() } else { String::new() });
    let (mut start, mut hours0) = (0, 0.0);
    if t.resume && a.dir.join("step").exists() {
        start = std::fs::read_to_string(a.dir.join("step"))?.trim().parse()?;
        let ck = Checkpoint::load(&a.dir.join(format!("ckpt-{start}.qvw")))?;
        anyhow::ensure!(ck.meta("seed") == Some(&seed.to_string()), "ckpt-{start} has seed {:?}, not {seed}", ck.meta("seed"));
        anyhow::ensure!(ck.meta("nn.accum").unwrap_or("1") == a.accum.to_string(), "ckpt-{start} has accum {:?}", ck.meta("nn.accum"));
        anyhow::ensure!(ck.meta("nn.kd").unwrap_or("0:2:") == kd_meta, "ckpt-{start} has kd {:?}, not {kd_meta}", ck.meta("nn.kd"));
        tr.restore(&ck)?;
        hours0 = ck.meta("hours").and_then(|h| h.parse().ok()).unwrap_or(0.0);
        say(format!("resumed at step {start} ({hours0:.3} h) from ckpt-{start}.qvw"));
    }
    let sched = Schedule { lr: t.lr, warmup: t.warmup, steps: t.steps, anneal_hours: t.anneal_hours };
    say(format!(
        "init {} | band {} R {:?} weights {:?} at block {at}, shifted U-Net, dropout {dropout}, pause blank {pause_w}, kd {kd_meta} | lr {} warmup {} steps {} | max_frames {} x {} seed {seed} threads {} producers {}",
        init_path.display(), a.band, draw.rs, draw.weights, t.lr, t.warmup, t.steps, t.max_frames, a.accum, a.threads, a.producers
    ));
    let pool = Pool::new(a.threads);
    let cx = Cx::new(Some(&pool));
    let (aug, light, k) = (!t.no_aug, t.light_aug_steps, a.accum.max(1));
    let started = Instant::now();
    std::thread::scope(|s| -> Result<()> {
        let rx = nn_data::prefetch(s, &corpus, &norm, (t.max_frames, seed, start * k, a.producers), move |g| aug && g / k >= light);
        let (mut acc, mut tick) = (Acc::default(), Instant::now());
        for step in start..t.steps {
            let tw = Instant::now();
            let mut bs = Vec::with_capacity(k);
            for g in step * k..(step + 1) * k {
                let (got, b) = rx[(g - start * k) % rx.len()].recv().context("the loader stopped")?;
                anyhow::ensure!(got == g, "batch {got} where {g} was due");
                bs.push((b, Drop { p: dropout, seed: drop_seed(seed, g) }));
            }
            acc.wait += tw.elapsed().as_secs_f64();
            let r = draw.r_at(seed, step);
            tr.net.cfg.mask = draw.mask(r);
            let hours = hours0 + started.elapsed().as_secs_f64() / 3600.0;
            let lr = sched.lr_at(step, hours);
            let parts: Vec<_> = bs.iter().map(|(b, d)| (b, *d)).collect();
            let out = tr.step_accum(&cx, Some(&pool), &parts, lr as f32);
            acc.add(&out, bs.iter().map(|b| b.0.rows()).sum(), r);
            if (step + 1) % a.log_every == 0 || step + 1 == t.steps {
                let mem = rss_mb();
                say(acc.line(step + 1, lr, tick.elapsed().as_secs_f64(), mem));
                (acc, tick) = (Acc::default(), Instant::now());
                anyhow::ensure!(mem[1] <= a.max_rss_mb, "anonymous RSS {:.0} MB over --max-rss-mb", mem[1]);
            }
            if (step + 1) % 25 == 0 {
                corpus.shards.iter().for_each(|sh| sh.release());
            }
            if (step + 1) % a.ckpt_every == 0 || step + 1 == t.steps {
                let hours = hours0 + started.elapsed().as_secs_f64() / 3600.0;
                let rs = draw.rs.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(",");
                let meta = [("step", (step + 1).to_string()), ("hours", format!("{hours:.5}")), ("seed", seed.to_string()), ("nn.band", a.band.to_string()), ("nn.r", rs), ("nn.up", "shifted".into()), ("nn.accum", k.to_string()), ("nn.kd", kd_meta.clone())];
                say(format!("saved {}", save(&a.dir, &tr, &init, &meta)?.display()));
                tick = Instant::now();
            }
        }
        drop(rx);
        Ok(())
    })?;
    Ok(())
}

#[derive(Default)]
struct Acc {
    n: usize,
    loss: f64,
    kd: f64,
    heard: [usize; 2],
    rows: usize,
    secs: [f64; 3],
    wait: f64,
    clipped: usize,
    rs: [usize; 4],
}

impl Acc {
    fn add(&mut self, out: &qv_nn::model::train::StepOut, rows: usize, r: usize) {
        self.n += 1;
        self.loss += out.loss.loss;
        self.kd += out.loss.kd;
        self.heard.iter_mut().zip(out.loss.heard).for_each(|(a, h)| *a += h);
        self.rows += rows;
        self.secs.iter_mut().zip(out.secs).for_each(|(a, s)| *a += s);
        self.clipped += out.norms.iter().filter(|&&n| n > 5.0).count();
        self.rs[r.min(3)] += 1;
    }

    fn line(&self, step: usize, lr: f64, dt: f64, mem: [f64; 4]) -> String {
        let n = self.n.max(1) as f64;
        format!(
            "step {step} loss {:.4} kd {:.4} pause {:.2}% lr {lr:.2e} R0..3 {:?} | {:.2} s/step (fwd {:.2} bwd {:.2} adamw {:.3} loader wait {:.2}), {:.0}x realtime, {} clipped | RSS {:.0} MB (anon {:.0}, file {:.0}, peak {:.0})",
            self.loss / n, self.kd / n, 100.0 * self.heard[0] as f64 / self.heard[1].max(1) as f64, self.rs, dt / n, self.secs[0] / n, self.secs[1] / n, self.secs[2] / n, self.wait / n, self.rows as f64 / 100.0 / dt, self.clipped, mem[0], mem[1], mem[2], mem[3]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        t: TrainArgs,
    }

    #[test]
    fn schedule_is_train_rs_lr_at() {
        for args in [&["x", "--lr", "1e-4", "--warmup", "100", "--steps", "3000"][..], &["x", "--lr", "3e-4", "--warmup", "20", "--steps", "200", "--anneal-hours", "0.5"]] {
            let t = Cli::parse_from(args).t;
            let s = Schedule { lr: t.lr, warmup: t.warmup, steps: t.steps, anneal_hours: t.anneal_hours };
            for (step, hours) in [(0, 0.0), (19, 0.0), (99, 0.1), (100, 0.2), (150, 0.3), (1500, 0.4), (2999, 0.6), (3000, 1.0)] {
                assert_eq!(s.lr_at(step, hours).to_bits(), crate::train::lr_at(&t, step, hours).to_bits(), "{args:?} at {step}, {hours} h");
            }
        }
    }
}
