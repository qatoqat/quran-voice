use crate::data::{Batch, Corpus, Rng};
use anyhow::Result;
use burn::module::Module;
use burn::nn::loss::{CTCLossConfig, Reduction};
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::DeviceType;
use burn::prelude::*;
use qv_model::{Model, ModelConfig};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args, Clone)]
pub struct TrainArgs {
    #[arg(long, default_value = "data/feats")]
    pub feats: PathBuf,
    #[arg(long, default_value = "runs/v1")]
    pub run: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "khaalid_abdullaah_al-qahtaanee,muhammad_jibreel")]
    pub valid_reciters: Vec<String>,
    #[arg(long, default_value_t = 20000)]
    pub steps: usize,
    #[arg(long, default_value_t = 12000)]
    pub max_frames: usize,
    #[arg(long, default_value_t = 8e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 2000)]
    pub warmup: usize,
    #[arg(long, default_value_t = 1000)]
    pub eval_every: usize,
    #[arg(long, default_value = "flex")]
    pub device: String,
    #[arg(long, default_value_t = 192)]
    pub d_model: usize,
    #[arg(long, default_value_t = 6)]
    pub n_inner: usize,
    #[arg(long, default_value_t = 3)]
    pub n_outer: usize,
    #[arg(long, default_value_t = 768)]
    pub d_ff: usize,
    /// Keep only the first N training utterances (overfit/debug runs).
    #[arg(long)]
    pub max_utts: Option<usize>,
    #[arg(long)]
    pub no_aug: bool,
    #[arg(long, default_value_t = 0.1)]
    pub dropout: f64,
    /// Stop (after saving) once this many hours have passed, e.g. to fit a hosted session limit.
    #[arg(long)]
    pub max_hours: Option<f64>,
    /// Curriculum: train with full-context attention (no streaming chunk masks) for the first N steps.
    #[arg(long, default_value_t = 0)]
    pub full_context_steps: usize,
    /// Curriculum: no augmentation for the first N batches.
    #[arg(long, default_value_t = 0)]
    pub light_aug_steps: usize,
    /// Resume from runs/<run>/model.bpk if present.
    #[arg(long)]
    pub resume: bool,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
    /// Fine-tune: start at step 0 from this checkpoint's weights.
    #[arg(long)]
    pub init: Option<PathBuf>,
    /// CTC delay penalty λ (nats per 40 ms frame of emission delay); 0 = plain CTC.
    #[arg(long, default_value_t = 0.0)]
    pub delay_penalty: f64,
    /// Bound the delay penalty: reward at most this many frames of advance over the model's own
    /// best alignment (0 = unbounded, penalty linear in absolute time).
    #[arg(long, default_value_t = 0.0)]
    pub delay_window: f64,
    /// Less peaky CTC: every non-blank frame of an alignment earns this many nats, so units are held
    /// over more of their duration instead of one spike (a flat label prior against blank, cf. Huang
    /// et al. 2024, "Less peaky and more accurate CTC forced alignment by label priors").
    #[arg(long, default_value_t = 0.0)]
    pub nonblank_bonus: f32,
    /// Probability that a training batch gets the room augmentation of DESIGN §7.3 (reverb tail,
    /// synthetic noise at 5–30 dB SNR, microphone response; gain widens to ±10 dB). Studio reciters only.
    #[arg(long, default_value_t = 0.0)]
    pub room_aug: f32,
    /// Tempo range for training utterances, `slow,fast` (rate 1 = as recorded): readers who are much
    /// slower (tarteel) or faster (hadr) than the recordings.
    #[arg(long, value_delimiter = ',', default_value = "0.9,1.1")]
    pub tempo: Vec<f32>,
    /// SNR range (dB) of the room augmentation's noise, `low,high`.
    #[arg(long, value_delimiter = ',', default_value = "5,30")]
    pub noise_snr: Vec<f32>,
    /// Probability that a room-augmented utterance gets 1-3 s of mumbling (500 Hz low-pass, -10 dB).
    #[arg(long, default_value_t = 0.0)]
    pub mumble: f32,
    /// Level-match every utterance to the training speech level, as inference does.
    #[arg(long)]
    pub level_match: bool,
    /// Score every utterance of --feats with the --init model (streaming 8/8) into this TSV
    /// (shard, index, reciter, surah, ayah, frames, units, CTC loss per unit, greedy errors) and exit.
    #[arg(long)]
    pub score_out: Option<PathBuf>,
    /// Drop training utterances whose loss in this --score-out TSV exceeds --max-unit-loss.
    #[arg(long)]
    pub scores: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    pub max_unit_loss: f64,
    /// Always train with streaming chunk masks (never full-context attention).
    #[arg(long)]
    pub stream_only: bool,
    /// Attention chunk sizes (40 ms frames) sampled for streaming steps.
    #[arg(long, value_delimiter = ',', default_value = "4,8,16,24")]
    pub chunks: Vec<usize>,
    /// Left-context sizes (chunks) sampled for streaming steps.
    #[arg(long, value_delimiter = ',', default_value = "2,4,8")]
    pub lefts: Vec<usize>,
    /// Also save ckpt-<step>.bpk at every evaluation.
    #[arg(long)]
    pub keep_ckpts: bool,
}

pub fn device(name: &str) -> Device {
    let ty = match name {
        #[cfg(feature = "cuda")]
        "cuda" => DeviceType::Cuda,
        #[cfg(feature = "vulkan")]
        "vulkan" => DeviceType::Vulkan,
        _ => DeviceType::Flex,
    };
    Device::enumerate(ty)[0].clone()
}

fn lr_at(a: &TrainArgs, step: usize) -> f64 {
    if step < a.warmup {
        return a.lr * (step + 1) as f64 / a.warmup as f64;
    }
    let p = (step - a.warmup) as f64 / (a.steps - a.warmup).max(1) as f64;
    a.lr * (0.02 + 0.98 * 0.5 * (1.0 + (std::f64::consts::PI * p.min(1.0)).cos()))
}

pub fn tensors(b: &Batch, device: &Device) -> Tensor<3> {
    Tensor::<1>::from_data(TensorData::new(b.feats.clone(), [b.feats.len()]), device).reshape([b.b, b.t, 80])
}

pub fn greedy(lp: &[f32], t: usize, c: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut prev = 0u8;
    for f in 0..t {
        let row = &lp[f * c..(f + 1) * c];
        let k = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u8;
        if k != prev && k != 0 {
            out.push(k);
        }
        prev = k;
    }
    out
}

pub fn edit_distance(a: &[u8], b: &[u8]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + (a[i - 1] != b[j - 1]) as usize);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

pub fn evaluate(model: &Model, corpus: &Corpus, norm: &(Vec<f32>, Vec<f32>), device: &Device, limit: usize, chunk: Option<(usize, usize)>) -> (f64, String) {
    let keys: Vec<_> = corpus.valid.iter().copied().step_by((corpus.valid.len() / limit.max(1)).max(1)).take(limit).collect();
    let (mut errs, mut total) = (0usize, 0usize);
    let mut sample = String::new();
    let (mut emit_sum, mut emit_n) = (0f64, 0usize);
    for chunk_keys in keys.chunks(8) {
        let b = corpus.make_batch(chunk_keys, norm, None);
        let (lp, olens) = model.forward(tensors(&b, device), &b.lens, chunk);
        let [bb, t, c] = lp.dims();
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for i in 0..bb {
            let hyp = greedy(&data[i * t * c..(i * t + olens[i]) * c], olens[i], c);
            errs += edit_distance(&hyp, &b.targets[i]);
            total += b.targets[i].len();
            // Mean emission frame of the reference units under the model's own CTC alignments:
            // d(-log Z_λ)/dλ at 0 is E[Σ t_u] - L·mid (see `qv_model::ctc`).
            let (x, n, l) = (&data[i * t * c..(i * t + olens[i]) * c], olens[i], b.targets[i].len());
            let nll = |lambda| qv_model::ctc::occupancies(x, n, c, &b.targets[i], lambda, 0.0, None);
            if let (Some(n0), Some(n1)) = (nll(0.0), nll(1e-4)) {
                emit_sum += (n1 - n0) / 1e-4 + l as f64 * (n as f64 - 1.0) / 2.0;
                emit_n += l;
            }
            if sample.is_empty() {
                sample = format!("ref: {}\nhyp: {}", qv_text::units::to_string(&b.targets[i]), qv_text::units::to_string(&hyp));
            }
        }
    }
    let sample = format!("mean emission frame {:.3} (x40 ms, lower = earlier spikes)\n{sample}", emit_sum / emit_n.max(1) as f64);
    (errs as f64 / total.max(1) as f64, sample)
}

pub fn run(a: TrainArgs) -> Result<()> {
    std::fs::create_dir_all(&a.run)?;
    let reference = qv_text::reference::Reference::load(&a.reference)?;
    let mut corpus = Corpus::open(&a.feats, &a.valid_reciters, &reference)?;
    corpus.room_aug = a.room_aug;
    if let [lo, hi] = a.tempo[..] {
        corpus.tempo = (lo.min(hi).max(0.5), hi.max(lo).min(2.0));
    }
    if let [lo, hi] = a.noise_snr[..] {
        corpus.noise_snr = (lo.min(hi), hi.max(lo));
    }
    corpus.mumble = a.mumble.clamp(0.0, 1.0);
    corpus.level_match |= a.level_match;
    if let Some(path) = &a.scores {
        let mut bad = std::collections::HashSet::new();
        for line in std::fs::read_to_string(path)?.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() >= 8 && f[7].parse::<f64>().is_ok_and(|l| l > a.max_unit_loss) {
                bad.insert((f[0].to_string(), f[1].parse::<usize>().unwrap_or(usize::MAX)));
            }
        }
        let before = corpus.train.len();
        let name = |s: usize| corpus.stems[s].file_name().unwrap().to_string_lossy().to_string();
        let keep: Vec<_> = corpus.train.iter().copied().filter(|&(s, u)| !bad.contains(&(name(s), u))).collect();
        corpus.train = keep;
        println!("loss filter: dropped {} of {before} training utterances", before - corpus.train.len());
    }
    if let Some(n) = a.max_utts {
        corpus.train.truncate(n);
        corpus.valid = corpus.train.clone();
    }
    let hours = |v: &[(usize, usize)]| v.iter().map(|&k| corpus.frames(k)).sum::<usize>() as f64 / 360000.0;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(a.run.join("log.txt"))?;
    let mut say = |s: String| {
        println!("{s}");
        let _ = writeln!(log, "{s}");
    };
    say(format!("train {} utts {:.1} h | valid {} utts {:.1} h", corpus.train.len(), hours(&corpus.train), corpus.valid.len(), hours(&corpus.valid)));

    let norm_path = a.run.join("norm.json");
    let norm: (Vec<f32>, Vec<f32>) = if norm_path.exists() {
        serde_json::from_reader(std::fs::File::open(&norm_path)?)?
    } else {
        let n = corpus.norm_stats(400);
        serde_json::to_writer(std::fs::File::create(&norm_path)?, &n)?;
        n
    };

    let device = device(&a.device).autodiff();
    let cfg = ModelConfig::new().with_d_model(a.d_model).with_n_inner(a.n_inner).with_n_outer(a.n_outer).with_d_ff(a.d_ff).with_dropout(a.dropout);
    cfg.save(a.run.join("config.json"))?;
    let mut model = cfg.init(&device);
    let ckpt = a.run.join("model.bpk");
    let mut start_step = 0;
    if let Some(init) = &a.init {
        model = model.load_file(init);
    } else if a.resume && ckpt.exists() {
        model = model.load_file(&ckpt);
        start_step = std::fs::read_to_string(a.run.join("step")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    }
    say(format!("params {:.2} M, start step {start_step}", model.num_params() as f64 / 1e6));
    if let Some(out) = &a.score_out {
        return score(&model.valid(), &corpus, &norm, &valid_device(&device), out);
    }
    let mut optim = AdamWConfig::new().with_weight_decay(1e-2).with_grad_clipping(Some(GradientClippingConfig::Norm(5.0))).init();
    let ctc = CTCLossConfig::new().with_zero_infinity(true).init();

    let (tx, rx) = std::sync::mpsc::sync_channel::<Batch>(6);
    std::thread::scope(|s| -> Result<()> {
        let corpus_ref = &corpus;
        let norm_ref = &norm;
        let max_frames = a.max_frames;
        let aug = !a.no_aug;
        let light = a.light_aug_steps.saturating_sub(start_step);
        s.spawn(move || {
            let mut rng = Rng(0x9E3779B97F4A7C15 ^ start_step as u64);
            let mut made = 0usize;
            loop {
                for keys in corpus_ref.batches(&corpus_ref.train, max_frames, &mut rng) {
                    made += 1;
                    let b = if aug && made > light { corpus_ref.make_batch(&keys, norm_ref, Some(&mut rng)) } else { corpus_ref.make_batch(&keys, norm_ref, None) };
                    if tx.send(b).is_err() {
                        return;
                    }
                }
            }
        });
        let mut rng = Rng(42 + start_step as u64);
        let started = Instant::now();
        let mut t0 = Instant::now();
        let (mut loss_acc, mut frames_acc, mut n_acc) = (0f64, 0usize, 0usize);
        let mut delay_acc = 0f64;
        for step in start_step..a.steps {
            let batch = rx.recv()?;
            let chunk = if step < a.full_context_steps { None } else { match rng.below(4) {
                0 | 1 if !a.stream_only => None,
                _ => Some((a.chunks[rng.below(a.chunks.len())], a.lefts[rng.below(a.lefts.len())])),
            } };
            let x = tensors(&batch, &device);
            let (lp, olens) = model.forward(x, &batch.lens, chunk);
            let (loss, loss_value, delay) = if a.delay_penalty > 0.0 || a.nonblank_bonus > 0.0 {
                delay_ctc(lp, &olens, &batch.targets, a.delay_penalty, a.delay_window, a.nonblank_bonus, &device)
            } else {
                let maxl = batch.targets.iter().map(|t| t.len()).max().unwrap();
                let mut tg = vec![0i64; batch.b * maxl];
                for (i, t) in batch.targets.iter().enumerate() {
                    for (j, &u) in t.iter().enumerate() {
                        tg[i * maxl + j] = u as i64;
                    }
                }
                let targets = Tensor::<1, Int>::from_data(TensorData::new(tg, [batch.b * maxl]), &device).reshape([batch.b, maxl]);
                let il = Tensor::<1, Int>::from_data(TensorData::new(olens.iter().map(|&l| l as i64).collect::<Vec<_>>(), [batch.b]), &device);
                let tl = Tensor::<1, Int>::from_data(TensorData::new(batch.targets.iter().map(|t| t.len() as i64).collect::<Vec<_>>(), [batch.b]), &device);
                let loss = ctc.forward_with_reduction(lp.swap_dims(0, 1), targets, il, tl, Reduction::Mean);
                let v = loss.clone().into_scalar::<f32>() as f64;
                (loss, v, 0.0)
            };
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            let lr = lr_at(&a, step);
            model = optim.step(lr, model, grads);
            loss_acc += loss_value;
            delay_acc += delay;
            frames_acc += batch.lens.iter().sum::<usize>();
            n_acc += 1;
            if (step + 1) % 25 == 0 {
                let dt = t0.elapsed().as_secs_f64();
                let emit = if a.delay_penalty > 0.0 || a.nonblank_bonus > 0.0 { format!(" emit {:+.2}", delay_acc / n_acc as f64) } else { String::new() };
                say(format!("step {} loss {:.3}{emit} lr {:.2e} | {:.2} s/step, {:.0}x realtime", step + 1, loss_acc / n_acc as f64, lr, dt / n_acc as f64, frames_acc as f64 / 100.0 / dt));
                delay_acc = 0.0;
                t0 = Instant::now();
                (loss_acc, frames_acc, n_acc) = (0.0, 0, 0);
            }
            let out_of_time = a.max_hours.is_some_and(|h| started.elapsed().as_secs_f64() > h * 3600.0);
            if (step + 1) % a.eval_every == 0 || step + 1 == a.steps || out_of_time {
                model.clone().save_file(&ckpt).map_err(|e| anyhow::anyhow!("{e:?}"))?;
                std::fs::write(a.run.join("step"), format!("{}", step + 1))?;
                if a.keep_ckpts {
                    std::fs::copy(&ckpt, a.run.join(format!("ckpt-{}.bpk", step + 1)))?;
                }
                if (step + 1) % 5000 == 0 {
                    std::fs::copy(&ckpt, a.run.join(format!("model-{}.bpk", step + 1)))?;
                }
                let valid = model.valid();
                let (per, sample) = evaluate(&valid, &corpus, &norm, &valid_device(&device), 120, Some((16, 4)));
                say(format!("eval step {} PER(streaming 640ms) {:.2}%\n{sample}", step + 1, per * 100.0));
                t0 = Instant::now();
                if out_of_time {
                    say(format!("time limit reached at step {}", step + 1));
                    break;
                }
            }
        }
        drop(rx);
        Ok(())
    })?;
    Ok(())
}

/// Delay-penalised CTC (see `qv_model::ctc`): the surrogate loss whose gradient is the penalised
/// CTC gradient, the plain CTC loss per unit for the log, and the mean emission time relative to
/// the utterance centre in units of utterance length (falls as spikes move earlier).
fn delay_ctc(lp: Tensor<3>, olens: &[usize], targets: &[Vec<u8>], lambda: f64, window: f64, bonus: f32, device: &Device) -> (Tensor<1>, f64, f64) {
    use rayon::prelude::*;
    let [b, t, c] = lp.dims();
    let data: Vec<f32> = lp.clone().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let mut gamma = vec![0f32; b * t * c];
    let stats: Vec<Option<(f64, f64)>> = gamma
        .par_chunks_mut(t * c)
        .enumerate()
        .map(|(i, g)| {
            let (n, tg) = (olens[i], &targets[i]);
            let x = &data[i * t * c..(i * t + n) * c];
            let plain = qv_model::ctc::occupancies(x, n, c, tg, 0.0, 0.0, None)?;
            let scale = 1.0 / (b * tg.len()) as f32;
            if lambda == 0.0 {
                // Non-blank bonus only; `emit` is then the expected share of non-blank frames.
                let boosted: Vec<f32> = x.iter().enumerate().map(|(k, v)| if k % c == 0 { *v } else { v + bonus }).collect();
                qv_model::ctc::occupancies(&boosted, n, c, tg, 0.0, scale, Some(&mut g[..n * c]))?;
                let nonblank = g[..n * c].chunks(c).map(|r| r[1..].iter().sum::<f32>()).sum::<f32>() / scale / n as f32;
                return Some((plain / tg.len() as f64, nonblank as f64));
            }
            if window > 0.0 {
                // Bounded: `emit` is the mean advance (frames) the penalty is asking for.
                let onsets = qv_model::ctc::viterbi_onsets(x, n, c, tg)?;
                let pen = qv_model::ctc::occupancies_bounded(x, n, c, tg, &onsets, lambda, window, scale, Some(&mut g[..n * c]))?;
                return Some((plain / tg.len() as f64, (pen - plain) / (lambda * tg.len() as f64)));
            }
            let pen = qv_model::ctc::occupancies(x, n, c, tg, lambda, scale, Some(&mut g[..n * c]))?;
            Some((plain / tg.len() as f64, (pen - plain) / (lambda * tg.len() as f64 * n as f64)))
        })
        .collect();
    let ok = stats.iter().flatten().count().max(1) as f64;
    let plain = stats.iter().flatten().map(|s| s.0).sum::<f64>() / b as f64;
    let delay = stats.iter().flatten().map(|s| s.1).sum::<f64>() / ok;
    let g = Tensor::<1>::from_data(TensorData::new(gamma, [b * t * c]), device).reshape([b, t, c]);
    ((lp * g).sum().neg(), plain, delay)
}

fn score(model: &Model, corpus: &Corpus, norm: &(Vec<f32>, Vec<f32>), device: &Device, out: &std::path::Path) -> Result<()> {
    let mut keys: Vec<(usize, usize)> = corpus.train.iter().chain(&corpus.valid).copied().collect();
    keys.sort_by_key(|&k| corpus.frames(k));
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut batch: Vec<(usize, usize)> = Vec::new();
    let mut done = 0usize;
    let mut flush = |batch: &mut Vec<(usize, usize)>| -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let b = corpus.make_batch(batch, norm, None);
        let (lp, olens) = model.forward(tensors(&b, device), &b.lens, Some((8, 8)));
        let [_, t, c] = lp.dims();
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for (i, &(s, u)) in batch.iter().enumerate() {
            let x = &data[i * t * c..(i * t + olens[i]) * c];
            let tg = &b.targets[i];
            let loss = qv_model::ctc::occupancies(x, olens[i], c, tg, 0.0, 0.0, None).map_or(99.0, |l| l / tg.len() as f64);
            let hyp = greedy(x, olens[i], c);
            let errs = edit_distance(&hyp, tg);
            let m = &corpus.shards[s].index[u];
            writeln!(w, "{}\t{u}\t{}\t{}\t{}\t{}\t{}\t{loss:.4}\t{errs}\t{}", corpus.stems[s].file_name().unwrap().to_string_lossy(), m.reciter, m.surah, m.ayah_from, m.frames, tg.len(), qv_text::units::to_string(&hyp))?;
        }
        done += batch.len();
        if done % 1000 < batch.len() {
            println!("scored {done}");
        }
        batch.clear();
        Ok(())
    };
    for &k in &keys {
        if !batch.is_empty() && corpus.frames(k) * (batch.len() + 1) > 12000 {
            flush(&mut batch)?;
        }
        batch.push(k);
    }
    flush(&mut batch)?;
    Ok(())
}

fn valid_device(d: &Device) -> Device {
    d.clone().inner()
}

/// Streaming (8/8) PER of a checkpoint on every utterance of `feats`, level-matched as live input is.
pub fn per_on(run: &std::path::Path, reference: &std::path::Path, feats: &std::path::Path, checkpoint: &std::path::Path) -> Result<f64> {
    let r = qv_text::reference::Reference::load(reference)?;
    let mut corpus = Corpus::open(feats, &["*".to_string()], &r)?;
    corpus.level_match = true;
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(run.join("norm.json"))?)?;
    let cfg = ModelConfig::load(run.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let dev = device("flex");
    let model = cfg.init(&dev).load_file(checkpoint.to_path_buf());
    Ok(evaluate(&model, &corpus, &norm, &dev, usize::MAX, Some((8, 8))).0)
}

pub fn eval_dir(run: &std::path::Path, reference: &std::path::Path, feats: &std::path::Path, limit: usize, chunk: usize, checkpoint: Option<&std::path::Path>) -> Result<()> {
    let r = qv_text::reference::Reference::load(reference)?;
    let corpus = Corpus::open(feats, &["*".to_string()], &r)?;
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(run.join("norm.json"))?)?;
    let cfg = ModelConfig::load(run.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let dev = device("flex");
    let model = cfg.init(&dev).load_file(checkpoint.map(|p| p.to_path_buf()).unwrap_or(run.join("model.bpk")));
    let ch = (chunk > 0).then_some((chunk, 8));
    let (per, sample) = evaluate(&model, &corpus, &norm, &dev, limit, ch);
    println!("{}: {} utts, PER {:.2}% (chunk {})\n{sample}", feats.display(), corpus.valid.len().min(limit), per * 100.0, chunk);
    Ok(())
}

/// Debug: how much do the outputs depend on the input features?
pub fn input_sensitivity(run: &std::path::Path, reference: &std::path::Path, feats: &std::path::Path) -> Result<()> {
    let r = qv_text::reference::Reference::load(reference)?;
    let corpus = Corpus::open(feats, &["*".to_string()], &r)?;
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(run.join("norm.json"))?)?;
    let cfg = ModelConfig::load(run.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let dev = device("flex");
    let model = if std::env::var("QV_INIT").is_ok() { cfg.init(&dev) } else { cfg.init(&dev).load_file(run.join("model.bpk")) };
    let b = corpus.make_batch(&corpus.valid[..1], &norm, None);
    let x = tensors(&b, &dev);
    let stats = |t: &Tensor<3>| { let v: Vec<f32> = t.clone().into_data().convert::<f32>().try_to_vec::<f32>().unwrap(); let m = v.iter().sum::<f32>() / v.len() as f32; let s = (v.iter().map(|a| (a - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt(); (m, s) };
    println!("input mean/std {:?}", stats(&x));
    let (a, _) = model.forward(x.clone(), &b.lens, None);
    let (z, _) = model.forward(x.clone().zeros_like(), &b.lens, None);
    let (n, _) = model.forward(x.clone().random_like(burn::tensor::Distribution::Normal(0.0, 1.0)), &b.lens, None);
    let diff = |p: Tensor<3>, q: Tensor<3>| (p - q).abs().mean().into_scalar::<f32>();
    println!("mean |logp(real) - logp(zeros)| = {:.4}, vs noise = {:.4}, logp std = {:?}", diff(a.clone(), z), diff(a.clone(), n), stats(&a));
    let pr = model.probe(x.clone(), &b.lens);
    let pz = model.probe(x.clone().zeros_like(), &b.lens);
    for ((name, r), (_, z)) in pr.into_iter().zip(pz) {
        let s = stats(&r);
        // frame-to-frame variation within the real input, vs real-vs-zeros difference
        let [_, t, _] = r.dims();
        let dt = (r.clone().narrow(1, 1, t - 1) - r.clone().narrow(1, 0, t - 1)).abs().mean().into_scalar::<f32>();
        println!("{name:<14} std {:.4} | real-vs-zeros {:.4} | frame-to-frame {:.4}", s.1, diff(r, z), dt);
    }
    Ok(())
}
