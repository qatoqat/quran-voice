use crate::data::{Batch, Corpus, Item, Loader, Mixing, Rng, Stream, ONSET_PAUSE, mix};
use anyhow::Result;
use burn::module::Module;
use burn::nn::loss::{CTCLoss, CTCLossConfig, Reduction};
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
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
    /// Finish the cosine decay after this many hours of training (summed over resumes, kept in
    /// <run>/hours), or at --steps if that comes first: a run cut off by time ends annealed.
    #[arg(long)]
    pub anneal_hours: Option<f64>,
    /// Curriculum: train with full-context attention (no streaming chunk masks) for the first N steps.
    #[arg(long, default_value_t = 0)]
    pub full_context_steps: usize,
    /// Curriculum: no augmentation for the first N batches.
    #[arg(long, default_value_t = 0)]
    pub light_aug_steps: usize,
    /// Resume from the run's last checkpoint (`save`): the model and optimizer state named for the step
    /// file's step when seeded, else model.bpk. A step file without them is an error, not a fresh start.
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
    /// Share of training utterances kept at 1.0x, the rest spread evenly over --tempo: fast copies
    /// without the loss at the readers' own pace that drawing every rate evenly cost. Items that
    /// --tempo-keep-words or the fit check keep at 1.0x come on top of it.
    #[arg(long, default_value_t = 0.0)]
    pub tempo_keep: f32,
    /// Keep items at 1.0x whose first labelled utterance has at most N words and nothing heard before it
    /// (surah openings, the muqatta'at, alone or before their ayah 2: their stretched copies slowed the
    /// first lock); 0 = off.
    #[arg(long, default_value_t = 0)]
    pub tempo_keep_words: usize,
    /// VTLP warps only the bins under the 5.9 kHz band limit (the whole-axis warp turned a tenth of
    /// the room-augmented studio clips into labelled walls of noise).
    #[arg(long)]
    pub vtlp_inband: bool,
    /// Stationary noise made as a recording has it, for every source, `P,lo,hi`: the probability and the
    /// range of the contrast (dB) in 1.2-3.4 kHz it brings an utterance down to, on the far-microphone
    /// analysis' scale (the user's r4 7.8, s1 19.5; data.rs `contrast`); with --level-match the noised
    /// utterances are level-matched again. P = 0 is off.
    #[arg(long, value_delimiter = ',', default_value = "0,0,0")]
    pub mic_noise: Vec<f32>,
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
    /// Left context: with probability P an utterance follows the last min_s–max_s seconds of a clip
    /// of the previous ayah (same shard and reciter), heard but not labelled, and a --gap pause.
    /// `P,min_s,max_s`. Without this, --concat and --edge-pause, batches are made as before.
    #[arg(long, value_delimiter = ',')]
    pub context: Vec<f32>,
    /// Probability that the prefix is instead the whole previous ayah, labelled, when the pair fits
    /// in 30 s (a --free-edges pair is aligned clip by clip, its gap to blank).
    #[arg(long)]
    pub concat: Option<f32>,
    /// Pause between a prefix and its utterance, `lo,hi` feature frames (10 ms).
    #[arg(long, value_delimiter = ',', default_value = "20,160")]
    pub gap: Vec<usize>,
    /// Pauses before and after an item: `P,max_frames`.
    #[arg(long, value_delimiter = ',')]
    pub edge_pause: Vec<f32>,
    /// Longer gaps, `P1,lo1,hi1,P2,lo2,hi2` feature frames: with probability P1 a gap is drawn from lo1..hi1
    /// and with P2 from lo2..hi2 instead of --gap (run F: 0.3,160,400,0.1,400,800).
    #[arg(long, value_delimiter = ',')]
    pub gap_long: Vec<f32>,
    /// Probability of a synthetic breath in each gap and post pause (DESIGN §38): shaped noise 0.1-0.6 s
    /// after the speech before it, 0.25-0.9 s long, 6-22 dB under the clip's speech in 1.2-3.4 kHz.
    #[arg(long, default_value_t = 0.0)]
    pub breath: f32,
    /// `W,M`: a strict item's pauses get a free-edge item's blank cost per model frame, weighted W, beside its
    /// CTC stretch, which stays whole; the first M frames after a labelled clip are left to the CTC (a late
    /// last unit). Free-edge items are unchanged.
    #[arg(long, value_delimiter = ',')]
    pub pause_blank: Vec<f32>,
    /// `FROM,N`: print how often --init hears a unit where the loss asks for blank, over N seeded training
    /// batches from batch FROM (streaming at --eval-chunk), and exit.
    #[arg(long, value_delimiter = ',')]
    pub pause_stats: Vec<usize>,
    /// `CHUNK,LEFT`: the streaming attention of --score-out, --onset-only and --pause-stats (40 ms frames,
    /// chunks); 8,8 is `qv listen`'s. Evaluations during training stay at their own.
    #[arg(long, value_delimiter = ',', default_value = "8,8")]
    pub eval_chunk: Vec<usize>,
    /// Reciters (as the shards name them, e.g. tlog) whose clips may start or end inside the
    /// neighbouring ayahs: their alignments get free lead and trail states.
    #[arg(long, value_delimiter = ',')]
    pub free_edges: Vec<String>,
    /// Validation ayah onsets measured at each evaluation (`onsets`), evenly spaced.
    #[arg(long, default_value_t = 2000)]
    pub onset_items: usize,
    /// Print the onset metric of --init on --valid-reciters and exit.
    #[arg(long)]
    pub onset_only: bool,
    /// Make the run a function of (seed, step): the backend (dropout) and each step's attention masks,
    /// each epoch's plan and each batch's augmentation draw from streams of the seed, and every checkpoint
    /// keeps the model and the optimizer state of its step (ckpt-<step>.bpk, optim-<step>.bpk), so --resume
    /// continues the epoch, the optimizer and the schedule. Without it, the draws of earlier runs.
    #[arg(long)]
    pub seed: Option<u64>,
}

pub fn device(name: &str) -> Device {
    let ty = match name {
        #[cfg(feature = "cuda")]
        "cuda" => DeviceType::Cuda,
        #[cfg(feature = "vulkan")]
        "vulkan" => DeviceType::Vulkan,
        #[cfg(feature = "cpu")]
        "cpu" => DeviceType::Cpu,
        _ => DeviceType::Flex,
    };
    Device::enumerate(ty)[0].clone()
}

pub(crate) fn lr_at(a: &TrainArgs, step: usize, hours: f64) -> f64 {
    if step < a.warmup {
        return a.lr * (step + 1) as f64 / a.warmup as f64;
    }
    let mut p = (step - a.warmup) as f64 / (a.steps - a.warmup).max(1) as f64;
    if let Some(h) = a.anneal_hours {
        p = p.max(hours / h);
    }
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
    // QV_PER_DUMP=<file>: one line per utterance (shard, reciter, surah:ayah, errors, units, frames)
    // for comparing label quality across datasets.
    let mut dump = std::env::var("QV_PER_DUMP").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("QV_PER_DUMP")));
    for chunk_keys in keys.chunks(8) {
        let b = corpus.make_batch(&chunk_keys.iter().map(|&k| Item::plain(k)).collect::<Vec<_>>(), norm, None);
        let (lp, olens) = model.forward(tensors(&b, device), &b.lens, chunk);
        let [bb, t, c] = lp.dims();
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for i in 0..bb {
            let hyp = greedy(&data[i * t * c..(i * t + olens[i]) * c], olens[i], c);
            let e = edit_distance(&hyp, &b.targets[i]);
            errs += e;
            if let Some(w) = dump.as_mut() {
                use std::io::Write;
                let (si, ui) = chunk_keys[i];
                let u = &corpus.shards[si].index[ui];
                let stem = corpus.stems[si].file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
                let _ = writeln!(w, "{stem}\t{}\t{}:{}-{}\t{e}\t{}\t{}", u.reciter, u.surah, u.ayah_from, u.ayah_to, b.targets[i].len(), u.frames);
            }
            total += b.targets[i].len();
            // Mean emission frame of the reference units under the model's own CTC alignments:
            // d(-log Z_λ)/dλ at 0 is E[Σ t_u] - L·mid (see `qv_model::ctc`).
            let (x, n, l) = (&data[i * t * c..(i * t + olens[i]) * c], olens[i], b.targets[i].len());
            let nll = |lambda| qv_model::ctc::occupancies(x, n, c, &b.targets[i], lambda, 0.0, None, Default::default());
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

/// Mid-stream ayah onsets of the validation reciters (`Corpus::onset_items`: each ayah after the
/// previous one's last 3 s), streaming with `attn` (8/8 as `qv listen` runs the model): after a 0.8 s pause made as
/// training pauses are (the gated figure), and as recorded, where khaalid's tightly trimmed clips
/// join without a pause. Greedy units from the end of the previous ayah are aligned to the ayah: how
/// often its first unit is deleted, per reciter, and deletions against insertions (a blank-bound
/// model deletes more than it inserts). Learner clips stay out of the headline: they lose about a
/// fifth of their first units even at the start of a stream, which would swamp the onset effect.
/// Insertions per onset and how often the first unit is substituted follow at the end of the line
/// (where the fields before them still parse as they did): a lowered blank inserts units, which hide
/// deletions from the first count.
pub fn onsets(model: &Model, corpus: &Corpus, norm: &(Vec<f32>, Vec<f32>), device: &Device, limit: usize, attn: (usize, usize)) -> Option<String> {
    let (mut parts, mut inserted) = (Vec::new(), Vec::new());
    for (name, gap) in [("0.8 s pause", ONSET_PAUSE), ("as recorded", 0)] {
        let items = corpus.onset_items(limit, gap);
        if items.is_empty() {
            return None;
        }
        // [onsets, first unit deleted, deletions, insertions, first unit substituted] per reciter,
        // learners pooled.
        let mut tally: Vec<(&str, [usize; 5])> = Vec::new();
        for chunk in items.chunks(8) {
            let b = corpus.make_batch(chunk, norm, None);
            let (lp, olens) = model.forward(tensors(&b, device), &b.lens, Some(attn));
            let [_, t, c] = lp.dims();
            let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            for (i, it) in chunk.iter().enumerate() {
                let from = b.loss_from[i].min(olens[i]);
                let hyp = greedy(&data[(i * t + from) * c..(i * t + olens[i]) * c], olens[i] - from, c);
                let (del, ins, first, sub) = alignment_ops(&b.targets[i], &hyp);
                let reciter = corpus.shards[it.key.0].index[it.key.1].reciter.as_str();
                let who = if reciter.len() == 36 { "learners" } else { reciter.split('_').next().unwrap_or(reciter) };
                let k = tally.iter().position(|r| r.0 == who).unwrap_or_else(|| {
                    tally.push((who, [0; 5]));
                    tally.len() - 1
                });
                tally[k].1.iter_mut().zip([1, first as usize, del, ins, sub as usize]).for_each(|(sum, v)| *sum += v);
            }
        }
        tally.sort_by_key(|r| (r.0 == "learners", std::cmp::Reverse(r.1[0])));
        let mut head = [0usize; 5];
        for (_, r) in tally.iter().filter(|r| r.0 != "learners") {
            head.iter_mut().zip(r).for_each(|(sum, v)| *sum += v);
        }
        let deleted = |r: &[usize; 5]| 100.0 * r[1] as f64 / r[0].max(1) as f64;
        let each: Vec<String> = tally.iter().map(|(who, r)| format!("{who} {:.1}% of {}", deleted(r), r[0])).collect();
        parts.push(format!("{name} {:.1}% of {}, del:ins {:.2} ({})", deleted(&head), head[0], head[2] as f64 / head[3].max(1) as f64, each.join(", ")));
        let ins = |r: &[usize; 5]| format!("{:.2}/{:.1}%", r[3] as f64 / r[0].max(1) as f64, 100.0 * r[4] as f64 / r[0].max(1) as f64);
        let each: Vec<String> = tally.iter().map(|(who, r)| format!("{who} {}", ins(r))).collect();
        inserted.push(format!("{name} {} ({})", ins(&head), each.join(", ")));
    }
    Some(format!("mid-stream onsets (streaming {}/{}), first units deleted: {} | insertions per onset/first units substituted: {}", attn.0, attn.1, parts.join(" | "), inserted.join(" | ")))
}

/// Deletions and insertions of a cheapest alignment of `hyp` to `reference`, and whether it deletes
/// or substitutes the first reference unit (traced from the end; ties take a match or substitution,
/// then a deletion).
pub(crate) fn alignment_ops(reference: &[u8], hyp: &[u8]) -> (usize, usize, bool, bool) {
    let (n, m) = (reference.len(), hyp.len());
    let at = |i: usize, j: usize| i * (m + 1) + j;
    let mut d = vec![0usize; (n + 1) * (m + 1)];
    for i in 0..=n {
        for j in 0..=m {
            d[at(i, j)] = match (i, j) {
                (0, _) => j,
                (_, 0) => i,
                _ => (d[at(i - 1, j - 1)] + (reference[i - 1] != hyp[j - 1]) as usize).min(d[at(i - 1, j)] + 1).min(d[at(i, j - 1)] + 1),
            };
        }
    }
    let (mut i, mut j, mut del, mut ins, mut first, mut sub) = (n, m, 0, 0, false, false);
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && d[at(i, j)] == d[at(i - 1, j - 1)] + (reference[i - 1] != hyp[j - 1]) as usize {
            sub |= i == 1 && reference[0] != hyp[j - 1];
            (i, j) = (i - 1, j - 1);
        } else if i > 0 && d[at(i, j)] == d[at(i - 1, j)] + 1 {
            del += 1;
            first |= i == 1;
            i -= 1;
        } else {
            (ins, j) = (ins + 1, j - 1);
        }
    }
    (del, ins, first, sub)
}

/// The training corpus as `a` configures it: augmentation, mixing, pauses, the loss filter.
pub(crate) fn open_corpus(a: &TrainArgs) -> Result<Corpus> {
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
    corpus.tempo_keep = a.tempo_keep.clamp(0.0, 1.0);
    corpus.tempo_keep_words = a.tempo_keep_words;
    corpus.vtlp_inband = a.vtlp_inband;
    corpus.mic_noise = match a.mic_noise[..] {
        [p, lo, hi] => (p.clamp(0.0, 1.0), lo.min(hi), hi.max(lo)),
        _ => anyhow::bail!("--mic-noise takes P,lo_db,hi_db"),
    };
    if !a.context.is_empty() || a.concat.is_some() || !a.edge_pause.is_empty() {
        let context = match a.context[..] {
            [p, lo, hi] => (p, lo.min(hi), hi.max(lo)),
            [] => (0.0, 0.0, 0.0),
            _ => anyhow::bail!("--context takes P,min_s,max_s"),
        };
        let edge_pause = match a.edge_pause[..] {
            [p, max] => (p, max as usize),
            [] => (0.0, 0),
            _ => anyhow::bail!("--edge-pause takes P,max_frames"),
        };
        let gap = match a.gap[..] {
            [lo, hi] => (lo.min(hi), hi.max(lo)),
            _ => anyhow::bail!("--gap takes lo,hi"),
        };
        let range = |p: f32, lo: f32, hi: f32| (p, lo.min(hi) as usize, hi.max(lo) as usize);
        let gap_long = match a.gap_long[..] {
            [p1, lo1, hi1, p2, lo2, hi2] => [range(p1, lo1, hi1), range(p2, lo2, hi2)],
            [] => [(0.0, 0, 0); 2],
            _ => anyhow::bail!("--gap-long takes P1,lo1,hi1,P2,lo2,hi2"),
        };
        corpus.mixing = Some(Mixing { context, concat: a.concat.unwrap_or(0.0), gap, edge_pause, gap_long, breath: a.breath.clamp(0.0, 1.0) });
    } else if !a.gap_long.is_empty() || a.breath > 0.0 || !a.pause_blank.is_empty() {
        anyhow::bail!("--gap-long, --breath and --pause-blank act on the pauses --context, --concat and --edge-pause plan");
    }
    corpus.pause_blank = match a.pause_blank[..] {
        [w, m] => Some((w, m as usize)),
        [] => None,
        _ => anyhow::bail!("--pause-blank takes W,M"),
    };
    corpus.free_edges = a.free_edges.clone();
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
    Ok(corpus)
}

pub fn run(a: TrainArgs) -> Result<()> {
    std::fs::create_dir_all(&a.run)?;
    let corpus = open_corpus(&a)?;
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
    if let Some(seed) = a.seed {
        // A run from scratch starts from the seed's weights too.
        device.seed(mix(seed, Stream::Backend, usize::MAX));
    }
    let cfg = ModelConfig::new().with_d_model(a.d_model).with_n_inner(a.n_inner).with_n_outer(a.n_outer).with_d_ff(a.d_ff).with_dropout(a.dropout);
    cfg.save(a.run.join("config.json"))?;
    let mut model = cfg.init(&device);
    let ckpt = a.run.join("model.bpk");
    let step_file = a.run.join("step");
    let mut start_step = 0;
    if let Some(init) = &a.init {
        model = model.load_file(init);
    } else if a.resume && step_file.exists() {
        start_step = std::fs::read_to_string(&step_file)?.trim().parse().map_err(|e| anyhow::anyhow!("{}: {e}", step_file.display()))?;
        // Seeded, the model of the step's own save: model.bpk is renamed in before the step file.
        let file = if a.seed.is_some() { a.run.join(format!("ckpt-{start_step}.bpk")) } else { ckpt.clone() };
        anyhow::ensure!(file.exists(), "{} says step {start_step}, but {} is missing", step_file.display(), file.display());
        model = model.load_file(&file);
    } else if a.resume && ckpt.exists() {
        model = model.load_file(&ckpt);
    }
    let read_hours = || std::fs::read_to_string(a.run.join("hours")).ok().and_then(|s| s.trim().parse::<f64>().ok());
    let prior_hours = if start_step > 0 { read_hours().unwrap_or(0.0) } else { 0.0 };
    say(format!("params {:.2} M, start step {start_step}", model.num_params() as f64 / 1e6));
    let &[chunk, left] = &a.eval_chunk[..] else { anyhow::bail!("--eval-chunk takes CHUNK,LEFT") };
    let attn = (chunk, left);
    if let Some(out) = &a.score_out {
        return score(&model.valid(), &corpus, &norm, &valid_device(&device), out, attn);
    }
    if a.onset_only {
        let line = onsets(&model.valid(), &corpus, &norm, &valid_device(&device), a.onset_items, attn).ok_or_else(|| anyhow::anyhow!("no validation ayah follows its previous ayah"))?;
        say(line);
        return Ok(());
    }
    if !a.pause_stats.is_empty() {
        let (&[from, n], Some(seed)) = (&a.pause_stats[..], a.seed) else { anyhow::bail!("--pause-stats takes FROM,N and needs --seed") };
        say(pause_stats(&model.valid(), &corpus, &norm, &valid_device(&device), a.max_frames, seed, from, n, attn));
        return Ok(());
    }
    let mut optim = AdamWConfig::new().with_weight_decay(1e-2).with_grad_clipping(Some(GradientClippingConfig::Norm(5.0))).init();
    if a.seed.is_some() && start_step > 0 {
        let file = a.run.join(format!("optim-{start_step}.bpk"));
        anyhow::ensure!(file.exists(), "{} says step {start_step}, but {} is missing", step_file.display(), file.display());
        optim = optim.load(&file).map_err(|e| anyhow::anyhow!("{}: {e:?}", file.display()))?;
        say(format!("optimizer state from {}", file.display()));
    }
    let ctc = CTCLossConfig::new().with_zero_infinity(true).init();

    let (tx, rx) = std::sync::mpsc::sync_channel::<Batch>(6);
    std::thread::scope(|s| -> Result<()> {
        let corpus_ref = &corpus;
        let norm_ref = &norm;
        let max_frames = a.max_frames;
        let aug = !a.no_aug;
        let (light, seed) = (a.light_aug_steps, a.seed);
        s.spawn(move || {
            let mut loader = Loader::new(corpus_ref, max_frames, seed, start_step);
            let mixing = corpus_ref.mixing.is_some();
            let mut made = 0usize;
            while let Some((g, items, fresh)) = loader.next_items() {
                made += 1;
                if mixing && (fresh || made == 1) {
                    println!("epoch plan: {}", corpus_ref.describe(loader.plan().iter().flatten(), true));
                }
                if mixing && made <= 5 {
                    println!("batch {made}: {}", corpus_ref.describe(&items, false));
                }
                if tx.send(loader.build(g, &items, norm_ref, aug && g >= light)).is_err() {
                    return;
                }
            }
        });
        let mut masks = Rng(42 + start_step as u64);
        let started = Instant::now();
        let mut t0 = Instant::now();
        let (mut loss_acc, mut frames_acc, mut n_acc) = (0f64, 0usize, 0usize);
        let (mut delay_acc, mut heard_acc) = (0f64, [0usize; 2]);
        let own = a.delay_penalty > 0.0 || a.nonblank_bonus > 0.0 || corpus.mixing.is_some() || !a.free_edges.is_empty();
        let pause_w = corpus.pause_blank.map_or(0.0, |p| p.0);
        for step in start_step..a.steps {
            let batch = rx.recv()?;
            let mut seeded;
            let rng = match a.seed {
                Some(seed) => {
                    device.seed(mix(seed, Stream::Backend, step));
                    seeded = Rng(mix(seed, Stream::Mask, step));
                    &mut seeded
                }
                None => &mut masks,
            };
            let chunk = if step < a.full_context_steps { None } else { match rng.below(4) {
                0 | 1 if !a.stream_only => None,
                _ => Some((a.chunks[rng.below(a.chunks.len())], a.lefts[rng.below(a.lefts.len())])),
            } };
            let x = tensors(&batch, &device);
            let (lp, olens) = model.forward(x, &batch.lens, chunk);
            let (loss, loss_value, delay, heard) = if own {
                own_ctc(lp, &olens, &batch, a.delay_penalty, a.delay_window, a.nonblank_bonus, pause_w, &device)
            } else {
                let (loss, v) = burn_ctc(&ctc, lp, &olens, &batch.targets, &device);
                (loss, v, 0.0, [0, 0])
            };
            heard_acc.iter_mut().zip(heard).for_each(|(sum, h)| *sum += h);
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            let hours = prior_hours + started.elapsed().as_secs_f64() / 3600.0;
            let lr = lr_at(&a, step, hours);
            model = optim.step(lr, model, grads);
            loss_acc += loss_value;
            delay_acc += delay;
            frames_acc += batch.lens.iter().sum::<usize>();
            n_acc += 1;
            if (step + 1) % 25 == 0 {
                let dt = t0.elapsed().as_secs_f64();
                let emit = if a.delay_penalty > 0.0 || a.nonblank_bonus > 0.0 { format!(" emit {:+.2}", delay_acc / n_acc as f64) } else { String::new() };
                // The share of the frames --pause-blank asks to be blank where a unit was likelier than blank.
                let pause = if corpus.pause_blank.is_some() { format!(" pause {:.2}%", 100.0 * heard_acc[0] as f64 / heard_acc[1].max(1) as f64) } else { String::new() };
                say(format!("step {} loss {:.3}{emit}{pause} lr {:.2e} | {:.2} s/step, {:.0}x realtime", step + 1, loss_acc / n_acc as f64, lr, dt / n_acc as f64, frames_acc as f64 / 100.0 / dt));
                (delay_acc, heard_acc) = (0.0, [0, 0]);
                t0 = Instant::now();
                (loss_acc, frames_acc, n_acc) = (0.0, 0, 0);
            }
            let out_of_time = a.max_hours.is_some_and(|h| started.elapsed().as_secs_f64() > h * 3600.0);
            if (step + 1) % a.eval_every == 0 || step + 1 == a.steps || out_of_time {
                save(&a, &model, &optim, step + 1, prior_hours + started.elapsed().as_secs_f64() / 3600.0)?;
                if (step + 1) % 5000 == 0 {
                    std::fs::copy(&ckpt, a.run.join(format!("model-{}.bpk", step + 1)))?;
                }
                let valid = model.valid();
                let (per, sample) = evaluate(&valid, &corpus, &norm, &valid_device(&device), 120, Some((16, 4)));
                say(format!("eval step {} PER(streaming 640ms) {:.2}%\n{sample}", step + 1, per * 100.0));
                if let Some(line) = onsets(&valid, &corpus, &norm, &valid_device(&device), a.onset_items, (8, 8)) {
                    say(format!("eval step {} {line}", step + 1));
                }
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

/// The checkpoint of step `n`, each file written beside its place and renamed in, the step file last:
/// model.bpk, ckpt-n.bpk with --keep-ckpts, the hours, and for a seeded run ckpt-n.bpk and the AdamW
/// state optim-n.bpk, which a resume finds by the step file's number. A seeded run cut while saving,
/// or a Drive folder that lost its last uploads, resumes from one whole checkpoint or stops on the
/// missing file, never from a mix. The optimizer states of the last two saves are kept.
fn save(a: &TrainArgs, model: &Model, optim: &ModuleOptimizer, n: usize, hours: f64) -> Result<()> {
    let part = |name: &str| a.run.join(format!("{name}.part"));
    let err = |e: burn::store::RecordError| anyhow::anyhow!("{e:?}");
    model.clone().save_file(part("model.bpk")).map_err(err)?;
    let mut names = vec!["model.bpk".to_string()];
    if a.keep_ckpts || a.seed.is_some() {
        names.push(format!("ckpt-{n}.bpk"));
        std::fs::copy(part("model.bpk"), part(&names[1]))?;
    }
    if a.seed.is_some() {
        names.push(format!("optim-{n}.bpk"));
        optim.save(part(&names[2])).map_err(err)?;
    }
    std::fs::write(part("hours"), format!("{hours:.4}"))?;
    std::fs::write(part("step"), format!("{n}"))?;
    for name in names.iter().map(String::as_str).chain(["hours", "step"]) {
        std::fs::rename(part(name), a.run.join(name))?;
    }
    if a.seed.is_some() {
        prune(&a.run, "optim-")?;
        if !a.keep_ckpts {
            prune(&a.run, "ckpt-")?;
        }
    }
    Ok(())
}

/// Removes `<prefix><step>.bpk` files but those of the two latest steps.
fn prune(run: &std::path::Path, prefix: &str) -> Result<()> {
    let mut steps: Vec<usize> = std::fs::read_dir(run)?.flatten().filter_map(|e| e.file_name().to_str()?.strip_prefix(prefix)?.strip_suffix(".bpk")?.parse().ok()).collect();
    steps.sort_unstable();
    for m in steps.iter().rev().skip(2) {
        std::fs::remove_file(run.join(format!("{prefix}{m}.bpk")))?;
    }
    Ok(())
}

/// Burn's CTC loss: per-unit losses averaged over the batch, as PyTorch's mean reduction.
fn burn_ctc(ctc: &CTCLoss, lp: Tensor<3>, olens: &[usize], targets: &[Vec<u8>], device: &Device) -> (Tensor<1>, f64) {
    let b = targets.len();
    let maxl = targets.iter().map(|t| t.len()).max().unwrap();
    let mut tg = vec![0i64; b * maxl];
    for (i, t) in targets.iter().enumerate() {
        for (j, &u) in t.iter().enumerate() {
            tg[i * maxl + j] = u as i64;
        }
    }
    let tg = Tensor::<1, Int>::from_data(TensorData::new(tg, [b * maxl]), device).reshape([b, maxl]);
    let il = Tensor::<1, Int>::from_data(TensorData::new(olens.iter().map(|&l| l as i64).collect::<Vec<_>>(), [b]), device);
    let tl = Tensor::<1, Int>::from_data(TensorData::new(targets.iter().map(|t| t.len() as i64).collect::<Vec<_>>(), [b]), device);
    let loss = ctc.forward_with_reduction(lp.swap_dims(0, 1), tg, il, tl, Reduction::Mean);
    let v = loss.clone().into_scalar::<f32>() as f64;
    (loss, v)
}

/// CTC in plain Rust (`qv_model::ctc`) for what Burn's loss cannot express: the delay penalty, the
/// non-blank bonus, losses that start after an unlabelled prefix (`Batch::loss_from`), free edges
/// (`Batch::free`), free-edge items made of clips and synthetic pauses (`Batch::clips`) and a strict
/// item's pauses asked to be blank with weight `pause_w` (`Batch::blank`). Returns the surrogate loss
/// whose gradient is the CTC gradient, the loss per unit for the log (blank costs included), the
/// penalty's `emit`: the mean emission time relative to the aligned frames' centre in units of their
/// length (falls as spikes move earlier), and how many `Batch::blank` frames heard a unit likelier than
/// blank, of how many.
#[allow(clippy::too_many_arguments)]
pub(crate) fn own_ctc(lp: Tensor<3>, olens: &[usize], batch: &Batch, lambda: f64, window: f64, bonus: f32, pause_w: f32, device: &Device) -> (Tensor<1>, f64, f64, [usize; 2]) {
    use qv_model::ctc::Edges;
    use rayon::prelude::*;
    let [b, t, c] = lp.dims();
    let data: Vec<f32> = lp.clone().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let mut gamma = vec![0f32; b * t * c];
    let stats: Vec<Option<(f64, f64, [usize; 2])>> = gamma
        .par_chunks_mut(t * c)
        .enumerate()
        .map(|(i, g)| {
            let (n, tg) = (olens[i], &batch.targets[i]);
            let x = &data[i * t * c..(i * t + n) * c];
            let scale = 1.0 / (b * tg.len()) as f32;
            let (mut nll, mut emit, mut first) = (0.0, 0.0, 0);
            for clip in &batch.clips[i] {
                let (end, units) = (clip.frames.end.min(n), &tg[first..first + clip.units]);
                first += clip.units;
                let edges = Edges { from: clip.frames.start, free: batch.free[i] };
                let Some((a, e)) = align(&x[..end * c], end, c, units, lambda, window, bonus, scale, &mut g[..end * c], edges) else {
                    g.fill(0.0);
                    return None;
                };
                nll += a;
                emit += e * units.len() as f64 / tg.len() as f64;
            }
            // The frames no clip holds are pauses: blank.
            for f in (batch.loss_from[i]..n).filter(|f| !batch.clips[i].iter().any(|clip| clip.frames.contains(f))) {
                nll -= x[f * c] as f64;
                g[f * c] += scale;
            }
            // A strict item's pauses: blank beside its stretch, which still holds them.
            let mut heard = [0, 0];
            for f in batch.blank[i].iter().flat_map(|r| r.start..r.end.min(n)) {
                nll -= pause_w as f64 * x[f * c] as f64;
                g[f * c] += pause_w * scale;
                heard[0] += (x[f * c] < -std::f32::consts::LN_2) as usize;
                heard[1] += 1;
            }
            Some((nll / tg.len() as f64, emit, heard))
        })
        .collect();
    let ok = stats.iter().flatten().count().max(1) as f64;
    let plain = stats.iter().flatten().map(|s| s.0).sum::<f64>() / b as f64;
    let delay = stats.iter().flatten().map(|s| s.1).sum::<f64>() / ok;
    let heard = stats.iter().flatten().fold([0, 0], |a, s| [a[0] + s.2[0], a[1] + s.2[1]]);
    let g = Tensor::<1>::from_data(TensorData::new(gamma, [b * t * c]), device).reshape([b, t, c]);
    ((lp * g).sum().neg(), plain, delay, heard)
}

/// How often `model` (streaming with `attn`; 8/8 is `qv listen`'s) hears a unit where the loss asks for
/// blank, over `n` training batches of `seed` from batch `from`: the share of the `Batch::blank` frames (and a
/// free-edge item's pauses) where P(non-blank) is over 0.5, in items with a breath and without, in the last
/// 12 frames (0.48 s) before a clip, earlier before one and after the utterance; the mean P(non-blank) there,
/// and the items with any such frame; beside the share of items with a gap of 1.6 s or more and with a
/// breath, and the blank frames per item.
#[allow(clippy::too_many_arguments)]
pub fn pause_stats(model: &Model, corpus: &Corpus, norm: &(Vec<f32>, Vec<f32>), device: &Device, max_frames: usize, seed: u64, from: usize, n: usize, attn: (usize, usize)) -> String {
    // Items, with a gap of 1.6 s or more, with a breath, with blank frames, with one heard; the sum of P(non-blank);
    // [blank frames, heard] in items without and with a breath, and in the last 12 frames before a clip, earlier
    // before one, after the utterance.
    let (mut items, mut long, mut breathed, mut paused, mut heard, mut mean) = (0usize, 0usize, 0usize, 0usize, 0usize, 0f64);
    let mut frames = [[0usize; 2]; 5];
    let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<Item>, Batch)>(3);
    std::thread::scope(|s| {
        s.spawn(move || {
            let mut loader = Loader::new(corpus, max_frames, Some(seed), from);
            for _ in 0..n {
                let Some((g, plan, _)) = loader.next_items() else { return };
                let batch = loader.build(g, &plan, norm, true);
                if tx.send((plan, batch)).is_err() {
                    return;
                }
            }
        });
        for (plan, b) in rx {
            let (lp, olens) = model.forward(tensors(&b, device), &b.lens, Some(attn));
            let [_, t, c] = lp.dims();
            let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            for (i, it) in plan.iter().enumerate() {
                let k = (b.breaths[i] > 0) as usize;
                (items, long, breathed) = (items + 1, long + (it.gap >= 160) as usize, breathed + k);
                let m = olens[i];
                // (frame, where): 2 = the last 12 frames before a clip, 3 = earlier before one, 4 = after the utterance.
                let mut at: Vec<(usize, usize)> = Vec::new();
                for r in &b.blank[i] {
                    let after = r.end >= m;
                    at.extend((r.start..r.end.min(m)).map(|f| (f, if after { 4 } else if f + 12 >= r.end { 2 } else { 3 })));
                }
                if b.free[i] {
                    at.extend((b.loss_from[i]..m).filter(|f| !b.clips[i].iter().any(|cl| cl.frames.contains(f))).map(|f| (f, 3)));
                }
                let mut any = false;
                for &(f, w) in &at {
                    let blank = data[(i * t + f) * c];
                    let hit = (blank < -std::f32::consts::LN_2) as usize;
                    for j in [k, w] {
                        frames[j][0] += 1;
                        frames[j][1] += hit;
                    }
                    mean += 1.0 - (blank as f64).exp();
                    any |= hit > 0;
                }
                (paused, heard) = (paused + !at.is_empty() as usize, heard + any as usize);
            }
        }
    });
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    let share = |r: [usize; 2]| format!("{:.2}% of {}", pct(r[1], r[0]), r[0]);
    let all = [frames[0][0] + frames[1][0], frames[0][1] + frames[1][1]];
    format!(
        "pause stats, seed {seed}, batches {from}..{}, streaming {}/{}: {items} items, {:.1}% with a gap of 1.6 s or more, {:.1}% with a breath, {:.1} blank frames per item | P(non-blank) > 0.5 on {} blank frames (items with a breath {}, without {}; the last 0.48 s before a clip {}, earlier {}, after the utterance {}), mean P(non-blank) {:.2}%, in {:.1}% of the {paused} items with blank frames",
        from + n,
        attn.0,
        attn.1,
        pct(long, items),
        pct(breathed, items),
        all[0] as f64 / items.max(1) as f64,
        share(all),
        share(frames[1]),
        share(frames[0]),
        share(frames[2]),
        share(frames[3]),
        share(frames[4]),
        100.0 * mean / all[0].max(1) as f64,
        pct(heard, paused),
    )
}

/// One stretch of an item, frames `edges.from..t` of `x`, aligned to `units`: adds its occupancies
/// (penalty or bonus included) to `g` and returns its CTC loss without them and the stretch's `emit`.
#[allow(clippy::too_many_arguments)]
fn align(x: &[f32], t: usize, c: usize, units: &[u8], lambda: f64, window: f64, bonus: f32, scale: f32, g: &mut [f32], edges: qv_model::ctc::Edges) -> Option<(f64, f64)> {
    use qv_model::ctc::{occupancies, occupancies_bounded, viterbi_onsets};
    if lambda == 0.0 && bonus == 0.0 {
        return Some((occupancies(x, t, c, units, 0.0, scale, Some(g), edges)?, 0.0));
    }
    let plain = occupancies(x, t, c, units, 0.0, 0.0, None, edges)?;
    let aligned = t - edges.from;
    if lambda == 0.0 {
        // Non-blank bonus only; `emit` is then the expected share of non-blank frames.
        let boosted: Vec<f32> = x.iter().enumerate().map(|(k, v)| if k % c == 0 { *v } else { v + bonus }).collect();
        occupancies(&boosted, t, c, units, 0.0, scale, Some(&mut *g), edges)?;
        let nonblank = g[edges.from * c..t * c].chunks(c).map(|r| r[1..].iter().sum::<f32>()).sum::<f32>() / scale / aligned as f32;
        return Some((plain, nonblank as f64));
    }
    if window > 0.0 {
        // Bounded: `emit` is the mean advance (frames) the penalty is asking for.
        let onsets: Vec<usize> = viterbi_onsets(&x[edges.from * c..], aligned, c, units)?.into_iter().map(|f| f + edges.from).collect();
        let pen = occupancies_bounded(x, t, c, units, &onsets, lambda, window, scale, Some(g), edges)?;
        return Some((plain, (pen - plain) / (lambda * units.len() as f64)));
    }
    let pen = occupancies(x, t, c, units, lambda, scale, Some(g), edges)?;
    Some((plain, (pen - plain) / (lambda * units.len() as f64 * aligned as f64)))
}

fn score(model: &Model, corpus: &Corpus, norm: &(Vec<f32>, Vec<f32>), device: &Device, out: &std::path::Path, attn: (usize, usize)) -> Result<()> {
    let mut keys: Vec<(usize, usize)> = corpus.train.iter().chain(&corpus.valid).copied().collect();
    keys.sort_by_key(|&k| corpus.frames(k));
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut batch: Vec<(usize, usize)> = Vec::new();
    let mut done = 0usize;
    let mut flush = |batch: &mut Vec<(usize, usize)>| -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let b = corpus.make_batch(&batch.iter().map(|&k| Item::plain(k)).collect::<Vec<_>>(), norm, None);
        let (lp, olens) = model.forward(tensors(&b, device), &b.lens, Some(attn));
        let [_, t, c] = lp.dims();
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for (i, &(s, u)) in batch.iter().enumerate() {
            let x = &data[i * t * c..(i * t + olens[i]) * c];
            let tg = &b.targets[i];
            let loss = qv_model::ctc::occupancies(x, olens[i], c, tg, 0.0, 0.0, None, Default::default()).map_or(99.0, |l| l / tg.len() as f64);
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
    let model = cfg.init(&dev).load_file(checkpoint);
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
    let b = corpus.make_batch(&[Item::plain(corpus.valid[0])], &norm, None);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Clip;
    use burn::tensor::activation::log_softmax;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        a: TrainArgs,
    }

    /// Every new knob defaults to the runs before it; enroll's argv and run E's still parse.
    #[test]
    fn new_flags_default_off() {
        let a = Cli::parse_from(["train"]).a;
        assert_eq!((a.mic_noise.as_slice(), a.tempo_keep, a.tempo_keep_words, a.vtlp_inband, a.seed), (&[0.0, 0.0, 0.0][..], 0.0, 0, false, None));
        let enroll = "train --run r --feats a,a,b --valid-reciters enroll-hold --init m.bpk --steps 100 --warmup 10 --lr 1e-4 --max-frames 7000 --eval-every 25 --keep-ckpts --stream-only --chunks 8 --lefts 8 --level-match";
        assert!(Cli::try_parse_from(enroll.split(' ')).is_ok());
        let paused = Cli::try_parse_from(enroll.split(' ').chain(crate::enroll::RUN_F_PAUSES)).unwrap().a;
        assert_eq!((paused.breath, paused.pause_blank.as_slice(), paused.edge_pause.as_slice()), (0.5, &[1.0, 4.0][..], &[0.5, 300.0][..]));
        let e = "train --run r --resume --seed 5 --feats a,a,b,c --valid-reciters tlogdev,k,m --lr 3e-4 --warmup 300 --steps 3600 --max-hours 3.4 --max-frames 32000 --eval-every 300 --keep-ckpts --onset-items 1000 --stream-only --chunks 8 --lefts 8 --level-match --room-aug 0.5 --noise-snr 0,30 --mumble 0.15 --vtlp-inband --mic-noise 0.5,5,20 --tempo 0.8,2.0 --tempo-keep 0.3 --tempo-keep-words 5 --context 0.4,2,6 --concat 0.15 --gap 20,160 --edge-pause 0.5,100 --scores pace.tsv --max-unit-loss 4.5";
        let e = Cli::try_parse_from(e.split(' ')).unwrap().a;
        assert_eq!((e.mic_noise.as_slice(), e.tempo_keep, e.tempo_keep_words, e.vtlp_inband, e.seed), (&[0.5, 5.0, 20.0][..], 0.3, 5, true, Some(5)));
        assert!(a.gap_long.is_empty() && a.breath == 0.0 && a.pause_blank.is_empty() && a.pause_stats.is_empty() && a.eval_chunk == [8, 8]);
        let f = "train --run r --init e.bpk --seed 6 --steps 3000 --lr 1.5e-4 --warmup 200 --context 0.4,2,6 --concat 0.15 --gap 20,160 --gap-long 0.3,160,400,0.1,400,800 --edge-pause 0.5,300 --breath 0.5 --pause-blank 1.0,4 --pause-stats 1000,200";
        let f = Cli::try_parse_from(f.split(' ')).unwrap().a;
        assert_eq!((f.gap_long.as_slice(), f.breath, f.pause_blank.as_slice(), f.pause_stats.as_slice()), (&[0.3, 160.0, 400.0, 0.1, 400.0, 800.0][..], 0.5, &[1.0, 4.0][..], &[1000, 200][..]));
    }

    /// Without --anneal-hours the rate is a function of the step alone, down to 2% of the peak at
    /// --steps; with it, run D's logged rates.
    #[test]
    fn lr_anneals_by_step() {
        let e = Cli::parse_from("train --lr 3e-4 --warmup 300 --steps 3600".split(' ')).a;
        for step in [0, 150, 299, 300, 1950, 3599, 3600] {
            assert_eq!(lr_at(&e, step, 0.0), lr_at(&e, step, 99.0));
        }
        assert!((lr_at(&e, 3600, 0.0) - 6e-6).abs() < 1e-15);
        let p = 1650.0 / 3300.0;
        assert_eq!(lr_at(&e, 1950, 0.0), 3e-4 * (0.02 + 0.98 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())));
        // Run D's log: "step 25 ... lr 1.50e-5", "step 2000 ... lr 1.65e-4" (hours 1.3048 at its checkpoint).
        let d = Cli::parse_from("train --lr 3e-4 --warmup 500 --steps 100000 --anneal-hours 2.75".split(' ')).a;
        assert_eq!((format!("{:.2e}", lr_at(&d, 24, 0.0)), format!("{:.2e}", lr_at(&d, 1999, 1.3042))), ("1.50e-5".into(), "1.65e-4".into()));
    }

    /// The cheapest alignment's deletions and insertions are as before; a first unit read as another is
    /// a substitution, not a deletion.
    #[test]
    fn alignment_ops_count_first_unit_substitutions() {
        let r = [1u8, 2, 3];
        assert_eq!(alignment_ops(&r, &[1, 2, 3]), (0, 0, false, false));
        assert_eq!(alignment_ops(&r, &[2, 3]), (1, 0, true, false));
        assert_eq!(alignment_ops(&r, &[1, 9, 2, 3]), (0, 1, false, false));
        assert_eq!(alignment_ops(&r, &[9, 2, 3]), (0, 0, false, true));
        assert_eq!(alignment_ops(&r, &[9, 8, 2, 3]), (0, 1, false, true));
        assert_eq!(alignment_ops(&r, &[1, 2]), (1, 0, false, false));
        assert_eq!(alignment_ops(&r, &[]), (3, 0, true, false));
    }

    /// A seeded run cut after two steps and resumed from model.bpk and optim.bpk ends with the weights
    /// of four steps straight; without the optimizer state it does not.
    #[test]
    fn seeded_resume_continues_the_optimizer() {
        let device = Device::enumerate(DeviceType::Flex)[0].clone().autodiff();
        let cfg = ModelConfig::new().with_d_model(32).with_d_ff(64).with_n_inner(1).with_n_outer(1).with_sub_channels(8).with_dropout(0.1);
        let dir = std::env::temp_dir().join(format!("qv-resume-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |name: &str| dir.join(name);
        cfg.init(&device).save_file(at("init.bpk")).unwrap();
        let x: Vec<f32> = (0..2 * 64 * 80).map(|i| ((i * 7919) % 23) as f32 / 10.0 - 1.0).collect();
        let (lens, targets) = ([64, 50], vec![vec![3u8, 5, 7], vec![9, 2]]);
        let ctc = CTCLossConfig::new().with_zero_infinity(true).init();
        let steps = |mut model: Model, optim: &mut ModuleOptimizer, run: std::ops::Range<usize>| {
            for step in run {
                device.seed(mix(5, Stream::Backend, step));
                let xt = Tensor::<1>::from_data(TensorData::new(x.clone(), [x.len()]), &device).reshape([2, 64, 80]);
                let (lp, olens) = model.forward(xt, &lens, Some((8, 8)));
                let (loss, _) = burn_ctc(&ctc, lp, &olens, &targets, &device);
                let grads = GradientsParams::from_grads(loss.backward(), &model);
                model = optim.step(1e-3, model, grads);
            }
            model
        };
        let adamw = || AdamWConfig::new().with_weight_decay(1e-2).with_grad_clipping(Some(GradientClippingConfig::Norm(5.0))).init();
        let out = |m: Model| {
            let dev = valid_device(&device);
            let xt = Tensor::<1>::from_data(TensorData::new(x.clone(), [x.len()]), &dev).reshape([2, 64, 80]);
            m.valid().forward(xt, &lens, Some((8, 8))).0.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
        };
        let straight = out(steps(cfg.init(&device).load_file(at("init.bpk")), &mut adamw(), 0..4));
        let mut first = adamw();
        steps(cfg.init(&device).load_file(at("init.bpk")), &mut first, 0..2).save_file(at("model.bpk")).unwrap();
        first.save(at("optim.bpk")).unwrap();
        let resumed = out(steps(cfg.init(&device).load_file(at("model.bpk")), &mut adamw().load(at("optim.bpk")).unwrap(), 2..4));
        let fresh = out(steps(cfg.init(&device).load_file(at("model.bpk")), &mut adamw(), 2..4));
        std::fs::remove_dir_all(&dir).unwrap();
        let worst = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        assert!(straight == resumed, "resumed differs by {}", worst(&straight, &resumed));
        assert!(worst(&straight, &fresh) > 1e-4, "a fresh optimizer gave the same weights");
    }

    /// The weight of `Batch::blank` frames in these tests.
    const PAUSE_W: f32 = 1.5;

    /// Loss value and gradient with respect to the logits, through Burn's CTC or our own (`Batch::blank`
    /// weighted `PAUSE_W`).
    fn ctc_of(own: bool, z: &[f32], [b, t, c]: [usize; 3], olens: &[usize], batch: &Batch, device: &Device) -> (f64, Vec<f32>) {
        let zt = Tensor::<1>::from_data(TensorData::new(z.to_vec(), [z.len()]), device).require_grad();
        let lp = log_softmax(zt.clone().reshape([b, t, c]), 2);
        let (loss, v) = if own {
            let (loss, v, ..) = own_ctc(lp, olens, batch, 0.0, 0.0, 0.0, PAUSE_W, device);
            (loss, v)
        } else {
            burn_ctc(&CTCLossConfig::new().with_zero_infinity(true).init(), lp, olens, &batch.targets, device)
        };
        let g = loss.backward();
        (v, zt.grad(&g).unwrap().into_data().convert::<f32>().try_to_vec::<f32>().unwrap())
    }

    /// Without a prefix or free edges our CTC is Burn's: the switch to it (any --context, --concat,
    /// --edge-pause or --free-edges) changes neither the loss scale nor the gradient.
    #[test]
    fn own_ctc_is_burn_ctc() {
        let device = Device::enumerate(DeviceType::Flex)[0].clone().autodiff();
        let dims = [3, 24, 36];
        let z: Vec<f32> = (0..dims.iter().product::<usize>()).map(|i| ((i * 7919) % 13) as f32 / 5.0 - 1.0).collect();
        let targets = vec![vec![3u8, 5, 7], vec![9, 9, 2, 4], vec![1]];
        let olens = [24, 20, 15];
        let clips = olens.iter().zip(&targets).map(|(&n, tg)| vec![Clip { frames: 0..n, units: tg.len() }]).collect();
        let batch = Batch { feats: vec![], b: 3, t: 24, lens: vec![], targets, loss_from: vec![0; 3], free: vec![false; 3], clips, blank: vec![vec![]; 3], breaths: vec![0; 3] };
        let (own, g_own) = ctc_of(true, &z, dims, &olens, &batch, &device);
        let (burn, g_burn) = ctc_of(false, &z, dims, &olens, &batch, &device);
        assert!((own - burn).abs() < 1e-4, "loss {own} vs {burn}");
        let worst = g_own.iter().zip(&g_burn).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-4, "gradient differs by {worst}");
    }

    /// A free-edge item's clips are aligned with free edges and its synthetic pauses to blank: the
    /// loss is the clips' free-edge CTC plus the pauses' blank cost, with its gradient, so a unit in a
    /// pause is pushed down (by its probability) as under strict CTC, and an unlabelled tail is not.
    #[test]
    fn free_items_keep_pauses_blank() {
        use qv_model::ctc::{Edges, occupancies};
        let device = Device::enumerate(DeviceType::Flex)[0].clone().autodiff();
        let (t, c) = (30, 6);
        let z: Vec<f32> = (0..2 * t * c).map(|i| ((i * 7919) % 13) as f32 / 5.0 - 1.0).collect();
        let clip = |frames: std::ops::Range<usize>, units| Clip { frames, units };
        // Item 0: a tail (frames 0..3), a gap (3..8), a clip (8..24), a post pause (24..30).
        // Item 1: a whole pair: pre pause (0..2), clip (2..12), gap (12..16), clip (16..28), post (28..30).
        let targets = vec![vec![1u8, 2, 3], vec![4, 5, 1, 2]];
        let clips = vec![vec![clip(8..24, 3)], vec![clip(2..12, 2), clip(16..28, 2)]];
        let batch = Batch { feats: vec![], b: 2, t, lens: vec![], targets: targets.clone(), loss_from: vec![3, 0], free: vec![true; 2], clips: clips.clone(), blank: vec![vec![]; 2], breaths: vec![0; 2] };
        let (v, g) = ctc_of(true, &z, [2, t, c], &[t, t], &batch, &device);
        let lp: Vec<f32> = z.chunks(c).flat_map(|r| {
            let n = r.iter().map(|v| v.exp()).sum::<f32>().ln();
            r.iter().map(move |v| v - n).collect::<Vec<_>>()
        }).collect();
        let mut want = 0.0;
        for i in 0..2 {
            let x = &lp[i * t * c..(i + 1) * t * c];
            let mut first = 0;
            let mut nll = 0.0;
            for cl in &clips[i] {
                nll += occupancies(&x[..cl.frames.end * c], cl.frames.end, c, &targets[i][first..first + cl.units], 0.0, 0.0, None, Edges { from: cl.frames.start, free: true }).unwrap();
                first += cl.units;
            }
            nll -= (batch.loss_from[i]..t).filter(|f| !clips[i].iter().any(|cl| cl.frames.contains(f))).map(|f| x[f * c] as f64).sum::<f64>();
            want += nll / targets[i].len() as f64 / 2.0;
        }
        assert!((v - want).abs() < 1e-4, "loss {v} vs {want}");
        let softmax = |k: usize| lp[k].exp();
        for f in 0..t {
            // Units in item 0's gap and post pause and item 1's three pauses: d loss / dz = p / (b · units).
            for (i, pause) in [(0, (3..8).contains(&f) || f >= 24), (1, f < 2 || (12..16).contains(&f) || f >= 28)] {
                let k = (i * t + f) * c + 3;
                if pause {
                    let want = softmax(k) / 2.0 / targets[i].len() as f32;
                    assert!((g[k] - want).abs() < 1e-5, "item {i} frame {f}: {} vs {want}", g[k]);
                }
            }
            if f < 3 {
                assert!(g[f * c..(f + 1) * c].iter().all(|&v| v == 0.0), "the tail carries no loss");
            }
        }
        // The gradient is the loss's: central differences on every logit.
        for k in (0..2 * t * c).step_by(7) {
            let at = |d: f32| {
                let mut y = z.clone();
                y[k] += d;
                ctc_of(true, &y, [2, t, c], &[t, t], &batch, &device).0
            };
            let num = (at(1e-2) - at(-1e-2)) / 2e-2;
            assert!((num - g[k] as f64).abs() < 1e-3, "logit {k}: numeric {num} vs {}", g[k]);
        }
    }

    /// A strict item keeps its one CTC stretch from `loss_from`, and each frame of `Batch::blank` adds W times
    /// its blank cost: the loss is the stretch's CTC plus W·(-log p_blank) over the ranges, per unit and
    /// item, with its gradient; without ranges it is the stretch's CTC alone. A frame counts as heard where
    /// blank is under one half.
    #[test]
    fn strict_pauses_add_weighted_blank() {
        use qv_model::ctc::{Edges, occupancies};
        let device = Device::enumerate(DeviceType::Flex)[0].clone().autodiff();
        let (t, c) = (30, 6);
        // Blank likelier than not on every third frame.
        let z: Vec<f32> = (0..2 * t * c).map(|i| ((i * 7919) % 13) as f32 / 5.0 - 1.0 + if i % c == 0 && (i / c) % 3 == 0 { 3.0 } else { 0.0 }).collect();
        // Item 0: a tail (frames 0..3), then a stretch 3..30 whose pauses own 3..7 and 25..30. Item 1: a
        // stretch 0..30 with pauses at 0..2, 13..16 and 27..30.
        let targets = vec![vec![1u8, 2, 3], vec![4, 5, 1, 2]];
        let blank = vec![vec![3..7, 25..30], vec![0..2, 13..16, 27..30]];
        let batch = |blank: Vec<Vec<std::ops::Range<usize>>>| Batch {
            feats: vec![],
            b: 2,
            t,
            lens: vec![],
            targets: targets.clone(),
            loss_from: vec![3, 0],
            free: vec![false; 2],
            clips: vec![vec![Clip { frames: 3..t, units: 3 }], vec![Clip { frames: 0..t, units: 4 }]],
            blank,
            breaths: vec![0; 2],
        };
        let lp: Vec<f32> = z.chunks(c).flat_map(|r| {
            let n = r.iter().map(|v| v.exp()).sum::<f32>().ln();
            r.iter().map(move |v| v - n).collect::<Vec<_>>()
        }).collect();
        let (mut want, mut stretch) = (0.0, 0.0);
        for i in 0..2 {
            let x = &lp[i * t * c..(i + 1) * t * c];
            let ctc = occupancies(x, t, c, &targets[i], 0.0, 0.0, None, Edges { from: [3, 0][i], free: false }).unwrap() / targets[i].len() as f64 / 2.0;
            let cost = -blank[i].iter().flat_map(|r| r.clone()).map(|f| x[f * c] as f64).sum::<f64>() / targets[i].len() as f64 / 2.0;
            (want, stretch) = (want + ctc + PAUSE_W as f64 * cost, stretch + ctc);
        }
        let with = batch(blank.clone());
        let (v, g) = ctc_of(true, &z, [2, t, c], &[t, t], &with, &device);
        assert!((v - want).abs() < 1e-4, "loss {v} vs {want}");
        let (plain, _) = ctc_of(true, &z, [2, t, c], &[t, t], &batch(vec![vec![]; 2]), &device);
        assert!((plain - stretch).abs() < 1e-4 && want > stretch + 0.1, "without ranges {plain} vs {stretch}");
        for k in (0..2 * t * c).step_by(7) {
            let at = |d: f32| {
                let mut y = z.clone();
                y[k] += d;
                ctc_of(true, &y, [2, t, c], &[t, t], &with, &device).0
            };
            let num = (at(1e-2) - at(-1e-2)) / 2e-2;
            assert!((num - g[k] as f64).abs() < 1e-3, "logit {k}: numeric {num} vs {}", g[k]);
        }
        let zt = Tensor::<1>::from_data(TensorData::new(z.clone(), [z.len()]), &device);
        let (.., heard) = own_ctc(log_softmax(zt.reshape([2, t, c]), 2), &[t, t], &with, 0.0, 0.0, 0.0, PAUSE_W, &device);
        let frames: Vec<(usize, usize)> = (0..2).flat_map(|i| blank[i].iter().flat_map(|r| r.clone()).map(move |f| (i, f))).collect();
        let unit = frames.iter().filter(|&&(i, f)| lp[(i * t + f) * c] < -std::f32::consts::LN_2).count();
        assert!(heard == [unit, frames.len()] && unit > 0 && unit < frames.len(), "{heard:?} vs {unit} of {}", frames.len());
    }
}
