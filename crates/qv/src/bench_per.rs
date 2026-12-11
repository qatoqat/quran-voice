//! `qv bench-per`: the precision gate's model metrics, dev PER (`qv train --score-out`'s, with its head: utterances
//! at most 30% wrong) and first units deleted after a 0.8 s pause (`qv train --onset-only`'s), from posteriors made as
//! the latency arms make them: the listener's chunked steps at QV_CHUNK (`Listener::run`) and the sliding-end proxy at
//! every lookahead R (`latency_phase::sliding`), on the same utterances; with QV_BENCH_HYBRID at chunk 8, the
//! exploratory H4 arm (`bench_feed::hybrid`) too; with QV_BENCH_NN, that qv-nn model's posteriors.
use crate::data::{Corpus, Item, ONSET_PAUSE};
use crate::infer::{CLASSES, Listener};
use crate::latency_replay::Row;
use crate::train::{TrainArgs, alignment_ops, edit_distance, greedy, open_corpus};
use anyhow::Result;
use clap::Parser;
use qv_audio::fbank::N_MELS;
use rayon::prelude::*;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct PerArgs {
    #[arg(long)]
    run: PathBuf,
    #[arg(long, default_value = "data/ref.json")]
    reference: PathBuf,
    /// Dev shards for the PER, every utterance level-matched as `qv train --level-match --score-out` scores them.
    #[arg(long, default_value = "data/feats-c/dev,data/feats-tlog-dev50")]
    dev: PathBuf,
    /// Every n-th dev utterance (0: no PER).
    #[arg(long, default_value_t = 1)]
    every: usize,
    /// `qv train` flags (with --feats and --valid-reciters) whose corpus makes the onset items; empty: no onsets.
    #[arg(long, allow_hyphen_values = true, default_value = "")]
    onset: String,
    #[arg(long, default_value_t = 1000)]
    onset_items: usize,
    /// Skip the sliding-end variants (the block's and QV_BENCH_NN's only).
    #[arg(long)]
    no_sliding: bool,
}

/// --no-sliding, set once by `run`.
static NO_SLIDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn sliding() -> bool {
    !NO_SLIDING.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(clap::Parser)]
struct Flags {
    #[command(flatten)]
    t: TrainArgs,
}

/// The arm's posteriors over normalized features `x`: the chunked steps first, then lookahead 0..chunk.
fn variants(l: &Listener, norm: &(Vec<f32>, Vec<f32>), x: &[f32]) -> Vec<Vec<Row>> {
    let raw: Vec<f32> = x.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| v * norm.1[i] + norm.0[i])).collect();
    let block = l.run(&raw).logp;
    let mut out = vec![block.clone()];
    for grid in if sliding() { crate::latency_phase::sliding(l, &raw, 1) } else { vec![] } {
        let mut v = block.clone();
        let n = grid.len().min(v.len());
        v[..n].copy_from_slice(&grid[..n]);
        out.push(v);
    }
    if let Some(m) = crate::bench_feed::nn_model() {
        let v = m.posteriors(&qv_nn::Cx::serial(), &raw);
        assert_eq!(v.len(), block.len(), "QV_BENCH_NN frames");
        out.push(v);
    }
    if hybrid(l) {
        let mut v = block.clone();
        crate::bench_feed::hybrid(&raw, &mut v, l.chunk);
        out.push(v);
    }
    out
}

/// QV_BENCH_HYBRID (and chunk 8): the exploratory H4 arm too.
fn hybrid(l: &Listener) -> bool {
    l.chunk == 8 && std::env::var("QV_BENCH_HYBRID").is_ok_and(|v| !v.is_empty())
}

fn flat(rows: &[Row]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

fn names(chunk: usize, hybrid: bool) -> Vec<String> {
    let h = hybrid.then(|| "H4 hybrid (c8 blocks, c4 sliding R=3 after pauses)".to_string());
    let nn = crate::bench_feed::nn_model().map(|m| format!("QV_BENCH_NN banded R={}", m.r));
    let slid = if sliding() { chunk } else { 0 };
    std::iter::once(format!("c{chunk} block")).chain((0..slid).map(|r| format!("c{chunk} sliding R={r}"))).chain(nn).chain(h).collect()
}

/// Errors, units and whether the utterance is at most 30% wrong, per variant.
fn per(l: &Listener, corpus: &Corpus, norm: &(Vec<f32>, Vec<f32>), every: usize) -> Vec<[usize; 4]> {
    let mut keys: Vec<(usize, usize)> = corpus.train.iter().chain(&corpus.valid).copied().collect();
    keys.sort_by_key(|&k| corpus.frames(k));
    let keys: Vec<_> = keys.into_iter().step_by(every.max(1)).collect();
    let each: Vec<Vec<[usize; 4]>> = keys
        .par_iter()
        .map(|&k| {
            let b = corpus.make_batch(&[Item::plain(k)], norm, None);
            let tg = &b.targets[0];
            variants(l, norm, &b.feats[..b.lens[0] * N_MELS])
                .iter()
                .map(|v| {
                    let e = edit_distance(&greedy(&flat(v), v.len(), CLASSES), tg);
                    [e, tg.len(), usize::from(e as f64 / tg.len().max(1) as f64 <= 0.30), 1]
                })
                .collect()
        })
        .collect();
    sum(&each)
}

fn sum(each: &[Vec<[usize; 4]>]) -> Vec<[usize; 4]> {
    let mut t = vec![[0usize; 4]; each.first().map_or(0, Vec::len)];
    for e in each {
        t.iter_mut().zip(e).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x += y));
    }
    t
}

/// Per variant and reciter group: [onsets, first unit deleted, deletions, insertions].
fn onsets(l: &Listener, corpus: &Corpus, norm: &(Vec<f32>, Vec<f32>), limit: usize) -> Vec<Vec<(String, [usize; 4])>> {
    let items = corpus.onset_items(limit, ONSET_PAUSE);
    let each: Vec<(String, Vec<[usize; 4]>)> = items
        .par_iter()
        .map(|it| {
            let b = corpus.make_batch(std::slice::from_ref(it), norm, None);
            let reciter = corpus.shards[it.key.0].index[it.key.1].reciter.as_str();
            let who = if reciter.len() == 36 { "learners" } else { reciter.split('_').next().unwrap_or(reciter) };
            let rows = variants(l, norm, &b.feats[..b.lens[0] * N_MELS]);
            let got = rows
                .iter()
                .map(|v| {
                    let from = b.loss_from[0].min(v.len());
                    let hyp = greedy(&flat(&v[from..]), v.len() - from, CLASSES);
                    let (del, ins, first, _) = alignment_ops(&b.targets[0], &hyp);
                    [1, usize::from(first), del, ins]
                })
                .collect();
            (who.to_string(), got)
        })
        .collect();
    let n = each.first().map_or(0, |e| e.1.len());
    (0..n)
        .map(|k| {
            let mut t: Vec<(String, [usize; 4])> = Vec::new();
            for (who, got) in &each {
                let i = t.iter().position(|r| &r.0 == who).unwrap_or_else(|| {
                    t.push((who.clone(), [0; 4]));
                    t.len() - 1
                });
                t[i].1.iter_mut().zip(got[k]).for_each(|(a, b)| *a += b);
            }
            t.sort_by_key(|r| (r.0 == "learners", std::cmp::Reverse(r.1[0])));
            t
        })
        .collect()
}

fn pct(a: usize, b: usize) -> f64 {
    100.0 * a as f64 / b.max(1) as f64
}

pub fn run(a: PerArgs) -> Result<()> {
    NO_SLIDING.store(a.no_sliding, std::sync::atomic::Ordering::Relaxed);
    let l = Listener::load(&a.run, None)?;
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(a.run.join("norm.json"))?)?;
    let r = qv_text::reference::Reference::load(&a.reference)?;
    let names = names(l.chunk, hybrid(&l));
    if a.every > 0 {
        let mut dev = Corpus::open(&a.dev, &["none".to_string()], &r)?;
        dev.level_match = true;
        for (name, t) in names.iter().zip(per(&l, &dev, &norm, a.every)) {
            println!("dev PER {name}: {:.2}% | head {:.1}% | {} utterances, {} units", pct(t[0], t[1]), pct(t[2], t[3]), t[3], t[1]);
        }
    }
    if !a.onset.is_empty() {
        let f = Flags::try_parse_from(std::iter::once("train").chain(a.onset.split_whitespace()))?;
        let corpus = open_corpus(&f.t)?;
        for (name, t) in names.iter().zip(onsets(&l, &corpus, &norm, a.onset_items)) {
            let head = t.iter().filter(|r| r.0 != "learners").fold([0; 4], |mut s, r| {
                s.iter_mut().zip(r.1).for_each(|(a, b)| *a += b);
                s
            });
            let each: Vec<String> = t.iter().map(|(w, r)| format!("{w} {:.1}% of {}", pct(r[1], r[0]), r[0])).collect();
            println!("onsets {name}: 0.8 s pause first units deleted {:.1}% of {}, del:ins {:.2} ({})", pct(head[1], head[0]), head[0], head[2] as f64 / head[3].max(1) as f64, each.join(", "));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn variants_are_named_block_then_each_lookahead() {
        assert_eq!(super::names(4, false), ["c4 block", "c4 sliding R=0", "c4 sliding R=1", "c4 sliding R=2", "c4 sliding R=3"]);
        assert_eq!(super::names(8, true).len(), 10);
        assert_eq!(super::sum(&[vec![[1, 2, 3, 4]], vec![[1, 1, 1, 1]]]), vec![[2, 3, 4, 5]]);
    }
}
