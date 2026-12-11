//! The host loader's rate: nn-train's producer threads making X6 batches as fast as they can, for each
//! producer count, nothing consuming them but a checksum.
use crate::cmds::{data_args, norm, x6_corpus};
use anyhow::{Context, Result};
use qv_data::args::{BURN_ONLY, SCHEDULE};
use qv_data::{Flags, x6};
use std::time::Instant;

pub fn run(f: &Flags) -> Result<()> {
    let (a, dirs, bench) = data_args(f)?;
    let (producers, n, from): (Vec<usize>, usize, usize) = (f.list("producers", "1,2,3,4")?, f.get("batches", 40)?, f.get("from", 0)?);
    let norm = norm(f)?;
    f.done(&[BURN_ONLY.as_slice(), &SCHEDULE].concat())?;
    let seed = a.seed.context("--seed")?;
    let t0 = Instant::now();
    let (c, table) = x6_corpus(&a, &dirs, &bench)?;
    println!("{}", table.lines().next().unwrap_or(""));
    println!("corpus opened in {:.1} s; {} CPUs; max_frames {} seed {seed} aug {}", t0.elapsed().as_secs_f64(), std::thread::available_parallelism().map_or(0, |n| n.get()), a.max_frames, !a.no_aug);
    let aug = !a.no_aug;
    for &p in &producers {
        // Batches from..from+n with p producers; the first p (each thread's first) are warm-up.
        let (rows, secs, sum) = std::thread::scope(|s| -> Result<(usize, f64, f64)> {
            let rx = x6::prefetch(s, &c, &norm, (a.max_frames, seed, from, p), move |_| aug);
            let (mut rows, mut sum, mut t) = (0, 0.0f64, Instant::now());
            for k in 0..n + p {
                let (g, b) = rx[k % rx.len()].recv().context("the loader stopped")?;
                anyhow::ensure!(g == from + k, "batch {g} where {} was due", from + k);
                if k + 1 == p {
                    t = Instant::now();
                } else if k >= p {
                    rows += b.rows();
                    sum += b.feats.iter().step_by(97).map(|&v| v as f64).sum::<f64>();
                }
            }
            Ok((rows, t.elapsed().as_secs_f64(), sum))
        })?;
        let rate = rows as f64 / secs;
        println!("producers {p}: {n} batches, {rows} rows in {secs:.2} s: {rate:.0} rows/s, {:.0}x realtime, {:.2} batches/s (checksum {sum:.3})", rate / 100.0, n as f64 / secs);
        corpus_release(&c);
    }
    Ok(())
}

fn corpus_release(c: &qv_data::data::Corpus) {
    c.shards.iter().for_each(|s| s.release());
}
