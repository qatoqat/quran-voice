//! `finetune W.qvw B.qvw... [--steps 300] [--rows 12000] [--pseudo POST.qvw] [--windows 48]`: the
//! same fine-tune from W per arm (f32 with dropout seeds 1 and 2, the default tensor-core policy and
//! the plain one with seed 1), at lr 1e-4 after a 20-step warmup, dropout as W's config, chunk 8 /
//! left 8. Batch n draws whole items, seeded by n, from the batch files' items (scrubbed: random
//! targets) or, with --pseudo, from windows of POST's public features labelled by W's own SIMT
//! greedy decoding here (nothing derived leaves the session but the losses).

use super::model::{Res, ck, pool};
use qv_nn::model::train::load;
use qv_nn::model::{Batch, Drop, MaskCfg};
use qv_nn::ops::packed;
use qv_nn::{AdamWConfig, Cx, ParamSet, Rng};
use qv_nn_gpu::finetune::{Pool, frames, greedy_item, windows, within_noise};
use qv_nn_gpu::net::Model;
use qv_nn_gpu::train::Trainer;
use qv_nn_gpu::{Exec, Prec};
use std::time::Instant;

fn pseudo(e: &dyn Exec, cfg: qv_nn::model::Config, ps: &ParamSet, post: &str, n: usize) -> Res<Pool> {
    let pc = ck(post)?;
    let all = pc.get("feats").ok_or("no feats")?;
    let (rows, nm) = (all.rows(), cfg.n_mels);
    let mut rng = Rng::new(67);
    let wins: Vec<(usize, usize)> = (0..n)
        .map(|_| {
            let len = 1200 + rng.below(1601) as usize;
            (rng.below((rows - len) as u64) as usize, len)
        })
        .collect();
    let mut items = vec![];
    for group in wins.chunks(16) {
        let lens: Vec<usize> = group.iter().map(|w| w.1).collect();
        let x: Vec<f32> = group.iter().flat_map(|&(a, l)| all[a * nm..(a + l) * nm].iter().copied()).collect();
        let mut m = Model::with(e, cfg, &ps.data, Prec::simt(), None)?;
        m.forward(&x, &packed(&lens), Drop::OFF)?;
        let lp = m.lp()?;
        let mut at = 0;
        for (&(a, l), f) in group.iter().zip(lens.iter().map(|&l| frames(l))) {
            let it = greedy_item(l, &lp[at * cfg.classes..(at + f) * cfg.classes], cfg.classes);
            at += f;
            if !it.targets.is_empty() {
                items.push((it, all[a * nm..(a + l) * nm].to_vec()));
            }
        }
    }
    Ok(Pool { n_mels: nm, items })
}

fn arm(e: &dyn Exec, cfg: qv_nn::model::Config, ps: &ParamSet, pool_: &Pool, prec: Prec, seed: u64, steps: usize, rows: usize) -> Res<(Vec<f64>, usize, f64)> {
    let p = pool();
    let cx = Cx::new(Some(&p));
    let mut tr = Trainer::with(e, cfg, ps.clone(), AdamWConfig::default(), 1.0, prec, Some(1024))?;
    let (mut loss, mut skipped, t) = (vec![], 0, Instant::now());
    for s in 0..steps {
        let b: Batch = pool_.batch(s as u64, rows);
        let lr = 1e-4 * ((s + 1) as f32 / 20.0).min(1.0);
        let out = tr.step(&cx, &b, lr, Drop { p: cfg.dropout, seed: seed * 1_000_003 + s as u64 })?;
        skipped += out.norms.is_empty() as usize;
        loss.push(out.loss.loss);
    }
    Ok((loss, skipped, t.elapsed().as_secs_f64() / steps.max(1) as f64))
}

pub fn run(e: &dyn Exec, w: &str, batches: &[String], steps: usize, rows: usize, post: Option<&str>, nwin: usize) -> Res<bool> {
    let (net, ps) = load(&ck(w)?, Some(MaskCfg::Chunk { size: 8, left: 8 }))?;
    let cfg = net.cfg;
    let pool_ = match post {
        Some(p) => pseudo(e, cfg, &ps, p, nwin)?,
        None => Pool::from_batches(&batches.iter().map(|f| Ok(Batch::read(&ck(f)?, "batch.")?)).collect::<Res<Vec<_>>>()?),
    };
    let units: usize = pool_.items.iter().map(|i| i.0.targets.len()).sum();
    let prows: usize = pool_.items.iter().map(|i| i.0.rows).sum();
    println!("finetune: {} items, {prows} rows, {units} units ({}); {steps} steps of >= {rows} rows", pool_.items.len(), if post.is_some() { "own greedy labels" } else { "scrubbed batches" });
    let arms = [("simt s1", Prec::simt(), 1), ("simt s2", Prec::simt(), 2), ("tc s1", Prec::tc(), 1), ("tc-plain s1", Prec::tc_plain(), 1)];
    let mut curves = vec![];
    for (label, prec, seed) in arms.clone() {
        let (l, skipped, secs) = arm(e, cfg, &ps, &pool_, prec, seed, steps, rows)?;
        println!("arm {label}: {:.1} ms/step, {skipped} skipped, first {:.5}, last-25 mean {:.5}", secs * 1e3, l[0], windows(&l, 25).last().unwrap_or(&0.0));
        curves.push(l);
    }
    println!("step  {}", arms.iter().map(|a| format!("{:>11}", a.0)).collect::<Vec<_>>().join(" "));
    for s in 0..steps {
        println!("{s:>4}  {}", curves.iter().map(|c| format!("{:>11.5}", c[s])).collect::<Vec<_>>().join(" "));
    }
    let wm: Vec<Vec<f64>> = curves.iter().map(|c| windows(c, 25)).collect();
    let mut ok = true;
    for (i, label) in [(2, "tc"), (3, "tc-plain")] {
        let (noise, dev, pass) = within_noise(&wm[0], &wm[1], &wm[i]);
        println!("{} {label} vs simt s1 (25-step means): rms {dev:.2e}; simt s2 vs s1 rms {noise:.2e}", if pass { "PASS" } else { "FAIL" });
        ok &= pass || i == 3;
    }
    Ok(ok)
}
