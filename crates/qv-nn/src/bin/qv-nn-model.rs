//! The model against Burn's references and its training throughput:
//!   qv-nn-model parity WEIGHTS.qvw POST.qvw [threads] [f64]   forward vs `qv export-weights --posteriors`
//!   qv-nn-model step WEIGHTS.qvw STEP.qvw [threads]     one training step vs `qv export-step`
//!   qv-nn-model bench WEIGHTS.qvw BATCH.qvw [threads] [steps] [chunk|band]   steps on one batch
//!   qv-nn-model curve WEIGHTS.qvw STEPS THREADS LR BATCH.qvw... [-- HELD.qvw...]   a loss curve
//!     over the batches in turn (band mask, dropout 0.1), then every batch's loss without dropout

use qv_nn::model::train::{Trainer, load};
use qv_nn::model::{Batch, Drop, MaskCfg, State};
use qv_nn::ops::unet::Up;
use qv_nn::{AdamWConfig, Checkpoint, Cx, Pool, Seg};
use std::path::Path;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn ck(path: &str) -> Res<Checkpoint> {
    Checkpoint::load(Path::new(path)).map_err(|e| format!("{path}: {e}").into())
}

fn meta<T: std::str::FromStr>(c: &Checkpoint, k: &str) -> Res<T> {
    c.meta(k).and_then(|v| v.parse().ok()).ok_or_else(|| format!("no meta {k}").into())
}

/// Max and mean |a − b|, the share of rows whose argmax agrees, and the worst row.
fn compare(a: &[f32], b: &[f32], c: usize) -> String {
    let (mut max, mut sum, mut at) = (0f64, 0f64, 0);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs() as f64;
        sum += d;
        if d > max {
            (max, at) = (d, i);
        }
    }
    // Among classes the frame finds at all likely (log-prob above −5).
    let near = a.iter().zip(b).filter(|(x, y)| x.max(**y) > -5.0).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let arg = |r: &[f32]| r.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).map(|p| p.0);
    let same = a.chunks(c).zip(b.chunks(c)).filter(|(x, y)| arg(x) == arg(y)).count();
    let (f, k) = (at / c, at % c);
    format!("max |Δ| {max:.3e} (frame {f} class {k}: {:.4} vs {:.4}), mean {:.3e}, max where lp > −5 {near:.3e}, argmax agrees {same}/{}", a[at], b[at], sum / a.len() as f64, a.len() / c)
}

fn parity(w: &str, post: &str, threads: usize, exact: bool) -> Res<()> {
    let (wc, pc) = (ck(w)?, ck(post)?);
    let mask = MaskCfg::Chunk { size: meta(&pc, "chunk")?, left: meta(&pc, "left")? };
    let (net, ps) = load(&wc, Some(mask))?;
    let feats = pc.get("feats").ok_or("no feats")?;
    let pool = Pool::new(threads);
    let cx = Cx::new(Some(&pool));
    let mut st = State::eval();
    let segs = [Seg { start: 0, len: feats.rows() }];
    let t = Instant::now();
    net.forward(&cx, &ps.data, feats, &segs, Drop::OFF, &mut st);
    let secs = t.elapsed().as_secs_f64();
    let c = net.cfg.classes;
    println!("{post}: {} fbank rows -> {} frames, {mask:?}, {secs:.2} s on {threads} threads", feats.rows(), st.lp.len() / c);
    for name in ["fast", "burn"] {
        if let Some(r) = pc.get(name) {
            assert_eq!(r.len(), st.lp.len(), "{name} has {} frames", r.rows());
            println!("  vs {name}: {}", compare(&st.lp, r, c));
        }
    }
    if let (Some(f), Some(b)) = (pc.get("fast"), pc.get("burn")) {
        println!("  (fast vs burn: {})", compare(f, b, c));
    }
    if exact {
        // The same network in f64: how far each f32 implementation is from exact arithmetic.
        let (p, x): (Vec<f64>, Vec<f64>) = (ps.data.iter().map(|&v| v as f64).collect(), feats.iter().map(|&v| v as f64).collect());
        let mut s64 = State::eval();
        net.forward(&cx, &p, &x, &segs, Drop::OFF, &mut s64);
        let exact: Vec<f32> = s64.lp.iter().map(|&v| v as f32).collect();
        for (name, lp) in [("qv-nn f32", Some(&st.lp[..])), ("fast", pc.get("fast").map(|t| &t[..])), ("burn", pc.get("burn").map(|t| &t[..]))] {
            if let Some(lp) = lp {
                println!("  {name} vs f64: {}", compare(lp, &exact, c));
            }
        }
    }
    Ok(())
}

/// ‖a − b‖/‖b‖ in f64.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (e, n) = a.iter().zip(b).fold((0f64, 0f64), |(e, n), (&x, &y)| (e + (x as f64 - y as f64).powi(2), n + (y as f64).powi(2)));
    e.sqrt() / n.sqrt().max(1e-30)
}

fn step(w: &str, dump: &str, threads: usize) -> Res<()> {
    let (wc, dc) = (ck(w)?, ck(dump)?);
    let batch = Batch::read(&dc, "batch.")?;
    let mask = MaskCfg::Chunk { size: meta(&dc, "chunk")?, left: meta(&dc, "left")? };
    let (net, ps) = load(&wc, Some(mask))?;
    let (lr, pause_w): (f32, f64) = (meta(&dc, "lr")?, meta(&dc, "pause_w")?);
    let pool = Pool::new(threads);
    let cx = Cx::new(Some(&pool));
    let mut tr = Trainer::new(net, ps, AdamWConfig::default(), pause_w);
    let l = tr.loss(&cx, &batch, Drop::OFF, true);
    let c = tr.net.cfg.classes;
    let burn_loss: f64 = meta(&dc, "burn.loss")?;
    let free = batch.items.iter().filter(|i| i.free).count();
    println!("{dump}: {} items ({free} free-edge), {} fbank rows, {mask:?}, pause_w {pause_w}", batch.items.len(), batch.rows());
    println!("  log-probs vs Burn: {}", compare(&tr.st.lp, dc.get("burn.lp").ok_or("no burn.lp")?, c));
    println!("  loss {:.7} vs Burn {burn_loss:.7}: |Δ| {:.2e}; aligned {}/{}, heard {:?} (Burn {})", l.loss, (l.loss - burn_loss).abs(), l.aligned, batch.items.len(), l.heard, dc.meta("burn.heard").unwrap_or("-"));
    let mut rels: Vec<(f64, &str)> = Vec::new();
    let (mut e2, mut n2) = (0f64, 0f64);
    for s in &tr.params.specs {
        let b = dc.get(&format!("grad.{}", s.name)).ok_or_else(|| format!("no grad.{}", s.name))?;
        let ours = &tr.grads[s.offset..][..s.len];
        rels.push((rel(ours, b), &s.name));
        e2 += ours.iter().zip(b.iter()).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>();
        n2 += b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>();
    }
    rels.sort_by(|a, b| a.0.total_cmp(&b.0));
    let worst = &rels[rels.len() - 3..];
    println!("  gradients vs Burn: all tensors ‖Δ‖/‖g‖ {:.2e}; per tensor median {:.2e}, worst {worst:?}", e2.sqrt() / n2.sqrt(), rels[rels.len() / 2].0);
    let t = Instant::now();
    let norms = tr.opt.step(&mut tr.params, &tr.grads, lr, Some(&pool));
    let clipped = norms.iter().filter(|&&n| n > 5.0).count();
    let (mut max, mut flips, mut n) = (0f64, 0usize, 0usize);
    for s in &tr.params.specs {
        let b = dc.get(&format!("after.{}", s.name)).ok_or_else(|| format!("no after.{}", s.name))?;
        let before = wc.get(&s.name).ok_or("missing weight")?;
        for ((&p, &q), &p0) in tr.params.data[s.offset..][..s.len].iter().zip(b.iter()).zip(before.iter()) {
            max = max.max((p - q).abs() as f64);
            flips += ((p - p0) * (q - p0) < 0.0) as usize;
            n += 1;
        }
    }
    println!("  AdamW at lr {lr:e} ({:.1} ms, {clipped} tensors clipped): weights vs Burn max |Δ| {max:.2e} = {:.3}·lr; update direction differs in {flips} of {n}", t.elapsed().as_secs_f64() * 1e3, max / lr as f64);
    let after = tr.loss(&cx, &batch, Drop::OFF, false);
    let burn_after: f64 = meta(&dc, "burn.loss_after")?;
    println!("  loss after the step {:.7} vs Burn {burn_after:.7}: |Δ| {:.2e}", after.loss, (after.loss - burn_after).abs());
    Ok(())
}

fn peak_rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok()).map_or(f64::NAN, |kb| kb / 1024.0)
}

fn bench(w: &str, batch: &str, threads: usize, steps: usize, mode: &str) -> Res<()> {
    let (wc, bc) = (ck(w)?, ck(batch)?);
    let (batch, pause_w) = (Batch::read(&bc, "batch.")?, meta(&bc, "pause_w")?);
    drop(bc);
    let (mut net, ps) = load(&wc, Some(MaskCfg::Chunk { size: 8, left: 8 }))?;
    drop(wc);
    if mode != "chunk" {
        // The frame-synchronous model: banded causal attention, one frame ahead in post block 0.
        net.cfg.mask = MaskCfg::Band { w: 64, r: 1, at: net.cfg.n_outer + net.cfg.n_inner };
        net.cfg.up = Up::Shifted;
    }
    let mask = net.cfg.mask;
    let pool = Pool::new(threads);
    let cx = Cx::new(Some(&pool));
    let mut tr = Trainer::new(net, ps, AdamWConfig::default(), pause_w);
    let secs = batch.rows() as f64 / 100.0;
    println!("{} items, {} fbank rows ({secs:.1} s of audio), {mask:?}, {threads} threads", batch.items.len(), batch.rows());
    let mut tot = [0f64; 3];
    for s in 0..=steps {
        let t = Instant::now();
        let out = tr.step(&cx, Some(&pool), &batch, 1e-5, Drop { p: 0.1, seed: s as u64 });
        let dt = t.elapsed().as_secs_f64();
        let h = tr.grads.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &g| (h ^ (g + 0.0).to_bits() as u64).wrapping_mul(0x100_0000_01b3));
        println!("step {s}: loss {:.9} grads {h:016x}, {dt:.3} s (fwd {:.3}, bwd {:.3}, adamw {:.3}), {:.0}x realtime", out.loss.loss, out.secs[0], out.secs[1], out.secs[2], secs / dt);
        if s > 0 {
            tot.iter_mut().zip(out.secs).for_each(|(a, b)| *a += b);
        }
    }
    let per = tot.iter().sum::<f64>() / steps as f64;
    println!("mean of {steps} steps: {per:.3} s/step = {:.0}x realtime; fwd {:.3}, bwd {:.3}, adamw {:.3}; peak RSS {:.0} MB", secs / per, tot[0] / steps as f64, tot[1] / steps as f64, tot[2] / steps as f64, peak_rss_mb());
    Ok(())
}

fn curve(w: &str, steps: usize, threads: usize, lr: f32, paths: &[String]) -> Res<()> {
    let mut batches = Vec::new();
    let train = paths.iter().position(|p| p == "--").unwrap_or(paths.len());
    let paths: Vec<&String> = paths.iter().filter(|p| *p != "--").collect();
    for p in &paths {
        let bc = ck(p)?;
        batches.push((Batch::read(&bc, "batch.")?, meta::<f64>(&bc, "pause_w")?));
    }
    let (mut net, ps) = load(&ck(w)?, None)?;
    net.cfg.mask = MaskCfg::Band { w: 64, r: 1, at: net.cfg.n_outer + net.cfg.n_inner };
    net.cfg.up = Up::Shifted;
    let pool = Pool::new(threads);
    let cx = Cx::new(Some(&pool));
    let mut tr = Trainer::new(net, ps, AdamWConfig::default(), batches[0].1);
    println!("precision {:?} (bf16 hardware: {})", cx.train().gemm.prec, qv_nn::Prec::bf16_available());
    let t = Instant::now();
    for s in 0..steps {
        let (b, pw) = &batches[s % train];
        tr.pause_w = *pw;
        let out = tr.step(&cx, Some(&pool), b, lr, Drop { p: 0.1, seed: s as u64 });
        println!("step {s} loss {:.7}", out.loss.loss);
    }
    let secs = t.elapsed().as_secs_f64();
    for (p, (b, pw)) in paths.iter().zip(&batches) {
        tr.pause_w = *pw;
        println!("eval {p}: loss {:.7}", tr.loss(&cx, b, Drop::OFF, false).loss);
    }
    println!("{steps} steps in {secs:.1} s");
    Ok(())
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let num = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    match a.get(1).map(String::as_str) {
        Some("parity") if a.len() >= 4 => parity(&a[2], &a[3], num(4, 6), a.get(5).is_some_and(|v| v == "f64")),
        Some("step") if a.len() >= 4 => step(&a[2], &a[3], num(4, 6)),
        Some("curve") if a.len() >= 7 => curve(&a[2], num(3, 100), num(4, 4), a[5].parse()?, &a[6..]),
        Some("bench") if a.len() >= 4 => bench(&a[2], &a[3], num(4, 6), num(5, 5), a.get(6).map_or("band", String::as_str)),
        _ => Err("usage: qv-nn-model parity|step|bench WEIGHTS.qvw FILE.qvw [threads] [steps] [chunk|band]".into()),
    }
}
