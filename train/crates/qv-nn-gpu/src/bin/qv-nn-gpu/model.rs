//! Model-level checks on fixtures: `parity` (G-B's forward on a public recording against qv-nn's
//! CPU forward and Burn's posteriors) and `step` (one training step against qv-nn's Trainer).

use qv_nn::model::train::load;
use qv_nn::model::{Batch, Drop, MaskCfg, State};
use qv_nn::{Checkpoint, Cx, Pool, Seg};
use qv_nn_gpu::net::Model;
use qv_nn_gpu::train::Trainer;
use qv_nn_gpu::validate_model::{step_parity, summary, trainer_parity};
use qv_nn_gpu::validate_ops::Report;
use qv_nn_gpu::{Exec, Path};
use std::time::Instant;

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

pub fn ck(path: &str) -> Res<Checkpoint> {
    Checkpoint::load(std::path::Path::new(path)).map_err(|e| format!("{path}: {e}").into())
}

pub fn meta<T: std::str::FromStr>(c: &Checkpoint, k: &str) -> Res<T> {
    c.meta(k).and_then(|v| v.parse().ok()).ok_or_else(|| format!("no meta {k}").into())
}

pub fn pool() -> Pool {
    Pool::new(std::thread::available_parallelism().map_or(4, |n| n.get()))
}

/// (max |Δ|, max |Δ| where either lp > −5, share of frames whose argmax agrees).
fn stats(a: &[f32], b: &[f32], c: usize) -> (f64, f64, f64) {
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max);
    let near = a.iter().zip(b).filter(|(x, y)| x.max(**y) > -5.0).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max);
    let arg = |r: &[f32]| r.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).map(|p| p.0);
    let same = a.chunks(c).zip(b.chunks(c)).filter(|(x, y)| arg(x) == arg(y)).count();
    (max, near, same as f64 / (a.len() / c).max(1) as f64)
}

/// With `crop`, only the first `crop` fbank rows (an interpreter-sized G-B run); Burn's posteriors
/// are then skipped.
pub fn parity(e: &dyn Exec, w: &str, post: &str, paths: &[Path], crop: Option<usize>) -> Res<bool> {
    let (wc, pc) = (ck(w)?, ck(post)?);
    let mask = MaskCfg::Chunk { size: meta(&pc, "chunk")?, left: meta(&pc, "left")? };
    let (net, ps) = load(&wc, Some(mask))?;
    let all = pc.get("feats").ok_or("no feats")?;
    let rows = crop.unwrap_or(usize::MAX).min(all.rows());
    let feats = &all[..rows * net.cfg.n_mels];
    let segs = [Seg { start: 0, len: rows }];
    let pool = pool();
    let cx = Cx::new(Some(&pool));
    let mut st = State::eval();
    let t = Instant::now();
    net.forward(&cx, &ps.data, feats, &segs, Drop::OFF, &mut st);
    let c = net.cfg.classes;
    println!("{post}: {rows} fbank rows -> {} frames, {mask:?}; qv-nn CPU forward {:.2} s", st.lp.len() / c, t.elapsed().as_secs_f64());
    // f64: the exact forward that the f32 paths' own noise is measured against.
    let (p64, x64): (Vec<f64>, Vec<f64>) = (ps.data.iter().map(|&v| v as f64).collect(), feats.iter().map(|&v| v as f64).collect());
    let mut s64 = State::eval();
    net.forward(&cx, &p64, &x64, &segs, Drop::OFF, &mut s64);
    let lp64: Vec<f32> = s64.lp.iter().map(|&v| v as f32).collect();
    let near64 = |lp: &[f32]| stats(lp, &lp64, c).1;
    println!("  qv-nn f32 vs f64: where lp > −5 {:.2e}", near64(&st.lp));
    let refs: Vec<(&str, &[f32], f64)> = ["burn", "fast"].iter().filter_map(|&n| Some((n, pc.get(n).filter(|_| crop.is_none())?.as_ref()))).map(|(n, r)| (n, r, near64(r))).collect();
    for (n, _, d) in &refs {
        println!("  {n} vs f64: where lp > −5 {d:.2e}");
    }
    let mut ok = true;
    for &path in paths {
        let mut m = Model::new(e, net.cfg, &ps.data, path, None)?;
        m.forward(feats, &segs, Drop::OFF)?;
        e.sync()?;
        let t = Instant::now();
        m.forward(feats, &segs, Drop::OFF)?;
        e.sync()?;
        let secs = t.elapsed().as_secs_f64();
        let lp = m.lp()?;
        let (mx, near, agree) = stats(&lp, &st.lp, c);
        let tc_bar = |near: f64, agree: f64| near <= 2e-2 && agree >= 0.999;
        let pass = if path == Path::Simt { near <= 1e-5 } else { tc_bar(near, agree) };
        println!("  {path:?}: forward {:.1} ms ({:.0}x realtime), device {:.0} MB", secs * 1e3, rows as f64 / 100.0 / secs, m.st.bytes() as f64 / 1e6);
        println!("    vs qv-nn f32: max |Δ| {mx:.2e}, where lp > −5 {near:.2e}, argmax agrees {:.5}  {}", agree, if pass { "PASS" } else { "FAIL" });
        let own = near64(&lp);
        println!("    vs f64: where lp > −5 {own:.2e}");
        // An f32 reference (Burn's FastStream) is itself f32 noise away from exact: the SIMT path's
        // bar against it is that reference's own distance to f64.
        for &(name, r, d) in &refs {
            let (mx, near, agree) = stats(&lp, r, c);
            let bar = if path == Path::Simt { near <= d } else { tc_bar(near, agree) };
            println!("    vs {name}: max |Δ| {mx:.2e}, where lp > −5 {near:.2e} (bar {}), argmax agrees {agree:.5}  {}", if path == Path::Simt { format!("{d:.2e}") } else { "2e-2".into() }, if bar { "PASS" } else { "FAIL" });
            ok &= bar;
        }
        ok &= pass;
    }
    Ok(ok)
}

pub fn print_reports(label: &str, r: &[Report], verbose: bool) -> usize {
    let fails = r.iter().filter(|x| !x.ok).count();
    for x in r.iter().filter(|x| verbose || !x.ok) {
        println!("{} {label} {}: err {:.3e} ({:?})", if x.ok { "PASS" } else { "FAIL" }, x.name, x.err, x.tol);
    }
    let near: Vec<&str> = r.iter().filter_map(|x| x.name.strip_prefix("sign near-zero ")).collect();
    if !near.is_empty() {
        println!("     {label} sign: near-zero gradients (not tested): {}", near.join(" "));
    }
    for p in ["grad", "after", "update/lr", "sign", "adam.m/", "adam.v/", "log-probs", "loss", "norms"] {
        let (n_ok, n, worst) = summary(r, p);
        if let Some(w) = worst {
            println!("     {label} {p}: {n_ok}/{n} pass; worst {} err {:.3e}", w.name, w.err);
        }
    }
    fails
}

pub fn step(e: &dyn Exec, w: &str, dump: &str, paths: &[Path]) -> Res<bool> {
    let (wc, dc) = (ck(w)?, ck(dump)?);
    let batch = Batch::read(&dc, "batch.")?;
    let mask = MaskCfg::Chunk { size: meta(&dc, "chunk")?, left: meta(&dc, "left")? };
    let (net, ps) = load(&wc, Some(mask))?;
    let (lr, pause_w): (f32, f64) = (meta(&dc, "lr")?, meta(&dc, "pause_w")?);
    let pool = pool();
    let cx = Cx::new(Some(&pool));
    println!("{dump}: {} items, {} fbank rows, {mask:?}, lr {lr:e}, pause_w {pause_w}", batch.items.len(), batch.rows());
    let mut fails = print_reports("bitwise step (SIMT)", &step_parity(e, &cx, net.cfg, &ps, &batch, lr, pause_w, Drop::OFF)?, false);
    for &path in paths {
        fails += print_reports(&format!("vs qv-nn Trainer ({path:?})"), &trainer_parity(e, Some(&pool), path, net.cfg, &ps, &batch, lr, pause_w)?, false);
        let mut runs = vec![];
        for _ in 0..2 {
            let mut tr = Trainer::new(e, net.cfg, ps.clone(), Default::default(), pause_w, path, Some(1024))?;
            let out = tr.step(&cx, &batch, lr, Drop { p: 0.1, seed: 1 })?;
            runs.push((out.loss.loss, tr.weights()?, out.secs));
        }
        let same = runs[0].0.to_bits() == runs[1].0.to_bits() && runs[0].1.iter().zip(&runs[1].1).all(|(a, b)| a.to_bits() == b.to_bits());
        fails += !same as usize;
        let s = runs[1].2;
        println!("{} {path:?} split-K step twice with dropout: bitwise {same}; loss {:.6}; fwd+loss {:.3} s, bwd {:.3} s, adamw {:.3} s", if same { "PASS" } else { "FAIL" }, runs[1].0, s[0], s[1], s[2]);
    }
    if let Some(b) = dc.meta("burn.loss") {
        println!("  (Burn's loss on this batch: {b})");
    }
    Ok(fails == 0)
}

/// Tiny stand-ins for the fixtures (weights, a step dump, a bench batch) to smoke-test `step` and
/// `train-bench` on the interpreter or a GPU in seconds.
pub fn tiny_fixtures(dir: &str) -> Res<()> {
    use qv_nn_gpu::validate_model::{tiny, tiny_batch, weights};
    std::fs::create_dir_all(dir)?;
    let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, qv_nn::ops::unet::Up::Aligned);
    let ps = weights(&cfg, 3);
    let mut w = Checkpoint::default();
    cfg.to_meta(&mut w);
    ps.export(&ps.data, "", &mut w);
    w.save(std::path::Path::new(&format!("{dir}/tiny-w.qvw")))?;
    let mut s = Checkpoint::default();
    tiny_batch(cfg.n_mels, cfg.classes).write(&mut s, "batch.");
    for (k, v) in [("chunk", "2"), ("left", "1"), ("lr", "0.001"), ("pause_w", "1")] {
        s.set_meta(k, v);
    }
    s.save(std::path::Path::new(&format!("{dir}/tiny-step.qvw")))?;
    println!("wrote {dir}/tiny-w.qvw and {dir}/tiny-step.qvw (also a train-bench batch)");
    Ok(())
}
