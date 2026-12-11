//! `taps W.qvw POST.qvw STEP.qvw [--crop ROWS]`: where the tensor-core path loses accuracy. The
//! forward on POST's features and one backward on STEP's batch, each against SIMT (qv-nn's f32),
//! per activation, per GEMM and per gradient; then sweeps of policies (which GEMMs stay in f32,
//! which operands are scaled) by the error they leave in the log-probs and the gradients.

use super::model::{Res, ck, meta, pool};
use qv_nn::model::train::load;
use qv_nn::model::{Batch, MaskCfg};
use qv_nn::{Cx, ParamSet, Seg};
use qv_nn_gpu::op::GemmTap;
use qv_nn_gpu::validate_taps::{Diff, backward, forward, lp_of, lp_stats, reference_lp};
use qv_nn_gpu::{Exec, Prec};

pub const KINDS: &[&str] = &["conv1", "conv2", "proj", "ff1.w1", "ff1.w2", "qkv", "out", "pw1", "pw2", "ff2.w1", "ff2.w2", "merge"];

fn print_diffs(label: &str, v: &[Diff]) {
    for d in v {
        println!("  {label} {:<16} relL2 {:.2e}  max/ref {:.2e}", d.name, d.rel_l2, d.max_rel);
    }
}

fn print_gemms(v: &[GemmTap]) {
    for g in v {
        let d = g.dims;
        println!(
            "  gemm {:<16} {:<3} {:>5}x{:<4}x{:<5} relL2 {:.2e} max/ref {:.2e} | amax {:.1e} {:.1e} sub {:.1e} {:.1e} zero {:.1e} {:.1e}",
            g.name, g.role.name(), d.m, d.n, d.k, g.rel_l2, g.max_rel, g.amax[0], g.amax[1], g.sub[0], g.sub[1], g.zero[0], g.zero[1]
        );
    }
}

/// Only `keep` on tensor cores: every other kind (and the head) an island.
fn only(base: Prec, keep: &str) -> Prec {
    let rest: Vec<&str> = KINDS.iter().copied().filter(|k| *k != keep).chain(["head"]).collect();
    Prec { islands: vec![], ..base }.with(&rest)
}

pub fn fwd_variants() -> Vec<(String, Prec)> {
    let p = Prec::tc_plain();
    let s = Prec { scale_fwd: true, ..Prec::tc_plain() };
    let mut v = vec![("plain".to_string(), p.clone()), ("plain+scale".into(), s.clone()), ("default".into(), Prec::tc())];
    for k in KINDS {
        v.push((format!("plain, {k} f32"), p.clone().with(&[k])));
    }
    for k in KINDS {
        v.push((format!("only {k} fp16"), only(p.clone(), k)));
    }
    for st in ["pre", "inner", "post"] {
        v.push((format!("plain, {st}.* f32"), p.clone().with(&[st])));
    }
    v.push(("plain, front f32".into(), p.clone().with(&["conv1", "conv2", "proj"])));
    v.push(("plain, front+merge f32".into(), p.clone().with(&["conv1", "conv2", "proj", "merge"])));
    v.push(("plain, front+ff*.w2 f32".into(), p.clone().with(&["conv1", "conv2", "proj", "w2"])));
    v.push(("plain, qkv+out f32".into(), p.clone().with(&["qkv", "out"])));
    v.push(("plain, all fwd f32".into(), p.with(&["*:fwd"])));
    v.push(("default, qkv f32".into(), Prec::tc().with(&["qkv"])));
    v.push(("default, qkv+out f32".into(), Prec::tc().with(&["qkv", "out"])));
    v.push(("default, inner.* f32".into(), Prec::tc().with(&["inner"])));
    let sp = Prec { split_fwd: true, ..Prec::tc_plain() };
    v.push(("split".into(), sp.clone()));
    v.push(("split+scale".into(), Prec { scale_fwd: true, ..sp.clone() }));
    v.push(("split, conv1 f32".into(), sp.clone().with(&["conv1"])));
    v.push(("split+scale, front f32".into(), Prec { scale_fwd: true, ..sp }.with(&["conv1", "conv2", "proj"])));
    v.push(("default, conv1 fp16".into(), Prec { islands: vec!["head".into()], ..Prec::tc() }));
    v
}

pub fn bwd_variants() -> Vec<(String, Prec, f32)> {
    let fwd32 = |p: Prec| p.with(&["*:fwd"]);
    let plain = Prec::tc_plain();
    let sb = Prec { scale_bwd: true, ..Prec::tc_plain() };
    let mut v = vec![
        ("fwd f32, plain bwd, S=1".to_string(), fwd32(plain.clone()), 1.0),
        ("fwd f32, plain bwd, S=1024".into(), fwd32(plain.clone()), 1024.0),
        ("fwd f32, scaled bwd, S=1".into(), fwd32(sb.clone()), 1.0),
        ("fwd f32, scaled bwd, S=1024".into(), fwd32(sb.clone()), 1024.0),
        ("plain fwd+bwd, S=1024 (Kaggle 2)".into(), plain, 1024.0),
        ("default, S=1024".into(), Prec::tc(), 1024.0),
        ("default, S=1".into(), Prec::tc(), 1.0),
        ("default fwd f32, S=1024".into(), fwd32(Prec::tc()), 1024.0),
        ("split fwd, plain bwd, S=1024".into(), Prec { split_fwd: true, ..Prec::tc_plain() }, 1024.0),
    ];
    for k in KINDS {
        v.push((format!("fwd f32, scaled bwd, {k} f32"), fwd32(sb.clone()).with(&[&format!("{k}:dx|dw")]), 1024.0));
    }
    v.push(("fwd f32, scaled bwd, dw f32".into(), fwd32(sb.clone()).with(&["*:dw"]), 1024.0));
    v.push(("fwd f32, scaled bwd, dx f32".into(), fwd32(sb).with(&["*:dx"]), 1024.0));
    v
}

fn worst(v: &[Diff], n: usize) -> Vec<Diff> {
    let mut w = v.to_vec();
    w.sort_by(|a, b| b.rel_l2.total_cmp(&a.rel_l2));
    w.truncate(n);
    w
}

pub fn run(e: &dyn Exec, w: &str, post: &str, step: &str, crop: Option<usize>) -> Res<bool> {
    let pc = ck(post)?;
    let mask = MaskCfg::Chunk { size: meta(&pc, "chunk")?, left: meta(&pc, "left")? };
    let (net, ps) = load(&ck(w)?, Some(mask))?;
    let cfg = net.cfg;
    let all = pc.get("feats").ok_or("no feats")?;
    let rows = crop.unwrap_or(usize::MAX).min(all.rows());
    let x = &all[..rows * cfg.n_mels];
    let segs = [Seg { start: 0, len: rows }];
    println!("forward taps on {post}: {rows} fbank rows, {mask:?}");
    for (label, prec) in [("plain", Prec::tc_plain()), ("default", Prec::tc())] {
        let (acts, gemms, lp) = forward(e, cfg, &ps, x, &segs, prec)?;
        println!("== forward {label}: lp {lp}");
        print_diffs("act", &acts);
        print_gemms(&gemms);
    }
    sweep_fwd(e, cfg, &ps, x, &segs)?;
    if step == "-" {
        return Ok(true);
    }
    let sc = ck(step)?;
    let b = Batch::read(&sc, "batch.")?;
    let smask = MaskCfg::Chunk { size: meta(&sc, "chunk")?, left: meta(&sc, "left")? };
    let (snet, sps) = load(&ck(w)?, Some(smask))?;
    sweep_bwd(e, snet.cfg, &sps, &b, meta(&sc, "pause_w")?)?;
    Ok(true)
}

fn sweep_fwd(e: &dyn Exec, cfg: qv_nn::model::Config, ps: &ParamSet, x: &[f32], segs: &[Seg]) -> Res<()> {
    let r = reference_lp(e, cfg, ps, x, segs)?;
    println!("== forward sweep (log-probs vs SIMT)");
    for (label, prec) in fwd_variants() {
        println!("  {label:<28} {}", lp_stats(&lp_of(e, cfg, ps, x, segs, prec)?, &r, cfg.classes));
    }
    Ok(())
}

fn sweep_bwd(e: &dyn Exec, cfg: qv_nn::model::Config, ps: &ParamSet, b: &Batch, pause_w: f64) -> Res<()> {
    let p = pool();
    let cx = Cx::new(Some(&p));
    println!("== backward on the step batch: {} items, {} rows", b.items.len(), b.rows());
    for (i, (label, prec, s)) in bwd_variants().into_iter().enumerate() {
        let r = backward(e, &cx, cfg, ps, b, pause_w, prec, s)?;
        let over = r.grads.iter().filter(|d| d.rel_l2 > 1e-2).count();
        let w = worst(&r.grads, 1);
        let blk = r.blocks.iter().map(|d| d.rel_l2).fold(0.0, f64::max);
        println!("-- {label}: loss {:.6} vs {:.6}; grads > 1e-2: {over}/{}; worst {} {:.2e}; worst block dX {blk:.2e}", r.loss[1], r.loss[0], r.grads.len(), w[0].name, w[0].rel_l2);
        if i < 8 {
            print_diffs("dX", &r.blocks);
            print_diffs("grad", &worst(&r.grads, 12));
            let mut g: Vec<GemmTap> = r.gemms.into_iter().filter(|g| g.role != qv_nn_gpu::Role::Fwd).collect();
            if i != 0 && i != 4 && i != 5 {
                g.sort_by(|a, b| b.rel_l2.total_cmp(&a.rel_l2));
                g.truncate(12);
            }
            print_gemms(&g);
        }
    }
    Ok(())
}
