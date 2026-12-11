//! Training-step throughput: G-B's shapes on fixture batches tiled to the design's batch sizes
//! (32000 fbank rows, plus the 64000 A/B and the fixture's own size), per GEMM path, with split-K
//! weight gradients, and one profiled step broken down by kernel class.

use crate::model::{Res, ck, meta, pool};
use qv_nn::model::train::load;
use qv_nn::model::{Batch, Drop, MaskCfg};
use qv_nn::ops::unet::Up;
use qv_nn::Cx;
use qv_nn_gpu::train::Trainer;
use qv_nn_gpu::{Exec, Path};
use std::collections::BTreeMap;

/// Items of `src` in order, cycling, until the next would pass `rows` fbank rows.
pub fn tile(src: &[Batch], rows: usize) -> Batch {
    let mut b = Batch { n_mels: src[0].n_mels, feats: vec![], items: vec![] };
    let mut all = vec![];
    for (bi, s) in src.iter().enumerate() {
        let mut off = 0;
        for (ii, it) in s.items.iter().enumerate() {
            all.push((bi, ii, off));
            off += it.rows;
        }
    }
    for &(bi, ii, off) in all.iter().cycle().take(100_000) {
        let (s, it) = (&src[bi], &src[bi].items[ii]);
        if !b.items.is_empty() && b.rows() + it.rows > rows {
            break;
        }
        b.feats.extend_from_slice(&s.feats[off * s.n_mels..(off + it.rows) * s.n_mels]);
        b.items.push(it.clone());
    }
    b
}

fn class(name: &str) -> &'static str {
    const C: &[(&str, &str)] = &[
        ("gemm_tc", "GEMM fp16 tensor core"),
        ("gemm_simt", "GEMM fp32 SIMT"),
        ("red_", "reductions (split-K, bias)"),
        ("ln_", "LayerNorm"),
        ("lsm_", "log-softmax"),
        ("attn_", "attention"),
        ("attn8_", "attention"),
        ("fz_", "activations, dropout, residual"),
        ("ctc_", "CTC loss (device)"),
        ("amax", "amax (fp16 scales)"),
        ("rope", "attention"),
        ("conv_", "frontend conv im2col/col2im"),
        ("dw_", "depthwise conv"),
        ("act_", "activations, dropout, residual"),
        ("ew_", "fill, scale, add"),
        ("unet_", "U-Net"),
        ("adam_", "AdamW + norms"),
    ];
    C.iter().find(|(p, _)| name.starts_with(p)).map_or("other", |c| c.1)
}

#[allow(clippy::too_many_arguments)]
pub fn run(e: &dyn Exec, w: &str, batches: &[String], rows: &[usize], steps: usize, paths: &[Path], split: Option<usize>, band: bool, host_ctc: bool) -> Res<()> {
    let wc = ck(w)?;
    let mut src = vec![];
    let mut pause_w = 1.0;
    for p in batches {
        let c = ck(p)?;
        pause_w = meta(&c, "pause_w").unwrap_or(pause_w);
        src.push(Batch::read(&c, "batch.")?);
    }
    let (mut net, ps) = load(&wc, Some(MaskCfg::Chunk { size: 8, left: 8 }))?;
    if band {
        net.cfg.mask = MaskCfg::Band { w: 64, r: 1, at: net.cfg.n_outer + net.cfg.n_inner };
        net.cfg.up = Up::Shifted;
    }
    let pool = pool();
    let cx = Cx::new(Some(&pool));
    for &target in rows {
        let b = tile(&src, target);
        let secs = b.rows() as f64 / 100.0;
        for &path in paths {
            let mut tr = Trainer::new(e, net.cfg, ps.clone(), Default::default(), pause_w, path, split)?;
            tr.ctc_dev &= !host_ctc;
            tr.step(&cx, &b, 1e-5, Drop { p: 0.1, seed: 0 })?;
            let (mut tot, mut host) = ([0f64; 3], [0f64; 2]);
            for s in 1..=steps {
                let o = tr.step(&cx, &b, 1e-5, Drop { p: 0.1, seed: s as u64 })?;
                tot.iter_mut().zip(o.secs).for_each(|(a, b)| *a += b);
                host.iter_mut().zip(tr.host).for_each(|(a, b)| *a += b);
            }
            let host = host.map(|t| t * 1e3 / steps as f64);
            let per = tot.iter().sum::<f64>() / steps as f64;
            let f = tot.map(|t| t * 1e3 / steps as f64);
            println!("{} items, {} rows ({secs:.0} s audio), {:?}, {path:?}, split {split:?}, CTC on {}: {:.1} ms/step = {:.0}x realtime (fwd+loss {:.1} incl. lp download {:.1} and host CTC {:.1}, bwd {:.1}, adamw {:.1} ms), loss scale {}, device buffers {:.0} MB",
                b.items.len(), b.rows(), net.cfg.mask, if tr.ctc_dev { "device" } else { "host" }, per * 1e3, secs / per, f[0], host[0], host[1], f[1], f[2], tr.scale, tr.m.st.bytes() as f64 / 1e6);
            e.profile(true)?;
            tr.step(&cx, &b, 1e-5, Drop { p: 0.1, seed: 99 })?;
            let rep = e.profile_report()?;
            e.profile(false)?;
            let mut by: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
            for (k, cnt, ms) in &rep {
                let v = by.entry(class(k)).or_default();
                *v = (v.0 + cnt, v.1 + ms);
            }
            let total: f64 = by.values().map(|v| v.1).sum();
            let mut v: Vec<_> = by.into_iter().collect();
            v.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            println!("  profiled step: {total:.1} ms in kernels");
            for (k, (cnt, ms)) in v {
                println!("    {k:<32} {cnt:>5} launches {ms:>8.2} ms {:>5.1}%", 100.0 * ms / total.max(1e-9));
            }
            for (k, cnt, ms) in rep.iter().take(8) {
                println!("    top: {k:<24} {cnt:>4} × {:.3} ms", ms / *cnt as f64);
            }
        }
    }
    Ok(())
}
