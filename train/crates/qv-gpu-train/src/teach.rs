//! Round 2's pieces around the trainer: the frozen teacher of `--kd` (on the CPU or the device), a fresh
//! `.qvw` for a from-scratch teacher (`init`), checkpoint averaging (`average`), meta (`meta`), and a
//! checkpoint's CPU vs device forward on a real batch (`verify`).
use crate::cmds::{data_args, norm_of, x6_corpus};
use anyhow::{Context, Result, anyhow};
use qv_data::args::{BURN_ONLY, SCHEDULE};
use qv_data::{Flags, x6};
use qv_nn::model::layout::{init_random, layout};
use qv_nn::model::loss::ctc_loss;
use qv_nn::model::train::{Teacher as CpuTeacher, load};
use qv_nn::model::{Batch, Config, Drop, MaskCfg, State, masks_of, parse_up, up_text};
use qv_nn::ops::unet::Up;
use qv_nn::{Checkpoint, Cx, ParamSet, Pool};
use qv_nn_gpu::{Exec, Gpu, Path as GPath, Sim};
use std::path::{Path, PathBuf};

/// The masks of a `.qvw`: `mask`/`up` flags if given, else its `nn.mask`/`nn.up`, else `default`.
pub fn masks(ck: &Checkpoint, mask: Option<String>, up: Option<String>, default: (MaskCfg, Up)) -> Result<(MaskCfg, Up)> {
    let (m0, u0) = masks_of(ck).map_err(anyhow::Error::msg)?.unwrap_or(default);
    let m = mask.map(|m| MaskCfg::parse(&m)).transpose().map_err(anyhow::Error::msg)?.unwrap_or(m0);
    let u = up.map(|u| parse_up(&u)).transpose().map_err(anyhow::Error::msg)?.unwrap_or(u0);
    Ok((m, u))
}

/// The band default of a model's shapes: G-B's frame:R streaming law at R.
pub fn band(cfg: &Config, r: usize) -> (MaskCfg, Up) {
    (MaskCfg::Band { w: 64, r, at: cfg.n_outer + cfg.n_inner }, Up::Shifted)
}

pub fn open_exec(device: &str) -> Result<Option<Box<dyn Exec>>> {
    Ok(match device {
        "cpu" => None,
        "sim" => Some(Box::new(Sim::new(qv_nn_gpu::Arch::Sm75).map_err(|e| anyhow!("{e}"))?)),
        d => {
            let n = d.strip_prefix("cuda").with_context(|| format!("--device {d}: cpu, cuda[:N] or sim"))?.trim_start_matches(':');
            Some(Box::new(Gpu::open(if n.is_empty() { 0 } else { n.parse()? }).map_err(|e| anyhow!("{e}"))?))
        }
    })
}

/// A frozen network's log-probs per batch, no dropout: qv-nn's on the CPU, or the device's.
pub enum Teacher<'e> {
    Cpu(Box<CpuTeacher>),
    Gpu(Box<qv_nn_gpu::net::Model<'e>>),
}

impl<'e> Teacher<'e> {
    /// The teacher of `path` with `masks`, on `exec` when there is one; its normalization must be `norm`.
    pub fn open(path: &Path, masks: (MaskCfg, Up), norm: &(Vec<f32>, Vec<f32>), exec: Option<&'e dyn Exec>, gp: GPath) -> Result<(Teacher<'e>, Config)> {
        let ck = Checkpoint::load(path).with_context(|| path.display().to_string())?;
        anyhow::ensure!(norm_of(&ck)? == *norm, "the teacher's fbank normalization is not the student's: its log-probs would hear other inputs");
        let (mut net, ps) = load(&ck, None)?;
        (net.cfg.mask, net.cfg.up) = masks;
        net.cfg.dropout = 0.0;
        let cfg = net.cfg;
        Ok((
            match exec {
                None => Teacher::Cpu(Box::new(CpuTeacher::new(net, ps))),
                Some(e) => Teacher::Gpu(Box::new(qv_nn_gpu::net::Model::new(e, cfg, &ps.data, gp, None).map_err(|e| anyhow!("{e}"))?)),
            },
            cfg,
        ))
    }

    pub fn run(&mut self, cx: &Cx, b: &Batch) -> Result<Vec<f32>> {
        match self {
            Teacher::Cpu(t) => Ok(t.run(cx, b).to_vec()),
            Teacher::Gpu(m) => {
                m.forward(&b.feats, &b.segs(), Drop::OFF).map_err(|e| anyhow!("{e}"))?;
                m.lp().map_err(|e| anyhow!("{e}"))
            }
        }
    }
}

/// `init --out F --norm-from W.qvw [--d 384 --heads 8 --ff 1536 --kernel 15 --outer 3 --inner 6
/// --channels 64 --dropout 0.1 --seed 1]`: random weights (N(0, 1/fan_in), LayerNorm γ 1 and β 0,
/// biases 0) of those shapes with W's normalization and output units.
pub fn init(f: &Flags) -> Result<()> {
    let out: PathBuf = f.opt("out")?.context("--out")?;
    let from: PathBuf = f.opt("norm-from")?.context("--norm-from: the .qvw whose fbank normalization and units to keep")?;
    let src = Checkpoint::load(&from).with_context(|| from.display().to_string())?;
    let base = Config::from_meta(&src)?;
    let cfg = Config {
        d: f.get("d", 384)?,
        heads: f.get("heads", 8)?,
        ff: f.get("ff", 1536)?,
        kernel: f.get("kernel", base.kernel)?,
        n_outer: f.get("outer", base.n_outer)?,
        n_inner: f.get("inner", base.n_inner)?,
        channels: f.get("channels", base.channels)?,
        dropout: f.get("dropout", base.dropout)?,
        ..base
    };
    let seed: u64 = f.get("seed", 1)?;
    f.done(&[])?;
    anyhow::ensure!(cfg.d % cfg.heads == 0 && matches!(cfg.d / cfg.heads, 8 | 48), "head width {} (d {} / heads {}): the device's attention has 8 and 48", cfg.d / cfg.heads.max(1), cfg.d, cfg.heads);
    let (mut ps, _) = layout(&cfg);
    init_random(&mut ps, seed);
    fresh_norms(&mut ps);
    let mut ck = Checkpoint::default();
    cfg.to_meta(&mut ck);
    ps.export(&ps.data, "", &mut ck);
    for n in ["norm.mean", "norm.std"] {
        ck.insert(n, src.get(n).context("norm")?.clone());
    }
    ck.set_meta("nn.init", format!("random seed {seed}"));
    ck.save(&out)?;
    let n: usize = ps.specs.iter().map(|s| s.len).sum();
    println!("{} parameters (d {} heads {} ff {} kernel {} blocks {}+{}+{}) -> {}", n, cfg.d, cfg.heads, cfg.ff, cfg.kernel, cfg.n_outer, cfg.n_inner, cfg.n_outer, out.display());
    Ok(())
}

/// LayerNorm γ 1, β 0 and every bias 0 (`init_random`'s ±0.1 noise is for the tests).
pub fn fresh_norms(ps: &mut ParamSet) {
    for i in 0..ps.specs.len() {
        let name = ps.specs[i].name.clone();
        let v = if name.ends_with("gamma") {
            1.0
        } else if name.ends_with("beta") || name.ends_with("bias") {
            0.0
        } else {
            continue;
        };
        ps.get_mut(i).fill(v);
    }
}

/// `average --out F CKPT...`: the f64 mean of the checkpoints' weights (AdamW moments dropped),
/// meta from the newest (by `step`) plus `averaged.steps`.
pub fn average(f: &Flags) -> Result<()> {
    let out: PathBuf = f.opt("out")?.context("--out")?;
    f.done(&[])?;
    anyhow::ensure!(!f.free.is_empty(), "checkpoints to average");
    let mut cks = f.free.iter().map(|p| Checkpoint::load(p.as_ref()).with_context(|| p.clone())).collect::<Result<Vec<_>>>()?;
    let step = |c: &Checkpoint| c.meta("step").and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    cks.sort_by_key(|c| std::cmp::Reverse(step(c)));
    for c in &mut cks {
        c.tensors.retain(|(n, _)| !n.starts_with("adam."));
    }
    let mut avg = Checkpoint::average(&cks)?;
    avg.set_meta("averaged.steps", cks.iter().map(|c| step(c).to_string()).collect::<Vec<_>>().join(","));
    avg.save(&out)?;
    println!("averaged steps {} -> {}", avg.meta("averaged.steps").unwrap_or(""), out.display());
    Ok(())
}

/// `meta W.qvw [KEY]`: every meta line, or KEY's value (exit 1 when absent).
pub fn meta(f: &Flags) -> Result<()> {
    f.done(&[])?;
    let p = f.free.first().context("the .qvw")?;
    let ck = Checkpoint::load(p.as_ref()).with_context(|| p.clone())?;
    match f.free.get(1) {
        Some(k) => println!("{}", ck.meta(k).with_context(|| format!("no {k} in {p}"))?),
        None => ck.meta.iter().for_each(|(k, v)| println!("{k}={v}")),
    }
    Ok(())
}

/// `verify --weights W.qvw [--device cuda:0] [--path tc] [--rows 8000] [--mask M --up U] [DATA]`: the
/// checkpoint through qv-nn (its masks, or band R=1) and through the device on the loader's first batch
/// (unaugmented, cut to `rows` fbank rows): finite, how close, the CTC loss of each. PASS needs finite
/// log-probs, the same arg max on 98% of frames and the losses within 2%.
pub fn verify(f: &Flags) -> Result<()> {
    let (t, dirs, bench) = data_args(f)?;
    let w: PathBuf = f.opt("weights")?.context("--weights")?;
    let (device, gpath, rows): (String, String, usize) = (f.get("device", "cpu".into())?, f.get("path", "tc".into())?, f.get("rows", 8000)?);
    let (mask, up): (Option<String>, Option<String>) = (f.opt("mask")?, f.opt("up")?);
    let threads: usize = f.get("threads", 2)?;
    f.done(&[BURN_ONLY.as_slice(), &SCHEDULE, &["r", "r-weights", "producers", "noise-bank", "dir", "accum", "ckpt-every", "log-every", "max-rss-mb", "band", "split", "kd", "kd-lag", "kd-delay", "teacher", "teacher-mask", "teacher-up", "warmup", "anneal-hours"], &qv_data::stages::FLAGS].concat())?;
    let ck = Checkpoint::load(&w).with_context(|| w.display().to_string())?;
    let norm = norm_of(&ck)?;
    let (mut net, ps) = load(&ck, None)?;
    let ms = masks(&ck, mask, up, band(&net.cfg, 1))?;
    (net.cfg.mask, net.cfg.up) = ms;
    let (corpus, _) = x6_corpus(&t, &dirs, &bench)?;
    let seed = t.seed.unwrap_or(8);
    let b = std::thread::scope(|s| -> Result<Batch> {
        let rx = x6::prefetch(s, &corpus, &norm, (t.max_frames, seed, 0, 1), |_| false);
        Ok(rx[0].recv().context("the loader stopped")?.1)
    })?;
    let b = crop(&b, rows);
    let pool = Pool::new(threads);
    let cx = Cx::new(Some(&pool));
    let mut st = State::eval();
    let segs = b.segs();
    net.forward(&cx, &ps.data, &b.feats, &segs, Drop::OFF, &mut st);
    let cpu = st.lp.to_vec();
    let c = net.cfg.classes;
    let loss = |lp: &[f32]| ctc_loss(&cx, lp, c, &st.segs, &b.items, 1.0, None).loss;
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    println!("{}: {} | {} items, {} rows, {} frames | masks {} {}", w.display(), meta_line(&ck), b.items.len(), b.rows(), cpu.len() / c, ms.0.text(), up_text(ms.1));
    println!("cpu: finite {} loss {:.4}", finite(&cpu), loss(&cpu));
    let mut ok = finite(&cpu) && loss(&cpu).is_finite();
    if let Some(e) = open_exec(&device)? {
        let gp = if gpath == "simt" { GPath::Simt } else { GPath::Tc };
        let mut m = qv_nn_gpu::net::Model::new(e.as_ref(), net.cfg, &ps.data, gp, None).map_err(|e| anyhow!("{e}"))?;
        m.forward(&b.feats, &segs, Drop::OFF).map_err(|e| anyhow!("{e}"))?;
        let dev = m.lp().map_err(|e| anyhow!("{e}"))?;
        let am = |v: &[f32]| v.chunks(c).map(|r| (0..c).max_by(|&i, &j| r[i].total_cmp(&r[j])).unwrap()).collect::<Vec<_>>();
        let same = am(&cpu).iter().zip(am(&dev)).filter(|(a, b)| **a == *b).count() as f64 / (cpu.len() / c).max(1) as f64;
        let worst = cpu.iter().zip(&dev).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0f32, f32::max);
        let (lc, ld) = (loss(&cpu), loss(&dev));
        println!("device {device} {gpath}: finite {} loss {ld:.4} | arg max agrees on {:.2}% of frames, worst rel diff {worst:.3e}, loss rel diff {:.2e}", finite(&dev), 100.0 * same, (ld - lc).abs() / lc.abs().max(1e-9));
        ok &= finite(&dev) && same >= 0.98 && (ld - lc).abs() <= 0.02 * lc.abs().max(1e-9);
    }
    println!("{}", if ok { "VERIFY PASS" } else { "VERIFY FAIL" });
    anyhow::ensure!(ok, "verify failed");
    Ok(())
}

fn meta_line(ck: &Checkpoint) -> String {
    ["step", "nn.mask", "nn.up", "nn.kd", "averaged.steps", "nn.init"].iter().filter_map(|k| ck.meta(k).map(|v| format!("{k}={v}"))).collect::<Vec<_>>().join(" ")
}

/// The first items of `b` whose rows sum to at most `rows` (at least one).
fn crop(b: &Batch, rows: usize) -> Batch {
    let mut n = 1;
    while n < b.items.len() && b.items[..=n].iter().map(|i| i.rows).sum::<usize>() <= rows {
        n += 1;
    }
    let r: usize = b.items[..n].iter().map(|i| i.rows).sum();
    Batch { n_mels: b.n_mels, feats: b.feats[..r * b.n_mels].to_vec(), items: b.items[..n].to_vec() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_weights_have_plain_norms_and_the_device_head_widths() {
        let cfg = Config { d: 48, heads: 1, ff: 96, n_outer: 1, n_inner: 1, ..Config::default() };
        let (mut ps, _) = layout(&cfg);
        init_random(&mut ps, 2);
        fresh_norms(&mut ps);
        for s in &ps.specs {
            let v = &ps.data[s.offset..][..s.len];
            if s.name.ends_with("gamma") {
                assert!(v.iter().all(|&x| x == 1.0), "{}", s.name);
            } else if s.name.ends_with("beta") || s.name.ends_with("bias") {
                assert!(v.iter().all(|&x| x == 0.0), "{}", s.name);
            } else {
                assert!(v.iter().any(|&x| x != 0.0), "{}", s.name);
            }
        }
    }

    #[test]
    fn masks_come_from_flags_then_meta_then_the_default() {
        let mut ck = Checkpoint::default();
        let d = band(&Config::default(), 1);
        assert_eq!(masks(&ck, None, None, d).unwrap(), d);
        ck.set_meta("nn.mask", "wide:64:31");
        ck.set_meta("nn.up", "aligned");
        assert_eq!(masks(&ck, None, None, d).unwrap(), (MaskCfg::Wide { w: 64, r: 31 }, Up::Aligned));
        assert_eq!(masks(&ck, Some("full".into()), None, d).unwrap(), (MaskCfg::Full, Up::Aligned));
        assert!(masks(&ck, Some("wide".into()), None, d).is_err());
    }

    #[test]
    fn crop_keeps_whole_items() {
        use qv_nn::model::Item;
        let it = |rows| Item { rows, ..Default::default() };
        let b = Batch { n_mels: 2, feats: vec![0.0; 2 * 60], items: vec![it(10), it(20), it(30)] };
        assert_eq!(crop(&b, 35).items.len(), 2);
        assert_eq!(crop(&b, 5).items.len(), 1);
        assert_eq!(crop(&b, 1000).feats.len(), 120);
    }
}
