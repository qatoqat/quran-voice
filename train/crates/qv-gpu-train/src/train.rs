//! qv nn-train's loop (banded mask, R drawn per step, shifted U-Net, train.rs's schedule, AdamW,
//! checkpoints that resume bit for bit) on qv-nn's CPU trainer or qv-nn-gpu's device one. Round 2:
//! `--mask wide:W:R|full|chunk:S:L --up aligned` trains with one fixed mask (an offline teacher; no R
//! draw), and `--kd W --teacher T.qvw [--kd-lag L --kd-delay D --teacher-mask M --teacher-up U]` adds
//! frame distillation toward T's log-probs on each (augmented) batch, T run frozen beside the student.
use crate::ckpt::{Acc, fnv64, prune};
use crate::teach::{Teacher, masks, open_exec};
use crate::cmds::{data_args, norm_of, x6_corpus};
use anyhow::{Context, Result, anyhow};
use qv_data::args::BURN_ONLY;
use qv_data::stages::{Curriculum, StageArgs, StageLoader};
use qv_data::{Flags, x6};
use qv_nn::model::sched::{RDraw, Schedule, drop_seed};
use qv_nn::model::train::{StepOut, Trainer, load};
use qv_nn::model::loss::Kd;
use qv_nn::model::{Batch, Drop, MaskCfg, parse_up, up_text};
use qv_nn::ops::unet::Up;
use qv_nn::{AdamWConfig, Checkpoint, Cx, Pool};
use qv_nn_gpu::{Exec, Path as GPath};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

enum Tr<'e> {
    Cpu(Box<Trainer>),
    Gpu(Box<qv_nn_gpu::train::Trainer<'e>>),
}

impl Tr<'_> {
    fn set_mask(&mut self, m: MaskCfg) {
        match self {
            Tr::Cpu(t) => t.net.cfg.mask = m,
            Tr::Gpu(t) => t.m.cfg.mask = m,
        }
    }
    fn set_kd(&mut self, k: Option<Kd>) {
        match self {
            Tr::Cpu(t) => t.kd = k,
            Tr::Gpu(t) => t.kd = k,
        }
    }
    fn step(&mut self, cx: &Cx, pool: &Pool, parts: &[(&Batch, Drop)], teacher: &[&[f32]], lr: f32) -> Result<StepOut> {
        match self {
            Tr::Cpu(t) => Ok(t.step_kd(cx, Some(pool), parts, teacher, lr)),
            Tr::Gpu(t) => t.step_kd(cx, parts, teacher, lr).map_err(|e| anyhow!("{e}")),
        }
    }
    /// The loss scale and the steps skipped on overflow so far (the CPU trainer never skips).
    fn scale(&self) -> (f32, u64) {
        match self {
            Tr::Cpu(_) => (1.0, 0),
            Tr::Gpu(t) => (t.scale, t.skipped),
        }
    }
    fn save(&self, ck: &mut Checkpoint) -> Result<()> {
        match self {
            Tr::Cpu(t) => Ok(t.save(ck)),
            Tr::Gpu(t) => t.save(ck).map_err(|e| anyhow!("{e}")),
        }
    }
    fn restore(&mut self, ck: &Checkpoint) -> Result<()> {
        match self {
            Tr::Cpu(t) => Ok(t.restore(ck)?),
            Tr::Gpu(t) => t.restore(ck).map_err(|e| anyhow!("{e}")),
        }
    }
}

/// /proc/self/status's VmRSS, RssAnon, RssFile, VmHWM in MB.
fn rss_mb() -> [f64; 4] {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    ["VmRSS:", "RssAnon:", "RssFile:", "VmHWM:"].map(|k| s.lines().find_map(|l| l.strip_prefix(k)).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok()).map_or(f64::NAN, |kb| kb / 1024.0))
}

fn save(dir: &Path, tr: &Tr, init: &Checkpoint, meta: &[(&str, String)]) -> Result<PathBuf> {
    let mut ck = Checkpoint::default();
    tr.save(&mut ck)?;
    for n in ["norm.mean", "norm.std"] {
        ck.insert(n, init.get(n).context("norm")?.clone());
    }
    meta.iter().for_each(|(k, v)| ck.set_meta(k, v));
    let step = meta.iter().find(|m| m.0 == "step").context("step")?.1.clone();
    let path = dir.join(format!("ckpt-{step}.qvw"));
    ck.save(&dir.join("ckpt.part"))?;
    std::fs::rename(dir.join("ckpt.part"), &path)?;
    std::fs::write(dir.join("step.part"), &step)?;
    std::fs::rename(dir.join("step.part"), dir.join("step"))?;
    Ok(path)
}

pub fn run(f: &Flags) -> Result<()> {
    let (t, dirs, bench) = data_args(f)?;
    let dir: PathBuf = f.opt("dir")?.context("--dir")?;
    let (rs, rw): (Vec<usize>, Vec<f64>) = (f.list("r", "1,2")?, f.list("r-weights", "")?);
    let (band, threads, producers): (usize, usize, usize) = (f.get("band", 64)?, f.get("threads", 6)?, f.get("producers", 2)?);
    let (ckpt_every, log_every, max_rss): (usize, usize, f64) = (f.get("ckpt-every", 500)?, f.get("log-every", 10)?, f.get("max-rss-mb", 3072.0)?);
    let (keep_newest, keep_every): (usize, usize) = (f.get("keep-newest", 0)?, f.get("keep-every", 0)?);
    let k: usize = f.get::<usize>("accum", 1)?.max(1);
    let (steps, lr0, warmup, anneal): (usize, f64, usize, Option<f64>) = (f.get("steps", 20000)?, f.get("lr", 8e-4)?, f.get("warmup", 2000)?, f.opt("anneal-hours")?);
    let (init_path, resume, data_only): (Option<PathBuf>, bool, bool) = (f.opt("init")?, f.has("resume"), f.has("data-only"));
    let (device, gpath, split): (String, String, Option<usize>) = (f.get("device", "cpu".into())?, f.get("path", "tc".into())?, f.opt("split")?);
    let (mask_s, up_s): (String, String) = (f.get("mask", "band".into())?, f.get("up", "shifted".into())?);
    let kd = Kd { weight: f.get("kd", 0.0)?, lag: f.get("kd-lag", 2)?, delay: f.get("kd-delay", 0)? };
    let (teacher_path, tmask, tup): (Option<PathBuf>, Option<String>, Option<String>) = (f.opt("teacher")?, f.opt("teacher-mask")?, f.opt("teacher-up")?);
    anyhow::ensure!((kd.weight > 0.0) == teacher_path.is_some(), "--kd W > 0 and --teacher T.qvw go together");
    let st = StageArgs::from_flags(f)?;
    f.done(&BURN_ONLY)?;
    let seed = t.seed.context("--seed: a run is a function of (seed, step)")?;
    std::fs::create_dir_all(&dir)?;
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("log.txt"))?;
    let mut say = |s: String| {
        println!("{s}");
        let _ = writeln!(log, "{s}");
    };
    let (corpus, table) = x6_corpus(&t, &dirs, &bench)?;
    std::fs::write(dir.join("data.txt"), &table)?;
    say(table);
    let cur = if st.is_off() { None } else { Some(Curriculum::new(&corpus, &st, t.max_frames, seed)?) };
    if let Some(c) = &cur {
        say(c.describe(&corpus, k));
        anyhow::ensure!(*c.starts.last().unwrap() < steps * k, "the named stages take {} batches of the run's {}", c.starts.last().unwrap(), steps * k);
    }
    let stage_meta = cur.as_ref().map(Curriculum::meta);
    let switch_meta = corpus.switch.map(|s| s.text());
    if data_only {
        return Ok(());
    }
    let init_path = init_path.context("--init: the starting .qvw")?;
    let init = Checkpoint::load(&init_path).with_context(|| init_path.display().to_string())?;
    let norm = norm_of(&init)?;
    let (mut net, ps) = load(&init, None)?;
    let at = net.cfg.n_outer + net.cfg.n_inner;
    let draw = RDraw::new(rs, rw, band, at).map_err(anyhow::Error::msg)?;
    // One fixed mask (a teacher's) instead of the band with R drawn per step.
    let fixed = match mask_s.as_str() {
        "band" => None,
        m => Some(MaskCfg::parse(m).map_err(anyhow::Error::msg)?),
    };
    let up = parse_up(&up_s).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(fixed.is_some() || up == Up::Shifted, "--up aligned reads a frame ahead: only with a fixed --mask (a teacher)");
    anyhow::ensure!(!(matches!(fixed, Some(MaskCfg::Band { .. })) && up == Up::Aligned), "--mask band with --up aligned reads a frame ahead of the band: not causal, and a band checkpoint reads as causal");
    (net.cfg.up, net.cfg.mask) = (up, fixed.unwrap_or(draw.mask(draw.rs[0])));
    let dropout = net.cfg.dropout;
    let (net_classes, net_mels) = (net.cfg.classes, net.cfg.n_mels);
    let pause_w = corpus.pause_blank.map_or(0.0, |p| p.0 as f64);
    let exec: Option<Box<dyn Exec>> = open_exec(&device)?;
    let gp = match gpath.as_str() {
        "tc" => GPath::Tc,
        "simt" => GPath::Simt,
        p => anyhow::bail!("--path {p}: tc or simt"),
    };
    let mut tr = match &exec {
        None => Tr::Cpu(Box::new(Trainer::new(net, ps, AdamWConfig::default(), pause_w))),
        Some(e) => Tr::Gpu(Box::new(qv_nn_gpu::train::Trainer::new(e.as_ref(), net.cfg, ps, AdamWConfig::default(), pause_w, gp, split).map_err(|e| anyhow!("{e}"))?)),
    };
    // The teacher: its own masks (flags, else its nn.mask/nn.up, else G-B's chunk 8/8 aligned, X7's).
    let mut teacher = match &teacher_path {
        None => None,
        Some(p) => {
            let tck = Checkpoint::load(p).with_context(|| p.display().to_string())?;
            anyhow::ensure!(tmask.is_some() || tck.meta("nn.mask").is_some() || tck.meta("nn.band").is_none(), "{}: a band student (nn.band, R drawn): give --teacher-mask band:W:R:AT", p.display());
            let ms = masks(&tck, tmask.clone(), tup.clone(), (MaskCfg::Chunk { size: 8, left: 8 }, Up::Aligned))?;
            drop(tck);
            let (t, tcfg) = Teacher::open(p, ms, &norm, exec.as_deref(), gp)?;
            anyhow::ensure!(tcfg.classes == net_classes && tcfg.n_mels == net_mels, "the teacher's units or mels are not the student's");
            say(format!("teacher {} ({} {}, d {} heads {} ff {}) | kd {} lag {} delay {}", p.display(), ms.0.text(), up_text(ms.1), tcfg.d, tcfg.heads, tcfg.ff, kd.weight, kd.lag, kd.delay));
            tr.set_kd(Some(kd));
            Some(t)
        }
    };
    let kd_meta = match &teacher_path {
        None => None,
        Some(p) => Some(format!("{},{},{},{}#{:016x}", kd.weight, kd.lag, kd.delay, p.display(), fnv64(p)?)),
    };
    let mask_meta = fixed.map(|m| (m.text(), up_text(up).to_string()));
    let (mut start, mut hours0) = (0, 0.0);
    if resume && dir.join("step").exists() {
        start = std::fs::read_to_string(dir.join("step"))?.trim().parse()?;
        let ck = Checkpoint::load(&dir.join(format!("ckpt-{start}.qvw")))?;
        anyhow::ensure!(ck.meta("seed") == Some(&seed.to_string()), "ckpt-{start} has seed {:?}, not {seed}", ck.meta("seed"));
        anyhow::ensure!(ck.meta("nn.accum").unwrap_or("1") == k.to_string(), "ckpt-{start} has accum {:?}", ck.meta("nn.accum"));
        anyhow::ensure!(ck.meta("nn.mask") == mask_meta.as_ref().map(|m| m.0.as_str()), "ckpt-{start} has mask {:?}", ck.meta("nn.mask"));
        anyhow::ensure!(ck.meta("data.stages") == stage_meta.as_deref(), "ckpt-{start} has stages {:?}", ck.meta("data.stages"));
        anyhow::ensure!(ck.meta("data.switch") == switch_meta.as_deref(), "ckpt-{start} has switch {:?}", ck.meta("data.switch"));
        anyhow::ensure!(ck.meta("nn.kd").map(|v| v.rsplit_once(',').map_or(v, |x| x.0)) == kd_meta.as_ref().map(|v| v.rsplit_once(',').map_or(v.as_str(), |x| x.0)), "ckpt-{start} has kd {:?}", ck.meta("nn.kd"));
        tr.restore(&ck)?;
        hours0 = ck.meta("hours").and_then(|h| h.parse().ok()).unwrap_or(0.0);
        say(format!("resumed at step {start} ({hours0:.3} h) from ckpt-{start}.qvw, loss scale {} ({} skipped)", tr.scale().0, tr.scale().1));
    }
    let sched = Schedule { lr: lr0, warmup, steps, anneal_hours: anneal };
    say(format!(
        "init {} | {} | dropout {dropout}, pause blank {pause_w} | lr {lr0} warmup {warmup} steps {steps} | max_frames {} x {k} seed {seed} threads {threads} producers {producers} | device {device} path {gpath}",
        init_path.display(),
        match fixed {
            None => format!("band {band} R {:?} weights {:?} at block {at}, shifted U-Net", draw.rs, draw.weights),
            Some(m) => format!("fixed mask {} ({} U-Net), no R draw", m.text(), up_text(up)),
        },
        t.max_frames
    ));
    let pool = Pool::new(threads);
    let cx = Cx::new(Some(&pool));
    let (aug, light) = (!t.no_aug, t.light_aug_steps);
    let started = Instant::now();
    std::thread::scope(|s| -> Result<()> {
        let augf = move |g: usize| aug && g / k >= light;
        let (corpus, mf) = (&corpus, t.max_frames);
        let rx = match &cur {
            None => x6::prefetch(s, corpus, &norm, (mf, seed, start * k, producers), augf),
            Some(c) => x6::prefetch_from(s, &norm, (start * k, producers), move |g| StageLoader::new(corpus, c, mf, seed, g), augf),
        };
        let (mut acc, mut tick) = (Acc::default(), Instant::now());
        let mut end = format!("steps {steps}");
        for step in start..steps {
            if let Some(i) = cur.as_ref().and_then(|c| c.starts.iter().position(|&b| b / k == step)) {
                say(format!("stage {} from batch {} (step {step})", i + 1, cur.as_ref().unwrap().starts[i]));
            }
            let tw = Instant::now();
            let mut bs = Vec::with_capacity(k);
            for g in step * k..(step + 1) * k {
                let (got, b) = rx[(g - start * k) % rx.len()].recv().context("the loader stopped")?;
                anyhow::ensure!(got == g, "batch {got} where {g} was due");
                bs.push((b, Drop { p: dropout, seed: drop_seed(seed, g) }));
            }
            acc.wait += tw.elapsed().as_secs_f64();
            let r = if fixed.is_some() { 0 } else { draw.r_at(seed, step) };
            tr.set_mask(fixed.unwrap_or(draw.mask(r)));
            let tt = Instant::now();
            let tlps = match teacher.as_mut() {
                Some(t) => bs.iter().map(|(b, _)| t.run(&cx, b)).collect::<Result<Vec<_>>>()?,
                None => vec![],
            };
            acc.teacher += tt.elapsed().as_secs_f64();
            let tl: Vec<&[f32]> = tlps.iter().map(|v| v.as_slice()).collect();
            let lr = sched.lr_at(step, hours0 + started.elapsed().as_secs_f64() / 3600.0);
            let parts: Vec<_> = bs.iter().map(|(b, d)| (b, *d)).collect();
            let skipped = tr.scale().1;
            let out = tr.step(&cx, &pool, &parts, &tl, lr as f32)?;
            acc.add(&out, bs.iter().map(|b| b.0.rows()).sum(), r);
            acc.skipped += (tr.scale().1 - skipped) as usize;
            if (step + 1) % log_every == 0 || step + 1 == steps {
                let mem = rss_mb();
                say(acc.line(step + 1, lr, tick.elapsed().as_secs_f64(), mem, tr.scale()));
                (acc, tick) = (Acc::default(), Instant::now());
                anyhow::ensure!(mem[1] <= max_rss, "anonymous RSS {:.0} MB over --max-rss-mb", mem[1]);
            }
            if (step + 1) % 25 == 0 {
                corpus.shards.iter().for_each(|sh| sh.release());
            }
            // With --anneal-hours the run ends where the cosine does (the LR floor), whatever --steps says.
            let annealed = step + 1 > warmup && anneal.is_some_and(|h| hours0 + started.elapsed().as_secs_f64() / 3600.0 >= h);
            if (step + 1) % ckpt_every == 0 || step + 1 == steps || annealed {
                let hours = hours0 + started.elapsed().as_secs_f64() / 3600.0;
                let rs = draw.rs.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(",");
                let mut meta = vec![("step", (step + 1).to_string()), ("hours", format!("{hours:.5}")), ("seed", seed.to_string()), ("nn.accum", k.to_string())];
                match &mask_meta {
                    None => meta.extend([("nn.band", band.to_string()), ("nn.r", rs), ("nn.up", "shifted".into())]),
                    Some((m, u)) => meta.extend([("nn.mask", m.clone()), ("nn.up", u.clone())]),
                }
                if let Some(v) = &kd_meta {
                    meta.push(("nn.kd", v.clone()));
                }
                if let Some(v) = &switch_meta {
                    meta.push(("data.switch", v.clone()));
                }
                if let Some(v) = &stage_meta {
                    meta.push(("data.stages", v.clone()));
                }
                say(format!("saved {}", save(&dir, &tr, &init, &meta)?.display()));
                let gone = prune(&dir, keep_newest, keep_every)?;
                if gone > 0 {
                    say(format!("pruned {gone} checkpoints (keeping the newest {keep_newest} and every {keep_every})"));
                }
                tick = Instant::now();
            }
            if annealed {
                end = format!("anneal {:?} h at step {}", anneal, step + 1);
                break;
            }
        }
        // run-gpu.sh averages an arm only when it ended here, not under its timeout.
        std::fs::write(dir.join("done"), format!("{end}\n"))?;
        say(format!("done: {end}"));
        Ok(())
    })
}
