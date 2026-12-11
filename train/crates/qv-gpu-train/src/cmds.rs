//! The data commands: reference, prep, the bench list, the X6 table and batch dumps.
use anyhow::{Context, Result};
use qv_data::args::{BURN_ONLY, SCHEDULE};
use qv_data::data::{Corpus, Loader, qv_model_frames};
use qv_data::stages::{Curriculum, StageArgs, StageLoader};
use qv_data::{DataArgs, Flags, prep, x6};
use qv_nn::Checkpoint;
use qv_text::reference::Reference;
use std::path::PathBuf;

pub type Norm = (Vec<f32>, Vec<f32>);

fn load_ref(f: &Flags) -> Result<Reference> {
    let p: PathBuf = f.get("reference", "data/ref.json".into())?;
    Reference::load(&p).with_context(|| p.display().to_string())
}

pub fn prep(f: &Flags) -> Result<()> {
    let r = load_ref(f)?;
    let (out_dir, max_secs): (PathBuf, f32) = (f.get("out-dir", "data/feats".into())?, f.get("max-secs", 40.0)?);
    let (text, rec, labels): (String, String, Vec<String>) = (f.get("text-col", "text".into())?, f.get("reciter-col", "reciter".into())?, f.list("labels", "")?);
    f.done(&[])?;
    for s in &f.free {
        let s = PathBuf::from(s);
        prep::everyayah(&s, &out_dir.join(s.file_stem().context("shard name")?), &r, max_secs, &text, &rec, &labels)?;
    }
    Ok(())
}

/// Shards whose rows name their ayah by number (fawazahmed0/quran-audio).
pub fn prep_verses(f: &Flags) -> Result<()> {
    let r = load_ref(f)?;
    let (out_dir, max_secs): (PathBuf, f32) = (f.get("out-dir", "data/feats-qa".into())?, f.get("max-secs", 40.0)?);
    f.done(&[])?;
    for s in &f.free {
        let s = PathBuf::from(s);
        prep::by_verse(&s, &out_dir.join(s.file_stem().context("shard name")?), &r, max_secs)?;
    }
    Ok(())
}

/// The mean and spread of every mel band over a sample of the shards' frames, and the model's shapes: what a model
/// trained from random weights starts from (`init --norm-from`).
pub fn base(f: &Flags) -> Result<()> {
    use qv_audio::{fbank::N_MELS, store::Shard};
    // The bands above the band limit hardly move: a smaller spread would blow up any noise in them.
    const LEAST: f64 = 0.5;
    let out: PathBuf = f.opt("out")?.context("--out")?;
    f.done(&[])?;
    let (mut n, mut sum, mut sq) = (0u64, [0f64; N_MELS], [0f64; N_MELS]);
    for s in &f.free {
        let shard = Shard::open(&PathBuf::from(s).with_extension(""))?;
        for u in shard.index.iter().step_by(7) {
            for row in shard.feats(u).chunks(N_MELS) {
                n += 1;
                for (i, v) in row.iter().enumerate() {
                    let v = f64::from(v.to_f32());
                    sum[i] += v;
                    sq[i] += v * v;
                }
            }
        }
    }
    anyhow::ensure!(n > 100_000, "only {n} frames");
    let mean: Vec<f32> = sum.iter().map(|s| (s / n as f64) as f32).collect();
    let std: Vec<f32> = sum.iter().zip(sq).map(|(s, q)| (q / n as f64 - (s / n as f64).powi(2)).sqrt().max(LEAST) as f32).collect();
    let mut ck = Checkpoint::default();
    qv_nn::model::Config::default().to_meta(&mut ck);
    ck.insert("norm.mean", qv_nn::Tensor::from_slice(&[N_MELS], &mean));
    ck.insert("norm.std", qv_nn::Tensor::from_slice(&[N_MELS], &std));
    ck.save(&out)?;
    println!("{n} frames of {} shards: mean {:.2}..{:.2}, spread {:.2}..{:.2} -> {}", f.free.len(), mean.iter().fold(f32::MAX, |a, b| a.min(*b)), mean.iter().fold(f32::MIN, |a, b| a.max(*b)), std.iter().fold(f32::MAX, |a, b| a.min(*b)), std.iter().fold(f32::MIN, |a, b| a.max(*b)), out.display());
    Ok(())
}

pub fn prep_dir(f: &Flags) -> Result<()> {
    let r = load_ref(f)?;
    let (rec, out): (String, PathBuf) = (f.opt("reciter")?.context("--reciter")?, f.opt("out")?.context("--out")?);
    f.done(&[])?;
    let dir = f.free.first().context("the audio directory")?;
    let n = prep::ayah_dir(dir.as_ref(), &rec, &out, &r, 40.0)?;
    println!("{rec}: {n} ayahs -> {}", out.display());
    Ok(())
}

pub fn fetch_site(f: &Flags) -> Result<()> {
    let r = load_ref(f)?;
    let (out_dir, count): (PathBuf, usize) = (f.get("out-dir", "data/feats-site".into())?, f.get("count", 700)?);
    f.done(&[])?;
    std::fs::create_dir_all(&out_dir)?;
    for folder in &f.free {
        let stem = out_dir.join(folder);
        if stem.with_extension("json").exists() {
            println!("{folder}: exists");
            continue;
        }
        prep::everyayah_site(folder, count, &stem, &r, 40.0)?;
    }
    Ok(())
}

pub fn bench_list(f: &Flags) -> Result<()> {
    let out: Option<PathBuf> = f.opt("out")?;
    f.done(&[])?;
    let t = x6::bench_reciters()?.join("\n") + "\n";
    match out {
        Some(p) => std::fs::write(p, t)?,
        None => print!("{t}"),
    }
    Ok(())
}

/// The data flags of every data command; `own` are the command's own flags, read by the caller.
pub fn data_args(f: &Flags) -> Result<(DataArgs, Vec<String>, Vec<String>)> {
    let a = DataArgs::from_flags(f)?;
    let dirs: Vec<String> = f.list("dirs", &x6::X6.join(","))?;
    let bench = match f.opt::<PathBuf>("bench-list")? {
        Some(p) => x6::bench_list(&p)?,
        None => x6::bench_reciters()?,
    };
    Ok((a, dirs, bench))
}

/// --norm (norm.json or a .qvw), else the --init checkpoint's.
pub fn norm(f: &Flags) -> Result<Norm> {
    let p: PathBuf = match f.opt::<PathBuf>("norm")? {
        Some(p) => p,
        None => f.opt("init")?.context("--norm or --init: the fbank normalization")?,
    };
    if p.extension().is_some_and(|e| e == "json") {
        return Ok(serde_json::from_reader(std::fs::File::open(&p).with_context(|| p.display().to_string())?)?);
    }
    norm_of(&Checkpoint::load(&p).with_context(|| p.display().to_string())?)
}

pub fn norm_of(ck: &Checkpoint) -> Result<Norm> {
    let t = |n: &str| ck.get(n).map(|t| t.to_vec()).with_context(|| format!("no {n} in the checkpoint"));
    Ok((t("norm.mean")?, t("norm.std")?))
}

pub fn x6_corpus(a: &DataArgs, dirs: &[String], bench: &[String]) -> Result<(Corpus, String)> {
    let (c, table) = x6::open(a, dirs, bench)?;
    Ok((c, table))
}

pub fn data(f: &Flags) -> Result<()> {
    let (a, dirs, bench) = data_args(f)?;
    let (st, accum): (StageArgs, usize) = (StageArgs::from_flags(f)?, f.get("accum", 1)?);
    f.done(&[BURN_ONLY.as_slice(), &SCHEDULE].concat())?;
    let (c, table) = x6_corpus(&a, &dirs, &bench)?;
    println!("{table}");
    if !st.is_off() {
        println!("{}", Curriculum::new(&c, &st, a.max_frames, a.seed.context("--seed")?)?.describe(&c, accum.max(1)));
    }
    if st.per_batch > 0 {
        let mut l = Loader::over(&c, &c.train, (0, st.per_batch), a.max_frames, a.seed, 0);
        l.next_items();
        let who: Vec<usize> = l.plan().iter().map(|b| b.iter().map(|it| x6::key(&c.shards[it.key.0].index[it.key.1].reciter)).collect::<std::collections::HashSet<_>>().len()).collect();
        let mean = who.iter().sum::<usize>() as f64 / who.len().max(1) as f64;
        println!("reader-coherent batches: epoch 0 of the whole list, {} batches, at most {} reciters (x6::key) a batch, {mean:.2} on average", who.len(), who.iter().max().unwrap_or(&0));
    }
    Ok(())
}

/// Batches `from..from+n` as `<out>/batch-<g>.qvw`: the X6 loader's (nn-train's), or with --export-step
/// `qv export-step --batch-only`'s (the plain corpus of --feats, odd model lengths cut).
pub fn batches(f: &Flags) -> Result<()> {
    let (a, dirs, bench) = data_args(f)?;
    let (out, from, n, producers): (PathBuf, usize, usize, usize) = (f.opt("out")?.context("--out")?, f.get("from", 0)?, f.get("n", 1)?, f.get("producers", 2)?);
    let (norm, like_export, st) = (norm(f)?, f.has("export-step"), StageArgs::from_flags(f)?);
    f.done(&[BURN_ONLY.as_slice(), &SCHEDULE].concat())?;
    anyhow::ensure!(st.is_off() || !like_export, "--export-step has no curriculum");
    std::fs::create_dir_all(&out)?;
    let seed = a.seed.context("--seed")?;
    let write = |g: usize, b: &qv_nn::model::Batch, pause_w: f32| -> Result<()> {
        let mut ck = Checkpoint::default();
        b.write(&mut ck, "batch.");
        ck.set_meta("pause_w", pause_w);
        ck.set_meta("batch", g);
        ck.set_meta("seed", seed.to_string());
        let p = out.join(format!("batch-{g}.qvw"));
        ck.save(&p)?;
        println!("batch {g}: {} items, {} rows -> {}", b.items.len(), b.rows(), p.display());
        Ok(())
    };
    if like_export {
        let c = qv_data::open_corpus(&a)?;
        let pause_w = c.pause_blank.map_or(0.0, |p| p.0);
        for g in from..from + n {
            let mut loader = Loader::new(&c, a.max_frames, Some(seed), g);
            let (g, items, _) = loader.next_items().context("the plan has no batch")?;
            let mut batch = loader.build(g, &items, &norm, !a.no_aug);
            for l in &mut batch.lens {
                let m = qv_model_frames(*l);
                if m % 2 == 1 {
                    *l = 4 * (m - 1) + 3;
                }
            }
            write(g, &x6::to_nn(&batch), pause_w)?;
        }
        return Ok(());
    }
    let (c, _) = x6_corpus(&a, &dirs, &bench)?;
    let pause_w = c.pause_blank.map_or(0.0, |p| p.0);
    let (aug, light) = (!a.no_aug, a.light_aug_steps);
    let cur = if st.is_off() { None } else { Some(Curriculum::new(&c, &st, a.max_frames, seed)?) };
    std::thread::scope(|s| -> Result<()> {
        let (c, mf) = (&c, a.max_frames);
        let rx = match &cur {
            None => x6::prefetch(s, c, &norm, (mf, seed, from, producers), move |g| aug && g >= light),
            Some(cur) => x6::prefetch_from(s, &norm, (from, producers), move |g| StageLoader::new(c, cur, mf, seed, g), move |g| aug && g >= light),
        };
        for k in 0..n {
            let (g, b) = rx[k % rx.len()].recv().context("the loader stopped")?;
            anyhow::ensure!(g == from + k, "batch {g} where {} was due", from + k);
            write(g, &b, pause_w)?;
        }
        Ok(())
    })
}
