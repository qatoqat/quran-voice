//! qv-nn's training data: the plan's X6 list (public shards only) through the corpus, with every
//! recording a bench scores taken out by the names the bench code itself uses, and batches built ahead on
//! producer threads, each a function of (seed, batch index) whatever the number of producers.
use crate::args::DataArgs;
use crate::data::{Batch as DataBatch, Corpus, Loader};
use crate::exclude::Exclude;
pub use crate::held::{HELD, HELD_OUT, dropped_as, held_out_like, key, matches, with_held_out};
use crate::stages::Source;
use anyhow::{Context, Result};
use qv_nn::model::{Batch, Item};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::mpsc::{Receiver, sync_channel};

/// qv latency_truth's bench sets: the Abdal eval files, the EveryAyah bench folders, the long sets.
pub const ABDAL: [&str; 4] = ["001", "036", "067", "078"];
pub const EVERYAYAH: [&str; 3] = ["Muhammad_Jibreel_64kbps", "Khaalid_Abdullaah_al-Qahtaanee_192kbps", "Ayman_Sowaid_64kbps"];
pub const LONG_SETS: [&str; 3] = ["test2", "test3", "fresh"];
/// The amateur bench's tlog shards (test, dev).
pub const AMATEUR_TEST: [u16; 4] = [21, 41, 61, 72];
pub const AMATEUR_DEV: [u16; 2] = [50, 68];

/// feats-c pro, data/feats, zaib, site, then the public tlog shards; a shard file in two folders is read once.
pub const X6: [&str; 6] = ["data/feats-c/pro", "data/feats", "data/feats-zaib", "data/feats-site", "data/feats-c/tlog", "data/feats-tlog"];
/// Reciters of the validation splits (the dev tlog shards are relabelled so).
const DEV_RECITERS: [&str; 1] = ["tlogdev"];
/// Every reciter a bench scores, as the benches name them: the onset set and the scenario, drift and hold
/// benches (EveryAyah folders), Abdal (eval-pointer, onset set), the long sets' readers, and dev. Read
/// from data/; `bench_list` reads the same names from a file where data/ has no benches (Kaggle).
pub fn bench_reciters() -> Result<Vec<String>> {
    let mut out: Vec<String> = EVERYAYAH.iter().map(|s| s.to_string()).collect();
    for n in ABDAL {
        let p = format!("data/eval/abdal/{n}.json");
        let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(&p).with_context(|| p.clone())?)?;
        out.push(v["metadata"]["reciter"].as_str().with_context(|| format!("{p}: no metadata.reciter"))?.to_string());
    }
    for set in LONG_SETS {
        for r in std::fs::read_dir(Path::new("data").join(set)).with_context(|| format!("data/{set}"))?.flatten() {
            out.push(r.file_name().to_string_lossy().into_owned());
        }
    }
    if let Ok(dev2) = std::fs::read_dir("data/dev2") {
        out.extend(dev2.flatten().filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().into_owned()));
    }
    out.extend(DEV_RECITERS.iter().map(|s| s.to_string()));
    Ok(with_held_out(&out))
}

/// `bench_reciters` as written one per line (`qv-gpu-train bench-list`).
pub fn bench_list(path: &Path) -> Result<Vec<String>> {
    let t = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    Ok(t.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect())
}

/// Shard files the amateur benches read (tlog test and dev), by stem.
fn bench_shards() -> Vec<String> {
    AMATEUR_TEST.iter().chain(&AMATEUR_DEV).map(|n| format!("clean-{n:05}")).collect()
}

const EXCLUDED: &str = "exclude list (--exclude)";

/// Switched items of epoch 0 that the --switch gate builds and compares row by row.
const SWITCH_BUILT: usize = 300;

/// Name parts too common to suggest the same person.
const COMMON: [&str; 13] = ["murattal", "abdul", "abdullah", "abdullaah", "abdallah", "muhammad", "mohammad", "mohammed", "mohamed", "ahmed", "ahmad", "abdulrahman", "learner"];

/// Letter-only openings, whose units are long madds (run-g.sh's pace filter).
const LETTERS: [u16; 19] = [2, 3, 7, 19, 20, 26, 28, 29, 30, 31, 32, 36, 40, 41, 42, 43, 44, 45, 46];

/// run-g.sh's pace filter: a phone clip whose length per unit is implausible is cut or mislabelled.
fn pace_ok(u: &qv_audio::store::Utt, units: usize) -> bool {
    let letters = u.ayah_from == u.ayah_to && ((u.ayah_from == 1 && LETTERS.contains(&u.surah)) || (u.surah, u.ayah_from) == (42, 2));
    let per = u.frames as f64 * 0.01 / units.max(1) as f64;
    (0.10..=if letters { 1.5 } else { 0.35 }).contains(&per)
}

/// The X6 corpus with train.rs's flags (`a.feats` is replaced by `dirs`) less `bench`'s reciters, `--exclude`'s
/// utterances and `--exclude-reciters`, and the hour table and exclusions.
pub fn open(a: &DataArgs, dirs: &[String], bench: &[String]) -> Result<(Corpus, String)> {
    let bench = with_held_out(bench);
    let shards = bench_shards();
    let exclude = a.exclude.as_deref().map(Exclude::load).transpose()?;
    let drop_reciters: Vec<String> = a.exclude_reciters.iter().map(|r| key(r)).collect();
    let mut a = a.clone();
    a.feats = dirs.join(",").into();
    a.valid_reciters = DEV_RECITERS.iter().map(|s| s.to_string()).collect();
    let mut c = crate::corpus::open_corpus(&a)?;
    c.mixing.context("nn-train needs train.rs's pauses (--edge-pause)")?;
    let file = |s: usize| c.stems[s].file_name().unwrap().to_string_lossy().into_owned();
    let mut seen = HashSet::new();
    let first: Vec<bool> = (0..c.stems.len()).map(|s| seen.insert(file(s))).collect();
    let listed = exclude.as_ref().map(|e| e.find((0..c.stems.len()).map(|s| (s, c.stems[s].clone(), &c.shards[s].index[..]))));
    // (source dir, reciter) -> [train frames, utterances]; why else -> frames.
    let mut kept: BTreeMap<(String, String), [usize; 2]> = BTreeMap::new();
    let mut dropped: BTreeMap<String, usize> = BTreeMap::new();
    let mut near: BTreeMap<String, String> = BTreeMap::new();
    let (mut held_frames, mut dropped_reciters) = ([0usize; HELD.len()], 0);
    let mut train = Vec::new();
    for &(s, u) in &c.train {
        let x = &c.shards[s].index[u];
        let why = if !first[s] {
            Some(format!("duplicate shard {}", file(s)))
        } else if shards.iter().any(|b| c.stems[s].file_stem().is_some_and(|f| f.to_string_lossy() == *b)) {
            Some(format!("bench shard {}", file(s)))
        } else if let Some(b) = dropped_as(&x.reciter, &bench) {
            Some(format!("bench reciter {} (= {b})", x.reciter))
        } else if x.reciter == "tlog" && !pace_ok(x, c.units[s][u].len()) {
            Some("tlog pace filter".into())
        } else if drop_reciters.contains(&key(&x.reciter)) {
            dropped_reciters += 1;
            Some(format!("excluded reciter {} (--exclude-reciters)", x.reciter))
        } else if listed.as_ref().is_some_and(|f| f.keys.contains(&(s, u))) {
            Some(EXCLUDED.into())
        } else {
            None
        };
        if let Some(w) = why {
            if w.starts_with("bench reciter") {
                if let Some(i) = held_out_like(&x.reciter).and_then(|n| HELD.iter().position(|r| r.0 == n)) {
                    held_frames[i] += x.frames as usize;
                }
                if first[s] {
                    c.valid.push((s, u));
                }
            }
            *dropped.entry(w).or_default() += x.frames as usize;
            continue;
        }
        let dir = c.stems[s].parent().map_or(String::new(), |p| p.display().to_string());
        let who = if x.reciter.len() == 36 { "learner".to_string() } else { x.reciter.clone() };
        let e = kept.entry((dir, who.clone())).or_default();
        e[0] += x.frames as usize;
        e[1] += 1;
        let tokens = |n: &str| n.to_lowercase().split(|ch: char| !ch.is_ascii_alphabetic()).filter(|t| t.len() >= 5 && !COMMON.contains(t)).map(String::from).collect::<HashSet<_>>();
        if let Some(b) = bench.iter().find(|b| !tokens(&who).is_disjoint(&tokens(b))) {
            near.insert(who, b.clone());
        }
        train.push((s, u));
    }
    c.train = train;
    // Independent of the filter above: every training utterance's reciter against HELD's name tokens.
    let mut leaks: Vec<String> = c.train.iter().map(|&(s, u)| &c.shards[s].index[u].reciter).filter(|r| held_out_like(r).is_some()).cloned().collect();
    leaks.sort();
    leaks.dedup();
    anyhow::ensure!(leaks.is_empty(), "held-out readers still in training (name tokens): {leaks:?}");
    let scanned = c.train.iter().map(|&(s, u)| c.shards[s].index[u].reciter.as_str()).collect::<HashSet<_>>().len();
    let h = |f: usize| f as f64 / 360000.0;
    let mut t = format!("X6 training data: {} utterances, {:.1} h, from {}\n\nper source and reciter (h, utterances):\n", c.train.len(), h(kept.values().map(|v| v[0]).sum()), dirs.join(", "));
    let mut last = String::new();
    for ((dir, who), [f, n]) in &kept {
        if *dir != last {
            let tot: usize = kept.iter().filter(|((d, _), _)| d == dir).map(|(_, v)| v[0]).sum();
            t += &format!("{dir}: {:.2} h\n", h(tot));
            last = dir.clone();
        }
        t += &format!("  {who:<45} {:8.2} {n:7}\n", h(*f));
    }
    t += "\nexcluded from training (h):\n";
    for (why, f) in &dropped {
        t += &format!("  {why:<70} {:8.2}\n", h(*f));
    }
    t += &format!("\nbench reciters (latency_truth ABDAL/EVERYAYAH/LONG_SETS, data/eval/abdal metadata, dev): {}\nbench shards (amateur test/dev): {}\nvalidation split (never trained; with the bench reciters' utterances, nn-loss --held-out): {} utterances, {:.1} h\n", bench.join(", "), shards.join(", "), c.valid.len(), h(c.valid.iter().map(|&k| c.frames(k)).sum()));
    t += &format!("kept reciters sharing a 5+ letter name token with a bench reciter (checked by hand): {near:?}\n");
    let held: Vec<String> = HELD.iter().zip(held_frames).map(|(r, f)| format!("{} {:.2} h", r.0, h(f))).collect();
    t += &format!("HELD-OUT CHECK PASS: {} training utterances of {scanned} reciters, none named like one of the {} held-out readers; dropped ({})\n", c.train.len(), HELD.len(), held.join(", "));
    if c.switch.is_some() {
        // --switch's partners against every rule above again, by the reader's name, the shard and the lists.
        let in_train: HashSet<(usize, usize)> = c.train.iter().copied().collect();
        let allowed = |k: (usize, usize)| -> std::result::Result<(), String> {
            let x = &c.shards[k.0].index[k.1];
            let stem = c.stems[k.0].file_stem().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
            match () {
                _ if !in_train.contains(&k) => Err("not in the training list".into()),
                _ if dropped_as(&x.reciter, &bench).is_some() || held_out_like(&x.reciter).is_some() => Err("a held-out or bench reader".into()),
                _ if shards.contains(&stem) => Err("a bench shard".into()),
                _ if drop_reciters.contains(&key(&x.reciter)) => Err("an excluded reciter (--exclude-reciters)".into()),
                _ if listed.as_ref().is_some_and(|f| f.keys.contains(&k)) => Err("on the exclude list".into()),
                _ => Ok(()),
            }
        };
        let mut l = Loader::new(&c, a.max_frames, a.seed, 0);
        l.next_items().context("--switch: no training batch")?;
        t += &format!("{}\n", c.switch_check(l.plan(), allowed, SWITCH_BUILT)?);
    }
    if let (Some(e), Some(f)) = (&exclude, &listed) {
        let d = h(dropped.get(EXCLUDED).copied().unwrap_or(0));
        t += &format!("exclude list {}: {} listed, {} found ({} at the listed index), {} missing; {d:.2} h dropped from training\n", e.path, e.len(), f.keys.len(), f.at_index, e.len() - f.keys.len());
        let moved: Vec<String> = f.moved.iter().map(|(s, n, at)| format!("{s} {at} of {n}")).collect();
        t += &format!("exclude list shards whose rows are not all at their listed index: {}\n", if moved.is_empty() { "none".into() } else { moved.join(", ") });
    }
    if !drop_reciters.is_empty() {
        let d: usize = dropped.iter().filter(|(w, _)| w.starts_with("excluded reciter")).map(|(_, f)| f).sum();
        t += &format!("exclude reciters {}: {dropped_reciters} utterances, {:.2} h dropped from training (kept for testing)\n", a.exclude_reciters.join(","), h(d));
    }
    if c.pack.any() {
        t += &format!("acoustic pack (data::pack): {:?}\n", c.pack);
    }
    Ok((c, t))
}

/// Batches `start..` built by `producers` threads, handed over in order; `aug(g)` says whether batch g is augmented.
pub fn prefetch<'s, 'c: 's>(
    scope: &'s std::thread::Scope<'s, '_>,
    corpus: &'c Corpus,
    norm: &'c (Vec<f32>, Vec<f32>),
    (max_frames, seed, start, producers): (usize, u64, usize, usize),
    aug: impl Fn(usize) -> bool + Send + Copy + 's,
) -> Vec<Receiver<(usize, Batch)>> {
    prefetch_from(scope, norm, (start, producers), move |g| Loader::new(corpus, max_frames, Some(seed), g), aug)
}

/// `prefetch` from any `Source`: `make(g)` starts one at batch g.
pub fn prefetch_from<'s, 'c: 's, S: Source + 'c>(
    scope: &'s std::thread::Scope<'s, '_>,
    norm: &'c (Vec<f32>, Vec<f32>),
    (start, producers): (usize, usize),
    make: impl Fn(usize) -> S + Send + Copy + 's,
    aug: impl Fn(usize) -> bool + Send + Copy + 's,
) -> Vec<Receiver<(usize, Batch)>> {
    (0..producers.max(1))
        .map(|k| {
            let (tx, rx) = sync_channel(1);
            let n = producers.max(1);
            scope.spawn(move || {
                let mut loader = make(start + k);
                while let Some((g, items, _)) = loader.next_items() {
                    let b = to_nn(&loader.build(g, &items, norm, aug(g)));
                    if tx.send((g, b)).is_err() {
                        return;
                    }
                    for _ in 1..n {
                        loader.next_items();
                    }
                }
            });
            rx
        })
        .collect()
}

/// A padded data.rs batch as qv-nn's packed one (export_step's `to_nn`).
pub fn to_nn(b: &DataBatch) -> Batch {
    const M: usize = qv_audio::fbank::N_MELS;
    let mut feats = Vec::new();
    let mut items = Vec::new();
    for i in 0..b.b {
        feats.extend_from_slice(&b.feats[i * b.t * M..(i * b.t + b.lens[i]) * M]);
        items.push(Item {
            rows: b.lens[i],
            targets: b.targets[i].clone(),
            loss_from: b.loss_from[i],
            free: b.free[i],
            clips: b.clips[i].iter().map(|c| (c.frames.clone(), c.units)).collect(),
            blank: b.blank[i].clone(),
        });
    }
    Batch { n_mels: M, feats, items }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_shards_are_the_amateur_sets() {
        assert_eq!(bench_shards(), ["clean-00021", "clean-00041", "clean-00061", "clean-00072", "clean-00050", "clean-00068"]);
    }

    /// run-gpu.sh's recipe plans pauses around one whole clip at 0.9-1.1x, and the trainer refuses the splicing flags.
    #[test]
    fn round2_recipe_never_splices() {
        let sh = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts/kaggle/run-gpu.sh")).unwrap();
        let flags = sh.split("FLAGS=\"").nth(1).and_then(|r| r.split('"').next()).unwrap();
        let args = |s: &str| std::iter::once("x").chain(s.split_whitespace()).map(String::from).collect::<Vec<_>>();
        let a = DataArgs::from_flags(&crate::Flags::parse(&args(flags), &crate::args::SWITCHES).unwrap()).unwrap();
        let m = crate::corpus::mixing(&a).unwrap().expect("pauses stay planned");
        assert!(m.edge_pause.0 > 0.0 && a.tempo == [0.9, 1.1], "{m:?} {:?}", a.tempo);
        // Two readers an item only in the arm that asks for it (the sw arm's X_sw), never in the shared recipe.
        assert!(a.switch.is_empty() && !flags.contains("--switch"), "{flags}");
        for bad in ["--context 0.4,2,6", "--concat 0.15", "--gap 20,160", "--gap-long 0.3,160,400,0.1,400,800"] {
            let f = crate::Flags::parse(&args(bad), &crate::args::SWITCHES).unwrap();
            DataArgs::from_flags(&f).unwrap();
            assert!(f.done(&crate::args::BURN_ONLY).is_err(), "{bad} accepted");
        }
    }

    #[test]
    fn pace_filter_keeps_plausible_clips() {
        let u = |surah, ayah, frames| qv_audio::store::Utt { reciter: "tlog".into(), surah, ayah_from: ayah, ayah_to: ayah, offset: 0, frames, units: vec![] };
        assert!(pace_ok(&u(100, 10, 412), 17) && !pace_ok(&u(100, 10, 900), 17) && !pace_ok(&u(100, 10, 10), 17));
        assert!(pace_ok(&u(2, 1, 900), 9) && !pace_ok(&u(2, 2, 900), 9));
    }
}
