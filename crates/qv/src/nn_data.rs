//! qv-nn's training data: the plan's X6 list (public shards only) through train.rs's corpus, with every
//! recording a bench scores taken out by the names the bench code itself uses, and batches built ahead on
//! producer threads, each a function of (seed, batch index) whatever the number of producers.
use crate::data::{Corpus, Loader};
use crate::latency_truth::{ABDAL, EVERYAYAH, LONG_SETS};
use crate::train::TrainArgs;
use anyhow::{Context, Result};
use qv_nn::model::Batch;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::mpsc::{Receiver, sync_channel};

/// feats-c pro, data/feats, zaib, site, then the public tlog shards; a shard file in two folders is read once.
pub const X6: [&str; 6] = ["data/feats-c/pro", "data/feats", "data/feats-zaib", "data/feats-site", "data/feats-c/tlog", "data/feats-tlog"];
/// Reciters of the validation splits (the dev tlog shards are relabelled so).
const DEV_RECITERS: [&str; 1] = ["tlogdev"];

/// A reciter name without case, punctuation, style or bitrate: `Ayman_Sowaid_64kbps` and `ayman_sowaid` meet.
pub fn key(name: &str) -> String {
    let l = name.to_lowercase().replace("murattal", "");
    let l = match l.find("kbps") {
        Some(i) => format!("{}{}", l[..i].trim_end_matches(|c: char| c.is_ascii_digit()), &l[i + 4..]),
        None => l,
    };
    l.chars().filter(char::is_ascii_alphanumeric).collect()
}

/// data/ dirs of the dev reciters (one folder per reader), tuned on: kept out of training since evalx
/// (docs/latency/evalx.md), though every model scored before it trained on them through feats-zaib.
pub const DEV_SETS: [&str; 1] = ["dev2"];

/// Every reciter a bench scores, as the benches name them: the onset set and the scenario, drift and hold
/// benches (EveryAyah folders), Abdal (eval-pointer, onset set), the long sets' readers, dev (the tlog dev
/// shards and data/dev2's readers) and the jumps2 readers.
pub fn bench_reciters() -> Result<Vec<String>> {
    bench_reciters_in(Path::new("data"))
}

fn bench_reciters_in(data: &Path) -> Result<Vec<String>> {
    let mut out: Vec<String> = EVERYAYAH.iter().map(|s| s.to_string()).collect();
    for n in ABDAL {
        let p = data.join(format!("eval/abdal/{n}.json"));
        let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(&p).with_context(|| p.display().to_string())?)?;
        out.push(v["metadata"]["reciter"].as_str().with_context(|| format!("{}: no metadata.reciter", p.display()))?.to_string());
    }
    for set in LONG_SETS.iter().chain(&DEV_SETS) {
        for r in std::fs::read_dir(data.join(set)).with_context(|| format!("{}/{set}", data.display()))?.flatten() {
            out.push(r.file_name().to_string_lossy().into_owned());
        }
    }
    out.extend(DEV_RECITERS.iter().map(|s| s.to_string()));
    out.extend(crate::jumps2_gen::READERS.iter().map(|r| r.0.to_string()).chain(crate::jumps2_gen::ALIASES.iter().map(|s| s.to_string())));
    out.sort();
    out.dedup();
    Ok(out)
}

/// Whether a training reciter is a bench one: the same key, or one key inside the other (8+ letters).
fn matches(train: &str, bench: &[String]) -> Option<String> {
    let t = key(train);
    bench.iter().find(|b| {
        let b = key(b);
        t == b || (t.len().min(b.len()) >= 8 && (t.contains(&b) || b.contains(&t)))
    }).cloned()
}

/// Shard files the amateur benches read (tlog test and dev), by stem.
fn bench_shards() -> Vec<String> {
    [crate::amateur::Set::Test, crate::amateur::Set::Dev].iter().flat_map(|s| s.shards()).filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned())).collect()
}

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

/// The X6 corpus with train.rs's flags (`a.feats` is replaced by `dirs`), and the hour table and exclusions.
pub fn open(a: &TrainArgs, dirs: &[String]) -> Result<(Corpus, String)> {
    let bench = bench_reciters()?;
    let shards = bench_shards();
    let mut a = a.clone();
    a.feats = dirs.join(",").into();
    a.valid_reciters = DEV_RECITERS.iter().map(|s| s.to_string()).collect();
    let mut c = crate::train::open_corpus(&a)?;
    anyhow::ensure!(c.mixing.is_some(), "nn-train needs train.rs's mixing (--context/--concat/--edge-pause): unplanned joins read neighbouring index entries");
    let file = |s: usize| c.stems[s].file_name().unwrap().to_string_lossy().into_owned();
    let mut seen = HashSet::new();
    let first: Vec<bool> = (0..c.stems.len()).map(|s| seen.insert(file(s))).collect();
    // (source dir, reciter) -> [train frames, utterances]; why else -> frames.
    let mut kept: BTreeMap<(String, String), [usize; 2]> = BTreeMap::new();
    let mut dropped: BTreeMap<String, usize> = BTreeMap::new();
    let mut near: BTreeMap<String, String> = BTreeMap::new();
    let mut train = Vec::new();
    for &(s, u) in &c.train {
        let x = &c.shards[s].index[u];
        let why = if !first[s] {
            Some(format!("duplicate shard {}", file(s)))
        } else if shards.iter().any(|b| c.stems[s].file_stem().is_some_and(|f| f.to_string_lossy() == *b)) {
            Some(format!("bench shard {}", file(s)))
        } else if let Some(b) = matches(&x.reciter, &bench) {
            Some(format!("bench reciter {} (= {b})", x.reciter))
        } else if x.reciter == "tlog" && !pace_ok(x, c.units[s][u].len()) {
            Some("tlog pace filter".into())
        } else {
            None
        };
        if let Some(w) = why {
            if w.starts_with("bench reciter") && first[s] {
                c.valid.push((s, u));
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
    t += &format!("\nbench reciters (latency_truth ABDAL/EVERYAYAH/LONG_SETS, data/eval/abdal metadata, dev, data/dev2, jumps2): {}\nbench shards (amateur test/dev): {}\nvalidation split (never trained; with the bench reciters' utterances, nn-loss --held-out): {} utterances, {:.1} h\n", bench.join(", "), shards.join(", "), c.valid.len(), h(c.valid.iter().map(|&k| c.frames(k)).sum()));
    t += &format!("kept reciters sharing a 5+ letter name token with a bench reciter (checked by hand): {near:?}\n");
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
    (0..producers.max(1))
        .map(|k| {
            let (tx, rx) = sync_channel(1);
            let n = producers.max(1);
            scope.spawn(move || {
                let mut loader = Loader::new(corpus, max_frames, Some(seed), start + k);
                while let Some((g, items, _)) = loader.next_items() {
                    let b = crate::export_step::to_nn(&loader.build(g, &items, norm, aug(g)));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_meet_across_naming_schemes() {
        assert_eq!(key("Ayman_Sowaid_64kbps"), "aymansowaid");
        assert_eq!(key("Khaalid_Abdullaah_al-Qahtaanee_192kbps"), key("khaalid_abdullaah_al-qahtaanee"));
        assert_eq!(key("Abdulbadi_Ghailan__Murattal"), "abdulbadighailan");
        let bench = vec!["Muhammad_Jibreel_64kbps".to_string(), "Abdallah Abdal".to_string()];
        assert!(matches("muhammad_jibreel", &bench).is_some());
        assert!(matches("Abdallah_Abdal__Murattal", &bench).is_some());
        assert!(matches("muhammad_ayyoub", &bench).is_none() && matches("tlog", &bench).is_none());
    }

    #[test]
    fn dev2_readers_are_kept_out_of_training() {
        let data = std::env::temp_dir().join(format!("qv-bench-reciters-{}", std::process::id()));
        std::fs::create_dir_all(data.join("eval/abdal")).unwrap();
        for n in ABDAL {
            std::fs::write(data.join(format!("eval/abdal/{n}.json")), r#"{"metadata": {"reciter": "Abdallah Abdal"}}"#).unwrap();
        }
        for (set, r) in [("test2", "Okasha_Kameny__Murattal"), ("test3", "Hamad_Sinan__Murattal"), ("fresh", "Mukhtar_Al_Hajj__Murattal")] {
            std::fs::create_dir_all(data.join(set).join(r)).unwrap();
        }
        for r in ["Adel_Kalbani__Murattal", "Bandar_Baleela__Murattal", "Idris_Abkar__Murattal"] {
            std::fs::create_dir_all(data.join("dev2").join(r)).unwrap();
        }
        let bench = bench_reciters_in(&data).unwrap();
        std::fs::remove_dir_all(&data).unwrap();
        // feats-zaib's reciter names (training) and the HF/site forms.
        for r in ["Adel_Kalbani__Murattal", "Bandar_Baleela__Murattal", "Idris_Abkar__Murattal", "adel_kalbani", "Ibrahim_Akhdar_64kbps", "Okasha_Kameny__Murattal", "tlogdev"] {
            assert!(matches(r, &bench).is_some(), "{r} trained on");
        }
        for r in ["Badr_Al_Turki__Murattal", "Alafasy_128kbps", "hani_rifai", "tlog"] {
            assert!(matches(r, &bench).is_none(), "{r} kept");
        }
    }

    #[test]
    fn pace_filter_keeps_plausible_clips() {
        let u = |surah, ayah, frames| qv_audio::store::Utt { reciter: "tlog".into(), surah, ayah_from: ayah, ayah_to: ayah, offset: 0, frames, units: vec![] };
        assert!(pace_ok(&u(100, 10, 412), 17) && !pace_ok(&u(100, 10, 900), 17) && !pace_ok(&u(100, 10, 10), 17));
        assert!(pace_ok(&u(2, 1, 900), 9) && !pace_ok(&u(2, 2, 900), 9));
    }
}
