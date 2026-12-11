//! The training corpus as the flags configure it: augmentation, pauses, the loss filter
//! (qv train.rs's `open_corpus`, moved here unchanged over `DataArgs`).
use crate::args::DataArgs;
use crate::data::{Corpus, Mixing};
use anyhow::Result;

pub fn open_corpus(a: &DataArgs) -> Result<Corpus> {
    let reference = qv_text::reference::Reference::load(&a.reference)?;
    let mut corpus = Corpus::open(&a.feats, &a.valid_reciters, &reference)?;
    corpus.room_aug = a.room_aug;
    if let [lo, hi] = a.tempo[..] {
        corpus.tempo = (lo.min(hi).max(0.5), hi.max(lo).min(2.0));
    }
    if let [lo, hi] = a.noise_snr[..] {
        corpus.noise_snr = (lo.min(hi), hi.max(lo));
    }
    corpus.mumble = a.mumble.clamp(0.0, 1.0);
    corpus.level_match |= a.level_match;
    corpus.tempo_keep = a.tempo_keep.clamp(0.0, 1.0);
    corpus.tempo_keep_words = a.tempo_keep_words;
    corpus.vtlp_inband = a.vtlp_inband;
    corpus.mic_noise = match a.mic_noise[..] {
        [p, lo, hi] => (p.clamp(0.0, 1.0), lo.min(hi), hi.max(lo)),
        _ => anyhow::bail!("--mic-noise takes P,lo_db,hi_db"),
    };
    corpus.mixing = mixing(a)?;
    corpus.pause_blank = match a.pause_blank[..] {
        [w, m] => Some((w, m as usize)),
        [] => None,
        _ => anyhow::bail!("--pause-blank takes W,M"),
    };
    corpus.free_edges = a.free_edges.clone();
    corpus.switch = crate::data::switch::Switch::from_list(&a.switch)?;
    anyhow::ensure!(corpus.switch.is_none() || corpus.level_match, "--switch joins two readers' clips each level-matched alone: it needs --level-match");
    corpus.pack = crate::data::pack::Pack::from_lists(&a.level_floor, &a.agc, &a.mic_noise_tail, &a.rir, a.phone)?;
    anyhow::ensure!(corpus.switch.is_none() || !corpus.pack.any(), "--switch with the acoustic pack: its floor is one reader's, not each clip's own");
    if a.noise_bank > 0.0 {
        corpus.noise_bank = Some(std::sync::Arc::new(crate::data::bank::NoiseBank::new(a.noise_bank)));
    }
    if let Some(path) = &a.scores {
        let mut bad = std::collections::HashSet::new();
        for line in std::fs::read_to_string(path)?.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() >= 8 && f[7].parse::<f64>().is_ok_and(|l| l > a.max_unit_loss) {
                bad.insert((f[0].to_string(), f[1].parse::<usize>().unwrap_or(usize::MAX)));
            }
        }
        let before = corpus.train.len();
        let name = |s: usize| corpus.stems[s].file_name().unwrap().to_string_lossy().to_string();
        let keep: Vec<_> = corpus.train.iter().copied().filter(|&(s, u)| !bad.contains(&(name(s), u))).collect();
        corpus.train = keep;
        println!("loss filter: dropped {} of {before} training utterances", before - corpus.train.len());
    }
    if let Some(path) = &a.relabel {
        relabel(&mut corpus, &reference, path)?;
    }
    if let Some(n) = a.max_utts {
        corpus.train.truncate(n);
        corpus.valid = corpus.train.clone();
    }
    Ok(corpus)
}

/// The pauses the flags put around each utterance (`Corpus::mixing`): `None` without --edge-pause.
pub fn mixing(a: &DataArgs) -> Result<Option<Mixing>> {
    match a.edge_pause[..] {
        [p, max] => Ok(Some(Mixing { edge_pause: (p, max as usize), breath: a.breath.clamp(0.0, 1.0) })),
        [] if a.breath > 0.0 || !a.pause_blank.is_empty() => anyhow::bail!("--breath and --pause-blank act on the pauses --edge-pause plans"),
        [] => Ok(None),
        _ => anyhow::bail!("--edge-pause takes P,max_frames"),
    }
}

/// `--relabel <tsv>`: label fixes for training utterances, from `qv label-audit` and `classify.py`. A row is
/// `shard  index  label  action  span  from  to`: the shard's file stem and the utterance's index in it, its label as
/// prepped (`s:a-b`; a row whose label differs is not applied: the shard was prepped differently), and
///   drop     the utterance leaves training
///   partial  the target becomes units from..to of `span` (the reader recited only that stretch of the label)
///   relabel  the target becomes units from..to of `span`, another stretch of the same surah, which the utterance is
///            then labelled with (so `--switch` pairs it by what was recited)
/// Validation utterances are never changed. Targets of fewer than 4 units, or too long for the frames, are dropped.
pub fn relabel(corpus: &mut Corpus, reference: &qv_text::reference::Reference, path: &std::path::Path) -> Result<()> {
    use std::collections::HashMap;
    let mut fixes: HashMap<(String, usize), (String, String, String, usize, usize)> = HashMap::new();
    for (n, line) in std::fs::read_to_string(path)?.lines().enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(f.len() == 7, "{}:{}: want 7 fields, got {}", path.display(), n + 1, f.len());
        fixes.insert((f[0].to_string(), f[1].parse()?), (f[2].to_string(), f[3].to_string(), f[4].to_string(), f[5].parse()?, f[6].parse()?));
    }
    let span = |s: &str| -> Option<(u16, u16, u16)> {
        let (su, r) = s.split_once(':')?;
        let (a0, a1) = r.split_once('-')?;
        Some((su.parse().ok()?, a0.parse().ok()?, a1.parse().ok()?))
    };
    let train: std::collections::HashSet<(usize, usize)> = corpus.train.iter().copied().collect();
    let (mut dropped, mut trimmed, mut moved, mut stale) = (0usize, 0usize, 0usize, 0usize);
    let mut drop = std::collections::HashSet::new();
    for si in 0..corpus.shards.len() {
        let name = corpus.stems[si].file_name().unwrap().to_string_lossy().to_string();
        for ui in 0..corpus.shards[si].index.len() {
            let Some((label, action, sp, from, to)) = fixes.get(&(name.clone(), ui)) else { continue };
            if !train.contains(&(si, ui)) {
                continue;
            }
            let u = &corpus.shards[si].index[ui];
            if *label != format!("{}:{}-{}", u.surah, u.ayah_from, u.ayah_to) {
                stale += 1;
                continue;
            }
            let frames = u.frames as usize;
            let new = match action.as_str() {
                "drop" => None,
                "partial" | "relabel" => span(sp).and_then(|(s, a0, a1)| {
                    let units = reference.span_units(s, a0, a1)?;
                    let t = (*to).min(units.len());
                    (t >= from + 4).then(|| (s, a0, a1, units[*from..t].to_vec()))
                }),
                other => anyhow::bail!("{}: unknown action {other:?}", path.display()),
            };
            match new {
                Some((s, a0, a1, units)) if crate::data::qv_model_frames(frames) >= units.len() * 12 / 10 + 2 => {
                    if action == "relabel" {
                        let u = &mut corpus.shards[si].index[ui];
                        (u.surah, u.ayah_from, u.ayah_to) = (s, a0, a1);
                        moved += 1;
                    } else {
                        trimmed += 1;
                    }
                    corpus.units[si][ui] = units;
                }
                _ => {
                    drop.insert((si, ui));
                    dropped += 1;
                }
            }
        }
    }
    corpus.train.retain(|k| !drop.contains(k));
    println!("relabel {}: {moved} relabelled, {trimmed} trimmed, {dropped} dropped, {stale} rows not applied (label differs)", path.display());
    Ok(())
}
