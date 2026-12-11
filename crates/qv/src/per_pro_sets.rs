//! `qv bench-per-pro`'s files: per-ayah EveryAyah folders and whole long-form recordings, each with the trainer's
//! target for the ayahs it covers (`Reference::span_units`).
use crate::per_pro_report::Kind;
use anyhow::{Context, Result, bail};
use qv_text::reference::Reference;
use std::path::{Path, PathBuf};

pub(crate) struct Clip {
    pub kind: Kind,
    pub set: String,
    pub reader: String,
    pub file: String,
    pub path: PathBuf,
    /// Surah, first and last ayah.
    pub span: (u16, u16, u16),
    pub units: Vec<u8>,
    pub words: usize,
}

fn name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn sorted_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).with_context(|| dir.display().to_string())?.flatten().map(|e| e.path()).collect();
    v.sort();
    Ok(v)
}

fn words(r: &Reference, s: u16, from: u16, to: u16) -> usize {
    (from..=to).filter_map(|a| r.verse(s, a)).map(|v| v.word_count as usize).sum()
}

/// Every SSSAAA.<ext> of a per-ayah folder (every n-th), as the trainer's target for that one ayah.
pub(crate) fn ayah_clips(dir: &Path, r: &Reference, every: usize) -> Result<Vec<Clip>> {
    let mut out = Vec::new();
    for p in sorted_dir(dir)? {
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let (Some(s), Some(a)) = (stem.get(..3).and_then(|x| x.parse().ok()), stem.get(3..).and_then(|x| x.parse().ok())) else { continue };
        if stem.len() != 6 {
            continue;
        }
        let Some(units) = r.span_units(s, a, a) else { bail!("{}: {s}:{a} is not in the reference", p.display()) };
        out.push(Clip { kind: Kind::Ayah, set: "ayah".into(), reader: name(dir), file: stem, path: p, span: (s, a, a), units, words: words(r, s, a, a) });
    }
    Ok(out.into_iter().step_by(every.max(1)).collect())
}

/// The ayahs a long-form recording covers: its truth .json's verse keys, one surah, consecutive.
pub(crate) fn covered(json: &Path) -> Result<(u16, u16, u16)> {
    let j: serde_json::Value = serde_json::from_reader(std::fs::File::open(json).with_context(|| json.display().to_string())?)?;
    let keys: Vec<(u16, u16)> = j["verses"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v["key"].as_str()?.split_once(':').and_then(|(s, a)| Some((s.parse().ok()?, a.parse().ok()?))))
        .collect();
    let (Some(&(s, from)), Some(&(_, to))) = (keys.first(), keys.last()) else { bail!("{}: no verses", json.display()) };
    let consecutive = keys.iter().enumerate().all(|(i, &k)| k == (s, from + i as u16));
    anyhow::ensure!(consecutive, "{}: verses are not one consecutive run of surah {s}", json.display());
    Ok((s, from, to))
}

/// Every <reader>/<NNN>.wav with its .json under a long-form root (every n-th per reader), against the units of the
/// ayahs it covers.
pub(crate) fn long_clips(root: &Path, r: &Reference, every: usize) -> Result<Vec<Clip>> {
    let mut out = Vec::new();
    for reader in sorted_dir(root)?.into_iter().filter(|p| p.is_dir()) {
        let mut mine = Vec::new();
        for p in sorted_dir(&reader)?.into_iter().filter(|p| p.extension().is_some_and(|e| e == "wav") && p.with_extension("json").exists()) {
            let (s, from, to) = covered(&p.with_extension("json"))?;
            let units = r.span_units(s, from, to).with_context(|| format!("{}: {s}:{from}-{to}", p.display()))?;
            let file = p.file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
            mine.push(Clip { kind: Kind::Long, set: name(root), reader: name(&reader), file, path: p, span: (s, from, to), units, words: words(r, s, from, to) });
        }
        out.extend(mine.into_iter().step_by(every.max(1)));
    }
    Ok(out)
}
