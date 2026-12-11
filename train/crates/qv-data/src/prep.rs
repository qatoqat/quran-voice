//! Feature shards: EveryAyah-style parquet shards (feature `parquet`), everyayah.com reciter
//! folders, and directories of per-ayah files (qv's prep.rs, rayon replaced by `par_map`).
use crate::par::par_map;
use anyhow::Result;
use qv_audio::{fbank::Fbank, store::{ShardWriter, Utt}};
use qv_text::reference::Reference;
use std::path::Path;

#[cfg(feature = "parquet")]
use {arrow_array::{Array, BinaryArray, RecordBatch, StringArray, StructArray}, parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder, qv_text::matching::VerseMatcher};

#[cfg(feature = "parquet")]
/// Converts an EveryAyah-style parquet shard (audio bytes + text + reciter) into a feature shard.
pub fn everyayah(parquet: &Path, out: &Path, reference: &Reference, max_secs: f32, text_col: &str, reciter_col: &str, only_labels: &[String]) -> Result<()> {
    let matcher = VerseMatcher::new(reference);
    let fb = Fbank::new();
    let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(parquet)?)?.with_batch_size(96).build()?;
    let mut w = ShardWriter::create(out)?;
    let (mut hint, mut skipped, mut long) = (None, 0usize, 0usize);
    for batch in reader {
        let batch: RecordBatch = batch?;
        let col = |n: &str| batch.column_by_name(n).unwrap().clone();
        let text = col(text_col);
        let text = text.as_any().downcast_ref::<StringArray>().unwrap();
        let audio = col("audio");
        let audio = audio.as_any().downcast_ref::<StructArray>().unwrap();
        let bytes = audio.column_by_name("bytes").unwrap().as_any().downcast_ref::<BinaryArray>().unwrap();
        // tlog (Tarteel users) has no reciter column; its clip names are `<surah>_<ayah>_<id>.flac`.
        let by_path = reciter_col == "path";
        let rec = (!by_path).then(|| col(reciter_col));
        let rec = rec.as_ref().map(|c| c.as_any().downcast_ref::<StringArray>().unwrap());
        let path = audio.column_by_name("path").and_then(|c| c.as_any().downcast_ref::<StringArray>().cloned());
        let from_path = |i: usize| -> Option<usize> {
            let p = path.as_ref()?.value(i);
            let mut it = p.split('_');
            let (s, a): (u16, u16) = (it.next()?.parse().ok()?, it.next()?.parse().ok()?);
            reference.verses.iter().position(|v| v.surah == s && v.ayah == a)
        };
        // Clips annotated as mistaken or mismatched (RetaSy `final_label`) do not match the
        // reference text, so they cannot be training targets.
        let label = batch.column_by_name("final_label").cloned();
        let label = label.as_ref().and_then(|c| c.as_any().downcast_ref::<StringArray>().cloned());
        let mut rows = Vec::new();
        for i in 0..batch.num_rows() {
            let lab = label.as_ref().map(|l| l.value(i)).unwrap_or("");
            let keep = if only_labels.is_empty() {
                !matches!(lab, "in_correct" | "not_related_quran" | "multiple_aya" | "not_match_aya" | "in_complete")
            } else {
                only_labels.iter().any(|x| x == lab)
            };
            if !keep {
                skipped += 1;
                continue;
            }
            let found = if by_path { from_path(i) } else { matcher.find(text.value(i), hint).map(|(v, _)| v) };
            match found {
                Some(v) => {
                    hint = Some(v);
                    rows.push((i, v));
                }
                None => skipped += 1,
            }
        }
        let feats: Vec<_> = par_map(&rows, |&(i, v)| {
            let x = qv_audio::decode_bytes_16k(bytes.value(i).to_vec()).ok()?;
            if x.len() as f32 / 16000.0 > max_secs {
                return Some((i, v, None));
            }
            Some((i, v, Some(fb.compute(&x))))
        });
        for (i, v, f) in feats.into_iter().flatten() {
            let Some(f) = f else {
                long += 1;
                continue;
            };
            let verse = &reference.verses[v];
            let units = reference.span_units(verse.surah, verse.ayah, verse.ayah).unwrap();
            let reciter = rec.map_or("tlog".to_string(), |r| r.value(i).to_string());
            let utt = Utt { reciter, surah: verse.surah, ayah_from: verse.ayah, ayah_to: verse.ayah, offset: 0, frames: 0, units };
            w.push(utt, &f)?;
        }
    }
    let n = w.finish()?;
    println!("{}: {n} utterances, {skipped} unmatched, {long} longer than {max_secs}s", out.display());
    Ok(())
}

#[cfg(feature = "parquet")]
/// Recordings a Hafs list can't use: other readings, other languages, and the held-out readers under names that
/// `held` can't tell (a bare surname).
fn unusable(reciter: &str) -> bool {
    let r = reciter.to_lowercase();
    ["warsh", "qaloon", "qalun", "doori", "duri", "susi", "shuba", "shu'ba", "ورش", "قالون", "شعبة", "دوري", "سوسي", "translation", "english", "urdu", "persian", "akhdar", "jibreel", "jibril", "gebril", "sowaid", "suwaid", "swaid", "qahtan"]
        .iter()
        .any(|x| r.contains(x))
}

#[cfg(feature = "parquet")]
/// A parquet shard whose rows name their ayah in number columns (`chapter`, `verse`) and their `reciter`: the text
/// columns are not read.
pub fn by_verse(parquet: &Path, out: &Path, reference: &Reference, max_secs: f32) -> Result<()> {
    use arrow_array::{Int64Array, LargeBinaryArray};
    let fb = Fbank::new();
    let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(parquet)?)?.with_batch_size(96).build()?;
    let mut w = ShardWriter::create(out)?;
    let (mut left_out, mut long) = (std::collections::BTreeMap::<String, usize>::new(), 0);
    for batch in reader {
        let batch: RecordBatch = batch?;
        let col = |n: &str| batch.column_by_name(n).cloned().ok_or_else(|| anyhow::anyhow!("no column {n}"));
        let number = |n: &str| -> Result<Int64Array> { col(n)?.as_any().downcast_ref::<Int64Array>().cloned().ok_or_else(|| anyhow::anyhow!("{n} is not a number")) };
        let (surah, ayah, reciter, audio) = (number("chapter")?, number("verse")?, col("reciter")?, col("audio")?);
        let reciter = reciter.as_any().downcast_ref::<StringArray>().ok_or_else(|| anyhow::anyhow!("reciter is not text"))?;
        let audio = audio.as_any().downcast_ref::<StructArray>().and_then(|a| a.column_by_name("bytes")).cloned().ok_or_else(|| anyhow::anyhow!("no audio bytes"))?;
        let bytes = |i: usize| audio.as_any().downcast_ref::<BinaryArray>().map(|b| b.value(i).to_vec()).or_else(|| audio.as_any().downcast_ref::<LargeBinaryArray>().map(|b| b.value(i).to_vec()));
        let mut rows = Vec::new();
        for i in 0..batch.num_rows() {
            let name = reciter.value(i);
            if unusable(name) || crate::held::held_out_like(name).is_some() {
                *left_out.entry(name.to_string()).or_default() += 1;
            } else if let Some(v) = reference.verse(surah.value(i) as u16, ayah.value(i) as u16) {
                rows.push((i, v.surah, v.ayah));
            }
        }
        for (i, s, a, f) in par_map(&rows, |&(i, s, a)| {
            let x = qv_audio::decode_bytes_16k(bytes(i)?).ok()?;
            let ok = (0.5..=max_secs).contains(&(x.len() as f32 / 16000.0));
            Some((i, s, a, ok.then(|| fb.compute(&x))))
        })
        .into_iter()
        .flatten()
        {
            let Some(f) = f else {
                long += 1;
                continue;
            };
            w.push(Utt { reciter: reciter.value(i).to_string(), surah: s, ayah_from: a, ayah_to: a, offset: 0, frames: 0, units: vec![] }, &f)?;
        }
    }
    println!("{}: {} utterances, {long} too short or over {max_secs} s, left out {left_out:?}", out.display(), w.finish()?);
    Ok(())
}

/// Fetches per-ayah MP3s for one everyayah.com reciter folder and writes a feature shard.
/// Ayahs are a deterministic pseudo-random sample of `count` across the whole Quran.
pub fn everyayah_site(folder: &str, count: usize, out: &Path, reference: &Reference, max_secs: f32) -> Result<()> {
    let mut rng = crate::data::Rng(0xA5A5_1234 ^ folder.len() as u64 ^ folder.bytes().map(|b| b as u64).sum::<u64>());
    let mut picks: Vec<usize> = (0..reference.verses.len()).collect();
    rng.shuffle(&mut picks);
    picks.truncate(count);
    picks.sort();
    let fb = Fbank::new();
    let results: Vec<_> = par_map(&picks, |&vi| {
        let v = &reference.verses[vi];
        let url = format!("https://everyayah.com/data/{folder}/{:03}{:03}.mp3", v.surah, v.ayah);
        let bytes = crate::fetch::get(&url, 60).ok()?;
        let x = qv_audio::decode_bytes_16k(bytes).ok()?;
        if x.len() as f32 / 16000.0 > max_secs || x.len() < 8000 {
            return None;
        }
        Some((vi, fb.compute(&x)))
    });
    let mut w = ShardWriter::create(out)?;
    let mut n = 0;
    for (vi, f) in results.into_iter().flatten() {
        let v = &reference.verses[vi];
        let units = reference.span_units(v.surah, v.ayah, v.ayah).unwrap();
        w.push(Utt { reciter: folder.to_string(), surah: v.surah, ayah_from: v.ayah, ayah_to: v.ayah, offset: 0, frames: 0, units }, &f)?;
        n += 1;
    }
    w.finish()?;
    println!("{folder}: {n} of {count} ayahs -> {}", out.display());
    Ok(())
}

/// Feature shard from a directory of per-ayah audio files named `sssaaa.<ext>` (one reciter).
pub fn ayah_dir(dir: &Path, reciter: &str, out: &Path, reference: &Reference, max_secs: f32) -> Result<usize> {
    let mut files: Vec<_> = std::fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
    files.sort();
    let fb = Fbank::new();
    let rows: Vec<_> = par_map(&files, |p| {
        let stem = p.file_stem()?.to_str()?;
        if stem.len() != 6 {
            return None;
        }
        let (s, a): (u16, u16) = (stem[..3].parse().ok()?, stem[3..].parse().ok()?);
        reference.verse(s, a)?;
        let x = qv_audio::decode_file_16k(p).ok()?;
        if x.len() as f32 / 16000.0 > max_secs || x.len() < 8000 {
            return None;
        }
        Some((s, a, fb.compute(&x)))
    })
    .into_iter()
    .flatten()
    .collect();
    let mut w = ShardWriter::create(out)?;
    for (s, a, f) in rows {
        let units = reference.span_units(s, a, a).unwrap();
        w.push(Utt { reciter: reciter.to_string(), surah: s, ayah_from: a, ayah_to: a, offset: 0, frames: 0, units }, &f)?;
    }
    w.finish()
}
