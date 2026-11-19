use anyhow::Result;
use arrow_array::{Array, BinaryArray, RecordBatch, StringArray, StructArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use qv_audio::{fbank::Fbank, store::{ShardWriter, Utt}};
use qv_text::{matching::VerseMatcher, reference::Reference};
use rayon::prelude::*;
use std::path::Path;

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
        let feats: Vec<_> = rows
            .par_iter()
            .map(|&(i, v)| {
                let x = qv_audio::decode_bytes_16k(bytes.value(i).to_vec()).ok()?;
                if x.len() as f32 / 16000.0 > max_secs {
                    return Some((i, v, None));
                }
                Some((i, v, Some(fb.compute(&x))))
            })
            .collect();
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

/// Fetches per-ayah MP3s for one everyayah.com reciter folder and writes a feature shard.
/// Ayahs are a deterministic pseudo-random sample of `count` across the whole Quran.
pub fn everyayah_site(folder: &str, count: usize, out: &Path, reference: &Reference, max_secs: f32) -> Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .ip_family(ureq::config::IpFamily::Ipv4Only)
        .timeout_global(Some(std::time::Duration::from_secs(60)))
        .build()
        .into();
    let mut rng = crate::data::Rng(0xA5A5_1234 ^ folder.len() as u64 ^ folder.bytes().map(|b| b as u64).sum::<u64>());
    let mut picks: Vec<usize> = (0..reference.verses.len()).collect();
    rng.shuffle(&mut picks);
    picks.truncate(count);
    picks.sort();
    let fb = Fbank::new();
    let results: Vec<_> = picks
        .par_iter()
        .map(|&vi| {
            let v = &reference.verses[vi];
            let url = format!("https://everyayah.com/data/{folder}/{:03}{:03}.mp3", v.surah, v.ayah);
            let bytes = agent.get(&url).call().ok()?.into_body().read_to_vec().ok()?;
            let x = qv_audio::decode_bytes_16k(bytes).ok()?;
            if x.len() as f32 / 16000.0 > max_secs || x.len() < 8000 {
                return None;
            }
            Some((vi, fb.compute(&x)))
        })
        .collect();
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
    let rows: Vec<_> = files
        .par_iter()
        .filter_map(|p| {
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
        .collect();
    let mut w = ShardWriter::create(out)?;
    for (s, a, f) in rows {
        let units = reference.span_units(s, a, a).unwrap();
        w.push(Utt { reciter: reciter.to_string(), surah: s, ayah_from: a, ayah_to: a, offset: 0, frames: 0, units }, &f)?;
    }
    w.finish()
}
