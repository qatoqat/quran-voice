//! Amateur pointer benchmark: held-out Tarteel user recordings (tlog: phones, rooms, learners)
//! strung into short readings of consecutive ayahs, one clip per ayah from different users,
//! scored like `qv bench` (the first ayah is a cold start, the rest are followed).
use crate::bench::{Built, Truth};
use anyhow::Result;
use arrow_array::{Array, BinaryArray, Float32Array, RecordBatch, StringArray, StructArray};
use parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ProjectionMask};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

const AYAHS: u16 = 4;
/// Readings start every `STRIDE` ayahs; overlapping readings use other users' clips.
const STRIDE: u16 = 2;
/// Clip lengths that are plausibly one whole ayah.
const MIN_SECS: f32 = 1.5;
const MAX_SECS: f32 = 20.0;
/// Speech level every clip is scaled to, so the reading does not jump in level between users.
const RMS: f32 = 0.05;

/// The clip without its leading and trailing silence (users start recording before reciting), so
/// the truth starts when the ayah does: 20 ms frames within 30 dB of the loud frames, plus 100 ms.
fn trim(x: &[f32]) -> &[f32] {
    const N: usize = 320;
    let e: Vec<f32> = x.chunks(N).map(|c| c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).collect();
    let mut sorted = e.clone();
    sorted.sort_by(f32::total_cmp);
    let loud = sorted.get(sorted.len() * 95 / 100).copied().unwrap_or(0.0);
    let on = |v: &f32| *v > loud * 1e-3;
    let (Some(first), Some(last)) = (e.iter().position(on), e.iter().rposition(on)) else { return x };
    &x[first.saturating_sub(5) * N..((last + 6) * N).min(x.len())]
}

/// (surah, ayah) from a tlog clip name `<surah>_<ayah>_<id>.flac`.
fn clip_key(name: &str) -> Option<(u16, u16)> {
    let mut it = name.split('_');
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

fn batches(parquet: &Path, cols: &[&str]) -> Result<impl Iterator<Item = Result<RecordBatch, arrow_schema::ArrowError>>> {
    let b = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(parquet)?)?;
    let mask = ProjectionMask::columns(b.parquet_schema(), cols.iter().copied());
    Ok(b.with_projection(mask).with_batch_size(256).build()?)
}

fn audio_field<'a, T: 'static>(batch: &'a RecordBatch, field: &str) -> &'a T {
    let audio = batch.column_by_name("audio").unwrap().as_any().downcast_ref::<StructArray>().unwrap();
    audio.column_by_name(field).unwrap().as_any().downcast_ref::<T>().unwrap()
}

/// Up to `count` readings of `AYAHS` consecutive ayahs, spread over the shard; with `single`, up to
/// `count` single clips instead (one user each: cold-start identification without voice changes).
pub fn readings(parquet: &Path, count: usize, single: bool) -> Result<Vec<Built>> {
    // Pass 1: clip names and durations only.
    let mut clips: BTreeMap<(u16, u16), Vec<usize>> = BTreeMap::new();
    let mut row = 0;
    for batch in batches(parquet, &["audio.path", "duration"])? {
        let batch = batch?;
        let names: &StringArray = audio_field(&batch, "path");
        let secs = batch.column_by_name("duration").unwrap().as_any().downcast_ref::<Float32Array>().unwrap();
        for i in 0..batch.num_rows() {
            if let Some(k) = clip_key(names.value(i)).filter(|_| (MIN_SECS..=MAX_SECS).contains(&secs.value(i))) {
                clips.entry(k).or_default().push(row + i);
            }
        }
        row += batch.num_rows();
    }
    // Runs of consecutive ayahs, then an even spread of `count` of them.
    let ayahs = if single { 1 } else { AYAHS };
    let mut starts = Vec::new();
    let mut next_free = (0u16, 0u16);
    for (&(s, a), c) in &clips {
        if single {
            // Several clips of the same ayah, from different users.
            starts.extend(std::iter::repeat((s, a)).take(c.len().min(3)));
        } else if (s, a) >= next_free && (1..ayahs).all(|k| clips.contains_key(&(s, a + k))) {
            starts.push((s, a));
            next_free = (s, a + STRIDE);
        }
    }
    let picked: Vec<(u16, u16)> = (0..count.min(starts.len())).map(|i| starts[i * starts.len() / count.min(starts.len())]).collect();
    let mut rng = crate::data::Rng(11);
    let chosen: Vec<Vec<usize>> = picked
        .iter()
        .map(|&(s, a)| (0..ayahs).map(|k| { let c = &clips[&(s, a + k)]; c[rng.below(c.len())] }).collect())
        .collect();
    // Pass 2: decode only the chosen clips.
    let wanted: std::collections::HashSet<usize> = chosen.iter().flatten().copied().collect();
    let mut audio: HashMap<usize, Vec<f32>> = HashMap::new();
    let mut row = 0;
    for batch in batches(parquet, &["audio.bytes"])? {
        let batch = batch?;
        let bytes: &BinaryArray = audio_field(&batch, "bytes");
        for i in 0..batch.num_rows() {
            if wanted.contains(&(row + i)) {
                audio.insert(row + i, qv_audio::decode_bytes_16k(bytes.value(i).to_vec())?);
            }
        }
        row += batch.num_rows();
    }
    let floor = |rng: &mut crate::data::Rng, n: usize, out: &mut Vec<f32>| out.extend((0..n).map(|_| (rng.f() - 0.5) * 0.002));
    let mut out = Vec::new();
    for (&(s, a), rows) in picked.iter().zip(&chosen) {
        let mut x = Vec::new();
        let mut truth = Vec::new();
        floor(&mut rng, 16000, &mut x);
        for (k, r) in rows.iter().enumerate() {
            let clip = trim(&audio[r]);
            let rms = (clip.iter().map(|v| v * v).sum::<f32>() / clip.len().max(1) as f32).sqrt().max(1e-4);
            let start = x.len() as f32 / 16000.0;
            x.extend(clip.iter().map(|v| v * RMS / rms));
            truth.push(Truth { start, end: x.len() as f32 / 16000.0, surah: s, ayah: a + k as u16, event: k == 0 });
            floor(&mut rng, 6400, &mut x);
        }
        if single {
            floor(&mut rng, 9600, &mut x);
        }
        let name = if single { format!("{s}:{a} #{}", out.len()) } else { format!("{s}:{a}-{}", a + ayahs - 1) };
        out.push(Built { group: "tlog".into(), name, audio: x, truth });
    }
    Ok(out)
}
