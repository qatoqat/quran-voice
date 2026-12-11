//! Amateur pointer benchmark: held-out Tarteel user recordings (tlog: phones, rooms, learners)
//! strung into short readings of consecutive ayahs, one clip per ayah from different users,
//! scored like `qv bench` (the first ayah is a cold start, the rest are followed).
use crate::bench::{Built, Truth};
use crate::data::Rng;
use crate::infer::Listener;
use anyhow::{Context, Result};
use arrow_array::{Array, BinaryArray, Float32Array, RecordBatch, StringArray, StructArray};
use parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ProjectionMask};
use qv_text::reference::Reference;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

const AYAHS: u16 = 4;
/// Readings start every `STRIDE` ayahs; overlapping readings use other users' clips.
const STRIDE: u16 = 2;
/// Clip lengths that are plausibly one whole ayah.
pub(crate) const MIN_SECS: f32 = 1.5;
pub(crate) const MAX_SECS: f32 = 20.0;
/// Speech level every clip is scaled to, so the reading does not jump in level between users.
pub(crate) const RMS: f32 = 0.05;

/// Held-out tlog shards in data/tlog, whose files the training scripts skip. Models are ranked on
/// `test` and tuned on `dev`, so tuning cannot flatter the ranking. Dev includes 00068: the first
/// amateur bench and run C's validation shard, which earlier choices were made on.
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub(crate) enum Set {
    Test,
    Dev,
}

impl Set {
    pub(crate) fn shards(self) -> Vec<PathBuf> {
        let n: &[u16] = match self {
            Set::Test => &[21, 41, 61, 72],
            Set::Dev => &[50, 68],
        };
        n.iter().map(|n| PathBuf::from(format!("data/tlog/clean-{n:05}.parquet"))).collect()
    }
}

#[derive(clap::Args)]
pub struct AmateurArgs {
    #[arg(long, default_value = "runs/v3")]
    run: PathBuf,
    #[arg(long, default_value = "data/ref.json")]
    reference: PathBuf,
    /// tlog shards, comma-separated.
    #[arg(long, value_delimiter = ',', default_value = "data/tlog/clean-00068.parquet")]
    parquet: Vec<PathBuf>,
    /// A held-out set of shards instead of --parquet: test ranks models, dev is for tuning.
    #[arg(long, value_enum, conflicts_with = "parquet")]
    set: Option<Set>,
    /// Ayah runs (or single clips) per shard.
    #[arg(long, default_value_t = 40)]
    count: usize,
    /// Speaker draws: every ayah run is read this many times, each draw with other users' clips (draw
    /// 1 is the default bench's), so a shard with few runs still gives many readings.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    draws: u32,
    /// Single clips (one user each, cold start) instead of four-ayah readings.
    #[arg(long)]
    single: bool,
    #[arg(long)]
    out: Option<PathBuf>,
    /// One tab-separated row per reading, to compare models reading by reading
    /// (scripts/bench-compare.py).
    #[arg(long)]
    tsv: Option<PathBuf>,
    /// Simulate quran.com's visible-page prior (the reader has the current page open).
    #[arg(long)]
    visible: bool,
    /// Also write each reading's WAV and truth JSON here (to score other systems).
    #[arg(long)]
    dump: Option<PathBuf>,
}

/// Scores a shard at a time, so only one shard's audio is in memory; the summary covers them all.
pub fn run(a: AmateurArgs) -> Result<()> {
    let r = Reference::load(&a.reference)?;
    let listener = Listener::load(&a.run, None)?;
    let mut lines = vec![format!("model {}", a.run.display())];
    let mut rows = vec!["shard\trun\tfirst_ayah\tdraw\tframes\tcorrect\twrong_locked\tframes_unamb\tcorrect_unamb\tlatencies\tmissed\tfingerprint\tclips".to_string()];
    let mut scores = Vec::new();
    for parquet in a.set.map_or(a.parquet, Set::shards) {
        let readings = readings(&parquet, a.count, a.single, a.draws as usize)?;
        let scored = crate::bench::score_all(&listener, &r, readings.par_iter().map(|x| &x.built), a.visible, a.dump.as_ref(), &mut lines)?;
        let prints: Vec<u64> = readings.par_iter().map(|x| fingerprint(&x.built)).collect();
        for ((x, s), print) in readings.iter().zip(&scored).zip(prints) {
            let first = &x.built.truth[0];
            let lat: Vec<String> = s.latencies.iter().map(|l| format!("{l:.2}")).collect();
            rows.push(format!(
                "{}\t{}\t{}:{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{print:016x}\t{}",
                x.built.group, x.run, first.surah, first.ayah, x.draw, s.frames, s.correct, s.wrong_locked, s.frames_unamb, s.correct_unamb, lat.join(","), s.missed, x.clips.join(",")
            ));
        }
        scores.extend(scored);
    }
    crate::bench::finish(lines, &scores, a.visible, a.out.as_ref())?;
    if let Some(t) = a.tsv {
        std::fs::write(t, rows.join("\n") + "\n")?;
    }
    Ok(())
}

/// The clip without its leading and trailing silence (users start recording before reciting), so
/// the truth starts when the ayah does: 20 ms frames within 30 dB of the loud frames, plus 100 ms.
pub(crate) fn trim(x: &[f32]) -> &[f32] {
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
pub(crate) fn clip_key(name: &str) -> Option<(u16, u16)> {
    let mut it = name.split('_');
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

/// FNV-1a: the same 64-bit hash in every build, so fingerprints from two binaries compare.
pub(crate) fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Hash of a reading's samples and truth, which pairs it with the same reading scored by another
/// model: its name does not, since the noise between the clips depends on how many runs `--count` took.
fn fingerprint(b: &Built) -> u64 {
    let truth = b.truth.iter().flat_map(|t| [t.start.to_bits(), t.end.to_bits(), t.surah.into(), t.ayah.into(), t.event.into()]);
    fnv(b.audio.iter().map(|v| v.to_bits()).chain(truth).flat_map(u32::to_le_bytes))
}

pub(crate) fn batches(parquet: &Path, cols: &[&str]) -> Result<impl Iterator<Item = Result<RecordBatch, arrow_schema::ArrowError>>> {
    let b = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(parquet).with_context(|| parquet.display().to_string())?)?;
    let mask = ProjectionMask::columns(b.parquet_schema(), cols.iter().copied());
    Ok(b.with_projection(mask).with_batch_size(256).build()?)
}

pub(crate) fn audio_field<'a, T: 'static>(batch: &'a RecordBatch, field: &str) -> &'a T {
    let audio = batch.column_by_name("audio").unwrap().as_any().downcast_ref::<StructArray>().unwrap();
    audio.column_by_name(field).unwrap().as_any().downcast_ref::<T>().unwrap()
}

/// A reading with its ayah run, speaker draw and the clips it strings together.
pub(crate) struct Reading {
    pub(crate) built: Built,
    run: String,
    draw: usize,
    clips: Vec<String>,
}

/// Up to `count` runs of `AYAHS` consecutive ayahs, spread over the shard (with `single`, up to
/// `count` single clips instead: one user each, cold-start identification without voice changes),
/// each read `draws` times. Draw 1 chooses with the bench's first seed; the others choose with other
/// seeds, while draw 1's generator still lays every draw's noise floor, so the draws of a run differ
/// only in which users' clips they use.
///
/// A clip is a recording, told by its bytes. Users upload one recording under many ayahs (one 11 s
/// recording in 00068 is filed under 31), so audio filed under more than one ayah of the shard is a
/// clip of none, and a recording filed twice under its ayah is one clip. Audio can also recur in another
/// shard under another ayah, which one shard cannot show (DESIGN §31).
pub(crate) fn readings(parquet: &Path, count: usize, single: bool, draws: usize) -> Result<Vec<Reading>> {
    let shard = parquet.file_stem().unwrap_or(parquet.as_os_str()).to_string_lossy().into_owned();
    // Pass 1: names, durations and a hash of every recording.
    let (mut names, mut secs, mut hashes) = (Vec::new(), Vec::new(), Vec::new());
    for batch in batches(parquet, &["audio.path", "audio.bytes", "duration"])? {
        let batch = batch?;
        let paths: &StringArray = audio_field(&batch, "path");
        let bytes: &BinaryArray = audio_field(&batch, "bytes");
        let d = batch.column_by_name("duration").unwrap().as_any().downcast_ref::<Float32Array>().unwrap();
        names.extend((0..batch.num_rows()).map(|i| paths.value(i).to_string()));
        secs.extend(d.values().iter().copied());
        hashes.par_extend((0..batch.num_rows()).into_par_iter().map(|i| fnv(bytes.value(i).iter().copied())));
    }
    let mut ayahs_of: HashMap<u64, HashSet<(u16, u16)>> = HashMap::new();
    for (name, h) in names.iter().zip(&hashes) {
        ayahs_of.entry(*h).or_default().extend(clip_key(name));
    }
    let mut clips: BTreeMap<(u16, u16), Vec<usize>> = BTreeMap::new();
    let (mut usable, mut taken) = (vec![false; names.len()], HashSet::new());
    for (r, name) in names.iter().enumerate() {
        if let Some(k) = clip_key(name).filter(|_| (MIN_SECS..=MAX_SECS).contains(&secs[r])) {
            usable[r] = ayahs_of[&hashes[r]].len() == 1 && taken.insert(hashes[r]);
            clips.entry(k).or_default().push(r);
        }
    }
    clips.retain(|_, c| c.iter().any(|&r| usable[r]));
    // Runs of consecutive ayahs, then an even spread of `count` of them.
    let ayahs = if single { 1 } else { AYAHS };
    let mut starts = Vec::new();
    let mut next_free = (0u16, 0u16);
    for (&(s, a), c) in &clips {
        if single {
            // Several clips of the same ayah, from different users.
            starts.extend(std::iter::repeat_n((s, a), c.iter().filter(|&&r| usable[r]).count().min(3)));
        } else if (s, a) >= next_free && (1..ayahs).all(|k| clips.contains_key(&(s, a + k))) {
            starts.push((s, a));
            next_free = (s, a + STRIDE);
        }
    }
    let picked: Vec<(u16, u16)> = (0..count.min(starts.len())).map(|i| starts[i * starts.len() / count.min(starts.len())]).collect();
    // chosen[draw][run][ayah]: a clip's row. A draw takes clips no earlier draw of the run took, while
    // the ayah has any left. A draw that lands on a row that is no usable clip takes the next usable one:
    // the rows stay in the lists, so every other choice stays what it was before clips were recordings.
    let pick = |rng: &mut Rng, earlier: &[Vec<Vec<usize>>]| -> Vec<Vec<usize>> {
        (0..picked.len())
            .map(|i| {
                (0..ayahs)
                    .map(|k| {
                        let all = &clips[&(picked[i].0, picked[i].1 + k)];
                        let fresh: Vec<usize> = all.iter().copied().filter(|r| earlier.iter().all(|d| d[i][k as usize] != *r)).collect();
                        let c = if fresh.iter().any(|&r| usable[r]) { &fresh } else { all };
                        let at = rng.below(c.len());
                        c[at..].iter().chain(&c[..at]).copied().find(|&r| usable[r]).unwrap()
                    })
                    .collect()
            })
            .collect()
    };
    let mut rng = Rng(11);
    let mut chosen = vec![pick(&mut rng, &[])];
    for d in 1..draws as u64 {
        let next = pick(&mut Rng(11 ^ d.wrapping_mul(0x9E37_79B9_7F4A_7C15)), &chosen);
        chosen.push(next);
    }
    // Pass 2: decode only the chosen clips.
    let wanted: HashSet<usize> = chosen.iter().flatten().flatten().copied().collect();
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
    let floor = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| (rng.f() - 0.5) * 0.002).collect() };
    let mut out = Vec::new();
    for (i, &(s, a)) in picked.iter().enumerate() {
        // Silence around the clips: 1 s before the first, 0.4 s after each, and 0.6 s more after a
        // single clip.
        let mut gaps = vec![floor(&mut rng, 16000)];
        gaps.extend((0..ayahs).map(|_| floor(&mut rng, 6400)));
        if single {
            gaps.last_mut().unwrap().extend(floor(&mut rng, 9600));
        }
        let run = if single { format!("{s}:{a} #{i}") } else { format!("{s}:{a}-{}", a + ayahs - 1) };
        for (d, rows) in chosen.iter().map(|c| &c[i]).enumerate() {
            let mut x = gaps[0].clone();
            let mut truth = Vec::new();
            for (k, r) in rows.iter().enumerate() {
                let clip = trim(&audio[r]);
                let rms = (clip.iter().map(|v| v * v).sum::<f32>() / clip.len().max(1) as f32).sqrt().max(1e-4);
                let start = x.len() as f32 / 16000.0;
                x.extend(clip.iter().map(|v| v * RMS / rms));
                truth.push(Truth { start, end: x.len() as f32 / 16000.0, surah: s, ayah: a + k as u16, event: k == 0 });
                x.extend_from_slice(&gaps[k + 1]);
            }
            let built = Built { group: shard.clone(), name: format!("{run} draw {}", d + 1), audio: x, truth };
            out.push(Reading { built, run: run.clone(), draw: d + 1, clips: rows.iter().map(|&r| names[r].clone()).collect() });
        }
    }
    Ok(out)
}
