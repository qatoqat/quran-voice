//! Latency truth from public recordings: acoustic energy onsets after silence (scripts/latency/onsets2.py), paired
//! with the word they start, and zaib word timestamps for the long-form precision sets.
use anyhow::{Context, Result};
use qv_text::reference::Reference;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub type Loc = (u16, u16, u16);

/// Abdal's four surahs (zaib timestamps) and EveryAyah 2:1–21 by three reciters (ayah boundaries).
pub const ABDAL: [&str; 4] = ["001", "036", "067", "078"];
pub const EVERYAYAH: [&str; 3] = ["Muhammad_Jibreel_64kbps", "Khaalid_Abdullaah_al-Qahtaanee_192kbps", "Ayman_Sowaid_64kbps"];
pub const LONG_SETS: [&str; 3] = ["test2", "test3", "fresh"];

#[derive(Clone)]
pub struct Word {
    pub loc: Loc,
    /// Start (s); f32::INFINITY when unknown (EveryAyah words after an ayah's first).
    pub start: f32,
    pub end: f32,
}

#[derive(Clone)]
pub struct Onset {
    /// Acoustic onset (s).
    pub t: f32,
    /// Index into the recording's words.
    pub word: usize,
    /// Silence before it (s).
    pub pause: f32,
    /// The units the word's first spike may be: its start form's first, and the second after a hamza.
    pub first: Vec<u8>,
}

pub struct Recording {
    pub name: String,
    pub samples: Vec<f32>,
    pub words: Vec<Word>,
    pub onsets: Vec<Onset>,
}

/// Mean power per 10 ms frame in dB of int16 units, as onsets2.py takes it.
pub fn energy(x: &[f32]) -> Vec<f32> {
    x.as_chunks::<160>().0.iter().map(|c| 10.0 * ((c.iter().map(|v| f64::from(v * 32768.0).powi(2)).sum::<f64>() / 160.0 + 1e-2).log10()) as f32).collect()
}

/// numpy's linear percentile, q in 0..=100.
pub fn percentile(v: &[f32], q: f64) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    let pos = (s.len() - 1) as f64 * q / 100.0;
    let (i, frac) = (pos.floor() as usize, pos - pos.floor());
    let next = s[(i + 1).min(s.len() - 1)];
    (f64::from(s[i]) + frac * f64::from(next - s[i])) as f32
}

/// Silence and speech thresholds: 20% and 40% of the way from the 10th to the 80th percentile.
pub(crate) fn thresholds(e: &[f32]) -> (f32, f32) {
    let (lo, hi) = (percentile(e, 10.0), percentile(e, 80.0));
    (lo + 0.2 * (hi - lo), lo + 0.4 * (hi - lo))
}

fn rises(e: &[f32], i: usize, sil: f32, on: f32) -> bool {
    i + 6 <= e.len() && e[i..i + 6].iter().all(|&v| v > sil) && e[i..(i + 30).min(e.len())].iter().any(|&v| v > on)
}

/// Frames of silence right before frame `i`.
fn silence_before(e: &[f32], i: usize, sil: f32) -> usize {
    e[..i].iter().rev().take_while(|&&v| v < sil).count()
}

/// Energy onsets after at least 250 ms of silence: (frame, silent frames before).
pub fn onsets(e: &[f32]) -> Vec<(usize, usize)> {
    let (sil, on) = thresholds(e);
    let (mut out, mut run) = (Vec::new(), 0);
    for i in 0..e.len() {
        if e[i] < sil {
            run += 1;
            continue;
        }
        if run >= 25 && rises(e, i, sil, on) {
            out.push((i, run));
        }
        run = 0;
    }
    out
}

/// The first sound of a recording (s): its first rise to speech, with or without silence before.
pub fn first_sound(e: &[f32]) -> Option<f32> {
    let (sil, on) = thresholds(e);
    (0..e.len()).find(|&i| rises(e, i, sil, on)).map(|i| i as f32 / 100.0)
}

/// The first onset in the 3 s after an ayah boundary at frame `a` with 150 ms of silence before it.
fn ayah_onset(e: &[f32], a: usize) -> Option<(usize, usize)> {
    let (sil, on) = thresholds(e);
    (a..(a + 300).min(e.len().saturating_sub(30))).find(|&f| rises(e, f, sil, on) && (f < 15 || e[f - 15..f].iter().all(|&v| v < sil))).map(|f| (f, silence_before(e, f, sil)))
}

/// Words of a zaib timestamp file, in order: (loc, start, end).
pub fn zaib_words(path: &Path) -> Result<Vec<Word>> {
    let j: serde_json::Value = serde_json::from_reader(std::fs::File::open(path).with_context(|| path.display().to_string())?)?;
    let mut out = Vec::new();
    for v in j["verses"].as_array().into_iter().flatten() {
        let key: Vec<u16> = v["key"].as_str().unwrap_or("").split(':').filter_map(|x| x.parse().ok()).collect();
        for w in v["words"].as_array().into_iter().flatten() {
            let ms = |k: &str| w[k].as_f64().unwrap_or(0.0) as f32 / 1000.0;
            out.push(Word { loc: (key[0], key[1], w["wordIndex"].as_u64().unwrap_or(0) as u16), start: ms("startTime"), end: ms("endTime") });
        }
    }
    Ok(out)
}

pub struct Forms(HashMap<Loc, Vec<u8>>);

impl Forms {
    pub fn new(r: &Reference) -> Self {
        Forms(r.words.iter().map(|w| ((w.surah, w.ayah, w.pos), w.start.clone())).collect())
    }

    pub fn first(&self, loc: Loc) -> Option<Vec<u8>> {
        let s = self.0.get(&loc)?;
        let hamza = qv_text::units::id("'");
        Some(if s.first() == Some(&hamza) { s.iter().take(2).copied().collect() } else { s.iter().take(1).copied().collect() })
    }
}

/// The audio as `qv listen --file` hears it (band-limited to 16 kHz), and as recorded (resampled only) for the energy.
pub fn decode(path: &Path) -> Result<(Vec<f32>, Vec<f32>)> {
    let (x, rate) = qv_audio::decode(Box::new(std::fs::File::open(path).with_context(|| path.display().to_string())?))?;
    Ok((qv_audio::resample::to_16k(&x, rate), qv_audio::resample::resample(&x, rate, 16000)))
}

fn abdal(name: &str, forms: &Forms) -> Result<Recording> {
    let dir = Path::new("data/eval/abdal");
    stamped(name, &dir.join(format!("{name}.wav")), &dir.join(format!("{name}.json")), forms)
}

/// The dev2 long files as onset recordings (`dev-onset`, a tuning set), named as their dev-long items.
pub fn dev_onsets(r: &Reference) -> Result<Vec<Recording>> {
    let forms = Forms::new(r);
    let name = |w: &Path| w.with_extension("").iter().rev().take(3).collect::<Vec<_>>().into_iter().rev().map(|c| c.to_string_lossy().into_owned()).collect::<Vec<_>>().join("/");
    dev_files(Path::new("data")).iter().map(|(w, j)| stamped(&name(w), w, j, &forms)).collect()
}

/// A recording with zaib stamps: an onset at each energy onset after a pause, on the stamped word nearest it.
fn stamped(name: &str, wav: &Path, json: &Path, forms: &Forms) -> Result<Recording> {
    let (samples, raw) = decode(wav)?;
    let e = energy(&raw);
    let words = zaib_words(json)?;
    let mut on = Vec::new();
    for (f, run) in onsets(&e) {
        let o = f as f32 / 100.0;
        let best = words.iter().enumerate().filter(|(_, w)| o - 0.2 <= w.start && w.start <= o + 1.0 && forms.0.contains_key(&w.loc)).min_by(|a, b| (a.1.start - o).abs().total_cmp(&(b.1.start - o).abs()));
        if let Some((i, w)) = best {
            on.push(Onset { t: o, word: i, pause: run as f32 / 100.0, first: forms.first(w.loc).unwrap() });
        }
    }
    Ok(Recording { name: name.to_string(), samples, words, onsets: on })
}

fn everyayah(name: &str, r: &Reference, forms: &Forms) -> Result<Recording> {
    let (mut samples, mut words, mut bounds, mut raw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for a in 1..=21u16 {
        let (x, r16) = decode(&PathBuf::from(format!("data/bench/cache/{name}/002{a:03}.mp3")))?;
        raw.extend(r16);
        let (t0, t1) = (samples.len() as f32 / 16000.0, (samples.len() + x.len()) as f32 / 16000.0);
        bounds.push((words.len(), t0));
        let v = r.verse(2, a).context("2:a in the reference")?;
        words.extend(r.verse_words(v).iter().map(|w| Word { loc: (w.surah, w.ayah, w.pos), start: if w.pos == 1 { t0 } else { f32::INFINITY }, end: t1 }));
        samples.extend(x);
    }
    let e = energy(&raw);
    let onsets = bounds
        .iter()
        .filter_map(|&(i, t0)| ayah_onset(&e, (t0 * 100.0) as usize).map(|(f, run)| Onset { t: f as f32 / 100.0, word: i, pause: run as f32 / 100.0, first: forms.first(words[i].loc).unwrap() }))
        .collect();
    Ok(Recording { name: name.to_string(), samples, words, onsets })
}

/// The seven onset recordings, Abdal's first.
pub fn onset_set(r: &Reference) -> Result<Vec<Recording>> {
    let forms = Forms::new(r);
    let mut out: Vec<Recording> = ABDAL.iter().map(|n| abdal(n, &forms)).collect::<Result<_>>()?;
    for n in EVERYAYAH {
        out.push(everyayah(n, r, &forms)?);
    }
    Ok(out)
}

/// The long-form precision files: (wav, timestamps), sorted.
pub fn long_files(root: &Path) -> Vec<(PathBuf, PathBuf)> {
    long_files_of(root, &LONG_SETS)
}

/// data/dev2's files whose stamps reach half their audio: Bandar Baleela's are all [0, 80] ms, so he has no truth.
pub fn dev_files(root: &Path) -> Vec<(PathBuf, PathBuf)> {
    let reach = |j: &Path| -> Option<bool> {
        let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(j).ok()?).ok()?;
        let end = v["segments"].as_array()?.iter().filter_map(|s| s.as_array()?.last()?.as_f64()).fold(0.0, f64::max);
        Some(2.0 * end >= v["metadata"]["audio_duration_ms"].as_f64()?)
    };
    long_files_of(root, &["dev2"]).into_iter().filter(|(_, j)| reach(j).unwrap_or(true)).collect()
}

/// `long_files` of other set dirs (data/dev2: the dev reciters, never scored).
pub fn long_files_of(root: &Path, sets: &[&str]) -> Vec<(PathBuf, PathBuf)> {
    let mut out = Vec::new();
    for set in sets {
        let Ok(readers) = std::fs::read_dir(root.join(set)) else { continue };
        for reader in readers.flatten() {
            for f in std::fs::read_dir(reader.path()).into_iter().flatten().flatten() {
                let p = f.path();
                if p.extension().is_some_and(|x| x == "wav") && p.with_extension("json").exists() {
                    out.push((p.clone(), p.with_extension("json")));
                }
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_as_numpy_does() {
        let v = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(percentile(&v, 50.0), 2.5);
        assert_eq!(percentile(&v, 10.0), 1.3);
        assert_eq!(percentile(&v, 100.0), 4.0);
    }

    #[test]
    fn an_onset_needs_a_quarter_second_of_silence_and_a_rise_to_speech() {
        let mut e = vec![0.0f32; 40];
        e.extend(vec![60.0; 40]);
        e.extend(vec![0.0; 10]);
        e.extend(vec![60.0; 40]);
        e.extend(vec![0.0; 30]);
        e.extend(vec![60.0; 40]);
        assert_eq!(onsets(&e), vec![(40, 40), (160, 30)], "10 frames of silence are not a pause");
        assert_eq!(first_sound(&e), Some(0.4));
    }

    #[test]
    fn dev_files_leave_out_empty_stamps() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let (all, dev) = (long_files_of(&root, &["dev2"]), dev_files(&root));
        let bandar = all.iter().filter(|(w, _)| w.to_string_lossy().contains("Bandar_Baleela")).count();
        assert!(dev.iter().all(|(w, _)| !w.to_string_lossy().contains("Bandar_Baleela")) && dev.len() + bandar == all.len());
    }
}
