//! `qv jumps-gen`: the jumps set (docs/latency/jumps.md). Each reading is whole EveryAyah ayah files of one bench
//! reciter, nothing cut, joined by 1.0–1.5 s of near-digital silence (a separate recitation at every join), with one
//! ayah-level jump or none (jumps_pick). A file is taken only when it decodes whole and opens and closes in silence
//! (no ayah cut at its edge, no part of another); missing files are fetched one by one with a pause; the audio and
//! manifest stay under `--out` (git-ignored) and are never played.
use crate::data::Rng;
use crate::jumps_pick::{Ayahs, Jump, Plan, plans};
use crate::latency_truth::{EVERYAYAH, energy, percentile, thresholds};
use anyhow::{Context, Result};
use qv_text::reference::Reference;
use qv_track::Chain;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct JumpsGenArgs {
    #[arg(long, default_value = "data/bench/jumps")]
    pub out: PathBuf,
    #[arg(long, default_value = "data/bench/cache")]
    pub cache: PathBuf,
    /// EveryAyah folders (bench reciters only: never trained on). Not al-Qahtaanee by default: his files start inside
    /// their first sound and many end on the next ayah's onset, which `clean` refuses.
    #[arg(long, value_delimiter = ',', default_values_t = RECITERS.map(String::from))]
    pub reciters: Vec<String>,
    /// Surahs the readings come from.
    #[arg(long, value_delimiter = ',', default_value = "36,2,18")]
    pub pool: Vec<u16>,
    /// Readings of each jump kind and of nulls, the same for every reciter.
    #[arg(long, default_value_t = 4)]
    pub per: usize,
    /// Longest ayah taken (required units).
    #[arg(long, default_value_t = 160)]
    pub max_units: usize,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Refuse to fetch more files than this.
    #[arg(long, default_value_t = 300)]
    pub fetch_max: usize,
    /// Pause between fetches (ms).
    #[arg(long, default_value_t = 1500)]
    pub delay_ms: u64,
    /// Print the plans and the files missing; fetch and write nothing.
    #[arg(long)]
    pub dry_run: bool,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
}

/// One ayah file as placed: (surah, ayah) and its first and last sample's time (s).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Piece {
    pub surah: u16,
    pub ayah: u16,
    pub start: f32,
    pub end: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub reciter: String,
    pub wav: PathBuf,
    pub jump: Jump,
    /// Index into `pieces` of the first ayah after the jump.
    pub at: Option<usize>,
    pub pieces: Vec<Piece>,
}

pub const RECITERS: [&str; 2] = [EVERYAYAH[0], EVERYAYAH[2]];
const RATE: f32 = 16000.0;
/// A file's first and last frames (10 ms) must stay this far (dB) under its 90th-percentile level.
const EDGE: usize = 10;
const EDGE_DB: f32 = 15.0;
const LEAD: f32 = 0.5;
const TAIL: f32 = 1.5;
/// Silence put between two ayah files (s): at least `GAP`, up to `GAP` + `SPREAD`.
pub const GAP: f32 = 1.0;
const SPREAD: f32 = 0.5;
/// The silence's dither (peak), far under any recording's floor.
const DITHER: f32 = 3e-4;

pub(crate) fn file(cache: &Path, reciter: &str, (s, a): (u16, u16)) -> PathBuf {
    cache.join(reciter).join(format!("{s:03}{a:03}.mp3"))
}

fn silence(rng: &mut Rng, secs: f32) -> impl Iterator<Item = f32> + '_ {
    (0..(secs * RATE) as usize).map(move |_| (rng.f() - 0.5) * 2.0 * DITHER)
}

/// A reading's audio: whole files in order with a pause at every join, and where each lies.
pub fn render(files: &[Vec<f32>], plan: &Plan, seed: u64) -> (Vec<f32>, Vec<Piece>, Vec<(usize, usize)>) {
    let mut rng = Rng(seed | 1);
    let mut x: Vec<f32> = silence(&mut rng, LEAD).collect();
    let (mut pieces, mut joins) = (Vec::new(), Vec::new());
    for (k, (f, &(surah, ayah))) in files.iter().zip(&plan.ayahs).enumerate() {
        if k > 0 {
            let (a, pause) = (x.len(), GAP + SPREAD * rng.f());
            x.extend(silence(&mut rng, pause));
            joins.push((a, x.len()));
        }
        let start = x.len() as f32 / RATE;
        x.extend_from_slice(f);
        pieces.push(Piece { surah, ayah, start, end: x.len() as f32 / RATE });
    }
    x.extend(silence(&mut rng, TAIL));
    (x, pieces, joins)
}

/// Every join's put-in silence is under the harness's silence threshold for at least `GAP` s.
pub fn joins_silent(x: &[f32], joins: &[(usize, usize)]) -> bool {
    let e = energy(x);
    let (sil, _) = thresholds(&e);
    joins.iter().all(|&(a, b)| b - a >= (GAP * RATE) as usize && e[a.div_ceil(160)..b / 160].iter().all(|&v| v < sil))
}

/// A file opens and closes in silence: no sound cut at its first or last 100 ms.
pub fn clean(f: &[f32]) -> bool {
    let e = energy(f);
    if e.len() < 4 * EDGE {
        return false;
    }
    let quiet = percentile(&e, 90.0) - EDGE_DB;
    e[..EDGE].iter().chain(&e[e.len() - EDGE..]).all(|&v| v < quiet)
}

/// A file's samples at 16 kHz, every packet decoded.
pub(crate) fn load(path: &Path) -> Result<Vec<f32>> {
    let (x, rate) = qv_audio::decode_strict(Box::new(std::fs::File::open(path).with_context(|| path.display().to_string())?)).with_context(|| path.display().to_string())?;
    Ok(qv_audio::resample::resample(&x, rate, 16000))
}

pub(crate) fn fetch(agent: &ureq::Agent, path: &Path, reciter: &str, (s, a): (u16, u16)) -> Result<()> {
    let url = format!("https://everyayah.com/data/{reciter}/{s:03}{a:03}.mp3");
    let bytes = agent.get(&url).call().with_context(|| url.clone())?.into_body().read_to_vec()?;
    anyhow::ensure!(bytes.len() > 1000, "{url}: {} bytes", bytes.len());
    std::fs::create_dir_all(path.parent().unwrap())?;
    let part = path.with_extension("part");
    std::fs::write(&part, bytes)?;
    std::fs::rename(&part, path)?;
    Ok(())
}

pub fn run(a: JumpsGenArgs) -> Result<()> {
    anyhow::ensure!(a.reciters.iter().all(|r| EVERYAYAH.contains(&r.as_str())), "bench reciters only: {EVERYAYAH:?}");
    let r = Reference::load(&a.reference)?;
    let ay = Ayahs::new(&Chain::new(&r));
    let local = |x: &(u16, u16)| a.reciters.iter().all(|rc| file(&a.cache, rc, *x).exists());
    let have: HashSet<(u16, u16)> = a.pool.iter().flat_map(|&s| (1..=300).map(move |v| (s, v))).filter(local).collect();
    let ps = plans(&ay, &a.pool, a.per, a.max_units, a.seed, &have);
    let mut missing = std::collections::BTreeSet::new();
    for rc in &a.reciters {
        missing.extend(ps.iter().flat_map(|p| p.ayahs.iter()).filter(|x| !file(&a.cache, rc, **x).exists()).map(|&x| (rc.clone(), x)));
    }
    for p in &ps {
        let keys: Vec<String> = p.ayahs.iter().map(|(s, v)| format!("{s}:{v}")).collect();
        println!("{:<8} {}", p.jump.name(), keys.join(" "));
    }
    println!("{} readings a reciter, {} reciters; {} files to fetch", ps.len(), a.reciters.len(), missing.len());
    if a.dry_run {
        return Ok(());
    }
    anyhow::ensure!(missing.len() <= a.fetch_max, "{} files to fetch > --fetch-max {}", missing.len(), a.fetch_max);
    let agent: ureq::Agent = ureq::Agent::config_builder().ip_family(ureq::config::IpFamily::Ipv4Only).build().into();
    for (k, (rc, x)) in missing.iter().enumerate() {
        if k > 0 {
            std::thread::sleep(std::time::Duration::from_millis(a.delay_ms));
        }
        fetch(&agent, &file(&a.cache, rc, *x), rc, *x)?;
        eprint!("\rfetched {}/{}", k + 1, missing.len());
    }
    if !missing.is_empty() {
        eprintln!();
    }
    let mut audio: HashMap<PathBuf, Vec<f32>> = HashMap::new();
    for rc in &a.reciters {
        for &x in ps.iter().flat_map(|p| &p.ayahs) {
            let f = file(&a.cache, rc, x);
            if !audio.contains_key(&f) {
                audio.insert(f.clone(), load(&f)?);
            }
        }
    }
    let mut bad: Vec<String> = audio.iter().filter(|(_, x)| !clean(x)).map(|(f, _)| f.display().to_string()).collect();
    bad.sort();
    anyhow::ensure!(bad.is_empty(), "{} files do not open and close in silence (cut, or part of another ayah): {bad:?}", bad.len());
    let mut entries = Vec::new();
    for rc in &a.reciters {
        for (k, p) in ps.iter().enumerate() {
            let files: Vec<Vec<f32>> = p.ayahs.iter().map(|&x| audio[&file(&a.cache, rc, x)].clone()).collect();
            let (x, pieces, joins) = render(&files, p, a.seed.wrapping_mul(1000).wrapping_add(k as u64));
            anyhow::ensure!(joins_silent(&x, &joins), "{rc} {k}: a join is not silent for {GAP} s");
            let wav = a.out.join(rc).join(format!("{k:02}-{}.wav", p.jump.name()));
            std::fs::create_dir_all(wav.parent().unwrap())?;
            std::fs::write(&wav, crate::feedback::wav16(&x))?;
            entries.push(Entry { name: format!("{rc}/{k:02}-{}", p.jump.name()), reciter: rc.clone(), wav, jump: p.jump, at: p.at, pieces });
        }
    }
    let path = a.out.join("manifest.json");
    std::fs::write(&path, serde_json::to_string_pretty(&entries)?)?;
    println!("{} readings -> {}", entries.len(), path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_file_is_kept_whole_with_a_second_of_silence_between() {
        let tone = |n: usize| (0..n).map(|i| (i as f32 * 0.3).sin() * 0.3).collect::<Vec<f32>>();
        let files = vec![tone(32000), tone(20000), tone(24000)];
        let plan = Plan { jump: Jump::Repeat, ayahs: vec![(36, 5), (36, 6), (36, 6)], at: Some(2) };
        let (x, pieces, joins) = render(&files, &plan, 3);
        assert_eq!(pieces.len(), 3);
        for (p, f) in pieces.iter().zip(&files) {
            let a = (p.start * RATE).round() as usize;
            assert_eq!(&x[a..a + f.len()], &f[..], "whole and unchanged");
            assert!((p.end - p.start - f.len() as f32 / RATE).abs() < 1e-3);
        }
        assert!(pieces.windows(2).all(|w| w[1].start - w[0].end >= GAP), "{pieces:?}");
        assert!(joins_silent(&x, &joins));
        assert!(!joins_silent(&x, &[(joins[0].0, joins[0].0 + 8000)]), "half a second is not a join");
        assert_eq!(render(&files, &plan, 3).0, x, "seeded");
    }

    #[test]
    fn a_file_must_open_and_close_in_silence() {
        let quiet = |n: usize| vec![1e-4f32; n];
        let tone = |n: usize| (0..n).map(|i| (i as f32 * 0.3).sin() * 0.3).collect::<Vec<f32>>();
        let whole = [quiet(3200), tone(32000), quiet(3200)].concat();
        assert!(clean(&whole));
        assert!(!clean(&[quiet(320), tone(32000), quiet(3200)].concat()), "voice within 20 ms of the start");
        assert!(!clean(&[quiet(3200), tone(32000), quiet(8000), tone(1600)].concat()), "the next ayah's onset at the end");
        assert!(!clean(&tone(800)));
    }
}
