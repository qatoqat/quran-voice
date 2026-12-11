//! `qv dev2-align` (docs/latency/evalx.md): word stamps for the data/dev2 files whose own are empty (Bandar Baleela's,
//! every word [0, 80] ms), by forced alignment of a frozen listener's block posteriors to the isti'adha, the basmala
//! and then every unit of the surah in order. Dev truth only (`dev-long2`), never a scoreboard set's. `--check` aligns
//! the files that have stamps as well and prints how far the aligned word starts fall from them.
use crate::infer::Listener;
use crate::latency_truth::{Loc, decode, dev_files, long_files_of, zaib_words};
use anyhow::{Context, Result};
use qv_text::reference::Reference;
use qv_track::Chain;
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

pub const DIR: &str = "data/bench/evalx-dev2";

#[derive(clap::Args)]
pub struct Dev2AlignArgs {
    /// The aligner (its Burn model's block path, as bench-drift's).
    #[arg(long, default_value = "runs/kaggle-g/runs/g-b/avg")]
    run: PathBuf,
    #[arg(long, default_value = "data/ref.json")]
    reference: PathBuf,
    #[arg(long, default_value = DIR)]
    out: PathBuf,
    /// Also align the stamped files and compare (their aligned stamps go to <out>/check, which no set reads).
    #[arg(long)]
    check: bool,
}

/// Chain positions in order, how many come before the surah, and each surah word with its first index among them.
type Seq = (Vec<usize>, usize, Vec<(Loc, usize)>);

/// The positions aligned: the isti'adha and the basmala (said before the surah, scored as formulas), then the surah's.
fn sequence(chain: &Chain, surah: u16) -> Option<Seq> {
    let unit = |w: usize| chain.word_start.get(w).map_or(chain.len(), |&u| u as usize);
    let w0 = chain.loc.iter().position(|l| l.0 == surah)?;
    let w1 = (w0..chain.loc.len()).find(|&w| chain.loc[w].0 != surah).unwrap_or(chain.loc.len());
    let b0 = chain.loc.iter().position(|&l| l == (1, 1, 1))?;
    let b1 = chain.loc.iter().position(|&l| l == (1, 2, 1))?;
    let mut seq: Vec<usize> = chain.istiadha().map_or(vec![], |(a, b)| (a..=b).collect());
    seq.extend(unit(b0)..unit(b1));
    let pre = seq.len();
    let words = (w0..w1).map(|w| (chain.loc[w], pre + unit(w) - unit(w0))).collect();
    seq.extend(unit(w0)..unit(w1));
    Some((seq, pre, words))
}

/// The surah's words as (loc, start s, end s): each starts at the frame its first unit is entered, ends where the next
/// starts (the last where its last unit is left).
pub fn align(l: &Listener, chain: &Chain, x: &[f32], surah: u16) -> Result<Vec<(Loc, f32, f32)>> {
    let (seq, _, words) = sequence(chain, surah).context("surah or basmala not in the chain")?;
    let mut c = chain.clone();
    c.unit = seq.iter().map(|&j| chain.unit[j]).collect();
    c.alt = seq.iter().map(|&j| chain.alt[j]).collect();
    c.opt = seq.iter().map(|&j| chain.opt[j]).collect();
    let post = l.run_block(&l.fbank(x));
    let spans = qv_track::align::viterbi(&c, &post.logp, 0, seq.len());
    let last = spans.last().map_or(0.0, |s| (s.start + s.frames) as f32 * 0.04);
    let starts: Vec<f32> = words.iter().map(|&(_, p)| spans.iter().find(|s| s.pos >= p).map_or(last, |s| s.start as f32 * 0.04)).collect();
    Ok(words.iter().enumerate().map(|(k, &(loc, _))| (loc, starts[k], starts.get(k + 1).copied().unwrap_or(last).max(starts[k]))).collect())
}

/// The words in data/dev2's json form (what `zaib_words` reads), the source's metadata kept.
fn write(path: &Path, meta: &serde_json::Value, how: &str, words: &[(Loc, f32, f32)]) -> Result<()> {
    let mut verses: BTreeMap<(u16, u16), Vec<serde_json::Value>> = BTreeMap::new();
    for &((s, a, w), t0, t1) in words {
        verses.entry((s, a)).or_default().push(json!({"wordIndex": w, "startTime": (t0 * 1000.0).round() as i64, "endTime": (t1 * 1000.0).round() as i64}));
    }
    let mut meta = meta.clone();
    meta["pipeline"] = json!(how);
    let verses: Vec<serde_json::Value> = verses.into_iter().map(|((s, a), w)| json!({"verseId": a, "key": format!("{s}:{a}"), "words": w})).collect();
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(path, serde_json::to_string(&json!({"metadata": meta, "verses": verses}))?)?;
    Ok(())
}

fn aligned_path(out: &Path, wav: &Path) -> PathBuf {
    let reader = wav.parent().and_then(|p| p.file_name()).unwrap_or_default();
    out.join(reader).join(wav.with_extension("json").file_name().unwrap_or_default())
}

/// data/dev2's files with truth: their own stamps where those reach half the audio (`dev_files`), else the aligned
/// ones under `aligned` when made; others left out.
pub fn dev_files2(root: &Path, aligned: &Path) -> Vec<(PathBuf, PathBuf)> {
    let own: HashSet<PathBuf> = dev_files(root).into_iter().map(|x| x.0).collect();
    long_files_of(root, &["dev2"])
        .into_iter()
        .filter_map(|(w, j)| {
            let a = aligned_path(aligned, &w);
            if own.contains(&w) { Some((w, j)) } else { a.exists().then_some((w, a)) }
        })
        .collect()
}

/// Aligned word starts against stamped ones: (words, median signed s, median |s|, p90 |s|, share within 0.2 s).
fn compare(aligned: &[(Loc, f32, f32)], stamped: &[(Loc, f32)]) -> (usize, f32, f32, f32, f32) {
    let at: BTreeMap<Loc, f32> = aligned.iter().map(|&(l, t, _)| (l, t)).collect();
    let mut d: Vec<f32> = stamped.iter().filter_map(|(l, t)| at.get(l).map(|a| a - t)).collect();
    if d.is_empty() {
        return (0, f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    }
    let q = |v: &mut Vec<f32>, p: f64| {
        v.sort_by(f32::total_cmp);
        crate::latency_truth::percentile(v, p)
    };
    let signed = q(&mut d, 50.0);
    let mut abs: Vec<f32> = d.iter().map(|x| x.abs()).collect();
    let near = abs.iter().filter(|&&x| x <= 0.2).count() as f32 / abs.len() as f32;
    (d.len(), signed, q(&mut abs, 50.0), q(&mut abs, 90.0), near)
}

pub fn run(a: Dev2AlignArgs) -> Result<()> {
    let r = Reference::load(&a.reference)?;
    let chain = Chain::new(&r);
    let l = Listener::load_burn(&a.run, None)?;
    let root = Path::new("data");
    let own: HashSet<PathBuf> = dev_files(root).into_iter().map(|x| x.0).collect();
    for (wav, json) in long_files_of(root, &["dev2"]) {
        let stamped = own.contains(&wav);
        if stamped && !a.check {
            continue;
        }
        let surah: u16 = wav.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse().ok()).context("dev2 files are named by surah")?;
        let words = align(&l, &chain, &decode(&wav)?.0, surah)?;
        if stamped {
            let truth: Vec<(Loc, f32)> = zaib_words(&json)?.iter().map(|w| (w.loc, w.start)).collect();
            let (n, signed, med, p90, near) = compare(&words, &truth);
            println!("{}: {n} words; aligned - stamped start median {signed:+.3} s, |d| median {med:.3} p90 {p90:.3} s, within 0.2 s {:.1}%", wav.display(), 100.0 * near);
            let meta: serde_json::Value = serde_json::from_reader(std::fs::File::open(&json)?)?;
            write(&aligned_path(&a.out.join("check"), &wav), &meta["metadata"], "qv dev2-align --check", &words)?;
        } else {
            let meta: serde_json::Value = serde_json::from_reader(std::fs::File::open(&json)?)?;
            let out = aligned_path(&a.out, &wav);
            write(&out, &meta["metadata"], &format!("qv dev2-align {} (block posteriors, Viterbi over isti'adha + basmala + surah)", a.run.display()), &words)?;
            println!("{}: {} words aligned, last ends {:.1} s -> {}", wav.display(), words.len(), words.last().map_or(0.0, |w| w.2), out.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_words_read_back_as_stamps() {
        let dir = std::env::temp_dir().join(format!("qv-dev2-align-{}", std::process::id()));
        let p = dir.join("r/036.json");
        let words = vec![((36, 1, 1), 9.0, 10.5), ((36, 2, 1), 11.0, 11.8), ((36, 2, 2), 11.8, 12.6)];
        write(&p, &json!({"reciter": "x", "audio_duration_ms": 20000}), "test", &words).unwrap();
        let back = zaib_words(&p).unwrap();
        assert_eq!(back.iter().map(|w| (w.loc, w.start, w.end)).collect::<Vec<_>>(), words);
        assert_eq!(compare(&words, &[((36, 1, 1), 9.1), ((36, 2, 1), 10.0)]).0, 2);
        assert!((compare(&words, &[((36, 1, 1), 9.1), ((36, 2, 1), 11.0)]).1 + 0.05).abs() < 1e-6);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_sequence_is_the_formulas_then_the_surah_in_order() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let Ok(r) = Reference::load(&p) else { return };
        let chain = Chain::new(&r);
        let (seq, pre, words) = sequence(&chain, 36).unwrap();
        assert_eq!(words[0], ((36, 1, 1), pre));
        assert!(words.windows(2).all(|w| w[0].1 < w[1].1) && words.iter().all(|w| w.0.0 == 36));
        assert_eq!(seq[pre], chain.word_start[chain.loc.iter().position(|&l| l == (36, 1, 1)).unwrap()] as usize);
        assert!(seq[pre..].windows(2).all(|w| w[1] == w[0] + 1), "the surah's units, every one");
        assert!(pre > 0 && seq[..pre].iter().all(|&j| chain.loc[chain.word[j] as usize].0 <= 1));
    }
}
