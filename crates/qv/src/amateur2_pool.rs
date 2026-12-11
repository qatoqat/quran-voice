//! `qv amateur2-pool` (docs/latency/evalx.md): every candidate clip of a held-out tlog set's runs, judged once, alone
//! (a second of floor either side), by each judge: holds its ayah, opens with it, closes with it (latency_verify); and
//! the raw clip's edge levels, which need no model. The verdicts are cached per set, a column per judge, so a judge is
//! added without judging again with the others; `amateur2::choose` takes the clips whole under every judge of its panel.
use crate::amateur::{Set, audio_field, batches, clip_key, fnv};
use crate::amateur2::{LEAD, Panel, RATE, TAIL, choose, draws, ends, floor, levelled, stem};
use crate::data::Rng;
use crate::infer::Listener;
use crate::latency_replay::{Front, Row};
use crate::latency_truth::{energy, percentile};
use crate::latency_verify::{clips, closes};
use anyhow::{Context, Result};
use arrow_array::{BinaryArray, Float32Array, StringArray};
use qv_text::reference::Reference;
use qv_track::Chain;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(clap::Args)]
pub struct Amateur2PoolArgs {
    /// A judge, NAME=PATH: a Burn run directory (one unmasked forward) or a qv-nn .qvw as PATH:R (the posteriors its
    /// arm runs on, at lookahead R); repeatable. Each fills its own column of the cached pool; the others are kept.
    #[arg(long, default_value = "v5=runs/v5")]
    judge: Vec<String>,
    #[arg(long, value_enum)]
    set: Set,
    #[arg(long, default_value = "data/ref.json")]
    reference: PathBuf,
    /// Clips judged at once (each Burn judge keeps a copy of its model per job).
    #[arg(long, default_value_t = 2)]
    jobs: usize,
    /// Print what the cached pool gives; judge nothing.
    #[arg(long)]
    summary: bool,
}

/// A judged clip: where it is, what it is, its first and last 100 ms' loudest 10 ms frame (dB from its 90th
/// percentile frame, raw audio) and, per judge, whether it holds, opens and closes with its ayah.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub shard: String,
    pub row: usize,
    pub name: String,
    pub hash: u64,
    pub secs: f32,
    pub edge: [f32; 2],
    pub ok: BTreeMap<String, [bool; 3]>,
}

pub fn pool_path(set: Set) -> PathBuf {
    Path::new(crate::amateur2::DIR).join(format!("clips-{}.tsv", crate::amateur2::tag(set)))
}

/// The raw clip's edges: (first 100 ms, last 100 ms) loudest frame, dB from its 90th-percentile 10 ms frame.
pub fn edges(x: &[f32]) -> [f32; 2] {
    let e = energy(x);
    if e.len() < 20 {
        return [0.0; 2];
    }
    let p90 = percentile(&e, 90.0);
    let max = |v: &[f32]| v.iter().copied().fold(f32::MIN, f32::max) - p90;
    [max(&e[..10]), max(&e[e.len() - 10..])]
}

enum Model {
    Burn(Mutex<Vec<Listener>>),
    Nn(Box<crate::nn_post::Model>),
}

/// The text a clip is judged against: the reference, its chain, and each (surah, ayah, word)'s unit.
type Text<'a> = (&'a Reference, &'a Chain, &'a HashMap<(u16, u16, u16), u32>);

struct Judge {
    name: String,
    spec: String,
    model: Model,
}

impl Judge {
    fn load(spec: &str, jobs: usize) -> Result<Judge> {
        let (name, path) = spec.split_once('=').with_context(|| format!("--judge {spec}: NAME=PATH"))?;
        let model = match path.rsplit_once(':').filter(|(p, _)| p.ends_with(".qvw")) {
            Some((p, r)) => Model::Nn(Box::new(crate::nn_post::Model::load(Path::new(p), r.parse().with_context(|| format!("--judge {spec}: R"))?, 64)?)),
            None => Model::Burn(Mutex::new((0..jobs).map(|_| Listener::load_burn(Path::new(path), None)).collect::<Result<_>>()?)),
        };
        Ok(Judge { name: name.into(), spec: path.into(), model })
    }

    fn logp(&self, x: &[f32]) -> Vec<Row> {
        match &self.model {
            Model::Burn(free) => {
                let l = free.lock().unwrap().pop().expect("a listener per job");
                let lp = l.run_whole(&l.fbank(x), None);
                free.lock().unwrap().push(l);
                lp
            }
            Model::Nn(m) => m.posteriors(&qv_nn::Cx::new(None), &Front::of(x, crate::latency::SPEECH_LEVEL, 160).feats),
        }
    }

    /// One clip judged alone (a second of floor either side): holds its ayah, opens with it, closes with it.
    fn verdict(&self, (r, chain, at): Text, row: usize, name: &str, audio: &[f32]) -> [bool; 3] {
        let Some((s, a)) = clip_key(name) else { return [false; 3] };
        let Some(&w) = at.get(&(s, a, 1)) else { return [false; 3] };
        let mut rng = Rng(row as u64 * 2 + 1);
        let clip = levelled(audio);
        let x: Vec<f32> = floor(&mut rng, LEAD).into_iter().chain(clip.iter().copied()).chain(floor(&mut rng, TAIL)).collect();
        let lp = self.logp(&x);
        let (holds, opens) = clips(chain, &lp, &[(LEAD, w, w)], x.len() as f32 / RATE)[0];
        let to = ((LEAD + clip.len() as f32 / RATE) / 0.04).ceil() as usize + 3;
        [holds, opens, closes(&lp, &ends(r, (s, a)), ((LEAD / 0.04) as usize, to))]
    }
}

/// Names, durations and recording hashes of a shard's rows.
fn scan(parquet: &Path) -> Result<(Vec<String>, Vec<f32>, Vec<u64>)> {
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
    Ok((names, secs, hashes))
}

fn write_pool(path: &Path, set: Set, specs: &BTreeMap<String, String>, clips: &[Clip]) -> Result<()> {
    let mut text = format!("# amateur2 pool, set {}: candidate clips judged alone (1 s of floor either side), per judge holds/opens/closes (latency_verify); head/tail: the raw clip's loudest 10 ms frame in its first/last 100 ms, dB from its 90th percentile\n", crate::amateur2::tag(set));
    specs.iter().for_each(|(k, v)| text += &format!("# judge {k}: {v}\n"));
    text += "shard\trow\tname\thash\tsecs\thead\ttail";
    specs.keys().for_each(|k| text += &format!("\t{k}"));
    text.push('\n');
    for c in clips {
        text += &format!("{}\t{}\t{}\t{:016x}\t{:.3}\t{:.1}\t{:.1}", c.shard, c.row, c.name, c.hash, c.secs, c.edge[0], c.edge[1]);
        for k in specs.keys() {
            let v = c.ok.get(k).map_or("---".to_string(), |o| o.iter().map(|&b| if b { '1' } else { '0' }).collect());
            text += &format!("\t{v}");
        }
        text.push('\n');
    }
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(path, text)?;
    Ok(())
}

/// The cached pool and its judges' specs. The first format (one judge, gb, as holds/opens/closes columns and no edge
/// levels) reads as judge `gb` with NaN edges.
pub fn read_pool(path: &Path) -> Result<(Vec<Clip>, BTreeMap<String, String>)> {
    let text = std::fs::read_to_string(path).with_context(|| format!("{}: make it with `qv amateur2-pool`", path.display()))?;
    let mut specs = BTreeMap::new();
    let mut lines = text.lines().skip_while(|l| {
        if let Some(j) = l.strip_prefix("# judge ").and_then(|j| j.split_once(": ")) {
            specs.insert(j.0.to_string(), j.1.to_string());
        } else if let Some(run) = l.split_once("judged alone by ").map(|x| x.1.split(' ').next().unwrap_or("")) {
            specs.insert("gb".to_string(), run.to_string());
        }
        l.starts_with('#')
    });
    let head: Vec<&str> = lines.next().context("no header")?.split('\t').collect();
    let first = head.get(5) == Some(&"holds");
    let judges: Vec<String> = if first { vec!["gb".into()] } else { head[7..].iter().map(|s| s.to_string()).collect() };
    let mut out = Vec::new();
    for line in lines {
        let f: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(f.len() == head.len(), "{}: {line}", path.display());
        let bits = |x: &str| -> Option<[bool; 3]> { (x.len() == 3 && !x.contains('-')).then(|| [0, 1, 2].map(|i| &x[i..=i] == "1")) };
        let (edge, ok) = if first {
            let b = |x: &str| x == "1";
            ([f32::NAN; 2], BTreeMap::from([("gb".to_string(), [b(f[5]), b(f[6]), b(f[7])])]))
        } else {
            ([f[5].parse()?, f[6].parse()?], judges.iter().zip(&f[7..]).filter_map(|(j, v)| Some((j.clone(), bits(v)?))).collect())
        };
        out.push(Clip { shard: f[0].into(), row: f[1].parse()?, name: f[2].into(), hash: u64::from_str_radix(f[3], 16)?, secs: f[4].parse()?, edge, ok });
    }
    Ok((out, specs))
}

/// `qv amateur2-pool`: judge every candidate clip of the set's shards by each --judge, edges too, and cache them.
pub fn pool(a: Amateur2PoolArgs) -> Result<()> {
    let path = pool_path(a.set);
    if !a.summary {
        let r = Reference::load(&a.reference)?;
        let chain = Chain::new(&r);
        let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
        let jobs = a.jobs.max(1);
        let judges: Vec<Judge> = a.judge.iter().map(|j| Judge::load(j, jobs)).collect::<Result<_>>()?;
        let (old, mut specs) = if path.exists() { read_pool(&path)? } else { (vec![], BTreeMap::new()) };
        let old: HashMap<(String, usize), Clip> = old.into_iter().map(|c| ((c.shard.clone(), c.row), c)).collect();
        judges.iter().for_each(|j| _ = specs.insert(j.name.clone(), j.spec.clone()));
        let mut shards: Vec<PathBuf> = std::fs::read_dir("data/tlog")?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "parquet")).collect();
        shards.sort();
        let mut seen: BTreeMap<String, HashSet<u64>> = BTreeMap::new();
        let mut mine = Vec::new();
        for p in &shards {
            let (names, secs, hashes) = scan(p)?;
            seen.insert(stem(p), hashes.iter().copied().collect());
            if a.set.shards().contains(p) {
                mine.push((p.clone(), names, secs, hashes));
            }
        }
        anyhow::ensure!(mine.len() == a.set.shards().len(), "missing shards of {:?}: {:?}", a.set, a.set.shards());
        let mut out = Vec::new();
        for (p, names, secs, hashes) in &mine {
            let shard = stem(p);
            let elsewhere: HashSet<u64> = seen.iter().filter(|(k, _)| **k != shard).flat_map(|(_, h)| h.iter().copied()).collect();
            let rows = crate::amateur2::candidates(names, secs, hashes, &elsewhere);
            eprintln!("{shard}: {} candidate clips", rows.len());
            let wanted: HashSet<usize> = rows.iter().copied().collect();
            let mut row = 0;
            for batch in batches(p, &["audio.bytes"])? {
                let batch = batch?;
                let bytes: &BinaryArray = audio_field(&batch, "bytes");
                let todo: Vec<usize> = (0..batch.num_rows()).filter(|i| wanted.contains(&(row + i))).collect();
                let got: Vec<Result<Clip>> = crate::latency::par(&todo, jobs, |&i| {
                    let x = qv_audio::decode_bytes_16k(bytes.value(i).to_vec())?;
                    let k = row + i;
                    let mut c = old.get(&(shard.clone(), k)).cloned().unwrap_or_else(|| Clip { shard: shard.clone(), row: k, name: names[k].clone(), hash: hashes[k], secs: secs[k], edge: [0.0; 2], ok: BTreeMap::new() });
                    anyhow::ensure!(c.hash == hashes[k] && c.name == names[k], "{shard} row {k}: not the clip the cache holds");
                    c.edge = edges(&x);
                    judges.iter().for_each(|j| _ = c.ok.insert(j.name.clone(), j.verdict((&r, &chain, &at), k, &names[k], &x)));
                    Ok(c)
                });
                for g in got {
                    out.push(g?);
                }
                row += batch.num_rows();
                eprint!("\r{shard}: judged {}/{}", out.iter().filter(|c| c.shard == shard).count(), rows.len());
            }
            eprintln!();
        }
        write_pool(&path, a.set, &specs, &out)?;
        println!("{} clips -> {}", out.len(), path.display());
    }
    let (pool, specs) = read_pool(&path)?;
    summary(a.set, &pool, &specs);
    Ok(())
}

fn summary(set: Set, pool: &[Clip], specs: &BTreeMap<String, String>) {
    let all: Vec<&str> = specs.keys().map(String::as_str).collect();
    for shard in set.shards().iter().map(|p| stem(p)) {
        let mine: Vec<Clip> = pool.iter().filter(|c| c.shard == shard).cloned().collect();
        let quiet = mine.iter().filter(|c| Panel::quiet(c)).count();
        let per: Vec<String> = all.iter().map(|j| format!("{j} {}", mine.iter().filter(|c| c.ok.get(*j).is_some_and(|o| o.iter().all(|&x| x))).count())).collect();
        println!("{shard}: {} clips; whole by {}; edges quiet {quiet}", mine.len(), per.join(", "));
        let mut panels: Vec<Panel> = all.iter().map(|j| Panel::parse(j)).collect();
        panels.extend([Panel::default(), Panel::parse(&all.join("+"))]);
        for p in panels {
            let chosen = choose(&mine, draws(set), &p);
            let runs: HashSet<&str> = chosen.iter().map(|c| c.0.as_str()).collect();
            let by: Vec<String> = (1..=draws(set)).map(|d| chosen.iter().filter(|c| c.1 == d).count().to_string()).collect();
            println!("  panel {:<16} whole {:>5}; {} runs, readings by draw {}", p.name(), mine.iter().filter(|c| p.whole(c)).count(), runs.len(), by.join("/"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_cache_reads_back_and_the_first_format_as_gb() {
        let dir = std::env::temp_dir().join(format!("qv-a2-{}", std::process::id()));
        let p = dir.join("clips.tsv");
        let mk = |row: usize, ok: Vec<(&str, [bool; 3])>| Clip { shard: "x".into(), row, name: format!("2_5_{row}.flac"), hash: row as u64, secs: 3.0, edge: [-30.5, -12.0], ok: ok.into_iter().map(|(k, v)| (k.to_string(), v)).collect() };
        let clips = vec![mk(3, vec![("gb", [true; 3]), ("v5", [true, false, true])]), mk(9, vec![("v5", [false, true, false])])];
        let specs = BTreeMap::from([("gb".to_string(), "runs/g".to_string()), ("v5".to_string(), "runs/v5".to_string())]);
        write_pool(&p, Set::Test, &specs, &clips).unwrap();
        assert_eq!(read_pool(&p).unwrap(), (clips, specs), "a judge a clip lacks stays missing");
        std::fs::write(&p, "# amateur2 pool, set test: clips judged alone by runs/g (one unmasked forward); holds\nshard\trow\tname\thash\tsecs\tholds\topens\tcloses\nx\t3\t2_5_3.flac\t0000000000000003\t3.000\t1\t0\t1\n").unwrap();
        let (c, s) = read_pool(&p).unwrap();
        assert_eq!((c[0].ok["gb"], c[0].edge[0].is_nan(), s["gb"].as_str()), ([true, false, true], true, "runs/g"));
        std::fs::remove_dir_all(&dir).unwrap();
        let tone: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.3).sin() * if (1600..14400).contains(&i) { 0.3 } else { 0.0003 }).collect();
        assert!(edges(&tone).iter().all(|&e| e < -30.0), "{:?}", edges(&tone));
        assert!(edges(&tone[1600..14400]).iter().all(|&e| e > -5.0), "cut at both ends");
    }
}
