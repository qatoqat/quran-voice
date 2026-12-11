//! `qv jumps2-gen`: the jumps set split by reader (docs/latency/evalx.md). Readings are made as jumps-gen makes them
//! (whole EveryAyah files, 1.0-1.5 s of silence at every join, one ayah-level jump or none), each split from its own
//! readers and surahs: dev from the bench readers, tuned on but never trained on; test from readers no model has heard.
//! A reader whose files at hand are cut or carry fragments of the neighbouring ayahs is refused (jumps2_edges), a file
//! that is either is never used, nor an ayah recited as another of its surah, nor an ayah in more than `--reuse`
//! readings. Files are fetched only with `--fetch`; audio stays under data/bench/jumps2.
use crate::jumps2_edges::{FileEdge, Survey, check, report};
use crate::jumps_gen::{Entry, GAP, fetch, file, joins_silent, load, render};
use crate::jumps_pick::{Ayahs, JUMPS, Plan, plans_with};
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::Chain;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const DIR: &str = "data/bench/jumps2";

#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Split {
    Dev,
    Test,
}

impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Split::Dev => "dev",
            Split::Test => "test",
        }
    }

    /// Surahs the split's readings come from, disjoint between splits.
    pub fn pool(self) -> &'static [u16] {
        match self {
            Split::Dev => &[36, 2, 18],
            Split::Test => &[20, 26, 37],
        }
    }

    fn per(self) -> usize {
        match self {
            Split::Dev => 8,
            Split::Test => 16,
        }
    }

    pub fn readers(self) -> Vec<&'static str> {
        READERS.iter().filter(|r| r.1 == self).map(|r| r.0).collect()
    }
}

/// EveryAyah folders by split. Dev: the bench readers (Jibreel and Qahtaanee sat in validation splits, Ayman never in
/// one used for training). Test: readers in no training index (data/feats, feats-c, feats-site, feats-zaib), kept out
/// of future ones by nn_data::bench_reciters, with `ALIASES`.
pub const READERS: [(&str, Split); 4] = [
    ("Muhammad_Jibreel_64kbps", Split::Dev),
    ("Ayman_Sowaid_64kbps", Split::Dev),
    ("Ibrahim_Akhdar_32kbps", Split::Test),
    ("Nabil_Rifa3i_48kbps", Split::Test),
];

/// The test readers under the names other sources (zaibihassan's) file them, for training's exclusion by name.
pub const ALIASES: [&str; 2] = ["Ibrahim_Al_Akhdar", "Nabil_Ar_Rifai"];

pub fn manifest(split: Split) -> PathBuf {
    Path::new(DIR).join(split.name()).join("manifest.json")
}

/// A jumps2 reading: a jumps-set entry, its split and the plans' group (one bootstrap cluster per plan within it).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry2 {
    #[serde(flatten)]
    pub entry: Entry,
    pub split: String,
    pub group: String,
}

#[derive(clap::Args)]
pub struct Jumps2GenArgs {
    #[arg(long, value_enum)]
    pub split: Split,
    #[arg(long, default_value = DIR)]
    pub out: PathBuf,
    #[arg(long, default_value = "data/bench/cache")]
    pub cache: PathBuf,
    /// Readings of each jump kind and of nulls, the same for every reader (dev 8, test 16).
    #[arg(long)]
    pub per: Option<usize>,
    /// Surahs instead of the split's own (never the other split's).
    #[arg(long, value_delimiter = ',')]
    pub pool: Vec<u16>,
    /// Readings an ayah may be in.
    #[arg(long, default_value_t = 2)]
    pub reuse: usize,
    #[arg(long, default_value_t = 160)]
    pub max_units: usize,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Fetch the files the plans need from everyayah.com (otherwise only files at hand are read).
    #[arg(long)]
    pub fetch: bool,
    #[arg(long, default_value_t = 400)]
    pub fetch_max: usize,
    #[arg(long, default_value_t = 1500)]
    pub delay_ms: u64,
    /// Print the plans and the files missing; fetch and write nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Fragment-shaped files a reader may have and still be taken (each left out); 0 refuses any such reader.
    #[arg(long, default_value_t = 0)]
    pub allow_fragments: usize,
    /// Some of the split's readers only.
    #[arg(long, value_delimiter = ',')]
    pub readers: Vec<String>,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
}

struct Files<'a> {
    cache: &'a Path,
    readers: &'a [&'static str],
    audio: HashMap<PathBuf, Vec<f32>>,
    bad: HashSet<(u16, u16)>,
    judged: Survey,
}

impl Files<'_> {
    fn at_hand(&self, x: (u16, u16)) -> bool {
        self.readers.iter().all(|rc| file(self.cache, rc, x).exists())
    }

    /// Decodes and judges every reader's file of `x` at hand not judged yet, keeping those of `pool`; an ayah with a
    /// file that is cut or fragment-shaped is bad.
    fn judge(&mut self, x: (u16, u16), pool: &HashSet<(u16, u16)>) -> Result<()> {
        for rc in self.readers {
            let f = file(self.cache, rc, x);
            let name = f.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
            if self.judged.get(*rc).is_some_and(|j| j.contains_key(&name)) || !f.exists() {
                continue;
            }
            let a = load(&f)?;
            let e = FileEdge::of(&a);
            self.judged.entry(rc.to_string()).or_default().insert(name, e);
            if pool.contains(&x) {
                if !e.ok() {
                    self.bad.insert(x);
                }
                self.audio.insert(f, a);
            }
        }
        Ok(())
    }

    /// Every file of the readers' at hand (`SSSAAA.mp3`), the pool's kept.
    fn survey(&mut self, pool: &HashSet<(u16, u16)>) -> Result<()> {
        let mut all = BTreeSet::new();
        for rc in self.readers {
            for e in std::fs::read_dir(self.cache.join(rc)).into_iter().flatten().flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if let Some(d) = n.strip_suffix(".mp3").filter(|d| d.len() == 6)
                    && let (Ok(s), Ok(v)) = (d[..3].parse(), d[3..].parse())
                {
                    all.insert((s, v));
                }
            }
        }
        all.into_iter().try_for_each(|x| self.judge(x, pool))
    }
}

pub fn run(a: Jumps2GenArgs) -> Result<()> {
    let split = a.split;
    let readers: Vec<&'static str> = split.readers().into_iter().filter(|r| a.readers.is_empty() || a.readers.iter().any(|x| x == r)).collect();
    anyhow::ensure!(!readers.is_empty() && a.readers.iter().all(|x| readers.contains(&x.as_str())), "--readers {:?}: of {:?}", a.readers, split.readers());
    let other = if split == Split::Dev { Split::Test } else { Split::Dev };
    let surahs = if a.pool.is_empty() { split.pool().to_vec() } else { a.pool.clone() };
    anyhow::ensure!(surahs.iter().all(|s| !other.pool().contains(s)), "the splits' surahs overlap");
    let r = Reference::load(&a.reference)?;
    let ay = Ayahs::new(&Chain::new(&r));
    let per = a.per.unwrap_or(split.per());
    let mut fs = Files { cache: &a.cache, readers: &readers, audio: HashMap::new(), bad: HashSet::new(), judged: BTreeMap::new() };
    let pool: Vec<(u16, u16)> = surahs.iter().flat_map(|&s| (1..=300).map(move |v| (s, v))).collect();
    let in_pool: HashSet<(u16, u16)> = pool.iter().copied().collect();
    fs.survey(&in_pool)?;
    print!("{}", report(&fs.judged));
    check(&fs.judged, a.allow_fragments)?;
    let (cache, mut fetched) = (&a.cache, 0);
    let ps = loop {
        let have: HashSet<(u16, u16)> = pool.iter().copied().filter(|x| fs.at_hand(*x)).collect();
        let allow = |p: &Plan| p.ayahs.iter().all(|&x| !ay.refrain(x) && !fs.bad.contains(&x) && (a.fetch || have.contains(&x)));
        let ps = plans_with(&ay, &surahs, per, a.max_units, a.seed, &have, &allow, a.reuse);
        let missing: BTreeSet<(&str, (u16, u16))> = readers.iter().flat_map(|&rc| ps.iter().flat_map(|p| p.ayahs.iter()).filter(move |x| !file(cache, rc, **x).exists()).map(move |&x| (rc, x))).collect();
        if a.dry_run || missing.is_empty() {
            println!("{} files to fetch{}", missing.len(), if a.dry_run { ":" } else { "" });
            if a.dry_run {
                for (rc, (s, v)) in &missing {
                    println!("  https://everyayah.com/data/{rc}/{s:03}{v:03}.mp3");
                }
            }
            break ps;
        }
        anyhow::ensure!(fetched + missing.len() <= a.fetch_max, "{} files to fetch > --fetch-max {}", fetched + missing.len(), a.fetch_max);
        let agent: ureq::Agent = ureq::Agent::config_builder().ip_family(ureq::config::IpFamily::Ipv4Only).build().into();
        for (rc, x) in &missing {
            if fetched > 0 {
                std::thread::sleep(std::time::Duration::from_millis(a.delay_ms));
            }
            fetch(&agent, &file(&a.cache, rc, *x), rc, *x)?;
            fetched += 1;
        }
        for &(_, x) in &missing {
            fs.judge(x, &in_pool)?;
        }
        print!("{}", report(&fs.judged));
        check(&fs.judged, a.allow_fragments)?;
    };
    for p in &ps {
        let keys: Vec<String> = p.ayahs.iter().map(|(s, v)| format!("{s}:{v}")).collect();
        println!("{:<8} {}", p.jump.name(), keys.join(" "));
    }
    let kinds: Vec<String> = JUMPS.iter().map(|&j| format!("{} {}", j.name(), ps.iter().filter(|p| p.jump == j).count())).collect();
    let ayahs: HashSet<&(u16, u16)> = ps.iter().flat_map(|p| &p.ayahs).collect();
    println!("{}: {} readings a reader ({}), {} ayahs, readers {readers:?}", split.name(), ps.len(), kinds.join(", "), ayahs.len());
    if a.dry_run {
        return Ok(());
    }
    anyhow::ensure!(!ps.is_empty(), "no readings: the {} readers have no files at hand (--dry-run --fetch lists them)", split.name());
    let dir = a.out.join(split.name());
    let mut entries = Vec::new();
    for rc in &readers {
        for (k, p) in ps.iter().enumerate() {
            let files: Vec<Vec<f32>> = p.ayahs.iter().map(|&x| fs.audio[&file(&a.cache, rc, x)].clone()).collect();
            anyhow::ensure!(files.iter().all(|f| FileEdge::of(f).ok()), "{rc} {k}: a file that is cut or carries a fragment at an edge");
            let (x, pieces, joins) = render(&files, p, a.seed.wrapping_mul(1000).wrapping_add(k as u64));
            anyhow::ensure!(joins_silent(&x, &joins), "{rc} {k}: a join is not silent for {GAP} s");
            let wav = dir.join(rc).join(format!("{k:02}-{}.wav", p.jump.name()));
            std::fs::create_dir_all(wav.parent().unwrap())?;
            std::fs::write(&wav, crate::feedback::wav16(&x))?;
            let entry = Entry { name: format!("jumps2/{}/{rc}/{k:02}-{}", split.name(), p.jump.name()), reciter: rc.to_string(), wav, jump: p.jump, at: p.at, pieces };
            entries.push(Entry2 { entry, split: split.name().into(), group: split.name().into() });
        }
    }
    let path = manifest(split);
    let path = a.out.join(path.strip_prefix(DIR).unwrap_or(&path));
    std::fs::write(&path, serde_json::to_string_pretty(&entries)?)?;
    println!("{} readings -> {}", entries.len(), path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readers_and_surahs_are_split_and_unclean_readers_refused() {
        let (dev, test) = (Split::Dev.readers(), Split::Test.readers());
        assert!(dev.iter().all(|r| !test.contains(r)) && dev.len() == 2 && test.len() == 2);
        assert!(Split::Dev.pool().iter().all(|s| !Split::Test.pool().contains(s)));
        assert!(READERS.iter().all(|r| !r.0.contains("Qahtaanee")), "his files carry neighbouring ayahs");
        assert!(dev.iter().all(|r| crate::latency_truth::EVERYAYAH.contains(r)), "dev: bench readers");
        assert!(test.iter().all(|r| !crate::latency_truth::EVERYAYAH.contains(r)));
        let e = Entry2 { entry: Entry { name: "n".into(), reciter: "r".into(), wav: "w.wav".into(), jump: crate::jumps_pick::Jump::Null, at: None, pieces: vec![] }, split: "test".into(), group: "test".into() };
        let back: Vec<Entry> = serde_json::from_str(&serde_json::to_string(&[e]).unwrap()).unwrap();
        assert_eq!(back[0].name, "n", "the matrix reads a jumps2 manifest as a jumps one");
    }
}
