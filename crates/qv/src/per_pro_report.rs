//! `qv bench-per-pro`'s per-file counts (a TSV, so a report can be redone without decoding) and its report: PER per
//! reader (95% interval resampling files), per set and pooled (resampling readers when there are two or more, else
//! files), the sub/del/ins split, the commonest confusions, and each arm paired against the first on the same files.
use crate::latency_boot::{Est, ratio, ratio_diff};
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// One EveryAyah ayah per file: scored strictly.
    Ayah,
    /// A whole long-form recording: scored with free edges (its isti'adha and basmala are not in the reference).
    Long,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rec {
    pub arm: String,
    pub kind: Kind,
    pub set: String,
    pub reader: String,
    pub file: String,
    pub secs: f64,
    pub units: usize,
    pub words: usize,
    /// sub, del, ins of the strict alignment.
    pub strict: [usize; 3],
    /// sub, del, ins, freed hypothesis units of the free-edge alignment.
    pub free: [usize; 4],
    /// Errors and reference units with long vowels as short ones (`per_align::length_merged`), headline edges.
    pub merged: [usize; 2],
    pub hyp: usize,
    /// Headline alignment's substitutions (`ref>hyp`), deletions and insertions, unit names joined by spaces.
    pub ops: [String; 3],
}

const HEAD: &str = "arm\tkind\tset\treader\tfile\tsecs\tunits\twords\ts_sub\ts_del\ts_ins\tf_sub\tf_del\tf_ins\tfreed\tmerged\tmerged_units\thyp\tsubs\tdels\tinss";

impl Rec {
    /// The headline sub, del, ins: strict for ayahs, free edges for long recordings.
    pub fn head(&self) -> [usize; 3] {
        match self.kind {
            Kind::Ayah => self.strict,
            Kind::Long => [self.free[0], self.free[1], self.free[2]],
        }
    }

    fn line(&self) -> String {
        let kind = if self.kind == Kind::Ayah { "ayah" } else { "long" };
        let n: Vec<String> = self.strict.iter().chain(&self.free).chain(&self.merged).chain([&self.hyp]).map(|v| v.to_string()).collect();
        let ops = self.ops.iter().map(|s| if s.is_empty() { "-" } else { s.as_str() }).collect::<Vec<_>>().join("\t");
        format!("{}\t{kind}\t{}\t{}\t{}\t{:.2}\t{}\t{}\t{}\t{ops}", self.arm, self.set, self.reader, self.file, self.secs, self.units, self.words, n.join("\t"))
    }

    fn parse(l: &str) -> Result<Rec> {
        let f: Vec<&str> = l.split('\t').collect();
        anyhow::ensure!(f.len() == 21, "{} fields, not 21", f.len());
        let n = |i: usize| f[i].parse::<usize>().with_context(|| format!("field {i}: {:?}", f[i]));
        let op = |i: usize| if f[i] == "-" { String::new() } else { f[i].to_string() };
        let kind = match f[1] {
            "ayah" => Kind::Ayah,
            "long" => Kind::Long,
            k => anyhow::bail!("kind {k:?}"),
        };
        Ok(Rec {
            arm: f[0].into(),
            kind,
            set: f[2].into(),
            reader: f[3].into(),
            file: f[4].into(),
            secs: f[5].parse()?,
            units: n(6)?,
            words: n(7)?,
            strict: [n(8)?, n(9)?, n(10)?],
            free: [n(11)?, n(12)?, n(13)?, n(14)?],
            merged: [n(15)?, n(16)?],
            hyp: n(17)?,
            ops: [op(18), op(19), op(20)],
        })
    }
}

pub fn write(path: &Path, recs: &[Rec]) -> Result<()> {
    let body: String = std::iter::once(HEAD.to_string()).chain(recs.iter().map(Rec::line)).map(|l| l + "\n").collect();
    std::fs::write(path, body).with_context(|| path.display().to_string())
}

pub fn read(path: &Path) -> Result<Vec<Rec>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    text.lines().skip(1).filter(|l| !l.is_empty()).enumerate().map(|(i, l)| Rec::parse(l).with_context(|| format!("{}:{}", path.display(), i + 2))).collect()
}

fn pct(e: &Est) -> String {
    format!("{:.2}% [{:.2} {:.2}]", 100.0 * e.x, 100.0 * e.lo, 100.0 * e.hi)
}

/// (errors, units) per cluster: each file, or each reader's files summed.
fn clusters(recs: &[&Rec], by_reader: bool, f: impl Fn(&Rec) -> (usize, usize)) -> Vec<(f64, f64)> {
    let mut m: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for r in recs {
        let key = if by_reader { format!("{}/{}", r.set, r.reader) } else { format!("{}/{}/{}", r.set, r.reader, r.file) };
        let (e, u) = f(r);
        let c = m.entry(key).or_default();
        (c.0, c.1) = (c.0 + e as f64, c.1 + u as f64);
    }
    m.into_values().collect()
}

fn readers(recs: &[&Rec]) -> usize {
    let mut v: Vec<(&str, &str)> = recs.iter().map(|r| (r.set.as_str(), r.reader.as_str())).collect();
    v.sort_unstable();
    v.dedup();
    v.len()
}

fn head_errors(r: &Rec) -> (usize, usize) {
    (r.head().iter().sum(), r.units)
}

/// One group's line: PER with its interval, the split, size, strict, length-merged and word-boundary variants.
fn group(name: &str, recs: &[&Rec], seed: u64) -> (String, String) {
    let by_reader = readers(recs) >= 2;
    let e = ratio(&clusters(recs, by_reader, head_errors), seed);
    let sum = |f: &dyn Fn(&Rec) -> usize| recs.iter().map(|r| f(r)).sum::<usize>();
    let (units, words) = (sum(&|r| r.units), sum(&|r| r.words));
    let split: Vec<f64> = (0..3).map(|k| 100.0 * sum(&|r| r.head()[k]) as f64 / units.max(1) as f64).collect();
    let strict = 100.0 * sum(&|r| r.strict.iter().sum()) as f64 / units.max(1) as f64;
    let free = 100.0 * sum(&|r| r.free[..3].iter().sum()) as f64 / units.max(1) as f64;
    let merged = 100.0 * sum(&|r| r.merged[0]) as f64 / sum(&|r| r.merged[1]).max(1) as f64;
    let with_words = 100.0 * sum(&|r| r.head().iter().sum()) as f64 / (units + words).max(1) as f64;
    let (mins, freed) = (recs.iter().map(|r| r.secs).sum::<f64>() / 60.0, sum(&|r| r.free[3]));
    let cl = if by_reader { "readers" } else { "files" };
    let line = format!(
        "  {name:<44} PER {} sub {:.2} del {:.2} ins {:.2} | {} files, {units} units, {mins:.1} min, CI over {cl} | strict {strict:.2} | free edges {free:.2} | length-merged {merged:.2} | +word tokens {with_words:.2} | freed {freed}",
        pct(&e), split[0], split[1], split[2], recs.len()
    );
    let row = format!("| {name} | {} | {:.2} | {:.2} | {:.2} | {} | {units} | {strict:.2} | {free:.2} | {merged:.2} | {with_words:.2} |", pct(&e), split[0], split[1], split[2], recs.len());
    (line, row)
}

fn top(recs: &[&Rec], k: usize, n: usize) -> String {
    let mut c: BTreeMap<&str, usize> = BTreeMap::new();
    for r in recs {
        r.ops[k].split(' ').filter(|s| !s.is_empty()).for_each(|s| *c.entry(s).or_default() += 1);
    }
    let mut v: Vec<(&str, usize)> = c.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1));
    v.iter().take(n).map(|(s, c)| format!("{s} {c}")).collect::<Vec<_>>().join(", ")
}

/// Groups of one arm's records: each reader, each set with two or more readers, and all of them when there are two or more sets.
fn groups<'a>(recs: &[&'a Rec]) -> Vec<(String, Vec<&'a Rec>)> {
    let mut by: BTreeMap<(String, String), Vec<&Rec>> = BTreeMap::new();
    let mut sets: BTreeMap<String, Vec<&Rec>> = BTreeMap::new();
    for &r in recs {
        by.entry((r.set.clone(), r.reader.clone())).or_default().push(r);
        sets.entry(r.set.clone()).or_default().push(r);
    }
    let mut out: Vec<(String, Vec<&Rec>)> = by.into_iter().map(|((s, r), v)| (format!("{s}/{r}"), v)).collect();
    let many = sets.len() >= 2;
    out.extend(sets.into_iter().filter(|(_, v)| readers(v) >= 2).map(|(s, v)| (format!("{s} pooled"), v)));
    if many {
        out.push(("all pooled".into(), recs.to_vec()));
    }
    out
}

/// The report of `all` without the readers or `reader/file`s in `drop`.
pub fn report(all: &[Rec], drop: &[String]) -> String {
    let dropped = |r: &Rec| drop.iter().any(|d| *d == r.reader || *d == format!("{}/{}", r.reader, r.file));
    let recs: Vec<&Rec> = all.iter().filter(|r| !dropped(r)).collect();
    let mut arms: Vec<&str> = Vec::new();
    recs.iter().for_each(|r| if !arms.contains(&r.arm.as_str()) { arms.push(&r.arm) });
    let of = |a: &str| recs.iter().copied().filter(|r| r.arm == a).collect::<Vec<&Rec>>();
    let mut out = String::new();
    if !drop.is_empty() {
        writeln!(out, "dropped ({} readers or files, {} records): {}", drop.len(), all.len() - recs.len(), drop.join(", ")).unwrap();
    }
    let mut rows = vec!["| arm | group | PER % [95% CI] | sub % | del % | ins % | files | units | strict % | free edges % | length-merged % | +word tokens % |".to_string(), "|---|---|---|---|---|---|---|---|---|---|---|---|".to_string()];
    for a in &arms {
        let mine = of(a);
        writeln!(out, "== {a}").unwrap();
        for (name, g) in groups(&mine) {
            let (line, row) = group(&name, &g, 17);
            writeln!(out, "{line}").unwrap();
            rows.push(row.replacen("| ", &format!("| {a} | "), 1));
        }
        writeln!(out, "  top substitutions (ref>hyp): {}\n  top deletions: {}\n  top insertions: {}", top(&mine, 0, 12), top(&mine, 1, 8), top(&mine, 2, 8)).unwrap();
    }
    if let Some((first, rest)) = arms.split_first() {
        let base = of(first);
        for a in rest {
            let mine = of(a);
            for (name, g) in groups(&base) {
                let by_reader = readers(&g) >= 2;
                let keys: Vec<(&str, &str, &str)> = g.iter().map(|r| (r.set.as_str(), r.reader.as_str(), r.file.as_str())).collect();
                let other: Vec<&Rec> = mine.iter().copied().filter(|r| keys.contains(&(r.set.as_str(), r.reader.as_str(), r.file.as_str()))).collect();
                if other.len() != g.len() {
                    writeln!(out, "paired {a} - {first} {name}: not the same files ({} vs {})", other.len(), g.len()).unwrap();
                    continue;
                }
                let d = ratio_diff(&clusters(&g, by_reader, head_errors), &clusters(&other, by_reader, head_errors), 23);
                writeln!(out, "paired {a} - {first} {name}: {:+.2} pt [{:+.2} {:+.2}]", 100.0 * d.x, 100.0 * d.lo, 100.0 * d.hi).unwrap();
            }
        }
    }
    out + "\n" + &rows.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(arm: &str, reader: &str, file: &str, kind: Kind, strict: [usize; 3], free: [usize; 4]) -> Rec {
        Rec { arm: arm.into(), kind, set: "s".into(), reader: reader.into(), file: file.into(), secs: 6.5, units: 100, words: 20, strict, free, merged: [1, 99], hyp: 101, ops: ["a>A t>T".into(), String::new(), "n".into()] }
    }

    #[test]
    fn counts_round_trip_and_the_headline_follows_the_kind() {
        let dir = std::env::temp_dir().join(format!("qv-per-pro-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.tsv");
        let v = vec![rec("A1", "x", "001", Kind::Ayah, [1, 2, 3], [1, 2, 0, 3]), rec("A1", "y", "036", Kind::Long, [4, 5, 9], [4, 5, 1, 8])];
        write(&p, &v).unwrap();
        assert_eq!(read(&p).unwrap(), v);
        assert_eq!((v[0].head(), v[1].head()), ([1, 2, 3], [4, 5, 1]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn report_pools_readers_and_pairs_arms_on_the_same_files() {
        let mut v = Vec::new();
        for arm in ["A1", "B"] {
            for (reader, e) in [("x", 2), ("y", 4)] {
                for f in ["001", "002"] {
                    v.push(rec(arm, reader, f, Kind::Ayah, [e + usize::from(arm == "B"), 0, 0], [0; 4]));
                }
            }
        }
        let r = report(&v, &[]);
        assert!(r.contains("s/x") && r.contains("s pooled") && r.contains("PER 3.00%"), "{r}");
        assert!(r.contains("paired B - A1 s pooled: +1.00 pt"), "{r}");
        assert!(r.contains("top substitutions (ref>hyp): a>A 4, t>T 4"), "{r}");
        let d = report(&v, &["y".into()]);
        assert!(d.contains("PER 2.00%") && !d.contains("s/y"), "{d}");
        let f = report(&v, &["y/001".into()]);
        assert!(f.contains("s/y ") && f.contains("1 files") && f.contains("dropped (1 readers or files, 2 records)"), "{f}");
    }
}
