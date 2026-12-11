//! `--exclude <tsv>`: utterances kept out of training by ID (data/dq's list: duplicates, site copies of HF audio,
//! mislabelled shards, flagged samples). A row names a shard (its folder and file, `feats-c/tlog/clean-00001`) and an
//! utterance by its ayah label and its occurrence (the k-th utterance of that label in the shard's index), so a shard
//! prepped elsewhere with an utterance more or fewer still meets its rows; the listed index says how many sit where
//! they were listed (all of them when the shard is the same), and which shards differ there.
use anyhow::{Context, Result, ensure};
use qv_audio::store::Utt;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const HEADER: &str = "shard\tindex\tsurah\tayah_from\tayah_to\tocc";

type Row = (String, u16, u16, u16, usize);

/// The rows: (shard folder/file, surah, ayah_from, ayah_to, occurrence) -> listed index.
pub struct Exclude {
    pub path: String,
    rows: HashMap<Row, usize>,
    files: HashSet<String>,
}

/// What a corpus holds of the rows: its (shard, utterance) keys, how many sit at their listed index, and the
/// shards where some do not (shard, found, at the listed index).
pub struct Found {
    pub keys: HashSet<(usize, usize)>,
    pub at_index: usize,
    pub moved: Vec<(String, usize, usize)>,
}

impl Exclude {
    pub fn load(path: &Path) -> Result<Exclude> {
        let t = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
        Self::parse(&t, &path.display().to_string())
    }

    pub fn parse(t: &str, path: &str) -> Result<Exclude> {
        let mut lines = t.lines();
        ensure!(lines.next() == Some(HEADER), "{path}: not an ID list ({HEADER:?})");
        let mut rows = HashMap::new();
        for (n, l) in lines.enumerate() {
            let f: Vec<&str> = l.split('\t').collect();
            ensure!(f.len() == 6, "{path}:{}: {} fields", n + 2, f.len());
            let p = |i: usize| f[i].parse::<usize>().with_context(|| format!("{path}:{}: {:?}", n + 2, f[i]));
            rows.insert((f[0].to_string(), p(2)? as u16, p(3)? as u16, p(4)? as u16, p(5)?), p(1)?);
        }
        let files = rows.keys().map(|r| r.0.clone()).collect();
        Ok(Exclude { path: path.to_string(), rows, files })
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The utterances of `shards` (index, stem path, its index) the rows name: a row's shard ends the stem path
    /// (the first such stem only).
    pub fn find<'a>(&self, shards: impl Iterator<Item = (usize, PathBuf, &'a [Utt])>) -> Found {
        let mut found = Found { keys: HashSet::new(), at_index: 0, moved: vec![] };
        let mut met = HashSet::new();
        for (s, stem, index) in shards {
            let Some(file) = self.files.iter().find(|f| stem.ends_with(f.as_str())) else { continue };
            if !met.insert(file) {
                continue;
            }
            let mut seen: HashMap<(u16, u16, u16), usize> = HashMap::new();
            let (mut n, mut at) = (0, 0);
            for (u, x) in index.iter().enumerate() {
                let k = seen.entry((x.surah, x.ayah_from, x.ayah_to)).or_default();
                if let Some(&i) = self.rows.get(&(file.clone(), x.surah, x.ayah_from, x.ayah_to, *k)) {
                    found.keys.insert((s, u));
                    (n, at) = (n + 1, at + (i == u) as usize);
                }
                *k += 1;
            }
            found.at_index += at;
            if at < n {
                found.moved.push((file.clone(), n, at));
            }
        }
        found.moved.sort();
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utt(surah: u16, ayah: u16) -> Utt {
        Utt { reciter: "tlog".into(), surah, ayah_from: ayah, ayah_to: ayah, offset: 0, frames: 100, units: vec![] }
    }

    /// Rows meet their utterance by label and occurrence, also in a copy with one utterance fewer before them.
    #[test]
    fn rows_meet_their_utterances_by_occurrence() {
        let t = format!("{HEADER}\nfeats-c/tlog/clean-00001\t3\t1\t2\t2\t1\nfeats-c/tlog/clean-00001\t4\t1\t3\t3\t0\nx/clean-00009\t0\t1\t1\t1\t0\n");
        let e = Exclude::parse(&t, "t").unwrap();
        assert_eq!(e.len(), 3);
        let here = [utt(1, 1), utt(1, 2), utt(1, 1), utt(1, 2), utt(1, 3)];
        let at = |d: &str| PathBuf::from(format!("/tmp/qv/feats/{d}"));
        let f = e.find([(0, at("feats-c/tlog/clean-00001"), &here[..]), (1, at("feats-c/tlog/clean-00002"), &here[..]), (2, at("feats-tlog/clean-00001"), &here[..])].into_iter());
        assert_eq!((f.keys, f.at_index, f.moved.len()), ([(0, 3), (0, 4)].into(), 2, 0));
        let fewer = [utt(1, 2), utt(1, 1), utt(1, 2), utt(1, 3)];
        let f = e.find([(5, PathBuf::from("data/feats-c/tlog/clean-00001"), &fewer[..])].into_iter());
        assert_eq!((f.keys, f.at_index, f.moved), ([(5, 2), (5, 3)].into(), 0, vec![("feats-c/tlog/clean-00001".to_string(), 2, 0)]));
        assert!(Exclude::parse("key\tsrc\treciter\n", "t").is_err() && Exclude::parse(&format!("{HEADER}\na\t1\t2\n"), "t").is_err());
    }
}
