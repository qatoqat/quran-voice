//! The matrix's recordings: the onset set (Abdal with zaib stamps, EveryAyah with ayah onsets only), the long public
//! sets (zaib stamps) and the amateur readings, with the truth each score needs and each stamped reciter's bias.
use crate::latency_cont as cont;
use crate::latency_prec::{self as prec, Span};
use crate::latency_truth::{ABDAL, Loc, Recording, Word, decode, energy, first_sound, long_files, zaib_words};
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::Chain;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    /// The onset set (scores onsets; Abdal's also continuous words and cold start).
    Onset,
    /// data/{test2,test3,fresh} (precision, continuous words, cold start).
    Long,
    /// bench-amateur's test readings (onsets, precision, cold start).
    Amateur,
    /// The jumps set (latency_jumps): whole ayahs with one ayah-level jump or none.
    Jump,
    /// amateur2 (amateur2.rs): every run of the test shards from whole-clip-checked clips, 1.0-1.5 s at each join.
    Amateur2,
    /// jumps2 (`qv jumps2-gen`): the jumps set split by reciter, held-out readers in test.
    Jump2,
}

impl Kind {
    /// Readings strung from tlog clips, each clip checked by `Setup::verify`.
    pub fn amateur(self) -> bool {
        matches!(self, Kind::Amateur | Kind::Amateur2)
    }
}

pub struct Item {
    pub kind: Kind,
    pub name: String,
    /// Stamped recordings: the reciter whose bias re-times them.
    pub reciter: Option<String>,
    pub wav: Option<PathBuf>,
    /// Onset truth, and the samples of recordings not read from `wav`.
    pub rec: Option<Recording>,
    pub words: Vec<Word>,
    /// Which `words` start after a pause (matched to an energy onset).
    pub paused: Vec<bool>,
    pub late: Vec<f32>,
    pub spans: Vec<Span>,
    pub surah: u16,
    pub end: f32,
    pub first: Option<f32>,
    /// Precision is scored (an amateur reading only when every clip holds its ayah).
    pub precise: bool,
    pub jump: Option<crate::latency_jumps::JumpTruth>,
}

impl Item {
    /// An amateur reading checked clip by clip (`ok`: holds its ayah, opens with it; latency_verify): onsets and the
    /// cold start only of clips that hold and open with their ayah, precision only if every clip holds its ayah.
    pub fn checked(&self, ok: &[(bool, bool)]) -> Item {
        let good = |k: usize| ok.get(k).is_some_and(|&(h, o)| h && o);
        let holds = |t: f32| good(self.spans.partition_point(|s| s.0 <= t).saturating_sub(1));
        let rec = self.rec.as_ref().map(|r| Recording { name: r.name.clone(), samples: vec![], words: r.words.clone(), onsets: r.onsets.iter().filter(|o| holds(o.t)).cloned().collect() });
        let (first, precise) = (self.first.filter(|_| good(0)), ok.iter().all(|x| x.0));
        Item { kind: self.kind, name: self.name.clone(), reciter: None, wav: None, rec, words: vec![], paused: vec![], late: vec![], spans: self.spans.clone(), surah: self.surah, end: self.end, first, precise, jump: None }
    }

    /// The bootstrap cluster of a reading scored with others: a jumps plan (its readings by every reciter), an amateur2
    /// run (its draws share their text).
    pub fn cluster(&self) -> Option<String> {
        match self.kind {
            Kind::Amateur2 => Some(self.name.rsplit_once(" draw ").map_or(self.name.clone(), |x| x.0.to_string())),
            _ => self.jump.as_ref().map(|j| j.plan.clone()),
        }
    }

    pub fn samples(&self) -> Result<Vec<f32>> {
        match (&self.rec, &self.wav) {
            (_, Some(w)) => Ok(decode(w)?.0),
            (Some(r), None) => Ok(r.samples.clone()),
            _ => anyhow::bail!("{}: no audio", self.name),
        }
    }
}

/// A stamped recording: its words, bias offsets, word-level spans and first sound, from the as-recorded energy.
fn stamped(kind: Kind, name: String, reciter: &str, wav: &Path, json: &Path, chain: &Chain, known: &HashSet<Loc>) -> Result<Item> {
    let e = energy(&decode(wav)?.1);
    let words = zaib_words(json)?;
    let (late, paused) = cont::offsets(&e, &words, |l| known.contains(&l));
    let spans = prec::truth(&words, chain);
    let surah = wav.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse().ok()).unwrap_or(0);
    let end = words.iter().map(|w| w.end).fold(0.0, f32::max) + 1.0;
    let wav = (kind == Kind::Long).then(|| wav.to_path_buf());
    Ok(Item { kind, name, reciter: Some(reciter.into()), wav, rec: None, words, paused, late, spans, surah, end, first: first_sound(&e), precise: true, jump: None })
}

/// Every item of `sets` (onset, long, amateur, jumps, amateur2, jumps2; dev-onset, dev-long, dev-long2, dev-amateur,
/// dev-amateur2 and dev-jumps2, the tuning sets: data/dev2's onsets and words (dev-long2: with `qv dev2-align`'s stamps
/// where data/dev2's are empty), the amateur dev shards and the dev readers, never scored), the long files read in
/// parallel.
pub fn items(r: &Reference, chain: &Chain, recs: Vec<Recording>, (amateur, jobs): (usize, usize), sets: &[String]) -> Result<Vec<Item>> {
    let known: HashSet<Loc> = chain.loc.iter().copied().collect();
    let want = |s: &str| sets.iter().any(|x| x == s);
    let mut out = Vec::new();
    for rec in recs.into_iter().filter(|_| want("onset")) {
        let name = rec.name.clone();
        let mut it = if ABDAL.contains(&name.as_str()) {
            let dir = Path::new("data/eval/abdal");
            stamped(Kind::Onset, name.clone(), "Abdal", &dir.join(format!("{name}.wav")), &dir.join(format!("{name}.json")), chain, &known)?
        } else {
            Item { kind: Kind::Onset, name, reciter: None, wav: None, rec: None, words: vec![], paused: vec![], late: vec![], spans: vec![], surah: 2, end: 0.0, first: None, precise: false, jump: None }
        };
        it.rec = Some(rec);
        out.push(it);
    }
    if want("dev-onset") {
        for rec in crate::latency_truth::dev_onsets(r)? {
            let surah = rec.name.rsplit('/').next().and_then(|s| s.parse().ok()).unwrap_or(0);
            out.push(Item { kind: Kind::Onset, name: rec.name.clone(), reciter: None, wav: None, rec: Some(rec), words: vec![], paused: vec![], late: vec![], spans: vec![], surah, end: 0.0, first: None, precise: false, jump: None });
        }
    }
    let mut files = if want("long") { long_files(Path::new("data")) } else { vec![] };
    if want("dev-long") {
        files.extend(crate::latency_truth::dev_files(Path::new("data")));
    }
    if want("dev-long2") {
        anyhow::ensure!(!want("dev-long"), "dev-long2 is dev-long with Bandar Baleela's aligned stamps: one of them");
        files.extend(crate::dev_align::dev_files2(Path::new("data"), Path::new(crate::dev_align::DIR)));
    }
    let long = crate::latency::par(&files, jobs, |(wav, json)| {
        let reciter = wav.parent().and_then(|p| p.file_name()).map_or(String::new(), |s| s.to_string_lossy().into_owned());
        let set = wav.parent().and_then(|p| p.parent()).and_then(|p| p.file_name()).map_or(String::new(), |s| s.to_string_lossy().into_owned());
        let stem = wav.file_stem().map_or(String::new(), |s| s.to_string_lossy().into_owned());
        stamped(Kind::Long, format!("{set}/{reciter}/{stem}"), &reciter, wav, json, chain, &known)
    });
    for it in long {
        out.push(it?);
    }
    let am = [(want("amateur"), crate::amateur::Set::Test), (want("dev-amateur"), crate::amateur::Set::Dev)];
    for (_, set) in am.into_iter().filter(|a| a.0 && amateur > 0) {
        for x in crate::latency_amateur::readings(r, chain, amateur, set)? {
            let name = x.rec.name.clone();
            out.push(Item { kind: Kind::Amateur, name, reciter: None, wav: None, rec: Some(x.rec), words: vec![], paused: vec![], late: vec![], spans: x.spans, surah: x.surah, end: x.end, first: x.first, precise: true, jump: None });
        }
    }
    if want("jumps") {
        out.extend(crate::latency_jumps::items(chain, Path::new(crate::latency_jumps::MANIFEST))?);
    }
    out.extend(crate::latency_sets2::items(r, chain, sets)?);
    Ok(out)
}

/// Each stamped reciter's bias (median stamp − onset, s), with quartiles and onsets behind it.
pub fn biases(items: &[Item]) -> BTreeMap<String, (f32, f32, f32, usize)> {
    let mut late: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for it in items {
        if let Some(r) = &it.reciter {
            late.entry(r.clone()).or_default().extend(&it.late);
        }
    }
    late.into_iter().map(|(k, v)| (k, (cont::bias(&v).0, cont::bias(&v).1, cont::bias(&v).2, v.len()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reciters_bias_pools_its_files() {
        let mk = |reciter: Option<&str>, late: Vec<f32>| Item {
            kind: Kind::Long,
            name: String::new(),
            reciter: reciter.map(String::from),
            wav: None,
            rec: None,
            words: vec![],
            paused: vec![],
            late,
            spans: vec![],
            surah: 1,
            end: 0.0,
            first: None,
            precise: true,
            jump: None,
        };
        let b = biases(&[mk(Some("a"), vec![0.1, 0.2]), mk(Some("a"), vec![0.3]), mk(Some("b"), vec![0.5]), mk(None, vec![9.0])]);
        assert_eq!(b.len(), 2);
        assert_eq!(b["a"].0, 0.2);
        assert_eq!(b["a"].3, 3);
        assert_eq!(b["b"].0, 0.5);
        assert!(mk(None, vec![]).samples().is_err());
        let mut it = mk(None, vec![]);
        it.spans = vec![(1.0, 0, 3), (5.0, 4, 9), (9.0, 10, 12)];
        it.first = Some(1.1);
        let on = |t: f32| crate::latency_truth::Onset { t, word: 0, pause: 0.4, first: vec![1] };
        it.rec = Some(Recording { name: String::new(), samples: vec![0.0; 10], words: vec![], onsets: vec![on(5.1), on(9.1)] });
        let c = it.checked(&[(true, true), (true, false), (true, true)]);
        let kept: Vec<f32> = c.rec.as_ref().unwrap().onsets.iter().map(|o| o.t).collect();
        assert_eq!((kept, c.first, c.precise), (vec![9.1], Some(1.1), true));
        let c = it.checked(&[(true, false), (false, true), (true, true)]);
        assert_eq!((c.first, c.precise), (None, false));
    }
}
