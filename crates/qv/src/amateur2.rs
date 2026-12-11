//! amateur2 (docs/latency/evalx.md): the amateur readings rebuilt for power and the respect rule. Every clip of the
//! held-out tlog shards' runs is judged once, alone (amateur2_pool.rs): it must hold its ayah, open with it and close
//! with it (whole: not cut, no other speech before, no next ayah after) under every judge of the panel, a model no
//! compared arm is built on (v5) by default, and its recording must not recur in any other local shard. Readings are
//! four consecutive ayahs from those clips, no clip used twice in the set, 1.0-1.5 s of floor at every join; every run
//! is read up to six times (a draw is skipped where an ayah has no whole clip left), test and dev alike.
pub use crate::amateur2_pool::Clip;
use crate::amateur::{MAX_SECS, MIN_SECS, RMS, Set, audio_field, batches, clip_key, fnv, trim};
use crate::bench::{Built, Truth};
use crate::data::Rng;
use crate::latency_amateur::{Reading, build};
use crate::latency_truth::Forms;
use anyhow::Result;
use arrow_array::BinaryArray;
use qv_text::reference::Reference;
use qv_track::Chain;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

pub const DIR: &str = "data/bench/amateur2";
const AYAHS: u16 = 4;
const STRIDE: u16 = 2;
pub(crate) const RATE: f32 = 16000.0;
/// Floor before the first clip and after the last (s), and at every join: at least `GAP`, up to `GAP` + `SPREAD`.
pub(crate) const LEAD: f32 = 1.0;
pub(crate) const TAIL: f32 = 1.0;
const GAP: f32 = 1.0;
const SPREAD: f32 = 0.5;
/// The panel the set is built from when QV_AM2_PANEL does not name another: v5, the gb lineage's last model before
/// any tlog data, on which no compared arm (A1, X6, X7, a1, a2, the Round-2 students) is built.
pub const PANEL: &str = "v5";
/// A raw clip's edge is quiet when its loudest 10 ms frame in the first or last 100 ms is this far under its p90.
const EDGE_DB: f32 = -15.0;

/// The judges a clip must be whole under, every one (holds, opens and closes with its ayah), and with `edges` its raw
/// first and last 100 ms quiet as well (a check no model makes): `v5`, `gb+x7+x6+v5`, `v5+edges`.
#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    judges: Vec<String>,
    edges: bool,
}

impl Default for Panel {
    fn default() -> Panel {
        Panel::parse(PANEL)
    }
}

impl Panel {
    pub fn parse(s: &str) -> Panel {
        let parts: Vec<&str> = s.split(['+', ',']).filter(|p| !p.is_empty()).collect();
        Panel { judges: parts.iter().filter(|p| **p != "edges").map(|p| p.to_string()).collect(), edges: parts.contains(&"edges") }
    }

    /// QV_AM2_PANEL's panel, `PANEL` without it.
    pub fn of_env() -> Panel {
        std::env::var("QV_AM2_PANEL").ok().filter(|v| !v.is_empty()).map_or_else(Panel::default, |v| Panel::parse(&v))
    }

    pub fn name(&self) -> String {
        let mut v = self.judges.clone();
        if self.edges {
            v.push("edges".into());
        }
        v.join("+")
    }

    pub fn quiet(c: &Clip) -> bool {
        c.edge.iter().all(|&e| e < EDGE_DB)
    }

    pub fn whole(&self, c: &Clip) -> bool {
        !self.judges.is_empty() && self.judges.iter().all(|j| c.ok.get(j).is_some_and(|o| o.iter().all(|&x| x))) && (!self.edges || Panel::quiet(c))
    }

    /// The readings' group prefix: `a2`/`a2dev` from the default panel, `a2@<panel>`/`a2dev@<panel>` from another, so
    /// posteriors made for one set are never read for another.
    pub fn prefix(&self, set: Set) -> String {
        let base = if set == Set::Test { "a2" } else { "a2dev" };
        if *self == Panel::default() { base.into() } else { format!("{base}@{}", self.name()) }
    }
}

pub(crate) fn draws(set: Set) -> usize {
    match set {
        Set::Test => 6,
        Set::Dev => 6,
    }
}

pub(crate) fn tag(set: Set) -> &'static str {
    match set {
        Set::Test => "test",
        Set::Dev => "dev",
    }
}

pub(crate) fn stem(p: &Path) -> String {
    p.file_stem().unwrap_or(p.as_os_str()).to_string_lossy().into_owned()
}

/// Rows of a shard that may be clips: one ayah long, filed under one ayah of the shard only, the first copy of the
/// recording, and a recording no other local shard (`elsewhere`) holds; only those in an ayah run.
pub(crate) fn candidates(names: &[String], secs: &[f32], hashes: &[u64], elsewhere: &HashSet<u64>) -> Vec<usize> {
    let mut ayahs_of: HashMap<u64, HashSet<(u16, u16)>> = HashMap::new();
    for (name, h) in names.iter().zip(hashes) {
        ayahs_of.entry(*h).or_default().extend(clip_key(name));
    }
    let mut taken = HashSet::new();
    let mut slots: BTreeMap<(u16, u16), Vec<usize>> = BTreeMap::new();
    for (r, name) in names.iter().enumerate() {
        if let Some(k) = clip_key(name).filter(|_| (MIN_SECS..=MAX_SECS).contains(&secs[r]))
            && ayahs_of[&hashes[r]].len() == 1
            && taken.insert(hashes[r])
            && !elsewhere.contains(&hashes[r])
        {
            slots.entry(k).or_default().push(r);
        }
    }
    let in_run = |(s, a): (u16, u16)| (0..AYAHS).any(|b| a >= b && (0..AYAHS).all(|k| slots.contains_key(&(s, a - b + k))));
    let mut out: Vec<usize> = slots.iter().filter(|(k, _)| in_run(**k)).flat_map(|(_, r)| r.iter().copied()).collect();
    out.sort_unstable();
    out
}

pub(crate) fn floor(rng: &mut Rng, secs: f32) -> Vec<f32> {
    (0..(secs * RATE) as usize).map(|_| (rng.f() - 0.5) * 0.002).collect()
}

/// A clip without its leading and trailing silence, at the readings' speech level.
pub(crate) fn levelled(x: &[f32]) -> Vec<f32> {
    let clip = trim(x);
    let rms = (clip.iter().map(|v| v * v).sum::<f32>() / clip.len().max(1) as f32).sqrt().max(1e-4);
    clip.iter().map(|v| v * RMS / rms).collect()
}

/// Ayah (s, a)'s units with its last word as recited at a stop (its pause form: a reader stops at the ayah's end) and
/// read on.
pub fn ends(r: &Reference, (s, a): (u16, u16)) -> Vec<Vec<u8>> {
    let Some(v) = r.verse(s, a) else { return vec![] };
    let words = r.verse_words(v);
    let Some((last, rest)) = words.split_last() else { return vec![] };
    let head: Vec<u8> = rest.iter().flat_map(|w| w.connected.iter().copied()).collect();
    [&last.pause, &last.connected].iter().map(|tail| head.iter().chain(tail.iter()).copied().collect()).collect()
}

/// Runs of `AYAHS` consecutive ayahs whose every ayah has a clip whole under `panel` (one every `STRIDE` ayahs at most), each read
/// `draws` times: draw by draw, run by run, each ayah a seeded pick among the whole clips no reading took yet; a run
/// none is left for at an ayah is not read that draw. (run, draw from 1, rows).
pub fn choose(pool: &[Clip], draws: usize, panel: &Panel) -> Vec<(String, usize, Vec<usize>)> {
    let mut slots: BTreeMap<(u16, u16), Vec<usize>> = BTreeMap::new();
    for c in pool.iter().filter(|c| panel.whole(c)) {
        if let Some(k) = clip_key(&c.name) {
            slots.entry(k).or_default().push(c.row);
        }
    }
    slots.values_mut().for_each(|v| v.sort_unstable());
    let mut starts = Vec::new();
    let mut next_free = (0u16, 0u16);
    for &(s, a) in slots.keys() {
        if (s, a) >= next_free && (1..AYAHS).all(|k| slots.contains_key(&(s, a + k))) {
            starts.push((s, a));
            next_free = (s, a + STRIDE);
        }
    }
    let mut used = HashSet::new();
    let mut out = Vec::new();
    for d in 0..draws {
        let mut rng = Rng(0xA2 ^ (d as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for &(s, a) in &starts {
            let rows: Option<Vec<usize>> = (0..AYAHS)
                .map(|k| {
                    let fresh: Vec<usize> = slots[&(s, a + k)].iter().copied().filter(|r| !used.contains(r)).collect();
                    (!fresh.is_empty()).then(|| fresh[rng.below(fresh.len())])
                })
                .collect();
            if let Some(rows) = rows {
                used.extend(rows.iter().copied());
                out.push((format!("{s}:{a}-{}", a + AYAHS - 1), d + 1, rows));
            }
        }
    }
    out
}

/// A reading: the clips in order, `LEAD` s of floor before, 1.0-1.5 s at every join, `TAIL` after; truth per clip,
/// and each join's floor (samples).
pub fn render(clips: &[Vec<f32>], ayahs: &[(u16, u16)], seed: u64) -> (Vec<f32>, Vec<Truth>, Vec<(usize, usize)>) {
    let mut rng = Rng(seed | 1);
    let mut x = floor(&mut rng, LEAD);
    let (mut truth, mut joins) = (Vec::new(), Vec::new());
    for (k, (c, &(surah, ayah))) in clips.iter().zip(ayahs).enumerate() {
        if k > 0 {
            let (a, pause) = (x.len(), GAP + SPREAD * rng.f());
            x.extend(floor(&mut rng, pause));
            joins.push((a, x.len()));
        }
        let start = x.len() as f32 / RATE;
        x.extend_from_slice(c);
        truth.push(Truth { start, end: x.len() as f32 / RATE, surah, ayah, event: k == 0 });
    }
    x.extend(floor(&mut rng, TAIL));
    (x, truth, joins)
}

/// The set's readings from QV_AM2_PANEL's panel as latency readings (latency_amateur's truth), shard by shard.
pub fn items(r: &Reference, chain: &Chain, set: Set) -> Result<Vec<Reading>> {
    let panel = Panel::of_env();
    let (pool, specs) = crate::amateur2_pool::read_pool(&crate::amateur2_pool::pool_path(set))?;
    let missing: Vec<&String> = panel.judges.iter().filter(|j| !specs.contains_key(*j)).collect();
    anyhow::ensure!(missing.is_empty(), "panel {}: the {} pool has no judge {missing:?} (`qv amateur2-pool --judge NAME=PATH`)", panel.name(), tag(set));
    anyhow::ensure!(!panel.edges || pool.iter().all(|c| c.edge.iter().all(|e| !e.is_nan())), "panel {}: the pool has no edge levels", panel.name());
    eprintln!("amateur2 {}: panel {} ({})", tag(set), panel.name(), panel.judges.iter().map(|j| format!("{j} = {}", specs[j])).collect::<Vec<_>>().join(", "));
    let forms = Forms::new(r);
    let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    let prefix = panel.prefix(set);
    let mut out = Vec::new();
    for p in set.shards() {
        let shard = stem(&p);
        let mine: Vec<Clip> = pool.iter().filter(|c| c.shard == shard).cloned().collect();
        let by_row: HashMap<usize, &Clip> = mine.iter().map(|c| (c.row, c)).collect();
        let chosen = choose(&mine, draws(set), &panel);
        let wanted: HashSet<usize> = chosen.iter().flat_map(|c| c.2.iter().copied()).collect();
        let mut audio: HashMap<usize, Vec<f32>> = HashMap::new();
        let mut row = 0;
        for batch in batches(&p, &["audio.bytes"])? {
            let batch = batch?;
            let bytes: &BinaryArray = audio_field(&batch, "bytes");
            for i in (0..batch.num_rows()).filter(|i| wanted.contains(&(row + i))) {
                let b = bytes.value(i);
                anyhow::ensure!(fnv(b.iter().copied()) == by_row[&(row + i)].hash, "{shard} row {}: not the recording the pool judged", row + i);
                audio.insert(row + i, levelled(&qv_audio::decode_bytes_16k(b.to_vec())?));
            }
            row += batch.num_rows();
        }
        for (k, (run, draw, rows)) in chosen.iter().enumerate() {
            let ayahs: Vec<(u16, u16)> = rows.iter().map(|r| clip_key(&by_row[r].name).unwrap()).collect();
            let clips: Vec<Vec<f32>> = rows.iter().map(|r| audio[r].clone()).collect();
            let (x, truth, joins) = render(&clips, &ayahs, fnv(shard.bytes().chain(k.to_le_bytes())));
            if !crate::jumps_gen::joins_silent(&x, &joins) {
                // A clip holding digital silence puts the reading's silence threshold under the floor.
                eprintln!("amateur2: {shard} {run} draw {draw} left out: a join is not under the reading's silence threshold for {GAP} s");
                continue;
            }
            let b = Built { group: format!("{prefix}/{shard}"), name: format!("{run} draw {draw}"), audio: x, truth };
            out.push(build(b, r, &forms, &at)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(row: usize, s: u16, a: u16, ok: bool) -> Clip {
        let ok = BTreeMap::from([("v5".to_string(), [true, ok, true]), ("gb".to_string(), [true, true, ok])]);
        Clip { shard: "x".into(), row, name: format!("{s}_{a}_{row}.flac"), hash: row as u64, secs: 3.0, edge: [-30.0, -20.0], ok }
    }

    #[test]
    fn readings_take_whole_clips_once_and_skip_runs_left_short() {
        // Ayahs 2:1-6 with two whole clips each, 2:3 and 2:4 with three, 2:5 with one (its other fails a check); 3:1-3
        // too short a run.
        let n = |a: u16| if a == 3 || a == 4 { 3 } else { 2 };
        let mut pool: Vec<Clip> = (1..=6u16).flat_map(|a| (0..n(a)).map(move |k| clip(a as usize * 10 + k, 2, a, !(a == 5 && k == 1)))).collect();
        pool.extend((1..=3).map(|a| clip(100 + a as usize, 3, a, true)));
        let v5 = Panel::parse("v5");
        let c = choose(&pool, 2, &v5);
        let runs: Vec<(&str, usize)> = c.iter().map(|x| (x.0.as_str(), x.1)).collect();
        assert_eq!(runs, vec![("2:1-4", 1), ("2:3-6", 1), ("2:1-4", 2)], "2:3-6 draw 2: 2:3 and 2:4 have no clip left");
        let all: Vec<usize> = c.iter().flat_map(|x| x.2.iter().copied()).collect();
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), all.len(), "no clip twice");
        assert!(!all.contains(&51), "every clip holds, opens and closes");
        assert!(c[0].2.iter().zip(1..).all(|(&r, a)| r / 10 == a), "each ayah's own clip, in order");
        assert_eq!(choose(&pool, 2, &v5), c, "seeded");
        assert_eq!(choose(&pool, 2, &Panel::parse("gb+v5")), c, "both judges fail the same clip");
        pool[9].ok.remove("gb");
        assert!(choose(&pool, 2, &Panel::parse("gb+v5")).iter().all(|x| !x.2.contains(&pool[9].row)), "a judge a clip lacks fails it");
        pool[0].edge[1] = -3.0;
        assert!(choose(&pool, 2, &Panel::parse("v5+edges")).iter().all(|x| !x.2.contains(&10)), "a clip still sounding at its end");
        assert!(choose(&pool, 2, &Panel::parse("v5")).iter().any(|x| x.2.contains(&10)));
    }

    #[test]
    fn panels_parse_and_name_their_readings() {
        assert_eq!(Panel::default(), Panel::parse(PANEL));
        assert_eq!(Panel::parse("gb,x7+edges").name(), "gb+x7+edges");
        assert_eq!((Panel::default().prefix(Set::Test), Panel::default().prefix(Set::Dev)), ("a2".to_string(), "a2dev".to_string()));
        assert_eq!(Panel::parse("gb").prefix(Set::Test), "a2@gb");
        assert!(!Panel::parse("").whole(&clip(1, 2, 1, true)), "an empty panel takes nothing");
        assert!(!Panel::quiet(&Clip { edge: [f32::NAN, -30.0], ..clip(1, 2, 1, true) }), "no edge levels: not quiet");
    }

    #[test]
    fn a_reading_keeps_every_clip_whole_with_a_second_of_silence_at_each_join() {
        let tone = |n: usize| (0..n).map(|i| (i as f32 * 0.3).sin() * 0.07).collect::<Vec<f32>>();
        let clips = vec![tone(30000), tone(20000), tone(25000), tone(18000)];
        let ayahs = [(2, 5), (2, 6), (2, 7), (2, 8)];
        let (x, truth, joins) = render(&clips, &ayahs, 9);
        assert_eq!(truth.len(), 4);
        for (t, c) in truth.iter().zip(&clips) {
            let a = (t.start * RATE).round() as usize;
            assert_eq!(&x[a..a + c.len()], &c[..]);
        }
        assert!(truth.windows(2).all(|w| (GAP..=GAP + SPREAD).contains(&(w[1].start - w[0].end))), "{:?}", truth.iter().map(|t| (t.start, t.end)).collect::<Vec<_>>());
        assert_eq!(joins.len(), 3);
        assert!(crate::jumps_gen::joins_silent(&x, &joins));
        assert!(truth[0].event && !truth[1].event && (truth[0].start - LEAD).abs() < 1e-6);
        assert_eq!(render(&clips, &ayahs, 9).0, x, "seeded");
    }

    #[test]
    fn candidates_are_single_ayah_unshared_recordings_in_a_run() {
        let names: Vec<String> = ["2_1_a", "2_2_b", "2_3_c", "2_4_d", "2_4_e", "2_9_f", "2_2_g", "2_3_g", "2_1_h"].iter().map(|s| format!("{s}.flac")).collect();
        let secs = vec![3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 30.0];
        let hashes = vec![1, 2, 3, 4, 5, 6, 7, 7, 8];
        assert_eq!(candidates(&names, &secs, &hashes, &HashSet::new()), vec![0, 1, 2, 3, 4], "2:9 is in no run; g is filed under two ayahs; h too long");
        assert_eq!(candidates(&names, &secs, &hashes, &HashSet::from([4])), vec![0, 1, 2, 4], "a recording another shard holds");
        assert!(candidates(&names, &secs, &hashes, &HashSet::from([2])).is_empty(), "2:2 left without a clip");
    }
}
