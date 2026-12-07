//! jumps2's edge checks (docs/latency/evalx.md): whether an EveryAyah reader's per-ayah files are cut cleanly, file by
//! file and reader by reader. A file is used only when it opens and closes in silence (jumps_gen::clean, 100 ms) and
//! no edge holds a fragment-shaped piece of sound (speech within 300 ms of the edge, then a pause: a neighbouring
//! ayah's end or start). A reader is refused, on every file of theirs at hand, when fewer than `EDGE_PASS` of them
//! are clean, when any is fragment-shaped (more than `--allow-fragments`), or when their median lead or tail silence
//! is under `MIN_EDGE_SECS` (al-Qahtaanee's files start and stop inside the recitation and carry its neighbours).
use crate::jumps_gen::clean;
use crate::latency_truth::{energy, percentile};
use anyhow::Result;
use std::collections::BTreeMap;

/// The share of a reader's files (at least `EDGE_MIN` judged) that must open and close in silence.
pub const EDGE_PASS: f32 = 0.98;
pub const EDGE_MIN: usize = 20;
/// A reader's median silence before the first and after the last speech frame (over p90 − 25 dB), s.
pub const MIN_EDGE_SECS: f32 = 0.1;

/// One file's edges: clean (100 ms), fragment-shaped, lead and tail silence (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FileEdge {
    pub clean: bool,
    pub fragment: bool,
    pub lead: f32,
    pub tail: f32,
}

impl FileEdge {
    pub fn of(f: &[f32]) -> FileEdge {
        let e = energy(f);
        let p90 = if e.is_empty() { 0.0 } else { percentile(&e, 90.0) };
        let rev: Vec<f32> = e.iter().rev().copied().collect();
        let first = |v: &[f32]| v.iter().position(|&x| x > p90 - 25.0).unwrap_or(v.len()) as f32 * 0.01;
        FileEdge { clean: clean(f), fragment: !e.is_empty() && (side(&e, p90) || side(&rev, p90)), lead: first(&e), tail: first(&rev) }
    }

    pub fn ok(&self) -> bool {
        self.clean && !self.fragment
    }
}

/// Speech (over p90 − 20 dB) starting within 300 ms of the edge, then a pause (under p90 − 30 dB) of 150 ms or more
/// within 1 s of it: Jibreel's 4:84 opens so, a 100 ms burst, 0.6 s of quiet, then the ayah.
fn side(e: &[f32], p90: f32) -> bool {
    let Some(f1) = e[..e.len().min(30)].iter().position(|&v| v > p90 - 20.0) else { return false };
    let mut run = 0;
    e[f1..e.len().min(f1 + 100)].iter().any(|&v| {
        run = if v < p90 - 30.0 { run + 1 } else { 0 };
        run >= 15
    })
}

/// Every judged file of a reader, by name.
pub type Survey = BTreeMap<String, BTreeMap<String, FileEdge>>;

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// A line per reader: files, clean, fragment-shaped (which), median lead and tail silence.
pub fn report(s: &Survey) -> String {
    let mut text = String::new();
    for (rc, files) in s {
        let frag: Vec<&str> = files.iter().filter(|f| f.1.fragment).map(|f| f.0.as_str()).collect();
        let lead = median(files.values().map(|f| f.lead).collect());
        let tail = median(files.values().map(|f| f.tail).collect());
        text += &format!("{rc}: {} files at hand, {} clean (100 ms), {} fragment-shaped {frag:?}, {} used; median lead {lead:.2} s, tail {tail:.2} s\n", files.len(), files.values().filter(|f| f.clean).count(), frag.len(), files.values().filter(|f| f.ok()).count());
    }
    text
}

/// Refuses a reader (with at least `EDGE_MIN` files judged) whose files carry fragments of other ayahs or are cut.
pub fn check(s: &Survey, allow_fragments: usize) -> Result<()> {
    for (rc, files) in s.iter().filter(|f| f.1.len() >= EDGE_MIN) {
        let n = files.len();
        let pass = files.values().filter(|f| f.clean).count();
        let frag = files.values().filter(|f| f.fragment).count();
        let (lead, tail) = (median(files.values().map(|f| f.lead).collect()), median(files.values().map(|f| f.tail).collect()));
        anyhow::ensure!(pass as f32 >= EDGE_PASS * n as f32, "{rc}: only {pass}/{n} files open and close in silence (cut, or carrying a neighbouring ayah): refused");
        anyhow::ensure!(frag <= allow_fragments, "{rc}: {frag} of {n} files hold a fragment-shaped sound at an edge (--allow-fragments {allow_fragments}): refused");
        anyhow::ensure!(lead >= MIN_EDGE_SECS && tail >= MIN_EDGE_SECS, "{rc}: median edge silence {lead:.2} s before, {tail:.2} s after the recitation: cut inside it, refused");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn survey(n: usize, cut: usize, frag: usize, lead: f32) -> Survey {
        let files = (0..n).map(|k| (format!("{k:06}"), FileEdge { clean: k >= cut, fragment: k < frag, lead, tail: lead })).collect();
        BTreeMap::from([("r".to_string(), files)])
    }

    #[test]
    fn readers_with_cut_or_fragment_files_are_refused() {
        assert!(check(&survey(63, 45, 0, 0.03), 0).is_err(), "al-Qahtaanee: 18/63 clean, cut inside the recitation");
        assert!(check(&survey(63, 0, 0, 0.03), 0).is_err(), "every file passing 100 ms is not enough with no edge silence");
        assert!(check(&survey(195, 3, 2, 0.8), 0).is_err(), "Jibreel: 192/195 clean but 2 fragment-shaped");
        assert!(check(&survey(195, 3, 2, 0.8), 2).is_ok());
        assert!(check(&survey(195, 5, 0, 0.8), 0).is_err(), "190/195 under 98%");
        assert!(check(&survey(63, 0, 0, 0.7), 0).is_ok() && check(&survey(5, 5, 5, 0.0), 0).is_ok(), "Ayman; too few to judge");
    }

    #[test]
    fn a_burst_then_a_pause_at_an_edge_is_a_fragment() {
        let tone = |n: usize, a: f32| (0..n).map(move |i| (i as f32 * 0.3).sin() * a);
        let quiet = |n: usize| tone(n, 0.0005);
        let ayah: Vec<f32> = quiet(8000).chain(tone(48000, 0.3)).chain(quiet(8000)).collect();
        let e = FileEdge::of(&ayah);
        assert!(e.clean && !e.fragment && (e.lead - 0.5).abs() < 0.02 && (e.tail - 0.5).abs() < 0.02, "{e:?}");
        let burst: Vec<f32> = tone(1600, 0.1).chain(quiet(9600)).chain(ayah.iter().copied()).collect();
        let e = FileEdge::of(&burst);
        assert!(e.fragment && !e.ok() && e.lead < 0.02, "{e:?}");
        let tight: Vec<f32> = tone(48000, 0.3).chain(quiet(8000)).collect();
        assert!(!FileEdge::of(&tight).fragment && !FileEdge::of(&tight).clean, "speech at the edge with no pause: cut, not a fragment");
    }
}
