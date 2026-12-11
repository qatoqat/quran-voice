//! The matrix's second-generation sets (docs/latency/evalx.md), kept apart from the first so their numbers stay
//! comparable: amateur2 (amateur2.rs: every run of the held-out tlog test shards, clips checked whole, up to six draws) and
//! jumps2 (`qv jumps2-gen`: the jumps set split by reader, held-out readers in test), with dev- twins for tuning. Their
//! columns come after every other metric so the others keep their bootstrap seeds, and show only when they ran. A set
//! and its dev- twin pool into the same columns, so they are never run together.
use crate::latency_items::{Item, Kind};
use crate::latency_matrix::Out;
use crate::latency_metrics::{Metric, cold_cols, onset_cols, prec_cols};
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::Chain;
use std::collections::BTreeSet;

const AM2: &[Kind] = &[Kind::Amateur2];
const JUMP2: &[Kind] = &[Kind::Jump2];

/// The items of `sets`' amateur2, dev-amateur2, jumps2 and dev-jumps2.
pub fn items(r: &Reference, chain: &Chain, sets: &[String]) -> Result<Vec<Item>> {
    let want = |s: &str| sets.iter().any(|x| x == s);
    for set in ["amateur2", "jumps2"] {
        anyhow::ensure!(!(want(set) && want(&format!("dev-{set}"))), "{set} and dev-{set} share their columns: run them apart");
    }
    let mut out = Vec::new();
    for (name, set) in [("amateur2", crate::amateur::Set::Test), ("dev-amateur2", crate::amateur::Set::Dev)] {
        if want(name) {
            for x in crate::amateur2::items(r, chain, set)? {
                out.push(Item { kind: Kind::Amateur2, name: x.rec.name.clone(), reciter: None, wav: None, rec: Some(x.rec), words: vec![], paused: vec![], late: vec![], spans: x.spans, surah: x.surah, end: x.end, first: x.first, precise: true, jump: None });
            }
        }
    }
    for (name, split) in [("jumps2", crate::jumps2_gen::Split::Test), ("dev-jumps2", crate::jumps2_gen::Split::Dev)] {
        if want(name) {
            let manifest = crate::jumps2_gen::manifest(split);
            out.extend(crate::latency_jumps::items(chain, &manifest)?.into_iter().map(|it| Item { kind: Kind::Jump2, ..it }));
        }
    }
    Ok(out)
}

/// Whether `--only` takes an item: it holds one of the plain entries (any when there are none) and none of those led
/// by '!'. `!@r1` leaves out the amateur runs over the ayahs Round 1's hypothesis members were designed from
/// (`R1_DESIGN`).
pub fn picked(only: &[String], name: &str) -> bool {
    let (out, keep): (Vec<&String>, Vec<&String>) = only.iter().partition(|o| o.starts_with('!'));
    let left_out = |o: &str| if o == "@r1" { r1_design(name) } else { name.contains(o) };
    (keep.is_empty() || keep.iter().any(|o| name.contains(o.as_str()))) && !out.iter().any(|o| left_out(&o[1..]))
}

/// The amateur episodes Round 1's switch families were designed from (round1.md, step 1: a wrong lock 3-5 ayahs
/// behind the reader), as (surah, first ayah, last ayah) of the wrong place and the truth: 9:83 vs 9:87/88, 20:63 vs
/// 20:66/67, 40:10 vs 40:14/15. Any shard's run over them is left out by `!@r1`, its text being designed on.
pub const R1_DESIGN: [(u16, u16, u16); 3] = [(9, 83, 88), (20, 63, 67), (40, 10, 15)];

/// The run `s:a-b` an amateur reading or cluster name holds.
fn run_of(name: &str) -> Option<(u16, u16, u16)> {
    name.split(' ').find_map(|t| {
        let (s, ab) = t.split_once(':')?;
        let (a, b) = ab.split_once('-')?;
        Some((s.parse().ok()?, a.parse().ok()?, b.parse().ok()?))
    })
}

fn r1_design(name: &str) -> bool {
    run_of(name).is_some_and(|(s, a, b)| R1_DESIGN.iter().any(|&(t, x, y)| s == t && a <= y && x <= b))
}

/// amateur2's bootstrap clusters: runs start every 2 ayahs and span 4, so runs whose ayahs overlap (the same surah, in
/// any shard of the split) share text; each chain of them is one text-disjoint block. QV_AM2_CLUSTER=run keeps one
/// cluster per run (the first evalx report's, too narrow), as a sensitivity check (=both: the matrix also writes that
/// report, to <out>.runs.json).
pub(crate) fn blocks(outs: &mut [Out]) {
    if std::env::var("QV_AM2_CLUSTER").is_ok_and(|v| v == "run") {
        return;
    }
    let mut runs: Vec<(String, u16, u16, u16, usize)> = outs
        .iter()
        .enumerate()
        .filter(|(_, o)| o.kind == Kind::Amateur2)
        .filter_map(|(i, o)| {
            let c = o.cluster.as_deref()?;
            let (s, a, b) = run_of(c)?;
            Some((c.split('/').next()?.to_string(), s, a, b, i))
        })
        .collect();
    runs.sort();
    let mut k = 0;
    while k < runs.len() {
        let (mut end, mut hi) = (k + 1, runs[k].3);
        while end < runs.len() && runs[end].0 == runs[k].0 && runs[end].1 == runs[k].1 && runs[end].2 <= hi {
            hi = hi.max(runs[end].3);
            end += 1;
        }
        let label = format!("{} block {}:{}-{hi}", runs[k].0, runs[k].1, runs[k].2);
        runs[k..end].iter().for_each(|r| outs[r.4].cluster = Some(label.clone()));
        k = end;
    }
}

/// amateur2's onset, cold-start, precision and phase columns and jumps2's, after every other.
pub(crate) fn metrics(m: &mut Vec<Metric>) {
    onset_cols(m, "am2", AM2);
    cold_cols(m, "am2.cold", AM2);
    prec_cols(m, "am2", AM2);
    crate::latency_phase_metrics::add_set(m, "am2", AM2);
    crate::latency_jump_metrics::add_set(m, "jump2", JUMP2);
}

/// A metric is reported unless it is one of these sets' and none of their items ran (the first sets' reports stay
/// as they were).
pub(crate) fn shown(m: &Metric, outs: &[Out]) -> bool {
    !m.kinds.iter().all(|k| matches!(k, Kind::Amateur2 | Kind::Jump2)) || outs.iter().any(|o| m.kinds.contains(&o.kind))
}

/// The report's lines on these sets' items.
pub(crate) fn header(outs: &[Out]) -> String {
    let of = |k: Kind| outs.iter().filter(move |o| o.kind == k);
    let mins = |k: Kind| of(k).map(|o| o.secs).sum::<f64>() / 60.0;
    let clusters = |k: Kind| of(k).filter_map(|o| o.cluster.as_deref()).collect::<BTreeSet<_>>().len();
    let mut text = String::new();
    let n = of(Kind::Amateur2).count();
    if n > 0 {
        let (hold, open, clips) = of(Kind::Amateur2).fold((0, 0, 0), |(a, b, c), o| (a + o.verified.0, b + o.verified.1, c + o.verified.2));
        let whole = of(Kind::Amateur2).filter(|o| o.verified.0 == o.verified.2).count();
        let onsets: usize = of(Kind::Amateur2).map(|o| o.common.len()).sum();
        let common = |f: fn(&(bool, bool)) -> bool| of(Kind::Amateur2).map(|o| o.common.iter().filter(|c| f(c)).count()).sum::<usize>();
        let runs = of(Kind::Amateur2).filter_map(|o| o.name.rsplit_once(" draw ").map(|x| x.0)).collect::<BTreeSet<_>>().len();
        text += &format!("amateur2 {n} ({:.1} min, {runs} runs in {} bootstrap clusters: text-disjoint blocks of overlapping runs)\n", mins(Kind::Amateur2), clusters(Kind::Amateur2));
        text += &format!("amateur2 clips in context (latency_verify): {hold}/{clips} hold their ayah, {open}/{clips} also open with it; readings whose every clip holds it (precision): {whole}/{n}\n");
        text += &format!("am2 onsets {onsets}: posteriors out in every arm and mode {}, Locked after the onset in every one {}\n", common(|c| c.0), common(|c| c.1));
    }
    let n = of(Kind::Jump2).count();
    if n > 0 {
        let kinds = crate::jumps_pick::JUMPS.map(|j| format!("{} {}", j.name(), of(Kind::Jump2).filter(|o| o.meas[0][0].jumps.as_ref().is_some_and(|m| m.jump == Some(j))).count()));
        text += &format!("jumps2 {n} ({:.1} min, {} plans, each one bootstrap cluster): {}\n", mins(Kind::Jump2), clusters(Kind::Jump2), kinds.join(", "));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency_metrics::metrics;

    fn out(kind: Kind, name: &str, cluster: Option<&str>) -> Out {
        Out { kind, name: name.into(), cluster: cluster.map(String::from), secs: 60.0, front_ns: 0.0, meas: vec![], common: vec![], live: vec![], mode_same: vec![], verified: (4, 3, 4), level: (0, 0, 0.0) }
    }

    #[test]
    fn new_columns_come_last_and_show_only_when_their_sets_ran() {
        let ms = metrics();
        let first = ms.iter().position(|m| m.key.starts_with("am2.")).unwrap();
        let dwell = ms.iter().position(|m| m.key.contains("wrong-first-excl-cont")).unwrap();
        assert!(ms[first..dwell].iter().all(|m| m.kinds == AM2 || m.kinds == JUMP2), "every older metric keeps its index (its bootstrap seed)");
        assert!(ms[dwell..].iter().all(|m| m.key.contains("wrong-")), "the 28 Nov jump columns come last");
        assert!(ms[..first].iter().all(|m| !m.key.contains("am2") && !m.key.starts_with("jump2.")));
        let old = [out(Kind::Amateur, "a", None), out(Kind::Jump, "j", Some("2:5 2:6"))];
        assert!(ms.iter().filter(|m| !shown(m, &old)).all(|m| m.kinds == AM2 || m.kinds == JUMP2));
        assert_eq!(ms.iter().filter(|m| shown(m, &old)).count(), first + ms[dwell..].iter().filter(|m| m.kinds != JUMP2).count());
        assert_eq!(header(&old), "");
        let new = [out(Kind::Amateur2, "a2/x 2:5-8 draw 1", Some("a2/x 2:5-8")), out(Kind::Amateur2, "a2/x 2:5-8 draw 2", Some("a2/x 2:5-8"))];
        assert!(ms.iter().all(|m| shown(m, &new) != (m.kinds == JUMP2)));
        assert!(header(&new).starts_with("amateur2 2 (2.0 min, 1 runs in 1 bootstrap"), "{}", header(&new));
    }

    #[test]
    fn only_takes_plain_entries_and_leaves_out_bang_ones() {
        let o = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let n = "dev2/Idris_Abkar__Murattal/036";
        assert!(picked(&[], n) && picked(&o(&["Idris"]), n) && !picked(&o(&["Adel"]), n));
        assert!(!picked(&o(&["!Idris_Abkar__Murattal/036"]), n) && picked(&o(&["!Idris_Abkar__Murattal/036"]), "dev2/Idris_Abkar__Murattal/056"));
        assert!(!picked(&o(&["dev2", "!036"]), n) && picked(&o(&["dev2", "!036"]), "dev2/Adel_Kalbani__Murattal/056"));
        let r1 = o(&["!@r1"]);
        assert!(!picked(&r1, "a2/clean-00021 9:85-88 draw 2") && !picked(&r1, "a2/clean-00061 20:60-63 draw 1") && !picked(&r1, "clean-00041 40:14-17 draw 1"));
        assert!(picked(&r1, "a2/clean-00021 9:89-92 draw 1") && picked(&r1, "a2/clean-00041 40:6-9 draw 1") && picked(&r1, "a2/clean-00041 3:83-86 draw 1"));
    }

    #[test]
    fn overlapping_runs_are_one_block_in_any_shard() {
        let names = ["a2/x 9:81-84", "a2/y 9:83-86", "a2/x 9:85-88", "a2/x 9:89-92", "a2/x 20:83-86", "a2dev/z 9:83-86"];
        let mut outs: Vec<Out> = names.iter().map(|c| out(Kind::Amateur2, &format!("{c} draw 1"), Some(c))).collect();
        outs.push(out(Kind::Jump2, "j", Some("9:83 9:84")));
        blocks(&mut outs);
        let c: Vec<&str> = outs.iter().map(|o| o.cluster.as_deref().unwrap()).collect();
        assert_eq!(c, ["a2 block 9:81-88", "a2 block 9:81-88", "a2 block 9:81-88", "a2 block 9:89-92", "a2 block 20:83-86", "a2dev block 9:83-86", "9:83 9:84"]);
    }

    #[test]
    fn an_amateur2_readings_draws_are_one_cluster() {
        let it = |kind: Kind, name: &str| Item { kind, name: name.into(), reciter: None, wav: None, rec: None, words: vec![], paused: vec![], late: vec![], spans: vec![], surah: 2, end: 0.0, first: None, precise: true, jump: None };
        assert_eq!(it(Kind::Amateur2, "a2/clean-00021 20:5-8 draw 2").cluster().as_deref(), Some("a2/clean-00021 20:5-8"));
        assert_eq!(it(Kind::Amateur, "clean-00021 20:5-8 draw 1").cluster(), None, "amateur: every reading its own");
    }
}
