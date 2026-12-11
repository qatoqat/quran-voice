//! The matrix's report: every metric of every arm and display mode with its 95% bootstrap interval, the paired
//! difference to A1 with the lead on, and each mode − on per arm. Onset metrics resample onsets; the rest resample
//! files (clusters). Latencies count every onset (word) in every arm: one already shown before it waited 0, one not
//! reached within 2 s is counted at 2 s, so arms are paired on the same onsets; `.common` keeps only the onsets every
//! arm and mode reached, at their measured latency.
use crate::latency_arms::Arm;
use crate::latency_boot::{Est, Stat, diff, est, ratio, ratio_diff};
use crate::latency_items::Kind;
use crate::latency_matrix::Out;
use crate::latency_metrics::{Ext, Metric, metrics};
use anyhow::Result;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// One metric's clusters for arm `a`, lead `l`, and their keys (a plan's, a block's, or the item's index).
enum Got {
    Pool(Vec<Vec<f64>>, Stat),
    Ratio(Vec<(f64, f64)>),
}

fn got(m: &Metric, outs: &[Out], a: usize, l: usize) -> (Got, Vec<String>) {
    let mine = || outs.iter().enumerate().filter(|(_, o)| m.kinds.contains(&o.kind));
    let key = |i: usize, o: &Out| o.cluster.clone().map_or_else(|| (None, format!("#{i}")), |k| (Some(k.clone()), k));
    match m.ext {
        Ext::Pool(f, s) => {
            let items = mine().filter_map(|(i, o)| {
                let c = f(o, &o.meas[a][l]);
                match key(i, o) {
                    (None, k) => Some((k, false, c)),
                    (Some(k), _) => (!c.is_empty()).then(|| (k, true, vec![c.concat()])),
                }
            });
            let (v, keys) = by_plan(items, |x, y| x[0].extend(y.concat()));
            (Got::Pool(v.concat(), s), keys)
        }
        Ext::Ratio(f) => {
            let items = mine().filter_map(|(i, o)| Some((key(i, o).1, o.cluster.is_some(), f(&o.meas[a][l], o.secs)?)));
            let (v, keys) = by_plan(items, |x, y| (x.0, x.1) = (x.0 + y.0, x.1 + y.1));
            (Got::Ratio(v), keys)
        }
    }
}

/// The readings of one jumps-set plan (every reciter's) or amateur2 block pooled into one cluster (`true`: a cluster
/// key); every other item stays its own.
fn by_plan<T>(items: impl Iterator<Item = (String, bool, T)>, join: impl Fn(&mut T, T)) -> (Vec<T>, Vec<String>) {
    let (mut out, mut keys, mut at): (Vec<T>, Vec<String>, BTreeMap<String, usize>) = (Vec::new(), Vec::new(), BTreeMap::new());
    for (key, pooled, x) in items {
        match at.get(&key).copied().filter(|_| pooled) {
            Some(i) => join(&mut out[i], x),
            None => {
                if pooled {
                    at.insert(key.clone(), out.len());
                }
                keys.push(key);
                out.push(x);
            }
        }
    }
    (out, keys)
}

/// Both arms' clusters over the union of their keys, a key one arm lacks (no values there) an empty cluster in both.
fn aligned(a: &(Got, Vec<String>), b: &(Got, Vec<String>)) -> (Got, Got) {
    let keys: Vec<&String> = a.1.iter().chain(b.1.iter().filter(|k| !a.1.contains(k))).collect();
    let pick = |g: &(Got, Vec<String>)| {
        let at = |k: &String| g.1.iter().position(|x| x == k);
        match &g.0 {
            Got::Pool(c, s) => Got::Pool(keys.iter().map(|k| at(k).map_or(vec![], |i| c[i].clone())).collect(), *s),
            Got::Ratio(c) => Got::Ratio(keys.iter().map(|k| at(k).map_or((0.0, 0.0), |i| c[i])).collect()),
        }
    };
    (pick(a), pick(b))
}

fn one(g: &Got, seed: u64) -> Est {
    match g {
        Got::Pool(c, s) => est(c, *s, seed),
        Got::Ratio(c) => ratio(c, seed),
    }
}

/// b − a on clusters matched by key (as they come when the keys agree, as they do whenever an item's emptiness does
/// not depend on the arm).
fn paired(a: &(Got, Vec<String>), b: &(Got, Vec<String>), seed: u64) -> Est {
    let est = |x: &Got, y: &Got| match (x, y) {
        (Got::Pool(x, s), Got::Pool(y, _)) => diff(x, y, *s, seed),
        (Got::Ratio(x), Got::Ratio(y)) => ratio_diff(x, y, seed),
        _ => unreachable!(),
    };
    if a.1 == b.1 {
        return est(&a.0, &b.0);
    }
    let (x, y) = aligned(a, b);
    est(&x, &y)
}

/// Per arm and mode: (estimates, vs A1 lead on, this mode − the first, vs the paired arm lead on).
type Row = (usize, usize, Vec<Est>, Vec<Est>, Vec<Est>, Vec<Est>);

fn cell(e: &Est, d: usize, sign: bool) -> String {
    if e.x.is_nan() {
        return "-".into();
    }
    if let Some(k) = e.d {
        // The second sets' paired cells: clusters differing of those paired; none differing estimates nothing.
        return if k == 0 { format!("n.e. (0/{} differ)", e.n) } else { format!("{:+.d$} [{:+.d$} {:+.d$}] {k}/{}", e.x, e.lo, e.hi, e.n) };
    }
    if sign { format!("{:+.d$} [{:+.d$} {:+.d$}]", e.x, e.lo, e.hi) } else { format!("{:.d$} [{:.d$} {:.d$}]", e.x, e.lo, e.hi) }
}

fn json_est(e: &Est) -> Value {
    let mut v = json!({"x": e.x, "lo": e.lo, "hi": e.hi, "n": e.n});
    if let Some(d) = e.d {
        v["differ"] = json!(d);
    }
    v
}

/// The second sets' metrics (latency_sets2) show how many paired clusters differ; the first sets' report as before.
fn second(m: &Metric) -> bool {
    m.kinds.iter().all(|k| matches!(k, Kind::Amateur2 | Kind::Jump2))
}

const GROUPS: [(&str, &str); 17] = [
    ("Onsets after silence, professional (ms, every onset: before it 0, none in 2 s at 2000; del = first unit deleted %)", "pro."),
    ("Onsets after silence, amateur readings", "am."),
    ("Continuous words (zaib stamps re-timed per reciter, ms; shown before 0, not Locked in 2 s at 2000)", "cont."),
    ("Cold start: first sound -> first correct Locked (ms)", "cold."),
    ("Precision, long public sets (per min of recitation)", "pro.wrong|pro.far|pro.flips|pro.backs|pro.msgs"),
    ("Precision, amateur readings", "am.wrong|am.far|am.flips|am.backs|am.msgs"),
    ("Display ahead of the best path (% of Locked frames) and compute (per s of audio)", "ahead|cost."),
    ("Spike starts by frame mod 8, every set (% of spikes; flat = 12.5)", "spike."),
    ("First-unit spikes by frame mod 8, onset set (% of found first units)", "spike1."),
    ("Hypothesis set H and oracles (cover/anchor: truth ±1 in a window/an anchor of H; vetoes and escapes per min of audio)", "hyp."),
    ("Reading phases, professional (word-stamped: Abdal + long sets; start: speech after >=2 s silence to 5 s after its first truth word, lock = first correct Locked recitation place, ms from that word; read: after it, to the next >=2 s silence; pause 0.5-2 s in reading; stop: >=2 s silences and the last; cont: every resume after >=0.5 s, within 1 s; ms, misses at the window)", "phase.pro."),
    ("Reading phases, amateur readings (every clip holding its ayah)", "phase.am."),
    ("Jumps set (whole ayahs, >=1 s silence at every join; CIs over plans; follow: Locked on the new place within 3 s of its speech (similar: of where it parts from the ayah expected), ms, a miss at 3000; wrong: a new Locked place elsewhere first; null: false = Locked off the continuation, cont as phase)", "jump."),
    ("Onsets after silence and cold start, amateur2 readings (clips judged whole by the pool's panel; CIs over text-disjoint blocks of overlapping runs; paired cells: clusters differing)", "am2."),
    ("Precision, amateur2 readings", "am2.wrong|am2.far|am2.flips|am2.backs|am2.msgs"),
    ("Reading phases, amateur2 readings (every clip holding its ayah)", "phase.am2."),
    ("Jumps2 set (split by reader; columns as the jumps set's, CIs over plans; paired cells: plans differing, n.e. when none)", "jump2."),
];

/// Whether a group's table shows rates per minute.
fn per_min(g: &str) -> bool {
    g.contains("wrong") || g.contains("ahead") || g == "hyp." || g.starts_with("phase.")
}

fn in_group(key: &str, g: &str, prec: bool) -> bool {
    let hit = g.split('|').any(|p| key.starts_with(p));
    hit && (prec || !(key.contains("/min") || key.contains("msgs/s")))
}

pub fn report(outs: &[Out], bias: &BTreeMap<String, (f32, f32, f32, usize)>, modes: &[&str], (arms, rf, pair): (&[Arm], usize, Option<usize>), model: &str, path: &Path, print: bool) -> Result<()> {
    let ms = metrics();
    let shown: Vec<bool> = ms.iter().map(|m| crate::latency_sets2::shown(m, outs)).collect();
    let combos: Vec<(usize, usize)> = (0..arms.len()).flat_map(|a| (0..modes.len()).map(move |l| (a, l))).collect();
    let rows: Vec<Row> = crate::latency::par(&combos, 3, |&(a, l)| {
        let (mut e, mut v, mut d, mut p) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (k, m) in ms.iter().enumerate() {
            let (g, seed) = (got(m, outs, a, l), 101 + k as u64);
            e.push(one(&g.0, seed));
            let keep = |mut e: Est| {
                e.d = e.d.filter(|_| second(m));
                e
            };
            v.push(keep(paired(&got(m, outs, rf, 0), &g, seed)));
            d.push(if l > 0 { keep(paired(&got(m, outs, a, 0), &g, seed)) } else { Est { x: f64::NAN, lo: f64::NAN, hi: f64::NAN, n: 0, d: None } });
            if let Some(q) = pair {
                p.push(keep(paired(&got(m, outs, q, 0), &g, seed)));
            }
        }
        (a, l, e, v, d, p)
    });
    let lead = |l: usize| modes[l];
    let mut text = format!("== bench-latency --matrix: {model}\n");
    let n = |k: Kind| outs.iter().filter(|o| o.kind == k).count();
    let mins = |k: Kind| outs.iter().filter(|o| o.kind == k).map(|o| o.secs).sum::<f64>() / 60.0;
    text += &format!("items: onset set {} ({:.1} min), long {} ({:.1} min), amateur {} ({:.1} min)\n", n(Kind::Onset), mins(Kind::Onset), n(Kind::Long), mins(Kind::Long), n(Kind::Amateur), mins(Kind::Amateur));
    if n(Kind::Jump) > 0 {
        let kinds = crate::jumps_pick::JUMPS.map(|j| format!("{} {}", j.name(), outs.iter().filter(|o| o.meas[0][0].jumps.as_ref().is_some_and(|m| m.jump == Some(j))).count()));
        let plans: std::collections::BTreeSet<&str> = outs.iter().filter(|o| o.kind == Kind::Jump).filter_map(|o| o.cluster.as_deref()).collect();
        text += &format!("jumps {} ({:.1} min, {} plans, each one bootstrap cluster): {}\n", n(Kind::Jump), mins(Kind::Jump), plans.len(), kinds.join(", "));
    }
    let (hold, open, clips) = outs.iter().filter(|o| o.kind == Kind::Amateur).fold((0, 0, 0), |(a, b, c), o| (a + o.verified.0, b + o.verified.1, c + o.verified.2));
    let whole = outs.iter().filter(|o| o.kind == Kind::Amateur && o.verified.0 == o.verified.2).count();
    text += &format!("amateur clips (latency_verify): {hold}/{clips} hold the ayah they are filed under, {open}/{clips} also open with it (onsets, cold start); readings whose every clip holds it (precision): {whole}/{}\n", n(Kind::Amateur));
    text += &crate::latency_sets2::header(outs);
    let (dr, all_rows, dmax) = outs.iter().fold((0, 0, 0f32), |(a, b, c), o| (a + o.level.0, b + o.level.1, c.max(o.level.2)));
    text += &format!("level match, c8 vs c4 front (each held by its own tracker): {dr}/{all_rows} rows differ, largest {dmax:.3} log-mel\n");
    let onsets = |k: Kind| outs.iter().filter(|o| o.kind == k).map(|o| o.common.len()).sum::<usize>();
    let common = |k: Kind, f: fn(&(bool, bool)) -> bool| outs.iter().filter(|o| o.kind == k).map(|o| o.common.iter().filter(|c| f(c)).count()).sum::<usize>();
    for (set, k) in [("pro", Kind::Onset), ("am", Kind::Amateur)] {
        text += &format!("{set} onsets {}: posteriors out in every arm and mode {}, Locked after the onset in every one {}\n", onsets(k), common(k, |c| c.0), common(k, |c| c.1));
    }
    let ident = |name: &str| outs.iter().filter(|o| o.live.iter().any(|&(n, ok)| n == name && ok)).count();
    let live: Vec<&str> = ["A1", "A2"].into_iter().filter(|n| arms.iter().any(|a| a.name == *n)).collect();
    text += "shared-posterior replay = live replay (lead on, every frame shown and message):";
    live.iter().for_each(|n| text += &format!(" {n} {}/{} items", ident(n), outs.len()));
    text.push('\n');
    for o in outs.iter().filter(|o| !o.live.iter().all(|x| x.1)) {
        text += &format!("  differs from live: {} {:?}\n", o.name, o.live);
    }
    for (l, name) in modes.iter().enumerate().skip(1) {
        text += &format!("mode {name} showed and sent exactly what {} did (every frame, every message), items:", modes[0]);
        for (k, a) in arms.iter().enumerate() {
            text += &format!(" {} {}/{}", a.name, outs.iter().filter(|o| o.mode_same[k][l]).count(), outs.len());
        }
        text.push('\n');
    }
    let covered = |k: usize| outs.iter().filter(|o| o.meas[k].iter().all(|m| m.hyp.same)).count();
    if outs.iter().any(|o| o.meas.iter().flatten().any(|m| m.hyp.onsets.is_some())) {
        text += "replay building H (--cover) showed and sent exactly what the scored one did, every mode, items:";
        arms.iter().enumerate().for_each(|(k, a)| text += &format!(" {} {}/{}", a.name, covered(k), outs.len()));
        text.push('\n');
    }
    let front = outs.iter().map(|o| o.front_ns).sum::<f64>() / 1e6 / outs.iter().map(|o| o.secs).sum::<f64>();
    text += &format!("front end (fbank + level match), common to every arm: {front:.2} CPU ms per s of audio\nzaib stamp bias per reciter (stamp - energy onset after >=250 ms silence; median [q25 q75], n):\n");
    for (k, (m, a, b, c)) in bias {
        text += &format!("  {k:<36} {:4.0} ms [{:4.0} {:4.0}] n={c}\n", m * 1000.0, a * 1000.0, b * 1000.0);
    }
    let vs_first = format!("PAIRED mode - {}: ", modes[0]);
    let vs_pair = pair.map(|q| format!("PAIRED vs {} lead on: ", arms[q].name));
    let mut tables = vec![("", 0, 2), ("PAIRED vs A1 lead on: ", 1, 3), (vs_first.as_str(), 2, 4)];
    tables.extend(vs_pair.as_deref().map(|t| (t, 1, 5)));
    for (title, which, pick) in tables {
        for (gt, g) in GROUPS {
            let keys: Vec<usize> = (0..ms.len()).filter(|&k| shown[k] && in_group(&ms[k].key, g, per_min(g))).collect();
            if keys.is_empty() {
                continue;
            }
            text += &format!("\n-- {title}{gt}\n{:<10}", "arm mode");
            let w = |k: usize| if which > 0 && second(&ms[k]) { 28 } else { 21 };
            keys.iter().for_each(|&k| text += &format!(" {:>w$}", ms[k].key, w = w(k)));
            text.push('\n');
            for row in rows.iter().filter(|r| which != 2 || r.1 > 0) {
                let ests = match pick {
                    2 => &row.2,
                    3 => &row.3,
                    4 => &row.4,
                    _ => &row.5,
                };
                text += &format!("{:<5} {:<4}", arms[row.0].name, lead(row.1));
                keys.iter().for_each(|&k| text += &format!(" {:>w$}", cell(&ests[k], ms[k].digits, which > 0), w = w(k)));
                text.push('\n');
            }
        }
    }
    text += "\narms:\n";
    arms.iter().for_each(|a| text += &format!("  {:<5} {}\n", a.name, a.note));
    if print {
        print!("{text}");
    }
    let obj = |v: &[Est]| Value::Object(ms.iter().zip(v).zip(&shown).filter(|x| *x.1).map(|((m, e), _)| (m.key.clone(), json_est(e))).collect());
    let arm_rows: Vec<Value> = rows
        .iter()
        .map(|(a, l, e, v, d, p)| {
            let mut x = json!({"arm": arms[*a].name, "note": arms[*a].note, "lead": lead(*l), "metrics": obj(e), "vs_A1_lead_on": obj(v)});
            if *l > 0 {
                x["mode_minus_first"] = obj(d);
            }
            if let Some(q) = pair {
                x[format!("vs_{}_lead_on", arms[q].name)] = obj(p);
            }
            x
        })
        .collect();
    let bias: Value = bias.iter().map(|(k, (m, a, b, c))| (k.clone(), json!({"median_ms": m * 1000.0, "q25_ms": a * 1000.0, "q75_ms": b * 1000.0, "n": c}))).collect::<serde_json::Map<_, _>>().into();
    let same: Value = (1..modes.len())
        .map(|l| (modes[l].to_string(), arms.iter().enumerate().map(|(k, a)| (a.name.to_string(), json!(outs.iter().filter(|o| o.mode_same[k][l]).count()))).collect::<serde_json::Map<_, _>>().into()))
        .collect::<serde_json::Map<_, Value>>()
        .into();
    let doc = json!({"model": model, "modes": modes, "bias": bias, "front_ms_per_s": front, "replay_identity": {"A1": ident("A1"), "A2": ident("A2"), "items": outs.len()}, "identical_to_first_mode_items": same, "arms": arm_rows, "text": text});
    std::fs::write(path, serde_json::to_string_pretty(&doc)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_keys_are_unique_and_every_one_is_in_a_table() {
        let ms = metrics();
        let mut keys: Vec<&str> = ms.iter().map(|m| m.key.as_str()).collect();
        keys.sort();
        let n = keys.len();
        keys.dedup();
        assert_eq!(keys.len(), n);
        for m in &ms {
            let tables = GROUPS.iter().filter(|(_, g)| in_group(&m.key, g, per_min(g))).count();
            assert_eq!(tables, 1, "{}", m.key);
        }
        let items = [("#0", false, 1.0), ("a", true, 2.0), ("#2", false, 3.0), ("a", true, 4.0), ("b", true, 5.0)];
        let (v, keys) = by_plan(items.into_iter().map(|(k, p, x)| (k.to_string(), p, x)), |x, y| *x += y);
        assert_eq!((v, keys), (vec![1.0, 6.0, 3.0, 5.0], vec!["#0".to_string(), "a".into(), "#2".into(), "b".into()]));
        assert_eq!(cell(&Est { x: 1.234, lo: 1.0, hi: 2.0, n: 3, d: None }, 1, true), "+1.2 [+1.0 +2.0]");
        assert_eq!(cell(&Est { x: 0.0, lo: 0.0, hi: 0.0, n: 24, d: Some(0) }, 1, true), "n.e. (0/24 differ)");
        assert_eq!(cell(&Est { x: -4.17, lo: -10.4, hi: 0.0, n: 24, d: Some(2) }, 1, true), "-4.2 [-10.4 +0.0] 2/24");
    }

    #[test]
    fn paired_clusters_match_by_key() {
        let k = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let a = (Got::Pool(vec![vec![1.0], vec![2.0], vec![3.0]], Stat::Mean), k(&["p", "q", "r"]));
        let b = (Got::Pool(vec![vec![1.0], vec![3.0]], Stat::Mean), k(&["p", "r"]));
        let e = paired(&a, &b, 1);
        assert_eq!((e.x, e.d), (0.0, Some(1)), "q only in a: an empty cluster in b, so only it differs");
        let same = paired(&a, &a, 1);
        assert_eq!((same.x, same.lo, same.hi, same.d), (0.0, 0.0, 0.0, Some(0)));
    }
}
