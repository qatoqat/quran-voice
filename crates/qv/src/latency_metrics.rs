//! The matrix's metrics: which sets each one pools, and how (a statistic over clusters of values, or a ratio of
//! sums), for latency_mreport to estimate and pair.
use crate::latency_boot::Stat;
use crate::latency_items::Kind;
use crate::latency_arms::Lat;
use crate::latency_matrix::{Meas, OnsetM, Out};

pub(crate) type Pool = fn(&Out, &Meas) -> Vec<Vec<f64>>;
pub(crate) type Ratio = fn(&Meas, f64) -> Option<(f64, f64)>;

pub(crate) enum Ext {
    Pool(Pool, Stat),
    Ratio(Ratio),
}

pub(crate) struct Metric {
    pub key: String,
    pub kinds: &'static [Kind],
    pub ext: Ext,
    pub digits: usize,
}

const PRO: &[Kind] = &[Kind::Onset];
const AM: &[Kind] = &[Kind::Amateur];
const STAMPED: &[Kind] = &[Kind::Onset, Kind::Long];
const LONG: &[Kind] = &[Kind::Long];
const ALL: &[Kind] = &[Kind::Onset, Kind::Long, Kind::Amateur];

fn quantiles(out: &mut Vec<Metric>, key: &str, kinds: &'static [Kind], f: Pool, mean: bool) {
    let mut qs = vec![("p50", Stat::Q(0.5)), ("p90", Stat::Q(0.9))];
    if mean {
        qs.push(("mean", Stat::Mean));
    }
    out.extend(qs.into_iter().map(|(n, s)| Metric { key: format!("{key}.{n}"), kinds, ext: Ext::Pool(f, s), digits: 0 }));
}

/// Per onset, one value (`f`'s), or none where `keep` is false.
fn per_onset(o: &Out, x: &Meas, keep: fn(&Out, usize, &OnsetM) -> bool, f: fn(&OnsetM) -> f64) -> Vec<Vec<f64>> {
    x.onsets.iter().enumerate().map(|(j, m)| if keep(o, j, m) { vec![f(m)] } else { vec![] }).collect()
}

fn pct(b: bool) -> f64 {
    if b { 100.0 } else { 0.0 }
}

fn share(key: &str, kinds: &'static [Kind], f: Pool) -> Metric {
    Metric { key: key.into(), kinds, ext: Ext::Pool(f, Stat::Mean), digits: 1 }
}

fn rate(key: &str, kinds: &'static [Kind], f: Ratio, digits: usize) -> Metric {
    Metric { key: key.into(), kinds, ext: Ext::Ratio(f), digits }
}

/// Onsets after silence of `kinds`' items, keys `{set}.`.
pub(crate) fn onset_cols(m: &mut Vec<Metric>, set: &str, kinds: &'static [Kind]) {
    m.push(share(&format!("{set}.del%"), kinds, |o, x| per_onset(o, x, |_, _, _| true, |m| pct(m.post == Lat::Miss))));
    m.push(share(&format!("{set}.del08%"), kinds, |o, x| per_onset(o, x, |_, _, m| m.pause >= 0.8, |m| pct(m.post == Lat::Miss))));
    m.push(share(&format!("{set}.locked.miss%"), kinds, |o, x| per_onset(o, x, |_, _, _| true, |m| pct(m.locked == Lat::Miss))));
    m.push(share(&format!("{set}.locked.pre%"), kinds, |o, x| per_onset(o, x, |_, _, _| true, |m| pct(m.locked == Lat::Pre))));
    quantiles(m, &format!("{set}.post"), kinds, |o, x| per_onset(o, x, |_, _, _| true, |m| m.post.ms()), true);
    quantiles(m, &format!("{set}.locked"), kinds, |o, x| per_onset(o, x, |_, _, _| true, |m| m.locked.ms()), true);
    quantiles(m, &format!("{set}.msg"), kinds, |o, x| per_onset(o, x, |_, _, _| true, |m| m.msg.ms()), true);
    quantiles(m, &format!("{set}.post.common"), kinds, |o, x| per_onset(o, x, |o, j, _| o.common[j].0, |m| m.post.ms()), true);
    quantiles(m, &format!("{set}.locked.common"), kinds, |o, x| per_onset(o, x, |o, j, _| o.common[j].1, |m| m.locked.ms()), true);
}

/// Cold start of `kinds`' items, keys `{key}.`.
pub(crate) fn cold_cols(m: &mut Vec<Metric>, key: &str, kinds: &'static [Kind]) {
    quantiles(m, key, kinds, |_, x| x.cold.iter().map(|c| c.iter().map(|s| s * 1000.0).collect()).collect(), true);
    m.push(rate(&format!("{key}.never%"), kinds, |x, _| x.cold.map(|c| (if c.is_none() { 100.0 } else { 0.0 }, 1.0)), 1));
}

/// Precision of `kinds`' items, keys `{set}.`.
pub(crate) fn prec_cols(m: &mut Vec<Metric>, set: &str, kinds: &'static [Kind]) {
    m.push(rate(&format!("{set}.wrong/min"), kinds, |x, _| x.tally.map(|t| (t.wrong, t.minutes)), 3));
    m.push(rate(&format!("{set}.wrong_s/min"), kinds, |x, _| x.tally.map(|t| (t.wrong_secs, t.minutes)), 3));
    m.push(rate(&format!("{set}.far/min"), kinds, |x, _| x.tally.map(|t| (t.far, t.minutes)), 3));
    m.push(rate(&format!("{set}.flips/min"), kinds, |x, _| x.tally.map(|t| (t.flips, t.minutes)), 2));
    m.push(rate(&format!("{set}.backs/min"), kinds, |x, _| x.tally.map(|t| (t.backs, t.minutes)), 3));
    m.push(rate(&format!("{set}.msgs/s"), kinds, |x, _| x.tally.map(|t| (t.msgs, t.minutes * 60.0)), 2));
}

pub(crate) fn metrics() -> Vec<Metric> {
    let mut m = Vec::new();
    for (set, kinds) in [("pro", PRO), ("am", AM)] {
        onset_cols(&mut m, set, kinds);
    }
    quantiles(&mut m, "cont.all", STAMPED, |_, x| x.cont.iter().map(|c| c.lat.iter().map(|l| l.0 * 1000.0).collect()).collect(), true);
    quantiles(&mut m, "cont.running", STAMPED, |_, x| x.cont.iter().map(|c| c.lat.iter().filter(|l| !l.1).map(|l| l.0 * 1000.0).collect()).collect(), false);
    m.push(rate("cont.pre%", STAMPED, |x, _| x.cont.as_ref().map(|c| (100.0 * c.pre as f64, c.words as f64)), 1));
    m.push(rate("cont.missed%", STAMPED, |x, _| x.cont.as_ref().map(|c| (100.0 * c.missed as f64, c.words as f64)), 1));
    for (set, kinds) in [("pro", STAMPED), ("am", AM)] {
        cold_cols(&mut m, &format!("cold.{set}"), kinds);
    }
    for (set, kinds) in [("pro", LONG), ("am", AM)] {
        prec_cols(&mut m, set, kinds);
    }
    m.push(rate("ahead%", ALL, |x, _| Some((100.0 * x.ahead.0, x.ahead.2)), 2));
    m.push(rate("ahead>1w%", ALL, |x, _| Some((100.0 * x.ahead.1, x.ahead.2)), 2));
    m.push(rate("cost.steps/s", ALL, |x, s| Some((x.steps, s)), 2));
    m.push(rate("cost.model_ms/s", ALL, |x, s| Some((x.model_ns / 1e6, s)), 1));
    m.push(rate("cost.tracker_ms/s", ALL, |x, s| Some((x.tracker_ns / 1e6, s)), 1));
    let ph: [Ratio; 8] = [phase::<0>, phase::<1>, phase::<2>, phase::<3>, phase::<4>, phase::<5>, phase::<6>, phase::<7>];
    let ph1: [Pool; 8] = [first::<0>, first::<1>, first::<2>, first::<3>, first::<4>, first::<5>, first::<6>, first::<7>];
    m.extend(ph.into_iter().enumerate().map(|(k, f)| rate(&format!("spike.f%8={k}"), ALL, f, 1)));
    m.extend(ph1.into_iter().enumerate().map(|(k, f)| share(&format!("spike1.f%8={k}"), PRO, f)));
    hyp(&mut m);
    crate::latency_phase_metrics::add(&mut m);
    crate::latency_jump_metrics::add(&mut m);
    // M1's lost outcome (latency_pd), last: share of the audio where a lock was shown Tentative as lost.
    m.push(Metric { key: "hyp.lost%".into(), kinds: ALL, ext: Ext::Ratio(|x, s| Some((100.0 * f64::from(counts(x).lost), s * 25.0))), digits: 1 });
    crate::latency_sets2::metrics(&mut m);
    crate::latency_jump_metrics::add_dwell(&mut m);
    m
}

/// plan.md §2's columns, after every other (a metric's index seeds its bootstrap). Every arm gives the same clusters:
/// one per onset or item, empty without --cover, and counts of 0 without an oracle.
fn hyp(m: &mut Vec<Metric>) {
    let share = |key: &str, kinds, f: Pool| Metric { key: key.into(), kinds, ext: Ext::Pool(f, Stat::Mean), digits: 1 };
    let rate = |key: &str, f: Ratio, digits| Metric { key: key.into(), kinds: ALL, ext: Ext::Ratio(f), digits };
    let onsets: [(&str, Pool); 2] = [("cover", |_, x| cover(x, |c| c.0)), ("anchor", |_, x| cover(x, |c| c.1))];
    for (set, kinds) in [("pro", PRO), ("am", AM)] {
        m.push(share(&format!("{set}.land-ok%"), kinds, |_, x| x.hyp.land.iter().map(|l| l.map_or(vec![], |ok| vec![pct(ok)])).collect()));
        m.extend(onsets.iter().map(|&(k, f)| share(&format!("hyp.{set}.onset.{k}%"), kinds, f)));
    }
    let wrong: [(&str, Pool); 4] = [
        ("cover@0", |_, x| episodes(x, 0, |c| c.0)),
        ("cover@-0.5s", |_, x| episodes(x, 1, |c| c.0)),
        ("anchor@0", |_, x| episodes(x, 0, |c| c.1)),
        ("anchor@-0.5s", |_, x| episodes(x, 1, |c| c.1)),
    ];
    for (set, kinds) in [("long", LONG), ("am", AM)] {
        m.extend(wrong.iter().map(|&(k, f)| share(&format!("hyp.{set}.wrong.{k}%"), kinds, f)));
    }
    m.push(rate("hyp.veto/min", |x, s| Some((f64::from(counts(x).vetoes), s / 60.0)), 2));
    m.push(rate("hyp.veto.wrong%", |x, _| Some((100.0 * f64::from(counts(x).veto_wrong), f64::from(counts(x).vetoes))), 1));
    m.push(rate("hyp.escapes/min", |x, s| Some((f64::from(counts(x).escapes), s / 60.0)), 2));
    m.push(rate("hyp.landed/min", |x, s| Some((f64::from(counts(x).landed), s / 60.0)), 1));
    m.push(rate("hyp.emitted/min", |x, s| Some((f64::from(counts(x).emitted), s / 60.0)), 1));
    // Empty H (nothing Locked yet): left out of cover above.
    for (set, kinds) in [("pro", PRO), ("am", AM)] {
        m.push(share(&format!("hyp.{set}.onset.empty%"), kinds, |_, x| (0..x.onsets.len()).map(|j| x.hyp.onsets.as_ref().map_or(vec![], |v| vec![pct(v[j].is_none())])).collect()));
    }
    for (set, kinds) in [("long", LONG), ("am", AM)] {
        m.push(share(&format!("hyp.{set}.wrong.empty@0%"), kinds, |_, x| vec![x.hyp.wrong.iter().flatten().map(|c| pct(c[0].is_none())).collect()]));
    }
}

/// Per onset, H's cover of its word just before it.
fn cover(x: &Meas, f: fn(&(bool, bool)) -> bool) -> Vec<Vec<f64>> {
    (0..x.onsets.len()).map(|j| x.hyp.onsets.as_ref().and_then(|v| v[j].as_ref()).map_or(vec![], |c| vec![pct(f(c))])).collect()
}

/// One cluster per item: its wrong episodes' cover.
fn episodes(x: &Meas, i: usize, f: fn(&(bool, bool)) -> bool) -> Vec<Vec<f64>> {
    vec![x.hyp.wrong.iter().flatten().filter_map(|c| c[i].as_ref()).map(|c| pct(f(c))).collect()]
}

fn counts(x: &Meas) -> crate::latency_oracle::Counts {
    x.hyp.oracle.unwrap_or_default()
}

/// Share of spike starts at frames ≡ K (mod 8).
fn phase<const K: usize>(x: &Meas, _: f64) -> Option<(f64, f64)> {
    Some((100.0 * x.phase[K], x.phase.iter().sum()))
}

/// Share of first-unit spikes (onsets whose first unit came out) at frames ≡ K (mod 8).
fn first<const K: usize>(_: &Out, x: &Meas) -> Vec<Vec<f64>> {
    x.onsets.iter().map(|m| m.spike.map_or(vec![], |j| vec![pct(j % 8 == K)])).collect()
}
