//! Reading-phase columns (latency_phase_score), professional (the word-stamped onset-set and long files; EveryAyah's
//! onset-set files have no phase input) and amateur, after every other
//! metric so that the others keep their bootstrap seeds. Every arm gives the same clusters: one per recording scored.
use crate::latency_boot::Stat;
use crate::latency_items::Kind;
use crate::latency_matrix::Meas;
use crate::latency_metrics::{Ext, Metric, Pool, Ratio};
use crate::latency_phase_score::ReadM;

const PRO: &[Kind] = &[Kind::Onset, Kind::Long];
const AM: &[Kind] = &[Kind::Amateur];

fn r(x: &Meas, f: impl Fn(&ReadM) -> (f64, f64)) -> Option<(f64, f64)> {
    x.reading.as_ref().map(f)
}

fn lat(x: &Meas, f: impl Fn(&ReadM) -> &Vec<f64>) -> Vec<Vec<f64>> {
    vec![x.reading.as_ref().map_or(vec![], |m| f(m).clone())]
}

pub(crate) fn add(m: &mut Vec<Metric>) {
    for (set, kinds) in [("pro", PRO), ("am", AM)] {
        add_set(m, set, kinds);
    }
}

/// The phase columns of `kinds`' items, keys `phase.{set}.`.
pub(crate) fn add_set(m: &mut Vec<Metric>, set: &str, kinds: &'static [Kind]) {
    let rates: [(&str, Ratio, usize); 18] = [
        ("start.wrong/min", |x, _| r(x, |p| (p.start_wrong, p.start_secs / 60.0)), 2),
        ("start.wrong/start", |x, _| r(x, |p| (p.start_wrong, p.starts)), 2),
        ("start.never%", |x, _| r(x, |p| (100.0 * p.never, p.starts)), 1),
        ("read.wrong/min", |x, _| r(x, |p| (p.wrong, p.read_secs / 60.0)), 3),
        ("read.far/min", |x, _| r(x, |p| (p.far, p.read_secs / 60.0)), 3),
        ("read.stable%", |x, _| r(x, |p| (100.0 * p.right, p.read_secs)), 1),
        ("read.unlocked%", |x, _| r(x, |p| (100.0 * p.unlocked, p.read_secs)), 1),
        ("read.prec%", |x, _| r(x, |p| (100.0 * p.right, p.locked)), 2),
        ("read.churn/min", |x, _| r(x, |p| (p.churn, p.read_secs / 60.0)), 2),
        ("read.flips/min", |x, _| r(x, |p| (p.flips, p.read_secs / 60.0)), 2),
        ("read.backs/min", |x, _| r(x, |p| (p.backs, p.read_secs / 60.0)), 3),
        ("pause.moves/min", |x, _| r(x, |p| (p.pause_moves, p.pause_secs / 60.0)), 2),
        ("pause.resume_ok%", |x, _| r(x, |p| (100.0 * p.resume_ok, p.pauses)), 1),
        ("stop.moves/min", |x, _| r(x, |p| (p.stop_moves, p.stop_secs / 60.0)), 2),
        ("stop.end.moves/min", |x, _| r(x, |p| (p.end_moves, p.end_secs / 60.0)), 2),
        ("cont.ok%", |x, _| r(x, |p| (100.0 * p.cont_ok, p.conts)), 1),
        ("cont.wrong%", |x, _| r(x, |p| (100.0 * p.cont_wrong, p.conts)), 1),
        ("read.time%", |x, s| r(x, move |p| (100.0 * p.read_secs, s)), 1),
    ];
    let lats: [(&str, Pool); 3] = [("start.lock", |_, x| lat(x, |p| &p.start_lock)), ("pause.relock", |_, x| lat(x, |p| &p.relock)), ("cont.lock", |_, x| lat(x, |p| &p.cont_lock))];
    for &(k, f, digits) in &rates {
        m.push(Metric { key: format!("phase.{set}.{k}"), kinds, ext: Ext::Ratio(f), digits });
    }
    for &(k, f) in &lats {
        m.extend([("p50", 0.5), ("p90", 0.9)].map(|(n, q)| Metric { key: format!("phase.{set}.{k}.{n}"), kinds, ext: Ext::Pool(f, Stat::Q(q)), digits: 0 }));
    }
}
