//! The jumps set's columns (latency_jump_score), per jump kind and over every jump, and on the null controls the
//! false jumps and latency_phase_score's continuation; after every other metric so the others keep their bootstrap
//! seeds. One cluster per plan of the kind (its readings by every reciter; latency_mreport).
use crate::jumps_pick::{JUMPS, Jump};
use crate::latency_boot::Stat;
use crate::latency_items::Kind;
use crate::latency_jump_score::{FOLLOW, JumpM};
use crate::latency_matrix::{Meas, Out};
use crate::latency_phase_score::ReadM;
use crate::latency_metrics::{Ext, Metric, Pool, Ratio};

const JUMP: &[Kind] = &[Kind::Jump];
const JUMP2: &[Kind] = &[Kind::Jump2];
/// Past every kind: every jump (no null).
const ALL: usize = JUMPS.len();

fn of<const K: usize>(x: &Meas) -> Option<&JumpM> {
    x.jumps.as_ref().filter(|m| m.jump.is_some_and(|j| if K == ALL { j != Jump::Null } else { j as usize == K }))
}

fn follow<const K: usize>(x: &Meas, _: f64) -> Option<(f64, f64)> {
    of::<K>(x).map(|m| (if m.follow.is_some() { 100.0 } else { 0.0 }, 1.0))
}

fn wrong<const K: usize>(x: &Meas, _: f64) -> Option<(f64, f64)> {
    of::<K>(x).map(|m| (if m.wrong { 100.0 } else { 0.0 }, 1.0))
}

/// wrong% with the jumps whose first new Locked place was a wrong one on the continuation left out.
fn wrong_excl<const K: usize>(x: &Meas, _: f64) -> Option<(f64, f64)> {
    of::<K>(x).map(|m| if m.wrong_cont { (0.0, 0.0) } else { (if m.wrong { 100.0 } else { 0.0 }, 1.0) })
}

fn dwell<const K: usize>(_: &Out, x: &Meas) -> Vec<Vec<f64>> {
    of::<K>(x).map_or(vec![], |m| vec![vec![m.dwell]])
}

fn time<const K: usize>(_: &Out, x: &Meas) -> Vec<Vec<f64>> {
    of::<K>(x).map_or(vec![], |m| vec![vec![m.follow.unwrap_or(FOLLOW as f64 * 10.0)]])
}

fn null(x: &Meas) -> Option<&JumpM> {
    of::<{ Jump::Null as usize }>(x)
}

fn cont(x: &Meas, f: impl Fn(&ReadM) -> (f64, f64)) -> Option<(f64, f64)> {
    null(x).and(x.reading.as_ref()).map(f)
}

pub(crate) fn add(m: &mut Vec<Metric>) {
    add_set(m, "jump", JUMP);
}

/// The jump columns of `kinds`' items, keys `{set}.`.
pub(crate) fn add_set(m: &mut Vec<Metric>, set: &str, kinds: &'static [Kind]) {
    let f: [Ratio; 7] = [follow::<0>, follow::<1>, follow::<2>, follow::<3>, follow::<4>, follow::<5>, follow::<ALL>];
    let w: [Ratio; 7] = [wrong::<0>, wrong::<1>, wrong::<2>, wrong::<3>, wrong::<4>, wrong::<5>, wrong::<ALL>];
    let t: [Pool; 7] = [time::<0>, time::<1>, time::<2>, time::<3>, time::<4>, time::<5>, time::<ALL>];
    let names = JUMPS[..Jump::Null as usize].iter().map(|j| j.name()).chain(["all"]);
    for (k, name) in names.enumerate() {
        m.push(Metric { key: format!("{set}.{name}.follow%"), kinds, ext: Ext::Ratio(f[k]), digits: 1 });
        m.extend([("p50", 0.5), ("p90", 0.9)].map(|(q, v)| Metric { key: format!("{set}.{name}.follow.{q}"), kinds, ext: Ext::Pool(t[k], Stat::Q(v)), digits: 0 }));
        m.push(Metric { key: format!("{set}.{name}.wrong%"), kinds, ext: Ext::Ratio(w[k]), digits: 1 });
    }
    let rates: [(&str, Ratio, usize); 4] = [
        ("false%", |x, _| null(x).map(|m| (if m.off > 0.0 { 100.0 } else { 0.0 }, 1.0)), 1),
        ("false/join", |x, _| null(x).map(|m| (m.off, m.joins)), 3),
        ("cont.ok%", |x, _| cont(x, |p| (100.0 * p.cont_ok, p.conts)), 1),
        ("cont.wrong%", |x, _| cont(x, |p| (100.0 * p.cont_wrong, p.conts)), 1),
    ];
    m.extend(rates.map(|(k, f, digits)| Metric { key: format!("{set}.null.{k}"), kinds, ext: Ext::Ratio(f), digits }));
    let lock: Pool = |_, x| null(x).and(x.reading.as_ref()).map_or(vec![], |p| vec![p.cont_lock.clone()]);
    m.extend([("p50", 0.5), ("p90", 0.9)].map(|(q, v)| Metric { key: format!("{set}.null.cont.lock.{q}"), kinds, ext: Ext::Pool(lock, Stat::Q(v)), digits: 0 }));
}

/// tilawa.md idea 2's columns (28 Nov), after every other: wrong% without the first locks on the continuation, and the
/// ms shown Locked on a new wrong place within the 3 s, per jump.
pub(crate) fn add_dwell(m: &mut Vec<Metric>) {
    for (set, kinds) in [("jump", JUMP), ("jump2", JUMP2)] {
        let w: [Ratio; 7] = [wrong_excl::<0>, wrong_excl::<1>, wrong_excl::<2>, wrong_excl::<3>, wrong_excl::<4>, wrong_excl::<5>, wrong_excl::<ALL>];
        let d: [Pool; 7] = [dwell::<0>, dwell::<1>, dwell::<2>, dwell::<3>, dwell::<4>, dwell::<5>, dwell::<ALL>];
        let names = JUMPS[..Jump::Null as usize].iter().map(|j| j.name()).chain(["all"]);
        for (k, name) in names.enumerate() {
            m.push(Metric { key: format!("{set}.{name}.wrong-first-excl-cont%"), kinds, ext: Ext::Ratio(w[k]), digits: 1 });
            m.extend([("mean", Stat::Mean), ("p90", Stat::Q(0.9))].map(|(q, s)| Metric { key: format!("{set}.{name}.wrong-dwell.{q}"), kinds, ext: Ext::Pool(d[k], s), digits: 0 }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_kind_pools_its_own_readings_and_all_leaves_the_nulls_out() {
        let mk = |j: Jump, follow: Option<f64>| Meas { jumps: Some(JumpM { jump: Some(j), follow, joins: 3.0, off: 1.0, ..JumpM::default() }), ..Meas::default() };
        let (skip, null_m) = (mk(Jump::Skip1, Some(500.0)), mk(Jump::Null, None));
        assert_eq!((follow::<0>(&skip, 0.0), follow::<1>(&skip, 0.0)), (Some((100.0, 1.0)), None));
        assert_eq!((follow::<ALL>(&skip, 0.0), follow::<ALL>(&null_m, 0.0)), (Some((100.0, 1.0)), None));
        assert_eq!((null(&skip).is_some(), null(&null_m).is_some()), (false, true));
        assert_eq!(time::<5>(&dummy(), &mk(Jump::Far, None)), vec![vec![3000.0]], "a miss at the window");
        assert!(cont(&null_m, |p| (p.cont_ok, p.conts)).is_none(), "no phase input, no continuation");
        let mut m = Vec::new();
        add(&mut m);
        assert_eq!(m.len(), 34);
        let cont = Meas { jumps: Some(JumpM { jump: Some(Jump::Back), wrong: true, wrong_cont: true, dwell: 250.0, ..JumpM::default() }), ..Meas::default() };
        assert_eq!((wrong::<3>(&cont, 0.0), wrong_excl::<3>(&cont, 0.0), wrong_excl::<ALL>(&skip, 0.0)), (Some((100.0, 1.0)), Some((0.0, 0.0)), Some((0.0, 1.0))));
        assert_eq!((dwell::<3>(&dummy(), &cont), dwell::<0>(&dummy(), &cont)), (vec![vec![250.0]], vec![]));
        add_dwell(&mut m);
        assert_eq!(m.len(), 34 + 42);
    }

    fn dummy() -> Out {
        Out { kind: Kind::Jump, name: String::new(), cluster: None, secs: 0.0, front_ns: 0.0, meas: vec![], common: vec![], live: vec![], mode_same: vec![], verified: (0, 0, 0), level: (0, 0, 0.0) }
    }
}
