//! `--filter`'s report: per arm the filter and CTC losses next to the tracker's wrong/min; across the arms (not the
//! `--cal` variants, named ARM@K:D) Spearman's rho of each loss against wrong/min, the per-event AUC of each loss for
//! a wrong-place episode in the next 2 s, and per event the rho across arms against the 2 s cost (3 x wrong + unlocked).
use crate::latency_filter_events::Event;
use crate::latency_filter_run::{ArmRes, Ev, ItemRes, Opts};
use crate::latency_filter_stats::{auc, boot, fmt, fmt_ci, spearman};
use anyhow::Result;
use std::fmt::Write;
use std::path::Path;

const DRAWS: usize = 300;
const REF: &str = "X6R1";

fn rate(res: &[ItemRes], a: usize, long: bool) -> f64 {
    let (w, m) = res.iter().filter(|r| r.long == long).fold((0.0, 0.0), |(w, m), r| (w + r.arms[a].wrong, m + r.arms[a].minutes));
    w / m.max(1e-9)
}

fn mean(v: impl Iterator<Item = f64>) -> Option<f64> {
    let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| s / n as f64)
}

fn evs<'a>(res: &'a [ItemRes], idx: &'a [usize], a: usize, long: Option<bool>) -> impl Iterator<Item = &'a Ev> {
    idx.iter().map(|&i| &res[i]).filter(move |r| long.is_none_or(|l| r.long == l)).flat_map(move |r| &r.arms[a].ev)
}

/// Pooled over `arms` and the items `idx`: AUC of the filter loss `o` and of the CTC loss for `label`, on events
/// with a CTC loss and of `kind` (all when None).
fn aucs(res: &[ItemRes], idx: &[usize], arms: &[usize], o: usize, kind: Option<Event>, label: fn(&Ev) -> bool) -> (Option<f64>, Option<f64>, usize, usize) {
    let (mut f, mut c, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for &a in arms {
        for e in evs(res, idx, a, None).filter(|e| e.ctc.is_some() && kind.is_none_or(|k| e.kind == k)) {
            f.push(e.loss[o]);
            c.push(e.ctc.unwrap());
            y.push(label(e));
        }
    }
    (auc(&f, &y), auc(&c, &y), y.iter().filter(|&&p| p).count(), y.len())
}

/// AUC within each arm and item (stratified Mann-Whitney: pairs inside one replay only, weighted by positives x
/// negatives), filter and CTC, for a new episode in 2 s: whether a loss finds the events that go wrong, not the items.
fn within(res: &[ItemRes], idx: &[usize], arms: &[usize], o: usize) -> (Option<f64>, Option<f64>) {
    let (mut f, mut c, mut den) = (0.0, 0.0, 0.0);
    for r in idx.iter().map(|&i| &res[i]) {
        for &a in arms {
            let e: Vec<&Ev> = r.arms[a].ev.iter().filter(|e| e.ctc.is_some()).collect();
            let y: Vec<bool> = e.iter().map(|x| x.new_wrong).collect();
            let p = y.iter().filter(|&&v| v).count();
            let w = (p * (y.len() - p)) as f64;
            let lf: Vec<f64> = e.iter().map(|x| x.loss[o]).collect();
            let lc: Vec<f64> = e.iter().map(|x| x.ctc.unwrap()).collect();
            if let (Some(af), Some(ac)) = (auc(&lf, &y), auc(&lc, &y)) {
                (f, c, den) = (f + w * af, c + w * ac, den + w);
            }
        }
    }
    if den > 0.0 { (Some(f / den), Some(c / den)) } else { (None, None) }
}

/// Mean over events whose cost differs between `arms` of rho(filter loss, cost) and rho(CTC loss, cost); the count.
fn event_rho(res: &[ItemRes], idx: &[usize], arms: &[usize], o: usize) -> (Option<f64>, Option<f64>, usize) {
    let (mut rf, mut rc) = (Vec::new(), Vec::new());
    for r in idx.iter().map(|&i| &res[i]) {
        let n = arms.iter().map(|&a| r.arms[a].ev.len()).min().unwrap_or(0);
        for k in 0..n {
            let e: Vec<&Ev> = arms.iter().map(|&a| &r.arms[a].ev[k]).collect();
            let cost: Vec<f64> = e.iter().map(|x| x.cost).collect();
            if e.iter().any(|x| x.ctc.is_none()) || cost.iter().all(|&x| x == cost[0]) {
                continue;
            }
            let lf: Vec<f64> = e.iter().map(|x| x.loss[o]).collect();
            let lc: Vec<f64> = e.iter().map(|x| x.ctc.unwrap()).collect();
            if let (Some(a), Some(b)) = (spearman(&lf, &cost), spearman(&lc, &cost)) {
                rf.push(a);
                rc.push(b);
            }
        }
    }
    (mean(rf.iter().copied()), mean(rc.iter().copied()), rf.len())
}

fn arm_line(names: &[String], res: &[ItemRes], all: &[usize], a: usize, o: usize) -> String {
    let lm = |long: bool| mean(evs(res, all, a, Some(long)).map(|e| e.loss[o]));
    let cm = |long: bool| mean(evs(res, all, a, Some(long)).filter_map(|e| e.ctc));
    let (af, ac, p, n) = aucs(res, all, &[a], o, None, |e| e.new_wrong);
    let mins: f64 = res.iter().filter(|r| r.long).map(|r| r.arms[a].minutes).sum();
    format!(
        "  {:<16} {mins:6.1} {:7.3} {:7.3}  {} {}  {} {}  {} {}  {p:4}/{n:<6}\n",
        names[a],
        rate(res, a, true),
        rate(res, a, false),
        fmt(lm(true)),
        fmt(lm(false)),
        fmt(cm(true)),
        fmt(cm(false)),
        fmt(af),
        fmt(ac)
    )
}

pub fn report(names: &[String], res: &[ItemRes], opts: &Opts) -> String {
    let base: Vec<usize> = (0..names.len()).filter(|&a| !names[a].contains('@')).collect();
    let all: Vec<usize> = (0..res.len()).collect();
    let mut s = String::new();
    let _ = writeln!(s, "filter: {} items scored ({} long), {} arms", res.len(), res.iter().filter(|r| r.long).count(), names.len());
    for (o, fo) in opts.filter.iter().enumerate() {
        let _ = writeln!(s, "== filter {fo}");
        s += "  arm                long min wr/min  amat/min  L long L amat   CTC long CTC amat  AUC filt AUC ctc  pos/events\n";
        for a in 0..names.len() {
            s += &arm_line(names, res, &all, a, o);
        }
        for (label, long) in [("long", true), ("amateur", false)] {
            let wr: Vec<f64> = base.iter().map(|&a| rate(res, a, long)).collect();
            let l: Vec<f64> = base.iter().map(|&a| mean(evs(res, &all, a, Some(long)).map(|e| e.loss[o])).unwrap_or(f64::NAN)).collect();
            let c: Vec<f64> = base.iter().map(|&a| mean(evs(res, &all, a, Some(long)).filter_map(|e| e.ctc)).unwrap_or(f64::NAN)).collect();
            let held: Option<Vec<f64>> = base.iter().map(|&a| opts.heldout.iter().find(|h| h.0 == names[a]).map(|h| h.1)).collect();
            let hr = held.as_ref().and_then(|h| spearman(h, &wr));
            let _ = writeln!(s, "  rho vs {label} wrong/min over {} arms: filter loss {}, event CTC loss {}, held-out CTC loss {}", base.len(), fmt(spearman(&l, &wr)), fmt(spearman(&c, &wr)), fmt(hr));
        }
        for (label, kind) in [("onset", Some(Event::Onset)), ("word", Some(Event::Word)), ("cold", Some(Event::Cold)), ("all", None)] {
            let (f, c, p, n) = aucs(res, &all, &base, o, kind, |e| e.new_wrong);
            let (fa, ca, pa, _) = aucs(res, &all, &base, o, kind, |e| e.any_wrong);
            let _ = writeln!(s, "  AUC {label:<5} new episode in 2 s: filter {} ctc {} ({p}/{n}) | wrong in 2 s: filter {} ctc {} ({pa})", fmt(f), fmt(c), fmt(fa), fmt(ca));
        }
        let d = |idx: &[usize]| {
            let (f, c, ..) = aucs(res, idx, &base, o, None, |e| e.new_wrong);
            Some(f? - c?)
        };
        let _ = writeln!(s, "  AUC filter - ctc (all, new episode): {} {} (items resampled)", fmt(d(&all)), fmt_ci(boot(res.len(), DRAWS, 11, d)));
        let (wf, wc) = within(res, &all, &base, o);
        let dw = |idx: &[usize]| {
            let (f, c) = within(res, idx, &base, o);
            Some(f? - c?)
        };
        let _ = writeln!(s, "  AUC within arm x item (new episode): filter {} ctc {}, diff {}", fmt(wf), fmt(wc), fmt_ci(boot(res.len(), DRAWS, 13, dw)));
        let (rf, rc, n) = event_rho(res, &all, &base, o);
        let dr = |idx: &[usize]| {
            let (f, c, _) = event_rho(res, idx, &base, o);
            Some(f? - c?)
        };
        let _ = writeln!(s, "  per-event rho across arms vs 2 s cost ({n} events with differing cost): filter {} ctc {}, diff {}", fmt(rf), fmt(rc), fmt_ci(boot(res.len(), DRAWS, 12, dr)));
        s += &calibration(names, res, &all, o);
    }
    s
}

/// Each --cal variant against its arm and X6R1: the share of the arm's excess over X6R1 it recovers.
fn calibration(names: &[String], res: &[ItemRes], all: &[usize], o: usize) -> String {
    let Some(r) = names.iter().position(|n| n == REF) else { return String::new() };
    let mut s = String::new();
    let l = |a: usize| mean(evs(res, all, a, Some(true)).map(|e| e.loss[o])).unwrap_or(f64::NAN);
    for (v, name) in names.iter().enumerate().filter(|x| x.1.contains('@')) {
        let Some(b) = names.iter().position(|n| Some(n.as_str()) == name.split('@').next()) else { continue };
        let rec = |f: &dyn Fn(usize) -> f64| (f(b) - f(v)) / (f(b) - f(r));
        let _ = writeln!(s, "  cal {name}: long wrong/min {:.3} (recovers {:+.0}% of {} - {REF}), filter loss {:.4} ({:+.0}%), amateur {:.3}", rate(res, v, true), 100.0 * rec(&|a| rate(res, a, true)), names[b], l(v), 100.0 * rec(&l), rate(res, v, false));
    }
    s
}

/// Per arm and --filter-opts, the events as filter-<arm>-<k>.tsv.
pub fn dump(dir: &Path, names: &[String], res: &[ItemRes], opts: &Opts) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    for (o, fo) in opts.filter.iter().enumerate() {
        for (a, name) in names.iter().enumerate() {
            let mut t = format!("# {fo}\nitem\tkind\tt\tctc\tloss\ttruth\tfar\tformula\tsink\tnew\tany\tcost\n");
            for r in res {
                let ArmRes { ev, .. } = &r.arms[a];
                for e in ev {
                    let m = e.mass[o];
                    let ctc = e.ctc.map_or("-".into(), |c| format!("{c:.4}"));
                    let _ = writeln!(t, "{}\t{:?}\t{:.2}\t{ctc}\t{:.4}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{:.2}", r.name, e.kind, e.t, e.loss[o], m[0], m[1], m[2], m[3], u8::from(e.new_wrong), u8::from(e.any_wrong), e.cost);
                }
            }
            std::fs::write(dir.join(format!("filter-{}-{o}.tsv", name.replace([':', '@'], "_"))), t)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(loss: f64, ctc: f64, new_wrong: bool) -> Ev {
        Ev { kind: Event::Word, t: 0.0, ctc: Some(ctc), loss: vec![loss], mass: vec![[0.0; 4]], new_wrong, any_wrong: new_wrong, cost: f64::from(u8::from(new_wrong)) }
    }

    #[test]
    fn within_item_auc_ignores_differences_between_items() {
        // Item a goes wrong at its higher losses, item b has higher losses everywhere and goes wrong at its lower ones.
        let a = ItemRes { name: "a".into(), long: true, arms: vec![ArmRes { minutes: 1.0, wrong: 1.0, ev: vec![ev(0.1, 0.5, false), ev(0.2, 0.5, true)] }] };
        let b = ItemRes { name: "b".into(), long: true, arms: vec![ArmRes { minutes: 1.0, wrong: 1.0, ev: vec![ev(0.9, 0.1, true), ev(1.0, 0.2, false), ev(1.1, 0.3, false)] }] };
        let (f, c) = within(&[a, b], &[0, 1], &[0], 0);
        assert_eq!((f, c), (Some(1.0 / 3.0), Some(1.0 / 3.0 * 0.5 + 0.0)), "weights 1 and 2, AUCs 1 and 0 (filter), 0.5 and 0 (ctc)");
    }
}
