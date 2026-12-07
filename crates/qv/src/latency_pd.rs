//! The matrix's M1 arms (docs/latency/round1.md, step 4): a base arm's posteriors replayed through Follow with the
//! tracker's prompted decisions (qv_track::hyp::pd) switched on for this arm alone. They count as the oracles do
//! (landings, vetoes and the right places vetoed, escapes) plus the frames a lock was shown Tentative as lost.
//! QV_PD_TRACE=1 writes every session's decision to stderr with the truth's verdict on it (`pd` lines), for tuning on
//! dev.
use crate::latency_arms::{Arm, PostArm, Src};
use crate::latency_oracle::{Counts, Truth};
use crate::latency_replay::{Display, Law, Row, Trace, follow_law_hooked};
use crate::listen::last_sample;
use qv_track::hyp::pd::{Decision, Opts};
use qv_track::{Chain, State, Tracker};
use std::cell::RefCell;

#[derive(Clone)]
pub struct Spec {
    pub opts: Opts,
    pub base: Src,
}

/// `--pd NAME=SPEC[/BASE]`: SPEC as qv_track's pd::Opts (land@..+veto@..+lost@..+escape@..), BASE a `--post-arm` or
/// A1 (the first post-arm when left out). Each becomes arm NAME after `arms`, replaying the base's posteriors.
pub fn add(specs: &[String], arms: &mut Vec<Arm>, posts: &[PostArm]) -> Result<Vec<Spec>, String> {
    let mut out = Vec::new();
    for s in specs {
        let bad = |why: &str| format!("--pd {s}: {why}");
        let (name, rest) = s.split_once('=').ok_or_else(|| bad("NAME=SPEC[/BASE]"))?;
        let (spec, base) = rest.split_once('/').map_or((rest, None), |(a, b)| (a, Some(b)));
        let opts: Opts = spec.parse().map_err(|e: String| bad(&e))?;
        if arms.iter().any(|a| a.name == name) {
            return Err(bad("the name is taken"));
        }
        let bname = base.or(posts.first().map(|p| p.name.as_str())).unwrap_or("A1");
        let at = arms.iter().position(|a| a.name == bname && !a.ant_tent && a.blank.is_none() && matches!(a.src, Src::C8 | Src::Post(_))).ok_or_else(|| bad(&format!("no c8 or post arm {bname}")))?;
        let b = arms[at].clone();
        let name: &'static str = Box::leak(name.to_string().into_boxed_str());
        let note: &'static str = Box::leak(format!("prompted decisions {opts} on {bname}'s posteriors (M1)").into_boxed_str());
        arms.push(Arm { name, src: Src::Pd(out.len()), note, reuse: None, ..b });
        out.push(Spec { opts, base: b.src });
    }
    Ok(out)
}

struct Run<'a> {
    chain: &'a Chain,
    truth: Option<&'a Truth>,
    label: &'a str,
    trace: bool,
    vetoed: bool,
    escaping: bool,
    counts: Counts,
}

impl Run<'_> {
    fn after(&mut self, f: usize, t: f32, tk: &Tracker) {
        let e = tk.pd_events();
        self.counts.landed += u32::from(e.landed);
        self.counts.escapes += u32::from(e.escaping && !self.escaping);
        self.escaping = e.escaping;
        self.counts.lost += u32::from(e.lost && tk.lost());
        let heard = (last_sample(f + 1) as f32 / 16000.0).min(t);
        let now = self.truth.and_then(|tr| tr.now(self.chain, heard, t));
        let shown = tk.current();
        let right = |w: u32| now.as_ref().map(|n| !n.wrong(w));
        if e.vetoed && !self.vetoed {
            self.counts.vetoes += 1;
            self.counts.veto_wrong += u32::from(shown.and_then(|p| right(p.word)).unwrap_or(false));
        }
        self.vetoed = e.vetoed;
        if self.trace {
            for d in tk.pd_decisions() {
                self.line(f, t, tk, d, &right);
            }
        }
    }

    /// pd ITEM FRAME T OPEN FRAMES MARGIN LLR KIND BEST_OK ALT-CONT ALT_OK STATE SHOWN_OK FILTER_OK (ok: 1/0, -: no truth).
    fn line(&self, f: usize, t: f32, tk: &Tracker, d: &Decision, right: &dyn Fn(u32) -> Option<bool>) {
        let ch = self.chain;
        let ok = |w: Option<u32>| w.and_then(right).map_or("-", |b| if b { "1" } else { "0" });
        let word = |p: usize| ch.word[p.min(ch.len() - 1)];
        let shown = tk.current();
        let alt = d.alt.as_ref().map_or((f32::NAN, None), |a| (a.1 - d.cont, a.0.first().map(|&p| word(p))));
        let state = shown.map_or("none".into(), |p| format!("{:?}", p.state));
        eprintln!(
            "pd\t{}\t{f}\t{t:.2}\t{}\t{}\t{:.3}\t{:.4}\t{:?}\t{}\t{:.3}\t{}\t{state}\t{}\t{}",
            self.label,
            u8::from(d.open),
            d.frames,
            d.best.2 - d.second,
            d.llr(),
            d.best.0,
            ok(Some(word(d.best.3))),
            alt.0,
            ok(alt.1),
            ok(shown.filter(|p| p.state == State::Locked).map(|p| p.word)),
            ok(Some(tk.best_word())),
        );
    }
}

/// `spec` over `rows` released by `law`, the truth read from `truth` (the counts' verdicts and the trace); `seen` as
/// follow_law_with's.
pub fn follow(chain: &Chain, rows: &[Row], levels: (&[f32], &[f32]), law: Law, feed: (usize, usize, Display), (spec, truth, label): (&Spec, Option<&Truth>, &str), mut seen: impl FnMut(usize, &Tracker)) -> (Trace, Counts) {
    let trace = std::env::var("QV_PD_TRACE").is_ok_and(|v| v != "0");
    let run = RefCell::new(Run { chain, truth, label, trace, vetoed: false, escaping: false, counts: Counts::default() });
    let t = RefCell::new(0.0f32);
    let tr = follow_law_hooked(
        chain,
        rows,
        levels,
        law,
        feed,
        |f, at, tk, _| {
            if f == 0 {
                tk.set_pd(spec.opts);
            }
            *t.borrow_mut() = at;
            None
        },
        |f, tk| {
            run.borrow_mut().after(f, *t.borrow(), tk);
            seen(f, tk);
        },
    );
    (tr, run.into_inner().counts)
}

#[cfg(test)]
#[path = "latency_pd_tests.rs"]
mod tests;
