//! An item's posterior streams in the matrix, and per arm source: the model step a display waits for, the replay,
//! and the model's cost.
use crate::latency_arms::{Arm, Src};
use crate::latency_gate as gate;
use crate::latency_hybrid::{self as hybrid, Feed};
use crate::latency_matrix::Setup;
use crate::latency_oracle::{self as oracle, Counts, Truth};
use crate::latency_replay::{Display, Row, Trace, follow_law_hooked, follow_law_with};
use qv_track::{Chain, Tracker};

/// Energy and voice level per frame.
type Levels<'a> = (&'a [f32], &'a [f32]);
/// Called after each frame with its index and the tracker.
pub type Seen<'a> = &'a mut dyn FnMut(usize, &Tracker);

pub struct Streams<'a> {
    pub chain: &'a Chain,
    /// The item's name (latency_pd's trace).
    pub name: &'a str,
    pub setup: &'a Setup,
    pub piece: usize,
    pub n: usize,
    pub t8: &'a [Row],
    pub t4: &'a [Row],
    pub s8: &'a [Vec<Row>],
    pub s4: &'a [Vec<Row>],
    pub posts: &'a [Vec<Row>],
    /// A gated post-arm's fast rows (latency_gate), None for the others.
    pub fast: &'a [Option<Vec<Row>>],
    pub lv8: Levels<'a>,
    pub lv4: Levels<'a>,
    /// Model ns and steps of each grid's streams (the block stream first).
    pub ns8: &'a [u64],
    pub st8: &'a [usize],
    pub ns4: &'a [u64],
    pub st4: &'a [usize],
}

fn sum(v: &[u64]) -> f64 {
    v.iter().sum::<u64>() as f64
}

impl Streams<'_> {
    /// An oracle's or an M1 arm's base, any other source itself.
    fn base(&self, src: Src) -> Src {
        match src {
            Src::Oracle(i) => self.setup.oracles[i].base,
            Src::Pd(i) => self.setup.pds[i].base,
            _ => src,
        }
    }

    /// The model step (s) a microphone listener waits for.
    pub fn compute(&self, src: Src) -> f32 {
        let step = |ns: &[u64], st: &[usize]| (sum(ns) / 1e9 / st.iter().sum::<usize>().max(1) as f64) as f32;
        match self.base(src) {
            Src::C8 | Src::Hybrid => step(&self.ns8[..1], &self.st8[..1]),
            Src::C4 => step(&self.ns4[..1], &self.st4[..1]),
            Src::S8(_) => step(self.ns8, self.st8),
            Src::S4(_) => step(self.ns4, self.st4),
            Src::Post(i) | Src::Gated(i) => (self.setup.posts[i].step_ms / 1000.0) as f32,
            Src::Oracle(_) | Src::Pd(_) => unreachable!("an oracle's base is no oracle"),
        }
    }

    /// Model ns and steps.
    pub fn cost(&self, src: Src) -> (f64, f64) {
        let steps = |st: &[usize]| st.iter().sum::<usize>() as f64;
        match self.base(src) {
            Src::C8 => (self.ns8[0] as f64, self.st8[0] as f64),
            Src::C4 => (self.ns4[0] as f64, self.st4[0] as f64),
            Src::S8(_) => (sum(self.ns8), steps(self.st8)),
            Src::S4(_) => (sum(self.ns4), steps(self.st4)),
            Src::Hybrid => (self.ns8[0] as f64 + sum(self.ns4), (self.st8[0] + self.st4.iter().sum::<usize>()) as f64),
            Src::Post(i) | Src::Gated(i) => (self.setup.posts[i].step_ms * 1e6 * self.posts[i].len() as f64, self.posts[i].len() as f64),
            Src::Oracle(_) | Src::Pd(_) => unreachable!("an oracle's base is no oracle"),
        }
    }

    /// A follow_law source's rows and levels (None: the hybrid's two streams).
    fn rows(&self, src: Src) -> Option<(&[Row], Levels<'_>)> {
        match self.base(src) {
            Src::C8 => Some((self.t8, self.lv8)),
            Src::C4 => Some((self.t4, self.lv4)),
            Src::S8(r) => Some((&self.s8[r - 1], self.lv8)),
            Src::S4(r) => Some((&self.s4[r - 1], self.lv4)),
            Src::Post(i) => Some((&self.posts[i], self.lv8)),
            Src::Hybrid | Src::Oracle(_) | Src::Gated(_) | Src::Pd(_) => None,
        }
    }

    /// Arm `a`'s replay shown as `d`, `seen` after each frame (not for the hybrid), and an oracle's counts.
    pub fn replay(&self, a: &Arm, d: Display, truth: Option<&Truth>, seen: Option<Seen>) -> Option<(Trace, Option<Counts>)> {
        let feed = (self.piece, self.n, d);
        if let Src::Gated(i) = a.src {
            let (p, fast) = (&self.setup.posts[i], self.fast[i].as_deref().expect("a gated arm's fast rows"));
            let mut none = |_: usize, _: &Tracker| {};
            let tr = gate::follow(self.chain, (fast, &self.posts[i]), self.lv8, (p.gate.as_ref().unwrap(), p.r), feed, seen.unwrap_or(&mut none));
            return Some((tr, None));
        }
        let Some((rows, lv)) = self.rows(a.src) else {
            return seen.is_none().then(|| (hybrid::follow(self.chain, (self.t8, &self.s4[2]), self.lv8, (a.law, 3), &Feed { piece: self.piece, heard_all: self.n, display: d }), None));
        };
        let mut none = |_: usize, _: &Tracker| {};
        let seen = seen.unwrap_or(&mut none);
        Some(match a.src {
            Src::Oracle(i) => {
                let (tr, c) = oracle::follow(self.chain, rows, lv, a.law, feed, (&self.setup.oracles[i], truth), seen);
                (tr, Some(c))
            }
            Src::Pd(i) => {
                let (tr, c) = crate::latency_pd::follow(self.chain, rows, lv, a.law, feed, (&self.setup.pds[i], truth, &format!("{}\t{:?}\t{}", a.name, d, self.name)), seen);
                (tr, Some(c))
            }
            _ if a.ant_tent || a.blank.is_some() => {
                let on = |f: usize, _: f32, tk: &mut Tracker, _: &Row| {
                    if f == 0 {
                        if a.ant_tent {
                            tk.set_ant_tent(true);
                        }
                        crate::banded::set_blank(tk, a.blank);
                    }
                    None
                };
                (follow_law_hooked(self.chain, rows, lv, a.law, feed, on, seen), None)
            }
            _ => (follow_law_with(self.chain, rows, lv, a.law, feed, seen), None),
        })
    }
}
