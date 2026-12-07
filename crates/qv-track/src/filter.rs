//! The forward step's arithmetic for a filter outside the tracker (`bench-latency --filter`, N1a): chain positions
//! classed as the tracker classes them, a frame's emission per class, and `step::dense` with the weights a replay
//! recorded (`Tracker::weights`).
use crate::{C, Chain, step};

/// One frame's flow weights as `Tracker::push_frame` set them (lt: the jump mass; the flow keeps 1 − lt).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Weights {
    pub q: f32,
    pub w_stay: f32,
    pub adv: f32,
    pub lt: f32,
    pub eps: f32,
    pub opt_skip: f32,
    pub free_opt: bool,
}

impl Weights {
    /// `temper(x)`: x as the tracker weighs an emission under evidence quality q.
    pub fn temper(&self, x: f32) -> f32 {
        self.q * x + (1.0 - self.q) / C as f32
    }

    fn step(&self, blank: f32) -> step::Step {
        let a = self.adv;
        let skip4 = if self.free_opt { a } else { 0.0 };
        step::Step { q: self.q, blank, eps: self.eps, w_stay: self.w_stay, adv: a, skip2: [0.1 * a, self.opt_skip * a], skip3: [0.02 * a, self.opt_skip * a], skip4, keep: 1.0 - self.lt }
    }
}

/// A sequence of chain positions with gaps (None: nothing flows in or out), each classed by (unit, second unit) and
/// the run of optional units directly before it, as `Tracker::new` classes the chain.
pub struct Graph {
    pub pos: Vec<Option<usize>>,
    pub cls: Vec<u8>,
    pub classes: Vec<(u8, u8)>,
}

impl Graph {
    /// `pos` must start with 4 gaps (`dense` reads 4 back).
    pub fn new(ch: &Chain, pos: Vec<Option<usize>>) -> Graph {
        assert!(pos.len() >= 4 && pos[..4].iter().all(Option::is_none), "a graph opens with 4 gaps");
        let mut classes: Vec<(u8, u8)> = vec![(0, 0)];
        let cls = (0..pos.len())
            .map(|i| {
                let Some(j) = pos[i] else { return 0 };
                let key = (ch.unit[j], ch.alt[j]);
                let c = classes.iter().position(|&k| k == key).unwrap_or_else(|| {
                    classes.push(key);
                    classes.len() - 1
                });
                assert!(c < 64, "more than 63 (unit, second unit) pairs");
                let run = (1..=3).take_while(|&k| i >= k && pos[i - k].is_some_and(|p| p + k == j && ch.opt[p])).count() as u8;
                c as u8 | run << 6
            })
            .collect();
        Graph { pos, cls, classes }
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// The emission of each class under probabilities `p` (class 0, the gaps', emits nothing).
    pub fn emissions(&self, p: &[f32]) -> [f32; 64] {
        let mut em = [0f32; 64];
        for (e, &(u, al)) in em.iter_mut().zip(&self.classes).skip(1) {
            *e = p[u as usize] + if al > 0 { p[al as usize] } else { 0.0 };
        }
        em
    }

    /// The flow of one frame into `out` (the graph's length): `step::dense` over every position, then nothing in the
    /// gaps. `blank`: the frame's blank probability.
    pub fn flow(&self, out: &mut [f32], alpha: &[f32], em: &[f32; 64], blank: f32, w: &Weights) {
        out[..4].fill(0.0);
        step::dense(step::Isa::detect(), &mut out[4..], alpha, &self.cls[4..], em, &w.step(blank));
        for (o, p) in out.iter_mut().zip(&self.pos) {
            if p.is_none() {
                *o = 0.0;
            }
        }
    }
}

#[cfg(test)]
#[path = "filter_tests.rs"]
mod tests;
