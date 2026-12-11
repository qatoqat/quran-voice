//! What a training run draws per step: the learning rate (train.rs `lr_at`: linear warmup, then a
//! cosine to a 2% floor by step or by hours, whichever is further) and the lookahead R of the banded
//! mask, a pure function of (seed, step) so a resume draws what the uninterrupted run would.

use super::MaskCfg;
use crate::rng::{hash4, unit_f32};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Schedule {
    pub lr: f64,
    pub warmup: usize,
    pub steps: usize,
    /// Finish the decay after this many hours of training, if that comes before `steps`.
    pub anneal_hours: Option<f64>,
}

impl Schedule {
    pub fn lr_at(&self, step: usize, hours: f64) -> f64 {
        if step < self.warmup {
            return self.lr * (step + 1) as f64 / self.warmup as f64;
        }
        let mut p = (step - self.warmup) as f64 / (self.steps - self.warmup).max(1) as f64;
        if let Some(h) = self.anneal_hours {
            p = p.max(hours / h);
        }
        self.lr * (0.02 + 0.98 * 0.5 * (1.0 + (std::f64::consts::PI * p.min(1.0)).cos()))
    }
}

/// Lookaheads drawn per step with weights: `--r 1,2 --r-weights 1,1`.
#[derive(Clone, Debug, PartialEq)]
pub struct RDraw {
    pub rs: Vec<usize>,
    pub weights: Vec<f64>,
    /// The band's left context in 40 ms frames (half of it at 80 ms).
    pub w: usize,
    /// The block that looks ahead (0-based over pre, inner, post).
    pub at: usize,
}

const R_STREAM: u64 = 0x52;

impl RDraw {
    pub fn new(rs: Vec<usize>, weights: Vec<f64>, w: usize, at: usize) -> Result<RDraw, String> {
        let weights = if weights.is_empty() { vec![1.0; rs.len()] } else { weights };
        if rs.is_empty() || rs.len() != weights.len() || weights.iter().any(|&x| !x.is_finite() || x < 0.0) || weights.iter().sum::<f64>() <= 0.0 {
            return Err(format!("lookaheads {rs:?} with weights {weights:?}"));
        }
        Ok(RDraw { rs, weights, w, at })
    }

    pub fn r_at(&self, seed: u64, step: usize) -> usize {
        let u = unit_f32(hash4(seed, R_STREAM, step as u64, 0)) as f64 * self.weights.iter().sum::<f64>();
        let mut acc = 0.0;
        for (&r, &w) in self.rs.iter().zip(&self.weights) {
            acc += w;
            if u < acc {
                return r;
            }
        }
        *self.rs.last().unwrap()
    }

    pub fn mask(&self, r: usize) -> MaskCfg {
        MaskCfg::Band { w: self.w, r, at: self.at }
    }
}

/// The dropout seed of a step.
pub fn drop_seed(seed: u64, step: usize) -> u64 {
    hash4(seed, 0xD0, step as u64, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warmup_then_cosine_to_the_floor() {
        let s = Schedule { lr: 1e-4, warmup: 100, steps: 3000, anneal_hours: None };
        assert_eq!(s.lr_at(0, 0.0), 1e-6);
        assert!((s.lr_at(99, 0.0) - 1e-4).abs() < 1e-18);
        assert!((s.lr_at(100, 0.0) - 1e-4).abs() < 1e-18);
        assert!((s.lr_at(1550, 0.0) - 1e-4 * (0.02 + 0.49)).abs() < 1e-12);
        assert!((s.lr_at(3000, 0.0) - 2e-6).abs() < 1e-18);
        let h = Schedule { anneal_hours: Some(2.0), ..s };
        assert!((h.lr_at(200, 2.5) - 2e-6).abs() < 1e-18);
        assert_eq!(h.lr_at(200, 0.0), s.lr_at(200, 0.0));
    }

    #[test]
    fn r_draw_follows_its_weights_and_the_step() {
        let d = RDraw::new(vec![1, 2], vec![3.0, 1.0], 64, 9).unwrap();
        let ones = (0..4000).filter(|&s| d.r_at(7, s) == 1).count();
        assert!((2850..3150).contains(&ones), "{ones} of 4000 at R=1");
        assert_eq!((0..50).map(|s| d.r_at(7, s)).collect::<Vec<_>>(), (0..50).map(|s| d.r_at(7, s)).collect::<Vec<_>>());
        assert_ne!((0..50).map(|s| d.r_at(7, s)).collect::<Vec<_>>(), (0..50).map(|s| d.r_at(8, s)).collect::<Vec<_>>());
        assert_eq!(d.mask(2), MaskCfg::Band { w: 64, r: 2, at: 9 });
        assert!(RDraw::new(vec![1, 2], vec![1.0], 64, 9).is_err());
        assert_eq!(RDraw::new(vec![0], vec![], 64, 9).unwrap().r_at(1, 5), 0);
    }
}
