//! AdamW as Burn computes it (decoupled decay `p·(1 − lr·wd)`, bias-corrected moments,
//! `m̂/(√v̂ + ε)`), with per-tensor L2 clipping whose norms are summed in f64 over fixed chunks, so
//! a step is bit-identical for any thread count. State saves into a checkpoint for exact resume.

use crate::buf::AVec;
use crate::ckpt::Checkpoint;
use crate::params::ParamSet;
use crate::pool::{Pool, SyncPtr};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const CHUNK: usize = 1 << 14;

#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Per-tensor gradient L2 norm limit.
    pub clip: Option<f32>,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        AdamWConfig { beta1: 0.9, beta2: 0.999, eps: 1e-5, weight_decay: 1e-2, clip: Some(5.0) }
    }
}

pub struct AdamW {
    pub cfg: AdamWConfig,
    /// Steps taken.
    pub t: u64,
    m: AVec,
    v: AVec,
}

/// (tensor, start, end) pieces of at most CHUNK values, in layout order.
fn chunks(params: &ParamSet) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for (i, s) in params.specs.iter().enumerate() {
        for start in (0..s.len).step_by(CHUNK) {
            out.push((i, s.offset + start, s.offset + (start + CHUNK).min(s.len)));
        }
    }
    out
}

fn each(pool: Option<&Pool>, n: usize, f: &(dyn Fn(usize) + Sync)) {
    match pool {
        Some(p) => p.run(n, f),
        None => (0..n).for_each(f),
    }
}

/// The L2 norm of each tensor of `grads` (laid out as `params`).
pub fn grad_norms(params: &ParamSet, grads: &[f32], pool: Option<&Pool>) -> Vec<f64> {
    let parts = chunks(params);
    let sums: Vec<AtomicU64> = parts.iter().map(|_| AtomicU64::new(0)).collect();
    each(pool, parts.len(), &|c| {
        let (_, a, b) = parts[c];
        let s: f64 = grads[a..b].iter().map(|&g| g as f64 * g as f64).sum();
        sums[c].store(s.to_bits(), Relaxed);
    });
    let mut norms = vec![0f64; params.specs.len()];
    for (&(i, _, _), s) in parts.iter().zip(&sums) {
        norms[i] += f64::from_bits(s.load(Relaxed));
    }
    norms.iter().map(|s| s.sqrt()).collect()
}

impl AdamW {
    pub fn new(cfg: AdamWConfig, params: &ParamSet) -> AdamW {
        AdamW { cfg, t: 0, m: params.zeros_like(), v: params.zeros_like() }
    }

    /// One update of `params` from `grads` (same layout) at learning rate `lr`; returns the
    /// per-tensor gradient norms before clipping.
    pub fn step(&mut self, params: &mut ParamSet, grads: &[f32], lr: f32, pool: Option<&Pool>) -> Vec<f64> {
        assert_eq!(grads.len(), params.data.len(), "gradients do not match the parameter layout");
        assert_eq!(self.m.len(), params.data.len(), "optimizer state does not match the parameter layout");
        let norms = grad_norms(params, grads, pool);
        self.t += 1;
        let c = self.cfg;
        let t = self.t.min(i32::MAX as u64) as i32;
        let (bc1, bc2) = (1.0 - c.beta1.powi(t), 1.0 - c.beta2.powi(t));
        let coef: Vec<f32> = norms.iter().map(|&n| c.clip.map_or(1.0, |cl| (cl / (n as f32 + f32::MIN_POSITIVE)).min(1.0))).collect();
        let keep: Vec<f32> =
            params.specs.iter().map(|s| if s.decay { (1.0 - lr as f64 * c.weight_decay as f64) as f32 } else { 1.0 }).collect();
        let parts = chunks(params);
        let (p, m, v) = (SyncPtr(params.data.as_mut_ptr()), SyncPtr(self.m.as_mut_ptr()), SyncPtr(self.v.as_mut_ptr()));
        each(pool, parts.len(), &|ci| {
            let (i, a, b) = parts[ci];
            // SAFETY: chunks are disjoint ranges inside the three arenas, which are borrowed
            // uniquely for the whole call and all have the parameter layout's length.
            let (p, m, v) = unsafe {
                (
                    std::slice::from_raw_parts_mut(p.at(a), b - a),
                    std::slice::from_raw_parts_mut(m.at(a), b - a),
                    std::slice::from_raw_parts_mut(v.at(a), b - a),
                )
            };
            let (k, s) = (keep[i], coef[i]);
            for (((p, m), v), &g) in p.iter_mut().zip(m).zip(v).zip(&grads[a..b]) {
                let g = g * s;
                *m = *m * c.beta1 + g * (1.0 - c.beta1);
                *v = *v * c.beta2 + g * g * (1.0 - c.beta2);
                *p = *p * k - lr * ((*m / bc1) / ((*v / bc2).sqrt() + c.eps));
            }
        });
        norms
    }

    pub fn save(&self, params: &ParamSet, ck: &mut Checkpoint) {
        params.export(&self.m, "adam.m/", ck);
        params.export(&self.v, "adam.v/", ck);
        ck.set_meta("adam.t", self.t);
    }

    /// The state `save` wrote; a missing or misshapen moment is an error, never a fresh start.
    pub fn load(cfg: AdamWConfig, params: &ParamSet, ck: &Checkpoint) -> io::Result<AdamW> {
        let mut o = AdamW::new(cfg, params);
        params.import(&mut o.m, "adam.m/", ck)?;
        params.import(&mut o.v, "adam.v/", ck)?;
        o.t = ck.meta("adam.t").and_then(|t| t.parse().ok()).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no adam.t"))?;
        Ok(o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn setup() -> (ParamSet, Vec<Vec<f32>>) {
        let mut p = ParamSet::default();
        let w = p.add("w", &[200, 100], true);
        let b = p.add("b", &[37], false);
        let mut rng = Rng::new(5);
        for i in [w, b] {
            p.get_mut(i).iter_mut().for_each(|v| *v = rng.normal());
        }
        let grads = (0..4)
            .map(|s| {
                let mut g = p.zeros_like();
                let scale = if s == 1 { 10.0 } else { 0.01 };
                g.iter_mut().for_each(|v| *v = rng.normal() * scale);
                g.to_vec()
            })
            .collect();
        (p, grads)
    }

    /// Burn's formulas in f64, one tensor at a time.
    fn reference(p: &ParamSet, grads: &[Vec<f32>], lr: f64, c: AdamWConfig) -> Vec<f64> {
        let mut x: Vec<f64> = p.data.iter().map(|&v| v as f64).collect();
        let (mut m, mut v) = (vec![0f64; x.len()], vec![0f64; x.len()]);
        for (t, g) in grads.iter().enumerate() {
            let t = t as i32 + 1;
            for s in &p.specs {
                let r = s.offset..s.offset + s.len;
                let norm = g[r.clone()].iter().map(|&g| g as f64 * g as f64).sum::<f64>().sqrt();
                let coef = (c.clip.unwrap() as f64 / norm).min(1.0);
                let keep = if s.decay { 1.0 - lr * c.weight_decay as f64 } else { 1.0 };
                for j in r {
                    let gj = g[j] as f64 * coef;
                    m[j] = m[j] * c.beta1 as f64 + gj * (1.0 - c.beta1 as f64);
                    v[j] = v[j] * c.beta2 as f64 + gj * gj * (1.0 - c.beta2 as f64);
                    let mh = m[j] / (1.0 - (c.beta1 as f64).powi(t));
                    let vh = v[j] / (1.0 - (c.beta2 as f64).powi(t));
                    x[j] = x[j] * keep - lr * mh / (vh.sqrt() + c.eps as f64);
                }
            }
        }
        x
    }

    #[test]
    fn matches_reference_and_thread_count() {
        let (p0, grads) = setup();
        let c = AdamWConfig::default();
        let want = reference(&p0, &grads, 1e-3, c);
        let pool = Pool::new(4);
        let mut outs = Vec::new();
        for pool in [None, Some(&pool)] {
            let mut p = p0.clone();
            let mut o = AdamW::new(c, &p);
            let mut clipped = false;
            for g in &grads {
                clipped |= o.step(&mut p, g, 1e-3, pool).iter().any(|&n| n > 5.0);
            }
            assert!(clipped);
            let err = p.data.iter().zip(&want).map(|(&a, b)| (a as f64 - b).abs()).fold(0.0, f64::max);
            assert!(err < 1e-5, "max abs err {err}");
            outs.push(p.data.to_vec());
        }
        assert!(outs[0].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn resume_is_bit_exact() {
        let (p0, grads) = setup();
        let c = AdamWConfig::default();
        let (mut p, mut o) = (p0.clone(), AdamW::new(c, &p0));
        for g in &grads[..2] {
            o.step(&mut p, g, 2e-3, None);
        }
        let mut ck = Checkpoint::default();
        p.export(&p.data, "", &mut ck);
        o.save(&p, &mut ck);
        let mut bytes = Vec::new();
        ck.write(&mut bytes).unwrap();
        let ck = Checkpoint::read(&bytes[..]).unwrap();
        let mut q = p0.clone();
        let mut data = q.zeros_like();
        q.import(&mut data, "", &ck).unwrap();
        q.data = data;
        let mut r = AdamW::load(c, &q, &ck).unwrap();
        for g in &grads[2..] {
            o.step(&mut p, g, 2e-3, None);
            r.step(&mut q, g, 2e-3, None);
        }
        assert_eq!(r.t, 4);
        assert!(p.data.iter().zip(q.data.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        let mut empty = Checkpoint::default();
        empty.set_meta("adam.t", 3);
        assert!(AdamW::load(c, &q, &empty).is_err());
    }

    #[test]
    fn minimises_a_quadratic() {
        let mut p = ParamSet::default();
        let i = p.add("x", &[8], false);
        let target: Vec<f32> = (0..8).map(|j| j as f32 - 3.5).collect();
        let mut o = AdamW::new(AdamWConfig { weight_decay: 0.0, ..Default::default() }, &p);
        for _ in 0..3000 {
            let g: Vec<f32> = p.get(i).iter().zip(&target).map(|(x, t)| 2.0 * (x - t)).collect();
            o.step(&mut p, &g, 1e-2, None);
        }
        assert!(p.get(i).iter().zip(&target).all(|(x, t)| (x - t).abs() < 1e-2), "{:?}", p.get(i));
    }
}
