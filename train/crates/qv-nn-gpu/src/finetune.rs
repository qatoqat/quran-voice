//! A short fine-tune A/B between GEMM policies on the same batches: the batch sampler (whole items
//! drawn from a pool, seeded by the step), labels from a model's own greedy decoding, and the
//! comparison of loss curves against the noise between two dropout seeds of the f32 path.

use qv_nn::Rng;
use qv_nn::model::{Batch, Item};
use qv_nn::ops::conv2d::out_len;

/// Items with their fbank rows.
pub struct Pool {
    pub n_mels: usize,
    pub items: Vec<(Item, Vec<f32>)>,
}

impl Pool {
    pub fn from_batches(bs: &[Batch]) -> Pool {
        let mut items = vec![];
        for b in bs {
            let mut at = 0;
            for it in &b.items {
                items.push((it.clone(), b.feats[at * b.n_mels..(at + it.rows) * b.n_mels].to_vec()));
                at += it.rows;
            }
        }
        Pool { n_mels: bs.first().map_or(80, |b| b.n_mels), items }
    }

    /// Batch `n`: items in an order seeded by `n`, taken until they hold `rows` fbank rows.
    pub fn batch(&self, n: u64, rows: usize) -> Batch {
        let mut idx: Vec<usize> = (0..self.items.len()).collect();
        Rng::new(0x5EED_0000 + n).shuffle(&mut idx);
        let mut b = Batch { n_mels: self.n_mels, ..Batch::default() };
        for i in idx {
            if b.rows() >= rows && !b.items.is_empty() {
                break;
            }
            let (it, f) = &self.items[i];
            b.items.push(it.clone());
            b.feats.extend_from_slice(f);
        }
        b
    }
}

/// Model frames (40 ms) of `rows` fbank rows.
pub fn frames(rows: usize) -> usize {
    out_len(out_len(rows))
}

/// A free-edged item over `rows` rows labelled by greedy decoding of its log-probs `lp`
/// (frames×classes, blank 0): argmax per frame, repeats merged, blanks dropped.
pub fn greedy_item(rows: usize, lp: &[f32], classes: usize) -> Item {
    let mut targets = vec![];
    let mut prev = 0;
    for f in lp.chunks(classes) {
        let a = f.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).map_or(0, |p| p.0);
        if a != 0 && a != prev {
            targets.push(a as u8);
        }
        prev = a;
    }
    let n = targets.len();
    Item { rows, targets, loss_from: 0, free: true, clips: vec![(0..lp.len() / classes, n)], blank: vec![] }
}

/// Means of `v` over consecutive windows of `w`.
pub fn windows(v: &[f64], w: usize) -> Vec<f64> {
    v.chunks(w).map(|c| c.iter().sum::<f64>() / c.len() as f64).collect()
}

pub fn rms_diff(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len().max(1) as f64).sqrt()
}

/// The A/B verdict on window means: arm `t` (same dropout seed as `a`) must sit no farther from
/// `a` than the f32 path's own seed-to-seed spread |a − b|, in rms and in the last window.
pub fn within_noise(a: &[f64], b: &[f64], t: &[f64]) -> (f64, f64, bool) {
    let (noise, dev) = (rms_diff(a, b), rms_diff(a, t));
    let last = |x: &[f64], y: &[f64]| (x.last().unwrap_or(&0.0) - y.last().unwrap_or(&0.0)).abs();
    let spread = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    (noise, dev, dev <= noise && last(a, t) <= spread)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(rows: usize) -> Item {
        Item { rows, targets: vec![1, 2], loss_from: 0, free: true, clips: vec![(0..2, 2)], blank: vec![] }
    }

    #[test]
    fn batches_are_seeded_whole_items() {
        let b = Batch { n_mels: 2, feats: (0..2 * 30).map(|v| v as f32).collect(), items: vec![item(10), item(5), item(15)] };
        let p = Pool::from_batches(&[b]);
        assert_eq!(p.items[2].1[0], 30.0);
        let (x, y) = (p.batch(3, 12), p.batch(3, 12));
        assert_eq!(x, y);
        assert!(x.rows() >= 12 && x.feats.len() == x.rows() * 2);
        assert!((0..20).any(|n| p.batch(n, 12).items != x.items), "the order changes with the step");
        assert_eq!(p.batch(0, 1).items.len(), 1);
    }

    #[test]
    fn greedy_labels_and_noise_verdict() {
        let lp = [0.0, -9.0, -9.0, -9.0, 0.0, -9.0, -9.0, 0.0, -9.0, 0.0, -9.0, -9.0, -9.0, -9.0, 0.0];
        let it = greedy_item(23, &lp, 3);
        assert_eq!((it.targets.clone(), it.clips.clone()), (vec![1, 2], vec![(0..5, 2)]));
        assert_eq!(frames(23), 5);
        let (a, b) = ([3.0, 2.0, 1.0], [3.1, 2.1, 0.9]);
        assert!(within_noise(&a, &b, &[3.05, 1.95, 1.02]).2);
        assert!(!within_noise(&a, &b, &[3.3, 2.3, 1.3]).2);
        assert_eq!(windows(&[1.0, 3.0, 5.0], 2), vec![2.0, 5.0]);
    }
}
