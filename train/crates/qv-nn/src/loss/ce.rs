//! Masked cross-entropy: only listed (row, class) targets count, e.g. a pause's blank frames or the
//! onset frame of a first unit after a pause.

use crate::real::Real;

#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub row: usize,
    pub class: usize,
    pub weight: f64,
}

/// −Σ weight·lp[row, class]; adds −weight at each target into `dlp` (so dz = weight·(p − onehot)).
pub fn ce<T: Real>(lp: &[T], c: usize, targets: &[Target], dlp: Option<&mut [T]>) -> f64 {
    let loss = targets.iter().map(|t| -t.weight * lp[t.row * c + t.class].f64()).sum();
    if let Some(dlp) = dlp {
        for t in targets {
            dlp[t.row * c + t.class] -= T::of(t.weight);
        }
    }
    loss
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};
    use crate::ops::Cx;
    use crate::ops::softmax::{log_softmax_bwd, log_softmax_fwd};

    fn case<T: Real>() {
        let (rows, c) = (12, 6);
        let targets = [Target { row: 0, class: 0, weight: 1.0 }, Target { row: 5, class: 3, weight: 0.1 }, Target { row: 5, class: 0, weight: 0.7 }, Target { row: 11, class: 5, weight: 2.0 }];
        let loss = |cx: &Cx, z: &[T], dz: Option<&mut [T]>| {
            let mut lp = vec![T::ZERO; rows * c];
            log_softmax_fwd(cx, z, c, &mut lp);
            let mut dlp = vec![T::ZERO; rows * c];
            let l = ce(&lp, c, &targets, Some(&mut dlp));
            if let Some(dz) = dz {
                log_softmax_bwd(cx, &lp, c, &dlp, dz);
            }
            vec![T::of(l)]
        };
        let fwd = |cx: &Cx, v: &[Vec<T>]| loss(cx, &v[0], None);
        let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
            let mut dz = vec![T::ZERO; rows * c];
            loss(cx, &v[0], Some(&mut dz));
            dz.iter_mut().for_each(|g| *g *= dy[0]);
            vec![dz]
        };
        grad_check("masked ce", &[randn(rows * c, 1.5, 81)], &[0], &fwd, &bwd);
    }

    #[test]
    fn ce_gradients() {
        case::<f64>();
        case::<f32>();
    }
}
