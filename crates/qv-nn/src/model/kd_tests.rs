//! The distillation term wired through the whole model and the trainer.

use super::loss::{ctc_loss, kd_loss};
use super::layout::init_random;
use super::sub::Drop;
use super::tests::{batch, tiny};
use super::train::{Teacher, Trainer};
use super::*;
use crate::ops::Cx;
use crate::optim::AdamWConfig;
use crate::params::ParamSet;
use crate::rng::Rng;

const W: f64 = 0.5;

fn nets() -> ((Net, ParamSet), (Net, ParamSet)) {
    let (s, mut sp) = Net::new(tiny(MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted));
    init_random(&mut sp, 3);
    let (t, mut tp) = Net::new(tiny(MaskCfg::Chunk { size: 4, left: 1 }, Up::Aligned));
    init_random(&mut tp, 21);
    ((s, sp), (t, tp))
}

/// CTC + KD of the student at `p` (f64), its gradient, and the KD part alone.
fn total(s: &Net, t: &Net, p: &[f64], tp: &[f64], b: &batch::Batch, drop: Drop, grad: bool) -> (f64, Vec<f64>, f64) {
    let (cx, x) = (Cx::serial(), b.feats.iter().map(|&v| v as f64).collect::<Vec<_>>());
    let segs = b.segs();
    let mut tst = State::eval();
    t.forward(&cx, tp, &x, &segs, Drop::OFF, &mut tst);
    let mut st = State::default();
    s.forward(&cx, p, &x, &segs, drop, &mut st);
    let mut dlp = vec![0.0; st.lp.len()];
    let c = s.cfg.classes;
    let l = ctc_loss(&cx, &st.lp, c, &st.segs, &b.items, 0.5, grad.then_some(&mut dlp[..]));
    let k = kd_loss(&cx, &st.lp, &tst.lp, c, &st.segs, &b.items, W, 2, grad.then_some(&mut dlp[..]));
    let mut g = vec![0.0; p.len()];
    if grad {
        s.backward(&cx, p, &mut g, &x, &segs, drop, &mut st, &dlp);
    }
    (l.loss + k, g, k)
}

#[test]
fn ctc_plus_kd_gradients_through_the_model() {
    let ((s, sp), (t, tp)) = nets();
    let (p, tp): (Vec<f64>, Vec<f64>) = (sp.data.iter().map(|&v| v as f64).collect(), tp.data.iter().map(|&v| v as f64).collect());
    let (b, drop) = (batch(16, 4), Drop { p: 0.2, seed: 9 });
    let (l0, g, k0) = total(&s, &t, &p, &tp, &b, drop, true);
    assert!(k0 > 1e-3 && l0 > k0, "kd {k0} of {l0}");
    let at = |q: &[f64]| total(&s, &t, q, &tp, &b, drop, false).0;
    let (eps, mut rng, mut worst) = (1e-5, Rng::new(7), 0f64);
    for _ in 0..20 {
        let mut v: Vec<f64> = (0..p.len()).map(|_| rng.normal() as f64).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        let shift = |e: f64| p.iter().zip(&v).map(|(a, b)| a + e * b).collect::<Vec<_>>();
        let num = (at(&shift(eps)) - at(&shift(-eps))) / (2.0 * eps);
        let ana: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
        worst = worst.max((num - ana).abs() / num.abs().max(ana.abs()));
    }
    let (mut e2, mut n2) = (0f64, 0f64);
    for sp in &sp.specs {
        let i = sp.offset + rng.below(sp.len as u64) as usize;
        let mut q = p.clone();
        q[i] += eps;
        let hi = at(&q);
        q[i] -= 2.0 * eps;
        let num = (hi - at(&q)) / (2.0 * eps);
        e2 += (num - g[i]).powi(2);
        n2 += num * num;
    }
    let coord = (e2 / n2).sqrt();
    eprintln!("gradcheck CTC + KD: directional worst {worst:.2e}, per-tensor coordinates {coord:.2e}");
    assert!(worst < 1e-6 && coord < 1e-6, "directional {worst:e}, coordinates {coord:e}");
}

#[test]
fn trainer_distills_as_the_reference_and_weight_zero_changes_nothing() {
    let b = batch(16, 5);
    let drop = Drop { p: 0.2, seed: 4 };
    let trainer = |w: Option<f64>| {
        let ((s, sp), (t, tp)) = nets();
        let mut tr = Trainer::new(s, sp, AdamWConfig::default(), 0.5);
        tr.teacher = w.map(|w| Teacher::new(t, tp, w, 2));
        let out = tr.loss(&Cx::serial(), &b, drop, true);
        (out, tr.grads.to_vec())
    };
    let ((s, sp), (t, tp)) = nets();
    let (p, tp64): (Vec<f64>, Vec<f64>) = (sp.data.iter().map(|&v| v as f64).collect(), tp.data.iter().map(|&v| v as f64).collect());
    let (l, g, k) = total(&s, &t, &p, &tp64, &b, drop, true);
    let (out, g32) = trainer(Some(W));
    assert!((out.kd - k).abs() < 1e-5 * k && (out.loss + out.kd - l).abs() < 1e-5 * l, "kd {} vs {k}, total {} vs {l}", out.kd, out.loss + out.kd);
    let scale = g.iter().fold(0f64, |m, v| m.max(v.abs()));
    let err = g.iter().zip(&g32).fold(0f64, |m, (a, &b)| m.max((a - b as f64).abs()));
    assert!(err < 1e-4 * scale, "trainer gradient off by {err} at scale {scale}");
    let ((plain, gp), (zero, gz)) = (trainer(None), trainer(Some(0.0)));
    assert_eq!((plain.loss.to_bits(), zero.kd), (zero.loss.to_bits(), 0.0));
    assert!(gp.iter().zip(&gz).all(|(a, b)| a.to_bits() == b.to_bits()), "a zero-weight teacher moved the gradient");
}

#[test]
fn teacher_pieces_keep_the_whole_batch_bits() {
    let (_, (t, tp)) = nets();
    let b = batch(16, 6);
    let mut whole = State::eval();
    t.forward(&Cx::serial(), &tp.data, &b.feats, &b.segs(), Drop::OFF, &mut whole);
    for piece in [1, 39, 89, 4000] {
        let (t, tp) = nets().1;
        let mut te = Teacher::new(t, tp, W, 2);
        te.piece = piece;
        assert_eq!(te.run(&Cx::serial(), &b), &whole.lp[..], "piece {piece}");
    }
}
