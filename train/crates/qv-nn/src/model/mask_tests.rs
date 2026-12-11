//! The offline teacher's two-sided mask and distillation through the model and the trainer.

use super::layout::init_random;
use super::loss::{Kd, ctc_loss, kd_loss};
use super::sub::Drop;
use super::tests::{batch, tiny};
use super::train::{Teacher, Trainer};
use super::*;
use crate::ops::{Cx, Seg};
use crate::optim::AdamWConfig;
use crate::params::ParamSet;
use crate::rng::Rng;

#[test]
fn mask_texts_round_trip_and_wide_reaches_both_ways() {
    for m in [MaskCfg::Chunk { size: 8, left: 8 }, MaskCfg::Band { w: 64, r: 1, at: 9 }, MaskCfg::Wide { w: 64, r: 31 }, MaskCfg::Full] {
        assert_eq!(MaskCfg::parse(&m.text()), Ok(m));
    }
    assert!(MaskCfg::parse("wide:64").is_err() && MaskCfg::parse("band:1:2").is_err() && MaskCfg::parse("x").is_err());
    let w = MaskCfg::Wide { w: 64, r: 31 };
    assert_eq!(w.for_block(0, false), Mask::Band { left: 64, right: 31 });
    assert_eq!(w.for_block(4, true), Mask::Band { left: 32, right: 15 });
    assert_eq!((w.for_block(0, false).span(10_000), w.for_block(4, true).span(10_000)), (96, 48));
    assert!(!w.causal() && MaskCfg::Band { w: 64, r: 1, at: 9 }.causal());
    let mut ck = Checkpoint::default();
    assert_eq!(masks_of(&ck), Ok(None));
    ck.set_meta("nn.mask", w.text());
    ck.set_meta("nn.up", up_text(Up::Aligned));
    assert_eq!(masks_of(&ck), Ok(Some((w, Up::Aligned))));
    assert_eq!(parse_up("shifted"), Ok(Up::Shifted));
}

fn lp_of(net: &Net, ps: &ParamSet, x: &[f32], rows: usize) -> Vec<f32> {
    let mut st = State::eval();
    net.forward(&Cx::serial(), &ps.data, x, &[Seg { start: 0, len: rows }], Drop::OFF, &mut st);
    st.lp.to_vec()
}

/// A wide model hears later rows (a teacher), a banded one never past its horizon; both give the
/// same frames.
#[test]
fn wide_frames_hear_the_future_band_frames_do_not() {
    let rows = 120;
    let mut r = Rng::new(5);
    let x: Vec<f32> = (0..rows * 16).map(|_| r.normal()).collect();
    let mut y = x.clone();
    y[100 * 16..].iter_mut().for_each(|v| *v += 3.0);
    let f = 10;
    for (mask, up, hears) in [(MaskCfg::Wide { w: 3, r: 2 }, Up::Aligned, true), (MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted, false)] {
        let (net, mut ps) = Net::new(tiny(mask, up));
        init_random(&mut ps, 3);
        let (a, b) = (lp_of(&net, &ps, &x, rows), lp_of(&net, &ps, &y, rows));
        assert_eq!(a.len(), out_frames(rows) * 5);
        let c = 5;
        let same = a[..(f + 1) * c].iter().zip(&b[..(f + 1) * c]).all(|(p, q)| p.to_bits() == q.to_bits());
        assert!(same, "{mask:?}: frames ≤ {f} changed with rows ≥ 100");
        let near = 22;
        let changed = a[near * c..(near + 1) * c].iter().zip(&b[near * c..]).any(|(p, q)| p.to_bits() != q.to_bits());
        assert_eq!(changed, hears, "{mask:?}: frame {near} (rows ≤ {}) vs rows ≥ 100", 4 * near + 6);
    }
}

fn nets() -> ((Net, ParamSet), (Net, ParamSet)) {
    let (s, mut sp) = Net::new(tiny(MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted));
    init_random(&mut sp, 3);
    let (t, mut tp) = Net::new(tiny(MaskCfg::Wide { w: 3, r: 2 }, Up::Aligned));
    init_random(&mut tp, 21);
    ((s, sp), (t, tp))
}

const KD: Kd = Kd { weight: 0.5, lag: 2, delay: 1 };

/// CTC + KD of the student at `p` (f64) toward the wide teacher, its gradient, and the KD part alone.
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
    let k = kd_loss(&cx, &st.lp, &tst.lp, c, &st.segs, &b.items, KD, grad.then_some(&mut dlp[..]));
    let mut g = vec![0.0; p.len()];
    if grad {
        s.backward(&cx, p, &mut g, &x, &segs, drop, &mut st, &dlp);
    }
    (l.loss + k, g, k)
}

#[test]
fn ctc_plus_kd_from_a_wide_teacher_gradients_through_the_model() {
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
    assert!(worst < 1e-4, "worst directional error {worst:.2e}");
}

/// The teacher's pieces keep its bits, the trainer's KD term is `kd_loss` on its own forward, and
/// steps toward the teacher end closer to it than the same steps on the CTC alone.
#[test]
fn trainer_distills_toward_the_teacher() {
    let ((s, sp), (t, tp)) = nets();
    let b = batch(16, 4);
    let mut teacher = Teacher::new(t, tp);
    let cx = Cx::serial();
    let whole = teacher.run(&cx, &b).to_vec();
    teacher.piece = 1;
    assert!(teacher.run(&cx, &b).iter().zip(&whole).all(|(a, w)| a.to_bits() == w.to_bits()), "pieces change the teacher's bits");
    let kd_now = |tr: &Trainer| {
        let mut st = State::default();
        tr.net.forward(&cx, &tr.params.data, &b.feats, &b.segs(), Drop::OFF, &mut st);
        kd_loss(&cx, &st.lp, &whole, 5, &st.segs, &b.items, KD, None)
    };
    let mut tr = Trainer::new(s, sp.clone(), AdamWConfig::default(), 0.5);
    let mut control = Trainer::new(Net::new(tr.net.cfg).0, sp, AdamWConfig::default(), 0.5);
    tr.kd = Some(KD);
    let k0 = kd_now(&tr);
    let first = tr.step_kd(&cx, None, &[(&b, Drop::OFF)], &[&whole], 3e-3);
    assert!((first.loss.kd - k0).abs() < 1e-9 * k0.max(1.0), "{} vs {k0}", first.loss.kd);
    assert_eq!(control.step_kd(&cx, None, &[(&b, Drop::OFF)], &[&whole], 3e-3).loss.kd, 0.0, "no kd config, no kd term");
    for _ in 0..30 {
        tr.step_kd(&cx, None, &[(&b, Drop::OFF)], &[&whole], 3e-3);
        control.step(&cx, None, &b, 3e-3, Drop::OFF);
    }
    let (k, kc) = (kd_now(&tr), kd_now(&control));
    assert!(k < k0 && k < 0.9 * kc, "kd {k0} -> {k}, without the term {kc}");
}
