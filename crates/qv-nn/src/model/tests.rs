use super::batch::{Batch, Item};
use super::layout::init_random;
use super::loss::ctc_loss;
use super::sub::Drop;
use super::*;
use crate::ops::Cx;
use crate::pool::Pool;
use crate::real::Real;
use crate::rng::Rng;

pub(super) fn tiny(mask: MaskCfg, up: Up) -> Config {
    Config { classes: 5, n_mels: 16, d: 8, heads: 2, ff: 16, kernel: 3, n_outer: 1, n_inner: 1, channels: 2, dropout: 0.2, mask, up, rope_f32: false }
}

/// Two items: 39 fbank rows (9 frames, strict, pauses asked to be blank) and 50 rows (11 frames,
/// free edges, two clips around a pause, an unlabelled first frame).
pub(super) fn batch(n_mels: usize, seed: u64) -> Batch {
    let items = vec![
        Item { rows: 39, targets: vec![1, 2, 3], loss_from: 0, free: false, clips: vec![(0..9, 3)], blank: vec![6..7, 8..9] },
        Item { rows: 50, targets: vec![2, 4, 1, 3], loss_from: 1, free: true, clips: vec![(1..5, 2), (6..11, 2)], blank: vec![] },
    ];
    let mut r = Rng::new(seed);
    let feats = (0..89 * n_mels).map(|_| r.normal()).collect();
    Batch { n_mels, feats, items }
}

/// Loss and (optionally) its gradient in T.
fn loss_grad<T: Real>(net: &Net, cx: &Cx, p: &[T], b: &Batch, drop: Drop, grad: bool) -> (f64, Vec<T>, Vec<T>) {
    let x: Vec<T> = b.feats.iter().map(|&v| T::of(v as f64)).collect();
    let segs = b.segs();
    let mut st = State::default();
    net.forward(cx, p, &x, &segs, drop, &mut st);
    let mut dlp = vec![T::ZERO; st.lp.len()];
    let l = ctc_loss(cx, &st.lp, net.cfg.classes, &st.segs, &b.items, 0.5, grad.then_some(&mut dlp[..]));
    let mut g = vec![T::ZERO; p.len()];
    if grad {
        net.backward(cx, p, &mut g, &x, &segs, drop, &mut st, &dlp);
    }
    (l.loss, g, st.lp.into_vec())
}

#[test]
fn whole_model_gradients() {
    for (mask, up) in [(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned), (MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted)] {
        let (net, mut ps) = Net::new(tiny(mask, up));
        init_random(&mut ps, 3);
        let p: Vec<f64> = ps.data.iter().map(|&v| v as f64).collect();
        let (b, cx, drop) = (batch(16, 4), Cx::serial(), Drop { p: 0.2, seed: 9 });
        let (l0, g, _) = loss_grad(&net, &cx, &p, &b, drop, true);
        assert!(l0.is_finite() && l0 > 0.0);
        let at = |p: &[f64]| loss_grad(&net, &cx, p, &b, drop, false).0;
        let eps = 1e-5;
        let mut rng = Rng::new(7);
        let mut worst = 0f64;
        for _ in 0..20 {
            let mut v: Vec<f64> = (0..p.len()).map(|_| rng.normal() as f64).collect();
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            let shift = |s: f64| p.iter().zip(&v).map(|(a, b)| a + s * b).collect::<Vec<_>>();
            let num = (at(&shift(eps)) - at(&shift(-eps))) / (2.0 * eps);
            let ana: f64 = g.iter().zip(&v).map(|(a, b)| a * b).sum();
            worst = worst.max((num - ana).abs() / num.abs().max(ana.abs()));
        }
        // Coordinates: every parameter tensor at least once, then random ones.
        let mut coords: Vec<usize> = ps.specs.iter().map(|s| s.offset + rng.below(s.len as u64) as usize).collect();
        coords.extend((0..100).map(|_| ps.specs[rng.below(ps.specs.len() as u64) as usize].offset));
        let (mut e2, mut n2) = (0f64, 0f64);
        for &i in &coords {
            let mut q = p.clone();
            q[i] = p[i] + eps;
            let hi = at(&q);
            q[i] = p[i] - eps;
            let num = (hi - at(&q)) / (2.0 * eps);
            e2 += (num - g[i]).powi(2);
            n2 += num * num;
        }
        let coord = e2.sqrt() / n2.sqrt();
        eprintln!("gradcheck whole model {mask:?} {up:?}: directional worst {worst:.2e}, {} coordinates {coord:.2e}", coords.len());
        assert!(worst < 1e-6 && coord < 1e-6, "directional {worst:e}, coordinates {coord:e}");
    }
}

#[test]
fn batch_threads_and_items_agree() {
    let (net, mut ps) = Net::new(Config { dropout: 0.1, ..tiny(MaskCfg::Band { w: 4, r: 1, at: 0 }, Up::Shifted) });
    init_random(&mut ps, 5);
    let b = batch(16, 6);
    let pool = Pool::new(4);
    let drop = Drop { p: 0.1, seed: 3 };
    let (l1, g1, lp1) = loss_grad(&net, &Cx::serial(), &ps.data[..], &b, drop, true);
    let (l4, g4, lp4) = loss_grad(&net, &Cx::new(Some(&pool)), &ps.data[..], &b, drop, true);
    assert_eq!((l1.to_bits(), &g1, &lp1), (l4.to_bits(), &g4, &lp4), "1 and 4 threads differ");
    // Each item alone gives the bits it has inside the batch (no dropout: masks follow packed rows).
    let (_, _, whole) = loss_grad(&net, &Cx::serial(), &ps.data[..], &b, Drop::OFF, false);
    let mut st = State::eval();
    net.forward(&Cx::serial(), &ps.data[..], &b.feats, &b.segs(), Drop::OFF, &mut st);
    assert_eq!(&st.lp[..], &whole[..], "eval forward differs");
    let mut at = 0;
    for (i, it) in b.items.iter().enumerate() {
        let start: usize = b.items[..i].iter().map(|it| it.rows).sum();
        let one = Batch { n_mels: 16, feats: b.feats[start * 16..(start + it.rows) * 16].to_vec(), items: vec![it.clone()] };
        let (_, _, lp) = loss_grad(&net, &Cx::serial(), &ps.data[..], &one, Drop::OFF, false);
        assert_eq!(lp[..], whole[at..at + lp.len()], "item {i} alone differs");
        at += lp.len();
    }
}

#[test]
fn frames_and_layout() {
    assert_eq!((out_frames(35), out_frames(32 * 4 + 3), out_frames(6), out_frames(7)), (8, 32, 0, 1));
    let (net, ps) = Net::new(Config::default());
    assert_eq!(net.np.blocks.len(), 12);
    assert_eq!(ps.find("pre.0.ff1.w1.weight").map(|i| ps.specs[i].shape.clone()), Some(vec![192, 768]));
    assert_eq!(ps.find("post.2.dw.weight").map(|i| ps.specs[i].shape.clone()), Some(vec![192, 1, 15]));
    assert_eq!(ps.find("proj.weight").map(|i| ps.specs[i].shape.clone()), Some(vec![1216, 192]));
    let n = ps.count();
    assert!((10_000_000..11_000_000).contains(&n), "{n} parameters");
}

#[test]
fn training_resumes_bit_exactly() {
    use super::sched::{RDraw, Schedule, drop_seed};
    use super::train::Trainer;
    use crate::ckpt::Checkpoint;
    use crate::optim::AdamWConfig;
    let cfg = Config { dropout: 0.1, ..tiny(MaskCfg::Band { w: 4, r: 0, at: 2 }, Up::Shifted) };
    let (sched, draw) = (Schedule { lr: 1e-2, warmup: 2, steps: 6, anneal_hours: None }, RDraw::new(vec![0, 1, 2], vec![], 4, 2).unwrap());
    let new = || {
        let (net, mut ps) = Net::new(cfg);
        init_random(&mut ps, 5);
        Trainer::new(net, ps, AdamWConfig::default(), 0.5)
    };
    let run = |tr: &mut Trainer, steps: std::ops::Range<usize>| {
        for s in steps {
            tr.net.cfg.mask = draw.mask(draw.r_at(3, s));
            tr.step(&Cx::serial(), None, &batch(16, 100 + s as u64), sched.lr_at(s, 0.0) as f32, Drop { p: 0.1, seed: drop_seed(3, s) });
        }
    };
    let mut a = new();
    run(&mut a, 0..6);
    let mut b = new();
    run(&mut b, 0..3);
    let mut ck = Checkpoint::default();
    b.save(&mut ck);
    let mut bytes = Vec::new();
    ck.write(&mut bytes).unwrap();
    let mut c = new();
    c.restore(&Checkpoint::read(&bytes[..]).unwrap()).unwrap();
    run(&mut c, 3..6);
    assert!(a.params.data.iter().zip(c.params.data.iter()).all(|(x, y)| x.to_bits() == y.to_bits()), "resumed weights differ");
    assert!(a.params.data.iter().zip(new().params.data.iter()).any(|(x, y)| x != y), "training moved nothing");
    assert!(new().restore(&Checkpoint::default()).is_err());
}

#[test]
fn accumulated_step_is_the_mean_of_its_parts() {
    use super::train::Trainer;
    use crate::optim::AdamWConfig;
    let cfg = Config { dropout: 0.1, ..tiny(MaskCfg::Band { w: 4, r: 1, at: 2 }, Up::Shifted) };
    let new = || {
        let (net, mut ps) = Net::new(cfg);
        init_random(&mut ps, 5);
        Trainer::new(net, ps, AdamWConfig::default(), 0.5)
    };
    let (b1, b2) = (batch(16, 7), batch(16, 8));
    let (d1, d2) = (Drop { p: 0.1, seed: 11 }, Drop { p: 0.1, seed: 12 });
    let mut one = new();
    let l1 = one.loss(&Cx::serial(), &b1, d1, true).loss;
    let g1 = one.grads.to_vec();
    let l2 = one.loss(&Cx::serial(), &b2, d2, true).loss;
    let mean: Vec<f32> = g1.iter().zip(one.grads.iter()).map(|(a, b)| 0.5 * (a + b)).collect();
    let mut acc = new();
    let out = acc.step_accum(&Cx::serial(), None, &[(&b1, d1), (&b2, d2)], 0.0);
    assert!((out.loss.loss - 0.5 * (l1 + l2)).abs() < 1e-9, "loss {} vs {}", out.loss.loss, 0.5 * (l1 + l2));
    let scale = mean.iter().fold(0f32, |m, g| m.max(g.abs()));
    let err = mean.iter().zip(acc.grads.iter()).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(scale > 0.0 && err <= 1e-5 * scale, "max error {err} at scale {scale}");
    let (mut solo, mut part) = (new(), new());
    solo.step(&Cx::serial(), None, &b1, 1e-3, d1);
    part.step_accum(&Cx::serial(), None, &[(&b1, d1)], 1e-3);
    assert!(solo.params.data.iter().zip(part.params.data.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn wide_masks_reach_both_ways_in_every_block() {
    let w = MaskCfg::Wide { w: 64, r: 31 };
    assert_eq!(w.for_block(0, false), Mask::Band { left: 64, right: 31 });
    assert_eq!(w.for_block(4, true), Mask::Band { left: 32, right: 15 });
    assert_eq!(MaskCfg::Band { w: 64, r: 1, at: 9 }.for_block(4, true), Mask::Band { left: 32, right: 0 });
}
