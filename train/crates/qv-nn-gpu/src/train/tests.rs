use super::*;
use crate::kern::Arch;
use crate::sim::Sim;
use crate::validate_model::{tiny, tiny_batch, weights};
use qv_nn::model::{MaskCfg, Net};
use qv_nn::ops::unet::Up;

#[test]
fn checkpoints_round_trip_with_qv_nn() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
    let (b, cx) = (tiny_batch(cfg.n_mels, cfg.classes), Cx::serial());
    let mut tr = Trainer::new(&sim, cfg, weights(&cfg, 2), AdamWConfig::default(), 1.0, Path::Simt, None).unwrap();
    tr.step(&cx, &b, 1e-3, Drop::OFF).unwrap();
    let mut ck = Checkpoint::default();
    tr.save(&mut ck).unwrap();
    let (net, ps) = Net::new(cfg);
    let mut cpu = qv_nn::model::train::Trainer::new(net, ps, AdamWConfig::default(), 1.0);
    cpu.restore(&ck).unwrap();
    assert_eq!(cpu.opt.t, 1);
    assert!(cpu.params.data.iter().zip(&tr.weights().unwrap()).all(|(a, b)| a.to_bits() == b.to_bits()));
    cpu.step(&cx, None, &b, 1e-3, Drop::OFF);
    tr.step(&cx, &b, 1e-3, Drop::OFF).unwrap();
    assert!(cpu.params.data.iter().zip(&tr.weights().unwrap()).all(|(a, b)| a.to_bits() == b.to_bits()), "moments restored exactly");
    let mut ck2 = Checkpoint::default();
    cpu.save(&mut ck2);
    let mut tr2 = Trainer::new(&sim, cfg, weights(&cfg, 9), AdamWConfig::default(), 1.0, Path::Simt, None).unwrap();
    tr2.restore(&ck2).unwrap();
    assert_eq!(tr2.t, 2);
    assert_eq!(tr2.weights().unwrap(), tr.weights().unwrap());
    assert!(tr2.restore(&Checkpoint::default()).is_err());
}

#[test]
fn overflowing_gradients_skip_the_step_and_halve_the_scale() {
    let sim = Sim::new(Arch::Sm75).unwrap();
    let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
    let b = tiny_batch(cfg.n_mels, cfg.classes);
    let mut tr = Trainer::new(&sim, cfg, weights(&cfg, 2), AdamWConfig::default(), 1.0, Path::Tc, None).unwrap();
    tr.scale = 2f32.powi(120);
    let before = tr.weights().unwrap();
    let out = tr.step(&Cx::serial(), &b, 1e-3, Drop::OFF).unwrap();
    assert!(out.norms.is_empty() && tr.t == 0 && tr.scale == 2f32.powi(119) && tr.skipped == 1);
    assert_eq!(tr.weights().unwrap(), before);
    tr.scale = 2048.0;
    tr.step(&Cx::serial(), &b, 1e-3, Drop::OFF).unwrap();
    let mut ck = Checkpoint::default();
    tr.save(&mut ck).unwrap();
    let mut tr2 = Trainer::new(&sim, cfg, weights(&cfg, 3), AdamWConfig::default(), 1.0, Path::Tc, None).unwrap();
    tr2.restore(&ck).unwrap();
    assert_eq!((tr2.scale, tr2.clean, tr2.skipped, tr2.t), (2048.0, 1, 1, 1), "the loss scale state resumes");
}

#[test]
fn device_ctc_trainer_matches_the_host_loss() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
    let (b, cx) = (tiny_batch(cfg.n_mels, cfg.classes), Cx::serial());
    let run = |dev: bool| {
        let mut tr = Trainer::new(&sim, cfg, weights(&cfg, 2), AdamWConfig::default(), 0.5, Path::Simt, None).unwrap();
        tr.ctc_dev = dev;
        let out = tr.loss(&cx, &b, Drop { p: 0.1, seed: 3 }, true).unwrap();
        (out, tr.grads().unwrap())
    };
    let ((h, gh), (d, gd)) = (run(false), run(true));
    assert!((h.loss - d.loss).abs() <= 1e-9 * h.loss.abs() && h.aligned == d.aligned && h.heard == d.heard, "{h:?} vs {d:?}");
    let r = crate::validate_ops::compare("grads", &gd, &gh, crate::validate_ops::Tol::RelL2(1e-6));
    assert!(r.ok, "{r:?}");
}

#[test]
fn accumulated_steps_equal_qv_nn_bitwise() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let cfg = tiny(MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted);
    let (a, cx) = (tiny_batch(cfg.n_mels, cfg.classes), Cx::serial());
    let mut b = a.clone();
    b.feats.iter_mut().for_each(|v| *v = -0.5 * *v);
    let parts = [(&a, Drop { p: 0.1, seed: 4 }), (&b, Drop { p: 0.1, seed: 5 })];
    let (net, ps) = Net::new(cfg);
    let mut cpu = qv_nn::model::train::Trainer::new(net, ps, AdamWConfig::default(), 0.5);
    cpu.params.data.copy_from_slice(&weights(&cfg, 2).data);
    let mut tr = Trainer::new(&sim, cfg, weights(&cfg, 2), AdamWConfig::default(), 0.5, Path::Simt, None).unwrap();
    for _ in 0..2 {
        let want = cpu.step_accum(&cx, None, &parts, 1e-3);
        let got = tr.step_accum(&cx, &parts, 1e-3).unwrap();
        assert_eq!(got.loss.loss.to_bits(), want.loss.loss.to_bits());
        assert!(cpu.params.data.iter().zip(&tr.weights().unwrap()).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    let sim75 = Sim::new(Arch::Sm75).unwrap();
    let mut tc = Trainer::new(&sim75, cfg, weights(&cfg, 2), AdamWConfig::default(), 0.5, Path::Tc, None).unwrap();
    let one = tc.loss(&cx, &a, parts[0].1, true).unwrap();
    let g1 = tc.grads().unwrap();
    tc.step_accum(&cx, &[parts[0], parts[0]], 1e-3).unwrap();
    let r = crate::validate_ops::compare("twice", &tc.grads().unwrap(), &g1, crate::validate_ops::Tol::RelL2(1e-6));
    assert!(tc.ctc_dev && one.aligned > 0 && r.ok, "{r:?}");
}

/// Launches per G-B-shaped training step (tiny batch) by kernel family, on the interpreter:
/// `cargo test --release -p qv-nn-gpu launch_census -- --ignored --nocapture`.
#[test]
#[ignore]
fn launch_census() {
    for (arch, path) in [(Arch::Sm60, Path::Simt), (Arch::Sm75, Path::Tc)] {
        let sim = Sim::new(arch).unwrap();
        let cfg = qv_nn::model::Config::default();
        let b = tiny_batch(cfg.n_mels, cfg.classes);
        let mut tr = Trainer::new(&sim, cfg, weights(&cfg, 8), AdamWConfig::default(), 1.0, path, Some(1024)).unwrap();
        sim.profile(true).unwrap();
        tr.step(&Cx::serial(), &b, 1e-4, Drop { p: 0.1, seed: 9 }).unwrap();
        let rep = sim.profile_report().unwrap();
        let mut by = std::collections::BTreeMap::<String, usize>::new();
        for (k, n, _) in &rep {
            *by.entry(k.split('_').next().unwrap().to_string()).or_default() += n;
        }
        eprintln!("{path:?} (CTC on device: {}): {} launches {by:?}", tr.ctc_dev, by.values().sum::<usize>());
    }
}
