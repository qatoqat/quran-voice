use super::*;
use crate::kern::Arch;
use crate::sim::Sim;

fn all_ok(what: &str, r: &[Report]) {
    let bad: Vec<_> = r.iter().filter(|r| !r.ok).collect();
    assert!(bad.is_empty(), "{what}: {} of {} failed: {bad:#?}", bad.len(), r.len());
}

fn net(arch: Arch, path: Path, mask: MaskCfg, up: Up) -> Vec<Report> {
    let sim = Sim::new(arch).unwrap();
    let cfg = tiny(mask, up);
    let b = tiny_batch(cfg.n_mels, cfg.classes);
    net_parity(&sim, &Cx::serial(), path, cfg, &weights(&cfg, 3), &b.feats, &b.segs(), Drop { p: 0.1, seed: 4 }, 0.01).unwrap()
}

#[test]
fn chunked_network_equals_qv_nn_bitwise() {
    all_ok("chunk", &net(Arch::Sm60, Path::Simt, MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned));
}

#[test]
fn wide_aligned_network_equals_qv_nn_bitwise() {
    all_ok("wide", &net(Arch::Sm60, Path::Simt, MaskCfg::Wide { w: 3, r: 2 }, Up::Aligned));
}

#[test]
fn distillation_step_matches_qv_nn() {
    let kd = qv_nn::model::loss::Kd { weight: 0.5, lag: 2, delay: 1 };
    let (cfg, tcfg) = (tiny(MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted), tiny(MaskCfg::Wide { w: 3, r: 2 }, Up::Aligned));
    let b = tiny_batch(cfg.n_mels, cfg.classes);
    for (arch, path) in [(Arch::Sm60, Path::Simt), (Arch::Sm75, Path::Tc)] {
        let sim = Sim::new(arch).unwrap();
        all_ok(&format!("kd {path:?}"), &kd_parity(&sim, path, cfg, &weights(&cfg, 5), tcfg, &weights(&tcfg, 6), &b, kd).unwrap());
    }
}

#[test]
fn banded_shifted_network_equals_qv_nn_bitwise() {
    all_ok("band", &net(Arch::Sm60, Path::Simt, MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted));
}

#[test]
fn tensor_core_network_stays_close() {
    let r = net(Arch::Sm75, Path::Tc, MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
    all_ok("tc", &r);
    assert!(summary(&r, "grad").2.unwrap().err > 0.0, "fp16 operands must change something");
}

#[test]
fn training_step_equals_qv_nn_bitwise() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
    let b = tiny_batch(cfg.n_mels, cfg.classes);
    let r = step_parity(&sim, &Cx::serial(), cfg, &weights(&cfg, 5), &b, 1e-3, 1.0, Drop { p: 0.1, seed: 6 }).unwrap();
    all_ok("step", &r);
    let r = trainer_parity(&sim, None, Path::Simt, cfg, &weights(&cfg, 5), &b, 1e-3, 1.0).unwrap();
    all_ok("trainer", &r);
}

#[test]
fn tensor_core_training_step_stays_close() {
    let sim = Sim::new(Arch::Sm75).unwrap();
    let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
    let b = tiny_batch(cfg.n_mels, cfg.classes);
    let r = trainer_parity(&sim, None, Path::Tc, cfg, &weights(&cfg, 5), &b, 1e-3, 1.0).unwrap();
    for p in ["norms", "grad", "adam.m/", "adam.v/", "update/lr"] {
        let (_, _, w) = summary(&r, p);
        eprintln!("tc trainer {p}: worst {:?} {:.3e}", w.map(|w| &w.name), w.map_or(0.0, |w| w.err));
    }
    all_ok("tc trainer", &r);
}


/// G-B's real shapes (d 192, dh 48, ff 768, 12 blocks, 64 channels, 80 mels): about a minute on
/// the interpreter in release, so run on demand with `--ignored`.
#[test]
#[ignore]
fn gb_shaped_step_equals_qv_nn_bitwise() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let cfg = Config::default();
    let b = tiny_batch(cfg.n_mels, cfg.classes);
    let r = step_parity(&sim, &Cx::serial(), cfg, &weights(&cfg, 8), &b, 1e-4, 1.0, Drop { p: 0.1, seed: 9 }).unwrap();
    all_ok("gb step", &r);
}
