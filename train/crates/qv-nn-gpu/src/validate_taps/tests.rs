use super::*;
use crate::kern::Arch;
use crate::prec::Role;
use crate::sim::Sim;
use crate::validate_model::{tiny, tiny_batch, weights};
use qv_nn::model::MaskCfg;
use qv_nn::ops::unet::Up;

fn setup() -> (Sim, Config, ParamSet, Batch) {
    let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
    (Sim::new(Arch::Sm75).unwrap(), cfg, weights(&cfg, 3), tiny_batch(cfg.n_mels, cfg.classes))
}

#[test]
fn forward_taps_cover_every_activation_and_gemm() {
    let (sim, cfg, ps, b) = setup();
    let (acts, gemms, lp) = forward(&sim, cfg, &ps, &b.feats, &b.segs(), Prec::tc_plain()).unwrap();
    assert_eq!(acts.len(), act_names(&cfg).len(), "{:?}", acts.iter().map(|d| &d.name).collect::<Vec<_>>());
    assert!(acts.iter().all(|d| d.rel_l2 < 2e-2), "{acts:#?}");
    assert!(acts.iter().any(|d| d.rel_l2 > 0.0));
    // conv1, conv2, proj, 3 blocks × 8 linears, merge; the head stays SIMT and untapped.
    assert_eq!(gemms.len(), 3 + 3 * 8 + 1);
    assert!(gemms.iter().all(|g| g.role == Role::Fwd && g.rel_l2 < 4e-3 && g.name != "head"), "{gemms:#?}");
    assert!(lp.near < 2e-2 && lp.agree == 1.0, "{lp:?}");
    let (acts, gemms, lp) = forward(&sim, cfg, &ps, &b.feats, &b.segs(), Prec::tc_plain().with(&["*"])).unwrap();
    assert!(acts.iter().all(|d| d.rel_l2 == 0.0) && gemms.is_empty() && lp.max == 0.0);
}

#[test]
fn backward_taps_and_operand_scales_keep_tiny_gradients() {
    let (sim, cfg, ps, b) = setup();
    let cx = Cx::serial();
    let fwd32 = |p: Prec| p.with(&["*:fwd"]);
    // A loss scale of 2^-24 puts every dY far below fp16's subnormals: unscaled operands flush
    // to zero, per-tensor scales recover them.
    let plain = backward(&sim, &cx, cfg, &ps, &b, 1.0, fwd32(Prec::tc_plain()), 2f32.powi(-24)).unwrap();
    assert!(plain.grads.iter().any(|d| d.rel_l2 > 0.5), "{:#?}", plain.grads);
    assert!(plain.gemms.iter().any(|g| g.zero[0] > 0.5 || g.zero[1] > 0.5));
    let scaled = backward(&sim, &cx, cfg, &ps, &b, 1.0, fwd32(Prec { scale_bwd: true, ..Prec::tc_plain() }), 2f32.powi(-24)).unwrap();
    assert!(scaled.grads.iter().all(|d| d.rel_l2 < 2e-2), "{:#?}", scaled.grads);
    assert!(scaled.gemms.iter().filter(|g| g.role != Role::Fwd).all(|g| g.zero.iter().all(|&z| z < 1e-3)), "{:#?}", scaled.gemms);
    assert_eq!(scaled.blocks.len(), cfg.blocks());
    assert!(scaled.blocks.iter().all(|d| d.rel_l2 < 2e-2), "{:#?}", scaled.blocks);
    let exact = backward(&sim, &cx, cfg, &ps, &b, 1.0, Prec::tc_plain().with(&["*"]), 1.0).unwrap();
    assert!(exact.grads.iter().all(|d| d.rel_l2 == 0.0) && exact.loss[0] == exact.loss[1]);
}
