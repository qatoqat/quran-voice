use crate::gemm::Path;
use crate::kern::Arch;
use crate::sim::Sim;

fn run(arch: Arch, path: Path) {
    let sim = Sim::new(arch).unwrap();
    let mut r = super::pointwise(&sim, path).unwrap();
    r.extend(crate::validate_seq::sequence(&sim, path).unwrap());
    let bad: Vec<_> = r.iter().filter(|r| !r.ok).collect();
    assert!(bad.is_empty(), "{} of {} failed: {bad:#?}", bad.len(), r.len());
}

#[test]
fn ops_equal_qv_nn_on_the_simt_path() {
    run(Arch::Sm60, Path::Simt);
}

#[test]
fn ops_stay_within_fp16_bounds_on_the_tensor_core_path() {
    run(Arch::Sm75, Path::Tc);
}
