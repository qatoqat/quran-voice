use crate::kern::Arch;
use crate::sim::Sim;

#[test]
fn device_ctc_matches_qv_nn() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let r = super::ctc(&sim).unwrap();
    for x in &r {
        eprintln!("{} {:.3e} {}", if x.ok { "ok" } else { "FAIL" }, x.err, x.name);
    }
    assert!(r.iter().all(|x| x.ok));
}
