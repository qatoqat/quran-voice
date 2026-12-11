use super::*;
use crate::exec::{Buf, Exec};
use crate::ptx::args::{Arg, PTy};
use crate::ptx::build::Guard;
use crate::sim::Sim;

const GOLDEN: &[(&str, Arch)] = &[
    ("gemm_tc_nt_v", Arch::Sm75),
    ("gemm_simt_tn_s", Arch::Sm60),
    ("ew_axpy", Arch::Sm60),
    ("red_sumsq", Arch::Sm60),
    ("ln_fwd", Arch::Sm60),
    ("attn_dq_48", Arch::Sm60),
    ("attn8_fwd_48", Arch::Sm60),
    ("ln_dx", Arch::Sm60),
    ("act_gelu_bwd", Arch::Sm60),
    ("adam_update", Arch::Sm60),
];

#[test]
fn golden_ptx_snapshots() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/kern/golden");
    for &(name, arch) in GOLDEN {
        let k = all(arch).into_iter().find(|k| k.name == name).unwrap();
        let path = format!("{dir}/{name}.{}.ptx", arch.target());
        if std::env::var_os("QV_GOLDEN").is_some() {
            std::fs::write(&path, &k.text).unwrap();
            continue;
        }
        let want = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{path} missing: run with QV_GOLDEN=1"));
        assert!(want == k.text, "{name} changed; review the diff and regenerate with QV_GOLDEN=1");
    }
}

#[test]
fn modules_parse_and_fit_the_hardware() {
    for arch in [Arch::Sm60, Arch::Sm75] {
        let ks = all(arch);
        assert_eq!(ks.iter().filter(|k| k.name.starts_with("gemm_tc")).count(), if arch.has_mma() { 16 } else { 0 });
        let mut names: Vec<&str> = ks.iter().map(|k| k.name.as_str()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), ks.len(), "duplicate kernel names");
        for k in &ks {
            assert!(k.smem <= 48 * 1024, "{} uses {} bytes of static shared memory", k.name, k.smem);
            assert!(k.block <= 1024 && k.block.is_multiple_of(32), "{} block {}", k.name, k.block);
            assert!(!k.text.contains("mma.sync") || arch.has_mma(), "{} uses MMA on {arch:?}", k.name);
        }
        let text = module(arch, &ks);
        assert!(text.contains(&format!(".target {}", arch.target())));
        Sim::new(arch).unwrap();
    }
}

fn fault_kernel(kind: u32) -> Kernel {
    let mut b = Kb::new("fault", 64);
    let p = b.ptr();
    let tid = b.sreg("%tid.x");
    match kind {
        0 => {
            let a = b.index(p, tid, 4);
            b.emit(format_args!("st.global.f32 [{a}+4], 0f00000000"));
        }
        1 => {
            let a = b.index(p, tid, 4);
            let z = b.f32(0.0);
            b.emit(format_args!("st.global.v4.f32 [{a}], {{{z}, {z}, {z}, {z}}}"));
        }
        _ => {
            let odd = b.u32("and.b32", tid, 1);
            let skip = b.setp("ne.u32", odd, 0);
            let l = b.label();
            b.bra(Some(Guard(skip, false)), l);
            b.bar();
            b.place(l);
            b.bar();
        }
    }
    b.finish()
}

#[test]
fn interpreter_reports_faults() {
    for (kind, what) in [(0, "outside every allocation"), (1, "misaligned"), (2, "divergent")] {
        let k = fault_kernel(kind);
        let sim = Sim::with(Arch::Sm60, vec![k]).unwrap();
        let buf = Buf::new(&sim, 64 * 4).unwrap();
        let e = sim.launch("fault", [1, 1, 1], &[buf.arg()]).unwrap_err().to_string();
        assert!(e.contains(what), "{kind}: {e}");
        assert!(sim.launch("fault", [1, 1, 1], &[Arg::U32(0)]).is_err(), "argument types are checked");
    }
    assert_eq!(fault_kernel(0).params, vec![PTy::U64]);
}

#[test]
fn elementwise_and_reductions_match_their_references() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let mut res = crate::validate_ew::elementwise(&sim, 1000).unwrap();
    res.extend(crate::validate_ew::reductions(&sim, 1).unwrap());
    assert_eq!(res.len(), ew::SPECS.len() + 3);
    let bad: Vec<_> = res.iter().filter(|r| !r.1).collect();
    assert!(bad.is_empty(), "{bad:?}");
}
