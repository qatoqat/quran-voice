use super::*;
use crate::exec::Buf;
use crate::kern::Arch;
use crate::sim::Sim;
use crate::validate::{Case, cases, run_case};

fn run_all(path: Path) {
    let sim = Sim::new(Arch::Sm75).unwrap();
    let mut bad = vec![];
    for (i, c) in cases(path, false).iter().enumerate() {
        let o = run_case(&sim, c, i as u64).unwrap_or_else(|e| panic!("{c:?}: {e}"));
        if !o.ok {
            bad.push(format!("{c:?}: max err {:.3e}, ratio {:.3}", o.max_err, o.ratio));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn simt_gemm_equals_cpu_gemm_bitwise() {
    run_all(Path::Simt);
}

#[test]
fn tensor_core_gemm_is_within_the_fp16_bound() {
    run_all(Path::Tc);
    run_all(Path::Tc3);
}

#[test]
fn bad_shapes_are_refused_before_launch() {
    let sim = Sim::new(Arch::Sm60).unwrap();
    let (a, b, c) = (Buf::new(&sim, 64 * 4).unwrap(), Buf::new(&sim, 64 * 4).unwrap(), Buf::new(&sim, 63 * 4).unwrap());
    let m = |x: &Buf, ld, op| DMat { ptr: x.ptr, bytes: x.bytes, ld, op };
    let d = Dims { m: 8, n: 8, k: 8 };
    let g = Gemm::new(&sim, Path::Simt);
    let short = g.gemm(d, m(&a, 8, Op::N), m(&b, 8, Op::N), m(&c, 8, Op::N), false);
    assert!(short.unwrap_err().to_string().contains("C:"));
    let ld = g.gemm(d, m(&a, 7, Op::N), m(&b, 8, Op::N), m(&a, 8, Op::N), false);
    assert!(ld.unwrap_err().to_string().contains("leading dimension"));
    let tc = Gemm::new(&sim, Path::Tc).gemm(d, m(&a, 8, Op::N), m(&b, 8, Op::N), m(&a, 8, Op::N), false);
    assert!(tc.unwrap_err().to_string().contains("sm_75"));
    let case = Case { path: Path::Simt, ta: Op::N, tb: Op::N, m: 4, n: 4, k: 4, count: 1, acc: false, pad: 0, split: None, scaled: false, amax: false };
    assert!(run_case(&sim, &case, 1).unwrap().ok);
}

#[test]
fn split_fp16_is_two_orders_closer_than_fp16() {
    let sim = Sim::new(Arch::Sm75).unwrap();
    let c = |path| Case { path, ta: Op::N, tb: Op::T, m: 70, n: 40, k: 300, count: 1, acc: false, pad: 0, split: None, scaled: false, amax: true };
    let (tc, tc3) = (run_case(&sim, &c(Path::Tc), 5).unwrap(), run_case(&sim, &c(Path::Tc3), 5).unwrap());
    assert!(tc.ok && tc3.ok && tc3.max_err * 1e2 < tc.max_err, "{:e} vs {:e}", tc3.max_err, tc.max_err);
}
