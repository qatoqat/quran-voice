//! Device checks against qv-nn's CPU reference, written once for both executors: the unit tests
//! run them on the interpreter, `qv-nn-gpu check` on a real GPU. SIMT GEMMs must equal the CPU
//! GEMM exactly; tensor-core GEMMs must stay inside a rigorous fp16 rounding bound.

use crate::error::Result;
use crate::exec::{Buf, Exec};
use crate::gemm::{self, DMat, Gemm as DGemm, Path, Scales, Split};
use qv_nn::{Batch, Dims, Gemm, Mat, MatMut, Op, Rng};

#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub path: Path,
    pub ta: Op,
    pub tb: Op,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub count: usize,
    pub acc: bool,
    /// Extra leading-dimension padding; 1 forces the scalar-load variant.
    pub pad: usize,
    /// Split-K slice rows (single products only).
    pub split: Option<usize>,
    /// Tensor-core operand scales 8 and 1/4 with output scale 1/2 (net 1, so the CPU reference holds).
    pub scaled: bool,
    /// A times 2^-30 and B times 2^-6 (fp16 subnormal or zero unscaled), with on-device amax scales.
    pub amax: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub case: Case,
    pub max_err: f64,
    /// Largest |error| / bound; ≤ 1 passes. Exact cases use a zero bound (any difference fails).
    pub ratio: f64,
    pub ok: bool,
}

fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.uniform() - 0.5).collect()
}

/// (stored rows, stored cols) of op(X) rows×cols.
fn stored(op: Op, rows: usize, cols: usize) -> (usize, usize) {
    if op == Op::N { (rows, cols) } else { (cols, rows) }
}

pub fn run_case(e: &dyn Exec, c: &Case, seed: u64) -> Result<Outcome> {
    let mut rng = Rng::new(seed);
    let (ar, ac) = stored(c.ta, c.m, c.k);
    let (br, bc) = stored(c.tb, c.k, c.n);
    let (lda, ldb, ldc) = (ac + c.pad, bc + c.pad, if c.split.is_some() { c.n } else { c.n + c.pad });
    let (sa, sb, sc) = (ar * lda, br * ldb, c.m * ldc);
    let (mut a, mut b, c0) = (rand(c.count * sa, &mut rng), rand(c.count * sb, &mut rng), rand(c.count * sc, &mut rng));
    if c.amax {
        a.iter_mut().for_each(|v| *v *= 2f32.powi(-30));
        b.iter_mut().for_each(|v| *v *= 2f32.powi(-6));
    }
    let mut want = c0.clone();
    let d = Dims { m: c.m, n: c.n, k: c.k };
    let bt = Batch { count: c.count, sa, sb, sc };
    let cpu = Gemm::new(None);
    let (ma, mb) = (Mat { data: &a, ld: lda, op: c.ta }, Mat { data: &b, ld: ldb, op: c.tb });
    cpu.gemm_batched(d, bt, ma, mb, MatMut { data: &mut want, ld: ldc }, c.acc);

    let (da, db, dc) = (Buf::from_f32(e, &a)?, Buf::from_f32(e, &b)?, Buf::from_f32(e, &c0)?);
    let dm = |x: &Buf, ld, op| DMat { ptr: x.ptr, bytes: x.bytes, ld, op };
    let (xa, xb, xc) = (dm(&da, lda, c.ta), dm(&db, ldb, c.tb), dm(&dc, ldc, Op::N));
    let mut scales = if c.scaled { Scales { a: 8.0, b: 0.25, c: 0.5, ..Scales::default() } } else { Scales::default() };
    let slots = Buf::from_f32(e, &[0.0; 2])?;
    if c.amax {
        for (i, (x, n)) in [(&da, a.len()), (&db, b.len())].into_iter().enumerate() {
            e.launch("amax", crate::kern::amax::grid(n), &[crate::ptx::args::Arg::U32(n as u32), x.arg(), crate::ptx::args::Arg::U64(slots.ptr + 4 * i as u64)])?;
        }
        (scales.amax_a, scales.amax_b) = (slots.ptr, slots.ptr + 4);
    }
    let g = DGemm { e, path: c.path, scales };
    match c.split {
        Some(slice) => {
            let ws = Buf::new(e, gemm::split_bytes(d, slice))?;
            g.gemm_split(d, xa, xb, xc, c.acc, Split { slice, ws: dm(&ws, c.n, Op::N) })?;
        }
        None => g.gemm_batched(d, bt, xa, xb, xc, c.acc)?,
    }
    e.sync()?;
    let got = dc.to_f32()?;

    let exact = c.path == Path::Simt && c.split.is_none();
    let (mut max_err, mut ratio) = (0f64, 0f64);
    for item in 0..c.count {
        for i in 0..c.m {
            for j in 0..c.n {
                let at = item * sc + i * ldc + j;
                let mut mag = 0f64;
                for p in 0..c.k {
                    let x = if c.ta == Op::N { a[item * sa + i * lda + p] } else { a[item * sa + p * lda + i] };
                    let y = if c.tb == Op::N { b[item * sb + p * ldb + j] } else { b[item * sb + j * ldb + p] };
                    mag += (x as f64 * y as f64).abs();
                }
                let k = c.k as f64;
                let cmag = if c.acc { c0[at].abs() as f64 } else { 0.0 };
                let bound = if exact {
                    0.0
                } else if c.path == Path::Tc3 {
                    let tiny = if c.amax { 0.0 } else { k * 2f64.powi(-24) };
                    (2f64.powi(-20) + (k + 2.0) * 2f64.powi(-22)) * mag + tiny + 2f64.powi(-23) * cmag
                } else if c.path == Path::Tc {
                    let tiny = if c.amax { 0.0 } else { k * 2f64.powi(-24) };
                    (2f64.powi(-10) + (k + 2.0) * 2f64.powi(-22)) * mag + tiny + 2f64.powi(-23) * cmag
                } else {
                    (k + 2.0) * 2f64.powi(-23) * (mag + cmag)
                };
                let err = (got[at] as f64 - want[at] as f64).abs();
                let same = got[at] == want[at] || (got[at].is_nan() && want[at].is_nan());
                max_err = max_err.max(if err.is_nan() { f64::INFINITY } else { err });
                if !same {
                    ratio = ratio.max(if bound > 0.0 { err / bound } else { f64::INFINITY });
                }
            }
        }
        // Padding columns of C must be untouched.
        for i in 0..c.m {
            for j in c.n..ldc {
                let at = item * sc + i * ldc + j;
                if got[at].to_bits() != c0[at].to_bits() {
                    ratio = f64::INFINITY;
                }
            }
        }
    }
    Ok(Outcome { case: *c, max_err, ratio, ok: ratio <= 1.0 })
}

/// Shapes covering every form, both load variants, ragged m/n/k, k = 0 and 1, beta, batches and
/// split-K; `big` adds model-sized products for the real GPU.
pub fn cases(path: Path, big: bool) -> Vec<Case> {
    let mut v = vec![];
    let base = Case { path, ta: Op::N, tb: Op::N, m: 1, n: 1, k: 1, count: 1, acc: false, pad: 0, split: None, scaled: false, amax: false };
    let shapes: &[(usize, usize, usize)] = &[(1, 1, 1), (130, 70, 37), (128, 64, 32), (5, 3, 0), (200, 9, 64), (17, 130, 3)];
    for &(ta, tb) in &crate::kern::FORMS {
        for (i, &(m, n, k)) in shapes.iter().enumerate() {
            for pad in [0, 1] {
                v.push(Case { ta, tb, m, n, k, acc: i % 2 == 1, pad, ..base });
            }
        }
        v.push(Case { ta, tb, m: 33, n: 65, k: 48, count: 3, acc: true, ..base });
        v.push(Case { ta, tb, m: 70, n: 40, k: 50, acc: true, scaled: true, ..base });
        v.push(Case { ta, tb, m: 70, n: 40, k: 50, amax: true, ..base });
    }
    v.push(Case { ta: Op::T, tb: Op::N, m: 40, n: 72, k: 300, split: Some(128), amax: true, ..base });
    v.push(Case { ta: Op::T, tb: Op::N, m: 40, n: 72, k: 300, split: Some(128), acc: true, ..base });
    v.push(Case { ta: Op::T, tb: Op::N, m: 24, n: 20, k: 100, split: Some(1024), ..base });
    v.push(Case { ta: Op::N, tb: Op::T, m: 36, n: 12, k: 257, split: Some(64), pad: 1, ..base });
    if big {
        v.push(Case { m: 2000, n: 768, k: 192, ..base });
        v.push(Case { m: 2000, n: 192, k: 768, tb: Op::T, acc: true, ..base });
        v.push(Case { m: 192, n: 768, k: 5000, ta: Op::T, split: Some(1024), ..base });
        v.push(Case { m: 1001, n: 36, k: 192, pad: 1, ..base });
        v.push(Case { m: 98, n: 98, k: 48, count: 64, tb: Op::T, ..base });
    }
    v
}
