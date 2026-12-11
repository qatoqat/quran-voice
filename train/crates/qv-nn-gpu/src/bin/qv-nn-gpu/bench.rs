//! GEMM throughput at the model's shapes (8000 block-rows ≈ 32000 fbank rows at the full-rate
//! level): forward NN, input-gradient NT, split-K weight-gradient TN, a batched attention-sized
//! NT and a 4096³ peak. `--sim` shrinks m and k 40× just to exercise the code path.

use qv_nn::{Batch, Dims, Op, Rng};
use qv_nn_gpu::gemm::{Gemm, Split, split_bytes};
use qv_nn_gpu::{Buf, DMat, Exec, Path, Result};

struct Shape {
    name: &'static str,
    m: usize,
    n: usize,
    k: usize,
    ta: Op,
    tb: Op,
    count: usize,
    split: bool,
}

#[allow(clippy::too_many_arguments)]
const fn s(name: &'static str, m: usize, n: usize, k: usize, ta: Op, tb: Op, count: usize, split: bool) -> Shape {
    Shape { name, m, n, k, ta, tb, count, split }
}

const SHAPES: &[Shape] = &[
    s("ff1 fwd", 8000, 768, 192, Op::N, Op::N, 1, false),
    s("ff2 fwd", 8000, 192, 768, Op::N, Op::N, 1, false),
    s("qkv fwd", 8000, 576, 192, Op::N, Op::N, 1, false),
    s("proj fwd", 8000, 192, 1216, Op::N, Op::N, 1, false),
    s("ff1 dX", 8000, 192, 768, Op::N, Op::T, 1, false),
    s("ff1 dW", 192, 768, 8000, Op::T, Op::N, 1, true),
    s("ff2 dW", 768, 192, 8000, Op::T, Op::N, 1, true),
    s("attn-like", 98, 98, 48, Op::N, Op::T, 1024, false),
    s("square", 4096, 4096, 4096, Op::N, Op::N, 1, false),
];

fn stored(op: Op, r: usize, c: usize) -> (usize, usize) {
    if op == Op::N { (r, c) } else { (c, r) }
}

pub fn run(e: &dyn Exec, sim: bool, reps: usize) -> Result<()> {
    let paths: &[Path] = if e.arch().has_mma() { &[Path::Tc, Path::Tc3, Path::Simt] } else { &[Path::Simt] };
    let reps = if sim { 1 } else { reps };
    let mut rng = Rng::new(3);
    println!("{:<10} {:>18} {:>6}  {}", "shape", "m×n×k (×count)", "form", paths.iter().map(|p| format!("{p:?} TFLOP/s  ms")).collect::<Vec<_>>().join("   "));
    for sh in SHAPES {
        let div = |x: usize| if sim { x.div_ceil(40).max(1) } else { x };
        let (m, n, k) = (if sh.m >= 4096 { div(sh.m) } else { sh.m }, if sim && sh.n == 4096 { 128 } else { sh.n }, div(sh.k));
        let count = if sim { sh.count.min(2) } else { sh.count };
        let (ar, ac) = stored(sh.ta, m, k);
        let (br, bc) = stored(sh.tb, k, n);
        let fill = |len: usize, rng: &mut Rng| (0..len).map(|_| rng.uniform() - 0.5).collect::<Vec<f32>>();
        let (a, b) = (Buf::from_f32(e, &fill(count * ar * ac, &mut rng))?, Buf::from_f32(e, &fill(count * br * bc, &mut rng))?);
        let c = Buf::new(e, count * m * n * 4)?;
        let d = Dims { m, n, k };
        let ws = Buf::new(e, if sh.split { split_bytes(d, 1024) } else { 4 })?;
        let dm = |x: &Buf, ld, op| DMat { ptr: x.ptr, bytes: x.bytes, ld, op };
        let (xa, xb, xc) = (dm(&a, ac, sh.ta), dm(&b, bc, sh.tb), dm(&c, n, Op::N));
        let bt = Batch { count, sa: ar * ac, sb: br * bc, sc: m * n };
        let mut cols = vec![];
        for &p in paths {
            let g = Gemm::new(e, p);
            let sp = Split { slice: 1024, ws: dm(&ws, n, Op::N) };
            let secs = e.time(reps, &mut || {
                if sh.split { g.gemm_split(d, xa, xb, xc, false, sp) } else { g.gemm_batched(d, bt, xa, xb, xc, false) }
            })?;
            let flops = 2.0 * (count * m * n * k) as f64;
            cols.push(format!("{:>8.2} {:>9.3}", flops / secs / 1e12, secs * 1e3));
        }
        let f = |o: Op| if o == Op::N { 'N' } else { 'T' };
        let dims = if count > 1 { format!("{m}×{n}×{k} ×{count}") } else { format!("{m}×{n}×{k}") };
        println!("{:<10} {:>18} {:>5}{}  {}", sh.name, dims, f(sh.ta), f(sh.tb), cols.join("   "));
    }
    if sim {
        println!("(interpreter: timings are meaningless; this only exercises the launch path)");
    }
    Ok(())
}
