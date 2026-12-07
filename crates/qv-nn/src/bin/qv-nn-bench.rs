//! GEMM throughput at the model's shapes: `qv-nn-bench [threads] [isa]` (isa: avx512|avx2|portable|
//! bf16, the last AVX-512 with Prec::Bf16; default every available f32 one). Reports GFLOP/s per ISA at 1 and `threads` threads, plus a
//! single-thread t=1 pass over a 10.2 M-weight f32 stack (12 Conformer blocks' Linear weights).

use qv_nn::{Batch, Dims, Gemm, Isa, Mat, MatMut, PackedB, Pool, Prec, Rng};
use std::hint::black_box;
use std::time::Instant;

/// Seconds per call: the best of three timed loops of about 0.15 s each.
fn time(mut f: impl FnMut()) -> f64 {
    f();
    let t0 = Instant::now();
    let mut reps = 0usize;
    while t0.elapsed().as_secs_f64() < 0.05 {
        f();
        reps += 1;
    }
    let reps = (reps * 3).max(3);
    (0..3)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_secs_f64() / reps as f64
        })
        .fold(f64::INFINITY, f64::min)
}

fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.uniform() - 0.5).collect()
}

enum Form {
    Nn,
    Tn,
    Nt,
    Packed,
    Batched(usize),
}

fn bench(g: &Gemm, form: &Form, m: usize, k: usize, n: usize, rng: &mut Rng) -> f64 {
    let count = if let Form::Batched(c) = form { *c } else { 1 };
    let (a, b) = (rand(count * m * k, rng), rand(count * k * n, rng));
    let mut c = vec![0f32; count * m * n];
    let d = Dims { m, n, k };
    let secs = match form {
        Form::Nn => time(|| g.matmul(&a, &b, &mut c, d)),
        Form::Tn => time(|| g.matmul_tn(&a, &b, &mut c, d, false)),
        Form::Nt => time(|| g.matmul_nt(&a, &b, &mut c, d, false)),
        Form::Packed => {
            let pb = PackedB::new(Mat::n(&b, n), k, n);
            time(|| g.gemm_packed(m, Mat::n(&a, k), &pb, MatMut { data: &mut c, ld: n }, false))
        }
        Form::Batched(_) => {
            let bt = Batch { count, sa: m * k, sb: n * k, sc: m * n };
            time(|| g.gemm_batched(d, bt, Mat::n(&a, k), Mat::t(&b, k), MatMut { data: &mut c, ld: n }, false))
        }
    };
    black_box(&c);
    2.0 * (count * m * n * k) as f64 / secs / 1e9
}

/// One t=1 frame through every Linear of 12 blocks (two FFNs, qkv, out, conv pw1/pw2) on f32
/// weights that do not fit L3: ms per frame and effective weight bandwidth.
fn stream_pass(g: &Gemm, rng: &mut Rng) -> (f64, f64) {
    let shapes = [(192, 768), (768, 192), (192, 576), (192, 192), (192, 384), (192, 192), (192, 768), (768, 192)];
    let ws: Vec<PackedB> =
        (0..12).flat_map(|_| shapes).map(|(k, n)| PackedB::new(Mat::n(&rand(k * n, rng), n), k, n)).collect();
    let weights: usize = ws.iter().map(|w| w.k * w.n).sum();
    let x = rand(768, rng);
    let mut y = vec![0f32; 768];
    let secs = time(|| {
        for w in &ws {
            g.gemm_packed(1, Mat::n(&x[..w.k], w.k), w, MatMut { data: &mut y[..w.n], ld: w.n }, false);
        }
    });
    (secs * 1e3, weights as f64 * 4.0 / secs / 1e9)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads: usize = args.get(1).and_then(|t| t.parse().ok()).unwrap_or(6);
    let isas: Vec<Isa> = match args.get(2).map(String::as_str) {
        Some("avx512") => vec![Isa::Avx512],
        Some("avx2") => vec![Isa::Avx2],
        Some("portable") => vec![Isa::Portable],
        Some("bf16") => vec![Isa::Avx512],
        _ => Isa::all_available(),
    };
    let pool = Pool::new(threads);
    let mut rng = Rng::new(1);
    let prec = if args.get(2).is_some_and(|a| a == "bf16") { Prec::Bf16 } else { Prec::F32 };
    let cases: [(&str, Form, usize, usize, usize); 16] = [
        ("fwd  X·W", Form::Nn, 512, 192, 768),
        ("fwd  X·W", Form::Nn, 512, 768, 192),
        ("fwd  X·W", Form::Nn, 4096, 192, 768),
        ("dX   dY·Wᵀ", Form::Nt, 512, 768, 192),
        ("dX   dY·Wᵀ", Form::Nt, 4096, 768, 192),
        ("dW   Xᵀ·dY", Form::Tn, 192, 512, 768),
        ("dW   Xᵀ·dY", Form::Tn, 192, 4096, 768),
        ("fwd  X·W", Form::Nn, 2862, 768, 192),
        ("dX   dY·Wᵀ", Form::Nt, 2862, 192, 768),
        ("dW   Xᵀ·dY", Form::Tn, 192, 2862, 768),
        ("dW   Xᵀ·dY", Form::Tn, 768, 2862, 192),
        ("qkᵀ  batched 32", Form::Batched(32), 64, 48, 64),
        ("small-m", Form::Nn, 8, 192, 576),
        ("small-m packed", Form::Packed, 8, 192, 576),
        ("t=1 GEMV packed", Form::Packed, 1, 192, 768),
        ("t=1 GEMV packed", Form::Packed, 1, 768, 192),
    ];
    println!("GFLOP/s, hot cache; columns: 1 thread | {threads} threads");
    for isa in &isas {
        let (g1, gn) = (Gemm::with_isa(*isa, None).with_prec(prec), Gemm::with_isa(*isa, Some(&pool)).with_prec(prec));
        println!("== {isa:?} {prec:?}");
        for (name, form, m, k, n) in &cases {
            let one = bench(&g1, form, *m, *k, *n, &mut rng);
            let many = bench(&gn, form, *m, *k, *n, &mut rng);
            println!("{name:18} m{m:<5} k{k:<5} n{n:<4} {one:7.1} | {many:7.1}");
        }
        let (ms, gbs) = stream_pass(&g1, &mut rng);
        println!("t=1 stream pass, 10.2 M f32 weights, 1 thread: {ms:.3} ms/frame, {gbs:.1} GB/s");
    }
}
