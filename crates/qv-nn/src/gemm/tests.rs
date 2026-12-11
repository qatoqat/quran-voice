use super::*;
use crate::rng::Rng;

fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.uniform() * 2.0 - 1.0).collect()
}

/// op(X)[r][c] of a stored matrix with leading dimension ld.
fn at(x: &[f32], ld: usize, op: Op, r: usize, c: usize) -> f64 {
    (if op == Op::N { x[r * ld + c] } else { x[c * ld + r] }) as f64
}

/// Stored size of an op(X) of rows×cols with ld, and ld itself (padded by `pad`).
fn stored(op: Op, rows: usize, cols: usize, pad: usize) -> (usize, usize) {
    let (r, c) = if op == Op::N { (rows, cols) } else { (cols, rows) };
    (r * (c + pad), c + pad)
}

/// ‖got − want‖ / ‖want‖ over the m×n block at ldc.
fn rel_err(got: &[f32], want: &[f64], m: usize, n: usize, ldc: usize) -> f64 {
    let (mut e, mut s) = (0.0, 0.0);
    for i in 0..m {
        for j in 0..n {
            let (g, w) = (got[i * ldc + j] as f64, want[i * ldc + j]);
            e += (g - w) * (g - w);
            s += w * w;
        }
    }
    (e / s.max(1e-300)).sqrt()
}

struct Case {
    m: usize,
    n: usize,
    k: usize,
    oa: Op,
    ob: Op,
    pad: usize,
    acc: bool,
}

fn check(case: &Case, gemms: &[(String, Gemm)], rng: &mut Rng) {
    let Case { m, n, k, oa, ob, pad, acc } = *case;
    let (la, lda) = stored(oa, m, k, pad);
    let (lb, ldb) = stored(ob, k, n, pad);
    let ldc = n + pad;
    let (a, b, c0) = (rand(la, rng), rand(lb, rng), rand(m * ldc, rng));
    let mut want: Vec<f64> = c0.iter().map(|&v| v as f64).collect();
    for i in 0..m {
        for j in 0..n {
            let s: f64 = (0..k).map(|p| at(&a, lda, oa, i, p) * at(&b, ldb, ob, p, j)).sum();
            want[i * ldc + j] = if acc { want[i * ldc + j] + s } else { s };
        }
    }
    let mut first: Option<Vec<f32>> = None;
    for (name, g) in gemms {
        let mut c = c0.clone();
        let am = Mat { data: &a, ld: lda, op: oa };
        let bm = Mat { data: &b, ld: ldb, op: ob };
        g.gemm(Dims { m, n, k }, am, bm, MatMut { data: &mut c, ld: ldc }, acc);
        let err = rel_err(&c, &want, m, n, ldc);
        let tag = format!("{name} m{m} n{n} k{k} {oa:?}{ob:?} pad{pad} acc{acc}");
        assert!(err < 1e-5, "{tag}: rel err {err:e}");
        for i in 0..m {
            assert_eq!(&c[i * ldc + n..(i + 1) * ldc], &c0[i * ldc + n..(i + 1) * ldc], "{tag}: wrote past n");
        }
        if g.isa != Isa::Portable || cfg!(target_feature = "fma") {
            match &first {
                None => first = Some(c),
                Some(f) => assert!(f.iter().zip(&c).all(|(x, y)| x.to_bits() == y.to_bits()), "{tag}: bits differ from first"),
            }
        }
    }
}

fn gemms(pool: &Pool) -> Vec<(String, Gemm<'_>)> {
    Isa::all_available()
        .into_iter()
        .flat_map(|isa| [(format!("{isa:?}"), Gemm::with_isa(isa, None)), (format!("{isa:?}x4"), Gemm::with_isa(isa, Some(pool)))])
        .collect()
}

#[test]
fn every_form_matches_f64() {
    let pool = Pool::new(4);
    let gs = gemms(&pool);
    let mut rng = Rng::new(11);
    let shapes = [(1, 1, 1), (1, 768, 192), (3, 5, 7), (8, 576, 192), (9, 33, 300), (17, 64, 257), (25, 100, 40), (64, 96, 513), (130, 70, 31), (5, 1024, 20)];
    for (m, n, k) in shapes {
        for (oa, ob) in [(Op::N, Op::N), (Op::T, Op::N), (Op::N, Op::T), (Op::T, Op::T)] {
            for (pad, acc) in [(0, false), (3, true)] {
                check(&Case { m, n, k, oa, ob, pad, acc }, &gs, &mut rng);
            }
        }
    }
}

#[test]
fn model_shapes_match_f64() {
    let pool = Pool::new(6);
    let gs = gemms(&pool);
    let mut rng = Rng::new(12);
    for (m, n, k, oa, ob) in [(512, 768, 192, Op::N, Op::N), (512, 192, 768, Op::N, Op::T), (192, 768, 2048, Op::T, Op::N), (8, 576, 192, Op::N, Op::N)] {
        check(&Case { m, n, k, oa, ob, pad: 0, acc: false }, &gs, &mut rng);
    }
}

#[test]
fn packed_batched_and_row_invariant() {
    let pool = Pool::new(4);
    let mut rng = Rng::new(13);
    let (m, n, k) = (37, 200, 300);
    let (a, w) = (rand(m * k, &mut rng), rand(k * n, &mut rng));
    for isa in Isa::all_available() {
        let g = Gemm::with_isa(isa, Some(&pool));
        let mut full = vec![0.0; m * n];
        g.matmul(&a, &w, &mut full, Dims { m, n, k });
        let pb = PackedB::new(Mat::n(&w, n), k, n);
        let mut packed = vec![0.0; m * n];
        g.gemm_packed(m, Mat::n(&a, k), &pb, MatMut { data: &mut packed, ld: n }, false);
        assert_eq!(full, packed, "{isa:?} packed");
        for i in [0, 5, 36] {
            let mut row = vec![0.0; n];
            g.gemm_packed(1, Mat::n(&a[i * k..], k), &pb, MatMut { data: &mut row, ld: n }, false);
            assert_eq!(row, full[i * n..(i + 1) * n], "{isa:?} row {i} alone");
        }
    }
    let (count, m, n, k) = (5, 19, 48, 33);
    let (a, b) = (rand(count * m * k, &mut rng), rand(count * n * k, &mut rng));
    for isa in Isa::all_available() {
        let g = Gemm::with_isa(isa, Some(&pool));
        let mut c = vec![0.0; count * m * n];
        let bt = Batch { count, sa: m * k, sb: n * k, sc: m * n };
        g.gemm_batched(Dims { m, n, k }, bt, Mat::n(&a, k), Mat::t(&b, k), MatMut { data: &mut c, ld: n }, false);
        for t in 0..count {
            let mut one = vec![0.0; m * n];
            g.matmul_nt(&a[t * m * k..], &b[t * n * k..], &mut one, Dims { m, n, k }, false);
            assert_eq!(one, c[t * m * n..(t + 1) * m * n], "{isa:?} batch item {t}");
            let want: Vec<f64> = (0..m * n).map(|i| (0..k).map(|p| a[t * m * k + i / n * k + p] as f64 * b[t * n * k + i % n * k + p] as f64).sum()).collect();
            assert!(rel_err(&one, &want, m, n, n) < 1e-5);
        }
    }
}

#[test]
fn k_zero_and_empty() {
    let g = Gemm::new(None);
    let mut c = vec![5.0; 6];
    g.gemm(Dims { m: 2, n: 3, k: 0 }, Mat::n(&[], 0), Mat::n(&[], 3), MatMut { data: &mut c, ld: 3 }, true);
    assert_eq!(c, [5.0; 6]);
    g.gemm(Dims { m: 2, n: 3, k: 0 }, Mat::n(&[], 0), Mat::n(&[], 3), MatMut { data: &mut c, ld: 3 }, false);
    assert_eq!(c, [0.0; 6]);
    g.gemm(Dims { m: 0, n: 3, k: 4 }, Mat::n(&[], 4), Mat::n(&[0.0; 12], 3), MatMut { data: &mut [], ld: 3 }, false);
}

#[test]
fn simd_pack_a_matches_scalar() {
    if !Isa::Avx512.available() {
        return;
    }
    let mut rng = Rng::new(21);
    for (rows, kc, ld) in [(8, 16, 16), (19, 37, 41), (96, 256, 300), (5, 3, 3), (24, 64, 64)] {
        let a = rand(ld * (rows + 2), &mut rng);
        let (mut want, mut got) = (vec![-1f32; rows.div_ceil(8) * 8 * kc], vec![-1f32; rows.div_ceil(8) * 8 * kc]);
        super::pack::pack_a(Isa::Portable, &a, ld, Op::N, 1, rows, ld - kc, kc, 8, &mut want);
        super::pack::pack_a(Isa::Avx512, &a, ld, Op::N, 1, rows, ld - kc, kc, 8, &mut got);
        assert_eq!(got, want, "rows {rows} kc {kc}");
    }
}
