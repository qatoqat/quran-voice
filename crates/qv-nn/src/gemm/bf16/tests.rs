use super::super::{Gemm, Prec};
use super::*;
use crate::pool::Pool;
use crate::rng::Rng;

fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.uniform() * 2.0 - 1.0).collect()
}

fn round(x: f32) -> f64 {
    f32::from_bits(bf(x) << 16) as f64
}

#[test]
fn rounding_is_nearest_even() {
    assert_eq!(bf(1.0), 0x3F80);
    assert_eq!(bf(f32::from_bits(0x3F80_8000)), 0x3F80);
    assert_eq!(bf(f32::from_bits(0x3F81_8000)), 0x3F82);
    assert_eq!(bf(f32::from_bits(0x3F80_8001)), 0x3F81);
    assert!(f32::from_bits(bf(f32::NAN) << 16).is_nan());
    assert_eq!(bf(f32::INFINITY), 0x7F80);
}

/// Against f64 products of the bf16-rounded inputs (so only the f32 accumulation differs), every
/// form, ragged shapes, accumulate, and bit-identical on 1 and 3 threads.
#[test]
fn matches_rounded_f64_and_threads() {
    if !available() {
        return;
    }
    let pool = Pool::new(3);
    let mut rng = Rng::new(5);
    for (m, n, k) in [(1, 1, 33), (7, 45, 40), (37, 70, 513), (100, 32, 1030), (19, 96, 64)] {
        for (oa, ob) in [(Op::N, Op::N), (Op::N, Op::T), (Op::T, Op::N), (Op::T, Op::T)] {
            let (lda, ldb) = (if oa == Op::N { k + 3 } else { m + 2 }, if ob == Op::N { n + 1 } else { k + 5 });
            let a = rand(lda * if oa == Op::N { m } else { k }, &mut rng);
            let b = rand(ldb * if ob == Op::N { k } else { n }, &mut rng);
            let c0 = rand(m * n, &mut rng);
            let at = |r: usize, q: usize| round(if oa == Op::N { a[r * lda + q] } else { a[q * lda + r] });
            let bt = |q: usize, j: usize| round(if ob == Op::N { b[q * ldb + j] } else { b[j * ldb + q] });
            let mut outs = Vec::new();
            for g in [Gemm::new(None), Gemm::new(Some(&pool))] {
                let g = g.with_prec(Prec::Bf16);
                let mut c = c0.clone();
                g.gemm(Dims { m, n, k }, Mat { data: &a, ld: lda, op: oa }, Mat { data: &b, ld: ldb, op: ob }, MatMut { data: &mut c, ld: n }, true);
                outs.push(c);
            }
            assert_eq!(outs[0], outs[1], "{m}×{n}×{k} {oa:?}{ob:?}: thread count changed bits");
            let (mut e, mut s) = (0f64, 0f64);
            for i in 0..m {
                for j in 0..n {
                    let want = c0[i * n + j] as f64 + (0..k).map(|q| at(i, q) * bt(q, j)).sum::<f64>();
                    e = e.max((outs[0][i * n + j] as f64 - want).abs());
                    s = s.max(want.abs());
                }
            }
            assert!(e <= 2e-6 * s.max(1.0) * (k as f64).sqrt(), "{m}×{n}×{k} {oa:?}{ob:?}: err {e:e} of {s}");
        }
    }
}

/// The scalar rounding agrees with the instruction, denormals and NaNs included.
#[cfg(target_arch = "x86_64")]
#[test]
fn scalar_rounding_matches_instruction() {
    if !available() {
        return;
    }
    let mut rng = Rng::new(9);
    let mut v: Vec<f32> = (0..4096).map(|i| f32::from_bits(match i % 4 { 0 => rng.next_u64() as u32, 1 => rng.next_u64() as u32 & 0x807F_FFFF, 2 => (rng.next_u64() as u32 & 0xFFFF_0000) | 0x8000, _ => rng.next_u64() as u32 | 0x7F80_0000 })).collect();
    v.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN_POSITIVE]);
    v.truncate(v.len() / 32 * 32);
    let mut hw = vec![0u32; v.len() / 2];
    // SAFETY: BF16 present.
    unsafe { x86::convert(&v, &mut hw) };
    for (i, &h) in hw.iter().enumerate() {
        let want = pair(v[2 * i], v[2 * i + 1]);
        assert_eq!(h, want, "{:08x} {:08x}", v[2 * i].to_bits(), v[2 * i + 1].to_bits());
    }
}
