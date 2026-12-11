//! Test harness: an op's backward against central differences of its forward, run in f64 (tight)
//! and f32 (the fast path), plus bit-identity of forward and backward on 1 and 4 threads.

use crate::ops::Cx;
use crate::pool::Pool;
use crate::real::Real;
use crate::rng::Rng;

pub(crate) type Fwd<'a, T> = &'a dyn Fn(&Cx, &[Vec<T>]) -> Vec<T>;
/// Given the inputs and dL/dy, the gradient of every input (empty for ones not differentiated).
pub(crate) type Bwd<'a, T> = &'a dyn Fn(&Cx, &[Vec<T>], &[T]) -> Vec<Vec<T>>;

pub(crate) fn randn<T: Real>(n: usize, std: f64, seed: u64) -> Vec<T> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| T::of(r.normal() as f64 * std)).collect()
}

/// The central-difference step and the tolerance on ‖analytic − numeric‖ / ‖numeric‖ per input.
pub(crate) fn step_tol<T: Real>() -> (f64, f64) {
    if size_of::<T>() == 8 { (1e-5, 1e-6) } else { (4e-3, 1e-3) }
}

fn bits<T: Real>(v: &[T]) -> Vec<u64> {
    v.iter().map(|x| x.f64().to_bits()).collect()
}

/// L = Σ rᵢ·yᵢ in f64; checks dL/dx of every input in `wrt` and returns the worst relative error.
pub(crate) fn grad_check<T: Real>(name: &str, inputs: &[Vec<T>], wrt: &[usize], fwd: Fwd<T>, bwd: Bwd<T>) -> f64 {
    let (h, tol) = step_tol::<T>();
    let pool = Pool::new(4);
    let (one, four) = (Cx::serial(), Cx::new(Some(&pool)));
    let y = fwd(&one, inputs);
    assert_eq!(bits(&y), bits(&fwd(&four, inputs)), "{name}: forward differs on 4 threads");
    let r: Vec<T> = randn(y.len(), 1.0, 0xC0FFEE);
    let g = bwd(&one, inputs, &r);
    let g4 = bwd(&four, inputs, &r);
    let loss = |x: &[Vec<T>]| fwd(&one, x).iter().zip(&r).map(|(a, b)| a.f64() * b.f64()).sum::<f64>();
    let mut worst = 0f64;
    for &i in wrt {
        assert_eq!(bits(&g[i]), bits(&g4[i]), "{name}: gradient {i} differs on 4 threads");
        assert_eq!(g[i].len(), inputs[i].len(), "{name}: gradient {i} has the wrong length");
        let mut x = inputs.to_vec();
        let (mut e2, mut n2, mut a2) = (0f64, 0f64, 0f64);
        for j in 0..x[i].len() {
            let v = x[i][j];
            let (hi, lo) = (T::of(v.f64() + h), T::of(v.f64() - h));
            x[i][j] = hi;
            let lp = loss(&x);
            x[i][j] = lo;
            let lm = loss(&x);
            x[i][j] = v;
            let num = (lp - lm) / (hi.f64() - lo.f64());
            let a = g[i][j].f64();
            e2 += (a - num) * (a - num);
            n2 += num * num;
            a2 += a * a;
        }
        let rel = e2.sqrt() / n2.sqrt().max(a2.sqrt()).max(1e-30);
        assert!(n2 > 0.0, "{name}: input {i} has no gradient to check");
        assert!(rel < tol, "{name} ({}): input {i} relative error {rel:.3e} ≥ {tol:e}", std::any::type_name::<T>());
        worst = worst.max(rel);
    }
    eprintln!("gradcheck {name} {}: worst relative error {worst:.2e}", std::any::type_name::<T>());
    worst
}
