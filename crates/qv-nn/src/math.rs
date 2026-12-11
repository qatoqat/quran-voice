//! Scalar exp and erf. The f32 ones are burn-flex's (branch-free, so slice loops over them
//! vectorise, and Burn-trained weights see the activations they were trained with); the f64 ones
//! back the reference gradient checks.

const FMA: bool = cfg!(any(target_feature = "fma", target_arch = "aarch64"));

/// `a·b + c`: one rounding where the target has FMA, two elsewhere (no libm call).
#[inline(always)]
pub fn fma32(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub fn fma64(a: f64, b: f64, c: f64) -> f64 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// burn-flex's `exp_f32`: Cody–Waite reduction and a degree-6 polynomial.
#[allow(clippy::manual_clamp)]
#[inline(always)]
pub fn exp32(x: f32) -> f32 {
    let xc = x.max(-104.0).min(89.0);
    let magic = 12_582_912.0f32;
    let t = xc * std::f32::consts::LOG2_E + magic;
    let nf = t - magic;
    let n = t.to_bits() as i32 - magic.to_bits() as i32;
    let r = xc - nf * 0.693_359_4 - nf * -2.121_944_4e-4;
    let mut p = 1.987_569_1e-4f32;
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_6e-1, 0.5] {
        p = fma32(p, r, c);
    }
    let y = fma32(p, r * r, r) + 1.0;
    let n1 = n >> 1;
    let n2 = n - n1;
    let out = y * f32::from_bits(((n1 + 127) << 23) as u32) * f32::from_bits(((n2 + 127) << 23) as u32);
    if x.is_nan() { x } else { out }
}

#[inline(always)]
fn horner<const N: usize>(x: f32, c: [f32; N]) -> f32 {
    let mut p = c[0];
    for &ci in &c[1..] {
        p = fma32(p, x, ci);
    }
    p
}

/// burn-flex's `erf_f32`: fdlibm's rational pieces, all evaluated, numerator and denominator
/// selected, one division.
#[allow(clippy::excessive_precision)]
#[inline(always)]
pub fn erf32(x: f32) -> f32 {
    let a = x.abs();
    let z = a * a;
    let p_small = horner(z, [-2.3763017452e-05, -5.7702702470e-03, -2.8481749818e-02, -3.2504209876e-01, 1.2837916613e-01]);
    let q_small = horner(z, [-3.9602282413e-06, 1.3249473704e-04, 5.0813062117e-03, 6.5022252500e-02, 3.9791721106e-01, 1.0]);
    let s = a - 1.0;
    let p_mid = horner(s, [-2.1663755178e-03, 3.5478305072e-02, -1.1089469492e-01, 3.1834661961e-01, -3.7220788002e-01, 4.1485610604e-01, -2.3621185683e-03]);
    let q_mid = horner(s, [1.1984500103e-02, 1.3637083583e-02, 1.2617121637e-01, 7.1828655899e-02, 5.4039794207e-01, 1.0642088205e-01, 1.0]);
    let inv_a = 1.0 / a;
    let t = inv_a * inv_a;
    let r_near = horner(
        t,
        [-9.8143291473e+00, -8.1287437439e+01, -1.8460508728e+02, -1.6239666748e+02, -6.2375331879e+01, -1.0558626175e+01, -6.9385856390e-01, -9.8649440333e-03],
    );
    let s_near = horner(
        t,
        [-6.0424413532e-02, 6.5702495575e+00, 1.0863500214e+02, 4.2900814819e+02, 6.4538726807e+02, 4.3456588745e+02, 1.3765776062e+02, 1.9651271820e+01, 1.0],
    );
    let r_far = horner(t, [-4.8351919556e+02, -1.0250950928e+03, -6.3756646729e+02, -1.6063638306e+02, -1.7757955551e+01, -7.9928326607e-01, -9.8649431020e-03]);
    let s_far = horner(t, [-2.2440952301e+01, 4.7452853394e+02, 2.5530502930e+03, 3.1998581543e+03, 1.5367296143e+03, 3.2579251099e+02, 3.0338060379e+01, 1.0]);
    // fdlibm's boundaries: 1 / 0.35 (0x4036db6d), 0.84375 and 1.25.
    let near = a < f32::from_bits(0x4036_db6d);
    let small = a < 0.84375;
    let head = a < 1.25;
    let (r_tail, s_tail) = if near { (r_near, s_near) } else { (r_far, s_far) };
    let num = if head { if small { p_small } else { p_mid } } else { r_tail };
    let den = if head { if small { q_small } else { q_mid } } else { s_tail };
    let q = num / den;
    let hv = if small { fma32(q, a, a) } else { q + 8.4506291151e-01 };
    let tail = 1.0 - exp32(q - z - 0.5625) * inv_a;
    let y = if head { hv } else { tail };
    f32::from_bits(y.to_bits() | (x.to_bits() & 0x8000_0000))
}

/// erf(x) = 2/√π · e^(−x²) · Σ (2x²)ⁿ x / (1·3·…·(2n+1)): every term positive, so no cancellation;
/// about 1e-15 relative. Slow (up to ~110 terms); for reference checks only.
pub fn erf64(x: f64) -> f64 {
    let a = x.abs();
    if a >= 6.0 {
        return x.signum();
    }
    let (z, mut term, mut sum) = (2.0 * a * a, a, a);
    let mut n = 0.0;
    while term > sum * 1e-17 {
        n += 1.0;
        term *= z / (2.0 * n + 1.0);
        sum += term;
    }
    (std::f64::consts::FRAC_2_SQRT_PI * (-a * a).exp() * sum).min(1.0).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_and_exp_agree() {
        // Abramowitz–Stegun table values.
        for (x, want) in [(0.0, 0.0), (0.1, 0.112_462_916_018_284_9), (0.5, 0.520_499_877_813_046_5), (1.0, 0.842_700_792_949_714_9), (2.0, 0.995_322_265_018_952_7), (3.5, 0.999_999_256_901_627_7)] {
            assert!((erf64(x) - want).abs() < 4e-15, "erf64({x}): {:e}", erf64(x) - want);
            assert!((erf64(-x) + want).abs() < 4e-15);
            assert!((erf32(x as f32) as f64 - want).abs() < 2e-7, "erf32({x})");
        }
        for i in -400..400 {
            let x = i as f32 * 0.05;
            assert!(((erf32(x) as f64) - erf64(x as f64)).abs() < 2e-7, "erf32({x})");
            let e = (x as f64).exp();
            assert!(((exp32(x) as f64) - e).abs() <= 2.5e-7 * e, "exp32({x})");
        }
    }
}
