//! Burn-free kernels of the fast streaming pass (fast.rs). Std only and no crate paths, so the file
//! also compiles on its own: that is how its wasm32/aarch64 builds are checked without building Burn
//! for them.

/// Rows per register tile.
pub(crate) const MR: usize = 4;
/// One 64-byte line (two AVX2 registers) per k step; 8 on wasm32 so the 4×NR accumulators fit V8's
/// 16 xmm registers.
pub(crate) const NR: usize = if cfg!(target_arch = "wasm32") { 8 } else { 16 };
/// `mul_add` is one instruction only where the target has FMA; elsewhere it is a libm call.
const FMA: bool = cfg!(any(target_feature = "fma", target_arch = "aarch64"));
/// LayerNormConfig's default, used by every norm in ModelConfig; Burn keeps LayerNorm's epsilon
/// private.
const LN_EPS: f32 = 1e-5;
/// burn-flex's SIMD width on this build: its LayerNorm and softmax sums run in 16 lanes under
/// AVX-512 and 8 otherwise. The same lanes and reduction reproduce those sums bit for bit.
const LANES: usize = if cfg!(target_feature = "avx512f") { 16 } else { 8 };
/// Longest run of k summed in one chain. gemm (gemm-common's kernel_params, which Burn's matmul and
/// conv run on) splits k into ⌈k/512⌉ equal blocks on x86 L1 sizes and adds the block sums; the
/// same split reproduces its sums bit for bit on x86-64 at the production shapes (chunk ≥ 8, so
/// t ≥ 4 rows at both rates). Chunks below 8 reach gemm's small-matrix blocks and gemv, and p·V
/// over more than 512 cached keys is k-blocked as well; fast.rs follows neither, so there the
/// log-probs agree within about 1e-4.
const KC: usize = 512;

/// Which compilation of the matmul loop runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// Compiled for the build target (simd128 on wasm32; baseline or target-cpu features on x86_64).
    Portable,
    /// The same loop compiled with AVX2+FMA.
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
}

impl Isa {
    pub(crate) fn detect() -> Isa {
        #[cfg(target_arch = "x86_64")]
        if avx2_fma() {
            return Isa::Avx2Fma;
        }
        Isa::Portable
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2_fma() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// One k step of a panel: exactly one cache line (half a line on wasm32), aligned so no load
/// splits. Rust's allocator honours the alignment; a plain `Vec<f32>` would sit at 16 mod 64.
#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(64)))]
#[cfg_attr(target_arch = "wasm32", repr(C, align(32)))]
struct Row([f32; NR]);

/// `y = x·W + b` for rows of `k` values. W is stored as ⌈n/NR⌉ panels of `k` Rows (zeros past
/// column `n`), so each weight is read once per row group, front to back.
pub(crate) struct Packed {
    pub(crate) k: usize,
    pub(crate) n: usize,
    w: Vec<Row>,
    b: Vec<f32>,
}

impl Packed {
    /// Packs the k×n matrix given as `w(row, col)`. The closure is where callers fold in layout
    /// permutations.
    pub(crate) fn new(k: usize, n: usize, w: impl Fn(usize, usize) -> f32, b: Vec<f32>) -> Packed {
        assert!(k > 0 && b.len() == n, "a {k}×{n} matrix needs k > 0 and {n} biases, got {}", b.len());
        let mut rows = Vec::with_capacity(n.div_ceil(NR) * k);
        for p in 0..n.div_ceil(NR) {
            for r in 0..k {
                rows.push(Row(std::array::from_fn(|j| if p * NR + j < n { w(r, p * NR + j) } else { 0.0 })));
            }
        }
        Packed { k, n, w: rows, b }
    }

    /// `y = x·W + b` for the rows of `x`, packing them in `xs`; every value of `y` is written.
    pub(crate) fn apply(&self, isa: Isa, x: &[f32], xs: &mut Vec<[f32; MR]>, y: &mut [f32]) {
        let m = x.len() / self.k;
        assert_eq!(m * self.k, x.len(), "input is not whole rows of {}", self.k);
        assert_eq!(y.len(), m * self.n, "output is not {m} rows of {}", self.n);
        let xs = pack_rows(x, self.k, xs);
        match isa {
            // SAFETY: avx2_fma() has just confirmed the two features apply_avx2 is compiled for.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2Fma if avx2_fma() => unsafe { self.apply_avx2(xs, m, y) },
            _ => self.apply_with::<FMA>(xs, m, y),
        }
    }

    /// `apply_with` compiled for AVX2+FMA.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn apply_avx2(&self, xs: &[[f32; MR]], m: usize, y: &mut [f32]) {
        self.apply_with::<true>(xs, m, y)
    }

    #[inline(always)]
    fn apply_with<const FUSED: bool>(&self, xs: &[[f32; MR]], m: usize, y: &mut [f32]) {
        let kc = self.k.div_ceil(self.k.div_ceil(KC));
        // Panel-outer: each weight leaves DRAM once; the second row group re-reads it from L1/L2.
        for (p, panel) in self.w.chunks_exact(self.k).enumerate() {
            let n0 = p * NR;
            let width = NR.min(self.n - n0);
            let bias = &self.b[n0..n0 + width];
            for (g, rows) in xs.chunks_exact(self.k).enumerate() {
                let mut acc = [[0.0; NR]; MR];
                for (xb, wb) in rows.chunks(kc).zip(panel.chunks(kc)) {
                    for (acc, part) in acc.iter_mut().zip(tile::<FUSED>(xb, wb)) {
                        for (a, p) in acc.iter_mut().zip(part) {
                            *a += p;
                        }
                    }
                }
                for (i, a) in acc.iter().enumerate().take(m - g * MR) {
                    let out = &mut y[(g * MR + i) * self.n + n0..][..width];
                    // The bias goes on after the k-sum, as Burn's matmul then add.
                    for ((o, &v), &b) in out.iter_mut().zip(a).zip(bias) {
                        *o = v + b;
                    }
                }
            }
        }
    }
}

/// Rows of `x` as [⌈m/MR⌉][k][MR] in `buf`, zero rows past m, so `tile` reads both operands as
/// plain iterators (no bounds checks, no remainder loop).
fn pack_rows<'a>(x: &[f32], k: usize, buf: &'a mut Vec<[f32; MR]>) -> &'a [[f32; MR]] {
    let len = (x.len() / k).div_ceil(MR) * k;
    if buf.len() < len {
        buf.resize(len, [0.0; MR]);
    }
    let xs = &mut buf[..len];
    for (group, rows) in xs.chunks_exact_mut(k).zip(x.chunks(MR * k)) {
        for (i, row) in rows.chunks_exact(k).enumerate() {
            for (dst, &v) in group.iter_mut().zip(row) {
                dst[i] = v;
            }
        }
        for i in rows.len() / k..MR {
            group.iter_mut().for_each(|dst| dst[i] = 0.0);
        }
    }
    xs
}

/// MR×NR outputs over one k block: one multiply-add chain per output, in ascending k.
#[inline(always)]
fn tile<const FUSED: bool>(xs: &[[f32; MR]], ws: &[Row]) -> [[f32; NR]; MR] {
    let mut acc = [[0.0; NR]; MR];
    for (a, w) in xs.iter().zip(ws) {
        for (acc, &a) in acc.iter_mut().zip(a) {
            for (o, &w) in acc.iter_mut().zip(&w.0) {
                *o = if FUSED { a.mul_add(w, *o) } else { a * w + *o };
            }
        }
    }
    acc
}

/// LayerNorm over rows of `g.len()` values; `b` is zeros when Burn's beta is `None`.
pub(crate) struct Norm {
    pub(crate) g: Vec<f32>,
    pub(crate) b: Vec<f32>,
}

impl Norm {
    /// burn-flex's three passes: mean, centred biased variance, (x − mean)·(inv_std·γ) + β.
    pub(crate) fn apply(&self, x: &mut [f32]) {
        let d = self.g.len();
        debug_assert_eq!(x.len() % d, 0);
        for row in x.chunks_exact_mut(d) {
            let (sum, tail) = lanes(row, |l, v| l + v);
            let mean = tail.iter().fold(sum, |s, &v| s + v) / d as f32;
            let (sum, tail) = lanes(row, |l, v| fma(v - mean, v - mean, l));
            let var = tail.iter().fold(sum, |s, &v| s + (v - mean) * (v - mean)) / d as f32;
            let inv = 1.0 / (var + LN_EPS).sqrt();
            for ((v, g), b) in row.iter_mut().zip(&self.g).zip(&self.b) {
                *v = (*v - mean) * (inv * g) + b;
            }
        }
    }

    /// `x` normed into `out`.
    pub(crate) fn apply_to(&self, x: &[f32], out: &mut [f32]) {
        out.copy_from_slice(x);
        self.apply(out);
    }
}

/// flex's vector sum: `acc(lane, v)` over whole vectors of LANES, then the halving reduction of
/// macerator's `reduce_add` (`_mm512_reduce_add_ps` under AVX-512). Returns the sum and the tail
/// past the last whole vector, which each flex kernel adds in its own way.
fn lanes(x: &[f32], acc: impl Fn(f32, f32) -> f32) -> (f32, &[f32]) {
    let (chunks, tail) = x.as_chunks::<LANES>();
    let mut l = [0f32; LANES];
    for c in chunks {
        for (l, &v) in l.iter_mut().zip(c) {
            *l = acc(*l, v);
        }
    }
    (halve(l), tail)
}

/// Lane i + w onto lane i, halving w down to one lane: the order of macerator's `reduce_add` and
/// gemm's `reduce_sum`.
fn halve<const N: usize>(mut l: [f32; N]) -> f32 {
    let mut w = N;
    while w > 1 {
        w /= 2;
        for i in 0..w {
            l[i] += l[i + w];
        }
    }
    l[0]
}

/// One entry of gemm's horizontal kernel, which Burn's q·kᵀ runs on while the score matrix has
/// at most 256 entries: eight FMA lanes along k (x86-64's AVX2 kernel), the tail folded into the
/// first lanes as its zero-padded load does, reduced by halving.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let ((ca, ta), (cb, tb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut l = [0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for ((l, &x), &y) in l.iter_mut().zip(x).zip(y) {
            *l = fma(x, y, *l);
        }
    }
    for ((l, &x), &y) in l.iter_mut().zip(ta).zip(tb) {
        *l = fma(x, y, *l);
    }
    halve(l)
}

/// `a·b + c` the way flex's `mul_add` and gemm compute it: one rounding where the target has FMA,
/// two elsewhere (wasm32), where a fused op would be a libm call.
#[inline(always)]
pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// burn-flex's `exp_f32` (vendor/burn-flex/src/simd/portable.rs). Branch-free and always inlined,
/// so slice loops over it and the activations below vectorise.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    let xc = x.max(-104.0).min(89.0);
    let magic = 12_582_912.0f32;
    let t = xc * std::f32::consts::LOG2_E + magic;
    let nf = t - magic;
    let n = t.to_bits() as i32 - magic.to_bits() as i32;
    let r = xc - nf * 0.693_359_4 - nf * -2.121_944_4e-4;
    let mut p = 1.987_569_1e-4f32;
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_6e-1, 0.5] {
        p = fma(p, r, c);
    }
    let y = fma(p, r * r, r) + 1.0;
    let n1 = n >> 1;
    let n2 = n - n1;
    let out = y * f32::from_bits(((n1 + 127) << 23) as u32) * f32::from_bits(((n2 + 127) << 23) as u32);
    if x.is_nan() { x } else { out }
}

/// burn-flex's Sigmoid: `e = exp(−|x|)` never overflows.
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    let e = exp(-x.abs());
    let s = 1.0 / (1.0 + e);
    if x >= 0.0 { s } else { e * s }
}

/// burn-flex's scalar sigmoid on libm's exp, which Burn's GLU runs: its gate is a strided half of
/// pw1's output, and flex vectorises only contiguous tensors.
pub(crate) fn sigmoid_libm(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
fn horner<const N: usize>(x: f32, c: [f32; N]) -> f32 {
    let mut p = c[0];
    for &ci in &c[1..] {
        p = fma(p, x, ci);
    }
    p
}

/// burn-flex's `erf_f32`: fdlibm's rational pieces, all evaluated, numerator and denominator
/// selected, one division.
#[allow(clippy::excessive_precision)]
#[inline(always)]
fn erf(x: f32) -> f32 {
    let a = x.abs();
    let z = a * a;
    let p_small = horner(z, [-2.3763017452e-05, -5.7702702470e-03, -2.8481749818e-02, -3.2504209876e-01, 1.2837916613e-01]);
    let q_small = horner(z, [-3.9602282413e-06, 1.3249473704e-04, 5.0813062117e-03, 6.5022252500e-02, 3.9791721106e-01, 1.0]);
    let s = a - 1.0;
    let p_mid = horner(
        s,
        [-2.1663755178e-03, 3.5478305072e-02, -1.1089469492e-01, 3.1834661961e-01, -3.7220788002e-01, 4.1485610604e-01, -2.3621185683e-03],
    );
    let q_mid = horner(
        s,
        [1.1984500103e-02, 1.3637083583e-02, 1.2617121637e-01, 7.1828655899e-02, 5.4039794207e-01, 1.0642088205e-01, 1.0],
    );
    let inv_a = 1.0 / a;
    let t = inv_a * inv_a;
    let r_near = horner(
        t,
        [
            -9.8143291473e+00,
            -8.1287437439e+01,
            -1.8460508728e+02,
            -1.6239666748e+02,
            -6.2375331879e+01,
            -1.0558626175e+01,
            -6.9385856390e-01,
            -9.8649440333e-03,
        ],
    );
    let s_near = horner(
        t,
        [
            -6.0424413532e-02,
            6.5702495575e+00,
            1.0863500214e+02,
            4.2900814819e+02,
            6.4538726807e+02,
            4.3456588745e+02,
            1.3765776062e+02,
            1.9651271820e+01,
            1.0,
        ],
    );
    let r_far = horner(
        t,
        [-4.8351919556e+02, -1.0250950928e+03, -6.3756646729e+02, -1.6063638306e+02, -1.7757955551e+01, -7.9928326607e-01, -9.8649431020e-03],
    );
    let s_far = horner(
        t,
        [-2.2440952301e+01, 4.7452853394e+02, 2.5530502930e+03, 3.1998581543e+03, 1.5367296143e+03, 3.2579251099e+02, 3.0338060379e+01, 1.0],
    );
    // fdlibm's boundaries: 1 / 0.35 (0x4036db6d), 0.84375 and 1.25.
    let near = a < f32::from_bits(0x4036_db6d);
    let small = a < 0.84375;
    let head = a < 1.25;
    let (r_tail, s_tail) = if near { (r_near, s_near) } else { (r_far, s_far) };
    let num = if head { if small { p_small } else { p_mid } } else { r_tail };
    let den = if head { if small { q_small } else { q_mid } } else { s_tail };
    let q = num / den;
    let hv = if small { fma(q, a, a) } else { q + 8.4506291151e-01 };
    let tail = 1.0 - exp(q - z - 0.5625) * inv_a;
    let y = if head { hv } else { tail };
    f32::from_bits(y.to_bits() | (x.to_bits() & 0x8000_0000))
}

/// Burn's exact GELU (flex's Gelu lane op), never the tanh form.
#[inline(always)]
pub(crate) fn gelu(x: f32) -> f32 {
    x * (0.5 * (erf(x * std::f32::consts::FRAC_1_SQRT_2) + 1.0))
}

/// burn-flex's row softmax: max, `e = exp(x − max)`, then `e·(1/sum)`.
pub(crate) fn softmax(p: &mut [f32]) {
    let max = p.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    for v in p.iter_mut() {
        *v = exp(*v - max);
    }
    let (sum, tail) = lanes(p, |l, v| l + v);
    let inv = 1.0 / (sum + tail.iter().sum::<f32>());
    for v in p.iter_mut() {
        *v *= inv;
    }
}

/// Burn's default log_softmax: `s = x − max`, then `s − ln Σ exp(s)`.
pub(crate) fn log_softmax(r: &mut [f32]) {
    let max = r.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    for v in r.iter_mut() {
        *v -= max;
    }
    let (sum, tail) = lanes(r, |l, v| l + exp(v));
    let lse = (sum + tail.iter().map(|&v| exp(v)).sum::<f32>()).ln();
    for v in r.iter_mut() {
        *v -= lse;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Covers n not a multiple of NR, m not a multiple of MR, and the unfused (wasm) arithmetic on
    /// this machine.
    #[test]
    fn packed_matches_naive() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        for (m, k, n) in [(1, 1, 1), (3, 7, 17), (4, 192, 768), (5, 9, 36), (8, 1216, 192), (8, 768, 192), (152, 576, 64), (9, 33, 15), (663, 9, 64)] {
            let w: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
            let b: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let p = Packed::new(k, n, |r, c| w[r * n + c], b.clone());
            let want: Vec<f64> = (0..m * n)
                .map(|i| b[i % n] as f64 + (0..k).map(|j| x[i / n * k + j] as f64 * w[j * n + i % n] as f64).sum::<f64>())
                .collect();
            // Stale NaNs in the buffers must never reach an output.
            let run = |isa| {
                let (mut xs, mut y) = (vec![[f32::NAN; MR]; 5], vec![f32::NAN; m * n]);
                p.apply(isa, &x, &mut xs, &mut y);
                y
            };
            let mut unfused = vec![0.0; m * n];
            p.apply_with::<false>(pack_rows(&x, k, &mut vec![[f32::NAN; MR]; 5]), m, &mut unfused);
            for (name, got) in [("detected", run(Isa::detect())), ("portable", run(Isa::Portable)), ("unfused", unfused)] {
                assert_eq!(got.len(), m * n);
                let err = got.iter().zip(&want).map(|(&g, w)| (g as f64 - w).abs()).fold(0.0, f64::max);
                assert!(err <= 1e-4 && got.iter().all(|v| v.is_finite()), "{name} {m}×{k}×{n}: max abs diff {err}");
            }
        }
    }
}
