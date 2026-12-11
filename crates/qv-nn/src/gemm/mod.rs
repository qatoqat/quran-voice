//! Packed f32 GEMM: C (+)= op(A)·op(B), single or batched, on the pool. B is packed into 32-column
//! panels (or comes pre-packed, as weights do), A into per-task row groups; register tiles are
//! picked at run time (AVX-512F, then AVX2+FMA, then portable). Each output is one ascending-k
//! multiply-add chain, so results do not depend on the thread count, tiling or m.

mod bf16;
mod drive;
mod pack;
mod portable;
mod task;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::buf::AVec;
use crate::pool::Pool;

/// Columns per B panel (two zmm, four ymm).
pub(crate) const NR: usize = 32;
/// k values per packed A block.
pub(crate) const KC: usize = 256;

/// `tile(k, a, b, panel_stride, b_k_stride, c, ldc, accumulate)`.
pub(crate) type Kern = unsafe fn(usize, *const f32, *const f32, usize, usize, *mut f32, usize, bool);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Portable,
    Avx2,
    Avx512,
}

impl Isa {
    pub fn detect() -> Isa {
        [Isa::Avx512, Isa::Avx2].into_iter().find(|i| i.available()).unwrap_or(Isa::Portable)
    }

    pub fn available(self) -> bool {
        match self {
            Isa::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => is_x86_feature_detected!("avx512f"),
            #[cfg(not(target_arch = "x86_64"))]
            _ => false,
        }
    }

    pub fn all_available() -> Vec<Isa> {
        [Isa::Avx512, Isa::Avx2, Isa::Portable].into_iter().filter(|i| i.available()).collect()
    }

    pub(crate) fn mr(self) -> usize {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => x86::MR512,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => x86::MR256,
            _ => portable::MR,
        }
    }

    pub(crate) fn kernels(self, r: usize) -> (Kern, usize, Kern) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => x86::kernels512(r),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => x86::kernels256(r),
            _ => portable::kernels(r),
        }
    }
}

/// Whether a stored matrix is used as is or transposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    N,
    T,
}

/// A row-major stored matrix with leading dimension `ld`, used as `op(stored)`.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: &'a [f32],
    pub ld: usize,
    pub op: Op,
}

impl<'a> Mat<'a> {
    pub fn n(data: &'a [f32], ld: usize) -> Mat<'a> {
        Mat { data, ld, op: Op::N }
    }

    pub fn t(data: &'a [f32], ld: usize) -> Mat<'a> {
        Mat { data, ld, op: Op::T }
    }

    /// Values a rows×cols use of the matrix spans.
    fn span(&self, rows: usize, cols: usize) -> usize {
        let (r, c) = if self.op == Op::N { (rows, cols) } else { (cols, rows) };
        assert!(self.ld >= c, "leading dimension {} < {c}", self.ld);
        if r == 0 || c == 0 { 0 } else { (r - 1) * self.ld + c }
    }
}

pub struct MatMut<'a> {
    pub data: &'a mut [f32],
    pub ld: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// `count` products whose A, B and C start `sa`, `sb`, `sc` values apart.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    pub count: usize,
    pub sa: usize,
    pub sb: usize,
    pub sc: usize,
}

/// op(B) (k×n) packed once as ⌈n/32⌉ panels of [k][32], for weights used in many products.
#[derive(Clone, Debug)]
pub struct PackedB {
    pub k: usize,
    pub n: usize,
    data: AVec,
}

impl PackedB {
    pub fn new(b: Mat, k: usize, n: usize) -> PackedB {
        assert!(b.data.len() >= b.span(k, n), "B is shorter than {k}×{n}");
        let np = n.div_ceil(NR);
        let mut data = AVec::zeros(np * k * NR);
        for (j, dst) in data.chunks_exact_mut((k * NR).max(1)).take(np).enumerate() {
            pack::pack_b(b.data, b.ld, b.op, k, n, j, dst);
        }
        PackedB { k, n, data }
    }
}

/// Products with fewer k values stay f32 under Prec::Bf16.
pub(crate) const BF16_MIN_K: usize = 32;

/// The arithmetic of the products: f32 throughout, or A and B rounded to bf16 with f32
/// accumulation (where the CPU has AVX-512 BF16; elsewhere f32). Pre-packed B stays f32.
/// Bf16Bwd is f32 in a network's forward and Bf16 in its backward (`Cx::forward`, `Cx::backward`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prec {
    F32,
    Bf16,
    Bf16Bwd,
}

impl Prec {
    /// The precision of training steps (`Cx::train`): `QV_NN_BF16=1` Bf16, `QV_NN_BF16=bwd` Bf16Bwd,
    /// default F32 (and always F32 in this crate's tests). Every other Gemm is F32 unless asked.
    pub fn from_env() -> Prec {
        static P: std::sync::OnceLock<Prec> = std::sync::OnceLock::new();
        *P.get_or_init(|| match std::env::var("QV_NN_BF16").as_deref() {
            _ if cfg!(test) => Prec::F32,
            Ok("1") => Prec::Bf16,
            Ok("bwd") => Prec::Bf16Bwd,
            _ => Prec::F32,
        })
    }

    /// Whether Bf16 products actually run in bf16 on this CPU.
    pub fn bf16_available() -> bool {
        bf16::available()
    }
}

/// Which compiled tiles run, at which precision, on which pool (none: the caller's thread only).
#[derive(Clone, Copy)]
pub struct Gemm<'p> {
    pub isa: Isa,
    pub pool: Option<&'p Pool>,
    pub prec: Prec,
}

impl<'p> Gemm<'p> {
    pub fn new(pool: Option<&'p Pool>) -> Gemm<'p> {
        Gemm { isa: Isa::detect(), pool, prec: Prec::F32 }
    }

    pub fn with_isa(isa: Isa, pool: Option<&'p Pool>) -> Gemm<'p> {
        assert!(isa.available(), "{isa:?} is not available on this CPU");
        Gemm { isa, pool, prec: Prec::F32 }
    }

    pub fn with_prec(self, prec: Prec) -> Gemm<'p> {
        Gemm { prec, ..self }
    }

    /// C (+)= op(A)·op(B), op(A) m×k, op(B) k×n.
    pub fn gemm(&self, d: Dims, a: Mat, b: Mat, c: MatMut, acc: bool) {
        drive::run(self, d, Batch { count: 1, sa: 0, sb: 0, sc: 0 }, a, drive::BSrc::Mat(b), c, acc);
    }

    /// C (+)= op(A)·B with B pre-packed; m = 1 is the streaming GEMV.
    pub fn gemm_packed(&self, m: usize, a: Mat, b: &PackedB, c: MatMut, acc: bool) {
        let d = Dims { m, n: b.n, k: b.k };
        drive::run(self, d, Batch { count: 1, sa: 0, sb: 0, sc: 0 }, a, drive::BSrc::Packed(b), c, acc);
    }

    pub fn gemm_batched(&self, d: Dims, batch: Batch, a: Mat, b: Mat, c: MatMut, acc: bool) {
        drive::run(self, d, batch, a, drive::BSrc::Mat(b), c, acc);
    }

    /// C = A·B, all contiguous: A m×k, B k×n.
    pub fn matmul(&self, a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
        let Dims { n, k, .. } = d;
        self.gemm(d, Mat::n(a, k), Mat::n(b, n), MatMut { data: c, ld: n }, false);
    }

    /// C (+)= Aᵀ·B with A stored k×m and B k×n: the weight gradient Xᵀ·dY.
    pub fn matmul_tn(&self, a: &[f32], b: &[f32], c: &mut [f32], d: Dims, acc: bool) {
        let Dims { m, n, .. } = d;
        self.gemm(d, Mat::t(a, m), Mat::n(b, n), MatMut { data: c, ld: n }, acc);
    }

    /// C (+)= A·Bᵀ with A m×k and B stored n×k: the input gradient dY·Wᵀ.
    pub fn matmul_nt(&self, a: &[f32], b: &[f32], c: &mut [f32], d: Dims, acc: bool) {
        let Dims { n, k, .. } = d;
        self.gemm(d, Mat::n(a, k), Mat::t(b, k), MatMut { data: c, ld: n }, acc);
    }
}
