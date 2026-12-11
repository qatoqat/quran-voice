//! The scalar every op is written over: f32 for training and inference (GEMMs on the packed
//! kernels), f64 for reference gradient checks of the same code (GEMMs as plain loops).

use crate::gemm::{Dims, Mat, MatMut, Op};
use crate::math::{erf32, erf64, exp32, fma32, fma64};
use crate::ops::Cx;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A row-major stored matrix with leading dimension `ld`, used as `op(stored)`.
#[derive(Clone, Copy)]
pub struct View<'a, T> {
    pub data: &'a [T],
    pub ld: usize,
    pub op: Op,
}

impl<'a, T> View<'a, T> {
    pub fn n(data: &'a [T], ld: usize) -> Self {
        View { data, ld, op: Op::N }
    }

    pub fn t(data: &'a [T], ld: usize) -> Self {
        View { data, ld, op: Op::T }
    }
}

pub trait Real:
    Copy
    + Default
    + Send
    + Sync
    + PartialOrd
    + Debug
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    const ZERO: Self;
    const ONE: Self;
    fn of(v: f64) -> Self;
    fn f64(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn erf(self) -> Self;
    fn abs(self) -> Self;
    fn max(self, o: Self) -> Self;
    /// `self·b + c`, fused where the target has FMA.
    fn fma(self, b: Self, c: Self) -> Self;
    /// C (+)= op(A)·op(B), op(A) m×k, op(B) k×n; each output one ascending-k multiply-add chain.
    fn gemm(cx: &Cx, d: Dims, a: View<Self>, b: View<Self>, c: &mut [Self], ldc: usize, acc: bool);
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    fn of(v: f64) -> f32 {
        v as f32
    }
    fn f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn exp(self) -> f32 {
        exp32(self)
    }
    fn ln(self) -> f32 {
        f32::ln(self)
    }
    fn sqrt(self) -> f32 {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn erf(self) -> f32 {
        erf32(self)
    }
    fn abs(self) -> f32 {
        f32::abs(self)
    }
    #[inline(always)]
    fn max(self, o: f32) -> f32 {
        f32::max(self, o)
    }
    #[inline(always)]
    fn fma(self, b: f32, c: f32) -> f32 {
        fma32(self, b, c)
    }
    fn gemm(cx: &Cx, d: Dims, a: View<f32>, b: View<f32>, c: &mut [f32], ldc: usize, acc: bool) {
        fn m<'a>(v: View<'a, f32>) -> Mat<'a> {
            Mat { data: v.data, ld: v.ld, op: v.op }
        }
        cx.gemm.gemm(d, m(a), m(b), MatMut { data: c, ld: ldc }, acc);
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    fn of(v: f64) -> f64 {
        v
    }
    fn f64(self) -> f64 {
        self
    }
    fn exp(self) -> f64 {
        f64::exp(self)
    }
    fn ln(self) -> f64 {
        f64::ln(self)
    }
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn erf(self) -> f64 {
        erf64(self)
    }
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    fn max(self, o: f64) -> f64 {
        f64::max(self, o)
    }
    fn fma(self, b: f64, c: f64) -> f64 {
        fma64(self, b, c)
    }
    fn gemm(_: &Cx, d: Dims, a: View<f64>, b: View<f64>, c: &mut [f64], ldc: usize, acc: bool) {
        let at = |v: &View<f64>, r: usize, col: usize| if v.op == Op::N { v.data[r * v.ld + col] } else { v.data[col * v.ld + r] };
        for i in 0..d.m {
            for j in 0..d.n {
                let o = &mut c[i * ldc + j];
                let mut s = if acc { *o } else { 0.0 };
                for p in 0..d.k {
                    s = at(&a, i, p).fma(at(&b, p, j), s);
                }
                *o = s;
            }
        }
    }
}
