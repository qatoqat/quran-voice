//! Per-thread semantics of everything that is not memory or warp-collective, on raw register
//! bits (a u64 per register).

use super::ins::{Ar, Cmp, Ty, Un};

fn f32b(v: u64) -> f32 {
    f32::from_bits(v as u32)
}

fn f64b(v: u64) -> f64 {
    f64::from_bits(v)
}

/// Integer, float and predicate arithmetic on raw bits.
pub fn arith(a: Ar, ty: Ty, x: u64, y: u64, z: u64) -> Option<u64> {
    use Ar::*;
    let r = match ty {
        Ty::F32 => {
            let (x, y, z) = (f32b(x), f32b(y), f32b(z));
            (match a {
                Add => x + y,
                Sub => x - y,
                MulLo => x * y,
                Fma => x.mul_add(y, z),
                Min => x.min(y),
                Max => x.max(y),
                Div => x / y,
                _ => return None,
            })
            .to_bits() as u64
        }
        Ty::F64 => {
            let (x, y, z) = (f64b(x), f64b(y), f64b(z));
            (match a {
                Add => x + y,
                Sub => x - y,
                MulLo => x * y,
                Fma => x.mul_add(y, z),
                Min => x.min(y),
                Max => x.max(y),
                Div => x / y,
                _ => return None,
            })
            .to_bits()
        }
        Ty::Pred => match a {
            And => x & y,
            Or => x | y,
            Xor => x ^ y,
            _ => return None,
        },
        _ => {
            let bits = ty.bytes() as u32 * 8;
            match a {
                Add => x.wrapping_add(y),
                Sub => x.wrapping_sub(y),
                MulLo => x.wrapping_mul(y),
                MulWide => (x as u32 as u64) * (y as u32 as u64),
                Mad => x.wrapping_mul(y).wrapping_add(z),
                Min if ty == Ty::S32 => (x as i32).min(y as i32) as u32 as u64,
                Min => ty.mask(x).min(ty.mask(y)),
                Max if ty == Ty::S32 => (x as i32).max(y as i32) as u32 as u64,
                Max => ty.mask(x).max(ty.mask(y)),
                Div | Rem if ty == Ty::S32 || ty == Ty::S64 => return None,
                // PTX leaves division by zero undefined; all ones flags it in tests.
                Div => ty.mask(x).checked_div(ty.mask(y)).unwrap_or(u64::MAX),
                Rem => ty.mask(x).checked_rem(ty.mask(y)).unwrap_or(u64::MAX),
                And => x & y,
                Or => x | y,
                Xor => x ^ y,
                Shl => {
                    if y >= bits as u64 {
                        0
                    } else {
                        x << y
                    }
                }
                Shr if ty == Ty::S32 => ((x as i32) >> y.min(31)) as u32 as u64,
                Shr => {
                    if y >= bits as u64 {
                        0
                    } else {
                        ty.mask(x) >> y
                    }
                }
                Fma => return None,
            }
        }
    };
    Some(if a == MulWide { r } else { ty.mask(r) })
}

pub fn compare(c: Cmp, ty: Ty, x: u64, y: u64) -> bool {
    let o = match ty {
        Ty::F32 => f32b(x).partial_cmp(&f32b(y)),
        Ty::F64 => f64b(x).partial_cmp(&f64b(y)),
        Ty::S32 => Some((x as i32).cmp(&(y as i32))),
        Ty::S64 => Some((x as i64).cmp(&(y as i64))),
        _ => Some(ty.mask(x).cmp(&ty.mask(y))),
    };
    use std::cmp::Ordering::*;
    match (c, o) {
        (Cmp::Nan, o) => o.is_none(),
        // Float comparisons are ordered: false whenever an operand is NaN.
        (_, None) => false,
        (Cmp::Eq, Some(o)) => o == Equal,
        (Cmp::Ne, Some(o)) => o != Equal,
        (Cmp::Lt, Some(o)) => o == Less,
        (Cmp::Le, Some(o)) => o != Greater,
        (Cmp::Gt, Some(o)) => o == Greater,
        (Cmp::Ge, Some(o)) => o != Less,
    }
}

/// `cvt` between the types the kernels use; f16 rounding is to nearest even.
pub fn convert(d: Ty, s: Ty, v: u64) -> Option<u64> {
    Some(match (d, s) {
        (Ty::U64, Ty::U32) => v & 0xFFFF_FFFF,
        (Ty::U32, Ty::U64) => v & 0xFFFF_FFFF,
        (Ty::F64, Ty::F32) => (f32b(v) as f64).to_bits(),
        (Ty::F32, Ty::F64) => (f64b(v) as f32).to_bits() as u64,
        (Ty::F16, Ty::F32) => super::half::from_f32(f32b(v)) as u64,
        (Ty::F32, Ty::F16) => super::half::to_f32(v as u16).to_bits() as u64,
        (Ty::F64, Ty::S32) => (v as u32 as i32 as f64).to_bits(),
        (Ty::F64, Ty::U32) => (v as u32 as f64).to_bits(),
        (Ty::F32, Ty::U32) => (v as u32 as f32).to_bits() as u64,
        _ => return None,
    })
}

/// `neg`, `abs` (sign bit only, as PTX) and correctly rounded `sqrt.rn`.
pub fn unary(u: Un, ty: Ty, x: u64) -> Option<u64> {
    Some(match (u, ty) {
        (Un::Neg, Ty::F32) => x ^ 0x8000_0000,
        (Un::Abs, Ty::F32) => x & 0x7FFF_FFFF,
        (Un::Neg, Ty::F64) => x ^ (1 << 63),
        (Un::Abs, Ty::F64) => x & !(1 << 63),
        (Un::Sqrt, Ty::F32) => f32b(x).sqrt().to_bits() as u64,
        (Un::Sqrt, Ty::F64) => f64b(x).sqrt().to_bits(),
        (Un::Neg, Ty::S32) => (x as u32).wrapping_neg() as u64,
        _ => return None,
    })
}
