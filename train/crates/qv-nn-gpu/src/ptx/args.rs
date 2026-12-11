//! Kernel parameter types and argument values: the same list emits `ld.param` and packs the
//! host's `cuLaunchKernel` argument array, so the two cannot drift apart.

use crate::error::{Result, invalid};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PTy {
    U32,
    U64,
    F32,
}

impl PTy {
    pub fn ptx(self) -> &'static str {
        match self {
            PTy::U32 => "u32",
            PTy::U64 => "u64",
            PTy::F32 => "f32",
        }
    }

    pub fn bytes(self) -> usize {
        if self == PTy::U64 { 8 } else { 4 }
    }
}

/// One launch argument; device pointers are `U64`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg {
    U32(u32),
    U64(u64),
    F32(f32),
}

impl Arg {
    pub fn ty(self) -> PTy {
        match self {
            Arg::U32(_) => PTy::U32,
            Arg::U64(_) => PTy::U64,
            Arg::F32(_) => PTy::F32,
        }
    }

    /// Little-endian bits in an 8-byte slot; the driver reads `ty().bytes()` of them.
    pub fn slot(self) -> u64 {
        match self {
            Arg::U32(v) => v as u64,
            Arg::U64(v) => v,
            Arg::F32(v) => v.to_bits() as u64,
        }
    }
}

pub fn check_args(kernel: &str, params: &[PTy], args: &[Arg]) -> Result<()> {
    if params.len() != args.len() {
        return invalid(format!("{kernel} takes {} arguments, got {}", params.len(), args.len()));
    }
    for (i, (p, a)) in params.iter().zip(args).enumerate() {
        if *p != a.ty() {
            return invalid(format!("{kernel} argument {i} is {p:?}, got {a:?}"));
        }
    }
    Ok(())
}

/// Byte offsets of each parameter in the `.param` space (natural alignment).
pub fn offsets(params: &[PTy]) -> (Vec<usize>, usize) {
    let mut off = 0usize;
    let v = params
        .iter()
        .map(|p| {
            off = off.next_multiple_of(p.bytes());
            let o = off;
            off += p.bytes();
            o
        })
        .collect();
    (v, off)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_are_checked_and_packed() {
        let p = [PTy::U64, PTy::U32, PTy::F32, PTy::U64];
        assert!(check_args("k", &p, &[Arg::U64(1), Arg::U32(2), Arg::F32(1.0), Arg::U64(3)]).is_ok());
        assert!(check_args("k", &p, &[Arg::U64(1), Arg::U32(2)]).is_err());
        assert!(check_args("k", &p, &[Arg::U64(1), Arg::F32(2.0), Arg::F32(1.0), Arg::U64(3)]).is_err());
        assert_eq!(Arg::F32(1.0).slot(), 0x3F80_0000);
        assert_eq!(offsets(&p), (vec![0, 8, 12, 16], 24));
    }
}
