//! Host launchers of the model's ops over device spans, mirroring qv-nn's `ops` signatures and
//! semantics (forwards overwrite, backwards add into every gradient). On the SIMT path without
//! split-K every op repeats qv-nn's f32 arithmetic in its order, so results equal the CPU's.

mod act;
mod attn;
mod ctc;
mod mm;
mod norm;
mod seq;

pub use attn::{AttnT, RopeT};
pub use ctc::CtcRun;
pub use mm::{GemmTap, Taps};
pub use norm::NormT;
pub use seq::{Conv, DSegs, Unet};

use crate::dev::{Store, T};
use crate::error::Result;
use crate::exec::Exec;
use crate::gemm::Path;
use crate::kern::reduce;
use crate::prec::Prec;
use crate::ptx::args::Arg;
use std::cell::{Cell, RefCell};

pub struct Ops<'e> {
    pub e: &'e dyn Exec,
    /// Path and operand scales of each GEMM, by the name `named` set last.
    pub prec: Prec,
    /// Split-K slice rows for weight gradients: faster, but no longer qv-nn's summation order.
    pub split: Option<usize>,
    pub scratch: Store<'e>,
    tag: RefCell<String>,
    slot: Cell<usize>,
    /// The last gradient operand's amax (ptr, len, slot), reused within one backward call.
    memo: Cell<Option<(u64, usize, u64)>>,
    /// Layer taps, when on: every GEMM against SIMT on its own inputs, and tapped tensors.
    pub taps: RefCell<Option<Taps>>,
}

pub(crate) fn u(v: usize) -> Arg {
    assert!(v <= u32::MAX as usize, "{v} does not fit a u32 argument");
    Arg::U32(v as u32)
}

pub(crate) fn f(v: f32) -> Arg {
    Arg::F32(v)
}

/// Blocks covering `n` threads of `block`.
pub(crate) fn cover(n: usize, block: u32) -> [u32; 3] {
    [n.div_ceil(block as usize).max(1) as u32, 1, 1]
}

/// Blocks for a grid-stride loop over `n`.
pub(crate) fn stride(n: usize) -> [u32; 3] {
    [n.div_ceil(256).clamp(1, 8192) as u32, 1, 1]
}

impl<'e> Ops<'e> {
    pub fn new(e: &'e dyn Exec, path: Path, split: Option<usize>) -> Ops<'e> {
        Ops::with(e, Prec::of(path), split)
    }

    pub fn with(e: &'e dyn Exec, prec: Prec, split: Option<usize>) -> Ops<'e> {
        Ops { e, prec, split, scratch: Store::new(e), tag: RefCell::default(), slot: Cell::new(0), memo: Cell::new(None), taps: RefCell::default() }
    }

    pub fn launch(&self, name: &str, grid: [u32; 3], args: &[Arg]) -> Result<()> {
        self.e.launch(name, grid, args)
    }

    /// An `ew`-template kernel over `n` elements.
    pub fn ew(&self, name: &str, n: usize, ptrs: &[T], sc: &[f32]) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        for p in ptrs {
            assert!(p.len >= n, "{name}: operand of {} < {n}", p.len);
        }
        let mut args = vec![u(n)];
        args.extend(ptrs.iter().map(|p| p.arg()));
        args.extend(sc.iter().map(|&x| f(x)));
        self.launch(name, stride(n), &args)
    }

    pub fn fill(&self, x: T, v: f32) -> Result<()> {
        self.ew("ew_fill", x.len, &[x], &[v])
    }

    pub fn copy(&self, x: T, y: T) -> Result<()> {
        self.ew("act_copy", x.len, &[x, y], &[])
    }

    /// `y = x·k`.
    pub fn scale(&self, x: T, k: f32, y: T) -> Result<()> {
        self.ew("ew_scale", x.len, &[x, y], &[k])
    }

    /// `y += x`.
    pub fn add(&self, x: T, y: T) -> Result<()> {
        self.ew("ew_add", x.len, &[y, x, y], &[])
    }

    /// `out += ` the column sums of rows×width `x`, over 256-row partials in order.
    pub fn col_sum(&self, x: T, width: usize, out: T) -> Result<()> {
        let rows = x.len / width;
        let chunks = rows.div_ceil(256);
        if chunks == 0 {
            return Ok(());
        }
        let part = self.scratch.get("colsum.part", chunks * width)?;
        let grid = [width.div_ceil(reduce::BLOCK as usize) as u32, chunks as u32, 1];
        self.launch("red_cols", grid, &[part.arg(), x.arg(), u(rows), u(width), u(width), u(256)])?;
        self.reduce_into(part, chunks, width, width, out)
    }

    /// `out[i] += Σ_c part[c·stride + i]`, c ascending.
    pub fn reduce_into(&self, part: T, count: usize, n: usize, stride_: usize, out: T) -> Result<()> {
        let args = [out.arg(), part.arg(), u(n), u(count), u(stride_), u(1)];
        self.launch("red_slices", [n.div_ceil(reduce::BLOCK as usize).clamp(1, 4096) as u32, 1, 1], &args)
    }

    /// `out += (Σ_c part[c·stride + i])`: the partials summed from zero first, as qv-nn's
    /// `par::reduce` into a zeroed buffer followed by `add` (LayerNorm and depthwise weights).
    pub fn reduce_then_add(&self, part: T, count: usize, n: usize, stride_: usize, out: T) -> Result<()> {
        let args = [out.arg(), part.arg(), u(n), u(count), u(stride_), u(2)];
        self.launch("red_slices", [n.div_ceil(reduce::BLOCK as usize).clamp(1, 4096) as u32, 1, 1], &args)
    }

    pub fn exec(&self) -> &'e dyn Exec {
        self.e
    }
}
