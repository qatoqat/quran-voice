//! The model's ops, forward and hand-written backward, over 2-D row-major `[rows, width]`
//! activations. A batch is sequences packed back to back with no padding (`Seg`); ops along time
//! stop at segment edges. Forward functions overwrite their outputs; backward functions *add* into
//! every gradient they produce (inputs and parameters), so residuals, skips and shared inputs need
//! no extra pass and callers zero gradient buffers once. Every reduction runs in a fixed order, so
//! results are bit-identical for any thread count.

pub mod act;
pub mod attn;
pub mod conv2d;
pub mod dropout;
pub mod dwconv;
pub mod linear;
pub mod norm;
pub(crate) mod par;
pub mod rope;
pub mod softmax;
pub mod unet;

use crate::gemm::{Gemm, Prec};
use crate::pool::Pool;

/// Where ops run: the GEMM's ISA and the pool (none: the caller's thread only).
#[derive(Clone, Copy)]
pub struct Cx<'p> {
    pub gemm: Gemm<'p>,
}

impl<'p> Cx<'p> {
    pub fn new(pool: Option<&'p Pool>) -> Cx<'p> {
        Cx { gemm: Gemm::new(pool) }
    }

    pub fn serial() -> Cx<'static> {
        Cx { gemm: Gemm::new(None) }
    }

    /// The same, with f32 products whatever the precision (the output head).
    pub fn f32(&self) -> Cx<'p> {
        Cx { gemm: self.gemm.with_prec(Prec::F32) }
    }

    /// A training step's context: an f32 one takes `QV_NN_BF16` (`Prec::from_env`).
    pub fn train(&self) -> Cx<'p> {
        if self.gemm.prec == Prec::F32 { Cx { gemm: self.gemm.with_prec(Prec::from_env()) } } else { *self }
    }

    /// For a network's forward: Bf16Bwd runs f32 here.
    pub fn forward(&self) -> Cx<'p> {
        if self.gemm.prec == Prec::Bf16Bwd { self.f32() } else { *self }
    }

    /// For a network's backward: Bf16Bwd runs bf16 here.
    pub fn backward(&self) -> Cx<'p> {
        if self.gemm.prec == Prec::Bf16Bwd { Cx { gemm: self.gemm.with_prec(Prec::Bf16) } } else { *self }
    }

    /// Calls `f(0..n)` on the pool, or in order on this thread.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        match self.gemm.pool {
            Some(p) => p.run(n, f),
            None => (0..n).for_each(f),
        }
    }
}

/// One sequence's rows of a packed batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg {
    pub start: usize,
    pub len: usize,
}

impl Seg {
    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

/// Ops that write one task's rows per segment rely on this: segments in order, none overlapping.
pub fn assert_disjoint(segs: &[Seg]) {
    assert!(segs.windows(2).all(|w| w[0].end() <= w[1].start), "segments overlap or are out of order");
}

/// Segments of these lengths packed back to back.
pub fn packed(lens: &[usize]) -> Vec<Seg> {
    let mut start = 0;
    lens.iter()
        .map(|&len| {
            let s = Seg { start, len };
            start += len;
            s
        })
        .collect()
}

/// Rows the packed segments span.
pub fn total(segs: &[Seg]) -> usize {
    segs.iter().map(Seg::end).max().unwrap_or(0)
}

/// Each row's segment (start, end), for ops that look along time; rows outside every segment
/// get (usize::MAX, 0).
pub fn seg_rows(segs: &[Seg], rows: usize) -> Vec<(usize, usize)> {
    let mut s = vec![(usize::MAX, 0); rows];
    for g in segs {
        s[g.start..g.end()].fill((g.start, g.end()));
    }
    s
}
