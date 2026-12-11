//! Host side of the GEMMs, mirroring `qv_nn::Gemm`: C (+)= op(A)·op(B), single or batched, on the
//! fp16 tensor-core path (sm_75) or the fp32 SIMT path (bitwise equal to qv-nn's CPU GEMM). It
//! validates spans, picks the float4 variant when every operand is 16-byte aligned, and splits
//! long-k products (weight gradients) into fixed slices reduced in a fixed order.

use crate::error::{Result, invalid};
use crate::exec::Exec;
use crate::kern::{self, plan};
use crate::ptx::args::Arg;
use qv_nn::{Batch, Dims, Op};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// fp16 operands, tensor cores.
    Tc,
    /// Split fp16 (hi + lo) operands, three tensor-core MMAs: f32-like accuracy.
    Tc3,
    Simt,
}

/// A row-major device matrix with leading dimension `ld`, used as `op(stored)`.
#[derive(Clone, Copy, Debug)]
pub struct DMat {
    pub ptr: u64,
    pub bytes: usize,
    pub ld: usize,
    pub op: Op,
}

/// Power-of-two operand scales of the tensor-core path; the SIMT path ignores them. `amax_a` and
/// `amax_b` are device words holding an operand's amax (f32 bits, 0 for none): the kernel then
/// also scales that operand by the power of two that puts its amax at 2^14, and unscales C.
#[derive(Clone, Copy, Debug)]
pub struct Scales {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub amax_a: u64,
    pub amax_b: u64,
}

impl Default for Scales {
    fn default() -> Scales {
        Scales { a: 1.0, b: 1.0, c: 1.0, amax_a: 0, amax_b: 0 }
    }
}

const ONE: Batch = Batch { count: 1, sa: 0, sb: 0, sc: 0 };

fn stored(op: Op, rows: usize, cols: usize) -> (usize, usize) {
    if op == Op::N { (rows, cols) } else { (cols, rows) }
}

/// Checks that `count` items of x (each rows×cols, the last rows×last_cols when it differs) fit
/// its buffer, and that in-item element indices, padded by a tile, stay in 32 bits.
#[allow(clippy::too_many_arguments)]
fn check(name: &str, x: &DMat, rows: usize, cols: usize, last: (usize, usize), count: usize, stride: usize, pad: usize) -> Result<()> {
    let span = |rows, cols| -> Result<usize> {
        let (r, c) = stored(x.op, rows, cols);
        if x.ld < c {
            return invalid(format!("{name}: leading dimension {} < {c}", x.ld));
        }
        if (r + pad) * x.ld + c >= 1 << 32 {
            return invalid(format!("{name}: {r}×{c} with ld {} overflows 32-bit indexing", x.ld));
        }
        Ok(if r == 0 || c == 0 { 0 } else { (r - 1) * x.ld + c })
    };
    let mut need = (count - 1) * stride + span(last.0, last.1)?;
    if count > 1 {
        need = need.max((count - 2) * stride + span(rows, cols)?);
    }
    if need * 4 > x.bytes {
        return invalid(format!("{name}: {count} items of {rows}×{cols} (ld {}, stride {stride}) exceed {} bytes", x.ld, x.bytes));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch(e: &dyn Exec, path: Path, d: Dims, bt: Batch, k_last: usize, a: DMat, b: DMat, c: DMat, acc: bool, s: Scales, bias: u64) -> Result<()> {
    let Dims { m, n, k } = d;
    if m == 0 || n == 0 || bt.count == 0 {
        return Ok(());
    }
    if path != Path::Simt && !e.arch().has_mma() {
        return invalid(format!("tensor-core GEMM needs sm_75, have {:?}", e.arch()));
    }
    let shape = match path {
        Path::Tc => plan::TC,
        Path::Tc3 => plan::TC3,
        Path::Simt => plan::SIMT,
    };
    check("A", &a, m, k, (m, k_last), bt.count, bt.sa, shape.bm as usize)?;
    check("B", &b, k, n, (k_last, n), bt.count, bt.sb, shape.bn as usize)?;
    check("C", &DMat { op: Op::N, ..c }, m, n, (m, n), bt.count, bt.sc, shape.bm as usize)?;
    if bt.count > 1 && bt.sc < (m - 1) * c.ld + n {
        return invalid("batched C items overlap");
    }
    let grid = plan::grid(shape, m, n, bt.count);
    if bt.count > 65535 || grid[1] > 65535 || n > u32::MAX as usize {
        return invalid(format!("grid {grid:?} too large"));
    }
    let vec = [a.ld, b.ld, bt.sa, bt.sb].iter().all(|v| v.is_multiple_of(4)) && a.ptr.is_multiple_of(16) && b.ptr.is_multiple_of(16);
    let name = kern::gemm_name(["tc", "tc3", "simt"][path as usize], a.op, b.op, vec);
    let u = |v: usize| Arg::U32(v as u32);
    let w = |v: usize| Arg::U64(v as u64);
    let mut args = vec![Arg::U64(a.ptr), Arg::U64(b.ptr), Arg::U64(c.ptr), u(m), u(n), u(k), u(k_last), u(bt.count)];
    args.extend([u(a.ld), u(b.ld), u(c.ld), w(bt.sa), w(bt.sb), w(bt.sc), u(acc as usize), Arg::U64(bias)]);
    if path != Path::Simt {
        args.extend([Arg::F32(s.a), Arg::F32(s.b), Arg::F32(s.c), Arg::U64(s.amax_a), Arg::U64(s.amax_b)]);
    }
    e.launch(&name, grid, &args)
}

/// A GEMM launcher: executor, path and (tensor-core) scales.
#[derive(Clone, Copy)]
pub struct Gemm<'e> {
    pub e: &'e dyn Exec,
    pub path: Path,
    pub scales: Scales,
}

/// Split-K: k cut into `slice`-row pieces, written to the workspace `ws`.
#[derive(Clone, Copy, Debug)]
pub struct Split {
    pub slice: usize,
    pub ws: DMat,
}

/// Workspace bytes a split of an m×n product over k needs.
pub fn split_bytes(d: Dims, slice: usize) -> usize {
    plan::split_k(d.k, slice).0 * d.m * d.n * 4
}

impl<'e> Gemm<'e> {
    pub fn new(e: &'e dyn Exec, path: Path) -> Gemm<'e> {
        Gemm { e, path, scales: Scales::default() }
    }

    /// C (+)= op(A)·op(B), op(A) m×k, op(B) k×n.
    pub fn gemm(&self, d: Dims, a: DMat, b: DMat, c: DMat, acc: bool) -> Result<()> {
        launch(self.e, self.path, d, ONE, d.k, a, b, c, acc, self.scales, 0)
    }

    /// C = op(A)·op(B) + bias (n floats at device pointer `bias`, added after the product).
    pub fn gemm_bias(&self, d: Dims, a: DMat, b: DMat, c: DMat, bias: u64) -> Result<()> {
        launch(self.e, self.path, d, ONE, d.k, a, b, c, false, self.scales, bias)
    }

    pub fn gemm_batched(&self, d: Dims, bt: Batch, a: DMat, b: DMat, c: DMat, acc: bool) -> Result<()> {
        launch(self.e, self.path, d, bt, d.k, a, b, c, acc, self.scales, 0)
    }

    /// C (+)= op(A)·op(B) through the split's slices, then summed into the contiguous C (ld n)
    /// in slice order: deterministic, and wide enough to fill the GPU for long k.
    pub fn gemm_split(&self, d: Dims, a: DMat, b: DMat, c: DMat, acc: bool, sp: Split) -> Result<()> {
        let (Dims { m, n, k }, slice, ws) = (d, sp.slice, sp.ws);
        if c.ld != n {
            return invalid("split-K output must be contiguous (ld = n)");
        }
        let (count, k_last) = plan::split_k(k, slice);
        if ws.bytes < split_bytes(d, slice) {
            return invalid(format!("split-K workspace {} < {} bytes", ws.bytes, split_bytes(d, slice)));
        }
        let step = |x: &DMat, k_rows: bool| if k_rows { slice * x.ld } else { slice };
        let bt = Batch { count, sa: step(&a, a.op == Op::T), sb: step(&b, b.op == Op::N), sc: m * n };
        let d = Dims { m, n, k: if count > 1 { slice } else { k } };
        launch(self.e, self.path, d, bt, k_last, a, b, DMat { ld: n, op: Op::N, ..ws }, false, self.scales, 0)?;
        let total = m * n;
        let blocks = total.div_ceil(kern::reduce::BLOCK as usize).min(4096) as u32;
        let args = [Arg::U64(c.ptr), Arg::U64(ws.ptr), Arg::U32(total as u32), Arg::U32(count as u32), Arg::U32(total as u32), Arg::U32(acc as u32)];
        self.e.launch("red_slices", [blocks, 1, 1], &args)
    }
}
