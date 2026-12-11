//! LayerNorm and log-softmax launchers.

use super::{Ops, cover, f, u};
use crate::dev::T;
use crate::error::Result;
use crate::kern::norm::{CHUNK, DX_ROWS, FWD_ROWS, ROW_BLOCK};

/// A LayerNorm's output and statistics (qv-nn's `NormS`).
#[derive(Clone, Copy, Debug)]
pub struct NormT {
    pub y: T,
    pub mean: T,
    pub rstd: T,
}

impl Ops<'_> {
    pub fn ln_fwd(&self, x: T, d: usize, g: T, b: T, s: NormT) -> Result<()> {
        let rows = x.len / d;
        let args = [u(rows), x.arg(), g.arg(), b.arg(), s.y.arg(), s.mean.arg(), s.rstd.arg(), u(d), f((1.0 / d as f64) as f32), f(qv_nn::ops::norm::EPS as f32)];
        self.launch("ln_fwd", cover(rows, FWD_ROWS), &args)
    }

    /// Adds dx, dγ and dβ.
    #[allow(clippy::too_many_arguments)]
    pub fn ln_bwd(&self, x: T, d: usize, g: T, s: NormT, dy: T, dx: T, dg: T, db: T) -> Result<()> {
        self.ln_bwd_to(x, d, g, s, dy, dx, true, dg, db)
    }

    /// `ln_bwd` with dx added into (`acc`) or written as into zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn ln_bwd_to(&self, x: T, d: usize, g: T, s: NormT, dy: T, dx: T, acc: bool, dg: T, db: T) -> Result<()> {
        let rows = x.len / d;
        if rows == 0 {
            return Ok(());
        }
        let inv_d = f((1.0 / d as f64) as f32);
        let args = [u(rows), x.arg(), g.arg(), s.mean.arg(), s.rstd.arg(), dy.arg(), dx.arg(), u(d), inv_d, u(acc as usize)];
        self.launch("ln_dx", cover(rows, DX_ROWS), &args)?;
        let chunks = rows.div_ceil(CHUNK as usize);
        let part = self.scratch.get("ln.part", chunks * 2 * d)?;
        let grid = [d.div_ceil(ROW_BLOCK as usize) as u32, chunks as u32, 1];
        self.launch("ln_part", grid, &[u(rows), x.arg(), s.mean.arg(), s.rstd.arg(), dy.arg(), part.arg(), u(d)])?;
        self.reduce_then_add(part, chunks, d, 2 * d, dg)?;
        self.reduce_then_add(part.at(d, part.len - d), chunks, d, 2 * d, db)
    }

    pub fn lsm_fwd(&self, z: T, c: usize, y: T) -> Result<()> {
        let rows = z.len / c;
        self.launch("lsm_fwd", cover(rows, ROW_BLOCK), &[u(rows), z.arg(), y.arg(), u(c)])
    }

    /// dz += dy − softmax·Σdy.
    pub fn lsm_bwd(&self, y: T, c: usize, dy: T, dz: T) -> Result<()> {
        let rows = y.len / c;
        self.launch("lsm_bwd", cover(rows, ROW_BLOCK), &[u(rows), y.arg(), dy.arg(), dz.arg(), u(c)])
    }
}
