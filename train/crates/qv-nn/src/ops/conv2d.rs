//! The frontend's 3×3 stride-2 valid Conv2d over (time, frequency), channels last: activations are
//! rows of [f][c] per time step. The weight keeps Burn's [cout, cin, 3, 3] layout, so im2col
//! columns run (ci, kt, kf) and the product is cols·Wᵀ. Blocks of output rows go through im2col and
//! the GEMM in a fixed sequence, so weight gradients sum in the same order on any thread count.

use super::par::{Out, blocks, col_sum};
use super::{Cx, Seg};
use crate::gemm::Dims;
use crate::real::{Real, View};

#[derive(Clone, Copy, Debug)]
pub struct Conv2d {
    pub cin: usize,
    pub cout: usize,
    /// Input frequency bins.
    pub f_in: usize,
    /// Output time rows per im2col block.
    pub block: usize,
}

/// Output rows of a valid 3-tap stride-2 conv over `len` rows.
pub fn out_len(len: usize) -> usize {
    if len < 3 { 0 } else { (len - 3) / 2 + 1 }
}

impl Conv2d {
    pub fn new(cin: usize, cout: usize, f_in: usize) -> Conv2d {
        Conv2d { cin, cout, f_in, block: (4096 / out_len(f_in).max(1)).max(1) }
    }

    pub fn f_out(&self) -> usize {
        out_len(self.f_in)
    }

    /// Output segments, packed in the same order.
    pub fn out_segs(segs: &[Seg]) -> Vec<Seg> {
        super::packed(&segs.iter().map(|g| out_len(g.len)).collect::<Vec<_>>())
    }

    fn k(&self) -> usize {
        self.cin * 9
    }

    /// (input segment, output segment, first output row, rows) of every block, in order.
    fn plan(&self, segs: &[Seg]) -> Vec<(Seg, Seg, usize, usize)> {
        let outs = Conv2d::out_segs(segs);
        let mut v = Vec::new();
        for (g, o) in segs.iter().zip(outs) {
            for t0 in (0..o.len).step_by(self.block) {
                v.push((*g, o, t0, self.block.min(o.len - t0)));
            }
        }
        v
    }

    fn im2col<T: Real>(&self, cx: &Cx, x: &[T], g: Seg, t0: usize, n: usize, cols: &mut [T]) {
        let (fo, fi, ci, k) = (self.f_out(), self.f_in, self.cin, self.k());
        let out = Out::new(cols);
        blocks(cx, n * fo, 64, &|lo, hi| {
            // SAFETY: blocks of positions are disjoint.
            let cols = unsafe { out.slice(lo * k, (hi - lo) * k) };
            for (p, col) in cols.chunks_exact_mut(k).enumerate() {
                let (t, f) = (t0 + (lo + p) / fo, (lo + p) % fo);
                for kt in 0..3 {
                    for kf in 0..3 {
                        let src = &x[(g.start + 2 * t + kt) * fi * ci + (2 * f + kf) * ci..][..ci];
                        for (c, &v) in src.iter().enumerate() {
                            col[c * 9 + kt * 3 + kf] = v;
                        }
                    }
                }
            }
        });
    }

    /// `x` rows×(f_in·cin), segments `segs` → `y` rows×(f_out·cout), segments `out_segs(segs)`.
    pub fn fwd<T: Real>(&self, cx: &Cx, x: &[T], segs: &[Seg], w: &[T], b: &[T], y: &mut [T]) {
        let (fo, co, k) = (self.f_out(), self.cout, self.k());
        let mut cols = vec![T::ZERO; self.block * fo * k];
        for (g, o, t0, n) in self.plan(segs) {
            let np = n * fo;
            self.im2col(cx, x, g, t0, n, &mut cols);
            let yb = &mut y[(o.start + t0) * fo * co..][..np * co];
            T::gemm(cx, Dims { m: np, n: co, k }, View::n(&cols, k), View::t(w, k), yb, co, false);
            let out = Out::new(yb);
            // SAFETY: blocks of positions are disjoint.
            blocks(cx, np, 64, &|lo, hi| unsafe { out.slice(lo * co, (hi - lo) * co) }.chunks_exact_mut(co).for_each(|r| super::par::add(b, r)));
        }
    }

    /// Adds dw, db and, when wanted, dx (col2im of dy·W).
    #[allow(clippy::too_many_arguments)]
    pub fn bwd<T: Real>(&self, cx: &Cx, x: &[T], segs: &[Seg], w: &[T], dy: &[T], mut dx: Option<&mut [T]>, dw: &mut [T], db: &mut [T]) {
        let (fo, fi, ci, co, k) = (self.f_out(), self.f_in, self.cin, self.cout, self.k());
        let mut cols = vec![T::ZERO; self.block * fo * k];
        let mut dcols = vec![T::ZERO; if dx.is_some() { self.block * fo * k } else { 0 }];
        for (g, o, t0, n) in self.plan(segs) {
            let np = n * fo;
            let dyb = &dy[(o.start + t0) * fo * co..][..np * co];
            self.im2col(cx, x, g, t0, n, &mut cols);
            T::gemm(cx, Dims { m: co, n: k, k: np }, View::t(dyb, co), View::n(&cols, k), dw, k, true);
            let Some(dx) = dx.as_deref_mut() else { continue };
            T::gemm(cx, Dims { m: np, n: k, k: co }, View::n(dyb, co), View::n(w, k), &mut dcols, k, false);
            for (p, col) in dcols[..np * k].chunks_exact(k).enumerate() {
                let (t, f) = (t0 + p / fo, p % fo);
                for kt in 0..3 {
                    for kf in 0..3 {
                        let dst = &mut dx[(g.start + 2 * t + kt) * fi * ci + (2 * f + kf) * ci..][..ci];
                        for (c, d) in dst.iter_mut().enumerate() {
                            *d += col[c * 9 + kt * 3 + kf];
                        }
                    }
                }
            }
        }
        col_sum(cx, dy, co, db);
    }
}

#[cfg(test)]
mod tests;
