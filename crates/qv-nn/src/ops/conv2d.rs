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
        self.fwd_buf(cx, x, segs, w, b, y, &mut Vec::new());
    }

    /// As fwd, with the im2col scratch kept by the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn fwd_buf<T: Real>(&self, cx: &Cx, x: &[T], segs: &[Seg], w: &[T], b: &[T], y: &mut [T], cols: &mut Vec<T>) {
        if self.cin == 1 {
            return direct::fwd(self, cx, x, segs, w, b, y);
        }
        self.fwd_gemm(cx, x, segs, w, b, y, cols);
    }

    #[allow(clippy::too_many_arguments)]
    fn fwd_gemm<T: Real>(&self, cx: &Cx, x: &[T], segs: &[Seg], w: &[T], b: &[T], y: &mut [T], cols: &mut Vec<T>) {
        let (fo, co, k) = (self.f_out(), self.cout, self.k());
        let cols = scratch(cols, self.block * fo * k);
        for (g, o, t0, n) in self.plan(segs) {
            let np = n * fo;
            self.im2col(cx, x, g, t0, n, cols);
            let yb = &mut y[(o.start + t0) * fo * co..][..np * co];
            T::gemm(cx, Dims { m: np, n: co, k }, View::n(cols, k), View::t(w, k), yb, co, false);
            let out = Out::new(yb);
            // SAFETY: blocks of positions are disjoint.
            blocks(cx, np, 64, &|lo, hi| unsafe { out.slice(lo * co, (hi - lo) * co) }.chunks_exact_mut(co).for_each(|r| super::par::add(b, r)));
        }
    }

    /// Adds dw, db and, when wanted, dx (col2im of dy·W).
    #[allow(clippy::too_many_arguments)]
    pub fn bwd<T: Real>(&self, cx: &Cx, x: &[T], segs: &[Seg], w: &[T], dy: &[T], dx: Option<&mut [T]>, dw: &mut [T], db: &mut [T]) {
        self.bwd_buf(cx, x, segs, w, dy, dx.map(|d| (d, true)), dw, db, [&mut Vec::new(), &mut Vec::new()]);
    }

    /// As bwd, with scratch kept by the caller; dx is added (`true`) or overwritten.
    #[allow(clippy::too_many_arguments)]
    pub fn bwd_buf<T: Real>(&self, cx: &Cx, x: &[T], segs: &[Seg], w: &[T], dy: &[T], dx: Option<(&mut [T], bool)>, dw: &mut [T], db: &mut [T], bufs: [&mut Vec<T>; 2]) {
        let (fo, co, k) = (self.f_out(), self.cout, self.k());
        let [cols, dcols] = bufs;
        let direct = self.cin == 1;
        let cols = scratch(cols, if direct { 0 } else { self.block * fo * k });
        let dcols = scratch(dcols, if dx.is_some() { self.block * fo * k } else { 0 });
        if direct {
            direct::dw(self, cx, x, segs, dy, dw);
        }
        let mut dx = dx;
        let mut last: Option<Seg> = None;
        for (g, o, t0, n) in self.plan(segs) {
            let np = n * fo;
            let dyb = &dy[(o.start + t0) * fo * co..][..np * co];
            if !direct {
                self.im2col(cx, x, g, t0, n, cols);
                T::gemm(cx, Dims { m: co, n: k, k: np }, View::t(dyb, co), View::n(cols, k), dw, k, true);
            }
            let Some((dx, acc)) = dx.as_mut() else { continue };
            T::gemm(cx, Dims { m: np, n: k, k: co }, View::n(dyb, co), View::n(w, k), dcols, k, false);
            if !*acc {
                self.clear_gap(dx, segs, last, Some(g), t0);
            }
            self.col2im(cx, dcols, g, t0, n, dx, *acc);
            last = Some(g);
        }
        if let Some((dx, false)) = dx.as_mut() {
            self.clear_gap(dx, segs, last, None, 0);
        }
        col_sum(cx, dy, co, db);
    }

    /// Zeroes the input rows no block writes between the block after `last` and `next` (block
    /// starting at output row `t0`): a finished segment's uncovered tail and segments too short
    /// for any output.
    fn clear_gap<T: Real>(&self, dx: &mut [T], segs: &[Seg], last: Option<Seg>, next: Option<Seg>, t0: usize) {
        if t0 > 0 {
            return;
        }
        let w = self.f_in * self.cin;
        let from = last.map_or(0, |g| g.start + 2 * out_len(g.len) + 1);
        let to = next.map_or_else(|| segs.last().map_or(0, Seg::end), |g| g.start);
        if from < to {
            dx[from * w..to * w].fill(T::ZERO);
        }
    }

    /// Input rows 2·t0 ..= 2·(t0 + n) of segment `g` from this block's column gradients, in
    /// parallel by row: each element sums its (t, f) contributions in ascending order, as a
    /// serial scatter would. Row 2·t0 continues the previous block's sum; the others start from
    /// zero unless `acc`.
    #[allow(clippy::too_many_arguments)]
    fn col2im<T: Real>(&self, cx: &Cx, dcols: &[T], g: Seg, t0: usize, n: usize, dx: &mut [T], acc: bool) {
        let (fo, fi, ci, k) = (self.f_out(), self.f_in, self.cin, self.k());
        let (r0, r1) = (2 * t0, (2 * (t0 + n)).min(g.len - 1) + 1);
        let out = Out::new(&mut dx[(g.start + r0) * fi * ci..(g.start + r1) * fi * ci]);
        blocks(cx, r1 - r0, 8, &|lo, hi| {
            for r in r0 + lo..r0 + hi {
                // SAFETY: blocks of rows are disjoint.
                let row = unsafe { out.slice((r - r0) * fi * ci, fi * ci) };
                if !acc && !(r == r0 && t0 > 0) {
                    row.fill(T::ZERO);
                }
                let ts = (r.saturating_sub(2).div_ceil(2)).max(t0)..=(r / 2).min(t0 + n - 1);
                for t in ts {
                    let kt = r - 2 * t;
                    for q in 0..fi {
                        let dst = &mut row[q * ci..][..ci];
                        for f in q.saturating_sub(2).div_ceil(2)..=(q / 2).min(fo - 1) {
                            let col = &dcols[((t - t0) * fo + f) * k + kt * 3 + (q - 2 * f)..];
                            for (c, d) in dst.iter_mut().enumerate() {
                                *d += col[c * 9];
                            }
                        }
                    }
                }
            }
        });
    }
}

/// `v` sized to `n`, contents unspecified (overwritten before use).
fn scratch<T: Real>(v: &mut Vec<T>, n: usize) -> &mut [T] {
    if v.len() < n {
        v.resize(n, T::ZERO);
    }
    &mut v[..n]
}

mod direct;
#[cfg(test)]
mod tests;
