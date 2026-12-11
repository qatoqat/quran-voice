//! The temporal U-Net's resampling: average pooling of frame pairs, repeat upsampling (aligned for
//! G-B parity, or causally shifted), and concatenation along the width.

use super::par::{Out, add, blocks};
use super::{Cx, Seg};
use crate::real::Real;

/// Segments after pooling by 2: ⌈len/2⌉ rows each, packed in the same order.
pub fn pooled(segs: &[Seg]) -> Vec<Seg> {
    super::packed(&segs.iter().map(|g| g.len.div_ceil(2)).collect::<Vec<_>>())
}

/// The two source rows of pooled row j: (2j, 2j+1), the last one repeated at an odd end (Burn's
/// edge pad).
#[inline]
fn pair(g: &Seg, j: usize) -> (usize, usize) {
    (g.start + 2 * j, g.start + (2 * j + 1).min(g.len - 1))
}

/// `x` rows×d (segments `segs`) → `y` (segments `pooled(segs)`): y[j] = (x[2j] + x[2j+1])/2.
pub fn pool2_fwd<T: Real>(cx: &Cx, x: &[T], d: usize, segs: &[Seg], y: &mut [T]) {
    super::assert_disjoint(segs);
    let (out, ps) = (Out::new(y), pooled(segs));
    let half = T::of(0.5);
    cx.run(segs.len(), &|s| {
        let (g, p) = (&segs[s], ps[s]);
        // SAFETY: each segment's pooled rows belong to one task.
        let y = unsafe { out.slice(p.start * d, p.len * d) };
        for (j, y) in y.chunks_exact_mut(d.max(1)).enumerate() {
            let (a, b) = pair(g, j);
            for ((y, &a), &b) in y.iter_mut().zip(&x[a * d..][..d]).zip(&x[b * d..][..d]) {
                *y = (a + b) * half;
            }
        }
    });
}

/// dx[2j] += dy[j]/2, dx[2j+1] += dy[j]/2.
pub fn pool2_bwd<T: Real>(cx: &Cx, dy: &[T], d: usize, segs: &[Seg], dx: &mut [T]) {
    super::assert_disjoint(segs);
    let (out, ps) = (Out::new(dx), pooled(segs));
    let half = T::of(0.5);
    cx.run(segs.len(), &|s| {
        let (g, p) = (&segs[s], ps[s]);
        // SAFETY: each segment's rows belong to one task.
        let dx = unsafe { out.slice(g.start * d, g.len * d) };
        for j in 0..p.len {
            let (a, b) = pair(g, j);
            for r in [a, b] {
                for (dx, &dy) in dx[(r - g.start) * d..][..d].iter_mut().zip(&dy[(p.start + j) * d..][..d]) {
                    *dx = dy.fma(half, *dx);
                }
            }
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Up {
    /// Frame t takes pooled row ⌊t/2⌋ (G-B, which pools frames 2j and 2j+1 and so waits for 2j+1).
    Aligned,
    /// Frame t takes pooled row ⌊(t−1)/2⌋ and frame 0 zeros: row j feeds frames 2j+1 and 2j+2,
    /// the first frames at which it is complete.
    Shifted,
}

impl Up {
    #[inline]
    fn src(self, t: usize) -> Option<usize> {
        match self {
            Up::Aligned => Some(t / 2),
            Up::Shifted => t.checked_sub(1).map(|t| t / 2),
        }
    }
}

/// `x` pooled rows×d (segments `pooled(segs)`) → `y` rows×d (segments `segs`).
pub fn up2_fwd<T: Real>(cx: &Cx, x: &[T], d: usize, segs: &[Seg], mode: Up, y: &mut [T]) {
    super::assert_disjoint(segs);
    let (out, ps) = (Out::new(y), pooled(segs));
    cx.run(segs.len(), &|s| {
        let (g, p) = (&segs[s], ps[s]);
        // SAFETY: each segment's rows belong to one task.
        let y = unsafe { out.slice(g.start * d, g.len * d) };
        for (t, y) in y.chunks_exact_mut(d.max(1)).enumerate() {
            match mode.src(t) {
                Some(j) => y.copy_from_slice(&x[(p.start + j) * d..][..d]),
                None => y.fill(T::ZERO),
            }
        }
    });
}

/// dx[j] += Σ of dy over the frames row j feeds, in frame order.
pub fn up2_bwd<T: Real>(cx: &Cx, dy: &[T], d: usize, segs: &[Seg], mode: Up, dx: &mut [T]) {
    up2_bwd_to::<T, true>(cx, dy, d, segs, mode, dx);
}

/// As up2_bwd, overwriting the pooled rows of `segs`.
pub fn up2_bwd_set<T: Real>(cx: &Cx, dy: &[T], d: usize, segs: &[Seg], mode: Up, dx: &mut [T]) {
    up2_bwd_to::<T, false>(cx, dy, d, segs, mode, dx);
}

fn up2_bwd_to<T: Real, const ACC: bool>(cx: &Cx, dy: &[T], d: usize, segs: &[Seg], mode: Up, dx: &mut [T]) {
    super::assert_disjoint(segs);
    let (out, ps) = (Out::new(dx), pooled(segs));
    cx.run(segs.len(), &|s| {
        let (g, p) = (&segs[s], ps[s]);
        // SAFETY: each segment's pooled rows belong to one task.
        let dx = unsafe { out.slice(p.start * d, p.len * d) };
        if !ACC {
            dx.fill(T::ZERO);
        }
        for t in 0..g.len {
            if let Some(j) = mode.src(t) {
                add(&dy[(g.start + t) * d..][..d], &mut dx[j * d..][..d]);
            }
        }
    });
}

/// Rows of the parts side by side: `parts[i]` is rows×widths[i], `y` rows×Σwidths.
pub fn concat_fwd<T: Real>(cx: &Cx, parts: &[&[T]], widths: &[usize], y: &mut [T]) {
    let w: usize = widths.iter().sum();
    let out = Out::new(y);
    blocks(cx, y_rows(parts, widths), 64, &|lo, hi| {
        // SAFETY: blocks of rows are disjoint.
        let y = unsafe { out.slice(lo * w, (hi - lo) * w) };
        for (r, y) in y.chunks_exact_mut(w).enumerate() {
            let mut c = 0;
            for (p, &pw) in parts.iter().zip(widths) {
                y[c..c + pw].copy_from_slice(&p[(lo + r) * pw..][..pw]);
                c += pw;
            }
        }
    });
}

/// Adds each part's columns of `dy` to its gradient.
pub fn concat_bwd<T: Real>(cx: &Cx, dy: &[T], widths: &[usize], dparts: &mut [&mut [T]]) {
    concat_bwd_to::<T, true>(cx, dy, widths, dparts);
}

/// As concat_bwd, overwriting each part's gradient.
pub fn concat_bwd_set<T: Real>(cx: &Cx, dy: &[T], widths: &[usize], dparts: &mut [&mut [T]]) {
    concat_bwd_to::<T, false>(cx, dy, widths, dparts);
}

fn concat_bwd_to<T: Real, const ACC: bool>(cx: &Cx, dy: &[T], widths: &[usize], dparts: &mut [&mut [T]]) {
    let w: usize = widths.iter().sum();
    let mut c = 0;
    for (dp, &pw) in dparts.iter_mut().zip(widths) {
        let out = Out::new(dp);
        blocks(cx, dy.len() / w.max(1), 64, &|lo, hi| {
            // SAFETY: blocks of rows are disjoint.
            let dp = unsafe { out.slice(lo * pw, (hi - lo) * pw) };
            for (r, dp) in dp.chunks_exact_mut(pw.max(1)).enumerate() {
                let src = &dy[(lo + r) * w + c..][..pw];
                if ACC { add(src, dp) } else { dp.copy_from_slice(src) }
            }
        });
        c += pw;
    }
}

fn y_rows<T>(parts: &[&[T]], widths: &[usize]) -> usize {
    parts.first().zip(widths.first()).map_or(0, |(p, &w)| p.len() / w.max(1))
}

#[cfg(test)]
mod tests;
