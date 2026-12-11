//! Attention backward: dP = dO·Vᵀ, dS = P ⊙ (dP − Σ P⊙dP), dQ = dS·K/√dh, dK = dSᵀ·Q/√dh,
//! dV = Pᵀ·dO, then dQ and dK rotated back by −θ. One task per (segment, head) owns that pair's key
//! gradients and sums them over queries in order.

use super::super::par::{Out, axpy, dot};
use super::super::rope::Rope;
use super::super::{Cx, Seg};
use super::{Attn, Saved};
use crate::real::Real;

impl Attn {
    /// Adds the gradient of `qkv` (rows×3d) given `dout` (rows×d).
    #[allow(clippy::too_many_arguments)]
    pub fn bwd<T: Real>(&self, cx: &Cx, qkv: &[T], segs: &[Seg], rope: &Rope<T>, s: &Saved<T>, dout: &[T], dqkv: &mut [T]) {
        crate::ops::assert_disjoint(segs);
        let (d, dh, heads, span) = (self.d, self.dh(), self.heads, s.span);
        let sq = T::of(self.inv_scale());
        let go = Out::new(dqkv);
        cx.run(segs.len() * heads, &|task| {
            let (g, h) = (segs[task / heads], task % heads);
            let (mut dq, mut dk, mut dv) = (vec![T::ZERO; dh], vec![T::ZERO; g.len * dh], vec![T::ZERO; g.len * dh]);
            let (mut ds, mut un) = (vec![T::ZERO; span], vec![T::ZERO; dh]);
            let vt = super::transposed(qkv, 3 * d, 2 * d + h * dh, dh, g);
            for i in 0..g.len {
                let r = g.start + i;
                let (lo, hi) = self.mask.keys(i, g.len);
                let n = hi - lo;
                let p = &s.p[(r * heads + h) * span..][..n];
                let dor = &dout[r * d + h * dh..][..dh];
                super::scores(dor, &vt, g.len, lo, hi, &mut ds);
                let pd = dot(p, &ds[..n]);
                let qi = &s.q[r * d + h * dh..][..dh];
                dq.fill(T::ZERO);
                for ((&pj, dsj), j) in p.iter().zip(&mut ds[..n]).zip(lo..hi) {
                    let c = pj * (*dsj - pd) / sq;
                    axpy(c, &s.k[(g.start + j) * d + h * dh..][..dh], &mut dq);
                    axpy(c, qi, &mut dk[j * dh..][..dh]);
                    axpy(pj, dor, &mut dv[j * dh..][..dh]);
                }
                // SAFETY: (row, head) pieces belong to this task alone.
                let out = unsafe { go.slice(r * 3 * d + h * dh, dh) };
                rope.apply(i, &dq, &mut un, true);
                super::super::par::add(&un, out);
            }
            for i in 0..g.len {
                let r = g.start + i;
                rope.apply(i, &dk[i * dh..][..dh], &mut un, true);
                // SAFETY: as above.
                let (ok, ov) = unsafe { (go.slice(r * 3 * d + d + h * dh, dh), go.slice(r * 3 * d + 2 * d + h * dh, dh)) };
                super::super::par::add(&un, ok);
                super::super::par::add(&dv[i * dh..][..dh], ov);
            }
        });
    }
}
