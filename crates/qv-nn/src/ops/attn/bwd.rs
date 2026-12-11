//! Attention backward: dP = dO·Vᵀ, dS = P ⊙ (dP − Σ P⊙dP), dQ = dS·K/√dh, dK = dSᵀ·Q/√dh,
//! dV = Pᵀ·dO, then dQ and dK rotated back by −θ. One task per (segment, head) owns that pair's key
//! gradients and sums them over queries in order.

use super::super::par::{Out, axpy, dot};
use super::super::rope::Rope;
use super::super::{Cx, Seg};
use super::{Attn, Saved};
use crate::real::Real;

/// `y += x`, or `y = x`.
fn put<T: Real, const ACC: bool>(x: &[T], y: &mut [T]) {
    if ACC { super::super::par::add(x, y) } else { y.copy_from_slice(x) }
}

impl Attn {
    /// Adds the gradient of `qkv` (rows×3d) given `dout` (rows×d).
    #[allow(clippy::too_many_arguments)]
    pub fn bwd<T: Real>(&self, cx: &Cx, qkv: &[T], segs: &[Seg], rope: &Rope<T>, s: &Saved<T>, dout: &[T], dqkv: &mut [T]) {
        self.bwd_to::<T, true>(cx, qkv, segs, rope, s, dout, dqkv);
    }

    /// As bwd, overwriting the rows of `dqkv` the segments cover.
    #[allow(clippy::too_many_arguments)]
    pub fn bwd_set<T: Real>(&self, cx: &Cx, qkv: &[T], segs: &[Seg], rope: &Rope<T>, s: &Saved<T>, dout: &[T], dqkv: &mut [T]) {
        self.bwd_to::<T, false>(cx, qkv, segs, rope, s, dout, dqkv);
    }

    #[allow(clippy::too_many_arguments)]
    fn bwd_to<T: Real, const ACC: bool>(&self, cx: &Cx, qkv: &[T], segs: &[Seg], rope: &Rope<T>, s: &Saved<T>, dout: &[T], dqkv: &mut [T]) {
        crate::ops::assert_disjoint(segs);
        let (d, dh, heads, span) = (self.d, self.dh(), self.heads, s.span);
        let sq = T::of(self.inv_scale());
        let go = Out::new(dqkv);
        let fast = super::fast::ok::<T>(dh);
        cx.run(segs.len() * heads, &|task| {
            let (g, h) = (segs[task / heads], task % heads);
            let (mut dq, mut dk, mut dv) = (vec![T::ZERO; dh], vec![T::ZERO; g.len * dh], vec![T::ZERO; g.len * dh]);
            let (mut ds, mut un) = (vec![T::ZERO; span], vec![T::ZERO; dh]);
            let vt = super::transposed(qkv, 3 * d, 2 * d + h * dh, dh, g);
            let mut i = 0;
            while i < g.len {
                if fast {
                    let done = self.bwd_block::<T, ACC>(g, h, i, s, dout, &vt, rope, &mut dk, &mut dv, go);
                    if done > 0 {
                        i += done;
                        continue;
                    }
                }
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
                put::<T, ACC>(&un, out);
                i += 1;
            }
            for i in 0..g.len {
                let r = g.start + i;
                rope.apply(i, &dk[i * dh..][..dh], &mut un, true);
                // SAFETY: as above.
                let (ok, ov) = unsafe { (go.slice(r * 3 * d + d + h * dh, dh), go.slice(r * 3 * d + 2 * d + h * dh, dh)) };
                put::<T, ACC>(&un, ok);
                put::<T, ACC>(&dv[i * dh..][..dh], ov);
            }
        });
    }

    /// Up to four queries from `i0` through the fast products; 0 if their keys are too wide.
    #[allow(clippy::too_many_arguments)]
    fn bwd_block<T: Real, const ACC: bool>(&self, g: Seg, h: usize, i0: usize, s: &Saved<T>, dout: &[T], vt: &[T], rope: &Rope<T>, dk: &mut [T], dv: &mut [T], go: Out<T>) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            use super::fast::{DH, KEYS, QB};
            let (d, dh, heads, span, sq) = (self.d, self.dh(), self.heads, s.span, T::of(self.inv_scale()));
            let n = QB.min(g.len - i0);
            let ix = |b: usize| i0 + b.min(n - 1);
            let rng: [(usize, usize); QB] = std::array::from_fn(|b| self.mask.keys(ix(b), g.len));
            let (l, u) = (rng[0].0, rng[QB - 1].1 - rng[0].0);
            if u > KEYS {
                return 0;
            }
            let row = |b: usize| (g.start + ix(b)) * d + h * dh;
            let mut sc = [[0f32; KEYS]; QB];
            let dp = std::array::from_fn(|b| dout[row(b)..].as_ptr().cast::<f32>());
            // SAFETY: fast::ok checked T = f32, dh and AVX-512; vt is dh rows of g.len.
            unsafe { super::fast::scores(dp, vt.as_ptr().cast(), g.len, l, u, &mut sc) };
            let mut c = [[T::ZERO; KEYS]; QB];
            let mut ds = [T::ZERO; KEYS];
            let pp: [&[T]; QB] = std::array::from_fn(|b| &s.p[((g.start + ix(b)) * heads + h) * span..][..rng[b].1 - rng[b].0]);
            for b in 0..n {
                let (lo, hi) = rng[b];
                for (d, &v) in ds.iter_mut().zip(&sc[b][lo - l..hi - l]) {
                    *d = T::of(v as f64);
                }
                let pd = dot(pp[b], &ds[..hi - lo]);
                for ((c, &pj), &dsj) in c[b].iter_mut().zip(pp[b]).zip(&ds) {
                    *c = pj * (dsj - pd) / sq;
                }
            }
            let mut dq = [[T::ZERO; DH]; QB];
            let (lo, hi) = (rng.map(|r| r.0), rng.map(|r| r.1));
            let kp = |j: usize| s.k[(g.start + j) * d + h * dh..].as_ptr().cast::<f32>();
            let qp = std::array::from_fn(|b| s.q[row(b)..].as_ptr().cast::<f32>());
            let cp = std::array::from_fn(|b| c[b].as_ptr().cast::<f32>());
            let pq = std::array::from_fn(|b| pp[b].as_ptr().cast::<f32>());
            let dqp = std::array::from_fn(|b| dq[b].as_mut_ptr().cast::<f32>());
            // SAFETY: as above; dk and dv are this task's g.len × dh buffers.
            unsafe { super::fast::x86::bwd(n, cp, pq, lo, hi, &kp, qp, dp, dk.as_mut_ptr().cast(), dv.as_mut_ptr().cast(), dqp) };
            let mut un = [T::ZERO; DH];
            for (b, dq) in dq.iter().enumerate().take(n) {
                // SAFETY: (row, head) pieces belong to this task alone.
                let out = unsafe { go.slice((g.start + i0 + b) * 3 * d + h * dh, dh) };
                rope.apply(i0 + b, dq, &mut un, true);
                put::<T, ACC>(&un, out);
            }
            n
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (g, h, i0, s, dout, vt, rope, dk, dv, go);
            0
        }
    }
}
