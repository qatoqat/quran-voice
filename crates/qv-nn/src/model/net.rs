//! The whole network over a packed batch: forward to log-probs, backward from dL/d(log-prob).

use super::block::{BlockS, Ctx, Scratch};
use super::frontend::{self, FrontS};
use super::layout::{NetP, layout};
use super::sub::{Drop, Grow, fit};
use super::Config;
use crate::ops::conv2d::Conv2d;
use crate::ops::rope::Rope;
use crate::ops::softmax::{log_softmax_bwd_set, log_softmax_fwd};
use crate::ops::unet::{concat_bwd_set, concat_fwd, pool2_bwd, pool2_fwd, pooled, up2_bwd_set, up2_fwd};
use crate::ops::{Cx, Seg, total};
use crate::params::ParamSet;
use crate::real::Real;

pub struct Net {
    pub cfg: Config,
    pub np: NetP,
}

/// Activations a forward keeps for its backward, and both passes' buffers, reused across steps.
#[derive(Default)]
pub struct State<T> {
    front: FrontS<T>,
    blocks: Vec<BlockS<T>>,
    skip: Grow<T>,
    pooled: Grow<T>,
    up: Grow<T>,
    cat: Grow<T>,
    merged: Grow<T>,
    z: Grow<T>,
    /// Log-probs rows×classes of the last forward.
    pub lp: Grow<T>,
    /// Model-frame segments (40 ms) of the last forward.
    pub segs: Vec<Seg>,
    rope: Option<Rope<T>>,
    sc: Scratch<T>,
    ga: Grow<T>,
    gb: Grow<T>,
    dz: Grow<T>,
    dcat: Grow<T>,
    dskip: Grow<T>,
    dup: Grow<T>,
    /// Inference only: two blocks' activations kept, not every block's (no backward).
    pub eval: bool,
    /// The absolute 40 ms position of every segment's first frame (even; RoPE angles count from it), so a
    /// window of a longer recording rotates as the whole forward does.
    pub pos0: usize,
}

impl<T: Real> State<T> {
    /// For forwards only.
    pub fn eval() -> State<T> {
        State { eval: true, ..State::default() }
    }
}

impl Net {
    /// The network of `cfg` and its zeroed parameters.
    pub fn new(cfg: Config) -> (Net, ParamSet) {
        let (ps, np) = layout(&cfg);
        (Net { cfg, np }, ps)
    }

    #[allow(clippy::too_many_arguments)]
    fn ctx<'a, T: Real>(&self, cx: Cx<'a>, p: &'a [T], i: usize, segs: &'a [Seg], segs2: &'a [Seg], ropes: [&'a Rope<T>; 2], drop: Drop) -> Ctx<'a, T> {
        let c = &self.cfg;
        let inner = (c.n_outer..c.n_outer + c.n_inner).contains(&i);
        Ctx { cx, p, segs: if inner { segs2 } else { segs }, rope: ropes[inner as usize], mask: c.mask.for_block(i, inner), heads: c.heads, drop, site: 16 * i as u64 }
    }

    /// `x` fbank rows×n_mels (normalized), one segment per item → `st.lp`.
    pub fn forward<T: Real>(&self, cx: &Cx, p: &[T], x: &[T], segs_in: &[Seg], drop: Drop, st: &mut State<T>) {
        let cx = &cx.forward();
        let (c, np) = (&self.cfg, &self.np);
        let (d, no, ni, nb) = (c.d, c.n_outer, c.n_inner, c.blocks());
        frontend::fwd(cx, c, np, p, x, segs_in, &mut st.front);
        st.segs = Conv2d::out_segs(&Conv2d::out_segs(segs_in));
        let (segs, segs2) = (st.segs.clone(), pooled(&st.segs));
        let (rows, rows2) = (total(&segs), total(&segs2));
        assert!(st.pos0.is_multiple_of(2), "windows start at even frames (the U-Net pairs)");
        let need = segs.iter().map(|g| g.len).max().unwrap_or(0).max(1) + st.pos0;
        if st.rope.as_ref().is_none_or(|r| r.max_pos() < need) {
            let dh = d / c.heads;
            let n = need.next_multiple_of(256);
            st.rope = Some(if c.rope_f32 { Rope::burn(dh, n) } else { Rope::new(dh, n) });
        }
        let rope = st.rope.as_ref().unwrap();
        let shifted = (st.pos0 > 0).then(|| [rope.shifted(st.pos0), rope.shifted(st.pos0 / 2)]);
        let ropes = shifted.as_ref().map_or([rope, rope], |[a, b]| [a, b]);
        let slot = |i: usize| if st.eval { i % 2 } else { i };
        st.blocks.resize_with(if st.eval { 2 } else { nb }, BlockS::default);
        for i in 0..nb {
            let (prev, cur) = match i {
                0 => (None, &mut st.blocks[0]),
                _ => {
                    let (r, w) = (slot(i - 1), slot(i));
                    let (lo, hi) = st.blocks.split_at_mut(r.max(w));
                    if r < w { (Some(&lo[r]), &mut hi[0]) } else { (Some(&hi[0]), &mut lo[w]) }
                }
            };
            let prev = || &prev.expect("a block before").fin.y;
            let x = match i {
                0 => &st.front.n.y[..],
                _ if i == no => {
                    pool2_fwd(cx, prev(), d, &segs, fit(&mut st.pooled, rows2 * d));
                    &st.pooled[..]
                }
                _ if i == no + ni => {
                    up2_fwd(cx, prev(), d, &segs, c.up, fit(&mut st.up, rows * d));
                    concat_fwd(cx, &[&st.skip, &st.up], &[d, d], fit(&mut st.cat, rows * 2 * d));
                    np.merge.fwd(cx, p, &st.cat, fit(&mut st.merged, rows * d));
                    &st.merged[..]
                }
                _ => &prev()[..],
            };
            self.ctx(*cx, p, i, &segs, &segs2, ropes, drop).fwd(&np.blocks[i], x, cur, &mut st.sc);
            if i + 1 == no {
                fit(&mut st.skip, rows * d).copy_from_slice(&cur.fin.y);
            }
        }
        let k = c.classes;
        np.head.fwd(&cx.f32(), p, &st.blocks[slot(nb - 1)].fin.y, fit(&mut st.z, rows * k));
        log_softmax_fwd(cx, &st.z, k, fit(&mut st.lp, rows * k));
    }

    /// The input of block `i` as the forward saw it.
    fn input<'a, T: Real>(&self, st: &'a State<T>, i: usize) -> &'a [T] {
        let (no, ni) = (self.cfg.n_outer, self.cfg.n_inner);
        match i {
            0 => &st.front.n.y,
            _ if i == no => &st.pooled,
            _ if i == no + ni => &st.merged,
            _ => &st.blocks[i - 1].fin.y,
        }
    }

    /// Adds dL/dθ into `g` (the parameter layout) from `dlp` = dL/d(log-prob) of the last forward
    /// (same `x`, `segs_in` and `drop`).
    #[allow(clippy::too_many_arguments)]
    pub fn backward<T: Real>(&self, cx: &Cx, p: &[T], g: &mut [T], x: &[T], segs_in: &[Seg], drop: Drop, st: &mut State<T>, dlp: &[T]) {
        let cx = &cx.backward();
        let (c, np) = (&self.cfg, &self.np);
        let (d, no, ni, nb, k) = (c.d, c.n_outer, c.n_inner, c.blocks(), c.classes);
        let (segs, segs2) = (st.segs.clone(), pooled(&st.segs));
        let (rows, rows2) = (total(&segs), total(&segs2));
        assert!(!st.eval && st.pos0 == 0, "an eval or windowed forward keeps too little for a backward");
        let rope = st.rope.take().expect("backward needs a forward first");
        let mut sc = std::mem::take(&mut st.sc);
        let (mut ga, mut gb) = (std::mem::take(&mut st.ga), std::mem::take(&mut st.gb));
        let dz = fit(&mut st.dz, rows * k);
        log_softmax_bwd_set(cx, &st.lp, k, dlp, dz);
        np.head.bwd(&cx.f32(), p, g, &st.blocks[nb - 1].fin.y, dz, Some(fit(&mut ga, rows * d)));
        // ga holds dL/d(output of block i) on entry to each step.
        for i in (0..nb).rev() {
            let n = if (no..no + ni).contains(&i) { rows2 } else { rows };
            let cx_b = self.ctx(*cx, p, i, &segs, &segs2, [&rope, &rope], drop);
            cx_b.bwd(&np.blocks[i], self.input(st, i), &st.blocks[i], g, &ga, fit(&mut gb, n * d), &mut sc);
            std::mem::swap(&mut ga, &mut gb);
            if i == no + ni {
                let dcat = fit(&mut st.dcat, rows * 2 * d);
                np.merge.bwd(cx, p, g, &st.cat, &ga, Some(&mut *dcat));
                let (dskip, dup) = (fit(&mut st.dskip, rows * d), fit(&mut st.dup, rows * d));
                concat_bwd_set(cx, dcat, &[d, d], &mut [dskip, dup]);
                up2_bwd_set(cx, &st.dup, d, &segs, c.up, fit(&mut ga, rows2 * d));
            } else if i == no {
                pool2_bwd(cx, &ga, d, &segs, &mut st.dskip);
                std::mem::swap(&mut ga, &mut st.dskip);
            }
        }
        frontend::bwd(cx, c, np, p, g, x, segs_in, &mut st.front, &ga);
        (st.sc, st.ga, st.gb, st.rope) = (sc, ga, gb, Some(rope));
    }
}
