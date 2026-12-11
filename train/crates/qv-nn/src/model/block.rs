//! One Macaron Conformer block as qv-model's `ConformerBlock::forward`: residual ½·FFN, MHSA with
//! RoPE, conv module (GLU, causal depthwise, LayerNorm, SiLU), ½·FFN, then a final LayerNorm;
//! dropout after each FFN's SiLU and on each residual branch, as Burn places it.

use super::layout::{BlockP, Ffn};
use super::sub::{Drop, NormS, fit, zeroed};
use crate::ops::attn::{self, Attn, Mask};
use crate::ops::par::{zip, zip3};
use crate::ops::rope::Rope;
use crate::ops::{Cx, Seg, act, dwconv};
use crate::real::Real;

/// What one block's forward keeps for its backward.
#[derive(Default)]
pub struct BlockS<T> {
    x1: Vec<T>,
    x2: Vec<T>,
    x3: Vec<T>,
    x4: Vec<T>,
    f1: FfnS<T>,
    f2: FfnS<T>,
    an: NormS<T>,
    qkv: Vec<T>,
    att: attn::Saved<T>,
    ctx: Vec<T>,
    cn: NormS<T>,
    u: Vec<T>,
    g: Vec<T>,
    c: Vec<T>,
    dn: NormS<T>,
    s: Vec<T>,
    /// The final norm; `fin.y` is the block's output.
    pub fin: NormS<T>,
}

#[derive(Default)]
struct FfnS<T> {
    n: NormS<T>,
    h: Vec<T>,
    s: Vec<T>,
}

/// Working buffers shared by every block.
#[derive(Default)]
pub struct Scratch<T> {
    t: Vec<T>,
    w: Vec<T>,
    w2: Vec<T>,
    da: Vec<T>,
}

/// A block's surroundings: parameters, segments of its frame rate, RoPE table, mask, dropout and
/// its first dropout site.
pub(crate) struct Ctx<'a, T> {
    pub cx: Cx<'a>,
    pub p: &'a [T],
    pub segs: &'a [Seg],
    pub rope: &'a Rope<T>,
    pub mask: Mask,
    pub heads: usize,
    pub drop: Drop,
    pub site: u64,
}

/// `out = x + y·k`.
fn residual<T: Real>(cx: &Cx, x: &[T], y: &[T], k: f64, out: &mut Vec<T>) {
    let k = T::of(k);
    zip3(cx, x, y, fit(out, x.len()), &|x, y, o| o.iter_mut().zip(x).zip(y).for_each(|((o, &x), &y)| *o = x + y * k));
}

/// `t = dy·k`.
fn scaled<T: Real>(cx: &Cx, dy: &[T], k: f64, t: &mut Vec<T>) {
    let k = T::of(k);
    zip(cx, dy, fit(t, dy.len()), &|dy, t| t.iter_mut().zip(dy).for_each(|(t, &g)| *t = g * k));
}

impl<T: Real> Ctx<'_, T> {
    fn ffn_fwd(&self, f: &Ffn, site: u64, x: &[T], s: &mut FfnS<T>, t: &mut Vec<T>, out: &mut Vec<T>) {
        let (cx, p, rows) = (&self.cx, self.p, x.len() / f.w1.k);
        f.norm.fwd(cx, p, x, &mut s.n);
        f.w1.fwd(cx, p, &s.n.y, fit(&mut s.h, rows * f.w1.n));
        act::silu_fwd(cx, &s.h, fit(&mut s.s, rows * f.w1.n));
        self.drop.apply(cx, site, f.w1.n, &mut s.s);
        let y = fit(t, rows * f.w2.n);
        f.w2.fwd(cx, p, &s.s, y);
        self.drop.apply(cx, site + 1, f.w2.n, y);
        residual(cx, x, y, 0.5, out);
    }

    /// Adds the FFN branch's input gradient into `dx`, which holds the residual's.
    #[allow(clippy::too_many_arguments)]
    fn ffn_bwd(&self, f: &Ffn, site: u64, x: &[T], s: &FfnS<T>, g: &mut [T], dx: &mut [T], sc: &mut Scratch<T>) {
        let (cx, p, rows) = (&self.cx, self.p, x.len() / f.w1.k);
        scaled(cx, dx, 0.5, &mut sc.t);
        self.drop.apply(cx, site + 1, f.w2.n, &mut sc.t);
        let ds = zeroed(&mut sc.w, rows * f.w1.n);
        f.w2.bwd(cx, p, g, &s.s, &sc.t, Some(ds));
        self.drop.apply(cx, site, f.w1.n, ds);
        let dh = zeroed(&mut sc.w2, rows * f.w1.n);
        act::silu_bwd(cx, &s.h, ds, dh);
        let da = zeroed(&mut sc.da, x.len());
        f.w1.bwd(cx, p, g, &s.n.y, dh, Some(da));
        f.norm.bwd(cx, p, g, x, &s.n, da, dx);
    }

    /// `x` rows×d → `s.fin.y`.
    pub fn fwd(&self, b: &BlockP, x: &[T], s: &mut BlockS<T>, sc: &mut Scratch<T>) {
        let (cx, p, site) = (&self.cx, self.p, self.site);
        let (d, rows) = (b.out.n, x.len() / b.out.n);
        self.ffn_fwd(&b.ff1, site, x, &mut s.f1, &mut sc.t, &mut s.x1);

        b.attn_norm.fwd(cx, p, &s.x1, &mut s.an);
        b.qkv.fwd(cx, p, &s.an.y, fit(&mut s.qkv, rows * 3 * d));
        let at = Attn { d, heads: self.heads, mask: self.mask };
        at.fwd(cx, &s.qkv, self.segs, self.rope, fit(&mut s.ctx, rows * d), &mut s.att);
        let y = fit(&mut sc.t, rows * d);
        b.out.fwd(cx, p, &s.ctx, y);
        self.drop.apply(cx, site + 2, d, y);
        residual(cx, &s.x1, y, 1.0, &mut s.x2);

        b.conv_norm.fwd(cx, p, &s.x2, &mut s.cn);
        b.pw1.fwd(cx, p, &s.cn.y, fit(&mut s.u, rows * 2 * d));
        act::glu_fwd(cx, &s.u, d, fit(&mut s.g, rows * d));
        dwconv::fwd(cx, &s.g, d, self.segs, &p[b.dw.w.clone()], &p[b.dw.b.clone()], fit(&mut s.c, rows * d));
        b.dw_norm.fwd(cx, p, &s.c, &mut s.dn);
        act::silu_fwd(cx, &s.dn.y, fit(&mut s.s, rows * d));
        let y = fit(&mut sc.t, rows * d);
        b.pw2.fwd(cx, p, &s.s, y);
        self.drop.apply(cx, site + 3, d, y);
        residual(cx, &s.x2, y, 1.0, &mut s.x3);

        self.ffn_fwd(&b.ff2, site + 4, &s.x3, &mut s.f2, &mut sc.t, &mut s.x4);
        b.final_norm.fwd(cx, p, &s.x4, &mut s.fin);
    }

    /// From dL/d(output) `dy`: adds every parameter gradient into `g` and writes dL/dx into `dx`.
    #[allow(clippy::too_many_arguments)]
    pub fn bwd(&self, b: &BlockP, x: &[T], s: &BlockS<T>, g: &mut [T], dy: &[T], dx: &mut [T], sc: &mut Scratch<T>) {
        let (cx, p, site) = (&self.cx, self.p, self.site);
        let (d, rows) = (b.out.n, x.len() / b.out.n);
        dx.fill(T::ZERO);
        b.final_norm.bwd(cx, p, g, &s.x4, &s.fin, dy, dx);
        self.ffn_bwd(&b.ff2, site + 4, &s.x3, &s.f2, g, dx, sc);

        scaled(cx, dx, 1.0, &mut sc.t);
        self.drop.apply(cx, site + 3, d, &mut sc.t);
        let dsv = zeroed(&mut sc.w2, rows * d);
        b.pw2.bwd(cx, p, g, &s.s, &sc.t, Some(&mut *dsv));
        let dn = zeroed(&mut sc.w, rows * d);
        act::silu_bwd(cx, &s.dn.y, dsv, dn);
        let dc = zeroed(&mut sc.da, rows * d);
        b.dw_norm.bwd(cx, p, g, &s.c, &s.dn, dn, dc);
        let dg = zeroed(&mut sc.w2, rows * d);
        let (dw, db) = super::sub::two(g, &b.dw.w, &b.dw.b);
        dwconv::bwd(cx, &s.g, d, self.segs, &p[b.dw.w.clone()], dc, dg, dw, db);
        let du = zeroed(&mut sc.w, rows * 2 * d);
        act::glu_bwd(cx, &s.u, d, dg, du);
        let da = zeroed(&mut sc.da, rows * d);
        b.pw1.bwd(cx, p, g, &s.cn.y, du, Some(&mut *da));
        b.conv_norm.bwd(cx, p, g, &s.x2, &s.cn, da, dx);

        scaled(cx, dx, 1.0, &mut sc.t);
        self.drop.apply(cx, site + 2, d, &mut sc.t);
        let dctx = zeroed(&mut sc.w2, rows * d);
        b.out.bwd(cx, p, g, &s.ctx, &sc.t, Some(&mut *dctx));
        let dqkv = zeroed(&mut sc.w, rows * 3 * d);
        Attn { d, heads: self.heads, mask: self.mask }.bwd(cx, &s.qkv, self.segs, self.rope, &s.att, dctx, dqkv);
        let da = zeroed(&mut sc.da, rows * d);
        b.qkv.bwd(cx, p, g, &s.an.y, dqkv, Some(&mut *da));
        b.attn_norm.bwd(cx, p, g, &s.x1, &s.an, da, dx);

        self.ffn_bwd(&b.ff1, site, x, &s.f1, g, dx, sc);
    }
}
