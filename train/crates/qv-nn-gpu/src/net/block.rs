//! One Conformer block on the device, statement for statement qv-nn's `model::block`.

use super::{Model, norm_t};
use crate::dev::T;
use crate::error::Result;
use crate::op::{AttnT, DSegs, NormT};
use qv_nn::model::layout::{BlockP, Ffn, Lin};
use qv_nn::ops::attn::Mask;

#[derive(Clone, Copy)]
pub(super) struct FfnT {
    n: NormT,
    h: T,
    s: T,
}

/// What one block's forward keeps for its backward (qv-nn's `BlockS`).
#[derive(Clone, Copy)]
pub(super) struct BlockT {
    x1: T,
    x2: T,
    x3: T,
    x4: T,
    f1: FfnT,
    f2: FfnT,
    an: NormT,
    qkv: T,
    att: AttnT,
    ctx: T,
    cn: NormT,
    u: T,
    g: T,
    c: T,
    dn: NormT,
    s: T,
    pub fin: NormT,
}

/// A block's surroundings: segments of its frame rate, mask and first dropout site.
pub(super) struct Bx<'a> {
    pub sg: &'a DSegs,
    pub mask: Mask,
    pub site: u64,
}

impl Model<'_> {
    pub(super) fn block_t(&self, i: usize, rows: usize, span: usize) -> Result<BlockT> {
        let (c, st) = (&self.cfg, &self.st);
        let (d, ff) = (c.d, c.ff);
        let g = |f: &str, n: usize| st.get(&format!("b{i}.{f}"), n);
        let ffn = |p: &str| -> Result<FfnT> { Ok(FfnT { n: norm_t(st, &format!("b{i}.{p}.n"), rows, d)?, h: g(&format!("{p}.h"), rows * ff)?, s: g(&format!("{p}.s"), rows * ff)? }) };
        let nt = |p: &str| norm_t(st, &format!("b{i}.{p}"), rows, d);
        let att = AttnT { q: g("att.q", rows * d)?, k: g("att.k", rows * d)?, p: g("att.p", rows * c.heads * span)?, span };
        Ok(BlockT {
            x1: g("x1", rows * d)?,
            x2: g("x2", rows * d)?,
            x3: g("x3", rows * d)?,
            x4: g("x4", rows * d)?,
            f1: ffn("f1")?,
            f2: ffn("f2")?,
            an: nt("an")?,
            qkv: g("qkv", rows * 3 * d)?,
            att,
            ctx: g("ctx", rows * d)?,
            cn: nt("cn")?,
            u: g("u", rows * 2 * d)?,
            g: g("g", rows * d)?,
            c: g("c", rows * d)?,
            dn: nt("dn")?,
            s: g("s", rows * d)?,
            fin: nt("fin")?,
        })
    }

    fn sc(&self, name: &str, n: usize) -> Result<T> {
        self.st.get(&format!("sc.{name}"), n)
    }

    pub(super) fn lin_fwd(&self, l: &Lin, x: T, y: T) -> Result<()> {
        self.name(&l.w);
        self.o.linear_fwd(x, l.k, self.p.range(&l.w), self.p.range(&l.b), y, false)
    }

    pub(super) fn lin_bwd(&self, l: &Lin, x: T, dy: T, dx: Option<T>) -> Result<()> {
        self.name(&l.w);
        self.o.linear_bwd(x, l.k, self.p.range(&l.w), dy, dx, self.g.range(&l.w), self.g.range(&l.b), false)
    }

    /// `lin_bwd` writing dX over `dx` (qv-nn adds it into zeros: the same bits).
    fn lin_bwd0(&self, l: &Lin, x: T, dy: T, dx: T) -> Result<()> {
        self.name(&l.w);
        self.o.linear_bwd_to(x, l.k, self.p.range(&l.w), dy, Some((dx, false)), self.g.range(&l.w), self.g.range(&l.b), false)
    }

    fn ffn_fwd(&self, f: &Ffn, site: u64, x: T, s: FfnT, out: T) -> Result<()> {
        let (o, rows) = (&self.o, x.len / f.w1.k);
        o.ln_fwd(x, f.w1.k, self.p.range(&f.norm.g), self.p.range(&f.norm.b), s.n)?;
        self.lin_fwd(&f.w1, s.n.y, s.h)?;
        o.silu_drop(self.drop, site, f.w1.n, s.h, s.s)?;
        let y = self.sc("t", rows * f.w2.n)?;
        self.lin_fwd(&f.w2, s.s, y)?;
        o.drop_residual(self.drop, site + 1, f.w2.n, x, y, 0.5, out)
    }

    /// Adds the FFN branch's input gradient into `dx`, which holds the residual's.
    fn ffn_bwd(&self, f: &Ffn, site: u64, x: T, s: FfnT, dx: T) -> Result<()> {
        let (o, rows) = (&self.o, x.len / f.w1.k);
        let t = self.sc("t", dx.len)?;
        o.scale_drop(self.drop, site + 1, f.w2.n, dx, 0.5, t)?;
        let ds = self.sc("w", rows * f.w1.n)?;
        self.lin_bwd0(&f.w2, s.s, t, ds)?;
        let dh = self.sc("w2", rows * f.w1.n)?;
        o.drop_silu_bwd(self.drop, site, f.w1.n, s.h, ds, dh)?;
        let da = self.sc("da", x.len)?;
        self.lin_bwd0(&f.w1, s.n.y, dh, da)?;
        o.ln_bwd(x, f.w1.k, self.p.range(&f.norm.g), s.n, da, dx, self.g.range(&f.norm.g), self.g.range(&f.norm.b))
    }

    /// `x` rows×d → `s.fin.y`.
    pub(super) fn block_fwd(&self, b: &BlockP, bx: &Bx, x: T, s: &BlockT) -> Result<()> {
        let (o, p, site) = (&self.o, self.p, bx.site);
        let (d, rows, heads) = (b.out.n, x.len / b.out.n, self.cfg.heads);
        self.ffn_fwd(&b.ff1, site, x, s.f1, s.x1)?;
        o.ln_fwd(s.x1, d, p.range(&b.attn_norm.g), p.range(&b.attn_norm.b), s.an)?;
        self.lin_fwd(&b.qkv, s.an.y, s.qkv)?;
        o.attn_fwd(s.qkv, d, heads, bx.mask, bx.sg, self.rope()?, s.ctx, s.att)?;
        let y = self.sc("t", rows * d)?;
        self.lin_fwd(&b.out, s.ctx, y)?;
        o.drop_residual(self.drop, site + 2, d, s.x1, y, 1.0, s.x2)?;

        o.ln_fwd(s.x2, d, p.range(&b.conv_norm.g), p.range(&b.conv_norm.b), s.cn)?;
        self.lin_fwd(&b.pw1, s.cn.y, s.u)?;
        o.glu(s.u, d, s.g)?;
        o.dw_fwd(s.g, d, bx.sg, p.range(&b.dw.w), p.range(&b.dw.b), s.c)?;
        o.ln_fwd(s.c, d, p.range(&b.dw_norm.g), p.range(&b.dw_norm.b), s.dn)?;
        o.silu(s.dn.y, s.s)?;
        let y = self.sc("t", rows * d)?;
        self.lin_fwd(&b.pw2, s.s, y)?;
        o.drop_residual(self.drop, site + 3, d, s.x2, y, 1.0, s.x3)?;

        self.ffn_fwd(&b.ff2, site + 4, s.x3, s.f2, s.x4)?;
        o.ln_fwd(s.x4, d, p.range(&b.final_norm.g), p.range(&b.final_norm.b), s.fin)
    }

    /// From dL/d(output) `dy`: adds every parameter gradient and writes dL/dx into `dx`.
    pub(super) fn block_bwd(&self, b: &BlockP, bx: &Bx, x: T, s: &BlockT, dy: T, dx: T) -> Result<()> {
        let (o, p, g, site) = (&self.o, self.p, self.g, bx.site);
        let (d, rows, heads) = (b.out.n, x.len / b.out.n, self.cfg.heads);
        o.ln_bwd_to(s.x4, d, p.range(&b.final_norm.g), s.fin, dy, dx, false, g.range(&b.final_norm.g), g.range(&b.final_norm.b))?;
        self.ffn_bwd(&b.ff2, site + 4, s.x3, s.f2, dx)?;

        let t = self.sc("t", dx.len)?;
        o.scale_drop(self.drop, site + 3, d, dx, 1.0, t)?;
        let dsv = self.sc("w2", rows * d)?;
        self.lin_bwd0(&b.pw2, s.s, t, dsv)?;
        let dn = self.sc("w", rows * d)?;
        o.silu_bwd0(s.dn.y, dsv, dn)?;
        let dc = self.sc("da", rows * d)?;
        o.ln_bwd_to(s.c, d, p.range(&b.dw_norm.g), s.dn, dn, dc, false, g.range(&b.dw_norm.g), g.range(&b.dw_norm.b))?;
        let dg = self.sc("w2", rows * d)?;
        o.dw_bwd_to(s.g, d, bx.sg, p.range(&b.dw.w), dc, dg, false, g.range(&b.dw.w), g.range(&b.dw.b))?;
        let du = self.sc("w", rows * 2 * d)?;
        o.glu_bwd_to(s.u, d, dg, du, false)?;
        let da = self.sc("da", rows * d)?;
        self.lin_bwd0(&b.pw1, s.cn.y, du, da)?;
        o.ln_bwd(s.x2, d, p.range(&b.conv_norm.g), s.cn, da, dx, g.range(&b.conv_norm.g), g.range(&b.conv_norm.b))?;

        let t = self.sc("t", dx.len)?;
        o.scale_drop(self.drop, site + 2, d, dx, 1.0, t)?;
        let dctx = self.sc("w2", rows * d)?;
        self.lin_bwd0(&b.out, s.ctx, t, dctx)?;
        let dqkv = self.sc("w", rows * 3 * d)?;
        o.attn_bwd_to(s.qkv, d, heads, bx.mask, bx.sg, self.rope()?, s.att, dctx, dqkv, false)?;
        let da = self.sc("da", rows * d)?;
        self.lin_bwd0(&b.qkv, s.an.y, dqkv, da)?;
        o.ln_bwd(s.x1, d, p.range(&b.attn_norm.g), s.an, da, dx, g.range(&b.attn_norm.g), g.range(&b.attn_norm.b))?;

        self.ffn_bwd(&b.ff1, site, x, s.f1, dx)
    }
}
