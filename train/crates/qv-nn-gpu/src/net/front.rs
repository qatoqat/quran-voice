//! fbank → conv1 → GELU → conv2 → GELU → proj → LayerNorm on the device (qv-nn's
//! `model::frontend`), channels last.

use super::{Geo, Model, norm_t};
use crate::dev::T;
use crate::error::Result;

impl Model<'_> {
    fn front_t(&self, geo: &Geo) -> Result<[T; 5]> {
        let (c, st) = (&self.cfg, &self.st);
        let n1 = geo.k1.rows_out * geo.k1.f_out() * c.channels;
        let n2 = geo.k2.rows_out * geo.k2.f_out() * c.channels;
        Ok([st.get("front.c1", n1)?, st.get("front.g1", n1)?, st.get("front.c2", n2)?, st.get("front.g2", n2)?, st.get("front.p", geo.k2.rows_out * c.d)?])
    }

    /// `x` fbank → the frontend's output `front.n.y`, rows×d at 40 ms.
    pub(super) fn front_fwd(&self, geo: &Geo, x: T) -> Result<T> {
        let (c, np, o, p) = (&self.cfg, &self.np, &self.o, self.p);
        let [c1, g1, c2, g2, pj] = self.front_t(geo)?;
        self.name(&np.conv1.w);
        o.conv_fwd(&geo.k1, x, p.range(&np.conv1.w), p.range(&np.conv1.b), c1)?;
        o.gelu(c1, g1)?;
        self.name(&np.conv2.w);
        o.conv_fwd(&geo.k2, g1, p.range(&np.conv2.w), p.range(&np.conv2.b), c2)?;
        o.gelu(c2, g2)?;
        self.lin_fwd(&np.proj, g2, pj)?;
        let n = norm_t(&self.st, "front.n", geo.k2.rows_out, c.d)?;
        o.ln_fwd(pj, c.d, p.range(&np.in_norm.g), p.range(&np.in_norm.b), n)?;
        Ok(n.y)
    }

    /// Adds the frontend's parameter gradients from dL/d(output) `dh`.
    pub(super) fn front_bwd(&self, geo: &Geo, x: T, dh: T) -> Result<()> {
        let (c, np, o, p, g, st) = (&self.cfg, &self.np, &self.o, self.p, self.g, &self.st);
        let [c1, g1, c2, g2, pj] = self.front_t(geo)?;
        let n = norm_t(st, "front.n", geo.k2.rows_out, c.d)?;
        let zeroed = |name: &str, len: usize| -> Result<T> {
            let t = st.get(name, len)?;
            o.fill(t, 0.0)?;
            Ok(t)
        };
        let dp = zeroed("front.d2", pj.len)?;
        o.ln_bwd(pj, c.d, p.range(&np.in_norm.g), n, dh, dp, g.range(&np.in_norm.g), g.range(&np.in_norm.b))?;
        let dg2 = zeroed("front.d1", g2.len)?;
        self.lin_bwd(&np.proj, g2, dp, Some(dg2))?;
        let dc2 = zeroed("front.d2", c2.len)?;
        o.gelu_bwd(c2, dg2, dc2)?;
        let dg1 = zeroed("front.d1", g1.len)?;
        self.name(&np.conv2.w);
        o.conv_bwd(&geo.k2, g1, p.range(&np.conv2.w), dc2, Some(dg1), g.range(&np.conv2.w), g.range(&np.conv2.b))?;
        let dc1 = zeroed("front.d2", c1.len)?;
        o.gelu_bwd(c1, dg1, dc1)?;
        self.name(&np.conv1.w);
        o.conv_bwd(&geo.k1, x, p.range(&np.conv1.w), dc1, None, g.range(&np.conv1.w), g.range(&np.conv1.b))
    }
}
