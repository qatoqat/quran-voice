//! The whole network on the device, mirroring qv-nn's `model::Net` (same parameter layout, so a
//! `.qvw` loads through qv-nn's `ParamSet` and uploads as one span): forward over a packed batch to
//! log-probs, backward from dL/d(log-prob) adding into the gradient span.

mod block;
mod front;

use crate::dev::{self, Store, T};
use crate::error::{Result, invalid};
use crate::exec::Exec;
use crate::gemm::Path;
use crate::op::{Conv, DSegs, NormT, Ops, RopeT, Unet};
use crate::prec::Prec;
use block::{BlockT, Bx};
use qv_nn::model::layout::{NetP, layout};
use qv_nn::model::{Config, Drop};
use qv_nn::ops::Seg;
use qv_nn::ops::conv2d::Conv2d;
use qv_nn::ops::unet::pooled;

pub(crate) fn norm_t(st: &Store, name: &str, rows: usize, d: usize) -> Result<NormT> {
    Ok(NormT { y: st.get(&format!("{name}.y"), rows * d)?, mean: st.get(&format!("{name}.mean"), rows)?, rstd: st.get(&format!("{name}.rstd"), rows)? })
}

/// One forward's geometry: the frontend convs' tables, segments at 40 and 80 ms, U-Net maps.
struct Geo {
    k1: Conv,
    k2: Conv,
    s40: DSegs,
    s80: DSegs,
    un: Unet,
}

pub struct Model<'e> {
    pub cfg: Config,
    pub np: NetP,
    pub o: Ops<'e>,
    pub st: Store<'e>,
    /// Weights in qv-nn's `ParamSet` layout (alignment padding included).
    pub p: T,
    /// Gradients, same layout; `backward` adds into them.
    pub g: T,
    pub drop: Drop,
    rope: Option<RopeT>,
    geo: Option<Geo>,
    /// Parameter name (without `.weight`) by the offset of its weight, to name the GEMMs.
    names: std::collections::HashMap<usize, String>,
}

impl<'e> Model<'e> {
    /// The network of `cfg` with weights `data` (qv-nn's layout of `cfg`).
    pub fn new(e: &'e dyn Exec, cfg: Config, data: &[f32], path: Path, split: Option<usize>) -> Result<Model<'e>> {
        Model::with(e, cfg, data, Prec::of(path), split)
    }

    pub fn with(e: &'e dyn Exec, cfg: Config, data: &[f32], prec: Prec, split: Option<usize>) -> Result<Model<'e>> {
        let (ps, np) = layout(&cfg);
        if ps.data.len() != data.len() {
            return invalid(format!("{} weights for a layout of {}", data.len(), ps.data.len()));
        }
        let st = Store::new(e);
        let p = st.put("params", data)?;
        let g = st.get("grads", data.len())?;
        let names = ps.specs.iter().filter_map(|s| Some((s.offset, s.name.strip_suffix(".weight")?.to_string()))).collect();
        Ok(Model { cfg, np, o: Ops::with(e, prec, split), st, p, g, drop: Drop::OFF, rope: None, geo: None, names })
    }

    /// Names the GEMMs that follow after the weight at `w`.
    pub(crate) fn name(&self, w: &std::ops::Range<usize>) {
        self.o.named(self.names.get(&w.start).map_or("?", String::as_str));
    }

    pub fn exec(&self) -> &'e dyn Exec {
        self.o.e
    }

    fn rope(&self) -> Result<&RopeT> {
        self.rope.as_ref().ok_or_else(|| crate::Error::Invalid("no forward yet".into()))
    }

    fn geo(&self) -> Result<&Geo> {
        self.geo.as_ref().ok_or_else(|| crate::Error::Invalid("no forward yet".into()))
    }

    /// Model-frame (40 ms) segments of the last forward.
    pub fn segs(&self) -> Vec<Seg> {
        self.geo.as_ref().map_or(vec![], |g| g.s40.segs.clone())
    }

    fn inner(&self, i: usize) -> bool {
        (self.cfg.n_outer..self.cfg.n_outer + self.cfg.n_inner).contains(&i)
    }

    fn bx<'a>(&self, geo: &'a Geo, i: usize) -> Bx<'a> {
        let inner = self.inner(i);
        Bx { sg: if inner { &geo.s80 } else { &geo.s40 }, mask: self.cfg.mask.for_block(i, inner), site: 16 * i as u64 }
    }

    fn span(&self, bx: &Bx) -> usize {
        bx.mask.span(bx.sg.max_len())
    }

    fn block_s(&self, i: usize) -> Result<BlockT> {
        let geo = self.geo()?;
        let bx = self.bx(geo, i);
        self.block_t(i, bx.sg.rows, self.span(&bx))
    }

    /// `x` fbank rows×n_mels (normalized), one segment per item → log-probs `lp()`.
    pub fn forward(&mut self, x: &[f32], segs_in: &[Seg], drop: Drop) -> Result<()> {
        let c = self.cfg;
        let (d, no, ni, nb) = (c.d, c.n_outer, c.n_inner, c.blocks());
        self.drop = drop;
        let st = &self.st;
        let xt = st.put("x", x)?;
        let s1 = Conv2d::out_segs(segs_in);
        let k1 = Conv::new(st, "k1", 1, c.channels, c.n_mels, segs_in)?;
        let k2 = Conv::new(st, "k2", c.channels, c.channels, k1.f_out(), &s1)?;
        let segs = Conv2d::out_segs(&s1);
        let (s40, s80) = (DSegs::new(st, "s40", &segs)?, DSegs::new(st, "s80", &pooled(&segs))?);
        let un = Unet::new(st, &segs, c.up)?;
        let need = s40.max_len().max(1);
        if self.rope.as_ref().is_none_or(|r| r.max_pos < need) {
            self.rope = Some(RopeT::new(st, d / c.heads, need.next_multiple_of(256), c.rope_f32)?);
        }
        self.geo = Some(Geo { k1, k2, s40, s80, un });
        let geo = self.geo()?;
        let (rows, rows2) = (geo.un.rows, geo.un.rows2);
        let front = self.front_fwd(geo, xt)?;
        let mut prev: Option<T> = None;
        for i in 0..nb {
            let x = match i {
                0 => front,
                _ if i == no => {
                    let pooled = st.get("pooled", rows2 * d)?;
                    self.o.pool2_fwd(&geo.un, prev.unwrap(), d, pooled)?;
                    pooled
                }
                _ if i == no + ni => {
                    let (up, cat, merged) = (st.get("up", rows * d)?, st.get("cat", rows * 2 * d)?, st.get("merged", rows * d)?);
                    self.o.up2_fwd(&geo.un, prev.unwrap(), d, up)?;
                    let skip = st.get("skip", rows * d)?;
                    self.o.cols(false, rows, d, cat, 2 * d, 0, skip, d, 0)?;
                    self.o.cols(false, rows, d, cat, 2 * d, d, up, d, 0)?;
                    self.lin_fwd(&self.np.merge, cat, merged)?;
                    merged
                }
                _ => prev.unwrap(),
            };
            let bx = self.bx(geo, i);
            let s = self.block_t(i, bx.sg.rows, self.span(&bx))?;
            self.block_fwd(&self.np.blocks[i], &bx, x, &s)?;
            if i + 1 == no {
                self.o.copy(s.fin.y, st.get("skip", rows * d)?)?;
            }
            prev = Some(s.fin.y);
        }
        let k = c.classes;
        let (z, lp) = (st.get("z", rows * k)?, st.get("lp", rows * k)?);
        let h = &self.np.head;
        self.o.linear_fwd(prev.unwrap(), d, self.p.range(&h.w), self.p.range(&h.b), z, true)?;
        self.o.lsm_fwd(z, k, lp)
    }

    /// Log-probs of the last forward, rows×classes.
    pub fn lp(&self) -> Result<Vec<f32>> {
        let rows = self.geo()?.s40.rows;
        dev::read(self.exec(), self.st.get("lp", rows * self.cfg.classes)?)
    }

    /// The input of block `i` as the forward saw it.
    fn input(&self, i: usize, rows: usize, rows2: usize) -> Result<T> {
        let (no, ni, d) = (self.cfg.n_outer, self.cfg.n_inner, self.cfg.d);
        Ok(match i {
            0 => self.st.get("front.n.y", rows * d)?,
            _ if i == no => self.st.get("pooled", rows2 * d)?,
            _ if i == no + ni => self.st.get("merged", rows * d)?,
            _ => self.block_s(i - 1)?.fin.y,
        })
    }

    /// Adds dL/dθ into `g` from `dlp` = dL/d(log-prob) of the last forward.
    pub fn backward(&self, dlp: &[f32]) -> Result<()> {
        let k = self.cfg.classes;
        let rows = self.geo()?.un.rows;
        if dlp.len() != rows * k {
            return invalid(format!("dlp of {} for {rows}×{k} log-probs", dlp.len()));
        }
        self.backward_dev(self.st.put("dlp", dlp)?)
    }

    /// `backward` from dL/d(log-prob) already on the device (rows×classes).
    pub fn backward_dev(&self, dlp: T) -> Result<()> {
        let c = &self.cfg;
        let (d, no, ni, nb, k) = (c.d, c.n_outer, c.n_inner, c.blocks(), c.classes);
        let (o, st, geo) = (&self.o, &self.st, self.geo()?);
        let (rows, rows2) = (geo.un.rows, geo.un.rows2);
        let dlp = dlp.at(0, rows * k);
        let dz = st.get("dz", rows * k)?;
        o.fill(dz, 0.0)?;
        o.lsm_bwd(st.get("lp", rows * k)?, k, dlp, dz)?;
        // Three gradient buffers of rows×d: ga holds dL/d(output of block i) on entry to each
        // step, gb receives its input gradient, gc keeps the skip's gradient across the inner part.
        let full = [st.get("ga", rows * d)?, st.get("gb", rows * d)?, st.get("gc", rows * d)?];
        let sp = |b: usize, n: usize| full[b].at(0, n);
        let (mut ga, mut gb, mut gc, mut na) = (0, 1, 2, rows * d);
        o.fill(sp(ga, na), 0.0)?;
        let h = &self.np.head;
        let last = self.block_s(nb - 1)?.fin.y;
        o.linear_bwd(last, d, self.p.range(&h.w), dz, Some(sp(ga, na)), self.g.range(&h.w), self.g.range(&h.b), true)?;
        for i in (0..nb).rev() {
            let n = if self.inner(i) { rows2 } else { rows } * d;
            let bx = self.bx(geo, i);
            let s = self.block_s(i)?;
            let x = self.input(i, rows, rows2)?;
            self.block_bwd(&self.np.blocks[i], &bx, x, &s, sp(ga, na), sp(gb, n))?;
            o.tap(&format!("d.b{i}"), sp(gb, n))?;
            (ga, gb, na) = (gb, ga, n);
            if i == no + ni {
                let dcat = st.get("dcat", rows * 2 * d)?;
                o.fill(dcat, 0.0)?;
                self.lin_bwd(&self.np.merge, st.get("cat", rows * 2 * d)?, sp(ga, na), Some(dcat))?;
                let (dskip, dup) = (sp(gc, rows * d), st.get("dup", rows * d)?);
                o.fill(dskip, 0.0)?;
                o.fill(dup, 0.0)?;
                o.cols(true, rows, d, dskip, d, 0, dcat, 2 * d, 0)?;
                o.cols(true, rows, d, dup, d, 0, dcat, 2 * d, d)?;
                na = rows2 * d;
                o.fill(sp(ga, na), 0.0)?;
                o.up2_bwd(&geo.un, dup, d, sp(ga, na))?;
            } else if i == no {
                o.pool2_bwd(&geo.un, sp(ga, na), d, sp(gc, rows * d))?;
                (ga, gc, na) = (gc, ga, rows * d);
            }
        }
        self.front_bwd(geo, st.get("x", geo.k1.rows_in * c.n_mels)?, sp(ga, na))
    }

    /// Rows of the last forward at 40 ms.
    pub fn rows(&self) -> usize {
        self.geo.as_ref().map_or(0, |g| g.s40.rows)
    }
}
