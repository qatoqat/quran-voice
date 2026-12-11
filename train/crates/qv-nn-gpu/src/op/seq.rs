//! Ops along time: segment tables, the causal depthwise conv, the frontend's convs (im2col +
//! GEMM, col2im) and the U-Net's resampling, all from host-built u32 row tables.

use super::{Ops, f, stride, u};
use crate::dev::{Store, T};
use crate::error::Result;
use crate::prec::Role;
use qv_nn::Dims;
use qv_nn::ops::conv2d::out_len;
use qv_nn::ops::unet::{Up, pooled};
use qv_nn::ops::{Seg, total};

const NONE: u32 = u32::MAX;

/// A packed batch's segments with per-row start, length and end tables.
#[derive(Clone, Debug)]
pub struct DSegs {
    pub segs: Vec<Seg>,
    pub rows: usize,
    pub start: T,
    pub len: T,
    pub end: T,
}

impl DSegs {
    pub fn new(st: &Store, name: &str, segs: &[Seg]) -> Result<DSegs> {
        let rows = total(segs);
        let (mut s, mut l, mut e) = (vec![NONE; rows.max(1)], vec![0u32; rows.max(1)], vec![0u32; rows.max(1)]);
        for g in segs {
            for r in g.start..g.end() {
                (s[r], l[r], e[r]) = (g.start as u32, g.len as u32, g.end() as u32);
            }
        }
        let start = st.put_u32(&format!("{name}.start"), &s)?;
        let len = st.put_u32(&format!("{name}.len"), &l)?;
        let end = st.put_u32(&format!("{name}.end"), &e)?;
        Ok(DSegs { segs: segs.to_vec(), rows, start, len, end })
    }

    pub fn max_len(&self) -> usize {
        self.segs.iter().map(|g| g.len).max().unwrap_or(0)
    }
}

/// A 3×3 stride-2 valid conv's geometry and its row tables over one batch.
pub struct Conv {
    pub cin: usize,
    pub cout: usize,
    pub f_in: usize,
    pub rows_in: usize,
    pub rows_out: usize,
    src: T,
    cand: T,
    src_host: Vec<u32>,
}

impl Conv {
    pub fn new(st: &Store, name: &str, cin: usize, cout: usize, f_in: usize, segs: &[Seg]) -> Result<Conv> {
        let outs = qv_nn::ops::conv2d::Conv2d::out_segs(segs);
        let (rows_in, rows_out) = (total(segs), total(&outs));
        let mut src = vec![0u32; rows_out.max(1)];
        let mut cand = vec![NONE; 2 * rows_in.max(1)];
        for (g, o) in segs.iter().zip(&outs) {
            for t in 0..o.len {
                src[o.start + t] = (g.start + 2 * t) as u32;
            }
            for i in 0..g.len {
                let mut c = vec![];
                if i % 2 == 0 && i >= 2 && i / 2 - 1 < o.len {
                    c.push(o.start + i / 2 - 1);
                }
                if i / 2 < o.len {
                    c.push(o.start + i / 2);
                }
                for (k, t) in c.into_iter().enumerate() {
                    cand[2 * (g.start + i) + k] = t as u32;
                }
            }
        }
        let src_host = src;
        let src = st.put_u32(&format!("{name}.src"), &src_host)?;
        let cand = st.put_u32(&format!("{name}.cand"), &cand)?;
        Ok(Conv { cin, cout, f_in, rows_in, rows_out, src, cand, src_host })
    }

    pub fn f_out(&self) -> usize {
        out_len(self.f_in)
    }

    fn k(&self) -> usize {
        9 * self.cin
    }

    /// Output rows per im2col block (≈64 MB of columns).
    fn block(&self) -> usize {
        ((16 << 20) / (self.f_out() * self.k()).max(1)).max(1)
    }

    fn blocks(&self) -> impl Iterator<Item = (usize, usize)> {
        let b = self.block();
        (0..self.rows_out).step_by(b).map(move |t0| (t0, (t0 + b).min(self.rows_out)))
    }
}

/// The U-Net's row maps for one batch (`segs` at 40 ms).
pub struct Unet {
    pool: T,
    pool_bwd: T,
    up: T,
    up_bwd: T,
    pub rows: usize,
    pub rows2: usize,
}

impl Unet {
    pub fn new(st: &Store, segs: &[Seg], mode: Up) -> Result<Unet> {
        let ps = pooled(segs);
        let (rows, rows2) = (total(segs), total(&ps));
        let (mut pool, mut pool_bwd) = (vec![0u32; 2 * rows2.max(1)], vec![NONE; 2 * rows.max(1)]);
        let (mut up, mut up_bwd) = (vec![NONE; rows.max(1)], vec![NONE; 2 * rows2.max(1)]);
        for (g, p) in segs.iter().zip(&ps) {
            for j in 0..p.len {
                let (a, b) = (g.start + 2 * j, g.start + (2 * j + 1).min(g.len - 1));
                (pool[2 * (p.start + j)], pool[2 * (p.start + j) + 1]) = (a as u32, b as u32);
                pool_bwd[2 * a] = (p.start + j) as u32;
                pool_bwd[2 * b + (a == b) as usize] = (p.start + j) as u32;
            }
            let mut fed = vec![0usize; p.len];
            for t in 0..g.len {
                let src = match mode {
                    Up::Aligned => Some(t / 2),
                    Up::Shifted => t.checked_sub(1).map(|t| t / 2),
                };
                if let Some(j) = src {
                    up[g.start + t] = (p.start + j) as u32;
                    up_bwd[2 * (p.start + j) + fed[j]] = (g.start + t) as u32;
                    fed[j] += 1;
                }
            }
        }
        let put = |n: &str, v: &[u32]| st.put_u32(&format!("unet.{n}"), v);
        Ok(Unet { pool: put("pool", &pool)?, pool_bwd: put("pool_bwd", &pool_bwd)?, up: put("up", &up)?, up_bwd: put("up_bwd", &up_bwd)?, rows, rows2 })
    }
}

impl Ops<'_> {
    pub fn dw_fwd(&self, x: T, c: usize, sg: &DSegs, w: T, b: T, y: T) -> Result<()> {
        let k = w.len / c;
        self.launch("dw_fwd", stride(x.len), &[u(x.len), x.arg(), w.arg(), b.arg(), y.arg(), sg.start.arg(), u(c), u(k)])
    }

    /// Adds dx, dw and db.
    #[allow(clippy::too_many_arguments)]
    pub fn dw_bwd(&self, x: T, c: usize, sg: &DSegs, w: T, dy: T, dx: T, dw: T, db: T) -> Result<()> {
        self.dw_bwd_to(x, c, sg, w, dy, dx, true, dw, db)
    }

    /// `dw_bwd` with dx added into (`acc`) or written as into zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn dw_bwd_to(&self, x: T, c: usize, sg: &DSegs, w: T, dy: T, dx: T, acc: bool, dw: T, db: T) -> Result<()> {
        let (k, rows) = (w.len / c, x.len / c);
        if rows == 0 {
            return Ok(());
        }
        self.launch("dw_dx", stride(x.len), &[u(x.len), w.arg(), dy.arg(), dx.arg(), sg.end.arg(), u(c), u(k), u(acc as usize)])?;
        let chunks = rows.div_ceil(256);
        let part = self.scratch.get("dw.part", chunks * c * k)?;
        let grid = [(c * k).div_ceil(256) as u32, chunks as u32, 1];
        self.launch("dw_part", grid, &[u(rows), x.arg(), dy.arg(), part.arg(), sg.start.arg(), u(c), u(k)])?;
        self.reduce_then_add(part, chunks, c * k, c * k, dw)?;
        self.col_sum(dy, c, db)
    }

    fn im2col(&self, cv: &Conv, x: T, t0: usize, t1: usize) -> Result<T> {
        let n = (t1 - t0) * cv.f_out() * cv.k();
        let cols = self.scratch.get("conv.cols", n)?;
        let args = [u(n), x.arg(), cols.arg(), cv.src.arg(), u(t0), u(cv.f_out()), u(cv.f_in), u(cv.cin)];
        self.launch("conv_im2col", stride(n), &args)?;
        Ok(cols)
    }

    /// x rows_in×(f_in·cin) → y rows_out×(f_out·cout); w Burn's [cout, cin, 3, 3].
    pub fn conv_fwd(&self, cv: &Conv, x: T, w: T, b: T, y: T) -> Result<()> {
        let (fo, k, co) = (cv.f_out(), cv.k(), cv.cout);
        for (t0, t1) in cv.blocks() {
            let np = (t1 - t0) * fo;
            let cols = self.im2col(cv, x, t0, t1)?;
            let yb = y.at(t0 * fo * co, np * co);
            self.mm_bias(Role::Fwd, Dims { m: np, n: co, k }, cols.n(k), w.t(k), yb.n(co), false, [false; 2], Some(b))?;
        }
        Ok(())
    }

    /// Adds dw, db and, with `dx`, the col2im of dy·W.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_bwd(&self, cv: &Conv, x: T, w: T, dy: T, dx: Option<T>, dw: T, db: T) -> Result<()> {
        self.memo.set(None);
        let (fo, k, co) = (cv.f_out(), cv.k(), cv.cout);
        for (t0, t1) in cv.blocks() {
            let np = (t1 - t0) * fo;
            let dyb = dy.at(t0 * fo * co, np * co);
            let cols = self.im2col(cv, x, t0, t1)?;
            self.mm(Role::Dw, Dims { m: co, n: k, k: np }, dyb.t(co), cols.n(k), dw.n(k), true, [true, false])?;
            let Some(dx) = dx else { continue };
            let dcols = self.scratch.get("conv.dcols", np * k)?;
            self.mm(Role::Dx, Dims { m: np, n: k, k: co }, dyb.n(co), w.n(k), dcols.n(k), false, [true, false])?;
            let (s0, s1) = (cv.src_host[t0] as usize, cv.src_host[t1 - 1] as usize + 3);
            let n = (s1 - s0) * cv.f_in * cv.cin;
            let args = [u(n), dx.arg(), dcols.arg(), cv.src.arg(), cv.cand.arg(), u(s0), u(t0), u(t1), u(fo), u(cv.f_in), u(cv.cin)];
            self.launch("conv_col2im", stride(n), &args)?;
        }
        self.col_sum(dy, co, db)
    }

    pub fn pool2_fwd(&self, un: &Unet, x: T, d: usize, y: T) -> Result<()> {
        let n = un.rows2 * d;
        self.launch("unet_pool", stride(n), &[u(n), y.arg(), x.arg(), un.pool.arg(), u(d)])
    }

    /// dx += ½·dy over each pooled row's pair.
    pub fn pool2_bwd(&self, un: &Unet, dy: T, d: usize, dx: T) -> Result<()> {
        let n = un.rows * d;
        self.launch("unet_gather_fma", stride(n), &[u(n), dx.arg(), dy.arg(), un.pool_bwd.arg(), u(d), f(0.5)])
    }

    pub fn up2_fwd(&self, un: &Unet, x: T, d: usize, y: T) -> Result<()> {
        let n = un.rows * d;
        self.launch("unet_gather", stride(n), &[u(n), y.arg(), x.arg(), un.up.arg(), u(d)])
    }

    pub fn up2_bwd(&self, un: &Unet, dy: T, d: usize, dx: T) -> Result<()> {
        let n = un.rows2 * d;
        self.launch("unet_gather_add", stride(n), &[u(n), dx.arg(), dy.arg(), un.up_bwd.arg(), u(d), f(1.0)])
    }
}
