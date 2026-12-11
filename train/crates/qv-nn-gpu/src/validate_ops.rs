//! Every model op on the device against qv-nn's CPU op, forward and backward, written once for both
//! executors. On the SIMT path the device repeats qv-nn's f32 operation order, so outputs must be
//! bitwise equal; the two exceptions are log-softmax's ln (qv-nn calls glibc's logf, the device
//! evaluates ln in f64 and rounds once: within 1e-6) and, on the tensor-core path, ops whose GEMM
//! operands are rounded to fp16 (normwise relative error ≤ 4e-3: each product carries at most 2u,
//! u = 2^-11, accumulated in f32, so the normwise error stays near 2u·(cancellation), and 8u leaves
//! room for the cancellation of zero-mean data).

use crate::dev::{self, Store, T};
use crate::error::Result;
use crate::exec::Exec;
use crate::gemm::Path;
use crate::op::{NormT, Ops};
use qv_nn::model::Drop;
use qv_nn::ops::{act, linear, norm, softmax, unet};
use qv_nn::{Cx, Rng};

#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub struct Report {
    pub name: String,
    pub ok: bool,
    pub err: f64,
    pub tol: Tol,
}

#[derive(Clone, Copy, Debug)]
pub enum Tol {
    /// Bitwise (±0 and NaN alike).
    Exact,
    /// max |got − want| ≤ a·max(1, |want|).
    Rel(f64),
    /// ‖got − want‖ / ‖want‖ ≤ r.
    RelL2(f64),
}

pub fn compare(name: &str, got: &[f32], want: &[f32], tol: Tol) -> Report {
    let mut err = 0f64;
    let mut ok = got.len() == want.len();
    let (mut e2, mut n2) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = (g as f64 - w as f64).abs();
        let d = if g.is_nan() != w.is_nan() {
            f64::INFINITY
        } else if g.is_nan() {
            0.0
        } else {
            d
        };
        e2 += d * d;
        n2 += (w as f64).powi(2);
        match tol {
            Tol::Exact => {
                ok &= d == 0.0;
                err = err.max(d);
            }
            Tol::Rel(a) => {
                let r = d / (w.abs() as f64).max(1.0);
                ok &= r <= a;
                err = err.max(r);
            }
            Tol::RelL2(_) => {}
        }
    }
    if let Tol::RelL2(r) = tol {
        err = if n2 > 0.0 { (e2 / n2).sqrt() } else { e2.sqrt() };
        ok &= err <= r;
    }
    Report { name: name.into(), ok, err, tol }
}

/// The tolerance of an op whose GEMMs run on `path`.
pub fn gemm_tol(path: Path) -> Tol {
    match path {
        Path::Tc => Tol::RelL2(4e-3),
        Path::Tc3 => Tol::RelL2(1e-5),
        Path::Simt => Tol::Exact,
    }
}

pub(crate) fn randn(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.normal() * scale).collect()
}

/// A device executor with a store and ops for one check.
pub(crate) struct Dev<'e> {
    pub st: Store<'e>,
    pub o: Ops<'e>,
    n: std::cell::Cell<usize>,
}

impl<'e> Dev<'e> {
    pub fn new(e: &'e dyn Exec, path: Path) -> Dev<'e> {
        Dev { st: Store::new(e), o: Ops::new(e, path, None), n: Default::default() }
    }

    pub fn up(&self, v: &[f32]) -> Result<T> {
        self.n.set(self.n.get() + 1);
        self.st.put(&format!("v{}", self.n.get()), v)
    }

    pub fn down(&self, t: T) -> Result<Vec<f32>> {
        self.o.e.sync()?;
        dev::read(self.o.e, t)
    }

    pub fn norm(&self, rows: usize, d: usize) -> Result<NormT> {
        Ok(NormT { y: self.up(&vec![0.0; rows * d])?, mean: self.up(&vec![0.0; rows])?, rstd: self.up(&vec![0.0; rows])? })
    }
}

/// Elementwise ops, LayerNorm, log-softmax, Linear and concatenation.
pub fn pointwise(e: &dyn Exec, path: Path) -> Result<Vec<Report>> {
    let (cx, dv, mut out) = (Cx::serial(), Dev::new(e, path), vec![]);
    let n = 777;
    let (x, dy, dx0) = (randn(n, 3.0, 1), randn(n, 1.0, 2), randn(n, 1.0, 3));
    type Pair = (&'static str, fn(&Cx, &[f32], &mut [f32]), fn(&Cx, &[f32], &[f32], &mut [f32]));
    let pairs: [Pair; 2] = [("gelu", act::gelu_fwd, act::gelu_bwd), ("silu", act::silu_fwd, act::silu_bwd)];
    for (name, f, b) in pairs {
        let (mut y, mut dx) = (vec![0.0; n], dx0.clone());
        f(&cx, &x, &mut y);
        b(&cx, &x, &dy, &mut dx);
        let (tx, ty, tdy, tdx) = (dv.up(&x)?, dv.up(&vec![0.0; n])?, dv.up(&dy)?, dv.up(&dx0)?);
        if name == "gelu" {
            dv.o.gelu(tx, ty)?
        } else {
            dv.o.silu(tx, ty)?
        };
        if name == "gelu" {
            dv.o.gelu_bwd(tx, tdy, tdx)?
        } else {
            dv.o.silu_bwd(tx, tdy, tdx)?
        };
        out.push(compare(name, &dv.down(ty)?, &y, Tol::Exact));
        out.push(compare(&format!("{name} bwd"), &dv.down(tdx)?, &dx, Tol::Exact));
    }
    let want: Vec<f32> = x.iter().zip(&dy).map(|(&a, &b)| a + b * 0.5f32).collect();
    let t = dv.up(&vec![0.0; n])?;
    dv.o.residual(dv.up(&x)?, dv.up(&dy)?, 0.5, t)?;
    out.push(compare("residual", &dv.down(t)?, &want, Tol::Exact));
    let (width, drop) = (37, Drop { p: 0.1, seed: 5 });
    let mut want = x.clone();
    act::Dropout { p: drop.p, seed: drop.seed, site: 19 }.in_place(&cx, 0, width, &mut want[..width * 21]);
    let t = dv.up(&x[..width * 21])?;
    dv.o.dropout(drop, 19, width, t)?;
    out.push(compare("dropout", &dv.down(t)?, &want[..width * 21], Tol::Exact));

    let (rows, c) = (33, 7);
    let (u, g) = (randn(rows * 2 * c, 2.0, 4), randn(rows * c, 1.0, 5));
    let (mut y, mut du) = (vec![0.0; rows * c], randn(rows * 2 * c, 1.0, 6));
    let du0 = du.clone();
    act::glu_fwd(&cx, &u, c, &mut y);
    act::glu_bwd(&cx, &u, c, &g, &mut du);
    let (tu, ty, tdu) = (dv.up(&u)?, dv.up(&vec![0.0; rows * c])?, dv.up(&du0)?);
    dv.o.glu(tu, c, ty)?;
    dv.o.glu_bwd(tu, c, dv.up(&g)?, tdu)?;
    out.push(compare("glu", &dv.down(ty)?, &y, Tol::Exact));
    out.push(compare("glu bwd", &dv.down(tdu)?, &du, Tol::Exact));

    for (rows, d) in [(37, 20), (300, 192)] {
        let mut xs = randn(rows * d, 1.0, 7);
        xs.iter_mut().enumerate().for_each(|(i, v)| *v += (i / d % 7) as f32 * 0.3);
        let (ga, be, dy) = (randn(d, 0.5, 8), randn(d, 0.5, 9), randn(rows * d, 1.0, 10));
        let (mut y, mut m, mut r) = (vec![0.0; rows * d], vec![0.0; rows], vec![0.0; rows]);
        norm::fwd(&cx, &xs, d, &ga, &be, &mut y, &mut m, &mut r);
        let (dx0, dg0, db0) = (randn(rows * d, 1.0, 11), randn(d, 1.0, 12), randn(d, 1.0, 13));
        let (mut dx, mut dg, mut db) = (dx0.clone(), dg0.clone(), db0.clone());
        norm::bwd(&cx, &xs, d, &ga, &m, &r, &dy, &mut dx, &mut dg, &mut db);
        let s = dv.norm(rows, d)?;
        let (tx, tg) = (dv.up(&xs)?, dv.up(&ga)?);
        dv.o.ln_fwd(tx, d, tg, dv.up(&be)?, s)?;
        let (tdx, tdg, tdb) = (dv.up(&dx0)?, dv.up(&dg0)?, dv.up(&db0)?);
        dv.o.ln_bwd(tx, d, tg, s, dv.up(&dy)?, tdx, tdg, tdb)?;
        for (nm, t, w) in [("y", s.y, &y), ("mean", s.mean, &m), ("rstd", s.rstd, &r), ("dx", tdx, &dx), ("dgamma", tdg, &dg), ("dbeta", tdb, &db)] {
            out.push(compare(&format!("layer_norm {rows}x{d} {nm}"), &dv.down(t)?, w, Tol::Exact));
        }
    }

    let (rows, c) = (50, 36);
    let z = randn(rows * c, 3.0, 14);
    let mut lp = vec![0.0; rows * c];
    softmax::log_softmax_fwd(&cx, &z, c, &mut lp);
    let tl = dv.up(&vec![0.0; rows * c])?;
    dv.o.lsm_fwd(dv.up(&z)?, c, tl)?;
    let glp = dv.down(tl)?;
    out.push(compare("log_softmax (ln in f64)", &glp, &lp, Tol::Rel(1e-6)));
    let (dy, dz0) = (randn(rows * c, 1.0, 15), randn(rows * c, 1.0, 16));
    let mut dz = dz0.clone();
    softmax::log_softmax_bwd(&cx, &glp, c, &dy, &mut dz);
    let tdz = dv.up(&dz0)?;
    dv.o.lsm_bwd(dv.up(&glp)?, c, dv.up(&dy)?, tdz)?;
    out.push(compare("log_softmax bwd", &dv.down(tdz)?, &dz, Tol::Exact));

    for (m, k, nn) in [(70, 48, 36), (300, 16, 40)] {
        let (xs, w, b, dy) = (randn(m * k, 1.0, 17), randn(k * nn, 0.3, 18), randn(nn, 0.3, 19), randn(m * nn, 1.0, 20));
        let mut y = vec![0.0; m * nn];
        linear::fwd(&cx, &xs, k, &w, Some(&b), &mut y);
        let (dx0, dw0, db0) = (randn(m * k, 1.0, 21), randn(k * nn, 1.0, 22), randn(nn, 1.0, 23));
        let (mut dx, mut dw, mut db) = (dx0.clone(), dw0.clone(), db0.clone());
        linear::bwd(&cx, &xs, k, &w, &dy, Some(&mut dx), &mut dw, Some(&mut db));
        let (tx, tw, ty) = (dv.up(&xs)?, dv.up(&w)?, dv.up(&vec![0.0; m * nn])?);
        dv.o.linear_fwd(tx, k, tw, dv.up(&b)?, ty, false)?;
        let (tdx, tdw, tdb) = (dv.up(&dx0)?, dv.up(&dw0)?, dv.up(&db0)?);
        dv.o.linear_bwd(tx, k, tw, dv.up(&dy)?, Some(tdx), tdw, tdb, false)?;
        let tol = gemm_tol(path);
        out.push(compare(&format!("linear {m}x{k}x{nn} y"), &dv.down(ty)?, &y, tol));
        out.push(compare(&format!("linear {m}x{k}x{nn} dx"), &dv.down(tdx)?, &dx, tol));
        out.push(compare(&format!("linear {m}x{k}x{nn} dw"), &dv.down(tdw)?, &dw, tol));
        out.push(compare(&format!("linear {m}x{k}x{nn} db"), &dv.down(tdb)?, &db, Tol::Exact));
    }

    let (rows, d) = (29, 12);
    let (a, b) = (randn(rows * d, 1.0, 24), randn(rows * d, 1.0, 25));
    let mut cat = vec![0.0; rows * 2 * d];
    unet::concat_fwd(&cx, &[&a, &b], &[d, d], &mut cat);
    let (ta, tb, tc) = (dv.up(&a)?, dv.up(&b)?, dv.up(&vec![0.0; rows * 2 * d])?);
    dv.o.cols(false, rows, d, tc, 2 * d, 0, ta, d, 0)?;
    dv.o.cols(false, rows, d, tc, 2 * d, d, tb, d, 0)?;
    out.push(compare("concat", &dv.down(tc)?, &cat, Tol::Exact));
    let dy = randn(rows * 2 * d, 1.0, 26);
    let (mut da, mut db) = (a.clone(), b.clone());
    unet::concat_bwd(&cx, &dy, &[d, d], &mut [&mut da, &mut db]);
    let tdy = dv.up(&dy)?;
    dv.o.cols(true, rows, d, ta, d, 0, tdy, 2 * d, 0)?;
    dv.o.cols(true, rows, d, tb, d, 0, tdy, 2 * d, d)?;
    out.push(compare("concat bwd", &[dv.down(ta)?, dv.down(tb)?].concat(), &[da, db].concat(), Tol::Exact));
    Ok(out)
}
