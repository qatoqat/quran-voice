//! Log-softmax, one thread per row in qv-nn's `ops::softmax` order (8-lane sum; ln in f64).

use super::grid::{NEG_INF, at, item, lanes, range_n};
use super::math::{self, add, ld, mul, st, sub};
use super::norm::ROW_BLOCK;
use crate::ptx::args::PTy;
use crate::ptx::build::{Class, Kb, Kernel};

/// (rows, z, y, c): y = z − max − ln Σ exp(z − max).
pub(super) fn lsm_fwd() -> Kernel {
    let mut b = Kb::new("lsm_fwd", ROW_BLOCK);
    let rows = b.param(PTy::U32);
    let (z, y) = (b.ptr(), b.ptr());
    let c = b.param(PTy::U32);
    let (r, end) = item(&mut b, rows);
    let m = b.op1("mov.f32", Class::F, NEG_INF);
    range_n(&mut b, 0, c, 4, |b, j| {
        let p = at(b, z, r, c, j);
        let v = ld(b, p);
        b.to2("max.f32", m, m, v);
    });
    range_n(&mut b, 0, c, 4, |b, j| {
        let p = at(b, z, r, c, j);
        let v = ld(b, p);
        let v = sub(b, v, m);
        let e = math::exp32(b, v);
        let q = at(b, y, r, c, j);
        st(b, q, e);
    });
    let s = lanes(&mut b, c, &mut |b, j, l| {
        let q = at(b, y, r, c, j);
        let v = ld(b, q);
        add(b, l, v)
    });
    let lse = math::ln32(&mut b, s);
    range_n(&mut b, 0, c, 4, |b, j| {
        let p = at(b, z, r, c, j);
        let v = ld(b, p);
        let v = sub(b, v, m);
        let v = sub(b, v, lse);
        let q = at(b, y, r, c, j);
        st(b, q, v);
    });
    b.place(end);
    b.finish()
}

/// (rows, y, dy, dz, c): dz += dy − exp(y)·Σdy.
pub(super) fn lsm_bwd() -> Kernel {
    let mut b = Kb::new("lsm_bwd", ROW_BLOCK);
    let rows = b.param(PTy::U32);
    let (y, dy, dz) = (b.ptr(), b.ptr(), b.ptr());
    let c = b.param(PTy::U32);
    let (r, end) = item(&mut b, rows);
    let s = lanes(&mut b, c, &mut |b, j, l| {
        let p = at(b, dy, r, c, j);
        let v = ld(b, p);
        add(b, l, v)
    });
    range_n(&mut b, 0, c, 4, |b, j| {
        let (py, pdy, pdz) = (at(b, y, r, c, j), at(b, dy, r, c, j), at(b, dz, r, c, j));
        let (yv, g, o) = (ld(b, py), ld(b, pdy), ld(b, pdz));
        let e = math::exp32(b, yv);
        let t = mul(b, e, s);
        let t = sub(b, g, t);
        let o = add(b, o, t);
        st(b, pdz, o);
    });
    b.place(end);
    b.finish()
}

