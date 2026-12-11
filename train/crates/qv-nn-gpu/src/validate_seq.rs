//! Ops along time on the device against qv-nn: the depthwise conv, the frontend convs, attention
//! under every mask kind, and the U-Net's pooling and upsampling, over ragged packed segments.

use crate::error::Result;
use crate::exec::Exec;
use crate::gemm::Path;
use crate::op::{AttnT, Conv, DSegs, RopeT, Unet};
use crate::validate_ops::{Dev, Report, Tol, compare, gemm_tol, randn};
use qv_nn::Cx;
use qv_nn::ops::attn::{Attn, Mask, Saved};
use qv_nn::ops::conv2d::Conv2d;
use qv_nn::ops::rope::Rope;
use qv_nn::ops::unet::{self, Up, pooled};
use qv_nn::ops::{dwconv, packed, total};

pub fn sequence(e: &dyn Exec, path: Path) -> Result<Vec<Report>> {
    let (cx, dv, mut out) = (Cx::serial(), Dev::new(e, path), vec![]);
    let segs = packed(&[20, 3, 17, 1]);
    let rows = total(&segs);

    let (c, k) = (6, 15);
    let long = packed(&[300, 1, 290]);
    for segs in [&segs, &long] {
        let rows = total(segs);
        let sg = DSegs::new(&dv.st, "s", segs)?;
        let (x, w, b, dy) = (randn(rows * c, 1.0, 31), randn(c * k, 0.4, 32), randn(c, 0.4, 33), randn(rows * c, 1.0, 34));
        let mut y = vec![0.0; rows * c];
        dwconv::fwd(&cx, &x, c, segs, &w, &b, &mut y);
        let (dx0, dw0, db0) = (randn(rows * c, 1.0, 35), randn(c * k, 1.0, 36), randn(c, 1.0, 37));
        let (mut dx, mut dw, mut db) = (dx0.clone(), dw0.clone(), db0.clone());
        dwconv::bwd(&cx, &x, c, segs, &w, &dy, &mut dx, &mut dw, &mut db);
        let (tx, tw, ty) = (dv.up(&x)?, dv.up(&w)?, dv.up(&y)?);
        dv.o.dw_fwd(tx, c, &sg, tw, dv.up(&b)?, ty)?;
        let (tdx, tdw, tdb) = (dv.up(&dx0)?, dv.up(&dw0)?, dv.up(&db0)?);
        dv.o.dw_bwd(tx, c, &sg, tw, dv.up(&dy)?, tdx, tdw, tdb)?;
        for (n, t, want) in [("y", ty, &y), ("dx", tdx, &dx), ("dw", tdw, &dw), ("db", tdb, &db)] {
            out.push(compare(&format!("dwconv {rows} rows {n}"), &dv.down(t)?, want, Tol::Exact));
        }
    }

    let fsegs = packed(&[9, 20, 4]);
    for (cin, cout, f_in) in [(1, 4, 16), (4, 4, 7)] {
        let kc = Conv2d::new(cin, cout, f_in);
        let (ri, ro) = (total(&fsegs), total(&Conv2d::out_segs(&fsegs)));
        let (x, w, b) = (randn(ri * f_in * cin, 1.0, 41), randn(cout * cin * 9, 0.3, 42), randn(cout, 0.3, 43));
        let no = ro * kc.f_out() * cout;
        let mut y = vec![0.0; no];
        kc.fwd(&cx, &x, &fsegs, &w, &b, &mut y);
        let dy = randn(no, 1.0, 44);
        let (dx0, dw0, db0) = (randn(x.len(), 1.0, 45), randn(w.len(), 1.0, 46), randn(cout, 1.0, 47));
        let (mut dx, mut dw, mut db) = (dx0.clone(), dw0.clone(), db0.clone());
        kc.bwd(&cx, &x, &fsegs, &w, &dy, Some(&mut dx), &mut dw, &mut db);
        let cv = Conv::new(&dv.st, "k", cin, cout, f_in, &fsegs)?;
        let (tx, tw, ty) = (dv.up(&x)?, dv.up(&w)?, dv.up(&vec![0.0; no])?);
        dv.o.conv_fwd(&cv, tx, tw, dv.up(&b)?, ty)?;
        let (tdx, tdw, tdb) = (dv.up(&dx0)?, dv.up(&dw0)?, dv.up(&db0)?);
        dv.o.conv_bwd(&cv, tx, tw, dv.up(&dy)?, Some(tdx), tdw, tdb)?;
        let tol = gemm_tol(path);
        for (n, t, want, tl) in [("y", ty, &y, tol), ("dx", tdx, &dx, tol), ("dw", tdw, &dw, tol), ("db", tdb, &db, Tol::Exact)] {
            out.push(compare(&format!("conv2d {cin}->{cout} f{f_in} {n}"), &dv.down(t)?, want, tl));
        }
    }

    let long = packed(&[150, 7, 90]);
    // Band{64,31} is the teacher's wide:64:31 (span 96 = attn8's SPAN_MAX), at dh 48 and dh 8.
    let cases: [(usize, usize, &[_], &[Mask]); 3] = [
        (16, 2, &segs, &[Mask::Chunk { size: 4, left: 1 }, Mask::Chunk { size: 4, left: 1 << 40 }, Mask::Band { left: 5, right: 2 }, Mask::FULL, Mask::Band { left: 3, right: 0 }]),
        (96, 2, &long, &[Mask::Chunk { size: 8, left: 8 }, Mask::Band { left: 64, right: 1 }, Mask::FULL, Mask::Band { left: 64, right: 31 }, Mask::Band { left: 32, right: 15 }]),
        (16, 2, &long, &[Mask::Band { left: 64, right: 31 }, Mask::Band { left: 32, right: 15 }]),
    ];
    for (d, heads, segs, masks) in cases {
        let rows = total(segs);
        let sg = DSegs::new(&dv.st, "a", segs)?;
        let dh = d / heads;
        let rope = Rope::<f32>::burn(dh, 160);
        let rt = RopeT::new(&dv.st, dh, 160, true)?;
        for &mask in masks {
            let at = Attn { d, heads, mask };
            let (qkv, dout) = (randn(rows * 3 * d, 1.0, 51), randn(rows * d, 1.0, 52));
            let (mut o, mut s) = (vec![0.0; rows * d], Saved::default());
            at.fwd(&cx, &qkv, segs, &rope, &mut o, &mut s);
            let dq0 = randn(rows * 3 * d, 1.0, 53);
            let mut dq = dq0.clone();
            at.bwd(&cx, &qkv, segs, &rope, &s, &dout, &mut dq);
            let span = s.span;
            let ts = AttnT { q: dv.up(&vec![0.0; rows * d])?, k: dv.up(&vec![0.0; rows * d])?, p: dv.up(&vec![0.0; rows * heads * span])?, span };
            let (tq, to) = (dv.up(&qkv)?, dv.up(&vec![0.0; rows * d])?);
            dv.o.attn_fwd(tq, d, heads, mask, &sg, &rt, to, ts)?;
            let tdq = dv.up(&dq0)?;
            dv.o.attn_bwd(tq, d, heads, mask, &sg, &rt, ts, dv.up(&dout)?, tdq)?;
            for (n, t, want) in [("out", to, &o), ("q", ts.q, &s.q), ("k", ts.k, &s.k), ("p", ts.p, &s.p), ("dqkv", tdq, &dq)] {
                out.push(compare(&format!("attention dh {dh} {rows} rows {mask:?} {n}"), &dv.down(t)?, want, Tol::Exact));
            }
        }
    }

    let d = 5;
    let ps = pooled(&segs);
    let r2 = total(&ps);
    for mode in [Up::Aligned, Up::Shifted] {
        let un = Unet::new(&dv.st, &segs, mode)?;
        let (x, xp) = (randn(rows * d, 1.0, 61), randn(r2 * d, 1.0, 62));
        let (mut p, mut u) = (vec![0.0; r2 * d], vec![0.0; rows * d]);
        unet::pool2_fwd(&cx, &x, d, &segs, &mut p);
        unet::up2_fwd(&cx, &xp, d, &segs, mode, &mut u);
        let (mut dx, mut dxp) = (randn(rows * d, 1.0, 63), randn(r2 * d, 1.0, 64));
        let (tdx, tdxp) = (dv.up(&dx)?, dv.up(&dxp)?);
        let (dyp, dy) = (randn(r2 * d, 1.0, 65), randn(rows * d, 1.0, 66));
        unet::pool2_bwd(&cx, &dyp, d, &segs, &mut dx);
        unet::up2_bwd(&cx, &dy, d, &segs, mode, &mut dxp);
        let (tp, tu) = (dv.up(&vec![0.0; r2 * d])?, dv.up(&vec![0.0; rows * d])?);
        dv.o.pool2_fwd(&un, dv.up(&x)?, d, tp)?;
        dv.o.up2_fwd(&un, dv.up(&xp)?, d, tu)?;
        dv.o.pool2_bwd(&un, dv.up(&dyp)?, d, tdx)?;
        dv.o.up2_bwd(&un, dv.up(&dy)?, d, tdxp)?;
        for (n, t, want) in [("pool2", tp, &p), ("up2", tu, &u), ("pool2 bwd", tdx, &dx), ("up2 bwd", tdxp, &dxp)] {
            out.push(compare(&format!("{n} {mode:?}"), &dv.down(t)?, want, Tol::Exact));
        }
    }
    Ok(out)
}
