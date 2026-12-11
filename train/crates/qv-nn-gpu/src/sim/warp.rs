//! Warp-collective instructions with PTX's fragment layouts (lane l: group g = l/4, t = l%4):
//! - ldmatrix .m8n8.b16: lanes 8q..8q+7 address the rows of matrix q; lane l receives row g,
//!   columns 2t, 2t+1 (with .trans: rows 2t, 2t+1 of column g);
//! - mma.m16n8k8.row.col f32.f16.f16.f32: A regs {(g, 2t..), (g+8, 2t..)}, B reg (k 2t.., n g),
//!   C/D {(g, 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1)}. Sums run in f64 and round once to f32,
//!   which hardware does not promise: fp16 results are compared with tolerances.

use super::half::to_f32;
use super::ins::{Op, Shfl, Space};
use super::parse::{Ins, Opd, err};
use super::run::{Cx, Thread, access};
use crate::error::Result;

fn vregs(o: &Opd) -> &[u32] {
    match o {
        Opd::Vec(v) => v,
        _ => &[],
    }
}

pub fn collective(w: &mut [Thread], ins: &Ins, cx: &mut Cx) -> Result<()> {
    match ins.op {
        Op::Ldmatrix(n, trans) => ldmatrix(w, ins, cx, n as usize, trans),
        Op::Mma => {
            mma(w, ins);
            Ok(())
        }
        Op::Shfl(m) => shfl(w, ins, cx, m),
        _ => err(ins.line, "not a collective"),
    }
}

fn ldmatrix(w: &mut [Thread], ins: &Ins, cx: &mut Cx, n: usize, trans: bool) -> Result<()> {
    let dst = vregs(&ins.ops[0]).to_vec();
    if dst.len() != n {
        return err(ins.line, "ldmatrix destination count");
    }
    let rows: Vec<u64> = (0..8 * n).map(|l| w[l].val(&ins.ops[1], cx, l as u32)).collect();
    if let Some(r) = rows.iter().find(|r| *r % 16 != 0) {
        return err(ins.line, format!("ldmatrix row address {r:#x} is not 16-byte aligned"));
    }
    for (l, th) in w.iter_mut().enumerate() {
        let (g, t) = (l / 4, l % 4);
        for (q, &d) in dst.iter().enumerate() {
            let v = if trans {
                let lo = access(cx, Space::Shared, rows[q * 8 + 2 * t] + 2 * g as u64, 2, None)?;
                let hi = access(cx, Space::Shared, rows[q * 8 + 2 * t + 1] + 2 * g as u64, 2, None)?;
                lo | hi << 16
            } else {
                access(cx, Space::Shared, rows[q * 8 + g] + 4 * t as u64, 4, None)?
            };
            th.regs[d as usize] = v;
        }
    }
    Ok(())
}

fn halves(v: u64) -> (f64, f64) {
    (to_f32(v as u16) as f64, to_f32((v >> 16) as u16) as f64)
}

fn mma(w: &mut [Thread], ins: &Ins) {
    let (d, a, b, c) = (vregs(&ins.ops[0]), vregs(&ins.ops[1]), vregs(&ins.ops[2]), vregs(&ins.ops[3]));
    let mut am = [[0f64; 8]; 16];
    let mut bm = [[0f64; 8]; 8];
    let mut cm = [[0f64; 8]; 16];
    for (l, th) in w.iter().enumerate() {
        let (g, t) = (l / 4, l % 4);
        let r = |i: u32| th.regs[i as usize];
        (am[g][2 * t], am[g][2 * t + 1]) = halves(r(a[0]));
        (am[g + 8][2 * t], am[g + 8][2 * t + 1]) = halves(r(a[1]));
        (bm[2 * t][g], bm[2 * t + 1][g]) = halves(r(b[0]));
        let f = |i: u32| f32::from_bits(r(i) as u32) as f64;
        (cm[g][2 * t], cm[g][2 * t + 1]) = (f(c[0]), f(c[1]));
        (cm[g + 8][2 * t], cm[g + 8][2 * t + 1]) = (f(c[2]), f(c[3]));
    }
    let out = |i: usize, j: usize| (0..8).fold(cm[i][j], |s, k| s + am[i][k] * bm[k][j]) as f32;
    for (l, th) in w.iter_mut().enumerate() {
        let (g, t) = (l / 4, l % 4);
        let vals = [out(g, 2 * t), out(g, 2 * t + 1), out(g + 8, 2 * t), out(g + 8, 2 * t + 1)];
        for (&r, v) in d.iter().zip(vals) {
            th.regs[r as usize] = v.to_bits() as u64;
        }
    }
}

/// PTX's shfl.sync: c packs the clamp (bits 0-4) and segment mask (bits 8-12); an out-of-range
/// source lane reads the lane's own value. The member mask must be full.
fn shfl(w: &mut [Thread], ins: &Ins, cx: &mut Cx, m: Shfl) -> Result<()> {
    let v: Vec<[u64; 4]> = (0..32).map(|l| std::array::from_fn(|i| w[l].val(&ins.ops[i + 1], cx, l as u32))).collect();
    if v.iter().any(|x| x[3] & 0xFFFF_FFFF != 0xFFFF_FFFF) {
        return err(ins.line, "shfl.sync needs a full member mask");
    }
    for (l, th) in w.iter_mut().enumerate() {
        let (b, c) = (v[l][1] as usize & 31, v[l][2] as usize);
        let seg = (c >> 8) & 31;
        let (min, max) = (l & seg, (l & seg) | (c & 31 & !seg));
        let (j, ok) = match m {
            Shfl::Up => (l.wrapping_sub(b), l >= b && l - b >= min),
            Shfl::Down => (l + b, l + b <= max),
            Shfl::Bfly => (l ^ b, (l ^ b) <= max),
            Shfl::Idx => (min | (b & !seg), (min | (b & !seg)) <= max),
        };
        let src = if ok { j } else { l };
        if let Opd::Reg(r) = ins.ops[0] {
            th.regs[r as usize] = v[src][0] & 0xFFFF_FFFF;
        }
    }
    Ok(())
}
