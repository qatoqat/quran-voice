//! Attention launchers and the RoPE tables on the device.

use super::{Ops, cover, f, u};
use crate::dev::{Store, T};
use crate::error::{Result, invalid};
use crate::kern::{DHS, attn::BLOCK, attn8};
use crate::op::DSegs;
use crate::ptx::args::Arg;
use qv_nn::ops::attn::Mask;
use qv_nn::ops::rope::Rope;

/// cos and sin of every (position, pair), exactly qv-nn's table (`burn` picks `Rope::burn`).
pub struct RopeT {
    pub cos: T,
    pub sin: T,
    pub max_pos: usize,
    pub half: usize,
}

impl RopeT {
    pub fn new(st: &Store, dh: usize, max_pos: usize, burn: bool) -> Result<RopeT> {
        let rope: Rope<f32> = if burn { Rope::burn(dh, max_pos) } else { Rope::new(dh, max_pos) };
        let half = dh / 2;
        let x: Vec<f32> = (0..dh).map(|i| if i < half { 1.0 } else { 0.0 }).collect();
        let (mut cos, mut sin, mut y) = (Vec::with_capacity(max_pos * half), Vec::with_capacity(max_pos * half), vec![0f32; dh]);
        for p in 0..max_pos {
            // (1, 0) rotates to (cos θ, sin θ) with no rounding.
            rope.apply(p, &x, &mut y, false);
            cos.extend_from_slice(&y[..half]);
            sin.extend_from_slice(&y[half..]);
        }
        Ok(RopeT { cos: st.put("rope.cos", &cos)?, sin: st.put("rope.sin", &sin)?, max_pos, half })
    }
}

/// What the attention backward needs: rotated q and k, and the probabilities in `span` slots.
#[derive(Clone, Copy, Debug)]
pub struct AttnT {
    pub q: T,
    pub k: T,
    pub p: T,
    pub span: usize,
}

fn mask_args(m: Mask) -> [Arg; 3] {
    let c = |v: usize| u(v.min(1 << 30));
    match m {
        Mask::Band { left, right } => [u(0), c(left), c(right)],
        Mask::Chunk { size, left } => [u(1), c(size), c(left)],
    }
}

impl Ops<'_> {
    fn attn_check(&self, d: usize, heads: usize, sg: &DSegs, rope: &RopeT) -> Result<usize> {
        let dh = d / heads;
        if !DHS.contains(&dh) || !d.is_multiple_of(4) || !dh.is_multiple_of(4) {
            return invalid(format!("attention kernels exist for head widths {DHS:?} (multiples of 4), not d {d} / {heads} heads"));
        }
        if rope.half * 2 != dh || rope.max_pos < sg.max_len() {
            return invalid(format!("rope table of {} positions for segments up to {}", rope.max_pos, sg.max_len()));
        }
        Ok(dh)
    }

    /// `qkv` rows×3d → `out` rows×d; fills `s`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_fwd(&self, qkv: T, d: usize, heads: usize, mask: Mask, sg: &DSegs, rope: &RopeT, out: T, s: AttnT) -> Result<()> {
        let dh = self.attn_check(d, heads, sg, rope)?;
        let rows = sg.rows;
        if rows == 0 {
            return Ok(());
        }
        let n = rows * d / 2;
        let args = [u(n), qkv.arg(), s.q.arg(), s.k.arg(), sg.start.arg(), rope.cos.arg(), rope.sin.arg(), u(d), u(dh / 2)];
        self.launch("rope_rot", cover(n, 256), &args)?;
        let n = rows * heads;
        let mut args = vec![u(n), qkv.arg(), s.q.arg(), s.k.arg(), sg.start.arg(), sg.len.arg(), s.p.arg(), out.arg(), u(d), u(heads), u(s.span)];
        args.extend(mask_args(mask));
        args.push(f((dh as f64).sqrt() as f32));
        if s.span <= attn8::SPAN_MAX {
            return self.launch(&format!("attn8_fwd_{dh}"), cover(8 * n, attn8::BLOCK), &args);
        }
        self.launch(&format!("attn_fwd_{dh}"), cover(n, BLOCK), &args)
    }

    /// Adds dL/d(qkv) given dL/d(out).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_bwd(&self, qkv: T, d: usize, heads: usize, mask: Mask, sg: &DSegs, rope: &RopeT, s: AttnT, dout: T, dqkv: T) -> Result<()> {
        self.attn_bwd_to(qkv, d, heads, mask, sg, rope, s, dout, dqkv, true)
    }

    /// `attn_bwd` with dqkv added into (`acc`) or written as into zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_bwd_to(&self, qkv: T, d: usize, heads: usize, mask: Mask, sg: &DSegs, rope: &RopeT, s: AttnT, dout: T, dqkv: T, acc: bool) -> Result<()> {
        let dh = self.attn_check(d, heads, sg, rope)?;
        let n = sg.rows * heads;
        if n == 0 {
            return Ok(());
        }
        let ds = self.scratch.get("attn.ds", n * s.span)?;
        let common = |b: &mut Vec<Arg>| {
            b.extend([u(d), u(heads), u(s.span)]);
            b.extend(mask_args(mask));
        };
        let mut a = vec![u(n), qkv.arg(), s.k.arg(), dout.arg(), sg.start.arg(), sg.len.arg(), s.p.arg(), ds.arg(), dqkv.arg(), rope.cos.arg(), rope.sin.arg()];
        common(&mut a);
        a.extend([f((dh as f64).sqrt() as f32), u(acc as usize)]);
        if s.span <= attn8::SPAN_MAX {
            self.launch(&format!("attn8_dq_{dh}"), cover(8 * n, attn8::BLOCK), &a)?;
        } else {
            self.launch(&format!("attn_dq_{dh}"), cover(n, BLOCK), &a)?;
        }
        let mut a = vec![u(n), s.q.arg(), dout.arg(), sg.start.arg(), sg.len.arg(), s.p.arg(), ds.arg(), dqkv.arg(), rope.cos.arg(), rope.sin.arg()];
        common(&mut a);
        a.push(u(acc as usize));
        self.launch(&format!("attn8_dkv_{dh}"), cover(8 * n, attn8::BLOCK), &a)
    }
}
