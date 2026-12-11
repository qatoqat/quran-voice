//! A banded model frame by frame (t = 1), as a listener runs it: one front-end row per 40 ms frame
//! from the last 7 fbank rows, one row through each 40 ms block, a pooled row through the 80 ms
//! blocks every second frame, and the lookahead block's query R frames behind its newest key. Keys,
//! values and conv inputs live in rings of the band's length; weights are packed once for the m = 1
//! GEMV. Each op keeps the whole forward's arithmetic order, so frames keep its bits.

use super::frontend::{self, FrontS};
use super::layout::{Ffn, Lin, Ln};
use super::sub::NormS;
use super::{MaskCfg, Net};
use crate::gemm::{Mat, MatMut, PackedB};
use crate::ops::attn::Mask;
use crate::ops::par::{add, axpy, sum};
use crate::ops::rope::Rope;
use crate::ops::softmax::log_softmax_fwd;
use crate::ops::unet::Up;
use crate::ops::{Cx, Seg, act};
use crate::real::Real;

/// Rows `r` of a stream, the last `cap` kept.
struct Ring {
    cap: usize,
    w: usize,
    data: Vec<f32>,
}

impl Ring {
    fn new(cap: usize, w: usize) -> Ring {
        Ring { cap, w, data: vec![0.0; cap * w] }
    }
    fn row(&self, r: usize) -> &[f32] {
        &self.data[(r % self.cap) * self.w..][..self.w]
    }
    fn put(&mut self, r: usize, x: &[f32]) {
        let (cap, w) = (self.cap, self.w);
        self.data[(r % cap) * w..][..w].copy_from_slice(x);
    }
}

/// One block's past: rotated keys, values, the conv's GLU rows, and the rows (after ½·FFN) and
/// rotated queries still waiting for their lookahead keys.
struct Past {
    mask: (usize, usize),
    k: Ring,
    v: Ring,
    g: Ring,
    x1: Ring,
    q: Ring,
}

pub struct Stream<'a> {
    net: &'a Net,
    p: &'a [f32],
    cx: Cx<'a>,
    /// Per block its 8 linears packed (ff1 w1 w2, qkv, out, pw1, pw2, ff2 w1 w2); then merge, head.
    packs: Vec<[PackedB; 8]>,
    merge: PackedB,
    head: PackedB,
    rope: Rope<f32>,
    past: Vec<Past>,
    fbank: Ring,
    rows: usize,
    /// Frames through the merge, and frames out.
    t: usize,
    out: usize,
    prev: Vec<f32>,
    inner: Vec<f32>,
    front: FrontS<f32>,
}

fn pack(l: &Lin, p: &[f32]) -> PackedB {
    PackedB::new(Mat::n(&p[l.w.clone()], l.n), l.k, l.n)
}

impl<'a> Stream<'a> {
    /// `frames`: the 40 ms positions RoPE's table holds; a later one has its angles made as it comes (the same bits),
    /// so a stream may run on for good.
    pub fn new(net: &'a Net, p: &'a [f32], cx: Cx<'a>, frames: usize) -> Stream<'a> {
        let c = &net.cfg;
        let MaskCfg::Band { .. } = c.mask else { panic!("a stream needs the banded mask, not {:?}", c.mask) };
        assert_eq!(c.up, Up::Shifted, "a stream needs the causal U-Net");
        let packs = net.np.blocks.iter().map(|b| [&b.ff1.w1, &b.ff1.w2, &b.qkv, &b.out, &b.pw1, &b.pw2, &b.ff2.w1, &b.ff2.w2].map(|l| pack(l, p))).collect();
        let dh = c.d / c.heads;
        let n = frames.max(1).next_multiple_of(256);
        let rope = if c.rope_f32 { Rope::burn(dh, n) } else { Rope::new(dh, n) };
        let past = (0..c.blocks())
            .map(|i| {
                let Mask::Band { left, right } = c.mask.for_block(i, (c.n_outer..c.n_outer + c.n_inner).contains(&i)) else { unreachable!() };
                let span = left + right + 1;
                Past { mask: (left, right), k: Ring::new(span, c.d), v: Ring::new(span, c.d), g: Ring::new(c.kernel, c.d), x1: Ring::new(right + 1, c.d), q: Ring::new(right + 1, c.d) }
            })
            .collect();
        let (merge, head) = (pack(&net.np.merge, p), pack(&net.np.head, p));
        let (fbank, d) = (Ring::new(7, c.n_mels), c.d);
        Stream { net, p, cx, packs, merge, head, rope, past, fbank, rows: 0, t: 0, out: 0, prev: vec![0.0; d], inner: vec![0.0; d], front: FrontS::default() }
    }

    fn lin(&self, pk: &PackedB, l: &Lin, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; l.n];
        self.cx.gemm.gemm_packed(1, Mat::n(x, l.k), pk, MatMut { data: &mut y, ld: l.n }, false);
        add(&self.p[l.b.clone()], &mut y);
        y
    }

    fn norm(&self, n: &Ln, x: &[f32]) -> Vec<f32> {
        let mut s = NormS::default();
        n.fwd(&self.cx, self.p, x, &mut s);
        s.y.into_vec()
    }

    /// x + ½·FFN(x).
    fn ffn(&self, f: &Ffn, pk: &[PackedB], x: &[f32]) -> Vec<f32> {
        let h = self.norm(&f.norm, x);
        let h = self.lin(&pk[0], &f.w1, &h);
        let mut s = vec![0.0; h.len()];
        act::silu_fwd(&self.cx, &h, &mut s);
        let y = self.lin(&pk[1], &f.w2, &s);
        let k = 0.5f32;
        x.iter().zip(&y).map(|(&x, &y)| x + y * k).collect()
    }

    /// Block `i`'s new row `pos`: its ½·FFN, its rotated key, value and query.
    fn take(&mut self, i: usize, x: &[f32], pos: usize) {
        let net = self.net;
        let (b, pk) = (&net.np.blocks[i], &self.packs[i]);
        let (d, dh) = (net.cfg.d, net.cfg.d / net.cfg.heads);
        let x1 = self.ffn(&b.ff1, &pk[0..2], x);
        let a = self.norm(&b.attn_norm, &x1);
        let qkv = self.lin(&pk[2], &b.qkv, &a);
        let (mut q, mut k) = (vec![0.0; d], vec![0.0; d]);
        let far = (pos >= self.rope.max_pos()).then(|| Rope::one(dh, pos, net.cfg.rope_f32));
        let (rope, at) = far.as_ref().map_or((&self.rope, pos), |r| (r, 0));
        for h in 0..net.cfg.heads {
            rope.apply(at, &qkv[h * dh..][..dh], &mut q[h * dh..][..dh], false);
            rope.apply(at, &qkv[d + h * dh..][..dh], &mut k[h * dh..][..dh], false);
        }
        let ps = &mut self.past[i];
        ps.k.put(pos, &k);
        ps.v.put(pos, &qkv[2 * d..]);
        ps.x1.put(pos, &x1);
        ps.q.put(pos, &q);
    }

    /// Block `i`'s output at row `pos`, its keys up to `last`.
    fn finish(&mut self, i: usize, pos: usize, last: usize) -> Vec<f32> {
        let net = self.net;
        let (b, pk) = (&net.np.blocks[i], &self.packs[i]);
        let (d, heads) = (net.cfg.d, net.cfg.heads);
        let dh = d / heads;
        let ps = &self.past[i];
        let (lo, hi) = (pos.saturating_sub(ps.mask.0), last.min(pos + ps.mask.1) + 1);
        let (q, x1) = (ps.q.row(pos).to_vec(), ps.x1.row(pos).to_vec());
        let (mut ctx, mut p) = (vec![0.0f32; d], vec![0.0f32; hi - lo]);
        let sq = (dh as f64).sqrt() as f32;
        for h in 0..heads {
            for (s, j) in p.iter_mut().zip(lo..hi) {
                *s = q[h * dh..][..dh].iter().zip(&ps.k.row(j)[h * dh..][..dh]).fold(0.0, |s, (&a, &k)| a.fma(k, s));
            }
            let max = p.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v / sq));
            p.iter_mut().for_each(|v| *v = Real::exp(*v / sq - max));
            let inv = 1.0 / sum(&p);
            p.iter_mut().for_each(|v| *v *= inv);
            for (&pj, j) in p.iter().zip(lo..hi) {
                axpy(pj, &ps.v.row(j)[h * dh..][..dh], &mut ctx[h * dh..][..dh]);
            }
        }
        let y = self.lin(&pk[3], &b.out, &ctx);
        let x2: Vec<f32> = x1.iter().zip(&y).map(|(&x, &y)| x + y * 1.0).collect();
        let c = self.norm(&b.conv_norm, &x2);
        let u = self.lin(&pk[4], &b.pw1, &c);
        let mut g = vec![0.0; d];
        act::glu_fwd(&self.cx, &u, d, &mut g);
        self.past[i].g.put(pos, &g);
        let k = net.cfg.kernel;
        let w = &self.p[b.dw.w.clone()];
        let mut conv = vec![0.0f32; d];
        for j in 0..k {
            let Some(src) = (pos + j).checked_sub(k - 1) else { continue };
            let x = self.past[i].g.row(src);
            for ((y, ch), &x) in conv.iter_mut().zip(0..d).zip(x) {
                *y = w[ch * k + j].fma(x, *y);
            }
        }
        add(&self.p[b.dw.b.clone()], &mut conv);
        let n = self.norm(&b.dw_norm, &conv);
        let mut s = vec![0.0; d];
        act::silu_fwd(&self.cx, &n, &mut s);
        let y = self.lin(&pk[5], &b.pw2, &s);
        let x3: Vec<f32> = x2.iter().zip(&y).map(|(&x, &y)| x + y * 1.0).collect();
        let x4 = self.ffn(&b.ff2, &pk[6..8], &x3);
        self.norm(&b.final_norm, &x4)
    }

    /// A causal block's row.
    fn row(&mut self, i: usize, x: &[f32], pos: usize) -> Vec<f32> {
        self.take(i, x, pos);
        self.finish(i, pos, pos)
    }

    /// Blocks after the lookahead one and the head over row `pos`, whose keys run to `last`.
    fn emit(&mut self, pos: usize, last: usize) -> Vec<f32> {
        let c = self.net.cfg;
        let at = c.n_outer + c.n_inner;
        let mut x = self.finish(at, pos, last);
        for i in at + 1..c.blocks() {
            x = self.row(i, &x, pos);
        }
        let z = self.lin(&self.head, &self.net.np.head, &x);
        let mut lp = vec![0.0; z.len()];
        log_softmax_fwd(&self.cx, &z, c.classes, &mut lp);
        self.out += 1;
        lp
    }

    /// Takes one normalized fbank row; returns the log-prob rows it releases (at most one).
    pub fn push(&mut self, fbank: &[f32]) -> Vec<Vec<f32>> {
        self.fbank.put(self.rows, fbank);
        self.rows += 1;
        if self.rows < 7 || !(self.rows - 7).is_multiple_of(4) {
            return vec![];
        }
        let c = self.net.cfg;
        let (t, d, m) = (self.t, c.d, c.n_mels);
        let x: Vec<f32> = (self.rows - 7..self.rows).flat_map(|r| self.fbank.row(r).to_vec()).collect();
        frontend::fwd(&self.cx, &c, &self.net.np, self.p, &x, &[Seg { start: 0, len: x.len() / m }], &mut self.front);
        let mut y = self.front.n.y[..d].to_vec();
        for i in 0..c.n_outer {
            y = self.row(i, &y, t);
        }
        if t % 2 == 1 {
            let mut z: Vec<f32> = self.prev.iter().zip(&y).map(|(&a, &b)| (a + b) * 0.5).collect();
            for i in c.n_outer..c.n_outer + c.n_inner {
                z = self.row(i, &z, t / 2);
            }
            self.inner = z;
        }
        let up = if t == 0 { vec![0.0; d] } else { self.inner.clone() };
        let cat: Vec<f32> = y.iter().chain(&up).copied().collect();
        let merged = self.lin(&self.merge, &self.net.np.merge, &cat);
        self.prev = y;
        self.take(c.n_outer + c.n_inner, &merged, t);
        self.t += 1;
        let r = self.past[c.n_outer + c.n_inner].mask.1;
        if t >= r { vec![self.emit(t - r, t)] } else { vec![] }
    }

    /// The frames still waiting for lookahead the audio's end will not bring.
    pub fn finish_all(&mut self) -> Vec<Vec<f32>> {
        let last = self.t.saturating_sub(1);
        (self.out..self.t).map(|f| self.emit(f, last)).collect()
    }
}
