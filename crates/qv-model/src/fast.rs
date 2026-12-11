//! `Model::forward_stream` op for op on weights packed once by `Model::fast`. Burn's per-op dispatch
//! and allocation dominate its runtime on 8- and 4-row chunks; here the time is one pass of the
//! weights through a packed matmul, and a warm stream allocates only its output. Every sum runs in
//! the order Burn's kernels use (gemm's k blocks and kernels, flex's lanes), because this model
//! amplifies an ulp of difference anywhere to ~1e-4 in the log-probs. On x86-64 that holds for
//! chunk ≥ 8 (t ≥ 4 rows at both frame rates) with at most 512 cached keys: the log-probs are
//! Burn's bit for bit but for an ulp in about 1% of them. Smaller chunks take other routes in Burn
//! (gemm's small-matrix blocks, gemv, flex's SIMD sigmoid) and agree within about 1e-4.

use crate::kernels::{Isa, MR, Norm, Packed, dot, fma, gelu, log_softmax, sigmoid, sigmoid_libm, softmax};
use crate::{ConformerBlock, Model};
use burn::module::Param;
use burn::nn::conv::Conv2d;
use burn::nn::{LayerNorm, Linear, PaddingConfig1d, PaddingConfig2d};
use burn::prelude::*;

/// The model's weights in the fast pass's layouts: about 42.5 MB for v5, a second copy of the
/// weights, so callers can drop the Burn model afterwards.
pub struct FastModel {
    isa: Isa,
    conv1: Packed,
    conv2: Packed,
    proj: Packed,
    in_norm: Norm,
    pre: Vec<Block>,
    inner: Vec<Block>,
    post: Vec<Block>,
    merge: Packed,
    head: Packed,
    channels: usize,
    d: usize,
    heads: usize,
    kernel: usize,
    inv_freq: Vec<f32>,
}

impl FastModel {
    pub fn isa(&self) -> Isa {
        self.isa
    }
}

struct Block {
    ff1: Ffn,
    attn_norm: Norm,
    qkv: Packed,
    out: Packed,
    conv_norm: Norm,
    pw1: Packed,
    /// Depthwise taps as [kernel][d], tap-major, so each tap is one contiguous row.
    dw: Vec<f32>,
    dw_b: Vec<f32>,
    dw_norm: Norm,
    pw2: Packed,
    ff2: Ffn,
    final_norm: Norm,
}

struct Ffn {
    norm: Norm,
    w1: Packed,
    w2: Packed,
}

/// `StreamState`'s contents as plain rows, and the steps' working memory.
pub struct FastStream {
    pre: Vec<Cache>,
    inner: Vec<Cache>,
    post: Vec<Cache>,
    pos: usize,
    left: usize,
    scratch: Scratch,
}

impl FastStream {
    /// `left`: chunks of left context, as in `StreamState::new`.
    pub fn new(left: usize) -> Self {
        Self { pre: vec![], inner: vec![], post: vec![], pos: 0, left, scratch: Scratch::default() }
    }
}

/// One block's stream cache: rotated keys as rows of d (heads interleaved, oldest first) and as
/// columns (`kt`: d rows of a ring of `cap` slots, key j in slot (head + j) % cap), values as rows
/// of d, and the last kernel−1 depthwise inputs. Keys enter `kt` as they arrive, so no step
/// transposes the cache, and the ring keeps each row's keys in one dense run.
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
    kt: Vec<f32>,
    cap: usize,
    head: usize,
    conv: Vec<f32>,
}

impl Cache {
    /// The conv tail starts as zero rows, like Burn's `Tensor::zeros` tail.
    fn new(kernel: usize, d: usize) -> Self {
        Self { k: vec![], v: vec![], kt: vec![], cap: 0, head: 0, conv: vec![0.0; (kernel - 1) * d] }
    }

    /// Appends the keys and values of `qkv`'s rows, [q | k | v] each; `keep` sizes the ring.
    fn push(&mut self, qkv: &[f32], d: usize, keep: usize) {
        let (n, t) = (self.k.len() / d, qkv.len() / (3 * d));
        if n + t > self.cap {
            // Sized once for a full window; a later step with more rows grows it.
            let cap = (keep + t).max(n + t);
            let mut kt = vec![0.0; d * cap];
            for (dst, src) in kt.chunks_exact_mut(cap).zip(self.kt.chunks_exact(self.cap.max(1))) {
                for (j, o) in dst[..n].iter_mut().enumerate() {
                    *o = src[(self.head + j) % self.cap];
                }
            }
            (self.kt, self.cap, self.head) = (kt, cap, 0);
        }
        for (r, row) in qkv.chunks_exact(3 * d).enumerate() {
            let (k, v) = (&row[d..2 * d], &row[2 * d..]);
            self.k.extend_from_slice(k);
            self.v.extend_from_slice(v);
            let slot = (self.head + n + r) % self.cap;
            for (s, &x) in self.kt[slot..].iter_mut().step_by(self.cap).zip(k) {
                *s = x;
            }
        }
    }

    /// Keeps the newest `keep` keys.
    fn trim(&mut self, d: usize, keep: usize) {
        let from = (self.k.len() / d).saturating_sub(keep);
        self.k.drain(..from * d);
        self.v.drain(..from * d);
        self.head = (self.head + from) % self.cap;
    }

    /// Scores of query head `q` (key dimensions `col..col + q.len()`) against every cached key: one
    /// FMA chain over the head width per score, run for all keys at once.
    fn scores(&self, q: &[f32], col: usize, p: &mut [f32]) {
        // The ring's keys in order: slots from head to the row's end, then from 0.
        let (to_end, wrapped) = p.split_at_mut(p.len().min(self.cap - self.head));
        to_end.fill(0.0);
        wrapped.fill(0.0);
        for (&qi, row) in q.iter().zip(self.kt[col * self.cap..].chunks_exact(self.cap)) {
            for (s, &k) in to_end.iter_mut().zip(&row[self.head..]) {
                *s = fma(qi, k, *s);
            }
            for (s, &k) in wrapped.iter_mut().zip(row) {
                *s = fma(qi, k, *s);
            }
        }
    }
}

/// A stream's working memory, kept across steps. Every buffer is written in full before it is
/// read, so none is cleared on reuse.
#[derive(Default)]
struct Scratch {
    block: BlockScratch,
    rope: Rope,
    rope2: Rope,
    /// Frontend: im2col rows, conv outputs as rows of channels and as channels first.
    cols: Vec<f32>,
    conv: Vec<f32>,
    convt: Vec<f32>,
    /// The 40 ms rows, the pooled 80 ms rows, and merge's [skip, up] rows.
    h: Vec<f32>,
    g: Vec<f32>,
    cat: Vec<f32>,
}

#[derive(Default)]
struct BlockScratch {
    /// Matmul inputs in row groups (`Packed::apply`).
    xs: Vec<[f32; MR]>,
    /// Normed rows, then the attention context.
    a: Vec<f32>,
    /// FFN hidden, qkv or GLU input rows.
    wide: Vec<f32>,
    /// A matmul's output, added into the residual.
    y: Vec<f32>,
    /// Depthwise conv output.
    dw: Vec<f32>,
    /// One query head's attention weights.
    p: Vec<f32>,
}

/// The first `n` values of `buf`, which grows (zeroed) when shorter.
fn slab(buf: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if buf.len() < n {
        buf.resize(n, 0.0);
    }
    &mut buf[..n]
}

fn floats<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 weights")
}

fn bias(b: &Option<Param<Tensor<1>>>, n: usize) -> Vec<f32> {
    b.as_ref().map_or_else(|| vec![0.0; n], |b| floats(b.val()))
}

/// Burn's Linear weight is [d_in, d_out].
fn linear(l: &Linear) -> Packed {
    let [k, n] = l.weight.dims();
    let w = floats(l.weight.val());
    Packed::new(k, n, |r, c| w[r * n + c], bias(&l.bias, n))
}

fn norm(l: &LayerNorm) -> Norm {
    let g = floats(l.gamma.val());
    let b = bias(&l.beta, g.len());
    Norm { g, b }
}

fn ffn(f: &crate::block::Ffn) -> Ffn {
    Ffn { norm: norm(&f.norm), w1: linear(&f.w1), w2: linear(&f.w2) }
}

fn block(b: &ConformerBlock) -> Block {
    let d = b.out.weight.dims()[0];
    let dw = &b.dw;
    assert!(
        dw.groups == d && dw.stride == 1 && dw.dilation == 1 && dw.padding == PaddingConfig1d::Valid && dw.kernel_size == b.kernel,
        "the conv module must be a causal depthwise conv"
    );
    let k = b.kernel;
    // Burn's weight is [d][1][kernel].
    let w = floats(dw.weight.val());
    Block {
        ff1: ffn(&b.ff1),
        attn_norm: norm(&b.attn_norm),
        qkv: linear(&b.qkv),
        out: linear(&b.out),
        conv_norm: norm(&b.conv_norm),
        pw1: linear(&b.pw1),
        dw: (0..k * d).map(|i| w[(i % d) * k + i / d]).collect(),
        dw_b: bias(&dw.bias, d),
        dw_norm: norm(&b.dw_norm),
        pw2: linear(&b.pw2),
        ff2: ffn(&b.ff2),
        final_norm: norm(&b.final_norm),
    }
}

fn conv_ok(c: &Conv2d) -> bool {
    c.stride == [2, 2] && c.kernel_size == [3, 3] && c.dilation == [1, 1] && c.groups == 1 && c.padding == PaddingConfig2d::Valid
}

impl Model {
    /// Packs every weight once for `FastStream`.
    pub fn fast(&self) -> FastModel {
        assert!(conv_ok(&self.conv1) && conv_ok(&self.conv2), "the frontend convs must be 3×3, stride 2, unpadded");
        let [c, cin, ..] = self.conv1.weight.dims();
        assert_eq!(cin, 1, "conv1 takes the fbank as one channel");
        assert_eq!(self.conv2.weight.dims(), [c, c, 3, 3], "conv2 keeps conv1's channels");
        // Burn's [o][ci][di][dj] weights as k×o, k in Burn's own (ci, di, dj) order: gemm sums
        // in that order, and matching it keeps the frontend on Burn's sums bit for bit.
        let conv = |w: &Tensor<4>, b| {
            let w = floats(w.clone());
            let k = w.len() / c;
            Packed::new(k, c, |r, o| w[o * k + r], b)
        };
        let conv1 = conv(&self.conv1.weight, bias(&self.conv1.bias, c));
        let conv2 = conv(&self.conv2.weight, bias(&self.conv2.bias, c));
        let [pk, d] = self.proj.weight.dims();
        assert_eq!(pk % c, 0, "proj takes whole conv2 channels");

        let blocks: Vec<&ConformerBlock> = self.pre.iter().chain(&self.inner).chain(&self.post).collect();
        let first = blocks.first().expect("model has blocks");
        let (heads, kernel) = (first.heads, first.kernel);
        assert!(blocks.iter().all(|b| b.heads == heads && b.kernel == kernel), "blocks differ in heads or kernel");
        let dh = d / heads;
        assert!(dh * heads == d && dh % 2 == 0, "RoPE needs an even head width");
        FastModel {
            isa: Isa::detect(),
            conv1,
            conv2,
            in_norm: norm(&self.in_norm),
            pre: self.pre.iter().map(block).collect(),
            inner: self.inner.iter().map(block).collect(),
            post: self.post.iter().map(block).collect(),
            proj: linear(&self.proj),
            merge: linear(&self.merge),
            head: linear(&self.head),
            channels: c,
            d,
            heads,
            kernel,
            // rotate()'s exact expression, so the tables match it bit for bit.
            inv_freq: (0..dh / 2).map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / dh as f32)).collect(),
        }
    }
}

/// Output length of a 3-wide, stride-2, unpadded conv; `out_frames` is two of these.
fn half(n: usize) -> usize {
    (n - 3) / 2 + 1
}

/// Rows (i, j) of a 3×3 stride-2 conv over channels-first `x` [c][rows][cols], in `buf`; each row
/// holds the 9·c window values in Burn's (ci, di, dj) weight order.
fn im2col<'a>(x: &[f32], c: usize, rows: usize, cols: usize, buf: &'a mut Vec<f32>) -> &'a [f32] {
    let wo = half(cols);
    let out = slab(buf, half(rows) * wo * 9 * c);
    for (p, window) in out.chunks_exact_mut(9 * c).enumerate() {
        let (i, j) = (p / wo, p % wo);
        for (ci, taps) in window.chunks_exact_mut(9).enumerate() {
            for (di, row) in taps.chunks_exact_mut(3).enumerate() {
                row.copy_from_slice(&x[(ci * rows + 2 * i + di) * cols + 2 * j..][..3]);
            }
        }
    }
    out
}

/// [rows][cols] `x` as [cols][rows] in `out`, 32 rows at a time so the rows read stay in L1.
fn transpose(x: &[f32], cols: usize, out: &mut [f32]) {
    let rows = x.len() / cols;
    for (r0, block) in (0..).step_by(32).zip(x.chunks(32 * cols)) {
        for (c, dst) in out.chunks_exact_mut(rows).enumerate() {
            for (o, &v) in dst[r0..].iter_mut().zip(block[c..].iter().step_by(cols)) {
                *o = v;
            }
        }
    }
}

/// One step's RoPE tables at one frame rate, shared by every block of that rate.
#[derive(Default)]
struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl Rope {
    /// The tables for frames `offset..offset + t`, in rotate()'s own f32 arithmetic, so they are
    /// bit-identical at any stream position.
    fn fill(&mut self, inv: &[f32], offset: usize, t: usize) {
        self.half = inv.len();
        self.cos.clear();
        self.sin.clear();
        for p in 0..t {
            for &f in inv {
                let a = (p + offset) as f32 * f;
                self.cos.push(a.cos());
                self.sin.push(a.sin());
            }
        }
    }

    /// Half-split rotation of one head of frame `r`; separate multiplies and subtracts, like
    /// Burn's tensor ops.
    fn rotate(&self, r: usize, v: &mut [f32]) {
        let (x1, x2) = v.split_at_mut(self.half);
        let c = &self.cos[r * self.half..][..self.half];
        let s = &self.sin[r * self.half..][..self.half];
        for (((a, b), &c), &s) in x1.iter_mut().zip(x2).zip(c).zip(s) {
            let (p, q) = (*a, *b);
            *a = p * c - q * s;
            *b = p * s + q * c;
        }
    }
}

/// `out = p·V` for one head, `v` holding its value columns at row stride `d`: one FMA chain over the
/// keys in order per output, as gemm runs p·V, kept in registers (v5's 48-wide heads in one pass).
fn pv(p: &[f32], v: &[f32], d: usize, out: &mut [f32]) {
    if let Ok(out) = <&mut [f32; 48]>::try_from(&mut *out) {
        return pv_cols(p, v, d, out);
    }
    let (cols, tail) = out.as_chunks_mut::<8>();
    for (c, o) in cols.iter_mut().enumerate() {
        pv_cols(p, &v[8 * c..], d, o);
    }
    let whole = 8 * cols.len();
    for (i, o) in tail.iter_mut().enumerate() {
        *o = p.iter().enumerate().fold(0.0, |a, (j, &w)| fma(w, v[j * d + whole + i], a));
    }
}

#[inline(always)]
fn pv_cols<const W: usize>(p: &[f32], v: &[f32], d: usize, out: &mut [f32; W]) {
    let mut acc = [0f32; W];
    for (j, &w) in p.iter().enumerate() {
        for (a, &x) in acc.iter_mut().zip(&v[j * d..][..W]) {
            *a = fma(w, x, *a);
        }
    }
    *out = acc;
}

impl Ffn {
    /// `x + w2(SiLU(w1(norm(x))))·0.5`.
    fn add_half(&self, isa: Isa, x: &mut [f32], s: &mut BlockScratch) {
        let a = slab(&mut s.a, x.len());
        self.norm.apply_to(x, a);
        let h = slab(&mut s.wide, x.len() / self.w1.k * self.w1.n);
        self.w1.apply(isa, a, &mut s.xs, h);
        for v in h.iter_mut() {
            *v *= sigmoid(*v);
        }
        let y = slab(&mut s.y, x.len());
        self.w2.apply(isa, h, &mut s.xs, y);
        for (a, b) in x.iter_mut().zip(&*y) {
            *a += b * 0.5;
        }
    }
}

impl Block {
    /// `ConformerBlock::forward_stream` on the rows of `x`, in place.
    fn step(&self, m: &FastModel, c: &mut Cache, x: &mut [f32], rope: &Rope, keep: usize, s: &mut BlockScratch) {
        let (d, isa) = (m.d, m.isa);
        let dh = d / m.heads;
        let t = x.len() / d;
        self.ff1.add_half(isa, x, s);

        // Each qkv row is [q | k | v] with the heads inside each part, as Burn's [t, 3, H, dh].
        let a = slab(&mut s.a, t * d);
        self.attn_norm.apply_to(x, a);
        let qkv = slab(&mut s.wide, 3 * t * d);
        self.qkv.apply(isa, a, &mut s.xs, qkv);
        for (r, row) in qkv.chunks_exact_mut(3 * d).enumerate() {
            for head in row[..2 * d].chunks_exact_mut(dh) {
                rope.rotate(r, head);
            }
        }
        c.push(qkv, d, keep);
        let n = c.k.len() / d;
        let scale = (dh as f64).sqrt() as f32;
        // Burn's q·kᵀ runs on gemm: its horizontal kernel (`dot`) while the score matrix has at
        // most 256 entries, else one FMA chain over dh per score (`Cache::scores`).
        let horizontal = t * n <= 256;
        let ctx = slab(&mut s.a, t * d);
        let p = slab(&mut s.p, n);
        // No mask: every query sees the whole cache and the whole chunk, as chunk_mask allows.
        for (row, out) in qkv.chunks_exact(3 * d).zip(ctx.chunks_exact_mut(d)) {
            for (h, out) in out.chunks_exact_mut(dh).enumerate() {
                let q = &row[h * dh..][..dh];
                if horizontal {
                    for (j, s) in p.iter_mut().enumerate() {
                        *s = dot(q, &c.k[j * d + h * dh..][..dh]);
                    }
                } else {
                    c.scores(q, h * dh, p);
                }
                p.iter_mut().for_each(|s| *s /= scale);
                softmax(p);
                pv(p, &c.v[h * dh..], d, out);
            }
        }
        c.trim(d, keep);
        let y = slab(&mut s.y, t * d);
        self.out.apply(isa, ctx, &mut s.xs, y);
        for (a, b) in x.iter_mut().zip(&*y) {
            *a += b;
        }

        // GLU rows go after the tail; tap j of output r reads row r + j (cross-correlation).
        let a = slab(&mut s.a, t * d);
        self.conv_norm.apply_to(x, a);
        let u = slab(&mut s.wide, 2 * t * d);
        self.pw1.apply(isa, a, &mut s.xs, u);
        for row in u.chunks_exact(2 * d) {
            let (value, gate) = row.split_at(d);
            c.conv.extend(value.iter().zip(gate).map(|(&a, &g)| a * sigmoid_libm(g)));
        }
        let y = slab(&mut s.dw, t * d);
        for (r, out) in y.chunks_exact_mut(d).enumerate() {
            out.fill(0.0);
            for (j, w) in self.dw.chunks_exact(d).enumerate() {
                for ((o, &w), &v) in out.iter_mut().zip(w).zip(&c.conv[(r + j) * d..][..d]) {
                    *o += w * v;
                }
            }
            for (o, &b) in out.iter_mut().zip(&self.dw_b) {
                *o += b;
            }
        }
        c.conv.drain(..t * d);
        self.dw_norm.apply(y);
        for v in y.iter_mut() {
            *v *= sigmoid(*v);
        }
        let o = slab(&mut s.y, t * d);
        self.pw2.apply(isa, y, &mut s.xs, o);
        for (a, b) in x.iter_mut().zip(&*o) {
            *a += b;
        }

        self.ff2.add_half(isa, x, s);
        self.final_norm.apply(x);
    }
}

impl FastModel {
    /// conv1, GELU, conv2, GELU, proj and in_norm over `frames` rows of fbank, into `s.h`; returns
    /// its row count t.
    fn frontend(&self, x: &[f32], frames: usize, s: &mut Scratch) -> usize {
        assert!(frames >= 7 && x.len() % frames == 0, "{} values are not {frames} frames of at least 7", x.len());
        let n_mels = x.len() / frames;
        assert!(n_mels >= 7, "{n_mels} mel bands are too few for the frontend");
        let (t1, f1) = (half(frames), half(n_mels));
        let (t2, f2) = (half(t1), half(f1));
        let c = self.channels;
        assert_eq!(c * f2, self.proj.k, "{n_mels} mel bands do not match the model");
        let xs = &mut s.block.xs;
        // The convs write rows of channels; Burn's next steps read channels first.
        let cols = im2col(x, 1, frames, n_mels, &mut s.cols);
        let h1 = slab(&mut s.conv, t1 * f1 * c);
        self.conv1.apply(self.isa, cols, xs, h1);
        h1.iter_mut().for_each(|v| *v = gelu(*v));
        let h1t = slab(&mut s.convt, h1.len());
        transpose(h1, c, h1t);
        let cols = im2col(h1t, c, t1, f1, &mut s.cols);
        let h2 = slab(&mut s.conv, t2 * f2 * c);
        self.conv2.apply(self.isa, cols, xs, h2);
        h2.iter_mut().for_each(|v| *v = gelu(*v));
        let flat = slab(&mut s.convt, h2.len());
        for (frame, out) in h2.chunks_exact(f2 * c).zip(flat.chunks_exact_mut(f2 * c)) {
            transpose(frame, c, out);
        }
        let h = slab(&mut s.h, t2 * self.d);
        self.proj.apply(self.isa, flat, xs, h);
        self.in_norm.apply(h);
        t2
    }
}

impl FastStream {
    /// One streaming step, equivalent to `Model::forward_stream`. `x` holds `frames` rows of
    /// normalized fbank, the same row-major data as the [1, frames, n_mels] tensor; `frames` stands
    /// in for the tensor's shape, since n_mels cannot be recovered from the weights. Returns
    /// t×classes log-probs, row-major.
    pub fn step(&mut self, m: &FastModel, x: &[f32], frames: usize) -> Vec<f32> {
        let (d, isa) = (m.d, m.isa);
        let s = &mut self.scratch;
        let t = m.frontend(x, frames, s);
        assert!(t % 2 == 0, "{frames} frames give {t} output frames; the 80 ms blocks need an even count");

        // StreamState's condition, n_outer = 0 quirk included.
        if self.pre.is_empty() {
            let fresh = |blocks: &[Block]| blocks.iter().map(|_| Cache::new(m.kernel, d)).collect();
            (self.pre, self.inner, self.post) = (fresh(&m.pre), fresh(&m.inner), fresh(&m.post));
        }
        let keep = self.left * t;
        s.rope.fill(&m.inv_freq, self.pos, t);
        s.rope2.fill(&m.inv_freq, self.pos / 2, t / 2);
        let h = &mut s.h[..t * d];
        for (b, c) in m.pre.iter().zip(&mut self.pre) {
            b.step(m, c, h, &s.rope, keep, &mut s.block);
        }
        // avg_pool1d(2, 2) over frames.
        let g = slab(&mut s.g, t / 2 * d);
        for (o, pair) in g.chunks_exact_mut(d).zip(h.chunks_exact(2 * d)) {
            let (a, b) = pair.split_at(d);
            for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
                *o = (a + b) / 2.0;
            }
        }
        for (b, c) in m.inner.iter().zip(&mut self.inner) {
            b.step(m, c, g, &s.rope2, keep / 2, &mut s.block);
        }
        // [skip, up] with the 80 ms rows repeated.
        let cat = slab(&mut s.cat, 2 * t * d);
        for (r, (o, row)) in cat.chunks_exact_mut(2 * d).zip(h.chunks_exact(d)).enumerate() {
            let (skip, up) = o.split_at_mut(d);
            skip.copy_from_slice(row);
            up.copy_from_slice(&g[r / 2 * d..][..d]);
        }
        m.merge.apply(isa, cat, &mut s.block.xs, h);
        for (b, c) in m.post.iter().zip(&mut self.post) {
            b.step(m, c, h, &s.rope, keep, &mut s.block);
        }
        self.pos += t;

        let mut y = vec![0.0; t * m.head.n];
        m.head.apply(isa, h, &mut s.block.xs, &mut y);
        y.chunks_exact_mut(m.head.n).for_each(log_softmax);
        y
    }
}

#[cfg(test)]
mod tests;
