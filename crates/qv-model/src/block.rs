use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Dropout, DropoutConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{glu, silu, softmax};

#[derive(Config, Debug)]
pub struct ConformerBlockConfig {
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub kernel: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct Ffn {
    pub(crate) norm: LayerNorm,
    pub(crate) w1: Linear,
    pub(crate) w2: Linear,
}

impl Ffn {
    fn forward(&self, x: Tensor<3>, drop: &Dropout) -> Tensor<3> {
        drop.forward(self.w2.forward(drop.forward(silu(self.w1.forward(self.norm.forward(x))))))
    }
}

/// Streaming cache of one block: rotated keys and values of the left context, and the depthwise
/// conv input tail.
#[derive(Default)]
pub struct BlockState {
    k: Option<Tensor<4>>,
    v: Option<Tensor<4>>,
    conv: Option<Tensor<3>>,
}

#[derive(Module, Debug)]
pub struct ConformerBlock {
    pub(crate) ff1: Ffn,
    pub(crate) ff2: Ffn,
    pub(crate) attn_norm: LayerNorm,
    pub(crate) qkv: Linear,
    pub(crate) out: Linear,
    pub(crate) conv_norm: LayerNorm,
    pub(crate) pw1: Linear,
    pub(crate) dw: Conv1d,
    pub(crate) dw_norm: LayerNorm,
    pub(crate) pw2: Linear,
    pub(crate) final_norm: LayerNorm,
    drop: Dropout,
    pub(crate) heads: usize,
    pub(crate) kernel: usize,
}

impl ConformerBlockConfig {
    pub fn init(&self, device: &Device) -> ConformerBlock {
        let d = self.d_model;
        let ffn = || Ffn {
            norm: LayerNormConfig::new(d).init(device),
            w1: LinearConfig::new(d, self.d_ff).init(device),
            w2: LinearConfig::new(self.d_ff, d).init(device),
        };
        ConformerBlock {
            ff1: ffn(),
            ff2: ffn(),
            attn_norm: LayerNormConfig::new(d).init(device),
            qkv: LinearConfig::new(d, 3 * d).init(device),
            out: LinearConfig::new(d, d).init(device),
            conv_norm: LayerNormConfig::new(d).init(device),
            pw1: LinearConfig::new(d, 2 * d).init(device),
            dw: Conv1dConfig::new(d, d, self.kernel).with_groups(d).init(device),
            dw_norm: LayerNormConfig::new(d).init(device),
            pw2: LinearConfig::new(d, d).init(device),
            final_norm: LayerNormConfig::new(d).init(device),
            drop: DropoutConfig::new(self.dropout).init(),
            heads: self.heads,
            kernel: self.kernel,
        }
    }
}

impl ConformerBlock {
    pub fn forward(&self, x: Tensor<3>, mask: Tensor<4, Bool>) -> Tensor<3> {
        let x = x.clone() + self.ff1.forward(x, &self.drop) * 0.5;
        let x = x.clone() + self.drop.forward(self.attention(self.attn_norm.forward(x), mask));
        let x = x.clone() + self.drop.forward(self.conv(self.conv_norm.forward(x)));
        let x = x.clone() + self.ff2.forward(x, &self.drop) * 0.5;
        self.final_norm.forward(x)
    }

    fn attention(&self, x: Tensor<3>, mask: Tensor<4, Bool>) -> Tensor<3> {
        self.attention_rope(x, mask)
    }

    /// One streaming step over a chunk `x` [1, T, d] whose first frame has absolute index `offset`.
    /// Attends to the cached keys of up to `keep` earlier frames plus the whole chunk.
    pub fn forward_stream(&self, x: Tensor<3>, st: &mut BlockState, offset: usize, keep: usize) -> Tensor<3> {
        let x = x.clone() + self.ff1.forward(x, &self.drop) * 0.5;
        let a = self.attn_norm.forward(x.clone());
        let [b, t, d] = a.dims();
        let h = self.heads;
        let qkv = self.qkv.forward(a).reshape([b, t, 3, h, d / h]).permute([2, 0, 3, 1, 4]);
        let q = rotate(qkv.clone().narrow(0, 0, 1).squeeze_dim::<4>(0), offset);
        let k = rotate(qkv.clone().narrow(0, 1, 1).squeeze_dim::<4>(0), offset);
        let v = qkv.narrow(0, 2, 1).squeeze_dim::<4>(0);
        let (k_all, v_all) = match (st.k.take(), st.v.take()) {
            (Some(ck), Some(cv)) => (Tensor::cat(vec![ck, k], 2), Tensor::cat(vec![cv, v], 2)),
            _ => (k, v),
        };
        let scores = q.matmul(k_all.clone().swap_dims(2, 3)) / ((d / h) as f64).sqrt();
        let ctx = softmax(scores, 3).matmul(v_all.clone());
        let n = k_all.dims()[2];
        let from = n.saturating_sub(keep);
        st.k = Some(k_all.narrow(2, from, n - from));
        st.v = Some(v_all.narrow(2, from, n - from));
        let x = x + self.out.forward(ctx.swap_dims(1, 2).reshape([b, t, d]));

        let c = glu(self.pw1.forward(self.conv_norm.forward(x.clone())), 2).swap_dims(1, 2);
        let tail = st.conv.take().unwrap_or_else(|| Tensor::zeros([b, d, self.kernel - 1], &c.device()));
        let c = Tensor::cat(vec![tail, c], 2);
        let len = c.dims()[2];
        st.conv = Some(c.clone().narrow(2, len - (self.kernel - 1), self.kernel - 1));
        let c = self.dw.forward(c).swap_dims(1, 2);
        let x = x + self.pw2.forward(silu(self.dw_norm.forward(c)));
        let x = x.clone() + self.ff2.forward(x, &self.drop) * 0.5;
        self.final_norm.forward(x)
    }

    fn attention_rope(&self, x: Tensor<3>, mask: Tensor<4, Bool>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let h = self.heads;
        let qkv = self.qkv.forward(x).reshape([b, t, 3, h, d / h]).permute([2, 0, 3, 1, 4]);
        let q = qkv.clone().narrow(0, 0, 1).squeeze_dim::<4>(0);
        let k = qkv.clone().narrow(0, 1, 1).squeeze_dim::<4>(0);
        let v = qkv.narrow(0, 2, 1).squeeze_dim::<4>(0);
        let (q, k) = (rotate(q, 0), rotate(k, 0));
        let scores = q.matmul(k.swap_dims(2, 3)) / ((d / h) as f64).sqrt();
        let scores = scores.mask_fill(mask, -1e4);
        let ctx = softmax(scores, 3).matmul(v);
        self.out.forward(ctx.swap_dims(1, 2).reshape([b, t, d]))
    }

    fn conv(&self, x: Tensor<3>) -> Tensor<3> {
        let x = glu(self.pw1.forward(x), 2);
        let x = x.swap_dims(1, 2).pad([(self.kernel - 1, 0)], burn::tensor::ops::PadMode::Constant(0.0));
        let x = self.dw.forward(x).swap_dims(1, 2);
        self.pw2.forward(silu(self.dw_norm.forward(x)))
    }
}

/// Rotary position embedding over [B, H, T, Dh] (half-split convention).
pub(crate) fn rotate(x: Tensor<4>, offset: usize) -> Tensor<4> {
    let [_, _, t, dh] = x.dims();
    let device = x.device();
    let half = dh / 2;
    let inv: Vec<f32> = (0..half).map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / dh as f32)).collect();
    let mut cos = vec![0.0f32; t * half];
    let mut sin = vec![0.0f32; t * half];
    for p in 0..t {
        for i in 0..half {
            let a = (p + offset) as f32 * inv[i];
            cos[p * half + i] = a.cos();
            sin[p * half + i] = a.sin();
        }
    }
    let cos = Tensor::<1>::from_data(TensorData::new(cos, [t * half]), &device).reshape([1, 1, t, half]);
    let sin = Tensor::<1>::from_data(TensorData::new(sin, [t * half]), &device).reshape([1, 1, t, half]);
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.narrow(3, half, half);
    Tensor::cat(vec![x1.clone() * cos.clone() - x2.clone() * sin.clone(), x1 * sin + x2 * cos], 3)
}
