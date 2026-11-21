mod block;
pub mod ctc;
mod fast;
mod kernels;
mod mask;

pub use block::{BlockState, ConformerBlock, ConformerBlockConfig};
pub use fast::{FastModel, FastStream};
pub use kernels::Isa;
pub use mask::chunk_mask;

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, log_softmax};
use burn::tensor::module::avg_pool1d;
use burn::tensor::ops::AvgPoolOptions;

/// Streaming Conformer-CTC with a temporal U-Net: `n_outer` blocks at 40 ms, `n_inner` at 80 ms,
/// `n_outer` more at 40 ms after upsampling with a skip connection.
#[derive(Config, Debug)]
pub struct ModelConfig {
    #[config(default = 36)]
    pub num_classes: usize,
    #[config(default = 80)]
    pub n_mels: usize,
    #[config(default = 192)]
    pub d_model: usize,
    #[config(default = 4)]
    pub heads: usize,
    #[config(default = 768)]
    pub d_ff: usize,
    #[config(default = 15)]
    pub kernel: usize,
    #[config(default = 3)]
    pub n_outer: usize,
    #[config(default = 6)]
    pub n_inner: usize,
    #[config(default = 64)]
    pub sub_channels: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct Model {
    conv1: Conv2d,
    conv2: Conv2d,
    proj: Linear,
    /// Keeps the frontend's scale fixed; without it the projection drifts to a large constant
    /// offset during training and the blocks learn to ignore the audio.
    in_norm: LayerNorm,
    pre: Vec<ConformerBlock>,
    inner: Vec<ConformerBlock>,
    post: Vec<ConformerBlock>,
    merge: Linear,
    head: Linear,
}

/// Number of 40 ms output frames for `t` 10 ms input frames.
pub fn out_frames(t: usize) -> usize {
    let t1 = (t.saturating_sub(3)) / 2 + 1;
    (t1.saturating_sub(3)) / 2 + 1
}

impl ModelConfig {
    pub fn init(&self, device: &Device) -> Model {
        let c = self.sub_channels;
        let f = ((self.n_mels - 3) / 2 + 1 - 3) / 2 + 1;
        let block = ConformerBlockConfig::new(self.d_model, self.heads, self.d_ff, self.kernel).with_dropout(self.dropout);
        Model {
            conv1: Conv2dConfig::new([1, c], [3, 3]).with_stride([2, 2]).init(device),
            conv2: Conv2dConfig::new([c, c], [3, 3]).with_stride([2, 2]).init(device),
            proj: LinearConfig::new(c * f, self.d_model).init(device),
            in_norm: LayerNormConfig::new(self.d_model).init(device),
            pre: (0..self.n_outer).map(|_| block.init(device)).collect(),
            inner: (0..self.n_inner).map(|_| block.init(device)).collect(),
            post: (0..self.n_outer).map(|_| block.init(device)).collect(),
            merge: LinearConfig::new(2 * self.d_model, self.d_model).init(device),
            head: LinearConfig::new(self.d_model, self.num_classes).init(device),
        }
    }
}

impl Model {
    /// `x`: [B, T, n_mels] normalized fbank. `lens`: valid 10 ms frames per item.
    /// `chunk`: attention chunk in 40 ms frames (even), `left`: left context in chunks; `None` = full context.
    /// Returns log-probs [B, T', C] and the output lengths.
    pub fn forward(&self, x: Tensor<3>, lens: &[usize], chunk: Option<(usize, usize)>) -> (Tensor<3>, Vec<usize>) {
        let device = x.device();
        let [b, _, _] = x.dims();
        let x = gelu(self.conv1.forward(x.unsqueeze_dim(1)));
        let x = gelu(self.conv2.forward(x));
        let [_, c, t, f] = x.dims();
        let x = self.in_norm.forward(self.proj.forward(x.swap_dims(1, 2).reshape([b, t, c * f])));
        let out_lens: Vec<usize> = lens.iter().map(|&l| out_frames(l).min(t)).collect();

        let mask = chunk_mask(&out_lens, t, chunk, &device);
        let mut h = x;
        for blk in &self.pre {
            h = blk.forward(h, mask.clone());
        }
        let skip = h.clone();

        let t2 = t.div_ceil(2);
        let pooled = avg_pool1d(
            h.pad([(0, 2 * t2 - t), (0, 0)], burn::tensor::ops::PadMode::Edge).swap_dims(1, 2),
            AvgPoolOptions::new([2]).with_stride([2]),
        )
        .swap_dims(1, 2);
        let lens2: Vec<usize> = out_lens.iter().map(|l| l.div_ceil(2)).collect();
        let mask2 = chunk_mask(&lens2, t2, chunk.map(|(c, l)| ((c / 2).max(1), l)), &device);
        let mut g = pooled;
        for blk in &self.inner {
            g = blk.forward(g, mask2.clone());
        }
        let up = g.unsqueeze_dim::<4>(2).repeat_dim(2, 2).reshape([b, 2 * t2, self.merge_dim()]).narrow(1, 0, t);
        let mut h = self.merge.forward(Tensor::cat(vec![skip, up], 2));
        for blk in &self.post {
            h = blk.forward(h, mask.clone());
        }
        (log_softmax(self.head.forward(h), 2), out_lens)
    }

    /// One streaming step: `x` holds the normalized fbank frames `[4·i0, 4·i0 + 4·chunk + 3)` for
    /// output frames `i0..i0+chunk`. Equivalent to `forward` with `Some((chunk, left))`.
    pub fn forward_stream(&self, x: Tensor<3>, st: &mut StreamState) -> Tensor<3> {
        let [b, _, _] = x.dims();
        let x = gelu(self.conv1.forward(x.unsqueeze_dim(1)));
        let x = gelu(self.conv2.forward(x));
        let [_, c, t, f] = x.dims();
        let mut h = self.in_norm.forward(self.proj.forward(x.swap_dims(1, 2).reshape([b, t, c * f])));
        if st.pre.is_empty() {
            st.pre = self.pre.iter().map(|_| BlockState::default()).collect();
            st.inner = self.inner.iter().map(|_| BlockState::default()).collect();
            st.post = self.post.iter().map(|_| BlockState::default()).collect();
        }
        let keep = st.left * t;
        for (blk, s) in self.pre.iter().zip(&mut st.pre) {
            h = blk.forward_stream(h, s, st.pos, keep);
        }
        let skip = h.clone();
        let pooled = avg_pool1d(h.swap_dims(1, 2), AvgPoolOptions::new([2]).with_stride([2])).swap_dims(1, 2);
        let mut g = pooled;
        for (blk, s) in self.inner.iter().zip(&mut st.inner) {
            g = blk.forward_stream(g, s, st.pos / 2, keep / 2);
        }
        let up = g.unsqueeze_dim::<4>(2).repeat_dim(2, 2).reshape([b, t, self.merge_dim()]);
        let mut h = self.merge.forward(Tensor::cat(vec![skip, up], 2));
        for (blk, s) in self.post.iter().zip(&mut st.post) {
            h = blk.forward_stream(h, s, st.pos, keep);
        }
        st.pos += t;
        log_softmax(self.head.forward(h), 2)
    }

    /// Debug probe: activations after the frontend, after `pre`, and the pooled/upsampled path.
    pub fn probe(&self, x: Tensor<3>, lens: &[usize]) -> Vec<(&'static str, Tensor<3>)> {
        let device = x.device();
        let [b, _, _] = x.dims();
        let c1 = gelu(self.conv1.forward(x.unsqueeze_dim(1)));
        let c2 = gelu(self.conv2.forward(c1.clone()));
        let [_, c, t, f] = c2.dims();
        let flat = c2.swap_dims(1, 2).reshape([b, t, c * f]);
        let p = self.in_norm.forward(self.proj.forward(flat.clone()));
        let out_lens: Vec<usize> = lens.iter().map(|&l| out_frames(l).min(t)).collect();
        let mask = chunk_mask(&out_lens, t, None, &device);
        let mut h = p.clone();
        let mut out = vec![("frontend_flat", flat), ("proj", p)];
        for (i, blk) in self.pre.iter().enumerate() {
            h = blk.forward(h, mask.clone());
            if i == 0 {
                out.push(("pre0", h.clone()));
            }
        }
        out.push(("pre_out", h));
        out
    }

    fn merge_dim(&self) -> usize {
        self.merge.weight.dims()[1]
    }
}

/// Per-stream caches for `Model::forward_stream`.
pub struct StreamState {
    pre: Vec<BlockState>,
    inner: Vec<BlockState>,
    post: Vec<BlockState>,
    pos: usize,
    left: usize,
}

impl StreamState {
    /// `left`: chunks of left context, as in training's `chunk_mask`.
    pub fn new(left: usize) -> Self {
        Self { pre: vec![], inner: vec![], post: vec![], pos: 0, left }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_matches_masked_forward() {
        let device = Device::enumerate(burn::tensor::DeviceType::Flex)[0].clone();
        let model = ModelConfig::new().with_d_model(64).with_heads(2).with_d_ff(128).with_n_inner(2).with_n_outer(1).with_sub_channels(8).init(&device);
        let (chunk, left, n_chunks) = (8, 2, 5);
        let frames = 4 * chunk * n_chunks + 3;
        let x = Tensor::<3>::random([1, frames, 80], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let (full, _) = model.forward(x.clone(), &[frames], Some((chunk, left)));
        let full: Vec<f32> = full.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let mut st = StreamState::new(left);
        let mut streamed = Vec::new();
        for c in 0..n_chunks {
            let w = x.clone().narrow(1, 4 * chunk * c, 4 * chunk + 3);
            let y = model.forward_stream(w, &mut st);
            streamed.extend(y.into_data().convert::<f32>().try_to_vec::<f32>().unwrap());
        }
        assert_eq!(full.len(), streamed.len());
        let err = full.iter().zip(&streamed).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-3, "max abs diff {err}");
    }
}

#[cfg(test)]
mod grad_tests {
    use super::*;
    use burn::nn::loss::{CTCLossConfig, Reduction};

    #[test]
    fn gradients_reach_every_layer() {
        let device = Device::enumerate(burn::tensor::DeviceType::Flex)[0].clone().autodiff();
        let model = ModelConfig::new().with_d_model(32).with_heads(2).with_d_ff(64).with_n_inner(1).with_n_outer(1).with_sub_channels(4).with_dropout(0.0).init(&device);
        let x = Tensor::<3>::random([2, 203, 80], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let (lp, olens) = model.forward(x, &[203, 160], None);
        let targets = Tensor::<1, Int>::from_data(TensorData::new(vec![3i64, 5, 7, 9, 3, 5, 0, 0], [8]), &device).reshape([2, 4]);
        let il = Tensor::<1, Int>::from_data(TensorData::new(olens.iter().map(|&l| l as i64).collect::<Vec<_>>(), [2]), &device);
        let tl = Tensor::<1, Int>::from_data(TensorData::new(vec![4i64, 2], [2]), &device);
        let loss = CTCLossConfig::new().init().forward_with_reduction(lp.swap_dims(0, 1), targets, il, tl, Reduction::Mean);
        let grads = loss.backward();
        let norm = |t: Tensor<2>| -> f32 { t.grad(&grads).map(|g| g.powf_scalar(2.0).sum().into_scalar::<f32>()).unwrap_or(-1.0) };
        let head = norm(model.head.weight.val());
        let proj = norm(model.proj.weight.val());
        let merge = norm(model.merge.weight.val());
        println!("grad^2 head {head:e} merge {merge:e} proj {proj:e}");
        assert!(head > 0.0 && merge > 0.0 && proj > 0.0);
    }
}

#[cfg(test)]
mod ctc_tests {
    use burn::nn::loss::{CTCLossConfig, Reduction};
    use burn::prelude::*;
    use burn::tensor::activation::log_softmax;

    fn loss_of(z: &[f32], device: &Device) -> (f32, Vec<f32>) {
        let zt = Tensor::<1>::from_data(TensorData::new(z.to_vec(), [z.len()]), device).require_grad();
        let lp = log_softmax(zt.clone().reshape([6, 1, 4]), 2);
        let targets = Tensor::<1, Int>::from_data(TensorData::new(vec![1i64, 2], [2]), device).reshape([1, 2]);
        let il = Tensor::<1, Int>::from_data(TensorData::new(vec![6i64], [1]), device);
        let tl = Tensor::<1, Int>::from_data(TensorData::new(vec![2i64], [1]), device);
        let loss = CTCLossConfig::new().init().forward_with_reduction(lp, targets, il, tl, Reduction::Sum);
        let v = loss.clone().into_scalar::<f32>();
        let g = loss.backward();
        let grad = zt.grad(&g).unwrap().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        (v, grad)
    }

    #[test]
    fn ctc_gradient_matches_finite_difference() {
        let device = Device::enumerate(burn::tensor::DeviceType::Flex)[0].clone().autodiff();
        let z: Vec<f32> = (0..24).map(|i| ((i * 7919) % 13) as f32 / 7.0 - 0.8).collect();
        let (l0, g) = loss_of(&z, &device);
        let mut worst = 0f32;
        for i in 0..24 {
            let mut zp = z.clone();
            zp[i] += 1e-2;
            let mut zm = z.clone();
            zm[i] -= 1e-2;
            let num = (loss_of(&zp, &device).0 - loss_of(&zm, &device).0) / 2e-2;
            worst = worst.max((num - g[i]).abs());
            println!("{i}: analytic {:+.4} numeric {:+.4}", g[i], num);
        }
        println!("loss {l0} worst {worst}");
        assert!(worst < 2e-2);
    }
}
