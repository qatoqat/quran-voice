use super::*;
use crate::kernels::exp;
use crate::{ModelConfig, StreamState};
use burn::module::{Module, ModuleMapper};
use burn::nn::LayerNormConfig;
use burn::tensor::activation;
use burn::tensor::{DeviceType, Distribution};

fn device() -> Device {
    Device::enumerate(DeviceType::Flex)[0].clone()
}

/// Burn starts LayerNorms at γ = 1 and β = 0 and biases small, which would hide a misplaced or
/// permuted parameter.
struct Jitter;

impl ModuleMapper for Jitter {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        p.map(|t| {
            let noise = t.random_like(Distribution::Normal(0.0, 0.05));
            t + noise
        })
    }
}

fn small() -> Model {
    ModelConfig::new().with_d_model(64).with_heads(2).with_d_ff(128).with_n_inner(2).with_n_outer(1).with_sub_channels(8).init(&device()).map(&mut Jitter)
}

fn isas() -> Vec<Isa> {
    let detected = Isa::detect();
    if detected == Isa::Portable { vec![detected] } else { vec![detected, Isa::Portable] }
}

/// Streams `chunks` chunks through Burn and through one FastStream per ISA, both starting at `pos`.
/// Returns each ISA's max |Δ| of the log-probs: overall, and where Burn's is above −20.
fn compare(model: &Model, n_mels: usize, chunk: usize, left: usize, chunks: usize, pos: usize) -> Vec<(Isa, f32, f32)> {
    let n = 4 * chunk + 3;
    let x = Tensor::<3>::random([1, 4 * chunk * chunks + 3, n_mels], Distribution::Normal(0.0, 1.0), &device());
    let xs = floats(x.clone());
    let mut fast = model.fast();
    let mut st = StreamState::new(left);
    st.pos = pos;
    let isas = isas();
    let mut streams: Vec<FastStream> = isas.iter().map(|_| FastStream { pos, ..FastStream::new(left) }).collect();
    let mut worst = vec![(0f32, 0f32); isas.len()];
    for c in 0..chunks {
        let want = floats(model.forward_stream(x.clone().narrow(1, 4 * chunk * c, n), &mut st));
        for ((&isa, stream), (all, above)) in isas.iter().zip(&mut streams).zip(&mut worst) {
            fast.isa = isa;
            let got = stream.step(&fast, &xs[4 * chunk * c * n_mels..][..n * n_mels], n);
            assert_eq!(got.len(), want.len());
            assert!(got.iter().all(|v| v.is_finite()), "{isa:?} chunk {c}: non-finite log-probs");
            for (g, w) in got.iter().zip(&want) {
                let e = (g - w).abs();
                *all = all.max(e);
                if *w > -20.0 {
                    *above = above.max(e);
                }
            }
        }
    }
    isas.into_iter().zip(worst).map(|(isa, (all, above))| (isa, all, above)).collect()
}

fn check(name: &str, results: &[(Isa, f32, f32)]) {
    for &(isa, all, above) in results {
        println!("{name} {isa:?}: max |Δ| {all:.2e}, {above:.2e} where Burn > −20");
        assert!(all <= 1e-4, "{name} {isa:?}: max |Δ| {all}");
    }
}

fn close(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(err <= tol && got.iter().all(|v| v.is_finite()), "{name}: max |Δ| {err}");
}

/// Locates a bug in an activation, the log_softmax or the LayerNorm before it shows up as a
/// model-level diff.
#[test]
fn pieces_match_burn() {
    let dev = device();
    let xs: Vec<f32> = (-20_000..=20_000).map(|i| i as f32 * 1e-3).collect();
    let t = Tensor::<1>::from_data(TensorData::new(xs.clone(), [xs.len()]), &dev);
    // GLU's gate is a strided view, which flex sends to its scalar sigmoid.
    let pairs = Tensor::<1>::from_data(TensorData::new(xs.iter().flat_map(|&x| [0.0, x]).collect(), [2 * xs.len()]), &dev);
    let gate = pairs.reshape([xs.len(), 2]).narrow(1, 1, 1);
    for (name, f, want) in [
        ("gelu", gelu as fn(f32) -> f32, activation::gelu(t.clone())),
        ("sigmoid", sigmoid, activation::sigmoid(t.clone())),
        ("strided sigmoid", sigmoid_libm, activation::sigmoid(gate).reshape([xs.len()])),
        ("exp", exp, t.exp()),
    ] {
        for (&x, b) in xs.iter().zip(floats(want)) {
            let a = f(x);
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{name}({x}) = {a}, Burn {b}");
        }
    }
    let z = Tensor::<2>::random([7, 36], Distribution::Normal(0.0, 3.0), &dev);
    let mut got = floats(z.clone());
    got.chunks_exact_mut(36).for_each(log_softmax);
    close("log_softmax", &got, &floats(activation::log_softmax(z, 1)), 1e-5);
    let ln = LayerNormConfig::new(37).init(&dev).map(&mut Jitter);
    let z = Tensor::<2>::random([5, 37], Distribution::Normal(0.0, 2.0), &dev);
    let mut got = floats(z.clone());
    norm(&ln).apply(&mut got);
    close("layer norm", &got, &floats(ln.forward(z)), 1e-5);
}

/// Cache growth and trimming, inner t = 1 and 2 (row padding), keep/2 and pos/2.
#[test]
fn stream_matches_burn_small() {
    let model = small();
    for (chunk, left) in [(8, 2), (8, 8), (4, 3), (2, 1)] {
        check(&format!("small chunk {chunk} left {left}"), &compare(&model, 80, chunk, left, 12, 0));
    }
}

/// Partial panels everywhere, dot tails, an odd RoPE half, and t above, at and below kernel−1.
#[test]
fn stream_matches_burn_odd_shapes() {
    let cfg = ModelConfig::new().with_d_model(36).with_heads(2).with_d_ff(70).with_kernel(5).with_n_outer(1).with_n_inner(1).with_sub_channels(6);
    let model = cfg.with_n_mels(40).with_num_classes(7).init(&device()).map(&mut Jitter);
    for (chunk, left) in [(8, 2), (4, 3)] {
        check(&format!("odd chunk {chunk} left {left}"), &compare(&model, 40, chunk, left, 12, 0));
    }
}

/// The v5 shape with random weights; trimming starts at the 9th step.
#[test]
fn stream_matches_burn_default() {
    let model = ModelConfig::new().init(&device()).map(&mut Jitter);
    check("default", &compare(&model, 80, 8, 8, 14, 0));
}

/// RoPE angles where their f32 rounding matters.
#[test]
fn stream_matches_burn_far_position() {
    check("far position", &compare(&small(), 80, 8, 2, 12, 1_000_000));
}

#[test]
fn stream_matches_burn_v5() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/v5");
    if !dir.join("config.json").exists() || !dir.join("model.bpk").exists() {
        eprintln!("skipped: no runs/v5 weights");
        return;
    }
    let cfg = ModelConfig::load(dir.join("config.json")).expect("runs/v5/config.json");
    let model = cfg.init(&device()).load_file(dir.join("model.bpk"));
    check("v5", &compare(&model, cfg.n_mels, 8, 8, 16, 0));
}
