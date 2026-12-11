//! Burn's `forward_stream` against `FastStream` per 320 ms chunk (chunk 8, left 8) on a run's weights.
//! Usage: `cargo run --release -p qv-model --example bench_stream [-- <run_dir> <chunks>]`.
//! Read the ratios; absolute times move with machine load. For a strictly single-threaded Burn, use
//! RAYON_NUM_THREADS=1; for less noise, `taskset -c <idle core>`.
use burn::prelude::*;
use burn::tensor::{DeviceType, Distribution};
use qv_model::{FastStream, ModelConfig, StreamState};
use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const CHUNK: usize = 8;
const LEFT: usize = 8;
const WARMUP: usize = 10;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args.first().map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runs/v5"));
    let chunks: usize = args.get(1).map_or(200, |c| c.parse().expect("<chunks> is a count"));
    let dev = Device::enumerate(DeviceType::Flex)[0].clone();
    let cfg = ModelConfig::load(dir.join("config.json")).expect("config.json in the run dir");
    let model = cfg.init(&dev).load_file(dir.join("model.bpk"));
    let start = Instant::now();
    let fast = model.fast();
    let packing = start.elapsed();

    let (n, n_mels) = (4 * CHUNK + 3, cfg.n_mels);
    let x = Tensor::<3>::random([1, 4 * CHUNK * (chunks + WARMUP) + 3, n_mels], Distribution::Normal(0.0, 1.0), &dev);
    let xs: Vec<f32> = x.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 input");
    let (mut st, mut fs) = (StreamState::new(LEFT), FastStream::new(LEFT));
    let (mut burn_times, mut fast_times, mut diff) = (vec![], vec![], 0f32);
    for c in 0..chunks + WARMUP {
        let w = &xs[4 * CHUNK * c * n_mels..][..n * n_mels];
        // What infer.rs and qv-engine pay per chunk: tensor in, forward_stream, data out.
        let mut burn = || {
            let start = Instant::now();
            let t = Tensor::<1>::from_data(TensorData::new(w.to_vec(), [w.len()]), &dev).reshape([1, n, n_mels]);
            let y = model.forward_stream(t, &mut st).into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 output");
            (start.elapsed(), black_box(y))
        };
        let mut fast_step = || {
            let start = Instant::now();
            let y = fs.step(&fast, w, n);
            (start.elapsed(), black_box(y))
        };
        let ((tb, yb), (tf, yf)) = if c % 2 == 0 {
            let b = burn();
            (b, fast_step())
        } else {
            let f = fast_step();
            (burn(), f)
        };
        diff = yb.iter().zip(&yf).map(|(a, b)| (a - b).abs()).fold(diff, f32::max);
        if c >= WARMUP {
            burn_times.push(tb);
            fast_times.push(tf);
        }
    }

    println!("isa {:?}, packing {:.1} ms, {chunks} chunks of {CHUNK} frames ({} ms of audio each)", fast.isa(), ms(packing), 40 * CHUNK);
    let burn = stats("burn", &mut burn_times);
    let fast = stats("fast", &mut fast_times);
    println!("burn/fast {:.1}×, fast real-time factor {:.4}, max |Δ| {diff:.2e}", burn / fast, fast / (40 * CHUNK) as f64);
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Prints median, p10 and p90 in ms and returns the median.
fn stats(name: &str, times: &mut [Duration]) -> f64 {
    times.sort();
    let at = |q: usize| ms(times[(times.len() * q / 100).min(times.len() - 1)]);
    println!("{name}: median {:.2} ms, p10 {:.2}, p90 {:.2}", at(50), at(10), at(90));
    at(50)
}
