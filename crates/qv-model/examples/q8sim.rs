//! The app's 8-bit weights, as f32: rounds a run's Linear weights the way the app's int8 file does and
//! writes them back as model.bpk, so every tool here can score what the app runs.
//! Recipe (from the app's README for its model.q8): weight-only int8, symmetric, one scale per output
//! column of each matrix (Burn's Linear weight is [in][out]): scale[c] = max_r |W[r][c]| / 127 (floored at
//! f32::MIN_POSITIVE), q = clamp(round(W / scale[c]), -127, 127), dequantised as q * scale[c]. Rounded: proj,
//! merge, and in every block ff1/ff2 w1 w2, qkv, out, pw1, pw2. Kept f32: the frontend convs, head, biases,
//! norms, the depthwise conv.
//! Usage: `cargo run --release -p qv-model --example q8sim -- <run_dir> <out_dir>` (copy config.json and
//! norm.json yourself); `--dump` prints each rounded tensor's path and the largest change; `--raw DIR` writes
//! each rounded matrix's int8 values and scales.
use burn::module::{Module, ModuleMapper, Param};
use burn::prelude::*;
use burn::tensor::DeviceType;
use qv_model::ModelConfig;
use std::path::PathBuf;

struct Q8 {
    path: Vec<String>,
    dump: bool,
    rounded: usize,
    /// With `--raw DIR`: each rounded matrix's int8 values ([in][out]) and f32 scales, to check against another int8 file.
    raw: Option<PathBuf>,
}

impl ModuleMapper for Q8 {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let p = self.path.join(".");
        let last = self.path.last().map(String::as_str).unwrap_or("");
        let owner = self.path.iter().rev().nth(1).map(String::as_str).unwrap_or("");
        let linear = matches!(owner, "proj" | "merge" | "w1" | "w2" | "qkv" | "out" | "pw1" | "pw2");
        if D != 2 || last != "weight" || !linear {
            return param;
        }
        param.map(|t| {
            let dims = t.dims();
            let (rows, cols) = (dims[0], dims[1]);
            let dev = t.device();
            let w: Vec<f32> = t.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 weights");
            let mut scale = vec![0f32; cols];
            for r in 0..rows {
                for c in 0..cols {
                    scale[c] = scale[c].max(w[r * cols + c].abs());
                }
            }
            for s in &mut scale {
                *s = (*s / 127.0).max(f32::MIN_POSITIVE);
            }
            let mut out = w.clone();
            let mut qs = vec![0i8; w.len()];
            let mut worst = 0f32;
            for r in 0..rows {
                for c in 0..cols {
                    let q = (w[r * cols + c] / scale[c]).round().clamp(-127.0, 127.0);
                    out[r * cols + c] = q * scale[c];
                    qs[r * cols + c] = q as i8;
                    worst = worst.max((out[r * cols + c] - w[r * cols + c]).abs());
                }
            }
            if let Some(dir) = &self.raw {
                std::fs::write(dir.join(format!("{p}.i8")), qs.iter().map(|&v| v as u8).collect::<Vec<u8>>()).expect("raw");
                std::fs::write(dir.join(format!("{p}.scale")), scale.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).expect("raw");
            }
            self.rounded += 1;
            if self.dump {
                eprintln!("{p} [{rows}x{cols}] max change {worst:.3e}");
            }
            Tensor::<2>::from_data(TensorData::new(out, [rows, cols]), &dev).reshape(dims)
        })
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (run, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let dev = Device::enumerate(DeviceType::Flex)[0].clone();
    let cfg = ModelConfig::load(run.join("config.json")).expect("config.json in the run dir");
    let model = cfg.init(&dev).load_file(run.join("model.bpk"));
    let raw = args.iter().position(|a| a == "--raw").map(|i| PathBuf::from(&args[i + 1]));
    if let Some(d) = &raw {
        std::fs::create_dir_all(d).expect("raw dir");
    }
    let mut q = Q8 { path: vec![], dump: args.iter().any(|a| a == "--dump"), rounded: 0, raw };
    let model = model.map(&mut q);
    std::fs::create_dir_all(&out).expect("out dir");
    model.save_file(out.join("model.bpk")).expect("write model.bpk");
    println!("rounded {} matrices -> {}", q.rounded, out.join("model.bpk").display());
}
