//! Device validation for Kaggle (and locally with --sim, on the PTX interpreter):
//!   qv-nn-gpu info                         device, driver, memory, JIT log, per-kernel registers
//!   qv-nn-gpu jit                          JIT every kernel as its own module: registers, local
//!                                          (spill) bytes and shared bytes, or each failure's log
//!   qv-nn-gpu check [--sim] [--quick|--big] every GEMM form and path, elementwise and reductions
//!                                          against qv-nn's CPU reference; exit 1 on a failure
//!   qv-nn-gpu bench [--sim] [--reps N]     GEMM TFLOP/s at the model's shapes
//!   qv-nn-gpu parity W.qvw POST.qvw [--crop ROWS]  G-B forward vs qv-nn's CPU forward and Burn's posteriors
//!   qv-nn-gpu step W.qvw STEP.qvw          one training step vs qv-nn's Trainer; determinism
//!   qv-nn-gpu taps W.qvw POST.qvw STEP.qvw [--crop ROWS]  tensor-core error per layer and policy
//!   qv-nn-gpu finetune W.qvw B.qvw... [--steps N] [--rows N] [--pseudo POST.qvw]  loss-curve A/B
//!   qv-nn-gpu train-bench W.qvw B.qvw... [--rows 12000,32000,64000] [--steps N] [--split N] [--band] [--host-ctc]
//!                                          training-step throughput and a per-kernel-class profile
//!   qv-nn-gpu tiny-fixtures DIR            tiny weights and a step dump, to smoke-test step/train-bench
//! `--path simt|tc|both` picks the GEMM path of parity, step and train-bench (default: both where
//! the device has tensor cores).
//!   qv-nn-gpu ptx DIR                      write sm_60.ptx and sm_75.ptx (for an offline ptxas)
//! `--device N` picks the GPU (default 0).

mod bench;
mod finetune;
mod model;
mod taps;
mod train_bench;

use qv_nn_gpu::cuda::{api::Driver, module::Module};
use qv_nn::Cx;
use qv_nn::model::{Drop, MaskCfg};
use qv_nn::ops::unet::Up;
use qv_nn_gpu::validate::{cases, run_case};
use qv_nn_gpu::validate_model::{kd_parity, net_parity, step_parity, tiny, tiny_batch, trainer_parity, weights};
use qv_nn_gpu::{Arch, Exec, Gpu, Path, Result, Sim, kern, validate_ctc, validate_ew, validate_ops, validate_seq};
use std::process::ExitCode;

struct Opts {
    sim: bool,
    quick: bool,
    big: bool,
    reps: usize,
    device: usize,
}

fn opts(args: &[String]) -> Opts {
    let val = |k: &str, d: usize| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(d);
    Opts { sim: args.iter().any(|a| a == "--sim"), quick: args.iter().any(|a| a == "--quick"), big: args.iter().any(|a| a == "--big"), reps: val("--reps", 20), device: val("--device", 0) }
}

fn exec(o: &Opts) -> Result<Box<dyn Exec>> {
    Ok(if o.sim { Box::new(Sim::new(Arch::Sm75)?) } else { Box::new(Gpu::open(o.device)?) })
}

fn info(o: &Opts) -> Result<()> {
    let g = Gpu::open(o.device)?;
    let i = &g.drv.info;
    let (free, total) = g.drv.mem_info()?;
    println!("device      {} (sm_{}{}), {} SMs, {} MHz, mem {} MHz × {} bit, L2 {} KB", i.name, i.cc.0, i.cc.1, i.sms, i.clock_khz / 1000, i.mem_clock_khz / 1000, i.bus_bits, i.l2_bytes / 1024);
    println!("driver      CUDA {}.{}", i.driver / 1000, i.driver % 1000 / 10);
    println!("memory      {:.0} MiB free of {:.0} MiB; {} B shared per block", free as f64 / 1048576.0, total as f64 / 1048576.0, i.smem_per_block);
    println!("module      {:?}, {} kernels", g.arch, g.funcs.len());
    let mut names: Vec<&String> = g.funcs.keys().collect();
    names.sort();
    for n in names {
        let (f, k) = &g.funcs[n];
        println!("  {n:<18} regs {:>3}  local {:>5} B  smem {:>6} B  block {}", f.regs, f.local_bytes, f.smem_bytes, k.block);
    }
    println!("jit log:\n{}", g.jit_log.trim_end());
    Ok(())
}

fn jit(o: &Opts) -> Result<bool> {
    let drv = Driver::open(o.device)?;
    let (major, minor) = drv.info.cc;
    let arch = Arch::from_cc(major, minor).ok_or_else(|| qv_nn_gpu::Error::Invalid(format!("sm_{major}{minor} unsupported")))?;
    let mut ok = true;
    for k in kern::all(arch) {
        match Module::load(&drv, &kern::module(arch, std::slice::from_ref(&k))).and_then(|(m, _)| m.func(&k.name)) {
            Ok(f) => println!("ok   {:<18} regs {:>3}  local {:>5} B  smem {:>6} B", k.name, f.regs, f.local_bytes, f.smem_bytes),
            Err(e) => {
                ok = false;
                println!("FAIL {}: {e}", k.name);
            }
        }
    }
    Ok(ok)
}

fn check(o: &Opts) -> Result<bool> {
    let e = exec(o)?;
    let mut fails = 0;
    let paths: &[Path] = if e.arch().has_mma() { &[Path::Simt, Path::Tc] } else { &[Path::Simt] };
    let gemm_paths: &[Path] = if e.arch().has_mma() { &[Path::Simt, Path::Tc, Path::Tc3] } else { &[Path::Simt] };
    for &p in gemm_paths {
        for (i, c) in cases(p, o.big || (!o.sim && !o.quick)).iter().enumerate() {
            let out = run_case(e.as_ref(), c, i as u64)?;
            fails += !out.ok as usize;
            let split = c.split.map_or(String::new(), |s| format!(" split {s}")) + if c.scaled { " scaled" } else { "" } + if c.amax { " amax" } else { "" };
            println!(
                "{} {:?} {:?}{:?} {}x{}x{} ×{} acc {} pad {}{split}: max err {:.2e}, ratio {:.3}",
                if out.ok { "PASS" } else { "FAIL" },
                p,
                c.ta,
                c.tb,
                c.m,
                c.n,
                c.k,
                c.count,
                c.acc as u8,
                c.pad,
                out.max_err,
                out.ratio
            );
        }
    }
    let scale = if o.sim { 1 } else { 100 };
    let mut rest = validate_ew::elementwise(e.as_ref(), 1000 * scale)?;
    rest.extend(validate_ew::reductions(e.as_ref(), scale)?);
    for (name, ok) in rest {
        fails += !ok as usize;
        println!("{} {name} (bitwise)", if ok { "PASS" } else { "FAIL" });
    }
    fails += model::print_reports("device CTC", &validate_ctc::ctc(e.as_ref())?, true);
    for &p in paths {
        let mut r = validate_ops::pointwise(e.as_ref(), p)?;
        r.extend(validate_seq::sequence(e.as_ref(), p)?);
        fails += model::print_reports(&format!("op {p:?}"), &r, true);
        for (mask, up) in [(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned), (MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted), (MaskCfg::Wide { w: 3, r: 2 }, Up::Aligned)] {
            let cfg = tiny(mask, up);
            let b = tiny_batch(cfg.n_mels, cfg.classes);
            let r = net_parity(e.as_ref(), &Cx::serial(), p, cfg, &weights(&cfg, 3), &b.feats, &b.segs(), Drop { p: 0.1, seed: 4 }, 0.01)?;
            fails += model::print_reports(&format!("tiny net {p:?} {mask:?}"), &r, false);
        }
        let cfg = tiny(MaskCfg::Chunk { size: 2, left: 1 }, Up::Aligned);
        let b = tiny_batch(cfg.n_mels, cfg.classes);
        if p == Path::Simt {
            fails += model::print_reports("tiny step bitwise", &step_parity(e.as_ref(), &Cx::serial(), cfg, &weights(&cfg, 5), &b, 1e-3, 1.0, Drop { p: 0.1, seed: 6 })?, false);
        }
        fails += model::print_reports(&format!("tiny trainer {p:?}"), &trainer_parity(e.as_ref(), None, p, cfg, &weights(&cfg, 5), &b, 1e-3, 1.0)?, false);
        let kd = qv_nn::model::loss::Kd { weight: 0.5, lag: 2, delay: 1 };
        let (sc, tc) = (tiny(MaskCfg::Band { w: 3, r: 1, at: 2 }, Up::Shifted), tiny(MaskCfg::Wide { w: 3, r: 2 }, Up::Aligned));
        fails += model::print_reports(&format!("tiny kd step {p:?}"), &kd_parity(e.as_ref(), p, sc, &weights(&sc, 5), tc, &weights(&tc, 6), &b, kd)?, false);
    }
    println!("{}", if fails == 0 { "all checks passed".to_string() } else { format!("{fails} checks FAILED") });
    Ok(fails == 0)
}

fn paths_of(args: &[String], e: &dyn Exec) -> Vec<Path> {
    let v = args.iter().position(|a| a == "--path").and_then(|i| args.get(i + 1)).map_or("both", String::as_str);
    match v {
        "simt" => vec![Path::Simt],
        "tc" => vec![Path::Tc],
        _ if e.arch().has_mma() => vec![Path::Simt, Path::Tc],
        _ => vec![Path::Simt],
    }
}

/// Positional arguments after the subcommand (flags and their values skipped).
fn files(args: &[String]) -> Vec<String> {
    let mut v = vec![];
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        if a.starts_with("--") {
            if !matches!(a.as_str(), "--sim" | "--quick" | "--big" | "--band" | "--host-ctc") {
                it.next();
            }
        } else {
            v.push(a.clone());
        }
    }
    v
}

fn fixtures(o: &Opts, args: &[String]) -> std::result::Result<bool, Box<dyn std::error::Error>> {
    let e = exec(o)?;
    let paths = paths_of(args, e.as_ref());
    let f = files(args);
    let need = |n: usize| if f.len() < n { Err(format!("{} needs {n} files", args[0])) } else { Ok(()) };
    let list = |k: &str, d: &str| -> Vec<usize> { args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map_or(d, |v| v.as_str()).split(',').filter_map(|v| v.parse().ok()).collect() };
    match args[0].as_str() {
        "parity" => need(2).map_err(Into::into).and_then(|_| model::parity(e.as_ref(), &f[0], &f[1], &paths, list("--crop", "").first().copied())),
        "step" => need(2).map_err(Into::into).and_then(|_| model::step(e.as_ref(), &f[0], &f[1], &paths)),
        "finetune" => {
            need(2)?;
            let post = args.iter().position(|a| a == "--pseudo").and_then(|i| args.get(i + 1)).map(String::as_str);
            finetune::run(e.as_ref(), &f[0], &f[1..], list("--steps", "300")[0], list("--rows", "12000")[0], post, list("--windows", "48")[0])
        }
        "taps" => need(3).map_err(Into::into).and_then(|_| taps::run(e.as_ref(), &f[0], &f[1], &f[2], list("--crop", "").first().copied())),
        _ => {
            need(2)?;
            let split = list("--split", "1024").first().copied().filter(|&s| s > 0);
            let steps = list("--steps", "5")[0];
            let band = args.iter().any(|a| a == "--band");
            let host_ctc = args.iter().any(|a| a == "--host-ctc");
            train_bench::run(e.as_ref(), &f[0], &f[1..], &list("--rows", "12000,32000,64000"), steps, &paths, split, band, host_ctc).map(|_| true)
        }
    }
}

fn ptx(dir: &str) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|e| qv_nn_gpu::Error::Invalid(e.to_string()))?;
    for arch in [Arch::Sm60, Arch::Sm75] {
        let path = format!("{dir}/{}.ptx", arch.target());
        std::fs::write(&path, kern::module(arch, &kern::all(arch))).map_err(|e| qv_nn_gpu::Error::Invalid(e.to_string()))?;
        println!("wrote {path}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let o = opts(&args);
    let r = match args.first().map(String::as_str) {
        Some("info") => info(&o).map(|_| true),
        Some("jit") => jit(&o),
        Some("check") => check(&o),
        Some("bench") => exec(&o).and_then(|e| bench::run(e.as_ref(), o.sim, o.reps)).map(|_| true),
        Some("ptx") => ptx(args.get(1).map_or("ptx", String::as_str)).map(|_| true),
        Some("tiny-fixtures") => {
            return match model::tiny_fixtures(args.get(1).map_or("tiny", String::as_str)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Some("parity" | "step" | "taps" | "finetune" | "train-bench") => {
            return match fixtures(&o, &args) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("error: {e}");
                    let nodrv = e.downcast_ref::<qv_nn_gpu::Error>().is_some_and(|e| matches!(e, qv_nn_gpu::Error::NoDriver(_)));
                    ExitCode::from(if nodrv { 3 } else { 1 })
                }
            };
        }
        _ => {
            eprintln!("usage: qv-nn-gpu info | jit | check [--sim] [--quick|--big] | bench [--sim] [--reps N] | ptx DIR | parity W POST | step W STEP | train-bench W B... [--rows ..] [--steps N] [--split N] [--band]  [--path simt|tc|both] [--device N]");
            return ExitCode::from(2);
        }
    };
    match r {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(if matches!(e, qv_nn_gpu::Error::NoDriver(_)) { 3 } else { 1 })
        }
    }
}
