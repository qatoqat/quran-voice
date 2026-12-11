//! qv's data and nn-train path without Burn, for Kaggle (std, qv-data, qv-nn, qv-nn-gpu):
//!   qv-gpu-train prep-verses --out-dir D --reference R SHARD.parquet...   shards with chapter and verse columns
//!   qv-gpu-train base --out B.qvw STEM...           mel normalization over prepared shards, for `init --norm-from B`
//!   qv-gpu-train prep --out-dir D [--reference R] [--max-secs 40] [--text-col text] [--reciter-col reciter]
//!                [--labels a,b] SHARD.parquet...    feature shards (qv prep)
//!   qv-gpu-train prep-dir DIR --reciter R --out STEM   a shard from per-ayah files sssaaa.<ext> (qv prep-dir)
//!   qv-gpu-train fetch-site --out-dir D [--count 700] FOLDER...   everyayah.com folders (qv fetch-site)
//!   qv-gpu-train bench-list [--out F]               the bench reciters from data/, for --bench-list
//!   qv-gpu-train data [DATA]                        the X6 table (nn-train --data-only)
//!   qv-gpu-train batches --out DIR [--from G] [--n N] [--export-step] [DATA]   batches as .qvw
//!   qv-gpu-train loader-bench [--producers 1,2,3,4] [--batches N] [--from G] [DATA]   loader rows/s
//!   qv-gpu-train train --dir D [--device cpu|cuda[:N]|sim] [--path tc|simt] [nn-train flags] [DATA]
//!                [--mask wide:64:31 --up aligned] [--kd W --teacher T.qvw --kd-lag L --kd-delay D]
//!   qv-gpu-train init --out F --norm-from W.qvw [--d 384 --heads 8 --ff 1536 ...]   a from-scratch .qvw
//!   qv-gpu-train average --out F CKPT...            the mean of checkpoints' weights
//!   qv-gpu-train meta W.qvw [KEY]                   a checkpoint's meta
//!   qv-gpu-train verify --weights W.qvw [--device cuda:0] [DATA]   qv-nn vs device forward, finite
//! DATA: qv train's data flags (--max-frames, --seed, --tempo, --room-aug, ...; its Burn-only flags are
//! accepted and ignored), --dirs (default the X6 list), --bench-list F (bench reciters from a file
//! instead of data/), and --init W.qvw or --norm norm.json|W.qvw for the fbank normalization.

mod bench;
mod ckpt;
mod cmds;
mod teach;
mod train;

use anyhow::Result;
use qv_data::args::SWITCHES;
use qv_data::Flags;
use std::process::ExitCode;

const OWN_SWITCHES: [&str; 3] = ["export-step", "data-only", "sync-steps"];

fn run(cmd: &str, f: &Flags) -> Result<()> {
    match cmd {
        "prep" => cmds::prep(f),
        "prep-verses" => cmds::prep_verses(f),
        "base" => cmds::base(f),
        "prep-dir" => cmds::prep_dir(f),
        "fetch-site" => cmds::fetch_site(f),
        "bench-list" => cmds::bench_list(f),
        "data" => cmds::data(f),
        "batches" => cmds::batches(f),
        "loader-bench" => bench::run(f),
        "train" => train::run(f),
        "init" => teach::init(f),
        "average" => teach::average(f),
        "meta" => teach::meta(f),
        "verify" => teach::verify(f),
        _ => anyhow::bail!("unknown command {cmd:?}; see the top of crates/qv-gpu-train/src/main.rs"),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else {
        eprintln!("usage: qv-gpu-train prep|prep-verses|base|prep-dir|fetch-site|bench-list|data|batches|loader-bench|train|init|average|meta|verify ...");
        return ExitCode::from(2);
    };
    let switches: Vec<&str> = SWITCHES.iter().chain(&OWN_SWITCHES).copied().collect();
    let r = Flags::parse(&args[1..], &switches).and_then(|f| run(&cmd, &f));
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("qv-gpu-train {cmd}: {e:#}");
            ExitCode::FAILURE
        }
    }
}
