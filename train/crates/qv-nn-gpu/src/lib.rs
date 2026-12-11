//! Std-only CUDA path for qv-nn's trainer. `cuda` loads libcuda.so.1 with dlopen and wraps the
//! driver API; `ptx` builds PTX text from Rust; `kern` emits the kernels (fp16 tensor-core GEMM
//! for sm_75, fp32 SIMT GEMM for sm_60 and up, and every model op forward and backward in qv-nn's
//! operation order); `gemm` and `op` are their host side over device spans (`dev`); `net` is the
//! whole network and `train` a training step with qv-nn's API; `sim` interprets the emitted PTX so
//! all of it is tested without a GPU; `exec` runs the same host code on either; `validate*` hold
//! the checks against qv-nn that the tests and `qv-nn-gpu` share.

pub mod cuda;
pub mod dev;
pub mod error;
pub mod exec;
pub mod finetune;
pub mod gemm;
pub mod kern;
pub mod net;
pub mod op;
pub mod prec;
pub mod ptx;
pub mod sim;
pub mod train;
pub mod validate;
pub mod validate_ctc;
pub mod validate_ew;
pub mod validate_model;
pub mod validate_ops;
pub mod validate_seq;
pub mod validate_taps;

pub use error::{Error, Result};
pub use exec::{Buf, Exec, Gpu};
pub use gemm::{DMat, Gemm, Path, Scales, Split};
pub use kern::Arch;
pub use prec::{Prec, Role};
pub use sim::Sim;
