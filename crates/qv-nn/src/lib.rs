//! Std-only building blocks of quran-voice's own trainer and streaming model: aligned buffers and a
//! bump arena, shaped f32 tensors, a persistent thread pool, packed GEMM with runtime ISA dispatch,
//! the model's ops and losses with hand-written backward (generic over f32 and f64, the latter for
//! gradient checks), the assembled Conformer-U-Net with its training loss and step, AdamW, a seeded
//! RNG and a flat checkpoint format.

pub mod buf;
#[cfg(test)]
mod check;
pub mod ckpt;
pub mod gemm;
pub mod loss;
pub mod math;
pub mod model;
pub mod ops;
pub mod optim;
pub mod params;
pub mod pool;
pub mod real;
pub mod rng;
pub mod tensor;

pub use buf::{AVec, Arena};
pub use ckpt::Checkpoint;
pub use gemm::{Batch, Dims, Gemm, Isa, Mat, MatMut, Op, PackedB, Prec};
pub use optim::{AdamW, AdamWConfig};
pub use params::ParamSet;
pub use ops::{Cx, Seg};
pub use pool::Pool;
pub use real::{Real, View};
pub use rng::Rng;
pub use tensor::Tensor;
