//! Losses over log-probabilities `lp` rows×c (from `ops::softmax::log_softmax_fwd`). Each returns
//! its value and *adds* dL/d(lp) into `dlp`; one `log_softmax_bwd` over the summed `dlp` then gives
//! dL/dz, e.g. weight·(softmax − γ) for CTC and weight·(p_s − p_t) for distillation.

pub mod ce;
pub mod ctc;
pub mod kd;

pub use ce::{Target, ce};
pub use ctc::{CtcItem, Edges, ctc};
pub use kd::{KdSeg, delayed, kd};
