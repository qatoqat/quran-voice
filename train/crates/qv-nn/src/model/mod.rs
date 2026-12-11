//! The Conformer-CTC with a temporal U-Net that qv-model defines (frontend, `n_outer` blocks at
//! 40 ms, average pool, `n_inner` at 80 ms, repeat upsample + skip merge, `n_outer` at 40 ms, head),
//! forward and hand-written backward over packed batches, with chunked attention for G-B parity or
//! a banded causal mask with one bounded lookahead for the frame-synchronous model.

pub mod batch;
mod block;
mod frontend;
#[cfg(test)]
mod horizon;
#[cfg(test)]
mod mask_tests;
pub mod layout;
pub mod loss;
mod net;
pub mod sched;
mod sub;
#[cfg(test)]
mod tests;
pub mod train;
pub mod window;

pub use batch::{Batch, Item};
pub use layout::{NetP, layout};
pub use net::{Net, State};
pub use sub::Drop;

use crate::ckpt::Checkpoint;
use crate::ops::attn::Mask;
use crate::ops::conv2d::out_len;
use crate::ops::unet::Up;
use std::io;

/// Model frames (40 ms) of `rows` fbank rows (10 ms): two valid 3-tap stride-2 convs.
pub fn out_frames(rows: usize) -> usize {
    out_len(out_len(rows))
}

/// The last fbank row (10 ms, 0-based) that output frame `f` of a banded model with `r` frames of
/// lookahead and the shifted U-Net reads: the two convs reach rows 4g..=4g+6 of frame g, every block
/// but the lookahead one is causal, and the shifted upsample feeds frame t from frames ≤ t. Its
/// window ends at 40·(f + r) + 85 ms, the `frame:R` release law.
pub fn last_row(f: usize, r: usize) -> usize {
    4 * (f + r) + 6
}

/// Attention masks of the whole stack, in 40 ms frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskCfg {
    /// G-B's streaming mask: a query sees its chunk and `left` chunks before; the 80 ms blocks use
    /// chunks of ⌊size/2⌋ rows (at least 1) with the same `left`.
    Chunk { size: usize, left: usize },
    /// Keys in [q − w, q] (w/2 at 80 ms); block `at` (0-based over pre, inner, post) also sees `r`
    /// frames ahead.
    Band { w: usize, r: usize, at: usize },
    /// Every key of the segment.
    Full,
    /// Keys in [q − w, q + r] in every block (w/2 and r/2 at 80 ms): an offline teacher's two-sided
    /// context. With w = 64, r = 31 a span is 96 keys (the device's fast attention) and a frame hears
    /// about 6·31 + 6·2·15 ≈ 366 frames (14.6 s) ahead.
    Wide { w: usize, r: usize },
}

impl MaskCfg {
    pub fn for_block(&self, i: usize, inner: bool) -> Mask {
        match *self {
            MaskCfg::Chunk { size, left } => Mask::Chunk { size: if inner { (size / 2).max(1) } else { size }, left },
            MaskCfg::Band { w, r, at } => Mask::Band { left: if inner { w / 2 } else { w }, right: if i == at { r } else { 0 } },
            MaskCfg::Full => Mask::FULL,
            MaskCfg::Wide { w, r } => Mask::Band { left: if inner { w / 2 } else { w }, right: if inner { r / 2 } else { r } },
        }
    }

    /// `band:W:R:AT`, `wide:W:R`, `chunk:S:L` or `full` (a checkpoint's `nn.mask`).
    pub fn text(&self) -> String {
        match *self {
            MaskCfg::Chunk { size, left } => format!("chunk:{size}:{left}"),
            MaskCfg::Band { w, r, at } => format!("band:{w}:{r}:{at}"),
            MaskCfg::Full => "full".into(),
            MaskCfg::Wide { w, r } => format!("wide:{w}:{r}"),
        }
    }

    pub fn parse(s: &str) -> Result<MaskCfg, String> {
        let f: Vec<&str> = s.split(':').collect();
        let n = |i: usize| f.get(i).and_then(|v| v.parse::<usize>().ok()).ok_or_else(|| format!("mask {s:?}: band:W:R:AT, wide:W:R, chunk:S:L or full"));
        Ok(match (f[0], f.len()) {
            ("chunk", 3) => MaskCfg::Chunk { size: n(1)?, left: n(2)? },
            ("band", 4) => MaskCfg::Band { w: n(1)?, r: n(2)?, at: n(3)? },
            ("wide", 3) => MaskCfg::Wide { w: n(1)?, r: n(2)? },
            ("full", 1) => MaskCfg::Full,
            _ => return Err(n(99).unwrap_err()),
        })
    }

    /// Whether a frame reads only rows up to `last_row(f, R)` (the banded mask): what streams.
    pub fn causal(&self) -> bool {
        matches!(self, MaskCfg::Band { .. })
    }
}

pub fn up_text(u: Up) -> &'static str {
    match u {
        Up::Aligned => "aligned",
        Up::Shifted => "shifted",
    }
}

pub fn parse_up(s: &str) -> Result<Up, String> {
    match s {
        "aligned" => Ok(Up::Aligned),
        "shifted" => Ok(Up::Shifted),
        _ => Err(format!("up {s:?}: aligned or shifted")),
    }
}

/// The masks a checkpoint was trained with (`nn.mask`, `nn.up`), when it says.
pub fn masks_of(ck: &Checkpoint) -> Result<Option<(MaskCfg, Up)>, String> {
    match (ck.meta("nn.mask"), ck.meta("nn.up")) {
        (Some(m), Some(u)) => Ok(Some((MaskCfg::parse(m)?, parse_up(u)?))),
        _ => Ok(None),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub classes: usize,
    pub n_mels: usize,
    pub d: usize,
    pub heads: usize,
    pub ff: usize,
    pub kernel: usize,
    pub n_outer: usize,
    pub n_inner: usize,
    pub channels: usize,
    pub dropout: f64,
    pub mask: MaskCfg,
    pub up: Up,
    /// RoPE tables in Burn's f32 arithmetic (what G-B was trained with) instead of exact angles.
    pub rope_f32: bool,
}

impl Default for Config {
    /// G-B's shapes and its live attention (chunk 8, 8 chunks left).
    fn default() -> Config {
        Config {
            classes: 36,
            n_mels: 80,
            d: 192,
            heads: 4,
            ff: 768,
            kernel: 15,
            n_outer: 3,
            n_inner: 6,
            channels: 64,
            dropout: 0.1,
            mask: MaskCfg::Chunk { size: 8, left: 8 },
            up: Up::Aligned,
            rope_f32: true,
        }
    }
}

const KEYS: [&str; 10] = ["num_classes", "n_mels", "d_model", "heads", "d_ff", "kernel", "n_outer", "n_inner", "sub_channels", "dropout"];

impl Config {
    pub fn blocks(&self) -> usize {
        2 * self.n_outer + self.n_inner
    }

    /// Frequency bins after the two convs.
    pub fn f_sub(&self) -> usize {
        out_len(out_len(self.n_mels))
    }

    /// Shapes from a checkpoint's `model.*` meta (qv-model's config.json keys); masks and the
    /// rest keep their defaults.
    pub fn from_meta(ck: &Checkpoint) -> io::Result<Config> {
        let get = |k: &str| -> io::Result<f64> {
            let v = ck.meta(&format!("model.{k}")).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("no model.{k}")))?;
            v.parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("model.{k}={v}: {e}")))
        };
        let u = |k: &str| get(k).map(|v| v as usize);
        Ok(Config {
            classes: u(KEYS[0])?,
            n_mels: u(KEYS[1])?,
            d: u(KEYS[2])?,
            heads: u(KEYS[3])?,
            ff: u(KEYS[4])?,
            kernel: u(KEYS[5])?,
            n_outer: u(KEYS[6])?,
            n_inner: u(KEYS[7])?,
            channels: u(KEYS[8])?,
            dropout: get(KEYS[9])?,
            ..Config::default()
        })
    }

    pub fn to_meta(&self, ck: &mut Checkpoint) {
        let vals = [self.classes, self.n_mels, self.d, self.heads, self.ff, self.kernel, self.n_outer, self.n_inner, self.channels];
        for (k, v) in KEYS.iter().zip(vals) {
            ck.set_meta(&format!("model.{k}"), v);
        }
        ck.set_meta("model.dropout", self.dropout);
    }
}
