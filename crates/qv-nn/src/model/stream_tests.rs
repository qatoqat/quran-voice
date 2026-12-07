//! The frame-by-frame stream keeps the whole forward's bits, at every lookahead and frame parity.

use super::layout::init_random;
use super::stream::Stream;
use super::sub::Drop;
use super::*;
use crate::ops::{Cx, Seg};
use crate::rng::Rng;

fn whole(net: &Net, p: &[f32], x: &[f32]) -> Vec<u32> {
    let mut st = State::eval();
    net.forward(&Cx::serial(), p, x, &[Seg { start: 0, len: x.len() / net.cfg.n_mels }], Drop::OFF, &mut st);
    st.lp.iter().map(|v| v.to_bits()).collect()
}

/// Frames of the stream (and when each came out, in fbank rows) over `rows` random rows, RoPE's table `table` frames.
fn streamed(net: &Net, p: &[f32], x: &[f32], table: usize) -> (Vec<u32>, Vec<usize>) {
    let m = net.cfg.n_mels;
    let mut s = Stream::new(net, p, Cx::serial(), table);
    let (mut out, mut at) = (Vec::new(), Vec::new());
    for (i, row) in x.chunks_exact(m).enumerate() {
        for f in s.push(row) {
            out.extend(f.iter().map(|v| v.to_bits()));
            at.push(i);
        }
    }
    out.extend(s.finish_all().iter().flatten().map(|v| v.to_bits()));
    (out, at)
}

fn check(cfg: Config, rows: usize, seed: u64) {
    check_table(cfg, rows, seed, rows);
}

fn check_table(cfg: Config, rows: usize, seed: u64, table: usize) {
    let MaskCfg::Band { r, .. } = cfg.mask else { unreachable!() };
    let (net, mut ps) = Net::new(cfg);
    init_random(&mut ps, seed);
    let mut rng = Rng::new(seed + 1);
    let x: Vec<f32> = (0..rows * cfg.n_mels).map(|_| rng.normal()).collect();
    let (got, at) = streamed(&net, &ps.data, &x, table);
    assert!(got == whole(&net, &ps.data, &x), "R={r}, {rows} rows: the stream differs from the whole forward");
    assert!(at.iter().enumerate().all(|(f, &i)| i == last_row(f, r)), "R={r}: frames come out at the row of their horizon");
}

#[test]
fn small_stream_keeps_the_whole_forwards_bits() {
    for r in [0, 1, 2, 3] {
        let cfg = Config { classes: 6, n_mels: 16, d: 16, heads: 2, ff: 32, kernel: 5, n_outer: 2, n_inner: 2, channels: 4, dropout: 0.0, mask: MaskCfg::Band { w: 6, r, at: 4 }, up: Up::Shifted, rope_f32: true };
        for rows in [150, 153, 157] {
            check(cfg, rows, 3 + r as u64);
        }
    }
}

#[test]
fn gb_shaped_stream_keeps_the_bits() {
    for r in [0, 2] {
        check(Config { mask: MaskCfg::Band { w: 64, r, at: 9 }, up: Up::Shifted, ..Config::default() }, 1203, 9);
    }
}

#[test]
fn positions_past_the_rope_table_keep_the_bits() {
    for rope_f32 in [true, false] {
        let cfg = Config { classes: 6, n_mels: 16, d: 16, heads: 2, ff: 32, kernel: 5, n_outer: 2, n_inner: 2, channels: 4, dropout: 0.0, mask: MaskCfg::Band { w: 6, r: 1, at: 4 }, up: Up::Shifted, rope_f32 };
        check_table(cfg, 1403, 5, 1);
    }
}
