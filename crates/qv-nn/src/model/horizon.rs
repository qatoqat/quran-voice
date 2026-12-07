//! No future leakage beyond R: in a banded model with the shifted U-Net, output frame f is a function
//! of fbank rows 0..=last_row(f, R) alone, bit for bit. Rows after it may change or be missing (the
//! streaming case: the forward over the prefix that has arrived) and frame f keeps its bits; the row
//! at the horizon itself changes it, so the bound is tight.

use super::layout::init_random;
use super::sub::Drop;
use super::*;
use crate::ops::{Cx, Seg};
use crate::pool::Pool;
use crate::rng::Rng;

fn lp(net: &Net, cx: &Cx, p: &[f32], x: &[f32]) -> Vec<f32> {
    let mut st = State::eval();
    net.forward(cx, p, x, &[Seg { start: 0, len: x.len() / net.cfg.n_mels }], Drop::OFF, &mut st);
    st.lp.into_vec()
}

/// Frames whose bits change when rows after their horizon change or are cut, and frames that the row
/// at the horizon leaves unchanged, over `frames` (all when empty).
fn check(net: &Net, cx: &Cx, p: &[f32], rows: usize, r: usize, frames: &[usize], seed: u64) -> (Vec<usize>, Vec<usize>) {
    let (m, k) = (net.cfg.n_mels, net.cfg.classes);
    let mut rng = Rng::new(seed);
    let x: Vec<f32> = (0..rows * m).map(|_| rng.normal()).collect();
    let full = lp(net, cx, p, &x);
    let n = full.len() / k;
    assert_eq!(n, out_frames(rows));
    let all: Vec<usize> = if frames.is_empty() { (0..n).collect() } else { frames.to_vec() };
    let (mut leaks, mut loose) = (Vec::new(), Vec::new());
    let row = |v: &[f32], f: usize| v[f * k..(f + 1) * k].iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for &f in &all {
        let last = last_row(f, r);
        let want = row(&full, f);
        let mut y = x.clone();
        y[((last + 1).min(rows)) * m..].iter_mut().for_each(|v| *v = 3.0 * rng.normal());
        let cut = &x[..((last + 1).min(rows)) * m];
        if row(&lp(net, cx, p, &y), f) != want || row(&lp(net, cx, p, cut), f) != want {
            leaks.push(f);
        }
        if last < rows {
            let mut z = x.clone();
            z[last * m..(last + 1) * m].iter_mut().for_each(|v| *v += 1.0);
            if row(&lp(net, cx, p, &z), f) == want {
                loose.push(f);
            }
        }
    }
    (leaks, loose)
}

#[test]
fn small_banded_model_reads_nothing_past_its_horizon() {
    for r in [0, 1, 2, 3] {
        let cfg = Config { classes: 6, n_mels: 16, d: 16, heads: 2, ff: 32, kernel: 5, n_outer: 2, n_inner: 2, channels: 4, dropout: 0.0, mask: MaskCfg::Band { w: 6, r, at: 4 }, up: Up::Shifted, rope_f32: true };
        let (net, mut ps) = Net::new(cfg);
        init_random(&mut ps, 11 + r as u64);
        for rows in [150, 153] {
            let (leaks, loose) = check(&net, &Cx::serial(), &ps.data, rows, r, &[], 5);
            assert!(leaks.is_empty(), "R={r}, {rows} rows: frames {leaks:?} read past their horizon");
            assert!(loose.is_empty(), "R={r}, {rows} rows: frames {loose:?} ignore the row at their horizon");
        }
    }
}

#[test]
fn aligned_unet_leaks_and_the_check_sees_it() {
    let cfg = Config { classes: 6, n_mels: 16, d: 16, heads: 2, ff: 32, kernel: 5, n_outer: 2, n_inner: 2, channels: 4, dropout: 0.0, mask: MaskCfg::Band { w: 6, r: 0, at: 4 }, up: Up::Aligned, rope_f32: true };
    let (net, mut ps) = Net::new(cfg);
    init_random(&mut ps, 2);
    let (leaks, _) = check(&net, &Cx::serial(), &ps.data, 150, 0, &[], 6);
    assert!(leaks.len() > 10 && leaks.iter().all(|f| f % 2 == 0), "aligned U-Net leaks at {leaks:?}");
}

#[test]
fn gb_shaped_model_reads_nothing_past_its_horizon() {
    let pool = Pool::new(4);
    let cx = Cx::new(Some(&pool));
    for r in [1, 2] {
        let cfg = Config { mask: MaskCfg::Band { w: 64, r, at: 9 }, up: Up::Shifted, ..Config::default() };
        let (net, mut ps) = Net::new(cfg);
        init_random(&mut ps, 21);
        let frames = [0, 1, 2, 5, 16, 31, 32, 33, 47, 64, 65, 66, 68, 70];
        let (leaks, loose) = check(&net, &cx, &ps.data, 290, r, &frames, 9);
        assert!(leaks.is_empty() && loose.is_empty(), "R={r}: leaks {leaks:?}, loose {loose:?}");
    }
}
