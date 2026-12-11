//! A banded model's eval over a recording too long to hold at once: windows of `hop` frames, each run
//! with its receptive field before it (`left_field`) and its lookahead after it, RoPE counted from the
//! window's absolute start. Every frame keeps the bits of the whole-recording forward.

use super::sub::Drop;
use super::{Config, MaskCfg, Net, State, out_frames};
use crate::ops::unet::Up;
use crate::ops::{Cx, Seg};

/// How many 40 ms frames before itself an output frame reads: per 40 ms block its band and its causal
/// conv, per 80 ms block twice its half band and conv, and the pooled pair before the shifted upsample.
pub fn left_field(c: &Config) -> usize {
    let MaskCfg::Band { w, .. } = c.mask else { panic!("windows need the banded mask, not {:?}", c.mask) };
    let k = c.kernel - 1;
    2 * c.n_outer * (w + k) + 2 * c.n_inner * (w / 2 + k) + 2
}

fn windows(net: &Net, cx: &Cx, p: &[f32], x: &[f32], hop: usize, left: usize) -> Vec<f32> {
    let (m, c) = (net.cfg.n_mels, net.cfg.classes);
    let MaskCfg::Band { r, .. } = net.cfg.mask else { panic!("windows need the banded mask") };
    assert_eq!(net.cfg.up, Up::Shifted, "windows need the causal U-Net");
    let rows = x.len() / m;
    let n = out_frames(rows);
    let (hop, left) = (hop.max(2).next_multiple_of(2), left.next_multiple_of(2));
    let mut out = Vec::with_capacity(n * c);
    let mut st = State::eval();
    for s in (0..n).step_by(hop) {
        let (e, a) = ((s + hop).min(n), s.saturating_sub(left));
        let end = (4 * (e + r) + 3).min(rows);
        st.pos0 = a;
        net.forward(cx, p, &x[4 * a * m..end * m], &[Seg { start: 0, len: end - 4 * a }], Drop::OFF, &mut st);
        out.extend_from_slice(&st.lp[(s - a) * c..(e - a) * c]);
    }
    out
}

/// Log-probs rows×classes of `x` (one recording, fbank rows×n_mels), `hop` frames at a time.
pub fn forward_windows(net: &Net, cx: &Cx, p: &[f32], x: &[f32], hop: usize) -> Vec<f32> {
    windows(net, cx, p, x, hop, left_field(&net.cfg))
}

#[cfg(test)]
mod tests {
    use super::super::layout::init_random;
    use super::*;
    use crate::pool::Pool;
    use crate::rng::Rng;

    fn whole(net: &Net, cx: &Cx, p: &[f32], x: &[f32]) -> Vec<f32> {
        let mut st = State::eval();
        net.forward(cx, p, x, &[Seg { start: 0, len: x.len() / net.cfg.n_mels }], Drop::OFF, &mut st);
        st.lp.into_vec()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn windows_keep_the_whole_forwards_bits() {
        for r in [0, 2] {
            let cfg = Config { classes: 6, n_mels: 16, d: 16, heads: 2, ff: 32, kernel: 5, n_outer: 2, n_inner: 2, channels: 4, dropout: 0.0, mask: MaskCfg::Band { w: 6, r, at: 4 }, up: Up::Shifted, rope_f32: true };
            let (net, mut ps) = Net::new(cfg);
            init_random(&mut ps, 4);
            let mut rng = Rng::new(9);
            let x: Vec<f32> = (0..1203 * 16).map(|_| rng.normal()).collect();
            let full = whole(&net, &Cx::serial(), &ps.data, &x);
            assert_eq!(left_field(&cfg), 70);
            assert_eq!(bits(&forward_windows(&net, &Cx::serial(), &ps.data, &x, 32)), bits(&full), "R={r}");
            assert_ne!(bits(&windows(&net, &Cx::serial(), &ps.data, &x, 32, 20)), bits(&full), "too little left context went unnoticed");
        }
    }

    #[test]
    fn gb_shaped_windows_keep_the_bits() {
        let pool = Pool::new(4);
        let cx = Cx::new(Some(&pool));
        let cfg = Config { mask: MaskCfg::Band { w: 64, r: 1, at: 9 }, up: Up::Shifted, ..Config::default() };
        let (net, mut ps) = Net::new(cfg);
        init_random(&mut ps, 8);
        assert_eq!(left_field(&cfg), 1022);
        let mut rng = Rng::new(3);
        let x: Vec<f32> = (0..(4 * 1600 + 6) * 80).map(|_| rng.normal()).collect();
        assert_eq!(bits(&forward_windows(&net, &cx, &ps.data, &x, 300)), bits(&whole(&net, &cx, &ps.data, &x)));
    }
}
