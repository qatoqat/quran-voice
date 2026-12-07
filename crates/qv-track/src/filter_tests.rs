use super::*;
use crate::{Options, Tracker};

fn chain() -> Option<Chain> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    Some(Chain::new(&qv_text::reference::Reference::load(&p).ok()?))
}

fn row(u: Option<u8>) -> [f32; C] {
    let mut lp = [0.002f32.ln(); C];
    match u {
        Some(u) => {
            lp[u as usize] = 0.9f32.ln();
            lp[0] = 0.05f32.ln();
        }
        None => lp[0] = 0.95f32.ln(),
    }
    lp
}

#[test]
fn flow_is_the_trackers_per_position_rule_and_gaps_cut_it() {
    let Some(ch) = chain() else { return };
    let seg = |s: usize, n: usize| (s..s + n).map(Some);
    let (a0, b0) = (ch.word_start[100] as usize, ch.word_start[5000] as usize);
    let pos: Vec<Option<usize>> = [None; 4].into_iter().chain(seg(a0, 40)).chain([None; 4]).chain(seg(b0, 40)).collect();
    let g = Graph::new(&ch, pos.clone());
    let alpha: Vec<f32> = (0..g.len()).map(|i| if pos[i].is_some() { 1.0 / (1 + i % 7) as f32 } else { 0.0 }).collect();
    let p: Vec<f32> = row(Some(ch.unit[a0 + 3])).iter().map(|v| v.exp()).collect();
    let w = Weights { q: 0.8, w_stay: 0.9, adv: 0.7, lt: 0.1, eps: 0.02, opt_skip: 1.0, free_opt: true };
    let em = g.emissions(&p);
    let mut out = vec![0f32; g.len()];
    g.flow(&mut out, &alpha, &em, p[0], &w);
    let emit = |j: usize| p[ch.unit[j] as usize] + if ch.alt[j] > 0 { p[ch.alt[j] as usize] } else { 0.0 };
    for i in 0..g.len() {
        let Some(j) = pos[i] else {
            assert_eq!(out[i], 0.0);
            continue;
        };
        let back = |k: usize| if i >= k && pos[i - k] == Some(j.wrapping_sub(k)) { alpha[i - k] } else { 0.0 };
        let m = emit(j);
        let stay = p[0] + m + w.eps * (1.0 - p[0] - m).max(0.0);
        let o = |k: usize| (1..k).all(|d| i >= d && pos[i - d].is_some_and(|x| ch.opt[x]));
        let s2 = if o(2) { w.opt_skip } else { 0.1 } * w.adv * back(2);
        let s3 = if o(3) { w.opt_skip } else { 0.02 } * w.adv * back(3);
        let s4 = if o(4) { w.adv * back(4) } else { 0.0 };
        let want = (w.temper(stay) * w.w_stay * alpha[i] + w.temper(m) * (w.adv * back(1) + s2 + s3 + s4)) * (1.0 - w.lt);
        assert!((out[i] - want).abs() <= 1e-6 * want.max(1e-6), "position {i}: {} vs {want}", out[i]);
    }
}

#[test]
fn the_tracker_records_each_frames_weights() {
    let Some(ch) = chain() else { return };
    let mut t = Tracker::new(ch.clone(), Options::default());
    for _ in 0..10 {
        t.push(&row(None), 0.0);
    }
    let w = t.weights();
    assert_eq!((w.w_stay, w.adv, w.lt), (1.0, 0.0, 0.0), "silence: no advance and, while searching, no jump");
    assert_eq!((w.eps, w.opt_skip, w.free_opt), (0.02, 1.0, true));
    let start = ch.word_start[ch.loc.iter().position(|&l| l == (36, 2, 1)).unwrap()] as usize;
    t.push(&row(Some(ch.unit[start])), 6.0);
    let w = t.weights();
    assert!(w.adv > 0.0 && w.q > 0.0 && w.lt > 0.0, "{w:?}");
}
