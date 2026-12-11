use super::*;
use crate::check::{grad_check, randn};
use crate::ops::softmax::{log_softmax_bwd, log_softmax_fwd};
use crate::ops::{Cx, Seg, packed};

fn log_softmax(z: &[f64], c: usize) -> Vec<f64> {
    let mut y = vec![0.0; z.len()];
    log_softmax_fwd(&Cx::serial(), z, c, &mut y);
    y
}

fn logits(t: usize, c: usize) -> Vec<f64> {
    (0..t * c).map(|i| ((i * 7919) % 13) as f64 / 7.0 - 0.8).collect()
}

/// Brute force over all alignments of a tiny problem.
fn brute(lp: &[f64], t: usize, c: usize, target: &[u8], lambda: f64) -> f64 {
    let mid = (t as f64 - 1.0) / 2.0;
    let mut total = 0f64;
    let mut path = vec![0usize; t];
    loop {
        let (mut collapsed, mut w, mut prev) = (Vec::new(), 0f64, 0);
        for (f, &k) in path.iter().enumerate() {
            if k != 0 && k != prev {
                collapsed.push(k as u8);
                w += lambda * (mid - f as f64);
            }
            prev = k;
            w += lp[f * c + k];
        }
        if collapsed == target {
            total += w.exp();
        }
        let mut i = 0;
        loop {
            if i == t {
                return -total.ln();
            }
            path[i] += 1;
            if path[i] < c {
                break;
            }
            path[i] = 0;
            i += 1;
        }
    }
}

/// Every split of the frames from `from` into a lead, a strictly aligned middle and a trail.
fn brute_edges(lp: &[f64], t: usize, c: usize, target: &[u8], from: usize) -> f64 {
    let mut total = 0f64;
    for a in from..t {
        for b in a + 1..=t {
            total += (-brute(&lp[a * c..b * c], b - a, c, target, 0.0)).exp();
        }
    }
    -total.ln()
}

#[test]
fn matches_brute_force() {
    let (t, c) = (6, 4);
    let lp = log_softmax(&logits(t, c), c);
    for target in [vec![1u8, 2], vec![2, 2, 1], vec![3]] {
        for lambda in [0.0, 0.3] {
            let mut g = vec![0f64; t * c];
            let nll = occupancies(&lp, t, c, &target, lambda, 1.0, Some(&mut g), Edges::default()).unwrap();
            assert!((nll - brute(&lp, t, c, &target, lambda)).abs() < 1e-12, "nll {nll}");
            for f in 0..t {
                assert!((g[f * c..(f + 1) * c].iter().sum::<f64>() - 1.0).abs() < 1e-12);
            }
        }
        let free = Edges { from: 1, free: true };
        let mut g = vec![0f64; (t - 1) * c];
        let nll = occupancies(&lp, t, c, &target, 0.0, 1.0, Some(&mut g), free).unwrap();
        assert!((nll - brute_edges(&lp, t, c, &target, 1)).abs() < 1e-12, "free nll {nll}");
    }
    // An offset is plain CTC on the frames after it.
    let mut g = vec![0f64; 4 * c];
    let nll = occupancies(&lp, t, c, &[1, 2], 0.0, 1.0, Some(&mut g), Edges { from: 2, free: false }).unwrap();
    let mut rest = vec![0f64; 4 * c];
    assert_eq!(nll, occupancies(&lp[2 * c..], 4, c, &[1, 2], 0.0, 1.0, Some(&mut rest), Edges::default()).unwrap());
    assert_eq!(g, rest);
    assert_eq!(viterbi_onsets(&lp, t, c, &[3u8]).map(|v| v.len()), Some(1));
    assert!(occupancies::<f64>(&lp, 2, c, &[1, 1, 1], 0.0, 1.0, None, Edges::default()).is_none());
}

fn case<T: Real>() {
    let c = 5;
    let segs = packed(&[9, 6, 3, 10]);
    let rows = 28;
    let (t1, t2, t3) = ([1u8, 2, 2], [3u8, 4], [1u8, 1, 1]);
    let items = [
        CtcItem { rows: segs[0], target: &t1, edges: Edges::default(), weight: 0.5 },
        CtcItem { rows: segs[1], target: &t2, edges: Edges { from: 2, free: true }, weight: 1.0 },
        // Three repeats need five frames: infeasible in three, so skipped.
        CtcItem { rows: segs[2], target: &t3, edges: Edges::default(), weight: 1.0 },
        // Two clips of one item: frames 0..4 and 4..10, the second after the first as context.
        CtcItem { rows: Seg { start: segs[3].start, len: 4 }, target: &t2, edges: Edges { from: 0, free: true }, weight: 0.3 },
        CtcItem { rows: segs[3], target: &t1, edges: Edges { from: 4, free: true }, weight: 0.3 },
    ];
    let loss = |cx: &Cx, z: &[T], dz: Option<&mut [T]>| {
        let mut lp = vec![T::ZERO; rows * c];
        log_softmax_fwd(cx, z, c, &mut lp);
        let mut dlp = vec![T::ZERO; rows * c];
        let nll = ctc(cx, &lp, c, &items, Some(&mut dlp));
        assert!(nll[2].is_none() && nll.iter().filter(|v| v.is_some()).count() == 4);
        if let Some(dz) = dz {
            log_softmax_bwd(cx, &lp, c, &dlp, dz);
        }
        vec![T::of(nll.iter().zip(&items).map(|(v, it)| v.unwrap_or(0.0) * it.weight).sum())]
    };
    let fwd = |cx: &Cx, v: &[Vec<T>]| loss(cx, &v[0], None);
    let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
        let mut dz = vec![T::ZERO; rows * c];
        loss(cx, &v[0], Some(&mut dz));
        dz.iter_mut().for_each(|g| *g *= dy[0]);
        vec![dz]
    };
    grad_check("ctc", &[randn(rows * c, 1.5, 71)], &[0], &fwd, &bwd);
}

#[test]
fn ctc_gradients() {
    case::<f64>();
    case::<f32>();
}

#[test]
fn gradient_is_softmax_minus_gamma() {
    let (t, c) = (7, 4);
    let z = randn::<f64>(t * c, 1.0, 3);
    let lp = log_softmax(&z, c);
    let item = CtcItem { rows: Seg { start: 0, len: t }, target: &[2, 1, 3], edges: Edges::default(), weight: 1.0 };
    let mut dlp = vec![0.0; t * c];
    ctc(&Cx::serial(), &lp, c, &[item], Some(&mut dlp));
    let mut dz = vec![0.0; t * c];
    log_softmax_bwd(&Cx::serial(), &lp, c, &dlp, &mut dz);
    for i in 0..t * c {
        assert!((dz[i] - (lp[i].exp() + dlp[i])).abs() < 1e-12, "{i}");
    }
}
