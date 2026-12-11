use super::*;
use crate::check::{grad_check, randn};
use crate::ops::packed;

fn run<T: Real>(cx: &Cx, at: &Attn, segs: &[Seg], qkv: &[T]) -> (Vec<T>, Saved<T>) {
    let rows = qkv.len() / (3 * at.d);
    let rope = Rope::new(at.dh(), 64);
    let (mut out, mut s) = (vec![T::ZERO; rows * at.d], Saved::default());
    at.fwd(cx, qkv, segs, &rope, &mut out, &mut s);
    (out, s)
}

fn grads<T: Real>(cx: &Cx, at: &Attn, segs: &[Seg], qkv: &[T], dy: &[T]) -> Vec<T> {
    let rope = Rope::new(at.dh(), 64);
    let (_, s) = run(cx, at, segs, qkv);
    let mut dq = vec![T::ZERO; qkv.len()];
    at.bwd(cx, qkv, segs, &rope, &s, dy, &mut dq);
    dq
}

fn case<T: Real>() {
    let segs = packed(&[7, 12, 1, 5]);
    let masks = [Mask::Band { left: 3, right: 0 }, Mask::Band { left: 2, right: 2 }, Mask::Chunk { size: 4, left: 1 }, Mask::FULL];
    for mask in masks {
        let at = Attn { d: 12, heads: 3, mask };
        let qkv = randn::<T>(25 * 36, 1.0, 21);
        let fwd = |cx: &Cx, v: &[Vec<T>]| run(cx, &at, &segs, &v[0]).0;
        let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| vec![grads(cx, &at, &segs, &v[0], dy)];
        grad_check(&format!("attention {mask:?}"), &[qkv], &[0], &fwd, &bwd);
    }
}

#[test]
fn attention_gradients() {
    case::<f64>();
    case::<f32>();
}

/// Dense reference as Burn computes it: every key scored, masked ones filled with −1e4.
fn dense(at: &Attn, len: usize, qkv: &[f64], allowed: &dyn Fn(usize, usize) -> bool) -> Vec<f64> {
    let (d, dh) = (at.d, at.dh());
    let rope = Rope::<f64>::new(dh, len);
    let mut out = vec![0.0; len * d];
    for h in 0..at.heads {
        let rot = |i: usize, off: usize| {
            let mut y = vec![0.0; dh];
            rope.apply(i, &qkv[i * 3 * d + off + h * dh..][..dh], &mut y, false);
            y
        };
        for i in 0..len {
            let q = rot(i, 0);
            let s: Vec<f64> = (0..len).map(|j| if allowed(i, j) { q.iter().zip(rot(j, d)).map(|(a, b)| a * b).sum::<f64>() / (dh as f64).sqrt() } else { -1e4 }).collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            let z: f64 = s.iter().map(|v| (v - m).exp()).sum();
            for (j, sj) in s.iter().enumerate() {
                for c in 0..dh {
                    out[i * d + h * dh + c] += (sj - m).exp() / z * qkv[j * 3 * d + 2 * d + h * dh + c];
                }
            }
        }
    }
    out
}

#[test]
fn masks_match_dense_reference() {
    let len = 23;
    let qkv = randn::<f64>(len * 24, 1.0, 5);
    type Allowed<'a> = &'a dyn Fn(usize, usize) -> bool;
    let cases: [(Mask, Allowed); 3] = [
        (Mask::Band { left: 4, right: 1 }, &|q, k| k + 4 >= q && k <= q + 1),
        (Mask::Chunk { size: 8, left: 1 }, &|q, k| k / 8 <= q / 8 && q / 8 - k / 8 <= 1),
        (Mask::FULL, &|_, _| true),
    ];
    for (mask, allowed) in cases {
        let at = Attn { d: 8, heads: 2, mask };
        let (got, _) = run(&Cx::serial(), &at, &packed(&[len]), &qkv);
        let want = dense(&at, len, &qkv, allowed);
        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-12, "{mask:?}: {err}");
    }
}

#[test]
fn segments_do_not_leak() {
    let at = Attn { d: 8, heads: 2, mask: Mask::FULL };
    let segs = packed(&[9, 6]);
    let qkv = randn::<f32>(15 * 24, 1.0, 6);
    let dy = randn::<f32>(15 * 8, 1.0, 7);
    let mut other = qkv.clone();
    other[..9 * 24].iter_mut().for_each(|v| *v = -*v * 2.0);
    let cx = Cx::serial();
    let (a, b) = (run(&cx, &at, &segs, &qkv).0, run(&cx, &at, &segs, &other).0);
    assert_eq!(a[9 * 8..], b[9 * 8..]);
    assert_ne!(a[..9 * 8], b[..9 * 8]);
    let (ga, gb) = (grads(&cx, &at, &segs, &qkv, &dy), grads(&cx, &at, &segs, &other, &dy));
    assert_eq!(ga[9 * 24..], gb[9 * 24..]);
    // A segment alone gives the same bits as inside the batch.
    let alone = run(&cx, &at, &packed(&[6]), &qkv[9 * 24..]).0;
    assert_eq!(alone[..], a[9 * 8..]);
}
