//! Forward and backward time of every op at the model's shapes: `qv-nn-ops [threads] [frames]`.
//! A batch of `frames` 40 ms rows (default 3000, i.e. 12000 fbank rows) packed as 250-row items,
//! d 192, 4 heads, ff 768, k 15, band W 64; ms per call at 1 and `threads` threads.

use qv_nn::loss::{CtcItem, Edges, ctc};
use qv_nn::ops::attn::{Attn, Mask, Saved};
use qv_nn::ops::conv2d::Conv2d;
use qv_nn::ops::rope::Rope;
use qv_nn::ops::unet::{Up, pool2_bwd, pool2_fwd, pooled, up2_bwd, up2_fwd};
use qv_nn::ops::{act, dwconv, linear, norm, packed, softmax, total};
use qv_nn::{Cx, Pool, Rng, Seg};
use std::hint::black_box;
use std::time::Instant;

/// Milliseconds per call: the best of five.
fn ms(mut f: impl FnMut()) -> f64 {
    f();
    (0..5)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.normal()).collect()
}

fn ops(cx: &Cx, frames: usize, rng: &mut Rng) -> Vec<(&'static str, f64, f64)> {
    let (d, ff, k, heads) = (192, 768, 15, 4);
    let segs = packed(&vec![250; frames / 250]);
    let n = total(&segs);
    let (x, w1, w2) = (rand(n * d, rng), rand(d * ff, rng), rand(ff * d, rng));
    let (h, dy) = (rand(n * ff, rng), rand(n * ff, rng));
    let (mut y, mut dx) = (vec![0f32; n * ff], vec![0f32; n * ff]);
    let (mut dw, mut db, b) = (vec![0f32; d * ff], vec![0f32; ff], rand(ff, rng));
    let mut out = Vec::new();
    let f = ms(|| linear::fwd(cx, &x, d, &w1, Some(&b), &mut y));
    let g = ms(|| linear::bwd(cx, &x, d, &w1, &dy, Some(&mut dx[..n * d]), &mut dw, Some(&mut db)));
    out.push(("linear 192→768", f, g));
    let f = ms(|| linear::fwd(cx, &h, ff, &w2, Some(&b[..d]), &mut y[..n * d]));
    let g = ms(|| linear::bwd(cx, &h, ff, &w2, &dy[..n * d], Some(&mut dx), &mut dw, Some(&mut db[..d])));
    out.push(("linear 768→192", f, g));
    let (gm, bt) = (rand(d, rng), rand(d, rng));
    let (mut mean, mut rstd, mut dg, mut dbt) = (vec![0f32; n], vec![0f32; n], vec![0f32; d], vec![0f32; d]);
    let f = ms(|| norm::fwd(cx, &x, d, &gm, &bt, &mut y[..n * d], &mut mean, &mut rstd));
    let g = ms(|| norm::bwd(cx, &x, d, &gm, &mean, &rstd, &dy[..n * d], &mut dx[..n * d], &mut dg, &mut dbt));
    out.push(("layer norm 192", f, g));
    let f = ms(|| act::gelu_fwd(cx, &h, &mut y));
    let g = ms(|| act::gelu_bwd(cx, &h, &dy, &mut dx));
    out.push(("gelu ×768", f, g));
    let f = ms(|| act::silu_fwd(cx, &h, &mut y));
    let g = ms(|| act::silu_bwd(cx, &h, &dy, &mut dx));
    out.push(("silu ×768", f, g));
    let f = ms(|| act::glu_fwd(cx, &h[..n * 2 * d], d, &mut y[..n * d]));
    let g = ms(|| act::glu_bwd(cx, &h[..n * 2 * d], d, &dy[..n * d], &mut dx[..n * 2 * d]));
    out.push(("glu 384→192", f, g));
    let drop = act::Dropout { p: 0.1, seed: 1, site: 0 };
    let f = ms(|| drop.fwd(cx, 0, ff, &h, &mut y));
    let g = ms(|| drop.bwd(cx, 0, ff, &dy, &mut dx));
    out.push(("dropout ×768", f, g));
    let (wk, bk) = (rand(d * k, rng), rand(d, rng));
    let mut dwk = vec![0f32; d * k];
    let f = ms(|| dwconv::fwd(cx, &x, d, &segs, &wk, &bk, &mut y[..n * d]));
    let g = ms(|| dwconv::bwd(cx, &x, d, &segs, &wk, &dy[..n * d], &mut dx[..n * d], &mut dwk, &mut db[..d]));
    out.push(("dwconv k15", f, g));
    let at = Attn { d, heads, mask: Mask::Band { left: 64, right: 0 } };
    let (qkv, rope) = (rand(n * 3 * d, rng), Rope::new(d / heads, 250));
    let mut s = Saved::default();
    let f = ms(|| at.fwd(cx, &qkv, &segs, &rope, &mut y[..n * d], &mut s));
    let g = ms(|| at.bwd(cx, &qkv, &segs, &rope, &s, &dy[..n * d], &mut dx[..n * 3 * d]));
    out.push(("attention W64", f, g));
    let half = total(&pooled(&segs));
    let f = ms(|| pool2_fwd(cx, &x, d, &segs, &mut y[..half * d]));
    let g = ms(|| pool2_bwd(cx, &dy[..half * d], d, &segs, &mut dx[..n * d]));
    out.push(("avg-pool 2", f, g));
    let f = ms(|| up2_fwd(cx, &x[..half * d], d, &segs, Up::Shifted, &mut y[..n * d]));
    let g = ms(|| up2_bwd(cx, &dy[..n * d], d, &segs, Up::Shifted, &mut dx[..half * d]));
    out.push(("upsample 2 shifted", f, g));
    let c = 36;
    let z = rand(n * c, rng);
    let mut lp = vec![0f32; n * c];
    let f = ms(|| softmax::log_softmax_fwd(cx, &z, c, &mut lp));
    let g = ms(|| softmax::log_softmax_bwd(cx, &lp, c, &dy[..n * c], &mut dx[..n * c]));
    out.push(("log_softmax 36", f, g));
    let units: Vec<u8> = (0..80).map(|i| 1 + (i * 7 % 35) as u8).collect();
    let items: Vec<CtcItem> = segs.iter().map(|&rows| CtcItem { rows, target: &units, edges: Edges::default(), weight: 1.0 }).collect();
    let g = ms(|| drop_nll(ctc(cx, &lp, c, &items, Some(&mut dx[..n * c]))));
    out.push(("ctc 80 units / 250", 0.0, g));
    frontend(cx, frames * 4, rng, &mut out);
    out
}

fn drop_nll(v: Vec<Option<f64>>) {
    black_box(v);
}

/// conv1 (1→64 over 80 bins) and conv2 (64→64 over 39) on `rows` fbank rows in 1000-row items.
fn frontend(cx: &Cx, rows: usize, rng: &mut Rng, out: &mut Vec<(&'static str, f64, f64)>) {
    let segs: Vec<Seg> = packed(&vec![1000; rows / 1000]);
    for (name, cv, segs) in [("conv1 1→64", Conv2d::new(1, 64, 80), segs.clone()), ("conv2 64→64", Conv2d::new(64, 64, 39), Conv2d::out_segs(&segs))] {
        let (n, o) = (total(&segs), total(&Conv2d::out_segs(&segs)));
        let x = rand(n * cv.f_in * cv.cin, rng);
        let (w, b) = (rand(cv.cout * cv.cin * 9, rng), rand(cv.cout, rng));
        let (mut y, dy) = (vec![0f32; o * cv.f_out() * cv.cout], rand(o * cv.f_out() * cv.cout, rng));
        let (mut dx, mut dw, mut db) = (vec![0f32; x.len()], vec![0f32; w.len()], vec![0f32; cv.cout]);
        let f = ms(|| cv.fwd(cx, &x, &segs, &w, &b, &mut y));
        let wants_dx = cv.cin > 1;
        let g = ms(|| cv.bwd(cx, &x, &segs, &w, &dy, wants_dx.then_some(&mut dx[..]), &mut dw, &mut db));
        out.push((name, f, g));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads: usize = args.get(1).and_then(|t| t.parse().ok()).unwrap_or(6);
    let frames: usize = args.get(2).and_then(|t| t.parse().ok()).unwrap_or(3000);
    let pool = Pool::new(threads);
    let mut rng = Rng::new(1);
    let one = ops(&Cx::serial(), frames, &mut rng);
    let many = ops(&Cx::new(Some(&pool)), frames, &mut rng);
    println!("ms per call, {frames} frames; fwd / bwd at 1 thread | {threads} threads");
    for ((name, f1, b1), (_, fn_, bn)) in one.iter().zip(&many) {
        println!("{name:20} {f1:8.3} / {b1:8.3} | {fn_:8.3} / {bn:8.3}");
    }
    if let Some(hwm) = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM")).map(str::to_string)) {
        println!("{hwm}");
    }
}
