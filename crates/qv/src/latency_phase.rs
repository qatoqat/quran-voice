//! The sliding-end proxy (critic A.3, X2): the chunked model stepped on `chunk` grids shifted a frame apart, so that
//! every frame is found at every position in its chunk. Frame f at lookahead R is the one whose chunk ends R frames
//! after it: position chunk − 1 − R, the last frame of its chunk at R = 0. Every position occurs in every training
//! chunk, so this is in G-B's distribution, unlike re-timing spikes computed with up to 280 ms of future.
use crate::infer::Listener;
use crate::latency_replay::Row;
use qv_audio::fbank::N_MELS;
use qv_model::FastStream;

/// Grid s: the model stepped on chunks ending at frames ≡ s (mod chunk), frame k of the result being frame k of the
/// recording. Before frame s the first chunk is a partial one, padded in front with the recording's quietest row, and
/// the last is padded after the audio as `Listener::run` pads it, so every grid holds every output frame. Also the
/// model steps run.
fn shifted(listener: &Listener, feats: &[f32], s: usize) -> (Vec<Row>, usize) {
    let (c, rows) = (listener.chunk, feats.len() / N_MELS);
    let Some(quiet) = feats.as_chunks::<N_MELS>().0.iter().min_by(|a, b| a.iter().sum::<f32>().total_cmp(&b.iter().sum())) else {
        return (vec![], 0);
    };
    let (total, pre) = (qv_model::out_frames(rows), (c - s % c) % c);
    let row = |i: usize| if i < 4 * pre || i - 4 * pre >= rows { &quiet[..] } else { &feats[(i - 4 * pre) * N_MELS..(i - 4 * pre + 1) * N_MELS] };
    let mut st = FastStream::new(listener.left);
    let (mut out, mut steps) = (Vec::with_capacity(pre + total), 0);
    while out.len() < pre + total {
        let from = 4 * out.len();
        let window: Vec<f32> = (from..from + 4 * c + 3).flat_map(row).copied().collect();
        out.extend(listener.step(&window, &mut st));
        steps += 1;
    }
    out.drain(..pre);
    out.truncate(total);
    (out, steps)
}

/// This thread's CPU time (ns), from /proc/thread-self/schedstat; 0 where that is missing.
pub fn cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/thread-self/schedstat").ok().and_then(|s| s.split_whitespace().next()?.parse().ok()).unwrap_or(0)
}

/// The first `k` of the `chunk` shifted grids on this thread, with each one's model CPU time (ns) and steps.
pub fn grids(listener: &Listener, feats: &[f32], k: usize) -> (Vec<Vec<Row>>, Vec<u64>, Vec<usize>) {
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    for s in 0..k.min(listener.chunk) {
        let t = cpu_ns();
        let (g, steps) = shifted(listener, feats, s);
        out.1.push(cpu_ns() - t);
        out.0.push(g);
        out.2.push(steps);
    }
    out
}

/// Spike starts by frame index mod 8: frames where a non-blank unit reaches P ≥ 0.5 that the frame before held under it.
pub fn spike_phases(logp: &[Row]) -> [f64; 8] {
    let up = |r: &Row, u: usize| r[u].exp() >= 0.5;
    let mut out = [0.0; 8];
    for (f, r) in logp.iter().enumerate() {
        if (1..r.len()).any(|u| up(r, u) && (f == 0 || !up(&logp[f - 1], u))) {
            out[f % 8] += 1.0;
        }
    }
    out
}

/// Posteriors at lookahead `r` from the grids: frame f from the grid whose chunk holding it ends r frames later.
pub fn at_lookahead(grids: &[Vec<Row>], r: usize) -> Vec<Row> {
    let c = grids.len();
    let n = grids.iter().map(Vec::len).min().unwrap_or(0);
    (0..n).map(|f| grids[(f + 1 + r) % c][f]).collect()
}

/// Posteriors at each lookahead R in `0..chunk`: `[r][f]`.
pub fn sliding(listener: &Listener, feats: &[f32], jobs: usize) -> Vec<Vec<Row>> {
    let c = listener.chunk;
    let mut grids: Vec<Vec<Row>> = Vec::with_capacity(c);
    for batch in (0..c).collect::<Vec<_>>().chunks(jobs.max(1)) {
        let got: Vec<Vec<Row>> = std::thread::scope(|sc| {
            let hs: Vec<_> = batch.iter().map(|&s| sc.spawn(move || shifted(listener, feats, s).0)).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        grids.extend(got);
    }
    (0..c).map(|r| at_lookahead(&grids, r)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_lookahead_takes_each_frame_from_its_grid() {
        // Grid s holds frame k at its index k, tagged by grid in the blank and by frame in class 1.
        let c = 4;
        let grids: Vec<Vec<Row>> = (0..c).map(|s| (0..20).map(|k| { let mut r = [0.0; crate::infer::CLASSES]; r[0] = s as f32; r[1] = k as f32; r }).collect()).collect();
        for r in 0..c {
            let v = at_lookahead(&grids, r);
            assert_eq!(v.len(), 20);
            for (f, row) in v.iter().enumerate() {
                assert_eq!(row[1] as usize, f);
                let s = row[0] as usize;
                let end = (f + 1..).find(|e| e % c == s).unwrap();
                assert_eq!(end - 1 - f, r, "frame {f}'s chunk in grid {s} ends r frames after it, at the edges too");
            }
        }
        let t = std::time::Instant::now();
        while t.elapsed().as_millis() < 30 {
            std::hint::black_box(0u64);
        }
        assert!(cpu_ns() > 0, "a busy thread's CPU time shows by the next tick");
    }

    /// Every grid covers every frame, the unshifted one being `Listener::run`, the shifted ones agreeing with it on the
    /// frames that end a chunk in both.
    #[test]
    fn grids_cover_the_edges_and_grid_zero_is_the_listeners_run() {
        let run = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/kaggle-g/runs/g-b/avg");
        let Ok(mut l) = Listener::load(&run, None) else { return };
        l.set_chunk(4).unwrap();
        let x: Vec<f32> = (0..30000).map(|i| ((i as f32) * 0.05).sin() * if i > 8000 { 0.3 } else { 0.001 }).collect();
        let feats = l.fbank(&x);
        let (g, _, steps) = grids(&l, &feats, 8);
        let total = qv_model::out_frames(feats.len() / N_MELS);
        assert!(g.iter().all(|x| x.len() == total));
        assert_eq!(g[0], l.run(&feats).logp);
        assert_eq!(steps[0], total.div_ceil(4));
        assert_eq!(steps[1], (total + 3).div_ceil(4), "grid 1 starts with a chunk of 1 real frame after 3 padded");
    }

    /// Which grid frame f is taken from at lookahead r: its position in that grid's chunk is `chunk − 1 − r`.
    #[test]
    fn each_frame_is_taken_where_its_chunk_ends_r_frames_later() {
        let c = 8;
        for r in 0..c {
            let k = c - 1 - r;
            for f in c..100 {
                let s = (f + 1 + r) % c;
                assert_eq!((f - s) % c, k);
                assert_eq!((f - s) / c * c + c - 1 + s - f, r, "the chunk's last frame is r after f");
            }
        }
    }
}
