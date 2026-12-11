//! X2: onset latency and first-unit deletions of the sliding-end proxy at lookahead R, each frame released on its own
//! at its frame end + 45 + 40·R ms and followed by the live tracker with a message at every change.
use crate::infer::Listener;
use crate::latency_onset::{hits, report};
use crate::latency_phase::sliding;
use crate::latency_replay::{Display, Front, Law, Trace, follow_law};
use crate::latency_truth::Recording;
use qv_track::Chain;

pub fn run(l: &Listener, chain: &Chain, recs: &[Recording], fronts: &[Front], rs: &[usize], piece: usize, jobs: usize) {
    let c = l.chunk;
    let rs: Vec<usize> = rs.iter().copied().filter(|&r| r < c).collect();
    let mut traces: Vec<Vec<Trace>> = rs.iter().map(|_| Vec::new()).collect();
    for (rec, front) in recs.iter().zip(fronts) {
        let grids = sliding(l, &front.feats, jobs);
        let (e, v) = front.levels(grids[0].len());
        let got = crate::latency::par(&rs, jobs, |&r| follow_law(chain, &grids[r], (&e, &v), Law::Frame { r }, piece, rec.samples.len(), Display::On));
        traces.iter_mut().zip(got).for_each(|(t, g)| t.push(g));
    }
    for (r, tr) in rs.iter().zip(&traces) {
        println!("== sliding-end proxy, chunk {c} grids, R={r}: frame by frame, out at frame end + {} ms", 45 + 40 * r);
        let h: Vec<_> = recs.iter().zip(tr).flat_map(|(rec, t)| hits(rec, t, &t.msgs)).collect();
        print!("{}", report(&h, 1));
    }
}
