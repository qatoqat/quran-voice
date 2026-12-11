//! `qv bench-latency --long`: precision on data/{test2,test3,fresh} of the live replay (block and per-frame messages)
//! and of the sliding-end proxy.
use crate::infer::Listener;
use crate::latency::par;
use crate::latency_prec::{self as prec, Tally};
use crate::latency_replay::{Display, Law, follow_law, live};
use crate::latency_truth::{long_files, zaib_words};
use anyhow::Result;
use qv_track::Chain;
use std::path::Path;

/// The long-form files' tallies: (block, per frame) of the live replay, and the sliding-end proxy's at each of `rs`
/// (a message at each frame's change, at its release).
pub fn long(l: &Listener, chain: &Chain, piece: usize, rs: &[usize], jobs: usize) -> Result<Vec<(Tally, Tally, Vec<Tally>)>> {
    let files = long_files(Path::new("data"));
    anyhow::ensure!(!files.is_empty(), "no data/{{test2,test3,fresh}}/*/*.wav with timestamps");
    par(&files, jobs, |(wav, json)| -> Result<(Tally, Tally, Vec<Tally>)> {
        let x = qv_audio::decode_file_16k(wav)?;
        let words = zaib_words(json)?;
        let truth = prec::truth(&words, chain);
        let surah: u16 = wav.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse().ok()).unwrap_or(0);
        let end = words.iter().map(|w| w.end).fold(0.0, f32::max) + 1.0;
        let (tr, front) = live(l, chain, &x, piece, false, Display::On);
        let (b, f) = (prec::tally(&tr.msgs, &truth, chain, surah, end), prec::tally(&tr.frame_msgs(), &truth, chain, surah, end));
        let grids = if rs.is_empty() { Vec::new() } else { crate::latency_phase::sliding(l, &front.feats, 1) };
        let (e, v) = front.levels(grids.first().map_or(0, Vec::len));
        let slid = rs.iter().map(|&r| prec::tally(&follow_law(chain, &grids[r], (&e, &v), Law::Frame { r }, piece, x.len(), Display::On).msgs, &truth, chain, surah, end)).collect();
        Ok((b, f, slid))
    })
    .into_iter()
    .collect()
}
