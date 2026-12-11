//! Onset latency (scripts/latency/onsets2.py): for each energy onset after silence, when the word's first unit
//! spikes, when its posteriors come out, when the pointer is Locked on it and when a message names it.
use crate::latency_replay::Trace;
use crate::latency_stats::{line, share};
use crate::latency_truth::{Loc, Recording};
use qv_track::{Pointer, State};
use std::collections::HashMap;

const F: f64 = 0.04;
/// Frames searched after an onset: 2 s.
const SPAN: usize = 50;

pub struct Hit {
    pub o: f64,
    pub pause: f64,
    /// First frame with the first unit at P ≥ 0.5.
    pub ja: Option<usize>,
    /// First frame shown Locked on the word (or up to 3 words on), and whether it was already before the onset.
    pub jb: Option<usize>,
    pub pre: bool,
    /// Release times (s) of those frames, and of the first with blank under 0.5.
    pub out_a: Option<f64>,
    pub out_n: Option<f64>,
    pub out_b: Option<f64>,
    /// First message naming the word (any state but Searching), and Locked; whether one named it before the onset.
    pub msg: Option<f64>,
    pub msg_locked: Option<f64>,
    pub mpre: bool,
}

fn on_word(p: &Pointer, i: usize, idx: &HashMap<Loc, usize>) -> bool {
    idx.get(&p.loc).is_some_and(|&w| (i..=i + 3).contains(&w))
}

/// `msgs`: the messages sent (`Trace::msgs` at block cadence, `Trace::frame_msgs` at every frame's change).
pub fn hits(rec: &Recording, tr: &Trace, msgs: &[(usize, Pointer)]) -> Vec<Hit> {
    let idx: HashMap<Loc, usize> = rec.words.iter().enumerate().map(|(i, w)| (w.loc, i)).collect();
    let n = tr.logp.len();
    let secs = |j: usize| tr.release[j] as f64 / 16000.0;
    let locked = |j: usize, i: usize| tr.shown[j].is_some_and(|p| p.state == State::Locked && on_word(&p, i, &idx));
    rec.onsets
        .iter()
        .map(|on| {
            let (o, i) = (f64::from(on.t), on.word);
            let j0 = (((o - 0.12) / F).max(0.0) as usize).min(n);
            let range = j0..(j0 + SPAN).min(n);
            let ja = range.clone().find(|&j| on.first.iter().any(|&u| tr.logp[j][u as usize].exp() >= 0.5));
            let jn = range.clone().find(|&j| tr.logp[j][0].exp() < 0.5);
            let jb = range.clone().find(|&j| locked(j, i));
            let pre = n > 0 && locked(j0.saturating_sub(1).min(n - 1), i);
            let before = msgs.iter().rev().find(|m| m.0 as f64 / 16000.0 <= o);
            let after = || msgs.iter().filter(|m| m.0 as f64 / 16000.0 > o && (m.0 as f64 / 16000.0) <= o + 2.0 && on_word(&m.1, i, &idx));
            Hit {
                o,
                pause: f64::from(on.pause),
                ja,
                jb,
                pre,
                out_a: ja.map(secs),
                out_n: jn.map(secs),
                out_b: jb.map(secs),
                msg: after().find(|m| m.1.state != State::Searching).map(|m| m.0 as f64 / 16000.0),
                msg_locked: after().find(|m| m.1.state == State::Locked).map(|m| m.0 as f64 / 16000.0),
                mpre: before.is_some_and(|m| m.1.state != State::Searching && on_word(&m.1, i, &idx)),
            }
        })
        .collect()
}

/// One line per onset of `recs` (in `all_hits` order) for paired comparisons: recording, onset s, pause s,
/// first unit deleted, onset → Locked ms (misses 2000, before 0), onset → first-unit posterior out ms (misses 2000).
pub fn tsv(recs: &[Recording], h: &[Hit]) -> String {
    let names = recs.iter().flat_map(|r| r.onsets.iter().map(|_| r.name.as_str()));
    let ms = |t: Option<f64>, pre: bool, o: f64| crate::latency_arms::Lat::of(t, pre, o).ms();
    let rows = names.zip(h).map(|(n, x)| format!("{n}\t{:.3}\t{:.3}\t{}\t{:.0}\t{:.0}\n", x.o, x.pause, x.ja.is_none() as u8, ms(x.out_b, x.pre, x.o), ms(x.out_a, false, x.o)));
    "rec\tonset\tpause\tdeleted\tlocked_ms\tout_ms\n".to_string() + &rows.collect::<String>()
}

/// The report: deletions, onset → spike / posterior out / Locked / message with 95% intervals, the spikes' chunk
/// phases (`chunk` 1: no phases) and the budget.
pub fn report(h: &[Hit], chunk: usize) -> String {
    let mut out = String::new();
    let mut put = |s: String| {
        out += &s;
        out.push('\n');
    };
    let found = h.iter().filter(|x| x.ja.is_some()).count();
    let long: Vec<&Hit> = h.iter().filter(|x| x.pause >= 0.8).collect();
    let long_found = long.iter().filter(|x| x.ja.is_some()).count();
    put(format!(" onsets {} | first unit deleted (no P>=0.5 in 2 s): {} | after >=0.8 s pauses: {}", h.len(), share(h.len() - found, h.len()), share(long.len() - long_found, long.len())));
    let a: Vec<&Hit> = h.iter().filter(|x| x.ja.is_some()).collect();
    put(line(" spike frame start - onset (first unit)", &a.iter().map(|x| x.ja.unwrap() as f64 * F - x.o).collect::<Vec<_>>()));
    put(line(" onset -> posterior out (first unit)", &a.iter().map(|x| x.out_a.unwrap() - x.o).collect::<Vec<_>>()));
    put(line(" onset -> posterior out (any non-blank)", &h.iter().filter_map(|x| x.out_n.map(|t| t - x.o)).collect::<Vec<_>>()));
    let b: Vec<&Hit> = h.iter().filter(|x| x.jb.is_some() && !x.pre).collect();
    put(format!(" Locked on the word: {} found, {} already before the onset", h.iter().filter(|x| x.jb.is_some()).count(), h.iter().filter(|x| x.pre).count()));
    put(line(" onset -> Locked", &b.iter().map(|x| x.out_b.unwrap() - x.o).collect::<Vec<_>>()));
    let board = |t: fn(&Hit) -> (Option<f64>, bool)| h.iter().map(|x| crate::latency_arms::Lat::of(t(x).0, t(x).1, x.o).ms() / 1000.0).collect::<Vec<_>>();
    put(line(" onset -> posterior out, misses at 2 s", &board(|x| (x.out_a, false))));
    put(line(" onset -> Locked, misses at 2 s, before at 0", &board(|x| (x.out_b, x.pre))));
    let fresh = |x: &&Hit| !x.mpre;
    put(line(" onset -> message naming the word", &h.iter().filter(fresh).filter_map(|x| x.msg.map(|t| t - x.o)).collect::<Vec<_>>()));
    put(line(" onset -> message Locked on the word", &h.iter().filter(fresh).filter_map(|x| x.msg_locked.map(|t| t - x.o)).collect::<Vec<_>>()));
    let both: Vec<&&Hit> = b.iter().filter(|x| x.ja.is_some()).collect();
    if !both.is_empty() {
        let mean = |f: &dyn Fn(&Hit) -> f64| both.iter().map(|x| f(x)).sum::<f64>() / both.len() as f64 * 1000.0;
        put(format!(
            " budget over {} (means, ms): Locked {:.0} = spike incl. 85 ms field {:.0} + wait to release {:.0} + tracker {:.0}",
            both.len(),
            mean(&|x| x.out_b.unwrap() - x.o),
            mean(&|x| x.ja.unwrap() as f64 * F + 0.085 - x.o),
            mean(&|x| x.out_a.unwrap() - (x.ja.unwrap() as f64 * F + 0.085)),
            mean(&|x| x.out_b.unwrap() - x.out_a.unwrap()),
        ));
    }
    if chunk > 1 {
        let mut hist = String::from(" first-unit spikes by chunk phase (n, median spike-onset ms):");
        for k in 0..chunk {
            let mut v: Vec<f64> = a.iter().filter(|x| x.ja.unwrap() % chunk == k).map(|x| (x.ja.unwrap() as f64 * F - x.o) * 1000.0).collect();
            v.sort_by(f64::total_cmp);
            let med = if v.is_empty() { f64::NAN } else { v[v.len() / 2] };
            hist += &format!(" {k}:{}/{med:.0}", v.len());
        }
        put(hist);
    }
    out
}
