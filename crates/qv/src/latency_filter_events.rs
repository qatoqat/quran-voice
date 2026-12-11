//! `--filter`'s events and outcomes: per long item every stamped word start re-timed by its reciter's bias (an onset
//! when it follows a pause), per amateur reading each clip's onset (the first: the cold start), the units and frames each
//! one's CTC loss reads, and what the tracker showed in the 2 s after it; `--cal` variants' posteriors.
use crate::latency_items::{Item, Kind};
use crate::latency_prec as prec;
use crate::latency_replay::Row;
use qv_track::{Chain, Pointer, State};
use std::collections::HashMap;

/// `--cal ARM@KAPPA:D`: the arm's posteriors tempered (p^kappa, renormalised), then the blank offset d (calib::offset).
#[derive(Clone, Debug)]
pub struct Cal {
    pub arm: String,
    pub kappa: f32,
    pub d: f32,
}

impl std::str::FromStr for Cal {
    type Err = String;
    fn from_str(s: &str) -> Result<Cal, String> {
        let bad = || format!("--cal {s}: ARM@KAPPA:D");
        let (arm, kd) = s.split_once('@').ok_or_else(bad)?;
        let (k, d) = kd.split_once(':').ok_or_else(bad)?;
        Ok(Cal { arm: arm.into(), kappa: k.parse().map_err(|_| bad())?, d: d.parse().map_err(|_| bad())? })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Event {
    Onset,
    Word,
    Cold,
}

/// An event: kind, time (s), and the chain positions and frames its CTC loss reads.
pub struct Def {
    pub kind: Event,
    pub t: f32,
    pub units: (usize, usize),
    pub frames: (usize, usize),
}

const OUTCOME: f32 = 2.0;

fn frame(t: f32) -> usize {
    (t.max(0.0) / 0.04) as usize
}

pub fn defs(ch: &Chain, it: &Item, bias: f32, at: &HashMap<(u16, u16, u16), u32>) -> Vec<Def> {
    let units = |lo: u32, hi: u32| (ch.word_start[lo as usize] as usize, ch.word_start.get(hi as usize + 1).map_or(ch.len(), |&x| x as usize));
    if it.kind == Kind::Long {
        return it.words.iter().enumerate().filter(|(_, w)| w.start.is_finite()).filter_map(|(i, w)| {
            let x = *at.get(&w.loc)?;
            let t = w.start - bias;
            let kind = if it.paused.get(i) == Some(&true) { Event::Onset } else { Event::Word };
            Some(Def { kind, t, units: units(x, x), frames: (frame(t - 0.15), frame(w.end - bias + 0.25)) })
        }).collect();
    }
    let onsets: Vec<f32> = it.rec.as_ref().map_or(vec![], |r| r.onsets.iter().map(|o| o.t).collect());
    (0..it.spans.len()).map(|k| {
        let (s, lo, hi) = it.spans[k];
        let next = it.spans.get(k + 1).map_or(it.end, |x| x.0);
        let t = onsets.iter().copied().find(|&o| o >= s && o < next).unwrap_or(s);
        Def { kind: if k == 0 { Event::Cold } else { Event::Onset }, t, units: units(lo, hi), frames: (frame(s - 0.1), frame(next)) }
    }).collect()
}

/// Rows tempered by kappa and renormalised, then offset on the blank by d.
pub fn calibrate(rows: &[Row], kappa: f32, d: f32) -> Vec<Row> {
    rows.iter().map(|r| {
        let m = r.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b * kappa));
        let z = m + r.iter().map(|&v| (v * kappa - m).exp()).sum::<f32>().ln();
        let t: Row = std::array::from_fn(|i| r[i] * kappa - z);
        let mut o = t;
        qv_track::calib::offset(&t, d, &mut o);
        o
    }).collect()
}

pub fn outcome(msgs: &[(f32, Pointer)], it: &Item, ch: &Chain, t: f32, starts: &[f32]) -> (bool, bool, f64) {
    let (mut k, mut cur, mut g) = (0, None::<Pointer>, t);
    let (mut wrong, mut open) = (0.0, 0.0);
    while g < t + OUTCOME {
        while k < msgs.len() && msgs[k].0 <= g {
            cur = Some(msgs[k].1);
            k += 1;
        }
        match cur.filter(|p| p.state == State::Locked) {
            Some(p) if !prec::formula(ch, &p, it.surah) && prec::off(&it.spans, g, p.word) > 0 => wrong += 0.04,
            Some(_) => {}
            None => open += 0.04,
        }
        g += 0.04;
    }
    (starts.iter().any(|&s| s >= t && s < t + OUTCOME), wrong > 0.0, 3.0 * wrong + open)
}

