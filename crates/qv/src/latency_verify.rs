//! Content check of amateur clips. tlog files clips under ayahs they often do not hold (a clip filed under 20:90 opens
//! with 20:89) or open with other speech before it, either of which makes its onset's first-unit truth wrong. A clip
//! holds its ayah when the chunk-8 greedy units over it are nearer (edit distance) to that ayah than to either
//! neighbouring ayah; it opens with it when the first `HEAD` units heard in its first 1.5 s are the ayah's first within
//! 2 edits (a deleted first unit is 1). Which listener judges is `Verify`: no arm's own, so the clips kept do not
//! favour the arms built on it.
use crate::infer::CLASSES;
use crate::latency_prec::Span;
use crate::latency_replay::Row;
use crate::train::{edit_distance, greedy};
use qv_track::Chain;

const HEAD: usize = 5;

fn verse_units(chain: &Chain, v: usize) -> &[u8] {
    let pos = |v: usize| chain.verse_first_word.get(v).map_or(chain.len(), |&w| chain.word_start[w as usize] as usize);
    &chain.unit[pos(v)..pos(v + 1)]
}

/// Whether `heard` is nearer to verse `v` than to the verses either side of it.
fn nearest(chain: &Chain, heard: &[u8], v: usize) -> bool {
    let d = |v: usize| edit_distance(heard, verse_units(chain, v));
    let own = d(v);
    let side = [v.checked_sub(1), (v + 1 < chain.verse_first_word.len()).then_some(v + 1)];
    !heard.is_empty() && side.iter().flatten().all(|&n| own < d(n))
}

/// Per clip (`spans`, the last ending at `end` s): whether its frames of `logp` hold its ayah, and open with it.
pub fn clips(chain: &Chain, logp: &[Row], spans: &[Span], end: f32) -> Vec<(bool, bool)> {
    spans
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let to = spans.get(k + 1).map_or(end, |n| n.0);
            let (a, b) = (((s.0 / 0.04) as usize).min(logp.len()), ((to / 0.04) as usize).min(logp.len()));
            let heard = greedy(logp[a..b].as_flattened(), b - a, CLASSES);
            let v = chain.verse[s.1 as usize] as usize;
            let c = (a + 38).min(b);
            let head = greedy(logp[a..c].as_flattened(), c - a, CLASSES);
            let want = verse_units(chain, v);
            let opens = edit_distance(&head[..head.len().min(HEAD)], &want[..want.len().min(HEAD)]) <= 2;
            (nearest(chain, &heard, v), opens)
        })
        .collect()
}

/// Whether a clip (its frames of `logp` from `a` to `b`) closes with its ayah: the last `HEAD` units heard in its last
/// 1.5 s are within 2 edits of the last of one of `ends` (the ayah's units, its last word in its pause form or read
/// on), so it is not cut before its end nor runs on into the next ayah.
pub fn closes(logp: &[Row], ends: &[Vec<u8>], (a, b): (usize, usize)) -> bool {
    let (a, b) = (a.min(logp.len()), b.min(logp.len()));
    let c = b.saturating_sub(38).max(a);
    let tail = greedy(logp[c..b].as_flattened(), b - c, CLASSES);
    ends.iter().any(|want| edit_distance(&tail[tail.len().saturating_sub(HEAD)..], &want[want.len().saturating_sub(HEAD)..]) <= 2)
}

/// The listener whose posteriors judge the clips.
#[derive(Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
pub enum Verify {
    /// One forward pass over the whole reading, no attention mask (Burn): heard by no arm.
    Whole,
    /// Every stream an arm is built on (c8, c4 and every sliding grid lookahead) must pass the clip.
    Consensus,
    /// The chunk-8 live replay alone (A1's: biased towards the c8 arms; the earlier rule).
    C8,
    /// Every clip kept (label noise and all).
    None,
}

/// Per clip, holds and opens under every stream of `streams`.
pub fn all_of(chain: &Chain, streams: &[&[Row]], spans: &[Span], end: f32) -> Vec<(bool, bool)> {
    let each: Vec<Vec<(bool, bool)>> = streams.iter().map(|lp| clips(chain, lp, spans, end)).collect();
    (0..spans.len()).map(|k| each.iter().fold((true, true), |(h, o), e| (h && e[k].0, o && e[k].1))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_holding_the_ayah_before_its_label_is_not_kept() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let Ok(r) = qv_text::reference::Reference::load(&p) else { return };
        let chain = Chain::new(&r);
        let w = chain.loc.iter().position(|&l| l == (20, 90, 1)).unwrap();
        let v = chain.verse[w] as usize;
        let row = |u: u8| {
            let mut x = [-9.0f32; CLASSES];
            x[u as usize] = 0.0;
            x
        };
        let rows = |v: usize| verse_units(&chain, v).iter().flat_map(|&u| [row(u), row(0)]).collect::<Vec<Row>>();
        let own = rows(v);
        let span = |t: f32| (t, w as u32, w as u32);
        assert_eq!(clips(&chain, &own, &[span(0.0)], own.len() as f32 * 0.04), vec![(true, true)]);
        let before = rows(v - 1);
        assert!(!clips(&chain, &before, &[span(0.0)], before.len() as f32 * 0.04)[0].0);
        let lead_in: Vec<Row> = rows(v - 1)[..16].iter().chain(&own).copied().collect();
        assert_eq!(clips(&chain, &lead_in, &[span(0.0)], lead_in.len() as f32 * 0.04), vec![(true, false)], "other speech first");
        assert_eq!(clips(&chain, &own[2..], &[span(0.0)], own.len() as f32 * 0.04), vec![(true, true)], "a deleted first unit");
        let last = |x: &[Row]| (0, x.len());
        let ends = [verse_units(&chain, v).to_vec()];
        assert!(closes(&own, &ends, last(&own)) && closes(&own[..own.len() - 2], &ends, last(&own[..own.len() - 2])), "a deleted last unit");
        let cut = &own[..own.len() * 2 / 3];
        assert!(!closes(cut, &ends, last(cut)), "stopped before the ayah's end");
        let run_on: Vec<Row> = own.iter().chain(&rows(v + 1)[..16]).copied().collect();
        assert!(!closes(&run_on, &ends, last(&run_on)), "the next ayah's start at its end");
        let stop = [vec![0; HEAD], ends[0].clone()];
        assert!(closes(&own, &stop, last(&own)) && !closes(&own, &stop[..1], last(&own)), "either ending");
        let end = lead_in.len() as f32 * 0.04;
        assert_eq!(all_of(&chain, &[&own, &lead_in], &[span(0.0)], end), vec![(true, false)], "every stream must pass");
        assert!(!all_of(&chain, &[&own, &before], &[span(0.0)], end)[0].0);
    }
}
