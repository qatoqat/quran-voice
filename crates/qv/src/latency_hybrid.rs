//! Exploratory zero-training arm: after a pause, frames come from a fast stream (the sliding-end proxy, `fast` law)
//! until `AFTER` frames past it, otherwise from the chunked blocks (`slow` law). The pause is seen causally in the fast
//! stream's own blank, on frames already out whichever stream the frame being decided comes from.
use crate::latency_replay::{Display, Follow, Law, Row, Trace};
use qv_track::Chain;

/// Frames with P(blank) > 0.9 in a row that make a pause (240 ms).
const QUIET: usize = 6;
/// Frames taken from the fast stream after the last quiet frame seen.
const AFTER: usize = 12;

/// For each frame: whether it comes from the fast stream, and the sample its release needs. `blank[g]`: fast frame g
/// is quiet; `r`: the fast law's lookahead (frame g is out once frame g + r has ended).
pub fn schedule(blank: &[bool], n: usize, slow: Law, fast: Law, r: usize) -> Vec<(bool, usize)> {
    let (mut run, mut until) = (0, 0);
    (0..n)
        .map(|f| {
            // Fast frame g = f − 1 − r is out before frame f can be, from either stream.
            if let Some(g) = f.checked_sub(1 + r) {
                run = if blank[g] { run + 1 } else { 0 };
                if run >= QUIET {
                    until = f + AFTER;
                }
            }
            let quick = f < until;
            (quick, if quick { fast.needed(f) } else { slow.needed(f) })
        })
        .collect()
}

pub struct Feed {
    pub piece: usize,
    pub heard_all: usize,
    pub display: Display,
}

/// The hybrid through the live tracker: frames in order, each out no earlier than the one before.
pub fn follow(chain: &Chain, (slow, fast): (&[Row], &[Row]), (energy, voice): (&[f32], &[f32]), (slow_law, r): (Law, usize), feed: &Feed) -> Trace {
    let n = slow.len().min(fast.len()).min(energy.len());
    let blank: Vec<bool> = fast[..n].iter().map(|row| row[0].exp() > 0.9).collect();
    let mut follow = Follow::new(chain, feed.piece, feed.display);
    let mut group: Option<(usize, usize)> = None;
    for (f, (quick, needed)) in schedule(&blank, n, slow_law, Law::Frame { r }, r).into_iter().enumerate() {
        if needed > feed.heard_all {
            break;
        }
        let heard = (needed.div_ceil(feed.piece) * feed.piece).min(feed.heard_all).max(group.map_or(0, |g| g.0));
        if let Some((h, nd)) = group
            && h != heard
        {
            follow.release(h, nd);
        }
        follow.frame(if quick { &fast[f] } else { &slow[f] }, energy[f], voice[f], heard);
        group = Some((heard, needed));
    }
    if let Some((h, nd)) = group {
        follow.release(h, nd);
    }
    follow.trace
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_stream_takes_over_after_a_pause_and_hands_back() {
        let (slow, fast, r) = (Law::Chunk { c: 8, late: 0 }, Law::Frame { r: 3 }, 3);
        let mut blank = vec![false; 60];
        blank[10..20].iter_mut().for_each(|b| *b = true);
        let s = schedule(&blank, 60, slow, fast, r);
        let quick: Vec<usize> = s.iter().enumerate().filter(|x| x.1.0).map(|x| x.0).collect();
        // Quiet frames 10..15 are seen at frame 19; the last quiet frame (19) at 23, which keeps it fast to 34.
        assert_eq!(quick, (19..35).collect::<Vec<_>>());
        assert_eq!(s[20].1, fast.needed(20));
        assert_eq!(s[40].1, slow.needed(40));
        assert!(schedule(&[false; 30], 30, slow, fast, r).iter().all(|x| !x.0));
    }
}
