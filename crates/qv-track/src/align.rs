use crate::Chain;

/// One aligned chain position: the frame it was entered and the frames spent on it (incl. blanks).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub pos: usize,
    pub start: usize,
    pub frames: usize,
}

/// Viterbi alignment of log-posterior frames to chain positions `from..to`.
/// Transitions: stay (blank or same unit), advance, and skip over an optional position.
/// Returns the positions actually visited, in order.
pub fn viterbi(chain: &Chain, logp: &[impl AsRef<[f32]>], from: usize, to: usize) -> Vec<Span> {
    viterbi_scored(chain, logp, from, to).0
}

/// Viterbi alignment plus its total log score.
pub fn viterbi_scored(chain: &Chain, logp: &[impl AsRef<[f32]>], from: usize, to: usize) -> (Vec<Span>, f32) {
    align(chain, logp, from, to, false)
}

/// Viterbi alignment of a recording that reads on from `from` and may stop anywhere before `to`
/// (enrollment: the start is known from the screen, the end is wherever the reader stopped). Ends on
/// the position that explains the whole recording best.
pub fn viterbi_free_end(chain: &Chain, logp: &[impl AsRef<[f32]>], from: usize, to: usize) -> Vec<Span> {
    align(chain, logp, from, to, true).0
}

fn align(chain: &Chain, logp: &[impl AsRef<[f32]>], from: usize, to: usize, free_end: bool) -> (Vec<Span>, f32) {
    let l = to - from;
    let t_len = logp.len();
    if l == 0 || t_len == 0 {
        return (vec![], f32::NEG_INFINITY);
    }
    const NEG: f32 = -1e30;
    let lse = |a: f32, b: f32| {
        let m = a.max(b);
        if m <= NEG { NEG } else { m + ((a - m).exp() + (b - m).exp()).ln() }
    };
    // State 0 = before the span (leading blank); state k+1 = chain position from+k.
    let mut delta = vec![NEG; l + 1];
    let mut back = vec![0u8; t_len * (l + 1)];
    delta[0] = 0.0;
    let mut next = vec![NEG; l + 1];
    for (t, row) in logp.iter().enumerate() {
        let row = row.as_ref();
        let blank = row[0];
        for s in 0..=l {
            let (m, stay) = if s == 0 {
                (NEG, blank)
            } else {
                let j = from + s - 1;
                let mut m = row[chain.unit[j] as usize];
                if chain.alt[j] > 0 {
                    m = lse(m, row[chain.alt[j] as usize]);
                }
                (m, lse(blank, m))
            };
            let mut best = delta[s] + stay;
            let mut bp = 0u8;
            if s >= 1 && delta[s - 1] + m > best {
                best = delta[s - 1] + m;
                bp = 1;
            }
            if s >= 2 && (s == 2 || chain.opt[from + s - 2]) && delta[s - 2] + m > best {
                best = delta[s - 2] + m;
                bp = 2;
            }
            next[s] = best;
            back[t * (l + 1) + s] = bp;
        }
        std::mem::swap(&mut delta, &mut next);
    }
    // End on the last position, or on one followed only by optional positions; with a free end, on
    // the best position anywhere (the furthest on a tie).
    let mut s = l;
    if free_end {
        s = (1..=l).max_by(|&a, &b| delta[a].total_cmp(&delta[b])).unwrap_or(l);
    }
    while s > 1 && chain.opt[from + s - 1] && delta[s - 1] > delta[s] {
        s -= 1;
    }
    let score = delta[s];
    let mut path = vec![0usize; t_len];
    for t in (0..t_len).rev() {
        path[t] = s;
        s -= back[t * (l + 1) + s] as usize;
    }
    let mut spans: Vec<Span> = Vec::new();
    for (t, &s) in path.iter().enumerate() {
        if s == 0 {
            continue;
        }
        let pos = from + s - 1;
        match spans.last_mut() {
            Some(sp) if sp.pos == pos => sp.frames += 1,
            _ => spans.push(Span { pos, start: t, frames: 1 }),
        }
    }
    (spans, score)
}

/// Viterbi score of frames against an explicit unit list `(unit, alt, optional)`: the same
/// topology as `viterbi_scored`, for alternative readings (a repeated or skipped word).
pub fn score_units(units: &[(u8, u8, bool)], logp: &[impl AsRef<[f32]>]) -> f32 {
    let l = units.len();
    if l == 0 || logp.is_empty() {
        return f32::NEG_INFINITY;
    }
    const NEG: f32 = -1e30;
    let lse = |a: f32, b: f32| {
        let m = a.max(b);
        if m <= NEG { NEG } else { m + ((a - m).exp() + (b - m).exp()).ln() }
    };
    let mut delta = vec![NEG; l + 1];
    let mut next = vec![NEG; l + 1];
    delta[0] = 0.0;
    for row in logp {
        let row = row.as_ref();
        for s in 0..=l {
            let (m, stay) = if s == 0 {
                (NEG, row[0])
            } else {
                let (u, alt, _) = units[s - 1];
                let mut m = row[u as usize];
                if alt > 0 {
                    m = lse(m, row[alt as usize]);
                }
                (m, lse(row[0], m))
            };
            let mut best = delta[s] + stay;
            if s >= 1 {
                best = best.max(delta[s - 1] + m);
            }
            if s >= 2 && (s == 2 || units[s - 2].2) {
                best = best.max(delta[s - 2] + m);
            }
            next[s] = best;
        }
        std::mem::swap(&mut delta, &mut next);
    }
    let mut s = l;
    let mut best = delta[s];
    while s > 1 && units[s - 1].2 {
        s -= 1;
        best = best.max(delta[s]);
    }
    best
}
