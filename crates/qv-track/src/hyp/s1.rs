//! Scorer S1 (plan.md §1), no training: a hypothesis window's prefix-CTC log-probability over up to `W` frames, with
//! a free start (frames before the reader enters the window are filler), a free end (any position reached), the
//! first required unit deletable at log 0.5, and optional units skipped free. A position stays on blank or its unit
//! and advances on its unit, as `align::score_units`; a second unit adds its probability.
const NEG: f32 = -1e30;

/// Frames a score spans.
pub const W: usize = 25;

fn lse(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    if m <= NEG { NEG } else { m + ((a - m).exp() + (b - m).exp()).ln() }
}

#[derive(Clone, Debug)]
pub struct Score {
    units: Vec<(u8, u8, bool)>,
    /// Cost of entering at each position from filler: 0 past optional units only, log 0.5 past one required unit.
    entry: Vec<f32>,
    alpha: Vec<f32>,
    filler: f32,
    frames: usize,
    /// Entering from filler: after any frame (`wait` its path, which pays `pen` a frame whose strongest class is a
    /// phone), or only at the first frame.
    lead: bool,
    pen: f32,
    wait: f32,
}

impl Score {
    pub fn new(units: &[(u8, u8, bool)]) -> Self {
        let mut req = 0;
        let entry = units
            .iter()
            .map(|u| {
                let c = match req {
                    0 => 0.0,
                    1 => -std::f32::consts::LN_2,
                    _ => NEG,
                };
                req += usize::from(!u.2);
                c
            })
            .collect();
        Score { units: units.to_vec(), entry, alpha: vec![NEG; units.len()], filler: 0.0, frames: 0, lead: true, pen: 0.0, wait: 0.0 }
    }

    /// `new` whose filler frames before the reader enters cost `pen` each where a phone is the strongest class.
    pub fn waiting(units: &[(u8, u8, bool)], pen: f32) -> Self {
        Score { pen, ..Score::new(units) }
    }

    /// The reader is in the window at its first frame: entered there only, past up to `skip` required units free.
    pub fn held(units: &[(u8, u8, bool)], skip: usize) -> Self {
        let mut req = 0;
        let entry = units
            .iter()
            .map(|u| {
                let c = if req <= skip { 0.0 } else { NEG };
                req += usize::from(!u.2);
                c
            })
            .collect();
        Score { entry, lead: false, ..Score::new(units) }
    }

    /// One more frame of log-posteriors; false, and nothing changes, once `W` frames are in: a Score spans the first
    /// `W` frames pushed since `new` (no running window; start another for later frames).
    pub fn push(&mut self, row: &[f32]) -> bool {
        if self.frames >= W {
            return false;
        }
        let (mut from, mut prev) = (NEG, NEG);
        for i in 0..self.units.len() {
            let (u, alt, _) = self.units[i];
            let m = if alt > 0 { lse(row[u as usize], row[alt as usize]) } else { row[u as usize] };
            // Every earlier position with only optional ones between: the one before, and its own sources if it is optional.
            if i > 0 {
                from = if self.units[i - 1].2 { lse(prev, from) } else { prev };
            }
            prev = self.alpha[i];
            let wait = if self.lead || self.frames == 0 { self.wait + self.entry[i] } else { NEG };
            let into = lse(from, wait);
            self.alpha[i] = lse(prev + lse(row[0], m), into + m);
        }
        let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        self.filler += top;
        self.wait += if self.pen > 0.0 && row[0] < top { top - self.pen } else { top };
        self.frames += 1;
        true
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    /// S: log Σ over end positions; NEG before any frame or with no units.
    pub fn total(&self) -> f32 {
        self.alpha.iter().fold(NEG, |a, &b| lse(a, b))
    }

    /// F: Σ log max(p_blank, max_u p_u) over the same frames.
    pub fn filler(&self) -> f32 {
        self.filler
    }

    /// (S − F) per frame.
    pub fn llr(&self) -> f32 {
        if self.frames == 0 { 0.0 } else { (self.total() - self.filler) / self.frames as f32 }
    }

    /// The best end position's offset in the window: where the reader is now.
    pub fn offset(&self) -> usize {
        (0..self.alpha.len()).max_by(|&a, &b| self.alpha[a].total_cmp(&self.alpha[b]).then(b.cmp(&a))).unwrap_or(0)
    }
}

/// S1 over the last `W` of `rows`.
pub fn score(units: &[(u8, u8, bool)], rows: &[impl AsRef<[f32]>]) -> Score {
    let mut s = Score::new(units);
    for r in &rows[rows.len().saturating_sub(W)..] {
        s.push(r.as_ref());
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::score_units;

    /// Every path spelled out: filler frames, then a position entered (past optional units, or past the first required
    /// one at log 0.5), then stays and moves on over optional units only. Per end position, log Σ.
    fn brute(units: &[(u8, u8, bool)], rows: &[Vec<f32>]) -> Vec<f32> {
        let l = units.len();
        let em = |r: &[f32], i: usize| {
            let (u, a, _) = units[i];
            if a > 0 { lse(r[u as usize], r[a as usize]) } else { r[u as usize] }
        };
        let fill = |r: &[f32]| r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let entry = |i: usize| match units[..i].iter().filter(|u| !u.2).count() {
            0 => 0.0,
            1 => -std::f32::consts::LN_2,
            _ => NEG,
        };
        let moves = |a: usize, b: usize| b > a && units[a + 1..b].iter().all(|u| u.2);
        let mut ends = vec![NEG; l];
        // A path: state per frame, l = filler (before entering).
        let total = (l + 1).pow(rows.len() as u32);
        for code in 0..total {
            let path: Vec<usize> = (0..rows.len()).map(|t| code / (l + 1).pow(t as u32) % (l + 1)).collect();
            let mut s = 0.0;
            let mut prev: Option<usize> = None;
            let mut ok = true;
            for (t, &st) in path.iter().enumerate() {
                let r = &rows[t];
                s += match (prev, st == l) {
                    (None, true) => fill(r),
                    (None, false) => entry(st) + em(r, st),
                    (Some(_), true) => {
                        ok = false;
                        0.0
                    }
                    (Some(p), false) if p == st => lse(r[0], em(r, st)),
                    (Some(p), false) if moves(p, st) => em(r, st),
                    _ => {
                        ok = false;
                        0.0
                    }
                };
                if st < l {
                    prev = Some(st);
                }
            }
            if ok && s > NEG / 2.0 && let Some(e) = prev {
                ends[e] = lse(ends[e], s);
            }
        }
        ends
    }

    /// Deterministic log-posterior rows over 8 classes.
    fn rows(n: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                let v: Vec<f32> = (0..8)
                    .map(|_| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0
                    })
                    .collect();
                let z = v.iter().map(|a| a.exp()).sum::<f32>().ln();
                v.iter().map(|a| a - z).collect()
            })
            .collect()
    }

    #[test]
    fn the_forward_pass_sums_every_path() {
        let windows: [&[(u8, u8, bool)]; 3] = [&[(1, 0, false), (2, 3, false), (4, 0, true), (5, 0, false)], &[(6, 0, true), (1, 0, false), (2, 0, false), (3, 0, false)], &[(7, 0, false)]];
        for (k, units) in windows.iter().enumerate() {
            let r = rows(5, k as u64 + 7);
            let ends = brute(units, &r);
            let s = score(units, &r);
            let want = ends.iter().fold(NEG, |a, &b| lse(a, b));
            assert!((s.total() - want).abs() < 1e-4, "{k}: {} vs {want}", s.total());
            let best = (0..ends.len()).max_by(|&a, &b| ends[a].total_cmp(&ends[b]).then(b.cmp(&a))).unwrap();
            assert_eq!(s.offset(), best);
            let f: f32 = r.iter().map(|r| r.iter().copied().fold(f32::NEG_INFINITY, f32::max)).sum();
            assert!((s.filler() - f).abs() < 1e-5 && (s.llr() - (want - f) / 5.0).abs() < 1e-4);
        }
    }

    fn peaky(units: &[u8], blanks: usize) -> Vec<Vec<f32>> {
        let mut out = vec![];
        for &u in units {
            for k in 0..=blanks {
                let mut r = vec![0.002f32.ln(); 8];
                r[if k == 0 { u as usize } else { 0 }] = 0.95f32.ln();
                out.push(r);
            }
        }
        out
    }

    #[test]
    fn a_clean_reading_scores_as_the_offline_aligner_and_beats_other_windows() {
        let units = [(1, 0, false), (2, 0, false), (3, 0, false), (4, 0, false), (5, 0, false)];
        let r = peaky(&[1, 2, 3, 4, 5], 2);
        let s = score(&units, &r);
        let offline = score_units(&units, &r);
        // The aligner's path plus, as filler, the first spike with the first unit deleted after it (half as likely).
        assert!(s.total() >= offline - 1e-4 && s.total() - offline < 1.5f32.ln() + 0.05, "{} vs {offline}", s.total());
        assert_eq!(s.offset(), 4);
        let skipped = [(1, 0, false), (3, 0, false), (4, 0, false), (5, 0, false), (6, 0, false)];
        let other = [(6, 0, false), (7, 0, false), (1, 0, false), (2, 0, false), (3, 0, false)];
        assert!(s.llr() > score(&skipped, &r).llr() && score(&skipped, &r).llr() > score(&other, &r).llr());
        let late = peaky(&[2, 3, 4], 2);
        assert!((score(&units, &late).llr() - s.llr()).abs() < 0.2 + std::f32::consts::LN_2 / 9.0, "a deleted first unit costs log 0.5");
        assert_eq!(score(&units, &late).offset(), 3);
    }

    #[test]
    fn pushing_frames_keeps_the_first_w_and_the_batch_takes_the_last_w() {
        let units = [(1, 0, false), (2, 3, true), (4, 0, false)];
        let r = rows(30, 3);
        let mut s = Score::new(&units);
        for (t, row) in r.iter().enumerate() {
            assert_eq!(s.push(row), t < W);
        }
        let b = score(&units, &r[..W]);
        assert_eq!((s.total().to_bits(), s.offset(), s.frames()), (b.total().to_bits(), b.offset(), W));
        let mut last = Score::new(&units);
        r[r.len() - W..].iter().for_each(|row| _ = last.push(row));
        let batch = score(&units, &r);
        assert_eq!((batch.total().to_bits(), batch.frames()), (last.total().to_bits(), W));
        assert_ne!(batch.total().to_bits(), s.total().to_bits());
        assert_eq!(Score::new(&[]).total(), NEG);
    }
}
