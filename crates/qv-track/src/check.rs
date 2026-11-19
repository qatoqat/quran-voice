use crate::Chain;
use crate::align::Span;
use qv_text::units::{id, name};

#[derive(Debug, Clone, PartialEq)]
pub enum Issue {
    /// A different vowel than expected dominated the aligned frames.
    Vowel { expected: u8, heard: u8, ratio: f32 },
    /// Long vowel length in harakat (counts), with its madd class (`qv_text::phonemize::MADD_*`).
    Madd { counts: f32, class: u8 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub word: u32,
    pub letter: u16,
    pub pos: usize,
    pub issue: Issue,
}

const SHORT: [&str; 3] = ["a", "i", "u"];
const LONG: [&str; 3] = ["A", "I", "U"];

/// Interval from the consonant before position `i` (in `spans`) to the consonant after it, minus
/// silent frames. CTC spikes are not segment boundaries, but consonant spikes are well localised,
/// so consonant-to-consonant intervals measure syllable length far better than vowel spans.
fn syllable(chain: &Chain, spans: &[Span], i: usize, silent: &dyn Fn(usize) -> bool) -> Option<f32> {
    let is_cons = |k: usize| !matches!(name(chain.unit[spans[k].pos]), "a" | "i" | "u" | "A" | "I" | "U");
    let prev = (0..i).rev().find(|&k| is_cons(k))?;
    let next = (i + 1..spans.len()).find(|&k| is_cons(k))?;
    if next != i + 1 || prev + 1 != i {
        return None;
    }
    let (a, b) = (spans[prev].start, spans[next].start);
    let quiet = (a..b).filter(|&f| silent(f)).count();
    Some((b - a - quiet) as f32)
}

/// Vowel substitutions and madd lengths over an alignment. `harakah` is the reader's count length
/// in frames; pass `None` to estimate it from this alignment. `energy` (per frame) lets silent
/// frames be excluded from syllable intervals.
pub fn check(chain: &Chain, logp: &[impl AsRef<[f32]>], spans: &[Span], harakah: Option<f32>) -> (Vec<Finding>, f32) {
    check_with_energy(chain, logp, spans, harakah, None)
}

pub fn check_with_energy(chain: &Chain, logp: &[impl AsRef<[f32]>], spans: &[Span], harakah: Option<f32>, energy: Option<&[f32]>) -> (Vec<Finding>, f32) {
    let mut out = Vec::new();
    let vowel_set: Vec<u8> = SHORT.iter().chain(LONG.iter()).map(|v| id(v)).collect();
    let is_long = |u: u8| LONG.contains(&name(u));

    let floor = energy.map(|e| {
        let mut v = e.to_vec();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2] - 2.5
    });
    let silent = |f: usize| match (energy, floor) {
        (Some(e), Some(fl)) => e.get(f).is_some_and(|&x| x < fl),
        _ => false,
    };
    let median = |mut v: Vec<f32>| -> Option<f32> {
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let short: Vec<f32> = (0..spans.len()).filter(|&i| matches!(name(chain.unit[spans[i].pos]), "a" | "i" | "u")).filter_map(|i| syllable(chain, spans, i, &silent)).collect();
    let tabii: Vec<f32> = (0..spans.len()).filter(|&i| chain.madd[spans[i].pos] == qv_text::phonemize::MADD_TABII).filter_map(|i| syllable(chain, spans, i, &silent)).collect();
    // short ≈ c + h and tabi'i ≈ c + 2h, so h = tabi'i − short and c = short − h.
    let (s_med, t_med) = (median(short).unwrap_or(4.0), median(tabii).unwrap_or(7.0));
    let h = harakah.unwrap_or((t_med - s_med).max(1.0));
    let c = (s_med - h).max(0.0);

    for s in spans {
        let u = chain.unit[s.pos];
        if !vowel_set.contains(&u) {
            continue;
        }
        let frames = &logp[s.start..s.start + s.frames];
        let mean = |v: u8| frames.iter().map(|r| r.as_ref()[v as usize].exp()).sum::<f32>() / frames.len() as f32;
        let expected = mean(u) + if chain.alt[s.pos] > 0 { mean(chain.alt[s.pos]) } else { 0.0 };
        let (heard, best) = vowel_set
            .iter()
            .filter(|&&v| v != u && v != chain.alt[s.pos])
            .map(|&v| (v, mean(v)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let same_quality = name(heard).eq_ignore_ascii_case(name(u));
        if !same_quality && best > 0.15 && best > 2.0 * expected {
            out.push(Finding {
                word: chain.word[s.pos],
                letter: chain.letter[s.pos],
                pos: s.pos,
                issue: Issue::Vowel { expected: u, heard, ratio: best / expected.max(1e-4) },
            });
        }
        if is_long(u) {
            let i = spans.iter().position(|x| x.pos == s.pos).unwrap();
            if let Some(len) = syllable(chain, spans, i, &silent) {
                out.push(Finding {
                    word: chain.word[s.pos],
                    letter: chain.letter[s.pos],
                    pos: s.pos,
                    issue: Issue::Madd { counts: ((len - c) / h).max(0.0), class: chain.madd[s.pos] },
                });
            }
        }
    }
    (out, h)
}

/// Evidence on the tariq from munfasil lengths: log-likelihood ratio of qasr (2 counts, allowed only
/// by the Tayyibah) against tawassut/fuwayq (4–5 counts, the Shatibiyyah). Positive favours qasr.
pub fn munfasil_llr(findings: &[Finding]) -> (f32, usize) {
    let gauss = |x: f32, mu: f32, sd: f32| -0.5 * ((x - mu) / sd).powi(2) - sd.ln();
    let mut llr = 0.0;
    let mut n = 0;
    for f in findings {
        if let Issue::Madd { counts, class } = f.issue {
            if class == qv_text::phonemize::MADD_MUNFASIL {
                llr += gauss(counts, 2.0, 0.6) - gauss(counts, 4.5, 0.9);
                n += 1;
            }
        }
    }
    (llr, n)
}

/// Syllable intervals (frames, silence removed) of a reader's tabi'i, munfasil and muttasil madds
/// over one alignment, for the per-reader relative scale of DESIGN §14.1.
#[derive(Debug, Default, Clone)]
pub struct MaddSample {
    pub tabii: Vec<f32>,
    pub munfasil: Vec<(usize, f32)>,
    pub muttasil: Vec<f32>,
}

pub fn madd_sample(chain: &Chain, spans: &[Span], energy: Option<&[f32]>) -> MaddSample {
    let floor = energy.map(|e| {
        let mut v = e.to_vec();
        v.sort_by(f32::total_cmp);
        v[v.len() / 2] - 2.5
    });
    let silent = |f: usize| match (energy, floor) {
        (Some(e), Some(fl)) => e.get(f).is_some_and(|&x| x < fl),
        _ => false,
    };
    let mut out = MaddSample::default();
    for i in 0..spans.len() {
        let pos = spans[i].pos;
        // Pre-pausal madds are lengthened by the pause; leave them out.
        if chain.opt.get(pos + 1).copied().unwrap_or(true) {
            continue;
        }
        let Some(len) = syllable(chain, spans, i, &silent) else { continue };
        match chain.madd[pos] {
            qv_text::phonemize::MADD_TABII => out.tabii.push(len),
            qv_text::phonemize::MADD_MUNFASIL => out.munfasil.push((pos, len)),
            qv_text::phonemize::MADD_MUTTASIL => out.muttasil.push(len),
            _ => {}
        }
    }
    out
}

/// λ = (log d − log t) / (log M − log t): 0 = as short as tabi'i (qasr), 1 = as long as the
/// reader's own muttasil (tawassut). Returns (λ per munfasil site, median λ).
pub fn munfasil_lambda(s: &MaddSample) -> Option<(Vec<f32>, f32)> {
    let med = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let t = med(s.tabii.clone())?;
    let m = med(s.muttasil.clone())?;
    if m <= t * 1.2 {
        return None;
    }
    let l: Vec<f32> = s.munfasil.iter().map(|&(_, d)| (d.max(1.0).ln() - t.ln()) / (m.ln() - t.ln())).collect();
    let median = med(l.clone())?;
    Some((l, median))
}

/// Per-word goodness over an alignment: mean over the word's units of the best log-posterior the
/// unit (or its alternative) reaches on its aligned frames; a unit the path skipped scores `floor`.
/// Low scores mark omitted, substituted or badly garbled words.
pub fn word_scores(chain: &Chain, logp: &[impl AsRef<[f32]>], spans: &[Span], from: usize, to: usize, floor: f32) -> Vec<(u32, f32)> {
    let mut best = vec![floor; to - from];
    for s in spans {
        let u = chain.unit[s.pos] as usize;
        let alt = chain.alt[s.pos] as usize;
        let m = logp[s.start..s.start + s.frames]
            .iter()
            .map(|r| {
                let r = r.as_ref();
                if alt > 0 { r[u].max(r[alt]) } else { r[u] }
            })
            .fold(f32::NEG_INFINITY, f32::max);
        best[s.pos - from] = m.max(floor);
    }
    let mut out: Vec<(u32, f32, usize)> = Vec::new();
    for (k, p) in (from..to).enumerate() {
        if chain.opt[p] {
            continue;
        }
        let w = chain.word[p];
        match out.last_mut() {
            Some(last) if last.0 == w => {
                last.1 += best[k];
                last.2 += 1;
            }
            _ => out.push((w, best[k], 1)),
        }
    }
    out.into_iter().map(|(w, s, n)| (w, s / n as f32)).collect()
}

/// For each word of `from..to`: log-score gain of reading it twice (a repeated/added word) and
/// of skipping it (an omitted word), against the canonical reading of the span.
pub fn edit_gains(chain: &Chain, logp: &[impl AsRef<[f32]>], from: usize, to: usize) -> Vec<(u32, f32, f32)> {
    use crate::align::score_units;
    let item = |p: usize| (chain.unit[p], chain.alt[p], chain.opt[p]);
    let canonical: Vec<(u8, u8, bool)> = (from..to).map(item).collect();
    let base = score_units(&canonical, logp);
    let mut words: Vec<(u32, usize, usize)> = Vec::new();
    for p in from..to {
        let w = chain.word[p];
        match words.last_mut() {
            Some(last) if last.0 == w => last.2 = p + 1,
            _ => words.push((w, p, p + 1)),
        }
    }
    words
        .iter()
        .map(|&(w, a, b)| {
            let dup: Vec<_> = (from..b).chain(a..to).map(item).collect();
            let skip: Vec<_> = (from..a).chain(b..to).map(item).collect();
            (w, score_units(&dup, logp) - base, score_units(&skip, logp) - base)
        })
        .collect()
}
