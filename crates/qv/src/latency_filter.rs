//! N1a (docs/research/nn-frontier.md): the tracker-matched causal filter over a closed hypothesis graph, on an arm's
//! posteriors with the flow weights its own tracker replay recorded (q, push and fit frozen; no global landing). Each
//! frame's mass on the truth, on far places, on formulas and in an abstain sink, which stays on the blank and a share
//! `x` of the phones and lands on that share (between a right place's ~1 and a wrong one's eps), as a position does.
use crate::latency_prec::{self as prec, Span};
use crate::latency_replay::Row;
use qv_track::filter::{Graph, Weights};
use qv_track::{BASMALA, Chain};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    /// The sink's emission: the blank and this share of the phones.
    pub x: f32,
    /// The jump mass's share that lands in the sink.
    pub sigma: f32,
    /// Loss: −ln(M_true + gamma·M_abstain) + c·max(0, M_far − m0), averaged over frames out in [t, t + win).
    pub gamma: f32,
    pub c: f32,
    pub m0: f32,
    pub win: f32,
    /// Nominal weights in place of the replay's (an ablation): q 1, advance 1 when voiced, the onset jump only.
    pub nominal: bool,
}

impl Opts {
    /// Whether two settings run the same forward (they differ in the loss alone).
    pub fn same_forward(&self, o: &Opts) -> bool {
        (self.x, self.sigma, self.nominal) == (o.x, o.sigma, o.nominal)
    }
}

/// The replay's weights with the tracker's state taken out: q 1, stay and advance 1 when voiced, no advance in a
/// pause, and only the onset jump (0.25; else the speech jump while voiced).
pub fn nominal(w: &Weights) -> Weights {
    let voiced = w.adv > 0.0;
    let lt = if w.lt >= 0.2 { 0.25 } else if voiced { 2e-4 } else { 0.0 };
    Weights { q: 1.0, w_stay: 1.0, adv: if voiced { 1.0 } else { 0.0 }, lt, ..*w }
}

impl Default for Opts {
    fn default() -> Self {
        Opts { x: 0.2, sigma: 0.13, gamma: 0.3, c: 3.0, m0: 0.3, win: 0.6, nominal: false }
    }
}

impl std::str::FromStr for Opts {
    type Err = String;
    fn from_str(s: &str) -> Result<Opts, String> {
        let mut o = Opts::default();
        for kv in s.split(',').filter(|k| !k.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("--filter-opts {kv}: KEY=VALUE"))?;
            let v: f32 = v.parse().map_err(|_| format!("--filter-opts {kv}: not a number"))?;
            match k {
                "x" => o.x = v,
                "sigma" => o.sigma = v,
                "gamma" => o.gamma = v,
                "c" => o.c = v,
                "m0" => o.m0 = v,
                "win" => o.win = v,
                "nominal" => o.nominal = v != 0.0,
                _ => return Err(format!("--filter-opts {k}: x, sigma, gamma, c, m0, win or nominal")),
            }
        }
        Ok(o)
    }
}

impl std::fmt::Display for Opts {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "x={},sigma={},gamma={},c={},m0={},win={}", self.x, self.sigma, self.gamma, self.c, self.m0, self.win)?;
        if self.nominal { write!(f, ",nominal=1") } else { Ok(()) }
    }
}

/// The closed graph of an item: its ayahs and 3 either side (same surah), the twin ayah and the next of every
/// look-alike continuation leaving them, the isti'adha and the basmala with al-Fatiha 1:2-1:3; whole ayahs, 4 gaps
/// before each stretch.
pub struct Closed {
    pub g: Graph,
    /// Chain word of each graph position (u32::MAX in a gap), and the graph positions where words start.
    word: Vec<u32>,
    starts: Vec<(u32, usize)>,
    /// Each surah (or formula) the graph touches: its words and their summed entry weight.
    surahs: Vec<(u32, u32, f32)>,
}

fn verse_of(ch: &Chain, w: u32) -> usize {
    ch.verse[w as usize] as usize
}

pub fn closed(ch: &Chain, spans: &[Span], edges: &[(u32, u32)]) -> Closed {
    let vmin = spans.iter().map(|s| verse_of(ch, s.1)).min().unwrap_or(0);
    let vmax = spans.iter().map(|s| verse_of(ch, s.2)).max().unwrap_or(0);
    let surah = |v: usize| ch.loc[ch.verse_first_word[v] as usize].0;
    let nv = ch.verse_first_word.len();
    let mut vs: BTreeSet<usize> = (vmin.saturating_sub(3)..(vmax + 4).min(nv)).filter(|&v| surah(v) == surah(vmin) || surah(v) == surah(vmax)).collect();
    let near = vs.clone();
    let twins: BTreeSet<usize> = edges.iter().filter(|e| near.contains(&verse_of(ch, e.0))).map(|e| verse_of(ch, e.1)).filter(|v| !near.contains(v)).take(32).collect();
    for v in twins {
        vs.extend([v, v + 1].into_iter().filter(|&x| x < nv && surah(x) == surah(v)));
    }
    let fatiha = ch.loc.iter().position(|&l| l == (1, 1, 1)).map(|w| verse_of(ch, w as u32));
    vs.extend(fatiha.into_iter().flat_map(|v| v..v + 3));
    for f in [ch.istiadha(), ch.extra(BASMALA)].into_iter().flatten() {
        vs.insert(verse_of(ch, ch.word[f.0]));
    }
    let mut pos: Vec<Option<usize>> = Vec::new();
    let mut prev = None;
    for &v in &vs {
        if prev.is_none_or(|p| p + 1 != v) {
            pos.extend([None; 4]);
        }
        let w0 = ch.verse_first_word[v] as usize;
        let w1 = ch.verse_first_word.get(v + 1).map_or(ch.words(), |&x| x as usize);
        let to = ch.word_start.get(w1).map_or(ch.len(), |&x| x as usize);
        pos.extend((ch.word_start[w0] as usize..to).map(Some));
        prev = Some(v);
    }
    let word: Vec<u32> = pos.iter().map(|p| p.map_or(u32::MAX, |j| ch.word[j])).collect();
    let starts = (0..pos.len()).filter_map(|i| pos[i].filter(|&j| ch.word_start[ch.word[j] as usize] as usize == j).map(|j| (ch.word[j], i))).collect();
    let mut surahs: Vec<(u32, u32, f32)> = Vec::new();
    for &(x, _) in &starts {
        if !surahs.iter().any(|s: &(u32, u32, f32)| (s.0..s.1).contains(&x)) {
            let (s, a) = (ch.loc[x as usize].0, ch.loc[x as usize].1);
            let same = |y: u32| ch.loc[y as usize].0 == s && (s > 0 || ch.loc[y as usize].1 == a);
            let sf = (0..=x).rev().take_while(|&y| same(y)).last().unwrap_or(x);
            let se = (x..ch.words() as u32).take_while(|&y| same(y)).last().unwrap_or(x) + 1;
            // As `jumps`: a formula's own range is empty.
            surahs.push((sf, se, if s == 0 { 0.0 } else { (sf..se).map(|y| ch.entry[y as usize]).sum() }));
        }
    }
    Closed { g: Graph::new(ch, pos), word, starts, surahs }
}

/// One frame's masses: on the truth (the words latency_prec does not score wrong), on places more than 5 words off,
/// on formulas, in the sink.
#[derive(Clone, Copy, Default, Debug)]
pub struct Mass {
    pub truth: f32,
    pub far: f32,
    pub formula: f32,
    pub sink: f32,
}

impl Mass {
    pub fn loss(&self, o: &Opts) -> f64 {
        let hit = f64::from(self.truth) + f64::from(o.gamma) * f64::from(self.sink + self.formula);
        -hit.max(1e-12).ln() + f64::from(o.c) * f64::from((self.far - o.m0).max(0.0))
    }
}

impl Closed {
    /// The jump landing of `jumps` (the tracker's back/forward/surah shares around the top word `m`, restricted to
    /// the graph), each weighed by its emission, as `push` lands them.
    fn land(&self, ch: &Chain, next: &mut [f32], m: u32, em: &[f32; 64], w: &Weights) {
        let v = verse_of(ch, m);
        let back_from = ch.verse_first_word[v.saturating_sub(3)];
        let fwd_to = ch.verse_first_word.get(v + 3).copied().unwrap_or(ch.words() as u32);
        let (sf, se, ts) = self.surahs.iter().find(|x| (x.0..x.1).contains(&m)).copied().unwrap_or((m, m + 1, ch.entry[m as usize]));
        let e = |x: u32| ch.entry[x as usize];
        let back = |x: u32| e(x) * (-((m - x) as f32) / 25.0).exp();
        let fwd = |x: u32| e(x) * (-((x - m) as f32) / 8.0).exp();
        let tot = |r: std::ops::Range<u32>, f: &dyn Fn(u32) -> f32| r.map(f).sum::<f32>();
        let (tb, tf) = (tot(back_from..m + 1, &back), tot(m + 1..fwd_to, &fwd));
        let at = |w: u32| self.starts.partition_point(|s| s.0 < w);
        for &(x, i) in &self.starts[at(back_from.min(sf))..at(fwd_to.max(se))] {
            let mut share = 0.0;
            if (back_from..=m).contains(&x) && tb > 0.0 {
                share += 0.70 * back(x) / tb;
            }
            if (m + 1..fwd_to).contains(&x) && tf > 0.0 {
                share += 0.12 * fwd(x) / tf;
            }
            if (sf..se).contains(&x) && ts > 0.0 {
                share += 0.05 * e(x) / ts;
            }
            if share > 0.0 {
                next[i] += w.temper(em[(self.g.cls[i] & 63) as usize]) * w.lt * share;
            }
        }
    }

    /// Each frame's masses against `spans` at its release time (`times`, s), from the item's first stamped word on.
    pub fn run(&self, ch: &Chain, rows: &[Row], weights: &[Weights], times: &[f32], (spans, surah): (&[Span], u16), o: &Opts) -> Vec<Mass> {
        let n = self.g.len();
        let tot: f32 = self.starts.iter().map(|&(x, _)| ch.entry[x as usize]).sum();
        let init = |alpha: &mut Vec<f32>| {
            alpha.fill(0.0);
            for &(x, i) in &self.starts {
                alpha[i] = (1.0 - o.sigma) * ch.entry[x as usize] / tot;
            }
            o.sigma
        };
        let (mut alpha, mut next) = (vec![0f32; n], vec![0f32; n]);
        let mut sink = init(&mut alpha);
        let mut out = Vec::with_capacity(rows.len());
        for (f, (row, w)) in rows.iter().zip(weights).enumerate() {
            let nw;
            let w = if o.nominal {
                nw = nominal(w);
                &nw
            } else {
                w
            };
            let p: Vec<f32> = row.iter().map(|v| v.exp()).collect();
            let em = self.g.emissions(&p);
            self.g.flow(&mut next, &alpha, &em, p[0], w);
            if w.lt > 0.0 {
                let top = (0..n).max_by(|&a, &b| alpha[a].total_cmp(&alpha[b])).unwrap_or(0);
                if self.word[top] != u32::MAX {
                    self.land(ch, &mut next, self.word[top], &em, w);
                }
            }
            let (es, el) = (w.temper(p[0] + o.x * (1.0 - p[0])), w.temper(o.x * (1.0 - p[0])));
            let s_next = es * w.w_stay * sink * (1.0 - w.lt) + el * w.lt * o.sigma;
            let z = next.iter().sum::<f32>() + s_next;
            if z > 0.0 && z.is_finite() {
                for (a, &x) in alpha.iter_mut().zip(&next) {
                    let v = x / z;
                    *a = if v < 1e-30 { 0.0 } else { v };
                }
                sink = s_next / z;
            } else {
                sink = init(&mut alpha);
            }
            out.push(self.masses(ch, &alpha, sink, (spans, surah), times[f]));
        }
        out
    }

    fn masses(&self, ch: &Chain, alpha: &[f32], sink: f32, (spans, surah): (&[Span], u16), t: f32) -> Mass {
        let mut m = Mass { sink, ..Mass::default() };
        if spans.is_empty() || t < spans[0].0 {
            return m;
        }
        for (i, &a) in alpha.iter().enumerate().filter(|x| *x.1 > 0.0) {
            let x = self.word[i];
            let l = ch.loc[x as usize];
            if l.0 == 0 || (surah != 1 && (l.0, l.1) == (1, 1)) {
                m.formula += a;
                continue;
            }
            match prec::off(spans, t, x) {
                0 => m.truth += a,
                d if d > 5 => m.far += a,
                _ => {}
            }
        }
        m
    }
}

#[cfg(test)]
#[path = "latency_filter_tests.rs"]
mod tests;
