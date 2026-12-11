//! H's switchable members (docs/latency/round1.md, step 1), each off by default and added after every other member,
//! so with all of them off H is unchanged: QV_X_HYP_FWD=n, ayah starts v+3..v+n; QV_X_HYP_BACKW=n, word starts
//! w-2..w-n; QV_X_HYP_BASMALA=n, while the top is in the isti'adha or al-Fatiha (the basmala is chained as its 1:1), the
//! n surah openings holding the most mass over their first `SPAN` positions (QV_X_HYP_BSPAN), after the next surah and
//! the page's starts; QV_X_HYP_ECHO=n, places within n words that read as the top over its last `ECHO` required units;
//! QV_X_HYP_AYAHS=n, the n ayahs within QV_X_HYP_ARANGE ayahs (0: anywhere) holding the most mass over their first
//! `SPAN` positions.
use super::{Kind, Set};
use crate::Tracker;

/// Required units an echo shares with the top, ending at both.
pub const ECHO: usize = 6;
/// At most this many echoes, the nearest first.
const ECHOES: usize = 4;
/// Positions of a surah's opening whose mass ranks it (QV_X_HYP_BSPAN=0).
pub const SPAN: usize = 24;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Opts {
    pub fwd: usize,
    pub back_words: usize,
    pub basmala: usize,
    pub span: usize,
    pub echo: usize,
    pub ayahs: usize,
    pub arange: usize,
}

impl Opts {
    pub fn from_env() -> Self {
        let n = |k: &str| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        Opts { fwd: n("QV_X_HYP_FWD"), back_words: n("QV_X_HYP_BACKW"), basmala: n("QV_X_HYP_BASMALA"), span: n("QV_X_HYP_BSPAN"), echo: n("QV_X_HYP_ECHO"), ayahs: n("QV_X_HYP_AYAHS"), arange: n("QV_X_HYP_ARANGE") }
    }
}

/// The harness's spelling: switches joined by '+', each a name and its n (fwd5+backw3+basmala8+echo40); "off": none.
impl std::str::FromStr for Opts {
    type Err = String;
    fn from_str(s: &str) -> Result<Opts, String> {
        let mut o = Opts::default();
        for part in s.split('+').filter(|p| *p != "off") {
            let at = part.find(|c: char| c.is_ascii_digit()).ok_or_else(|| format!("{part}: a switch and its n"))?;
            let n = part[at..].parse().map_err(|_| format!("{part}: n"))?;
            match &part[..at] {
                "fwd" => o.fwd = n,
                "backw" => o.back_words = n,
                "basmala" => o.basmala = n,
                "bspan" => o.span = n,
                "echo" => o.echo = n,
                "ayahs" => o.ayahs = n,
                "arange" => o.arange = n,
                x => return Err(format!("{x}: fwd, backw, basmala, bspan, echo, ayahs or arange")),
            }
        }
        Ok(o)
    }
}

impl std::fmt::Display for Opts {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let on: Vec<String> = [("fwd", self.fwd), ("backw", self.back_words), ("basmala", self.basmala), ("bspan", self.span), ("echo", self.echo), ("ayahs", self.ayahs), ("arange", self.arange)].iter().filter(|x| x.1 > 0).map(|(k, n)| format!("{k}{n}")).collect();
        f.write_str(if on.is_empty() { "off".into() } else { on.join("+") }.as_str())
    }
}

impl Tracker {
    pub(super) fn more(&self, o: &Opts, set: &mut Set, (j, w, v): (usize, usize, usize)) {
        let ch = self.chain();
        let ws = |w: usize| ch.word_start.get(w).map(|&p| p as usize);
        // The rarest first: the caps cut the last ones.
        if o.basmala > 0 {
            for p in self.openings_by_mass(w, o.basmala, if o.span > 0 { o.span } else { SPAN }) {
                set.add(Kind::Opening, p);
            }
        }
        if o.echo > 0 {
            for p in self.echoes(j, o.echo) {
                set.add(Kind::Echo, p);
            }
        }
        for ahead in 3..=o.fwd {
            set.chain_add(Kind::SkipAyah, ch.verse_first_word.get(v + ahead).and_then(|&x| ws(x as usize)));
        }
        for back in 2..=o.back_words {
            set.chain_add(Kind::BackWord, w.checked_sub(back).and_then(ws));
        }
        if o.ayahs > 0 {
            for p in self.ayahs_by_mass(v, o.ayahs, o.arange) {
                set.add(Kind::Massed, p);
            }
        }
    }

    /// The mass on `span` positions from `p`, and where most of it is (`p` when none is).
    fn massed(&self, p: usize, span: usize) -> (f32, usize) {
        let r = p..(p + span).min(self.alpha.len());
        let best = r.clone().max_by(|&a, &b| self.alpha[a].total_cmp(&self.alpha[b]).then(b.cmp(&a))).unwrap_or(p);
        (r.map(|k| self.alpha[k]).sum(), if self.alpha[best] > 0.0 { best } else { p })
    }

    /// The `n` mushaf ayahs within `radius` ayahs of `v` (anywhere: 0) whose first `SPAN` positions hold the most mass,
    /// each where most of it is.
    pub(super) fn ayahs_by_mass(&self, v: usize, n: usize, radius: usize) -> Vec<usize> {
        let ch = self.chain();
        let nv = ch.verse_first_word.len();
        let r = if radius == 0 { 0..nv } else { v.saturating_sub(radius)..(v + radius + 1).min(nv) };
        let mut by: Vec<(f32, usize)> = r
            .map(|x| ch.verse_first_word[x] as usize)
            .filter(|&w| ch.loc[w].0 != 0)
            .map(|w| self.massed(ch.word_start[w] as usize, SPAN))
            .filter(|m| m.0 > 0.0)
            .collect();
        by.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        by.into_iter().take(n).map(|x| x.1).collect()
    }

    /// With the top's word `w` in the isti'adha or al-Fatiha: the surah the basmala most likely opens (after a surah's
    /// end), the page's ayah starts, then the `n` surah openings whose first `span` positions hold the most mass, each
    /// at its position holding the most (its start when none does).
    pub(super) fn openings_by_mass(&self, w: usize, n: usize, span: usize) -> Vec<usize> {
        let ch = self.chain();
        let ist = self.ist.is_some_and(|(a, b)| (ch.word[a] as usize..=ch.word[b] as usize).contains(&w));
        if !ist && ch.loc[w].0 != 1 {
            return Vec::new();
        }
        let (_, _, pref, next) = self.basmala_targets();
        let mut by: Vec<(f32, usize)> = self.after_basmala.1.iter().map(|&p| self.massed(p, span)).collect();
        by.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        next.map(|x| x.0).into_iter().chain(pref).chain(by.into_iter().take(n).map(|x| x.1)).collect()
    }

    /// Places within `radius` words of the top `j` (more than `ECHO` positions from it) whose last `ECHO` required
    /// units are the top's: the same phrase said again nearby, nearest first.
    pub(super) fn echoes(&self, j: usize, radius: usize) -> Vec<usize> {
        let ch = self.chain();
        let tail = |p: usize| {
            let mut t = [0u8; ECHO];
            let mut k = 0;
            for q in (0..=p).rev().filter(|&q| !ch.opt[q]) {
                t[k] = ch.unit[q];
                k += 1;
                if k == ECHO {
                    return Some(t);
                }
            }
            None
        };
        let Some(want) = tail(j) else { return Vec::new() };
        let w = ch.word[j] as usize;
        let at = |w: usize| ch.word_start.get(w).map_or(ch.len(), |&p| p as usize);
        let (lo, hi) = (at(w.saturating_sub(radius)), at(w + radius + 1));
        let mut out: Vec<usize> = (lo..hi).filter(|&p| p.abs_diff(j) > ECHO && ch.unit[p] == ch.unit[j] && tail(p) == Some(want)).collect();
        out.sort_by_key(|&p| (p.abs_diff(j), p));
        out.truncate(ECHOES);
        out
    }
}
