use qv_text::phonemize::{HOLD_ARID, HOLD_GHUNNAH, HOLD_LAZIM, HOLD_MUNFASIL, HOLD_MUTTASIL, HOLD_NATURAL, HOLD_NONE, MADD_ARID, MADD_LAZIM, MADD_MUNFASIL, MADD_MUTTASIL, MADD_TABII};
use qv_text::reference::{Reference, Word};

/// The whole Quran as one chain of unit positions, in mushaf order.
#[derive(Clone)]
pub struct Chain {
    pub unit: Vec<u8>,
    /// Second acceptable unit at this position (0 = none).
    pub alt: Vec<u8>,
    /// Position may be skipped at no cost (pause tails, hamzat al-wasl prefix).
    pub opt: Vec<bool>,
    pub word: Vec<u32>,
    /// Letter ordinal within the word for each position.
    pub letter: Vec<u16>,
    /// Madd class per position (`qv_text::phonemize::MADD_*`).
    pub madd: Vec<u8>,
    /// Timing kind per position (`qv_text::phonemize::HOLD_*`): from the tajweed colours, or from `madd` alone with
    /// a reference built before them.
    pub hold: Vec<u8>,
    /// The start form's prefix (hamzat al-wasl read when a reading starts on the word): it takes no time in flow.
    pub wasl: Vec<bool>,
    /// Per word: first position, location (surah, ayah, word), entry weight b(w), verse index.
    pub word_start: Vec<u32>,
    pub loc: Vec<(u16, u16, u16)>,
    pub entry: Vec<f32>,
    pub verse: Vec<u32>,
    /// Per word: it carries a waqf mark where a reader may stop (not ۙ, where they should not).
    pub waqf: Vec<bool>,
    /// Per verse: first word.
    pub verse_first_word: Vec<u32>,
}

/// Words read with ص or س depending on the tariq: both are accepted (DESIGN §4.1 rows 4–6).
const SAD_SIN: &[(u16, u16, u16)] = &[(2, 245, 14), (7, 69, 22), (88, 22, 2), (52, 37, 7)];
/// Sakt sites whose final sākin merges into the next word when read through (idraj, §4.1 row 3).
const SAKT_MERGE: &[(u16, u16, u16)] = &[(75, 27, 2), (83, 14, 2)];

/// Formulas said around the reading, located as surah 0 (`Chain::add_extra`): the isti'adha
/// (أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيۡطَٰنِ ٱلرَّجِيمِ, readers often begin with it: about 1% of the prior
/// before anything is heard) and صَدَقَ ٱللَّهُ ٱلۡعَظِيمُ, said when finishing, in its short form and with
/// ٱلۡعَلِيُّ. 0:2 is the basmala where al-Fatiha's is not on screen: the chain follows it as 1:1, and
/// the tracker reports it as 0:2 (`Tracker::push`). Between the surahs from ad-Duha to an-Nas some
/// readers say the takbir (ٱللَّهُ أَكۡبَرُ), after the tahlil (لَآ إِلَٰهَ إِلَّا ٱللَّهُ وَٱللَّهُ أَكۡبَرُ),
/// or with the tahmid as well (… وَلِلَّهِ ٱلۡحَمۡدُ).
pub const ISTIADHA: u16 = 1;
pub const BASMALA: u16 = 2;
pub const CLOSING: u16 = 3;
pub const CLOSING_LONG: u16 = 4;
pub const TAKBIR: u16 = 5;
pub const TAHLIL: u16 = 6;
pub const TAHMID: u16 = 7;

const WAQF: &[char] = &['\u{6D6}', '\u{6D7}', '\u{6D8}', '\u{6D9}', '\u{6DA}', '\u{6DB}'];
/// Marks where a reader may stop (`Chain::waqf`).
const STOPS: &[char] = &['\u{6D6}', '\u{6D7}', '\u{6D8}', '\u{6DA}', '\u{6DB}', '\u{6DC}'];

impl Chain {
    pub fn new(r: &Reference) -> Self {
        let mut c = Chain {
            unit: vec![],
            alt: vec![],
            opt: vec![],
            word: vec![],
            letter: vec![],
            madd: vec![],
            hold: vec![],
            wasl: vec![],
            word_start: vec![],
            loc: vec![],
            entry: vec![],
            verse: vec![],
            waqf: vec![],
            verse_first_word: vec![],
        };
        for (vi, v) in r.verses.iter().enumerate() {
            c.verse_first_word.push(c.loc.len() as u32);
            let words = r.verse_words(v);
            for (i, w) in words.iter().enumerate() {
                let prev_waqf = i > 0 && words[i - 1].text.chars().any(|ch| WAQF.contains(&ch));
                let mut b = if i == 0 { 1.0 } else if prev_waqf { 0.6 } else { 0.15 };
                if i == 0 && v.ayah == 1 {
                    b *= 4.0;
                }
                c.add_word(w, (w.surah, w.ayah, w.pos), b, vi as u32);
            }
        }
        c.apply_variants();
        c.add_extra(r, ISTIADHA, &[(2, 67, 15), (16, 98, 5), (16, 98, 6), (16, 98, 7), (16, 98, 8)], (200.0, 0.15));
        // No prior: only a jump from an ayah's end the reader paused at leads into it (`Tracker::jumps`).
        c.add_extra(r, CLOSING, &[(3, 95, 2), (3, 95, 3), (2, 255, 50)], (0.0, 0.0));
        c.add_extra(r, CLOSING_LONG, &[(3, 95, 2), (3, 95, 3), (2, 255, 49), (2, 255, 50)], (0.0, 0.0));
        // Only from the end of a surah from al-Layl on (`Tracker::push`, `Tracker::jumps`).
        let tahlil = [(37, 35, 6), (37, 35, 7), (37, 35, 8), (37, 35, 9), (2, 19, 17), (40, 10, 7)];
        c.add_extra(r, TAKBIR, &[(37, 35, 9), (40, 10, 7)], (0.0, 0.0));
        c.add_extra(r, TAHLIL, &tahlil, (0.0, 0.0));
        c.add_extra(r, TAHMID, &[&tahlil[..], &[(2, 115, 1), (1, 2, 1)]].concat(), (0.0, 0.0));
        c
    }

    fn add_word(&mut self, w: &Word, loc: (u16, u16, u16), entry: f32, verse: u32) {
        let wi = self.loc.len() as u32;
        self.loc.push(loc);
        self.entry.push(entry);
        self.verse.push(verse);
        self.waqf.push(w.text.chars().any(|c| STOPS.contains(&c)));
        self.word_start.push(self.unit.len() as u32);
        let prefix = w.start.len() - w.connected.len();
        for &u in &w.start[..prefix] {
            let n = self.unit.len();
            self.push(u, 0, true, wi, 0, 0, HOLD_NONE);
            if self.unit.len() > n {
                self.wasl[n] = true;
            }
        }
        let keep = w.connected.iter().zip(&w.pause).take_while(|(a, b)| a == b).count();
        for (k, &u) in w.connected.iter().enumerate() {
            let l = w.letters.get(k).copied().unwrap_or(0);
            let m = w.madd.get(k).copied().unwrap_or(0);
            let h = w.hold.get(k).copied().unwrap_or_else(|| madd_hold(u, m));
            if k < keep {
                self.push(u, 0, false, wi, l, m, h);
            } else if k == keep {
                let alt = w.pause.get(keep).copied().unwrap_or(0);
                self.push(u, alt, alt == 0, wi, l, m, h);
            } else {
                self.push(u, 0, true, wi, l, m, h);
            }
        }
    }

    /// A formula said around the reading but not part of the mushaf, located as surah 0 `ayah`
    /// and built from the same words in the mushaf: an extra verse after the last one, so its audio
    /// has a place to go instead of pulling the search elsewhere. Nothing flows into it from the
    /// verse before it in the chain; the tracker leads into and out of it (`Chain::extra`). `entry`:
    /// the prior weights of its first word and of the others.
    fn add_extra(&mut self, r: &Reference, ayah: u16, locs: &[(u16, u16, u16)], entry: (f32, f32)) {
        let at = |&(s, a, p): &(u16, u16, u16)| r.words.iter().find(|w| (w.surah, w.ayah, w.pos) == (s, a, p));
        let words: Vec<&Word> = locs.iter().filter_map(at).collect();
        if words.len() != locs.len() {
            return;
        }
        let verse = self.verse_first_word.len() as u32;
        self.verse_first_word.push(self.loc.len() as u32);
        for (i, w) in words.iter().enumerate() {
            self.add_word(w, (0, ayah, i as u16 + 1), if i == 0 { entry.0 } else { entry.1 }, verse);
        }
    }

    /// First and last chain positions of the formula located as surah 0 `ayah`, if present.
    pub fn extra(&self, ayah: u16) -> Option<(usize, usize)> {
        let first = self.loc.iter().rposition(|&l| l == (0, ayah, 1))?;
        let last = (first..self.loc.len()).take_while(|&w| self.loc[w].0 == 0 && self.loc[w].1 == ayah).last()?;
        Some((self.word_start[first] as usize, self.word_start.get(last + 1).map_or(self.unit.len(), |&x| x as usize) - 1))
    }

    /// First and last chain positions of the isti'adha, if present.
    pub fn istiadha(&self) -> Option<(usize, usize)> {
        self.extra(ISTIADHA)
    }

    fn apply_variants(&mut self) {
        let (s, sad) = (qv_text::units::id("s"), qv_text::units::id("S"));
        for (w, loc) in self.loc.clone().iter().enumerate() {
            let start = self.word_start[w] as usize;
            let end = self.word_start.get(w + 1).map_or(self.unit.len(), |&x| x as usize);
            if SAD_SIN.contains(loc) {
                for j in start..end {
                    if self.unit[j] == s || self.unit[j] == sad {
                        self.alt[j] = if self.unit[j] == s { sad } else { s };
                    }
                }
            }
            if SAKT_MERGE.contains(loc) && end > start {
                self.opt[end - 1] = true;
            }
        }
    }

    /// A unit repeated across a word boundary is one sound (idgham): its position keeps the larger timing kind.
    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, u: u8, alt: u8, opt: bool, word: u32, letter: u16, madd: u8, hold: u8) {
        if self.unit.last() == Some(&u) && self.word.last().is_some_and(|&w| w + 1 >= word) {
            if let Some(h) = self.hold.last_mut() {
                *h = (*h).max(hold);
            }
            return;
        }
        self.unit.push(u);
        self.alt.push(alt);
        self.opt.push(opt);
        self.word.push(word);
        self.letter.push(letter);
        self.madd.push(madd);
        self.hold.push(hold);
        self.wasl.push(false);
    }

    /// Hash of the 12 units ending at each position: positions with equal hashes are recited
    /// identically so far (e.g. الٓمٓ opening six surahs), and audio alone cannot separate them.
    pub fn context_hashes(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.unit.len());
        for j in 0..self.unit.len() {
            // Context stops at the ayah start: a reader starting an ayah gives no evidence of what
            // precedes it, so identical openings (الٓمٓ …) must hash alike.
            let verse_start = self.word_start[self.verse_first_word[self.verse[self.word[j] as usize] as usize] as usize] as usize;
            let from = j.saturating_sub(11).max(verse_start);
            let h = self.unit[from..=j].iter().fold(0xcbf29ce484222325u64, |h, &u| (h ^ u as u64).wrapping_mul(0x100000001b3));
            out.push(h);
        }
        out
    }

    /// Look-alike continuations (mutashabihat): wherever a run of 3+ words (10+ required units) is
    /// recited identically in 2–12 places, an edge from the run's last word in one place to the word
    /// after the run in another. A reader who slides from one ayah into its twin takes one. Also
    /// returns which words lie inside such runs.
    pub fn slide_edges(&self) -> (Vec<(u32, u32)>, Vec<bool>) {
        let n = self.words();
        let fnv = |h: u64, x: u64| (h ^ x).wrapping_mul(0x100000001b3);
        let span = |w: usize| self.word_start[w] as usize..self.word_start.get(w + 1).map_or(self.unit.len(), |&x| x as usize);
        // A word's sound: its required units (pause tails and hamzat al-wasl depend on context).
        // (The isti'adha is not mushaf text: its words never match anything.)
        let sound: Vec<u64> = (0..n).map(|w| if self.loc[w].0 == 0 { u64::MAX - w as u64 } else { span(w).filter(|&j| !self.opt[j]).fold(0xcbf29ce484222325, |h, j| fnv(h, self.unit[j] as u64)) }).collect();
        let units = |w: usize| span(w).filter(|&j| !self.opt[j]).count();
        let mut index: std::collections::HashMap<u64, Vec<usize>> = Default::default();
        for w in 0..n.saturating_sub(2) {
            index.entry(fnv(fnv(sound[w], sound[w + 1]), sound[w + 2])).or_default().push(w);
        }
        let mut edges = std::collections::BTreeSet::new();
        let mut shared = vec![false; n];
        for starts in index.values().filter(|s| (2..=12).contains(&s.len())) {
            for &p in starts {
                for &q in starts {
                    // A place never pairs with itself, and extending that run would scan to the chain's end.
                    if p == q {
                        continue;
                    }
                    let mut k = 3;
                    while p + k < n && q + k < n && sound[p + k] == sound[q + k] {
                        k += 1;
                    }
                    if p.abs_diff(q) < k || q + k >= n || (0..k).map(|i| units(p + i)).sum::<usize>() < 10 {
                        continue;
                    }
                    edges.insert(((p + k - 1) as u32, (q + k) as u32));
                    shared[p..p + k].iter_mut().for_each(|x| *x = true);
                }
            }
        }
        (edges.into_iter().collect(), shared)
    }

    pub fn len(&self) -> usize {
        self.unit.len()
    }

    pub fn is_empty(&self) -> bool {
        self.unit.is_empty()
    }

    /// Number of letters spanned by a word's units (for glyph-font progress display).
    pub fn word_letters(&self, w: u32) -> u16 {
        let s = self.word_start[w as usize] as usize;
        let e = self.word_start.get(w as usize + 1).map_or(self.unit.len(), |&x| x as usize);
        self.letter[s..e.max(s)].iter().max().map_or(1, |m| m + 1)
    }

    pub fn words(&self) -> usize {
        self.loc.len()
    }
}

/// A unit's timing kind from its madd class alone (a reference built before the tajweed colours were kept).
fn madd_hold(u: u8, madd: u8) -> u8 {
    match madd {
        MADD_TABII => HOLD_NATURAL,
        MADD_MUNFASIL => HOLD_MUNFASIL,
        MADD_MUTTASIL => HOLD_MUTTASIL,
        MADD_LAZIM => HOLD_LAZIM,
        MADD_ARID => HOLD_ARID,
        _ if qv_text::units::name(u) == "N" => HOLD_GHUNNAH,
        _ => HOLD_NONE,
    }
}
