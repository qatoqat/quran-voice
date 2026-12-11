use crate::units::{self, consonant, id};

/// One base letter with its combining marks and the tajweed rule classes that touch it. `own`: the rule whose tag
/// encloses the base letter itself; a tag often opens on the vowel mark of the letter before (م<rule
/// class=idgham_ghunnah>َن</rule>), which gives that letter the rule too, though it is not the one it colours.
#[derive(Debug, Default, Clone)]
struct Letter {
    base: char,
    marks: Vec<char>,
    rules: Vec<String>,
    own: Option<String>,
}

impl Letter {
    fn has_rule(&self, r: &str) -> bool {
        self.rules.iter().any(|x| x == r)
    }
    fn has_rule_prefix(&self, p: &str) -> bool {
        self.rules.iter().any(|x| x.starts_with(p))
    }
    fn has(&self, m: char) -> bool {
        self.marks.contains(&m)
    }
    fn vowelled(&self) -> bool {
        self.marks.iter().any(|m| matches!(m, '\u{64B}'..='\u{650}' | '\u{8F0}'..='\u{8F2}'))
    }
}

/// Phonemized word: connected form, form when it ends an utterance, and the form when it starts one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WordUnits {
    pub connected: Vec<u8>,
    /// Letter ordinal (k-th base letter of the word) each connected unit was read from.
    pub letters: Vec<u16>,
    /// Madd class per connected unit (see `MADD_*`); 0 for non-madd units.
    pub madd: Vec<u8>,
    /// Timing kind per connected unit (see `HOLD_*`), from the tajweed colours.
    pub hold: Vec<u8>,
    pub pause: Vec<u8>,
    pub start: Vec<u8>,
}

/// The small waw and ya (U+06E5, U+06E6) are letters: they are the long vowels of لَهُۥ and ٱلنَّبِيِّۦنَ.
fn is_mark(c: char) -> bool {
    matches!(c, '\u{64B}'..='\u{65F}' | '\u{670}' | '\u{6D6}'..='\u{6E4}' | '\u{6E7}'..='\u{6ED}' | '\u{8F0}'..='\u{8F2}')
}

fn parse(tajweed: &str) -> Vec<Letter> {
    let mut out: Vec<Letter> = Vec::new();
    let mut rule: Option<String> = None;
    let mut rest = tajweed;
    while let Some(c) = rest.chars().next() {
        if c == '<' {
            let end = rest.find('>').map(|e| e + 1).unwrap_or(rest.len());
            let tag = &rest[..end];
            rule = tag.strip_prefix("<rule class=").map(|t| t.trim_end_matches('>').to_string());
            rest = &rest[end..];
            continue;
        }
        if c == '&' {
            let end = rest.find(';').map(|e| e + 1).unwrap_or(c.len_utf8());
            rest = &rest[end..];
            continue;
        }
        rest = &rest[c.len_utf8()..];
        if is_mark(c) {
            if let Some(l) = out.last_mut() {
                l.marks.push(c);
                if let Some(r) = &rule {
                    if !l.rules.contains(r) {
                        l.rules.push(r.clone());
                    }
                }
            }
        } else if ('\u{621}'..='\u{64A}').contains(&c) || matches!(c, '\u{66E}' | '\u{671}' | '\u{6E5}' | '\u{6E6}') {
            out.push(Letter { base: c, marks: vec![], rules: rule.iter().cloned().collect(), own: rule.clone() });
        }
    }
    out
}

struct Out {
    u: Vec<u8>,
    letters: Vec<u16>,
    cur: u16,
    tanween: Option<char>,
    ta_marbuta: bool,
    silah: bool,
}

impl Out {
    fn last(&self) -> Option<&str> {
        self.u.last().map(|&x| units::name(x))
    }
    fn push(&mut self, n: &str) {
        self.u.push(id(n));
        self.letters.push(self.cur);
        self.tanween = None;
    }
    fn consonant(&mut self, n: &str) {
        if self.last() != Some(n) {
            self.push(n);
        }
    }
    /// Lengthen a trailing short vowel, or add the long one.
    fn long(&mut self, short: &str, long: &str) {
        if self.last() == Some(short) {
            self.u.pop();
            self.letters.pop();
        }
        if self.last() != Some(long) {
            self.push(long);
        }
    }
}

fn tanween_nasal(l: &Letter, o: &mut Out) {
    if l.has_rule("idgham_ghunnah") || l.has_rule("idgham_wo_ghunnah") {
        return;
    }
    if l.has_rule("iqlab") || l.has('\u{6E2}') || l.has('\u{6ED}') {
        o.push("m");
    } else if l.has_rule("ikhafa") {
        o.push("N");
    } else {
        o.push("n");
    }
}

fn marks(l: &Letter, o: &mut Out, last_letter: bool) {
    // A hamza written on another letter is read before its vowel, wherever the text puts the mark.
    let hamza = |m: &&char| matches!(**m, '\u{654}' | '\u{655}');
    for &m in l.marks.iter().filter(hamza).chain(l.marks.iter().filter(|m| !hamza(m))) {
        match m {
            // The small noon of 21:88.
            '\u{6E8}' => o.push("N"),
            '\u{64E}' => o.push("a"),
            '\u{64F}' => o.push("u"),
            '\u{650}' => o.push("i"),
            '\u{64B}' | '\u{8F0}' | '\u{64C}' | '\u{8F1}' | '\u{64D}' | '\u{8F2}' => {
                let (v, k) = match m {
                    '\u{64B}' | '\u{8F0}' => ("a", 'a'),
                    '\u{64C}' | '\u{8F1}' => ("u", 'u'),
                    _ => ("i", 'i'),
                };
                o.push(v);
                tanween_nasal(l, o);
                let _ = last_letter;
                o.tanween = Some(k);
            }
            '\u{670}' => o.long("a", "A"),
            '\u{654}' | '\u{655}' if !matches!(l.base, 'أ' | 'إ' | 'ؤ' | 'ئ' | 'ء') => o.consonant("'"),
            _ => {}
        }
    }
}

fn letter(ls: &[Letter], i: usize, o: &mut Out) {
    let l = &ls[i];
    let last_letter = i + 1 == ls.len();
    if l.has_rule("slnt") || l.has('\u{6DF}') || l.has('\u{6E0}') {
        return;
    }
    match l.base {
        'ٱ' => {}
        'ـ' => marks(l, o, last_letter),
        'ا' => {
            if l.has('\u{654}') || l.has('\u{655}') {
                o.consonant("'");
                marks(l, o, last_letter);
            } else if o.tanween.is_some() {
            } else if l.vowelled() {
                marks(l, o, last_letter);
            } else if o.last() == Some("a") {
                o.long("a", "A");
            }
        }
        'آ' => {
            o.consonant("'");
            o.push("A");
        }
        'ى' | 'ٮ' => {
            if o.tanween.is_some() && !l.vowelled() {
            } else if l.vowelled() {
                o.consonant("y");
                marks(l, o, last_letter);
            } else if l.has('\u{670}') || o.last() == Some("a") {
                o.long("a", "A");
            } else if o.last() == Some("i") {
                o.long("i", "I");
            }
        }
        'ۥ' => {
            o.long("u", "U");
            o.silah = last_letter;
        }
        'ۦ' => {
            o.long("i", "I");
            o.silah = last_letter;
        }
        'و' | 'ي' => {
            let (c, short, long) = if l.base == 'و' { ("w", "u", "U") } else { ("y", "i", "I") };
            let sukun = l.has('\u{6E1}') || l.has('\u{652}');
            if l.vowelled() || l.has('\u{651}') {
                o.consonant(c);
                marks(l, o, last_letter);
            } else if l.has('\u{670}') {
                o.long("a", "A");
            } else if sukun {
                o.consonant(c);
            } else if o.last() == Some(short) || o.last() == Some(long) {
                o.long(short, long);
                marks(l, o, last_letter);
            } else {
                o.consonant(c);
                marks(l, o, last_letter);
            }
        }
        'ة' => {
            o.consonant("t");
            o.ta_marbuta = last_letter;
            marks(l, o, last_letter);
        }
        'ن' if !l.vowelled() && !l.has('\u{651}') => {
            if l.has_rule("idgham_ghunnah") || l.has_rule("idgham_wo_ghunnah") {
            } else if l.has_rule("iqlab") || l.has('\u{6E2}') {
                o.consonant("m");
            } else if l.has_rule("ikhafa") {
                o.push("N");
            } else {
                o.consonant("n");
            }
        }
        'م' if !l.vowelled() && l.has_rule("idgham_shafawi") && !l.has('\u{651}') => {}
        'ل' if l.has('\u{651}') && l.has('\u{64E}') && i > 0 && ls[i - 1].base == 'ل' && ls.get(i + 1).is_some_and(|n| n.base == 'ه') => {
            o.consonant("l");
            o.push("A");
        }
        'ص' if l.has('\u{6DC}') => {
            o.consonant("s");
            marks(l, o, last_letter);
        }
        b => {
            // A bare lām (no vowel, no sukūn) before a letter with shaddah is the assimilated
            // article even when the source omits the laam_shamsiyah tag.
            let bare_lam = b == 'ل'
                && !l.has('\u{6E1}')
                && !l.has('\u{652}')
                && ls.get(i + 1).is_some_and(|n| n.has('\u{651}') && !matches!(n.base, 'ل' | 'ا'));
            let sakin_merged = !l.vowelled()
                && !l.has('\u{651}')
                && (l.has_rule("laam_shamsiyah") || l.has_rule_prefix("idgham_muta") || bare_lam);
            if let Some(c) = consonant(b) {
                if !sakin_merged {
                    o.consonant(c);
                }
            }
            marks(l, o, last_letter);
        }
    }
}

const LETTER_NAMES: &[(char, &str)] = &[
    ('ا', "' a l i f"),
    ('ل', "l A m"),
    ('م', "m I m"),
    ('ص', "S A d"),
    ('ر', "r A"),
    ('ك', "k A f"),
    ('ه', "h A"),
    ('ي', "y A"),
    ('ع', "E a y n"),
    ('ط', "T A"),
    ('س', "s I n"),
    ('ح', "H A"),
    ('ق', "q A f"),
    ('ن', "n U n"),
];

/// Disjoined letters (al-muqatta'at) are read by their names.
fn muqattaat(ls: &[Letter]) -> Option<Vec<u8>> {
    if ls.is_empty() || ls.iter().any(|l| l.vowelled()) {
        return None;
    }
    let mut u = Vec::new();
    for l in ls {
        let (_, n) = LETTER_NAMES.iter().find(|(c, _)| *c == l.base)?;
        u.extend(n.split(' ').map(id));
    }
    Some(u)
}

pub fn is_muqattaat_key(verse_key: &str, word: u32) -> bool {
    const KEYS: &[&str] = &[
        "2:1", "3:1", "7:1", "10:1", "11:1", "12:1", "13:1", "14:1", "15:1", "19:1", "20:1", "26:1",
        "27:1", "28:1", "29:1", "30:1", "31:1", "32:1", "36:1", "38:1", "40:1", "41:1", "42:1",
        "42:2", "43:1", "44:1", "45:1", "46:1", "50:1", "68:1",
    ];
    word == 1 && KEYS.contains(&verse_key)
}

pub const MADD_NONE: u8 = 0;
pub const MADD_TABII: u8 = 1;
pub const MADD_MUNFASIL: u8 = 2;
pub const MADD_MUTTASIL: u8 = 3;
pub const MADD_LAZIM: u8 = 4;
/// madda_permissible in the source: 'arid lil-sukun and lin.
pub const MADD_ARID: u8 = 5;

fn madd_classes(ls: &[Letter], units: &[u8], letters: &[u16]) -> Vec<u8> {
    let class_of = |l: &Letter| {
        if l.has_rule("madda_necessary") {
            MADD_LAZIM
        } else if l.has_rule("madda_obligatory_mottasel") {
            MADD_MUTTASIL
        } else if l.has_rule("madda_obligatory_monfasel") {
            MADD_MUNFASIL
        } else if l.has_rule("madda_permissible") {
            MADD_ARID
        } else {
            MADD_NONE
        }
    };
    // يَـٰٓ / هَـٰٓ before a hamza are tagged muttasil in the source but are munfasil in ruling.
    let vocative = ls.len() > 2 && matches!(ls[0].base, 'ي' | 'ه') && ls[1].base == 'ـ' && ls[1].has('\u{653}');
    units
        .iter()
        .zip(letters)
        .enumerate()
        .map(|(k, (&u, &l))| {
            if !matches!(units::name(u), "A" | "I" | "U") {
                return MADD_NONE;
            }
            let here = ls.get(l as usize).map(class_of).unwrap_or(MADD_NONE);
            let prev = if l > 0 { ls.get(l as usize - 1).map(class_of).unwrap_or(MADD_NONE) } else { MADD_NONE };
            let c = if here != MADD_NONE { here } else if prev != MADD_NONE { prev } else { MADD_TABII };
            if vocative && c == MADD_MUTTASIL && k <= 3 { MADD_MUNFASIL } else { c }
        })
        .collect()
}

pub const HOLD_NONE: u8 = 0;
pub const HOLD_SHADDAH: u8 = 1;
pub const HOLD_GHUNNAH: u8 = 2;
pub const HOLD_NATURAL: u8 = 3;
pub const HOLD_MUNFASIL: u8 = 4;
pub const HOLD_MUTTASIL: u8 = 5;
pub const HOLD_LAZIM: u8 = 6;
/// 'arid lil-sukun and lin: held where the reader stops.
pub const HOLD_ARID: u8 = 7;

fn has_hamza(l: &Letter) -> bool {
    matches!(l.base, 'ء' | 'أ' | 'إ' | 'ؤ' | 'ئ') || l.has('\u{654}') || l.has('\u{655}')
}

/// Muqatta'at names held as lazim (three units with a long vowel in the middle); the others are natural.
const MUQ_LAZIM: &[char] = &['ل', 'م', 'ص', 'ك', 'س', 'ق', 'ن'];

/// One timing kind per connected unit, from the mushaf's tajweed colours (DESIGN §33). Ghunnah: the ikhfa nasal,
/// a noon or meem mushaddad, the letter a noon, tanween or meem merges into with ghunnah (a waw or ya too, where
/// the text writes no shaddah), the m read under iqlab, a meem sakin hidden before b. Shaddah: the first consonant
/// of any other letter with one. Long vowels by `madd`, except a muttasil with no hamza after it in its word (waw
/// al-jama'a before a word that starts with one), which is munfasil; in the muqatta'at, lazim for the three-unit
/// names and the ya of 'ayn. `madd` itself is not touched: the tracker and the checker read it.
fn hold_classes(ls: &[Letter], units: &[u8], letters: &[u16], madd: &[u8], muqattaat: bool) -> Vec<u8> {
    let first_sounding = ls.iter().position(|l| l.base != 'ٱ').unwrap_or(0);
    let own = |l: &Letter, r: &str| l.own.as_deref() == Some(r);
    units
        .iter()
        .zip(letters)
        .enumerate()
        .map(|(k, (&u, &li))| {
            let l = ls.get(li as usize);
            let first_of_letter = k == 0 || letters[k - 1] != li;
            let name = units::name(u);
            let long = matches!(name, "A" | "I" | "U");
            match l {
                Some(l) if muqattaat => {
                    if long {
                        if MUQ_LAZIM.contains(&l.base) { HOLD_LAZIM } else { HOLD_NATURAL }
                    } else if l.base == 'ع' && name == "y" {
                        HOLD_LAZIM
                    } else {
                        HOLD_NONE
                    }
                }
                _ if long => match madd.get(k).copied().unwrap_or(MADD_NONE) {
                    MADD_TABII => HOLD_NATURAL,
                    MADD_MUNFASIL => HOLD_MUNFASIL,
                    MADD_MUTTASIL if !ls.get(li as usize + 1..).unwrap_or_default().iter().any(has_hamza) => HOLD_MUNFASIL,
                    MADD_MUTTASIL => HOLD_MUTTASIL,
                    MADD_LAZIM => HOLD_LAZIM,
                    MADD_ARID => HOLD_ARID,
                    _ => HOLD_NONE,
                },
                _ if name == "N" => HOLD_GHUNNAH,
                Some(l) if !matches!(name, "a" | "i" | "u") => {
                    let shaddah = l.has('\u{651}');
                    if matches!(l.base, 'ن' | 'م') && matches!(name, "n" | "m") && own(l, "ghunnah") {
                        HOLD_GHUNNAH
                    } else if first_of_letter
                        && li as usize == first_sounding
                        && matches!(l.base, 'ن' | 'م' | 'و' | 'ي')
                        && matches!(name, "n" | "m" | "w" | "y")
                        && (own(l, "idgham_ghunnah") || own(l, "idgham_shafawi"))
                    {
                        HOLD_GHUNNAH
                    } else if name == "m" && l.has_rule("iqlab") && ((l.base == 'ن' && own(l, "iqlab")) || !first_of_letter) {
                        HOLD_GHUNNAH
                    } else if name == "m" && l.base == 'م' && own(l, "ikhafa_shafawi") && !l.vowelled() && !shaddah {
                        HOLD_GHUNNAH
                    } else if first_of_letter && shaddah {
                        HOLD_SHADDAH
                    } else {
                        HOLD_NONE
                    }
                }
                _ => HOLD_NONE,
            }
        })
        .collect()
}

const WASL_KASR: &[&str] = &["ٱمشو", "ٱقضو", "ٱبنو", "ٱئتو", "ٱمضو"];

fn skeleton(ls: &[Letter]) -> String {
    ls.iter().map(|l| l.base).collect()
}

pub fn phonemize(tajweed: &str, muqattaat_word: bool) -> WordUnits {
    let ls = parse(tajweed);
    if muqattaat_word {
        if let Some(u) = muqattaat(&ls) {
            let letters = muqattaat_letters(&ls);
            let madd: Vec<u8> = u.iter().map(|&x| if matches!(units::name(x), "A" | "I" | "U") { MADD_LAZIM } else { MADD_NONE }).collect();
            let hold = hold_classes(&ls, &u, &letters, &madd, true);
            return WordUnits { connected: u.clone(), letters, madd, hold, pause: u.clone(), start: u };
        }
    }
    let mut o = Out { u: vec![], letters: vec![], cur: 0, tanween: None, ta_marbuta: false, silah: false };
    for i in 0..ls.len() {
        o.cur = i as u16;
        letter(&ls, i, &mut o);
    }
    let connected = o.u.clone();
    let letters = o.letters.clone();
    let madd = madd_classes(&ls, &connected, &letters);
    let hold = hold_classes(&ls, &connected, &letters, &madd, false);

    let mut pause = connected.clone();
    if let Some(k) = o.tanween {
        if matches!(pause.last().map(|&x| units::name(x)), Some("n" | "N" | "m")) {
            pause.pop();
        }
        pause.pop();
        if k == 'a' && !o.ta_marbuta {
            pause.push(id("A"));
        }
    } else if o.silah {
        pause.pop();
    } else if pause.last().is_some_and(|&x| units::is_short_vowel(x)) {
        pause.pop();
    }
    if o.ta_marbuta && pause.last() == Some(&id("t")) {
        *pause.last_mut().unwrap() = id("h");
    }

    let mut start = connected.clone();
    if ls.first().is_some_and(|l| l.base == 'ٱ') {
        let article = ls.get(1).is_some_and(|l| l.base == 'ل') && !matches!(skeleton(&ls).as_str(), "ٱلتقي" | "ٱلتقى" | "ٱلتفت");
        let v = if article {
            "a"
        } else if ls.get(2).is_some_and(|l| l.has('\u{64F}')) && !WASL_KASR.iter().any(|w| skeleton(&ls).starts_with(w)) {
            "u"
        } else {
            "i"
        };
        start.splice(0..0, [id("'"), id(v)]);
    }
    WordUnits { connected, letters, madd, hold, pause, start }
}

fn muqattaat_letters(ls: &[Letter]) -> Vec<u16> {
    let mut out = Vec::new();
    for (i, l) in ls.iter().enumerate() {
        if let Some((_, n)) = LETTER_NAMES.iter().find(|(c, _)| *c == l.base) {
            out.extend(std::iter::repeat_n(i as u16, n.split(' ').count()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::to_string;

    fn c(s: &str) -> String {
        to_string(&phonemize(s, false).connected)
    }

    #[test]
    fn basics() {
        assert_eq!(c("بِسۡمِ"), "b i s m i");
        assert_eq!(c("<rule class=ham_wasl>ٱ</rule><rule class=laam_shamsiyah>ل</rule>رَّحۡمَ<rule class=madda_normal>ـٰ</rule>نِ"), "r a H m A n i");
        assert_eq!(c("<rule class=ham_wasl>ٱ</rule>لۡعَ<rule class=madda_normal>ـٰ</rule>لَم<rule class=madda_permissible>ِي</rule>نَ"), "l E A l a m I n a");
        assert_eq!(c("كَفَرُو<rule class=slnt>اۡ</rule>"), "k a f a r U");
        assert_eq!(c("يُؤۡمِن<rule class=madda_permissible>ُو</rule>نَ"), "y u ' m i n U n a");
        assert_eq!(c("ءَأَ<rule class=ikhafa>نذ</rule>َرۡتَهُمۡ"), "' a ' a N dh a r t a h u m");
        let w = phonemize("<rule class=ham_wasl>ٱ</rule><rule class=laam_shamsiyah>ل</rule>رَّح<rule class=madda_permissible>ِي</rule>مِ", false);
        assert_eq!(to_string(&w.pause), "r a H I m");
        assert_eq!(to_string(&w.start), "' a r a H I m i");
        let lahu = phonemize("لَهُ<rule class=madda_normal>ۥ</rule>", false);
        assert_eq!((to_string(&lahu.connected), to_string(&lahu.pause)), ("l a h U".into(), "l a h".into()));
        assert_eq!(c("نَّبِيِّ<rule class=madda_permissible>ۦ</rule>نَ"), "n a b i y I n a");
        let k = phonemize("كَبِير\u{8F0}ا", false);
        assert_eq!(to_string(&k.pause), "k a b I r A");
        assert_eq!(c("<rule class=ham_wasl>ٱ</rule>للَّهِ"), "l A h i");
        assert_eq!(c("قَيِّم<rule class=idgham_wo_ghunnah>\u{8F0}ا</rule>"), "q a y i m a");
        assert_eq!(to_string(&phonemize("<rule class=ham_wasl>ٱ</rule>دۡعُو<rule class=slnt>اْ</rule>", false).start), "' u d E U");
    }

    /// Units with their timing kinds (`HOLD_*`, after a colon).
    fn holds(s: &str, muqattaat: bool) -> String {
        let w = phonemize(s, muqattaat);
        let unit = |(&u, &h): (&u8, &u8)| if h == HOLD_NONE { units::name(u).to_string() } else { format!("{}:{h}", units::name(u)) };
        w.connected.iter().zip(&w.hold).map(unit).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn hold_kinds_follow_the_tajweed_colours() {
        // 36:16:4, 78:1:1: noon and meem mushaddad.
        assert_eq!(holds("إ\u{650}<rule class=ghunnah>ن\u{651}</rule><rule class=madda_obligatory_monfasel>\u{64E}ا\u{653}</rule>", false), "' i n:2 A:4");
        assert_eq!(holds("ع\u{64E}<rule class=ghunnah>م\u{651}</rule>\u{64E}", false), "E a m:2 a");
        // 18:5:6, 18:5:14: the waw and ya a tanween or noon merges into, with no written shaddah; 2:8:3 and
        // 18:5:13, the words merged from, carry none (the tag opens on their vowel mark).
        assert_eq!(holds("<rule class=idgham_ghunnah>و</rule>\u{64E}ل\u{64E}ا", false), "w:2 a l A:3");
        assert_eq!(holds("<rule class=idgham_ghunnah>ي</rule>\u{64E}ق\u{64F}ول\u{64F}ون\u{64E}", false), "y:2 a q U:3 l U:3 n a");
        assert_eq!(holds("م<rule class=idgham_ghunnah>\u{64E}ن</rule>", false), "m a");
        assert_eq!(holds("إ<rule class=idgham_ghunnah>\u{650}ن</rule>", false), "' i");
        // 2:27:5 iqlab, 105:4:1 a meem hidden before b.
        assert_eq!(holds("م<rule class=iqlab>\u{650}ن\u{6E2}</rule>", false), "m i m:2");
        assert_eq!(holds("ت\u{64E}ر\u{6E1}م\u{650}يه<rule class=ikhafa_shafawi>\u{650}م</rule>", false), "t a r m I:3 h i m:2");
        // 18:50:6: waw al-jama'a before a word starting with a hamza is tagged muttasil and read munfasil; 2:5:1
        // has its hamza in the word.
        let sajadu = "ف\u{64E}س\u{64E}ج\u{64E}د<rule class=madda_obligatory_mottasel>\u{64F}و\u{653}</rule><rule class=slnt>ا\u{6E1}</rule>";
        assert_eq!(holds(sajadu, false), "f a s a j a d U:4");
        assert_eq!(phonemize(sajadu, false).madd.last(), Some(&MADD_MUTTASIL), "madd is untouched");
        let ulaika = "أ\u{64F}<rule class=slnt>و\u{6E1}</rule>ل\u{64E}<rule class=madda_obligatory_mottasel>ـ\u{670}\u{653}</rule>ئ\u{650}ك\u{64E}";
        assert_eq!(holds(ulaika, false), "' u l A:5 ' i k a");
        // 19:1:1 and 20:1:1: three-unit letter names and the ya of 'ayn are lazim, two-unit names natural.
        let kaf = "<rule class=madda_necessary>ك\u{653}</rule>هي<rule class=madda_necessary>ع\u{653}</rule><rule class=madda_necessary>ص\u{653}</rule>";
        assert_eq!(holds(kaf, true), "k A:6 f h A:3 y A:3 E a y:6 n S A:6 d");
        assert_eq!(holds("طه", true), "T A:3 h A:3");
        // 1:7:2: a plain shaddah.
        assert_eq!(holds("<rule class=ham_wasl>ٱ</rule>ل\u{651}\u{64E}ذ\u{650}ين\u{64E}", false), "l:1 a dh I:3 n a");
    }
}
