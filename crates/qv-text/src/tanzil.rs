//! The reference from open sources only: Tanzil's Uthmani text (tanzil.net, CC BY 3.0, used verbatim) and the tajweed
//! annotations made for it (github.com/cpfair/quran-tajweed, CC BY 4.0). Each word is given the tags `phonemize` reads.
use crate::reference::Reference;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize)]
struct Ayah {
    surah: u16,
    ayah: u16,
    annotations: Vec<Span>,
}

/// A rule over codepoints `start..end` of the ayah's line in Tanzil's file.
#[derive(Deserialize, Clone)]
struct Span {
    rule: String,
    start: usize,
    end: usize,
}

/// The annotations' rule names as the phonemizer knows them.
fn class(rule: &str) -> Option<&'static str> {
    Some(match rule {
        "ghunnah" => "ghunnah",
        "idghaam_ghunnah" => "idgham_ghunnah",
        "idghaam_no_ghunnah" => "idgham_wo_ghunnah",
        "idghaam_mutajanisayn" => "idgham_mutajanisayn",
        "idghaam_mutaqaribayn" => "idgham_mutaqaribayn",
        "idghaam_shafawi" => "idgham_shafawi",
        "ikhfa" => "ikhafa",
        "ikhfa_shafawi" => "ikhafa_shafawi",
        "iqlab" => "iqlab",
        "madd_2" => "madda_normal",
        "madd_246" => "madda_permissible",
        "madd_muttasil" => "madda_obligatory_mottasel",
        "madd_munfasil" => "madda_obligatory_monfasel",
        "madd_6" => "madda_necessary",
        "qalqalah" => "qalaqah",
        "hamzat_wasl" => "ham_wasl",
        "lam_shamsiyyah" => "laam_shamsiyah",
        "silent" => "slnt",
        _ => return None,
    })
}

/// A letter both copies write alike: they seat some hamzas differently (ء, or a mark on a tatweel).
fn is_letter(c: char) -> bool {
    matches!(c, '\u{622}'..='\u{63A}' | '\u{641}'..='\u{64A}' | '\u{671}')
}

/// `surah|ayah|text` lines; Tanzil's notice after them is left out of the words, not out of the file.
fn lines(path: &Path) -> Result<HashMap<(u16, u16), String>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let verse = |l: &str| -> Option<((u16, u16), String)> {
        let mut p = l.splitn(3, '|');
        Some(((p.next()?.parse().ok()?, p.next()?.parse().ok()?), p.next()?.to_string()))
    };
    let out: HashMap<_, _> = text.lines().filter_map(verse).collect();
    ensure!(out.len() == 6236, "{}: {} ayahs", path.display(), out.len());
    Ok(out)
}

/// One ayah's words with their tags.
fn tagged(text: &str, spans: &[Span]) -> Result<Vec<String>> {
    let chars: Vec<char> = text.chars().collect();
    let mut rule: Vec<Option<(&str, usize)>> = vec![None; chars.len()];
    for (n, s) in spans.iter().enumerate() {
        let name = class(&s.rule).with_context(|| format!("unknown rule {}", s.rule))?;
        ensure!(s.start < s.end && s.end <= chars.len(), "annotation {}..{} past the text", s.start, s.end);
        // A waw or ya that carries the dagger alif is written, not read; the alif on it is read. And the annotations
        // call the sad of 2:245 silent, which is read as a seen.
        if name == "slnt" && (chars.get(s.end) == Some(&'\u{670}') || chars[s.start] == 'ص') {
            continue;
        }
        // Iqlab is marked from the small meem on; the noon under it is the letter it changes.
        let start = if name == "iqlab" && chars[s.start] == '\u{6E2}' && s.start > 0 && chars[s.start - 1] == 'ن' { s.start - 1 } else { s.start };
        rule[start..s.end].fill(Some((name, n)));
    }
    let mut words = Vec::new();
    let (mut word, mut open) = (String::new(), None);
    for (i, &c) in chars.iter().enumerate() {
        let here = if c == ' ' { None } else { rule[i] };
        if here != open {
            if open.is_some() {
                word.push_str("</rule>");
            }
            if let Some((name, _)) = here {
                word.push_str(&format!("<rule class={name}>"));
            }
            open = here;
        }
        if c == ' ' {
            words.push(std::mem::take(&mut word));
        } else {
            word.push(c);
        }
    }
    if open.is_some() {
        word.push_str("</rule>");
    }
    words.push(word);
    words.retain(|w| !w.is_empty());
    Ok(words)
}

/// Each word's pause marks, from Tanzil's text with marks, where they stand as words of their own. `letters`: how many
/// letters each word has: the two copies part three words differently (بعدما, بعد ما), and are then matched by letters.
fn pauses(text: &str, letters: &[usize]) -> Result<Vec<String>> {
    let tokens: Vec<(usize, String)> = text
        .split_whitespace()
        .map(|t| (t.chars().filter(|&c| is_letter(c)).count(), t.chars().filter(|c| matches!(c, '\u{6D6}'..='\u{6DB}')).collect()))
        .collect();
    let same_words = tokens.iter().filter(|t| t.0 > 0).count() == letters.len();
    let mut out = vec![String::new(); letters.len()];
    let (mut word, mut read) = (0, 0);
    for (n, marks) in tokens {
        if n > 0 && read > 0 && (same_words || read == letters[word]) {
            (word, read) = (word + 1, 0);
        }
        read += n;
        out.get_mut(word).context("the copies part their words differently")?.push_str(&marks);
        ensure!(same_words || read <= letters[word], "the copies differ at word {}", word + 1);
    }
    ensure!(word + 1 == letters.len(), "the copies end differently");
    Ok(out)
}

impl Reference {
    /// `text`: the copy of Tanzil's text the annotations index; `marks`: Tanzil's text with pause marks;
    /// `annotations`: cpfair/quran-tajweed's JSON.
    pub fn from_tanzil(text: &Path, marks: &Path, annotations: &Path) -> Result<Self> {
        let (text, marks) = (lines(text)?, lines(marks)?);
        let ayahs: Vec<Ayah> = serde_json::from_slice(&std::fs::read(annotations)?).context("annotations")?;
        ensure!(ayahs.len() == 6236, "{} annotated ayahs", ayahs.len());
        let mut words = Vec::new();
        for v in &ayahs {
            let key = (v.surah, v.ayah);
            let mut w = tagged(&text[&key], &v.annotations).with_context(|| format!("{key:?}"))?;
            let letters: Vec<usize> = text[&key].split(' ').map(|w| w.chars().filter(|&c| is_letter(c)).count()).collect();
            let mut p = pauses(&marks[&key], &letters).with_context(|| format!("{key:?}"))?;
            // The basmala before a surah is no part of its first ayah (but 1:1 is the basmala itself).
            if v.ayah == 1 && v.surah != 1 && v.surah != 9 {
                w.drain(..4);
                p.drain(..4);
            }
            // إِلْ يَاسِينَ is one word of the mushaf, written with a space.
            if key == (37, 130) {
                let second = w.remove(3);
                w[2].push_str(&second);
                p.remove(2);
            }
            words.extend(w.into_iter().zip(p).enumerate().map(|(i, (w, p))| (v.surah, v.ayah, i as u16 + 1, w + &p, String::new())));
        }
        Self::from_words(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phonemize::phonemize;
    use crate::units::to_string;

    fn span(rule: &str, start: usize, end: usize) -> Span {
        Span { rule: rule.into(), start, end }
    }

    #[test]
    fn a_rule_over_two_words_tags_both() {
        // مِن قَبْلِ: the noon is hidden before the qaf.
        let w = tagged("مِن قَبْلِ", &[span("ikhfa", 2, 6), span("qalqalah", 6, 8)]).unwrap();
        assert_eq!(w, ["مِ<rule class=ikhafa>ن</rule>", "<rule class=ikhafa>قَ</rule><rule class=qalaqah>بْ</rule>لِ"]);
        assert_eq!(to_string(&phonemize(&w[0], false).connected), "m i N");
        assert_eq!(to_string(&phonemize(&w[1], false).connected), "q a b l i");
    }

    #[test]
    fn a_written_waw_keeps_its_dagger_alif() {
        // صَلَوٰة: the waw is silent, the alif on it is not.
        let w = tagged("صَلَوٰةِ", &[span("silent", 4, 5), span("madd_2", 5, 6)]).unwrap();
        assert_eq!(to_string(&phonemize(&w[0], false).connected), "S a l A t i");
    }

    #[test]
    fn pause_marks_belong_to_the_word_before() {
        assert!(pauses("لَا رَيْبَ ۛ فِيهِ ۛ هُدًى", &[2, 3, 3]).is_err(), "a word too many is refused");
        assert_eq!(pauses("لَا رَيْبَ ۛ فِيهِ ۛ هُدًى", &[2, 3, 3, 3]).unwrap(), ["", "\u{6DB}", "\u{6DB}", ""]);
        assert_eq!(pauses("بَعْدَ مَا سَمِعَهُ ۚ", &[5, 4]).unwrap(), ["", "\u{6DA}"], "two words of one copy are one of the other");
    }
}
