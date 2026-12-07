//! tilawa (`@tilawa/core` 1.0.0-rc.0, data/compare/tilawa) in `qv bench-per-pro`: its listener's greedy phonemes and
//! its reference (`assets/ref-v2.json`, quran-transcript 0.6.4) are muaalem-v3_2 tokens. `units` maps them onto ours:
//! shadda and ghunna are written as repeated letters and madd as repeated long-vowel letters, so a run is one unit,
//! as CTC and `Reference::span_units` merge them; a short vowel before its long letter is the long unit; the hidden
//! noon is `N`, the hidden meem (iqlab, ikhfa shafawi) `m`; qalqala, sakt and ishmam marks have no unit. `native`
//! keeps tilawa's own tokens, one id each, for its PER in its own inventory.
use anyhow::{Context, Result, bail};
use qv_text::units;
use std::collections::HashMap;
use std::path::Path;

/// muaalem-v3_2-phonemes in tilawa's order: token id `i + 1` is the i-th char, 0 is the blank.
pub const TOKENS: &str = "ءبتثجحخدذرزسشصضطظعغفقكلمنهوياۦۥ\u{64E}\u{64F}\u{650}\u{6EA}\u{640}\u{672}\u{687}\u{6BA}\u{6FE}\u{6DC}\u{619}";

fn unit(c: char) -> Option<&'static str> {
    Some(match c {
        'ا' | 'ـ' => "A",
        'ۦ' => "I",
        'ۥ' => "U",
        '\u{64E}' | '\u{6EA}' => "a",
        '\u{64F}' => "u",
        '\u{650}' => "i",
        'ٲ' => "'",
        'ں' => "N",
        '۾' => "m",
        'ڇ' | '\u{619}' | '\u{6DC}' => return None,
        c => units::consonant(c)?,
    })
}

/// A muaalem string as our units, repeats merged. Characters outside the inventory are refused.
pub fn units(mu: &str) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    for c in mu.chars() {
        anyhow::ensure!(TOKENS.contains(c), "{c:?} (U+{:04X}) is not a muaalem token", c as u32);
        let Some(u) = unit(c).map(units::id) else { continue };
        let short = match units::name(u) {
            "A" => Some("a"),
            "I" => Some("i"),
            "U" => Some("u"),
            _ => None,
        };
        if short.is_some_and(|s| out.last() == Some(&units::id(s))) {
            out.pop();
        }
        if out.last() != Some(&u) {
            out.push(u);
        }
    }
    Ok(out)
}

/// tilawa's own token ids, unmerged.
pub fn native(mu: &str) -> Result<Vec<u8>> {
    mu.chars().map(|c| TOKENS.chars().position(|t| t == c).map(|i| i as u8 + 1).with_context(|| format!("{c:?} is not a muaalem token"))).collect()
}

/// A native id's name: the letter, with a dotted circle under a combining mark.
pub fn name(id: u8) -> String {
    let c = TOKENS.chars().nth(id as usize - 1).unwrap_or('?');
    if matches!(c, '\u{619}' | '\u{64E}'..='\u{650}' | '\u{6DC}' | '\u{6EA}') { format!("\u{25CC}{c}") } else { c.to_string() }
}

/// tilawa's reference: each ayah's phonemes (`p`), opened after a pause and ended in its pause form.
pub struct MuRef {
    ayahs: HashMap<(u16, u16), String>,
}

impl MuRef {
    pub fn load(path: &Path) -> Result<MuRef> {
        let j: serde_json::Value = serde_json::from_reader(std::fs::File::open(path).with_context(|| path.display().to_string())?)?;
        let inv = j["inventory"]["tokens"].as_str().unwrap_or_default();
        if inv != TOKENS {
            bail!("{}: inventory {inv:?} is not muaalem-v3_2's", path.display());
        }
        let mut ayahs = HashMap::new();
        for a in j["ayahs"].as_array().into_iter().flatten() {
            let (Some(s), Some(n), Some(p)) = (a["s"].as_u64(), a["a"].as_u64(), a["p"].as_str()) else { bail!("{}: ayah without s, a, p", path.display()) };
            ayahs.insert((s as u16, n as u16), p.to_string());
        }
        Ok(MuRef { ayahs })
    }

    /// Ayahs `from..=to` of a surah, one after another.
    pub fn span(&self, s: u16, from: u16, to: u16) -> Option<String> {
        (from..=to).map(|a| self.ayahs.get(&(s, a)).map(String::as_str)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::per_align::align;
    use qv_text::reference::Reference;

    fn u(s: &str) -> Vec<u8> {
        s.split(' ').map(units::id).collect()
    }

    #[test]
    fn runs_merge_and_long_letters_absorb_their_short_vowel() {
        assert_eq!(units("بِسمِللَااهِررَحمَاانِررَحِۦۦم").unwrap(), u("b i s m i l A h i r a H m A n i r a H I m"));
        assert_eq!(units("يُںںںفِقُۥۥن").unwrap(), u("y u N f i q U n"));
        assert_eq!(units("ءَ۾۾۾بِءُۥۥنِۦۦ").unwrap(), u("' a m b i ' U n I"));
        assert_eq!(units("ءَلحَمدڇ").unwrap(), u("' a l H a m d"), "qalqala has no unit");
        assert_eq!(units("مَجڇر۪ــهَاا").unwrap(), u("m a j r A h A"));
        assert_eq!(units("ءِننننَ").unwrap(), u("' i n a"));
        assert_eq!(units("ِا").unwrap(), u("i A"), "a long letter after another vowel is its own unit");
        assert!(units("x").is_err());
        assert_eq!(native("بِب").unwrap(), [2, 34, 2]);
        assert_eq!((name(2), name(32)), ("ب".to_string(), "\u{25CC}\u{64E}".to_string()));
        assert_eq!(TOKENS.chars().count(), 42);
    }

    /// The two references, mapped: how far tilawa's quran-transcript text and ours disagree, Quran-wide.
    #[test]
    fn tilawas_reference_maps_close_to_ours() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data"));
        let tl = root.join("compare/tilawa/node_modules/@tilawa/core/assets/ref-v2.json");
        let (Ok(r), true) = (Reference::load(&root.join("ref.json")), tl.exists()) else { return };
        let m = MuRef::load(&tl).unwrap();
        let (mut e, mut n) = (0, 0);
        for (&(s, a), p) in &m.ayahs {
            let ours = r.span_units(s, a, a).unwrap();
            e += align(&units(p).unwrap(), &ours, false).errors();
            n += ours.len();
        }
        let per = e as f64 / n as f64;
        eprintln!("tilawa's reference vs ours, mapped: {e} of {n} units, {:.2}%", 100.0 * per);
        assert!(m.ayahs.len() == 6236 && per < 0.03, "{} ayahs, {:.2}% apart", m.ayahs.len(), 100.0 * per);
    }
}
