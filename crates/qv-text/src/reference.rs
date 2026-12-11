use crate::phonemize::{WordUnits, is_muqattaat_key, phonemize};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Word {
    pub surah: u16,
    pub ayah: u16,
    /// quran.com word position within the ayah (1-based), as in `location` "s:a:w".
    pub pos: u16,
    pub text: String,
    pub imlaei: String,
    pub connected: Vec<u8>,
    #[serde(default)]
    pub letters: Vec<u16>,
    #[serde(default)]
    pub madd: Vec<u8>,
    /// Timing kind per connected unit (`phonemize::HOLD_*`); empty in a reference built before it.
    #[serde(default)]
    pub hold: Vec<u8>,
    pub pause: Vec<u8>,
    pub start: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Verse {
    pub surah: u16,
    pub ayah: u16,
    /// Index of the verse's first word in `Reference::words`.
    pub first_word: u32,
    pub word_count: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Reference {
    pub words: Vec<Word>,
    pub verses: Vec<Verse>,
}

#[derive(Deserialize)]
struct Snapshot {
    records: Vec<serde_json::Value>,
}

fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for c in s.chars() {
        match c {
            '<' => inside = true,
            '>' => inside = false,
            c if !inside => out.push(c),
            _ => {}
        }
    }
    out
}

impl Reference {
    /// Builds the reference from a Quran Foundation Content Sync `quran_core:1` snapshot.
    pub fn from_content_sync(path: &Path) -> Result<Self> {
        let snap: Snapshot = serde_json::from_reader(std::io::BufReader::new(
            std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?,
        ))?;
        Self::from_records(&snap.records)
    }

    /// Builds the reference from word records (`record_type`, `char_type_name`, `location`,
    /// `text_uthmani_tajweed`, `text_imlaei`), as Content Sync or the quran.com API deliver them.
    pub fn from_records(records: &[serde_json::Value]) -> Result<Self> {
        let mut words: Vec<(u16, u16, u16, String, String)> = records
            .iter()
            .filter(|r| r["record_type"] == "word" && r["char_type_name"] == "word")
            .map(|r| {
                let loc: Vec<u16> =
                    r["location"].as_str().unwrap().split(':').map(|x| x.parse().unwrap()).collect();
                (
                    loc[0],
                    loc[1],
                    loc[2],
                    r["text_uthmani_tajweed"].as_str().unwrap_or("").to_string(),
                    r["text_imlaei"].as_str().unwrap_or("").to_string(),
                )
            })
            .collect();
        words.sort_by_key(|w| (w.0, w.1, w.2));
        Self::from_words(words)
    }

    /// Builds the reference from (surah, ayah, word, tagged text, plain text), in order.
    pub fn from_words(words: Vec<(u16, u16, u16, String, String)>) -> Result<Self> {
        let mut reference = Reference::default();
        for (s, a, p, tajweed, imlaei) in words {
            let key = format!("{s}:{a}");
            let WordUnits { connected, letters, madd, hold, pause, start } = phonemize(&tajweed, is_muqattaat_key(&key, p as u32));
            if reference.verses.last().is_none_or(|v| (v.surah, v.ayah) != (s, a)) {
                reference.verses.push(Verse {
                    surah: s,
                    ayah: a,
                    first_word: reference.words.len() as u32,
                    word_count: 0,
                });
            }
            reference.verses.last_mut().unwrap().word_count += 1;
            reference.words.push(Word { surah: s, ayah: a, pos: p, text: strip_tags(&tajweed), imlaei, connected, letters, madd, hold, pause, start });
        }
        anyhow::ensure!(reference.verses.len() == 6236, "expected 6236 verses, got {}", reference.verses.len());
        Ok(reference)
    }

    pub fn load(path: &Path) -> Result<Self> {
        Ok(serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(path)?))?)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        serde_json::to_writer(std::io::BufWriter::new(std::fs::File::create(path)?), self)?;
        Ok(())
    }

    pub fn verse(&self, surah: u16, ayah: u16) -> Option<&Verse> {
        self.verses
            .binary_search_by_key(&(surah, ayah), |v| (v.surah, v.ayah))
            .ok()
            .map(|i| &self.verses[i])
    }

    pub fn verse_words(&self, v: &Verse) -> &[Word] {
        &self.words[v.first_word as usize..(v.first_word + v.word_count as u32) as usize]
    }

    /// Units for reciting words `first..=last` (indices into `words`) after a pause, ending in one.
    pub fn word_range_units(&self, first: usize, last: usize) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for i in first..=last.min(self.words.len() - 1) {
            let w = &self.words[i];
            let u = match (i == first, i == last) {
                (true, true) => {
                    let mut u = w.start[..w.start.len() - w.connected.len()].to_vec();
                    u.extend_from_slice(&w.pause);
                    u
                }
                (true, false) => w.start.clone(),
                (false, true) => w.pause.clone(),
                _ => w.connected.clone(),
            };
            for x in u {
                if out.last() != Some(&x) {
                    out.push(x);
                }
            }
        }
        out
    }

    /// Units for reciting verses `from..=to` of one surah after a pause, ending in a pause.
    pub fn span_units(&self, surah: u16, from: u16, to: u16) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        for a in from..=to {
            let ws = self.verse_words(self.verse(surah, a)?);
            for (i, w) in ws.iter().enumerate() {
                let first = i == 0;
                let last = i + 1 == ws.len();
                let u = match (first, last) {
                    (true, true) => {
                        let mut u = w.start[..w.start.len() - w.connected.len()].to_vec();
                        u.extend_from_slice(&w.pause);
                        u
                    }
                    (true, false) => w.start.clone(),
                    (false, true) => w.pause.clone(),
                    _ => w.connected.clone(),
                };
                let next_wasl = ws.get(i + 1).is_some_and(|n| n.start.len() > n.connected.len());
                let mut u = u;
                if next_wasl {
                    if let Some(l) = u.last_mut() {
                        *l = match crate::units::name(*l) {
                            "A" => crate::units::id("a"),
                            "I" => crate::units::id("i"),
                            "U" => crate::units::id("u"),
                            _ => *l,
                        };
                    }
                }
                for x in u {
                    if out.last() != Some(&x) {
                        out.push(x);
                    }
                }
            }
        }
        Some(out)
    }
}
