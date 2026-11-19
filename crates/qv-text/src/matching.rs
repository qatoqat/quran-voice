use crate::reference::Reference;
use std::collections::HashMap;

/// Letters-only skeleton used to match transcripts against the reference.
pub fn normalize(s: &str) -> String {
    s.chars()
        .filter_map(|c| match c {
            'أ' | 'إ' | 'آ' | 'ٱ' => Some('ا'),
            'ى' => Some('ي'),
            'ة' => Some('ه'),
            'ؤ' => Some('و'),
            'ئ' => Some('ي'),
            'ء' => None,
            '\u{621}'..='\u{63A}' | '\u{641}'..='\u{64A}' => Some(c),
            _ => None,
        })
        .collect()
}

pub struct VerseMatcher {
    exact: HashMap<String, Vec<usize>>,
    skeletons: Vec<String>,
}

fn levenshtein(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + (a[i - 1] != b[j - 1]) as usize);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

impl VerseMatcher {
    pub fn new(r: &Reference) -> Self {
        let skeletons: Vec<String> = r
            .verses
            .iter()
            .map(|v| r.verse_words(v).iter().map(|w| normalize(&w.imlaei)).collect())
            .collect();
        let mut exact: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, s) in skeletons.iter().enumerate() {
            exact.entry(s.clone()).or_default().push(i);
        }
        Self { exact, skeletons }
    }

    /// Verse index for a transcript, preferring candidates near `hint` (the previous match).
    pub fn find(&self, text: &str, hint: Option<usize>) -> Option<(usize, f32)> {
        let s = normalize(text);
        if let Some(c) = self.exact.get(&s) {
            let best = *c.iter().min_by_key(|&&i| hint.map_or(i, |h| i.abs_diff(h + 1))).unwrap();
            return Some((best, 1.0));
        }
        let sc: Vec<char> = s.chars().collect();
        let range: Box<dyn Iterator<Item = usize>> = match hint {
            Some(h) => Box::new(h.saturating_sub(5)..(h + 15).min(self.skeletons.len())),
            None => Box::new(0..self.skeletons.len()),
        };
        range
            .map(|i| {
                let t: Vec<char> = self.skeletons[i].chars().collect();
                let d = levenshtein(&sc, &t);
                (i, 1.0 - d as f32 / sc.len().max(t.len()).max(1) as f32)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, r)| *r > 0.85)
    }
}
