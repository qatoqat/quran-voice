//! What an oracle arm may know of the truth when a frame comes out.
use crate::latency_items::Item;
use crate::latency_prec::{self as prec, Span};
use qv_track::Chain;
use std::collections::HashMap;

/// Zaib stamps run this late (s) where a reciter's bias is not measured; EveryAyah's and the amateur clips' ayah
/// starts are file boundaries.
const ZAIB_LATE: f32 = 0.24;

/// The truth an oracle reads: spans (word level from zaib stamps, ayah level from EveryAyah's and the amateur clips'
/// starts), how late their starts are, and the surah, whose formulas are no wrong place.
pub struct Truth {
    pub(crate) spans: Vec<Span>,
    pub(crate) late: f32,
    pub(crate) surah: u16,
}

impl Truth {
    /// `bias`: the reciter's measured stamp bias (s), if any.
    pub fn of(it: &Item, chain: &Chain, bias: Option<f32>) -> Option<Truth> {
        if !it.spans.is_empty() {
            let late = if it.reciter.is_some() { bias.unwrap_or(ZAIB_LATE) } else { 0.0 };
            return Some(Truth { spans: it.spans.clone(), late, surah: it.surah });
        }
        let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
        let mut spans: Vec<Span> = Vec::new();
        for w in &it.rec.as_ref()?.words {
            match (at.get(&w.loc), spans.last_mut()) {
                (Some(&i), _) if w.start.is_finite() => spans.push((w.start, i, i)),
                (Some(&i), Some(last)) => last.2 = last.2.max(i),
                _ => {}
            }
        }
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        (!spans.is_empty()).then_some(Truth { spans, late: 0.0, surah: it.surah })
    }

    /// What the oracle may know of a frame whose own audio ends at `heard` (s) and which comes out at `t`, once the
    /// first span has begun: the words recited by `heard` (the span begun then, its start taken `late` earlier), and
    /// the words a place shown at `t` may be on (latency_prec's window, a restart's words read again included, reading
    /// stamps up to 0.3 s ahead). Nothing past `t` + 0.3 s is read.
    pub(crate) fn now<'a>(&'a self, chain: &'a Chain, heard: f32, t: f32) -> Option<Now<'a>> {
        let k = self.spans.partition_point(|s| s.0 - self.late <= heard).checked_sub(1)?;
        let (lo, hi) = prec::window_restart(&self.spans, t);
        Some(Now { words: (self.spans[k].1, self.spans[k].2), ok: (lo.saturating_sub(1), hi + 1), surah: self.surah, chain })
    }
}

pub(crate) struct Now<'a> {
    pub words: (u32, u32),
    pub ok: (u32, u32),
    surah: u16,
    chain: &'a Chain,
}

impl Now<'_> {
    /// A wrong place as latency_prec scores it (a restart's words aside): outside `ok`, not a formula.
    pub fn wrong(&self, word: u32) -> bool {
        let l = self.chain.loc.get(word as usize).copied().unwrap_or((0, 0, 0));
        let formula = l.0 == 0 || (self.surah != 1 && (l.0, l.1) == (1, 1));
        !formula && !(self.ok.0..=self.ok.1).contains(&word)
    }

    pub fn holds(&self, w: u32) -> bool {
        w + 1 >= self.words.0 && w <= self.words.1 + 1
    }

    /// The word to land on and prompt: the truth's; at ayah level the word after the top's inside the ayah, or its
    /// first word.
    pub fn aim(&self, top: u32) -> u32 {
        let (f, l) = self.words;
        if (f..=l).contains(&top) { (top + 1).min(l) } else { f }
    }
}
