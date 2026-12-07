//! The matrix's jumps set (`qv jumps-gen`, docs/latency/jumps.md): each reading's truth is the ayahs actually played,
//! one span per ayah file from its first sample (the silence after it stays with it), and the jump's ayah with each
//! word's place as a share of its units, which bounds how far into it a place shown may be.
use crate::jumps_gen::Entry;
use crate::jumps_pick::Jump;
use crate::latency_items::{Item, Kind};
use crate::latency_prec::Span;
use anyhow::{Context, Result};
use qv_track::Chain;
use std::collections::HashMap;
use std::path::Path;

pub const MANIFEST: &str = "data/bench/jumps/manifest.json";

#[derive(Clone, Debug)]
pub struct JumpTruth {
    pub jump: Jump,
    /// Index into the item's spans of the first ayah after the jump.
    pub at: Option<usize>,
    /// The jump's ayah: each word, and the share of the ayah's units before it.
    pub frac: Vec<(u32, f32)>,
    /// A similar jump: the words of the ayah expected instead, which it opens like, and the share of the jump's ayah
    /// read before the two part (by units).
    pub alike: Option<((u32, u32), f32)>,
    /// The continuation: the words of the ayah after the one before the jump (none past the surah's end).
    pub cont: Option<(u32, u32)>,
    /// The reading's plan: its readings by every reciter are one cluster.
    pub plan: String,
}

fn words(at: &HashMap<(u16, u16, u16), u32>, (s, a): (u16, u16)) -> Vec<u32> {
    (1..).map_while(|p| at.get(&(s, a, p)).copied()).collect()
}

/// Word `w`'s required units.
fn units(chain: &Chain, w: u32) -> impl Iterator<Item = u8> + '_ {
    let (b, e) = (chain.word_start[w as usize] as usize, chain.word_start.get(w as usize + 1).map_or(chain.unit.len(), |&x| x as usize));
    (b..e).filter(|&j| !chain.opt[j]).map(|j| chain.unit[j])
}

/// Each word of ayah (s, a) and the share of the ayah's required units before it.
fn fractions(chain: &Chain, at: &HashMap<(u16, u16, u16), u32>, ayah: (u16, u16)) -> Vec<(u32, f32)> {
    let words = words(at, ayah);
    let total = words.iter().map(|&w| units(chain, w).count()).sum::<usize>().max(1) as f32;
    let mut acc = 0;
    words
        .iter()
        .map(|&w| {
            let f = acc as f32 / total;
            acc += units(chain, w).count();
            (w, f)
        })
        .collect()
}

/// Ayah `x`'s share of required units that `y` opens with too.
fn shared(chain: &Chain, at: &HashMap<(u16, u16, u16), u32>, x: (u16, u16), y: (u16, u16)) -> f32 {
    let req = |a| words(at, a).into_iter().flat_map(|w| units(chain, w)).collect::<Vec<u8>>();
    let (a, b) = (req(x), req(y));
    a.iter().zip(&b).take_while(|(p, q)| p == q).count() as f32 / a.len().max(1) as f32
}

fn item(e: Entry, chain: &Chain, at: &HashMap<(u16, u16, u16), u32>) -> Result<Item> {
    let span = |p: &crate::jumps_gen::Piece| -> Option<Span> {
        let w = words(at, (p.surah, p.ayah));
        Some((p.start, *w.first()?, *w.last()?))
    };
    let spans: Vec<Span> = e.pieces.iter().map(span).collect::<Option<_>>().with_context(|| format!("{}: an ayah not in the reference", e.name))?;
    let frac = e.at.map_or(vec![], |k| fractions(chain, at, (e.pieces[k].surah, e.pieces[k].ayah)));
    let end = e.pieces.last().map_or(0.0, |p| p.end) + 1.0;
    let ayah = |p: &crate::jumps_gen::Piece| (p.surah, p.ayah);
    let alike = e.at.filter(|_| e.jump == Jump::Similar).and_then(|k| {
        let (v, t) = (ayah(&e.pieces[k - 1]), ayah(&e.pieces[k]));
        let w = words(at, (v.0, v.1 + 1));
        Some(((*w.first()?, *w.last()?), shared(chain, at, t, (v.0, v.1 + 1))))
    });
    let cont = e.at.filter(|&k| k > 0).and_then(|k| {
        let v = ayah(&e.pieces[k - 1]);
        let mut w = words(at, (v.0, v.1 + 1));
        if w.is_empty() {
            w = words(at, (v.0 + 1, 1));
        }
        Some((*w.first()?, *w.last()?))
    });
    let plan = e.pieces.iter().map(|p| format!("{}:{}", p.surah, p.ayah)).collect::<Vec<_>>().join(" ");
    let jump = Some(JumpTruth { jump: e.jump, at: e.at, frac, alike, cont, plan });
    Ok(Item { kind: Kind::Jump, name: e.name, reciter: None, wav: Some(e.wav), rec: None, words: vec![], paused: vec![], late: vec![], spans, surah: e.pieces[0].surah, end, first: None, precise: true, jump })
}

/// The manifest's readings as matrix items.
pub fn items(chain: &Chain, manifest: &Path) -> Result<Vec<Item>> {
    let text = std::fs::read_to_string(manifest).with_context(|| format!("{}: make it with `qv jumps-gen`", manifest.display()))?;
    let entries: Vec<Entry> = serde_json::from_str(&text)?;
    let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    entries.into_iter().map(|e| item(e, chain, &at)).collect()
}
