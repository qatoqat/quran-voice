//! Amateur public audio for latency: `qv bench-amateur --set test`'s readings (held-out tlog shards 21/41/61/72: four
//! consecutive ayahs, each a different Tarteel user's clip, 0.4 s of floor noise between them). Each followed clip's
//! onset (its first 10 ms within 30 dB of its loud frames, bench-amateur's own trim rule: users' noise floors break the
//! silence-before rule) is an onset after a pause; truth for wrong places is the ayah being read; the first clip is a
//! cold start. The tlog rows hold encoded audio (not features), so `qv listen`'s front end replays them as it does files.
use crate::bench::Built;
use crate::latency_prec::Span;
use crate::latency_truth::{Forms, Onset, Recording, Word, energy, first_sound, percentile};
use anyhow::{Context, Result};
use qv_text::reference::Reference;
use qv_track::Chain;
use std::collections::HashMap;

pub struct Reading {
    pub rec: Recording,
    pub spans: Vec<Span>,
    pub surah: u16,
    pub end: f32,
    pub first: Option<f32>,
}

/// The test shards' readings, `count` a shard (bench-amateur's choice and seeds, one draw), or the dev shards' in three
/// draws (tuning only: the dev shards hold few runs).
pub fn readings(r: &Reference, chain: &Chain, count: usize, set: crate::amateur::Set) -> Result<Vec<Reading>> {
    let forms = Forms::new(r);
    let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    let mut out = Vec::new();
    for shard in set.shards() {
        let draws = if matches!(set, crate::amateur::Set::Dev) { 3 } else { 1 };
        for x in crate::amateur::readings(&shard, count, false, draws)? {
            out.push(build(x.built, r, &forms, &at)?);
        }
    }
    Ok(out)
}

pub(crate) fn build(b: Built, r: &Reference, forms: &Forms, at: &HashMap<(u16, u16, u16), u32>) -> Result<Reading> {
    let e = energy(&b.audio);
    let (mut words, mut spans, mut onsets) = (Vec::new(), Vec::new(), Vec::new());
    for (k, t) in b.truth.iter().enumerate() {
        let v = r.verse(t.surah, t.ayah).with_context(|| format!("{}:{} in the reference", t.surah, t.ayah))?;
        let ws = r.verse_words(v);
        let first = words.len();
        words.extend(ws.iter().map(|w| Word { loc: (w.surah, w.ayah, w.pos), start: if w.pos == 1 { t.start } else { f32::INFINITY }, end: t.end }));
        let idx: Vec<u32> = ws.iter().filter_map(|w| at.get(&(w.surah, w.ayah, w.pos)).copied()).collect();
        if let (Some(&lo), Some(&hi)) = (idx.iter().min(), idx.iter().max()) {
            spans.push((t.start, lo, hi));
        }
        if k > 0
            && let Some(o) = clip_onset(&e, t.start, t.end)
            && let Some(units) = forms.first(words[first].loc)
        {
            onsets.push(Onset { t: o, word: first, pause: o - b.truth[k - 1].end, first: units });
        }
    }
    let end = b.truth.last().map_or(0.0, |t| t.end) + 0.4;
    let surah = b.truth[0].surah;
    let name = format!("{} {}", b.group, b.name);
    Ok(Reading { rec: Recording { name, samples: b.audio, words, onsets }, spans, surah, end, first: first_sound(&e) })
}

/// The first 10 ms frame of a clip within 30 dB of its 95th-percentile frame (s).
fn clip_onset(e: &[f32], start: f32, end: f32) -> Option<f32> {
    let (a, b) = ((start * 100.0) as usize, ((end * 100.0) as usize).min(e.len()));
    let clip = e.get(a..b).filter(|c| !c.is_empty())?;
    let loud = percentile(clip, 95.0);
    clip.iter().position(|&v| v > loud - 30.0).map(|i| (a + i) as f32 / 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::Truth;
    use std::path::Path;

    #[test]
    fn followed_clips_give_onsets_and_every_clip_an_ayah_span() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let Ok(r) = Reference::load(&p) else { return };
        let chain = Chain::new(&r);
        let at: HashMap<(u16, u16, u16), u32> = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
        let tone = |n: usize| (0..n).map(|i| (i as f32 * 0.3).sin() * 0.2).collect::<Vec<f32>>();
        let mut audio = vec![0.0; 16000];
        let mut truth = Vec::new();
        for (k, ayah) in [2u16, 3].into_iter().enumerate() {
            let start = audio.len() as f32 / 16000.0;
            audio.extend(tone(24000));
            truth.push(Truth { start, end: audio.len() as f32 / 16000.0, surah: 1, ayah, event: k == 0 });
            audio.extend(vec![0.0; 6400]);
        }
        let b = Built { group: "g".into(), name: "n".into(), audio, truth };
        let x = build(b, &r, &Forms::new(&r), &at).unwrap();
        assert_eq!(x.spans.len(), 2);
        assert_eq!(x.rec.onsets.len(), 1, "the first clip is a cold start");
        let o = &x.rec.onsets[0];
        assert!((o.t - 2.9).abs() < 0.02 && (o.pause - 0.4).abs() < 0.02, "{} {}", o.t, o.pause);
        let mut e = vec![-20.0f32; 100];
        e.extend([40.0, 40.0, 70.0, 75.0, 72.0]);
        assert_eq!(clip_onset(&e, 0.9, 1.05), Some(1.02), "pre-roll noise 30 dB under the speech is not its onset");
        assert_eq!(x.rec.words[o.word].loc, (1, 3, 1));
        assert_eq!(x.first, Some(1.0));
        assert!(x.spans[0].1 < x.spans[0].2 && x.spans[0].2 < x.spans[1].1);
    }
}
