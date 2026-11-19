use crate::infer::Listener;
use anyhow::Result;
use qv_audio::store::Shard;
use qv_text::reference::Reference;
use qv_track::check::{MaddSample, madd_sample, munfasil_lambda};
use qv_track::{Chain, align::viterbi};
use std::path::Path;

/// Per-reciter munfasil λ over stored feature shards (one reciter per shard): a label-free check
/// that the madd measure separates qasr from tawassut readers (DESIGN §14.1).
pub fn madd(run_dir: &Path, reference: &Path, dirs: &str, per: usize) -> Result<()> {
    let listener = Listener::load(run_dir, None)?;
    let r = Reference::load(reference)?;
    let chain = Chain::new(&r);
    let mut stems = Vec::new();
    for d in dirs.split(',') {
        for e in std::fs::read_dir(d)?.flatten() {
            if e.path().extension().is_some_and(|x| x == "json") {
                stems.push(e.path().with_extension(""));
            }
        }
    }
    stems.sort();
    for stem in stems {
        let shard = Shard::open(&stem)?;
        let Some(first) = shard.index.first() else { continue };
        let reciter = first.reciter.clone();
        let mut all = MaddSample::default();
        // Utterances that contain at least one munfasil site, then any others.
        let mut picked = 0;
        for u in shard.index.iter() {
            if picked >= per {
                break;
            }
            let v = r.verse(u.surah, u.ayah_from).unwrap();
            let first_w = chain.loc.iter().position(|&l| l == (u.surah, u.ayah_from, 1)).unwrap();
            let last_w = first_w + v.word_count as usize - 1;
            let from = chain.word_start[first_w] as usize;
            let to = chain.word_start.get(last_w + 1).map_or(chain.len(), |&x| x as usize);
            if !(from..to).any(|p| chain.madd[p] == qv_text::phonemize::MADD_MUNFASIL || chain.madd[p] == qv_text::phonemize::MADD_MUTTASIL) {
                continue;
            }
            picked += 1;
            let mut feats: Vec<f32> = shard.feats(u).iter().map(|h| h.to_f32()).collect();
            listener.match_level(&mut feats);
            let post = listener.run(&feats);
            let spans = viterbi(&chain, &post.logp, from, to);
            let s = madd_sample(&chain, &spans, Some(&post.energy));
            all.tabii.extend(s.tabii);
            all.munfasil.extend(s.munfasil);
            all.muttasil.extend(s.muttasil);
        }
        let med = |mut v: Vec<f32>| { v.sort_by(f32::total_cmp); v.get(v.len() / 2).copied().unwrap_or(f32::NAN) };
        let (t, m) = (med(all.tabii.clone()), med(all.muttasil.clone()));
        match munfasil_lambda(&all) {
            Some((l, lm)) => {
                let q = l.iter().filter(|&&x| x < 0.3).count() as f32 / l.len() as f32;
                println!("{reciter:<40} λ median {lm:5.2} | qasr-like {:3.0}% of {} sites | tabi'i {t:.0} muttasil {m:.0} frames", q * 100.0, l.len());
            }
            None => println!("{reciter:<40} not enough sites (tabi'i {t:.0} muttasil {m:.0}, {} munfasil)", all.munfasil.len()),
        }
    }
    Ok(())
}
