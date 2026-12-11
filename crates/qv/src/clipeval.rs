use crate::infer::Listener;
use anyhow::Result;
use qv_audio::store::Shard;
use qv_text::reference::Reference;
use qv_track::check::{edit_gains, word_scores};
use qv_track::{Chain, align::viterbi};
use std::path::Path;

fn held_out(id: &str) -> bool {
    id.len() == 36 && id.bytes().fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)) % 5 == 0
}

/// Per-clip error signals: (min word score, max repeat gain, max skip gain).
fn signals(listener: &Listener, chain: &Chain, r: &Reference, shard: &Shard, u: &qv_audio::store::Utt) -> Option<(f32, f32, f32)> {
    let v = r.verse(u.surah, u.ayah_from)?;
    let w0 = chain.loc.iter().position(|&l| l == (u.surah, u.ayah_from, 1))?;
    let from = chain.word_start[w0] as usize;
    let to = chain.word_start.get(w0 + v.word_count as usize).map_or(chain.len(), |&x| x as usize);
    let mut feats: Vec<f32> = shard.feats(u).iter().map(|h| h.to_f32()).collect();
    listener.match_level(&mut feats);
    let post = listener.run(&feats);
    let spans = viterbi(chain, &post.logp, from, to);
    let ws = word_scores(chain, &post.logp, &spans, from, to, -12.0);
    let g = edit_gains(chain, &post.logp, from, to);
    Some((
        ws.iter().map(|w| w.1).fold(f32::INFINITY, f32::min),
        g.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max),
        g.iter().map(|x| x.2).fold(f32::NEG_INFINITY, f32::max),
    ))
}

/// AUC of `bad` scoring higher than `good` (Mann–Whitney).
fn auc(bad: &[f32], good: &[f32]) -> f32 {
    let mut wins = 0.0;
    for b in bad {
        for g in good {
            wins += if b > g { 1.0 } else if b == g { 0.5 } else { 0.0 };
        }
    }
    wins / (bad.len() * good.len()).max(1) as f32
}

/// Clip-level check on real learner recitations (RetaSy): do the checker's signals separate clips
/// annotated as containing mistakes from correct ones? Held-out speakers only (not trained on).
pub fn run(run_dir: &Path, reference: &Path, bad_dir: &Path, good_dir: &Path) -> Result<()> {
    let listener = Listener::load(run_dir, None)?;
    let r = Reference::load(reference)?;
    let chain = Chain::new(&r);
    let collect = |dir: &Path| -> Result<Vec<(f32, f32, f32)>> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(dir)?.flatten() {
            if e.path().extension().is_none_or(|x| x != "json") {
                continue;
            }
            let shard = Shard::open(&e.path().with_extension(""))?;
            for u in shard.index.iter().filter(|u| held_out(&u.reciter)) {
                if let Some(s) = signals(&listener, &chain, &r, &shard, u) {
                    out.push(s);
                }
            }
        }
        Ok(out)
    };
    let bad = collect(bad_dir)?;
    let good = collect(good_dir)?;
    println!("held-out learner clips: {} with mistakes, {} correct", bad.len(), good.len());
    let col = |v: &[(f32, f32, f32)], k: usize| -> Vec<f32> {
        v.iter().map(|x| match k { 0 => -x.0, 1 => x.1, _ => x.2 }).collect()
    };
    for (k, name) in [(0, "low word score (substitution/omission)"), (1, "repeat gain (added word)"), (2, "skip gain (omitted word)")] {
        println!("AUC {:.3}  {name}", auc(&col(&bad, k), &col(&good, k)));
    }
    let combined = |x: &(f32, f32, f32)| (-x.0 / 5.0).max(x.1 / 6.0).max(x.2 / 6.0);
    let cb: Vec<f32> = bad.iter().map(combined).collect();
    let cg: Vec<f32> = good.iter().map(combined).collect();
    println!("AUC {:.3}  combined", auc(&cb, &cg));
    Ok(())
}
