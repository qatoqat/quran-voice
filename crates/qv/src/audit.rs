//! `qv label-audit`: how well each utterance of a feature directory matches its label, under a model of our own.
//! One TSV line per utterance (the `--scores` layout: shard, index, ..., field 8 the CTC loss per unit):
//!   shard  index  reciter  s:a-b  label_errors  label_units  frames  nll_per_unit  hyp_units
//!   quran_s:a-b  quran_cost  quran_from  quran_to  quran_units  part_errors  part_from  part_to  over_errors
//!   surah_s:a-b  surah_cost  surah_from  surah_to  surah_units  hyp  label
//! `best` is the whole ayah whose units are nearest (edit distance) to the greedy hypothesis; `part` the cheapest
//! stretch label[from..to] the hypothesis matches (the reader recited only part of it); `over` the label matched
//! inside the hypothesis (the reader recited more than it). Greedy decoding at the app's chunk mask, level-matched.
use crate::data::{Corpus, Item};
use crate::train::{edit_distance, greedy, tensors};
use anyhow::Result;
use burn::prelude::*;
use qv_model::ModelConfig;
use std::io::Write;
use std::path::Path;

/// Cheapest alignment of `hyp` against any stretch of `label` (free skips at the label's ends): (cost, from, to).
pub fn part_align(hyp: &[u8], label: &[u8]) -> (usize, usize, usize) {
    let (n, m) = (hyp.len(), label.len());
    // d[i][j]: cost of hyp[..i] ending at label[..j]; start[i][j]: where in label that alignment began.
    let mut d = vec![0usize; m + 1];
    let mut st: Vec<usize> = (0..=m).collect();
    for i in 1..=n {
        let mut nd = vec![0usize; m + 1];
        let mut ns = vec![0usize; m + 1];
        nd[0] = i;
        ns[0] = 0;
        for j in 1..=m {
            let sub = d[j - 1] + (hyp[i - 1] != label[j - 1]) as usize;
            let del = d[j] + 1; // hyp unit not in label
            let ins = nd[j - 1] + 1; // label unit not heard
            let (c, s) = if sub <= del && sub <= ins { (sub, st[j - 1]) } else if del <= ins { (del, st[j]) } else { (ins, ns[j - 1]) };
            nd[j] = c;
            ns[j] = s;
        }
        d = nd;
        st = ns;
    }
    let mut best = (usize::MAX, 0, 0);
    for j in 0..=m {
        if d[j] < best.0 || (d[j] == best.0 && j - st[j] > best.2 - best.1) {
            best = (d[j], st[j], j);
        }
    }
    best
}

/// A unit sequence's bigrams as a 64x64 bit set.
fn bigrams(u: &[u8]) -> Vec<u64> {
    let mut b = vec![0u64; 64];
    for p in u.windows(2) {
        let k = (p[0] as usize & 63) * 64 + (p[1] as usize & 63);
        b[k / 64] |= 1 << (k % 64);
    }
    b
}

pub fn label_audit(run: &Path, reference: &Path, feats: &Path, out: &Path, chunk: usize, limit: usize) -> Result<()> {
    let r = qv_text::reference::Reference::load(reference)?;
    let mut corpus = Corpus::open(feats, &["*".to_string()], &r)?;
    corpus.level_match = true;
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open(run.join("norm.json"))?)?;
    let cfg = ModelConfig::load(run.join("config.json")).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let dev = crate::train::device("flex");
    let model = cfg.init(&dev).load_file(run.join("model.bpk"));
    let ch = (chunk > 0).then_some((chunk, 8));
    // Every ayah's units, for the nearest-ayah search.
    let ayahs: Vec<(u16, u16, Vec<u8>)> = r.verses.iter().filter_map(|v| r.span_units(v.surah, v.ayah, v.ayah).map(|u| (v.surah, v.ayah, u))).collect();
    let mut spans: Vec<((u16, u16, u16), (), Vec<u8>, Vec<u64>)> = Vec::new();
    for (k, (s, a, u)) in ayahs.iter().enumerate() {
        spans.push(((*s, *a, *a), (), u.clone(), bigrams(u)));
        if let Some((_, a2, u2)) = ayahs.get(k + 1).filter(|x| x.0 == *s) {
            let mut two = u.clone();
            two.extend_from_slice(u2);
            let b = bigrams(&two);
            spans.push(((*s, *a, *a2), (), two, b));
        }
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let keys: Vec<_> = corpus.valid.iter().copied().take(limit).collect();
    let t0 = std::time::Instant::now();
    for (bi, ks) in keys.chunks(8).enumerate() {
        let b = corpus.make_batch(&ks.iter().map(|&k| Item::plain(k)).collect::<Vec<_>>(), &norm, None);
        let (lp, olens) = model.forward(tensors(&b, &dev), &b.lens, ch);
        let [_, t, c] = lp.dims();
        let data: Vec<f32> = lp.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for (i, &(si, ui)) in ks.iter().enumerate() {
            let x = &data[i * t * c..(i * t + olens[i]) * c];
            let hyp = greedy(x, olens[i], c);
            let lab = &b.targets[i];
            let e = edit_distance(&hyp, lab);
            let nll = qv_model::ctc::occupancies(x, olens[i], c, lab, 0.0, 0.0, None, Default::default()).map(|n| n / lab.len().max(1) as f64).unwrap_or(f64::NAN);
            // Whole-Quran search: the spans (one ayah or two consecutive) sharing the most unit bigrams with the
            // hypothesis, then the cheapest partial alignment among the top 40.
            let hb = bigrams(&hyp);
            let mut scored: Vec<(u32, usize)> = spans.iter().enumerate().map(|(k, sp)| (hb.iter().zip(&sp.3).map(|(a, b)| (a & b).count_ones()).sum::<u32>(), k)).collect();
            let nth = 40.min(scored.len() - 1);
            scored.select_nth_unstable_by(nth, |a, b| b.0.cmp(&a.0));
            let mut best = (usize::MAX, 0usize, 0usize, 0usize);
            for &(_, k) in scored.iter().take(40) {
                let (c, f, t) = part_align(&hyp, &spans[k].2);
                if c < best.0 || (c == best.0 && spans[k].0 .1 == spans[k].0 .2) {
                    best = (c, k, f, t);
                }
            }
            let g = &spans[best.1];
            // The stretch of the labelled surah the reader recited: the hypothesis against every ayah of the label's
            // surah and every pair of consecutive ayahs (free skips at their ends), cheapest per hypothesis unit.
            let su = corpus.shards[si].index[ui].surah;
            let mut sb = (usize::MAX, 0u16, 0u16, 0usize, 0usize, 0usize);
            let in_surah: Vec<&(u16, u16, Vec<u8>)> = ayahs.iter().filter(|x| x.0 == su).collect();
            for (k, x) in in_surah.iter().enumerate() {
                let (a, u) = (x.1, &x.2);
                let mut cands = vec![(a, a, u.clone())];
                if let Some(nx) = in_surah.get(k + 1) {
                    let mut two = u.clone();
                    two.extend_from_slice(&nx.2);
                    cands.push((a, nx.1, two));
                }
                for (a0, a1, cu) in cands {
                    let (c, f, t) = part_align(&hyp, &cu);
                    let better = c < sb.0 || (c == sb.0 && a1 == a0 && sb.2 != sb.1);
                    if better {
                        sb = (c, a0, a1, f, t, cu.len());
                    }
                }
            }
            let (pe, pf, pt) = part_align(&hyp, lab);
            let (oe, _, _) = part_align(lab, &hyp);
            let u = &corpus.shards[si].index[ui];
            let stem = corpus.stems[si].file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
            writeln!(w, "{stem}\t{ui}\t{}\t{}:{}-{}\t{e}\t{}\t{}\t{nll:.4}\t{}\t{}:{}-{}\t{}\t{}\t{}\t{}\t{pe}\t{pf}\t{pt}\t{oe}\t{su}:{}-{}\t{}\t{}\t{}\t{}\t{}\t{}",
                u.reciter, u.surah, u.ayah_from, u.ayah_to, lab.len(), u.frames, hyp.len(), g.0 .0, g.0 .1, g.0 .2, best.0, best.2, best.3, g.2.len(), sb.1, sb.2, sb.0, sb.3, sb.4, sb.5, qv_text::units::to_string(&hyp), qv_text::units::to_string(lab))?;
        }
        if bi % 100 == 99 {
            eprintln!("{} of {} in {:.0} s", (bi + 1) * 8, keys.len(), t0.elapsed().as_secs_f64());
        }
    }
    Ok(())
}
