use crate::infer::Listener;
use anyhow::{Context, Result};
use qv_text::phonemize::{MADD_ARID, MADD_LAZIM, MADD_MUNFASIL, MADD_MUTTASIL, MADD_TABII};
use qv_text::reference::Reference;
use qv_track::check::{Issue, check_with_energy, madd_sample, munfasil_lambda};
use qv_track::Chain;
use std::path::Path;

/// Aligns a recitation of `surah:from-to` and reports madd counts per class, vowel suspicions and
/// tariq evidence.
pub fn run(run_dir: &Path, reference: &Path, audio: &Path, span: &str) -> Result<()> {
    let (s, range) = span.split_once(':').context("span like 2:1-5")?;
    let (a, b) = range.split_once('-').unwrap_or((range, range));
    let (s, a, b): (u16, u16, u16) = (s.parse()?, a.parse()?, b.parse()?);
    let r = Reference::load(reference)?;
    let chain = Chain::new(&r);
    let first = chain.loc.iter().position(|&l| l == (s, a, 1)).context("start")?;
    let last = chain.loc.iter().rposition(|&l| l.0 == s && l.1 == b).context("end")?;
    let (from, to) = (chain.word_start[first] as usize, chain.word_start.get(last + 1).map_or(chain.len(), |&x| x as usize));

    let listener = Listener::load(run_dir, None)?;
    let post = listener.run(&listener.fbank(&qv_audio::decode_file_16k(audio)?));
    let (spans, score) = qv_track::align::viterbi_scored(&chain, &post.logp, from, to);
    println!("viterbi score {score:.1} over {} frames ({:.2}/frame)", post.logp.len(), score / post.logp.len() as f32);
    let (found, h) = check_with_energy(&chain, &post.logp, &spans, None, Some(&post.energy));
    println!("aligned {} of {} positions, harakah = {:.1} frames ({:.0} ms)", spans.len(), to - from, h, h * 40.0);
    for (class, label) in [(MADD_TABII, "tabi'i"), (MADD_MUNFASIL, "munfasil"), (MADD_MUTTASIL, "muttasil"), (MADD_LAZIM, "lazim"), (MADD_ARID, "'arid/lin")] {
        let mut c: Vec<f32> = found.iter().filter_map(|f| match f.issue { Issue::Madd { counts, class: k } if k == class => Some(counts), _ => None }).collect();
        if c.is_empty() {
            continue;
        }
        c.sort_by(f32::total_cmp);
        println!("  {label:<10} n={:<3} median {:.1} counts  [{:.1} .. {:.1}]", c.len(), c[c.len() / 2], c[0], c[c.len() - 1]);
    }
    for f in &found {
        if let Issue::Madd { counts, class } = f.issue {
            if class == MADD_MUNFASIL || class == MADD_MUTTASIL {
                let (s, a, w) = chain.loc[f.word as usize];
                let text = r.words.iter().find(|x| (x.surah, x.ayah, x.pos) == (s, a, w)).map_or("", |x| x.text.as_str());
                let sp = spans.iter().find(|x| x.pos == f.pos).unwrap();
                let kind = if class == MADD_MUNFASIL { "munfasil" } else { "muttasil" };
                println!("  {kind:<9} {s}:{a}:{w} {text}  at {:.2}s  {counts:.1} counts", sp.start as f32 * 0.04);
            }
        }
    }
    match munfasil_lambda(&madd_sample(&chain, &spans, Some(&post.energy))) {
        Some((l, m)) => println!(
            "tariq: munfasil λ {m:.2} over {} sites ({}; reader-relative scale, DESIGN §14.1)",
            l.len(),
            if l.len() < 2 { "too few sites" } else if m < 0.3 { "qasr al-munfasil: Tayyibah" } else if m > 0.7 { "tawassut: Shatibiyyah-compatible" } else { "undetermined" }
        ),
        None => println!("tariq: not enough tabi'i/muttasil/munfasil sites"),
    }
    if std::env::var("QV_WORDS").is_ok() {
        let ws = qv_track::check::word_scores(&chain, &post.logp, &spans, from, to, -12.0);
        let g = qv_track::check::edit_gains(&chain, &post.logp, from, to);
        for ((w, sc), (_, dup, skip)) in ws.iter().zip(&g) {
            let (s, a, p) = chain.loc[*w as usize];
            let text = r.words.iter().find(|x| (x.surah, x.ayah, x.pos) == (s, a, p)).map_or("", |x| x.text.as_str());
            println!("  word {s}:{a}:{p} {text:<14} score {sc:6.2}  repeat {dup:7.1}  skip {skip:7.1}");
        }
    }
    for f in &found {
        if let Issue::Vowel { expected, heard, ratio } = f.issue {
            let (s, a, w) = chain.loc[f.word as usize];
            let text = r.words.iter().find(|x| (x.surah, x.ayah, x.pos) == (s, a, w)).map_or("", |x| x.text.as_str());
            println!("  vowel {s}:{a}:{w} {text} letter {}: expected {} heard {} (x{ratio:.1})", f.letter, qv_text::units::name(expected), qv_text::units::name(heard));
        }
    }
    Ok(())
}
