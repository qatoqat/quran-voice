//! Slide benchmark: the reader recites the ayah before A, then A up to the end of a phrase A shares
//! with B, then carries on with B's wording (sliding into the look-alike ayah, a common memorisation
//! mistake). Audio is stitched from one reciter's everyayah.com recordings at word boundaries found
//! by forced alignment. Each case is also read correctly (A whole, then A's next ayah) to count
//! false slides. The page prior stays on A's page throughout, as on quran.com.
use crate::bench::fetch;
use crate::infer::Listener;
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::{align, Chain, Options, State, Tracker, FRAME_SECS};
use rayon::prelude::*;
use std::fmt::Write;
use std::path::Path;

const HOP: usize = 640;

/// Sample range of words `from..=to` of ayah `v` within its recording `x`, by forced alignment on
/// the block path whatever QV_BLOCK says, so the stitched audio does not change with it.
fn cut(listener: &Listener, chain: &Chain, v: usize, x: &[f32], from: u32, to: u32) -> (usize, usize) {
    let first = chain.verse_first_word[v];
    let end_word = chain.verse_first_word.get(v + 1).copied().unwrap_or(chain.words() as u32);
    let end_unit = |w: u32| chain.word_start.get(w as usize).map_or(chain.len(), |&u| u as usize);
    let logp = listener.run_block(&listener.fbank(x)).logp;
    let spans = align::viterbi(chain, &logp, end_unit(first), end_unit(end_word));
    let start = if from == first { 0 } else { spans.iter().find(|s| s.pos >= end_unit(from)).map_or(0, |s| s.start * HOP) };
    let stop = if to + 1 == end_word { x.len() } else { spans.iter().rev().find(|s| s.pos < end_unit(to + 1)).map_or(x.len(), |s| (s.start + s.frames) * HOP) };
    (start.min(x.len()), stop.clamp(start.min(x.len()), x.len()))
}

/// A case's report lines, frames until B is locked, whether the slide was flagged, and whether the
/// control reading was flagged.
type Case = (String, Option<usize>, bool, bool);

struct Run {
    /// Frame where the slide (or, in the control, the word after the shared run) starts.
    at: usize,
    shown: Vec<Option<qv_track::Pointer>>,
}

fn track(listener: &Listener, r: &Reference, audio: &[f32], at_sample: usize, page: (u32, u32)) -> Run {
    let mut feed = crate::bench_feed::Feed::from_env();
    let post = feed.posteriors(listener, &listener.fbank(audio));
    let mut tracker = Tracker::new(Chain::new(r), feed.options(Options::default()));
    let mut lead = crate::bench_feed::Lead::new(&feed, listener.chunk);
    tracker.set_page(page.0..page.1, true);
    let shown = post.logp.iter().zip(&post.energy).zip(&post.voice).enumerate().map(|(f, ((lp, e), v))| {
        tracker.push_frame(lp, *e, *v);
        lead.after(f, &mut tracker);
        tracker.current()
    }).collect();
    Run { at: at_sample / HOP, shown }
}

pub fn run(run_dir: &Path, reference: &Path, folder: &str, cache: &Path, count: usize) -> Result<()> {
    // Cuts on the fixture (`load_burn`: the block path at chunk 8, whatever QV_BLOCK and QV_CHUNK say); readings followed
    // by the streaming listener every bench uses.
    let listener = Listener::load_burn(run_dir, None)?;
    let follower = Listener::load(run_dir, None)?;
    let r = Reference::load(reference)?;
    let chain = Chain::new(&r);
    let agent: ureq::Agent = ureq::Agent::config_builder().ip_family(ureq::config::IpFamily::Ipv4Only).build().into();
    let (edges, _) = chain.slide_edges();
    let verse = |w: u32| chain.verse[w as usize] as usize;
    // Twins in different surahs' or distant ayahs, with an ayah before A to settle on first.
    let cand: Vec<(u32, u32)> = edges
        .iter()
        .copied()
        .filter(|&(f, t)| verse(f).abs_diff(verse(t)) > 2 && verse(f) > 0 && chain.loc[chain.verse_first_word[verse(f) - 1] as usize].0 == chain.loc[f as usize].0)
        .collect();
    println!("{} look-alike edges, {} usable", edges.len(), cand.len());
    let mut picked: Vec<(u32, u32)> = (0..count.min(cand.len())).map(|i| cand[i * cand.len() / count.min(cand.len())]).collect();
    if let Ok(only) = std::env::var("QV_SLIDE_ONLY") {
        // Comma-separated "s:a:w" of shared-run ends, to rerun particular cases.
        picked.retain(|&(f, _)| only.split(',').any(|o| { let (s, a, x) = chain.loc[f as usize]; o == format!("{s}:{a}:{x}") }));
    }
    let loc = |w: u32| { let (s, a, x) = chain.loc[w as usize]; format!("{s}:{a}:{x}") };
    let ayah_audio = |v: usize| -> Result<Vec<f32>> {
        let (s, a, _) = chain.loc[chain.verse_first_word[v] as usize];
        fetch(&agent, cache, folder, s, a)
    };
    // Audio fetched in order (the cache on disk): the ayah before A, A, B, and A's next ayah when
    // it is in the same surah.
    let mut audio = Vec::new();
    for &(f, t) in &picked {
        let (va, vb) = (verse(f), verse(t));
        let next = va + 1 < chain.verse_first_word.len() && chain.loc[chain.verse_first_word[va + 1] as usize].0 == chain.loc[f as usize].0;
        audio.push((ayah_audio(va - 1)?, ayah_audio(va)?, ayah_audio(vb)?, if next { Some(ayah_audio(va + 1)?) } else { None }));
    }
    // Cases are independent: run in parallel, reported in order.
    let cases: Vec<Result<Case>> = picked
        .par_iter()
        .zip(&audio)
        .map(|(&(f, t), (prev, xa, xb, next))| {
            let (va, vb) = (verse(f), verse(t));
            let mut out = String::new();
            let (a0, a1) = cut(&listener, &chain, va, xa, chain.verse_first_word[va], f);
            let (b0, b1) = cut(&listener, &chain, vb, xb, t, chain.verse_first_word.get(vb + 1).map_or(chain.words() as u32, |&w| w) - 1);
            let page = (chain.verse_first_word[va.saturating_sub(5)], chain.verse_first_word.get(va + 10).copied().unwrap_or(chain.words() as u32));
            // Slide: ayah before A, A up to the end of the shared run, then B from the twin's next word.
            let mut slide = prev.clone();
            slide.extend_from_slice(&xa[a0..a1]);
            let at = slide.len();
            slide.extend_from_slice(&xb[b0..b1]);
            if let Ok(d) = std::env::var("QV_SLIDE_DUMP") {
                // The stitched audio, to play into the extension (named after A's and B's locations).
                std::fs::create_dir_all(&d)?;
                std::fs::write(Path::new(&d).join(format!("{}__{}.wav", loc(f), loc(t)).replace(':', "_")), crate::feedback::wav16(&slide))?;
            }
            let s = track(&follower, &r, &slide, at, page);
            if std::env::var("QV_SLIDE_TRACE").is_ok() {
                // Display changes from 2 s before the slide to 6 s after it.
                let mut last = None;
                for (k, p) in s.shown.iter().enumerate().skip(s.at.saturating_sub(50)).take(200) {
                    let cur = p.map(|p| (p.word, p.state, p.slid));
                    if cur != last {
                        if let Some(p) = p {
                            let _ = writeln!(out, "  {:+.2}s {} {:?}{}", (k as f32 - s.at as f32) * FRAME_SECS, loc(p.word), p.state, p.slid.map_or(String::new(), |(a, b)| format!(" slid {} -> {}", loc(a), loc(b))));
                        }
                        last = cur;
                    }
                }
            }
            let after = &s.shown[s.at.min(s.shown.len())..];
            let on_b = after.iter().position(|p| p.is_some_and(|p| verse(p.word) == vb && p.state == State::Locked));
            let hit = after.iter().take(125).any(|p| p.is_some_and(|p| p.slid.is_some_and(|(_, tt)| verse(tt) == vb)));
            // Control: the same reader reads correctly, A whole and then A's next ayah.
            let mut ok = prev.clone();
            let at_ok = ok.len() + a1;
            ok.extend_from_slice(xa);
            if let Some(x) = next {
                ok.extend_from_slice(x);
            }
            let c = track(&follower, &r, &ok, at_ok, page);
            let false_slide = c.shown.iter().enumerate().find_map(|(k, p)| p.and_then(|p| p.slid).map(|sl| (k, sl)));
            let _ = writeln!(
                out,
                "{} -> {}  followed {}  flagged {}  control false flag {}",
                loc(f),
                loc(t),
                on_b.map_or("no".into(), |k| format!("{:.1}s", k as f32 * FRAME_SECS)),
                hit,
                false_slide.map_or("false".into(), |(k, (a, b))| format!("{} -> {} at {:.1}s of {:.1}s", loc(a), loc(b), k as f32 * FRAME_SECS, c.shown.len() as f32 * FRAME_SECS))
            );
            Ok((out, on_b, hit, false_slide.is_some()))
        })
        .collect();
    let (mut followed, mut flagged, mut false_flags, mut lags) = (0, 0, 0, Vec::new());
    for case in cases {
        let (out, on_b, hit, false_hit) = case?;
        print!("{out}");
        followed += on_b.is_some() as usize;
        flagged += hit as usize;
        if let Some(k) = on_b {
            lags.push(k as f32 * FRAME_SECS);
        }
        false_flags += false_hit as usize;
    }
    lags.sort_by(f32::total_cmp);
    let n = picked.len().max(1);
    println!(
        "SUMMARY slides {n} | followed into B {:.0}% (median {:.1}s) | flagged {:.0}% | false flags on correct readings {:.0}%",
        100.0 * followed as f32 / n as f32,
        lags.get(lags.len() / 2).copied().unwrap_or(f32::NAN),
        100.0 * flagged as f32 / n as f32,
        100.0 * false_flags as f32 / n as f32
    );
    Ok(())
}
