use crate::infer::Listener;
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::{Chain, Options, State, Tracker, FRAME_SECS};
use std::path::Path;

struct TimedWord {
    word: u32,
    start: f32,
    end: f32,
}

fn timings(path: &Path, chain: &Chain) -> Result<Vec<TimedWord>> {
    let j: serde_json::Value = serde_json::from_reader(std::fs::File::open(path)?)?;
    let mut out = Vec::new();
    for v in j["verses"].as_array().into_iter().flatten() {
        let key: Vec<u16> = v["key"].as_str().unwrap_or("").split(':').filter_map(|x| x.parse().ok()).collect();
        for w in v["words"].as_array().into_iter().flatten() {
            let loc = (key[0], key[1], w["wordIndex"].as_u64().unwrap_or(0) as u16);
            if let Some(i) = chain.loc.iter().position(|&l| l == loc) {
                out.push(TimedWord {
                    word: i as u32,
                    start: w["startTime"].as_f64().unwrap_or(0.0) as f32 / 1000.0,
                    end: w["endTime"].as_f64().unwrap_or(0.0) as f32 / 1000.0,
                });
            }
        }
    }
    Ok(out)
}

/// Scores the pointer against word timestamps: accuracy while words are spoken, lag, wrong jumps.
/// Word-level pointer frames from another system's timeline (`[{t, state, surah, ayah, word}]`).
fn external_frames(path: &Path, chain: &Chain, n: usize) -> Result<Vec<Option<qv_track::Pointer>>> {
    let ev: Vec<serde_json::Value> = serde_json::from_reader(std::fs::File::open(path)?)?;
    let mut out = vec![None; n];
    let (mut k, mut cur) = (0, None);
    for (f, slot) in out.iter_mut().enumerate() {
        let t = f as f32 * FRAME_SECS;
        while k < ev.len() && ev[k]["t"].as_f64().unwrap_or(0.0) as f32 <= t {
            let e = &ev[k];
            let loc = (e["surah"].as_u64().unwrap_or(0) as u16, e["ayah"].as_u64().unwrap_or(0) as u16, e["word"].as_u64().unwrap_or(0) as u16);
            cur = chain.loc.iter().position(|&l| l == loc).map(|w| qv_track::Pointer {
                alts: [0; 6],
                n_alts: 0,
                word: w as u32,
                loc,
                letter: 0,
                state: if e["state"].as_str() == Some("locked") { State::Locked } else { State::Tentative },
                confidence: 1.0,
                speed: 0.0,
                slid: None,
            });
            k += 1;
        }
        *slot = cur;
    }
    Ok(out)
}

pub fn pointer(run_dir: &Path, reference: &Path, audio: &Path, timing: &Path, opts: Options, visible: bool, timeline: Option<&Path>) -> Result<()> {
    let r = Reference::load(reference)?;
    let chain = Chain::new(&r);
    let truth = timings(timing, &chain)?;
    if let Some(tl) = timeline {
        let n = (truth.last().map_or(0.0, |w| w.end) / FRAME_SECS) as usize + 50;
        let shown = external_frames(tl, &chain, n)?;
        return report(audio, &truth, &shown, &chain);
    }
    let listener = Listener::load(run_dir, None)?;
    let mut feed = crate::bench_feed::Feed::from_env();
    let post = feed.posteriors(&listener, &listener.fbank(&qv_audio::decode_file_16k(audio)?));
    if let Some((a, b)) = std::env::var("QV_DUMP_POST").ok().and_then(|s| s.split_once(',').map(|(a, b)| (a.parse::<f32>().ok(), b.parse::<f32>().ok()))) {
        let (a, b) = (a.unwrap_or(0.0), b.unwrap_or(0.0));
        for (f, lp) in post.logp.iter().enumerate().filter(|(f, _)| (a..b).contains(&(*f as f32 * FRAME_SECS))) {
            let mut top: Vec<(usize, f32)> = lp.iter().map(|v| v.exp()).enumerate().collect();
            top.sort_by(|x, y| y.1.total_cmp(&x.1));
            let s: Vec<String> = top[..3].iter().map(|(u, p)| format!("{}:{:.2}", qv_text::units::name(*u as u8), p)).collect();
            eprintln!("  {:6.2} {}", f as f32 * FRAME_SECS, s.join(" "));
        }
    }
    let mut tracker = Tracker::new(chain.clone(), feed.options(opts));
    let mut lead = crate::bench_feed::Lead::new(&feed, listener.chunk);
    let mut shown = Vec::with_capacity(post.logp.len());
    for (f, (lp, e)) in post.logp.iter().zip(&post.energy).enumerate() {
        // Simulates the extension: once a second it reports the words on screen, a window of
        // ayahs around where the reader is (the page scrolls with the pointer).
        if visible && f % 25 == 0 {
            let t = f as f32 * FRAME_SECS;
            if let Some(w) = truth.iter().rev().find(|w| w.start <= t).or(truth.first()) {
                let ch = tracker.chain();
                let v = ch.verse[w.word as usize] as usize;
                let a = ch.verse_first_word[v.saturating_sub(5)];
                let b = ch.verse_first_word.get(v + 10).copied().unwrap_or(ch.words() as u32);
                tracker.set_page(a..b, true);
            }
        }
        tracker.push_frame(lp, *e, post.voice[f]);
        lead.after(f, &mut tracker);
        shown.push(tracker.current());
    }
    report(audio, &truth, &shown, tracker.chain())
}

fn report(audio: &Path, truth: &[TimedWord], shown: &[Option<qv_track::Pointer>], chain: &Chain) -> Result<()> {
    let at = |t: f32| truth.iter().find(|w| t >= w.start && t < w.end);
    let (mut frames, mut exact, mut near, mut locked) = (0, 0, 0, 0);
    let mut wrong_jumps = 0;
    let (mut behind, mut ahead) = (0usize, 0usize);
    let mut was_wrong = false;
    let show_behind = std::env::var("QV_SHOW_BEHIND").is_ok();
    let mut behind_run = 0;
    let mut dump = std::env::var("QV_DUMP_FRAMES").ok().map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
    for (f, p) in shown.iter().enumerate() {
        let t = f as f32 * FRAME_SECS + 0.04;
        let (Some(w), Some(p)) = (at(t), p) else { continue };
        frames += 1;
        let signed = p.word as i64 - w.word as i64;
        if let Some(d) = dump.as_mut() {
            use std::io::Write;
            writeln!(d, "{t:.2} {} {} {:.2} {:.2}", w.word, p.word, w.start, w.end)?;
        }
        if show_behind {
            behind_run = if signed < 0 { behind_run + 1 } else { 0 };
            if behind_run == 12 {
                eprintln!("  behind at {t:6.1}s: true {:?} pointer {:?} {:?}", chain.loc[w.word as usize], chain.loc[p.word as usize], p.state);
            }
        }
        behind += (signed == -1) as usize;
        ahead += (signed == 1) as usize;
        let d = signed.abs();
        exact += (d == 0) as usize;
        near += (d <= 1) as usize;
        let is_locked = matches!(p.state, State::Locked | State::Drifting | State::Paused);
        locked += is_locked as usize;
        let wrong = is_locked && d > 5;
        if wrong && !was_wrong {
            wrong_jumps += 1;
            if std::env::var("QV_SHOW_JUMPS").is_ok() {
                let ch = chain;
                eprintln!("  wrong jump at {t:6.1}s: true {:?} pointer {:?}", ch.loc[w.word as usize], ch.loc[p.word as usize]);
            }
        }
        was_wrong = wrong;
    }
    let mut lags: Vec<f32> = truth
        .iter()
        .filter_map(|w| {
            let f0 = (w.start / FRAME_SECS) as usize;
            (f0..shown.len().min(f0 + 100)).find(|&f| shown[f].is_some_and(|p| p.word >= w.word && p.word <= w.word + 3)).map(|f| f as f32 * FRAME_SECS + 0.04 - w.start)
        })
        .collect();
    lags.sort_by(f32::total_cmp);
    let pct = |q: f32| lags.get(((lags.len() as f32 - 1.0) * q) as usize).copied().unwrap_or(f32::NAN);
    let n = frames.max(1) as f32;
    println!(
        "{}: words {} | exact {:.1}% | ±1 word {:.1}% (behind {:.1}%, ahead {:.1}%) | locked {:.1}% | lag median {:.2}s p90 {:.2}s | wrong jumps {} ({:.0} min)",
        audio.display(), truth.len(), 100.0 * exact as f32 / n, 100.0 * near as f32 / n, 100.0 * behind as f32 / n, 100.0 * ahead as f32 / n, 100.0 * locked as f32 / n,
        pct(0.5), pct(0.9), wrong_jumps, shown.len() as f32 * FRAME_SECS / 60.0
    );
    Ok(())
}
