use crate::infer::Listener;
use anyhow::{Context, Result};
use qv_text::reference::Reference;
use rayon::prelude::*;
use qv_track::{Chain, Options, State, Tracker, FRAME_SECS};
use std::path::{Path, PathBuf};

/// One piece of a scripted recitation.
enum Piece {
    /// Ayahs `from..=to` of a surah; `cut` keeps only that fraction of the first ayah's audio
    /// (a reader stopping mid-ayah).
    Ayahs { surah: u16, from: u16, to: u16, cut: Option<f32> },
    Pause(f32),
    /// Loud broadband noise over the next ayah's audio, in seconds, at the start of that ayah.
    Noise(f32),
}

struct Scenario {
    name: &'static str,
    pieces: Vec<Piece>,
}

fn scenarios() -> Vec<Scenario> {
    use Piece::*;
    vec![
        Scenario { name: "follow 2:1-10", pieces: vec![Ayahs { surah: 2, from: 1, to: 10, cut: None }] },
        Scenario {
            name: "restart 2 ayahs back",
            pieces: vec![Ayahs { surah: 2, from: 1, to: 5, cut: None }, Pause(1.2), Ayahs { surah: 2, from: 3, to: 6, cut: None }],
        },
        Scenario {
            name: "stop mid-ayah, repeat it",
            pieces: vec![
                Ayahs { surah: 2, from: 19, to: 19, cut: None },
                Ayahs { surah: 2, from: 20, to: 20, cut: Some(0.5) },
                Pause(1.0),
                Ayahs { surah: 2, from: 20, to: 21, cut: None },
            ],
        },
        Scenario {
            name: "skip ahead 3 ayahs",
            pieces: vec![Ayahs { surah: 2, from: 1, to: 3, cut: None }, Pause(1.2), Ayahs { surah: 2, from: 7, to: 9, cut: None }],
        },
        Scenario {
            name: "far jump 2 -> 36",
            pieces: vec![Ayahs { surah: 2, from: 1, to: 3, cut: None }, Pause(1.5), Ayahs { surah: 36, from: 1, to: 6, cut: None }],
        },
        Scenario {
            name: "noise 3s inside 2:4 (drift)",
            pieces: vec![Ayahs { surah: 2, from: 1, to: 3, cut: None }, Noise(3.0), Ayahs { surah: 2, from: 4, to: 6, cut: None }],
        },
        Scenario { name: "cold start 18:1-6", pieces: vec![Ayahs { surah: 18, from: 1, to: 6, cut: None }] },
    ]
}

/// Ground truth: which ayah is being recited in each time range (seconds).
pub(crate) struct Truth {
    pub start: f32,
    pub end: f32,
    pub surah: u16,
    pub ayah: u16,
    /// True when this range begins a relocation the pointer must make (first piece, after a pause).
    pub event: bool,
}

/// A recitation to score: its audio and which ayah is recited when.
pub(crate) struct Built {
    pub group: String,
    pub name: String,
    pub audio: Vec<f32>,
    pub truth: Vec<Truth>,
}

pub(crate) fn fetch(agent: &ureq::Agent, cache: &Path, folder: &str, s: u16, a: u16) -> Result<Vec<f32>> {
    let path = cache.join(folder).join(format!("{s:03}{a:03}.mp3"));
    if !path.exists() {
        std::fs::create_dir_all(path.parent().unwrap())?;
        let url = format!("https://everyayah.com/data/{folder}/{s:03}{a:03}.mp3");
        let bytes = agent.get(&url).call().with_context(|| url.clone())?.into_body().read_to_vec()?;
        std::fs::write(&path, bytes)?;
    }
    qv_audio::decode_file_16k(&path)
}

fn build(sc: &Scenario, folder: &str, cache: &Path, agent: &ureq::Agent) -> Result<(Vec<f32>, Vec<Truth>)> {
    let mut audio: Vec<f32> = Vec::new();
    let mut truth = Vec::new();
    let mut rng = crate::data::Rng(7);
    let mut noise_next = 0.0f32;
    let mut event = true;
    let floor = |rng: &mut crate::data::Rng| (rng.f() - 0.5) * 0.002;
    for p in &sc.pieces {
        match p {
            Piece::Pause(secs) => {
                for _ in 0..(secs * 16000.0) as usize {
                    audio.push(floor(&mut rng));
                }
                event = true;
            }
            Piece::Noise(secs) => noise_next = *secs,
            Piece::Ayahs { surah, from, to, cut } => {
                for a in *from..=*to {
                    let mut x = fetch(agent, cache, folder, *surah, a)?;
                    if a == *from && let Some(c) = cut {
                        x.truncate((x.len() as f32 * c) as usize);
                    }
                    if noise_next > 0.0 {
                        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt();
                        let n = ((noise_next * 16000.0) as usize).min(x.len());
                        let off = (x.len() / 3).min(x.len() - n);
                        for v in &mut x[off..off + n] {
                            *v += (rng.f() - 0.5) * 2.0 * rms * 1.8;
                        }
                        noise_next = 0.0;
                    }
                    let start = audio.len() as f32 / 16000.0;
                    audio.extend_from_slice(&x);
                    truth.push(Truth { start, end: audio.len() as f32 / 16000.0, surah: *surah, ayah: a, event });
                    event = false;
                }
            }
        }
    }
    Ok((audio, truth))
}

#[derive(Default)]
pub(crate) struct Score {
    /// Frames (and correct frames) outside ayahs whose phonetic text occurs more than once in the
    /// Quran: those cannot be told apart from audio alone.
    pub frames_unamb: usize,
    pub correct_unamb: usize,
    /// Lag from each continuing ayah's start to the pointer showing it.
    transitions: Vec<f32>,
    pub frames: usize,
    pub correct: usize,
    pub wrong_locked: usize,
    pub latencies: Vec<f32>,
    pub missed: usize,
}

/// Per 40 ms frame: (surah, ayah, locked) of a pointer, or None.
type Frame = Option<(u16, u16, bool)>;

fn score_frames(sc_truth: &[Truth], frames: &[Frame], ambiguous: &std::collections::HashSet<(u16, u16)>) -> Score {
    let mut s = Score::default();
    for (f, p) in frames.iter().enumerate() {
        let t = f as f32 * FRAME_SECS + 0.04;
        let Some(tr) = sc_truth.iter().find(|x| t >= x.start && t < x.end) else { continue };
        s.frames += 1;
        let unamb = !ambiguous.contains(&(tr.surah, tr.ayah));
        s.frames_unamb += unamb as usize;
        let Some((su, ay, locked)) = *p else { continue };
        let ok = (su, ay) == (tr.surah, tr.ayah);
        s.correct += ok as usize;
        s.correct_unamb += (ok && unamb) as usize;
        s.wrong_locked += (locked && !ok) as usize;
    }
    for tr in sc_truth.iter().filter(|x| !x.event) {
        let f0 = (tr.start / FRAME_SECS) as usize;
        let f1 = ((tr.end / FRAME_SECS) as usize).min(frames.len());
        if let Some(f) = (f0..f1).find(|&f| frames[f].is_some_and(|(su, ay, _)| su == tr.surah && ay == tr.ayah)) {
            s.transitions.push(f as f32 * FRAME_SECS + 0.04 - tr.start);
        }
    }
    for tr in sc_truth.iter().filter(|x| x.event) {
        let f0 = (tr.start / FRAME_SECS) as usize;
        let found = (f0..frames.len()).find(|&f| frames[f].is_some_and(|(su, ay, locked)| locked && su == tr.surah && ay >= tr.ayah && ay <= tr.ayah + 1));
        match found {
            Some(f) => s.latencies.push(f as f32 * FRAME_SECS + 0.04 - tr.start),
            None => s.missed += 1,
        }
    }
    s
}

#[allow(dead_code)]
fn score(sc_truth: &[Truth], chain: &Chain, shown: &[Option<qv_track::Pointer>]) -> Score {
    let mut s = Score::default();
    for (f, p) in shown.iter().enumerate() {
        let t = f as f32 * FRAME_SECS + 0.04;
        let Some(tr) = sc_truth.iter().find(|x| t >= x.start && t < x.end) else { continue };
        s.frames += 1;
        let Some(p) = p else { continue };
        let ok = (p.loc.0, p.loc.1) == (tr.surah, tr.ayah);
        s.correct += ok as usize;
        let locked = matches!(p.state, State::Locked | State::Paused | State::Drifting);
        s.wrong_locked += (locked && !ok) as usize;
    }
    for tr in sc_truth.iter().filter(|x| x.event) {
        let f0 = (tr.start / FRAME_SECS) as usize;
        let found = (f0..shown.len()).find(|&f| {
            shown[f].is_some_and(|p| {
                let w = chain.verse[p.word as usize] as usize;
                let (s, a) = (chain.loc[chain.verse_first_word[w] as usize].0, chain.loc[chain.verse_first_word[w] as usize].1);
                matches!(p.state, State::Locked) && s == tr.surah && a >= tr.ayah && a <= tr.ayah + 1
            })
        });
        match found {
            Some(f) => s.latencies.push(f as f32 * FRAME_SECS + 0.04 - tr.start),
            None => s.missed += 1,
        }
    }
    s
}

/// Scripted scenarios on held-out reciters: follow, restarts, skips, far jumps, noise, cold start.
pub fn run(run_dir: &Path, reference: &Path, folders: &[String], cache: &Path, out: Option<&PathBuf>, visible: bool, dump: Option<&PathBuf>) -> Result<()> {
    let r = Reference::load(reference)?;
    let agent: ureq::Agent = ureq::Agent::config_builder().ip_family(ureq::config::IpFamily::Ipv4Only).build().into();
    let mut built = Vec::new();
    for folder in folders {
        for sc in scenarios() {
            let (audio, truth) = build(&sc, folder, cache, &agent)?;
            built.push(Built { group: folder.clone(), name: sc.name.to_string(), audio, truth });
        }
    }
    evaluate(run_dir, &r, &built, out, visible, dump)
}

fn evaluate(run_dir: &Path, r: &Reference, built: &[Built], out: Option<&PathBuf>, visible: bool, dump: Option<&PathBuf>) -> Result<()> {
    let listener = Listener::load(run_dir, None)?;
    let mut lines = vec![format!("model {}", run_dir.display())];
    let scores = score_all(&listener, r, built.par_iter(), visible, dump, &mut lines)?;
    finish(lines, &scores, visible, out)
}

/// Follows and scores each recording, printing its line (in order) and adding it to `lines`.
pub(crate) fn score_all<'a>(listener: &Listener, r: &Reference, built: impl IndexedParallelIterator<Item = &'a Built>, visible: bool, dump: Option<&PathBuf>, lines: &mut Vec<String>) -> Result<Vec<Score>> {
    let amb = ambiguous_ayahs(r);
    // Stress test for the page prior: the open page is this many ayahs away from the reader.
    let vis_offset: usize = std::env::var("QV_BENCH_VIS_OFFSET").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    // Recordings are independent: scored in parallel, reported in order.
    let scored: Vec<Result<(String, Score)>> = built.map(|b| -> Result<(String, Score)> {
        let (audio, truth, folder) = (&b.audio, &b.truth, &b.group);
        let file = format!("{folder}__{}", b.name.replace([' ', ':', '>', '(', ')'], "_"));
        if let Some(d) = dump {
            // Scenario audio + truth for scoring other systems on identical input.
            std::fs::create_dir_all(d)?;
            let stem = d.join(&file);
            std::fs::write(stem.with_extension("wav"), crate::feedback::wav16(audio))?;
            let t: Vec<String> = truth.iter().map(|x| format!(r#"{{"start":{:.3},"end":{:.3},"surah":{},"ayah":{},"event":{}}}"#, x.start, x.end, x.surah, x.ayah, x.event)).collect();
            std::fs::write(stem.with_extension("json"), format!("[{}]", t.join(",")))?;
        }
        let mut feed = crate::bench_feed::Feed::from_env();
        let post = feed.posteriors(listener, &listener.fbank(audio));
        let mut tracker = Tracker::new(Chain::new(r), feed.options(Options::default()));
        let mut lead = crate::bench_feed::Lead::new(&feed, listener.chunk);
        let mut shown = Vec::with_capacity(post.logp.len());
        for (f, (lp, e)) in post.logp.iter().zip(&post.energy).enumerate() {
            // Visible-page prior as the extension sends it: the reader has the page of the
            // current ayah open (window of ayahs around it), refreshed once a second.
            if visible && f % 25 == 0 {
                let t = f as f32 * FRAME_SECS;
                if let Some(tr) = truth.iter().rev().find(|x| x.start <= t).or(truth.first()) {
                    let ch = tracker.chain();
                    let w0 = ch.loc.iter().position(|&l| l == (tr.surah, tr.ayah, 1)).unwrap();
                    let v = (ch.verse[w0] as usize + vis_offset) % ch.verse_first_word.len();
                    let a = ch.verse_first_word[v.saturating_sub(5)];
                    let b = ch.verse_first_word.get(v + 10).copied().unwrap_or(ch.words() as u32);
                    tracker.set_page(a..b, true);
                }
            }
            tracker.push_frame(lp, *e, post.voice[f]);
            lead.after(f, &mut tracker);
            shown.push(tracker.current());
        }
        let frames: Vec<Frame> = shown.iter().map(|p| p.map(|p| (p.loc.0, p.loc.1, matches!(p.state, State::Locked | State::Paused | State::Drifting)))).collect();
        if let Ok(d) = std::env::var("QV_TIMELINES") {
            // Our position timeline, in the format `score-external` reads (for analysis).
            std::fs::create_dir_all(&d)?;
            let ev: Vec<String> = frames.iter().enumerate().filter(|(f, p)| *f == 0 || frames[f - 1] != **p).map(|(f, p)| {
                let (su, ay, locked) = p.unwrap_or((0, 0, false));
                format!(r#"{{"t":{:.2},"state":"{}","surah":{su},"ayah":{ay}}}"#, f as f32 * FRAME_SECS, if locked { "Locked" } else { "Other" })
            }).collect();
            std::fs::write(Path::new(&d).join(format!("{file}.json")), format!("[{}]", ev.join(",")))?;
        }
        let s = score_frames(truth, &frames, &amb);
        let lat = s.latencies.iter().map(|l| format!("{l:.1}")).collect::<Vec<_>>().join(",");
        let line = format!(
            "{folder:<36} {:<28} ayah-correct {:5.1}% | wrong-locked {:4.1}% | relocation s [{lat}]{}",
            b.name,
            100.0 * s.correct as f32 / s.frames.max(1) as f32,
            100.0 * s.wrong_locked as f32 / s.frames.max(1) as f32,
            if s.missed > 0 { format!(" | MISSED {}", s.missed) } else { String::new() }
        );
        Ok((line, s))
    }).collect();
    let mut scores = Vec::with_capacity(scored.len());
    for res in scored {
        let (line, s) = res?;
        println!("{line}");
        lines.push(line);
        scores.push(s);
    }
    Ok(scores)
}

/// Prints the SUMMARY line over every recording's score and writes all lines to `out`.
pub(crate) fn finish(mut lines: Vec<String>, scores: &[Score], visible: bool, out: Option<&PathBuf>) -> Result<()> {
    let sum = |f: fn(&Score) -> usize| scores.iter().map(f).sum::<usize>();
    let (all_ok, all_frames, all_wrong, all_missed) = (sum(|s| s.correct), sum(|s| s.frames), sum(|s| s.wrong_locked), sum(|s| s.missed));
    let (un_ok, un_n) = (sum(|s| s.correct_unamb), sum(|s| s.frames_unamb));
    let mut all_lat: Vec<f32> = scores.iter().flat_map(|s| s.latencies.iter().copied()).collect();
    let mut all_trans: Vec<f32> = scores.iter().flat_map(|s| s.transitions.iter().copied()).collect();
    let within5 = all_lat.iter().filter(|&&l| l <= 5.0).count() as f32 / (all_lat.len() + all_missed).max(1) as f32;
    all_lat.sort_by(f32::total_cmp);
    let pct = |q: f32| all_lat.get(((all_lat.len() as f32 - 1.0) * q) as usize).copied().unwrap_or(f32::NAN);
    let summary = format!(
        "SUMMARY ayah-correct {:.1}% | wrong-locked {:.1}% | relocation median {:.1}s p90 {:.1}s | within 5 s {:.0}% | missed {all_missed}{}",
        100.0 * all_ok as f32 / all_frames.max(1) as f32,
        100.0 * all_wrong as f32 / all_frames.max(1) as f32,
        pct(0.5),
        pct(0.9),
        within5 * 100.0,
        if visible { " | visible prior" } else { "" }
    );
    let summary = format!(
        "{summary} | ayah-transition lag median {:.2}s | ayah-correct (unambiguous ayahs) {:.1}%",
        median(&mut all_trans),
        100.0 * un_ok as f32 / un_n.max(1) as f32
    );
    println!("{summary}");
    lines.push(summary);
    if let Some(o) = out {
        std::fs::write(o, lines.join("\n") + "\n")?;
    }
    Ok(())
}

fn load_truth(path: &Path) -> Result<Vec<Truth>> {
    let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(path)?)?;
    Ok(v.as_array()
        .context("truth array")?
        .iter()
        .map(|x| Truth {
            start: x["start"].as_f64().unwrap_or(0.0) as f32,
            end: x["end"].as_f64().unwrap_or(0.0) as f32,
            surah: x["surah"].as_u64().unwrap_or(0) as u16,
            ayah: x["ayah"].as_u64().unwrap_or(0) as u16,
            event: x["event"].as_bool().unwrap_or(false),
        })
        .collect())
}

/// Scores another system's position timelines (`[{t, state, surah, ayah}]`, as written by
/// data/compare/tilawa/run.mjs) against dumped scenario truth, with the same scorer as `bench`.
pub fn score_external(scenarios: &Path, timelines: &Path, locked_states: &[String], reference: &Path) -> Result<()> {
    let amb = ambiguous_ayahs(&Reference::load(reference)?);
    let (mut un_ok, mut un_n) = (0usize, 0usize);
    let mut entries: Vec<_> = std::fs::read_dir(timelines)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    entries.sort();
    let (mut ok, mut frames_n, mut wrong) = (0usize, 0usize, 0usize);
    let mut lat: Vec<f32> = Vec::new();
    let mut missed = 0;
    let mut trans: Vec<f32> = Vec::new();
    for tl in entries {
        let truth = load_truth(&scenarios.join(tl.file_name().unwrap()))?;
        let events: serde_json::Value = serde_json::from_reader(std::fs::File::open(&tl)?)?;
        let end = truth.last().map_or(0.0, |t| t.end);
        let n = (end / FRAME_SECS) as usize + 1;
        let mut frames: Vec<Frame> = vec![None; n];
        let ev = events.as_array().cloned().unwrap_or_default();
        let mut cur: Frame = None;
        let mut k = 0;
        for (f, slot) in frames.iter_mut().enumerate() {
            let t = f as f32 * FRAME_SECS;
            while k < ev.len() && ev[k]["t"].as_f64().unwrap_or(0.0) as f32 <= t {
                let e = &ev[k];
                let st = e["state"].as_str().unwrap_or("");
                let (su, ay) = (e["surah"].as_u64().unwrap_or(0) as u16, e["ayah"].as_u64().unwrap_or(0) as u16);
                cur = (su > 0).then_some((su, ay, locked_states.iter().any(|l| l == st)));
                k += 1;
            }
            *slot = cur;
        }
        let s = score_frames(&truth, &frames, &amb);
        un_ok += s.correct_unamb;
        un_n += s.frames_unamb;
        let l = s.latencies.iter().map(|l| format!("{l:.1}")).collect::<Vec<_>>().join(",");
        println!(
            "{:<70} ayah-correct {:5.1}% | wrong-locked {:4.1}% | relocation s [{l}]{}",
            tl.file_stem().unwrap().to_string_lossy(),
            100.0 * s.correct as f32 / s.frames.max(1) as f32,
            100.0 * s.wrong_locked as f32 / s.frames.max(1) as f32,
            if s.missed > 0 { format!(" | MISSED {}", s.missed) } else { String::new() }
        );
        ok += s.correct;
        frames_n += s.frames;
        wrong += s.wrong_locked;
        lat.extend(&s.latencies);
        missed += s.missed;
        trans.extend(&s.transitions);
    }
    let within5 = lat.iter().filter(|&&l| l <= 5.0).count() as f32 / (lat.len() + missed).max(1) as f32;
    lat.sort_by(f32::total_cmp);
    let pct = |q: f32| lat.get(((lat.len() as f32 - 1.0) * q) as usize).copied().unwrap_or(f32::NAN);
    println!(
        "SUMMARY ayah-correct {:.1}% | wrong-locked {:.1}% | relocation median {:.1}s p90 {:.1}s | within 5 s {:.0}% | missed {missed} | ayah-transition lag median {:.2}s | ayah-correct (unambiguous ayahs) {:.1}%",
        100.0 * ok as f32 / frames_n.max(1) as f32,
        100.0 * wrong as f32 / frames_n.max(1) as f32,
        pct(0.5),
        pct(0.9),
        within5 * 100.0,
        median(&mut trans),
        100.0 * un_ok as f32 / un_n.max(1) as f32
    );
    Ok(())
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f32::NAN)
}

/// Ayahs whose phonetic text (as reciters start it) occurs more than once in the Quran.
pub(crate) fn ambiguous_ayahs(r: &Reference) -> std::collections::HashSet<(u16, u16)> {
    let mut by_units: std::collections::HashMap<Vec<u8>, Vec<(u16, u16)>> = Default::default();
    for v in &r.verses {
        if let Some(u) = r.span_units(v.surah, v.ayah, v.ayah) {
            by_units.entry(u).or_default().push((v.surah, v.ayah));
        }
    }
    by_units.into_values().filter(|v| v.len() > 1).flatten().collect()
}
