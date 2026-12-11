//! `qv bench-drift`: word-level following through what readers do between ayah boundaries: going back
//! a few words (a phrase) or a few ayahs, skipping ahead, and stretches the model cannot hear (noise,
//! mumbling, a dropout) while the reader goes on. Scenarios are spliced from held-out professional
//! recitations at word boundaries found by forced alignment. Scored per 40 ms frame against the word
//! being recited, for the tracker and for the pointer as displayed (the `qv-motion` follower the
//! extension and quran-eg move it with; with plans, QV_X_PLAN, as it plays them, DESIGN §35), and for
//! Tilawa's timeline when one sits beside the dumped WAV.
use crate::infer::{Listener, Posteriors};
use anyhow::Result;
use qv_motion::{Follower, Params, Reading};
use qv_text::reference::Reference;
use qv_track::plan::{Out, Sender};
use qv_track::{Chain, FRAME_SECS, Options, State, Tracker};
use rayon::prelude::*;
use std::fmt::Write;
use std::path::{Path, PathBuf};

const SR: f32 = 16000.0;
/// Samples cut before an aligned word start (CTC spikes trail the onset a little).
const LEAD: usize = 1280;

#[derive(Clone, Copy)]
enum Mask {
    /// Loud broadband noise over the speech.
    Noise,
    /// The speech low-passed and quietened: heard, but not its consonants.
    Mumble,
    /// Nothing at all (a microphone dropout); the reader goes on.
    Dropout,
}

enum Piece {
    /// Words `from..=to` (1-based) of an ayah; `to` 0 = to its end. `mask`: from word `at`, `secs` long.
    Words { s: u16, a: u16, from: u16, to: u16, mask: Option<(Mask, u16, f32)> },
    Pause(f32),
}

struct Scenario {
    name: &'static str,
    pieces: Vec<Piece>,
}

fn w(s: u16, a: u16, from: u16, to: u16) -> Piece {
    Piece::Words { s, a, from, to, mask: None }
}

fn masked(s: u16, a: u16, mask: Mask, at: u16, secs: f32) -> Piece {
    Piece::Words { s, a, from: 1, to: 0, mask: Some((mask, at, secs)) }
}

fn scenarios() -> Vec<Scenario> {
    use Piece::Pause;
    vec![
        Scenario { name: "phrase back 4 (2:13)", pieces: vec![w(2, 12, 1, 0), w(2, 13, 1, 11), Pause(0.5), w(2, 13, 8, 0), w(2, 14, 1, 0)] },
        Scenario { name: "phrase back 7 (2:20)", pieces: vec![w(2, 19, 1, 0), w(2, 20, 1, 14), Pause(0.5), w(2, 20, 8, 0), w(2, 21, 1, 6)] },
        Scenario {
            name: "back across ayah (36:12>11)",
            pieces: vec![w(36, 11, 1, 0), w(36, 12, 1, 4), Pause(0.5), w(36, 11, 9, 0), w(36, 12, 1, 0), w(36, 13, 1, 4)],
        },
        Scenario { name: "skip 5 words ahead (2:17)", pieces: vec![w(2, 16, 1, 0), w(2, 17, 1, 6), Pause(0.4), w(2, 17, 12, 0), w(2, 18, 1, 0)] },
        Scenario {
            name: "back 1 ayah (36:9>8)",
            pieces: vec![w(36, 6, 1, 0), w(36, 7, 1, 0), w(36, 8, 1, 0), w(36, 9, 1, 0), Pause(0.8), w(36, 8, 1, 0), w(36, 9, 1, 0), w(36, 10, 1, 0)],
        },
        Scenario {
            name: "back 3 ayahs (2:8>5)",
            pieces: vec![w(2, 3, 1, 0), w(2, 4, 1, 0), w(2, 5, 1, 0), w(2, 6, 1, 0), w(2, 7, 1, 0), w(2, 8, 1, 0), Pause(1.0), w(2, 5, 1, 0), w(2, 6, 1, 0), w(2, 7, 1, 0)],
        },
        Scenario { name: "ahead 2 ayahs (36:14>17)", pieces: vec![w(36, 13, 1, 0), w(36, 14, 1, 0), Pause(0.8), w(36, 17, 1, 0), w(36, 18, 1, 0), w(36, 19, 1, 0)] },
        Scenario { name: "stop at ayah end 4s (2:5)", pieces: vec![w(2, 4, 1, 0), w(2, 5, 1, 0), Pause(4.0), w(2, 6, 1, 0)] },
        Scenario { name: "noise 3s in 2:20", pieces: vec![w(2, 19, 1, 0), masked(2, 20, Mask::Noise, 6, 3.0), w(2, 21, 1, 0)] },
        Scenario { name: "noise 3s in 18:2", pieces: vec![w(18, 1, 1, 0), masked(18, 2, Mask::Noise, 5, 3.0), w(18, 3, 1, 0), w(18, 4, 1, 0)] },
        Scenario { name: "mumble 3s in 36:15", pieces: vec![w(36, 14, 1, 0), masked(36, 15, Mask::Mumble, 3, 3.0), w(36, 16, 1, 0)] },
        Scenario { name: "dropout 2s in 2:19", pieces: vec![w(2, 18, 1, 0), masked(2, 19, Mask::Dropout, 7, 2.0), w(2, 20, 1, 10)] },
    ]
}

/// The ayahs the scenarios are spliced from, in order: their clean recitations are `qv bench-hold`'s other readers.
pub(crate) fn ayahs() -> Vec<(u16, u16)> {
    let mut v: Vec<(u16, u16)> = scenarios().iter().flat_map(|sc| &sc.pieces).filter_map(|p| if let Piece::Words { s, a, .. } = *p { Some((s, a)) } else { None }).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// An ayah's audio and the sample where each of its words starts (and where the last one ends).
struct Clip {
    x: Vec<f32>,
    first_word: u32,
    starts: Vec<usize>,
    end: usize,
}

fn clip(aligner: &Listener, ch: &Chain, x: Vec<f32>, s: u16, a: u16) -> Option<Clip> {
    let w0 = ch.loc.iter().position(|&l| l == (s, a, 1))? as u32;
    let v = ch.verse[w0 as usize] as usize;
    let n = ch.verse_first_word.get(v + 1).map_or(ch.words() as u32, |&x| x) - w0;
    let unit = |w: u32| ch.word_start.get(w as usize).map_or(ch.len(), |&u| u as usize);
    // The block path whatever QV_BLOCK says: these cuts and word times are the bench's fixture. Where a
    // reciter repeats a phrase (Ayman Sowaid in 2:14, 2:17, 2:19, 18:2 and 36:14), which repeat a word
    // aligns to flips on the small differences between the forward passes.
    let post = aligner.run_block(&aligner.fbank(&x));
    let spans = qv_track::align::viterbi(ch, &post.logp, unit(w0), unit(w0 + n));
    let starts: Option<Vec<usize>> = (0..n).map(|k| spans.iter().find(|sp| sp.pos >= unit(w0 + k)).map(|sp| (sp.start * 640).saturating_sub(LEAD))).collect();
    let end = spans.last().map(|sp| ((sp.start + sp.frames) * 640 + LEAD).min(x.len()))?;
    Some(Clip { x, first_word: w0, starts: starts?, end })
}

/// What is recited when: (start s, end s, word index in the Quran), and where readers relocate
/// (a piece not continuing the one before) and where the audio is masked (start s, end s).
#[derive(Default)]
struct Truth {
    words: Vec<(f32, f32, u32)>,
    events: Vec<f32>,
    masks: Vec<(f32, f32)>,
    /// Silences (start, end) and the last word read before each.
    holds: Vec<(f32, f32, u32)>,
}

fn build<'a>(sc: &Scenario, clips: impl Fn(u16, u16) -> Option<&'a Clip>) -> Option<(Vec<f32>, Truth)> {
    let mut audio: Vec<f32> = Vec::new();
    let mut truth = Truth::default();
    let mut rng = crate::data::Rng(11);
    let mut last_word: Option<u32> = None;
    for p in &sc.pieces {
        match p {
            Piece::Pause(secs) => {
                let t0 = audio.len() as f32 / SR;
                audio.extend((0..(secs * SR) as usize).map(|_| (rng.f() - 0.5) * 0.002));
                if let Some(l) = last_word {
                    truth.holds.push((t0, audio.len() as f32 / SR, l));
                }
            }
            Piece::Words { s, a, from, to, mask } => {
                let c = clips(*s, *a)?;
                let n = c.starts.len() as u16;
                let to = if *to == 0 { n } else { (*to).min(n) };
                let (k0, k1) = ((*from).max(1) - 1, to - 1);
                let first = c.first_word + u32::from(k0);
                if last_word.is_some_and(|l| l + 1 != first) || last_word.is_none() {
                    truth.events.push(audio.len() as f32 / SR);
                }
                let from_s = if k0 == 0 { 0 } else { c.starts[k0 as usize] };
                let to_s = if k1 + 1 == n { c.x.len() } else { c.starts[k1 as usize + 1] + LEAD };
                let off = audio.len();
                let mut x = c.x[from_s..to_s.min(c.x.len())].to_vec();
                if let Some((m, at, secs)) = mask {
                    let m0 = c.starts[(*at).clamp(1, n) as usize - 1].saturating_sub(from_s).min(x.len());
                    let m1 = (m0 + (secs * SR) as usize).min(x.len());
                    apply(*m, &mut x[m0..m1], &mut rng);
                    truth.masks.push(((off + m0) as f32 / SR, (off + m1) as f32 / SR));
                }
                for k in k0..=k1 {
                    let ws = c.starts[k as usize].max(from_s) - from_s;
                    let we = if k + 1 < n { c.starts[k as usize + 1] } else { c.end }.min(to_s) - from_s;
                    truth.words.push(((off + ws) as f32 / SR, (off + we) as f32 / SR, c.first_word + u32::from(k)));
                }
                audio.extend_from_slice(&x);
                last_word = Some(c.first_word + u32::from(k1));
            }
        }
    }
    Some((audio, truth))
}

fn apply(m: Mask, x: &mut [f32], rng: &mut crate::data::Rng) {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt();
    match m {
        Mask::Noise => x.iter_mut().for_each(|v| *v += (rng.f() - 0.5) * 2.0 * rms * 1.8),
        Mask::Mumble => {
            // Two one-pole low-passes at ~500 Hz, at a third of the level.
            let k = 1.0 - (-2.0 * std::f32::consts::PI * 500.0 / SR).exp();
            for _ in 0..2 {
                let mut y = 0.0;
                for v in x.iter_mut() {
                    y += k * (*v - y);
                    *v = y;
                }
            }
            x.iter_mut().for_each(|v| *v *= 0.33);
        }
        Mask::Dropout => x.iter_mut().for_each(|v| *v = (rng.f() - 0.5) * 0.002),
    }
}

/// The word being recited at `t`, if any.
fn word_at(truth: &Truth, t: f32) -> Option<u32> {
    truth.words.iter().find(|&&(a, b, _)| t >= a && t < b).map(|w| w.2)
}

/// Per-frame word shown (and whether it counts as found), from some follower.
type Shown = Vec<Option<u32>>;

#[derive(Default)]
struct Score {
    frames: usize,
    exact: usize,
    near: usize,
    /// Per relocation: seconds until within a word of the reader for 0.4 s (None = not in 8 s).
    relocations: Vec<Option<f32>>,
    /// Per mask: words behind the reader when the audio comes back, share of the reader's progress
    /// the pointer kept up with during it, seconds to get back within a word.
    masks: Vec<(i64, f32, Option<f32>)>,
    /// Per silence: the most words the pointer went past the last word read (0.3 s on, to the end).
    holds: Vec<i64>,
}

fn settle(truth: &Truth, shown: &Shown, from: f32) -> Option<f32> {
    let f0 = (from / FRAME_SECS) as usize;
    let ok = |f: usize| {
        let t = f as f32 * FRAME_SECS;
        match (shown.get(f).copied().flatten(), word_at(truth, t)) {
            (Some(s), Some(w)) => s.abs_diff(w) <= 1,
            (_, None) => true,
            _ => false,
        }
    };
    (f0..shown.len().min(f0 + 200)).find(|&f| (f..f + 10).all(|g| g >= shown.len() || ok(g))).map(|f| f as f32 * FRAME_SECS - from)
}

fn score(truth: &Truth, shown: &Shown) -> Score {
    let mut s = Score::default();
    for (f, p) in shown.iter().enumerate() {
        let Some(w) = word_at(truth, f as f32 * FRAME_SECS) else { continue };
        s.frames += 1;
        if let Some(p) = p {
            s.exact += (*p == w) as usize;
            s.near += (p.abs_diff(w) <= 1) as usize;
        }
    }
    s.relocations = truth.events.iter().skip(1).map(|&t| settle(truth, shown, t)).collect();
    for &(a, b) in &truth.masks {
        let at = |t: f32| shown.get((t / FRAME_SECS) as usize).copied().flatten();
        let (wa, wb) = (word_at(truth, a), word_at(truth, b - 0.01).or_else(|| word_at(truth, b)));
        let behind = match (wb, at(b)) {
            (Some(w), Some(p)) => i64::from(w) - i64::from(p),
            _ => 99,
        };
        let kept = match (wa, wb, at(a), at(b)) {
            (Some(ta), Some(tb), Some(pa), Some(pb)) if tb > ta => (i64::from(pb) - i64::from(pa)) as f32 / (tb - ta) as f32,
            _ => 0.0,
        };
        s.masks.push((behind, kept, settle(truth, shown, b)));
    }
    for &(a, b, last) in &truth.holds {
        let (f0, f1) = (((a + 0.3) / FRAME_SECS) as usize, ((b / FRAME_SECS) as usize).min(shown.len()));
        let ahead = (f0..f1).filter_map(|f| shown[f]).map(|p| i64::from(p) - i64::from(last)).max().unwrap_or(0);
        s.holds.push(ahead.max(0));
    }
    s
}

/// The tracker over the recording, with the page prior the extension and quran-eg send (the
/// reader's ayah, 5 before and 10 after); returns its frames, the follower's display and the
/// QV_DRIFT_TRACE lines. With plans the display follows them and the voice level (`qv_motion::Params::from_env`), as
/// a client of `qv listen` gets them; without, exactly as before. `block`: the listener's step (frames).
fn follow(ch: &Chain, r: &Reference, post: &Posteriors, truth: &Truth, block: usize, feed: &crate::bench_feed::Feed) -> (Shown, Shown, String) {
    let mut tracker = Tracker::new(Chain::new(r), feed.options(Options::default()));
    let (mut lead, mut queue) = (crate::bench_feed::Lead::new(feed, block), std::collections::VecDeque::new());
    let mut follower = Follower::default();
    let plans = tracker.plans();
    let params = if plans { Params::from_env() } else { Params::default() };
    let (mut tracked, mut displayed, mut trace) = (Vec::new(), Vec::new(), String::new());
    let (mut msg, mut sender, mut shown, mut heard) = (None, Sender::default(), None, 0);
    for (f, (lp, e)) in post.logp.iter().zip(&post.energy).enumerate() {
        let t = f as f32 * FRAME_SECS;
        if f % 25 == 0 {
            let near = truth.words.iter().rev().find(|x| x.0 <= t).or(truth.words.first()).map(|x| x.2);
            if let Some(wd) = near {
                let v = ch.verse[wd as usize] as usize;
                let a = ch.verse_first_word[v.saturating_sub(5)];
                let b = ch.verse_first_word.get(v + 10).copied().unwrap_or(ch.words() as u32);
                tracker.set_page(a..b, true);
            }
        }
        if let Some(p) = tracker.push_frame(lp, *e, post.voice[f]) {
            msg = Some(p);
        }
        lead.after(f, &mut tracker);
        let cur = tracker.current().filter(|p| p.loc.0 > 0 && p.state != State::Searching);
        // QV_DRIFT_TRACE=1: the tracker's evidence through each masked stretch (and 1 s around it).
        if std::env::var_os("QV_DRIFT_TRACE").is_some() && f % 3 == 0 && truth.masks.iter().any(|&(a, b)| t > a - 1.0 && t < b + 1.0) {
            let peak = lp.iter().skip(1).map(|v| v.exp()).fold(0.0, f32::max);
            let (q, push) = tracker.quality();
            let truth_w = word_at(truth, t).map_or(-1, i64::from);
            let masked = truth.masks.iter().any(|&(a, b)| t >= a && t < b);
            let _ = writeln!(
                trace,
                "  t {t:6.2}{} peak {peak:.2} e {e:5.2} q {q:.2} push {push:.2} {:?} off {}",
                if masked { "*" } else { " " },
                cur.map(|p| p.state),
                cur.map_or("-".into(), |p| (i64::from(p.word) - truth_w).to_string())
            );
        }
        tracked.push(cur.map(|p| p.word));
        // A frame's voice level reaches the display 0.06 s after it ends (with plans, as `qv listen` sends it).
        while plans && (heard + 1) as f32 * FRAME_SECS + 0.06 <= t {
            follower.voice((heard + 1) as f32 * FRAME_SECS, post.voice[heard] * 4.343, f64::from(t), &params);
            heard += 1;
        }
        // Just inside the last word of `w`'s ayah.
        let end = |w: u32| {
            let v = ch.verse[w as usize] as usize;
            let last = ch.verse_first_word.get(v + 1).map_or(ch.words() as u32, |&w| w) - 1;
            last as f32 + 0.95
        };
        // Messages go out once per block (320 ms, 160 ms at QV_CHUNK=4), as the engine sends them, or as
        // `bench_feed` says; each reaches the display when its frame is released.
        if feed.emits(f, block)
            && let Some(out) = sender.block(msg.take(), tracker.plan())
        {
            queue.push_back((feed.due(f, block), t, out));
        }
        while queue.front().is_some_and(|q| q.0 <= f) {
            let (due, tm, out) = queue.pop_front().unwrap();
            // Of the pointers reaching the display at one instant only the last is seen.
            if matches!(out, Out::Pointer(..)) && queue.iter().take_while(|q| q.0 == due).any(|q| matches!(q.2, Out::Pointer(..))) {
                continue;
            }
            match out {
                Out::Pointer(p, plan) => {
                    let reading = match p.state {
                        State::Locked => Some(Reading::Locked),
                        State::Tentative => Some(Reading::Tentative),
                        State::Drifting => Some(Reading::Drifting),
                        State::Paused => Some(Reading::Paused),
                        State::Searching => None,
                    };
                    match reading.filter(|_| p.loc.0 > 0) {
                        Some(rd) => {
                            match plan.filter(|_| params.plan && rd == Reading::Locked) {
                                Some(pl) => follower.update_plan(&crate::hold::motion_plan(&pl), rd, p.confidence, p.speed, tm, f64::from(t), &params),
                                None => {
                                    let letters = ch.word_letters(p.word);
                                    let frac = if letters > 0 { ((f32::from(p.letter) + 0.5) / f32::from(letters)).min(0.95) } else { 0.5 };
                                    follower.update(p.word as f32 + frac, rd, p.confidence, p.speed, tm, f64::from(t), &params)
                                }
                            };
                            follower.set_end(Some(end(p.word)));
                            shown = Some((rd, p.confidence, p.speed));
                        }
                        None => {
                            follower.hide();
                            shown = None;
                        }
                    }
                }
                Out::Replan(pl) => {
                    if let Some((rd, conf, speed)) = shown.filter(|_| params.plan) {
                        follower.update_plan(&crate::hold::motion_plan(&pl), rd, conf, speed, tm, f64::from(t), &params);
                        follower.set_end(Some(end(pl.ev.0)));
                    }
                }
            }
        }
        displayed.push(follower.tick(f64::from(t), FRAME_SECS, &params).map(|(x, _)| x.max(0.0) as u32));
    }
    (tracked, displayed, trace)
}

/// One scenario's scores per follower, and its QV_DRIFT_TRACE lines.
type Outcome = (Vec<(&'static str, Score)>, String);

/// Tilawa's timeline (`scripts/tilawa-timeline.mjs`) as frames of words shown.
fn tilawa(ch: &Chain, path: &Path, frames: usize) -> Option<Shown> {
    let events: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    let index: std::collections::HashMap<(u16, u16, u16), u32> = ch.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    let mut shown = vec![None; frames];
    for (i, e) in events.iter().enumerate() {
        let n = |k: &str| e[k].as_u64().map(|v| v as u16);
        let wd = match (e["state"].as_str(), n("surah"), n("ayah"), n("word")) {
            (Some("locked" | "ambiguous"), Some(s), Some(a), Some(w)) => index.get(&(s, a, w)).copied(),
            _ => None,
        };
        let f0 = ((e["t"].as_f64()? / 0.04) as usize).min(frames);
        let f1 = events.get(i + 1).and_then(|n| n["t"].as_f64()).map_or(frames, |t| ((t / 0.04) as usize).min(frames));
        shown[f0..f1.max(f0)].fill(wd);
    }
    Some(shown)
}

fn fmt(s: &Score) -> String {
    let rel: Vec<String> = s.relocations.iter().map(|r| r.map_or("MISS".into(), |t| format!("{t:.1}"))).collect();
    let masks: Vec<String> = s.masks.iter().map(|(b, k, c)| format!("behind {b} kept {:.0}% back {}", k * 100.0, c.map_or("MISS".into(), |t| format!("{t:.1}s")))).collect();
    format!(
        "word {:5.1}% ±1 {:5.1}%{}{}{}",
        100.0 * s.exact as f32 / s.frames.max(1) as f32,
        100.0 * s.near as f32 / s.frames.max(1) as f32,
        if rel.is_empty() { String::new() } else { format!(" | relocate s [{}]", rel.join(",")) },
        if masks.is_empty() { String::new() } else { format!(" | {}", masks.join("; ")) },
        if s.holds.is_empty() { String::new() } else { format!(" | ran ahead in silence {:?}", s.holds) }
    )
}

#[derive(clap::Args, Clone)]
pub struct DriftArgs {
    #[arg(long, default_value = "runs/personal")]
    pub run: PathBuf,
    /// Places word boundaries in the clean recitations.
    #[arg(long, default_value = "runs/v5")]
    pub aligner: PathBuf,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "Muhammad_Jibreel_64kbps,Khaalid_Abdullaah_al-Qahtaanee_192kbps,Ayman_Sowaid_64kbps")]
    pub folders: Vec<String>,
    #[arg(long, default_value = "data/bench/cache")]
    pub cache: PathBuf,
    /// Write each scenario's WAV here, and score `<name>.tilawa.json` timelines found beside them.
    #[arg(long)]
    pub dump: Option<PathBuf>,
}

pub fn run(a: DriftArgs) -> Result<()> {
    let r = Reference::load(&a.reference)?;
    let ch = Chain::new(&r);
    let aligner = Listener::load_burn(&a.aligner, None)?;
    let listener = Listener::load(&a.run, None)?;
    let agent: ureq::Agent = ureq::Agent::config_builder().ip_family(ureq::config::IpFamily::Ipv4Only).build().into();
    let scs = scenarios();
    // Every ayah the scenarios use, per folder: fetched in order (the cache on disk), aligned in parallel.
    let mut need: Vec<(usize, u16, u16)> = Vec::new();
    for fi in 0..a.folders.len() {
        for p in scs.iter().flat_map(|sc| &sc.pieces) {
            if let Piece::Words { s, a: ay, .. } = *p
                && !need.contains(&(fi, s, ay))
            {
                need.push((fi, s, ay));
            }
        }
    }
    let audio: Vec<Option<Vec<f32>>> = need.iter().map(|&(fi, s, ay)| crate::bench::fetch(&agent, &a.cache, &a.folders[fi], s, ay).ok()).collect();
    let clips: std::collections::HashMap<(usize, u16, u16), Clip> =
        need.par_iter().zip(audio).filter_map(|(&(fi, s, ay), x)| Some(((fi, s, ay), clip(&aligner, &ch, x?, s, ay)?))).collect();
    // Scenarios are independent: run in parallel, reported in order.
    let jobs: Vec<(usize, &Scenario)> = (0..a.folders.len()).flat_map(|fi| scs.iter().map(move |sc| (fi, sc))).collect();
    let results: Vec<Result<Option<Outcome>>> = jobs
        .par_iter()
        .map(|&(fi, sc)| {
            let Some((audio, truth)) = build(sc, |s, ay| clips.get(&(fi, s, ay))) else { return Ok(None) };
            let mut feed = crate::bench_feed::Feed::from_env();
            let post = feed.posteriors(&listener, &listener.fbank(&audio));
            let (tracked, displayed, trace) = follow(&ch, &r, &post, &truth, listener.chunk, &feed);
            let mut scored = vec![("tracker", score(&truth, &tracked)), ("display", score(&truth, &displayed))];
            if let Some(d) = &a.dump {
                std::fs::create_dir_all(d)?;
                let stem = d.join(format!("{}__{}", a.folders[fi], sc.name.replace([' ', ':', '>', '(', ')'], "_")));
                std::fs::write(stem.with_extension("wav"), crate::feedback::wav16(&audio))?;
                if let Some(t) = tilawa(&ch, &stem.with_extension("tilawa.json"), tracked.len()) {
                    scored.push(("tilawa", score(&truth, &t)));
                }
            }
            Ok(Some((scored, trace)))
        })
        .collect();
    let mut total: [Score; 3] = Default::default();
    let mut have_tilawa = false;
    for (&(fi, sc), res) in jobs.iter().zip(results) {
        let folder = &a.folders[fi];
        let Some((scored, trace)) = res? else {
            println!("{folder:<36} {:<28} could not be built", sc.name);
            continue;
        };
        eprint!("{trace}");
        have_tilawa |= scored.len() > 2;
        for (k, (who, s)) in scored.into_iter().enumerate() {
            println!("{folder:<36} {:<28} {who:<8} {}", sc.name, fmt(&s));
            let t = &mut total[k];
            t.frames += s.frames;
            t.exact += s.exact;
            t.near += s.near;
            t.relocations.extend(s.relocations);
            t.masks.extend(s.masks);
            t.holds.extend(s.holds);
        }
    }
    println!();
    for (k, who) in ["tracker", "display", "tilawa"].iter().enumerate() {
        if k == 2 && !have_tilawa {
            continue;
        }
        let t = &total[k];
        let mut rel: Vec<f32> = t.relocations.iter().flatten().copied().collect();
        rel.sort_by(f32::total_cmp);
        let missed = t.relocations.iter().filter(|r| r.is_none()).count();
        let med = rel.get(rel.len() / 2).copied().unwrap_or(f32::NAN);
        let behind: Vec<i64> = t.masks.iter().map(|m| m.0).collect();
        let kept = t.masks.iter().map(|m| m.1).sum::<f32>() / t.masks.len().max(1) as f32;
        let back: Vec<f32> = t.masks.iter().filter_map(|m| m.2).collect();
        let ran = t.holds.iter().filter(|&&h| h > 0).count();
        println!(
            "{who:<8} silences: ran ahead in {ran}/{} (words {:?})",
            t.holds.len(),
            t.holds.iter().filter(|&&h| h > 0).collect::<Vec<_>>()
        );
        println!(
            "{who:<8} word {:5.1}% ±1 {:5.1}% | relocation median {med:.1} s, missed {missed}/{} | masks: words behind {:?}, kept {:.0}% of the pace, back within a word in {:.1} s on average",
            100.0 * t.exact as f32 / t.frames.max(1) as f32,
            100.0 * t.near as f32 / t.frames.max(1) as f32,
            t.relocations.len(),
            behind,
            kept * 100.0,
            back.iter().sum::<f32>() / back.len().max(1) as f32
        );
    }
    Ok(())
}
