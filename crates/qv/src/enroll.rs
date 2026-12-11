//! `qv enroll`: adapts the model to one reader from their own recordings, with no hand labels.
//! Two followers say which ayahs each recording read whole: our model and tracker (seeded at the start
//! word when the recording comes from quran-eg, whose sidecar names it) and, where a timeline sits beside
//! the recording (`<name>.tilawa.json`, from `scripts/tilawa-timeline.mjs`), Tilawa as a teacher for
//! pages our model cannot follow yet (github.com/yazinsai/tilawa: MIT code, CC BY 4.0 weights). An ayah
//! counts when a follower showed it whole and in order; our aligner places its text on the audio and it
//! is cut at the pauses around it. About a tenth of the distinct ayahs (at least one when there are two)
//! are held out with all their readings, so the score is on text the adaptation never saw. The model is
//! fine-tuned from `--base` on the rest, oversampled and mixed with other learners (so it adapts to the
//! voice instead of memorising the text); checkpoints are scored on the held-out ayahs and the best is
//! installed in `--out` only if it beats the base there.
use crate::infer::{Listener, Posteriors};
use anyhow::{Result, bail};
use clap::Parser;
use qv_text::reference::Reference;
use qv_track::{Chain, Options, State, Tracker};
use std::path::{Path, PathBuf};

#[derive(clap::Args, Clone)]
pub struct EnrollArgs {
    /// Recordings of the reader (16 kHz WAV from Save audio or `qv listen --save`, any length).
    pub wavs: Vec<PathBuf>,
    /// Model that follows the recordings to label them (default: runs/personal if present, else v5).
    #[arg(long)]
    pub labeler: Option<PathBuf>,
    /// Model to adapt (from scratch each time, so every enrollment uses all recordings so far).
    #[arg(long, default_value = "runs/v5")]
    pub base: PathBuf,
    #[arg(long, default_value = "runs/personal")]
    pub out: PathBuf,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
    /// Learner recordings mixed in so the model keeps other voices and does not memorise the text.
    #[arg(long, default_value = "data/feats-retasy-good")]
    pub mix: PathBuf,
    #[arg(long, default_value_t = 150)]
    pub steps: usize,
    #[arg(long, default_value = "data/user/enroll-auto")]
    pub work: PathBuf,
    /// Only find and cut the ayahs (into --work), without training.
    #[arg(long)]
    pub label_only: bool,
    /// Fine-tune with run F's pauses (DESIGN §38): the readings after their previous ayah, long gaps, edge
    /// pauses, breaths, and blank asked for in them, so the personal model does not unlearn the base's
    /// silence in pauses. Off until a run F model passes its gates.
    #[arg(long)]
    pub pauses: bool,
}

/// What `--pauses` adds to the fine-tune: run F's recipe for pauses (scripts/kaggle/run-f.sh).
pub const RUN_F_PAUSES: [&str; 14] = [
    "--context", "0.4,2,6", "--concat", "0.15", "--gap", "20,160", "--gap-long", "0.3,160,400,0.1,400,800",
    "--edge-pause", "0.5,300", "--breath", "0.5", "--pause-blank", "1.0,4",
];

/// The word a follower showed in each 40 ms frame (none while it searched).
type Shown = Vec<Option<u32>>;

/// One reading of one ayah: verse index, the samples it spans and the follower that found it.
struct Reading {
    verse: usize,
    from: usize,
    to: usize,
    by: &'static str,
}

/// Our model and tracker following the recording. A known start word (quran-eg's sidecar) seeds the
/// tracker there, with the page around it as the page prior. Returns what it showed and the seed word.
fn follow(post: &Posteriors, r: &Reference, start: Option<(u16, u16, u16)>) -> (Shown, Option<u32>) {
    let mut tracker = Tracker::new(Chain::new(r), Options::default());
    let seed = start.and_then(|st| tracker.chain().loc.iter().position(|&l| l == st)).map(|w| w as u32);
    if let Some(w0) = seed {
        tracker.seed(w0);
        let n = tracker.chain().words() as u32;
        tracker.set_page(w0..(w0 + 200).min(n), true);
    }
    let shown = post
        .logp
        .iter()
        .zip(&post.energy)
        .zip(&post.voice)
        .map(|((lp, e), v)| {
            tracker.push_frame(lp, *e, *v);
            tracker.current().filter(|p| matches!(p.state, State::Locked | State::Paused)).map(|p| p.word)
        })
        .collect();
    (shown, seed)
}

/// Tilawa's timeline as what it showed in each frame: the word of its latest locked or ambiguous event,
/// none while it was acquiring or lost.
fn teacher(ch: &Chain, path: &Path, frames: usize) -> Option<Shown> {
    let events: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    let index: std::collections::HashMap<(u16, u16, u16), u32> = ch.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    let frame = |t: Option<f64>| t.map(|t| ((t / 0.04).max(0.0) as usize).min(frames));
    let mut shown = vec![None; frames];
    for (i, e) in events.iter().enumerate() {
        let n = |k: &str| e[k].as_u64().map(|v| v as u16);
        let w = match (e["state"].as_str(), n("surah"), n("ayah"), n("word")) {
            (Some("locked" | "ambiguous"), Some(s), Some(a), Some(w)) => index.get(&(s, a, w)).copied(),
            _ => None,
        };
        let from = frame(e["t"].as_f64())?;
        let to = events.get(i + 1).and_then(|n| frame(n["t"].as_f64())).unwrap_or(frames);
        shown[from..to.max(from)].fill(w);
    }
    Some(shown)
}

/// The quietest frame among the `span` frames before `f`: the pause before speech that a follower
/// showed late.
fn pause(energy: &[f32], f: usize, span: usize) -> usize {
    let Some(last) = energy.len().checked_sub(1) else { return f };
    let f = f.min(last);
    (f.saturating_sub(span)..=f).min_by(|&a, &b| energy[a].total_cmp(&energy[b])).unwrap_or(f)
}

/// Frames within the tracker's VAD margin (2.0) of the recording's noise floor (its 10th percentile).
fn quiet_frames(energy: &[f32]) -> Vec<bool> {
    let mut s = energy.to_vec();
    s.sort_by(f32::total_cmp);
    let floor = s.get(s.len() / 10).copied().unwrap_or(0.0);
    energy.iter().map(|&e| e < floor + 2.0).collect()
}

/// A pause: at least 10 quiet frames (0.4 s), longer than the stops inside words. Cuts keep 8 of them
/// (0.32 s) next to the speech, as soft endings (a final nasal) can sit under the quiet line.
const PAUSE: usize = 10;

/// The last frame of the nearest pause ending within `span` frames before `f`.
fn pause_end_before(quiet: &[bool], f: usize, span: usize) -> Option<usize> {
    let mut g = f.min(quiet.len().checked_sub(1)?);
    let lo = f.saturating_sub(span);
    while g > lo {
        if quiet[g] {
            let mut a = g;
            while a > 0 && quiet[a - 1] {
                a -= 1;
            }
            if g - a + 1 >= PAUSE {
                return Some(g);
            }
            g = a;
        }
        g = g.saturating_sub(1);
    }
    None
}

/// The first frame of the first pause starting within `span` frames after `f`.
fn pause_start_after(quiet: &[bool], f: usize, span: usize) -> Option<usize> {
    let mut g = f;
    while g < quiet.len().min(f + span) {
        if quiet[g] {
            let len = quiet[g..].iter().take_while(|&&q| q).count();
            if len >= PAUSE {
                return Some(g);
            }
            g += len;
        } else {
            g += 1;
        }
    }
    None
}

/// Ayahs a follower showed whole, cut by forced alignment. A stretch where the shown position only moves
/// forward, through consecutive ayahs, says which ayahs were read and in what order; an ayah counts if
/// most of its words were shown, one of its first three and one of its last three. The Viterbi aligner
/// places that text on the audio between the pauses around the run, and each ayah is cut at its aligned
/// first and last units, without the silence around them.
fn whole(ch: &Chain, post: &Posteriors, x: &[f32], shown: &[Option<u32>], seed: Option<u32>, by: &'static str) -> Vec<Reading> {
    let verse = |w: u32| ch.verse[w as usize] as usize;
    let first = |v: usize| ch.verse_first_word[v];
    let words_in = |v: usize| ch.verse_first_word.get(v + 1).map_or(ch.words() as u32, |&w| w) - first(v);
    let unit = |w: u32| ch.word_start.get(w as usize).map_or(ch.len(), |&u| u as usize);
    let surah = |w: u32| ch.loc[w as usize].0;
    let frames = post.logp.len().min(shown.len());
    // Forward-moving stretches of (frame, word shown); the isti'adha is not an ayah to learn.
    let mut stretches: Vec<Vec<(usize, u32)>> = Vec::new();
    for (f, w) in shown[..frames].iter().enumerate() {
        let Some(w) = *w else { continue };
        if surah(w) == 0 {
            continue;
        }
        let open = stretches.last_mut().filter(|s| {
            let &(lf, last) = s.last().unwrap();
            f - lf <= 50 && w + 2 >= last && verse(w) <= verse(last) + 1
        });
        match open {
            Some(s) => s.push((f, w)),
            None => stretches.push(vec![(f, w)]),
        }
    }
    let quiet = quiet_frames(&post.energy);
    let mut out = Vec::new();
    for (i, st) in stretches.iter().enumerate() {
        let mut run: Vec<usize> = Vec::new();
        let mut verses: Vec<usize> = st.iter().map(|&(_, w)| verse(w)).collect();
        verses.sort();
        verses.dedup();
        for v in verses {
            let seen: std::collections::BTreeSet<u32> = st.iter().map(|&(_, w)| w).filter(|&w| verse(w) == v).collect();
            let n = words_in(v);
            let ok = seen.len() as f32 >= 0.8 * n as f32 && seen.first().is_some_and(|&w| w <= first(v) + 2) && seen.last().is_some_and(|&w| w + 2 >= first(v) + n);
            if std::env::var("QV_ENROLL_DEBUG").is_ok() {
                let (s, a, _) = ch.loc[first(v) as usize];
                eprintln!("  {by} stretch {:.1}-{:.1} s: {s}:{a} words {}/{n} first {:?} last {:?} ok {ok}", st[0].0 as f32 * 0.04, st[st.len() - 1].0 as f32 * 0.04, seen.len(), seen.first().map(|w| w - first(v) + 1), seen.last().map(|w| w - first(v) + 1));
            }
            if ok && run.last().is_none_or(|&p| p + 1 == v) {
                run.push(v);
            } else if ok {
                run = vec![v];
            }
        }
        // A reader who goes back into the middle of the last ayah to repeat part of it (the next stretch
        // starts inside it, past its first three words and before the last word shown, within 3 s) did
        // not read it straight through: a follower that ran ahead during the repeat would make it look
        // whole. Starting the ayah over is a new reading; the one before it stands.
        let &(end_f, _) = st.last().unwrap();
        if let (Some(&vb), Some(next)) = (run.last(), stretches.get(i + 1)) {
            let (nf, nw) = next[0];
            let last_seen = st.iter().filter(|&&(_, w)| verse(w) == vb).map(|p| p.1).max().unwrap_or(0);
            if nf - end_f <= 75 && verse(nw) == vb && nw > first(vb) + 2 && nw < last_seen {
                run.pop();
            }
        }
        let (Some(&va), Some(&vb)) = (run.first(), run.last()) else { continue };
        // The display trails the voice. The run starts after the nearest pause before its first ayah was
        // shown, looked for over the display's lag when what showed just before led into it (the ayah
        // before, the basmala or the isti'adha), else over 3 s, as a cold start trails most (with no
        // pause, the quietest frame of the lag, or 3 s before). A seeded tracker shows the start word from
        // the first frame: count from when it moves on.
        let (fa, wa) = st.iter().find(|&&(_, w)| verse(w) == va && Some(w) != seed).or_else(|| st.iter().find(|&&(_, w)| verse(w) == va)).copied().unwrap_or((0, first(va)));
        let leads_in = |w: u32| verse(w) + 1 == va || surah(w) == 0 || (surah(w), ch.loc[w as usize].1) == (1, 1);
        let before = shown[..fa].iter().rposition(|w| w.is_some_and(|w| verse(w) != va));
        let led_in = before.is_some_and(|b| fa - b <= 75 && shown[b].is_some_and(leads_in));
        let lag = 38 + 12 * (wa - first(va)) as usize;
        let a0 = match pause_end_before(&quiet, fa, if led_in { lag } else { 75 }) {
            Some(e) => e.saturating_sub(8),
            None if led_in => pause(&post.energy, fa, lag),
            None => fa.saturating_sub(75),
        };
        // It ends at the first pause after its last word was shown (a held display runs on through
        // silence), and never past the pause before the next ayah was shown.
        let after = st.iter().find(|&&(_, w)| verse(w) > vb).map(|p| p.0);
        let last_word = st.iter().filter(|&&(_, w)| verse(w) == vb).map(|p| p.1).max();
        let f_last = st.iter().find(|&&(_, w)| Some(w) == last_word).map_or(fa, |p| p.0);
        let last_vb = st.iter().filter(|&&(_, w)| verse(w) == vb).map(|p| p.0).max().unwrap_or(a0);
        let cap = after.map_or(last_vb + 25, |f| pause(&post.energy, f, 38));
        let a1 = pause_start_after(&quiet, f_last, 75).map_or(cap, |p| (p + 8).min(cap)).min(frames).max(a0 + 1);
        let (u0, u1) = (unit(first(va)), unit(first(vb) + words_in(vb)));
        let spans = qv_track::align::viterbi(ch, &post.logp[a0..a1.min(post.logp.len())], u0, u1);
        out.extend(cut(ch, x, &spans, a0, va..=vb, by));
    }
    out
}

/// Each ayah of `verses` cut at its aligned first and last units (`spans` start at frame `a0`), trimmed
/// of silence, kept if its pace is plausible (0.08–0.6 s per unit).
fn cut(ch: &Chain, x: &[f32], spans: &[qv_track::align::Span], a0: usize, verses: std::ops::RangeInclusive<usize>, by: &'static str) -> Vec<Reading> {
    let unit = |w: u32| ch.word_start.get(w as usize).map_or(ch.len(), |&u| u as usize);
    let mut out = Vec::new();
    for v in verses {
        let first = ch.verse_first_word[v];
        let next = ch.verse_first_word.get(v + 1).copied().unwrap_or(ch.words() as u32);
        let (v0, v1) = (unit(first), unit(next));
        let start = spans.iter().find(|s| s.pos >= v0).map(|s| s.start);
        let end = spans.iter().rev().find(|s| s.pos < v1).map(|s| s.start + s.frames);
        let (Some(start), Some(end)) = (start, end) else { continue };
        let (from, to) = trim(x, (a0 + start) * 640, ((a0 + end) * 640).min(x.len()));
        let rate = (to - from) as f32 / 16000.0 / (v1 - v0).max(1) as f32;
        if (0.08..=0.6).contains(&rate) {
            out.push(Reading { verse: v, from, to, by });
        }
    }
    out
}

/// The span without its leading and trailing silence (20 ms frames within 30 dB of the loud ones),
/// keeping 150 ms around the speech.
fn trim(x: &[f32], from: usize, to: usize) -> (usize, usize) {
    let e: Vec<f32> = x[from..to].chunks(320).map(|c| c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).collect();
    let mut sorted = e.clone();
    sorted.sort_by(f32::total_cmp);
    let Some(&loud) = sorted.get(sorted.len() * 95 / 100) else { return (from, to) };
    let on = |v: &f32| *v > loud * 1e-3;
    let (Some(a), Some(b)) = (e.iter().position(on), e.iter().rposition(on)) else { return (from, to) };
    (from + a.saturating_sub(7) * 320, (from + (b + 8) * 320).min(to))
}

fn write_wav(path: &Path, x: &[f32]) -> Result<()> {
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(path, crate::feedback::wav16(x))?;
    Ok(())
}

pub fn run(a: EnrollArgs) -> Result<()> {
    let labeler = a.labeler.clone().unwrap_or_else(|| if Path::new("runs/personal/model.bpk").exists() { "runs/personal".into() } else { "runs/v5".into() });
    let listener = Listener::load(&labeler, None)?;
    let r = Reference::load(&a.reference)?;
    let chain = Chain::new(&r);
    let mut found: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut taught = 0;
    for w in &a.wavs {
        let x = qv_audio::decode_file_16k(w)?;
        // A quran-eg recording says where reading started; otherwise the tracker finds the place.
        let start = std::fs::read_to_string(w.with_extension("json")).ok().and_then(|j| serde_json::from_str::<serde_json::Value>(&j).ok()).and_then(|j| {
            let p: Vec<u16> = j["start"].as_str()?.split(':').filter_map(|n| n.parse().ok()).collect();
            (p.len() == 3).then(|| (p[0], p[1], p[2]))
        });
        let post = listener.run(&listener.fbank(&x));
        let (shown, seed) = follow(&post, &r, start);
        let mut rs = whole(&chain, &post, &x, &shown, seed, "qv");
        // Tilawa as the teacher for ayahs our follower did not find.
        if let Some(t) = teacher(&chain, &w.with_extension("tilawa.json"), post.logp.len()) {
            let extra: Vec<Reading> = whole(&chain, &post, &x, &t, None, "tilawa").into_iter().filter(|q| rs.iter().all(|o| o.to <= q.from || q.to <= o.from)).collect();
            rs.extend(extra);
            rs.sort_by_key(|q| q.from);
        }
        // Two readings that overlap by more than 0.3 s cannot both be right: drop both.
        let clash = |q: &Reading, o: &Reading| !std::ptr::eq(q, o) && q.from.max(o.from) + 4800 < q.to.min(o.to);
        let keep: Vec<bool> = rs.iter().map(|q| !rs.iter().any(|o| clash(q, o))).collect();
        let mut keep = keep.into_iter();
        rs.retain(|_| keep.next().unwrap_or(false));
        let names: Vec<String> = rs
            .iter()
            .map(|q| {
                let (s, a, _) = chain.loc[chain.verse_first_word[q.verse] as usize];
                format!("{s}:{a} [{:.1}–{:.1} s{}]", q.from as f32 / 16000.0, q.to as f32 / 16000.0, if q.by == "qv" { String::new() } else { format!(", {}", q.by) })
            })
            .collect();
        println!("{}: {:.0} s, {} ayahs read whole ({})", w.display(), x.len() as f32 / 16000.0, rs.len(), names.join(" "));
        taught += rs.iter().filter(|q| q.by == "tilawa").count();
        found.extend(rs.into_iter().map(|q| (q.verse, x[q.from..q.to].to_vec())));
    }
    if found.is_empty() {
        bail!("no ayah was followed from start to end; record whole ayahs on a page and try again");
    }
    // Hold out about a tenth of the distinct ayahs (at least one if there are two), all their readings.
    let mut verses: Vec<usize> = found.iter().map(|f| f.0).collect();
    verses.sort();
    verses.dedup();
    let held: Vec<usize> = if verses.len() < 2 { vec![] } else { verses.iter().copied().skip(verses.len() / 2).step_by(10).take((verses.len() / 10).max(1)).collect() };
    let _ = std::fs::remove_dir_all(&a.work);
    let mut counts = std::collections::HashMap::<(bool, usize), usize>::new();
    for (v, x) in &found {
        let hold = held.contains(v);
        let (s, ay, _) = chain.loc[chain.verse_first_word[*v] as usize];
        // One file per ayah per folder (prep-dir's naming): repeats go to the next folder.
        let k = counts.entry((hold, *v)).and_modify(|c| *c += 1).or_insert(0);
        write_wav(&a.work.join(if hold { "hold" } else { "train" }).join(format!("r{k}")).join(format!("{s:03}{ay:03}.wav")), x)?;
    }
    if a.label_only {
        println!("cut {} readings into {} (--label-only: not training)", found.len(), a.work.display());
        return Ok(());
    }
    let feats = a.work.join("feats");
    let (mut train_dirs, mut hold_dir) = (Vec::new(), None);
    for (kind, reciter) in [("train", "enroll"), ("hold", "enroll-hold")] {
        let Ok(dirs) = std::fs::read_dir(a.work.join(kind)) else { continue };
        let out = feats.join(kind);
        std::fs::create_dir_all(&out)?;
        for d in dirs.flatten() {
            crate::prep::ayah_dir(&d.path(), reciter, &out.join(d.file_name()), &r, 40.0)?;
        }
        if kind == "train" { train_dirs.push(out) } else { hold_dir = Some(out) }
    }
    let n_train = found.len() - found.iter().filter(|f| held.contains(&f.0)).count();
    if n_train == 0 {
        bail!("every reading was held out; record more ayahs");
    }
    // Oversample to about a quarter of the utterances next to the mixed-in learners.
    let mix_n = crate::data::Corpus::open(&a.mix, &["*".to_string()], &r).map(|c| c.valid.len()).unwrap_or(300);
    let k = (mix_n as f32 / 3.0 / n_train as f32).ceil().max(1.0) as usize;
    let mut feat_list: Vec<String> = std::iter::repeat_n(train_dirs[0].display().to_string(), k).collect();
    feat_list.push(a.mix.display().to_string());
    if let Some(h) = &hold_dir {
        feat_list.push(h.display().to_string());
    }
    let run = a.work.join("run");
    std::fs::create_dir_all(&run)?;
    for f in ["config.json", "norm.json"] {
        std::fs::copy(a.base.join(f), run.join(f))?;
    }
    println!("training on {n_train} readings (x{k}) + {}, {} held-out ayahs, {} steps", a.mix.display(), held.len(), a.steps);
    let base = [
        "train", "--run", &run.display().to_string(), "--feats", &feat_list.join(","),
        "--valid-reciters", if hold_dir.is_some() { "enroll-hold" } else { "none" },
        "--init", &a.base.join("model.bpk").display().to_string(), "--steps", &a.steps.to_string(),
        "--warmup", "10", "--lr", "1e-4", "--max-frames", "7000", "--eval-every", "25", "--keep-ckpts",
        "--stream-only", "--chunks", "8", "--lefts", "8", "--level-match",
    ];
    let argv = base.into_iter().chain(RUN_F_PAUSES.into_iter().filter(|_| a.pauses));
    #[derive(Parser)]
    struct Train {
        #[command(flatten)]
        a: crate::train::TrainArgs,
    }
    crate::train::run(Train::parse_from(argv).a)?;
    // Score the base and every checkpoint on the held-out ayahs; without any, take step 50.
    let ckpts: Vec<(usize, PathBuf)> = (25..=a.steps).step_by(25).map(|s| (s, run.join(format!("ckpt-{s}.bpk")))).filter(|c| c.1.exists()).collect();
    let (best, base_per, best_per) = match &hold_dir {
        Some(h) => {
            let base_per = crate::train::per_on(&run, &a.reference, h, &a.base.join("model.bpk"))?;
            let mut best = (0usize, base_per);
            for (s, c) in &ckpts {
                let p = crate::train::per_on(&run, &a.reference, h, c)?;
                println!("  step {s}: held-out PER {:.1}%", p * 100.0);
                if p < best.1 {
                    best = (*s, p);
                }
            }
            (best.0, Some(base_per), Some(best.1))
        }
        None => (ckpts.iter().map(|c| c.0).find(|&s| s >= 50).unwrap_or(0), None, None),
    };
    if best == 0 {
        println!("no checkpoint beat {} on the held-out ayahs; {} unchanged", a.base.display(), a.out.display());
        return Ok(());
    }
    if let (Some(b), Some(p)) = (base_per, best_per) {
        if b - p < 0.01 {
            println!("best checkpoint (step {best}) gains under 1 point; {} unchanged", a.out.display());
            return Ok(());
        }
        // Never replace a personal model that does better on the same held-out ayahs.
        if let (Some(h), true) = (&hold_dir, a.out.join("model.bpk").exists()) {
            let current = crate::train::per_on(&run, &a.reference, h, &a.out.join("model.bpk"))?;
            if current <= p {
                println!("the current {} does better on these ayahs ({:.1}% vs {:.1}%); unchanged", a.out.display(), current * 100.0, p * 100.0);
                return Ok(());
            }
        }
    }
    std::fs::create_dir_all(&a.out)?;
    std::fs::copy(run.join(format!("ckpt-{best}.bpk")), a.out.join("model.bpk"))?;
    for f in ["config.json", "norm.json"] {
        std::fs::copy(a.base.join(f), a.out.join(f))?;
    }
    let note = format!(
        "Personal model: {} fine-tuned {best} steps on {n_train} readings from {} recording(s).\nHeld-out PER: base {} -> {}\n{}",
        a.base.display(),
        a.wavs.len(),
        base_per.map_or("n/a".into(), |p| format!("{:.1}%", p * 100.0)),
        best_per.map_or("n/a".into(), |p| format!("{:.1}%", p * 100.0)),
        if taught > 0 { format!("{taught} readings were labelled by Tilawa (github.com/yazinsai/tilawa, CC BY 4.0).\n") } else { String::new() },
    );
    std::fs::write(a.out.join("README.txt"), &note)?;
    print!("{note}");
    println!("installed in {}; rebuild the extension with scripts/build-extension.sh", a.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(s: &str) -> Vec<bool> {
        s.chars().map(|c| c == '.').collect()
    }

    #[test]
    fn pauses_are_ten_quiet_frames() {
        //          0123456789012345678901234567890
        let quiet = q("xxxx..xx..........xxxxx...xxxxx");
        assert_eq!(pause_end_before(&quiet, 22, 30), Some(17), "nearest pause back from frame 22");
        assert_eq!(pause_end_before(&quiet, 8, 8), None, "a 2-frame gap is a stop, not a pause");
        assert_eq!(pause_end_before(&quiet, 22, 4), None, "out of reach");
        assert_eq!(pause_start_after(&quiet, 0, 30), Some(8));
        assert_eq!(pause_start_after(&quiet, 19, 12), None, "3 quiet frames only");
        assert_eq!(pause_end_before(&[], 5, 5), None);
    }

    #[test]
    fn quiet_is_near_the_floor() {
        let e = [1.0, 1.5, 9.0, 8.0, 2.9, 3.1, 1.2, 1.1, 1.0, 1.0];
        assert_eq!(quiet_frames(&e), vec![true, true, false, false, true, false, true, true, true, true]);
        assert_eq!(pause(&e, 5, 3), 4, "quietest of frames 2..=5");
    }
}
