//! `qv bench-hold` (DESIGN §34): where the pointer is through held sounds, short letters, word ends and the reader's
//! stops, against a truth the trackers under test have no part in. Abdal's three surahs and the drift bench's three
//! held-out reciters (their clean ayahs strung as one reading), aligned ayah by ayah on the aligner's block-path
//! posteriors: a letter starts 0.04 s before its first spike, one that begins with a held consonant once the letter
//! before has had 0.25 s; a pause is an alignment gap of 0.4 s or more where the energy is a unit under the speech
//! level, never the presence signal under test; an ayah the reciter repeats a phrase in (found by the alignment's
//! score) is scored on its own. Classes come from a frozen table read from the tajweed tags (`--classes`), not from
//! `Chain::hold`. Scored per 40 ms frame for the tracker, its messages at lead 0 and with the unit lead, today's
//! follower fed each ('old', and 'old-live': what the user sees; 'old-all': fed every message `qv listen` sends, as an
//! older client reads them, which must be 'old-live'), the plan played plainly ('player', `qv_track::player`) and as
//! the display follower plays it ('display', `qv_motion` with plans and the voice, DESIGN §35), in two regimes of
//! display lead.
use crate::infer::{CLASSES, Listener, Posteriors};
use anyhow::{Context, Result, bail, ensure};
use qv_motion::{Follower, Params, Reading};
use qv_track::plan::Plan as TrackPlan;
use qv_text::reference::Reference;
use qv_track::plan::{Out, Sender};
use qv_track::player::Player;
use qv_track::{Chain, FRAME_SECS, Options, Pointer, State, Tracker, align};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::PathBuf;

/// CTC spikes trail the sound (s): what a display lead adds to the latency, and how far a letter starts before its spike.
const SPIKE: f32 = 0.08;
const ONSET: f32 = 0.04;
/// A letter that begins with a held consonant starts at most this long after the letter before it (s).
const HELD_START: f32 = 0.25;
/// Cost of a restart in the repeat search (nats): only a phrase heard again pays for it.
const REPEAT: f32 = 15.0;
/// Display ticks per second, and how late the voice level reaches the display (s).
const FPS: f64 = 60.0;
const VOICE_LATE: f64 = 0.06;

#[derive(clap::Args, Clone)]
pub struct HoldArgs {
    #[arg(long, default_value = "runs/personal-b05")]
    pub run: PathBuf,
    /// The truth's model: its block-path posteriors are aligned ayah by ayah.
    #[arg(long, default_value = "runs/v5")]
    pub aligner: PathBuf,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
    /// The frozen class table (per word: its units' timing kinds and its classes).
    #[arg(long)]
    pub classes: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "036,067,078")]
    pub abdal: Vec<String>,
    #[arg(long, value_delimiter = ',', default_value = "Muhammad_Jibreel_64kbps,Khaalid_Abdullaah_al-Qahtaanee_192kbps,Ayman_Sowaid_64kbps")]
    pub folders: Vec<String>,
    #[arg(long, default_value = "data/bench/cache")]
    pub cache: PathBuf,
    /// Display leads (s): latency, capture and the spike delay. A message is shown the lead less the spike delay after
    /// its block, and the tracker's unit lead is the reader's speed times it.
    #[arg(long, value_delimiter = ',', default_value = "0.14,0.28")]
    pub leads: Vec<f32>,
    /// Seconds from a block's end to its message being shown, per lead, in place of the lead less the spike delay (to
    /// compare with an emulation that delivered messages otherwise).
    #[arg(long, value_delimiter = ',')]
    pub delays: Vec<f32>,
    /// Every number as `set regime row metric value` lines.
    #[arg(long)]
    pub tsv: Option<PathBuf>,
    /// Per reading and lead, every frame (the truth and each row's position) and every message, for a closer look.
    #[arg(long)]
    pub dump: Option<PathBuf>,
}

/// Letter classes (the table's kinds); a letter takes the first held kind among its units, else natural, else plain.
const PLAIN: u8 = 0;
const SHADDAH: u8 = 1;
const GHUNNAH: u8 = 2;
const NATURAL: u8 = 3;
const MUNFASIL: u8 = 4;
const MUTTASIL: u8 = 5;
const LAZIM: u8 = 6;
const ARID: u8 = 7;
const LETTER_CLASSES: [&str; 8] = ["plain", "shaddah", "ghunnah", "natural", "munfasil", "muttasil", "lazim", "arid"];
/// Word classes in the table, by bit.
const WORD_CLASSES: [&str; 15] =
    ["plain", "tabii", "shaddah", "munfasil", "munfasil_jamaa", "muttasil", "lazim", "arid_end", "nm_shaddah", "ikhfa", "iqlab", "idgham_wy", "idgham_mn", "nasal_end", "waqf_mid"];

fn bit(name: &str) -> u16 {
    1 << WORD_CLASSES.iter().position(|&c| c == name).unwrap()
}

/// The frozen table: per word, its connected units' kinds and its classes.
struct Table {
    kinds: Vec<Vec<u8>>,
    classes: Vec<u16>,
}

fn table(path: &std::path::Path, ch: &Chain) -> Result<Table> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let (mut kinds, mut classes) = (Vec::new(), Vec::new());
    for (i, line) in text.lines().skip(1).enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        ensure!(f.len() == 6, "{}: line {}", path.display(), i + 2);
        let loc: Vec<u16> = f[..3].iter().map(|x| x.parse()).collect::<Result<_, _>>()?;
        ensure!(f[3].parse::<usize>()? == i && ch.loc.get(i) == Some(&(loc[0], loc[1], loc[2])), "{}: word {i} is not the chain's", path.display());
        kinds.push(f[4].split(' ').map(|u| u.split_once(':').map_or(Ok(0), |(_, k)| k.parse())).collect::<Result<Vec<u8>, _>>()?);
        let mut c = 0;
        for name in f[5].split(',') {
            let Some(b) = WORD_CLASSES.iter().position(|&x| x == name) else { bail!("{}: class {name}", path.display()) };
            c |= 1 << b;
        }
        classes.push(c);
    }
    Ok(Table { kinds, classes })
}

/// Each chain position's kind from the table: the word's units as the chain pushed them (the wasl prefix has none, and
/// a unit repeated across a word boundary is the first one, as `Chain` keeps it).
fn position_kinds(ch: &Chain, r: &Reference, t: &Table) -> Result<Vec<u8>> {
    let mut out = vec![0u8; ch.len()];
    let (mut k, mut wi, mut last): (usize, u32, Option<(u8, u32)>) = (0, 0, None);
    for v in &r.verses {
        for w in r.verse_words(v) {
            let prefix = w.start.len() - w.connected.len();
            for (i, &u) in w.start[..prefix].iter().chain(&w.connected).enumerate() {
                if last.is_some_and(|(lu, lw)| lu == u && lw + 1 >= wi) {
                    continue;
                }
                ensure!(k < ch.len() && ch.unit[k] == u && ch.word[k] == wi, "position {k} is not word {wi}'s unit {i}");
                out[k] = if i < prefix { 0 } else { t.kinds[wi as usize].get(i - prefix).copied().unwrap_or(0) };
                last = Some((u, wi));
                k += 1;
            }
            wi += 1;
        }
    }
    Ok(out)
}

fn vowel(u: u8) -> bool {
    matches!(qv_text::units::name(u), "a" | "i" | "u" | "A" | "I" | "U")
}

fn last_word(ch: &Chain, w: u32) -> u32 {
    let v = ch.verse[w as usize] as usize;
    ch.verse_first_word.get(v + 1).map_or(ch.words() as u32, |&x| x) - 1
}

fn word_end(ch: &Chain, w: u32) -> usize {
    ch.word_start.get(w as usize + 1).map_or(ch.len(), |&x| x as usize)
}

/// A reading: its audio, whether the reader has the page open (the drift bench's readers, as it sends it), and per ayah
/// its first word and the frames its alignment searches.
struct Source {
    name: String,
    audio: Vec<f32>,
    page: bool,
    ayahs: Vec<(u32, usize, usize)>,
}

fn abdal(ch: &Chain, s: &str) -> Result<Source> {
    let audio = qv_audio::decode_file_16k(&PathBuf::from(format!("data/eval/abdal/{s}.wav")))?;
    let j: serde_json::Value = serde_json::from_reader(std::fs::File::open(format!("data/eval/abdal/{s}.json"))?)?;
    let mut spans = Vec::new();
    for v in j["verses"].as_array().into_iter().flatten() {
        let key: Vec<u16> = v["key"].as_str().unwrap_or("").split(':').filter_map(|x| x.parse().ok()).collect();
        let ws = v["words"].as_array().into_iter().flatten().collect::<Vec<_>>();
        let (Some(a), Some(b), &[su, ay]) = (ws.first(), ws.last(), key.as_slice()) else { continue };
        let Some(w0) = ch.loc.iter().position(|&l| l == (su, ay, 1)) else { continue };
        spans.push((w0 as u32, a["startTime"].as_f64().unwrap_or(0.0) as f32 / 1000.0, b["endTime"].as_f64().unwrap_or(0.0) as f32 / 1000.0));
    }
    // The JSON's times only bound each ayah's search (its word starts trail the sound by about 0.24 s).
    let n = audio.len() / 640;
    let ayahs = (0..spans.len())
        .map(|i| {
            let (w0, t0, t1) = spans[i];
            let prev = if i > 0 { spans[i - 1].2 } else { 0.0 };
            let next = spans.get(i + 1).map_or(n as f32 * FRAME_SECS, |x| x.1);
            let f0 = ((t0 - 0.6).max(0.5 * (prev + t0)) / FRAME_SECS).max(0.0) as usize;
            let f1 = (((t1 + 1.0).min(0.5 * (t1 + next) + 0.2) / FRAME_SECS) as usize + 1).min(n);
            (w0, f0, f1)
        })
        .collect();
    Ok(Source { name: format!("abdal {s}"), audio, page: false, ayahs })
}

/// A reciter's clean ayahs `ayahs` (consecutive, one surah) strung as one reading.
fn reciter(ch: &Chain, cache: &std::path::Path, folder: &str, ayahs: &[(u16, u16)]) -> Result<Source> {
    let mut audio = Vec::new();
    let mut spans = Vec::new();
    for &(s, a) in ayahs {
        let path = cache.join(folder).join(format!("{s:03}{a:03}.mp3"));
        let x = qv_audio::decode_file_16k(&path)?;
        let w0 = ch.loc.iter().position(|&l| l == (s, a, 1)).context("ayah")? as u32;
        spans.push((w0, audio.len() / 640, (audio.len() + x.len()).div_ceil(640)));
        audio.extend(x);
    }
    let (s, a0, a1) = (ayahs[0].0, ayahs[0].1, ayahs[ayahs.len() - 1].1);
    Ok(Source { name: format!("{folder} {s}:{a0}-{a1}"), audio, page: true, ayahs: spans })
}

/// A letter of the truth: its word, class, where it starts and ends (words), and whether it is a junction ghunnah (the
/// first letter of a word a noon or meem merges into), where the pointer on either side of the boundary is right.
struct Letter {
    word: u32,
    class: u8,
    junction: bool,
    x0: f32,
    x1: f32,
}

/// What is read when, frame by frame, and the events scored.
#[derive(Default)]
struct Truth {
    /// Position (words; NaN: not known or not scored), letter, pause.
    x: Vec<f32>,
    letter: Vec<u32>,
    pause: Vec<bool>,
    letters: Vec<Letter>,
    /// Where each word starts (s), for entries into the next word.
    starts: BTreeMap<u32, f32>,
    /// Spike frame of each aligned position.
    spike: HashMap<usize, usize>,
    /// Restarts in the ayahs a reciter repeats a phrase in: the onset (s) and the word restarted from.
    restarts: Vec<(f32, u32)>,
    ayahs: usize,
    repeated: usize,
}

const NONE: u32 = u32::MAX;

/// Forced alignment of an ayah (positions `from..to`) that may also jump back to the start of a word already read, at a
/// cost of `REPEAT`: the frames its restarts are heard at, with the word restarted from. Empty when read straight on.
fn restarts(ch: &Chain, logp: &[[f32; CLASSES]], from: usize, to: usize) -> Vec<(usize, u32)> {
    const NEG: f32 = -1e30;
    let l = to - from;
    if l == 0 || logp.is_empty() {
        return Vec::new();
    }
    let lse = |a: f32, b: f32| {
        let m = a.max(b);
        if m <= NEG { NEG } else { m + ((a - m).exp() + (b - m).exp()).ln() }
    };
    // A word may be restarted on its first position or its first one past the wasl prefix.
    let target: Vec<bool> = (0..=l).map(|s| s >= 1 && { let j = from + s - 1; ch.word_start[ch.word[j] as usize] as usize == j || (j > 0 && ch.wasl[j - 1] && !ch.wasl[j]) }).collect();
    let mut delta = vec![NEG; l + 1];
    delta[0] = 0.0;
    let mut next = vec![NEG; l + 1];
    let mut back = vec![0u16; logp.len() * (l + 1)];
    let mut suf = vec![(NEG, 0usize); l + 2];
    for (t, row) in logp.iter().enumerate() {
        for s in (0..=l).rev() {
            suf[s] = if delta[s] > suf[s + 1].0 { (delta[s], s) } else { suf[s + 1] };
        }
        for s in 0..=l {
            let (m, stay) = if s == 0 {
                (NEG, row[0])
            } else {
                let j = from + s - 1;
                let mut m = row[ch.unit[j] as usize];
                if ch.alt[j] > 0 {
                    m = lse(m, row[ch.alt[j] as usize]);
                }
                (m, lse(row[0], m))
            };
            let (mut best, mut bp) = (delta[s] + stay, s);
            if s >= 1 && delta[s - 1] + m > best {
                (best, bp) = (delta[s - 1] + m, s - 1);
            }
            if s >= 2 && (s == 2 || ch.opt[from + s - 2]) && delta[s - 2] + m > best {
                (best, bp) = (delta[s - 2] + m, s - 2);
            }
            if target[s] && suf[s + 1].0 + m - REPEAT > best {
                (best, bp) = (suf[s + 1].0 + m - REPEAT, suf[s + 1].1);
            }
            next[s] = best;
            back[t * (l + 1) + s] = bp as u16;
        }
        std::mem::swap(&mut delta, &mut next);
    }
    let mut s = l;
    while s > 1 && ch.opt[from + s - 1] && delta[s - 1] > delta[s] {
        s -= 1;
    }
    let mut path = vec![0usize; logp.len()];
    for t in (0..logp.len()).rev() {
        path[t] = s;
        s = back[t * (l + 1) + s] as usize;
    }
    (1..path.len()).filter(|&t| path[t] < path[t - 1] && path[t] >= 1).map(|t| (t, ch.word[from + path[t] - 1])).collect()
}

fn truth(ch: &Chain, kinds: &[u8], t: &Table, a: &Posteriors, src: &Source) -> Truth {
    let n = a.logp.len();
    let peak: Vec<f32> = a.logp.iter().map(|r| r[1..].iter().map(|v| v.exp()).fold(0.0, f32::max)).collect();
    // The tracker's speech level (frames with a confident phone), and runs of 0.2 s a unit under it with no phone.
    let mut level: Option<f32> = None;
    let mut low = vec![false; n];
    for f in 0..n {
        low[f] = level.is_some_and(|l| a.energy[f] < l - 1.0) && peak[f] <= 0.3;
        if peak[f] > 0.3 {
            level = Some(level.map_or(a.energy[f], |l| l + (a.energy[f] - l) * 0.02));
        }
    }
    let mut quiet = vec![false; n];
    let mut f = 0;
    while f < n {
        let g = (f..n).find(|&g| !low[g]).unwrap_or(n);
        if g - f >= 5 {
            quiet[f..g].fill(true);
        }
        f = g.max(f + 1);
    }
    let mut tr = Truth { x: vec![f32::NAN; n], letter: vec![NONE; n], pause: vec![false; n], ..Default::default() };
    let mut scored: Vec<(usize, usize)> = Vec::new();
    for &(w0, f0, f1) in &src.ayahs {
        let (f1, from, to) = (f1.min(n), ch.word_start[w0 as usize] as usize, word_end(ch, last_word(ch, w0)));
        if f1 <= f0 {
            continue;
        }
        tr.ayahs += 1;
        let rs = restarts(ch, &a.logp[f0..f1], from, to);
        if !rs.is_empty() {
            tr.repeated += 1;
            tr.restarts.extend(rs.iter().map(|&(t, w)| ((f0 + t) as f32 * FRAME_SECS - ONSET, w)));
            continue;
        }
        for sp in align::viterbi(ch, &a.logp[f0..f1], from, to) {
            tr.spike.insert(sp.pos, f0 + sp.start);
        }
        scored.push((from, to));
    }
    // A pause: a gap of 0.4 s between spikes, where the energy is low.
    let mut spikes: Vec<usize> = tr.spike.values().copied().collect();
    spikes.sort_unstable();
    let mut gap = vec![false; n];
    for p in spikes.windows(2).filter(|p| p[1] - p[0] >= 10) {
        gap[p[0] + 1..p[1]].fill(true);
    }
    let pausing: Vec<bool> = (0..n).map(|f| quiet[f] && gap[f]).collect();
    // Letters in time order: (start s, first spike frame, letter).
    let mut timed: Vec<(f32, usize, Letter)> = Vec::new();
    for (from, to) in scored {
        let mut j = from;
        let mut prev: Option<f32> = None;
        while j < to {
            let w = ch.word[j];
            let k = (j..to).take_while(|&k| ch.word[k] == w && ch.letter[k] == ch.letter[j] && ch.wasl[k] == ch.wasl[j]).count();
            let (a0, b0) = (j, j + k);
            j = b0;
            let Some(first) = (a0..b0).filter_map(|p| tr.spike.get(&p).copied()).min() else { continue };
            let last = w == last_word(ch, w);
            let held = |kd: u8| matches!(kd, SHADDAH | GHUNNAH | MUNFASIL | MUTTASIL | LAZIM) || (kd == ARID && last);
            let class = (a0..b0).map(|p| kinds[p]).find(|&kd| held(kd)).unwrap_or(if (a0..b0).any(|p| matches!(kinds[p], NATURAL | ARID)) { NATURAL } else { PLAIN });
            let mut start = first as f32 * FRAME_SECS - ONSET;
            let held_cons = !vowel(ch.unit[a0]) && matches!(kinds[a0], SHADDAH | GHUNNAH);
            if let Some(p) = prev {
                if held_cons {
                    start = start.min(p + HELD_START);
                }
                start = start.max(p + 0.02);
            }
            prev = Some(start);
            let lw = f32::from(ch.word_letters(w).max(1));
            let (x0, x1) = if ch.wasl[a0] { (w as f32, w as f32) } else { (w as f32 + 0.95 * f32::from(ch.letter[a0]) / lw, w as f32 + 0.95 * f32::from(ch.letter[a0] + 1) / lw) };
            let first_letter = !ch.wasl[a0] && (ch.word_start[w as usize] as usize..a0).all(|p| ch.wasl[p]);
            let junction = first_letter && kinds[a0] == GHUNNAH && t.classes[w as usize] & (bit("idgham_wy") | bit("idgham_mn")) != 0;
            if !ch.wasl[a0] {
                tr.starts.entry(w).or_insert(start);
            }
            timed.push((start, first, Letter { word: w, class, junction, x0, x1 }));
        }
    }
    timed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let ends: Vec<f32> = (0..timed.len()).map(|i| timed.get(i + 1).map_or(timed[i].0 + 1.0, |x| x.0)).collect();
    for ((start, first, letter), end) in timed.into_iter().zip(ends) {
        let (f0, f1) = ((start / FRAME_SECS).ceil() as usize, ((end / FRAME_SECS).ceil() as usize).min(n));
        if f1 <= f0 {
            continue;
        }
        // The sound ends where a pause begins after the first spike; the reader then rests at the letter's end.
        let fs = (first + 1).max(f0);
        let mut fe = (fs..f1).find(|&f| pausing[f]).unwrap_or(f1);
        if end - start > 4.0 && fe == f1 {
            fe = (f0 + 38).min(f1);
        }
        let (x0, x1) = (letter.x0, letter.x1);
        let dur = ((fe - f0) as f32 * FRAME_SECS).max(FRAME_SECS);
        let id = tr.letters.len() as u32;
        for f in f0..f1 {
            tr.x[f] = x0 + (x1 - x0) * ((f as f32 * FRAME_SECS - start) / dur).clamp(0.0, 1.0);
            tr.letter[f] = id;
            tr.pause[f] = f >= fe;
        }
        // Sound again for long in the "pause" with no letter aligned to it (a correction): not known.
        if f1 - fe > 12 && (fe..f1).filter(|&f| !quiet[f]).count() > 12 {
            for f in fe..f1 {
                (tr.x[f], tr.letter[f], tr.pause[f]) = (f32::NAN, NONE, false);
            }
        }
        tr.letters.push(letter);
    }
    tr
}

/// A reading's name, truth, and per regime its rows' tallies.
type Scored = (String, Truth, Vec<Vec<Tally>>);

/// A message as a client gets it: when it is shown (s), the audio time it describes, the pointer (none: a plan alone),
/// its plan, the end of its ayah, and its text as `qv listen` sends it.
#[derive(Clone)]
struct Msg {
    at: f64,
    t: f32,
    p: Option<Pointer>,
    letters: u16,
    plan: Option<TrackPlan>,
    end: f32,
    json: String,
}

/// Where today's clients put a pointer: the letter's middle, inside the word.
fn target(word: u32, letter: u16, letters: u16) -> f32 {
    word as f32 + if letters > 0 { ((f32::from(letter) + 0.5) / f32::from(letters)).min(0.95) } else { 0.5 }
}

/// What today's follower reads from a pointer message: when it is shown, the audio time, the state (none: nothing
/// shown), the target, confidence, speed and the ayah's end.
struct Fed {
    at: f64,
    t: f32,
    state: Option<State>,
    target: f32,
    conf: f32,
    speed: f32,
    end: f32,
}

fn shown_state(p: &Pointer) -> Option<State> {
    Some(p.state).filter(|&s| s != State::Searching && p.loc.0 > 0)
}

fn fed(m: &Msg, p: &Pointer) -> Fed {
    Fed { at: m.at, t: m.t, state: shown_state(p), target: target(p.word, p.letter, m.letters), conf: p.confidence, speed: p.speed, end: m.end }
}

/// A message as an older client reads it: a pointer is whatever has a `loc` (quran-eg's link, the extension); the
/// message's own pointer when it has one, else what its text says.
fn old_client(m: &Msg) -> Option<Fed> {
    let v: serde_json::Value = serde_json::from_str(&m.json).ok()?;
    let loc = v.get("loc")?.as_str()?;
    if let Some(p) = &m.p {
        return Some(fed(m, p));
    }
    let num = |k: &str| v.get(k).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
    let state = match v.get("state")?.as_str()? {
        "Locked" => State::Locked,
        "Tentative" => State::Tentative,
        "Drifting" => State::Drifting,
        "Paused" => State::Paused,
        _ => State::Searching,
    };
    let state = Some(state).filter(|&s| s != State::Searching && !loc.starts_with("0:"));
    Some(Fed { at: m.at, t: num("t") as f32, state, target: target(num("word") as u32, num("letter") as u16, num("letters") as u16), conf: num("conf") as f32, speed: num("speed") as f32, end: m.end })
}

fn reading(s: State) -> Option<Reading> {
    match s {
        State::Locked => Some(Reading::Locked),
        State::Tentative => Some(Reading::Tentative),
        State::Drifting => Some(Reading::Drifting),
        State::Paused => Some(Reading::Paused),
        State::Searching => None,
    }
}

/// The tracker at one display lead over a reading: per frame its word (lead 0 only), its messages, one per block of
/// `block` frames (the listener's step: 320 ms, 160 ms at QV_CHUNK=4) at most, as `qv listen` sends them
/// (`plan::Sender`: the place shown changed, or the plan's seq), and whether it makes plans (`qv listen` then also
/// sends the voice level).
type Tracked = (Vec<f32>, Vec<Msg>, bool);

fn track(ch: &Chain, post: &Posteriors, page: Option<&(dyn Fn(usize) -> Option<std::ops::Range<u32>> + Sync)>, lead: f32, block: usize) -> Tracked {
    let mut tracker = Tracker::new(ch.clone(), Options { lead_secs: lead, ..Options::default() });
    let (mut frames, mut msgs) = (Vec::with_capacity(post.logp.len()), Vec::new());
    let (mut last, mut sender): (Option<Pointer>, Sender) = (None, Sender::default());
    for (f, (lp, e)) in post.logp.iter().zip(&post.energy).enumerate() {
        if let Some(r) = page.filter(|_| f % 25 == 0).and_then(|p| p(f)) {
            tracker.set_page(r, true);
        }
        if let Some(p) = tracker.push_frame(lp, *e, post.voice[f]) {
            last = Some(p);
        }
        let cur = tracker.current().filter(|p| p.loc.0 > 0 && p.state != State::Searching);
        frames.push(cur.map_or(f32::NAN, |p| p.word as f32 + ((f32::from(p.letter) + 0.5) / f32::from(ch.word_letters(p.word).max(1))).min(0.95)));
        if f % block == block - 1
            && let Some(out) = sender.block(last.take(), tracker.plan())
        {
            let t = (f + 1) as f32 * FRAME_SECS;
            let json = crate::listen::out_json(&out, t, 0.0, ch);
            let (p, plan) = match out {
                Out::Pointer(p, plan) => (Some(p), plan),
                Out::Replan(pl) => (None, Some(pl)),
            };
            let w = plan.as_ref().map_or_else(|| p.map_or(0, |p| p.word), |pl| pl.ev.0);
            msgs.push(Msg { at: 0.0, t, letters: p.map_or(0, |p| ch.word_letters(p.word)), p, plan, end: last_word(ch, w) as f32 + 0.95, json });
        }
    }
    (frames, msgs, tracker.plans())
}

/// A tracker's plan as a message carries it to a display.
pub(crate) fn motion_plan(p: &TrackPlan) -> qv_motion::Plan {
    qv_motion::Plan { seq: p.seq, age: p.age, ev: p.ev, ev_end: p.ev_end, now: p.now, knots: p.knots.clone(), hold: p.hold }
}

/// The latest pointer's target at each frame.
fn shown(msgs: &[Fed], n: usize) -> Vec<f32> {
    let (mut xs, mut k, mut cur) = (vec![f32::NAN; n], 0, f32::NAN);
    for (f, x) in xs.iter_mut().enumerate() {
        while k < msgs.len() && msgs[k].at <= f as f64 * f64::from(FRAME_SECS) + 1e-9 {
            cur = if msgs[k].state.is_some() { msgs[k].target } else { f32::NAN };
            k += 1;
        }
        *x = cur;
    }
    xs
}

/// Today's follower (`qv-motion`, quran-eg's defaults) over the pointers, ticked at 60 Hz; drawn position per frame.
fn old(msgs: &[Fed], n: usize) -> Vec<f32> {
    let (p, mut fol) = (Params::default(), Follower::default());
    let (mut xs, mut k, mut fi, mut tick) = (vec![f32::NAN; n], 0, 0, 0u64);
    while fi < n {
        let now = tick as f64 / FPS;
        while k < msgs.len() && msgs[k].at <= now {
            let m = &msgs[k];
            k += 1;
            match m.state.and_then(reading) {
                Some(r) => {
                    fol.update(m.target, r, m.conf, m.speed, m.t, now, &p);
                    fol.set_end(Some(m.end));
                }
                None => fol.hide(),
            }
        }
        let x = fol.tick(now, (1.0 / FPS) as f32, &p).map_or(f32::NAN, |(x, _)| x);
        while fi < n && fi as f64 * f64::from(FRAME_SECS) <= now {
            xs[fi] = x;
            fi += 1;
        }
        tick += 1;
    }
    xs
}

/// The plan played plainly (`qv_track::player`) over every message, ticked at 60 Hz; drawn position per frame.
fn player(msgs: &[&Msg], voice: &[f32], n: usize) -> Vec<f32> {
    let mut pl = Player::default();
    let (mut xs, mut k, mut v, mut fi, mut tick) = (vec![f32::NAN; n], 0, 0, 0, 0u64);
    while fi < n {
        let now = tick as f64 / FPS;
        while v < voice.len() && v as f64 * f64::from(FRAME_SECS) + VOICE_LATE <= now {
            pl.voice(voice[v]);
            v += 1;
        }
        while k < msgs.len() && msgs[k].at <= now {
            let m = msgs[k];
            k += 1;
            match (&m.p, &m.plan) {
                (Some(p), plan) => pl.pointer(now, shown_state(p), target(p.word, p.letter, m.letters), plan.as_ref(), m.end),
                (None, Some(plan)) => pl.replan(now, plan, m.end),
                (None, None) => {}
            }
        }
        let x = pl.tick(now, (1.0 / FPS) as f32);
        while fi < n && fi as f64 * f64::from(FRAME_SECS) <= now {
            xs[fi] = x;
            fi += 1;
        }
        tick += 1;
    }
    xs
}

/// The display follower (`qv_motion` with the plans and the voice levels, `Params::from_env`, DESIGN §35) over every
/// message as a client reads them, ticked at 60 Hz: drawn position and opacity per frame. The levels come only from a
/// tracker that makes plans, as `qv listen` sends them.
fn display(msgs: &[&Msg], voice: &[f32], plans: bool, n: usize) -> (Vec<f32>, Vec<f32>) {
    let (p, mut fol) = (Params::from_env(), Follower::default());
    let (mut xs, mut dims) = (vec![f32::NAN; n], vec![1.0; n]);
    let (mut k, mut v, mut fi, mut tick) = (0, 0, 0, 0u64);
    // The last pointer shown (a plan alone carries no state): its reading, confidence and speed.
    let mut shown: Option<(Reading, f32, f32)> = None;
    while fi < n {
        let now = tick as f64 / FPS;
        while plans && v < voice.len() && v as f64 * f64::from(FRAME_SECS) + VOICE_LATE <= now {
            fol.voice((v + 1) as f32 * FRAME_SECS, voice[v] * 4.343, now, &p);
            v += 1;
        }
        while k < msgs.len() && msgs[k].at <= now {
            let m = msgs[k];
            k += 1;
            let plan = m.plan.as_ref().filter(|_| p.plan).map(motion_plan);
            match &m.p {
                Some(ptr) => match shown_state(ptr).and_then(reading) {
                    Some(r) => {
                        match plan.filter(|_| r == Reading::Locked) {
                            Some(pl) => fol.update_plan(&pl, r, ptr.confidence, ptr.speed, m.t, now, &p),
                            None => fol.update(target(ptr.word, ptr.letter, m.letters), r, ptr.confidence, ptr.speed, m.t, now, &p),
                        };
                        fol.set_end(Some(m.end));
                        shown = Some((r, ptr.confidence, ptr.speed));
                    }
                    None => {
                        fol.hide();
                        shown = None;
                    }
                },
                None => {
                    if let (Some(pl), Some((r, conf, speed))) = (plan, shown) {
                        fol.update_plan(&pl, r, conf, speed, m.t, now, &p);
                        fol.set_end(Some(m.end));
                    }
                }
            }
        }
        let x = fol.tick(now, (1.0 / FPS) as f32, &p).map_or(f32::NAN, |(x, _)| x);
        let d = fol.dim(now);
        while fi < n && fi as f64 * f64::from(FRAME_SECS) <= now {
            (xs[fi], dims[fi]) = (x, d);
            fi += 1;
        }
        tick += 1;
    }
    (xs, dims)
}

/// `--dump`: `<stem>.frames` (frame, truth position, its word's location, pause, letter class, each row's position) and
/// `<stem>.msgs` (shown at, block end, state, word, letter, whether it is a pointer (0: a plan alone), then the plan:
/// seq, age, now, the evidenced letter's end, its hold and knots).
fn dump(dir: &std::path::Path, stem: &str, ch: &Chain, tr: &Truth, rows: &[Vec<f32>; ROWS.len()], msgs: &[&Msg]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut out = format!("f\ttruth\tloc\tpause\tclass\t{}\n", ROWS.join("\t"));
    for f in 0..tr.x.len() {
        let (loc, class) = match tr.letter[f] {
            NONE => ("-".to_string(), "-"),
            l => {
                let l = &tr.letters[l as usize];
                let (s, a, w) = ch.loc[l.word as usize];
                (format!("{s}:{a}:{w}"), LETTER_CLASSES[l.class as usize])
            }
        };
        let xs: Vec<String> = rows.iter().map(|r| r.get(f).map_or("nan".into(), |x| format!("{x:.3}"))).collect();
        let _ = writeln!(out, "{f}\t{:.3}\t{loc}\t{}\t{class}\t{}", tr.x[f], u8::from(tr.pause[f]), xs.join("\t"));
    }
    std::fs::write(dir.join(format!("{stem}.frames")), out)?;
    let mut out = String::new();
    for m in msgs {
        let (state, word, letter) = match (&m.p, &m.plan) {
            (Some(p), _) => (format!("{:?}", p.state), p.word, p.letter),
            (None, plan) => ("Replan".to_string(), plan.as_ref().map_or(0, |p| p.ev.0), plan.as_ref().map_or(0, |p| p.ev.1)),
        };
        let _ = write!(out, "{:.3}\t{:.2}\t{state}\t{word}\t{letter}\t{}", m.at, m.t, u8::from(m.p.is_some()));
        if let Some(p) = &m.plan {
            let knots: Vec<String> = p.knots.iter().map(|k| format!("{:.2}:{:+.3}", k.0, k.1)).collect();
            let _ = write!(out, "\t{}\t{:.2}\t{:.3}\t{:.3}\t{:?}\t{}", p.seq, p.age, p.now, p.ev_end, p.hold.map(|h| (format!("{:.2}", h.0), format!("{:.2}", h.1))), knots.join(" "));
        }
        out.push('\n');
    }
    std::fs::write(dir.join(format!("{stem}.msgs")), out)?;
    let restarts: Vec<String> = tr.restarts.iter().map(|&(t, w)| { let (s, a, x) = ch.loc[w as usize]; format!("{t:.2}\t{w}\t{s}:{a}:{x}\n") }).collect();
    std::fs::write(dir.join(format!("{stem}.restarts")), restarts.concat())?;
    Ok(())
}

/// Counts for one row, pooled over readings.
#[derive(Clone, Default)]
struct Tally {
    /// Per category: frames, none shown, a word ahead, two or more, a word behind, two or more, sum of |error|.
    cats: BTreeMap<String, [f64; 7]>,
    /// Entries into the next word (s from the reader's; NaN: not within 3 s), by the class of the word left.
    entries: BTreeMap<&'static str, Vec<f32>>,
    /// Mid-ayah stops of 0.4 s or more: frames of the last 0.48 s of sound in the next word and in all, whether the
    /// final syllable was held 0.6 s or more, the deepest point in the pause past the next word's start.
    stops: Vec<(u32, u32, bool, f32)>,
    /// Mid-ayah pause frames: all, 0.05 word or more into the next word, 0.25 or more.
    pauses: [u64; 3],
    /// Idgham into waw/ya, before word 2's consonant is heard: frames, frames past its first letter.
    junction: [u64; 2],
    /// Restarts: seconds to show the word restarted from or the next (None: not in 5 s), forward motion before the next
    /// message.
    restarts: Vec<(Option<f32>, bool)>,
    /// Steps back of a quarter word or more from one frame to the next (relocations of over 3 words aside), frames, and
    /// moves back of a quarter word to 3 words (a run of frames going back, as a glide does, is one move).
    back: [u64; 3],
    /// The messages (the player's row only): `Stream`'s counts.
    stream: [u64; STREAM.len()],
    /// How calm the pointer is (designer/calm.py's rules, over frames not across a relocation): moves back over 0.15 word,
    /// stalls of 0.12-0.5 s between motion, those inside a held letter, frames; and the sum and count of |acceleration|.
    calm: [u64; 4],
    accel: (f64, u64),
    /// Sounding frames with an opacity, and those below 0.9 (the display row only).
    dim: [u64; 2],
}

/// What the messages carry: pointers shown (not Searching, not a formula): Locked with a plan, Locked without, Tentative,
/// Drifting, Paused; plans alone; every plan, those whose `now` is more than half a word or a word past the evidenced
/// letter's end; the same for plans of a new seq.
const STREAM: [&str; 13] = ["shown", "locked_plan", "locked_noplan", "tentative", "drifting", "paused", "replan", "plans", "plans_far05", "plans_far10", "new", "new_far05", "new_far10"];

fn stream(msgs: &[&Msg]) -> [u64; STREAM.len()] {
    let mut c = [0u64; STREAM.len()];
    let mut seq = None;
    for m in msgs {
        match m.p.as_ref().and_then(shown_state) {
            Some(State::Locked) if m.plan.is_some() => c[1] += 1,
            Some(State::Locked) => c[2] += 1,
            Some(State::Tentative) => c[3] += 1,
            Some(State::Drifting) => c[4] += 1,
            Some(State::Paused) => c[5] += 1,
            _ => {}
        }
        c[0] += u64::from(m.p.as_ref().and_then(shown_state).is_some());
        c[6] += u64::from(m.p.is_none());
        if let Some(p) = &m.plan {
            let (far05, far10) = (u64::from(p.now > p.ev_end + 0.5), u64::from(p.now > p.ev_end + 1.0));
            c[7] += 1;
            c[8] += far05;
            c[9] += far10;
            if Some(p.seq) != seq {
                c[10] += 1;
                c[11] += far05;
                c[12] += far10;
            }
            seq = Some(p.seq);
        }
    }
    c
}

impl Tally {
    fn cat(&mut self, name: &str, d: Option<i64>, err: f32) {
        let c = self.cats.entry(name.to_string()).or_default();
        c[0] += 1.0;
        match d {
            None => c[1] += 1.0,
            Some(d) => {
                c[2] += f64::from(d == 1);
                c[3] += f64::from(d >= 2);
                c[4] += f64::from(d == -1);
                c[5] += f64::from(d <= -2);
                c[6] += f64::from(err);
            }
        }
    }

    fn add(&mut self, o: Tally) {
        for (k, v) in o.cats {
            let c = self.cats.entry(k).or_default();
            for i in 0..7 {
                c[i] += v[i];
            }
        }
        for (k, v) in o.entries {
            self.entries.entry(k).or_default().extend(v);
        }
        self.stops.extend(o.stops);
        for i in 0..3 {
            self.pauses[i] += o.pauses[i];
        }
        for i in 0..2 {
            self.junction[i] += o.junction[i];
        }
        for i in 0..3 {
            self.back[i] += o.back[i];
        }
        for (a, b) in self.stream.iter_mut().zip(o.stream) {
            *a += b;
        }
        for (a, b) in self.calm.iter_mut().zip(o.calm) {
            *a += b;
        }
        (self.accel.0, self.accel.1) = (self.accel.0 + o.accel.0, self.accel.1 + o.accel.1);
        for i in 0..2 {
            self.dim[i] += o.dim[i];
        }
        self.restarts.extend(o.restarts);
    }
}

/// A letter whose sound is held: a ghunnah, a long madd, the 'arid at an ayah's end.
fn held_letter(l: &Letter) -> bool {
    !matches!(l.class, PLAIN | NATURAL | SHADDAH)
}

/// designer/calm.py over one row's positions: moves back over 0.15 word, short stalls (and those inside a held letter),
/// frames, and |acceleration|, over steps not across a relocation (a word or more in one frame).
fn calm(tr: &Truth, xs: &[f32]) -> ([u64; 4], (f64, u64)) {
    let dt = FRAME_SECS;
    let v: Vec<f32> = xs.windows(2).map(|w| (w[1] - w[0]) / dt).collect();
    let good: Vec<bool> = xs.windows(2).map(|w| !w[0].is_nan() && !w[1].is_nan() && (w[1] - w[0]).abs() < 1.0).collect();
    let n = v.len();
    let (mut back, mut stalls, mut held, mut f) = (0, 0, 0, 0);
    while f < n {
        if good[f] && v[f] < -0.05 {
            let (mut g, mut d) = (f, 0.0);
            while g < n && good[g] && v[g] < 0.02 {
                d += v[g] * dt;
                g += 1;
            }
            back += u64::from(d < -0.15);
            f = g;
        } else {
            f += 1;
        }
    }
    f = 1;
    while f + 1 < n {
        if good[f] && v[f].abs() < 0.08 && good[f - 1] && v[f - 1] > 0.4 {
            let mut g = f;
            while g < n && good[g] && v[g].abs() < 0.08 {
                g += 1;
            }
            if (3..=12).contains(&(g - f)) && g < n && good[g] && v[g] > 0.4 {
                stalls += 1;
                held += u64::from(tr.letter.get(f).is_some_and(|&l| l != NONE && !tr.pause[f] && held_letter(&tr.letters[l as usize])));
            }
            f = g;
        } else {
            f += 1;
        }
    }
    let mut accel = (0.0, 0);
    for i in 1..n {
        if good[i] && good[i - 1] {
            accel.0 += f64::from(((v[i] - v[i - 1]) / dt).abs());
            accel.1 += 1;
        }
    }
    ([back, stalls, held, good.iter().filter(|&&g| g).count() as u64], accel)
}

/// Scores one row's drawn positions `xs` (per frame) on a reading; `msgs`: the display times of its messages; `dims`:
/// its opacity per frame, if it dims.
fn score(ch: &Chain, t: &Table, tr: &Truth, xs: &[f32], msgs: &[f64], dims: Option<&[f32]>) -> Tally {
    let mut out = Tally::default();
    let n = xs.len().min(tr.x.len());
    (out.calm, out.accel) = calm(tr, &xs[..n]);
    let floor = |x: f32| (x + 1e-6).floor() as i64;
    let steps: Vec<f32> = xs[..n].windows(2).map(|w| w[1] - w[0]).collect();
    let (mut moves, mut run) = (0, 0.0);
    for &d in steps.iter().chain([0.0].iter()) {
        if d < -1e-4 {
            run -= d;
        } else {
            moves += u64::from((0.25..=3.0).contains(&run));
            run = 0.0;
        }
    }
    out.back = [steps.iter().filter(|&&d| (-3.0..=-0.25).contains(&d)).count() as u64, n as u64, moves];
    for (f, &x) in xs.iter().enumerate().take(n) {
        if tr.x[f].is_nan() || tr.letter[f] == NONE {
            continue;
        }
        let l = &tr.letters[tr.letter[f] as usize];
        let mut d = (!x.is_nan()).then(|| floor(x) - i64::from(l.word));
        // During a junction ghunnah the pointer on either side of the boundary is right.
        if l.junction && d == Some(-1) {
            d = Some(0);
        }
        // A frame far off (a wrong place) counts as two words off: the mean is the pointer's precision, not jumps'.
        let err = (x - tr.x[f]).abs().min(2.0);
        if tr.pause[f] {
            out.cat("pause", d, err);
            if l.word != last_word(ch, l.word) {
                out.pauses[0] += 1;
                out.pauses[1] += u64::from(x - (l.word + 1) as f32 >= 0.05);
                out.pauses[2] += u64::from(x - (l.word + 1) as f32 >= 0.25);
            }
            continue;
        }
        out.cat("sounding", d, err);
        if let Some(dm) = dims {
            out.dim[0] += 1;
            out.dim[1] += u64::from(dm[f] < 0.9);
        }
        out.cat(if held_letter(l) { "held" } else { "flow" }, d, err);
        out.cat(LETTER_CLASSES[l.class as usize], d, err);
        for (b, name) in WORD_CLASSES.iter().enumerate() {
            if t.classes[l.word as usize] & (1 << b) != 0 {
                out.cat(&format!("w:{name}"), d, err);
            }
        }
    }
    // Entries into the next word, against the reader's.
    let frame = |s: f32| ((s / FRAME_SECS).max(0.0) as usize).min(n);
    for (&w, &t1) in &tr.starts {
        let Some(&t2) = tr.starts.get(&(w + 1)) else { continue };
        if ch.verse[w as usize] != ch.verse[w as usize + 1] {
            continue;
        }
        let hit = (frame(t1)..frame(t2 + 3.0)).find(|&f| xs[f] >= (w + 1) as f32 && xs[f] < (w + 4) as f32);
        let e = hit.map_or(f32::NAN, |f| f as f32 * FRAME_SECS - t2);
        let c = t.classes[w as usize];
        out.entries.entry("all").or_default().push(e);
        for name in ["plain", "munfasil", "munfasil_jamaa", "muttasil", "nasal_end", "waqf_mid"] {
            if c & bit(name) != 0 {
                out.entries.entry(name).or_default().push(e);
            }
        }
        if t.classes[w as usize + 1] & (bit("idgham_wy") | bit("idgham_mn")) != 0 {
            out.entries.entry("junction").or_default().push(e);
        }
    }
    // Mid-ayah stops of 0.4 s or more.
    let mut f = 0;
    while f < n {
        let mid = |f: usize| tr.pause[f] && tr.letter[f] != NONE && { let w = tr.letters[tr.letter[f] as usize].word; w != last_word(ch, w) };
        if !mid(f) {
            f += 1;
            continue;
        }
        let w = tr.letters[tr.letter[f] as usize].word;
        let g = (f..n).find(|&g| !mid(g) || tr.letters[tr.letter[g] as usize].word != w).unwrap_or(n);
        if g - f >= 10 {
            let pre: Vec<f32> = xs[f.saturating_sub(12)..f].iter().copied().filter(|x| !x.is_nan()).collect();
            let seg: Vec<f32> = xs[f..g].iter().copied().filter(|x| !x.is_nan()).collect();
            let vowels = (ch.word_start[w as usize] as usize..word_end(ch, w)).filter(|&p| vowel(ch.unit[p])).filter_map(|p| tr.spike.get(&p).copied()).filter(|&s| s < f).max();
            if !pre.is_empty() && !seg.is_empty() {
                let held = vowels.is_some_and(|s| (f - s) as f32 * FRAME_SECS >= 0.6);
                let deep = seg.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) - (w + 1) as f32;
                out.stops.push((pre.iter().filter(|&&x| floor(x) > i64::from(w)).count() as u32, pre.len() as u32, held, deep));
            }
        }
        f = g;
    }
    // Idgham into waw or ya: from word 1's last spike to word 2's first consonant spike.
    for (&w2, _) in tr.starts.iter().filter(|(w, _)| t.classes[**w as usize] & bit("idgham_wy") != 0) {
        let w1 = w2.saturating_sub(1);
        if w1 == w2 || ch.verse[w1 as usize] != ch.verse[w2 as usize] {
            continue;
        }
        let Some(f0) = (ch.word_start[w1 as usize] as usize..word_end(ch, w1)).filter_map(|p| tr.spike.get(&p).copied()).max() else { continue };
        let Some(j1) = (ch.word_start[w2 as usize] as usize..word_end(ch, w2)).find(|&p| !ch.opt[p]) else { continue };
        let Some(&f1) = tr.spike.get(&j1) else { continue };
        if vowel(ch.unit[j1]) || f1 <= f0 || f1 - f0 > 75 || f1 >= n || (f0..f1).any(|f| tr.pause[f]) {
            continue;
        }
        let past = w2 as f32 + 0.95 / f32::from(ch.word_letters(w2).max(1)) + 0.02;
        for &x in xs[f0..=f1].iter().filter(|x| !x.is_nan()) {
            out.junction[0] += 1;
            out.junction[1] += u64::from(x > past);
        }
    }
    // Restarts: how soon the restart word is shown, and whether the pointer moved on before the next message.
    for &(onset, w) in &tr.restarts {
        let f0 = frame(onset);
        // The word restarted from or the next (the reader reads on from it; the alignment's restart may land a word early).
        let shown = (f0..frame(onset + 5.0)).find(|&f| (0..=1).contains(&(floor(xs[f]) - i64::from(w)))).map(|f| f as f32 * FRAME_SECS - onset);
        let next = msgs.iter().find(|&&at| at >= f64::from(onset)).map_or(n, |&at| frame(at as f32));
        let x0 = xs.get(f0).copied().unwrap_or(f32::NAN);
        let moved = (f0..next.min(n)).any(|f| xs[f] > x0 + 0.02);
        out.restarts.push((shown, moved));
    }
    out
}

/// The numbers reported for one row.
fn metrics(t: &Tally) -> Vec<(String, f64)> {
    let mut m = Vec::new();
    for (name, c) in &t.cats {
        let pct = |x: f64| 100.0 * x / c[0].max(1.0);
        m.push((format!("{name}.n"), c[0]));
        m.push((format!("{name}.none"), pct(c[1])));
        m.push((format!("{name}.a1"), pct(c[2])));
        m.push((format!("{name}.a2"), pct(c[3])));
        m.push((format!("{name}.ahead"), pct(c[2] + c[3])));
        m.push((format!("{name}.b1"), pct(c[4])));
        m.push((format!("{name}.b2"), pct(c[5])));
        m.push((format!("{name}.behind"), pct(c[4] + c[5])));
        m.push((format!("{name}.err"), c[6] / (c[0] - c[1]).max(1.0)));
    }
    for (name, v) in &t.entries {
        let mut e: Vec<f32> = v.iter().copied().filter(|x| !x.is_nan()).collect();
        e.sort_by(f32::total_cmp);
        let q = |p: f32| e.get(((e.len() as f32 - 1.0) * p).round() as usize).map_or(f64::NAN, |&x| f64::from(x));
        m.push((format!("entry.{name}.n"), v.len() as f64));
        m.push((format!("entry.{name}.median"), q(0.5)));
        m.push((format!("entry.{name}.p10"), q(0.1)));
        m.push((format!("entry.{name}.p90"), q(0.9)));
        m.push((format!("entry.{name}.early"), 100.0 * e.iter().filter(|&&x| x < -0.3).count() as f64 / e.len().max(1) as f64));
        m.push((format!("entry.{name}.late"), 100.0 * e.iter().filter(|&&x| x > 0.3).count() as f64 / e.len().max(1) as f64));
    }
    let share = |held: Option<bool>| {
        let s: Vec<_> = t.stops.iter().filter(|s| held.is_none_or(|h| s.2 == h)).collect();
        (s.len() as f64, 100.0 * s.iter().map(|s| f64::from(s.0)).sum::<f64>() / s.iter().map(|s| f64::from(s.1)).sum::<f64>().max(1.0))
    };
    let (n_all, all) = share(None);
    let (n_held, held) = share(Some(true));
    let mut deep: Vec<f32> = t.stops.iter().map(|s| s.3).collect();
    deep.sort_by(f32::total_cmp);
    m.push(("stops.n".into(), n_all));
    m.push(("stops.pre_next".into(), all));
    m.push(("stops.held.n".into(), n_held));
    m.push(("stops.held.pre_next".into(), held));
    m.push(("stops.deep_p90".into(), deep.get(((deep.len() as f32 - 1.0) * 0.9).round() as usize).map_or(f64::NAN, |&x| f64::from(x))));
    m.push(("pauses.n".into(), t.pauses[0] as f64));
    m.push(("pauses.next05".into(), 100.0 * t.pauses[1] as f64 / t.pauses[0].max(1) as f64));
    m.push(("pauses.next25".into(), 100.0 * t.pauses[2] as f64 / t.pauses[0].max(1) as f64));
    m.push(("junction.n".into(), t.junction[0] as f64));
    m.push(("junction.past".into(), 100.0 * t.junction[1] as f64 / t.junction[0].max(1) as f64));
    // A restart word never shown counts as 5 s, so that rows which miss more do not look faster.
    let show: Vec<f32> = t.restarts.iter().map(|r| r.0.unwrap_or(5.0)).collect();
    m.push(("restarts.n".into(), t.restarts.len() as f64));
    m.push(("restarts.mean".into(), f64::from(show.iter().sum::<f32>()) / show.len().max(1) as f64));
    m.push(("restarts.missed".into(), t.restarts.iter().filter(|r| r.0.is_none()).count() as f64));
    m.push(("restarts.moved".into(), t.restarts.iter().filter(|r| r.1).count() as f64));
    let minutes = (t.back[1] as f64 * f64::from(FRAME_SECS) / 60.0).max(1e-9);
    m.push(("back.per_min".into(), t.back[0] as f64 / minutes));
    m.push(("back.moves_per_min".into(), t.back[2] as f64 / minutes));
    let calm_min = (t.calm[3] as f64 * f64::from(FRAME_SECS) / 60.0).max(1e-9);
    m.push(("calm.back015_per_min".into(), t.calm[0] as f64 / calm_min));
    m.push(("calm.stalls_per_min".into(), t.calm[1] as f64 / calm_min));
    m.push(("calm.held_stalls_per_min".into(), t.calm[2] as f64 / calm_min));
    m.push(("calm.accel".into(), t.accel.0 / t.accel.1.max(1) as f64));
    if t.dim[0] > 0 {
        m.push(("dim.low".into(), 100.0 * t.dim[1] as f64 / t.dim[0] as f64));
    }
    if t.stream[0] + t.stream[6] > 0 {
        let c = |name: &str| t.stream[STREAM.iter().position(|&x| x == name).unwrap()] as f64;
        for name in STREAM {
            m.push((format!("msgs.{name}"), c(name)));
        }
        m.push(("msgs.planless".into(), 100.0 * (c("locked_noplan") + c("tentative") + c("drifting")) / c("shown").max(1.0)));
        m.push(("plans.far05".into(), 100.0 * c("plans_far05") / c("plans").max(1.0)));
        m.push(("plans.far10".into(), 100.0 * c("plans_far10") / c("plans").max(1.0)));
        m.push(("plans.new_far05".into(), 100.0 * c("new_far05") / c("new").max(1.0)));
        m.push(("plans.new_far10".into(), 100.0 * c("new_far10") / c("new").max(1.0)));
    }
    m
}

const ROWS: [&str; 8] = ["tracker", "msg0", "msg", "old", "old-live", "old-all", "player", "display"];
/// The rows that play plans: the player (whose row carries the message counts) and the display follower.
const PLAYER: usize = 6;
const DISPLAY: usize = 7;

pub fn run(a: HoldArgs) -> Result<()> {
    let r = Reference::load(&a.reference)?;
    let ch = Chain::new(&r);
    let t = table(&a.classes, &ch)?;
    let kinds = position_kinds(&ch, &r, &t)?;
    let aligner = Listener::load_burn(&a.aligner, None)?;
    let listener = Listener::load(&a.run, None)?;
    let mut sources = Vec::new();
    for s in &a.abdal {
        sources.push(abdal(&ch, s)?);
    }
    // The drift bench's ayahs, in runs of consecutive ayahs, read by each of its reciters.
    let mut runs: Vec<Vec<(u16, u16)>> = Vec::new();
    for (s, ay) in crate::drift::ayahs() {
        match runs.last_mut() {
            Some(run) if run.last().is_some_and(|&(ls, la)| ls == s && la + 1 == ay) => run.push((s, ay)),
            _ => runs.push(vec![(s, ay)]),
        }
    }
    for folder in a.folders.iter().filter(|f| !f.is_empty()) {
        for run in &runs {
            sources.push(reciter(&ch, &a.cache, folder, run)?);
        }
    }
    let regimes = a.leads.clone();
    // Each reading: its truth, and per regime the rows' tallies.
    let results: Vec<Result<Scored>> = sources
        .par_iter()
        .map(|src| {
            let post = listener.run(&listener.fbank(&src.audio));
            let tr = truth(&ch, &kinds, &t, &aligner.run_block(&aligner.fbank(&src.audio)), src);
            let n = post.logp.len();
            // The page bench-drift sends: the reader's ayah, 5 before and 10 after.
            let x = &tr.x;
            let page = |f: usize| {
                let w = x[..(f + 1).min(x.len())].iter().rev().chain(x.iter()).find(|v| !v.is_nan()).map(|&v| v as u32)?;
                let v = ch.verse[w as usize] as usize;
                Some(ch.verse_first_word[v.saturating_sub(5)]..ch.verse_first_word.get(v + 10).copied().unwrap_or(ch.words() as u32))
            };
            let page: Option<&(dyn Fn(usize) -> Option<std::ops::Range<u32>> + Sync)> = if src.page { Some(&page) } else { None };
            let runs: Vec<Tracked> = std::iter::once(0.0).chain(regimes.iter().copied()).collect::<Vec<f32>>().par_iter().map(|&lead| track(&ch, &post, page, lead, listener.chunk)).collect();
            let (frames, msgs0, _) = &runs[0];
            // The tracker's word at a frame is what it had decided by that frame's start.
            let tracked: Vec<f32> = std::iter::once(f32::NAN).chain(frames[..n.saturating_sub(1)].iter().copied()).collect();
            let mut per = Vec::new();
            for (i, &lead) in regimes.iter().enumerate() {
                let delay = f64::from(a.delays.get(i).copied().unwrap_or(lead - SPIKE));
                let at = |m: &Msg| Msg { at: f64::from(m.t) + delay, ..m.clone() };
                let zero: Vec<Msg> = msgs0.iter().map(at).collect();
                let led: Vec<Msg> = runs[i + 1].1.iter().map(at).collect();
                let pointers = |ms: &[Msg]| ms.iter().filter_map(|m| Some(fed(m, m.p.as_ref()?))).collect::<Vec<Fed>>();
                let (legacy0, legacy, read_old) = (pointers(&zero), pointers(&led), led.iter().filter_map(old_client).collect::<Vec<Fed>>());
                let all: Vec<&Msg> = led.iter().collect();
                let times = |ms: &[Fed]| ms.iter().map(|m| m.at).collect::<Vec<f64>>();
                let (shown_display, dims) = display(&all, &post.voice, runs[i + 1].2, n);
                let rows = [
                    (tracked.clone(), times(&legacy0)),
                    (shown(&legacy0, n), times(&legacy0)),
                    (shown(&legacy, n), times(&legacy)),
                    (old(&legacy0, n), times(&legacy0)),
                    (old(&legacy, n), times(&legacy)),
                    (old(&read_old, n), times(&read_old)),
                    (player(&all, &post.voice, n), all.iter().map(|m| m.at).collect()),
                    (shown_display, all.iter().map(|m| m.at).collect()),
                ];
                let mut tallies: Vec<Tally> = rows.iter().enumerate().map(|(k, (xs, ts))| score(&ch, &t, &tr, xs, ts, (k == DISPLAY).then_some(&dims[..]))).collect();
                tallies[PLAYER].stream = stream(&all);
                per.push(tallies);
                if let Some(d) = &a.dump {
                    dump(d, &format!("{}-{lead}", src.name.replace([' ', ':'], "_")), &ch, &tr, &rows.map(|r| r.0), &all)?;
                }
            }
            Ok((src.name.clone(), tr, per))
        })
        .collect();
    let mut sets: BTreeMap<&str, Vec<Vec<Tally>>> = BTreeMap::new();
    for res in results {
        let (name, tr, per) = res?;
        println!("{name}: {} ayahs, {} with a repeat ({} restarts), {} letters", tr.ayahs, tr.repeated, tr.restarts.len(), tr.letters.len());
        let set = if name.starts_with("abdal") { "abdal" } else { "reciters" };
        for key in [set, "all"] {
            let acc = sets.entry(key).or_insert_with(|| regimes.iter().map(|_| ROWS.iter().map(|_| Tally::default()).collect()).collect());
            for (ri, rows) in per.iter().enumerate() {
                for (k, tally) in rows.iter().enumerate() {
                    acc[ri][k].add(tally.clone());
                }
            }
        }
    }
    let mut tsv = String::new();
    for (set, per) in &sets {
        for (ri, rows) in per.iter().enumerate() {
            let lead = regimes[ri];
            let ms: Vec<Vec<(String, f64)>> = rows.iter().map(metrics).collect();
            for (k, m) in ms.iter().enumerate() {
                for (name, v) in m {
                    let _ = writeln!(tsv, "{set}\t{lead}\t{}\t{name}\t{v:.4}", ROWS[k]);
                }
            }
            println!("\n{set}, lead {lead} s");
            println!(
                "{:<9} {:>27} | {:>17} | {:>23} | {:>11} | {:>21} | {:>17} | {:>11} | {:>11} | {:>17}",
                "", "sounding a1/a2/b1/b2 err", "flow ahead/behind", "held/munf/mutt/ghun ahd", "entry med", "early munf/nasal/junc", "stops pre/held/p90", "pause .05/.25", "back/min steps moves", "calm back stall acc"
            );
            for (k, m) in ms.iter().enumerate() {
                let g = |key: &str| m.iter().find(|(n, _)| n == key).map_or(f64::NAN, |x| x.1);
                println!(
                    "{:<9} {:5.1} {:4.1} {:5.1} {:4.1} {:5.2} | {:7.1} {:7.1} | {:5.1} {:5.1} {:5.1} {:5.1} | {:+5.2} {:+5.2} | {:6.1} {:6.1} {:6.1} | {:5.1} {:5.1} {:+5.2} | {:5.1} {:5.1} | {:5.2} {:5.2} | {:5.2} {:5.2} {:5.2}",
                    ROWS[k],
                    g("sounding.a1"),
                    g("sounding.a2"),
                    g("sounding.b1"),
                    g("sounding.b2"),
                    g("sounding.err"),
                    g("flow.ahead"),
                    g("flow.behind"),
                    g("held.ahead"),
                    g("munfasil.ahead"),
                    g("muttasil.ahead"),
                    g("ghunnah.ahead"),
                    g("entry.all.median"),
                    g("entry.munfasil.median"),
                    g("entry.munfasil.early"),
                    g("entry.nasal_end.early"),
                    g("entry.junction.early"),
                    g("stops.pre_next"),
                    g("stops.held.pre_next"),
                    g("stops.deep_p90"),
                    g("pauses.next05"),
                    g("pauses.next25"),
                    g("back.per_min"),
                    g("back.moves_per_min"),
                    g("calm.back015_per_min"),
                    g("calm.stalls_per_min"),
                    g("calm.accel"),
                );
            }
            let m = &ms[PLAYER];
            let g = |key: &str| m.iter().find(|(n, _)| n == key).map_or(f64::NAN, |x| x.1);
            println!(
                "messages: {:.0} shown, Locked {:.0} with a plan / {:.0} without, Tentative {:.0}, Drifting {:.0}, Paused {:.0}; {:.0} plans alone; plan-less {:.1}%; now over half a word past the evidence {:.1}% of plans ({:.1}% of new seqs), a word {:.2}% ({:.2}%)",
                g("msgs.shown"),
                g("msgs.locked_plan"),
                g("msgs.locked_noplan"),
                g("msgs.tentative"),
                g("msgs.drifting"),
                g("msgs.paused"),
                g("msgs.replan"),
                g("msgs.planless"),
                g("plans.far05"),
                g("plans.new_far05"),
                g("plans.far10"),
                g("plans.new_far10"),
            );
        }
    }
    if let Some(p) = &a.tsv {
        std::fs::write(p, tsv)?;
    }
    Ok(())
}
