//! `qv replay-log <listen.log>...` (DESIGN §35): a saved session's messages (`qv listen`'s stdout) through today's follower
//! and the display follower (`qv_motion` with plans, the voice and its rules for the messages without a plan,
//! `Params::from_env`), shown as a client shows them (a block's end plus its latency and the capture), ticked at 60 Hz.
//! Counted a minute of time shown: the messages' forward excursions (the critique's count: a pointer 2 to 6 words ahead of
//! the one before, back within a word of it within two blocks), how many of them each follower draws (its word two or
//! more ahead of where the excursion left, from its first message to 1.5 s after its last, today's follower waiting 1.5
//! s out there) and the seconds it is out; the drawn excursions of any cause (the drawn word two or more ahead, back
//! within a word within 3 s), flips (a drawn word change undone within a second) and moves back over 0.15 word
//! (designer/calm.py's rule). A log of a listener that sent no plans is read as one that does would have sent its other
//! messages.
use anyhow::Result;
use qv_motion::{Follower, Params, Plan, Reading};
use qv_track::Chain;
use std::path::PathBuf;

/// The capture's latency (s), which a message's `lat` leaves out; a frame's voice level reaches the display this late.
const CAPTURE: f64 = 0.03;
const VOICE_LATE: f64 = 0.06;
const FPS: f64 = 60.0;
const FRAME: f64 = 0.04;
/// Frames a flip must be undone within (1 s), and an excursion (3 s).
const UNDONE: usize = 25;
const BACK_FROM: usize = 75;
/// A message excursion is back within two blocks (s), and is drawn until 1.5 s after (frames).
const TWO_BLOCKS: f64 = 0.64;
const OUT_AFTER: usize = 38;

#[derive(clap::Args, Clone)]
pub struct ReplayLogArgs {
    pub logs: Vec<PathBuf>,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
}

/// A logged message: when the client shows it, and what it says.
enum Logged {
    Pointer { at: f64, t: f32, word: u32, target: f32, reading: Option<Reading>, conf: f32, speed: f32, plan: Option<Plan> },
    Replan { at: f64, t: f32, plan: Plan },
    Voice { at: f64, t: f32, db: f32 },
}

impl Logged {
    fn at(&self) -> f64 {
        match self {
            Logged::Pointer { at, .. } | Logged::Replan { at, .. } | Logged::Voice { at, .. } => *at,
        }
    }
}

fn plan(v: &serde_json::Value) -> Option<Plan> {
    let pair = |k: &str| v.get(k)?.as_array().and_then(|a| Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?)));
    let (w, l) = pair("ev")?;
    let num = |k: &str| v.get(k).and_then(serde_json::Value::as_f64);
    let knots = v.get("plan")?.as_array()?.iter().filter_map(|k| Some((k.get(0)?.as_f64()? as f32, k.get(1)?.as_f64()? as f32))).collect();
    let now = num("now")? as f32;
    Some(Plan {
        seq: num("seq")? as u32,
        age: num("age")? as f32,
        ev: (w as u32, l as u16),
        // Older plans did not say where the evidenced letter ends: no further than where the reader is.
        ev_end: num("ev_end").map_or(now, |e| e as f32),
        now,
        knots,
        hold: pair("hold").map(|(a, b)| (a as f32, b as f32)),
    })
}

/// The log's runs of messages (a new run where the audio time goes back: another session).
fn read(path: &PathBuf) -> Result<Vec<Vec<Logged>>> {
    let (mut runs, mut lat, mut last_t): (Vec<Vec<Logged>>, f64, f32) = (vec![Vec::new()], 0.08, f32::INFINITY);
    for line in std::fs::read_to_string(path)?.lines().filter(|l| l.starts_with('{')) {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        let num = |v: &serde_json::Value, k: &str| v.get(k).and_then(serde_json::Value::as_f64);
        let msg = if let Some(r) = v.get("replan") {
            let Some(p) = plan(r) else { continue };
            let t = num(r, "t").unwrap_or(0.0);
            Logged::Replan { at: t + lat + CAPTURE, t: t as f32, plan: p }
        } else if let Some(x) = v.get("voice") {
            let (Some(t), Some(db)) = (num(x, "t"), num(x, "db")) else { continue };
            Logged::Voice { at: t + VOICE_LATE, t: t as f32, db: db as f32 }
        } else if let (Some(loc), Some(t), Some(word)) = (v.get("loc").and_then(|l| l.as_str()), num(&v, "t"), num(&v, "word")) {
            lat = num(&v, "lat").unwrap_or(lat);
            if (t as f32) < last_t - 1.0 && runs.last().is_some_and(|r| !r.is_empty()) {
                runs.push(Vec::new());
            }
            last_t = t as f32;
            let (letter, letters) = (num(&v, "letter").unwrap_or(0.0) as f32, num(&v, "letters").unwrap_or(0.0) as f32);
            let frac = if letters > 0.0 { ((letter + 0.5) / letters).min(0.95) } else { 0.5 };
            let reading = match v.get("state").and_then(|s| s.as_str()) {
                Some("Locked") => Some(Reading::Locked),
                Some("Tentative") => Some(Reading::Tentative),
                Some("Drifting") => Some(Reading::Drifting),
                Some("Paused") => Some(Reading::Paused),
                _ => None,
            }
            .filter(|_| !loc.starts_with("0:"));
            let (conf, speed) = (num(&v, "conf").unwrap_or(0.0) as f32, num(&v, "speed").unwrap_or(0.0) as f32);
            Logged::Pointer { at: t + lat + CAPTURE, t: t as f32, word: word as u32, target: word as f32 + frac, reading, conf, speed, plan: plan(&v) }
        } else {
            continue;
        };
        runs.last_mut().unwrap().push(msg);
    }
    for r in &mut runs {
        r.sort_by(|a, b| a.at().total_cmp(&b.at()));
    }
    runs.retain(|r| !r.is_empty());
    Ok(runs)
}

/// One follower over a run's messages: the drawn position every 40 ms from the first message (NaN: none).
fn play(ch: &Chain, msgs: &[Logged], new: bool) -> Vec<f32> {
    let p = if new { Params::from_env() } else { Params::default() };
    let mut f = Follower::default();
    if new {
        f.expect_plans();
    }
    let end = |w: u32| {
        let v = ch.verse[w as usize] as usize;
        let last = ch.verse_first_word.get(v + 1).map_or(ch.words() as u32, |&w| w) - 1;
        last as f32 + 0.95
    };
    let (t0, t1) = (msgs[0].at(), msgs[msgs.len() - 1].at() + 2.0);
    let (mut xs, mut k, mut tick, mut shown) = (Vec::new(), 0, 0u64, None);
    loop {
        let now = t0 + tick as f64 / FPS;
        if now > t1 {
            return xs;
        }
        while k < msgs.len() && msgs[k].at() <= now {
            match &msgs[k] {
                Logged::Pointer { t, word, target, reading, conf, speed, plan, .. } => match reading {
                    Some(r) => {
                        match plan.as_ref().filter(|_| new && p.plan && *r == Reading::Locked) {
                            Some(pl) => f.update_plan(pl, *r, *conf, *speed, *t, now, &p),
                            None => f.update(*target, *r, *conf, *speed, *t, now, &p),
                        };
                        f.set_end(Some(end(*word)));
                        shown = Some((*r, *conf, *speed));
                    }
                    None => {
                        f.hide();
                        shown = None;
                    }
                },
                Logged::Replan { t, plan, .. } => {
                    if let Some((r, conf, speed)) = shown.filter(|_| new && p.plan) {
                        f.update_plan(plan, r, conf, speed, *t, now, &p);
                        f.set_end(Some(end(plan.ev.0)));
                    }
                }
                Logged::Voice { t, db, .. } => {
                    if new {
                        f.voice(*t, *db, now, &p);
                    }
                }
            }
            k += 1;
        }
        let x = f.tick(now, (1.0 / FPS) as f32, &p).map_or(f32::NAN, |s| s.0);
        let frame = ((now - t0) / FRAME) as usize;
        if frame >= xs.len() {
            xs.push(x);
        }
        tick += 1;
    }
}

/// The messages' forward excursions (the critique's count): the frames of a pointer 2 to 6 words ahead of the one before
/// and of the first one back within a word of it within two blocks, and the word left.
fn excursions(msgs: &[Logged]) -> Vec<(usize, usize, i64)> {
    let t0 = msgs[0].at();
    let shown: Vec<(f64, i64)> = msgs.iter().filter_map(|m| match m {
        Logged::Pointer { at, word, reading: Some(_), .. } => Some((*at, i64::from(*word))),
        _ => None,
    }).collect();
    let frame = |at: f64| ((at - t0) / FRAME) as usize;
    let mut out = Vec::new();
    for i in 1..shown.len() {
        let (w0, (at, w)) = (shown[i - 1].1, shown[i]);
        if !(2..=6).contains(&(w - w0)) || out.last().is_some_and(|&(_, back, _)| frame(at) <= back) {
            continue;
        }
        if let Some(&(back, _)) = shown[i + 1..].iter().take_while(|m| m.0 - at <= TWO_BLOCKS + 1e-6).find(|m| m.1 <= w0 + 1) {
            out.push((frame(at), frame(back), w0));
        }
    }
    out
}

/// Minutes shown; the messages' excursions, how many were drawn and the minutes out; drawn excursions of any cause and
/// their minutes out; flips and moves back over 0.15 word.
type Counts = (f64, u32, u32, f64, u32, f64, u32, u32);

fn count(xs: &[f32], trips: &[(usize, usize, i64)]) -> Counts {
    let shown = xs.iter().filter(|x| !x.is_nan()).count();
    let word: Vec<Option<i64>> = xs.iter().map(|&x| (!x.is_nan()).then(|| (x + 1e-6).floor() as i64)).collect();
    let (mut any, mut any_out) = (0, 0);
    let mut f = 1;
    while f < word.len() {
        if let (Some(w0), Some(w1)) = (word[f - 1], word[f])
            && w1 > w0
        {
            let ahead = (f..(f + BACK_FROM).min(word.len())).take_while(|&g| word[g].is_some());
            let far = ahead.clone().find(|&g| word[g].unwrap() >= w0 + 2);
            if let Some(far) = far
                && let Some(back) = ahead.filter(|&g| g > far).find(|&g| word[g].unwrap() <= w0 + 1)
            {
                any += 1;
                any_out += back - far;
                f = back + 1;
                continue;
            }
        }
        f += 1;
    }
    let changes: Vec<(usize, i64)> = (1..word.len()).filter_map(|f| Some((f, (word[f]? - word[f - 1]?).signum()))).filter(|c| c.1 != 0).collect();
    let (mut flips, mut i) = (0, 0);
    while i + 1 < changes.len() {
        if changes[i].1 != changes[i + 1].1 && changes[i + 1].0 - changes[i].0 <= UNDONE {
            flips += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    // Moves back over 0.15 word: runs of backward motion, over steps not across a relocation.
    let v: Vec<Option<f32>> = xs.windows(2).map(|w| (!w[0].is_nan() && !w[1].is_nan() && (w[1] - w[0]).abs() < 1.0).then(|| (w[1] - w[0]) / FRAME as f32)).collect();
    let (mut back, mut f) = (0, 0);
    while f < v.len() {
        if v[f].is_some_and(|s| s < -0.05) {
            let (mut g, mut d) = (f, 0.0);
            while let Some(s) = v.get(g).copied().flatten().filter(|&s| s < 0.02) {
                d += s * FRAME as f32;
                g += 1;
            }
            back += u32::from(d < -0.15);
            f = g;
        } else {
            f += 1;
        }
    }
    let (mut drawn, mut away) = (0, 0);
    for &(a, b, w0) in trips {
        let n = word[a.min(word.len())..(b + OUT_AFTER).min(word.len())].iter().filter(|w| w.is_some_and(|w| w >= w0 + 2)).count();
        drawn += u32::from(n > 0);
        away += n;
    }
    let min = |frames: usize| frames as f64 * FRAME / 60.0;
    (min(shown), trips.len() as u32, drawn, min(away), any, min(any_out), flips, back)
}

pub fn run(a: ReplayLogArgs) -> Result<()> {
    let ch = Chain::new(&qv_text::reference::Reference::load(&a.reference)?);
    let mut total = [(0.0, 0, 0, 0.0, 0, 0.0, 0, 0); 2];
    let rate = |c: &Counts| {
        let m = c.0.max(1e-9);
        let per = |n: u32| f64::from(n) / m;
        format!(
            "{:5.1} min shown: message excursions {:4.2}/min, drawn {:4.2}/min ({:4.1} s out a minute, {:4.2} s each); drawn of any cause {:4.2}/min ({:4.1} s out a minute); flips {:4.2}/min, moves back {:4.2}/min",
            c.0,
            per(c.1),
            per(c.2),
            60.0 * c.3 / m,
            60.0 * c.3 / f64::from(c.2.max(1)),
            per(c.4),
            60.0 * c.5 / m,
            per(c.6),
            per(c.7)
        )
    };
    for path in &a.logs {
        for (i, msgs) in read(path)?.iter().enumerate() {
            let trips = excursions(msgs);
            let cells = [false, true].map(|new| count(&play(&ch, msgs, new), &trips));
            let plans = msgs.iter().any(|m| matches!(m, Logged::Pointer { plan: Some(_), .. } | Logged::Replan { .. }));
            println!("{} run {}: {} messages{}", path.display(), i + 1, msgs.len(), if plans { ", with plans" } else { ", no plans" });
            for (k, who) in ["today  ", "display"].iter().enumerate() {
                println!("  {who} {}", rate(&cells[k]));
                let (t, c) = (&mut total[k], &cells[k]);
                (t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7) = (t.0 + c.0, t.1 + c.1, t.2 + c.2, t.3 + c.3, t.4 + c.4, t.5 + c.5, t.6 + c.6, t.7 + c.7);
            }
        }
    }
    println!("all");
    for (k, who) in ["today  ", "display"].iter().enumerate() {
        println!("  {who} {}", rate(&total[k]));
    }
    Ok(())
}
