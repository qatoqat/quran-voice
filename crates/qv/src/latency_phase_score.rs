//! Reading-phase scores of one replay (latency_phase_tl's timeline). Start: a session's first speech until 5 s after
//! its first truth word, the same frames for every arm; its lock is the first correct Locked recitation place (no
//! formula) and its wrong locks stay out of the reading columns. Reading: from there to the session's last speech,
//! scored against latency_prec's restart-aware window; an episode belongs to the phase it began in. Pauses (0.5–2 s)
//! in reading, the silences after a session (stopped, the recording's last one also alone), and every resume after
//! >= 0.5 s (continuation), whose truth is the words read after the silence.
use crate::latency_phase_tl::{G, LONG, PAUSE, layout, on, resume_at, shown, since, since_from};
use crate::latency_prec::{Span, off_restart};
use qv_track::{Pointer, State};

/// Start phase after the first truth word, the window a resume's continuation is looked for in, and a pause's relock window (frames).
const CAP: usize = 500;
const CONT: usize = 100;
const RELOCK: usize = 200;
/// A frame (s).
const S: f64 = 0.01;
/// latency_prec's far wrong: more than this many words off.
const FAR: u32 = 5;

/// Sums over a recording (seconds, counts) and latencies (ms; a miss at its window).
#[derive(Clone, Default, Debug)]
pub struct ReadM {
    pub starts: f64,
    pub start_secs: f64,
    pub start_wrong: f64,
    pub never: f64,
    pub start_lock: Vec<f64>,
    pub read_secs: f64,
    pub wrong: f64,
    pub far: f64,
    pub right: f64,
    pub locked: f64,
    pub unlocked: f64,
    pub churn: f64,
    pub flips: f64,
    pub backs: f64,
    pub pauses: f64,
    pub pause_secs: f64,
    pub pause_moves: f64,
    pub resume_ok: f64,
    pub relock: Vec<f64>,
    pub stop_secs: f64,
    pub stop_moves: f64,
    pub end_secs: f64,
    pub end_moves: f64,
    pub conts: f64,
    pub cont_ok: f64,
    pub cont_wrong: f64,
    pub cont_lock: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Ph {
    Idle,
    Start,
    Read,
    Stop,
    End,
}

/// Scores events (s, place shown) over `n` frames with speech `runs`; `formula`: a place that is never wrong.
pub fn score(ev: &[(f32, Pointer)], truth: &[Span], runs: &[(usize, usize)], n: usize, formula: impl Fn(&Pointer) -> bool) -> ReadM {
    let (sessions, gaps) = layout(runs, n);
    let shown = shown(ev, n);
    let t = |i: usize| i as f32 * G;
    let locked = |i: usize| shown[i].filter(|p| p.state == State::Locked);
    let right = |(from, at): (f32, usize), i: usize, p: &Pointer| since(truth, from, t(at), t(i)).is_some_and(|w| on(w, p.word));
    let fresh = |from: (f32, usize), i: usize, p: &Pointer| formula(p) || right(from, i, p);
    let off = |i: usize, p: &Pointer| if formula(p) { 0 } else { off_restart(truth, t(i), p.word) };
    let first_ok = |from: (f32, usize), w: usize| (from.1..(from.1 + w).min(n)).find(|&g| locked(g).is_some_and(|p| fresh(from, g, &p)));
    let ms = |g: Option<usize>, r: usize, w: usize| g.map_or(w, |g| g.saturating_sub(r)) as f64 * 1000.0 * S;
    let mut m = ReadM::default();
    let mut ph = vec![Ph::Idle; n];
    let mut pause = vec![false; n];
    for s in &sessions {
        let from = (s.from, s.at);
        let w0 = ((resume_at(truth, s.from, t(s.at)) / G).round() as usize).clamp(s.at, s.end);
        let cut = (w0 + CAP).min(s.end);
        let lock = (s.at..(w0 + CAP).min(s.next)).find(|&g| locked(g).is_some_and(|p| !formula(&p) && right(from, g, &p)));
        m.starts += 1.0;
        m.never += f64::from(u8::from(lock.is_none()));
        m.start_lock.push(ms(lock, w0, CAP));
        ph[s.at..cut].fill(Ph::Start);
        ph[cut..s.end].fill(Ph::Read);
        ph[s.end..s.next].fill(if s.next == n { Ph::End } else { Ph::Stop });
        let wrong = |i: usize| locked(i).filter(|p| !fresh(from, i, p));
        let mut was = false;
        for i in s.at..cut {
            let w = wrong(i).is_some();
            m.start_wrong += f64::from(u8::from(w && !was));
            was = w;
        }
        let carry = cut > s.at && cut < s.end && wrong(cut - 1).zip(locked(cut)).is_some_and(|(a, b)| a.word == b.word);
        m.start_secs += (cut - s.at) as f64 * S;
        reading(&mut m, cut..s.end, carry, |i| locked(i).map(|p| off(i, &p)));
    }
    for &(a, b) in gaps.iter().filter(|g| g.1 - g.0 >= PAUSE) {
        let from = (since_from(a), b);
        if since(truth, from.0, t(b), t(b)).is_none() {
            continue;
        }
        let first = (b..(b + CONT).min(n)).find(|&g| locked(g).is_some());
        let ok = first_ok(from, CONT);
        m.conts += 1.0;
        m.cont_ok += f64::from(u8::from(ok.is_some()));
        m.cont_wrong += f64::from(u8::from(first.is_some_and(|g| !fresh(from, g, &locked(g).unwrap()))));
        m.cont_lock.push(ms(ok, b, CONT));
        if b - a < LONG && ph[a] == Ph::Read {
            pause[a..b].fill(true);
            m.pauses += 1.0;
            m.pause_secs += (b - a) as f64 * S;
            m.resume_ok += f64::from(u8::from(shown[b].is_some_and(|p| fresh(from, b, &p))));
            m.relock.push(ms(first_ok(from, RELOCK), b, RELOCK));
        }
    }
    for p in &ph {
        match p {
            Ph::Stop => m.stop_secs += S,
            Ph::End => m.end_secs += S,
            _ => {}
        }
    }
    m.stop_secs += m.end_secs;
    let mut prev: Option<&Pointer> = None;
    for (te, p) in ev {
        if let Some(q) = prev.filter(|q| q.word != p.word) {
            let i = ((te / G).ceil() as usize).min(n.saturating_sub(1));
            let at = ph.get(i).copied().unwrap_or(Ph::Idle);
            m.flips += f64::from(u8::from(at == Ph::Read));
            m.backs += f64::from(u8::from(at == Ph::Read && p.word < q.word));
            m.pause_moves += f64::from(u8::from(pause.get(i) == Some(&true)));
            m.stop_moves += f64::from(u8::from(matches!(at, Ph::Stop | Ph::End)));
            m.end_moves += f64::from(u8::from(at == Ph::End));
        }
        prev = Some(p);
    }
    m
}

/// A reading stretch's frames: each one's distance off the truth when Locked (None: not Locked); `carry`: it opens on a
/// start's wrong lock, an episode already counted.
fn reading(m: &mut ReadM, frames: std::ops::Range<usize>, carry: bool, off: impl Fn(usize) -> Option<u32>) {
    let (mut was, mut was_far, mut seen, mut gap) = (carry, carry, false, false);
    m.read_secs += frames.len() as f64 * S;
    for i in frames {
        let Some(d) = off(i) else {
            m.unlocked += S;
            (was, was_far, gap) = (false, false, seen);
            continue;
        };
        m.locked += S;
        m.right += if d == 0 { S } else { 0.0 };
        m.wrong += f64::from(u8::from(d > 0 && !was));
        m.far += f64::from(u8::from(d > FAR && !was_far));
        m.churn += f64::from(u8::from(gap));
        (was, was_far, seen, gap) = (d > 0, d > FAR, true, false);
    }
}

#[cfg(test)]
#[path = "latency_phase_tests.rs"]
mod tests;
