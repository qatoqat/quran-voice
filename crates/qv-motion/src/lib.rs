//! How the pointer moves between the tracker's updates. Positions are in words along the page
//! (word index + fraction through the word). Updates arrive every ~320 ms and are bursty (a word held,
//! then several at once), so the pointer runs on at the reader's measured pace, never more than
//! `max_ahead` past the evidence, and eases toward each new estimate along the chosen curve. When the
//! evidence falls behind it, the pointer waits (`wait`) before easing back; going back more than
//! `fade_back` words, or forward more than `far_jump`, is a jump: the view fades over instead.
//!
//! With the tracker's plans (`update_plan`, DESIGN §35) it plays the plan instead: on the voice through fluent
//! reading, creeping across a held letter, waiting at a word's end once the evidence is stale, resting where the
//! reader stopped, never past the evidenced letter by more than `max_ahead`, the ayah's end or a stop the view sets
//! (`set_stop`: a line's end). The plan's clock and the run-on count only while the voice is present (`voice`), and in
//! silence the pointer dims (`dim`). Without plans and voice levels it moves exactly as before.
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

mod presence;
pub use presence::Presence;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Curve {
    /// Exponential approach: fast at first, settling softly.
    #[default]
    Smooth,
    /// A critically damped spring: starts gently, no overshoot.
    Spring,
    Linear,
    EaseOut,
    EaseInOut,
}

impl Curve {
    pub const ALL: [(Curve, &'static str); 5] =
        [(Curve::Smooth, "Smooth"), (Curve::Spring, "Spring"), (Curve::Linear, "Linear"), (Curve::EaseOut, "Ease out"), (Curve::EaseInOut, "Ease in-out")];

    /// Progress along a glide (0..=1) for the time-based curves.
    pub fn ease(self, u: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Curve::Linear => u,
            Curve::EaseOut => 1.0 - (1.0 - u).powi(3),
            Curve::EaseInOut => if u < 0.5 { 4.0 * u * u * u } else { 1.0 - (-2.0 * u + 2.0).powi(3) / 2.0 },
            Curve::Smooth | Curve::Spring => 1.0 - (-5.0 * u).exp(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    Locked,
    Tentative,
    Drifting,
    Paused,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub curve: Curve,
    /// Seconds a glide takes (time constant for Smooth and Spring).
    pub glide: f32,
    pub fade_back: f32,
    pub far_jump: f32,
    pub max_ahead: f32,
    /// Seconds to wait when the evidence is behind the pointer before easing back.
    pub wait: f32,
    /// Experimental: a reader pausing at an ayah's end parks the pointer there, faded out, and it fades
    /// in again wherever they go on (the next ayah, a step back, another ayah) instead of gliding
    /// over the ayah's end mark.
    pub ayah_fade: bool,
    /// Follow the tracker's plans when they come (the caller passes them to `update_plan`; quran-eg's "Follow tajweed
    /// timing").
    pub plan: bool,
    /// Evidence older than this (s: the plan's age and the time since its message) waits at the evidenced word's end,
    /// rather than crossing it on prediction (0: never).
    pub fresh: f32,
    /// After this long without the voice (s), a plan's remaining flow is dropped: only a new seq starts it again.
    pub expire: f32,
    /// Share of the plan's own forward motion the pointer takes at once; the glide does the rest.
    pub ff: f32,
    /// Seconds of the plan its goal is the mean of.
    pub smooth: f32,
    /// The plan's clock and the run-on count only while the voice is present (with voice levels: `voice`), and with
    /// plans nothing moves on after `HUSH` s of silence until the voice is back.
    pub voice: bool,
    /// The voice is present while a level of the last `quiet_carry` s stood `quiet_thr` of the way from the floor to
    /// the reader's level.
    pub quiet_thr: f32,
    pub quiet_carry: f64,
    /// Loud levels in a row that bring an absent voice back, and seconds of them that end a silence (the dim's delay and
    /// the hold in silence go on through a shorter return).
    pub quiet_return: u32,
    pub quiet_blip: f64,
    /// Opacity it dims to after `quiet_delay` s without the voice or news of the reader going on (1: never); with voice
    /// levels, whether or not `voice` holds the run-on.
    pub quiet_dim: f32,
    pub quiet_delay: f32,
    /// Words past the evidenced word's end a paused pointer may rest at; further on it eases back to that end.
    pub rest: f32,
    /// When the voice drops with the pointer in a later word than the evidence, it eases back to the evidenced word's
    /// end (fewer pause frames in the next word, more steps back).
    pub uncross: bool,
    /// A held letter is left only on news (a new seq), never at its expected end.
    pub strict: bool,
    /// Seconds a new seq counts as the voice: the level comes a little after the phones the tracker heard. Not in a
    /// silence of over `HUSH` s, where a new seq is the tracker hearing the room.
    pub seq_voice: f64,
    /// Share of a step forward to a new plan's place closed at the glide's starting pace before the glide eases the rest
    /// (0: the glide's exponential alone): the same total change of speed, the step's word entered sooner.
    pub catch: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            curve: Curve::Smooth,
            glide: 0.32,
            fade_back: 1.0,
            far_jump: 12.0,
            max_ahead: 0.5,
            wait: 1.5,
            ayah_fade: true,
            plan: true,
            fresh: 0.55,
            expire: 0.4,
            ff: 0.85,
            smooth: 0.24,
            voice: true,
            quiet_thr: 0.35,
            quiet_carry: 0.2,
            quiet_return: 2,
            quiet_blip: 0.07,
            quiet_dim: 0.35,
            quiet_delay: 1.0,
            rest: 0.25,
            uncross: false,
            strict: false,
            seq_voice: 0.4,
            catch: 0.0,
        }
    }
}

impl Params {
    /// The defaults with the benches' QV_M_* overrides: QV_M_PLAN (0: plans ignored), QV_M_FRESH, QV_M_EXPIRE, QV_M_FF,
    /// QV_M_SMOOTH, QV_M_VOICE (0: the run-on and the plan's clock not held in silence), QV_M_THR, QV_M_CARRY,
    /// QV_M_RETURN, QV_M_BLIP, QV_M_DIM, QV_M_DELAY, QV_M_REST, QV_M_UNCROSS, QV_M_STRICT, QV_M_SEQ, QV_M_CATCH.
    pub fn from_env() -> Params {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        let secs = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
        let d = Params::default();
        Params {
            plan: num("QV_M_PLAN").map_or(d.plan, |v| v != 0.0),
            fresh: num("QV_M_FRESH").unwrap_or(d.fresh),
            expire: num("QV_M_EXPIRE").unwrap_or(d.expire),
            ff: num("QV_M_FF").unwrap_or(d.ff),
            smooth: num("QV_M_SMOOTH").unwrap_or(d.smooth),
            voice: num("QV_M_VOICE").map_or(d.voice, |v| v != 0.0),
            quiet_thr: num("QV_M_THR").unwrap_or(d.quiet_thr),
            quiet_carry: secs("QV_M_CARRY").unwrap_or(d.quiet_carry),
            quiet_return: num("QV_M_RETURN").map_or(d.quiet_return, |v| v as u32),
            quiet_blip: secs("QV_M_BLIP").unwrap_or(d.quiet_blip),
            quiet_dim: num("QV_M_DIM").unwrap_or(d.quiet_dim),
            quiet_delay: num("QV_M_DELAY").unwrap_or(d.quiet_delay),
            rest: num("QV_M_REST").unwrap_or(d.rest),
            uncross: num("QV_M_UNCROSS").is_some_and(|v| v != 0.0),
            strict: num("QV_M_STRICT").is_some_and(|v| v != 0.0),
            seq_voice: secs("QV_M_SEQ").unwrap_or(d.seq_voice),
            catch: num("QV_M_CATCH").unwrap_or(d.catch),
            ..d
        }
    }
}

/// The accuracy range: a rounded rectangle over the words the tracker could be on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Range {
    pub enabled: bool,
    /// `#rrggbb`.
    pub color: String,
    /// Height in tenths of a line's height, 4..=20.
    pub size: u8,
    /// How many words of uncertainty its width covers, in tenths, 5..=30.
    pub spread: u8,
    /// Percent, 0..=100.
    pub opacity: u8,
    /// Corner radius in percent of its height, 0..=50 (50 = pill).
    pub roundness: u8,
    /// Outline width in px, 0..=4.
    pub border: u8,
}

impl Default for Range {
    fn default() -> Self {
        Self { enabled: true, color: "#ff8c00".into(), size: 8, spread: 10, opacity: 10, roundness: 35, border: 0 }
    }
}

/// How the pointer moves, as stored (whole numbers for the settings controls).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Motion {
    pub curve: Curve,
    /// Glide time in ms, 60..=1500.
    pub glide_ms: u16,
    /// Going back more than this (tenths of a word, 3..=50) fades over instead of moving back.
    pub fade_back: u8,
    /// Going forward more than this many words (3..=40) fades over instead of gliding.
    pub far_jump: u8,
    /// How far it may run ahead of the evidence at the reader's pace (tenths of a word, 0..=30).
    pub max_ahead: u8,
    /// How long it waits for the reader when ahead before easing back, ms 0..=5000.
    pub wait_ms: u16,
    /// Fade out at an ayah's end and in where the reader goes on (experimental).
    pub fade_at_ayah_end: bool,
}

impl Default for Motion {
    fn default() -> Self {
        let p = Params::default();
        Self {
            curve: p.curve,
            glide_ms: (p.glide * 1000.0) as u16,
            fade_back: (p.fade_back * 10.0) as u8,
            far_jump: p.far_jump as u8,
            max_ahead: (p.max_ahead * 10.0) as u8,
            wait_ms: (p.wait * 1000.0) as u16,
            fade_at_ayah_end: p.ayah_fade,
        }
    }
}

/// `#rrggbb` (lower case) if `c` is one.
pub fn color(c: &str) -> Option<String> {
    let hex = c.strip_prefix('#')?;
    (hex.len() == 6 && hex.chars().all(|ch| ch.is_ascii_hexdigit())).then(|| format!("#{}", hex.to_ascii_lowercase()))
}

impl Range {
    /// Clamps stored values into range (a bad colour becomes the default).
    pub fn sanitize(&mut self) {
        self.color = color(&self.color).unwrap_or(Range::default().color);
        self.size = self.size.clamp(4, 20);
        self.spread = self.spread.clamp(5, 30);
        self.opacity = self.opacity.min(100);
        self.roundness = self.roundness.min(50);
        self.border = self.border.min(4);
    }
}

impl Motion {
    pub fn sanitize(&mut self) {
        self.glide_ms = self.glide_ms.clamp(60, 1500);
        self.fade_back = self.fade_back.clamp(3, 50);
        self.far_jump = self.far_jump.clamp(3, 40);
        self.max_ahead = self.max_ahead.min(30);
        self.wait_ms = self.wait_ms.min(5000);
    }

    /// The follower's settings; what the stored settings do not hold (plans, the voice, the dim) at their defaults.
    pub fn params(&self) -> Params {
        Params {
            curve: self.curve,
            glide: self.glide_ms as f32 / 1000.0,
            fade_back: self.fade_back as f32 / 10.0,
            far_jump: self.far_jump as f32,
            max_ahead: self.max_ahead as f32 / 10.0,
            wait: self.wait_ms as f32 / 1000.0,
            ayah_fade: self.fade_at_ayah_end,
            ..Params::default()
        }
    }
}

/// What an update asks the view to do with the drawn pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Jump {
    Glide,
    /// Fade the pointer out where it is and in at the new place.
    Respawn,
}

/// The tracker's plan as a message carries it (`qv_track::plan::Plan`, DESIGN §34): where the reader is when the
/// message is shown and how the next half second goes. Word `w`'s letter `l` of `n` spans `w + 0.95 l / n` to
/// `w + 0.95 (l + 1) / n`.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Grows when the tracker's top gets further: the same seq again is no news.
    pub seq: u32,
    /// Seconds from the top's last forward progress to the moment `now` describes.
    pub age: f32,
    /// The top's word and letter (no display lead), and where that letter ends.
    pub ev: (u32, u16),
    pub ev_end: f32,
    /// Where the reader is when the message is shown.
    pub now: f32,
    /// The path's corners after `now`, as (seconds, words) from it; where they end the reader is waited for.
    pub knots: Vec<(f32, f32)>,
    /// A held letter in the path: when it starts and when its expected time is up, seconds from `now`.
    pub hold: Option<(f32, f32)>,
}

impl Plan {
    /// The path `secs` after the message is shown: from `now` along the knots, waiting where they end.
    pub fn position(&self, secs: f32) -> f32 {
        let secs = secs.max(0.0);
        let mut prev = (0.0, 0.0);
        for &(t, dx) in &self.knots {
            if secs <= t {
                return self.now + if t > prev.0 { prev.1 + (dx - prev.1) * (secs - prev.0) / (t - prev.0) } else { dx };
            }
            prev = (t, dx);
        }
        self.now + prev.1
    }
}

const UNITS_PER_WORD: f32 = 6.15;
/// Seconds the presence eases over (the plan's clock slows into a pause rather than stopping dead).
const EASE: f32 = 0.04;
/// Seconds of silence after which, with plans and the voice held, nothing takes the pointer on until the voice is back:
/// the evidence of the last sounds before a pause comes within a block and the latency.
const HUSH: f64 = 1.0;
/// A held letter counts as the voice until this many times its expected time: a weak microphone loses a ghunnah or a
/// madd to the floor.
const HOLD_VOICE: f32 = 1.5;
/// A Paused message sets the plan aside; Locked again within this long (s) with its seq, it goes on. Later the same seq
/// is no news: its flow is over.
const PAUSE_KEEP: f64 = 0.7;
/// A Tentative message this many words ahead of a place Locked within `EXCURSION_SECS` waits a block before it is
/// shown: mostly it is an excursion the next message takes back.
const EXCURSION: f32 = 2.0;
const EXCURSION_SECS: f64 = 0.5;
const BLOCK: f64 = 0.32;
/// The dim's time constants (s), going down and coming back.
const DIM_OUT: f32 = 0.35;
const DIM_IN: f32 = 0.06;

/// A plan being played: when its message came, and the seconds of its path played.
#[derive(Clone)]
struct Running {
    plan: Plan,
    at: f64,
    clock: f32,
    /// Seconds the voice has been absent in a row; once that reaches `expire` the rest of the plan is dropped.
    absent: f32,
    expired: bool,
    /// Where the plan itself has the reader (`qv_track::player`'s place): whether stale evidence still holds it inside
    /// the evidenced word is judged there, not by the glide trailing it.
    at_plan: f32,
    /// Its seq was played before (it comes again after a long pause, or after a message between): no news, and never
    /// past the drawn place or the evidenced letter.
    stale: bool,
}

impl Running {
    fn new(plan: &Plan, now: f64, stale: bool) -> Running {
        Running { plan: plan.clone(), at: now, clock: 0.0, absent: 0.0, expired: stale, at_plan: plan.now, stale }
    }

    /// Inside a held letter, until `HOLD_VOICE` times its expected time (a plan whose flow is over holds nothing).
    fn held(&self) -> bool {
        !self.expired && self.plan.hold.is_some_and(|(a, b)| self.clock >= a && self.clock <= a + HOLD_VOICE * (b - a))
    }
}

/// A Tentative message waiting a block (`EXCURSION`).
struct Pending {
    c: f32,
    conf: f32,
    speed: f32,
    t: f32,
    at: f64,
}

#[derive(Default)]
pub struct Follower {
    target: Option<f32>,
    reading: Option<Reading>,
    conf: f32,
    /// Clock time (s) of the last update and the drawn position when it came.
    recv: f64,
    from: f32,
    x: f32,
    v: f32,
    /// Locked evidence of the last seconds as (position, audio time), for the reader's pace.
    seen: VecDeque<(f32, f32)>,
    pace: f32,
    sigma: f32,
    behind_since: Option<f64>,
    /// How far it may run ahead without evidence: the end of the ayah being read (readers stop there).
    end: Option<f32>,
    /// Parked at the end of the ayah just read, faded out (`Params::ayah_fade`).
    parked: bool,
    /// A plan has come: messages without one follow the rules that come with plans (`update_plan`).
    planned: bool,
    run: Option<Running>,
    /// The plan a Paused message set aside, and when; the last seq played.
    stashed: Option<(Running, f64)>,
    seq: Option<u32>,
    /// When the last new seq came.
    seq_at: f64,
    /// The view's second cap beside the ayah's end (the end of the line being read), and a respawn not drawn yet (put
    /// within it first).
    stop: Option<f32>,
    spawned: bool,
    /// News came in a long silence (`HUSH`) with the pointer here: it goes no further until the voice is back.
    held_at: Option<f32>,
    presence: Presence,
    /// When the silence the reader is in began.
    quiet_from: Option<f64>,
    /// How absent the voice is, eased over `EASE` (0: present); seconds of run-on it has allowed since the last
    /// message.
    hush: f32,
    voiced: f32,
    /// The goal on the last tick, for the feed-forward (none after news); the drawn place to the last bit while plans
    /// are played: near the Quran's end an f32 word index cannot take a glide's last hundredths of a word.
    goal_prev: Option<f32>,
    exact: f64,
    /// News came (a step to close), and the pace a step forward is being closed at and how far (`Params::catch`).
    news: bool,
    catching: Option<(f64, f64)>,
    /// The last Locked place and when it came; a Tentative jump ahead of it waiting a block; the place an excursion
    /// left (a message back near it is followed at once); this message is such a return.
    locked: Option<(f32, f64)>,
    pending: Option<Pending>,
    excursion: Option<f32>,
    no_wait: bool,
    /// Where a paused pointer settles (where it is, or back at the evidenced word's end), and whether it has eased
    /// back there with `Params::uncross`: kept until the next message.
    settle: Option<f32>,
    retract: bool,
    /// When news last took the reader on, and the dim: when it last changed course, from and to how dark (1 - opacity).
    forward_at: f64,
    dark: (f64, f32, f32),
}

impl Follower {
    /// The furthest position the pointer may run ahead to before the reader is heard there: the end of
    /// the ayah being read (just inside its last word). Set after each update; `None` = no limit.
    pub fn set_end(&mut self, end: Option<f32>) {
        self.end = end;
    }

    /// A second cap beside the ayah's end: the view's end of the line the evidence is on, so the pointer changes line
    /// only once the reader is heard on the next, however far the plan's lead has gone. `None` = none.
    pub fn set_stop(&mut self, stop: Option<f32>) {
        self.stop = stop;
    }

    /// A voice level as the listener sends it (a 40 ms frame's dB, and the audio time it ends at), come at clock time
    /// `now`.
    pub fn voice(&mut self, t: f32, db: f32, now: f64, p: &Params) {
        self.presence.push(db, f64::from(t), (p.quiet_thr, p.quiet_carry), (p.quiet_return, p.quiet_blip));
        if self.presence.quiet() != self.quiet_from.is_some() {
            self.quiet_from = self.presence.quiet().then_some(now);
        }
    }

    /// When the silence the reader is in began (`Presence::quiet`): none while the voice is present, or with no levels.
    fn silence(&self) -> Option<f64> {
        self.quiet_from
    }

    /// With the voice held, in a silence of over `HUSH` s outside a held letter of the plan being played.
    fn hushed(&self, now: f64, p: &Params) -> bool {
        p.voice && self.silence().is_some_and(|s| now - s > HUSH) && !self.run.as_ref().is_some_and(|r| r.held() && self.reading == Some(Reading::Locked))
    }

    /// From now on the messages come from a listener that plans, though none has come yet: those without a plan follow
    /// the rules that come with plans (for logs of listeners that sent none).
    pub fn expect_plans(&mut self) {
        self.planned = true;
    }

    /// Plans no longer followed (`Params::plan` turned off): what came with them is dropped, so the pointer moves as one
    /// that never saw a plan; a Tentative message waiting its block is shown now.
    fn forget_plans(&mut self, now: f64, p: &Params) {
        let pending = self.pending.take();
        (self.planned, self.run, self.stashed, self.seq, self.locked, self.excursion, self.no_wait) = (false, None, None, None, None, None, false);
        (self.settle, self.retract, self.goal_prev, self.catching, self.held_at) = (None, false, None, None, None);
        if let Some(q) = pending {
            self.place(q.c, Reading::Tentative, q.conf, q.speed, q.t, now, p);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(&mut self, c: f32, reading: Reading, conf: f32, speed_units: f32, t_audio: f32, now: f64, p: &Params) -> Jump {
        if self.planned && !p.plan {
            self.forget_plans(now, p);
        }
        if self.planned {
            self.pending = None;
            let near = self.locked.is_some_and(|(l, at)| now - at < EXCURSION_SECS && c >= l + EXCURSION);
            if reading == Reading::Tentative && near && !self.parked && self.target.is_some() && c <= self.x + p.far_jump {
                self.pending = Some(Pending { c, conf, speed: speed_units, t: t_audio, at: now });
                return Jump::Glide;
            }
            self.unplan(reading, now);
        }
        self.place(c, reading, conf, speed_units, t_audio, now, p)
    }

    /// A message with a plan (DESIGN §35): its place is `plan.now`, under `update`'s rules for jumps. The same seq again
    /// changes only the state and the confidence: the running plan and its clock go on, or, after a long pause or a
    /// message between, its plan is no news (its clock does not start, nothing past the drawn place or the evidenced
    /// letter, no undim).
    #[allow(clippy::too_many_arguments)]
    pub fn update_plan(&mut self, plan: &Plan, reading: Reading, conf: f32, speed_units: f32, t_audio: f32, now: f64, p: &Params) -> Jump {
        self.planned = true;
        self.pending = None;
        if let Some((mut run, at)) = self.stashed.take()
            && run.plan.seq == plan.seq
        {
            if now - at >= PAUSE_KEEP {
                (run.expired, run.stale) = (true, true);
            }
            self.run = Some(run);
        }
        if self.target.is_some() && (self.run.as_ref().is_some_and(|r| r.plan.seq == plan.seq) || self.seq == Some(plan.seq)) {
            if self.run.as_ref().is_none_or(|r| r.plan.seq != plan.seq) {
                self.run = Some(Running::new(plan, now, true));
            }
            (self.reading, self.conf) = (Some(reading), conf);
            return Jump::Glide;
        }
        let jump = self.place(plan.now, reading, conf, speed_units, t_audio, now, p);
        self.run = Some(Running::new(plan, now, false));
        (self.seq, self.seq_at, self.forward_at) = (Some(plan.seq), now, now);
        jump
    }

    /// A message without a plan ends the running one; a Paused message sets it aside for a moment.
    fn unplan(&mut self, reading: Reading, now: f64) {
        if let Some(run) = self.run.take()
            && reading == Reading::Paused
        {
            self.stashed = Some((run, now));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, c: f32, reading: Reading, conf: f32, speed_units: f32, t_audio: f32, now: f64, p: &Params) -> Jump {
        let last = self.seen.back().map(|s| s.0);
        let went_back = self.target.is_some() && last.is_some_and(|l| c < l - p.fade_back) && c < self.x - p.fade_back;
        let mut jump = if self.target.is_none() || went_back || c > self.x + p.far_jump { Jump::Respawn } else { Jump::Glide };
        // The ayah's last word (`end` is just inside it, from the update before).
        let in_last_word = self.end.is_some_and(|e| c >= e - 1.0 && c <= e + 0.05);
        if self.parked && !in_last_word {
            jump = Jump::Respawn;
        }
        self.parked = in_last_word && (self.parked || (p.ayah_fade && reading == Reading::Paused));
        if jump == Jump::Respawn {
            self.x = c;
            self.v = 0.0;
            self.seen.clear();
            self.behind_since = None;
            self.sigma = uncertainty(reading, conf, 0.0);
            self.spawned = true;
        }
        if reading == Reading::Locked {
            self.seen.retain(|&(sc, st)| t_audio - st < 4.0 && sc <= c + 0.01);
            self.seen.push_back((c, t_audio));
        }
        let span = match (self.seen.front(), self.seen.back()) {
            (Some(a), Some(b)) => b.1 - a.1,
            _ => 0.0,
        };
        let measured = (span >= 1.5).then(|| (self.seen.back().unwrap().0 - self.seen.front().unwrap().0).max(0.0) / span);
        let estimate = measured.unwrap_or(if speed_units > 0.0 { speed_units / UNITS_PER_WORD } else { self.pace });
        self.pace += (estimate.min(2.5) - self.pace) * 0.35;
        if self.target.is_none_or(|t| c > t + 1e-4) {
            self.forward_at = now;
        }
        if jump == Jump::Respawn {
            self.held_at = None;
        }
        if self.planned && self.hushed(now, p) {
            self.held_at.get_or_insert(self.x);
        }
        if self.planned {
            // Back near where a Tentative excursion left from: followed at once, without the wait. The excursion is
            // remembered while Tentative messages keep it out.
            let left = self.excursion.take();
            self.no_wait = left.is_some_and(|e| (c - e).abs() <= 1.0 && c < self.x);
            if reading == Reading::Tentative && left.is_some_and(|e| c > e + 1.0) {
                self.excursion = left;
            }
            if reading == Reading::Locked {
                self.locked = Some((c, now));
            }
        }
        self.target = Some(c);
        self.reading = Some(reading);
        self.conf = conf;
        self.recv = now;
        self.from = self.x;
        (self.voiced, self.goal_prev, self.settle, self.retract, self.news, self.catching) = (0.0, None, None, false, true, None);
        jump
    }

    /// The tracker lost the place (searching, or the word is not on this page).
    pub fn hide(&mut self) {
        self.target = None;
        self.parked = false;
        (self.run, self.stashed, self.pending, self.excursion) = (None, None, None, None);
    }

    /// Parked at the end of the ayah just read: the view fades the pointer out until the next update
    /// elsewhere (`Jump::Respawn` there).
    pub fn parked(&self) -> bool {
        self.parked
    }

    pub fn pace(&self) -> f32 {
        self.pace
    }

    /// The opacity the pointer is drawn at (times any fade of the view's own): after `quiet_delay` without the voice
    /// or news of the reader going on, outside a held letter and not parked, it eases down to `quiet_dim`, and back
    /// when either returns.
    pub fn dim(&self, now: f64) -> f32 {
        let (t0, from, to) = self.dark;
        let tau = if to > from { DIM_OUT } else { DIM_IN };
        1.0 - (to + (from - to) * (-((now - t0).max(0.0) as f32) / tau).exp())
    }

    /// Whether the dim is still on its way (the view keeps drawing frames until it is not).
    pub fn dimming(&self, now: f64) -> bool {
        (1.0 - self.dim(now) - self.dark.2).abs() > 0.002
    }

    /// Whether the voice is present: always without levels or with `Params::voice` off; while a new seq is fresh, but
    /// not in a long silence; and inside a held letter of the plan being played.
    fn present(&self, now: f64, p: &Params) -> bool {
        !p.voice
            || !self.presence.heard()
            || self.presence.present()
            || (now - self.seq_at < p.seq_voice && !self.hushed(now, p))
            || self.run.as_ref().is_some_and(|r| r.held() && self.reading == Some(Reading::Locked))
    }

    fn goal(&self, target: f32, now: f64, p: &Params) -> f32 {
        // The run-on counts only while the voice is present, when its level comes.
        let dt = if p.voice && self.presence.heard() { self.voiced.min(1.0) } else { ((now - self.recv) as f32).clamp(0.0, 1.0) };
        let v = match self.reading {
            Some(Reading::Paused) => 0.0,
            Some(Reading::Tentative) => self.pace * 0.5,
            // With plans, Drifting is the tracker's own dead reckoning: nothing on top of it.
            Some(Reading::Drifting) if self.planned => 0.0,
            _ => self.pace,
        };
        target + (v * dt).min(p.max_ahead)
    }

    /// The plan's goal at `now`, `dt` after the last tick: its clock runs while the place is Locked, eased by the
    /// voice's presence, and stops for good once the voice has been gone `expire` (or, strict, at a held letter's
    /// expected end); the mean of the plan around it, never past the evidenced letter by more than `max_ahead`, with
    /// stale evidence not past the evidenced word, and with a seq played before not past the drawn place or the
    /// evidenced letter.
    fn plan_goal(&mut self, now: f64, dt: f32, present: bool, p: &Params) -> Option<f32> {
        let (hush, x) = (self.hush, self.x);
        let run = self.run.as_mut().filter(|_| self.reading == Some(Reading::Locked))?;
        run.absent = if present { 0.0 } else { run.absent + dt };
        run.expired |= run.absent >= p.expire;
        if !run.expired {
            run.clock += dt * (1.0 - hush);
        }
        if p.strict
            && let Some((_, b)) = run.plan.hold
        {
            run.clock = run.clock.min(b);
        }
        let h = p.smooth / 2.0;
        let cap = run.plan.ev_end + p.max_ahead;
        let mut goal = ([-h, -h / 2.0, 0.0, h / 2.0, h].iter().map(|o| run.plan.position(run.clock + o)).sum::<f32>() / 5.0).min(cap);
        let mut at_plan = run.plan.position(run.clock).min(cap);
        let ev = run.plan.ev.0 as f32;
        if p.fresh > 0.0 && run.plan.age + (now - run.at) as f32 > p.fresh && run.at_plan < ev + 0.96 {
            goal = goal.min(ev + 0.95);
            at_plan = at_plan.min(ev + 0.95);
        }
        if run.stale {
            goal = goal.min(x.max(run.plan.ev_end));
        }
        run.at_plan = at_plan;
        Some(goal)
    }

    /// Advances the drawn position to clock time `now` (s); returns it and the uncertainty in words.
    pub fn tick(&mut self, now: f64, dt: f32, p: &Params) -> Option<(f32, f32)> {
        if self.planned && !p.plan {
            self.forget_plans(now, p);
        }
        if let Some(q) = self.pending.take_if(|q| now - q.at >= BLOCK) {
            self.excursion = self.locked.map(|l| l.0);
            self.unplan(Reading::Tentative, now);
            self.place(q.c, Reading::Tentative, q.conf, q.speed, q.t, now, p);
        }
        let target = self.target?;
        let reading = self.reading?;
        let present = self.present(now, p);
        if p.voice && self.presence.heard() {
            self.hush += (f32::from(u8::from(!present)) - self.hush) * (1.0 - (-dt / EASE).exp());
            self.voiced += dt * (1.0 - self.hush);
        }
        let planned = self.plan_goal(now, dt, present, p);
        let base = self.run.as_ref().filter(|_| planned.is_some()).map_or(target, |r| r.plan.now);
        let mut goal = planned.unwrap_or_else(|| self.goal(target, now, p));
        if let Some(end) = self.end {
            goal = goal.min(end.max(base));
        }
        if let Some(stop) = self.stop {
            goal = goal.min(stop);
            if self.spawned && self.x > stop {
                self.x = stop;
            }
        }
        self.spawned = false;
        // With plans, news in a long silence takes the pointer no further until the voice is back: the tracker's steps
        // there are the room's.
        if let Some(h) = self.held_at {
            if self.silence().is_some() {
                goal = goal.min(h);
            } else {
                // Let go, the goal is news: not the plan's own motion to take at once.
                (self.held_at, self.goal_prev) = (None, None);
            }
        }
        // The evidenced word: the plan's, else the message's.
        let ev = self.run.as_ref().map_or(target.floor(), |r| r.plan.ev.0 as f32);
        let word = (self.x + 1e-6).floor();
        let level = !p.voice || !self.presence.heard() || self.presence.present();
        self.retract |= self.planned && p.uncross && !level && word > ev;
        if self.retract {
            goal = goal.min(ev + 0.95);
            self.behind_since = None;
        } else if self.planned && reading == Reading::Paused && (goal < self.x || self.settle.is_some()) {
            // A paused reader: nothing goes back inside the evidenced word (a held letter being crept is in it), nor
            // from just past its end; from further on, back to that end.
            let rest = word <= ev || self.x - (ev + 1.0) <= p.rest;
            goal = *self.settle.get_or_insert(if rest { self.x } else { ev + 0.95 });
        } else if goal < self.x {
            // Ahead of the reader: wait for them (the evidence comes in bursts), and only then ease
            // back; a reader who has stopped is not coming, so then at once.
            let since = *self.behind_since.get_or_insert(now);
            if now - since < p.wait as f64 && reading != Reading::Paused && !self.no_wait {
                goal = self.x;
            }
        } else {
            self.behind_since = None;
        }
        let glide = p.glide.max(0.02);
        let news = std::mem::take(&mut self.news);
        if self.planned {
            // The plan's own forward motion is taken at once in part: a glide alone trails a moving goal.
            let mut x = if self.exact as f32 == self.x { self.exact } else { f64::from(self.x) };
            let g = f64::from(goal);
            if let Some(gp) = self.goal_prev
                && goal > gp
                && g >= x
            {
                x = (x + f64::from(goal - gp) * f64::from(p.ff)).min(g);
            }
            self.goal_prev = Some(goal);
            // News: `catch` of its step forward is closed at the pace the glide starts at, and the glide eases the rest.
            if news && p.catch > 0.0 && g > x && p.curve == Curve::Smooth {
                self.catching = Some(((g - x) / f64::from(glide), x + (g - x) * f64::from(p.catch)));
            }
            let before = x;
            match p.curve {
                Curve::Smooth => {
                    let tau = if g - x > 2.0 { glide * 1.5 } else { glide };
                    x += (g - x) * f64::from(1.0 - (-dt / tau).exp());
                }
                Curve::Spring => {
                    let w = 4.0 / glide;
                    self.v += (w * w * (g - x) as f32 - 2.0 * w * self.v) * dt;
                    if g >= x && self.v < 0.0 {
                        self.v = 0.0;
                    }
                    x += f64::from(self.v * dt);
                }
                curve => {
                    if g == x {
                        self.from = self.x;
                    } else {
                        let u = (now - self.recv) as f32 / glide;
                        x = f64::from(self.from) + (g - f64::from(self.from)) * f64::from(curve.ease(u));
                    }
                }
            }
            if let Some((speed, to)) = self.catching {
                x = x.max((before + speed * f64::from(dt)).min(to.min(g)));
                if x >= to.min(g) {
                    self.catching = None;
                }
            }
            (self.exact, self.x) = (x, x as f32);
        } else {
            // Without plans, today's arithmetic to the bit: the benches' baselines are drawn with it.
            match p.curve {
                Curve::Smooth => {
                    let tau = if goal - self.x > 2.0 { glide * 1.5 } else { glide };
                    self.x += (goal - self.x) * (1.0 - (-dt / tau).exp());
                }
                Curve::Spring => {
                    let w = 4.0 / glide;
                    self.v += (w * w * (goal - self.x) - 2.0 * w * self.v) * dt;
                    if goal >= self.x && self.v < 0.0 {
                        self.v = 0.0;
                    }
                    self.x += self.v * dt;
                }
                curve => {
                    if goal == self.x {
                        self.from = self.x;
                    } else {
                        let u = (now - self.recv) as f32 / glide;
                        self.x = self.from + (goal - self.from) * curve.ease(u);
                    }
                }
            }
        }
        let since = (now - self.recv) as f32;
        self.sigma += (uncertainty(reading, self.conf, since) - self.sigma) * (1.0 - (-dt / 0.3).exp());
        self.darken(now, p);
        Some((self.x, self.sigma))
    }

    /// Sets the dim's course at `now`: down once the voice (by its level, whether or not `Params::voice` holds the
    /// run-on) and the news of the reader going on have both been gone `quiet_delay`, outside a held letter and not
    /// parked (the ayah's end has its own fade); else back up.
    fn darken(&mut self, now: f64, p: &Params) {
        let delay = f64::from(p.quiet_delay);
        let quiet = p.quiet_dim < 1.0
            && !self.parked
            && !self.run.as_ref().is_some_and(Running::held)
            && self.silence().is_some_and(|s| now >= s + delay)
            && now >= self.forward_at + delay;
        let to = if quiet { 1.0 - p.quiet_dim.max(0.0) } else { 0.0 };
        if to != self.dark.2 {
            self.dark = (now, 1.0 - self.dim(now), to);
        }
    }
}

/// How unsure the tracker is, in words: tight when Locked and confident, wider when Tentative, and
/// growing while it drifts on without evidence.
pub fn uncertainty(reading: Reading, conf: f32, since: f32) -> f32 {
    match reading {
        Reading::Locked => 0.45 + 0.8 * (1.0 - conf.clamp(0.0, 1.0)),
        Reading::Paused => 0.55,
        Reading::Drifting => (1.0 + 0.8 * since).min(4.0),
        Reading::Tentative => 1.6,
    }
}

#[cfg(test)]
mod tests;
