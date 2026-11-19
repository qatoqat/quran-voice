//! How the pointer moves between the tracker's updates. Positions are in words along the page
//! (word index + fraction through the word). Updates arrive every ~320 ms and are bursty (a word held,
//! then several at once), so the pointer runs on at the reader's measured pace, never more than
//! `max_ahead` past the evidence, and eases toward each new estimate along the chosen curve. When the
//! evidence falls behind it, the pointer waits (`wait`) before easing back; going back more than
//! `fade_back` words, or forward more than `far_jump`, is a jump: the view fades over instead.
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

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
}

impl Default for Params {
    fn default() -> Self {
        Self { curve: Curve::Smooth, glide: 0.32, fade_back: 1.0, far_jump: 12.0, max_ahead: 0.5, wait: 1.5 }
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

    pub fn params(&self) -> Params {
        Params {
            curve: self.curve,
            glide: self.glide_ms as f32 / 1000.0,
            fade_back: self.fade_back as f32 / 10.0,
            far_jump: self.far_jump as f32,
            max_ahead: self.max_ahead as f32 / 10.0,
            wait: self.wait_ms as f32 / 1000.0,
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

const UNITS_PER_WORD: f32 = 6.15;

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
}

impl Follower {
    /// The furthest position the pointer may run ahead to before the reader is heard there: the end of
    /// the ayah being read (just inside its last word). Set after each update; `None` = no limit.
    pub fn set_end(&mut self, end: Option<f32>) {
        self.end = end;
    }

    pub fn update(&mut self, c: f32, reading: Reading, conf: f32, speed_units: f32, t_audio: f32, now: f64, p: &Params) -> Jump {
        let last = self.seen.back().map(|s| s.0);
        let went_back = self.target.is_some() && last.is_some_and(|l| c < l - p.fade_back) && c < self.x - p.fade_back;
        let jump = if self.target.is_none() || went_back || c > self.x + p.far_jump { Jump::Respawn } else { Jump::Glide };
        if jump == Jump::Respawn {
            self.x = c;
            self.v = 0.0;
            self.seen.clear();
            self.behind_since = None;
            self.sigma = uncertainty(reading, conf, 0.0);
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
        self.target = Some(c);
        self.reading = Some(reading);
        self.conf = conf;
        self.recv = now;
        self.from = self.x;
        jump
    }

    /// The tracker lost the place (searching, or the word is not on this page).
    pub fn hide(&mut self) {
        self.target = None;
    }

    pub fn pace(&self) -> f32 {
        self.pace
    }

    fn goal(&self, target: f32, now: f64, p: &Params) -> f32 {
        let dt = ((now - self.recv) as f32).clamp(0.0, 1.0);
        let v = match self.reading {
            Some(Reading::Paused) => 0.0,
            Some(Reading::Tentative) => self.pace * 0.5,
            _ => self.pace,
        };
        target + (v * dt).min(p.max_ahead)
    }

    /// Advances the drawn position to clock time `now` (s); returns it and the uncertainty in words.
    pub fn tick(&mut self, now: f64, dt: f32, p: &Params) -> Option<(f32, f32)> {
        let target = self.target?;
        let reading = self.reading?;
        let mut goal = self.goal(target, now, p);
        if let Some(end) = self.end {
            goal = goal.min(end.max(target));
        }
        if goal < self.x {
            // Ahead of the reader: wait for them (the evidence comes in bursts), and only then ease
            // back; a reader who has stopped is not coming, so then at once.
            let since = *self.behind_since.get_or_insert(now);
            if now - since < p.wait as f64 && reading != Reading::Paused {
                goal = self.x;
            }
        } else {
            self.behind_since = None;
        }
        let glide = p.glide.max(0.02);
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
        let since = (now - self.recv) as f32;
        self.sigma += (uncertainty(reading, self.conf, since) - self.sigma) * (1.0 - (-dt / 0.3).exp());
        Some((self.x, self.sigma))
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
mod tests {
    use super::*;

    #[test]
    fn motion_defaults_are_the_follower_defaults_and_clamps_hold() {
        assert_eq!(Motion::default().params(), Params::default());
        let mut m: Motion = serde_json::from_str(r#"{"glide_ms":1,"curve":"Linear","fade_back":0}"#).unwrap();
        m.sanitize();
        assert_eq!((m.glide_ms, m.curve, m.fade_back), (60, Curve::Linear, 3));
        let mut r: Range = serde_json::from_str(r##"{"roundness":90,"color":"#ABCDEF","size":1}"##).unwrap();
        r.sanitize();
        assert_eq!((r.roundness, r.color.as_str(), r.size), (50, "#abcdef", 4));
    }

    fn run(f: &mut Follower, from: f64, secs: f64, p: &Params) -> f32 {
        let mut t = from;
        let mut x = 0.0;
        while t < from + secs {
            t += 1.0 / 60.0;
            x = f.tick(t, 1.0 / 60.0, p).unwrap().0;
        }
        x
    }

    #[test]
    fn curves_start_at_zero_end_at_one_and_never_go_back() {
        for (c, _) in Curve::ALL {
            assert!(c.ease(0.0).abs() < 1e-6, "{c:?}");
            assert!((c.ease(1.0) - 1.0).abs() < 0.01, "{c:?}");
            let mut prev = 0.0;
            for i in 1..=100 {
                let e = c.ease(i as f32 / 100.0);
                assert!(e >= prev - 1e-6, "{c:?} not monotonic");
                prev = e;
            }
        }
    }

    #[test]
    fn every_curve_glides_to_a_held_word() {
        for (curve, _) in Curve::ALL {
            let p = Params { curve, ..Default::default() };
            let mut f = Follower::default();
            assert_eq!(f.update(3.5, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p), Jump::Respawn);
            f.update(5.5, Reading::Paused, 1.0, 0.0, 0.3, 0.3, &p);
            let x = run(&mut f, 0.3, 3.0, &p);
            assert!((x - 5.5).abs() < 0.05, "{curve:?} ended at {x}");
        }
    }

    #[test]
    fn runs_on_at_pace_but_not_past_max_ahead() {
        let p = Params::default();
        let mut f = Follower::default();
        for k in 0..10 {
            f.update(k as f32 * 0.5, Reading::Locked, 1.0, 0.0, k as f32 * 0.32, k as f64 * 0.32, &p);
        }
        let x = run(&mut f, 9.0 * 0.32, 3.0, &p);
        assert!(x <= 4.5 + p.max_ahead + 1e-3 && x > 4.5, "x {x}");
    }

    #[test]
    fn a_small_step_back_waits_then_eases_back() {
        let p = Params { wait: 1.0, ..Default::default() };
        let mut f = Follower::default();
        f.update(10.0, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p);
        f.update(10.0, Reading::Paused, 1.0, 0.0, 0.3, 0.3, &p);
        run(&mut f, 0.3, 1.0, &p);
        assert_eq!(f.update(9.4, Reading::Locked, 1.0, 0.0, 1.3, 1.3, &p), Jump::Glide);
        let held = run(&mut f, 1.3, 0.8, &p);
        assert!((held - 10.0).abs() < 1e-3, "should wait, at {held}");
        let back = run(&mut f, 2.1, 2.0, &p);
        assert!((back - 9.4).abs() < 0.2, "should ease back, at {back}");
    }

    #[test]
    fn a_paused_reader_is_not_waited_for() {
        let p = Params { wait: 1.5, ..Default::default() };
        let mut f = Follower::default();
        f.update(10.0, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p);
        run(&mut f, 0.0, 1.0, &p);
        f.update(9.6, Reading::Paused, 1.0, 0.0, 1.0, 1.0, &p);
        let back = run(&mut f, 1.0, 1.0, &p);
        assert!((back - 9.6).abs() < 0.05, "should ease back at once, at {back}");
    }

    #[test]
    fn it_never_runs_past_the_end_of_the_ayah() {
        let p = Params::default();
        let mut f = Follower::default();
        // Reading at a word a second, the last word of the ayah is word 12 (ends at 12.95).
        for k in 0..8 {
            f.update(5.0 + k as f32, Reading::Locked, 1.0, 0.0, k as f32, f64::from(k), &p);
            f.set_end(Some(12.95));
        }
        f.update(12.9, Reading::Locked, 1.0, 0.0, 8.0, 8.0, &p);
        f.set_end(Some(12.95));
        let x = run(&mut f, 8.0, 3.0, &p);
        assert!(x <= 12.95 + 1e-3 && x > 12.5, "x {x}");
    }

    #[test]
    fn going_back_far_or_jumping_far_ahead_respawns() {
        let p = Params::default();
        let mut f = Follower::default();
        f.update(20.0, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p);
        run(&mut f, 0.0, 0.5, &p);
        assert_eq!(f.update(17.0, Reading::Locked, 1.0, 0.0, 0.5, 0.5, &p), Jump::Respawn);
        assert_eq!(f.update(17.0 + p.far_jump + 1.0, Reading::Locked, 1.0, 0.0, 0.8, 0.8, &p), Jump::Respawn);
        assert_eq!(f.update(31.0, Reading::Locked, 1.0, 0.0, 1.1, 1.1, &p), Jump::Glide);
    }

    #[test]
    fn uncertainty_grows_while_drifting() {
        assert!(uncertainty(Reading::Locked, 1.0, 0.0) < uncertainty(Reading::Tentative, 1.0, 0.0));
        assert!(uncertainty(Reading::Drifting, 1.0, 2.0) > uncertainty(Reading::Drifting, 1.0, 0.5));
        assert!(uncertainty(Reading::Drifting, 1.0, 99.0) <= 4.0);
    }
}
