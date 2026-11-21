//! The plan played plainly (DESIGN §34): how a client is meant to read the tracker's plans, and what `qv bench-hold`
//! and the engine's replay score them by. No smoothing: a display follower glides; this is the reference it is
//! judged against.
//!
//! The position is the plan at its clock, which runs only while the place is Locked and the voice band is present;
//! never past the evidenced letter's end by more than half a word, nor the ayah's end; at a word's end it waits once
//! the evidence is stale; a plan whose voice has been gone 0.2 s (after the 0.2 s presence carries) is not resumed:
//! a short breath before a restart did not resume one. A new plan that puts the reader back inside the word drawn is
//! waited for rather than stepped back to. Paused holds the place. A message without a plan (an anticipated ayah
//! start, Tentative, Drifting) moves nothing while the voice is absent: a guess or a dead reckoning in a pause is no
//! evidence. With the voice, Drifting is followed forward, and a plan-less place within half a word of the drawn one
//! keeps the drawn one, with the plan waiting: the two are on different scales (a plan's `now` is the reader's place
//! when shown, a pointer's the middle of its letter).

use crate::State;
use crate::plan::Plan;
use crate::presence::Presence;

/// Frames presence is carried past the last loud one (0.2 s); evidence older than `FRESH` waits at a word's end; a
/// voice gone `EXPIRE` drops the plan's remaining flow; how far past the evidenced letter a plan may run.
const CARRY: u32 = 5;
const FRESH: f32 = 0.55;
const EXPIRE: f32 = 0.2;
const MAX_AHEAD: f32 = 0.5;

pub struct Player {
    presence: Presence,
    present: bool,
    /// The plan being played and when its message was shown; its clock (s of flow played), the voice's absence (s).
    plan: Option<(Plan, f64)>,
    clock: f32,
    absent: f32,
    expired: bool,
    x: f32,
    state: State,
    end: f32,
    /// Where the pointer waits for a new plan that put the reader back inside its word.
    floor: Option<f32>,
    /// The last pointer had no plan: the one being played waits.
    frozen: bool,
}

impl Default for Player {
    fn default() -> Self {
        Player {
            presence: Presence::new(0.35, CARRY, 0.0),
            present: true,
            plan: None,
            clock: 0.0,
            absent: 0.0,
            expired: false,
            x: f32::NAN,
            state: State::Searching,
            end: f32::INFINITY,
            floor: None,
            frozen: false,
        }
    }
}

impl Player {
    /// A 40 ms frame's voice-band level (`qv_audio::level::voice`, nats), as it reaches the display.
    pub fn voice(&mut self, v: f32) {
        self.present = self.presence.push(v);
    }

    /// A pointer message shown at `now`: its state (`None`: nothing to show, Searching or a formula), where today's
    /// clients put it (`target`: its letter's middle), its plan, and the end of its ayah (words).
    pub fn pointer(&mut self, now: f64, state: Option<State>, target: f32, plan: Option<&Plan>, end: f32) {
        let Some(state) = state else {
            (self.x, self.plan, self.state, self.floor) = (f32::NAN, None, State::Searching, None);
            return;
        };
        (self.state, self.end, self.frozen) = (state, end, plan.is_none());
        let near = (target - self.x).abs() <= MAX_AHEAD;
        match (plan, state) {
            (_, State::Paused) => {}
            (Some(p), State::Locked) => self.start(p, now),
            _ if !self.present => {}
            (_, State::Drifting) if target < self.x && near => {}
            (_, State::Drifting) => (self.x, self.plan, self.floor) = (target, None, None),
            _ if near => {}
            _ => (self.x, self.plan, self.floor) = (target, None, None),
        }
    }

    /// A plan alone (the top got further while the place shown stayed), shown at `now`.
    pub fn replan(&mut self, now: f64, plan: &Plan, end: f32) {
        (self.end, self.frozen) = (end, false);
        self.start(plan, now);
    }

    fn start(&mut self, p: &Plan, now: f64) {
        if self.plan.as_ref().is_some_and(|(q, _)| q.seq == p.seq) {
            return;
        }
        (self.clock, self.absent, self.expired) = (0.0, 0.0, false);
        let x = p.now.min(self.end);
        let word = |x: f32| (x + 1e-6).floor();
        self.floor = (x < self.x && word(x) == word(self.x)).then_some(self.x);
        self.x = x.max(self.floor.unwrap_or(x));
        self.plan = Some((p.clone(), now));
    }

    /// The drawn position at `now`, `dt` s after the last tick (NaN: hidden).
    pub fn tick(&mut self, now: f64, dt: f32) -> f32 {
        let Some((p, at)) = self.plan.as_ref().filter(|_| self.state == State::Locked && !self.frozen) else { return self.x };
        self.absent = if self.present { 0.0 } else { self.absent + dt };
        self.expired |= self.absent >= EXPIRE;
        if self.present && !self.expired {
            self.clock += dt;
        }
        let mut pos = p.position(self.clock).min(p.ev_end + MAX_AHEAD).min(self.end);
        let ev = p.ev.0 as f32;
        if p.age + (now - at) as f32 > FRESH && self.x < ev + 0.96 {
            pos = pos.min(ev + 0.95);
        }
        if let Some(f) = self.floor {
            if pos < f {
                pos = f;
            } else {
                self.floor = None;
            }
        }
        self.x = pos;
        self.x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The voice band as a reader sounds it (a consonant at the floor in every third frame), and a pause.
    fn reading(pl: &mut Player, frames: usize) {
        for f in 0..frames {
            pl.voice(if f % 3 != 0 { 2.0 } else { -3.0 });
        }
    }

    fn pause(pl: &mut Player, frames: usize) {
        for _ in 0..frames {
            pl.voice(-3.0);
        }
    }

    #[test]
    fn without_a_plan_nothing_moves_in_a_pause() {
        let mut pl = Player::default();
        reading(&mut pl, 300);
        pl.pointer(1.0, Some(State::Locked), 10.5, None, 20.95);
        assert_eq!(pl.tick(1.0, 0.016), 10.5);
        pause(&mut pl, 10);
        pl.pointer(1.4, Some(State::Drifting), 11.5, None, 20.95);
        assert_eq!(pl.tick(1.4, 0.016), 10.5, "a dead reckoning in a pause");
        pl.pointer(1.7, Some(State::Locked), 12.5, None, 20.95);
        assert_eq!(pl.tick(1.7, 0.016), 10.5, "an anticipated ayah start in a pause");
        reading(&mut pl, 3);
        pl.pointer(2.0, Some(State::Drifting), 11.5, None, 20.95);
        assert_eq!(pl.tick(2.0, 0.016), 11.5, "Drifting with the voice, in its steps");
        pl.pointer(2.3, Some(State::Tentative), 11.8, None, 20.95);
        assert_eq!(pl.tick(2.3, 0.016), 11.5, "a Tentative place near the drawn one keeps it");
        pl.pointer(2.6, Some(State::Tentative), 14.5, None, 20.95);
        assert_eq!(pl.tick(2.6, 0.016), 14.5, "but not one further than half a word");
        pl.pointer(2.9, None, 14.5, None, 20.95);
        assert!(pl.tick(2.9, 0.016).is_nan(), "Searching hides it");
    }

    #[test]
    fn a_plan_is_played_while_the_voice_lasts() {
        let mut pl = Player::default();
        reading(&mut pl, 300);
        let plan = Plan { seq: 1, age: 0.1, ev: (10, 1), ev_end: 10.5, now: 10.4, knots: vec![(0.2, 0.2), (0.4, 0.2)], hold: None };
        pl.pointer(1.0, Some(State::Locked), 10.45, Some(&plan), 20.95);
        let (mut t, mut x) = (1.0, 0.0);
        for _ in 0..6 {
            t += 1.0 / 60.0;
            x = pl.tick(t, 1.0 / 60.0);
        }
        assert!((x - 10.5).abs() < 0.02, "0.1 s along: {x}");
        pause(&mut pl, 10);
        let held = pl.tick(t, 0.0);
        for _ in 0..30 {
            t += 1.0 / 60.0;
            x = pl.tick(t, 1.0 / 60.0);
        }
        assert_eq!(x, held, "no voice, no flow");
        pl.replan(t, &Plan { seq: 1, now: 9.0, ..plan.clone() }, 20.95);
        assert_eq!(pl.tick(t, 0.0), held, "the same seq again is no news");
        pl.pointer(t, Some(State::Paused), 10.45, None, 20.95);
        assert_eq!(pl.tick(t + 0.5, 0.5), held, "Paused holds the place");
    }

    #[test]
    fn a_new_plan_behind_inside_the_word_is_waited_for() {
        let mut pl = Player::default();
        reading(&mut pl, 300);
        let plan = Plan { seq: 1, age: 0.1, ev: (10, 1), ev_end: 10.5, now: 10.6, knots: vec![], hold: None };
        pl.pointer(1.0, Some(State::Locked), 10.45, Some(&plan), 20.95);
        assert_eq!(pl.tick(1.0, 0.0), 10.6);
        pl.replan(1.1, &Plan { seq: 2, now: 10.45, knots: vec![(0.3, 0.3)], ..plan.clone() }, 20.95);
        assert_eq!(pl.tick(1.1, 0.1), 10.6, "not back to 10.5");
        let x = pl.tick(1.4, 0.3);
        assert!((x - 10.75).abs() < 1e-4, "on with the new plan once it is past: {x}");
        pl.replan(1.5, &Plan { seq: 3, now: 9.9, ev: (9, 3), ev_end: 9.95, ..plan.clone() }, 20.95);
        assert_eq!(pl.tick(1.5, 0.0), 9.9, "a plan in the word before is shown");
    }
}
