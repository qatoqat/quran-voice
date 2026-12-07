//! Test-only hooks for the latency bench's oracle arms (docs/latency/prompted/plan.md §2c), compiled only with the
//! `oracle` feature; no listener calls them. A hook is set before a frame and acts only at the tracker's own events:
//! the landing where its jump lands (its onset, or Searching), the veto where it would show Locked. Each lasts for the
//! next frame, the escape for its frames.
use crate::{Chain, State, Tracker};

/// Jump mass of an escape: Searching's.
const ESCAPE_LT: f32 = 0.05;

#[derive(Default)]
pub(crate) struct Hooks {
    landing: Option<(Vec<(usize, f32)>, f32)>,
    veto: Option<(u32, u32)>,
    escape: u32,
    out: Events,
}

/// What the last frame's hooks did.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Events {
    pub landed: bool,
    pub vetoed: bool,
    pub escaping: bool,
}

impl Hooks {
    pub(crate) fn begin(&mut self) {
        self.out = Events::default();
    }

    pub(crate) fn end(&mut self) {
        self.landing = None;
        self.veto = None;
    }

    /// The frame's jump mass under an escape.
    pub(crate) fn lt(&mut self, lt: f32) -> f32 {
        if self.escape == 0 {
            return lt;
        }
        self.escape -= 1;
        self.out.escaping = true;
        lt.max(ESCAPE_LT)
    }

    /// Where a jump of mass `lt` lands (`js`, the tracker's own) when the frame `lands`: `mu` of it moved to the hook's
    /// places. Returns the share the global landing keeps.
    pub(crate) fn land(&mut self, js: &mut Vec<(usize, f32)>, lt: f32, lands: bool) -> f32 {
        let Some((to, mu)) = self.landing.take().filter(|_| lands) else { return 1.0 };
        js.iter_mut().for_each(|x| x.1 *= 1.0 - mu);
        js.extend(to.iter().map(|&(p, w)| (p, lt * mu * w)));
        self.out.landed = true;
        1.0 - mu
    }

    /// Locked on top word `w`: held at Tentative outside the hook's words, the formulas aside (a basmala read as
    /// 1:1 included).
    pub(crate) fn veto(&mut self, state: State, ch: &Chain, w: u32) -> State {
        let l = ch.loc[w as usize];
        let outside = self.veto.is_some_and(|(lo, hi)| !(lo..=hi).contains(&w)) && l.0 != 0 && (l.0, l.1) != (1, 1);
        if outside && state == State::Locked {
            self.out.vetoed = true;
            State::Tentative
        } else {
            state
        }
    }
}

impl Tracker {
    /// The next frame's jump, if it lands (at the tracker's onset or while Searching), moves `mu` of its mass (the
    /// global share included) to `to`: chain positions with weights summing to 1.
    pub fn set_landing(&mut self, to: Vec<(usize, f32)>, mu: f32) {
        self.hooks.landing = Some((to, mu.clamp(0.0, 1.0)));
    }

    /// The next frame, a Locked state whose top word (that frame's) is outside `ok` (first and last word; formulas
    /// aside) is held at Tentative.
    pub fn set_lock_veto(&mut self, ok: Option<(u32, u32)>) {
        self.hooks.veto = ok;
    }

    /// The next `frames` frames jump with at least Searching's mass (0.05).
    pub fn set_escape(&mut self, frames: u32) {
        self.hooks.escape = frames;
    }

    pub fn oracle_events(&self) -> Events {
        self.hooks.out
    }

    /// An escape is under way.
    pub fn escaping(&self) -> bool {
        self.hooks.escape > 0
    }

    /// The filter's state after the last frame (None before the first).
    pub fn state(&self) -> Option<State> {
        self.state
    }

    /// The next voiced frame is an onset after a pause (8 frames of silence).
    pub fn after_pause(&self) -> bool {
        self.silent_frames >= 8
    }

    /// An onset may fire on the next voiced frame: 8 frames of silence, or a gap armed it.
    pub fn onset_pending(&self) -> bool {
        self.silent_frames >= 8 || self.armed || self.fire
    }
}

#[cfg(test)]
mod tests;
