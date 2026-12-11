//! The tracker's side of M1 (`pd`): its switches, outputs and the hooks `push_frame` calls.
use super::pd::{Decision, Engine, Events, Opts};
use super::{Hyp, K_OPEN, Kind, Set};
use crate::{State, Tracker};

impl Tracker {
    /// M1's uses from now on (all off: none), in place of QV_X_HYP_LAND/VETO/LOST/ESCAPE's.
    pub fn set_pd(&mut self, o: Opts) {
        self.pd = o.on().then(|| Box::new(Engine::new(o)));
    }

    /// No window of H explains the last session's audio (QV_X_HYP_LOST): the place shown is held at Tentative.
    pub fn lost(&self) -> bool {
        self.pd.as_ref().is_some_and(|e| e.lost && !e.opts.dry)
    }

    pub fn pd_events(&self) -> Events {
        self.pd.as_ref().map_or_else(Events::default, |e| e.events)
    }

    /// The sessions decided at the last frame.
    pub fn pd_decisions(&self) -> &[Decision] {
        self.pd.as_ref().map_or(&[], |e| &e.decisions)
    }

    /// Before anything was Locked: the top and the filter's other modes.
    pub(crate) fn cold_set(&self, out: &mut Vec<Hyp>) {
        let mut set = Set { ch: &self.chain, ctx: &self.ctx, out, cap: K_OPEN, formula: true };
        set.add(Kind::Cont, self.top);
        for p in self.modes(self.top) {
            set.add(Kind::Mode, p);
        }
    }

    pub(crate) fn pd_begin(&mut self, row: &[f32]) {
        if let Some(mut e) = self.pd.take() {
            e.frame(self, row);
            self.pd = Some(e);
        }
    }

    pub(crate) fn pd_lt(&mut self, lt: f32) -> f32 {
        self.pd.as_mut().map_or(lt, |e| e.lt(lt))
    }

    pub(crate) fn pd_cap(&mut self, state: State) -> State {
        self.pd.as_mut().map_or(state, |e| e.cap(state))
    }

    /// After the frame's normalisation: `mu` of the mass moved to the landing decided.
    pub(crate) fn pd_land(&mut self) {
        let Some(e) = self.pd.as_mut().filter(|e| !e.land.is_empty() && !e.opts.dry) else { return };
        let mu = e.opts.land.map_or(0.0, |l| l.mu);
        let to = std::mem::take(&mut e.land);
        for a in &mut self.alpha {
            let v = *a * (1.0 - mu);
            *a = if v < 1e-30 { 0.0 } else { v };
        }
        for (p, w) in to {
            self.alpha[p] += mu * w;
        }
        self.rescan();
    }
}
