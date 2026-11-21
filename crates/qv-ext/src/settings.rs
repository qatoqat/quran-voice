//! User settings, stored in `chrome.storage.local` under one key. The pointer follows quran-dx's
//! reading pointer (shape, colour, size in tenths of a line's height, opacity, trail, blur, glow,
//! shrink with speed); the accuracy range is a rounded rectangle around the words the tracker could
//! be on; motion sets the easing curve, glide time, fade-back distance, far jump, how far it may run
//! ahead and how long it waits. Stored values are clamped on load, so a bad value never reaches the page.
pub use qv_motion::{Motion, Range, color};
use qv_motion::Params;
#[cfg(test)]
use qv_motion::Curve;
use serde::{Deserialize, Serialize};

pub const KEY: &str = "qv-settings";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shape {
    /// A filled disc.
    #[default]
    Circle,
    /// An outline.
    Ring,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pointer {
    pub enabled: bool,
    pub shape: Shape,
    /// `#rrggbb`.
    pub color: String,
    /// Diameter in tenths of the text size (8: from the baseline to the top of the letters), 2..=20.
    pub size: u8,
    /// A ring's line, px, 1..=20.
    pub ring: u8,
    /// Centre above the baseline in tenths of the text size (2: between the baseline and the head of
    /// a fa), 0..=10.
    pub lift: u8,
    /// Percent, 5..=100.
    pub opacity: u8,
    /// Fading copies that follow it, 0..=10.
    pub trail: u8,
    /// How far those copies fall behind, 1..=10.
    pub trail_distance: u8,
    /// Softness of its edge, 0..=10.
    pub blur: u8,
    /// How much the text under it is intensified, 0..=10.
    pub glow: u8,
    /// How much it shrinks while moving fast, 0..=10.
    pub shrink: u8,
}

impl Default for Pointer {
    fn default() -> Self {
        Self { enabled: true, shape: Shape::Ring, color: "#ff8c00".into(), size: 8, ring: 10, lift: 2, opacity: 90, trail: 0, trail_distance: 5, blur: 0, glow: 0, shrink: 0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub pointer: Pointer,
    pub range: Range,
    pub motion: Motion,
    /// Show the tracker's readout (Alt+Shift+D).
    pub debug: bool,
    /// Keep the word being read on screen.
    pub auto_scroll: bool,
    /// Stop listening when the reader closes with ṣadaqa-llāhu-l-ʿaẓīm (or ṣadaqa-llāhu-l-ʿaliyyu-l-ʿaẓīm).
    pub stop_on_closing: bool,
    /// Engine chosen in the Listen bar: "qv", "tilawa" or "native".
    pub engine: String,
    /// Settings layout: 2 = the pointer sized by the text (stored settings before it get its new look).
    /// Missing in older stored settings, so it reads 0 there, not the current default.
    #[serde(default)]
    pub version: u8,
}

impl Default for Settings {
    fn default() -> Self {
        Self { pointer: Pointer::default(), range: Range::default(), motion: Motion::default(), debug: true, auto_scroll: true, stop_on_closing: true, engine: "qv".into(), version: 2 }
    }
}

impl Settings {
    /// Parses stored JSON, falling back to defaults field by field; then clamps everything.
    pub fn from_json(s: &str) -> Settings {
        let mut out: Settings = serde_json::from_str(s).unwrap_or_default();
        // Before version 2 the pointer was sized by the line and the range was taller: both take the
        // new look (a ring around the letters, a faint range), and the shorter run-ahead.
        if out.version < 2 {
            out.pointer = Pointer::default();
            out.range = Range::default();
            if out.motion.max_ahead == 8 {
                out.motion.max_ahead = Motion::default().max_ahead;
            }
            out.version = 2;
        }
        out.sanitize();
        out
    }

    pub fn sanitize(&mut self) {
        let dp = Pointer::default();
        let p = &mut self.pointer;
        p.color = color(&p.color).unwrap_or(dp.color);
        p.size = p.size.clamp(2, 20);
        p.ring = p.ring.clamp(1, 20);
        p.lift = p.lift.min(10);
        p.opacity = p.opacity.clamp(5, 100);
        p.trail = p.trail.min(10);
        p.trail_distance = p.trail_distance.clamp(1, 10);
        p.blur = p.blur.min(10);
        p.glow = p.glow.min(10);
        p.shrink = p.shrink.min(10);
        self.range.sanitize();
        self.motion.sanitize();
        if !["qv", "tilawa", "native"].contains(&self.engine.as_str()) {
            self.engine = "qv".into();
        }
    }

    pub fn params(&self) -> Params {
        self.motion.params()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_round_trip_and_match_the_motion_defaults() {
        let s = Settings::default();
        assert_eq!(Settings::from_json(&s.to_json()), s);
        assert_eq!(s.params(), Params::default());
    }

    #[test]
    fn bad_stored_values_are_clamped_or_replaced() {
        let s = Settings::from_json(r##"{"version":2,"pointer":{"size":99,"color":"red","opacity":0},"range":{"roundness":90,"color":"#ABCDEF"},"motion":{"glide_ms":1,"curve":"Linear"},"engine":"x"}"##);
        assert_eq!((s.pointer.size, s.pointer.opacity, s.pointer.color.as_str()), (20, 5, "#ff8c00"));
        assert_eq!((s.range.roundness, s.range.color.as_str()), (50, "#abcdef"));
        assert_eq!((s.motion.glide_ms, s.motion.curve), (60, Curve::Linear));
        assert_eq!(s.engine, "qv");
        assert_eq!(s.pointer.trail_distance, Pointer::default().trail_distance);
    }

    #[test]
    fn unreadable_json_gives_defaults() {
        assert_eq!(Settings::from_json("not json"), Settings::default());
    }

    #[test]
    fn settings_from_before_version_2_take_the_new_pointer_look() {
        let s = Settings::from_json(r##"{"pointer":{"size":3,"shape":"Circle","color":"#123456"},"range":{"size":12,"opacity":18},"motion":{"max_ahead":8,"glide_ms":400}}"##);
        assert_eq!((s.pointer.shape, s.pointer.size, s.pointer.ring), (Shape::Ring, 8, 10));
        assert_eq!((s.range.size, s.range.opacity, s.range.border), (8, 10, 0));
        assert_eq!((s.motion.max_ahead, s.motion.glide_ms), (5, 400), "only the old run-ahead default moves");
        assert_eq!(s.version, 2);
    }
}
