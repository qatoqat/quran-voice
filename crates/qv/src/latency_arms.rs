//! The matrix's arms (where the posteriors come from, when each frame comes out, how messages go), the ways the place
//! shown is projected, and an onset's latency with its misses kept.
use crate::latency_gate::Gate;
use crate::latency_replay::{Display, Law};
use std::path::PathBuf;

#[derive(Clone, Copy)]
pub enum Src {
    C8,
    C4,
    /// Sliding-end proxy on chunk-8 / chunk-4 grids at lookahead R.
    S8(usize),
    S4(usize),
    /// S4R3 after a pause, chunk-8 blocks otherwise (exploratory).
    Hybrid,
    /// The run's `--post-arm` of this index.
    Post(usize),
    /// The run's `--oracle` of this index (latency_oracle), on its base arm's posteriors.
    Oracle(usize),
    /// The run's gated `--post-arm` of this index (latency_gate).
    Gated(usize),
    /// The run's `--pd` of this index (latency_pd), on its base arm's posteriors.
    Pd(usize),
}

#[derive(Clone)]
pub struct Arm {
    pub name: &'static str,
    pub src: Src,
    pub law: Law,
    /// Messages at every frame's change (at its release) instead of the block's last.
    pub frame_msgs: bool,
    /// The arm whose replay this one shares (same posteriors and release, other messages).
    pub reuse: Option<usize>,
    pub note: &'static str,
    /// The tracker's QV_X_ANT_TENT for this arm alone (`<arm>+antT`).
    pub ant_tent: bool,
    /// The blank offset `qv listen` gives the tracker for this model (`banded.json`'s `blank`; `--post-arm ..:blank=D`).
    pub blank: Option<f32>,
}

const fn arm(name: &'static str, src: Src, law: Law, frame_msgs: bool, reuse: Option<usize>, note: &'static str) -> Arm {
    Arm { name, src, law, frame_msgs, reuse, note, ant_tent: false, blank: None }
}

/// The suffix naming an arm's QV_X_ANT_TENT twin in `--arms` (tilawa.md idea 1).
pub const ANT_TENT: &str = "+antT";

const C8: Law = Law::Chunk { c: 8, late: 0 };
const C4: Law = Law::Chunk { c: 4, late: 0 };
pub const REF: usize = 1;
pub const ARMS: [Arm; 12] = [
    arm("A0", Src::C8, Law::Chunk { c: 8, late: 1 }, false, None, "c8 block, old gate (installed)"),
    arm("A1", Src::C8, C8, false, None, "c8 block (reference)"),
    arm("A2", Src::C4, C4, false, None, "c4 block"),
    arm("A3", Src::C8, C8, true, Some(1), "c8, a message per release that changed the place, at its real release"),
    arm("A4", Src::C4, C4, true, Some(2), "c4, a message per release that changed the place, at its real release"),
    arm("S8R1", Src::S8(1), Law::Frame { r: 1 }, true, None, "sliding c8 grids, R=1"),
    arm("S8R2", Src::S8(2), Law::Frame { r: 2 }, true, None, "sliding c8 grids, R=2"),
    arm("S8R3", Src::S8(3), Law::Frame { r: 3 }, true, None, "sliding c8 grids, R=3"),
    arm("S4R1", Src::S4(1), Law::Frame { r: 1 }, true, None, "sliding c4 grids, R=1"),
    arm("S4R2", Src::S4(2), Law::Frame { r: 2 }, true, None, "sliding c4 grids, R=2"),
    arm("S4R3", Src::S4(3), Law::Frame { r: 3 }, true, None, "sliding c4 grids, R=3"),
    arm("H4", Src::Hybrid, C8, false, None, "EXPLORATORY: S4R3 for 12 frames after a 240 ms pause, c8 block otherwise"),
];

/// `--post-arm NAME=DIR:R:STEP_MS`: posteriors `qv nn-post` wrote under DIR (the matrix's item names), released
/// frame by frame at lookahead R, each 40 ms frame one model step of STEP_MS (the measured streaming cost).
/// `NAME=DIR_FAST|DIR:R_FAST|R:STEP_MS:gate=..` switches between two (latency_gate); DIR and R are then the slow rows'.
/// A trailing `:blank=D` (not with a gate): the tracker's blank offset, as `qv listen` sets it from `banded.json`.
#[derive(Clone, Debug)]
pub struct PostArm {
    pub name: String,
    pub dir: PathBuf,
    pub r: usize,
    pub step_ms: f64,
    pub gate: Option<Gate>,
    pub blank: Option<f32>,
}

impl std::str::FromStr for PostArm {
    type Err = String;
    fn from_str(s: &str) -> Result<PostArm, String> {
        let bad = || format!("--post-arm {s}: NAME=DIR:R:STEP_MS[:blank=D] or NAME=DIR_FAST|DIR:R_FAST|R:STEP_MS:gate=..");
        let (s, blank) = match s.rsplit_once(":blank=") {
            Some((a, d)) => (a, Some(d.parse::<f32>().ok().filter(|d| d.is_finite() && *d >= 0.0).ok_or_else(bad)?)),
            None => (s, None),
        };
        let (head, gate) = s.rsplit_once(":gate=").map_or((s, None), |(a, g)| (a, Some(g)));
        if gate.is_some() && blank.is_some() {
            return Err(bad());
        }
        let (name, rest) = head.split_once('=').ok_or_else(bad)?;
        let (rest, step) = rest.rsplit_once(':').ok_or_else(bad)?;
        let (dir, r) = rest.rsplit_once(':').ok_or_else(bad)?;
        let step_ms = step.parse().map_err(|_| bad())?;
        let Some(g) = gate else {
            return Ok(PostArm { name: name.into(), dir: dir.into(), r: r.parse().map_err(|_| bad())?, step_ms, gate: None, blank });
        };
        let ((fd, dir), (fr, r)) = dir.split_once('|').zip(r.split_once('|')).ok_or_else(bad)?;
        let (fr, r): (usize, usize) = (fr.parse().map_err(|_| bad())?, r.parse().map_err(|_| bad())?);
        if fr >= r {
            return Err(format!("--post-arm {s}: the fast rows' R must be below the slow rows'"));
        }
        Ok(PostArm { name: name.into(), dir: dir.into(), r, step_ms, gate: Some(Gate::parse(g, fd, fr)?), blank: None })
    }
}

/// The arms a run scores: the built-in ones named in `pick` (all when empty, in ARMS' order, A1 among them), the
/// posterior-dir arms, and then each `<arm>+antT` picked (that arm's posteriors and release, the tracker's
/// QV_X_ANT_TENT on); also the reference's (A1's) index.
pub fn arms(pick: &[String], posts: &[PostArm]) -> Result<(Vec<Arm>, usize), String> {
    let (tent, pick): (Vec<String>, Vec<String>) = pick.iter().cloned().partition(|p| p.ends_with(ANT_TENT));
    let pick = &pick[..];
    if let Some(p) = pick.iter().find(|p| !ARMS.iter().any(|a| a.name == p.as_str())) {
        return Err(format!("--arms: no arm {p}"));
    }
    let chosen: Vec<usize> = (0..ARMS.len()).filter(|&k| (pick.is_empty() && tent.is_empty()) || pick.iter().any(|p| p == ARMS[k].name)).collect();
    if let Some(p) = posts.iter().enumerate().find(|(i, p)| ARMS.iter().any(|a| a.name == p.name) || posts[..*i].iter().any(|q| q.name == p.name)) {
        return Err(format!("--post-arm {}: the name is taken", p.1.name));
    }
    let mut out: Vec<Arm> = chosen.iter().map(|&k| Arm { reuse: ARMS[k].reuse.and_then(|r| chosen.iter().position(|&c| c == r)), ..ARMS[k].clone() }).collect();
    for (i, p) in posts.iter().enumerate() {
        let name: &'static str = Box::leak(p.name.clone().into_boxed_str());
        let gated = p.gate.as_ref().map_or(String::new(), |g| format!(" or {} at R={}, {}", g.fast_dir.display(), g.fast_r, g.spell()));
        let blank = p.blank.map_or(String::new(), |d| format!(", blank offset {d}"));
        let note: &'static str = Box::leak(format!("{} at R={}{gated}, {:.2} ms a frame{blank}", p.dir.display(), p.r, p.step_ms).into_boxed_str());
        let src = if p.gate.is_some() { Src::Gated(i) } else { Src::Post(i) };
        out.push(Arm { blank: p.blank, ..arm(name, src, Law::Frame { r: p.r }, true, None, note) });
    }
    for t in tent {
        let base = &t[..t.len() - ANT_TENT.len()];
        let b = out.iter().find(|a| a.name == base && !matches!(a.src, Src::Hybrid | Src::Gated(_))).ok_or_else(|| format!("--arms {t}: no arm {base} (not H4 nor a gated one) in the run"))?;
        if out.iter().any(|a| a.name == t.as_str()) {
            return Err(format!("--arms {t}: picked twice"));
        }
        let note: &'static str = Box::leak(format!("{}, the anticipated next ayah shown Tentative until the filter reaches it (QV_X_ANT_TENT)", b.note).into_boxed_str());
        let name: &'static str = Box::leak(t.clone().into_boxed_str());
        out.push(Arm { name, note, reuse: None, ant_tent: true, ..b.clone() });
    }
    let rf = out.iter().position(|a| a.name == ARMS[REF].name).ok_or("--arms must hold A1, the reference")?;
    Ok((out, rf))
}

/// How the place shown is projected (`Display`): `qv listen --fast`'s lead, a microphone listener's (the step's compute
/// in the wait, and a capture latency in ms), no lead, no lead and no display forecast. Parsed from on, mic:<ms>, off,
/// bare.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    On,
    Mic(u16),
    Off,
    Bare,
}

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Mode, String> {
        match s {
            "on" => Ok(Mode::On),
            "off" => Ok(Mode::Off),
            "bare" => Ok(Mode::Bare),
            _ => s.strip_prefix("mic:").and_then(|ms| ms.parse().ok()).map(Mode::Mic).ok_or_else(|| format!("mode {s}: on, mic:<ms>, off or bare")),
        }
    }
}

impl Mode {
    pub fn name(self) -> String {
        match self {
            Mode::On => "on".into(),
            Mode::Mic(ms) => format!("mic{ms}"),
            Mode::Off => "off".into(),
            Mode::Bare => "bare".into(),
        }
    }

    /// `compute`: the arm's model step (s), what a microphone listener waits for after the audio that closes it.
    pub fn display(self, compute: f32) -> Display {
        match self {
            Mode::On => Display::On,
            Mode::Mic(ms) => Display::Mic { compute, capture: f32::from(ms) / 1000.0 },
            Mode::Off => Display::Off,
            Mode::Bare => Display::Bare,
        }
    }
}

/// Milliseconds a miss is counted at: the 2 s searched after an onset.
pub const CAP_MS: f64 = 2000.0;

/// Onset → event: already so before the onset (no wait), after `At` ms, or not within 2 s.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Lat {
    Pre,
    At(f64),
    Miss,
}

impl Lat {
    /// `t` (s) of the event after onset `o` (s).
    pub fn of(t: Option<f64>, pre: bool, o: f64) -> Lat {
        match t {
            _ if pre => Lat::Pre,
            Some(t) => Lat::At((t - o) * 1000.0),
            None => Lat::Miss,
        }
    }

    /// Every onset counted: before it 0, a miss at 2 s.
    pub fn ms(self) -> f64 {
        match self {
            Lat::Pre => 0.0,
            Lat::At(x) => x,
            Lat::Miss => CAP_MS,
        }
    }

    pub fn found(self) -> Option<f64> {
        if let Lat::At(x) = self { Some(x) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misses_count_at_two_seconds_and_early_ones_at_zero() {
        assert_eq!(Lat::of(Some(1.25), false, 1.0), Lat::At(250.0));
        assert_eq!(Lat::of(Some(1.25), true, 1.0).ms(), 0.0);
        assert_eq!(Lat::of(None, false, 1.0).ms(), CAP_MS);
        assert_eq!(Lat::Miss.found(), None);
        let mic: Mode = "mic:20".parse().unwrap();
        assert_eq!((mic.name(), mic.display(0.004)), ("mic20".to_string(), Display::Mic { compute: 0.004, capture: 0.02 }));
        assert!("mic".parse::<Mode>().is_err() && "bare".parse::<Mode>() == Ok(Mode::Bare));
        assert_eq!(ARMS[REF].name, "A1");
        assert!(ARMS.iter().all(|a| a.reuse.is_none_or(|r| ARMS[r].reuse.is_none())));
    }

    #[test]
    fn picked_arms_keep_their_reuse_and_posterior_arms_follow() {
        let p: PostArm = "X6R1=/a/b:c:1:2.5".parse().unwrap();
        assert_eq!((p.name.as_str(), p.dir.to_str().unwrap(), p.r, p.step_ms), ("X6R1", "/a/b:c", 1, 2.5));
        let (a, rf) = arms(&["S4R3".into(), "A3".into(), "A1".into()], &[p]).unwrap();
        let names: Vec<&str> = a.iter().map(|a| a.name).collect();
        assert_eq!((names, rf), (vec!["A1", "A3", "S4R3", "X6R1"], 0));
        assert_eq!((a[1].reuse, a[3].reuse), (Some(0), None));
        assert!(matches!((a[3].src, a[3].law), (Src::Post(0), Law::Frame { r: 1 })));
        assert!(arms(&["A3".into()], &[]).is_err() && arms(&["Z".into()], &[]).is_err());
        assert_eq!(arms(&[], &[]).unwrap().0.len(), ARMS.len());
        let q: PostArm = "X6R1=/c:1:0.9".parse().unwrap();
        assert!(arms(&[], &[q.clone(), q]).is_err() && arms(&[], &["A2=/c:1:1".parse().unwrap()]).is_err(), "names are unique");
        let g: PostArm = "X7G=/p/r0|/p/r1:0|1:1.7:gate=0.9,3,1,lp".parse().unwrap();
        let want = Gate { fast_dir: "/p/r0".into(), fast_r: 0, tau: 0.9, hyst: 3, quiet: 1, paused: true };
        assert_eq!((g.dir.to_str().unwrap(), g.r, g.step_ms, g.gate.as_ref()), ("/p/r1", 1, 1.7, Some(&want)));
        let t = arms(&["A1".into(), "A1+antT".into()], &[]).unwrap().0;
        assert_eq!(t.iter().map(|a| (a.name, a.ant_tent)).collect::<Vec<_>>(), vec![("A1", false), ("A1+antT", true)]);
        assert!(matches!((t[1].src, t[1].law, t[1].reuse), (Src::C8, Law::Chunk { c: 8, late: 0 }, None)));
        assert!(arms(&["A1+antT".into()], &[]).is_err() && arms(&["A1".into(), "H4".into(), "H4+antT".into()], &[]).is_err());
        let a = arms(&["A1".into()], &[g]).unwrap().0;
        assert!(matches!((a[1].src, a[1].law), (Src::Gated(0), Law::Frame { r: 1 })));
        let b: PostArm = "X7R1=/a/b:1:0.854:blank=1.5".parse().unwrap();
        assert_eq!((b.dir.to_str().unwrap(), b.r, b.step_ms, b.blank), ("/a/b", 1, 0.854, Some(1.5)));
        let a = arms(&["A1".into(), "X7R1+antT".into()], &[b]).unwrap().0;
        assert_eq!(a.iter().map(|a| (a.name, a.blank, a.ant_tent)).collect::<Vec<_>>(), vec![("A1", None, false), ("X7R1", Some(1.5), false), ("X7R1+antT", Some(1.5), true)]);
        for bad in ["X=/a:1:1:blank=", "X=/a:1:1:blank=-1", "X=/a:1:1:blank=x", "G=/a|/b:0|1:1:gate=0.5:blank=1"] {
            assert!(bad.parse::<PostArm>().is_err(), "{bad}");
        }
        let d: PostArm = "G=/a|/b:0|2:1:gate=0.5".parse().unwrap();
        assert_eq!(d.gate.map(|g| (g.hyst, g.quiet, g.paused)), Some((3, 1, false)));
        for bad in ["G=/a:0|1:1:gate=0.5", "G=/a|/b:1|1:1:gate=0.5", "G=/a|/b:0|1:1:gate=x", "G=/a|/b:0|1:1:gate=0.5,3,1,p", "G=/a|/b:0|1:1"] {
            assert!(bad.parse::<PostArm>().is_err(), "{bad}");
        }
    }
}
