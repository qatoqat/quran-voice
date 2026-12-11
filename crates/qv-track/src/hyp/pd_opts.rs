//! M1's switches (docs/latency/round1.md, step 4), each off by default: QV_X_HYP_LAND=MU,MARGIN,FILL,MIN,PEN[,cold],
//! QV_X_HYP_VETO=TAU,K, QV_X_HYP_LOST=TAU, QV_X_HYP_ESCAPE=THETA; QV_X_HYP_SESS=EVERY,FRAMES,SKIP,LEN sets the
//! sessions they read, QV_X_HYP_DRY=1 scores and decides without acting. The harness spells the same as
//! `land@0.5,3+veto@4,3+lost@-0.4+escape@1+sess@5,25,3,24+dry` (left-out numbers keep their defaults).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Land {
    /// Share of the mass moved, total-score margin over the runner-up (nats), per-frame score over filler, frames
    /// before a decision, filler cost of a frame with a phone before the reader enters.
    pub mu: f32,
    pub margin: f32,
    pub fill: f32,
    pub min: usize,
    pub pen: f32,
    /// Also before anything was Locked (H: the top and the filter's modes).
    pub cold: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Veto {
    /// A distinct window beats the top's by TAU nats in K decisions in a row.
    pub tau: f32,
    pub k: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sess {
    /// A follow session starts every EVERY frames, scores FRAMES frames, enters past up to SKIP required units, over
    /// LEN chain positions.
    pub every: u32,
    pub frames: usize,
    pub skip: usize,
    pub len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Opts {
    pub land: Option<Land>,
    pub veto: Option<Veto>,
    /// Lost: no window's per-frame score beats filler by TAU over a session.
    pub lost: Option<f32>,
    /// Escape: the best window's per-frame score falls below −THETA.
    pub escape: Option<f32>,
    pub sess: Option<Sess>,
    pub dry: bool,
}

const LAND: Land = Land { mu: 0.5, margin: 3.0, fill: -0.2, min: 6, pen: 0.0, cold: false };
const VETO: Veto = Veto { tau: 3.0, k: 3 };
pub const SESS: Sess = Sess { every: 5, frames: 25, skip: 3, len: 24 };

fn nums(s: &str) -> Result<Vec<f32>, String> {
    s.split(',').filter(|x| !x.is_empty() && *x != "cold").map(|x| x.parse::<f32>().map_err(|_| format!("{x}: a number"))).collect()
}

fn set(v: &[f32], k: usize, into: &mut f32) {
    if let Some(&x) = v.get(k) {
        *into = x;
    }
}

impl Opts {
    pub fn on(&self) -> bool {
        self.land.is_some() || self.veto.is_some() || self.lost.is_some() || self.escape.is_some()
    }

    pub fn sess(&self) -> Sess {
        self.sess.unwrap_or(SESS)
    }

    /// Whether follow sessions run (the veto, lost and the escape read them).
    pub fn follows(&self) -> bool {
        self.veto.is_some() || self.lost.is_some() || self.escape.is_some()
    }

    pub fn from_env() -> Self {
        let mut s = Vec::new();
        for (k, name) in [("QV_X_HYP_LAND", "land"), ("QV_X_HYP_VETO", "veto"), ("QV_X_HYP_LOST", "lost"), ("QV_X_HYP_ESCAPE", "escape"), ("QV_X_HYP_SESS", "sess")] {
            if let Ok(v) = std::env::var(k) {
                s.push(format!("{name}@{v}"));
            }
        }
        if std::env::var("QV_X_HYP_DRY").is_ok_and(|v| v != "0") {
            s.push("dry".into());
        }
        s.join("+").parse().unwrap_or_else(|e| panic!("QV_X_HYP_*: {e}"))
    }
}

impl std::str::FromStr for Opts {
    type Err = String;
    fn from_str(s: &str) -> Result<Opts, String> {
        let mut o = Opts::default();
        for part in s.split('+').filter(|p| !p.is_empty() && *p != "off") {
            let (name, args) = part.split_once('@').unwrap_or((part, ""));
            let v = nums(args)?;
            match name {
                "land" => {
                    let mut l = Land { cold: args.split(',').any(|x| x == "cold"), ..LAND };
                    let mut min = l.min as f32;
                    for (k, f) in [&mut l.mu, &mut l.margin, &mut l.fill, &mut min, &mut l.pen].into_iter().enumerate() {
                        set(&v, k, f);
                    }
                    l.min = min as usize;
                    o.land = Some(l);
                }
                "veto" => {
                    let (mut tau, mut k) = (VETO.tau, VETO.k as f32);
                    set(&v, 0, &mut tau);
                    set(&v, 1, &mut k);
                    o.veto = Some(Veto { tau, k: k as u32 });
                }
                "lost" => o.lost = Some(v.first().copied().unwrap_or(-0.4)),
                "escape" => o.escape = Some(v.first().copied().unwrap_or(1.0)),
                "sess" => {
                    let mut x = [SESS.every as f32, SESS.frames as f32, SESS.skip as f32, SESS.len as f32];
                    for (k, f) in x.iter_mut().enumerate() {
                        set(&v, k, f);
                    }
                    o.sess = Some(Sess { every: x[0].max(1.0) as u32, frames: (x[1] as usize).clamp(2, super::W), skip: x[2] as usize, len: (x[3] as usize).max(1) });
                }
                "dry" => o.dry = true,
                x => return Err(format!("{x}: land, veto, lost, escape, sess or dry")),
            }
        }
        Ok(o)
    }
}

impl std::fmt::Display for Opts {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let mut p = Vec::new();
        if let Some(l) = self.land {
            p.push(format!("land@{},{},{},{},{}{}", l.mu, l.margin, l.fill, l.min, l.pen, if l.cold { ",cold" } else { "" }));
        }
        if let Some(v) = self.veto {
            p.push(format!("veto@{},{}", v.tau, v.k));
        }
        p.extend(self.lost.map(|t| format!("lost@{t}")));
        p.extend(self.escape.map(|t| format!("escape@{t}")));
        p.extend(self.sess.map(|s| format!("sess@{},{},{},{}", s.every, s.frames, s.skip, s.len)));
        if self.dry {
            p.push("dry".into());
        }
        f.write_str(&if p.is_empty() { "off".into() } else { p.join("+") })
    }
}
