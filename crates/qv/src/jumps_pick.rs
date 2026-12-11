//! The jumps set's readings (docs/latency/jumps.md): whole ayahs of one surah read in order, one ayah-level jump at an
//! ayah boundary or none. Chosen from the chain alone: an ayah's opening is its first 12 units' context hash, its
//! sound the hash of every required unit; no text is made.
use crate::data::Rng;
use qv_track::Chain;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Jump {
    Skip1,
    Skip2,
    Repeat,
    Back,
    Similar,
    Far,
    Null,
}

pub const JUMPS: [Jump; 7] = [Jump::Skip1, Jump::Skip2, Jump::Repeat, Jump::Back, Jump::Similar, Jump::Far, Jump::Null];

impl Jump {
    pub fn name(self) -> &'static str {
        ["skip1", "skip2", "repeat", "back", "similar", "far", "null"][self as usize]
    }
}

/// A reading: the ayahs in the order read, and the index of the first after the jump (None: a null control).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub jump: Jump,
    pub ayahs: Vec<(u16, u16)>,
    pub at: Option<usize>,
}

/// Openings shared with an ayah 12 units in, and how long an ayah is (required units).
pub struct Ayahs {
    open: BTreeMap<(u16, u16), u64>,
    sound: BTreeMap<(u16, u16), u64>,
    units: BTreeMap<(u16, u16), usize>,
    count: BTreeMap<u16, u16>,
}

/// An opening's length (units).
const OPEN: usize = 12;
/// A far jump goes 10–40 ayahs (a neighbouring passage of the surah); a similar ayah this close is preferred (a neighbouring passage).
const FAR: u16 = 10;
const FAR_MAX: u16 = 40;
const NEAR: u16 = 20;

/// The ayahs either side of a reading's jump (a null's first): no two readings of a kind share one.
fn marks(p: &Plan) -> [(u16, u16); 2] {
    p.at.map_or([p.ayahs[0]; 2], |at| [p.ayahs[at - 1], p.ayahs[at]])
}

/// How far a reading jumps (ayahs).
fn span(p: &Plan) -> u16 {
    p.at.map_or(0, |at| p.ayahs[at].1.abs_diff(p.ayahs[at - 1].1))
}

impl Ayahs {
    pub fn new(chain: &Chain) -> Ayahs {
        let ctx = chain.context_hashes();
        let (mut open, mut sound, mut units, mut count) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for (v, &w) in chain.verse_first_word.iter().enumerate() {
            let (s, a, _) = chain.loc[w as usize];
            let end = chain.verse_first_word.get(v + 1).map_or(chain.unit.len(), |&n| chain.word_start.get(n as usize).map_or(chain.unit.len(), |&x| x as usize));
            let from = chain.word_start[w as usize] as usize;
            if s == 0 || end <= from {
                continue;
            }
            let req: Vec<u8> = (from..end).filter(|&j| !chain.opt[j]).map(|j| chain.unit[j]).collect();
            if end - from >= OPEN {
                open.insert((s, a), ctx[from + OPEN - 1]);
            }
            sound.insert((s, a), req.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &u| (h ^ u64::from(u)).wrapping_mul(0x100_0000_01b3)));
            units.insert((s, a), req.len());
            count.entry(s).and_modify(|c: &mut u16| *c = (*c).max(a)).or_insert(a);
        }
        Ayahs { open, sound, units, count }
    }

    /// Same opening, a different ayah (not one recited identically).
    pub fn similar(&self, x: (u16, u16), y: (u16, u16)) -> bool {
        x != y && self.open.get(&x).is_some_and(|o| self.open.get(&y) == Some(o)) && self.sound.get(&x) != self.sound.get(&y)
    }

    /// Recited exactly as another ayah of its surah (a refrain): which of them is read, the audio cannot show.
    pub fn refrain(&self, x: (u16, u16)) -> bool {
        let h = self.sound.get(&x);
        h.is_some() && self.sound.range((x.0, 0)..=(x.0, u16::MAX)).any(|(k, s)| *k != x && Some(s) == h)
    }

    fn opens_alike(&self, x: (u16, u16), y: (u16, u16)) -> bool {
        self.open.get(&x).is_some_and(|o| self.open.get(&y) == Some(o))
    }

    /// Ayahs `a..=b` of surah `s` exist, none is a surah's first (its basmala) and none is over `max` units.
    fn ok(&self, s: u16, a: u16, b: u16, max: usize) -> bool {
        a >= 2 && b <= self.count.get(&s).copied().unwrap_or(0) && (a..=b).all(|x| self.units.get(&(s, x)).is_some_and(|&u| u <= max))
    }
}

/// Every reading of `jump` from surah `s`: 2–3 ayahs ending at v, then 2–3 from the target (a null: 4–6 in order).
fn candidates(ay: &Ayahs, s: u16, jump: Jump, max: usize) -> Vec<Plan> {
    let n = ay.count.get(&s).copied().unwrap_or(0);
    let mut out = Vec::new();
    for v in 2..=n {
        let next = (s, v + 1);
        let targets: Vec<u16> = match jump {
            Jump::Skip1 => vec![v + 2],
            Jump::Skip2 => vec![v + 3],
            Jump::Repeat => vec![v],
            Jump::Back => vec![v - 1],
            Jump::Similar => (2..=n).filter(|&t| t + 2 < v || t > v + 3).filter(|&t| ay.similar(next, (s, t))).collect(),
            Jump::Far => (2..=n).filter(|&t| (FAR..=FAR_MAX).contains(&t.abs_diff(v))).collect(),
            Jump::Null => vec![],
        };
        if jump == Jump::Null {
            out.extend((4..=6u16).filter(|&len| ay.ok(s, v, v + len - 1, max)).map(|len| Plan { jump, ayahs: (v..v + len).map(|x| (s, x)).collect(), at: None }));
            continue;
        }
        for k1 in 2..=3u16 {
            let Some(a) = (v + 1).checked_sub(k1) else { continue };
            for &t in &targets {
                // A jump's first ayah must not open as the one expected unless it is the similar ayah.
                if jump != Jump::Similar && ay.opens_alike(next, (s, t)) {
                    continue;
                }
                for k2 in 2..=3u16 {
                    if ay.ok(s, a, v, max) && ay.ok(s, t, t + k2 - 1, max) && v < n {
                        let ayahs: Vec<(u16, u16)> = (a..=v).chain(t..t + k2).map(|x| (s, x)).collect();
                        out.push(Plan { jump, ayahs, at: Some(k1 as usize) });
                    }
                }
            }
        }
    }
    out
}

/// `per` readings of each kind from the `pool` surahs (same plans for every reciter), each new one taking the fewest
/// ayahs not yet in `have` (files at hand, then those already taken), ties broken by a seeded shuffle; a
/// similar ayah from a neighbouring passage first.
pub fn plans(ay: &Ayahs, pool: &[u16], per: usize, max: usize, seed: u64, have: &HashSet<(u16, u16)>) -> Vec<Plan> {
    plans_with(ay, pool, per, max, seed, have, &|_| true, usize::MAX)
}

/// `plans` among the readings `allow` takes, no ayah in more than `reuse` of them.
#[allow(clippy::too_many_arguments)]
pub fn plans_with(ay: &Ayahs, pool: &[u16], per: usize, max: usize, seed: u64, have: &HashSet<(u16, u16)>, allow: &dyn Fn(&Plan) -> bool, reuse: usize) -> Vec<Plan> {
    let mut have = have.clone();
    let mut uses: BTreeMap<(u16, u16), usize> = BTreeMap::new();
    let mut cands: Vec<Vec<Plan>> = JUMPS
        .iter()
        .enumerate()
        .map(|(k, &j)| {
            let mut c: Vec<Plan> = pool.iter().flat_map(|&s| candidates(ay, s, j, max)).filter(|p| allow(p)).collect();
            Rng(seed.wrapping_mul(31).wrapping_add(k as u64 + 1) | 1).shuffle(&mut c);
            c
        })
        .collect();
    let mut out: Vec<Plan> = Vec::new();
    for _ in 0..per {
        for (c, &j) in cands.iter_mut().zip(&JUMPS) {
            let used: HashSet<(u16, u16)> = out.iter().filter(|p| p.jump == j).flat_map(marks).collect();
            let fresh = |p: &Plan| !marks(p).iter().any(|m| used.contains(m)) && p.ayahs.iter().all(|a| uses.get(a).copied().unwrap_or(0) < reuse);
            let Some(k) = (0..c.len()).filter(|&k| fresh(&c[k])).min_by_key(|&k| (j == Jump::Similar && span(&c[k]) > NEAR, c[k].ayahs.iter().filter(|a| !have.contains(a)).count())) else { continue };
            let p = c.swap_remove(k);
            have.extend(p.ayahs.iter().copied());
            for a in p.ayahs.iter().collect::<HashSet<_>>() {
                *uses.entry(*a).or_default() += 1;
            }
            out.push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use qv_text::reference::Reference;
    use std::path::Path;

    #[test]
    fn readings_are_whole_ayahs_with_one_ayah_level_jump() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let Ok(r) = Reference::load(&p) else { return };
        let ay = Ayahs::new(&Chain::new(&r));
        assert!(ay.similar((26, 106), (26, 124)), "idh qala lahum akhuhum ... differ in the name");
        assert!(!ay.similar((26, 107), (26, 125)), "recited identically: no jump the audio can show");
        let ps = plans(&ay, &[26, 36], 2, 160, 7, &HashSet::new());
        assert_eq!(ps.len(), 14);
        for p in &ps {
            assert!((4..=6).contains(&p.ayahs.len()) && p.ayahs.iter().all(|a| a.1 >= 2), "{p:?}");
            let Some(at) = p.at else {
                assert!(p.ayahs.windows(2).all(|w| w[1].1 == w[0].1 + 1));
                continue;
            };
            let (v, t) = (p.ayahs[at - 1].1, p.ayahs[at].1);
            let inside = |x: &[(u16, u16)]| x.windows(2).all(|w| w[1].1 == w[0].1 + 1);
            assert!(at >= 2 && inside(&p.ayahs[..at]) && inside(&p.ayahs[at..]), "{p:?}");
            let want = match p.jump {
                Jump::Skip1 => t == v + 2,
                Jump::Skip2 => t == v + 3,
                Jump::Repeat => t == v,
                Jump::Back => t + 1 == v,
                Jump::Similar => ay.similar((p.ayahs[0].0, v + 1), p.ayahs[at]),
                Jump::Far => (FAR..=FAR_MAX).contains(&t.abs_diff(v)),
                Jump::Null => false,
            };
            assert!(want, "{p:?}");
        }
        assert_eq!(ps, plans(&ay, &[26, 36], 2, 160, 7, &HashSet::new()), "seeded");
        assert_eq!(ps, plans_with(&ay, &[26, 36], 2, 160, 7, &HashSet::new(), &|_| true, usize::MAX), "plans is plans_with unbounded");
    }

    #[test]
    fn plans_with_keeps_to_the_ayahs_allowed_and_caps_reuse() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let Ok(r) = Reference::load(&p) else { return };
        let ay = Ayahs::new(&Chain::new(&r));
        assert!(ay.refrain((26, 107)) && ay.refrain((26, 125)) && !ay.refrain((26, 106)) && !ay.refrain((36, 5)));
        let no_refrain = |p: &Plan| p.ayahs.iter().all(|&a| !ay.refrain(a));
        let ps = plans_with(&ay, &[26, 37], 6, 160, 3, &HashSet::new(), &no_refrain, 2);
        assert!(ps.iter().all(no_refrain));
        let mut uses: BTreeMap<(u16, u16), usize> = BTreeMap::new();
        for p in &ps {
            for a in p.ayahs.iter().collect::<HashSet<_>>() {
                *uses.entry(*a).or_default() += 1;
            }
        }
        assert!(uses.values().all(|&n| n <= 2), "{uses:?}");
        let late = |p: &Plan| p.ayahs.iter().all(|a| a.1 > 100);
        let ps = plans_with(&ay, &[26], 3, 160, 3, &HashSet::new(), &late, 2);
        assert!(!ps.is_empty() && ps.iter().all(late));
    }
}
