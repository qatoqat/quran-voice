//! `--switch P,MIN_S,MAX_S` (the sw arm of Round 2; off by default): a share P of the training items join two
//! readers' consecutive whole ayahs, reader A's ayah k and reader B's ayah k+1 of the same surah, over a MIN_S-MAX_S s
//! pause, as amateur2's readings join their users (1.0-1.5 s). The one exception to "one reader an item": each clip is
//! whole and level-matched alone (`normalized`), the pause is made of B's own silence as every gap is (`Silence`), never
//! of other audio, there are at most two readers, and partners come from the planned list itself, so held-out and
//! excluded utterances never join. Both readers are of one source (studio, or learner and tlog: `room_augment` goes by
//! the item's source) and one alignment (free edges or strict). One reader under several names (`SAME`) is one; tlog
//! has no speaker ids: two of its clips count as two readers, as amateur2 counts them. The join's pause is pure floor,
//! no breath (`make_batch`), and MIN_S-MAX_S at every tempo of `Corpus::tempo` (`Switch::gaps`). With the flag off nothing here runs and no draw is made.
use super::{Corpus, Item, Prefix, Rng, Silence, Stream, mix};
use anyhow::{Result, bail, ensure};
use qv_audio::fbank::N_MELS;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Switch {
    /// Share of the items switched (items without a partner are made up for by the others).
    pub p: f32,
    /// The pause at the join, in seconds, at every tempo of `Corpus::tempo`.
    pub min_s: f32,
    pub max_s: f32,
}

/// A reader no other clip shares an id with (tlog's clips).
const ANON: usize = usize::MAX;

/// One reader's `held::key`s under different spellings in the corpus: Muhammad Siddiq al-Minshawi.
const SAME: [&[&str]; 1] = [&["menshawi", "minshawi", "minshawy"]];

/// A reader's id across spellings: `held::key`, folded by `SAME`.
pub(crate) fn reader(name: &str) -> String {
    let k = crate::held::key(name);
    SAME.iter().find(|s| s.contains(&k.as_str())).map_or(k, |s| s[0].into())
}

impl Switch {
    pub fn from_list(v: &[f32]) -> Result<Option<Switch>> {
        match *v {
            [] => Ok(None),
            [p, min_s, max_s] => {
                ensure!(p > 0.0 && p <= 0.5, "--switch: P is a share in (0, 0.5]");
                ensure!(min_s >= 1.0 && max_s >= min_s && max_s <= 3.0, "--switch: the join's pause is MIN_S-MAX_S s with 1 <= MIN_S <= MAX_S <= 3");
                Ok(Some(Switch { p, min_s, max_s }))
            }
            _ => bail!("--switch takes P,MIN_S,MAX_S"),
        }
    }

    pub fn text(&self) -> String {
        format!("{},{},{}", self.p, self.min_s, self.max_s)
    }

    /// Feature frames of a pause that lasts at least `secs` at every rate up to `fastest` (a frame more than
    /// `secs · fastest`, for `tempo`'s rounding down).
    pub fn gap(secs: f32, fastest: f32) -> usize {
        (secs * 100.0 * fastest.max(1.0) - 1e-3).ceil() as usize + 1
    }

    /// The join's pause in frames before tempo: at least `min_s` at the fastest rate of `tempo` and at most
    /// `max_s` at the slowest (`min_s` wins when the range is too narrow for both).
    pub fn gaps(&self, tempo: (f32, f32)) -> (usize, usize) {
        let lo = Switch::gap(self.min_s, tempo.1);
        (lo, lo.max((self.max_s * 100.0 * tempo.0.min(1.0) + 1e-3).floor() as usize))
    }
}

/// Utterances by (surah, first ayah, studio, free edges), each with its reader's id.
type ByStart = HashMap<(u16, u16, bool, bool), Vec<((usize, usize), usize)>>;

/// The utterances of a list by where they start, and each one's reader id.
struct Partners {
    by: ByStart,
    rid: HashMap<(usize, usize), usize>,
}

impl Corpus {
    pub(crate) fn studio(&self, (s, u): (usize, usize)) -> bool {
        let r = &self.shards[s].index[u].reciter;
        r != "tlog" && r.len() != 36
    }

    /// Two readers: different clips of tlog, else different `reader`s.
    fn readers(&self, items: &[(usize, usize)]) -> HashMap<(usize, usize), usize> {
        let mut ids: HashMap<String, usize> = HashMap::new();
        let mut by_name: HashMap<&str, usize> = HashMap::new();
        let mut out = HashMap::with_capacity(items.len());
        for &k in items {
            let r = self.shards[k.0].index[k.1].reciter.as_str();
            let id = *by_name.entry(r).or_insert_with(|| {
                if r == "tlog" {
                    return ANON;
                }
                let n = ids.len();
                *ids.entry(reader(r)).or_insert(n)
            });
            out.insert(k, id);
        }
        out
    }

    fn partners(&self, items: &[(usize, usize)]) -> Partners {
        let rid = self.readers(items);
        let mut by = ByStart::new();
        for &k in items {
            let x = &self.shards[k.0].index[k.1];
            by.entry((x.surah, x.ayah_from, self.studio(k), self.free(k))).or_default().push((k, rid[&k]));
        }
        Partners { by, rid }
    }

    /// Whether `a` and `b` are two readers, of one source and one alignment, `b` reading the ayah after `a`'s last.
    pub(crate) fn may_join(&self, a: (usize, usize), b: (usize, usize)) -> bool {
        let (x, y) = (&self.shards[a.0].index[a.1], &self.shards[b.0].index[b.1]);
        let two = a != b && ((x.reciter == "tlog" && y.reciter == "tlog") || reader(&x.reciter) != reader(&y.reciter));
        two && x.surah == y.surah && y.ayah_from == x.ayah_to + 1 && self.studio(a) == self.studio(b) && self.free(a) == self.free(b)
    }

    /// `planned` with a share `sw.p` of its items joined to a partner of `items` (see the module), drawn from
    /// `rng` alone: one draw an item, two more for each one switched. A switched item is B's, with A's whole clip
    /// as its prefix and A's planned edge pauses; none grows past `max_frames`.
    pub(crate) fn switched(&self, planned: Vec<Item>, items: &[(usize, usize)], max_frames: usize, sw: &Switch, rng: &mut Rng) -> Vec<Item> {
        let pt = self.partners(items);
        let list = |a: (usize, usize)| {
            let x = &self.shards[a.0].index[a.1];
            pt.by.get(&(x.surah, x.ayah_to + 1, self.studio(a), self.free(a))).map_or(&[][..], |v| v)
        };
        let other = |a: usize, b: usize| a == ANON && b == ANON || a != b;
        let can = |a: (usize, usize)| list(a).iter().any(|&(_, r)| other(pt.rid[&a], r));
        let share = planned.iter().filter(|it| can(it.key)).count() as f32 / planned.len().max(1) as f32;
        let p = if share > 0.0 { (sw.p / share).min(1.0) } else { 0.0 };
        let (lo, hi) = sw.gaps(self.tempo);
        planned
            .into_iter()
            .map(|it| {
                if rng.f() >= p || !can(it.key) {
                    return it;
                }
                let (cands, gap) = (list(it.key), lo + rng.below(hi - lo + 1));
                let start = rng.below(cands.len());
                let fits = |b: (usize, usize)| it.pre + self.frames(it.key) + gap + self.frames(b) + it.post <= max_frames;
                (0..cands.len())
                    .map(|j| cands[(start + j) % cands.len()])
                    .find(|&(b, r)| other(pt.rid[&it.key], r) && fits(b))
                    .map_or(it, |(b, _)| Item { key: b, prefix: Some(Prefix::Switch(it.key)), gap, pre: it.pre, post: it.post })
            })
            .collect()
    }

    /// The `--switch` gate on a plan: every switched item is two readers' consecutive whole clips (reader A's
    /// prefix, B's utterance) over a pause of B's own silence in `Switch::gaps`, both of which
    /// `allowed` admits (`Err` says why not); the first `build` of them are built unaugmented and compared row by
    /// row. The PASS line, or the first failure.
    pub fn switch_check(&self, plan: &[Vec<Item>], allowed: impl Fn((usize, usize)) -> Result<(), String>, build: usize) -> Result<String> {
        let sw = self.switch.ok_or_else(|| anyhow::anyhow!("no --switch"))?;
        let items: Vec<&Item> = plan.iter().flatten().collect();
        let (lo, hi) = sw.gaps(self.tempo);
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let (mut n, mut studio, mut built) = (0, 0, 0);
        for it in &items {
            let Some(Prefix::Switch(a)) = it.prefix else { continue };
            let b = it.key;
            let name = |k: (usize, usize)| {
                let x = &self.shards[k.0].index[k.1];
                format!("{} {}:{}-{} ({}#{})", x.reciter, x.surah, x.ayah_from, x.ayah_to, self.stems[k.0].display(), k.1)
            };
            let fail = |why: String| -> Result<String> { bail!("SWITCH CHECK FAIL: {} then {}: {why}", name(a), name(b)) };
            if let Some(why) = allowed(a).err().or_else(|| allowed(b).err()) {
                return fail(why);
            }
            if !self.may_join(a, b) {
                return fail("not two readers of one source reading consecutive ayahs of one surah".into());
            }
            if !(lo..=hi).contains(&it.gap) || (it.gap as f32) < sw.min_s * 100.0 * self.tempo.1.max(1.0) - 1e-3 {
                return fail(format!("a pause of {} frames, not {lo}-{hi}", it.gap));
            }
            if built < build {
                let batch = self.make_batch(&[**it], &norm, None);
                let (x, ya, yb) = (&batch.feats[..batch.lens[0] * N_MELS], self.normalized(a, &norm), self.normalized(b, &norm));
                let (fa, fb) = (ya.len() / N_MELS, yb.len() / N_MELS);
                let rows = |from: usize, len: usize| &x[from * N_MELS..(from + len) * N_MELS];
                if batch.lens[0] != self.item_frames(it) || rows(it.pre, fa) != &ya[..] || rows(it.pre + fa + it.gap, fb) != &yb[..] {
                    return fail("built, the clips are not whole".into());
                }
                if batch.targets[0] != [&self.units[a.0][a.1][..], &self.units[b.0][b.1][..]].concat() {
                    return fail("built, the targets are not A's units then B's".into());
                }
                let own = match Silence::of(&yb, &norm) {
                    Silence::Stretch(r) => rows(it.pre + fa, it.gap).chunks(N_MELS).all(|g| r.chunks(N_MELS).any(|s| s == g)),
                    Silence::Floor(f) => rows(it.pre + fa, it.gap).iter().enumerate().all(|(i, v)| (v - f[i % N_MELS]).abs() <= 0.05 + 1e-6),
                };
                if !own {
                    return fail("built, the pause is not B's own silence".into());
                }
                built += 1;
            }
            n += 1;
            studio += self.studio(b) as usize;
        }
        let rate = n as f32 / items.len().max(1) as f32;
        // P to within a fifth, and two binomial standard deviations on a small plan.
        if (rate - sw.p).abs() > 0.2 * sw.p + 2.0 * (sw.p * (1.0 - sw.p) / items.len().max(1) as f32).sqrt() {
            bail!("SWITCH CHECK FAIL: {n} of {} items switched ({:.2}%), not about {}%", items.len(), 100.0 * rate, 100.0 * sw.p);
        }
        Ok(format!(
            "SWITCH CHECK PASS: --switch {}: epoch 0 switches {n} of {} items ({:.2}%; studio {studio}, learner and tlog {}): reader A's whole ayah k, a pause of B's own silence of {lo}-{hi} frames ({:.2}-{:.2} s at 1.0x, at least {} s at {}x, at most {:.2} s at {}x), reader B's whole ayah k+1 of the same surah; two readers of one source each, none held out, excluded or outside training; {built} built and checked row by row",
            sw.text(),
            items.len(),
            100.0 * rate,
            n - studio,
            lo as f32 / 100.0,
            hi as f32 / 100.0,
            sw.min_s,
            self.tempo.1.max(1.0),
            hi as f32 / self.tempo.0.min(1.0) / 100.0,
            self.tempo.0.min(1.0),
        ))
    }
}

/// The stream `batches_by` draws its switches from: one of the plan stream's state, which it leaves as it is.
pub(crate) fn stream(plan: &Rng) -> Rng {
    Rng(mix(plan.0, Stream::Switch, 0))
}
