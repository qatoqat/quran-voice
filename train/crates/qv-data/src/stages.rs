//! The surah curriculum: `--stages 1;92-114;78-114;2` trains its named stages (surahs, `a-b` ranges joined
//! by `+`) in order, each for `--stage-epochs` of its own epochs, with a `--stage-replay` share of the batches
//! from the earlier stages' utterances outside the current one, then the whole list to the end of the run.
//! `--reciters-per-batch k` packs every batch from at most k reciters (by `x6::key`; tlog is one pool).
//! `--switch` (two readers an item) is refused with `--reciters-per-batch`; under `--stages` its partners come from the
//! stage's own pool. Every batch is a function of (seed, flags, corpus, batch index), so a resume at any batch is exact; with
//! none of these flags the trainer takes today's `Loader::new` path unchanged.
use crate::args::Flags;
use crate::data::{Batch, Corpus, Item, Loader, Rng, Stream, mix};
use anyhow::{Result, ensure};
use std::collections::HashMap;

/// The flags read here (accepted and ignored by the commands that build no batches).
pub const FLAGS: [&str; 4] = ["stages", "stage-epochs", "stage-replay", "reciters-per-batch"];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StageArgs {
    pub sets: Vec<Vec<(u16, u16)>>,
    pub epochs: Vec<f64>,
    pub replay: f64,
    pub per_batch: usize,
}

fn parse_set(s: &str) -> Result<Vec<(u16, u16)>> {
    s.split('+')
        .map(|r| {
            let (a, b) = r.split_once('-').unwrap_or((r, r));
            let (a, b): (u16, u16) = (a.trim().parse()?, b.trim().parse()?);
            ensure!((1..=b).contains(&a) && b <= 114, "--stages: {r:?} is no surah range");
            Ok((a, b))
        })
        .collect()
}

impl StageArgs {
    pub fn from_flags(f: &Flags) -> Result<StageArgs> {
        let text: String = f.get("stages", String::new())?;
        let sets = text.split(';').filter(|s| !s.is_empty()).map(parse_set).collect::<Result<Vec<_>>>()?;
        let a = StageArgs { sets, epochs: f.list("stage-epochs", "")?, replay: f.get("stage-replay", 0.0)?, per_batch: f.get("reciters-per-batch", 0)? };
        ensure!(a.epochs.len() == a.sets.len(), "--stage-epochs: {} counts for {} stages", a.epochs.len(), a.sets.len());
        ensure!(a.epochs.iter().all(|e| e.is_finite() && *e > 0.0), "--stage-epochs: positive counts");
        ensure!((0.0..=0.5).contains(&a.replay), "--stage-replay: a share in 0..0.5");
        ensure!(!a.sets.is_empty() || a.replay == 0.0, "--stage-replay without --stages");
        // A switched item holds two readers (data::switch): not in a batch of k reciters.
        ensure!(a.per_batch == 0 || !f.has("switch"), "--switch joins two readers in an item: not with --reciters-per-batch");
        Ok(a)
    }

    pub fn is_off(&self) -> bool {
        self.sets.is_empty() && self.per_batch == 0
    }

    pub fn text(&self) -> String {
        let set = |s: &Vec<(u16, u16)>| s.iter().map(|&(a, b)| if a == b { a.to_string() } else { format!("{a}-{b}") }).collect::<Vec<_>>().join("+");
        let sets: Vec<String> = self.sets.iter().map(set).collect();
        let ep: Vec<String> = self.epochs.iter().map(|e| e.to_string()).collect();
        format!("stages {} epochs {} replay {} per-batch {}", sets.join(";"), ep.join(","), self.replay, self.per_batch)
    }
}

/// `planned` in groups of `k` reciters (in the order they first appear), each keeping its order.
pub(crate) fn groups(c: &Corpus, planned: Vec<Item>, k: usize) -> Vec<Vec<Item>> {
    let (mut slot, mut out) = (HashMap::new(), Vec::<Vec<Item>>::new());
    for it in planned {
        let n = slot.len();
        let i = *slot.entry(crate::x6::key(&c.shards[it.key.0].index[it.key.1].reciter)).or_insert(n) / k;
        if i == out.len() {
            out.push(vec![]);
        }
        out[i].push(it);
    }
    out
}

/// The stages' utterances, replay pools and first batches (`starts[s]`; the last is the whole list's).
pub struct Curriculum {
    pub args: StageArgs,
    pools: Vec<Vec<(usize, usize)>>,
    old: Vec<Vec<(usize, usize)>>,
    p: Vec<f64>,
    epoch: Vec<usize>,
    pub starts: Vec<usize>,
}

fn surah(c: &Corpus, (s, u): (usize, usize)) -> u16 {
    c.shards[s].index[u].surah
}

fn within(set: &[(u16, u16)], surah: u16) -> bool {
    set.iter().any(|&(a, b)| (a..=b).contains(&surah))
}

impl Curriculum {
    /// A stage lasts `epochs` x its epoch's batches (epoch 0's plan), over 1 - replay share.
    pub fn new(c: &Corpus, a: &StageArgs, max_frames: usize, seed: u64) -> Result<Curriculum> {
        let mut cur = Curriculum { args: a.clone(), pools: vec![], old: vec![], p: vec![], epoch: vec![], starts: vec![0] };
        for (s, set) in a.sets.iter().enumerate() {
            let pool: Vec<_> = c.train.iter().copied().filter(|&k| within(set, surah(c, k))).collect();
            ensure!(!pool.is_empty(), "stage {}: no training utterance", s + 1);
            let old: Vec<_> = c.train.iter().copied().filter(|&k| !within(set, surah(c, k)) && a.sets[..s].iter().any(|e| within(e, surah(c, k)))).collect();
            let p = if old.is_empty() { 0.0 } else { a.replay };
            let mut l = Loader::over(c, &pool, (s + 1, a.per_batch), max_frames, Some(seed), 0);
            l.next_items();
            let n = l.plan().len();
            let len = ((a.epochs[s] * n as f64 / (1.0 - p)).ceil() as usize).max(1);
            cur.starts.push(cur.starts[s] + len);
            cur.epoch.push(n);
            cur.p.push(p);
            cur.pools.push(pool);
            cur.old.push(old);
        }
        Ok(cur)
    }

    pub fn stage_at(&self, g: usize) -> usize {
        self.starts.iter().rposition(|&s| s <= g).unwrap_or(0)
    }

    /// Whether batch `g` of stage `s` comes from the replay pool.
    pub fn replayed(&self, seed: u64, s: usize, g: usize) -> bool {
        self.p.get(s).is_some_and(|&p| p > 0.0 && (Rng(mix(seed, Stream::Replay, g)).f() as f64) < p)
    }

    /// The checkpoint meta `data.stages`: the flags and the stage starts, which a resume must find unchanged.
    pub fn meta(&self) -> String {
        format!("{} starts {:?}", self.args.text(), self.starts)
    }

    pub fn describe(&self, c: &Corpus, accum: usize) -> String {
        let h = |v: &[(usize, usize)]| v.iter().map(|&k| c.frames(k)).sum::<usize>() as f64 / 360000.0;
        let mut t = format!("curriculum: {}\n", self.args.text());
        for s in 0..self.pools.len() {
            let (a, b) = (self.starts[s], self.starts[s + 1]);
            t += &format!(
                "  stage {} (surahs {:?}): {} utterances {:.2} h, {} batches an epoch, replay {} of {} utterances {:.2} h | batches {a}..{b}, steps {}..{}\n",
                s + 1, self.args.sets[s], self.pools[s].len(), h(&self.pools[s]), self.epoch[s], self.p[s], self.old[s].len(), h(&self.old[s]), a / accum, b / accum
            );
        }
        let last = *self.starts.last().unwrap_or(&0);
        t + &format!("  then the whole list: {} utterances {:.2} h from batch {last}, step {}\n", c.train.len(), h(&c.train), last / accum)
    }
}

/// What the producers draw batches from: today's `Loader`, or the curriculum's.
pub trait Source {
    fn next_items(&mut self) -> Option<(usize, Vec<Item>, bool)>;
    fn build(&mut self, g: usize, items: &[Item], norm: &(Vec<f32>, Vec<f32>), aug: bool) -> Batch;
}

impl Source for Loader<'_> {
    fn next_items(&mut self) -> Option<(usize, Vec<Item>, bool)> {
        Loader::next_items(self)
    }
    fn build(&mut self, g: usize, items: &[Item], norm: &(Vec<f32>, Vec<f32>), aug: bool) -> Batch {
        Loader::build(self, g, items, norm, aug)
    }
}

/// The curriculum's batches from `start`: stage s's own loader (plan streams s + 1) and its replay loader
/// (1001 + s), each skipped to the batches it gave before `start`; the whole list's is `Loader::new`'s.
pub struct StageLoader<'a> {
    c: &'a Corpus,
    cur: &'a Curriculum,
    max_frames: usize,
    seed: u64,
    g: usize,
    s: usize,
    new: Loader<'a>,
    old: Option<Loader<'a>>,
}

impl<'a> StageLoader<'a> {
    pub fn new(c: &'a Corpus, cur: &'a Curriculum, max_frames: usize, seed: u64, start: usize) -> Self {
        let s = cur.stage_at(start);
        let olds = (cur.starts[s]..start).filter(|&g| cur.replayed(seed, s, g)).count();
        let (new, old) = Self::loaders(c, cur, max_frames, seed, s, (start - cur.starts[s] - olds, olds));
        StageLoader { c, cur, max_frames, seed, g: start, s, new, old }
    }

    fn loaders(c: &'a Corpus, cur: &'a Curriculum, mf: usize, seed: u64, s: usize, (n, o): (usize, usize)) -> (Loader<'a>, Option<Loader<'a>>) {
        let k = cur.args.per_batch;
        match cur.pools.get(s) {
            None => (Loader::over(c, &c.train, (0, k), mf, Some(seed), n), None),
            Some(pool) => (Loader::over(c, pool, (s + 1, k), mf, Some(seed), n), (cur.p[s] > 0.0).then(|| Loader::over(c, &cur.old[s], (1001 + s, k), mf, Some(seed), o))),
        }
    }

    /// The stage of the next batch and whether it is a replay one.
    pub fn peek(&self) -> (usize, bool) {
        let s = self.cur.stage_at(self.g);
        (s, self.cur.replayed(self.seed, s, self.g))
    }
}

impl Source for StageLoader<'_> {
    fn next_items(&mut self) -> Option<(usize, Vec<Item>, bool)> {
        let (s, replay) = self.peek();
        if s != self.s {
            (self.new, self.old) = Self::loaders(self.c, self.cur, self.max_frames, self.seed, s, (0, 0));
            self.s = s;
        }
        let (_, items, fresh) = match (replay, self.old.as_mut()) {
            (true, Some(o)) => o.next_items()?,
            _ => self.new.next_items()?,
        };
        self.g += 1;
        Some((self.g - 1, items, fresh))
    }
    fn build(&mut self, g: usize, items: &[Item], norm: &(Vec<f32>, Vec<f32>), aug: bool) -> Batch {
        self.new.build(g, items, norm, aug)
    }
}

#[cfg(test)]
mod tests;
