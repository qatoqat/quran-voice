use anyhow::Result;
use qv_audio::fbank::N_MELS;
use qv_audio::store::Shard;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

pub struct Corpus {
    pub shards: Vec<Shard>,
    /// Targets derived from the reference per (shard, utterance), so phonemizer fixes need no re-prep.
    pub units: Vec<Vec<Vec<u8>>>,
    /// (shard, utterance)
    pub train: Vec<(usize, usize)>,
    pub valid: Vec<(usize, usize)>,
    /// Shard paths without extension, parallel to `shards`.
    pub stems: Vec<std::path::PathBuf>,
    /// Probability that a training batch gets the room augmentation (noise, reverb, channel).
    pub room_aug: f32,
    /// Range of the tempo change applied to each training utterance (rate > 1 is faster).
    pub tempo: (f32, f32),
    /// Probability that an utterance keeps its own pace instead of a rate from `tempo`: fast copies
    /// without losing the readers at 1.0x.
    pub tempo_keep: f32,
    /// Items whose first labelled utterance has at most this many words and nothing heard before it
    /// stay at 1.0x (0 = off). Surah openings, the muqatta'at among them, are such an utterance alone or
    /// as the whole prefix of their ayah 2, and stretched copies of them slowed the cold start; short
    /// ayahs after a heard tail still get fast ones.
    pub tempo_keep_words: usize,
    /// Words per (shard, utterance), parallel to `units`.
    pub words: Vec<Vec<u32>>,
    /// Warp only the bins under the 5.9 kHz band limit (`vtlp`).
    pub vtlp_inband: bool,
    /// `(p, lo, hi)`: probability that an utterance of any source gets `mic_noise` down to a `contrast`
    /// drawn from lo..hi dB; 0 is off and draws nothing. With `level_match` on, every utterance that
    /// got noise (this or `room_augment`'s) is then level-matched again, as the listener would.
    pub mic_noise: (f32, f32, f32),
    /// SNR range (dB) of the room augmentation's added noise.
    pub noise_snr: (f32, f32),
    /// Probability that a room-augmented utterance gets 1-3 s of mumbling (500 Hz low-pass, -10 dB).
    pub mumble: f32,
    /// Shift every utterance to the training speech level, as `Listener::match_level` does at
    /// inference. Phone and learner clips are 10–25 dB quieter than studio audio; without this the
    /// model learns them at a level it never sees live. Also set by `QV_LEVEL_MATCH=1` (for eval-per).
    pub level_match: bool,
    /// What `batches` puts around each utterance; `None` makes the batches of earlier runs, draw for
    /// draw.
    pub mixing: Option<Mixing>,
    /// Reciters whose clips are aligned with free edges (`qv_model::ctc::Edges`).
    pub free_edges: Vec<String>,
    /// `(W, M)`: a strict item's pauses are asked to be blank (`Batch::blank`), weighted W, all but the
    /// first M model frames after a labelled clip; `None` leaves them to the CTC stretch, as before.
    pub pause_blank: Option<(f32, usize)>,
}

/// Live recitation is a stream of ayahs with pauses between them, but a single clip never shows the
/// model an ayah onset after speech and a pause. Probabilities are per item.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mixing {
    /// An utterance follows the last `min..max` seconds of a clip of the previous ayah (same shard
    /// and reciter), heard but not labelled: `(p, min, max)`.
    pub context: (f32, f32, f32),
    /// The whole previous ayah, labelled, instead, when the pair fits in 30 s. A free-edge pair is
    /// aligned clip by clip (`Batch::clips`), so the neighbouring speech either clip was cut inside
    /// falls to free states, not to blank.
    pub concat: f32,
    /// Pause between a prefix and the utterance, in feature frames.
    pub gap: (usize, usize),
    /// Pauses before and after an item: probability and longest length in feature frames.
    pub edge_pause: (f32, usize),
    /// Longer gaps: with probability `p` a gap is drawn from `lo..=hi` feature frames instead of `gap`,
    /// one draw for both ranges, made only when one is set.
    pub gap_long: [(f32, usize, usize); 2],
    /// Probability of a breath in each gap and post pause (`breathe`); 0 draws nothing.
    pub breath: f32,
}

impl Mixing {
    fn gap_range(&self, rng: &mut Rng) -> (usize, usize) {
        let [(p1, lo1, hi1), (p2, lo2, hi2)] = self.gap_long;
        if p1 + p2 <= 0.0 {
            return self.gap;
        }
        let u = rng.f();
        if u < p1 { (lo1, hi1) } else if u < p1 + p2 { (lo2, hi2) } else { self.gap }
    }
}

/// A clip of the same shard heard before an utterance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prefix {
    /// The last `frames` feature frames of utterance `utt`, without labels.
    Tail { utt: usize, frames: usize },
    /// The whole of utterance `utt`, labelled.
    Whole(usize),
}

/// A batch item as `Corpus::batches` plans it: pre pause, prefix, gap, the utterance, post pause.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Item {
    /// (shard, utterance)
    pub key: (usize, usize),
    pub prefix: Option<Prefix>,
    /// Pause lengths in feature frames.
    pub gap: usize,
    pub pre: usize,
    pub post: usize,
}

impl Item {
    pub fn plain(key: (usize, usize)) -> Self {
        Item { key, prefix: None, gap: 0, pre: 0, post: 0 }
    }
}

/// Feature frames of the previous ayah heard before each onset of the metric (`Corpus::onset_items`).
pub const ONSET_TAIL: usize = 300;
/// The metric's pause between the previous ayah and the onset, in feature frames.
pub const ONSET_PAUSE: usize = 80;

/// A labelled stretch of a batch item, in model frames, and how many of the item's target units
/// (in order) it holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub frames: Range<usize>,
    pub units: usize,
}

pub struct Batch {
    pub feats: Vec<f32>,
    pub b: usize,
    pub t: usize,
    pub lens: Vec<usize>,
    pub targets: Vec<Vec<u8>>,
    /// First model frame of each item's loss: the frames before it hear an unlabelled prefix.
    pub loss_from: Vec<usize>,
    /// Items aligned with free lead and trail states.
    pub free: Vec<bool>,
    /// What each item's loss aligns: a strict item is one stretch from `loss_from` on with all its
    /// units. A free-edge item has a stretch per clip, aligned to that clip's units with free edges;
    /// its other frames from `loss_from` on are synthetic pauses, aligned to blank, since free
    /// states there would leave insertions in the pauses untrained.
    pub clips: Vec<Vec<Clip>>,
    /// With `Corpus::pause_blank`, the model frames of a strict item's pauses asked to be blank beside its
    /// one stretch (`Layout::blank`); empty for free-edge items, whose pauses are blank already.
    pub blank: Vec<Vec<Range<usize>>>,
    /// Synthetic breaths per item (`breathe`).
    pub breaths: Vec<usize>,
}

/// An item's audio as `Corpus::assemble` lays it out, in feature frames: an unlabelled prefix, then
/// synthetic pauses (`None`) and labelled clips (their unit counts) in order.
struct Layout {
    unlabelled: usize,
    parts: Vec<(Range<usize>, Option<usize>)>,
}

impl Layout {
    fn plain(frames: usize, units: usize) -> Self {
        Layout { unlabelled: 0, parts: vec![(0..frames, Some(units))] }
    }

    /// The loss's first model frame and `Batch::clips`, once the audio is played at `rate` and has
    /// `n` model frames. A pause owns the model frames whose input window (feature frames 4k..4k+7)
    /// lies inside it; the frames that also hear a clip belong to the clip.
    fn model_frames(&self, rate: f32, n: usize, free: bool) -> (usize, Vec<Clip>) {
        // The first stretched frame at or after input frame f (see `tempo`).
        let at = |f: usize| (f as f32 / rate).ceil() as usize;
        let from = at(self.unlabelled).div_ceil(4).min(n);
        if !free {
            return (from, vec![Clip { frames: from..n, units: self.parts.iter().filter_map(|p| p.1).sum() }]);
        }
        // `pos`: where the open clip, or the next one, starts.
        let (mut clips, mut pos, mut open) = (Vec::new(), from, None);
        for (frames, units) in &self.parts {
            let a = at(frames.start);
            if let Some(units) = units {
                // After a gap too short to own a frame, the clip starts where its audio does.
                if let Some(before) = open.replace(*units) {
                    let k = a.div_ceil(4).clamp(pos, n);
                    clips.push(Clip { frames: pos..k, units: before });
                    pos = k;
                }
                continue;
            }
            // The stretched frames that interpolate only between frames of the pause.
            let e = if frames.is_empty() { a } else { ((frames.end - 1) as f32 / rate).floor() as usize + 1 };
            let (k0, k1) = (a.div_ceil(4).clamp(pos, n), (e.saturating_sub(3) / 4).min(n));
            if k1 > k0 {
                if let Some(units) = open.take() {
                    clips.push(Clip { frames: pos..k0, units });
                }
                pos = k1;
            }
        }
        if let Some(units) = open {
            clips.push(Clip { frames: pos..n, units });
        }
        (from, clips)
    }

    /// The model frames each pause owns as the free branch of `model_frames` finds them, from `from` on,
    /// without the first `skip` after a labelled clip: a strict item's frames for `Batch::blank`.
    fn blank(&self, rate: f32, n: usize, from: usize, skip: usize) -> Vec<Range<usize>> {
        let at = |f: usize| (f as f32 / rate).ceil() as usize;
        let (mut out, mut after_clip) = (Vec::new(), false);
        for (frames, units) in &self.parts {
            if units.is_some() {
                after_clip = true;
                continue;
            }
            let a = at(frames.start);
            let e = if frames.is_empty() { a } else { ((frames.end - 1) as f32 / rate).floor() as usize + 1 };
            let k0 = a.div_ceil(4).clamp(from, n) + if after_clip { skip } else { 0 };
            let k1 = (e.saturating_sub(3) / 4).min(n);
            if k1 > k0 {
                out.push(k0..k1);
            }
            after_clip = false;
        }
        out
    }
}

/// What a synthetic pause is made of: a clip's longest stretch of at least 10 frames lying 20 dB or
/// more under its speech level (mean log-mel per frame against the mean of the louder half), or,
/// in a clip trimmed too tight or too noisy for one, its quietest frame, jittered as earlier runs'
/// pauses were. Rows drawn one by one from the quietest tenth flickered unlike any recorded pause,
/// and on most studio clips that tenth is quiet speech.
#[derive(Clone)]
enum Silence {
    Stretch(Vec<f32>),
    Floor(Vec<f32>),
}

impl Silence {
    /// `x`: normalized features of one clip.
    fn of(x: &[f32], norm: &(Vec<f32>, Vec<f32>)) -> Self {
        let level = raw_level(x, norm);
        let mut sorted = level.clone();
        sorted.sort_by(f32::total_cmp);
        let n = sorted.len();
        let speech = sorted[n / 2..].iter().sum::<f32>() / (n - n / 2).max(1) as f32;
        let (mut best, mut start) = (0..0, 0);
        for (i, &l) in level.iter().enumerate() {
            // 20 dB of power is 4.6 nats of log-mel.
            if l > speech - 4.6 {
                start = i + 1;
            } else if i + 1 - start > best.len() {
                best = start..i + 1;
            }
        }
        if best.len() >= 10 {
            Silence::Stretch(x[best.start * N_MELS..best.end * N_MELS].to_vec())
        } else {
            Silence::Floor(Corpus::floor_frame(x))
        }
    }

    /// `frames` frames of pause: a random window of the stretch, played back and forth when the
    /// pause is the longer.
    fn pause(&self, frames: usize, rng: &mut Rng, out: &mut Vec<f32>) {
        match self {
            Silence::Floor(floor) => Corpus::pause(floor, frames, rng, out),
            Silence::Stretch(rows) if frames > 0 => {
                let n = rows.len() / N_MELS;
                let (period, start) = if frames <= n { (n, rng.below(n - frames + 1)) } else { (2 * n - 2, rng.below(2 * n - 2)) };
                for j in start..start + frames {
                    let k = if j % period < n { j % period } else { period - j % period };
                    out.extend_from_slice(&rows[k * N_MELS..(k + 1) * N_MELS]);
                }
            }
            Silence::Stretch(_) => {}
        }
    }
}

/// xorshift64* — deterministic, dependency-free randomness for augmentation and shuffling.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

/// What a seeded run draws randomness for; each purpose has its own streams.
#[derive(Clone, Copy)]
pub enum Stream {
    Plan = 1,
    Batch,
    Mask,
    Backend,
}

/// The seed of stream `k` of a purpose (epoch, batch or step index): splitmix64 of the run's seed,
/// the purpose and `k`.
pub fn mix(seed: u64, purpose: Stream, k: usize) -> u64 {
    let split = |z: u64| {
        let z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    split(split(split(seed) ^ purpose as u64) ^ k as u64)
}

/// Training batches in order, epoch after epoch of `Corpus::batches`. Unseeded, one stream plans
/// and augments them all, as earlier runs did, and every start opens a new epoch. Seeded, epoch `e`
/// is planned from stream `e` and batch `g` augmented from stream `g`, so a batch depends on the seed
/// and its index alone, and a resume at batch `g` continues the epoch it was cut in.
pub struct Loader<'a> {
    corpus: &'a Corpus,
    max_frames: usize,
    seed: Option<u64>,
    shared: Rng,
    epoch: usize,
    plan: Vec<Vec<Item>>,
    pos: usize,
    next: usize,
}

impl<'a> Loader<'a> {
    /// Starts at batch `start`; seeded, the batches before it are planned, not built.
    pub fn new(corpus: &'a Corpus, max_frames: usize, seed: Option<u64>, start: usize) -> Self {
        let mut l = Loader { corpus, max_frames, seed, shared: Rng(0x9E37_79B9_7F4A_7C15 ^ start as u64), epoch: 0, plan: Vec::new(), pos: 0, next: start };
        if seed.is_some() {
            l.next = 0;
            while l.next < start {
                if l.pos == l.plan.len() && !l.replan() {
                    break;
                }
                let skip = (start - l.next).min(l.plan.len() - l.pos);
                (l.pos, l.next) = (l.pos + skip, l.next + skip);
            }
        }
        l
    }

    fn replan(&mut self) -> bool {
        let mut own;
        let rng = match self.seed {
            Some(seed) => {
                own = Rng(mix(seed, Stream::Plan, self.epoch));
                &mut own
            }
            None => &mut self.shared,
        };
        self.plan = self.corpus.batches(&self.corpus.train, self.max_frames, rng);
        (self.pos, self.epoch) = (0, self.epoch + 1);
        !self.plan.is_empty()
    }

    /// The next batch's index and items, and whether they open an epoch (`plan` then holds it); `None`
    /// with nothing to train on.
    pub fn next_items(&mut self) -> Option<(usize, Vec<Item>, bool)> {
        let fresh = self.pos == self.plan.len();
        if fresh && !self.replan() {
            return None;
        }
        (self.pos, self.next) = (self.pos + 1, self.next + 1);
        Some((self.next - 1, self.plan[self.pos - 1].clone(), fresh))
    }

    /// The current epoch's batches.
    pub fn plan(&self) -> &[Vec<Item>] {
        &self.plan
    }

    /// Batch `g` made of `items`, augmented when `aug`: seeded from its own stream.
    pub fn build(&mut self, g: usize, items: &[Item], norm: &(Vec<f32>, Vec<f32>), aug: bool) -> Batch {
        let mut own;
        let rng = match self.seed {
            Some(seed) => {
                own = Rng(mix(seed, Stream::Batch, g));
                &mut own
            }
            None => &mut self.shared,
        };
        self.corpus.make_batch(items, norm, aug.then_some(rng))
    }
}

/// Utterances by (shard, reciter, surah, last ayah).
type ByAyah<'a> = HashMap<(usize, &'a str, u16, u16), Vec<usize>>;

impl Corpus {
    pub fn open(dir: &Path, valid_reciters: &[String], reference: &qv_text::reference::Reference) -> Result<Self> {
        // `dir` may list several directories separated by commas.
        let mut stems: Vec<std::path::PathBuf> = Vec::new();
        for d in dir.to_string_lossy().split(',') {
            stems.extend(
                std::fs::read_dir(d)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|e| e == "json"))
                    .map(|p| p.with_extension("")),
            );
        }
        stems.sort();
        let mut c = Corpus { shards: vec![], units: vec![], train: vec![], valid: vec![], stems: vec![], room_aug: 0.0, tempo: (0.9, 1.1), tempo_keep: 0.0, tempo_keep_words: 0, words: vec![], vtlp_inband: false, mic_noise: (0.0, 0.0, 0.0), noise_snr: (5.0, 30.0), mumble: 0.0, level_match: std::env::var("QV_LEVEL_MATCH").is_ok(), mixing: None, free_edges: vec![], pause_blank: None };
        for s in stems {
            let shard = Shard::open(&s)?;
            let si = c.shards.len();
            let units: Vec<Vec<u8>> = shard
                .index
                .iter()
                .map(|u| reference.span_units(u.surah, u.ayah_from, u.ayah_to).unwrap_or_default())
                .collect();
            c.words.push(shard.index.iter().map(|u| (u.ayah_from..=u.ayah_to).filter_map(|a| reference.verse(u.surah, a)).map(|v| v.word_count as u32).sum()).collect());
            for (ui, u) in shard.index.iter().enumerate() {
                let n = units[ui].len();
                if n == 0 || qv_model_frames(u.frames as usize) < n * 12 / 10 + 2 {
                    continue;
                }
                // `hash5`: hold out ~20% of learner speakers (UUID ids) by a stable hash.
                let hashed = valid_reciters.iter().any(|r| r == "hash5")
                    && u.reciter.len() == 36
                    && u.reciter.bytes().fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)) % 5 == 0;
                if hashed || valid_reciters.iter().any(|r| *r == u.reciter || r == "*") {
                    c.valid.push((si, ui));
                } else {
                    c.train.push((si, ui));
                }
            }
            c.shards.push(shard);
            c.units.push(units);
            c.stems.push(s);
        }
        Ok(c)
    }

    pub fn frames(&self, (s, u): (usize, usize)) -> usize {
        self.shards[s].index[u].frames as usize
    }

    /// Feature frames of a planned item, pauses included.
    pub fn item_frames(&self, it: &Item) -> usize {
        let prefix = match it.prefix {
            Some(Prefix::Tail { frames, .. }) => frames,
            Some(Prefix::Whole(p)) => self.frames((it.key.0, p)),
            None => 0,
        };
        it.pre + prefix + it.gap + self.frames(it.key) + it.post
    }

    fn free(&self, (s, u): (usize, usize)) -> bool {
        self.free_edges.contains(&self.shards[s].index[u].reciter)
    }

    /// Global per-bin mean and std over a sample of training utterances.
    pub fn norm_stats(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut sum = vec![0f64; N_MELS];
        let mut sq = vec![0f64; N_MELS];
        let mut count = 0f64;
        let step = (self.train.len() / n.max(1)).max(1);
        for &(s, u) in self.train.iter().step_by(step) {
            let f = self.shards[s].feats(&self.shards[s].index[u]);
            for row in f.chunks(N_MELS) {
                for (i, v) in row.iter().enumerate() {
                    let v = v.to_f32() as f64;
                    sum[i] += v;
                    sq[i] += v * v;
                }
                count += 1.0;
            }
        }
        let mean: Vec<f32> = sum.iter().map(|s| (s / count) as f32).collect();
        let std = sq.iter().zip(&mean).map(|(q, m)| ((q / count - (*m as f64).powi(2)).max(1e-6).sqrt()) as f32).collect();
        (mean, std)
    }

    fn by_ayah(&self, items: &[(usize, usize)]) -> ByAyah<'_> {
        let mut m = ByAyah::new();
        for &(s, u) in items {
            let x = &self.shards[s].index[u];
            m.entry((s, x.reciter.as_str(), x.surah, x.ayah_to)).or_default().push(u);
        }
        m
    }

    /// Clips of the ayah before utterance `(s, u)` by its reciter (the next index entry is that
    /// ayah for only about a tenth of the training clips).
    fn previous<'a>(&'a self, by_ayah: &'a ByAyah<'a>, (s, u): (usize, usize)) -> &'a [usize] {
        let x = &self.shards[s].index[u];
        x.ayah_from.checked_sub(1).and_then(|a| by_ayah.get(&(s, x.reciter.as_str(), x.surah, a))).map_or(&[], |v| v)
    }

    /// Draws one item's prefix and pauses.
    fn plan(&self, key: (usize, usize), m: &Mixing, by_ayah: &ByAyah<'_>, rng: &mut Rng) -> Item {
        let mut it = Item::plain(key);
        let r = rng.f();
        let prev = self.previous(by_ayah, key);
        if r < m.concat + m.context.0 && !prev.is_empty() {
            let p = prev[rng.below(prev.len())];
            let (lo, hi) = m.gap_range(rng);
            it.gap = lo + rng.below(hi - lo + 1);
            let pair = self.frames((key.0, p)) + it.gap + self.frames(key);
            it.prefix = Some(if r < m.concat && pair <= 3000 {
                Prefix::Whole(p)
            } else {
                let secs = m.context.1 + (m.context.2 - m.context.1) * rng.f();
                Prefix::Tail { utt: p, frames: ((secs * 100.0) as usize).min(self.frames((key.0, p))) }
            });
        }
        if rng.f() < m.edge_pause.0 {
            // Before an unlabelled prefix a pause would only cost compute.
            if !matches!(it.prefix, Some(Prefix::Tail { .. })) {
                it.pre = rng.below(m.edge_pause.1 + 1);
            }
            it.post = rng.below(m.edge_pause.1 + 1);
        }
        it
    }

    /// Length-bucketed batches whose padded size stays under `max_frames` (10 ms frames). Prefixes
    /// and pauses are planned first, so the bucketing sees each item's whole length.
    pub fn batches(&self, items: &[(usize, usize)], max_frames: usize, rng: &mut Rng) -> Vec<Vec<Item>> {
        let mut v = items.to_vec();
        rng.shuffle(&mut v);
        let mut planned: Vec<Item> = match &self.mixing {
            Some(m) => {
                // Prefixes come from `items` only, so validation audio stays out of training.
                let by_ayah = self.by_ayah(items);
                v.iter().map(|&k| self.plan(k, m, &by_ayah, rng)).collect()
            }
            None => v.iter().map(|&k| Item::plain(k)).collect(),
        };
        let mut out = Vec::new();
        for window in planned.chunks_mut(2000) {
            window.sort_by_key(|it| self.item_frames(it));
            let mut cur: Vec<Item> = Vec::new();
            for it in window.iter() {
                let longest = self.item_frames(it);
                if !cur.is_empty() && longest * (cur.len() + 1) > max_frames {
                    out.push(std::mem::take(&mut cur));
                }
                cur.push(*it);
            }
            if !cur.is_empty() {
                out.push(cur);
            }
        }
        rng.shuffle(&mut out);
        out
    }

    /// Validation ayahs after the last 3 s of the previous ayah by the same reciter and a `gap`-frame
    /// pause made as training pauses are (`limit` of them, evenly spaced, shortest first): the onset
    /// metric of `train::onsets`. With no gap the two recordings join as they are: khaalid's clips
    /// are trimmed tight, so most of his joins are splices with no pause at all.
    pub fn onset_items(&self, limit: usize, gap: usize) -> Vec<Item> {
        let by_ayah = self.by_ayah(&self.valid);
        let all: Vec<Item> = self
            .valid
            .iter()
            .filter_map(|&k| {
                let &p = self.previous(&by_ayah, k).first()?;
                Some(Item { key: k, prefix: Some(Prefix::Tail { utt: p, frames: self.frames((k.0, p)).min(ONSET_TAIL) }), gap, pre: 0, post: 0 })
            })
            .collect();
        let k = limit.min(all.len());
        let mut picked: Vec<Item> = (0..k).map(|i| all[i * all.len() / k]).collect();
        picked.sort_by_key(|it| self.item_frames(it));
        picked
    }

    /// For the log: how many of `items` have each kind of prefix, pauses and free edges; with
    /// `shares`, also the rates per source (free-edge clips, learners, studio reciters), which the
    /// clips available as prefixes decide as much as the probabilities do.
    pub fn describe<'a>(&self, items: impl IntoIterator<Item = &'a Item>, shares: bool) -> String {
        // [items, tails, wholes, edge-paused, gaps of 1.6 s or more] per source.
        let mut n = [[0usize; 5]; 3];
        for it in items {
            let source = if self.free(it.key) { 0 } else if self.shards[it.key.0].index[it.key.1].reciter.len() == 36 { 1 } else { 2 };
            let kinds = [true, matches!(it.prefix, Some(Prefix::Tail { .. })), matches!(it.prefix, Some(Prefix::Whole(_))), it.pre + it.post > 0, it.gap >= 160];
            n[source].iter_mut().zip(kinds).for_each(|(sum, k)| *sum += k as usize);
        }
        let all = |j: usize| n.iter().map(|r| r[j]).sum::<usize>();
        let mut line = format!("{} items: {} after a context tail, {} after the whole previous ayah, {} with edge pauses, {} with free edges", all(0), all(1), all(2), all(3), n[0][0]);
        if self.mixing.is_some_and(|m| m.gap_long.iter().any(|g| g.0 > 0.0)) {
            line += &format!(", {} with a gap of 1.6 s or more", all(4));
        }
        for (name, r) in ["free-edge", "learner", "studio"].iter().zip(&n).filter(|(_, r)| shares && r[0] > 0) {
            let pct = |j: usize| 100.0 * r[j] as f64 / r[0] as f64;
            line += &format!(" | {name} {}: {:.1}% tail, {:.1}% whole, {:.1}% edge-paused", r[0], pct(1), pct(2), pct(3));
        }
        line
    }

    fn normalized(&self, (s, u): (usize, usize), norm: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let raw = self.shards[s].feats(&self.shards[s].index[u]);
        let shift = if self.level_match { match_shift(raw.chunks(N_MELS).map(|r| r.iter().map(|v| v.to_f32()).sum::<f32>() / N_MELS as f32).collect()) } else { 0.0 };
        raw.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v.to_f32() + shift - norm.0[i]) / norm.1[i])).collect()
    }

    /// The audio of a planned item and its layout; `target` gains a whole prefix's units. Each pause
    /// is made of the silence of the clip next to it (`Silence`): the gap's of the utterance after it,
    /// so a pair of two tlog users never alternates between their noise floors.
    fn assemble(&self, it: &Item, cur: Vec<f32>, target: &mut Vec<u8>, norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng) -> (Vec<f32>, Layout) {
        let (s, u) = it.key;
        let prev = match it.prefix {
            Some(Prefix::Tail { utt, .. } | Prefix::Whole(utt)) => self.normalized((s, utt), norm),
            None => Vec::new(),
        };
        let own = Silence::of(&cur, norm);
        let mut x = Vec::with_capacity(self.item_frames(it) * N_MELS);
        let mut layout = Layout { unlabelled: 0, parts: Vec::new() };
        let rows = |x: &Vec<f32>| x.len() / N_MELS;
        if it.pre > 0 {
            let first = if matches!(it.prefix, Some(Prefix::Whole(_))) { Silence::of(&prev, norm) } else { own.clone() };
            first.pause(it.pre, rng, &mut x);
            layout.parts.push((0..it.pre, None));
        }
        match it.prefix {
            Some(Prefix::Tail { frames, .. }) => {
                x.extend_from_slice(&prev[prev.len() - frames * N_MELS..]);
                layout.unlabelled = rows(&x);
            }
            Some(Prefix::Whole(p)) => {
                let start = rows(&x);
                x.extend_from_slice(&prev);
                layout.parts.push((start..rows(&x), Some(self.units[s][p].len())));
                // No merging of a repeated unit across the boundary: the gap keeps the two apart.
                target.splice(0..0, self.units[s][p].iter().copied());
            }
            None => {}
        }
        for (frames, units) in [(it.gap, None), (cur.len() / N_MELS, Some(self.units[s][u].len())), (it.post, None)] {
            let start = rows(&x);
            match units {
                Some(_) => x.extend_from_slice(&cur),
                None => own.pause(frames, rng, &mut x),
            }
            layout.parts.push((start..rows(&x), units));
        }
        (x, layout)
    }

    /// Quietest frame of an utterance, used as its noise floor for synthetic pauses.
    fn floor_frame(x: &[f32]) -> Vec<f32> {
        x.chunks(N_MELS).min_by(|a, b| a.iter().sum::<f32>().total_cmp(&b.iter().sum::<f32>())).unwrap_or(&[0.0; N_MELS]).to_vec()
    }

    fn pause(floor: &[f32], frames: usize, rng: &mut Rng, out: &mut Vec<f32>) {
        for _ in 0..frames {
            out.extend(floor.iter().map(|v| v + 0.1 * (rng.f() - 0.5)));
        }
    }

    /// The augmentation's context step before `mixing`, kept so earlier runs replay draw for draw:
    /// the next index entries and pauses, but only within the batch's padded length `budget`, which
    /// a length-bucketed batch almost never leaves. Whether it joined any.
    fn unplanned_context(&self, (s, u): (usize, usize), x: &mut Vec<f32>, target: &mut Vec<u8>, budget: usize, norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng) -> bool {
        let floor = Self::floor_frame(x);
        let mut next = u + 1;
        if rng.f() < 0.35 {
            while next < self.shards[s].index.len() && next <= u + 3 {
                let (prev, cur) = (&self.shards[s].index[next - 1], &self.shards[s].index[next]);
                let gap = 10 + rng.below(90);
                if (cur.surah, cur.ayah_from) != (prev.surah, prev.ayah_to + 1) || x.len() / N_MELS + gap + cur.frames as usize > budget || self.units[s][next].is_empty() {
                    break;
                }
                Self::pause(&floor, gap, rng, x);
                x.extend(self.normalized((s, next), norm));
                let add = &self.units[s][next];
                let skip = (target.last() == add.first()) as usize;
                target.extend_from_slice(&add[skip..]);
                next += 1;
            }
        }
        if rng.f() < 0.5 {
            let room = budget.saturating_sub(x.len() / N_MELS);
            let (pre, post) = (rng.below(room.min(150) + 1), rng.below(room.min(150) + 1));
            let (pre, post) = if pre + post > room { (room / 2, room - room / 2) } else { (pre, post) };
            let mut y = Vec::with_capacity(x.len() + (pre + post) * N_MELS);
            Self::pause(&floor, pre, rng, &mut y);
            y.extend_from_slice(x);
            Self::pause(&floor, post, rng, &mut y);
            *x = y;
        }
        next > u + 1
    }

    pub fn make_batch(&self, items: &[Item], norm: &(Vec<f32>, Vec<f32>), aug: Option<&mut Rng>) -> Batch {
        let mut aug = aug;
        let budget = items.iter().map(|it| self.item_frames(it)).max().unwrap_or(0);
        let mut built = Vec::with_capacity(items.len());
        // Drawn only when enabled, so runs without it keep their random stream.
        let room = self.room_aug > 0.0 && aug.as_deref_mut().is_some_and(|rng| rng.f() < self.room_aug);
        for it in items {
            let (s, u) = it.key;
            let free = self.free(it.key);
            let mut x = self.normalized(it.key, norm);
            let mut target = self.units[s][u].clone();
            let mut layout = None;
            if it.prefix.is_some() || it.pre + it.gap + it.post > 0 {
                // Without augmentation (evaluation) the pauses still need draws: a fixed stream per item.
                let mut fixed = Rng(0x9E37_79B9_7F4A_7C15 ^ ((s as u64) << 32 | u as u64));
                let rng = aug.as_deref_mut().unwrap_or(&mut fixed);
                let (y, l) = self.assemble(it, x, &mut target, norm, rng);
                (x, layout) = (y, Some(l));
            }
            let mut breaths = 0;
            if let (Some(m), Some(l), Some(rng)) = (self.mixing.filter(|m| m.breath > 0.0), &layout, aug.as_deref_mut()) {
                breaths = breathe(&mut x, l, it.prefix.is_some(), m.breath, norm, rng).len();
            }
            let mut rate = 1.0;
            if let Some(rng) = aug.as_deref_mut() {
                let joined = self.mixing.is_none() && self.unplanned_context(it.key, &mut x, &mut target, budget, norm, rng);
                let layout = layout.get_or_insert_with(|| Layout::plain(x.len() / N_MELS, target.len()));
                let mut r = tempo_rate(self.tempo, self.tempo_keep, rng);
                // The item's first labelled utterance, when nothing is heard before it: an opening is also the
                // whole prefix of its ayah 2.
                let first = match it.prefix {
                    None => Some(u),
                    Some(Prefix::Whole(p)) => Some(p),
                    Some(Prefix::Tail { .. }) => None,
                };
                if self.tempo_keep_words > 0 && !joined && first.is_some_and(|f| self.words[s][f] as usize <= self.tempo_keep_words) {
                    r = 1.0;
                }
                if r != 1.0 {
                    let stretched = tempo(&x, r);
                    // Every labelled stretch must still hold its units, outside the pauses asked to be blank.
                    let (_, clips) = layout.model_frames(r, qv_model_frames(stretched.len() / N_MELS), free || self.pause_blank.is_some());
                    if clips.iter().all(|c| c.frames.len() >= c.units * 12 / 10 + 2) {
                        x = stretched;
                        rate = r;
                    }
                }
                vtlp(&mut x, 0.88 + 0.24 * rng.f(), self.vtlp_inband);
                // Studio recordings only: phone and learner clips already carry a real room.
                let reciter = &self.shards[s].index[u].reciter;
                let mut noised = room && reciter != "tlog" && reciter.len() != 36;
                let channel = noised.then(|| room_augment(&mut x, norm, rng, self.noise_snr, self.mumble));
                let (p, lo, hi) = self.mic_noise;
                if p > 0.0 && rng.f() < p {
                    let target = lo + (hi - lo) * rng.f();
                    mic_noise(&mut x, norm, rng, target, channel.as_ref());
                    noised = true;
                }
                // Noise had left augmented clips a median 7.6 dB louder than the listener would.
                if noised && p > 0.0 && self.level_match {
                    relevel(&mut x, norm);
                }
                // Random recording level: a raw log-mel shift of ±2 nats (about ±9 dB), applied in
                // the normalized domain as shift / std per bin.
                let gain = (rng.f() - 0.5) * if self.room_aug > 0.0 { 4.6 } else { 4.0 };
                for frame in x.chunks_mut(N_MELS) {
                    for (b, v) in frame.iter_mut().enumerate() {
                        *v += gain / norm.1[b];
                    }
                }
                spec_augment(&mut x, rng);
            }
            let layout = layout.unwrap_or_else(|| Layout::plain(x.len() / N_MELS, target.len()));
            let n = qv_model_frames(x.len() / N_MELS);
            let (from, clips) = layout.model_frames(rate, n, free);
            let blank = match self.pause_blank {
                Some((_, skip)) if !free => layout.blank(rate, n, from, skip),
                _ => Vec::new(),
            };
            built.push((x, target, from, free, clips, blank, breaths));
        }
        let t = built.iter().map(|(x, ..)| x.len() / N_MELS).max().unwrap_or(0);
        let b = built.len();
        let mut batch = Batch { feats: vec![0f32; b * t * N_MELS], b, t, lens: vec![], targets: vec![], loss_from: vec![], free: vec![], clips: vec![], blank: vec![], breaths: vec![] };
        for (i, (x, units, from, free, clips, blank, breaths)) in built.into_iter().enumerate() {
            batch.feats[i * t * N_MELS..i * t * N_MELS + x.len()].copy_from_slice(&x);
            batch.lens.push(x.len() / N_MELS);
            batch.targets.push(units);
            batch.loss_from.push(from);
            batch.free.push(free);
            batch.clips.push(clips);
            batch.blank.push(blank);
            batch.breaths.push(breaths);
        }
        batch
    }
}

fn qv_model_frames(t: usize) -> usize {
    qv_model::out_frames(t)
}

/// The level-match shift (see `Listener::match_level`) from each frame's mean raw log-mel: the louder
/// half of frames to -3.64 on average.
pub(crate) fn match_shift(mut level: Vec<f32>) -> f32 {
    level.sort_by(f32::total_cmp);
    let n = level.len();
    if n == 0 {
        return 0.0;
    }
    -3.64 - level[n / 2..].iter().sum::<f32>() / (n - n / 2) as f32
}

/// Mean raw log-mel per frame of normalized features, up to their level-match shift.
fn raw_level(x: &[f32], norm: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
    x.chunks(N_MELS).map(|r| r.iter().zip(norm.0.iter().zip(&norm.1)).map(|(v, (m, s))| v * s + m).sum::<f32>() / N_MELS as f32).collect()
}

/// Level-matches normalized features again (shift / std per bin), as the listener would.
fn relevel(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>)) {
    let shift = match_shift(raw_level(x, norm));
    for frame in x.chunks_mut(N_MELS) {
        for (b, v) in frame.iter_mut().enumerate() {
            *v += shift / norm.1[b];
        }
    }
}

/// One utterance's tempo from one draw: 1.0 with probability `keep`, else even over `range`.
fn tempo_rate(range: (f32, f32), keep: f32, rng: &mut Rng) -> f32 {
    let u = rng.f();
    if u < keep { 1.0 } else { range.0 + (range.1 - range.0) * ((u - keep) / (1.0 - keep)) }
}

/// Time-stretch features by linear interpolation between frames (rate > 1 = faster).
fn tempo(x: &[f32], rate: f32) -> Vec<f32> {
    let n = x.len() / N_MELS;
    let m = ((n as f32) / rate).floor() as usize;
    let mut out = Vec::with_capacity(m * N_MELS);
    for j in 0..m {
        let p = j as f32 * rate;
        let i = (p as usize).min(n - 1);
        let k = (i + 1).min(n - 1);
        let w = p - i as f32;
        for b in 0..N_MELS {
            out.push(x[i * N_MELS + b] * (1.0 - w) + x[k * N_MELS + b] * w);
        }
    }
    out
}

/// Vocal-tract length perturbation: warp the mel axis by `alpha` with linear interpolation. With
/// `inband` only the bins under the 5.9 kHz band limit move, read from under it: a whole-axis warp
/// pulls the floor above the limit into 4.8-5.9 kHz, where its normalized values, far off the scale
/// after a level shift, read as loud speech to `room_augment`, which buries the clip under noise.
fn vtlp(x: &mut [f32], alpha: f32, inband: bool) {
    let top = if inband { band_top() } else { N_MELS };
    let mut row = [0f32; N_MELS];
    for frame in x.chunks_mut(N_MELS) {
        for (f, r) in row.iter_mut().enumerate().take(top) {
            let p = (f as f32 * alpha).min((top - 1) as f32);
            let i = p as usize;
            let k = (i + 1).min(top - 1);
            let w = p - i as f32;
            *r = frame[i] * (1.0 - w) + frame[k] * w;
        }
        frame[..top].copy_from_slice(&row[..top]);
    }
}

/// Centre frequency (Hz) of mel bin `b` (80 bins over 20 Hz–8 kHz, as `qv_audio::fbank`).
fn mel_hz(b: usize) -> f32 {
    let mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(20.0), mel(8000.0));
    700.0 * (((lo + (hi - lo) * (b + 1) as f32 / (N_MELS + 1) as f32) / 1127.0).exp() - 1.0)
}

/// The first bin at or above the 5.9 kHz band limit of the features.
fn band_top() -> usize {
    (0..N_MELS).find(|&b| mel_hz(b) >= 5900.0).unwrap_or(N_MELS)
}

/// The bins whose centres lie in `lo..hi` Hz.
fn bins(lo: f32, hi: f32) -> Range<usize> {
    let a = (0..N_MELS).find(|&b| mel_hz(b) >= lo).unwrap_or(N_MELS);
    a..(a..N_MELS).find(|&b| mel_hz(b) >= hi).unwrap_or(N_MELS)
}

/// Power per mel band of a synthetic stationary noise, summing to 1. Band power is the spectral
/// density at the band centre times the band width (∝ 700 + f); nothing above the 5.9 kHz band limit.
fn noise_shape(rng: &mut Rng) -> [f32; N_MELS] {
    let kind = rng.below(5);
    let fc = 300.0 + 1700.0 * rng.f();
    let mut shape = [0f32; N_MELS];
    for (b, v) in shape.iter_mut().enumerate() {
        let f = mel_hz(b);
        let density = match kind {
            0 => 1.0 / f,                          // pink
            1 => 1.0 / (f * f),                    // brown
            2 => 1.0 / (1.0 + (f / fc).powi(2)),   // fan, air conditioner
            3 => 1.0,                              // hiss
            _ => 0.02 / f,                         // hum: a pink bed under the harmonics below
        };
        // Microphones and rooms roll off below ~150 Hz; without this brown noise and hum put all
        // their power into the two lowest bands, far outside anything recorded.
        let rolloff = (f / (f + 150.0)).powi(2);
        *v = if f < 5900.0 { density * rolloff * (700.0 + f) } else { 0.0 };
    }
    let sum: f32 = shape.iter().sum();
    shape.iter_mut().for_each(|v| *v /= sum);
    if kind == 4 {
        let f0 = if rng.below(2) == 0 { 50.0 } else { 60.0 };
        for h in 1..=8 {
            let b = (0..N_MELS).min_by(|&a, &c| (mel_hz(a) - f0 * h as f32).abs().total_cmp(&(mel_hz(c) - f0 * h as f32).abs())).unwrap();
            shape[b] += 0.6f32.powi(h) * (f0 * h as f32 / (f0 * h as f32 + 150.0)).powi(2);
        }
        let sum: f32 = shape.iter().sum();
        shape.iter_mut().for_each(|v| *v /= sum);
    }
    shape
}

/// Mel power of normalized features.
fn power(x: &[f32], norm: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
    x.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(b, v)| (v * norm.1[b] + norm.0[b]).exp())).collect()
}

/// Room and device simulation on normalized log-mel features (DESIGN §7.3): late reverberation as
/// an exponential tail on each band's power envelope (T60 0.2–0.8 s), additive stationary noise at
/// 5–30 dB SNR, and a smooth microphone response (±6 dB) with an optional narrow-band cutoff. Returns
/// the device, for noise added after it (`mic_noise`): its response per bin (nats) and the first bin of
/// its cutoff.
// The curve's 6.283 and 3.1416 stay as they are, so earlier runs' batches replay (`batches_replay_run_d`).
#[allow(clippy::approx_constant)]
fn room_augment(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng, snr: (f32, f32), mumble: f32) -> ([f32; N_MELS], usize) {
    let n = x.len() / N_MELS;
    if n == 0 {
        return ([0.0; N_MELS], N_MELS);
    }
    let mut p = power(x, norm);
    if rng.f() < 0.5 {
        let t60 = 0.2 + 0.6 * rng.f();
        let decay = 10f32.powf(-6.0 * 0.01 / t60);
        // Reverberant-to-direct energy between -10 and 0 dB.
        let ratio = 10f32.powf(-rng.f());
        let c = ratio * (1.0 - decay) / decay;
        for b in 0..N_MELS {
            let mut tail = 0f32;
            for t in 0..n {
                let direct = p[t * N_MELS + b];
                p[t * N_MELS + b] = direct + tail;
                tail = decay * (tail + c * direct);
            }
        }
    }
    // Mumbling: 1-3 s of the speech low-passed at ~500 Hz and 10 dB quieter (heard, but not its
    // consonants). Drawn only when enabled, so runs without it keep their random stream.
    if mumble > 0.0 && rng.f() < mumble {
        let len = (100 + rng.below(201)).min(n);
        let t0 = rng.below(n - len + 1);
        let cut = (0..N_MELS).find(|&b| mel_hz(b) > 500.0).unwrap_or(N_MELS);
        for frame in p.chunks_mut(N_MELS).skip(t0).take(len) {
            for (b, v) in frame.iter_mut().enumerate() {
                *v *= if b >= cut { 1e-3 } else { 0.1 };
            }
        }
    }
    if rng.f() < 0.8 {
        let mut level: Vec<f32> = p.chunks(N_MELS).map(|r| r.iter().sum()).collect();
        level.sort_by(f32::total_cmp);
        let speech = level[n / 2..].iter().sum::<f32>() / (n - n / 2) as f32;
        let snr_db = snr.0 + (snr.1 - snr.0) * rng.f();
        let noise = speech / 10f32.powf(snr_db / 10.0);
        let shape = noise_shape(rng);
        let mut drift = 0f32;
        for frame in p.chunks_mut(N_MELS) {
            drift = (drift + 0.1 * (rng.f() - 0.5)).clamp(-0.35, 0.35);
            let g = noise * drift.exp();
            for (v, s) in frame.iter_mut().zip(&shape) {
                *v += g * s * (0.6 + 0.8 * rng.f());
            }
        }
    }
    let mut curve = [0f32; N_MELS];
    let mut cutoff = N_MELS;
    if rng.f() < 0.5 {
        for _ in 0..2 {
            let (amp, k, phase) = (0.69 * (2.0 * rng.f() - 1.0), 0.5 + 2.5 * rng.f(), 6.283 * rng.f());
            for (b, c) in curve.iter_mut().enumerate() {
                *c += amp * (k * 3.1416 * b as f32 / N_MELS as f32 + phase).cos();
            }
        }
        if rng.f() < 0.3 {
            let fc = 3400.0 + 2500.0 * rng.f();
            cutoff = (0..N_MELS).find(|&b| mel_hz(b) > fc).unwrap_or(N_MELS);
        }
    }
    let floor: Vec<f32> = (0..N_MELS).map(|b| p.iter().skip(b).step_by(N_MELS).cloned().fold(f32::MAX, f32::min)).collect();
    // Bands above the 5.9 kHz band limit sit at the floor with a tiny variance; leave them alone.
    let top = band_top();
    for (t, frame) in x.chunks_mut(N_MELS).enumerate() {
        for (b, v) in frame.iter_mut().enumerate().take(top) {
            let e = if b >= cutoff { floor[b] } else { p[t * N_MELS + b] };
            // Never above what loud speech reaches in a band (about +3 after normalization).
            *v = ((e.max(f32::EPSILON).ln() + curve[b] - norm.0[b]) / norm.1[b]).min(v.max(3.0));
        }
    }
    (curve, cutoff)
}

thread_local! {
    /// The features' filterbank, for noise made as a waveform.
    static FBANK: qv_audio::fbank::Fbank = qv_audio::fbank::Fbank::new();
}

/// Mel power rows of a 16 kHz waveform through the features' own front end: `to_16k`'s 5.9 kHz band
/// limit, then the fbank (pre-emphasis, Povey window, mel filters). The 64 samples at either end only
/// feed the band limit, which pads with zeros.
fn fbank_power(wave: &[f32]) -> Vec<f32> {
    let band = qv_audio::resample::to_16k(wave, qv_audio::SAMPLE_RATE);
    FBANK.with(|f| f.compute(&band[64..band.len() - 64])).into_iter().map(f32::exp).collect()
}

/// `len` samples of stationary noise at 16 kHz, filtered from uniform white noise (a frame of the
/// fbank sums 400 samples, so its spectrum is Gaussian all the same): pink (one-pole sections every
/// 3x from 8 Hz, each but the last with a zero √3 above it: within 0.8 dB of 1/f over 30 Hz–5.9 kHz),
/// brown (a pole at 20 Hz), a fan (a pole at `fc`), hiss, or hum: pink with eight harmonics of `f0`
/// at `noise_shape`'s powers against it (`kind` 0-4).
fn noise_wave(kind: usize, fc: f32, f0: f32, len: usize, rng: &mut Rng) -> Vec<f32> {
    let at = |hz: f32| (-std::f32::consts::TAU * hz / 16000.0).exp();
    // (pole, zero) of each section (1 - zero/z) / (1 - pole/z).
    let sections: Vec<(f32, f32)> = match kind {
        0 | 4 => (0..7).map(|i| (at(8.0 * 3f32.powi(i)), if i < 6 { at(8.0 * 3f32.powi(i) * 3f32.sqrt()) } else { 0.0 })).collect(),
        1 => vec![(at(20.0), 0.0)],
        2 => vec![(at(fc), 0.0)],
        _ => vec![],
    };
    // Each section's input and output a sample ago; 4000 samples, 12 time constants of the 8 Hz
    // pole, settle them before the noise starts.
    let mut state = vec![(0f32, 0f32); sections.len()];
    let mut wave = Vec::with_capacity(len);
    for i in 0..len + 4000 {
        let mut v = 2.0 * rng.f() - 1.0;
        for (&(pole, zero), (x1, y1)) in sections.iter().zip(&mut state) {
            let y = v - zero * *x1 + pole * *y1;
            (*x1, *y1) = (v, y);
            v = y;
        }
        if i >= 4000 {
            wave.push(v);
        }
    }
    if kind == 4 {
        let bed = wave.iter().map(|v| v * v).sum::<f32>() / len as f32;
        for h in 1..=8 {
            let f = f0 * h as f32;
            let amp = (2.0 * bed * 0.6f32.powi(h) * (f / (f + 150.0)).powi(2)).sqrt();
            let (w, phase) = (std::f32::consts::TAU * f / 16000.0, std::f32::consts::TAU * rng.f());
            wave.iter_mut().enumerate().for_each(|(t, v)| *v += amp * (w * t as f32 + phase).cos());
        }
    }
    wave
}

/// `n` frames of stationary noise of a random kind (`noise_wave`) through the front end
/// (`fbank_power`), on `room_augment`'s ±0.35 nat drift. Made so, its spectrum, band edge and
/// fluctuation (about Exp(1) in the low bands, shared with the neighbouring bands, barely with the
/// next frame) are a recording's: rows drawn band by band from a spectrum cost the model what smooth
/// noise does (DESIGN §37).
fn noise_rows(n: usize, rng: &mut Rng) -> Vec<f32> {
    let kind = rng.below(5);
    let fc = 300.0 + 1700.0 * rng.f();
    let f0 = if rng.below(2) == 0 { 50.0 } else { 60.0 };
    let mut rows = fbank_power(&noise_wave(kind, fc, f0, (n - 1) * 160 + 528, rng));
    let mut drift = 0f32;
    for row in rows.chunks_mut(N_MELS) {
        drift = (drift + 0.1 * (rng.f() - 0.5)).clamp(-0.35, 0.35);
        row.iter_mut().for_each(|v| *v *= drift.exp());
    }
    rows
}

/// Bins centred within 150–3000 Hz, the voice band of `qv_audio::level::voice`.
const VOICE: Range<usize> = 5..53;

/// The far-microphone analysis' contrast in 1.2–3.4 kHz (dB) of the power rows `p + s·noise`: the
/// frames whose voice-band level is at or above its 70th percentile against those at or below its
/// 10th, as the level of their mean log-mel spectrum in 1.2–1.8, 1.8–2.5 and 2.5–3.4 kHz, averaged.
/// The user's far sessions measure 7.8 (r4) to 19.5 dB (s1) on it, phone clips a median of 22.1 and
/// a 5th percentile of 8.6.
fn contrast(p: &[f32], noise: &[f32], s: f32) -> f32 {
    let n = p.len() / N_MELS;
    let voice = |r: &[f32]| r[VOICE].iter().sum::<f32>();
    let level: Vec<f32> = p.chunks(N_MELS).zip(noise.chunks(N_MELS)).map(|(a, e)| (voice(a) + s * voice(e)).ln()).collect();
    let mut sorted = level.clone();
    sorted.sort_by(f32::total_cmp);
    // Interpolated between ranks, as numpy's percentiles are.
    let at = |q: f32| {
        let i = q * (n - 1) as f32;
        let k = i as usize;
        sorted[k] + i.fract() * (sorted[(k + 1).min(n - 1)] - sorted[k])
    };
    let (loud, quiet) = (at(0.7), at(0.1));
    let groups = [bins(1200.0, 1800.0), bins(1800.0, 2500.0), bins(2500.0, 3400.0)];
    // Per group, ln of the mean power of the mean log-mel spectrum of the rows `keep` takes.
    let levels = |keep: &dyn Fn(f32) -> bool| -> Vec<f32> {
        let rows: Vec<usize> = (0..n).filter(|&t| keep(level[t])).collect();
        let spectrum = |b: usize| rows.iter().map(|&t| (p[t * N_MELS + b] + s * noise[t * N_MELS + b]).ln()).sum::<f32>() / rows.len() as f32;
        groups.iter().map(|g| (g.clone().map(|b| spectrum(b).exp()).sum::<f32>() / g.len() as f32).ln()).collect()
    };
    let (speech, floor) = (levels(&|l| l >= loud), levels(&|l| l <= quiet));
    10.0 / std::f32::consts::LN_10 * speech.iter().zip(&floor).map(|(a, b)| a - b).sum::<f32>() / groups.len() as f32
}

/// Stationary noise as a far or cheap microphone records it (DESIGN §37): `noise_rows`, through the
/// device `channel` that `room_augment` made for this utterance if it made one (its response, nothing
/// from its cutoff up), scaled by bisection until the utterance's `contrast` is `target` dB (one
/// already under it gets next to none), and added to the power of every bin. No ceiling: noise only
/// adds power, and a ceiling turns loud noise into constant rows.
fn mic_noise(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng, target: f32, channel: Option<&([f32; N_MELS], usize)>) {
    let n = x.len() / N_MELS;
    if n == 0 {
        return;
    }
    let mut noise = noise_rows(n, rng);
    if let Some((curve, cutoff)) = channel {
        for row in noise.chunks_mut(N_MELS) {
            row.iter_mut().zip(curve).enumerate().for_each(|(b, (v, c))| *v = if b < *cutoff { *v * c.exp() } else { 0.0 });
        }
    }
    let p = power(x, norm);
    // Searched from the scale that gives the noise the 1.2–3.4 kHz power of the louder half of the frames.
    let band = bins(1200.0, 3400.0);
    let mut speech: Vec<f32> = p.chunks(N_MELS).map(|r| r[band.clone()].iter().sum::<f32>()).collect();
    speech.sort_by(f32::total_cmp);
    let have = noise.chunks(N_MELS).map(|r| r[band.clone()].iter().sum::<f32>()).sum::<f32>() / n as f32;
    let even = (speech[n / 2..].iter().sum::<f32>() / (n - n / 2) as f32).ln() - have.max(f32::MIN_POSITIVE).ln();
    let (mut lo, mut hi) = (even - 12.0, even + 4.0);
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if contrast(&p, &noise, mid.exp()) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s = (0.5 * (lo + hi)).exp();
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((p[i] + s * noise[i]).max(f32::MIN_POSITIVE).ln() - norm.0[i % N_MELS]) / norm.1[i % N_MELS];
    }
}

thread_local! {
    /// Mean mel power per bin of white noise through the front end, which a breath's spectrum is set against.
    static WHITE: [f32; N_MELS] = {
        let n = 2000;
        let rows = fbank_power(&noise_wave(3, 0.0, 0.0, (n - 1) * 160 + 528, &mut Rng(0x2545_F491_4F6C_DD1D)));
        let mut mean = [0f32; N_MELS];
        rows.chunks(N_MELS).for_each(|r| mean.iter_mut().zip(r).for_each(|(m, v)| *m += v / n as f32));
        mean
    };
}

/// A breath `breathe` placed: its first feature frame in the item, its length, its spectrum's peak (Hz)
/// and how far its 1.2-3.4 kHz power sits under the clip's speech (dB; the last two for the tests).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
struct Breath {
    start: usize,
    len: usize,
    peak: f32,
    below: f32,
}

/// `n` mel power rows of a breath: white noise through the front end with its mean spectrum (band power
/// per bin) rising 6 dB/oct to `peak` Hz and falling 3 dB/oct above it, the front end's own band edge
/// kept, a raised-cosine attack and decay of `attack` and `decay` frames (shortened together to fit),
/// and a 1.2-3.4 kHz power of `band` where the envelope is whole.
fn breath_rows(n: usize, peak: f32, attack: usize, decay: usize, band: f32, rng: &mut Rng) -> Vec<f32> {
    let mut rows = fbank_power(&noise_wave(3, 0.0, 0.0, (n - 1) * 160 + 528, rng));
    let top = band_top();
    let shape: Vec<f32> = WHITE.with(|white| {
        (0..N_MELS)
            .map(|b| {
                let k = b.min(top - 1);
                let f = mel_hz(k);
                (if f <= peak { (f / peak).powi(2) } else { peak / f }) / white[k]
            })
            .collect()
    });
    rows.chunks_mut(N_MELS).for_each(|r| r.iter_mut().zip(&shape).for_each(|(v, s)| *v *= s));
    let voiced = bins(1200.0, 3400.0);
    let mean = rows.chunks(N_MELS).map(|r| r[voiced.clone()].iter().sum::<f32>()).sum::<f32>() / n as f32;
    let g = band / mean.max(f32::MIN_POSITIVE);
    let (a, e) = if attack + decay > n { (attack * n / (attack + decay), decay * n / (attack + decay)) } else { (attack, decay) };
    let rise = |k: f32, of: usize| 0.5 - 0.5 * (std::f32::consts::PI * k / of as f32).cos();
    for (t, r) in rows.chunks_mut(N_MELS).enumerate() {
        let env = if t < a { rise(t as f32 + 0.5, a) } else if t >= n - e { rise((n - t) as f32 - 0.5, e) } else { 1.0 };
        r.iter_mut().for_each(|v| *v *= g * env);
    }
    rows
}

/// The speech power of a clip in 1.2-3.4 kHz: the mean over the louder half of its frames, ranked by
/// level as `Silence::of` ranks them.
fn speech_band(x: &[f32], norm: &(Vec<f32>, Vec<f32>)) -> f32 {
    let level = raw_level(x, norm);
    let mut order: Vec<usize> = (0..level.len()).collect();
    order.sort_by(|&a, &b| level[a].total_cmp(&level[b]));
    let (n, voiced) = (order.len(), bins(1200.0, 3400.0));
    let power = |t: usize| voiced.clone().map(|b| (x[t * N_MELS + b] * norm.1[b] + norm.0[b]).exp()).sum::<f32>();
    order[n / 2..].iter().map(|&t| power(t)).sum::<f32>() / (n - n / 2).max(1) as f32
}

/// One breath of `len` frames from feature frame `start` of `x`: a peak in 1.0-2.5 kHz, a 60-150 ms attack,
/// a 100-250 ms decay, 6-22 dB under `speech` in 1.2-3.4 kHz, added to the power of the rows under it.
fn add_breath(x: &mut [f32], start: usize, len: usize, speech: f32, norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng) -> Breath {
    let peak = 1000.0 + 1500.0 * rng.f();
    let (attack, decay) = (6 + rng.below(10), 10 + rng.below(16));
    let below = 6.0 + 16.0 * rng.f();
    let rows = breath_rows(len, peak, attack, decay, speech * 10f32.powf(-below / 10.0), rng);
    for (frame, row) in x[start * N_MELS..(start + len) * N_MELS].chunks_mut(N_MELS).zip(rows.chunks(N_MELS)) {
        for (b, (v, add)) in frame.iter_mut().zip(row).enumerate() {
            *v = (((*v * norm.1[b] + norm.0[b]).exp() + add).ln() - norm.0[b]) / norm.1[b];
        }
    }
    Breath { start, len, peak, below }
}

/// Breaths in a planned item's pauses, as a reader takes them between ayahs (DESIGN §38), with probability
/// `p` in the gap after a prefix and in the post pause, never in a pre pause, which follows no speech: from
/// 0.1-0.6 s after the speech before it, 0.25-0.9 s long and cut to the pause, and in a quarter of the gaps
/// of 1.5 s or more a second one of 0.25-0.5 s in the gap's last 0.5 s. Added to the assembled audio, so
/// tempo, VTLP, `room_augment`'s device and `mic_noise` reach them as they reach the rest.
fn breathe(x: &mut [f32], layout: &Layout, prefixed: bool, p: f32, norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng) -> Vec<Breath> {
    // `assemble` ends every layout with the gap, the utterance and the post pause.
    let k = layout.parts.len();
    let cur = layout.parts[k - 2].0.clone();
    let speech = speech_band(&x[cur.start * N_MELS..cur.end * N_MELS], norm);
    let mut placed = Vec::new();
    for (pause, gap) in [(prefixed.then(|| layout.parts[k - 3].0.clone()), true), (Some(layout.parts[k - 1].0.clone()), false)] {
        let Some(pause) = pause.filter(|r| !r.is_empty()) else { continue };
        if rng.f() >= p {
            continue;
        }
        let (at, len) = (10 + rng.below(51), 25 + rng.below(66));
        if pause.len() < at + 25 {
            continue;
        }
        let first = add_breath(x, pause.start + at, len.min(pause.len() - at), speech, norm, rng);
        placed.push(first);
        if gap && pause.len() >= 150 && rng.f() < 0.25 {
            let len = 25 + rng.below(26);
            let start = pause.end - 50 + rng.below(50 - len + 1);
            if start >= first.start + first.len {
                placed.push(add_breath(x, start, len, speech, norm, rng));
            }
        }
    }
    placed
}

fn spec_augment(x: &mut [f32], rng: &mut Rng) {
    let n = x.len() / N_MELS;
    for _ in 0..2 {
        let w = rng.below(15);
        let f0 = rng.below(N_MELS - w);
        for t in 0..n {
            x[t * N_MELS + f0..t * N_MELS + f0 + w].fill(0.0);
        }
    }
    let masks = (n / 100).min(10);
    for _ in 0..masks {
        let w = rng.below((n / 20).clamp(1, 40));
        let t0 = rng.below(n.saturating_sub(w).max(1));
        x[t0 * N_MELS..(t0 + w).min(n) * N_MELS].fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_augment_is_finite_and_bounded() {
        let norm = (vec![-6.0f32; N_MELS], vec![3.0f32; N_MELS]);
        let mut rng = Rng(7);
        for _ in 0..200 {
            // 2 s of "speech" bursts over a quiet floor.
            let clean: Vec<f32> = (0..200 * N_MELS).map(|i| if (i / N_MELS / 20).is_multiple_of(2) { 1.0 + 0.3 * rng.f() } else { -2.0 + 0.1 * rng.f() }).collect();
            let mut x = clean.clone();
            room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.5);
            assert!(x.iter().all(|v| v.is_finite()));
            // Total power of the loud frames grows by at most reverb (x2), noise at 5 dB with its
            // modulation (x1.7) and the microphone curve (x4): 2.6 nats; a cutoff can only lower it.
            let power = |v: &[f32]| v.iter().take(20 * N_MELS).map(|a| (a * 3.0 - 6.0).exp()).sum::<f32>().ln();
            let d = power(&x) - power(&clean);
            assert!(d < 2.7, "loud frames gained {d} nats");
        }
        let s = noise_shape(&mut rng);
        assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-3 && s[N_MELS - 1] == 0.0);
    }

    /// Two shards in `dir`: reciter "a" reading 2:1–6, and tlog clips of 2:1–3 (two of 2:2). Each
    /// clip's first fifth is silence (about -6), the rest loud (above 1).
    fn tiny_corpus(dir: &Path) -> Corpus {
        use qv_audio::store::{ShardWriter, Utt};
        let (mut shards, mut units, mut stems) = (vec![], vec![], vec![]);
        for (name, reciter, ayahs, lens) in [("a", "a", vec![1u16, 2, 3, 4, 5, 6], vec![300, 500, 200, 800, 400, 600]), ("t", "tlog", vec![1, 2, 2, 3], vec![250, 350, 300, 450])] {
            let stem = dir.join(name);
            let mut w = ShardWriter::create(&stem).unwrap();
            for (k, (&ayah, &n)) in ayahs.iter().zip(&lens).enumerate() {
                let feats: Vec<f32> = (0..n * N_MELS).map(|i| if i / N_MELS < n / 5 { -6.0 - 0.01 * (i % 7) as f32 } else { 1.0 + 0.1 * ((i + k) % 5) as f32 }).collect();
                w.push(Utt { reciter: reciter.into(), surah: 2, ayah_from: ayah, ayah_to: ayah, offset: 0, frames: 0, units: vec![] }, &feats).unwrap();
            }
            w.finish().unwrap();
            shards.push(Shard::open(&stem).unwrap());
            units.push(ayahs.iter().map(|&a| vec![a as u8, 10, 20 + a as u8]).collect::<Vec<_>>());
            stems.push(stem);
        }
        let train = (0..2).flat_map(|s| (0..shards[s].index.len()).map(move |u| (s, u))).collect();
        let words = shards.iter().map(|s| vec![3; s.index.len()]).collect();
        Corpus { shards, units, train, valid: vec![], stems, room_aug: 0.0, tempo: (1.0, 1.0), tempo_keep: 0.0, tempo_keep_words: 0, words, vtlp_inband: false, mic_noise: (0.0, 0.0, 0.0), noise_snr: (5.0, 30.0), mumble: 0.0, level_match: false, mixing: None, free_edges: vec!["tlog".into()], pause_blank: None }
    }

    /// FNV-1a over a batch: audio, lengths, targets, loss starts and clips.
    fn hash_batch(h: &mut u64, b: &Batch) {
        let mut eat = |bytes: &[u8]| bytes.iter().for_each(|&x| *h = (*h ^ x as u64).wrapping_mul(0x100_0000_01b3));
        b.feats.iter().for_each(|v| eat(&v.to_bits().to_le_bytes()));
        for i in 0..b.b {
            eat(&[b.lens[i], b.loss_from[i], b.free[i] as usize].map(|v| v as u64).map(u64::to_le_bytes).concat());
            eat(&b.targets[i]);
            b.clips[i].iter().for_each(|c| eat(&[c.frames.start, c.frames.end, c.units].map(|v| v as u64).map(u64::to_le_bytes).concat()));
        }
    }

    /// Run D's augmentation of a fixed corpus and stream (room augmentation, mumbling, level matching, tempo
    /// 0.7-2.0), with mixing and with the legacy context step: the hashes of the batches and of the stream after
    /// each were recorded before run E's knobs existed, and with those knobs at their defaults they still hold.
    #[test]
    fn batches_replay_run_d() {
        let norm: (Vec<f32>, Vec<f32>) = ((0..N_MELS).map(|b| -4.0 + 0.02 * b as f32).collect(), (0..N_MELS).map(|b| 2.5 + 0.01 * b as f32).collect());
        let mut got = Vec::new();
        for (mixing, want) in [(true, 0x4115_b37b_e82c_103bu64), (false, 0x2edb_0cba_df2d_b773)] {
            let dir = std::env::temp_dir().join(format!("qv-golden-{mixing}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let mut c = tiny_corpus(&dir);
            (c.room_aug, c.mumble, c.noise_snr, c.tempo, c.level_match) = (0.5, 0.15, (0.0, 30.0), (0.7, 2.0), true);
            if mixing {
                c.mixing = Some(Mixing { context: (0.4, 2.0, 6.0), concat: 0.15, gap: (20, 160), edge_pause: (0.5, 100), ..Default::default() });
            }
            let (mut rng, mut h) = (Rng(77), 0xcbf2_9ce4_8422_2325u64);
            for epoch in 0..4 {
                for items in c.batches(&c.train, 1600, &mut rng) {
                    hash_batch(&mut h, &c.make_batch(&items, &norm, Some(&mut rng)));
                    h = (h ^ rng.0).wrapping_mul(0x100_0000_01b3);
                    if epoch == 0 {
                        hash_batch(&mut h, &c.make_batch(&items, &norm, None));
                    }
                }
            }
            std::fs::remove_dir_all(&dir).unwrap();
            got.push((h, want));
        }
        assert!(got.iter().all(|(h, want)| h == want), "{got:#x?}");
    }

    /// Run E's recipe (DESIGN §37) on the fixed corpus through the seeded loader, augmented and not: the hash
    /// was recorded before run F's knobs existed, and with those knobs at their defaults it still holds.
    #[test]
    fn batches_replay_run_e() {
        let dir = std::env::temp_dir().join(format!("qv-golden-e-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = tiny_corpus(&dir);
        (c.room_aug, c.mumble, c.noise_snr, c.tempo, c.level_match, c.tempo_keep, c.tempo_keep_words, c.vtlp_inband, c.mic_noise) = (0.5, 0.15, (0.0, 30.0), (0.8, 2.0), true, 0.3, 5, true, (0.5, 5.0, 20.0));
        (c.free_edges, c.words) = (vec![], vec![vec![3, 8, 2, 7, 4, 9], vec![6, 2, 9, 4]]);
        c.mixing = Some(Mixing { context: (0.4, 2.0, 6.0), concat: 0.15, gap: (20, 160), edge_pause: (0.5, 100), ..Default::default() });
        let norm = model_norm();
        let (mut l, mut h) = (Loader::new(&c, 1600, Some(5), 0), 0xcbf2_9ce4_8422_2325u64);
        for k in 0..40 {
            let (g, items, _) = l.next_items().unwrap();
            hash_batch(&mut h, &l.build(g, &items, &norm, k % 4 != 3));
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(h, 0x17e3_b351_147b_8bb0, "{h:#x}");
    }

    /// Feature-frame spans of an item's pre pause, gap and post pause.
    fn pause_spans(c: &Corpus, it: &Item) -> [Range<usize>; 3] {
        let total = c.item_frames(it);
        let gap = total - it.post - c.frames(it.key) - it.gap;
        [0..it.pre, gap..gap + it.gap, total - it.post..total]
    }

    #[test]
    fn planned_items_are_built_as_planned() {
        let dir = std::env::temp_dir().join(format!("qv-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = tiny_corpus(&dir);
        c.mixing = Some(Mixing { context: (0.5, 0.5, 1.0), concat: 0.3, gap: (20, 40), edge_pause: (0.5, 30), ..Default::default() });
        c.pause_blank = Some((1.0, 4));
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let mut rng = Rng(5);
        // [tails, wholes, edge-paused] per shard, batches of more than one item, frames asked to be blank.
        let (mut kinds, mut shared, mut blank) = ([[0; 3]; 2], 0, [0; 2]);
        for _ in 0..20 {
            for items in c.batches(&c.train, 1600, &mut rng) {
                // Bucketed on whole lengths, the padded batch stays in budget (on clip lengths alone,
                // prefixed items overflow it).
                let longest = items.iter().map(|it| c.item_frames(it)).max().unwrap();
                assert!(items.len() == 1 || longest * items.len() <= 1600);
                shared += (items.len() > 1) as usize;
                let b = c.make_batch(&items, &norm, None);
                for (i, it) in items.iter().enumerate() {
                    let (s, u) = it.key;
                    let rows = |a: usize, z: usize| &b.feats[(i * b.t + a) * N_MELS..(i * b.t + z) * N_MELS];
                    let cur = c.normalized(it.key, &norm);
                    let start = b.lens[i] - it.post - cur.len() / N_MELS;
                    let n = qv_model_frames(b.lens[i]);
                    assert_eq!((b.lens[i], b.free[i]), (c.item_frames(it), s == 1));
                    assert_eq!(rows(start, start + cur.len() / N_MELS), &cur[..]);
                    let mut first = cur.clone();
                    let units: Vec<usize> = match it.prefix {
                        Some(Prefix::Tail { utt, frames }) => {
                            kinds[s][0] += 1;
                            let prev = c.normalized((s, utt), &norm);
                            assert_eq!(rows(0, frames), &prev[prev.len() - frames * N_MELS..]);
                            assert_eq!((b.loss_from[i], &b.targets[i], it.pre), (frames.div_ceil(4), &c.units[s][u], 0));
                            assert_eq!(c.shards[s].index[utt].ayah_to + 1, c.shards[s].index[u].ayah_from);
                            vec![3]
                        }
                        Some(Prefix::Whole(p)) => {
                            kinds[s][1] += 1;
                            first = c.normalized((s, p), &norm);
                            assert_eq!(rows(it.pre, it.pre + first.len() / N_MELS), &first[..]);
                            assert_eq!(b.loss_from[i], 0);
                            assert_eq!(b.targets[i], [&c.units[s][p][..], &c.units[s][u][..]].concat());
                            vec![3, 3]
                        }
                        None => {
                            assert_eq!((b.loss_from[i], &b.targets[i], it.gap), (0, &c.units[s][u], 0));
                            vec![3]
                        }
                    };
                    kinds[s][2] += (it.pre + it.post > 0) as usize;
                    // Pauses are rows of the silence of the clip next to them: the first clip's
                    // before it, the utterance's after the prefix and at the end.
                    let pauses = pause_spans(&c, it);
                    for (span, clip) in pauses.iter().zip([&first, &cur, &cur]) {
                        let silence: Vec<&[f32]> = clip.chunks(N_MELS).take(clip.len() / N_MELS / 5).collect();
                        assert!(rows(span.start, span.end).chunks(N_MELS).all(|r| silence.contains(&r)));
                    }
                    // A strict item is aligned in one piece; a free-edge item clip by clip, and a model
                    // frame is left to blank exactly when its input window lies inside a pause.
                    let clips = &b.clips[i];
                    if s == 0 {
                        assert_eq!(clips, &[Clip { frames: b.loss_from[i]..n, units: 3 * units.len() }]);
                        // Beside it, the frames whose window lies inside a pause are asked to be blank, but for the
                        // first 4 after a labelled clip (the gap after a whole prefix, the post pause).
                        let after = [false, matches!(it.prefix, Some(Prefix::Whole(_))), true];
                        let want: Vec<usize> = (b.loss_from[i]..n).filter(|&k| pauses.iter().zip(after).any(|(p, a)| p.start <= 4 * k && 4 * k + 7 <= p.end && (!a || k >= p.start.div_ceil(4) + 4))).collect();
                        assert_eq!(b.blank[i].iter().flat_map(|r| r.clone()).collect::<Vec<_>>(), want, "{it:?}");
                        blank[0] += want.len();
                    } else {
                        assert!(b.blank[i].is_empty());
                        assert_eq!(clips.iter().map(|cl| cl.units).collect::<Vec<_>>(), units);
                        for k in b.loss_from[i]..n {
                            let in_pause = pauses.iter().any(|p| p.start <= 4 * k && 4 * k + 7 <= p.end);
                            assert_eq!(clips.iter().any(|cl| cl.frames.contains(&k)), !in_pause, "{it:?} frame {k}");
                        }
                    }
                }
            }
        }
        assert!(kinds.iter().flatten().all(|&k| k > 0) && shared > 0 && blank[0] > 0, "{kinds:?} {shared} {blank:?}");
        // Augmented, the tempo change moves the start of the labelled part and the pauses with the audio.
        c.tempo = (0.8, 1.25);
        let mut aug = Rng(9);
        for items in c.batches(&c.train, 1600, &mut rng) {
            let b = c.make_batch(&items, &norm, Some(&mut aug));
            for (i, it) in items.iter().enumerate() {
                let (total, from) = (c.item_frames(it) as f32, (b.loss_from[i] * 4) as f32);
                let tail = match it.prefix {
                    Some(Prefix::Tail { frames, .. }) => frames as f32,
                    _ => 0.0,
                };
                assert!(b.lens[i] as f32 >= total / 1.25 - 1.0 && b.lens[i] as f32 <= total / 0.8 + 1.0);
                assert!(from >= tail / 1.25 && from <= tail / 0.8 + 4.0);
                let n = qv_model_frames(b.lens[i]);
                let clips = &b.clips[i];
                assert_eq!(clips.iter().map(|cl| cl.units).sum::<usize>(), b.targets[i].len());
                assert!(clips.iter().all(|cl| cl.frames.len() >= cl.units * 12 / 10 + 2 && cl.frames.start >= b.loss_from[i] && cl.frames.end <= n));
                assert!(clips.windows(2).all(|w| w[0].frames.end <= w[1].frames.start));
                // Blank frames hear only a pause, at the rate the length gives away (to within a frame).
                let rate = total / b.lens[i] as f32;
                let strict = b.blank[i].iter().flat_map(|r| r.clone());
                blank[1] += strict.clone().count();
                for k in (b.loss_from[i]..n).filter(|k| !clips.iter().any(|cl| cl.frames.contains(k))).chain(strict) {
                    let (lo, hi) = (4.0 * k as f32 * rate, (4 * k + 6) as f32 * rate);
                    assert!(pause_spans(&c, it).iter().any(|p| lo >= p.start as f32 - 1.5 && hi <= p.end as f32 + 0.5), "{it:?} frame {k}");
                }
            }
        }
        assert!(blank[1] > 0);
        // The onset metric: each validation ayah after its predecessor's last 3 s and a pause.
        c.valid = (0..6).map(|u| (0, u)).collect();
        for gap in [0, ONSET_PAUSE] {
            let onsets = c.onset_items(100, gap);
            let b = c.make_batch(&onsets, &norm, None);
            assert_eq!(onsets.len(), 5);
            for (i, it) in onsets.iter().enumerate() {
                let Some(Prefix::Tail { utt, frames }) = it.prefix else { panic!("{it:?}") };
                assert_eq!((utt + 1, frames, it.gap), (it.key.1, c.frames((0, utt)).min(ONSET_TAIL), gap));
                assert_eq!((b.lens[i], b.loss_from[i]), (frames + gap + c.frames(it.key), frames.div_ceil(4)));
                assert!(b.feats[(i * b.t + frames) * N_MELS..(i * b.t + frames + gap) * N_MELS].iter().all(|v| *v < -5.9));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// With --pause-blank a strict item's pauses are blank ranges at any tempo (planned tails, whole pairs, pre
    /// and post pauses at 0.8x, 1.0x and 2.0x): every frame's input window (4k..4k+7 through the stretch) lies
    /// inside a pause and hears no clip, the frames of a pause after a labelled clip start M frames after the
    /// first that no longer hears it, and every other frame a pause owns is in a range.
    #[test]
    fn strict_pauses_are_blank_ranges() {
        let dir = std::env::temp_dir().join(format!("qv-blank-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = tiny_corpus(&dir);
        let skip = 4;
        (c.free_edges, c.pause_blank) = (vec![], Some((1.0, skip)));
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let items = [
            Item { key: (0, 2), prefix: Some(Prefix::Tail { utt: 1, frames: 121 }), gap: 90, pre: 0, post: 70 },
            Item { key: (0, 2), prefix: Some(Prefix::Whole(1)), gap: 61, pre: 33, post: 45 },
            Item { key: (0, 3), prefix: None, gap: 0, pre: 57, post: 101 },
            Item { key: (0, 4), prefix: Some(Prefix::Whole(3)), gap: 9, pre: 3, post: 6 },
        ];
        let mut ranges = 0;
        for it in &items {
            let mut target = c.units[0][it.key.1].clone();
            let (x, layout) = c.assemble(it, c.normalized(it.key, &norm), &mut target, &norm, &mut Rng(1));
            let len = x.len() / N_MELS;
            // Input-frame spans: pauses (and whether a labelled clip ends where they start) and clips.
            let pauses: Vec<(Range<usize>, bool)> = layout.parts.iter().enumerate().filter(|(_, p)| p.1.is_none()).map(|(j, p)| (p.0.clone(), j > 0 && layout.parts[j - 1].1.is_some())).collect();
            let clips: Vec<Range<usize>> = layout.parts.iter().filter(|p| p.1.is_some()).map(|p| p.0.clone()).chain(std::iter::once(0..layout.unlabelled)).collect();
            for rate in [0.8f32, 1.0, 2.0] {
                let m = (len as f32 / rate).floor() as usize;
                let n = qv_model_frames(m);
                let (from, _) = layout.model_frames(rate, n, false);
                let blank = layout.blank(rate, n, from, skip);
                ranges += blank.len();
                // The input frames model frame k hears through the stretch (`tempo`: frame j reads j·rate and the
                // next frame when it is weighted).
                let window = |k: usize| {
                    let (a, z) = ((4 * k) as f32 * rate, (4 * k + 6) as f32 * rate);
                    a as usize..(if z.fract() > 1e-3 { z as usize + 2 } else { z as usize + 1 }).min(len)
                };
                let owned = |k: usize, p: &Range<usize>| p.start <= window(k).start && window(k).end <= p.end;
                let frames: Vec<usize> = blank.iter().flat_map(|r| r.clone()).collect();
                assert!(blank.iter().all(|r| !r.is_empty()) && frames.windows(2).all(|w| w[0] < w[1]) && frames.iter().all(|&k| k >= from && k < n));
                for &k in &frames {
                    let w = window(k);
                    let (p, after) = pauses.iter().find(|(p, _)| owned(k, p)).unwrap_or_else(|| panic!("{it:?} at {rate}: frame {k} ({w:?}) is in no pause"));
                    assert!(clips.iter().all(|cl| cl.end <= w.start || w.end <= cl.start), "{it:?} at {rate}: frame {k} hears a clip");
                    if *after {
                        let first = (0..n).find(|&j| window(j).start >= p.start).unwrap();
                        assert!(k >= first + skip, "{it:?} at {rate}: frame {k}, {} after the clip", k - first);
                    }
                }
                // At rates the stretch reads exactly, the ranges are every frame a pause owns past the skip.
                if rate != 0.8 {
                    let want: Vec<usize> = (from..n)
                        .filter(|&k| pauses.iter().any(|(p, after)| owned(k, p) && (!after || k >= (0..n).find(|&j| window(j).start >= p.start).unwrap() + skip)))
                        .collect();
                    assert_eq!(frames, want, "{it:?} at {rate}");
                }
            }
        }
        assert!(ranges >= 15, "{ranges} ranges");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A breath's rows: the mean spectrum rises 6 dB/oct to the peak and falls 3 dB/oct above it, the front
    /// end's band edge kept; the 1.2-3.4 kHz power is the one asked for; the envelope is a raised cosine in and
    /// out, shortened together to fit (the same noise drawn without one, divided out); no bin holds one value.
    #[test]
    fn breath_rows_are_shaped() {
        let (voiced, top) = (bins(1200.0, 3400.0), band_top());
        let nearest = |f: f32| (0..top).min_by(|&a, &b| (mel_hz(a) - f).abs().total_cmp(&(mel_hz(b) - f).abs())).unwrap();
        for (k, peak) in [1000.0f32, 1700.0, 2500.0].into_iter().enumerate() {
            let n = 1500;
            let rows = breath_rows(n, peak, 0, 0, 2.0, &mut Rng(17 + k as u64));
            let band = rows.chunks(N_MELS).map(|r| r[voiced.clone()].iter().sum::<f32>()).sum::<f32>() / n as f32;
            assert!((band / 2.0 - 1.0).abs() < 1e-3, "band power {band}");
            let mean: Vec<f32> = (0..N_MELS).map(|b| rows.iter().skip(b).step_by(N_MELS).sum::<f32>() / n as f32).collect();
            let at = |f: f32| mean[nearest(f) - 1..=nearest(f) + 1].iter().sum::<f32>() / 3.0;
            let db = |a: f32, b: f32| 10.0 * (a / b).log10();
            let (down, up) = (db(at(peak), at(peak / 2.0)), db(at(peak), at(peak * 2.0)));
            assert!((5.0..7.0).contains(&down) && (2.0..4.0).contains(&up), "peak {peak}: {down:.2} dB over the octave below, {up:.2} over the one above");
            let argmax = (0..top).max_by(|&a, &b| mean[a].total_cmp(&mean[b])).unwrap();
            assert!((mel_hz(argmax) / peak - 1.0).abs() < 0.15, "peak {peak} at {}", mel_hz(argmax));
            assert!((top + 1..N_MELS).all(|b| db(mean[b], mean[top - 1]) < -20.0), "{:?}", (top..N_MELS).map(|b| db(mean[b], mean[top - 1])).collect::<Vec<_>>());
        }
        for (n, attack, decay) in [(60, 10, 20), (25, 15, 25)] {
            let flat = breath_rows(n, 1500.0, 0, 0, 1.0, &mut Rng(5));
            let shaped = breath_rows(n, 1500.0, attack, decay, 1.0, &mut Rng(5));
            let env: Vec<f32> = flat.chunks(N_MELS).zip(shaped.chunks(N_MELS)).map(|(f, s)| s[20] / f[20]).collect();
            let (a, e) = if attack + decay > n { (attack * n / (attack + decay), decay * n / (attack + decay)) } else { (attack, decay) };
            let rise = |k: f32, of: usize| 0.5 - 0.5 * (std::f32::consts::PI * k / of as f32).cos();
            for (t, v) in env.iter().enumerate() {
                let want = if t < a { rise(t as f32 + 0.5, a) } else if t >= n - e { rise((n - t) as f32 - 0.5, e) } else { 1.0 };
                assert!((v - want).abs() < 1e-4, "{n} frames, {attack}/{decay}: frame {t} at {v}, want {want}");
            }
            assert!(env[0] < 0.05 && env[n - 1] < 0.05 && env.iter().cloned().fold(0.0, f32::max) > 0.95);
            for b in 0..top {
                let v: Vec<f32> = flat.iter().skip(b).step_by(N_MELS).copied().collect();
                assert!(v.iter().cloned().fold(0.0, f32::max) > 1.5 * v.iter().cloned().fold(f32::MAX, f32::min), "bin {b} is flat");
            }
        }
    }

    /// `breathe` in planned items: with probability p a breath in the gap after a prefix and in the post pause,
    /// never in a pre pause; the first 0.1-0.6 s after the speech before it, 0.25-0.9 s and inside its pause;
    /// a quarter of the gaps of 1.5 s or more get a second, 0.25-0.5 s, in their last 0.5 s; its 1.2-3.4 kHz
    /// power 6-22 dB under the clip's speech where its envelope is whole, its spectrum's peak near the one
    /// drawn in 1.0-2.5 kHz; every other row untouched, and no bin of a breath held at one value. In batches,
    /// only augmented ones.
    #[test]
    fn breaths_are_placed_in_pauses() {
        let dir = std::env::temp_dir().join(format!("qv-breath-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = tiny_corpus(&dir);
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let items = [
            Item { key: (0, 2), prefix: Some(Prefix::Tail { utt: 1, frames: 120 }), gap: 200, pre: 0, post: 150 },
            Item { key: (0, 2), prefix: Some(Prefix::Whole(1)), gap: 240, pre: 80, post: 120 },
            Item { key: (0, 3), prefix: None, gap: 0, pre: 60, post: 200 },
            Item { key: (0, 4), prefix: Some(Prefix::Tail { utt: 3, frames: 90 }), gap: 30, pre: 0, post: 34 },
        ];
        let (voiced, top) = (bins(1200.0, 3400.0), band_top());
        let mut rng = Rng(23);
        // Pauses a breath fits in and the first breaths they got; gaps of 1.5 s or more with a first breath and
        // the second breaths among them.
        let (mut fit, mut first, mut long, mut second) = (0, 0, 0, 0);
        for round in 0..300 {
            for it in &items {
                let mut target = c.units[0][it.key.1].clone();
                let (x, layout) = c.assemble(it, c.normalized(it.key, &norm), &mut target, &norm, &mut Rng(round + 1));
                let mut y = x.clone();
                let placed = breathe(&mut y, &layout, it.prefix.is_some(), 0.5, &norm, &mut rng);
                let row = |v: &[f32], t: usize| v[t * N_MELS..(t + 1) * N_MELS].to_vec();
                let changed: Vec<usize> = (0..x.len() / N_MELS).filter(|&t| row(&x, t) != row(&y, t)).collect();
                assert_eq!(changed, placed.iter().flat_map(|b| b.start..b.start + b.len).collect::<Vec<_>>(), "{it:?}");
                let k = layout.parts.len();
                let (gap, post) = (layout.parts[k - 3].0.clone(), layout.parts[k - 1].0.clone());
                let cur = &layout.parts[k - 2].0;
                let speech = speech_band(&x[cur.start * N_MELS..cur.end * N_MELS], &norm);
                let pauses = [it.prefix.is_some().then_some(gap.clone()), Some(post.clone())];
                fit += pauses.iter().flatten().filter(|p| p.len() >= 35).count();
                for (j, b) in placed.iter().enumerate() {
                    let pause = pauses.iter().flatten().find(|p| p.start <= b.start && b.start + b.len <= p.end).unwrap_or_else(|| panic!("{it:?}: {b:?} is in no gap or post pause"));
                    let is_first = j == 0 || placed[j - 1].start < pause.start;
                    if is_first {
                        first += 1;
                        assert!((10..=60).contains(&(b.start - pause.start)) && (25..=90).contains(&b.len), "{it:?}: {b:?}");
                        long += (*pause == gap && gap.len() >= 150) as usize;
                    } else {
                        second += 1;
                        assert!(*pause == gap && b.start + 50 >= gap.end && (25..=50).contains(&b.len) && b.start >= placed[j - 1].start + placed[j - 1].len, "{it:?}: {b:?}");
                    }
                    assert!((1000.0..=2500.0).contains(&b.peak) && (6.0..=22.0).contains(&b.below), "{b:?}");
                    // What the breath added, row by row, in power.
                    let added: Vec<Vec<f32>> = (b.start..b.start + b.len).map(|t| row(&y, t).iter().zip(row(&x, t)).map(|(p, q)| p.exp() - q.exp()).collect()).collect();
                    let level = added.iter().map(|r| r[voiced.clone()].iter().sum::<f32>()).fold(0.0, f32::max);
                    let db = 10.0 * (level / speech).log10();
                    assert!(db <= -b.below + 3.0 && db >= -b.below - 3.0, "{b:?}: loudest row {db:.1} dB under the speech");
                    let mean: Vec<f32> = (0..top).map(|f| added.iter().map(|r| r[f]).sum::<f32>()).collect();
                    let smooth: Vec<f32> = (2..top - 2).map(|f| mean[f - 2..=f + 2].iter().sum()).collect();
                    let argmax = 2 + (0..smooth.len()).max_by(|&p, &q| smooth[p].total_cmp(&smooth[q])).unwrap();
                    assert!((mel_hz(argmax) / b.peak).log2().abs() < 0.6, "{b:?}: peak at {} Hz", mel_hz(argmax));
                    for f in 0..top {
                        let mut v: Vec<u32> = (b.start..b.start + b.len).map(|t| y[t * N_MELS + f].to_bits()).collect();
                        v.sort_unstable();
                        let held = v.chunk_by(|p, q| p == q).map(|r| r.len()).max().unwrap();
                        assert!(held * 4 <= b.len, "{b:?}: bin {f} held at one value in {held} frames");
                    }
                }
            }
        }
        assert!((0.4..0.6).contains(&(first as f32 / fit as f32)) && (0.17..0.33).contains(&(second as f32 / long as f32)), "{first} first breaths of {fit} pauses, {second} second of {long}");
        // In batches: augmented only.
        c.mixing = Some(Mixing { context: (0.5, 0.5, 1.0), concat: 0.3, gap: (20, 300), edge_pause: (1.0, 300), breath: 1.0, ..Default::default() });
        let plan = c.batches(&c.train, 3000, &mut Rng(4));
        let mut aug = Rng(6);
        let (mut plain, mut breathed) = (0, 0);
        for items in &plan {
            plain += c.make_batch(items, &norm, None).breaths.iter().sum::<usize>();
            breathed += c.make_batch(items, &norm, Some(&mut aug)).breaths.iter().sum::<usize>();
        }
        assert!(plain == 0 && breathed > 0, "{plain} {breathed}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pauses_are_stretches_of_silence() {
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let row = |v: f32| vec![v; N_MELS];
        // 30 loud frames, 12 frames of silence (k-th at -6 - k/100), then 30 loud frames of which
        // every third is quieter still but alone.
        let mut x: Vec<f32> = (0..30).flat_map(|_| row(1.0)).collect();
        x.extend((0..12).flat_map(|k| row(-6.0 - k as f32 / 100.0)));
        x.extend((0..30).flat_map(|k| row(if k % 3 == 1 { -7.0 } else { 1.0 })));
        let silence = Silence::of(&x, &norm);
        let mut rng = Rng(3);
        for frames in [5, 12, 40] {
            let mut out = Vec::new();
            silence.pause(frames, &mut rng, &mut out);
            let k: Vec<i32> = out.chunks(N_MELS).map(|r| ((-6.0 - r[0]) * 100.0).round() as i32).collect();
            // Rows of the stretch in order, turning back at its ends.
            assert!(k.len() == frames && k.iter().all(|k| (0..12).contains(k)) && k.windows(2).all(|w| (w[0] - w[1]).abs() == 1), "{k:?}");
        }
        // Without 10 frames of silence in a row: the quietest frame, jittered.
        let short: Vec<f32> = x[..30 * N_MELS].iter().chain(&x[42 * N_MELS..]).copied().collect();
        let mut out = Vec::new();
        Silence::of(&short, &norm).pause(20, &mut rng, &mut out);
        assert!(out.len() == 20 * N_MELS && out.iter().all(|v| (v + 7.0).abs() <= 0.05));
    }

    /// One draw per utterance: with no share kept the rate is today's to the bit, with half kept it is
    /// exactly 1.0 below the half and spread over the whole range above it.
    #[test]
    fn tempo_keep_takes_one_draw() {
        let (lo, hi) = (0.8f32, 2.0f32);
        let mut rng = Rng(5);
        let (mut kept, mut low, mut high) = (0, f32::MAX, f32::MIN);
        for _ in 0..10_000 {
            let mut after = Rng(rng.0);
            let u = after.f();
            let mut today = Rng(rng.0);
            assert_eq!(tempo_rate((lo, hi), 0.0, &mut today).to_bits(), (lo + (hi - lo) * u).to_bits());
            let r = tempo_rate((lo, hi), 0.5, &mut rng);
            assert!(today.0 == after.0 && rng.0 == after.0);
            if u < 0.5 {
                assert_eq!(r, 1.0);
                kept += 1;
            } else {
                assert!((lo..=hi).contains(&r));
                (low, high) = (low.min(r), high.max(r));
            }
        }
        assert!((4800..5200).contains(&kept) && low < lo + 0.01 && high > hi - 0.01, "{kept} {low} {high}");
    }

    /// An item whose first labelled utterance has up to N words and nothing before it (a surah opening,
    /// alone or as the whole prefix of its ayah 2) stays at 1.0x for any draw; after a heard tail, or
    /// with N = 0 or under its word count, it is stretched.
    #[test]
    fn short_openings_keep_their_pace() {
        let dir = std::env::temp_dir().join(format!("qv-keep-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = tiny_corpus(&dir);
        c.mixing = Some(Mixing { context: (0.0, 0.0, 0.0), concat: 0.0, gap: (20, 40), edge_pause: (0.0, 0), ..Default::default() });
        c.tempo = (1.2, 2.0);
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let plain = Item::plain((0, 2));
        let after = Item { key: (0, 2), prefix: Some(Prefix::Tail { utt: 1, frames: 100 }), gap: 30, pre: 0, post: 0 };
        let pair = Item { prefix: Some(Prefix::Whole(1)), ..after };
        let mut rng = Rng(4);
        // Every utterance of the tiny corpus has 3 words.
        for (n, item, kept) in [(5, plain, true), (3, plain, true), (5, pair, true), (5, after, false), (2, plain, false), (2, pair, false), (0, plain, false)] {
            c.tempo_keep_words = n;
            for _ in 0..20 {
                let b = c.make_batch(&[item], &norm, Some(&mut rng));
                let full = c.item_frames(&item);
                assert!(if kept { b.lens[0] == full } else { b.lens[0] as f32 <= full as f32 / 1.2 }, "N {n} {item:?}: {} of {full}", b.lens[0]);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `vtlp` before `inband`.
    fn vtlp_whole_axis(x: &mut [f32], alpha: f32) {
        let mut row = [0f32; N_MELS];
        for frame in x.chunks_mut(N_MELS) {
            for (f, r) in row.iter_mut().enumerate() {
                let p = (f as f32 * alpha).min((N_MELS - 1) as f32);
                let i = p as usize;
                let k = (i + 1).min(N_MELS - 1);
                let w = p - i as f32;
                *r = frame[i] * (1.0 - w) + frame[k] * w;
            }
            frame.copy_from_slice(&row);
        }
    }

    #[test]
    fn vtlp_inband_reads_under_the_band_limit() {
        let mut rng = Rng(12);
        let top = band_top();
        let x: Vec<f32> = (0..50 * N_MELS).map(|i| if i % N_MELS >= top { 100.0 } else { 2.0 * rng.f() - 1.0 }).collect();
        let mut y = x.clone();
        vtlp(&mut y, 1.12, true);
        for (a, b) in x.chunks(N_MELS).zip(y.chunks(N_MELS)) {
            let max = a[..top].iter().cloned().fold(f32::MIN, f32::max);
            assert!(b[..top].iter().all(|v| *v <= max) && b[top..] == a[top..]);
        }
        // Off, it is the whole-axis warp to the bit.
        for alpha in [0.88, 0.97, 1.0, 1.05, 1.12] {
            let (mut old, mut new) = (x.clone(), x.clone());
            vtlp_whole_axis(&mut old, alpha);
            vtlp(&mut new, alpha, false);
            assert!(old.iter().zip(&new).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// A norm like the trained models': the bins above 5.9 kHz sit at the fbank's floor with a tiny spread.
    fn model_norm() -> (Vec<f32>, Vec<f32>) {
        let top = band_top();
        ((0..N_MELS).map(|b| if b < top { -4.0 - 0.02 * b as f32 } else { -15.0 }).collect(), (0..N_MELS).map(|b| if b < top { 4.0 } else { 0.45 }).collect())
    }

    /// A level-matched studio clip of `n` frames: 0.4 s of speech at about `level` (raw log-mel, tilted
    /// 2 nats down over the band), 0.2 s of pause 9 nats below, the bins above 5.9 kHz at the floor.
    fn studio_clip(n: usize, level: f32, norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng) -> Vec<f32> {
        let top = band_top();
        let raw: Vec<f32> = (0..n * N_MELS)
            .map(|i| match (i / N_MELS, i % N_MELS) {
                (_, b) if b >= top => f32::EPSILON.ln() + 0.01 * rng.f(),
                (t, b) => level - 2.0 * b as f32 / top as f32 - if t % 60 < 40 { 0.0 } else { 9.0 } + 0.5 * rng.f(),
            })
            .collect();
        let shift = match_shift(raw.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32).collect());
        raw.iter().enumerate().map(|(i, v)| (v + shift - norm.0[i % N_MELS]) / norm.1[i % N_MELS]).collect()
    }

    /// Voice-band (150-3000 Hz) level per frame in dB, from normalized features.
    fn voice_db(x: &[f32], norm: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        power(x, norm).chunks(N_MELS).map(|r| 10.0 * (r[5..53].iter().sum::<f32>() / 48.0).log10()).collect()
    }

    /// The whole-axis warp reads the floor bins of a quiet studio clip, far above their mean once level-
    /// matched, as loud speech in 4.8-5.9 kHz; `room_augment` then sets its noise by them and buries the
    /// clip under a wall at +3 (voice-band p10 and p95 within 6 dB). Warped in band, no clip is a wall.
    #[test]
    fn vtlp_inband_leaves_no_walls() {
        let norm = model_norm();
        let mut walls = [0; 2];
        for (inband, walls) in [true, false].into_iter().zip(&mut walls) {
            let mut rng = Rng(31);
            for _ in 0..200 {
                let mut x = studio_clip(300, -9.0 + 10.0 * rng.f(), &norm, &mut rng);
                vtlp(&mut x, 1.12, inband);
                room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.15);
                let mut v = voice_db(&x, &norm);
                v.sort_by(f32::total_cmp);
                *walls += (v[v.len() * 95 / 100] - v[v.len() / 10] < 6.0) as usize;
            }
        }
        println!("walls of 200: {} in band, {} whole axis", walls[0], walls[1]);
        assert!(walls[0] == 0 && walls[1] > 0, "{walls:?}");
    }

    /// Pearson correlation of two series.
    fn corr(a: &[f32], b: &[f32]) -> f32 {
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let (ma, mb) = (mean(a), mean(b));
        let cov = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f32>();
        cov / (a.iter().map(|x| (x - ma).powi(2)).sum::<f32>() * b.iter().map(|y| (y - mb).powi(2)).sum::<f32>()).sqrt()
    }

    /// Noise made as a waveform and passed through the front end is a recording's: pink has about 1% of
    /// its power under 500 Hz and most of it over 3.4 kHz, the first bin above the band limit 10-17 dB
    /// under the last but two below it and the rest 25 dB or more; a low band varies from frame to frame
    /// by over 0.7 of its mean (`room_augment`'s jitter: 0.23), with the next band but hardly with the
    /// next frame. Every kind is finite and positive.
    #[test]
    fn noise_rows_are_a_recordings() {
        let mut rng = Rng(21);
        let n = 3000;
        let rows = fbank_power(&noise_wave(0, 0.0, 0.0, (n - 1) * 160 + 528, &mut rng));
        let bin = |b: usize| rows.iter().skip(b).step_by(N_MELS).copied().collect::<Vec<f32>>();
        let means: Vec<f32> = (0..N_MELS).map(|b| bin(b).iter().sum::<f32>() / n as f32).collect();
        let share = |r: Range<usize>| means[r].iter().sum::<f32>() / means.iter().sum::<f32>();
        let (low, high) = (share(bins(0.0, 500.0)), share(bins(3400.0, 9000.0)));
        assert!((0.005..0.02).contains(&low) && high > 0.5, "{low} {high}");
        let (top, db) = (band_top(), |a: usize, b: usize| 10.0 * (means[a] / means[b]).log10());
        assert!((-17.0..-10.0).contains(&db(top, top - 3)) && (top + 1..N_MELS).all(|b| db(b, top - 3) < -25.0), "{:?}", (top..N_MELS).map(|b| db(b, top - 3)).collect::<Vec<_>>());
        let low = bin(10);
        let mean = low.iter().sum::<f32>() / n as f32;
        let cv = (low.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32).sqrt() / mean;
        let (bands, frames) = (corr(&bin(20), &bin(21)), corr(&bin(20)[1..], &bin(20)[..n - 1]));
        assert!(cv > 0.7 && bands > 0.3 && frames < 0.3, "cv {cv}, next band {bands}, next frame {frames}");
        for kind in 0..5 {
            assert!(fbank_power(&noise_wave(kind, 800.0, 50.0, 99 * 160 + 528, &mut rng)).iter().all(|v| v.is_finite() && *v > 0.0), "kind {kind}");
        }
    }

    /// `mic_noise` brings an utterance to the contrast asked for and only adds power; one already under
    /// it is left nearly as it was, and through a device with a cutoff the bins from it up are kept.
    #[test]
    fn mic_noise_reaches_its_contrast() {
        let norm = model_norm();
        let mut rng = Rng(8);
        let of = |x: &[f32]| contrast(&power(x, &norm), &vec![0.0; x.len()], 0.0);
        for target in [5.0, 7.8, 15.0, 25.0] {
            let clean = studio_clip(600, -4.0 + 4.0 * rng.f(), &norm, &mut rng);
            let mut x = clean.clone();
            mic_noise(&mut x, &norm, &mut rng, target, None);
            assert!((of(&x) - target).abs() < 0.3, "asked {target} dB, got {} (clean {})", of(&x), of(&clean));
            assert!(x.iter().zip(&clean).all(|(a, b)| a.is_finite() && *a > b - 1e-3));
            let mut y = x.clone();
            mic_noise(&mut y, &norm, &mut rng, target + 5.0, None);
            assert!((of(&y) - of(&x)).abs() < 0.3, "{target} + 5 dB on {target}: {}", of(&y));
        }
        let clean = studio_clip(600, -2.0, &norm, &mut rng);
        let mut x = clean.clone();
        mic_noise(&mut x, &norm, &mut rng, 5.0, Some(&([0.0; N_MELS], 50)));
        assert!(x.chunks(N_MELS).zip(clean.chunks(N_MELS)).all(|(a, b)| a[50..].iter().zip(&b[50..]).all(|(p, q)| (p - q).abs() < 1e-3)));
        assert!(x.chunks(N_MELS).zip(clean.chunks(N_MELS)).any(|(a, b)| a[30] > b[30] + 0.1));
    }

    /// A clip that got noise is level-matched again: the louder half of its frames back at -3.64.
    #[test]
    fn noised_clips_are_level_matched_again() {
        let norm = model_norm();
        let mut rng = Rng(8);
        let louder = |x: &[f32]| -3.64 - match_shift(raw_level(x, &norm));
        for (target, rise) in [(5.0, 0.1), (15.0, 0.01), (25.0, 0.001)] {
            let mut x = studio_clip(300, -2.0, &norm, &mut rng);
            assert!((louder(&x) + 3.64).abs() < 0.01);
            mic_noise(&mut x, &norm, &mut rng, target, None);
            assert!(louder(&x) > -3.64 + rise, "{target} dB: {}", louder(&x));
            relevel(&mut x, &norm);
            assert!((louder(&x) + 3.64).abs() < 0.01, "{target} dB: {}", louder(&x));
        }
    }

    /// Seeded, the batches from a start at k are the tail of those from 0, across epochs; unseeded they
    /// are the batches of the loader before `Loader`: one stream that plans and augments, from a stream
    /// keyed by the start.
    #[test]
    fn seeded_batches_resume_where_they_stopped() {
        let dir = std::env::temp_dir().join(format!("qv-loader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c = tiny_corpus(&dir);
        (c.room_aug, c.mumble, c.noise_snr, c.tempo, c.level_match, c.tempo_keep, c.vtlp_inband, c.mic_noise) = (0.5, 0.15, (0.0, 30.0), (0.8, 2.0), true, 0.5, true, (0.5, 5.0, 25.0));
        c.mixing = Some(Mixing { context: (0.4, 2.0, 6.0), concat: 0.15, gap: (20, 160), edge_pause: (0.5, 100), ..Default::default() });
        let norm = model_norm();
        let hash = |b: &Batch| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            hash_batch(&mut h, b);
            h
        };
        let run = |seed: Option<u64>, start: usize, n: usize| -> Vec<(usize, u64)> {
            let mut l = Loader::new(&c, 1600, seed, start);
            (0..n).map(|_| l.next_items().map(|(g, items, _)| (g, hash(&l.build(g, &items, &norm, true)))).unwrap()).collect()
        };
        let all = run(Some(5), 0, 16);
        assert!(all.iter().enumerate().all(|(i, (g, _))| *g == i));
        let mut first = Loader::new(&c, 1600, Some(5), 0);
        first.next_items();
        let epoch = first.plan().len();
        assert!(epoch + 2 < 16, "{epoch} batches per epoch");
        for k in [1, epoch - 1, epoch, epoch + 1] {
            assert_eq!(run(Some(5), k, 16 - k), all[k..], "start {k}");
        }
        assert_ne!(run(Some(6), 0, 16), all);
        for start in [0, 3] {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ start as u64);
            let mut want = Vec::new();
            while want.len() < 16 {
                for items in c.batches(&c.train, 1600, &mut rng) {
                    want.push((start + want.len(), hash(&c.make_batch(&items, &norm, Some(&mut rng)))));
                }
            }
            want.truncate(16);
            assert_eq!(run(None, start, 16), want, "unseeded from {start}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Debug on real features: `cargo test --release -p qv room_real -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn room_real() {
        let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open("../../runs/v5/norm.json").unwrap()).unwrap();
        let mut rng = Rng(11);
        let (mut worst, mut bad) = (0f32, 0);
        for dir in ["feats", "feats-site", "feats-zaib"] {
            for e in std::fs::read_dir(format!("../../data/{dir}")).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "json")) {
                let shard = Shard::open(&e.path().with_extension("")).unwrap();
                for u in shard.index.iter().step_by(shard.index.len() / 60 + 1) {
                    let raw = shard.feats(u);
                    let clean: Vec<f32> = raw.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v.to_f32() - norm.0[i]) / norm.1[i])).collect();
                    let mut x = clean.clone();
                    room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.5);
                    let nonfinite = x.iter().filter(|v| !v.is_finite()).count();
                    let d = x.iter().zip(&clean).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    if nonfinite > 0 || d > 8.0 {
                        bad += 1;
                        let k = x.iter().zip(&clean).position(|(a, b)| !a.is_finite() || (a - b).abs() > 8.0).unwrap();
                        println!("{:?} frames {} nonfinite {nonfinite} max|d| {d} at bin {} clean {} raw {}", e.file_name(), u.frames, k % N_MELS, clean[k], raw[k].to_f32());
                    }
                    worst = worst.max(d);
                }
            }
        }
        println!("bad {bad}/200, worst mean |delta| {worst} (normalized units), norm std range {:?}", (norm.1.iter().cloned().fold(f32::MAX, f32::min), norm.1.iter().cloned().fold(f32::MIN, f32::max)));
    }
}
