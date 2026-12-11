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
    /// The pauses `batches` puts around each utterance; `None` plans none.
    pub mixing: Option<Mixing>,
    /// Reciters whose clips are aligned with free edges (`qv_model::ctc::Edges`).
    pub free_edges: Vec<String>,
    /// `(W, M)`: a strict item's pauses are asked to be blank (`Batch::blank`), weighted W, all but the
    /// first M model frames after a labelled clip; `None` leaves them to the CTC stretch, as before.
    pub pause_blank: Option<(f32, usize)>,
    /// `mic_noise`'s noise from a bank made once (`bank`) instead of a waveform per utterance.
    pub noise_bank: Option<std::sync::Arc<bank::NoiseBank>>,
    /// Round 2's acoustic pack (`pack`), each part behind its own flag; off by default.
    pub pack: pack::Pack,
    /// `--switch` (`switch`): a share of the items join two readers' consecutive whole ayahs; `None` joins none.
    pub switch: Option<switch::Switch>,
}

/// Live recitation is a stream of ayahs with pauses between them: pauses before and after each whole clip,
/// made of its own silence, never a second clip (no cut ayah, no join of two readers but `--switch`'s whole ayahs:
/// `switch`). Probabilities are per item.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mixing {
    /// Pauses before and after an item: probability and longest length in feature frames.
    pub edge_pause: (f32, usize),
    /// Probability of a breath in each post pause (`breathe`); 0 draws nothing.
    pub breath: f32,
}

/// A clip heard before an utterance: the onset metric's items (`onset_items`) have one of the same shard, and
/// `--switch`'s training items another reader's whole ayah (`switch`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prefix {
    /// The last `frames` feature frames of utterance `utt`, without labels.
    Tail { utt: usize, frames: usize },
    /// The whole of utterance `utt`, labelled.
    Whole(usize),
    /// The whole of another reader's utterance (shard, utterance) of the ayah before, labelled (`switch`).
    Switch((usize, usize)),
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
    Pack,
    /// A curriculum stage's own plan streams, and its replay draws (`stages`).
    Stage,
    Replay,
    /// `--switch`'s partners and pauses (`switch::stream`).
    Switch,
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
    items: &'a [(usize, usize)],
    /// 0: `corpus.train`'s own plan streams; else a stage's (`over`).
    tag: usize,
    /// At most this many reciters per batch (`Corpus::batches_by`); 0 packs them mixed.
    per_batch: usize,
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
        Self::over(corpus, &corpus.train, (0, 0), max_frames, seed, start)
    }

    /// `new` over `items` with plan streams `tag` (0 is `new`'s) and `per_batch` reciters per batch.
    pub fn over(corpus: &'a Corpus, items: &'a [(usize, usize)], (tag, per_batch): (usize, usize), max_frames: usize, seed: Option<u64>, start: usize) -> Self {
        let mut l = Loader { corpus, items, tag, per_batch, max_frames, seed, shared: Rng(0x9E37_79B9_7F4A_7C15 ^ start as u64), epoch: 0, plan: Vec::new(), pos: 0, next: start };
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
                let s = if self.tag == 0 { seed } else { mix(seed, Stream::Stage, self.tag) };
                own = Rng(mix(s, Stream::Plan, self.epoch));
                &mut own
            }
            None => &mut self.shared,
        };
        self.plan = self.corpus.batches_by(self.items, self.max_frames, rng, self.per_batch);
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
        let pack = self.seed.map_or(0x5041_434B ^ g as u64, |s| mix(s, Stream::Pack, g));
        self.corpus.make_batch_packed(items, norm, aug.then_some(rng), pack)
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
        let mut c = Corpus { shards: vec![], units: vec![], train: vec![], valid: vec![], stems: vec![], room_aug: 0.0, tempo: (0.9, 1.1), tempo_keep: 0.0, tempo_keep_words: 0, words: vec![], vtlp_inband: false, mic_noise: (0.0, 0.0, 0.0), noise_snr: (5.0, 30.0), mumble: 0.0, level_match: std::env::var("QV_LEVEL_MATCH").is_ok(), mixing: None, free_edges: vec![], pause_blank: None, noise_bank: None, pack: pack::Pack::default(), switch: None };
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
            Some(Prefix::Switch(k)) => self.frames(k),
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

    /// Draws one item's pauses.
    pub(crate) fn plan(&self, key: (usize, usize), m: &Mixing, rng: &mut Rng) -> Item {
        let mut it = Item::plain(key);
        // The draw that chose a prefix before the splicing flags went: kept, so the plans stay draw for draw.
        rng.f();
        if rng.f() < m.edge_pause.0 {
            it.pre = rng.below(m.edge_pause.1 + 1);
            it.post = rng.below(m.edge_pause.1 + 1);
        }
        it
    }

    /// Length-bucketed batches whose padded size stays under `max_frames` (10 ms frames). Prefixes
    /// and pauses are planned first, so the bucketing sees each item's whole length.
    pub fn batches(&self, items: &[(usize, usize)], max_frames: usize, rng: &mut Rng) -> Vec<Vec<Item>> {
        self.batches_by(items, max_frames, rng, 0)
    }

    /// `batches`, with `per_batch` > 0 packed group by group of that many reciters (`stages::groups`):
    /// the same draws, each batch of at most `per_batch` reciters.
    pub fn batches_by(&self, items: &[(usize, usize)], max_frames: usize, rng: &mut Rng, per_batch: usize) -> Vec<Vec<Item>> {
        let mut v = items.to_vec();
        rng.shuffle(&mut v);
        let planned: Vec<Item> = match &self.mixing {
            Some(m) => v.iter().map(|&k| self.plan(k, m, rng)).collect(),
            None => v.iter().map(|&k| Item::plain(k)).collect(),
        };
        // Drawn from a stream of its own, so the plan's pauses and order stay draw for draw; never in
        // reader-coherent batches (an item of two readers).
        let planned = match &self.switch {
            Some(sw) if per_batch == 0 => self.switched(planned, items, max_frames, sw, &mut switch::stream(rng)),
            _ => planned,
        };
        let mut out = Vec::new();
        let mut groups = if per_batch == 0 { vec![planned] } else { crate::stages::groups(self, planned, per_batch) };
        for window in groups.iter_mut().flat_map(|g| g.chunks_mut(2000)) {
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
        let (mut n, mut switched) = ([[0usize; 5]; 3], 0);
        for it in items {
            switched += matches!(it.prefix, Some(Prefix::Switch(_))) as usize;
            let source = if self.free(it.key) { 0 } else if self.shards[it.key.0].index[it.key.1].reciter.len() == 36 { 1 } else { 2 };
            let kinds = [true, matches!(it.prefix, Some(Prefix::Tail { .. })), matches!(it.prefix, Some(Prefix::Whole(_))), it.pre + it.post > 0, it.gap >= 160];
            n[source].iter_mut().zip(kinds).for_each(|(sum, k)| *sum += k as usize);
        }
        let all = |j: usize| n.iter().map(|r| r[j]).sum::<usize>();
        let mut line = format!("{} items: {} after a context tail, {} after the whole previous ayah, {} with edge pauses, {} with free edges", all(0), all(1), all(2), all(3), n[0][0]);
        if switched > 0 {
            line += &format!(", {switched} after another reader's previous ayah (--switch)");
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
        // A whole labelled prefix: the previous ayah of this shard, or another reader's (`switch`).
        let whole = match it.prefix {
            Some(Prefix::Whole(p)) => Some((s, p)),
            Some(Prefix::Switch(k)) => Some(k),
            _ => None,
        };
        let prev = match it.prefix {
            Some(Prefix::Tail { utt, .. }) => self.normalized((s, utt), norm),
            Some(Prefix::Whole(_) | Prefix::Switch(_)) => self.normalized(whole.unwrap(), norm),
            None => Vec::new(),
        };
        let own = Silence::of(&cur, norm);
        let mut x = Vec::with_capacity(self.item_frames(it) * N_MELS);
        let mut layout = Layout { unlabelled: 0, parts: Vec::new() };
        let rows = |x: &Vec<f32>| x.len() / N_MELS;
        if it.pre > 0 {
            let first = if whole.is_some() { Silence::of(&prev, norm) } else { own.clone() };
            first.pause(it.pre, rng, &mut x);
            layout.parts.push((0..it.pre, None));
        }
        match it.prefix {
            Some(Prefix::Tail { frames, .. }) => {
                x.extend_from_slice(&prev[prev.len() - frames * N_MELS..]);
                layout.unlabelled = rows(&x);
            }
            Some(Prefix::Whole(_) | Prefix::Switch(_)) => {
                let (ps, pu) = whole.unwrap();
                let start = rows(&x);
                x.extend_from_slice(&prev);
                layout.parts.push((start..rows(&x), Some(self.units[ps][pu].len())));
                // No merging of a repeated unit across the boundary: the gap keeps the two apart.
                target.splice(0..0, self.units[ps][pu].iter().copied());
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

    /// The level-match shift `normalized` gave utterance `key` (0 without level matching): the front
    /// end's floor sits at `pack::FLOOR` plus it in the features.
    pub fn level_shift(&self, (s, u): (usize, usize)) -> f32 {
        if !self.level_match {
            return 0.0;
        }
        let raw = self.shards[s].feats(&self.shards[s].index[u]);
        match_shift(raw.chunks(N_MELS).map(|r| r.iter().map(|v| v.to_f32()).sum::<f32>() / N_MELS as f32).collect())
    }

    pub fn make_batch(&self, items: &[Item], norm: &(Vec<f32>, Vec<f32>), aug: Option<&mut Rng>) -> Batch {
        self.make_batch_packed(items, norm, aug, 0x5041_434B)
    }

    /// `make_batch` with `pack`'s parts (when on) drawn from streams of `pack_seed`, item by item.
    pub fn make_batch_packed(&self, items: &[Item], norm: &(Vec<f32>, Vec<f32>), aug: Option<&mut Rng>, pack_seed: u64) -> Batch {
        let mut aug = aug;
        let mut built = Vec::with_capacity(items.len());
        // Drawn only when enabled, so runs without it keep their random stream.
        let room = self.room_aug > 0.0 && aug.as_deref_mut().is_some_and(|rng| rng.f() < self.room_aug);
        for (i, it) in items.iter().enumerate() {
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
                // `--switch`'s join stays its pause floor, as amateur2's joins are: no breath in it.
                let gap = matches!(it.prefix, Some(Prefix::Tail { .. } | Prefix::Whole(_)));
                breaths = breathe(&mut x, l, gap, m.breath, norm, rng).len();
            }
            let mut rate = 1.0;
            if let Some(rng) = aug.as_deref_mut() {
                let layout = layout.get_or_insert_with(|| Layout::plain(x.len() / N_MELS, target.len()));
                let mut r = tempo_rate(self.tempo, self.tempo_keep, rng);
                // The item's first labelled utterance, when nothing is heard before it: an opening is also the
                // whole prefix of its ayah 2.
                let first = match it.prefix {
                    None => Some((s, u)),
                    Some(Prefix::Whole(p)) => Some((s, p)),
                    Some(Prefix::Switch(k)) => Some(k),
                    Some(Prefix::Tail { .. }) => None,
                };
                if self.tempo_keep_words > 0 && first.is_some_and(|(fs, f)| self.words[fs][f] as usize <= self.tempo_keep_words) {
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
                let studio = reciter != "tlog" && reciter.len() != 36;
                let mut noised = room && studio;
                let channel = noised.then(|| room_augment(&mut x, norm, rng, self.noise_snr, self.mumble));
                let fl = if self.pack.any() { pack::FLOOR + self.level_shift(it.key) } else { pack::FLOOR };
                let mut packed = self.pack.before_noise(&mut x, norm, fl, pack_seed, i);
                let (p, lo, hi) = self.mic_noise;
                let mut mic = false;
                if p > 0.0 && rng.f() < p {
                    let target = lo + (hi - lo) * rng.f();
                    mic_noise(&mut x, norm, rng, target, channel.as_ref(), self.noise_bank.as_deref());
                    (noised, mic) = (true, true);
                }
                packed |= self.pack.after_noise(&mut x, norm, fl, pack_seed, i, mic, studio, channel.as_ref(), self.noise_bank.as_deref());
                // Noise had left augmented clips a median 7.6 dB louder than the listener would.
                if ((noised && p > 0.0) || packed) && self.level_match {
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

/// qv-model's `out_frames` (two 3/2 convs; 1 for very short inputs, unlike qv-nn's 0).
pub fn qv_model_frames(t: usize) -> usize {
    let t1 = (t.saturating_sub(3)) / 2 + 1;
    (t1.saturating_sub(3)) / 2 + 1
}

/// The level-match shift (see `Listener::match_level`) from each frame's mean raw log-mel: the louder
/// half of frames to -3.64 on average.
fn match_shift(mut level: Vec<f32>) -> f32 {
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
fn noise_rows(n: usize, rng: &mut Rng, bank: Option<&bank::NoiseBank>) -> Vec<f32> {
    let kind = rng.below(5);
    let fc = 300.0 + 1700.0 * rng.f();
    let f0 = if rng.below(2) == 0 { 50.0 } else { 60.0 };
    let mut rows = match bank {
        Some(b) => b.rows(kind, fc, f0, n, rng),
        None => fbank_power(&noise_wave(kind, fc, f0, (n - 1) * 160 + 528, rng)),
    };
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
fn mic_noise(x: &mut [f32], norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng, target: f32, channel: Option<&([f32; N_MELS], usize)>, bank: Option<&bank::NoiseBank>) {
    let n = x.len() / N_MELS;
    if n == 0 {
        return;
    }
    let mut noise = noise_rows(n, rng, bank);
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

pub mod bank;
#[cfg(test)]
mod bench;
pub mod pack;
pub mod switch;
#[cfg(test)]
mod switch_tests;
#[cfg(test)]
mod tests;
