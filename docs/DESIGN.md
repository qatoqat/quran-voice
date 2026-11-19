# quran-voice — design

A voice pointer for quran.com: as the reader recites, the current word is highlighted and followed,
with **auto-drift** through weak evidence and **traceback** when the reader repeats or skips.
Everything (data prep, training, inference, tracker) is Rust; the browser side is a thin extension.

Status of this document: review of the v1 already in the repo (`qv-text`, `qv-audio`, `qv-model`,
`qv`) plus the design of what is not built yet (`qv-track`, tariq detection, extension, data beyond
EveryAyah). Written Wed 18 Nov 2026 15:40 (+08); budget ends Thu 18:00, about 26 h.

Numbers marked *(measured)* were measured on this machine or read from the data; numbers marked
*(est.)* are estimates and are there to be replaced.

## 0. Verdicts

| Topic | Verdict |
|---|---|
| Architecture | **Keep** the streaming Conformer-CTC temporal U-Net (3 @40 ms, 6 @80 ms, 3 @40 ms, d=192, 10.63 M). Not Zipformer, not 80 ms output, not RNN-T. |
| Size vs budget | Right for a 20 h run (≈3.5 epochs of 170 h). Change the schedule, not the model: 20k steps, peak LR 8e-4, try 240 s batches. |
| Labels | **Restart training after four phonemizer fixes** (§3.2). They corrupt the target tail of 14.5 % of ayahs and the most frequent word in the Quran. Shards need relabelling only, not re-extraction. |
| Tracker | One HMM forward filter over the **whole Quran** (≈5·10⁵ states, dense). Drift, traceback, far relocation and repeated-passage ambiguity are all the same recurrence. ≈75 M flops/s. No n-gram index, no separate acquisition code. |
| Tariq | Units stay tariq-neutral; ~12 variant sites become alternatives in the reference. Detection is a log-likelihood ratio, dominated by the munfasil/tabi'i duration ratio. |
| Delivery | First a native `qv listen` + localhost WebSocket + content script (today). Then WASM in an MV3 offscreen document. |
| Non-professional voices | `deepdml/tlog-clean-sf16k` (ungated mirror of tlog clean, 392,927 clips) with loss-based filtering, plus `RetaSy/quranic_audio_dataset`. Feature-domain VTLP now, because EveryAyah is all adult men. |

Decisions for the user are in §11.

## 1. Scope

In: Hafs 'an 'Asim, both Shatibiyyah and Tayyibat al-Nashr; word pointer on quran.com in translation
and reading (mushaf) views, any font including Tajweed; drift; traceback of a few phrases or 1–3
ayahs; small skips ahead; cold start anywhere in the Quran.

Out for now: judging mistakes or tajweed, other riwayat, speaker identity. The tracker's variant
lattice is built so a mistake checker can be added later without changing the model.

## 2. Acoustic model

### 2.1 What is built, and its cost

Conv2d ×2 (stride 2×2, 64 ch) → 25 Hz; 3 Conformer blocks at 25 Hz; avg-pool to 12.5 Hz; 6 blocks;
repeat-upsample + skip merge; 3 blocks at 25 Hz; linear head over 36 classes. Causal depthwise conv
(k=15), RoPE, chunked attention masks. 10.63 M parameters *(measured)*.

Per second of audio, forward *(est., 2 flops per multiply-add)*:

| Part | MFLOP/s |
|---|---|
| 6 blocks × 25 Hz × ~1.8 MFLOP | 270 |
| 6 blocks × 12.5 Hz × ~1.8 MFLOP | 135 |
| Conv subsampling | 37 |
| **Total** | **≈ 0.45 GFLOP** |

Training (forward + backward ≈ 3×) is ≈ 1.35 GFLOP per audio-second. Measured throughput is 29×
real time at 3.82 s/step with 120 s batches, i.e. ≈ 39 GFLOPS effective, 27 % of the 143 GFLOPS the
iGPU reached on the MLP benchmark. The gap is per-op dispatch overhead on small tensors, so batch
size is the first thing to try (§2.4).

Budget: 20 h × 30× = 600 audio-hours = 3.5 epochs of 170 h (34 shards), or 8.7 epochs of the 69 h
prepared so far.

Inference: 0.45 GFLOP/s. Native Flex CPU (≈100 GFLOPS) is ≈ 0.5 % of real time. Single-thread WASM
SIMD128 at 3–6 GFLOPS *(est.)* gives RTF 0.08–0.15, provided streaming caches are implemented
(§2.5); without caches it is 9× that and too slow for WASM.

### 2.2 Why not the alternatives

Ranked for this budget (CPU/iGPU training, 5–30 M params, streaming, closed text):

1. **Conformer-CTC with a temporal U-Net** (built). The U-Net is the part of Zipformer and
   Squeezeformer that saves compute; half the blocks run at half rate, a 25 % saving over a flat
   12-block stack at the same width.
2. **Zipformer2-CTC.** Its measured edge over Conformer comes with ScaledAdam, BiasNorm, Balancer
   and Whitener. Porting and tuning those in Burn costs more than the 26 h, and tilawa's 4.82 % PER
   with it was reached by distillation from a large teacher plus LibriSpeech init, neither of which
   we have.
3. **FastConformer (8× subsampling, 80 ms output).** Rejected on frame rate, see below.
4. **E-Branchformer, Squeezeformer proper.** Small gains over Conformer at equal size in the
   published comparisons; nothing that changes the plan.
5. **Mamba / RWKV encoders.** Attractive for streaming, but no advantage is established at 10 M
   params on 100–200 h, and there are no Burn building blocks; all risk.
6. **RNN-T / TDT, attention rescoring.** A transducer learns a label model; ours is exact and
   external (the Quran). RNN-T also costs a T×U lattice of memory per utterance, which does not
   fit in 3 GB. Burn has `rnnt.rs`, but the tracker wants framewise posteriors, which CTC gives.
7. **Contrastive audio–text or audio fingerprint retrieval.** Finds an ayah, cannot point at a
   word, and has no notion of position continuing.

The closed vocabulary changes the *decoder*, not the encoder: no beam search and no LM, the
posteriors go straight into an HMM over the text (§5). It also argues for small units (phonemes),
because the word-level constraint is supplied exactly by the reference.

**Keep 40 ms output.** Murattal is 4.8 units/s *(measured)*; hadr reaches 10–12 units/s *(est.)*.
CTC needs at least one frame per unit. 25 Hz leaves a 2× margin at hadr; 12.5 Hz leaves none and
would also halve the resolution used for madd durations (§4.3).

### 2.3 Changes to the model code

None are required before the next run. In order of value:

1. **Streaming forward with caches** (needed for WASM, §2.5).
2. Add chunk size 4 (160 ms) to the training mix `{4, 8, 16, 24}`; report PER at 320 ms as well as
   640 ms. The pointer should run at chunk 8: mean latency ≈ 160 ms + compute.
3. Intermediate CTC on the output of `inner` (after upsampling), weight 0.3. One extra linear head;
   typically worth a few percent relative on small models. Do it in the second run, not the first.
4. Cache the RoPE sin/cos tables per length instead of rebuilding them in all 12 blocks.

### 2.4 Training schedule changes

| Setting | Now | Change to | Why |
|---|---|---|---|
| steps | 30,000 | **20,000** | 30k × 3.82 s = 32 h, past the deadline. 20k = 21 h. |
| peak LR | 1.5e-3 | **8e-4**, warmup 2,000 | 120 s batches are noisy; 1.5e-3 is the value for batches 5–10× larger. |
| batch | 12,000 frames | **try 24,000** | If s/step rises by less than 2×, keep it and use LR 1.2e-3. Ten-minute test. |
| targets | stored in shard json | **derive at load** from `(surah, ayah_from, ayah_to)` and `ref.json` | Phonemizer fixes then never need re-prep. |
| checkpoints | overwrite `model.bpk` | also keep `model-{step}.bpk` every 5k | The tracker and extension work need a frozen model. |
| validation | 1 reciter | 2 reciters + the RetaSy held-out speakers once available | One reciter says little about learners. |

Mixed precision: worth one 10-minute test of f16 on Vulkan (the iGPU is memory-bandwidth bound), with
the CTC loss kept in f32. Not a blocker.

Add to batch construction (cheap, matters for the tracker):
- concatenate 2–4 consecutive ayahs of one reciter up to 30 s (`span_units` already supports it);
- insert 0–1.5 s of noise-floor frames before, after and between ayahs, so that non-speech maps to
  blank and not to whatever the model saw at utterance edges.

### 2.5 Streaming inference

`Model::forward_stream(chunk, &mut State)`; chunk = 8 output frames (32 fbank frames), left context
8 chunks (2.56 s) at 25 Hz and the same in seconds at 12.5 Hz. `State` holds:

- 5 fbank frames of tail for the two stride-2 convs;
- per block: K and V of the left context, and `k−1 = 14` frames of the depthwise conv input;
- the absolute frame index (RoPE is relative, so the index only has to be consistent).

Chunks are even, so the pool/upsample pair never straddles a chunk. Test: streamed output equals
the masked full forward to 1e-4.

### 2.6 Kaggle

A T4 is roughly 50–100× this iGPU on this workload *(est.)*. If the user wants it, the same `qv
train` built with the Burn CUDA backend trains a 24 M model (d=256, 4/8/4, ff 1024) on all data in
one 12 h session. Features upload as a private dataset: 170 h ≈ 9.8 GB of f16 fbank. Targets derive
from Quran Foundation text, so the upload must stay private (§11).

## 3. Units and phonemizer

### 3.1 Units: keep

35 units + blank, shadda collapsed, long vowels as single units, `N` for the ikhfa nasal. This is
the right level for tracking:

- collapsing shadda removes forced blank between identical labels and makes labels robust;
- madd length is not in the units, so **Shatibiyyah and Tayyibah share one unit string** except at
  about a dozen sites (§4). Tariq is read from durations and from those sites;
- the Quran is closed, so the phonemizer runs once at build time. No port of quran-transcript.

Text source: the Quran Foundation Content Sync snapshot, `text_uthmani_tajweed`. Word ids are the
`location` field `s:a:w`, which is exactly quran.com's `data-word-location` (§6). 77,429 words,
476,392 units, 6.15 units/word *(measured)*. Generated files stay under `data/` and are never
committed.

### 3.2 Bugs that corrupt labels — fix before the long run

Found by running `qv ref --show` and counting over `data/ref.json`.

| # | Bug | Extent *(measured)* | Fix |
|---|---|---|---|
| 1 | Pause form of fathatan keeps the nasal when the tanween letter is followed by a silent alif or ى: كَبِيرًا → `k a b I r a n`, should be `k a b I r A`. | 1,642 of 3,635 fathatan words; **902 are ayah-final**, so 14.5 % of ayahs get a wrong target tail (surahs 4, 17, 18, 19, 25, 33, 48, 71–78 …). | Register the tanween when it sits on the last *pronounced* letter. |
| 2 | Connected form of fathatan + alif becomes long when the nasal is assimilated: قَيِّمًا لِّيُنذِرَ → `q a y i m A l i…`, should be `q a y i m a l i…`; هُدًى وَ → `h u d A w a`. | 1,044 words. | A letter after fathatan never lengthens. |
| 3 | The name of Allah has no long vowel: ٱللَّهِ → `l a h i`. The QPC text writes no dagger alif there. | ≈ 2,700 words (also لِلَّهِ, بِٱللَّهِ, ٱللَّهُمَّ). | Special-case لّه in the jalalah → `l A h`. |
| 4 | ص with small sīn above (ۜ) is emitted as `S`. | 2:245:14, 7:69:22. | Emit `s`, with `S` as the alternative (§4). |

Bug 3 is consistent, so the model would learn it, but it makes `a` mean two durations and spoils the
tabi'i madd baseline that tariq detection needs.

### 3.3 Lower priority

- **Hamzat al-wasl start vowel.** The code tests letter index 3 and has a dead `&& false` branch.
  The rule: `a` for the definite article; otherwise `u` if the third letter of the word (index 2)
  carries an original damma, else `i`. Exceptions that take `i` despite a damma: ٱمْشُوا, ٱقْضُوا,
  ٱبْنُوا, ٱئْتُوا, ٱمْضُوا, and the nouns ٱسْم, ٱبْن, ٱبْنَت, ٱمْرُؤ, ٱمْرَأَت, ٱثْنَيْن, ٱثْنَتَيْن.
  Words that begin ٱلْ but are verbs (ٱلْتَقَى 3:155:6, ٱلْتَفَّتِ 75:29) are not the article. Only
  utterance-initial forms are affected; the tracker treats the prefix as optional anyway.
- **Munfasil mislabelled as muttasil.** 226 words that begin يَـٰٓ or هَـٰٓ before a hamza
  (يَـٰٓأَيُّهَا, يَـٰٓإِبْرَٰهِيمُ, هَـٰٓؤُلَآءِ, هَـٰٓأَنتُمْ …) carry `madda_obligatory_mottasel` in the
  source. They are munfasil in ruling. Only the madd-class side table is affected, not the units,
  but tariq detection depends on it. In هَـٰٓؤُلَآءِ the first madd is munfasil, the second muttasil.
- Tashil at 41:44:9 (ءَا۬عْجَمِىٌّ) currently drops the second hamza: emit `' A E j a m i y`.
- Imalah at 11:41:6 and ishmam at 12:11:6: leave as they are.

### 3.4 What the reference must carry for the tracker

Per unit position, beside the unit id:

- `alt`: a second acceptable unit (0 if none). Used for ta marbuta (`t`/`h`), fathatan `a`/`A`, and
  the variant sites of §4.
- `opt`: the unit may be skipped at no cost. Used for word-final short vowels and tanween nasals
  (pause forms), and for the hamzat al-wasl prefix `' V` (start forms), which is stored in the chain.
- `word`: index of the word it belongs to; `entry` weight if the position starts a word (§5.3).

Per long-vowel position, a madd class: tabi'i, munfasil, muttasil, 'arid, lazim, plus a flag for
madd al-ta'zim sites (لَآ إِلَـٰهَ) and for pre-pausal position.

This replaces the three parallel forms (`connected`, `pause`, `start`) at run time with one chain of
about 5.0·10⁵ positions. The three forms stay for building training targets.

## 4. Hafs: Shatibiyyah and Tayyibah

Shatibiyyah is itself one of the turuq inside Tayyibat al-Nashr, so the question the detector can
answer is: *is this recitation compatible with Shatibiyyah, and if not, which Tayyibah-only choices
were heard?* A reader on a Tayyibah tariq with tawassut al-munfasil and no other distinguishing
choice is acoustically a Shatibiyyah reader.

The rulings below are the standard lists; the sub-tariq detail varies between Rawdat al-Mu'addil,
al-Misbah and others. **Have a qualified teacher check this table against al-Dabba''s Sarih al-Nass
before any tariq label is shown to users.**

### 4.1 Variant sites

Locations are quran.com `s:a:w`. Where only the ayah is given, resolve the word by text at build.

| # | Feature | Where | Shatibiyyah | Tayyibah adds | Evidence |
|---|---|---|---|---|---|
| 1 | Madd munfasil | 2,485 tagged + 226 reclassified ≈ 2,711 sites, one per 29 words | 4 (or 5) | 2, 3 | Duration ratio, §4.3. **Main signal.** |
| 2 | Madd muttasil | ≈ 2,412 sites | 4 or 5 | 6 in some turuq | Duration ratio; supporting only. |
| 3 | Sakt | 18:1:11 → 18:2:1 (عِوَجَاۜ قَيِّمًا), 36:52:6 (مَرْقَدِنَاۜ هَـٰذَا), 75:27:2 (مَنْۜ رَاقٍ), 83:14:2 (بَلْۜ رَانَ) | sakt | idraj: `m a r A q`, `b a r A n a`, `E i w a j a N q a y i m a` | `n` / `l` present or merged; gap length. Only when read through. |
| 4 | ص or س | 2:245:14 وَيَبْصُۜطُ, 7:69:22 بَصْۜطَةً | sīn | ṣād | `s` vs `S` posterior. |
| 5 | ص or س | 88:22 بِمُصَيْطِرٍ | ṣād | sīn | same |
| 6 | ص or س | 52:37:7 ٱلْمُصَۣيْطِرُونَ | both | both | not discriminative; accept both |
| 7 | Takbir | before the basmalah; commonly from 93 to 114 | none | allowed | Phrase `' a l A h u ' a k b a r` at a surah boundary. Strong. |
| 8 | Ghunnah of nūn/tanween before ل and ر | 2,070 `idgham_wo_ghunnah` sites | none | in some turuq | Nasal duration at the junction. Weak; phase 2. |
| 9 | Sakt before hamza (ال, شَىْء, separated sākin) | many | none | in some turuq | Silent gap ≥ 80 ms before `'`. Weak; phase 2. |
| 10 | يَلْهَث ذَّٰلِكَ, ٱرْكَب مَّعَنَا | 7:176:20, 11:42:14 | idgham | izhar | `th` / `b` present. |
| 11 | يسٓ وَٱلْقُرْءَانِ, نٓ وَٱلْقَلَمِ read through | 36:1→2, 68:1 | izhar | idgham | `n` present. Rare: most stop. |
| 12 | 'Ayn of the openers | 19:1, 42:2 | 4 or 6 | 2 | Duration; two sites. |
| 13 | Madd al-ta'zim | لَآ إِلَـٰهَ with qasr elsewhere | n/a | 4 | Exclude these sites from the munfasil statistic. |

Accept both, never use as evidence (both readings exist on both sides, or the difference is not
audible to this model): ضَعْف 30:54:5, :10, :17 (`a`/`u`); ءَآلذَّكَرَيْنِ 6:143, 6:144, ءَآلْـَٰٔنَ 10:51,
10:91, ءَآللَّهُ 10:59, 27:59 (ibdal or tashil); مَالِيَهْۜ هَلَكَ 69:28:4 (sakt or idgham); فَمَآ
ءَاتَىٰنِۦَ 27:36:8 and سَلَـٰسِلَا 76:4:4 at pause; فِرْقٍ 26:63:11; نَخْلُقكُّم 77:20:2; تَأْمَ۫نَّا 12:11:6;
the mīm of الٓمٓ ٱللَّهُ 3:1→2.

### 4.2 Representation

Variant sites are `alt` units or short optional branches in the reference chain (§3.4), each tagged
with a variant id. The tracker follows whichever is heard. It is never penalised for a legitimate
wajh, which is what lets one reference serve both turuq.

### 4.3 Detection

Accumulate a log-likelihood ratio Λ = log P(obs | Tayyibah-only choices) − log P(obs | Shatibiyyah).

**Madd duration.** For every long-vowel position in a confidently tracked stretch, duration d =
frames from that unit's CTC peak to the next unit's peak. CTC peaks are not segment boundaries, but
the peak-to-peak interval tracks vowel length with about ±2 frames of jitter, and the quantity that
matters is large: 2 versus 4 counts is about 0.4 s, 10 frames, at murattal pace *(est.)*.

- Baseline T = running median of d over the reader's own tabi'i madd, excluding pre-pausal ones.
  The reader's speed cancels.
- For each munfasil site (not ta'zim, not pre-pausal), r = d / T. Model log r as Gaussian:
  mean log 1.0 under qasr, log 2.0 under tawassut, σ = 0.35 *(est.; fit on data)*.
- Each site adds its log-likelihood ratio to Λ. Sites arrive about every 15 s of murattal; eight
  sites, about two minutes, give a stable verdict *(est.)*.
- Muttasil gives a sanity check: its ratio should be ≈ 2 for everyone. If it is not, the duration
  measurement is broken for this reader and no verdict is shown.

**Variant words.** At a site, compare the posterior mass of the two alternatives over the aligned
frames. Sīn at 2:245 is neutral; ṣād there adds +3 nats to Λ. Idraj at a sakt site +3. Takbir +4.

**Output.** `Shatibiyyah-compatible` (Λ < −4), `Tayyibah` with the list of features heard (Λ > +4),
otherwise `undetermined`. The label never changes the tracking.

Validation: `obadx/qdat` (1,505 clips, MIT) has per-clip labels for madd munfasil correctness; a
qasr-reading EveryAyah-style reciter recording gives the positive class. Whether the CTC intervals
are accurate enough is an open empirical question; if not, train a small duration head later.

## 5. Tracker (`qv-track`)

### 5.1 Idea

A hidden Markov model whose states are the positions of the reference chain for the entire Quran,
run as a causal forward filter. The filter's distribution over positions *is* the tracker state.
Everything asked for is a transition or an emission:

- following: advance transitions scored by posteriors;
- **auto-drift**: the prediction step at the reader's measured speed, when emissions are flattened;
- **traceback** and skips: jump transitions with structured priors;
- far relocation and cold start: the same jumps with a small global prior;
- repeated passages: several modes held at once until a distinguishing word arrives.

Dense over the whole Quran is affordable (§5.7), which is why this replaces tilawa's separate
global n-gram search, local search, fuzzy aligner and commit heuristics (≈ 4,000 lines of TS).

### 5.2 State and recurrence

Chain positions j = 0..N, N ≈ 5.0·10⁵; state j means "the last unit emitted is R[j]". α_t(j) is the
filtered probability, renormalised every frame.

Per 40 ms frame, with posteriors P_t(·) from the model:

```
m_t(j)    = P_t(R[j]) + P_t(alt[j])                    match
stay_t(j) = P_t(blank) + m_t(j) + ε_ins·(1 − P_t(blank) − m_t(j))
e_t(·)    = q_t·(·) + (1 − q_t)·c                       tempering, c = 1/36

α'(j) = e_t(stay_t(j)) · (1 − a_t) · α(j)
      + e_t(m_t(j)) · [ a_t·α(j−1) + s2(j)·α(j−2) + s3(j)·α(j−3) + ℓ_t·J_t(j) ]
```

- `a_t`: advance probability per frame = v·0.04, v the reader's speed in units/s.
- `s2(j)`: skip one unit. 0.3·a if `opt[j−1]`, else 0.02·a (deletion).
- `s3(j)`: skip two. 0.3·a if `opt[j−1]` and `opt[j−2]` (the `' V` wasl prefix), else 0.
- `ε_ins` = 0.02: an unexpected non-blank costs 3.9 nats but does not kill the path.
- `ℓ_t`, `J_t`: jump mass and where it lands (§5.3).
- `q_t`: evidence quality (§5.4).

Ayah and surah boundaries are ordinary adjacency. A basmalah chain is spliced in before each surah
start as an optional detour, and isti'adha, takbir and "sadaqa Allah" sit in a small side chain
reachable from any pause, so they absorb audio instead of pulling the pointer somewhere wrong.

### 5.3 Jumps: traceback, skip, relocate

Jump mass ℓ_t leaves all states in proportion to α and lands on word-start positions.

When:

| Situation | ℓ_t |
|---|---|
| Continuous speech | 2·10⁻⁴ per frame (stumble and restart mid-breath) |
| First frame of speech after a pause ≥ 0.3 s | one-off 0.25 (0.5 in hifz mode) |
| State `Searching` | 0.05 per frame |

Where, relative to the current best word m (J_t sums to 1):

| Share | Target | Weight within the share |
|---|---|---|
| 0.70 | back, from m to the start of the ayah three before | b(w)·exp(−d/25), d in words |
| 0.12 | forward, to the end of the ayah two after | b(w)·exp(−d/8) |
| 0.08 | words currently visible on the quran.com page | b(w) |
| 0.05 | rest of the current surah | b(w) |
| 0.05 | whole Quran | b(w) |

b(w) = 1.0 at an ayah start, 0.6 after a waqf mark (ۖ ۗ ۚ ۛ ۙ ۘ; 4,359 in the text *(measured)*), 0.15 at
any other word, ×4 at a surah start. Hifz repetition restarts overwhelmingly at ayah starts and
waqf marks; the 0.15 keeps arbitrary restarts possible.

How fast a jump wins. A correct landing gains about 2–3 nats per matched unit over a mode that must
explain the same audio as insertions (ε_ins costs 3.9 nats each). Starting from its prior:

| Jump | Prior of the landing | Units to overtake | Time at 4.8 u/s *(est.)* |
|---|---|---|---|
| Start of this or the previous ayah, after a pause | ≈ 0.05–0.15 | 2–3 | 0.4–0.7 s |
| A waqf phrase back, mid-speech | ≈ 10⁻⁵ | 4–5 | 0.9–1.1 s |
| Anywhere in the Quran, after a pause | ≈ 10⁻⁷ | 6–8 | 1.3–1.7 s |
| Cold start, uniform over word starts | 1.3·10⁻⁵ | 5–7, more if the phrase recurs | 1–3 s |

These prior weights are the tunable surface of the tracker; they are the only numbers to fit on
the evaluation sets (§8).

### 5.4 Evidence quality, drift, silence

A front-end VAD runs on the fbank frames: frame energy against a tracked noise floor (minimum
statistics over 3 s), with 120 ms hangover. It gives `voiced_t` independently of the model.

- **Silence** (`voiced` false for ≥ 200 ms): a_t = 0. Nothing advances. The pointer stops on the
  last word. This is the rule that stops drift.
- **Speech with evidence**: q_t = 1. Normal operation.
- **Speech without evidence**: `voiced` is true, but over the last 0.6 s the model produced no
  non-blank peak above 0.5 where v·0.6 ≈ 3 units were expected. Then q_t falls to 0 with a 200 ms
  time constant. Emissions flatten, and the recurrence reduces to pure prediction:
  the mode moves forward at v units/s and widens.

  Under pure prediction the position variance grows by a(1−a) per frame. At v = 4.8, a = 0.19:
  after 5 s, σ ≈ 4.4 units, under one word. After 10 s, σ ≈ 6.2 units. The pointer therefore stays
  meaningful through a noisy stretch, and when evidence returns the filter re-sharpens on its own,
  forward or backward, within the widened mode.

  CTC's blank needs this treatment: blank is not "no information", it means "stay". Without
  tempering, mumbling would freeze the pointer instead of drifting it.
- **Drift cap**: if q_t < 0.3 for 8 s of voiced audio, state becomes `Searching`; the highlight
  dims and stops. Conversation is not recitation, and the pointer must not walk through a page
  while the user talks to someone.

Reader speed v: EMA (time constant 8 s) of the advance of the best position per voiced second,
updated only when `Locked` and q_t > 0.7; clamped to 2.5–14 units/s; initial 4.8. It is kept across
pauses and reset on `Searching`.

### 5.5 Pointer and display states

Each frame: j* = argmax α; mode mass c = Σ α over j* ± 30 units; pointer word = the word of j*.

| State | Condition | Display |
|---|---|---|
| `Searching` | c < 0.35, or drift cap reached | no highlight |
| `Tentative` | 0.35 ≤ c < 0.6, or two modes within a factor 2 | dim highlight on the mode with the larger prior |
| `Locked` | c ≥ 0.6 | highlight |
| `Drifting` | `Locked` and q_t < 0.3 | highlight, dashed |
| `Paused` | silence | highlight held |

Hysteresis on the displayed word: forward within the mode is immediate; a move backward or to
another mode needs that mode to hold c ≥ 0.6 through 3 matched units or 400 ms. This is the only
rule outside the HMM, and it exists so the highlight does not flicker between copies of a repeated
phrase.

Repeated passages (فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ is 31 ayahs) need no special code. Continuity keeps
almost all the mass on the copy that follows from where the reader was; on a cold start the copies
are tied, the state is `Tentative`, and the visible-page prior picks the one the user is looking at.

### 5.6 Alignment for durations and evaluation

A ring buffer keeps the last 30 s of posteriors. On demand, a Viterbi pass over the locked stretch
(the same transitions, max instead of sum) gives per-unit peak frames. Used for madd durations
(§4.3), for word timestamps in evaluation, and later for segmenting long ayahs into training
utterances.

### 5.7 Cost

Per frame: one gather of N match values from a 36-entry table, plus five multiply-adds per state.
About 3 M flops per frame, **75 M flops/s** at 25 Hz: under 3 % of one native core, about 10 % of
a core in WASM SIMD *(est.)*. Memory: two f32 arrays of N, plus unit, alt, flags and word index:
about 8 MB. No pruning; clamp α below 10⁻³⁰ to zero to avoid denormals. If WASM proves tight, run
the dense update only while `Searching` or within 2 s of a pause, and a ±2,000-position window
otherwise.

### 5.8 API

```rust
pub struct Tracker { /* α, reference chain, speed, VAD state */ }
pub struct Frame<'a> { pub logp: &'a [f32; 36], pub energy: f32 }
pub struct Pointer { pub word: u32, pub loc: (u16, u16, u16), pub state: State,
                     pub confidence: f32, pub speed: f32 }
impl Tracker {
    pub fn new(reference: &Chain, opts: Options) -> Self;
    pub fn set_visible(&mut self, words: Range<u32>);   // from the content script
    pub fn push(&mut self, f: Frame) -> Option<Pointer>; // Some when the display changes
}
```

`qv-track` depends on `qv-text` only: no Burn, builds for `wasm32-unknown-unknown`. Target size:
under 500 lines.

## 6. quran.com integration

### 6.1 What the page gives us *(verified on quran.com/112, 18 Nov 2026)*

- Every word is `<div role="button" data-word-location="112:1:1" class="QuranWord_container__…">`.
  The attribute is a named constant in the site's source (`DATA_ATTRIBUTE_WORD_LOCATION` in
  `QuranWord.tsx`) and the same component renders translation and reading views.
- The ayah-end marker is also a word (`112:1:5`, `char_type_name: "end"`). Our reference keeps only
  `char_type_name == "word"`, with the site's own positions, so ids match with no mapping table.
- Verse containers carry `data-verse-key`, `data-page`, `data-chapter-id`.
- Class names are CSS-module hashes and change with deploys: never select by class.
- The list is virtualised (`data-virtuoso-scroller`): off-screen words are not in the DOM.
- The site's own audio highlight is React state and is switched off for the Tajweed font, so we
  cannot reuse it.

The tajweed-coloured Madani mushaf the user wants is quran.com's own setting (Reading view, font
"Tajweed"). The extension works on the word container and is independent of the font.

### 6.2 Highlight and scroll

- Highlight with the **CSS Custom Highlight API**: `CSS.highlights.set("qv", new Highlight(range))`
  with the range over the word's contents, styled by an injected `::highlight(qv)` rule. No DOM
  mutation, so React re-renders cannot fight it. Re-resolve the element on every pointer change.
  Fallback: an absolutely positioned overlay from `getBoundingClientRect`.
- Three styles for `Locked`, `Tentative`, `Drifting`. No one-sided accent borders.
- Scroll with `scrollIntoView({block: "center", behavior: "smooth"})` only when the word leaves the
  middle 60 % of the viewport.
- Word not in the DOM: same surah → scroll toward it a viewport at a time until it renders (give up
  after 2 s); other surah → `location.assign("/{s}?startingVerse={a}")`. The tracker lives outside
  the page, so a navigation loses nothing.
- The content script reports the first and last visible `data-word-location` on scroll (throttled
  to 4 Hz) for the visible-page prior.
- While the pointer is active, do not steal clicks or focus; one toggle button, one status dot.

### 6.3 Stage 1: native listener (today)

`qv listen`: cpal microphone → fbank → streaming model (Flex, native) → tracker → JSON pointer
events on `ws://127.0.0.1:<port>`. The extension's service worker connects (host permission for
`http://127.0.0.1/*`) and relays to the content script. Full CPU speed, no WASM port, no microphone
permission flow. This is the development loop for the tracker and the first usable product on the
user's own machine.

### 6.4 Stage 2: all in the extension

- **Microphone.** Permission belongs to the origin `chrome-extension://<id>`. An offscreen document
  can capture (`reasons: ["USER_MEDIA"]`) but cannot show the prompt. So: on first use open a
  visible extension tab that calls `getUserMedia` on a click; afterwards the offscreen document
  gets the stream silently.
- **Audio path.** Offscreen document: `AudioContext({sampleRate: 16000})` → AudioWorklet → 320 ms
  blocks → Web Worker running the WASM (fbank, model, tracker) → `chrome.runtime` message → content
  script. Model inference must not run on the worklet thread.
- **WASM.** `qv-wasm` crate: `qv-audio` (fbank only), `qv-model` on burn-flex (SIMD128 via
  macerator/gemm), `qv-track`. Manifest CSP needs `'wasm-unsafe-eval'`. Start single-threaded
  (RTF 0.1–0.25 *(est.)* for model + tracker). Threads need SharedArrayBuffer, which extension pages
  get by setting `cross_origin_embedder_policy` and `cross_origin_opener_policy` in the manifest;
  add only if needed. WebGPU through burn-wgpu is a later option.
- **Weights.** 10.63 M params: 42 MB f32, **21 MB as f16** (ship this; expand at load), ≈ 11 MB
  int8 later. Packaged in the extension, not fetched. The reference chain is ≈ 3 MB.
- Everything stays on the device. No audio leaves the machine.

Alternatives, ranked: (1) native + WebSocket now, WASM offscreen next; (2) side panel hosting the
WASM — simpler permission flow but it must stay open; (3) content script running WASM inside
quran.com's origin — subject to the page's CSP and permission prompt under the site's name; (4)
Native Messaging host — same speed as (1) with installer friction.

## 7. Data

### 7.1 Sources *(checked on the Hugging Face API, 18 Nov 2026)*

| Dataset | Access | Licence | Size | Content | Use |
|---|---|---|---|---|---|
| `tarteel-ai/everyayah` | open | none stated | 234,732 clips, 117 GB | professional reciters, per ayah, imla'i text | in use (34 shards ≈ 170 h) |
| `Buraaq/quran-md-ayahs` | open | none stated | 187,080 clips, 35 GB MP3, ≈ 450 h | 30 reciters × 6,236, with `surah_id`, `ayah_id` | **cheaper way to add reciters**: 3.4× fewer bytes per hour, no text matching |
| `deepdml/tlog-clean-sf16k` | **open** | none stated; upstream CC-BY-4.0 | 392,927 clips, 55 GB FLAC | Tarteel users on phones, text in `sentence` | **main non-professional source** |
| `tarteel-ai/tlog` | gated (auto) | CC-BY-4.0 | 745 files | same, plus other splits | if the user adds an HF token |
| `RetaSy/quranic_audio_dataset` | open | none stated | 6,828 clips, 1.26 GB | 1,287 non-Arabic speakers, 11+ countries, correctness labels | train on part; **learner test set** |
| `obadx/muaalem-annotated-v3` | open | MIT | 286,586 segments, 97 GB | pause-segmented, Uthmani word spans | phase 2: mid-ayah starts and stops |
| `zaibihassan/Quranic-Recitation-Data` | open | Apache-2.0 | 34 reciters, full surahs, opus | **word timestamps** | long-form pointer evaluation |
| `obadx/qdat` | open | MIT | 1,505 clips, 0.78 GB | learners, madd labels | tariq/madd validation |
| `QUD-Technologies/quranic-universal-ayahs` | gated (manual) | other | 1,083 files | — | skip |
| `FaisaI/tadabur` | open | CC-BY-NC-4.0 | 938 GB, 1,400 h, 600+ reciters | word alignments | skip: size and NC |

Datasets with no stated licence are usable for a personal tool; they are a question the day the
model is published (§11).

### 7.2 Bootstrap without a teacher

1. Train on professional audio with text labels (running).
2. Score every tlog clip with that model: CTC loss per target unit against the phonemized `sentence`
   (matched to a verse span with the existing skeleton matcher). Crowd clips are often truncated,
   wrong or noise.
3. Keep clips below a loss threshold (expect to drop 10–20 %), fine-tune on professional + kept
   tlog, and repeat once. This is self-cleaning, not distillation; no external model is involved.
4. Use the tracker's Viterbi alignment (§5.6) to cut long and mujawwad ayahs (> 40 s, skipped today)
   at pauses, which also yields utterances that start and stop mid-ayah.

Forced alignment is therefore needed, but only our own, and only after the first model.

### 7.3 Augmentation, all in the feature domain

Features are precomputed log-mel, so augmentation runs on them. Pure Rust, no raw audio needed at
training time.

| Augmentation | How | Why |
|---|---|---|
| **VTLP** | resample the mel axis by α ∈ [0.85, 1.15], linear interpolation | EveryAyah is adult men; this is the only stand-in for women and children until tlog is in. **Add now.** |
| Additive noise | `log(exp(x) + g·exp(n))`, n from a noise fbank shard, SNR 5–30 dB | fans, rooms, traffic. Synthetic pink/brown/hum today; MUSAN noise (OpenSLR-17, CC-BY-4.0, ≈ 6 h) as precomputed fbank later. |
| Reverb | convolve each band's power envelope with an exponential tail, T60 0.2–0.8 s | late reverberation smears energy in time; this approximates it without impulse responses. |
| Channel | add a smooth random curve to log-mel, ±6 dB; floor all bins above a cutoff of 3.4–7 kHz | phone and laptop microphones. |
| Gain | ±10 dB before the floor | level variation, and it exercises the VAD noise floor. |
| Tempo, SpecAugment | already in | — |

Apply noise and reverb to 60 % of batches. Real impulse responses (OpenSLR-28) need raw audio and
are deferred.

## 8. Evaluation

Splits are by reciter or speaker, never by clip.

| Set | Source | Measures |
|---|---|---|
| Pro-clean | 2 held-out EveryAyah reciters | PER (full context, 640 ms, 320 ms) |
| Learner | 20 % of RetaSy speakers, never trained on | PER; ayah acquisition |
| Long-form | 3 held-out reciters from `zaibihassan` with word timestamps, whole surahs | word-pointer accuracy and lag |
| Scripted | synthesised from long-form audio using the word timestamps | traceback, skip, drift |
| Own voice | the user reciting 10 min with repeats, hand-marked | everything, on the real microphone |

Scripted sessions are cut and spliced by word timestamp: go back one phrase, back 1, 2, 3 ayahs,
skip one ayah, repeat an ayah three times; replace 2–8 s stretches with babble at 0 dB (drift) or
with silence (must stop).

Metrics and first targets:

| Metric | Definition | Target, first model | Later |
|---|---|---|---|
| PER, pro-clean, 320 ms | edit distance / reference units | ≤ 10 % | ≤ 5 % |
| Acquisition time | speech onset to `Locked` on the right ayah | median ≤ 3 s | ≤ 2 s |
| Correct ayah within 5 s | cold start, learner clips | ≥ 80 % | ≥ 95 % (tilawa: 84 %) |
| Word-pointer accuracy | share of voiced time with the pointer within ±1 word of truth | ≥ 90 % | ≥ 97 % |
| Pointer lag | median of pointer time − word onset | ≤ 500 ms | ≤ 350 ms |
| Traceback latency | splice point to pointer on the new place | median ≤ 1.5 s | ≤ 1.0 s |
| False jumps | moves of more than 3 words to a wrong place, per 5 min | ≤ 1 | ≤ 0.3 (tilawa: 0.44) |
| Drift error | pointer error in words at the end of a 5 s masked stretch | ≤ 2 words | ≤ 1 |
| Silence creep | words advanced during 5 s of silence | 0 | 0 |
| Tariq | correct label after 3 min, on labelled recordings | report only | ≥ 90 % |

`qv eval-track` replays audio or cached posteriors through the tracker and prints this table.
Caching posteriors per model makes tracker tuning a seconds-long loop with no GPU.

## 9. Plan for the remaining 26 h

Training runs in the background throughout; hours are from now (T).

| When | Work | Done when |
|---|---|---|
| T+0 – 1.5 | Fix phonemizer bugs 1–4 (§3.2) and the 226 madd classes; derive targets at load; add VTLP + synthetic noise; add silence padding and ayah concatenation. | `qv ref --show 4:1 18:2 1:1 2:245` prints the corrected forms; unit tests for each bug. |
| T+1.5 | Ten-minute batch test (12k vs 24k frames). **Start run A**: current model, 20k steps, LR 8e-4, checkpoints every 5k. | loss falling; first eval at step 1,000. |
| T+1.5 – 5 | `qv-track`: chain builder in `qv-text`, forward filter, jumps, VAD, display states. Unit-test on synthetic posteriors made from the reference (one-hot with noise, with scripted jumps and masked stretches). | synthetic traceback, skip, drift and silence tests pass. |
| T+5 – 7 | `forward_stream` with caches; equality test against the masked forward. `qv listen` (cpal → fbank → model → tracker → stdout). | streamed = full to 1e-4; pointer prints while reciting with the ≈ 4 h checkpoint. |
| T+7 – 9 | WebSocket server in `qv listen`; minimal MV3 extension: service worker relay, content script with Custom Highlight, scroll, visible-range report. | **end-to-end pointer on quran.com**, crude model. |
| T+9 – 13 | `qv eval-track`; fetch `zaibihassan` held-out reciters and RetaSy; build the scripted set; tune the jump priors and q_t thresholds on cached posteriors. | the §8 table exists with real numbers. |
| T+13 – 18 | Fetch `tlog-clean-sf16k` (55 GB) and prep in the background (CPU is free while the iGPU trains); loss-filter with the latest checkpoint. Tariq: madd-class table, duration statistic, variant alts, LLR; test on a Shatibiyyah reciter and one qasr recording. | tlog filtered list; tariq readout in `qv listen`. |
| T+18 – 22 | Run A ends (≈ T+22). **Start run B**: fine-tune from A on professional + filtered tlog + RetaSy train, with InterCTC and chunk 4. | run B training. |
| T+22 – 26 | `qv-wasm` build, offscreen document, microphone grant page; measure RTF in the browser. Re-run the §8 table with the run A final model. | extension works without the native process, or a measured reason why not. |

If something slips, the order of sacrifice is: tariq detection, then WASM, then tlog. The native
end-to-end pointer at T+9 and the evaluation table at T+13 are not negotiable, because every later
decision needs them.

Workspace:

```
crates/qv-text    units, phonemizer, reference, chain (alt/opt/madd class/variants), matching
crates/qv-audio   decode, resample, fbank, VAD, feature-domain augmentation, shards
crates/qv-model   Conformer U-Net, masks, forward_stream + State
crates/qv-track   HMM filter, jumps, drift, display states, Viterbi alignment, tariq LLR   (new)
crates/qv         CLI: ref, prep, train, eval, eval-track, listen (cpal + WebSocket)
crates/qv-wasm    wasm-bindgen wrapper: push_audio(&[f32]) -> pointer events              (new)
ext/              MV3 extension: service worker, offscreen document, content script       (new)
```

## 10. Risks

| Risk | Sign | Response |
|---|---|---|
| Model memorises the text and hallucinates the next words through noise | PER on spliced, out-of-order audio much worse than on in-order audio | The scripted set measures it. More ayah concatenation in random order; it is the tracker's job to supply order, not the model's. |
| All-male professional data fails on women and children | learner PER ≫ pro PER | VTLP now, tlog in run B. |
| CTC peak timing too loose for madd durations | muttasil ratio not ≈ 2 | No tariq verdict shown; add a duration head later. |
| Dense tracker too slow in WASM | RTF > 0.5 in the offscreen document | windowed update (§5.7). |
| iGPU training stalls or runs out of shared memory | s/step climbing, swap | fall back to Flex CPU (103 GFLOPS measured) with 120 s batches. |
| quran.com changes the attribute | no elements match | one selector in one file; the site's own code treats it as a constant. |

## 11. Decisions for the user

1. **Restart training now with corrected labels?** Recommended. The current run is at step 25, so
   nothing is lost, and the label errors affect 14.5 % of ayah endings and every "Allah".
2. **Kaggle T4?** It would turn run B into a 24 M model trained on everything in one session. It
   means uploading feature shards and targets derived from Quran Foundation text to a private
   Kaggle dataset. Is that acceptable under the QF terms you work to?
3. **tlog.** The ungated mirror is enough to start. A Hugging Face token for `tarteel-ai/tlog`
   gives the official, licensed (CC-BY-4.0) copy; preferable if the model is ever published.
4. **Publishing.** Several sources state no licence. Fine for a personal tool. If you intend to
   publish weights or the extension, say so now and run B will use only MIT / Apache / CC-BY data.
5. **Tariq table (§4.1).** It needs review by a qualified teacher before any tariq label is shown.
   Until then the detector should only report raw features ("munfasil ratio 1.1").
6. **Stage 1 delivery.** A native process plus a thin extension is the plan for today. If a
   background process is unacceptable even temporarily, WASM moves earlier and the tracker tuning
   later.
7. **Which tariq do you recite?** A ten-minute recording of you, with repeats, is the single most
   useful test file for this project.

## Sources

- Burn CTC loss: https://docs.rs/burn-nn/0.21.0/src/burn_nn/loss/ctc.rs.html ; fused CubeCL kernel:
  https://docs.rs/burn-cubecl/0.21.0/burn_cubecl/kernel/ctc/ ; local crates `burn-nn-0.23.0-pre.2`
  (`loss/ctc.rs`, `loss/rnnt.rs`), `burn-flex-0.23.0-pre.2` README (SIMD128, f16, quantization).
- quran.com DOM: fetched https://quran.com/112 ; `DATA_ATTRIBUTE_WORD_LOCATION` in
  https://github.com/quran/quran.com-frontend-next (`src/components/dls/QuranWord/QuranWord.tsx`).
- Quran Foundation API word fields: https://api.quran.com/api/v4/verses/by_key/2:255?words=true ;
  font rendering: https://api-docs.quran.foundation/docs/tutorials/fonts/font-rendering/
- Datasets: https://huggingface.co/datasets/tarteel-ai/everyayah ,
  https://huggingface.co/datasets/Buraaq/quran-md-ayahs (paper https://arxiv.org/abs/2601.17880),
  https://huggingface.co/datasets/deepdml/tlog-clean-sf16k ,
  https://huggingface.co/datasets/tarteel-ai/tlog ,
  https://huggingface.co/datasets/RetaSy/quranic_audio_dataset ,
  https://huggingface.co/datasets/obadx/muaalem-annotated-v3 ,
  https://huggingface.co/datasets/zaibihassan/Quranic-Recitation-Data ,
  https://huggingface.co/datasets/obadx/qdat ,
  https://huggingface.co/datasets/FaisaI/tadabur (paper https://arxiv.org/abs/2604.18932).
- Tilawa (reference project): `docs/model-card.md`, `packages/core/src/engine/tracker.ts`,
  `reference.ts` in the local clone of https://github.com/yazinsai/tilawa
- Hafs turuq: https://www.abouttajweed.com/08050402.htm (ways of Hafs, takbir, qasr al-munfasil),
  https://www.abouttajweed.com/as-sakt.htm (sakt positions),
  https://al-tanzil.co.za/wp-content/uploads/2014/08/Narration-of-hafs-via-tariq-of-misbah.pdf .
  The site-by-site table in §4.1 is from general knowledge of the standard lists and is not fully
  covered by these pages; see decision 5.
- MV3 microphone and offscreen documents:
  https://developer.chrome.com/docs/extensions/reference/offscreen ,
  https://groups.google.com/a/chromium.org/g/chromium-extensions/c/V09VMCLzvWM ,
  https://developer.chrome.com/docs/extensions/mv3/screen_capture

## 12. Letter-level pointer and the recitation checker *(added after the user's questions, 18 Nov)*

### 12.1 Letter precision
The tracker state is a unit position, so the pointer already knows where it is inside a word. The
phonemizer records, for every unit, the ordinal of the base letter it was read from
(`WordUnits::letters`, `Chain::letter`); `Pointer::letter` carries it. Letters are counted over
U+0621–U+064A, U+066E, U+0671, U+06E5, U+06E6; marks do not count. Example, فَسَيَكۡفِيكَهُمُ:
`f a|0 s a|1 y a|2 k|3 f|4 I|5 …`. The extension highlights the word and, in text fonts, the current
letter with the CSS Custom Highlight API (no DOM mutation). In the QCF mushaf view a word is one
glyph, so it shows a progress underline (`letter + 1` / `letters`). Target: the highlighted letter
is within ±1 of the spoken one while `Locked`; measured with word/letter timestamps from Viterbi on
the evaluation sets (§8). The 0.2 s lead (`Options::lead_secs`) offsets chunk latency.

### 12.2 Checker: what is flagged, and how
All checks run on a Viterbi alignment of the locked stretch (§5.6) against the chain, never on the
greedy transcript.

| Check | Signal | Highlight |
|---|---|---|
| Wrong haraka (كُتِبَ read *kutaba*) | expected unit `i`, aligned frames dominated by `a` (posterior ratio, GOP) | the letter, red; tooltip "fatha heard, kasrah expected" |
| Wrong/omitted/added word | alignment substitutions/insertions/deletions spanning a word | the word |
| Makhraj confusions (ح/ه, ع/ء, ص/س, ض/د, ظ/ذ/ز, ق/ك, ط/ت) | GOP: log P(expected) − max log P(confusable) over the aligned frames | the letter |
| Madd length | aligned duration ÷ reader's harakah (median tabi'i madd ÷ 2); class ranges per tariq (§4) and *taswiyah* (same class, same length) | the madd letter; tooltip "3 counts, 4–5 expected" |
| Shaddah (فَسَبِّحْ read *fasabiḥ*) | shadda flag per position; consonant hold (end of preceding vowel → start of next) ÷ reader's median singleton of the same class; flag if < 1.5 | the letter |
| Ghunnah | duration of `N` / nasal on idgham-with-ghunnah sites, 2 counts | the letter |
| Vowel quality (fatha as *a* not *e*; kasrah, dammah) | LPC formants (F1/F2) on the aligned vowel, Lobanov-normalised to the reader's vowel space; expected region depends on tafkhim/tarqiq of the neighbouring consonant | the letter |

Run-2 model change: multi-task CTC heads for the sifat (jahr/hams, itbaq, isti'la', ghunnah,
qalqalah, tafkhim) trained on `obadx/muaalem-annotated-v3` (MIT), which carries exactly these
labels; they sharpen the makhraj and tafkhim checks.

Calibration and honesty: thresholds are set on recordings with known mistakes (RetaSy learners,
the user's own scripted takes). Until calibrated, the checker shows "sounded different", with a
confidence, never a grade. Vowel and madd checks are the most reliable; shaddah and vowel quality
need the most data.

### 12.3 Corrections and repeats
A restart (the reader goes back a few words or 1–3 ayahs) is a jump with the local-back prior
(§5.3); relocation ≈ 0.4–0.7 s. The checker marks open suspicions inside the abandoned span as
`resolved` (self-corrected) once the re-recitation of that span aligns cleanly, and labels the span
`repeated`, not an error. Repeated restarts on the same word count once.

### 12.4 Replay and feedback *(built: `crates/qv/src/feedback.rs`, `extension/content.js`)*
`qv listen` keeps the session audio in memory. At each pause after a locked stretch it aligns the
stretch and sends `{"findings":[{id, loc, letter, kind, detail, t0, t1}]}`. Madd findings are sent
only outside the class range (tabi'i 1.3–3, munfasil 1.3–6 so qasr and tawassut both pass, muttasil
3–6.5, lazim 4.5–7.5). The page marks the letter red; clicking the word opens a popover:

- ▶ Replay: `{"replay":id}` → a WAV of the span ±0.5 s, played in the page.
- Not a mistake (enabled only after a replay), Mistake, Undo: `{"feedback":{id,label}}`.

Feedback goes to `data/feedback/<session>/log.jsonl`, append-only, latest label wins; on first
feedback the clip (±1.5 s) and the finding are saved beside it. Use:

1. **Now, per reader:** false positives per check kind lower that kind's confidence for this
   reader (to do: persist per-kind counts and apply them as a prior on the threshold).
2. **Next fine-tune:** `false_positive` clips are verified-correct audio with known units: add them
   to training with weight ×3 (hard positives). Only labels at least 24 h old and not undone are
   used, so accidental marks have time to be reverted. `confirmed` clips calibrate checker
   thresholds (they are the labelled mistakes the vowel/shaddah/makhraj checks lack).

## 13. Lessons from the first runs *(18 Nov)*

- **The model ignored its input.** Run v1 plateaued at loss ≈ 2.9 and emitted the same string for
  every utterance. `qv debug-input` showed log-probs changed by 0.008 between real audio and zeros.
  The cause: the frontend projection drifted during training to std ≈ 40, mostly a constant offset,
  so the audio's frame-to-frame variation became a few percent of the activation and the blocks
  learned to discard it. A LayerNorm after the projection (`Model::in_norm`) fixes it: at step 500
  of run v2 the real-vs-zeros difference is 1.0 and the signal survives every block.
- An overfit test on 16 utterances does **not** prove the input is used: distinct lengths are
  enough to memorise them. Probe input sensitivity instead (`qv debug-input`).
- Curriculum (`--full-context-steps`, `--light-aug-steps`): full-context attention and no
  augmentation for the first 3k steps, then the streaming and augmentation mix.
- Never train on the Radeon 610M: it drives the desktop and a long Vulkan kernel tripped the amdgpu
  ring timeout (GPU reset). Local training uses the CPU (Flex, rayon + simd); remote runs use CUDA
  (`--features cuda`) on Colab/Kaggle, with the reference rebuilt from the public quran.com API
  (`qv ref --from-api`) so no Quran Foundation data has to be uploaded.
- **Training audio is band-limited at ~6 kHz.** Every tarteel-ai/everyayah reciter has energy
  collapsing to the floor above ~5.9 kHz; real microphones and other sources do not. All audio is now
  low-passed to `resample::BAND_LIMIT_HZ` (5.9 kHz) before features, so the top mel bins stay in
  distribution. Before this, held-out MP3s were unrecognisable.
- **Recording level matters.** Features use fixed global statistics, and training levels are
  consistent, so a loud recording (≈ +20 dB) degraded recognition badly. Inference now shifts
  log-mel features so the speech level matches training (median −3.64; `Listener::match_level`,
  running 10 s estimate in `qv listen`), and training adds random gain (±2 nats).
- **Tracker fixes from real audio:**
  - Evidence quality must be judged over a window longer than the longest madd
    (`EVIDENCE_FRAMES` = 2.4 s). A peaky CTC model emits blanks through a held vowel, and the
    old 0.6 s window flattened the emissions exactly on Quranic madd.
  - With good evidence, stay and advance both weigh 1 (as in CTC's own forward pass). The
    speed-based duration prior applies only as evidence fades (drift). With the prior always on,
    each correct advance cost ×4 against lingering, and the filter crawled. Seeded at 2:2 it
    now keeps pace with the reciter.
  - Confusable openings (2:1–2 vs 32:1–2, الٓمٓ … ٱلۡكِتَـٰبُ لَا رَيۡبَ فِيهِ) are resolved by later words;
    the quran.com visible-page prior removes most cold-start ambiguity.
- **Open: drift when the model mishears.** On a reciter far from the training channel (Abdallah
  Abdal), long stretches are garbled; the pointer then sticks where staying is cheapest instead of
  drifting. Peak-based evidence cannot see this (the model is confident, just wrong). A fit signal
  (does the hypothesis expect the consonant spikes it hears?) detects it well, but feeding it into
  q flattens the emissions and the filter cannot re-acquire. The next attempt should apply poor fit
  to the *transitions* only (a forward push at reading speed) and leave emissions intact. More
  reciter diversity (run B) shrinks the problem at the source.
- **Data diversity was the decisive fix for unseen reciters.** v2 (HF everyayah only) reached
  PER 18–20% on HF validation but tracked a held-out reciter (Abdallah Abdal, full surahs with
  word timestamps) at only 8–44% exact words. Fine-tuning for 1,000 steps on everyayah.com
  full-band recordings (8 new reciters + 6 alternate channels), RetaSy learners, random gain and
  concatenated ayahs with pauses (v3) gave 80–83% exact / 97–99.9% within ±1 word, 0 wrong
  jumps, on Ya-Sin, al-Mulk and an-Naba', with or without the visible-page prior.
- **Open: madd lengths.** Viterbi spans over CTC posteriors are not acoustic durations. Consonant
  to consonant syllable intervals (short ≈ c + h, tabi'i ≈ c + 2h) give a stable tabi'i baseline
  (1.8–2.2 counts) but still over-read muttasil (8–11) and lazim (≈ 22) on Jibreel 2:1–5, so the
  munfasil LLR points the wrong way. Do not show madd counts or a tariq label until a duration-aware
  head (or frame-level alignment targets) is trained and checked on labelled recordings.

## 14. Next steps *(Fable, 18 Nov evening)*

### 14.1 Madd durations

**First: the Jibreel reading may be right, and the count model wrong.** `qv check` on
`jibreel_2_1-5.wav` gives harakah 160 ms, munfasil 2.2 counts (n=2, بِمَآ أُنزِلَ), muttasil 10.8
(n=2, أُوْلَـٰٓئِكَ), lazim 22.8. Munfasil and muttasil both end at a hamza, so the same boundary
error applies to both; a 5× difference between them (≈ 0.35 s vs ≈ 1.7 s) is not a measurement
artefact. The likelier reading: this recording *is* qasr al-munfasil, and a slow reciter's muttasil
and lazim are far longer than "4 and 6 short vowels". Counts are a relative convention, not a
linear multiple of an acoustic short vowel; `h = tabi'i − short` then inflates every long madd.
Listen to the four sites with the replay tool before changing code (5 minutes).

**Recipe (about 3 h, no training): (d) a self-calibrating scale, measured with (b).**

1. *Stop converting to absolute counts.* Per reader keep running medians of log-duration for two
   anchors: tabi'i `t` (non-pausal) and muttasil `M`. Place every other madd on that scale:
   `λ = (log d − log t) / (log M − log t)`. λ ≈ 0 is "as long as your tabi'i", λ ≈ 1 "as long as
   your muttasil". Any bias common to the classes cancels, including the reader's style.
2. *Tariq statistic:* median λ over munfasil sites (not ta'zim, not pre-pausal). λ < 0.3 → qasr
   (Tayyibah only); λ > 0.7 → tawassut (Shatibiyyah-compatible); between → undetermined
   (fuwayq al-qasr exists). Needs ≥ 5 munfasil and ≥ 5 muttasil sites. Replace `munfasil_llr`'s
   fixed Gaussians (2.0 / 4.5 counts) with Gaussians on λ: means 0 and 1, σ 0.3.
3. *Checker rules, all relative:* muttasil with λ < 0.4 (qasr of muttasil is never allowed);
   tabi'i with λ > 0.6; lazim shorter than the muttasil median; taswiyah: a site more than
   0.5 in λ away from its own class median. Show "shorter than your other muttasil madds", not
   a count. If a count must be shown, map λ linearly from 2 to 4.
4. *Measure d acoustically at 10 ms* inside the aligned window instead of spike to spike. The
   fbank is already 4× finer than the model output. For a long-vowel span with neighbouring spikes
   at model frames a and b, search fbank frames `[4a−4, 4b+8]`:
   - `e[t]` = log-sum of mel bins below ≈ 2.5 kHz, smoothed over 3 frames;
   - nucleus `t0` = argmax of `e` in the middle half; template `μ` = mean spectral shape
     (log-mel minus its frame mean) over `t0 ± 2`;
   - grow left and right while `1 − cos(shape[t], μ) < 0.12` and `e[t] > e[t0] − 2.0` nats,
     bridging gaps ≤ 2 frames; `d` = extent × 10 ms; discard if it runs into the window edge.

   A held madd is exactly the case this handles well: long, steady, loud. Short vowels are not
   needed any more. The ghunnah of الٓمٓ's merged mīm no longer leaks into the lazim, because the
   nasal's spectrum fails the template test.
5. Only if step 4 fails validation: **(a)** a frame-level head (linear, on the frozen encoder,
   cross-entropy against Viterbi labels held until the next spike, 30 min of training). Averaged
   over many examples the classifier learns the consistent acoustic boundary and drops the spike
   jitter. 40 ms resolution is enough for madd. **(c)** pitch/formant stability adds nothing that
   the template test does not already use.

**Validation without labelled madd data.**

- *Synthetic ground truth (decisive, 1 h):* inside a measured vowel nucleus, duplicate or delete
  k fbank frames (k = −10 … +40), re-run model, alignment and measurement. Recovered Δd against
  10·k ms must have slope 1.0 ± 0.1 and the alignment must not move elsewhere. This tests the
  whole chain with exact truth.
- *Consistency per reciter (10 reciters):* spread of log d within tabi'i below 0.25; t < M ≤ lazim
  for every reciter; λ of 'arid between 0 and 1.
- *Contrast across reciters:* compute median munfasil λ for every reciter available. The claim to
  test is bimodality (a cluster near 1, a smaller one near 0), not any single label. Husary
  (Mu'allim) is the tawassut anchor. Sudais and Shuraim as qasr readers: I could not verify this
  from a source today, so treat them as a hypothesis the histogram confirms or not.
- `obadx/qdat` (madd munfasil labels) is the only labelled check; one ayah, learners.

Until the synthetic test passes, show neither counts nor a tariq label (as §13 already says).

### 14.2 Drift when the model mishears: push on transitions only

Why tempering failed: flattening emissions erases the evidence for every hypothesis, including
the correct landing of a jump, so the filter cannot re-acquire. The fix is a **likelihood-neutral
transport**: move mass forward at reading speed using the *same emission as staying*. The
competition between places is then decided by untouched emissions.

Changes in `crates/qv-track/src/lib.rs`:

1. **Fit on the top mode only.** In the `cons_peak > 0.5` block loop over `lo..hi = best−30 ..
   best+31` instead of all n, and divide `explain` by the mode's mass. (Also removes a full-chain
   pass per consonant spike.) Reset `self.fit = 1.0` when `best()` moves more than 60 positions in
   one frame, on `onset`, and when the state is `Searching`: a newly won mode starts clean.
2. **Push strength.** New fields `push: f32`, `push_frames: u32`.
   `u = ((0.40 − fit) / 0.25).clamp(0, 1)` if voiced, `silent_frames < 5` and the previous state
   is Locked, Drifting or Tentative; else 0. Smooth: `push += (u − push) * 0.2`.
   `pa = push * a_speed`.
3. **Recurrence.** Keep `q`, `temper`, `w_stay`, `a` exactly as they are. For j in the window
   `best−30 .. best+90` only (elsewhere `pa = 0`), with `stay_prev` = the stay emission of j−1:

   ```
   next[j] = (1−lt) * [ temper(stay_j) * w_stay * (1 − pa) * alpha[j]
                      + temper(m_j) * (adv_in + s2 + s3)
                      + temper(stay_prev) * pa * alpha[j−1] ]
   ```
   The pushed mass pays what it would have paid for staying, so total likelihood of the mode is
   unchanged; only its position moves, by `pa` units per frame on average.
4. **Poor fit also means "maybe the reader moved".** `lt = lt.max(0.01 * push)`, same landing
   distribution. Emissions are intact, so a real traceback wins within a few units; if the model
   is simply mishearing, no landing fits and the push carries the pointer on. This should also
   cut the measured 2.7 s traceback, which today waits on `jump_speech = 2e-4`.
5. **Bookkeeping.** `Drifting` if `q < 0.3 || push > 0.5`. Count `push_frames` while `push > 0.5`;
   above 200 (8 s) → `Searching`, `push = 0`, `fit = 1`. Update `speed` only while `push < 0.2`.
   Silence already sets `a = 0`; `pa` follows because `u = 0`.

With `push = 0` the code path is arithmetically the old one, so acquisition tests must give
identical numbers. New tests on cached posteriors: (i) replace 6 s of a locked stretch with
posteriors from another surah (confident, wrong): pointer advances by speed × 6 s within ±2 words
and re-locks within 1 s; (ii) the same with a traceback hidden inside the garbled stretch;
(iii) traceback and far-relocation latencies before and after.

### 14.3 The remaining 19 h, ranked

| # | Work | Hours | Why here |
|---|---|---|---|
| 1 | §14.2 push + fit-triggered jumps; scripted traceback/drift cases in `eval-track`. Target: traceback ≤ 1.5 s, far ≤ 3 s, wrong jumps still 0. | 2.5 | Drift and traceback are the stated product; both are tracker-only work with a seconds-long loop. |
| 2 | **The user recites into the real extension** for 10 min with repeats. Fix what breaks: level matching, `lead_secs`, letter highlight, scroll. | 1.5 | Every number so far is professional audio from files. This is the acceptance test. |
| 3 | v4 fine-tune, local CPU, background: more reciters (the 30 of `Buraaq/quran-md-ayahs`, more everyayah.com full-band) + loss-filtered tlog subset + VTLP. Evaluate on ≥ 3 unseen reciters, RetaSy held-out, and the recording from #2. | 1 + background | Diversity was the only change that moved unseen-reciter accuracy (8–44 % → 80–83 %). Exact-word 80 % → 90 % is most likely here, and letter precision depends on it. |
| 4 | Madd per §14.1: listen check, λ scale, acoustic extent, synthetic test. Then the tariq readout: munfasil λ plus the variant sites of §4.1. | 3.5 | Tariq differentiation hangs entirely on this; the variant sites alone are too rare to decide. |
| 5 | Error highlights, reliable subset only: wrong haraka and omitted/added word. Calibrate thresholds so professional reciters produce ≤ 1 finding per 5 min, then check RetaSy "incorrect" clips produce more. Madd findings on after #4 passes. Shaddah and makhraj: behind an "experimental" switch. | 2.5 | A checker that cries wolf is worse than none. Shaddah needs the consonant-hold version of §14.1 step 4; makhraj needs a model that is not leaning on memorised text, which is not yet shown. |
| 6 | Replay + feedback: verify on the page; persist per-kind false-positive counts and apply them to thresholds. | 1 | Built; needs only the loop closed. It is also how #5 gets its calibration data. |
| 7 | Colab d=256 run: let it run; fix throughput only if it is one change (pre-shuffled feature shards, bigger batches). Adopt it only if it beats v4 on the unseen-reciter table. | 0.5 | 2× local speed does not justify more engineering before the deadline. |
| 8 | WASM / offscreen document. | — | After the deadline. The native listener already delivers the product on this machine. |

Order of sacrifice if time runs short: 7, then shaddah/makhraj, then the tariq label (keep the
raw λ readout), then 6. Items 1–3 are the pointer and are not to be cut.

What to tell the user plainly at the deadline: pointer accuracy on unseen reciters and on their
own voice (the two numbers that matter); haraka and word findings as "sounded different";
madd and tariq as experimental unless the synthetic test passed; shaddah and makhraj not ready.

## 15. Tariq detection: validated *(18 Nov, night)*

Measure: per-reader relative scale λ = (log d − log t)/(log M − log t) on consonant-to-consonant
syllable intervals (d = munfasil, t = reader's tabi'i median, M = reader's muttasil median;
pre-pausal madds excluded). `qv madd-survey` (50 ayahs per reciter, model v3) over 46 recordings:

- **Bimodal.** Almost every recording sits at λ ≈ 0 (qasr al-munfasil: Sudais, Shuraym, Jibreel,
  Bukhatir, Qatami, Sahl Yassin, Yaser Salamah, Ali Jaber, Mustafa Ismail, Muhsin al-Qasim, Ahmed
  Neana, Ali Hajjaj al-Suesy, Mahmoud al-Banna, al-Juhaynee, Salah al-Budair) or λ ≈ 1 (tawassut:
  Alafasy, Minshawi, Abdul Basit, Ayyoub, Tablawi, Dussary, Hudhaify, …). In between (0.59–0.79):
  Matroud, al-Ajamy, Parhizgar, al-Qahtani, Aziz Alili → reported as `undetermined`.
- **Reproducible across independent recordings** of the same reciter (HF tarteel vs everyayah.com):
  Alafasy 0.97/0.98, Maher 0.91/0.91, Minshawi 0.98/0.98, Abdul Basit 0.98/1.00, Shuraym 0.00/0.00.
  Husary disagrees (0.00 vs 0.97): one HF Husary recording is much slower (tabi'i 23 frames) and is
  probably a different edition; to be checked.
- **Ground truth:** the user listened to Jibreel 2:4–5 and labelled munfasil 2, 2 and muttasil 4, 5
  (`data/labels/madd_user.json`): qasr. Measured λ = −0.09 (survey) / 0.07 (2:1–5 alone). Absolute
  counts remain wrong (muttasil read 8–11), confirming that only reader-relative judgements are safe.
- Live: `Session::tariq()` reports λ and a verdict after ≥ 6 munfasil sites (qasr < 0.3 < undetermined
  < 0.7 < tawassut); the extension shows it as a small badge. Madd findings are reader-relative
  (a tabi'i or muttasil outside 55–180 % of the reader's own median), never absolute counts.
- Caveat: "qasr" means a Tayyibah wajh was heard; "tawassut" is Shatibiyyah-*compatible* (Tayyibah
  readers may also use tawassut). A teacher should still review the variant table of §4.1.

## 16. Benchmarks *(18–19 Nov)*

`qv bench` builds 7 scripted scenarios (follow, restart 2 ayahs back, stop mid-ayah and repeat, skip
ahead, far jump 2→36, 3 s noise over speech, cold start mid-surah) from everyayah.com MP3s of three
held-out reciters (Jibreel, al-Qahtani, Ayman Sowaid) and scores ayah-level pointer accuracy per
40 ms frame, wrong-locked time, relocation latency and ayah-transition lag. `--dump` writes the
scenario audio and truth so other systems are scored on identical input (`qv bench-score`).
"Unambiguous" excludes ayahs whose phonetic text occurs more than once (e.g. الٓمٓ opens six surahs).

tilawa 1.0.0-rc.0 (`spliced-clean@1-int8`, free recitation, via data/compare/tilawa/run.mjs with
onnxruntime-node) was run on the same 21 recordings. Results live in data/bench/*.txt.

- Burn CUDA on Colab T4: two full runs (24.8 M 4/8/4 and 18 M 3/6/3) stayed on the CTC plateau
  (loss ≈ 3.0 after 2,500–3,300 steps) while CPU runs of the same recipe broke out by 500–1,000
  steps. A 16-utterance overfit test does learn on CUDA (3.43 → 1.63 by step 600), so the backend is
  not simply broken; the cause is unresolved. Throughput was only ~2× the local CPU, so local CPU
  training (Flex) is the trusted path.

## 17. Error highlights: calibration *(19 Nov)*

No labelled recordings of word-level mistakes exist for these reciters, so `qv errbench` makes them:
for 40 ayahs × 3 held-out reciters, our own alignment locates the middle word, which is then cut
(omitted), repeated, or replaced with audio from another ayah (substituted). Clean ayahs give the
false-alarm rate (29 min of recitation, 1,197 words).

| Signal (`qv-track::check`) | Threshold | Recall | False alarms / 5 min |
|---|---|---|---|
| Omitted word: skip gain (alignment without the word fits better) | > 12 | omitted 93% | 0.5 |
| Substituted word: word score (mean best log-posterior of its phones) | < −5 | substituted 62%, omitted 90% | 0.5 |
| Repeated word: repeat gain | > 12 | 48% | 2.2 — **experimental** |
| Wrong haraka (vowel posterior ratio) | — | no labelled data — **experimental** | — |

Real learners (RetaSy, held-out speakers, 32 clips annotated with mistakes vs 23 correct): AUC 0.72
for the clip-level word score / skip gain. The annotation covers any mistake (often tajweed), so this
is a lower bound for word errors.

Live use differs from per-ayah clips: stretches are cut at pauses and their edges are approximate.
Fixes found on clean audio: judge only interior words (2-word edges), start the stretch at the end of
the preceding pause, bound it by the filter's best word (not the displayed one with lead/anticipation),
require double the skip gain for words of ≤ 2 phones (idgham-merged), and split unbroken recitation
into ≤ 30 s / 30-word pieces (edit-gain cost). Defaults show omitted + substituted words only;
`qv listen --experimental` adds repeated words, wrong haraka and madd consistency. Reader feedback
(`data/feedback/prior.json`) scales each kind's threshold from 0.85× to 2×.

## 18. Final review *(Fable, 19 Nov)*

### 18.1 The الٓمٓ ambiguity: show the candidates, rank them with a context prior

Recommendation: **do both, but never call it `Locked`.** Audio that fits several places equally is
not evidence for any one of them; defaulting to 2:1 as tilawa does scores well on a benchmark that
happens to start in al-Baqarah and is wrong for a reader starting Al 'Imran.

- **Bug to fix first:** 7–10 s of `Searching` is wrong. The mass is split six ways, so c < 0.35,
  but the tracker knows exactly what is being recited. Compute confidence over the *equivalence
  class*: sum the mass of the top modes whose last ~12 chain units are identical. If that sum is
  ≥ 0.6, the state is `Tentative` with `candidates: [loc, …]`, not `Searching`.
- **Display:** dim highlight on the best-prior candidate plus a chip "also 3:1, 29:1, 30:1, 31:1,
  32:1"; a click selects one (seed). All modes stay alive, so the first distinguishing word
  (ذَٰلِكَ ٱلْكِتَـٰبُ vs ٱللَّهُ لَآ إِلَـٰهَ) resolves it with no relocation delay.
- **Prior among tied candidates, in this order:** (1) the visible page; (2) continuity: the place
  that follows the last locked position in this session; (3) the reader's own history (per-surah
  counts of past locked time, stored locally); (4) only then a static default, mushaf order.
  "Most recited surah" in general and juz-of-the-day are guesses about other people; (1)–(3) are
  facts about this reader. Do not add them.
- **Reporting:** keep both columns. A tentative highlight on the right candidate counts in
  "ayah-correct incl. tentative"; "wrong-locked" must stay locked-only. The same rule covers every
  repeated ayah, not just the six openings.

### 18.2 Live checker under noise

Noise over speech corrupts *runs* of words; a mistake is an isolated anomaly in clean context. Gate
on that first, then on the signal itself. A finding on word w is emitted only if all hold:

1. **Clean context.** The 3 words before and the 3 after w (within the stretch) each have word
   score > −2, and no other finding lies within 10 s. If two or more adjacent words fail, emit
   nothing, or one grey `unclear` span that is never counted as a mistake.
2. **Tracker agreed.** `push < 0.3` and `q > 0.7` for every frame from 0.5 s before w to 0.5 s
   after it. The fit signal already detects "confident but unexplained".
3. **SNR.** Mean speech-band log-mel energy of w's frames minus the 10th-percentile frame energy of
   the last 10 s ≥ 2.8 nats (≈ 12 dB).
4. **Flatness.** Spectral flatness (mean log-mel minus log of mean mel power, over bins) of w's
   frames within 0.15 of the reader's running median for voiced frames. Broadband noise raises it.

Validate with errbench remixed at 20, 10, 5, 0 dB SNR (babble and stationary): report recall and
false alarms per 5 min at each level. The requirement is that false alarms do not rise as SNR
falls; recall may fall to zero. Thresholds 2.8 and 0.15 are starting values, not measurements.

### 18.3 Choosing the v4 checkpoint

Every recording used so far has also been used to tune something (tracker priors on Abdal and the
Jibreel scenarios, checker thresholds on the bench reciters). None is a test set any more.

- **Before anything else, confirm that Abdallah Abdal is not among the 32 zaibihassan reciters
  added in v4**, nor Jibreel, al-Qahtani or Ayman Sowaid under another spelling or channel. If any
  is, the corresponding v4 numbers are training-set numbers.
- **Selection metric: streaming PER at 320 ms on dev reciters** (HF validation + Abdal). It is a
  model-only quantity, has low variance, and does not interact with tracker settings. Evaluate
  every 2k steps; take the last checkpoint unless an earlier one is better by > 0.3 points
  absolute on a 3-checkpoint moving average. Do not select on the bench or on pointer accuracy.
- **Freeze tracker and checker parameters** before looking at v4 on anything but PER.
- **Fresh test, run once:** three reciters never loaded by any script so far (from
  `Buraaq/quran-md-ayahs`, checked against all training lists), fixed scenario seed, v3, v4 and
  tilawa on identical audio. Plus the user's own recording. No changes after seeing the result.
- **Report:** dev and test in separate tables, labelled; per-recording paired differences with a
  bootstrap interval over recordings (frames are not independent: 21 recordings is n = 21, not
  n = 40,000 frames); the with-prior and without-prior numbers; the model step actually used.

### 18.4 Claims I would not rely on as stated

| Claim | Problem |
|---|---|
| "92.4 % vs 91.4 % on unambiguous ayahs" (and 5.3 vs 6.2 % wrong-locked) | One point on 21 recordings from 3 reciters, with our own scenario and metric definitions, after tuning on the Jibreel scenarios. This is "comparable", not "better". The lag (0.36 vs 0.70 s) and missed far jumps (0 vs 3) are large enough to state. |
| tilawa comparison in general | int8 model through our harness in "free recitation" mode; their intended settings and any prior they expect are not confirmed. Say which mode and version in every table (done) and offer the dump so it can be re-run. |
| README: bench "v3, step 3k", pointer table "v3 step 1000" | Two different checkpoints under one name. State one, or both in both tables. |
| "0 wrong jumps", 80–83 % exact | 31 minutes of one reciter, the one the tracker was tuned on. Exact-word 80 % also means the pointer is on a neighbouring word a fifth of the time: the letter-level highlight is not yet meaningful and should not be claimed. |
| Omitted 93 % / substituted 62 % at 0.5 FA per 5 min | Thresholds were chosen and scored on the same synthetic set; edits were placed by our own alignment; a splice from another ayah has a discontinuity a real slip does not. **The live figure, 1.57 findings per 5 min on clean recitation (≈ 0.8 on truly clean), is the honest false-alarm rate**, about 2–3× the bench figure. |
| Learner AUC 0.72 | 55 clips; the interval is roughly ± 0.13. It shows a signal exists, not a usable detector. |
| Tariq "validated" | Ground truth is one reciter and four madds labelled by ear. Bimodality is real support, but values of exactly 0.00 / 1.00 suggest clamping, which would manufacture two clusters: plot unclamped λ. The qasr list includes reciters (al-Banna, Mustafa Ismail) I would expect a teacher to question, and Husary flips between recordings (0.00 vs 0.97) for a reason not yet found; until that is explained, "consistent across recordings" is 5 of 6. λ still uses consonant-to-consonant intervals, not the acoustic extent of §14.1, and was measured on reciters the model trained on. Keep the badge labelled experimental and show λ. |
| Push transport "improved the mismatch case" | 7.8 → 19.1 % exact on one surah with an old checkpoint. It no longer harms v3; that is the supportable claim. |
| Burn CUDA "abandoned" | Fine as a decision, but the cause is unknown, so "CPU is the trusted path" should read "the only path that has worked". An unexplained backend difference can also affect CUDA inference later. |
| Haraka, shaddah, makhraj, repeated word, madd consistency | Uncalibrated or unreliable. Correctly behind `--experimental`; keep them out of any description of what the tool does. |

What can be said plainly: on professional reciters outside the training data the pointer follows
within one word about 97–99 % of the time and relocates after restarts and far jumps; it is about
level with tilawa on ayah accuracy and clearly faster at transitions; omitted-word detection works
on clean audio at roughly one false flag per 3–6 minutes; everything else is experimental; and
nothing has yet been measured on a learner's or the user's live voice, which is the number that
matters most.

### 17.1 Live-pipeline checker numbers *(19 Nov, v3 step 5000)*

Synthetic mistakes replayed through `qv listen` with the preceding ayah as context
(`scripts/live_recall.sh`, 105 omitted / 102 substituted / 105 clean ayahs from 3 held-out
reciters) and the 21 clean bench recordings (`scripts/live_fa.sh`, 31.8 min):

| Setting | Omitted recall | Substituted recall | Clean false alarms / 5 min |
|---|---|---|---|
| **2-word stretch edges (default)** | 41.9% | 9.8% | **0.79** (≈ 0.4 on truly clean scenarios) |
| 1-word edges | 46.7% | 13.7% | 4.09 |

Offline per-ayah scoring of the same signals reaches 96% / 62%; the live gates (stretch edges, noise
gate, agreement, both-signals rule for omissions) trade most of that for a false-alarm rate under
tilawa's ≤ 1 / 5 min bar. In hifz a checker that cries wolf is worse than one that misses some, so
the default stays conservative. Better word-boundary alignment (so edges can shrink) is the lever.

## 19. Final results *(19 Nov, morning)*

- **v4 selection** (§18.3 protocol, dev PER only): 3k 13.01, 4k 11.32, 5k 11.70, 6k 10.86, 7k 10.60,
  8k 10.28, 9k 10.16, 10k 10.32, 11k 9.79, 12k **9.60**. Training was killed at 12.3k by earlyoom
  (a parallel build exhausted RAM); 12k is last and best → `runs/v4-final`.
- **Fresh test, run once** (README table): tilawa 96.8% exact word, v3 95.4%, v4 94.2%. The v3–tilawa
  gap is significant (CI excludes 0); v4–v3 is not.
- **Why lower PER pointed worse.** Posterior dumps (`QV_DUMP_POST=a,b`) show v4 is more blank-dominant
  at word onsets (e.g. Abdal 78:5 at 25.1 s: v3 `a` 0.66 / `w` 0.34, v4 ≤ 0.03). The tracker needs onset
  evidence to advance, so v4 lingers: "behind" 7.1% of frames on Abdal vs v3's 2.9%; p90 lag up to 1.36 s.
  A display lead does not help (it is not a constant delay: `QV_SHOW_BEHIND` lists stalls at word 1→2
  and ayah starts).
- **Tempering** (dev, Abdal, word-weighted exact): v4 κ 0.40/0.35/0.30 → 91.7/91.8/90.9; v3 κ
  1.0/0.6/0.45/0.35 → 92.5/93.2/93.2/92.3. Scenario bench for v3: κ 1.0 92.9% ayah-correct / 4.8% wrong-
  locked / 0.41 s transition lag; κ 0.6 91.4 / 5.3 / 0.50; κ 0.45 89.7 / 5.4 / 0.55 with one missed
  relocation. Softer posteriors let a wrong mode win after jumps. Default stays κ = 1.
- **Next** (not started): onset-timing objective. A CTC delay penalty or one epoch of alignment-supervised
  fine-tuning using Quranic-Recitation-Data word times; judge by dev word-level exact *and* the
  scenario bench, never by PER alone.

## 20. Tracker fixes from the error breakdown *(19 Nov, late morning)*

Error breakdown on dev (QV_DUMP_FRAMES, % of frames): ours behind 2.9 (tilawa 0.2), ahead 3.4 (2.2),
>5 words off 1.0 (0.6). Fable traced the stalls in the code; tested one by one on dev word level and
then the scenario bench:

| change | dev exact | bench ayah-correct / wrong-locked / lag |
|---|---|---|
| baseline | 92.5 | 92.6 / 5.1 / 0.50 s |
| strict anticipation (paused word only, 150-frame window) | 94.0 | — |
| free optional-unit skips (+ 3-unit skip) | 93.1 | — |
| both (**on**) | 95.1 | 92.7 / 4.9 / 0.48 |
| + basmala exit split 50/50 to 1:2 and all surah starts (**on**) | 95.4 | 92.7 / 4.9 / 0.48 |
| + twin-unit credit 0.4 (off) | 95.3 | 92.3 / 5.1 / 0.54 |
| blank landing for jumps (off) | 92.5 | 91.5 / 4.8 / 0.50 |

Remaining dev wrong jumps are all cold starts after the basmala, where tilawa is also wrong for a
similar time. On test sets the residual gap is mostly brief wrong jumps (12–13 vs 3–4 per ~1–1.7 h)
and per-recording outliers (test 3: Ellhidan 89 at 85.4%). Old behaviour: QV_X_OLD_ANTICIPATE,
QV_X_OLD_OPT, QV_X_OLD_BASMALA; experiments: QV_X_TWIN=λ, QV_X_LAND.

### 20.1 First live test, and a microphone bug *(19 Nov, midday)*

The first live session never locked: the microphone callback resampled each ~10 ms chunk
48→16 kHz on its own, so the windowed-sinc filter tapered both edges of every chunk (≈100 Hz
amplitude chopping) and dropped fractional samples. File input is resampled whole, so no benchmark
saw it. `qv_audio::resample::Stream16k` keeps the filter state across chunks (test: identical to a
whole-signal resample for odd chunk sizes). Second session, user reciting al-Mulk from the basmala:
Searching through the basmala, Locked on 67:1 at word 7 (≈1.6 s after the first Mulk words), then
followed 67:1–6 word by word, including two returns to the start of 67:5 (back-jumps at 88.6 s and
92.8 s), Paused/Drifting on stops, latency 0.11–0.14 s. Two "omitted" findings at 67:3:12–13 to be
confirmed by the user.

## 21. Ordinary voices *(19 Nov, afternoon)*

### 21.1 v5: matching training to streaming

v3 trained on half full-context and half random-chunk batches, but always runs at chunk 8 / left 8.
Fine-tuning from v3 on streaming masks only, at exactly chunk 8 / left 8 (plain CTC, 3000 steps,
lr 1.5e-4, weights averaged over checkpoints 1500–3000) gives v5: dev PER 14.29 → 11.64%, Abdal
pooled exact 94.99 → 96.11% (behind 1.87 → 1.18, ahead 2.04 → 1.70), scenario bench 92.7/4.9/0.48 s →
92.1/4.8/0.38 s. Stream-only runs spread 95.0–96.1 exact and v5 is the best of them on the same dev
set, so expect +0.5–1.0 rather than +1.1. Every onset-timing objective failed: an unbounded CTC delay
penalty collapses at λ ≥ 0.02 (everything emitted at the start) and is neutral at 0.005; bounded
(window 3) moves spikes 0.5 frame earlier but adds "ahead"; a non-blank bonus (less peaky CTC) costs
wrong jumps. "Behind" is a few long stalls where the model deletes units (ʾi/ʾa + ghunnah words: إِنَّ,
إِن, أَن), i.e. recognition, not spike lateness. Simulated 80 ms display delay helps both models
(+0.3–0.4 exact).

### 21.2 Look-alike ayat do not cause the wrong locks

Wrong-locked frames classified against juz-timeline's similar-ayah families (shared phrases of 3+
words and close variants): 0.00% look-alike on the scenario bench for v3, v5 and tilawa, and on the
amateur bench below. Wrong locks are the previous or next ayah (transition lag) or stale/far positions
after jumps. A look-alike landing prior would therefore fix nothing measurable; the family data is
still the right input for detecting a reader who slides from one ayah into its twin (checker work).

### 21.3 Amateur data and benchmark

`deepdml/tlog-clean-sf16k` (ungated mirror of Tarteel's tlog "clean": user recordings on phones,
392,927 clips, 55 GB in ~80 parquet shards). Shards are sorted by surah; clip names are
`<surah>_<ayah>_<id>.flac`, which gives the verse directly; there are no speaker ids. Five shards so far
(user OK'd, "more later"): 00004/00020/00036/00052 → `data/feats-tlog` (19,734 utterances via `qv prep
--text-col label --reciter-col path`), 00068 (surahs 81–83, not in the training shards) held out.

`qv bench-amateur` strings the held-out shard into 19 readings of four consecutive ayahs, one clip
per ayah from different users (deterministic choice), each clip trimmed to its speech (20 ms frames
within 30 dB of the loud frames, +100 ms) and scaled to a common level, 0.4 s apart, starting every
two ayahs. It is scored like `qv bench`. Untrimmed clips charged both systems for the users' own
leading silence; trimming fixed that. Results with the extension's page prior (tilawa has none):

| | ayah-correct | wrong-locked | relocation median | missed |
|---|---|---|---|---|
| v3 | 44.0 | 31.2 | 2.2 s | 4/19 |
| v5 | 43.8 | 29.6 | 2.2 s | 4 |
| v5, no page prior | 38.9 | 27.7 | 3.0 s | 4 |
| tilawa | 37.2 | 39.6 | 3.0 s | 5 |

v5's wrong time is 17.9% adjacent ayah (transitions ≈ 1.15 s late on 2–4 s ayahs) and 11.7% far off
(e.g. 81:8 shown as 5:110). Concatenating different users changes the voice at every ayah, which a
real reader does not do, so the bench is harder than one reader would be; how much of the failure that
explains is untested. Tilawa fails as badly, so it is not specific to our model. The user's own saved
sessions (§21.5) are the check.

**Tracker page prior** (`QV_X_VIS=s`: while Searching, share `s` of the jump mass lands on the visible
page): amateur s = 0.5 → 45.9 / 33.0 / missed 4, s = 0.8 → 46.2 / 33.8 / missed 3 (vs 43.8 / 29.6 / 4);
the extra wrong-locked time is all the neighbouring ayah (adjacent 17.9 → 21.6%, far 11.7 → 12.1%).
On the scenario bench with the right page open (v5): ayah-correct 93.9 → 94.4%, wrong-locked 4.6 →
5.0%, relocation median 5.1 → **1.5 s**, relocated within 5 s 48 → **94%**. With the page 300 ayahs
away (`QV_BENCH_VIS_OFFSET=300`, a reader reciting from memory elsewhere) nothing changes (92.1 / 4.8 /
6.6 s either way), and Abdal word level is identical (96.49% exact, 3 jumps). **On by default at 0.8**
(`QV_X_VIS=0` turns it off); in the browser engine Jibreel's cold start on al-Kahf now locks at ≈ 4 s
instead of ≈ 6 s. It does not make the model hear amateurs better (v6, §21.4).

Single clips (`--single --count 120`: one user each, cold start, no voice changes; before the prior
was turned on): v3 32.9% ayah-correct / 10.9% wrong-locked / 58 of 120 never found, v5 32.1 / 13.5 /
59, v5 without page prior 22.4 / 13.5 / 66, tilawa 24.9 / 14.4 / 64. Short juz-30 clips (2–5 s) are
often over before any system commits, so this is the strictest of the amateur measures.

### 21.4 v6 plan

From v5 with the same streaming recipe, mixing professional data with loss-filtered tlog (§7.2 filter
with v5) and feature-domain channel augmentation on professional batches: additive noise (SNR 5–30
dB), reverb envelope, gain ±10 dB, smooth random EQ (±6 dB), random band-limit 3.4–7 kHz. Judged on
the amateur bench (target well above 44%), with Abdal pooled exact and the scenario bench as guards
(within noise of v5). The final candidate is scored once on test3 against v3.

### 21.5 Save audio

The extension keeps the last two minutes the engine heard (16 kHz) and writes them as a WAV on
**Save audio** (Alt+Shift+S). Replaying it with `qv listen --file` or the bench tools reproduces a live
failure exactly, and the user's own recordings become the real-voice dev set the project lacks.

### 21.6 Sliding into a look-alike ayah

The juz-timeline project groups ayat by shared phrases (3+ words in 2–12 places) for revision. The
same idea, built here from the chain itself so it matches on sound rather than spelling and needs no
data from that project: `Chain::slide_edges` hashes each word's required units (pause tails and
hamzat al-wasl vary with context), indexes 3-word runs, extends each pair of occurrences to its full
shared length, and keeps runs of 10+ units found in 2–12 places. Each pair gives an edge from the run's
last word in one place to the word after the run in the other: 25,480 edges.

Tracker: (1) **slide flow** — a share (0.3) of the advance flow leaving a run's last word continues
with the twins' next words instead, split across the twins, so a reader who slides is followed without
a global search; (2) **flag** — a displayed jump from within 4 words of a run's end into the first 8
words of a twin's continuation is reported as `slid: [from, to]` once the pointer has stayed Locked
there for 1 s and moved past the first word, and only if the reader was established in A (the last
displayed Locked word outside any shared run is in A or up to two ayahs before it, at most two words
past the run). Without that last rule, 3 of 30 correct readings were flagged: a cold start on an
opening shared by two ayahs (2:231/2:232, 59:22/59:23, al-Qamar's كَذَّبَتۡ openings) shows the twin
first and then corrects itself, which looks like a slide. The extension shows the flag as a notice
("Continued as 54:31: the wording up to here is shared with 54:19").

`qv bench-slides` (held-out Jibreel, 30 edges spread over the Quran, A and B more than two ayahs
apart): the ayah before A, then A up to the end of the shared run, then B from the twin's next word,
cut at word boundaries from forced alignment; each case is also read correctly (the ayah before A, A,
A's next ayah) to count false flags.

| | followed into B | median time | flagged | false flags (correct readings) |
|---|---|---|---|---|
| flag only | 73% | 2.6 s | 40% | 0/30 |
| flow 0.3 + flag (**on**) | 80% | 1.5 s | 60% | 0/30 |

Guards with the flow on: scenario bench 92.1 / 4.5 (vs 92.1 / 4.8), amateur 46.1 / 33.7 / 3 missed
(vs 46.2 / 33.8 / 3), Abdal pooled exact 96.41 with 3 wrong jumps either way. In the browser engine the
stitched 54:19 → 54:31 slide is followed and the notice appears ≈ 1 s later. Unflagged slides are
mostly cases where everything the reader said before the run is itself shared (al-Fatiha after the
basmala), so nothing established A, or where the pointer reached B only after a search.

### 21.7 First recordings of the user's own voice *(19 Nov, evening)*

Three live sessions on Madani page 39 (2:238–2:240), saved with Save audio. A bug made the buffer
span sessions (fixed: it restarts when the engine changes, and the file name carries the engine), so
they were split into data/user/sessions: s1 Quran Voice with ta'awwudh (62 s), s2 Tilawa (39 s), s3
Quran Voice (36 s). Replayed offline with the page prior (`QV_PAGE=2:236-2:247 qv follow`):

| | s1 (ta'awwudh) | s2 | s3 |
|---|---|---|---|
| tilawa: locks 2:238 at | 8.7 s (reads the ta'awwudh as 16:98's end) | 13.0 s | 5.9 s |
| v5 | 39 s (2:239) | 15.0 s | 7.8 s |
| v6b-avg (tlog fine-tune) | never | ≈ 19 s, then lost | 8.8 s, then stuck on 2:239:1 |

Once locked, v5 advances in bursts (2:239 words 1, 5, 6, 8, 15) where tilawa walks every word. On this
voice the model mostly emits blank: the top non-blank posterior stays at 0.00–0.03 for whole seconds of
speech, and greedy output confuses consonants (حَافِظُوا → "q i D U", لِلَّهِ → "f A H i"). The channel
is ordinary: ≈ 14 dB below studio level (level matching compensates), slightly darker above 4 kHz, SNR
≈ 20 dB; s1 is 6 dB quieter than s3. The acoustic model is the limit, not the tracker.

Changes from this session: the **isti'adha** is now a segment of the chain (surah 0, built from 2:67's
أَعُوذُ and 16:98's بِٱللَّهِ مِنَ ٱلشَّيۡطَٰنِ ٱلرَّجِيمِ; ≈ 1% of the cold-start prior; its end
leads 35% to the basmala and 65% to the ayah starts of the open page, or to every surah start without a
page; nothing flows into it from 114:6; excluded from look-alike runs and from the checker). s1 now reads
the ta'awwudh as the isti'adha instead of scattering, but 2:238 still does not lock there: that part is
acoustic. Guards unchanged (scenario bench 92.1 / 4.5, amateur 45.9 / 33.6 / 3 missed, Abdal 96.41 / 3).
The extension's pointer is now a **GPS-style dot in an accuracy disc** (radius from state, confidence and
time without evidence; pace measured over the last 4 s of Locked evidence; glides with a 0.32–0.5 s time
constant; cross-fades on new lines, going back and far jumps); the word and letter highlight is gone.

## 22. The extension's page side in Rust *(19 Nov, evening)*

The user asked for "as much Rust as possible", so that no JavaScript error goes unhandled or silent.
`crates/qv-ext` is the quran.com content script, compiled to WASM (≈ 0.5 MB) and loaded by a five-line
`content.js` (dynamic import of the wasm-bindgen module; the engine folders are `web_accessible_resources`,
which content-script imports need). It holds the Listen bar and microphone (web-sys AudioContext at 16 kHz,
created inside the click so it counts as a user gesture; ScriptProcessor 2048), Save audio (WAV built in
Rust), the pointer and range, the settings panel, the checker's marks and replay popup, the visible-word
observer and auto-scroll. Browser calls web-sys lacks (extension port and storage, CSS highlights) are
`catch` bindings, so they return `Result`s; `dom::report` logs every failure and turns the Listen button
red with the message as its tooltip; a panic hook does the same. Content scripts share one global scope:
the first JS port lost the pointer to a `draw()` from listen.js that silently replaced ring.js's — one
more reason for one module with its own namespace.

`motion.rs` is pure and unit-tested on the host: curves (smooth exponential, critically damped spring,
linear, ease out, ease in-out) all go 0 → 1 monotonically; the follower runs on at the reader's pace
(measured over the last 4 s of Locked evidence) but never more than `max_ahead` past it, waits `wait`
seconds when the evidence is behind before easing back, and fades over (respawn) when going back more
than `fade_back` or forward more than `far_jump`. The range's width is the tracker's uncertainty (Locked
0.45–1.25 words by confidence, Tentative 1.6, Drifting growing to 4) times `spread`, clipped to the line.
Settings are clamped on load (`settings.rs`, tested), so a corrupt stored value cannot reach the page.
Still JavaScript: the MV3 service worker (port routing, 66 lines), the offscreen loader (77 lines), the
wasm-bindgen glue, and the optional Tilawa engine (third-party JS + ONNX Runtime).
`scripts/e2e/` drives the unpacked extension in headless Vivaldi with a WAV as the microphone and lists
every console error and uncaught exception.

## 23. Adapting to the user's voice *(19 Nov, night)*

With no new recordings, the three page-39 sessions were cut at pauses into 2:238 (training) and 2:239
(test, text never trained on), with tilawa's word timeline as the boundary guide
(`data/user/segments.json`). Streaming PER of v5 on the user: 53.1% (2:238), 51.7% (2:239), against
≈ 12–14% on professional reciters. Fine-tuning from v5 (streaming 8/8, level-matched, lr 1e-4), PER on
the unseen 2:239:

| training data | step 25 | 50 | 100 | 150 | 250 |
|---|---|---|---|---|---|
| user 2:238 ×3 only (u1) | 48.3 | 47.9 | 49.0 | 50.2 | — |
| user 2:238 ×3, oversampled ×30, + RetaSy-good learners (u2) | — | **41.8** | 43.7 | 45.2 | 47.5 |
| RetaSy-good learners only (u3, ablation) | 49.0 | 49.4 | 50.2 | 49.8 | — |

The gain is the user's own voice (u3 shows learner data alone does nothing); mixing other speakers
keeps it from memorising the one training ayah. u2 at step 50 (`runs/personal`) on the sessions:

| replay (page prior on) | v5 locks | personal locks | tilawa locks | 2:239 words shown, v5 → personal |
|---|---|---|---|---|
| s1 (ta'awwudh) | 39.4 s | 7.5 s | 8.7 s | 9 → 14 of 15 |
| s2 | 15.0 s | 11.9 s | 13.0 s | 12 → 14 |
| s3 | 7.8 s | 5.0 s | 5.9 s | 9 → 14 |

(Lock times include 2:238, which is training audio; the 2:239 column is clean.) Other voices are
unaffected: Abdal 96.32% exact (v5 96.41), scenario bench 91.8 / 4.4 (92.1 / 4.5), amateur 45.9 / 34.2 /
2 missed (45.9 / 33.6 / 3). The extension now builds with `runs/personal` when it exists. Next: 10–15
minutes of the user on other pages for a real enrollment set (more text, a clean held-out page).

The rest of the extension's routing is Rust too: the service worker (`qv-ext` `Background`: page and
engine ports, offscreen document, native WebSocket with reconnect) and the offscreen host (`qv-web`
`Offscreen`: loads Quran Voice by fetch, Tilawa through a one-line `import()` the loader passes in, feeds
audio, posts pointers and error statuses). Hand-written JavaScript is three loaders, 22 lines. The
service worker keeps a JS shim because MV3 needs `onConnect` registered synchronously, before WebAssembly
can load.

`qv enroll <wav>...` automates this with no hand labels: the labeling model (runs/personal, else v5)
and the tracker follow each recording; a forward-moving stretch through consecutive ayahs, with most of
each ayah's words shown (one of its first three and one of its last three), gives the text read; the
Viterbi aligner places that text on the audio and each ayah is cut at its aligned units, trimmed of
silence. About a tenth of the distinct ayahs (at least one of two) are held out with all their readings;
the base is fine-tuned on the rest (oversampled to about a quarter of the batch next to RetaSy-good
learners, lr 1e-4, streaming 8/8, level-matched), checkpoints are scored on the held-out ayahs, and the
best is installed only if it beats both the base by a point and the current personal model. On the three
page-39 sessions it found 2:238 twice and 2:239 three times (cuts within ≈ 0.3 s of tilawa's word times;
the first hand cuts of 2:239 had run 3–4 s long), held out 2:239, and reached 54.4 → 46.0% held-out PER
at step 50 (hand-cut, three readings: 51.7 → 41.8%).

## 24. Pointer first: Fable's review and cross-passage enrollment *(19 Nov, night)*

**Review** (Fable, measured on data/ref.json and the user's al-Hadid recordings): keep the 35 units and
split pointer from checker. Coarser targets buy almost nothing: windows starting at word starts are
unique at 2 / 3 / 5 s for 47 / 68 / 88% (units), 41 / 66 / 88% (10 broad classes), 34 / 64 / 88%
(consonant skeleton), because the ambiguity is genuinely repeated text; and the user's errors cross
classes (l→f, H→q). Summing v5's posteriors into classes did not locate the user better (page top-1 on
36 cold 6 s windows: units 36%, classes 6–22%; margins ≈ −0.02 nats/frame against +0.63 on studio audio):
on this voice v5 emits 3.4–3.6 greedy units/s at 0.55–0.61 confidence (studio: 5.96 at 0.92). The gap
is acoustic, and tilawa's edge is a teacher and capacity, not private data: its code is MIT and its
weights CC BY 4.0 (NOTICE.md: public tlog + QUA, distilled from muaalem v3.2, LibriSpeech init; ≈ 65 M
parameters at 68 MB int8 against our 10.6 M). Ranked: (1) cross-passage enrollment, (2) tilawa's
posteriors under our tracker (front-end or distillation teacher), (3) v7a, then personalise from it.
The checker comes later, as a separate offline model on spans the pointer has aligned.

**Cross-passage enrollment.** Training: page 39 (2:238 and 2:239, three readings each, cut by `qv enroll`
seeded with the start word) and al-Hadid 57:1–4 from recording 4 — which our models could not follow even
seeded, so those four ayahs were cut at tilawa's timeline (teacher labels). Test: 57:16–18 from recording
5, never trained on, cut at tilawa's timeline.

| model | 57:16–18 PER | replay of recording 5: first lock, words shown 57:15/16/17/18 |
|---|---|---|
| v5 | 60.3% | 22.2 s, 0/8/1/1 (and 11:119) |
| page-39 personal | 56.7% | 14.8 s, 1/12/5/9 |
| **page 39 + 57:1–4, step 150** | **46.1%** | **4.1 s, 8/16/12/11** (one stray word on 49:8) |
| tilawa | — | 5.0 s, 13/28/12/12 |

Guards: scenario bench 92.6 / 4.5 (v5 92.1 / 4.5); Abdal 95.17% exact (v5 96.41, below the 95.9 bar):
the model leans toward the user's voice. Installed as `runs/personal` (the extension's model); the page-39
model is kept as `runs/personal-p39`. Labels for pages our model cannot yet follow come from tilawa
(permitted with attribution); seeded tracking labels the pages it can.

**Kaggle**: jobs pushed by the API and the web session alike run with no GPU and no internet (probe:
`nvidia-smi` absent, torch `cuda False`, HTTP 000); the accelerator menu shows GPU T4 ×2 ticked but
disabled — the account needs phone verification (rate-limited on the first attempt). Run B (18 Nov)
failed for the same reason (`Could not resolve host: sh.rustup.rs`), not on Burn CUDA. `scripts/kaggle/
run-c.sh` (v5 fine-tune on 16 everyayah + 28 tlog shards fetched in the job, strict filter, guard at
step 1000) and `push.sh <user> c` are ready; the CUDA build of the current code compiles.

**v7a stopped at its gate** (step 3000, 21:05): tlog-dev PER 63.7% against the 45% bar (v5 ≈ 65%), RetaSy
hash5 68.0%, professional dev 23.6%; on the page-39 sessions it locked at 28.4 / 14.0 / 6.3 s. Three times
the tlog data with room augmentation, on the same 10.6 M model, does not move amateur voices: the gap is
capacity and teacher, as the review said.

**Teacher labels in `qv enroll`.** A recording's ayahs now come from two followers: our model and
tracker (seeded at the sidecar's start word), and Tilawa's timeline when `<name>.tilawa.json` sits beside
the WAV (`bun scripts/tilawa-timeline.mjs <wav>...`, which reproduces the earlier timelines exactly).
Tilawa's readings are added where they do not overlap ours; its locked and ambiguous events count as
shown. Cut placement changed for both: the display trails the voice, so a run starts after the nearest
pause (10+ frames within the VAD margin of the recording's floor) before its first ayah was shown and ends
at the first pause after its last word was shown, keeping 0.32 s of each pause (a held display had run the
end on through silence: s1's first 2:239 was cut 13.8–38.4 s, 8 s of silence and the start of a repeat
included; now 14.9–29.7 s, matching Tilawa's word times and the waveform). An ayah the reader went back
into mid-way (the next stretch starts inside it, past its first three words, within 3 s) is dropped:
a follower running ahead during the repeat made s1's second 2:239 look whole. Starting the ayah over keeps
the reading before. Readings overlapping by more than 0.3 s are dropped. Labelling the four training
recordings with the page-39 model (which cannot follow al-Hadid): ours finds 2:238 ×3 and 2:239 ×3, Tilawa
adds 57:3–4 (its 57:1–2 stretch breaks where it slides from 57:2's "as-samāwāti wal-arḍ" to the same words
in 57:1, a mutashabih between neighbours). `--label-only` stops after cutting. The README of an installed
model credits Tilawa when it labelled any reading (CC BY 4.0).

## 25. The browser engine was not band-limited; one engine for every front end *(19 Nov, night)*

Training audio is low-passed at 5.9 kHz (`qv_audio::resample::to_16k`; the HF everyayah audio stops there),
and so are offline replays and `qv listen` (`Stream16k`). The browser engine (qv-web) fed the page's 16 kHz
capture straight into the 20–8000 Hz filterbank, so its top mel bins carried energy the model never saw:
every live extension session ran a handicapped model, and the replays reported for the user's recordings
were better than what the extension showed. The same personal model, fed recordings in browser-sized
chunks (`cargo run --release -p qv-engine --example replay -- runs/personal data/ref.json <wav> [--raw]`):

| recording | band-limited: words shown locked | raw 16 kHz (the old browser path) |
|---|---|---|
| r5 (unseen 57:15–18) | 4 / 15 / 11 / 12 | 2 / 10 / 11 / 10 |
| r4 (57:2–4) | 8 / 7 / 17 | 3 / 6 / 15, and a false lock on 30:8 |
| s3 (page 39) | 7 / 15 | 7 / 15 |

The streaming engine is now its own crate, `qv-engine` (model, filterbank, resampler, tracker): input at
any rate is band-limited and resampled inside, and its buffers no longer grow without bound (the old one
kept every sample and filterbank row, ~350 MB an hour). qv-web is a thin `wasm_bindgen` wrapper around it.
The pointer's motion and its range and motion settings moved from qv-ext to `qv-motion` (pure Rust).
Pointer messages now carry `word`, the word's index in the whole Quran.

**quran-eg** (branch `voice-pointer` in ~/Code/rust/quran-eg-voice) has the pointer natively: Listen in its
header joins a running `qv listen` or starts the installed one (`scripts/install-listener.sh` →
~/.local/share/quran-voice) and follows it over the WebSocket; the dot (quran-eg's own reading pointer,
quran-dx's look), the accuracy range and the motion (the same follower) are drawn over the mushaf words the
reader paints, the view scrolls along, and the words on screen go back to the listener as the page prior.
The engine runs in its own process, so quran-eg keeps its memory budget and builds without this repository.

## 26. Auto-drift and traceback, word by word *(19 Nov, late)*

`qv bench-drift` measures what the ayah-level bench could not: following word by word through what
readers do inside and between ayahs. Scenarios are spliced from the three held-out bench reciters at word
boundaries found by forced alignment (v5 on the clean recitations): going back 4 or 7 words in an ayah,
going back across an ayah boundary, skipping 5 words, going back 1 or 3 ayahs, skipping 2 ayahs ahead,
and 2–3 s stretches the model cannot hear while the reciter reads on (loud noise, low-passed "mumbling",
a dropout). Scored per 40 ms frame against the word being recited, for the tracker, for the pointer as
displayed (the `qv-motion` follower, fed once per 320 ms block as the engine sends), and for Tilawa's
timeline on the same WAVs (`--dump`, then `scripts/tilawa-timeline.mjs`).

**Drift was weak.** Through the masked stretches the tracker kept 25% of the reader's pace and ended 0–4
words behind (back within a word 1.1 s after the audio returned). The trace showed why: under noise the
model emits near-pure blank, which pays for staying put (stay emission = blank + unit, advance = the next
unit's posterior), so the speed prior only wins once the evidence weight q is almost zero; and q only
starts to decay 2.4 s after the last phone (a window kept that long so a held madd does not drift). Fix
(QV_X_DRIFT, on: 20 frames): the evidence window is 0.8 s except near a long madd (2.4 s) or a held sound
(natural madd, ghunnah nasal, doubled m/n: 1.2 s); past it, voiced audio at a place the tracker is sure of
(Locked or Drifting, never Tentative: a cold start on a held "alif lam mim" was pushed off it) drives the
likelihood-neutral push at reading speed, ramping in over a second window (a breath just past the first
barely moves it). Results, off → on:

| | off | on |
|---|---|---|
| drift bench: pace kept through masks / back within a word | 25% / 1.1 s | 50% / 0.6 s |
| drift bench: word exact / ±1 | 86.3 / 95.0 | 86.7 / 95.1 |
| amateur bench (phone recordings): ayah-correct / wrong-locked | 45.9 / 33.6 | 47.1 / 32.5 |
| scenario bench: ayah-correct / within 5 s / transition lag | 94.1 / 94% / 0.38 s | 94.4 / 97% / 0.34 s |
| Abdal dev: word exact / ±1 / ahead | 96.41 / 99.28 / 1.70 | 96.28 / 99.59 / 2.29 |

Without the ramp (push at full strength past the window) drift kept 56% but Abdal fell to 95.75 exact.

**Against Tilawa** (same audio): word exact 85.3 / ±1 94.1 (ours 86.7 / 95.1); relocation median 0.5 s
(ours 1.6 s); through the masks Tilawa is about 0 words behind: it hears the words under the noise and the
mumbling (a larger model trained on noisy phone audio), where ours hears blank. Per event, ours is as
fast or faster after a real pause at an ayah start (back 3 ayahs: ours ~2.1 s, Tilawa 4.2–5.5 s) but 2–5×
slower at phrase-level restarts after a breath (back 4–7 words, back across an ayah, skip 5 words: ours
1.2–3.0 s, Tilawa 0.3–1.3 s).

**The pointer moved on in silence** (the user's first live test after the band-limit fix: "at the end of
an ayah it moves forward even if I didn't read anything; tilawa stays when I am silent"). Replaying their
s1: 2:239 ends at 30.1 s, then 8 s of silence; the follower, running on at the reader's pace, crossed into
2:240's first word at 30.75 s and, waiting its 1.5 s before easing back, stayed there until 32.5 s. And
in the bench's new "stop at ayah end" scenario the tracker itself drifted 5 words into 2:6 through 4 s of
silence: the energy VAD, judged against the quietest moment of the last 10 s (digital zero in that MP3),
called a faint hiss speech, so the old no-evidence drift and the next-ayah anticipation fired. Fixes: the
follower never runs past the end of the ayah being read (`Follower::set_end`, set by each front end) and
runs ahead at most half a word (was 0.8); a paused reader is not waited for; the tracker's display lead and
its push stay inside the ayah; and the tracker learns the reader's speech level from frames with confident
phones: sound more than QV_X_SPEECH_DROP below it, without phones, starts no drift, no push and no
anticipation (the VAD itself is unchanged: applying the gate to it cost 1.5 points on the amateur bench).
`bench-drift` reports how far the pointer goes past the last word read during each silence.

**Pointer look** (the user's spec): a plain ring with a 10 px line, as wide as the letters are tall (0.8
of the text size), centred 0.2 of the text size above the baseline (between the baseline and the head of
a fa), in a 10% rectangle at the same height, 0.8 of a line tall, no border. On quran.com the baseline is
the glyph span's top plus the page font's ascent (canvas text metrics, measured once per text size; the
page is not touched); in quran-eg each painted word carries its baseline and text size. The ring's line is
at most a quarter of its width, so small text still shows a ring. Stored extension settings from before
(version < 2) take the new look once.

Final settings, against the tracker before §26 (v5, all guards; drift bench on the three held-out reciters):

| | before §26 | now |
|---|---|---|
| drift bench: word exact / ±1 | 86.3 / 95.0 | 86.8 / 95.4 |
| pace kept through noise, mumbling, dropouts / back within a word | 25% / 1.1 s | 42% / 0.8 s |
| silences: pointer past the last word read (24 silences) | not measured (5 words into 2:6 seen) | ≤ 1 word, 5 of 24 (splice onsets) |
| Abdal dev: exact / ±1 / wrong jumps | 96.41 / 99.28 / 3 | 96.09 / 99.41 / 4 |
| scenario bench: ayah-correct / within 5 s / transition lag | 94.1 / 94% / 0.38 s | 93.8 / 97% / 0.56 s |
| amateur bench: ayah-correct / wrong-locked | 45.9 / 33.6 | 45.3 / 33.0 |

Letting the push cross ayah ends again (with the speech gate) gave amateur 46.2 but 11 wrong jumps on
Abdal; not taken. Raising the landing weight of the 12 words before the reader for jumps (a phrase restart
from an unmarked word) moved the median relocation only 1.6 → 1.5 s: landing is not what makes phrase
restarts slow; the evidence needed to overtake the old place and the display's back-step hysteresis are
(next to study; Tilawa takes 0.5 s).

**Faster phrase restarts** (Fable, reading Tilawa's engine next to ours, 20 Nov). Tilawa relocates in
0.5 s because its edit-distance search offers a jump to every word start within ±2 ayahs on every
phoneme at a flat cost, and a mismatching phoneme costs the old place a full edit. Ours: a 0.4–0.5 s
breath never counted as an onset (a phone keeps `voiced` on for 8 frames and the onset needs 8 silent
frames), and when the onset jump did fire it landed on the first voiced frame, mostly blank, so the new
place started 10⁻⁵ behind and needed ~8 phones to overtake. Fix (QV_X_ONSET_GAP, on: 5): a breath counted
from the energy VAD alone arms the onset jump, which fires on the first confident phone after it.
Relocation median 1.6 → 1.1 s (Khaalid skip 5 words 3.2 → 0.7 s, back 7 words 2.4 → 1.0 s), drift bench
word 86.8 → 87.2 / ±1 95.4 → 95.7, amateur 45.3 → 45.7 (wrong-locked 33.0 → 31.8), Abdal 96.09 → 96.03
(jumps 4 → 4), scenario bench 93.8 → 93.9. Fable's other proposals (a misfit-gated jump during continuous
speech; a fit-based back-step display) are next. Fable on training: run C must not repeat v6's recipe
(v5 self-filter at 2.5 kept half the realistic clips; v6 never moved the amateur bench), hence the 4.5
cut, noise down to 0 dB and mumble augmentation in `scripts/colab/run-c.sh`.
Fable's third proposal is on too (QV_X_BACK=5): a backward move is shown after 5 frames, counted on
while the reader moves through the restarted phrase (the old rule reset its 10-frame count whenever the
target word advanced). bench-drift relocation 1.1 → 0.9 s (display 1.6 → 1.4 s), word 87.2 → 87.4%;
Abdal 96.03 → 96.06 (jumps 4); scenario bench 93.9 both; amateur 45.7 → 45.4, wrong-locked 31.8 → 32.5.
Tonight's total on phrase restarts: 1.6 → 0.9 s (Tilawa 0.5 s).
