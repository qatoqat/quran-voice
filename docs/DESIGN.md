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
| Delivery | First a native `qv listen` + localhost WebSocket + content script (today). Then WASM in an MV3 offscreen document. Since 20 Nov the main front end is quran-eg (native reader, a WebSocket client of `qv listen`); the extension is paused. |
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

**Live banded models (30 Nov).** `qv listen --run <dir>` picks the engine from the folder
(`crates/qv/src/banded.rs`). `model.bpk` + `config.json` + `norm.json` runs the Burn chunked model
as before (`--chunk`, QV_CHUNK). `model.qvw` + `banded.json` `{"r":R,"band":64}` runs a qv-nn
banded model frame by frame on one thread (`qv_nn::model::stream::Stream`, the `nn_post` loader,
level matched to −3.64): frame f is released once `last_sample(f+1+R)` is heard, and the frames of
one audio arrival form one tracker block. Posteriors are bit-identical to `qv nn-post`, and
`--fast` pointer messages are byte-identical to bench-latency's `follow_law` replay at
`Law::Frame{R}` in the on mode. COST (0.856/0.854/0.829) is the per-frame step time that only the
matrix's mic modes add; live, the wait is measured. `--chunk` is refused on a banded folder;
`--state` keys on `model.qvw` + `banded.json`. RoPE angles past the 1<<15-frame table are made per
position, so sessions are unbounded. Folders: `models/x7r1` (`gb/fsync+kd:r1`), `models/sw-r1`,
`models/sw-r0` (Round-2 sw at R1 / R0); the step costs ≈ 0.8 ms per 40 ms frame.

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

## 27. The basmala waits; a reading can end with ṣadaqa-llāhu-l-ʿaẓīm *(20 Nov, ~02:00)*

The user's live test in quran-eg (runs/personal: v5 adapted to their voice; al-Mulk 1–30 into al-Qalam,
Locked for 789 of 897 updates): "works great, 90+%". Two requests came with it.

**The basmala.** The chain has one basmala, al-Fatiha's 1:1, so a reader opening al-Mulk with it saw the
pointer jump to al-Fatiha, and then lock 1:2 for 1.3 s, because half the flow leaving the basmala went to
1:2. Now the basmala is reported as 1:1 only where al-Fatiha's basmala is on screen, elsewhere as **0:2**
(surah 0: said, not on the page), which the front ends treat like the isti'adha: the pointer waits until
the surah starts. The flow leaving it goes to 1:2 (0.5 with al-Fatiha on screen, else 0.1 when the page
gives other targets), to the ayah starts on screen and the start of the surah after one just finished
(0.3 / 0.6, shared), and to every surah's start (the rest); before, 0.5 to 1:2 and 0.5 spread evenly.
After a pause on a surah's last word, the onset jump may land on the basmala (0.1 of the jump mass).
This is tracker work,
not training: the model hears the basmala well (it is 1:1 in every reciter's data); which of ~113 places
it belongs to depends on the page and on what was read before, which only the tracker knows.

**Closing.** صَدَقَ ٱللَّهُ ٱلۡعَظِيمُ (3:95's first two words and 2:255's last) and the longer form with
ٱلۡعَلِيُّ are surah 0 ayahs **3** and **4**: §5.2's side chain, built like the isti'adha (no flow into
them from the verse before; excluded from look-alike runs) but with no prior: only the onset jump after a
pause on an ayah's last word lands on them (0.03 of the jump mass each). Offered at every onset, or while
searching, they cost the next ayah's start some confidence and pulled cold-start searches towards the
chain's end. Locked on their last word, quran-eg (Settings › Voice, "Stop listening at …", on by
default) and the extension (panel, on by default) stop listening. Reading 3:95 or 33:22, where
صَدَقَ ٱللَّهُ is inside the ayah, never reaches them (unit test).

Guards (v5, against the committed tracker): Abdal 96.06 / 99.30 / 4 jumps, scenario bench 93.9% / 97%
within 5 s / 1.5 s with the page (91.9% / 45% / 6.6 s without), amateur 45.4 / 32.5, drift bench word
87.4% / relocation 0.9 s, and the five replays of the user's sessions: all identical.

**Takbir between the last surahs** (the user: some readers say لَآ إِلَٰهَ إِلَّا ٱللَّهُ وَٱللَّهُ أَكۡبَرُ
after each surah from ad-Duha to an-Nas, before the next basmala; the Makkan practice, al-Bazzi's from
Ibn Kathir, also read with Hafs by the Tayyibah). Surah 0 ayahs **5** (ٱللَّهُ أَكۡبَرُ), **6** (with the
tahlil) and **7** (with the tahlil and وَلِلَّهِ ٱلۡحَمۡدُ), built from 37:35, 2:19, 40:10, 2:115 and 1:2,
no prior. From the end of each surah from al-Layl to an-Nas (both opinions on where it starts; after
an-Nas too), 0.25 of the flow goes into them (said right after the surah), and after a pause there the
onset jump may land on them (0.05 each); their end leads 0.8 to the basmala and 0.2 straight to the
surah after the one just finished. Unit tests: after 93:11, each form (with and without a pause), then
the basmala, then 94: the pointer waits through both and locks 94, never al-Fatiha; 93 read straight
into 94 still locks 94.

**Pointing at a surah's basmala line** (the user's next idea) is deferred until after the accuracy work:
with one surah start on screen it is that line; with several (juz 'Amma pages) the one after the surah
just finished, else wait. 27:30's basmala is ordinary ayah text and never a surah's. It needs the
basmala lines' positions from both front ends.

**Fading at ayah ends** (the user's request; experimental, on by default in both front ends): the
follower (`qv-motion`, and quran-eg's copy) parks the pointer when the reader pauses in an ayah's last
word, and the view fades it out; the next update outside that word (the next ayah, a step back,
another ayah) respawns it there, fading in, instead of gliding over the ayah's end mark.

## 28. Prep was resampler-bound; train where the GPU is *(20 Nov, ~03:00)*

Run C stalled on Colab in its data stage: after 37 min, four of 16 professional shards were a fifth done
(≈ 20× real time on the T4 machine's 2 vCPUs, so > 12 h for the data, with the GPU idle and Colab
offering to "change to a standard runtime"). The run was stopped and its runtime released. The time
went to the resampler: every output sample evaluated its windowed-sinc kernel afresh (an f64 sin and cos
per tap; with the 5.9 kHz band limit 66 taps at 16 kHz input, 180–196 at 44.1/48 kHz). The kernel is now
tabulated per phase (rate ratio p/q in lowest terms, p ≤ 4096; 160 phases for 44.1 kHz, one for 16 and
48 kHz) and each output is an 8-lane f32 dot product; the live `Stream16k` uses the same table. One tlog
shard (8.1 h of audio): 501 → 10.5 CPU-s (≈ 2,800× real time per core); a RetaSy shard (44.1/48 kHz):
72 → 1.5 CPU-s. Same index; 99.95% of feature values bit-identical, the rest one f16 step (≤ 0.016 on a
−16…7 log scale), so the existing feature shards stay valid.

Prepping locally and uploading does not fit (run C's ~24 GB of features against 9.7 GB free on Drive),
and Colab now preps its own download in minutes. The source change travels as `upload/src.patch`
(a `git diff` applied after unpacking the bundle, part of the build's cache key), and `run-c.sh build`
compiles the CUDA binary on a CPU runtime, so no GPU time goes to the 40-minute build.

**Averaging rescues a peak-lr checkpoint** (20 Nov, ~03:20). Fable's review of the next GPU run (v7a/v8a
were stopped at step 3000 still at peak lr; tlog-dev mean PER is dominated by a hopeless tail, so judge the
"head", the share of clips with PER ≤ 30%: v5 18.3%, v6b-avg 24.3%, v8a-3000 16.3%) led to `qv average`
(mean of every parameter over checkpoints). v8a averaged over steps 1000/2000/3000: tlog-dev PER 62.53%,
head **23.8%**; amateur bench 47.7% ayah-correct / 35.2% wrong-locked / 79% within 5 s / 2 missed
(v5: 45.4 / 32.5 / 68% / 3), single clips 39.2% / 14.8% / 50 of 120 missed (v5: 38.2 / 12.9 / 53). More
found, more wrong locks, and within the noise of 19 readings (> 50% would be outside it): not adopted.
The head moved more than the bench, so the bench stays the judge. Run C now uses every tlog shard, anneals
by the clock (`--anneal-hours`, summed over resumes) and gates at step 3000 on the head (stop below 16%).

## 29. CPU training was serial-bound in the backend *(20 Nov, ~04:30)*

With no GPU (Colab's free T4 hit its usage limit after the CUDA build; Kaggle cannot be verified), CPU
speed matters. A training run used ~3.3 of 12 threads: `perf` (software clock; `perf_event_paranoid` 2
allows only processes perf starts) showed the main thread busy 84%, the 12 rayon workers 10–20%. Of the
main thread: 39% dropout masks (burn-flex's `float_random` → `TensorData::random`: StdRng/ChaCha one
element at a time, a new sampler per element), 40% element-wise kernels (the in-place SIMD kernels go
parallel only above 4 M elements; our activations are 0.3–1.3 M), 7% GEMM (already the `gemm` crate).
`vendor/burn-flex` (MIT/Apache, `[patch.crates-io]`) changes: parallel random fills (16K chunks, each its
own seeded generator), the in-place kernels' threshold 4 M → 64K, and the generic unary/scalar/binary
loops on rayon above 64K (`src/par.rs`). Training step 1.35 → 1.09 s (43× → 53× real time, 2.5 → 3.7
cores; measured beside another run, so noisy). `crates/qv-model/tests/flex_patch.rs` checks the parallel
loops against plain arithmetic and the Bernoulli rate. The main thread is still the limit (broadcast
`zip_map`, small GEMMs, op dispatch). Alternatives (candle: same `gemm`, no CTC; dfdx unmaintained;
luminal training experimental; tch-rs not Rust; a handcrafted trainer: weeks, perhaps 3–6×) do not beat
patching where the profile points, while the GPU is 20–50× this CPU when available. Burn's JIT CPU backend
(cubecl-cpu over LLVM 23, op fusion; `--features cpu`, `--device cpu`, built into target/cpujit with a
45 MB LLVM bundle from tracel-ai/tracel-llvm) trains correctly but at 6.2–6.7 s/step (9–10× real time):
6× slower than the patched flex backend. Not used.

**The listener's runtime is the tracker, not the model.** A perf profile of a 36 s replay (one thread):
`Tracker::push` 70% (~210 ms per second of audio), `Chain::slide_edges` 7% (startup), the model's GEMMs
~8%. Hence the hand-optimised tracker pass and the hand-written streaming model (runtime-fast workflow).

## 30. The hand-written model on every runtime path *(20 Nov, ~14:00)*

`qv_model::FastStream` runs `Model::forward_stream` op for op on weights packed once (`Model::fast`):
2.9 ms per 320 ms chunk against Burn's 8.3 ms, the same sums in Burn's order (on x86-64 at chunk ≥ 8 the
log-probs are Burn's bit for bit but for an ulp in about 1% of them). `qv listen`, `qv-engine` (browser)
and `Listener::run` (every offline bench) step it; Burn only decodes the weights, from the whole file read
once (a record loaded from the path reads each tensor on first use, so a checkpoint rewritten by training
would have reached Burn's model but not the packed copy). `QV_BLOCK=1` restores the block path (Burn's
masked forward over 32-frame blocks): its v5 guards and the full bench, amateur, drift, errbench and
slides output equal the previous binary's byte for byte. Benches run their recordings in parallel, output
identical for any thread count. bench-amateur: 3.2 s against 4.4 s (all threads), 9 s against 13.5 s
(one thread). The browser engine runs at about 0.04× real time in V8 (0.23× before, with the old tracker).

The block path was never the streaming model: each 32-frame block recomputes its 64 frames of context in
a window that starts there, so the earliest context frames lose their own left context. Burn's masked
forward over a whole recording matches `FastStream` (mean Σ|Δp| per frame ≤ 1e-4 and the same argmax in
every frame, on three recordings), while the block path differs from both by 0.05–0.12 per frame on
average and picks another argmax in 2–5% of frames. The v5 guards on the two paths:

| v5 | block (QV_BLOCK=1) | streaming (default) |
|---|---|---|
| Abdal exact / ±1 / behind / jumps | 96.06 / 99.30 / 1.02 / 4 | 95.57 / 99.24 / 1.52 / 3 |
| bench ayah-correct / wrong-locked / within 5 s | 93.9 / 5.0 / 97% | 93.2 / 5.9 / 91% |
| amateur ayah-correct / wrong-locked (19 readings) | 45.4 / 32.5 | 40.8 / 37.2 |
| drift tracker word / ±1 / relocation median | 87.4 / 95.8 / 0.9 s | 86.3 / 95.3 / 1.5 s |

Offline numbers are still not live numbers: `fbank` matches the whole recording's level where `qv listen`
keeps a running 10 s level, `run` also computes the last frames live would wait for (the last partial
chunk padded with the quietest row), and offline trackers run without the display lead. Forced-alignment
fixtures stay on the block path whatever QV_BLOCK says (bench-drift's aligner, bench-slides' cuts):
streaming alignments moved 43 of 1095 drift word starts, by up to 8.2 s. The moves over 5 s (2:14, 2:17,
2:19, 36:14) and those in 18:2 are Ayman Sowaid repeating a phrase inside the ayah, where which repeat
a word aligns to flips on small differences: those clips' word times are unreliable on either path.

**Live lead.** `qv listen` leads the display by the measured latency plus the ~80 ms CTC spike delay,
as the browser engine does (the code had left the delay out). The faster model cut the measured latency
from ~0.145 s to ~0.068 s; without the delay the lead would have been zero phones below 14.7 units/s
(these sessions read at 5–7.5). With it the lead is ~0.148 s, near the old binary's, and real-time
replays of the five user sessions agree with the old binary on the word at the same audio time 609 times
in 617 (579 in 600 without it). `--fast` now leads by the wait a real-time feed would have had
(deterministic, `lat` ≈ 0.058 s): it agrees with real time on the word 595 times in 602, where it used
to keep the initial 0.2 s lead (515 in 582).

## 31. An amateur bench that can rank models *(20 Nov, ~15:00)*

Nineteen readings from one shard could not rank models: v8a-avg's 47.7 against v5's 45.4 (§28) was a
few readings' worth. Five more held-out tlog shards (the user's choice) make two sets. **Test** (00021,
00041, 00061, 00072: surahs 9/20/21, 3/40, 77/78, 88/89) ranks models; **dev** (00050, surah 56, and
00068) is where options and thresholds are tuned, so tuning cannot flatter the ranking. 00068 is dev
because choices have been made on it: it is the first amateur bench, run C's validation shard (the
step-1000 PER guard, the step-3000 head gate) and the head score v8b's starting point was picked by. The
training scripts' shard formula skips all six files (scripts/colab/run-c.sh, scripts/kaggle/run-c.sh,
scripts/prep-run-c.sh).

A shard is not a set of recordings, though: users upload one recording under many ayahs (one 11 s
recording in 00068 is filed 32 times, under 31 ayahs of 81:7–83:16), and at most one of its labels is
right. `readings` therefore tells clips apart by a hash of their bytes. Audio filed under more than one
ayah of its shard is no clip (577 of the six shards' 28,126 rows of 1.5–20 s), and a recording filed
twice under its ayah is one clip (17 more), so no reading and no two draws of a run share a recording.
A draw that lands on such a row takes the ayah's next usable clip, so every other choice stays: the
default bench (00068, draw 1) changed in 2 of its 19 readings, 82:7–10 and 82:9–12, whose 82:10 and
82:11 were recordings also filed under 82:9 and 82:10 (v5 on the block path: 45.4 / 32.5 → 44.0 / 33.0
ayah-correct / wrong-locked; the 17 others score as before; streaming: 39.9 / 37.2). Audio also recurs
across shards, which one shard cannot show: 55 of the 27,532 usable held-out clips recur, feature for
feature, in the 27 local training shards (data/feats-c/tlog), each filed there under another ayah, so
they cannot teach a model the bench's answer. Test ×3 uses two of them (2 of 312 readings, both in
00021; v8b trained on both copies), dev ×3 three. Finding them all needs the 80 shards hashed.

`qv bench-amateur --set test` (or `--set dev`, or `--parquet a,b,…`) takes up to `--count` ayah runs
per shard, and `--draws N` reads each run N times. Draw 1 is the default bench; each later draw picks
with another seed, skipping clips an earlier draw of the run took while the ayah has others, over the
same noise floor: draws differ only in the users. With three draws the test set is 104 runs and 312
readings (00021 and 00041: 40 runs each, capped by `--count 40`; 00061: 11; 00072: 13) and dev is 49
runs, 147 readings (00050: 30; 00068: 19); the test set takes ~70 s on all threads and 1.4 GB (one
shard's audio at a time).

`--tsv` writes a row per reading (shard, run, first ayah, draw, frames, correct and wrong-locked
frames, unambiguous frames and correct, relocation latencies, missed, fingerprint, clip names). The
fingerprint hashes the reading's samples and truth: the noise between the clips comes from draw 1's
generator after it has chosen every run, so a reading of the same name under another `--count` is other
audio. `scripts/bench-compare.py A.tsv B.tsv` pairs the readings both files name and stops, listing them,
if any differ in fingerprint or clips; otherwise it reports frame-weighted ayah-correct and wrong-locked
for A, B and B−A, overall and per shard, with 95% intervals from a cluster bootstrap (10,000 resamples,
fixed seed) of each shard's ayah runs, a run's draws together since they share its ayahs. One file alone
gets its own intervals. v5 on test ×3:

| v5, test ×3 | ayah-correct | wrong-locked |
|---|---|---|
| streaming, page prior | 49.7 [46.8, 52.5] | 29.8 [27.5, 32.1] |
| without the page prior, B−A | −5.8 [−6.9, −4.9] | −0.5 [−1.5, +0.4] |
| block path (`QV_BLOCK=1`), B−A | +2.9 [+1.9, +3.9] | −2.1 [−3.1, −1.1] |

One model's interval is ±2.9 pt (its three draws, three samples of speakers for the same runs, give
50.2, 45.4 and 53.3), but a paired difference is known to about ±1 pt, because the same readings are hard
for every model. The block path's lead on amateurs (4.6 pt on 00068's 19 readings, §30) is real and
smaller: 2.9 pt, with all four shards pointing the same way. A model ranks above another when B−A on
test excludes 0; whatever is tuned is tuned on dev.

## 32. First find: the reader's page, young locks, the letter shown ahead *(20–21 Nov; built, off: its gate failed)*

The user: "a bit delay, few lines to track location". The page prior (§21.3) only steers where jumps land while the
mass stays spread over the whole Quran, so the idea was to start a search on the page the reader has open. Built,
reviewed, fixed and measured again; every part is behind a knob that stays off.

**What is built.**
- **Whose page.** `Tracker::set_page(words, by_reader)`; `set_visible` is `set_page(.., false)`: a page of unknown
  origin, or one the pointer itself opened, stays a landing prior only (after a wrong lock, quran-eg's own
  navigation opens the wrong page). quran-eg (`voice/visible.rs`) adds `"by":"reader"` to the words on screen
  unless they are the ones the pointer's last scroll or navigation put there; a navigation is the pointer's until
  its target word is on screen (10 s at most, loading included). `qv listen` reads the key (older listeners ignore
  it), qv-engine has `set_page`, and the tools that model the reader's own page (bench, amateur, eval-pointer,
  drift, slides, enroll, `follow` with `QV_PAGE`) call `set_page(.., true)`.
- **A new page.** A by-reader page is new when it is mostly outside the page last trusted, or comes after the
  pointer's own pages; the same words again, or that page scrolled a little, change nothing (quran-eg sends the
  words on change, the benches every second).
- **Refocus** (`QV_X_PAGE_PRIOR=p`). The page is the visible words and the 30 after them (`QV_X_PAGE_TAIL`: a reader
  reads on before turning it). The opening formulas (the isti'adha; the basmala where 1:1 is not on the page) keep
  their mass, at least `QV_X_PAGE_FORMULA`=0.06 before the first lock and after 10 s of silence; of the rest, p goes
  to the page and 1−p elsewhere, each group scaled as a whole (an empty one starts on its word starts by prior). It
  runs when a new page arrives while searching; for a new page the place shown is not on, once the reader has left
  it (1 s of silence there, not on a formula; dropped once they are shown on the page); and on a fall into
  Searching from a place off the page or from a formula.
- **Trust ends** when the reader is followed with confidence (Locked, Paused, Drifting) off the page for 3 s since
  it was last shown Locked (reading from memory elsewhere, or on past the page), or after 10 s of voiced audio
  without it shown Locked (`QV_X_PAGE_VOICE`=250 frames; a voice the model hears poorly may never hold a lock
  anywhere). Ended the second way, the refocus is undone: the page's odds against elsewhere are divided by
  p/(1−p), so what the reader said elsewhere meanwhile counts as it would have. The page is trusted again when the
  reader turns to a new one.
- **Onset** (`QV_X_PAGE_ONSET`): with the best word off a trusted reader's page, that share of an onset jump lands
  on the page (0.08 otherwise).
- **Young places** (`QV_X_YOUNG=n`): a place found by the session's first search, by a search of 2 s or more, or put
  on top by a refocus is not shown at all (Searching) until the top has made n forward steps of 1–4 units in one
  ayah with q > 0.7 and push < 0.2, each past the furthest unit reached (a step back of up to 4 units neither counts
  nor starts over). The filter reads its own state; only a lock that was shown counts as found.
- **The letter** (`QV_X_LETTER=1`) of a word shown other than the filter's own: ahead (anticipation, the word-mass
  rule) its first, held back by the back-step rule where it was, an earlier word chosen by its mass its last.
  Before, an anticipated ayah start kept the previous word's letter (respawns at 0.9 of a new ayah's first word,
  22 of 31 in a live log).

**What the review found in the first version** (all fixed above; the tracker's and quran-eg's with unit tests): its
first-find scorer (`merge/firstfind.py`) counted any page word as found and measured from the first time the top sat
on the page, a moment the refocus itself moved earlier, so its "0.12 s to Tentative" and v8a's "k1 22.8 → 18.3 s"
were wrong-word Tentatives and locks shown before the reader reached the page (18:5:7 Locked during the basmala);
the benches resent the page every second and every resend refocused while searching (81 of the 111 refocuses at a
page's arrival on the bench with the page 300 ayahs away were the same window again: half of its −4 pt; −2.0 without
them, below); trust ended only after 75 consecutive Locked frames off the page, which the user's pauses reset and a
thin voice never reaches (4 of 6 synthetic readings 300 ayahs away never locked; now all 6 lock, +2 to +27 units,
+10% in all); a refocus armed by any page arriving while following fired at unrelated pauses (past the page's tail,
after the takbir: 94:1:1 Locked at the basmala's first frame); the young gate re-armed after every sub-second dip
into Searching and only turned Locked into Tentative, so a page word showed at the first sound of anything (r4: 57:3
drawn 7.4 s before the reader spoke); quran-eg's flag for "the pointer moved the view" stayed set after the sub-line
tail of most auto-scrolls (820 of 1,000 in a simulation of its frame loop; 0 with `Visible`), so the reader's next
page went out as the pointer's.

**Measures** (dev only; `scratchpad/build/stage1-fix/py/ff.py`). For each of the ten recordings, the passage read,
its first word, the onset of the reader's first phone of it (s1–s3 from Tilawa's timeline in
data/user/segments.json, the others the energy onset checked against the personal model's greedy decode) and when
the reader first says anything. Locked / shown: seconds from that onset to the first right word shown Locked / in
any state but Searching (a word is right on the passage, at most 3 + 3·t words past its first word); wrong Locked
messages and seconds of a wrong word shown before the first right Locked; seconds of a mushaf word shown before
the reader says anything; pointer moves and appearances inside pauses (creep.py's rule); followed time
(Locked, Paused, Drifting), show/hide flips and drawn runs under 0.3 s; and the same follows with a page far from
the passage opened once (a reader reciting from memory elsewhere, as quran-eg sends it).

| personal-b05, 10 recordings | today | prior | prior + onset | young | all three, first version | all three |
|---|---|---|---|---|---|---|
| onset → first right word Locked, median | 2.62 s | 2.23 | 2.11 | 3.03 | 2.73 | 2.73 |
| onset → first right word shown, median | 2.62 s | 2.03 | 1.93 | 3.03 | 1.93 | 2.73 |
| wrong Locked messages / wrong word shown before it | 11 / 10.9 s | 22 / 21.0 | 21 / 20.8 | 9 / 7.7 | 16 / 20.7 | 10 / 3.3 |
| a word shown before the reader says anything | 0 s | 7.4 | 7.4 | 0 | 7.4 | 0 |
| moves / appearances inside pauses | 10 / 2 | 10 / 3 | 10 / 3 | 10 / 1 | 10 / 3 | 10 / 0 |
| followed s; show/hide flips; drawn runs under 0.3 s | 702; 207; 33 | 706; 241; 42 | 703; 245; 39 | 688; 162; 19 | 652; 283; 51 | 681; 175; 20 |

All three, per recording (onset → first right Locked, today → on): s1 2.74 → 2.78, s2 2.50 → 3.06, s3 1.60 → 1.84,
r4 1.36 → 2.68, r5 3.04 → 2.84, k1 1.96 → 1.72, k27 1.82 → 1.70, k39 3.60 → 2.36 s; h1a and h1b never either way
(h1a's only lock today is a wrong one, 57:3:3). The prior alone: k39 1.12, k27 1.38, s1 2.50, r5 2.64 s, the rest
as today. v8a-avg at a blank offset of 2.0, off → all three: Locked 4.45 → 4.33 s, shown 3.65 → 4.33 s, wrong
Locked 42 → 14, wrong word shown 28.2 → 21.4 s, shown before the reader speaks 0 → 7.6 s (r4: three clean steps on
the pre-reading sound), k1 1.72 → 3.76 s (al-Fatiha's 1:2:2 Locked for 2.6 s: "al-ḥamdu lillāh" opens 18:1 too),
pauses 23/2 → 21/1, flips 288 → 205, short runs 71 → 39, followed 680 → 671 s. A page far from the passage, opened
once, personal-b05: Locked 5.43 → 4.87 s, wrong Locked 21 → 18, wrong word shown 17.4 → 7.3 s, but r5 9.20 → 13.92,
k1 3.00 → 4.12, k27 2.26 → 3.26 s (the 10 s its pull takes to run out); followed 675 → 661 s.

Benches, off → all three (and the letter rule): with the knobs off every output equals the build before the stage
byte for byte (the guards of v5, v8a-avg and personal-b05, amateur dev ×3 for v5 and v8a, the bench with the page
300 ayahs away, eval-pointer with the page, the 21 traced replays and the ten follows). Scenario bench with the
right page: v5 93.2 / 5.9 / 1.5 s / 91% → 93.3 / 5.9 / 1.4 s / 91% (relocation p90 4.3 → 2.6 s), v8a relocation
2.3 → 1.4 s, personal-b05 1.7 → 1.4 s (wrong-locked 5.1 → 5.3). With the page 300 ayahs away: 91.3 → 89.3%
ayah-correct (wrong-locked 5.6 → 5.7, relocation 7.5 s both; the prior alone gives 89.2, all three with 4 s of
voice before the pull ends 90.2): the pull at the start of each reading, not the resends (first version 87.3).
Amateur dev ×3, B−A: v5 +0.2 [−0.7, +0.9] / wrong-locked +0.9 [−0.5, +2.4]; v8a +1.2 [+0.6, +1.8] / +2.0 [+0.5,
+3.9] (prior and onset without young places +1.1 / +3.5, young places alone +0.0 / −1.2). Abdal identical for the
three models. Drift bench, tracker word: v5 86.3 → 85.9, v8a 86.6 → 86.2, personal-b05 86.7 → 86.3 (v5 without
young places 86.9, young places alone 85.5: the bench reads the shown pointer, and a young place is hidden);
relocation and the silences run ahead (11, 11, 10 of 24) unchanged.

**Why it stays off** (findings for the next design):
- The page prior does make the right word win sooner (median −0.4 s to Locked, −0.6 s to shown with the prior
  alone), but by mass, not evidence: the mass it moves shows page words at the first sound of anything (r4's
  pre-reading noise, k1's isti'adha), and wrong words are shown twice as long.
- Hiding young places removes that and costs what the prior gained: on this voice the top steps back and forth
  inside the first words, so three steps past the furthest unit take long (k39: Locked at c 0.85 on 18:43:3 at
  2.8 s, shown at 4.0 s; r4 +1.3 s, s2 +0.6 s). And it is not evidence either: v8a's r4 makes three clean steps on
  the pre-reading sound ("hum'a", heard as 57:2's lahu mulku) and shows it.
- h1a and h1b (this voice at its thinnest) are never found either way: h1a's right word sits on top at c 0.17–0.32
  for 10 s with 0.9 of the mass on the page. Lowering the search's per-frame jump mass 5× or 20× while on the page
  did not help either, so the forward filter is not what flattens it; the phones are.
- A reader reciting from memory elsewhere still pays on some recordings (far page: r5 +4.7 s, k1 +1.1 s, k27
  +1.0 s), the 10 s it takes the page's pull to run out.
- Next: decide the first place by evidence over the last seconds, a page-restricted alignment of the phones since
  the onset scored against the page's other words and against the rest of the Quran, and show it when that margin,
  not the mass, separates it.

The letter rule is right but its bar (at most 5% of ayah starts shown in the second half of the word) is not met:
ayah starts shown there go 14 of 36 → 3 (lead 0) and 18 of 35 → 7 (lead 0.185 s), none past the word any more,
eval-pointer identical with it; the ones left are the filter's own place (plus the display lead) at a block's end,
on first words of two to four letters (18:29:1, 18:37:1, 18:43:1; with the lead also 18:3:1, 18:30:1, 18:33:1,
18:36:1, 18:41:1).

## 33. Quiet guard, a measured blank offset, tajweed timing kinds, the reader's tempo *(21 Nov; built, off: gates below)*

The user, after more live use: "when audio is quiet it seems trying to get the background noise match the next word
or character so it just keep on moving"; earlier: calibrate "when pitch, tempo or volume changes", "the colored
character on the tajweed ... might also be helpful", "self calibrate". Four parts; the three that change behaviour
are behind knobs that stay off.

**Why the pointer moved in quiet.** Live, the level match takes the louder half of the last 10 s of filterbank
rows; 3–7 s into a silence that half is room, which is then raised to the reader's level. A rise of 1.2–1.5 nats
makes the energy VAD call 6.1% of pause frames voiced (0.2% under the whole-file level the benches use, so no bench
saw it). On this microphone pauses sit 1.3 nats under speech in the tracker's energy, so the speech gate at −3.0 is
open in 99.9% of pause frames. The false onset fired the next-ayah anticipation, and the no-evidence push, whose
ramp counts from a phone seconds old, was at full strength within 160 ms. The live log behind the complaint: Paused,
5.4–7.0 s later Locked on the next ayah's first word, then Drifting at reading speed over 5–8 words.

**What is built.**
- **Held level** (`qv_audio::level::Level`, shared by `qv listen` and qv-engine, which held the same ten lines;
  `QV_X_LEVEL_HOLD`=leak, `QV_X_LEVEL_CAP`): while the model hears phones (`Tracker::hearing`: 2 of the last 25
  frames with a phone above 0.3 before any blank offset) the level is the running one; otherwise it stays where they
  were last heard, leaking, never above the running level unless that is the lower, never more than 2.5 nats above
  it, and not at all while the window holds less than 10 s. Unset, the shift is today's to the bit. The first form
  (up at once with any louder rows, down 0.5 nat/s only while phones are heard) froze the reader after loud noise:
  the held level rose with it, the reader shifted down by it gave no phones, and only the leak was left (below).
- **One level signal**: `level::voice`, ln of the mean mel power of the bins centred in 150–3000 Hz, per 40 ms frame
  the mean of its rows (`Posteriors.voice` offline, before the running shift live); `Tracker::push_frame(logp,
  energy, voice)`, `push` = NaN (not known: today's behaviour). Every tool passes it.
- **Presence** (`presence.rs`): floor = 10th percentile of the last 10 s, the reader's level followed over frames above
  the middle of that range; present while a frame of the last 5 stood 0.35 of the way up (12 dB at least).
- **The quiet guard** (`QV_X_QUIET`): speech = phones or presence (not the energy gate); a pause (5 frames the
  energy VAD and the phones call silent, or 5 with neither phones nor presence: a raised room the VAD calls speech)
  disarms the no-evidence drift until a phone above 0.3 (`QV_X_QUIET_ARM=2`: also 15 loud frames) and is reported
  Paused until then; after a pause on an ayah's end only a phone of the next ayah's first three positions shows it,
  one of the paused word's own keeps waiting, any other drops the wait.
- **Blank offset** (`QV_X_CAL=pk`, the prototype of the self-calibration review): the reviewed values are its
  defaults (c 3.4, tau 1.0, memory 200, prior 2.0 worth 15); after `QV_X_CAL_GATE`=10 quiet frames (presence under
  the guard, else the VAD) the offset is 0 and no candidate is taken until the voice is back; `set_prior` ignores
  what is not a number and negative weights; arms `QV_X_CAL_VAD`, `QV_X_CAL_LOCKED`. **Memory**: `qv listen --state`
  (default `listen-state.json` in its working directory) keeps d per model-file hash and input device and the
  tempo, numbers only; loaded as a prior worth 60 candidates, written every 30 s once the session has taken 200
  candidates and followed 60 s Locked (the decayed count stays under the memory of 200, so the count of candidates
  taken decides). Tested end to end in a private network namespace: k2 wrote d 0.84 and the tempo, k2 again started
  there; a damaged file is read as empty and written whole (a temporary file, then a rename).
- **Tajweed timing kinds** (`phonemize::hold_classes`, `Word.hold` with serde default, `Chain.hold`, `Chain.waqf`):
  one kind per connected unit from the letter whose tag encloses it (`Letter.own`: a tag opening on the vowel
  mark of the letter before does not mark that letter): ghunnah (N; noon and meem mushaddad; the letter a noon,
  tanween or meem merges into, waw and ya with no written shaddah included; the iqlab m; a meem hidden before b),
  shaddah, and the long vowels from `madd` with waw al-jama'a before a hamza read as munfasil and the muqatta'at
  names split into lazim and natural. `madd` is untouched, so the tracker and the checker read what they read
  before; with an older reference `Chain.hold` comes from `madd`.
- **The reader's tempo** (`timing.rs`, `QV_X_TEMPO`, `QV_X_TEMPO_TRACE`; measured only): the beat from clean runs of
  three top changes (Locked, q > 0.7, push < 0.2, fit > 0.6, forward steps over optional units only), the natural
  and coda extras, and holds per class in beats (munfasil, muttasil, lazim, 'arid at an ayah's end, nasal,
  shaddah: priors 6, 6.5, 8, 3, 3, 0.5): a tempo change rescales every hold at once, the floor is the natural madd so
  a qasr reader is followed, a class is held at natural + 1.5 beats and 0.2 s, switching after three samples that
  agree. Kept in the state file; ten seconds of searching start it over.

**Quiet guard: measures** (dev only; the seven recordings through the engine replay, moves strictly inside pauses of
1.2 s or more from 0.8 s in to 0.32 s before their end, seconds ahead of the pause word and Drifting there; first lock
is the first Locked message inside the passage, with the wrong words shown Locked before it: the first Locked message
anywhere, used before, counts wrong places as finds). With the knobs off every output equals the build before the
stage byte for byte (guards of v5, v8a-avg, personal-b05; amateur dev ×3 for v5 and v8a; the bench with the page 300
ayahs away; eval-pointer with the page; the 21 traced replays; the ten follows).

| | words in/out | first lock (wrong before) | moves | ahead | Drifting |
|---|---|---|---|---|---|
| personal-b05 today | 378/4 | 10.56 s (7) | 17 | 4.0 s | 4.2 s |
| held level alone / quiet rules alone | 377/4, 376/4 | 10.56 s (7) | 12, 3 | 2.1, 0.5 s | 0.3, 0 s |
| both (QV_X_QUIET=1, QV_X_LEVEL_HOLD=0.02) | 377/4 | 10.56 s (7) | 3 | 0.5 s | 0 s |
| level stepped ±12 dB: today / both | 365/11, 363/8 | 10.56 s | 19, 1 | 12.7, 1.7 s | 10.6, 0 s |
| v8a-avg at a fixed offset 3.0: today / both | 347/23, 345/23 | 17.28 s (26) | 26, 25 | 18.6, 16.0 s | 0 |
| + the offset's pause gate on presence (2b's) | 341/27 | 17.28 s (25) | 16 | 6.3 s | 0 |

Paused to the end of a pause: in the followed pauses of 3 s or more, a message other than Paused on the word and letter
shown before (the stale word shown Locked again, which restarts quran-eg's park and fade): today none on the recordings
(their pauses drift instead) and 3 of 5 on the stepped copies; with the guard's first form 1 and 2 (s3: Paused at 30.4
s, then Locked 33.3, Paused 33.6, Locked 35.2: the energy VAD called the raised room speech, and on the stepped copy of
s1 the VAD never went silent, the drift was never disarmed, one loud frame gave a push and the pointer moved into
2:240); now none and none. Seconds inside those pauses on the stepped copies, Locked and Paused: 15.6 and 2.6 s before,
4.0 and 14.6 s now (the 4.0 s are the reader's own quiet last letters, which the energy rule calls pause). 300 s of s3's
room after k1: 21 messages there today (12 word changes), 12 with the first form (Locked and Paused in turn), none now;
after s3 today drifts 5 words into 2:240, which the reader never read.

The two newest recordings (report only): 2 → 0 and 5 → 3 moves inside pauses. s3, 120 s of its room, s3: Locked word
changes in the room 1 → 0 (personal-b05) and 27 → 1 (v8a-avg at 3.0; 25 with the quiet rules alone: the held level
keeps the room from being raised into phones), both passes alike. 60 s of room before s3 or r4: no Locked word before
the reader with personal-b05; v8a-avg at 3.0 locks 29:11 there (3 words each; with the guard 2 and 2, with the offset's
gate as well 0 and 2). Abdal 078 through the engine: 172 words shown Locked either way. A unit test replays the live
pattern (Locked on an ayah's last word, 8 s of silence, 6 s of a room raised 1.5 nats at the floor's voice level, then
the next ayah): nothing else shown, Paused from the first second to the end, never Drifting, the next ayah's first word
shown at its first phone; without the guard the same pattern shows another word or Drifting.

Loud noise: brown noise 6, 15 or 25 dB over the reader's speech spliced into k2 (at 40 s) and r4 (30 s) for 5 or 8 s
or mixed over the reading for 5 s, a 0.3 s bump at the start (−10 and −20 dBFS) of k1, k2 and r4, 5 s of noise in
mid-reading (−15 dBFS) on k1 and r4; personal-b05, words shown Locked in the 30 s after the noise, or over the whole
replay after a bump. With the first held level the reader froze for most of a minute: k1 after the −10 dBFS bump 42/2
words, first lock 21.4 s → 12/0 and 53.1 s; r4 49/0, 18.6 s → 7/0, 64.0 s; k2 after 5 s at +25 dB 24 → 6 words; r4's
noise in mid-reading 13 → 2. A cap alone (2.5 nats, held only once the window is full) still lost k2 at +25 dB 24 →
13 and after 8 s at +6 dB 19 → 15 (the reader 1.4 nats down is heard less, so the held level waited). Now every copy
is within 2 words of no knob (k2 at +25 dB 24 → 23, r4 mixed at +15 dB 26 → 24, r4's −10 dBFS bump 49/0 → 50/0 at the
same 18.6 s), as with the quiet rules alone; unit tests hold a short bump, noise no phone is heard in, and the cap.

Guards with the guard on (against no knob): Abdal exact v5 95.57 → 95.96, v8a 96.20 → 96.64, personal-b05 95.11 →
95.46, wrong jumps unchanged; scenario bench ayah-correct 0.0/−0.1/−0.2, wrong-locked 0/+0.1/0, transition lag
+0.02/+0.05/+0.04 s (the next ayah waits for a phone of its opening); drift bench word +0.1/+0.1/−0.1, relocation and
silences run ahead unchanged, the noise rows' pace 30 → 36% (v5), the others unchanged. Amateur dev ×3: v5 −1.7
[−2.8, −0.7], v8a −1.4 [−2.4, −0.4]; with QV_X_QUIET_ARM=2 −1.1 [−2.3, −0.0] and −0.7 [−1.7, +0.1]. The bars were
−0.5 with the interval above −1.5. The pause rule costs −0.3 [−1.5, +0.5] and −0.2 [−1.5, +0.7] of that against the
first form; stopping the filter's advance in the guard's quiet as well cost another 0.1–0.2 and changed no pause
measure, so it is not kept. On the moves left at an offset of 3.0, the model hears phones in breaths and room sound
(a burst 3.3 s into s1's 8 s pause that the voice band calls loud re-opened the offset, and the filter walked into
2:240:1): the quiet guard stops the drift, not phones. Requiring 2 nats of modulation over 1 s of the voice band
(QV_X_QUIET_MOD, measured with the first form) removes v8a's early locks in room noise but treats steady loud noise as
silence: the drift bench's noise rows then keep none of the reader's pace (30 → 0% for v5, 56 → 0% for v8a), so it
is not taken.

**Blank offset: measures** (the guard as above with `QV_X_QUIET_ARM=2`, the offset measured from each session's own
spikes, first-ever sessions; fixed offsets with the same guard).

| | words in/out | first lock (wrong before) | moves | ahead |
|---|---|---|---|---|
| personal-b05: no knob / measured offset / fixed 2.0 | 378/4, 421/13, 435/15 | 10.56 (7), 10.56 (12), 10.24 s (12) | 17, 6, 10 | 4.0, 1.0, 3.0 s |
| v8a-avg: fixed 3.0 / measured offset / fixed 2.0 | 345/23, 329/28, 314/23 | 17.28 (26), 17.60 (18), 22.08 s (20) | 25, 13, 10 | 16.0, 5.4, 8.3 s |
| arms, personal-b05: gate 25 / VAD gate 50 / candidates only while following / prior 1.0 | 424/13, 421/11, 421/10, 422/11 | 10.56 s | 8, 8, 6, 6 | 1.9, 1.9, 1.0, 1.0 s |
| the same, v8a-avg | 329/24, 332/26, 320/28, 330/23 | 17.28, 17.28, 22.08, 17.28 s | 12, 10, 9, 12 | 8.7, 5.0, 5.4, 5.6 s |

The offset finds the passage no sooner on the installed model: the first lock reported before (the first Locked message
anywhere, 9.6 → 6.1 s) was its wrong first locks, at the prior of 2.0 (s1 on 16:128, s3 on 9:112, r5 on 40:16, k1 on
1:2); inside the passage the median is 10.56 s both ways (s2 −0.64, r4 −4.80, k2 −0.64, s3 +0.64, k1 +0.64 s), with 12
wrong words shown before it instead of 7. v8a-avg, which finds little without an offset (91/6), finds every recording
with it. Pitch, tempo and level copies of the recordings against the same knobs' originals: +2 semitones 0.998, −2
0.986, pitch stepping 1.002, tempo ×0.85 0.976, ×1.15 0.933, level stepping 0.983 with 3 fewer words elsewhere: the
offset follows them. Room noise between two readings moves d by 0.00 (the gate freezes it). Non-speech at the reader's
level, false Locked words, no knob → measured: white and brown noise 0 → 0 for both models; music 2 → 6 (personal-b05)
and 1 → 4 (v8a-avg), several voices 0 → 3 and 0 → 13, reversed speech 13 → 12 and 3 → 15; music and voices take d to
2.4–3.0 (they pass the presence test, and their phone-like frames read as a voice heard poorly).

Memory, as the listener keeps it: a session writes its offset only once it has taken 200 candidates and followed 60 s
Locked, so of the seven recordings (`qv listen --state`, in a private network namespace) only k2 (d 0.83) and r5 (1.63)
write one with personal-b05, only k2 (2.37) with v8a-avg; s1, s2, s3 and r4 chained carry nothing and each starts as
its first-ever run. (The chained runs reported before carried each recording's end value, which the listener never
writes for them, and judged the first Locked message anywhere.) Started from what k2 left, worth 60 candidates,
personal-b05's first locks inside the passage: s3 0.64 s earlier (its wrong first lock gone), k2 itself 0.32 s later,
the rest equal, one other wrong word on r5; from r5's 1.63 none later and s1 0.32 s earlier, with one new wrong word;
v8a-avg from k2's 2.37: r5 0.32 s later with 5 new wrong words, s1 and s3 earlier. A remembered value near 0 is the
risk: r4 started from 0.00 (where s1–s3 end) shows 3:39:16 at 17.6 s and the passage 1.9 s later (18.56 → 20.48 s).

Amateur dev ×3 against no knob: v5 +5.2 [+3.1, +7.2] ayah-correct, wrong-locked −1.1; v8a +4.5 [+2.3, +6.7], +0.4.
With no prior (the estimator alone) +2.0 and +2.9. Pro guards against no knob: Abdal exact v5 95.57 → 96.60 (jumps
3 → 2), v8a 96.20 → 96.64, personal-b05 95.11 → 95.49, runs/personal 94.14 → 95.12; scenario bench within 0.2 pt,
transition lag +0.02 to +0.05 s; drift bench word +0.4 to +1.0; silences the tracker ran ahead in 5 → 5 (v5), 7 → 8
(v8a), 2 → 4 (personal-b05), 1 → 1 (personal).

Fixed offsets, with the same guard (they ran without it before, so the guard's own Abdal gain, +0.3 to +0.4, was
counted to the estimator): 2.0 gains more on amateur (v5 +6.2, v8a +5.3; over the measured offset +1.0 [+0.1, +1.9]
and +0.8 [+0.2, +1.4]), transition lag (0.45 and 0.42 s against 0.58 and 0.55), drift bench word (88.4 and 88.9
against 87.3 and 87.2) and relocation (0.9 and 0.8 s against 1.4 and 1.1); the measured offset keeps v8a-avg's Abdal
(96.64 against 95.97 at 2.0 and 94.94 at 3.0; v5 96.60 against 96.68 and 96.13), runs ahead in fewer silences (v5 5,
v8a 8 against 7 and 10 at 2.0, 8 and 11 at 3.0) and moves less in the user's pauses (6 and 13 against 10 and 10); 3.0
gains on v5's amateur (+1.8 over the measured offset) and loses Abdal on v8a.

**Timing kinds: measures.** The reference rebuilt from the same snapshot equals data/ref.json in every field but
`hold` for all 77,429 words and 6,236 verses, and its kinds equal an independent Python reading of the tags word for
word: 12,847 shaddah, 15,718 ghunnah, 41,183 natural, 2,888 munfasil, 1,903 muttasil, 148 lazim, 4,527 'arid units;
2,384 words whose first waw or ya is held without a written shaddah; 495 muttasil tags read as munfasil. With it
in place every output of the knobs-off identity set is the same byte for byte, so data/ref.json (hard-linked to the
extension's copy, whose older builds ignore the new field) is rebuilt with it.

**Tempo: measures** (`qv follow`, personal-b05, the reference with the kinds). Abdal 036/067/078: beat 0.268, 0.260,
0.268 s; munfasil 1.58, 1.56 s (078: no sample, the prior); muttasil 1.97, 1.69, 1.75 s; nasal 0.79, 0.77, 0.81 s,
against the forced alignment's 0.262–0.268, 1.59–1.82, 1.85–2.28, 0.93–1.05 s. The user's 18:39–62 recording:
0.159 s, 0.90, 0.89, 0.43 s against 0.165, 0.95, 1.08, 0.47. A recording slowed to ×0.85: the beat 4% under its
own ×(1/0.85); 15 s after a step to ×0.85, 9% under. Faster, it does not follow: ×1.15 ends 14% above, and 15 s after
a step to ×1.15 it is 15% above. The beat samples are 40 ms frames between top changes (0.12, 0.16, 0.20 s ...): on
the faster copy the model hears the weakened spikes worse, and the 24 clean runs it gives (73 on the original) come
from its slower syllables: their mean is 7% under the original's (0.165 against 0.177 s), not 13%. Timing each
change at the frame where the new top's unit peaked instead made it worse (+20%) and is not kept. With the tempo
learned every output of the knobs-off identity set is unchanged: nothing reads it yet.

**Where each part stands.**
- The quiet guard does what the user asked on the installed model: pause moves 17 → 3, nothing Drifting in pauses, the
  stepped level 10.6 → 0 s, a pause shown Paused to its end, the room between two readings and before one moves
  nothing, and loud noise costs no more than without it. Its gate fails on amateur dev (above) and on v8a-avg at an
  offset of 3.0 (25 pause moves, 16 with the offset's gate, bar 13; 29:11 locked in 60 s of room before a reading).
  Off.
- The measured offset gains what the prototype gained on words and on amateur (+4.5 to +5.2) and follows pitch, tempo
  and level, but it finds the passage no sooner on the installed model, shows more words elsewhere (13 and 28, bars 8
  and 20), locks on music, voices and reversed speech, runs ahead in more silences on v8a-avg and personal-b05, and a
  remembered value can make a session lock later. A fixed 2.0 does better on amateur, lag and relocation, worse on
  v8a-avg's Abdal and in silences. Off.
- The timing kinds pass: a pure addition that nothing reads yet, in data/ref.json now.
- The tempo learner is right at Abdal's and the user's own pace and follows a slower reader, not a faster one. Off;
  nothing reads it yet.
- Next: a test that a sound is recitation before the offset learns from it or the filter follows phones in a pause
  (the drift is stopped; v8a's remaining pause moves and false locks are the filter's own steps on phones heard in
  breaths, music and voices); the amateur cost needs taking apart rule by rule (the anticipation that waits for an
  opening phone, the drift disarmed by the 0.4 s gaps between the bench's users); a remembered offset kept from
  pulling a session below the prior it would have measured; beat samples finer than a frame.

## 34. A tajweed-timed plan: where the reader is now and how the next half second goes *(21 Nov; built, off: gates
below)*

The user: "where to slow down, where to hold, such as at ghunnah, madd, shaddah", and "the colored character on the
tajweed ... might also be helpful for the pointer". Today's pointer runs on at an average pace through a held sound and
names the next word for the whole hold (the unit lead), and lags short letters. The plan built here lets the listener
say where the reader is when its message is shown and how the next half second goes, letter by letter at the reader's
beat, creeping across a held letter and stopping at its end until the next letter is heard. Two tracker-side display
fixes for today's follower came with it (a third, Paused that knows held sounds, was built and dropped). Everything is
behind knobs that stay off.

**What is built.**
- **`qv bench-hold`** (`crates/qv/src/hold.rs`), built and checked before any plan code was judged. Abdal's three surahs
  and the drift bench's three held-out reciters (its 2:3-8, 2:12-14, 2:16-21, 18:1-4 and 36:6-19 read clean, as one
  reading each): 252 ayahs, 8,446 letters. The truth is v5's block-path posteriors aligned ayah by ayah: a letter starts
  0.04 s before its first spike, one that begins with a held consonant (shaddah, ghunnah) once the letter before has had
  0.25 s; a pause is a gap of 0.4 s or more between spikes where the energy stays a unit under the speech level with no
  phone, never the presence signal a follower reads; an ayah the reciter repeats a phrase in (21, found by an alignment
  that may jump back to a word start at 15 nats) is scored on its own. Classes come from a table frozen before tuning
  (`--classes`, built from the tags by `merge/mkclasses.py`, sha256 7b13acbab273…), not from `Chain::hold`. Rows: the
  tracker's word, its messages at lead 0 and with the unit lead, today's follower fed each ('old'; 'old-live', what the
  user sees; 'old-all', fed every message `qv listen` sends, as text, read as older clients read them, a pointer being
  whatever has a `loc`: it must be 'old-live' in every number), and the plan played plainly ('player',
  `qv_track::player`, below). Messages come from `plan::Sender`, as `qv listen` sends them, once per 320 ms block, shown
  the display lead less the spike delay after it, in two regimes, leads 0.14 and 0.28 s (the user's latency at Abdal's
  tempo). Besides the criteria below it counts steps back (frames stepping back a quarter word or more, and moves back
  of 0.25-3 words, a glide back being one move), the messages' plan-less share and the plans whose `now` lies over half
  a word past the evidenced letter's end. `--tsv` writes every number, `--dump` every frame and message.
- **The player** (`crates/qv-track/src/player.rs`, the reference a plan client is judged by; the engine's replay plays
  it too, `QV_REPLAY_PLAYER=1`): the plan at its clock, which runs while the place is Locked and the voice band is
  present; never past the evidenced letter's end by more than half a word nor the ayah's end; at a word's end it waits
  once `age` and the time since the message pass 0.55 s; a plan whose voice has been gone 0.2 s (after the 0.2 s
  presence carries) is not resumed; a new plan that puts the reader back inside the word drawn is waited for, not
  stepped back to; Paused holds the place. A message without a plan (an anticipated ayah start, Tentative, Drifting)
  moves nothing while the voice is absent; with it, Drifting is followed forward, and a plan-less place within half a
  word of the drawn one keeps the drawn one, the plan waiting (a plan's `now` is the reader's place when shown, a
  pointer's target its letter's middle: switching between the two scales was a step each time).
- **Protocol, additive.** `Tracker::plan()` at a block's last frame (never from the pointer of the frame that changed;
  none on a formula). `plan::Sender` decides what goes out, for `qv listen`, qv-engine and the bench alike: when the
  place shown changed, the pointer message as before plans, with `"ev"`, `"seq"`, `"age"`, `"now"`,
  `"plan":[[dt,dx],..]` and `"hold":[dt0,dt1]` appended; when only the seq grew,
  `{"replan":{"t":..,"ev":..,"seq":..,"age":..,"now":..,"plan":.., "hold":..}}`, which older clients (quran-eg and the
  extension read a pointer by its `loc`) pass over. Each 40 ms frame's voice level goes out as
  `{"voice":{"t":..,"db":..}}` as soon as its rows exist (the tracker's number, in dB). qv-engine: `push` returns a
  `Heard` only when the place shown changed (with `plan`), `Engine::replan()` gives the plan that came alone,
  `Engine::voice()` the levels; qv-web's JSON and qv-ext are unchanged.
- **The plan** (`qv-track/src/plan.rs`, QV_X_PLAN). Per visit (Locked inside one ayah, no step back over 8 positions):
  the furthest place, when the top last got further (seq grows then, so flips at a word boundary are no news), when it
  last came onto each of the last letters from an earlier one. Word w's letter l of n spans w + 0.95 l/n to w + 0.95 (l
  + 1)/n. A letter's time is its units' (onset consonant and short vowel half a beat, a consonant with no vowel the
  coda, a long vowel half a beat and its kind's extra, a marked consonant its shaddah or ghunnah extra, the wasl prefix
  nothing), from `timing::Tempo` (the reader's when QV_X_TEMPO learns it, priors otherwise). The path starts at the
  top's letter when it was last entered (for a held consonant, when the letter before had its time; never longer before
  the top last got further than the letter takes) and crosses each letter in its time; it stops at a held letter's end
  (a long madd, the 'arid at the ayah's end, a ghunnah, of a class held at this tempo) until the next letter is heard,
  or, with QV_X_HOLD_RELEASE (off: 0), inside a word past its first letter and for a class heard twice, waits that many
  times its time and enters the next letter only; never past the ayah's last word; past a waqf-marked word's end only
  for a reader who does not stop at them (QV_X_WAQF_GATE: on while (2 + stops)/(3 + marks passed) >= 0.4, a stop being 8
  silent frames on the word's last letter); and after QV_X_PLAN_HORIZON (0.44 s) of flow past the moment shown. That
  moment is the block's end, or 0.32 s after the top last got further if that is earlier, plus the display lead; `age`
  runs from the top's last progress to it. Two departures from the text: a stop at a mark is 8 frames silent to the
  energy VAD **or** to the voice band (the VAD alone saw 1 stop at 19 marks of 036, where Abdal stops at most, and the
  gate turned itself off: run with it, personal-b05 on priors, the last 0.48 s before a stop were in the next word
  12-15% of the time, 4% with the voice band); and `age` is measured to the moment the message describes, not the
  block's end (measured to the block's end, the wait at word ends came 0.28 s late at the live lead).
- **The lead at holds** (QV_X_LEAD_HOLD): the unit lead does not leave the top's word across a long madd until the top
  has sat on it for its expected time.
- **The ghunnah window** (QV_X_GHUNNAH_WIN): the 1.2 s evidence window's held test reads the ghunnah the colours mark
  (the doubled m/n test it replaces never held: the chain keeps a repeated unit once). QV_X_TIMED is not built.

**Bench: today's follower against the prototype** (personal-b05, Abdal; the prototype's numbers in brackets). At the
spec's regimes: 'old' at 0.14 s, held letters a word ahead 10.6% [11.9], plain/natural/shaddah letters a word behind
35.2% [37.2], next word entered +0.48 s [+0.48]; 'old-live' at 0.28 s, 16.5% [19.0], 31.2% [29.8], +0.40 s [+0.36].
Delivered as the prototype's messages were (lead 0.14 s shown 0.088 s after the block; lead 0.30 s shown 0.14 s after
it): old 10.1, 36.9, +0.48 s, mean error 0.38 words [0.38], plain letters behind 39.6 [39.5], natural 22.0 [22.2];
old-live 17.8, 27.7, +0.35 s. The held rows differ most because the frozen table counts more ghunnah letters (6,920
frames against 5,711: the waw and ya a noon merges into, the iqlab m), letters today's follower is seldom ahead in.

**The plan's gate** (QV_X_PLAN=1 with the learned tempo, horizon 0.44 s, a held letter left on evidence, waqf gate;
player against old-live in the same run, all readings; personal-b05 / v5 / v8a-avg), after the review's fixes below:

| live regime, 0.28 s | player | old-live |
|---|---|---|
| A. held letters, pointer in a later word | 0.1 / 0.0 / 0.2% | 14.5 / 14.1 / 14.6% |
| munfasil / muttasil / ghunnah letters ahead | 0.0 / 0.0-0.6 / 0.0-0.1% | 40 / 31-34 / 6.6-6.8% |
| idgham into waw/ya: frames past word 2's first letter before its consonant | 0.2 / 0.1 / 1.3% | 29.7 / 27.2 / 29.3% |
| B. plain, natural, shaddah letters a word or more behind; ahead | 19.9 / 19.9 / 18.5%; 2.4-2.6% | 34.6 / 34.6 / 33.5%; 3.3-3.5% |
| C. sounding frames ahead / behind / mean error (words) | 1.8-2.0% / 14.6-15.9% / 0.14-0.15 | 6.1-6.4% / 26.5-27.6% / 0.34-0.35 |
| D. next word entered (median); munfasil left over 0.3 s early, median; nasal word ends | +0.08 s; 0%, +0.40 s; 3.4% | +0.40 s; 51-53%, -0.32 s; 17-19% |
| E. last 0.48 s before a mid-ayah stop in the next word (all 75 / 18 held); deepest p90 | 1.0-1.1% / 0%; +0.20-0.22 | 14-15% / 50-59%; +0.48 |
| E'. pause time 0.05 / 0.25 word into the next word | 8.3-9.8% / 1.8-3.5% | 37-39% / 18-20% |
| F. moves back of 0.25-3 words / frames stepping back 0.25 word, a minute | 0.42-0.54 / 0.42-0.54 | 0.92-1.09 / 0.38-1.02 |
| H. left over 0.3 s early: idgham junctions / waw al-jama'a / waqf words | 0.7 / 0 / 0-1.4% | 3.0-3.8 / 21-29 / 42-43% |
| Repeats (21 restarts): seconds to show the restart word (5 if never) / forward motion before the next message | 1.73 / 2.62 / 2.12 s; 1 / 1 / 1 | 1.95 / 2.83 / 2.38 s; 10 / 11 / 11 |

At 0.14 s A-E' and H pass as well (held ahead 0.1-0.3% against 9.0-9.5, letters behind 10.4-11.6% against 29.5-30.5,
entry +0.04 s against +0.44-0.48, mean error 0.11-0.12 against 0.35-0.37, idgham past the first letter 1.0-2.1% against
12.3-14.5). The gate still fails: on the repeats in both regimes (one restart in 21 per model plays the plan made before
it; for personal-b05, Ayman Sowaid's return to 2:16:7 at 14.9 s after a short breath, 0.29 words in the 0.8 s before the
tracker's next message; at 0.14 s the restart word shows later than today's, 1.60 / 2.45 / 2.06 s against 1.36 / 1.90 /
1.53, partly because a lagging pointer is "already" on a word the reader went back to), and on frames stepping back for
v5 and v8a-avg (0.59 / 0.62 a minute at 0.14 s, 0.54 / 0.47 at 0.28, against 0.38 / 0.43 and 0.38 / 0.45; old-live's
glides back of under two words step less than a quarter word a frame and go uncounted, so its moves back, 0.74-1.09 a
minute, are the fair count, and there the player is below in all six cells). Per set, beside the pooled numbers: on
Abdal alone at 0.14 s the pause time 0.25 word into the next word is 3.97% for player and old-live alike (22 frames of
554, in two pauses after an unheld natural madd the reader lengthened before stopping: the plan crossed into the next
word on its prediction while he was still sounding it), and munfasil words are left a median +0.48 s late at 0.28 s (bar
0.45); on the reciters the junctions left early (one of 54 for both) miss the 0.6 bar. Off.

Reported, not gated (live regime, against the gate's run): QV_X_HOLD_RELEASE 1.25 (now never for a word's first letter)
against 0 changes nothing over 0.05 pt but the moves back, 0.42 / 0.54 / 0.47 → 0.50 / 0.64 / 0.54 a minute; horizon 0.3
s puts letters behind 0.2 pt higher at 0.14 s, 0.6 s changes nothing over 0.05 pt at 0.28 s (idgham past the first
letter 1.75 → 1.84% at 0.14 s), the 0.55 s wait at word ends coming first; without the learned tempo (priors, a beat of
0.22 s where Abdal's is 0.26) letters are ahead 5.6-6.1% (6.5-7.1% at 0.14 s, v8a-avg's over the 7% bar), sounding
frames ahead above old-live's at 0.14 s, the last 0.48 s before stops 3.7-4.3% in the next word, pause time 12.4-14.3%,
the 0.25-word share over 0.7 of old-live's at 0.14 s (v5, v8a-avg), v5's deepest point in pauses 0.40 words at 0.28 s,
and idgham junctions left early (v5 at 0.28 s, v8a-avg both): the plan wants the tempo on.

**The user's recordings** (the engine's replay with the player, `QV_REPLAY_PLAYER=1`, at the live leads 0.185 and 0.28
s; the 7 recordings and recitation-1795167028, personal-b05, 15.3 min, 74 pauses of 1.2 s or more by creep.py's rule;
drawn pointer from 0.8 s into a pause to 0.32 s before its end):

| 0.185 s (0.28 s) | creep.py: message steps / jumps | today's follower: words entered, pauses moved 0.25, travel | player | moves back a minute: player / follower |
|---|---|---|---|---|
| no knob | 26/9 (24/11) | 15, 15, 15.8 (17, 15, 15.7) | (no plans) 3, 3, 3.6 | 1.70 / 3.79 (1.90 / 3.92) |
| QV_X_PLAN, QV_X_TEMPO | 26/9 (24/11) | the same | 4, 6, 5.7 (4, 5, 5.7) | 3.01 / 3.79 (3.14 / 3.92) |
| + QV_X_QUIET, QV_X_LEVEL_HOLD 0.02 | 14/2 (12/4) | 8, 12, 8.8 (10, 12, 8.8) | 2, 5, 4.5 (2, 4, 4.4) | 3.01 / 4.12 (3.07 / 4.31) |

The plan cannot change what the tracker says (creep.py reads the messages), and without the quiet guard its player still
enters 4 words in pauses: a raised room's Drifting walk in s3 (the voice band reads the room as voice there), an
anticipated ayah start in r5 and the tracker's own Locked steps. With the guard both of the two words left are r5's,
32.2-34.6 s, where the tracker steps 57:16:13 → 57:16:15 on phones with new plans (today's follower enters the same
two): the plan follows evidence, and what is evidence there is the tracker's question. So QV_X_PLAN is only for use with
QV_X_QUIET (or what replaces it). On this voice 17% of the messages shown carry no plan (Tentative 201, Locked without a
plan 63, Drifting 47 of 1,807 at 0.185 s), against 2.8-4.8% on the bench; plans with `now` over half a word past the
evidenced letter's end are 8.9% at 0.185 s and 18.0% at 0.28 s (over a word: 0.7% and 1.5%), against 0.3-0.8% and
2.6-3.7% on the bench: at this reader's tempo half a second of lead and staleness is more than half a word, which the
player's cap holds.

**What the review of this stage found, and what changed.**
- The identity script never replayed (`g0.sh` read the replay binary from its first argument after shifting it away):
  the "21 traced replays identical" compared empty files. Fixed (`cmp.sh` now fails on empty, missing or unfinished
  outputs, and the replays get the knobs given). The real result is below.
- Release 0 against 1.25 was misreported: the timed release made nearly all of criterion A's idgham run-past
  (personal-b05 / v5 / v8a-avg at 0.28 s 6.2 / 5.9 / 7.0% → 0.17 / 0.09 / 1.31% with release 0; at 0.14 s 5.1 / 4.6 /
  7.3% → 2.1 / 1.05 / 2.1%) and two of personal-b05's restart motions, and nothing else moved beyond 0.01 word of mean
  error. A held letter is now left on evidence by default, and the timed release, kept for the live A/B, never applies
  to a word's first letter (a junction ghunnah).
- With plans on, a new seq alone went out as a pointer message with the old pointer's fields, which today's followers
  read as news (each restarts its run-on from the old target): 452 / 791 such messages on the bench at 0.14 / 0.28 s
  (personal-b05), 22 in `qv listen`'s k2. Now `{"replan":..}`; 'old-all' equals 'old-live' in every number, `qv listen`
  (private network namespace, s3 and k2, `--fast`) sends older clients the same pointers in the same order with plans on
  and off (77 and 536, plus 1 and 22 replans), and the engine's traced replays are identical with plans on and off.
- A letter's first frame was never refreshed in a visit, so after a step back and a return (a hesitation, a word read
  again) the path ran on from the first entry: on the user's recordings 2.1% of plans put `now` over a word past the
  evidenced letter's end at 0.185 s (3.2% at 0.28 s), on the bench 0.18% / 0.34%. The letters after the top are dropped
  on a step back, and t0 is never earlier than the last progress less the letter's time: 0.70 / 1.53% and 0.00 / 0.07%
  (`plan::tests::a_letter_heard_again_is_timed_from_its_new_entry`, which fails with the old timing).
- A plan alone carries no `loc`, so a client could not tell one made on a formula: on the basmala shown as 0:2 it put
  the player on al-Fatiha's (Abdal 036's start). The tracker makes no plan on a formula now.
- The player (the review): plan-less messages made each switch a hop between the scales and walked the pointer in
  pauses; its clock ran inside a held letter without voice; a plan stayed resumable for 0.4 s of silence. With the rules
  above, on personal-b05 at 0.14 / 0.28 s, frames stepping back a quarter word 1.68 / 1.09 → 0.52 / 0.42 a minute
  (old-live 0.97 / 1.02), restarts with forward motion 3 / 5 → 1 / 1; letters behind +0.2 / +0.7 pt (14.4 → 14.6%, 19.2
  → 19.9%) and the restart word 0.12 / 0.19 s later. Running the clock in a held letter without voice added restart
  motion on the bench (3 → 1 without it at 0.14 s) and nothing measurable on the user's recordings but evidence steps
  inside one word; dropped.
- Pauses after an unheld last letter (Abdal, 0.14 s, above). Tried and not taken (personal-b05): the path stops at the
  top's word end once the moment shown is past the reader's expected leave (the 0.25-word pause share on Abdal 3.97 →
  0.00%, but at 0.28 s letters behind 36.6% and next word entered +0.36 s: B, C and D fail); stops there once the block
  ended after the expected leave (3.97 → 3.07%, behind +1.4 pt, frames stepping back 1.1 → 2.1 a minute) or 0.12 s after
  it (no change); the follower going back to the word's end when the voice drops before evidence of the next word (3.97
  → 0.54%, all-readings pause time 7.6 → 2.0%, but 2.2-3.2 frames stepping back a minute): a choice for the live
  follower (stage 4), not for the plan.
- **Paused that knows held sounds** (QV_X_HOLD_PAUSE) is dropped. On the traced replays (personal-b05, 0.185 s, 15.1
  min) its own criterion could not be met by any rule on Paused alone: of the 121 message-word flips with the knob off,
  94 have no Paused message in them (Locked only 27, with a Tentative message 57, with Drifting 10), against a bar of
  60; and at the user's real mid-ayah pauses of 1.2 s or more after a Locked place (40 in the 8 recordings) it left 17
  without any Paused instead of 9 and delayed it 0.3-0.65 s in 3 more, where today's follower then runs on (k2 at 199.0
  s, 1.55 → 1.86 words, the review's count).

**The lead at holds** (message word with the unit lead, 0.28 s): munfasil words' frames a word ahead 32.5 / 31.9 / 31.6%
→ 0.02 / 0.16 / 0.00 (bar 5), nasal word ends 1.7 / 1.5 / 1.9% → unchanged (bar 8), but plain letters a word or more
behind +2.2 / +2.1 / +2.0 pt (bar 1): the next word's first letters are named a unit later. Two adjustments: releasing
the lead once the top has sat on the madd for its expected time, +1.9 / +1.8 / +1.8 pt (munfasil ahead 0.8-1.0%); and
leaving ghunnah out (nasal ends were never run ahead), +1.6 / +1.4 / +1.5 pt. The code keeps the second. Offline benches
run at lead 0, so every guard is identical. Off.

**The ghunnah window**: Abdal exact +0.16 / +0.23 / +0.29 (v5 / v8a-avg / personal-b05), wrong jumps unchanged; drift
bench pace kept through masks 43 → 39%, 65 → 65%, 56 → 56%, word and relocation unchanged; amateur dev ×3 B−A +0.0
[+0.0, +0.0] (v5) and −0.0 [−0.0, +0.0] (v8a). It passes its own criteria; it stays off with the stage.

**Identity** (the review's scripts: `g0.sh` and a `cmp.sh` that fails on empty, missing or unfinished outputs). With no
knob the final build equals the build the review read in every output: the guards of the three models (Abdal, scenario
bench, drift bench), amateur dev ×3 for v5 and v8a, the bench with the page 300 ayahs away, eval-pointer with the page
and the 21 traced replays. With QV_X_PLAN=1 and QV_X_TEMPO=1 the same set, the replays included, is the same byte for
byte as with no knob: the plan is display only, and a replay prints what older clients get. Against the build before the
stage: the same but for one amateur reading (v8a, 83:10-13 draw 1, from 8.24 s) and 2 of the 21 replays, by one
confidence value each at the first onset after Paused on an ayah's last word (s3, personal-b05, 34.88 s: 0.98 → 0.97;
k2, v8a-avg, 114.24 s: 0.78 → 0.77). Those are the closing-formula fix (`end_pause`) another session made to lib.rs and
reference.rs while the stage was built: through `qv listen` (s3, `--fast`) the build before the stage equals that fix's
snapshot without the fix, and the final build equals it with the fix. (The stage's first report of this paragraph rested
on empty files.) In `qv listen` (a private network namespace, s3 and k2, `--fast`) older clients get the same pointers
in the same order with plans on and off (77 and 536), plus 1 and 22 replans and the voice level every 40 ms.

**Where each part stands.**
- The plan does what the user asked on all three models and both regimes: held letters are almost never run past (0-0.3%
  of their frames against 9-15%), letters behind halve, the next word is entered +0.04-0.08 s after the reader instead
  of +0.40-0.48, and mid-ayah stops and pauses are left alone (the last 0.48 s before a stop 1% in the next word against
  11-15%). Its gate fails on the repeat slice (one restart in 21 creeps 0.29 words; the restart word shows later at 0.14
  s) and on frames stepping back for two models (moves back are fewer for all three). On the user's recordings it is
  only for use with the quiet guard, and even then the tracker's own steps in r5's quietest stretch enter 2 words. Off;
  the follower's rules for stale plans and evidence-free crossings (stage 4) are where the rest belongs.
- The lead at holds does its own job (munfasil run-ahead 32 → 0%) and fails its side criterion (plain letters +1.4-1.6
  pt). Off. Paused that knows held sounds is dropped.
- The ghunnah window passes; off with the stage.
## 35. The display plays the plan: qv-motion and quran-eg *(21 Nov; built, off: its gate failed)*

The user: "a bit delay", "keeps drifting ... where to slow down, where to hold", "perhaps try to slow down drift or fade
when audio is low", and "when audio is quiet ... it just keep on moving". §34's plan says where the reader is and how
the next half second goes; this is the follower that draws it, in `qv-motion` (the benches, the engine's replay) and in
quran-eg (its own copy, with settings). With no plans and no voice levels both move exactly as before (the benches' old
rows, the drift bench and the replays are identical; the extension compiles untouched).

**What is built.**
- **`Follower::update_plan`** (`qv_motion::Plan`, the tracker's as a message carries it; `"ev_end"` is added to the
  listener's plan fields, the client's cap). The place is the plan's `now` under `update`'s rules for jumps. The same
  seq again changes only the state and the confidence; a seq played before that comes again with no plan running (after
  a Paused of 0.7 s or more, or a message between) is no news: its clock does not start, it does not undim, and it takes
  the pointer no further than where it is or the evidenced letter's end. The plan's clock runs while Locked, eased over
  40 ms by the voice's presence; the goal is the mean of the plan over ±0.12 s, never past the evidenced letter by more
  than `max_ahead`, the ayah's end or `set_stop`, the stop itself however far the plan's lead has gone (quran-eg: the
  end of the line the evidence is on; a respawn past it is put on it before it is drawn). Evidence older than 0.55 s
  (`age` and the time since the message) holds the goal at the evidenced word's end, judged where the plan itself has
  the reader (as `qv_track::player` does). After 0.4 s without the voice the plan's remaining flow is dropped. A paused
  pointer is never moved back inside the evidenced word, rests up to 0.25 word past its end, else eases back to it.
  Drifting has no run-on; a Tentative message two or more words ahead of a place Locked under 0.5 s ago waits a block,
  and a message back near that place is followed at once. The plan's own forward motion is taken at 0.85 at once, the
  glide does the rest, in f64 while plans play. Options: `uncross` (ease back to the evidenced word's end when the voice
  drops past it), `strict` (a held letter is left only on news). `Params::plan` off drops everything that came with
  plans: the pointer then moves as one that never saw a plan.
- **The voice** (`Follower::voice`, a frame's dB at its audio time, `presence.rs`): the floor the 10th percentile of 10
  s, present the first 3 s and while a level of the last 0.2 s stood 0.35 of the way up; once absent, two such levels in
  a row bring it back, and a silence ends only once they span 0.07 s. Also present 0.4 s after a new seq (not in a
  silence of over a second) and inside a held letter until 1.5 times its expected time. With the voice held
  (`Params::voice`), news in a silence of over a second takes the pointer no further until the silence ends (a far jump
  lands and stays there). Without plans the run-on counts only while the voice is present. **`dim(now)`**: after the
  delay without the voice or news of the reader going on, outside a held letter and not parked, the opacity eases to
  0.35 (τ 0.35 s) and back (τ 0.06 s); it follows the level whether or not the voice holds the run-on.
- **The listener sends what a client asks for**: `{"want":{"plans":true,"voice":true}}` starts plans
  (`Tracker::start_plans`, with the reader's tempo, and `--state` then keeps it) and the voice levels,
  `{"want":{"voice":true}}` the levels alone, for every client for the rest of the session; older listeners pass the
  message over. `qv listen` on s3 (`--fast`, a private network namespace): the 77 pointers are the same in the same
  order unasked, with plans asked for and with the voice asked for; asked, a client gets 60 pointers with plans, a plan
  alone and 864 levels, asked for the voice only, 886 levels and no plan.
- **Benches**: `bench-hold`'s 'display' row, designer/calm.py's measures for every row and the display's dim;
  `bench-drift` and the engine replay follow plans and the voice when the tracker plans (`QV_REPLAY_PLAYER` prints each
  level the display gets); `qv replay-log` counts a saved session's messages' excursions as the critique did and how
  today's follower and the display draw them; `QV_M_*` set the display's parameters (README).
- **quran-eg**: the link asks for plans with "Follow tajweed timing" and for the voice level with it, "Hold while you
  are quiet" or "Dim while you are quiet" under 100%, and turns the levels into the same presence in its thread, which
  wakes the app when the voice comes or goes or a silence begins or ends; `motion.rs` carries the same rules on its
  gliders (the pointer's in f64 while plans play: `Glider::step_exact`); the marker plays a Locked place's plan, sets
  the line stop, draws the pointer and the range at fade × dim and asks for frames while a plan flows or the dim moves.
  Tajweed timing holds while you are quiet as the bench row does; "Hold while you are quiet" is its own setting only
  with tajweed timing off. Settings (Voice › Motion): Follow tajweed timing, Hold while you are quiet, Dim while you are
  quiet (100% never), Wait at a word's end once what was heard is older than (550 ms; 0 never), Stay on the line, Leave
  a held letter only when the next is heard, Step back to the word's end; the dim's delay is the fade's at an ayah's
  end. A line there says so when the listener joined sends no plan or no level (an older one). The preview's listener
  plans and sends the level when the settings ask: its Hold scene creeps across the held letter and, with the level, a
  breath inside the ayah holds and dims. Until the gate passes the defaults keep today's pointer (tajweed timing off,
  hold off, dim 100%); the microphone's tooltip says when the voice stands under 25 dB over the room.

**Bench-hold, display row** (QV_X_PLAN=1 with the learned tempo; all readings; personal-b05 / v5 / v8a-avg; brackets:
lead 0.14 s; the player and old-live in the same run). Lead 0.28 s:

| | display | player | old-live |
|---|---|---|---|
| A. held letters a word ahead | 0.6 / 0.6 / 0.6% (0.7 / 0.5 / 0.6) | 0.0-0.2 (0.1-0.3) | 14.1-14.6 (9.0-9.5) |
| B. flow letters a word or more behind | 28.9 / 28.6 / 27.2% (21.2 / 21.0 / 19.6) | 18.5-19.9 (13.3-14.7) | 33.5-34.6 (37.2-38.3) |
| C. sounding behind / mean error | 21.6-23.1 / 0.22-0.24 (15.2-16.7 / 0.16-0.18) | 14.6-15.9 / 0.14-0.15 | 26.5-27.6 / 0.34-0.35 |
| D. next word entered; munfasil left, median | +0.28 / +0.28 / +0.27 s (+0.19 / +0.16 / +0.16); +0.48 s (+0.36) | +0.08 (+0.04); +0.40 | +0.40 (+0.44-0.48) |
| E. last 0.48 s before a stop in the next word; deepest p90 | 0.3-0.4% (0.4-0.6); +0.22-0.23 (+0.24-0.29) | 1.0-1.1; +0.20-0.22 | 14-15; +0.48 |
| E'. pause time 0.25 word into the next word, all; Abdal alone | 2.1 / 3.6 / 3.5% (2.3 / 4.1 / 3.6); 4.7 / 6.0 / 6.0 (5.4 / 7.0 / 6.7) | 1.8-3.5; 5.4 (4.0) | 18-20 (4.4-5.0); 21-26 (4.0) |
| F. moves back over 0.15 word; stalls; mean \|acceleration\| | 0.28-0.44; 0.23-0.33; 8.2 (0.37-0.49; 0.65-0.72; 8.2-8.3) | 0.25-0.49; 11-20; 17-20 | 1.14-1.37; 0.16-0.37; 6.8-7.0 |

Held-letter stalls 0.00-0.04 a minute, dim under 0.9 in 0.16-0.18% of sounding frames, junctions left early 0.75%.
Against the display before the review's fixes: the last 0.48 s before stops less in the next word (v5 1.0 → 0.6% and 0.7
→ 0.4%, v8a-avg 0.7 → 0.3% at 0.28 s), personal-b05's held letters ahead at 0.28 s 0.8 → 0.6%; words entered over 0.3 s
late +0.1-0.2 pt, personal-b05's entry median at 0.14 s +0.16 → +0.19 s (a median between two frames); nothing else over
0.1 pt. What fails: the allowances against the player (letters behind by 6-9 pt, entry by 0.07-0.15 s), the mean error
at 0.28 s, munfasil words left +0.48 s late at 0.28 s (bar 0.45); at 0.14 s the 0.25-word pause share for v5 and v8a-avg
(4.1, 3.6 against 3.1). **Per set**: on Abdal at 0.14 s the display spends 5.4 / 7.0 / 6.7% of pause time 0.25 word or
more into the next word (30 / 39 / 37 of 554 frames) where old-live and the player spend 3.97% (bar 2.78), and its
deepest point p90 is +0.41 / +0.36 for v5 and +0.38 / +0.38 for v8a-avg (bar 0.35); among the reciters one junction of
54 is left early at 0.14 s (the player none) and personal-b05's held letters are 1.09% ahead at 0.14 s (player + 1:
1.02). Abdal's 30 frames (personal-b05) are four pauses: in 036 at 874.7 s (7 frames), 067 at 429.0 s (6) and 283.7 s
(1) the last plan before the pause already had the reader 0.06-0.17 into the next word, and the display, whose voice
counts 0.4 s after each new seq, flowed on where the player stops with the voice band; in 067 at 446.2 s (16) the player
is there too (17). Counting a new seq as the voice not at all (`QV_M_SEQ=0`) brings Abdal's share to 2.9 / 2.7% and the
deepest p90 to +0.18, letters behind +0.5-0.8 pt; `uncross` to 0.7 / 0.0% and +0.09 / +0.08 (moves back 0.90 / 0.81 a
minute, letters behind +1 pt). Neither is the default.

**Closing a new plan's step sooner** (the lag item, personal-b05). An even pace over 0.2 / 0.26 s brings letters behind
within the allowance (0.2 s) but stops dead when it arrives: stalls 2.9-3.6 / 1.8-1.9 a minute (bar 1), mean
|acceleration| 9.0-10.0 (bar 8.6-8.7), junctions left early 1.49% at 0.14 s. Taking a share of the step at the
glide's starting pace (the same total change of speed as the glide, the step's word entered sooner; `QV_M_CATCH`), 80%:
letters behind at 0.28 s 26.8% (bar 22.9), entry +0.24 s (+0.16 at 0.14 s; bars +0.13 / +0.09), |acceleration| 8.69 at
0.28 s, over its bar by 0.003; 50% and 100% (before the review's other fixes): 28.0 / 25.9%, +0.27 / +0.24 s, 8.49 /
8.65, and 1.39 stalls a minute at 0.14 s with 100%. At 80% on the user's dev recording the next word is entered +0.44 s
after the reader (bar +0.45; today's follower +0.60, the display +0.52), two or more words behind 16.6% (bar 13),
long-madd words left early 17.6% (bar 15), in the next word at pauses 30% (bar 25). Off (0): the bench's lag bars still
fail and its |acceleration| is at the bar.

**Drift bench** (no knob → QV_X_PLAN, QV_X_TEMPO; the tracker rows identical for all three, and with no knob every line
as before): display word exact 65.8 → 75.8 / 65.2 → 75.4 / 65.8 → 76.0%, relocation median 1.2 / 1.8 / 1.5 s both ways;
silences run ahead in 11 / 11 / 12 of 24 (10 / 11 / 11 before; bar: under that and at most the tracker's 2 / 5 / 7 + 2):
the 0.4-0.5 s phrase pauses, cut at a word's end, where the plan has already crossed into the next word; pace kept
through masks 50 → 31% and 44 → 32% (v8a-avg 47 → 42; bar base − 5): Drifting no longer runs on.

**The user's recordings** (the engine's replay, personal-b05, lead 0.185 s, QV_X_PLAN and QV_X_TEMPO, no quiet guard:
what a listener asked for plans gives). The dev recording against the designer's alignment pseudo-truth (today's
follower / player / display): munfasil letters a word ahead 28.3 / 0 / 0% (bar 8); two or more words behind 21.7 / 14.1
/ 18.6% (bar 13); next word entered +0.60 / +0.28 / +0.52 s (bar +0.45); long-madd words left over 0.3 s early 59 / 12 /
18% (n 17, bar 15); in the next word at pauses inside ayahs 30 / 30 / 26% (n 23, bar 25). On it and the seven
recordings, today's follower → display: stalls in held letters 0.15 → 0.23 a minute; drawn-word flips 4.23 → 2.04 (half:
2.12); moves back over 0.15 word 6.27 → 2.49; the first place drawn in an ayah's first word in its first half 69 → 66%
(bar 90); drawn words changed inside pauses of 1.2 s 29 → 18, with the quiet guard 16 → 5 (stage 2's result 3); dim
under 0.9 in 1.29% of sounding frames (bar 1). The silences: the presence on the engine's own levels was present in 44%
of the pause interiors (101 s, 73 returns of the voice a minute) and absent in 1.1% of sounding frames with one loud
level bringing it back; with two in a row 23% and 19 returns a minute, but absent in 5.9% of sounding frames (r4 and r5,
a quiet microphone, 21-22%), where a new seq still counts as the voice: on the dev recording the display's lag is
unchanged (two or more words behind 18.7 → 18.6%, entry +0.52 s both). Long mid-ayah pauses (2.5 s or more, the drawn
word not its ayah's last) now dim under 0.6 in 5 of 5 (before 0 of 5; 4 of 6 on the held-out recording, before 2 of 6);
the display's forward travel inside pauses (0.8 s in to 0.2 s before the end) 13.7 → 11.0 words (pauses over 0.3 word 12
→ 11, into a later word 10 → 10; the voice not held 14.3, 12, 12), with the quiet guard 7.5 → 6.3 (7 → 6, 5 → 4; the
voice not held 7.6, 7, 7). A return that ends a silence at once (the presence before) keeps the dim under 0.9 in
sounding frames to 0.11% and never dims a long pause; spans of 0.15 / 0.08 s 1.83 / 1.47%, and the faster way back (τ
0.06 s) 1.29%: a dim that comes in every pause overlaps the start of the next phrase. The held-out recording, once,
knobs frozen: flips 6.31 → 4.61 a minute, moves back 7.35 → 2.82, pause moves 9 → 6, held-letter stalls 0.09 → 0.19 as
on dev; the ayah-start share 49 → 51% not as on dev, seconds ahead in pauses 0.4 → 0.4 s (unchanged; the display before
the fix 3.0 s, 2.6 of them one pause: Locked again with seq 118 after 6 s Paused, its `now` run on into the next word by
its age 7.0 s, played as new).

**Live logs** (`qv replay-log`, which carry no plans: read as a planning listener's other messages). The critique's
count, a pointer message 2 to 6 words ahead of the one before and back within a word of it within two blocks: listen.2-5
(51 min) 0.31 a minute, of which today's follower draws 0.24 a minute (0.83 s out each) and the display 0.24 (0.90 s
each); listen.1 and listen.log (39 min) 0.21 a minute, drawn 0.13 (1.41 s) and 0.18 (1.35 s). Not fewer, not shorter: of
listen.2's and listen.5's 16, seven are Locked steps and two Drifting ones, which the Tentative rule does not touch. Any
drawn excursion (the drawn word two or more ahead and back within a word within 3 s): 2.00 → 1.41 and 1.29 → 1.13 a
minute; flips 3.36 → 2.26, moves back 5.04 → 2.90.

**quran-eg**: unit tests (the follower's rules on its gliders, with the cases that failed on the copy before the review:
a stale plan already in the next word goes on, a goal near word 73,000 is reached within 0.005 word, the line stop holds
against the plan's lead, tajweed timing turned off moves as if no plan had come, the dim follows the level without the
hold, the same seq after a 6 s Paused is no news, a short return does not restart the dim, news in a long silence waits
for the voice; plans and levels parsed and asked for, the presence, a stop on a line's last word with the plan's `now`
on the next line keeping the pointer there; the preview's plans, levels, creep and dim) and the workspace's tests pass
(qcf-glyphs needs its fixture fonts fetched). The two copies against each other (a harness compiling `motion.rs`,
`glide.rs` and `presence.rs` beside `qv_motion`, fed the replays' messages and voice levels of the eight recordings,
quran-eg's levels through its link's presence): the same place to 0.0001 word in all 20,201 frames, the same opacity, no
word entered later (before the review's fixes 7.3% of frames over 0.1 word apart on the bench's messages); with lines of
9 words, none of 87 line changes before the evidence was on the next line (before: 3 of 88). In a private network
namespace under Xvfb with a stand-in listener that plans only when asked: with tajweed timing and the dim it is asked
for plans and the level 0.28 s after joining (with the defaults, nothing), the ring stays at the end of the first line
of page 3 until the listener's word is 2:6:10 on the next, and it dims in the silence and comes back with the voice.

**What the review found, and what changed.**
- quran-eg's copy was not the benched follower: freshness was judged at its glide and its place was f32 (the pointer
  stalled 0.03-0.07 word short near the Quran's end). Ported (`Running::at_plan`, `Glider::step_exact`); the copies now
  draw the same.
- The line stop was `stop.max(base)`, so a plan whose `now` was past the line's end crossed early. Now the stop itself.
- Tajweed timing turned off kept the plans' rules. Now dropped (`forget_plans`).
- The dim worked only with the hold on. Now it follows the level alone; tajweed timing holds as the bench did.
- A seq re-sent after a long Paused played as new (the held-out regression). Now no news.
- No setting could make a listener plan: plans and levels came only with QV_X_PLAN. Now a client asks.
- The presence did not see the user's silences (one frame of noise brought the voice back and restarted the dim's delay;
  every new seq counted as the voice). Two levels in a row now, the silence's end waits for a span, news in a long
  silence waits, the seq counts only in short gaps. Found on the way: with news held in a silence, a far jump was pulled
  back to the place the first news had found, and letting the hold go fed its jump forward.
- The live-log line was judged on the implementer's own count; on the critique's it does not pass (above). Abdal's
  pauses at 0.14 s are now reported per set (above). Closing a new plan's step sooner was built and judged (above).

**Where it stands.** The display follows held letters (0.6% of their frames a word ahead against 14%), stops and the
calm as before the review, now draws the same in quran-eg, keeps a line until the reader is heard on the next, and in
the user's silences dims (long pauses 5 of 5) and moves less (forward travel in pauses −20%, with the quiet guard 5
drawn word changes against today's 16). It fails on lag against the player and on the dev recording's lag lines (entry
+0.52 s; the catch-up reaches +0.44 s but not the bench's bars), on Abdal's pauses at 0.14 s, on the drift bench's
phrase pauses and pace, on the ayah-start share, on the live logs' excursions, and the dim now overlaps the next
phrase's start (1.29% of sounding frames, bar 1). Off: quran-eg's settings keep today's pointer; with "Follow tajweed
timing" a listener of this build sends plans and levels for the user's A/B. Next: a catch-up within the calm bars, and
the pause after an unheld last letter (a new seq's voice window, `uncross`).

## 36. The calibration and timing build as one: gates, results, what is on *(21 Nov, ~12:00)*

The user's requests of 20 Nov (a few lines' delay before the place is found; the pointer running on through ghunnah,
madd and shaddah; "when audio is quiet ... it just keep on moving"; calibration that follows pitch, tempo and volume;
the tajweed colours as timing) had two designs, the self-calibration review's layers and the timed-drift plan, each
critiqued by Fable and by a skeptic. Merged, they became four stages in this order: the first find (§32), cheap and
independent of the rest; silence made safe before any blank offset (§33: an offset turns a raised room into phones, 26
pause moves at a fixed 3.0 on v8a-avg), with the timing kinds and the reader's tempo; the plan in the tracker and the
protocol (§34) before a display draws it (§35).

The rules for all four: every change sits behind a knob or setting that stays off until its stage passes a gate written
beforehand, on dev data only (Abdal dev; the scenario, drift and amateur dev benches; the user's recordings;
`--set test` never ran, the held-out recording ran once); the reviews corrected two of its measures (stage 1's
first-find scorer, and the first lock counted as the first right one). With the knobs off the identity set (the guards
of v5, v8a-avg and personal-b05, amateur dev ×3, the bench with the page 300 ayahs away, eval-pointer with the page, the
21 traced replays) equals the build each stage started from byte for byte; the one difference, inside stage 3, is the
closing-formula fix another session made meanwhile (§34). Each stage was reviewed, and what its review found was fixed
and measured again.

| stage | its best numbers | where its gate failed | state |
|---|---|---|---|
| 1. first find (§32) | wrong word shown before the first right lock 10.9 → 3.3 s; relocation with the right page 1.5–2.3 → 1.4 s | onset → first right word Locked 2.62 → 2.73 s; h1a and h1b never found; page 300 ayahs away −2.0 pt; ayah starts shown in a word's second half 14 → 3 of 36 at lead 0, 18 → 7 of 35 at 0.185 s (bar 5%) | off |
| 2a. quiet guard (§33) | personal-b05: pause moves 17 → 3, Drifting there 4.2 → 0 s (stepped level 10.6 → 0), loud noise within 2 words, pro guards held | amateur dev −1.7 / −1.4 pt (bar −0.5); v8a-avg at a fixed 3.0: 25 pause moves (bar 13) | off |
| 2b. measured blank offset | amateur dev +5.2 / +4.5 pt; pitch, tempo and level copies 0.93–1.00 of their original | words elsewhere 13 / 28 (bars 8, 20); the first right lock no sooner (10.56 s); more false locks in music and voices (and reversed speech, v8a-avg); more silences run ahead; a remembered d near 0 delays r4 1.9 s | off |
| 2c. timing kinds | equal an independent reading of the tags; the rest of the reference unchanged | passed | in data/ref.json |
| 2d. the reader's tempo | the beat within 4% at Abdal's and the user's pace, slower copies within 10% | faster copies 14–18% high (bar 10) | off; on with plans |
| 3. the plan (§34) | held letters run past in 0–0.3% of their frames (old-live 9–15%); next word entered +0.04–0.08 s (+0.40–0.48); the last 0.48 s before a stop 1% in the next word (11–15%) | one restart in 21 moves forward before the next message; frames stepping back for v5 and v8a-avg; 2 words entered in the user's pauses with the quiet guard on | off; the lead at holds off; the ghunnah window off with the stage (it passed its own criteria); Paused at holds dropped |
| 4. the display (§35) | held letters a word ahead 0.6% (14%); the user's recordings: flips 4.23 → 2.04 and moves back 6.27 → 2.49 a minute, word changes in pauses 29 → 18 (with the quiet guard 16 → 5); quran-eg draws as qv-motion to 0.0001 word | next word entered +0.27–0.28 s against the player's +0.08 (bar +0.13); the dev recording +0.52 s (bar +0.45) and 19% two words behind (bar 13); Abdal's pauses at 0.14 s; the drift bench's silences and pace; ayah starts drawn in the first half 66% (bar 90); dim in 1.29% of sounding frames (bar 1); live-log excursions unchanged | quran-eg's defaults draw today's pointer |

**What is on.** Nothing that changes what the tracker says or how the pointer is drawn. Live, as additions that cost
nothing until asked for: the timing kinds in data/ref.json (read only by plans and by knobs that stay off); quran-eg's
`"by":"reader"` on the words on screen; `{"want":{"plans":..,"voice":..}}`, with which a client asks `qv listen` for
plans (the reader's tempo then learned and kept in `--state`) and the voice level, and which older listeners pass over;
the `replan` and `voice` messages, which older clients pass over; Voice › Motion's settings, whose defaults ask for
nothing. By its own criteria the ghunnah window passed; the letter rule and the quiet guard are the nearest misses.

**Left to the user's eyes** (§35's last gate), by settings on one listener of this build: tajweed timing on and off, the
wait at stale word ends (550 / 800 ms / off), strict or timed release, dim 35% / 100%, step back on and off. The quiet
guard is reached only through the environment quran-eg starts `qv listen` in (`QV_X_QUIET=1 QV_X_LEVEL_HOLD=0.02`), and
§34 found the plan fit for use only with it. Every gate's personal model was runs/personal-b05; the listener has run
runs/personal-p1 since 21 Nov ~08:50, which no stage measured.

**The final tree**: qv-track's 62 tests, qv-motion's 29, qv-audio's 9, qv-text's 2 and quran-eg's 289 (qcf-glyphs, which
needs its fixture fonts, left out) pass; qv-web and qv-ext, which the build did not touch, compile for wasm32.

**Next**, from the failures: the first place decided by evidence, a page-restricted alignment of the phones since the
onset scored against the rest of the Quran (§32); a test that a sound is recitation before the offset learns from it or
the filter follows its phones in a pause (v8a-avg's room locks; music, voices), and the quiet rules' amateur cost taken
apart rule by rule (§33); beat samples finer than a frame, for faster readers; the plan's repeat slice; a catch-up
within the calm bars, and the pause after an unheld last letter (§34, §35). Deferred by the plan: background
self-enrollment (it needs 2b's offset and the state file, and a new held-out recording: 1795167028 and 1795171031 are
spent); the mel-axis warp in training; the reference fixes that change what the tracker reads (waw al-jamāʿa's madd, the
muqattaʿat names, 72 words of waw and dagger alif phonemized without the w); held letters placed by the glyphs' colour
runs; pointing at a surah's basmala line.

## 37. Run E: noise where far microphones lose speech, half the utterances at their own pace, a seeded resume *(21 Nov; built, not run)*

Fable's design for the run after D. Run D was cut by a Colab disconnect at step 2000; davg, the mean of its checkpoints
1000/1500/2000 (md5 11fa63f7), is the new generic base and run E's start. Far-microphone and phone robustness first, then
the cold start (davg's first lock on 2:1 takes 7.5–8.1 s against v8d-avg's 0.9–4.4), then the pace mixture; a fixed seed
and a schedule by step, so a run cut by Colab resumes where it was.

**What the far-microphone analysis found** (its numbers, not measured again here).
- The user's far and quiet sessions miss on noise in 1.2–3.4 kHz: speech over floor there is 7.8 dB in r4, 11 in r5, 16
  in k1, 19.5 in s1 (tlog median 22.1). Their recordings have no reverb and no clipping, and their EQ alone costs
  nothing (CTC loss per unit 1.68–1.73 against 1.716 on the good cuts), so run E does no reverb, codec, low-cut or EQ
  work.
- `room_augment`'s noise teaches nothing: at 5–20 dB the loss stays at 1.51–1.68. It is dark (18–74% of its power under
  500 Hz; white and pink noise through the fbank's pre-emphasis have 0.1–1%, the recordings' own floors 0.4–20%) and
  smooth (power jittered by ±40%, where recorded noise varies as Exp(1) in the low bands). Real pink frames at 8 dB cost
  2.34. It never reaches tlog (82% of the planned hours).
- VTLP warps the whole mel axis, so 4.8–5.9 kHz is read from the bins above the band limit. Level-matched, those bins
  sit far off the scale for quiet clips; `room_augment` sets its noise by them and buries 10.5% of the room-augmented
  studio clips under a +3 wall that keeps its labels, and half of all clips gain energy at 4.8–5.9 kHz.
- Shard 00050 is limited by its labels (53% of its clips in a bad mode; 54 of 60 unexplained bad clips match nothing in
  the Quran): its gate is non-regression only. Run D fetched about 35 of 73 phone shards (curl failed without a trace),
  and the shards follow surah order, so whole surah ranges had no phone voice.
- 13–33% of r4's gap and 37–58% of s1's stay after matched channel and noise (soft, breathy reading): the personal
  model's part.

**The knobs** (each off by default; run E's values).
- `--mic-noise 0.5,5,20`: half of the utterances of every source, tlog and learners included, get stationary noise that
  brings them down to a 1.2–3.4 kHz contrast drawn from 5–20 dB, on the analysis' own scale (`contrast`: speech rows
  against floor rows; r4 7.8, s1 19.5, tlog median 22.1 and 5th percentile 8.6), found by bisection; an utterance
  already under its draw gets next to none: it is a real noisy example as it is, and a draw relative to the clip's own
  contrast would push 10–19% of the phone items under 5 dB. Two thirds of the draws are 5–15 dB, 19% under r4's level
  and none under 5 dB, where consonants vanish while the labels stay (davg on 240 recognised dev clips: 20% of the units
  wrong clean, 29% at 7.8 dB, 39% at 5 dB, where 14% of the clips are past 60%). The top is 20, not 25: a draw over 20
  does nothing to most phone clips (median 22.1) and costs davg 0.03 nats where it lands; with it 35% of the phone items
  change by 3 dB or more and 20% are brought under 12 dB (31% and 16% with 25). The analysis' table of noise costs "at
  8 and 19.5 dB" used the whole voice band's contrast: on this scale those clips are at 3.5 and 10 dB. A band SNR (speech's 1.2–3.4 kHz power over the noise's, the first
  build's measure) lands lower on phone clips, whose own floor is part of their speech level: 80% of the noised tlog
  items in 5–15 dB, 6% under 5. The noise is made as a waveform from uniform white noise (pink: one-pole sections every
  3x from 8 Hz with a zero √3 above each, within 0.8 dB of 1/f; brown, fan, hiss and hum with `noise_shape`'s kinds and
  draws) and passed through the features' own front end (`to_16k`'s band limit, then the fbank), so its spectrum, band
  edge and fluctuation are a recording's. Its level drifts by up to ±0.35 nats; it goes through `room_augment`'s device
  when the item has one (its response, nothing from its cutoff up) and adds to the power of every bin with no ceiling:
  noise only adds power, and a +3 ceiling turned loud noise into constant rows. No brighter kind: the user's floors look
  30–290 times stronger above 3.4 kHz than in 1.2–3.4 kHz only as a mean over the quietest frames, 2–8% of which are
  sibilants and breaths next to speech; the median floor frame has 0.5–0.9 times, darker than every kind (1.1 to 3.4: pink
  1.9, hiss 3.4; phone floors 1.3). Bin 72 at z +5 to +7 in the user's pauses is the empty top band lifted by the level
  match (the f32 floor alone gives +3.5 to +6.0 there), which no noise kind makes: it belongs to the deferred change to
  the bins above 5.9 kHz, below. The noise comes after VTLP and `room_augment`
  and before the gain, and with `--level-match` every noised utterance is level-matched again (noise had left augmented
  clips a median 7.6 dB louder than the listener would). Half of the clips stay clean for Abdal and the onsets.
- `--vtlp-inband`: VTLP moves only the bins under 5.9 kHz, read from under it. A bug fix behind a flag for the identity
  tests and enroll; the default flips once run E passes.
- `--tempo 0.8,2.0 --tempo-keep 0.3`: one draw per utterance, 30% at 1.0x and the rest even over 0.8–2.0x. The items
  `--tempo-keep-words` keeps (11% of the studio and 23% of the phone items: 46% of phone clips have at most 5 words) and
  those the fit check sends back to 1.0x (14% of the phone draws over 1.75x) come on top: on the local shards 38% / 49%
  at 1.0x, 31% / 24% faster than 1.4x and 13% / 10% faster than 1.75x (studio / phone), about a half, a quarter and a
  tenth for the run (run D drew 0.7–2.0 evenly: 46% over 1.4x; `--tempo-keep 0.5` gave 62% at 1.0x and 7.5% over 1.75x).
  Fast reading at the Abdal-safe offset 2.0 without davg's loss at 1.0x.
- `--tempo-keep-words 5`: an item whose first labelled utterance has at most 5 words and nothing heard before it stays
  at 1.0x. That is every opening (2:1 is one word of 6.6–14.5 s, so a rule by duration would miss it), alone or as the
  whole prefix of its ayah 2, which had left 4–5% of the openings' labelled appearances stretched; short ayahs after a
  heard tail still get fast copies. Words come from the reference, per utterance.
- `--seed 5`: the backend is seeded before each step's forward (dropout), each step's attention masks, each epoch's plan
  and each batch's augmentation draw from streams of (seed, purpose, index), and every checkpoint keeps the model and
  the AdamW state of its step (ckpt-<step>.bpk; optim-<step>.bpk, 85 MB, the two latest kept). A resume reads the step
  file and then the files named for that step, so a run cut while saving, or a Drive folder that lost its last uploads,
  resumes from one whole checkpoint or stops on the missing file, never from a mix. A step file without its model is an
  error for every run (it had trained from random weights). A resume plans and skips the batches before its step, so it
  continues the epoch. On CUDA expect close repeats, not exact ones.
- The onset line ends with insertions per onset and first units substituted, per reciter; the fields before them parse
  as they did.
- Run E passes `--steps 3600` and no `--anneal-hours`: the rate is a function of the step (2% of the peak at 3600), and
  `--max-hours 3.4` is only a session's stop. The model is the mean of checkpoints 2700–3600.
- Data (`scripts/colab/run-e.sh`): every download logged with its HTTP code, bytes and speed, checked against the
  listing's size and fetched twice more if missing, and no training on fewer than 73 phone shards; all 73 at every 2nd
  row (about 455 h, 327 h after the pace filter: run D's volume with every surah); letter-only openings (2:1 and the
  like, 42:2) get a pace window of 0.10–1.5 s per unit (the old one dropped 173 of the 204 in the local shards, the new
  one 18). Professional and dev features are cached in Drive by the key of what prep reads; runs/e must carry this run's
  run.json and the first start's manifest (features and pace filter), or the script refuses to resume.
- The script does not trust Drive: a write reaches it after the runtime is gone only if it was flushed (`build` and
  `cache` end by saying to run `drive.flush_and_unmount()`), so the binary's .ok holds its sha256 and every start
  compares the cached features with their .ok counts; it checks room for the stage and the trash its replaced files
  leave, and that a rename over a file works. The binary's key is what the build reads, so a script or doc fix keeps it.
  A resume checks its step's files before the 35 minutes of phone prep, and a session at step 3600 only averages and
  scores. A guard that cannot score says so and runs again next session; the step-2100 guard measures the onsets on the
  mean of 1500–2100 with `--onset-only`. A trainer that fails is staged with the end of train.out, not as a time stop.
- Not in run E: a blank prior (§21.1's bonus failed; a prior moves the 2.0/2.5/3.0 grid every baseline is paired on, and
  the offset can be baked afterwards) and zeroing the bins above 5.9 kHz (0.11–0.15 nats on the user's cuts, but it
  needs the same change at inference and would invalidate the frozen evaluation binaries).

**Checked before any GPU time** (CPU, flex).
- With every new knob at its default, run D's batches hash as before (FNV over audio, lengths, targets, loss starts,
  clips and the stream after each batch; with mixing and with the legacy context step, room augmentation, mumbling,
  level matching, tempo 0.7–2.0; recorded before the change). VTLP without its option equals the old code bit for bit.
- Seeded resume: 50 steps straight against a run resumed at step 25 from ckpt-25 and optim-25 alone: model.bpk and
  ckpt-50 byte-identical, the same logged loss and evaluations. A step file without ckpt-<step>, optim-<step> or
  (unseeded) model.bpk stops the run with an error.
- The VTLP walls in Rust: 87 of 200 synthetic quiet-heavy studio clips warped by 1.12 over the whole axis come out of
  `room_augment` as walls (voice-band p10 and p95 within 6 dB), none warped in band.
- The noise is the hard kind. Front-end pink rows mixed into the 240 recognised dev clips at the analysis' voice-band
  contrast cost davg 1.65 / 0.97 nats per unit at 8 / 19.5 dB (clean 0.82; the analysis' real pink frames 1.61 / 0.96;
  the first build's Gamma(K) rows of a spectrum 1.24 / 0.89, what the smooth noise costs); run E's random kinds 1.67 /
  0.97. Their fluctuation is real pink's: K 1.0–2.1 at 310–2760 Hz (real 1.1–2.4), correlation with the next band
  0.74–0.37 (0.70–0.32), with the next frame 0.17–0.24 (0.15–0.18). Rows made band by band missed exactly that: the
  fbank correlates neighbouring bands (0.25–0.71), hardly frames (0.13–0.20), and its K under 1.6 kHz is 1.3–1.7, not 1.
  `mic_noise` lands the 240 clips on the contrast asked for (medians 5.0 / 7.8 / 12.0 / 15.0 / 20.0 dB, measured as the
  analysis measures it), where davg loses 1.42 / 1.09 / 0.92 / 0.88 / 0.85.
- The band edge is a recording's: in noise-dominated frames bin 71 sits 0.88 nats under bin 70 (the user's quiet frames
  0.97–1.09, phone floors 0.78; the first build's 0.0, before a 46 dB drop to bin 72), and bin 72, which the first build
  left at the floor, carries the noise as the front end passes it. No noised studio or phone clip has a bin held at one
  value over a quarter of its frames; values over +3 in a quarter of the frames appear in bins 0–1 of 12% of the clips
  at 5 dB, as in 10% of clean phone clips.
- The Colab script on a mock (fake Hugging Face, Drive and qv): build, cache, a first session cut at a time stop, a
  resume on a fresh VM to the post, a session at step 3600, and the failures above (a feature file or binary that never
  reached Drive, a full Drive, a missing optimizer state, a trainer that fails at resume or crashes, scoring or onsets
  failing beside the trainer, a failing step of the script, a guard stop) each stop or carry on as described, with a
  stage line.

## 38. Run F: pauses asked to be blank, long gaps and breaths, 160 ms chunks beside 320 ms *(22 Nov; built, not run)*

Live, the follower runs ahead in the reader's pauses: on the user's recordings run E's listener locks the next ayah's
first word during the breath before it (12 Locked reports inside pauses of 1.2 s or more; pause creep 24). The app-side
gates cannot stop it without losing real words (§33's quiet guard failed its amateur gate), and the onset jump fires on
the first confident phone after a breath (§26). A design review found the cause in training.

**The cause.**
- Run E passes no `--free-edges` (scripts/kaggle/run-e.sh), so every item is strict: `Layout::model_frames` returns one
  clip `from..n` and `own_ctc` asks for blank only outside clips, so no pause frame was ever asked to be blank. With
  `--context 0.4,2,6` the gaps of 0.2-1.6 s sit inside the CTC stretch, where the next ayah's first units emitted early
  are a legal alignment, as they are in the post pause.
- A pause is never a breath: `Silence` is the clip's quietest stretch, and `mic_noise` fills it with noise that nothing
  labels blank.
- Free edges made phone clips' pauses blank in v8c, but they also taught units on edge noise (pause moves on the user's
  recordings 31/14 against v8a-avg's 2/1; v8d without them 2/0), so run F keeps the items strict and adds the blank cost
  beside their stretch.

**Reproduced offline** (`qv train --pause-stats 1000,200`: a model streaming 8/8 on batches 1000-1199 of seed 6, made as
run F makes them, which no run below trains on; the local shards: data/feats-c's 16 professional shards twice, 27 phone
shards and dev 68, run E's pace filter; 4,045 items). Run E's average hears a unit likelier than blank on 0.29% of the
165,495 frames run F asks to be blank: 0.41% in the last 0.48 s before a clip, 0.28% earlier, 0.23% after the utterance;
the mean P(non-blank) there is 3.25%, and 8.0% of the 2,890 items with pauses have such a frame. Per frame it is small,
per pause it is one in twelve, and the most where the next ayah starts, where one confident phone moves the pointer. On
run E's own pauses (its flags with the ranges computed: no long gaps or breaths, post pauses up to 1 s; 4,403 items, 13.3
blank frames per item) it is 0.35% of 58,557 frames, 0.43% before a clip and 5.5% of the items: the bug is there in the
pauses run E trained on, not only in run F's longer ones.

**The knobs** (each off by default; run F's values). With every one at its default the batches are run E's bit for bit.
- `--pause-blank 1.0,4`: a strict item keeps its one CTC stretch, and beside it each model frame its pauses own
  (`Batch::blank`: the frames whose input window, feature frames 4k..4k+7 through the item's tempo, lies inside a pause:
  `Layout.parts`' pauses with the free branch's k0/k1 arithmetic) adds W = 1.0 times the free-edge pauses' blank cost,
  -log p(blank), all but the first M = 4 (160 ms) after a labelled clip, so a late last unit is not punished. A gap after
  an unlabelled tail skips nothing: the CTC already forbids the tail's units there. Free-edge items are unchanged. With
  it on, the tempo fit check reads a strict item clip by clip, as a free one, so no stretched clip has to put units into
  its pauses. The loss logged per unit includes the blank cost, and each step line adds `pause x%`: the share of those
  frames where a unit was likelier than blank.
- `--gap-long 0.3,160,400,0.1,400,800`: one more draw per gap puts 30% of the gaps at 1.6-4 s and 10% at 4-8 s; 60% stay
  at `--gap`'s 0.2-1.6 s. A whole pair must still fit in 30 s with its gap, so a few long-gap pairs become tails. 17.6%
  of the items have a gap of 1.6 s or more (run E 0.4%).
- `--edge-pause 0.5,300` (run E 100): post pauses of up to 3 s after the ayah's end (a breath, then the floor to the end,
  all asked to be blank), and pre pauses as long.
- `--breath 0.5`, per gap after a prefix and per post pause, never in a pre pause, which follows no speech: a breath
  0.1-0.6 s after the speech before it, 0.25-0.9 s long and cut to its pause (none where 0.25 s does not fit), and in a
  quarter of the gaps of 1.5 s or more that got one a second, 0.25-0.5 s long, in the gap's last 0.5 s, where the frames
  are asked to be blank up to the next clip's first owned frame. Each is white noise through the features' own front end
  (`noise_wave`, `fbank_power`) with its mean spectrum set against the front end's own for white noise: band power per mel
  bin rising 6 dB/oct up to a peak drawn in 1.0-2.5 kHz and falling 3 dB/oct above it, the front end's band edge kept; a
  raised-cosine attack of 60-150 ms and decay of 100-250 ms, shortened together on short breaths; and, where the envelope
  is whole, 1.2-3.4 kHz power 6-22 dB (uniform) under the clip's speech in that band (the mean over the louder half of
  its frames, ranked as `Silence::of` ranks them). It is added to the pause rows' power right after the item is
  assembled, before tempo, VTLP, `room_augment` (whose device curve and cutoff, the item's channel when it has one, reach
  the breath as they reach the rest) and `mic_noise`. Augmented batches only: evaluation and the onset metric keep plain
  pauses. 34.6% of the items have one.
- `--chunks 4,8 --lefts 8,16` (the user's wish for less lag): each streaming step draws a chunk and a left context, so
  run F trains 160 ms chunks beside 320 ms ones, and the listener can later run at 160 ms (mean wait 160 -> 80 ms). The
  gates stay measured at chunk 8, today's runtime: `Listener.chunk` is 8 in crates/qv/src/infer.rs and stays so; a
  runtime switch comes after training, with the hand-written runtime checked at chunk 4 then. As an extra measurement
  after the run, `--eval-chunk 4,16` (chunk 4 with 16 chunks of left context: the same 2.56 s as 8/8) scores dev PER and
  the onset metric there against 8/8.
- Unchanged from run E: `--mic-noise 0.5,5,20` and the rest of its recipe; no pause token, no blank prior,
  `--delay-penalty 0`, nothing inserted inside an utterance.
- Tools: `--pause-stats FROM,N` (above); `--eval-chunk CHUNK,LEFT` for `--score-out`, `--onset-only` and
  `--pause-stats` (default 8,8; the evaluations during training keep theirs; the onset line names its chunk).

**Recipe** (scripts/kaggle/run-f.sh: run E's script with these changes). From run E's average (md5 895f986e), `--seed 6
--steps 3000 --lr 1.5e-4 --warmup 200`, the rate by step (3.7e-5 at step 2100, 3e-6 at 3000), `--eval-every 300
--keep-ckpts`, run E's data (16 professional shards, all 73 phone shards at every 2nd row, dev 50 and 68, the pace
filter), the guards at steps 900 and 2100 as run E's. The model is the mean of checkpoints 2100-3000. After it: dev PER
and head at 8/8 and on the fast dev set, the pause statistic on batches 3000-3199 (which the run never trains on) for
run E's average and run F's, and dev PER, head and the onset metric at chunk 4 / left 16 against 8/8, with run E's
average at 4/16 (it never trained at chunk 4). About 1.4 h of T4 at run E's 1.65 s/step (the batches keep their 32,000
frames; 8% fewer items per batch, the rest pauses) and about 1 h of fetch and prep.

**Checked before any GPU time** (CPU, flex).
- With every new knob at its default, run D's golden (`batches_replay_run_d`) and run E's (`batches_replay_run_e`: run
  E's recipe through the seeded loader, augmented and not, recorded before any of this) hold.
- `strict_pauses_are_blank_ranges`: planned tails, whole pairs, pre and post pauses at 0.8x, 1.0x and 2.0x: every frame of
  `Batch::blank` hears only a pause (its input window through the stretch), no clip, and starts M frames after the first
  frame that no longer hears a labelled clip before it; at 1.0x and 2.0x the ranges are every frame a pause owns past the
  skip. `planned_items_are_built_as_planned` checks the same on every planned item of its corpus and none for free items.
  `strict_pauses_add_weighted_blank`: the loss is the stretch's CTC plus W times the blank cost over the ranges, per unit
  and item, the gradient its own (central differences), and without ranges the stretch's CTC alone.
  `breath_rows_are_shaped` and `breaths_are_placed_in_pauses`: the slopes over an octave on either side of the peak
  (5-7 dB below, 2-4 dB above), the peak within 15% of the one drawn, the bins above the band edge 20 dB or more under
  it, the band power asked for, the envelope exactly the raised cosines; breaths only in gaps and post pauses, at the
  offsets and lengths drawn, the first in half the pauses they fit in, a second in a quarter of the long gaps, the loudest
  row's 1.2-3.4 kHz power within 3 dB of the level drawn under the speech, every other row bit for bit untouched, no bin
  of a breath held at one value in a quarter of its frames, none in unaugmented batches.
- 50 steps on CPU from run E's average on the local shards with run F's flags, but `--max-frames 16000`: at 32,000 the
  run reached 7.1 GB in its first minute and earlyoom stopped it (the desktop holds about 7 GB). 1.8 s/step (70x
  realtime), 131 s with two evaluations, 4.1 GB at most. On the same 200 batches as above the pause statistic falls from
  0.29% to 0.17% of the frames (before a clip 0.41% -> 0.22%, earlier 0.28% -> 0.18%, after the utterance 0.23% -> 0.13%),
  the mean P(non-blank) from 3.25% to 1.72%, the items with such a frame from 8.0% to 4.4%. The same 50 steps without
  `--pause-blank` (long gaps and breaths under the CTC stretch alone) reach 0.22%, 0.32% before a clip, 2.47% and 6.2%:
  the blank cost doubles the fall. Nothing is lost for it: dev 68 at 8/8 PER 56.23 -> 56.19, head 32.2 -> 32.4 (4,969
  clips), and the onset metric (200 onsets) after a 0.8 s pause 21.5% first units deleted before and after (Khaalid 10.9%
  both, del:ins 2.38 -> 2.46). At chunk 4 / left 16 run E's average scores PER 56.40, head 30.7, the 50-step model 56.34
  and 30.6.
- Seeded resume: the 50 steps straight against a run resumed at step 25 from ckpt-25 and optim-25 alone: ckpt-50 and
  model.bpk byte-identical, the same logged loss and pause share.
- `cargo test --release -p qv -p qv-track` passes (qv 37, qv-track 66); `cargo clippy -p qv --all-targets` is clean (the
  crate's 17 earlier findings fixed without changing behaviour; `room_augment`'s 6.283 and 3.1416 are allowed, not
  replaced, so earlier runs' batches replay).

**Gates** (local, after the run, at chunk 8): amateur dev at least run E's - 0.5 with the interval's low end above -1.0;
Abdal at least 95.9 at offsets 2.0, 2.5 and 3.0; the first lock on 2:1 within 1.5 s; pause creep on the user's
recordings 24 -> 8 or less (Locked 12 -> 3 or less); r4's first lock within 18.6 s. The chunk-4 numbers are measured, not
gated.

**The personal fine-tune.** `qv enroll` trains through `make_batch` but sets no `Mixing` (its argv has no `--context`,
`--concat` or `--edge-pause`): no planned pause and no blank cost, its readings' own edges under the strict stretch, so a
personal model made from run F can unlearn the blank pauses. `qv enroll --pauses` (off) adds run F's pause flags to its
fine-tune (`enroll::RUN_F_PAUSES`); the personal recipe the user's models came from (the scratchpad's arm.sh, u5's
recipe at a tempo range) needs the same flags. Both are for after run F passes.

**Before launch** (the user's OK first). The dataset folder: `scripts/colab/bundle.sh data/kaggle/run-f/dataset
runs/run-e-avg scripts/kaggle/run-f.sh .` (checked into the scratchpad: no file of data/ or runs/ in the source tarball,
the model at the root), its dataset-metadata.json and the kernel folder as run-f.sh's header gives them, made right
before pushing so the tarball is the tree that is pushed. The CUDA binary: run E's (bc2880bf2dab) does not fit this
source (key 88c7cc9a7ab5 for the tree as it is now; any change under Cargo files, crates or vendor changes it);
`scripts/colab/run-e.sh build` on a CPU runtime makes one under the same key, else run-f.sh builds it on the GPU
session's clock.

## 39. The next ayah after a pause needs the model's evidence *(22 Nov; built, on)*

On the user's 7 recordings P2 reported the next ayah's first word Locked at confidence ≈1.00 inside the reader's
breaths (`creep.py`: 11 Locked new words in pauses with this tree, 12 with the frozen bin-fast). A temporary per-frame
print of the tracker (not kept) shows that the onset jump moves nothing there: it is the display's anticipation.
- s1: Paused on 2:239:15 from 30.64 s; at 35.96 the energy VAD fires with no phone (peak 0.01): the state turns Locked and
  the anticipation shows 2:240:1, with the filter's confidence in 2:239:15. The top stays on 2:239:15 until 37.60, and the
  reader restarts 2:239 ("fa-in", 37.52). The onset jump fired at 36.08 on an 'a' at 0.31 and landed nothing.
- s3: 2 s of room the VAD calls voice (32.32 s, no phone above 0.09): the anticipation shows 2:240:1, the no-evidence push
  (its ramp counted from a phone 2.6 s old, at full strength at once) makes it Drifting, the display flips back to
  2:239:15, and the decaying q walks the filter into 2:240:1-2, which s3 never reads.
- s2 35.44, r5 49.72, k1 29.80: a 0.2 s dip inside the ayah's last word (before its "-ūn", a sakt) counts as the pause,
  and the word's own phones fire the anticipation: the next ayah is shown while the reader finishes the word, then flips
  back in the real pause (the Paused new words).
- 8 of the 11 Locked reports are the anticipation; the other 3 (r5 33.60, 45.44; k2 169.92) are the filter's steps on
  confident phones of a quiet reader inside what the energy rule calls a pause.

**Built** (`QV_X_END_WAIT`, on; `=0` restores the build before, byte for byte on the seven traces and amateur dev):
- After Paused on an ayah's last word, until the first phone above 0.3 and while the top is on that word, sound is still
  the pause: shown Paused, no no-evidence drift (q does not decay, no blind push). The forward step is untouched, so the
  filter still steps on evidence (freezing it as well changed nothing measured).
- The anticipation needs a phone: one of the next word's first three positions, or any other while the energy VAD hears
  voice. One of the paused word's remaining units keeps the wait, and so does any other in near silence (a held sound's
  tail). The opening phone alone (the quiet guard's rule) cost amateur dev −0.5 [−0.9, −0.1]: on voices the model
  barely hears, the first phones are misheard.
- An ayah start shown so stays through a pause (its 150 frames counted on Locked frames), instead of flipping back.

**Measures** (this tree with the knob off → on):

| | off | on |
|---|---|---|
| user's 7 recordings, P2: new words in pauses (Locked / Drifting / Paused / Tentative) | 11 / 5 / 4 / 2 | 4 / 0 / 0 / 2 |
| words shown Locked in / out of the passage, first locks | 434 / 8 | 431 / 8, first locks identical |
| P2: Abdal exact (ahead, jumps) / scenario bench / drift bench word | 96.30 (2.56, 2) / 93.9 / 87.9 | 96.64 (2.20, 2) / 93.8 / 88.1 |
| run E at 2.0: Abdal / scenario bench / 2:1 first lock K, A, M | 96.38 / 94.0 / 0.9, 1.2, 1.5 s | 96.77 / 94.0 / 0.9, 1.2, 1.5 s |
| amateur dev ×3 visible, run E at 2.0: ayah-correct / transition lag | 46.6 / 0.62 s | 46.4 (−0.2 [−0.4, +0.1]) / 0.64 s |

The three words fewer in the passage are s3's two of 2:240 and r4's 57:3:1, now reported in the same 320 ms block as
57:3:2. The amateur loss is readers whose next ayah the model hears as vowels at 0.2-0.3: the old rule showed it at
their first sound. Tests: a breath at an ayah's end moves nothing; the next ayah is followed as fast as before, with or
without a breath before its first phone; the last word's own tail after a dip keeps the wait; the quiet room with the
wait and no guard; a breath at an ayah's end in the lockstep stream. `cargo clippy -p qv-track --all-targets` is clean:
its nine findings from newer lints (`is_multiple_of`, collapsible `if`s, two negated float comparisons) are rewritten
without changing behaviour (the lockstep, the seven traces and amateur dev identical).

**Left**: s1 37.12 (in the breath before the restart the model hears weak 'w' and 'a', the filter splits 2:239:15 and
2:240:1, and the word mass shows 2:240:1); when the first phone moves the filter into the next word, the word mass still
shows the old one for ~5 frames, as before (showing the top's word there gained 0.1 on the scenario bench and nothing
else, not kept); readers the model barely hears.
