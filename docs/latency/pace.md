# Pace: census, A1's pace weakness, reciter-coherent pace curriculum (28 Nov 2026)

The user's idea (28 Nov): train slow recitation first, then faster, adaptively (speed up; if error on the current pace
level passes a threshold, slow down a bit, then speed up again), and let the model/tracker tell the pace (tahqiq,
tadwir, hadr; murattal/mujawwad). First step: group the training data by pace and by any other grouping that matters.
Constraint added mid-run: **"dont mix reciters too much, batching is ok"**. Design only: no source edits, no builds, no
Kaggle pushes, nothing run. W = `/tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad/pace`,
TREE = `/home/q4t/Code/rust/qv-gpu`, A1 = gb:c8, TL = tilawa (scored on our reference and units, [tilawa.md](tilawa.md)),
c0 = the Round-2 control ([round2.md](round2.md)).

**LOCAL ONLY.** Every pace or grouping file built from unit counts is QF-derived and must **not** be uploaded to Kaggle
or anywhere else: `W/census.tsv`, `W/buckets.tsv`, `W/census.txt`, `W/utts.tsv`, `W/hours.tsv`, `W/reciters.tsv`,
`W/sets.tsv`, `W/heldpace.txt`, `W/hp_files.tsv`, `W/hp_long_*.tsv`, `W/hp_tables.txt`, `W/verify/agg.out`. The Kaggle
trainer computes pace **in session**, from the reference run-gpu.sh fetches into /tmp (`$BIN ref`) plus a VAD over its
own features (the full census took 364 s single-threaded here), or from audio only.

Scripts: census `W/cz_*.py` (final numbers), design sizing `W/census.py`, `agg*.py`, `buckets.py`, held-out
`W/hp_*.py`; verifiers `W/av_*.py`, `W/vf_hp/`, `W/verify/`. All single-threaded numpy under nice/ionice, no build.

## 1. How training data is ordered today

- **Loader** (qv-data `data.rs` ~325-400, `Corpus::batches` ~535-563): per epoch, a seeded shuffle of all training
  utterances, length sort inside windows of 2000 (padding), greedy packing to max_frames, then a shuffle of batch
  order. Batch g is a function of (seed, g); resume is exact mid-epoch. No curriculum, no reader/source balancing, no
  pace information.
- **Result:** a global shuffle. A 32000-frame batch holds ~24 items (16000-frame micro-batch: ~11 pro or ~18 tlog
  items), nearly all from different readers.

**Reading of "dont mix reciters too much, batching is ok"** (used throughout):

1. Never two reciters inside one item. Strict; a tlog prefix from another learner counts as mixing.
2. A batch comes from **at most k persons of one pace bucket**; different batches may be different readers. Batch
   order stays shuffled (no long single-reader runs by default; reader blocks are a later knob).
3. The unit is the **recording set** (shard x reciter name): one name can hold several paces (Husary's three shards
   sit 1.07x-1.6x slower than the pro median for the same ayah). k counts **persons** through an alias table
   (husary/Husary_128kbps, minshawi/menshawi/Minshawy, maher x2, shuraym x2, abdul_basit x3, parhizgar x2, alafasy x2,
   mustafa_ismail x2).
4. tlog has no learner ids (prep.rs:78 names every clip `tlog`; x6.rs's `reciter.len() == 36` learner path never
   fires), so tlog is one anonymous reader. Real learner coherence needs a re-prep keeping the id from the parquet
   path (source edit, the user's call).

**Mixing audit (read-only, verified twice):**

| Place | Mixes readers? | Detail |
|---|---|---|
| Kaggle / X6 path (c0, every Round-2 arm) | **No** | `x6::splices` refuses `--context`/`--concat`; test `round2_recipe_never_splices` checks run-gpu.sh. Every item is one whole clip. |
| Pauses (gap, pre, post), breath, mumble | No | `Silence::of` on the clip itself; breath from its own speech band; mumble muffles its own speech. |
| Noise, noise bank, RIR, pack | No | Synthetic or transforms of one recording (pack.rs: never mixed with another recording). |
| KD | No | Teacher log-probs on the same batch. |
| `Corpus::plan` prefixes (`previous()`, key shard, reciter, surah, ayah-1) | **tlog yes, pro no** | Off on Kaggle. A tlog prefix is any learner's clip. The main tree's local `qv nn-train` recipe still takes `--context/--concat` (round2.md "Needs the user"). |
| `unplanned_context` (`mixing = None`) | **Yes**, old path only | Joins neighbouring index entries checking surah/ayah only, not reciter: other learners in tlog; at a boundary in a two-reader pro shard. 11 such shards in the index, 10 in training; train-00090 is jibreel (bench) + muhsin, so this path could splice a bench reader into a training item. x6 requires mixing set, so Kaggle never takes it. |
| Batches (`Corpus::batches`) | **Across items: yes** | The global shuffle above. This is what the rc2 arm changes. |

29 Nov: both mixing paths are gone from the qv-gpu tree (the `--context/--concat/--gap/--gap-long` flags, the
`Corpus::plan` prefixes and `unplanned_context`; round2.md appendix, v2), and the main tree's run scripts no longer
pass the flags. The main tree's crates still hold the code. cur and shuf use `--reciters-per-batch 2` without tlog.

## 2. The corpus by pace and the other groupings

**Selection** mirrors `x6::open` on the six X6 dirs (PathBuf component sort, so `data/feats/train-00000` and
`feats-c/tlog/clean-00020` are the duplicate copies kept; bench list + HELD_OUT; none of bench tlog shards
21/41/50/61/68/72 present; target filter; tlog pace filter). **Train = 568.56 h, 179,882 utts** = the recipe's 570.8 h
minus the 2.22 h of the three dev2 zaib readers. Local == Kaggle within 4 tlog utterances (a Kaggle data.txt has
96,300 vs 96,304 in feats-c/tlog, same hours). Kaggle re-fetches zaib and site itself, same sampling; not checked byte
for byte.

| Dropped | h |
|---|---|
| tlog pace filter (0.10-0.35 s/unit over **total** frames) | 107.34 (42.81 too fast, 64.53 too slow) |
| duplicate shards | 18.02 |
| Khaalid / Jibreel / Ayman (bench) | 10.01 / 6.28 / 2.83 |
| dev2 zaib readers | 2.22 |
| short / no units | 3.98 |

Of the 64.53 h "too slow" drops, 20.4% of hours (24.5% of clips) have voiced pace >= 4.0 u/s, and 43.6% (50.6%) pass
the filter's own 0.35 s/unit bound on voiced time: the filter partly drops long silences, not slow reading.

**Pace measure.** AR = units per **voiced** second; adj AR = AR with a per-ayah text effect removed
(log AR = mu + reader + span + e). VAD (`W/cz_vad.py`): mean log-mel over bins 5..52, speech = mean of the louder half,
floor = 5th pct, threshold min(max(speech-20 dB, floor+0.35 range), speech-10 dB); runs < 50 ms dropped, gaps < 250 ms
filled.

| VAD check | Result |
|---|---|
| Offset vs last word end (test2+test3, 8 readers, 1188 ayahs) | median -40 ms, 65% within 100 ms |
| Onset | median -210 ms; level reaches speech 100-200 ms before the labelled start (4 readers checked): labels late |
| 1 s own-pause inserted mid-clip (150 clips/source) | found 100% everyayah, site; 96% zaib; 94% tlog |
| Same, worst 10% of clips | tlog counts 179 of 200 inserted frames voiced, zaib 122 |
| Threshold actually at speech-20 dB | 30.7% of clips; median clip 15 dB; 25% at the 10 dB cap (zaib: median 10 dB, 71% at cap) |
| Clips < 12 dB speech-floor range | no detectable pauses, voiced ~ trimmed: 45% zaib, 10-18% elsewhere; no within-reader pace bias (mean log adj AR -0.001) |
| Spot checks by eye (~17 clips, all sources, three verifiers) | edges on 3-5 nat drops, real inner pauses cut, no false voiced/pause seen |

**Hours per source**

| source | h | utts | readers | mean s | edge silence s | voiced % | adj AR q10 / q50 / q90 |
|---|---|---|---|---|---|---|---|
| everyayah | 245.25 | 61,543 | 33 | 14.4 | 1.17 | 88 | 3.82 / 5.34 / 6.67 |
| site | 22.01 | 5,784 | 13 | 13.7 | 1.08 | 88 | 3.59 / 5.69 / 7.47 |
| zaib | 20.19 | 5,584 | 29 | 13.0 | 0.34 | 94 | 4.27 / 5.71 / 7.55 |
| tlog | 281.10 | 106,971 | 1 pooled | 9.5 | 0.65 | 82 | 4.96 / 7.43 / 10.42 |
| studio | 287.45 | 72,911 | 75 | | | | 3.85 / 5.39 / 6.82 |
| all | 568.56 | 179,882 | | | | | 4.41 / 6.30 / 9.59 |

- Learners read ~1.38x faster than studio (AR 7.28 vs everyayah 5.29); part of that is the pace filter cutting tlog's
  slow tail. Words per voiced s: studio 0.90, tlog 1.19.
- Style labels exist only in names: "Murattal" 22.4 h (29 zaib + 2 site); 546 h unnamed. No mujawwad, muallim or hadr
  folder.
- For scale: the user's stated 17 h khatm is ~7.8 u/s including pauses, at the top of the pro range (Haneef raw 7.86,
  Khayat voiced 8.16, Shuraym edge-trimmed 7.74).

**Per reciter** (hours; adj AR utterance q10 / q50 / q90; the spread is the within-reader pace range):

| reader | h | q10 | q50 | q90 | | reader | h | q10 | q50 | q90 |
|---|---|---|---|---|---|---|---|---|---|---|
| tlog (pooled) | 281.1 | 4.96 | 7.43 | 10.42 | | menshawi | 8.8 | 4.66 | 5.44 | 7.04 |
| husary | 26.4 | 3.00 | 3.67 | 4.77 | | muhammad_abdulkareem | 8.1 | 5.36 | 6.32 | 7.09 |
| ajamy | 22.1 | 4.35 | 5.21 | 6.15 | | sudais | 8.0 | 5.37 | 6.48 | 7.53 |
| abdulsamad | 12.8 | 2.59 | 2.89 | 3.26 | | alafasy | 6.1 | 3.93 | 4.76 | 5.66 |
| abdul_basit | 11.8 | 3.17 | 4.67 | 5.73 | | shuraym | 3.7 | 6.68 | 7.61 | 8.44 |
| yaser_salamah | 11.5 | 4.45 | 5.30 | 6.11 | | Karim_Mansoori | 2.8 | 2.70 | 3.08 | 3.57 |
| ali_hajjaj_alsuesy | 11.1 | 4.40 | 4.98 | 5.64 | | Salah_Al_Budair | 2.3 | 5.22 | 6.74 | 7.73 |
| sahl_yassin | 9.9 | 5.21 | 6.03 | 6.84 | | 36-reader tail | 26.7 | medians 4.71 (q10) to 7.16 (q90) | | |

- **Dominance:** tlog is 49.4% of all hours. Studio (287.5 h, 75 readers): top reader 9.2%, top 5 29%, top 10 45%,
  top 20 69%; 33 readers under 1 h (23.3 h). Full table: `W/census.txt`.

**Reader vs utterance** (between-reader share of variance of log pace):

| measure, set | share | within-reader sd |
|---|---|---|
| raw log AR, studio | 46.7% | 0.203 |
| text-adjusted log AR, studio | 62.6% | 0.144 (~±15%) |
| raw / adjusted, all with tlog as one reader | 31.2% / 39.4% | 0.284 / 0.251 |
| between studio sources | 1.2% | |

- **Text is about half of each studio reader's own pace spread** (within-reader variance 0.0411 -> 0.0208 after the
  text adjustment). The pooled "span effect 0.015 of 0.117" is tlog-dominated and understates it. Bucket on
  text-adjusted pace only.
- Pace is mainly a reader property among studio sets; the held-out long readers (same-style murattal) are the
  exception: reader share there is only 20-29% (section 3). Reader-level buckets still keep a third to half of the
  variation inside each bucket.

**Buckets**

Utterance quintiles (hour-weighted cuts at adj AR 4.65 / 5.39 / 6.19 / 7.62) and reader tiers (studio reader median
adj AR, cuts 4.1 and 6.45 = ~0.8x / 1.25x the studio median 5.16; tlog assigned clip by clip):

| bucket | everyayah | site | zaib | tlog | total h | studio readers |
|---|---|---|---|---|---|---|
| P1 slowest | 74.16 | 6.59 | 4.72 | 28.24 | 113.71 | 75 |
| P2 | 75.06 | 4.77 | 5.08 | 28.81 | 113.72 | 74 |
| P3 | 62.59 | 5.21 | 5.15 | 40.76 | 113.71 | 74 |
| P4 | 30.51 | 4.47 | 4.10 | 74.64 | 113.71 | 71 |
| P5 fastest | 2.93 | 0.96 | 1.15 | 108.67 | 113.71 | 62 |
| **slow tier** (tahqiq-like) | 39.18 | 4.18 | 0 | 14.07 | 57.42 | 4: abdulsamad, Karim_Mansoori, husary, Husary_128 |
| **medium tier** (tadwir) | 193.71 | 11.64 | 16.60 | 97.72 | 319.67 | 58 |
| **fast tier** (hadr-like) | 12.36 | 6.19 | 3.60 | 169.32 | 191.47 | 13: sudais, shuraym x2, maher x2, juhaynee, budair, thubaity, khayat, haneef, ... |

- The tiers look right on known readers (Haramain imams fast, Husary/Abdul Samad slow). Traditional levels have only
  qualitative definitions; no published measured rates found.
- The 4.1 cut sits in the widest gap of reader medians (3.7 to 4.3) and is stable. The 6.45 cut is arbitrary: the
  bootstrap CI of the median crosses it for 5 readers (sudais 6.48 [6.43, 6.52], AbdulAzeez_al_Ahmad 6.64,
  Mohammed_Alfaqih 6.53, AbdulKareem_Al_Hazmi 6.34, Abdullah_Al_Buaijan 6.35).
- **26 studio readers** have >= 25% of their clips outside their own tier (listed in `W/census.txt`), mostly
  medium-tier readers with 25-46% fast clips.
- The design pass's own rel scale (log2 duration vs the pro median of the same ayah) was biased by self-inclusion;
  with a leave-own-set-out median its B0-B3 are 45.9 / 90.6 / 96.5 / 54.4 pro h (10 / 27 / 33 / 28 sets), cuts
  4.27 / 5.08 / 5.83 u/s, set share 0.54 [0.39, 0.60]. Superseded by the tiers above.

**Other groupings**

| grouping | finding |
|---|---|
| Band (all audio band-limited at 5.9 kHz) | 495.2 h reach the limit; 38.8 h top out at 3.6-5 kHz (31.3 h tlog); 34.6 h narrow < 3.6 kHz: tlog 21.2, everyayah 13.2 (almost all menshawi + muhammad_ayyoub). Slow quintiles hold more narrow audio (P1 10.1 h vs P5 5.0), fast ones more mid-band (P1 4.5 vs P5 13.0). |
| Length | Clips >= 30 s: P1 27.7 h, P5 2.6 h; clips < 4 s: P1 0.2 h, P5 14.3 h. In seconds slow-first is long-first (the opposite of SortaGrad), but mostly mechanically: median text length per quintile is 49 / 58 / 55 / 47 / 45 units. Within readers, log adj AR vs log duration r = -0.28 (raw -0.09). |
| Style (names) | Murattal P1-P5: 5.3 / 6.1 / 5.7 / 4.2 / 1.2 h. |
| VAD range < 12 dB | P1-P4 ~17-19 h each, P5 8.1 h. |

**Thin cells**

- Fast studio audio: P5 studio is 5.0 h; the fast tier's studio share is 22.2 h.
- Slow studio audio is essentially two people: husary (27.8 h, both sets) and abdulsamad (12.8 h) are 93.5% of the
  slow tier's studio hours. Zaib has no slow reader.
- Narrow-band studio: 2 readers. Fast clips >= 30 s barely exist.
- No named mujawwad, muallim or hadr material.
- tlog: no learner ids; slow tail cut by the pace filter; and its slow clips are partly a VAD artefact (noise near
  the feature floor counted voiced: 58% of tlog clips in the design pass's slowest bucket were "100% voiced" vs 26% in
  the fastest). tlog's slow buckets are upper bounds.

**Batches** (MAXF 32000, +150 mean edge-pause frames per item, the trainer's greedy packing; k = 1 reader per batch,
tlog pooled)

| bucket | h | readers | batches | largest reader's share | readers < 5 batches |
|---|---|---|---|---|---|
| P1 | 113.7 | 76 | 1,536 | tlog 24% | 41 |
| P2 | 113.7 | 75 | 1,556 | tlog 24% | 32 |
| P3 | 113.7 | 75 | 1,575 | tlog 34% | 30 |
| P4 | 113.7 | 72 | 1,605 | tlog 62% | 36 |
| P5 | 113.7 | 63 | 1,625 | tlog 92% | 55 |
| slow tier | 57.4 | 5 | 734 | husary 46% | 0 |
| medium tier | 319.7 | 59 | 4,230 | tlog 30% | 0 |
| fast tier | 191.5 | 14 | 2,608 | tlog 88% | 0 |

- Current plan 7,598 batches/epoch; k = 1 gives 7,569 (-0.4%): **coherence costs nothing in padding.**
- Studio readers give a median 23 batches each (q10 10, q90 111). Under the arms recipe (MAXF 16000, accum 2) counts
  roughly double; one c0 arm consumes 6000 micro-batches, ~0.42 of an epoch.
- **Bucket by tier, not quintile:** quintiles leave 30-55 readers with under 5 batches per bucket and split readers
  across buckets; tiers keep every reader whole, and also keep within-reader slow outliers (repeat clips, section 3)
  out of the slow stage.

## 3. Is fast pace a weakness of A1?

Inputs: per-ayah 889 files from 5 held-out readers (A1, X7R1, v5; `per-pro/ayah.tsv`); long test2/test3/fresh, 11
readers x 3 surahs, A1 and TL whole-file hyps re-aligned to the reference (66/66 edit distances equal the bench's
strict counts; 1647 ayah rows). X7R1/v5 have no long hyps on disk. Effects are PER rate ratios **per doubling of
pace**; 400 bootstraps. `W/heldout-pace.txt`, checked in `W/vf_hp/`.

**The earlier "slower ayahs score worse" is not tempo.** On all 889 files, voiced pace (pcz): A1 0.35 [0.27, 0.44],
TL 0.19 [0.12, 0.26]; text-adjusted (padj): A1 0.18 [0.14, 0.23], TL 0.06 [0.03, 0.08]. Three causes, none of them
speed:

| Cause | Evidence |
|---|---|
| Repeats / extra speech (audio longer than the single-pass reference) | Flagged where TL inserts >= 5 units: 78 of 889 per-ayah files (Ayman 46/153, Jibreel 23, Khaalid 6, Nabil 3, Ibrahim 0); both systems transcribe the repeat (A1 PER 25.1%, TL 20.9%, insertions 17.9 / 18.9 pt). 61 of 78 sit in their reader's slow tercile; the slow-tercile excess is all insertions. In long sets 95 ayahs flagged, but 28 of them are ayah 1 carrying basmala/isti'adha (~21 inserted units), not repeats. |
| Jibreel's anti-phase stereo | 48 files (`per-pro/jibreel-cancelled.txt`, written before this analysis): A1 42.6% / TL 15.0% vs 9.2% / 2.9% on his other files. |
| Text composition | On the 765 clean files, unadjusted voiced pace still gives A1 0.85 [0.72, 1.04], TL 0.58 [0.44, 0.83] (raw units/secs 0.79 / 0.57); only text-adjusted pace brings both to ~1. Ayahs slow per unit because of what they contain are harder, especially for TL. Edge silence is a minor part. |

**Within reader, after removing all three: no pace effect on A1 or TL.**

| Set | Model | A1 | TL | A1/TL |
|---|---|---|---|---|
| Per-ayah, 765 clean files | reader FE, padj | 1.08 [0.78, 1.46] | 1.04 [0.58, 1.83] | 1.04 [0.60, 1.66] |
| Per-ayah | + log length | 1.01 [0.75, 1.38] | | |
| Long, 1551 clean ayahs >= 8 units | reader + ayah FE, p_word | 1.05 [0.81, 1.41] | 0.73 [0.52, 1.05] | 1.44 [0.97, 2.25] |
| Ibrahim + Nabil, same ayahs | reader + ayah FE | 0.75 [0.25, 2.19] | | (too few files) |

- Robust: flag by A1 insertions >= 5 (1.09), by either system >= 3 (1.11), units >= 20 (1.09), ayah-1 dropped (1.13),
  leave-one-reader-out 1.01-1.18.
- Terciles per-ayah (slow / mid / fast): A1 9.0 / 8.9 / 9.3% (T3-T1 +0.23 pt [-0.87, 1.23]); TL 3.0 / 2.6 / 2.8%.
  Long: A1 T3-T1 +0.79 pt [-0.49, 1.89].
- Within a reader pace varies ~±16% (sd ~0.22 log2; per-ayah clean 0.12-0.25), so for an ayah 25% faster the effect on
  A1's relative error is bounded to about -8% to +13%.
- One weak hint: on long sets TL improves on its faster ayahs and A1 does not (A1/TL 1.35-1.70 across pace
  definitions, CI touching 1 in two of three), but TL's own T3-T1 is only -0.27 to -0.49 pt.

**Between readers, faster readers are harder for both systems; A1 is not singled out.** Log PER on log2 reader-median
padj, bootstrap over readers:

| Readers | A1 | TL | A1/TL |
|---|---|---|---|
| 5 per-ayah readers | 2.49 [1.69, 6.95] | | |
| All 16 | 3.10 [1.83, 6.95] | 2.81 [1.67, 7.56] | 1.11 [0.35, 2.82] |
| All 16, + per-ayah/long kind FE | 3.13 [1.77, 8.39] | 3.93 [2.17, 6.26] | 0.80 [0.37, 2.72] |
| Without Ellhidan, + kind FE | | | 0.57 [0.31, 1.14] |

- corr(log pace, log A1/TL) = 0.06. A1/TL is 6.0x on Ibrahim (slowest) and 2.9x on Nabil (fastest per-ayah reader).
- Mohamed_Ellhidan is A1's hardest reader (27.3% vs TL 2.5% on clean ayahs), but no pace slope is shown for either
  system within him (padj A1 1.33 [0.55, 8.82], TL 1.54 [0.76, 3.41]); Ahmed_Al_Haddad is as fast with no A1 slope.
- Bitrate does not explain it (on clean rows Ayman is best for A1 at 5.79%, Ibrahim best for TL at 1.15%).
- Caveat: 16 readers, so between-reader pace is confounded with voice, recording chain and style. The VAD is not
  uniform (inner pauses found in 12% of Nabil and 5% of Ibrahim files vs 77% Ayman), which compresses between-reader
  pace by at most 5-7%; no conclusion changes.

**Tracking errors rise with slow pace, not fast** (clean ayahs, wrong-display episodes/min, slow / mid / fast): A1
0.19 / 0.12 / 0.02, Poisson with reader FE 0.16 [0.07, 0.41] per doubling; X7R1 0.28 / 0.05 / 0.02 (0.08 [0.02, 0.16]).
Few events (22 A1, 23 X7R1 episodes on clean ayahs, 216 min).

**Verdict: no.** Fast pace is not an A1-specific weakness: within reader there is no effect, and between readers TL
degrades as much as A1. What a slow-to-fast curriculum can offer is easy-to-hard across readers, not a fix for a
tempo hole. Risk it adds: a per-utterance slow bucket over-samples repeat clips (median -0.18 log2 below their
reader's pace vs +0.01 clean; a -0.2 cut catches 38% at 36% precision), i.e. front-loads label noise.

## 4. Adaptive pace curriculum: design and arms

Full design: `W/design.md` (§6), corrected here. Facts it rests on: Loader plans epoch e from `mix(seed, Plan, e)`,
batch g from `mix(seed, Batch, g)`; P producers each run a Loader from `start + k`, lookahead ~P batches; checkpoints
every 250 steps; no in-loop validation; `Trainer::loss(.., backward=false)` and `teach::Teacher` give frozen forwards.
The model is **LayerNorm-only** (qv-model block.rs, incl. dw_norm) with fixed global input statistics.

**In-session pace (no upload).** At corpus open, after x6::open's filters: group pro utterances into sets
(shard, reciter name), persons via `x6::key` + a hand-written alias table (plain names, not QF data). Set pace = median
text-adjusted units / voiced s, units from `corpus.units` (the in-session reference), VAD as `W/cz_vad.py`
(noise-adaptive; the plain `Silence::of` 20 dB rule over-counts tlog noise as voiced). tlog clip by clip; tlog clips
under 12 dB range go to the floor pool only. Logs write set -> tier, hours and rounded set pace; never per-utterance
unit counts.

**Sampler (reciter coherence is the first knob).** Per cycle and pace pool, partition its sets into groups of k
persons, shuffle each group's utterances, length-sort in windows of 2000 and pack as `Corpus::batches` does, shuffle
the pool's batch list. Batch g draws its kind statelessly from `mix(seed, Plan, g)`:

| kind | share | pool |
|---|---|---|
| frontier | 0.50 | pace CDF in [kappa - 0.15, kappa] |
| replay | 0.35 | CDF below the frontier, by hours |
| floor | 0.15 | whole CDF by hours (c0's marginal; fast data always present) |

At kappa = 1 every kind is the full mix. k = inf with kappa = 1 must reproduce `Corpus::batches` draw for draw (test).
Augmentation (tempo, noise, pack) keeps c0's per-g streams. Flags: `--pace off|fixed|adaptive`, `--pace-k`,
`--pace-shares`, `--pace-band`, `--pace-k0`, `--pace-full-at`, `--pace-alpha` (set weight ∝ hours^alpha), `--pace-block`.

**Default k = 2 persons per 16000-frame micro-batch** (= k 4 per 32000-frame batch; accum 2 -> at most 4 persons per
optimizer step, vs ~22-36 today). k = 1 leaves 2 per step. No literature fixes k; rc2 measures its price.

**Adaptive controller (the user's rule, pa).**

- Held-in slice: ~150 pro utterances per tier (+ tlog cells logged, not used: label noise), unaugmented, R1, no
  dropout, from utterances c0's seed-8 plan never reaches in 6000 batches (~58% of utterances; computed without
  features). The pace arms drop the slice (~0.5% of hours); c0 unchanged. **The slice is not unseen by the init**
  (gb's lineage trained on these shards), so it measures fit and forgetting, not generalisation.
- Every 250 steps: greedy PER per pro tier with bootstrap SE. **Raise** kappa += 0.15 after >= 2% relative improvement
  of the top tier since kappa entered its band, or after 3 evals. **Lower** kappa -= 0.05 when the top tier or any
  lower tier exceeds its best by max(3% rel, 2 SE); hold one eval, then raise by 0.075 at a time; at most 3 lowerings,
  never more than 0.15 below the fixed schedule.
- Full mix from step 2100 of 3000, so the 4 averaged checkpoints train on c0's marginal (with `@ANNEAL@`, the switch is
  recorded at the first eval boundary at or after 0.7 of the cosine, never read from the clock at plan time).
- From gb the CTC-blank plateau problem that retired the adaptive gate in [curriculum.md](curriculum.md) does not arise.
- Eval cost: ~1.7 h audio forward each, under a minute per arm on a T4.

**Exact resume.** Batch g = f(seed, g, schedule), schedule = recorded (step, kappa, reason) decisions; cursors
recomputed by replaying kind draws (random draws only). The decision at step N covers N+1..N+250; producers past the
known schedule block until it is logged (~2 batches stall per eval). Meta keys: `pace.mode`, `pace.k`, `pace.shares`,
`pace.band`, `pace.k0`, `pace.full_at`, `pace.sched`, `pace.evals`, `pace.sets` (hash of set -> tier and the slice).
Resume checks them like seed/accum/mask and **replays** `pace.sched`, never re-decides. Tests: identical batch g for
1-4 producers and fresh vs resumed at any checkpoint; no batch over k persons; no item with two readers; coverage
without replacement within a cycle.

**Fixed-schedule variant (pf).** Platanios competence over the pace CDF, kappa(t) = min(1, sqrt(t(1 - k0²)/T + k0²)),
k0 = 0.25, T = 2100, then full mix; same shares, k and slice drop; eval cells logged only. pf is pa's control: if
pa ≈ pf, keep pf.

**Arms** (one feature per rung, all in one final matrix, paired against c0 at equal steps and GPU-h):

| Arm | = | Feature | Steps | GPU-h (T4) |
|---|---|---|---|---|
| c0 | Round-2 control | – | 3000 | queued |
| **rc2** | c0 + k = 2 persons per micro-batch, kappa = 1 | the user's constraint alone (pure reorder, natural proportions) | 3000 | ~0.3 |
| pf | rc2 + fixed competence | slow -> fast, fixed | 3000 | ~0.3 |
| pa | rc2 + controller | slow -> fast, adaptive back-off | 3000 | ~0.3 (+<0.02 eval) |

One 2xT4 session (GPU0 rc2 then pf, GPU1 pa), ~1.2 GPU-h incl. overhead; local nn-post ~2 h CPU per arm via heavy.sh.
pf/pa are only adoptable if rc2 passes. Later diagnostics only if rc2 is inconclusive: rc1 (k = 1), rc4, `--pace-block
8`, `--pace-alpha 0.7`.

**Kill rules** (dev for gates, tests once at the end; CIs from round2.md "Eval-set power"):

- **rc2 vs c0** (the constraint's price), acceptable if all hold: held-out pro PER (Ibrahim + Nabil per ayah,
  long-form without Ellhidan) not worse by > 0.3 pt; dev am2 wrong/min not worse by > 0.05; dev-long2 pro wrong/min
  (without Idris 036) not worse by > 0.05; onset on->L p50 not worse by > 10 ms; s/step not worse by > 5%. If rc2
  fails, report the price and offer rc4; do not quietly fall back to c0, the constraint is the user's.
- **pf / pa vs rc2** (the curriculum's value), both: held-out pro PER on fast ayahs (voiced adj pace in the fast tier;
  state n, few held-out readers are fast) better by >= 0.5 pt or 5% rel; overall held-out pro PER not worse by
  > 0.2 pt. Plus dev am2 wrong/min not worse by > 0.05; long pro wrong/min not worse by > 0.03 and dev-jumps2 follow
  not worse by > 10 pt (indicative); slow-tier slice PER at the end not worse than rc2's (forgetting). pa also fails
  if it lowered kappa > 3 times or never passed k0 + 0.15 before 2100. Secondary: steps to reach rc2's final slice PER.
- If pf and pa both fail, retire the pace curriculum; pace stays a tracker signal and a per-tier bench column.

**Code** (none written): ~950 new lines, files <= 300 lines (`qv-data/src/pace.rs`, `pace_loader.rs`, `pace_tests.rs`,
`qv-gpu-train/src/pacectl.rs`) + ~120 changed in hooks (train.rs ~40, x6.rs prefetch ~30, args.rs ~30, run-gpu.sh
`X_<arm>` flags). 2-3 days.

**Risks and literature**

| Risk | Evidence | Guard |
|---|---|---|
| Per-step gradient bias, oscillation with homogeneous batches | Non-IID partitions hurt accuracy, batch norm most; group norm "recover[s] much of" it (Hsieh et al. ICML 2020: decentralized partitions, so applying it to minibatch composition is an extrapolation). No ASR study of single-speaker minibatches found. | k = 2 not 1; shuffled batch order; rc2 measures it. |
| Normalisation statistics | LayerNorm-only model, fixed input stats: the batch-statistics failure mode is absent. Adam moment swings remain. | – |
| Big readers dominating | tlog 88% of the fast tier, husary 46% of the slow tier. One language per batch with p ∝ n^0.7 (arXiv 1911.01464; XLM used 0.5, XLM-R 0.3). | `--pace-alpha < 1`, a later separate arm (not in rc2, to avoid confounding). |
| Forgetting (fast speech while slow-first) | Blocked curricula forget; rehearsal is the practical remedy in E2E ASR, even very small memories (arXiv 2601.18266 one utterance per task; arXiv 2112.09427 0.6% of data). | Replay 0.35 + floor 0.15; full mix for the last 30%. |
| Label noise front-loaded | Repeat clips are slow relative to their reader (section 3). | Tier-level buckets, not per-utterance. |
| Curricula rarely change final accuracy | Wu, Dyer, Neyshabur ICLR 2021: curriculum ≈ anti ≈ random except at limited budget / noisy labels. SortaGrad -9.4% rel dev WER without BatchNorm, -2.7% with (first epoch only). Platanios 2019: up to 70% less training time, +2.2 BLEU, best case. ACCAN SNR curriculum: 31.4% rel WER, the average over 20 to -10 dB, and it ends on the full range. Karakasidis 2022: difficulty-ordered curricula for E2E ASR. | Honest prior for a 3000-step fine-tune from gb (saw every pace): ~zero final gain. |
| Untested idea | No slow-to-fast speaking-rate curriculum found in ASR (searched, not proven absent). Nearest: Bengio 2009, self-paced (Kumar 2010), teacher-student curricula that revisit declining tasks (Matiisen 2017 = the user's back-off), Graves 2017. arXiv 1506.00799 feeds a speech-rate feature, it is not a curriculum. Fast speech: +50-150% WER (Siegler), 2-4x (Mirghafori). | – |

## 5. Pace identification (recommendation)

- **Tracker estimate, recommended.** Pace = Δ(locked unit index) / Δ(voiced s) over a 6-10 s window, Locked frames
  only, pauses excluded by VAD, normalised by the text (expected duration of the units read from per-unit-type pro
  means, computed locally). Map to tahqiq-like / tadwir / hadr-like with hysteresis at the tier cuts (adj ~4.1 and
  ~6.45 u/s), plus a "hadr+" range above the pro maximum for learners. No training, no labels, no QF upload; adapts
  per user live. Weakness: nothing before the first lock or while lost.
- Uses: lock hold through pauses (slow readers pause longer, section 3's slow-pace tracking errors), end-of-ayah wait
  (`QV_X_END_WAIT`), glide/anticipation lead, blank-offset self-calibration ("raise only at fast pace"), relocation
  window, creep guards (forward moves > ~1.5x current pace on weak evidence), per-tier bench columns.
- **Model head, later and only if pace before the lock matters:** frozen-trunk head on c0R1 hidden rows (like N2a)
  regressing text-adjusted pace. Labels are unit-derived, so built locally or in session only, never uploaded.
- **Murattal vs mujawwad is not just pace** (melisma, sustained notes, pitch range, repetition) and the data has no
  reliable style labels; the Husary/Abdul Samad slow sets look mujawwad/muallim-like, unverified. No style classifier
  is proposed.

## 6. Not done; needs the user's call

1. **k:** k = 2 persons per micro-batch (proposed default), k = 1, or only the within-item rule (which c0 already
   meets).
2. **tlog as one anonymous reader** for k, or a re-prep keeping learner ids (source edit).
3. **Time-stretch.** c0 already stretches 70% of items 0.8-2.0x (`--tempo 0.8,2.0 --tempo-keep 0.3
   --tempo-keep-words 5`), uniformly, so madd and ghunnah scale together, unlike real hadr (madd shortened toward the
   tariq minimum, ghunnah kept); at 2.0x on a fast reader durations exceed any human recitation. Effective pace = native
   x tempo: on the design pass's (uncorrected) scale, natural pace 15/15/36/34% slowest-to-fastest becomes
   9/11/18/62% after tempo, and a slowest-only stage stays 55% slowest, so a natural-pace curriculum is not washed
   out. The plan keeps c0's tempo exactly. Not in the plan, each needing an explicit yes: a tempo ceiling that follows
   kappa (the cheapest pace curriculum, needs no unit counts), a different range, rubberband/WSOLA, per-tier tempo.
   Whether uniform stretch counts as "synthesising" under the respect rule is the user's call.
4. **Pace data on Kaggle: forbidden to upload.** No census/bucket/pace file built from unit counts goes into any
   Kaggle dataset or artifact; the trainer computes pace in session from its own fetched reference and its own
   features (or audio only).
5. **Main tree local recipe** still takes `--context/--concat` (tlog cross-learner prefixes); drop before any new local
   training (already in round2.md).
6. **Not done:** no code, no build, no run, no Kaggle push; the tlog pace filter (drops ~13-28 h of normal-pace clips
   with long silences) is unchanged; the 6.45 tier cut is unstable for 5 readers.

## Proposed round2.md item

(Not applied: another workflow is editing round2.md.)

> ### 9. Reciter-coherent batches + pace curriculum (Kaggle, design: [pace.md](pace.md))
>
> The user's constraint (28 Nov, "dont mix reciters too much, batching is ok") and pace idea. c0 already has no
> cross-reciter items. **rc2** = c0 with at most 2 persons per 16000-frame micro-batch (pace-neutral reorder, natural
> proportions); **pf** = rc2 + fixed slow-to-fast competence over reader-level pace tiers; **pa** = rc2 + the adaptive
> controller (raise on gain, lower 0.05 on per-tier regression, full mix from step 2100). 3000 steps each from gb, one
> 2xT4 session ~1.2 GPU-h. Pace computed in session from the fetched reference + VAD; no pace file is uploaded.
> Kill: rc2 vs c0 held-out pro PER > +0.3 pt, am2 / long2 wrong/min > +0.05, onset p50 > +10 ms, s/step > +5%;
> pf/pa vs rc2 need fast-tier held-out PER -0.5 pt (or -5% rel, n stated) with overall not > +0.2 pt. Prior: ~zero
> final gain (A1 shows no within-reader fast-pace weakness). Needs ~950 lines of new code (pace.rs, pace_loader.rs,
> pace_tests.rs, pacectl.rs) before any push; the user decides k, tlog handling and tempo.
