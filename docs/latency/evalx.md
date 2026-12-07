# evalx: bigger held-out eval sets (amateur2, jumps2) and the dev2 exclusion

New matrix sets with new names, so every old number (onset, long, amateur, jumps) stays comparable. Their columns
come after every other metric (each metric's index seeds its bootstrap) and show only when their sets ran. With
none of them requested, the evalx binary gives the old sets' numbers unchanged on every deterministic path (see
Identity).

S = the session scratchpad. Code: `S/evalx/evalx.patch` against the current tree (Round 1 included), applied in the
copy `S/evalx/src`. Frozen binary: `S/evalx/qv-evalx3` (stripped, md5 in `S/evalx/qv-evalx3.md5`). Every number below
was made with `S/evalx/qv-evalx2`, whose source differs only by two clippy refactors in `amateur2_pool.rs` (the judge
model boxed, a type alias), neither on a scoring path. `S/evalx/qv-evalx` is the first pass's binary (gb-judged pool),
kept only to reproduce the first report.

**Review pass (28 Nov).** The first report's amateur2 was chosen by gb, the model behind arm A1; its CIs resampled
runs that share half their text; its jump paired CIs were read as set properties; and the jumps2 reader gate let
through a reader with up to 10% bad files. All four are fixed below. amateur2 is now judged by v5, a model no
compared arm is built on, and every pool variant was scored. The selection did not make the A1-X7R1 gap: X7R1 is
worse than A1 on amateur wrong/min on every pool, including the one judged by X7's own model (+0.144
[+0.063 +0.240]). The gap is smallest on the default v5 pool (+0.037 [-0.021 +0.107]), whose clips are the easiest
(v5 passes 1822 clips, gb 3223, x7 2874).

## Sets

| `--sets` | what | size | bootstrap cluster |
|---|---|---|---|
| `amateur2` | tlog test shards 21/41/61/72: 4 consecutive ayahs, each a different user's clip judged whole by v5, 1.0-1.5 s floor at every join | 176 readings, 100.1 min, 78 runs; 150 readings verified whole in context | text-disjoint block of overlapping runs (39) |
| `dev-amateur2` | the same from the dev shards 50/68 (tuning only) | 115 readings, 45.5 min, 44 runs; 97 verified | block (8) |
| `jumps2` | the jumps set split by reader, test readers no model has heard (pool 20, 26, 37) | designed: 101 plans x 2 readers = 202 readings; **needs 388 files fetched**, and both readers must pass the edge gate after the fetch | plan |
| `dev-jumps2` | Ayman Sowaid + Muhammad Jibreel (bench readers, both seen in training; Jibreel with `--allow-fragments 2`, user-approved 28 Nov, 4:84 and 21:24 unused). Before 28 Nov: Ayman alone, pool 36, 2, 18, 26 plans, 47.4 min | 56 plans × 2 readers = 112 readings (48 jump plans + 8 null), 194.3 min | plan |
| `dev-long2` | data/dev2 with Bandar Baleela's stamps rebuilt by forced alignment (`qv dev2-align`) | 6 files, 79.0 min (dev-long: 4 files) | file |

A set and its dev twin share their columns, so asking for both in one run is refused.

`--only '!NAME'` leaves out the items whose name holds NAME, e.g. `--only '!Idris_Abkar__Murattal/036'`.
`--only '!@r1'` leaves out the amateur runs over the ayahs Round 1 was designed from (below).

### amateur2 (`amateur2.rs`, `amateur2_pool.rs`, `qv amateur2-pool`)

- **Candidates.** Every clip of the set's shards that is 1.5-20 s long, filed under one ayah only, the first copy of
  its recording, in a run of 4 ayahs, and a recording (byte hash) that no other local tlog parquet shard holds.
- **Judged once, alone, by several judges.** Each clip is judged with 1 s of floor either side, and the verdicts go in
  `data/bench/amateur2/clips-{test,dev}.tsv`, one column per judge:
  - holds: nearer its ayah than either neighbour (latency_verify);
  - opens: its first 5 units within 2 edits of the ayah's (latency_verify);
  - closes: its last 5 units in its last 1.5 s within 2 edits of the ayah's last 5, with the last word in its pause
    form (`Word::pause`) or read on. Without the pause form, ayahs ending in -atan/-an/-un failed every time.
  - Judges: `gb` (runs/kaggle-g/runs/g-b/avg, unmasked whole forward; the first pass's), `v5` (runs/v5, the same),
    `x7` and `x6` (the arms' own banded posteriors at R 1 and 0). Each judge fills its own column
    (`--judge NAME=PATH[:R]`), the others are kept.
  - The file also records each raw clip's edge levels (loudest 10 ms frame of the first and last 100 ms, dB from its
    p90), a check that needs no model.
- **The panel.** A clip is used only when it is whole (holds, opens and closes) under every judge of the panel.
  The default panel is **v5** (`amateur2::PANEL`; `QV_AM2_PANEL` picks another, e.g. `gb`, `gb+x7+x6+v5`, `v5+edges`,
  and its readings are named `a2@<panel>/...` so their posteriors never mix with the default's).
  - Why v5: it is the gb lineage's last model before any tlog data, and no compared arm is built on it (A1 = gb,
    X6/X7/a1/a2 and every Round-2 student start from gb or from scratch). Every gb-lineage arm descends from it
    equally, so it favours none of them. A future random-init model (t2/t3) has no such tie to it, so its amateur2
    numbers may be slightly pessimistic against the gb lineage; compare it on `QV_AM2_PANEL=gb+x7+x6+v5` too.
  - The cost: v5 passes fewer clips (test 1822 of 17804 against gb's 3223), so the set has 176 readings, not 281.
  - The edge check is not in the default panel. Only 821 of v5's 1822 whole test clips are quiet at both edges
    (median tail level -18.8 dB from p90): Tarteel users stop recording close to their last sound, and an edge level
    cannot tell speech from room noise. `v5+edges` remains a panel option.
  - Agreement on test clips: v5 and gb both pass 1577; gb only 1646, v5 only 245. All four judges agree on 1253.

| shard | judged | whole: gb | v5 | x7 | x6 | all four | v5 panel: runs | readings by draw 1..6 |
|---|---|---|---|---|---|---|---|---|
| 21 | 4144 | 882 | 509 | 816 | 771 | 365 | 35 | 35/10/3/2/2/2 |
| 41 | 4045 | 567 | 268 | 516 | 480 | 190 | 19 | 19/6/1/0/0/0 |
| 61 | 4795 | 1041 | 586 | 887 | 841 | 392 | 11 | 11/8/5/4/4/4 |
| 72 | 4820 | 733 | 459 | 655 | 628 | 306 | 13 | 13/12/10/9/8/8 |
| 50 (dev) | 4832 | 794 | 489 | 661 | 602 | - | 29 | 29/22/8/2/0/0 |
| 68 (dev) | 4193 | 644 | 389 | 563 | 508 | - | 15 | 15/14/10/7/5/4 |

- **Readings.** Runs start every 2 ayahs. Each run is read in up to 6 draws. In each draw, each ayah takes a seeded pick
  among the panel-whole clips no reading has used yet, and a run with no clip left at some ayah is skipped that draw.
  No clip is used twice in the set.
  - Clips are trimmed to their speech plus 100 ms (amateur.rs `trim`) and levelled to RMS 0.05. Readings have 1 s of
    floor before, 1.0-1.5 s at every join and 1 s after.
  - A reading whose joins are not under the harness's silence threshold for 1 s is left out (a clip holding digital
    silence pulls the threshold under the floor): none in test, one in dev (68, 81:6-9, draw 4).
  - The set is uneven: shard 41 gives 26 readings, 61 and 72 give 11 and 13 runs read up to 6 times. It leans on
    surahs 9/20/21/22 (shard 21) and 88/89 (shard 72).
- **Truth and in-context verification.** As the old amateur set's: a span per clip, an onset per followed clip, a cold
  start. In context the matrix re-judges every clip (`--verify whole`); for amateur2 the judge is the panel's model
  (`--verify-run runs/v5`, new; without it the matrix's `--run`). As in the old set (latency_items `checked`), every column
  counts only what holds in context: test 678 of 704 clips hold their ayah and 497 also open with it.
  - Precision (`am2.wrong/min` and the other rate columns) and phase columns: only readings whose every clip holds
    (test 150 of 176 readings, in 37 of the 39 blocks).
  - Onset columns: only onsets of clips that hold and open. Cold start: only readings whose first clip does.
  - (The first pass's doc said wrong/min counted every reading. It never did: the tally is made only for such
    readings, latency_matrix.rs `tally`.)
- **Bootstrap clusters: text-disjoint blocks.** Runs start every 2 ayahs and span 4, so neighbouring runs share half
  their text, and wrong locks depend on the text. The matrix chains every run whose ayahs overlap another's (same
  surah, any shard of the split) into one block, and resamples blocks: test 78 runs form 39 blocks, dev 44 runs only
  8 (dev CIs are indicative only). `QV_AM2_CLUSTER=run` resamples runs instead; `=both` also writes that report to
  `<out>.runs.json`, which the table below quotes as a sensitivity check.
- **Columns:** `am2.*` (onsets, `am2.cold.*`, precision), `phase.am2.*`.

#### Not independent of Round 1's design: `!@r1`

Round 1's hypothesis switch families (Opening, Echo, FWD, BackWord, Massed) were designed from the scoreboard's E0 miss
list (round1.md, step 1), which holds old-amateur test episodes in shards 21 and 41: 9:83 vs 9:87/88, 20:63 vs
20:66/67, 40:10 vs 40:14/15. amateur2 test reads those shards and covers those ayahs. So amateur2 test is a fresh
test only for arms not designed from that list. **For any QV_X_HYP_* / Round-1 hyp arm, report am2 with and without
`--only '!@r1'`**, which leaves out every run (any shard) over 9:83-88, 20:63-67 or 40:10-15
(`latency_sets2::R1_DESIGN`). On the baseline arms it leaves out 10 readings (176 -> 166, 70 runs in 34 blocks) and
moves nothing: A1 0.257 ±0.145, X7R1 +0.041 [-0.028 +0.123], X6R0 +0.379 [+0.081 +0.548] wrong/min.

### jumps2 (`jumps2_gen.rs`, `jumps2_edges.rs`, `qv jumps2-gen`)

- **Readings.** Made as jumps-gen makes them, and every respect rule is enforced in code:
  - whole EveryAyah files only (strict decode);
  - 1.0-1.5 s of near-digital silence at every join, checked against the harness's threshold;
  - one ayah-level jump or none per reading; no ayah 1;
  - all 7 kinds: skip1, skip2, repeat, back, similar, far and null.
- **Edge gate (rewritten in the review pass).** Every file of a reader at hand is judged, not only the pool's:
  - clean: no sound in its first or last 100 ms within 15 dB of its p90 (jumps_gen::clean);
  - fragment-shaped: speech (over p90 - 20 dB) starting within 300 ms of an edge, then within 1 s a pause (under
    p90 - 30 dB) of 150 ms or more: a piece of the neighbouring ayah at the file's edge (the review's frag.py shape);
  - lead and tail silence: time before the first and after the last frame over p90 - 25 dB.
  - A file is used only when clean and not fragment-shaped. A reader (20 files or more) is refused when fewer than
    98% of its files are clean, when its median lead or tail silence is under 0.1 s, or when **any** file is
    fragment-shaped (`--allow-fragments N` takes up to N, each left out). Tests pin al-Qahtaanee's pattern (18/63
    clean, 0.03 s median lead), Jibreel's (2 fragment files) and Ayman's.
  - The generator prints these counts per reader; after the test fetch they go in this file before the set is used.
- **Readers at hand:**

| reader | files | clean | fragment-shaped | median lead / tail | gate |
|---|---|---|---|---|---|
| Ayman_Sowaid_64kbps | 63 | 63 | 0 | 0.76 / 0.68 s | taken |
| Muhammad_Jibreel_64kbps | 195 | 192 (4:84, 26:2, 26:3 not) | 2 (4:84, 21:24) | 0.84 / 0.32 s | **refused** (taken with `--allow-fragments 2`) |
| Khaalid_Abdullaah_al-Qahtaanee_192kbps | 63 | 18 | 0 | 0.03 / 0.00 s | refused (not a jumps2 reader) |

  - Jibreel: 4:84 opens with a 100 ms speech-level burst, 0.6 s of quiet, then the ayah (the review's analysis); 21:24
    has a burst then a 0.26 s pause. Neither file, nor 26:2/26:3, is in any jumps2 or jumps reading (pool 36, 2, 18).
    Whether 2 of 195 counts as a reader "whose files carry fragments" is the user's call. Until then dev-jumps2 is
    Ayman alone (`--readers Ayman_Sowaid_64kbps`); its 26 readings are byte-identical to the first pass's Ayman
    readings, and Jibreel's are kept aside in `S/evalx/old/jumps2-dev/`. The old jumps set and the onset set use
    Jibreel too, so the same call applies to them.
  - Jibreel's edges also carry up to 25 dB of cross-cut reverb (the review's resid.py: 5 of 58 used heads, 10 tails,
    23-35 dB under speech, decaying, no onset). It is not recitation and passes both checks; noted, not changed.
- **Other rules:** an ayah recited as another of its surah (a refrain, e.g. 26:107/125) is never used; no ayah is in
  more than `--reuse` 2 readings of a reader; plans are shared by a split's readers. The manifest adds `split` and
  `group` and is read as a jumps manifest.
- **Splits, by reader and by surah (disjoint pools):**
  - dev: Ayman_Sowaid_64kbps (and Jibreel if allowed), pool 36, 2, 18, `--per 8`: 26 plans at hand (skip1 3, skip2 3,
    repeat 3, back 7, similar 3, far 5, null 2); 116 files fetched would give 8 per kind.
  - test: Ibrahim_Akhdar_32kbps and Nabil_Rifa3i_48kbps, pool 20, 26, 37, `--per 16`: skip1/skip2/repeat/back/far/null
    16 each and similar 5 (the pool's limit), 101 plans, 194 ayahs a reader.
- **Columns:** `jump2.*`, the same keys as `jump.*`. The CIs resample plans.
- Files are fetched only with `--fetch` (1.5 s apart, `--fetch-max` 400) into `data/bench/cache/<reader>/`. The audio
  stays in `data/bench/jumps2/` and is never played or uploaded.

## Paired CIs: how to read them

- Every paired cell of the second sets now shows how many clusters differ between the two arms (`x [lo hi] d/n` in
  the text, `"differ"` in the JSON). A paired interval is only as wide as the differing clusters make it.
- **No cluster differing gives a zero-width interval, which estimates nothing**: such a cell prints
  `n.e. (0/n differ)`. For a per-reading percentage the exact statement is the rule of three on clusters: with 0 of
  n plans differing, the true difference is within ±300/n points at 95% (n = 24: ±12.5). The first report's
  "X7R1 paired follow 0 ±0" on dev-jumps2 was such a case, not a precise estimate.
- So the paired targets are properties of an arm pair, not of the set. A paired half-width is about
  1.96·√(D·deff/N) for N readings of which a share D differ (deff about 1.4 from dev). With jumps2 test's 170 jump
  readings, **paired ±5 holds only for arm pairs that differ on 8% of readings or fewer**. Paired wrong%, where arms
  differ on 15-20% of readings, gives about ±7-8.
- Per jump kind (16 plans, 32 readings at p about 0.8), the absolute CI is about ±17, and ±36 for similar (5 plans).
  `power.py` now uses those per-kind targets.
- `am2.wrong/min` runs at 0.24/min for A1, so the ±0.14 absolute half-width is ±59% of the rate. What matters for
  arm comparisons is the paired half-width: ±0.06/min for X7R1 (4 of 37 blocks differ) and ±0.22 for X6R0 (8 of 37).
  Differences under about 0.1/min cannot be resolved on amateur2.

## Held-out evidence

- **amateur2 test/dev shards.** 21/41/61/72 (test) and 50/68 (dev) are in no training list:
  - `nn_data::bench_shards` and qv-gpu's run-gpu.sh refuse them;
  - runs E/F/G (gb) took the other 73 HF shards (manifests);
  - the dev shards enter only as the validation reciter `tlogdev`.
  - Recordings found in any other local parquet shard are dropped by byte hash. That covers only the 10 tlog shards
    held locally as parquet (data/tlog: 4/20/36/52 and the six bench shards). It does not cover the 27 feats-c/tlog
    training shards (features only), nor the other ~42 of gb's 73 HF shards, which are not on disk. DESIGN §31 found
    55 of 27,532 held-out clips recurring feature for feature in feats-c/tlog, each filed there under another ayah
    (so not teaching the bench's answer). Scaled to 73 shards and 176 readings, about 3 amateur2 test readings may
    hold audio gb heard in training under a wrong label. A feature-level dedupe against feats-c/tlog is not done.
  - tlog has no speaker ids, so a user may recur in trained shards, and between amateur2 dev and test: **dev/test and
    test/training independence is by shard and by recording only** (0 recording hashes shared between
    clips-test.tsv and clips-dev.tsv).
- **jumps2 test readers.**
  - Ibrahim Akhdar: not in data/feats (HF everyayah, 35 reciters), not in feats-c/pro, not in feats-zaib.
    feats-site's `Ibrahim_Akhdar_64kbps` index is empty (0 utterances; that folder never fetched).
  - Nabil ar-Rifa'i: in no index. HF has `hani_rifai`, a different reader, and the exclusion test checks that his
    name does not match.
  - Both readers, and the zaib-style aliases `Ibrahim_Al_Akhdar` and `Nabil_Ar_Rifai`, are in
    `nn_data::bench_reciters`, so future qv-nn training drops them. The line `feats-site site Ibrahim_Akhdar_64kbps 700`
    (the test reader at another bitrate; it fetched 0 files) is gone from qv-gpu's scripts/kaggle/x6-shards.txt and the
    r2 package, and qv-gpu's load-time `x6::HELD_OUT` key match would drop it anyway. Two stale lists still have it,
    the old k0-k3 package list `S/gpu/train/ds/x6-shards.txt` and its copy `S/qvdata/kaggle/dataset/x6-shards.txt`
    (line 115 of both); do not reuse either.
- **jumps2 dev readers.** Jibreel and Ayman sat in `--valid-reciters` of runs D/E/F/G and X6/X7/a1/a2, as logged in
  their run.json/data.txt. For the Burn ancestors v3, v5f, v8a and v8d no flags are recorded; v3 trained on the
  everyayah.com site data, and data/feats-site holds `Ayman_Sowaid_64kbps` (584 utterances), while `qv train`'s
  default `--valid-reciters` names only al-Qahtaanee and Jibreel. So **Ayman may be a seen reader** for the gb
  lineage: dev-jumps2 numbers are tuning numbers, not held-out ones.
- **dev2 readers (Adel Kalbani, Bandar Baleela, Idris Abkar): not held out for any scored model.**
  - X6/X7 (local qv-nn) and a1/a2 (Kaggle prep) trained on feats-zaib, which holds all three: 0.63 / 0.82 / 0.77 h,
    including clips cut from the dev2 recordings themselves (round1.md).
  - models.toml labels X6/X7/a1/a2's data "public data only (gb's data and flags)". That is wrong: they trained on the
    X6 corpus (570.8 h: feats-c/pro, data/feats, feats-zaib with the dev2 readers, feats-site, feats-c/tlog,
    feats-tlog), not gb's 476 h. The correction is `S/evalx/models-toml.patch` (models.toml is not edited here).
  - gb lineage: runs D/E/F/G (f, gb) trained on HF everyayah pro shards plus tlog only (scripts/kaggle/run-{e,f,g}.sh
    FEATS; no zaib, and none of the three is in HF). Their ancestors v4, v5f and v5 trained with zaib (models.toml:
    "v3 data + zaib x2", "everyayah (HF) + site + RetaSy (all) + zaib"). So gb's initial weights saw the dev2 readers.
    models.toml does not record whether the v6-v8 "PRO" mix kept zaib.
  - Pro dev numbers (dev-long, dev-long2, dev-onset) for the X6/X7/a1/a2/gb lineage are therefore not held-out numbers.
  - Round 2 (round2.md) drops the three from every training list, but that makes dev2 clean only for arms that do
    not start from gb: the random-init teachers t2 and t3. Every gb-init arm (t1, c0, the aug arms, the kdT arms)
    inherits gb's weights, and through them v4/v5f's zaib data. Its dev2 numbers are partly not held out, like gb's.
    For held-out comparisons use jumps2 test, amateur2 and amateur dev, and compare Round-2 students with c0
    rather than reading their dev2 numbers as clean.
- **Dev2 exclusion (user decision, 28 Nov).**
  - `nn_data::bench_reciters` now adds every reader folder of `DEV_SETS` (data/dev2).
  - qv-nn's X6 corpus drops them by name key and moves their utterances to validation. Test
    `dev2_readers_are_kept_out_of_training`: the zaib names, `adel_kalbani`, a long-set reader and `tlogdev` match; the
    other zaib readers, Alafasy, hani_rifai and tlog do not.
  - Existing models are unchanged.
  - Not covered here:
    - the Burn trainer (`qv train`) trains on whatever `--feats` holds except `--valid-reciters`, so its scripts must
      list the three;
    - qv-gpu's own `qv_data::x6`, which the teacher task changed: `x6::HELD_OUT` (round2.md).

## Dev pro truth: Bandar Baleela and Idris Abkar 036

- **Bandar Baleela.** His dev2 stamps are all [0, 80] ms. `qv dev2-align` force-aligns gb's block posteriors (bench-drift's
  aligner path) with a Viterbi over the isti'adha, the basmala, then every unit of the surah in order
  (qv_track::align). The words go to `data/bench/evalx-dev2/<reader>/<surah>.json` in dev2's format, and `dev-long2`
  reads them. This is dev truth only.
  - **Caveat:** these stamps are gb's own timing. Bandar's onset and latency numbers on dev-long2, and anything tuned on
    them, are measured against gb and lean towards A1-like arms. A cross-alignment with v5 (keeping only words where
    both agree) is not done.
- **Checked against the files that have stamps** (`--check`; aligned minus stamped word start):

| file | words | median | median abs | p90 abs | within 0.2 s |
|---|---|---|---|---|---|
| Adel 036 | 731 | -0.120 s | 0.120 | 0.240 | 80.2% |
| Adel 056 | 379 | -0.120 s | 0.120 | 0.240 | 78.1% |
| Idris 056 | 381 | +0.040 s | 0.050 | 0.120 | 92.7% |
| Idris 036 | 725 | -0.390 s | 2.650 | 32.3 | 10.2% |

  The alignment is about as close to the zaib stamps as the stamps are to each other's bias (the harness re-times
  each reader by its median bias anyway).
- **Idris Abkar 036** is not a tracker failure: its truth and audio are unusable.
  - Stamps and alignment disagree by up to 47 s (36:41-36:59 drift to -47 s, 36:1-7 and 36:70-72 by +5..12 s) and
    agree only at a few anchors.
  - X6R0's posteriors on it (Round 1's dev dir) decode greedily to 1207 units for a surah of 4437 (Adel 036: 4132).
    At the stamped ayah starts, the first 10 units are 7-10 edits from the text (Adel: mostly 0-4).
  - The file is 10-17 dB quieter than the other dev2 files (mean -35.1 dB against -17.9 to -25.2).
  - It should stay out of every dev number. Below it is shown both ways, as asked.

## Baseline (A1, X7R1, X6R0; lead on, verify whole by v5)

`S/evalx/pan/v5/matrix.{json,txt}` (amateur2, blocks) and `matrix.runs.json` (run clusters); `S/evalx/dev4/` (dev-amateur2,
dev-jumps2, dev-long2) and `S/evalx/dev4/x/` (dev-long2 without Idris 036). X7R1 = `S/x7/avg/model.qvw` r1 and
X6R0 = `S/x6/avg/model.qvw` r0, from nn-post into each directory's `post/`. CI = 95% bootstrap, ± = half-width,
n = clusters; d = paired difference to A1, with the clusters differing.

| metric (target half-width) | A1 | X7R1 (d vs A1, differ) | X6R0 (d vs A1, differ) |
|---|---|---|---|
| am2.wrong/min (0.3) | 0.235 ±0.140 | 0.272 ±0.166 (+0.037 [-0.021 +0.107], 4/37) | 0.581 ±0.342 (+0.346 [+0.073 +0.518], 8/37) |
| same, run clusters | ±0.148 (n 72) | (+0.037 [-0.034 +0.109], 6/72) | (+0.346 [+0.115 +0.630], 15/72) |
| phase.am2.read.prec% (2) | 99.29 ±0.57 | 99.24 ±0.64 (-0.05 [-0.22 +0.09]) | 98.63 ±0.87 (-0.66 [-1.02 -0.14]) |
| phase.am2.read.stable% (2) | 90.2 ±2.5 (runs: ±1.5) | 89.7 ±2.6 (-0.43 [-0.67 -0.18]) | 88.4 ±3.0 (-1.74 [-2.30 -0.93]) |
| phase.am2.cont.ok% (5) | 89.1 ±3.7 | 91.7 ±2.6 (+2.57 [+0.57 +4.97], 10/37) | 87.9 ±3.9 (-1.19 [-3.08 +1.32], 10/37) |
| am2.del% | 42.3 ±5.6 | 47.4 (+5.1 [+1.1 +10.8]) | 58.0 (+15.6 [+13.0 +21.6]) |
| dev am2.wrong/min (8 blocks) | 0.50 ±0.30 | 0.67 (+0.17 [+0.04 +0.38], 4/8) | 0.81 (+0.31 [+0.11 +0.67], 4/8) |
| dev jump2.all.follow% (Ayman, 24 plans) | 79.2 ±14.6 | 83.3 (+4.2 [0 +12.5], 1/24) | 75.0 (-4.2 [-12.5 0], 1/24) |
| dev jump2.all.wrong% | 91.7 ±10.4 | 83.3 (-8.3 [-20.8 0], 2/24) | 87.5 (-4.2 [-12.5 0], 1/24) |
| dev pro.wrong/min, all 6 files | 3.18 [0.73 6.65] | 3.41 (+0.23 [-0.38 +0.89]) | 4.07 (+0.89 [-0.46 +2.77]) |
| dev pro.wrong/min, without Idris 036 | 1.17 [0.48 1.95] | 1.01 (-0.17 [-0.46 +0.04]) | 0.96 (-0.22 [-0.54 +0.02]) |
| dev phase.pro.read.prec%, all / without Idris 036 | 83.6 / 97.5 | 86.6 / 98.1 | 87.9 / 98.1 |

- **amateur2 on the v5 pool:**
  - wrong/min: ±0.14-0.34 absolute (target ±0.3: met for A1 and X7R1, not X6R0) and ±0.06-0.22 paired;
  - read.prec ±0.57-0.87 (target 2: met); stable ±2.5-3.0 (target 2: **not met** with blocks; ±1.5 with run clusters);
    cont.ok ±2.6-3.9 (target 5: met).
  - X6R0 is worse than A1 on wrong/min, deletions, prec and stable. On this pool X7R1 is not separable from A1 on
    wrong/min (on the other three pools it is worse, below); it deletes more first units (+5.1 [+1.1 +10.8]) and
    continues better (cont.ok +2.6 [+0.6 +5.0]).
  - Blocks against run clusters: wrong/min CIs move little (±0.140 vs ±0.148), stable widens from ±1.5 to ±2.5.
- **Pool sensitivity** (same binary, verify by v5, blocks; each pool with its own nn-post posteriors):

| pool panel (judges) | readings / runs / blocks | A1 wrong/min | X7R1 d (differ) | X6R0 d (differ) | X7R1 d cont.ok% | X7R1 d del% |
|---|---|---|---|---|---|---|
| v5 (default) | 176 / 78 / 39 | 0.235 ±0.140 | +0.037 [-0.021 +0.107] (4/37) | +0.346 [+0.073 +0.518] (8/37) | +2.6 [+0.6 +5.0] | +5.1 [+1.1 +10.8] |
| gb (the first pass's pool) | 281 / 121 / 36 | 0.133 ±0.095 | +0.113 [+0.026 +0.223] (5/31) | +0.368 [+0.168 +0.592] (9/31) | +1.3 [0.0 +3.0] | +4.8 [+1.6 +8.5] |
| x7 | 252 / 121 / 34 | 0.264 ±0.178 | +0.144 [+0.063 +0.240] (8/28) | +0.228 [+0.053 +0.391] (9/28) | +2.0 [+0.4 +4.2] | +5.0 [-1.3 +10.4] |
| gb+x7+x6+v5 (all agree) | 114 / 57 / 33 | 0.018 ±0.020 | +0.110 [0.000 +0.192] (3/31) | +0.183 [+0.026 +0.290] (4/31) | +0.9 [-1.0 +4.7] | +1.6 [-5.5 +7.1] |

  - The first report (gb pool, run clusters, verify by gb) had X7R1 +0.125 [+0.056 +0.198]; with blocks and verify by v5
    the same pool gives +0.113 [+0.026 +0.223].
  - If the judge's own arm were favoured, the x7 pool would narrow X7R1's gap; it widens it. The review's bias
    hypothesis is therefore not borne out for this pair, but the pool still decides the size of the gap (0.04 to 0.14
    per min) and the absolute rates (A1 0.02 to 0.26 per min). Quote amateur2 numbers with their panel.
  - X6R0 is worse than A1 on every pool; X7R1 deletes more first units on every pool where the CI excludes 0.

- **Dev numbers are for tuning only** and their CIs are indicative: dev amateur2 has 8 text-disjoint blocks, dev-jumps2
  one seen reader, and dev pro 5-6 files from 3 readers (files of one reader are not independent, and percentile
  bootstrap over so few clusters is too narrow). Draw no arm conclusions from dev pro intervals.
- **jumps:** the absolute half-widths on dev-jumps2 (24 jump plans, one reader) are ±10-17. Scaled to jumps2 test's
  85 jump plans x 2 readers (170 readings, deff 1.4), follow is about ±7 absolute; paired CIs depend on the pair (above).

## Identity

`qv-evalx2` against Round 1's final binary `S/r1/qv-r1` (no QV_X_HYP_* env): `bench-latency --matrix --sets
jumps,amateur --amateur 40 --verify whole --modes on --arms A1`. Of 1546 JSON leaves, 0 differ and 0 were added. The
text reports differ only in the CPU-time lines (front end ms, cost columns). Files: `S/evalx/ident2/`.

This holds on deterministic paths only. The review's wider check (qv-fix against the first evalx binary,
`--sets onset,long`, all five modes, `S/review-stats/ident2.sh`) found 607 of 29,129 leaves differing: the mic modes
add the measured compute time to the display, so A1 mic100 and every `*.common` column (the onsets reached in every
arm and mode) vary from run to run. That predates evalx. Identity checks should use `--modes on,off,bare` or
post-arms only.

## Tests

`cargo test -p qv` in the copy: 121 passed, 2 failed, 1 ignored; `cargo clippy -p qv --all-targets`: no warnings in qv. The 2 failures are
`data::tests::batches_replay_run_{d,e}`, golden loader hashes in debug builds, which fail the same way on the pristine
copy (`S/evalx/test-base-golden.log`).

New or changed tests:
- amateur2: choose under a panel (whole clips once, runs left short skipped, seeded, a missing judge fails a clip,
  `+edges`), panels (parse, names, prefixes), render, candidates;
- amateur2_pool: the pool cache round trip with several judges and missing verdicts, the first format read as gb, edges;
- jumps2_edges: al-Qahtaanee's, Jibreel's and Ayman's patterns, fragment shape, cut edges;
- jumps2: split readers and surahs, manifest compatibility;
- `plans_with`: allowed ayahs, refrains, reuse cap;
- `closes`: cut, run-on and either ending;
- latency_sets2: column order and visibility, text-disjoint blocks across shards, `--only !` and `!@r1`;
- latency_boot / mreport: differing clusters, `n.e.` cells, clusters matched by key;
- dev2-align: sequence, json round trip;
- nn_data: dev2 exclusion.

## Commands

```
cd ~/Code/rust/quran-voice; B=S/evalx/qv-evalx3
$B amateur2-pool --set test --jobs 2 --judge v5=runs/v5 --judge x7=S/x7/avg/model.qvw:1 --judge x6=S/x6/avg/model.qvw:0
                                              # ~35 min a set for three judges; --summary prints the panels' readings
$B dev2-align --check                         # Bandar's stamps -> data/bench/evalx-dev2/, prints the check table
$B jumps2-gen --split dev --readers Ayman_Sowaid_64kbps   # files at hand; prints the edge gate per reader
$B jumps2-gen --split test --dry-run --fetch  # the 388 test files; after the fetch is approved: --split test --fetch
$B nn-post --weights W --r R --sets amateur2,jumps2 --out DIR      # dev sets in their own run
$B bench-latency --run runs/kaggle-g/runs/g-b/avg --matrix --sets amateur2,jumps2 --verify whole --verify-run runs/v5 \
  --jobs 2 --arms A1 --post-arm X7R1=DIR7:1:0.854 --post-arm X6R0=DIR6:0:0.856 --pair X7R1 --out OUT
# Round-1 hyp arms: the same again with --only '!@r1'; another pool: QV_AM2_PANEL=gb (nn-post and bench-latency both)
```

Scripts: `S/evalx/fix3.sh` (panels, `!@r1`, dev, identity), `S/evalx/power.py` (half-widths and differing clusters from
a matrix.json), `S/evalx/keys.py`.

## Open

- **jumps2 test needs a download** (388 files, about 37 MB):
  - 194 from https://everyayah.com/data/Ibrahim_Akhdar_32kbps/ and 194 from .../Nabil_Rifa3i_48kbps/;
  - list in `S/evalx/jumps2-test-urls.txt`;
  - Nabil's folder name is unverified: fetch one file first.
  - Both readers must then pass the edge gate; a refusal stops the generator.
  - Two readers is fewer than the 6 wanted. More test readers need option B (whole ayahs cut from the held-out
    long-form recordings at real pauses), which needs the user's approval.
- **Jibreel**: refused by the strict gate (2 fragment-shaped files of 195, unused). The user decides whether he stays
  out (dev-jumps2 Ayman only) or comes back with `--allow-fragments 2` (52 readings, as in the first pass).
- **dev-jumps2 at 8 per kind** needs 116 files (58 each for Jibreel and Ayman, about 18 MB):
  `S/evalx/jumps2-dev-urls.txt` (Ayman's 58 only if Jibreel stays out).
- amateur2 test on the v5 pool has 176 readings in 39 blocks: phase.am2.read.stable% misses its ±2 target.
- `amateur2.rs` is 322 lines.

## Held-out test baseline, 28 Nov (main session)

jumps2 test fetched after approval: Ibrahim_Akhdar_32kbps passed the edge gate (194/194 clean). Nabil_Rifa3i_48kbps was refused
(0/194 clean: median lead 0.02 s, tail 0.00 s, so a clipped ending cannot be ruled out). Option B (cutting ayahs from long-form
recordings) was declined by the user, so jumps2 test is **one reader, 84 readings** (`jumps2-gen --split test --readers
Ibrahim_Akhdar_32kbps`). dev-jumps2 = Jibreel (`--allow-fragments 2`, user-approved; 4:84 and 21:24 never used) + Ayman,
112 readings.

`S/evalx/test4.sh` (qv-evalx3, v5 verifier, QV_AM2_CLUSTER=both), `S/evalx/test4/{matrix.json,power.txt}`:

| metric | A1 | X7R1 (paired vs A1) | X6R0 (paired vs A1) |
|---|---|---|---|
| am2 wrong/min | 0.23 ±0.14 | +0.04 ±0.06 | +0.35 ±0.22 |
| am2 read prec % | 99.29 | −0.05 ±0.16 | −0.66 ±0.44 |
| am2 read stable % | 90.17 | −0.43 ±0.25 | −1.74 ±0.69 |
| am2 cont ok % | 89.1 | +2.57 ±2.20 | −1.19 ±2.20 |
| jump2 follow % | 90.5 | +2.7 ±5.4 | +2.7 ±5.4 |
| jump2 wrong-first % | 58.1 | +1.4 ±9.5 | +6.8 ±8.8 |

Held out, gb:c8 stays best. X7R1 ties on amateur2 except continuity (better) and stability (worse); X6R0 is clearly worse.
Wrong-first after a jump is ~58% on a never-trained reader too, so the jump problem is real, not a quirk of the old set.
