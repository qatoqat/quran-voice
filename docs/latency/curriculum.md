# Surah curriculum: al-Fatihah > al-Layl..an-Nas > Amma > al-Baqarah > everything (28 Nov 2026)

The user's order (28 Nov): "start training with fatihah > al-layl to an-naas > juz 30/amma > al-baqarah then with
the organized datasets". One feature against one control, both from random weights, in one Kaggle session. S = the
session scratchpad, R2 = `S/gpu/r2`, W = `S/surahcur`, TREE = `/home/q4t/Code/rust/qv-gpu`, A1 = gb:c8. Data sources
and what could be added later: [datasets.md](datasets.md). Nothing has been pushed.

**29 Nov update (the user's decisions): §10 supersedes §1, §2 and §5 for the package.** cur and shuf now drop tlog
and batch at most 2 readers, run 45,000 steps, and share Round 2 v2's changes (time-stretch 0.9-1.1x, the exclusion
list, the 20-reader held-out filter). The tables in §1-§2 are the first version's (with tlog).

## 1. Stages, on our data

Round-2 c0 list (no spliced items, HELD_OUT dropped), counted locally from the 126 x6-shards index JSONs with c0's
filters (`W/census.py`, `W/census.txt`; local only). Steps per epoch use the trainer's packing (`Corpus::batches`,
micro-batches of 16,000 frames, accum 2).

| Stage | Surahs | h | utts | ayahs | studio readers | studio h (%) | tlog h (%) | mean clip | steps/epoch |
|---|---|---|---|---|---|---|---|---|---|
| S1 | 1 | 8.51 | 7,607 | 7/7 | 19 | 0.14 (1.7) | 8.37 (98.3) | 4.0 s | 137 |
| S2 | 92-114 | 23.01 | 16,004 | 178/178 | 51 | 3.07 (13.4) | 19.94 (86.6) | 5.2 s | 351 |
| S3 | 78-114 (incl. S2) | 44.94 | 32,239 | 564/564 | 57 | 11.41 (25.4) | 33.53 (74.6) | 5.0 s | 688 |
| S4 | 2 | 43.81 | 9,879 | 273/286 | 52 | 18.85 (43.0) | 24.96 (57.0) | 16.0 s | 582 |
| S5 | 1-114 | 568.56 | 179,882 | 6191/6236 | 68 | 287.45 (50.6) | 281.10 (49.4) | 11.4 s | 7,778 |

- **Stage membership is exact.** Every index entry is one ayah (`ayah_from == ayah_to`), so no item spans stages.
- **al-Baqarah misses 13 ayahs** (2:102, 213, 221, 233, 235, 246, 249, 253, 259, 275, 282, 286 and one lost to filters):
  prep's 40 s cap. Bringing them back is a re-prep of whole ayahs, the user's call.
- **The early stages are learner audio.** S1 is 98% tlog over 7 texts; only 0.14 h of studio Fatihah. So the surah
  order is also a short-to-long (4-5 s vs 11.4 s) and learner-to-studio order. It is still one feature (the user's
  order), but a win cannot be credited to surah order alone; a length-only shortest-first arm would separate it
  (optional, the user's call).
- Excluded before counting: bench / held-out / valid readers 18.5 h, tlog pace filter 107.3 h, too short 3.9 h.
  Kaggle's a1 session saw 570.8 h before Round 2's HELD_OUT drop, so the session's counts differ by a few clips.

## 2. Schedule

| Arm | Init | Order | Steps |
|---|---|---|---|
| **cur** | random 192:4:768 (gb's shape, 10.6M), seed 8 | S1 2 epochs; S2, S3, S4 2.5 epochs each, 20% of their batches replayed from the earlier stages outside the current one; then S5 shuffled to the end | 30,000 |
| **shuf** (control) | the same weights | S5 shuffled from step 0: today's loader, byte for byte | 30,000 |

Both: lr 8e-4, warmup 2000, cosine over all 30k steps to 0.02 x lr (the t2/t3 recipe), c0's FLAGS unchanged (R 0,1,2
at 1:2:2, 2 producers, no noise bank, no pack, no KD, its existing tempo aug untouched), `--norm-from` gb (global
mel mean/std and unit table only), KEEP_EVERY 5000, average of the last 4 checkpoints, no `--anneal-hours` (a time
anneal would end the arms at different steps). Dropout, R draws and augmentation are seeded by (seed, step), so the
arms differ only in which items each batch holds.

Stage lengths are converted in the session from each stage's own epoch (`Loader::plan().len()`), so they follow
Kaggle's counts, not ours. Expected at our counts:

| Stage | steps | from | replay pool |
|---|---|---|---|
| S1 | ~274 | 0 | none |
| S2 | ~1,100 | ~274 | S1 |
| S3 | ~2,150 | ~1,370 | S1 (S2 is inside S3) |
| S4 | ~1,820 | ~3,520 | S1 + S3 |
| S5 | ~24,660 (3.2 epochs) | ~5,340 | (whole list) |

Why this schedule:

- **Fixed, not adaptive.** The review of the adaptive gate (W/hooks.md, review in the workflow log) found that it
  fires during warmup: from random, slice PER sits near 100% on the CTC blank plateau, so a "no 1-pt gain over 3
  evals" rule would end S1 and S2 at their minimum, before the model leaves the plateau, which is the point of the
  curriculum. Its τ rule was dead (gb trained on the slice clips) and resume after an eval was not exact. The
  adaptive rule (the user's) stays for a later arm, through the pace workflow's controller (S/pace/design.md §6.3),
  which shares these hooks.
- **S1 at 2 epochs, not more.** S1 maps 98% learner audio onto 7 canonical texts; more epochs risk teaching the text
  rather than the sound (al-Fatihah already gets ~13x the mean hours per ayah in S5 for both arms).
- **2.5 epochs per later stage** keeps S1-S4 at ~18% of N, so ~3.2 full epochs remain to wash out order effects;
  the literature (Wu et al. 2021, SortaGrad) expects curricula to help early and at small budgets, not at the end.
- **Replay 0.2** keeps the earlier stages alive without a second feature; it is fixed, so no back-off logic.
- Warmup 2000 covers S1, S2 and the start of S3 in both arms; S1 runs at lr ≤ 1.1e-4. Kept: changing warmup would be a
  second change.

## 3. From scratch, not from gb

- gb has seen the corpus about four times. From gb at lr 1e-4, S1-S4 would be fine-tunes on 8-44 h slices and S5
  would wash them out; a curriculum acts on early optimisation, which only a fresh model has.
- The user asked for a new model; dev2 stays clean (gb's ancestors trained on zaib, which holds dev2's readers).
- So **c0 cannot be the control** (gb fine-tune); shuf is. gb/c0 and A1 stay in the final matrix as references. No
  champion is removed before the user sees results.
- Risk: no 10.6M from-random run has been done on this trainer yet. A from-scratch arm at 30k steps may lose to A1 on
  every column; that says nothing about the curriculum, which is judged against shuf only.

## 4. Kill rules

Scored locally after the session, on both arms' `avg` and their 10k/20k/30k checkpoints (learning curves), with the
same binary and arm list as the Round-2 matrix. Tuning on dev only; test sets once.

| Check | Measure | cur passes if (vs shuf) |
|---|---|---|
| held-out pro PER | `qv bench-per-pro` (per-pro.md): Ibrahim + Nabil per ayah, long-form without Ellhidan, pooled | better by ≥ 0.5 pt or 5% relative, and no headline column worse by > 0.3 pt |
| amateur | dev am2 wrong/min (evalx.md, panel v5) | not worse by > 0.05/min (point estimate; ±0.30 indicative) |
| tracking | dev-long2 pro wrong/min without Idris 036; onset on→L p50 | not worse by > 0.05/min; not worse by > 10 ms |
| text-order guard | jumps "similar" follow% and wrong-first %; a regenerated local jumps set whose pool includes 78-114 and 2 (jumps-gen, whole ayahs) | not worse beyond its CI |
| persistence | cur - shuf at 10k, 20k, 30k | a gap that closes to within CI by 30k is reported as "faster, not better", not as a win |
| budget sanity | shuf's held-out pro PER at 30k | if > 2x A1's (Ibrahim 6.87 → > 13.7%), the budget is too small for any verdict; report and propose 45k (needs the user's OK; no automatic restart) |

In-session stops are run-gpu.sh's own: build failure, HELD-OUT CHECK FAIL, loss not falling, deadline.

## 5. GPU-h

| Item | Wall | GPU-h at 1x | at 2x |
|---|---|---|---|
| cur + shuf side by side, 2xT4, 30k steps (0.35 s/step from a1/a2, + 420 s setup) | ~3.0 h | **3.1** | 6.2 |
| fallback 45k | ~4.5 h | 4.6 | 9.2 |
| local scoring | ~2 h CPU per arm (nn-post + bench-per-pro, under heavy.sh) | | |

Package limits: CAP 250 min, deadline 14,400 s (room for 0.46 s/step; an arm cut by the deadline has no avg.qvw).
Round 2 alone is ~33 GPU-h at 2x billing: check the billing rate before pushing.

## 6. Build

Code in TREE (uncommitted; the pre-change crates are in `W/pre-qvgpu-crates.tgz`):

- `crates/qv-data/src/stages.rs` (212 lines): `--stages` (surah ranges joined by `+`, stages by `;`),
  `--stage-epochs`, `--stage-replay` (0-0.5), `--reciters-per-batch k`; `Curriculum` (pools, replay pools, stage
  starts) and `StageLoader`. Every batch is a function of (seed, flags, corpus, batch index), so a resume is exact at
  any batch; with none of the flags the trainer takes today's `Loader::new` path.
- `crates/qv-data/src/stages/tests.rs`: flags parse and default off; flags-off plan equals today's; stages hold only
  their surahs and the replay share; batches hold at most k reciters; resume is exact across stage switches.
- `data.rs`: `Loader::over(items, (tag, per_batch), ..)`, which `Loader::new` wraps.
- `qv-gpu-train`: `train.rs` runs one segment per stage and writes `data.stages` (flags + starts) into checkpoint meta;
  a resume refuses a mismatch. Save/prune helpers moved to `ckpt.rs` (train.rs 280 lines).
- Package script: `R2/mk-cur.sh` builds `R2/ds-cur` (bundle-gpu.sh: the next version of the private qwesdme/qv-r2-src,
  no quran.com-derived data; the session builds its reference from the public API) and `R2/cur` (qv-r2-cur).

**Status at writing:** code written; `cargo test -p qv-data -p qv-gpu-train`, clippy and the local d-48 smoke
(`W/smoke/run.sh`: flags-off batches equal the old binary's byte for byte, the stage table, a d 48 run killed and
resumed across a stage switch with the same loss lines, a resume with other stage flags refused) are queued
behind heavy.sh; `mk-cur.sh` has not been run, so `R2/ds-cur` and `R2/cur` do not exist yet. Do not push until all
three pass.

## 7. Push (the user runs these)

Preconditions: the tests and the local smoke pass; `R2/mk-cur.sh` has built `ds-cur` and `cur`; the billing rate is
known; the user approves 30k (3.1 GPU-h at 1x) or 45k (`N=45000 R2/mk-cur.sh nods`).

```
cd /home/q4t/Code/rust/qv-gpu && K='data/kaggle/.venv/bin/python3 scripts/kaggle/kaggle4.py'
S/gpu/r2/mk-cur.sh                                    # builds ds-cur and cur; pushes nothing
$K datasets create -p S/gpu/r2/ds-cur                 # if qv-r2-src does not exist yet (replaces round2.md's ds step)
$K datasets version -p S/gpu/r2/ds-cur -m "stages"    # otherwise
$K kernels push -p S/gpu/r2/smoke                     # round2.md's smoke, if not run yet (same tree, stage flags off)
$K kernels push -p S/gpu/r2/cur                       # ~3.1 GPU-h at 1x; pass: HELD-OUT CHECK PASS, "stage 1..4 from
                                                      # batch" lines in cur's log, both losses fall, avg.qvw for both
```

The new qv-r2-src version also serves the Round-2 packages: with no stage flags they run today's loader (the smoke's
byte-for-byte check, once it passes).

## 8. Stage 5 and the organised data

- In this run S5 is c0's whole list, shuffled: the same as shuf, so the comparison stays one feature.
- `docs/latency/pace.md` does not exist yet; the pace workflow's design (S/pace/design.md) puts reader-coherent
  batches first (rc2: at most 2 readers per batch, against c0), then a slow-to-fast pace sampler (pf fixed, pa
  adaptive) with replay and a full-mix floor. Units of coherence are recording sets, and tlog is one pool (no
  speaker ids).
- Hand-over, one rung at a time, each in the matrix against its own control:
  1. if rc2's price passes, `cur-rc2` vs `shuf-rc2`: the same two arms with `--reciters-per-batch 2` in every stage
     (the flag already exists in stages.rs);
  2. if pf or pa wins over rc2, S5 is handed to the pace sampler (the pace κ schedule starts at S5's first batch),
     against cur-rc2;
  3. new sources from datasets.md (zaib's new readers, everyayah.com full band, more tlog) enter only after the user
     approves the download, as S5 additions in their own arm, after HELD_TOKENS covers all 20 bench readers.
- Never mixing reciters inside an item holds throughout: Round 2 refuses `--context/--concat`, and stages only
  choose which whole clips a batch holds.

## 9. For the user

- Approve 30k or 45k steps, and say whether the T4 x2 account is billed at 1x or 2x.
- Keep S1's 98% learner audio as it falls (default), or add a source-balanced pair of arms (a second feature).
- Lift the 40 s prep cap for al-Baqarah's 13 longest ayahs (re-prep, whole ayahs only)?
- Listen to test2's Kameny and Diban recordings: they look non-Hafs (datasets.md §4).

## 10. Round 2 v2 (29 Nov): no tlog, reader-coherent batches, 45k steps

The user (29 Nov): time-stretch narrowed; reader-coherent batching; tlog is mixed/anonymous speakers, so exclude it
from training or train on it later, and keep it for testing and benchmarks; the exclusion list; 45k steps.

- **Time-stretch 0.9-1.1x** for every Round-2 arm (run-gpu.sh FLAGS; `--tempo-keep 0.3 --tempo-keep-words 5`
  unchanged). Every arm, cur and shuf included, differs from gb's lineage (0.8-2.0x) here; c0 stays the control
  of the gb-init arms, shuf the control of cur.
- **Reader-coherent batches** (`--reciters-per-batch 2`) in **both** cur and shuf, so they still differ only in
  order. Locally (no tlog, full list, epoch 0): 7,543 batches, at most 2 reciters a batch (`x6::key`), 1.79 on
  average. Persons are never more than keys: the only alias pair with two keys (minshawi / menshawi / Minshawy)
  splits one person in two, and no kept key holds two persons once tlog is out. The packing costs about 20% more
  batches than mixed ones (13.4k of 16k frames filled on average).
- **tlog out of cur and shuf** (`--exclude-reciters tlog`; data.txt and stage.txt print it: 106,971 utterances,
  281.10 h locally). tlog stays in the test and benchmark sets (amateur, amateur2) as before. **Reading, for the
  user to overrule:** the note was about batching, so only the reader-coherent arms drop tlog; the gb-init arms
  (t1, c0, the aug arms, kdT) keep it as in round2.md, and c0 remains their control.
- **Exclusion list** in every arm (round2.md appendix, v2): locally 11,944 of 11,944 rows found, all at their listed
  index, 26.55 h out of the full list, 7.12 h of them outside tlog.
- **Muhammad Al Luhaidan held out** (29 Nov, after review): test3's Mohamed Ellhidan may be him (per-pro.md,
  unresolved), so zaib's Luhaidan (190 clips, 0.72 h) left every list, cur's included. The user can bring him back.
- **45,000 steps** (`N=45000 R2/mk-cur.sh`).

Stage table without tlog (local counts, `qv-gpu-train data` with cur's flags, micro-batches of 16,000 frames, k = 2,
accum 2; the session recomputes it from Kaggle's shards):

| Stage | Surahs | utts | h | batches/epoch | steps (from - to) |
|---|---|---|---|---|---|
| S1 | 1 | 78 | **0.13** | 13 | 0 - 13 |
| S2 | 92-114 | 1,825 | 3.01 | 116 | 13 - 194 |
| S3 | 78-114 | 6,565 | 11.16 | 360 | 194 - 757 |
| S4 | 2 | 3,175 | 18.02 | 500 | 757 - 1,538 |
| S5 | 1-114 | 70,824 | 279.62 | 7,543 (3,772 steps) | 1,538 - 45,000 (~11.5 epochs) |

- **S1 is below a usable size.** al-Fatihah was 98% learner audio; without tlog it is 78 studio clips (0.13 h): 13 steps, all inside the warmup at lr under 6e-6, so in practice S1 does nothing.
  The package keeps the user's order as it is (no silent fix). Options, the user's call:
  1. merge S1 into S2 (`--stages "1+92-114;78-114;2"`, epochs 2.5,2.5,2.5): the order stays short surahs first;
  2. more studio al-Fatihah: every studio reader of the unused HF everyayah shards and everyayah.com folders reads
     it (about 60 readers, about 0.5 h; a download, needs approval);
  3. many more S1 epochs (for example 20, 130 steps): 78 clips of 7 texts repeated, the text-memorising risk §2
     names;
  4. leave it (today's package).
- **Repetition.** Without tlog the list is 279.6 h, so 45k steps are about 11.5 epochs (30k with tlog was about
  3.2). Both arms see the same budget; the persistence check (cur - shuf at 10k, 20k, 30k, 45k) still applies, and
  dev/test PER at the 10k-step checkpoints shows whether the late epochs overfit.
- S2-S4 lose 87%, 75% and 59% of their hours: they are now studio-only stages.

**Package** (`R2/cur`, qv-r2-cur): 45,000 steps per arm; DEADLINE 32,400 s and CAP 560 min leave room for 0.7
s/step (an arm cut by the deadline has no avg.qvw) and stay under Kaggle's 12 h. Estimate: the smoke's gb-shaped
arms ran 0.41 s/step (1 producer, the other GPU busy) under the old stretch, whose items were about 17% shorter on
average; at 0.9-1.1x about 0.5 s/step, so about 45,000 x 0.5 + 600 s = 6.4 h wall: **~6.4 GPU-h at 1x (4.9-8.9 h
for 0.39-0.7 s/step), ~12.8 at 2x**. The local smoke (d 48 on the CPU) checks the flags, not the speed.
Push order and the other kernels: `S/r2v2/push.md`.

Local checks (`S/r2v2/check.sh`, under heavy.sh): flags off, the new binary's batches equal the old one's byte for
byte on a small set and on the full X6 corpus, and its training list is the old one's; the held-out check passes
(20 readers); the exclusion list finds all 11,944 rows, all at their listed index; a d 48 run with every new flag
on, killed at step 10 and resumed, gives the same 41 loss lines as an uninterrupted run (29 Nov rerun after review:
the old and new binaries share one bench list, Luhaidan in it; the small set sits in Kaggle's folder layout).

