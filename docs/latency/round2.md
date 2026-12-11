# Round 2: the queue

One feature per model. Every arm goes into **one final matrix** (same binary, same arm list) on the old sets
(onset, long, amateur, jumps) and the evalx sets (amateur2, jumps2). Tuning is on dev only (dev-long2, dev-onset,
dev-amateur2, dev-jumps2, dev-amateur), and the test sets are scored once, at the end. S = the session scratchpad,
R2 = `S/gpu/r2`, G = `runs/kaggle-g/runs/g-b/avg`. Names follow docs/MODELS.md. The Kaggle recipe, held-out lists and
session safety are in the appendix (written with the packages).

**Controls.** The Kaggle students are compared with **c0**: a1's recipe without spliced items and without the
held-out readers. Every earlier model spliced, so no student is compared with a1. The local arms (0, 7a, 8a) are
compared with their own base weights. A1 and X7R1 are in every matrix as references.

**Dev caveats** (evalx.md): dev pro is 6 files of 3 seen readers (gb lineage). Bandar Baleela's truth is gb-timed.
Report every dev pro number with and without Idris Abkar 036, which most arms lose from the cold start. Dev amateur2
has 8 blocks, and dev-jumps2 is 56 plans of two seen readers (Ayman + Jibreel, 112 readings; it was Ayman alone
before 28 Nov), so dev CIs are only indicative and gates use point estimates. Quote amateur2 numbers with their panel
(default v5). O-TIL is an upper bound: tlog (dev-amateur, dev-amateur2) and zaib (dev-long2) may be in tilawa's
training audio, and its latency is measured under our frame law.

**Changed 29 Nov (s123, tilawa.md §5): every Round-2 gate.**

- **Jump primary metric** = bare-mode jExcl (`jump2.all.wrong-first-excl-cont%`) + wrong-dwell mean/p90 + follow% +
  null false%. On-mode jump wrong% is anticipation-dominated (A1 on 65.6 vs bare 42.7) and is kept only for the
  display-policy item A. Every model and oracle is compared in bare mode; on (or antT) is the shipped display.
- **onset→L p90** = `pro.locked.common.p90` (`pro.locked.p90` hits its 2000 ms cap for every arm on dev). Its pool
  depends on the arms in the run: compare it within one run only.
- s123 broke the existing "with and without Idris 036" rule above: its dev pro numbers include Idris 036 only. The
  no-Idris rerun is item 1's pending step.
- **Round 1 note** (round1.md scoreboard verdict): the jump headroom is about 3x smaller in bare / jExcl, and it is
  policy-side, not hearing-side (O-TIL does not lower wrong-first). M1's kill still fires in every mode and metric
  (PD captures 0-18%). On dev the amateur oracle headroom is small in wrong/min (am2 −0.055, am 0 to −0.25) and
  +3.2 pt in precision, n.s.

## Queue

| # | Arm | What changes | Where | Est. hours | Kill rule (dev) |
|---|---|---|---|---|---|
| A | A1+antT2 (display policy) | anticipation shown Tentative; antT2 clears it as soon as the normal lock rule would lock | local replay | ~2 h code, ~1 h CPU | jump wrong-first (on) not ≥ 10 pt lower, am2 wrong/min > +0.1, onLc90 > +200 ms, or am2 unlocked > +0.5 pt (all vs A1 on) |
| 0 | `+cal` on a2R1 and X7R1 (re-try of Round 1's N1a stage 0 / QV_X_CAL, §33/§36) | temperature K and blank offset D baked into the head; no training | local | ~1 h code, ~3 h CPU | does not lower dev pro wrong/min, or raises dev am2 wrong/min by > 0.05/min |
| 1 | O-TIL (oracle; done on dev) | tilawa models-v1 log_probs mapped 43→36, through the tracker | local CPU | done | all clauses pass (pro without Idris 036: 0.42 vs X7R1 1.01): the gap is hearing → train our own T1-T3 |
| 1' | O-T1/T2/T3 (oracle): **the teacher step** (user, 28 Nov: tilawa is never a KD teacher) | the wide non-causal teachers' offline posteriors | Kaggle teacher (11.7 GPU-h) + local | ~3 h CPU per teacher | beats X7R1 by < 0.15/min on dev am wrong/min → skip 2 and 4 |
| 2 | gb/kdT (kd1, kd1b) | c0 + KD 0.5 toward the passing T1-T3 teacher, lag 2 (kd1b: lag 4) | Kaggle kdT (~2.2 GPU-h) | ~2 h CPU per arm | not ≥ 0.1/min better than c0 on dev am2, or ≥ 0.05/min on dev pro |
| P1 | A1+hold (tilawa.md idea 4) | stay Locked through weak frames and inter-ayah pauses | local replay | ~1 day code, ~1 h CPU | am2 stable not +2 pt, or J = 3·wrong% + unlocked% worse |
| P2 | A1+emargin, A1+onsetveto (idea 5) | edit-margin commit/veto on the greedy string; first lock must explain the audio back to the onset | local replay | ~2 days code, ~1 h CPU | pro cold wrong/start not lower, or first lock > +1 s |
| P3 | A1+flat2 (idea 6) | flat symmetric landing within ±2 ayahs in `jumps()` | local replay | ~0.5 day code, ~1 h CPU | null false > 0 (O-land: 6.2%), or far follow falls |
| 3 | gb/aug (+ 5 one-part arms) | c0 + the acoustic pack (level floor, AGC, noise tail, RIR, phone) | Kaggle aug (2.0 GPU-h) | ~2 h CPU per arm | not ≥ 0.1/min better than c0 on dev am2 |
| 4 | gb/kdT+aug (kdaug) | dropped (rule 3 fired; its kdT slot runs sw) | – | – | – |
| 4' | gb/sw (speaker switch, user 29 Nov) | c0 + `--switch 0.12,1.0,1.5`: 12% of the items are reader A's whole ayah k, a ≥ 1 s pause, another reader B's whole ayah k+1 | Kaggle kdT, GPU 1 (~0.3 GPU-h) | ~2 h CPU | not ≥ 0.1/min better than c0 on dev am2 (joined); guards in 4' |
| 5 | N1 tracker-matched loss | parked: N1a failed its kill rule in Round 1 | (Kaggle N1d) | 2-3 days code | runs only if 1 passes and 2 fails |
| 6 | N2a onset/occupancy head | frozen-trunk heads on c0R1 `.hid` + a tracker hook | local | ~2 days code, ~3 h CPU | see 6 |
| 7 | causal front end | the conv front end sees no rows after the frame's nominal end (−30 ms release) | Kaggle (~0.6 GPU-h) | ~2 days code | on→L p50 not ≥ 20 ms better than c0 |
| 8 | 20 ms frames | 8a: polyphase replay (two 40 ms streams offset by 20 ms); 8b: a real 20 ms model, parked | local (8a) | ~1 day code, ~3 h CPU | on→L mean not ≥ 8 ms better |

Order (changed 29 Nov, s123): A (antT2) and item 1's pro rerun first, then P1-P3 (all replay-only, on dev, both
modes), then 0 and the 6 gate (local, no user needed). P1-P3 come from O-TIL: it moves wrong/min to tilawa's level but
not stability (+2.0 vs tilawa's +8.4), unlocked (−0.9 vs −8.7) or pro unlocked (+1.5), so that part is tracker
policy. Push smoke → aug → kdT after 1's gate (the teacher push does not wait on O-TIL: user, 28 Nov). Earlier
order: start 0 and the 6 gate now. Push smoke → teacher + aug → kdT after 1's gate. Write
the code for 7 and 8a while Kaggle runs. Run the final matrix once every surviving arm has its posteriors.
Per-arm local hours are estimates: nn-post at R1 on all six sets, `--threads 2`, under heavy.sh. Add R0 and R2 only
for c0 and for arms that pass.

### A. A1+antT (anticipation shown as Tentative), added 29 Nov

- **Dev result** (tilawa.md §5, `S/s123/matrix`). A1+antT on vs A1 on: jump wrong-first 65.6 → 43.8, −21.9 [−33.3, −11.5]*;
  am2 wrong/min +0.000; onLc90 908 → 1020, +112 [0, +250]. All three kill rules pass on the point estimates. Gains:
  dwell −224 [−360, −111]*, pro wrong/min −0.08*. jExcl −3.2 n.s.: the gain is continuation locks at the onset.
- **Stability cost** (not in the kill rules): am2 stable −2.0*, unlocked +2.0*, cont.ok −5.2 [−8.3, −3.0]*; pro read
  stable −1.0*, proUnl +1.2*; onL50 +45*; dev-amateur stable −3.7, cont.ok −4.3, unlocked +3.7. Against A1 bare it
  keeps the jump gain and is better on onLc90 (1020 vs 1096) but worse on am2 stability: not Pareto-better than bare.
- **antT2** (next): clear the Tentative as soon as the normal lock rule (mass ≥ 0.6 at the filter top) would lock.
  "Never less locked than bare" is a hypothesis (antT keeps the mass-word pick that bare turns off). Kill: the three
  rules above plus am2 unlocked ≤ +0.5 pt over A1 on; pro and onLc90 also without Idris 036.
- **Final matrix**: A1+antT (or antT2) as an arm in both modes. Every Round-2 arm is scored under the same display
  policy: bare is the model comparison, on / antT the shipped display.

### 0. Calibration fix: a re-try of Round 1's N1a stage 0 / QV_X_CAL (§33/§36)

Relabelled 29 Nov (tilawa.md idea 10): both were tried before. Kept as is.

- **Why.** Round 1's N1a: the calibration point K1.25:D+0.25 recovered 111% of a2R1's long excess over X6R1, and the
  clean-dev point K0.6:D+0.5 recovered 67%. Neither has a CI, and old amateur got worse (2.53 → 3.51/min, 17
  readings). It is a candidate, not a finding.
- **Change.** `qv nn-cal --weights W --temper K --blank D --out W'` (new, in the R2 copy): multiply the head's weights
  and bias by K, then add D to the blank bias. Log-softmax of the result equals `latency_filter_events::calibrate(K, D)`
  exactly. Test: baked posteriors match `calibrate()` to 1e-5. Name: `gb/fsync+kd+t0.9b0.25:r1` style (as `gb/b2`).
- **Dev grid** (replay only, existing `--filter --cal`): K ∈ {0.6, 0.8, 1, 1.25} × D ∈ {0, 0.25, 0.5, 0.75, 1}, for
  a2R1 and X7R1, with X6R1 as the reference:
  ```
  B=S/evalx/qv-evalx3; for a in a2R1:S/gpu/train/score/a2/avg.qvw X7R1:S/x7/avg/model.qvw X6R1:S/x6/avg/model.qvw; do
    S/heavy.sh $B nn-post --weights ${a#*:} --r 1 --threads 2 --sets dev-long2,dev-amateur2 --out S/r2/cal/post/${a%%:*}; done
  S/heavy.sh $B bench-latency --run G --filter --filter-opts x=0.2,sigma=0.13,win=1 --verify whole --verify-run runs/v5 \
    --jobs 2 --sets dev-long2 --only '!Idris_Abkar__Murattal/036' --post-arm X6R1=S/r2/cal/post/X6R1:1:1 \
    --post-arm a2R1=S/r2/cal/post/a2R1:1:1 --post-arm X7R1=S/r2/cal/post/X7R1:1:1 \
    $(for k in 0.6 0.8 1 1.25; do for d in 0 0.25 0.5 0.75 1; do echo --cal a2R1@$k:$d --cal X7R1@$k:$d; done; done)
  # the same with --sets dev-amateur2 (if --filter does not take it: dev-amateur)
  ```
  Keep two points per arm. Choose by the sum of dev pro and dev am2 wrong/min, not by long alone (Round 1's
  corner pick).
- **Dev matrix** for those points (baked, nn-post, matrix on the dev sets): the point must not cost > 2 pt unlocked%,
  > 10 ms on→L p50 or > 100 ms cold p50. Pick one per arm.
- **Final claim.** Paired against its base, long pro wrong/min falls with a CI excluding 0, and am2 wrong/min does not
  rise with a CI excluding 0. If it passes, each later student also gets one dev-fitted `+cal` arm. The raw arm stays
  the one-feature comparison.

### 1. Teacher-posterior oracle (gate for KD)

**Replaced 29 Nov (s123, tilawa.md §5): the first step is O-TIL, done on dev.** tilawa models-v1 (`spliced-clean@1-int8`,
offline) log_probs, mapped 43→36 at frame level, released no earlier than tilawa emits (latency columns are upper
bounds). Gate against X7R1 on:

| clause | needs | O-TIL | |
|---|---|---|---|
| dev-amateur2 v5 wrong/min | ≥ 0.15 better | −0.472 [−0.689, −0.273]* (0.194 vs 0.666) | pass |
| dev-amateur wrong/min | ≥ 0.15 better | −0.26 on (1.80 vs 2.06); −1.03 bare, same mode (point) | pass (point) |
| dev pro wrong/min without Idris 036 | ≤ X7R1 + 0.1 | 0.42 [0.16, 0.69] vs X7R1 1.01 [0.44, 1.54], A1 1.17 (S/s123/matrix/pro-noidris.json, 29 Nov); with Idris 036 +0.48 | pass |

Pending rerun (dev only): `env RAYON_NUM_THREADS=2 S/heavy.sh unshare -rn S/s123/qv-s123 bench-latency --run G --matrix
--sets dev-onset,dev-long2 --jobs 2 --modes on,bare --arms A1,A1+antT --post-arm X7R1=S/s123/matrix/post/X7R1:1:0.854
--post-arm O-TIL=S/s123/otil/post/O-TIL:10:1.67 --only '!Idris_Abkar__Murattal/036' --pair X7R1 --out
S/s123/matrix/pro-noidris.json`. O-TIL's pro wrong s/min is lower than X7R1's (5.54 vs 6.53*), so the excess is
likely one file.

Diagnosis: on am2 the precision gap is acoustic (wrong/min −61% vs A1, tilawa's own −53%); not shown on dev-amateur
(O-TIL 1.80 vs A1 1.54, about 10 verified readings). Stability, unlocked and cold start keep our values: tracker
policy (P1-P3). Jumps: O-TIL's wrong-first equals X7R1's in both modes; landing policy (P3).

**User ruling (28 Nov): tilawa is a diagnostic only, never a KD teacher** (a student would plateau at tilawa's level and
inherit its training overlap with our benchmark sources). O-TIL's amateur result says the am2 precision gap is acoustic,
which is the case for training our own teachers: T1-T3 (11.7 GPU-h, below) stay the teacher step, and #2 distils from
whichever of them passes gate 1. The pro clause rerun is kept for the record.

The original plan follows, parked.

- **Change.** No student. The teachers' offline posteriors go through the tracker unchanged: t1 = gb/fsync's recipe
  at `wide:64:31` + aligned U-Net; t2 / t3 = d 384 / 288 from random init. Each frame hears about 14.6 s ahead, so
  only the precision columns count (wrong/min, far/min, cost3). Changed 29 Nov: jump wrong-first% is dropped from
  them (better hearing does not move it: O-TIL ties X7R1); bare-mode jExcl, wrong-dwell and follow are report-only,
  with no jump kill on teachers.
- **Prior.** O-gbwide (gb's own causal weights run wide, untrained for it), on the old dev sets with Idris 036
  included: pro wrong/min 4.16 vs A1 4.59 and X7R1 4.93 (CIs about ±4), dev am 2.61 vs A1 2.22 and X7R1 3.00
  (`R2/score/matrix-dev/matrix.txt`). More context alone, without training, does not point better.
- **Gate.** The best O-T must beat X7R1 by ≥ 0.15/min on dev am wrong/min (dev-amateur2 v5 and dev-amateur), and be
  no worse than X7R1 + 0.1/min on dev pro wrong/min without Idris 036. If the teacher does not hear better (dev
  held-out CTC / PER no better than gb), training failed, not the idea: re-run or stop. If it hears better but does
  not point better, **skip 2 and 4** and do not push kdT, which saves about 2.2 GPU-h.
- **Commands** (after the user pushes and downloads the teacher):
  ```
  SRC=S/evalx/src R2/score-teacher.sh build     # evalx + Round 1 + teach.patch; check teach.patch applies first
  for t in T1 T2 T3; do R2/score-teacher.sh oracle $t <teacher out>/qv/train-${t,,}/avg.qvw; done   # never under heavy.sh
  R2/score-teacher.sh matrix R2/score/oracle T1 T2 T3          # dev; oracle arms appear as O-T1..3
  SETS=dev-onset,dev-long2,dev-amateur2,dev-jumps2 ...          # again on the evalx dev sets, if the rebuilt binary has them
  R2/score-teacher.sh lead T2                                   # spike lead: sets --kd-lag before the kdT push
  ```

#### 29 Nov: gate 1 on dev, no teacher passes (TARM = none)

T1 (gb init, 3000 steps), T2 (random init 384:8:1536:2, 53,837 steps) and T3 (random init 288:6:1152:3, 68,225
steps) all passed VERIFY plus the held-out and exclusion checks. Weights are `teacher-out/qv/train-t{1,2,3}/avg.qvw`
(mean of the last 4 checkpoints; md5 4f150414 / 5edffce2 / 7fe40923, matched by path, not recorded in the logs).

- **Setup.** qv-teach has no dev2 sets, so `R2/gate1/qv-t2` (md5 33ac6b20) is the main tree plus teach.patch (2 of
  its 3 mod.rs hunks clash with main's `MaskCfg::Wide`; the helpers and the wide test were added by hand, `wide_tests`
  passes). Posteriors: `qv-t2 nn-post --r 1` at `wide:64:31 aligned`, one whole forward per recording, release
  "frame:1 NOMINAL", on dev-long2, dev-amateur, dev-amateur2, dev-jumps2 (`R2/gate1/post.sh`; out in
  `R2/score/{T1,T2,T3}/post`, `R2/score/O-gbwide/post-dev2`). The new O-gbwide posteriors are byte-identical to
  qv-teach's (147/147 amateur, 4/4 long). Matrix: aug-score's binary and flags (`S/s123/qv-s123`,
  `QV_AM2_CLUSTER=both`, `--verify whole --verify-run runs/v5`, `--amateur 40`, `--modes on,bare`) with `--pair X7R1`
  (`R2/gate1/matrix.sh main noid joins`). A1, X7R1 and c0R1 reproduce aug-score exactly; noid reproduces s123
  pro-noidris (X7R1 1.0054, A1 1.1730, O-TIL 0.4189); the joins run equals the main matrix on 424/424 am2 metrics.
  Hearing: per-ayah greedy PER and CTC/unit with c0gap's qv-hear (`R2/gate1/hear.sh`, `hear-sum.txt`).
- **Amateur gate = joined dev amateur2** (user, 29 Nov: speaker switches matter in real use). am2-single
  (`QV_AM2_SINGLE`) is a diagnostic only and was not run; am2 clip-1 PER stands in for it.

Values on mode, paired arm − X7R1 with the binary's 8-block CI (* = excludes 0). Oracle latency columns are nominal;
onLc90's common pool is empty because T2/T3 never lock. Files: `R2/gate1/gate.txt`, `matrix.{json,txt}`,
`noid.{json,txt}`, `hear-sum.txt`, `joins/rep-am2-on-block.txt`.

| arm | am2 joined w/min | am w/min | pro w/min without / with Idris 036 | far/min am2 / pro without Idris 036 | cost3 am2 / am | am2 prec / unl | am2 PER clip 1 / clips 2-4 | bare jExcl | gate |
|---|---|---|---|---|---|---|---|---|---|
| X7R1 | 0.666 | 2.06 | 1.01 / 3.41 | 0.166 / 0.12 | 12.03 / 30.43 | 98.6 / 8.2 | 16.10 / 22.39 | 17.4 | ref |
| A1 | 0.499, −0.166 [−0.383, −0.043]* | 1.54, −0.51 | 1.17, +0.17 / 3.18 | 0.139 / 0.10 | 12.31 / 27.48 | 98.6 / 8.4 | 15.02 / 21.14 | 17.9 | – |
| c0R1 | 1.471, +0.805 [+0.524, +0.980]* | 2.32, +0.26 | 1.64, +0.64* / 4.39 | 0.194 / 0.13 | 27.37 / 37.72 | 93.7 / 10.5 | 16.63 / 33.03 | 13.8 | – |
| O-gbwide | 0.222, −0.444 [−0.606, −0.272]* | 2.83, +0.77 [−0.94, +3.01] | 0.69, −0.32 / 2.97 | 0.111 / 0.05 | 8.45 / 30.87 | 99.7 / 7.5 | 13.20 / 17.04 | 20.9 | fail (am); untrained |
| **O-T1** | 1.054, **+0.388 [+0.245, +0.645]*** | 3.86, **+1.80 [+0.55, +3.33]*** | 1.46, **+0.45 [+0.10, +0.95]*** / 3.79 | 0.166 / 0.13 | 19.24 / 51.73 | 96.8 / 10.6 | 13.17 / 25.83 | 18.6 | **fail**, all 3 clauses |
| O-T2 | 0.139, −0.527 [−0.943, −0.124]* | 1.54, −0.51 | **1.42**, +0.42 / 1.15 | 0.139 / **1.42, +1.31*** | 99.66 / 99.36 | 95.1 / **99.6** | **100 / 100** | 2.1 | **fail**: pro clause; training failed |
| O-T3 | 0.055, −0.610 [−0.981, −0.306]* | 1.03, −1.03 | 0.59, −0.42 / 0.45 | 0.055 / 0.59 | **99.58 / 98.23** | 98.9 / **99.6** | **83.1 / 100** | 1.0 | **fail**: training failed (see below) |
| O-TIL | 0.194, −0.472 [−0.689, −0.273]* | 1.80, −0.26 | 0.42, −0.59* / 3.90 | 0.139 / 0.08 | 8.20 / 33.90 | 99.7 / 7.5 | – | 20.3 | passes; diagnostic only, never a teacher |

Gate: am2 ≤ X7R1 − 0.15, am ≤ X7R1 − 0.15, pro without Idris 036 ≤ X7R1 + 0.1 = 1.105 (points). Two verifiers
recomputed every gate number from the JSONs (raw differences equal the binary's paired values to 1e-6; n equal per
arm: am2 8 clusters / 44 runs, am 10 readings, pro 5 long + 3 onset without Idris 036).

- **T1 fails all three clauses.** Its am2 loss is at the joins: contribution clip 1 +0.028 [0, +0.134], clips 2-4
  +0.361 [+0.212, +0.610]* (clip 1 has only 1.67 read-min against 24.9 for clips 2-4, so it has little power). PER clips 2-4 +3.44*,
  cont.ok −6.5*, unlocked +2.4*: c0-am2.md's no-splice join fragility at about half of c0's size (T1 1.054 vs c0R1
  1.471). O-gbwide, gb untrained at the same context, beats T1 on every amateur column, so T1's 3000 steps lost
  gb's robustness to joins.
- **T1 does not clearly hear better than gb (the hearing clause).** Against X7R1 it hears better where there is
  no join (am2 clip 1 PER −2.93*, CTC −0.107/unit; jumps2 −2.75*; dev-amateur −0.93*), but the clause's reference
  is gb. Against A1 (gb, causal) on the sets held out for gb-init arms: joined am2 PER 22.71 vs 19.63 and CTC/unit
  0.764 vs 0.730 (worse), dev-amateur 58.48 vs 58.50 (tie; CTC is inf there). Against O-gbwide (same context) T1 is
  worse everywhere except jumps2 (13.91 vs 14.57; not held out) and am2 clip 1 (13.17 vs 13.20, tie).
- **T2 and T3: training failed.** Loss flat at about 2.9 from step ~10-12k to the end (T3 2.93 at 12k, 3.05 at 20k,
  2.95 at 40k; T2 2.94 / 3.04 / 2.90). Posteriors are almost all blank (P(blank) 0.98-0.99, non-blank argmax 0-0.04%
  of frames), PER 83-100% on every set, CTC/unit about 4.6-5.3 (X7R1 0.77 on am2), read unlocked 99.6%. VERIFY PASS
  only checked that CPU and GPU agree. Their low wrong/min is a no-lock artefact: `gate.txt` prints "-> PASS" for
  O-T3 because gate.py checks only the three numeric clauses, but T3 fails cost3 (am2 99.58 vs 12.03) and the
  hearing clause. T2 also fails the pro clause (1.42) and pro far/min (+1.31*).
- **What the plan says next.** All three teachers sit in the "does not hear better than gb: training failed, not
  the idea: re-run or stop" branch, not in "hears better but does not point better" (= skip 2 and 4), which T1
  would only reach with deltas against X7R1. Either way there is no TARM, so kd1 / kd1b have no
  teacher and kdT is not pushed. Re-running the teachers (T2/T3 need a fix for the blank plateau; T1 a recipe that
  keeps joins, see 4' sw) or stopping KD is **the user's call**. Nothing was pushed; no champion or default changed.
- **--kd-lag: none recommended** (no TARM). For the record, spike lead against c0R1 (kd1's base; R1, 6 dev-long2
  files, `R2/lead.py`): T1 91.0% paired, median +0, mean +0.47, p90 +1 frames (the default lag 2 would cover it);
  O-gbwide 88.4% paired, mean +0.31; T2 no paired spikes; T3 42 spikes, 9 paired (`R2/score/<T>/lead-c0R1.txt`).
- **Held out.** Only T2/T3 are clean on dev2 (random init). T1 is gb init and inherits zaib from gb's ancestors, so
  its dev-long2, dev-onset and dev-jumps2 numbers are not held out; its held-out evidence is amateur2 and amateur dev
  only (shard-disjoint, not speaker-disjoint). X7R1 and a1 are not held out on dev2 either.
- **Not verified independently:** the joins split (contribution, cont.ok) and the spike lead were checked by one
  verifier only (the 93% share and T3's counts); everything else by two.

### 2-4. KD, aug, KD + aug (Kaggle)

- **What.** Packages are built (`R2/mk.sh`; appendix). kd1 = c0 + `--kd 0.5 --kd-lag 2 --teacher <passing T>`,
  kd1b = lag 4, aug = c0 + PACK, the one-part arms lf/agc/tail/rir/phone are diagnostics, kdaug = kd1 + PACK. Each is
  3000 steps from gb, about 0.3 GPU-h.
- **Order.** dataset → smoke (0.6 GPU-h, the pass list is in the push command below) → teacher (11.7) and aug (2.0)
  → gate 1 → `KDT_DEADLINE=… KDT_CAP=… TARM=<T> R2/mk.sh nods` → kdT (about 2.2). Total about 16.5 GPU-h at 1x billing.
  (Teacher step unchanged: tilawa is never a teacher, user 28 Nov.)
- **Scoring.** `R2/score-teacher.sh student NAME <out>/qv/train-<arm>` (R0/R1/R2 posteriors), dev matrix against
  c0, then the final matrix.
- **Kill rules.** 2: kd1 R1 is not ≥ 0.1/min better than c0 on dev am2 wrong/min, and not ≥ 0.05/min better on dev pro
  (without Idris 036), or its on→L p50 is ≥ 20 ms worse (KD moved spikes +20 ms in X7). 3: aug is not ≥ 0.1/min
  better than c0 on dev am2. 4: kdaug is not better than kd1 on dev am2. Drop it if 2 or 3 fails. The final claim
  for each is a paired CI against c0 that excludes 0 on am2 or long wrong/min, with no primary column significantly
  worse.
- **Jumps** (added 29 Nov, s123): report bare-mode jExcl and wrong-dwell against c0. Optional guard only: jExcl not
  more than +5 pt, dwell not more than +100 ms (dev paired half-widths are ±6-20 pt and ±100-270 ms).
- **Held out.** Only t2/t3 are clean on dev2. Every gb-init arm inherits zaib from gb's ancestors, so held-out
  claims rest on jumps2 test, amateur2 and amateur dev.

#### 29 Nov: aug on dev, kill rule 3 fires

All 7 Kaggle arms passed (VERIFY PASS, held-out check, exclusion list 11944/11944; avg.qvw = steps 2250-3000).
Scored with s123's binary and flags (`S/s123/qv-s123 bench-latency --matrix --sets
dev-onset,dev-long2,dev-amateur,dev-amateur2,dev-jumps2 --amateur 40 --verify whole --verify-run runs/v5 --modes
on,bare --pair c0R1`, `QV_AM2_CLUSTER=both`). Files: `R2/aug-score` (matrix, noid, ref, power.txt, summary.txt;
posteriors in post/, scripts post.sh, matrix.sh, ref.sh, sum.py). Every posterior passed the horizon check, the
qv-teach and qv-s123 posteriors are byte-identical (151/151 files per R), and A1 / X7R1 reproduce s123 (am2 0.499 /
0.666, bare jExcl 17.9 / 17.4). Two verifiers reproduced every number from the JSONs; the CIs are the binary's own
block bootstrap (8 blocks), not re-derived.

- **Rule 3 fires: aug is dropped.** augR1 vs c0R1, am2 wrong/min 1.720 vs 1.471: +0.250 [−0.096, +0.628] (62 vs 53
  wrongs in 36 min; passing needs ≤ 49). Run clusters: +0.250 [−0.082, +0.597], 14/43 differ. Same R, points only
  (the binary pairs against c0R1 only): R0 +0.278, R2 +0.111.
- **Final claim: not met.** No aug interval excludes 0 in aug's favour on am2 or on long with Idris 036 (R1 +0.15
  [−0.48, +0.87]). Without Idris 036 aug is better at every R (R1 −0.28 [−0.55, −0.09]*, R0 −0.37*, R2 −0.13*), but
  that is dev2, not held out for gb-init arms: no claim.
- **Jumps and latency.** aug bare jExcl +4.5 pt, dwell +5 / +100 ms (points): inside the optional guard. on→L p50
  −50 [−80, 0]*, onLc90 −78.
- **kdaug.** By rule 4 ("dropped if 2 or 3 fails") kdaug should not run in kdT; kd1 and kd1b are unaffected.
  Taking it out of the package (it starts beside kd1 on GPU 1) changes a package the user pushes: the user's call.

Deltas vs c0R1, on mode unless marked (* = CI excludes 0; bare columns are point differences vs c0R1 bare, dev paired
half-widths about ±6-20 pt and ±100-270 ms). Diagnostics at R1 only (the queue was shared).

| arm | am2 w/min | long w/min, with / without Idris 036 | am2 prec / stable / unl | bare jExcl | bare dwell mean / p90 | on→L p50 | onLc90 |
|---|---|---|---|---|---|---|---|
| c0R1 (value) | 1.471 | 4.39 / 1.64 | 93.7 / 83.9 / 10.5 | 13.8 | 462 / 1560 | 300 | 698 |
| A1 | −0.971* | −1.21* / −0.47* | +4.9* / +6.4* / −2.1* | +4.1 | +29 / +35 | +130* | +132 |
| X7R1 | −0.805* | −0.98* / −0.64* | +4.9* / +6.6* / −2.3* | +3.6 | −45 / −275 | −50* | −45 |
| a1R1 (ref run) | −0.749* | −1.51* / – | +3.9* / +6.0* / −2.6* | +7.1 | −7 / – | −50* | (own run) |
| c0R0 | +0.472* | −0.31* / −0.23* | −0.2 / −0.8* / +0.6* | +3.8 | +19 / −100 | −20 | 0 |
| c0R2 | −0.028 | −0.05 / +0.12 | +0.1 / −0.3 / +0.5 | +2.6 | +38 / +235 | +70* | +285* |
| augR0 | +0.749* | −0.13 / −0.37* | +0.1 / −0.7* / +0.8 | +2.3 | +1 / +20 | −90* | −89 |
| **augR1** | **+0.250** [−0.096, +0.628] | +0.15 / −0.28* | +0.6 / +0.2 / +0.3 | +4.5 | +5 / +100 | −50* | −78 |
| augR2 | +0.083 | +1.17 / −0.13* | +0.2 / −0.4 / +0.5 | −1.5 | +4 / −95 | +50 | +54 |
| lfR1 | +0.166 [−0.122, +0.469] | +0.14 / −0.20 | +0.7* / +1.0* / −0.4 | +4.7 | +54 / +55 | +5 | −65 |
| agcR1 | +0.055 [−0.193, +0.311] | −0.46* / −0.20 | +0.2 / +0.3 / −0.1 | +6.2 | +17 / −60 | +10 | +21 |
| tailR1 | +0.166 [−0.063, +0.437] | −0.05 / −0.12 | +0.8* / +0.4 / +0.3 | +2.6 | +8 / −120 | +10 | +30 |
| rirR1 | +0.583* [+0.210, +1.066] | −0.73 / −0.22 | −0.7* / −1.2* / +0.6* | +2.3 | −23 / −180 | 0 | −35 |
| phoneR1 | +0.222 [−0.048, +0.572] | −0.47 / −0.18 | +0.3 / +0.2 / +0.1 | +1.0 | −10 / −60 | +10 | −32 |

- **Single parts.** None helps on am2. rir hurts (am2 +0.583*, precision and stability worse*). lf: better am2
  precision/stable (+0.7*/+1.0*), bare jExcl +4.7. agc: long with Idris 036 −0.46*, long far/min −0.34*, but bare
  jExcl +6.2 breaks the optional +5 pt guard. phone: am2 far/min +0.111*. Without Idris 036 every part points better
  on long (−0.12 to −0.22), none significant (agc's upper bound is exactly 0). Not a basis for a smaller pack: all
  are dev2-only and R1-only.
- **Needs the user: c0 is far below the older models on amateur2.** c0R1 vs A1: am2 wrong/min +0.971 [+0.748,
  +1.123]*, precision −4.9*, stable −6.4*, unlocked +2.1*, cont.ok 78.2 vs 90.9 (−12.7 ±3.7), long +1.21* (+0.47*
  without Idris 036); vs X7R1 am2 +0.805 [+0.524, +0.980]*. a1R1 (Round 1's control, old recipe; ref run) is
  −0.749 [−1.015, −0.470]* below c0R1 on am2 (precision 97.6 vs 93.7), so the Round-2 recipe changes (no splicing,
  tempo 0.9-1.1, held-out readers dropped, exclusion list) cost about 0.75/min on dev am2. Not on jumps: c0R1 has the
  lowest bare jExcl of all arms (13.8 vs A1 17.9, X7R1 17.4, a1R1 20.9), dwell like A1's; follow −4.2 pt and
  null-false 6.2% (1 of 16) vs A1's 0%. c0 is faster than A1 (on→L p50 300 vs 430). Untested guess: an amateur2
  reading joins clips of 4 users with 1-1.5 s pauses, which is what tlog's cross-user splices trained. Every
  Round-2 student, kd1 included, sits on this control; decide before the kdT push whether that is the intended base.
- **Held out.** dev-long2, dev-onset and dev-jumps2 are partly not held out for every gb-init arm (zaib in gb's
  ancestors) and not held out for X7 / a1; amateur2 and amateur dev are shard-disjoint, not speaker-disjoint.
  On-mode jump wrong% (c0 vs A1 +11.5*, lf +8.3*) is not a primary column since s123. onLc90 compares within one
  run only (a1R1's run has c0R1 at 776).
- **c0's am2 gap explained (29 Nov): [c0-am2.md](c0-am2.md).** All of the +0.749/min vs a1R1 is at onsets after a
  join to another tlog user; heard clip by clip c0 ties a1R1 (PER −0.32, tracker +0.080 [0, +0.171]). Joined am2 is fair only within one recipe; add am2-single (`QV_AM2_SINGLE`).

#### 4'. sw: the speaker-switch arm (user, 29 Nov)

- **The user's decisions.** The amateur gate stays joined amateur2: speaker switches happen in real use (a teacher,
  a second voice, recitation audio before the user reads). One new arm, sw = c0 + a speaker-switch augmentation, in
  kdT's GPU 1 slot that dropping kdaug freed (about 0.3 GPU-h). It is an explicit, narrow exception to "never mix
  reciters inside an item". Everything else stays:
  - whole ayahs only: no cut ayah, no partial prefix like the old `--context`;
  - consecutive ayahs in mushaf order within one surah: A reads ayah k, B reads ayah k+1, so no textual mistake is
    ever synthesized;
  - a pause of at least 1 s at the join, at most 2 readers an item, time-stretch only the existing 0.9-1.1x, no
    splicing anywhere else, never the user's voice;
  - both readers pass the held-out filter and the exclusion list, each clip level-matched (`--level-match`).
- **How it is built** (`qv-gpu/crates/qv-data/src/data/switch.rs`, flag `--switch P,MIN_S,MAX_S`, default off).
  - An item is one utterance, which is one ayah clip or a whole-ayah span. When the epoch is planned, a share P of
    the drawn utterances (A, ayah k) gets a partner B: a clip of ayah k+1 of the same surah by another reader, drawn
    from the same training list. One reader under several spellings is one reader (`SAME`: menshawi, minshawi and
    Minshawy_Murattal_128kbps are al-Minshawi). tlog has no speaker ids, so two of its clips count as two readers, as
    amateur2 counts them. Items without a partner are made up for by the others, so the rate is P.
  - The item is A's planned pre pause, A whole, the pause, B whole, A's planned post pause. The targets are A's units
    then B's, aligned as one strict stretch as before, with `--pause-blank` on the pause.
  - The pause is B's own silence, as every gap already is (`Silence`), and takes no breath: it stays its floor, as
    amateur2's joins do (c0's breaths stay in the post pauses). It is never other audio. Its length is 111-135 frames,
    so it lasts 1.0-1.5 s at every tempo of 0.9-1.1x (1.11-1.35 s at 1.0x, at least 1.00 s at 1.1x, at most 1.50 s at
    0.9x). The clips are whole and untrimmed, so their own edge silence adds to the join (amateur2 trims its clips).
  - A and B are of one source (studio, or learner and tlog) and one alignment (free edges or strict). Every other
    augmentation runs on the whole item as on any item.
  - The partners and pauses come from a stream of their own, keyed by the epoch's plan stream (seed, epoch), so
    resume stays exact. The plan's shuffle and edge pauses are c0's, draw for draw: every utterance is still drawn
    once an epoch, as itself or as A.
  - With the flag off nothing is drawn. The batch stream is byte-identical to c0's: golden hashes recorded before
    the change, `flag_off_stream_is_unchanged` and `batches_replay_round2`.
  - Refused with `--reciters-per-batch` (an item of two readers) and without `--level-match`. c0 and sw have no
    `--reciters-per-batch`, so the two never meet. Also refused with the acoustic pack (`--level-floor`, `--agc`,
    `--mic-noise-tail`, `--rir`, `--phone`), whose floor would be one reader's for both clips; sw has no pack.
- **The gate.** `SWITCH CHECK PASS` comes from x6::open, so it is in data.txt, and run-gpu.sh runs `data --switch …`
  before any step (switch.txt). It re-checks epoch 0's plan:
  - every switched item is two readers' consecutive whole clips with a pause of 111-135 frames (MIN_S-MAX_S at every
    tempo);
  - both readers are in the training list, neither held out (`dropped_as`, `held_out_like`), and neither is on a
    bench shard, `--exclude-reciters` or exclude.tsv;
  - 300 of the items are built and compared row by row: A whole, B whole, the pause B's own silence, the targets A
    then B;
  - the rate is P to within a fifth.

  The trainer refuses to start on a FAIL. run-gpu.sh runs the gate before it takes the arm's time left, so the gate's
  time never runs past DEADLINE. stage.txt quotes the line and the count of switched items. The checkpoint
  meta `data.switch` holds the flag, and a resume checks it.
- **Kill rule (dev, R1, against c0R1).** sw is dropped unless it is ≥ 0.1/min better than c0 on dev amateur2
  (joined) wrong/min. Guards: am2 clip-1 wrong/min not > +0.05 worse; dev-jumps2 bare jExcl not > +5 pt; dev long
  wrong/min not significantly worse (CI excluding 0 against sw).
  - Report the clip 1 / clips 2-4 split and the posterior onset latency at joins vs clip-1 onsets, with c0-am2.md's
    tooling (`R2/c0gap/joins`: `joins.py`, `report.py`, `postonset.py`).
  - Report am2-single alongside: it is not a kill.
  - The caveat: sw trains on the construction amateur2 is built from (cross-reader joins over 1.0-1.5 s floors). A
    gain on joined am2 alone could be learned for the test. The clip-1, jumps2 and long guards (and am2-single,
    reported) are there to show it is not bought with single-reader hearing.

#### 29 Nov: sw on dev

sw ran 3000 steps from gb with `--switch 0.12,1.0,1.5`: 11.99% of items switched, SWITCH CHECK PASS, VERIFY PASS.
Its c0 is weight-identical to aug's c0 (only the header's hours differ), so c0's posteriors from `R2/aug-score`
stand. Scored with aug's binary, flags and costs. Files: `R2/sw-score` (post.sh, matrix.sh, joins.sh, tools/,
summary.txt, table.md; posteriors in post/). swR0-2 pass the horizon check ("; 0 changed []", no oracle line) and
name `sw-out/qv/train-sw/avg.qvw` (md5 68914fc6…). A1, X7R1 and c0R0-2 reproduce aug-score to the digit. Two
verifiers re-derived every number from the raw files.

Deltas vs c0R1, on mode (* = CI excludes 0). am2 CIs are the binary's 8-block bootstrap. Long CIs are its 6 groups
(5 without Idris 036); long w/min is dev-onset + dev-long2, long PER is dev-long2 without Idris 036. PER CIs are
per.py's (8 blocks on am2, items elsewhere). Bare jExcl is a point difference vs c0R1 bare: the bare-only job is
refused ("the first mode must be on"), as in aug. onLc90 is from a re-run without curR1 (cur never locks and empties
the common pool); the pool now holds the sw and shuf arms, so c0R1 is 666 here, 698 in aug.

| arm | am2 w/min (gate) | am2 PER all / clip 1 / clips 2-4 | am2 unl | am w/min | long w/min, with / without Idris 036 | long PER | on→L p50 | onLc90 | bare jExcl | jumps2 PER |
|---|---|---|---|---|---|---|---|---|---|---|
| c0R1 (value) | 1.471 | 28.98 / 16.63 / 33.03 | 10.5 | 2.32 | 4.39 / 1.64 | 20.68 | 300 | 666 | 13.8 | 16.54 |
| A1 | −0.971* | −9.35* / −1.61* / −11.89* | −2.1* | −0.77 | −1.21* / −0.47* | −1.04 | +130* | +164 | +4.1 | −0.66* |
| X7R1 | −0.805* | −8.15* / −0.52 / −10.64* | −2.3* | −0.26 | −0.98* / −0.64* | −2.29* | −50* | −76 | +3.6 | +0.12 |
| c0R0 | +0.472* | +1.63* / +0.46* / +2.01* | +0.6* | +0.51 | −0.31* / −0.23* | +0.11 | −20 | −2 | +3.8 | +0.95* |
| c0R2 | −0.028 | +0.05 / −0.98* / +0.38 | +0.5 | 0 | −0.05 / +0.12 | +0.89* | +70* | +306* | +2.6 | −0.58* |
| swR0 | −0.694* | −6.13* / +0.11 / −8.18* | −1.2 | +0.26 | −1.07* / −0.89* | −2.94* | −110* | −204* | +8.4 | +0.70* |
| **swR1** | **−0.694*** [−0.850, −0.422] | −7.70* / −0.55 / −10.04* | −1.8* | +0.51 [0, +1.57] | −0.90* / −0.82* | −2.99* | −85* | −194* | +2.6 | −0.17 |
| swR2 | −0.749* | −7.85* / −0.99* / −10.09* | −1.9* | +1.03 | −0.98* / −0.64* | −2.62* | −30 | −58 | +4.8 | −0.75* |
| shufR1 | −0.610* [−1.044, −0.061] | +3.25* / +6.45* / +2.20* | +1.5 | +2.06 | −1.03 / +0.50 | +2.36* | +115* | +182 | +3.8 | −3.45* |
| curR1 (values, no lock) | 0.028 | 93.45 / 74.31 / 99.83 | 99.6 | 1.29 | 0.90 / 1.11 | 99.94 | 2000 (cap) | – | 1.0 | 96.58 |

Kill rule at R1 against c0R1:

- **Gate, joined am2 wrong/min: pass.** 0.777 vs 1.471, −0.694 [−0.850, −0.422]* (7/8 blocks differ); run clusters
  (43) [−1.104, −0.320]. Passing needs ≤ −0.1.
- **Clip-1 guard (≤ +0.05 worse): depends on the reading.** sw has 2 wrong episodes in clip 1, c0 has 1; the extra one
  is a cold-start lock in `a2dev/clean-00050 56:57-60 draw 1`, 2.2 s into clip 1. The shared one (56:45-48 draw 1)
  is in c0, X7R1 and A1 too.
  - Per clip-1 minute (9.39 min, one episode = 0.107/min): 0.213 vs 0.107, +0.107 [0, +0.310]. Fails.
  - The binary's start phase, `phase.am2.start.wrong/min`: 0.237 vs 0.118, +0.118 [0, +0.358]. Fails.
  - As a contribution per total am2 minute (c0-am2.md's split; clip 1 + clips 2-4 add up to the gate): 0.055 vs
    0.028, +0.028 [0, +0.080]. Passes.
  - A1 would fail both literal readings too (+0.107 per clip-1 minute, start phase +0.237). Clip 1 shows no hearing
    loss: read-phase wrong/min 0 vs 0, unlocked −0.2 pt, PER −0.55 [−0.84, +0.17], posterior onset −0.009 s.
- **Bare jExcl (≤ +5 pt): pass.** 16.4 vs 13.8 bare, +2.6 pt. Against c0R1 on mode +4.4 [−10.6, +18.6]. On-mode
  jExcl is 25.0 vs 12.0, +13.0 [−3.4, +31.0], n.s. (not a clause; on-mode jumps are not primary since s123).
- **Long (not significantly worse): pass, significantly better.** −0.90 [−1.74, −0.30]*; without Idris 036 −0.82
  [−1.87, −0.06]*; long PER −2.99*.
- Watch items, not clauses: dev-amateur wrong/min +0.51 [0, +1.57] and far/min +0.51 [0, +1.60] (PER there
  −1.58*); am2 far/min +0.055 [0, +0.106].
- Other R (the clip split was dumped at R1 only): swR0 fails jExcl (+8.4); swR2 passes the gate,
  jExcl (+4.8) and long, start phase +0.118.

Joins (c0-am2.md's method, swR1 vs c0R1; 97 precise readings, 291 join onsets, 8 blocks; qv-evdump2 matches the
matrix on 318/318 am2 metrics; c0R1 reproduces c0-am2.md's 0.203 / 0.964 s):

| quantity | swR1 | c0R1 | delta [CI] | X7R1 |
|---|---|---|---|---|
| clips 2-4 wrong/min | 0.974 | 1.949 | −0.974 [−1.179, −0.523] | |
| clips 2-4 contribution | 0.721 | 1.443 | −0.721 [−0.860, −0.399] | 0.638 |
| clips 2-4 PER | 22.98 | 33.03 | −10.04* | 22.39 |
| cont.ok at joins % | 90.7 | 78.7 | +12.0 [+9.8, +16.4] | |
| posterior latency, clip 1, s | 0.194 | 0.203 | −0.009 [−0.036, +0.009] | 0.201 |
| posterior latency, joins, s | 0.529 | 0.964 | −0.435 [−0.473, −0.360]* | 0.498 |
| joins later than 0.5 s | 42.6% | 73.2% | −30.6 pt* | 40.2% |
| onset→Locked at joins, s | 0.945 | 1.486 | −0.541 [−0.631, −0.464]* | 0.909 |
| lock missed within 3 s at joins | 7.2% | 18.2% | −11.0 pt* | 5.8% |

sw removes about 93% of c0's join lateness as measured against X7R1 (0.435 of 0.466 s) and leaves clip-1 onsets
as they were. By time since the clip started, the clips 2-4 gain is at 1-3 s (−0.666) and 3-6 s (−0.139); 0-1 s is
+0.083 [0, +0.174]. A1's onset→Locked at joins is 0.942 (missed 5.5%); A1 has no nn-post posteriors, so no posterior
latency.

- **Verdict.** sw passes the gate and the jExcl and long guards by wide margins, and closes most of c0's join gap.
  The clip-1 guard turns on one cold-start episode: the contribution reading passes, the two per-minute readings
  fail. At this exposure a +0.05 per-minute threshold allows no extra clip-1 episode at all. Which reading the guard
  means is the user's call. am2-single (`QV_AM2_SINGLE`) was not run; clip-1 PER and onset stand in for it, both
  at parity. The caveat stands: part of the joined-am2 gain may be learned for the test, though long PER (−3.0*),
  long wrong/min and clip 1 argue it is not bought with single-reader hearing.
- **shuf and cur.** shuf is the from-random control for cur: 45k steps, reader-coherent k=2, no tlog. Its joined
  am2 gain (−0.610*) is all at the joins (join posterior latency 0.541 s, −0.424*). It hears amateurs worse: clip 1
  has 4 episodes (+0.320 [0, +0.983] per clip-1 minute), clip-1 PER +6.45*, dev-amateur PER +4.62*, long PER +2.36*,
  slower to lock (on→L +115*). jumps2 PER is better (−3.45*). Joined am2 against c0 is cross-recipe; shuf's use is
  as cur's control. cur collapsed to the blank plateau (PER 93-100%, unlocked 99.6%, never locks); its low wrong/min
  is a no-lock artefact. It is re-running as cur2.

**The user's call (30 Nov): the clip-1 guard means per total am2 minute, the contribution reading (+0.028), so sw
PASSES.** The one extra clip-1 episode is a single cold start on 9.4 clip-1 minutes, and A1 fails the per-clip-1-minute
readings too. `--switch 0.12,1.0,1.5` joins the Round-2 recipe: later arms built on c0 carry it, and c0 + sw (swR1) is
the recipe's control from here. cur2 was pushed before this and runs without it. That is fine, because cur2 is
compared with shuf, not with c0.
- **This is not a champion change.** swR1 is still behind A1 on joined am2 (0.777 vs 0.499, about +0.28) and behind
  X7R1 (0.666). It is ahead of A1 on dev long without Idris 036 (0.82 vs 1.17) and long PER (17.70 vs 19.64).
- **The caveat stands.** sw trains on the same construction am2 is built from. The test-set report has to show the gain
  on held-out joined readings before any default changes.

### 5. N1 tracker-matched loss: parked

N1a failed its own kill rule: the filter loss ranks arms per event no better than CTC (rho 0.03 vs 0.07, difference
CI [−0.065, 0.000]), and Round 1 said not to build N1b/N1c. N1b's stage 0 (temperature + blank bias) is item 0.
It comes back only as N1d (last 3 post blocks on a T4, a1 recipe, CPU filter op on the host), and only if 1 passes
and 2 fails. In that case the teacher hears what is needed, but KD does not pass it to the student. Kill rule
(nn-frontier): long wrong/min not −0.02 at R1 vs c0, or lost% +5 pt.

### 6. N2a onset/occupancy head

- **Gate first (local, cheap).** The full long-set cause table split by whether the wrong episode starts during a held
  unit (`bench-latency --cause`, S/e0f tooling). If "same ayah > 1 word" + "running ahead/behind" started during a
  held unit is < 20% of episodes, skip N2.
- **Change.** `nn-post --hidden` (new) dumps c0R1's 192-d rows. CPU std-only training of an occupancy head
  (192→36) and a hazard head (192→2: unit start, reading onset) on the frozen trunk. Labels: loader pause ends +
  energy onset, not spikes (spikes inherit lag). The training list drops dev2 and HELD_OUT (`nn_data` test). The
  tracker mixes `log p_occ` into the stay term only, and the onset hazard moves landing mass to onset+1/+2
  (`QV_X_OCC` ∈ {0.25, 0.5, 1} on dev).
- **Kill rule.** h_t's AUROC on deleted first units is not ≥ 0.1 above 1 − p_blank; long wrong/min not −0.02 at R1;
  on→L p50 +20 ms; flips +0.5/min. N2b (joint fine-tune at weight 0.2, Kaggle, about 0.3 GPU-h) only if N2a passes.

### 7. Causal front end (−30 ms)

- **Change.** Today a frame is released at its nominal end + 45 ms (15 ms window overhang + 30 ms of conv right
  context). The frame's conv taps are realigned so that it sees no fbank row after its nominal end: release at +15 ms.
  The shapes stay the same, so it starts from gb and keeps the f16 shards. Code goes in qv-gpu (`--front causal`,
  GPU/CPU parity check) and in a copy of the main crates (Front ring, stream path, nn-post). Arm `fc` = c0 + the
  flag, plus a smoke for parity.
- **Risk.** The model can relearn the lag: R=0 learned to spike 20 ms later than R=1. Only audio-timed onset→Locked
  counts.
- **Kill rule.** Dev on→L p50 not ≥ 20 ms better than c0 at R1, or first-unit spike − onset up by > 10 ms, or dev am2
  +0.1/min or dev pro +0.05/min.

### 8. 20 ms frames

- **8a polyphase (local, no training).** Run the c0R1 weights (X7R1 until c0 exists) twice, with the input shifted by
  2 fbank rows, and interleave the posteriors into a 20 ms stream. The tracker needs a 20 ms mode with HMM durations
  halved (qv-track, in the copy). Cost: about 2x the model compute per second, 1-2% of a core.
- **Kill rule.** on→L mean not ≥ 8 ms better than its base (expected about −10 ms: half the mean quantisation), or
  pro wrong/min +0.03, am2 +0.1/min, flips +0.5/min.
- **8b real 20 ms model: parked.** plan.md rejected it: it gains about 10 ms, costs 1.6x training compute and needs a
  re-prep. It is reconsidered only if 8a passes and its 2x compute is the blocker.

## The final matrix

Binary `S/r2/qv-r2`: a copy of the current main tree + `S/evalx/evalx.patch` + `R2/teach.patch` + the patches for
0/6/7/8a. Build it through heavy.sh with `-j 2`. Before use, check identity against `S/evalx/qv-evalx3` on A1 and
the old post-arms (`--modes on,off,bare`, deterministic paths only). Arms (`S/r2/arms.txt`): A1, X7R1, a2R1, the 0
winners, c0 R0/R1/R2, then kd1, kd1b, aug, kdaug, O-T (precision only), the N2a arm, fc and the polyphase arm at R1,
plus R0/R2 for any arm that passed. Added 29 Nov (s123): A1+antT (or antT2), the surviving P1-P3 arms, and O-TIL
(precision only, an upper bound); O-TIL needs tilawa dumps over all six test sets (about 1 h CPU), made at
final-matrix time only. Both runs use `--modes on,bare` (was `--modes on`) and keep `--pair c0R1`; report jExcl,
wrong-dwell and onLc90 (`pro.locked.common.p90`) instead of the capped p90. There are two runs because old amateur keeps its gb verifier, so its numbers
stay comparable with scores.md:

```
cd ~/Code/rust/quran-voice; B=S/r2/qv-r2
env RAYON_NUM_THREADS=2 S/heavy.sh $B bench-latency --run G --matrix --sets onset,long,amateur,jumps --amateur 40 \
  --verify whole --jobs 2 --modes on,bare --arms A1 $(cat S/r2/arms.txt) --pair c0R1 --out S/r2/final/old.json
env RAYON_NUM_THREADS=2 QV_AM2_CLUSTER=both S/heavy.sh $B bench-latency --run G --matrix --sets amateur2,jumps2 \
  --verify whole --verify-run runs/v5 --jobs 2 --modes on,bare --arms A1 $(cat S/r2/arms.txt) --pair c0R1 --out S/r2/final/new.json
python3 S/evalx/power.py S/r2/final/new.json      # half-widths, differing clusters; pairs vs A1/X7R1 from the JSON
# arms built from Round 1's E0 miss list: the new run again with --only '!@r1'
```

Estimated time: 3-4 h for old.json (Round 1's 28 arms took 3.7 h with modes on and bare), under 1 h for new.json,
plus the nn-post runs. Each post-arm dir must hold all six sets: run nn-post once per arm and R with
`--sets onset,long,amateur,jumps,amateur2,jumps2`.

## Eval-set power

95% bootstrap. Paired half-widths are for arm pairs like those measured. A pair that differs on more clusters gets a
wider interval (evalx.md, "Paired CIs").

| set | size (clusters) | metric | absolute ± | paired ± | smallest difference it resolves |
|---|---|---|---|---|---|
| onset | 238 onsets | on→L p50 | — | ±10 ms | ~20 ms |
| long | 33 files, 236.8 min (file) | pro wrong/min (0.27-0.35) | — | ±0.03-0.06 | ~0.05/min |
| amateur | 40 readings, 17 verified | am wrong/min (1.6-3.3) | — | ±0.4-1.1 | ~1/min |
| jumps | 56 readings = 28 plans × 2 readers (plan) | follow / wrong-first % | — | ±6-20 pt | ~20 pt |
| amateur2 (v5) | 176 readings, 39 blocks; 150 verified | am2 wrong/min (A1 0.235) | ±0.14-0.34 | ±0.06 (X7R1), ±0.22 (X6R0) | ~0.1/min |
| | | read.prec% / read.stable% / cont.ok% | ±0.6-0.9 / ±2.5-3.0 / ±2.6-3.9 | stable ±0.25-0.7 | stable misses its ±2 target |
| jumps2 | 101 plans × 2 readers = 202 readings (plan); **not fetched** | follow% | ~±7 | ±5 if ≤ 8% of readings differ; wrong% ±7-8 | per kind ±17 (similar ±36) |
| dev-amateur2 | 115 readings, 8 blocks | am2 wrong/min (A1 0.50) | ±0.30 | indicative | tuning only |
| dev-jumps2 | 56 plans × 2 readers (Ayman + Jibreel, seen) = 112 readings (plan); was "26 plans, Ayman only" before 28 Nov | follow% | ±10-17 | rule of three ±300/n when 0 differ | tuning only |
| | | jExcl (bare) / wrong-dwell mean | — | ±6-20 pt / ±100-270 ms (s123: A1+antT dwell −224 [−360, −111]) | tuning only |
| dev-long2 | 6 files (3 readers, seen) | pro wrong/min | without Idris 036: A1 1.17 [0.48 1.95] | — | no arm conclusions |

Old amateur (17 readings) and old jumps cannot separate Round-2 arms. Decisions rest on long, onset, amateur2 and
jumps2. Without the jumps2 fetch there is no held-out jump number.

## Needs the user

- **Kaggle pushes** (subagents cannot push): the dataset `qv-r2-src`, then the smoke, teacher, aug and (after gate 1)
  kdT kernels. (29 Nov: hold the 11.7 GPU-h teacher push until O-TIL's pro clause is known; item 1.) Exact commands are in the appendix list and in the teacher hand-off. Check the account page for T4x2
  billing (1x or 2x) before the 11.7 GPU-h teacher push.
- **Kaggle output downloads** (private): smoke 0.4-0.8 GB, teacher about 4.2-4.5 GB, and about 0.6 GB per student
  arm for aug (7 arms) and kdT (3 arms).
- **jumps2 test download**: 388 MP3s, about 37 MB, from everyayah.com `Ibrahim_Akhdar_32kbps/` (194, about 15 MB) and
  `Nabil_Rifa3i_48kbps/` (194, about 22 MB). The list is in `S/evalx/jumps2-test-urls.txt`. Fetch one Nabil file
  first: the folder name is unverified.
- **Optional dev-jumps2 growth**: 58 files from `Ayman_Sowaid_64kbps/` (about 9 MB), plus 58 from
  `Muhammad_Jibreel_64kbps/` only if Jibreel is allowed back (`S/evalx/jumps2-dev-urls.txt`).
- **Decisions**:
  - Jibreel (2 fragment-shaped files of 195, unused): stays out, or comes back with `--allow-fragments 2`.
  - jumps2 option B for more test readers (whole ayahs cut from held-out long recordings at real pauses).
  - The 14 tajweed-markup test strings in the uploaded phonemize.rs.
  - Applying `S/evalx/evalx.patch` and `S/evalx/models-toml.patch` to the main tree.
- Main tree: the run scripts (scripts/kaggle/run-e/f/g/h.sh, scripts/colab/run-d/e.sh) no longer pass
  `--context/--concat/--gap/--gap-long` (29 Nov). Its crates still accept the flags and still hold the splicing code
  (`Corpus::plan` prefixes, `unplanned_context`): remove them there when that tree is free (appendix, v2).

---

## Appendix: the Kaggle packages (teacher, KD, aug)

Trainer: the qv-gpu tree (`/home/q4t/Code/rust/qv-gpu`, uncommitted). Packages: `S/gpu/r2/mk.sh`. Nothing has been
pushed yet.

### Round 2 v2 (29 Nov, the user's decisions after the smoke passed)

The smoke (qv-r2-smoke) passed on the first dataset version. Before the teacher, aug, kdT and cur pushes, every
package was rebuilt on one new dataset version (`S/gpu/r2/ds-v2`) with these changes. They apply to **every**
Round-2 arm, c0 included, so c0 stays the control of the gb-init arms and shuf of cur; no Round-2 arm matches
gb's lineage (a1, a2, X6, X7) on these points.

- **Time-stretch 0.9-1.1x** (run-gpu.sh FLAGS `--tempo 0.9,1.1`; gb's lineage trained at 0.8-2.0x). `--tempo-keep
  0.3` (30% of items at 1.0x) and `--tempo-keep-words 5` (short openings at 1.0x) are unchanged: at ±10% they
  only hold some items at exactly 1.0x, which is harmless, so dropping them would be a second change. Items now keep about
  their length (at 0.8-2.0x the mean item shrank to about 0.83 of its frames), so GPU time per step rises up to ~20%.
- **Exclusion list in every arm** (`--exclude exclude.tsv`, run-gpu.sh COMMON): data/dq's 11,944 utterances
  (26.6 h: duplicates, site copies of HF audio, mislabelled tlog shards 37/59, flagged samples, three folders). The
  dataset holds an ID-only copy (bundle-gpu.sh: shard, index, ayah label and its occurrence in the shard; the source
  TSV's reciter, seconds and reason columns stay local). Rows are matched by shard file, label and occurrence, so a
  shard prepped on Kaggle with an utterance more or fewer still meets them; run-gpu.sh stops before training if
  under 99.5% are found. Locally all 11,944 rows are found, all at their listed index (the feature files of
  feats-c/pro and feats-c/tlog, 83% of the rows, are byte-identical to the Kaggle prep sessions' by feats.sha256;
  feats, feats-zaib, feats-site and feats-tlog were re-prepped there, hence the label-and-occurrence match);
  c0's list falls from 568.6 h (179,882 utterances) to 542.0 h (167,938).
- **Held-out filter for all 20 bench/test readers** (qv-data `held.rs`): the EveryAyah bench folders (Jibreel,
  Khaalid al-Qahtaanee, Ayman Sowaid), Abdal, the test2/test3/fresh long-form readers and data/dev2's readers join
  jumps2's in `HELD_OUT`, with the spellings datasets.md §4 found missing (Khalid al-Qahtani, Ayman Suwaid / Rushdi
  Swaid / swed, Ahmed Al-Rozayky, muhammad-jibril, khalid_al_qahtani, wadie_al_yamani, haitham_al_dukhain,
  ahmed_deban) and Arabic spellings; `key` now folds Arabic (hamza forms, ta marbuta, vowel marks). The independent
  token check (`HELD`) covers the same 20 readers. Mohamed Ellhidan may be zaib's Muhammad Al Luhaidan
  (per-pro.md, unresolved): Luhaidan stays in training. On the local corpus the training list is unchanged (no kept
  reader matched a new name); the HELD-OUT CHECK line now reports all 20, with drops for the dev2 readers (0.63, 0.82,
  0.77 h), Jibreel (6.28 h), Khaalid (10.01 h) and Ayman (2.83 h), 0 h for the others (not in our sources).
- **Splicing code removed** from qv-gpu: `--context`, `--concat`, `--gap`, `--gap-long` are gone (the trainer
  refuses them as unknown flags), and so are `Corpus::plan`'s prefixes and `unplanned_context` (pace.md's mixing
  audit). Only the onset metric (`onset_items`, validation, same reader) still builds a prefixed item. The plan keeps
  the draw that chose a prefix, so batches stay draw for draw (test `batches_replay_round2`, hashes recorded on the
  old code; the local smoke compares old and new binaries byte for byte).
- **cur and shuf only:** reader-coherent batches (`--reciters-per-batch 2`) and no tlog (`--exclude-reciters tlog`:
  anonymous mixed speakers, kept for testing). curriculum.md has the new stage table and 45k steps.

Flags off (no `--exclude`, no `--exclude-reciters`, no `--reciters-per-batch`), the new binary's batches equal the
old one's byte for byte on the full local X6 corpus, and its training list is the old one's.

### Recipe changes against a1 (gb/fsync)

Every student arm (c0, aug, lf, agc, tail, rir, phone, kd1, kd1b, kdaug) and the teacher t1 use a1's recipe: gb
init, seed 8, 3000 steps, lr 1e-4, R 0,1,2 weighted 1:2:2, 2 producers, no noise bank. Two things changed (and the
v2 changes above):

- **No spliced items.** a1's `--context 0.4,2,6 --concat 0.15 --gap 20,160 --gap-long ...` did three things:
  - put the last 2-6 s of a clip of the previous ayah before an utterance, which cuts that ayah mid-way;
  - left joins with 0.2-1.6 s of pause, so about a third were under 1 s;
  - for tlog, joined two different users, since every tlog clip has the reciter label `tlog`.

  This breaks the rule that augmentation never cuts, splices, reorders or mixes recitations, and the whole-ayah /
  1 s respect rule. run-gpu.sh's FLAGS now drop all four flags and keep `--edge-pause 0.5,300 --breath 0.5
  --pause-blank 1.0,4`, so every item is one whole clip with pauses around it. Since v2 the trainer has no such
  flags at all. Test `round2_recipe_never_splices` reads FLAGS from run-gpu.sh itself.
- **Held-out readers dropped** (`x6::HELD_OUT`): data/dev2's Adel Kalbani, Bandar Baleela and Idris Abkar, and
  jumps2's test readers (Ibrahim Akhdar, Nabil ar-Rifa'i) under their EveryAyah and zaib names.

So no Round-2 batch matches a1's. **c0 is the control.** Each arm differs from c0 by one feature (or from aug, or
kdaug from kd1).

Every earlier run spliced: d, e, f, g (gb), h, X6, X7, a1 and a2 all trained with `--context 0.4,2,6 --concat 0.15`.
The main tree's run scripts no longer pass them (29 Nov); its crates still accept them and were not edited.

### What is held out for which arm

| Arm | Init | dev2 (dev-long, dev-long2, dev-onset) | jumps2 test, amateur2, amateur dev |
|---|---|---|---|
| t2, t3 | random (gb gives only the feature normalisation) | held out | held out |
| t1, c0, aug arms, kdT arms | gb | **partly not held out**: gb's ancestors v4/v5f trained on zaib, which holds the dev2 readers | held out |
| gb, X6, X7, a1, a2 (existing) | - | not held out (X6/X7/a1/a2 trained on feats-zaib directly) | held out |

For held-out comparisons, use jumps2 test, amateur2 and amateur dev, and compare Round-2 students with c0. Do not
read their dev2 numbers as clean. The amateur sets are shard-disjoint, not speaker-disjoint (evalx.md).

### Held-out checks

- The filter (`matches` against bench-reciters.txt + HELD_OUT, v2: all 20 readers, their other spellings and
  Arabic forms) drops the readers and tallies the hours dropped per reader (HELD-OUT CHECK line, 20 entries).
- The leak check does not reuse that filter. `held::held_out_like` matches every training utterance's reciter
  against first-name and surname tokens of the 20 readers (Latin and Arabic, neighbour pairs joined, a leading
  al/el dropped). It catches spellings `matches` misses and leaves Hani ar-Rifa'i, Ibrahim al-Dosary, Khalid
  al-Jalil and every other kept reader in training (test: the local corpus's 81 names). Any hit fails the corpus.
- run-gpu.sh then checks data.txt itself before training:
  - no kept reciter in the table matches `kalbani|baleela|balilah|abkar|akhdar|nabil|rifa3i|jibreel|jibril|qahta|
    sowaid|suwaid|swaid|swed|abdal|ghailan|diban|deban|dukhin|dukhain|kameny|qarafi|ruzaiqi|rozayky|sinan|ellhidan|
    haddad|mukhtar|yamani`;
  - with the prepped features (FEATS), each dev2 reader was dropped at more than 0 h.

### Session safety

- **Checkpoints are pruned while training** (`--keep-newest`, `--keep-every`). The trainer keeps the newest AVG_N
  (4) and every KEEP_EVERY-th checkpoint. A 41.6 M checkpoint is about 0.5 GB, so without pruning the teacher
  session would pile up about 120-140 GB, against Kaggle's 20 GB output limit. run-gpu.sh fails an arm that has more
  checkpoints on disk than the rule allows. The smoke's `mid` arm (`--ckpt-every 10`) exercises the pruning on the T4.
- **The trainer writes `train-<arm>/done`** when it reaches its steps, or the end of its cosine under
  `--anneal-hours`. An arm without it was cut off by its timeout. Such an arm gets `FAIL: ... cut off` and no
  avg.qvw, so an unannealed model is never scored as the arm.
- **Teacher anneal from the time left.** `--anneal-hours @ANNEAL@` becomes (seconds left at the arm's start −
  1200) / 3600. t3 therefore adapts to how long t1 took.
- **kdT order.** kd1 and kdaug start together (GPU 0 and GPU 1), and kd1b runs after kd1. Set KDT_DEADLINE and
  KDT_CAP from the smoke's measured kdbig s/step before the kdT push.
- **t1 changes one thing.** It is gb/fsync's recipe plus the wide mask: 3000 steps, bank 0, not 6400 steps with
  bank 60.
- **Teacher identity.** A KD student's `nn.kd` records the teacher's path and an FNV-64 of its file. Using a band
  student as a teacher needs an explicit `--teacher-mask`. `--mask band --up aligned` is refused.

### Push list (the user runs these, in order)

v2 (29 Nov): `S/r2v2/push.md` has the exact commands and GPU-h per kernel. In short:

```
cd /home/q4t/Code/rust/qv-gpu && K='data/kaggle/.venv/bin/python3 scripts/kaggle/kaggle4.py'
$K datasets version -p S/gpu/r2/ds-v2 -m "Round 2 v2: ..."   # then wait for datasets status: ready
$K kernels push -p S/gpu/r2/teacher        # ~11.7 GPU-h at 1x
$K kernels push -p S/gpu/r2/aug            # ~1.8-2.4 GPU-h (deadline 9,000 s)
$K kernels push -p S/gpu/r2/cur            # ~6.4 GPU-h (45k steps, deadline 32,400 s)
$K kernels push -p S/gpu/r2/kdT            # ~1.4 GPU-h, only after gate 1 passes (TARM default t2)
```

The first version's list (the smoke has run and passed):

```
cd /home/q4t/Code/rust/qv-gpu && K='data/kaggle/.venv/bin/python3 scripts/kaggle/kaggle4.py'
$K datasets create -p S/gpu/r2/ds          # private qwesdme/qv-r2-src, about 41 MB
$K kernels push -p S/gpu/r2/smoke          # ~0.6 GPU-h; pass: check.txt 0 FAIL, HELD-OUT CHECK PASS, loss falls for
                                           # t/mid/big, VERIFY PASS on all 6 arms, no FAIL:, mid 4 checkpoints / 2 prunes
$K kernels push -p S/gpu/r2/teacher        # ~11.7 GPU-h, after the smoke passes
$K kernels push -p S/gpu/r2/aug            # ~2 GPU-h, after the smoke
KDT_DEADLINE=<450 + 2*3000*kdbig_s_per_step + 600> KDT_CAP=<deadline/60 + 10> TARM=<passing T> S/gpu/r2/mk.sh nods
$K kernels push -p S/gpu/r2/kdT            # only after gate 1 passes
```

---

## 29 Nov: Round 2 v2, the user's decisions after the smoke (and the review's fixes)

All of this is in qv-gpu (uncommitted) and in the rebuilt dataset `S/gpu/r2/ds-v2`. Nothing is pushed. Exact
commands and GPU-h are in `S/r2v2/push.md`. Where this section differs from the appendix's "Round 2 v2" text, this
section is the current one. The differences are Luhaidan, the exclusion gate and the shell name check.

- **Time-stretch 0.9-1.1x** in every Round-2 arm (run-gpu.sh FLAGS). `--tempo-keep 0.3` and `--tempo-keep-words 5`
  are kept. Every arm now differs from gb's lineage (0.8-2.0x) here, and c0 stays the control. stage.txt's first
  line is now `flags: ...`, so the tempo can be read from the Kaggle output.
- **Exclusion list in every arm** (`--exclude exclude.tsv`, IDs only):
  - It holds data/dq's 11,944 utterances, 26.55 h.
  - Each row names a shard by folder and file (`feats-c/tlog/clean-00059`), plus an ayah label and its occurrence.
  - run-gpu.sh STOPs unless at least 99.5% of the rows are found at their listed index, not only found somewhere.
    tlog repeats labels within a shard, so a row met elsewhere could be the wrong utterance. Shards whose rows moved
    are listed in data.txt and stage.txt.
  - Locally, all 11,944 rows are found and all are at their index.
  - On Kaggle, per-reciter utterance counts match the local ones in every re-prepped folder. The only difference is
    4 tlog clips cut by the pace filter, which is applied after matching.
- **Splicing removed**:
  - `--context/--concat/--gap/--gap-long` are gone from qv-data (the trainer refuses them), along with
    `Corpus::plan`'s prefixes and `unplanned_context`.
  - In qv-gpu they are also gone from the stale `crates/qv` copy, including enroll's `RUN_F_PAUSES`. That copy
    compiles again (`cargo check -p qv --all-targets`).
  - They are also gone from qv-gpu's and the main tree's run-e/f/g/h.sh and colab run-d/e.sh.
  - Flags off, batches are byte-identical to the old binary's.
- **Held-out filter: 20 bench/test readers under every spelling** (`held.rs`):
  - A reciter is dropped when either `matches` or the name-token check (`dropped_as`) names it. The leak check and
    run-gpu.sh's own name check stay as guards.
  - The shell's name pattern now pairs common names with a first name (no STOP on an innocent Abdallah_* or *_Sinan).
  - **Muhammad Al Luhaidan** (zaib, 190 clips, 0.72 h) is now held out as possibly test3's Mohamed Ellhidan
    (unresolved). The HELD-OUT CHECK counts him under Ellhidan.
  - Local drops: Kalbani 0.63 h, Baleela 0.82 h, Abkar 0.77 h, Jibreel 6.28 h, Khaalid 10.01 h, Ayman 2.83 h,
    Ellhidan/Luhaidan 0.72 h. The other 13 readers are at 0 h.
  - Lists: the full list is 179,692 utterances (567.8 h); the gb-init arms' list after the exclusion is 167,753
    (541.3 h).
- **cur and shuf only:**
  - `--reciters-per-batch 2`: at most 2 readers a batch, 1.79 on average.
  - `--exclude-reciters tlog`: tlog's anonymous mixed speakers (106,971 utterances, 281.10 h) are out of training
    and kept for testing.
  - Their list is 70,824 utterances, 279.6 h.
  - The gb-init arms keep tlog. curriculum.md §10 records this reading so the user can overrule it.
- **cur at 45,000 steps** with DEADLINE 32,400 s and CAP 560 min: about 6.4 GPU-h at 1x (4.9-8.9).
  - S1 (al-Fatihah without tlog: 78 clips, 13 steps) does nothing as packaged.
  - 45k steps are about 11.5 epochs.
  - Both are the user's call before the cur push (curriculum.md §10).

Main-tree follow-up (`/home/q4t/Code/rust/quran-voice/crates`, not edited: another workflow owns it):
- qv/src/data.rs: `Mixing.context/concat/gap/gap_long`, the plan's prefixes and `unplanned_context`.
- qv/src/train.rs: the four flags and their tests.
- qv/src/enroll.rs:51-53: `RUN_F_PAUSES` still passes `--context 0.4,2,6 --concat 0.15 --gap --gap-long` to
  `qv enroll --pauses`.
- qv/src/nn_data.rs:93: its error message still asks for `--context/--concat`.
- The held-out list and the exclusion hook (qv-gpu `held.rs`, `exclude.rs`) still need porting.

## 29 Nov: the sw arm's packages and dataset v3

The sw arm (§4', its kill rule there) replaces kdaug. It is packaged two ways, both on dataset v3. Nothing is pushed.

- **kdT** (`S/gpu/r2/kdT`, after gate 1, unchanged rule): kd1 then kd1b on GPU 0, **sw on GPU 1** where kdaug was
  (`X_sw = --switch 0.12,1.0,1.5`, no KD, no teacher). kd1/kd1b are unchanged. `TARM=t2 R2/mk.sh nods` writes it.
  A dry run into a temporary directory gave this kdT and byte-identical smoke/teacher/aug packages. The kdT directory
  on disk is still the old kdaug package until that command is run after gate 1.
- **sw** (`S/gpu/r2/sw`, slug qv-r2-sw, `ONLY=sw R2/mk.sh nods`): the fallback if gate 1 fails or kdT is not pushed.
  It runs **c0 on GPU 0 beside sw on GPU 1** (deadline 4,800 s, cap 90 min, about 0.55 h wall).
  - c0 should replay the aug session's c0 exactly, for three reasons:
    - flags off, v3's batches are byte-identical to v2's (below);
    - qv-nn-gpu is unchanged and uses no float atomics (fixed-order reductions; gpu.md: bit-identical run to run on one
      GPU model and driver; the aug session's check: tiny step bitwise 102/102);
    - the recipe, seed, MAXF, producers and init are the same, and c0 again runs beside another arm.
  - No full run has been replayed on Kaggle yet. The other GPU is idle in an sw-only session and the session is
    billed either way, so c0 runs for free. It is the in-session control, and it is the replay check.
  - Compare train-c0 with `R2/aug-out/qv/train-c0`: the last 8 bytes of each .qvw are an FNV-1a hash of the tensors
    (the file bytes differ: meta holds `hours`). aug's values: ckpt-1000 0575792b2fa11342, ckpt-3000
    285bffaae5c84600, avg 11525de3d2219d1a. Also compare the loss columns of log.txt.
  - If the hashes are equal, c0 reproduces and later sw-only sessions (`SW_C0=0`) can use aug's c0. If they differ,
    score sw against the in-session c0.
- **Dataset v3** (`S/gpu/r2/ds-v3`, the next version of qwesdme/qv-r2-src; ds-v2 is left as it was).
  - Changed: qv-gpu-src.tar.gz (qv-data's switch.rs, switch_tests.rs, args/corpus/data/stages/x6/tests, and
    qv-gpu-train's train.rs) and run-gpu.sh (the SWITCH CHECK gate). dataset-metadata.json also gains a version note.
  - Unchanged: exclude.tsv, bench-reciters.txt, x6-shards.txt, model.qvw and Cargo.lock.
  - Tajweed check, as for v2: no `<rule class=…>` followed by Arabic; the same 2 `rule class` lines (parser code); the
    same 4 files with Arabic letters, all byte-identical to v2, with the same Arabic token set.
  - The kernels name `qwesdme/qv-r2-src` with no version, so a kernel pushed after v3 is ready mounts v3. The kernels
    already running (teacher, aug, cur) keep v2. A v2 mount cannot run sw by mistake: v2's trainer refuses `--switch`
    ("unknown flags"), so the arm stops at its gate.
- **Local checks** (full local X6 corpus, Kaggle's arguments, MAXF 16000, v3's lists):
  - flags off, 9 batches (0-2, 5000-5002, 11999-12001) are byte-identical from the v2 tarball's binary and v3's, and
    the `data` output is identical;
  - `SWITCH CHECK PASS`: epoch 0 switches 20,189 of 167,753 items (12.03%; studio 8,928, learner and tlog 11,261).
    The pause is 111-135 frames (1.11-1.35 s at 1.0x, at least 1.00 s at 1.1x, at most 1.50 s at 0.9x). 300 items
    were built and checked row by row. The gate takes 8 s here;
  - in the first 40 batches, 54 of 416 items (13.0%) carry an inner pause. Their blank range is 0.92-1.20 s, inside
    the 1.0-1.5 s pause. The longest item is 59.95 s, against 41.29 s flags off;
  - tests: qv-data in debug 43 pass (golden hashes included) and the release workspace passes, except
    `batches_replay_round2`, whose golden hashes are debug-only (it failed in release before the change too). clippy
    finds nothing new.

## 29 Nov evening: cur collapsed, re-run as cur2 (dataset v4)

- **cur (qv-r2-cur) did not train.** Stage 1 was al-Fatihah (78 utterances) for 310 of its epochs: steps 0 to 2015, the
  whole lr warmup. Loss fell to ~2.1 by step 1400, broke back to the CTC blank plateau as lr reached ~6e-4 (3.11 at step
  1610) and stayed there to step 45000 (last-10 mean 2.98). shuf, the same init, seed and lr with the list shuffled,
  trained normally (0.60). So cur is a training failure, not a verdict on the curriculum. T2 and T3 (gate 1) stalled
  on the same plateau (2.89, 2.91).
- **The check missed it.** run-gpu.sh's DECREASE check only asked that loss fall (8.2 to 2.98 passed). v4 adds
  `LOSS_MAX`: an arm in DECREASE whose last-10 mean loss ends above it FAILs in stage.txt. Applied to the past
  outputs at 2.5: cur, T2 and T3 FAIL; shuf and T1 PASS.
- **The user's call (29 Nov): drop the teachers and kdT, fix the check, re-run cur.**
- **cur2 (qv-r2-cur2, dataset qwesdme/qv-r2-src v4)** is cur with stage 1 at 30 epochs (~195 steps, lr ≤ 8e-5).
  - Kept identical to shuf: lr 8e-4, warmup 2000, init 192:4:768:8, seed and the other stages. The lr was kept the
    same so the arm still differs from shuf only in its order; a gentler ramp would have changed the control as well.
  - The stages now end at about step 1720, inside the warmup.
  - shuf runs again beside cur2 as a free replay check, since the cost is per kernel. Its loss columns and checkpoints
    must match the first shuf.
- **v4 contents:** the source tarball is byte-identical to v3 (1a7e67fb…). run-gpu.sh is c779454a…. The other four
  files are unchanged.
- **The first shuf is being scored now** (cur-score/post), along with cur at R1 to confirm the collapse.

## 30 Nov: cur2 vs shuf (curriculum kill rules)

**Verdict: cur2 fails, so the curriculum is killed.** It hears held-out pro audio worse than shuf at every checkpoint
(pooled +1.26 pt [+0.74 +1.82] at avg), so there is no lead for "faster, not better" to downgrade. The budget is large
enough for a verdict. Under curriculum.md §4, cur passes only if every clause passes. Three clauses fail (held-out pro
PER, amateur, onset), and the incomplete one (text order) cannot change that. No champion is removed or
added; that is the user's call.

### The cur2 kernel trained

- **cur2** (qv-r2-cur2, dataset v4): 45,000 steps, VERIFY PASS, loss 8.2472 → 0.7568 (first and last 10 of 4,500
  lines), "loss ends at or below 2.5 (PASS)" under the new LOSS_MAX check, 0.38 s/step. Stage 1 at 30 epochs did not
  collapse as cur did.
- **shuf replay** (same kernel): loss 8.1629 → 0.5994, PASS, 0.37 s/step.
- **Replay check:** all 4,500 loss lines of the replay match the first shuf (`cur-out/qv/train-shuf`) once the timing
  fields are stripped. The weights differ only in the `m hours` wall-clock meta field: avg.qvw by 4 bytes (5.19184 in
  the first shuf, 5.05081 in the replay), ckpt-10000/20000/30000 by 3 bytes each (ckpt-30000: 3.47609 vs 3.37403). The
  replay is the same model, so the first shuf and its existing posteriors (cur-score/post/shufR0-2) are used.

### Kill-rule clauses (cur2 vs shuf)

R1 unless noted. "[CI]" is the tool's 95% CI. "Paired" means the tool's paired cur2 − shuf difference.

| clause | measure | cur2 | shuf | diff [CI] | threshold | verdict |
|---|---|---|---|---|---|---|
| held-out pro PER | bench-per-pro avg, "all pooled" (Ibrahim + Nabil per ayah + long-form −Ellhidan, 12 readers, 72,093 units) | 12.38% [10.28 14.36] | 11.12% [9.08 13.14] | +1.26 pt [+0.74 +1.82] (+11.3% relative) | better by ≥ 0.5 pt or ≥ 5% relative, and no headline column worse by > 0.3 pt | **FAIL** |
| — headline: Ibrahim (strict) | | 5.21% [4.59 5.88] | 3.96% [3.41 4.58] | +1.25 [+0.74 +1.76] | ≤ +0.3 | FAIL |
| — headline: Nabil (strict) | | 15.68% [14.05 17.66] | 12.76% [11.21 14.66] | +2.93 [+2.22 +3.68] | ≤ +0.3 | FAIL |
| — headline: Long −Ellhidan (free edges, 10 readers) | | 12.79% [11.00 14.78] | 11.70% [9.86 13.79] | +1.08 [+0.56 +1.63] | ≤ +0.3 | FAIL |
| — ayah pooled (Ibrahim + Nabil) | | 10.45% | 8.36% | +2.09 [+1.25 +2.93] | (per-pro.md's "pooled") | FAIL |
| persistence | paired all-pooled PER at 10k / 20k / 30k / avg | 21.89 / 15.66 / 13.55 / 12.38 | 20.11 / 14.09 / 11.75 / 11.12 | +1.79 [+1.36 +2.20] / +1.57 [+1.10 +2.07] / +1.81 [+1.17 +2.45] / +1.26 [+0.74 +1.82] | a lead that closes to within CI by 30k = "faster, not better" | **no lead**: cur2 trails at every checkpoint (Long −Ellhidan +1.75 / +1.55 / +1.74 / +1.08, all CIs > 0) |
| budget sanity | shuf@30k Ibrahim (ckpt-30000, R1) | (cur2@30k 6.78% [6.06 7.52]) | 5.39% [4.79 6.03] | shuf@30k − A1 −1.49 [−2.11 −0.87] | void if > 13.7% (2 × A1's 6.87) | **PASS**: budget large enough |
| amateur | dev am2 wrong/min, mode on | 1.249 | 0.860 | +0.388 [+0.223, +0.585]* | ≤ +0.05/min | **FAIL** |
| tracking (a) | dev-long2 (+dev-onset) pro wrong/min without Idris 036 | 1.74 | 2.14 | −0.40 [−0.53, −0.18]* | ≤ +0.05/min | PASS |
| tracking (b) | onset on→L p50 ms | 615 (noId 470) | 415 (noId 340) | +200 [+120, +370]* (noId +130 [+60, +195]*) | ≤ +10 ms | **FAIL** |
| text order, regenerated set | "similar" follow%, on | 62.5 [25.0,100.0] | 62.5 [25.0,100.0] | +0.0 [+0.0,+0.0] | not worse beyond CI | not worse (every arm scores 62.5 here) |
| | "similar" wrong-first %, on (bare the same) | 25.0 [0.0,50.0] | 37.5 [12.5,50.0] | −12.5 [−37.5,+0.0] | not worse beyond CI | not worse |
| text order, dev-jumps2 | "similar" follow%, on (bare the same) | 68.8 [56.2,87.5] | 62.5 [37.5,81.2] | +6.2 [+0.0,+18.8] | not worse beyond CI | not worse |
| | "similar" wrong-first %, on / bare | 43.8 / 37.5 | 43.8 / 50.0 | +0.0 [−18.8,+18.8] / −12.5 (bare: point) | not worse beyond CI | not worse |
| text order (overall) | both sets | | | no cur2 − shuf CI on the worse side | not worse beyond CI, on a set whose pool includes 78-114 and 2 | **INCOMPLETE** (both verifiers refuted the scorer's PASS): the regenerated set is surah 2 only, and only avg at R1 was scored |

Notes on the clauses:

- **Unscored (matrix):** the am2 / tracking run never started. Its driver was queued on heavy.lock and ended with the
  scorer's turn; only an empty `cur2-score/post/cur2R1.log` exists. The scripts are in `S/gpu/r2/cur2-score/matrix`
  (idempotent; `./run.sh`, then `bash ana.sh`). Even when it runs, it scores avg only, and R0/R2 come out as point
  differences (the binary pairs against shufR1 only). These clauses cannot rescue cur2, since PER already fails.
- **Text order is incomplete:** data/bench/cache has no surah 78-114 file for Jibreel or Ayman Sowaid (or any other
  cached reciter), so jumps-gen built all 28 plans from surah 2. A 78-114 set needs 50 whole-ayah files from
  everyayah.com (surahs 83, 88, 92, 99). That is a download and needs the user's OK, so nothing was fetched. Also
  skipped: the 10k/20k/30k checkpoints (the files exist locally) and the R0/R2 and c0 arms. Power is low: "similar"
  has n = 4 plans on the new set and 8 on dev-jumps2 (tuning-only).
- **PER pooling:** §4's "pooled" is read as the tool's "all pooled" (83% of units are long-form). Per-pro.md's
  ayah-only pooled fails too. The reader-level CIs (12 and 10 clusters) are approximate. The two-reader ayah-pooled CI
  is only [min, max] and should not be used on its own.
- **Persistence** used avg for 45k (§10 lists 45k; ckpt-45000 itself was not scored). Only R1 was scored for PER.
- Binary: `S/s123/qv-s123` (md5 2702b0bd), unchanged. Its A1 and X7R1 rows match per-pro's saved TSVs byte for byte
  (Ibrahim + Nabil and long-form), and it reproduces per-pro.md's A1 6.87 / 15.27 / 10.89 and X7R1 7.51 / 16.40 / 11.14.

### Held-out pro PER (bench-per-pro, R1, Ellhidan dropped)

PER % [95% CI]. Ibrahim and Nabil are strict per ayah (194 files, 6,255 units each). Long −Ellhidan uses free edges
(30 files, 59,583 units, CI over 10 readers). "pooled" covers all 12 readers (72,093 units). shuf and cur2 are listed
for the kill rules only and are not ranked against the champions.

| arm | Ibrahim | Nabil | Long −Ellhidan | ayah pooled (I+N) | pooled (I+N+Long) |
|---|---|---|---|---|---|
| A1 (gb:c8) | 6.87 [6.21 7.57] | 15.27 [13.59 17.20] | 10.89 [9.72 12.23] | 11.07 [6.87 15.27] | 10.92 [9.51 12.37] |
| X7R1 | 7.51 [6.79 8.34] | 16.40 [14.83 18.39] | 11.14 [9.86 12.61] | 11.96 [7.51 16.40] | 11.28 [9.77 12.87] |
| shuf@10k | 15.48 [14.47 16.56] | 26.99 [25.33 28.86] | 19.87 [18.20 21.80] | 21.23 [15.48 26.99] | 20.11 [18.18 22.25] |
| shuf@20k | 8.17 [7.42 8.94] | 18.69 [16.95 20.57] | 14.23 [12.85 15.87] | 13.43 [8.17 18.69] | 14.09 [12.30 15.82] |
| shuf@30k | 5.39 [4.79 6.03] | 14.61 [12.92 16.56] | 12.11 [10.70 13.87] | 10.00 [5.39 14.61] | 11.75 [9.98 13.46] |
| shuf avg | 3.96 [3.41 4.58] | 12.76 [11.21 14.66] | 11.70 [9.86 13.79] | 8.36 [3.96 12.76] | 11.12 [9.08 13.14] |
| cur2@10k | 17.65 [16.51 18.82] | 28.73 [27.13 30.54] | 21.62 [19.95 23.58] | 23.19 [17.65 28.73] | 21.89 [19.98 23.98] |
| cur2@20k | 9.69 [8.79 10.66] | 20.54 [18.85 22.41] | 15.77 [14.30 17.57] | 15.12 [9.69 20.54] | 15.66 [13.85 17.44] |
| cur2@30k | 6.78 [6.06 7.52] | 17.46 [15.86 19.34] | 13.85 [12.22 15.60] | 12.12 [6.78 17.46] | 13.55 [11.59 15.44] |
| cur2 avg | 5.21 [4.59 5.88] | 15.68 [14.05 17.66] | 12.79 [11.00 14.78] | 10.45 [5.21 15.68] | 12.38 [10.28 14.36] |

Paired against A1, pt [95% CI]:

| arm | Ibrahim | Nabil | Long −Ellhidan | pooled |
|---|---|---|---|---|
| X7R1 | +0.64 [+0.13 +1.21] | +1.14 [+0.48 +1.84] | +0.25 [+0.04 +0.52] | +0.36 [+0.12 +0.62] |
| shuf | −2.91 [−3.53 −2.30] | −2.51 [−3.42 −1.58] | +0.82 [−0.66 +2.47] | +0.20 [−1.14 +1.89] |
| cur2 | −1.66 [−2.30 −1.04] | +0.42 [−0.54 +1.42] | +1.90 [+0.65 +3.31] | +1.46 [+0.32 +2.78] |
| shuf@30k | −1.49 [−2.11 −0.87] | −0.66 [−1.65 +0.30] | +1.23 [+0.47 +2.05] | +0.83 [+0.02 +1.71] |
| cur2@30k | −0.10 [−0.72 +0.53] | +2.19 [+1.24 +3.22] | +2.97 [+1.84 +4.06] | +2.63 [+1.61 +3.69] |

- sub/del/ins (avg): shuf Ibrahim 3.18/0.34/0.45, cur2 4.28/0.38/0.54; shuf Long −Ellhidan 3.72/5.03/2.95, cur2
  5.12/4.73/2.94. shuf's long-form PER is mostly deletions (5.03, against A1's 3.64).
- Per long-form reader, cur2 − shuf (avg): 9 of 10 readers are positive. Haitham −0.26 [−2.13 +1.62] is the only
  negative one.
- Side finding, not a ranking: shuf avg is the best per-ayah streaming result in per-pro so far (Ibrahim −2.91*,
  Nabil −2.51* vs A1). On long-form −Ellhidan it is not better than A1 (+0.82 [−0.66 +2.47]).

Raw: `S/gpu/r2/cur2-score/perpro/` (rep-pair-{10k,20k,30k,avg}.txt, rep-long-pair-*.txt, rep-ref.txt,
rep-curve.txt, rep-long-curve.txt, ayah.tsv, long.tsv).

### Jumps (R1, avg; paired vs shufR1 mode on)

Bare "vs shuf" values are point differences: qv-s123 pairs bare rows only against shufR1's mode on. * marks a CI that
excludes 0. cur2 and shuf are not ranked against the champions.

**Regenerated set** (jumps-gen, pool 2+78-114, seed 1, whole ayahs, every join ≥ 1.002 s; 56 readings, 28 plans, all
from surah 2; none identical to a dev-jumps2 reading):

| arm | sim follow% on | sim wrong% on / bare | all follow% | all wrong% on (vs shuf) / bare | all jExcl on / bare | all wrong-dwell mean on (vs shuf) / bare | null false% |
|---|---|---|---|---|---|---|---|
| A1 | 62.5 [25,100] | 25.0 / 25.0 | 64.6 [47.9,79.2] | 60.4 (−22.9 [−37.5,−10.4]*) / 50.0 | 20.8 / 17.2 | 620 (−403 [−634,−180]*) / 551 | 0.0 |
| X7R1 | 62.5 | 37.5 / 37.5 | 68.8 [52.1,83.3] | 72.9 (−10.4 [−22.9,+2.1]) / 52.1 | 31.6 / 17.9 | 512 (−511*) / 336 | 0.0 |
| swR1 | 62.5 | 50.0 / 50.0 | 68.8 | 70.8 (−12.5 [−22.9,−2.1]*) / 54.2 | 26.3 / 21.4 | 487 (−536*) / 333 | 0.0 |
| shufR1 | 62.5 | 37.5 / 37.5 | 60.4 [43.8,75.0] | 83.3 / 62.5 | 33.3 / 18.2 | 1023 / 584 | 12.5 [0,37.5] |
| cur2R1 | 62.5 | 25.0 / 25.0 | 58.3 [43.8,72.9] (−2.1 [−8.3,+4.2]) | 81.2 (−2.1 [−6.2,+0.0]) / 58.3 | 18.2 (−15.2 [−30.3,+0.0]) / 16.7 | 1026 (+3 [−123,+131]) / 651 | 0.0 |

Similar follow.p50 (ms): A1 895, X7R1 795, swR1 795, shufR1 1010, cur2R1 1070 (+60 [+0,+120]).

**dev-jumps2** (112 readings, 56 plans):

| arm | sim follow% | sim wrong% on / bare | all follow% on (vs shuf) | all wrong% on (vs shuf) / bare | all jExcl bare | all wrong-dwell mean on (vs shuf) / bare | null false% |
|---|---|---|---|---|---|---|---|
| A1 | 68.8 | 43.8 / 50.0 | 74.0 (+11.5 [+3.1,+20.8]*) | 65.6 (−17.7*) / 42.7 | 17.9 | 747 (−356*) / 491 | 0.0 |
| X7R1 | 62.5 | 50.0 / 50.0 | 74.0 (+11.5*) | 71.9 (−11.5*) / 40.6 | 17.4 | 616 (−487*) / 418 | 0.0 |
| swR1 | 62.5 | 37.5 / 37.5 | 74.0 (+11.5*) | 62.5 (−20.8*) / 36.5 | 16.4 | 537 (−565*) / 362 | 0.0 |
| shufR1 | 62.5 | 43.8 / 50.0 | 62.5 | 83.3 / 51.0 | 17.5 | 1102 / 548 | 0.0 |
| cur2R1 | 68.8 | 43.8 / 37.5 | 69.8 (+7.3 [+0.0,+14.6]) | 79.2 (−4.2 [−11.5,+2.1]) / 52.1 | 16.4 | 921 (−181 [−369,−3]*) / 498 | 0.0 |

The dev-jumps2 values for A1, X7R1, swR1 and shufR1 match sw-score/matrix.json on all 440 jump2 key/mode entries.

**Jumps PER** (qv-hear per-ayah greedy PER, arm − shufR1, bootstrap over plans, 2,000 draws, seed 7). Jibreel and
Ayman are seen readers, so this is not held out:

| arm | regenerated set | dev-jumps2 |
|---|---|---|
| A1 | 17.25 (+3.83 [+2.24,+5.70]*) | 15.88 (+2.79 [+1.77,+3.89]*) |
| X7R1 | 17.95 (+4.53 [+2.89,+6.47]*) | 16.66 (+3.56 [+2.54,+4.64]*) |
| swR1 | 17.43 (+4.00 [+2.16,+6.14]*) | 16.37 (+3.27 [+2.15,+4.44]*) |
| shufR1 | 13.43 (ref) | 13.10 (ref) |
| cur2R1 | 15.84 (+2.41 [+1.98,+2.93]*) | 14.72 (+1.63 [+1.32,+1.95]*) |

CTC/unit, regenerated set: A1 0.592, X7R1 0.610, swR1 0.592, shufR1 0.491, cur2R1 0.562. dev-jumps2: 0.542, 0.569,
0.549, 0.463, 0.521.

Raw: `S/gpu/r2/cur2-score/jumps/` (new.json, new-summary.txt, dev.json, dev-summary.txt, per.txt, dry.txt,
dry78.txt). All four nn-post runs (cur2R1, shufR1, swR1, X7R1 on the new set) passed the horizon check ("0 changed []",
no oracle line).

### Matrix (am2, tracking)

There is no new table: the run did not start. The last Round-2 table, without cur2 and with deltas vs c0R1, is
`S/gpu/r2/sw-score/table.md`. A resumed run writes `S/gpu/r2/cur2-score/matrix/table.md` with arms A1, X7R1,
c0R0-2, swR0-2, shufR0-2 and cur2R0-2, and deltas vs shufR1.

### For the user

- cur2 is killed by the held-out pro PER clause. Whether to run the matrix anyway (for completeness), or fetch the 50
  files for the 78-114 jumps set, is the user's call. Neither can change the verdict.
- No champion change. shuf's per-ayah PER result (above) is a side finding, not a promotion.

**Matrix added later on 30 Nov** (cur2-score/matrix: the same s123 binary and arms as sw-score, paired vs shufR1):
- The amateur and both tracking clauses are now scored; the rows in the table above are updated.
- cur2 also fails the amateur clause (+0.39 am2 wrong/min) and the onset clause (+200 ms). It passes only pro wrong/min without Idris 036 (−0.40).
- R0 and R2 tell the same story: am2 w/min +0.28* and +0.28*, onset p50 +220* and +245 ms*.
- The full table is cur2-score/matrix/table.md (and summary.txt). The verdict is unchanged: killed.

## 30 Nov: banded models' first lock after the basmala (listener fix, installed)

- **User report:** in live use, x7r1, sw-r1 and sw-r0 were hard to lock at the start.
- **Reproduced on public audio.** After the basmala, the banded models often Locked al-Fatihah 1:2:1 and held it for about 3 s; on Kalbani 056 they needed 7.7–8.6 s against G-B's 4.8. The sw models also left the basmala's end about 1 s late.
- **Cause.** The banded posteriors are less peaky than G-B's, worst on a surah's first phones after the basmala: blank on spike frames is 0.30–0.46, against 0.06 for G-B. The tracker's basmala-exit prior and emission weights were tuned on G-B, so 1:2 wins.
  - It is not the 1-frame block cadence: the tracker state is identical under 1- and 8-frame blocks.
- **Fix.** banded.json takes an optional `"blank"`, a fixed tracker blank offset (the same code as `QV_X_BLANK`) applied only to banded runs. Installed values: x7r1 1.5, sw-r1 2.0, sw-r0 2.0.
  - bench-latency's `--post-arm ...:blank=D` replays it, so live equals the bench.
  - G-B/H output is byte-identical; banded posteriors are bit-identical to nn-post; tests pass. The listener's md5 is 72a0cfbb.
  - Backups: qv.pre-blank and banded.json.pre-blank.
- **Start table** (18 public dev files; first correct lock, mean minus G-B):
  - x7r1 +0.43 → +0.03 s; sw-r1 +1.39 → +0.07 s; sw-r0 +1.66 → +0.07 s.
  - On test2/test3, run once: all three are 0.25–0.28 s ahead of G-B (mean).
- **Dev matrix:**
  - Better: am2 wrong/min (X7R1 0.666 → 0.277, swR1 0.777 → 0.277, now below A1's 0.499), pro wrong/min without Idris 036 (about 1.0 → 0.45), onset p50 (250 → 180 ms) and cold start.
  - **Worse:** pro wrong/min and far/min with Idris 036 (X7R1 3.41 → 4.82, swR1 3.49 → 5.51). The banded models used to sit Searching on that hard recording; now they follow it and make wrong places. bare jExcl is +2 to +6 pt.
- **Still open:**
  - A brief wrong 1:2:1 Lock after the basmala (0.2–0.8 s) still appears, more often than with G-B. It is the tracker's own basmala→1:2 prior and affects every model; a fix there changes G-B, so it needs the scenario bench.
  - Kalbani 036 is still about 3 s behind G-B.
  - The 19-file sweep included data/fresh and eval/abdal, which the bench scores in long and onset, so those columns are no longer untouched for these runtimes.
- Files: scratchpad livefix/ (bench/, final/, test/, sweep/), refute/ and rvw/.
