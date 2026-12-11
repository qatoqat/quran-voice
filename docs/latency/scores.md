# Latency scoreboard (G-B avg zero-training arms; trained X6/X7 arms in §7)

Model `runs/kaggle-g/runs/g-b/avg`, public data only. Every number below was read from the output files, not from the run reports. 27 Nov 2026.

**Arms.** A0 = c8 block with the old gate (the installed listener). A1 = c8 block with the fixed gate (the reference). A2 = c4 block. A3 and A4 = A1 and A2 with one message per frame. SxRk = sliding-end proxy over chunk-x grids at lookahead k. H4 = hybrid: S4R3 for 12 frames after a pause, c8 block otherwise (exploratory, untuned).

**Sources.** S = `/tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad/scores`.

- **Matrix columns** (onset, word, cold start, onset-set deletion, wrong/far/flips, amateur wrong/min, compute) come from `$S/fix/matrix.json`. It was made with this command, from the repo root (binary `qv-fix`, md5 de3d7c6a):

  ```
  env RAYON_NUM_THREADS=3 nice $S/bin/qv-fix bench-latency --run runs/kaggle-g/runs/g-b/avg --matrix --amateur 40 --jobs 3 --verify whole --out $S/fix/matrix.json
  ```

  - It covers 238 professional onsets (7 recordings), 33 long files (241 min), and 104 amateur readings, of which the `whole` clip check scores 84 onsets and 17 readings.
- **Legacy columns** (scenario, amateur test, single clips, Abdal, dev PER, dev deletion) come from `$S/fix/merged/`:
  - That is `$S/legacy` (binary `qv`, md5 8cc61786), overwritten by the `$S/fix/legacy` reruns (`qv-fix`).
  - The commands are in `$S/fix/arms.sh` and `$S/fix/legacy.sh`, and each run's environment is in `<arm>-<lead>.env`.
  - A0, A1 and A2 legacy runs predate the fix. The fixes do not touch block posteriors, and `bench A1-off` is byte-identical under `qv-fix`.
  - Dev PER and deletion come from `$S/fix/merged/per/c{8,4}.txt`, made by `QV_CHUNK=8|4 QV_BENCH_HYBRID=M qv-fix bench-per --run M --every 2 --onset "$(cat $S/onset-flags.txt)" --onset-items 1000`.
- **Superseded files.** `$S/matrix.json` and `$S/legacy/table.txt` are the pre-fix runs. In those, missed onsets were dropped and sliding edge frames used block posteriors, so their numbers differ from the fixed runs and are not used here. Examples:
  - A1 onset→Locked p90 was 580; it is 763 now that misses count as 2000 ms.
  - S4R3 wrong/min was 0.342 and is now 0.334.
  - S8R1 within-5 s relocation was 61% and is now 73%.
  - S4R3 dev PER was 62.13 and is now 61.76.

  The "known numbers" in the task brief are these pre-fix values.
- **Where the reports' prose disagrees with the files**, the files win.
  - The pre-fix legacy report's P-gate fails S4R3 on PER and passes H4 on single-clip wrong-locked "because the CI includes 0". Under the point-estimate rule used below, the files say S4R3 passes PER (61.76) and H4 fails single-clip wrong-locked (14.9 vs 14.3).
  - No other disagreement was found between the fix report and its files.

**Cell format.** Each cell is `value (paired diff vs A1, lead on)`, and a `*` marks a 95% bootstrap CI that excludes 0. `(=)` means identical to A1. Legacy cells:
- Only amateur and single clips have paired CIs (bench-compare.py). Scenario, Abdal, PER and dev deletion are plain differences without a CI.
- `†` means the value was not run for this arm and is taken from the arm with the same posteriors (A0, A3 → A1; A4 → A2) or from the lead-off run (scenario, amateur and single-clip scores are ayah-level and do not depend on the lead).

Latencies are in ms: misses count as 2000, and places already shown before the onset count as 0.

## 1. Master table

Column definitions:
- **on→L**: professional onset after ≥ 250 ms of silence, until the right place is Locked.
- **word**: every stamped word start, re-timed by its reciter's stamp bias.
- **cold**: cold start, from the first sound until the first correct Locked place (37 files), as a mean.
- **del % (onsets)**: first unit deleted, on the onset set.
- **del % (dev)**: first unit deleted after a 0.8 s pause, from dev bench-per.
- **wrong, far, flips**: per minute while Locked, on the long sets.
- **WL**: wrong-locked %.
- **amat wrong/min**: wrong places per minute on the 17 verified amateur readings.
- **model ms/s**: model CPU per second of audio (schedstat, measured under load).

**Lead on** (`qv listen --fast`'s display lead):

| arm | on→L p50 | on→L p90 | word p50 | word p90 | cold mean | del % (onsets) | del % (dev) | wrong/min | far/min | flips/min | scen WL % | amat WL % | single WL % | amat wrong/min | Abdal exact | dev PER | model ms/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 370 (+40*) | 803 (+40*) | 320 (+40*) | 500 (+40*) | 2204 (+40*) | 22.7 (=) | 23.6† (=) | 0.279 (+0.013) | 0.063 (=) | 44.37 (+0.01) | 6.0 (=) | 31.0† (=) | 14.3† (=) | 1.56 (=) | 94.17 (=) | 60.92† (=) | 8.7 (=) |
| A1 | **330** | **763** | **280** | **460** | **2164** | **22.7** | **23.6** | **0.266** | **0.063** | **44.36** | **6.0** | **31.0†** | **14.3†** | **1.56** | **94.17** | **60.92** | **8.7** |
| A2 | 230 (−100*) | 712 (−51) | 210 (−70*) | 340 (−120*) | 2355 (+190) | 23.9 (+1.3) | 25.5 (+1.9) | 0.338 (+0.072*) | 0.072 (+0.008) | 44.50 (+0.14*) | 5.8 (−0.2) | 31.4† (+0.4) | 13.0† (−1.3*) | 2.24 (+0.68) | 93.30 (−0.87) | 61.14 (+0.22) | 12.4 (+3.6*) |
| A3 | 330 (=) | 763 (=) | 280 (=) | 460 (=) | 2164 (=) | 22.7 (=) | 23.6† (=) | 0.266 (=) | 0.063 (=) | 44.36 (=) | 6.0† (=) | 31.0† (=) | 14.3† (=) | 1.56 (=) | 94.17† (=) | 60.92† (=) | 8.7 (=) |
| A4 | 230 (−100*) | 712 (−51) | 210 (−70*) | 340 (−120*) | 2355 (+190) | 23.9 (+1.3) | 25.5† (+1.9) | 0.338 (+0.072*) | 0.072 (+0.008) | 44.50 (+0.14*) | 5.8† (−0.2) | 31.4† (+0.4) | 13.0† (−1.3*) | 2.24 (+0.68) | 93.30† (−0.87) | 61.14† (+0.22) | 12.4 (+3.6*) |
| S8R1 | 200 (−130*) | 1145 (+382) | 180 (−100*) | 690 (+230*) | 2176 (+12) | 32.8 (+10.1*) | 33.7 (+10.1) | 0.726 (+0.460*) | 0.144 (+0.080*) | 43.94 (−0.42*) | 7.8† (+1.8) | 31.0† (=) | 12.3† (−2.0*) | 2.34 (+0.78*) | 84.68 (−9.49) | 63.02 (+2.10) | 69.6 (+60.9*) |
| S8R2 | 240 (−90*) | 1042 (+279) | 210 (−70*) | 440 (−20) | 2132 (−32) | 27.7 (+5.0*) | 28.3 (+4.7) | 0.418 (+0.152*) | 0.106 (+0.042*) | 44.47 (+0.10) | 6.5† (+0.5) | 30.8† (−0.2) | 13.4† (−0.8) | 2.83 (+1.27*) | 89.31 (−4.86) | 61.88 (+0.96) | 69.6 (+60.9*) |
| S8R3 | 260 (−70*) | 700 (−63) | 240 (−40*) | 370 (−90*) | 2057 (−107*) | 23.1 (+0.4) | 25.7 (+2.1) | 0.363 (+0.097*) | 0.101 (+0.038*) | 44.70 (+0.34*) | 6.0† (=) | 31.1† (+0.1) | 14.5† (+0.2) | 2.05 (+0.49) | 93.49 (−0.68) | 61.51 (+0.59) | 69.6 (+60.9*) |
| S4R1 | 210 (−120*) | 1622 (+859*) | 180 (−100*) | 680 (+220*) | 2509 (+345*) | 33.6 (+10.9*) | 31.0 (+7.4) | 0.671 (+0.405*) | 0.118 (+0.055*) | 44.04 (−0.33) | 7.1† (+1.1) | 31.0† (−0.1) | 12.1† (−2.2*) | 2.73 (+1.17*) | 84.84 (−9.33) | 63.06 (+2.14) | 48.9 (+40.1*) |
| S4R2 | 230 (−100*) | 871 (+108) | 210 (−70*) | 420 (−40) | 2454 (+290*) | 29.0 (+6.3*) | 33.9 (+10.3) | 0.414 (+0.148*) | 0.110 (+0.046*) | 44.61 (+0.24) | 6.4† (+0.4) | 31.2† (+0.2) | 12.7† (−1.6*) | 2.24 (+0.68) | 90.65 (−3.53) | 61.70 (+0.78) | 48.9 (+40.1*) |
| S4R3 | 250 (−80*) | 486 (−277*) | 240 (−40*) | 320 (−140*) | 2217 (+53) | 18.5 (−4.2*) | 22.8 (−0.8) | 0.334 (+0.068*) | 0.101 (+0.038*) | 45.35 (+0.99*) | 5.5† (−0.5) | 30.4† (−0.6) | 16.1† (+1.8*) | 2.53 (+0.97*) | 95.52 (+1.35) | 61.76 (+0.84) | 48.9 (+40.1*) |
| H4 | 260 (−70*) | 576 (−187) | 260 (−20*) | 420 (−40*) | 2191 (+27) | 18.1 (−4.6*) | 22.8 (−0.8) | 0.342 (+0.076*) | 0.114 (+0.051*) | 44.98 (+0.62*) | 5.8† (−0.2) | 30.6† (−0.5) | 14.9† (+0.7) | 2.34 (+0.78*) | 95.21 (+1.03) | 61.19 (+0.27) | 57.6 (+48.9*) |

**Lead off** (`set_lead(0)`):
- Every matrix column equals lead on: the lead-off replay showed and sent exactly the same frames and messages on 144/144 items, in every arm.
- The legacy lead-off runs are the measured ones. Lead on was run only for A0, A1 and A2 (scenario), the block and sliding arms plus H4 (Abdal), every arm (drift), and A1 and H4 (slides). Where both were run, the scenario, Abdal and slides summaries are identical.
- Diffs in this table are still against A1 with the lead on.

| arm | on→L p50 | on→L p90 | word p50 | word p90 | cold mean | del % (onsets) | del % (dev) | wrong/min | far/min | flips/min | scen WL % | amat WL % | single WL % | amat wrong/min | Abdal exact | dev PER | model ms/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 370 (+40*) | 803 (+40*) | 320 (+40*) | 500 (+40*) | 2204 (+40*) | 22.7 (=) | 23.6† (=) | 0.279 (+0.013) | 0.063 (=) | 44.37 (+0.01) | 6.0† (=) | 31.0† (=) | 14.3† (=) | 1.56 (=) | 94.17† (=) | 60.92† (=) | 8.7 (=) |
| A1 | 330 (=) | 763 (=) | 280 (=) | 460 (=) | 2164 (=) | 22.7 (=) | 23.6 (=) | 0.266 (=) | 0.063 (=) | 44.36 (=) | 6.0 (=) | 31.0 (=) | 14.3 (=) | 1.56 (=) | 94.17 (=) | 60.92 (=) | 8.7 (=) |
| A2 | 230 (−100*) | 712 (−51) | 210 (−70*) | 340 (−120*) | 2355 (+190) | 23.9 (+1.3) | 25.5 (+1.9) | 0.338 (+0.072*) | 0.072 (+0.008) | 44.50 (+0.14*) | 5.8 (−0.2) | 31.4 (+0.4) | 13.0 (−1.3*) | 2.24 (+0.68) | 93.30 (−0.87) | 61.14 (+0.22) | 12.4 (+3.6*) |
| A3 | 330 (=) | 763 (=) | 280 (=) | 460 (=) | 2164 (=) | 22.7 (=) | 23.6† (=) | 0.266 (=) | 0.063 (=) | 44.36 (=) | 6.0† (=) | 31.0† (=) | 14.3† (=) | 1.56 (=) | 94.17† (=) | 60.92† (=) | 8.7 (=) |
| A4 | 230 (−100*) | 712 (−51) | 210 (−70*) | 340 (−120*) | 2355 (+190) | 23.9 (+1.3) | 25.5† (+1.9) | 0.338 (+0.072*) | 0.072 (+0.008) | 44.50 (+0.14*) | 5.8† (−0.2) | 31.4† (+0.4) | 13.0† (−1.3*) | 2.24 (+0.68) | 93.30† (−0.87) | 61.14† (+0.22) | 12.4 (+3.6*) |
| S8R1 | 200 (−130*) | 1145 (+382) | 180 (−100*) | 690 (+230*) | 2176 (+12) | 32.8 (+10.1*) | 33.7 (+10.1) | 0.726 (+0.460*) | 0.144 (+0.080*) | 43.94 (−0.42*) | 7.8 (+1.8) | 31.0 (=) | 12.3 (−2.0*) | 2.34 (+0.78*) | 84.68 (−9.49) | 63.02 (+2.10) | 69.6 (+60.9*) |
| S8R2 | 240 (−90*) | 1042 (+279) | 210 (−70*) | 440 (−20) | 2132 (−32) | 27.7 (+5.0*) | 28.3 (+4.7) | 0.418 (+0.152*) | 0.106 (+0.042*) | 44.47 (+0.10) | 6.5 (+0.5) | 30.8 (−0.2) | 13.4 (−0.8) | 2.83 (+1.27*) | 89.31 (−4.86) | 61.88 (+0.96) | 69.6 (+60.9*) |
| S8R3 | 260 (−70*) | 700 (−63) | 240 (−40*) | 370 (−90*) | 2057 (−107*) | 23.1 (+0.4) | 25.7 (+2.1) | 0.363 (+0.097*) | 0.101 (+0.038*) | 44.70 (+0.34*) | 6.0 (=) | 31.1 (+0.1) | 14.5 (+0.2) | 2.05 (+0.49) | 93.49 (−0.68) | 61.51 (+0.59) | 69.6 (+60.9*) |
| S4R1 | 210 (−120*) | 1622 (+859*) | 180 (−100*) | 680 (+220*) | 2509 (+345*) | 33.6 (+10.9*) | 31.0 (+7.4) | 0.671 (+0.405*) | 0.118 (+0.055*) | 44.04 (−0.33) | 7.1 (+1.1) | 31.0 (−0.1) | 12.1 (−2.2*) | 2.73 (+1.17*) | 84.84 (−9.33) | 63.06 (+2.14) | 48.9 (+40.1*) |
| S4R2 | 230 (−100*) | 871 (+108) | 210 (−70*) | 420 (−40) | 2454 (+290*) | 29.0 (+6.3*) | 33.9 (+10.3) | 0.414 (+0.148*) | 0.110 (+0.046*) | 44.61 (+0.24) | 6.4 (+0.4) | 31.2 (+0.2) | 12.7 (−1.6*) | 2.24 (+0.68) | 90.65 (−3.53) | 61.70 (+0.78) | 48.9 (+40.1*) |
| S4R3 | 250 (−80*) | 486 (−277*) | 240 (−40*) | 320 (−140*) | 2217 (+53) | 18.5 (−4.2*) | 22.8 (−0.8) | 0.334 (+0.068*) | 0.101 (+0.038*) | 45.35 (+0.99*) | 5.5 (−0.5) | 30.4 (−0.6) | 16.1 (+1.8*) | 2.53 (+0.97*) | 95.52 (+1.35) | 61.76 (+0.84) | 48.9 (+40.1*) |
| H4 | 260 (−70*) | 576 (−187) | 260 (−20*) | 420 (−40*) | 2191 (+27) | 18.1 (−4.6*) | 22.8 (−0.8) | 0.342 (+0.076*) | 0.114 (+0.051*) | 44.98 (+0.62*) | 5.8 (−0.2) | 30.6 (−0.5) | 14.9 (+0.7) | 2.34 (+0.78*) | 95.21 (+1.03) | 61.19 (+0.27) | 57.6 (+48.9*) |

**Side numbers, lead on.**
- **Onsets reached by every arm and mode** (n=162), p50/p90 in ms: A1 320/508, A2 230/438, S4R3 250/378, H4 250/455, S8R3 250/599.
- **Onset→posterior p50:** A1 370, A2 250, S8R1 220, S4R1 230, S4R3 270, H4 270. Its p90 is 2000 in every arm, because more than 10% of first units are deleted.
- **Cold-start p50/p90:** A1 1770/2748; S4R3 1850/2756; H4 1880/2732.
- **Model steps per second of audio:** A1 3.13, A2 6.25, S8 25.0, S4 25.0, H4 28.1.
- **Tracker and front end:** the tracker takes about 8.8 ms/s in every arm, and the front end 1.51 ms/s.
- **Other legacy scores, lead off.** Scenario relocation within 5 s and its p90 (s); drift tracker word and display word %; slides flagged %:

| arm | reloc within 5 s | reloc p90 (s) | drift tracker word % | drift display word % | slides flagged % |
|---|---|---|---|---|---|
| A1 | 94% | 4.4 | 85.1 | 64.8 | 37 |
| A2 | 94% | 4.4 | 84.1 | 66.8 | 40 |
| S8R1 | 73% | 7.6 | 79.6 | 65.4 | 30 |
| S8R2 | 91% | 4.4 | 83.4 | 65.4 | 37 |
| S8R3 | 85% | 5.1 | 85.0 | 65.2 | 33 |
| S4R1 | 61% | 10.5 | 79.3 | 64.7 | 27 |
| S4R2 | 76% | 7.6 | 83.3 | 65.4 | 40 |
| S4R3 | 79% | 7.6 | 86.0 | 65.4 | 37 |
| H4 | 94% | 4.4 | 85.5 | 65.4 | 33 |

## 2. P-gate

The rule is from plan.md, applied to point estimates against A1. A `*` marks a failure whose CI excludes 0.

| check | needed to pass |
|---|---|
| Wrong-locked | scenario ≤ 6.0, amateur ≤ 31.0, single clips ≤ 14.3 |
| Wrong-place | long sets ≤ 0.266/min, amateur ≤ 1.56/min |
| Abdal exact | ≥ 93.67 |
| Dev PER | ≤ 61.92 |
| Dev deletion | ≤ 26.6 % |

| arm | result | failing checks |
|---|---|---|
| A1 | PASS | reference |
| A3 | PASS | identical to A1 on every score |
| A0 | FAIL (marginal) | wrong/min +0.013, CI [0, +0.034] |
| A2, A4 | FAIL | wrong/min +0.072*; Abdal 93.30; amateur WL 31.4; amateur wrong/min +0.68 |
| S8R1 | FAIL | scenario WL 7.8; wrong/min +0.460*; amateur wrong/min +0.78*; Abdal 84.68; PER 63.02; deletion 33.7 |
| S8R2 | FAIL | scenario WL 6.5; wrong/min +0.152*; amateur wrong/min +1.27*; Abdal 89.31; deletion 28.3 |
| S8R3 | FAIL | wrong/min +0.097*; Abdal 93.49; amateur WL 31.1; single WL 14.5; amateur wrong/min +0.49 |
| S4R1 | FAIL | scenario WL 7.1; wrong/min +0.405*; amateur wrong/min +1.17*; Abdal 84.84; PER 63.06; deletion 31.0 |
| S4R2 | FAIL | scenario WL 6.4; wrong/min +0.148*; amateur WL 31.2; amateur wrong/min +0.68; Abdal 90.65; deletion 33.9 |
| S4R3 | FAIL | wrong/min +0.068*; single WL 16.1 (+1.8*); amateur wrong/min +0.97* |
| H4 | FAIL | wrong/min +0.076*; amateur wrong/min +0.78*; single WL 14.9 (+0.7) |

S4R3 and H4 pass scenario WL, amateur WL, Abdal, PER and deletion. Both fail the wrong-place checks, with intervals that exclude 0.

## 3. Pareto front

The front is over onset→Locked p50, onset→Locked p90 and wrong/min, lead on, lower is better.

| arm | on→L p50 | on→L p90 | wrong/min | why it is on the front |
|---|---|---|---|---|
| A1 (= A3) | 330 | 763 | 0.266 | best wrong/min |
| A2 (= A4) | 230 | 712 | 0.338 | |
| S4R3 | 250 | 486 | 0.334 | best p90 |
| S4R1 | 210 | 1622 | 0.671 | |
| S8R1 | 200 | 1145 | 0.726 | best p50 |

Dominated arms:
- A0, by A1.
- S8R2 and S4R2, by A2.
- S8R3 and H4, by S4R3.

On the 162 onsets reached by every arm and mode, S4R2 joins the front, and H4 is dominated by S4R3 and by A2.

With the trained arms the front is A1, X6R0 and X6R1 (§7.3).

## 4. The display lead

- **What the lead does in file replay: nothing.** The lead is floor(speed × (wait + 0.08 s)) phones. The fixed gate's wait is 0, so this rounds to 0 phones, and lead on and lead off are identical frame for frame (144/144 items, every arm). Cost: none. Benefit: none.
- **A modelled microphone lead** (`mic:<capture ms>`): the lead adds the arm's step compute and the capture time. The replay does *not* delay the release times by them, so these gains are optimistic by the 100 ms (plus compute) the lead compensates for.
  - `mic:20` is identical to lead on on 138–144/144 items.
  - `mic:100`, A1 against A1 with the lead on, with figures from the matrix file:
    - shown ahead of the filter's best word: 1.82% → 9.43% of Locked frames;
    - words shown before their re-timed start: 2.9% → 17.2%;
    - Locked p90 −180* ms; word p50/p90 −60*/−30* ms;
    - wrong/min +0.000, flips +0.63*/min.
  - So a real mic lead buys about one phone of catch-up, and costs words being shown early about 14 points more often.
- **The tracker's forecasts, not the lead, carry the onset p90.** In the `bare` mode, lead 0 plus `set_forecast(false)` turns off the mass-word pick and next-ayah anticipation. For A1:
  - ahead → 0%;
  - onset→Locked p50 +20* ms, p90 +693* ms (763 → 1456), mean +106* ms;
  - wrong/min +0.013 (not significant).

  Under `bare`, S4R3 has p90 890 and wrong/min 0.346, and A2 has 1568 and 0.355. Retiring the lead (plan §6) costs nothing in file replay. Retiring the forecasts is not free.

## 5. Recommendation

- **Ship A1 now:** the fixed step gate with c8 blocks, the lead as it is. §7.6 keeps this after X6/X7.
  - It is the only faster arm that passes the P-gate. A3 is identical to it, so per-frame messages add nothing on block posteriors.
  - Against the installed A0 it is 40 ms faster at onset p50, p90, word start and cold start (all with the CI excluding 0). Wrong/min is −0.013 (CI includes 0), and every other score is identical.
- **No sliding or hybrid arm can ship without training.**
  - The closest are S4R3 (onset −80*/−277* ms, deletion −4.2*) and H4 (−70*/−187).
  - Both raise wrong-place: long sets +0.068* and +0.076*/min (+26–29%), far-wrong +0.038*/+0.051*, amateur +0.97*/+0.78*.
  - S4R3 also raises single-clip wrong-locked by +1.8*.
  - They need 5.6× and 6.6× A1's model CPU.
- **X6 (frame-synchronous trained model) must, in this harness and against A1 with the lead on:**
  - **Hold the P-gate:**
    - long wrong/min ≤ 0.266 (far ≤ 0.063);
    - amateur wrong/min ≤ 1.56;
    - wrong-locked: scenario ≤ 6.0, amateur ≤ 31.0, single clips ≤ 14.3;
    - Abdal exact ≥ 93.67, dev PER ≤ 61.92, dev deletion ≤ 26.6.
  - **Beat the zero-training front to be worth its cost:**
    - onset→Locked p50 < 230 (A2) and p90 < 486 (S4R3);
    - word p50 < 210 (A2) and p90 < 320 (S4R3);
    - cold mean ≤ 2164;
    - onset-set deletion < 18.1% (H4);
    - plan target: onset→posterior p50 ≤ 205 (best today: S8R1 220, A2 250).
  - **Restate the plan's "posterior p90 ≤ 600".** It is censored at 2000 in every arm, so measure it on the common onsets instead: A1 786, best S8R3 540.
  - **Compute:** at most 48.9 model ms/s (S4R3). A1 uses 8.7.

## 6. Missing scores

- **Display modes:**
  - The `bare` and `mic` modes are paired only against A1 with the lead on. There is no paired bare-vs-bare or mic-vs-mic comparison.
  - The mic mode does not delay release times. The real capture latency of the user's device is unknown.
  - The tracker's time per release is not counted, and H4's mic mode uses the c8 step time.
- **Missing CIs:**
  - The scenario bench (21 recordings), Abdal, dev PER and dev deletion have no CIs.
  - The scenario's sliding-arm relocation loss is mostly one cold-start event, repeated across the scenarios.
- **Legacy runs with the lead on:**
  - Amateur and single clips were never run with the lead on, for any arm.
  - Scenario was run with the lead on only for A0, A1 and A2.
  - Slides was run with the lead on only for A1 and H4.
  - The A0, A3 and A4 legacy cells (marked †) are by construction.
- **bench-hold:** run only for A1 and A2 (pre-fix), and not wired to bench_feed. Sliding, per-frame and H4 have no hold score.
- **Amateur latency:**
  - Amateur onset, Locked and cold-start latency are not on the board. Truth is weak: even the checked set deletes 47.6% of A1's first units, with only 84 onsets and 17 readings.
  - Amateur wrong/min depends on the clip check (none, consensus, whole, c8). Only `whole` is shown.
- **Onset truth:**
  - No spectral-flux cross-check of onset truth.
  - Continuous-word truth relies on per-reciter stamp biases of 170–270 ms.
  - EveryAyah recordings have no word stamps, so they are absent from word latency and cold start.
- **X6 diagnostics:** the per-frame spike-phase histogram and spike share are not measured for any arm.
- **Front end:** the sliding and hybrid arms reuse a block arm's front end. The c8 and c4 fronts were bit-identical on all 2,135,108 rows, but no arm has its own front.
- **H4:** untuned (6 blank frames trigger it, 12 frames after). Only one setting was scored.
- **Compute:** schedstat is tick-granular and was read under load from the other agent. Compare the ratios between arms, not the absolute values.

## 7. Trained frame-synchronous model (X6/X7)

**Arms.** One qv-nn fine-tune of G-B: banded mask W=64, shifted U-Net, R drawn per step from {0,1,2} at weights 1:2:2, 3000 steps of 2×16,000 rows, lr 1e-4 (100-step warmup, cosine), G-B's data flags and seed 8, on 570.8 h of public data (180,461 utterances) with every bench reciter, file and held-out shard excluded. The arm model is the mean of checkpoints 2250–3000. XkRr = run k at runtime lookahead R=r.
- **X6** is plain CTC: 57 min wall, median 1.06 s/step, peak anon RSS 2510 MB, 0 clipped tensors.
- **X7** is the same command plus KD 0.5 from frozen G-B at chunk 8, window [f−2, f]: 73 min wall, median 1.44 s/step (1.36×), peak anon RSS 2673 MB, 4 clipped tensors. The R draws are identical to X6's (605/1196/1199).

**Sources.** X = `/tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad/x6`, X7 = `…/scratchpad/x7`.
- **Matrix columns:** `$X/score/matrix.json` (`matrix.sh`, binary `qv-score2`, md5 6af9bcfd). The arms are A1, A2, S4R3 and H4, plus six `--post-arm XkRr=<post dir>:R:<step ms>` arms (`post-arms.txt`), released by `Law::Frame{r:R}`. A1 and S4R3 reproduce §1 on every column except model ms/s.
- **Legacy columns:** `$X/score/legacy/` (`legacy.sh`, `qv-score`, md5 cd9aa0f2, `QV_BENCH_NN=<qvw>:R`). The A1 rerun is identical to `$S/fix/merged`.
- **Board:** `$X/score/board.txt`, `legacy-table.txt` and `cold.txt`. X7 vs X6 paired: `$X7/paired-r{0,1,2}.txt`.

### 7.1 Master table (lead on)

Cell format as in §1: diffs are against A1 in this matrix. Model ms/s is the t=1 stream cost measured under load (§7.5); A1 and S4R3 measured 9.9 and 53.8 in this matrix, against 8.7 and 48.9 in §1.

| arm | on→L p50 | on→L p90 | word p50 | word p90 | cold mean | del % (onsets) | del % (dev) | wrong/min | far/min | flips/min | scen WL % | amat WL % | single WL % | amat wrong/min | Abdal exact | dev PER | model ms/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | **330** | **763** | **280** | **460** | **2164** | **22.7** | **23.6** | **0.266** | **0.063** | **44.36** | **6.0** | **31.0** | **14.3** | **1.56** | **94.17** | **60.92** | **9.9** |
| S4R3 | 250 (−80*) | 486 (−277*) | 240 (−40*) | 320 (−140*) | 2217 (+53) | 18.5 (−4.2*) | 22.8 (−0.8) | 0.334 (+0.068*) | 0.101 (+0.038*) | 45.35 (+0.99*) | 5.5 (−0.5) | 30.4 (−0.6) | 16.1 (+1.8*) | 2.53 (+0.97*) | 95.52 (+1.35) | 61.76 (+0.84) | 53.8 (+43.9*) |
| X6R0 | 160 (−170*) | 453 (−310*) | 140 (−140*) | 240 (−220*) | 3008 (+843*) | 18.5 (−4.2*) | 28.6 (+5.0) | 0.287 (+0.021) | 0.076 (+0.013) | 44.93 (+0.56*) | 5.7 (−0.3) | 31.4 (+0.3) | 12.5 (−1.7*) | 3.31 (+1.75*) | 95.08 (+0.90) | 61.36 (+0.44) | 51.8 (+41.9*) |
| X6R1 | 190 (−140*) | 438 (−325*) | 180 (−100*) | 270 (−190*) | 2378 (+214*) | 21.4 (−1.3) | 27.4 (+3.8) | 0.312 (+0.046) | 0.097 (+0.034*) | 44.89 (+0.53*) | 5.9 (−0.1) | 31.7 (+0.7) | 13.8 (−0.5) | 2.73 (+1.17*) | 95.32 (+1.15) | 61.49 (+0.57) | 43.3 (+33.3*) |
| X6R2 | 230 (−100*) | 526 (−237*) | 200 (−80*) | 320 (−140*) | 2829 (+665*) | 21.8 (−0.8) | 28.3 (+4.7) | 0.329 (+0.063*) | 0.101 (+0.038*) | 44.81 (+0.44*) | 6.2 (+0.2) | 31.9 (+0.8*) | 13.1 (−1.1*) | 2.63 (+1.07*) | 94.89 (+0.72) | 61.00 (+0.08) | 43.6 (+33.6*) |
| X7R0 | 180 (−150*) | 469 (−294*) | 150 (−130*) | 250 (−210*) | 2852 (+688*) | 18.5 (−4.2*) | 26.8 (+3.2) | 0.346 (+0.080*) | 0.080 (+0.017) | 44.93 (+0.57*) | 5.8 (−0.2) | 30.9 (−0.1) | 12.6 (−1.7*) | 3.12 (+1.56*) | 95.28 (+1.11) | 61.68 (+0.76) | 44.0 (+34.1*) |
| X7R1 | 200 (−130*) | 490 (−273*) | 180 (−100*) | 280 (−180*) | 2364 (+200*) | 17.2 (−5.5*) | 25.1 (+1.5) | 0.321 (+0.055) | 0.084 (+0.021) | 44.77 (+0.41*) | 6.0 (=) | 30.8 (−0.2) | 13.5 (−0.7) | 2.63 (+1.07*) | 95.19 (+1.02) | 61.83 (+0.91) | 43.2 (+33.3*) |
| X7R2 | 240 (−90*) | 576 (−187*) | 220 (−60*) | 320 (−140*) | 2549 (+385*) | 19.3 (−3.4) | 26.0 (+2.4) | 0.317 (+0.051*) | 0.093 (+0.030*) | 44.86 (+0.50*) | 6.1 (+0.1) | 30.8 (−0.2) | 13.4 (−0.9*) | 3.02 (+1.46*) | 95.03 (+0.86) | 61.55 (+0.63) | 48.4 (+38.4*) |

- **Lead off and the other modes.**
  - `off` equals `on` on 144/144 items for every arm. The legacy scenario and drift runs with and without the lead are identical. Amateur, single clips, Abdal, slides and PER were run with the lead off only.
  - `mic:20` equals `on` on 141–144/144 items for the new arms (A1 141, H4 138).
  - `mic:100` lowers on→L p90: X6R0 413, X6R1 413, X7R0 453, X7R1 469 (A1 583, S4R3 463).
  - `bare` raises on→L p90 to 880 (X6R0), 913 (X6R1), 967 (X6R2), 885 (X7R0), 1009 (X7R1) and 1070 (X7R2), against A1 1456 and S4R3 890.
- **Onset→posterior p50** (target ≤ 205): X6R0 170, X6R1 200, X6R2 230, X7R0 190, X7R1 220, X7R2 250 (A1 370, S4R3 270).
- **Common onsets** (reached by every arm in this matrix, n=202; this is a different set from §1's n=162). On→L p50/p90: A1 325/580, S4R3 250/409, X6R0 160/369, X6R1 190/379, X7R0 180/350, X7R1 200/319. Posterior p90 (the restated "≤ 600" target): A1 770, S4R3 673, X6R1 470, X7R0 419, X7R1 428; every new arm is ≤ 574.
- **Cold-start p50/p90** (37 files): A1 1770/2748, X6R0 2020/7112, X6R1 1820/3884, X6R2 1860/6982, X7R0 2030/6950, X7R1 1820/3596, X7R2 1850/5308.
- **First-unit spike start − onset, p50** (onset set): A1 40, X6R0 70, X6R1 50, X6R2 50, X7R0 90, X7R1 70, X7R2 70. R=0 learned to spike about 20 ms later than R=1, so it is only 30 ms faster to Locked, not 40.
- **Spike phase** (spike starts by frame mod 8, all sets): every new arm is flat, with max/min 1.02–1.05 and even/odd 49.4–50.6%. A1 piles up at chunk position 0, with max/min 1.59. The plan's "no phase pile-up" condition holds.
- **X7 − X6, paired on the onset set** (95% CI):
  - R=0: deleted +0.0 [−2.9, +2.9] pt; p50 +20 [+10, +30].
  - R=1: deleted −4.2 [−8.0, −0.8]; p50 +10 [+10, +30]; p90 +52 [−75, +177].
  - R=2: deleted −2.5 [−5.5, 0.0]; p50 +10 [+10, +30].
- **Scenario relocation within 5 s:** 94–97% (A1 94%). **Drift tracker / display word %:** 83.6–85.3 / 66.3–69.6 (A1 85.1 / 64.8). **Slides flagged:** 33–43% (A1 37%).

### 7.2 P-gate (rule of §2)

| arm | result | failing checks |
|---|---|---|
| X6R0 | FAIL | amateur WL 31.4; amateur wrong/min +1.75*; dev deletion 28.6; long wrong/min +0.021 [−0.036, +0.082] |
| X6R1 | FAIL | amateur WL 31.7; amateur wrong/min +1.17*; dev deletion 27.4; long wrong/min +0.046 [−0.007, +0.107] |
| X6R2 | FAIL | scenario WL 6.2; amateur WL 31.9 (+0.8*); long wrong/min +0.063*; amateur wrong/min +1.07*; dev deletion 28.3 |
| X7R0 | FAIL | long wrong/min +0.080*; amateur wrong/min +1.56*; dev deletion 26.8 |
| X7R1 | FAIL | long wrong/min +0.055 [+0.000, +0.128]; amateur wrong/min +1.07* |
| X7R2 | FAIL | scenario WL 6.1; long wrong/min +0.051*; amateur wrong/min +1.46* |

- **Every arm fails amateur wrong/min** with a CI that excludes 0. It is measured on 17 verified readings.
- **Every arm exceeds A1's far-wrong rate** of 0.063 (0.076–0.101). §5 asks for it, but it is not a §2 gate check.
- **X7R1 is the closest:** it passes every wrong-locked check, Abdal, PER and both deletion checks.
- **Faster arms fail on wrong places:** like A2 (+0.072*), S4R3 (+0.068*) and H4 (+0.076*), no trained arm keeps long wrong/min ≤ 0.266. More lookahead does not help: X6R0 0.287 < X6R1 0.312 < X6R2 0.329.

### 7.3 Pareto front (on→L p50, p90, wrong/min, lead on)

| arm | on→L p50 | on→L p90 | wrong/min | why it is on the front |
|---|---|---|---|---|
| A1 | 330 | 763 | 0.266 | best wrong/min |
| X6R0 | 160 | 453 | 0.287 | best p50 |
| X6R1 | 190 | 438 | 0.312 | best p90 |

- X6R0 dominates every former front member except A1 (A2, S4R3, S4R1 and S8R1), and also H4, S8R3, X6R2, X7R0, X7R1 and X7R2.
- X6R1 also dominates S4R3.
- On the n=202 common onsets, X7R1 has the best p90 (319), but its wrong/min (0.321) is above X6R0's.

### 7.4 Learning curve

Held-out CTC loss is `nn-loss --held-out` on the bench reciters' never-trained pro utterances: 24 batches, 76.1 min, unaugmented (`$X/curve/heldout-bench-reciters.txt`, `$X7/curve/heldout-*.txt`). The onset-set columns come from `$X/curve/bench-*.txt` and `$X7/curve/bench-*.txt` (misses at 2 s).

| model | held-out loss R=0/1/2 | R=0 del %, on→L p50/p90 | R=1 del %, on→L p50/p90 | R=2 del %, on→L p50/p90 |
|---|---|---|---|---|
| G-B (step 0) | 0.4863 / 0.4607 / 0.4507 | 31.1, 190/789 | 33.6, 210/796 | 34.9, 250/836 |
| X6 ckpt-1000 | 0.4585 / 0.4409 / 0.4294 | 23.5, 155/473 | 22.3, 180/503 | 23.1, 210/591 |
| X6 ckpt-2000 | 0.4410 / 0.4234 / 0.4092 | 18.9, 160/450 | 21.0, 190/441 | 22.7, 230/540 |
| X6 ckpt-3000 | 0.4331 / 0.4161 / 0.4035 | 18.9, 160/429 | 21.0, 190/438 | 21.8, 230/526 |
| X6 avg | 0.4333 / 0.4165 / 0.4045 | 18.5, 160/453 | 21.4, 190/438 | 21.8, 230/526 |
| X7 ckpt-1000 | 0.4600 / 0.4381 / 0.4253 | – | 13.9, 200/400 | 16.0, 230/455 |
| X7 ckpt-2000 | 0.4430 / 0.4259 / 0.4132 | – | 18.5, 210/460 | 18.9, 240/562 |
| X7 ckpt-3000 | 0.4393 / 0.4221 / 0.4105 | – | 18.9, 200/490 | 19.3, 240/579 |
| X7 avg | 0.4404 / 0.4228 / 0.4123 | 18.5, 180/469 | 17.2, 200/490 | 19.3, 240/576 |

- **Fine-tuning works mostly through deletions:** at R=1 they fall from 33.6% to 21.0% by step 2000, and to 13.9% by step 1000 with KD.
- **KD's deletion gain fades as the lr anneals.** At ckpt-1000, R=1, X7 − X6 is −8.4 [−12.6, −4.6] pt (`$X7/curve/paired-s1000-r1.txt`), and scenario WL is 5.7 vs 6.2 (R=2: 5.8 vs 6.4). At the averaged arm the gap is −4.2 pt and 6.0 vs 5.9. ckpt-1000 was not chosen as an arm, because that would be choosing on the bench.
- **KD costs about 1.5% of held-out CTC fit** (0.4228 vs 0.4165 at R=1) and moves first-unit spikes about 20 ms later. The [f−2, f] window penalises leading the teacher but not lagging it.

### 7.5 Release law and CPU cost (measured)

- **Law:** frame f depends on fbank rows ≤ 4(f+R)+6, and row 4(f+R)+6 does change it. That row ends at 40f+85+40R ms, which is **frame end + 45 ms + 40·R**, the plan's law exactly. The conv front and the shifted U-Net add nothing.
  - Proofs: the `horizon` and `stream_tests` unit tests; `nn-post --check 40` (0/40 frames changed when later rows are replaced); 1296 sample-level perturbation runs on Abdal 001, Abdal 036 and Jibreel (`$X/leak/out/x{6,7}-r{0,1,2}.txt`).
  - `nn-stream` released all 74,365 frames per arm at exactly that row, bit-identical to the windowed forward that was scored.
- **Caveats:**
  - **Resampler.** On the original recording, the offline zero-phase resampler makes a frame read 1.9–2.0 ms past the claim (`$X/leak/out/resampler.txt`). Live, `Stream16k` waits for those samples, so the true live law is +47 ms. No scored frame was affected, because the 10 ms feed releases every frame 5 ms after the claim. For X9's "+45 + 40R + ≤ 3 ms", 2 ms of the tolerance is the resampler's.
  - **Level match.** The legacy benches (scenario, amateur, single clips, Abdal, drift, slides) take `Listener::fbank`, whose level match runs over the whole recording, so their frames depend on later loudness (`$X/leak/out/legacy.txt`). The same holds for A1, so the pairs are like-for-like. The matrix and `nn-post` use the causal Front.
- **CPU per second of audio**, as a t=1 stream on one thread (`nn-stream`):

| run | X6R0 | X6R1 | X6R2 | X7R0 | X7R1 | X7R2 |
|---|---|---|---|---|---|---|
| near idle (`$X/score/stream-idle/`, load 1.2–3.3) | 26.4 | 24.2 | 28.4 | 31.6 | 30.9 | 26.1 |
| under bench load (`$X/score/stream/`, used by the matrix) | 51.8 | 43.3 | 43.6 | 44.0 | 43.3 | 48.4 |

  - X6 and X7 have the same graph, so the 24–32 idle spread is machine load, not R.
  - Near idle, a frame costs 0.97–1.27 ms and the step p99 is ≤ 2.53 ms. That is about 3% of one core, under the plan's 1.5–2 ms per frame estimate and under the ≤ 48.9 ms/s budget.
  - Under load, X6R0 (51.8) is over the budget. These are a different measurement from A1's block schedstat (§6), so compare ratios within one column only.
  - KD costs nothing at runtime; the teacher runs only in training.

### 7.6 Decision

- **Ship candidate: no.** A1 stays the shipped arm (§5). Every trained arm is faster than A1 on on→L and word latency (every CI excludes 0), and X6R0, X6R1 and X7R0 meet all four on→L and word targets of §5, but none holds the P-gate. They also regress cold start (+200 to +843 ms mean, CI excluding 0).
- **X6 success rule at R=1:**
  - Met: posterior-out p50 200 (≤ 205); posterior p90 on common onsets 470 (≤ 600); flat spike phase.
  - Not met: the P-gate.
- **X7 success rule:** at R=1 deletions fall 20% relative (21.4 → 17.2, paired CI excludes 0), but not at equal latency (p50 +10, CI [+10, +30]), and wrong-locked does not fall (5.9 → 6.0). **The X7 kill rule does not fire either:** KD does bring a precision gain.
  - Dev deletion 27.4 → 25.1 and amateur WL 31.7 → 30.8 turn two failing checks into passes.
  - X7R1 is the only arm that fails nothing but the wrong-place checks.
- **R: 1.** R=0 has a cold p90 of about 7 s, dev deletion of 26.8–28.6, and fails more checks. R=2 misses the latency targets and fails scenario WL. X7R1 is the only arm under 18.1% onset deletion.
- **KD: kept, conditionally.** It costs training time (1.36×) but no runtime. It owes an equal-latency fix for the lag bias it taught.
- **X6 kill rule:** "no R passes the P-gate even after X7" holds by the letter. The plan's fallback is chunk 2 with KD in the own trainer.
  - Against reading this as a verdict on frame-sync attention: every faster arm fails the same wrong-place checks by similar amounts, trained or not (A2, S4R3, H4: +0.068 to +0.076*/min). More lookahead (R=2) makes it worse, not better.
- **Next experiment: X6-fallback as a discriminating A/B.** Run X7's command exactly (data, seed, R draws, KD 0.5, 3000 steps), with the student mask set to chunk 2 instead of the band, and score it in this matrix against A1 and X7R1.
  - If chunk 2 holds wrong/min ≤ 0.266 and amateur ≤ 1.56: frame-sync is retired as the plan says.
  - If it fails the same checks: the wrong-place cost belongs to fast release itself, not to the attention form. X7R1 then stays the model, and the work moves to the tracker's lock evidence. The lag-symmetric KD window is the separate A/B after that.

### 7.7 Missing and caveats

- **bench-hold was not run.** Its frozen class table (`hold-classes.tsv`, sha256 7b13acbab273…) and `mkclasses.py` are gone, and a rebuilt table would not be the frozen one.
- **Amateur wrong/min rests on 17 readings.** The onset set has 238 onsets, and its deletion CIs are about ±5 pt; the paired CIs are the ones to trust.
  - For X7R2, the matrix's CI on onset deletion includes 0, while `$X7/paired-r2.txt` gives −3.4 [−6.7, −0.4].
- **Dev and onset-set deletion disagree for X6.** Dev deletion rises (27.4–28.6 vs 23.6) while onset-set deletion falls (18.5–21.8 vs 22.7). This is unexplained.
- **Data hygiene.** 44 held-out test-shard tlog clips and 11 dev clips have a kept copy in the training shards under another ayah label; this is inherited from G-B, and none carries the same label. The matrix amateur set and single clips use none of them. The legacy 3-draw amateur test uses 2 of them in 2 of 312 readings. The fix is to drop training utterances whose feature hash matches a held-out utterance.
- **Mic modes and compute.** Mic modes use the loaded per-frame cost (1.73–2.07 ms) as step compute. Built-in arms' compute and mic100 rows vary slightly between matrix runs (a rerun gave A1 8.3 ms/s). All other columns are reproducible.
- **Bookkeeping.** `matrix.times`'s "exit 0" is the exit status of `date`, not of qv. The run did complete: 144/144 items, and the JSON was written.

## 8. Kaggle T4 arms (27 Nov): the std-only GPU trainer, and 4x the steps

Same matrix (arms A1, A2, S4R3, H4, X6R0-2 plus the two T4 runs at R=0/1/2, one qv-score2 invocation, 4171 s,
144/144 items, every stream bit-identical to its nn-post dir). Lead on; * = CI vs A1 excludes 0.
- **a1**: the X6 recipe exactly (3000 steps, seed 8, accum 2x16k, R {0,1,2} 1:2:2), fp16 split-TC path with device CTC.
- **a2**: 12000 steps, `--noise-bank 60` (so 4x steps and the bank are confounded).

| arm | L p50/p90 | word p50/p90 | cold | del% | long wrong/min | far/min | amat wrong/min | held-out loss R=1 |
|---|---|---|---|---|---|---|---|---|
| A1 | 330/763 | 280/460 | 2164 | 22.7 | 0.266 | 0.063 | 1.56 | - |
| X6R0 / a1R0 / a2R0 | 160/453, 170/513, 180/531 | 140/240, 140/260, 150/270 | 3008, 2888, 3258 | 18.5, 18.9, 21.4 | 0.287, 0.304, 0.359* | 0.076, 0.080, 0.093* | 3.31*, 2.53*, 3.22* | |
| X6R1 / a1R1 / a2R1 | 190/438, 190/490, 210/490 | 180/270, 180/280, 180/300 | 2378, 2526, 3057 | 21.4, 21.4, 21.8 | 0.312, 0.312, 0.350* | 0.097*, 0.093*, 0.089* | 2.73*, 2.53, 2.53* | 0.4165, 0.4145, **0.3830** |
| X6R2 / a1R2 / a2R2 | 230/526, 230/611, 240/660 | 200/320, 210/340, 220/360 | 2829, 2805, 3074 | 21.8, 23.9, 20.6 | 0.329*, 0.329*, 0.384* | 0.101*, 0.093*, 0.084* | 2.63*, 3.12*, 2.53* | |

- **The GPU trainer reproduces CPU training** on every scoreboard metric within noise (a1 vs X6; long wrong/min at R=1
  is 0.312 for both), so Kaggle T4 arms count as X6-equivalent from here on.
- **4x training lowers held-out CTC loss 8% and makes tracking worse:** a2 is the worst trained arm on long wrong/min at
  every R (0.350-0.384) and on cold start (+0.9-1.1 s). Held-out CTC loss is not a proxy for pointer precision; more
  CTC training is retired as a lever. Every arm still fails the wrong-place gate, so the legacy P-gate benches were not
  run for a1/a2 (they cannot pass).
- Next: the read-ahead / prompted-decoding line (docs/latency/prompted/plan.md), E0 oracle bound first.

## 9. E0: read-ahead oracle bounds (27 Nov; docs/latency/prompted/plan.md §2)

One matrix (frozen binary qv-fix md5 c8b26431, 144/144 items, lead on), base X7R1 = gb/fsync+kd:r1. Oracles know the
true word (identity only) and act only on the tracker's own events. Names in the new scheme (docs/MODELS.md).

| arm | long wrong/min | long far/min | on->L p50/p90 | amateur wrong/min | locked.miss% | cold mean |
|---|---|---|---|---|---|---|
| gb:c8 (A1) | 0.266 | 0.063 | 330/763 | 1.56 | 3.4 | 2164 |
| X7R1 | 0.321 | 0.084 | 200/490 | 2.63 | 2.5 | 2364 |
| O-land | 0.253 | 0.038 | 200/391 | 2.83 | 1.7 | 2364 |
| O-set (land only if truth in H) | 0.287 | 0.072 | 200/460 | 2.83 | 2.5 | 2364 |
| O-veto | 0.312 | 0.068 | 200/490 | 2.24 | 2.5 | 2364 |
| O-escape | 0.321 | 0.084 | 200/490 | 2.73 | 2.5 | 2364 |
| O-emit (in-encoder prompt) | 0.321 | 0.084 | 200/490 | 2.63 | 2.5 | 2364 |
| O-land+veto+escape | 0.241 | 0.021 | 200/391 | 3.12 | 1.7 | 2364 |
| O-land+cold | 0.253 | 0.038 | 200/391 | 2.92 | 0.8 | 2137 |
| O-wrong (strongest distractor) / @0.5 / @0.25 | 0.709 / 0.536 / 0.397 | 0.262 / 0.177 / 0.114 | | 3.41 / 3.41 / 2.83 | | |

Reading, against plan.md §2's rules:
- **Pro long: go.** A perfect landing alone beats gb:c8 on wrong/min and far/min at X7R1's latency (p90 490 -> 391);
  with veto + escape 0.241 / 0.021. Landing at cold start also fixes cold mean (2137 < 2164).
- **Amateur: the kill rule fires by the letter** (no oracle reaches 1.56; landing makes amateur worse). With pro
  prioritised, the line continues for pro; amateur needs better evidence (model side), not better choices. 17 checked
  readings only.
- **hyp.rs coverage is the bottleneck:** O-set gets 50% of O-land's gain (0.287 vs 0.253), exactly the fix threshold
  -> improve the hypothesis generator before M1.
- **lambda_max < 0.25:** a wrong landing at a quarter weight already costs +0.076 wrong/min, so landing must be gated
  hard (only on clear wins) and paired with the lost/abstain outcome.
- **M4 (in-encoder prompting) is dead:** O-emit changes nothing beyond O-land.
- **Cause table, full sets** (`bench-latency --cause`, e0f/full/cause.txt): pro long, share of Locked-wrong episodes —
  same ayah > 1 word 47-51%, adjacent ayah 15-21%, other 14-18%, restart artifacts 8-10%, twins 3%; truth word +-1 in H
  at the episode start 78-79% (93% for same-ayah, 100% for adjacent, ~11-29% for "other"). Amateur: adjacent ayah
  behind 31-45%, <= 2 s after a jump 25-31%, other 20-25%.
- **Restart artifacts inflate every arm's long wrong/min:** without them gb:c8 is 0.245/min and X7R1 0.287/min
  (gap +0.042, not +0.055). The P-gate keeps the uncorrected numbers for continuity; report both from now on.

## 10. New scoring: reading phases and jumps (28 Nov 2026)

Full matrix with the phase and jump harness (`qv-fix` 18cd0df5, `--sets onset,long,amateur,jumps --amateur 40
--pair X7R1`, 114 min; scratchpad/fix/full/). Lead on. Jump set: 56 readings, Jibreel + Ayman, 8 per kind, so the
jump columns have wide CIs (all-kinds n = 24 plans). "lost" = reading time with no Locked place (today mostly lag,
not an explicit lost outcome yet); cost3 = 3 x wrong-locked% + lost%.

| arm | pro wrong/min | pro far/min | read prec% | read lost% | start lock p50 | start wrong/start | relock p90 vs A1 | cont ok% | cold p50 | am wrong/min | am read prec% | am cost3 | jump follow% | jump wrong-first% | skip2 follow% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gb:c8 (A1) | **0.266** | **0.063** | 99.6 | 5.1 | 850 | **0.24** | 0 | 98.2 | **1770** | **1.56** | **90.9** | **35.1** | 75.0 | **58.3** | 25 |
| A2 | 0.338 | 0.072 | 99.5 | 5.1 | 690 | 0.30 | -80 | 98.1 | 1770 | 2.24 | 90.0 | 37.3 | 77.1 | 70.8 | 38 |
| H4 | 0.342 | 0.114 | 99.5 | 4.7 | 610 | 0.37 | -77 | 98.7 | 1880 | 2.34 | 90.7 | 35.9 | 77.1 | 83.3 | 38 |
| X6R0 | 0.287 | 0.076 | 99.6 | 5.0 | 610 | 0.35 | -150 | 98.6 | 2020 | 3.31 | 87.7 | 44.2 | **81.2** | 72.9 | 50 |
| X6R1 | 0.312 | 0.097 | 99.6 | 4.8 | 650 | 0.37 | -130 | 98.6 | 1820 | 2.73 | 88.4 | 40.8 | 77.1 | 68.8 | 50 |
| X7R1 | 0.321 | 0.084 | 99.6 | 4.9 | 580 | 0.33 | -120 | 98.7 | 1820 | 2.63 | 88.8 | 40.9 | **81.2** | 72.9 | 50 |
| X7R2 | 0.317 | 0.093 | 99.6 | 4.9 | 620 | 0.35 | -90 | 98.7 | 1850 | 3.02 | 88.9 | 40.8 | 79.2 | 68.8 | 38 |
| a1R0 | 0.304 | 0.080 | 99.6 | 5.0 | 610 | 0.33 | -150 | 98.5 | 2110 | 2.53 | 88.1 | 43.3 | 79.2 | 72.9 | 38 |
| a2R1 | 0.350 | 0.089 | 99.6 | 4.9 | 690 | 0.37 | -110 | 98.4 | 1920 | 2.53 | 89.9 | 38.0 | 77.1 | 77.1 | 38 |

Every arm: repeat and back follow 100%, similar 62%, far 75%; null false-jump 0%; pause resume-ok 99%.

Reading (paired CIs vs A1):
- **gb:c8 stays the best overall.** Pro long wrong/min, far/min, start wrong-locks, cold start and every amateur
  column are best or tied-best; no other arm beats it significantly on any precision column.
- **The fast arms (R family, T4 copies) buy speed, not precision.** They relock after pauses 80-150 ms sooner (p90),
  follow skips 150-250 ms sooner, and spend ~0.2 pt less of the reading lost, but they churn ~2 more moves/min, take
  ~0.1 more wrong locks per start, and lose 2-3 pt amateur precision. X6R0/X7R0/a1R0/a2R0 also have a long cold-start
  tail (p90 +2.7 to +4.5 s).
- **Pro reading is already near its ceiling:** 99.6% precision when locked and ~0.4% of reading time wrong-locked in
  every arm; the remaining cost is lost time (~5%) and the start.
- **Jumps are the open problem.** In 58-83% of jumps a wrong Locked place comes before the right one (A1 lowest). skip2
  is followed only 25-50% of the time within 3 s and similar 62%. This is where the lost outcome (M1 PD-lost) and
  better hypothesis coverage should pay off; Round 1 is scored on these columns.
- **Amateur:** cost3 35 (A1) to 44: wrong locks still outweigh lost time ~3:1 after weighting, so abstaining is the
  lever there, not speed.

## 11. Round 1, tracker only, no training (28 Nov 2026)

Full table and verdict: [round1.md](round1.md#scoreboard-verdict-28-nov). In short: gb:c8 stays the champion. The N3 gate
saves 20-40 ms at onsets but costs amateur precision. The M1 decision switches capture ~0% of the large oracle headroom
(the right landing would cut jump wrong-first from 73% to 42%; with veto and escape, amateur precision would rise from
88.8% to 97.6%). The next gains need a better signal from the model (Round 2), not new tracker rules.

## 12. Surah curriculum and dataset survey (28 Nov 2026)

Plan, stages, control, kill rules and push list: [curriculum.md](curriculum.md) (cur vs shuf, both from random, not run yet). What Quran Lab, tilawa/muaalem and HF models train on, and which datasets fit us: [datasets.md](datasets.md).

Pace census (568.6 h by pace tier x source x reciter), is fast pace an A1 weakness (no, within reader; between readers TL degrades as much), reciter-coherent batches and the adaptive pace curriculum (rc2 / pf / pa, not run yet): [pace.md](pace.md).
Dataset quality and published results (28 Nov): [datasets-quality.md](datasets-quality.md). X6 corpus 66-101 h of 568.6 h bad (tlog 55-90 h); proposed local exclusion list 26.6 h (`data/dq/exclude.tsv`); A1 1.4x behind the 2025 EveryAyah+tlog models, 2.4-9.3x behind muaalem/tilawa and 5.6-27x behind TajweedFormer (QL studio, quoted only).

Ideas 1-3 of tilawa.md §4 on dev (29 Nov, s123): [tilawa.md §5](tilawa.md#5-steps-1-3-on-dev-28-nov). A1+antT passes its kill rules (jump wrong-first 65.6 → 43.8) at a stability cost (am2 unlocked +2.0*); jump gates move to bare-mode jExcl + wrong-dwell; O-TIL passes round2.md #1's amateur clauses (am2 −0.472* vs X7R1), pro clause without Idris 036 pending.

Round 2 aug on dev (29 Nov): [round2.md §2-4](round2.md#29-nov-aug-on-dev-kill-rule-3-fires). Kill rule 3 fires: augR1 vs c0 am2 wrong/min +0.250 [−0.096, +0.628], so aug is dropped and, by rule 4, kdaug; no single part helps am2 (rir +0.583*). c0R1 is far behind A1 on am2 (+0.971*) and a1R1 (+0.749*): the Round-2 recipe changes need the user's look before kdT.

c0 on amateur2 (29 Nov): [c0-am2.md](c0-am2.md). c0R1's am2 gap (+0.749* vs a1R1) is the cross-user join: clips 2-4 +0.777*, clip 1 −0.028; heard clip by clip c0 ties a1R1 (PER −0.32, tracker +0.080 [0, +0.171]). dev-long2 deficit (+1.21* vs A1) stays open; gate cross-recipe arms on am2-single.

Round 2 gate 1 on dev (29 Nov): [round2.md §1](round2.md#29-nov-gate-1-on-dev-no-teacher-passes-tarm--none). No teacher passes, TARM = none: T1 am2 joined +0.388 [+0.245, +0.645]* vs X7R1 (loss at the joins), am +1.80*, pro without Idris 036 1.46; T2/T3 stalled at the blank plateau (PER 83-100%, unlocked 99.6%). No --kd-lag; re-run or stop is the user's call.
- 29 Nov evening: cur collapsed to the blank plateau (training failure); v4 LOSS_MAX check; re-run as cur2. round2.md "29 Nov evening".

Round 2 sw on dev (29 Nov): [round2.md §4'](round2.md#29-nov-sw-on-dev). swR1 vs c0R1 joined am2 −0.694 [−0.850, −0.422]* (gate passes); bare jExcl +2.6 pt and long −0.82* without Idris 036 pass; join onset latency 0.964 → 0.529 s. The clip-1 guard fails per clip-1 minute (+0.107, one cold-start episode) and passes as a contribution (+0.028): the user's call. shuf hears amateurs worse (clip-1 PER +6.45*); cur re-runs as cur2.
- 30 Nov: user reads the sw clip-1 guard as the contribution per total am2 minute, so sw PASSES; --switch joins the Round-2 recipe (not a champion change). round2.md "29 Nov: sw on dev".
- 30 Nov: cur2 vs shuf: curriculum killed. Held-out pro PER all pooled +1.26 pt [+0.74, +1.82]* (worse on every headline column and at 10k/20k/30k, so no "faster, not better"); budget sanity passes (shuf@30k Ibrahim 5.39%); am2/tracking unscored, text order incomplete (surah-2-only set). round2.md "30 Nov: cur2 vs shuf".

New datasets fetched and gated (29-30 Nov): [datasets-new.md](datasets-new.md). 3,860 h / 181 GB downloaded in batches, A1 on every clip: 1,819 h cleared for training (zaib 1,042 h incl. 34 new readers 624 h; everyayah.com 622 h, slow styles 85 h; muaalem 155 h, 2 new voices 60 h), 132 h held for a listen; tlog 307 h test/benchmark only, new amateur test set tlog test3 (4,648 clips, 9.85 h, clip-unseen, A1 PER 38.4); QUD v1 + qdat_bench eval only. Draft arms Z-new / Z-more / E-style / M-new, not applied; zaib licence conflict and X6 Noreen (al-Duri) need the user.
