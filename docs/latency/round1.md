# Round 1 after E0: status notes

One note per step. Model names as in docs/MODELS.md (gb:c8 = A1, gb/fsync+kd:r1 = X7R1). Tuning is on dev data only:
data/dev2 (surahs 36 and 56) and the amateur dev shards 50 and 68, never the scoreboard sets (onset, long, amateur,
jumps). The scoreboard is measured once per step. S = the session scratchpad, `S/r1s1` this step's files.

**What the dev data really is** (found in review, see "Review fixes" at the end):
- Only the amateur dev shards (tlogdev 50/68) are held out from training. data/dev2's three reciters are in feats-zaib,
  the training data of every scored arm (X6/X7 locally, a1/a2 via the Kaggle prep): Adel Kalbani 0.63 h, Bandar Baleela
  0.82 h, Idris Abkar 0.77 h, including some clips cut from the dev2 recordings themselves (Adel 6, Idris 4, Bandar 4
  ayahs of surahs 36/56). Pro dev numbers are on seen reciters and partly seen audio.
- Bandar Baleela's dev2 truth is empty: every word stamp is [0, 80] ms. His two files (29.2 min) cannot be scored.
- Idris Abkar 036 is lost from the cold start in every arm and is left out where noted.
- So the usable pro dev data is Adel 036, Adel 056 and Idris 056, about 31 min, not three reciters. Since the review
  fixes, `dev-long` and `dev-onset` skip files whose stamps do not reach half their audio (`latency_truth::dev_files`).

## Step 1: hypothesis coverage (hyp.rs), 27-28 Nov

**Why the truth was missing from H.** These are the 23 X7R1 episodes (lead on) whose H at −0.5 s missed the truth
(E0 TSVs, `S/e0f/full/cause/`). Bare mode and A1 show the same pattern.

| where | n | what H lacked |
|---|---|---|
| pro long, file opening | 11 | The tracker follows the basmala into al-Fatiha 1:2 while the reciter opens the file's surah. Once Locked, no member offers a surah opening. `jumps()` adds landings only at an onset or while Searching, and spreads 0.3 over 112 openings, so they never make the top 4. |
| pro long, 73:20 | 3 | The truth is 2-3 words behind the top (run-ahead; BackWord stops at w−1), or the repeated وَآخَرُونَ 8 words away (Mode needs > 30 positions and alpha > 1e-4). |
| amateur, "other" | 9 | A wrong lock 3-5 ayahs behind the reader (9:83 vs 9:87/88, 20:63 vs 20:66/67, 40:10 vs 40:14/15). NextAyah/SkipAyah stop at v+2. |

The amateur "adjacent ayah behind" and "≤ 2 s after a jump" episodes were already covered at −0.5 s (100%). Their
gap is choice, not coverage.

**Change.** `qv-track/src/hyp/more.rs` adds switchable members to H. Each switch is off by default. New members come
after every existing one, rarest first, inside the existing caps (24 Locked, 40 open). The members:

| switch | member (Kind) | rule |
|---|---|---|
| `QV_X_HYP_BASMALA=n` | Opening | Fires while the top is in the isti'adha or al-Fatiha (where the basmala is chained). Adds the next surah after a finished one, then the page's starts, then the n surah openings holding the most alpha over their first `QV_X_HYP_BSPAN` positions (default 24). Each opening is anchored where its mass is. |
| `QV_X_HYP_ECHO=n` | Echo | Up to 4 places within n words whose last 6 required units are the top's. |
| `QV_X_HYP_FWD=n` | SkipAyah | Ayah starts v+3..v+n. |
| `QV_X_HYP_BACKW=n` | BackWord | Word starts w−2..w−n. |
| `QV_X_HYP_AYAHS=n` | Massed | The n mushaf ayahs within `QV_X_HYP_ARANGE` ayahs (0: anywhere) holding the most alpha over their first 24 positions. |

`Tracker::hypotheses_with(&Opts, ..)` builds H with given switches, and `hypotheses` uses the env's.
- Harness: `bench-latency --cause --hyp SPEC` (repeatable; SPEC e.g. `fwd6+basmala16+echo40+ayahs4`) covers each
  variant at the same frames of the same replay. It prints one table per variant, and with `--dump` writes one TSV per
  variant.
- `QV_CAUSE_H=1` adds H's members at −0.5 s to the TSVs.
- New sets `dev-long` (data/dev2) and `dev-amateur` (the dev shards, 3 draws, 147 readings), for `nn-post` and
  `--cause`.
- The base table's mean-|H| line now also prints the max.

**Bit identity.** With every switch off, the final binary (md5 68ea8d61) matches the binary built before the change
(18cd0df5) on a smoke matrix: arms A1 and X7R1, `--oracle set,land --cover`, modes on/bare, 4 items. All 21432 leaves
are equal (`S/r1s1/smoke2.log`). The base H of the full run below reproduces E0's TSV byte for byte.

With the chosen switches on, only the `hyp.*` columns and the O-set arm change. O-set changes because it lands only
when the truth is in H. Every other arm and column stays identical.

**Dev tuning** (X7R1 on, `--cause` with `--verify whole` and `none`, `S/r1s1/dev{2,3,4,5}-*`). Idris Abkar 036 is left
out of every dev number: X7R1 is lost there from the cold start (208 episodes far away, with H empty or unrelated).
Bandar Baleela's "0 episodes" is not a result: his stamps are empty, so dev long is Adel 036/056 and Idris 056 only.

| variant | dev long cover@−0.5 | dev amateur cover@−0.5 (verify none, 342 ep.) | mean / max \|H\| @−0.5 |
|---|---|---|---|
| base | 83.3 | 62.3 | 11.8 / 23 |
| basmala8 / 16 / 40 | 88.9 / 94.4 / 94.4 | = | +0.1 / +0.2 / +0.5 |
| bspan 4 / 12 / 24 / 48 (basmala8) | 86.1 / 88.9 / 88.9 / 88.9 | = | |
| fwd3 / 4 / 5 / 6 / 8 | = | 67.0 / 67.0 / 67.3 / 74.3 / 75.7 | +0.8 / +1.7 / +2.5 / +3.4 / +5.0 |
| echo10 / 20 / 40 | = | 62.3 / 63.0 / 63.3 | +0.1 |
| ayahs4 / 8 (anywhere); ayahs4 within 10 / 30 | = (ayahs8 88.9) | 66.7 / 69.7; 64.3 / 64.3 | +1.9 / +4.6 |
| backw2 / 3 / 4 | = (no dev case) | = | +0.6 / +1.2 / +1.8 |
| **fwd6+basmala16+echo40+ayahs4** | **94.4** | **78.0** | **17.4 / 36** |

- With `--verify whole`, dev amateur is already 100% covered (23 episodes), so the chosen set moves dev overall from
  89.8 to 96.6% (59 episodes).
- The amateur misses left under `--verify none` are cold wrong locks in another surah or 28-35 ayahs away. They are a
  case for "lost", not for H.
- Two tuning findings:
  - Ordering matters: with the openings after the fwd members, the Locked cap of 24 cut them, and dev long fell from
    94.4 to 88.9.
  - ayahs8 buys only +1.7 points over ayahs4 for +2.4 |H|.
- backw has no dev evidence, so it stays off.

**Chosen:** `QV_X_HYP_FWD=6 QV_X_HYP_BASMALA=16 QV_X_HYP_ECHO=40 QV_X_HYP_AYAHS=4` (bspan 24, arange 0, backw off).

**Scoreboard, once** (`S/r1s1/full.sh` and `full.txt`, TSVs in `S/r1s1/full/`; long 33 files plus 17 verified
amateur readings, verify whole). Columns: cover@0 / cover@−0.5 s in %, and mean |H| at −0.5 s.

| arm, mode | base long | base amateur | base all | base \|H\| | chosen long | chosen amateur | chosen all | chosen \|H\| (max) |
|---|---|---|---|---|---|---|---|---|
| X7R1 on (103 episodes) | 78.9 / 81.6 | 63.0 / 65.4 | 74.8 / 77.5 | 12.7 | 93.4 / 89.5 | 100 / 100 | **95.1 / 92.2** | 20.2 (36) |
| X7R1 bare (106) | 76.3 / 80.3 | 60.0 / 62.1 | 71.7 / 75.2 | 12.6 | 93.4 / 89.5 | 100 / 100 | 95.3 / 92.4 | 20.2 (36) |
| A1 on (79) | 77.8 / 84.1 | 62.5 / 73.3 | 74.7 / 82.1 | 13.0 | 93.7 / 88.9 | 100 / 100 | 94.9 / 91.0 | 20.5 (35) |

- Target met: cover@−0.5 s ≥ 90% overall (X7R1 on 92.2%, bare 92.4%, A1 91.0%). |H| grows by about 7.5 on average and
  stays inside the caps.
- **Not an independent measurement.** The switch families and their ranges (Opening, Echo, FWD from v+3, BackWord
  from w−2, Massed) were designed from this same scoreboard miss list (the 23 E0 episodes above); only the n-values were
  tuned on dev. The scoreboard gain 77.5 → 92.2 is therefore optimistic. The dev gains (long 83.3 → 94.4 on 3 seen-reciter
  files; amateur 62.3 → 78.0 under verify none, held-out shards) are the fairer estimate.
- Per switch, X7R1 on, all sets, cover@−0.5 s: basmala16 82.4, fwd6 86.3, ayahs4 80.4, echo40 78.4, base 77.5. The
  chosen set plus backw3 reaches 94.1; this is for information only, because no dev case backs it.
- What is still missing for X7R1 on (8 episodes):
  - 6 file openings. At −0.5 s the reader is still in the pause after the basmala, and no opening has evidence yet;
    only 12 openings fit under the cap, ranked arbitrarily. All 6 are covered at the episode start ("other" cover@0
    92.9%).
  - 2 run-ahead episodes in 73:20 (the top 2-3 words past the truth), which backw3 would cover.

**Open issues.**
- An opening during the pause after the basmala cannot be in H without evidence, unless the page or the last surah
  read is known (`basmala_targets` already uses both) or all 112 openings are allowed.
- backw needs a dev set with run-ahead episodes.
- The dev amateur gain rests on few reading groups (56:65-68 in 3 draws carries most of fwd6's step over fwd5).
- O-set and λ_max must be re-run on the matrix with the chosen switches (the main session's matrix).

## Step 2: N1a, the tracker-matched filter loss as a replay proxy, 28 Nov

**What it is.** `bench-latency --filter` (new files `qv/src/latency_filter{,_ctc,_events,_report,_run,_stats}.rs`, and
`qv-track/src/filter.rs` with `Tracker::weights()`). For each `--post-arm` and each long or amateur item, it replays the
tracker as the matrix does. It records every frame's flow weights (q, w_stay, advance, jump mass lt) and runs a
normalised forward over a closed graph.
- The graph holds the item's ayahs and 3 ayahs either side, the twin ayah (and the next) of every look-alike
  continuation leaving them, the isti'adha, the basmala and al-Fatiha 1:1-1:3, as whole ayahs.
- The arithmetic is `step::dense`'s exactly. Jumps land as `jumps()` lands them (back/forward/surah shares, restricted
  to the graph).
- An abstain sink stays on the blank plus a share `x` of the phones, and lands on that share; it takes `sigma` of each
  jump.
- Loss per frame: −ln(M_true + γ·(M_sink + M_formula)) + c·max(0, M_far − m0). M_true = the words latency_prec does not
  score wrong; far = more than 5 words off.
- An event is a stamped word start (re-timed by the reciter's bias; it is an onset when it follows a pause), an amateur
  clip onset, or a reading's cold start. Its loss is the mean over frames out in [t, t + win).
- The control is plain CTC loss on the same event: the word (amateur: the whole ayah) with optional units skippable.
- The outcome is what the tracker showed in [t, t + 2 s): whether a wrong-place episode began there (the label), and
  the cost 3 × wrong s + unlocked s.
- `--cal ARM@K:D` adds a variant of an arm: the posteriors tempered by K, then the blank offset D (calib::offset).
- `nominal=1` is an ablation: q 1, advance 1, only the onset jump, so the tracker's state does not enter through the
  weights.

All switches are off by default. With them off, the final binary (qv-n1a4) matches the binary before the change
(68ea8d61) on the step-1 smoke matrix: 21432 leaves, 0 differ. The replay reproduces the matrix's long and amateur
wrong/min for all 12 scored arms exactly (§7, §8).

**Dev tuning** (13 arms; their dev posteriors made on CPU with `nn-post --sets dev-long,dev-amateur`; data/dev2 49.5 min
scored + the dev amateur readings that hold their ayahs; 42679 events with CTC, 3516 positives; `S/r1s2/dev.sh`,
`dev.txt`). Pooled AUC is over arms × events; "within" is the stratified AUC inside each arm × item, computed from
the TSVs.

| setting | pooled AUC filter / CTC | within filter / CTC | per-event rho across arms (filter / CTC) | arm rho vs dev long wrong/min |
|---|---|---|---|---|
| x 0.05, sigma 0.05-0.3 | 0.766 / 0.453 | | 0.080-0.085 / 0.033 | −0.18 to −0.08 |
| x 0.2, sigma 0.05-0.3 | 0.770-0.771 | 0.638 / 0.527 | 0.108 | −0.07 to 0.18 |
| x 0.5, sigma 0.05-0.3 | 0.716-0.731 | 0.504 | 0.017-0.020 | −0.17 to 0.63 |
| gamma 0.1 / 0.5 | 0.768 / 0.773 | | 0.110 / 0.106 | |
| m0 0.1 / 0.6, c 0 | 0.764 / 0.770 / 0.771 | | 0.108-0.109 | |
| win 0.4 / **1.0** | 0.765 / **0.777** | 0.650 (0.804 without Idris Abkar 036) | 0.093 / **0.133** | 0.148 |
| nominal (win 0.6) | 0.763 | 0.603 | 0.063 | −0.29 |

- Held-out CTC loss against dev long wrong/min gives rho 0.385, and event CTC loss 0.236.
- Dev long wrong/min is dominated by Idris Abkar 036: 2387 of the 3516 positives, lost from the cold start. Without it,
  pooled AUC falls to 0.566 (CTC 0.363), which is why the within-item AUC was added.
- **Chosen:** x=0.2, sigma=0.13, gamma=0.3, c=3, m0=0.3, win=1 (best pooled AUC and per-event rho).

**Calibration control on dev** (dev-long only, a2R1 on a 4 × 5 grid, `dev-cal.sh`). On dev, a2R1 is *better* than X6R1
(long wrong/min 4.744 vs 5.511), so dev has no excess to recover. The grid point was chosen by the lowest dev long
wrong/min: K=1.25, D=+0.25 gives 2.362, with K=1.25, D=+0.5 at 2.786 and K=1, D=0 at 4.744. K < 1 hurts (4.8-11.3).

**Correction (review fixes).** That tally included Idris Abkar 036, the cold-lost file every other dev number leaves out,
and it alone decided the choice: in its new-episode events X6R1 has 216, a2R1 156, K1.25:D+0.25 70. Without it there
*is* an excess on dev, the chosen point is worse than X6R1, and K < 1 helps. Redone on the clean pro dev files (Adel
036/056, Idris 056; 30.6 min; `S/r1/devcal.sh`, `devcal-long.txt`, `devcal-am.txt`), long wrong/min:

| a2R1 K \ D | −0.5 | −0.25 | 0 | +0.25 | +0.5 |
|---|---|---|---|---|---|
| 0.6 | 6.695 | 3.527 | 1.404 | 0.588 | **0.392** |
| 0.8 | 5.291 | 3.168 | 1.829 | 0.849 | 0.490 |
| 1 | 4.082 | 2.939 | 1.992 | 1.110 | 0.588 |
| 1.25 | 3.331 | 2.841 | 1.992 | 1.208 | 0.947 |

- X6R1 1.176, a2R1 1.992: an excess of 0.816/min. The old choice K1.25:D+0.25 (1.208) recovers 96% but stays above X6R1.
- By the same rule the dev choice is **K0.6:D+0.5** (0.392), a corner of the grid. Dev amateur (held out, 21 scored
  readings): 1.564 against a2R1 2.607 and X6R1 1.434.
- The filter reports wrong time only. A corner that cuts wrong/min this far may do it by locking less, so unlocked time
  and latency have to come from the matrix.

**Arms.** The "13 arms" are the 12 post-arms (X6, X7, a1, a2 at R0-R2) plus gbR1, which is new and untrained; A1 is
not among them, unlike nn-frontier's "13 existing arms". gbR1 is an outlier (worst long wrong/min, highest held-out CTC)
and carries most of the arm-level rho: without it the scoreboard Spearman vs long wrong/min is filter 0.133, event CTC
−0.246, held-out CTC −0.695 (recomputed from `S/r1s2/full/filter-*-0.tsv`).

**Scoreboard, once** (`S/r1s2/full.sh`, `full.txt`, TSVs in `S/r1s2/full/`). The 13 arms cover long (33 files, 236.8 min)
and the 17 amateur readings that hold their ayahs under verify whole: 136643 events with CTC, 882 positives. Chosen
setting:

| measure | filter loss | CTC loss (event) | held-out CTC loss |
|---|---|---|---|
| per-event AUC, pooled (new episode in 2 s) | **0.911** | 0.550 | |
| — onsets / words / cold | 0.886 / 0.905 / 0.996 | 0.628 / 0.536 / 0.878 | |
| per-event AUC within arm × item | **0.898** | 0.504 | |
| filter − CTC, items resampled | pooled +0.361 [+0.288, +0.441]; within [+0.316, +0.526] | | |
| per-event rho across the 13 arms vs the 2 s cost (2934 events whose cost differs) | 0.034 | 0.068 | |
| filter − CTC, per-event rho | [−0.065, 0.000] | | |
| Spearman rho across the 13 arms vs long wrong/min | 0.317 | −0.392 | −0.364 |
| — vs amateur wrong/min | 0.173 | 0.271 | 0.285 |

- The nominal ablation keeps the AUC (pooled 0.897, within 0.884). The per-event discrimination comes from the filter
  arithmetic, not from the frozen tracker state in the weights. Its per-event rho is lower than CTC's:
  [−0.075, −0.011].
- x=0.5 (information only): AUC 0.909, within 0.861, arm rho −0.003. Dev's 0.63 for it does not hold.
- gbR1 (gb at frame-sync R=1, untrained), new: long wrong/min 0.384, amateur 2.92.

**Calibration only, scoreboard** (long wrong/min; X6R1 0.312, a2R1 0.350, so the excess is 0.038):

| variant | long wrong/min | share of a2R1's excess recovered | amateur wrong/min |
|---|---|---|---|
| **a2R1 K1.25 D+0.25 (dev-chosen)** | **0.308** | **111%** | 2.92 (a2R1 2.53) |
| a2R1 K1 D+0.25 | 0.308 | 111% | 3.22 |
| a2R1 K1.25 D0 | 0.359 | −22% | 3.12 |
| a2R1 K0.8 D0 | 0.355 | −11% | 3.02 |
| X6R1 K1.25 D+0.25 | 0.312 (=) | – | 2.53 |

Only the first row was chosen on dev (with the flawed tally above); the other rows are information only, so they do
not show that "the blank offset alone carries it". It is 52 episodes against 57 (X6R1) and 75 (a2R1), with no CI.
Amateur moves the wrong way by +0.39/min, on 17 readings.

**The clean-dev choice on the scoreboard, once** (`S/r1/calfull.sh`, `calfull.txt`): a2R1 K0.6:D+0.5 gives long 0.325
(55 episodes; it recovers 67% of the excess, X6R1 0.312, a2R1 0.350) and amateur 3.509 (a2R1 2.534, X6R1 2.729). So the
long gain holds as a point estimate, but amateur gets much worse, and there is still no CI and no cold-start number.

**Verdict: N1 fails its kill rule, on the per-event rho clause** (below; not better than CTC, CI [−0.065, 0.000]).
- *Calibration clause: unresolved.* The first dev choice was made on a tally that Idris Abkar 036 decided. The clean-dev
  choice (K0.6:D+0.5) recovers 67% of a2R1's long excess on the scoreboard as a point estimate, with no CI, while
  amateur wrong/min rises from 2.53 to 3.51. a2's §8 cold-start deficit (3057 vs 2378 ms) was never measured. Open
  question 3 is therefore not answered: calibration is a candidate, not a finding.
- *AUC/rho clause: split.*
  - Per event, the filter loss finds the events that go wrong far better than CTC loss does (AUC 0.90-0.91 vs
    0.50-0.55, CI excluding 0).
  - It does **not** rank arms per event: rho 0.03 vs CTC 0.07, far from open question 4's 0.9. Across the 13 arms it
    ranks long wrong/min only weakly (0.32; held-out CTC −0.36).
  - So as a training signal it is no better than CTC at telling a better model from a worse one, which is what a loss
    must do.
- Do not build N1b/N1c. Calibration as a weight edit (a temper/blank-offset baked into the head, `/b` naming) is worth
  one matrix arm scored with a paired CI against X7R1 and a2R1, reading wrong/min, unlocked % and cold start together;
  the matrix cannot run it yet (`--cal` exists only in `--filter`).

**Open issues.**
- The calibration gain has no paired CI. Its clean pro dev set is 3 files of seen reciters (see top), and the choice
  sits on the grid's corner.
- The 2 s outcome cost is coarse: most events cost 0 in every arm. The per-event rho rests on 2934 events.
- `latency_filter.rs` is 256 lines. latency.rs gained the 4 `--filter` flags (338 lines).

## Step 3: N3, belief-gated lookahead (replay only), 28 Nov

**What it is.** A matrix arm that switches frame by frame between the R=0 and R=1 rows of the same weights
(`qv/src/latency_gate.rs`, tests in `latency_gate_tests.rs`). Spelling:
`--post-arm NAME=DIR_R0|DIR_R1:0|1:STEP_MS:gate=TAU[,HYST[,QUIET[,l|lp]]]`.
- Frame f comes from the R=0 rows while the place shown after frame f − 1 is *sure*: its state is Locked (`lp`: or
  Paused) and its margin 2c − 1 ≥ TAU, where c = `Pointer::confidence` (the mass within 30 positions of the top). This is
  the top cluster's mass minus everything else, a lower bound on the top-2 margin. Otherwise the frame comes from R=1.
  Locked already needs c ≥ 0.6, so TAU ≤ 0.2 gates on the state alone.
- **Hysteresis:** a switch waits until the gate has wanted it for HYST frames in a row, and until both streams were blank
  (P(blank) > 0.5) over the last QUIET frames each has out by then: R=0 rows < f and R=1 rows ≤ f − 1. A CTC spike is
  then neither taken from both streams nor from neither. The unit test reads a spike stream with R=0 one frame late and
  takes every spike exactly once.
- **Release:** each row comes out by its own law (R=0: frame end + 45 ms, R=1: + 85 ms), and never before the frame
  before it. It starts on R=1, because nothing is sure before the first lock, so the cold start is R=1's by
  construction.
- `Src::Gated`: only the matrix runs it. `--cause`, `--filter` and `--oracle` refuse a gated arm. `--cover` works, and
  its second replay matches the scored one on 4/4 smoke items.
- `QV_GATE_STATS=1` prints a line per gated replay on stderr: frames, frames from R=0, switches, and onsets whose first
  0.4 s came mostly from R=0.
- New tuning set `dev-onset`: data/dev2's files as onset recordings, with energy onsets after ≥ 250 ms of silence on the
  nearest stamped word, as Abdal's are built. It reads the dev-long posteriors. It gives 258 dev pro onsets without
  Idris Abkar 036.

**Bit identity.** The smoke matrix of steps 1-2 (A1, X7R1, `--oracle set,land --cover`, on/bare, 4 items) gives
21432 leaves, 0 different, between the final binary `S/r1s3/qv-g3` (md5 fa42f31c) and the binary before this step
(`S/r1s2/qv-n1a4`, dcab306c). Also on the smoke items, a gated arm that is never sure (`gate=2`) equals X7R1 on every
metric except the cost columns, which take its own step ms.

**Dev tuning** (`S/r1s3/dev.sh`; sets dev-onset, dev-long, dev-amateur with Idris Abkar 036 left out, verify whole, lead
on; 5 long files (60 min), 258 onsets, 147 readings of which 21 are scored for precision; `tab.py`, `dev{2..5}.tab`).
Correction: 2 of the 5 files (29.2 of the 60 min) are Bandar Baleela's, whose stamps are empty. His tally covers about
1 s per file, so the wrong-locked term is Adel 036/056 and Idris 056 only (31 min), but his phase timeline does enter
the unlocked % term of J. The pro J values below include it.
- **Rule, fixed before the grid:** minimise J = Σ over X6, X7 and a1 of (3 × wrong-locked % + unlocked % of reading
  time), pro plus amateur. The wrong-locked % is wrong_s/min ÷ 60 × 100 and the unlocked % is the phase timeline's. The
  constraints are onset→Locked p50 ≤ R0's + 10 ms in every model, and the mean over the three models ≤ R1's.
- dev2's phase precision is not usable (pro read prec% ≈ 51 in every arm, A1 included), so J uses the tally's wrong
  seconds and only the timeline's unlocked %. The cause is Bandar Baleela's empty stamps (step 4).

| gate (TAU,HYST,QUIET,states) | J (3 models) | pro J / am J | on→L p50 X6/X7/a1 | on→L mean | pro wrong/min | am wrong/min | frames on R=0 pro / am |
|---|---|---|---|---|---|---|---|
| R0 | 150.34 | 29.62 / 120.73 | 170 / 180 / 170 | 417 | 1.109 | 2.57 | |
| R1 | **147.30** | 28.48 / 118.80 | 190 / 200 / 190 | 433 | 1.163 | 2.35 | |
| 0.2,3,1,l | 149.64 | 30.50 / 119.14 | 175 / 180 / 175 | 420 | 1.131 | 2.78 | 95 / 50 |
| 0.9,3,1,l | 148.62 | 30.16 / 118.46 | 175 / 180 / 180 | 419 | 1.175 | 2.70 | 91 / 34 |
| 0.98,3,1,l | 148.51 | 30.28 / 118.23 | 180 / 180 / 180 | 416 | 1.185 | 2.57 | 84 / 25 |
| 0.2,3,1,lp | 150.26 | 29.88 / 120.38 | 170 / 180 / 170 | 416 | 1.098 | 2.74 | 98 / 54 |
| 0.9,3,1,lp | 148.83 | 29.44 / 119.39 | 170 / 180 / 170 | 415 | 1.152 | 2.70 | 95 / 38 |
| 0.9,1,1,l / 0.9,4,1,l | 149.63 / 148.83 | | | 419 | 1.196 / 1.185 | | |
| 0.9,6,1,l / 0.9,8,1,l / 0.9,12,1,l | 147.40 / 148.63 / 149.18 | | 170 / 180 / 170 | 417-420 | 1.163-1.207 | 2.70-2.74 | 92 / 34 |
| 0.9,3,0,l / 0.9,6,0,l / 0.9,3,2,l | 147.71 / 147.73 / 149.26 | | | 419-420 | 1.196-1.218 | | |
| 0.98,6,1,l | 148.39 | | 170 / 185 / 170 | 416 | 1.207 | 2.48 | 85 / 25 |
| **0.9,6,1,lp (chosen)** | **147.36** | 29.27 / 118.08 | **170 / 180 / 170** | **415** | **1.163** | 2.70 | 95 / 38 |

Chosen arms on dev (`dev5.tab`):

| arm | on→L p50 / mean | del % | cold mean | pro wrong/min / far/min | am wrong/min | J pro / am | onsets read on R=0 |
|---|---|---|---|---|---|---|---|
| X6R0 / X6R1 / **X6G** | 170/412, 190/429, **170/412** | 29.8, 31.0, 29.8 | 2012, 1900, **1900** | 1.076/0.065, 1.174/0.163, 1.207/0.163 | 2.35, 1.43, 2.22 | 9.86/38.82, 9.47/36.41, 9.79/38.93 | 96.5% |
| X7R0 / X7R1 / **X7G** | 180/425, 200/422, **180/423** | 31.8, 29.8, 31.4 | 1972, 1884, **1884** | 1.076/0.065, 1.174/0.196, 1.207/0.196 | 2.74, 3.00, 2.74 | 10.02/40.30, 9.40/41.68, 9.91/37.84 | 97.3% |
| a1R0 / a1R1 / **a1G** | 170/414, 190/448, **170/411** | 29.8, 31.4, 30.2 | 2396, 2044, **2044** | 1.174/0.065, 1.142/0.065, 1.076/0.065 | 2.61, 2.61, 3.13 | 9.74/41.61, 9.61/40.71, 9.57/41.31 | 96.1% |

- **Chosen:** `gate=0.9,6,1,lp`, the lowest-J gate that meets the constraints. Its mean in X7 alone is +1 ms over
  X7R1's (423 vs 422).
- **Reading.**
  - The gate gets R=0's onset speed (p50 −20 ms against R1 in each model; mean −17 / +1 / −37 ms in X6 / X7 / a1),
    and R=1's cold start by construction (−88 to −352 ms against R0).
  - Its pooled J equals R1's within noise: 147.36 vs 147.30, with the whole grid spanning 147.4-150.3. By model it is
    better than both R0 and R1 in X7 (47.75 vs 50.32/51.08). In X6 it equals R0 (48.72 vs 48.68; R1 45.89). In a1 it
    lies between them (50.89; R0 51.34, R1 50.33).
  - The open question in nn-frontier N3 is answered on dev: post-pause onsets are still read Locked/confident.
    96-97% of dev pro onsets take their first 0.4 s from R=0.
  - "l" (Paused counts as unsure) reads the pause on R=1 and costs relock p90 +9 ms with HYST 3 (189 vs 180).
- **Caveats.**
  - Settings barely matter. Every gate lies between R0 and R1 on J, and most of the J spread is the amateur term on 21
    scored readings.
  - Dev pro wrong/min is dominated by dev2's harder reciters (1.1/min vs 0.3 on the scoreboard).
  - Dev amateur onset latency is uninformative: p50 is 2000 in every arm, because most dev clips do not open with their
    ayah.

**Scoreboard: not run here.** The matrix belongs to the main session; the arms to add are below. Smoke check on the 4
smoke items with the scoreboard posteriors: X7G, X6G and a1G run, `--cover` agrees, and X7G's pro on→L p50 is
195 vs X7R1's 230.

**Resume check after the 05:05 crash (28 Nov, 06:2x).** No source changed after the last build (newest .rs 04:18, binary
04:20); `target/release/qv` is md5 fa42f31c = `S/r1s3/qv-g3`, and cargo finds it fresh. `cargo test --release -p qv
latency_` 53 passed, `-p qv-track` 84 passed (2 ignored), clippy clean in qv and qv-track, and the bit-identity
comparison still gives 21432 leaves, 0 different.

Since the review fixes, gated arms are left out of the common onsets as oracles and PD arms are, so adding X6G/X7G/a1G
no longer moves the other arms' `.common` columns.

**For the matrix** (step ms = R1's step × 1.33 for two warm tails: 0.854 × 1.33 = 1.136; P = the matrix's own post dir,
`S/fix/post`, holding XkR0/XkR1):
`--post-arm "X6G=$P/X6R0|$P/X6R1:0|1:1.136:gate=0.9,6,1,lp" --post-arm "X7G=$P/X7R0|$P/X7R1:0|1:1.136:gate=0.9,6,1,lp"
--post-arm "a1G=$P/a1R0|$P/a1R1:0|1:1.136:gate=0.9,6,1,lp"`.

**Open issues.**
- Deploy cost: two warm tails, about +33% per frame. nn-frontier says to deploy only after BF16, and on-demand refill
  would spike p99 at the lock.
- The gate reads the Pointer of the frame before. A stricter "previous release" (the place as of the last block sent)
  is the same thing at frame-by-frame release; it would differ only under chunked release.
- `latency_matrix.rs` is 261 lines (it was 256).

## Step 4: M1, prompted decisions on X7R1 (zero training), 28 Nov

**Resume.** The interrupted attempt left nothing in `crates/` (no `.rs` newer than step 3's 04:18) and no scratch dir,
so this step was built from scratch on top of step 3's tree. All files are in `S/r1s4`.

**What it is.** New tracker module `qv-track/src/hyp/pd.rs`, with `pd_opts.rs` (switches), `pd_tracker.rs`
(Tracker hooks and outputs) and `pd_tests.rs`. Four uses, each off by default, read H's windows scored by S1:
- **Sessions.**
  - An *open* session starts at the first frame with a phone (P > 0.3) while Searching or with an onset pending. It
    uses H as built from the state before that frame and S1 with a free start. Filler frames before the reader enters
    cost PEN each where a phone is the strongest class (`Score::waiting`).
  - *Follow* sessions start every EVERY sounding frames from the place then shown (H, or before any lock the top and
    the filter's modes). Each scores FRAMES frames. The reader must be in the window at its first frame, entering past
    up to SKIP required units (`Score::held`). There is no free start: with it, any window ahead of the reader waits
    on filler, which is the per-frame max, and beats the true one. Windows are LEN positions long.
  - "Runner-up" and "alternative" are members whose end place is more than a word from the best's (or the top's), so
    the two start forms of one ayah do not compete.
- **Landing (`QV_X_HYP_LAND=MU,MARGIN,FILL,MIN,PEN[,cold]`).** At the first frame (≥ MIN into an open session)
  where the best total beats the runner-up by MARGIN nats and its per-frame score over filler is ≥ FILL, MU of the
  normalised mass moves onto H by softmax(total), at each member's anchor + offset. `cold` also opens sessions before
  the first lock. One landing per session.
- **Lock veto (`QV_X_HYP_VETO=TAU,K`).** Locked is shown Tentative while the best alternative beat the top's window
  by TAU nats in the last K follow decisions in a row.
- **Lost (`QV_X_HYP_LOST=TAU`).** When the last follow session's best per-frame score over filler is < TAU, the
  tracker is lost: `Tracker::lost()` is true, Locked is shown Tentative, and the harness counts the time as abstain.
  The listener protocol is unchanged (State has no new variant).
- **Null escape (`QV_X_HYP_ESCAPE=THETA`).** A follow decision whose best per-frame score is < −THETA, outside
  Searching, gives 10 frames of jump mass ≥ 0.05.
- `QV_X_HYP_SESS=EVERY,FRAMES,SKIP,LEN` (default 5,25,3,24), and `QV_X_HYP_DRY=1` decides without acting.
- **Harness.** `bench-latency --matrix --pd NAME=SPEC[/BASE]` (new `qv/src/latency_pd.rs` + tests): arm NAME replays
  BASE's posteriors (a `--post-arm` or A1) with SPEC set on its tracker only. SPEC spells the switches as
  `land@..+veto@..+lost@..+escape@..+sess@..[+dry]`.
  - It counts landings, vetoes, right places vetoed and escapes in the existing `hyp.*` columns. A new last metric,
    `hyp.lost%`, gives the share of audio where lost held a Locked place at Tentative (since the review fixes; before,
    it counted every frame with the lost flag set, including pauses, Searching and the file's tail, which overstated
    it). The abstain time itself is in `phase.*.read.unlocked%` and was always counted right.
  - Phase, jump, lost% and precision-when-locked come out as for every arm. PD arms are left out of the common
    onsets, so adding them changes no other arm's columns.
  - `QV_PD_TRACE=1` writes every decision with the truth's verdict to stderr (`pd` lines).
- **Cost.** Follow sessions add about 1.0 ms/s of tracker time on dev (9.15 → 10.1-10.3); landing alone adds none.

**Bit identity.** The final binary `S/r1s4/qv-pd2` (md5 eaba240f) against step 3's `S/r1s3/qv-g3` (fa42f31c), on the
smoke matrix of steps 1-3: 21432 leaves, 0 different, plus 28 new `hyp.lost%` leaves. The PD arms of `qv-pd2` equal
those of the binary the tuning ran on (`smokepd`, 23081 leaves, 0 different).

**Dev tuning** (`S/r1s4/dev.sh`, arms in `*.arms`, tables in `*.tab`).
- Sets: dev-onset, dev-long and dev-amateur, lead on, verify whole, with step 1's H switches on (fwd6, basmala16,
  echo40, ayahs4). Idris Abkar 036 and Bandar Baleela are left out.
- **Bandar Baleela was dropped:** his dev2 stamps are empty (every word [0, 80] ms), so every Locked decision after
  80 ms scores wrong (99% in every arm). This is why step 3 saw "pro read prec ≈ 51". Without him, dev pro prec is
  97.5-98.6%. The pro dev items left (Adel 036/056, Idris 056) are seen reciters with some trained-on ayahs (see top).
- Rule as step 3: minimise J = 3 × wrong-locked % + unlocked %, pro + amateur, on X7R1.

1. **Dry trace** (`trace1`, decisions only). The scores separate right from wrong locks poorly.
   - Amateur: the lost score < −0.2 holds 11.5% of the wrong Locked decisions and 10.2% of the right ones.
   - A veto at TAU 1 hits 61% of the wrong decisions and 39% of the right ones (base wrong share 32%).
   - Pro has 60 wrong Locked decisions in 4426, and every lost threshold mostly removes right locks.
   - Landing: in 635 onset sessions the filter was already right wherever S1 had a clear winner (0-2 fixes vs 1-25
     harms, depending on the gate).
2. **Matrix grids** (X7R1 base: J 50.55, pro 8.88, amateur 41.68; pro wrong/min 1.176, far/min 0.196, cold mean
   1800 ms):

| arm | J (pro / am) | pro wrong/min / far/min | am wrong/min | cold mean | unlocked pro / am | note |
|---|---|---|---|---|---|---|
| lost −0.15 / −0.25 / −0.4 / −0.6 / **−0.8** | 62.28 / 55.56 / 52.22 / 51.26 / **50.65** | 1.372-1.176 | 3.26-3.00 | | 11.8-4.4 / 24.4-16.7 | every lost setting costs J |
| veto 2,2 / 4,2 / 6,1 / 8,1 / 3,4 / **6,3** | 59.85 / 53.59 / 55.43 / 53.25 / 50.95 / **50.65** | 1.078-1.274 | 3.00-3.52 | | | veto.wrong% 67-86 |
| land MU,MARGIN,FILL,MIN,PEN: 0.5,6,·,20,1 / +cold | 50.55 / 50.53 | 1.176 / 1.143 | 3.00 | 1800 / 1800 | | rarely fires |
| land 0.5,3,·,8,1,cold | 49.33 (8.75 / 40.58) | 1.078 / 0.131 | 2.87 | 1653 | 4.5 / 17.6 | |
| land 0.5,2,·,6 / 0.5,3,·,5 / 0.3,3,·,8 / pen 0.5 / no cold | 52.73 / 49.74 / 49.42 / 52.44 / 49.32 | | 3.52 / 3.00 / 3.13 / 3.39 / 2.74 | 1587-1800 | | |
| **land 0.5,3,−0.15,8,1,cold** | **49.28 (8.75 / 40.53)** | **1.078 / 0.131** | **2.87** | **1653** | 4.5 / 17.6 | chosen |
| escape 0.6 / 0.4 / **0.3** / 0.2 | 50.55 / 50.47 / **50.41** / 50.87 | 1.176 / 0.196 | 3.00 / 3.00 / 3.13 / 3.26 | | | |
| PD-all on X7R1 (land 0.5,3,−9,8,1,cold + the rest chosen) | 49.42 (8.94 / 40.48) | 1.110 / 0.131 | 2.87 | 1653 | 4.8 / 17.5 | |
| PD-all on X6R0 (base 48.18) | 49.92 | 1.078 / 0.131 | 2.61 (2.35) | 2693 (1933) | | worse |
| PD-all on A1 (base 54.83) | 54.96 | 1.470 / 0.131 | 2.22 | 1613 | | |
| land only on X6R0 / A1 | 47.66 / 54.52 | 1.078 / 1.470 | 2.35 / 2.22 | 2693 / 1613 | | X6R0 cold +760 ms |

- Follow sessions use `sess@5,15,3,24`. In the dry trace, 15 frames separated a little better on amateur than 25.
- Onset latency (dev-onset on→L p50/p90) is unchanged by every switch (200/1140 for X7R1). The veto adds about
  +20 ms at p90.

**Chosen on dev**:
- PD-land `land@0.5,3,-0.15,8,1,cold`;
- PD-escape `escape@0.3`;
- PD-veto `veto@6,3` and PD-lost `lost@-0.8`. Both are the least harmful settings; no setting of either gains on
  dev;
- all with `sess@5,15,3,24`. PD-all combines the four.

**Reading.**
- Landing is the only lever with a dev gain: J −1.3, pro wrong/min −8%, far/min −33%, cold mean −147 ms, amateur
  wrong/min −4%. It comes from the cold landing and from onsets where the filter wavers, not from fixing wrong locks.
  On X6R0 the cold landing costs +760 ms cold mean, so it does not carry over unchanged.
- Zero-training S1 cannot tell a wrong lock from a right one well enough for the veto or lost to pay at 3:1.
- E0's amateur reading holds: the amateur errors need better evidence, not better choices among the same
  posteriors. That is M2's head, or N2.
- M1's kill rule (< 25% of O-set's gain on the failing check) is for the scoreboard matrix to decide. On dev the
  wrong/min gain comes from landing alone.

**For the matrix** (binary `S/r1s4/qv-pd2` or later; with step 1's H env; X7R1/X6R0 are the matrix's post-arm names;
the lines are in `S/r1s4/pdarms.txt`):
`--pd "PD-land=land@0.5,3,-0.15,8,1,cold/X7R1" --pd "PD-veto=veto@6,3+sess@5,15,3,24/X7R1"
--pd "PD-lost=lost@-0.8+sess@5,15,3,24/X7R1" --pd "PD-escape=escape@0.3+sess@5,15,3,24/X7R1"
--pd "PD-all=land@0.5,3,-0.15,8,1,cold+veto@6,3+lost@-0.8+escape@0.3+sess@5,15,3,24/X7R1"`, and the same PD-all
spec with `/X6R0` (PD-all-X6R0) and `/A1` (PD-all-A1).
- Smoke (4 items + jump readings, `S/r1s4/smokepd.*`): every arm runs, and the phase, jump, `hyp.lost%`, veto,
  landed and escape columns come out.

**Open issues.**
- The dev evidence is thin: 3 pro files (60 wrong Locked decisions) of seen reciters and 21 scored amateur readings.
  Bandar Baleela's dev2 stamps are missing, not wrong; they need making (e.g. a forced alignment) before he can count.
- The lost outcome exists but is not useful with S1. A trained garbage/none logit (M2) is the way to make it pay.
- The veto and escape costs, and the cost of an incremental (not re-scored) S1 for deploy, are measured in replay
  only.
- Files: `hyp/s1.rs` 261 lines, `latency_matrix.rs` 264, `latency.rs` 343.

## Review fixes and the final binary, 28 Nov

Files in `S/r1`. Final binary `S/r1/qv-r1` (md5 1e38c697), built with `cargo build --release -p qv`.

**Code.**
- `hyp.lost%` counted every frame with the lost flag set. The flag stays on through pauses, Searching and the file's
  tail until the next follow session, so the column overstated the abstain time lost causes. Now `Events::lost` is set
  only when `cap` holds a Locked place at Tentative for being lost (`qv-track/src/hyp/pd.rs`), and the harness counts
  those frames (`latency_pd.rs`). Smoke on the 6 PD-smoke items: PD-lost 0.224 → 0.155%, PD-all 0.192 → 0.123%,
  PD-all-X6R0 0.133 → 0.107%, PD-all-A1 0.192 → 0.096%. No other leaf moves (23081 compared, 27 differ, all
  `hyp.lost%`). A test checks the count never exceeds the frames shown Tentative.
- Gated arms (N3) are now left out of the common onsets as oracles and PD arms are (`latency_matrix.rs`). Adding
  X6G/X7G to a smoke matrix (A1, X6R0/1, X7R0/1; 6 items) leaves every other arm's leaves identical; on these items the
  old binary did too, so the scoreboard change is not shown, only prevented.
- `dev-long` and `dev-onset` skip data/dev2 files whose stamps do not reach half their audio, i.e. Bandar Baleela's
  (`latency_truth::dev_files`, with a test). Scoreboard sets are untouched.
- Not changed: `nn_data.rs` still trains on the dev2 reciters. Adding them to the bench-reciter exclusions would change
  future models' training data against X6/X7/a1/a2, so it is left to a deliberate decision.

**Docs.** Corrected above: the dev data caveat (top), step 1's scoreboard-designed families, step 2's calibration choice,
verdict and arm list, step 3's dev-long minutes, step 4's Bandar explanation and `hyp.lost%`.

**Checks.**
- `cargo test --release -p qv-track` 90 passed (2 ignored); `-p qv latency_` 56 passed; clippy clean in qv and qv-track.
- Bit identity, the step-1..4 smoke matrix (A1, X7R1, `--oracle set,land --cover`, on/bare, 4 items): `qv-r1` against
  step 4's `qv-pd2`, 21544 leaves, 0 differ (`S/r1/smoke-r1g.json`).
- The full matrix command below, on 4 items (one long, one amateur reading, two jump readings): all 28 arms run in both
  modes (`S/r1/msmoke*.txt`). H4 has no `--cover` replay by design (the hybrid takes no hook).

**The round-1 matrix** (`S/r1/matrix.sh`, extra args appended; P = `S/fix/post`):

```
env QV_X_HYP_FWD=6 QV_X_HYP_BASMALA=16 QV_X_HYP_ECHO=40 QV_X_HYP_AYAHS=4 RAYON_NUM_THREADS=2 nice $S/r1/qv-r1 bench-latency \
  --run runs/kaggle-g/runs/g-b/avg --matrix --sets onset,long,amateur,jumps --amateur 40 --verify whole --jobs 2 \
  --modes on,bare --arms A1,A2,S4R3,H4 $(cat $S/fix/post-arms-12.txt) \
  --post-arm "X6G=$P/X6R0|$P/X6R1:0|1:1.136:gate=0.9,6,1,lp" --post-arm "X7G=$P/X7R0|$P/X7R1:0|1:1.136:gate=0.9,6,1,lp" \
  --post-arm "a1G=$P/a1R0|$P/a1R1:0|1:1.136:gate=0.9,6,1,lp" \
  --pd "PD-land=land@0.5,3,-0.15,8,1,cold/X7R1" --pd "PD-veto=veto@6,3+sess@5,15,3,24/X7R1" \
  --pd "PD-lost=lost@-0.8+sess@5,15,3,24/X7R1" --pd "PD-escape=escape@0.3+sess@5,15,3,24/X7R1" \
  --pd "PD-all=land@0.5,3,-0.15,8,1,cold+veto@6,3+lost@-0.8+escape@0.3+sess@5,15,3,24/X7R1" \
  --pd "PD-all-X6R0=land@0.5,3,-0.15,8,1,cold+veto@6,3+lost@-0.8+escape@0.3+sess@5,15,3,24/X6R0" \
  --pd "PD-all-A1=land@0.5,3,-0.15,8,1,cold+veto@6,3+lost@-0.8+escape@0.3+sess@5,15,3,24/A1" \
  --oracle land/X7R1,land+veto+escape/X7R1 --pair X7R1 --cover --out $S/r1/matrix.json
```

Jumps posteriors: every arm in it has them (the 12 `S/fix/post` dirs hold all 56 jump readings; A1, A2, S4R3 and H4 run
live; G, PD and O arms read those dirs). Dirs without jumps, not in this matrix: `S/x6/post/gb-r1` (gbR1),
`S/x6/post/avg-r1`, `S/x7/post/avg-r1`, `S/gpu/train/score/a2/post-r1` and the dev dirs.

## Scoreboard verdict, 28 Nov

Run once: `S/r1/matrix.sh --out S/r1/full/matrix.json` (08:40-12:22, 200 items, 28 arms, modes on/bare, exit 0).
Table: `S/r1/full/summary.txt` (from `S/r1sum.py`). Lead on; paired 95% bootstrap CIs; * = CI excludes 0.
Jump CIs rest on 28 plans and amateur on 17 verified readings, so the evalx sets are needed before small gaps mean anything.

| arm | pro wrong/min | onset→L p50 | cold p50 | am wrong/min | am prec | am cost3 | jump follow / wrong-first |
|---|---|---|---|---|---|---|---|
| A1 (gb:c8) | 0.266 | 330 | 1770 | 1.56 | 90.9 | 35.1 | 75.0 / 58.3 |
| X7R1 | 0.321 | 200 | 1820 | 2.63 | 88.8 | 40.9 | 81.2 / 72.9 |
| X7G (N3) | 0.329 | 180 | 1820 | 3.22 | 88.2 | 43.3 | 81.2 / 68.8 |
| a1G (N3) | 0.300 | 170 | 1930 | 2.34 | 88.5 | 41.8 | 79.2 / 72.9 |
| PD-land (M1) | 0.334 | 200 | 1790 | 2.73 | 88.5 | 41.7 | 83.3 / 75.0 |
| PD-all (M1) | 0.346 | 200 | 1790 | 2.83 | 88.7 | 41.3 | 83.3 / 75.0 |
| PD-all-A1 (M1) | 0.283 | 330 | 1750 | 1.66 | 91.2 | 34.3 | 72.9 / 58.3 |
| O-land/X7R1 (oracle) | 0.253 | 200 | 1820 | 2.83 | 88.6 | 39.7 | 87.5 / 41.7 |
| O-land+veto+escape/X7R1 (oracle) | 0.236 | 200 | 1820 | 1.36 | 97.6 | 22.9 | 85.4 / 33.3 |

- **Step 1 (coverage):** H now covers the truth in 88.9-92.9% of long wrong episodes for every arm. It changes no scored arm by
  design; its value shows up in the oracles below.
- **N3 (gate):** onset→Locked −20 ms vs X7R1 (X7G, CI excludes 0) and −40 ms for X6G, cold start unchanged. But amateur gets
  worse: X7G +0.58 wrong/min [+0.18, +1.09]*, precision −0.58*. a1G has no significant amateur cost (−0.29 [−1.01, +0.34]).
  Verdict: a latency trade like R=0, not a free win. Kept as an option for fast mode; not a champion.
- **M1 (prompted decisions):** every PD switch is within noise of its base. PD-lost and PD-escape barely fire; PD-land
  gains +2 pt jump follow but also +2 pt wrong-first. PD-all-A1 vs A1: pro wrong +0.02/min*, the rest are ties.
  **Kill rule fires:** the oracles show large headroom (O-land: jump wrong-first −31 pt [−50, −12.5]*; land+veto+escape:
  am precision +8.8 pt*, am wrong −1.27/min*, jump wrong-first −40 pt*), and the real switches capture ~0% of it. The
  decision scores cannot tell right from wrong locks (as the dev trace showed), so the missing piece is a signal, not
  a rule: model side (teacher hearing, M2 garbage/none logit, N2 onset head).
- **N1a:** fails (see step 2). The calibration point K0.6:D+0.5 recovers long's a2 excess but hurts amateur.
- **Champion unchanged:** gb:c8 (A1) is still best on pro wrong/min, amateur and jump wrong-first. Nothing is removed.
