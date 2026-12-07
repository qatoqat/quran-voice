# c0 on amateur2: the gap is the cross-user join (29 Nov 2026)

round2.md's 29 Nov aug subsection found the Round-2 control c0R1 (gb init, 3000 steps, the new recipe) far behind
the older models on dev amateur2: wrong/min +0.749 [+0.470, +1.015]* vs a1R1 (Round 1's control: same init and steps,
old recipe) and +0.971 [+0.748, +1.123]* vs A1, precision −4.9*, stable −6.4*, cont.ok 78.2 vs 90.9. Yet c0R1 has the
lowest bare jExcl on dev-jumps2 (13.8 vs 17-21) and the fastest on→L p50 (300 vs A1 430 ms). The untested guess: an
amateur2 reading joins 4 clips of 4 different tlog users with 1.0-1.5 s floors (evalx.md), which is what the old
recipe's cross-user splices trained, so amateur2 partly rewards splicing and real lone readers never produce it.
This page tests that guess. Three probes (joins, pause, hear) and two verifiers that re-ran their numbers.

S = the session scratchpad (`/tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad`),
R2 = `S/gpu/r2`, C = `R2/c0gap`. Arms as in round2.md: c0R1 = `R2/aug-out/qv/train-c0/avg.qvw`, a1R1 =
`S/gpu/train/score/a1/avg.qvw`, X7R1 = `S/x7/avg/model.qvw`, all at R1 (step 0.854, the same release law for c0R1 and
a1R1); A1 = gb:c8 live (a different release law). Nothing here trained, used Kaggle, used the user's voice, or made a
new splice: every probe re-scored the existing dev readings, or their clips one at a time. data/, runs/, crates/ and
the app defaults are untouched. CIs are 95% paired cluster bootstraps (dev amateur2: the binary's 8 text-disjoint
blocks, 43-44 run clusters as a check, about 1.5x wider); * = excludes 0. Dev CIs are indicative only (evalx.md).

## Short answer

- **c0 hears single amateur clips as well as a1R1.** Every clip of dev-amateur2 scored alone (`QV_AM2_SINGLE`):
  PER −0.32 [−0.64, +0.17], CTC NLL per unit −0.05*, opens +1.3; tracker wrong/min 0.400 vs 0.320, +0.080
  [0.000, +0.171].
- **The whole am2 gap sits right after a join to another tlog user.** Of c0R1's +0.749/min over a1R1, clip 1 gives
  −0.028 and clips 2-4 give +0.777 [+0.51, +1.04]*, all of it in the first 6 s of the clip. At those onsets c0's
  posteriors come out about 0.4 s late. The same onsets scored alone are at parity. A same-reader stream with the
  same 1.0-1.5 s floors (jumps2) shows nothing.
- **Verdict on the guess: supported for the amateur2 headline, with two limits.**
  - The probes cannot tell "a different voice" from "another user's channel after earlier amateur speech". Both are
    absent for a lone reader.
  - Nothing isolates splicing as the cause, because the tempo change, the exclusion list and the reader drops changed
    at the same time.
- **Not everything is explained.** On single-voice dev-long2, c0 is still +1.21 [+0.21, +2.52]*/min worse than A1
  (+0.47* without Idris 036) and +1.51 [+0.35, +2.96]* worse than a1R1. That deficit sits mid-reading, not at
  pauses, and both comparisons are contaminated (see caveats).
- **amateur2's later clips are hard for every model.** Every arm's onset latency grows with clip position; c0's just
  grows about twice as much. Joined amateur2 is a fair relative gate only between arms of the same recipe. Add
  amateur2 heard clip by clip as the single-user measure (recommendation below).

## 1. What was tested

| probe | hypothesis | what it did | files |
|---|---|---|---|
| joins | H1: the gap is a join artefact | event dump in a copy of qv-s123's source (`QV_EVDUMP`); re-scored every episode in Python (bit-matches `latency_prec`/`latency_phase_score`); split by clip (1 vs 2-4) and time since clip start; posteriors at clip-1 vs join onsets | `C/joins` |
| pause | H2: c0 handles silence/transitions badly | dump of truth, speech runs and each arm's messages; every 0.5-3 s silence classified (am2 join, first clip, within clip; jumps2 continuation / jump; long transition / within-ayah); tracker and posterior metrics per transition | `C/pause` |
| hear | H3: c0 hears amateurs worse | `QV_AM2_SINGLE=1` (each clip alone, 1 s floor either side, same 8 blocks); a `hear` subcommand (per-ayah greedy PER, CTC NLL, holds/opens/closes); the 9,981 tlog dev utterances one by one | `C/hear` |
| verify1 | refute the combined story | same-user resumes and join onsets re-scored on the clips heard alone; latency by clip position; dev-long2 by time in recording | `C/verify1` |
| verify2 | recompute every headline | independent `latency_prec` scorer, split, posterior and PER scripts | `C/v2` |

**Reproduction.** The joins rerun reproduces all 1070 `am`/`am2`/`phase.am*` metrics of `R2/aug-score/ref.json`,
CIs included. pause's run gives am2 wrong/min 0.499 / 0.666 / 0.721 / 1.471 (A1 / X7R1 / a1R1 / c0R1) and cont.ok
90.9 / 91.2 / 90.2 / 78.2. hear's re-made joined c0R1 posteriors are byte-identical to `R2/aug-score/post/c0R1`
(115/115). verify2's own scorer gives the same wrong/min to every digit (augR1 1.7203).

## 2. H1, joins: SUPPORTED

dev-amateur2, on mode, 97 precise readings; c0R1 minus arm. "contrib" = excess wrong episodes per total minute, so
the rows add up to the headline.

| quantity | vs a1R1 | vs A1 | vs X7R1 | vs augR1 |
|---|---|---|---|---|
| am2 wrong/min, total | +0.749 [+0.47, +1.03]* | +0.971 [+0.75, +1.14]* | +0.805 [+0.48, +0.99]* | −0.250 [−0.63, +0.12] |
| contrib, clip 1 | −0.028 [−0.08, 0] | −0.028 | 0 | −0.055 |
| contrib, clips 2-4 | +0.777 [+0.51, +1.04]* | +0.999 [+0.75, +1.20]* | +0.805 [+0.48, +0.99]* | −0.194 [−0.56, +0.13] |
| … 0-1 s after clip start | −0.055 [−0.10, 0] | 0 | −0.055 | −0.028 |
| … 1-3 s | +0.638 [+0.36, +0.87]* | +0.805 [+0.49, +1.10]* | +0.694* | −0.111 |
| … 3-6 s | +0.194 [+0.07, +0.28]* | +0.194* | +0.166 | −0.055 |
| … > 6 s | 0 | 0 | 0 | 0 |
| rate, clips 2-4 minus clip 1 (per exposed min) | +1.156 [+0.70, +1.47]* | +1.456* | +1.087* | −0.049 |
| phase read wrong/min, clip 1 / clips 2-4 | 0 / +1.017* | 0 / +1.356 | 0 / +1.055 | 0 / −0.264 |
| unlocked pt, clip 1 / clips 2-4 | +0.013 / +2.573* | +0.128 / +1.934 | +0.013 / +2.252 | ≈0 |
| cont.ok at joins (n 291) | −11.7 [−15.6, −9.5]* | −12.4 | −12.7 | −0.7 |
| posterior latency, clip-1 onsets (s) | −0.011 [−0.035, +0.019] | – | +0.002 | +0.008 |
| posterior latency, join onsets (s) | +0.398 [+0.343, +0.426]* | – | +0.466 | +0.031 |
| join onsets emitting after > 0.5 s | +27.1 pt [+21, +30]* (73 vs 46%) | – | +33.0 | 0 |
| pointer at the previous ayah's end as the next clip starts | −5.5 pt [−7.0, −3.7]* | −7.6 | −6.5 | +0.3 |
| new-ayah relock p50 / share over 1.5 s | +0.35 s [+0.24, +0.49]* / +16.5 pt | +0.35 / +19.2 | +0.41 / +19.2 | ≈0 |

- **Robust to clustering and mode.** Run clusters: total +0.749 [+0.39, +1.22], clips 2-4 +0.777 [+0.42, +1.25].
  Bare mode: total +0.943, clips 2-4 +0.971 [+0.73, +1.17], clip 1 −0.028. The old dev-amateur (10 precise readings)
  points the same way, inconclusive: clips 2-4 +0.515 [−0.62, +1.73], clip 1 0.
- **The "rate" row is not time-matched.** It is per-minute clips 2-4 minus clip 1. The exposure mix by time since clip
  start happens to be close (clip 1 18/34/37/10%, clips 2-4 18/36/37/9%), so the number stands.
- **What the wrong episodes are.** c0 has 53 (a1R1 26), 52 of them in clips 2-4. 30 show the previous ayah and 18-19
  an earlier one: the pointer is stale. 33 start 1.5-2 s into the clip. That timing comes from the scorer:
  `latency_prec`'s BEHIND = 1.5 s accepts the previous ayah for 1.5 s after the new span starts (median onset − span
  start 0.09 s).
- **The posterior "emission latency" here** is the first frame with non-blank P ≥ 0.5 after the onset, uncapped. With
  "first argmax ≠ blank" instead: joins +0.300 [+0.246, +0.332], clip 1 0.000.
- **augR1 is indistinguishable from c0R1 on every row**, as expected from the same no-splice recipe.

## 3. H2, pause handling: REFUTED

c0 handles the silence itself like every other arm:
- blank mean in am2 join pauses 0.9943 vs a1R1 0.9954;
- spikes per second +0.002 [0, +0.006];
- no wrong episode of any arm starts inside a join pause (6.3 of 36 min).

| measure (c0R1 minus ref) | ref | d [CI] |
|---|---|---|
| am2 join, first non-blank after onset (capped 1 s; 291 precise onsets, verify2) | a1R1 | +234 ms [+194, +251]* (probe, 352 onsets: +236 [+204, +269]) |
| same | A1c8 / X7R1 | +293* / +286 ms |
| am2 first clip (no earlier speech), first non-blank | a1R1 | −15 ms [−38, +4] |
| am2 join, onset→Locked (291 precise, verify2) | a1R1 | +0.473 s [+0.387, +0.594]* (A1 +0.544, X7R1 +0.578) |
| am2 join, lock missed within 3 s (291) | a1R1 | +9.6 pt [+7.0, +13.8]* |
| am2 first clip, onset→Locked | a1R1 | −0.061 s [−0.105, −0.027]* |
| pause 1.0-1.25 s, first non-blank: am2 join (88) / jumps2 continuation (24) | a1R1 | +175 ms [+117, +235]* / +0 [−17, +17] |
| pause 1.25-1.5 s, onset→Locked: am2 join (164) / jumps2 continuation (19) | a1R1 | +0.572 s* / −0.002 [−0.007, 0] |
| jumps2 continuation, Ayman (112): onset→Locked / wrong any / first non-blank | a1R1 | +0.016 s* / 0 vs 0 / +10 ms* |
| jumps2 continuation, Jibreel (143): wrong any | a1R1 / A1 | +5.6 pt [0, +12.6] (9.1 vs 3.5%) / +2.1 [−3.1, +7.2] |
| long ayah transition 0.5-0.9 s (194): wrong any | A1 | −0.5 pt [−2.5, +2.2] |

Same pause length, same tracker: the deficit appears only when the speech before the pause came from a different
tlog user. The pause probe's own transition table (n = 352) includes the 18 non-precise readings and a few gaps near a
span start; the verify2 rows above are the 291 precise join onsets. The jumps2 Jibreel row is a borderline same-voice
c0 deficit. It is not contamination: Jibreel was excluded from a1 too (§6).

## 4. H3, hearing: SUPPORTED (c0 hears single amateur clips like a1R1)

| measure | c0R1 | a1R1 | A1 | X7R1 | c0−a1 [CI] | c0−A1 |
|---|---|---|---|---|---|---|
| am2 joined, per-clip PER % (460 clips) | 28.98 | 22.11 | 19.63 | 20.84 | +6.88 [+6.05, +7.97]* | +9.35* |
| … clip 0 (no join before) | 16.63 | 16.63 | 15.02 | 16.10 | −0.01 [−0.71, +0.93] | |
| … clips 1-3 (after a join) | 33.03 | 23.90 | 21.14 | 22.39 | +9.13 [+8.10, +10.34]* | |
| am2 single, PER % | 16.86 | 17.18 | 15.69 | 17.22 | −0.32 [−0.66, +0.17] | +1.17 [+0.75, +1.68]* |
| am2 single, CTC NLL per unit | 0.66 | 0.70 | 0.63 | 0.68 | −0.05 [−0.05, −0.04]* | +0.03* |
| am2 single, opens / whole % | 88.5 / 68.3 | 87.2 / 65.4 | 90.7 / 68.9 | 87.4 / 65.0 | +1.3 / +2.8* | −2.2* (opens) |
| join effect on PER (joined − single) | +12.12* | +4.93* | +3.94* | +3.61* | DiD +7.19 [+6.26, +8.27]* | +8.18* |
| opens, clips 1-3, single → joined (pt) | −70 | −41 | −39 | −35 | | |
| tracker wrong/min, am2 single | 0.400 | 0.320 | 0.293 | 0.293 | +0.080 [0.000, +0.171] | +0.107 [−0.061, +0.299] |
| tracker prec % / stable %, am2 single | 98.80 / 87.8 | 98.94 / 88.0 | 98.92 / 87.9 | 98.82 / 87.7 | −0.14 / −0.2 | |
| jumps2 dev after joins, PER % (same reader, same floors) | 16.00 | 15.90 | 15.23 | 15.94 | +0.10 [−0.24, +0.45] | +0.77* |
| dev-amateur (old set) after joins, PER | | | | | +3.94 [+2.66, +5.30]* (seg 0: −0.57) | |
| dev-long2 per ayah PER | 34.00 | 31.95 | 32.51 | 31.41 | +2.04 [−0.57, +4.76] | |
| tlog dev, v5-whole pool clips alone (903) | 22.86 | 23.32 | 21.74 | 23.39 | −0.46 [−0.82, −0.09]* | +1.12* |

- **Inside amateur2 the joined deficit does not shrink with a longer floor.** c0−a1 PER is +7.5 / +9.1 / +10.7 over
  1.0 → 1.5 s. It sits at the start of each clip: opens falls and closes does not (−1.3, n.s.).
- **Only the v5-whole pool row supports "hears as well" on the tlog corpus.** On all 9,981 utterances and on clips of
  10 s or more c0's PER is lower (−1.21*, −3.47*). But PER there is scored against one ayah label, so emitting less
  on clips with extra speech avoids insertions, and CTC per unit is flat (clips ≥ 10 s −0.00 [−0.03, +0.03]).
- **The A1 comparison is not like-for-like.** Against A1, part of c0's gap is plain hearing (single-clip PER +1.17*).
  Quote +0.75 vs a1R1 as the recipe effect, not +0.97 vs A1.

## 5. The controls the probes lacked (verify1)

**Same-user amateur control.** The 36 resumes of the same user inside clips 2-4 (a pause within one user's clip),
re-scored on the same clip heard alone. Time alignment was checked: 0 frames lag for 243 of 291 clips, ±1 for almost
all the rest.

| posterior onset latency, c0R1 − a1R1 (s) | heard alone | joined | DiD |
|---|---|---|---|
| 291 join onsets | −0.002 [−0.009, +0.005] | +0.398 | +0.399 [+0.342, +0.428]* |
| 36 same-user resumes in clips 2-4 | −0.004 [−0.027, +0.009] | +0.239 | +0.244 [+0.081, +0.367]* |

The lateness comes from another user's audio earlier in the stream, not from a few seconds of the same user's own
speech. Most of these 36 resumes fall close to the clip onset: median 0.87 s after it, 69% within 2.56 s. So the
impairment is at the onset and in the first few seconds, not "for the rest of the clip". Wrongs starting more than
6 s in contribute 0, and closes are not impaired.

**Clip difficulty by position is flat; the join effect accumulates for every arm.** First non-blank at the clip's
onset (s), heard alone vs joined:

| arm | alone k=0..3 | joined k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|
| a1R1 | 0.21 / 0.23 / 0.22 / 0.29 | 0.21 | 0.31 | 0.59 | 0.80 |
| X7R1 | 0.20 / 0.24 / 0.22 / 0.30 | 0.20 | 0.29 | 0.49 | 0.72 |
| c0R1 | 0.20 / 0.23 / 0.21 / 0.28 | 0.20 | 0.75 | 0.97 | 1.17 |

c0's excess appears at the first join and then stays about level (+0.44, +0.38, +0.37 s). The spliced arms degrade
too, only later. A single voice does not degrade with stream length: on dev-long2, c0−a1 onset latency by time in
recording (0-30 / 30-120 / 120-400 / 400+ s) is +0.05 / −0.03 / +0.10 / −0.03. Joined amateur2's clips 2-4 largely
measure robustness to earlier foreign voices for every model, and the old recipe trained some of that robustness.

## 6. Corrections to the finding's text and the probe reports

- **Readers.** Only the dev2 readers (Kalbani 0.63, Baleela 0.82, Abkar 0.77 h) and Luhaidan (0.72 h) are new drops.
  Jibreel (6.28 h) and Khaalid al-Qahtaanee (10.72 h) were already excluded from a1
  (`S/gpu/train/out1/qv/train-a1/data.txt`, "bench reciter"). Ayman Sowaid has 0 h in both arms' data.txt. a1 lists
  him as a bench reciter; c0's HELD-OUT CHECK gives "Ayman_Sowaid 0.00 h". round2.md's local 2.83 h is not in either
  arm's list. The gb lineage may have seen Ayman through v3's site data (evalx.md), equally for both.
  - So jumps2 (Ayman + Jibreel) is held out for both a1R1 and c0R1, and the c0/a1 tie there is the cleanest
    same-voice control. The pause probe's "Ayman held out for every arm" is right for a1/c0. Its "Jibreel in a1's
    training" and hear's "a1 saw Jibreel and Ayman" are wrong.
- **Data.** 570.8 h (a1) → 541.3 h (c0). tlog 281.1 → 261.7 h: the 19.4 h is the exclusion list's tlog part:
  - 7,220 shard_wrong_labels in shards 37/59;
  - 2,161 exact_dup_mixed_labels;
  - 356 sampled_extra_speech.

  The exclusion list holds no shard 50/68 row.
- **hear's "about 90% (+0.67/min) is the join" is invalid.** It subtracts the single-clip tracker run (460 clips,
  each with 2 s of floor and a cold start; `phase.am2.read.wrong/min` identical for all arms) from the joined run (97
  precise readings). Use the within-reading split in §2 instead.
- **hear's "opens fall 26-31 pt vs c0's 53"** is diluted by clip 0. For clips 1-3 the falls are 35-41 vs 70 (§4).
- **hear's "the data changes cost no hearing"** is overstated. Single amateur clips are at parity, but on dev-long2
  PER is +2.04 (n.s.) and the tracker +1.2 to +1.5/min (§7).
- **joins' "time-matched" and "stays impaired for the rest of the clip"**: see §2 and §5.

## 7. What explains how much of the gap

| gap | explained by the cross-user join | left over |
|---|---|---|
| am2 wrong/min vs a1R1, +0.749* | clip 1 −0.028; clips 2-4 +0.777*, all within 6 s of the clip start (1-3 s +0.638*, 3-6 s +0.194*). In posteriors, a join-onset lateness of +0.40 s that is absent when the same clips are heard alone | single clips: tracker +0.080 [0, +0.171], PER −0.32 (n.s.): at most about 0.1-0.17/min of non-join deficit, not resolvable on dev |
| am2 wrong/min vs A1, +0.971* | clips 2-4 +0.999* | a real hearing gap vs A1: single-clip PER +1.17*, NLL +0.03*, opens −2.2*; single-clip tracker +0.107 [−0.061, +0.299] |
| am2 precision −4.9, stable −6.4, unlocked +2.1, cont.ok −12.7 | yes: unlocked clip 1 +0.01 vs clips 2-4 +2.6*; cont.ok at joins −11.7* | none shown |
| dev-long2 wrong/min, +1.21* vs A1 (+0.47* without Idris 036), +1.51* vs a1R1 | no: mid-reading (> 6 s after a resume +1.46), not at transitions; posteriors after 0.5-2 s pauses equal (+0.01 to +0.03 s, CIs include 0) | all of it; mostly Adel Kalbani (+4.8 PER; Baleela −0.6, Abkar +2.0); a1 trained on these readers, c0 did not |
| bare jExcl 13.8 (lowest), on→L p50 300 | not part of the gap | jumps2 is same-reader, where c0 is at parity or better |

## 8. Caveats

- **The untested link.** No test covers one amateur user with 15-20 s of their own earlier audio and digital floors
  between ayahs. tlog has no speaker ids, and building that reading would need a new splice, which the rules forbid.
  What is covered:
  - same-user short context with natural pauses: fine;
  - a professional single voice with near-digital 1.0-1.5 s floors (jumps2): fine;
  - cold start after a floor: fine.

  "Different voice" cannot be separated from "different user's channel or noise floor after earlier amateur
  speech". Clips are levelled to RMS 0.05, which removes level but not timbre or room.
- **Cause.** The old recipe's `--context` put 2-6 s of another tlog user's previous ayah before each tlog item, with
  0.2-1.6 s gaps. That matches the mechanism exactly. But the tempo range (0.8-2.0 → 0.9-1.1), −19.4 h of tlog and
  −2.94 h of readers changed at the same time, and no arm isolates one change. aug does not repair it.
- **Clip 1 is a weak control on its own**: the cold start, 9.4 min of exposure (1.7 min in the reading phase) against
  26.7 min for clips 2-4. The proof rests on the heard-alone DiDs (§5), jumps2 and the clip-1 posteriors together.
- **The single-voice deficit is open.** dev-long2's comparisons are contaminated: a1 trained on the dev2 readers, and
  gb's ancestors trained on zaib, which holds them. It may be a real cost of the new recipe.
- **The fragility is real.** A teacher, a second voice in the room, or recitation audio playing before the user reads
  gives exactly this condition. c0's relock after another voice is 0.35-0.5 s slower, and it fails to lock within 3 s about 10 pt more often.
- **Panel.** The v5 judge is not a c0−a1 confound: both are gb-init, and clips heard alone are at parity. c0 was not
  checked under `QV_AM2_PANEL=gb+x7+x6+v5`.
- **CIs.** Dev has 8 blocks, so the CIs are coarse. Every headline also excludes 0 under the 43-44 run clusters.

## 9. Recommendation (for the user)

**Is joined dev amateur2 still a fair gate?** Between arms of one recipe, yes, as a relative measure:
- c0 vs aug, kd1 and kd1b;
- cur vs shuf.

Across recipes, no: c0 or any no-splice arm against A1, X7R1, a1R1 or O-TIL. There its clips 2-4 mostly score
robustness to an earlier foreign voice, which the old recipe trained, and which a lone reader never needs. It stays
worth reporting, as a separate robustness column.

- **Add "am2-single" as the single-user amateur measure.** `QV_AM2_SINGLE=1` on dev-amateur2: the same 460 v5-whole
  clips of the 115 readings, each alone with 1 s of floor either side, on the same 8 blocks. Report:
  - hearing per clip: PER, CTC NLL per unit, opens%;
  - the tracker's wrong/min, prec and stable, with `start.wrong` separately. This run is cold-start dominated, so it
    resolves about ±0.1/min.

  Report joined am2 next to it by position (clip 1 and clips 2-4), and keep jumps2 continuation cont.ok and onset→L
  as the same-reader continuity check. The patch lives only in `C/hear/src` (`amateur2.rs`, `hear.rs`, `main.rs`). It
  goes into crates/ only by the user's or main session's choice; no crate was edited here.
- **kdT push.** Nothing here blocks c0 as the kd1/kd1b base: c0 hears single amateur clips like a1R1. The push still
  waits on gate 1 (O-TIL's pro clause, the teachers), as before.
  - Proposed change to kill rule 2's amateur clause: kd1 must be ≥ 0.1/min better than c0 on am2-single or on
    joined am2, and not worse by > 0.1/min on the other.
  - Before the user picks c0 as the base, they should still see the open dev-long2 deficit (+0.47* vs A1 without
    Idris 036).
- **Teachers t1-t3** (no splicing).
  - Gate 1's "beat X7R1 by ≥ 0.15/min on dev am" is cross-recipe and joined (am2 and the old dev-amateur both join
    users), so it is biased against the teachers. Proposed: gate on am2-single (and dev-amateur heard singly) vs
    X7R1. Report joined am2 by position as a diagnostic, with no kill.
  - The teachers hear about 14.6 s ahead, so a join may hit them differently. Report clip 1 and clips 2-4 separately.
- **Curriculum arms (qv-r2-cur, qv-r2-shuf).**
  - Random init, no splicing, and per curriculum.md §10 no tlog at all, so they will have heard no amateur audio.
  - cur vs shuf on joined am2 stays a fair relative check, but it will be dominated by join fragility. Make
    am2-single the amateur kill (not worse by > 0.05/min point; ±0.30 indicative), and joined am2 report-only.
  - Any comparison of cur or shuf with A1 or X7 on joined am2 is not a recipe verdict.
- **O-TIL.** Its "the am2 precision gap is acoustic" (−0.472* vs X7R1) may be partly join robustness. Rescore it with
  `QV_AM2_SINGLE=1` before leaning on it.
- **aug.** Rule 3's verdict stands on joined am2, and augR1 equals c0 on every join metric. It was not scored singly.
  If the user wants kdaug's drop to rest on hearing too, score augR1 on am2-single: one nn-post over 460 clips plus
  the matrix, about 1 h CPU.
- **Splicing.** It is the mechanistic match, but restoring it is the user's call. It was removed by the user's 29 Nov
  decision, and a1's 2-6 s partial-ayah prefixes with 0.2-1.6 s gaps would not meet the whole-ayah, ≥ 1 s respect
  rule. Not proposed here.

## Files and commands

- `C/joins`:
  - reports: `rep-amateur2-{on-block,on-run,bare-block}.txt`, `rep-amateur-on-item.txt`, `atjoin-on-block.txt`,
    `postonset.txt`, `inclip.txt`, `postlong.txt`, `episodes-on.json`;
  - dumps and bench output: `dump/`, `dump-long/`, `scored.pkl`, `am.json`, `long.json`;
  - scripts and binary: `joins.py`, `report.py`, `char.py`, `atjoin.py`, `postonset.py`, `inclip.py`,
    `postlong.py`, `job.sh`, `job2.sh`, binary `qv-evdump2` (job.sh names the deleted `qv-evdump`; the new one dumps a
    superset), patched source `src/`.
  - Run: `python3 -I joins.py dump scored`, then `python3 -I report.py scored.pkl Amateur2 on block 2000`.
- `C/pause`:
  - outputs: `matrix.json`, `dump/`, `out/report.txt`, `out/join-kinds.txt`, `out/bylen.txt`;
  - scripts and binary: `ana.py`, `kinds.py`, `bylen.py`, `run.sh`, `build.sh`, `qv-pause`, `probe.patch`.
  - The run is s123's matrix on dev-long2, dev-amateur2 and dev-jumps2, on mode, under heavy.sh and `unshare -rn`.
- `C/hear`:
  - outputs: `ana.txt`, `ana-other.txt`, `ana-long-gap.txt`, `ana-am2-gap.txt`, `ana-corpus.txt`, `smatrix.json`
    (the single-clip matrix), `hear-*.tsv`, `single/{c0R1,a1R1,X7R1}`, `check/`;
  - scripts and binary: `jobs.sh` (steps check, single, smatrix, hjoin, hsingle, hother, corpus, corpus68),
    `ana.py`, `ana2.py`, `qv-hear`, `src/`.
- `C/verify1`: `samevoice.{py,txt}`, `bypos.{py,txt}`, `lag.py`, `longtime.{py,txt}`.
- `C/v2`: `prec.py`, `split.py`, `post.py`, `lock.py`, `per.py`, `prec-on.pkl`.
