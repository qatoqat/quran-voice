# tilawa: the reference, re-scored, and why we are stuck (28 Nov 2026)

tilawa (`@tilawa/core` 1.0.0-rc.0, model `spliced-clean@1-int8`) has been the reference since 18 Nov. It is a
Zipformer2 phoneme-CTC streaming listener (40 ms frames, 42 tokens + blank, about 65 M parameters, 68 MB int8) with a
TypeScript edit-distance tracker. This page collects every ours-vs-tilawa score, re-scores tilawa with today's
metrics, lists what it does that we don't, and ranks the ideas we missed or under-tested.

S = the session scratchpad (`/tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad`),
T = `data/compare/tilawa`, E = `T/node_modules/@tilawa/core/dist/engine`, A1 = gb:c8 (`runs/kaggle-g/runs/g-b/avg`).
Nothing on this page used the user's voice. The tilawa runs on the user's recordings (19-20 Nov, `run-user*.log`,
`qv enroll`) are history only: those recordings were deleted on 27 Nov and must not be reused.

**Model and licence.** The cached file's sha256 (714e98ad…1b) equals the `full` tier in `models-v1.json`. NOTICE.md
says the 1.x weights are **CC BY 4.0** and not Quran-Lab derived, and the engine is MIT. The teacher chain shown on the
public model pages is w2v-bert-2.0 (MIT) → muaalem-model-v3_2 (MIT) → tilawa (KD + LibriSpeech Zipformer init). Using
the model internally (oracle, scoring) creates no obligation. A published KD student, or any published file derived
from tilawa, needs a NOTICE that credits "Tilawa (tilawa.dev)" under CC BY 4.0 and says its outputs were used as
distillation targets. Never use the 0.x artefacts (NPL-1.2 Quran-Lab derivatives). None of them are on disk.

**Overlap.** tilawa's card lists tlog, QUA, zaibihassan/Quranic-Recitation-Data and EveryAyah-derived sets as
training audio, with an unknown split. That touches almost all of our benches:

- test2, test3, Abdal: zaib audio and stamps.
- fresh: EveryAyah audio with zaib stamps.
- scenario, jumps, jumps2: EveryAyah readers.
- amateur and amateur2: tlog.

**Every tilawa number below may be on its own training data**, which would flatter it. RetaSy is not in its list.

## 1. Score history (18-19 Nov; nothing compared with tilawa from 20 to 27 Nov)

All tilawa rows are rc.0 full, free mode, with no page prior, run through `T/run.mjs` and scored by our code.

Two cautions apply to all of them:

- **Our side ran on the Burn block path.** That path beat true streaming by 2.9 pt on amateurs (DESIGN §30).
- **tilawa's events are stamped at frame time (`timeMs`), not at the time they come out.** See §2: it emits a median
  0.48 s later, so every historical tilawa latency figure here is about 0.5 s too kind to it.

| Date | Bench | Measure | Ours | tilawa | Source |
|---|---|---|---|---|---|
| 18 Nov | scenario (21 recordings, 3 readers) | ayah-correct / wrong-locked / transition lag / missed relocations | v3: 92.9 / 4.8 / 0.41 s / 0 | 91.2 / 6.2 / 0.70 s / 3 (all 2→36) | README:94-110, data/bench/tilawa.txt |
| 19 Nov | Abdal (dev, tuned on) | exact word, behind% | v3 87-94, 2-6% | 96-98, 0.1-0.4% | README:108-115 |
| 19 Nov | fresh (81 min, run once) | exact word [CI], wrong jumps >5 words | v3 95.4 [94.8, 96.1], 12 | 96.8 [96.3, 97.2], 2 | data/bench/fresh-test.txt |
| 19 Nov | test2 (103 min) | exact word, wrong jumps | 97.4, 13 | 97.8, 3 (d −0.5 [−0.9, −0.1]) | data/bench/test2.txt |
| 19 Nov | test3 (61 min) | exact word, wrong jumps | 94.7, 12 | 96.2, 4 (d −1.5 [−3.2, −0.5]) | data/bench/test3.txt |
| 19 Nov | amateur, tlog shard 68 (19 readings) | ayah-correct / wrong-locked | v5 + page prior 43.8 / 29.6; v5 alone 38.9 / 27.7 | 37.2 / 39.6 | data/bench/amateur-tilawa.txt |
| 19 Nov | single clips (120, cold start) | ayah-correct / wrong-locked / never found | v5 32.1 / 13.5 / 59 | 24.9 / 14.4 / 64 | DESIGN §21.3 |
| 19 Nov | drift (33 timelines) | word / ±1 / relocation median | v5 86.7 / 95.1 / 1.6 s (0.9 s after 20 Nov) | 85.3 / 94.1 / 0.5 s | data/bench/drift-v5-final.txt |
| 11 Nov | tilawa's own card (not comparable) | gold PER; long-form locked within 5 s; learner clips within 5 s | — | 4.82%; 98.7%; 84%, 0/225 wrong jumps | `S/tilawa/history/modelcard.txt` |

- **Pattern on 19 Nov.** We followed ayahs as well as tilawa did, or better. We were 0.5-1.5 pt behind on word-exact,
  sat behind it more often, and made **3-6x more brief wrong jumps**.
- **Promised and never run.** A tilawa reference row for run E (21 Nov) and a rematch (22 Nov). No model after v5 (gb,
  X6/X7, a1/a2) had been compared with tilawa before today.

## 2. Today's re-score (28 Nov, qv-evalx3 and a patched copy)

The saved 19 Nov timelines re-score to exactly the historical figures.

**New tilawa runs.** `S/tilawa/rescore/tl-run.mjs` uses the cached model with fetch disabled and awaited 320 ms
pushes. Each event is recorded twice: `t` (frame time) and `at` (the time it came out, "heard time").

**Scoring.** A patched copy of the evalx tree replaces a carrier arm's display messages with tilawa's timeline:

- binary `S/tilawa/rescore/qv-tl2`, env `QV_EXT_ARMS` / `QV_EXT_TL`;
- locked → Locked, ambiguous → Tentative, anything else → Searching;
- only the columns computed from messages are tilawa's.

So tilawa is scored by the matrix's own scorers, paired against A1 on the same items. Outputs are in
`S/tilawa/rescore/{m1,m2,m3}/matrix.txt` and `ep-*.txt`. Hearing (PER) is from per-pro.md.

**Hearing**, tilawa's greedy phonemes mapped onto our 35 units:

| Set | A1 PER | tilawa PER | d [CI] |
|---|---|---|---|
| Ibrahim Akhdar (never trained by us) | 6.87% | 1.15% | −5.72 [−6.43, −5.05] |
| Nabil ar-Rifa'i (never trained by us) | 15.27% | 6.04% | −9.22 [−10.33, −8.08] |
| long-form, 10 readers (Ellhidan out) | 10.89% | 3.59% | −7.30 [−8.04, −6.63] |

- Every one of the 10 long-form readers loses by 5.6-10.6 pt. We also lose on our own dev readers: Ayman −3.5,
  Jibreel −5.9.
- The mapping floor is 0.69%.
- A1's errors are real substitutions (a>i, l>n, n>m, t>k, dh>d). tilawa's residual is mostly insertions and vowel
  length.

**Word following** (eval-pointer, 33 long files, 243 min, frame time, lead 0):

| Measure | A1 | tilawa | d [CI] |
|---|---|---|---|
| exact word | 95.6 | 97.0 | −1.4 [−2.4, −0.4] |
| ±1 word | 98.4 | 99.1 | −0.7 [−1.2, −0.3] |
| behind | 1.7% | 0.2% | +1.5 [+1.0, +2.1] |
| wrong jumps (>5 words) | 24 | 9 | |

- Per set: test2 96.2 vs 97.8, test3 94.0 vs 96.2, fresh 96.3 vs 96.8, Abdal 94.1 vs 96.7.
- gb is no better than v3 was on 19 Nov (test2 97.4, test3 94.7).
- At heard time, tilawa's exact word falls to 69.4 and behind rises to 28.6%: it runs about one word late.

**Pointer matrix**: A1 with the display lead on, against tilawa at heard time.

| Set | Metric | A1 | tilawa | d (tilawa − A1) [CI] |
|---|---|---|---|---|
| jumps2 test (74 jumps) | follow% | 90.5 | 71.6 | −18.9 [−28.4, −9.5] |
| | wrong-first% | 58.1 | 95.9 | +37.8 [+27.0, +48.6] |
| | follow p50 | 1570 ms | 1460 ms | −110 [−395, +265] |
| | far follow% | 71.4 | 0 (0/14) | |
| | similar follow% | 60 | 20 | |
| | skip2 follow% | 91.7 | 75 | |
| old jumps (56) | follow% / wrong-first% | 75.0 / 58.3 | 56.2 / 93.8 | wrong-first +35.4 [+18.8, +52.1] |
| amateur2 test (150 readings) | wrong/min | 0.235 | 0.111 | −0.124 [−0.201, 0.000] |
| | wrong s/min | 0.348 | 0.493 | +0.145 [−0.047, +0.354] |
| | read stable% / unlocked% | 90.2 / 9.2 | 98.6 / 0.47 | stable +8.5 [+5.9, +10.2] |
| | cont ok% | 89.1 | 96.8 | +7.7 [+4.3, +10.2] |
| | start lock p50 / never% | 2150 ms / 6.7 | 3370 ms / 11.0 | +1220 [+595, +1445] |
| long pro (33 files, 241 min) | wrong/min | 0.266 | 0.211 | −0.055 [−0.150, +0.024] |
| | read stable% / unlocked% | 94.6 / 4.9 | 99.4 / 0.09 | stable +4.8 [+3.7, +5.9] |
| | start wrong/start | 0.220 | 0.068 | −0.153 [−0.382, −0.036] |
| | start lock p50 | 700 ms | 1920 ms | |
| drift (36 scenarios) | word / ±1 / relocation | display 64.8 / 93.9 / 1.6 s | heard 58.1 / 92.0 / 0.9 s | |
| CPU (single thread, all in) | RTF | about 0.019 | 0.067-0.071 (3.6x) | |

**Caveats on the matrix.**

- In the near-jump kinds, tilawa follows sooner at heard time: skip1 980 vs 1270 ms, back 1060 vs 1370 ms.
- tilawa's first lock after a jump is the continuation ayah in **74 of 74** jumps2 plans and 48 of 48 old-jumps plans.
  It lands a median 0.81 s after onset, and the target follows at 1.55 s.
- If "ambiguous" is counted as Locked, tilawa's amateur2 wrong/min becomes 1.52. Its ambiguous state is honest
  abstention.
- amateur2 is tlog and may be in tilawa's training data. The stability edge also holds on the pro sets, but those are
  zaib and EveryAyah, which may be in its training data too.

**Bottom line.** tilawa is not better on jump metrics. With near-perfect hearing it scores 96% wrong-first and
follows 0 of 14 far jumps, so jumps are tracker policy. It is better on everything that depends on hearing or on
abstaining:

- word timing (behind 0.2 vs 1.7%);
- brief wrong jumps (9 vs 24);
- reading stability (+5-8 pt);
- cold-start correctness (0.07 vs 0.22 wrong per start);
- amateur wrong/min (about half).

Its precision while reading is equal to ours.

## 3. What tilawa does that we don't

**Tracker** (E/tracker.js, local.js and fuzzy.js; MIT, readable)

- **Input is the decoded string, not posteriors.** `trackerInput` strips the posteriors. Costs are weighted edits:
  - substitution 1, but 0.5 for the 8 confusable pairs and for short vowels;
  - insertion or deletion 1, but 0.5 for a short vowel and 0.2 for lengthening a madd or ghunna run.

  These costs are discrete and comparable between places. Ours are posterior sums, which overcount correlated
  frames: one peaky spike can carry ≥ 0.6 mass to a wrong place.
- **The lock is a runner-up margin.** The best candidate must beat the best *distinct* fitting candidate by
  ≥ max(1, 30/n) edits (tracker.js:583). It also needs n ≥ 10 phonemes, ≥ 2 words and fit × separation ≥ 0.08.
  - Not separated: the state is "ambiguous".
  - Separated but too little evidence: "acquiring".
  - Ours locks on mass ≥ 0.6 within ±30 positions, with no runner-up and no scaling by evidence length.
- **First-lock onset veto** (613-630): a tail match must also explain the speech from the onset back through its own
  preceding ayahs. Cold-start search runs once per 1 s (session.js ACQUIRE_MS: "shorter prefixes lock on the wrong
  ayah").
- **Local search is flat and symmetric.** A jump to any word start within ±2 ayahs costs a flat 2 edits, back or
  ahead. Ours puts 70% of the mass back (decay 25 words), 12% forward (decay 8), and 2e-4 per frame during speech.
- **Confirm before showing.** A new run is shown only after 3 phonemes at ≤ 0.34 edits each (tracker.js:1133). A move
  of more than 2 ayahs must persist for 8 phonemes. It also needs relocation support: ≥ 2 heard words must fit the
  destination better than "anchor + one inserted word".
- **Hold, not lose.** When nothing fits (local cost > 0.35 after ≥ 24 phonemes), the anchor stays Locked while global
  search runs. It is unlocked 0.09% of reading time, and its churn is 0/min.
- **No forecast.** We have a next-ayah anticipation rule (qv-track lib.rs ~1307-1371, the `voice` clause under
  QV_X_END_WAIT). After a pause at an ayah end, the first voiced phone shows the next ayah's word 1 as **Locked**.
  tilawa has no such rule.
- **Search window.** tilawa's ±2-ayah local window is why it fails far jumps. Our far search is the one area where we
  clearly beat it: do not copy this part.

**Acoustic** (model card, runtime/fbank.js)

- **Initialisation and teacher.** LibriSpeech Zipformer init, distilled from muaalem-model-v3_2. Our only KD is gb
  distilled from itself (X7).
- **Capacity and compute.** About 65 M parameters and 30k training steps. Ours: 10.6 M, with about 0.6-0.7 epoch per
  run and about 1.8 epochs over the whole lineage. **Every one of our 50+ models is the same 10.63 M d192 3/6/3 and
  descends from v2**, which was 176 h of band-limited studio audio.
- **Augmentation.** Real RIRs (OpenSLR-28, MIT IR survey), MUSAN and freesound noise. Ours is synthetic only.
- **Front end.** 20-7600 Hz with no band limit and no level normalisation. Ours low-passes every input at 5.9 kHz
  (resample.rs BAND_LIMIT_HZ), because HF EveryAyah stops there.
- **Same as ours, and copied on 18 Nov without a note.** 80-bin fbank 25/10 ms, 40 ms output, 320 ms step, 2.56 s
  left context.
- **Duration in the labels.** Madd and doubled consonants are repeated tokens in the label sequence. Ours carries no
  duration in its labels.

## 4. Why we are stuck

**Two separate problems were treated as one.**

- **Hearing.** Every post-gb arm kept gb's size, its lineage and no external teacher, and it hears with about 3x
  tilawa's PER, even on our own dev readers. That gap is real and no arm has addressed it.
- **The headline metric Rounds 1-2 optimised.** Jump wrong-first is driven by display policy, not hearing. tilawa,
  with near-perfect hearing, scores 96% on it.

On top of that, Round 1's oracle headroom was measured with the anticipation rule on, which made the jump gap look
model-side:

| X7R1 jump wrong-first% | anticipation on | bare (anticipation off) |
|---|---|---|
| without O-land | 72.9 | 45.8 |
| with O-land | 41.7 | 35.4 |

Turning anticipation off removes about two thirds of the oracle headroom (`S/r1/full/matrix.json`). No doc had read
the bare jump columns before. The amateur headroom (land + veto + escape, am wrong −1.27/min) is not confounded this
way.

### Ranked ideas: expected gain per cost, one feature per arm

All are matrix arms. Tune on dev only. Score the test sets once, in the final matrix.

1. **Anticipation shown as Tentative, not Locked.** Status: **confounded**.
   - *History.* Gated variants were tried on 21-22 Nov (§33 quiet guard, §39 opening-phone-only: amateur dev −0.5
     [−0.9, −0.1]). They were judged on ayah-correct, before the jump sets existed. The `voice` clause was kept.
   - *Evidence.* Bare − on, A1 jump wrong-first: −18.8 [−33.3, −4.2] on Round 1's sets, and −20.3 [−29.7, −10.8] on
     held-out jumps2 (`S/tilawa/code-recipe/jumps2-bare.txt`). Follow% is unchanged and null false jumps are 0.
   - *Cost of full bare.* Onset→L p90 763→1456 ms, am wrong/min +0.39 [0, +0.98]. Bare also turns off the mass-word
     pick, so not all of that cost is anticipation.
   - *Test.* Arm `A1+antT`: one env switch in qv-track. The anticipated word is shown Tentative until the filter's top
     reaches it; the mass-word pick stays on. Add `A1+bare` as a reference.
   - *Kill (dev).* Jump wrong-first not ≥ 10 pt lower, or am2 wrong/min +0.1, or onset→L p90 +200 ms.
   - *Effect on round2.md.* New item before #0.
2. **Re-derive the Round 1 / Round 2 gates in bare mode, and fix the jump metric.** Status: **never done**.
   - jumps.md:69 counts a continuation lock at the onset as wrong for every kind except similar.
   - *Test.* Scorer only. Add wrong-dwell ms within the 3 s window, plus a `wrong-first-excl-cont` column. Re-run the
     O-land / veto / escape oracles and the PD/M1 switches with `--modes on,bare`.
   - *Effect on round2.md.* #1's gate adds a bare-mode jump criterion. Amateur gates stay.
3. **O-TIL: tilawa models-v1 posteriors as the teacher-oracle arm.** Status: **never tried**. It was ranked #2 on 19
   Nov (DESIGN §24) and dropped.
   - *History.* per-pro.md measured hearing only, from greedy strings; no log_probs were saved.
   - *Test.* Add a `log_probs` dump to `S/per-pro/tilawa/hear.mjs` (createListener; 43 classes per 40 ms). Map to our
     36 classes: a fixed letter and vowel map, with madd runs collapsed, or a 36×43 emission map fitted on dev against
     gb's forced alignments. Measure the frame lag, then run `--post-arm O-TIL=…` with `--modes on,bare` on dev, then
     the final matrix.
   - *Cost.* CPU only, at about 0.07 RTF: roughly 1 h for all six sets. No download.
   - *Reading the result.* Precision columns only. Treat it as an upper bound, because of the training overlap.
     - If stability, cold start and am2 wrong/min move to tilawa's level, the outcome gap is acoustic and KD is the
       lever.
     - If they keep our 4.9% unlocked, it is tracker policy, and ideas 4-6 come first.
   - *Effect on round2.md.* **Replaces #1's first step: run O-TIL before spending 11.7 GPU-h on our own T1-T3.** If
     O-TIL passes #1's gate (≥ 0.15/min better than X7R1 on dev am), item #2 runs as `kd1 TARM=tilawa`. That needs
     tilawa posteriors over the training corpus (CPU-heavy, about 35-40 h for 570 h of audio) and CC BY attribution.
     T1-T3 are trained only if O-TIL fails or the corpus dump is too slow. Keep the tilawa posterior datasets on
     Kaggle private.
   - **Superseded (user, 28 Nov):** tilawa is never a KD teacher; O-TIL is a diagnostic oracle only, and T1-T3 stay
     the teacher step (round2.md #1').
4. **Lock hysteresis / hold in continuous reading.** Status: **never tried**. Today the only hysteresis is on moves
   (QV_X_BACK, PD `sess@`).
   - *Test.* `A1+hold`: stay Locked on the current word through weak frames and inter-ayah pauses. Drop to Tentative
     only when a distinct place leads by a margin, or after N s with no fit.
   - *Expected.* Stable +5-8 pt, cont ok +7 (am2).
   - *Risk.* Wrong dwell (tilawa's am2 wrong s/min is higher). Score J = 3·wrong% + unlocked%.
5. **Edit-margin commit and veto on the decoded string, plus the first-lock onset veto.** Status: **never tried in
   this form**. It was named "next" on 20 Nov (DESIGN:1536) and 21 Nov (§32), and never built. PD / M1 used
   posterior-nats margins and barely fired. QV_X_YOUNG (a persistence gate) failed.
   - *Test.* `A1+emargin`: port fuzzy.js's weighted alignment, about 300 lines of Rust in the evalx copy, onto A1's
     greedy 35-unit string. Commit a lock or relocation only when the leader beats the runner-up by max(1, 30/n)
     edits. Separate arm `A1+onsetveto`: the first lock must explain the audio back to the onset.
   - *Expected.* This is the separability signal Round 1 found missing. Pro start wrong/start 0.22 → toward 0.07, for
     about +0.5-1 s on the first lock. Fewer brief wrong jumps.
6. **Flat, symmetric landing within ±2 ayahs.** Status: **never tried**. Only partial re-weights were tried
   (12-behind, QV_X_LAND, PD-land).
   - *Test.* `A1+flat2` changes `jumps()`: equal mass on every word start within ±2 ayahs. The far-search share stays
     as it is.
   - *Expected.* skip1 / skip2 follow, and near relocations about 300 ms faster.
   - *Kill.* Null false jumps > 0, or a regression on far follow.
7. **A larger deployed student.** Status: **confounded**. The only tries (24.8 M and 18 M, 18 Nov) stalled on a Burn
   CUDA plateau for an unknown reason. nn-frontier's "not capacity-bound" rests on a2, which had more steps at the
   same size.
   - *Budget.* tilawa runs at 3.6x our CPU, so a 2-3x int8 student fits under it.
   - *Test.* d256 4/8/4 on the qv-gpu std trainer, initialised by function-preserving widening of gb (Net2Net) or by
     KD. Compare against c0.
   - *Effect on round2.md.* New item after #2. t2/t3 are offline teachers, not deployable.
8. **Gap-decode: reset left context at detected pauses.** Status: **never tried for gb**.
   - *Evidence.* The block path beat true streaming by +2.9 / −2.1 on amateurs (v5, §30). tilawa's gap-decode.js. A1's
     first-unit deletion after a pause is 22.7%.
   - *Test.* Replay arm `A1+gapreset` (nn-post with the left cache cleared after ≥ 0.5 s of energy silence). No
     training.
9. **Full band.** Status: **never tried**. Inference is always low-passed at 5.9 kHz.
   - *Test.* One Kaggle arm: c0 with the inference low-pass removed, keeping 3.4-7 kHz band-limit augmentation for the
     HF shards. Fold it into Round 2 #3 as a sixth one-part arm.
10. **Lower expected gain, or needs the user.**
    - *Fitted noisy-channel confusion matrix.* A hand-set twin credit failed on 19 Nov; the fitted version is never
      tried.
    - *Round 2 #0 (K, D) is a re-try.* QV_X_CAL (§33/§36) and N1a were both tried. Keep it, but label it so.
    - *Real RIR + MUSAN.* Already in Round 2 #3's pack; needs downloads.
    - *InterCTC.* Planned 18 Nov, never built.
    - *Data never used.* QUA, Buraaq quran-md-ayahs, 116 HF EveryAyah shards, muaalem-annotated-v3. Downloads: ask the
      user. QF / quran.com-derived data never leaves the machine.
    - *muaalem-model-v3_2 as the teacher.* Download plus a non-Rust runtime: ask the user.

**Cheapest first.** 1 + 2 (replay and scorer, hours), then 3 (CPU, about 1 h of dumps plus a mapping), then 4, 5 and
6 (tracker replays). Spend GPU on 3's KD, or on 7, only after 3's gate.

### Housekeeping found on the way

- `scripts/build-extension.sh:7-8` still defaults RUN to `runs/personal`, "adapted to the user's voice", whenever that
  run exists. Remove the default; it conflicts with the no-user-voice rule.
- From now on, compare tilawa latency only at heard time (`tl-run.mjs`, the `at` field).

## 5. Steps 1-3 on dev, 28 Nov

Ideas 1-3 of §4, one dev matrix, both modes. Dev sets only: dev-onset (4 files), dev-long2 (6 files, 79.0 min; dev pro
is these 6), dev-amateur (clean-00050/00068, 147 items, about 10 verified readings), dev-amateur2 (v5, 115 readings,
8 blocks, 97 verified), dev-jumps2 (Ayman + Jibreel, 56 plans × 2 = 112 readings, 194.3 min). 384 items; no test
item was scored (the binary prints the onset test set's header, then scores 0 of it). W = `S/s123`.

**Built, every switch off by default.**

- Idea 1: `QV_X_ANT_TENT` (qv-track) and the arm suffix `<arm>+antT` (`latency_arms.rs`). A word that only
  anticipation moved to is shown Tentative until the filter's own top reaches it. The mass-word pick stays on.
- Idea 2: `jump2.*.wrong-first-excl-cont%` (jExcl: wrong-first without first locks on the continuation) and
  `jump2.*.wrong-dwell.{mean,p90}` (dwell: ms shown Locked on a wrong new place within the 3 s window, per jump),
  appended after every other column (`latency_jump_metrics.rs`).
- Idea 3: O-TIL. `W/otil/dump.mjs` runs tilawa's createListener step loop offline (fetch disabled, cache
  `T/cache/spliced-clean@1-int8`, CC BY 4.0) and keeps every frame's 43 log_probs plus each step's true emission
  sample. `otil.py` maps 43→36 at frame level (per_muaalem.rs's fixed map; qalqala/ishmam/sakt fold into blank) with
  two context rules on the greedy path, horizon L = 2. `write.py` writes the post dir and asserts the release law per
  step. Dump: 22,618 s of dev audio in 900 s, RTF 0.040.
- **Identity.** With every new switch off, A1 under the new build equals the true pre-change build on all five dev
  sets in both modes: 1395 values checked, 6 differ, all `cost.*` timing (`W/fixa/id`, `cmp.py`). `W/qv-s123` has
  `W/fixa/qv-fix`'s md5. A1+antT bare equals A1 bare on every metric. The earlier `W/ident` run (pre-fix binary) is
  superseded; do not quote it.
- **O-TIL timing.** tilawa emits frames 8k..8k+7 once sample 5120k+7440 is heard. Our index g = f+2 is released at
  40(g+10)+85 = 40f+565 ms: at least 100 ms after tilawa's emission for frames j = 0..5 of a block, 20/60 ms after the
  next block's emission for the L = 2 horizon on j = 6, 7, and the end-of-audio flush holds. No look-ahead; O-TIL's
  latency columns are upper bounds (worse than tilawa could do).

**Commands** (S, W as above; heavy jobs under `S/heavy.sh`):

```
cd ~/Code/rust/quran-voice
W/otil/wavs.sh                                               # dev items as 16 kHz WAVs -> W/otil/items.tsv, no network
node W/otil/dump.mjs W/otil/items.tsv W/otil/raw 160         # tilawa log_probs, 10 ms pieces
python3 -I W/otil/write.py W/otil/raw W/otil/items.tsv W/otil/ref/gbR4 W/otil/post/O-TIL 2 -2
W/matrix/run.sh        # X7R1 nn-post, then bench-latency --matrix --sets dev-onset,dev-long2,dev-amateur,dev-amateur2,
                       # dev-jumps2 --modes on,bare --arms A1,A1+antT --post-arm X7R1=…:1:0.854 --post-arm O-TIL=…:10:1.67
                       # --pd PD-land/veto/lost/escape/all (/X7R1), PD-all-A1 --oracle land/X7R1,land+veto+escape/X7R1,
                       # land/O-TIL --pair X7R1 --cover
python3 W/matrix/key.py W/matrix/matrix.json > W/matrix/key.txt
```

Outputs: `W/matrix/{matrix.json,matrix.txt,key.txt}`.

### Table (dev; point values)

pro = dev pro wrong/min **with Idris Abkar 036** (A1 3.18 here, 1.17 without it: the no-Idris rerun is pending). am =
dev-amateur, am2 = dev-amateur2 v5. Stb / Unl / Cok = read.stable / read.unlocked / cont.ok %. proCold = pro cold
wrong/start (about 8 starts, steps of 0.125). onLc90 = `pro.locked.common.p90` (`pro.locked.p90` is capped at 2000 ms
for every arm; the common pool, 215 of 316 onsets, depends on the arms in the run, so compare it within this run
only). jW1st = jump2 wrong-first %, jFol = follow %, dwell / dw90 = wrong-dwell mean / p90 ms, nullF = null false %.
O-lve = O-land+veto+escape.

| arm | mode | pro | am2 | am | am2Stb | am2Unl | am2Cok | proUnl | proCold | onL50 | onLc90 | jFol | jW1st | jExcl | dwell | dw90 | nullF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | on | 3.18 | 0.499 | 1.54 | 90.3 | 8.4 | 90.9 | 16.1 | 0.75 | 430 | 908 | 74.0 | 65.6 | 21.4 | 747 | 2080 | 0 |
| A1 | bare | 2.93 | 0.499 | 1.54 | 90.0 | 8.7 | 90.9 | 18.2 | 0.88 | 475 | 1096 | 74.0 | 42.7 | 17.9 | 491 | 1595 | 0 |
| A1+antT | on | 3.11 | 0.499 | 1.54 | 88.3 | 10.4 | 85.7 | 17.4 | 0.75 | 475 | 1020 | 74.0 | 43.8 | 18.2 | 522 | 1595 | 0 |
| A1+antT | bare | 2.93 | 0.499 | 1.54 | 90.0 | 8.7 | 90.9 | 18.2 | 0.88 | 475 | 1096 | 74.0 | 42.7 | 17.9 | 491 | 1595 | 0 |
| X7R1 | on | 3.41 | 0.666 | 2.06 | 90.5 | 8.2 | 91.2 | 18.3 | 1.00 | 250 | 756 | 74.0 | 71.9 | 28.9 | 616 | 1855 | 0 |
| X7R1 | bare | 3.59 | 0.610 | 2.57 | 90.2 | 8.6 | 91.5 | 18.7 | 1.12 | 305 | 938 | 74.0 | 40.6 | 17.4 | 418 | 1285 | 0 |
| O-TIL | on | 3.90 | 0.194 | 1.80 | 92.3 | 7.5 | 92.8 | 17.6 | 0.50 | 560 | 590 | 81.2 | 72.9 | 23.5 | 437 | 1280 | 0 |
| O-TIL | bare | 4.02 | 0.194 | 1.54 | 92.3 | 7.5 | 92.8 | 17.5 | 0.50 | 560 | 596 | 81.2 | 42.7 | 20.3 | 342 | 1215 | 0 |
| O-land/X7R1 | on | 2.76 | 0.638 | 2.32 | 90.6 | 8.1 | 91.9 | 22.2 | 0.75 | 235 | 756 | 93.8 | 38.5 | 7.8 | 393 | 1525 | 6.2 |
| O-land/X7R1 | bare | 2.95 | 0.583 | 2.57 | 90.2 | 8.5 | 92.2 | 22.3 | 0.88 | 280 | 872 | 93.8 | 29.2 | 6.8 | 215 | 825 | 6.2 |
| O-lve/X7R1 | on | 4.26 | 0.610 | 2.06 | 90.5 | 8.3 | 91.9 | 14.1 | 0.50 | 235 | 756 | 93.8 | 34.4 | 3.1 | 331 | 1300 | 0 |
| O-lve/X7R1 | bare | 4.67 | 0.555 | 2.32 | 90.2 | 8.7 | 92.2 | 14.2 | 0.50 | 280 | 872 | 93.8 | 25.0 | 2.7 | 174 | 720 | 0 |
| O-land/O-TIL | on | 3.48 | 0.166 | 1.80 | 92.3 | 7.4 | 93.2 | 16.8 | 0.38 | 560 | 590 | 97.9 | 54.2 | 4.3 | 285 | 840 | 0 |
| O-land/O-TIL | bare | 3.68 | 0.166 | 1.54 | 92.3 | 7.4 | 93.2 | 16.8 | 0.38 | 560 | 596 | 97.9 | 33.3 | 4.5 | 169 | 635 | 0 |
| PD-land | on | 4.47 | 0.694 | 1.80 | 90.6 | 8.1 | 91.2 | 15.6 | 0.50 | 250 | 756 | 74.0 | 69.8 | 25.6 | 592 | 1660 | 0 |
| PD-land | bare | 4.15 | 0.638 | 2.06 | 90.3 | 8.5 | 91.5 | 16.9 | 0.62 | 305 | 938 | 74.0 | 38.5 | 15.7 | 398 | 1285 | 0 |
| PD-veto | on | 3.42 | 0.666 | 2.06 | 90.4 | 8.3 | 91.2 | 18.3 | 1.00 | 250 | 756 | 74.0 | 71.9 | 28.9 | 610 | 1855 | 0 |
| PD-veto | bare | 3.60 | 0.610 | 2.57 | 90.1 | 8.7 | 91.5 | 18.8 | 1.12 | 305 | 938 | 74.0 | 40.6 | 17.4 | 412 | 1240 | 0 |
| PD-lost | on | 3.41 | 0.666 | 2.06 | 90.5 | 8.2 | 91.2 | 18.3 | 1.00 | 250 | 756 | 74.0 | 71.9 | 28.9 | 609 | 1855 | 0 |
| PD-lost | bare | 3.59 | 0.610 | 2.57 | 90.2 | 8.6 | 91.5 | 18.8 | 1.12 | 305 | 938 | 74.0 | 40.6 | 17.4 | 415 | 1285 | 0 |
| PD-escape | on | 3.69 | 0.666 | 2.32 | 90.5 | 8.2 | 91.2 | 18.7 | 1.00 | 250 | 756 | 74.0 | 70.8 | 26.3 | 605 | 1855 | 0 |
| PD-escape | bare | 3.36 | 0.610 | 2.57 | 90.2 | 8.6 | 91.5 | 20.6 | 1.12 | 305 | 938 | 74.0 | 40.6 | 17.4 | 417 | 1285 | 0 |
| PD-all | on | 2.94 | 0.694 | 1.80 | 90.5 | 8.2 | 91.2 | 21.5 | 0.50 | 250 | 756 | 74.0 | 69.8 | 25.6 | 598 | 1855 | 0 |
| PD-all | bare | 3.97 | 0.638 | 2.06 | 90.2 | 8.6 | 91.5 | 19.6 | 0.62 | 305 | 938 | 74.0 | 39.6 | 17.1 | 416 | 1285 | 0 |
| PD-all-A1 | on | 3.00 | 0.527 | 1.80 | 90.2 | 8.5 | 90.9 | 16.9 | 0.38 | 430 | 848 | 72.9 | 64.6 | 20.9 | 686 | 1760 | 0 |
| PD-all-A1 | bare | 3.04 | 0.527 | 1.80 | 90.0 | 8.7 | 90.9 | 17.1 | 0.50 | 475 | 1096 | 72.9 | 41.7 | 17.6 | 484 | 1595 | 0 |

### Paired (95% bootstrap; * = CI excludes 0)

The matrix pairs every row against A1 on and X7R1 on. A bare row against a bare reference is a point difference only.

| comparison | pro | am2 | am | am2Stb | am2Unl | am2Cok | proUnl | onL50 | onLc90 | jFol | jW1st | jExcl | dwell |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1+antT on − A1 on | −0.08 [−0.14, −0.03]* | +0.000 | +0.00 | −2.0 [−2.8, −1.3]* | +2.0 [+1.3, +2.9]* | −5.2 [−8.3, −3.0]* | +1.2 [+0.6, +2.3]* | +45 [+20, +120]* | +112 [0, +250] | 0.0 | −21.9 [−33.3, −11.5]* | −3.2 [−10.2, +1.8] | −224 [−360, −111]* |
| A1 bare − A1 on | −0.25 [−0.97, +0.35] | +0.000 | +0.00 | −0.2 [−0.5, +0.3] | +0.2 [−0.3, +0.5] | 0.0 | +2.1 [+0.2, +5.1]* | +45 [0, +285]* | +188 [+21, +388]* | 0.0 | −22.9 [−35.4, −12.5]* | −3.5 [−10.8, +1.7] | −256 [−404, −134]* |
| X7R1 on − A1 on | +0.23 [−0.38, +0.89] | +0.166 [+0.043, +0.383]* | +0.51 [−0.39, +1.52] | +0.2 | −0.2 | +0.3 | +2.1 [−0.5, +6.1] | −180 [−210, −145]* | −152 [−389, +8] | 0.0 | +6.2 [−2.1, +14.6] | +7.5 [−7.8, +22.6] | −131 [−232, −39]* |
| O-TIL on − X7R1 on | +0.48 [−1.00, +2.27] | −0.472 [−0.689, −0.273]* | −0.26 [−1.34, +0.93] | +1.8 [+1.1, +2.8]* | −0.7 [−2.1, 0.0] | +1.6 [−2.8, +4.3] | −0.7 [−2.0, +0.9] | +310 [+265, +345]* | −166 [−386, +62] | +7.3 [+2.1, +13.5]* | +1.0 [−7.3, +10.4] | −5.4 [−23.0, +13.5] | −178 [−354, −30]* |
| O-TIL on − A1 on | +0.71 [−1.41, +3.16] | −0.305 [−0.495, −0.114]* | +0.26 [−0.54, +1.28] | +2.0 [+1.2, +3.1]* | −0.9 [−1.8, −0.4]* | +2.0 [−2.3, +4.5] | +1.5 [−2.4, +7.0] | +130 [+90, +170]* | −318 [−535, −154]* | +7.3 [+2.1, +13.5]* | +7.3 [−4.2, +19.8] | +2.1 [−14.3, +20.8] | −309 [−510, −139]* |
| O-land on − X7R1 on | −0.65 [−1.55, −0.11]* | −0.028 | +0.26 | +0.1 | −0.1 | +0.7 | +3.9 [−0.2, +10.6] | −15 | 0 | +19.8 [+8.3, +32.3]* | −33.3 [−47.9, −16.7]* | −21.1 [−41.3, −1.1]* | −222 [−494, +52] |
| O-lve on − X7R1 on | +0.85 [−0.23, +2.61] | −0.055 [−0.096, 0.000] | 0.00 | 0.0 | 0.0 | +0.7 | −4.2 [−10.9, 0.0]* | −15 | 0 | +19.8 [+8.3, +32.3]* | −37.5 [−51.0, −21.9]* | −25.9 [−44.4, −7.9]* | −284 [−547, −29]* |
| O-land/O-TIL on − X7R1 on | +0.06 [−1.10, +1.28] | −0.499 [−0.739, −0.273]* | −0.26 | +1.8 [+1.1, +2.8]* | −0.8 [−2.1, −0.1]* | +2.0 | −1.5 [−2.0, −1.2]* | +310* | −166 | +24.0 [+12.5, +35.4]* | −17.7 [−32.3, −3.1]* | −24.6 [−43.8, −5.9]* | −331 [−581, −96]* |
| PD-land on − X7R1 on | +1.06 [−0.12, +2.98] | +0.028 | −0.26 | +0.1 | −0.1 | 0.0 | −2.7 [−7.2, +0.1] | 0 | 0 | 0.0 | −2.1 [−5.2, 0.0] | −3.3 [−10.3, 0.0] | −24 [−47, −6]* |
| PD-all on − X7R1 on | −0.47 [−1.20, 0.00] | +0.028 | −0.26 | 0.0 | 0.0 | 0.0 | +3.2 [+0.1, +8.0]* | 0 | 0 | 0.0 | −2.1 [−5.2, 0.0] | −3.3 [−10.3, 0.0] | −18 [−60, +33] |

Measured paired half-widths on dev-jumps2: jExcl about ±6 (antT, A1 bare) to ±20 pt (oracles); dwell about ±97
(X7R1 vs A1), ±125 (antT), ±162 (O-TIL), ±259 (O-lve on), ±272 ms (O-land on).

### Idea 1, A1+antT: PASS on the kill rules; not Pareto-better than bare

| kill rule (dev, vs A1 on) | needs | A1 → A1+antT (on) | |
|---|---|---|---|
| jump wrong-first | ≥ 10 pt lower | 65.6 → 43.8: −21.9 [−33.3, −11.5]* | pass |
| am2 wrong/min | ≤ +0.1 | 0.499 → 0.499: +0.000 | pass (dev-amateur 1.54 = 1.54) |
| onset→L p90 (onLc90) | ≤ +200 ms | 908 → 1020: +112 [0, +250] | pass on the point; CI top crosses 200. Fixer's 2-arm run: +88 [0, +256]; pro.locked.mean +65 [+39, +96] |

- **Gains.** dwell −224*; pro wrong/min −0.08*, wrong s/min −0.14 [−0.41, −0.01]*; follow and null false unchanged.
  jExcl −3.2 n.s.: the gain is almost all continuation locks at the onset, as designed.
- **Costs the kill rules miss.** am2 stable −2.0*, unlocked +2.0*, cont.ok −5.2*; pro read stable −1.0 [−1.6, −0.4]*;
  proUnl +1.2*; onL50 +45*; dev-amateur stable −3.7 [−8.0, 0] (82.9 → 79.2), cont.ok −4.3 [−12.0, 0] (73.9 → 69.6),
  unlocked +3.7 [0, +7.8]. Cost3 (3·wrong-locked% + unlocked%): am2 12.3 → 14.3, am 27.5 → 31.2.
- **Against A1 bare** (point). antT on keeps bare's jump gain (wrong-first 43.8 vs 42.7, jExcl 18.2 vs 17.9, dwell 522
  vs 491, dw90 1595 both) and beats bare on onLc90 (1020 vs 1096) and proUnl (17.4 vs 18.2). It is worse on am2
  stability (stable 88.3 vs 90.0, unlocked 10.4 vs 8.7, cont.ok 85.7 vs 90.9) and pro wrong/min (3.11 vs 2.93). The
  Tentative hold is stickier than bare's own path to Locked.
- **Next.** One variant, `antT2`: clear the Tentative as soon as the normal lock rule (mass ≥ 0.6 at the filter top)
  would lock. *Hypothesis*, not a property: antT keeps the mass-word pick that bare turns off, so it differs from bare
  by more than the hold. Same three kill rules plus a guard: am2 unlocked ≤ +0.5 pt over A1 on. Report pro and onLc90
  without Idris 036 too (pending rerun below).

### Idea 2, gates in bare mode with jExcl and dwell: done; the gates change

Oracle jump headroom over X7R1 (on: paired vs X7R1 on; bare: point vs X7R1 bare = 40.6 / 17.4 / 418 / 1285):

| measure | O-land on | O-land bare | O-lve on | O-lve bare |
|---|---|---|---|---|
| wrong-first (pt) | −33.3* | −11.4 | −37.5* | −15.6 |
| jExcl (pt) | −21.1* | −10.6 | −25.9* | −14.7 |
| dwell mean (ms) | −222 [−494, +52] | −203 | −284* | −244 |
| dw90 (ms) | −330 [−1225, +475] | −460 | −555 [−1395, +290] | −565 |
| follow (pt) | +19.8* | +19.8 | +19.8* | +19.8 |

- Replicates Round 1's test-set shrink (72.9→41.7 on vs 45.8→35.4 bare): bare removes about two thirds of the
  wrong-first headroom (−33 → −11).
- Bare jExcl is about half of on-mode jExcl (50-57%). On-mode jExcl is 63-69% of on-mode wrong-first.
- Wrong-dwell keeps 86-91% of its headroom in bare: dwell is the robust jump metric. Follow does not depend on mode.
- O-land alone: one false null jump, 1 of 16 null readings (6.2 [0, +18.8], n.s.); veto brings it back to 0.

Real switches (M1/PD) against the oracle, share of the oracle's gain:

| switch / oracle | wrong-first on / bare | jExcl on / bare | dwell on / bare | follow |
|---|---|---|---|---|
| PD-land / O-land | 6% / 18% | 16% / 16% | 11% / 10% | 0% |
| PD-all / O-lve | 6% / 6% | 13% / 2% | 6% / 1% | 0% |

- PD-veto, PD-lost: wrong-first, jExcl, follow and null false exactly 0; dwell −5 to −7 ms on, −3 to −6 bare;
  PD-veto bare dw90 −45. PD-escape −1.0 / −2.6 / −10 (wrong-first / jExcl / dwell) on, 0 / 0 / −1 bare.
- **M1's kill (< 25% of the oracle's gain) still fires in every mode and metric** (PD captures 0-18%). Unchanged.
- Amateur oracle headroom on dev is small. O-lve vs X7R1: am2 −0.055 on and bare; dev-amateur 0.00 on, −0.25 bare;
  am precision +3.2 [−0.005, +8.4], n.s.; am Cost3 30.4 → 24.8; am unlocked +3.3* (a cost); pro wrong/min +0.85 on
  (n.s.), +1.08 bare (point). Round 1's −1.27/min (old amateur, 17 readings) does not reproduce at that size.
- Pro: O-land pro wrong/min −0.65*; O-lve proUnl −4.2*, pro cold −0.50*.

Gate changes (applied in round2.md):

- **Jumps are policy-side, not hearing-side.** O-TIL hears far better and scores X7R1's wrong-first (72.9 vs 71.9 on,
  42.7 vs 40.6 bare; jExcl 23.5 vs 28.9 n.s.). O-land on O-TIL reaches follow 97.9 and jExcl 4.3. The Round 1
  "missing piece is a model-side signal" stands only for amateur precision.
- **Jump primary metric**: bare-mode jExcl + wrong-dwell mean/p90 + follow% + null false%. On-mode wrong% only for the
  anticipation display policy.
- onset→L p90 = `pro.locked.common.p90`, compared within one run only.
- Final matrix `--modes on,bare` in both runs.

### Idea 3, O-TIL: #1 gate amateur clauses PASS (point estimates); pro clause PENDING

| round2.md #1 clause (vs X7R1) | needs | O-TIL | |
|---|---|---|---|
| dev-amateur2 v5 wrong/min | ≥ 0.15 better | 0.194 vs 0.666: −0.472 [−0.689, −0.273]* | pass |
| dev-amateur wrong/min | ≥ 0.15 better | on 1.80 vs 2.06: −0.26 [−1.34, +0.93]; bare 1.54 vs 2.57: −1.03 (point) | pass (point) |
| dev pro wrong/min without Idris 036 | ≤ X7R1 + 0.1 | **not in this run.** With Idris 036: 3.90 vs 3.41, +0.48 [−1.00, +2.27] | pending |

With Idris 036 the pro clause would fail. O-TIL's absolute CI low is 0.199/min (X7R1 0.650) and its pro wrong s/min is
lower (5.54 vs 6.53 X7R1, 8.18 A1; −0.99 [−1.85, −0.26]* vs X7R1), so the excess is likely one file. Rerun, dev only:

```
env RAYON_NUM_THREADS=2 S/heavy.sh unshare -rn W/qv-s123 bench-latency --run runs/kaggle-g/runs/g-b/avg --matrix \
  --sets dev-onset,dev-long2 --jobs 2 --modes on,bare --arms A1,A1+antT --post-arm X7R1=W/matrix/post/X7R1:1:0.854 \
  --post-arm O-TIL=W/otil/post/O-TIL:10:1.67 --only '!Idris_Abkar__Murattal/036' --pair X7R1 --out W/matrix/pro-noidris.json
```

Does O-TIL reach tilawa's own level? tilawa's figures are §2's test-set re-score, so compare moves relative to A1:

| measure | tilawa (test, vs A1) | O-TIL (dev, vs A1) | reaches it? |
|---|---|---|---|
| am2 wrong/min | 0.111 vs 0.235 (−53%) | 0.194 vs 0.499 (−61%) | yes |
| am2 wrong s/min | 0.493 vs 0.348 (worse) | 0.18 vs 0.71 (−74%) | yes, better |
| am2 stable | +8.4 pt | +2.0* | about 24% |
| am2 unlocked | −8.7 | −0.9* | about 10% |
| am2 cont.ok | +7.7 | +2.0 [−2.3, +4.5] | no |
| pro unlocked | 0.09 vs 4.9 | 17.6 vs 16.1 (worse) | no |
| pro stable | +4.8 | +3.0* | partly |
| pro cold wrong/start | 0.068 vs 0.220 (−69%) | 0.50 vs 0.75 (−33%) | partly |
| am2 cold wrong/start | n/a | 0.029 = A1 | no change |
| dev-amateur cold wrong/start | n/a | 0.167 vs 0.083 | worse |
| dev-amateur wrong/min, precision, Cost3 | n/a | 1.80 vs 1.54 (+0.26 [−0.54, +1.28]); 91.4 vs 94.1 (−2.7 [−7.9, +0.5]); 33.9 vs 27.5 | worse |

- **am2: the precision gap is acoustic**, and KD from tilawa is the lever: wrong/min and wrong seconds reach tilawa's
  level or beyond. **Not shown on dev-amateur** (about 10 verified readings), where O-TIL is worse than A1.
- **Stability, unlocked and cold start keep our values**: tracker policy (hold, margin, onset veto); ideas 4-6 come
  first for them. Both levers are real and separate.
- **Jumps**: O-TIL's wrong-first is no better than X7R1's in either mode. Its gains are follow +7.3* and dwell −178*
  vs X7R1, which points again at landing policy (idea 6).

### Caveats

- Dev CIs are indicative: am2 has 8 blocks; dev-jumps2 is 56 plans of two seen readers; dev pro is 6 files of 3 seen
  readers, with Idris 036 in every pro number above. Gates use point estimates.
- O-TIL is an upper bound twice over: data overlap (dev-amateur, dev-amateur2 are tlog; dev-long2 is zaib; all
  possibly in tilawa's training audio) and latency (released under our frame law, at least 20 ms after tilawa's own
  emission; onL50 560 ms is that release floor, not tilawa's).
- Timing/cost columns (`cost.*`) vary run to run; they are the only A1 values that differ from the pre-change build.
- `W/otil/bench.sh`, `W/review-b/run.sh`, `W/fix-b/shift.sh` call bench-latency without heavy.sh inside them; their
  outputs are sanity runs only and are not quoted here.
