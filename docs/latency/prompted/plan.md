# Prompted model: plan

Inputs: decoding.md (B), verifier.md (A), conditioned.md (C), all in this directory.
Judges ranked B first (7.1 / 7.43 / 7.1), then A, then C. This plan takes B's order of work
(oracle bound first, then zero training, then a frozen-trunk head) and adds A's garbage veto,
on-policy logs and `.hid` replay, and C's mass-conserving set correction, coverage at −0.5 s,
control splices and swap trick.

## 0. Target

X7R1 passes every P-gate check except wrong place (scores.md:250, 277):

| check | X7R1 | gate | needed |
|---|---|---|---|
| long wrong/min | 0.321 | ≤ 0.266 | −0.055 |
| long far/min | 0.076–0.101 (trained arms) | ≤ 0.063 | −0.013 to −0.038 |
| amateur wrong/min | 2.63 | ≤ 1.56 | −1.07 |

The prompted line exists to close these three numbers without moving anything else.
Abdal exact, dev PER, posterior del% and the prompt-free cold path must stay at X7R1's values.
They do by construction while the trunk is frozen.

## 1. Recommended design: PD, prompted decoding over a hypothesis set

- **Trunk:** X7R1, frozen and text-blind. p0 is bit-identical, and so is the CTC row fed to
  `step::dense`, which stays class-only SIMD.
- **Hypothesis set H(t)** is built in a new `qv-track/src/hyp.rs`, shared by tracker, oracle and trainer.
  - Inputs: tracker state after frame f−1 (f = t−R) and chain data only.
  - Window per hypothesis: anchor plus L=12 chain positions (unit, alt, opt, word/ayah start, wasl, madd, hold).
  - Members: CONT at top; skip word w+2, w+3; repeat w, back w−1; restart vs(v); next/skip ayah
    vs(v+1), vs(v+2) in wasl and pause start forms; back vs(v−1..v−3); ≤4 `slide_edges` twins;
    ≤4 `Pointer.alts`/equivalents; formulas only when Paused at an ayah end; top 4 `jumps()`
    landings only at onset or Searching.
  - Dedup by `context_hashes`. Identical text gets one score and is reported "equivalent".
  - Size: K ≤ 24 when Locked, ≤ 40 at onset or Searching. A true cold start gives H = ∅, which
    leaves exactly X7R1.
- **Scorer S1, zero training.** Incremental prefix-CTC per hypothesis over a 25-frame window.
  - Free start, free end, first unit deletable at log 0.5.
  - Filler F = Σ log max(p_blank, max_u p_u).
  - Outputs LLR_k = (S_k − F)/W and the best end offset o_k.
  - Offline twin and unit test: `align::score_units` / `check::edit_gains`.
- **Scorer S2, trained (§4).** S1's LLR plus a learned term over the frozen pre-head row z_t
  (stream.rs:197-208): e = log p(u) + q_t·P_k/8 with q_t = W_q z_t ∈ R^64, plus a garbage logit.
  - P_k = LN(DwConv3(Linear(tokens→64))), cached per anchor.
  - About 20–65k parameters. Zero-init, so S2 at step 0 equals S1.
- **Tracker uses.** None of these multiplies into the dense alpha. Each sits behind its own
  `QV_X_HYP_*` switch and is scored separately.
  1. **Landing.** At onset or while Searching, land' = (1−μ)·land + μ·Σ softmax(λ·LLR_k + log prior_k)·δ(a_k+o_k).
     - Landing at anchor plus offset turns a deleted first unit into an on-time lock.
     - λ ≤ λ_max, which comes from O-wrong.
  2. **Lock gate / veto.**
     - Locked becomes Tentative if a distinct-text h beats top by τ_v for 3 decisions (A).
     - The garbage veto (A): no hypothesis beats F by τ_g for 1 s, so top is capped at Tentative.
       This is the main amateur lever.
  3. **Null escape (C).** A 1 s accumulator of log-odds(garbage) above θ sets lt = 0.05 for 10
     frames. It only pushes mass out; landing still needs p0 evidence.
  4. **Set correction (C's T1, S2 only, after M1).** Every 4 frames, a mass-conserving
     redistribution inside the set: m = clip(exp(β·LLR), e^±2), rescaled so that Σ_H is unchanged.
     It is a sparse post-step correction, so dense stays class-only.
- **Deferred (M4, conditional on O-emit):** C's T2, p_c over the exact() window,
  mass-renormalised to p0. It needs a wrong-prompt control.
- **Integration advantage:** S1 reads only posteriors, so it runs on A1 and on the current Burn
  FastStream listener (listen.rs:441) without waiting for a qv-nn listener. S2 waits for X9.

## 2. Decisive first experiment, E0: no training, existing harness

Inputs: X7R1's existing post-dirs (onset, long, amateur) and A1 c8 rows. About 2–3 engineering
days, plus one matrix replay after the user's hardware measurements are done.

**(a) Cause breakdown**, new `latency_cause.rs` over the latency_prec episodes for X7R1 and A1,
long and amateur. One cause per episode: adjacent ayah ahead/behind; same ayah >1 word off;
slide twin or equal context; ≤2 s after a jump; running ahead; other.

**(b) Coverage**: truth word ±1 ∈ H, sampled at episode start **and 0.5 s before it** (before the
wrong lock anchors the set). Also the share of episodes where truth text ≠ shown text over the
last 12 units.

**(c) Oracle arms** via `Src::Oracle` in latency_matrix (replay X7R1 .logp through Follow, with
test-only hooks `set_landing`, `set_lock_veto`, `set_escape`).
- Truth comes from word identity only: zaib stamps shifted −0.24 s, ayah level for EveryAyah and
  amateur.
- Oracles fire only on tracker-detected events (its own onset / Searching / Locked transitions),
  never on truth timing, so they stay causal.

| arm | action | bounds |
|---|---|---|
| O-land | all landing mass to the true word start | any landing fix |
| O-set | O-land only if truth ∈ H | generator coverage |
| O-veto | Locked → Tentative when top wrong and truth ∈ H | perfect lock gate |
| O-escape | top wrong and truth ∉ H: lt = 0.05 for 10 frames | perfect null escape |
| O-emit | at the tracker's onset, 0.5·onehot(expected first unit), 6 frames | in-encoder prompting |
| O-wrong | O-land/O-emit fed the strongest distractor in H | harm, λ_max |

- Run with `--sets onset,long,amateur --modes on,bare`, arms A1, X7R1 and the O-*, paired
  bootstrap against A1 and X7R1.
- Columns: on→L p50/p90 and .common p90; cold mean/p90; long wrong/min and far/min; amateur
  wrong/min; `locked.miss%` (this is the tracker-level deletion; no new trk-del is needed);
  land-ok%; cover%; cost.tracker_ms/s.

**Decision rules**
- **Kill the prompted line for tracking** if O-land+O-veto+O-escape together leave long > 0.266
  or amateur > 1.56. The errors are then timing or emission errors; go to the scores.md §7.6
  lock-evidence path. At most, keep the mistake head as an offline checker.
- **Fix hyp.rs before M1** if cover% at −0.5 s is < 60%, or if O-set gets < 50% of O-land's gain.
- **λ_max** is the largest weight at which O-wrong raises long wrong/min by ≤ 0.01.
- **M4 is dead** if O-emit does not cut locked.miss% / on→L p90 beyond O-land.
- Read the cause table: adjacent-ayah dominated → landing and lock gate; amateur "other" or
  garbage dominated → the garbage veto is the lever.

## 3. Milestones

Every arm is scored on the matrix once, after tuning on dev (feats-tlog-dev plus EveryAyah
held-out dev, never the scoreboard sets). Full P-gate: scenario/amateur/single WL ≤ 6.0/31.0/14.3;
long ≤ 0.266, far ≤ 0.063, amateur ≤ 1.56; Abdal ≥ 93.67, PER ≤ 61.92, dev deletion ≤ 26.6.

| M | content | eng | success | kill |
|---|---|---|---|---|
| M0 | E0 above | 2–3 d | O-* clear the gates, cover ≥ 60% | §2 rules |
| M1 | S1 + landing + lock gate + garbage veto; arms PD-X7R1 and PD-A1 (control) | 4–6 d | full P-gate, on→L p50 ≤ 230 and p90 ≤ 490, cold mean ≤ 2364, flips ≤ X7R1 + 0.5/min, veto.wrong% ≤ 1 | < 25% of O-set's gain on the failing check |
| M2 | S2 head on frozen trunk (§4) + T1 set correction | 8–10 d, ≈4 CPU h | as M1, plus ≥ 50% of O-set's gain on any check M1 missed, at ≤ +3 ms/s | < 25% of O-set's gain after 3 runs |
| M3 | mistake output (§5), off by default | 3–4 d | word-level precision ≥ 90% at ≤ 0.2 FA/min | FA/min > 0.5 on pro long |
| M4 | conditional: p_c over the exact() window (C's T2) or prompt K/V in block `at` | 4–6 d | locked.miss% and on→L p90 improve against O-wrong control, P-gate on p0 unchanged | wrong-prompt control raises wrong/min > 0.01 |

- M1 ships on its own: Abdal and PER are X7R1's, and it can also run on the Burn listener.
- Plumbing: `--post-arm NAME=DIR:R:STEP_MS` gets a suffix `hyp=S1|S2:HEAD`; nn-post `--hidden`
  writes `.hid` (192 × f16 per frame). With the trunk frozen, `.hid` replay plus a closed-loop head
  is exact, so no interleaved Stream source is needed. bench_feed gets `QV_BENCH_HYP`.
- New matrix columns: hyp.acc%, cover%, land-ok%, veto/min, veto.wrong%, escapes/min, null.fa/min.

## 4. Training data and negatives (S2)

- **Data:** the X6 corpus only (nn_data.rs dirs and exclusions, 570.8 h public), with a 100 h
  subset for the head.
  - Never feats-user-*, feats-xp-train, runs/personal* or ~/.local/share/quran-eg/recordings.
  - Trainer is qv-nn std-only on CPU: no Burn, no GPU, 0 Kaggle hours.
- **Labels:** a new `qv nn-align` runs X7R1 nn-post, then `align::viterbi` over the utterance's
  chain positions.
  - It gives per-frame chain position, word boundaries and onset frames, with a ±2-frame
    don't-care band at boundaries.
  - (surah, ayah) and a pos vector are threaded from data.rs Item.key into the qv-nn Item (batch.rs).
  - Sidecars are ref.json-derived and stay local. Any Kaggle run rebuilds them in-session after
    `qv ref --from-api` (run-g.sh:183; run-gpu.sh does not exist).
- **Hypothesis sets are on-policy:** run the real tracker over mixed readings and log H(t) at
  decision frames, about 2M decisions.
  - Decision frames: onsets, word starts, 4 random frames per utterance.
  - Then one DAgger round with the head in the loop (+1.5 h).
  - Sets are not simulated (C's weakness).
- **Label rule:** match if within 1 unit in the same word, or if the context hash is equal;
  2–3 units off is ignored; anything else is a mismatch. Add a "none" label when truth ∉ H.
- **Negatives, text side on correct audio:** adjacent ayah at real joins; filter modes and
  `jumps()` samples; slide twins after divergence (×3 weight); word ±1/+2; ayah start.
  - 20% of examples have a perturbed top with truth still in H; 10% drop truth (label none).
- **Positives, audio side:** fbank-row splices with a 2-row crossfade at energy minima, then
  re-encoded with the frozen trunk (the 64-frame band leaks across the seam).

| splice | true label |
|---|---|
| cut w+1 | skip word, ws(w+2) |
| duplicate w | repeat, ws(w) |
| append ayah-start rows | restart, vs(v) |
| join v to v+2, same reciter | skip ayah, vs(v+2) |
| run end to twin continuation, same reciter | slide twin |
| rejoin unedited / same-text donor (≥ 30%) | control, CONT |

- **Garbage:** tlog "other speech" lead-ins, noise, mumble, pauses.
- **In-word variants** (mistake head only, never the pointer). Applied to words w and w+1 when
  Locked with c ≥ 0.8, ≤ 8 edits per word.
  - Edits: twin_table plus H/h, th/s, E/', D/Z, D/z, g/kh; a/i/u swaps; short↔long; one dropped
    or added unit; a dropped N.
  - C's swap trick: correct audio of T shown with base = edit(T) and variant = T is a positive,
    and the reverse is a negative.
  - The confusion weights come from X7R1 greedy output on **public dev reciters disjoint from
    every mistake bench** (this fixes C's leakage).
  - No madd, shadda or ghunnah length: span_units merges repeats.
- **Loss:** CE over H ∪ {none} on LLR at decision frames + 0.2 slot CTC/CE + 0.5 garbage/blank
  masked CE + 0.5 onset CE. Per-type calibration is fitted on held-out public data.
- **New qv-nn ops:** a prefix-CTC op over per-hypothesis slots with free start and end, plus its
  backward and a gradient check. Everything else exists (Linear, LN, DwConv, GEMM A·Bᵀ, CE). No
  cross-attention.

## 5. Mistake detection without labelled mistakes

The mistake output is separate and never moves the pointer.
- It fires at word exit only, when Locked with c ≥ 0.8 for the whole word, no veto, and the
  variant or edit hypothesis held its margin over base for ≥ 0.3 s; at most one flag per word.
- Trust: word-level flags (skip, repeat, restart, slide) at ≥ 90% precision and ≤ 0.2 FA/min.
- Letter and vowel flags show only as "check this word", at ≤ 1 FA per 1000 correct words, off by
  default.

Benches (all public, held-out reciters):
- **Splice bench** (errbench extended): skip word or ayah, repeat, restart, slide, far jump, each
  with null-splice controls. Baselines are errbench 93/62/48% and bench-slides 80/60/0.
- **False alarms** per minute and per 1000 words on correct pro long audio and on verified-good
  amateur clips. This is the primary trust number.
- **Natural wrong-ayah:** tlog clips that latency_verify Whole+Consensus files nearer a
  neighbouring ayah (the 44 test / 11 dev of scores.md §7.7), with the tracker primed at the filed
  ayah. Reported as agreement/AUC, not accuracy, because it is partly circular with X7R1 evidence.
- **RetaSy** bad/good clip AUC, against 0.72.
- **Letter proxy:** swap-trick and unit-segment splices against same-unit controls, reported as
  proxy recall only.
- Not measurable: real learner recall for letters and harakat, madd/shadda/ghunnah length, and
  makhraj or tajweed quality. Never claimed.

## 6. Runtime cost (per audio second, under bench load)

| part | ms/s |
|---|---|
| X7R1 trunk (unchanged) | 43.2 |
| hyp.rs + S1 prefix-CTC, K ≤ 40 | 0.5–1.5 |
| S2 head (frame side + slots + amortised prompt encode) | ≤ 3 |
| extra exact() redo at onsets (≤ 768 positions) | p99 term, bench it |
| **total M1 / M2** | ≈ 44.7 / ≈ 47, budget 48.9 |

- Near idle: 27–35 ms/s.
- New-prompt encodes are capped at 6 per frame to protect step p99 (≤ 2.53 ms today).
- M1 on A1 adds only the S1 row.

## 7. Risks and mitigations

| risk | mitigation |
|---|---|
| Wrong place is timing, not choice (R0 < R1 < R2) | E0 kill rule on O-land + O-veto + O-escape |
| Double counting the same posteriors | no alpha multiply in M1; T1 mass-conserving and λ ≤ λ_max; O-wrong control |
| Lock gate or veto costs on→L p90 / cold / Abdal | separate switches, scored separately; veto.wrong% ≤ 1 |
| Prompt-biased metrics inflate trivially | posterior del% stays p0; use locked.miss%, land-ok% and wrong-prompt controls |
| Null/garbage calibration (≈25% train vs a few % run) | per-type calibration on held-out dev; θ tuned on dev replays only |
| Identical mutashabihat text | merged, reported "equivalent"; caps coverage by design |
| Splice seams become cues | ≥ 30% control splices, crossfade at energy minima |
| Train/run hypothesis shift | on-policy sets plus one DAgger round |
| Amateur gate rests on 17 readings | report the CI; tune never on it; one scored run |
| Truth approximate (zaib +240 ms, ayah-level elsewhere) | identity-only oracles, event-triggered; ±2-frame don't-care |
| Head tied to the X7R1 hidden space | M1 has no hidden dependency; S2 retrain ≈ 4 CPU h per trunk |
| Data hygiene | alignments, sets and confusion tables stay local; in-session rebuild on Kaggle |
| CPU budget at 43–52 measured | M1 ≤ 1.5 ms/s; S2 gated at ≤ +3 ms/s; C2/M4 waits for the BF16 GEMV |

## 8. Constraint added 27 Nov (user): respectful synthetic audio — supersedes §4/§5 splice rows

Intentionally producing a mistaken recitation is not acceptable, least of all one that changes the meaning. Every
synthetic splice (benches, negatives, augmentation):
- uses **whole ayahs only** (each piece starts at an ayah start and ends at its end; never cut mid-ayah, never attach
  part of one ayah to another), with a **real pause ≥ 1 s at every join** (separate recitations, never wasl across it);
- keeps only ayah-level jumps: skip ayah(s), repeat an ayah from its start, back one ayah, similar ayah as a whole ayah,
  far jump to an ayah start; prefer same surah / neighbouring passages / mutashabihat, avoid jarring pairings;
- drops "cut w+1", "duplicate w", "run end to twin continuation" and every word-level splice in §4, and never
  synthesizes audio of mispronunciations or letter mistakes;
- stays local (never played, published or uploaded).
Text-only in-word variants (internal negative labels on correct audio, §4 "in-word variants") are ON HOLD until the
user confirms they are acceptable; until then M3 covers ayah-level jumps only.

**Update 27 Nov (user):** text-only in-word variants are allowed (internal negative labels on correct audio; still never
mistaken audio), so §4 "in-word variants" is off hold. New requirement: an explicit **lost / unsure** outcome — when no
hypothesis matches (garbage veto, null escape), the tracker reports "lost" (or "mistake" when a text variant / ayah-level
jump wins) instead of continuing on a wrong path; "I don't know" is preferred to a guess. Training uses the text variants
and the respectful whole-ayah jumps as "do not continue this way" examples. Scoring: reading-phase wrong locks weigh ~3x
abstain time (unlocked / lost) in the composite; report lost% and selective precision (accuracy when Locked).
