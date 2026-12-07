COMPLETENESS CRITIQUE: latency plan and qv-nn trainer design (read-only; I checked a few claims against the repo, run configs and memory notes)

## A. Claims that rest on weak, confounded or forbidden evidence

1. **"Chunk 4 doubled wrong-place words"** drives the whole precision gate, but it is not a clean public result.
   - Source: memory note of 22 Nov ~09:30, measured with `qv listen --file --fast` on the 7 USER recordings, which are now off-limits.
   - Locked-out counts: P2@320 = 8, P3@320 = 11, P3@160 = 16.
   - "Doubled" compares two different models (P2 against P3). With the same model the rise is +45% (11 to 16), on n of about 10.
   - No public metric has been shown to detect a chunk-4 regression. G-B's own chunk-4 numbers (runs/kaggle-g/runs/g-b/chunk4.txt) are PER 60.60, head 27.9, against 60.58 / 29.3 at chunk 8, which is essentially equal.
   - G-B was trained with `--chunks 4,8 --lefts 8,16 --stream-only` (scripts/kaggle/run-g.sh:58), so chunk 4 is in its training distribution.
   - **Fix:** before X6, run the full P-gate on public data for G-B chunk 8 against chunk 4, both with the gate fixed. Use paired bootstrap CIs over scenario, amateur test, drift, and wrong-place-while-Locked on the long-form public sets (test2, test3, fresh, about 4 h).
   - If no public metric separates the two, the P-gate cannot protect anything. Build one (wrong-place-while-Locked per minute on test2, test3 and fresh) before training.

2. **A hidden precision factor: message cadence.**
   - Sender::block sends only the LAST changed pointer of each block, so a wrong state that is corrected inside the same block is never shown. That is an implicit 320 ms debounce.
   - bench-drift models the same thing: it emits at f%block == block-1.
   - Chunk 4 halved this debounce, which may be part of the reported regression. The plan's per-frame messages remove it completely.
   - quran-eg's forward-jump hold ("2 more reports") becomes 80 ms at per-frame cadence, so the guard effectively disappears.
   - **Fix:** on the same G-B chunk-8 posteriors, replay the tracker with block emission against per-frame emission and count wrong-place shown per minute and flips. This separates the cadence effect from the model effect. Convert every report-count rule to time before X9 and X10, not after.

3. **The "zero-training re-timing bound" is not a bound.**
   - Its 125 / 165 / 205 ms p50 assumes G-B spikes keep their frames when released early. But those spikes were computed with up to 280 ms of intra-chunk future context.
   - It also contradicts the plan's own "physical floor" of 145–165 ms at release, since 125 is below it.
   - **Fix:** use a real proxy. Shift-and-truncate G-B so each frame is the LAST frame of its chunk (phase 7, zero lookahead), which is X2. Report that as the R=0 estimate. Phase-7 frames occur in every training chunk, so this is in-distribution for G-B.
   - This "sliding-end chunk" evaluation (8x compute, still about 5% of a core) is also a deployable zero-training baseline that an FS model has to beat.

4. **The M1 comparator is too weak.**
   - M1 and X6 compare against chunk 8.
   - The free option is G-B at chunk 4 with the gate fixed: posterior p50 225 ms and Locked 235 ms. That is already trained, with no new code beyond the `>=`.
   - Against that, FS at R=1 gains about 35–70 ms p50, not 125–165.
   - **Fix:** the M1 go criterion should be "beats G-B chunk 4 (gate fixed) by at least 30 ms p50 on onset→Locked, AND beats it on the P-gate." Use one metric everywhere: onset→Locked.
   - Today the documents mix baselines. The trainer design says 305 / 225 (posterior-out). The plan says 325 / 235 (Locked). The X6 target is posterior ≤ 205.

5. **The 240 ms zaib timestamp bias** comes from one reciter (Abdal), post-silence onsets only, with an energy-onset detector. A breath or hamza onset fires early and inflates the bias.
   - All "continuous word" numbers (776 words, 325 → ≤200) depend on it.
   - **Fix:** re-estimate per reciter, including the 3 EveryAyah reciters, with a second onset detector (spectral flux). Report the bias spread.
   - Treat continuous-word results as secondary until the bias is stable within ±40 ms across reciters.

6. **p90 figures have very small samples.** n = 237 onsets from 7 recordings, all professional, so p90 rests on about 24 tail events. Report bootstrap CIs on p50 and p90. Without them, "p90 ≤ 550" cannot be distinguished from 633. Amateur first-unit deletion is 35%, against 25% for professionals, and there is no amateur latency truth at all.

7. **Numbers that are unverified or conflict between the documents:**
   - Per-frame runtime: 0.2–0.35 ms (BF16, trainer design) against 1.5–2 ms (f32, plan). Both are fine for latency, but M1 is f32 while "inference uses identical BF16 weights", so M1's deploy must stay f32 or the parity claim breaks.
   - Trainer throughput of 150–520x real time and the M1 run lengths of 25–40 min are extrapolated from hot-cache GEMM microbenchmarks. Nothing has been measured for small-m GEMMs, attention, LayerNorm, the optimizer or the loader.
   - Peak RAM of 0.9 GB at 12k frames is an estimate; Burn needed 4.1 GB at 16k.
   - The two TCP_NODELAY verdicts conflict (14% stalls against 0).
   - Capture at a 256 quantum is unverified. A PipeWire quantum is graph-wide, and the cpal-timestamp lag excludes USB/ADC buffering.
   - Display entry of 600 → 290 ms is an estimate. X3 replays qv-motion, not quran-eg's motion.rs, and the claimed 0.0001-word match is unverified here.
   - Gradient-check tolerance is <1e-7 in the trainer design but <1e-3 in the plan.
   - The pipeline document's "CTC spike ≈80 ms" contradicts the measured median of 40 ms.
   - The data document says output frame k reads fbank 4k..4k+7. The code says 4k..4k+6.
   - DESIGN §2.5's "5 fbank frames of tail" is stale.

8. **KD from G-B cannot reduce first-unit deletions below the teacher's.** G-B itself deletes 25% of them. X7's success criterion ("≥15% fewer wrong-locked OR deletions") is therefore over-optimistic on the deletion side. KD can only preserve precision under less context.

## B. Measured latency sources the plan does not address

1. **The tracker tail on deleted first units: the largest p90 contributor.**
   - The 48 of 225 onsets with no first-unit spike lock at p50 420 / p90 1262 ms, against 345 / 505.
   - There are also 6 of 177 tracker holds of about 600 ms extra (for example 67:13:6, 1.36 s after a spike at +0.05 s).
   - The plan sends this only to model work that is conditional (X4, X8), and keeps the tracker "unchanged".
   - **Fix (new experiment XT, offline, about 1 day, no training):**
     - On G-B posteriors, for each deleted-first-unit onset, measure when the 2nd and 3rd units spike against the lock.
     - If they spike early, the lock delay comes from the HMM, not the model.
     - Then give the post-pause word-initial unit a skip arc whose probability is the measured deletion rate (25%, or 35% for amateurs). That is a calibrated probability, not a guess. Check first how the existing "free opt skips" behave there.
     - Score on onset→Locked p90 and wrong-locked.

2. **Output-frame quantization (mean 20 ms).**
   - The trainer design proposes polyphase streams (§15); the plan drops "staggered streams". This needs a decision.
   - With per-frame cost at 0.2–2 ms, two phases are cheap, and polyphase is the only remaining framing lever.
   - Make it an offline experiment: G-B on 20 ms-shifted inputs, then merge the posteriors.

3. **Where the lookahead R sits.**
   - Putting R only in post block 0 lets just 3 of 12 blocks see the future. The total lookahead R stays the same if it is placed in an earlier single layer instead (pre block 0, or a right tap in the frontend conv2 or a depthwise conv), with the later layers running R behind.
   - **Fix:** add an arm to X6 that places R at the input or pre-0. The latency is identical and recognition is likely better.

4. **The mass_word display rule** (about 200 ms at word onsets in continuous speech) is kept unchanged, yet continuous-word Locked p90 is 120 ms above the spike. Confirm which word the latency harness scores: the displayed (mass) word or the top position's word.

5. **Level match and VAD (10 s windows) arming the onset jump.** These are not in the budget and not measured. Add the time from onset to onset-jump firing to the harness.

## C. What would make M1 fail, with fixes

1. **The loss port is under-scoped.**
   - G-B was trained with `--pause-blank 1.0,4 --edge-pause 0.5,300` (run-g.sh:56).
   - That logic lives in train.rs:641-821 (`own_ctc`, `align`, Batch::clips, loss_from, blank ranges), not in ctc.rs.
   - Dropping it brings back the pause run-ahead that run F fixed.
   - **Fix:** port train.rs's loss assembly and Batch fields explicitly as part of M0. Add a parity test of the per-item loss and gradient against a Burn dump for strict, clip, pause and free-edge items.

2. **Warm-start shock.**
   - Nine blocks lose bidirectional intra-chunk attention at the same time. The U-Net shift also changes the merge input alignment: the odd/even frames see a different "up" row than G-B was trained on.
   - 3000 steps × 12k frames (about 100 h of audio) may not recover.
   - **Fix:**
     - Run a staged curriculum (chunk 4 → 2 → banded) with dev PER checkpoints every 500 steps.
     - Keep the aligned U-Net arm next to the shift arm so the two effects are separated.
     - Turn KD on from step 0. It is the cheapest stabiliser, and the teacher costs about 0.33x compute.

3. **The P-gate is blind** (A1). Without a public discriminating metric, M1 can "pass" and still regress live.

4. **The dependency boundary is not decided.**
   - qv-data reuses data.rs, which pulls in qv-audio: rustfft, memmap2, half, serde_json, bytemuck and symphonia.
   - The `.bpk` → `.qvw` converter links Burn.
   - The user asked for no framework. Decide explicitly whether these deps are acceptable:
     - mmap can become std File reads (pread) plus an own f16→f32 conversion;
     - symphonia is needed only for prep;
     - the own FFT must match the existing f16 shards within f16 epsilon.
   - Burn's .bpk format would need an own reader to avoid Burn entirely.
   - Otherwise state that the converter is a one-off and that from-scratch training (X13) is the Burn-free fallback.

5. **Throughput and RAM are unmeasured.**
   - The M0 gate (≥50x real time, ≤3 GB RSS) is right, but the M1 schedule assumes 150x+.
   - With about 5 GB free and the 25 GB feats-c mmapped, measure RSS including page-cache pressure.
   - Keep the loader benchmark first in M0, since augmentation through fbank_power FFTs was never needed at 300x.

6. **Bit-exact invariance claims** (stream equals batch, 1 thread equals 6) hold per ISA only, because AVX-512, AVX2 and portable sum in different orders. Gate them per ISA, and the WASM/portable path within a tolerance.

7. **A causal CTC moves its spikes.** Without intra-chunk future context the model will defer emissions, as the phase-0 pile-up already shows (evidence at a chunk's end is deferred). Expect +40–80 ms of spike delay, not 0–40.
   - **Fix:** take R's prior and the expected delay from the sliding-end proxy (A3), which measures G-B's emission at zero lookahead directly, and set the X6 target from it rather than from the re-timing bound.

## D. Recommended reordering

1. X0 harness, with CIs and an onset-jump timing column.
2. X1 gate fix.
3. New: the public P-gate discrimination check on G-B chunk 8 against chunk 4.
4. New: the cadence-isolation replay (A2).
5. New: the sliding-end chunk proxy and runtime baseline (A3).
6. New: XT, the tracker skip-arc experiment (B1).
7. X3 display replay.
8. Then M0/M1, with the comparator set to G-B chunk 4 with the gate fixed, the lookahead-placement arm, KD from step 0, and the train.rs loss port.

Steps 1–7 are all public-data measurements or offline replays on existing posteriors, with no training. They decide whether FS training is worth it before 1–2 weeks go into the trainer.

## Files checked

- /home/q4t/Code/rust/quran-voice/scripts/kaggle/run-g.sh (G-B flags, lines 54-58)
- /home/q4t/Code/rust/quran-voice/runs/kaggle-g/runs/g-b/{chunk4.txt,base.txt,base-4.txt}
- /home/q4t/Code/rust/quran-voice/crates/qv/src/train.rs:641-821 (loss assembly that must be ported)
- /home/q4t/Code/rust/quran-voice/crates/qv-model/src/ctc.rs
- /home/q4t/Code/rust/quran-voice/crates/qv-audio/Cargo.toml (deps of the reused loader)
- /home/q4t/.claude/projects/-home-q4t-Code/memory/quran-voice-project.md (22 Nov 09:30 entry: source of the chunk-4 claim, user recordings)