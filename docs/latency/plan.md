# Latency-first plan for quran-voice: an own, framework-free, frame-synchronous model

## 0. Summary

Today, a word onset after a pause takes p50 365 ms and p90 713 ms to reach a Locked pointer (chunk 8, live, measured on 237 public post-silence onsets). About 40% of that is the in-chunk wait (mean 159 ms) and 10% is a 40 ms step-gate off-by-one. The rest is 85 ms of fixed framing plus a spike-delay tail. That tail comes from first units that are deleted or late (median 40 ms, mean 149 ms). The tracker adds nothing: lock minus spike is p50 0 ms.

On top of that, quran-eg's glide adds roughly 225–400 ms before the dot enters a word. Neither number includes capture (25–45 ms).

The plan:
- Fix the gate now.
- Replace the chunked encoder with a **frame-synchronous causal encoder** that releases every 40 ms frame at a fixed delay. It has one bounded lookahead of R ≤ 1–2 frames and per-frame pointer messages.
- Train it with an **own dependency-free Rust trainer**, warm-started from G-B and distilled from G-B.
- Make the display snap on evidence instead of gliding.

Targets for onset to Locked:
- Post-silence onsets: about 190 ms p50 and 550 ms or less p90.
- Continuous words: about 190 ms p50, down from 325.
- On screen, word entry drops from about 600 ms to about 290 ms after the sound.

Each step is gated on precision on public data: no more wrong-place words than chunk 8. Chunk 4 already showed that a latency gain is worthless if it costs precision.

## 1. Target model: "FS-Conformer" (own crate, no Burn, no ML framework)

**Frame rate:** keep 40 ms output frames (25 Hz). A 20 ms grid was rejected: it gains about 10 ms, costs 1.6x training compute and needs a re-prep.

**Front end:**
- Keep the Kaldi 80-bin Povey fbank (25 ms window, 10 ms hop) and the two 3x3 stride-2 convs. This keeps every existing f16 shard valid and lets us warm-start.
- Run it incrementally from a 7-row fbank ring, instead of recomputing a 35-row window each step.
- Replace rustfft with an own 512-point real FFT. This is for the no-dependency goal, not for latency. The asymmetric window was rejected: it saves about 3 ms.
- Training augmentation: a random 0–3 fbank-row start offset. It is free, and spike timing is phase-sensitive by 100–230 ms in its tail.

**Encoder:** the same 12 Macaron-Conformer blocks, d=192, 4 heads, k=15 causal depthwise, about 10.6 M parameters. Keeping the shapes means G-B weights load directly. Changes from today:
1. **Attention is a banded causal mask**, keys in [q−W, q], with W = 64 frames (2.56 s) at 40 ms and 32 at 80 ms. There are no chunks and no chunk draws in training, so training runs exactly the runtime graph and the train/runtime mismatch disappears.
2. **One bounded lookahead, R frames, only in the first post block.** Its keys and values come from the merge output, which is final when written, so they go into the KV ring with no recompute. Posts 2–3 and the head run R frames behind. Total lookahead is therefore exactly R; it does not compound over layers.
   - Train with R drawn from {0, 1, 2} on each step, so one set of weights serves every R.
   - Default runtime R=1. The measured bound says R=0 and R=1 land about 20–40 ms apart (spikes shift), so pick R from the sweep (X6).
3. **Causal U-Net shift.** Pooled row j = mean(2j, 2j+1) becomes available at frame 2j+1 and feeds frames 2j+1 and 2j+2, instead of 2j and 2j+1. The inner 6 blocks run on every second frame, and there is no extra wait. If this hurts, drop the U-Net (X11).
4. Conv modules and RoPE are unchanged; they were already strictly causal.

**Release law:** frame f is out at its nominal end + 45 ms + 40·R, the same for every frame. There is no chunk phase, so no in-chunk wait and no chunk-boundary deferral (today a deferred spike costs +320 ms, on 5–8% of spikes). Every message carries the audio time of its evidence, which removes the need to guess a lead.

**Head:** a single CTC head with 36 classes (blank plus 35 units). The following were all rejected as heads: a word-start head, two blanks, a separate VAD head, an early speculative head, and a text-conditioned verifier. The verifier is kept only as a conditional later experiment (X12).

**Objective**, added in stages, each kept only if its A/B passes:
- a. **Plain CTC** with the banded mask. Use the own f64 forward-backward already in `crates/qv-model/src/ctc.rs`; the gradient is softmax minus gamma.
- b. **Distillation from a frozen G-B teacher at chunk 8**, with a KL weight around 0.5 that is causal-shift-tolerant. Student frame f is matched to the best teacher frame in [f−2, f]. The student may lag the teacher but never lead it; leading would train anticipation, which is the "ahead" or wrong-place failure. The gradient is p_s − p_t. Do not pool over the teacher's chunk.
- c. **Narrow onset cross-entropy**, weight about 0.1, kept only if the probe in X4 passes. It applies only to the first unit after a pause that the loader inserts. Its target frame is the first frame whose window holds 80–120 ms of the unit. The onset is taken from the loader's own pause end plus the clean clip's energy onset, with no Viterbi and no zaib timestamps; those timestamps are about 240 ms late. Never target a frame with less than 80 ms of the unit, because that would be guessing.
- **Not ported:** the delay penalty, the bounded delay window, the non-blank bonus, weighted onset CTC with a peak hinge, Ar-CTC landmarks, and the chunk-quantised penalty. All of these failed or were refuted.

**Optimizer:** own AdamW (β 0.9 / 0.999, ε 1e-5, decoupled weight decay 1e-2, per-tensor clip at 5), with the existing own warmup plus cosine schedule. Precision is f32 with f64 CTC. bf16 activations come later and only if RAM binds; they are a memory measure, not a latency lever.

**Runtime cost:** a t=1 GEMV step is weight-bandwidth-bound at about 1.5–2 ms per frame, about 5% of one 7600X core at 25 Hz. The tracker adds 0.32 ms per frame. Compute is not on the critical path, so the AVX-512 BF16/VNNI kernels are optional throughput work, not a latency item.

**Encoder A/B (optional):** a minGRU/LRU recurrent encoder with the same single input lookahead. The gain comes from being frame-synchronous, not from the recurrence, so this runs only as a small equal-data A/B (X11).

## 2. Own trainer: the `qv-nn` crate, std only

- **Tensors:** flat f32 row-major arrays with an arena; no autograd framework, only hand-written forward and backward per layer.
- **GEMM:** reuse and extend the packed 4x16 FMA kernels in `crates/qv-model/src/kernels.rs`. Add A^T·B and A·B^T variants and a runtime AVX-512 f32 dispatch; today the dispatch is AVX2-only.
- **Ops**, forward and backward: im2col conv2d, Linear, LayerNorm, GELU (erf), SiLU, GLU, causal depthwise conv1d, banded RoPE attention (O(T·W), plus R future keys in one block), avg-pool and shifted upsample, concat, log-softmax, dropout with an own seeded RNG, KL, masked CE.
- **Threads:** scoped std threads, 4–6 of them, parallel over batch items and GEMM panels.
- **Reused own code:** CTC (`ctc.rs`), the data Corpus, Loader, mixing, augmentation and SpecAugment (`crates/qv/src/data.rs`), the f16 shards (`crates/qv-audio/src/store.rs`), the LR schedule, and `qv-track` align for labels.
- **Weights:** an own flat format, a header plus named f32 tensors. Write a one-time `.bpk` to own-format converter inside the old workspace, which still has Burn, and run it once on G-B avg and v5. After that nothing new links Burn. Checkpoint averaging becomes a loop over flat tensors.
- **Gates before any real run:**
  - every op passes a central-difference gradient check (relative error < 1e-3);
  - the forward pass with G-B weights and a chunk-8 mask matches FastStream to 1e-4 on Abdal posteriors;
  - throughput at 12k fbank frames is at least 50x realtime (Burn CPU was 53x), with peak RSS at most 3 GB.

## 3. System changes (listener and app)

Each item is listed with what it is worth.
1. **Step gate fix:** change `out_frames(rows) > done + CHUNK` to `>=`, keeping the rows condition. Locations: `crates/qv/src/listen.rs:512` and `crates/qv-engine/src/lib.rs:160`. This saves 40 ms on every frame, works with today's model, and moves onset p50 from 365 to 325 ms. Also:
   - Fix the latency reference sample (640D+5600 should be 640D+5840).
   - Feed `--file` and `--cue` in 10 ms pieces instead of 100 ms. This changes no live latency; it makes the replays honest.
2. **Per-frame loop:** an incremental front end, a FastStream t=1 path with ring KV caches, a tracker push per frame, and a pointer message per frame whenever the shown state changes. **Without per-frame messages the chunk wait comes back.**
3. **Retire the guessed lead.** Remove SPIKE_DELAY = 0.08 and `lead_secs` (it rounds to 0 phones at murattal speed anyway). The message carries the measured evidence time instead.
4. **Session::check moves to a worker thread.** It currently stalls a block at each Paused start and every 30 s.
5. **TCP_NODELAY on both WebSocket ends.** This is free. One verdict measured stalls on 14% of messages in a loopback test with reverse traffic; another measured 0 stalls on the real listener.
6. **Capture:** set `PIPEWIRE_LATENCY=256/48000` for the listener and request a 256-frame cpal buffer, falling back to 512 on xruns. Expect about 5–16 ms, mic path only.
   - Verifying it needs `pw-top` while the mic is open. **Ask the user before opening the mic**, and record nothing.
7. **Display (quran-eg), behind a setting:** snap to the reported word with a fixed ease of about 60–80 ms. Drop the pace run-on and the wait-before-back. Letter interpolation may move only up to the last evidenced letter.
   - Keep the forward-jump confirmation (jumps of more than 3 words) and the 5-frame back hold as precision guards, converted to time.
   - Expected gain: 150–350 ms earlier word entry on screen.
8. **Dropped:** the minimum-phase resampler (about 1.5 ms, adds a train/live mismatch), the banded-first tracker (about 2 ms, approximate), staggered chunk streams and twins, Wald SPRT, CUSUM, the onset event channel, the coarse-to-fine marginals and in-session exemplars.

## 4. Latency budget: today (measured) vs target

All figures are in ms after the acoustic onset, at post-silence onsets, unless noted. Today is chunk 8, live, G-B avg, from the measure scratchpad.

| Stage | Today | Target (FS, R=1) | What changes it |
|---|---|---|---|
| Capture (mic → cpal) | 25–45 (backend estimate) | 15–35 | quantum 256 (not yet verified) |
| Resampler | 2 | 2 | kept |
| Framing (40 ms hop + 15 ms window overhang + 30 ms conv receptive field) | 85 fixed | 85 fixed (about 20 of it is grid quantisation) | inherent to 40 ms frames |
| In-chunk wait | mean 159 (0–280) | 40 (R=1) / 0 (R=0) | frame-synchronous |
| Step-gate off-by-one | 40 | 0 | `>=` now; gone in the per-frame loop |
| Chunk-boundary deferral | +320 on 5–8% of spikes | at most +40 on about 10–20% | no chunks |
| First-unit spike delay | p50 40, mean 149 (deletions: 21–25% after a pause) | p50 40–80, mean ≤ 120 | causal costs 0–1 frame; KD and onset CE work on the tail |
| Compute | 4–5 per 320 ms block | 2–2.5 per 40 ms frame | t=1 path |
| Tracker confirmation | p50 0, mean −42 | p50 0 | kept |
| Message cadence | once per 320 ms block | per frame, on change | per-frame Sender |
| Transport | under 1 (possible Nagle tail) | under 1 | TCP_NODELAY |
| Display lead | guessed, 0 phones in effect | none; measured evidence time sent | retire SPIKE_DELAY |
| Display entry into the word | +225–400 (τ 480, run-on) | +60–80 ease | snap setting |
| **Onset → Locked, p50 / p90 (mean)** | **365 / 713 (393)** | **≤ 200 / ≤ 550 (≈ 225)**; stretch 170 / 450 | |
| Continuous words → Locked, p50 | 325 | ≤ 200 | |
| Sound → dot enters the word (continuous, estimate) | ≈ 600 | ≈ 290 | |

Reference points:
- **Gate fix only:** onset → Locked 325 / about 670.
- **Chunk 4 with the gate fixed:** 235 / about 630, but chunk 4 doubled wrong-place words live.
- **Zero-training re-timing bound:** G-B spikes released as if frame-synchronous give posterior-out p50 / p90 of 125 / 587 (L=0), 165 / 627 (L=1) and 205 / 667 (L=2). Script: `/tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad/refute-fs/phase.py`.
- **Physical floor:** about 100–145 ms of the unit must have been heard before any model fires, which is about 145–165 ms at release.
- **The p90 is set by first-unit deletions**, which are a recognition problem, not by chunking.

## 5. Experiments, cheapest and most informative first

All use public data only. Always pass `--run` explicitly, because bench-drift and bench-hold default to personal models.

Evaluation truth:
- the 237 post-silence energy onsets on 7 recordings (Abdal 001/036/067/078, plus EveryAyah 2:1–21 for Jibreel, al-Qahtaanee and Sowaid);
- continuous words, using zaib timestamps minus 240 ms;
- the scenario bench, bench-amateur (`--set test`), Abdal exact and ±1 from eval-pointer (its "lag" output is broken), dev PER, first-unit deletion after a 0.8 s pause (G-B 25.1%, tlogdev 35.2%), and wrong-locked / wrong-place counts.

**Precision gate (P-gate)** for any model change: wrong-locked and wrong-place (scenario plus amateur) no worse than G-B chunk 8; Abdal exact within 0.5 pt of it; dev PER within 1 pt; first-unit deletion within 3 pt.

- **X0: latency harness (half a day).** Turn `onsets2.py`, `pos.py` and `cont.py` into one tool, `qv bench-latency` or a scratch script. It replays posteriors or `listen --fast` logs with live gating arithmetic, reports onset → posterior / Locked / message at p10 / p50 / p90, the phase histogram and first-unit deletion. Record the G-B baselines at chunk 8 and chunk 4, with and without the gate fix.
  - Success: it reproduces 365 / 713 and 275 / 633.
  - Kill: none; everything after this depends on it.
- **X1: gate fix (minutes; needs the user's OK to edit the repo).** Includes the latency-reference fix and the 10 ms file feed.
  - Success: `--fast` lat goes from about 0.058 to about 0.018 s; onset p50 from 365 to about 325; posteriors bit-identical to offline `Listener::run`.
  - Kill: none (it is a bug fix).
- **X2: right-context sweep on G-B (about 1 h, scratch worktree).**
  - Shift recordings by s = 0..7 frames at chunk 8, and allow chunk 2 in the worktree.
  - Dump `QV_DUMP_POST`, then measure first-unit found-rate, spike delay and identity agreement against right-context depth 0..7.
  - This is a pessimistic proxy, because G-B was never trained at R=0. It sets the R prior and the expected deletion cost.
  - Decision: if found-rate at depth 1 is more than 10 pt below depth 4 or more, start X6 with the R prior on {1, 2}; otherwise use {0, 1, 2}.
- **X3: display replay (hours, no model work).** Run today's `qv listen --file --fast` messages through qv-motion's follower (it matches quran-eg to 0.0001 word) with Smooth vs a 60 ms snap. Score word entry against onsets and flips and back moves per minute (replay-log).
  - Success: entry p50 at least 150 ms earlier, with flips per minute up by no more than 20%.
  - Kill: flips per minute double. Fall back to a short τ with a word-boundary clamp until a Locked report crosses it.
- **X4: linear probe, the first use of `qv-nn` and its smoke test (about 1 day).**
  - Dump 192-d post-block G-B features at chunk 8 on public data, about 40 min.
  - Fit a 192→36 head with CE at first-unit-after-silence frames plus CTC, split by reciter.
  - Success: it recovers at least 25% of the first units the shipped head deletes (P ≥ 0.5 at a frame with ≥ 80 ms of the unit), with ≤ 2% false onsets in pauses.
  - Kill: below that, drop onset CE (objective c).
- **X5: build the own trainer (main cost, about 1–2 weeks).** Gates as in section 2.
  - Kill: if it cannot reach 25x realtime after optimisation, shrink the model or batch. **Do not** go back to Burn.
- **X6: frame-synchronous warm-start fine-tune, plain CTC, R sweep.**
  - From G-B; banded mask, U-Net shift, R ∈ {0, 1, 2} per step.
  - Data: feats-c pro plus public tlog shards, excluding test 21/41/61/72 and dev 50/68. Also feats, feats-zaib and feats-site. Exclude feats-xp-train and all user data.
  - 2–3k steps, about 1–3 CPU-hours per arm, at most 3 GB, `cargo -j 4`.
  - Success at R=1: onset posterior-out p50 ≤ 205 and p90 ≤ 600, the P-gate holds, and spike share per frame is flat (no phase pile-up).
  - Kill: if no R passes the P-gate even after X7, abandon frame-sync attention. Fall back to chunk 2 with KD in the own trainer; expected gain −60 to −110 ms vs chunk 8.
- **X7: add KD from the frozen G-B chunk-8 teacher**, window [f−2, f]. A/B against X6 at the same R.
  - Success: at least 15% relative fewer wrong-locked or first-unit deletions at equal latency.
  - Kill: no precision gain. Drop KD and save its 1.3x compute.
- **X8: add onset CE (only if X4 passed).**
  - Success: first-unit deletion after a pause down at least 5 pt absolute, onset p90 down at least 50 ms.
  - Kill: ahead errors or wrong-locked up more than 10% relative, or no change in deletions.
- **X9: per-frame listener and I/O.** This can be built in parallel with X5–X8 and covers system changes 2–6.
  - Success: `listen --fast` message time equals frame end + 45 + 40R + ≤ 3 ms; CPU ≤ 10% of one core; live onset → message matches the offline bound within 10 ms.
  - The capture-quantum check needs `pw-top` with the mic open; ask first.
- **X10: snap display in quran-eg, behind a setting (if X3 passed).** Retune constants that assumed about 3 messages per second (hold "2 more reports" becomes a time; pace window) for per-frame messages.
- **X11 (optional): encoder A/B.** Causal attention vs minGRU/LRU at about 3 M parameters on equal data, plus an arm without the U-Net. Run it only if X6 fails precision or the U-Net shift costs more than 1 pt PER.
- **X12 (conditional): text-primed verifier**, about 200k parameters on 10 ms rows. Only if X6–X8 still leave onset p50 more than 60 ms above the re-timed floor.
  - It must beat the single model by at least 30 ms p50 with retractions under 1% of words.
- **X13 (conditional): from-scratch training** of the FS model with the own trainer, only if the warm start limits it (for example the U-Net shift or the mask change fails to adapt). Estimate: about 6–12 h of CPU per run.

## 6. Keep, retire, and the old Burn model

**Keep:**
- qv-audio fbank, the f16 shards, Corpus, Loader, augmentation and mixing;
- qv-text units and reference;
- qv-track's exact HMM forward filter, relocation and Viterbi aligner (core unchanged; the frame-count rules keep their 40 ms meaning);
- `ctc.rs`, the FastStream kernels (as the base for the t=1 path and the trainer's GEMM), the LR schedule;
- bench, bench-amateur, bench-drift (accuracy and relocation) and replay-log;
- G-B avg **frozen**, as warm start, KD teacher, label source and baseline;
- quran-eg's motion code, behind a setting.

**Retire:**
- the Burn dependency (training, `.bpk`, `average.rs`, and qv-engine/WASM decoding);
- chunked attention, chunk/left draws and the `--chunk 4|8` modes, once FS passes the P-gate;
- the 35-row window recompute and the block-level Sender;
- SPIKE_DELAY and the display lead;
- eval-pointer's lag metric;
- the failed delay objectives;
- the run-on and long-τ glide as the default.

**Old Burn training: stop now.** No more Burn runs, and no Kaggle or GPU. G-B avg is used only frozen, through own-code inference, as teacher and warm start. That is the only reason it stays.

## 7. Risks to watch

- Less right context may raise first-unit deletions. Chunk 4 already doubled wrong-place words. The R sweep, KD and the P-gate exist for this.
- A causal CTC may choose its own extra 0–40 ms of delay. Measure the per-frame phase histogram and the spike delay rather than assuming either.
- The p90 is set by deletions. Only recognition work (KD, onset CE, onset-heavy mixing) moves it; architecture does not.
- Snapping exposes every wrong report. Ship it behind a setting and gate it on flips per minute.
- Truth is energy onsets after silence (n = 237) plus timestamps corrected by an estimated 240 ms. There is no human-labelled onset truth, so continuous-word numbers are estimates.
