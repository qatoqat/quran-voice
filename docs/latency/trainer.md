DESIGN: qv-nn, a dependency-free trainer and streaming inference stack for quran-voice (replaces Burn)

The repo was not modified. Everything below was measured or read today, using only public code and data.

## 0. Grounding, measured today

**GEMM microbenchmark.** Code is in /tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad/gemmbench (src/main.rs, src/bin/bw.rs). It uses its own AVX-512 8x32 register tile with packed operands, runs hot-cache, and was built with rustc 1.98.1 stable. The AVX-512 and BF16 intrinsics work on stable.

| shape | f32, 1 core | f32, 6 threads | BF16 (vdpbf16ps), 1 core | BF16, 6 threads |
|---|---|---|---|---|
| m3072 k192 n768 | 138 | 743 | 272 | 1573 |
| m3072 k768 n192 | 150 | 861 | 283 | 1613 |
| dW shape (reduce over 3072 rows) | 150 | 803 | 298 | 1622 |
| qkv | 141 | 715 | 286 | 1532 |
| m=8, streaming size, hot | 70 | – | 94 | – |

All figures are GFLOP/s. f32 reaches about 85% of Zen 4's FMA peak, and BF16 is 2x f32.

**Weight streaming for a per-frame GEMV**, 10.6 M params, pinned to core 5:
- BF16 weights (21.2 MB, fit in L3): 0.18 ms per full-model pass (118 GB/s).
- f32 weights (42.4 MB, spill out of L3): 0.60 ms (71 GB/s).
- Half the model (the inner blocks run every 2nd frame) in BF16: 0.09 ms.
- For comparison, today's FastStream does 2.04 ms per 8-row step, about 21 GB/s effective.

**What can be reused:**
- crates/qv/src/data.rs (Corpus, Loader, make_batch, all augmentation, the seeded Rng and mix) is already Burn-free. It depends only on qv-audio and qv-text.
- crates/qv-model/src/ctc.rs (333 lines: occupancies, bounded, viterbi_onsets, Edges) is also Burn-free.
- Burn is used for: module and parameters, autodiff, ops, AdamW, CTCLoss in the plain case, and .bpk records. qv-engine and qv/infer.rs need Burn only to decode .bpk.

**CPU:** avx512f, bw, vl, dq, bf16, vnni, vbmi2, ifma. RAM: about 4.5 GB free, about 10 GB available including cache.

## 1. Crate layout

**`crates/qv-nn`** has zero dependencies and is std only. Every file compiles for wasm32 and aarch64 through portable paths. Estimated 7-9k lines.
- `buf.rs`: 64-byte-aligned slabs, plus a bump arena that is reset every step.
- `pool.rs`: a std-thread pool (section 11).
- `gemm/`:
  - `pack.rs`: packing for A and B, with transposes and implicit im2col folded into the packing.
  - `f32.rs` and `bf16.rs`: AVX-512 tiles.
  - `avx2.rs`, `portable.rs`, and runtime `Isa` dispatch through `#[target_feature]` and `is_x86_feature_detected`. Dispatch is never by cfg, so install.sh binaries still run on other CPUs.
- `ops/`:
  - `ln.rs`
  - `act.rs`: own vector exp/erf/sigmoid polynomials, GELU-erf, SiLU, GLU.
  - `rope.rs`: angles computed in f64.
  - `attn.rs`: banded causal attention plus a chunked mask kept for parity.
  - `conv.rs`: direct frontend conv1, im2col conv2 and col2im, causal depthwise k=15.
  - `unet.rs`: pool, upsample, causal shift.
  - `scan.rs`: linear recurrence, optional.
  - `softmax.rs`
- `loss/`:
  - `ctc.rs`: moved verbatim from qv-model.
  - `onset_ce.rs`
  - `kd.rs`: causal-window KL.
- `model/`:
  - `config.rs`
  - `params.rs`: flat arena plus a name and offset table.
  - `block.rs`, `net.rs`: forward and backward over a packed batch.
  - `stream.rs`: per-frame state and step.
- `optim.rs`: AdamW, clipping, warmup+cosine schedule (ported from `lr_at`).
- `ckpt.rs`: .qvw read, write, mmap and average.
- `reference.rs` (feature `ref`, tests only): naive f64 scalar ops.
- `check.rs`: gradient-check harness.

**`crates/qv-data`**: data.rs moved out of crates/qv unchanged, plus a parallel ordered prefetcher (section 8).

**`crates/qv-train`**: a binary, `qvt`, with subcommands `train`, `eval`, `latency`, `average`, `convert-check`. serde_json is allowed here only for config.json. qv-nn stays dependency-free.

**`crates/qv-burn-convert`** is temporary and is the last crate that touches Burn. It loads .bpk through the existing qv-model and writes .qvw for G-B avg, v5, run-e-avg and the kaggle-f avg. It is deleted afterwards, together with vendor/burn-flex and the Burn workspace dependency.

**Runtime switch:** qv listen, qv-engine (including WASM) and qv-ext load .qvw and run `qv_nn::stream`. qv-model's Burn Model and FastStream are retired once a parity test passes.

## 2. Tensor and storage representation

There is no general tensor type and no dynamic graph.

**Activations:**
- Stored as 2-D row-major `[rows, width]` f32 views into an arena.
- Every width is a multiple of 16: 192, 384, 576, 768 and 1216 already are, and the head is padded from 36 to 48.
- Each step's batch is packed as concatenated sequences with no padding. A `Seg { row0, len, loss_from, clips... }` table is built from data.rs's padded Batch by copying `lens[i]` rows per item.
- Every op respects segment edges: the attention band, the causal-conv left zero-pad, U-Net pairing and CTC all stop at segment boundaries.
- Tests prove there is no leakage: perturbing segment A leaves segment B's outputs and gradients bit-identical.

**Parameters:**
- One contiguous f32 arena with a table of {name, shape, offset, decay, group}.
- Gradients, Adam m and Adam v are parallel arenas with the same layout, so the optimizer is one fused loop.

**Packed weight cache:**
- BF16 panels of W (for the forward pass) and Wᵀ (for dX), about 42 MB together.
- Rebuilt after every optimizer step by the pool, in under 5 ms.

**Arena plan:** sized once from (config, max_rows) before step 1. A pre-flight refuses to start if the plan exceeds `--mem-cap` (default 3 GB). Steady-state steps allocate nothing.

## 3. Backward pass: hand-written per module, no tape

Each module is a struct with:
- `fwd(&P, x, &mut Saved)`, which writes exactly the tensors its backward needs;
- `bwd(&P, &mut Grads, &Saved, dy) -> dx`.

`net.rs` composes them explicitly, about 200 lines for forward and backward.

Why not a tape:
1. The graph is fixed and small: about 12 module types. A tape's generality buys nothing.
2. Hand-written backward allows fusion: GEMM epilogues for bias+SiLU, GLU, RoPE and residual+dropout, a fused LN backward, and a fused softmax backward. A tape of primitive ops would materialise every intermediate.
3. Memory is exactly planned, and recompute is easy: per-block checkpointing is just "call fwd again into scratch".
4. Determinism and thread-count invariance are easier to guarantee when every reduction is written by hand.
5. It is the llm.c pattern, which is proven at this scale.

The cost is correctness risk, which section 10 handles. Architecture variants are enums inside a block, not new graphs:
- mixer = Mhsa{mask: Chunk{c,left} | Banded{W, R}} or Lru;
- unet = Aligned or CausalShift.

## 4. Kernels

**GEMM:**
- One tile family: 8 rows x 32 columns (16 zmm accumulators), BLIS-style blocking. A row-blocks of mc of about 128 rows stay in L2; W is at most 768x576 BF16, about 0.9 MB, and stays in L2/L3.
- All three products use the same tile; packing does the transposes:
  - forward: Y = X·W
  - dX: dY·Wᵀ, using the cached packed Wᵀ
  - dW: Xᵀ·dY, from the saved BF16 X
- dW is parallelised over output tiles: 192x768 gives 576 tiles of 8x32. Each tile reduces over all rows in a fixed order, so there are no partial buffers and the result is deterministic.
- Fixed k-blocking: KC is constant and independent of m. Each output row's dot product therefore has the same summation order at m=1 (streaming) and m=8000 (training).
- f32 variant (fmadd) and BF16 variant (vdpbf16ps, products accumulated in f32).
- Epilogues: bias, SiLU (storing the pre-activation), GLU, RoPE scatter to head-major q/k/v, and dropout·0.5·residual.

**Frontend:**
- conv1 (1→64, 3x3, stride 2, valid) is a direct kernel: 9 broadcast taps x 4 zmm per position, GELU fused. dW comes from fixed row-chunk partials; no dX is needed.
- conv2 (64→64, stride 2) is a GEMM with K=576, im2col done implicitly in A-packing. Backward is dCols = dY·Wᵀ followed by a deterministic col2im scatter per segment.
- proj 1216→192, then LN.

**LayerNorm:**
- Two-pass mean and variance in 16 lanes (the same lanes as today, which keeps parity). Saves mean and rstd.
- Backward: dx = rstd·(ĝ − mean(ĝ) − x̂·mean(ĝ·x̂)) with ĝ = γ⊙dy. dγ and dβ come from row-chunk partials summed in order.
- Residual add is fused.

**Attention** (4 heads, dh=48, 3 zmm per vector):
- Banded keys k ∈ [q−W, q+R], with W=64. A chunked mask (c, left) is kept only for G-B parity.
- Per (segment, head, 16-query tile): QKᵀ over at most 66 keys, exact max-subtracted softmax, then P·V.
- P is saved in f32: 4x65 floats per row, about 1 KB.
- Backward: dP = dO·Vᵀ; dS = P⊙(dP − rowsum(dP⊙P)); dQ = dS·K; dK += dSᵀQ; dV += PᵀdO. Key gradients are accumulated per segment in a fixed order.
- Cost is O(T·W), against Burn's T²-then-mask.
- RoPE backward is rotation by −θ.

**Causal depthwise conv** (k=15, 192 channels = 12 zmm):
- Forward is direct, with zero left-pad of 14 rows at each segment start.
- dX is the flipped-kernel correlation. dW comes from fixed row-chunk partials.

**U-Net:**
- Average pool over pairs.
- Either the aligned repeat (for parity) or the causal shift: the pooled row j feeds frames 2j+1 and 2j+2, and frame 0 gets zeros.
- The merge Linear(384→192) is two GEMMs, skip·Ws + up·Wu, so the concat is never materialised.

**Head:** 192→48 (36 used), with log_softmax fused.

**Optional (later): linear-recurrence scan.** h_t = a⊙h_{t−1} + (1−a)⊙x_t. Sequential in t, vectorised over 384 channels, parallel over segments. The backward is a reverse scan of about 40 lines.

**Vector math:**
- Own exp (Cody-Waite reduction plus a degree-6 polynomial) and erf (minimax, |err| < 2e-7). The same functions are used in training and inference.
- FTZ/DAZ are set in every worker thread and in the listener thread. vdpbf16ps behaves as DAZ anyway; this also avoids denormal stalls.

**INT8 (VNNI) is not planned.** The BF16 step is already about 0.2-0.35 ms, and int8 would add a calibration and accuracy risk for no latency gain.

## 5. Losses and their gradients

Every loss term writes dL/d(log-prob) per segment. A single fused log_softmax backward then gives dz = dlp − softmax·Σdlp.

**CTC:**
- Existing ctc.rs in f64: occupancies with Edges (free edges and clips), the bounded/unbounded delay penalty, and pause-blank ranges.
- Gradient: dlp = −γ/U for the mean-per-unit reduction, so dz = (p − γ)/U. That is exactly today's surrogate (lp·γ).sum().neg().
- zero_infinity means infeasible segments are skipped.
- Runs per segment in parallel on the pool. Cost is about T·(2U+1) f64 operations, negligible.

**Onset CE (narrowed version, M2):**
- Weight 0.1, only on the first unit after a pause that the loader inserted. Layout already knows the pause end.
- The target is the first frame whose receptive window [40i, 40i+85) holds 80-120 ms of the clip after its energy onset.
- Gradient: p − onehot.

**Causal KD (M2, only if precision fails):**
- Teacher: the same weights under the chunk-8 mask (forward only, about +33% compute), or frozen G-B.
- Student frame f is matched to teacher frames in [f−2, f] only. The student may lag the teacher and never lead it.
- Gradient: p_s − p_t.

## 6. Optimizer

**AdamW in "burn-compat" mode (default, so runs stay comparable):**
- β 0.9 / 0.999, ε 1e-5, bias-corrected.
- Decoupled weight decay 1e-2 on every parameter.
- Per-tensor L2 clipping at 5.0. Norms are computed in f64 over fixed chunks.
- Options: exclude LN and bias from decay; global-norm clipping.
- m and v are kept in f32.

**Schedule:** warmup plus cosine to a 2% floor, ported from train.rs `lr_at`, including the hours/anneal_hours term.

**Cost:** the fused update over 10.6 M params is about 300 MB of traffic, roughly 5-8 ms per step on the pool.

## 7. Mixed precision

- Master weights, gradients, Adam state, LN, softmax and the loss are f32; CTC is f64.
- GEMM operands are BF16, rounded round-to-nearest-even during packing, so the conversion costs nothing extra. Accumulation is in f32.
- No loss scaling is needed: BF16 has f32's exponent range.
- Activation gradients are stored in f32 and packed to BF16 for the dX and dW GEMMs.
- An f32 GEMM path is kept for gradient checks and for an A/B run. M1 runs f32; BF16 is switched on only after a 500-step loss-curve A/B against f32.

The main point of this design: inference uses the identical BF16-rounded weights and the identical kernels. Training numerics equal runtime numerics, so the old "bit-exact only at chunk ≥ 8" caveat disappears.

## 8. Data loading with bounded RAM

- Reuse Corpus, Loader and make_batch unchanged (mmap'd f16 shards and the per-batch seeded Rng streams).
- K producer threads, default 2, on SMT siblings. Each one builds batch n from its own seed `mix(seed, n)`. A reorder buffer of depth K+1 hands batches over in order, so results are deterministic for any K.
- At most 3-4 batches are in flight: 32000 x 80 x 4 B is about 10 MB each, so under 50 MB.
- Page-cache use by the mmap is reclaimable and is not counted against the cap.
- **Risk:** at 300-500x realtime the loader must produce about 40k fbank frames per second with augmentation (room/mic noise through fbank_power FFTs, tempo, VTLP). That was never needed at Burn's 53-70x. M0 includes a loader-only benchmark. If it is short, add producers; the 12 SMT threads leave room.
- Public data only: feats-c pro, tlog shards excluding held-out 21/41/61/72 and dev 50/68, feats, feats-zaib, feats-site. Never data/user, feats-user-*, feats-xp-train, runs/personal* or runs/u*.

## 9. Checkpoint format (.qvw)

**Layout:**
- Header: magic "QVW1", u32 version, u64 header length.
- A small own text header, one line per tensor: name, dtype (f32 or bf16 or packed-bf16), shape, offset, length. Then meta lines: step, hours, seed, loader position, lr, parent checkpoint, config hash.
- Data: 64-byte-aligned little-endian raw arrays.
- Trailer: FNV-1a-64 of the data.
- config.json stays beside it, as today.

**Files in a run:**
- `model.qvw` and `ckpt-N.qvw`: f32 masters.
- `optim-N.qvw`: m, v and the step count, for seeded resume. Existing behaviour: a missing step file is an error, not a fresh start.
- `deploy.qvw`: pre-packed BF16 panels plus f32 LN and bias, about 21 MB. Directly mmap-able, so the listener does zero packing work at start-up.

`qvt average` takes an f64 elementwise mean by tensor name, replacing average.rs's ModuleVisitor and ModuleMapper.

## 10. Gradient-checking strategy

1. **Per op, reference against finite differences.** Each f64 scalar reference forward and backward is checked by central differences (ε 1e-6) on random small shapes, including segment edges. Pass: relative error < 1e-7.
2. **Fast kernel against reference.** Forward and backward on random shapes, including m=1, ragged segments and widths that are not tile multiples. Pass: f32 relative error < 1e-5; BF16 within an analytic bound.
3. **Whole model, tiny f64 config** (d=16, 2 heads, ff 32, a 1+1+1 block stack, two segments of about 40 frames, W=5, R=1):
   - directional-derivative test, (L(θ+εv) − L(θ−εv))/2ε against g·v, for 20 random directions, which covers every parameter;
   - plus coordinate checks on 200 random parameters.
4. **Full config in f32.** A directional check with ε = 1e-3 and tolerance 1e-2, as a smoke test.
5. **Invariances, each bit-exact:**
   - packed batch equals each sequence run alone;
   - 1 thread equals 6 threads (loss, gradients, weights after 3 steps);
   - streaming per-frame outputs equal the batch forward on the same audio.
6. **Burn parity, once.** Converted G-B under the chunk-8 mask must reproduce the current binary's log-probs within 1e-4 on public data/eval/abdal/067.wav. One training-step gradient comparison against a Burn dump must agree within 1e-3 relative.

## 11. Determinism and threading (std only, no rayon)

**Pool:**
- N−1 persistent workers plus the caller.
- A job is (fn pointer, context pointer, n_tasks), with an AtomicUsize task counter and a done counter.
- Workers spin about 20 µs, then park with std::thread::park or a Condvar. Dispatch costs about 1-3 µs; at about 400 dispatches per step that is under 2 ms.
- `run(&(dyn Fn(usize)+Sync), n)` erases the closure's lifetime unsafely. This is sound because `run` blocks until every task has finished.
- Optional pinning of compute threads to physical cores 0-5 through a raw sched_setaffinity syscall (asm!, nr 203), so no libc crate is needed. Loader threads go on the SMT siblings.
- Training threads are configurable; default 5, which leaves a core for the desktop.

**Determinism:**
- Work is cut into fixed tiles that do not depend on the thread count. Each tile writes its own output.
- Vector reductions (bias, LN γ/β, depthwise dW, attention key gradients) use fixed 256-row chunk partials summed in chunk order.
- Dropout uses a counter-based hash of SplitMix64(seed, step, site, global row, column). Masks are regenerated in backward and during recompute, never stored.
- No fast-math.
- Result: bit-identical training for any thread count, and reproducible resume.

## 12. One kernel set for training and streaming

The first target architecture is frame-synchronous:
- every block uses a banded causal mask with W=64 (2.56 s, as today);
- the first post block may look R ∈ {0,1,2} frames ahead, with R drawn per step so one set of weights serves every R;
- the U-Net uses the causal shift.

Because every operation is causal, the per-frame streaming step is the batch forward evaluated one row at a time. It uses the same functions: GEMM at m=1, plus a dedicated GEMV that keeps the same per-row k order.

Stream state (`stream.rs`, about 400 lines):
- a 7-row fbank ring, carrying 1 conv1 row and producing 1 conv2 row per 40 ms;
- KV rings per block: 64 rows at 40 ms, 32 at 80 ms;
- 14-row causal-conv rings;
- the post stack runs R frames behind.

`push_fbank(rows) -> released frames`: frame i is released as soon as fbank row 4i+6 exists, plus R frames for post-0. There is no step-gate arithmetic, so the 40 ms off-by-one disappears by construction.

Expected cost per frame: 0.2-0.35 ms with BF16 weights resident in L3 (0.18 ms measured for the GEMV part, 0.09 ms for frames without the inner path). That is about 0.5-0.9% of one core at 25 Hz, and about 0.5 ms if L3 is evicted to DRAM. The listener runs inference single-threaded. The chunked mask stays available for G-B parity and as a teacher.

## 13. Throughput estimates (7600X) and run lengths

**Compute per second of audio:**
- Forward is 0.446 GFLOP (71.4 M MAC per 320 ms; the banded W=64 model costs the same).
- Training is 3x forward: 1.34 GFLOP. Per-block recompute adds 0.45, for 1.79.

**Sustained rate:**
- In training, the GEMMs should reach about 60-70% of the hot-cache benchmark: about 1000 GFLOP/s in BF16 and about 500 in f32 on 6 threads.
- GEMMs are about 70% of step time. The rest is LN, activations, attention, conv1, depthwise, CTC and the optimizer.
- Effective rate: about 700 GFLOP/s BF16, about 350 f32.

| | f32 | BF16 | Burn CPU today |
|---|---|---|---|
| realtime factor | 150-260x | 300-520x | 53-70x |
| s/step at 32000 fbank frames (320 s of audio) | 1.2-2.1 | 0.6-1.1 | – |
| s/step at 12000 frames | 0.45-0.8 | – | – |

With 5 threads, scale these by about 5/6.

**Run lengths:**
- **M1 fine-tune** from G-B to frame-synchronous, 3000 steps:
  - at 12000 frames (100 h of audio processed): f32 about 25-40 min;
  - at 32000 frames (267 h): f32 about 1-1.8 h, BF16 about 0.5-0.9 h.
- **Full from-scratch run at run E/F scale**, 20000 steps x 32000 frames (1778 h processed, about 4 passes over the local 450 h feats-c): BF16 about 3.5-6 h, f32 about 7-12 h. That is overnight on CPU, which until now needed Kaggle GPUs.
- **Probes and verifier-sized models** (under 1 M params): minutes.

**Peak RAM:**
- Parameters, gradients, m and v: 170 MB. Packed BF16 caches: 42 MB.
- Activations at 32000 frames: about 20 KB per row per block, over 72k block-rows, about 1.45 GB. The frontend adds about 0.2 GB.
- Totals at 32000 frames: about 2.1 GB without recompute, about 0.7 GB with per-block recompute (at +33% compute).
- At 12000 frames: about 0.9 GB.
- For comparison, Burn used 4.1 GB at 16000 frames and was OOM-killed at 32000.

## 14. Milestones

**M0, the core:**
- Contents: pool; f32 and BF16 GEMM with packing; all ops forward and backward; f64 reference; gradient-check harness; .qvw; qv-burn-convert; qv-data split plus the loader benchmark.
- Gate: every per-op check in section 10 passes; thread-count bit-invariance; converted G-B reproduces Burn's chunk-8 log-probs within 1e-4 on public Abdal 067.

**M1, the minimum viable first milestone: frame-synchronous fine-tune in our own trainer, with a latency readout.**
- Load G-B. Switch to banded causal W=64, the U-Net causal shift, and R ∈ {0,1,2} drawn per step at post block 0.
- Train with plain CTC plus the existing ctc.rs pause-blank and free-edge terms, AdamW in burn-compat mode, f32 GEMM.
- 3000 steps on public feats-c pro plus non-held-out tlog shards.
- Ship `stream.rs`, proven bit-identical to the batch forward.
- `qvt latency` reproduces the scratchpad onsets2.py and cont.py harness in Rust, with live release arithmetic (frame end + 45 + 40R ms). It runs on the 237 public post-silence onsets and the 776 continuous Abdal words.
- It reports p50/p90 from onset to posterior and to lock, first-unit deletion %, dev PER, and bench wrong-locked. The comparison is G-B at chunk 8 and chunk 4 with the gate fixed (baselines 305 and 225 ms p50).
- Go criterion: at R=1, p50 of about 200 ms or less, deletion no worse than G-B's 25%, wrong-locked no worse.
- Why this is the MVP: it exercises every part of the tool (every op's backward, loader, optimizer, checkpoints, streaming equivalence). It also answers the largest structural latency question, removing the 159 ms mean in-chunk wait plus chunk-boundary deferral, for about an hour of CPU.
- Deliberately excluded from M1: BF16, recompute, KD, onset CE, the linear-recurrence encoder, polyphase streams, the verifier.

**M2:**
- qv listen and qv-engine (WASM via portable kernels) run on `qv_nn::stream` with per-frame pointer messages. Burn leaves the runtime.
- BF16 training after the A/B.
- Causal-window KD and narrowed onset CE, only if M1's precision gate fails.

**M3:**
- Overnight from-scratch runs.
- A/B of the linear-recurrence encoder against banded attention at equal size.
- Remove Burn and vendor/burn-flex from the workspace.

## 15. Novel latency hook that cheap per-frame compute enables (experiment, not in M1)

**Polyphase streaming.**
- Run two Stream instances offset by 2 fbank rows (20 ms). Training clips start at arbitrary 10 ms offsets, so the weights do not care about the 40 ms phase.
- Effect: a released posterior every 20 ms, halving frame quantisation (about −10 ms mean), at about 1-2% of a core.
- Cost: the tracker needs 20 ms frames, with HMM durations halved.

## 16. Risks

- **Bugs in hand-written backward.** Mitigated by section 10.
- **Loader throughput.** Benchmarked in M0; add producers if short.
- **BF16 accuracy.** A/B before adoption.
- **L3 contention at inference** (other apps evicting the 21 MB of weights): the DRAM fallback is about 0.5 ms per frame, still fine.
- **Fixed-order reductions** cost under 2% of throughput.
- **Precision at lower lookahead** is the model's risk, not the tool's: chunk 4 doubled wrong-place words live, and first-unit deletions dominate p90. The tool has to make that cheap to measure, which M1 does, and offer the KD and onset-CE terms, which M2 does.
