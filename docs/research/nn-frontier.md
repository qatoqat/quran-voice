# NN frontier: components with a chance of a novel architecture (27 Nov)

Sources: five literature sweeps (encoders/objectives, known-text following, compression/CPU,
confidence/abstention, unconventional), 17 candidates, one skeptic verdict per candidate, plus the
E0 oracle run of 27 Nov (`scratchpad/e0f/full/matrix.txt`, session scratch; copy the numbers into
`latency/scores.md` before it is pruned). All numbers are ours unless a paper is named.

## 1. Summary

Nothing in the literature trains an acoustic model on what a known-text follower actually shows.
CTC, MMI, BRCTC, AWP and Delayed-KD all score smoothed full-utterance posteriors against WER or
emission time, and our §8 result (4x CTC: held-out loss -8%, long wrong/min 0.312 -> 0.350) is the
same decoupling AWP's Table 1 shows. The one candidate the skeptics rated partly novel and worth
building is a **tracker-matched causal filtering loss**: back-propagate through a differentiable
copy of `step::dense` over a closed graph of confusable continuations, with an abstain sink priced
between right and wrong. Every component exists (histogram filters, LF-MMI, Deep Gamblers); the
combination and its target metric do not. E0 sharpens the picture. Perfect landing alone takes long
wrong/min to 0.253, and landing + veto + escape to 0.241, so the long gap is a landing/choice problem
the read-ahead line can close without new weights. The cause table puts "same ayah >1 word" at 52%
and twins at 0%. No oracle brings amateur under 1.56 (best: O-veto 2.24), so the amateur gap is an
evidence problem, and that is where model-side work has to earn its rung. Most "cutting edge"
sequence mixers (Mamba, RWKV, minGRU, xLSTM, ternary, KAN, MoE, SNN) carry no precision benefit at
our size and lookahead. CPU is not the binding constraint: weight streaming takes 0.18 ms of a
~1 ms frame.

## 2. Ranked candidates

EV is 0-5, the skeptic's estimate adjusted for E0. Candidates rated "done before" are kept only
when they are the cheapest test of a live failure.

| # | Candidate (merged) | Novelty | Feas. | EV | First test | Kill rule |
|---|---|---|---|---|---|---|
| 1 | **Tracker-matched causal filtering loss** (FCL + F1 + C1) | partly novel | moderate | 3.5-4 | Replay the filtered-NLL proxy over the 13 existing arms, per onset/event, plus a calibration-only control (kappa 0.6-1.25 x blank offset +-0.5) | Per-event AUC/rho of filter NLL vs wrong-lock no better than CTC loss's; or calibration alone recovers >= 50% of a2R1's excess over X6R1 (then fix temper, not the loss) |
| 2 | **Occupancy + boundary-hazard evidence for the follower** (Dual-emission + C5 + F6 duration) | done before (IRCAM attack/sustain, Antescofo, Onsets&Frames); partly novel as a CTC-follower input | easy | 3 | Frozen-trunk 192->36 occupancy head + 192->2 hazard on X7R1 `.hid`; AUROC of h_t vs 1-p_blank on deleted first units; replay QV_X_OCC in {0.25, 0.5, 1} | h_t not >= 0.1 AUROC better than 1-p_blank; long wrong/min not -0.02 at R=1; on->L p50 +20 ms; flips +0.5/min |
| 3 | **Tracker-belief-gated lookahead** (R=0 when Locked and confident, R=1 while Searching/Tentative/low margin) | done before (Selective Lookahead, SLT 2026); tracker-state gate unpublished | easy replay, hard deploy | 3 | Replay with `latency_hybrid.rs` over X6R0/X6R1 and X7R0/X7R1 post dirs, gate on the previous release's Pointer, with hysteresis | Cold mean > 2450, or on->L p50 > 170, or long wrong/min > 0.295, or flips +0.5/min |
| 4 | Cross-depth/cross-rate agreement (InterCTC head on the merge or inner output) as an abstention signal (C2 + candidate 3) | done before (CDC KWS, ICASSP 2025; early-exit UQ) | moderate | 2.5-3 | Frozen probe on merge-output rows; dev AUGRC on wrong-locked frames: S1 margin vs +Tsallis vs +disagreement, split by onset age | < 10% AUGRC gain over margin+entropy; lift < 2 at matched veto rate |
| 5 | Closed-text discriminative fine-tune on divergence frames (F2) | partly novel (FDT 2408.13008 + MSCE 2207.01261) | moderate | 2 | Only if E0's choice share (same ayah >1 word + adjacent) holds on the full long set; word +-1/+2 negatives, not twins | < -0.02 long wrong/min at equal p50; Abdal/PER/deletion leave the gate |
| 6 | Learned off-text "star" class via OTC bypass arcs on tlog (C3) | partly novel | moderate | 2.5 | First an untrained OTC star (lse of non-blank, penalty) vs the S1 max filler vs the S2 garbage logit | Star FA > 0.5/min on pro **and** on verified-correct amateur audio; AUROC < 0.7 |
| 7 | Pause-spanning recurrent memory (RG-LRU / delta rule) beside banded attention (C4 + candidate 4) | partly novel (E-Gaborformer, SWAX, Beyond Fresh Starts) | moderate | 2 | Bucket X7R1 deletion and re-lock by preceding pause (< 1.5, 1.5-2.56, > 2.56 s); then a pause-skipping band (stop committing KV during pauses > 0.5 s), no training | Long-pause bucket not >= 1.25x the mid bucket; the pause-skipping band changes nothing |
| - | Sequential commit layer (MSPRT/CUSUM/LTT, F3) | partly novel | moderate | demoted | Its own gate fails: O-veto+O-escape leave amateur at 2.24-2.73. Keep the top-N-average filler and AUGRC as M1 tools | - |
| - | Cross-lookahead disagreement veto (F4) | partly novel | moderate | dropped | O-veto ceiling on long is -0.009, below its own -0.02 kill line | - |
| - | Hypothesis-restricted exemplar retrieval (F5) | done before (IDIAP N-best DTW, HEAR) | moderate | dropped | z_t is the CTC logits' input, so not independent (DTW vs HMM rho 0.96 at IDIAP); the bank is keyed to quran.com chain positions | - |

E0 decisions that apply here: the prompted line survives for long (0.241 <= 0.266). **M4
(in-encoder prompting / WCTC-biasing) is dead**: O-emit leaves locked.miss% at 2.5 against O-land's
1.7. O-set gets 50% of O-land's gain, exactly the hyp.rs-fix threshold.

## 3. Top 3: design notes and ladder entry

The ladder stays one feature per model: every arm gets the full matrix against X7R1 and PD-X7R1
with a paired CI, tuning on dev only. New rungs are N1-N3 so they do not collide with X8-X12 or M1-M4.
Ordering: M1 (S1 + landing, zero-training) comes first, because E0 says landing is most of the long
gap. N-rungs that only replay run in parallel with M1. N-rungs that retrain wait for `qv nn-align`
and `nn-post --hidden`, which M2 needs anyway.

### N1. Tracker-matched causal filtering loss

- **Loss.** Per item, build a local graph: the true chain positions plus whole-ayah competitors from
  hyp.rs generators (NextAyah/SkipAyah/BackAyah, slide twins, word +-1/+2, Formula), entered by the
  tracker's pause-gated jump arcs, plus one sink with constant emission. Forward = the exact
  `class_factors`/`dense` arithmetic (`ts=(q*stay+floor)*w_stay`, `tm=q*m+floor`, skip2/3/4, keep),
  normalised per frame. Loss at decision frames (onsets, word starts, 4 random):
  `-log(M_true + gamma*M_sink) + c*max(0, M_far - m0)` with gamma ~0.3 and c ~3. CTC 1 + KD 0.5 stay
  on as anchors; beta ~0.3.
- **Frozen inputs.** Stop-gradient q_t, push and fit; record per-frame Step weights from a replay
  with the current model and refresh every N steps. Count exact twins (context_hashes) as truth,
  otherwise the cheapest fix is diffuse output.
- **Labels.** nn-align Viterbi positions, with a don't-care band asymmetric toward early (+-2 frames;
  X7 spikes sit ~70 ms late at onsets, so symmetric labels would teach lag).
- **Code.** `qv-nn/src/loss/filter.rs`, f64, adjoint of the normalised recursion, check.rs gradient
  check. Graph builder in `crates/qv` (it already links qv-track and qv-nn). GPU: copy log-probs to
  host, run the CPU op, copy dlp back; no kernel needed at first. Runtime cost 0.
- **Ladder.** N1a: proxy replay, no code in the trainer. N1b: stage 0, only a temperature, a
  per-class bias and the blank offset fitted by the loss (bakes into the head bias like mkcal.py).
  N1c: 192->36 head on frozen X7R1 `.hid` (CTC-only control head vs CTC+filter). N1d: last 3 post
  blocks on a T4, a1 recipe, 3000 steps. Each sub-rung is one arm. Stop at the first one that fails
  its kill rule. N1 is the only candidate aimed at amateur, where E0 shows no tracker oracle reaches
  the gate.
- **Risks.** Surrogate/Follow mismatch (state machine, global landing); multi-ayah items with real
  >= 1 s pauses are scarce, so the loader needs whole-ayah chains; sink farming (watch lost% +5 pt
  with no wrong/min gain).

### N2. Occupancy + boundary hazard as a second emission stream

- **Heads** on z_t: occupancy softmax 192->36 (class 0 = pause) and hazard 192->2 (h_t = unit start,
  o_t = reading onset).
- **Labels.** The circularity is the main risk. Spike-to-spike segments inherit X7's lag, and a
  deleted first unit gets no label. Anchor o_t on the loader's pause end + energy onset (plan.md
  objective c). Anchor occupancy on the DESIGN §14.1 nucleus template, or on label-prior CTC
  alignments.
- **Tracker.** In `class_factors`, mix `log p_occ(c)` into the stay term only (dense stays
  class-only SIMD, and `push()` gets the same arithmetic to keep bits equal). Scale Step's
  adv/w_stay from h_t during long voiced stretches. For the deleted-first-unit case the hook goes
  into **landing** (`next_start`/`set_landing`: mass onto onset+1/+2 when o_t fires on blank), not
  into skip2/skip3, because skips never cross an ayah end.
- **Ladder.** N2a: frozen-trunk heads plus replay (no trunk change, p0 bit-identical). It can share
  the M2 `.hid` dumps and run next to M1. N2b: a joint fine-tune at weight 0.2 only if N2a passes.
- **Gate.** Run the full-long-set cause table first. If "same ayah >1 word" + "running ahead/behind"
  starting during a held unit is < 20% of episodes, skip N2. (The 3-item table gives 52% same-ayah
  but does not split by held unit.)

### N3. Tracker-belief-gated lookahead

- **Replay.** Per-frame source switch between the R=0 and R=1 rows of the same weights. The gate
  reads the Pointer from the previous release (state not Locked, or top-2 margin < tau), with ~3
  frames of hysteresis so a CTC spike is not duplicated or dropped: R=0 spikes sit ~20 ms later than
  R=1.
- **Expectation.** The cold target is met by construction, since the tracker is Searching until
  the first lock. The open question is whether post-pause onsets are still read as Locked/confident.
  If they are not, the hybrid reverts to R=1's on->L 190.
- **Deploy.** Two warm tails add ~33% per frame and exceed 49 ms/s under bench load until BF16
  deploy lands. On-demand KV refill spikes p99 exactly at lock promotion. Deploy only after BF16.
- **Ladder.** N3 is a tracker-side arm stacked on whichever of M1/PD-X7 is current. It removes R as
  a trade-off and does not close the P-gate by itself.

## 4. Landscape by angle

**Streaming encoders and sequence mixers**
- Mature: banded/cache-aware Conformer (ours already, matching NVIDIA's cache-aware FastConformer
  2312.17279); multi-lookahead training (FastConformer, Dual-mode ASR 2010.06030); multi-rate U-Net
  stacks (Zipformer 2310.11230).
- Zipformer parts that fit std-only Rust: ScaledAdam (largest ablation: test-other +0.72 with plain
  Adam), BiasNorm, SwooshR/L, Balancer/Whitener, attention-weight sharing. These are WER gains;
  BiasNorm and Swoosh break warm starts from G-B.
- Thin evidence: hybrid SWA + gated linear recurrence (Griffin 2402.19427, SWAX 2509.24552,
  E-Gaborformer 2611.08092, the only causal ASR one and not peer reviewed; Gated DeltaNet 2412.06464).
- Hype for us: pure Mamba/RWKV/minGRU encoders (2506.19761, 2410.00070, 2309.14758). At zero
  lookahead they match causal attention and show no precision gain, and we are not CPU-bound.
- Low gain, anticipation risk: CUSIDE / ZeroPrompt simulated future (2203.16758, 2305.10649).

**CTC objectives and alignment control**
- AWP (2307.01715). Non-differentiable property function; the plug-in for tracker-in-the-loop MBR
  and N1's fallback.
- BRCTC (2210.07499). Risk over path groups. Usable for a first-unit-after-pause deletion risk; do
  not use it for early emission.
- Focused discriminative training (2408.13008). Small gains (~1-3% relative WER).
- CTC-CRF / LF-MMI. N1 is prefix-level MMI with a closed-text denominator.
- CR-CTC (2410.05101). Never tested causally.
- Label-prior CTC (2406.02560). Less peaky output; risk of blurred identity.
- Emission pushers (Peak-First, TrimTail, delay-penalty, FastEmit). All cost accuracy at low
  lookahead and are already retired here. Do not re-run.
- Delayed-KD (2505.22069). Independent confirmation of the lag-only KD window; KD weight 100 vs our
  0.5 suggests ours is under-weighted.
- TDT duration head (2304.06795). Basis for N2.
- Guided-CTC spike-timing KD (1904.08311). Fixes X7's spike-phase mismatch.
- In-place self-distillation from R_max (Dual-mode). One-flag KD A/B: R=0/1 student taught by the
  same weights at R=2.

**Known-text following, biasing, KWS, score following**
- CTC word spotting over a prefix trie (2406.07096; streaming 2605.18222). Share one trie across H;
  commit only what cannot change.
- Segmentation-free GOP (2507.16838, 2506.02080). The principled form of M3's text-only mistake
  variants; '.?' on the first unit after a pause.
- Prefix bias in open-vocabulary KWS (2602.08930). Normalise LLR per unit or over the divergent
  part. Note: S1 pairwise rankings are invariant to a shared prefix; only margins change.
- Music score following:
  - position-independent jump prior (Nakamura 1512.07748);
  - two-resolution override (Brazier 2105.08531);
  - silence-gated break mode (CODA 2607.21899, 59/63 jumps after a > 500 ms break, unverified);
  - Matchmaker (2510.10087): HMM without a duration model 37.5% vs OLTW 84.8% within 500 ms.
- Reading tutors: pace prediction 264 -> 87 ms with a forward bias (NLP4CALL 2026); pointer network
  65-88% (2310.11486). Useful as baselines and metric design (exact/near accuracy), not as
  architectures.
- Dead for us: WCTC-biasing/DYNAC in-encoder prompting (M4 killed by E0); prompted Whisper (offline
  AED).
- Quran data: IqraEval/IQRA 2026, QuranMB.v2, Muaalem sifat heads, Tadabur. QuranMB uses instructed
  and TTS-injected mistakes, which conflicts with the respect rule; the user decides. Muaalem-style
  sifat auxiliary heads are a cheap rung idea.

**Compression and CPU** (measured here: BF16 weight pass 0.18 ms vs a frame of 1-1.3 ms)
- Mature: int8/int4 QAT for a 10 M Conformer (2305.16619: int8 lossless, int4 +0.2/+0.2, int2
  +0.6/+0.9). It only matters as a capacity lever (a 30-40 M int4 model in L3), and §8 says we are
  not purely capacity-bound.
- No x86 path or no evidence at d=192: ternary/1-bit (2505.21245), bitnet.cpp/T-MAC (DRAM-bound
  LLM regime), 2:4 sparsity, Monarch/BTT, KAN (MLP wins on audio), MoE (breaks L3 residency).
- Blank-triggered layer skipping (2401.02046) likely raises first-unit deletion. Reject.
- Do first: profile the non-GEMV ~0.8 ms (attention over W=64 x 12, depthwise conv, LN); ship the
  BF16 deploy path.

**Confidence, abstention, sequential decisions**
- Adopt now as evaluation, no ladder slot:
  - AUGRC risk-coverage per reading phase (2407.01032);
  - Learn-then-Test for joint thresholds (2110.01052; loose with 17 amateur readings);
  - Tsallis entropy (2212.08703) as the baseline any learned gate must beat;
  - top-N-average online-garbage filler (the max filler bounds every path, so LLRs sit <= 0).
- Plausible: CUSUM for "lost" (ARL/EDD axes); MSPRT-TANDEM/LSEL as the S2 loss (2105.13636);
  FIRMBOUND time-binned thresholds; Mahalanobis on z_t as a non-posterior garbage input (utterance
  level only so far).
- Hype here: evidential DL (ICML/NeurIPS 2024 critiques); online ACI/PID without runtime labels.

**Unconventional**
- Small expected gain: BEST-RQ/NEST-RQ auxiliary loss (2405.04296, 2409.08680) with 570 h labelled;
  text-conditioned APC "surprise" head (unpublished).
- Dead or not usable:
  - SNN and HDC: no continuous-speech evidence, no x86 win;
  - kNN-CTC global retrieval (3 GB store, cross-domain loss);
  - RL lock policy (Dorfer 1807.06391 is the precedent; fit offline cost-sensitive on logged
    replays first);
  - TTA (SUTA/SAR): sharpens wrong locks and conflicts with the never-train-on-user-voice rule.

## 5. Open questions

1. Is the "same ayah >1 word" 52% share real? The cause table covers 3 long items, 27 episodes.
   Run it on all 33 long items and on amateur, and split by held unit, onset age and landing vs
   drift. N2 and F2 depend on it.
2. Why does O-land make amateur worse (2.63 -> 2.83)? Only 17/104 readings are precision-scored and
   the CI is [1.37, 3.71]. Before any model rung targets amateur, check whether the amateur gate is
   measurable at this n.
3. Is a2's §8 deficit calibration or position? Confounds: noise bank vs 4x steps. The N1a/N1b
   tempering control settles which.
4. Can a differentiable surrogate that omits q dynamics, fit/push and global landing rank arms like
   the real Follow (rho >= 0.9 per event)? If not, N1 falls back to AWP-style sampled alignments
   ranked by a real Follow replay (non-differentiable MBR).
5. Where does the non-GEMV ~0.8 ms per frame go? Profile before any compression or capacity bet.
6. Lag-symmetric vs lag-only KD, a full-context teacher, and a KD weight of ~100 (Delayed-KD): which
   one moves deletion without +20 ms?
7. Licence and respect-rule status of QuranMB.v2 / Iqra_Extra / Tadabur as held-out real-mistake or
   extra-reciter data. This needs a user decision.
8. Unchecked prior art: the skeptic search budget ran out for C1, C2, C3, C4, C5 and F6. Before
   claiming novelty in any write-up, search lyrics-following, read-along/reading-tutor (ICASSP and
   Interspeech 2024-26) and ISMIR for a loss through an online follower's filtered posterior.
9. Several key numbers come from 2026 preprint abstracts or summaries: streaming CTC-WS, CORD-KWS,
   CODA, TalTech, E-Gaborformer, Selective Lookahead. Read the full tables before relying on them.
