# Angle A: prompted verifier head (PV)

Status: design only. Nothing here has been built, trained or measured.
Every number marked *est.* is an estimate. All other numbers are taken from the code or from docs/latency/scores.md.

## 0. One-paragraph summary

- **Encoder and CTC head stay text-blind and frozen.** They are X7R1's, bit for bit.
- **The new part is a ~65k-parameter head.** It reads the encoder's last hidden row (192-d, the row the CTC head reads) and scores a **set of ≤ 16 text hypotheses** that the tracker supplies.
- **Each hypothesis is a 20-unit window of chain text around an anchor position.** The window holds 12 units already heard and 8 units ahead.
- **The head is a pointer/keyword-spotting model.** Each frame gets a softmax over {blank, the 20 prompt slots, garbage}.
- **A free-edge CTC forward over the last 32 frames gives each hypothesis a log-likelihood ratio** against a text-blind filler path.
- **The tracker consumes these scores in three gated ways:**
  - a **lock veto and promote** rule (precision first);
  - a **rate-limited reweight of alpha mass** in each hypothesis's window;
  - an **onset boost** on the first units of the expected next ayah after a pause.
- **Mistake flags are a separate, gated output.** They come from hypotheses of type skip, repeat or restart and from in-word variants.
- **The prompt-free path is unchanged.** Because the encoder is text-blind, the head can be replayed closed-loop from precomputed hidden rows. The matrix needs no new streaming source.

## 1. What it can and cannot move

| target | can PV move it? | why |
|---|---|---|
| long wrong/min (X7R1 0.321 → ≤ 0.266) | yes | Wrong episodes are counted only while Locked (latency_prec.rs:75). A veto demotes a lock whose window text is contradicted. The reweight moves mass to the competitor the head prefers. |
| far/min (0.084 → ≤ 0.063) | yes | Far wrongs follow jumps (DESIGN §wrong-lock analysis). A landing is vetoed until its window text is confirmed. |
| amateur wrong/min (2.63 → ≤ 1.56) | partly | The garbage veto ("the window matches no hypothesis") stops Locked claims on unintelligible audio. This is the largest gap and the least certain gain. |
| on→Locked p50/p90 | keep; small gain possible | A veto adds no wait when the head agrees. Promote (§5.1) can lock earlier when the filter mass is split among competitors with *different* text. |
| first-unit deletion `del%` | **no, as defined** | `del%` is `post == Miss` on the CTC posterior row (latency_metrics.rs:51; latency_matrix.rs:99). That row is unchanged here. PV acts on the *consequence*, the on→Locked p90 tail, through the onset boost. A new column `delv%` (§7) measures onsets that neither the CTC spike nor the primed head caught. Cutting `del%` itself needs the prompt inside the encoder (another angle). |
| cold start (mean 2364, p90 3.6 s) | small | In Searching there is no trusted prompt. The head scores alpha's N-best and the page starts, and only promote with a strict margin helps. It does not fix the encoder's p90 regression. |
| Abdal exact, dev PER | unchanged by construction / small | The CTC row and the decoder are unchanged, so PER is identical. Abdal can move through the tracker and is gated. |

## 2. Architecture and shapes

### 2.1 Frame side (shared by all hypotheses)

```
h_t   : [192]      encoder's final post-block row (Stream::emit's x before `head`, stream.rs:196-208)
q_t   : [64]       = DwConv_k3_causal( Linear_192→64( LN(h_t) ) )           12.3k MACs/frame
b_t   : scalar     blank logit  = w_b·q_t + c_b
g_t   : scalar     garbage/filler logit = w_g·q_t + c_g + w_m·max_nonblank(logp_t)
```

- **Timing.** Frame t here is the frame the CTC head releases. That is encoder frame t−R, released at 40(t+R)+85 ms (mod.rs:74-80). The head adds **no lookahead and no extra frame of latency**.
- **Ring.** The last W = 32 rows of q_t (8 KB) are kept so that a newly proposed hypothesis can be scored over the past 1.28 s.

### 2.2 Prompt side (per hypothesis, cached)

The prompt holds chain positions j ∈ [a−12, a+8), where a is the hypothesis's anchor: P = 20 tokens.
Positions before the ayah start (or before a pause the tracker saw) are padded. The padding rule is the same as for context_hashes, so a reader starting an ayah gives no evidence of what came before.

Token features: 102 values, one-hot or binary, all read from `Chain`:

| feature | width |
|---|---|
| unit | 36 |
| alt unit | 36 (×0.5) |
| opt | 1 |
| word start | 1 |
| ayah start | 1 |
| wasl | 1 |
| pause-form | 1 |
| madd class (none / 2 / 4–5 / 6) | 4 |
| hold (shadda) | 1 |
| relative offset bucket j−a ∈ −12..+7 | 20 |

```
e     : [20,102] → Linear 102→64                                    6.5k params
2 × { LN, DwConv_k5 over tokens, FFN 64→128→64 (SiLU), residual }    ~34k params
key   : [20,64] = Linear 64→64 ;  val (unused in v1)
```

- **Cost.** About 1.0 M MACs per new prompt (*est.* 0.1 ms on one thread).
- **Cache.** An LRU of 256 entries, keyed by (anchor word, variant id).
- **Keying.** A hypothesis is keyed by its word, not its unit, so the prompt stays fixed while the reader moves through the word.
- **Slot index inside the window.** It comes from the anchor offset at scoring time. A prompt is re-anchored only when the word changes.

### 2.3 Pointer scores and the per-hypothesis CTC

```
z_{t,h} = [ b_t , q_t·key_{h,0..19}/8 + o_{0..19} , g_t ]   : [22]  (o: learned per-offset bias)
π_{t,h} = softmax(z_{t,h})                                    1.3k MACs per (t,h)
```

- **Match score s_h(t):** the free-edge CTC log-likelihood of the 32-frame window. Its targets are slot indices in increasing order: a contiguous run of slots, starting anywhere in the past part of the window and ending anywhere.
  - The forward runs over 2·20+1 states plus a garbage self-loop. qv-nn's ctc supports arbitrary class counts and free edges (loss/ctc/batch.rs, `Edges`).
- **Filler score f(t):** the log-likelihood of the window under {blank, garbage} alone.
- **Calibrated output:** λ_h = a_k·(s_h − f)/W + b_k, where k is the hypothesis type. Two scalars per type are fitted by logistic regression on held-out public data, and P(match) = σ(λ_h).
- **Per-slot onset posterior:** π_{t,h}[slot of first future unit].
- **Incremental update.** A hypothesis that persists from frame t−1 needs only one new forward column (~1.3k MACs). A new one is scored over the whole ring (32 × 1.3k + forward ≈ 45k MACs).

### 2.4 Cost per frame (est.)

| part | MACs | under-load ms/s (est.) |
|---|---|---|
| frame side | 12k | 0.1 |
| 16 persistent hypotheses | 21k | 0.2 |
| new hypotheses, ~10/s average, ≤ 6 per frame (the rest wait one frame) | ~10 M/s | 1.5–2.5 |
| hypothesis generation + tracker hooks (N-best over ~490 block maxima, windows ≤ 16 × 20 positions) | — | 0.5–1.0 |
| **total** | | **≈ 2.5–4 ms/s** |

- **Against the budget.** X7R1 (43.2) plus PV comes to about 46–47 model ms/s, under the 48.9 budget. Headroom under load is only about 5.7 ms/s.
- **Fallback if over budget.** Score persistent hypotheses every second frame, and cap new prompts at 3 per frame.
- **Hypothesis count.** The steady-state cost of a hypothesis is tiny, so N could reach 32–64. The binding limit is the burst of new prompts at onsets, which is why N is 16.

## 3. Runtime hypothesis set (≤ 16, deduplicated by prompt text)

The set is built at the end of frame t−1 from tracker state, and the head scores frame t. This respects the rule that a prompt may use state only up to t−R−1 (stream.rs:238-241).
**Hypotheses with identical token sequences are merged.** Audio cannot separate them, so they share one score and the head never claims to split exact look-alikes.

| # | type | anchor(s) | when |
|---|---|---|---|
| 1 | expected | `top` | always (if Searching: the best alpha mode) |
| ≤3 | filter modes | argmax of the next highest `block_max` blocks (BLOCK = 1024, lib.rs:26) that are > 30 positions from `top` and differ in context hash | always |
| ≤2 | adjacent ayah | next ayah's first word; previous ayah's last word | next: within 2 words of ayah end or Paused; prev: first 1.5 s of an ayah (transition lag) |
| ≤2 | repeat / restart | current word −1; current ayah start (or waqf segment start) | Locked/Tentative |
| ≤2 | skip | word +2; ayah +2's first word | skip-word always; skip-ayah when Paused at an ayah end |
| ≤2 | look-alike | `slide_edges` continuations of the run containing `top` (chain.rs:217); `Pointer.alts` whose continuation differs | inside a shared run, or within 3 words of its end |
| ≤2 | jump landing | the 2 heaviest of `jumps()`' landings (lib.rs:570), mostly page starts and the current surah | onset after a pause, Searching |
| ≤4 | in-word variant (§3.1) | `top` with one edit inside the next 2 words | only Locked with c ≥ 0.8 for ≥ 1 s; these fill any free slots and are never scored before place hypotheses |

Priority when more than 16 apply: rows 1, 2, 3, 6, 4, 7, 5, 8.

### 3.1 In-word variants (public knowledge only)

- **Substitution.** Use `twin_table` (lib.rs:1785) plus the pairs H/h, th/s, E/', D/Z, S/s, T/t, k/q, gh/kh, a/i/u.
  - Weights come from a confusion matrix that X7R1's greedy decoding gives on **public** dev (EveryAyah held-out reciters, data/feats-dev): edit alignment of greedy units against `span_units`.
- **Deletion** of one unit; **insertion** of a doubled unit or an added short vowel.
- **Length:** short↔long vowel (a↔A, i↔I, u↔U). The madd class changes 2↔6 through the token's madd feature, and the hold flag is dropped (shadda).
- **Selection.** Pick the top 4 by w(edit) × (edit within the units the head will hear in the next ~0.5 s).

## 4. Training without real mistake recordings

### 4.0 Data and preprocessing (local, public only)

- **Corpus.** Use the X6 corpus dirs (nn_data.rs:14) with the same exclusions: bench reciters, amateur test/dev, the tlog pace filter.
  - **Never** use data/feats-user-*, data/feats-xp-train, runs/personal*, or ~/.local/share/quran-eg/recordings.
  - Take a 100 h stratified subset: about 60 h of EveryAyah/zaib/site and 40 h of tlog.
- **Hidden cache.** Run a forward pass of the frozen X7R1 (batched nn-post path) and store h_t and logp_t.
  - Size: 9 M frames × 192 × f16 ≈ 3.5 GB under data/hid-x7r1/. *est.* 20 min CPU.
- **Alignment.** Run `qv_track::align::viterbi` over the chain positions of each utterance's ayahs (align.rs:14).
  - Inputs: the frozen model's logp. The G-B chunk-8 KD teacher can be used as an alternative aligner; this is inference only, so it is allowed.
  - Output: frame → chain position p*(t), and word boundaries.
  - Forced alignment must place the first unit even where the greedy output deletes it. That gives onset frames.
  - **These sidecars are reference-derived: local only. Never commit or upload them.**
- **On-policy hypothesis logs.** Run the real `Tracker` over each training reading's logp to make the sets realistic.
  - Build readings with data.rs mixing (context/concat/gap) so the tracker has transitions and pauses.
  - Log the §3 set every 4 frames: about 2.3 M decision examples.
  - *est.* 15 min with 6 jobs.
  - Round 2 (DAgger) repeats this with the head in the loop.

### 4.1 Label rule (shared by every type)

At decision frame t, hypothesis h:
- **Match** if one of these holds:
  - |a_h − p*(t)| ≤ 1 unit within the same word;
  - context_hash(a_h) = context_hash(p*(t)), which covers identical openings and look-alike runs before they diverge.
- **Ignore** (weight 0) when 2–3 units off within the same word.
- **Mismatch** otherwise.

### 4.2 Per hypothesis type

| type | positive audio | negative construction | notes |
|---|---|---|---|
| expected / jitter | real audio, anchor = p*(t) ± 0–1 | — | Real tracker anchors come from the logs. |
| adjacent ayah, transition | real audio at ayah joins (data.rs concat / Whole prefix) | prompt = the other side of the join | The hardest common case at transitions. |
| filter modes, jump landing, far | — | prompts from the logged modes and from samples of the `jumps()` distribution (back 3 ayahs, fwd 2, page, surah, global) | Matches the runtime candidates. |
| look-alike | real audio inside a shared run → match (same hash) | the twin's continuation after divergence → mismatch | Uses all 25,480 slide edges; the most informative examples, weight ×3. |
| skip / repeat / restart (text side) | — | anchor at word ±1/+2, ayah start, on correct audio | Teaches "you are not there". |
| skip / repeat / restart / slide / far jump (audio side, **spliced**) | spliced fbank, encoded fresh by the frozen encoder; the truth track follows the splice | the pre-splice *expected* continuation becomes a mismatch after the splice | See §4.3. |
| in-word edit (prompt side) | — | correct audio, prompt with one §3.1 edit: mismatch only if the edited unit's aligned frames lie ≥ 2 frames before t, otherwise still match | Teaches localisation, not "edited = wrong". |
| madd / shadda duration (audio side, experimental) | aligned vowel/consonant segment time-compressed 3× (6→2 counts) or stretched 3× in the fbank domain | original prompt → mismatch; prompt with the matching madd class → match | Synthetic; trusted only as §6 says. |
| none / garbage | — | non-Quran speech: the leading "other speech" of tlog clips that latency_verify flags (`opens == false`), noise, mumble augmentation, pauses | Trains g_t and the garbage veto. |

### 4.3 Splice set (audio-side mistakes, ≈ 50 h, fresh encoder forward ≈ 5 min)

Splices follow errbench's forced-alignment method (errbench.rs:16-40). Use the same reciter only, and cross-fade 2 frames at word boundaries in the fbank domain.

- **Skip word:** drop word k.
- **Repeat:** duplicate words k−j..k, with j ∈ {0, 1, 2}.
- **Restart:** after word k, go back to the ayah start, with a 0–600 ms gap.
- **Skip ayah:** v then v+2.
- **Slide:** ayah A up to the end of the shared run, then B's continuation. Both come from the same EveryAyah reciter, which has the full Quran.
- **Far jump:** a pause, then a random ayah drawn from the `jumps()` distribution.

The hidden states must be **re-encoded** from the spliced fbank, because the encoder's 64-frame band leaks across a splice. Splicing cached h_t would teach the head on impossible inputs.

### 4.4 Loss (all in qv-nn, std-only)

```
L = L_ctc + 0.5·L_garb + 0.5·L_on + 0.25·L_match
```

- **L_ctc:** CTC over the 22-class pointer softmax for matching hypotheses. The target is the slot sequence heard in the window, with free edges. Reuse loss/ctc/batch.rs with c = 22.
- **L_garb:** masked CE (loss/ce.rs) toward garbage on mismatching hypotheses' frames after divergence, and toward blank on pause frames.
- **L_on:** masked CE toward slot 0 of the future part at the forced-aligned onset frame (±1 frame) of the first unit after a pause, for the expected / adjacent / restart / skip hypothesis that matches.
- **L_match:** a logistic loss on (s_h − f)/W against the match label. Use the 2-class log-softmax with ce.rs.
- **Optimiser.** AdamW from optim.rs; the encoder is frozen.
- **Batches.** 64 windows × ≤ 16 hypotheses.
- **Cost.** About 3 epochs over 2.3 M decisions: *est.* 2–3 CPU h on 6 threads, peak RSS < 1.5 GB (the hidden cache is mmapped).
- **Calibration.** Per-type (a_k, b_k) fitted on a held-out public split (EveryAyah held-out reciters + feats-tlog-dev).

## 5. How the tracker uses it (behind `QV_X_VERIFY=veto,reweight,promote,onset`)

### 5.0 New API in qv-track (new file hyp.rs; small hooks in lib.rs)

```rust
pub struct Hyp { kind: Kind, anchor: usize, word: u32, tokens: [Tok; 20], variant: Option<Edit> }
pub struct Verdict { llr: f32, onset: f32 }   // calibrated λ_h, π at first future slot
impl Tracker {
    pub fn hypotheses(&self, out: &mut Vec<Hyp>);                 // §3, from state after frame t−1
    pub fn push_frame_v(&mut self, logp, energy, voice, v: &[Verdict]) -> Option<Pointer>;
}
```

Order per frame t:
1. The hypotheses are already built from the state at t−1.
2. The head scores frame t.
3. `push_frame_v` runs the usual dense step with the onset boost on the sparse positions.
4. Reweight, renormalise.
5. Determine the state with veto and promote.
6. Build the Pointer.

### 5.1 The four uses, enabled in this order

1. **veto** (precision):
   - Locked becomes Tentative if, for 2 consecutive decisions, either (a) max over distinct-text hypotheses h of λ_h − λ_H0 > τ_v (start at 1.0), or (b) σ(λ_H0) < 0.2 *and* σ(λ_h) < 0.5 for every h (garbage veto).
   - It never delays a lock where the head has no opinion.
2. **reweight** (sparse correction, keeps step::dense class-only):
   - Every 4 frames, after renormalisation, multiply alpha over each place hypothesis's positions [a−3, a+3] by exp(β·clamp(λ_h − λ̄, −2, 2)) and renormalise again.
   - λ̄ is the log-mean-exp of λ over the set; start with β = 0.25.
   - Hypotheses with identical text get equal factors, so exact look-alike mass is untouched.
   - The rate limit (≤ 0.5 nats per 160 ms) is there because the head's evidence is correlated with the CTC row that the filter already used.
3. **onset** (after a pause):
   - While Paused, or within 10 frames of an onset, the first 2 units of each expected / adjacent / restart / skip hypothesis with σ(λ_h) > 0.3 get emission m' = max(m, 0.5·π_{t,h}).
   - These positions are added to the `irregular` exact-redo list (lib.rs:980-984): at most 16 × 2 positions.
   - The boost lets the filter advance on a primed onset that the CTC head under-spiked. The unboosted twin hypotheses compete for the same frame.
4. **promote** (speed, last and strictest):
   - Tentative becomes Locked at c ≥ 0.45 (the usual threshold is 0.6) if λ_H0 − max λ_other > 3 and σ(λ_H0) > 0.9.
   - In Searching, it is allowed only over the page/N-best set and only with margin 4.

### 5.2 Mistake flags: the second output, which never moves the pointer

- **Raising a flag.** A flag is raised only when all of these hold:
  - the tracker has been Locked with c ≥ 0.8 for ≥ 1 s;
  - no place veto is active;
  - a skip/repeat/restart/slide hypothesis, or an in-word variant, beats H0 by λ ≥ τ_m for ≥ 3 decisions.
- **Reporting.** A flag is reported once the word has ended, in `Pointer.flag: Option<(Kind, word, unit, conf)>`.
- **Place-type winners also feed the reweight**, and so move the pointer the normal way. In-word winners never feed it.

## 6. What the mistake output can and cannot be trusted for

| claim | learnable from correct public audio? | trust |
|---|---|---|
| skipped word / ayah, repeated word / phrase, restart, slide into a twin, far jump | yes: real audio of the actual path, spliced (§4.3) | usable once M1 and M4 pass (§7) |
| whole-word substitution | partly (text-side negatives; errbench: 62% today) | hint only |
| letter substitution to another *inventory* phoneme (H for h, s for th, ' for E) | **partly** | experimental, off by default |
| harakat swap (a/i/u), dropped or added unit | same reasoning as letter substitution | experimental |
| madd 2 vs 6, shadda dropped | only as synthetic duration stretches | experimental; gross errors only |
| makhraj quality, partial emphasis, weak ghunnah, qalqalah, tafkhim, subtle madd counts (4 vs 5) | **no**: no public labels, and the units do not encode it | never claimed |
| anything inside an identical-text look-alike | no information in the audio | never claimed |

How far the letter, harakat and length claims reach:
- **Letter substitution.** Correct audio of h in other words, scored against a prompt that says H, teaches "audio has h where the prompt says H = mismatch". A reader who clearly says h for H is the same event seen from the prompt side.
  - The model never hears *this word* said wrongly, though. Coarticulation and partial errors differ, so recall on real mistakes is **unknown**.
  - Only the false-flag rate on correct reading is measurable.
- **Harakat swap, dropped or added unit.** The units merge repeats (reference.rs:143, 181), so a doubled unit is not a unit.
- **Madd and shadda.** There are no real errors to learn from. The stretch only approximates a reader's timing.

## 7. Measuring mistake detection on public data only

| bench | build | metrics |
|---|---|---|
| **M1 splice bench** | Extend errbench: 40 ayahs × 3 held-out EveryAyah reciters (bench reciters, never in training). Add skip-ayah, restart, slide (bench-slides' 30 edges) and far jump to omit/repeat/substitute. | Per type: recall within 1.5 s; word localisation (±1 word); detection delay; false flags/min on the untouched copies. |
| **M2 misfiled tlog clips** | Amateur and tlog-dev clips that latency_verify (Whole and Consensus, latency_verify.rs:1-60) says do **not** hold their filed ayah, or open with other speech. These are real label≠audio cases. Pseudo-truth is used only where Whole and Consensus agree. | AUC of λ(prompt = filed label) between kept and rejected clips; accuracy of "which neighbour" (prev/next) among the rejected. |
| **M3 RetaSy bad/good** | data/feats-retasy-{bad,good}: 32/23 held out, clip-level labels. | Clip AUC of min over words of λ_H0 vs clipeval's 0.72 (clipeval.rs:43). |
| **M4 false flags on correct reading** | Long public set + verified amateur readings (the matrix's own items). | Flags/min. Gate before any UI: ≤ 0.2/min professional, ≤ 1.0/min verified amateur. |
| **M5 prompt-perturbation bench** | Held-out correct audio. The text is edited per §3.1 (substitution / vowel / length / deletion), plus the §4.3 duration-stretch audio. | Detection rate vs false flags (a proxy for letter-level recall; reported as a proxy, never as recall on real mistakes). |
| **Hypothesis accuracy (new matrix column)** | At every decision on the long and amateur sets: is argmax-λ's anchor the truth word (±1)? | `hyp.acc%`, `hyp.cover%` (truth in set), `veto/min`, `veto.wrong%` (vetoes of correct locks), `delv%` (onset missed by both the CTC spike and π slot 0 within 2 s). |

## 8. Harness and qv-nn integration

- **qv-nn (new files):**
  - `model/verifier.rs`: params, batched forward/backward, and a t=1 scorer with q ring and prompt cache;
  - `ops/ptr.rs`: pointer logits as a [W×64]·[64×20] GEMM per hypothesis, through gemm/;
  - a trainer bin, reusing optim.rs, ckpt.rs, loss/ctc and loss/ce.
  - `Stream` would gain `push_hidden` (or `emit` would return x too) so the listener gets h_t.
- **nn-post:** `--hidden` writes `DIR/<item>.hid` (f16 × 192 per frame) next to `.logp`, plus long/ and amateur/.
- **Matrix:**
  - `--post-arm NAME=DIR:R:STEP_MS:pv=HEAD.qvw` gives a `Src::Post` whose `Follow` owns a `Verifier`.
  - `Follow::frame` gets the hidden row and calls `hypotheses` → score → `push_frame_v`.
  - The encoder is text-blind, so precomputed `.hid` makes this **closed-loop and exact**. No interleaved Stream source is needed (that gap exists only for prompts inside the encoder).
  - `cost.model_ms/s` must add the head's measured time.
- **Legacy columns:** set `QV_BENCH_NN=<qvw>:R QV_BENCH_PV=<head>` in bench_feed. It computes the hidden rows along with the nn_post posteriors.
- **Listener:** this waits for X9 (per-frame qv-nn listener). listen.rs runs Burn FastStream today, with no qv_nn.
- **Kaggle:** not needed; it is all CPU. If it is ever used, the alignments, prompts and on-policy logs must be rebuilt in-session after `qv ref --from-api` (scripts/kaggle/run-g.sh:183). Only audio-derived hidden caches may be uploaded.

## 9. First experiment (cheapest decisive)

### E0a: coverage, no model

- **Run.** Replay X7R1's existing `.logp` posteriors through the matrix's open-loop path with a logging hook. At the start of every wrong episode (long and amateur sets), record:
  - the §3 hypothesis set;
  - whether the truth word (±1) is in it;
  - whether the truth text differs from the shown text over the last 12 units.
- **Output.** `cover%` and `distinct%` per set.

### E0b: V0, untrained KWS verifier

- **Scoring.** The same pointer CTC, but with π taken from X7R1's own 36-class logp:
  - slot k uses the log-prob of its unit (plus alt);
  - garbage uses the log of the maximum non-blank probability.
  - No parameters.
- **Uses.** veto + reweight only.
- **Tuning.** τ_v ∈ {0.5, 1, 2} and β ∈ {0.1, 0.25}, tuned on feats-tlog-dev and the EveryAyah held-out dev, not on the scoreboard sets.
- **Run.** One matrix with arms A1, X7R1 and X7R1+V0, lead on, paired bootstrap vs A1.

### Rules

- **Kill Angle A** if either:
  - `cover%` < 40% on long or on amateur;
  - V0 cuts neither long nor amateur wrong/min by ≥ 15% relative at ≤ +30 ms on→L p90, **and** `distinct%` < 60%.
- **Ship the V0 integration and train V1** (the learned head, §4) if V0 meets every one of these:
  - long wrong/min ≤ 0.266 (point);
  - far ≤ 0.070;
  - amateur ≤ 2.2;
  - on→L p50 ≤ 210 and p90 ≤ 500;
  - scenario/single WL and Abdal within the P-gate.
- **If V0 is null but coverage is ≥ 60%:** train V1 once.
- **V1 success:** the full P-gate holds: long ≤ 0.266, far ≤ 0.063, amateur ≤ 1.56, Abdal ≥ 93.67, dev PER ≤ 61.92, dev del ≤ 26.6, WL checks. In addition:
  - on→L p50 ≤ 200 and p90 ≤ 490;
  - cold mean ≤ 2364;
  - `veto.wrong%` ≤ 1%, in the spirit of X12's retraction cap.
- **V1 kill:** otherwise.

## 10. Risks

- **Double-counting evidence.** The head reads the same encoder as the CTC row, so its LLR is correlated with the filter's evidence and can over-concentrate mass.
  - Mitigations: veto first, a small and rate-limited β, calibration per type.
- **Veto timing.** A veto that lags still counts an episode. One that over-fires drops continuity (`cont.running`) and Abdal.
- **Distribution shift.** Hypotheses at training time differ from the tracker's at run time. On-policy logs plus one DAgger round mitigate this.
  - Alignment noise: labels come from Viterbi on the same model family, with about ±40 ms boundaries.
- **Tied to X7R1.** The head depends on X7R1's hidden space. Any encoder change (chunk-2 KD, X13) needs a re-cache and retrain: *est.* 3 h CPU.
- **Onset bursts.** New prompts arrive in bursts at onsets, which can hurt step p99. The per-frame cap defers them by one frame.
- **Budget.** It is tight: 43.2 + ~3–4 ms/s against 48.9, and load-dependent (43–52 measured).
- **Deletion.** `del%` cannot improve under this angle. The deletion goal is met only through on→L p90 and `delv%`.
- **Mistake recall is unmeasurable** for real letter/harakat mistakes. Only false-flag rates and synthetic proxies can be measured.
- **Data rules.** Alignment sidecars and on-policy logs are reference-derived and must stay local.
