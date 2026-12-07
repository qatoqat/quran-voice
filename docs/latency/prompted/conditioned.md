# Angle C: a text-conditioned acoustic model with a hypothesis set ("PX")

Status: design only. Nothing here was built, trained or run. Paths are relative to the repo root.

## 0. Summary

- **What it is.** The frozen X7R1 trunk (12 blocks, R=1) stays as it is. A small set-conditioned adapter of about 0.2 M parameters sits after block 11 and before the head.
- **What the adapter reads.** Each frame it cross-attends to one token set: the union of K chain windows, where each window is one hypothesis about where the reader is (continue, skip, repeat, restart, adjacent ayah, mutashabih twin, alternative mode of alpha), plus a learned null token.
- **What it emits.** Three outputs from one pass:
  - **p0**: the unchanged X7R1 posteriors. They still drive the dense filter, so the class-only SIMD step is untouched.
  - **p_c**: posteriors conditioned on the set. They are used only inside the tracker's exact-redo window.
  - **a**: a pointer distribution over the set's tokens plus null. It is applied as a sparse correction that conserves mass.
  - A separate gated head scores in-word variants (letter, harakat and madd substitutions, dropped or added units) against their base words.
- **Why several hypotheses don't multiply encoder cost.** All hypotheses sit in one key set, so the encoder runs once. Each extra token costs about 160 MACs per frame. The whole adapter is about 0.3 M MACs per frame (≈ 1.5–2.5 ms/s), against about 9 M for the trunk.
- **How confirmation bias is handled.** By construction, not by hope:
  1. The set is unordered, and its tokens carry no "expected" label and no prior, so the model can only judge acoustics.
  2. The correction only redistributes mass *within* the set. It can never pull mass from outside into the set.
  3. The null output can only push mass *out* (it raises jump mass).
  4. The conditioned posteriors are biased toward the whole set, competitors included, never toward the expected window alone.
  5. With no position (cold start), the set is empty and the arm is X7R1 bit for bit.
- **First experiment.** Zero-training: an oracle-pointer replay of X7R1's existing posteriors, plus classification of wrong-place episodes by cause and whether the set covers them (§8). It decides whether this angle can pass the P-gate before a single weight is trained.

## 1. Where it sits in the network

The model is X7R1 (`Config::default` shapes, `MaskCfg::Band{w:64, r:1, at:9}`, shifted U-Net). Stream emits frame t−R at `Stream::emit` (crates/qv-nn/src/model/stream.rs:198-211). That call runs block `at`=9 with keys up to t, then blocks 10 and 11, then the head.

**Insertion point.** The adapter goes after block 11's `final_norm` and before `head`. It runs inside `emit`, so the prompt it uses was built from tracker state after frame t−R−1, which is one frame old, the freshest possible. Anything injected before block `at` would be R+1 frames stale, and inner blocks would be staler still.

```
x_t      = Stream trunk row at frame t−R        [192]       (block 11 output, already LN'd)
p0       = log_softmax(head · x_t)                [36]        (= X7R1, bit-identical)
S_t      = token set built by the tracker         [n ≤ 384] + null
q_t      = W_Q · LN_q(x_t)                        [96] = 3 heads × 32
a_t      = softmax_{S_t ∪ null}(q⁰·K⁰ / √32)      [n+1]       pointer head (head 0)
ctx_t    = Σ softmax(q^{1,2}·K^{1,2}/√32)·V       [64]        conditioning heads 1-2 (with null)
x'       = x_t + tanh(g) · W_O · ctx_t            [192]       g zero-initialised
x''      = x' + W_b · SiLU(W_a · LN_a(x'))        [192]       192→384→192
p_c      = log_softmax(head · LN_c(x''))          [36]        head weights shared with p0 (frozen)
```

**Two variants:**
- **C1 (recommended).** The adapter sits after block 11 as above. One trunk pass serves p0, p_c and a, and the adapter's cost is about 3% of the trunk.
- **C2 (escalation only).** Cross-attention goes inside post blocks 10 and 11, between self-attention and conv. Their outputs then become prompt-dependent, so p0 needs a second pass through blocks 10–11, with their own K/V and conv rings. That costs about 1.75 M MACs, or +0.2–0.35 ms/frame (+5–9 ms/s). Under load this breaks the 48.9 ms/s budget (43.2 + about 8), so C2 is only on the table once the BF16 GEMV path (crates/qv-nn/src/gemm/bf16.rs) ships. Try it only if C1's pointer accuracy misses the E1 bar (§8).

## 2. Tokens: what a hypothesis looks like

**A hypothesis** is a window of chain positions `[j−4, j+12)`: 4 units back, as an anchor for what was just heard, and 12 ahead, about 1.2–1.7 s at 7–10 units/s. Windows from different hypotheses that share chain positions are deduplicated, **so the set is a set of chain positions, not of windows.** This means a token's features cannot depend on which window brought it in, and that is deliberate: it is what keeps the model blind to which window is "expected".

**Per-token integer features**, all read from `Chain` arrays (crates/qv-track/src/chain.rs:4-31), so nothing is precomputed or shipped:

| feature | values | source |
|---|---|---|
| unit | 36 | `unit[j]` |
| alt unit | 36 (0 = none) | `alt[j]` |
| madd class | {none, 2, 4–5, 6} | `madd[j]` (MADD_*) |
| hold (shadda/ghunnah) | {0, 1, 2} | `hold[j]` |
| opt, wasl | bits | `opt[j]`, `wasl[j]` |
| word start / word end / ayah start / ayah end | bits | `word_start`, `verse` |
| waqf class at word end | 3 | `waqf` |
| context units | units at chain offsets −4..+2 (within the ayah, pad otherwise) | `unit[j+o]` |

**Token encoder**, cached per chain position in an LRU of 4096. It runs only when a position first enters any set, at about 20 k MACs per token:

```
e_j  = E_u[unit] + E_alt[alt] + W_f · flags                      [64]   (E: 36×64, W_f: 16×64)
c_j  = LN(e_j + Σ_{o=-4..2} D_o ⊙ e_{j+o})                       [64]   depthwise 7-tap over the chain
h_j  = c_j + W_2 · SiLU(W_1 · c_j)                                [64]   64→128→64
K_j  = W_K · h_j  [96],  V_j = W_V · h_j  [64]
```

**What the 7-unit context does.** It makes each token behave like a 7-gram. The audio query (64 frames of past context plus R=1 ahead) finds the token whose 7-gram matches what was just heard. Places whose text is identical get identical tokens, and therefore identical attention mass, so the adapter can never prefer one mutashabih twin over another; only the text after the divergence can. The context stops at the ayah start, as `context_hashes` does (chain.rs:200-211), so identical openings stay identical.

**Variant tokens** (in-word mistakes) are virtual: they are not chain positions. A variant is a copy of word w's units with one edit (§3.2). Its tokens are the positions whose 7-gram contains the edit, at most 7 per edit. They are scored only by the mistake head (§4.3). For tracking, their mass belongs to the base position.

## 3. Building the hypothesis set at run time

The set is built once per frame, in a new `qv-track/src/hyp.rs` that both the trainer and the tracker call. It reads tracker state after frame t−R−1:

- top j\*, its word w and verse v;
- state, `alts` (≤ 6, lib.rs:1214-1235), `slid`, and Paused at an ayah end;
- `slide_edges` and the `shared` flags (chain.rs:217-251), computed once at `Tracker::new`.

### 3.1 Place hypotheses (chain windows)

| id | when | window (start → 16 positions; deduped) | mirrors |
|---|---|---|---|
| H0 continue | always | [j\*−4, j\*+12) | advance/stay |
| H1 skip word | always | word_start[w+2] − 0 … +8 | skip edges (lib.rs:958-963) |
| H2 repeat word | always | word_start[w] … +8 | back landing |
| H3 restart ayah | always | first unit of v … +8 | 0.70 back share (lib.rs:570-633) |
| H4 back one ayah | always | first unit of v−1 … +8 | same |
| H5 next ayah | top within 2 words of the ayah end, or Paused at the ayah end | first unit of v+1 … +8, and v+2 (skip an ayah) | 0.12 forward share, anticipation |
| H6 twins | w is in a slide run, or within 2 words of a run's end | for up to 3 twins, the twin's continuation [end−4, end+12) | slide edges |
| H7 alpha modes | always | `alts` not already covered, ≤ 2 windows | the filter's own competitors |
| Hs search | Searching or Tentative with c < 0.35 | windows at the top-M local maxima of alpha over word starts, M ≤ 24 | cold start |

**Size.**
- Locked: ≤ 136 positions, typically about 70 after dedup (H0–H4 overlap).
- Searching: ≤ 384.
- **With no alpha modes (true cold start, nothing heard): the set is empty, the adapter is skipped, and the output is p0.**

### 3.2 In-word variants (mistake hypotheses)

Variants are generated for the words w and w+1, and only while Locked with c ≥ 0.6. Each word gets ≤ 8 variants, chosen from:

**Consonant substitution**, from a public-data confusion table that extends `twin_table` (lib.rs:1785-1798) with the missing articulatory pairs:
- H/h, th/s, E/', D/z, Z/z, k/q, g/kh, ' /E, S/s, T/t, D/d, dh/Z, z/dh, s/z;
- each pair weighted by the X7R1 confusion rate P(argmax = y | aligned x), measured on held-out bench-reciter public audio, local only.

**Other edits:**
- **Short-vowel substitution** among a/i/u, and short↔long (a/A, i/I, u/U).
- **Madd class**: 6→2 and 2→6 only. 4↔5 differences are legitimate under Hafs (munfasil and muttasil are variable, see check.rs munfasil_lambda), so they are never generated.
- **Hold**: dropping or adding shadda/ghunnah (hold 2↔0).
- **Dropped unit** (deletion of one required unit) and **added unit** (an insertion of a likely unit, i.e. the twin of a neighbour).

**Ranking.** Edits are ranked by confusion weight, and only those with weight above 0.02 are kept. Total ≤ 2 × 8 × 7 = 112 virtual tokens.

### 3.3 Rebuild cost

- Building the set: ≤ 20 µs per frame (index lookups plus dedup).
- Token encoding: 0–5 new positions per frame while Locked (the windows slide by about one unit per 3 frames), ≤ 100 k MACs. A full rebuild after a jump is about 2.5 M MACs once (≈ 0.3 ms, rare).

## 4. How the tracker uses the outputs

**What changes.** `Tracker::push_frame` gains an optional `Prompted { pc: &[f32;36], ptr: &[(u32 pos, f32 a)], null: f32, gate: bool }`. The dense step (`step::dense`, lib.rs:976) still takes p0, so the class-only property holds.

### 4.1 p_c inside the exact-redo window (tier T2)

For every position j in region `Q = [w_lo, w_hi+2) ∪ set positions` (`w_lo/w_hi` are top−30 and top+90 as today, lib.rs:918), compute `exact(j)` twice: once with p0's emission table and once with p_c's (two `em[64]` tables, and the closure runs twice on ≤ 260 positions). Then rescale:

```
M0 = Σ_{j∈Q} next₀[j],   Mc = Σ_{j∈Q} next_c[j]
next[j] = next_c[j] · M0 / Mc   for j ∈ Q
```

The result: the probability that the reader is somewhere in Q is exactly what p0 gave. Only the split *inside* Q (advance vs stay, which competitor) follows p_c. This is the lever for first-unit deletion after pauses. A boosted first-unit spike lets the advance out of the paused position win earlier, and it cannot inflate the window against far places.

### 4.2 Pointer correction (tier T1)

After the step, for set positions j, let a_j be the pointer mass on j, adding in the mass of variant tokens whose base is j. Then:

```
m_j    = clip( (a_j · n_S / (1 − a_null))^λ , e^−3, e^3 )      λ = 0.4 (tuned on dev, never on bench)
next[j] ← next[j] · m_j · (Σ_S next) / (Σ_S next · m)           (mass over S unchanged)
```

Twins with identical tokens get identical a_j, and so identical m_j: their relative alpha does not move until the text diverges, exactly as today.

### 4.3 Null escape

The null channel is the only way the set can lose against the outside, and it can act only by raising jump mass:

```
Z_t = Σ_{last 25 frames, voiced} [ log(a_null/(1−a_null)) − β ]      β calibrates 25% train vs runtime null rate
```

If Z_t > θ while Locked or Tentative:
- `lt ← max(lt, 0.05)`, i.e. Searching's jump mass, for the next 10 frames;
- the state is capped at Tentative.

The landing still needs p0 evidence, so a false null costs latency, not a wrong place. θ is set so that null escapes fire ≤ 0.2/min on the long set (pro audio, assumed correct).

### 4.4 Lock veto (tier T1b, precision lever)

Locked additionally requires that the pointer's argmax window contains top ±2 positions, or that the pointer is ambiguous only among positions whose context hashes are equal. Otherwise the state is Tentative. This trades a few ms of latency on the rare frames where the pointer disagrees for fewer wrong locks. Wrong/min is counted on the displayed state, so this is the most direct lever on the P-gate.

### 4.5 Mistake head (second output, gated)

For each variant word v with base tokens B_v and variant tokens V_v:
- The mistake head uses head 0's logits, softmaxed over B_v ∪ V_v only, so the tracking pointer is not diluted by variants.
- `LLR_v = mean over frames whose pointer argmax lies in word w [ logsumexp_{V_v} s − logsumexp_{B_v} s ]`.

A flag is raised at word exit only if all of these hold:
- the tracker was Locked with c ≥ 0.8 throughout the word;
- the null was never above 0.3;
- LLR_v ≥ θ_cat, where θ_cat is per category and set for ≤ 1 false flag per 10 min on held-out pro audio;
- at most one flag per word.

**Flags never feed back into tracking.** Place-level events (skip, repeat, restart, wrong ayah, twin slide) are read from the tracker's own moves plus the pointer. They are not separate classes.

## 5. Training

All new training is in qv-nn (std-only), on the X6 corpus (crates/qv/src/nn_data.rs:14; 570.8 h, 180,461 utterances). It excludes the bench reciters, held-out shards and duplicates, and every user-data directory. Nothing derived from ref.json (units, alignments, sets, confusion tables) leaves this machine. If a run ever moves to Kaggle, ref.json is rebuilt in the session with `qv ref --from-api` (scripts/kaggle/run-g.sh:183) and the alignments are recomputed there.

### 5.1 Prerequisite: per-frame truth positions in chain coordinates

1. **Alignment.** A new `qv nn-align` command runs X7R1 (R=1, batched forward, not stream) over every training utterance. It then runs `qv_track::align::viterbi(chain, logp, from, to)` (align.rs:14) over the chain positions of (surah, ayah_from..ayah_to), taken from `Chain::verse_first_word` and `word_start`.
   - Output: per utterance a `Vec<u32>` chain position per 40 ms frame, i.e. the last position entered, as the HMM means it, plus a confidence (Viterbi score per frame vs the greedy score).
   - It is stored next to the shards as `align-x7r1.bin`, about 200 MB, local only.
   - Utterances whose score per frame is below the 2nd percentile are dropped from prompt training (they keep CTC).
2. **Mixing.** `Item.key → shard.index` carries (surah, ayah) into the qv-nn Item. A new field `pos: Vec<u32>` is filled through data.rs mixing:
   - context, concat, gap and edge_pause shift or extend it;
   - pause frames repeat the last position;
   - an unlabelled Tail prefix gets `u32::MAX`, which means "don't care".
3. **No-label band.** A ±2-frame "don't care" band goes around every position change, which absorbs Viterbi boundary jitter.

### 5.2 Simulated tracker state, so training sees runtime-like sets

Per segment of 100 frames, an anchor trajectory is drawn:
- **Truth** (positions from 5.1) with probability 0.55, plus lag/lead noise drawn from X7R1's measured top−truth distribution on dev replays, mostly 0–2 units.
- **Anchor errors**, 0.20:
  - lag 5–30 units (transition lag);
  - top in the previous or next ayah;
  - top on a twin, if the segment is in a slide run;
  - a stale position 1–3 ayahs back.
- **Removed truth**, 0.10: the set is built normally, then every window that holds truth is deleted.
- **Empty set**, 0.10: prompt dropout.
- **Search mode**, 0.05: an Hs set of 8–24 windows, with truth present 60% of the time.

The set is built with **the same `hyp.rs` code** from the anchor at each frame. A segment's token pool is the union over its frames (≤ 400 tokens), with a per-frame mask selecting that frame's set. The cost is then T × pool rather than T × rebuild.

### 5.3 Synthetic place mistakes (splices on public audio, fbank level)

Shards are fbank rows, so every splice is done on 10 ms rows with a 2-row linear crossfade. Word boundaries come from 5.1, and each cut is moved to the lowest-energy frame within ±2 frames of the boundary.

| type | audio | truth positions | share of segments |
|---|---|---|---|
| skip word / skip 2 words | cut word w+1 (or w+1..w+2) | jump to the start of w+2 / w+3 | 0.05 |
| skip to the next ayah's start | cut the rest of the ayah | jump to v+1 | 0.02 |
| repeat word | duplicate word w (gap 0–300 ms) | back to the start of w | 0.04 |
| restart ayah | after word w ≥ 3, paste the ayah's own audio from its start | back to the first unit of v | 0.03 |
| twin slide | at a slide run's end in ayah A, continue with twin B's audio after the run, from the same reciter (EveryAyah reciters have the whole Quran; else skip the type) | B's continuation | 0.04 |
| back / forward ayah | concat mixing that already joins the previous ayah, with the anchor left in the wrong one | natural | (inside 5.2) |
| **control splice** | cut and rejoin at a word boundary with no edit (gap 0–60 ms), or swap a word for the same word's audio from another occurrence of identical text | unchanged | 0.06 |

**Why control splices matter.** They make a splice artifact carry no label. Without them, the model learns "discontinuity ⇒ mistake".

### 5.4 In-word mistakes: what correct public audio can and cannot teach

**The swap trick.** Tokens carry no "reference" label, so the model only ever answers "which token string fits this audio". On correct recitation of text T, presented with base = edit(T) and variant = T, the *variant* wins: that is a mistake-flag positive with real, natural acoustics, and no splicing. Presented with base = T and variant = edit(T), the base wins: a negative. Variants are added to 40% of segments, half in swapped form.

**Learnable from correct public audio:**
- **Letter-pair discrimination in context** (H vs h, th vs s, E vs ', q vs k, the emphatics): every unit occurs, correctly labelled, in thousands of contexts. The question asked is the same one CTC already answers, now as a 2-way choice.
- **Short-vowel identity, short vs long, and shadda present vs absent.** These classes occur naturally in correct audio, and the adapter sees ≥ 2.5 s of audio context, enough to judge duration.
- **Gross madd length (2 vs 6 counts)**, for the same reason.
- **A dropped or added required unit.**

**Not learnable without real learner recordings:**
- How learners actually mispronounce: intermediate articulations, L1 accents, a weak ح that sits between ح and ه.
- The prior rate of mistakes.
- Calibrated false-flag rates on amateur voices.
- Fine madd counts (4 vs 5).
- Tajweed rules that are not unit identity (qalqalah strength, idgham quality, tafkhim).
- Mistakes whose 7-gram never occurs anywhere in the Quran. The swap trick only ever shows real Quranic 7-grams on the audio side; under the variant, the edited context is unnatural, and the model meets it only as text.

So letter flags are **"possible mistake" hints for clear voices**, never grades.

### 5.5 Losses

With the trunk frozen (stage E1), p0 is exactly X7R1. Let `M` be the frames where truth ∈ set and `U` the frames where truth ∉ set, or the set is empty.

```
L = 1.0 · CTC(p_c; clip targets)                      on segments with no anchor error
  + 0.5 · KL(p0 ‖ p_c)  (sg on p0)                     on U frames: no information ⇒ no bias
  + 0.5 · −log Σ_{j ∈ set, unit/pos ≡ truth} a_j       on M frames (set-valued: every token equal to truth's 7-gram counts)
  + 0.5 · −log a_null                                  on U frames
  + 0.3 · CE over {B_v ∪ V_v} at frames inside variant words (swap labels)
  + blank-on-pause for p_c                              (model/loss.rs:250-324, unchanged)
```

- **The KL term is the anti-bias term.** When the prompt carries no truth, p_c must collapse to p0. At runtime, then, a wrong prompt should leave the posteriors near p0, and the window rescale in §4.1 prevents any leftover bias from moving mass into the window.
- **The CTC on p_c** applies only when the set holds truth, and it includes the segments where truth is a competitor (skip, twin, restart) rather than the anchor's window. p_c therefore learns to boost whichever member of the set fits, not the expected one.

### 5.6 Stages

- **E1.** Adapter only, trunk frozen: 3000 steps of 2×16 k rows. Trunk forward without backward, plus adapter forward and backward. No G-B teacher is needed, because p0 is fixed.
- **E3** (only if E2 passes and capacity limits). Unfreeze blocks 9–11 with X7's CTC + KD 0.5 on p0 alongside. This puts p0 at risk: it must re-pass the full P-gate on p0 alone (prompt-free).

### 5.7 New qv-nn pieces

- Embedding (a gather plus scatter-add backward).
- Cross-attention between query rows and a masked key pool. This is a variant of `ops/attn` with a separate K/V source, plus backward and a gradient check.
- A gated residual.
- The set-valued pointer CE and the KL loss (`loss/ce.rs` and `loss/kd.rs` extensions).
- The frozen-trunk mode.
- An `Adapter` type with packed GEMV weights for streaming.
- `Stream::emit` exposing the pre-head row `x`, plus a token K/V cache.

qv-nn stays text-agnostic: it receives integer token features, and all chain logic stays in qv-track.

## 6. Compute per frame (C1)

| piece | MACs/frame | notes |
|---|---|---|
| trunk (unchanged) | ≈ 9 M | 1.0–1.3 ms/frame near idle, 43.2 ms/s under load |
| q projection 192→96 | 18 k | |
| scores + values, ≤ 250 tokens (Locked) | 40 k | 384 tokens in Search: 61 k |
| W_O + adapter FFN + LN | 160 k | |
| p0 and p_c heads | 14 k | |
| new-token encoding | ≤ 100 k | amortised; a jump rebuild ≈ 2.5 M once |
| **adapter total** | **≈ 0.25–0.35 M** | ≈ 0.03–0.06 ms/frame, **+0.8–1.5 ms/s** |
| tracker: double exact() over ≤ 260 positions, correction, set build | ≈ 10 k ops | ≤ 0.02 ms/frame, +0.5 ms/s |

**Totals.**
- Model: about 44.7 ms/s under load, within the 48.9 ms/s budget.
- Variants: within the headroom of about 5.7 ms/s.
- **Set size is not compute-bound**: even 1000 tokens add only about 0.16 M MACs. It is bounded by dilution of the pointer, so the caps in §3 come from E1's accuracy curve, not from the CPU.
- Parameters: about 0.2 M.

## 7. Confirmation bias, case by case

| case | what could go wrong | what prevents it |
|---|---|---|
| reader follows the expected text | none: this is the gain | p_c sharpens the advance and the pointer agrees |
| skip / repeat / restart / ±1 ayah | biased posteriors hide the deviation | these hypotheses are in the set and trained with spliced positives; p_c is biased toward the set, not the anchor; the KL term on U frames |
| mutashabih slide | the expected text wins on shared words, then hides the twin's divergence | the twin windows are in the set (H6); identical 7-grams get identical mass; after divergence the pointer is a 2-way choice between real continuations |
| far jump (not in the set) | the set "explains" the audio badly but keeps mass | the correction conserves mass over the set, so the outside is never starved; the null escape raises lt; the landing uses p0 alone |
| tracker locked on a wrong place | the prompt is built around the error and confirms it | training has 20% anchor errors and 10% removed truth; at runtime the true place is usually H3/H4/H5/H7, and the pointer moves mass to it inside the set |
| cold start, no position | there is no prompt | empty set ⇒ adapter skipped ⇒ X7R1 exactly (no regression). Hs mode during Searching ranks alpha's own modes only |
| reader pauses, then the onset | p_c fires the expected first unit on noise | blank-on-pause loss on p_c; edge_pause and gap mixing; the window rescale keeps in-window mass |
| confidence inflation | concentration inside the set raises c and keeps a wrong lock Locked longer | lock veto (§4.4); null escape caps the state at Tentative |

**The residual risk is real.** Inside the set, mass is still redistributed toward whatever the audio fits *conditioned on the set*. A systematically wrong set (every hypothesis wrong) can still choose the least-wrong member. The null channel is the only guard, and its calibration is the critical number, measured in E1 and E2.

## 8. Experiments, cheapest decisive first, on the existing scoreboard

### E0: coverage and oracle-pointer replay (no training; about 2 engineering days, a CPU replay like one matrix run)

1. **Classify X7R1's wrong-place episodes by cause.** Use `latency_prec` episodes on the long and amateur sets, with X7R1's existing post dirs (scores.md §7 sources). The causes:
   - adjacent ayah back or forward;
   - restart;
   - skip;
   - look-alike (a slide edge, or a context hash equal to truth's);
   - far (more than 5 words) after a jump;
   - other.

   For each episode, check whether the truth word is inside the `hyp.rs` set built from tracker state at the episode's start, and 0.5 s before it. Report **coverage %**.
2. **Oracle-pointer arm.** Add `Src::Oracle(acc)`, which replays X7R1's .logp and interleaves `hyp.rs` with `Follow`. The pointer is synthetic:
   - mass `acc` on the truth word's tokens if they are in the set, otherwise on null;
   - the remaining mass goes to a random member of the set.

   Apply T1 + T1b + null escape at acc ∈ {0.70, 0.85, 0.95}, with λ = 0.4. Run the matrix against A1 and X7R1.

**Rules:**
- **Kill angle C for tracking** if coverage < 40% of wrong episodes, or if acc = 0.95 does not bring long wrong/min ≤ 0.266 with on→L p50 ≤ 200 and p90 ≤ 490. A learned pointer will not beat its own oracle. If it is killed, keep at most the mistake head, as an offline checker.
- **Go to E1** if acc = 0.85 gives:
  - long wrong/min ≤ 0.24 with a paired CI below X7R1;
  - far ≤ 0.063;
  - amateur ≤ 1.56;
  - latency no worse than X7R1 (+10 ms p50, CI).

### E1: adapter on the frozen trunk (offline metrics; about 1.5 CPU-h alignment + about 1 CPU-h training)

On held-out bench reciters (never trained), with sets from the simulated tracker:
- Pointer accuracy at divergence: the right window within 200 ms after the text divergence in ≥ 80% of twin, skip and repeat splices, and ≥ 90% on ±1-ayah transitions.
- Null AUC ≥ 0.90 (truth removed vs present). The false-null rate at the chosen β must stay ≤ 2% of Locked frames on clean audio.
- KL(p0 ‖ p_c) ≤ 0.05 nats on U frames. On M frames, first-unit deletion after a 0.8 s pause measured on p_c must be ≤ 20% (X7R1 is 25.1% on dev).
- **Kill** if divergence accuracy < 65% or null AUC < 0.8 (the data or architecture is not separating). Try C2 once BF16 ships; otherwise stop.

### E2: closed-loop arms in the matrix and the legacy columns

- **Arms:**
  - PX1 = X7R1 + pointer (T1 + T1b + null);
  - PX2 = PX1 + p_c window emissions (T2);
  - PX2s = PX2 + Hs search sets.
- **Success** means passing the full P-gate:
  - long wrong/min ≤ 0.266, far ≤ 0.063, amateur ≤ 1.56;
  - scenario WL ≤ 6.0, amateur WL ≤ 31.0, single ≤ 14.3;
  - Abdal exact ≥ 93.67;
  - dev PER ≤ 61.92 measured on **p0** (p_c PER is reported as a diagnostic only, because it is prompted);
  - dev deletion ≤ 26.6;

  with on→L p50 ≤ 200 and p90 ≤ 490 (X7R1's), and either onset deletion < 17.2% (PX2) or cold mean ≤ 2364 (PX2s).
- **Kill** if PX1 doesn't cut long wrong/min by ≥ 0.03 vs X7R1 (paired), or if any arm raises flips/min by more than 1.0 or cold p90 above X7R1's 3596.

## 9. Harness changes

- **`latency_arms::Src::Prompted(idx)`** plus a `--prompt-arm NAME=QVW:ADAPTER:R` flag. A per-frame loop (pattern: `live()`, latency_replay.rs:152; `latency_hybrid::follow`, latency_hybrid.rs:38) runs:
  1. `Stream::push`;
  2. `hyp.rs` on the tracker;
  3. `Adapter::apply`;
  4. `Tracker::push_frame(p0, Some(Prompted))`;
  5. `Follow`.

  The posterior used for spike and deletion metrics is the one the tracker used: p_c inside the window, p0 elsewhere. Both are dumped to `<dir>/<item>.logp` and `.pc.logp` for inspection.
- **`bench_feed` gets `QV_BENCH_PROMPT=<qvw>:<adapter>:R`**, a per-frame closed-loop provider, for the scenario, amateur, single-clip, Abdal, drift and slides columns. Today `QV_BENCH_NN` computes whole-recording posteriors (bench_feed.rs:36-44), which cannot represent a prompted model.
- **New columns in `latency_metrics`:**
  - hyp.acc (pointer argmax window = truth word, on Locked frames);
  - null.fa/min;
  - escapes/min;
  - veto frames %;
  - the wrong-episode cause breakdown from E0.
- **`cost.model_ms/s`** includes the adapter, and `cost.tracker_ms/s` includes the set build and the correction.

## 10. Measuring mistake detection with public data only

There is no labelled mistake set, so every number below is either synthetic, an upper or lower bound, or clip-level.

1. **Swap-trick held-out set** (`qv bench-mistakes`, new): 2000 words per category from the bench reciters (never trained); base/variant pairs in both directions on correct audio.
   - Reports AUC and recall at ≤ 1 false flag per 10 min.
   - Upper bound: real learner errors are harder.
2. **Letter splices with controls**: a unit segment (aligned) replaced by the same reciter's segment of the confusable unit in a similar vowel context, versus a same-unit donor splice (the control).
   - Reports recall on edits and the false-flag rate on controls. The control rate measures how much the detector is just catching splice artifacts.
3. **errbench, extended** (crates/qv/src/errbench.rs; 40 ayahs × 3 held-out reciters): omitted, repeated and substituted words, measured through tracker events plus the pointer instead of `edit_gains`. Baseline: recall 93/62/48% (DESIGN.md:962-976).
4. **bench-slides** (30 edges): followed %, flagged %, false flags. Baseline 80/60/0 (DESIGN.md:1247-1251).
5. **tlog clips filed under the wrong ayah.** `latency_verify::clips` with `Verify::Whole` (no arm's listener) marks amateur clips that are nearer to a neighbouring ayah than to their label. Prime the tracker at the filed ayah and play the clip:
   - success means the pointer or null moves to the neighbour (H4/H5) or escapes within 1.5 s;
   - control: verified-good clips, where the false move rate is reported.
   - Real amateur voices, but weak truth (the Whole listener's judgment).
6. **RetaSy clip-level** (data/feats-retasy-{bad,good}): the clip score is the max mistake LLR over the clip. Report AUC against the current 0.72 (clipeval.rs:43), with the caveat that labels are clip-level only.
7. **False-flag budget on pro audio**: flags/min on the long set, where recitations are assumed correct. Pass bar ≤ 0.1/min. Reported as a lower bound on false alarms, since pros rarely err.
8. **Amateur flag rate** on verified-good tlog clips: an upper bound on false alarms, because these clips hold real, unlabelled mistakes. Report it, never gate on it.

**What the mistake output can be trusted for:**
- **Place-level events** (skip, repeat, restart, wrong ayah, twin slide): as far as E2's tracking precision goes, because they are tracking decisions.
- **Letter, harakat and gross madd/shadda flags**: as "check this word" hints on clear voices, at a threshold fixed for false flags on pro audio.

**What it cannot be trusted for:**
- tajweed grading;
- 4 vs 5 madd;
- accent-specific learner errors;
- mistake *rates* per user.

The output stays off by default and never moves the pointer.

## 11. Risks

- **Null calibration.** Training has about 25% null frames, while runtime has a few percent. A miscalibrated β either fails to escape (wrong places persist) or escapes too often (latency and flips). β and θ are tuned on dev replays, never on the bench.
- **Train/runtime set mismatch.** The anchor noise is modelled on X7R1's errors. If the adapter changes the tracker's error profile, run one DAgger round: sets from real closed-loop runs on training audio, about 3.5 CPU-h on 6 threads.
- **Alignment noise.** Viterbi from X7R1 is 1–2 frames off at boundaries. A splice can then leave a fragment of the cut word (mislabelled skips). This is mitigated by the don't-care band and energy-minimum cuts.
- **Splice shortcuts.** Controls are mandatory. If the control false-flag rate exceeds 50% of edit recall, the detector is learning artifacts.
- **Coverage ceiling.** Errors outside the set are helped only by the null escape. E0 measures this before training.
- **Variant tokens are out of distribution** on the text side (edited 7-grams never appear in the chain). Letter flags may be over- or under-confident. Calibrate per category.
- **p0 must stay X7R1 bit for bit while the trunk is frozen.** A test asserts this in `stream_tests`. E3 forfeits that guarantee.
- **Live integration is far.** listen.rs still runs Burn FastStream (listen.rs:441), so live use waits on the per-frame qv-nn listener (plan X9).
- **Engineering cost** is spread across five crates (qv-nn, qv-track, qv data, harness, bench_feed). The closed-loop harness is the part most likely to slip.
