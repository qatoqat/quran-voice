# Prompted read-ahead, angle B: zero/low training first

Status: design only. Nothing here was built, trained or run. Code refs are to the tree on 27 Nov 2026.

## 0. Thesis

The tracker is already a text-prompted decoder. Its dense forward filter scores every chain position against the same 36-class posteriors (crates/qv-track/src/lib.rs:930-1000). A prompted model can only help where that filter is wrong about which hypothesis to trust:

- **Landing:** the jump priors put mass in the wrong place at onsets and while Searching (lib.rs:570-633, 906-917).
- **Locking:** confusable places win the lock too early.
- **Onsets:** after a pause the first unit is weak or deleted (17-22% of onsets).

So the order is:

1. Measure the ceiling with oracles on the existing posteriors.
2. Get what we can from decoding alone.
3. Train only the smallest head that closes the remaining gap.

The prompt-free trunk (X7R1) stays frozen through step 3. Abdal exact, dev PER, posterior deletion and prompt-free cold start therefore stay at X7R1's values by construction. Only the tracker-level columns can move.

One trap: matrix `del %` is a posterior metric. It asks whether the first unit reaches P ≥ 0.5 within 2 s (crates/qv/src/latency_onset.rs:47). Decoding cannot change it, and anything that pushes the posterior toward the expected unit raises it trivially. This design therefore adds two tracker-level measures:

- **trk-del:** onsets whose word is not shown Locked within 2 s.
- **land-ok%:** onsets where the first post-onset Locked word is the true one.

Every prompt-biased number is reported next to a **wrong-prompt control** (§2, O-wrong).

## 1. Hypothesis set H(t) at run time

H(t) is built from tracker state after frame f−1, where f = t−R is the frame being emitted. It uses only the chain, which is ref.json rebuilt in-session as today, plus a confusion table written from public phonetics. Each hypothesis k is an anchor chain position a_k plus a window of L = 12 chain positions a_k..a_k+11, about 1-1.5 s of speech. The window carries the chain's unit, alt, opt and word-start flags, so alt and optional units follow the filter's own rules.

**Tracking set, K_track ≤ 24 after dedup.** Notation: j = top, w = word, v = verse, ws(·) = word_start, vs(·) = verse_first_word.

| type | anchors | source |
|---|---|---|
| CONT | j (expected continuation) | alpha top |
| skip word | ws(w+2), ws(w+3) | chain |
| repeat / back word | ws(w), ws(w−1) | chain |
| restart | vs(v) | chain |
| next / skip ayah | vs(v+1), vs(v+2), plus the wasl and pause start forms | chain |
| back ayahs | vs(v−1..v−3) | jumps() 0.70 share |
| similar-ayah slide | twins' continuations of a run ending within 24 positions of j, at most 4 by entry prior b(w) | Chain::slide_edges (chain.rs:217) |
| live modes | Pointer.alts and equivalents with alpha > 1e-4, at most 4 | lib.rs:1142-1235 |
| formulas | basmala, isti'adha, takbir, only when Paused at an ayah end | as jumps() |
| page / surah / global | top 4 landings by jump prior, at onset or Searching only | jumps() |

- **Dedup:** windows with an equal context hash (Chain::context_hashes, chain.rs:200) are merged into one hypothesis that carries the set of places. Audio cannot separate identical text. This is a hard limit, and it is reported as "equivalent", not "wrong".
- **Cold start (Searching):** H = the 16 highest-alpha modes plus the page and 1:1 anchors.

**In-word set (mistake output only, never fed to the position).** It is built for the current word and the next. Each variant is a single edit of the word's units, limited to the confusion table:

- emphatic/plain: s/S, t/T, d/D, dh/Z;
- pharyngeal/glottal: H/h, E/';
- interdental/alveolar: th/s, dh/z;
- uvular/velar: q/k, plus g/kh;
- vowel quality: a/i/u;
- vowel length: a/A, i/I, u/U;
- dropped unit, inserted repeat of a unit, dropped N.

At most 16 variants per word.

Madd counts and shadda are excluded. They are not unit identities because span_units merges repeats (crates/qv-text/src/reference.rs:143, 181), so a CTC prompt cannot express them.

**Size and cost.** Stage 1 scoring (§3) is a prefix-CTC forward over 13 states per hypothesis per frame: about 50 log-adds, so K = 64 costs about 5 µs per frame. Stage 2 (§4) adds one 192×64 projection per frame plus a 12×64 dot block per hypothesis: about 12k + 64·768 ≈ 61k MAC per frame at K = 64.

The real cap is tracker integration: up to K·L extra exact() positions. At K = 64 that is 768, about 40 µs per frame. The design runs K ≤ 40 (24 tracking + 16 in-word), which costs ≤ 1.5 ms/s in total. The headroom is 5.7 ms/s at X7R1 under load (scores.md:198, 250).

## 2. Stage 0: oracle upper bounds (no training, tracker hooks only)

Each oracle replays the existing posteriors through Follow, using the X7R1 post-dir and A1's c8 rows. It adds a test-only hook in qv-track:

- `Tracker::set_landing(Option<Vec<(usize, f32)>>)` replaces the next jump's landing distribution.
- `Tracker::set_lock_veto(bool)` holds the state at Tentative.

The new arm is `Src::Oracle{post, kind}` in latency_matrix.rs:178-230. It is a follow_law loop that calls the hooks before each `Follow::frame`.

**Truth.** For each frame, truth is the word whose start is ≤ release time + 0.3 s:

- latency_prec::truth spans, from zaib stamps shifted by −0.24 s;
- on EveryAyah and amateur items, ayah granularity only, from vs(ayah).

The oracle gets the identity of the word, never its timing. It acts only where the tracker itself applies jump mass: at the onset fire, during Searching and on the push-raised jump mass. It is therefore causal in time.

| arm | what the oracle does | what it bounds |
|---|---|---|
| O-land | the whole landing goes to ws(truth) | perfect hypothesis choice at jumps |
| O-set | as O-land, but only if truth ∈ H(t), else the normal landing | generator coverage: (O-land − O-set) is lost to H |
| O-veto | Locked is vetoed when top ∉ truth window and truth ∈ H(t) | a perfect lock gate restricted to H |
| O-emit | on frames onset..onset+6 with non-blank mass > 0.3, mix p' = 0.5p + 0.5·onehot(true first unit) | a perfect prompted model that recovers deleted first units; report latency and wrong only, not del% |
| O-wrong | O-land and O-emit fed the strongest distractor (slide twin, else next-next ayah, else ws(w+2)) | harm of a confident wrong prompt; sets the gain cap λ_max |

**Metrics per oracle,** on the existing scoreboard, paired against A1 and X7R1:

- on→L p50/p90;
- cold mean/p90;
- long wrong/min and far/min;
- amateur wrong/min;
- trk-del and land-ok%;
- coverage%: the share of onsets and of wrong episodes with truth ∈ H.

**Wrong-place breakdown,** done first, offline on the saved X7R1 and A1 traces. Each Locked-wrong episode is classified as:

- adjacent ayah (±1, split into ahead vs behind);
- same ayah but more than 1 word off;
- slide twin or equal context hash;
- within 2 s after a jump;
- running ahead (shown > truth in the same ayah);
- other.

Tally only counts episodes today (crates/qv/src/latency_prec.rs:17-27). This is about 100 lines in a new latency_cause.rs.

**Rules.**

- **Kill the prompted line** if O-land on X7R1 leaves long wrong/min > 0.266 or amateur wrong/min > 1.56. Wrong places would then be timing or emission errors, not hypothesis choice. Work moves to lock evidence, as scores.md §7.6 says.
- **Fix the generator before any model** if O-set gets less than 50% of O-land's gain.
- **λ_max** is the largest landing or lock weight at which O-wrong raises long wrong/min by ≤ 0.01.

## 3. Stage 1: prompted decoding on existing posteriors (zero training)

A `HypScorer` inside the tracker, enabled by a QV_X_HYP flag. It reads the same rows the filter reads, so follow_law needs no new Src and no closed loop.

**Score.** For each k:

- S_k(t) = log Σ_{end} P_ctc(frames τ_k..t | prefix of window_k), computed by incremental prefix-CTC with free end and a free start inside a 25-frame window. Alt adds its probability as the emission does. Opt units have a free skip.
- **First unit tolerant of deletion:** skip cost log 0.5 on the first unit only. The filter charges 0.1 (lib.rs:960). The measured failure is exactly a deleted first unit.
- **Filler:** F(t) = Σ log max(p_blank, max_u p_u) over the same frames.
- **LLR:** LLR_k = S_k − F, divided by the number of frames.
- **Offset:** the argmax end state gives the reader's current offset o_k inside the window.

An offline twin of this score already exists as align::score_units / check::edit_gains (crates/qv-track/src/check.rs:214-237). It doubles as the unit test.

**Use 1: landing reweight.** At the onset fire and on Searching jumps:

land' = (1−μ)·land + μ·Σ_k softmax_k(λ·LLR_k + log prior_k) · δ(a_k + o_k)

- prior_k is the jump share the anchor already gets. The expected next ayah's 0.70/0.12 prior is therefore a Bayesian "lowered threshold", not an ad-hoc one.
- Landing at a_k + o_k, not at the word start, is what turns a deleted first unit into an on-time lock.
- **Expected-onset detector:** when Paused on an ayah-final word, E = vs(v+1) in its start form. Fire when LLR_E > θ_E and LLR_E − max_{k≠E} LLR_k > m_E over ≥ 3 voiced frames. It then puts the onset jump on E at offset o_E.

**Use 2: lock gate.** Locked additionally needs LLR_top − max_{k∈confusable} LLR_k ≥ m over the last 25 frames. Here confusable means slide twins, adjacent ayahs, skip and repeat anchors, minus the hypotheses with equal text. Otherwise the state stays Tentative. This targets wrong/min directly, at a latency cost the matrix measures.

**Not done:** no multiplication into alpha and no change to the dense emission. The class-only SIMD path (lib.rs:976) is kept, and the evidence the filter already holds is not counted twice.

**Tuning.** λ, μ, θ_E, m_E and m are tuned on a dev split: EveryAyah dev reciters plus tlog dev, never the matrix sets, with λ ≤ λ_max from O-wrong. Then score once.

**Arms:**

- **PD-X7R1:** X7R1 posteriors.
- **PD-A1:** A1 rows. A control: does decoding alone fix A1's p90?

**Stage 1 success:**

- PD-X7R1 long wrong/min ≤ 0.266, far ≤ 0.063, amateur ≤ 1.56;
- on→L p50 ≤ 230 and p90 ≤ 490;
- cold mean ≤ 2364, target ≤ 2164.

It is then a ship candidate with zero training. Abdal exact (95.19) and dev PER (61.83, +0.91 against A1) are X7R1's unchanged, both inside the gate.

**Go to Stage 2** if PD gets less than 50% of O-set's gain on whichever gate check still fails.

## 4. Stage 2: smallest trained change, a frozen-trunk prompted-emission head (PV head)

The decoder and plumbing stay those of Stage 1. Only the emission e_{t,i} for slot i of hypothesis k changes:

- **Stage 1:** e_{t,i} = log p_t(u_{k,i}).
- **Stage 2:** e_{t,i} = log p_t(u_{k,i}) + g(z_t, P_{k,i}).

At initialisation g ≡ 0, so step 0 equals Stage 1 exactly.

**Shapes.**

- z_t ∈ R^192: the X7R1 final hidden state before the head (net.rs:308), frame f = t−R. It is frozen and prompt-independent.
- q_t = W_q z_t ∈ R^64.
- P_k ∈ R^{12×64} = LN(DWConv3(Linear(42→64)[onehot36 ‖ opt, alt, word-start, wasl, madd>0, hold>0] + pos_emb[12×64])).
  - P_k depends only on chain text, so it is cached by anchor position.
- g = q_t·P_{k,i}/8 + b_blank-adjust. The blank score is log p_t(blank) + w_b·z_t.
- A "none" logit c_none = w_n·[pooled q, max_k LLR_k, F].
- About 17k parameters.

**Ops needed in qv-nn.**

- Linear, LN, depthwise conv and GEMM A·B^T exist.
- New: a CTC prefix forward over per-hypothesis slot emissions with free start and end, and its backward. It is a variant of loss/ctc with slots as classes, in a new file `crates/qv-nn/src/model/prompt.rs`.

**Loss.**

- CE over {k ∈ H} ∪ {none} on the scores s_k = LLR_k, at sampled decision frames.
- Plus a 0.2 slot CE on the true hypothesis's frame-to-slot alignment.
- No loss on the trunk.

**Harness.**

- nn-post gains a `--hidden` dump: 192 f16 per frame, about 28 MB per matrix arm.
- The head runs inside Follow on the dumped z.
- Because the trunk is frozen, open-loop trunk plus closed-loop head is exact. No interleaved Stream/Follow Src is needed.
- Live, the head runs after stream.rs:205 on the same z.

**Training data, with no recordings of real mistakes.**

1. **Alignment cache.** For a 100 h subset of the X6 corpus (crates/qv/src/nn_data.rs:14, same exclusions), run nn-post with X7R1. Then run align::viterbi over the chain span of each utterance (crates/qv-track/src/align.rs:4-19) to get per-frame chain positions and word boundaries.
   - It stays local. On Kaggle it would be rebuilt in-session after `qv ref --from-api` (scripts/kaggle/run-g.sh:183).
   - Data.rs Item.key → shard.index gives surah and ayah, which must be threaded into the nn Item (crates/qv/src/export_step.rs:41-57).
2. **Decision frames.** Every onset after a pause, every word start, and 4 random frames per utterance. H is built from the true position by the §1 generator. The negatives are therefore exactly the runtime confusables: twins, adjacent ayahs, skip, repeat, jump landings, and alpha modes approximated by context-hash twins.
3. **Positive examples for each mistake type, by splicing aligned fbank rows** with a 1-frame crossfade, optionally inserting 0.2-0.8 s of the recording's own pause rows.

| type | audio construction | true label |
|---|---|---|
| skip word | cut word w+1 | ws(w+2); CONT becomes a negative |
| repeat word | duplicate word w | ws(w) |
| restart | after word w, append the utterance's ayah-start rows | vs(v) |
| skip ayah | join ayah v to ayah v+2 by the same reciter (pro reciters have full mushafs) | vs(v+2) |
| similar-ayah slide | join a run's end to the twin's continuation, same reciter | twin |
| null splice (control) | cut and rejoin at a word boundary with nothing removed | CONT |

   Null splices make up 30% of splices, so a splice seam is not evidence of a mistake.
4. **Noisy prompts.** 20% of decision frames use H built around a perturbed top (±1-3 words or an adjacent ayah), with the truth still inside H. Another 10% drop the truth, so the label is none. This matches tracker-made prompts, and the "none" output is what keeps a wrong prompt from winning.
5. **In-word variants.** Each true word window gets its §1 single-edit variants as negatives. Aug as data.rs:18-45.

**What correct audio can and cannot teach about letter mistakes.**

- **Can:** every pair in the table occurs correctly in public audio, in both directions (H in some words, h in others). Scoring true-H audio against an "h" prompt, and true-h audio against an "H" prompt, teaches the acoustic discrimination of the pair in context. At run time, a reader who says h where H is written produces audio that prefers the variant hypothesis. So a "variant beats text by margin" flag is a reasoned detector of substitutions that are clean realizations of another phoneme.
  - The same holds for a/i/u swaps and for long vs short vowel identity (A vs a are distinct units).
- **Cannot:**
  - learner realizations: partial or intermediate articulations, non-native allophones, hesitations mid-letter;
  - recall on real mistakes, because there is no positive audio;
  - madd counts, ghunnah length or shadda, which are merged units and duration only;
  - anything the trunk's 36 classes collapse.
- **Proxy positives:** unit-segment splices, which replace the aligned H segment of word X with an h segment from word Y by the same reciter in the same vowel context. They carry artifacts, so they are reported as a proxy recall, never as recall.

**Cost.**

- Frozen-trunk forward online in the own trainer: about 1/3 of an X6 step, about 0.35 s per step of 2×16k rows.
- 4000 steps ≈ 25-30 min CPU on 6 threads. Alignment pass ≈ 10 min.
- 3 seeds and settings ≈ 2-3 CPU h.

**Runtime.** About 61k MAC per frame at K = 40-64, plus cached prompt encodings of about 0.2M MAC per new anchor at 2-3 new anchors per second. In total ≤ 3 ms/s.

**Success rule.** PV-X7R1 passes the §3 Stage 1 rule and gets ≥ 50% of O-set's gain on the failing check, at runtime cost ≤ 5 ms/s.

**Kill rule.** Less than 25% of O-set's gain after 3 runs. Then stop. Do not fine-tune the trunk with prompts.

**Stage 3 (only if Stage 2 captures 25-50% and O-set is large).** Inject the prompt into block `at` (stream.rs:238-241) as 12 extra K/V rows of P_k for the top hypothesis only, with 50% prompt dropout and 30% wrong prompts.

- The prompt is from state ≤ t−R−1, which is fresh enough there. Earlier blocks would make it R+1 frames stale.
- The prompt-free path must be scored separately for cold start, PER and Abdal.
- Cost is about one X7 run (75-90 min CPU).

## 5. Mistake output: a second output, gated

- **Gate:** only while Locked for ≥ 0.5 s, and only for hypotheses whose LLR margin holds ≥ 0.3 s. Never while Searching or Tentative. It never moves the pointer: tracking precision first.
- **Word-level flags (skip, repeat, restart, slide):** trusted as "you went to X" hints when splice-set precision is ≥ 90% at ≤ 0.2 false alarms/min on correct audio.
- **Letter and harakat flags:** shown at most as "check this word", per word not per letter, under a false-alarm budget of 1 per 1000 correct words on held-out pro audio.
- **Not offered:** madd, shadda or ghunnah length, and anything below the 36 classes.

## 6. Measuring mistake detection on public data only

1. **Splice bench,** extending crates/qv/src/errbench.rs to skip-ayah, restart and slide.
   - Data: the 3 held-out EveryAyah reciters plus Abdal, waveform-level splices at aligned word boundaries, null-splice controls.
   - Metrics:
     - recall per type at a fixed false-alarm rate;
     - detection latency from the splice point;
     - type accuracy;
     - tracking wrong/min on the spliced files;
     - errbench's existing omitted/repeated/substituted recall (93/48/62%) as baselines.
2. **Correct-audio false alarms.** Flags per minute and letter flags per 1000 words on every held-out pro recording. This is the main trust number.
3. **Mislabelled clips.**
   - The 44 test and 11 dev tlog clips whose audio also sits in training under another ayah label (scores.md §7.7) are natural "filed under the wrong ayah" items.
   - The amateur readings whose clip check (`whole`/consensus, latency_verify) fails.
   - Prompt = filed ayah. Report the AUC of "none or other beats filed" against those weak labels, and call it agreement, not accuracy.
4. **RetaSy clip level** (data/feats-retasy-{bad,good}, crates/qv/src/clipeval.rs:43). Clip AUC from the maximum in-word variant margin, against 0.72 today.
5. **Letter proxy.** Unit-segment splices (§4), reported as proxy recall.

## 7. Cost summary

| item | engineering days | CPU training h | Kaggle T4 h | runtime ms/s |
|---|---|---|---|---|
| Stage 0: hooks, Src::Oracle, cause breakdown | 2-3 | 0 | 0 | 0 (test only) |
| Stage 1: HypScorer, landing, lock gate, tuning | 4-6 | 0 | 0 | 0.5-1.5 |
| §6 benches | 3-4 | 0 | 0 | 0 |
| Stage 2: PV head, prompted CTC op, sampler, splicer, hidden dump | 8-12 | 2-3 | 0 | ≤ 3 more |
| Stage 3 (conditional) | 4-6 | 1.5-3 | 0 (std-only CPU) | about 3-5 more |

## 8. Risks

- **Double counting.** The filter already integrates the same posteriors. LLR is used only for landing and the lock gate, capped by λ_max from O-wrong.
- **Wrong places may not be about choice.** Per scores.md §7.2, more lookahead makes them worse, which suggests timing. The Stage 0 kill rule exists for this.
- **The lock gate can cost latency** (p90) and cold start. That is why it is a separate switch, scored on its own.
- **Identical windows of mutashabihat** cannot be separated by audio, so coverage is capped.
- **Splice seams** can be learned as cues, which the null splices control. Splice positives are not real mistakes, so recall is a synthetic number.
- **Amateur wrong/min rests on 17 readings.** The gate can flip by noise, so the paired CIs are the ones to trust.
- **Zaib stamps run about 240 ms late.** The oracle's truth timing is approximate, and EveryAyah truth exists at ayah level only.
- **Tuning on the bench** would overfit. A dev split is used, then the matrix is scored once.
- **Alignments and unit windows are quran.com-derived.** They stay local and are rebuilt in-session on Kaggle.
