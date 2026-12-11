# per-pro: held-out professional unit error rate (PER), ours and tilawa's

How well do our models hear **correct professional recitation by readers they never trained on**, and how does that
compare with the two outside systems the user asked about?

- **Quran Lab's TajweedFormer V4** claims "PER 1.23% on correct recitation by 16 reciters the model never saw, 1,780
  clips". We did not run or use their model (licence), so only the published number is compared.
- **tilawa** (`@tilawa/core` 1.0.0-rc.0, `spliced-clean@1-int8`, data/compare/tilawa) we ran ourselves: its code is
  MIT and its weights CC BY 4.0 (NOTICE.md), and it was already installed and cached locally. Its streaming listener
  heard exactly the files our arms heard, offline, with network access disabled (sha256 714e98ad of the cached model
  matches its registry). See [tilawa](#tilawa-on-the-same-files).

S = the session scratchpad, W = `S/per-pro`, T = `W/tilawa`, G = `runs/kaggle-g/runs/g-b/avg`.

## Answer

- **Per-ayah, the two never-trained readers** (the same 194 ayahs of 20, 26 and 37): gb as deployed (A1, chunk 8)
  scores **6.87% [6.21 7.57] on Ibrahim Akhdar and 15.27% [13.59 17.20] on Nabil ar-Rifa'i**, 11.07% pooled. Each
  interval resamples one reader's ayahs. It does not cover how much readers differ, and on the same text these two
  differ by 8.4 pt; two readers give no usable pooled interval, so read the pair as a range.
  - Nabil's tight trimming is not why he scores higher. Errors on the first or last 2 reference units of each ayah
    are 1.12 pt for Ibrahim and 2.05 pt for Nabil (`T/edges.txt`, all 194 ayahs). That explains 0.9 pt of the
    8.4 pt gap, and Nabil's interior PER is still 13.22% against Ibrahim's 5.76%. The largest part of his
    excess is substitutions (9.34 against 5.13).
  - The best offline decode of gb's weights reaches 5.34% on Ibrahim and 12.58% on Nabil (O-gbfull).
- **Long-form, 10 readers** (30 whole-surah files, Ellhidan out): A1 **10.89% [9.72 12.23]**, offline O-gbwide 9.12%.
  With Ellhidan, 12.22%. Ten reader clusters make these intervals approximate, probably too narrow.
- **tilawa hears far better on the same files.** Its greedy phonemes, mapped onto our units and scored against our
  reference exactly as A1 is:
  - Ibrahim **1.15% [0.87 1.44]**, Nabil **6.04%** [4.71 7.73], long-form without Ellhidan **3.59%** [2.70 4.51].
  - Paired against A1 on the same files: −5.72 pt [−6.43 −5.05], −9.22 pt [−10.33 −8.08], and −7.30 pt [−8.04 −6.63].
  - Against tilawa's own reference (mapped) it scores 0.64% / 5.61% / 2.95%, and in its own token inventory 2.74% /
    7.86% / 4.89%. Its published "gold PER" is 4.82% (`dist/runtime/models-v1.json`; the gold set is not described).
  - **These readers are held out for our models, not verified as held out for tilawa.** It trained on tlog and
    Quranic Universal Ayahs (QUA), whose reader list is gated and was not fetched.
- **Against the published 1.23%:** A1 is 5.6x (Ibrahim) to 12.4x (Nabil) higher per ayah, and 8.9x on long-form. Our
  most generous figure is 4.59%: Ibrahim, offline full context, word tokens counted, 3.7x. tilawa's 1.15% on
  Ibrahim shows that a public streaming model can reach that level on this kind of data. So the gap to 1.23% is
  mostly our hearing, not the benchmark, unless tilawa has seen these readers.
- **Running gb's weights with offline context**, which they were never trained with, gains 1.4-1.9 pt (2.3-2.7 on
  Nabil; paired, CIs exclude 0). That is a floor on what context is worth, not its value: a model trained wide could
  gain more. Our hypothesis is that at the deployed latency the weights limit hearing more than the streaming
  context does, and tilawa's streaming result (320 ms steps) agrees.
- **Every post-gb streaming arm hears worse than A1** on held-out pro audio: X7R1 +0.64 pt on Ibrahim and +0.25 pt on
  long-form; X6R0 +1.45 / +0.62; a1R1 +0.56 / +0.32. X7R2 ties A1. Only offline context helps (O-X7wide −1.10 /
  −1.65).

## Sets and held-out evidence

Held out means held out for our models. For tilawa see [its held-out status](#held-out-status-for-tilawa).

| set | files | evidence | role |
|---|---|---|---|
| Ibrahim_Akhdar_32kbps (`data/bench/cache`) | 194 ayahs of 20, 26, 37; 6255 units; 32.4 min; mono 32 kbps | evalx.md: not in data/feats (HF, 35 reciters), feats-c/pro or feats-zaib. feats-site's `Ibrahim_Akhdar_64kbps` is empty. In `nn_data::bench_reciters`. Passed the jumps2 edge gate (194/194). A test reader (jumps2 test): scored, never tuned on. | **headline** |
| Nabil_Rifa3i_48kbps | the same 194 ayahs; 18.9 min | Never trained; a jumps2 test reader. Refused by the edge gate (median lead 0.02 s, tail 0.00 s), but edge errors explain only 0.9 pt of his 8.4 pt excess (above). | **headline**, beside Ibrahim |
| long-form `data/test2`, `test3`, `fresh` | 33 whole-surah files, 11 readers, 241 min, 16 kHz mono; scored whole, never cut | Test-bench readers listed by `nn_data::bench_reciters`, none in feats-zaib's 32 readers or the HF list. **Not an untouched set:** every arm decision, gb's included, was gated on these files (scores.md: wrong-place per minute on the long sets), and they come from the same zaibihassan source and recording chain as the 32 zaib training readers. So they are unseen readers of in-domain recordings. **Mohamed_Ellhidan** may be zaib's `Muhammad_Al_Luhaidan` (see Ellhidan below). | **headline** |
| Ayman_Sowaid_64kbps, Muhammad_Jibreel_64kbps | 153 and 285 ayahs | Jibreel is held out by flag (`--valid-reciters`) in runs D-G and X6/X7/a1. Ayman is simply absent from those runs' data (run-e.sh's flag lists only tlogdev, al-Qahtaanee and Jibreel). Both were used for tuning (evalx.md). The Burn ancestors of gb (v3, v5f, v6-v8) recorded no flags. Jibreel is in feats-c/pro (1413 utterances), and the run-C scripts train on feats-pro with `--valid-reciters tlogdev` only. Ayman was fetched with the site training readers (data/fetch-site.log, 584 of 700, the day before v3). **Possibly seen.** | dev readers |
| Khaalid al-Qahtaanee | 63 | In feats-c/pro (1388 utterances), so possibly seen in the same way. His files carry fragments of neighbouring ayahs. | separate, not pooled |
| amateur dev PER (`qv bench-per`) | 4973 tlog clips (every 2nd), 129697 units | the amateur tlogdev reader, scores.md's "dev PER". tlog is in tilawa's training data, so tilawa is not compared there. | reference only |

Only Ibrahim and Nabil are unseen readers from outside every source our models trained on, and outside every set
that was tuned on.

Data problems found while scoring:

- **48 of Jibreel's 285 files are anti-phase stereo.** `qv_audio::decode` averages channels, and (L+R)/2 is 10-22 dB
  quieter than either channel (ffmpeg volumedetect, `W/phase.tsv`). Those files reach the model as a residual
  (010015: 205 reference units, 12 decoded). 103 more lose 1-6 dB to a wide stereo image. Ibrahim is mono, and
  Nabil, Ayman, Khaalid and every long-form file lose < 1 dB. Jibreel is reported with and without the 48. The same
  decode feeds dev-jumps2's Jibreel readings and anything else that reads stereo files (open issue).
- **Ayman's files carry extra speech at their edges.** His 8.5% insertions fall to about 7.4% with free edges, and
  his worst files free 24-53 units each. That is file content, not hearing.
- **Long-form repeats.** 7 of 33 truth files list `repeatEntries` (the reader re-reads words). Our reference has no
  repeats, so each repeat counts as insertions. A repeat-free cut (26 files) is reported too.

## Method

`qv bench-per-pro` (new: `crates/qv/src/bench_per_pro.rs`, `per_pro_sets.rs`, `per_align.rs`, `per_pro_report.rs`
and, for tilawa, `per_muaalem.rs`; every existing command is untouched):

- **Audio.** `qv_audio::decode_file_16k`, then `Fbank::compute`, which is what `qv prep` uses for the training shards.
  Each file is decoded whole: per-ayah files as they are, and long-form recordings as one 3-17 min file.
- **Level match.** The file's fbank rows are shifted so the louder half of frames averages −3.64 (`data::match_shift`).
  This is bench-per's `Corpus::normalized` match, and also `Listener::match_level`. A test checks that it equals
  bench-per's shift, normalise and un-normalise path, and that it ignores gain.
- **Reference.** `Reference::span_units(surah, from, to)` from data/ref.json, the targets the trainer and bench-per
  use. Each ayah opens in its after-a-pause form and ends in its pause form. Repeated units are merged, so a shadda is
  one unit, as CTC emits it.
  - **Optional units.** The inventory has none, and neither the trainer nor bench-per scores alternatives. Each ayah
    end is scored in its pause form, as in training. A long-form reader who joins two ayahs (wasl) is charged the
    difference, at most a few units per join.
  - Long-form coverage comes from the truth .json's verse keys only: one surah, consecutive ayahs (always 1..last
    here). No timestamps are used.
- **Decoding.** Greedy CTC, argmax per 40 ms frame (`train::greedy`). The arms are:
  - **A1** (`listener:G`): `Listener::run`'s chunked steps at chunk 8, the deployed path and bench-per's "c8 block".
    Each step is 8 × 40 = 320 ms with 8 chunks of left context.
  - **v5** (`listener:runs/v5`): the same path, v5's weights.
  - **X7R1, X7R2, X6R0, a1R1** (`band:W:R`): nn-post's frame-sync model at lookahead R (band 64, shifted upsample), as
    in `S/fix/post-arms-12.txt`.
  - **O-gbwide** (`wide:G/model.qvw`): one whole forward with `MaskCfg::Wide { w: 64, r: 31 }` and the aligned
    upsample, the O-gbwide oracle's mask (teach.patch, added to qv-nn here). Not causal.
  - **O-gbfull** (`full:...`): every frame sees the whole file. Run on per-ayah files only, since the cost is
    quadratic.
  - **O-X7wide** (`wide:x7:shifted`): X7's weights with the wide mask. Out of its training distribution, so only an
    exploratory figure.
  - Weights md5: gb 6ae59202, v5 31101269, X6 3b063169, X7 394e63d5, a1 298f6095 (= models.toml).
  - **TL** (`muaalem:T/hyp`): tilawa's dumped greedy phonemes, mapped onto our units (see [tilawa](#tilawa-on-the-same-files)).
  - **TLref** (`muaalem-ref:ref-v2.json`): tilawa's reference for the file's ayahs, mapped, scored as if it were a
    hypothesis. It measures how far the two references disagree, not hearing.
- **Scoring.** A minimum edit-distance alignment split into substitutions, deletions and insertions, with the pairs
  behind them. The strict count equals `train::edit_distance` (tested on random pairs).
  - Per-ayah files are scored **strictly**.
  - Long-form files are scored with **free edges**: hypothesis units before the first and after the last reference
    unit cost nothing. These recordings open with the basmala, which is not in the surah's reference. About 20 units
    are freed per file, the basmala's length. Insertions inside the text still count, and the strict number is
    always shown next to it.
- **Intervals.** 95% percentile bootstrap, 2000 draws (`latency_boot::ratio`). Per reader, the draws resample files.
  Pools of two or more readers resample readers (cluster bootstrap); a pool of two readers gives no usable interval.
  Arm differences are paired on the same clusters (`ratio_diff`).
- **Diagnostics.**
  - *length-merged*: long vowels mapped to short (A→a, I→i, U→u) in both sequences.
  - *+word tokens*: errors over (units + words). This is the PER we would report if a word-boundary token stood
    between words and was always right, the most their extra token could lower ours.
  - *edges* (`T/edges.py` over `--hyps` dumps): errors on, or insertions next to, the first or last 2 reference units
    of a per-ayah file.

## Results

PER % [95% CI]. Headline edges: strict for per-ayah files, free for long-form.

| arm | Ibrahim | Long −Ellhidan | Long all | Long repeat-free | Nabil | Ayman | Jibreel all | Jibreel −anti-phase | Khaalid |
|---|---|---|---|---|---|---|---|---|---|
| A1 (gb:c8) | **6.87** [6.21 7.57] | **10.89** [9.72 12.23] | 12.22 [9.99 15.54] | 11.00 [9.48 12.42] | 15.27 [13.59 17.20] | 12.81 [11.04 14.60] | 17.39 [15.24 19.82] | 11.19 [10.05 12.40] | 12.95 [10.91 15.42] |
| O-gbwide | 5.50 [4.95 6.12] | 9.12 [7.88 10.48] | 10.38 [8.22 13.52] | 9.14 [7.55 10.68] | 13.01 [11.43 14.93] | 11.81 [10.01 13.63] | 16.00 [13.81 18.50] | 10.10 [8.97 11.33] | 11.75 [9.49 14.15] |
| O-gbfull | 5.34 [4.78 5.92] | n/a | n/a | n/a | 12.58 [11.03 14.50] | 11.56 [9.79 13.35] | 16.44 [14.23 18.93] | 10.55 [9.38 11.80] | 11.82 [9.73 14.24] |
| X7R1 | 7.51 [6.79 8.34] | 11.14 [9.86 12.61] | 12.44 [10.20 15.81] | 11.31 [9.76 12.85] | 16.40 [14.83 18.39] | 13.83 [11.98 15.69] | 18.11 [15.88 20.62] | 11.95 [10.81 13.21] | 14.63 [12.36 17.09] |
| X7R2 | 6.91 [6.20 7.64] | 11.06 [9.77 12.51] | 12.35 [10.11 15.70] | 11.27 [9.74 12.76] | 15.68 [14.05 17.73] | 13.21 [11.36 15.08] | 17.62 [15.40 20.09] | 11.61 [10.47 12.86] | 14.37 [12.21 16.73] |
| O-X7wide | 5.77 [5.16 6.38] | 9.24 [8.06 10.53] | 10.47 [8.39 13.55] | 9.23 [7.77 10.60] | 12.68 [11.14 14.58] | 12.47 [10.62 14.34] | 15.79 [13.72 18.18] | 10.43 [9.28 11.71] | 11.89 [9.62 14.36] |
| X6R0 | 8.33 [7.49 9.21] | 11.51 [10.18 13.02] | 12.79 [10.55 16.08] | 11.65 [10.03 13.28] | 16.47 [14.84 18.46] | 14.21 [12.41 16.08] | 19.17 [16.87 21.77] | 12.38 [11.24 13.65] | 14.84 [12.66 17.30] |
| a1R1 | 7.43 [6.74 8.19] | 11.21 [9.93 12.66] | 12.47 [10.28 15.76] | 11.36 [9.79 12.88] | 16.75 [15.08 18.87] | 13.41 [11.61 15.24] | 18.17 [15.94 20.66] | 11.87 [10.72 13.09] | 14.88 [12.68 17.34] |
| v5 | 6.75 [6.10 7.42] | 11.41 [10.16 12.87] | 12.77 [10.51 16.19] | 11.56 [9.98 13.22] | 15.94 [14.31 17.83] | 14.28 [12.59 16.04] | 17.59 [15.66 19.78] | 12.03 [10.91 13.32] | 15.31 [13.17 17.58] |
| **TL (tilawa)** | **1.15** [0.87 1.44] | **3.59** [2.70 4.51] | 4.65 [2.94 7.23] | 3.42 [2.36 4.49] | 6.04 [4.71 7.73] | 9.31 [7.52 11.17] | 7.38 [5.88 9.15] | 5.27 [4.13 6.52] | 5.79 [3.79 8.11] |
| TLref (reference gap) | 0.51 [0.34 0.70] | 0.69 [0.61 0.78] | 0.70 [0.62 0.79] | 0.67 [0.58 0.78] | 0.51 [0.34 0.70] | 0.79 [0.61 0.97] | 0.98 [0.83 1.13] | 0.93 [0.77 1.09] | 0.64 [0.38 0.90] |
| size | 194 files, 6255 units | 30 files, 59583 units | 33, 63806 | 26, 47047 | 194, 6255 | 153, 11939 | 285, 24871 | 237, 19938 | 63, 4246 |

TL and TLref come from `T/ours.tsv` (`T/run.sh ours`), whose A1 rows are byte-identical to the A1 rows of `W/ayah.tsv`
and `W/long.tsv`. The tilawa rows are held out for our models only.

Amateur dev PER (bench-per, tlogdev, the scores.md column; `S/x6/score/legacy/per/*-off.txt`): A1 60.92, X7R1 61.83,
X6R0 61.36 (no CI; a1R1, v5 and the oracles were not run).

Split, sub / del / ins (% of reference units), with the diagnostics:

| arm | set | sub | del | ins | strict | free edges | length-merged | +word tokens |
|---|---|---|---|---|---|---|---|---|
| A1 | Ibrahim | 5.13 | 0.69 | 1.06 | 6.87 | 6.75 | 6.33 | 5.91 |
| O-gbfull | Ibrahim | 4.14 | 0.54 | 0.66 | 5.34 | 5.29 | 4.97 | 4.59 |
| X7R1 | Ibrahim | 5.52 | 1.07 | 0.93 | 7.51 | 7.34 | 6.97 | 6.46 |
| X6R0 | Ibrahim | 5.82 | 1.18 | 1.33 | 8.33 | 8.07 | 7.71 | 7.16 |
| TL | Ibrahim | 0.70 | 0.16 | 0.29 | 1.15 | 1.10 | 0.72 | 0.99 |
| A1 | Nabil | 9.34 | 3.44 | 2.49 | 15.27 | 14.24 | 13.97 | 13.12 |
| TL | Nabil | 1.26 | 3.18 | 1.60 | 6.04 | 5.26 | 5.47 | 5.19 |
| A1 | Long −Ellhidan | 4.48 | 3.64 | 2.77 | 11.85 | 10.89 | 10.22 | 9.37 |
| O-gbwide | Long −Ellhidan | 4.15 | 2.43 | 2.54 | 10.09 | 9.12 | 8.57 | 7.85 |
| X7R1 | Long −Ellhidan | 5.00 | 3.36 | 2.78 | 12.09 | 11.14 | 10.22 | 9.59 |
| X6R0 | Long −Ellhidan | 5.17 | 3.48 | 2.86 | 12.41 | 11.51 | 10.49 | 9.91 |
| TL | Long −Ellhidan | 0.79 | 0.62 | 2.17 | 4.60 | 3.59 | 3.06 | 3.09 |

Paired against A1 on the same files, pt [95% CI]:

| arm | Ibrahim (files) | Long −Ellhidan (readers) | Long repeat-free (readers) | Nabil (files) |
|---|---|---|---|---|
| O-gbwide | −1.37 [−1.84 −0.93] | −1.77 [−2.17 −1.37] | −1.86 [−2.27 −1.35] | −2.25 [−2.95 −1.60] |
| O-gbfull | −1.53 [−2.03 −1.03] | n/a | n/a | −2.69 [−3.42 −1.94] |
| X7R1 | +0.64 [+0.13 +1.21] | +0.25 [+0.04 +0.52] | +0.31 [+0.05 +0.62] | +1.14 [+0.48 +1.84] |
| X7R2 | +0.03 [−0.44 +0.53] | +0.17 [−0.02 +0.40] | +0.27 [+0.07 +0.53] | +0.42 [−0.23 +1.13] |
| X6R0 | +1.45 [+0.90 +2.07] | +0.62 [+0.36 +0.93] | +0.65 [+0.36 +1.00] | +1.20 [+0.41 +2.04] |
| a1R1 | +0.56 [+0.08 +1.06] | +0.32 [+0.11 +0.56] | +0.36 [+0.11 +0.64] | +1.49 [+0.77 +2.25] |
| v5 | −0.13 [−0.69 +0.43] | +0.52 [+0.13 +0.94] | +0.56 [+0.09 +1.15] | +0.67 [−0.12 +1.47] |
| O-X7wide | −1.10 [−1.58 −0.63] | −1.65 [−2.06 −1.26] | −1.77 [−2.15 −1.30] | −2.59 [−3.34 −1.83] |
| TL (tilawa) | −5.72 [−6.43 −5.05] | −7.30 [−8.04 −6.63] | −7.58 [−8.28 −6.89] | −9.22 [−10.33 −8.08] |

The long-form intervals resample 10 (or 8) readers. A percentile bootstrap over that few clusters is approximate and
probably too narrow.

What the errors are:

- **Ibrahim, A1.** Substitutions dominate (5.1 of 6.9 pt). The top four confuse nasals and laterals: n>m 31, l>n 27,
  l>m 19, n>l 17. Then A>a 8 and t>k 8. Vowel length alone is about 0.5 pt (length-merged 6.33).
- **Long-form.** The same l/n/m pairs lead: l>n 177, n>l 138, n>m 90. Deletions of short vowels are next (a 462, u
  171, i 163), along with deletions of y and n.
- **Nabil against Ibrahim.** Edge errors (first or last 2 reference units) are 2.05 pt for Nabil against 1.12 pt
  for Ibrahim under A1; interior PER is 13.22% against 5.76%. Under tilawa, edges are 2.72 against 0.19 pt and the
  interior 3.33% against 0.96%: tilawa loses more at Nabil's clipped ends (122 of its 199 deletions there), A1 loses
  more inside.
- **Shared errors.** Ibrahim and Nabil read the same 194 ayahs. 18% of Ibrahim's A1 errors (20% under O-gbfull) are
  the same operation on the same units in the same ayah for Nabil; 15% when the operation must also fall on the same
  reference position (`T/edges.txt`). That share is an indicator, not a bound, on reference error. It misses
  reference errors the readers realise differently or the model mis-hears in different ways, and valid reading
  choices only one reader makes. It also counts sounds that are simply hard for both readers. Under A1 the shared
  errors are consonants (n>l 5, T>q 4, t>k 4, a deleted 5). Under tilawa, 54% of Ibrahim's few errors are shared,
  and they are vowel length (u>U 14, a>A 6, i>I 3). Those are exactly the places where tilawa's reference differs from
  ours (TLref: u>U 14, a>A 5, i>I 4 on the same ayahs), so tilawa hears what its reference says there.
- **Known gaps in our reference** (data/ref.json, `span_units`):
  - **Ṣila.** All 1,563 words ending in a pronoun hā' with a small wāw or yā' (إِنَّهُۥ, بِهِۦ) have a short final
    vowel in their connected form. A Hafs reader lengthens it before a consonant, and tilawa's reference does (20:24
    `' i n a h U T a g A`; ours `... h u T a g A`). A1 emits the short form here, as it was trained to. This is most
    of the TLref gap (u>U and i>I) and favours A1 when scored on our reference.
  - **26:1** طسٓمٓ is written `T A s I n m I m`. Hafs merges that nūn into the mīm (idgham), and tilawa's reference
    does (`...سِۦۦۦۦۦۦممممِۦۦۦ...`).
  - **Tanwīn before hamzat al-waṣl** has no linking kasra: 23:38 reads `r a j u l u n f t a r A` where Hafs says `...l u n i f t a r A`
    (tilawa: `رَجُلُنِفتَرَاا`). 6:99 has the same gap, and there are about 26 such sites Quran-wide; both are in the
    dev-reader sets.
  - Quran-wide, tilawa's reference mapped onto our units is 0.94% away from ours (4428 of 469712 units,
    `per_muaalem::tests`); 0.51-0.98% on the scored sets (TLref row).
- **Ellhidan** scores 26-41% per file under A1 (top subs u>a, a>A; 12% insertions), and tilawa also scores 19.6%
  [15.0 30.2] on him against 3.6% on the other long-form readers. So his files are hard for an independent system
  too: the cause is the recordings or the reading, not overlap with our training. Repeats explain part of it.
  - Same-speaker check: no shared audio with zaib Luhaidan's clips (4 overlapping ayahs, waveform NCC 0.04-0.08,
    against 0.03-0.05 for different readers on the same ayah). Whether he is the same person is unresolved; the
    registry and bench lists carry no alias linking the two names, so no drop list would catch it. Read the
    without-him numbers.

## Unit inventory vs TajweedFormer's 38 tokens

| | ours (`qv_text::units`, 36) | TajweedFormer V4 (38, as published) |
|---|---|---|
| blank | `_` | blank |
| consonants | 28: `' b t th j H kh d dh r z s sh S D T Z E g f q k l m n h w y` | 28 consonants |
| ikhfa nasal | `N` | ikhfa nasal |
| short vowels | `a i u` | a / i / u |
| long vowels | `A I U` | aa / ii / uu |
| word boundary | none | 1 token |
| foreign | none | 1 token |

- Our 35 non-blank units map one to one onto their 35 non-blank, non-boundary, non-foreign tokens. **Our inventory
  has no distinction they lack**, so there is nothing to merge, and "collapsed to their granularity" is our PER as it
  stands.
- Their word-boundary token is the only structural difference. If it counts in their PER, it adds about one easy
  token per word. Our *+word tokens* column bounds that effect: Ibrahim A1 6.87 → 5.91, long A1 10.89 → 9.37.
- Unknowns that move a PER either way:
  - whether their consonants double under shadda (ours merge);
  - how they write idgham, iqlab and qalqala;
  - whether their reference follows the recited pause forms.

## tilawa on the same files

**How it was run.** `T/hear.mjs` loads tilawa's full tier from the local cache with `fetch` disabled, then feeds each
whole file through tilawa's own streaming listener (`createListener`: fbank, the streaming Zipformer one window at a
time, greedy CTC). It uses 450 ms windows advancing 320 ms, 128 frames of left context, 40 ms output frames, and
about 65 M parameters (67.8 MB int8). No tracker, reference or prior is involved. Audio is decoded by ffmpeg to 16 kHz mono with
channels averaged, as `qv_audio::decode` does, so Jibreel's anti-phase files hurt tilawa too (7.38% all against 5.27%
without them). It ran 922 files, 7.5 h of audio, in 16 min on 2 threads (RTF 0.035). The output is tilawa's greedy
phoneme string per file (`T/hyp/<set>/<reader>/<file>.mu`), in its muaalem-v3_2 inventory of 42 tokens.

**Mapping onto our units** (`per_muaalem::units`). muaalem writes shadda, ghunna and madd as repeated tokens, so
every run becomes one unit, as CTC and `span_units` merge them.

- Consonants map one to one.
- A short vowel followed by its long letter (`َا`, `ِۦ`, `ُۥ`) is our `A`, `I`, `U`.
- The hidden noon `ں` is `N`. The hidden meem `۾` (iqlab, ikhfa shafawi) is `m`, as our phonemizer writes them.
- Tasheel `ٲ` is `'`. Imala is `a`/`A`.
- Qalqala `ڇ`, sakt `ۜ` and ishmam `ؙ` have no unit and are dropped.
- The mapped tilawa reference is 0.94% away from ours Quran-wide. Most of the gap is the ṣila above, so mapping costs
  tilawa well under 1 pt.

**Three scorings**, all with bench-per-pro's alignment, edges and bootstrap:

| set | A1, our ref | **TL, our ref** | A1, tilawa's ref | TL, tilawa's ref | TL, native tokens | TL − A1, our ref |
|---|---|---|---|---|---|---|
| Ibrahim | 6.87 | **1.15** [0.87 1.44] | 6.99 | 0.64 [0.45 0.83] | 2.74 [2.39 3.10] | −5.72 [−6.43 −5.05] |
| Nabil | 15.27 | **6.04** [4.71 7.73] | 15.31 | 5.61 [4.29 7.29] | 7.86 [6.48 9.64] | −9.22 [−10.33 −8.08] |
| Long −Ellhidan | 10.89 | **3.59** [2.70 4.51] | 11.14 | 2.95 [2.09 3.86] | 4.89 [4.09 5.63] | −7.30 [−8.04 −6.63] |
| Long repeat-free | 11.00 | 3.42 [2.36 4.49] | 11.22 | 2.80 [1.75 3.86] | 4.78 [3.80 5.70] | −7.58 [−8.28 −6.89] |
| Long all | 12.22 | 4.65 [2.94 7.23] | 12.45 | 4.01 [2.32 6.56] | 5.89 [4.30 8.35] | −7.57 [−8.54 −6.77] |

- *Our ref* is the comparison that matters: both systems are scored against the same targets in the same units.
- *tilawa's ref* is `--muaalem-ref`: both are scored against tilawa's reference mapped onto our units. It moves A1 up
  by 0.1-0.25 pt and tilawa down by 0.5-0.6 pt. The ordering does not depend on whose reference is used.
- *Native* is tilawa's hypothesis against its own reference in its own tokens, unmerged (`--native`). Madd lengths
  and ghunna counts become repeated tokens there, so a short madd is a deletion. That is why it is higher than the
  mapped figures. It is the closest we can get to its published "gold PER 4.82%".
- By set, long-form without Ellhidan: test2 2.82%, test3 4.21%, fresh 4.10% (A1 10.39 / 12.38 / 10.60).
- tilawa's errors are mostly insertions on long-form (2.17 of 3.59 pt), and on Nabil deletions at his clipped ends.
  A1's are led by substitutions inside the text.

### Held-out status for tilawa

Not established, so every tilawa number here may be optimistic.

- tilawa 1.x trained on **tlog** (Tarteel users, amateur; our tlogdev amateur set comes from tlog) and **QUA**
  (`hetchyy/quranic-universal-ayahs`, CC-BY), distilled from muaalem v3.2 (NOTICE.md, README).
- QUA's reader list is not available locally: DESIGN §7 lists the dataset as gated and skipped, and nothing was
  downloaded for this doc. So we cannot say whether Ibrahim Akhdar, Nabil ar-Rifa'i (both EveryAyah readers) or the
  zaibihassan long-form readers are in it.
- The teacher's training data (muaalem) is a second possible route.
- Partial evidence against heavy overlap: tilawa's PER varies across our readers as much as ours does. Nabil is 5x
  Ibrahim, and Ellhidan 19.6%. That is what unseen readers look like. It is not proof.
- To settle it: read QUA's reader list (a metadata request, which needs the user's go-ahead because the dataset is
  gated), and check muaalem-annotated-v3's reciters.

## Comparison with the published 1.23%

Not like for like. Every difference we can name:

- **Data.**
  - Theirs: 16 unseen reciters, 1,780 clips, selection unknown.
  - Ours: two never-trained per-ayah readers (the same 194 short ayahs; Ibrahim at 32 kbps mono) and 10-11
    long-form readers on 33 whole files.
  - Reader quality, recording chain and clip trimming all differ. Our per-ayah files include trimming artefacts
    (Nabil) and our long files include repeats and the basmala.
- **References.**
  - Ours are generated by our phonemizer from tajweed-coloured text (`span_units`), with a fixed pause form at every
    ayah end and no alternatives.
  - Theirs are unknown: possibly aligned to what was recited, possibly with optional forms.
  - A reference that does not match what a correct reader says counts as model error here. Our reference is 0.5-1.0%
    away from tilawa's on these sets (TLref), mostly ṣila length, and tilawa reaches 1.15% against ours. A hearer
    that scores 1.15% against our reference leaves little room for it: reference error probably accounts for no more
    than about 1 pt of A1's 6.87%.
- **Units.** Near-identical inventories (above), apart from the word-boundary token, which can lower their PER by up
  to about 1 pt at our error levels.
- **Chunking.** Theirs streams 320 ms chunks. A1 also steps 320 ms chunks (chunk 8 × 40 ms, 2.56 s left context), so
  the deployed decoding granularity matches. Their right context inside or across chunks is not published.
- **Model.** 65 M parameters against our 10.6 M. Training data size and composition unknown.
- **Decoding.** Ours is greedy CTC with no language model and no reference constraint. We do not know whether theirs
  is greedy, beam or reference-biased. A reference-biased decode would make a PER on correct recitation
  meaningless as a hearing metric.

Ratios to 1.23%: A1 5.6x (Ibrahim), 12.4x (Nabil), 9.0x (the two pooled), 8.9x (long-form). Our most generous
figure, Ibrahim with offline full context and word tokens (4.59%), is 3.7x. **On held-out pro audio our listener
gets roughly 1 unit in 15 (Ibrahim) to 1 in 7 (Nabil) wrong, and 1 in 9 on long-form.** Their claim, if measured
comparably, is 1 in 80.

**tilawa makes this concrete.** On the same Ibrahim files, against our reference and in our units, a public 65 M
streaming model gets 1.15%, which is the published TajweedFormer level. So "the benchmarks differ" cannot explain
most of our gap. The caveat is tilawa's unverified held-out status.

## What it means for Round 2

- **Hearing is the bottleneck.** tilawa, at a similar 320 ms streaming step, makes 6x fewer errors than A1 on Ibrahim,
  2.5x fewer on Nabil and 3x fewer on long-form. Its edge is capacity (65 M against 10.6 M), a teacher (muaalem v3.2),
  LibriSpeech initialisation and its data (DESIGN §24). More context is not the likely reason: its look-ahead
  within a 450 ms window is of the same order as A1's within a 320 ms chunk.
- **Context is a lever we have only measured from below.** gb's weights, run offline with ~15 s of context both ways
  (wide) or the whole file (full), gain 1.4-1.9 pt, but they never trained with that mask, so this is a floor. A KD
  student of O-gbwide (gb/kdT) is bounded by that floor: a perfect Round-2 item 2 is worth about −1.5 pt PER on pro
  audio, from roughly 7 to 5.5 (Ibrahim). An offline teacher trained wide from scratch (T1-T3), or tilawa's posteriors
  as a teacher (DESIGN §24, ranked option 2; CC BY 4.0 allows it with attribution), could set a much higher ceiling.
- **The frame-sync students lose hearing.** X7R1 (+0.25 to +0.64 pt), a1R1 (+0.3 to +0.6) and X6R0 (+0.6 to +1.5) are
  worse than A1 on every held-out pro set, consistent with their dev and amateur PER and with A1 staying best on
  held-out following (evalx.md). X7R2 ties A1. A Round-2 student should be judged on this benchmark against c0 (and
  A1), not on dev2.
- **The largest gains are below the decoder.** The errors are nasal/lateral substitutions (l/n/m), short-vowel
  deletions, and per-reader differences: Nabil 15%, Ibrahim 7% on the same text, less than 1 pt of it at the
  clipped ends.
  - These point at data and augmentation: Round-2 item 3's acoustic pack, more pro readers, and bandwidth and codec
    variety.
  - They also point at reference audits: the ṣila length, 26:1 and the tanwīn-before-waṣl gaps above are training
    targets too, so the model learns them. The shared l/n/m sites are consonant confusions, not reference issues
    (tilawa hears them correctly).
  - A bigger or longer-trained model is the remaining lever.
- **Amateur dev PER (61%) is not a hearing number.** On correct pro audio the same weights score 7-11%. The amateur
  figure is dominated by what the learners actually said, not by what the model heard. Use bench-per-pro as the
  hearing gate.

## Reproduce

```
S=/tmp/claude-1000/-home-q4t-Code/6f51119a-4e6c-4f93-a8f8-a807983f3b39/scratchpad; W=$S/per-pro
S/heavy.sh W/run.sh ayah        # 889 per-ayah files x 9 arms -> W/ayah.tsv, W/ayah-all.txt (about 6 min)
S/heavy.sh W/run.sh long        # 33 long files x 8 arms -> W/long.tsv, W/long-all.txt (about 9 min)
S/heavy.sh W/reports.sh         # W/rep-{ibrahim,nabil,khaalid,dev,dev-nocancel,long,long-noellhidan,long-norepeat}.txt
S/heavy.sh node T/hear.mjs T/list.tsv T/hyp   # tilawa's listener over the 922 files (16 min), offline, -> T/hyp/**/*.mu
S/heavy.sh T/run.sh ours        # A1 + TL + TLref against our reference -> T/ours.tsv (--hyps T/hyps-ours)
S/heavy.sh T/run.sh theirs      # A1 + TL against tilawa's reference mapped (--muaalem-ref) -> T/theirs.tsv
S/heavy.sh T/run.sh native      # TL in its own tokens (--muaalem-ref --native) -> T/native.tsv
S/heavy.sh T/reports.sh         # T/rep-{ours,theirs,native}-{ibrahim,nabil,never,khaalid,ayman,jibreel-nocancel,long,long-noellhidan,long-norepeat}.txt
python3 -I T/edges.py T/hyps-in A1 TL   # edge and shared-error audit (T/hyps-in: Ibrahim + Nabil with --hyps, which also dumps _reference)
qv bench-per-pro --arm A1=listener:G --arm O-gbwide=wide:G/model.qvw --arm X7R1=band:S/x7/avg/model.qvw:1 \
  --ayah data/bench/cache/Ibrahim_Akhdar_32kbps --counts out.tsv        # one set by hand
qv bench-per-pro --from W/long.tsv --drop Mohamed_Ellhidan__Murattal   # re-report saved counts; --drop takes reader or reader/file
```

Binary: W/qv-pp (the ayah counts were made at md5 b37f666a, the long counts and all reports at 36875e78; the decode
and scoring paths are the same in both, and the later build only added the free-edge column and per-file `--drop`).
The tilawa runs used W/qv-pp2 (md5 ae54d13c) and the audit run W/qv-pp3 (8b8321f5, which adds the `_reference` dump);
their A1 rows are byte-identical to the earlier binaries' A1 rows.
`W/phase.tsv` holds the per-file channel levels; `W/jibreel-cancelled.txt` lists the 48 dropped files.
The unfiltered reports (`W/ayah-all.txt`, `W/long-all.txt`, `T/*-all.txt`) print "pooled" lines over every reader in
a run: held-out, dev and fragment readers mixed. They are run logs, not results; cite the `rep-*` files.
