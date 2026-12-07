# Dataset quality and published model results (28 Nov 2026)

How clean is the corpus we train on, how good are the candidate datasets, and what do published Quran models get from
which data? Companion to [datasets.md](datasets.md) (what others train on, what fits us), which this does not repeat.

Nothing was downloaded, no Kaggle push, no crates/ edit. Quran Lab's models were not run (NPL-1.3): their numbers are
quoted from their cards and leaderboard. tilawa (CC BY 4.0) was run offline as a second opinion on zaib only, never as
a teacher. S = the session scratchpad, W = `S/dq` (audit.txt, flags.tsv, dups.json, candidates.txt, results.txt and
the scripts). Every report below was re-derived by a verifier; their corrections are applied.

## Answer

- **Our corpus (X6 / Round-2, 568.6 h): 66 h supported bad, at most ~101 h (12-18%).** Almost all of it is tlog
  (55-90 h). The sampled audit first said 103 h. That counted the "noisy" flag, which tilawa does not back (14/38),
  and tlog cut-start / cut-end flags, which a duration check does not back.
- **Worst single folder:** site Abdullaah_3awwaad_Al-Juhaynee, 90% unheard. **Worst readers:** zaib Kaseb and
  Sufi, whose clips hold other ayahs. **Worst tlog shards:** clean-00037 and clean-00059, more than half bad.
- **Our duplicates:**
  - 475 exact tlog duplicate groups carry different ayah labels on bit-identical audio, with up to 53 labels for
    one recording. They are in the source parquet itself.
  - At least 8 of the 13 site folders largely repeat HF everyayah recordings.
- **Proposed exclusion list:** 11,944 utterances, 26.6 h, kept local in `data/dq/exclude.tsv` (built by
  `data/dq/exclude.py` from W). Not applied: the loader has no exclusion hook and crates/ was not touched.
- **Candidates:**
  - Usable: zaib new readers, everyayah.com unused Hafs folders and the unused tlog shards, each after gates
    ([datasets.md §5](datasets.md#5-fits-us-ranked)). muaalem needs the user's ruling.
  - Eval only: the QUD alignment benchmark, the best public truth for our onset bias.
  - Not usable: Buraaq (holds Ibrahim Akhdar, Ayman and Jibreel), and Quran Lab / QUA (their licences cover
    evaluating on them).
- **Published models:** A1 is a little behind the 2025 EveryAyah + tlog models (11.07 pooled per-ayah against 7.69,
  1.4x). It is 2.4-9.3x behind muaalem and tilawa (QL studio) and 5.6-27x behind TajweedFormer. The best results go
  with more distinct professional readers and hours. That effect is plausible but weaker than first reported: 1,197
  training readers took one unseen reader only from 11.91 to 9.10. Phone audio (tlog) buys phone robustness, not
  clean-reader accuracy.

## 1. Our corpus

Audited set: x6-shards.txt with x6::open's exclusions, minus the dev2 readers. That is 179,882 utterances, 568.6 h.

Sample (`W/sample.tsv`, seed 20261128): per reader or tlog shard, max(30, 2.5%) of utterances. That gives 5,535
utterances (17.9 h): hf 1,600, site 390, zaib 870, tlog 2,675.

How it was scored:
- **A1:** G-B `model.qvw` with its chunk mask, run by W/tool (dqpost) over the stored fbank. It was checked against
  `bench-per-pro` on the 870 zaib wavs: 23.65% against 23.63%, and 98.4% of files within 2 pt.
- **Wrong ayah:** hypotheses with PER over 35% were matched against all 6,236 ayahs and the neighbouring spans.
- **Duplicates:** hashed over the whole corpus.
- **tilawa:** a second opinion on zaib only. tlog is in its training data.

**What A1 heard before:** the final fine-tune stages (e onward: 16 pro shards plus 73 tlog shards at 1:2, 476 h) hold
no zaib or site data. Its ancestors did: v3 had site plus RetaSy, and v5f added the 32 zaib readers, models.toml. The
sampled tlog, and 29% of the sampled hf, is final-stage training data. There, high PER is a conservative sign of bad
data. For zaib and site, part of the PER is A1's own weakness.

### By source (hours scaled to the full corpus)

| source | h | sampled | A1 PER all / unflagged / flagged | bad h, first audit | bad h, corrected | what holds up |
|---|---|---|---|---|---|---|
| hf | 245.2 | 1,600 | 10.6 / 10.2 / 29.0 | 5.7 (2.3%) | **5.2** | extra speech 3.2 h, near copies 1.9 h; noisy dropped |
| site | 22.0 | 390 | 16.3 / 9.3 / 64.7 | 3.0 (13.7%) | **3.0** | Juhaynee 1.8 h; copies of HF 0.6 h (lower bound) |
| zaib | 20.2 | 870 | 23.6 / 14.6 / 68.1 | 3.6 (17.9%) | **3.1** | extra speech 1.9 h, wrong label 0.6 h; noisy only where tilawa PER ≥ 30% |
| tlog | 281.1 | 2,675 | 43.1 / 20.1 / 75.8 | 91.2 (32.4%) | **54.9 - 90.1** | unheard, wrong label (180 of 216 have another ayah at ≤ 0.25/unit), exact copies, neighbour run-on |
| all | 568.6 | 5,535 | | 103.5 (18%) | **66 - 101 (12-18%)** | |

- **tlog flags not supported by duration:** median s per reference unit is 0.164 unflagged, 0.222 for extra_speech
  (which agrees with the flag), and 0.167 / 0.175 for trunc_start / trunc_end. A cut clip should be shorter, so these
  flags are not supported. 17.4 h of tlog rests only on trunc or noisy flags: that is the gap between 54.9 and 90.1.
- **Not counted:** another 36 h [32, 41] of tlog has PER over 50% with no cause found. A1 hears amateurs poorly, so
  this is an upper bound.
- **tilawa on zaib:** 16.10% against A1's 23.63% (paired −7.5 pt [−8.1, −7.0]). Neither model trained on these files
  in its final stage. Agreement with the flags:

  | flag | tilawa agrees |
  |---|---|
  | wrong_label | 26/26 |
  | extra_speech | 52/54 |
  | trunc | 8/9 |
  | mismatch | 16/22 |
  | unflagged files (tilawa PER under 30%) | 720/734 |
  | noisy | **14/38** |

### Worst readers and shards

| reader / shard | src | bad % sampled [Wilson] | A1 PER | tilawa PER | evidence | action |
|---|---|---|---|---|---|---|
| Abdullaah_3awwaad_Al-Juhaynee_128kbps | site | 90 [74, 97] | 81.9 | - | energy present; A1 hears 0-16 of 24-213 units. Splits on level: good only at shift ≤ −1.4 (3:41, 8:42, 9:11, PER 13-19%); 2:278 at +1.54 scores 100%. Anti-phase stereo, as with 48 Jibreel files in per-pro.md, is a guess (no audio on disk) | drop the folder (2.15 h); refetch with a phase check if wanted |
| Ahmed_Kaseb__Murattal | zaib | 57 [39, 73] | 51.7 | 48.8 | 17:45 contains 17:43; 46:4 runs into 46:5; clipped in 21 of 30 files (> 0.1% of samples) | drop (0.70 h) |
| Abdul_Rashid_Sufi__Murattal | zaib | 50 [33, 67] | 42.8 | 41.2 | 26:104 is 26:91, 22:9 is 22:7, 72:25 is 72:27 (0.10/unit), 2:80 is the end of 2:83. Riwayah unverified (datasets.md: aligns at −1.29/frame). The a/A→i/I rate is the highest under both models but rests on 2-3 events | drop; **user should listen** |
| Khalid_Al_Jalil__Murattal | zaib | 37 [22, 55] | 43.5 | 33.4 | 5 wrong labels | review |
| Youssef_Al_Aidarous__Murattal | zaib | 37 [22, 55] | 34.7 | 21.8 | 5 of 11 flags are noisy (unsupported) | keep |
| Abdullah_Khayat__Murattal | zaib | 30 [17, 48] | 44.0 | 28.0 | mostly mismatch; band top 4.4 kHz. The "2:276 is 2:269" example is withdrawn (best alternative 0.61/unit) | keep |
| Abdulrahman_Al_Zawawi__Murattal | zaib | 70, **23** with noisy gated by tilawa | 48.6 | 32.9 | low SNR: A1's weakness more than bad data | keep |
| tlog clean-00037 / clean-00059 | tlog | 55 / 54 | 53.5 / 56.8 | - | 23 / 22 wrong labels in ~95; al-Fatiha under 27:32, 75:9 under 75:18 | drop both shards (11.1 h) |
| tlog clean-00000 | tlog | 48 [38, 59] | 48.5 | - | mostly extra speech | keep; next to drop if needed |
| tlog best: clean-00003, clean-00052 | tlog | 20 / 22 | 31.5 / 31.7 | - | | keep |
| hf parhizgar | hf | 20 [10, 37] | 10.2 | - | all of it is copies of site Parhizgar_48kbps | drop the site copy |
| hf menshawi, muhammad_ayyoub | hf | 4 / 9 | 19.9 / 22.4 | - | narrowband: 3.46 kHz (8.8 h) and 2.65 kHz (4.4 h). minshawi, a different recording, scores 8.7 | keep |

### Duplicates (whole corpus)

| kind | groups / copies | hours | where |
|---|---|---|---|
| exact, bit-identical fbank | 553 groups (551 tlog), 1,770 extra copies | 5.35 h extra | **475 groups carry different ayah labels**, up to 53 per group (clean-00037), so at most one label per group is right. In the source data: local `data/tlog/clean-00052.parquet` has 142 duplicate FLAC payloads in 42 groups |
| near (same recording, prepared twice) | ≥ 604 copies | ≥ 2.86 h | site against hf for the same reader; Ajamy 57 between feats and feats-c/pro |
| near, missed by dups.py | +185 site entries within ±2 frames of the folder's modal codec offset | +0.36 h | the verifier estimated ~0.7 h; dups.py computes the spectrum distance D but never filters on it |

These 8 site folders sit at a near-constant codec offset from HF, the sign of one master encoded twice: Parhizgar 77/77,
Maher 26/26, Abdul_Basit 94/113, Shuraym 41/69, Minshawy 74/76, Mustafa_Ismail 143/145, Alafasy 69/87 and Husary
114/184. For contrast, a different recording (Juhaynee against basfar) matches 2/163. None of these readers is a
bench reader. Prep low-passes every input at 5.9 kHz, so the site copy adds nothing.

### Other checks

| check | result |
|---|---|
| riwayah | **inconclusive.** No reader shows a clear riwayah pattern. Sufi is still a candidate (above); Kameny and Diban in test2 likely are not Hafs (datasets.md §4) |
| slow styles | abdulsamad 0.45 s/unit, husary 0.37 and site Karim_Mansoori 0.42, against a 0.20 median. All score well (4.7-10.5%): style, not a defect |
| clipping (zaib wavs, > 0.1% of samples at full scale) | 104/870 files: Peshawa 30, Kaseb 21. PER 29.0 against 22.9. The wavs are our 16 kHz decodes of the Opus source, so the clipping may be ours |
| local tlog audio | 10 parquets are on disk (00004, 00020, 00021, 00036, 00041, 00050, 00052, 00061, 00068, 00072) |

### Proposed exclusion list (`data/dq/exclude.tsv`, local only)

| reason | utts | h |
|---|---|---|
| tlog shards clean-00037, clean-00059 | 7,220 | 11.07 |
| exact copies with mixed labels (all members) | 2,165 | 6.59 |
| near copies (the site member is dropped where there is one) | 604 | 2.87 |
| site Juhaynee folder | 683 | 2.15 |
| sampled extra_speech | 423 | 1.36 |
| zaib Kaseb folder | 188 | 0.70 |
| zaib Sufi folder (pending a listen) | 192 | 0.66 |
| sampled wrong_label | 162 | 0.44 |
| site copies of HF at the modal offset | 185 | 0.36 |
| exact copies with the same label (extras) | 80 | 0.28 |
| sampled unheard | 42 | 0.09 |
| **total** | **11,944** | **26.6** (tlog 19.4, site 5.0, zaib 1.7, hf 0.4) |

The list covers the remaining ~40 h of supported tlog defects only where they were sampled. Removing them across the
corpus needs a full-tlog wrong-ayah pass, the same A1 matcher over 107k clips. That is a heavy.sh job, not run.

## 2. Candidate datasets

Lab = label reliability, Aud = audio, Cov = coverage; A good, B usable with care, C weak, D unusable. Licences,
contamination and verdicts are in [datasets.md §3](datasets.md#3-candidate-datasets); this table adds quality evidence.

| dataset | Lab | Aud | Cov | quality evidence (after verification) |
|---|---|---|---|---|
| tarteel-ai/everyayah (HF) | B+ | C | C | 5.9 kHz top (DESIGN.md:761). This fits an HF-side low-pass but was not measured on the same files as the site copies. Merged folders: Ajamy 1,115 and Husary 930 repeated ayahs are different recordings of one reader. The "abdulsamad twice" claim was a counting artefact (one shard read from two folders; X6 drops it). Counts cover 49 of 132 shards. Split method not documented |
| everyayah.com | B+ | B | C+ | 70 Arabic folders at 16-192 kbps, plus 3 Warsh and 7 translation folders. Missing: Ibrahim 64k (all), Mustafa Ismail 48k (4,220). cut30: Ibrahim 32k 7.2 kHz, Jibreel 7.2, Ayman 9.5, Qahtaanee 11.3, Nabil 12.6. At least 8 of our 13 site folders repeat HF |
| tlog / tlog-clean-sf16k | D+ | C | A- | labels from filenames, "not validated further". 1.4% fail to decode. Exact copies under several ayahs (2.1% of rows locally; 475 mixed-label groups in our 30 shards). 20-32% of sampled hours bad (§1). No speaker ids |
| greentechapps user_recited_verses | B- | C | B | 8,950 clips, 23.1 h; kept where 2 ASR models give CER < 0.3; ~22% women. Not re-checked |
| RetaSy | B- / C | C | B (learners) | α 0.63; crowd 0.77; 0.89 against the expert. Only 1,166 of ~7k clips labelled. 47% women. No licence |
| Buraaq/quran-md-ayahs | B+ | C+ | C | everyayah.com folders. **Contains Ibrahim Akhdar, Ayman Sowaid, Jibreel.** Nabil and Qahtaanee are absent; its Hani Rifai is a different folder. A name filter via `nn_data::bench_reciters()` would work (not `W/bench-reciters.txt`) |
| obadx/muaalem-annotated-v3 | A- words, B phonemes | B+ | B (pro) | segmenter 0.9935; 5,400 of 286,537 segments sent to humans; 848 h, 22 male experts. Madd and pace are declared per mushaf, not per segment. Test holds out mushafs, not readers |
| obadx/qdat, qdat_bench | C+ | C | C | qdat has conflicting ids; qdat_bench is 159 clips, one annotator. Not re-checked |
| zaibihassan | B text, C? timing | B- | A- (pro) | silence cuts with run-on (§1). Local copies are 16 kHz, so "48 kHz" can be refuted only where the top is under 6.5 kHz: Khayat 4.4, Najad 4.7, Al Safi 6.1, Abdul Munim 6.5. The 7.2-7.5 kHz group proves nothing. The timing grade rests on one disputed estimate (critic.md:34, Abdal) |
| QUA | B claimed | B mixed | A | 240 recitations, 6,500+ h, 524 GB; overlaps everyayah, mp3quran and zaib. **QUA-1.0 covers training, tuning and benchmarking** |
| QUD quran-alignment-benchmark | A- | B | C | 16 recordings, 357 min, 18,421 words reviewed by ear, ±50-100 ms; one recording is 36% of the words. **Best truth for our onset bias** |
| quranlab/quran-audio (links only) | B | n/a | B | "occasional imperfect spans"; useful as a cross-source reader list for dedupe. Lists ibrahim-al-akhdar |
| Quran-Lab asr / tajweed benchmarks | B+ / ? | B | C | NPL-1.2: "evaluated" makes a model a derivative. This is second-hand, quoted in tilawa's NOTICE; the gated cards were login stubs. **Do not evaluate on them** |
| Quran-Lab sawt-v6 | n/a | D | C | upper band AI-generated; non-commercial |
| FaisaI/tadabur | C | B? | A | automatic WhisperX alignment; CC BY-NC |
| IqraEval / QuranMB | C / B- | B | C | acted errors in an MSA reading style; NC |
| quranicaudio.com, mp3quran.net | B | B / B- | B+ / A | whole surahs. Filter out taraweeh, translations and non-Hafs. QF-derived timings stay local |

Gaps: women only in learner sets (RetaSy, QuranMB, qdat_bench, the greentech set). No clean child set. A pace label
only in muaalem. Mistake labels with reported agreement only in RetaSy (α 0.63).

## 3. Published model results

PER unless noted. QL board = Quran Lab's tajweed benchmark (board.json, 7 Nov 2026): 1,780 clips, 16 unseen pro
readers, 4.24 h, EveryAyah excluded. It is scored by Quran Lab on tj3 tokens against the closest legal reading, and
reported as studio / phone / overall.

| model | training data | size, streaming | own result | QL board | comparable? |
|---|---|---|---|---|---|
| TajweedFormer V4 (Quran Lab) | not published; v3 used ~5,400 h per epoch from ~1,200 readers, phone audio and broad Arabic | Zipformer2 65M, 160-480 ms | 1.23 at 320 ms: a "calibration read" (thresholds) | **0.57 / 1.98 / 1.27** (greedy, c24_l256) | 1.23 matches A1's chunk, not its scoring |
| zipformer_p-arabic-v3 (QL) | as v3 | 65.5M, yes | qasr-bench v1.1: 1.43 studio / 3.65 phone / **9.10 one unseen pro**; 24 benchmark clips leaked into training | 0.85 / 3.69 / 2.27 | |
| zipformer_p-arabic-v2 (Muno459) | 1,527 h broad Arabic + 512 h Quran (EveryAyah 392, tlog 85, muaalem 27) | 64.7M, 480 ms | own 400 clips: 3.31 / 8.14; qasr-bench v1.1: 5.19 / 7.92 / **11.91** | - | |
| zipformer_p-quran (Muno459) | ~1,700 h Arabic, then EveryAyah, tlog, muaalem | 65.5M, yes | 7.69 (3 held-out EveryAyah readers) / **14.97** unseen reader / 13.49 phone | - | closest analogue to our per-ayah set |
| muaalem v3_2 (obadx) | 848 h, 22 experts, auto-labelled | w2v-BERT 0.6B, offline | 0.54 (mushafs held out, readers likely seen, own tokens); qdat_bench 5.78 | 1.65 / 5.79 / 3.72 | ~3x self-report inflation, partly tokens |
| tilawa spliced-clean@1 | distilled from muaalem; tlog, QUA, zaib, everyayah, muaalem, qdat | Zipformer2 ~65M, 320 ms | gold 4.82 (set undescribed) | 2.84 / 7.48 / 5.15 | ours: **1.15 Ibrahim / 6.04 Nabil / 3.59 long-form**. Ibrahim is teacher-seen (datasets.md); zaib lists both readers |
| HisnLabs tajweed-v2 | 27.7k clips: 13 EveryAyah readers, RetaSy, Warsh; muaalem labels | whisper-base enc 20.6M, offline | 2.3 on a held-out reader, **scored against the teacher's output, not truth** | - | **not a PER**; leave out of comparisons |
| tarteel whisper-base-ar-quran | not stated | 74M, offline, text | WER 5.75 | WER 5.27 / 24.01 / 14.64 | a phone gap, not a reader gap |
| Hafs2Vec (Iqra'Eval 2025) | 94 h EveryAyah + QUL (28 readers) + 79 h Iqra'Eval | XLS-R 1B, offline | 1.55 pro dev; QuranMB F1 46.5 | - | a different task |
| Al-Zaro, IEEE Access 2025 | private | DeepSpeech, offline | PER 6.18, WER 3.11 | - | WER < PER: a different unit; not comparable |
| **A1 = gb:c8 (ours)** | final stage 16 pro + 73 tlog shards at 1:2, 476 h. Ancestors: all HF everyayah, site (v3), RetaSy, 32 zaib readers (v5f), ~75+ pro readers. No external pretraining or teacher | Conformer-CTC 10.6M, 320 ms | **6.87 Ibrahim / 15.27 Nabil (11.07 pooled) / 10.89 long-form** | not run; must not be | long-form is in-domain zaib and gated every arm decision |

### What the numbers say

- **A1's place:**
  - Pooled per-ayah, it is **1.4x behind** zipformer_p-quran's 3 held-out EveryAyah readers (11.07 against 7.69).
  - Against QL studio it is **2.4-9.3x** behind muaalem and tilawa (pooled 3.9-6.7x).
  - Against TajweedFormer it is **5.6-27x** behind (6.87 / 1.23 up to 15.27 / 0.57).
- **Is our bench easier or harder than QL's?** About the same. tilawa's two-reader mean on our sets is 3.60,
  against 2.84 on QL studio (1.27x). Ibrahim alone looks 2.5x easier and Nabil harder.
  - Scaled by that pooled ratio (3.08), A1 would score **~8.7%** on QL studio (range 7-17%). That is an
    extrapolation only. The tokens differ (35 merged units against tj3 with a word token).
  - Our sets are 2 readers on 194 ayahs, against QL's 16 readers.
- **Data that goes with good results:**
  - **Readers and hours.** On QL studio: TajweedFormer (~1,200 readers) 0.57, muaalem (22 readers, 848 h) 1.65,
    tilawa 2.84. On the 3 held-out EveryAyah readers, more readers cut the error 3.6x. On the single truly unseen
    reader it was only 1.3-1.6x (14.97 → 11.91 → 9.10), and a 6x spread between readers remained. So reader count
    helps but does not settle hard readers.
  - **Phone audio** (tlog in zipformer_p-arabic, tilawa) goes with small phone gaps. whisper-base, without it, gets
    5.27 studio and 24.01 phone.
  - **Clean labels:** the muaalem-labelled models lead, but tilawa and HisnLabs score against the teacher's labels,
    so how much of the lead comes from labels and how much from teacher agreement cannot be separated from outside.
    tilawa is not a teacher for us (user).
  - **Self-reported figures** are inflated in one checked case (muaalem, ~3x), partly by its tokens. Benchmarks that
    hold out readers are the ones to quote.
- **For us:** we have ~75 pro readers already, so more readers (zaib +65) is the clearest data lever. The other is
  cleaner tlog: 55-90 h of its 281 h is bad, and amateur PER (dev) is our weakest number.

## 4. Recommendations

| # | action | data | needs |
|---|---|---|---|
| 1 | **Drop from our corpus** | `data/dq/exclude.tsv`, 26.6 h: tlog clean-00037/00059, mixed-label exact groups, near and site copies of HF, Juhaynee, Kaseb, Sufi, the sampled supported flags | an exclusion hook in the loader (crates/, not done); a new arm against the control, not mid-curriculum ([curriculum.md](curriculum.md)) |
| 2 | Full-tlog clean pass | wrong-ayah matcher and exact-hash dedupe over all 107k tlog clips (~40 h more expected) | heavy.sh run of dqpost plus match.py; then re-list |
| 3 | Keep | Zawawi, Aidarous, Khayat, menshawi, muhammad_ayyoub, the slow readers | "noisy" and "narrowband" are A1's weakness or style, not label errors |
| 4 | The user should listen | zaib Sufi (riwayah, other-ayah clips); test2 Kameny and Diban (datasets.md §4) | user |
| 5 | Add: zaib `Verses/`, ~65 new readers | the strongest lever by §3 | **download approval: ~89 GB Opus** (pro rata of 175 GB / 128 folders), Kaggle-side fetch; the 4 gates in datasets.md §5 plus a duration-ratio gate and the A1 wrong-ayah matcher on every reader (zaib's silence cuts run on) |
| 6 | Add: tlog-clean unused ~43 shards (~560 h) | amateurs, phone | **approval: ~30 GB FLAC** (pro rata of 55 GB / 79 shards); exact-hash dedupe and the wrong-ayah pass before use; bench recording-id filter |
| 7 | Add: everyayah.com unused Hafs folders (~60) | new pro readers, mujawwad and Husary Muallim | **approval: not measured, roughly 2-4 GB per full folder at 64-128 kbps**; dedupe against HF (8 folders already repeat HF); phase check on the stereo downmix; exclude the 5 bench folders, Warsh and translations |
| 8 | Eval: QUD quran-alignment-benchmark | measuring onset / timestamp bias (357 min, word truth ±50-100 ms) | **approval** (357 min of audio; size not read); CC BY annotations, audio rights unclear |
| 9 | Eval: qdat_bench | amateur tajweed errors (159 clips) | **approval** (small); never train on qdat if it is scored |
| 10 | Optional: refetch Juhaynee with a phase check | 683 files, ~124 MB at 128 kbps | **approval** |
| 11 | muaalem-annotated-v3 | the only pro hadr, mujawwad and teaching | **approval: 97 GB**, plus the user's ruling on long-form waqf cuts (datasets.md §5 #4) |
| - | Do not use | Buraaq (bench readers; a duplicate of site), QUA, the Quran Lab sets, sawt-v6, tadabur, IqraEval | licence or contamination |

Bulky working files W/lp.bin (231 MB) and W/fp.npz (82 MB) can be pruned. W/corpus.json, W/dups.json and W/flags.tsv
are needed to rebuild the list.
