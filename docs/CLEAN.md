# The clean reference and model

Nothing here comes from Quran Foundation or quran.com: not the text, the labels, the filters or the tests.

## Reference (`qv_text::tanzil`)

`cargo run -p qv-text --example clean_ref` builds `data/ref-clean.json` (not committed) from three files in
`data/tanzil` (not committed either):

| File | Source | Licence, as stated there |
|---|---|---|
| `quran-uthmani-2017.txt` | the copy of Tanzil's text the annotations index, linked from cpfair/quran-tajweed's README | "License: Creative Commons Attribution 3.0 [...] Permission is granted to copy and distribute verbatim copies of this text, but CHANGING IT IS NOT ALLOWED. [...] This quran text can be used in any website or application, provided its source (Tanzil.net) is clearly indicated, and a link is made to http://tanzil.net" |
| `quran-uthmani-now.txt` | tanzil.net/download, Uthmani with pause marks | the same |
| `tajweed.json` | github.com/cpfair/quran-tajweed, `output/tajweed.hafs.uthmani-pause-sajdah.json` | "This data file is licensed under a Creative Commons Attribution 4.0 International License, while the original Tanzil.net text file linked above is made available under the Tanzil.net terms of use." |

Words are Tanzil's, but 37:130 إِلْ يَاسِينَ is one word. 6,236 ayahs, 77,429 words.

The small waw and ya (U+06E5, U+06E6: لَهُۥ, ٱلنَّبِيِّۦنَ) are long vowels here. The older reference read them as marks, so
they were short; models trained on one reference must be run with it.

## Audio (`train/kaggle/clean-shards.txt`)

Checked at each source on 11 Dec 2026. Every clip's target comes from `ref-clean.json`, never from the dataset's own
text: tlog clips are placed by their file name (`<surah>_<ayah>_<id>`), fawazahmed0 clips by matching their text to a
verse of the clean reference, zaib clips by their `<surah><ayah>.opus` path.

| Folder | Dataset | Licence, as stated there | Notes |
|---|---|---|---|
| `feats-qa` | huggingface.co/datasets/fawazahmed0/quran-audio (87 of 261 shards) | `license: cc0-1.0` in the dataset card; sources named there: everyayah.com, qurancomplex.gov.sa | Its four `-ayat` folders (`ayat-12-1-2020`, `ayyoub-ayat`, `muhanna-ayat`, `الحذيفي-ايات`, the Complex's sets) state no riwayah, and the Complex also publishes Qalun and Warsh readings: dropped with `--exclude-reciters`. |
| `feats-c/tlog`, `feats-tlog` | huggingface.co/datasets/deepdml/tlog-clean-sf16k (31 shards) | none in the derivative's card; it is "a filtered derivative of `tarteel-ai/tlog` split `clean`", whose card states `license: cc-by-4.0` | Phone and laptop recordings by app users; no speaker IDs (every clip is reader `tlog`). The six amateur bench shards (clean-00021, 41, 50, 61, 68, 72) are never trained on. Riwayah is not stated per clip; learners read the common Hafs text. |
| `feats-zaib` | huggingface.co/datasets/zaibihassan/Quranic-Recitation-Data (122 readers, a seeded sample of verses each) | `license: apache-2.0` in the dataset card | Fetched from the dataset's own CDN (`cdn.mualim.app`, named in its card) with Hugging Face as the fallback. No reader marked Warsh (or any other riwayah) is listed. |

Not used: tarteel-ai/everyayah, RetaSy, Buraaq, the user's recordings, and any exclusion list or filter made with an
older model. The held-out readers (`HELD_RE` in run-clean.sh, the bench list) are dropped from training by name.

## First model: clean-c8 (11 Dec 2026)

Trained from random weights on Kaggle T4 (qwesdme/qv-clean-train), 45,000 steps, 577.3 h (fawazahmed0 + tlog; zaib not yet), 4 "-ayat" folders (33.5 h) excluded. Average of the last 4 checkpoints. Final train loss: chunk 1.28, band 1.55. Weights: private Kaggle dataset qwesdme/qv-clean-model (`clean-c8/` loads in qv-engine; `clean-band/` runs in `qv listen`).

Held-out evaluation, chunk 8 (the app's mask), labels from ref-clean only:

| set | n | PER | words tracked (cold / page) | ayah ends hit (page) | wrong jumps/min (cold / page) | first lock (page, median) |
|---|---|---|---|---|---|---|
| pro: 15 held-out zaib readers | 177 ayahs; 30 passages, 35 min | 10.73% | 92.9% / 95.1% | 98.3% [95.2-99.4], n=180 | 1.39 / 0.34 | 1.12 s |
| phone: tlog shard 21 (never trained on) | 1,000 clips (PER); 300 (tracking), 48 min | 55.02% | 34.7% / 43.3% | 44.0% [38.5-49.7], n=300 | 8.16 / 4.56 | 2.04 s |

Wrong jumps do not count a formula (ta'awwudh or basmala, surah 0 in the tracker), which the apps never display (rescored 12 Dec; before, they did). Phone labels are the ayah the user meant to read, not a transcript, so part of the phone error is label noise. Phone recordings are the weak spot. Scores: `train/eval/results/`.

## Second run: clean-c8b (11 Dec 2026)

Continued both arms of clean-c8 for 40,000 more steps on Kaggle T4 (qwesdme/qv-clean-train2, `train/kaggle/launch-clean2.sh`), lr 3e-4, warmup 500. Data: 1,003.8 h, 352,672 utterances, 143 reciters (fawazahmed0, zaib, tlog incl. 43 more shards). Excluded: the 4 "-ayat" folders and Abdullah_Awad_al_Juhani (100% PER on all 5 clips checked; 33.95 h dropped in all). Held-out check passed. Final train loss: chunk 1.46, band 1.67. Weights: `clean-c8b/` and `clean-band2/` in qwesdme/qv-clean-model.

Same held-out sets as clean-c8:

| | clean-c8 | clean-c8b |
|---|---|---|
| Pro PER (177 ayahs) | 10.73% | 9.48% |
| Phone PER (1,000 clips) | 55.02% | 53.10% |
| Pro words tracked, cold / page (30 passages, 35 min) | 92.9 / 95.1% | 90.8 / 92.9% |
| Pro wrong jumps per min, cold / page | 1.39 / 0.34 | 1.42 / 0.34 |
| Pro first lock, cold / page | 2.36 / 1.12 s | 2.36 / 1.12 s |
| Phone words tracked, cold / page (300 clips) | 34.7 / 43.3% | 34.7 / 43.0% |
| Phone wrong jumps per min, cold / page | 8.16 / 4.56 | 8.37 / 5.00 |
| Scenario bench (2 readers, visible page), ayah-correct | 89.6% | 88.8% |

Paired by passage, clean-c8b tracks fewer words in 19 of 30 pro passages and more in none (−37 words of 1,730). The lower PER does not carry over to tracking, so **clean-c8 stays the app model**. Phone-mic quality is still weak for both.

## Label audit (12 Dec 2026)

Many tlog labels are the ayah the user meant to read, not what they read. `qv label-audit` (kernel
`train/kaggle/kernel-audit.py`) runs clean-c8 over every training clip, searches the whole clean reference for what it
heard, and `train/eval/label_classify.py` sorts each clip into keep, relabel (it read a different ayah), trim (it read
part of the labelled ayah, or the label runs past what it read), or drop (too little heard, unmatched). Clips are never
cut or altered: a relabel or trim only changes the target. The trainer applies the list with `--relabel`.

8 parts, 282 shards, about 464,000 clips. Kept: fawazahmed0 96.1%, zaib 93.5%, tlog about 38–40% (33–38% unmatched,
about 8% relabelled, 3–4% trimmed). The fix list: 138,313 drops, 14,431 trims, 30,323 relabels (private Kaggle dataset
qwesdme/qv-clean-fixes).

fawazahmed0's `Abdullaah` folder is 92% "too little heard" (2.7 h in the audited parts) and its source is not stated:
excluded by name.

Two of the audit's parts covered the same tlog shards, so 9 of the 73 tlog shards (about 44,000 clips) were never
audited and kept their own labels in runs 3 and 4. The second audit (below) covers all 73.

Second audit (for run 5): clean-r3 audited every tlog shard again. A tlog clip is kept when both judges keep it, gets a
fix when both fix it to the same target (within max(2, 10%) edits; `train/eval/labelbench/agree.py`), and is dropped
when they disagree; the 9 shards only clean-r3 audited follow clean-r3. fawazahmed0 and zaib keep clean-c8's verdicts.
The list: 145,411 drops, 12,277 trims, 26,067 relabels (private Kaggle dataset qwesdme/qv-clean-fixes2).

Memorisation check: on tlog clips clean-c8 trained on it keeps 40.3% of labels; on never-trained shards 21 and 41, 39.4%
and 30.7%. The audit is not just repeating labels it learnt.

### How precise is it (`train/eval/labelbench/`)

The tool is scored on held-out clips whose true label is known, with about 60% of their labels deliberately swapped
(a nearby ayah, a far one, another surah, or a label that runs into the next or previous ayah). Only the labels are
swapped; the audio is the original file, untouched. A fix counts as right if its target is within max(2, 10%) edits of
the true one (`--part` also accepts a trim inside the true ayah).

| set | clips | fixes right | wrong labels left after the fix | good labels dropped |
|---|---|---|---|---|
| pro: held-out readers (zaib, fawazahmed0) | 652 | 99.4% | 1.0% | 1 |
| phone: tlog shard 21, clips both models accept | 2,009 | 97.4% | 1.6% | 0 |
| phone: tlog shard 41, same | 1,514 | 97.3% | 1.9% | 0 |
| phone 21, two judges must agree (clean-c8 + clean-r3, `agree.py`) | 2,009 | 97.8% | 1.3% | 16 |
| phone 41, two judges | 1,514 | 98.4% | 1.2% | 10 |

Most remaining misses are clips that run into the next ayah, where the answer key itself is not exact. The tool
drops rather than guesses: of the swapped phone labels it could have recovered, about 120 per shard are dropped
(170–200 with two judges).

## Third run: clean-r3 (12 Dec 2026)

Fine-tuned clean-c8 (both arms) on the audited labels (qwesdme/qv-clean-train3, `train/kaggle/launch-clean3.sh`;
`--relabel` applied 10,853 relabels, 4,853 trims, 50,686 drops). 171,566 utterances, 562.8 h, 144 reciters.
The "switch" arm (`--switch 0.12,1.0,1.5`, training on clips that jump between ayahs) is clean-r3. Weights:
`clean-r3/` in qwesdme/qv-clean-model. It is the app's "Quick voice" model, run with `QV_X_PAGE_PRIOR=0.9 QV_X_YOUNG=2`
("app" below).

Same held-out test sets as above:

| | clean-c8 | clean-r3 | clean-r3, app settings |
|---|---|---|---|
| Pro PER (177 ayahs) | 10.73% | 9.97% | |
| Phone PER (1,000 clips) | 55.02% | 54.40% | |
| Pro words tracked, cold / page (30 passages, 35 min) | 92.9 / 95.1% | 96.0 / 98.3% | – / 98.0% |
| Pro wrong jumps per min, cold / page | 1.39 / 0.34 | 1.44 / 0.31 | – / 0.17 |
| Phone words tracked, cold / page (300 clips) | 34.7 / 43.3% | 39.2 / 47.0% | – / 48.0% |
| Phone wrong jumps per min, cold / page | 8.16 / 4.56 | 11.25 / 6.48 | – / 4.87 |
| Phone, 93 clips whose label both audits accept: words, page | 86.8% | 89.4% | 89.5% |
| the same, wrong jumps per min, page | 2.24 | 2.51 | 1.29 |
| Scenario bench (2 readers, visible page), ayah-correct | 89.6% | 91.1% | |

Paired by passage (pro, page): clean-r3 tracks more words in 14, fewer in 2 (+54 words). Most phone clips' labels are
not what was read (see the audit), so the 300-clip phone numbers mostly measure label noise; the 93 verified clips are
the better phone measure, but they were chosen by our own models. Scores: `train/eval/results/clean-r3*.json`.

## Second held-out set: whole recordings (12 Dec 2026)

Whole, unaltered recordings that no clean model trained on (not zaib, not tlog, not fawazahmed0), converted to 16 kHz
mono and nothing else. Checked at each source on 12 Dec 2026.

| set | source | licence, as stated there | what it is |
|---|---|---|---|
| phone | huggingface.co/datasets/nurlingo/quran-recitation-events | CC BY 4.0 in the dataset card; reciters consented; reference text Tanzil | 162 recordings, 236 min, 2 reciters (R1 131, R2 31), phone/laptop mics; annotated omissions are left out of the words to track |
| pro | Wikimedia Commons, uploads by Atcovi of Aaqib Azeez's recitation ("own work", "Hafs an Asim") | CC0 (all 15 files) | 15 recordings, 195 min: whole surahs 19, 31, 32, 36, 48, 50, 55 (twice), 56, 67 (twice), 70, 71, 72, and 12:1-22 live |
| pro | Wikimedia Commons, uploads by Anasskoko of his own recitation ("ruwaya of Hafs") | CC BY-SA 4.0 (all 26 files) | 26 short surahs: 1 and 90-114 |

File list, sizes and SHA-256 sums: `train/eval/wholerec/pro-files.json`; fetched by a private Kaggle kernel (Commons refused this container), sizes checked
against Commons. There are no word timings, so `train/eval/wholerec/score_tf.py` scores what was shown at any time:
words tracked (share of recited words ever shown), wrong jumps (moves into an ayah neither recited nor next to one;
a formula and a basmala are not counted) and first lock.

clean-r3 with the app's settings (`QV_X_PAGE_PRIOR=0.9 QV_X_YOUNG=2`), phone set: page 96.9% words, 0.25 wrong jumps
per min; cold 94.8%, 0.82 per min; counting Locked only, cold 93.9%, 0.28 per min. Run 4 (from scratch on the first
audit's labels): page 93.1%, cold 91.1%: worse, so it is not used.

Same settings, pro set (41 recordings, 219.5 min): page 94.7% words, 0.05 wrong jumps per min; cold 93.6%, 0.57 per
min; counting Locked only, cold 93.4%, 0.26 per min. Median first lock 7.4 s (page), 8.6 s (cold). By reader, page
then cold: Aaqib Azeez (15 recordings) 95.6%/0.03 and 94.9%/0.49; Anasskoko (26 short surahs) 88.4%/0.25 and
84.7%/1.27. Weak spots: the live recording of 12:1-22, which has room echo, only 12% of words tracked (the model stays
in Searching most of the time); and on short surahs the first seconds go before a lock, so fewer words are tracked.

## Fifth run: clean-r5 (12 Dec 2026)

clean-r3 fine-tuned 12,000 steps (lr 1e-4, chunk:8:8) on the second label audit (qwesdme/qv-clean-train5,
`train/kaggle/launch-clean5.sh`; `--relabel` applied 26,327 relabels, 12,415 trims, 147,838 drops, none refused), all
1,004 h. Two arms: `sw` keeps run 3's switch rate (0.12), `sw25` doubles it (0.25). Held-out and verify checks passed.
Picked on dev (scenario bench ayah-correct 91.2% vs 91.1% for clean-r3 and 90.9% for `sw`; wrong-locked 6.8% vs 7.0%):
`sw25` is clean-r5, in `clean-r5/` of qwesdme/qv-clean-model.

Whole-recording held-out sets, app settings, words tracked / wrong jumps per min (Locked only in brackets):

| | clean-r3 | clean-r5 (`sw25`) | `sw` arm |
|---|---|---|---|
| Phone, page | 96.9% / 0.25 | 97.0% / 0.23 | 97.0% / 0.25 |
| Phone, cold | 94.8% / 0.82 (0.28) | 94.9% / 0.90 (0.28) | 94.9% / 0.88 (0.30) |
| Pro, page | 94.7% / 0.05 | 95.2% / 0.04 | 95.0% / 0.05 |
| Pro, cold | 93.6% / 0.57 (0.26) | 94.1% / 0.42 (0.18) | 93.9% / 0.42 (0.20) |
| Pro, Anasskoko (26 short surahs), page | 88.4% | 90.7% | 89.6% |

A small step: better on pro, the same on phone apart from slightly more cold wrong jumps (0.90 vs 0.82 per min).
The live, echoey recording of 12:1-22 is still poor (16% of words). Scores: `train/eval/results/heldout2-*-clean-r5.txt`.

The app ships clean-r3 rounded to 8 bits (weight-only int8, one scale per output column; recipe in
`crates/qv-model/examples/q8sim.rs`, whose int8 values and scales match the app's file byte for byte). Scored the
same way: phone page 97.0% / 0.25, cold 94.8% / 0.80; pro page 94.7% / 0.05, cold 93.6% / 0.37. No loss from 8 bits;
the lower pro cold wrong-jump rate (0.37 vs 0.57) is a few jumps on long recordings moving either way, not a gain to
count on. Scores: `train/eval/results/heldout2-*-clean-r3-q8.txt`.
