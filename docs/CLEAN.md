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
| phone: tlog shard 21 (never trained on) | 1,000 clips (PER); 300 (tracking), 48 min | 55.02% | 34.7% / 43.3% | 44.0% [38.5-49.7], n=300 | 8.64 / 4.60 | 2.04 s |

Phone labels are the ayah the user meant to read, not a transcript, so part of the phone error is label noise. Phone recordings are the weak spot. Scores: `train/eval/results/`.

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
| Phone wrong jumps per min, cold / page | 8.64 / 4.60 | 8.91 / 5.00 |
| Scenario bench (2 readers, visible page), ayah-correct | 89.6% | 88.8% |

Paired by passage, clean-c8b tracks fewer words in 19 of 30 pro passages and more in none (−37 words of 1,730). The lower PER does not carry over to tracking, so **clean-c8 stays the app model**. Phone-mic quality is still weak for both.
