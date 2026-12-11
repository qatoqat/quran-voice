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
