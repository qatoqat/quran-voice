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
