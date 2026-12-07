# Datasets: what the others train on, and what fits us (28 Nov 2026)

Research only: model cards, dataset cards, licence files, the HF API and datasets-server metadata were read; nothing
was downloaded, no gate was accepted, nothing about the user or the project was sent anywhere. Quran Lab's model was
not run. S = the session scratchpad, W = `S/surahcur` (survey/, licence/, verify/ hold the fetched card text and
the local checks). The curriculum that uses this is [curriculum.md](curriculum.md).

## 1. What the others train on

| Model | Training data (as published) | Notes for us |
|---|---|---|
| Quran Lab TajweedFormer V4 (65M streaming zipformer2, 20 ms, 38-token "tj3", NPL-1.3) | not documented in sdk.quranlab.ai/docs or the card | its units are close to our 35; evaluation: 157 dev speakers, 1,780 studio clips of 16 unseen readers, L2-KSU learners |
| Quran Lab zipformer_p-arabic-v3 (65.5M, 251 quran-transcript symbols, NPL-1.3, gated) | ~5,400 effective h/epoch x 10: 36 EveryAyah readers, 1,161 readers **segmented from public archives**, Tarteel phone audio, **concatenated multi-ayah windows**, same-ayah repeats, broad Arabic, **speed/tempo** aug; Hafs murattal, correct recitation only | all three bold items are forbidden to us (Option B, splicing, time-stretch). Card admits 24 leaked benchmark clips |
| Quran Lab mfa-quran-hafs (MFA 3.4 aligner, Apache-2.0) | ~110 h: QUL ayah clips + 40 h mujawwad cut from a 59 kh crawl (not released) | a Quran Lab model: running it is the user's call; avoid its rule_index |
| tilawa spliced-clean@1 (Zipformer2 CTC, 42+blank, 40 ms, CC BY 4.0) | code at HEAD: **tarteel-ai/tlog** clean bucket relabelled by the teacher (top-5 KD + "spliced" targets), RIR p 0.2, noise p 0.5 SNR 5-25, no speed perturbation, no band limit, no curriculum, no per-speaker sampling. Card lists more (QUA, zaib, everyayah, muaalem-v3, qdat) | its amateur stability most likely comes from tlog phone audio + real RIR/noise. Not a KD teacher for us (user) |
| obadx/muaalem-model-v3_2 (tilawa's teacher; w2v-bert 0.6B multi-level CTC, MIT) | obadx/muaalem-annotated-v3: 848 h, 22 expert Hafs readers, 27 moshafs | heard Ibrahim Al-Akhdar: tilawa's 1.15% on Ibrahim (per-pro.md) is teacher-seen |
| Muno459/fastconformer-quran (114.6M, NPL-1.1 NC) | everyayah 22.6k, tlog 6.9k + 20.6k half weight, muaalem-v3 ~12k | Quran Lab family: ignore |
| deepdml whisper-*-quran-mix-norm (Apache-2.0) | everyayah, tarteel-ai/EA-UD, tlog-clean-sf16k | same sources as ours |
| mohammed/fastconformer-quran-ar (CC BY 4.0) | everyayah only | |
| MaddoggProduction whisper-l-v3-turbo lora | everyayah, MohamedRashad/Quran-Recitations, ahishamm/QURANICWhisperDataset | |

Nobody publishes a curriculum. Everyone trains on EveryAyah; the differences are tlog (amateur phone audio), long-form
cuts (Quran Lab, muaalem, QUA) and augmentation. Benchmarks that matter hold out readers, not clips.

## 2. What we use now (Round-2 c0 list, 568.6 h after filters)

| Source | In use | Unused | Bandwidth |
|---|---|---|---|
| tarteel-ai/everyayah (HF) | ~49 of 132 train shards | ~83 train shards + validation/test (~47k rows, same readers) | 5.9 kHz |
| deepdml/tlog-clean-sf16k | 30 of 79 shards (bench shards 21/41/50/61/68/72 excluded) | ~43 shards (~13 h each, ~560 h) | 16 kHz, not measured |
| zaibihassan `Verses/` | 32 readers x 200 ayahs | ~96 folders, full mushaf each | to 8 kHz in 28 of 32 (16 kHz copies) |
| everyayah.com direct | 13 folders x 300-700 ayahs | ~60 Hafs folders | > 7.8 kHz |
| RetaSy | local only | | phone |

Duplicates already inside it: feats-site (everyayah.com) and HF everyayah share 583 reader x ayah pairs, the same
recordings at two bandwidths (husary 150, mustafa_ismail 145, parhizgar 77, ...); feats-c/pro shares 160 more. Name
aliases (minshawi / menshawi / Minshawy_Murattal) never merge, so "68 studio readers" is an overcount. HF "husary"
holds at least two Husary recordings (262 repeated surah:ayah pairs). Pro hours by pace bucket, slow to fast:
37 / 52 / 169 / 28 h; tlog 281 h, 63% fast (pace design, S/pace/design.md).

## 3. Candidate datasets

Contamination = our bench / held-out readers inside it (Ibrahim, Nabil, Ayman, Jibreel, Khaalid, Abdal, the test2,
test3 and fresh long-form readers, dev2's readers).

| Dataset | Size | Readers | Styles / pace | Amateurs / mistakes | Bandwidth | Licence, gate | Kaggle-fetchable | Contamination | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **zaibihassan/Quranic-Recitation-Data** | 800.5k files, 175 GB Opus 48 kbps; hours not stated | 128 folders, ~65 new after drops (below) | mostly murattal; mujawwad 3 (Abdul Basit, Dulaimi, Husary); muallim 2 (Husary, Ayman Suwaid) | none; Kids/Children folders mix teacher + children | 8 kHz in 28 of 32 measured; Hamed_Shaker_Najad 6.2 kHz; 48 kHz container is no proof of source band | Apache-2.0, ungated; source (mualim.app CDN) unnamed | yes (in use) | **all 20 bench readers**, several under spellings our filter misses | usable with attribution, after the 4 gates in 4 |
| tarteel-ai/everyayah | 234,732 rows (187,785 train in 132 shards + 23,474 + 23,473) | ~36 | murattal, a few mujawwad | none | 5.9 kHz | CC BY 4.0; recordings "not documented" | yes | Qahtaanee, Jibreel (filtered by `x6::matches`) | usable with attribution (status quo) |
| everyayah.com | ~80 folders, MP3 16-192 kbps | ~60 Hafs | 5 mujawwad, Husary Muallim (slow teaching), 3 Warsh (drop), 7 translation (drop) | none | > 7.8 kHz; 192k to 14 kHz | no site licence; timings "(C) VerseByVerseQuran.com" | yes (in use) | Ayman_Sowaid_64, Ibrahim_Akhdar_32, Khaalid_192, Jibreel_64/128, Nabil_Rifa3i_48 | usable with attribution, non-commercial, legally unclear |
| maqra-project/* mirrors | ~80 repos x 6,236 MP3 | 1 each | = everyayah.com (MD5-identical) | none | = everyayah.com | mirror notice: credit, non-commercial, do not alter | yes, faster than the site | same as everyayah.com | usable with attribution, NC; a transport, not new data |
| deepdml/tlog-clean-sf16k | 392,927 clips, 55 GB FLAC, ~1.0 kh (13 h/shard measured) | app users, no speaker id | mostly fast | real amateurs, phone, men/women/children unlabelled; filename labels, unvalidated ("clean" = valid filename) | 16 kHz | none stated, inherits CC BY 4.0 | yes (in use) | bench shards; bench clips by recording id | usable with attribution |
| tarteel-ai/tlog | 336 GB, clean + unclean | same | same | same + unclean | native | CC BY 4.0, auto gate (shares HF username/email only) | needs the user's token and acceptance | same clips, other packing: filter by recording id | usable with attribution; only if deepdml runs out |
| obadx/muaalem-annotated-v3 | 286.6k segments, 848 h, 97 GB | 22 expert, 27 moshafs | 21 murattal, 3 above-murattal, 2 mujawwad, 1 **hadr** (Yasser Salama) | none | 16 kHz, source quality varies | MIT tag; no rights statement for the islamway/mp3quran/zekr audio | yes | Ibrahim Al-Akhdar, **Ayman Swaid (very likely the bench recording itself)**, Ahmed Al-Rozayky (= test3 Al_Ruzaiqi?) | policy: **cut at waqf from long-form** (Option B class, user's ruling); 13 of 27 moshafs have munfasil 2 (Tayyibah, not our Shatibi/Jazari target) |
| obadx/qdat | 1,505 clips | 160 learners x 1 verse x 9-10 | one verse | binary tajweed labels; 10 conflicting duplicates | 16 kHz | MIT | yes | none | eval-ish only, with attribution |
| obadx/qdat_bench | 159 clips | ~12-16 speakers (s0..s11 ids), ages 14-63 shown | | real phoneme/tajweed errors | 16 kHz | Apache-2.0 | yes | speaker overlap with qdat | eval only, with attribution |
| QUD quran-alignment-benchmark v1 | 16 long files, 357 min, word timing | 16 | murattal, mujawwad, hadr, muallim | noisy flag | mixed | CC BY 4.0 annotations; "audio not covered" | yes | not checked | eval only, audio rights unclear |
| RetaSy/quranic_audio_dataset | 6,828 clips | 1,287 non-Arab learners | 26 surahs | 6-class correctness | phone | none (default all rights reserved) | yes | our learner test speakers | unclear; keep local use as is |
| Buraaq/quran-md-ayahs | 187k rows, ~450 h | 30 | everyayah.com folders incl. Teacher | none | = everyayah.com | no data licence (CC0 is the paper's) | yes | Ayman, Ibrahim, Jibreel | unclear; duplicate of feats-site |
| MohamedRashad/Quran-Recitations | 124.7k clips | 17 | murattal, mujawwad | none | everyayah-like | none; alquran.cloud says reciters keep copyright | yes | not listed | unclear |
| QUA (QUD quranic-universal-ayahs) + mabsoutwassim mirror | 240 recitations, "6,500 h+" | ~200 | all styles, 4 riwayat | kids sets | mixed | qua-dataset-1.0: any model trained, evaluated or **filtered against** it is a Derivative under it; no redistribution "raw or converted"; mirror is in breach | gated | Ayman, Baleela, Dukhin, Akhdar, Qahtani, Rifai, Yamani, Qarafi, Diban | **not usable** |
| Quran Lab datasets (tajweed-phonetics, tajweed-benchmark, quranic-asr-benchmark, QuranTTS, sawt-v6) | | | | | QuranTTS 48 kHz | NPL-1.2/1.3 (training or **evaluating** makes our model an NPL derivative), NC, generated | | | **not usable** |
| rabah2026/Quran-Ayah-Corpus, FaresElmenshawi/quran-recitations-asr, FaisaI/tadabur, IqraEval | | | | Iqra_TTS = synthetic mistakes | | CC BY-NC(-SA) | | rabah: 5 bench readers | **not usable** |
| quranicaudio.com, mp3quran.net, QUL | long-form / per-ayah | 133-270 | all | | mixed | quranicaudio: personal, non-commercial; mp3quran: no terms page; QUL: no licence, QF-adjacent | URL | many | not usable for training without permission |
| obadx/recitation-segmentation-augmented | 64.6k clips | Husary | speed 0.8-1.5 on ~40% | | | MIT | | | **not usable** (time-stretch baked in) |

Noise and RIR banks (tilawa's): obadx/freesound-commercial-50k-noise-only (filter rows to commercial_use=Yes and
CC0/CC-BY classes; CC-BY needs per-clip credit), EaseZh/rirs_noises (Apache-2.0, OpenSLR-28). Labels:
obadx/quran-transcript code is MIT, its Tanzil text is CC BY 3.0 "changing it is not allowed".

## 4. Corrections the verifiers made (apply before any new source)

- **Riwayah is not "Hafs except 2".** zaib labels riwayah on 2 of 128 folders. mp3quran lists Okasha Kameny only for
  al-Bazzi / al-Duri 'an al-Kisa'i and Ahmed Diban for 13 riwayat. `qv check` (runs/v5) on our test2 audio heard
  56:19 as "yunzafun" for Kameny and Diban (Hafs: yunzifun) and 55:22 as "yukhraju" for Kameny. **Kameny's and
  probably Diban's test2 recordings are scored against Hafs truth and are likely not Hafs: the user should listen.**
  Abdul_Rashid_Sufi (trained on) aligns at -1.29/frame against -0.11 to -0.52 for peers: unverified riwayah.
- **zaib verse cuts are silence cuts with errors:** ~4% (63 of ~1,660) fall below 0.5x or above 2x the tempo-normalised
  median duration; Islam_Othman 2:110 (5.2 s) and 2:194 confirmed mis-cut. Too-short clips mostly fail CTC
  feasibility; clips that bleed into the next ayah (> 2x) pass every filter we have.
- **zaib duplicates and mixed voices:** Abdul / Abdur-Rashid Sufi, Naser Al Katamy / Nasser Al Qatami; "Immas of Al
  Masjed Al Haram" (several imams) and the Kids/Children folders break the no-mixing rule. ~35 zaib readers are
  already in everyayah under other keys. New readers ≈ 128 - 20 bench - 2 non-Hafs - 3 mixed - 2 duplicate - ~35 seen
  ≈ **65**, before the riwayah screen.
- **The held-out filter has gaps.** `x6::HELD_TOKENS` covers 5 readers (Kalbani, Baleela, Abkar, Akhdar, Rifai);
  `x6::matches` normalises and substring-matches at ≥ 8 chars, which catches HF everyayah's jibreel/qahtaanee (18.5 h
  dropped). It misses: "Khalid al-Qahtani", "Ayman Suwaid (Muallim)", "Ayman Rushdi Swaid", "Ahmed Al-Rozayky",
  muhammad-jibril, khalid_al_qahtani, ayman_swed, wadie_al_yamani, haitham_al_dukhain, ahmed_deban, and every Arabic
  spelling. **Fixed 29 Nov** in qv-gpu (`qv-data/src/held.rs`: all 20 readers in HELD_OUT and the token check, these
  spellings, Arabic folding; round2.md appendix, v2). Muhammad Al Luhaidan (maybe test3's Ellhidan) is held out
  too since the review (0.72 h); a spelling only the name tokens know is now dropped as well, not only flagged.
- tlog is ~1.0 kh, not 0.5-0.9 kh; muaalem-v3 has 27 moshafs, not 29; qdat_bench is 159 clips of ~12-16 speakers, not
  159 readers, and no under-12s are visible; quranic-asr-benchmark's gate is auto; Buraaq has no data licence; rabah
  is NC despite its apache tag.

## 5. Fits us (ranked)

| # | Source | Fills | Needs before use |
|---|---|---|---|
| 1 | **zaib `Verses/`, ~65 new readers** | more readers (the S2-S4 stages have 51-57 studio readers, top-10 = 69-80% of studio hours); per-ayah, so surah stages are exact; 8 kHz; some mujawwad/muallim | user's download approval (Kaggle-side fetch); HELD_TOKENS for all 20 readers incl. zaib/QUA/mp3quran/muaalem/Arabic spellings; drop mixed, duplicate, non-Hafs folders; riwayah screen (align farsh-difference ayahs with A1, drop readers flagged on ≥ 2 words); duration-ratio gate (0.5x-2x) for mis-cuts; mark ~35 as known voices for reader-coherent splits; Apache NOTICE in MODELS.md |
| 2 | **everyayah.com direct (unused Hafs folders)** | full band (> 7.8 kHz) original per-ayah recordings; slow: 5 mujawwad + Husary Muallim; can replace the 5.9 kHz HF copies of the same recordings | user's approval; NC/attribution (reciter + everyayah.com link); exclude the 5 bench folders, Warsh and translation folders; dedupe against HF everyayah (583 pairs today) |
| 3 | **tlog-clean-sf16k, ~43 unused shards (~560 h)** | amateurs, phone channel, fast pace (tilawa's main source) | user's approval; recording-id filter against the bench shards; CC BY credit to Tarteel; the tlog pace filter as in c0; no speaker id, so reader-coherent batching treats it as one pool |
| 4 | obadx/muaalem-annotated-v3 (selected moshafs) | the only pro **hadr** (Yasser Salama, a voice we have), above-murattal, mujawwad, teaching | user's ruling on long-form waqf cuts (Option B class) and partial-ayah segments; drop Akhdar, Ayman Swaid, Rozayky; keep only munfasil-4 moshafs; 97 GB download approval; MIT credit |
| 5 | HF everyayah unused shards + val/test | hours of readers we have, 5.9 kHz | approval only; low value |
| 6 | qdat_bench, QUD alignment benchmark | evaluation of amateur tajweed errors / long-form styles (hadr, muallim) | approval; eval only; never train on qdat if qdat_bench is scored |

Thin cells and where they can come from: **fast hadr** (pro: only muaalem's Yasser Salama and QUD's eval files;
amateur: tlog), **slow mujawwad / teaching** (everyayah.com, zaib, muaalem), **full-band audio** (everyayah.com
direct, zaib to 8 kHz; nothing permissive above 8 kHz except QuranTTS, which is NC), **amateurs** (tlog; qdat/RetaSy
for eval), **more readers** (zaib). No permissive child-voice source exists that keeps one voice per item.

Every new source enters as its own arm against the control (one feature per model), at S5 of the curriculum or on
c0, never mid-stage. Nothing above has been downloaded.
