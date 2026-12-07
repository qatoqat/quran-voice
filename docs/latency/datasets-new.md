# New datasets: fetched, gated, kept (29-30 Nov 2026)

The user approved all six downloads on 29 Nov ("6 all, if space not enough, do by batch, clean up space to make space").
Each source was downloaded in batches, checked against its published sizes and sha256, gated, scored with A1 and then
deleted. Only compact outputs and three small benchmarks are kept. Nothing in crates/, the recipes or Kaggle was
changed, and nothing was pushed. The only uploads proposed are ID-only gate lists, which the user approved.

Paths: S = the session scratchpad, ND = `S/newdata` (scripts in `ND/bin`, regenerable intermediates in
`ND/{ea,zb,tl,mu,qud,qdat,juh}`), D = `data/new` (one directory per source: manifest.tsv, gate.tsv, readers.tsv,
summary.json). A1 = `runs/kaggle-g/runs/g-b/avg`. Every source report was re-derived by a verifier. Their
corrections are applied (§9). The machine had two kernel panics, around 08:10 and 16:31 on 29 Nov; every stage
resumed from its state files.

## Answer

- **Training candidates after gates: 1,819 h cleared and 132 h on hold**, from 3,860 h downloaded (181 GB).
  - zaib: 1,042 h. That is 624 h from 34 new readers plus 418 h more of 24 X6 readers.
  - everyayah.com: 622 h. Of that, 85 h is slow styles; the rest is more ayahs of voices we already have.
  - muaalem: 155 h, of which 60 h are 2 new voices.
  - tlog: 307 h, kept for testing and benchmarks only (user).
- **New readers are the main gain.** zaib has 34 cleared new readers plus 2 on hold. muaalem has 2 more
  (moshafs 9.0 and 26.1). everyayah.com and muaalem's other moshafs are mostly copies of recordings we hold.
- **Three new eval sets.**
  - QUD v1: 5.95 h of word-timed truth.
  - qdat_bench: 159 learner clips.
  - **tlog test3**: 4,648 clips, 9.85 h, in clean-00001/00039/00074. A1 has never heard these clips, but the
    speakers overlap (§7).
- **Held for the user (132 h):**
  - 2 zaib readers, 3 everyayah.com folders and muaalem 2.0, held by the riwayah or second-voice screen.
  - The muaalem and everyayah.com copies whose only other usable copy is in one of those held folders.
- **The riwayah screen is weak.** Against the screen's positive controls, it flags Sufi on 6/9 diagnostic ayahs,
  zaib Warsh on 1/9 and Noreen (al-Duri) on 0/9. At the 2-flag threshold it catches only a Sufi-like gap.
- **Three blockers outside this task:**
  - **Juhaynee:** it needs an anti-phase downmix in qv-audio.
  - **zaib licence:** the README says Apache-2.0, but DATA_LICENSE.md says non-commercial and names quran.com as a
    source.
  - **Noreen:** X6 trains on zaib Noreen, who reads al-Duri, not Hafs.

## 1. Hours per source

The table counts hours from each manifest's `gate` column. **cleared** means gate = keep: usable now. **held** means
gate = hold: waiting on the user. GB is what was downloaded.

| source | GB | files / rows | h down | h cleared | h held | h dropped | use |
|---|---|---|---|---|---|---|---|
| zaib-new (61 folders) | 36.2 | 380,396 | 1,595.1 | **1,042.3** | 39.8 | 513.0 | train candidate |
| everyayah-site (43 folders) | 69.2 | 267,116 | 1,312.4 | **622.1** | 55.5 | 634.8 | train candidate |
| muaalem-hafs (12 moshafs) | 45.2 | 128,854 segments | 394.6 | **154.9** | 36.5 | 203.2 | train candidate (waqf cuts) |
| tlog-new (43 shards) | 29.5 | 212,927 | 549.2 | 307.0 | - | 242.2 | test / benchmark only |
| Juhaynee refetch | 0.12 | 683 | 2.15 | 2.14 | - | 0.01 | train after the downmix fix |
| QUD v1 | 0.42 | 16 recordings, 2,140 ayah instances | 5.95 | 5.27 (A1-unseen use) | - | 0.09 (`a1_seen`) | eval only |
| qdat_bench | 0.09 | 159 | 0.41 | 0.40 | - | 0.003 (exact duplicate) | eval only |
| **total** | **180.7** | | **3,860** | | | | |

Wall time: 29 Nov 01:57 to 30 Nov 17:30. That includes the two panics and many hours queued on heavy.lock behind
other sessions' jobs.

Download sizes against the plan:
- zaib is 36 GB, not the ~89 GB in datasets-quality.md §4: `Verses/` takes about 0.6 GB per reader.
- tlog is 29.5 GB, as planned.
- everyayah.com is 69 GB, within the 69 GB worst case.

Nothing needed a login; the gated tarteel-ai/tlog was not needed.
- **cdn.mualim.app throttled us.** From 29 Nov 18:00 it answered 429 to every request, so zaib switched to HF
  resolve.
- **sha256 failures:** 3 everyayah.com files failed sha256 after a refetch: Minshawy_Mujawwad_192kbps/057024 and
  MaherAlMuaiqly128kbps/021070-021071. They were dropped as `sha`.
- **Empty zaib files:** the 53 bad zaib files are 0 bytes in the HF listing itself (Tahoun, surah 42). This is not a
  sha256 failure.

## 2. Gates

Every clip goes through cheap checks; every clip of 0.5-40 s was scored with A1 (dqpost / `qv prep-dir`). No source
used a sample. A clip is dropped when any gate fires. The thresholds and reason codes are in each manifest header.

| gate | rule | zaib / everyayah / muaalem / Juhaynee | tlog (amateurs) |
|---|---|---|---|
| integrity | bytes and sha256 against the listing (zaib: sha256 where HF lists it, else bytes) | drop `sha` / `undecodable` | same |
| length | over 40 s is outside qv prep's cap, so it is not scored | drop `long` (zaib 252.6 h, everyayah.com 327.5 h) | drop `long` |
| level | mean level | drop `quiet` below -40 dB | below -65 dB (phone clips at -40 to -60 dB score like louder ones) |
| clipping | more than 0.1% of samples at full scale | drop `clip` | same |
| band | band top below min(4 kHz, 0.6x the folder median) | drop `band`; under 7.8 kHz is a warning | same |
| A1 | CTC infeasible; PER > 50; another ayah aligns at 0.25/unit or better; repeat (insertions ≥ 0.3x units and PER minus free-edge PER ≥ 20) | drop `infeasible` / `unheard` / `other_ayah` / `repeat` | `unheard` only at PER ≥ 90 (`garbage`); 50-90 is a warning |
| duration | speech/expected outside 0.5-2x, and PER > 30 or infeasible (zaib also `runon`) | drop `dur` | X6's pace filter instead (0.10-0.35 s/unit): `pace`, 145 h |
| copies | exact PCM hash; near copy = frames within 5% and level-track corr ≥ 0.85 at the best lag, against X6, local HF, the other new sources and earlier folders | `in_x6`, `dup_hf`, `dup_ea`, `dup_src`, `mislabel_pcm` | near-exact against X6/bench (`in_x6`, `in_bench`), `dup_new`, `mislabel_pcm` |
| QUD overlap | surahs that are the same recording as a QUD recording | drop `qud_bench` | - |
| reader | per-reader verdict (riwayah, second voice, fewer than 600 clips) | listen → gate `hold`; drop → `reader` | - |
| names | bench/held-out readers (qv-gpu held.rs HELD_OUT 54 + HELD 20 by tokens, test2/test3/fresh/dev2), non-Hafs, mixed voices, Kids, translations, lower-bitrate copies | applied before download | bench shards 21/41/50/61/68/72 excluded |

Duplicates of our corpus are dropped clip by clip, not by reader, because these folders hold the rest of the
mushaf of voices we train on. The keeps in 26 everyayah.com folders are only the ayahs missing from the 49 local HF
shards. **Re-dedupe before any arm adds more HF shards.**

## 3. Per source

### zaib-new

zaibihassan `Verses/`: 61 folders after the name gates. That is 36 new readers and 25 X6 readers' full mushaf.
Muhammad Al Luhaidan was held out by the held.rs re-gate.

- **Reader verdicts:** 58 keep, 2 listen (Haitham Al Jadaani, Osama Abu Zaid), 1 drop (Peshawa: 21.6 h clipped,
  fewer than 600 clips pass).
- **Drop hours by primary reason:**

  | reason | h |
  |---|---|
  | long | 252.6 |
  | clip | 150.5 |
  | unheard | 81.7 |
  | in_x6 | 14.1 |
  | repeat | 7.4 |
  | dur | 5.0 |

- **The clip gate is probably too strict.** It counts \|x\| ≥ 0.999 on the float decode of lossy Opus, where
  peaks reach 1.57, so part of it is codec overshoot. Clip-only drops total 124.8 h.
  - A 1% threshold would bring back 88.2 h: 68.9 h from keep readers, 18.8 h from listen readers, 0.5 h from
    Peshawa.
  - X6 already trains on all 195 of Peshawa's clips that fail this gate.
  - Changing the threshold needs only a re-run of `zb_final.py`, not a re-download.
- **Weak readers that are kept:**
  - High A1 PER on kept clips: Asim Al Luhaidan 32.6, Khayat 31.0, Zawawi 27.9, AbdulBari 23.6.
  - Antar Said Muslim keeps only 2.7 h, after 20.4 h of clipping drops.
- **No reader is a copy** of an HF, everyayah.com or other zaib reader: the highest near-copy share is 3/60.

| reader | type | h down | h cleared | h held | top drops (h) | A1 PER kept | verdict |
|---|---|---|---|---|---|---|---|
| Abdullah_Hamad_Abu_Sharida | new | 26.4 | 23.0 | 0.0 | long 3.3 | 5.43 | keep |
| Abdulrahman_al_Shahat | new | 21.6 | 18.4 | 0.0 | long 1.7, unheard 1.2 | 9.26 | keep |
| Abdur_Razaq_bin_Abtan_al_Dulaimi (mujawwad) | new | 44.4 | 21.1 | 0.0 | long 20.4, unheard 2.6 | 8.21 | keep |
| Ahmed_Abdel_Razeq_Nasr | new | 30.6 | 21.1 | 0.0 | long 5.9, unheard 3.1 | 11.79 | keep |
| Ahmed_Abdelhamid_Tahoun | new | 31.5 | 23.8 | 0.0 | long 7.1 | 10.71 | keep |
| Ahmed_Al_Maasrawi | new | 26.2 | 20.8 | 0.0 | long 3.8, unheard 0.9 | 7.6 | keep |
| Ahmed_Al_Shafi_i | new | 26.5 | 18.4 | 0.0 | long 3.7, clip 2.7 | 11.27 | keep |
| Ahmed_El_Batal | new | 29.5 | 19.2 | 0.0 | long 6.1, clip 2.4 | 14.53 | keep |
| Ahmed_Tamim_Al_Maraghi | new | 27.0 | 20.0 | 0.0 | long 5.2, unheard 1.4 | 9.14 | keep |
| Ahmed_bin_Talib_Hamid | new | 23.2 | 17.7 | 0.0 | long 2.2, clip 1.8 | 11.15 | keep |
| Al_Shahat_Muhammad_Anwar | new | 29.4 | 21.3 | 0.0 | long 6.2, unheard 1.1 | 6.52 | keep |
| Alijon_Qari | new | 29.3 | 12.2 | 0.0 | clip 10.0, long 5.8 | 9.26 | keep |
| Alzain_Mohammad_Ahmad | new | 22.9 | 18.5 | 0.0 | long 2.1, unheard 1.5 | 10.74 | keep |
| Amer_Al_Kazemi | new | 26.7 | 20.9 | 0.0 | long 4.4, unheard 1.2 | 11.12 | keep |
| Antar_Said_Muslim | new | 29.9 | 2.7 | 0.0 | clip 20.4, long 6.7 | 13.38 | keep |
| Asim_Abdul_Aleem | new | 23.5 | 19.9 | 0.0 | long 2.5, unheard 1.0 | 11.19 | keep |
| Asim_Al_Luhaidan | new | 22.1 | 7.4 | 0.0 | clip 11.5, long 2.3 | 32.56 | keep |
| Elias_Hagari | new | 30.5 | 20.8 | 0.0 | long 6.2, clip 2.7 | 9.07 | keep |
| Faisal_Alhajri | new | 30.1 | 20.5 | 0.0 | long 6.0, unheard 1.9 | 13.44 | keep |
| Farman_Shawani | new | 28.3 | 21.4 | 0.0 | long 5.1, unheard 1.6 | 9.33 | keep |
| Hade_Toure | new | 33.2 | 21.5 | 0.0 | long 9.2, unheard 2.3 | 16.79 | keep |
| Haitham_Al_Jadaani | new | 25.1 | 0.0 | 16.5 | clip 3.8, long 3.0 | 11.85 | listen |
| Hassan_Al_Wajdi | new | 21.5 | 16.2 | 0.0 | clip 2.9, long 1.7 | 14.02 | keep |
| Imad_Zuhair_Hafez | new | 27.2 | 21.4 | 0.0 | long 4.3, unheard 1.3 | 7.39 | keep |
| Mohamed_Salem_Ould_Zine | new | 21.9 | 17.9 | 0.0 | unheard 1.9, long 1.8 | 15.73 | keep |
| Mohammad_Ismaeel_Al_Muqaddim | new | 21.5 | 18.6 | 0.0 | long 1.5, unheard 1.1 | 13.5 | keep |
| Muhammad_Al_Ghazali | new | 31.0 | 16.0 | 0.0 | clip 8.2, long 6.1 | 9.81 | keep |
| Muhammad_Hassan | new | 24.3 | 15.3 | 0.0 | clip 5.1, long 2.9 | 19.2 | keep |
| Muhammad_Sulaiman_Patel | new | 18.5 | 16.9 | 0.0 | long 0.9, unheard 0.5 | 9.44 | keep |
| Mustafa_al_Azawi | new | 24.7 | 20.4 | 0.0 | long 3.1, unheard 1.1 | 8.59 | keep |
| Osama_Muhammad_Abu_Zaid | new | 34.7 | 0.0 | 23.4 | long 9.0, unheard 1.1 | 8.56 | listen |
| Qari_Bilal_Muaz | new | 26.0 | 22.4 | 0.0 | long 2.8, unheard 0.8 | 14.32 | keep |
| Qari_Khushi_Muhammad_Al_Azhari | new | 15.8 | 8.0 | 0.0 | clip 7.3 | 14.25 | keep |
| Sadaqat_Ali | new | 28.7 | 24.2 | 0.0 | long 4.3 | 7.76 | keep |
| Shaya_Al_Tamimi | new | 30.5 | 22.1 | 0.0 | long 5.8, unheard 1.5 | 16.58 | keep |
| Tawfeeq_bin_Saeed_As_Sawaaigh | new | 25.2 | 13.9 | 0.0 | clip 8.1, long 2.9 | 11.5 | keep |
| AbdulAzeez_al_Ahmad | x6 | 20.6 | 15.8 | 0.0 | unheard 2.5, long 1.4 | 17.57 | keep |
| AbdulBari_ath_Thubaity | x6 | 19.4 | 17.1 | 0.0 | long 1.0, unheard 0.7 | 23.62 | keep |
| AbdulKareem_Al_Hazmi | x6 | 22.7 | 19.1 | 0.0 | long 2.1, in_x6 0.7 | 8.88 | keep |
| AbdulWadud_Haneef | x6 | 17.7 | 14.7 | 0.0 | unheard 1.3, long 1.0 | 13.94 | keep |
| Abdul_Munim_Abdul_Mubdi | x6 | 29.0 | 18.6 | 0.0 | long 5.4, unheard 4.0 | 19.46 | keep |
| Abdulaziz_bin_Saleh_al_Zahrani | x6 | 31.4 | 20.8 | 0.0 | long 6.8, unheard 2.5 | 12.41 | keep |
| Abdullah_Al_Buaijan | x6 | 21.2 | 14.6 | 0.0 | clip 3.1, long 1.7 | 14.73 | keep |
| Abdullah_Al_Musa | x6 | 25.3 | 13.5 | 0.0 | clip 6.6, long 3.1 | 18.28 | keep |
| Abdullah_Khayat | x6 | 18.0 | 13.4 | 0.0 | unheard 2.7, long 0.9 | 30.96 | keep |
| Abdulrahman_Al_Zawawi | x6 | 30.3 | 17.7 | 0.0 | long 6.2, dur 3.0 | 27.91 | keep |
| Ahmad_Alnufais | x6 | 30.2 | 21.4 | 0.0 | long 5.5, clip 1.5 | 11.73 | keep |
| Alaa_Aql | x6 | 26.8 | 20.4 | 0.0 | long 4.5, unheard 1.1 | 9.93 | keep |
| Badr_Al_Turki | x6 | 24.7 | 20.6 | 0.0 | long 2.7, in_x6 0.7 | 12.88 | keep |
| Fatih_Seferagic | x6 | 24.0 | 20.7 | 0.0 | long 2.4, in_x6 0.8 | 10.06 | keep |
| Hamed_Shaker_Najad | x6 | 28.8 | 21.9 | 0.0 | long 5.4, in_x6 0.7 | 12.73 | keep |
| Islam_Othman | x6 | 23.8 | 19.9 | 0.0 | long 2.5, unheard 0.6 | 10.93 | keep |
| Khalid_Al_Jalil | x6 | 22.4 | 16.5 | 0.0 | unheard 3.0, long 2.2 | 20.22 | keep |
| Mansour_Al_Salmi | x6 | 28.9 | 20.4 | 0.0 | long 4.6, unheard 2.9 | 11.41 | keep |
| Mohammed_Alfaqih | x6 | 21.3 | 14.8 | 0.0 | clip 4.4, long 1.5 | 7.22 | keep |
| Osama_Al_Safi | x6 | 25.2 | 18.9 | 0.0 | long 3.6, unheard 1.2 | 7.09 | keep |
| Peshawa_Qadir_al_Kurdi | x6 | 24.1 | 0.0 | 0.0 | clip 21.6, long 2.5 | 0.0 | drop |
| Raad_Mohammad_Al_Kurdi | x6 | 32.9 | 15.5 | 0.0 | clip 7.9, long 7.6 | 13.77 | keep |
| Rayyan_Al_Muhaisani | x6 | 20.3 | 14.8 | 0.0 | unheard 2.4, long 1.5 | 18.01 | keep |
| Salman_Obaid_Al_Mutairi | x6 | 29.9 | 17.8 | 0.0 | unheard 5.7, long 5.6 | 7.57 | keep |
| Youssef_Al_Aidarous | x6 | 26.7 | 9.2 | 0.0 | clip 10.8, long 4.4 | 19.23 | keep |

### everyayah-site (everyayah.com direct)

43 folders: 4 slow-style folders (3 mujawwad plus Husary Muallim), 12 X6 site folders (their other ayahs) and 27
full-band copies of HF readers. everyayah.com has **no reader we lack**. Verdicts: 40 keep, 3 listen (Alafasy,
Ajamy ketaballah, Akram AlAlaqimy).

- **Cleared hours:** style 85.1, site 166.5, full 370.5.
- **AbdulSamad_64kbps_QuranExplorer.Com is Abdul Basit mujawwad.** It has the same over-40 s profile and F0 as
  Abdul_Basit_Mujawwad. It is now deduped against both Abdul Basit folders and HF abdul_basit plus abdulsamad, so its
  cleared hours fell from 13.4 to 10.0 h. Abdul_Basit_Mujawwad also lost the clips it shares with HF abdulsamad
  (25.2 → 23.3 h).
- **Narrowband folders (warning only):** Menshawi_32kbps 3.4 kHz, Ajamy ketaballah 5.7, Parhizgar 5.9, Ajamy
  QuranExplorer 6.1. Prep low-passes at 5.9 kHz anyway.
- **Minshawy_Mujawwad has A1 PER 23.4 on its kept clips.** That is A1's weakness on the style, not a defect.

| folder | type | h down | h cleared | h held | top drops (h) | A1 PER kept | verdict |
|---|---|---|---|---|---|---|---|
| Abdul_Basit_Mujawwad_128kbps | style, mujawwad | 58.9 | 23.3 | 0.0 | long 32.0, dup_hf 3.2 | 10.6 | keep |
| Husary_128kbps_Mujawwad | style, mujawwad | 61.7 | 18.9 | 0.0 | long 35.3, dup_hf 7.3 | 7.96 | keep |
| Husary_Muallim_128kbps | style, muallim | 47.7 | 20.5 | 0.0 | long 20.8, dup_hf 6.3 | 7.18 | keep |
| Minshawy_Mujawwad_192kbps | style, mujawwad | 59.8 | 22.4 | 0.0 | long 35.9, unheard 1.3 | 23.41 | keep |
| Abdul_Basit_Murattal_192kbps | site | 31.3 | 13.1 | 0.0 | dup_hf 10.0, long 6.7 | 6.68 | keep |
| Alafasy_128kbps | site | 29.7 | 0.0 | 17.6 | dup_hf 5.8, long 4.6 | 6.69 | listen |
| Ali_Jaber_64kbps | site | 25.5 | 19.9 | 0.0 | long 2.8, in_x6 2.5 | 6.73 | keep |
| Hudhaify_128kbps | site | 29.7 | 21.4 | 0.0 | long 5.3, in_x6 2.7 | 8.35 | keep |
| Husary_128kbps | site | 42.5 | 13.6 | 0.0 | long 15.2, dup_hf 12.2 | 5.32 | keep |
| Karim_Mansoori_40kbps | site | 57.7 | 23.1 | 0.0 | long 31.0, in_x6 2.8 | 10.59 | keep |
| MaherAlMuaiqly128kbps | site | 21.0 | 16.6 | 0.0 | long 1.5, in_x6 0.8 | 15.94 | keep |
| Minshawy_Murattal_128kbps | site | 28.9 | 13.1 | 0.0 | dup_hf 9.3, long 5.1 | 8.34 | keep |
| Mustafa_Ismail_48kbps | site | 7.5 | 1.4 | 0.0 | dup_hf 3.6, long 1.5 | 15.29 | keep |
| Parhizgar_48kbps | site | 25.0 | 14.6 | 0.0 | long 3.6, dup_hf 3.4 | 9.59 | keep |
| Salah_Al_Budair_128kbps | site | 21.0 | 16.9 | 0.0 | in_x6 2.2, long 1.3 | 10.73 | keep |
| Saood_ash-Shuraym_128kbps | site | 18.3 | 12.9 | 0.0 | dup_hf 3.5, in_x6 0.9 | 8.52 | keep |
| AbdulSamad_64kbps_QuranExplorer.Com | full, mujawwad | 59.7 | 10.0 | 0.0 | long 32.5, dup_hf 10.7 | 11.8 | keep |
| Abdullah_Basfar_192kbps | full | 29.9 | 17.4 | 0.0 | dup_hf 6.8, long 5.4 | 6.3 | keep |
| Abdullah_Matroud_128kbps | full | 27.9 | 16.6 | 0.0 | dup_hf 6.5, long 4.3 | 12.43 | keep |
| Abdurrahmaan_As-Sudais_192kbps | full | 21.2 | 11.6 | 0.0 | dup_hf 7.8, long 1.4 | 9.62 | keep |
| Abu_Bakr_Ash-Shaatree_128kbps | full | 26.0 | 18.1 | 0.0 | dup_hf 3.9, long 3.3 | 10.19 | keep |
| Ahmed_Neana_128kbps | full | 30.2 | 16.3 | 0.0 | dup_hf 8.0, long 5.2 | 7.44 | keep |
| Ahmed_ibn_Ali_al-Ajamy_128kbps_ketaballah.net | full | 28.3 | 0.0 | 19.5 | dup_hf 4.8, long 3.5 | 17.73 | listen |
| Ahmed_ibn_Ali_al-Ajamy_64kbps_QuranExplorer.Com | full | 26.4 | 9.0 | 0.5 | dup_hf 11.2, long 3.6 | 16.87 | keep |
| Akram_AlAlaqimy_128kbps | full | 28.1 | 0.0 | 16.9 | dup_hf 6.1, long 4.6 | 11.42 | listen |
| Ali_Hajjaj_AlSuesy_128kbps | full | 30.8 | 13.4 | 0.0 | dup_hf 11.0, long 5.8 | 6.78 | keep |
| Fares_Abbad_64kbps | full | 23.4 | 17.9 | 0.0 | dup_hf 3.5, long 1.8 | 8.35 | keep |
| Ghamadi_40kbps | full | 24.7 | 15.1 | 0.0 | dup_hf 6.6, long 2.5 | 8.61 | keep |
| Hani_Rifai_192kbps | full | 25.3 | 19.1 | 0.0 | dup_hf 3.1, long 2.7 | 15.57 | keep |
| Menshawi_32kbps | full | 26.6 | 7.1 | 0.0 | dup_src 8.6, long 4.6 | 19.51 | keep |
| Mohammad_al_Tablaway_128kbps | full | 29.7 | 17.5 | 0.0 | dup_hf 7.0, long 4.9 | 9.72 | keep |
| Muhammad_AbdulKareem_128kbps | full | 22.8 | 12.1 | 0.0 | dup_hf 8.0, long 2.0 | 15.98 | keep |
| Muhammad_Ayyoub_128kbps | full | 32.2 | 23.0 | 0.0 | long 7.1, dup_hf 1.5 | 6.68 | keep |
| Muhsin_Al_Qasim_192kbps | full | 20.7 | 16.2 | 0.0 | dup_hf 3.2, long 1.2 | 9.7 | keep |
| Nasser_Alqatami_128kbps | full | 26.8 | 15.9 | 0.0 | dup_hf 6.1, long 3.4 | 12.48 | keep |
| Sahl_Yassin_128kbps | full | 24.4 | 11.3 | 0.0 | dup_hf 9.9, long 2.6 | 11.47 | keep |
| Salaah_AbdulRahman_Bukhatir_128kbps | full | 23.6 | 15.8 | 0.0 | dup_hf 4.7, long 2.0 | 13.25 | keep |
| Yaser_Salamah_128kbps | full | 26.8 | 11.7 | 0.0 | dup_hf 11.4, long 3.5 | 8.56 | keep |
| Yasser_Ad-Dussary_128kbps | full | 25.9 | 20.1 | 0.0 | long 3.1, dup_hf 1.5 | 10.17 | keep |
| ahmed_ibn_ali_al_ajamy_128kbps | full | 25.9 | 5.1 | 1.0 | dup_src 11.4, dup_hf 5.7 | 14.18 | keep |
| aziz_alili_128kbps | full | 25.5 | 15.5 | 0.0 | dup_hf 6.9, long 2.8 | 5.71 | keep |
| khalefa_al_tunaiji_64kbps | full | 27.5 | 17.4 | 0.0 | dup_hf 6.1, long 3.6 | 5.82 | keep |
| mahmoud_ali_al_banna_32kbps | full | 26.2 | 17.4 | 0.0 | dup_hf 5.0, long 3.4 | 7.48 | keep |

### muaalem-hafs

These are the 12 Shatibi (munfasil 4) moshafs. The 13 qasr moshafs (Al-Rozayky's 27.0 among them) and the bench moshafs 6.0
(Ayman Swaid) and 13.0 (Ibrahim Al-Akhdar) were not downloaded. The segments are waqf cuts by the authors from long-form recordings (user approved). Our units differ
from muaalem's phonemes on 0.93% of units.

- **Two new voices give 60 h:** Mahmoud Abdel-Hakam (9.0) and Saber Abd El-Hakam (26.1).
- **The other 10 moshafs are the same masters as voices we hold.** What survives of them is mostly phrase cuts of
  ayahs over 40 s.
- **No pro hadr:** Yasser Salama's hadr is a qasr moshaf.
- **Sufi:**
  - Moshaf 11.0 is a clean Hafs Sufi (PER 5.6). 39 of the 126 ayahs X6's zaib Sufi shares with it are this same
    recording, and the match is all-or-nothing by surah.
  - So zaib Sufi likely mixes this recording with another one, which would explain its -1.29/frame alignment.
  - 11.0 can replace zaib Sufi.
- **Held:**
  - **2.0 (Abdul Basit mujawwad):** on listen, because 13% of its segments have F0 far off the median (singing
    range, or audience voices). The same master is kept as everyayah.com Abdul_Basit_Mujawwad and AbdulSamad_64k,
    and is trained on as X6 HF abdulsamad, so one listen decides all of them.
  - **19.0 (Alafasy), 17.7 h:** segments whose ayah is held only by the listen folder `ea:Alafasy_128kbps`
    (`dup_ea_listen`). Keep them if that folder is rejected; drop them if it is cleared.

| moshaf | reader | style | h down | h cleared | h held | top drops (h) | A1 PER kept | verdict |
|---|---|---|---|---|---|---|---|---|
| 0.1 | Mahmoud Khalil Al-Husari | above_murattal | 40.3 | 14.1 | 0.0 | dup_hf 17.7, dup_ea 6.9 | 5.03 | keep |
| 0.3 | Mahmoud Khalil Al-Husari | above_murattal | 37.2 | 19.7 | 0.0 | dup_ea 15.9, dup_hf 1.3 | 3.75 | keep |
| 1.0 | Mohammed Sidiq Al-Minshawi | murattal | 28.4 | 7.8 | 0.0 | dup_ea 13.3, dup_hf 6.0 | 5.88 | keep |
| 2.0 | Abdul Basit Abdus Samad | mujawad | 51.0 | 0.0 | 18.8 | dup_hf 23.5, dup_ea 7.5 | 10.46 | listen |
| 2.1 | Abdul Basit Abdus Samad | murattal | 30.0 | 6.6 | 0.0 | dup_ea 12.0, dup_hf 10.3 | 5.45 | keep |
| 8.0 | Ali Al-Hudhaify | murattal | 30.9 | 5.6 | 0.0 | dup_ea 22.2, in_x6 2.8 | 5.47 | keep |
| 9.0 | Mahmoud Abdel-Hakam | murattal | 28.0 | 27.7 | 0.0 | - | 8.63 | keep |
| 11.0 | Abdel Rashid Soufi | murattal | 24.0 | 23.8 | 0.0 | - | 5.59 | keep |
| 12.0 | Mohammed Ayoub | murattal | 33.4 | 7.6 | 0.0 | dup_ea 20.8, dup_hf 4.7 | 4.73 | keep |
| 19.0 | Mishary Rashid Al-Fasi | murattal | 30.1 | 5.6 | 17.7 | dup_hf 6.1 | 4.69 | keep |
| 24.0 | Khalifa A-Tunaiji | murattal | 28.5 | 4.1 | 0.0 | dup_ea 18.0, dup_hf 6.2 | 4.72 | keep |
| 26.1 | Saber Abd El-Hakam | murattal | 32.7 | 32.3 | 0.0 | - | 4.13 | keep |

### tlog-new

These are the 43 deepdml/tlog-clean-sf16k shards that X6 does not use and that are not amateur bench shards. User's
note: tlog is mixed anonymous speakers, so it is test and benchmark only, not for the reader-coherent arms.

- **Totals:** 549.2 h downloaded, 307.0 h kept. A1 PER is 52.0 pooled over all clips and 37.1 on kept clips.
- **Drops by first reason (h):**

  | reason | h |
  |---|---|
  | pace | 145.3 |
  | long | 25.8 |
  | repeat | 20.8 |
  | mislabel_pcm | 13.9 |
  | other_ayah | 13.2 |
  | quiet | 7.1 |
  | garbage | 6.9 |
  | dup_new | 5.4 |
  | in_x6 | 3.3 |

- **Copies across shards:**
  - 358 clips are copies of amateur bench clips (`in_bench`), and 3,326 are copies of X6 clips.
  - 5,299 rows in 1,079 copy groups carry two or more ayah labels on one recording. The largest is one
    recording uploaded under 123 labels.
- **No shard is over half defective** (pace and long not counted).
- **clean-00078 is a repack:** 2,913 of its 2,927 rows are PCM copies of X6 or pool rows. It moved to the end of
  the order as a pool shard. Its rows are now `dup_new` / `in_x6`, and the 3.32 h of pool rows it had displaced are
  back in the pool.
- **Hours down / kept per shard:**

  00001 8.7/4.4 00039 18.4/11.7 00074 7.7/3.7 00002 16.0/8.4 00005 10.9/5.8 00007 16.5/9.2 00009 19.2/12.4 00010 16.6/11.2 00012 12.2/6.2 00013 11.3/5.0 00015 6.9/2.9 00016 8.1/5.5 00018 13.6/9.8 00019 14.0/8.8 00022 14.5/8.8 00024 10.0/5.6 00026 19.1/11.6 00027 18.9/11.4 00029 25.3/11.6 00030 21.8/10.1 00032 17.5/11.0 00033 18.9/12.2 00035 10.9/5.8 00038 10.4/6.2 00043 13.6/8.9 00044 20.7/12.4 00046 10.3/6.3 00047 9.2/4.9 00049 9.0/4.5 00053 15.5/10.6 00055 9.7/5.0 00057 11.7/6.8 00058 9.5/4.3 00060 9.8/4.8 00063 8.5/5.2 00064 7.4/4.1 00066 11.3/5.7 00067 7.8/3.4 00069 9.2/4.4 00070 7.9/3.9 00075 8.3/4.5 00077 15.2/8.2 00078 7.1/0.0

### Juhaynee refetch

The refetch fixes Juhaynee (683 files, all sha256 OK). 606 files are anti-phase stereo (median corr_LR -0.945), so
qv-audio's channel mean cancels the voice.
- With (L-R)/2, A1 PER is 12.43 pooled over all 683 clips (12.22 on the 680 kept), against 81.97 under X6's
  features.
- Like for like, pooled fixed PER is 12.30 on anti-phase files and 12.20 on in-phase ones.
- **Kept:** 680 clips, 2.136 h. Dropped: 6:94 and 17:84 (`unheard`), and 37:130 (`other_ayah`: it matches 37:109,
  0.21/unit).
- **Warnings, not drops:**
  - 7 dur warnings: 19:1 and 30:1 are disjoint-letter openings; 32:8, 32:19 and 32:29 are VAD misses on quiet
    tails; 10:25 (ratio 2.08, PER 27.6) and 68:11 (ratio 2.34, PER 15.8) run long.
  - 22 kept clips have fixed PER 30-50; the highest is 19:20 at 49.1.
- **Training still sees noise until qv-audio downmixes** `downmix=side` files (gate.tsv) or flips a channel when
  corr_LR < -0.5. That code change is not made.
- **zaib's Juhani copy** is mono Opus mixed down from the same anti-phase master. It cannot be fixed: move it from
  hold to drop.

### QUD v1 (eval only)

16 recordings, 5.95 h, 12 readers. All rows are `train_gate=drop:eval_only`.

- A1 scored the 1,830 complete ayahs of 40 s or less, all CTC-feasible. 40 mujawwad ayahs over 40 s are
  `skip_len`.
- Pooled PER on clean recordings is 5.3-20.4. Hard ones: jaber-nisa 33, diban 41.9 (hadr), mandour 49.4, Luhaidan
  60-71 (noisy).
- **Same recordings as ours:**
  - abdulbasit-raad is X6 hf abdulsamad and everyayah.com AB Mujawwad (surah 13).
  - jaber-inshiqaq is X6 site Ali_Jaber (surah 84).
  - husary-fath is everyayah.com Husary_Mujawwad (surah 48).
  - These 18 ayah instances are `a1_seen` (drop for A1-unseen scores). The surahs are now `qud_bench` drops in the
    everyayah.com and muaalem gates.
  - minshawi-luqman 31:4/0 matches X6 site Minshawy_Murattal at 0.88, so the clip is dropped and the recording's
    other rows carry `seen_recording`.
  - X6 itself still holds hf abdulsamad 13:* (12 ayahs) and site Ali_Jaber 84:* (5).
- **Bench readers:**
  - diban-sad is a test2 reader.
  - The three luhaidan-* recordings are now `bench_reader`: held.rs HELD_OUT lists Muhammad Al-Luhaidan, who is
    test3 Mohamed_Ellhidan by name tokens. zaib Muhammad_Al_Luhaidan is out of training.
- minshawi-luqman has children's voices by design: keep it out of pro-reader PER.
- **Other-ayah check:** no clean-recording clip aligns better to another ayah. 17 noisy Luhaidan clips sit at the
  noise floor, with own and other ayah both at about 0.5-0.9 per unit.

| reader | recordings | h | complete-ayah h | A1-seen h |
|---|---|---|---|---|
| Afasy | 2 | 1.532 | 1.192 | 0 |
| Ayyub | 1 | 0.965 | 0.876 | 0 |
| Abdul Basit | 1 | 0.635 | 0.540 | 0.084 |
| Ibrahim Idris | 1 | 0.574 | 0.378 | 0 |
| Husary | 1 | 0.414 | 0.254 | 0 |
| Luhaidan (held-out reader) | 3 | 0.411 | 0.232 | 0 |
| Badri | 1 | 0.403 | 0.397 | 0 |
| Mandour | 1 | 0.357 | 0.256 | 0 |
| Minshawi (children repeat) | 1 | 0.322 | 0.119 | 0.003 |
| Adil Yusuf | 1 | 0.209 | 0.049 | 0 |
| Diban (test2 bench reader) | 1 | 0.073 | 0.072 | 0 |
| Ali Jaber | 2 | 0.052 | 0.049 | 0.006 |

### qdat_bench (eval only)

159 clips of 5:109 words 8-15, one take each, 0.407 h.
- **Speakers:** 159 speaker ids (s0..s160, with s66 and s80 absent). s96 and s142 share byte-identical audio, so
  there are at most 158 people. 120 F / 39 M, ages 5-68, 9 under 12.
- **Dropped:** 8a8aef96, an exact duplicate of 0f9266dd. The kept clip carries a madd_aared_len label conflict, so
  leave it out of tajweed-label scoring.
- **A1 PER on kept clips:** median 13.16, mean 14.17; adults on text_ok clips 13.23. These are learners with real
  errors.
- **Riwayah (al-ghuyub):**
  - a298aab2 is labelled kasra; 84c41cec is kasra by A1 only.
  - 13 more clips lean kasra (-0.03 to -3.01), but the probe's -3.5 threshold is not calibrated, so these rest on the
    labels.
  - Labelled munfasil 6 (6 clips), 3 (17) and 5 (8) are learner deviations and are not flagged.
- **No copies:** max cosine is 0.338 against the 33 X6 5:109 clips.
- **Never train on obadx/qdat** (same speakers) while qdat_bench is scored.
- `qdat_final.py` cannot re-run until the parquet is unpacked again (pqdump). The header correction was applied to
  the manifest directly.

## 4. Riwayah screen

- Every folder is Hafs by label, slug or card.
- **Two levels:**
  - Diagnostic ayahs: 1:4, 2:9, 2:10, 20:63, 55:12, 55:22, 56:19, 56:22 and 71:7. An ayah counts against a reader
    when it is in that reader's own worst 5%, has PER ≥ 15, and sits below the peers' median - 3 MAD.
  - Reader level: median Viterbi log-prob per frame below -0.451, which is 1.2x the worst kept X6 zaib reader.
- **Mis-cut clips are now left out** for readers and peers (dur, repeat, runon, other_ayah, mislabel_pcm). Before,
  3 zaib listens rested on bad cuts:
  - Abdullah Al Musa's "1:4 gap -26.5" was a 32.9 s clip of a 14-unit ayah.
  - Ghazali's 2:9 and Hassan's 20:63 were repeats.
  - The same rule took everyayah.com Yasser Ad-Dussary and lowercase Ajamy below 2 flags.
- **Positive controls** (zaib folders we exclude), with mis-cut clips removed and no own-worst-5% condition:

  | control | flags |
  |---|---|
  | Sufi | 6/9 |
  | AbdulBaset Warsh | 1/9 |
  | Noreen (al-Duri) | 0/9 |

  At 2 flags, the screen catches a Sufi-like gap and misses Warsh and al-Duri. Its listen flags are a prompt to
  listen, not evidence of another riwayah. 16 zaib folders have 1 flag, so 2 flags is near chance.
- **Listen (held, 5 folders plus muaalem 2.0's F0):**

  | folder | flagged ayahs | note |
  |---|---|---|
  | zaib Haitham Al Jadaani | 2:9, 2:10 | PER 93 at normal duration: real |
  | zaib Osama Abu Zaid | 2:9, 20:63 | both clips are gate-keep |
  | everyayah.com Alafasy | 20:63, 71:7 | |
  | everyayah.com Ajamy ketaballah | 2:9, 20:63 | |
  | everyayah.com Akram AlAlaqimy | 20:63, 56:22, 71:7 | |

  Alafasy and the Ajamy folders are the same masters as HF readers X6 trains on, so A1's weakness is the likelier
  cause.
- **Deviation from datasets.md §5:** that plan said to drop readers flagged on 2 or more words. They are held for a
  listen instead.

## 5. Licences and attribution

| source | licence | attribution text (also in each manifest header; per reader in readers.tsv) |
|---|---|---|
| zaib | **conflicting.** The README card says Apache-2.0 (commercial use allowed). DATA_LICENSE.md says the repo "does not own the audio files", is "educational and non-commercial purposes only", and users must verify rights. Its named sources are QUL (Tarteel.ai), quranicaudio.com and quran.com ("verse metadata and reference audio"); copies are in `D/zaib-licence/`. **Treat as non-commercial**, and the QF rule may apply (user) | "Quranic Recitation Dataset (Word-by-Word Sync & Zero-Bleed Verses), zaibihassan, Apache License 2.0, https://huggingface.co/datasets/zaibihassan/Quranic-Recitation-Data"; per reader "Recitation by <reader>, from …" |
| everyayah.com (incl. Juhaynee) | none published. The maqra mirror notice says: credit the reciter and everyayah.com, non-commercial only, do not alter the recordings, keep attribution. Timings are © VerseByVerseQuran.com (link back). The Juhaynee downmix happens at decode time; the files are not altered | "Recitation by <reader name>, from EveryAyah.com (https://everyayah.com/)" |
| muaalem-annotated-v3 | MIT tag; no rights statement for the underlying islamway/mp3quran/zekr audio | "muaalem-annotated-v3 by obadx (quran-muaalem project), MIT, https://huggingface.co/datasets/obadx/muaalem-annotated-v3" |
| tlog-clean-sf16k | CC BY 4.0, inherited from tarteel-ai/tlog (the derivative states none of its own) | "Tarteel AI, tlog dataset (CC BY 4.0), https://huggingface.co/datasets/tarteel-ai/tlog, via deepdml/tlog-clean-sf16k (filtered 16 kHz FLAC derivative)" |
| QUD v1 | CC BY 4.0 for the annotations and descriptive columns; the audio is not covered | "Quran Recitation Alignment Benchmark v1, QUD Technologies (github.com/QUD-Technologies/quran-alignment-benchmark), CC BY 4.0 (annotations)" |
| qdat_bench | Apache-2.0 (built on obadx/qdat, MIT tag) | "qdat_bench by obadx (huggingface.co/datasets/obadx/qdat_bench), Apache-2.0; derived from QDAT (QDAT: A data set for Reciting the Quran)" |

## 6. Kept locally

D totals 2.7 GB. Raw audio is kept only where the rules allow.

| what | where | size | why |
|---|---|---|---|
| QUD v1 parquet | `D/qud-align/raw/v1/` | 417.5 MB | small benchmark |
| qdat_bench parquet | `D/qdat-bench/raw/data/` | 85.9 MB | small benchmark |
| tlog test3: clean-00001, -00039, -00074 | `D/tlog-new/raw-test/` | 1.82 GB (≤ 6 GB cap) | new amateur test set (§7) |
| Juhaynee mp3 (683) | `D/juhaynee/raw/S1/` | 120 MB | the refetch fixes the folder |
| manifests, gate lists, readers, summaries | `D/<source>/` | 76-104 MB per big source | compact outputs |

- **Deleted after gating:** all other raw audio, including clean-00078 (430 MB, a repack; see §3 tlog) and 3 zaib
  test Opus files plus a 58 MB feature file in ND/tmp.
- **USB:** two everyayah.com folders, and zaib, tlog and muaalem raw, passed through `/mnt/qvdata/raw`. That
  directory is empty now apart from 12 empty `muaalem-hafs/moshaf_*` dirs.
- **Regenerable intermediates in ND** (needed only to re-run a final script or a dedupe): zb 1.7 GB, tl 1.3 GB, ea
  1.2 GB, mu 0.7 GB, qud 0.16 GB. Delete them when the arms are settled.
- **Free space:** / has 45 GB free now. It fell to 9 GB once, at 04:49 on 30 Nov, because of other workflows' jobs;
  our gate loops paused.

## 7. tlog test3: the new amateur test set

| | |
|---|---|
| rows | `split = test` in `D/tlog-new/gate.tsv`: the odd rows of deepdml/tlog-clean-sf16k clean-00001, clean-00039 and clean-00074, minus odd rows whose PCM matches an even row anywhere (`a1_seen_copy`, 38 kept rows) |
| size | 7,392 rows, 17.27 h; **4,648 pass the gates, 9.85 h**; A1 PER 38.45 on them (3.35 h of kept clips at PER 50-90) |
| disjoint from | X6's 30 tlog shards and the amateur bench shards 21/41/50/61/68/72 (exact shard lists), and clip-disjoint from every row A1's lineage trained on. Pool copies of test clips are dropped in the pool, never in the test shard |
| not disjoint | **speakers.** Run e onwards trained on the even rows of these same shards, and every tlog-clean shard has been half-seen, so test3 is an unseen-clip set, not an unseen-speaker set. Against X6-recipe arms (c0 and successors), whose tlog is the 30 X6 shards, it is shard-disjoint |
| why these shards | not in X6, not bench, and not among run d's whole-shard set at its likely sizes; 2.25 GB → 1.82 GB raw after dropping clean-00078 |
| scoring | A1-style per-clip PER and the tracker on kept test rows. Quote A1's own number as "clip-unseen, speaker-seen" |

## 8. Draft Kaggle fetch list and proposed arms

`ND/x7-shards.draft.txt` is a DRAFT, not applied to any recipe; run-gpu.sh cannot read its new line types yet.
- **What it lists:** public paths only (zaib slugs, everyayah.com folders, obadx/muaalem-annotated-v3 parquet
  paths) and the ID-only gate lists to ship with them (`D/{zaib-new,everyayah-site,muaalem-hafs,juhaynee}/gate.tsv`).
- **New line types** it needs: `zaib-all`, `site-all` and `muaalem`. Each fetches the whole folder or parquet and
  keeps only `gate = keep` ids.
- **Not listed:** hold and drop readers, and every eval set.

Proposed arms: one feature per model, each against its matching control at the same step budget. The control is the
current Round-2 recipe (c0 plus sw). Tuning is on dev only; test is scored once.

| arm | adds | h | against | question | gate |
|---|---|---|---|---|---|
| **Z-new** | zaib, 34 new readers, keep rows | 624 | control | more readers (datasets-quality.md §3's lever) | held-out pro PER and long-form; am2 must not regress |
| **Z-more** | zaib, the rest of 24 X6 readers' mushaf | 418 | control, and Z-new | hours of known voices. Z-new vs Z-more at matched hours (subsample Z-new to 418 h) separates readers from hours | same |
| **E-style** | everyayah.com 3 mujawwad + Husary Muallim | 85 | control | slow styles; pace census (pace.md) | slow-pace pro PER, onset on long |
| **M-new** | muaalem 9.0 + 26.1 (new voices, waqf cuts) | 60 | control | long-form waqf cuts as a data type | as Z-new; also partial-ayah onset |
| later | E-more (everyayah.com extra ayahs of known voices, 537 h after re-dedupe), muaalem known-voice phrase cuts (95 h), tlog pool 307 h (user: not for reader-coherent arms) | | | | |

These are not arms:
- **Juhaynee** is a fix: it replaces its broken X6 copy after the downmix change, and goes into the control too.
- **QUD, qdat_bench and tlog test3** are eval sets.
- **Full-band copies** add nothing while prep low-passes at 5.9 kHz.

## 9. Verifier corrections applied (30 Nov)

Each fix was made in the source's final script in ND/bin, and the outputs were rebuilt. The old scripts are kept as
`*.v1.py`, and the old outputs in `ND/<src>/out-v1` or `ND/ea/v1`.

| source | correction | effect |
|---|---|---|
| zaib-new | reader verdicts now reach gate.tsv: listen → `hold`, drop → `reader` | Peshawa's last keep row dropped; 84.7 h of listen rows are no longer "keep" |
| zaib-new | mis-cut clips are left out of the riwayah screen | listen readers 5 → 2 (Al Musa, Ghazali, Hassan back to keep); held 84.7 → 39.8 h |
| zaib-new | licence: both statements and the upstream sources are recorded; treated as non-commercial | header and summary |
| zaib-new | the report said 53 files failed sha256 | they are 0-byte files in the HF listing (Tahoun surah 42), dropped as undecodable |
| zaib-new | clip figures | clip-only 124.8 h (not 117.8); a 1% threshold brings back 88.2 h (not ~82) |
| zaib-new | leftover scratch audio | deleted: 3 Opus test files and the 58 MB feats.f16 |
| everyayah-site | repeat gate was missing on 7 early folders (56 keep rows) | all 43 folders re-reported; 0 rows meet the repeat rule without the code |
| everyayah-site | AbdulSamad_64k was deduped in a family of its own | merged into abdul_basit (style mujawwad); re-deduped |
| everyayah-site | near-copy threshold 0.9 let low-bitrate copies through | DUPC 0.85 for dup_hf / in_x6 / dup_src; no keep row now correlates ≥ 0.85 |
| everyayah-site | listen folders were "keep" in gate.tsv | gate `hold` (`riwayah_listen`); `dup_src_listen` holds keep-folder rows whose only copy is in a held folder (1.45 h) |
| everyayah-site | the report said the USB was unused | false: 2 folders went through `/mnt/qvdata/raw`; now empty |
| everyayah-site | sha_ok = 0 also covers 14 undecodable rows whose sha matches | stated in the header |
| everyayah-site, muaalem | QUD same-recording surahs were not excluded | new `qud_bench` drop: everyayah.com 1.74 h (AB Mujawwad 13, AbdulSamad 13, Husary Mujawwad 48, Ali Jaber 84), muaalem 2.0 surah 13 |
| muaalem-hafs | 19.0 dropped 14.3 h only because the listen folder ea:Alafasy held the ayah | these segments are now `hold` (`dup_ea_listen`, 17.7 h, including clip-level copies of that folder) |
| muaalem-hafs | headline hours | cleared 154.9 h (not 172.9); held 36.5 h; A1 scored 98.8% (not 98.9%) |
| muaalem-hafs | 2.0's listen covers its copies | noted in readers.tsv (everyayah.com AB Mujawwad and AbdulSamad_64k, X6 hf abdulsamad) |
| muaalem-hafs | no exact-hash check against our corpus | stated in the header (re-encoded cuts cannot byte-match) |
| tlog-new | clean-00078 was a "seen-speaker set" | it is a repack: moved to the pool, last in the order; 3.32 h back in the pool; raw deleted |
| tlog-new | 38 test rows are copies of even rows A1 trained on | `a1_seen` is carried across PCM copy groups (`a1_seen_copy`, split test-a1seen); test kept 4,686 → 4,648 rows |
| tlog-new | report numbers | 5,299 mislabel rows in 1,079 groups, up to 123 labels on one recording; 00015/00016 failed once and passed on retry |
| QUD | Luhaidan is a held-out reader (held.rs changed after the gate) | `bench_reader` on luhaidan-*; readers.tsv note fixed |
| QUD | minshawi 31:4/0 drop vs "inconclusive" | the drop stays (0.88 ≥ 0.8); the recording's other rows carry `seen_recording` |
| QUD | "no clip matched another ayah" | applies to clean recordings; 17 noisy Luhaidan clips are at the noise floor |
| qdat_bench | speaker wording | 159 ids (s0..s160, s66/s80 absent), at most 158 people; header fixed |
| Juhaynee | wording | median vs pooled comparison, the 2 unexplained dur warnings and the 22 clips at PER 30-50 are now stated (§3) |

## 10. Corrections to datasets.md and datasets-quality.md (not edited here)

- **datasets.md §3, qdat_bench row:** "159 speaker ids (s0..s160, s66/s80 absent), at most 158 people, ages 5-68,
  120 F / 39 M, 9 under 12", not "~12-16 speakers, ages 14-63". The same applies to §4's "no under-12s".
- **datasets-quality.md, Gaps:** qdat_bench is not women only (39 of 159 are male).
- **datasets.md §3, zaib row:** the source is named in DATA_LICENSE.md (QUL / Tarteel, quranicaudio.com, quran.com),
  not "unnamed", and the licence conflicts with the README. Its size is 36 GB for 61 `Verses/` folders, not ~89 GB.
- **datasets.md §5 #3 and datasets-quality.md #6:** every tlog-clean shard is half A1-seen (run e onwards: even rows
  of all 73 non-bench shards). Only the odd rows are unseen.
- **datasets.md §5 #4:** after the Hafs (munfasil 4) filter, muaalem has no pro hadr. Yasser Salama's hadr is qasr.
- **datasets.md §5 #2:** everyayah.com has no reader we lack. What it adds is slow styles and the other ayahs of
  known voices.

## 11. For the user

1. **Listen** before these are cleared, 132 h in all:
   - zaib Haitham Al Jadaani and Osama Abu Zaid.
   - everyayah.com Alafasy, Ajamy ketaballah and Akram AlAlaqimy.
   - muaalem 2.0 (Abdul Basit mujawwad). This one listen also decides everyayah.com AB Mujawwad, AbdulSamad_64k and
     X6 hf abdulsamad.
2. **The zaib licence conflicts** (README Apache-2.0 vs DATA_LICENSE.md non-commercial, no audio ownership,
   quran.com named as a source). Does the QF rule apply to zaib, including the 32 readers X6 already trains on?
3. **X6 trains on zaib Noreen** (al-Duri, not Hafs, 190 clips). Sufi and Kaseb are in held.rs's list of training
   readers too. They need to go into data/dq/exclude.tsv or the loader's exclusions. muaalem 11.0 can replace Sufi.
4. **Juhaynee needs a qv-audio change:** an anti-phase downmix (gate.tsv `downmix`). Until then it trains as noise.
5. **The zaib clip gate:** keep it at 0.1% or move to 1%, or a run-length rule (+88 h)? It needs only a re-run of
   zb_final.
6. **The 38 zaib alias folders** (25.8 GB, likely the same recordings as HF or site) were not downloaded. They can
   stay that way.
7. **Arms:** approve Z-new, Z-more, E-style and M-new (§8) for a future round. Nothing is queued.
8. **Scratch:** about 5 GB of regenerable intermediates in ND can go once the arms are settled.
