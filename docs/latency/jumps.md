# Jumps set (bench-latency --matrix --sets ...,jumps)

The jumps set scores how the pointer follows a reciter who jumps to another ayah after a pause, and how often it
jumps when the reciter does not. Readings are synthetic, but they are made from whole recitations only.

## Respect rule (binding, plan.md §8)

- **Whole ayahs only.** Each piece is one EveryAyah file of one whole ayah, used unchanged from its first sample to
  its last. Nothing is cut, and no part of one ayah is attached to another. A surah's first ayah is never used,
  because its file may carry the basmala. The generator refuses (writes nothing) unless every file it uses:
  - decodes whole: every MP3 packet decodes (`qv_audio::decode_strict`; the plain decoder skips a bad packet,
    which would leave a hole mid-ayah);
  - opens and closes in silence: its first and last 100 ms stay 15 dB under the file's 90th-percentile level, so no
    ayah is cut at an edge and no onset of the next ayah is left at the end (`jumps_gen::clean`).
- **Reciters: Jibreel and Ayman Sowaid only.** Al-Qahtaanee's EveryAyah files are segmented late: most start inside
  their first sound, and 12 of the 50 once used end on a 30–220 ms burst of the next ayah after a dip. The edge check
  refuses 38 of those 50 (all 12 with a burst), so he is not a default reciter, and his 28 readings were deleted.
- **Checked by alignment:** Jibreel's 36:14 has a 130 ms near-peak sound 670 ms in, then a 300 ms dip. The X7R1
  posteriors read it as the hamza and kasra of the ayah's own first word (idh), then dh and the hamza of the next
  word, the same units at the same place in all three readings that hold it (first piece, or after 36:13), and no
  unit of 36:13's ending (-una). It is the ayah's own opening, so the file is kept.
- **A real pause at every join.** Every two files are separated by 1.0–1.5 s of near-digital silence (a dither 70 dB
  under full scale), on top of the files' own silences. Each piece is a separate recitation, never connected
  reading. The generator checks every join and refuses to write a reading unless its put-in silence lasts at least
  1.0 s and stays under the harness's own silence threshold (`latency_truth::thresholds`).
- **Ayah-level jumps only.** There are no word-level splices, no mispronunciations and no letter mistakes. Every
  reading stays within one surah. Similar ayahs are taken from a neighbouring passage first, and far jumps go 10–40
  ayahs.
- **Local only.** Audio comes only from the bench reciters (`latency_truth::EVERYAYAH`, never trained on). The audio
  and manifest stay in `data/bench/jumps/` (git-ignored) and are never played, published or uploaded.

## Generator: `qv jumps-gen`

```
qv jumps-gen [--per 4] [--pool 36,2,18] [--max-units 160] [--seed 1] [--dry-run]
```

- **Readings (`jumps_pick`).** Each reading is 4–6 whole ayahs: 2–3 consecutive ayahs ending at v, then 2–3
  consecutive ayahs from the target t.
  - **Kinds:** skip1 (t = v+2), skip2 (t = v+3), repeat (t = v), back (t = v−1), similar and far.
  - **similar:** t opens like v+1, the ayah the reader would have read next. Two ayahs open alike when the chain's
    context hashes match at the 12th unit (`Chain::context_hashes`), as long as the two ayahs are not recited
    identically (the hash of all their required units differs). No text is made.
  - **far:** t is 10–40 ayahs away, in the same surah.
  - **Unrelated openings:** for every kind except similar, t must not open like v+1.
  - **null:** a control of 4–6 consecutive ayahs, with the same pauses and no jump.
  - **The same plans for every reciter:** `--per` readings of each kind. A plan's readings by both reciters are one
    bootstrap cluster, so a kind's CI rests on its 4 plans, not its 8 readings.
  - **Selection:** each new reading takes the fewest ayahs not yet at hand, and similar ayahs from a neighbouring
    passage (20 ayahs or fewer) come first. Within one kind, no two readings share the ayah before the jump or the
    ayah after it.
- **Fetching.** Files missing from `data/bench/cache/<reciter>/` are fetched from everyayah.com one at a time, 1.5 s
  apart, and the generator refuses to fetch more than `--fetch-max` (300). The set is 56 readings (28 for each
  reciter, 28 plans), 130 MB, all from files already in the cache.
- **Output.** `data/bench/jumps/<reciter>/<k>-<kind>.wav` (16 kHz) and `manifest.json`. For each reading the manifest
  holds the ayahs played, where each file starts and ends, and the index of the jump.

## Truth and scores

- **Truth.** There is one span per ayah file, in the order played, from the file's first sample. The silence after a
  file belongs to its span. Speech onsets come from the harness's energy (`latency_phase_tl::speech`), never from an
  arm.
- **Jump readings.** Timing starts at the speech onset of the first ayah after the jump.
  - **follow%:** a new Locked place lands on the ayah being read within 3 s. "New" means a word other than the one
    shown at the onset. The place may be at most 1.5 s, plus one word, ahead of where the reciter is likely to be,
    judged by the share of the ayah's units read so far. This keeps a repeat from counting as followed just because
    the end of the ayah is still shown.
  - **follow p50/p90:** in ms, with a miss counted as 3000.
  - **wrong%:** a new Locked place elsewhere came first.
  - **similar:** the jump's ayah sounds like the one expected (v+1) until the two part, at the share of its required
    units that v+1 opens with too (by unit share of its speech). Its 3 s window and its follow time run from that
    point. Before it, a Locked place on v+1 is not wrong, and holding the place shown at the parting is neither. A
    lock on the jump's ayah before the parting counts as followed at 0 ms.
  - Formulas count as neither.
- **Nulls.**
  - **false%:** the share of readings in which, after the first correct lock, a Locked place leaves the continuation.
    The continuation is the ayah being read, the ayah before it, or a word on either side of them.
  - **false/join:** such episodes per join.
  - **cont.\*:** the reading-phase continuation columns (latency_phase_score), measured on the nulls.
- **Columns.** Every column has a bootstrap CI over plans and a paired diff against A1 (and against `--pair`). The
  keys are `jump.<kind>.{follow%,follow.p50,follow.p90,wrong%}` for each kind and for `all`, and
  `jump.null.{false%,false/join,cont.ok%,cont.wrong%,cont.lock.p50,cont.lock.p90}`. They come after every other
  metric, so the existing columns and their seeds do not change.

## Running

```
qv nn-post --weights W --r R --sets jumps --out DIR                  # posteriors to DIR/jumps/
qv bench-latency --run runs/kaggle-g/runs/g-b/avg --matrix --sets onset,long,amateur,jumps ... --post-arm NAME=DIR:R:STEP
```

- `jumps` is not in the default `--sets`.
- A post-arm dir needs `jumps/` beside its other sets, so run nn-post with `--sets jumps` into the same `--out` (or
  into an overlay dir that links the frozen dir's files). The matrix checks every post-arm file before it starts
  and stops at once when one is missing.

## 28 Nov: continuation-excluded wrong and wrong dwell (tilawa.md idea 2)

`wrong%` counts a first lock on the continuation at the onset as wrong for every kind except similar, so a display
that anticipates the next ayah after a pause scores wrong on every jump it then follows. Two columns, after every other
metric (no existing column or bootstrap seed changes), per kind and `all`, for `jump.` and `jump2.`, with the same CIs
over plans and paired diffs:

- **`wrong-first-excl-cont%`:** `wrong%` with the jumps counted wrong whose first wrong place (the one `wrong%`
  counts) was on the continuation left out of the numerator and the denominator. The continuation is the ayah after
  the one played before the jump (v+1), its words exactly (no ±1 word); after a surah's last ayah, the next surah's
  first. A plan whose readings are all left out is an empty (0/0) cluster: on a kind with few plans, a CI end is NaN
  when over 2.5% of the draws hold only such plans (the bootstrap is shared with every other column and left as is).
- **`wrong-dwell.{mean,p90}`:** ms shown Locked on a new wrong place over `wrong%`'s frames, per jump: from the
  speech onset to 3 s after follow's start (similar: after where it parts). A wrong place is what `wrong%` counts: off
  the ayah being read (and no further ahead than `follow` allows), not the place held at the onset (nor, past the
  parting, the place shown there), not a formula, and before the parting not the ayah expected. A miss adds nothing.

`A1+antT` (`--arms A1,A1+antT`, the tracker's `QV_X_ANT_TENT=1` for that arm alone) shows the anticipated next ayah
Tentative until the filter's top reaches it; a frame whose mass-word pick was that word already stays Locked, and
the tracker's own bookkeeping (page trust, QV_X_YOUNG) is as without the switch. Like oracle and M1 arms it is left out of the
onsets every arm reached, so adding it changes no other arm's columns.
