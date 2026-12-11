# quran-voice

An all-Rust Quran recitation listener that works as a voice pointer in [quran-eg](https://github.com/qatoqat/quran-eg), a native reader of the Madani mushaf (the main front end), and on quran.com through a browser extension (paused since 20 Nov). It follows the reader word by word, down to the letter, drifts at the reader's pace through noisy stretches, and relocates when the reader goes back to repeat or correct. Training uses [Burn](https://burn.dev); at run time Burn only loads the weights, and the streaming model runs on hand-written kernels (`qv_model::FastStream`, Burn's sums in Burn's order). There is no Python in the model path.

Riwayah: Hafs 'an 'Asim, by both the Shatibiyyah and the Tayyibah turuq. Mushaf: Madani (King Fahd). The design and its reasoning are in [docs/DESIGN.md](docs/DESIGN.md).

## Install

On Linux, for quran-eg's voice pointer:

```bash
curl -fsSL https://raw.githubusercontent.com/qatoqat/quran-voice/master/install.sh | bash
```

It puts the listener (`qv`), the generic G-B model and the reference text in `~/.local/share/quran-voice`, where quran-eg finds them; then press Listen in quran-eg (desktop). The prebuilt `qv` needs x86_64 and glibc 2.39+; elsewhere the script builds it from source (Rust and the ALSA headers needed). The reference text is built on your machine from the public quran.com API; it is not redistributed. A model you already have in `model/` is kept, and Settings can switch to G-B.

## Layout

| Crate | What |
|---|---|
| `qv-text` | 35-unit inventory, rule-based phonemizer from tajweed-marked Uthmani text (connected / pause / wasl-start forms, unit→letter map), reference, verse matcher |
| `qv-audio` | decode (symphonia), resampler, Kaldi-style 80-bin fbank, f16 feature shards |
| `qv-model` | streaming Conformer-CTC with a temporal U-Net (40 ms / 80 ms), chunked attention, ~10.6 M params; `FastStream`, the hand-written streaming pass every runtime path runs (`QV_BLOCK=1`: Burn's block path, for comparing with older results) |
| `qv-track` | HMM forward-filter pointer over the whole Quran (drift, traceback, relocation, letter position), Viterbi aligner, checker (wrong vowels, madd counts) |
| `qv` | CLI: `ref`, `prep`, `train`, `follow`, `listen`, `eval-pointer`, `bench`, `bench-amateur`, `bench-slides`, `bench-drift`, `bench-hold`, `replay-log` |
| `qv-web` | the listener compiled to WASM (model, fbank, tracker), run by the extension's offscreen document |
| `qv-ext` | the quran.com content script in Rust/WASM: pointer and accuracy range, Listen bar and microphone, settings panel, checker marks |
| `extension/` | MV3 extension shell: manifest, styles and three loaders (22 lines of JS in all); the service worker, the engine host and the page script are Rust |

## Pipeline

```sh
cargo build --release
# 1. reference (needs juz-timeline's Content Sync snapshot; never committed)
./target/release/qv ref
# 2. audio features from tarteel-ai/everyayah shards (one reciter per shard)
scripts/fetch_everyayah.sh 0 $(seq 2 4 130)
# 2b. amateur voices: Tarteel phone recordings (deepdml/tlog-clean-sf16k), clip names give the ayah
data/tlog/fetch.sh data/clean-00004.parquet data/clean-00068.parquet
./target/release/qv prep --out-dir data/feats-tlog --text-col label --reciter-col path data/tlog/clean-00004.parquet
# 3. train (CPU, Flex backend; ~1.85 s/step)
./target/release/qv train --run runs/v1
# 4. follow a recording / score against word timestamps
./target/release/qv follow some.wav --greedy
./target/release/qv eval-pointer data/eval/abdal/036.wav data/eval/abdal/036.json
./target/release/qv bench --run runs/v5                      # scripted, professional reciters
./target/release/qv bench-amateur --run runs/v5 --visible    # held-out phone recordings (00068, dev)
#    ranking models: the test shards, three speakers per ayah run (tune on --set dev, never on test),
#    then B-A with 95% intervals over the readings both were scored on, the same audio (DESIGN §31)
./target/release/qv bench-amateur --run runs/v5 --visible --set test --draws 3 --tsv v5.tsv
python3 -I scripts/bench-compare.py v5.tsv other.tsv
#    the pointer through held sounds, word ends and stops, against an aligned truth (DESIGN §34)
./target/release/qv bench-hold --run runs/v5 --classes hold-classes.tsv
# 5. live, in the browser: build the engines, then load extension/ unpacked
scripts/build-extension.sh                 # RUN=runs/v5 by default; JOBS=2 if memory is tight
# 5b. adapt to your voice from your own recordings (no labels needed): the tracker finds the ayahs you
#     read whole, forced alignment cuts them at the pauses, a tenth are held out; installs runs/personal
#     only if better. Recordings from quran-eg's Record button carry a sidecar with the start word.
#     For pages our model cannot follow yet, Tilawa's timeline (<name>.tilawa.json beside each WAV) is the
#     teacher; --label-only lists and cuts the ayahs without training.
bun scripts/tilawa-timeline.mjs ~/.local/share/quran-eg/recordings/*.wav
./target/release/qv enroll ~/.local/share/quran-eg/recordings/*.wav && scripts/build-extension.sh
# 6. or live through the native listener (choose "Local listener" on the page)
./target/release/qv listen --run runs/v5 --save data/listen-live.wav   # or --file some.wav
```

On quran.com the extension adds a **Listen** button (bottom right, Alt+Shift+L) with an engine choice:

- **Quran Voice**: this model and tracker in WASM, in the extension's offscreen document; the page captures the mic at 16 kHz. Pointer output matches the native listener (199 of 200 messages identical on a bench recording; the other is a search-phase guess); about 0.04× real time on one thread (V8).
- **Tilawa**: [`@tilawa/core`](https://github.com/yazinsai/tilawa)'s browser build (onnxruntime-web, `full` tier), loaded from the extension, nothing downloaded at run time. Pointer only (word level, no letter).
- **Local listener**: the native `qv listen` over its WebSocket, with the checker findings.

The page side is Rust (`crates/qv-ext`, compiled to WASM; `extension/content.js` only loads it): every
browser call returns a `Result`, and failures are logged and shown on the Listen bar (red dot, message in
its tooltip), never swallowed. The pointer follows quran-dx's reading pointer (dot or ring; colour; size in
tenths of a line; opacity; trail and trail distance; blur; glow; shrink with speed) and sits in an
**accuracy range**, a rounded rectangle over the words the tracker could be on (height, width per unsure
word, opacity, roundness, outline, colour). **Motion** settings: easing curve (smooth, spring, linear,
ease out, ease in-out), glide time, fade-back distance, far-jump distance, how far it may run ahead,
how long it waits for the reader before easing back, and (experimental, on) fading out at an ayah's end
while the reader pauses there, to fade in wherever they go on. The isti'adha and, away from al-Fatiha, the
basmala are heard but not pointed at; closing with ṣadaqa-llāhu-l-ʿaẓīm stops listening (an option). All
of it is in the ⚙ panel (Alt+Shift+P), saved in extension storage. Shortcuts: Alt+Shift+L listen/pause, Alt+Shift+S save audio, Alt+Shift+D readout.

Pause releases the mic and keeps the tracker's position; Resume continues from there. The checker (error highlights, replay) runs only with the native listener so far. **Save audio** (Alt+Shift+S) downloads the last two minutes the engine heard as a 16 kHz WAV; `qv listen --file` replays it through the same tracker, which is how a session that went wrong gets diagnosed.

## Results so far *(19 Nov 2026; development numbers: these recordings were used while tuning)*

All scores are on reciters absent from training. Checkpoint: v3 step 5000 unless noted.
Recordings: 3 held-out reciters × 7 scripted scenarios (`qv bench`, 32 min) and Abdallah Abdal's
full Ya-Sin, al-Mulk and an-Naba' with word timestamps (`qv eval-pointer`, 31 min). A fresh test
on three never-used reciters, run once with the final checkpoint, is reported separately below.

**Ayah level, identical audio, no page prior** (`qv bench`; tilawa 1.0.0-rc.0 via
`data/compare/tilawa/run.mjs`, scored by the same code):

| | ours | tilawa |
|---|---|---|
| ayah-correct | 92.9% | 91.2% |
| time locked on a wrong ayah | 4.8% | 6.2% |
| lag at ayah transitions (median) | **0.41 s** | 0.70 s |
| missed relocations (of 21 + far jumps) | **0** | 3 (all far jumps 2→36) |

With 21 recordings from 3 reciters the first two rows are *comparable*, not a win; the transition
lag and far-jump relocation differences are large enough to state. Ambiguous openings (الٓمٓ opens six
surahs) are shown as Tentative with the alternatives, defaulting to mushaf order.

**Word level** (Abdal, offline, no display lead):

| | exact word | ±1 word | wrong jumps |
|---|---|---|---|
| ours | 87–94% | 96–99.6% | 1–2 per surah |
| tilawa | **96–98%** | 98.5–99.7% | 0–1 |

Tilawa switches words more crisply (rarely behind: 0.1–0.4% of frames vs our 2–6%). Letter-level
precision is not claimed.

**Error highlights** (live pipeline, `scripts/live_fa.sh`): 0.79 findings per 5 min on the 32 min
of professional recitation (≈ 0.4 on the truly clean scenarios; the rest on loud noise over speech).
Synthetic mistakes (`qv errbench`, thresholds chosen on the same set): omitted word 93% at 0.5 false
alarms / 5 min, substituted 62%. Repeated words and wrong haraka are experimental. Real learners
(RetaSy, 55 held-out clips): AUC 0.72 — a signal, not yet a detector.

**Tariq (experimental):** munfasil λ (reader-relative madd scale) separates 46 recordings into qasr
(λ ≈ 0) and tawassut (λ ≈ 1), agrees across independent recordings of 5 of 6 reciters, and matches
the user's listening labels for Jibreel (qasr). Ground truth is thin; the badge shows λ.

## Fresh test *(19 Nov 2026; run once, nothing tuned on it)*

Three reciters never used in training or tuning (Ahmed Al-Haddad, Mukhtar Al-Hajj, Wadee Hammadi
Al-Yamani; everyayah.com, murattal) × Ya-Sin, al-Mulk, an-Naba': 9 recordings, 81 min, 3735 words,
word timestamps from Quranic-Recitation-Data. Word-weighted, 95% bootstrap CI over recordings
(`data/bench/fresh-test.txt`):

| | exact word | ±1 word | behind | wrong jumps |
|---|---|---|---|---|
| tilawa | **96.8%** [96.3, 97.2] | **99.5%** [99.2, 99.7] | 0.2% | 2 |
| ours, v3 | 95.4% [94.8, 96.1] | 99.1% [98.8, 99.3] | 0.7% | 12 |
| ours, v4 | 94.2% [92.9, 95.8] | 98.1% [97.6, 98.7] | 2.3% | 7 |

Tilawa is ahead at word level (v3 − tilawa = −1.4 pt, CI [−2.1, −0.6]). Ours stays on a word too
long after it ends, and makes more brief wrong jumps (about 1 per 7 min against 1 per 40 min).
Ayah-level tracking, transition lag and far-jump relocation remain our advantage (bench above).

**v4** (v3 data + 32 Quranic-Recitation-Data reciters, 12k steps; killed at 12.3k by earlyoom)
has a clearly lower phone error rate, 9.60% vs v3's 14.29% on the 600-utterance dev set, yet points
worse: its phone spikes at word onsets are weaker, so the pointer lingers. Posterior tempering
(p^κ, `--kappa`) recovers most of it on dev (v4 84.8 → 91.8% exact word; v3 92.5 → 93.2%), but
costs 1.5–3 pt ayah-correct and slows relocation in the scenario bench, so it stays off. v3 remains
the released model. Closing the word-boundary gap needs a training change, not more steps: reward
on-time spikes (CTC delay penalty, or alignment-supervised fine-tuning on the word timestamps).

### Tracker update and two more test sets *(19 Nov, late morning)*

Three tracker changes, chosen on dev only (Fable's review of the error breakdown): anticipation of
the next ayah fires only from the word the reader actually paused on (a stale flag showed the next
ayah early); skipping unpronounced pause-form units is free; after the basmala, half the mass may go
to any surah's first word instead of al-Fatiha 1:2. Dev word exact 92.5 → 95.4%; scenario bench
unchanged (92.7% ayah-correct, 4.9% wrong-locked, 0.48 s transition lag); live error-highlight false
alarms 0.79 → 0.31 per 5 min with recall unchanged (omitted 41.9%, substituted 9.8%).

Each test set below was run once with this frozen setup; reciters are absent from all training data
and from everyayah.com. Exact word, word-weighted, 95% bootstrap CI over recordings:

| | test set 2 (4 reciters × 55/56/71, 103 min) | test set 3 (4 reciters × 50/73/89, 61 min) |
|---|---|---|
| tilawa | **97.8%** [97.2, 98.3] | **96.2%** [95.2, 97.1] |
| ours | 97.4% [96.3, 98.1] | 94.7% [92.9, 96.2] |
| difference | −0.5 [−0.9, −0.1] | −1.5 [−3.2, −0.5] |
| wrong jumps (>5 words) | 13 vs tilawa 3 | 12 vs tilawa 4 |

On the first fresh set (second look, so not a clean test) the updated tracker ties tilawa at 96.8%.
Tilawa remains ahead at word level by 0.5–1.5 pt; we remain ahead at ayah level (bench above).

Caveat: all word timestamps (Quranic-Recitation-Data) come from an automatic aligner
(`pipeline: asr_v15.0` in each file), not from people. Some files in that source are broken (all words
at 0–80 ms, or audio that is not the labelled surah): three turned up in a development set, where they
scored 0%, and were dropped from it after that run. Every file of the test sets above was checked and is
well formed. Even so, word-level differences of about a point are close to the noise of the reference.

### v5 *(19 Nov, afternoon)*

v5 is v3 fine-tuned only on streaming input at the exact chunk size used live (v3 had seen half
full-context batches), 3000 steps, weights averaged over the last half. Dev word exact 95.0 → 96.1%,
behind 1.9 → 1.2%; scenario bench within noise (92.1 vs 92.7% ayah-correct, 4.8 vs 4.9% wrong-locked)
with transitions shown sooner (0.38 vs 0.48 s). The extension runs v5; no test set has been used on it
yet. Onset-timing losses (CTC delay penalty, bounded or not; less peaky CTC) all did worse.

## Ordinary voices *(19 Nov, afternoon)*

The user's own live test struggled to find the place. Every number above is professional recitation,
so `qv bench-amateur` scores held-out Tarteel user recordings (tlog: phones, rooms, learners; shard
clean-00068, surahs 81–83, never trained on): 19 readings of four consecutive ayahs, one clip per ayah
from different users, silence-trimmed and level-matched, scored like `qv bench` (first ayah is a cold
start). Development numbers:

| | ayah-correct | time on a wrong ayah | relocation (median) | readings never found |
|---|---|---|---|---|
| ours v3, page prior | 44.0% | 31.2% | 2.2 s | 4 of 19 |
| ours v5, page prior | 43.8% | 29.6% | 2.2 s | 4 |
| ours v5, no page prior | 38.9% | 27.7% | 3.0 s | 4 |
| tilawa (no page prior) | 37.2% | 39.6% | 3.0 s | 5 |

Both systems fail here (against ≈ 92% on professional reciters). Our wrong time splits into the
previous or next ayah (18%, transitions ≈ 1.1 s late on short ayahs) and far-off places (12%); look-alike
ayat (mutashabihat) account for none of it, on either benchmark. Training v6 on tlog plus channel
augmentation is the current work.

**Adapted to your voice** (19 Nov, night): fifty training steps on the user's three readings of 2:238,
mixed with learner recordings, cut the phone error rate on an ayah it never trained on (2:239) from 51.7%
to 41.8%; replays now lock in 5–12 s (tilawa 6–13 s, v5 8–39 s) and show 14 of 2:239's 15 words, with
other voices unchanged. The extension builds with this personal model (`runs/personal`) when present.

**Your own voice** (first real recordings, page 39): tilawa locks within 6–13 s and walks every word;
ours (v5) takes 8–15 s, or 39 s after a ta'awwudh, and advances in bursts, because the model mostly hears
blanks on this voice. Retraining on phone recordings (v6b) did not fix it. The pointer is now a GPS-style
dot whose disc shows the tracker's uncertainty, and the ta'awwudh is recognised as the isti'adha.

**Sliding into a look-alike ayah** (mutashabihat; on since 19 Nov, 18:00): where a phrase is recited
identically in 2–12 places, the tracker lets a reader continue with the other place's wording and, when
they do, the page shows "Continued as 54:31: the wording up to here is shared with 54:19". On 30
stitched slides (`qv bench-slides`) it follows 80% (median 1.5 s) and flags 60%, with no flag on any of
the 30 correct readings; ordinary tracking is unchanged.

**Page prior** (on since 19 Nov, 16:37): while the tracker is searching, most of its relocation mass
goes to the page the reader has open. With the right page, relocation on the scenario bench takes a
median 1.5 s instead of 5.1 s (within 5 s: 94% instead of 48%); with a different page open, nothing
changes; word-level accuracy is unchanged. On the amateur readings it adds 2.4 pt ayah-correct but also
4 pt of time on the neighbouring ayah.

Training runs on the CPU. The Radeon 610M iGPU also drives the desktop, and long Vulkan compute kernels trip the amdgpu ring timeout and force a GPU reset. On a CUDA machine (for example Kaggle), build with Burn's `cuda` feature.

**Colab** (run C: v5 fine-tuned on professional + Tarteel phone audio with room augmentation, noise down
to 0 dB SNR, some mumbling, a v5-loss filter of 4.5 per unit and tempo 0.7–1.4 for slow and fast
readers): `scripts/colab/bundle.sh` makes
`data/colab/upload` (the source, v5's weights, the run script; no QF-derived data: the run builds its
reference from the public quran.com API). Upload that folder to Google Drive as
`MyDrive/quran-voice/upload`, open a notebook with a T4 runtime, mount Drive, then
`!bash /content/drive/MyDrive/quran-voice/upload/run-c.sh` starts it in the background (logs and
checkpoints in `MyDrive/quran-voice/runs/c2`; running it again resumes) and `... run-c.sh status` reports.
A Colab machine starts empty, so the run keeps the CUDA build of `qv` (one per source upload), the
reference and v5's scores of the phone clips in `MyDrive/quran-voice/cache`; a later session only fetches
and prepares the data again (the ~24 GB of features do not fit a free Drive; with the tabulated resampler
that takes minutes). `... run-c.sh build` on a CPU runtime compiles and caches the CUDA binary without
spending GPU time; a small source change can follow the bundle as `upload/src.patch` (a `git diff`).
After training the run scores the pointer on the amateur bench. `scripts/prep-run-c.sh` prepares the
same data on this machine (`data/feats-c`). Colab's free tier does not allow SSH or proxy tunnels into the runtime, so it is driven from notebook cells.

## Tracker experiments

Environment variables read when a tracker is made (`qv`, `qv listen`, the engine's replay tool). The first-find
knobs of DESIGN §32, the quiet guard, measured blank offset and tempo of §33, and the tajweed-timed plan and display
rules of §34 are off: their gates failed.

| Variable | Default | Effect |
|---|---|---|
| `QV_X_VIS` | 0.8 | share of a search's jumps that lands on the visible page (§21.3) |
| `QV_X_PAGE_PRIOR` | off | share of the mass a search puts on a page the reader opened (§32; tested 0.9) |
| `QV_X_PAGE_TAIL` | 30 | words after the page that count as on it |
| `QV_X_PAGE_FORMULA` | 0.06 | least share kept on the opening formulas before the first lock |
| `QV_X_PAGE_ONSET` | off | share of an onset jump that lands on the reader's page when the place is off it (tested 0.6) |
| `QV_X_PAGE_VOICE` | 250 | voiced frames (10 s) a reader's page may go without being shown Locked before its pull is undone |
| `QV_X_YOUNG` | off | forward steps a place found by a new search (the first, or one of 2 s or more) or by a refocus makes before it shows at all (tested 3) |
| `QV_X_LETTER` | off | 1: a word shown ahead of the filter's starts at its first letter, an earlier one at its last |
| `QV_X_LEVEL_HOLD` | off | live level match (`qv listen`, the engine): while the model hears no phones the level stays where they were last heard and leaks this many nats a second, instead of falling into the silence (§33; tested 0.02) |
| `QV_X_LEVEL_CAP` | 2.5 | the most (nats) the held level may stand above the running level |
| `QV_X_QUIET` | off | 1: the quiet guard (§33): the voice band decides speech, a pause (the energy VAD's, or no phones and no voice) disarms the no-evidence drift and shows Paused until a phone, and only a phone of the next ayah's opening shows it |
| `QV_X_QUIET_THR` | 0.35 | share of the floor-to-speech range a frame must reach to count as the voice |
| `QV_X_QUIET_CARRY` | 5 | frames such a frame carries the voice over |
| `QV_X_QUIET_MOD` | off | range (nats) the voice-band level must also show over the last second (tested 2.0: steady loud noise then stops the drift through it) |
| `QV_X_QUIET_ARM` | 1 | 2: 15 loud frames also re-arm the drift |
| `QV_X_BLANK` | off | a fixed blank offset (nats subtracted from the blank's log-posterior) |
| `QV_X_CAL` | off | `pk`: the blank offset measured as the reader goes (§33): `QV_X_CAL_C` 3.4, `_TAU` 1.0, `_MEM` 200, `_D0` 2.0, `_N0` 15, `_MAX` 3.0 |
| `QV_X_CAL_GATE` | 10 with `pk` | quiet frames (by the quiet guard, else the energy VAD) after which the offset is 0 and no candidate is taken |
| `QV_X_CAL_VAD` | off | 1: that gate reads the energy VAD even under the quiet guard |
| `QV_X_CAL_LOCKED` | off | 1: candidates only while a place is followed |
| `QV_X_TEMPO` | off | 1: learn the reader's beat and hold lengths (§33; the plan reads them, priors otherwise); `QV_X_TEMPO_TRACE=1` prints them every 10 s, `=2` also each sample |
| `QV_X_HOLD_MIN` | 0.20 | shortest hold (s) a class must have to count as held |
| `QV_X_PLAN` | off | 1: the tajweed-timed plan (§34), as for a client that asks (`{"want":{"plans":true}}`, below): `qv listen` adds `ev`, `seq`, `age`, `now`, `plan` and `hold` to its pointer messages (every field older clients read keeps its value), sends a plan whose seq grew while the place shown stayed as `{"replan":{..}}` (which older clients pass over), and each 40 ms frame's voice level; the engine's `Heard` carries the plan, `Engine::replan()` the rest |
| `QV_X_PLAN_HORIZON` | 0.44 | seconds of flow a plan covers past the moment its message is shown (time inside held letters does not count) |
| `QV_X_HOLD_RELEASE` | 0 | a held letter inside a word, past its first letter and of a class heard twice, is left after this many times its expected time (0: only on evidence) |
| `QV_X_WAQF_GATE` | 1 | 0: plans flow past waqf marks even for a reader who stops at them |
| `QV_X_LEAD_HOLD` | off | 1: the display lead does not name the next word while the top holds a long madd, until the madd's expected time is up |
| `QV_X_GHUNNAH_WIN` | off | 1: the 1.2 s evidence window near a held sound reads the ghunnah the tajweed colours mark (the doubled m/n test it replaces never held) |

The display follower that plays the plans (§35) is quran-eg's, with its settings; `bench-hold`'s display row, `bench-drift`
and the engine replay (with `QV_X_PLAN`) and `qv replay-log` read its parameters from `QV_M_*`:

| Variable | Default | Effect |
|---|---|---|
| `QV_M_PLAN` | 1 | 0: plans are not played (today's path, the run-on counting only while the voice is present) |
| `QV_M_FRESH` | 0.55 | evidence older than this (s) waits at the evidenced word's end (0: never) |
| `QV_M_EXPIRE` | 0.4 | seconds without the voice after which a plan's remaining flow is dropped |
| `QV_M_FF`, `QV_M_SMOOTH` | 0.85, 0.24 | share of the plan's own motion taken at once; seconds of the plan its goal averages |
| `QV_M_VOICE` | 1 | 0: the clock, the run-on and news in a long silence do not wait for the voice (the dim still follows it) |
| `QV_M_THR`, `QV_M_CARRY` | 0.35, 0.2 | the presence's threshold (share of the floor-to-speech range) and carry (s) |
| `QV_M_DIM`, `QV_M_DELAY` | 0.35, 1.0 | opacity in silence (1: never dims) and the silence (s) before it dims |
| `QV_M_REST` | 0.25 | words past the evidenced word a paused pointer rests at |
| `QV_M_UNCROSS`, `QV_M_STRICT` | off | 1: ease back to the evidenced word's end when the voice drops past it; leave a held letter only on news |
| `QV_M_SEQ` | 0.4 | seconds a new seq counts as the voice (not in a silence of over a second) |
| `QV_M_CATCH` | 0 | share of a new plan's step forward closed at the glide's starting pace before the glide eases the rest |

A client asks `qv listen` for plans (they come with the reader's tempo learned, as `QV_X_TEMPO`, and the voice level) or
for the voice level alone with `{"want":{"plans":true,"voice":true}}` (either may be left out); once asked they go to
every client for the rest of the session, and the pointers are the same as without (quran-eg asks when its motion
settings use them; older listeners pass the message over).

`qv listen --file <wav> --cue` holds the file until a client sends `{"start":{"in":0.04}}`, then feeds it in real
time from `in` seconds later: quran-eg's replay plays the recording through the speakers and starts the feed with
its first sample heard.

`qv listen --state <file>` (default `listen-state.json` in its working directory) keeps, with `QV_X_CAL` or
`QV_X_TEMPO` on (or plans asked for), the blank offset per model file and input device and the reader's tempo: numbers
only, never audio.

`qv listen` holds the last 3 minutes of a session in memory (its checks read 40 s back at most; a finding's replay
clip stays whole for 2.5 minutes after it) and `--save` appends to its WAV every 5 s. `qv listen --chunk 4` steps the
model every 160 ms instead of 320 ms, with the same 2.56 s of left context, for models trained on both steps (run F's
`--chunks 4,8`); `QV_CHUNK=4` does the same for every other command's streaming listener, while the forced-alignment
fixtures stay at 8.

Data under `data/` and runs under `runs/` are gitignored. The Quran text and anything derived from it come from Quran Foundation Content Sync and are not redistributed.
