use super::*;

#[test]
fn room_augment_is_finite_and_bounded() {
    let norm = (vec![-6.0f32; N_MELS], vec![3.0f32; N_MELS]);
    let mut rng = Rng(7);
    for _ in 0..200 {
        // 2 s of "speech" bursts over a quiet floor.
        let clean: Vec<f32> = (0..200 * N_MELS).map(|i| if (i / N_MELS / 20).is_multiple_of(2) { 1.0 + 0.3 * rng.f() } else { -2.0 + 0.1 * rng.f() }).collect();
        let mut x = clean.clone();
        room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.5);
        assert!(x.iter().all(|v| v.is_finite()));
        // Total power of the loud frames grows by at most reverb (x2), noise at 5 dB with its
        // modulation (x1.7) and the microphone curve (x4): 2.6 nats; a cutoff can only lower it.
        let power = |v: &[f32]| v.iter().take(20 * N_MELS).map(|a| (a * 3.0 - 6.0).exp()).sum::<f32>().ln();
        let d = power(&x) - power(&clean);
        assert!(d < 2.7, "loud frames gained {d} nats");
    }
    let s = noise_shape(&mut rng);
    assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-3 && s[N_MELS - 1] == 0.0);
}

/// Two shards in `dir`: reciter "a" reading 2:1–6, and tlog clips of 2:1–3 (two of 2:2). Each
/// clip's first fifth is silence (about -6), the rest loud (above 1).
pub(super) fn tiny_corpus(dir: &Path) -> Corpus {
    use qv_audio::store::{ShardWriter, Utt};
    let (mut shards, mut units, mut stems) = (vec![], vec![], vec![]);
    for (name, reciter, ayahs, lens) in [("a", "a", vec![1u16, 2, 3, 4, 5, 6], vec![300, 500, 200, 800, 400, 600]), ("t", "tlog", vec![1, 2, 2, 3], vec![250, 350, 300, 450])] {
        let stem = dir.join(name);
        let mut w = ShardWriter::create(&stem).unwrap();
        for (k, (&ayah, &n)) in ayahs.iter().zip(&lens).enumerate() {
            let feats: Vec<f32> = (0..n * N_MELS).map(|i| if i / N_MELS < n / 5 { -6.0 - 0.01 * (i % 7) as f32 } else { 1.0 + 0.1 * ((i + k) % 5) as f32 }).collect();
            w.push(Utt { reciter: reciter.into(), surah: 2, ayah_from: ayah, ayah_to: ayah, offset: 0, frames: 0, units: vec![] }, &feats).unwrap();
        }
        w.finish().unwrap();
        shards.push(Shard::open(&stem).unwrap());
        units.push(ayahs.iter().map(|&a| vec![a as u8, 10, 20 + a as u8]).collect::<Vec<_>>());
        stems.push(stem);
    }
    let train = (0..2).flat_map(|s| (0..shards[s].index.len()).map(move |u| (s, u))).collect();
    let words = shards.iter().map(|s| vec![3; s.index.len()]).collect();
    Corpus { shards, units, train, valid: vec![], stems, room_aug: 0.0, tempo: (1.0, 1.0), tempo_keep: 0.0, tempo_keep_words: 0, words, vtlp_inband: false, mic_noise: (0.0, 0.0, 0.0), noise_snr: (5.0, 30.0), mumble: 0.0, level_match: false, mixing: None, free_edges: vec!["tlog".into()], pause_blank: None, noise_bank: None, pack: pack::Pack::default(), switch: None }
}

/// FNV-1a over a batch: audio, lengths, targets, loss starts and clips.
pub(super) fn hash_batch(h: &mut u64, b: &Batch) {
    let mut eat = |bytes: &[u8]| bytes.iter().for_each(|&x| *h = (*h ^ x as u64).wrapping_mul(0x100_0000_01b3));
    b.feats.iter().for_each(|v| eat(&v.to_bits().to_le_bytes()));
    for i in 0..b.b {
        eat(&[b.lens[i], b.loss_from[i], b.free[i] as usize].map(|v| v as u64).map(u64::to_le_bytes).concat());
        eat(&b.targets[i]);
        b.clips[i].iter().for_each(|c| eat(&[c.frames.start, c.frames.end, c.units].map(|v| v as u64).map(u64::to_le_bytes).concat()));
    }
}

/// Round 2's recipe (pauses and breaths around one whole clip) through the seeded loader, augmented and not,
/// mixed and one reciter per batch: the hashes were recorded before the splicing paths were removed.
#[test]
fn batches_replay_round2() {
    let dir = std::env::temp_dir().join(format!("qv-golden-r2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = tiny_corpus(&dir);
    (c.room_aug, c.mumble, c.noise_snr, c.tempo, c.level_match, c.tempo_keep, c.tempo_keep_words, c.vtlp_inband, c.mic_noise) = (0.5, 0.15, (0.0, 30.0), (0.9, 1.1), true, 0.3, 5, true, (0.5, 10.0, 20.0));
    (c.free_edges, c.words, c.pause_blank) = (vec![], vec![vec![3, 8, 2, 7, 4, 9], vec![6, 2, 9, 4]], Some((1.0, 4)));
    c.mixing = Some(Mixing { edge_pause: (0.5, 300), breath: 0.5 });
    let norm = model_norm();
    let got: Vec<u64> = [0, 1]
        .iter()
        .map(|&k| {
            let (mut l, mut h) = (Loader::over(&c, &c.train, (0, k), 1600, Some(5), 0), 0xcbf2_9ce4_8422_2325u64);
            for j in 0..40 {
                let (g, items, _) = l.next_items().unwrap();
                hash_batch(&mut h, &l.build(g, &items, &norm, j % 4 != 3));
            }
            h
        })
        .collect();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(got, [0x7942832500d3e4ad, 0x9a0b06e7989f153f], "{got:#x?}");
}

/// Feature-frame spans of an item's pre pause, gap and post pause.
fn pause_spans(c: &Corpus, it: &Item) -> [Range<usize>; 3] {
    let total = c.item_frames(it);
    let gap = total - it.post - c.frames(it.key) - it.gap;
    [0..it.pre, gap..gap + it.gap, total - it.post..total]
}

#[test]
fn planned_items_are_built_as_planned() {
    let dir = std::env::temp_dir().join(format!("qv-plan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = tiny_corpus(&dir);
    c.mixing = Some(Mixing { edge_pause: (0.5, 30), ..Default::default() });
    c.pause_blank = Some((1.0, 4));
    let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
    let mut rng = Rng(5);
    // [tails, wholes, edge-paused] per shard, batches of more than one item, frames asked to be blank.
    let (mut kinds, mut shared, mut blank) = ([[0; 3]; 2], 0, [0; 2]);
    for _ in 0..20 {
        for items in c.batches(&c.train, 1600, &mut rng) {
            // Bucketed on whole lengths, the padded batch stays in budget (on clip lengths alone,
            // prefixed items overflow it).
            let longest = items.iter().map(|it| c.item_frames(it)).max().unwrap();
            assert!(items.len() == 1 || longest * items.len() <= 1600);
            shared += (items.len() > 1) as usize;
            let b = c.make_batch(&items, &norm, None);
            for (i, it) in items.iter().enumerate() {
                let (s, u) = it.key;
                let rows = |a: usize, z: usize| &b.feats[(i * b.t + a) * N_MELS..(i * b.t + z) * N_MELS];
                let cur = c.normalized(it.key, &norm);
                let start = b.lens[i] - it.post - cur.len() / N_MELS;
                let n = qv_model_frames(b.lens[i]);
                assert_eq!((b.lens[i], b.free[i]), (c.item_frames(it), s == 1));
                assert_eq!(rows(start, start + cur.len() / N_MELS), &cur[..]);
                let mut first = cur.clone();
                let units: Vec<usize> = match it.prefix {
                    Some(Prefix::Tail { utt, frames }) => {
                        kinds[s][0] += 1;
                        let prev = c.normalized((s, utt), &norm);
                        assert_eq!(rows(0, frames), &prev[prev.len() - frames * N_MELS..]);
                        assert_eq!((b.loss_from[i], &b.targets[i], it.pre), (frames.div_ceil(4), &c.units[s][u], 0));
                        assert_eq!(c.shards[s].index[utt].ayah_to + 1, c.shards[s].index[u].ayah_from);
                        vec![3]
                    }
                    Some(Prefix::Whole(p)) => {
                        kinds[s][1] += 1;
                        first = c.normalized((s, p), &norm);
                        assert_eq!(rows(it.pre, it.pre + first.len() / N_MELS), &first[..]);
                        assert_eq!(b.loss_from[i], 0);
                        assert_eq!(b.targets[i], [&c.units[s][p][..], &c.units[s][u][..]].concat());
                        vec![3, 3]
                    }
                    None => {
                        assert_eq!((b.loss_from[i], &b.targets[i], it.gap), (0, &c.units[s][u], 0));
                        vec![3]
                    }
                    Some(Prefix::Switch(_)) => unreachable!("no --switch here"),
                };
                kinds[s][2] += (it.pre + it.post > 0) as usize;
                // Pauses are rows of the silence of the clip next to them: the first clip's
                // before it, the utterance's after the prefix and at the end.
                let pauses = pause_spans(&c, it);
                for (span, clip) in pauses.iter().zip([&first, &cur, &cur]) {
                    let silence: Vec<&[f32]> = clip.chunks(N_MELS).take(clip.len() / N_MELS / 5).collect();
                    assert!(rows(span.start, span.end).chunks(N_MELS).all(|r| silence.contains(&r)));
                }
                // A strict item is aligned in one piece; a free-edge item clip by clip, and a model
                // frame is left to blank exactly when its input window lies inside a pause.
                let clips = &b.clips[i];
                if s == 0 {
                    assert_eq!(clips, &[Clip { frames: b.loss_from[i]..n, units: 3 * units.len() }]);
                    // Beside it, the frames whose window lies inside a pause are asked to be blank, but for the
                    // first 4 after a labelled clip (the gap after a whole prefix, the post pause).
                    let after = [false, matches!(it.prefix, Some(Prefix::Whole(_))), true];
                    let want: Vec<usize> = (b.loss_from[i]..n).filter(|&k| pauses.iter().zip(after).any(|(p, a)| p.start <= 4 * k && 4 * k + 7 <= p.end && (!a || k >= p.start.div_ceil(4) + 4))).collect();
                    assert_eq!(b.blank[i].iter().flat_map(|r| r.clone()).collect::<Vec<_>>(), want, "{it:?}");
                    blank[0] += want.len();
                } else {
                    assert!(b.blank[i].is_empty());
                    assert_eq!(clips.iter().map(|cl| cl.units).collect::<Vec<_>>(), units);
                    for k in b.loss_from[i]..n {
                        let in_pause = pauses.iter().any(|p| p.start <= 4 * k && 4 * k + 7 <= p.end);
                        assert_eq!(clips.iter().any(|cl| cl.frames.contains(&k)), !in_pause, "{it:?} frame {k}");
                    }
                }
            }
        }
    }
    assert!(kinds.iter().all(|k| k[0] + k[1] == 0 && k[2] > 0) && shared > 0 && blank[0] > 0, "{kinds:?} {shared} {blank:?}");
    // Augmented, the tempo change moves the start of the labelled part and the pauses with the audio.
    c.tempo = (0.8, 1.25);
    let mut aug = Rng(9);
    for items in c.batches(&c.train, 1600, &mut rng) {
        let b = c.make_batch(&items, &norm, Some(&mut aug));
        for (i, it) in items.iter().enumerate() {
            let (total, from) = (c.item_frames(it) as f32, (b.loss_from[i] * 4) as f32);
            let tail = match it.prefix {
                Some(Prefix::Tail { frames, .. }) => frames as f32,
                _ => 0.0,
            };
            assert!(b.lens[i] as f32 >= total / 1.25 - 1.0 && b.lens[i] as f32 <= total / 0.8 + 1.0);
            assert!(from >= tail / 1.25 && from <= tail / 0.8 + 4.0);
            let n = qv_model_frames(b.lens[i]);
            let clips = &b.clips[i];
            assert_eq!(clips.iter().map(|cl| cl.units).sum::<usize>(), b.targets[i].len());
            assert!(clips.iter().all(|cl| cl.frames.len() >= cl.units * 12 / 10 + 2 && cl.frames.start >= b.loss_from[i] && cl.frames.end <= n));
            assert!(clips.windows(2).all(|w| w[0].frames.end <= w[1].frames.start));
            // Blank frames hear only a pause, at the rate the length gives away (to within a frame).
            let rate = total / b.lens[i] as f32;
            let strict = b.blank[i].iter().flat_map(|r| r.clone());
            blank[1] += strict.clone().count();
            for k in (b.loss_from[i]..n).filter(|k| !clips.iter().any(|cl| cl.frames.contains(k))).chain(strict) {
                let (lo, hi) = (4.0 * k as f32 * rate, (4 * k + 6) as f32 * rate);
                assert!(pause_spans(&c, it).iter().any(|p| lo >= p.start as f32 - 1.5 && hi <= p.end as f32 + 0.5), "{it:?} frame {k}");
            }
        }
    }
    assert!(blank[1] > 0);
    // The onset metric: each validation ayah after its predecessor's last 3 s and a pause.
    c.valid = (0..6).map(|u| (0, u)).collect();
    for gap in [0, ONSET_PAUSE] {
        let onsets = c.onset_items(100, gap);
        let b = c.make_batch(&onsets, &norm, None);
        assert_eq!(onsets.len(), 5);
        for (i, it) in onsets.iter().enumerate() {
            let Some(Prefix::Tail { utt, frames }) = it.prefix else { panic!("{it:?}") };
            assert_eq!((utt + 1, frames, it.gap), (it.key.1, c.frames((0, utt)).min(ONSET_TAIL), gap));
            assert_eq!((b.lens[i], b.loss_from[i]), (frames + gap + c.frames(it.key), frames.div_ceil(4)));
            assert!(b.feats[(i * b.t + frames) * N_MELS..(i * b.t + frames + gap) * N_MELS].iter().all(|v| *v < -5.9));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With --pause-blank a strict item's pauses are blank ranges at any tempo (planned tails, whole pairs, pre
/// and post pauses at 0.8x, 1.0x and 2.0x): every frame's input window (4k..4k+7 through the stretch) lies
/// inside a pause and hears no clip, the frames of a pause after a labelled clip start M frames after the
/// first that no longer hears it, and every other frame a pause owns is in a range.
#[test]
fn strict_pauses_are_blank_ranges() {
    let dir = std::env::temp_dir().join(format!("qv-blank-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = tiny_corpus(&dir);
    let skip = 4;
    (c.free_edges, c.pause_blank) = (vec![], Some((1.0, skip)));
    let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
    let items = [
        Item { key: (0, 2), prefix: Some(Prefix::Tail { utt: 1, frames: 121 }), gap: 90, pre: 0, post: 70 },
        Item { key: (0, 2), prefix: Some(Prefix::Whole(1)), gap: 61, pre: 33, post: 45 },
        Item { key: (0, 3), prefix: None, gap: 0, pre: 57, post: 101 },
        Item { key: (0, 4), prefix: Some(Prefix::Whole(3)), gap: 9, pre: 3, post: 6 },
    ];
    let mut ranges = 0;
    for it in &items {
        let mut target = c.units[0][it.key.1].clone();
        let (x, layout) = c.assemble(it, c.normalized(it.key, &norm), &mut target, &norm, &mut Rng(1));
        let len = x.len() / N_MELS;
        // Input-frame spans: pauses (and whether a labelled clip ends where they start) and clips.
        let pauses: Vec<(Range<usize>, bool)> = layout.parts.iter().enumerate().filter(|(_, p)| p.1.is_none()).map(|(j, p)| (p.0.clone(), j > 0 && layout.parts[j - 1].1.is_some())).collect();
        let clips: Vec<Range<usize>> = layout.parts.iter().filter(|p| p.1.is_some()).map(|p| p.0.clone()).chain(std::iter::once(0..layout.unlabelled)).collect();
        for rate in [0.8f32, 1.0, 2.0] {
            let m = (len as f32 / rate).floor() as usize;
            let n = qv_model_frames(m);
            let (from, _) = layout.model_frames(rate, n, false);
            let blank = layout.blank(rate, n, from, skip);
            ranges += blank.len();
            // The input frames model frame k hears through the stretch (`tempo`: frame j reads j·rate and the
            // next frame when it is weighted).
            let window = |k: usize| {
                let (a, z) = ((4 * k) as f32 * rate, (4 * k + 6) as f32 * rate);
                a as usize..(if z.fract() > 1e-3 { z as usize + 2 } else { z as usize + 1 }).min(len)
            };
            let owned = |k: usize, p: &Range<usize>| p.start <= window(k).start && window(k).end <= p.end;
            let frames: Vec<usize> = blank.iter().flat_map(|r| r.clone()).collect();
            assert!(blank.iter().all(|r| !r.is_empty()) && frames.windows(2).all(|w| w[0] < w[1]) && frames.iter().all(|&k| k >= from && k < n));
            for &k in &frames {
                let w = window(k);
                let (p, after) = pauses.iter().find(|(p, _)| owned(k, p)).unwrap_or_else(|| panic!("{it:?} at {rate}: frame {k} ({w:?}) is in no pause"));
                assert!(clips.iter().all(|cl| cl.end <= w.start || w.end <= cl.start), "{it:?} at {rate}: frame {k} hears a clip");
                if *after {
                    let first = (0..n).find(|&j| window(j).start >= p.start).unwrap();
                    assert!(k >= first + skip, "{it:?} at {rate}: frame {k}, {} after the clip", k - first);
                }
            }
            // At rates the stretch reads exactly, the ranges are every frame a pause owns past the skip.
            if rate != 0.8 {
                let want: Vec<usize> = (from..n)
                    .filter(|&k| pauses.iter().any(|(p, after)| owned(k, p) && (!after || k >= (0..n).find(|&j| window(j).start >= p.start).unwrap() + skip)))
                    .collect();
                assert_eq!(frames, want, "{it:?} at {rate}");
            }
        }
    }
    assert!(ranges >= 15, "{ranges} ranges");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A breath's rows: the mean spectrum rises 6 dB/oct to the peak and falls 3 dB/oct above it, the front
/// end's band edge kept; the 1.2-3.4 kHz power is the one asked for; the envelope is a raised cosine in and
/// out, shortened together to fit (the same noise drawn without one, divided out); no bin holds one value.
#[test]
fn breath_rows_are_shaped() {
    let (voiced, top) = (bins(1200.0, 3400.0), band_top());
    let nearest = |f: f32| (0..top).min_by(|&a, &b| (mel_hz(a) - f).abs().total_cmp(&(mel_hz(b) - f).abs())).unwrap();
    for (k, peak) in [1000.0f32, 1700.0, 2500.0].into_iter().enumerate() {
        let n = 1500;
        let rows = breath_rows(n, peak, 0, 0, 2.0, &mut Rng(17 + k as u64));
        let band = rows.chunks(N_MELS).map(|r| r[voiced.clone()].iter().sum::<f32>()).sum::<f32>() / n as f32;
        assert!((band / 2.0 - 1.0).abs() < 1e-3, "band power {band}");
        let mean: Vec<f32> = (0..N_MELS).map(|b| rows.iter().skip(b).step_by(N_MELS).sum::<f32>() / n as f32).collect();
        let at = |f: f32| mean[nearest(f) - 1..=nearest(f) + 1].iter().sum::<f32>() / 3.0;
        let db = |a: f32, b: f32| 10.0 * (a / b).log10();
        let (down, up) = (db(at(peak), at(peak / 2.0)), db(at(peak), at(peak * 2.0)));
        assert!((5.0..7.0).contains(&down) && (2.0..4.0).contains(&up), "peak {peak}: {down:.2} dB over the octave below, {up:.2} over the one above");
        let argmax = (0..top).max_by(|&a, &b| mean[a].total_cmp(&mean[b])).unwrap();
        assert!((mel_hz(argmax) / peak - 1.0).abs() < 0.15, "peak {peak} at {}", mel_hz(argmax));
        assert!((top + 1..N_MELS).all(|b| db(mean[b], mean[top - 1]) < -20.0), "{:?}", (top..N_MELS).map(|b| db(mean[b], mean[top - 1])).collect::<Vec<_>>());
    }
    for (n, attack, decay) in [(60, 10, 20), (25, 15, 25)] {
        let flat = breath_rows(n, 1500.0, 0, 0, 1.0, &mut Rng(5));
        let shaped = breath_rows(n, 1500.0, attack, decay, 1.0, &mut Rng(5));
        let env: Vec<f32> = flat.chunks(N_MELS).zip(shaped.chunks(N_MELS)).map(|(f, s)| s[20] / f[20]).collect();
        let (a, e) = if attack + decay > n { (attack * n / (attack + decay), decay * n / (attack + decay)) } else { (attack, decay) };
        let rise = |k: f32, of: usize| 0.5 - 0.5 * (std::f32::consts::PI * k / of as f32).cos();
        for (t, v) in env.iter().enumerate() {
            let want = if t < a { rise(t as f32 + 0.5, a) } else if t >= n - e { rise((n - t) as f32 - 0.5, e) } else { 1.0 };
            assert!((v - want).abs() < 1e-4, "{n} frames, {attack}/{decay}: frame {t} at {v}, want {want}");
        }
        assert!(env[0] < 0.05 && env[n - 1] < 0.05 && env.iter().cloned().fold(0.0, f32::max) > 0.95);
        for b in 0..top {
            let v: Vec<f32> = flat.iter().skip(b).step_by(N_MELS).copied().collect();
            assert!(v.iter().cloned().fold(0.0, f32::max) > 1.5 * v.iter().cloned().fold(f32::MAX, f32::min), "bin {b} is flat");
        }
    }
}

/// `breathe` in planned items: with probability p a breath in the gap after a prefix and in the post pause,
/// never in a pre pause; the first 0.1-0.6 s after the speech before it, 0.25-0.9 s and inside its pause;
/// a quarter of the gaps of 1.5 s or more get a second, 0.25-0.5 s, in their last 0.5 s; its 1.2-3.4 kHz
/// power 6-22 dB under the clip's speech where its envelope is whole, its spectrum's peak near the one
/// drawn in 1.0-2.5 kHz; every other row untouched, and no bin of a breath held at one value. In batches,
/// only augmented ones.
#[test]
fn breaths_are_placed_in_pauses() {
    let dir = std::env::temp_dir().join(format!("qv-breath-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = tiny_corpus(&dir);
    let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
    let items = [
        Item { key: (0, 2), prefix: Some(Prefix::Tail { utt: 1, frames: 120 }), gap: 200, pre: 0, post: 150 },
        Item { key: (0, 2), prefix: Some(Prefix::Whole(1)), gap: 240, pre: 80, post: 120 },
        Item { key: (0, 3), prefix: None, gap: 0, pre: 60, post: 200 },
        Item { key: (0, 4), prefix: Some(Prefix::Tail { utt: 3, frames: 90 }), gap: 30, pre: 0, post: 34 },
    ];
    let (voiced, top) = (bins(1200.0, 3400.0), band_top());
    let mut rng = Rng(23);
    // Pauses a breath fits in and the first breaths they got; gaps of 1.5 s or more with a first breath and
    // the second breaths among them.
    let (mut fit, mut first, mut long, mut second) = (0, 0, 0, 0);
    for round in 0..300 {
        for it in &items {
            let mut target = c.units[0][it.key.1].clone();
            let (x, layout) = c.assemble(it, c.normalized(it.key, &norm), &mut target, &norm, &mut Rng(round + 1));
            let mut y = x.clone();
            let placed = breathe(&mut y, &layout, it.prefix.is_some(), 0.5, &norm, &mut rng);
            let row = |v: &[f32], t: usize| v[t * N_MELS..(t + 1) * N_MELS].to_vec();
            let changed: Vec<usize> = (0..x.len() / N_MELS).filter(|&t| row(&x, t) != row(&y, t)).collect();
            assert_eq!(changed, placed.iter().flat_map(|b| b.start..b.start + b.len).collect::<Vec<_>>(), "{it:?}");
            let k = layout.parts.len();
            let (gap, post) = (layout.parts[k - 3].0.clone(), layout.parts[k - 1].0.clone());
            let cur = &layout.parts[k - 2].0;
            let speech = speech_band(&x[cur.start * N_MELS..cur.end * N_MELS], &norm);
            let pauses = [it.prefix.is_some().then_some(gap.clone()), Some(post.clone())];
            fit += pauses.iter().flatten().filter(|p| p.len() >= 35).count();
            for (j, b) in placed.iter().enumerate() {
                let pause = pauses.iter().flatten().find(|p| p.start <= b.start && b.start + b.len <= p.end).unwrap_or_else(|| panic!("{it:?}: {b:?} is in no gap or post pause"));
                let is_first = j == 0 || placed[j - 1].start < pause.start;
                if is_first {
                    first += 1;
                    assert!((10..=60).contains(&(b.start - pause.start)) && (25..=90).contains(&b.len), "{it:?}: {b:?}");
                    long += (*pause == gap && gap.len() >= 150) as usize;
                } else {
                    second += 1;
                    assert!(*pause == gap && b.start + 50 >= gap.end && (25..=50).contains(&b.len) && b.start >= placed[j - 1].start + placed[j - 1].len, "{it:?}: {b:?}");
                }
                assert!((1000.0..=2500.0).contains(&b.peak) && (6.0..=22.0).contains(&b.below), "{b:?}");
                // What the breath added, row by row, in power.
                let added: Vec<Vec<f32>> = (b.start..b.start + b.len).map(|t| row(&y, t).iter().zip(row(&x, t)).map(|(p, q)| p.exp() - q.exp()).collect()).collect();
                let level = added.iter().map(|r| r[voiced.clone()].iter().sum::<f32>()).fold(0.0, f32::max);
                let db = 10.0 * (level / speech).log10();
                assert!(db <= -b.below + 3.0 && db >= -b.below - 3.0, "{b:?}: loudest row {db:.1} dB under the speech");
                let mean: Vec<f32> = (0..top).map(|f| added.iter().map(|r| r[f]).sum::<f32>()).collect();
                let smooth: Vec<f32> = (2..top - 2).map(|f| mean[f - 2..=f + 2].iter().sum()).collect();
                let argmax = 2 + (0..smooth.len()).max_by(|&p, &q| smooth[p].total_cmp(&smooth[q])).unwrap();
                assert!((mel_hz(argmax) / b.peak).log2().abs() < 0.6, "{b:?}: peak at {} Hz", mel_hz(argmax));
                for f in 0..top {
                    let mut v: Vec<u32> = (b.start..b.start + b.len).map(|t| y[t * N_MELS + f].to_bits()).collect();
                    v.sort_unstable();
                    let held = v.chunk_by(|p, q| p == q).map(|r| r.len()).max().unwrap();
                    assert!(held * 4 <= b.len, "{b:?}: bin {f} held at one value in {held} frames");
                }
            }
        }
    }
    assert!((0.4..0.6).contains(&(first as f32 / fit as f32)) && (0.17..0.33).contains(&(second as f32 / long as f32)), "{first} first breaths of {fit} pauses, {second} second of {long}");
    // In batches: augmented only.
    c.mixing = Some(Mixing { edge_pause: (1.0, 300), breath: 1.0 });
    let plan = c.batches(&c.train, 3000, &mut Rng(4));
    let mut aug = Rng(6);
    let (mut plain, mut breathed) = (0, 0);
    for items in &plan {
        plain += c.make_batch(items, &norm, None).breaths.iter().sum::<usize>();
        breathed += c.make_batch(items, &norm, Some(&mut aug)).breaths.iter().sum::<usize>();
    }
    assert!(plain == 0 && breathed > 0, "{plain} {breathed}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn pauses_are_stretches_of_silence() {
    let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
    let row = |v: f32| vec![v; N_MELS];
    // 30 loud frames, 12 frames of silence (k-th at -6 - k/100), then 30 loud frames of which
    // every third is quieter still but alone.
    let mut x: Vec<f32> = (0..30).flat_map(|_| row(1.0)).collect();
    x.extend((0..12).flat_map(|k| row(-6.0 - k as f32 / 100.0)));
    x.extend((0..30).flat_map(|k| row(if k % 3 == 1 { -7.0 } else { 1.0 })));
    let silence = Silence::of(&x, &norm);
    let mut rng = Rng(3);
    for frames in [5, 12, 40] {
        let mut out = Vec::new();
        silence.pause(frames, &mut rng, &mut out);
        let k: Vec<i32> = out.chunks(N_MELS).map(|r| ((-6.0 - r[0]) * 100.0).round() as i32).collect();
        // Rows of the stretch in order, turning back at its ends.
        assert!(k.len() == frames && k.iter().all(|k| (0..12).contains(k)) && k.windows(2).all(|w| (w[0] - w[1]).abs() == 1), "{k:?}");
    }
    // Without 10 frames of silence in a row: the quietest frame, jittered.
    let short: Vec<f32> = x[..30 * N_MELS].iter().chain(&x[42 * N_MELS..]).copied().collect();
    let mut out = Vec::new();
    Silence::of(&short, &norm).pause(20, &mut rng, &mut out);
    assert!(out.len() == 20 * N_MELS && out.iter().all(|v| (v + 7.0).abs() <= 0.05));
}

/// One draw per utterance: with no share kept the rate is today's to the bit, with half kept it is
/// exactly 1.0 below the half and spread over the whole range above it.
#[test]
fn tempo_keep_takes_one_draw() {
    let (lo, hi) = (0.8f32, 2.0f32);
    let mut rng = Rng(5);
    let (mut kept, mut low, mut high) = (0, f32::MAX, f32::MIN);
    for _ in 0..10_000 {
        let mut after = Rng(rng.0);
        let u = after.f();
        let mut today = Rng(rng.0);
        assert_eq!(tempo_rate((lo, hi), 0.0, &mut today).to_bits(), (lo + (hi - lo) * u).to_bits());
        let r = tempo_rate((lo, hi), 0.5, &mut rng);
        assert!(today.0 == after.0 && rng.0 == after.0);
        if u < 0.5 {
            assert_eq!(r, 1.0);
            kept += 1;
        } else {
            assert!((lo..=hi).contains(&r));
            (low, high) = (low.min(r), high.max(r));
        }
    }
    assert!((4800..5200).contains(&kept) && low < lo + 0.01 && high > hi - 0.01, "{kept} {low} {high}");
}

/// An item whose first labelled utterance has up to N words and nothing before it (a surah opening,
/// alone or as the whole prefix of its ayah 2) stays at 1.0x for any draw; after a heard tail, or
/// with N = 0 or under its word count, it is stretched.
#[test]
fn short_openings_keep_their_pace() {
    let dir = std::env::temp_dir().join(format!("qv-keep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = tiny_corpus(&dir);
    c.mixing = Some(Mixing::default());
    c.tempo = (1.2, 2.0);
    let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
    let plain = Item::plain((0, 2));
    let after = Item { key: (0, 2), prefix: Some(Prefix::Tail { utt: 1, frames: 100 }), gap: 30, pre: 0, post: 0 };
    let pair = Item { prefix: Some(Prefix::Whole(1)), ..after };
    let mut rng = Rng(4);
    // Every utterance of the tiny corpus has 3 words.
    for (n, item, kept) in [(5, plain, true), (3, plain, true), (5, pair, true), (5, after, false), (2, plain, false), (2, pair, false), (0, plain, false)] {
        c.tempo_keep_words = n;
        for _ in 0..20 {
            let b = c.make_batch(&[item], &norm, Some(&mut rng));
            let full = c.item_frames(&item);
            assert!(if kept { b.lens[0] == full } else { b.lens[0] as f32 <= full as f32 / 1.2 }, "N {n} {item:?}: {} of {full}", b.lens[0]);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `vtlp` before `inband`.
fn vtlp_whole_axis(x: &mut [f32], alpha: f32) {
    let mut row = [0f32; N_MELS];
    for frame in x.chunks_mut(N_MELS) {
        for (f, r) in row.iter_mut().enumerate() {
            let p = (f as f32 * alpha).min((N_MELS - 1) as f32);
            let i = p as usize;
            let k = (i + 1).min(N_MELS - 1);
            let w = p - i as f32;
            *r = frame[i] * (1.0 - w) + frame[k] * w;
        }
        frame.copy_from_slice(&row);
    }
}

#[test]
fn vtlp_inband_reads_under_the_band_limit() {
    let mut rng = Rng(12);
    let top = band_top();
    let x: Vec<f32> = (0..50 * N_MELS).map(|i| if i % N_MELS >= top { 100.0 } else { 2.0 * rng.f() - 1.0 }).collect();
    let mut y = x.clone();
    vtlp(&mut y, 1.12, true);
    for (a, b) in x.chunks(N_MELS).zip(y.chunks(N_MELS)) {
        let max = a[..top].iter().cloned().fold(f32::MIN, f32::max);
        assert!(b[..top].iter().all(|v| *v <= max) && b[top..] == a[top..]);
    }
    // Off, it is the whole-axis warp to the bit.
    for alpha in [0.88, 0.97, 1.0, 1.05, 1.12] {
        let (mut old, mut new) = (x.clone(), x.clone());
        vtlp_whole_axis(&mut old, alpha);
        vtlp(&mut new, alpha, false);
        assert!(old.iter().zip(&new).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

/// A norm like the trained models': the bins above 5.9 kHz sit at the fbank's floor with a tiny spread.
pub(super) fn model_norm() -> (Vec<f32>, Vec<f32>) {
    let top = band_top();
    ((0..N_MELS).map(|b| if b < top { -4.0 - 0.02 * b as f32 } else { -15.0 }).collect(), (0..N_MELS).map(|b| if b < top { 4.0 } else { 0.45 }).collect())
}

/// A level-matched studio clip of `n` frames: 0.4 s of speech at about `level` (raw log-mel, tilted
/// 2 nats down over the band), 0.2 s of pause 9 nats below, the bins above 5.9 kHz at the floor.
pub(super) fn studio_clip(n: usize, level: f32, norm: &(Vec<f32>, Vec<f32>), rng: &mut Rng) -> Vec<f32> {
    let top = band_top();
    let raw: Vec<f32> = (0..n * N_MELS)
        .map(|i| match (i / N_MELS, i % N_MELS) {
            (_, b) if b >= top => f32::EPSILON.ln() + 0.01 * rng.f(),
            (t, b) => level - 2.0 * b as f32 / top as f32 - if t % 60 < 40 { 0.0 } else { 9.0 } + 0.5 * rng.f(),
        })
        .collect();
    let shift = match_shift(raw.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32).collect());
    raw.iter().enumerate().map(|(i, v)| (v + shift - norm.0[i % N_MELS]) / norm.1[i % N_MELS]).collect()
}

/// Voice-band (150-3000 Hz) level per frame in dB, from normalized features.
fn voice_db(x: &[f32], norm: &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
    power(x, norm).chunks(N_MELS).map(|r| 10.0 * (r[5..53].iter().sum::<f32>() / 48.0).log10()).collect()
}

/// The whole-axis warp reads the floor bins of a quiet studio clip, far above their mean once level-
/// matched, as loud speech in 4.8-5.9 kHz; `room_augment` then sets its noise by them and buries the
/// clip under a wall at +3 (voice-band p10 and p95 within 6 dB). Warped in band, no clip is a wall.
#[test]
fn vtlp_inband_leaves_no_walls() {
    let norm = model_norm();
    let mut walls = [0; 2];
    for (inband, walls) in [true, false].into_iter().zip(&mut walls) {
        let mut rng = Rng(31);
        for _ in 0..200 {
            let mut x = studio_clip(300, -9.0 + 10.0 * rng.f(), &norm, &mut rng);
            vtlp(&mut x, 1.12, inband);
            room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.15);
            let mut v = voice_db(&x, &norm);
            v.sort_by(f32::total_cmp);
            *walls += (v[v.len() * 95 / 100] - v[v.len() / 10] < 6.0) as usize;
        }
    }
    println!("walls of 200: {} in band, {} whole axis", walls[0], walls[1]);
    assert!(walls[0] == 0 && walls[1] > 0, "{walls:?}");
}

/// Pearson correlation of two series.
fn corr(a: &[f32], b: &[f32]) -> f32 {
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let (ma, mb) = (mean(a), mean(b));
    let cov = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f32>();
    cov / (a.iter().map(|x| (x - ma).powi(2)).sum::<f32>() * b.iter().map(|y| (y - mb).powi(2)).sum::<f32>()).sqrt()
}

/// Noise made as a waveform and passed through the front end is a recording's: pink has about 1% of
/// its power under 500 Hz and most of it over 3.4 kHz, the first bin above the band limit 10-17 dB
/// under the last but two below it and the rest 25 dB or more; a low band varies from frame to frame
/// by over 0.7 of its mean (`room_augment`'s jitter: 0.23), with the next band but hardly with the
/// next frame. Every kind is finite and positive.
#[test]
fn noise_rows_are_a_recordings() {
    let mut rng = Rng(21);
    let n = 3000;
    let rows = fbank_power(&noise_wave(0, 0.0, 0.0, (n - 1) * 160 + 528, &mut rng));
    let bin = |b: usize| rows.iter().skip(b).step_by(N_MELS).copied().collect::<Vec<f32>>();
    let means: Vec<f32> = (0..N_MELS).map(|b| bin(b).iter().sum::<f32>() / n as f32).collect();
    let share = |r: Range<usize>| means[r].iter().sum::<f32>() / means.iter().sum::<f32>();
    let (low, high) = (share(bins(0.0, 500.0)), share(bins(3400.0, 9000.0)));
    assert!((0.005..0.02).contains(&low) && high > 0.5, "{low} {high}");
    let (top, db) = (band_top(), |a: usize, b: usize| 10.0 * (means[a] / means[b]).log10());
    assert!((-17.0..-10.0).contains(&db(top, top - 3)) && (top + 1..N_MELS).all(|b| db(b, top - 3) < -25.0), "{:?}", (top..N_MELS).map(|b| db(b, top - 3)).collect::<Vec<_>>());
    let low = bin(10);
    let mean = low.iter().sum::<f32>() / n as f32;
    let cv = (low.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32).sqrt() / mean;
    let (bands, frames) = (corr(&bin(20), &bin(21)), corr(&bin(20)[1..], &bin(20)[..n - 1]));
    assert!(cv > 0.7 && bands > 0.3 && frames < 0.3, "cv {cv}, next band {bands}, next frame {frames}");
    for kind in 0..5 {
        assert!(fbank_power(&noise_wave(kind, 800.0, 50.0, 99 * 160 + 528, &mut rng)).iter().all(|v| v.is_finite() && *v > 0.0), "kind {kind}");
    }
}

/// `mic_noise` brings an utterance to the contrast asked for and only adds power; one already under
/// it is left nearly as it was, and through a device with a cutoff the bins from it up are kept.
#[test]
fn mic_noise_reaches_its_contrast() {
    let norm = model_norm();
    let mut rng = Rng(8);
    let of = |x: &[f32]| contrast(&power(x, &norm), &vec![0.0; x.len()], 0.0);
    for target in [5.0, 7.8, 15.0, 25.0] {
        let clean = studio_clip(600, -4.0 + 4.0 * rng.f(), &norm, &mut rng);
        let mut x = clean.clone();
        mic_noise(&mut x, &norm, &mut rng, target, None, None);
        assert!((of(&x) - target).abs() < 0.3, "asked {target} dB, got {} (clean {})", of(&x), of(&clean));
        assert!(x.iter().zip(&clean).all(|(a, b)| a.is_finite() && *a > b - 1e-3));
        let mut y = x.clone();
        mic_noise(&mut y, &norm, &mut rng, target + 5.0, None, None);
        assert!((of(&y) - of(&x)).abs() < 0.3, "{target} + 5 dB on {target}: {}", of(&y));
    }
    let clean = studio_clip(600, -2.0, &norm, &mut rng);
    let mut x = clean.clone();
    mic_noise(&mut x, &norm, &mut rng, 5.0, Some(&([0.0; N_MELS], 50)), None);
    assert!(x.chunks(N_MELS).zip(clean.chunks(N_MELS)).all(|(a, b)| a[50..].iter().zip(&b[50..]).all(|(p, q)| (p - q).abs() < 1e-3)));
    assert!(x.chunks(N_MELS).zip(clean.chunks(N_MELS)).any(|(a, b)| a[30] > b[30] + 0.1));
}

/// A clip that got noise is level-matched again: the louder half of its frames back at -3.64.
#[test]
fn noised_clips_are_level_matched_again() {
    let norm = model_norm();
    let mut rng = Rng(8);
    let louder = |x: &[f32]| -3.64 - match_shift(raw_level(x, &norm));
    for (target, rise) in [(5.0, 0.1), (15.0, 0.01), (25.0, 0.001)] {
        let mut x = studio_clip(300, -2.0, &norm, &mut rng);
        assert!((louder(&x) + 3.64).abs() < 0.01);
        mic_noise(&mut x, &norm, &mut rng, target, None, None);
        assert!(louder(&x) > -3.64 + rise, "{target} dB: {}", louder(&x));
        relevel(&mut x, &norm);
        assert!((louder(&x) + 3.64).abs() < 0.01, "{target} dB: {}", louder(&x));
    }
}

/// Seeded, the batches from a start at k are the tail of those from 0, across epochs; unseeded they
/// are the batches of the loader before `Loader`: one stream that plans and augments, from a stream
/// keyed by the start.
#[test]
fn seeded_batches_resume_where_they_stopped() {
    let dir = std::env::temp_dir().join(format!("qv-loader-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = tiny_corpus(&dir);
    (c.room_aug, c.mumble, c.noise_snr, c.tempo, c.level_match, c.tempo_keep, c.vtlp_inband, c.mic_noise) = (0.5, 0.15, (0.0, 30.0), (0.8, 2.0), true, 0.5, true, (0.5, 5.0, 25.0));
    c.mixing = Some(Mixing { edge_pause: (0.5, 100), ..Default::default() });
    let norm = model_norm();
    let hash = |b: &Batch| {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        hash_batch(&mut h, b);
        h
    };
    let run = |seed: Option<u64>, start: usize, n: usize| -> Vec<(usize, u64)> {
        let mut l = Loader::new(&c, 1600, seed, start);
        (0..n).map(|_| l.next_items().map(|(g, items, _)| (g, hash(&l.build(g, &items, &norm, true)))).unwrap()).collect()
    };
    let all = run(Some(5), 0, 16);
    assert!(all.iter().enumerate().all(|(i, (g, _))| *g == i));
    let mut first = Loader::new(&c, 1600, Some(5), 0);
    first.next_items();
    let epoch = first.plan().len();
    assert!(epoch + 2 < 16, "{epoch} batches per epoch");
    for k in [1, epoch - 1, epoch, epoch + 1] {
        assert_eq!(run(Some(5), k, 16 - k), all[k..], "start {k}");
    }
    assert_ne!(run(Some(6), 0, 16), all);
    for start in [0, 3] {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ start as u64);
        let mut want = Vec::new();
        while want.len() < 16 {
            for items in c.batches(&c.train, 1600, &mut rng) {
                want.push((start + want.len(), hash(&c.make_batch(&items, &norm, Some(&mut rng)))));
            }
        }
        want.truncate(16);
        assert_eq!(run(None, start, 16), want, "unseeded from {start}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Debug on real features: `cargo test --release -p qv room_real -- --ignored --nocapture`.
#[test]
#[ignore]
fn room_real() {
    let norm: (Vec<f32>, Vec<f32>) = serde_json::from_reader(std::fs::File::open("../../runs/v5/norm.json").unwrap()).unwrap();
    let mut rng = Rng(11);
    let (mut worst, mut bad) = (0f32, 0);
    for dir in ["feats", "feats-site", "feats-zaib"] {
        for e in std::fs::read_dir(format!("../../data/{dir}")).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "json")) {
            let shard = Shard::open(&e.path().with_extension("")).unwrap();
            for u in shard.index.iter().step_by(shard.index.len() / 60 + 1) {
                let raw = shard.feats(u);
                let clean: Vec<f32> = raw.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v.to_f32() - norm.0[i]) / norm.1[i])).collect();
                let mut x = clean.clone();
                room_augment(&mut x, &norm, &mut rng, (5.0, 30.0), 0.5);
                let nonfinite = x.iter().filter(|v| !v.is_finite()).count();
                let d = x.iter().zip(&clean).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                if nonfinite > 0 || d > 8.0 {
                    bad += 1;
                    let k = x.iter().zip(&clean).position(|(a, b)| !a.is_finite() || (a - b).abs() > 8.0).unwrap();
                    println!("{:?} frames {} nonfinite {nonfinite} max|d| {d} at bin {} clean {} raw {}", e.file_name(), u.frames, k % N_MELS, clean[k], raw[k].to_f32());
                }
                worst = worst.max(d);
            }
        }
    }
    println!("bad {bad}/200, worst mean |delta| {worst} (normalized units), norm std range {:?}", (norm.1.iter().cloned().fold(f32::MAX, f32::min), norm.1.iter().cloned().fold(f32::MIN, f32::max)));
}
