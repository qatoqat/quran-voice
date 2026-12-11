use super::tests::{hash_batch, model_norm};
use super::*;
use qv_audio::store::{ShardWriter, Utt};

const LEARNER: &str = "0f8fad5b-d9cb-469f-a165-70867728950e";

/// Readers over surah 2 (and 3): two studio readers, a second name of one of them (`x6::key` meets them), a
/// held-out reader kept out of `train`, tlog clips (two per ayah), a learner, and a two-ayah clip.
/// Each clip's first fifth is silence (about -6), the rest loud.
fn readers_corpus(dir: &Path) -> Corpus {
    let a: Vec<(u16, u16, u16)> = (1..=8).map(|k| (2, k, k)).chain([(2, 9, 10), (3, 1, 1), (3, 2, 2)]).collect();
    let b: Vec<(u16, u16, u16)> = (1..=11).map(|k| (2, k, k)).collect();
    let t: Vec<(u16, u16, u16)> = (1..=8).flat_map(|k| [(2, k, k), (2, k, k)]).collect();
    let l: Vec<(u16, u16, u16)> = (1..=4).map(|k| (2, k, k)).collect();
    let readers = [("a", "Alafasy_128kbps", a), ("b", "husary", b.clone()), ("b2", "Husary_128kbps", b[..5].to_vec()), ("h", "Adel_Kalbani__Murattal", b), ("t", "tlog", t), ("l", LEARNER, l)];
    let (mut shards, mut units, mut stems) = (vec![], vec![], vec![]);
    for (si, (name, reciter, spans)) in readers.iter().enumerate() {
        let stem = dir.join(name);
        let mut w = ShardWriter::create(&stem).unwrap();
        for (k, &(surah, from, to)) in spans.iter().enumerate() {
            let n = 160 + 23 * ((k * 5 + si * 3) % 13);
            let feats: Vec<f32> = (0..n * N_MELS).map(|i| if i / N_MELS < n / 5 { -6.0 - 0.01 * ((i + si) % 7) as f32 } else { 1.0 + 0.1 * ((i + k + si) % 5) as f32 }).collect();
            w.push(Utt { reciter: reciter.to_string(), surah, ayah_from: from, ayah_to: to, offset: 0, frames: 0, units: vec![] }, &feats).unwrap();
        }
        w.finish().unwrap();
        shards.push(Shard::open(&stem).unwrap());
        units.push(spans.iter().map(|&(s, f, t)| vec![s as u8, f as u8, 10 + t as u8]).collect::<Vec<_>>());
        stems.push(stem);
    }
    let train = (0..shards.len()).filter(|&s| s != 3).flat_map(|s| (0..shards[s].index.len()).map(move |u| (s, u))).collect();
    let words = shards.iter().map(|s| (0..s.index.len()).map(|u| 2 + (u % 7) as u32).collect()).collect();
    Corpus { shards, units, train, valid: vec![], stems, room_aug: 0.0, tempo: (1.0, 1.0), tempo_keep: 0.0, tempo_keep_words: 0, words, vtlp_inband: false, mic_noise: (0.0, 0.0, 0.0), noise_snr: (5.0, 30.0), mumble: 0.0, level_match: false, mixing: None, free_edges: vec![], pause_blank: None, noise_bank: None, pack: pack::Pack::default(), switch: None }
}

/// run-gpu.sh's Round-2 recipe (c0) on `readers_corpus`.
fn c0(c: &mut Corpus) {
    (c.room_aug, c.mumble, c.noise_snr, c.tempo, c.level_match, c.tempo_keep, c.tempo_keep_words, c.vtlp_inband, c.mic_noise) = (0.5, 0.15, (0.0, 30.0), (0.9, 1.1), true, 0.3, 5, true, (0.5, 10.0, 20.0));
    c.pause_blank = Some((1.0, 4));
    c.mixing = Some(Mixing { edge_pause: (0.5, 300), breath: 0.5 });
}

fn with<T>(name: &str, f: impl FnOnce(&mut Corpus) -> T) -> T {
    let dir = std::env::temp_dir().join(format!("qv-switch-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = f(&mut readers_corpus(&dir));
    std::fs::remove_dir_all(&dir).unwrap();
    out
}

/// The seeded stream of `n` batches (plans and audio, augmented but every fourth) from batch `start`.
fn stream(c: &Corpus, seed: u64, start: usize, n: usize, max_frames: usize) -> u64 {
    let norm = model_norm();
    let (mut l, mut h) = (Loader::new(c, max_frames, Some(seed), start), 0xcbf2_9ce4_8422_2325u64);
    for _ in 0..n {
        let (g, items, _) = l.next_items().unwrap();
        hash_batch(&mut h, &l.build(g, &items, &norm, g % 4 != 3));
    }
    h
}

/// With the flag off the stream is the one recorded before `--switch` existed (seeds 8 and 3, 40 batches), built
/// from the untouched tree in both profiles (release floats differ from debug's, as `batches_replay_round2`'s do).
#[test]
fn flag_off_stream_is_unchanged() {
    let got = with("off", |c| {
        c0(c);
        [stream(c, 8, 0, 40, 3000), stream(c, 3, 5, 40, 1600)]
    });
    let want = if cfg!(debug_assertions) { [0x03f8_2fde_d616_8249, 0x0ddd_f915_005f_7c1d] } else { [0xb598_6f47_6d68_8900, 0xb143_18ce_4eab_58ad] };
    assert_eq!(got, want, "{got:#x?}");
}

fn sw(p: f32) -> Option<switch::Switch> {
    Some(switch::Switch { p, min_s: 1.0, max_s: 1.5 })
}

/// Epochs `0..n` of the seeded plan.
fn epochs(c: &Corpus, seed: u64, n: usize, max_frames: usize) -> Vec<Vec<Item>> {
    (0..n).map(|e| c.batches(&c.train, max_frames, &mut Rng(mix(seed, Stream::Plan, e))).concat()).collect()
}

fn who(c: &Corpus, (s, u): (usize, usize)) -> &qv_audio::store::Utt {
    &c.shards[s].index[u]
}

#[test]
fn flags_parse() {
    use switch::Switch;
    assert_eq!(Switch::from_list(&[]).unwrap(), None);
    assert_eq!(Switch::from_list(&[0.12, 1.0, 1.5]).unwrap(), sw(0.12));
    let bads: [&[f32]; 6] = [&[0.12, 0.9, 1.5], &[0.6, 1.0, 1.5], &[0.0, 1.0, 1.5], &[0.12, 1.5, 1.0], &[0.12, 1.0], &[0.12, 1.0, 4.0]];
    for bad in bads {
        assert!(Switch::from_list(bad).is_err(), "{bad:?}");
    }
    assert_eq!((Switch::gap(1.0, 1.1), Switch::gap(1.5, 1.1), Switch::gap(1.0, 0.9)), (111, 166, 101));
    // 1.0-1.5 s at every tempo of 0.9-1.1x: 111 frames keep 100 at 1.1x, 135 become 150 at 0.9x.
    let s = sw(0.12).unwrap();
    assert_eq!((s.gaps((0.9, 1.1)), s.gaps((1.0, 1.0))), ((111, 135), (101, 150)));
    assert_eq!(Switch { p: 0.1, min_s: 1.5, max_s: 1.5 }.gaps((0.9, 1.1)), (166, 166));
}

/// One reader under the corpus's three spellings of al-Minshawi is one reader; other names stay apart.
#[test]
fn one_reader_under_several_names() {
    use switch::reader;
    let m = ["menshawi", "minshawi", "Minshawy_Murattal_128kbps"].map(reader);
    assert!(m.iter().all(|r| *r == m[0]), "{m:?}");
    assert_eq!(reader("Husary_128kbps"), reader("husary"));
    for other in ["Noreen_Muhammad_Siddiq__Murattal", "husary", "Alafasy_128kbps"] {
        assert_ne!(reader(other), m[0], "{other}");
    }
}

/// The join's pause stays its floor: with a breath certain in every eligible pause, a switched item with no
/// post pause gets none (its 111+ frame gap would always take one).
#[test]
fn no_breath_at_the_join() {
    with("breath", |c| {
        c0(c);
        c.switch = sw(0.3);
        c.mixing = Some(Mixing { edge_pause: (0.5, 300), breath: 1.0 });
        let norm = model_norm();
        let mut n = 0;
        for it in epochs(c, 8, 10, 3000).iter().flatten().filter(|it| matches!(it.prefix, Some(Prefix::Switch(_)))) {
            let b = c.make_batch(&[*it], &norm, Some(&mut Rng(n as u64 + 7)));
            if it.post == 0 {
                assert_eq!(b.breaths[0], 0, "{it:?}");
                n += 1;
            } else {
                assert!(b.breaths[0] <= 1, "{it:?}");
            }
        }
        assert!(n > 10, "{n}");
    });
}

/// Every switched item is reader A's whole ayah k, then a pause of B's own silence of at least 1 s at the fastest
/// tempo, then another reader B's whole ayah k+1 of the same surah, both of one source and from the training list
/// (never the held-out reader of shard 3, nor a second name of A's reader); built, the rows are the two clips
/// whole and the targets A's units then B's; augmented, it is stretched at most to 1.1x.
#[test]
fn switched_items_are_two_readers_whole_ayahs() {
    with("whole", |c| {
        c0(c);
        c.switch = sw(0.3);
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let (mut n, mut tlog, mut studio, mut span) = (0, 0, 0, 0);
        for items in epochs(c, 8, 30, 3000) {
            for it in items.iter().filter(|it| matches!(it.prefix, Some(Prefix::Switch(_)))) {
                let (Some(Prefix::Switch(a)), b) = (it.prefix, it.key) else { unreachable!() };
                let (x, y) = (who(c, a), who(c, b));
                assert!(c.train.contains(&a) && c.train.contains(&b) && a.0 != 3 && b.0 != 3, "{it:?}");
                assert!(x.surah == y.surah && y.ayah_from == x.ayah_to + 1, "{it:?}");
                assert!((x.reciter == "tlog" && y.reciter == "tlog" && a != b) || switch::reader(&x.reciter) != switch::reader(&y.reciter), "{it:?}");
                assert_eq!(c.studio(a), c.studio(b), "{it:?}");
                assert!((111..=135).contains(&it.gap) && it.gap as f32 / 1.1 >= 100.0 && it.gap as f32 / 0.9 <= 150.0 + 1e-3, "{it:?}");
                assert_eq!(c.item_frames(it), it.pre + c.frames(a) + it.gap + c.frames(b) + it.post);
                let bt = c.make_batch(&[*it], &norm, None);
                let (ya, yb) = (c.normalized(a, &norm), c.normalized(b, &norm));
                let rows = |from: usize, len: usize| &bt.feats[from * N_MELS..(from + len) * N_MELS];
                let (fa, fb) = (ya.len() / N_MELS, yb.len() / N_MELS);
                assert_eq!((rows(it.pre, fa), rows(it.pre + fa + it.gap, fb)), (&ya[..], &yb[..]));
                assert_eq!(bt.targets[0], [&c.units[a.0][a.1][..], &c.units[b.0][b.1][..]].concat());
                // The pause is B's own silence (its first fifth here), never A's audio.
                let quiet: Vec<&[f32]> = yb.chunks(N_MELS).take(fb / 5).collect();
                assert!(rows(it.pre + fa, it.gap).chunks(N_MELS).all(|r| quiet.contains(&r)), "{it:?}");
                let aug = c.make_batch(&[*it], &norm, Some(&mut Rng(n as u64 + 1)));
                let total = c.item_frames(it) as f32;
                assert!(aug.lens[0] as f32 >= total / 1.1 - 1.0 && aug.lens[0] as f32 <= total / 0.9 + 1.0);
                assert_eq!(aug.clips[0].iter().map(|cl| cl.units).sum::<usize>(), 6);
                (n, tlog, studio) = (n + 1, tlog + (x.reciter == "tlog" && y.reciter == "tlog") as usize, studio + c.studio(b) as usize);
                span += (x.ayah_from != x.ayah_to || y.ayah_from != y.ayah_to) as usize;
            }
        }
        assert!(n > 100 && tlog > 10 && studio > 10 && span > 0 && n - studio > tlog, "{n} {tlog} {studio} {span}");
        // The gate passes this plan, and fails one with a partner the lists hold out, a short pause or one reader.
        let plan = epochs(c, 8, 10, 3000);
        assert!(c.switch_check(&plan, |_| Ok(()), 20).unwrap().starts_with("SWITCH CHECK PASS"));
        let one = *plan[0].iter().find(|it| matches!(it.prefix, Some(Prefix::Switch(_)))).unwrap();
        let held = |k: (usize, usize)| if k == one.key { Err("on the exclude list".to_string()) } else { Ok(()) };
        assert!(c.switch_check(&plan, held, 20).unwrap_err().to_string().contains("exclude list"));
        let short = Item { gap: 100, ..one };
        // Husary under two names (shards 1 and 2), 2:1 then 2:2.
        let same = Item { key: (2, 1), prefix: Some(Prefix::Switch((1, 0))), gap: 120, pre: 0, post: 0 };
        for bad in [short, same] {
            assert!(c.switch_check(&[vec![bad]], |_| Ok(()), 1).unwrap_err().to_string().starts_with("SWITCH CHECK FAIL"), "{bad:?}");
        }
    });
}

/// About P of the items are switched (those with no partner made up for by the others), and every utterance
/// of the list is drawn once an epoch, as itself or as reader A, with its own edge pauses: the plan's draws stay
/// c0's draw for draw. A partner left out of the list (held out, excluded) never joins.
#[test]
fn rate_is_p_and_the_plan_keeps_its_draws() {
    with("rate", |c| {
        c0(c);
        let off = epochs(c, 3, 60, 3000);
        c.switch = sw(0.12);
        let on = epochs(c, 3, 60, 3000);
        let (mut n, mut all) = (0, 0);
        for (a, b) in off.iter().zip(&on) {
            let drawn: HashMap<(usize, usize), (usize, usize)> = a.iter().map(|it| (it.key, (it.pre, it.post))).collect();
            let mut got: Vec<((usize, usize), (usize, usize))> = b
                .iter()
                .map(|it| match it.prefix {
                    Some(Prefix::Switch(a)) => (a, (it.pre, it.post)),
                    _ => (it.key, (it.pre, it.post)),
                })
                .collect();
            got.sort();
            let mut want: Vec<_> = drawn.into_iter().collect();
            want.sort();
            assert_eq!(got, want);
            n += b.iter().filter(|it| matches!(it.prefix, Some(Prefix::Switch(_)))).count();
            all += b.len();
        }
        let rate = n as f32 / all as f32;
        assert!((rate - 0.12).abs() < 0.025, "{n} of {all}: {rate}");
        let gone = c.train.remove(3);
        assert!(epochs(c, 3, 20, 3000).iter().flatten().all(|it| it.key != gone && it.prefix != Some(Prefix::Switch(gone))));
    });
}

/// Seeded, a batch depends on the seed and its index alone (a resume is exact); free-edge and strict clips never
/// join; reader-coherent batches never switch.
#[test]
fn resume_is_exact_and_classes_stay_apart() {
    with("resume", |c| {
        c0(c);
        c.switch = sw(0.3);
        let norm = model_norm();
        let hashes = |start: usize, n: usize| {
            let mut l = Loader::new(c, 3000, Some(8), start);
            (0..n)
                .map(|_| {
                    let (g, items, _) = l.next_items().unwrap();
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    hash_batch(&mut h, &l.build(g, &items, &norm, true));
                    h
                })
                .collect::<Vec<_>>()
        };
        let from0 = hashes(0, 40);
        assert_eq!(&from0[23..], &hashes(23, 17)[..]);
        assert_ne!(stream(c, 8, 0, 20, 3000), with("resume-off", |o| {
            c0(o);
            stream(o, 8, 0, 20, 3000)
        }));
        let mut l = Loader::over(c, &c.train, (0, 2), 3000, Some(8), 0);
        l.next_items();
        assert!(l.plan().iter().flatten().all(|it| it.prefix.is_none()));
        c.free_edges = vec!["tlog".into()];
        let mut n = 0;
        for it in epochs(c, 5, 30, 3000).iter().flatten() {
            if let Some(Prefix::Switch(a)) = it.prefix {
                assert_eq!(c.free(a), c.free(it.key), "{it:?}");
                assert!(who(c, a).reciter != LEARNER && who(c, it.key).reciter != LEARNER, "{it:?}");
                n += (who(c, a).reciter == "tlog") as usize;
            }
        }
        assert!(n > 0);
    });
}
