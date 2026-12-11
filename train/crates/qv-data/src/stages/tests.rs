use super::*;
use crate::data::{Mixing, Rng, pack};
use qv_audio::fbank::N_MELS;
use qv_audio::store::{Shard, ShardWriter, Utt};
use std::path::Path;

/// Three readers (two names of one of them) over surahs 1, 2, 78, 92, 112 and 50, a few lengths each.
fn corpus(dir: &Path) -> Corpus {
    let (mut shards, mut units, mut stems) = (vec![], vec![], vec![]);
    for (name, reciter) in [("a", "Abu_Bakr_64kbps"), ("b", "abu_bakr"), ("c", "Nour_Murattal"), ("t", "tlog")] {
        let stem = dir.join(name);
        let mut w = ShardWriter::create(&stem).unwrap();
        let mut u = vec![];
        for (k, surah) in [1u16, 1, 2, 2, 78, 92, 112, 112, 50, 50, 1, 78].into_iter().enumerate() {
            let n = 150 + 37 * ((k * 7 + name.len() * 3) % 11);
            let feats: Vec<f32> = (0..n * N_MELS).map(|i| if i / N_MELS < n / 5 { -6.0 } else { 1.0 + 0.1 * ((i + k) % 5) as f32 }).collect();
            w.push(Utt { reciter: reciter.into(), surah, ayah_from: 1 + k as u16, ayah_to: 1 + k as u16, offset: 0, frames: 0, units: vec![] }, &feats).unwrap();
            u.push(vec![surah as u8, 10, 20]);
        }
        w.finish().unwrap();
        shards.push(Shard::open(&stem).unwrap());
        units.push(u);
        stems.push(stem);
    }
    let train = (0..shards.len()).flat_map(|s| (0..shards[s].index.len()).map(move |u| (s, u))).collect();
    let words = shards.iter().map(|s| vec![3; s.index.len()]).collect();
    let mixing = Some(Mixing { edge_pause: (0.5, 100), ..Default::default() });
    Corpus { shards, units, train, valid: vec![], stems, room_aug: 0.0, tempo: (1.0, 1.0), tempo_keep: 0.0, tempo_keep_words: 0, words, vtlp_inband: false, mic_noise: (0.0, 0.0, 0.0), noise_snr: (5.0, 30.0), mumble: 0.0, level_match: false, mixing, free_edges: vec![], pause_blank: None, noise_bank: None, pack: pack::Pack::default(), switch: None }
}

fn with<T>(name: &str, f: impl FnOnce(&mut Corpus) -> T) -> T {
    let dir = std::env::temp_dir().join(format!("qv-stages-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = f(&mut corpus(&dir));
    std::fs::remove_dir_all(&dir).unwrap();
    out
}

fn args(s: &str) -> StageArgs {
    let v: Vec<String> = s.split_whitespace().map(String::from).collect();
    StageArgs::from_flags(&Flags::parse(&v, &[]).unwrap()).unwrap()
}

/// Today's `Corpus::batches` and `Loader::replan`, frozen: what the trainer planned before the curriculum.
fn todays_plan(c: &Corpus, max_frames: usize, seed: u64, epochs: usize) -> Vec<Vec<Item>> {
    let mut all = vec![];
    for e in 0..epochs {
        let mut rng = Rng(mix(seed, Stream::Plan, e));
        let mut v = c.train.to_vec();
        rng.shuffle(&mut v);
        let mut planned: Vec<Item> = match &c.mixing {
            Some(m) => v.iter().map(|&k| c.plan(k, m, &mut rng)).collect(),
            None => v.iter().map(|&k| Item::plain(k)).collect(),
        };
        let mut out = Vec::new();
        for window in planned.chunks_mut(2000) {
            window.sort_by_key(|it| c.item_frames(it));
            let mut cur: Vec<Item> = Vec::new();
            for it in window.iter() {
                if !cur.is_empty() && c.item_frames(it) * (cur.len() + 1) > max_frames {
                    out.push(std::mem::take(&mut cur));
                }
                cur.push(*it);
            }
            if !cur.is_empty() {
                out.push(cur);
            }
        }
        rng.shuffle(&mut out);
        all.extend(out);
    }
    all
}

fn take(s: &mut impl Source, n: usize) -> Vec<(usize, Vec<Item>)> {
    (0..n).map(|_| s.next_items().map(|(g, it, _)| (g, it)).unwrap()).collect()
}

#[test]
fn flags_parse_and_default_off() {
    assert!(args("x").is_off() && args("x").text() == "stages  epochs  replay 0 per-batch 0");
    let a = args("--stages 1;92-114;78-114;2+50 --stage-epochs 2,2.5,2.5,1 --stage-replay 0.2");
    assert_eq!(a.sets, [vec![(1, 1)], vec![(92, 114)], vec![(78, 114)], vec![(2, 2), (50, 50)]]);
    assert_eq!(a.text(), "stages 1;92-114;78-114;2+50 epochs 2,2.5,2.5,1 replay 0.2 per-batch 0");
    assert!(!args("--reciters-per-batch 2").is_off() && args("--switch 0.12,1,1.5").is_off());
    for bad in ["--stages 1;2 --stage-epochs 1", "--stages 0-3 --stage-epochs 1", "--stages 115 --stage-epochs 1", "--stage-replay 0.2", "--stages 1 --stage-epochs 0", "--stages 1 --stage-epochs 1 --stage-replay 0.6", "--reciters-per-batch 2 --switch 0.12,1,1.5"] {
        let v: Vec<String> = bad.split_whitespace().map(String::from).collect();
        assert!(StageArgs::from_flags(&Flags::parse(&v, &[]).unwrap()).is_err(), "{bad}");
    }
}

/// With the flags off the loader plans today's batches, draw for draw, mixed and plain.
#[test]
fn flags_off_plan_is_todays() {
    with("ident", |c| {
        for mixing in [c.mixing, None] {
            c.mixing = mixing;
            let c = &*c;
            let want = todays_plan(c, 1200, 8, 3);
            let mut l = Loader::new(c, 1200, Some(8), 0);
            let got: Vec<Vec<Item>> = (0..want.len()).map(|_| l.next_items().unwrap().1).collect();
            assert!(want.len() > 20 && got == want, "{} batches", want.len());
            let zero = Curriculum::new(c, &args("x"), 1200, 8).unwrap();
            assert_eq!(take(&mut StageLoader::new(c, &zero, 1200, 8, 0), want.len()).into_iter().map(|b| b.1).collect::<Vec<_>>(), want);
        }
    });
}

/// Stage batches hold their surahs only, replay ones the earlier stages' outside the current, and the
/// whole list follows; the replay share is the asked one.
#[test]
fn stages_hold_their_surahs_and_replay_share() {
    with("member", |c| {
        let c = &*c;
        let a = args("--stages 1;92-114;78-114;2 --stage-epochs 1,60,20,20 --stage-replay 0.3");
        let cur = Curriculum::new(c, &a, 1200, 8).unwrap();
        let last = *cur.starts.last().unwrap();
        let mut l = StageLoader::new(c, &cur, 1200, 8, 0);
        let (mut seen, mut replays) = (std::collections::HashSet::new(), [0usize; 4]);
        for _ in 0..last + 40 {
            let (s, replay) = l.peek();
            let (g, items, _) = l.next_items().unwrap();
            assert_eq!(s, cur.stage_at(g));
            for it in &items {
                let sur = surah(c, it.key);
                seen.insert((s, sur));
                match (s, replay) {
                    (4, _) => {}
                    (_, false) => assert!(within(&a.sets[s], sur), "batch {g} stage {s}: surah {sur}"),
                    (_, true) => assert!(!within(&a.sets[s], sur) && a.sets[..s].iter().any(|e| within(e, sur)), "replay {g} stage {s}: {sur}"),
                }
            }
            if replay {
                replays[s] += 1;
            }
        }
        assert_eq!(replays[0], 0);
        let n1 = (cur.starts[2] - cur.starts[1]) as f64;
        assert!((replays[1] as f64 / n1 - 0.3).abs() < 0.07, "{} of {n1}", replays[1]);
        assert!(replays[2] > 0 && replays[3] > 0);
        assert!([50, 2, 112].iter().all(|s| seen.contains(&(4, *s))) && !seen.contains(&(0, 2)));
        assert!(cur.describe(c, 2).contains("then the whole list: 48 utterances"));
    });
}

/// Each batch holds at most k reciters (one person's two names are one), and an epoch every utterance once.
#[test]
fn batches_hold_at_most_k_reciters() {
    with("k", |c| {
        let c = &*c;
        for k in [1, 2] {
            let mut l = Loader::over(c, &c.train, (0, k), 1200, Some(8), 0);
            l.next_items();
            let plan = l.plan().to_vec();
            let mut keys: Vec<_> = plan.iter().flatten().map(|it| it.key).collect();
            keys.sort();
            assert_eq!(keys, c.train);
            for b in &plan {
                let who: std::collections::HashSet<_> = b.iter().map(|it| crate::x6::key(&c.shards[it.key.0].index[it.key.1].reciter)).collect();
                assert!(who.len() <= k, "{who:?}");
            }
            assert!(plan.iter().any(|b| b.len() > 1));
        }
    });
}

/// A start anywhere, across the stage switches, gives the tail of a run from 0, and producers change nothing.
#[test]
fn resume_is_exact_across_switches() {
    with("resume", |c| {
        let c = &*c;
        let cur = Curriculum::new(c, &args("--stages 1;92-114;2 --stage-epochs 2,2,1 --stage-replay 0.3 --reciters-per-batch 2"), 1200, 8).unwrap();
        let n = cur.starts[3] + 30;
        let all = take(&mut StageLoader::new(c, &cur, 1200, 8, 0), n);
        assert!(all.iter().enumerate().all(|(i, b)| b.0 == i));
        for &s in &cur.starts[1..] {
            for start in [s - 1, s, s + 1, s + 3] {
                assert_eq!(take(&mut StageLoader::new(c, &cur, 1200, 8, start), n - start), all[start..], "start {start}");
            }
        }
        let norm = (vec![0.0; N_MELS], vec![1.0; N_MELS]);
        let feats = |p: usize, from: usize| -> Vec<Vec<f32>> {
            std::thread::scope(|sc| {
                let rx = crate::x6::prefetch_from(sc, &norm, (from, p), |g| StageLoader::new(c, &cur, 1200, 8, g), |g| g % 3 == 0);
                let next = |g: usize| {
                    let (got, b) = rx[(g - from) % p].recv().unwrap();
                    assert_eq!(got, g);
                    b.feats
                };
                (from..n).map(next).collect()
            })
        };
        let one = feats(1, 0);
        assert_eq!(feats(3, 0), one);
        assert_eq!(feats(2, cur.starts[2] - 1), one[cur.starts[2] - 1..]);
    });
}
