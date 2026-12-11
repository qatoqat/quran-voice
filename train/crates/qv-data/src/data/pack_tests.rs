use super::super::tests::{hash_batch, model_norm, studio_clip, tiny_corpus};
use super::super::{Batch, Corpus, Mixing, match_shift, raw_level};
use super::*;

fn gb_like(dir: &std::path::Path) -> Corpus {
    let mut c = tiny_corpus(dir);
    (c.room_aug, c.mumble, c.noise_snr, c.tempo, c.level_match, c.tempo_keep, c.vtlp_inband, c.mic_noise) = (0.5, 0.15, (0.0, 30.0), (0.8, 2.0), true, 0.3, true, (0.5, 10.0, 20.0));
    c.mixing = Some(Mixing { edge_pause: (0.5, 100), breath: 0.5 });
    c
}

/// Every batch of a few epochs under `pack` with batch stream `77`: the batches and the batch stream
/// after each.
fn batches(c: &Corpus, norm: &(Vec<f32>, Vec<f32>), seed: u64) -> Vec<(Batch, u64)> {
    let mut plan = Rng(5);
    let mut out = vec![];
    for g in 0..3 {
        for items in c.batches(&c.train, 1600, &mut plan) {
            let mut rng = Rng(77 + g);
            let b = c.make_batch_packed(&items, norm, Some(&mut rng), seed ^ out.len() as u64);
            out.push((b, rng.0));
        }
    }
    out
}

fn hash(b: &Batch) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    hash_batch(&mut h, b);
    h
}

fn layout(b: &Batch) -> impl PartialEq + std::fmt::Debug {
    (b.lens.clone(), b.targets.clone(), b.loss_from.clone(), b.free.clone(), b.clips.clone(), b.blank.clone(), b.breaths.clone(), b.t)
}

fn parts() -> Vec<(&'static str, Pack)> {
    let one = |f: &dyn Fn(&mut Pack)| {
        let mut p = Pack::default();
        f(&mut p);
        p
    };
    vec![
        ("level-floor", one(&|p| p.level_floor = Some((1.0, 0.0, 7.0, 0.0, 3.0)))),
        ("agc", one(&|p| p.agc = Some((1.0, 3.5, 30.0, 100.0)))),
        ("noise-tail", one(&|p| p.noise_tail = Some((1.0, 3.0, 10.0)))),
        ("rir", one(&|p| p.rir = Some((1.0, 0.2, 0.7)))),
        ("phone", one(&|p| p.phone = Some(1.0))),
        ("all", Pack { level_floor: Some((1.0, 0.0, 7.0, 0.0, 3.0)), agc: Some((1.0, 3.5, 30.0, 100.0)), noise_tail: Some((1.0, 3.0, 10.0)), rir: Some((1.0, 0.2, 0.7)), phone: Some(1.0) }),
    ]
}

/// Off, the pack changes nothing whatever its seed; each part on alone (and all of them) changes the
/// audio of some items and nothing else: the lengths, order, labels, clips, pauses and breaths are the
/// batch's without it, the batch stream ends where it did (the pack takes none of its draws), and the
/// same seed gives the same bits.
#[test]
fn parts_change_the_audio_alone_and_take_no_draws() {
    let dir = std::env::temp_dir().join(format!("qv-pack-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = gb_like(&dir);
    let norm = model_norm();
    let base = batches(&c, &norm, 1);
    assert!(base.len() >= 6);
    let other = batches(&c, &norm, 99);
    assert!(base.iter().zip(&other).all(|(a, b)| hash(&a.0) == hash(&b.0) && a.1 == b.1), "an unused pack seed changed a batch");
    for (name, p) in parts() {
        c.pack = p;
        let got = batches(&c, &norm, 1);
        assert_eq!(got.len(), base.len());
        let mut changed = 0;
        for ((g, gs), (b, bs)) in got.iter().zip(&base) {
            assert_eq!(layout(g), layout(b), "{name}: the layout changed");
            assert_eq!(gs, bs, "{name}: the batch stream moved");
            assert!(g.feats.iter().all(|v| v.is_finite()), "{name}: not finite");
            changed += (0..g.b).filter(|&i| g.feats[i * g.t * N_MELS..][..g.lens[i] * N_MELS] != b.feats[i * b.t * N_MELS..][..b.lens[i] * N_MELS]).count();
        }
        assert!(changed > 0, "{name} changed nothing");
        let again = batches(&c, &norm, 1);
        assert!(got.iter().zip(&again).all(|(a, b)| hash(&a.0) == hash(&b.0)), "{name}: not deterministic");
        assert!(got.iter().zip(&batches(&c, &norm, 2)).any(|(a, b)| hash(&a.0) != hash(&b.0)), "{name}: the seed does nothing");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The noise tail only acts on items `--mic-noise` left alone.
#[test]
fn noise_tail_only_where_mic_noise_did_not_act() {
    let dir = std::env::temp_dir().join(format!("qv-pack-tail-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut c = gb_like(&dir);
    let norm = model_norm();
    c.mic_noise = (1.0, 10.0, 20.0);
    let all_mic = batches(&c, &norm, 3);
    c.pack.noise_tail = Some((1.0, 3.0, 10.0));
    assert!(batches(&c, &norm, 3).iter().zip(&all_mic).all(|(a, b)| hash(&a.0) == hash(&b.0)));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn flags_parse_and_zero_is_off() {
    let p = Pack::from_lists(&[0.3, 0.0, 7.0], &[0.3, 3.5, 30.0, 100.0], &[0.1, 3.0, 10.0], &[0.15, 0.2, 0.7], 0.05).unwrap();
    assert_eq!(p.level_floor, Some((0.3, 0.0, 7.0, 0.0, 3.0)));
    assert!(p.agc.is_some() && p.noise_tail.is_some() && p.rir.is_some() && p.phone == Some(0.05) && p.any());
    let off = Pack::from_lists(&[0.0, 0.0, 7.0], &[], &[0.0, 1.0, 2.0], &[], 0.0).unwrap();
    assert!(!off.any());
    assert!(Pack::from_lists(&[0.3, 1.0], &[], &[], &[], 0.0).is_err());
    assert!(Pack::from_lists(&[], &[0.3], &[], &[], 0.0).is_err());
}

/// `quieter` on level-matched features is the recording d nats quieter at the front end: every raw
/// value − d, clamped at the fbank's floor.
#[test]
fn quieter_is_a_quieter_recording_on_the_floor() {
    let norm = model_norm();
    let mut rng = Rng(3);
    let raw0: Vec<f32> = (0..200 * N_MELS).map(|i| if i % 9 == 0 { FLOOR } else { FLOOR + 12.0 * rng.f() + if (i / N_MELS) % 50 < 30 { 4.0 } else { 0.0 } }).collect();
    let shift = match_shift(raw0.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32).collect());
    let norm_of = |r: &[f32]| r.iter().enumerate().map(|(i, v)| (v + shift - norm.0[i % N_MELS]) / norm.1[i % N_MELS]).collect::<Vec<f32>>();
    for d in [0.0, 2.0, 7.0] {
        let mut x = norm_of(&raw0);
        quieter(&mut x, &norm, FLOOR + shift, d);
        let want = norm_of(&raw0.iter().map(|v| (v - d).max(FLOOR)).collect::<Vec<_>>());
        let worst = x.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-5, "d {d}: {worst}");
        let clamped = x.iter().enumerate().filter(|(i, v)| ((**v * norm.1[i % N_MELS] + norm.0[i % N_MELS]) - (FLOOR + shift)).abs() < 1e-4).count();
        assert!(d == 0.0 || clamped > x.len() / 9, "d {d}: {clamped} on the floor");
    }
}

/// AGC: gains within [0, gmax], the pauses (20 frames, release 8) lifted by far more than speech,
/// nothing above the band limit.
#[test]
fn agc_lifts_the_pauses() {
    let norm = model_norm();
    let mut rng = Rng(4);
    let clean = studio_clip(600, -2.0, &norm, &mut rng);
    let g = agc_gains(&clean, &norm, 3.5, 2.0, 8.0);
    assert_eq!(g.len(), 600);
    assert!(g.iter().all(|&v| (0.0..=3.5 + 1e-6).contains(&v)));
    let mean = |pause: bool| {
        let v: Vec<f32> = g.iter().enumerate().filter(|(t, _)| (t % 60 >= 40) == pause && t % 60 != 40 && t % 60 != 0).map(|(_, &v)| v).collect();
        v.iter().sum::<f32>() / v.len() as f32
    };
    assert!(mean(true) > mean(false) + 1.0, "pause {} speech {}", mean(true), mean(false));
    let mut x = clean.clone();
    agc(&mut x, &norm, FLOOR - 4.0, 3.5, 2.0, 50.0);
    let top = band_top();
    assert!(x.chunks(N_MELS).zip(clean.chunks(N_MELS)).all(|(a, b)| a[top..] == b[top..] && a[..top].iter().zip(&b[..top]).all(|(p, q)| p >= q)));
}

/// Reverb is causal, adds power, and its tails die faster in the high bands.
#[test]
fn reverb_is_causal_and_dies_faster_high() {
    let n = 200;
    let mut p = vec![0f32; n * N_MELS];
    p[50 * N_MELS..51 * N_MELS].fill(1.0);
    let before = p.clone();
    let t = t60s(0.6, 0.5);
    assert!((t[0] - 0.6).abs() < 1e-6 && (t[N_MELS - 1] - 0.3).abs() < 1e-6);
    let mut tails = [0f64; 2];
    for k in 0..200 {
        let mut q = before.clone();
        reverb(&mut q, &t, 0.0, &mut Rng(k + 1));
        assert!(q[..51 * N_MELS] == before[..51 * N_MELS], "frames up to the impulse changed");
        assert!(q.iter().zip(&before).all(|(a, b)| a >= b));
        let (lo, hi) = (bins(400.0, 600.0).start, bins(4800.0, 5200.0).start);
        for (j, b) in [lo, hi].into_iter().enumerate() {
            tails[j] += (60..n).map(|f| q[f * N_MELS + b] as f64).sum::<f64>();
        }
    }
    assert!(tails[1] < 0.5 * tails[0], "high tail {} vs low {}", tails[1], tails[0]);
}

/// A phone channel: the bins from fc + 200 Hz up on the floor, the loud speech under fc as it was
/// within the µ-law noise.
#[test]
fn phone_band_limits_to_the_floor() {
    let norm = model_norm();
    let mut rng = Rng(6);
    let clean = studio_clip(300, -2.0, &norm, &mut rng);
    let (fl, fc) = (FLOOR - 3.0, 3600.0);
    let mut x = clean.clone();
    phone(&mut x, &norm, fl, fc, 38.0, &mut Rng(9));
    assert_eq!(x.len(), clean.len());
    for (t, (a, b)) in x.chunks(N_MELS).zip(clean.chunks(N_MELS)).enumerate() {
        for k in 0..N_MELS {
            let (ra, rb) = (a[k] * norm.1[k] + norm.0[k], b[k] * norm.1[k] + norm.0[k]);
            if mel_hz(k) >= fc + 200.0 {
                assert!((ra - fl).abs() < 1e-4, "bin {k} at {ra}");
            } else if mel_hz(k) < fc - 300.0 && t % 60 < 40 {
                assert!((ra - rb).abs() < 0.1 && ra >= rb - 1e-4, "frame {t} bin {k}: {rb} -> {ra}");
            }
        }
    }
    let louder = |x: &[f32]| -3.64 - match_shift(raw_level(x, &norm));
    assert!(louder(&x) < louder(&clean));
}
