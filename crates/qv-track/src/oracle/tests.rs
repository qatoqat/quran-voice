use super::*;
use crate::hyp::tests::{frame, reading, tiny, vs};
use crate::{C, Options, Pointer};

type Frames = Vec<([f32; C], f32)>;

fn silence(n: usize) -> Frames {
    vec![(frame(None), 0.0); n]
}

/// Each frame's place shown, best word and hook events, `before` called before it.
fn run(t: &mut Tracker, frames: &[([f32; C], f32)], mut before: impl FnMut(usize, &mut Tracker)) -> Vec<(Option<Pointer>, u32, Events)> {
    frames
        .iter()
        .enumerate()
        .map(|(k, (lp, e))| {
            before(k, t);
            t.push(lp, *e);
            (t.current(), t.best_word(), t.oracle_events())
        })
        .collect()
}

#[test]
fn a_landing_acts_only_where_the_tracker_lands() {
    let ch = tiny();
    let mut frames = silence(30);
    frames.extend(reading(&ch, vs(&ch, 1), vs(&ch, 3)));
    let pause = frames.len();
    frames.extend(silence(25));
    frames.extend(reading(&ch, vs(&ch, 7), vs(&ch, 8)));
    let far = vs(&ch, 7);
    let new = || Tracker::new(ch.clone(), Options::default());
    let plain = run(&mut new(), &frames, |_, _| {});
    let locked = plain.iter().position(|x| x.0.is_some_and(|p| p.state == State::Locked)).unwrap();
    assert!(locked < pause - 10);
    let hooked = run(&mut new(), &frames, |k, t| {
        if k > locked {
            t.set_landing(vec![(far, 1.0)], 1.0);
        }
    });
    assert_eq!(hooked[..pause], plain[..pause], "set on every frame of a reading Locked, it never lands");
    let landed: Vec<usize> = (0..frames.len()).filter(|&k| hooked[k].2.landed).collect();
    assert!(!landed.is_empty() && landed.iter().all(|&k| k >= pause), "it lands at the onset after the pause: {landed:?}");
    let in_7 = |v: &[(Option<Pointer>, u32, Events)]| v.iter().skip(pause).position(|x| ch.loc[x.1 as usize].1 == 7);
    let (h, p) = (in_7(&hooked).unwrap(), in_7(&plain));
    assert!(p.is_none_or(|p| h < p), "the landing reaches 2:7 first: {h} vs {p:?}");
}

#[test]
fn a_veto_holds_a_lock_on_another_word_at_tentative_for_one_frame() {
    let ch = tiny();
    let mut frames = silence(30);
    frames.extend(reading(&ch, vs(&ch, 1), vs(&ch, 4)));
    let k = frames.len() - 6;
    let mut t = Tracker::new(ch, Options::default());
    let ok = |j: usize| match j {
        _ if j == k => Some((0, 0)),
        _ if j == k + 2 => Some((0, u32::MAX)),
        _ if j < 30 => Some((0, 0)),
        _ => None,
    };
    let got = run(&mut t, &frames, |j, t| t.set_lock_veto(ok(j)));
    let state = |j: usize| got[j].0.map(|p| p.state);
    assert_eq!((state(k - 1), state(k), state(k + 1)), (Some(State::Locked), Some(State::Tentative), Some(State::Locked)));
    assert!(got[k].2.vetoed && !got[k + 1].2.vetoed && !got[k + 2].2.vetoed, "only a word outside the words given");
    assert!(got[..30].iter().all(|x| !x.2.vetoed), "nothing Locked to veto in the silence");
}

#[test]
fn an_escape_lasts_its_frames_and_onsets_show_before_they_fire() {
    let ch = tiny();
    let mut t = Tracker::new(ch.clone(), Options::default());
    let quiet = run(&mut t, &silence(10), |_, _| {});
    assert!(t.onset_pending() && quiet.iter().all(|x| x.2 == Events::default()));
    let frames = reading(&ch, vs(&ch, 1), vs(&ch, 3));
    let got = run(&mut t, &frames, |j, t| {
        if j == 20 {
            t.set_escape(3);
        }
    });
    let on: Vec<usize> = (0..got.len()).filter(|&j| got[j].2.escaping).collect();
    assert_eq!(on, vec![20, 21, 22]);
    assert!(!t.escaping() && !t.onset_pending() && t.state() == Some(State::Locked));
}
