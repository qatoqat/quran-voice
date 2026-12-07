use super::pd::{Decision, Opts};
use super::tests::{frame, reading, tiny, vs};
use super::*;
use crate::{C, Options, Pointer};

type Ev = Vec<([f32; C], f32)>;
type Frames = Vec<(Option<Pointer>, u32, u64)>;

fn silence(n: usize) -> Ev {
    (0..n).map(|_| (frame(None), 0.0)).collect()
}

/// Every frame's pointer, best word and alpha bits, and the decisions made, with `o` set before the first frame.
fn run(ch: &Chain, ev: &Ev, o: Option<Opts>) -> (Frames, Vec<(usize, Decision)>, Tracker) {
    let mut t = Tracker::new(ch.clone(), Options::default());
    if let Some(o) = o {
        t.set_pd(o);
    }
    let mut out = Vec::new();
    let mut ds = Vec::new();
    for (lp, e) in ev {
        let p = t.push(lp, *e);
        let bits = t.alpha.iter().fold(0u64, |h, a| h.rotate_left(5) ^ u64::from(a.to_bits()));
        out.push((p.or(t.current()), t.best_word(), bits));
        ds.extend(t.pd_decisions().iter().map(|d| (out.len() - 1, d.clone())));
    }
    (out, ds, t)
}

#[test]
fn the_spelling_round_trips_and_off_is_off() {
    let o: Opts = "land@0.4,2,-0.1,8,0.5,cold+veto@5,2+lost@-0.3+escape@1.5+sess@4,20,2,16+dry".parse().unwrap();
    assert_eq!(o.to_string().parse::<Opts>(), Ok(o));
    let l = o.land.unwrap();
    assert_eq!((l.mu, l.margin, l.fill, l.min, l.pen, l.cold), (0.4, 2.0, -0.1, 8, 0.5, true));
    assert_eq!((o.veto.unwrap().k, o.lost, o.escape, o.sess.unwrap().len, o.dry), (2, Some(-0.3), Some(1.5), 16, true));
    let d: Opts = "land+veto".parse().unwrap();
    assert_eq!((d.land.unwrap().margin, d.veto.unwrap().k, d.sess()), (3.0, 3, super::pd_opts::SESS));
    assert!(!"off".parse::<Opts>().unwrap().on() && "lost@x".parse::<Opts>().is_err() && "fly".parse::<Opts>().is_err());
}

#[test]
fn a_held_score_enters_at_its_first_frame_and_a_waiting_one_pays_for_phones_it_waits_through() {
    let units = [(1, 0, false), (2, 0, false), (3, 0, false), (4, 0, false)];
    let row = |u: usize| {
        let mut r = [0.01f32.ln(); 8];
        r[u] = 0.93f32.ln();
        r
    };
    let late: Vec<[f32; 8]> = [5, 0, 6, 0, 1, 0, 2, 0].iter().map(|&u| row(u)).collect();
    let (mut free, mut paid, mut held, mut skip) = (Score::new(&units), Score::waiting(&units, 1.0), Score::held(&units, 0), Score::held(&units, 2));
    let mut zero = Score::waiting(&units, 0.0);
    for r in &late {
        for s in [&mut free, &mut paid, &mut held, &mut zero] {
            s.push(r);
        }
    }
    assert_eq!(zero.total().to_bits(), free.total().to_bits(), "no penalty: S1 exactly");
    assert!((1.8..2.5).contains(&(free.total() - paid.total())), "two phone frames waited through: {} {}", free.total(), paid.total());
    assert!(held.total() < free.total() - 5.0, "held must explain the first frames");
    let on: Vec<[f32; 8]> = [3, 0, 4, 0].iter().map(|&u| row(u)).collect();
    for r in &on {
        skip.push(r);
    }
    assert!(skip.llr() > -0.2 && skip.offset() == 3, "two required units skipped free: {}", skip.llr());
}

#[test]
fn switched_off_or_dry_nothing_changes() {
    let ch = tiny();
    let mut ev = reading(&ch, vs(&ch, 1), vs(&ch, 3));
    ev.extend(silence(20));
    ev.extend(reading(&ch, vs(&ch, 5), vs(&ch, 7)));
    ev.extend((0..60).map(|k| (frame(Some(33 + (k % 2) as u8)), 6.0)));
    let (base, _, _) = run(&ch, &ev, None);
    assert_eq!(run(&ch, &ev, Some(Opts::default())).0, base);
    let (dry, ds, _) = run(&ch, &ev, Some("land+veto+lost+escape+dry".parse().unwrap()));
    assert_eq!(dry, base);
    assert!(ds.iter().any(|d| d.1.open) && ds.iter().filter(|d| !d.1.open).count() > 10);
}

#[test]
fn an_onset_after_a_jump_lands_on_the_ayah_read() {
    let ch = tiny();
    let mut ev = silence(20);
    ev.extend(reading(&ch, vs(&ch, 1), vs(&ch, 4)));
    ev.extend(silence(20));
    let at = ev.len();
    ev.extend(reading(&ch, vs(&ch, 5), vs(&ch, 6)));
    let o: Opts = "land@0.6,2,-1,6,1".parse().unwrap();
    let (on, ds, _) = run(&ch, &ev, Some(o));
    let (off, _, _) = run(&ch, &ev, None);
    let ayah7 = |p: &(Option<Pointer>, u32, u64)| p.0.is_some_and(|p| p.loc.1 == 5 && p.state == crate::State::Locked);
    let first = |r: &[(Option<Pointer>, u32, u64)]| r[at..].iter().position(ayah7).unwrap_or(usize::MAX);
    let landed: Vec<&Decision> = ds.iter().filter(|d| d.0 >= at && d.1.open && d.1.best.2 - d.1.second >= 2.0).map(|d| &d.1).collect();
    assert!(!landed.is_empty() && ch.loc[ch.word[landed[0].best.3] as usize].1 == 5, "{landed:?}");
    assert!(first(&on) <= first(&off) && first(&on) < usize::MAX, "{} vs {}", first(&on), first(&off));
}

#[test]
fn garbage_after_a_lock_is_lost_and_never_shown_locked() {
    let ch = tiny();
    let mut ev = silence(10);
    ev.extend(reading(&ch, vs(&ch, 1), vs(&ch, 3)));
    let at = ev.len();
    let garbage = |k: usize| (frame(Some(if k.is_multiple_of(4) { 34 } else if k % 4 == 2 { 33 } else { 0 })), 6.0);
    ev.extend((0..100).map(garbage));
    let (on, ds, t) = run(&ch, &ev, Some("lost@-0.3".parse().unwrap()));
    assert!(ds.iter().all(|(f, d)| *f >= at || d.llr() >= -0.3) && ds.iter().all(|(f, d)| *f < at + 25 || d.llr() < -0.3), "garbage scores under filler, the reading not");
    let locked = |r: &[(Option<Pointer>, u32, u64)]| r.iter().filter(|p| p.0.is_some_and(|p| p.state == crate::State::Locked)).count();
    assert!(locked(&on[..at]) > 10 && !on[..at].is_empty(), "the reading itself is not lost");
    assert!(t.lost() && locked(&on[at + 30..]) == 0);
    let (clean, _, t) = run(&ch, &reading(&ch, vs(&ch, 1), vs(&ch, 5)), Some("lost@-0.3".parse().unwrap()));
    assert!(!t.lost() && locked(&clean) > 60);
}

#[test]
fn a_window_beating_the_top_vetoes_the_lock() {
    let ch = tiny();
    let mut ev = silence(10);
    ev.extend(reading(&ch, vs(&ch, 1), vs(&ch, 3)));
    let at = ev.len();
    ev.extend(reading(&ch, vs(&ch, 4), vs(&ch, 5)));
    let (_, ds, _) = run(&ch, &ev, Some("veto@2,1+dry".parse().unwrap()));
    let follow: Vec<&Decision> = ds.iter().filter(|d| !d.1.open).map(|d| &d.1).collect();
    assert!(follow.iter().take(3).all(|d| d.cont >= d.alt.as_ref().map_or(-1e30, |a| a.1)), "reading on: the top wins");
    let skipped = follow.iter().any(|d| d.alt.as_ref().is_some_and(|a| a.1 - d.cont >= 2.0 && a.0.contains(&vs(&ch, 4))));
    assert!(skipped, "2:3 skipped without a pause: SkipAyah beats the top ({at}): {follow:?}");
}
