use super::*;

fn at(word: u32, state: State) -> Pointer {
    Pointer { alts: [0; 6], n_alts: 0, word, loc: (1, 1, word as u16), letter: 0, state, confidence: 1.0, speed: 10.0, slid: None }
}

fn ev(v: &[(f32, u32, State)]) -> Vec<(f32, Pointer)> {
    v.iter().map(|&(t, w, s)| (t, at(w, s))).collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

const L: State = State::Locked;

/// Speech 1–8 s and 8.8–12 s (a 0.8 s pause), 14.5–17 s after 2.5 s of silence, then 3 s of silence; the reciter
/// jumps from word 19 to 40 across the long silence.
#[test]
fn a_timeline_is_labelled_and_scored_by_phase() {
    let truth = [(1.0, 10, 10), (2.0, 11, 11), (3.0, 12, 12), (4.0, 13, 13), (5.0, 14, 14), (6.0, 15, 15), (7.0, 16, 16), (8.9, 17, 17), (10.0, 18, 18), (11.0, 19, 19), (14.6, 40, 40), (15.5, 41, 41)];
    let runs = [(100, 800), (880, 1200), (1450, 1700)];
    let e = ev(&[
        (1.505, 30, L),
        (2.005, 11, L),
        (5.905, 25, L),
        (6.505, 15, L),
        (7.505, 16, L),
        (8.205, 16, State::Tentative),
        (8.455, 16, L),
        (9.005, 17, L),
        (10.005, 30, L),
        (10.505, 18, L),
        (11.005, 19, L),
        (13.005, 20, L),
        (15.005, 40, L),
        (17.505, 41, L),
    ]);
    let m = score(&e, &truth, &runs, 2000, |_| false);
    assert_eq!((m.starts, m.never, m.start_wrong), (2.0, 0.0, 3.0), "30 and 25 in the first start, 20 held into the second");
    assert_eq!(m.start_lock, vec![1010.0, 410.0], "from each start's first truth word");
    assert!(near(m.start_secs, 7.5) && near(m.read_secs, 6.0), "{} {}", m.start_secs, m.read_secs);
    assert_eq!((m.wrong, m.far, m.churn), (1.0, 1.0, 1.0), "25, held from the start into reading, is the start's");
    assert!(near(m.unlocked, 0.25) && near(m.locked, 5.75) && near(m.right, 4.74), "{m:?}");
    assert_eq!((m.flips, m.backs), (6.0, 2.0));
    assert_eq!((m.pauses, m.pause_moves, m.resume_ok, m.relock.clone()), (1.0, 0.0, 1.0, vec![0.0]));
    assert!(near(m.pause_secs, 0.8));
    assert_eq!((m.stop_moves, m.end_moves), (2.0, 1.0));
    assert!(near(m.stop_secs, 5.5) && near(m.end_secs, 3.0));
    assert_eq!((m.conts, m.cont_ok, m.cont_wrong), (2.0, 2.0, 1.0), "held on 20 across the jump: wrong first, right in 0.51 s");
    assert_eq!(m.cont_lock, vec![0.0, 510.0]);
    let late = score(&ev(&[(4.505, 13, L), (14.0, 41, L)]), &truth, &runs, 2000, |_| false);
    assert_eq!((late.start_lock.clone(), late.start_secs, late.read_secs, late.pauses), (vec![3510.0, 0.0], m.start_secs, m.read_secs, m.pauses), "phases come from the truth alone");
}

#[test]
fn a_start_never_locked_is_capped_at_five_seconds() {
    let truth = [(0.5, 10, 10), (2.0, 11, 11), (7.0, 12, 12)];
    let m = score(&ev(&[(6.005, 12, L)]), &truth, &[(50, 900)], 1000, |_| false);
    assert_eq!((m.never, m.start_lock.clone(), m.start_wrong), (1.0, vec![5000.0], 0.0));
    assert!(near(m.start_secs, 5.0) && near(m.read_secs, 3.5));
    assert_eq!(m.wrong, 0.0, "12 is a word ahead of 11 at 6 s");
    assert!(near(m.unlocked, 0.51), "not shown until 6.01 s");
    let f = score(&ev(&[(0.205, 99, L), (1.005, 10, L)]), &truth, &[(0, 900)], 1000, |p| p.word == 99);
    assert_eq!((f.never, f.start_lock.clone(), f.start_wrong), (0.0, vec![510.0], 0.0), "a formula before the first word is no wrong place and no lock");
}

#[test]
fn a_restart_followed_is_no_wrong_place() {
    let truth = [(0.0, 10, 10), (1.0, 11, 11), (2.0, 12, 12), (3.0, 13, 13), (4.0, 14, 14), (5.0, 15, 15), (6.0, 16, 16), (6.5, 10, 10), (7.0, 11, 11)];
    let e = ev(&[(0.105, 10, L), (1.005, 11, L), (2.005, 12, L), (3.005, 13, L), (4.005, 14, L), (5.005, 15, L), (6.005, 16, L), (6.605, 10, L), (7.105, 11, L)]);
    let m = score(&e, &truth, &[(0, 750)], 800, |_| false);
    assert_eq!((m.wrong, m.backs), (0.0, 1.0));
    assert!(near(m.right, m.locked) && near(m.read_secs, 2.5));
    assert_eq!((m.conts, m.stop_moves), (0.0, 0.0));
}
