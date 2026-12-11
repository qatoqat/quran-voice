use super::*;

#[test]
fn motion_defaults_are_the_follower_defaults_and_clamps_hold() {
    assert_eq!(Motion::default().params(), Params::default());
    let mut m: Motion = serde_json::from_str(r#"{"glide_ms":1,"curve":"Linear","fade_back":0}"#).unwrap();
    m.sanitize();
    assert_eq!((m.glide_ms, m.curve, m.fade_back), (60, Curve::Linear, 3));
    let mut r: Range = serde_json::from_str(r##"{"roundness":90,"color":"#ABCDEF","size":1}"##).unwrap();
    r.sanitize();
    assert_eq!((r.roundness, r.color.as_str(), r.size), (50, "#abcdef", 4));
}

fn run(f: &mut Follower, from: f64, secs: f64, p: &Params) -> f32 {
    let mut t = from;
    let mut x = 0.0;
    while t < from + secs {
        t += 1.0 / 60.0;
        x = f.tick(t, 1.0 / 60.0, p).unwrap().0;
    }
    x
}

#[test]
fn curves_start_at_zero_end_at_one_and_never_go_back() {
    for (c, _) in Curve::ALL {
        assert!(c.ease(0.0).abs() < 1e-6, "{c:?}");
        assert!((c.ease(1.0) - 1.0).abs() < 0.01, "{c:?}");
        let mut prev = 0.0;
        for i in 1..=100 {
            let e = c.ease(i as f32 / 100.0);
            assert!(e >= prev - 1e-6, "{c:?} not monotonic");
            prev = e;
        }
    }
}

#[test]
fn every_curve_glides_to_a_held_word() {
    for (curve, _) in Curve::ALL {
        let p = Params { curve, ..Default::default() };
        let mut f = Follower::default();
        assert_eq!(f.update(3.5, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p), Jump::Respawn);
        f.update(5.5, Reading::Paused, 1.0, 0.0, 0.3, 0.3, &p);
        let x = run(&mut f, 0.3, 3.0, &p);
        assert!((x - 5.5).abs() < 0.05, "{curve:?} ended at {x}");
    }
}

#[test]
fn runs_on_at_pace_but_not_past_max_ahead() {
    let p = Params::default();
    let mut f = Follower::default();
    for k in 0..10 {
        f.update(k as f32 * 0.5, Reading::Locked, 1.0, 0.0, k as f32 * 0.32, k as f64 * 0.32, &p);
    }
    let x = run(&mut f, 9.0 * 0.32, 3.0, &p);
    assert!(x <= 4.5 + p.max_ahead + 1e-3 && x > 4.5, "x {x}");
}

#[test]
fn a_small_step_back_waits_then_eases_back() {
    let p = Params { wait: 1.0, ..Default::default() };
    let mut f = Follower::default();
    f.update(10.0, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p);
    f.update(10.0, Reading::Paused, 1.0, 0.0, 0.3, 0.3, &p);
    run(&mut f, 0.3, 1.0, &p);
    assert_eq!(f.update(9.4, Reading::Locked, 1.0, 0.0, 1.3, 1.3, &p), Jump::Glide);
    let held = run(&mut f, 1.3, 0.8, &p);
    assert!((held - 10.0).abs() < 1e-3, "should wait, at {held}");
    let back = run(&mut f, 2.1, 2.0, &p);
    assert!((back - 9.4).abs() < 0.2, "should ease back, at {back}");
}

#[test]
fn a_paused_reader_is_not_waited_for() {
    let p = Params { wait: 1.5, ..Default::default() };
    let mut f = Follower::default();
    f.update(10.0, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p);
    run(&mut f, 0.0, 1.0, &p);
    f.update(9.6, Reading::Paused, 1.0, 0.0, 1.0, 1.0, &p);
    let back = run(&mut f, 1.0, 1.0, &p);
    assert!((back - 9.6).abs() < 0.05, "should ease back at once, at {back}");
}

#[test]
fn it_never_runs_past_the_end_of_the_ayah() {
    let p = Params::default();
    let mut f = Follower::default();
    // Reading at a word a second, the last word of the ayah is word 12 (ends at 12.95).
    for k in 0..8 {
        f.update(5.0 + k as f32, Reading::Locked, 1.0, 0.0, k as f32, f64::from(k), &p);
        f.set_end(Some(12.95));
    }
    f.update(12.9, Reading::Locked, 1.0, 0.0, 8.0, 8.0, &p);
    f.set_end(Some(12.95));
    let x = run(&mut f, 8.0, 3.0, &p);
    assert!(x <= 12.95 + 1e-3 && x > 12.5, "x {x}");
}

#[test]
fn going_back_far_or_jumping_far_ahead_respawns() {
    let p = Params::default();
    let mut f = Follower::default();
    f.update(20.0, Reading::Locked, 1.0, 0.0, 0.0, 0.0, &p);
    run(&mut f, 0.0, 0.5, &p);
    assert_eq!(f.update(17.0, Reading::Locked, 1.0, 0.0, 0.5, 0.5, &p), Jump::Respawn);
    assert_eq!(f.update(17.0 + p.far_jump + 1.0, Reading::Locked, 1.0, 0.0, 0.8, 0.8, &p), Jump::Respawn);
    assert_eq!(f.update(31.0, Reading::Locked, 1.0, 0.0, 1.1, 1.1, &p), Jump::Glide);
}

#[test]
fn a_pause_at_the_ayah_end_parks_until_the_reader_goes_on() {
    let p = Params::default();
    for (next, why) in [(11.1, "the next ayah"), (8.3, "a step back"), (40.0, "another ayah")] {
        let mut f = Follower::default();
        f.update(10.2, Reading::Locked, 0.9, 6.0, 0.0, 0.0, &p);
        f.set_end(Some(10.95));
        run(&mut f, 0.0, 0.5, &p);
        assert_eq!(f.update(10.6, Reading::Paused, 0.9, 6.0, 0.5, 0.5, &p), Jump::Glide);
        assert!(f.parked(), "paused in the last word parks");
        f.update(10.8, Reading::Locked, 0.9, 6.0, 0.8, 0.8, &p);
        assert!(f.parked(), "more of the last word keeps it parked");
        assert_eq!(f.update(next, Reading::Locked, 0.9, 6.0, 1.5, 1.5, &p), Jump::Respawn, "{why}");
        assert!(!f.parked());
    }
    let mut f = Follower::default();
    f.update(10.2, Reading::Locked, 0.9, 6.0, 0.0, 0.0, &p);
    f.set_end(Some(12.95));
    f.update(10.6, Reading::Paused, 0.9, 6.0, 0.5, 0.5, &p);
    assert!(!f.parked(), "a pause inside the ayah does not park");
    let off = Params { ayah_fade: false, ..p };
    let mut f = Follower::default();
    f.update(10.2, Reading::Locked, 0.9, 6.0, 0.0, 0.0, &off);
    f.set_end(Some(10.95));
    f.update(10.6, Reading::Paused, 0.9, 6.0, 0.5, 0.5, &off);
    assert!(!f.parked(), "off");
    assert_eq!(f.update(11.1, Reading::Locked, 0.9, 6.0, 1.5, 1.5, &off), Jump::Glide);
}

#[test]
fn uncertainty_grows_while_drifting() {
    assert!(uncertainty(Reading::Locked, 1.0, 0.0) < uncertainty(Reading::Tentative, 1.0, 0.0));
    assert!(uncertainty(Reading::Drifting, 1.0, 2.0) > uncertainty(Reading::Drifting, 1.0, 0.5));
    assert!(uncertainty(Reading::Drifting, 1.0, 99.0) <= 4.0);
}

// Plans, the voice and the dim (DESIGN §35).

const F: f64 = 1.0 / 60.0;

/// A voice level every 40 ms: a reader (a consonant at the floor in every third frame), or a pause.
fn reading(t: f64) -> f32 {
    if (t / 0.04).round() as i64 % 3 != 0 { -30.0 } else { -52.0 }
}

fn silent(_: f64) -> f32 {
    -52.0
}

/// Ticks from `from` for `secs` at 60 a second with a level every 40 ms; the positions drawn and their times.
fn play(f: &mut Follower, from: f64, secs: f64, p: &Params, level: fn(f64) -> f32) -> Vec<(f64, f32)> {
    let (mut t, mut next, mut out) = (from, (from / 0.04).floor() * 0.04 + 0.04, Vec::new());
    while t < from + secs - 1e-9 {
        t += F;
        while next <= t + 1e-9 {
            f.voice(next as f32, level(next), next, p);
            next += 0.04;
        }
        if let Some((x, _)) = f.tick(t, F as f32, p) {
            out.push((t, x));
        }
    }
    out
}

/// A follower that has heard 4 s of reading (clock 0 to 4), the presence warmed up.
fn warmed() -> Follower {
    let mut f = Follower::default();
    for k in 0..100 {
        let t = k as f64 * 0.04;
        f.voice(t as f32, reading(t), t, &Params::default());
    }
    f
}

/// A plan on word 10 (four letters of 0.2375 words): the reader at `now`, the evidenced letter's end `ev_end`.
fn plan(seq: u32, now: f32, ev_end: f32, knots: &[(f32, f32)], hold: Option<(f32, f32)>) -> Plan {
    let ev = (now.floor() as u32, ((now.fract() / 0.2375) as u16).min(3));
    Plan { seq, age: 0.1, ev, ev_end, now, knots: knots.to_vec(), hold }
}

fn last(xs: &[(f64, f32)]) -> f32 {
    xs.last().unwrap().1
}

fn most(xs: &[(f64, f32)]) -> f32 {
    xs.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.1))
}

#[test]
fn a_held_letter_is_crept_through_and_left_on_the_next_seq() {
    let p = Params::default();
    let mut f = warmed();
    // The reader enters word 10's last letter, a madd held 1.2 s, and the microphone loses it to the floor.
    f.update_plan(&plan(1, 10.72, 10.95, &[(1.2, 0.23)], Some((0.0, 1.2))), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    let mut held = play(&mut f, 4.0, 1.6, &p, silent);
    assert!(f.dim(5.6) > 0.99, "no dim inside the hold");
    held.extend(play(&mut f, 5.6, 1.4, &p, silent));
    assert!(most(&held) <= 10.95 + 1e-3, "never into the next word: {}", most(&held));
    let at = |t: f64| held.iter().find(|x| x.0 >= t).unwrap().1;
    assert!(at(5.0) > 10.85 && at(5.6) > 10.93, "crept through the hold: {} {}", at(5.0), at(5.6));
    // The next letter heard: a new seq leaves the word.
    f.update_plan(&plan(2, 11.05, 11.24, &[(0.3, 0.19)], None), Reading::Locked, 0.9, 6.0, 7.0, 7.0, &p);
    assert!(last(&play(&mut f, 7.0, 0.5, &p, reading)) > 11.05);
}

#[test]
fn a_plan_never_runs_past_its_evidence_the_ayah_end_or_the_stop() {
    let p = Params { fresh: 0.0, ..Params::default() };
    let far = plan(1, 10.1, 10.2, &[(2.0, 3.0)], None);
    for (end, stop, cap) in [(None, None, 10.2 + p.max_ahead), (Some(10.6), None, 10.6), (Some(10.95), Some(10.4), 10.4)] {
        let mut f = warmed();
        f.update_plan(&far, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        f.set_end(end);
        f.set_stop(stop);
        let xs = play(&mut f, 4.0, 3.0, &p, reading);
        assert!(most(&xs) <= cap + 1e-3 && last(&xs) > cap - 0.02, "{end:?} {stop:?}: {}", most(&xs));
    }
}

#[test]
fn stale_evidence_waits_at_the_word_end() {
    let crossing = &[(0.3, 0.2), (1.0, 0.6)];
    for (fresh, age, crosses) in [(0.55, 0.5, false), (0.0, 0.5, true), (0.55, 0.0, true)] {
        let p = Params { fresh, ..Params::default() };
        let mut f = warmed();
        f.update_plan(&Plan { age, ..plan(1, 10.8, 10.95, crossing, None) }, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        let x = most(&play(&mut f, 4.0, 2.0, &p, reading));
        assert_eq!(x > 11.0, crosses, "fresh {fresh}, age {age}: {x}");
        if !crosses {
            assert!(x <= 10.95 + 1e-3, "{x}");
        }
    }
}

#[test]
fn the_clock_stops_with_the_voice_and_sound_alone_does_not_resume_a_stale_plan() {
    let p = Params::default();
    let mut f = warmed();
    // 0.45 words a second for 2 s; the reader stops 0.5 s in.
    f.update_plan(&plan(1, 10.0, 10.2, &[(2.0, 0.9)], None), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    play(&mut f, 4.0, 0.5, &p, reading);
    let stopped = play(&mut f, 4.5, 2.0, &p, silent);
    let x = last(&stopped);
    // The clock ran the 0.5 s, the carry and the ease: no further.
    assert!(x > 10.25 && x < 10.0 + 0.45 * (0.5 + p.quiet_carry as f32 + 0.1), "{x}");
    assert!((most(&stopped[stopped.len() / 2..]) - x).abs() < 1e-3, "at rest");
    // Sound again (a breath, a cough, a restart elsewhere): nothing moves until news.
    let again = play(&mut f, 6.5, 1.0, &p, reading);
    assert!((most(&again) - x).abs() < 1e-3, "{} from {x}", most(&again));
    f.update_plan(&plan(2, 10.5, 10.7, &[(0.4, 0.2)], None), Reading::Locked, 0.9, 6.0, 7.5, 7.5, &p);
    assert!(last(&play(&mut f, 7.5, 0.5, &p, reading)) > 10.55);
}

#[test]
fn a_paused_reader_is_not_stepped_back_inside_the_word_nor_from_just_past_it() {
    let p = Params::default();
    // Inside a held letter (the word's last), then Paused with the reader's letter behind the pointer.
    let mut f = warmed();
    f.update_plan(&plan(1, 10.72, 10.95, &[(1.0, 0.2)], Some((-0.2, 1.0))), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    let before = last(&play(&mut f, 4.0, 0.7, &p, reading));
    f.update(10.6, Reading::Paused, 0.9, 6.0, 4.7, 4.7, &p);
    let paused = play(&mut f, 4.7, 2.0, &p, silent);
    assert!(paused.iter().all(|x| x.1 >= before - 1e-4), "nothing back from {before}: {}", paused.iter().fold(f32::INFINITY, |m, x| m.min(x.1)));
    // Past the word's end, a little (rests) or more than `rest` (back to the end).
    for (reach, rests) in [(0.25, true), (0.55, false)] {
        let mut f = warmed();
        f.update_plan(&Plan { age: 0.0, ..plan(1, 10.9, 10.95, &[(0.5, reach)], None) }, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        let before = last(&play(&mut f, 4.0, 1.0, &p, reading));
        assert!(before > 11.0, "{before}");
        f.update(10.83, Reading::Paused, 0.9, 6.0, 5.0, 5.0, &p);
        let x = last(&play(&mut f, 5.0, 2.0, &p, silent));
        if rests {
            assert!((x - before).abs() < 1e-3, "rests at {before}: {x}");
        } else {
            assert!((x - 10.95).abs() < 0.02, "back to the word's end: {x}");
        }
    }
    // Without plans a paused reader is eased back to at once, as before.
    let mut old = Follower::default();
    old.update(10.9, Reading::Locked, 0.9, 6.0, 0.0, 0.0, &p);
    play(&mut old, 0.0, 1.0, &p, reading);
    old.update(10.6, Reading::Paused, 0.9, 6.0, 1.0, 1.0, &p);
    assert!(last(&play(&mut old, 1.0, 1.0, &p, silent)) < 10.65);
}

#[test]
fn a_tentative_excursion_waits_a_block_and_its_return_is_followed_at_once() {
    let p = Params::default();
    let locked = |f: &mut Follower, seq, now: f32, t: f64| {
        let pl = Plan { ev: (20, 1), ev_end: 20.475, ..plan(seq, now, 0.0, &[(0.3, 0.1)], None) };
        f.update_plan(&pl, Reading::Locked, 0.9, 6.0, t as f32, t, &p);
    };
    // Taken back by the next message: never shown.
    let mut f = warmed();
    locked(&mut f, 1, 20.3, 4.0);
    play(&mut f, 4.0, 0.32, &p, reading);
    f.update(23.5, Reading::Tentative, 0.5, 6.0, 4.32, 4.32, &p);
    let held = play(&mut f, 4.32, 0.3, &p, reading);
    locked(&mut f, 2, 20.6, 4.62);
    let back = play(&mut f, 4.62, 1.0, &p, reading);
    assert!(most(&held).max(most(&back)) < 21.0, "{} {}", most(&held), most(&back));
    // Not taken back within the block: shown, and the message back near the place left is followed at once.
    let mut f = warmed();
    locked(&mut f, 1, 20.3, 4.0);
    play(&mut f, 4.0, 0.32, &p, reading);
    f.update(23.5, Reading::Tentative, 0.5, 6.0, 4.32, 4.32, &p);
    let out = play(&mut f, 4.32, 1.0, &p, reading);
    assert!(out.iter().find(|x| x.0 >= 4.6).unwrap().1 < 21.0 && last(&out) > 22.5, "a block late: {}", last(&out));
    f.update(20.7, Reading::Locked, 0.9, 6.0, 5.32, 5.32, &p);
    let home = play(&mut f, 5.32, 0.8, &p, reading);
    assert!(last(&home) < 21.5, "back without the wait: {}", last(&home));
}

#[test]
fn it_dims_in_silence_and_comes_back_and_not_inside_a_hold() {
    let p = Params::default();
    let mut f = warmed();
    f.update_plan(&plan(1, 10.1, 10.2, &[(0.3, 0.1)], None), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    play(&mut f, 4.0, 1.0, &p, reading);
    assert!(f.dim(5.0) > 0.999);
    // The voice gone (its carry over at about 5.2 s): nothing for the delay, then down to `quiet_dim`.
    play(&mut f, 5.0, 1.1, &p, silent);
    assert!(f.dim(6.1) > 0.99, "not before the delay: {}", f.dim(6.1));
    play(&mut f, 6.1, 1.5, &p, silent);
    assert!((f.dim(7.6) - p.quiet_dim).abs() < 0.05 && f.dim(7.6) < 0.4, "{}", f.dim(7.6));
    // Back once the voice has been heard for a blip (a click does not undim).
    play(&mut f, 7.6, 0.6, &p, reading);
    assert!(f.dim(8.2) > 0.95, "back: {}", f.dim(8.2));
    // A long hold in silence: never dimmed while the plan is in it.
    let mut f = warmed();
    f.update_plan(&plan(1, 10.72, 10.95, &[(3.0, 0.23)], Some((0.0, 3.0))), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    play(&mut f, 4.0, 4.0, &p, silent);
    assert!(f.dim(8.0) > 0.999, "{}", f.dim(8.0));
    // 100% is never.
    let never = Params { quiet_dim: 1.0, ..p };
    let mut f = warmed();
    f.update_plan(&plan(1, 10.1, 10.2, &[(0.3, 0.1)], None), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &never);
    play(&mut f, 4.0, 5.0, &never, silent);
    assert!(f.dim(9.0) > 0.999);
}

#[test]
fn without_plans_the_run_on_counts_only_while_the_voice_is_present() {
    let p = Params::default();
    let read = |voiced: bool| {
        let mut f = warmed();
        for k in 0..6 {
            let t = 4.0 + f64::from(k) * 0.32;
            f.update(10.0 + k as f32 * 0.4, Reading::Locked, 1.0, 7.0, t as f32, t, &p);
            if k < 5 {
                play(&mut f, t, 0.32, &p, reading);
            }
        }
        // The last place at 12.0 and the reader stops there: the run-on stops with the voice (its carry and ease).
        last(&play(&mut f, 5.6, 2.0, &p, if voiced { reading } else { silent }))
    };
    let (on, stopped) = (read(true), read(false));
    assert!((on - (12.0 + p.max_ahead)).abs() < 0.01 && stopped < 12.0 + 0.7 * p.max_ahead, "{on} {stopped}");
    // Drifting has no run-on of its own once plans have come.
    let mut g = warmed();
    g.update_plan(&plan(1, 10.1, 10.2, &[], None), Reading::Locked, 0.9, 7.0, 4.0, 4.0, &p);
    g.update(10.5, Reading::Drifting, 0.5, 7.0, 4.32, 4.32, &p);
    let x = most(&play(&mut g, 4.32, 1.5, &p, reading));
    assert!(x <= 10.5 + 1e-3 && x > 10.45, "{x}");
}

/// Presence and the dim off: the plan's arithmetic alone.
fn plain() -> Params {
    Params { voice: false, quiet_dim: 1.0, ..Params::default() }
}

#[test]
fn a_stale_plan_already_in_the_next_word_goes_on() {
    // Its evidence aged, a plan is held at the evidenced word's end only while the plan itself (not the glide trailing
    // it) is still inside that word: here `now` is already 0.07 into the next.
    let p = plain();
    let mut f = Follower::default();
    f.update_plan(&Plan { age: 0.0, ..plan(1, 10.5, 10.7125, &[], None) }, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    run(&mut f, 4.0, 2.0, &p);
    let on = Plan { seq: 2, age: 0.4, ev: (10, 3), ev_end: 10.95, now: 11.07, knots: vec![(0.5, 0.2)], hold: None };
    f.update_plan(&on, Reading::Locked, 0.9, 6.0, 6.0, 6.0, &p);
    let most = (1..=90).map(|k| f.tick(6.0 + f64::from(k) * F, F as f32, &p).unwrap().0).fold(f32::MIN, f32::max);
    assert!(most > 11.2, "{most}");
}

#[test]
fn a_goal_near_the_end_of_the_quran_is_reached() {
    // From word 65,536 on an f32 is spaced 0.0078: a glide's step under half that would be lost, 0.05 word short.
    let p = plain();
    for w in [10u32, 30_000, 72_500, 77_400] {
        let wf = w as f32;
        let mut f = Follower::default();
        f.update_plan(&Plan { seq: 1, age: 0.0, ev: (w, 0), ev_end: wf + 0.2375, now: wf + 0.1, knots: vec![(0.3, 0.3)], hold: None }, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        let x = run(&mut f, 4.0, 3.0, &p);
        assert!(((wf + 0.1) + 0.3 - x).abs() < 0.005, "word {w}: {x}");
    }
}

#[test]
fn the_line_stop_holds_against_the_plans_lead() {
    // The evidence on a line's last word (102), the plan already past the line's end by the display lead: the pointer
    // stays on the line, a first message (a respawn) too.
    let p = Params::default();
    for now in [102.8f32, 103.1] {
        let mut f = warmed();
        let pl = Plan { seq: 1, age: 0.1, ev: (102, 3), ev_end: 102.95, now, knots: vec![(0.3, 0.1), (0.8, 0.3)], hold: None };
        f.update_plan(&pl, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        f.set_end(Some(110.95));
        f.set_stop(Some(102.95));
        let xs = play(&mut f, 4.0, 1.0, &p, reading);
        assert!(most(&xs) <= 102.95 + 1e-3 && last(&xs) > 102.9, "now {now}: {}", most(&xs));
    }
}

#[test]
fn plans_turned_off_move_as_if_none_had_come() {
    let on = plain();
    let off = Params { plan: false, ..on };
    let drawn = |had_plan: bool| {
        let mut f = Follower::default();
        for k in 0..6 {
            let t = f64::from(k) * 0.32;
            f.update(10.0 + k as f32 * 0.4, Reading::Locked, 0.9, 7.6, t as f32, t, &off);
            run(&mut f, t, 0.32, &off);
        }
        if had_plan {
            f.update_plan(&Plan { seq: 1, age: 0.1, ev: (12, 0), ev_end: 12.2, now: 12.1, knots: vec![(0.3, 0.1)], hold: None }, Reading::Locked, 0.9, 7.6, 1.92, 1.92, &on);
        } else {
            f.update(12.1, Reading::Locked, 0.9, 7.6, 1.92, 1.92, &off);
        }
        run(&mut f, 1.92, 0.32, &off);
        // Plans off from here: Drifting runs on again, a Tentative jump is shown at once.
        f.update(12.3, Reading::Drifting, 0.5, 7.6, 2.24, 2.24, &off);
        let drift = run(&mut f, 2.24, 1.0, &off);
        f.update(12.6, Reading::Locked, 0.9, 7.6, 3.24, 3.24, &off);
        run(&mut f, 3.24, 0.1, &off);
        f.update(15.8, Reading::Tentative, 0.5, 7.6, 3.34, 3.34, &off);
        (drift, run(&mut f, 3.34, 0.2, &off))
    };
    let (never, after) = (drawn(false), drawn(true));
    assert!((never.0 - after.0).abs() < 0.02 && (never.1 - after.1).abs() < 0.05 && after.0 > 12.6 && after.1 > 13.5, "{never:?} {after:?}");
}

#[test]
fn it_dims_by_the_level_whether_or_not_the_run_on_is_held() {
    for voice in [false, true] {
        let p = Params { voice, ..Params::default() };
        let mut f = warmed();
        f.update(10.2, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        play(&mut f, 4.0, 1.0, &p, reading);
        play(&mut f, 5.0, 2.6, &p, silent);
        assert!(f.dim(7.6) < 0.4, "voice held {voice}: {}", f.dim(7.6));
    }
}

#[test]
fn the_same_seq_after_a_long_pause_is_no_news() {
    let p = Params::default();
    let mut f = warmed();
    // The reader stops inside word 10, heard on its second letter; the plan would run on into word 11.
    let pl = Plan { seq: 7, age: 0.1, ev: (10, 1), ev_end: 10.475, now: 10.4, knots: vec![(0.4, 0.3), (1.0, 0.75)], hold: None };
    f.update_plan(&pl, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    play(&mut f, 4.0, 0.3, &p, reading);
    f.update(10.4, Reading::Paused, 0.9, 6.0, 4.3, 4.3, &p);
    let before = last(&play(&mut f, 4.3, 6.0, &p, silent));
    assert!(f.dim(10.3) < 0.4, "dimmed in the pause: {}", f.dim(10.3));
    // Locked again 6 s on with the same seq, its `now` run on by its age into the next word; a breath, then quiet.
    let again = Plan { age: 6.4, now: 11.05, ..pl.clone() };
    f.update_plan(&again, Reading::Locked, 0.9, 6.0, 10.3, 10.3, &p);
    let xs = play(&mut f, 10.3, 1.5, &p, silent);
    assert!(most(&xs) <= before + 1e-3, "{before} then {}", most(&xs));
    assert!(f.dim(11.8) < 0.4, "no undim: {}", f.dim(11.8));
    // The same with a message between (the plan set aside by a Tentative one): still no news.
    let mut g = warmed();
    g.update_plan(&pl, Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    play(&mut g, 4.0, 0.3, &p, reading);
    g.update(10.45, Reading::Tentative, 0.6, 6.0, 4.3, 4.3, &p);
    let before = last(&play(&mut g, 4.3, 0.32, &p, reading));
    g.update_plan(&again, Reading::Locked, 0.9, 6.0, 4.62, 4.62, &p);
    assert!(most(&play(&mut g, 4.62, 1.0, &p, reading)) <= before.max(pl.ev_end) + 1e-3);
}

/// Silence from 5 s, a click at 5.6 s and two loud frames at 5.92 and 5.96 s.
fn clicks(t: f64) -> f32 {
    if (t - 5.6).abs() < 0.01 || (t - 5.92).abs() < 0.01 || (t - 5.96).abs() < 0.01 { -30.0 } else { -52.0 }
}

#[test]
fn a_click_in_a_pause_neither_moves_the_plan_nor_restarts_the_dim() {
    let p = Params::default();
    let pause = |level: fn(f64) -> f32| {
        let mut f = warmed();
        f.update_plan(&plan(1, 10.1, 10.95, &[(2.0, 0.8)], None), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        play(&mut f, 4.0, 1.0, &p, reading);
        let x = last(&play(&mut f, 5.0, 1.6, &p, level));
        (x, f.dim(6.6))
    };
    let ((quiet, dim_quiet), (clicked, dim_clicked)) = (pause(silent), pause(clicks));
    assert!((clicked - quiet).abs() < 1e-4 && dim_clicked < 0.6 && (dim_clicked - dim_quiet).abs() < 0.01, "{quiet} {dim_quiet}, {clicked} {dim_clicked}");
}

#[test]
fn news_in_a_long_silence_waits_for_the_voice() {
    // The tracker steps on in a pause of 2 s (hearing the room): nothing moves until the reader is heard again.
    let p = Params::default();
    let mut f = warmed();
    f.update_plan(&plan(1, 10.6, 10.7125, &[(0.3, 0.1)], None), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    play(&mut f, 4.0, 0.5, &p, reading);
    let rest = last(&play(&mut f, 4.5, 1.8, &p, silent));
    f.update_plan(&Plan { age: 0.05, ..plan(2, 11.3, 11.475, &[(0.3, 0.2)], None) }, Reading::Locked, 0.9, 6.0, 6.3, 6.3, &p);
    let quiet = play(&mut f, 6.3, 0.6, &p, silent);
    assert!(most(&quiet) <= rest + 1e-3, "{rest} then {}", most(&quiet));
    // A far jump heard there lands and stays, not pulled back to where the first news found the pointer; with the voice
    // back it goes on, the hold let go without a jump.
    f.update(30.5, Reading::Tentative, 0.5, 6.0, 6.9, 6.9, &p);
    let far = play(&mut f, 6.9, 2.0, &p, silent);
    assert!(far.iter().all(|x| (x.1 - 30.5).abs() < 1e-3), "{:?}", far.last());
    let back = play(&mut f, 8.9, 1.0, &p, reading);
    assert!(back.windows(2).all(|w| (w[1].1 - w[0].1).abs() < 0.1), "{back:?}");
    // Shorter silences keep following the tracker: the evidence of the last sounds comes late.
    let mut g = warmed();
    g.update_plan(&plan(1, 10.6, 10.7125, &[(0.3, 0.1)], None), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
    play(&mut g, 4.0, 0.5, &p, reading);
    play(&mut g, 4.5, 0.5, &p, silent);
    g.update_plan(&Plan { age: 0.05, ..plan(2, 11.3, 11.475, &[(0.3, 0.2)], None) }, Reading::Locked, 0.9, 6.0, 5.0, 5.0, &p);
    assert!(last(&play(&mut g, 5.0, 0.6, &p, silent)) > 11.2);
}

#[test]
fn a_new_plans_step_enters_its_word_sooner_with_catch() {
    // A step of 0.5 word, the next word 0.4 on: the glide's exponential takes 0.5 s to enter it, its starting pace 0.26 s.
    let entered = |catch: f32| {
        let p = Params { catch, ..plain() };
        let mut f = Follower::default();
        f.update_plan(&plan(1, 10.6, 10.7125, &[], None), Reading::Locked, 0.9, 6.0, 4.0, 4.0, &p);
        run(&mut f, 4.0, 1.0, &p);
        f.update_plan(&Plan { seq: 2, age: 0.0, ev: (11, 0), ev_end: 11.2375, now: 11.1, knots: vec![], hold: None }, Reading::Locked, 0.9, 6.0, 5.0, 5.0, &p);
        let xs: Vec<f32> = (1..=60).map(|k| f.tick(5.0 + f64::from(k) * F, F as f32, &p).unwrap().0).collect();
        (xs.iter().position(|&x| x >= 11.0).unwrap() + 1) as f64 * F
    };
    let (glide, caught) = (entered(0.0), entered(0.8));
    assert!(glide > 0.45 && caught < 0.3, "{glide} {caught}");
}
