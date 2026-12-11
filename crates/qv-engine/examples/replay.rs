//! Feeds a recording through the engine the way a live caller would (2048-sample chunks at its own
//! rate) and prints when it first locked and how many words of each ayah it showed locked.
//! `replay <run dir> <reference> <wav> [--raw]`: `--raw` skips the band limit (the old browser path).
//! With QV_REPLAY_PLAYER=1 (and QV_X_PLAN) it also prints each plan, each voice level as the display gets it, and
//! every 40 ms where today's follower and the plan played plainly (`qv_track::player`) are, in words. With plans the
//! trace's display is the follower as quran-eg plays them (`qv_motion` with the plans and the voice,
//! `Params::from_env`, DESIGN §35) and its opacity, and the 40 ms lines add it beside today's.
use std::collections::{BTreeMap, BTreeSet};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [run, reference, wav, ..] = &args[..] else { return Err("usage: replay <run dir> <reference> <wav> [--raw]".into()) };
    let read = |f: &str| std::fs::read_to_string(std::path::Path::new(run).join(f));
    let mut engine = qv_engine::Engine::new(std::fs::read(std::path::Path::new(run).join("model.bpk"))?, &read("config.json")?, &read("norm.json")?, &std::fs::read(reference)?)?;
    if args.iter().any(|a| a == "--raw") {
        engine = engine.without_band_limit();
    }
    let (x, rate) = qv_audio::decode(Box::new(std::fs::File::open(wav)?))?;
    let (mut first, mut words) = (None, BTreeMap::<(u16, u16), BTreeSet<u16>>::new());
    // QV_REPLAY_TRACE=<from>,<to> (s): every message in that window, with where the displayed pointer
    // (the qv-motion follower, ticked at 60 Hz in audio time) is.
    let trace: Option<(f32, f32)> = std::env::var("QV_REPLAY_TRACE").ok().and_then(|v| {
        let (a, b) = v.split_once(',')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    });
    let lead: f32 = std::env::var("QV_REPLAY_LEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let (mut follower, params) = (qv_motion::Follower::default(), qv_motion::Params::default());
    let (plans, mp, mut display) = (engine.plans(), qv_motion::Params::from_env(), qv_motion::Follower::default());
    // The last pointer shown (a plan alone carries no state): its reading, confidence and speed.
    let mut shown_as: Option<(qv_motion::Reading, f32, f32)> = None;
    let motion_plan = |p: &qv_engine::Plan| qv_motion::Plan { seq: p.seq, age: p.age, ev: p.ev, ev_end: p.ev_end, now: p.now, knots: p.knots.clone(), hold: p.hold };
    let mut clock = 0.0f64;
    let locs = engine.locs().to_vec();
    let mut heard = 0.0f32;
    // The word after the last of `w`'s ayah, less 0.05: where the follower and the player stop.
    let end = |w: u32| w as f32 + locs[w as usize + 1..].iter().take_while(|l| (l.0, l.1) == (locs[w as usize].0, locs[w as usize].1)).count() as f32 + 0.95;
    let played = std::env::var("QV_REPLAY_PLAYER").is_ok_and(|v| v != "0");
    let (mut player, mut voices, mut frame) = (qv_track::player::Player::default(), std::collections::VecDeque::new(), 0u64);
    let print_plan = |t: f32, kind: &str, p: &qv_engine::Plan| {
        let knots: Vec<String> = p.knots.iter().map(|k| format!("{:.2}:{:+.3}", k.0, k.1)).collect();
        let hold = p.hold.map_or(String::new(), |(a, b)| format!(" hold {a:.2},{b:.2}"));
        println!("  {t:6.2} {kind} seq {} ev {}:{} age {:.2} now {:.3} ev_end {:.3}{hold} knots {}", p.seq, p.ev.0, p.ev.1, p.age, p.now, p.ev_end, knots.join(" "));
    };
    for chunk in x.chunks(2048) {
        heard += chunk.len() as f32 / rate as f32;
        let msg = engine.push(chunk, rate, lead);
        let replan = engine.replan();
        if played || plans {
            voices.extend(engine.voice());
        }
        if played {
            let now = f64::from(heard);
            if let Some(h) = &msg {
                if let Some(p) = &h.plan {
                    print_plan(h.t, "plan", p);
                }
                let state = Some(h.state).filter(|&s| h.loc.0 > 0 && s != qv_engine::State::Searching);
                let frac = if h.letters > 0 { ((f32::from(h.letter) + 0.5) / f32::from(h.letters)).min(0.95) } else { 0.5 };
                player.pointer(now, state, h.word as f32 + frac, h.plan.as_ref(), end(h.word));
            }
            if let Some(p) = &replan {
                print_plan(heard, "replan", p);
                player.replan(now, p, end(p.ev.0));
            }
        }
        if let Some(h) = &msg
            && h.loc.0 > 0
        {
            let reading = match h.state {
                qv_engine::State::Locked => Some(qv_motion::Reading::Locked),
                qv_engine::State::Tentative => Some(qv_motion::Reading::Tentative),
                qv_engine::State::Drifting => Some(qv_motion::Reading::Drifting),
                qv_engine::State::Paused => Some(qv_motion::Reading::Paused),
                qv_engine::State::Searching => None,
            };
            match reading {
                Some(r) => {
                    let frac = if h.letters > 0 { ((f32::from(h.letter) + 0.5) / f32::from(h.letters)).min(0.95) } else { 0.5 };
                    follower.update(h.word as f32 + frac, r, h.conf, h.speed, h.t, f64::from(heard), &params);
                    follower.set_end(Some(end(h.word)));
                    if plans {
                        match h.plan.as_ref().filter(|_| mp.plan && r == qv_motion::Reading::Locked) {
                            Some(p) => display.update_plan(&motion_plan(p), r, h.conf, h.speed, h.t, f64::from(heard), &mp),
                            None => display.update(h.word as f32 + frac, r, h.conf, h.speed, h.t, f64::from(heard), &mp),
                        };
                        display.set_end(Some(end(h.word)));
                    }
                    shown_as = Some((r, h.conf, h.speed));
                }
                None => {
                    follower.hide();
                    display.hide();
                    shown_as = None;
                }
            }
        }
        if let (Some(p), Some((r, conf, speed))) = (replan.as_ref().filter(|_| plans && mp.plan), shown_as) {
            display.update_plan(&motion_plan(p), r, conf, speed, heard, f64::from(heard), &mp);
            display.set_end(Some(end(p.ev.0)));
        }
        while clock < f64::from(heard) {
            clock += 1.0 / 60.0;
            let shown = follower.tick(clock, 1.0 / 60.0, &params);
            // A frame's voice level reaches the display 0.06 s after the frame ends.
            while voices.front().is_some_and(|&(t, _)| f64::from(t) + 0.06 <= clock) {
                let (t, db) = voices.pop_front().unwrap();
                player.voice(db / 4.343);
                if plans {
                    display.voice(t, db, clock, &mp);
                    if played {
                        println!("  {clock} voice {t} {db}");
                    }
                }
            }
            let drawn = if plans { display.tick(clock, 1.0 / 60.0, &mp).map(|(x, _)| (x, display.dim(clock))) } else { shown.map(|(x, _)| (x, 1.0)) };
            if played {
                let x = player.tick(clock, 1.0 / 60.0);
                if clock >= (frame + 1) as f64 * 0.04 {
                    frame += 1;
                    let also = drawn.filter(|_| plans).map_or(String::new(), |(x, d)| format!(" display {x:.3} dim {d:.3}"));
                    println!("  {:6.2} frame follower {:.3} player {x:.3}{also}", frame as f64 * 0.04, shown.map_or(f32::NAN, |s| s.0));
                }
            }
            if let (Some((a, b)), Some((x, d))) = (trace, drawn)
                && clock as f32 >= a
                && clock as f32 <= b
                && (clock * 60.0).round() as i64 % 15 == 0
            {
                let l = locs.get(x.max(0.0) as usize).copied().unwrap_or_default();
                let dim = if plans { format!(" dim {d:.2}") } else { String::new() };
                println!("  {clock:6.2} display {}:{}:{} (+{:.2}){dim}", l.0, l.1, l.2, x - x.floor());
            }
        }
        if let (Some((a, b)), Some(h)) = (trace, &msg)
            && h.t >= a
            && h.t <= b
        {
            println!("  {:6.2} heard {}:{}:{} letter {}/{} {:?} conf {:.2}", h.t, h.loc.0, h.loc.1, h.loc.2, h.letter, h.letters, h.state, h.conf);
        }
        if let Some(h) = msg
            && h.state == qv_engine::State::Locked
            && h.loc.0 > 0
        {
            first.get_or_insert(h.t);
            words.entry((h.loc.0, h.loc.1)).or_default().insert(h.loc.2);
        }
    }
    let shown: Vec<String> = words.iter().filter(|(_, w)| w.len() > 1).map(|((s, a), w)| format!("{s}:{a}={}", w.len())).collect();
    println!("first lock {} | words shown locked: {}", first.map_or("never".into(), |t| format!("{t:.2} s")), shown.join(" "));
    Ok(())
}
