//! Feeds a recording through the engine the way a live caller would (2048-sample chunks at its own
//! rate) and prints when it first locked and how many words of each ayah it showed locked.
//! `replay <run dir> <reference> <wav> [--raw]`: `--raw` skips the band limit (the old browser path).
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
    let mut clock = 0.0f64;
    let locs = engine.locs().to_vec();
    let mut heard = 0.0f32;
    for chunk in x.chunks(2048) {
        heard += chunk.len() as f32 / rate as f32;
        let msg = engine.push(chunk, rate, lead);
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
                    let rest = locs[h.word as usize + 1..].iter().take_while(|l| (l.0, l.1) == (h.loc.0, h.loc.1)).count();
                    follower.set_end(Some(h.word as f32 + rest as f32 + 0.95));
                }
                None => follower.hide(),
            }
        }
        while clock < f64::from(heard) {
            clock += 1.0 / 60.0;
            let shown = follower.tick(clock, 1.0 / 60.0, &params);
            if let (Some((a, b)), Some((x, _))) = (trace, shown)
                && clock as f32 >= a
                && clock as f32 <= b
                && (clock * 60.0).round() as i64 % 15 == 0
            {
                let l = locs.get(x.max(0.0) as usize).copied().unwrap_or_default();
                println!("  {clock:6.2} display {}:{}:{} (+{:.2})", l.0, l.1, l.2, x - x.floor());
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
