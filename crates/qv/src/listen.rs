use crate::infer::{Listener, frame_energy};
use anyhow::Result;
use qv_audio::fbank::{Fbank, N_MELS};
use qv_text::reference::Reference;
use crate::feedback::{Gate, Session};
use qv_track::{Chain, Options, Pointer, State, Tracker};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use tungstenite::{Message, WebSocket};

type Clients = Arc<Mutex<Vec<WebSocket<TcpStream>>>>;

fn serve(port: u16, clients: Clients) -> Result<()> {
    let server = TcpListener::bind(("127.0.0.1", port))?;
    std::thread::spawn(move || {
        for stream in server.incoming().flatten() {
            if let Ok(ws) = tungstenite::accept(stream) {
                let _ = ws.get_ref().set_nonblocking(true);
                clients.lock().unwrap().push(ws);
            }
        }
    });
    Ok(())
}

/// `t`: audio time (s) the pointer describes; `lat`: measured delay from that audio reaching the
/// listener to this message (s), which the display lead already compensates.
fn pointer_json(p: &Pointer, letters: u16, t: f32, lat: f32, chain: &Chain) -> String {
    let alts: Vec<String> = p.alts[..p.n_alts as usize]
        .iter()
        .map(|&w| {
            let (s, a, x) = chain.loc[w as usize];
            format!(r#""{s}:{a}:{x}""#)
        })
        .collect();
    // Sliding into a look-alike ayah: where the shared phrase ended, and where the reader went.
    let slid = p.slid.map_or(String::new(), |(f, t)| {
        let l = |w: u32| { let (s, a, x) = chain.loc[w as usize]; format!(r#""{s}:{a}:{x}""#) };
        format!(r#","slid":[{},{}]"#, l(f), l(t))
    });
    format!(
        r#"{{"loc":"{}:{}:{}","word":{},"letter":{},"letters":{},"state":"{:?}","conf":{:.3},"speed":{:.2},"t":{t:.2},"lat":{lat:.3},"alts":[{}]{}}}"#,
        p.loc.0, p.loc.1, p.loc.2, p.word, p.letter, letters, p.state, p.confidence, p.speed, alts.join(","), slid
    )
}

/// Broadcasts `msg` and handles page messages: `{"visible":[..]}`, `{"replay":id}`, `{"feedback":{..}}`.
fn exchange(clients: &Clients, tracker: &mut Tracker, session: &mut Session, samples: &[f32], msg: Option<String>) {
    let mut cs = clients.lock().unwrap();
    cs.retain_mut(|ws| {
        while let Ok(Message::Text(t)) = ws.read() {
            if let Some(range) = parse_visible(t.as_str(), tracker) {
                tracker.set_visible(range);
            } else if let Some(reply) = session.handle(t.as_str(), samples) {
                let _ = ws.send(Message::text(reply));
            }
        }
        match &msg {
            Some(m) => ws.send(Message::text(m.clone())).is_ok() || ws.can_write(),
            None => ws.can_write(),
        }
    });
}

fn parse_visible(t: &str, tracker: &Tracker) -> Option<std::ops::Range<u32>> {
    let v: serde_json::Value = serde_json::from_str(t).ok()?;
    let arr = v.get("visible")?.as_array()?;
    let find = |s: &str| {
        let p: Vec<u16> = s.split(':').filter_map(|x| x.parse().ok()).collect();
        tracker.chain().loc.iter().position(|&l| p.len() == 3 && l == (p[0], p[1], p[2])).map(|i| i as u32)
    };
    Some(find(arr.first()?.as_str()?)?..find(arr.last()?.as_str()?)? + 1)
}

/// Live pointer: microphone (or a file played in real time) → model → tracker → WebSocket.
pub fn run(run_dir: &Path, reference: &Path, port: u16, file: Option<&Path>, experimental: bool, fast: bool, save: Option<&Path>) -> Result<()> {
    let listener = Listener::load(run_dir, None)?;
    let r = Reference::load(reference)?;
    let mut tracker = Tracker::new(Chain::new(&r), Options { lead_secs: 0.2, ..Options::default() });
    let clients: Clients = Arc::default();
    serve(port, clients.clone())?;
    println!("pointer on ws://127.0.0.1:{port}");

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let _mic;
    if let Some(f) = file {
        let x = qv_audio::decode_file_16k(f)?;
        std::thread::spawn(move || {
            for c in x.chunks(1600) {
                if !fast {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                if tx.send(c.to_vec()).is_err() {
                    return;
                }
            }
        });
    } else {
        _mic = microphone(tx)?;
    }

    let mut session = Session::new(Path::new("data/feedback"))?;
    session.experimental = experimental;
    let mut logp: Vec<[f32; crate::infer::CLASSES]> = Vec::new();
    let mut energies: Vec<f32> = Vec::new();
    let mut gates: Vec<Gate> = Vec::new();
    let mut stretch: Option<(usize, u32, u32)> = None;
    let mut last_pause: Option<usize> = None;
    let fbank = Fbank::new();
    let mut levels: Vec<f32> = Vec::new();
    let mut stream = qv_model::StreamState::new(listener.left);
    let mut samples: Vec<f32> = Vec::new();
    let mut feats: Vec<f32> = Vec::new();
    let mut done = 0usize;
    // Arrival time of each audio chunk, for measuring end-to-end latency.
    let mut arrivals: Vec<(usize, std::time::Instant)> = Vec::new();
    let mut latency = 0.25f32;
    let mut saved = 0usize;
    for chunk in rx {
        samples.extend(chunk);
        if let Some(path) = save.filter(|_| samples.len() - saved >= 5 * 16000) {
            std::fs::write(path, crate::feedback::wav16(&samples))?;
            saved = samples.len();
        }
        arrivals.push((samples.len(), std::time::Instant::now()));
        if arrivals.len() > 400 {
            arrivals.drain(..200);
        }
        let have = Fbank::num_frames(samples.len());
        let computed = feats.len() / N_MELS;
        if have > computed {
            let from = computed * 160;
            let to = (have - 1) * 160 + 400;
            let mut new = fbank.compute(&samples[from..to]);
            levels.extend(new.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32));
            if levels.len() > 1000 {
                levels.drain(..levels.len() - 1000);
            }
            // Running level match over the last 10 s (the streaming form of Listener::match_level).
            let mut sorted = levels.clone();
            sorted.sort_by(f32::total_cmp);
            let speech = sorted[sorted.len() / 2..].iter().sum::<f32>() / (sorted.len() - sorted.len() / 2) as f32;
            let shift = listener.speech_level - speech;
            new.iter_mut().for_each(|v| *v += shift);
            feats.extend(new);
        }
        let total_out = qv_model::out_frames(feats.len() / N_MELS);
        let step = listener.chunk;
        while total_out >= done + step + 1 && (4 * done + 4 * step + 3) * N_MELS <= feats.len() {
            let rows = listener.stream_block(&feats, done, &mut stream);
            let mut last = None;
            let mut findings = None;
            let mut tariq_msg = None;
            for (k, row) in rows.iter().enumerate() {
                logp.push(*row);
                let f = done + k;
                energies.push(frame_energy(&feats, f));
                let rows = &feats[(f * 4).min(feats.len() / N_MELS - 1) * N_MELS..((f * 4 + 4).min(feats.len() / N_MELS)) * N_MELS];
                let n = (rows.len() / N_MELS).max(1) as f32;
                let mut flat = 0.0;
                for r in rows.chunks(N_MELS) {
                    let geo = r.iter().sum::<f32>() / N_MELS as f32;
                    let arith = (r.iter().map(|v| v.exp()).sum::<f32>() / N_MELS as f32).ln();
                    flat += (geo - arith).exp();
                }
                if let Some(p) = tracker.push(row, frame_energy(&feats, f)) {
                    last = Some(p);
                }
                let (q, push) = tracker.quality();
                gates.push(Gate { q, push, flatness: flat / n });
                let p = tracker.current().unwrap();
                let bw = tracker.best_word();
                match (p.state, &mut stretch) {
                    // A relocation (traceback, skip, far jump) ends the stretch: its audio no longer
                    // follows one contiguous word range, so it is not judged.
                    (State::Locked | State::Drifting, Some((_, lo, hi))) if bw + 3 < *lo || bw > *hi + 6 => {
                        stretch = Some((f.saturating_sub(25), bw, bw));
                    }
                    (State::Locked | State::Drifting, Some((f0, lo, hi))) => {
                        *lo = (*lo).min(bw);
                        *hi = (*hi).max(bw);
                        // Long unbroken recitation: check it in pieces (≤ 30 s / 30 words) so the
                        // edit-gain alignments stay cheap; the 2-word edges overlap the next piece.
                        if f - *f0 > 750 || *hi - *lo > 30 {
                            findings = session.check(tracker.chain(), &logp, &energies, &gates, *f0, f + 1, *lo, *hi);
                            let back = (f - *f0).min(100);
                            stretch = Some((f - back, bw.saturating_sub(2), bw));
                        }
                    }
                    // The stretch's audio starts where the preceding pause ended, so its first word is
                    // fully inside the window (a later start made that word look omitted).
                    (State::Locked, None) => stretch = Some((last_pause.filter(|&p| f - p < 250).unwrap_or(f.saturating_sub(25)), bw, bw)),
                    (State::Paused, None) => last_pause = Some(f),
                    (State::Paused, Some((f0, lo, hi))) => {
                        last_pause = Some(f);
                        if *hi > *lo {
                            findings = session.check(tracker.chain(), &logp, &energies, &gates, *f0, f + 1, *lo, *hi);
                            if let Some(t) = session.tariq() {
                                println!("{t}");
                                tariq_msg = Some(t);
                            }
                        }
                        stretch = None;
                    }
                    (State::Searching | State::Tentative, _) => stretch = None,
                    _ => {}
                }
            }
            done += step;
            // Latency of the newest frame: from its last audio sample arriving to now. The display
            // lead is set to it plus the CTC spike delay (~80 ms), so the highlight sits on what is
            // being recited now, not on what was recited when the block closed.
            let last_sample = ((done - 1) * 4 + 7) * 160;
            if let Some(&(_, at)) = arrivals.iter().find(|(n, _)| *n >= last_sample) {
                if !fast {
                    latency += (at.elapsed().as_secs_f32() - latency) * 0.2;
                    tracker.set_lead(latency);
                }
            }
            let t_audio = done as f32 * qv_track::FRAME_SECS;
            let msg = last.map(|p| pointer_json(&p, tracker.chain().word_letters(p.word), t_audio, latency, tracker.chain()));
            if let Some(m) = &msg {
                println!("{m}");
            }
            exchange(&clients, &mut tracker, &mut session, &samples, msg);
            if tariq_msg.is_some() {
                exchange(&clients, &mut tracker, &mut session, &samples, tariq_msg);
            }
            if findings.is_some() {
                println!("{}", findings.as_deref().unwrap());
                exchange(&clients, &mut tracker, &mut session, &samples, findings);
            }
        }
    }
    Ok(())
}

/// Opens the default input device; samples arrive band-limited at 16 kHz on `tx`.
#[cfg(feature = "mic")]
fn microphone(tx: mpsc::Sender<Vec<f32>>) -> Result<cpal::Stream> {
    use anyhow::Context;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    let dev = cpal::default_host().default_input_device().context("no input device")?;
    let cfg = dev.default_input_config()?;
    let (rate, ch) = (cfg.sample_rate(), cfg.channels() as usize);
    println!("mic: {rate} Hz, {ch} ch");
    let mut rs = qv_audio::resample::Stream16k::new(rate);
    let stream = dev.build_input_stream(
        cfg.into(),
        move |data: &[f32], _| {
            let mono: Vec<f32> = data.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
            let out = rs.push(&mono);
            if !out.is_empty() {
                let _ = tx.send(out);
            }
        },
        |e| eprintln!("mic error: {e}"),
        None,
    )?;
    stream.play()?;
    Ok(stream)
}

#[cfg(not(feature = "mic"))]
fn microphone(_tx: mpsc::Sender<Vec<f32>>) -> Result<()> {
    anyhow::bail!("built without the `mic` feature; use --file")
}
