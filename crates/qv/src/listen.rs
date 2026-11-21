use crate::infer::{Listener, frame_energy, frame_voice};
use crate::mic::{self, Chunk, Device, Lag, News, Stall, Status};
use anyhow::Result;
use qv_audio::fbank::{Fbank, N_MELS};
use qv_audio::level::{self, Level};
use qv_text::reference::Reference;
use crate::feedback::{Gate, Session};
use qv_track::plan::{Out, Plan, Sender};
use qv_track::{Chain, Options, Pointer, State, Tracker, timing};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tungstenite::{Message, WebSocket};

/// The connected pages, and the input's status, which a page that connects is told first.
struct Hub {
    clients: Vec<WebSocket<TcpStream>>,
    status: Status,
}

type Clients = Arc<Mutex<Hub>>;

/// CTC spikes trail the sound they mark by about this much (s): the display lead adds it to the
/// measured latency, as the browser engine does.
const SPIKE_DELAY: f32 = 0.08;
/// How long a page may take over its WebSocket handshake.
const HANDSHAKE: Duration = Duration::from_secs(2);

/// Each handshake runs on a thread of its own, so that a client that says nothing holds up no other.
fn serve(port: u16, clients: Clients) -> Result<()> {
    let server = TcpListener::bind(("127.0.0.1", port))?;
    std::thread::spawn(move || {
        for stream in server.incoming().flatten() {
            let clients = clients.clone();
            std::thread::spawn(move || {
                let _ = stream.set_read_timeout(Some(HANDSHAKE));
                if let Ok(mut ws) = tungstenite::accept(stream) {
                    let _ = ws.get_ref().set_nonblocking(true);
                    let mut hub = clients.lock().unwrap();
                    for m in hub.status.greeting() {
                        let _ = ws.send(Message::text(m));
                    }
                    hub.clients.push(ws);
                }
            });
        }
    });
    Ok(())
}

/// Tells every page the input's news as it comes, apart from the decode loop, so that the meter
/// follows the voice and not the model's 320 ms steps; notes the input device's name for `Memory`.
fn relay(clients: Clients, news: Receiver<News>, device: Arc<Mutex<Option<String>>>) {
    std::thread::spawn(move || {
        for n in news {
            if let News::Mic(d) = &n {
                *device.lock().unwrap() = Some(d.name.clone());
            }
            let mut hub = clients.lock().unwrap();
            if let Some(m) = hub.status.tell(n) {
                hub.clients.retain_mut(|ws| ws.send(Message::text(m.clone())).is_ok() || ws.can_write());
            }
        }
    });
}

/// `t`: audio time (s) the pointer describes; `lat`: measured delay from that audio reaching the
/// listener to this message (s); the display lead already adds it, the capture latency and the spike
/// delay. With a plan (QV_X_PLAN, DESIGN §34) the message grows, and every field above keeps its value (`plan_json`).
fn pointer_json(p: &Pointer, letters: u16, t: f32, lat: f32, chain: &Chain, plan: Option<&Plan>) -> String {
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
    let plan = plan.map_or(String::new(), plan_json);
    format!(
        r#"{{"loc":"{}:{}:{}","word":{},"letter":{},"letters":{},"state":"{:?}","conf":{:.3},"speed":{:.2},"t":{t:.2},"lat":{lat:.3},"alts":[{}]{}{plan}}}"#,
        p.loc.0, p.loc.1, p.loc.2, p.word, p.letter, letters, p.state, p.confidence, p.speed, alts.join(","), slid
    )
}

/// A plan's fields: `ev` (the top's word and letter, no lead), `ev_end` (where that letter ends: a client's cap), `seq`,
/// `age`, `now`, `plan` (`[[dt, dx], ..]` after `now`) and `hold`, each after a comma.
fn plan_json(pl: &Plan) -> String {
    let knots: Vec<String> = pl.knots.iter().map(|(dt, dx)| format!("[{dt:.3},{dx:.3}]")).collect();
    let hold = pl.hold.map_or(String::new(), |(a, b)| format!(r#","hold":[{a:.3},{b:.3}]"#));
    let (ev, ev_end) = (pl.ev, pl.ev_end);
    format!(r#","ev":[{},{}],"ev_end":{ev_end:.3},"seq":{},"age":{:.3},"now":{:.3},"plan":[{}]{hold}"#, ev.0, ev.1, pl.seq, pl.age, pl.now, knots.join(","))
}

/// A new plan while the place shown stayed (its seq grew): `{"replan":{"t":..,"ev":..}}`, which older clients, reading
/// pointers by their `loc`, pass over.
fn replan_json(pl: &Plan, t: f32) -> String {
    format!(r#"{{"replan":{{"t":{t:.2}{}}}}}"#, plan_json(pl))
}

/// What goes out at a block's end, as text.
pub(crate) fn out_json(out: &Out, t: f32, lat: f32, chain: &Chain) -> String {
    match out {
        Out::Pointer(p, plan) => pointer_json(p, chain.word_letters(p.word), t, lat, chain, plan.as_ref()),
        Out::Replan(pl) => replan_json(pl, t),
    }
}

/// Sends `msgs` to every page (the voice level, apart from the pointer's exchange).
fn broadcast(clients: &Clients, msgs: &[String]) {
    clients.lock().unwrap().clients.retain_mut(|ws| msgs.iter().all(|m| ws.send(Message::text(m.clone())).is_ok()) || ws.can_write());
}

/// Broadcasts `msg` and handles page messages: `{"visible":[..]}`, `{"want":{..}}` (which sets `voice` when the voice
/// level is asked for), `{"replay":id}`, `{"feedback":{..}}`.
fn exchange(clients: &Clients, tracker: &mut Tracker, session: &mut Session, samples: &[f32], voice: &mut bool, msg: Option<String>) {
    clients.lock().unwrap().clients.retain_mut(|ws| {
        while let Ok(Message::Text(t)) = ws.read() {
            if let Some((range, by_reader)) = parse_visible(t.as_str(), tracker) {
                tracker.set_page(range, by_reader);
            } else if let Some((plans, levels)) = parse_want(t.as_str()) {
                if plans && !tracker.plans() {
                    tracker.start_plans();
                    println!("plans asked for: sending plans and voice levels from here on");
                }
                *voice |= plans || levels;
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

/// A client asking for plans (DESIGN §34: they come with the voice level) or for the voice level alone, as
/// `{"want":{"plans":true,"voice":true}}`. Asked once, they go to every client for the rest of the session: older clients
/// pass them over, and the tracker's pointers are the same with plans or without.
fn parse_want(t: &str) -> Option<(bool, bool)> {
    let v: serde_json::Value = serde_json::from_str(t).ok()?;
    let want = v.get("want")?;
    let on = |k: &str| want.get(k).and_then(serde_json::Value::as_bool).unwrap_or(false);
    Some((on("plans"), on("voice")))
}

/// The words on screen, and whether the reader put them there (`"by":"reader"`; not the pointer's own
/// navigation or scrolling, and not said by older pages).
fn parse_visible(t: &str, tracker: &Tracker) -> Option<(std::ops::Range<u32>, bool)> {
    let v: serde_json::Value = serde_json::from_str(t).ok()?;
    let arr = v.get("visible")?.as_array()?;
    let find = |s: &str| {
        let p: Vec<u16> = s.split(':').filter_map(|x| x.parse().ok()).collect();
        tracker.chain().loc.iter().position(|&l| p.len() == 3 && l == (p[0], p[1], p[2])).map(|i| i as u32)
    };
    let by_reader = v.get("by").and_then(|b| b.as_str()) == Some("reader");
    Some((find(arr.first()?.as_str()?)?..find(arr.last()?.as_str()?)? + 1, by_reader))
}

/// What the listener keeps between sessions (`--state`, DESIGN §33), numbers only: per model file and input device
/// the blank offset and the evidence behind it, and the reader's tempo. Taken at the start as a prior worth 60
/// candidates; written every 30 s once this session has 200 candidates (or a tempo) and 60 s followed Locked.
struct Memory {
    path: PathBuf,
    model: String,
    json: serde_json::Value,
    /// The key the session reads and writes under, once the input device is known.
    key: Option<String>,
    locked_frames: u32,
    saved_at: f32,
}

impl Memory {
    /// None when nothing is measured that could be kept (QV_X_CAL, QV_X_TEMPO off).
    fn open(path: &Path, run_dir: &Path, tracker: &Tracker) -> Option<Memory> {
        if tracker.calibration() == (0.0, 0.0) && tracker.tempo().is_none() {
            return None;
        }
        // FNV-1a of the model file: a new or retrained model starts afresh.
        let bytes = std::fs::read(run_dir.join("model.bpk")).ok()?;
        let model = format!("{:016x}", bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3)));
        let json = std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()).filter(|v| v.is_object()).unwrap_or_else(|| serde_json::json!({}));
        Some(Memory { path: path.to_path_buf(), model, json, key: None, locked_frames: 0, saved_at: 0.0 })
    }

    /// Starts the tracker from what an earlier session kept with this model and device.
    fn start(&mut self, tracker: &mut Tracker, device: &str) {
        let key = format!("{}/{device}", self.model);
        let cal = &self.json["cal"][&key];
        if let (Some(d), Some(_)) = (cal["d"].as_f64(), cal["n"].as_f64()) {
            tracker.set_calibration(d as f32, 60.0);
            println!("calibration from {}: d {d:.2}", self.path.display());
        }
        if let Some(t) = tempo_from(&self.json["tempo"]) {
            tracker.set_tempo(&t);
        }
        self.key = Some(key);
    }

    /// After each block: counts frames followed Locked, and writes the file when due.
    fn note(&mut self, tracker: &Tracker, locked: u32, t: f32) -> Result<()> {
        self.locked_frames += locked;
        let Some(key) = &self.key else { return Ok(()) };
        let (d, n) = tracker.calibration();
        let measured = tracker.calibration_candidates() >= 200;
        let tempo = tracker.tempo().map(|t| t.saved());
        if t - self.saved_at < 30.0 || self.locked_frames < 1500 || (!measured && tempo.is_none()) {
            return Ok(());
        }
        self.saved_at = t;
        if measured {
            if !self.json["cal"].is_object() {
                self.json["cal"] = serde_json::json!({});
            }
            self.json["cal"][key] = serde_json::json!({ "d": d, "n": n });
        }
        if let Some(s) = tempo {
            self.json["tempo"] = tempo_json(&s);
        }
        // Whole or not at all: a listener stopped mid-write leaves the old file.
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&self.json)?)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}

fn tempo_json(s: &timing::Saved) -> serde_json::Value {
    serde_json::json!({
        "beat": s.beat, "n_beat": s.n_beat, "natural": s.natural, "n_natural": s.n_natural,
        "coda": s.coda, "n_coda": s.n_coda, "holds": s.holds, "held": s.held,
    })
}

fn tempo_from(v: &serde_json::Value) -> Option<timing::Saved> {
    let f = |k: &str| v[k].as_f64().map(|x| x as f32);
    let n = |k: &str| v[k].as_u64().map_or(0, |x| x as u32);
    let holds: Vec<Vec<f32>> = serde_json::from_value(v["holds"].clone()).ok()?;
    let held: Vec<bool> = serde_json::from_value(v["held"].clone()).ok()?;
    Some(timing::Saved {
        beat: f("beat")?,
        n_beat: n("n_beat"),
        natural: f("natural"),
        n_natural: n("n_natural"),
        coda: f("coda"),
        n_coda: n("n_coda"),
        holds: holds.try_into().ok()?,
        held: held.try_into().ok()?,
    })
}

/// Live pointer: microphone (or a file played in real time) → model → tracker → WebSocket. `state`: the file
/// `Memory` keeps between sessions.
#[allow(clippy::too_many_arguments)]
pub fn run(run_dir: &Path, reference: &Path, port: u16, file: Option<&Path>, experimental: bool, fast: bool, save: Option<&Path>, state: &Path) -> Result<()> {
    let listener = Listener::load(run_dir, None)?;
    let r = Reference::load(reference)?;
    let mut tracker = Tracker::new(Chain::new(&r), Options { lead_secs: 0.2, ..Options::default() });
    let mut memory = Memory::open(state, run_dir, &tracker);
    let clients: Clients = Arc::new(Mutex::new(Hub { clients: Vec::new(), status: Status::default() }));
    let (news, heard) = mpsc::channel::<News>();
    let device = Arc::new(Mutex::new(None));
    relay(clients.clone(), heard, device.clone());
    serve(port, clients.clone())?;
    println!("pointer on ws://127.0.0.1:{port}");

    // The input starts once the port is ours: a listener that cannot have it never touches the device.
    let (tx, rx) = mpsc::channel::<Chunk>();
    if let Some(f) = file {
        let (x, rate) = qv_audio::decode(Box::new(std::fs::File::open(f)?))?;
        let y = qv_audio::resample::to_16k(&x, rate);
        let name = f.file_name().map_or_else(|| f.display().to_string(), |n| n.to_string_lossy().into_owned());
        let _ = news.send(News::Mic(Device { name: format!("file: {name}"), rate, channels: 1 }));
        let news = news.clone();
        std::thread::spawn(move || mic::play(&x, rate, &y, fast, &tx, &news));
    } else {
        // It holds `tx` for good, so the loop below runs until the listener is stopped.
        mic::keep(tx, news.clone())?;
    }

    let mut session = Session::new(Path::new("data/feedback"))?;
    session.experimental = experimental;
    let mut logp: Vec<[f32; crate::infer::CLASSES]> = Vec::new();
    let mut energies: Vec<f32> = Vec::new();
    let mut gates: Vec<Gate> = Vec::new();
    let mut stretch: Option<(usize, u32, u32)> = None;
    let mut last_pause: Option<usize> = None;
    let fbank = Fbank::new();
    let mut running = Level::new();
    let mut voices: Vec<f32> = Vec::new();
    // Frames whose voice level has gone out (or would have), the plan's seq last sent, whether a client asked for the
    // voice level, and whether the state file was opened once plans were asked for (they learn the reader's tempo).
    let (mut voice_sent, mut sender, mut want_voice, mut reopened) = (0usize, Sender::default(), false, false);
    let mut stream = qv_model::FastStream::new(listener.left);
    let mut samples: Vec<f32> = Vec::new();
    let mut feats: Vec<f32> = Vec::new();
    let mut done = 0usize;
    // Arrival time of each audio chunk, for measuring end-to-end latency.
    let mut arrivals: Vec<(usize, std::time::Instant)> = Vec::new();
    let mut latency = 0.25f32;
    // How long the device holds audio before our callback (the microphone's only).
    let mut capture = file.is_none().then(|| Lag::new(Instant::now()));
    let mut stall = Stall::new(Instant::now());
    let mut saved = 0usize;
    loop {
        let chunk = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(chunk) => chunk,
            Err(RecvTimeoutError::Timeout) => {
                if stall.check(Instant::now()) {
                    let _ = news.send(News::Stalled);
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        stall.heard(Instant::now());
        if let Some(c) = &mut capture {
            c.note(chunk.lag);
            if let Some(line) = c.report(Instant::now()) {
                println!("{line}");
            }
        }
        samples.extend(chunk.samples);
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
            voices.extend(new.chunks(N_MELS).map(level::voice));
            // With plans, or for a client that asks, each 40 ms frame's voice level goes out as soon as its rows exist, the
            // same number the tracker reads (dB): a client follows the voice between the 320 ms messages.
            if tracker.plans() || want_voice {
                let msgs: Vec<String> = (voice_sent..voices.len() / 4)
                    .map(|f| format!(r#"{{"voice":{{"t":{:.2},"db":{:.2}}}}}"#, (f + 1) as f32 * qv_track::FRAME_SECS, frame_voice(&voices, f) * 4.343))
                    .collect();
                broadcast(&clients, &msgs);
            }
            voice_sent = voices.len() / 4;
            // Running level match over the last 10 s (the streaming form of Listener::match_level).
            let shift = running.shift(&new, listener.speech_level, tracker.hearing());
            new.iter_mut().for_each(|v| *v += shift);
            feats.extend(new);
        }
        if memory.is_none() && !reopened && tracker.tempo().is_some() {
            reopened = true;
            memory = Memory::open(state, run_dir, &tracker);
        }
        if let Some(m) = memory.as_mut().filter(|m| m.key.is_none())
            && let Some(d) = device.lock().unwrap().clone()
        {
            m.start(&mut tracker, &d);
        }
        let total_out = qv_model::out_frames(feats.len() / N_MELS);
        let step = listener.chunk;
        while total_out > done + step && (4 * done + 4 * step + 3) * N_MELS <= feats.len() {
            let rows = listener.stream_block(&feats, done, &mut stream);
            let mut last = None;
            let mut findings = None;
            let mut tariq_msg = None;
            let mut locked = 0;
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
                if let Some(p) = tracker.push_frame(row, frame_energy(&feats, f), frame_voice(&voices, f)) {
                    last = Some(p);
                }
                let (q, push) = tracker.quality();
                gates.push(Gate { q, push, flatness: flat / n });
                let p = tracker.current().unwrap();
                locked += u32::from(p.state == State::Locked);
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
                                // The learned tempo beside it, for comparison only: check.rs decides the tariq.
                                if let Some(tp) = tracker.tempo() {
                                    println!("tempo {}", tp.line());
                                }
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
            // Latency of the newest frame: from its last audio sample arriving to now (with --fast,
            // the audio that arrived after it, which a real-time feed would have waited for). The
            // display lead is that plus the device's capture latency and the CTC spike delay, so the
            // highlight sits on what is being recited now, not on what was recited when the block
            // closed.
            let last_sample = ((done - 1) * 4 + 7) * 160;
            if let Some(&(n, at)) = arrivals.iter().find(|(n, _)| *n >= last_sample) {
                let waited = if fast { (samples.len() - n) as f32 / 16000.0 } else { at.elapsed().as_secs_f32() };
                latency += (waited - latency) * 0.2;
                tracker.set_lead(latency + capture.as_ref().map_or(0.0, Lag::secs) + SPIKE_DELAY);
            }
            let t_audio = done as f32 * qv_track::FRAME_SECS;
            if let Some(m) = memory.as_mut()
                && let Err(e) = m.note(&tracker, locked, t_audio)
            {
                eprintln!("state {}: {e}", m.path.display());
            }
            // The plan at the block's end, not the change frame's (up to 0.28 s old); a new seq is news too.
            let msg = sender.block(last, tracker.plan()).map(|o| out_json(&o, t_audio, latency, tracker.chain()));
            if let Some(m) = &msg {
                println!("{m}");
            }
            exchange(&clients, &mut tracker, &mut session, &samples, &mut want_voice, msg);
            if tariq_msg.is_some() {
                exchange(&clients, &mut tracker, &mut session, &samples, &mut want_voice, tariq_msg);
            }
            if findings.is_some() {
                println!("{}", findings.as_deref().unwrap());
                exchange(&clients, &mut tracker, &mut session, &samples, &mut want_voice, findings);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_want;

    #[test]
    fn a_client_asks_for_plans_or_the_voice_level() {
        assert_eq!(parse_want(r#"{"want":{"plans":true,"voice":true}}"#), Some((true, true)));
        assert_eq!(parse_want(r#"{"want":{"voice":true}}"#), Some((false, true)));
        assert_eq!(parse_want(r#"{"visible":["1:1:1","1:7:9"]}"#), None);
        assert_eq!(parse_want("not json"), None);
    }
}
