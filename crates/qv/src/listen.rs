use crate::banded::Engine;
use crate::infer::{CLASSES, frame_energy, frame_voice};
use crate::mic::{self, Chunk, Device, Lag, News, Stall, Status};
use anyhow::Result;
use qv_audio::fbank::{Fbank, N_MELS};
use qv_audio::level::{self, Level};
use qv_text::reference::Reference;
use crate::feedback::{Gate, Session, pcm16, wav_header};
use qv_track::plan::{Out, Plan, Sender};
use qv_track::{Chain, Options, Pointer, State, Tracker, timing};
use std::io::{Seek, SeekFrom, Write};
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
pub(crate) const SPIKE_DELAY: f32 = 0.08;
/// How long a page may take over its WebSocket handshake.
const HANDSHAKE: Duration = Duration::from_secs(2);
/// What the decode loop keeps of the session (`Recent`), in 40 ms frames: the last 3 min behind the newest frame
/// decoded, let go 30 s at a time. The look-backs, from the frame being decoded: a check (`Session::check`) reads its
/// stretch, at most 752 frames (long ones are checked in 30 s pieces), gates up to 12 frames and the noise floor 250
/// frames before the stretch: 1001 frames, 40 s. The model step reads rows from the frame on (its `chunk · left` frames
/// of left context are in `FastStream`'s caches, not read again), as do `frame_energy`, the flatness and `frame_voice`;
/// the voice levels go out from the first frame not yet sent, the filterbank reads from the next row's start, `--save`
/// the last 5 s, and `arrivals` counts samples from the session's start. Only a finding's replay and feedback clips
/// reach further, whenever the reader asks: they are whole for at least 2.5 min after the finding, later cut to what
/// is kept.
const KEEP: usize = 4500;
const SLACK: usize = 750;
/// How often the pages' messages are read while a cued file waits for its start (`--cue`), and otherwise how long the
/// decode loop waits for audio before it looks for a stall.
const CUE_POLL: Duration = Duration::from_millis(2);
const AUDIO_WAIT: Duration = Duration::from_millis(100);
/// A cued file that no client starts within this long is given up (its player went away).
const CUE_WAIT: Duration = Duration::from_secs(120);

/// Each handshake runs on a thread of its own, so that a client that says nothing holds up no other.
fn serve(port: u16, clients: Clients) -> Result<()> {
    let server = TcpListener::bind(("127.0.0.1", port))?;
    std::thread::spawn(move || {
        for stream in server.incoming().flatten() {
            let clients = clients.clone();
            std::thread::spawn(move || {
                let _ = stream.set_read_timeout(Some(HANDSHAKE));
                // Each pointer message out at once: Nagle would hold one sent within ~40 ms of the last until it is acked.
                let _ = stream.set_nodelay(true);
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
/// level is asked for), `{"start":{..}}` (to `cued` while a cued file waits for it), `{"replay":id}`, `{"feedback":{..}}`
/// (from `samples`, which start at the session's sample `at`).
#[allow(clippy::too_many_arguments)]
fn exchange(clients: &Clients, tracker: &mut Tracker, session: &mut Session, samples: &[f32], at: usize, voice: &mut bool, cued: &mut Option<mpsc::Sender<f32>>, msg: Option<String>) {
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
            } else if let Some(secs) = parse_start(t.as_str()) {
                if let Some(start) = cued.take() {
                    let _ = start.send(secs);
                }
            } else if let Some(reply) = session.handle(t.as_str(), samples, at) {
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

/// A client starting a cued file (`--cue`): `{"start":{"in":0.05}}`, its first sample heard `in` seconds from now (none
/// said: at once; at most 5 s).
fn parse_start(t: &str) -> Option<f32> {
    let v: serde_json::Value = serde_json::from_str(t).ok()?;
    let secs = v.get("start")?.get("in").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
    Some(secs.clamp(0.0, 5.0) as f32)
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
    /// None when nothing is measured that could be kept (QV_X_CAL, QV_X_TEMPO off). `keys`: the model's files.
    fn open(path: &Path, keys: &[PathBuf], tracker: &Tracker) -> Option<Memory> {
        if tracker.calibration() == (0.0, 0.0) && tracker.tempo().is_none() {
            return None;
        }
        // FNV-1a of the model files: a new or retrained model starts afresh.
        let bytes = keys.iter().map(std::fs::read).collect::<std::io::Result<Vec<_>>>().ok()?.concat();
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

/// The session's audio and what the decode loop made of it, from 40 ms frame `base` on: samples from 640·`base`, filterbank
/// rows and voice levels from row 4·`base`, posteriors, energies and gates from frame `base`. Indices stay the session's,
/// and subtract these where they read.
struct Recent {
    base: usize,
    samples: Vec<f32>,
    feats: Vec<f32>,
    voices: Vec<f32>,
    logp: Vec<[f32; CLASSES]>,
    energies: Vec<f32>,
    gates: Vec<Gate>,
}

impl Recent {
    /// Room for the whole window (and the frames not yet decoded) from the start, so that no buffer grows by copying
    /// itself in the audio loop.
    fn new() -> Self {
        let frames = KEEP + SLACK + 64;
        Recent {
            base: 0,
            samples: Vec::with_capacity(640 * frames),
            feats: Vec::with_capacity(4 * N_MELS * frames),
            voices: Vec::with_capacity(4 * frames),
            logp: Vec::with_capacity(frames),
            energies: Vec::with_capacity(frames),
            gates: Vec::with_capacity(frames),
        }
    }

    /// Samples heard since the session started (16 kHz).
    fn heard(&self) -> usize {
        640 * self.base + self.samples.len()
    }

    /// Filterbank rows made since the session started.
    fn rows(&self) -> usize {
        4 * self.base + self.feats.len() / N_MELS
    }

    /// Lets go of what lies more than KEEP frames before frame `done` (every frame before it decoded), SLACK at a time.
    fn forget(&mut self, done: usize) {
        if done < self.base + KEEP + SLACK {
            return;
        }
        let n = done - KEEP - self.base;
        self.samples.drain(..640 * n);
        self.feats.drain(..4 * N_MELS * n);
        self.voices.drain(..4 * n);
        self.logp.drain(..n);
        self.energies.drain(..n);
        self.gates.drain(..n);
        self.base += n;
    }
}

/// `--save`: the session's audio as a 16 kHz WAV, written every [`SAVE_EVERY`] samples. Each write appends the samples
/// since the last and writes the header again, the bytes `feedback::wav16` makes of all the audio so far. quran-eg
/// stops the listener with SIGKILL, so whatever came after the last write is lost: at most 0.5 s (it was 5 s).
struct Recording(std::fs::File);

/// How often `--save` writes: 0.5 s of 16 kHz samples.
const SAVE_EVERY: usize = 8000;

impl Recording {
    fn create(path: &Path) -> Result<Self> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(&wav_header(0))?;
        Ok(Recording(file))
    }

    /// Appends `new`, then the header for `total` samples: stopped in between, it holds the WAV it held before.
    fn append(&mut self, new: &[f32], total: usize) -> Result<()> {
        self.0.seek(SeekFrom::End(0))?;
        self.0.write_all(&pcm16(new))?;
        self.0.seek(SeekFrom::Start(0))?;
        self.0.write_all(&wav_header(total))?;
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

/// Whether the model step over output frames `done..done + step` can run with `rows` filterbank rows: it reads rows
/// `4·done..4·(done + step) + 3`, exactly what `out_frames(rows) >= done + step` says. (Until 26 Nov the gate asked for
/// `out_frames(rows) > done + step`, one frame more, and every step ran 40 ms late.)
pub(crate) fn step_ready(rows: usize, done: usize, step: usize) -> bool {
    4 * (done + step) + 3 <= rows
}

/// The end (exclusive, in samples heard) of the audio the step that made frames up to `done` read: its last row's
/// window, which is the sample that let `step_ready` pass.
pub(crate) fn last_sample(done: usize) -> usize {
    (4 * done + 2) * 160 + 400
}

/// Live pointer: microphone (or a file played in real time) → model → tracker → WebSocket. `cue`: the file waits for a
/// client's start; `state`: the file `Memory` keeps between sessions; `chunk`: a chunked model's step
/// (`Listener::set_chunk`), else QV_CHUNK's or 8; a banded run (`crate::banded`) has no step: it goes frame by frame.
#[allow(clippy::too_many_arguments)]
pub fn run(run_dir: &Path, reference: &Path, port: u16, file: Option<&Path>, experimental: bool, fast: bool, cue: bool, save: Option<&Path>, state: &Path, chunk: Option<usize>) -> Result<()> {
    let mut engine = Engine::load(run_dir, chunk)?;
    if let Some(r) = engine.lookahead() {
        println!("banded model {}: frame by frame, lookahead R={r}", run_dir.display());
    }
    let keys = engine.keys(run_dir);
    let r = Reference::load(reference)?;
    let mut tracker = Tracker::new(Chain::new(&r), Options { lead_secs: 0.2, ..Options::default() });
    let mut memory = Memory::open(state, &keys, &tracker);
    // After `Memory::open`: a fixed offset has nothing to keep, so `--state` is read and written as without it.
    crate::banded::set_blank(&mut tracker, engine.blank());
    let clients: Clients = Arc::new(Mutex::new(Hub { clients: Vec::new(), status: Status::default() }));
    let (news, heard) = mpsc::channel::<News>();
    let device = Arc::new(Mutex::new(None));
    relay(clients.clone(), heard, device.clone());
    // A file is decoded before the port opens, so that a client that joins a cued one can start it at once.
    let input = file
        .map(|f| -> Result<_> {
            let (x, rate) = qv_audio::decode(Box::new(std::fs::File::open(f)?))?;
            let name = f.file_name().map_or_else(|| f.display().to_string(), |n| n.to_string_lossy().into_owned());
            Ok((qv_audio::resample::to_16k(&x, rate), x, rate, name))
        })
        .transpose()?;
    serve(port, clients.clone())?;
    println!("pointer on ws://127.0.0.1:{port}");

    // The input starts once the port is ours: a listener that cannot have it never touches the device. A cued file
    // waits for `cued` to say when its first sample is heard.
    let (tx, rx) = mpsc::channel::<Chunk>();
    let (start, started) = mpsc::channel::<f32>();
    let mut cued = cue.then_some(start);
    if let Some((y, x, rate, name)) = input {
        let _ = news.send(News::Mic(Device { name: format!("file: {name}"), rate, channels: 1 }));
        let news = news.clone();
        let wait = cue;
        std::thread::spawn(move || {
            if wait {
                let Ok(secs) = started.recv() else { return };
                std::thread::sleep(Duration::from_secs_f32(secs));
                let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
                println!("cue: {name} plays from now ({unix:.3} unix s)");
            }
            mic::play(&x, rate, &y, fast, &tx, &news)
        });
    } else {
        // It holds `tx` for good, so the loop below runs until the listener is stopped.
        mic::keep(tx, news.clone())?;
    }

    let mut session = Session::new(Path::new("data/feedback"))?;
    session.experimental = experimental;
    let mut recent = Recent::new();
    let mut stretch: Option<(usize, u32, u32)> = None;
    let mut last_pause: Option<usize> = None;
    let fbank = Fbank::new();
    let mut running = Level::new();
    // Frames whose voice level has gone out (or would have), the plan's seq last sent, whether a client asked for the
    // voice level, and whether the state file was opened once plans were asked for (they learn the reader's tempo).
    let (mut voice_sent, mut sender, mut want_voice, mut reopened) = (0usize, Sender::default(), false, false);
    let mut done = 0usize;
    // Arrival time of each audio chunk, for measuring end-to-end latency.
    let mut arrivals: Vec<(usize, std::time::Instant)> = Vec::new();
    let mut latency = 0.25f32;
    // How long the device holds audio before our callback (the microphone's only).
    let mut capture = file.is_none().then(|| Lag::new(Instant::now()));
    let mut stall = Stall::new(Instant::now());
    let (mut saved, mut recording) = (0usize, None);
    let listening = Instant::now();
    loop {
        let chunk = match rx.recv_timeout(if cued.is_some() { CUE_POLL } else { AUDIO_WAIT }) {
            Ok(chunk) => chunk,
            // A cued file is no stall: its start comes from a client.
            Err(RecvTimeoutError::Timeout) if cued.is_some() => {
                exchange(&clients, &mut tracker, &mut session, &recent.samples, 640 * recent.base, &mut want_voice, &mut cued, None);
                stall.heard(Instant::now());
                anyhow::ensure!(cued.is_none() || listening.elapsed() < CUE_WAIT, "--cue: no client started the file in {} s", CUE_WAIT.as_secs());
                continue;
            }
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
        recent.samples.extend(chunk.samples);
        let heard = recent.heard();
        if let Some(path) = save.filter(|_| heard - saved >= SAVE_EVERY) {
            let r = match recording.as_mut() {
                Some(r) => r,
                None => recording.insert(Recording::create(path)?),
            };
            r.append(&recent.samples[saved - 640 * recent.base..], heard)?;
            saved = heard;
        }
        arrivals.push((heard, std::time::Instant::now()));
        if arrivals.len() > 400 {
            arrivals.drain(..200);
        }
        let have = Fbank::num_frames(heard);
        let computed = recent.rows();
        if have > computed {
            let (from, to) = (computed * 160, (have - 1) * 160 + 400);
            let at = 640 * recent.base;
            let mut new = fbank.compute(&recent.samples[from - at..to - at]);
            recent.voices.extend(new.chunks(N_MELS).map(level::voice));
            let voiced = recent.base + recent.voices.len() / 4;
            // With plans, or for a client that asks, each 40 ms frame's voice level goes out as soon as its rows exist, the
            // same number the tracker reads (dB): a client follows the voice between the pointer messages.
            if tracker.plans() || want_voice {
                let msgs: Vec<String> = (voice_sent..voiced)
                    .map(|f| format!(r#"{{"voice":{{"t":{:.2},"db":{:.2}}}}}"#, (f + 1) as f32 * qv_track::FRAME_SECS, frame_voice(&recent.voices, f - recent.base) * 4.343))
                    .collect();
                broadcast(&clients, &msgs);
            }
            voice_sent = voiced;
            // Running level match over the last 10 s (the streaming form of Listener::match_level).
            let shift = running.shift(&new, engine.speech_level(), tracker.hearing());
            new.iter_mut().for_each(|v| *v += shift);
            recent.feats.extend(new);
        }
        if memory.is_none() && !reopened && tracker.tempo().is_some() {
            reopened = true;
            memory = Memory::open(state, &keys, &tracker);
        }
        if let Some(m) = memory.as_mut().filter(|m| m.key.is_none())
            && let Some(d) = device.lock().unwrap().clone()
        {
            m.start(&mut tracker, &d);
        }
        // The window moves after these blocks.
        let base = recent.base;
        while let Some(rows) = engine.next(&recent.feats, base, done) {
            let mut last = None;
            let mut findings = None;
            let mut tariq_msg = None;
            let mut locked = 0;
            for (k, row) in rows.iter().enumerate() {
                recent.logp.push(*row);
                let f = done + k;
                // Frame `f` in the window.
                let (w, feats) = (f - base, &recent.feats);
                recent.energies.push(frame_energy(feats, w));
                let rows = &feats[(w * 4).min(feats.len() / N_MELS - 1) * N_MELS..((w * 4 + 4).min(feats.len() / N_MELS)) * N_MELS];
                let n = (rows.len() / N_MELS).max(1) as f32;
                let mut flat = 0.0;
                for r in rows.chunks(N_MELS) {
                    let geo = r.iter().sum::<f32>() / N_MELS as f32;
                    let arith = (r.iter().map(|v| v.exp()).sum::<f32>() / N_MELS as f32).ln();
                    flat += (geo - arith).exp();
                }
                if let Some(p) = tracker.push_frame(row, frame_energy(feats, w), frame_voice(&recent.voices, w)) {
                    last = Some(p);
                }
                let (q, push) = tracker.quality();
                recent.gates.push(Gate { q, push, flatness: flat / n });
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
                            findings = session.check(tracker.chain(), &recent.logp, &recent.energies, &recent.gates, base, *f0, f + 1, *lo, *hi);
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
                            findings = session.check(tracker.chain(), &recent.logp, &recent.energies, &recent.gates, base, *f0, f + 1, *lo, *hi);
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
            done += rows.len();
            // Latency of the newest frame: from its last audio sample arriving to now (with --fast,
            // the audio that arrived after it, which a real-time feed would have waited for). The
            // display lead is that plus the device's capture latency and the CTC spike delay, so the
            // highlight sits on what is being recited now, not on what was recited when the block
            // closed.
            if let Some(&(n, at)) = arrivals.iter().find(|(n, _)| *n >= engine.needed(done)) {
                let waited = if fast { (heard - n) as f32 / 16000.0 } else { at.elapsed().as_secs_f32() };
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
            let at = 640 * base;
            exchange(&clients, &mut tracker, &mut session, &recent.samples, at, &mut want_voice, &mut cued, msg);
            if tariq_msg.is_some() {
                exchange(&clients, &mut tracker, &mut session, &recent.samples, at, &mut want_voice, &mut cued, tariq_msg);
            }
            if findings.is_some() {
                println!("{}", findings.as_deref().unwrap());
                exchange(&clients, &mut tracker, &mut session, &recent.samples, at, &mut want_voice, &mut cued, findings);
            }
        }
        recent.forget(done);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CLASSES, Gate, KEEP, N_MELS, Recent, Recording, SLACK, last_sample, parse_start, parse_want, step_ready};
    use qv_audio::fbank::Fbank;

    #[test]
    fn a_step_runs_once_its_rows_exist_and_not_a_frame_later() {
        for step in [4, 8] {
            for done in (0..400).step_by(step) {
                for rows in 0..1700 {
                    assert_eq!(step_ready(rows, done, step), qv_model::out_frames(rows) >= done + step);
                    let old = qv_model::out_frames(rows) > done + step && 4 * done + 4 * step + 3 <= rows;
                    assert_eq!(old, step_ready(rows, done + 1, step), "the old gate waited one frame more");
                }
                let end = last_sample(done + step);
                assert!(step_ready(Fbank::num_frames(end), done, step) && !step_ready(Fbank::num_frames(end - 1), done, step));
            }
        }
    }

    #[test]
    fn a_client_asks_for_plans_or_the_voice_level() {
        assert_eq!(parse_want(r#"{"want":{"plans":true,"voice":true}}"#), Some((true, true)));
        assert_eq!(parse_want(r#"{"want":{"voice":true}}"#), Some((false, true)));
        assert_eq!(parse_want(r#"{"visible":["1:1:1","1:7:9"]}"#), None);
        assert_eq!(parse_want("not json"), None);
    }

    #[test]
    fn a_client_starts_a_cued_file_now_or_a_little_later() {
        assert_eq!(parse_start(r#"{"start":{"in":0.045}}"#), Some(0.045));
        assert_eq!(parse_start(r#"{"start":{}}"#), Some(0.0), "at once");
        assert_eq!(parse_start(r#"{"start":{"in":-1}}"#), Some(0.0));
        assert_eq!(parse_start(r#"{"start":{"in":60}}"#), Some(5.0), "not a minute later");
        assert_eq!(parse_start(r#"{"want":{"voice":true}}"#), None);
        assert_eq!(parse_start("not json"), None);
    }

    #[test]
    fn the_window_keeps_the_last_frames_and_counts_from_the_sessions_start() {
        let mut r = Recent::new();
        let frames = KEEP + SLACK + 3;
        for f in 0..frames {
            let v = f as f32;
            r.samples.extend((0..640).map(|i| (640 * f + i) as f32));
            r.feats.extend((0..4 * N_MELS).map(|i| (4 * N_MELS * f + i) as f32));
            r.voices.extend((0..4).map(|i| (4 * f + i) as f32));
            r.logp.push([v; CLASSES]);
            r.energies.push(v);
            r.gates.push(Gate { q: v, push: v, flatness: v });
        }
        r.forget(KEEP + SLACK - 1);
        assert_eq!(r.base, 0, "less than the slack over");
        r.forget(frames);
        let base = frames - KEEP;
        assert_eq!((r.base, r.heard(), r.rows()), (base, 640 * frames, 4 * frames));
        assert_eq!((r.logp.len(), r.energies.len(), r.gates.len(), r.voices.len()), (KEEP, KEEP, KEEP, 4 * KEEP));
        assert_eq!((r.samples[0], r.feats[0], r.voices[0]), ((640 * base) as f32, (4 * N_MELS * base) as f32, (4 * base) as f32));
        assert_eq!((r.logp[0][0], r.energies[0], r.gates[0].q), (base as f32, base as f32, base as f32));
        r.forget(frames + SLACK - 1);
        assert_eq!(r.base, base, "a slack's worth at a time");
    }

    #[test]
    fn a_recording_written_in_pieces_is_the_whole_wav() {
        let path = std::env::temp_dir().join(format!("qv-recording-{}.wav", std::process::id()));
        let x: Vec<f32> = (0..50000).map(|i| (i as f32 * 0.01).sin() * 0.6).collect();
        let mut rec = Recording::create(&path).unwrap();
        rec.append(&x[..30000], 30000).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), crate::feedback::wav16(&x[..30000]));
        rec.append(&x[30000..], 50000).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), crate::feedback::wav16(&x));
        std::fs::remove_file(&path).unwrap();
    }
}
