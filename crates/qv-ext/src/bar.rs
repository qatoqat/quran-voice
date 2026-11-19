//! The Listen bar (start/pause, engine, Save audio, settings) and the microphone. For the in-browser
//! engines the page captures the mic at 16 kHz and sends it to the engine; the last two minutes heard
//! are kept for Save audio (a WAV to replay a session that went wrong). The recording restarts when the
//! engine changes; pause/resume continues it.
use crate::dom::{child, el, report};
use crate::{App, Res};
use std::rc::Rc;
use wasm_bindgen::{JsCast, prelude::*};
use wasm_bindgen_futures::JsFuture;
use web_sys::{AudioContext, AudioContextOptions, AudioProcessingEvent, Document, HtmlButtonElement, HtmlElement, HtmlSelectElement, MediaStream, MediaStreamConstraints, ScriptProcessorNode};

pub const ENGINES: [(&str, &str); 3] = [("qv", "Quran Voice"), ("tilawa", "Tilawa"), ("native", "Local listener")];
const KEEP: usize = 120 * 16000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Idle,
    Loading,
    Listening,
    Paused,
    Error,
}

struct Mic {
    stream: MediaStream,
    ctx: AudioContext,
    _proc: ScriptProcessorNode,
    _on_audio: Closure<dyn FnMut(AudioProcessingEvent)>,
}

pub struct Bar {
    pub btn: HtmlButtonElement,
    pub pick: HtmlSelectElement,
    pub save: HtmlButtonElement,
    pub gear: HtmlButtonElement,
    root: HtmlElement,
    pub status: Status,
    error: String,
    mic: Option<Mic>,
    heard: Vec<f32>,
    heard_end: usize,
    heard_len: usize,
    heard_engine: Option<String>,
}

fn button(doc: &Document, parent: &HtmlElement, class: &str, text: &str, title: &str) -> Res<HtmlButtonElement> {
    let b: HtmlButtonElement = child(doc, parent, "button", class)?.dyn_into()?;
    b.set_type("button");
    b.set_text_content(Some(text));
    b.set_title(title);
    Ok(b)
}

impl Bar {
    pub fn new(doc: &Document) -> Res<Bar> {
        let root = el(doc, "div", "qv-bar")?;
        doc.body().ok_or("no body")?.append_child(&root)?;
        let btn = button(doc, &root, "qv-listen", "Listen", "Start listening (Alt+Shift+L)")?;
        let pick: HtmlSelectElement = child(doc, &root, "select", "qv-engine")?.dyn_into()?;
        pick.set_title("Listener engine");
        for (v, label) in ENGINES {
            let o = web_sys::HtmlOptionElement::new_with_text_and_value(label, v)?;
            pick.add_with_html_option_element(&o)?;
        }
        let save = button(doc, &root, "qv-save", "Save audio", "Save the last 2 minutes of microphone audio as WAV (Alt+Shift+S), to replay a session that went wrong")?;
        save.set_hidden(true);
        let gear = button(doc, &root, "qv-gear", "⚙", "Pointer settings (Alt+Shift+P)")?;
        let mut bar = Bar { btn, pick, save, gear, root, status: Status::Idle, error: String::new(), mic: None, heard: vec![0.0; KEEP], heard_end: 0, heard_len: 0, heard_engine: None };
        bar.draw();
        Ok(bar)
    }

    pub fn engine(&self) -> String {
        self.pick.value()
    }

    pub fn set_engine(&self, e: &str) {
        self.pick.set_value(e);
    }

    pub fn active(&self) -> bool {
        matches!(self.status, Status::Listening | Status::Loading)
    }

    pub fn draw(&mut self) {
        let (text, title) = match self.status {
            Status::Loading => ("Loading…", "Pause listening (Alt+Shift+L)"),
            Status::Listening => ("Pause", "Pause listening (Alt+Shift+L)"),
            Status::Paused => ("Resume", "Resume listening (Alt+Shift+L)"),
            Status::Idle | Status::Error => ("Listen", "Start listening (Alt+Shift+L)"),
        };
        self.btn.set_text_content(Some(text));
        self.btn.set_title(if self.error.is_empty() { title } else { &self.error });
        let s = format!("{:?}", self.status).to_lowercase();
        let _ = self.btn.set_attribute("data-status", &s);
        let _ = self.root.set_attribute("data-status", &s);
    }

    pub fn set_error(&mut self, e: &str) {
        self.status = Status::Error;
        self.error = e.to_string();
        self.close_mic();
        self.draw();
    }

    /// A status message from the engine (`loading`, `listening`, `paused`, `error`).
    pub fn on_status(&mut self, v: &serde_json::Value) {
        let s = v["status"].as_str().unwrap_or("");
        let engine = v["engine"].as_str().unwrap_or("");
        match s {
            "error" => {
                self.error = v["error"].as_str().unwrap_or("engine error").to_string();
                if engine != "native" {
                    self.close_mic();
                }
                self.status = Status::Error;
            }
            "paused" => {
                self.close_mic();
                self.status = Status::Paused;
            }
            "loading" => self.status = Status::Loading,
            "listening" => {
                self.error.clear();
                self.status = Status::Listening;
            }
            _ => return,
        }
        self.draw();
    }

    pub fn close_mic(&mut self) {
        if let Some(m) = self.mic.take() {
            let tracks = m.stream.get_tracks();
            for t in tracks.iter() {
                if let Ok(t) = t.dyn_into::<web_sys::MediaStreamTrack>() {
                    t.stop();
                }
            }
            if let Err(e) = m.ctx.close() {
                report("closing the microphone", &e);
            }
        }
    }

    /// Starts a new recording if the engine changed (pause/resume continues the current one).
    pub fn begin_recording(&mut self, engine: &str) {
        if self.heard_engine.as_deref() != Some(engine) {
            self.heard_end = 0;
            self.heard_len = 0;
            self.heard_engine = Some(engine.to_string());
        }
    }

    fn keep(&mut self, pcm: &[f32]) {
        for &v in pcm {
            self.heard[self.heard_end] = v;
            self.heard_end = (self.heard_end + 1) % KEEP;
        }
        self.heard_len = (self.heard_len + pcm.len()).min(KEEP);
        self.save.set_hidden(false);
    }

    /// The last two minutes heard as a 16 kHz mono 16-bit WAV.
    pub fn wav(&self) -> Vec<u8> {
        let n = self.heard_len;
        let mut out = Vec::with_capacity(44 + 2 * n);
        let u32le = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
        out.extend_from_slice(b"RIFF");
        u32le(&mut out, 36 + 2 * n as u32);
        out.extend_from_slice(b"WAVEfmt ");
        u32le(&mut out, 16);
        out.extend_from_slice(&[1, 0, 1, 0]);
        u32le(&mut out, 16000);
        u32le(&mut out, 32000);
        out.extend_from_slice(&[2, 0, 16, 0]);
        out.extend_from_slice(b"data");
        u32le(&mut out, 2 * n as u32);
        for i in 0..n {
            let v = self.heard[(self.heard_end + KEEP - n + i) % KEEP].clamp(-1.0, 1.0);
            out.extend_from_slice(&((v * 32767.0) as i16).to_le_bytes());
        }
        out
    }

    /// Downloads the WAV, named after the engine and the time.
    pub fn save_audio(&self, doc: &Document) -> Res {
        if self.heard_len == 0 {
            return Ok(());
        }
        let bytes = js_sys::Uint8Array::from(&self.wav()[..]);
        let opts = web_sys::BlobPropertyBag::new();
        opts.set_type("audio/wav");
        let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&js_sys::Array::of1(&bytes), &opts)?;
        let url = web_sys::Url::create_object_url_with_blob(&blob)?;
        let stamp: String = String::from(js_sys::Date::new_0().to_iso_string()).chars().take(19).map(|c| if c == 'T' || c == ':' { '-' } else { c }).collect();
        let a: web_sys::HtmlAnchorElement = el(doc, "a", "")?.dyn_into()?;
        a.set_href(&url);
        a.set_download(&format!("qv-{}-{stamp}.wav", self.heard_engine.as_deref().unwrap_or("qv")));
        doc.body().ok_or("no body")?.append_child(&a)?;
        a.click();
        a.remove();
        crate::dom::set_timeout(5000, move || {
            if let Err(e) = web_sys::Url::revoke_object_url(&url) {
                report("releasing the saved audio", &e);
            }
        })
    }
}

/// Opens the microphone for the in-browser engines. The AudioContext is created before any await,
/// while the click still counts as a user gesture.
pub fn open_mic(app: &Rc<App>, engine: String) -> Res {
    let opts = AudioContextOptions::new();
    opts.set_sample_rate(16000.0);
    let ctx = AudioContext::new_with_context_options(&opts)?;
    let app = app.clone();
    wasm_bindgen_futures::spawn_local(async move {
        if let Err(e) = start_mic(&app, ctx, &engine).await {
            app.bar.borrow_mut().set_error(&format!("Microphone: {}", crate::dom::describe(&e)));
            report("opening the microphone", &e);
        }
    });
    Ok(())
}

async fn start_mic(app: &Rc<App>, ctx: AudioContext, engine: &str) -> Res {
    let devices = app.win.navigator().media_devices()?;
    let c = MediaStreamConstraints::new();
    c.set_audio(&js_sys::JSON::parse(r#"{"channelCount":1,"echoCancellation":false,"noiseSuppression":false,"autoGainControl":false}"#)?);
    let stream: MediaStream = match JsFuture::from(devices.get_user_media_with_constraints(&c)?).await {
        Ok(s) => s.dyn_into()?,
        Err(e) => {
            let _ = ctx.close();
            return Err(e);
        }
    };
    JsFuture::from(ctx.resume()?).await?;
    let src = ctx.create_media_stream_source(&stream)?;
    let proc = ctx.create_script_processor_with_buffer_size_and_number_of_input_channels_and_number_of_output_channels(2048, 1, 1)?;
    let a = app.clone();
    let on_audio = Closure::<dyn FnMut(AudioProcessingEvent)>::new(move |e: AudioProcessingEvent| {
        if let Err(err) = a.on_audio(&e) {
            report("sending audio", &err);
        }
    });
    proc.set_onaudioprocess(Some(on_audio.as_ref().unchecked_ref()));
    src.connect_with_audio_node(&proc)?;
    proc.connect_with_audio_node(&ctx.destination())?;
    {
        let mut bar = app.bar.borrow_mut();
        bar.close_mic();
        bar.mic = Some(Mic { stream, ctx, _proc: proc, _on_audio: on_audio });
        bar.status = Status::Loading;
        bar.draw();
    }
    app.send(serde_json::json!({ "cmd": "start", "engine": engine }));
    Ok(())
}

impl App {
    fn on_audio(&self, e: &AudioProcessingEvent) -> Res {
        if self.bar.borrow().status != Status::Listening {
            return Ok(());
        }
        let pcm = e.input_buffer()?.get_channel_data(0)?;
        self.bar.borrow_mut().keep(&pcm);
        let msg = js_sys::Object::new();
        js_sys::Reflect::set(&msg, &"audio".into(), &js_sys::Array::from(&js_sys::Float32Array::from(&pcm[..])))?;
        js_sys::Reflect::set(&msg, &"at".into(), &js_sys::Date::now().into())?;
        self.post(&msg.into())
    }
}
