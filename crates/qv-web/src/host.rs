//! The engine host in the extension's offscreen document, in Rust: connects to the background as
//! "engine", loads Quran Voice (this crate's `Engine`) or Tilawa (third-party JavaScript, imported
//! through the function `offscreen.js` passes in), feeds them the page's audio and posts their pointer
//! messages back. A failure is posted as an error status (the page shows it) and logged.
use crate::Engine;
use js_sys::{Function, Promise, Reflect};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::{JsCast, prelude::*};
use wasm_bindgen_futures::{JsFuture, spawn_local};

#[wasm_bindgen]
extern "C" {
    type Port;
    #[wasm_bindgen(catch, js_namespace = ["chrome", "runtime"], js_name = connect)]
    fn connect(info: &JsValue) -> Result<Port, JsValue>;
    #[wasm_bindgen(catch, method, js_name = postMessage)]
    fn post_message(this: &Port, msg: &JsValue) -> Result<(), JsValue>;
    #[wasm_bindgen(method, getter, js_name = onMessage)]
    fn on_message(this: &Port) -> ChromeEvent;
    type ChromeEvent;
    #[wasm_bindgen(catch, method, js_name = addListener)]
    fn add_listener(this: &ChromeEvent, f: &Function) -> Result<(), JsValue>;
    #[wasm_bindgen(catch, js_namespace = ["chrome", "runtime"], js_name = getURL)]
    fn get_url(path: &str) -> Result<String, JsValue>;
}

enum Loaded {
    Qv(Engine),
    Tilawa { tilawa: JsValue, session: JsValue, _on_event: Closure<dyn FnMut(JsValue)>, _storage: Vec<Closure<dyn FnMut(JsValue) -> Promise>> },
}

struct Host {
    port: Port,
    importer: Function,
    engine: RefCell<Option<(String, Loaded)>>,
    paused: RefCell<bool>,
}

/// Owns the host (its message handlers hold it too).
#[wasm_bindgen]
pub struct Offscreen {
    _host: Rc<Host>,
}

fn describe(e: &JsValue) -> String {
    e.as_string()
        .or_else(|| e.dyn_ref::<js_sys::Error>().map(|x| String::from(x.message())))
        .or_else(|| js_sys::JSON::stringify(e).ok().and_then(|s| s.as_string()))
        .unwrap_or_else(|| "unknown error".into())
}

fn call(obj: &JsValue, method: &str, args: &[JsValue]) -> Result<JsValue, JsValue> {
    let f: Function = Reflect::get(obj, &method.into())?.dyn_into()?;
    f.apply(obj, &args.iter().collect())
}

#[wasm_bindgen]
impl Offscreen {
    /// `importer` is `(url) => import(url)`: the one thing Rust cannot do itself (load a JS module).
    #[wasm_bindgen(constructor)]
    pub fn new(importer: Function) -> Result<Offscreen, JsValue> {
        let port = connect(&js_sys::JSON::parse(r#"{"name":"engine"}"#)?)?;
        let host = Rc::new(Host { port, importer, engine: RefCell::new(None), paused: RefCell::new(false) });
        let h = host.clone();
        let on_msg = Closure::<dyn FnMut(JsValue)>::new(move |m: JsValue| {
            if let Err(e) = Host::on_message(&h, &m) {
                h.fail("handling a message", None, &e);
            }
        });
        host.port.on_message().add_listener(on_msg.as_ref().unchecked_ref())?;
        on_msg.forget();
        Ok(Offscreen { _host: host })
    }
}

impl Host {
    fn post(&self, v: serde_json::Value) {
        if let Err(e) = js_sys::JSON::parse(&v.to_string()).and_then(|m| self.port.post_message(&m)) {
            web_sys::console::error_2(&"Quran Voice engine: posting a message".into(), &e);
        }
    }

    fn fail(&self, context: &str, engine: Option<&str>, e: &JsValue) {
        web_sys::console::error_2(&JsValue::from_str(&format!("Quran Voice engine: {context}: {}", describe(e))), e);
        self.post(serde_json::json!({ "status": "error", "engine": engine, "error": format!("{context}: {}", describe(e)) }));
    }

    fn on_message(h: &Rc<Host>, m: &JsValue) -> Result<(), JsValue> {
        let get = |k: &str| Reflect::get(m, &k.into()).ok().filter(|v| !v.is_undefined() && !v.is_null());
        if let Some(cmd) = get("cmd").and_then(|c| c.as_string()) {
            match cmd.as_str() {
                "start" => {
                    let name = get("engine").and_then(|e| e.as_string()).unwrap_or_else(|| "qv".into());
                    let h = h.clone();
                    spawn_local(async move { Host::start(&h, name).await });
                }
                "pause" => {
                    *h.paused.borrow_mut() = true;
                    h.post(serde_json::json!({ "status": "paused" }));
                }
                "unload" => h.unload(),
                _ => {}
            }
        } else if let Some(audio) = get("audio") {
            if !*h.paused.borrow() {
                let pcm = js_sys::Float32Array::new(&audio).to_vec();
                h.push(&pcm, get("at").and_then(|a| a.as_f64()).unwrap_or_else(js_sys::Date::now))?;
            }
        } else if let Some(v) = get("visible") {
            let range = js_sys::Array::from(&v);
            if let (Some(a), Some(b)) = (range.get(0).as_string(), range.get(1).as_string()) {
                if let Some((_, Loaded::Qv(e))) = h.engine.borrow_mut().as_mut() {
                    e.set_visible(&a, &b);
                }
            }
        }
        Ok(())
    }

    fn push(&self, pcm: &[f32], at: f64) -> Result<(), JsValue> {
        match self.engine.borrow_mut().as_mut() {
            Some((_, Loaded::Qv(e))) => {
                let latency = ((js_sys::Date::now() - at) / 1000.0 + 0.08).max(0.05) as f32;
                let msg = e.push(pcm, latency);
                if !msg.is_empty() {
                    self.port.post_message(&js_sys::JSON::parse(&msg)?)?;
                }
            }
            Some((_, Loaded::Tilawa { session, .. })) => {
                call(session, "pushAudio", &[js_sys::Float32Array::from(pcm).into(), 16000.into()])?;
            }
            None => {}
        }
        Ok(())
    }

    fn unload(&self) {
        if let Some((_, Loaded::Tilawa { tilawa, session, .. })) = self.engine.borrow_mut().take() {
            if let Err(e) = call(&session, "dispose", &[]).and_then(|_| call(&tilawa, "dispose", &[])) {
                self.fail("closing Tilawa", Some("tilawa"), &e);
            }
        }
    }

    async fn start(h: &Rc<Host>, name: String) {
        *h.paused.borrow_mut() = false;
        if h.engine.borrow().as_ref().is_some_and(|(n, _)| *n == name) {
            h.post(serde_json::json!({ "status": "listening", "engine": name }));
            return;
        }
        h.unload();
        let t0 = js_sys::Date::now();
        let loaded = if name == "tilawa" { Host::load_tilawa(h).await } else { load_qv().await };
        match loaded {
            Ok(l) => {
                *h.engine.borrow_mut() = Some((name.clone(), l));
                h.post(serde_json::json!({ "status": "listening", "engine": name, "loadSecs": (js_sys::Date::now() - t0) / 1000.0 }));
            }
            Err(e) => h.fail("loading the engine", Some(&name), &e),
        }
    }

    async fn load_tilawa(h: &Rc<Host>) -> Result<Loaded, JsValue> {
        let module: Promise = h.importer.call1(&JsValue::NULL, &get_url("engine/tilawa/tilawa.js")?.into())?.dyn_into()?;
        let module = JsFuture::from(module).await?;
        // No persistent cache: the model ships with the extension.
        let none = js_sys::Object::new();
        let mut storage = Vec::new();
        for (k, resolves_to) in [("get", JsValue::NULL), ("put", JsValue::UNDEFINED), ("delete", JsValue::UNDEFINED), ("keys", js_sys::Array::new().into())] {
            let c = Closure::<dyn FnMut(JsValue) -> Promise>::new(move |_| Promise::resolve(&resolves_to));
            Reflect::set(&none, &k.into(), c.as_ref())?;
            storage.push(c);
        }
        let opts = js_sys::JSON::parse(&serde_json::json!({ "tier": "full", "assetBase": get_url("engine/tilawa/")?, "wasmPaths": get_url("engine/ort/")?, "providers": ["wasm"] }).to_string())?;
        Reflect::set(&opts, &"storage".into(), &none)?;
        let tilawa = JsFuture::from(call(&module, "createTilawa", &[opts])?.dyn_into::<Promise>()?).await?;
        let session = call(&tilawa, "startFreeRecitation", &[])?;
        let port: Port = JsValue::from(&h.port).unchecked_into();
        let mut last: Option<serde_json::Value> = None;
        let on_event = Closure::<dyn FnMut(JsValue)>::new(move |ev: JsValue| {
            let Some(ev) = js_sys::JSON::stringify(&ev).ok().and_then(|s| s.as_string()).and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok()) else { return };
            if ev["type"] != "position" {
                return;
            }
            let loc = |o: &serde_json::Value| format!("{}:{}:{}", o["word"]["surah"], o["word"]["ayah"], o["word"]["word"]);
            let observed = ev["observed"].as_array().cloned().unwrap_or_default();
            let msg = match observed.first().filter(|o| o["word"].is_object()) {
                None => last.as_ref().map(|l| {
                    let mut l = l.clone();
                    l["state"] = "Searching".into();
                    l
                }),
                Some(first) => {
                    let state = match ev["state"].as_str() {
                        Some("locked") => "Locked",
                        Some("lost") => "Searching",
                        _ => "Tentative",
                    };
                    let m = serde_json::json!({
                        "loc": loc(first), "letter": 0, "letters": 0, "state": state, "conf": first["confidence"].as_f64().unwrap_or(0.0),
                        "speed": 0, "t": ev["timeMs"].as_f64().unwrap_or(0.0) / 1000.0, "lat": 0,
                        "alts": observed.iter().skip(1).take(3).map(loc).collect::<Vec<_>>(),
                    });
                    last = Some(m.clone());
                    Some(m)
                }
            };
            if let Some(m) = msg {
                if let Err(e) = js_sys::JSON::parse(&m.to_string()).and_then(|m| port.post_message(&m)) {
                    web_sys::console::error_2(&"Quran Voice engine: posting a Tilawa position".into(), &e);
                }
            }
        });
        call(&session, "subscribe", &[on_event.as_ref().clone()])?;
        Ok(Loaded::Tilawa { tilawa, session, _on_event: on_event, _storage: storage })
    }
}

async fn fetch(path: &str) -> Result<web_sys::Response, JsValue> {
    let win = web_sys::window().ok_or("no window")?;
    let r: web_sys::Response = JsFuture::from(win.fetch_with_str(&get_url(path)?)).await?.dyn_into()?;
    if !r.ok() {
        return Err(JsValue::from_str(&format!("{path}: HTTP {}", r.status())));
    }
    Ok(r)
}

async fn bytes(path: &str) -> Result<Vec<u8>, JsValue> {
    let buf = JsFuture::from(fetch(path).await?.array_buffer()?).await?;
    Ok(js_sys::Uint8Array::new(&buf).to_vec())
}

async fn text(path: &str) -> Result<String, JsValue> {
    JsFuture::from(fetch(path).await?.text()?).await?.as_string().ok_or_else(|| JsValue::from_str(&format!("{path}: not text")))
}

async fn load_qv() -> Result<Loaded, JsValue> {
    let (model, config, norm, reference) = (bytes("engine/qv/model.bpk").await?, text("engine/qv/config.json").await?, text("engine/qv/norm.json").await?, bytes("engine/qv/ref.json").await?);
    Ok(Loaded::Qv(Engine::new(model, &config, &norm, &reference).map_err(JsValue::from)?))
}
