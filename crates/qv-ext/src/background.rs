//! The extension's service worker, in Rust: routes between quran.com tabs and the active engine.
//! "qv" / "tilawa" run in the offscreen document (crates/qv-web `Offscreen`), fed with the page's mic
//! audio; "native" is the local `qv listen` over its WebSocket (it captures the mic itself).
//! `extension/background.js` only registers the connect listener synchronously (MV3 requires it) and
//! hands each port here.
use crate::chrome::{self, Port};
use crate::Res;
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{MessageEvent, WebSocket};

const WS_URL: &str = "ws://127.0.0.1:8765";

#[derive(Default)]
struct Bg {
    pages: RefCell<Vec<Port>>,
    engine: RefCell<Option<Port>>,
    /// Messages for the engine while its document starts.
    pending: RefCell<Vec<JsValue>>,
    mode: RefCell<Option<String>>,
    ws: RefCell<Option<WebSocket>>,
}

#[wasm_bindgen]
pub struct Background(Rc<Bg>);

fn log(context: &str, e: &JsValue) {
    web_sys::console::error_2(&JsValue::from_str(&format!("Quran Voice background: {context}: {}", crate::dom::describe(e))), e);
}

fn field(m: &JsValue, k: &str) -> Option<JsValue> {
    js_sys::Reflect::get(m, &k.into()).ok().filter(|v| !v.is_undefined() && !v.is_null())
}

fn obj(v: serde_json::Value) -> JsValue {
    crate::dom::to_js(&v).unwrap_or(JsValue::NULL)
}

#[wasm_bindgen]
impl Background {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Background {
        Background(Rc::new(Bg::default()))
    }

    pub fn connect(&self, port: Port) -> Res {
        let bg = self.0.clone();
        if port.name() == "engine" {
            for m in bg.pending.borrow_mut().drain(..) {
                port.post_message(&m)?;
            }
            let b = bg.clone();
            let on_msg = Closure::<dyn FnMut(JsValue)>::new(move |m: JsValue| b.broadcast(&m));
            port.on_message().add_listener(on_msg.as_ref().unchecked_ref())?;
            on_msg.forget();
            let b = bg.clone();
            let on_dc = Closure::<dyn FnMut(JsValue)>::new(move |_| *b.engine.borrow_mut() = None);
            port.on_disconnect().add_listener(on_dc.as_ref().unchecked_ref())?;
            on_dc.forget();
            *bg.engine.borrow_mut() = Some(port);
            return Ok(());
        }
        let b = bg.clone();
        let me = port.clone();
        let on_dc = Closure::<dyn FnMut(JsValue)>::new(move |_| b.pages.borrow_mut().retain(|p| !js_sys::Object::is(p, &me)));
        port.on_disconnect().add_listener(on_dc.as_ref().unchecked_ref())?;
        on_dc.forget();
        let b = bg.clone();
        let on_msg = Closure::<dyn FnMut(JsValue)>::new(move |m: JsValue| {
            if let Err(e) = Bg::from_page(&b, &m) {
                log("handling a page message", &e);
            }
        });
        port.on_message().add_listener(on_msg.as_ref().unchecked_ref())?;
        on_msg.forget();
        bg.pages.borrow_mut().push(port);
        Ok(())
    }
}

impl Default for Background {
    fn default() -> Self {
        Self::new()
    }
}

impl Bg {
    fn broadcast(&self, m: &JsValue) {
        for p in self.pages.borrow().iter() {
            if let Err(e) = p.post_message(m) {
                log("messaging a page", &e);
            }
        }
    }

    fn to_engine(&self, m: JsValue) -> Res {
        match self.engine.borrow().as_ref() {
            Some(e) => e.post_message(&m),
            None => {
                self.pending.borrow_mut().push(m);
                Ok(())
            }
        }
    }

    fn native(&self) -> bool {
        self.mode.borrow().as_deref() == Some("native")
    }

    fn from_page(bg: &Rc<Bg>, m: &JsValue) -> Res {
        if let Some(cmd) = field(m, "cmd").and_then(|c| c.as_string()) {
            return Bg::command(bg, &cmd, field(m, "engine").and_then(|e| e.as_string()));
        }
        if field(m, "audio").is_some() {
            if let Some(e) = bg.engine.borrow().as_ref() {
                e.post_message(m)?;
            }
        } else if bg.native() {
            if let Some(ws) = bg.ws.borrow().as_ref().filter(|w| w.ready_state() == WebSocket::OPEN) {
                ws.send_with_str(&js_sys::JSON::stringify(m)?.as_string().unwrap_or_default())?;
            }
        } else if field(m, "visible").is_some() {
            if let Some(e) = bg.engine.borrow().as_ref() {
                e.post_message(m)?;
            }
        }
        Ok(())
    }

    fn command(bg: &Rc<Bg>, cmd: &str, engine: Option<String>) -> Res {
        match cmd {
            "start" => {
                if engine != *bg.mode.borrow() {
                    if bg.native() {
                        if let Some(w) = bg.ws.borrow_mut().take() {
                            w.close()?;
                        }
                    }
                    *bg.mode.borrow_mut() = engine.clone();
                }
                if bg.native() {
                    bg.to_engine(obj(serde_json::json!({ "cmd": "unload" })))?;
                    return Bg::connect_native(bg);
                }
                bg.broadcast(&obj(serde_json::json!({ "status": "loading", "engine": engine })));
                let b = bg.clone();
                wasm_bindgen_futures::spawn_local(async move {
                    let started = async {
                        ensure_offscreen().await?;
                        b.to_engine(obj(serde_json::json!({ "cmd": "start", "engine": engine })))
                    };
                    if let Err(e) = started.await {
                        log("starting the engine", &e);
                        b.broadcast(&obj(serde_json::json!({ "status": "error", "error": crate::dom::describe(&e) })));
                    }
                });
            }
            "pause" => {
                if bg.native() {
                    *bg.mode.borrow_mut() = None;
                    if let Some(w) = bg.ws.borrow_mut().take() {
                        w.close()?;
                    }
                    bg.broadcast(&obj(serde_json::json!({ "status": "paused" })));
                } else {
                    bg.to_engine(obj(serde_json::json!({ "cmd": "pause" })))?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn connect_native(bg: &Rc<Bg>) -> Res {
        if bg.ws.borrow().as_ref().is_some_and(|w| w.ready_state() <= WebSocket::OPEN) {
            return Ok(());
        }
        let ws = WebSocket::new(WS_URL)?;
        let b = bg.clone();
        let on_open = Closure::<dyn FnMut(JsValue)>::new(move |_| b.broadcast(&obj(serde_json::json!({ "status": "listening", "engine": "native" }))));
        ws.set_onopen(Some(on_open.as_ref().unchecked_ref()));
        on_open.forget();
        let b = bg.clone();
        let on_msg = Closure::<dyn FnMut(MessageEvent)>::new(move |e: MessageEvent| match e.data().as_string().map(|s| js_sys::JSON::parse(&s)) {
            Some(Ok(m)) => b.broadcast(&m),
            Some(Err(err)) => log("reading the local listener", &err),
            None => {}
        });
        ws.set_onmessage(Some(on_msg.as_ref().unchecked_ref()));
        on_msg.forget();
        let b = bg.clone();
        let on_close = Closure::<dyn FnMut(JsValue)>::new(move |_| {
            *b.ws.borrow_mut() = None;
            if b.native() {
                b.broadcast(&obj(serde_json::json!({ "status": "error", "error": "local listener not running (qv listen)" })));
                let b2 = b.clone();
                let retry = Closure::once_into_js(move || {
                    if b2.native() {
                        if let Err(e) = Bg::connect_native(&b2) {
                            log("reconnecting to the local listener", &e);
                        }
                    }
                });
                if let Err(e) = js_sys::global().unchecked_into::<web_sys::WorkerGlobalScope>().set_timeout_with_callback_and_timeout_and_arguments_0(retry.unchecked_ref(), 2000) {
                    log("scheduling a reconnect", &e);
                }
            }
        });
        ws.set_onclose(Some(on_close.as_ref().unchecked_ref()));
        on_close.forget();
        let w = ws.clone();
        let on_error = Closure::<dyn FnMut(JsValue)>::new(move |_| {
            let _ = w.close();
        });
        ws.set_onerror(Some(on_error.as_ref().unchecked_ref()));
        on_error.forget();
        *bg.ws.borrow_mut() = Some(ws);
        Ok(())
    }
}

/// Creates the offscreen document that hosts the engines, unless it exists.
async fn ensure_offscreen() -> Res {
    let filter = js_sys::JSON::parse(r#"{"contextTypes":["OFFSCREEN_DOCUMENT"]}"#)?;
    let have = wasm_bindgen_futures::JsFuture::from(chrome::get_contexts(&filter)?).await?;
    if js_sys::Array::from(&have).length() > 0 {
        return Ok(());
    }
    let opts = js_sys::JSON::parse(r#"{"url":"offscreen.html","reasons":["WORKERS"],"justification":"Runs the recitation model on audio from the page."}"#)?;
    wasm_bindgen_futures::JsFuture::from(chrome::create_offscreen(&opts)?).await?;
    Ok(())
}
