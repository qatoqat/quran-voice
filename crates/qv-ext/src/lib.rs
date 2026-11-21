//! The quran.com content script in Rust (`extension/content.js` only loads it): the Listen bar and
//! microphone, the reading pointer and its accuracy range, the settings panel, the checker's marks, and
//! the messages to and from the engine. Every failure is reported in the console and on the Listen bar
//! (`dom::report`); none is swallowed.
mod background;
mod bar;
mod chrome;
mod dom;
mod page;
mod panel;
pub mod settings;
mod view;

use crate::bar::{Bar, Status};
use crate::dom::report;
use crate::settings::Settings;
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{Document, KeyboardEvent, Window};

pub type Res<T = ()> = Result<T, JsValue>;

pub struct App {
    pub win: Window,
    pub doc: Document,
    port: RefCell<Option<chrome::Port>>,
    pub settings: RefCell<Settings>,
    pub view: RefCell<view::View>,
    pub bar: RefCell<Bar>,
    pub page: RefCell<page::Page>,
    pub panel: RefCell<Option<panel::Panel>>,
}

#[wasm_bindgen]
pub fn run() -> Res {
    std::panic::set_hook(Box::new(dom::panicked));
    let win = web_sys::window().ok_or("no window")?;
    let doc = win.document().ok_or("no document")?;
    let app = Rc::new(App {
        view: RefCell::new(view::View::new(&doc)?),
        bar: RefCell::new(Bar::new(&doc)?),
        page: RefCell::new(page::Page::new(&doc)),
        win,
        doc,
        port: RefCell::new(None),
        settings: RefCell::new(Settings::default()),
        panel: RefCell::new(None),
    });
    App::connect(&app)?;
    page::wire(&app)?;
    App::wire(&app)?;
    App::animate(&app)?;
    let a = app.clone();
    wasm_bindgen_futures::spawn_local(async move { a.load_settings().await });
    Ok(())
}

impl App {
    fn connect(app: &Rc<App>) -> Res {
        let port = chrome::connect()?;
        let a = app.clone();
        let on_msg = Closure::<dyn FnMut(JsValue)>::new(move |m: JsValue| {
            if let Err(e) = a.on_message(&m) {
                report("handling an engine message", &e);
            }
        });
        port.on_message().add_listener(on_msg.as_ref().unchecked_ref())?;
        on_msg.forget();
        let a = app.clone();
        let on_dc = Closure::<dyn FnMut(JsValue)>::new(move |_| App::disconnected(&a));
        port.on_disconnect().add_listener(on_dc.as_ref().unchecked_ref())?;
        on_dc.forget();
        *app.port.borrow_mut() = Some(port);
        Ok(())
    }

    /// The background worker went away: reconnect once; if the extension itself was reloaded, say so.
    fn disconnected(app: &Rc<App>) {
        *app.port.borrow_mut() = None;
        app.bar.borrow_mut().close_mic();
        if let Err(e) = App::connect(app) {
            app.bar.borrow_mut().set_error("The extension was updated or restarted: reload this page");
            report("reconnecting to the extension", &e);
        }
    }

    pub fn post(&self, msg: &JsValue) -> Res {
        self.port.borrow().as_ref().ok_or("not connected to the extension")?.post_message(msg)
    }

    pub fn send(&self, v: serde_json::Value) {
        if let Err(e) = dom::to_js(&v).and_then(|m| self.post(&m)) {
            report("sending to the engine", &e);
        }
    }

    fn on_message(&self, m: &JsValue) -> Res {
        let Some(v) = dom::from_js(m) else { return Ok(()) };
        if v.get("status").is_some() {
            self.bar.borrow_mut().on_status(&v);
        }
        if v.get("loc").is_some() {
            let msg: view::PointerMsg = serde_json::from_value(v.clone()).map_err(|e| JsValue::from_str(&e.to_string()))?;
            let now = self.now();
            self.page.borrow_mut().show_alts(&msg.alts)?;
            if self.settings.borrow().auto_scroll && msg.state != "Searching" {
                self.keep_on_screen(&msg.loc)?;
            }
            // The last word of ṣadaqa-llāhu-l-ʿaẓīm (0:3) or of its form with al-ʿaliyy (0:4).
            let closed = msg.state == "Locked" && matches!(msg.loc.as_str(), "0:3:3" | "0:4:4");
            self.view.borrow_mut().on_pointer(msg, now)?;
            if closed && self.settings.borrow().stop_on_closing && self.bar.borrow().active() {
                self.pause();
            }
        }
        self.page.borrow_mut().on_message(&v)
    }

    fn keep_on_screen(&self, loc: &str) -> Res {
        let view = self.view.borrow();
        let Some(w) = view.word(loc) else { return Ok(()) };
        let r = w.get_bounding_client_rect();
        let h = self.win.inner_height()?.as_f64().unwrap_or(800.0);
        if r.top() < 80.0 || r.bottom() > h - 80.0 {
            let o = web_sys::ScrollIntoViewOptions::new();
            o.set_block(web_sys::ScrollLogicalPosition::Center);
            o.set_behavior(web_sys::ScrollBehavior::Smooth);
            w.scroll_into_view_with_scroll_into_view_options(&o);
        }
        Ok(())
    }

    fn now(&self) -> f64 {
        self.win.performance().map_or(0.0, |p| p.now())
    }

    async fn load_settings(&self) {
        let stored = async {
            let got = wasm_bindgen_futures::JsFuture::from(chrome::storage_get(settings::KEY)?).await?;
            Ok::<_, JsValue>(js_sys::Reflect::get(&got, &settings::KEY.into())?.as_string())
        };
        match stored.await {
            Ok(json) => self.apply_settings(json.map(|j| Settings::from_json(&j)).unwrap_or_default()),
            Err(e) => {
                report("loading the settings", &e);
                self.apply_settings(Settings::default());
            }
        }
    }

    pub fn apply_settings(&self, s: Settings) {
        self.bar.borrow().set_engine(&s.engine);
        if let Err(e) = self.view.borrow_mut().apply(&s) {
            report("applying the settings", &e);
        }
        *self.settings.borrow_mut() = s;
    }

    pub fn save_settings(&self) {
        let json = self.settings.borrow().to_json();
        let items = js_sys::Object::new();
        let saved = js_sys::Reflect::set(&items, &settings::KEY.into(), &json.into()).and_then(|_| chrome::storage_set(&items));
        match saved {
            Ok(p) => wasm_bindgen_futures::spawn_local(async move {
                if let Err(e) = wasm_bindgen_futures::JsFuture::from(p).await {
                    report("saving the settings", &e);
                }
            }),
            Err(e) => report("saving the settings", &e),
        }
    }

    fn pause(&self) {
        let mut bar = self.bar.borrow_mut();
        bar.close_mic();
        bar.status = Status::Paused;
        bar.draw();
        drop(bar);
        self.send(serde_json::json!({ "cmd": "pause" }));
    }

    /// Listen / Pause.
    fn toggle(app: &Rc<App>) -> Res {
        if app.bar.borrow().active() {
            app.pause();
            return Ok(());
        }
        let engine = app.bar.borrow().engine();
        app.bar.borrow_mut().begin_recording(&engine);
        if engine == "native" {
            let mut bar = app.bar.borrow_mut();
            bar.close_mic();
            bar.status = Status::Loading;
            bar.draw();
            drop(bar);
            app.send(serde_json::json!({ "cmd": "start", "engine": engine }));
            Ok(())
        } else {
            bar::open_mic(app, engine)
        }
    }

    fn wire(app: &Rc<App>) -> Res {
        let a = app.clone();
        dom::listen::<web_sys::MouseEvent>(&app.bar.borrow().btn, "click", move |_| {
            if let Err(e) = App::toggle(&a) {
                report("starting or pausing", &e);
            }
        })?;
        let a = app.clone();
        dom::listen::<web_sys::Event>(&app.bar.borrow().pick, "change", move |_| {
            let engine = a.bar.borrow().engine();
            a.settings.borrow_mut().engine = engine;
            a.save_settings();
            // Switching engines while listening restarts with the new one.
            if a.bar.borrow().active() {
                a.bar.borrow_mut().status = Status::Paused;
                if let Err(e) = App::toggle(&a) {
                    report("switching engines", &e);
                }
            }
        })?;
        let a = app.clone();
        dom::listen::<web_sys::MouseEvent>(&app.bar.borrow().save, "click", move |_| {
            if let Err(e) = a.bar.borrow().save_audio(&a.doc) {
                report("saving the audio", &e);
            }
        })?;
        let a = app.clone();
        dom::listen::<web_sys::MouseEvent>(&app.bar.borrow().gear, "click", move |_| {
            if let Err(e) = panel::toggle(&a) {
                report("opening the settings", &e);
            }
        })?;
        let a = app.clone();
        dom::listen::<KeyboardEvent>(&app.doc, "keydown", move |e: KeyboardEvent| {
            if e.key() == "Escape" && panel::is_open(&a) {
                if let Err(err) = panel::toggle(&a) {
                    report("closing the settings", &err);
                }
                return;
            }
            if !(e.alt_key() && e.shift_key()) {
                return;
            }
            let done = match e.code().as_str() {
                "KeyL" => App::toggle(&a),
                "KeyS" => a.bar.borrow().save_audio(&a.doc),
                "KeyP" => panel::toggle(&a),
                "KeyD" => {
                    let on = a.view.borrow_mut().toggle_readout();
                    a.settings.borrow_mut().debug = on;
                    a.save_settings();
                    Ok(())
                }
                _ => return,
            };
            e.prevent_default();
            if let Err(err) = done {
                report("handling a shortcut", &err);
            }
        })?;
        // quran.com loads verses as you scroll: re-read the words and watch the new ones.
        let a = app.clone();
        let on_dom = Closure::<dyn FnMut(js_sys::Array)>::new(move |_| {
            let now = a.now();
            a.view.borrow_mut().mark_stale(now);
            if let Err(e) = a.page.borrow().observe_words() {
                report("watching new words", &e);
            }
        });
        let mo = web_sys::MutationObserver::new(on_dom.as_ref().unchecked_ref())?;
        on_dom.forget();
        let init = web_sys::MutationObserverInit::new();
        init.set_child_list(true);
        init.set_subtree(true);
        let body: web_sys::Node = app.doc.body().ok_or("no body")?.into();
        mo.observe_with_options(&body, &init)?;
        Ok(())
    }

    /// The frame loop: draws the pointer and sends what is due (visible words, keep-alive).
    fn animate(app: &Rc<App>) -> Res {
        let slot: Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>> = Rc::new(RefCell::new(None));
        let next = slot.clone();
        let a = app.clone();
        *slot.borrow_mut() = Some(Closure::new(move |now: f64| {
            if let Err(e) = a.view.borrow_mut().frame(now) {
                report("drawing the pointer", &e);
            }
            let due = a.page.borrow_mut().due(now);
            for m in due {
                a.send(m);
            }
            if let Some(f) = next.borrow().as_ref() {
                if let Err(e) = a.win.request_animation_frame(f.as_ref().unchecked_ref()) {
                    report("scheduling the next frame", &e);
                }
            }
        }));
        app.win.request_animation_frame(slot.borrow().as_ref().ok_or("no frame callback")?.as_ref().unchecked_ref())?;
        std::mem::forget(slot);
        Ok(())
    }
}
