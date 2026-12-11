//! Small DOM helpers, and the error path: everything that fails ends in `report`, which writes to
//! the console and to the Listen bar, so nothing goes unnoticed.
use crate::Res;
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{Document, Element, EventTarget, HtmlElement};

pub fn el(doc: &Document, tag: &str, class: &str) -> Res<HtmlElement> {
    let e: HtmlElement = doc.create_element(tag)?.dyn_into()?;
    if !class.is_empty() {
        e.set_class_name(class);
    }
    Ok(e)
}

pub fn child(doc: &Document, parent: &Element, tag: &str, class: &str) -> Res<HtmlElement> {
    let e = el(doc, tag, class)?;
    parent.append_child(&e)?;
    Ok(e)
}

/// Adds an event listener for the life of the page.
pub fn listen<E: JsCast + 'static>(target: &EventTarget, kind: &str, mut f: impl FnMut(E) + 'static) -> Res {
    let c = Closure::<dyn FnMut(JsValue)>::new(move |e: JsValue| {
        if let Ok(e) = e.dyn_into::<E>() {
            f(e)
        }
    });
    target.add_event_listener_with_callback(kind, c.as_ref().unchecked_ref())?;
    c.forget();
    Ok(())
}

pub fn set_timeout(ms: i32, f: impl FnOnce() + 'static) -> Res {
    let win = web_sys::window().ok_or("no window")?;
    win.set_timeout_with_callback_and_timeout_and_arguments_0(Closure::once_into_js(f).unchecked_ref(), ms)?;
    Ok(())
}

pub fn to_js(v: &serde_json::Value) -> Res<JsValue> {
    js_sys::JSON::parse(&v.to_string())
}

pub fn from_js(v: &JsValue) -> Option<serde_json::Value> {
    let s = js_sys::JSON::stringify(v).ok()?.as_string()?;
    serde_json::from_str(&s).ok()
}

/// `#rrggbb` with an alpha (0..=1) as `rgba(...)`.
pub fn rgba(hex: &str, alpha: f32) -> String {
    let h = hex.trim_start_matches('#');
    let c = |i: usize| u8::from_str_radix(h.get(i..i + 2).unwrap_or("ff"), 16).unwrap_or(255);
    format!("rgba({}, {}, {}, {:.3})", c(0), c(2), c(4), alpha.clamp(0.0, 1.0))
}

pub fn describe(e: &JsValue) -> String {
    e.as_string()
        .or_else(|| e.dyn_ref::<js_sys::Error>().map(|x| String::from(x.message())))
        .or_else(|| js_sys::JSON::stringify(e).ok().and_then(|s| s.as_string()))
        .unwrap_or_else(|| "unknown error".into())
}

/// Logs an error and shows it on the Listen bar (its button turns red; the title holds the text).
pub fn report(context: &str, e: &JsValue) {
    let text = format!("Quran Voice: {context}: {}", describe(e));
    web_sys::console::error_2(&JsValue::from_str(&text), e);
    show_on_bar(&text);
}

fn show_on_bar(text: &str) {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else { return };
    if let Ok(Some(b)) = doc.query_selector(".qv-listen") {
        let _ = b.set_attribute("data-status", "error");
        let _ = b.set_attribute("title", text);
    }
}

/// Panic hook: a bug in the Rust side is reported like any other error.
pub fn panicked(info: &std::panic::PanicHookInfo) {
    let text = format!("Quran Voice crashed: {info}");
    web_sys::console::error_1(&JsValue::from_str(&text));
    show_on_bar(&text);
}
