//! Bindings for the browser APIs web-sys does not cover: the extension runtime (ports, offscreen
//! document), extension storage and the CSS Custom Highlight API. Every call that can throw is `catch`, so it
//! comes back as a `Result` instead of an uncaught exception.
use js_sys::{Function, Promise};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    pub type Port;
    #[wasm_bindgen(catch, js_namespace = ["chrome", "runtime"], js_name = connect)]
    pub fn connect() -> Result<Port, JsValue>;
    #[wasm_bindgen(catch, method, js_name = postMessage)]
    pub fn post_message(this: &Port, msg: &JsValue) -> Result<(), JsValue>;
    #[wasm_bindgen(method, getter)]
    pub fn name(this: &Port) -> String;
    #[wasm_bindgen(method, getter, js_name = onMessage)]
    pub fn on_message(this: &Port) -> ChromeEvent;
    #[wasm_bindgen(method, getter, js_name = onDisconnect)]
    pub fn on_disconnect(this: &Port) -> ChromeEvent;

    pub type ChromeEvent;
    #[wasm_bindgen(catch, method, js_name = addListener)]
    pub fn add_listener(this: &ChromeEvent, f: &Function) -> Result<(), JsValue>;

    #[wasm_bindgen(catch, js_namespace = ["chrome", "storage", "local"], js_name = get)]
    pub fn storage_get(key: &str) -> Result<Promise, JsValue>;
    #[wasm_bindgen(catch, js_namespace = ["chrome", "storage", "local"], js_name = set)]
    pub fn storage_set(items: &JsValue) -> Result<Promise, JsValue>;

    #[wasm_bindgen(catch, js_namespace = ["chrome", "runtime"], js_name = getContexts)]
    pub fn get_contexts(filter: &JsValue) -> Result<Promise, JsValue>;
    #[wasm_bindgen(catch, js_namespace = ["chrome", "offscreen"], js_name = createDocument)]
    pub fn create_offscreen(options: &JsValue) -> Result<Promise, JsValue>;

    pub type Highlight;
    #[wasm_bindgen(catch, constructor)]
    pub fn new() -> Result<Highlight, JsValue>;
    #[wasm_bindgen(method)]
    pub fn add(this: &Highlight, range: &web_sys::Range);
    #[wasm_bindgen(catch, js_namespace = ["CSS", "highlights"], js_name = set)]
    pub fn highlights_set(name: &str, h: &Highlight) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch, js_namespace = ["CSS", "highlights"], js_name = delete)]
    pub fn highlights_delete(name: &str) -> Result<bool, JsValue>;
}
