//! The listener in the browser: the page's audio in, pointer messages (the same JSON `qv listen`
//! sends over its WebSocket) out. The engine is `qv-engine`, as in quran-eg: it band-limits and
//! resamples the input the way training audio was.
use qv_engine::{Heard, Loc};
use wasm_bindgen::prelude::*;

mod host;

#[wasm_bindgen]
pub struct Engine {
    inner: qv_engine::Engine,
}

#[wasm_bindgen]
impl Engine {
    /// `model`: burnpack bytes; `config`, `norm`: the run's JSON files; `reference`: data/ref.json.
    #[wasm_bindgen(constructor)]
    pub fn new(model: Vec<u8>, config: &str, norm: &str, reference: &[u8]) -> Result<Engine, JsError> {
        Ok(Engine { inner: qv_engine::Engine::new(model, config, norm, reference).map_err(|e| JsError::new(&e))? })
    }

    /// Feeds 16 kHz mono audio; returns the newest pointer message, or "" if none is due.
    /// `latency`: seconds from this audio being captured to the pointer being shown.
    pub fn push(&mut self, pcm: &[f32], latency: f32) -> String {
        self.inner.push(pcm, 16000, latency).map(|h| pointer_json(&h, latency)).unwrap_or_default()
    }

    /// The word range on screen, as "s:a:w" locations (a relocation prior).
    pub fn set_visible(&mut self, first: &str, last: &str) {
        if let (Some(a), Some(b)) = (parse(first), parse(last)) {
            self.inner.set_visible(a, b);
        }
    }

    /// Seconds of audio heard so far.
    pub fn heard(&self) -> f32 {
        self.inner.heard()
    }
}

fn parse(s: &str) -> Option<Loc> {
    let p: Vec<u16> = s.split(':').filter_map(|x| x.parse().ok()).collect();
    (p.len() == 3).then(|| (p[0], p[1], p[2]))
}

fn pointer_json(h: &Heard, lat: f32) -> String {
    let l = |(s, a, x): Loc| format!(r#""{s}:{a}:{x}""#);
    let alts: Vec<String> = h.alts.iter().map(|&w| l(w)).collect();
    // Sliding into a look-alike ayah: where the shared phrase ended, and where the reader went.
    let slid = h.slid.map_or(String::new(), |(f, t)| format!(r#","slid":[{},{}]"#, l(f), l(t)));
    format!(
        r#"{{"loc":"{}:{}:{}","word":{},"letter":{},"letters":{},"state":"{:?}","conf":{:.3},"speed":{:.2},"t":{:.2},"lat":{lat:.3},"alts":[{}]{}}}"#,
        h.loc.0, h.loc.1, h.loc.2, h.word, h.letter, h.letters, h.state, h.conf, h.speed, h.t, alts.join(","), slid
    )
}
