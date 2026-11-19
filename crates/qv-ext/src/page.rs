//! What the page tells the engine, and the engine's marks on the page: the visible words (the
//! tracker's page prior), keeping the word being read on screen, the checker's findings (red letters;
//! click a flagged word to replay its clip and say whether it was a mistake), the tariq readout, and
//! the alternatives for openings shared by several surahs.
use crate::chrome::{Highlight, highlights_delete, highlights_set};
use crate::dom::{child, report};
use crate::{App, Res};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{Document, Element, HtmlElement, IntersectionObserver, IntersectionObserverEntry, MouseEvent};

#[derive(Clone, Debug, Deserialize)]
pub struct Finding {
    pub id: u64,
    pub loc: String,
    #[serde(default)]
    pub letter: u32,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub detail: String,
    #[serde(skip)]
    pub label: Option<String>,
    #[serde(skip)]
    pub played: bool,
}

pub struct Page {
    doc: Document,
    visible: HashSet<String>,
    observer: Option<IntersectionObserver>,
    last_report: f64,
    last_ping: f64,
    pub findings: BTreeMap<u64, Finding>,
    pop: Option<(HtmlElement, u64)>,
    tariq: Option<HtmlElement>,
    alts: Option<HtmlElement>,
}

fn key(loc: &str) -> (u32, u32, u32) {
    let mut it = loc.split(':').map(|x| x.parse().unwrap_or(0));
    (it.next().unwrap_or(0), it.next().unwrap_or(0), it.next().unwrap_or(0))
}

/// The `ordinal`-th Arabic letter of a word as a DOM range (marks are skipped).
fn letter_range(doc: &Document, word: &Element, ordinal: u32) -> Res<Option<web_sys::Range>> {
    let is_letter = |c: char| matches!(c, 'ء'..='ي' | 'ٮ' | 'ٱ' | 'ۥ' | 'ۦ');
    let walker = doc.create_tree_walker_with_what_to_show(word, 4)?; // NodeFilter.SHOW_TEXT
    let mut k: i64 = -1;
    let mut start: Option<(web_sys::Node, u32)> = None;
    while let Some(n) = walker.next_node()? {
        let text = n.text_content().unwrap_or_default();
        for (i, c) in text.encode_utf16().enumerate() {
            let ch = char::from_u32(c as u32).unwrap_or(' ');
            if !is_letter(ch) {
                continue;
            }
            k += 1;
            if k == ordinal as i64 {
                start = Some((n.clone(), i as u32));
            } else if k == ordinal as i64 + 1 {
                if let Some((sn, si)) = &start {
                    let r = doc.create_range()?;
                    r.set_start(sn, *si)?;
                    r.set_end(&n, i as u32)?;
                    return Ok(Some(r));
                }
            }
        }
    }
    Ok(match start {
        Some((sn, si)) => {
            let r = doc.create_range()?;
            r.set_start(&sn, si)?;
            r.set_end(&sn, sn.text_content().map_or(0, |t| t.encode_utf16().count() as u32))?;
            Some(r)
        }
        None => None,
    })
}

impl Page {
    pub fn new(doc: &Document) -> Page {
        Page { doc: doc.clone(), visible: HashSet::new(), observer: None, last_report: 0.0, last_ping: 0.0, findings: BTreeMap::new(), pop: None, tariq: None, alts: None }
    }

    /// Watches every word on the page (again after the page loads more; repeats are ignored).
    pub fn observe_words(&self) -> Res {
        let Some(o) = &self.observer else { return Ok(()) };
        let list = self.doc.query_selector_all("[data-word-location]")?;
        for i in 0..list.length() {
            if let Some(n) = list.get(i) {
                o.observe(n.unchecked_ref());
            }
        }
        Ok(())
    }

    /// Messages due this frame: the visible range every second, a keep-alive ping every 20 s.
    pub fn due(&mut self, now: f64) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        if now - self.last_report >= 1000.0 && !self.visible.is_empty() {
            self.last_report = now;
            let first = self.visible.iter().min_by_key(|l| key(l)).cloned().unwrap_or_default();
            let last = self.visible.iter().max_by_key(|l| key(l)).cloned().unwrap_or_default();
            out.push(serde_json::json!({ "visible": [first, last] }));
        }
        if now - self.last_ping >= 20000.0 {
            self.last_ping = now;
            out.push(serde_json::json!({ "ping": 1 }));
        }
        out
    }

    pub fn render_findings(&self) -> Res {
        let h = Highlight::new()?;
        let mut any = false;
        for f in self.findings.values().filter(|f| f.label.as_deref() != Some("false_positive")) {
            let Some(word) = self.doc.query_selector(&format!("[data-word-location=\"{}\"]", f.loc))? else { continue };
            let r = match letter_range(&self.doc, &word, f.letter)? {
                Some(r) => r,
                None => {
                    let r = self.doc.create_range()?;
                    r.select_node_contents(&word)?;
                    r
                }
            };
            h.add(&r);
            any = true;
        }
        if any {
            highlights_set("qv-error", &h)?;
        } else {
            highlights_delete("qv-error")?;
        }
        Ok(())
    }

    fn close_pop(&mut self) {
        if let Some((p, _)) = self.pop.take() {
            p.remove();
        }
    }

    fn open_pop(&mut self, f: &Finding, x: i32, y: i32, win: &web_sys::Window) -> Res {
        self.close_pop();
        let body = self.doc.body().ok_or("no body")?;
        let pop = child(&self.doc, &body, "div", "qv-pop")?;
        child(&self.doc, &pop, "p", "")?.set_text_content(Some(&format!("{}: {}", f.kind, f.detail)));
        for (a, text) in [("play", "▶ Replay"), ("fp", "Not a mistake"), ("ok", "Mistake"), ("undo", "Undo")] {
            let b: web_sys::HtmlButtonElement = child(&self.doc, &pop, "button", "")?.dyn_into()?;
            b.set_text_content(Some(text));
            b.set_attribute("data-a", a)?;
            b.set_disabled(a == "fp" && !f.played);
        }
        let state = child(&self.doc, &pop, "div", "qv-state")?;
        state.set_text_content(f.label.as_ref().map(|l| format!("Marked: {}", l.replace('_', " "))).as_deref());
        let w = win.inner_width()?.as_f64().unwrap_or(1200.0) as i32;
        let h = win.inner_height()?.as_f64().unwrap_or(800.0) as i32;
        pop.style().set_property("left", &format!("{}px", x.min(w - 300)))?;
        pop.style().set_property("top", &format!("{}px", (y + 12).min(h - 140)))?;
        self.pop = Some((pop, f.id));
        Ok(())
    }

    fn pop_state(&self, text: &str) {
        if let Some((p, _)) = &self.pop {
            if let Ok(Some(s)) = p.query_selector(".qv-state") {
                s.set_text_content(Some(text));
            }
        }
    }

    /// Checker and readout messages from the native listener.
    pub fn on_message(&mut self, v: &serde_json::Value) -> Res {
        if let Some(list) = v["findings"].as_array() {
            for f in list {
                if let Ok(f) = serde_json::from_value::<Finding>(f.clone()) {
                    self.findings.insert(f.id, f);
                }
            }
            self.render_findings()?;
        }
        if let (Some(id), Some(wav)) = (v["clip"].as_u64(), v["wav"].as_str()) {
            let audio = web_sys::HtmlAudioElement::new_with_src(&format!("data:audio/wav;base64,{wav}"))?;
            let played = audio.play()?;
            wasm_bindgen_futures::spawn_local(async move {
                if let Err(e) = wasm_bindgen_futures::JsFuture::from(played).await {
                    report("replaying the clip", &e);
                }
            });
            if let Some(f) = self.findings.get_mut(&id) {
                f.played = true;
            }
            if let Some((p, pid)) = &self.pop {
                if *pid == id {
                    if let Ok(Some(b)) = p.query_selector("[data-a=\"fp\"]") {
                        b.remove_attribute("disabled")?;
                    }
                }
            }
        }
        if let (Some(id), Some(label)) = (v["ack"].as_u64(), v["label"].as_str()) {
            if let Some(f) = self.findings.get_mut(&id) {
                f.label = (label != "undo").then(|| label.to_string());
            }
            self.render_findings()?;
            self.pop_state(&if label == "undo" { "Mark removed".to_string() } else { format!("Marked: {}", label.replace('_', " ")) });
        }
        if let Some(t) = v.get("tariq").filter(|t| t.is_object()) {
            if self.tariq.is_none() {
                let body = self.doc.body().ok_or("no body")?;
                self.tariq = Some(child(&self.doc, &body, "div", "qv-tariq")?);
            }
            let text = format!("Madd munfasil: {} (λ {}, {} sites)", t["verdict"].as_str().unwrap_or("?"), t["lambda"], t["sites"]);
            self.tariq.as_ref().unwrap().set_text_content(Some(&text));
        }
        Ok(())
    }

    /// Alternatives for an ambiguous opening (e.g. الٓمٓ): a click tells the tracker which is meant.
    pub fn show_alts(&mut self, alts: &[String]) -> Res {
        if alts.is_empty() {
            if let Some(a) = self.alts.take() {
                a.remove();
            }
            return Ok(());
        }
        if self.alts.is_none() {
            let body = self.doc.body().ok_or("no body")?;
            self.alts = Some(child(&self.doc, &body, "div", "qv-alts")?);
        }
        let box_ = self.alts.as_ref().unwrap();
        box_.set_text_content(Some("Also: "));
        for loc in alts {
            let b = child(&self.doc, box_, "button", "")?;
            b.set_text_content(Some(&loc.split(':').take(2).collect::<Vec<_>>().join(":")));
            b.set_attribute("data-loc", loc)?;
        }
        Ok(())
    }
}

/// Visible-word observer and the click handling for findings and alternatives.
pub fn wire(app: &Rc<App>) -> Res {
    let a = app.clone();
    let cb = Closure::<dyn FnMut(js_sys::Array)>::new(move |entries: js_sys::Array| {
        let mut page = a.page.borrow_mut();
        for e in entries.iter() {
            let Ok(e) = e.dyn_into::<IntersectionObserverEntry>() else { continue };
            let Some(loc) = e.target().get_attribute("data-word-location") else { continue };
            if e.is_intersecting() {
                page.visible.insert(loc);
            } else {
                page.visible.remove(&loc);
            }
        }
    });
    let observer = IntersectionObserver::new(cb.as_ref().unchecked_ref())?;
    cb.forget();
    app.page.borrow_mut().observer = Some(observer);
    app.page.borrow().observe_words()?;

    let a = app.clone();
    let on_click = Closure::<dyn FnMut(MouseEvent)>::new(move |e: MouseEvent| {
        if let Err(err) = a.on_click(&e) {
            report("handling a click", &err);
        }
    });
    app.doc.add_event_listener_with_callback_and_bool("click", on_click.as_ref().unchecked_ref(), true)?;
    on_click.forget();
    Ok(())
}

impl App {
    fn on_click(&self, e: &MouseEvent) -> Res {
        let Some(target) = e.target().and_then(|t| t.dyn_into::<Element>().ok()) else { return Ok(()) };
        let pop = self.page.borrow().pop.as_ref().map(|(p, id)| (p.clone(), *id));
        if let Some((_, id)) = pop.filter(|(p, _)| p.contains(Some(target.as_ref()))) {
            let label = match target.get_attribute("data-a").as_deref() {
                Some("play") => {
                    self.send(serde_json::json!({ "replay": id }));
                    None
                }
                Some("fp") => Some("false_positive"),
                Some("ok") => Some("confirmed"),
                Some("undo") => Some("undo"),
                _ => None,
            };
            if let Some(label) = label {
                self.send(serde_json::json!({ "feedback": { "id": id, "label": label } }));
            }
            e.stop_propagation();
            return Ok(());
        }
        if let Some(loc) = target.get_attribute("data-loc").filter(|_| target.closest(".qv-alts").ok().flatten().is_some()) {
            self.send(serde_json::json!({ "visible": [loc, loc] }));
            return Ok(());
        }
        let word = target.closest("[data-word-location]")?;
        let finding = word.as_ref().and_then(|w| w.get_attribute("data-word-location")).and_then(|loc| self.page.borrow().findings.values().rev().find(|f| f.loc == loc).cloned());
        let mut page = self.page.borrow_mut();
        match finding {
            Some(f) => {
                page.open_pop(&f, e.client_x(), e.client_y(), &self.win)?;
                e.prevent_default();
                e.stop_propagation();
            }
            None => page.close_pop(),
        }
        Ok(())
    }
}
