//! The settings panel (gear in the Listen bar, Alt+Shift+P): a floating sidebar over the page, so the
//! real page is the preview. Every control changes the pointer live; values are saved on change.
use crate::dom::{child, report};
use qv_motion::Curve;
use crate::settings::{Settings, Shape};
use crate::{App, Res};
use std::rc::Rc;
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{Document, Element, Event, HtmlElement, HtmlInputElement, HtmlSelectElement};

enum Kind {
    Check,
    Color,
    Range { min: u32, max: u32, step: u32, show: fn(u32) -> String },
    Select(&'static [(&'static str, &'static str)]),
}

struct Control {
    key: &'static str,
    label: &'static str,
    kind: Kind,
    get: fn(&Settings) -> String,
    set: fn(&mut Settings, &str),
}

fn n(v: &str) -> u32 {
    v.parse().unwrap_or(0)
}
fn plain(v: u32) -> String {
    v.to_string()
}
fn pct(v: u32) -> String {
    format!("{v}%")
}
fn ms(v: u32) -> String {
    format!("{v} ms")
}
fn tenths_line(v: u32) -> String {
    format!("{:.1} line", v as f32 / 10.0)
}
fn tenths_text(v: u32) -> String {
    format!("{:.1} × text size", v as f32 / 10.0)
}
fn tenths_word(v: u32) -> String {
    format!("{:.1} words", v as f32 / 10.0)
}
fn words(v: u32) -> String {
    format!("{v} words")
}
fn px(v: u32) -> String {
    format!("{v} px")
}

const SHAPES: &[(&str, &str)] = &[("Circle", "Circle"), ("Ring", "Ring")];
const CURVES: &[(&str, &str)] = &[("Smooth", "Smooth"), ("Spring", "Spring"), ("Linear", "Linear"), ("EaseOut", "Ease out"), ("EaseInOut", "Ease in-out")];

fn sections() -> Vec<(&'static str, Vec<Control>)> {
    vec![
        ("Pointer", vec![
            Control { key: "p.on", label: "Show the pointer", kind: Kind::Check, get: |s| s.pointer.enabled.to_string(), set: |s, v| s.pointer.enabled = v == "true" },
            Control { key: "p.color", label: "Colour", kind: Kind::Color, get: |s| s.pointer.color.clone(), set: |s, v| s.pointer.color = v.into() },
            Control { key: "p.shape", label: "Shape", kind: Kind::Select(SHAPES), get: |s| format!("{:?}", s.pointer.shape), set: |s, v| s.pointer.shape = if v == "Ring" { Shape::Ring } else { Shape::Circle } },
            Control { key: "p.size", label: "Size", kind: Kind::Range { min: 2, max: 20, step: 1, show: tenths_text }, get: |s| s.pointer.size.to_string(), set: |s, v| s.pointer.size = n(v) as u8 },
            Control { key: "p.ring", label: "Ring line", kind: Kind::Range { min: 1, max: 20, step: 1, show: px }, get: |s| s.pointer.ring.to_string(), set: |s, v| s.pointer.ring = n(v) as u8 },
            Control { key: "p.lift", label: "Above the baseline", kind: Kind::Range { min: 0, max: 10, step: 1, show: tenths_text }, get: |s| s.pointer.lift.to_string(), set: |s, v| s.pointer.lift = n(v) as u8 },
            Control { key: "p.opacity", label: "Opacity", kind: Kind::Range { min: 5, max: 100, step: 5, show: pct }, get: |s| s.pointer.opacity.to_string(), set: |s, v| s.pointer.opacity = n(v) as u8 },
            Control { key: "p.trail", label: "Trail", kind: Kind::Range { min: 0, max: 10, step: 1, show: plain }, get: |s| s.pointer.trail.to_string(), set: |s, v| s.pointer.trail = n(v) as u8 },
            Control { key: "p.trail_distance", label: "Trail distance", kind: Kind::Range { min: 1, max: 10, step: 1, show: plain }, get: |s| s.pointer.trail_distance.to_string(), set: |s, v| s.pointer.trail_distance = n(v) as u8 },
            Control { key: "p.blur", label: "Blur", kind: Kind::Range { min: 0, max: 10, step: 1, show: plain }, get: |s| s.pointer.blur.to_string(), set: |s, v| s.pointer.blur = n(v) as u8 },
            Control { key: "p.glow", label: "Glow", kind: Kind::Range { min: 0, max: 10, step: 1, show: plain }, get: |s| s.pointer.glow.to_string(), set: |s, v| s.pointer.glow = n(v) as u8 },
            Control { key: "p.shrink", label: "Shrink with speed", kind: Kind::Range { min: 0, max: 10, step: 1, show: plain }, get: |s| s.pointer.shrink.to_string(), set: |s, v| s.pointer.shrink = n(v) as u8 },
        ]),
        ("Accuracy range", vec![
            Control { key: "r.on", label: "Show the range", kind: Kind::Check, get: |s| s.range.enabled.to_string(), set: |s, v| s.range.enabled = v == "true" },
            Control { key: "r.color", label: "Colour", kind: Kind::Color, get: |s| s.range.color.clone(), set: |s, v| s.range.color = v.into() },
            Control { key: "r.size", label: "Height", kind: Kind::Range { min: 4, max: 20, step: 1, show: tenths_line }, get: |s| s.range.size.to_string(), set: |s, v| s.range.size = n(v) as u8 },
            Control { key: "r.spread", label: "Width per unsure word", kind: Kind::Range { min: 5, max: 30, step: 1, show: tenths_word }, get: |s| s.range.spread.to_string(), set: |s, v| s.range.spread = n(v) as u8 },
            Control { key: "r.opacity", label: "Opacity", kind: Kind::Range { min: 0, max: 100, step: 1, show: pct }, get: |s| s.range.opacity.to_string(), set: |s, v| s.range.opacity = n(v) as u8 },
            Control { key: "r.roundness", label: "Roundness", kind: Kind::Range { min: 0, max: 50, step: 1, show: pct }, get: |s| s.range.roundness.to_string(), set: |s, v| s.range.roundness = n(v) as u8 },
            Control { key: "r.border", label: "Outline", kind: Kind::Range { min: 0, max: 4, step: 1, show: px }, get: |s| s.range.border.to_string(), set: |s, v| s.range.border = n(v) as u8 },
        ]),
        ("Motion", vec![
            Control { key: "m.curve", label: "Curve", kind: Kind::Select(CURVES), get: |s| format!("{:?}", s.motion.curve), set: |s, v| s.motion.curve = Curve::ALL.iter().find(|(c, _)| format!("{c:?}") == v).map_or(Curve::Smooth, |c| c.0) },
            Control { key: "m.glide", label: "Glide time", kind: Kind::Range { min: 60, max: 1500, step: 20, show: ms }, get: |s| s.motion.glide_ms.to_string(), set: |s, v| s.motion.glide_ms = n(v) as u16 },
            Control { key: "m.fade_back", label: "Fade back after", kind: Kind::Range { min: 3, max: 50, step: 1, show: tenths_word }, get: |s| s.motion.fade_back.to_string(), set: |s, v| s.motion.fade_back = n(v) as u8 },
            Control { key: "m.far_jump", label: "Fade on jumps over", kind: Kind::Range { min: 3, max: 40, step: 1, show: words }, get: |s| s.motion.far_jump.to_string(), set: |s, v| s.motion.far_jump = n(v) as u8 },
            Control { key: "m.max_ahead", label: "Run ahead up to", kind: Kind::Range { min: 0, max: 30, step: 1, show: tenths_word }, get: |s| s.motion.max_ahead.to_string(), set: |s, v| s.motion.max_ahead = n(v) as u8 },
            Control { key: "m.wait", label: "Wait before going back", kind: Kind::Range { min: 0, max: 5000, step: 100, show: ms }, get: |s| s.motion.wait_ms.to_string(), set: |s, v| s.motion.wait_ms = n(v) as u16 },
            Control { key: "m.ayah_fade", label: "Fade out at ayah ends (experimental)", kind: Kind::Check, get: |s| s.motion.fade_at_ayah_end.to_string(), set: |s, v| s.motion.fade_at_ayah_end = v == "true" },
        ]),
        ("Display", vec![
            Control { key: "d.debug", label: "Tracker readout (Alt+Shift+D)", kind: Kind::Check, get: |s| s.debug.to_string(), set: |s, v| s.debug = v == "true" },
            Control { key: "d.scroll", label: "Keep the word on screen", kind: Kind::Check, get: |s| s.auto_scroll.to_string(), set: |s, v| s.auto_scroll = v == "true" },
            Control { key: "d.close", label: "Stop listening at ṣadaqa-llāhu-l-ʿaẓīm", kind: Kind::Check, get: |s| s.stop_on_closing.to_string(), set: |s, v| s.stop_on_closing = v == "true" },
        ]),
    ]
}

pub struct Panel {
    root: HtmlElement,
    controls: Vec<(Control, Element, Option<HtmlElement>)>,
}

impl Panel {
    fn build(doc: &Document) -> Res<Panel> {
        let body = doc.body().ok_or("no body")?;
        let root = child(doc, &body, "aside", "qv-panel")?;
        let head = child(doc, &root, "div", "qv-panel-head")?;
        child(doc, &head, "strong", "")?.set_text_content(Some("Quran Voice pointer"));
        let close = child(doc, &head, "button", "qv-panel-close")?;
        close.set_text_content(Some("✕"));
        close.set_attribute("data-act", "close")?;
        close.set_title("Close (Esc)");
        let mut controls = Vec::new();
        for (title, list) in sections() {
            let fs = child(doc, &root, "fieldset", "")?;
            child(doc, &fs, "legend", "")?.set_text_content(Some(title));
            for c in list {
                let row = child(doc, &fs, "label", "qv-row")?;
                child(doc, &row, "span", "")?.set_text_content(Some(c.label));
                let (input, value): (Element, Option<HtmlElement>) = match &c.kind {
                    Kind::Select(opts) => {
                        let s: HtmlSelectElement = child(doc, &row, "select", "")?.dyn_into()?;
                        for (v, label) in opts.iter() {
                            s.add_with_html_option_element(&web_sys::HtmlOptionElement::new_with_text_and_value(label, v)?)?;
                        }
                        (s.into(), None)
                    }
                    kind => {
                        let i: HtmlInputElement = child(doc, &row, "input", "")?.dyn_into()?;
                        match kind {
                            Kind::Check => i.set_type("checkbox"),
                            Kind::Color => i.set_type("color"),
                            Kind::Range { min, max, step, .. } => {
                                i.set_type("range");
                                i.set_min(&min.to_string());
                                i.set_max(&max.to_string());
                                i.set_step(&step.to_string());
                            }
                            Kind::Select(_) => {}
                        }
                        let v = matches!(kind, Kind::Range { .. }).then(|| child(doc, &row, "output", "")).transpose()?;
                        (i.into(), v)
                    }
                };
                input.set_attribute("data-key", c.key)?;
                controls.push((c, input, value));
            }
        }
        let foot = child(doc, &root, "div", "qv-panel-foot")?;
        let reset = child(doc, &foot, "button", "")?;
        reset.set_text_content(Some("Reset to defaults"));
        reset.set_attribute("data-act", "reset")?;
        Ok(Panel { root, controls })
    }

    /// Shows the current values.
    pub fn refresh(&self, s: &Settings) {
        for (c, input, value) in &self.controls {
            let v = (c.get)(s);
            if let Some(i) = input.dyn_ref::<HtmlInputElement>() {
                if matches!(c.kind, Kind::Check) {
                    i.set_checked(v == "true");
                } else {
                    i.set_value(&v);
                }
            } else if let Some(sel) = input.dyn_ref::<HtmlSelectElement>() {
                sel.set_value(&v);
            }
            if let (Some(out), Kind::Range { show, .. }) = (value, &c.kind) {
                out.set_text_content(Some(&show(n(&v))));
            }
        }
    }

    fn read(&self, key: &str) -> Option<(usize, String)> {
        let idx = self.controls.iter().position(|(c, _, _)| c.key == key)?;
        let (c, input, _) = &self.controls[idx];
        let v = if let Some(i) = input.dyn_ref::<HtmlInputElement>() {
            if matches!(c.kind, Kind::Check) { i.checked().to_string() } else { i.value() }
        } else {
            input.dyn_ref::<HtmlSelectElement>()?.value()
        };
        Some((idx, v))
    }
}

/// Opens or closes the panel (built on first use).
pub fn toggle(app: &Rc<App>) -> Res {
    let open = app.panel.borrow().as_ref().map(|p| !p.root.hidden());
    match open {
        Some(true) => {
            if let Some(p) = app.panel.borrow().as_ref() {
                p.root.set_hidden(true);
            }
        }
        Some(false) => {
            let panel = app.panel.borrow();
            let p = panel.as_ref().unwrap();
            p.refresh(&app.settings.borrow());
            p.root.set_hidden(false);
        }
        None => {
            let p = Panel::build(&app.doc)?;
            p.refresh(&app.settings.borrow());
            wire(app, &p.root)?;
            *app.panel.borrow_mut() = Some(p);
        }
    }
    Ok(())
}

fn wire(app: &Rc<App>, root: &HtmlElement) -> Res {
    let a = app.clone();
    let on_input = Closure::<dyn FnMut(Event)>::new(move |e: Event| {
        let Some(key) = e.target().and_then(|t| t.dyn_into::<Element>().ok()).and_then(|t| t.get_attribute("data-key")) else { return };
        let read = a.panel.borrow().as_ref().and_then(|p| p.read(&key));
        let Some((idx, v)) = read else { return };
        let mut s = a.settings.borrow().clone();
        if let Some(p) = a.panel.borrow().as_ref() {
            (p.controls[idx].0.set)(&mut s, &v);
        }
        s.sanitize();
        a.apply_settings(s);
        if let Some(p) = a.panel.borrow().as_ref() {
            p.refresh(&a.settings.borrow());
        }
    });
    root.add_event_listener_with_callback("input", on_input.as_ref().unchecked_ref())?;
    on_input.forget();
    let a = app.clone();
    let on_change = Closure::<dyn FnMut(Event)>::new(move |_| a.save_settings());
    root.add_event_listener_with_callback("change", on_change.as_ref().unchecked_ref())?;
    on_change.forget();
    let a = app.clone();
    let on_click = Closure::<dyn FnMut(Event)>::new(move |e: Event| {
        let act = e.target().and_then(|t| t.dyn_into::<Element>().ok()).and_then(|t| t.get_attribute("data-act"));
        match act.as_deref() {
            Some("close") => {
                if let Err(err) = toggle(&a) {
                    report("closing the settings", &err);
                }
            }
            Some("reset") => {
                let engine = a.settings.borrow().engine.clone();
                a.apply_settings(Settings { engine, ..Settings::default() });
                a.save_settings();
                if let Some(p) = a.panel.borrow().as_ref() {
                    p.refresh(&a.settings.borrow());
                }
            }
            _ => {}
        }
    });
    root.add_event_listener_with_callback("click", on_click.as_ref().unchecked_ref())?;
    on_click.forget();
    Ok(())
}

pub fn is_open(app: &App) -> bool {
    app.panel.borrow().as_ref().is_some_and(|p| !p.root.hidden())
}
