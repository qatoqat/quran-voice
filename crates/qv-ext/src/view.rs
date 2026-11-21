//! The reading pointer and its accuracy range over quran.com's words. The pointer is quran-dx's: a
//! dot or ring of a share of the line's height, with an optional trail of fading copies, blur, a glow
//! lens and shrinking with speed. The range is a rounded rectangle over the words the tracker could be
//! on (its width follows the uncertainty), clipped to the line. Two copies cross-fade on jumps and new
//! lines. Also the tracker readout and the look-alike notice.
use crate::dom::{child, el, rgba};
use qv_motion::{Follower, Jump, Params, Reading};
use crate::settings::{Settings, Shape};
use crate::Res;
use serde::Deserialize;
use std::collections::HashMap;
use wasm_bindgen::JsCast;
use web_sys::{Document, Element, HtmlElement};

#[derive(Clone, Debug, Deserialize)]
pub struct PointerMsg {
    pub loc: String,
    #[serde(default)]
    pub letter: u16,
    #[serde(default)]
    pub letters: u16,
    pub state: String,
    #[serde(default)]
    pub conf: f32,
    #[serde(default)]
    pub speed: f32,
    #[serde(default)]
    pub t: f32,
    #[serde(default)]
    pub lat: f32,
    #[serde(default)]
    pub alts: Vec<String>,
    #[serde(default)]
    pub slid: Option<(String, String)>,
}

struct Dot {
    el: HtmlElement,
    x: f32,
    y: f32,
    scale: f32,
}

struct Pin {
    root: HtmlElement,
    range: HtmlElement,
    group: HtmlElement,
    dots: Vec<Dot>,
    lens: Option<HtmlElement>,
}

/// A place on a line: `y` is where the pointer centres (a little above the letters' baseline), `h` the
/// line's height, `em` the text size.
#[derive(Clone, Copy)]
struct Point {
    x: f32,
    y: f32,
    h: f32,
    em: f32,
}

/// Where the letters sit in a word's box: the baseline as a share of the box's height, and the text
/// size (px). From the page font's own metrics (the glyph's top plus the font's ascent), through an
/// off-page canvas, so quran.com's document is not touched.
fn letter_metrics(doc: &Document, word: &Element) -> Option<(f32, f32)> {
    let glyph = word.query_selector("[data-quran-render-target]").ok().flatten().unwrap_or_else(|| word.clone());
    let style = web_sys::window()?.get_computed_style(&glyph).ok()??;
    let (size, family) = (style.get_property_value("font-size").ok()?, style.get_property_value("font-family").ok()?);
    let em: f32 = size.trim_end_matches("px").parse().ok()?;
    let canvas: web_sys::HtmlCanvasElement = doc.create_element("canvas").ok()?.dyn_into().ok()?;
    let ctx: web_sys::CanvasRenderingContext2d = canvas.get_context("2d").ok()??.dyn_into().ok()?;
    ctx.set_font(&format!("{size} {family}"));
    let ascent = ctx.measure_text(&glyph.text_content().unwrap_or_default()).ok()?.font_bounding_box_ascent() as f32;
    let (g, w) = (glyph.get_bounding_client_rect(), word.get_bounding_client_rect());
    (w.height() > 0.0 && em > 0.0).then(|| (((g.top() - w.top()) as f32 + ascent) / w.height() as f32, em))
}

pub struct View {
    doc: Document,
    pins: [Pin; 2],
    cur: usize,
    words: Vec<Element>,
    index: HashMap<String, usize>,
    stale_since: Option<f64>,
    follower: Follower,
    params: Params,
    settings: Settings,
    line_y: Option<f32>,
    /// Baseline share of a word box and text size, and the box height they were measured at.
    letters: Option<(f32, f32, f32)>,
    last_xy: Option<(f32, f32)>,
    speed_px: f32,
    shrink_scale: f32,
    last_frame: Option<f64>,
    msg: Option<PointerMsg>,
    recv: f64,
    history: Vec<String>,
    readout: HtmlElement,
    note: HtmlElement,
    note_until: f64,
    last_slide: String,
    last_readout: f64,
}

fn pin(doc: &Document, body: &Element) -> Res<Pin> {
    let root = child(doc, body, "div", "qv-pin qv-off")?;
    let range = child(doc, &root, "div", "qv-range")?;
    let group = child(doc, &root, "span", "qv-dots")?;
    Ok(Pin { root, range, group, dots: Vec::new(), lens: None })
}

impl View {
    pub fn new(doc: &Document) -> Res<View> {
        let body: Element = doc.body().ok_or("no body")?.into();
        let pins = [pin(doc, &body)?, pin(doc, &body)?];
        let readout = child(doc, &body, "div", "qv-debug")?;
        readout.set_text_content(Some("qv: press Listen (Alt+Shift+L)"));
        let note = child(doc, &body, "div", "qv-note")?;
        note.set_hidden(true);
        let mut v = View {
            doc: doc.clone(),
            pins,
            cur: 0,
            words: Vec::new(),
            index: HashMap::new(),
            stale_since: None,
            follower: Follower::default(),
            params: Params::default(),
            settings: Settings::default(),
            line_y: None,
            last_xy: None,
            speed_px: 0.0,
            shrink_scale: 1.0,
            last_frame: None,
            letters: None,
            msg: None,
            recv: 0.0,
            history: Vec::new(),
            readout,
            note,
            note_until: 0.0,
            last_slide: String::new(),
            last_readout: 0.0,
        };
        v.reindex()?;
        v.apply(&Settings::default())?;
        Ok(v)
    }

    /// The page changed (quran.com loads verses as you scroll): re-read the words soon.
    pub fn mark_stale(&mut self, now: f64) {
        self.stale_since = Some(now);
    }

    fn reindex(&mut self) -> Res {
        let list = self.doc.query_selector_all("[data-word-location]")?;
        self.words = (0..list.length()).filter_map(|i| list.get(i)?.dyn_into::<Element>().ok()).collect();
        self.index = self.words.iter().enumerate().filter_map(|(i, e)| Some((e.get_attribute("data-word-location")?, i))).collect();
        self.stale_since = None;
        Ok(())
    }

    pub fn word(&self, loc: &str) -> Option<&Element> {
        self.index.get(loc).map(|&i| &self.words[i])
    }

    /// Applies settings: colours and sizes as CSS variables, the trail and lens rebuilt.
    pub fn apply(&mut self, s: &Settings) -> Res {
        self.settings = s.clone();
        self.params = s.params();
        self.readout.set_hidden(!s.debug);
        let (p, r) = (&s.pointer, &s.range);
        for pin in &mut self.pins {
            let st = pin.root.style();
            st.set_property("--qv-color", &p.color)?;
            st.set_property("--qv-opacity", &format!("{:.2}", p.opacity as f32 / 100.0))?;
            st.set_property("--qv-blur", &format!("{:.2}", p.blur as f32 / 20.0))?;
            st.set_property("--qv-glow", &p.glow.to_string())?;
            st.set_property("--qv-range-fill", &rgba(&r.color, r.opacity as f32 / 100.0))?;
            st.set_property("--qv-range-line", &rgba(&r.color, (r.opacity as f32 / 100.0 * 2.5 + 0.25).min(1.0)))?;
            st.set_property("--qv-range-border", &format!("{}px", r.border))?;
            pin.root.class_list().toggle_with_force("qv-ring", p.shape == Shape::Ring)?;
            pin.range.set_hidden(!r.enabled);
            pin.group.set_hidden(!p.enabled);
            // Trail and lens, as in quran-dx: copies that fade and shrink along the trail.
            pin.group.set_inner_html("");
            pin.dots.clear();
            if let Some(l) = pin.lens.take() {
                l.remove();
            }
            if p.glow > 0 {
                let lens = el(&self.doc, "b", "")?;
                pin.root.insert_before(&lens, Some(pin.group.as_ref()))?;
                pin.lens = Some(lens);
            }
            for i in 0..=p.trail {
                let fade = 1.0 - i as f32 / (p.trail as f32 + 1.0);
                let d = child(&self.doc, &pin.group, "i", "")?;
                d.style().set_property("opacity", &format!("{fade:.2}"))?;
                pin.dots.push(Dot { el: d, x: 0.0, y: 0.0, scale: 0.4 + 0.6 * fade });
            }
        }
        Ok(())
    }

    /// Position on the page: word index + fraction through the word (letters, right to left).
    fn point(&self, c: f32) -> Option<Point> {
        let i = (c.floor().max(0.0) as usize).min(self.words.len().checked_sub(1)?);
        let r = self.words[i].get_bounding_client_rect();
        if r.width() <= 0.0 {
            return None;
        }
        let f = (c - i as f32).clamp(0.0, 1.0);
        let h = r.height() as f32;
        // Until measured: the baseline two thirds down the box, the text 0.57 of it (quran.com's mushaf).
        let (base, em, _) = self.letters.unwrap_or((0.67, h * 0.57, h));
        let lift = f32::from(self.settings.pointer.lift) / 10.0 * em;
        Some(Point { x: (r.right() - f as f64 * r.width()) as f32, y: r.top() as f32 + base * h - lift, h, em })
    }

    /// Measures where the letters sit once per text size (again when the word boxes change height).
    fn measure_letters(&mut self, c: f32) {
        let Some(i) = self.words.len().checked_sub(1).map(|n| (c.floor().max(0.0) as usize).min(n)) else { return };
        let h = self.words[i].get_bounding_client_rect().height() as f32;
        if self.letters.is_some_and(|(_, _, at)| (at - h).abs() < 0.5) || h <= 0.0 {
            return;
        }
        if let Some((base, em)) = letter_metrics(&self.doc, &self.words[i]) {
            self.letters = Some((base, em, h));
        }
    }

    /// Just inside the last word of the ayah word `i` (at `loc`) is in: the pointer runs on no further
    /// before the reader is heard in the next ayah.
    fn ayah_end(&self, i: usize, loc: &str) -> f32 {
        let ayah = loc.rsplit_once(':').map_or(loc, |(a, _)| a);
        let same = |e: &Element| e.get_attribute("data-word-location").is_some_and(|l| l.rsplit_once(':').is_some_and(|(a, _)| a == ayah));
        let last = (i..self.words.len()).take_while(|&k| same(&self.words[k])).last().unwrap_or(i);
        last as f32 + 0.95
    }

    /// Left and right edges of the line word `i` sits on.
    fn line_edges(&self, i: usize, y: f32, h: f32) -> (f32, f32) {
        let on_line = |j: usize| {
            let r = self.words[j].get_bounding_client_rect();
            r.width() > 0.0 && ((r.top() + r.height() / 2.0) as f32 - y).abs() < h * 0.5
        };
        let (mut a, mut b) = (i, i);
        while a > 0 && on_line(a - 1) {
            a -= 1;
        }
        while b + 1 < self.words.len() && on_line(b + 1) {
            b += 1;
        }
        let ra = self.words[a].get_bounding_client_rect();
        let rb = self.words[b].get_bounding_client_rect();
        (rb.left().min(ra.left()) as f32, ra.right().max(rb.right()) as f32)
    }

    fn reading(state: &str) -> Option<Reading> {
        Some(match state {
            "Locked" => Reading::Locked,
            "Tentative" => Reading::Tentative,
            "Drifting" => Reading::Drifting,
            "Paused" => Reading::Paused,
            _ => return None,
        })
    }

    /// A pointer update from the engine.
    pub fn on_pointer(&mut self, m: PointerMsg, now: f64) -> Res {
        if let Some((a, b)) = &m.slid {
            self.show_slide(a, b, now);
        }
        let ayah = m.loc.split(':').take(2).collect::<Vec<_>>().join(":");
        if self.history.last() != Some(&ayah) && m.state == "Locked" && !m.loc.starts_with("0:") {
            self.history.push(ayah);
            if self.history.len() > 6 {
                self.history.remove(0);
            }
        }
        let place = self.index.get(&m.loc).copied().zip(Self::reading(&m.state));
        match place {
            None => {
                self.follower.hide();
                self.pins[self.cur].root.class_list().add_1("qv-off")?;
            }
            Some((i, reading)) => {
                let frac = if m.letters > 0 { ((m.letter as f32 + 0.5) / m.letters as f32).min(0.95) } else { 0.5 };
                let c = i as f32 + frac;
                if self.follower.update(c, reading, m.conf, m.speed, m.t, now / 1000.0, &self.params) == Jump::Respawn {
                    self.respawn(c)?;
                }
                self.follower.set_end(Some(self.ayah_end(i, &m.loc)));
                self.pins[self.cur].root.set_attribute("data-state", &m.state)?;
                // Paused at the ayah's end: faded out until the reader goes on (then a respawn there).
                if self.follower.parked() {
                    self.pins[self.cur].root.class_list().add_1("qv-off")?;
                }
            }
        }
        self.msg = Some(m);
        self.recv = now;
        self.render_readout(now);
        Ok(())
    }

    /// Fades the current pointer out where it stands and the other one in at `c`.
    fn respawn(&mut self, c: f32) -> Res {
        self.pins[self.cur].root.class_list().add_1("qv-off")?;
        self.cur = 1 - self.cur;
        self.line_y = None;
        self.last_xy = None;
        if let Some(p) = self.point(c) {
            for d in &mut self.pins[self.cur].dots {
                (d.x, d.y) = (p.x, p.y);
            }
        }
        let root = &self.pins[self.cur].root;
        root.class_list().add_1("qv-off")?;
        let _ = root.offset_width(); // start the fade-in from transparent
        root.class_list().remove_1("qv-off")?;
        Ok(())
    }

    pub fn frame(&mut self, now: f64) -> Res {
        if self.stale_since.is_some_and(|t| now - t > 200.0) {
            self.reindex()?;
        }
        let dt = self.last_frame.map_or(0.016, |t| ((now - t) / 1000.0) as f32).clamp(0.0, 0.5);
        self.last_frame = Some(now);
        if now > self.note_until && !self.note.hidden() {
            self.note.set_hidden(true);
        }
        if now - self.last_readout > 250.0 {
            self.last_readout = now;
            self.render_readout(now);
        }
        let Some((x, sigma)) = self.follower.tick(now / 1000.0, dt, &self.params) else { return Ok(()) };
        self.measure_letters(x);
        let Some(pt) = self.point(x) else {
            self.pins[self.cur].root.style().set_property("visibility", "hidden")?;
            return Ok(());
        };
        if self.line_y.is_some_and(|y| (pt.y - y).abs() > pt.h * 0.6) {
            self.respawn(x)?;
        }
        self.line_y = Some(pt.y);
        self.draw(x, sigma, pt, dt)
    }

    fn draw(&mut self, x: f32, sigma: f32, pt: Point, dt: f32) -> Res {
        let (p, r) = (&self.settings.pointer, &self.settings.range);
        // Shrink with speed (px/s, smoothed), as quran-dx does with the mouse.
        if let Some((lx, ly)) = self.last_xy {
            let v = ((pt.x - lx).hypot(pt.y - ly)) / dt.max(1e-3);
            self.speed_px += (v - self.speed_px) * 0.3;
        }
        self.last_xy = Some((pt.x, pt.y));
        let want = 1.0 - p.shrink as f32 * 0.08 * (self.speed_px / 1500.0).min(1.0);
        self.shrink_scale += (want - self.shrink_scale) * 0.3;
        let lag = (60.0 - 5.0 * p.trail_distance as f32) / 100.0;
        let d = pt.em * p.size as f32 / 10.0;
        let pin = &mut self.pins[self.cur];
        pin.root.style().set_property("visibility", "")?;
        pin.root.style().set_property("--qv-d", &format!("{d:.1}px"))?;
        // A ring keeps its hole: the line is at most a quarter of its width (10 px from a 40 px ring up).
        pin.root.style().set_property("--qv-ring", &format!("{:.1}px", f32::from(p.ring).min(d / 4.0).max(1.0)))?;
        let (mut tx, mut ty) = (pt.x, pt.y);
        for (k, dot) in pin.dots.iter_mut().enumerate() {
            if k == 0 {
                (dot.x, dot.y) = (pt.x, pt.y);
            } else {
                dot.x += (tx - dot.x) * lag;
                dot.y += (ty - dot.y) * lag;
            }
            dot.el.style().set_property("transform", &format!("translate({:.1}px, {:.1}px) scale({:.3})", dot.x, dot.y, dot.scale * self.shrink_scale))?;
            (tx, ty) = (dot.x, dot.y);
        }
        if let Some(lens) = &pin.lens {
            lens.style().set_property("transform", &format!("translate({:.1}px, {:.1}px) scale({:.3})", pt.x, pt.y, self.shrink_scale))?;
        }
        if r.enabled {
            // The words within the uncertainty, clipped to this line; reading runs right to left.
            let half = sigma * r.spread as f32 / 10.0;
            let i = (x.floor().max(0.0) as usize).min(self.words.len().saturating_sub(1));
            let (line_l, line_r) = self.line_edges(i, pt.y, pt.h);
            let edge = |c: f32| self.point(c).filter(|q| (q.y - pt.y).abs() < pt.h * 0.5).map(|q| q.x);
            let right = edge(x - half).unwrap_or(line_r).min(line_r);
            let left = edge(x + half).unwrap_or(line_l).max(line_l);
            let pad = pt.h * 0.12;
            let height = pt.h * r.size as f32 / 10.0;
            let width = (right - left + 2.0 * pad).max(d);
            let st = self.pins[self.cur].range.style();
            st.set_property("width", &format!("{width:.1}px"))?;
            st.set_property("height", &format!("{height:.1}px"))?;
            st.set_property("border-radius", &format!("{:.1}px", height * r.roundness as f32 / 100.0))?;
            st.set_property("transform", &format!("translate({:.1}px, {:.1}px)", left - pad, pt.y - height / 2.0))?;
        }
        Ok(())
    }

    fn show_slide(&mut self, from: &str, to: &str, now: f64) {
        let key = format!("{from}>{to}");
        if key == self.last_slide {
            return;
        }
        self.last_slide = key;
        let ayah = |l: &str| l.split(':').take(2).collect::<Vec<_>>().join(":");
        self.note.set_text_content(Some(&format!("Continued as {}: the wording up to here is shared with {}", ayah(to), ayah(from))));
        self.note.set_hidden(false);
        self.note_until = now + 8000.0;
    }

    pub fn render_readout(&self, now: f64) {
        let Some(m) = &self.msg else { return };
        let mut parts = m.loc.split(':');
        let (s, a, w) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        // Surah 0: the listener's formulas outside the mushaf.
        let formula = match a {
            "1" => "isti'adha",
            "2" => "basmala",
            _ => "ṣadaqa-llāhu-l-ʿaẓīm",
        };
        let place = if s == "0" { format!("{formula} · word {w}") } else { format!("{s}:{a} · word {w}") };
        let letter = if m.letters > 0 { format!(" · letter {}/{}", (m.letter + 1).min(m.letters), m.letters) } else { String::new() };
        let off = if self.index.contains_key(&m.loc) { "" } else { " · not on page" };
        let lat = if m.lat > 0.0 { format!(" · lat {} ms", (m.lat * 1000.0).round()) } else { String::new() };
        let mut lines = vec![
            format!("{place}{letter}{off}"),
            format!("{} · conf {:.2} · {:.2} w/s{lat} · {:.1} s ago", m.state, m.conf, self.follower.pace(), (now - self.recv) / 1000.0),
        ];
        if !m.alts.is_empty() {
            lines.push(format!("also: {}", m.alts.iter().map(|l| l.split(':').take(2).collect::<Vec<_>>().join(":")).collect::<Vec<_>>().join(", ")));
        }
        if !self.history.is_empty() {
            lines.push(format!("ayahs: {}", self.history.join(" → ")));
        }
        if let Some((a, b)) = &m.slid {
            lines.push(format!("slid: {a} → {b}"));
        }
        self.readout.set_text_content(Some(&lines.join("\n")));
        let _ = self.readout.set_attribute("data-state", &m.state);
    }

    pub fn toggle_readout(&mut self) -> bool {
        self.settings.debug = !self.settings.debug;
        self.readout.set_hidden(!self.settings.debug);
        self.settings.debug
    }
}
