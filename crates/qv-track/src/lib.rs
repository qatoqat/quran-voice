pub mod align;
mod chain;
pub mod check;
mod vad;

pub use chain::Chain;
use vad::Vad;

pub const FRAME_SECS: f32 = 0.04;
/// Window over which "speech without phones" is judged. A peaky CTC model emits one spike at the
/// start of a long vowel and blanks after it, so this must exceed the longest madd (6 counts of a
/// slow reciter is over 1.5 s), or held madds are mistaken for missing evidence.
const EVIDENCE_FRAMES: usize = 60;
const QFIT_FLOOR: f32 = 0.4;
const C: usize = qv_text::units::NUM_CLASSES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Searching,
    Tentative,
    Locked,
    Drifting,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pointer {
    /// Other words recited identically so far (the reading is ambiguous among them), up to 6.
    pub alts: [u32; 6],
    pub n_alts: u8,
    pub word: u32,
    pub loc: (u16, u16, u16),
    /// Ordinal of the base letter being read within the word (Arabic letters U+0621–U+064A,
    /// U+066E, U+0671, U+06E5, U+06E6 count; marks do not).
    pub letter: u16,
    pub state: State,
    pub confidence: f32,
    /// Reader speed, units per second.
    pub speed: f32,
    /// Set for ~3 s after the reader slid from the end of a phrase into its look-alike ayah:
    /// (last shared word where they were, first word of the twin's continuation).
    pub slid: Option<(u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub eps_ins: f32,
    pub jump_speech: f32,
    pub jump_onset: f32,
    pub jump_search: f32,
    /// Seconds to project the displayed position ahead (pipeline latency).
    pub lead_secs: f32,
    /// Posterior tempering exponent (p^kappa): < 1 lifts weak phone spikes at word onsets, which
    /// otherwise leave the pointer on the previous word (0.45–0.6 gains ~0.7 pt exact word on dev but costs ~1.5–3 pt ayah-correct in the scenario bench, so off).
    pub kappa: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self { eps_ins: 0.02, jump_speech: 2e-4, jump_onset: 0.25, jump_search: 0.05, lead_secs: 0.0, kappa: 1.0 }
    }
}

pub struct Tracker {
    chain: Chain,
    ctx: Vec<u64>,
    last_locked: Option<u32>,
    opts: Options,
    alpha: Vec<f32>,
    next: Vec<f32>,
    global: Vec<f32>,
    visible: Option<std::ops::Range<u32>>,
    vad: Vad,
    q: f32,
    /// EMA, over confident phone spikes, of how much of the hypothesis expected that phone at its
    /// current or next position (0..1). Most CTC frames are blank, which any position explains, so
    /// only spikes can show that the hypothesis has fallen out of step with the audio.
    fit: f32,
    /// Strength (0..1) of the forward push at reading speed when the top mode no longer explains
    /// the consonants heard (DESIGN §14.2), and how long it has been strong.
    push: f32,
    push_frames: u32,
    last_best: usize,
    /// Display anticipation: after a pause on an ayah's last word, show the next ayah's first word
    /// from the onset until evidence agrees or contradicts (frames left).
    anticipate: Option<(u32, u32)>,
    /// Ayah-final word the reader paused on (anticipation fires only from there).
    paused_end: Option<u32>,
    /// First unit of 1:2 and the first units of every other surah: where the basmala leads.
    after_basmala: (usize, Vec<usize>),
    exp: Experiments,
    twins: Vec<[u8; 2]>,
    peak_recent: [f32; EVIDENCE_FRAMES],
    /// Frame of the last phone peak (> 0.15).
    last_peak: u64,
    /// Mean energy of frames with a confident phone: the reader's speech level.
    speech_level: Option<f32>,
    /// This frame is speech by that level (or has phones).
    speechy: bool,
    frame: u64,
    speed: f32,
    speed_anchor: Option<(u64, usize)>,
    voiced_secs: f32,
    silent_frames: u32,
    /// Frames the energy VAD alone has called silent, and an onset jump armed by a breath / due now.
    vad_silent: u64,
    armed: bool,
    fire: bool,
    low_q_frames: u32,
    shown: Option<Pointer>,
    pending_back: Option<(u32, u32)>,
    /// Look-alike continuations as unit positions (last required unit of the shared run → first
    /// unit of the twin's next word); per target word, its source words; the last slide seen.
    slides: Vec<(u32, u32, f32)>,
    slide_from: std::collections::HashMap<u32, Vec<u32>>,
    slid: Option<(u32, u32, u64)>,
    slide_pending: Option<(u32, u32, u64)>,
    /// Words inside a shared run, and the last displayed Locked word outside one: a slide needs
    /// the reader established in A (or just before it) before the shared run began.
    shared: Vec<bool>,
    last_unique: Option<u32>,
    /// Chain positions of the isti'adha (first, last), of the basmala's start, and of the ayah starts
    /// on the visible page: where the isti'adha leads.
    ist: Option<(usize, usize)>,
    basmala_start: usize,
    page_starts: Vec<usize>,
}

impl Tracker {
    pub fn new(chain: Chain, opts: Options) -> Self {
        let n = chain.len();
        let total: f32 = chain.entry.iter().sum();
        let global: Vec<f32> = chain.entry.iter().map(|b| b / total).collect();
        let mut alpha = vec![0f32; n];
        for (w, g) in global.iter().enumerate() {
            alpha[chain.word_start[w] as usize] += g;
        }
        let ctx = chain.context_hashes();
        let (edges, shared) = chain.slide_edges();
        let ist = chain.istiadha();
        let basmala_start = chain.loc.iter().position(|&l| l == (1, 1, 1)).map_or(0, |w| chain.word_start[w] as usize);
        let last_required = |w: u32| {
            let end = chain.word_start.get(w as usize + 1).map_or(chain.len(), |&x| x as usize);
            (chain.word_start[w as usize] as usize..end).rev().find(|&j| !chain.opt[j]).unwrap_or(end - 1) as u32
        };
        // The slide share leaving a word is split across its twins.
        let mut out_degree: std::collections::HashMap<u32, f32> = Default::default();
        for &(f, _) in &edges {
            *out_degree.entry(f).or_default() += 1.0;
        }
        let slides = edges.iter().map(|&(f, t)| (last_required(f), chain.word_start[t as usize], 1.0 / out_degree[&f])).collect();
        let mut slide_from: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        for &(f, t) in &edges {
            slide_from.entry(t).or_default().push(f);
        }
        let after_basmala = basmala_exits(&chain);
        Self {
            chain,
            ctx,
            last_locked: None,
            opts,
            alpha,
            next: vec![0f32; n],
            global,
            visible: None,
            vad: Vad::default(),
            q: 1.0,
            fit: 1.0,
            push: 0.0,
            push_frames: 0,
            last_best: 0,
            anticipate: None,
            paused_end: None,
            after_basmala,
            exp: Experiments::from_env(),
            twins: twin_table(),
            peak_recent: [0.0; EVIDENCE_FRAMES],
            last_peak: 0,
            speech_level: None,
            speechy: true,
            frame: 0,
            speed: 4.8,
            speed_anchor: None,
            voiced_secs: 0.0,
            silent_frames: 0,
            vad_silent: 0,
            armed: false,
            fire: false,
            low_q_frames: 0,
            shown: None,
            pending_back: None,
            slides,
            slide_from,
            slid: None,
            slide_pending: None,
            shared,
            last_unique: None,
            ist,
            basmala_start,
            page_starts: Vec::new(),
        }
    }

    pub fn chain(&self) -> &Chain {
        &self.chain
    }

    /// Words visible on the page (from the content script), used as a relocation prior.
    pub fn set_visible(&mut self, words: std::ops::Range<u32>) {
        let ch = &self.chain;
        self.page_starts = words.clone().filter(|&w| ch.verse_first_word[ch.verse[w as usize] as usize] == w).map(|w| ch.word_start[w as usize] as usize).collect();
        self.visible = Some(words);
    }

    fn best(&self) -> usize {
        self.alpha.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
    }

    /// Landing distribution for jumps, relative to the best word `m`, as sparse (position, mass).
    fn jumps(&self, m: u32, mass: f32, searching: bool, out: &mut Vec<(usize, f32)>) {
        out.clear();
        let ch = &self.chain;
        // While searching, `visible_search` of the mass goes to the page the reader has open.
        let page = if searching && self.visible.is_some() { self.exp.visible_search } else { 0.0 };
        let k = 1.0 - page;
        let v = ch.verse[m as usize] as usize;
        let back_from = ch.verse_first_word[v.saturating_sub(3)];
        let fwd_to = ch.verse_first_word.get(v + 3).copied().unwrap_or(ch.words() as u32);
        let share = |range: std::ops::Range<u32>, w: &dyn Fn(u32) -> f32, s: f32, out: &mut Vec<(usize, f32)>| {
            let tot: f32 = range.clone().map(w).sum();
            if tot > 0.0 {
                for wi in range {
                    out.push((ch.word_start[wi as usize] as usize, mass * s * w(wi) / tot));
                }
            }
        };
        share(back_from..m + 1, &|wi| ch.entry[wi as usize] * (-((m - wi) as f32) / 25.0).exp(), 0.70 * k, out);
        share(m + 1..fwd_to, &|wi| ch.entry[wi as usize] * (-((wi - m) as f32) / 8.0).exp(), 0.12 * k, out);
        if let Some(vis) = &self.visible {
            share(vis.clone(), &|wi| ch.entry[wi as usize], 0.08 * k + page, out);
        }
        let (s, _, _) = ch.loc[m as usize];
        let surah_first = ch.verse_first_word[ch.verse[m as usize] as usize - (ch.loc[m as usize].1 as usize - 1)];
        let surah_end = (surah_first..ch.words() as u32).find(|&w| ch.loc[w as usize].0 != s).unwrap_or(ch.words() as u32);
        share(surah_first..surah_end, &|wi| ch.entry[wi as usize], 0.05 * k, out);
        if (s, ch.loc[m as usize].1) == (1, 1) {
            share(0..ch.words() as u32, &|wi| if ch.loc[wi as usize].1 == 1 && ch.loc[wi as usize].2 == 1 { 1.0 } else { 0.0 }, 0.3 * k, out);
        }
    }

    /// Feeds one 40 ms frame of log-posteriors and its log-mel energy.
    pub fn push(&mut self, logp: &[f32], energy: f32) -> Option<Pointer> {
        let raw: Vec<f32> = logp.iter().take(C).map(|v| v.exp()).collect();
        let p: Vec<f32> = if self.opts.kappa == 1.0 {
            raw.clone()
        } else {
            let t: Vec<f32> = logp.iter().take(C).map(|v| (v * self.opts.kappa).exp()).collect();
            let z: f32 = t.iter().sum();
            t.iter().map(|v| v / z).collect()
        };
        // Non-blank posterior mass of this frame; evidence is judged on its sum over 0.6 s, not on
        // single sharp peaks, which a partly trained or uncertain model rarely produces.
        let peak = raw[1..].iter().cloned().fold(0.0, f32::max);
        self.peak_recent[(self.frame % EVIDENCE_FRAMES as u64) as usize] = peak;
        // Speech if the energy VAD says so, or the model is emitting phones: the energy floor alone
        // cannot tell when a recording starts mid-recitation.
        let n = EVIDENCE_FRAMES as u64;
        let phones = (0..8).any(|k| self.peak_recent[((self.frame + n - k) % n) as usize] > 0.3);
        let vad_voiced = self.vad.push(energy);
        let voiced = vad_voiced || (self.frame >= 8 && phones);
        // QV_X_ONSET_GAP: a breath, counted from the energy alone (a phone keeps `voiced` on for 8
        // frames, so a 0.4 s breath never made an onset), arms the onset jump; it fires on the first
        // confident phone after it, where the landing's emission says which word starts (the first
        // voiced frame is mostly blank).
        if self.exp.onset_gap > 0 {
            self.vad_silent = if vad_voiced { 0 } else { self.vad_silent + 1 };
            if self.vad_silent >= self.exp.onset_gap {
                self.armed = true;
            }
        }
        // The reader's speech level, from frames with a confident phone. Sound far below it with no phones
        // is a room, not a reader: nothing moves the pointer on it without evidence (the drift, the push,
        // the next ayah shown at an onset). The energy VAD alone, judged against the quietest moment of
        // the last 10 s, calls a slightly louder silence speech. QV_X_SPEECH_DROP: how far below, in
        // log-mel units (0 = off).
        if peak > 0.3 {
            self.speech_level = Some(self.speech_level.map_or(energy, |l| l + (energy - l) * 0.02));
        }
        let drop = self.exp.speech_drop;
        let speechy = phones || drop <= 0.0 || self.speech_level.is_none_or(|l| energy > l - drop);
        self.speechy = speechy;
        let onset = voiced && self.silent_frames >= 8;
        if self.armed && vad_voiced && peak > 0.3 {
            self.armed = false;
            self.fire = true;
        }
        self.silent_frames = if voiced { 0 } else { self.silent_frames + 1 };
        if peak > 0.15 {
            self.last_peak = self.frame;
        }
        let best_now = self.best();
        let evidence = if self.exp.drift_gap == 0 {
            self.peak_recent.iter().any(|&x| x > 0.15)
        } else {
            // A held madd sounds on with no new peak for up to ~2 s (six counts), so near one the
            // long window stays; elsewhere voiced audio with no peak for `drift_gap` frames is speech
            // the model cannot read (noise, mumbling, an unfamiliar voice): the pointer drifts on.
            use qv_text::phonemize::{MADD_NONE, MADD_TABII};
            let ch = &self.chain;
            let near = best_now..(best_now + 3).min(ch.len());
            // Held sounds short of a long madd: a natural madd, the ghunnah nasal, a doubled m or n.
            let held = |k: usize| {
                let u = qv_text::units::name(ch.unit[k]);
                ch.madd[k] == MADD_TABII || u == "N" || (matches!(u, "m" | "n") && k + 1 < ch.len() && ch.unit[k + 1] == ch.unit[k])
            };
            let window = if near.clone().any(|k| !matches!(ch.madd[k], MADD_NONE | MADD_TABII)) {
                EVIDENCE_FRAMES as u64
            } else if near.into_iter().any(held) {
                (self.exp.drift_gap * 3 / 2).min(EVIDENCE_FRAMES as u64)
            } else {
                self.exp.drift_gap
            };
            self.frame.saturating_sub(self.last_peak) <= window
        };
        let q_peaks = if !voiced || evidence {
            self.q + (1.0 - self.q) * 0.5
        } else if speechy {
            self.q * 0.95
        } else {
            self.q
        };
        // Fit gate: confident phones that the hypothesis cannot explain (a stretch the model
        // mishears) are no better than no phones. A poor fit for ~1 s lowers q, so the pointer
        // drifts at the reader's speed instead of sticking; a good fit restores it.
        // Vowels occur in nearly every word, so only consonant spikes can show which word the
        // audio is in.
        let (cons_unit, cons_peak) = raw.iter().enumerate().skip(1)
            .filter(|(u, _)| !matches!(qv_text::units::name(*u as u8), "a" | "i" | "u" | "A" | "I" | "U"))
            .fold((0usize, 0f32), |b, (u, &v)| if v > b.1 { (u, v) } else { b });
        let state_prev = self.shown.map(|s| s.state);
        if best_now.abs_diff(self.last_best) > 60 || onset || matches!(state_prev, Some(State::Searching) | None) {
            self.fit = 1.0;
        }
        self.last_best = best_now;
        if cons_peak > 0.5 {
            let _ = cons_unit;
            let ch = &self.chain;
            let n = self.alpha.len();
            let (lo, hi) = (best_now.saturating_sub(30), (best_now + 31).min(n));
            let (mut explain, mut mass) = (0.0, 0.0);
            for j in lo..hi {
                let a = self.alpha[j];
                let mut e = raw[ch.unit[j] as usize];
                if ch.alt[j] > 0 {
                    e = e.max(raw[ch.alt[j] as usize]);
                }
                for k in 1..=2 {
                    if j + k < n {
                        e = e.max(raw[ch.unit[j + k] as usize]);
                    }
                }
                explain += a * e;
                mass += a;
            }
            if mass > 1e-6 {
                self.fit += ((explain / mass / cons_peak).min(1.0) - self.fit) * 0.15;
            }
        }
        // Push strength: a poorly fitting top mode is carried forward at reading speed.
        let following = matches!(state_prev, Some(State::Locked | State::Drifting | State::Tentative));
        // So is speech with no readable phones at all at a place the tracker is sure of
        // (QV_X_DRIFT): the blank it emits would otherwise pay for staying put. A tentative
        // place is not carried (a cold start on a held "alif lam mim" would be pushed off it).
        let blind = self.exp.drift_gap > 0 && !evidence && speechy && matches!(state_prev, Some(State::Locked | State::Drifting));
        // The push grows over a second window: a breath just past the first barely moves it, seconds
        // of noise do.
        let gap = self.frame.saturating_sub(self.last_peak) as f32;
        let ramp = ((gap - self.exp.drift_gap as f32) / self.exp.drift_gap.max(1) as f32).clamp(0.0, 1.0);
        let u = if voiced && self.silent_frames < 5 && following {
            if blind { ramp.max(((0.40 - self.fit) / 0.25).clamp(0.0, 1.0)) } else { ((0.40 - self.fit) / 0.25).clamp(0.0, 1.0) }
        } else {
            0.0
        };
        self.push += (u - self.push) * 0.2;
        let q_fit = if voiced { ((self.fit - 0.15) / 0.25).clamp(0.0, 1.0) } else { 1.0 };
        // The spike fit is tracked (see DESIGN §13, open item) but not yet used: feeding it into q
        // made re-acquisition worse on mismatched audio.
        let _ = (q_fit, QFIT_FLOOR);
        self.q = q_peaks;
        let q = self.q;
        let temper = |x: f32| q * x + (1.0 - q) / C as f32;

        // Stay/advance weights. With good evidence the CTC posteriors already say when to advance,
        // so both weigh 1 (as in CTC's own forward pass); a speed-based duration prior here would
        // make every correct advance cost ~4x against lingering. As evidence fades the weights
        // blend into the reader's speed, which is what drives drift. Silence stops advancing.
        let a_speed = (self.speed * FRAME_SECS).min(0.6);
        let (w_stay, a) = if self.silent_frames >= 5 {
            (1.0, 0.0)
        } else {
            (q + (1.0 - q) * (1.0 - a_speed), q + (1.0 - q) * a_speed)
        };
        let state_was = self.shown.map(|s| s.state);
        let lt = if state_was == Some(State::Searching) || state_was.is_none() {
            if voiced { self.opts.jump_search } else { 0.0 }
        } else if if self.exp.onset_gap > 0 { std::mem::take(&mut self.fire) } else { onset } {
            self.opts.jump_onset
        } else if voiced {
            self.opts.jump_speech
        } else {
            0.0
        };
        // Poor fit may also mean the reader moved (a restart): allow more jump mass.
        let lt = lt.max(0.01 * self.push);
        let pa_full = self.push * a_speed;
        let (w_lo, w_hi) = (best_now.saturating_sub(30), best_now + 90);

        let free_opt = self.exp.free_opt;
        let opt_skip = if free_opt { 1.0 } else { 0.3 };
        let twin_credit = self.exp.twin_credit;
        let ch = &self.chain;
        let basmala_split = !self.exp.old_basmala;
        let fat2 = self.after_basmala.0;
        let ist0 = self.ist.map_or(usize::MAX, |i| i.0);
        let (blank, eps) = (p[0], self.opts.eps_ins);
        let n = ch.len();
        let mut emit = vec![0f32; n];
        let mut prev_stay = 1.0f32;
        for j in 0..n {
            let mut m = p[ch.unit[j] as usize] + if ch.alt[j] > 0 { p[ch.alt[j] as usize] } else { 0.0 };
            if twin_credit > 0.0 {
                let tw = self.twins[ch.unit[j] as usize];
                let pt = tw.iter().filter(|&&t| t > 0).map(|&t| p[t as usize]).fold(0.0, f32::max);
                m += twin_credit * pt;
            }
            emit[j] = m;
            let stay = blank + m + eps * (1.0 - blank - m).max(0.0);
            // Nothing flows into the isti'adha from 114:6, which precedes it in the chain.
            let from = |k: usize| j >= k && !(j >= ist0 && j - k < ist0);
            let adv_in = if from(1) { a * self.alpha[j - 1] } else { 0.0 };
            // After the basmala the reader may start any surah, not only al-Fatiha's next ayah.
            let adv_in = if j == fat2 && basmala_split { 0.5 * adv_in } else { adv_in };
            // Skips: optional units are free-ish; a missed phone (deletion) costs 0.1, two 0.02.
            let s2 = if from(2) { (if ch.opt[j - 1] { opt_skip } else { 0.1 }) * a * self.alpha[j - 2] } else { 0.0 };
            let s3 = if from(3) { (if ch.opt[j - 1] && ch.opt[j - 2] { opt_skip } else { 0.02 }) * a * self.alpha[j - 3] } else { 0.0 };
            // Three optional units in a row (pause-form tail + hamzat-wasl prefix).
            let s4 = if free_opt && from(4) && ch.opt[j - 1] && ch.opt[j - 2] && ch.opt[j - 3] { a * self.alpha[j - 4] } else { 0.0 };
            let s3 = s3 + s4;
            // Likelihood-neutral transport: pushed mass pays the stay emission of where it came from,
            // so only position moves, not the evidence balance between places (DESIGN §14.2).
            // Never across the end of an ayah: a reader stops there, and going on needs evidence.
            let same_verse = |a: usize, b: usize| ch.verse[ch.word[a] as usize] == ch.verse[ch.word[b] as usize];
            let pa = if j >= w_lo && j <= w_hi && j + 1 < n && same_verse(j, j + 1) { pa_full } else { 0.0 };
            let pa_in = if j > w_lo && j <= w_hi + 1 && same_verse(j - 1, j) { pa_full } else { 0.0 };
            let pushed = if pa_in > 0.0 && from(1) { temper(prev_stay) * pa_in * self.alpha[j - 1] } else { 0.0 };
            prev_stay = stay;
            self.next[j] = (temper(stay) * w_stay * (1.0 - pa) * self.alpha[j] + temper(m) * (adv_in + s2 + s3) + pushed) * (1.0 - lt);
        }
        // Only after a pause or while searching: during continuous speech the per-frame jump mass
        // would land on blanks everywhere and flicker the display.
        if basmala_split && fat2 >= 1 && !self.after_basmala.1.is_empty() {
            let out = 0.5 * a * self.alpha[fat2 - 1] / self.after_basmala.1.len() as f32;
            for &pos in &self.after_basmala.1 {
                self.next[pos] += temper(emit[pos]) * out * (1.0 - lt);
            }
        }
        // The isti'adha leads to the basmala or straight to an ayah on the page being read (with no
        // page known, to any surah's start).
        if let Some((_, ie)) = self.ist {
            let out = a * self.alpha[ie] * (1.0 - lt);
            if out > 1e-9 {
                let b0 = self.basmala_start;
                self.next[b0] += temper(emit[b0]) * 0.35 * out;
                let n_t = if self.page_starts.is_empty() { self.after_basmala.1.len() } else { self.page_starts.len() };
                for i in 0..n_t {
                    let t = if self.page_starts.is_empty() { self.after_basmala.1[i] } else { self.page_starts[i] };
                    self.next[t] += temper(emit[t]) * 0.65 * out / n_t as f32;
                }
            }
        }
        // Look-alike continuations: part of the flow leaving a shared run's last word may continue
        // with the twin ayah's next word instead (a reader sliding into the other ayah).
        let slide = self.exp.slide;
        if slide > 0.0 {
            for i in 0..self.slides.len() {
                let (je, jt, share) = self.slides[i];
                let m = self.alpha[je as usize];
                if m > 1e-6 {
                    self.next[jt as usize] += temper(emit[jt as usize]) * slide * share * a * m * (1.0 - lt);
                }
            }
        }
        let land_blank = (onset || matches!(state_was, Some(State::Searching) | None)) && std::env::var("QV_X_LAND").is_ok();
        if lt > 0.0 {
            let m = ch.word[self.best()];
            let mut js = Vec::new();
            self.jumps(m, lt, matches!(state_was, Some(State::Searching) | None), &mut js);
            // Experiment (off: -1.1 pt ayah-correct in the scenario bench): land a jump in the blank
            // before the word's first unit instead of on the unit's own spike.
            let land = |pos: usize| if land_blank { temper(blank + emit[pos]) } else { temper(emit[pos]) };
            for (pos, w) in js {
                self.next[pos] += land(pos) * w;
            }
            for (wi, g) in self.global.iter().enumerate() {
                let pos = ch.word_start[wi] as usize;
                self.next[pos] += land(pos) * lt * 0.05 * g;
            }
        }
        let sum: f32 = self.next.iter().sum();

        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            for (a, x) in self.alpha.iter_mut().zip(&self.next) {
                let v = x * inv;
                *a = if v < 1e-30 { 0.0 } else { v };
            }
        }
        self.frame += 1;
        if voiced {
            self.voiced_secs += FRAME_SECS;
        }
        self.update_display(voiced)
    }

    fn update_display(&mut self, voiced: bool) -> Option<Pointer> {
        let j = self.best();
        let lo = j.saturating_sub(30);
        let hi = (j + 31).min(self.alpha.len());
        let mut c: f32 = self.alpha[lo..hi].iter().sum();
        // Equivalence class: modes whose recent context is identical to the best one's. Their mass
        // together is the confidence in *what* is being recited; which copy it is stays open.
        let mut equivalents: Vec<usize> = Vec::new();
        if c < 0.6 {
            let h = self.ctx[j];
            let mut k = 0;
            while k < self.alpha.len() {
                if self.ctx[k] == h && self.alpha[k] > 1e-4 && k.abs_diff(j) > 30 {
                    equivalents.push(k);
                    k += 30;
                } else {
                    k += 1;
                }
            }
            let extra: f32 = equivalents.iter().map(|&e| self.alpha[e.saturating_sub(30)..(e + 31).min(self.alpha.len())].iter().sum::<f32>()).sum();
            if c + extra < 0.4 {
                equivalents.clear();
            } else {
                c += extra;
            }
        }
        self.low_q_frames = if voiced && self.q < 0.3 { self.low_q_frames + 1 } else if self.q > 0.7 { 0 } else { self.low_q_frames };
        self.push_frames = if self.push > 0.5 { self.push_frames + 1 } else { 0 };
        let pushed_out = self.push_frames > 200;
        if pushed_out {
            self.push = 0.0;
            self.push_frames = 0;
            self.fit = 1.0;
        }
        let ambiguous = !equivalents.is_empty();
        let mut state = if c < 0.35 || self.low_q_frames > 200 || pushed_out {
            State::Searching
        } else if c < 0.6 || ambiguous {
            State::Tentative
        } else if !voiced && self.silent_frames >= 5 {
            State::Paused
        } else if self.q < 0.3 || self.push > 0.5 {
            State::Drifting
        } else {
            State::Locked
        };
        if self.low_q_frames > 200 {
            self.speed = 4.8;
        }
        if state == State::Locked && self.q > 0.7 && voiced && self.push < 0.2 {
            match self.speed_anchor {
                Some((f0, j0)) if self.frame - f0 >= 25 => {
                    let secs = (self.frame - f0) as f32 * FRAME_SECS;
                    if j >= j0 && j - j0 < 40 {
                        let v = ((j - j0) as f32 / secs).clamp(2.5, 14.0);
                        let k = secs / 8.0;
                        self.speed += (v - self.speed) * k.min(1.0);
                    }
                    self.speed_anchor = Some((self.frame, j));
                }
                None => self.speed_anchor = Some((self.frame, j)),
                _ => {}
            }
        } else if state != State::Locked {
            self.speed_anchor = None;
        }
        let mut j = j;
        let mut alts = [0u32; 6];
        let mut n_alts = 0u8;
        if ambiguous {
            let mut cands: Vec<usize> = vec![j];
            cands.extend(&equivalents);
            let wd = |p: usize| self.chain.word[p];
            let vis = self.visible.clone();
            let last = self.last_locked;
            cands.sort_by_key(|&p| {
                let w = wd(p);
                let in_vis = vis.as_ref().is_some_and(|r| r.contains(&w));
                let dist = last.map_or(u32::MAX, |l| l.abs_diff(w));
                (!in_vis, dist, p)
            });
            j = cands[0];
            for &p in cands[1..].iter().take(6) {
                alts[n_alts as usize] = wd(p);
                n_alts += 1;
            }
        }
        if state == State::Locked {
            self.last_locked = Some(self.chain.word[j]);
        }
        // Whole phones only, rounded down: offline, even one phone of lead moves the shown word to the
        // next one early (exact-word 93.6% → 78.8% on held-out Ya-Sin), so only real latency is projected.
        let lead = if matches!(state, State::Locked) { (self.speed * self.opts.lead_secs).floor() as usize } else { 0 };
        // The lead stays inside the ayah: past its end the reader may be silent.
        let ch = &self.chain;
        let v = ch.verse[ch.word[j] as usize] as usize;
        let verse_end = ch.verse_first_word.get(v + 1).map_or(ch.len(), |&w| ch.word_start[w as usize] as usize).saturating_sub(1);
        let jd = (j + lead).min(verse_end.max(j)).min(self.alpha.len() - 1);
        let mut word = self.chain.word[jd];
        // Word-level decision: the word holding the most probability near the best position, not
        // the word of the single best position (split mass at a boundary made that a coin flip).
        if lead == 0 && std::env::var("QV_POSITION_ARGMAX").is_err() {
            let (a, b) = (j.saturating_sub(24), (j + 25).min(self.alpha.len()));
            let mut best_w = (word, 0f32);
            let mut k = a;
            while k < b {
                let w = self.chain.word[k];
                let mut m = 0f32;
                while k < b && self.chain.word[k] == w {
                    m += self.alpha[k];
                    k += 1;
                }
                if m > best_w.1 {
                    best_w = (w, m);
                }
            }
            word = best_w.0;
        }

        // Anticipation: a reader who pauses on an ayah's last word and speaks again is almost
        // always starting the next ayah; show it from the onset (display only, the filter decides).
        let wj = self.chain.word[j];
        let last_of_ayah = self.chain.verse.get(wj as usize + 1).is_none_or(|&v| v != self.chain.verse[wj as usize]);
        if state == State::Paused {
            self.paused_end = last_of_ayah.then_some(wj);
            self.anticipate = None;
        } else if voiced && self.speechy && self.exp.anticipate_strict {
            // Fires only if the filter is still on the word the reader paused on; a stale flag
            // would otherwise show the next ayah early at the following ayah's last word.
            if let Some(pw) = self.paused_end.take() {
                let basmala = self.chain.loc[wj as usize].0 == 1 && self.chain.loc[wj as usize].1 == 1;
                if pw == wj && !basmala && state == State::Locked && (wj as usize + 1) < self.chain.words() {
                    self.anticipate = Some((wj + 1, 150));
                }
            }
        } else if voiced && self.speechy && self.paused_end.is_some() && state == State::Locked && last_of_ayah {
            self.paused_end = None;
            if (wj as usize + 1) < self.chain.words() {
                self.anticipate = Some((wj + 1, 50));
            }
        }
        if let Some((w_next, left)) = self.anticipate {
            if wj >= w_next || left == 0 || state != State::Locked {
                self.anticipate = None;
            } else if wj + 1 == w_next {
                word = w_next;
                self.anticipate = Some((w_next, left - 1));
            } else {
                self.anticipate = None;
            }
        }

        if let Some(prev) = self.shown {
            let backwards = word < prev.word && prev.state != State::Searching;
            if backwards {
                // QV_X_BACK=<frames>: the count goes on while the reader moves through the restarted
                // phrase (the target within two words of where it landed), and needs fewer frames.
                let back = self.exp.back_frames;
                let held = match self.pending_back {
                    Some((w, n)) if w == word || (back > 0 && (w..=w + 2).contains(&word)) => n + 1,
                    _ => 1,
                };
                let anchor = if back > 0 { self.pending_back.map_or(word, |(w, _)| if (w..=w + 2).contains(&word) { w } else { word }) } else { word };
                self.pending_back = Some((anchor, held));
                if held < if back > 0 { back } else { 10 } || c < 0.6 {
                    word = prev.word;
                    if state == State::Locked {
                        state = State::Tentative;
                    }
                }
            } else {
                self.pending_back = None;
            }
        }
        let letter = if self.chain.word[jd] == word { self.chain.letter[jd] } else { self.shown.map_or(0, |s| s.letter) };
        // A jump from the end of a shared run to the word after its twin is a slide into the
        // look-alike ayah (a common memorisation mistake). It is reported once the pointer has
        // stayed Locked in the twin for a second and moved past its first word (brief wrong jumps
        // and drifting after the reader stops are not slides), then shown for ~3 s.
        if let Some(prev) = self.shown {
            if !(prev.word..=prev.word + 3).contains(&word) {
                let ch = &self.chain;
                // Established in A: the last unique word shown is in A or the two ayahs before it
                // (the display may already have run a word or two past the shared run).
                let context = |f: u32| {
                    self.last_unique.is_some_and(|u| {
                        let (vu, vf) = (ch.verse[u as usize], ch.verse[f as usize]);
                        u <= f + 2 && ch.loc[u as usize].0 == ch.loc[f as usize].0 && vu <= vf + 1 && vf.saturating_sub(vu) <= 2
                    })
                };
                let near = |f: &&u32| f.abs_diff(prev.word) <= 4 && context(**f);
                // The display lags, so it may land a few words into the twin's continuation.
                let same_ayah = |t: u32| ch.verse[t as usize] == ch.verse[word as usize];
                let hit = (word.saturating_sub(8)..=word).find_map(|t| self.slide_from.get(&t).filter(|_| same_ayah(t))?.iter().find(near).map(|&f| (f, t)));
                if let Some((f, t)) = hit {
                    self.slide_pending = Some((f, t, self.frame));
                }
            }
        }
        if let Some((f, t, since)) = self.slide_pending {
            let in_twin = self.chain.verse[word as usize] == self.chain.verse[t as usize] && word >= t;
            if !in_twin || !matches!(state, State::Locked | State::Tentative) {
                self.slide_pending = None;
            } else if state == State::Locked && word > t && self.frame - since >= 25 {
                self.slid = Some((f, t, self.frame));
                self.slide_pending = None;
            }
        }
        if state == State::Locked && !self.shared[word as usize] {
            self.last_unique = Some(word);
        }
        let slid = self.slid.filter(|s| self.frame - s.2 < 75).map(|s| (s.0, s.1));
        let ptr = Pointer { alts, n_alts, word, loc: self.chain.loc[word as usize], letter, state, confidence: c, speed: self.speed, slid };
        let changed = self.shown.is_none_or(|s| s.word != ptr.word || s.state != ptr.state || s.letter != ptr.letter);
        self.shown = Some(ptr);
        changed.then_some(ptr)
    }

    /// Debug: probability mass on chain positions `from..to`, and the best position.
    pub fn mass(&self, from: usize, to: usize) -> (f32, usize) {
        (self.alpha[from..to].iter().sum(), self.best())
    }

    /// Puts all probability on the start of word `w` (a known starting point).
    pub fn seed(&mut self, w: u32) {
        self.alpha.iter_mut().for_each(|a| *a = 0.0);
        self.alpha[self.chain.word_start[w as usize] as usize] = 1.0;
    }

    /// Debug: evidence quality, speed, frames since speech.
    pub fn debug_state(&self) -> (f32, f32, u32) {
        (self.q, self.speed, self.silent_frames)
    }

    /// Evidence quality and forward-push strength right now (for the checker's agreement gate).
    pub fn quality(&self) -> (f32, f32) {
        (self.q, self.push)
    }

    pub fn debug_fit(&self) -> f32 {
        self.fit
    }

    /// The filter's best word, without display lead or anticipation (for alignment bookkeeping).
    pub fn best_word(&self) -> u32 {
        self.chain.word[self.best()]
    }

    /// Seconds the displayed position is projected ahead (set from measured pipeline latency).
    pub fn set_lead(&mut self, secs: f32) {
        self.opts.lead_secs = secs.clamp(0.0, 1.5);
    }

    pub fn current(&self) -> Option<Pointer> {
        self.shown
    }
}

#[cfg(test)]
mod tests;

/// Tracker variants, toggled by environment variables (twin credit and blank landing are off:
/// both cost ayah-level robustness in the scenario bench).
#[derive(Clone, Copy, Debug)]
struct Experiments {
    /// Sound this far below the reader's speech level (log-mel units) without phones is silence (0 = off).
    speech_drop: f32,
    /// Energy-silent frames that make a breath arming the onset jump (0 = the old onset).
    onset_gap: u64,
    /// Frames a backward move must hold before it is shown, counting through the restarted phrase
    /// (0 = the old rule: 10 frames on one word).
    back_frames: u32,
    /// Frames without a phone peak after which voiced audio away from a long madd counts as no
    /// evidence (drift at the reader's speed); 0 = the old fixed window of `EVIDENCE_FRAMES`.
    drift_gap: u64,
    anticipate_strict: bool,
    free_opt: bool,
    old_basmala: bool,
    twin_credit: f32,
    visible_search: f32,
    slide: f32,
}

impl Experiments {
    fn from_env() -> Self {
        let on = |k: &str| std::env::var(k).is_ok();
        Self {
            // On (20 frames): through 2-3 s of noise, mumbling or a dropout the pointer keeps 50% of
            // the reader's pace instead of 25% and is back within a word in 0.6 s instead of 1.1;
            // amateur bench +1.5, scenario bench better on every count, Abdal word exact 96.41 ->
            // 96.28 (±1 99.28 -> 99.59) (DESIGN §26). QV_X_DRIFT=0 turns it off.
            // On (3.0, ~13 dB): through 4 s of silence after an ayah the tracker no longer drifts 5 words
            // into the next one on a faint hiss; Abdal 96.28 -> 96.09 exact, scenario bench 94.4 -> 93.8,
            // amateur 47.1 -> 45.3 (DESIGN §26). QV_X_SPEECH_DROP=0 turns it off.
            // On (5 frames; Fable's review of Tilawa's relocation, 20 Nov): phrase-level restarts after a
            // breath relocate in 1.1 s median instead of 1.6 (bench-drift), amateur 45.3 -> 45.7 with
            // wrong-locked 33.0 -> 31.8, Abdal and the scenario bench unchanged (DESIGN §26).
            // QV_X_ONSET_GAP=0 restores the old onset.
            // On (5; Fable, 20 Nov): a go-back shows after 5 frames counted through the restarted phrase;
            // bench-drift relocation 1.1 -> 0.9 s, Abdal 96.03 -> 96.06, amateur 45.7 -> 45.4 (wrong-locked
            // 31.8 -> 32.5). QV_X_BACK=0 restores 10 frames on one word.
            back_frames: std::env::var("QV_X_BACK").ok().and_then(|v| v.parse().ok()).unwrap_or(5),
            onset_gap: std::env::var("QV_X_ONSET_GAP").ok().and_then(|v| v.parse().ok()).unwrap_or(5),
            speech_drop: std::env::var("QV_X_SPEECH_DROP").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0),
            drift_gap: std::env::var("QV_X_DRIFT").ok().and_then(|v| v.parse().ok()).unwrap_or(20),
            // On by default (dev word exact 92.5 -> 95.1%, scenario bench neutral; DESIGN §20).
            anticipate_strict: !on("QV_X_OLD_ANTICIPATE"),
            free_opt: !on("QV_X_OLD_OPT"),
            old_basmala: on("QV_X_OLD_BASMALA"),
            twin_credit: std::env::var("QV_X_TWIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            // On (0.8): with the right page open, scenario-bench relocation median 5.1 -> 1.5 s; with a
            // wrong page, unchanged; Abdal word level unchanged (DESIGN §21.3). QV_X_VIS=0 turns it off.
            visible_search: std::env::var("QV_X_VIS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.8),
            // On (0.3): stitched slides followed 73 -> 80% (median 2.6 -> 1.5 s), flagged 40 -> 60%;
            // bench, amateur and Abdal unchanged (DESIGN §21.6). QV_X_SLIDE=0 turns the flow off.
            slide: std::env::var("QV_X_SLIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3),
        }
    }
}

/// Units the model commonly confuses with each other (vowel length, emphasis, close places).
fn twin_table() -> Vec<[u8; 2]> {
    use qv_text::units::{id, NUM_CLASSES};
    let mut t = vec![[0u8; 2]; NUM_CLASSES];
    let pairs = [("a", "A"), ("i", "I"), ("u", "U"), ("s", "S"), ("t", "T"), ("d", "D"), ("dh", "Z"), ("d", "dh"), ("z", "dh"), ("z", "s"), ("q", "k")];
    let mut add = |x: u8, y: u8| {
        let slot = &mut t[x as usize];
        if slot[0] == 0 { slot[0] = y } else if slot[1] == 0 { slot[1] = y }
    };
    for (x, y) in pairs {
        add(id(x), id(y));
        add(id(y), id(x));
    }
    t
}

/// Chain position of 1:2's first unit, and of each other surah's first unit (surah 9 has no basmala).
fn basmala_exits(ch: &Chain) -> (usize, Vec<usize>) {
    let mut fat2 = 0;
    let mut starts = Vec::new();
    for w in 0..ch.words() {
        let (s, a, wd) = ch.loc[w];
        if (s, a, wd) == (1, 2, 1) {
            fat2 = ch.word_start[w] as usize;
        } else if a == 1 && wd == 1 && s > 1 && s != 9 {
            starts.push(ch.word_start[w] as usize);
        }
    }
    (fat2, starts)
}
