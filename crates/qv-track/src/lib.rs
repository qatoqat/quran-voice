pub mod align;
pub mod calib;
mod chain;
pub mod check;
pub mod filter;
pub mod hyp;
#[cfg(feature = "oracle")]
pub mod oracle;
pub mod plan;
pub mod player;
pub mod presence;
mod step;
pub mod timing;
mod vad;

pub use chain::{BASMALA, CLOSING, CLOSING_LONG, Chain, ISTIADHA, TAHLIL, TAHMID, TAKBIR};
use vad::Vad;

pub const FRAME_SECS: f32 = 0.04;
/// Window over which "speech without phones" is judged. A peaky CTC model emits one spike at the
/// start of a long vowel and blanks after it, so this must exceed the longest madd (6 counts of a
/// slow reciter is over 1.5 s), or held madds are mistaken for missing evidence.
const EVIDENCE_FRAMES: usize = 60;
const QFIT_FLOOR: f32 = 0.4;
/// Share of the flow leaving the end of a surah from al-Layl on that goes into the takbir forms.
const TAKBIR_SPLIT: f32 = 0.25;
const C: usize = qv_text::units::NUM_CLASSES;
/// Positions per entry of `block_max`: whole blocks without a value above a threshold are passed over
/// (the slide flows, the equivalence scan).
const BLOCK: usize = 1024;
/// Confident frames (Locked, Paused, Drifting) off the reader's page since it was last shown Locked, after which
/// they recite from memory elsewhere or have read on past it: 3 s.
const OFF_PAGE: u32 = 75;
/// Frames of searching after which a place found is young again (QV_X_YOUNG): 2 s. A dip into Searching in the
/// middle of a recitation is not a new find.
const YOUNG_SEARCH: u32 = 50;
/// Frames `Tracker::hearing` looks back over (1 s), as bits.
const HEARD_MASK: u32 = (1 << 25) - 1;
/// Frames of searching after which the reader's tempo starts over (10 s): perhaps another reader.
const TEMPO_RESET: u32 = 250;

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
    /// The page as a search sees it (DESIGN §32): the visible words and the `page_tail` after them (a reader
    /// reads on before turning the page); whether the reader opened it (not the pointer's own navigation or
    /// scrolling) and it is still trusted (not once they recite from memory elsewhere); the page trust was
    /// last given for (one mostly inside it is the same page scrolled); confident frames shown off it; voiced
    /// frames since it was last shown Locked; a refocus waiting for the reader to leave the place shown.
    page: Option<std::ops::Range<u32>>,
    by_reader: bool,
    trusted: bool,
    trusted_page: Option<std::ops::Range<u32>>,
    off_page: u32,
    untaken: u32,
    refocus_due: bool,
    /// The last place the filter was sure of (any state but Searching) is a formula (surah 0), or on the page.
    on_formula: bool,
    on_page: bool,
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
    /// Display forecasts (the mass-word pick, anticipation); off: the place shown is the best position's word.
    forecast: bool,
    /// Ayah-final word the reader paused on (anticipation fires only from there).
    paused_end: Option<u32>,
    /// The same word, kept for the onset jump (`Tracker::jumps`) until it fires: the display lets `paused_end`
    /// go on the first voiced frame, mostly a breath before the onset's first phone.
    end_pause: Option<u32>,
    /// QV_X_END_WAIT: no phone heard since the pause on `paused_end`; this frame is still that pause (the top on that
    /// word, no phone yet: a breath, the room); the energy VAD heard voice this frame.
    unheard: bool,
    held: bool,
    vad_now: bool,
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
    /// The quiet guard judged this frame, and its strongest phone (above 0.3, with the guard or QV_X_END_WAIT), which
    /// alone may show the next ayah after a pause then.
    quiet_now: bool,
    phone: Option<u8>,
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
    /// The filter's state last frame and the one before (what the filter reads: the display may show a
    /// young lock as Tentative).
    state: Option<State>,
    state_before: Option<State>,
    /// QV_X_YOUNG: a place has been shown Locked (the filter's own lock, hidden while young, is not a find);
    /// frames the filter has been Searching in a row; while a place found is young, the top's clean forward steps
    /// inside one ayah and the furthest position it has reached.
    found: bool,
    searching: u32,
    young: Option<(u32, usize)>,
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
    /// First units of the formulas outside the mushaf (surah 0): nothing flows into them from the
    /// verse before them in the chain. Of them, ṣadaqa-llāhu-l-ʿaẓīm (both forms): where a jump
    /// from an ayah's end may land.
    extras: Vec<usize>,
    closings: Vec<usize>,
    /// Per surah (1-based), its first word.
    surah_first: Vec<u32>,
    /// The takbir forms (first and last units), and the last unit of each surah after which readers
    /// may say it (al-Layl to an-Nas) with the first unit of what follows it in the chain.
    takbirs: Vec<(usize, usize)>,
    takbir_after: Vec<(usize, usize)>,
    /// Al-Fatiha's basmala (1:1) is on screen: the basmala is reported as 1:1 there, else as 0:2.
    fatiha_shown: bool,
    /// The last Locked word of an ayah in the mushaf, other than the basmala.
    last_read: Option<u32>,
    /// Per chain position, what the forward step reads instead of the chain: its (unit, second unit) class in
    /// `classes` (low six bits), which alone sets its emission, and how many optional units directly precede
    /// it, up to three (top two bits), which prices the skips into it.
    cls: Vec<u8>,
    classes: Vec<(u8, u8)>,
    /// Where words start, for the global jump landing.
    starts: step::WordStarts,
    /// Per block of `BLOCK` positions, the first slide leaving it (`slides` are sorted by where they leave).
    slide_at: Vec<u32>,
    /// Per surah (0: the formulas), the word after its last.
    surah_end: Vec<u32>,
    /// The first word of every first ayah (each surah's, and the isti'adha's): where a jump from 1:1 lands.
    openings: Vec<u32>,
    /// Position of the largest alpha (the last of equal ones) and, per `BLOCK` positions, the largest alpha
    /// as bits (non-negative floats order as their bits do): kept by every write to alpha, so nothing rescans
    /// it each frame.
    top: usize,
    block_max: Vec<u32>,
    isa: step::Isa,
    /// The last frame's flow weights (`weights`).
    weights: filter::Weights,
    /// Blank offset, fixed or measured as the reader goes (QV_X_BLANK, QV_X_CAL; off by default).
    cal: Option<calib::Calib>,
    /// QV_X_QUIET (DESIGN §33): the voice-band level's call; the no-evidence drift, which a pause disarms and a
    /// phone re-arms; loud frames in a row (QV_X_QUIET_ARM=2 also re-arms after 15); frames in a row with neither
    /// phones nor the voice.
    presence: presence::Presence,
    drift_armed: bool,
    loud_run: u32,
    quiet_frames: u32,
    /// Frames of the last second with a phone peak above 0.3 on the row as it came, as bits (`hearing`).
    heard: u32,
    /// QV_X_TEMPO: the reader's beat and hold lengths; the last clean changes of the top (position, frame, VAD-silent
    /// frames so far) they are learned from; the top last frame; VAD-silent frames so far.
    tempo: Option<timing::Tempo>,
    tops: Vec<(usize, u64, u64)>,
    tempo_top: usize,
    vad_quiet: u64,
    /// QV_X_PLAN (DESIGN §34): the plan's bookkeeping; whether the place shown can carry a plan (the word shown at lead
    /// 0 is the top's, nothing anticipated or held back). The priors stand in for the reader's tempo while it is not
    /// learned (the plan and QV_X_LEAD_HOLD read it).
    planner: Option<plan::Planner>,
    plan_ok: bool,
    priors: timing::Tempo,
    /// The top, and the frames pushed when it got there (QV_X_LEAD_HOLD).
    top_at: (usize, u64),
    /// M1's prompted decisions (QV_X_HYP_LAND/VETO/LOST/ESCAPE; None: all off).
    pd: Option<Box<hyp::pd::Engine>>,
    #[cfg(feature = "oracle")]
    hooks: oracle::Hooks,
}

/// Whether a reader who paused at the end of `w`'s ayah goes on with the chain word after it: never into or out of a
/// formula outside the mushaf (surah 0), whose neighbours in the chain are unrelated (after the isti'adha comes
/// ṣadaqa-llāhu-l-ʿaẓīm, after an-Nas the isti'adha).
fn leads_on(ch: &Chain, w: u32) -> bool {
    let w = w as usize;
    w + 1 < ch.words() && ch.loc[w].0 != 0 && ch.loc[w + 1].0 != 0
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
        // A formula never slides into an ayah's continuation (the basmala, chained as 1:1, into 27:31 after it in 27:30).
        let edges: Vec<(u32, u32)> = edges.into_iter().filter(|&(f, _)| !matches!(chain.loc[f as usize], (0, ..) | (1, 1, _))).collect();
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
        let slides: Vec<(u32, u32, f32)> = edges.iter().map(|&(f, t)| (last_required(f), chain.word_start[t as usize], 1.0 / out_degree[&f])).collect();
        let mut slide_from: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        for &(f, t) in &edges {
            slide_from.entry(t).or_default().push(f);
        }
        let after_basmala = basmala_exits(&chain);
        let extras: Vec<usize> = (ISTIADHA..=TAHMID).filter_map(|a| chain.extra(a)).map(|e| e.0).collect();
        let takbirs: Vec<(usize, usize)> = [TAKBIR, TAHLIL, TAHMID].iter().filter_map(|&a| chain.extra(a)).collect();
        let closings: Vec<usize> = [CLOSING, CLOSING_LONG].iter().filter_map(|&a| chain.extra(a)).map(|e| e.0).collect();
        let mut surah_first = vec![0u32; 115];
        for (w, &(s, a, p)) in chain.loc.iter().enumerate().rev() {
            if s > 0 && (a, p) == (1, 1) {
                surah_first[s as usize] = w as u32;
            }
        }
        let first_extra = extras.first().copied().unwrap_or(chain.len());
        let takbir_after: Vec<(usize, usize)> = if takbirs.is_empty() {
            Vec::new()
        } else {
            (92..=114usize).map(|s| if s < 114 { chain.word_start[surah_first[s + 1] as usize] as usize } else { first_extra }).map(|next| (next - 1, next)).collect()
        };
        let mut classes: Vec<(u8, u8)> = Vec::new();
        let mut class_of = vec![u8::MAX; 1 << 16];
        let cls = (0..n).map(|j| {
            let key = (chain.unit[j] as usize) << 8 | chain.alt[j] as usize;
            if class_of[key] == u8::MAX {
                assert!(classes.len() < 64, "more than 64 (unit, second unit) pairs");
                class_of[key] = classes.len() as u8;
                classes.push((chain.unit[j], chain.alt[j]));
            }
            let run = (1..=3).take_while(|&k| j >= k && chain.opt[j - k]).count() as u8;
            class_of[key] | run << 6
        }).collect();
        let starts = step::WordStarts::new(&chain.word_start, n);
        assert!(slides.windows(2).all(|w| w[0].0 <= w[1].0), "slides are sorted by where they leave");
        let slide_at = (0..=n.div_ceil(BLOCK)).map(|b| slides.partition_point(|s| (s.0 as usize) < b * BLOCK) as u32).collect();
        let mut surah_end = vec![chain.words() as u32; 115];
        let mut seen = [false; 115];
        for w in 0..chain.words() {
            let s = chain.loc[w].0 as usize;
            if w == 0 || chain.loc[w - 1].0 as usize != s {
                assert!(!std::mem::replace(&mut seen[s], true), "surah {s} is not one run of words");
                if w > 0 {
                    surah_end[chain.loc[w - 1].0 as usize] = w as u32;
                }
            }
        }
        let openings = (0..chain.words() as u32).filter(|&w| matches!(chain.loc[w as usize], (_, 1, 1))).collect();
        let exp = Experiments::from_env();
        let mut t = Self {
            chain,
            ctx,
            last_locked: None,
            opts,
            alpha,
            next: vec![0f32; n],
            global,
            visible: None,
            page: None,
            by_reader: false,
            trusted: false,
            trusted_page: None,
            off_page: 0,
            untaken: 0,
            refocus_due: false,
            on_formula: false,
            on_page: false,
            vad: Vad::default(),
            q: 1.0,
            fit: 1.0,
            push: 0.0,
            push_frames: 0,
            last_best: 0,
            anticipate: None,
            forecast: true,
            paused_end: None,
            end_pause: None,
            unheard: false,
            held: false,
            vad_now: false,
            after_basmala,
            exp,
            twins: twin_table(),
            peak_recent: [0.0; EVIDENCE_FRAMES],
            last_peak: 0,
            speech_level: None,
            speechy: true,
            quiet_now: false,
            phone: None,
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
            state: None,
            state_before: None,
            found: false,
            searching: 0,
            young: None,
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
            extras,
            closings,
            surah_first,
            takbirs,
            takbir_after,
            fatiha_shown: false,
            last_read: None,
            cls,
            classes,
            starts,
            slide_at,
            surah_end,
            openings,
            top: 0,
            block_max: vec![0; n.div_ceil(BLOCK)],
            isa: step::Isa::detect(),
            weights: filter::Weights::default(),
            cal: exp.cal.map(calib::Calib::new),
            presence: presence::Presence::new(exp.quiet_thr, exp.quiet_carry, exp.quiet_mod),
            drift_armed: true,
            loud_run: 0,
            quiet_frames: 0,
            heard: 0,
            tempo: exp.tempo.then(|| timing::Tempo::new(exp.hold_min, exp.tempo_trace)),
            tops: Vec::new(),
            tempo_top: 0,
            vad_quiet: 0,
            planner: exp.plan.then(plan::Planner::default),
            plan_ok: false,
            priors: timing::Tempo::new(exp.hold_min, 0),
            top_at: (0, 0),
            pd: exp.pd.on().then(|| Box::new(hyp::pd::Engine::new(exp.pd))),
            #[cfg(feature = "oracle")]
            hooks: oracle::Hooks::default(),
        };
        t.rescan();
        t
    }

    pub fn chain(&self) -> &Chain {
        &self.chain
    }

    /// Words visible on the page (from the content script), used as a relocation prior: a page of unknown
    /// origin, or one the pointer's own navigation opened.
    pub fn set_visible(&mut self, words: std::ops::Range<u32>) {
        self.set_page(words, false);
    }

    /// Words visible on the page, a relocation prior. A page the reader turned to (`by_reader`: after a page the
    /// pointer opened, or mostly outside the one last trusted, not that page scrolled a little) is trusted again
    /// and is where a search starts (QV_X_PAGE_PRIOR): its mass is refocused onto the page now while searching,
    /// else once the reader has left the place shown, if that is off it. A page the pointer opened never is
    /// (after a wrong lock it would be the wrong page), and the same words sent again change nothing (quran-eg
    /// sends them on change, the benches every second).
    pub fn set_page(&mut self, words: std::ops::Range<u32>, by_reader: bool) {
        let ch = &self.chain;
        self.page_starts = words.clone().filter(|&w| ch.verse_first_word[ch.verse[w as usize] as usize] == w).map(|w| ch.word_start[w as usize] as usize).collect();
        self.fatiha_shown = words.clone().any(|w| ch.loc.get(w as usize).is_some_and(|l| (l.0, l.1) == (1, 1)));
        let fresh = self.visible.as_ref() != Some(&words) || !self.by_reader;
        // A reader reads on past the page's last word before turning it (not past an-Nas into the formulas).
        let end = (words.end + self.exp.page_tail).min(self.surah_end[114]).max(words.end);
        self.page = Some(words.start..end);
        self.visible = Some(words.clone());
        let was_by_reader = std::mem::replace(&mut self.by_reader, by_reader);
        if !by_reader {
            self.refocus_due = false;
            return;
        }
        let kept = self.trusted_page.as_ref().map_or(0, |t| words.end.min(t.end).saturating_sub(words.start.max(t.start)));
        if !fresh || (was_by_reader && 2 * kept >= words.len() as u32) {
            return;
        }
        self.trusted = true;
        self.trusted_page = Some(words);
        self.off_page = 0;
        self.untaken = 0;
        self.refocus_due = false;
        if self.exp.page_prior > 0.0 {
            if matches!(self.state, None | Some(State::Searching)) {
                self.refocus();
            } else {
                self.refocus_due = self.shown.zip(self.page.as_ref()).is_some_and(|(p, r)| !r.contains(&p.word));
            }
        }
    }

    /// Page-first prior: `page_prior` of the mass not on the opening formulas (the isti'adha, and the basmala
    /// where al-Fatiha's is not on the page) goes to the page, the rest elsewhere, each group keeping its own
    /// shape; the formulas keep at least `page_formula` before the first lock and after 10 s of silence (readers
    /// start with them). A group with no mass starts on its word starts by their prior. Whatever place is on top
    /// then is young (QV_X_YOUNG): mass put on a page word shows nothing until the reader's phones carry it on.
    fn refocus(&mut self) {
        if self.rescale(true) && self.exp.young > 0 {
            self.young = Some((0, self.top));
        }
    }

    /// `focus`: the page-first prior as `refocus` says; else its undoing, once the page has not taken: the page's
    /// odds against elsewhere lose the `page_prior / (1 - page_prior)` a refocus gave them, so that what the
    /// reader said elsewhere meanwhile counts as it would have without the page. Whether any mass moved.
    fn rescale(&mut self, focus: bool) -> bool {
        let Some(page) = self.page.clone() else { return false };
        let ch = &self.chain;
        let span = |w: std::ops::Range<u32>| ch.word_start[w.start as usize] as usize..ch.word_start.get(w.end as usize).map_or(ch.len(), |&x| x as usize);
        let bw = ch.word[self.basmala_start];
        let basmala = bw..ch.verse_first_word.get(ch.verse[bw as usize] as usize + 1).copied().unwrap_or(bw + 1);
        // The formulas' words, with their shares of a group that has no mass yet.
        let ist = self.ist.map(|(a, b)| (ch.word[a]..ch.word[b] + 1, 1.0));
        let formulas: Vec<(std::ops::Range<u32>, f64)> = match (ist, page.contains(&bw)) {
            (Some((i, _)), false) => vec![(i, 2.0 / 3.0), (basmala, 1.0 / 3.0)],
            (Some(i), true) => vec![i],
            (None, false) => vec![(basmala, 1.0)],
            (None, true) => vec![],
        };
        let f_pos: Vec<std::ops::Range<usize>> = formulas.iter().map(|(w, _)| span(w.clone())).collect();
        let p_pos = span(page.clone());
        let group = |j: usize| if f_pos.iter().any(|r| r.contains(&j)) { 0 } else if p_pos.contains(&j) { 1 } else { 2 };
        let mut m = [0f64; 3];
        for (j, &a) in self.alpha.iter().enumerate() {
            m[group(j)] += f64::from(a);
        }
        let total: f64 = m.iter().sum();
        if total.is_nan() || total <= 0.0 {
            return false;
        }
        let prior = f64::from(self.exp.page_prior);
        let f = m[0] / total;
        let want = if focus {
            if m[1] + m[2] > 0.0 && m[1] / (m[1] + m[2]) >= prior {
                return false;
            }
            let f = if self.last_locked.is_none() || self.silent_frames >= 250 { f.max(f64::from(self.exp.page_formula)) } else { f };
            [f, prior * (1.0 - f), (1.0 - prior) * (1.0 - f)]
        } else {
            if m[1] == 0.0 || m[2] == 0.0 {
                return false;
            }
            let p = m[1] * (1.0 - prior) / prior;
            let s = p / (p + m[2]);
            [f, s * (1.0 - f), (1.0 - s) * (1.0 - f)]
        };
        let scale: [f32; 3] = std::array::from_fn(|g| if m[g] > 0.0 { (want[g] / m[g]) as f32 } else { 0.0 });
        for (j, a) in self.alpha.iter_mut().enumerate() {
            *a *= scale[group(j)];
        }
        let in_f = |w: u32| formulas.iter().any(|(r, _)| r.contains(&w));
        let mut seed = |words: &mut dyn Iterator<Item = u32>, mass: f64| {
            let words: Vec<u32> = words.collect();
            let tot: f64 = words.iter().map(|&w| f64::from(ch.entry[w as usize])).sum();
            if tot > 0.0 {
                for w in words {
                    self.alpha[ch.word_start[w as usize] as usize] += (mass * f64::from(ch.entry[w as usize]) / tot) as f32;
                }
            }
        };
        if m[0] == 0.0 && want[0] > 0.0 {
            for (w, share) in &formulas {
                seed(&mut w.clone(), want[0] * share);
            }
        }
        if m[1] == 0.0 && want[1] > 0.0 {
            seed(&mut page.clone().filter(|&w| !in_f(w)), want[1]);
        }
        if m[2] == 0.0 && want[2] > 0.0 {
            seed(&mut (0..ch.words() as u32).filter(|&w| !in_f(w) && !page.contains(&w)), want[2]);
        }
        self.rescan();
        true
    }

    /// Recomputes `top` and `block_max` after alpha changed other than by `push`'s normalisation.
    fn rescan(&mut self) {
        for (hi, a) in self.block_max.iter_mut().zip(self.alpha.chunks(BLOCK)) {
            *hi = a.iter().fold(0, |m, v| m.max(v.to_bits()));
        }
        self.top = self.alpha.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    }

    /// Landing distribution for jumps, relative to the best word `m`, as sparse (position, mass).
    fn jumps(&self, m: u32, mass: f32, searching: bool, onset: bool, out: &mut Vec<(usize, f32)>) {
        out.clear();
        let ch = &self.chain;
        // While searching, `visible_search` of the mass goes to the page the reader has open; at an onset off
        // the page the reader opened (they turned to it), `page_onset` of it (QV_X_PAGE_ONSET).
        let turned = onset && self.exp.page_onset > 0.0 && self.by_reader && self.trusted && self.page.as_ref().is_some_and(|p| !p.contains(&m));
        let page = if searching && self.visible.is_some() {
            self.exp.visible_search
        } else if turned && !searching {
            self.exp.page_onset
        } else {
            0.0
        };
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
        // A formula (surah 0) counts its ayah code back into 114, so its range ends where it starts.
        let surah_end = if ch.loc[surah_first as usize].0 != s { surah_first } else { self.surah_end[s as usize] };
        share(surah_first..surah_end, &|wi| ch.entry[wi as usize], 0.05 * k, out);
        if (s, ch.loc[m as usize].1) == (1, 1) {
            // Every first ayah's opening word alike (`share` over all words weighed 1 there and 0 elsewhere).
            let tot = self.openings.len() as f32;
            if tot > 0.0 {
                for &wi in &self.openings {
                    out.push((ch.word_start[wi as usize] as usize, mass * (0.3 * k) / tot));
                }
            }
        }
        // A reader who paused at an ayah's end may finish with ṣadaqa-llāhu-l-ʿaẓīm, and at a surah's end
        // go on with the basmala (only after a pause there: offered at every onset they cost the next
        // ayah's start some confidence).
        let next_verse = ch.verse_first_word.get(v + 1).copied();
        if !searching && s > 0 && self.end_pause == Some(m) && next_verse.is_none_or(|w| w == m + 1) {
            for &c in &self.closings {
                out.push((c, mass * 0.03 * k));
            }
            if next_verse.is_none_or(|w| ch.loc[w as usize].0 != s) {
                out.push((self.basmala_start, mass * 0.1 * k));
                if s >= 92 {
                    for &(f, _) in &self.takbirs {
                        out.push((f, mass * 0.05 * k));
                    }
                }
            }
        }
    }

    /// The page a slide stays on: a reader who reads the ayah from it sees where it goes on. Its tail included, while
    /// it is trusted, or one the pointer opened (it shows the place read); None with no page known.
    fn slide_page(&self) -> Option<std::ops::Range<u32>> {
        self.page.clone().filter(|_| self.trusted || !self.by_reader)
    }

    /// Where the basmala leads (the chain follows it as 1:1): al-Fatiha's 1:2 takes the first share of
    /// the flow leaving it, the ayah starts on screen and the surah after one just finished the second
    /// (spread over them), and every surah's start the rest. After a surah's last ayah, with al-Fatiha off
    /// screen, the next surah's start takes most of it alone (the fourth: where, and its share).
    fn basmala_targets(&self) -> (f32, f32, Vec<usize>, Option<(usize, f32)>) {
        let ch = &self.chain;
        let fatiha = |p: usize| ch.loc[ch.word[p] as usize].0 == 1;
        let mut pref: Vec<usize> = self.page_starts.iter().copied().filter(|&p| !fatiha(p)).collect();
        let fatiha_shown = self.fatiha_shown || self.page_starts.iter().any(|&p| fatiha(p));
        // A reader who finished a surah and says the basmala most likely goes on with the next one (a share
        // of a page's ayah starts was less than 1:2's, which opens like many of them). Not before at-Tawbah,
        // which has none, nor after al-Fatiha recited off screen: the page is read next, as in prayer.
        let mut next = None;
        if let Some(l) = self.last_read {
            let (s, _, _) = ch.loc[l as usize];
            let v = ch.verse[l as usize] as usize;
            let surah_end = ch.verse_first_word.get(v + 1).is_none_or(|&w| ch.loc[w as usize].0 != s);
            if surah_end && (1..114).contains(&s) {
                let start = ch.word_start[self.surah_first[s as usize + 1] as usize] as usize;
                if s > 1 && s + 1 != 9 && !fatiha_shown {
                    next = Some((start, 0.6));
                } else {
                    pref.push(start);
                }
            }
        }
        pref.sort_unstable();
        pref.dedup();
        match (fatiha_shown, pref.is_empty()) {
            _ if next.is_some() => (0.05, if pref.is_empty() { 0.0 } else { 0.2 }, pref, next),
            (_, true) => (0.5, 0.0, pref, None),
            (true, false) => (0.5, 0.3, pref, None),
            (false, false) => (0.1, 0.6, pref, None),
        }
    }

    /// Feeds one 40 ms frame of log-posteriors and its log-mel energy.
    pub fn push(&mut self, logp: &[f32], energy: f32) -> Option<Pointer> {
        self.push_frame(logp, energy, f32::NAN)
    }

    /// `push` with the frame's voice-band level (`qv_audio::level::voice` over its rows; NaN: not known, as `push`).
    pub fn push_frame(&mut self, logp: &[f32], energy: f32, voice: f32) -> Option<Pointer> {
        #[cfg(feature = "oracle")]
        self.hooks.begin();
        self.pd_begin(logp);
        // A page the reader turned to while the pointer was elsewhere pulls the search once they have left the
        // place shown (1 s of silence there, not on a formula: they may go on into the page), and is no longer
        // waited for once they are shown on it. Each fall into Searching from a place off the page, or from a
        // formula, pulls the search back to it. After `page_voice` voiced frames without it shown Locked (the
        // formulas not counted), the reader is elsewhere: the pull is undone and stops.
        if self.exp.page_prior > 0.0 && self.by_reader && self.trusted {
            let shown = self.shown.zip(self.page.as_ref()).map(|(p, r)| (p.loc.0 == 0, r.contains(&p.word)));
            self.refocus_due &= shown.is_none_or(|(_, on)| !on);
            let fell = self.state == Some(State::Searching) && self.state_before.is_some_and(|s| s != State::Searching);
            if self.untaken >= self.exp.page_voice {
                self.trusted = false;
                self.refocus_due = false;
                self.rescale(false);
            } else if self.refocus_due && self.silent_frames >= 25 && shown.is_some_and(|(formula, _)| !formula) {
                self.refocus_due = false;
                self.refocus();
            } else if fell && (self.on_formula || !self.on_page) {
                self.refocus();
            }
        }
        // The energy VAD reads the energy alone (first: the blank offset's gate needs it).
        let vad_voiced = self.vad.push(energy);
        // QV_X_QUIET: whether the voice is sounding, by the voice-band level (`presence`).
        let quiet = self.exp.quiet && voice.is_finite();
        let loud = quiet && self.presence.push(voice);
        // Phones heard on the row as it came, before any blank offset: what the live level match asks (`hearing`).
        let heard = logp[1..C].iter().copied().fold(f32::NEG_INFINITY, f32::max) > 0.3f32.ln();
        self.heard = (self.heard << 1 | u32::from(heard)) & HEARD_MASK;
        // Blank offset (QV_X_BLANK, QV_X_CAL): measured on the raw row, then read by every later use of
        // it, or by the emissions alone (QV_X_CAL_EMIT). Its pause gate reads the voice where the quiet guard
        // knows it, else the energy VAD; QV_X_CAL_LOCKED takes candidates only once a place is followed.
        let mut shifted = [0f32; C];
        let (mut raw_lp, mut emit_lp, mut split) = (logp, logp, false);
        if let Some(cal) = self.cal.as_mut() {
            let present = if quiet && !cal.params().gate_vad { loud } else { vad_voiced };
            let intake = !cal.params().locked || !matches!(self.state, None | Some(State::Searching));
            let d = cal.observe(logp, present, intake);
            if d != 0.0 {
                calib::offset(&logp[..C], d, &mut shifted);
                emit_lp = &shifted;
                split = cal.params().emit_only;
                if !split {
                    raw_lp = &shifted;
                }
            }
        }
        let raw: Vec<f32> = raw_lp.iter().take(C).map(|v| v.exp()).collect();
        let p: Vec<f32> = if self.opts.kappa == 1.0 {
            if split { emit_lp.iter().take(C).map(|v| v.exp()).collect() } else { raw.clone() }
        } else {
            let t: Vec<f32> = emit_lp.iter().take(C).map(|v| (v * self.opts.kappa).exp()).collect();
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
        let voiced = vad_voiced || (self.frame >= 8 && phones);
        // QV_X_END_WAIT: after a pause on an ayah's last word, sound with no phone in it (a breath, the room) is still the
        // pause while the filter is on that word: it shows Paused and nothing drifts on it (DESIGN §39).
        if peak > 0.3 {
            self.unheard = false;
        }
        self.held = self.unheard && self.paused_end == Some(self.chain.word[self.top]);
        self.vad_now = vad_voiced;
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
        // log-mel units (0 = off). With the quiet guard the voice band decides instead: on a quiet
        // microphone pauses sit too close to speech in the mean of all bins for any such gate.
        if peak > 0.3 {
            self.speech_level = Some(self.speech_level.map_or(energy, |l| l + (energy - l) * 0.02));
        }
        let drop = self.exp.speech_drop;
        let speechy = if quiet { phones || loud } else { phones || drop <= 0.0 || self.speech_level.is_none_or(|l| energy > l - drop) };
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
        // The quiet guard's arming: a pause disarms the no-evidence drift and a phone re-arms it, so sound
        // without phones after a pause (a room the level match raised, a breath) moves nothing. The pause is the
        // energy VAD's, or the guard's own where the VAD calls a raised room speech: no phones and no voice.
        if quiet {
            self.loud_run = if loud { self.loud_run + 1 } else { 0 };
            self.quiet_frames = if speechy { 0 } else { self.quiet_frames + 1 };
            if self.silent_frames >= 5 || self.quiet_frames >= 5 {
                self.drift_armed = false;
            }
            if peak > 0.3 || (self.exp.quiet_arm >= 2 && self.loud_run >= 15) {
                self.drift_armed = true;
            }
        }
        let may_drift = (!quiet || self.drift_armed) && !self.held;
        let best_now = self.top;
        let evidence = if self.exp.drift_gap == 0 {
            self.peak_recent.iter().any(|&x| x > 0.15)
        } else {
            // A held madd sounds on with no new peak for up to ~2 s (six counts), so near one the
            // long window stays; elsewhere voiced audio with no peak for `drift_gap` frames is speech
            // the model cannot read (noise, mumbling, an unfamiliar voice): the pointer drifts on.
            use qv_text::phonemize::{HOLD_GHUNNAH, MADD_NONE, MADD_TABII};
            let ghunnah_win = self.exp.ghunnah_win;
            let ch = &self.chain;
            let near = best_now..(best_now + 3).min(ch.len());
            // Held sounds short of a long madd: a natural madd, the ghunnah nasal, a doubled m or n (which the chain
            // never holds: a repeated unit is one position), or with QV_X_GHUNNAH_WIN every ghunnah the colours mark.
            let held = |k: usize| {
                let u = qv_text::units::name(ch.unit[k]);
                ch.madd[k] == MADD_TABII
                    || u == "N"
                    || if ghunnah_win { ch.hold[k] == HOLD_GHUNNAH } else { matches!(u, "m" | "n") && k + 1 < ch.len() && ch.unit[k + 1] == ch.unit[k] }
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
        } else if speechy && may_drift {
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
        let state_prev = self.state;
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
        let blind = self.exp.drift_gap > 0 && !evidence && speechy && may_drift && matches!(state_prev, Some(State::Locked | State::Drifting));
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
        let state_was = self.state;
        let searching = state_was == Some(State::Searching) || state_was.is_none();
        let at_onset = !searching && if self.exp.onset_gap > 0 { std::mem::take(&mut self.fire) } else { onset };
        let lt = if searching {
            if voiced { self.opts.jump_search } else { 0.0 }
        } else if at_onset {
            self.opts.jump_onset
        } else if voiced {
            self.opts.jump_speech
        } else {
            0.0
        };
        // Poor fit may also mean the reader moved (a restart): allow more jump mass.
        let lt = lt.max(0.01 * self.push);
        #[cfg(feature = "oracle")]
        let lt = self.hooks.lt(lt);
        let lt = self.pd_lt(lt);
        let pa_full = self.push * a_speed;
        let (w_lo, w_hi) = (best_now.saturating_sub(30), best_now + 90);

        let free_opt = self.exp.free_opt;
        let opt_skip = if free_opt { 1.0 } else { 0.3 };
        let twin_credit = self.exp.twin_credit;
        self.weights = filter::Weights { q, w_stay, adv: a, lt, eps: self.opts.eps_ins, opt_skip, free_opt };
        let ch = &self.chain;
        let basmala_split = !self.exp.old_basmala;
        let fat2 = self.after_basmala.0;
        let (w_fat, w_pref, pref, next_start) = if basmala_split { self.basmala_targets() } else { (1.0, 0.0, Vec::new(), None) };
        let extras = &self.extras;
        let ext0 = extras.first().copied().unwrap_or(usize::MAX);
        let (blank, eps) = (p[0], self.opts.eps_ins);
        let n = ch.len();
        let cls: &[u8] = &self.cls;
        // A position's emission depends on its (unit, second unit) class alone.
        let mut em = [0f32; 64];
        for (e, &(u, al)) in em.iter_mut().zip(&self.classes) {
            let mut m = p[u as usize] + if al > 0 { p[al as usize] } else { 0.0 };
            if twin_credit > 0.0 {
                let tw = self.twins[u as usize];
                let pt = tw.iter().filter(|&&t| t > 0).map(|&t| p[t as usize]).fold(0.0, f32::max);
                m += twin_credit * pt;
            }
            *e = m;
        }
        let emit = |j: usize| em[(cls[j] & 63) as usize];
        let stay_of = |m: f32| blank + m + eps * (1.0 - blank - m).max(0.0);
        let alpha = &self.alpha;
        // One position with every rule spelled out. `step::dense` computes the same numbers in the same order
        // wherever these rules change nothing; the positions where one does are redone with this.
        let exact = |j: usize| {
            let m = emit(j);
            let stay = stay_of(m);
            let prev_stay = if j > 0 { stay_of(emit(j - 1)) } else { 1.0 };
            // Nothing flows into a formula outside the mushaf (the isti'adha after 114:6, ...) from the
            // verse before it in the chain.
            let from = |k: usize| j >= k && (j < ext0 || !extras.iter().any(|&s0| j >= s0 && j - k < s0));
            // After the basmala the reader may start any surah, not only al-Fatiha's next ayah: each move from it
            // into 1:2 keeps w_fat of its flow, the skips over its optional ending and 1:2's hamzat al-wasl too.
            let fat = |k: usize, x: f32| if basmala_split && j >= fat2 && j < fat2 + k { w_fat * x } else { x };
            let adv_in = fat(1, if from(1) { a * alpha[j - 1] } else { 0.0 });
            // Skips: optional units are free-ish; a missed phone (deletion) costs 0.1, two 0.02.
            let s2 = fat(2, if from(2) { (if ch.opt[j - 1] { opt_skip } else { 0.1 }) * a * alpha[j - 2] } else { 0.0 });
            let s3 = fat(3, if from(3) { (if ch.opt[j - 1] && ch.opt[j - 2] { opt_skip } else { 0.02 }) * a * alpha[j - 3] } else { 0.0 });
            // Three optional units in a row (pause-form tail + hamzat-wasl prefix).
            let s4 = fat(4, if free_opt && from(4) && ch.opt[j - 1] && ch.opt[j - 2] && ch.opt[j - 3] { a * alpha[j - 4] } else { 0.0 });
            let s3 = s3 + s4;
            // Likelihood-neutral transport: pushed mass pays the stay emission of where it came from,
            // so only position moves, not the evidence balance between places (DESIGN §14.2).
            // Never across the end of an ayah: a reader stops there, and going on needs evidence.
            let same_verse = |a: usize, b: usize| ch.verse[ch.word[a] as usize] == ch.verse[ch.word[b] as usize];
            let pa = if j >= w_lo && j <= w_hi && j + 1 < n && same_verse(j, j + 1) { pa_full } else { 0.0 };
            let pa_in = if j > w_lo && j <= w_hi + 1 && same_verse(j - 1, j) { pa_full } else { 0.0 };
            let pushed = if pa_in > 0.0 && from(1) { temper(prev_stay) * pa_in * alpha[j - 1] } else { 0.0 };
            (temper(stay) * w_stay * (1.0 - pa) * alpha[j] + temper(m) * (adv_in + s2 + s3) + pushed) * (1.0 - lt)
        };
        if n > 4 {
            let k = step::Step { q, blank, eps, w_stay, adv: a, skip2: [0.1 * a, opt_skip * a], skip3: [0.02 * a, opt_skip * a], skip4: if free_opt { a } else { 0.0 }, keep: 1.0 - lt };
            step::dense(self.isa, &mut self.next[4..], alpha, &cls[4..], &em, &k);
        }
        // Redone: the chain's first units and each formula's first four (fewer moves reach them), 1:2's first four
        // (the basmala's split) and the window of the drift push.
        let irregular = (0..4).chain(extras.iter().flat_map(|&s0| s0..s0 + 4)).filter(|&j| j < n);
        for j in irregular.chain(if basmala_split { fat2..fat2 + 4 } else { 0..0 }).chain(w_lo..(w_hi + 2).min(n)) {
            self.next[j] = exact(j);
        }
        // Only after a pause or while searching: during continuous speech the per-frame jump mass
        // would land on blanks everywhere and flicker the display.
        // What 1:2 does not keep goes to the starts the reader may go on with, each as if it followed the basmala.
        if basmala_split && fat2 >= 4 && self.alpha[fat2 - 4..fat2].iter().any(|&x| x > 0.0) {
            let w_next = next_start.map_or(0.0, |(_, w)| w);
            let w_all = (1.0 - w_fat - w_pref - w_next).max(0.0) / self.after_basmala.1.len().max(1) as f32;
            let w_page = w_pref / pref.len().max(1) as f32;
            let targets = next_start.into_iter().chain(pref.iter().map(|&p| (p, w_page))).chain(self.after_basmala.1.iter().map(|&p| (p, w_all)));
            for (p, w) in targets {
                let x = basmala_moves(ch, &self.alpha, fat2, p, a, opt_skip, free_opt);
                for (i, &x) in x.iter().enumerate() {
                    self.next[p + i] += temper(emit(p + i)) * w * x * (1.0 - lt);
                }
            }
        }
        // The isti'adha leads to the basmala or straight to an ayah on the page being read (with no
        // page known, to any surah's start).
        if let Some((_, ie)) = self.ist {
            let out = a * self.alpha[ie] * (1.0 - lt);
            if out > 1e-9 {
                let b0 = self.basmala_start;
                self.next[b0] += temper(emit(b0)) * 0.35 * out;
                let n_t = if self.page_starts.is_empty() { self.after_basmala.1.len() } else { self.page_starts.len() };
                for i in 0..n_t {
                    let t = if self.page_starts.is_empty() { self.after_basmala.1[i] } else { self.page_starts[i] };
                    self.next[t] += temper(emit(t)) * 0.65 * out / n_t as f32;
                }
            }
        }
        // From the end of a surah from al-Layl on, part of the flow goes into the takbir (said right after
        // the surah, without a pause; after one, the onset jump leads there); the takbir leads to the
        // basmala, or straight to the next surah.
        if !self.takbirs.is_empty() {
            let n_forms = self.takbirs.len() as f32;
            for &(end, next) in &self.takbir_after {
                let out = a * self.alpha[end] * (1.0 - lt);
                if out > 1e-12 {
                    if next < self.extras.first().copied().unwrap_or(n) {
                        self.next[next] -= temper(emit(next)) * TAKBIR_SPLIT * out;
                    }
                    for &(f, _) in &self.takbirs {
                        self.next[f] += temper(emit(f)) * TAKBIR_SPLIT * out / n_forms;
                    }
                }
            }
            let next_surah = self.last_read.and_then(|l| {
                let s = self.chain.loc[l as usize].0 as usize;
                (s < 114).then(|| self.chain.word_start[self.surah_first[s + 1] as usize] as usize)
            });
            for &(_, fe) in &self.takbirs {
                let out = a * self.alpha[fe] * (1.0 - lt);
                if out > 1e-12 {
                    let b0 = self.basmala_start;
                    let direct = if next_surah.is_some() { 0.2 } else { 0.0 };
                    self.next[b0] += temper(emit(b0)) * (1.0 - direct) * out;
                    if let Some(t) = next_surah {
                        self.next[t] += temper(emit(t)) * direct * out;
                    }
                }
            }
        }
        // Look-alike continuations: part of the flow leaving a shared run's last word may continue
        // with the twin ayah's next word instead (a reader sliding into the other ayah), not one off the page
        // being read from it.
        let slide = self.exp.slide;
        if slide > 0.0 {
            let page = self.slide_page();
            for b in 0..self.block_max.len() {
                // Only a position holding more than 1e-6 sends a slide on: blocks with none are passed over.
                if self.block_max[b] <= 1e-6f32.to_bits() {
                    continue;
                }
                for i in self.slide_at[b] as usize..self.slide_at[b + 1] as usize {
                    let (je, jt, share) = self.slides[i];
                    let m = self.alpha[je as usize];
                    if m > 1e-6 && page.as_ref().is_none_or(|p| !p.contains(&ch.word[je as usize]) || p.contains(&ch.word[jt as usize])) {
                        self.next[jt as usize] += temper(emit(jt as usize)) * slide * share * a * m * (1.0 - lt);
                    }
                }
            }
        }
        let land_blank = (onset || matches!(state_was, Some(State::Searching) | None)) && std::env::var("QV_X_LAND").is_ok();
        let mut gk = [0f32; 64];
        if lt > 0.0 {
            let m = ch.word[best_now]; // alpha is unchanged since the frame began
            let mut js = Vec::new();
            self.jumps(m, lt, searching, at_onset, &mut js);
            #[cfg(feature = "oracle")]
            let keep = self.hooks.land(&mut js, lt, at_onset || searching);
            // Experiment (off: -1.1 pt ayah-correct in the scenario bench): land a jump in the blank
            // before the word's first unit instead of on the unit's own spike.
            let land = |pos: usize| if land_blank { temper(blank + emit(pos)) } else { temper(emit(pos)) };
            for (pos, w) in js {
                self.next[pos] += land(pos) * w;
            }
            // The global share, last at each word start (`land_and_sum`): `land(pos) * lt * 0.05` depends on the class alone.
            for (g, &m) in gk.iter_mut().zip(&em) {
                *g = (if land_blank { temper(blank + m) } else { temper(m) }) * lt * 0.05;
                #[cfg(feature = "oracle")]
                if keep != 1.0 {
                    *g *= keep;
                }
            }
        }
        if at_onset {
            self.end_pause = None;
        }
        let landing = step::Landing { gk: &gk, cls, starts: &self.starts, global: &self.global };
        let sum = step::land_and_sum(self.isa, &mut self.next, (lt > 0.0).then_some(&landing));

        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            if inv.is_finite() {
                // The argmax and the block maxima ride along: nothing here is negative or NaN, so bits order as
                // values, and the last of equal maxima wins, as with `max_by`.
                let mut top = (0u32, 0usize);
                for (b, ((ab, xb), hi)) in self.alpha.chunks_mut(BLOCK).zip(self.next.chunks(BLOCK)).zip(&mut self.block_max).enumerate() {
                    let mut m = 0u32;
                    for (a, &x) in ab.iter_mut().zip(xb) {
                        let v = x * inv;
                        let v = if v < 1e-30 { 0.0 } else { v };
                        *a = v;
                        m = m.max(v.to_bits());
                    }
                    *hi = m;
                    if m >= top.0 {
                        top = (m, b);
                    }
                }
                let from = top.1 * BLOCK;
                self.top = from + self.alpha[from..(from + BLOCK).min(n)].iter().rposition(|a| a.to_bits() == top.0).unwrap_or(0);
            } else {
                // 1/sum overflowed (a subnormal sum): alpha takes inf and NaN, which only `total_cmp` orders as before.
                for (a, x) in self.alpha.iter_mut().zip(&self.next) {
                    let v = x * inv;
                    *a = if v < 1e-30 { 0.0 } else { v };
                }
                self.rescan();
            }
        }
        self.pd_land();
        self.frame += 1;
        if voiced {
            self.voiced_secs += FRAME_SECS;
        }
        self.quiet_now = quiet;
        self.phone = ((quiet || self.exp.end_wait) && peak > 0.3).then(|| raw[1..].iter().position(|&v| v == peak).map_or(0, |i| i as u8 + 1));
        let shown = self.update_display(voiced);
        #[cfg(feature = "oracle")]
        self.hooks.end();
        if self.tempo.is_some() {
            self.learn_tempo(vad_voiced);
        }
        if let Some(p) = self.planner.as_mut() {
            p.note(&self.chain, self.top, self.state, self.frame, self.silent_frames, voice);
        }
        shown
    }

    fn update_display(&mut self, voiced: bool) -> Option<Pointer> {
        let j = self.top;
        let lo = j.saturating_sub(30);
        let hi = (j + 31).min(self.alpha.len());
        let mut c: f32 = self.alpha[lo..hi].iter().sum();
        // Equivalence class: modes whose recent context is identical to the best one's. Their mass
        // together is the confidence in *what* is being recited; which copy it is stays open.
        let mut equivalents: Vec<usize> = Vec::new();
        if c < 0.6 {
            let h = self.ctx[j];
            let mut k = 0;
            for (b, &hi) in self.block_max.iter().enumerate() {
                // Only a position holding more than 1e-4 can be an equivalent: blocks with none are passed over.
                if hi <= 1e-4f32.to_bits() {
                    continue;
                }
                k = k.max(b * BLOCK);
                let end = ((b + 1) * BLOCK).min(self.alpha.len());
                while k < end {
                    if self.ctx[k] == h && self.alpha[k] > 1e-4 && k.abs_diff(j) > 30 {
                        equivalents.push(k);
                        k += 30;
                    } else {
                        k += 1;
                    }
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
        // Under the quiet guard a pause lasts until a phone re-arms the drift: a room the energy VAD calls voiced
        // (raised by the level match) neither moves the pointer nor shows it Locked again.
        let paused = (!voiced && self.silent_frames >= 5) || (self.quiet_now && !self.drift_armed) || self.held;
        let mut state = if c < 0.35 || self.low_q_frames > 200 || pushed_out {
            State::Searching
        } else if c < 0.6 || ambiguous {
            State::Tentative
        } else if paused {
            State::Paused
        } else if self.q < 0.3 || self.push > 0.5 {
            State::Drifting
        } else {
            State::Locked
        };
        #[cfg(feature = "oracle")]
        {
            state = self.hooks.veto(state, &self.chain, self.chain.word[j]);
        }
        state = self.pd_cap(state);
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
            let w = self.chain.word[j];
            self.last_locked = Some(w);
            let l = self.chain.loc[w as usize];
            if l.0 > 0 && (l.0, l.1) != (1, 1) {
                self.last_read = Some(w);
            }
        }
        // Whole phones only, rounded down: offline, even one phone of lead moves the shown word to the
        // next one early (exact-word 93.6% → 78.8% on held-out Ya-Sin), so only real latency is projected.
        let lead = if matches!(state, State::Locked) { (self.speed * self.opts.lead_secs).floor() as usize } else { 0 };
        // The lead stays inside the ayah: past its end the reader may be silent.
        let ch = &self.chain;
        let v = ch.verse[ch.word[j] as usize] as usize;
        let verse_end = ch.verse_first_word.get(v + 1).map_or(ch.len(), |&w| ch.word_start[w as usize] as usize).saturating_sub(1);
        let jd = (j + lead).min(verse_end.max(j)).min(self.alpha.len() - 1);
        // QV_X_LEAD_HOLD: led past the end of the top's word across a long madd, the lead would name the next word for the
        // whole hold (a third of munfasil words' frames, at 0.28 s): it stops at the word's end until the top has sat on
        // the madd for its expected time. A ghunnah at a word's end is left out: the lead seldom ran past one, and holding
        // it there named the next word's first letters late.
        if self.top != self.top_at.0 {
            self.top_at = (self.top, self.frame);
        }
        let tempo = self.tempo.as_ref().unwrap_or(&self.priors);
        let sat = (self.frame - self.top_at.1) as f32 * FRAME_SECS;
        let holding = |p: usize| plan::held_unit(ch, p, tempo).is_some_and(|k| k != timing::NASAL) && (p != j || sat < plan::unit_secs(ch, p, tempo));
        let jd = if self.exp.lead_hold && ch.word[jd] != ch.word[j] && (j..jd).any(holding) {
            ch.word_start.get(ch.word[j] as usize + 1).map_or(ch.len(), |&x| x as usize) - 1
        } else {
            jd
        };
        let mut word = self.chain.word[jd];
        // Word-level decision: the word holding the most probability near the best position, not
        // the word of the single best position (split mass at a boundary made that a coin flip).
        let argmax = !self.forecast || std::env::var("QV_POSITION_ARGMAX").is_ok();
        if lead == 0 && !argmax {
            word = self.mass_word(j, word);
        }
        // The word shown without the lead, which a plan must agree with.
        let lead0 = if lead == 0 || argmax || self.planner.is_none() { word } else { self.mass_word(j, self.chain.word[j]) };

        // Anticipation: a reader who pauses on an ayah's last word and speaks again is almost
        // always starting the next ayah; show it from the onset (display only, the filter decides).
        let wj = self.chain.word[j];
        let last_of_ayah = self.chain.verse.get(wj as usize + 1).is_none_or(|&v| v != self.chain.verse[wj as usize]);
        if state == State::Paused {
            self.paused_end = last_of_ayah.then_some(wj);
            self.end_pause = self.paused_end;
            // QV_X_END_WAIT: an ayah start shown on evidence stays through a pause (the reader began it and stopped).
            if !self.exp.end_wait {
                self.anticipate = None;
            }
            if !self.held {
                self.unheard = self.exp.end_wait && last_of_ayah;
            }
        } else if (self.quiet_now || self.exp.end_wait) && self.exp.anticipate_strict {
            // Only evidence shows the next ayah: a phone of its opening, or (QV_X_END_WAIT, without the quiet guard) any
            // other while the energy VAD hears voice. One of the paused word's own (a quiet tail of it) keeps waiting, and
            // so does any other in near silence (a held sound's tail); under the quiet guard any other drops the wait.
            if let (Some(pw), Some(u)) = (self.paused_end, self.phone) {
                let ch = &self.chain;
                let has = |k: usize| ch.unit[k] == u || ch.alt[k] == u;
                let end = ch.word_start.get(pw as usize + 1).map_or(ch.len(), |&x| x as usize);
                let own = pw == wj && (self.top..end).any(has);
                let opening = (end..(end + 3).min(ch.len())).any(has);
                let voice = !self.quiet_now && self.vad_now;
                if !own && (self.quiet_now || opening || voice) {
                    self.paused_end = None;
                    let basmala = (ch.loc[wj as usize].0, ch.loc[wj as usize].1) == (1, 1);
                    if (opening || voice) && pw == wj && !basmala && state == State::Locked && leads_on(ch, wj) {
                        self.anticipate = Some((wj + 1, 150));
                    }
                }
            }
        } else if voiced && self.speechy && self.exp.anticipate_strict {
            // Fires only if the filter is still on the word the reader paused on; a stale flag
            // would otherwise show the next ayah early at the following ayah's last word.
            if let Some(pw) = self.paused_end.take() {
                let basmala = self.chain.loc[wj as usize].0 == 1 && self.chain.loc[wj as usize].1 == 1;
                if pw == wj && !basmala && state == State::Locked && leads_on(&self.chain, wj) {
                    self.anticipate = Some((wj + 1, 150));
                }
            }
        } else if voiced && self.speechy && self.paused_end.is_some() && state == State::Locked && last_of_ayah {
            self.paused_end = None;
            if leads_on(&self.chain, wj) {
                self.anticipate = Some((wj + 1, 50));
            }
        }
        if !self.forecast {
            self.anticipate = None;
        }
        let mut anticipated = false;
        if let Some((w_next, left)) = self.anticipate {
            // Kept while Locked (and, QV_X_END_WAIT, while Paused); its frames count only while Locked.
            let kept = state == State::Locked || (self.exp.end_wait && state == State::Paused);
            if wj >= w_next || left == 0 || !kept {
                self.anticipate = None;
            } else if wj + 1 == w_next {
                anticipated = word != w_next;
                word = w_next;
                self.anticipate = Some((w_next, left - u32::from(state == State::Locked)));
            } else {
                self.anticipate = None;
            }
        }

        let mut held_back = false;
        let plan_word = lead0 == self.chain.word[self.top] && self.anticipate.is_none();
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
                    held_back = true;
                    if state == State::Locked {
                        state = State::Tentative;
                    }
                }
            } else {
                self.pending_back = None;
            }
        }
        self.plan_ok = self.planner.is_some() && plan_word && self.pending_back.is_none() && !held_back;
        // The letter of a word shown other than the filter's own (QV_X_LETTER; without it, the last letter shown,
        // which an anticipated ayah start carried over from the ayah before): a word shown ahead starts at its
        // first letter, one held back stays where it was, an earlier word chosen by its mass is at its last.
        let wd = self.chain.word[jd];
        let letter = if wd == word {
            self.chain.letter[jd]
        } else if !self.exp.letter_fix || held_back {
            self.shown.map_or(0, |s| s.letter)
        } else if word > wd {
            0
        } else {
            self.chain.word_letters(word).saturating_sub(1)
        };
        // A jump from the end of a shared run to the word after its twin is a slide into the
        // look-alike ayah (a common memorisation mistake). It is reported once the pointer has
        // stayed Locked in the twin for a second and moved past its first word (brief wrong jumps
        // and drifting after the reader stops are not slides), then shown for ~3 s.
        if let Some(prev) = self.shown
            && !(prev.word..=prev.word + 3).contains(&word)
        {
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
        // The chain follows the basmala as al-Fatiha's 1:1; where that is not on screen it is the
        // basmala before some other surah, reported as 0:2 (not on the page) until the surah starts.
        let mut loc = self.chain.loc[word as usize];
        if (loc.0, loc.1) == (1, 1) && !self.fatiha_shown {
            loc = (0, BASMALA, loc.2);
        }
        // QV_X_YOUNG: a place found by the first search, by a long one or by a refocus (`refocus`) is not shown
        // until the top has stepped forward cleanly `young` times inside one ayah, so that one matching phone,
        // or mass put on a page word, is not shown as the reader's place. A step back of a few units (the top
        // flickering at a boundary) neither counts nor starts over.
        let mut shown_state = state;
        self.searching = if state == State::Searching { self.searching + 1 } else { 0 };
        if self.exp.young > 0 {
            let top = self.top;
            if state == State::Searching {
                if !self.found || self.searching >= YOUNG_SEARCH {
                    self.young = Some((0, top));
                }
            } else if let Some((n, far)) = self.young.filter(|&(_, far)| far != top) {
                let ch = &self.chain;
                let near = top.abs_diff(far) <= 4 && ch.verse[ch.word[top] as usize] == ch.verse[ch.word[far] as usize];
                self.young = match (near, top > far) {
                    (false, _) => Some((0, top)),
                    (true, true) if self.q > 0.7 && self.push < 0.2 => (n + 1 < self.exp.young).then_some((n + 1, top)),
                    (true, true) => Some((n, top)),
                    (true, false) => Some((n, far)),
                };
            }
            if self.young.is_some() {
                shown_state = State::Searching;
            }
            self.found |= shown_state == State::Locked;
        }
        // The reader's page: followed with confidence off it for `OFF_PAGE` frames (not on the formulas) since it
        // was last shown Locked, they recite from memory elsewhere or have read on past it, and it no longer pulls
        // a search until they turn to another. Shown Locked on it (not the filter's lock alone, which a refocus
        // can make of one phone), it has taken: the counts of confident frames off it and of voiced frames
        // (`page_voice`) start over.
        if state != State::Searching {
            self.on_formula = loc.0 == 0;
            self.on_page = self.page.as_ref().is_some_and(|r| r.contains(&word));
        }
        if self.by_reader && self.trusted && let Some(page) = &self.page {
            let on = page.contains(&word);
            if on && loc.0 > 0 && shown_state == State::Locked {
                self.off_page = 0;
                self.untaken = 0;
            } else {
                if !on && loc.0 > 0 && matches!(state, State::Locked | State::Paused | State::Drifting) {
                    self.off_page += 1;
                }
                if voiced && !(self.on_formula && state != State::Searching) {
                    self.untaken += 1;
                }
            }
            if self.off_page >= OFF_PAGE {
                self.trusted = false;
                self.refocus_due = false;
            }
        }
        self.state_before = self.state;
        self.state = Some(state);
        // QV_X_ANT_TENT: a word only anticipation moved to is shown Tentative until the filter's own top reaches it.
        if anticipated && self.exp.ant_tent && shown_state == State::Locked {
            shown_state = State::Tentative;
        }
        let ptr = Pointer { alts, n_alts, word, loc, letter, state: shown_state, confidence: c, speed: self.speed, slid };
        let changed = self.shown.is_none_or(|s| s.word != ptr.word || s.state != ptr.state || s.letter != ptr.letter);
        self.shown = Some(ptr);
        changed.then_some(ptr)
    }

    /// The word holding the most probability within 24 positions of `j` (`fallback` if none holds any).
    fn mass_word(&self, j: usize, fallback: u32) -> u32 {
        let (a, b) = (j.saturating_sub(24), (j + 25).min(self.alpha.len()));
        let mut best_w = (fallback, 0f32);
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
        best_w.0
    }

    /// Whether plans are made (QV_X_PLAN, or a client asked for them): the listener then also sends them and the voice
    /// level.
    pub fn plans(&self) -> bool {
        self.planner.is_some()
    }

    /// Makes plans from now on, with the reader's tempo learned for them (QV_X_PLAN and QV_X_TEMPO, for a client that
    /// asks): display only, every pointer stays as it was.
    pub fn start_plans(&mut self) {
        let (hold_min, trace) = (self.exp.hold_min, self.exp.tempo_trace);
        self.tempo.get_or_insert_with(|| timing::Tempo::new(hold_min, trace));
        self.planner.get_or_insert_with(plan::Planner::default);
    }

    /// The plan for a message (QV_X_PLAN, DESIGN §34) at the frame last pushed: called at a block's last frame, never
    /// from the pointer of the frame that changed, which can be most of a block old. None with the knob off, while the
    /// place shown is not the top's own Locked place, and on a formula (surah 0, which the front ends do not show).
    pub fn plan(&self) -> Option<plan::Plan> {
        let p = self.planner.as_ref()?;
        if self.state != Some(State::Locked) || !self.plan_ok || self.shown.is_none_or(|s| s.state != State::Locked || s.loc.0 == 0) {
            return None;
        }
        let k = plan::Knobs { horizon: self.exp.plan_horizon, release: self.exp.hold_release, waqf_gate: self.exp.waqf_gate };
        p.plan(&self.chain, self.tempo.as_ref().unwrap_or(&self.priors), self.top, self.frame, self.opts.lead_secs, k)
    }

    /// QV_X_TEMPO: each change of the top while the place is followed cleanly (Locked, q > 0.7, push < 0.2, fit >
    /// 0.6) is a spike; three in a row teach the tempo (`timing::Tempo::learn`), with whether the energy VAD heard a
    /// pause between the first and the last. Ten seconds of searching start it over: perhaps another reader.
    fn learn_tempo(&mut self, vad_voiced: bool) {
        let Some(tp) = self.tempo.as_mut() else { return };
        if !vad_voiced {
            self.vad_quiet += 1;
        }
        if self.searching == TEMPO_RESET {
            tp.reset();
            self.tops.clear();
        }
        if self.top != self.tempo_top {
            self.tempo_top = self.top;
            if self.state == Some(State::Locked) && self.q > 0.7 && self.push < 0.2 && self.fit > 0.6 {
                if self.tops.len() == 3 {
                    self.tops.remove(0);
                }
                self.tops.push((self.top, self.frame, self.vad_quiet));
                if let [(a, fa, qa), (b, _, _), (c, fc, qc)] = self.tops[..] {
                    tp.learn(&self.chain, (a, b, c), (fc - fa) as f32 * FRAME_SECS, qc - qa >= 5);
                }
            } else {
                self.tops.clear();
            }
        }
        tp.tick(self.frame);
    }

    /// The reader's tempo, while it is learned (QV_X_TEMPO).
    pub fn tempo(&self) -> Option<&timing::Tempo> {
        self.tempo.as_ref()
    }

    /// Starts the tempo from one remembered from an earlier session (nothing when it is not learned).
    pub fn set_tempo(&mut self, saved: &timing::Saved) {
        if let Some(t) = self.tempo.as_mut() {
            t.restore(saved);
        }
    }

    /// Debug: probability mass on chain positions `from..to`, and the best position.
    pub fn mass(&self, from: usize, to: usize) -> (f32, usize) {
        (self.alpha[from..to].iter().sum(), self.top)
    }

    /// Puts all probability on the start of word `w` (a known starting point).
    pub fn seed(&mut self, w: u32) {
        self.alpha.iter_mut().for_each(|a| *a = 0.0);
        self.alpha[self.chain.word_start[w as usize] as usize] = 1.0;
        self.rescan();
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
        self.chain.word[self.top]
    }

    /// The model hears phones now (2 of the last 25 frames with a peak above 0.3, before any blank offset): the
    /// live level match is held at the level they were last heard at otherwise (`qv_audio::level::Level::shift`).
    pub fn hearing(&self) -> bool {
        self.heard.count_ones() >= 2
    }

    /// Seconds the displayed position is projected ahead (set from measured pipeline latency).
    pub fn set_lead(&mut self, secs: f32) {
        self.opts.lead_secs = secs.clamp(0.0, 1.5);
    }

    /// Display forecasts on (the default) or off: off, the place shown is the word of the best position (no mass-word
    /// pick, no anticipation of the next ayah); with `set_lead(0)` nothing shown is projected.
    pub fn set_forecast(&mut self, on: bool) {
        self.forecast = on;
    }

    /// QV_X_ANT_TENT for this tracker alone: the anticipated next ayah's start shown Tentative until the filter reaches it.
    pub fn set_ant_tent(&mut self, on: bool) {
        self.exp.ant_tent = on;
    }

    /// The blank offset now and the evidence behind it (decayed spike candidates); (0, 0) when off.
    pub fn calibration(&self) -> (f32, f32) {
        self.cal.as_ref().map_or((0.0, 0.0), |c| c.value())
    }

    /// Spike candidates the measured blank offset has taken this session (0 when it is off or fixed).
    pub fn calibration_candidates(&self) -> u64 {
        self.cal.as_ref().map_or(0, |c| c.taken())
    }

    /// Starts the measured blank offset at `d`, worth `weight` candidates (a value remembered from an earlier
    /// session). Nothing when it is off or fixed.
    pub fn set_calibration(&mut self, d: f32, weight: f32) {
        if let Some(c) = self.cal.as_mut() {
            c.set_prior(d, weight);
        }
    }

    /// A fixed blank offset from now on, in place of any measured one (QV_X_CAL_EMIT and _GATE still apply).
    pub fn set_blank_offset(&mut self, d: f32) {
        let p = self.cal.as_ref().map_or_else(|| calib::Params::new(calib::Mode::Fixed(d)), |c| *c.params());
        self.cal = Some(calib::Calib::new(calib::Params { mode: calib::Mode::Fixed(d), ..p }));
    }

    pub fn current(&self) -> Option<Pointer> {
        self.shown
    }

    /// The flow weights of the last frame pushed.
    pub fn weights(&self) -> filter::Weights {
        self.weights
    }
}

#[cfg(test)]
mod reference;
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
    /// Blank offset: QV_X_BLANK=<d> fixed, QV_X_CAL=pk measured from spike candidates (q15: the control
    /// arm), tuned by QV_X_CAL_* (see `calib::Params`); off by default.
    cal: Option<calib::Params>,
    /// Page-first prior (DESIGN §32): share of the mass a search puts on the page the reader opened (0 = off),
    /// words after the page's end that count as on it, and the share kept for the opening formulas before the
    /// first lock.
    page_prior: f32,
    page_tail: u32,
    page_formula: f32,
    /// Share of an onset jump that lands on the reader's page when the best word is off it (0 = off: 0.08).
    page_onset: f32,
    /// Voiced frames the reader's page may go without being shown Locked before it is no longer trusted: a voice
    /// the model hears poorly, reciting from memory elsewhere, may never hold a lock off the page.
    page_voice: u32,
    /// Clean forward steps a place found by a new search or a refocus makes before it shows at all (0 = off).
    young: u32,
    /// A word shown ahead of the filter's starts at its first letter, an earlier one at its last.
    letter_fix: bool,
    /// The quiet guard (DESIGN §33): the voice-band level's presence replaces the energy's speech gate, a pause
    /// disarms the no-evidence drift and shows Paused until a phone (also after 15 loud frames: `quiet_arm` 2), and
    /// only a phone of the next ayah's opening shows it after a pause. Presence: share of the floor-to-speech range,
    /// frames carried.
    quiet: bool,
    quiet_thr: f32,
    quiet_carry: u32,
    quiet_arm: u32,
    /// Presence also needs the voice-band level to range this much over the last second (nats; 0 = off).
    quiet_mod: f32,
    /// The reader's tempo is learned (the plan reads it, priors otherwise); the table on stderr; the shortest hold.
    tempo: bool,
    tempo_trace: u8,
    hold_min: f32,
    /// The tajweed-timed plan (DESIGN §34): flow planned past the moment a message is shown (s), a held letter inside a
    /// word left after this many times its expected time (0: on evidence only), the waqf gate.
    plan: bool,
    plan_horizon: f32,
    hold_release: f32,
    waqf_gate: bool,
    /// The display lead does not leave the top's word across a long madd until the top has sat on it for its time.
    lead_hold: bool,
    /// The 1.2 s evidence window near a held sound reads the ghunnah the colours mark.
    ghunnah_win: bool,
    /// After a pause on an ayah's last word the next ayah needs the model's evidence: sound without a phone is still
    /// the pause, and only a phone shows the next ayah's start, which then stays through a pause (DESIGN §39).
    end_wait: bool,
    /// The anticipated next ayah's start is shown Tentative, not Locked (tilawa.md idea 1).
    ant_tent: bool,
    /// The hypothesis set's switchable members, and M1's prompted decisions over it (QV_X_HYP_*, all off by default).
    hyp: hyp::Opts,
    pd: hyp::pd::Opts,
}

impl Experiments {
    fn from_env() -> Self {
        let on = |k: &str| std::env::var(k).is_ok();
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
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
            cal: calib::Params::from_env(),
            // Off: their gate failed (DESIGN §32). Tried at QV_X_PAGE_PRIOR=0.9, QV_X_PAGE_ONSET=0.6, QV_X_YOUNG=3,
            // QV_X_LETTER=1 (the tail, the formulas' share and the voiced frames a page is trusted for come with them).
            page_prior: num("QV_X_PAGE_PRIOR").unwrap_or(0.0),
            page_tail: std::env::var("QV_X_PAGE_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(30),
            page_formula: num("QV_X_PAGE_FORMULA").unwrap_or(0.06),
            page_onset: num("QV_X_PAGE_ONSET").unwrap_or(0.0),
            page_voice: std::env::var("QV_X_PAGE_VOICE").ok().and_then(|v| v.parse().ok()).unwrap_or(250),
            young: std::env::var("QV_X_YOUNG").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            letter_fix: num("QV_X_LETTER").is_some_and(|v| v != 0.0),
            // Off until their gates pass (DESIGN §33): QV_X_QUIET=1, QV_X_TEMPO=1.
            quiet: num("QV_X_QUIET").is_some_and(|v| v != 0.0),
            quiet_thr: num("QV_X_QUIET_THR").unwrap_or(0.35),
            quiet_carry: num("QV_X_QUIET_CARRY").map_or(5, |v| v as u32),
            quiet_arm: num("QV_X_QUIET_ARM").map_or(1, |v| v as u32),
            quiet_mod: num("QV_X_QUIET_MOD").unwrap_or(0.0),
            tempo: num("QV_X_TEMPO").is_some_and(|v| v != 0.0),
            tempo_trace: num("QV_X_TEMPO_TRACE").map_or(0, |v| v as u8),
            hold_min: num("QV_X_HOLD_MIN").unwrap_or(0.20),
            // Off until their gates pass (DESIGN §34): QV_X_PLAN=1 (with the waqf gate, horizon 0.44 s, a held letter left
            // on evidence only), QV_X_LEAD_HOLD=1, QV_X_GHUNNAH_WIN=1.
            plan: num("QV_X_PLAN").is_some_and(|v| v != 0.0),
            plan_horizon: num("QV_X_PLAN_HORIZON").unwrap_or(0.44),
            hold_release: num("QV_X_HOLD_RELEASE").unwrap_or(0.0),
            waqf_gate: num("QV_X_WAQF_GATE").is_none_or(|v| v != 0.0),
            lead_hold: num("QV_X_LEAD_HOLD").is_some_and(|v| v != 0.0),
            ghunnah_win: num("QV_X_GHUNNAH_WIN").is_some_and(|v| v != 0.0),
            // On (22 Nov): new words shown inside the pauses of the user's 7 recordings (P2) 22 -> 6, Locked 11 -> 4; Abdal
            // 96.30 -> 96.64, scenario and drift benches flat, amateur dev -0.2 (DESIGN §39). QV_X_END_WAIT=0 turns it off.
            end_wait: num("QV_X_END_WAIT").is_none_or(|v| v != 0.0),
            // Off until its gate passes (28 Nov): QV_X_ANT_TENT=1.
            ant_tent: num("QV_X_ANT_TENT").is_some_and(|v| v != 0.0),
            hyp: hyp::Opts::from_env(),
            pd: hyp::pd::Opts::from_env(),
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

/// What the moves out of the basmala bring to the first four units of a word starting at `p` that followed it in the
/// chain, as 1:2 does (before the emission and `1 - lt`): the advance from its last unit and the skips over its
/// optional ending (a pause on ar-rahim) and over the word's own optional units (its hamzat al-wasl), priced as in
/// `push`.
fn basmala_moves(ch: &Chain, alpha: &[f32], fat2: usize, p: usize, a: f32, opt_skip: f32, free_opt: bool) -> [f32; 4] {
    let mut x = [0f32; 4];
    for (i, xi) in x.iter_mut().enumerate() {
        // Whether the unit `d` places before `p + i` is optional (the word's own, then the basmala's).
        let opt = |d: usize| if d <= i { ch.opt[p + i - d] } else { ch.opt[fat2 - (d - i)] };
        for k in i + 1..=4 {
            let w = match k {
                1 => a,
                2 => (if opt(1) { opt_skip } else { 0.1 }) * a,
                3 => (if opt(1) && opt(2) { opt_skip } else { 0.02 }) * a,
                _ if free_opt && opt(1) && opt(2) && opt(3) => a,
                _ => 0.0,
            };
            *xi += w * alpha[fat2 - (k - i)];
        }
    }
    x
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
