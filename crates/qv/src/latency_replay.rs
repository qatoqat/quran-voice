//! `qv listen`'s decode loop replayed on a file: the same front end, step gate, tracker, display lead and block
//! messages, with every frame's release (samples heard when it came out) kept for timing.
use crate::infer::{CLASSES, Listener, frame_energy, frame_voice};
use crate::listen::{SPIKE_DELAY, last_sample, step_ready};
use qv_audio::fbank::{Fbank, N_MELS};
use qv_audio::level::{self, Level};
use qv_model::FastStream;
use qv_track::plan::{Out, Sender};
use qv_track::{Chain, Options, Pointer, Tracker};

pub type Row = [f32; CLASSES];

/// Filterbank rows as audio arrives, level-matched over the last 10 s, as `qv listen` makes them.
pub struct Front {
    fbank: Fbank,
    level: Level,
    target: f32,
    pub feats: Vec<f32>,
    pub voices: Vec<f32>,
}

impl Front {
    pub fn new(target: f32) -> Self {
        Front { fbank: Fbank::new(), level: Level::new(), target, feats: Vec::new(), voices: Vec::new() }
    }

    pub fn rows(&self) -> usize {
        self.feats.len() / N_MELS
    }

    /// `heard`: every sample so far; `hearing`: `Tracker::hearing` (the level hold's input).
    pub fn feed(&mut self, heard: &[f32], hearing: bool) {
        let (have, computed) = (Fbank::num_frames(heard.len()), self.rows());
        if have > computed {
            let mut new = self.fbank.compute(&heard[computed * 160..(have - 1) * 160 + 400]);
            self.voices.extend(new.chunks(N_MELS).map(level::voice));
            let shift = self.level.shift(&new, self.target, hearing);
            new.iter_mut().for_each(|v| *v += shift);
            self.feats.extend(new);
        }
    }

    /// The whole of `x` fed `piece` samples at a time, without a tracker (the level hold off).
    pub fn of(x: &[f32], target: f32, piece: usize) -> Self {
        let mut f = Front::new(target);
        (piece..x.len() + piece).step_by(piece).for_each(|n| f.feed(&x[..n.min(x.len())], false));
        f
    }

    /// Energy and voice level of frames `0..n`.
    pub fn levels(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        ((0..n).map(|f| frame_energy(&self.feats, f)).collect(), (0..n).map(|f| frame_voice(&self.voices, f)).collect())
    }
}

/// A replay: each frame's posteriors and release, the pointer after it, and the messages sent.
#[derive(Default)]
pub struct Trace {
    pub logp: Vec<Row>,
    /// Samples heard when frame f came out.
    pub release: Vec<usize>,
    /// `Tracker::current` after frame f, and whether frame f changed it (`push_frame` returned it).
    pub shown: Vec<Option<Pointer>>,
    pub changed: Vec<bool>,
    /// The filter's best word after frame f (`Tracker::best_word`: no display lead or anticipation).
    pub best: Vec<u32>,
    /// `qv listen`'s messages: (samples heard, pointer), the last change among the frames released together.
    pub msgs: Vec<(usize, Pointer)>,
}

impl Trace {
    /// A message at every frame that changed the place shown, stamped when that frame came out; of the changes
    /// released at one instant only the last, the one a viewer can see.
    pub fn frame_msgs(&self) -> Vec<(usize, Pointer)> {
        let all = self.shown.iter().zip(&self.changed).zip(&self.release).filter_map(|((p, &c), &r)| p.filter(|_| c).map(|p| (r, p)));
        let mut out: Vec<(usize, Pointer)> = Vec::new();
        for m in all {
            match out.last_mut() {
                Some(last) if last.0 == m.0 => *last = m,
                _ => out.push(m),
            }
        }
        out
    }
}

/// How the place shown is projected. `On`: `qv listen --fast`'s lead (the measured wait plus the spike delay); `Mic`:
/// a microphone listener's, the wait being the step's compute (s) and the capture latency (s) added; `Off`:
/// `set_lead(0)`; `Bare`: no lead and no display forecast (mass-word pick, anticipation) either.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Display {
    On,
    Mic { compute: f32, capture: f32 },
    Off,
    Bare,
}

impl Display {
    pub fn lead(self) -> bool {
        matches!(self, Display::On | Display::Mic { .. })
    }
}

/// The tracker as `qv listen` runs it, the display projected as `display` says.
pub struct Follow {
    tracker: Tracker,
    sender: Sender,
    latency: f32,
    display: Display,
    piece: usize,
    last: Option<Pointer>,
    pub trace: Trace,
}

impl Follow {
    pub fn new(chain: &Chain, piece: usize, display: Display) -> Self {
        let mut tracker = Tracker::new(chain.clone(), Options { lead_secs: if display.lead() { 0.2 } else { 0.0 }, ..Options::default() });
        tracker.set_forecast(display != Display::Bare);
        Follow { tracker, sender: Sender::default(), latency: 0.25, display, piece, last: None, trace: Trace::default() }
    }

    pub fn tracker(&self) -> &Tracker {
        &self.tracker
    }

    pub fn tracker_mut(&mut self) -> &mut Tracker {
        &mut self.tracker
    }

    pub fn frame(&mut self, row: &Row, energy: f32, voice: f32, heard: usize) {
        self.frame_as(row, row, energy, voice, heard);
    }

    /// `frame` with `fed` pushed to the tracker in its place; the trace keeps `row`.
    pub fn frame_as(&mut self, row: &Row, fed: &Row, energy: f32, voice: f32, heard: usize) {
        let p = self.tracker.push_frame(fed, energy, voice);
        self.last = p.or(self.last);
        let t = &mut self.trace;
        t.changed.push(p.is_some());
        t.logp.push(*row);
        t.release.push(heard);
        t.shown.push(self.tracker.current());
        t.best.push(self.tracker.best_word());
    }

    /// After frames released together at `heard`, whose evidence ended at sample `needed`: the wait from the piece
    /// that brought that sample (`qv listen`'s `arrivals`), the lead, and the block's message.
    pub fn release(&mut self, heard: usize, needed: usize) {
        let arrived = (needed.div_ceil(self.piece) * self.piece).min(heard);
        let (compute, capture) = match self.display {
            Display::Mic { compute, capture } => (compute, capture),
            _ => (0.0, 0.0),
        };
        let waited = (heard - arrived) as f32 / 16000.0 + compute;
        self.latency += (waited - self.latency) * 0.2;
        self.tracker.set_lead(if self.display.lead() { self.latency + capture + SPIKE_DELAY } else { 0.0 });
        if let Some(Out::Pointer(p, _)) = self.sender.block(self.last.take(), self.tracker.plan()) {
            self.trace.msgs.push((heard, p));
        }
    }
}

/// `qv listen --file --fast` on `x`, fed `piece` samples at a time; `late`: the step gate before 26 Nov (one frame
/// more). Also the level-matched rows, for re-stepping.
pub fn live(listener: &Listener, chain: &Chain, x: &[f32], piece: usize, late: bool, display: Display) -> (Trace, Front) {
    let mut front = Front::new(listener.speech_level);
    let mut follow = Follow::new(chain, piece, display);
    let mut stream = FastStream::new(listener.left);
    let (step, mut done, mut heard) = (listener.chunk, 0, 0);
    while heard < x.len() {
        heard = (heard + piece).min(x.len());
        front.feed(&x[..heard], follow.tracker.hearing());
        while step_ready(front.rows(), done + usize::from(late), step) {
            for (k, row) in listener.stream_block(&front.feats, done, &mut stream).iter().enumerate() {
                follow.frame(row, frame_energy(&front.feats, done + k), frame_voice(&front.voices, done + k), heard);
            }
            done += step;
            follow.release(heard, last_sample(done));
        }
    }
    (follow.trace, front)
}

/// When frame f may come out: the end of the audio it needs, in samples.
#[derive(Clone, Copy, Debug)]
pub enum Law {
    /// Chunked steps of `c` frames, `late` frames past the step's rows (1: the old gate).
    Chunk { c: usize, late: usize },
    /// Frame by frame with `r` frames of lookahead.
    Frame { r: usize },
}

impl Law {
    pub fn needed(self, f: usize) -> usize {
        match self {
            Law::Chunk { c, late } => last_sample((f / c + 1) * c + late),
            Law::Frame { r } => last_sample(f + 1 + r),
        }
    }

    pub fn parse(s: &str) -> anyhow::Result<Law> {
        let (k, v) = s.split_once(':').ok_or_else(|| anyhow::anyhow!("--release {s}: chunk:C or frame:R"))?;
        let n: usize = v.parse()?;
        match k {
            "chunk" if n > 0 => Ok(Law::Chunk { c: n, late: 0 }),
            "frame" => Ok(Law::Frame { r: n }),
            _ => anyhow::bail!("--release {s}: chunk:C or frame:R"),
        }
    }
}

/// Posteriors made elsewhere, released by `law` as a feed of `piece` samples allows, through the live tracker; frames
/// whose audio ends after `heard_all` samples never come out.
pub fn follow_law(chain: &Chain, logp: &[Row], levels: (&[f32], &[f32]), law: Law, piece: usize, heard_all: usize, display: Display) -> Trace {
    follow_law_with(chain, logp, levels, law, (piece, heard_all, display), |_, _| {})
}

/// `follow_law`, `seen` given each frame's index and the tracker after it.
pub fn follow_law_with(chain: &Chain, logp: &[Row], levels: (&[f32], &[f32]), law: Law, feed: (usize, usize, Display), seen: impl FnMut(usize, &Tracker)) -> Trace {
    follow_law_hooked(chain, logp, levels, law, feed, |_, _, _, _| None, seen)
}

/// `follow_law_with`, `before` given each frame's index, when it comes out (s) and the tracker before it, and
/// returning the row to push in place of the frame's (None: its own; the trace keeps its own).
pub fn follow_law_hooked(
    chain: &Chain,
    logp: &[Row],
    (energy, voice): (&[f32], &[f32]),
    law: Law,
    (piece, heard_all, display): (usize, usize, Display),
    mut before: impl FnMut(usize, f32, &mut Tracker, &Row) -> Option<Row>,
    mut seen: impl FnMut(usize, &Tracker),
) -> Trace {
    let mut follow = Follow::new(chain, piece, display);
    let at = |f: usize| (law.needed(f).div_ceil(piece) * piece).min(heard_all);
    let mut f = 0;
    while f < logp.len() && law.needed(f) <= heard_all {
        let heard = at(f);
        let mut g = f;
        while g < logp.len() && law.needed(g) <= heard_all && at(g) == heard {
            match before(g, heard as f32 / 16000.0, follow.tracker_mut(), &logp[g]) {
                Some(fed) => follow.frame_as(&logp[g], &fed, energy[g], voice[g], heard),
                None => follow.frame(&logp[g], energy[g], voice[g], heard),
            }
            seen(g, follow.tracker());
            g += 1;
        }
        follow.release(heard, law.needed(g - 1));
        f = g;
    }
    follow.trace
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laws_release_a_chunk_together_and_a_frame_alone() {
        let c8 = Law::Chunk { c: 8, late: 0 };
        assert_eq!(c8.needed(0), c8.needed(7));
        assert_eq!(c8.needed(7), 640 * 8 + 720, "chunk end + 45 ms");
        assert_eq!(Law::Chunk { c: 8, late: 1 }.needed(0) - c8.needed(0), 640, "the old gate: 40 ms more");
        assert_eq!(Law::Frame { r: 0 }.needed(7), c8.needed(7), "the last frame of a chunk has no lookahead");
        assert_eq!(Law::Frame { r: 2 }.needed(5), c8.needed(7));
        assert!(matches!(Law::parse("frame:1").unwrap(), Law::Frame { r: 1 }));
        assert!(Law::parse("chunk:0").is_err() && Law::parse("8").is_err());
    }

    /// Peaky frames reading Ya-Sin from 36:2 after a second of silence, released 8 at a time 0.3 s after their audio
    /// (so `qv listen`'s lead is about 0.38 s); frames shown Locked on a word past the filter's best word.
    fn ahead(display: Display, lag: usize) -> Option<usize> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let chain = Chain::new(&qv_text::reference::Reference::load(&p).ok()?);
        let w = chain.loc.iter().position(|&l| l == (36, 2, 1))?;
        let from = chain.word_start[w] as usize;
        let units = &chain.unit[from..from + 150];
        let mut f = Follow::new(&chain, 160, display);
        for k in 0..25 + 2 * units.len() {
            let mut row = [0.002f32.ln(); CLASSES];
            row[0] = 0.95f32.ln();
            if k >= 25 && (k - 25) % 2 == 0 {
                row[units[(k - 25) / 2] as usize] = 0.9f32.ln();
                row[0] = 0.05f32.ln();
            }
            let needed = last_sample(k + 1);
            f.frame(&row, if k < 25 { 0.0 } else { 6.0 }, f32::NAN, needed + lag);
            if k % 8 == 7 {
                f.release(needed + lag, needed);
            }
        }
        let t = f.trace;
        Some(t.shown.iter().zip(&t.best).filter(|(p, b)| p.is_some_and(|p| p.state == qv_track::State::Locked && p.word > **b)).count())
    }

    #[test]
    fn without_the_lead_the_place_shown_never_runs_ahead_of_the_best_path() {
        let Some(off) = ahead(Display::Off, 4800) else { return };
        assert_eq!(off, 0);
        assert_eq!(ahead(Display::Bare, 4800), Some(0));
        assert!(ahead(Display::On, 4800).unwrap() > 0, "the lead does run ahead, so the test can see it");
        let mic = Display::Mic { compute: 0.25, capture: 0.05 };
        assert!(ahead(mic, 0).unwrap() > ahead(Display::On, 0).unwrap(), "a microphone's compute and capture lag lead further");
    }

    #[test]
    fn changes_released_together_make_one_message() {
        let p = |word: u32| Some(Pointer { alts: [0; 6], n_alts: 0, word, loc: (1, 1, word as u16), letter: 0, state: qv_track::State::Locked, confidence: 1.0, speed: 10.0, slid: None });
        let t = Trace { release: vec![100, 100, 100, 200, 300], changed: vec![true, true, false, true, true], shown: vec![p(1), p(2), p(2), p(3), p(4)], ..Trace::default() };
        let words: Vec<(usize, u32)> = t.frame_msgs().iter().map(|m| (m.0, m.1.word)).collect();
        assert_eq!(words, vec![(100, 2), (200, 3), (300, 4)]);
    }

    #[test]
    fn a_front_fed_in_any_pieces_makes_the_same_rows_before_the_level_match() {
        let x: Vec<f32> = (0..16000).map(|i| ((i as f32) * 0.07).sin() * 0.3).collect();
        let (a, b) = (Front::of(&x, 0.0, 160), Front::of(&x, 0.0, 1600));
        assert_eq!(a.rows(), Fbank::num_frames(x.len()));
        assert_eq!((a.rows(), &a.voices), (b.rows(), &b.voices));
    }
}
