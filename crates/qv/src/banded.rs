//! The model `qv listen` runs from a run folder. With `model.bpk` (and config.json, norm.json): a Burn model in chunked
//! steps (`Listener::stream_block`), as always. With `model.qvw` and `banded.json` (`{"r":1,"band":64}`): a banded
//! qv-nn model frame by frame on one thread (`qv_nn::model::stream::Stream`, as `qv nn-stream` runs it), each
//! level-matched fbank row pushed as it is made; frame f comes out with row 4(f+R)+6, once sample `last_sample(f+1+R)`
//! is heard, with `qv nn-post`'s bits: bench-latency's `Law::Frame { r: R }`, the release its `--post-arm` arms are
//! scored at. Frames that come out together are one block, as `follow_law` releases them. `"blank":D` gives the tracker
//! a fixed blank offset of D nats (`Tracker::set_blank_offset`): these models' spikes are less peaky than G-B's, which
//! the tracker was tuned on, most of all on a surah's first phones after the basmala.
use crate::infer::{CLASSES, Listener};
use crate::latency_replay::Row;
use crate::listen::{last_sample, step_ready};
use crate::nn_post::Model;
use anyhow::{Context, Result};
use qv_audio::fbank::N_MELS;
use qv_model::FastStream;
use qv_nn::Cx;
use qv_nn::model::stream::Stream;
use qv_track::Tracker;
use std::path::{Path, PathBuf};

/// `banded.json`: the lookahead R (frames), the attention band the model was trained with, and the tracker's blank offset.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Runtime {
    r: usize,
    band: usize,
    #[serde(default)]
    blank: Option<f32>,
}

/// Frames RoPE's table holds (22 min); later positions have their angles made as they come, with the same bits.
const TABLE: usize = 1 << 15;

pub struct Banded {
    model: &'static Model,
    blank: Option<f32>,
    stream: Stream<'static>,
    /// Fbank rows pushed, from the session's start.
    pushed: usize,
}

pub enum Engine {
    Chunked(Listener, FastStream),
    Banded(Banded),
}

impl Engine {
    /// `chunk`: the chunked model's step (`Listener::set_chunk`); a banded model has none.
    pub fn load(run: &Path, chunk: Option<usize>) -> Result<Engine> {
        let spec = run.join("banded.json");
        if !spec.is_file() {
            let mut l = Listener::load(run, None)?;
            if let Some(c) = chunk {
                l.set_chunk(c)?;
            }
            let s = FastStream::new(l.left);
            return Ok(Engine::Chunked(l, s));
        }
        anyhow::ensure!(chunk.is_none(), "--chunk: {} holds a banded model (banded.json), which releases frame by frame", run.display());
        let rt: Runtime = serde_json::from_slice(&std::fs::read(&spec)?).with_context(|| format!("{}: {{\"r\":R,\"band\":W}}", spec.display()))?;
        let model: &'static Model = Box::leak(Box::new(Model::load(&run.join("model.qvw"), rt.r, rt.band)?));
        anyhow::ensure!(model.net.cfg.classes == CLASSES, "{}: {} classes, not {CLASSES}", run.display(), model.net.cfg.classes);
        let stream = Stream::new(&model.net, &model.ps.data, Cx::serial(), TABLE);
        anyhow::ensure!(rt.blank.is_none_or(|d| d.is_finite() && d >= 0.0), "{}: blank must be a number of nats, 0 or more", spec.display());
        Ok(Engine::Banded(Banded { model, blank: rt.blank, stream, pushed: 0 }))
    }

    /// The level the front end matches the input to: the run's, or `qv nn-post`'s for a banded model.
    pub fn speech_level(&self) -> f32 {
        match self {
            Engine::Chunked(l, _) => l.speech_level,
            Engine::Banded(_) => crate::latency::SPEECH_LEVEL,
        }
    }

    /// The files whose hash keys what `--state` keeps: the weights, and for a banded model its R (sw R0 and R1 share
    /// weights, not posteriors).
    pub fn keys(&self, run: &Path) -> Vec<PathBuf> {
        match self {
            Engine::Chunked(..) => vec![run.join("model.bpk")],
            Engine::Banded(_) => vec![run.join("model.qvw"), run.join("banded.json")],
        }
    }

    /// The banded model's lookahead R.
    pub fn lookahead(&self) -> Option<usize> {
        match self {
            Engine::Chunked(..) => None,
            Engine::Banded(b) => Some(b.model.r),
        }
    }

    /// The run's blank offset (nats), which `set_blank` gives the tracker; None for a chunked model.
    pub fn blank(&self) -> Option<f32> {
        match self {
            Engine::Chunked(..) => None,
            Engine::Banded(b) => b.blank,
        }
    }

    /// The next block of frames from `done` on, if the level-matched rows `feats` (the session's from row 4·`base`) let
    /// it out.
    pub fn next(&mut self, feats: &[f32], base: usize, done: usize) -> Option<Vec<Row>> {
        let rows = 4 * base + feats.len() / N_MELS;
        match self {
            Engine::Chunked(l, s) => step_ready(rows, done, l.chunk).then(|| l.stream_block(feats, done - base, s)),
            Engine::Banded(b) => {
                let mut out = Vec::new();
                while b.pushed < rows {
                    let row = &feats[(b.pushed - 4 * base) * N_MELS..][..N_MELS];
                    b.pushed += 1;
                    out.extend(b.stream.push(&b.model.normalized(row)).iter().map(|v| <Row>::try_from(&v[..]).unwrap()));
                }
                (!out.is_empty()).then_some(out)
            }
        }
    }

    /// The end (exclusive, in samples heard) of the audio the frames up to `done` read.
    pub fn needed(&self, done: usize) -> usize {
        last_sample(done + self.lookahead().unwrap_or(0))
    }
}

/// Gives `tracker` the run's blank offset `d`, unless QV_X_BLANK or QV_X_CAL already set the tracker's (or turned it off).
pub fn set_blank(tracker: &mut Tracker, d: Option<f32>) {
    if let Some(d) = d
        && std::env::var_os("QV_X_BLANK").is_none()
        && std::env::var_os("QV_X_CAL").is_none()
    {
        tracker.set_blank_offset(d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency_replay::{Display, Front, Law, follow_law_hooked};

    #[test]
    fn banded_json_takes_an_optional_blank_offset() {
        let rt = |j: &str| serde_json::from_str::<Runtime>(j).map(|r| (r.r, r.band, r.blank)).ok();
        assert_eq!(rt(r#"{"r":1,"band":64}"#), Some((1, 64, None)));
        assert_eq!(rt(r#"{"r":0,"band":64,"blank":1.5}"#), Some((0, 64, Some(1.5))));
        assert_eq!(rt(r#"{"r":1,"band":64,"cal":1}"#), None);
    }

    #[test]
    fn the_blank_offset_reaches_the_tracker_unless_the_environment_set_one() {
        if std::env::var_os("QV_X_BLANK").is_some() || std::env::var_os("QV_X_CAL").is_some() {
            return;
        }
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        let Ok(r) = qv_text::reference::Reference::load(&p) else { return };
        let mut t = Tracker::new(qv_track::Chain::new(&r), qv_track::Options::default());
        set_blank(&mut t, None);
        assert_eq!(t.calibration(), (0.0, 0.0));
        set_blank(&mut t, Some(1.5));
        assert_eq!(t.calibration(), (1.5, 0.0));
    }

    /// QV_TEST_BANDED=<run folder> and QV_TEST_WAV=<public recording>: the listener's frames, fed as `qv listen --file`
    /// feeds them, against `qv nn-post`'s for the same file, bit for bit; with QV_TEST_MSGS=<file>, the messages of
    /// bench-latency's replay of those posteriors (`Law::Frame`, lead on, the run's blank offset) as `loc state conf t` lines;
    /// with QV_TEST_POST=<.logp>, also against a scored arm's posteriors of the file (`qv nn-post --out`).
    #[test]
    fn the_listeners_frames_are_nn_posts() {
        let (Ok(run), Ok(wav)) = (std::env::var("QV_TEST_BANDED"), std::env::var("QV_TEST_WAV")) else { return };
        let mut e = Engine::load(Path::new(&run), None).unwrap();
        let r = e.lookahead().expect("a banded run");
        let (x, rate) = qv_audio::decode(Box::new(std::fs::File::open(&wav).unwrap())).unwrap();
        let x = qv_audio::resample::to_16k(&x, rate);
        let (mut front, mut got, mut releases) = (Front::new(e.speech_level()), Vec::new(), Vec::new());
        for heard in (crate::mic::PIECE..x.len() + crate::mic::PIECE).step_by(crate::mic::PIECE).map(|n| n.min(x.len())) {
            front.feed(&x[..heard], false);
            while let Some(rows) = e.next(&front.feats, 0, got.len()) {
                got.extend(rows);
                assert!(e.needed(got.len()) <= heard, "frame {} out before its audio", got.len() - 1);
                releases.push(got.len());
            }
        }
        let Engine::Banded(b) = &e else { unreachable!() };
        let feats = Front::of(&x, crate::latency::SPEECH_LEVEL, 160).feats;
        let want = b.model.posteriors(&Cx::serial(), &feats);
        let n = (0..want.len()).take_while(|&f| last_sample(f + 1 + r) <= x.len()).count();
        assert_eq!(got.len(), n, "every frame whose audio was heard, and no other");
        let same = got.iter().zip(&want).filter(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)).count();
        println!("{run} R={r} on {wav}: {same}/{n} frames bit-identical to nn-post, {} releases", releases.len());
        assert_eq!(same, n);
        if let Ok(p) = std::env::var("QV_TEST_POST") {
            let scored = crate::latency::read_logp(Path::new(&p)).unwrap();
            let same = got.iter().zip(&scored).filter(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)).count();
            println!("against {p} ({} frames): {same}/{n} bit-identical", scored.len());
            assert_eq!(same, n);
        }
        let Ok(out) = std::env::var("QV_TEST_MSGS") else { return };
        let chain = qv_track::Chain::new(&qv_text::reference::Reference::load(Path::new(&std::env::var("QV_TEST_REF").unwrap_or("../../data/ref.json".into()))).unwrap());
        let (en, vo) = Front::of(&x, crate::latency::SPEECH_LEVEL, 160).levels(want.len());
        let blank = |f: usize, _: f32, tk: &mut qv_track::Tracker, _: &Row| {
            if f == 0 {
                set_blank(tk, e.blank());
            }
            None
        };
        let t = follow_law_hooked(&chain, &want, (&en, &vo), Law::Frame { r }, (160, x.len(), Display::On), blank, |_, _| {});
        let line = |(at, p): &(usize, qv_track::Pointer)| {
            let done = t.release.partition_point(|r| r <= at);
            format!("{}:{}:{} {:?} {:.3} {:.2}\n", p.loc.0, p.loc.1, p.loc.2, p.state, p.confidence, done as f32 * qv_track::FRAME_SECS)
        };
        std::fs::write(out, t.msgs.iter().map(line).collect::<String>()).unwrap();
    }
}
