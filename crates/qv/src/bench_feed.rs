//! How the legacy benches (bench, bench-amateur, bench-drift, bench-slides, eval-pointer) feed their tracker, for the
//! latency arms of the precision gate. Off by default: posteriors from `Listener::run` at QV_CHUNK, no display lead,
//! one message per block, as before.
//! - QV_BENCH_SLIDE=R: the sliding-end proxy (`latency_phase::sliding`) at lookahead R over QV_CHUNK's grids, each
//!   frame released on its own R frames after it ends.
//! - QV_BENCH_MSG=frame: a message at every frame whose place changed, delivered at its frame's release.
//! - QV_BENCH_HYBRID=<run>: EXPLORATORY, `latency_hybrid`'s arm: after a 240 ms pause the chunk-4 sliding proxy at R=3
//!   (that run's) for 12 frames, each released on its own 3 frames after it ends, QV_CHUNK's blocks otherwise.
//! - QV_BENCH_NN=<weights.qvw>:R: a banded qv-nn model's posteriors at lookahead R (`nn_post`), each frame
//!   released on its own R frames after it ends.
//! - QV_BENCH_LEAD=W: `qv listen`'s display lead: from 0.2 s, at each release the wait W (s; 0 with the exact gate,
//!   0.04 with the old one) smoothed into the latency, plus the spike delay.
use crate::infer::{Listener, Posteriors};
use crate::latency_replay::{Law, Row};
use crate::listen::SPIKE_DELAY;
use qv_track::{Options, Tracker};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Feed {
    pub slide: Option<usize>,
    pub per_frame: bool,
    pub lead: Option<f32>,
    pub hybrid: bool,
    /// QV_BENCH_NN's lookahead.
    pub nn: Option<usize>,
    /// The hybrid's frame whose audio releases each frame (`posteriors` sets it).
    due: Vec<usize>,
}

/// QV_BENCH_HYBRID's fast stream: its run at chunk 4, loaded once.
static FAST: std::sync::OnceLock<Listener> = std::sync::OnceLock::new();
/// QV_BENCH_NN's model, loaded once.
static NN: std::sync::OnceLock<crate::nn_post::Model> = std::sync::OnceLock::new();

fn nn_spec() -> Option<(String, usize)> {
    let v = std::env::var("QV_BENCH_NN").ok().filter(|v| !v.is_empty())?;
    let (path, r) = v.rsplit_once(':').expect("QV_BENCH_NN=<weights.qvw>:R");
    Some((path.to_string(), r.parse().expect("QV_BENCH_NN=<weights.qvw>:R")))
}

/// QV_BENCH_NN's model and lookahead, if set.
pub fn nn_model() -> Option<&'static crate::nn_post::Model> {
    let (path, r) = nn_spec()?;
    Some(NN.get_or_init(|| crate::nn_post::Model::load(std::path::Path::new(&path), r, 64).expect("QV_BENCH_NN weights")))
}

impl Feed {
    pub fn from_env() -> Feed {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        Feed {
            slide: var("QV_BENCH_SLIDE").map(|v| v.parse().expect("QV_BENCH_SLIDE=R")),
            per_frame: var("QV_BENCH_MSG").is_some_and(|v| v == "frame"),
            lead: var("QV_BENCH_LEAD").map(|v| v.parse().expect("QV_BENCH_LEAD=wait in s")),
            hybrid: var("QV_BENCH_HYBRID").is_some(),
            nn: nn_spec().map(|s| s.1),
            due: Vec::new(),
        }
    }

    /// The posteriors the arm's tracker reads: the sliding proxy's, or the hybrid's (which also sets its releases).
    pub fn posteriors(&mut self, l: &Listener, feats: &[f32]) -> Posteriors {
        let mut post = l.run(feats);
        if let Some(m) = self.nn.and(nn_model()) {
            let lp = m.posteriors(&qv_nn::Cx::serial(), feats);
            assert_eq!(lp.len(), post.logp.len(), "QV_BENCH_NN frames");
            post.logp = lp;
        }
        if let Some(r) = self.slide {
            assert!(r < l.chunk, "QV_BENCH_SLIDE={r}: lookahead below the chunk ({})", l.chunk);
            let grid = crate::latency_phase::sliding(l, feats, 1).swap_remove(r);
            let n = grid.len().min(post.logp.len());
            post.logp[..n].copy_from_slice(&grid[..n]);
        }
        if self.hybrid {
            self.due = hybrid(feats, &mut post.logp, l.chunk);
        }
        post
    }

    /// The tracker's options: `base`, starting from `qv listen`'s 0.2 s lead when the lead is on.
    pub fn options(&self, base: Options) -> Options {
        match self.lead {
            Some(_) => Options { lead_secs: 0.2, ..base },
            None => base,
        }
    }

    /// The frame whose audio releases frame `f`.
    pub fn due(&self, f: usize, chunk: usize) -> usize {
        match (self.slide.or(self.nn), self.due.get(f)) {
            (_, Some(&d)) => d,
            (Some(r), None) => f + r,
            (None, None) => f / chunk * chunk + chunk - 1,
        }
    }

    /// Frame `f` is the last of those released together.
    fn ends(&self, f: usize, chunk: usize) -> bool {
        self.due(f, chunk) != self.due(f + 1, chunk)
    }

    /// Whether a message is made after frame `f`: at every release, or at every frame with QV_BENCH_MSG=frame.
    pub fn emits(&self, f: usize, chunk: usize) -> bool {
        self.per_frame || self.ends(f, chunk)
    }
}

/// QV_BENCH_HYBRID's posteriors over `logp` (the blocks'), and the frame whose audio releases each frame.
pub fn hybrid(feats: &[f32], logp: &mut [Row], chunk: usize) -> Vec<usize> {
    let fast = FAST.get_or_init(|| {
        let mut f = Listener::load(std::path::Path::new(&std::env::var("QV_BENCH_HYBRID").unwrap()), None).expect("QV_BENCH_HYBRID run");
        f.set_chunk(4).unwrap();
        f
    });
    let grid = crate::latency_phase::sliding(fast, feats, 1).swap_remove(3);
    let n = grid.len().min(logp.len());
    let blank: Vec<bool> = grid[..n].iter().map(|row| row[0].exp() > 0.9).collect();
    let mut last = 0;
    let law = Law::Chunk { c: chunk, late: 0 };
    let schedule = crate::latency_hybrid::schedule(&blank, n, law, Law::Frame { r: 3 }, 3);
    schedule
        .into_iter()
        .enumerate()
        .map(|(f, (quick, _))| {
            if quick {
                logp[f] = grid[f];
            }
            last = last.max(if quick { f + 3 } else { f / chunk * chunk + chunk - 1 });
            last
        })
        .collect()
}

/// The display lead as `qv listen` keeps it (`latency_replay::Follow::release`).
pub struct Lead {
    feed: Feed,
    chunk: usize,
    latency: f32,
}

impl Lead {
    pub fn new(feed: &Feed, chunk: usize) -> Lead {
        Lead { feed: feed.clone(), chunk, latency: 0.25 }
    }

    /// The lead after frame `f`, when `f` ends a release.
    fn tick(&mut self, f: usize) -> Option<f32> {
        let w = self.feed.lead.filter(|_| self.feed.ends(f, self.chunk))?;
        self.latency += (w - self.latency) * 0.2;
        Some(self.latency + SPIKE_DELAY)
    }

    /// After frame `f` was pushed.
    pub fn after(&mut self, f: usize, tracker: &mut Tracker) {
        if let Some(secs) = self.tick(f) {
            tracker.set_lead(secs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_messages_are_due_at_the_chunk_end_and_sliding_ones_r_frames_late() {
        let block = Feed::default();
        assert_eq!((block.due(0, 8), block.due(7, 8), block.due(8, 8)), (7, 7, 15));
        assert!(!block.emits(6, 8) && block.emits(7, 8) && block.emits(3, 4));
        let per = Feed { per_frame: true, ..Feed::default() };
        assert!(per.emits(0, 8) && per.due(0, 8) == 7);
        let s = Feed { slide: Some(3), per_frame: true, ..Feed::default() };
        assert_eq!(s.due(10, 4), 13);
        assert!(s.ends(10, 4) && s.ends(11, 4));
        let h = Feed { hybrid: true, due: vec![7, 7, 5 + 3, 9, 15, 15], ..Feed::default() };
        assert!(!h.emits(0, 8) && h.emits(1, 8) && h.emits(2, 8) && h.emits(3, 8) && !h.emits(4, 8), "a fast stretch releases frame by frame");
    }

    #[test]
    fn the_lead_settles_on_the_wait_plus_the_spike_delay() {
        let mut old = Lead::new(&Feed { lead: Some(0.04), ..Feed::default() }, 8);
        assert_eq!(old.tick(0), None);
        assert!((old.tick(7).unwrap() - (0.25 + (0.04 - 0.25) * 0.2 + SPIKE_DELAY)).abs() < 1e-6);
        let last = (8..400).filter_map(|f| old.tick(f)).last().unwrap();
        assert!((last - 0.12).abs() < 1e-3, "{last}");
        let mut sliding = Lead::new(&Feed { slide: Some(1), lead: Some(0.0), ..Feed::default() }, 8);
        assert!(sliding.tick(0).is_some() && sliding.tick(1).is_some());
        assert!(Lead::new(&Feed::default(), 8).tick(7).is_none());
        assert_eq!(Feed::default().options(Options::default()).lead_secs, 0.0);
        assert_eq!(Feed { lead: Some(0.0), ..Feed::default() }.options(Options::default()).lead_secs, 0.2);
    }
}
