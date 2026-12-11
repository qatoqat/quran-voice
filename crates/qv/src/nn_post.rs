//! `qv nn-post`: posteriors of a banded qv-nn model at lookahead R on the onset set, as `qv bench-latency
//! --post-dir DIR --release frame:R` reads them, and the in-process provider bench_feed's QV_BENCH_NN uses.
//! Frame f reads fbank rows up to `last_row(f, R)` = 4(f+R)+6 and nothing later (qv-nn's horizon tests), so
//! it comes out at 40(f+R)+85 ms, which is `Law::Frame { r: R }`; `--check` re-proves that on the real input.
use crate::latency_replay::{Front, Row};
use crate::latency_items::{Item, Kind, items};
use crate::latency_truth::onset_set;
use crate::nn_train::norm_of;
use anyhow::{Context, Result};
use qv_audio::fbank::N_MELS;
use qv_nn::model::window::forward_windows;
use qv_nn::model::{Drop, MaskCfg, Net, State, last_row, train::load};
use qv_nn::ops::unet::Up;
use qv_nn::{Checkpoint, Cx, ParamSet, Pool, Seg};
use qv_text::reference::Reference;
use qv_track::Chain;
use std::path::PathBuf;

/// A banded model at one lookahead, its weights and normalization.
pub struct Model {
    pub net: Net,
    pub ps: ParamSet,
    pub norm: (Vec<f32>, Vec<f32>),
    pub r: usize,
}

impl Model {
    pub fn load(weights: &std::path::Path, r: usize, band: usize) -> Result<Model> {
        let ck = Checkpoint::load(weights).with_context(|| weights.display().to_string())?;
        let norm = norm_of(&ck)?;
        let (mut net, ps) = load(&ck, None)?;
        let at = net.cfg.n_outer + net.cfg.n_inner;
        (net.cfg.mask, net.cfg.up) = (MaskCfg::Band { w: band, r, at }, Up::Shifted);
        Ok(Model { net, ps, norm, r })
    }

    pub(crate) fn normalized(&self, feats: &[f32]) -> Vec<f32> {
        feats.chunks(N_MELS).flat_map(|r| r.iter().enumerate().map(|(i, v)| (v - self.norm.0[i]) / self.norm.1[i])).collect()
    }

    /// Log-probs of `feats` (level-matched fbank rows): the whole-recording forward's bits, made in windows
    /// of HOP frames (`forward_windows`) so a long recording fits in memory.
    pub fn posteriors(&self, cx: &Cx, feats: &[f32]) -> Vec<Row> {
        rows(&forward_windows(&self.net, cx, &self.ps.data, &self.normalized(feats), HOP))
    }

    /// One forward over the whole recording.
    pub(crate) fn whole(&self, cx: &Cx, feats: &[f32]) -> Vec<Row> {
        let x = self.normalized(feats);
        let mut st = State::eval();
        self.net.forward(cx, &self.ps.data, &x, &[Seg { start: 0, len: x.len() / N_MELS }], Drop::OFF, &mut st);
        rows(&st.lp)
    }
}

const HOP: usize = 1024;

fn rows(lp: &[f32]) -> Vec<Row> {
    lp.as_chunks::<{ crate::infer::CLASSES }>().0.to_vec()
}

#[derive(clap::Args)]
pub struct NnPostArgs {
    /// Weights (.qvw with norm.mean/norm.std): `qv export-weights`' or a `qv nn-train` checkpoint.
    #[arg(long)]
    pub weights: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub r: usize,
    #[arg(long, default_value_t = 64)]
    pub band: usize,
    /// <dir>/<recording>.logp per onset-set recording, <dir>/<set>/<item>.logp per long, amateur and jumps item
    /// (bench-latency --matrix's names, '/' as '_').
    #[arg(long)]
    pub out: PathBuf,
    /// Of onset, long (data/{test2,test3,fresh}), amateur, jumps (`qv jumps-gen`'s), amateur2 and jumps2 (and their dev-).
    #[arg(long, value_delimiter = ',', default_value = "onset")]
    pub sets: Vec<String>,
    /// Amateur readings per test shard (bench-latency --matrix's --amateur).
    #[arg(long, default_value_t = 40)]
    pub amateur: usize,
    #[arg(long, default_value_t = 6)]
    pub threads: usize,
    /// Frames of the first recording re-made from the rows up to their horizon alone (and with every later row
    /// replaced), which must keep their bits.
    #[arg(long, default_value_t = 0)]
    pub check: usize,
    #[arg(long, default_value = "data/ref.json")]
    pub reference: PathBuf,
}

/// Frames among `frames` whose bits change when the rows after their horizon are cut or replaced.
fn leaks(m: &Model, cx: &Cx, feats: &[f32], full: &[Row], frames: &[usize]) -> Vec<usize> {
    let rows = feats.len() / N_MELS;
    frames
        .iter()
        .copied()
        .filter(|&f| {
            let end = (last_row(f, m.r) + 1).min(rows);
            let cut = m.posteriors(cx, &feats[..end * N_MELS]);
            let mut y = feats.to_vec();
            y[end * N_MELS..].iter_mut().enumerate().for_each(|(i, v)| *v = -8.0 + (i % 7) as f32);
            let swapped = m.posteriors(cx, &y);
            let bits = |r: &Row| r.map(f32::to_bits);
            bits(&cut[f]) != bits(&full[f]) || bits(&swapped[f]) != bits(&full[f])
        })
        .collect()
}

/// An item's samples, or the item to read them from when its turn comes.
enum Audio<'a> {
    Have(Vec<f32>),
    Of(&'a Item),
}

pub fn run(a: NnPostArgs) -> Result<()> {
    let m = Model::load(&a.weights, a.r, a.band)?;
    let pool = Pool::new(a.threads);
    let cx = Cx::new(Some(&pool));
    let r = Reference::load(&a.reference)?;
    let recs = if a.sets.iter().any(|s| s == "onset") { onset_set(&r)? } else { vec![] };
    let rest: Vec<String> = a.sets.iter().filter(|s| *s != "onset").cloned().collect();
    let items = if rest.is_empty() { vec![] } else { items(&r, &Chain::new(&r), vec![], (a.amateur, 3), &rest)? };
    let mut jobs: Vec<(PathBuf, String, Audio)> = recs.into_iter().map(|rec| (a.out.clone(), rec.name, Audio::Have(rec.samples))).collect();
    for it in &items {
        let set = match it.kind {
            Kind::Long => "long",
            Kind::Jump => "jumps",
            Kind::Amateur2 => "amateur2",
            Kind::Jump2 => "jumps2",
            _ => "amateur",
        };
        jobs.push((a.out.join(set), it.name.replace('/', "_"), Audio::Of(it)));
    }
    let (mut secs_all, mut audio_all, n_jobs) = (0.0, 0.0, jobs.len());
    for (i, (dir, name, src)) in jobs.into_iter().enumerate() {
        let samples = match src {
            Audio::Have(s) => s,
            Audio::Of(it) => it.samples()?,
        };
        std::fs::create_dir_all(&dir)?;
        let name = &name;
        let feats = Front::of(&samples, crate::latency::SPEECH_LEVEL, 160).feats;
        let t = std::time::Instant::now();
        let lp = m.posteriors(&cx, &feats);
        let (secs, audio) = (t.elapsed().as_secs_f64(), samples.len() as f64 / 16000.0);
        (secs_all, audio_all) = (secs_all + secs, audio_all + audio);
        let bytes: Vec<u8> = lp.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.logp")), bytes)?;
        if i < 7 || i + 1 == n_jobs {
            println!("{name}: {} rows -> {} frames, {:.1} model ms per s of audio", feats.len() / N_MELS, lp.len(), 1e3 * secs / audio);
        }
        if i == 0 && a.check > 0 {
            let n = lp.len();
            let frames: Vec<usize> = (0..a.check).map(|k| k * (n - 1) / (a.check - 1).max(1)).collect();
            let same = m.whole(&cx, &feats).iter().zip(&lp).all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits));
            println!("{}: {HOP}-frame windows vs one whole forward: {}", name, if same { "bit-identical" } else { "DIFFERENT" });
            anyhow::ensure!(same, "windows differ from the whole forward");
            let bad = leaks(&m, &cx, &feats, &lp, &frames);
            println!("horizon check on {}: {} frames re-made from rows <= 4(f+{})+6 alone and with later rows replaced; {} changed {bad:?}", name, frames.len(), a.r, bad.len());
            anyhow::ensure!(bad.is_empty(), "frames {bad:?} read past their horizon");
        }
    }
    println!("{} items, {:.1} min of audio, {:.2} model ms per s of audio", n_jobs, audio_all / 60.0, 1e3 * secs_all / audio_all.max(1e-9));
    std::fs::write(a.out.join("release.txt"), format!("frame:{} (frame f out at 40(f+{})+85 ms; rows <= 4(f+{})+6) from {}\n", a.r, a.r, a.r, a.weights.display()))?;
    println!("-> {} (qv bench-latency --post-dir {} --release frame:{})", a.out.display(), a.out.display(), a.r);
    Ok(())
}
