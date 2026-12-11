//! `qv bench-per-pro`: the unit error rate (PER) of correct professional recitation by readers the models never
//! trained on (docs/latency/per-pro.md). Each file is decoded whole (per-ayah EveryAyah files, and whole long-form
//! recordings, never cut), level-matched as `bench-per` scores its dev shards (`data::match_shift`), greedy CTC per
//! arm, against the trainer's targets (`Reference::span_units`: each ayah opened after a pause and ended in its pause
//! form, repeats merged), aligned by `per_align`. Counts per file go to --counts; `per_pro_report` makes the report.
use crate::infer::Listener;
use crate::latency_replay::Row;
use crate::nn_post::Model;
use crate::per_align::{align, length_merged};
use crate::per_muaalem::{self as mu, MuRef};
use crate::per_pro_report::{self as report, Kind, Rec};
pub(crate) use crate::per_pro_sets::{Clip, ayah_clips, long_clips};
use crate::train::greedy;
use anyhow::{Context, Result, bail};
use qv_audio::fbank::{Fbank, N_MELS};
use qv_nn::Cx;
use qv_nn::model::MaskCfg;
use qv_nn::ops::unet::Up;
use qv_text::reference::Reference;
use qv_text::units;
use rayon::prelude::*;
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct ProArgs {
    /// NAME=listener:RUNDIR (the listener's chunked steps, bench-per's "c8 block"), NAME=band:W.qvw:R (a frame-sync
    /// qv-nn model at lookahead R, as nn-post and QV_BENCH_NN run it), NAME=wide:W.qvw[:UP] (one whole offline forward,
    /// two-sided mask wide:64:31, upsample UP = aligned (default; the O-gbwide oracle's decode) or shifted) or
    /// NAME=full:W.qvw[:UP] (every frame hears the whole file; short files only), NAME=muaalem:DIR (another system's
    /// greedy muaalem-v3_2 phonemes, DIR/<set>/<reader>/<file>.mu, mapped by `per_muaalem`: tilawa) or
    /// NAME=muaalem-ref:REF.json (tilawa's reference for the file's ayahs, mapped: how far the references differ). Repeatable.
    #[arg(long = "arm")]
    arms: Vec<String>,
    /// A per-ayah folder (data/bench/cache/<reader>) of SSSAAA.<ext> files; the folder names the reader. Repeatable.
    #[arg(long)]
    ayah: Vec<PathBuf>,
    /// A long-form set root (data/test2): <reader>/<NNN>.wav, each with the .json whose verses name the ayahs it covers.
    #[arg(long)]
    long: Vec<PathBuf>,
    #[arg(long, default_value = "data/ref.json")]
    reference: PathBuf,
    /// Per-file counts written here (TSV).
    #[arg(long)]
    counts: Option<PathBuf>,
    /// Report saved --counts instead of decoding.
    #[arg(long)]
    from: Option<PathBuf>,
    /// Readers (folder names) or reader/file stems left out of the report.
    #[arg(long, value_delimiter = ',')]
    drop: Vec<String>,
    /// Score against this muaalem reference (tilawa's assets/ref-v2.json), mapped onto our units, instead of ours.
    #[arg(long)]
    muaalem_ref: Option<PathBuf>,
    /// With --muaalem-ref and only muaalem arms: score tilawa's own tokens, unmapped and unmerged (its native PER).
    #[arg(long, requires = "muaalem_ref")]
    native: bool,
    /// Each arm's greedy hypothesis written here, DIR/<arm>/<set>/<reader>/<file>.txt (unit names), and the reference
    /// it was scored against at DIR/_reference/..., for audits.
    #[arg(long)]
    hyps: Option<PathBuf>,
    /// Every n-th file per folder (smoke runs).
    #[arg(long, default_value_t = 1)]
    every: usize,
}

/// gb's offline context (O-gbwide): 64 frames back, 31 ahead in every block.
const WIDE: MaskCfg = MaskCfg::Wide { w: 64, r: 31 };

enum Hear {
    Listener(Box<Listener>),
    Band(Model),
    Offline(Model),
    Muaalem(PathBuf),
    MuaalemRef(MuRef),
}

struct Arm {
    name: String,
    hear: Hear,
}

impl Arm {
    fn parse(spec: &str) -> Result<Arm> {
        let (name, how) = spec.split_once('=').with_context(|| format!("--arm {spec:?}: NAME=SPEC"))?;
        let f: Vec<&str> = how.split(':').collect();
        let hear = match f.as_slice() {
            ["listener", run] => Hear::Listener(Box::new(Listener::load(Path::new(run), None)?)),
            ["band", w, r] => Hear::Band(Model::load(Path::new(w), r.parse()?, 64)?),
            [mask @ ("wide" | "full"), w, up @ ..] if up.len() <= 1 => {
                let mut m = Model::load(Path::new(w), 0, 64)?;
                m.net.cfg.mask = if *mask == "wide" { WIDE } else { MaskCfg::Full };
                m.net.cfg.up = match up.first().copied().unwrap_or("aligned") {
                    "aligned" => Up::Aligned,
                    "shifted" => Up::Shifted,
                    u => bail!("--arm {spec:?}: upsample {u:?} is aligned or shifted"),
                };
                Hear::Offline(m)
            }
            ["muaalem", dir] => Hear::Muaalem(PathBuf::from(dir)),
            ["muaalem-ref", p] => Hear::MuaalemRef(MuRef::load(Path::new(p))?),
            _ => bail!("--arm {spec:?}: listener:RUNDIR, band:W.qvw:R, wide:W.qvw[:UP], full:W.qvw[:UP], muaalem:DIR or muaalem-ref:REF"),
        };
        Ok(Arm { name: name.to_string(), hear })
    }

    fn describe(&self) -> String {
        match &self.hear {
            Hear::Listener(l) => format!("{}: listener chunked steps, chunk {}", self.name, l.chunk),
            Hear::Band(m) => format!("{}: frame-sync band 64, R={}", self.name, m.r),
            Hear::Offline(m) => format!("{}: offline whole forward, {:?} {:?} (an oracle: not causal)", self.name, m.net.cfg.mask, m.net.cfg.up),
            Hear::Muaalem(d) => format!("{}: muaalem phonemes from {}", self.name, d.display()),
            Hear::MuaalemRef(_) => format!("{}: the muaalem reference as a hypothesis", self.name),
        }
    }

    /// Posteriors of a model arm, or None for an arm that does not hear audio.
    fn posteriors(&self, feats: &[f32]) -> Option<Vec<Row>> {
        Some(match &self.hear {
            Hear::Listener(l) => l.run(feats).logp,
            Hear::Band(m) => m.posteriors(&Cx::serial(), feats),
            Hear::Offline(m) => m.whole(&Cx::serial(), feats),
            Hear::Muaalem(_) | Hear::MuaalemRef(_) => return None,
        })
    }

    /// An arm's hypothesis without audio: the dumped phonemes, or the muaalem reference, in `inv`'s tokens.
    fn given(&self, c: &Clip, inv: Inv) -> Result<Vec<u8>> {
        let text = match &self.hear {
            Hear::Muaalem(d) => {
                let p = d.join(&c.set).join(&c.reader).join(format!("{}.mu", c.file));
                std::fs::read_to_string(&p).with_context(|| p.display().to_string())?
            }
            Hear::MuaalemRef(m) => m.span(c.span.0, c.span.1, c.span.2).with_context(|| format!("{:?} is not in the muaalem reference", c.span))?,
            _ => bail!("{} hears audio", self.name),
        };
        if inv == Inv::Native { mu::native(text.trim()) } else { mu::units(text.trim()) }
    }
}

/// The token inventory a run scores in: ours, or (--native) tilawa's own.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Inv {
    Units,
    Native,
}

/// Fbank rows of 16 kHz audio, shifted as bench-per's shards are (`Corpus::normalized`'s level match, which is
/// `Listener::match_level`'s): the louder half of frames to the training level.
pub(crate) fn level_matched(mut f: Vec<f32>) -> Vec<f32> {
    let shift = crate::data::match_shift(f.chunks(N_MELS).map(|r| r.iter().sum::<f32>() / N_MELS as f32).collect());
    f.iter_mut().for_each(|v| *v += shift);
    f
}

/// One arm's record of one clip from its greedy hypothesis, in `inv`'s tokens; tilawa's own tokens have no
/// length-merged variant (it is the headline there).
pub(crate) fn score(arm: &str, c: &Clip, secs: f64, hyp: &[u8], inv: Inv) -> Rec {
    let long = c.kind == Kind::Long;
    let (s, f) = (align(hyp, &c.units, false), align(hyp, &c.units, true));
    let head = if long { &f } else { &s };
    let (merged, mu) = match inv {
        Inv::Units => {
            let mu = length_merged(&c.units);
            (align(&length_merged(hyp), &mu, long).errors(), mu)
        }
        Inv::Native => (head.errors(), c.units.clone()),
    };
    let nm = |x: u8| if inv == Inv::Native { mu::name(x) } else { units::name(x).to_string() };
    let names = |u: &[u8]| u.iter().map(|&x| nm(x)).collect::<Vec<_>>().join(" ");
    let subs = head.subs.iter().map(|&(a, b)| format!("{}>{}", nm(a), nm(b))).collect::<Vec<_>>().join(" ");
    Rec {
        arm: arm.to_string(),
        kind: c.kind,
        set: c.set.clone(),
        reader: c.reader.clone(),
        file: c.file.clone(),
        secs,
        units: c.units.len(),
        words: c.words,
        strict: [s.sub, s.del, s.ins],
        free: [f.sub, f.del, f.ins, f.freed],
        merged: [merged, mu.len()],
        hyp: hyp.len(),
        ops: [subs, names(&head.dels), names(&head.inss)],
    }
}

/// One sequence as names, at DIR/<set>/<reader>/<file>.txt.
fn dump(d: &Path, c: &Clip, u: &[u8], inv: Inv) -> Result<()> {
    let dir = d.join(&c.set).join(&c.reader);
    std::fs::create_dir_all(&dir)?;
    let text: Vec<String> = u.iter().map(|&x| if inv == Inv::Native { mu::name(x) } else { units::name(x).to_string() }).collect();
    Ok(std::fs::write(dir.join(format!("{}.txt", c.file)), text.join(" ") + "\n")?)
}

fn decode(arms: &[Arm], c: &Clip, inv: Inv, hyps: Option<&Path>) -> Result<Vec<Rec>> {
    let x = qv_audio::decode_file_16k(&c.path).with_context(|| c.path.display().to_string())?;
    let secs = x.len() as f64 / 16000.0;
    let hears = arms.iter().any(|a| !matches!(a.hear, Hear::Muaalem(_) | Hear::MuaalemRef(_)));
    let feats = if hears { level_matched(Fbank::new().compute(&x)) } else { Vec::new() };
    let recs = arms
        .iter()
        .map(|a| {
            let hyp = match a.posteriors(&feats) {
                Some(p) => greedy(&p.iter().flatten().copied().collect::<Vec<f32>>(), p.len(), crate::infer::CLASSES),
                None => a.given(c, inv)?,
            };
            if let Some(d) = hyps {
                dump(&d.join(&a.name), c, &hyp, inv)?;
            }
            Ok(score(&a.name, c, secs, &hyp, inv))
        })
        .collect::<Result<_>>()?;
    if let Some(d) = hyps {
        dump(&d.join("_reference"), c, &c.units, inv)?;
    }
    eprintln!("{}/{}/{} {secs:.1} s", c.set, c.reader, c.file);
    Ok(recs)
}

pub fn run(a: ProArgs) -> Result<()> {
    let recs = if let Some(from) = &a.from {
        report::read(from)?
    } else {
        let r = Reference::load(&a.reference)?;
        let arms: Vec<Arm> = a.arms.iter().map(|s| Arm::parse(s)).collect::<Result<_>>()?;
        anyhow::ensure!(!arms.is_empty(), "no --arm");
        let mut clips = Vec::new();
        for d in &a.ayah {
            clips.extend(ayah_clips(d, &r, a.every)?);
        }
        for d in &a.long {
            clips.extend(long_clips(d, &r, a.every)?);
        }
        anyhow::ensure!(!clips.is_empty(), "no files (--ayah, --long)");
        let inv = if a.native { Inv::Native } else { Inv::Units };
        if a.native {
            anyhow::ensure!(arms.iter().all(|x| matches!(x.hear, Hear::Muaalem(_) | Hear::MuaalemRef(_))), "--native scores muaalem arms only");
        }
        if let Some(p) = &a.muaalem_ref {
            let m = MuRef::load(p)?;
            for c in &mut clips {
                let text = m.span(c.span.0, c.span.1, c.span.2).with_context(|| format!("{:?} is not in {}", c.span, p.display()))?;
                c.units = if a.native { mu::native(&text)? } else { mu::units(&text)? };
            }
            println!("reference: {}, {}", p.display(), if a.native { "tilawa's own tokens, unmapped" } else { "mapped onto our units (per_muaalem)" });
        }
        for arm in &arms {
            println!("arm {}", arm.describe());
        }
        let per: Vec<Vec<Rec>> = clips.par_iter().map(|c| decode(&arms, c, inv, a.hyps.as_deref())).collect::<Result<_>>()?;
        let mut recs: Vec<Rec> = (0..arms.len()).flat_map(|k| per.iter().map(move |v| v[k].clone())).collect();
        recs.sort_by(|x, y| (arms.iter().position(|a| a.name == x.arm), &x.set, &x.reader, &x.file).cmp(&(arms.iter().position(|a| a.name == y.arm), &y.set, &y.reader, &y.file)));
        if let Some(p) = &a.counts {
            report::write(p, &recs)?;
        }
        recs
    };
    print!("{}", report::report(&recs, &a.drop));
    Ok(())
}

#[cfg(test)]
#[path = "bench_per_pro_tests.rs"]
mod tests;
