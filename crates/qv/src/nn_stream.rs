//! `qv nn-stream`: a banded qv-nn model run as a listener runs it, one 10 ms fbank row at a time on one thread
//! (`qv_nn::model::stream`, t = 1 per 40 ms frame), over the onset set: model CPU per second of audio and per step,
//! each frame's release row, and every frame's bits against `qv nn-post`'s windowed forward (`--post-dir`).
use crate::latency_phase::cpu_ns;
use crate::latency_replay::Front;
use crate::latency_truth::onset_set;
use crate::nn_post::Model;
use anyhow::Result;
use qv_audio::fbank::N_MELS;
use qv_nn::Cx;
use qv_nn::model::last_row;
use qv_nn::model::stream::Stream;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct NnStreamArgs {
    #[arg(long)]
    weights: PathBuf,
    #[arg(long, default_value_t = 1)]
    r: usize,
    #[arg(long, default_value_t = 64)]
    band: usize,
    /// `qv nn-post`'s output for the same weights and R: every streamed frame must keep its bits.
    #[arg(long)]
    post_dir: Option<PathBuf>,
    #[arg(long, default_value = "data/ref.json")]
    reference: PathBuf,
}

fn q(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(((v.len() as f64 * p) as usize).min(v.len().saturating_sub(1))).copied().unwrap_or(f64::NAN)
}

pub fn run(a: NnStreamArgs) -> Result<()> {
    let m = Model::load(&a.weights, a.r, a.band)?;
    let r = qv_text::reference::Reference::load(&a.reference)?;
    let (mut cpu, mut wall, mut audio, mut frames) = (0u64, 0f64, 0f64, 0usize);
    let (mut steps, mut inner, mut outer): (Vec<f64>, Vec<f64>, Vec<f64>) = (vec![], vec![], vec![]);
    let (mut same, mut late) = (0usize, 0usize);
    for rec in onset_set(&r)? {
        let x = m.normalized(&Front::of(&rec.samples, crate::latency::SPEECH_LEVEL, 160).feats);
        let want = a.post_dir.as_ref().map(|d| crate::latency::read_logp(&d.join(format!("{}.logp", rec.name)))).transpose()?;
        let mut s = Stream::new(&m.net, &m.ps.data, Cx::serial(), x.len() / N_MELS);
        let mut got: Vec<Vec<f32>> = Vec::new();
        let (c0, w0) = (cpu_ns(), std::time::Instant::now());
        for (i, row) in x.as_chunks::<N_MELS>().0.iter().enumerate() {
            let t = std::time::Instant::now();
            let out = s.push(row);
            if !out.is_empty() {
                let ms = t.elapsed().as_secs_f64() * 1e3;
                steps.push(ms);
                if (got.len() + a.r) % 2 == 1 { inner.push(ms) } else { outer.push(ms) }
                late += usize::from(i != last_row(got.len(), a.r));
            }
            got.extend(out);
        }
        got.extend(s.finish_all());
        cpu += cpu_ns() - c0;
        wall += w0.elapsed().as_secs_f64();
        let secs = rec.samples.len() as f64 / 16000.0;
        audio += secs;
        frames += got.len();
        if let Some(w) = &want {
            anyhow::ensure!(w.len() == got.len(), "{}: {} frames streamed, {} in --post-dir", rec.name, got.len(), w.len());
            same += got.iter().zip(w).filter(|(g, w)| g.iter().zip(w.iter()).all(|(a, b)| a.to_bits() == b.to_bits())).count();
        }
        println!("{}: {:.1} s, {} frames", rec.name, secs, got.len());
    }
    let ms_s = cpu as f64 / 1e6 / audio;
    println!("{} R={} band {}: {frames} frames, {:.1} min of audio, one thread", a.weights.display(), a.r, a.band, audio / 60.0);
    println!("model CPU {ms_s:.2} ms per s of audio (thread schedstat), wall {:.2} ms/s; {:.3} ms per 40 ms frame", wall * 1e3 / audio, ms_s * 0.04);
    let mut all = steps.clone();
    println!(
        "per releasing step (wall ms): p50 {:.3} p90 {:.3} p99 {:.3} max {:.3}; steps running the 80 ms blocks p50 {:.3}, the others p50 {:.3}",
        q(&mut all, 0.5),
        q(&mut all, 0.9),
        q(&mut all, 0.99),
        q(&mut all, 1.0),
        q(&mut inner, 0.5),
        q(&mut outer, 0.5)
    );
    println!("frames released at a row other than 4(f+{})+6: {late}", a.r);
    if a.post_dir.is_some() {
        println!("frames bit-identical to nn-post's windowed forward: {same}/{frames}");
        anyhow::ensure!(same == frames, "the stream differs from the windowed forward");
    }
    Ok(())
}
