use crate::infer::Listener;
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::{Chain, Options, Tracker, FRAME_SECS};
use std::path::Path;

/// Runs the model and the tracker over a recording and prints every pointer change.
pub fn run(run_dir: &Path, reference: &Path, audio: &Path, greedy: bool, opts: Options) -> Result<()> {
    // --greedy also decodes Burn's whole-recording forward, from the same weights.
    let listener = if greedy { Listener::load_burn(run_dir, None) } else { Listener::load(run_dir, None) }?;
    let x = qv_audio::decode_file_16k(audio)?;
    let t0 = std::time::Instant::now();
    let post = listener.run(&listener.fbank(&x));
    let model_secs = t0.elapsed().as_secs_f64();
    if greedy {
        let show = |name: &str, rows: &[[f32; crate::infer::CLASSES]]| {
            let flat: Vec<f32> = rows.iter().flatten().copied().collect();
            let hyp = crate::train::greedy(&flat, rows.len(), crate::infer::CLASSES);
            println!("greedy {name}: {}", qv_text::units::to_string(&hyp));
        };
        show("run", &post.logp);
        let fb = listener.fbank(&x);
        show("whole-full", &listener.run_whole(&fb, None));
        show("whole-chunk16", &listener.run_whole(&fb, Some((16, 4))));
    }
    let r = Reference::load(reference)?;
    let mut tracker = Tracker::new(Chain::new(&r), opts);
    let t1 = std::time::Instant::now();
    if let Ok(v) = std::env::var("QV_START") {
        let p: Vec<u16> = v.split(':').filter_map(|x| x.parse().ok()).collect();
        let w = tracker.chain().loc.iter().position(|&l| l == (p[0], p[1], p[2])).unwrap();
        tracker.seed(w as u32);
    }
    if let Ok(v) = std::env::var("QV_PAGE") {
        // The page the reader has open, "s:a-s:a" (the extension's visible-words prior).
        let p: Vec<u16> = v.split([':', '-']).filter_map(|x| x.parse().ok()).collect();
        let ch = tracker.chain();
        let a = ch.loc.iter().position(|&l| l == (p[0], p[1], 1)).unwrap();
        let b = ch.loc.iter().rposition(|&l| l.0 == p[2] && l.1 == p[3]).unwrap();
        tracker.set_page(a as u32..b as u32 + 1, true);
    }
    let region = std::env::var("QV_REGION").ok().map(|v| {
        let p: Vec<u16> = v.split([':', '-']).filter_map(|x| x.parse().ok()).collect();
        let ch = tracker.chain();
        let a = ch.loc.iter().position(|&l| l == (p[0], p[1], 1)).unwrap();
        let b = ch.loc.iter().rposition(|&l| l.0 == p[0] && l.1 == p[2]).unwrap();
        (ch.word_start[a] as usize, ch.word_start[b + 1] as usize)
    });
    for (f, (lp, e)) in post.logp.iter().zip(&post.energy).enumerate() {
        if let Some((a, b)) = region
            && f % 25 == 0
        {
            let (m, best) = tracker.mass(a, b);
            let ch = tracker.chain();
            let (q, v, sil) = tracker.debug_state();
            let peak = lp[1..].iter().cloned().fold(f32::MIN, f32::max).exp();
            eprintln!("{:6.1}s region mass {:.3e}  best {:?}  q {q:.2} fit {:.2} speed {v:.1} silent {sil} peak {peak:.2} energy {e:.1}", f as f32 * FRAME_SECS, m, ch.loc[ch.word[best] as usize], tracker.debug_fit());
        }
        if let Some(p) = tracker.push_frame(lp, *e, post.voice[f]) {
            let w = &r.words.iter().find(|w| (w.surah, w.ayah, w.pos) == p.loc).map(|w| w.text.as_str()).unwrap_or("");
            println!("{:7.2}s {:>3}:{}:{} {:<10} {:?} conf {:.2} speed {:.1}", f as f32 * FRAME_SECS, p.loc.0, p.loc.1, p.loc.2, w, p.state, p.confidence, p.speed);
        }
    }
    let audio_secs = x.len() as f64 / 16000.0;
    eprintln!("audio {:.1}s | model {:.1}x realtime | tracker {:.1}x realtime", audio_secs, audio_secs / model_secs, audio_secs / t1.elapsed().as_secs_f64());
    Ok(())
}
