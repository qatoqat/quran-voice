use crate::bench::fetch;
use crate::infer::Listener;
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::check::{edit_gains, word_scores};
use qv_track::{Chain, align::viterbi};
use std::path::Path;

const FLOOR: f32 = -12.0;
const SAMPLES_PER_FRAME: usize = 640;

/// Word scores of `audio` aligned against ayah `s:a`, plus each word's first frame.
type Scored = (Vec<(u32, f32)>, Vec<(u32, usize)>, Vec<(u32, f32, f32)>);

fn score(listener: &Listener, chain: &Chain, audio: &[f32], s: u16, a: u16) -> Option<Scored> {
    let w0 = chain.loc.iter().position(|&l| l == (s, a, 1))?;
    let w1 = (w0..chain.words()).take_while(|&w| (chain.loc[w].0, chain.loc[w].1) == (s, a)).last()?;
    let from = chain.word_start[w0] as usize;
    let to = chain.word_start.get(w1 + 1).map_or(chain.len(), |&x| x as usize);
    let post = listener.run(&listener.fbank(audio));
    let spans = viterbi(chain, &post.logp, from, to);
    let mut starts: Vec<(u32, usize)> = Vec::new();
    for sp in &spans {
        let w = chain.word[sp.pos];
        if starts.last().is_none_or(|l| l.0 != w) {
            starts.push((w, sp.start));
        }
    }
    let gains = edit_gains(chain, &post.logp, from, to);
    Some((word_scores(chain, &post.logp, &spans, from, to, FLOOR), starts, gains))
}

/// Synthetic mistakes on held-out reciters (omitted, repeated, substituted word) to calibrate the
/// word-error highlight: recall per type at the threshold that keeps false alarms on clean
/// recitation at or below one per five minutes.
pub fn run(run_dir: &Path, reference: &Path, folders: &[String], cache: &Path, dump: Option<&Path>) -> Result<()> {
    let listener = Listener::load(run_dir, None)?;
    let r = Reference::load(reference)?;
    let chain = Chain::new(&r);
    let agent: ureq::Agent = ureq::Agent::config_builder().ip_family(ureq::config::IpFamily::Ipv4Only).build().into();
    let ayahs: Vec<(u16, u16)> = (2..=21).map(|a| (2, a)).chain((1..=20).map(|a| (36, a))).collect();
    let (mut clean, mut omit, mut repeat, mut subst): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = Default::default();
    // Edit gains: duplicate-word gain on clean words / on the repeated word; skip gain likewise.
    let (mut clean_dup, mut rep_dup, mut clean_skip, mut om_skip): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = Default::default();
    let mut clean_secs = 0.0;
    let mut manifest: Vec<String> = Vec::new();
    let mut save = |kind: &str, folder: &str, s: u16, a: u16, w: u32, audio: &[f32], chain: &Chain, prev: Option<&[f32]>| {
        if let Some(d) = dump {
            let _ = std::fs::create_dir_all(d);
            let name = format!("{folder}__{s:03}{a:03}__{kind}.wav");
            // Pauses around the ayah, as a reader would make: live mode checks a stretch at a pause.
            // The preceding ayah first (as in real recitation, the tracker is already locked when
            // the mistake comes), then the edited ayah, each followed by a pause.
            let mut padded = vec![0.0005f32; 8000];
            if let Some(p) = prev {
                padded.extend_from_slice(p);
                padded.extend(std::iter::repeat_n(0.0005f32, 9600));
            }
            padded.extend_from_slice(audio);
            padded.extend(std::iter::repeat_n(0.0005f32, 24000));
            let _ = std::fs::write(d.join(&name), crate::feedback::wav16(&padded));
            let (ws, wa, wp) = chain.loc[w as usize];
            manifest.push(format!(r#"{{"file":"{name}","kind":"{kind}","word":"{ws}:{wa}:{wp}"}}"#));
        }
    };
    for folder in folders {
        let mut donor: Option<Vec<f32>> = None;
        let mut prev_key: Option<(u16, u16)> = None;
        for &(s, a) in &ayahs {
            let Ok(x) = fetch(&agent, cache, folder, s, a) else { continue };
            let Some((scores, starts, gains)) = score(&listener, &chain, &x, s, a) else { continue };
            clean.extend(scores.iter().map(|w| w.1));
            clean_dup.extend(gains.iter().map(|g| g.1));
            clean_skip.extend(gains.iter().map(|g| g.2));
            clean_secs += x.len() as f32 / 16000.0;
            if starts.len() < 4 {
                continue;
            }
            // Edit the middle word: its sample range comes from our own alignment of the clean take.
            let k = starts.len() / 2;
            let (w, f0) = starts[k];
            let f1 = starts[k + 1].1;
            let (s0, s1) = (f0 * SAMPLES_PER_FRAME, (f1 * SAMPLES_PER_FRAME).min(x.len()));
            if s1 <= s0 + 1600 {
                continue;
            }
            let target = |sc: &[(u32, f32)]| sc.iter().filter(|(ww, _)| ww.abs_diff(w) <= 1).map(|p| p.1).fold(f32::INFINITY, f32::min);
            let gain = |g: &[(u32, f32, f32)], dup: bool| g.iter().filter(|x| x.0.abs_diff(w) <= 1).map(|x| if dup { x.1 } else { x.2 }).fold(f32::NEG_INFINITY, f32::max);
            let omitted: Vec<f32> = x[..s0].iter().chain(&x[s1..]).copied().collect();
            let prev = donor.as_deref().filter(|_| prev_key == Some((s, a - 1)));
            save("omitted", folder, s, a, w, &omitted, &chain, prev);
            save("clean", folder, s, a, w, &x, &chain, prev);
            if let Some((sc, _, g)) = score(&listener, &chain, &omitted, s, a) {
                omit.push(target(&sc));
                om_skip.push(gain(&g, false));
            }
            let repeated: Vec<f32> = x[..s1].iter().chain(&x[s0..s1]).chain(&x[s1..]).copied().collect();
            if let Some((sc, _, g)) = score(&listener, &chain, &repeated, s, a) {
                repeat.push(target(&sc));
                rep_dup.push(gain(&g, true));
            }
            if let Some(d) = &donor {
                let n = (s1 - s0).min(d.len() / 2);
                let mid = d.len() / 2 - n / 2;
                let substituted: Vec<f32> = x[..s0].iter().chain(&d[mid..mid + n]).chain(&x[s1..]).copied().collect();
                save("substituted", folder, s, a, w, &substituted, &chain, prev);
                if let Some((sc, _, _)) = score(&listener, &chain, &substituted, s, a) {
                    subst.push(target(&sc));
                }
            }
            donor = Some(x);
            prev_key = Some((s, a));
        }
    }
    if let Some(d) = dump {
        std::fs::write(d.join("manifest.json"), format!("[{}]", manifest.join(",")))?;
    }
    println!("clean words {} ({:.1} min) | omitted {} | repeated {} | substituted {}", clean.len(), clean_secs / 60.0, omit.len(), repeat.len(), subst.len());
    let recall = |v: &[f32], th: f32| 100.0 * v.iter().filter(|&&x| x < th).count() as f32 / v.len().max(1) as f32;
    for th in [-1.0f32, -1.5, -2.0, -2.5, -3.0, -4.0, -5.0, -6.0] {
        let fa = clean.iter().filter(|&&x| x < th).count() as f32;
        println!(
            "threshold {th:5.1}: false alarms {:5.2} per 5 min | recall omitted {:5.1}% repeated {:5.1}% substituted {:5.1}%",
            fa / (clean_secs / 300.0),
            recall(&omit, th),
            recall(&repeat, th),
            recall(&subst, th)
        );
    }
    let per5 = clean_secs / 300.0;
    for tau in [0.0f32, 2.0, 4.0, 6.0, 8.0, 12.0] {
        let fa_d = clean_dup.iter().filter(|&&x| x > tau).count() as f32 / per5;
        let fa_s = clean_skip.iter().filter(|&&x| x > tau).count() as f32 / per5;
        let rec = |v: &[f32]| 100.0 * v.iter().filter(|&&x| x > tau).count() as f32 / v.len().max(1) as f32;
        println!(
            "gain > {tau:4.1}: repeated-word recall {:5.1}% (false alarms {fa_d:5.2}/5 min) | omitted-word recall {:5.1}% (false alarms {fa_s:5.2}/5 min)",
            rec(&rep_dup),
            rec(&om_skip)
        );
    }
    Ok(())
}
