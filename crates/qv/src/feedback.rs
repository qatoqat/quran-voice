use anyhow::Result;
use qv_track::Chain;
use qv_track::align::viterbi;
use qv_track::check::{Issue, MaddSample, check_with_energy, edit_gains, madd_sample, munfasil_lambda, word_scores};
use std::io::Write;
use std::path::{Path, PathBuf};

const FRAME: f32 = qv_track::FRAME_SECS;

struct Flag {
    id: u32,
    t0: f32,
    t1: f32,
    json: String,
    kind: String,
    /// The aligned stretch the finding came from: seconds and word range (for training export).
    stretch: (f32, f32, u32, u32),
}

/// Findings of one listening session, replay clips and the user's feedback on them.
/// Feedback is an append-only log; the latest label for an id wins, so undo is just another line.
pub struct Session {
    dir: PathBuf,
    flags: Vec<Flag>,
    harakah: Option<f32>,
    /// The reader's madd lengths so far: judged relative to themselves, never in absolute counts.
    madd: MaddSample,
    /// Also report checks without a calibrated operating point (wrong haraka, repeated word,
    /// madd consistency); see DESIGN §17.
    pub experimental: bool,
    /// Per finding kind: (false positives, confirmed) marked by this reader, persisted.
    prior: std::collections::HashMap<String, (u32, u32)>,
    prior_path: PathBuf,
}

/// Calibrated on synthetic mistakes from held-out reciters (`qv errbench`, DESIGN §17): about 0.5
/// false alarms per 5 min each, recall 93% (omitted word) and 62% (substituted word).
/// Per-frame signals for the checker's noise gate.
#[derive(Clone, Copy, Debug)]
pub struct Gate {
    pub q: f32,
    pub push: f32,
    /// Spectral flatness of the 40 ms frame (geometric / arithmetic mean of mel energies).
    pub flatness: f32,
}

const SKIP_GAIN: f32 = 12.0;
const WORD_SCORE: f32 = -5.0;
const OMIT_SCORE: f32 = -3.0;
const REPEAT_GAIN: f32 = 12.0;

impl Session {
    pub fn new(root: &Path) -> Result<Self> {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let prior_path = root.join("prior.json");
        let prior = std::fs::read(&prior_path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        Ok(Self { dir: root.join(stamp.to_string()), flags: vec![], harakah: None, madd: MaddSample::default(), experimental: false, prior, prior_path })
    }

    /// Threshold multiplier for a finding kind from this reader's marks: kinds they mostly mark as
    /// "not a mistake" get stricter (up to 2×); confirmed ones relax slightly (down to 0.85×).
    fn strictness(&self, kind: &str) -> f32 {
        let (fp, ok) = self.prior.get(kind).copied().unwrap_or((0, 0));
        let fp_rate = (fp as f32 + 1.0) / ((fp + ok) as f32 + 2.0);
        (1.0 + 2.0 * (fp_rate - 0.5)).clamp(0.85, 2.0)
    }

    /// Aligns frames `f0..f1` against words `lo..=hi`, keeps the findings that look like mistakes,
    /// and returns them as a `{"findings":[..]}` message. `logp`, `energy` and `gate` start at frame `base` (`qv listen`
    /// keeps the last minutes of a session); `f0`, `f1` and the times in the findings count from the session's start.
    #[allow(clippy::too_many_arguments)]
    pub fn check(&mut self, chain: &Chain, logp: &[[f32; 36]], energy: &[f32], gate: &[Gate], base: usize, f0: usize, f1: usize, lo: u32, hi: u32) -> Option<String> {
        // The isti'adha (surah 0) is not mushaf text: nothing to check there.
        if chain.loc[lo as usize].0 == 0 || chain.loc[hi as usize].0 == 0 {
            return None;
        }
        // A stretch reaching back before the frames kept would start where they do; the listener keeps far more than
        // a check reads (its window), so this never cuts one.
        let f0 = f0.max(base);
        if hi < lo || hi - lo > 60 || f1 <= f0 {
            return None;
        }
        // Indices into the frames kept.
        let (l0, l1) = (f0 - base, f1 - base);
        let from = chain.word_start[lo as usize] as usize;
        let to = chain.word_start.get(hi as usize + 1).map_or(chain.len(), |&x| x as usize);
        let frames = &logp[l0..l1.min(logp.len())];
        let stretch = (f0 as f32 * FRAME, f1 as f32 * FRAME, lo, hi);
        let spans = viterbi(chain, frames, from, to);
        let en = &energy[l0..l1.min(energy.len())];
        let (found, h) = check_with_energy(chain, frames, &spans, self.harakah, Some(en));
        let sample = madd_sample(chain, &spans, Some(en));
        let med = |v: &[f32]| {
            let mut v = v.to_vec();
            v.sort_by(f32::total_cmp);
            (v.len() >= 5).then(|| v[v.len() / 2])
        };
        let (t_med, m_med) = (med(&self.madd.tabii), med(&self.madd.muttasil));
        self.madd.tabii.extend(sample.tabii);
        self.madd.muttasil.extend(sample.muttasil);
        self.madd.munfasil.extend(sample.munfasil);
        self.harakah = Some(self.harakah.map_or(h, |old| 0.8 * old + 0.2 * h));
        let mut out = Vec::new();
        // Word-level findings with calibrated thresholds: omitted (reading the span without the word
        // fits much better) and substituted/garbled (the word's phones are not heard).
        let scores = word_scores(chain, frames, &spans, from, to, -12.0);
        let gains = edit_gains(chain, frames, from, to);
        // Noise gate (DESIGN §18.2): a finding needs a clean context, an agreeing tracker, enough SNR
        // and speech-like spectral flatness around the word; otherwise noise reads as "mistake".
        // The noise floor reads 10 s before the stretch too (the farthest any check looks back), from the first frame
        // kept at most.
        let all_e: Vec<f32> = energy[l0.saturating_sub(250)..l1.min(energy.len())].to_vec();
        let mut sorted = all_e.clone();
        sorted.sort_by(f32::total_cmp);
        let noise_floor = sorted.get(sorted.len() / 10).copied().unwrap_or(f32::MIN);
        let voiced_flat: Vec<f32> = (l0..l1.min(gate.len())).filter(|&f| energy[f] > noise_floor + 2.8).map(|f| gate[f].flatness).collect();
        let mut vf = voiced_flat.clone();
        vf.sort_by(f32::total_cmp);
        let flat_med = vf.get(vf.len() / 2).copied().unwrap_or(0.0);
        // A word's frames, as indices into the frames kept.
        let word_frames = |w: u32| -> Option<(usize, usize)> {
            let ss: Vec<_> = spans.iter().filter(|s| chain.word[s.pos] == w).collect();
            Some((l0 + ss.first()?.start, l0 + ss.last().map(|s| s.start + s.frames)?))
        };
        let passes_gate = |w: u32, strict_ctx: bool| -> bool {
            let Some((a, b)) = word_frames(w) else { return false };
            // "Sounded different" is what noise produces too, so it needs clean neighbours (±3). An
            // omission is positive evidence of absence that noise cannot fake; it skips this rule.
            let ctx_ok = !strict_ctx || scores.iter().filter(|(x, _)| x.abs_diff(w) <= 3 && *x != w).all(|(_, sc)| *sc > -2.0);
            let (ga, gb) = (a.saturating_sub(12), (b + 12).min(gate.len()));
            let agree = gate[ga..gb].iter().all(|g| g.q > 0.7 && g.push < 0.3);
            let e: f32 = energy[a..b.min(energy.len())].iter().sum::<f32>() / (b - a).max(1) as f32;
            let snr_ok = e >= noise_floor + 2.8;
            let fl: f32 = gate[a..b.min(gate.len())].iter().map(|g| g.flatness).sum::<f32>() / (b - a).max(1) as f32;
            let flat_ok = (fl - flat_med).abs() <= 0.15;
            if std::env::var("QV_GATE_DEBUG").is_ok() {
                eprintln!("gate word {w}: ctx {ctx_ok} agree {agree} snr {snr_ok} ({e:.1} vs floor {noise_floor:.1}) flat {flat_ok} ({fl:.2} vs {flat_med:.2})");
            }
            ctx_ok && agree && snr_ok && flat_ok
        };
        for (w, score) in &scores {
            // Stretch edges are approximate (the words may lie partly outside the frames), so only
            // interior words are judged; edges are covered by the neighbouring stretch.
            if *w <= lo + 1 || *w + 1 >= hi {
                continue;
            }
            let g = gains.iter().find(|x| x.0 == *w).copied().unwrap_or((*w, 0.0, 0.0));
            // Short words (≤ 2 phones, often merged into neighbours by idgham) need more evidence.
            let phones = (from..to).filter(|&p| chain.word[p] == *w && !chain.opt[p]).count();
            let skip_needed = (if phones <= 2 { SKIP_GAIN * 2.0 } else { SKIP_GAIN }) * self.strictness("omitted");
            // An omission needs both signals: the span fits better without the word *and* the word's
            // phones were not heard. A high skip gain on a clearly heard word is an alignment artefact.
            let (kind, detail) = if g.2 > skip_needed && *score < OMIT_SCORE {
                ("omitted", "word not heard (skipped?)".to_string())
            } else if *score < WORD_SCORE * self.strictness("word") {
                ("word", "sounded different from the text".to_string())
            } else if self.experimental && g.1 > REPEAT_GAIN * self.strictness("added") {
                ("added", "word heard twice? (experimental)".to_string())
            } else {
                continue;
            };
            if !passes_gate(*w, kind != "omitted") {
                continue;
            }
            if std::env::var("QV_GATE_DEBUG").is_ok() {
                eprintln!("finding {kind} word {w} skip {:.1} score {score:.2} phones {phones}", g.2);
            }
            let first = (from..to).find(|&p| chain.word[p] == *w).unwrap_or(from);
            let sp = spans.iter().filter(|s| chain.word[s.pos] == *w).min_by_key(|s| s.start).copied();
            let (t0, t1) = match sp {
                Some(sp) => ((f0 + sp.start) as f32 * FRAME, (f0 + sp.start + sp.frames) as f32 * FRAME),
                None => (f0 as f32 * FRAME, f1 as f32 * FRAME),
            };
            let id = self.flags.len() as u32 + 1;
            let (s, a, wp) = chain.loc[*w as usize];
            let json = format!(
                r#"{{"id":{id},"loc":"{s}:{a}:{wp}","letter":{},"kind":"{kind}","detail":"{detail}","t0":{t0:.2},"t1":{:.2}}}"#,
                chain.letter[first],
                t1.max(t0 + 0.4)
            );
            self.flags.push(Flag { id, t0, t1: t1.max(t0 + 0.4), json: json.clone(), kind: kind.to_string(), stretch });
            out.push(json);
        }
        for f in found.into_iter().filter(|_| self.experimental) {
            let (kind, detail) = match f.issue {
                Issue::Vowel { expected, heard, .. } => {
                    ("vowel", format!("{} heard, {} expected", qv_text::units::name(heard), qv_text::units::name(expected)))
                }
                // Absolute counts are not reliable (DESIGN §14.1); madd is judged relative to the
                // reader's own medians below.
                Issue::Madd { .. } => continue,
            };
            let Some(sp) = spans.iter().find(|s| s.pos == f.pos) else { continue };
            let id = self.flags.len() as u32 + 1;
            let (s, a, w) = chain.loc[f.word as usize];
            let (t0, t1) = ((f0 + sp.start) as f32 * FRAME, (f0 + sp.start + sp.frames) as f32 * FRAME);
            let json = format!(
                r#"{{"id":{id},"loc":"{s}:{a}:{w}","letter":{},"kind":"{kind}","detail":"{detail}","t0":{t0:.2},"t1":{t1:.2}}}"#,
                f.letter
            );
            self.flags.push(Flag { id, t0, t1, json: json.clone(), kind: kind.to_string(), stretch });
            out.push(json);
        }
        // Reader-relative madd consistency findings, located on their aligned positions.
        if let (true, Some(t), Some(m)) = (self.experimental, t_med, m_med) {
            for sp in &spans {
                let class = chain.madd[sp.pos];
                let reference = match class {
                    qv_text::phonemize::MADD_TABII => t,
                    qv_text::phonemize::MADD_MUTTASIL => m,
                    _ => continue,
                };
                let i = spans.iter().position(|x| x.pos == sp.pos).unwrap();
                let s2 = madd_sample(chain, &spans[i.saturating_sub(1)..(i + 2).min(spans.len())], Some(en));
                let Some(len) = s2.tabii.first().or(s2.muttasil.first()).copied() else { continue };
                let r = len / reference;
                if (0.55..=1.8).contains(&r) {
                    continue;
                }
                let id = self.flags.len() as u32 + 1;
                let (s, a, w) = chain.loc[chain.word[sp.pos] as usize];
                let (t0, t1) = ((f0 + sp.start) as f32 * FRAME, (f0 + sp.start + sp.frames) as f32 * FRAME);
                let name = if class == qv_text::phonemize::MADD_TABII { "tabi'i" } else { "muttasil" };
                let kind = "madd";
                let json = format!(
                    r#"{{"id":{id},"loc":"{s}:{a}:{w}","letter":{},"kind":"madd","detail":"{name} madd {:.0}% of your usual","t0":{t0:.2},"t1":{t1:.2}}}"#,
                    chain.letter[sp.pos], r * 100.0
                );
                self.flags.push(Flag { id, t0, t1, json: json.clone(), kind: kind.to_string(), stretch });
                out.push(json);
            }
        }
        (!out.is_empty()).then(|| format!(r#"{{"findings":[{}]}}"#, out.join(",")))
    }

    /// Tariq evidence so far: `{"tariq":{"lambda":..,"sites":n,"verdict":".."}}` once there are
    /// enough munfasil sites (DESIGN §14.1; validated by the per-reciter survey).
    pub fn tariq(&self) -> Option<String> {
        let (l, median) = munfasil_lambda(&self.madd)?;
        if l.len() < 6 {
            return None;
        }
        let verdict = if median < 0.3 { "qasr al-munfasil (Tayyibah)" } else if median > 0.7 { "tawassut (Shatibiyyah-compatible)" } else { "undetermined" };
        Some(format!(r#"{{"tariq":{{"lambda":{median:.2},"sites":{},"verdict":"{verdict}"}}}}"#, l.len()))
    }

    /// `{"replay":id}` → `{"clip":id,"wav":"<base64>"}`; `{"feedback":{"id":n,"label":"false_positive"|"confirmed"|"undo"}}`.
    /// `samples` start at the session's sample `at`: `qv listen` keeps the last minutes, so a finding asked for later
    /// than that gets the part of its clip still kept (none, at worst), and no stretch for training.
    pub fn handle(&mut self, msg: &str, samples: &[f32], at: usize) -> Option<String> {
        let v: serde_json::Value = serde_json::from_str(msg).ok()?;
        if let Some(id) = v.get("replay").and_then(|x| x.as_u64()) {
            let f = self.flags.iter().find(|f| f.id as u64 == id)?;
            let wav = clip_wav(samples, at, f.t0 - 0.5, f.t1 + 0.5);
            return Some(format!(r#"{{"clip":{id},"wav":"{}"}}"#, base64(&wav)));
        }
        let fb = v.get("feedback")?;
        let id = fb.get("id")?.as_u64()?;
        let label = fb.get("label")?.as_str()?;
        let f = self.flags.iter().find(|f| f.id as u64 == id)?;
        std::fs::create_dir_all(&self.dir).ok()?;
        let clip = self.dir.join(format!("{id}.wav"));
        if !clip.exists() {
            std::fs::write(&clip, clip_wav(samples, at, f.t0 - 1.5, f.t1 + 1.5)).ok()?;
            std::fs::write(self.dir.join(format!("{id}.json")), &f.json).ok()?;
            // The whole stretch (pause to pause, whole words) is what a training example needs; one whose start is no
            // longer kept would not hold its words, and is left out (`export` passes over a finding without one).
            let (s0, s1, lo, hi) = f.stretch;
            if sample(s0) >= at {
                std::fs::write(self.dir.join(format!("{id}.stretch.wav")), clip_wav(samples, at, s0, s1)).ok()?;
                std::fs::write(self.dir.join(format!("{id}.stretch.json")), format!(r#"{{"lo":{lo},"hi":{hi}}}"#)).ok()?;
            }
        }
        let (kind, prev) = (f.kind.clone(), self.last_label(id));
        let entry = self.prior.entry(kind).or_default();
        match prev.as_deref() {
            Some("false_positive") => entry.0 = entry.0.saturating_sub(1),
            Some("confirmed") => entry.1 = entry.1.saturating_sub(1),
            _ => {}
        }
        match label {
            "false_positive" => entry.0 += 1,
            "confirmed" => entry.1 += 1,
            _ => {}
        }
        let _ = std::fs::write(&self.prior_path, serde_json::to_vec(&self.prior).unwrap_or_default());
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
        let mut log = std::fs::OpenOptions::new().create(true).append(true).open(self.dir.join("log.jsonl")).ok()?;
        writeln!(log, r#"{{"id":{id},"label":"{label}","time":{now}}}"#).ok()?;
        Some(format!(r#"{{"ack":{id},"label":"{label}"}}"#))
    }
}

impl Session {
    /// The latest label logged for a finding in this session (for undo bookkeeping).
    fn last_label(&self, id: u64) -> Option<String> {
        let log = std::fs::read_to_string(self.dir.join("log.jsonl")).ok()?;
        log.lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .rfind(|v| v["id"].as_u64() == Some(id))
            .and_then(|v| v["label"].as_str().map(str::to_string))
    }
}

/// 16 kHz mono 16-bit WAV bytes.
pub fn wav16(samples: &[f32]) -> Vec<u8> {
    clip_wav(samples, 0, 0.0, samples.len() as f32 / 16000.0)
}

/// The sample at `t` s, as a clip starts.
fn sample(t: f32) -> usize {
    (t.max(0.0) * 16000.0) as usize
}

/// Seconds `t0..t1` of the session from `samples`, which start at its sample `at`: a clip reaching before them starts
/// where they do.
fn clip_wav(samples: &[f32], at: usize, t0: f32, t1: f32) -> Vec<u8> {
    let end = at + samples.len();
    let a = sample(t0);
    let b = ((t1 * 16000.0) as usize).min(end).max(a);
    let pcm = pcm16(&samples[a.clamp(at, end) - at..b.clamp(at, end) - at]);
    let mut w = Vec::with_capacity(44 + pcm.len());
    w.extend(wav_header(pcm.len() / 2));
    w.extend(pcm);
    w
}

/// The 44 bytes before `n` samples of 16 kHz mono 16-bit PCM.
pub fn wav_header(n: usize) -> Vec<u8> {
    let data = n as u32 * 2;
    let mut w = Vec::with_capacity(44);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&16000u32.to_le_bytes());
    w.extend_from_slice(&32000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data.to_le_bytes());
    w
}

/// `samples` as 16-bit PCM, as a WAV's data holds them.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect()
}

fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            out.push(if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

/// Builds a training shard from feedback: stretches the reader marked "not a mistake" (verified
/// correct audio with known words) whose latest label is at least `min_age_h` hours old, so
/// accidental marks have time to be undone. Train with this directory listed (oversampled) in
/// `--feats`.
pub fn export(root: &Path, reference: &qv_text::reference::Reference, out: &Path, min_age_h: f64) -> Result<usize> {
    use qv_audio::store::{ShardWriter, Utt};
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs_f64();
    let fb = qv_audio::fbank::Fbank::new();
    let mut w = ShardWriter::create(out)?;
    let mut n = 0;
    for session in std::fs::read_dir(root)?.flatten().filter(|e| e.path().is_dir()) {
        let dir = session.path();
        let Ok(log) = std::fs::read_to_string(dir.join("log.jsonl")) else { continue };
        let mut latest: std::collections::BTreeMap<u64, (String, f64)> = Default::default();
        for v in log.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()) {
            if let (Some(id), Some(label), Some(t)) = (v["id"].as_u64(), v["label"].as_str(), v["time"].as_f64()) {
                latest.insert(id, (label.to_string(), t));
            }
        }
        for (id, (label, t)) in latest {
            if label != "false_positive" || now - t < min_age_h * 3600.0 {
                continue;
            }
            let (Ok(wav), Ok(meta)) = (std::fs::read(dir.join(format!("{id}.stretch.wav"))), std::fs::read(dir.join(format!("{id}.stretch.json")))) else { continue };
            let meta: serde_json::Value = serde_json::from_slice(&meta)?;
            let (lo, hi) = (meta["lo"].as_u64().unwrap_or(0) as usize, meta["hi"].as_u64().unwrap_or(0) as usize);
            if hi >= reference.words.len() || lo > hi {
                continue;
            }
            let x = qv_audio::decode_bytes_16k(wav)?;
            let units = reference.word_range_units(lo, hi);
            let first = &reference.words[lo];
            let utt = Utt { reciter: format!("feedback-{}", dir.file_name().unwrap().to_string_lossy()), surah: first.surah, ayah_from: first.ayah, ayah_to: reference.words[hi].ayah, offset: 0, frames: 0, units };
            w.push(utt, &fb.compute(&x))?;
            n += 1;
        }
    }
    w.finish()?;
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_from_the_last_minutes_is_the_sessions_clip_or_what_is_kept_of_it() {
        let x: Vec<f32> = (0..64000).map(|i| ((i % 2000) as f32 / 1000.0 - 1.0) * 0.9).collect();
        let (at, kept) = (20000, &x[20000..]);
        assert_eq!(clip_wav(kept, at, 1.5, 2.25), clip_wav(&x, 0, 1.5, 2.25), "inside what is kept");
        assert_eq!(clip_wav(kept, at, 3.5, 5.0), clip_wav(&x, 0, 3.5, 5.0), "past the end: to the end");
        assert_eq!(clip_wav(kept, at, 0.5, 2.25), clip_wav(&x, 0, 1.25, 2.25), "from where the samples kept start");
        assert_eq!(clip_wav(kept, at, 0.25, 1.0), wav_header(0), "all of it gone");
        assert_eq!(clip_wav(kept, at, 4.5, 5.0), wav_header(0), "all of it to come");
        assert_eq!(wav16(&x), [wav_header(x.len()), pcm16(&x)].concat());
    }
}
