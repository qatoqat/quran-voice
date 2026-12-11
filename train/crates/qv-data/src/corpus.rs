//! The training corpus as the flags configure it: augmentation, pauses, the loss filter
//! (qv train.rs's `open_corpus`, moved here unchanged over `DataArgs`).
use crate::args::DataArgs;
use crate::data::{Corpus, Mixing};
use anyhow::Result;

pub fn open_corpus(a: &DataArgs) -> Result<Corpus> {
    let reference = qv_text::reference::Reference::load(&a.reference)?;
    let mut corpus = Corpus::open(&a.feats, &a.valid_reciters, &reference)?;
    corpus.room_aug = a.room_aug;
    if let [lo, hi] = a.tempo[..] {
        corpus.tempo = (lo.min(hi).max(0.5), hi.max(lo).min(2.0));
    }
    if let [lo, hi] = a.noise_snr[..] {
        corpus.noise_snr = (lo.min(hi), hi.max(lo));
    }
    corpus.mumble = a.mumble.clamp(0.0, 1.0);
    corpus.level_match |= a.level_match;
    corpus.tempo_keep = a.tempo_keep.clamp(0.0, 1.0);
    corpus.tempo_keep_words = a.tempo_keep_words;
    corpus.vtlp_inband = a.vtlp_inband;
    corpus.mic_noise = match a.mic_noise[..] {
        [p, lo, hi] => (p.clamp(0.0, 1.0), lo.min(hi), hi.max(lo)),
        _ => anyhow::bail!("--mic-noise takes P,lo_db,hi_db"),
    };
    corpus.mixing = mixing(a)?;
    corpus.pause_blank = match a.pause_blank[..] {
        [w, m] => Some((w, m as usize)),
        [] => None,
        _ => anyhow::bail!("--pause-blank takes W,M"),
    };
    corpus.free_edges = a.free_edges.clone();
    corpus.switch = crate::data::switch::Switch::from_list(&a.switch)?;
    anyhow::ensure!(corpus.switch.is_none() || corpus.level_match, "--switch joins two readers' clips each level-matched alone: it needs --level-match");
    corpus.pack = crate::data::pack::Pack::from_lists(&a.level_floor, &a.agc, &a.mic_noise_tail, &a.rir, a.phone)?;
    anyhow::ensure!(corpus.switch.is_none() || !corpus.pack.any(), "--switch with the acoustic pack: its floor is one reader's, not each clip's own");
    if a.noise_bank > 0.0 {
        corpus.noise_bank = Some(std::sync::Arc::new(crate::data::bank::NoiseBank::new(a.noise_bank)));
    }
    if let Some(path) = &a.scores {
        let mut bad = std::collections::HashSet::new();
        for line in std::fs::read_to_string(path)?.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() >= 8 && f[7].parse::<f64>().is_ok_and(|l| l > a.max_unit_loss) {
                bad.insert((f[0].to_string(), f[1].parse::<usize>().unwrap_or(usize::MAX)));
            }
        }
        let before = corpus.train.len();
        let name = |s: usize| corpus.stems[s].file_name().unwrap().to_string_lossy().to_string();
        let keep: Vec<_> = corpus.train.iter().copied().filter(|&(s, u)| !bad.contains(&(name(s), u))).collect();
        corpus.train = keep;
        println!("loss filter: dropped {} of {before} training utterances", before - corpus.train.len());
    }
    if let Some(n) = a.max_utts {
        corpus.train.truncate(n);
        corpus.valid = corpus.train.clone();
    }
    Ok(corpus)
}

/// The pauses the flags put around each utterance (`Corpus::mixing`): `None` without --edge-pause.
pub fn mixing(a: &DataArgs) -> Result<Option<Mixing>> {
    match a.edge_pause[..] {
        [p, max] => Ok(Some(Mixing { edge_pause: (p, max as usize), breath: a.breath.clamp(0.0, 1.0) })),
        [] if a.breath > 0.0 || !a.pause_blank.is_empty() => anyhow::bail!("--breath and --pause-blank act on the pauses --edge-pause plans"),
        [] => Ok(None),
        _ => anyhow::bail!("--edge-pause takes P,max_frames"),
    }
}
