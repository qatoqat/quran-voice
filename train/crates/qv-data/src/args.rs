//! Command-line flags without clap: `--name value`, `--name=value`, comma lists, switches, and the
//! data and loader flags of qv's `TrainArgs` (`DataArgs`), with its names and defaults.
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::str::FromStr;

/// Parsed flags; every getter marks its flag read, and `done` rejects the ones nothing read.
pub struct Flags {
    vals: BTreeMap<String, Option<String>>,
    pub free: Vec<String>,
    read: std::cell::RefCell<Vec<String>>,
}

impl Flags {
    /// `switches` take no value; everything else after `--name` is its value.
    pub fn parse(args: &[String], switches: &[&str]) -> Result<Flags> {
        let (mut vals, mut free) = (BTreeMap::new(), vec![]);
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let Some(name) = a.strip_prefix("--") else {
                free.push(a.clone());
                continue;
            };
            let (k, v) = match name.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None if switches.contains(&name) => (name.to_string(), None),
                None => (name.to_string(), Some(it.next().with_context(|| format!("--{name} needs a value"))?.clone())),
            };
            vals.insert(k, v);
        }
        Ok(Flags { vals, free, read: Default::default() })
    }

    fn raw(&self, k: &str) -> Option<&Option<String>> {
        self.read.borrow_mut().push(k.to_string());
        self.vals.get(k)
    }

    pub fn has(&self, k: &str) -> bool {
        self.raw(k).is_some()
    }

    pub fn opt<T: FromStr>(&self, k: &str) -> Result<Option<T>> {
        match self.raw(k) {
            None => Ok(None),
            Some(None) => bail!("--{k} needs a value"),
            Some(Some(v)) => v.parse().map(Some).map_err(|_| anyhow::anyhow!("--{k}: cannot read {v:?}")),
        }
    }

    pub fn get<T: FromStr>(&self, k: &str, default: T) -> Result<T> {
        Ok(self.opt(k)?.unwrap_or(default))
    }

    pub fn list<T: FromStr>(&self, k: &str, default: &str) -> Result<Vec<T>> {
        let v = match self.raw(k) {
            Some(Some(v)) => v.clone(),
            Some(None) => bail!("--{k} needs a value"),
            None => default.to_string(),
        };
        v.split(',').filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| anyhow::anyhow!("--{k}: cannot read {s:?}"))).collect()
    }

    /// Errors on any flag no getter asked for, but those of `ignored`.
    pub fn done(&self, ignored: &[&str]) -> Result<()> {
        let read = self.read.borrow();
        let left: Vec<_> = self.vals.keys().filter(|k| !read.contains(k) && !ignored.contains(&k.as_str())).collect();
        if !left.is_empty() {
            bail!("unknown flags: {left:?}");
        }
        Ok(())
    }
}

/// TrainArgs flags that the Burn trainer reads and the data path does not: accepted and ignored, so
/// a run's flag line works unchanged.
pub const BURN_ONLY: [&str; 21] = [
    "run", "eval-every", "d-model", "n-inner", "n-outer", "d-ff", "dropout", "max-hours", "full-context-steps", "delay-penalty", "delay-window", "nonblank-bonus", "score-out", "stream-only", "chunks", "lefts", "keep-ckpts", "pause-stats", "eval-chunk", "onset-items", "onset-only",
];
/// TrainArgs' schedule flags, which only the trainer reads.
pub const SCHEDULE: [&str; 6] = ["lr", "warmup", "steps", "anneal-hours", "resume", "init"];
/// Switches among TrainArgs' flags.
pub const SWITCHES: [&str; 7] = ["no-aug", "vtlp-inband", "level-match", "resume", "stream-only", "keep-ckpts", "onset-only"];

/// What `open_corpus` and the loader read of qv's TrainArgs, with its defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct DataArgs {
    pub feats: PathBuf,
    pub reference: PathBuf,
    pub valid_reciters: Vec<String>,
    pub max_frames: usize,
    pub max_utts: Option<usize>,
    pub no_aug: bool,
    pub light_aug_steps: usize,
    pub seed: Option<u64>,
    pub room_aug: f32,
    pub tempo: Vec<f32>,
    pub tempo_keep: f32,
    pub tempo_keep_words: usize,
    pub vtlp_inband: bool,
    pub mic_noise: Vec<f32>,
    pub noise_snr: Vec<f32>,
    pub mumble: f32,
    pub level_match: bool,
    pub scores: Option<PathBuf>,
    /// `--relabel <tsv>`: label fixes from `qv label-audit` (see corpus.rs).
    pub relabel: Option<PathBuf>,
    pub max_unit_loss: f64,
    pub edge_pause: Vec<f32>,
    pub breath: f32,
    pub pause_blank: Vec<f32>,
    pub free_edges: Vec<String>,
    /// Seconds per entry of `mic_noise`'s noise bank (data::bank); 0 makes the noise per utterance.
    pub noise_bank: f32,
    /// Round 2's acoustic pack (`data::pack`): each empty or 0 is off and draws nothing.
    pub level_floor: Vec<f32>,
    pub agc: Vec<f32>,
    pub mic_noise_tail: Vec<f32>,
    pub rir: Vec<f32>,
    pub phone: f32,
    /// Utterances kept out of training by ID (`exclude`), and reciters (by `x6::key`; `tlog` is every tlog clip).
    pub exclude: Option<PathBuf>,
    pub exclude_reciters: Vec<String>,
    /// `--switch P,MIN_S,MAX_S` (`data::switch`): empty is off.
    pub switch: Vec<f32>,
}

impl DataArgs {
    pub fn from_flags(f: &Flags) -> Result<DataArgs> {
        Ok(DataArgs {
            feats: f.get("feats", "data/feats".into())?,
            reference: f.get("reference", "data/ref.json".into())?,
            valid_reciters: f.list("valid-reciters", "khaalid_abdullaah_al-qahtaanee,muhammad_jibreel")?,
            max_frames: f.get("max-frames", 12000)?,
            max_utts: f.opt("max-utts")?,
            no_aug: f.has("no-aug"),
            light_aug_steps: f.get("light-aug-steps", 0)?,
            seed: f.opt("seed")?,
            room_aug: f.get("room-aug", 0.0)?,
            tempo: f.list("tempo", "0.9,1.1")?,
            tempo_keep: f.get("tempo-keep", 0.0)?,
            tempo_keep_words: f.get("tempo-keep-words", 0)?,
            vtlp_inband: f.has("vtlp-inband"),
            mic_noise: f.list("mic-noise", "0,0,0")?,
            noise_snr: f.list("noise-snr", "5,30")?,
            mumble: f.get("mumble", 0.0)?,
            level_match: f.has("level-match"),
            scores: f.opt("scores")?,
            relabel: f.opt("relabel")?,
            max_unit_loss: f.get("max-unit-loss", 1.0)?,
            edge_pause: f.list("edge-pause", "")?,
            breath: f.get("breath", 0.0)?,
            pause_blank: f.list("pause-blank", "")?,
            free_edges: f.list("free-edges", "")?,
            noise_bank: f.get("noise-bank", 0.0)?,
            level_floor: f.list("level-floor", "")?,
            agc: f.list("agc", "")?,
            mic_noise_tail: f.list("mic-noise-tail", "")?,
            rir: f.list("rir", "")?,
            phone: f.get("phone", 0.0)?,
            exclude: f.opt("exclude")?,
            exclude_reciters: f.list("exclude-reciters", "")?,
            switch: f.list("switch", "")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn flags_read_values_lists_and_switches() {
        let f = Flags::parse(&args("x --tempo 0.8,2.0 --level-match --seed=8 --exclude-reciters tlog --stream-only --chunks 4,8"), &SWITCHES).unwrap();
        let d = DataArgs::from_flags(&f).unwrap();
        assert_eq!((d.tempo.clone(), d.level_match, d.seed, d.exclude_reciters.clone(), d.no_aug), (vec![0.8, 2.0], true, Some(8), vec!["tlog".to_string()], false));
        assert!(d.exclude.is_none() && d.edge_pause.is_empty() && d.mic_noise == vec![0.0; 3] && d.switch.is_empty());
        let s = DataArgs::from_flags(&Flags::parse(&args("--switch 0.12,1.0,1.5"), &SWITCHES).unwrap()).unwrap();
        assert_eq!(s.switch, vec![0.12, 1.0, 1.5]);
        assert_eq!(f.free, vec!["x".to_string()]);
        assert!(f.done(&[]).is_err());
        assert!(f.done(&BURN_ONLY).is_ok());
        assert!(Flags::parse(&args("--seed"), &[]).is_err());
        assert!(DataArgs::from_flags(&Flags::parse(&args("--seed x"), &[]).unwrap()).is_err());
    }
}
