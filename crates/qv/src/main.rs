mod amateur;
mod audit;
mod amateur2;
mod amateur2_pool;
mod average;
mod banded;
mod bench;
mod bench_feed;
mod bench_per;
mod bench_per_pro;
mod slides;
mod checkcmd;
mod clipeval;
mod data;
mod dev_align;
mod enroll;
mod drift;
mod errbench;
mod export;
mod import;
mod export_step;
mod eval;
mod feedback;
mod follow;
mod hold;
mod infer;
mod inspect;
mod jumps_gen;
mod jumps_pick;
mod jumps2_edges;
mod jumps2_gen;
mod latency;
mod latency_amateur;
mod latency_arms;
mod latency_boot;
mod latency_cause;
mod latency_cause_run;
mod latency_cont;
mod latency_filter;
mod latency_filter_ctc;
mod latency_filter_events;
mod latency_filter_report;
mod latency_filter_run;
mod latency_filter_stats;
mod latency_gate;
mod latency_hybrid;
mod latency_items;
mod latency_jump_metrics;
mod latency_jump_score;
mod latency_jumps;
mod latency_long;
mod latency_matrix;
mod latency_metrics;
mod latency_mhyp;
mod latency_mreport;
mod latency_msrc;
mod latency_mtrace;
mod latency_onset;
mod latency_oracle;
mod latency_pd;
mod latency_phase;
mod latency_phase_metrics;
mod latency_phase_score;
mod latency_phase_tl;
mod latency_prec;
mod latency_replay;
mod latency_sets2;
mod latency_stats;
mod latency_truth;
mod latency_verify;
mod latency_x2;
mod listen;
mod mic;
mod nn_data;
mod nn_eval;
mod nn_post;
mod nn_stream;
mod nn_train;
mod per_align;
mod per_muaalem;
mod per_pro_report;
mod per_pro_sets;
mod prep;
mod replaylog;
mod survey;
mod train;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Quran voice pointer toolkit")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Cmd {
    /// Build the phonemized reference from a Content Sync quran_core snapshot.
    Ref {
        #[arg(long, default_value = "../quran-timeline/tools/.cache/qf-sync/quran_core_1.json")]
        snapshot: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        out: PathBuf,
        /// Fetch word records from the public quran.com API instead of a Content Sync snapshot.
        #[arg(long)]
        from_api: bool,
        /// Verse keys to print, e.g. 1:1 2:6
        #[arg(long, num_args = 0..)]
        show: Vec<String>,
    },
    /// Print the schema and sample rows of a parquet shard.
    Inspect { path: PathBuf },
    /// Extract fbank features + unit targets from EveryAyah parquet shards.
    Prep {
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, default_value = "data/feats")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 40.0)]
        max_secs: f32,
        #[arg(long, default_value = "text")]
        text_col: String,
        #[arg(long, default_value = "reciter")]
        reciter_col: String,
        /// Keep only rows whose `final_label` is one of these (e.g. in_correct,correct).
        #[arg(long, value_delimiter = ',')]
        labels: Vec<String>,
        shards: Vec<PathBuf>,
    },
    /// Follow a recording with the pointer and print each change.
    Follow {
        audio: PathBuf,
        #[arg(long, default_value = "runs/v1")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long)]
        greedy: bool,
        #[arg(long, default_value_t = 1.0)]
        kappa: f32,
        #[arg(long, default_value_t = 0.02)]
        eps: f32,
    },
    /// Live pointer from the microphone (or --file in real time), served on a local WebSocket.
    Listen {
        #[arg(long, default_value = "runs/v1")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, default_value_t = 8765)]
        port: u16,
        #[arg(long)]
        file: Option<PathBuf>,
        /// Also show uncalibrated checks: wrong haraka, repeated word, madd consistency.
        #[arg(long)]
        experimental: bool,
        /// With --file: feed the audio as fast as it is processed (evaluation; the display lead follows
        /// the wait a real-time feed would have had).
        #[arg(long)]
        fast: bool,
        /// With --file: hold the file until a client sends `{"start":{"in":s}}`, then feed it in real time from `s`
        /// seconds later (a player starting the same audio then: quran-eg's replay).
        #[arg(long, requires = "file")]
        cue: bool,
        /// Keep the input audio (16 kHz WAV, written every 5 s) for replaying with --file.
        #[arg(long)]
        save: Option<PathBuf>,
        /// What is kept between sessions with QV_X_CAL or QV_X_TEMPO: the blank offset per model and device, the
        /// reader's tempo (numbers only).
        #[arg(long, default_value = "listen-state.json")]
        state: PathBuf,
        /// The model's step in 40 ms frames: 8 (320 ms, the default) or 4 (160 ms, for models trained on both, as run F
        /// is); the left context stays 2.56 s. QV_CHUNK says it here when this is left out, and for every other command.
        /// A banded run (model.qvw + banded.json) goes frame by frame at its lookahead and refuses it.
        #[arg(long)]
        chunk: Option<usize>,
    },
    /// Score the pointer against word timestamps (zaibihassan JSON format).
    EvalPointer {
        audio: PathBuf,
        timing: PathBuf,
        #[arg(long, default_value = "runs/v1")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        /// Display lead (s); offline evaluation has no pipeline latency, so 0.
        #[arg(long, default_value_t = 0.0)]
        lead: f32,
        /// Simulate the extension's visible-words prior (window around the true position).
        #[arg(long)]
        visible: bool,
        /// Jump mass released at the first speech frame after a pause (restarts, traceback).
        #[arg(long, default_value_t = 0.25)]
        onset: f32,
        /// Jump mass per frame during continuous speech.
        #[arg(long, default_value_t = 2e-4)]
        jump_speech: f32,
        /// Posterior tempering exponent (p^kappa, renormalised); < 1 lifts weak phone spikes.
        #[arg(long, default_value_t = 1.0)]
        kappa: f32,
        /// Score another system's timeline (JSON events) instead of running our model.
        #[arg(long)]
        timeline: Option<PathBuf>,
    },
    /// Align a recitation of a known passage and report madd counts, vowel suspicions, tariq.
    Check {
        audio: PathBuf,
        /// e.g. 2:1-5
        span: String,
        #[arg(long, default_value = "runs/v1")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
    },
    /// Phoneme error rate of a checkpoint on every utterance of a feature directory.
    EvalPer {
        #[arg(long, default_value = "data/feats-retasy")]
        feats: PathBuf,
        #[arg(long, default_value = "runs/v1")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, default_value_t = 400)]
        limit: usize,
        /// Attention chunk in 40 ms frames; 0 = full context.
        #[arg(long, default_value_t = 8)]
        chunk: usize,
        /// A specific checkpoint file instead of <run>/model.bpk.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
    },
    /// How well each utterance of a feature directory matches its label under a model of our own (TSV, `--scores` layout).
    LabelAudit {
        #[arg(long)]
        feats: PathBuf,
        #[arg(long)]
        run: PathBuf,
        #[arg(long, default_value = "data/ref-clean.json")]
        reference: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 8)]
        chunk: usize,
        #[arg(long, default_value_t = usize::MAX)]
        limit: usize,
    },
    /// Debug: sensitivity of the model output to its input.
    DebugInput {
        #[arg(long, default_value = "data/feats-valid")]
        feats: PathBuf,
        #[arg(long, default_value = "runs/v1")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
    },
    /// Debug: fbank statistics of an audio file.
    Fstats { audio: PathBuf },
    /// Fetch per-ayah MP3s from everyayah.com reciter folders into feature shards.
    FetchSite {
        #[arg(long, value_delimiter = ',')]
        folders: Vec<String>,
        #[arg(long, default_value_t = 600)]
        count: usize,
        #[arg(long, default_value = "data/feats-site")]
        out_dir: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
    },
    /// Scripted pointer benchmark on held-out everyayah.com reciters.
    Bench {
        #[arg(long, default_value = "runs/v3")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "Muhammad_Jibreel_64kbps,Khaalid_Abdullaah_al-Qahtaanee_192kbps,Ayman_Sowaid_64kbps")]
        folders: Vec<String>,
        #[arg(long, default_value = "data/bench/cache")]
        cache: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Simulate quran.com's visible-page prior (the reader has the current page open).
        #[arg(long)]
        visible: bool,
        /// Also write each scenario's WAV and truth JSON here (to score other systems).
        #[arg(long)]
        dump: Option<PathBuf>,
    },
    /// Pointer benchmark on amateur phone recordings: readings strung from held-out tlog shards.
    BenchAmateur(amateur::AmateurArgs),
    /// Sliding into a look-alike ayah: stitched recordings, followed / flagged / false flags.
    BenchSlides {
        #[arg(long, default_value = "runs/v5")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, default_value = "Muhammad_Jibreel_64kbps")]
        folder: String,
        #[arg(long, default_value = "data/bench/cache")]
        cache: PathBuf,
        #[arg(long, default_value_t = 30)]
        count: usize,
    },
    /// Per-reciter munfasil λ (madd relative scale) over feature shards.
    MaddSurvey {
        #[arg(long, default_value = "data/feats,data/feats-site")]
        dirs: String,
        #[arg(long, default_value = "runs/v3")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, default_value_t = 60)]
        per: usize,
    },
    /// Score another system's position timelines on dumped bench scenarios.
    BenchScore {
        #[arg(long, default_value = "data/bench/scenarios")]
        scenarios: PathBuf,
        #[arg(long)]
        timelines: PathBuf,
        /// Timeline states that count as a committed (locked) pointer.
        #[arg(long, value_delimiter = ',', default_value = "locked")]
        locked: Vec<String>,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
    },
    /// Synthetic word-error benchmark (omitted / repeated / substituted word) for calibration.
    Errbench {
        #[arg(long, default_value = "runs/v3")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "Muhammad_Jibreel_64kbps,Khaalid_Abdullaah_al-Qahtaanee_192kbps,Ayman_Sowaid_64kbps")]
        folders: Vec<String>,
        #[arg(long, default_value = "data/bench/cache")]
        cache: PathBuf,
        /// Also write each edited/clean clip and its target word (for live-pipeline recall).
        #[arg(long)]
        dump: Option<PathBuf>,
    },
    /// Learner clip-level check (RetaSy mistakes vs correct, held-out speakers).
    ClipEval {
        #[arg(long, default_value = "runs/v3")]
        run: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, default_value = "data/feats-retasy-bad")]
        bad: PathBuf,
        #[arg(long, default_value = "data/feats-retasy-good")]
        good: PathBuf,
    },
    /// Export "not a mistake" feedback stretches (older than --min-age-hours) as a training shard.
    FeedbackExport {
        #[arg(long, default_value = "data/feedback")]
        root: PathBuf,
        #[arg(long, default_value = "data/feats-feedback/feedback")]
        out: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
        #[arg(long, default_value_t = 24.0)]
        min_age_hours: f64,
    },
    /// Feature shard from a directory of per-ayah files named sssaaa.<ext>.
    PrepDir {
        dir: PathBuf,
        #[arg(long)]
        reciter: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "data/ref.json")]
        reference: PathBuf,
    },
    /// Adapt the model to one reader from their recordings (no hand labels), into runs/personal.
    Enroll(enroll::EnrollArgs),
    /// Word-level following through phrase and ayah tracebacks, skips, and noise/mumble/dropout
    /// stretches (auto-drift), for the tracker, the displayed pointer and Tilawa.
    BenchDrift(drift::DriftArgs),
    /// Where the pointer is through held sounds, short letters, word ends and stops (DESIGN §34): the tracker, its
    /// messages, today's follower and the tajweed-timed plan against an aligned truth and a frozen class table.
    BenchHold(hold::HoldArgs),
    /// Dev PER and first units deleted after a pause from the chunked steps and the sliding-end proxy at each lookahead.
    BenchPer(bench_per::PerArgs),
    /// PER of correct professional recitation by held-out readers: per-ayah files and whole long-form recordings,
    /// per arm (the listener's steps, frame-sync models, the wide offline oracle), sub/del/ins, bootstrap intervals.
    BenchPerPro(bench_per_pro::ProArgs),
    /// End-to-end latency on public recordings (acoustic onset → posteriors out, Locked, message) through `qv listen`'s
    /// live arithmetic, with the sliding-end lookahead proxy and precision on the long public sets.
    BenchLatency(latency::LatencyArgs),
    /// The latency matrix's jumps set: whole EveryAyah ayahs of the bench reciters, >= 1 s of silence at every join,
    /// one ayah-level jump or none (docs/latency/jumps.md).
    JumpsGen(jumps_gen::JumpsGenArgs),
    /// The jumps2 set (docs/latency/evalx.md): jumps-gen's readings split by reader, dev from the bench readers and
    /// test from held-out ones, unclean readers refused, files fetched only with --fetch.
    Jumps2Gen(jumps2_gen::Jumps2GenArgs),
    /// amateur2's clip pool (docs/latency/evalx.md): every candidate clip of a held-out tlog set judged once, whole.
    Amateur2Pool(amateur2_pool::Amateur2PoolArgs),
    /// Word stamps for data/dev2 files whose own are empty (Bandar Baleela's), by forced alignment (dev truth only).
    Dev2Align(dev_align::Dev2AlignArgs),
    /// A saved session's messages (`qv listen`'s log) through today's follower and the display follower (DESIGN §35):
    /// forward excursions, flips and moves back a minute.
    ReplayLog(replaylog::ReplayLogArgs),
    /// Train the CTC model.
    Train(train::TrainArgs),
    /// Average checkpoints' weights into one model.
    Average(average::AverageArgs),
    /// Convert a run's .bpk to qv-nn's .qvw (and write reference posteriors of public recordings).
    ExportWeights(export::ExportArgs),
    /// A .qvw trained with the listener's chunk mask as a run folder (model.bpk, config.json, norm.json).
    ImportWeights(import::ImportArgs),
    /// Write a public training batch and Burn's training step on it, for qv-nn's step to match.
    ExportStep(export_step::StepArgs),
    /// qv-nn's frame-synchronous fine-tune on the X6 data (docs/latency/plan.md).
    NnTrain(nn_train::NnTrainArgs),
    /// Posteriors of a banded qv-nn model at lookahead R on the onset set, for bench-latency --post-dir.
    NnPost(nn_post::NnPostArgs),
    /// A banded qv-nn model streamed frame by frame on one thread: its model CPU per s of audio.
    NnStream(nn_stream::NnStreamArgs),
    /// The mean of qv-nn checkpoints (weights only).
    NnAverage(nn_eval::NnAverageArgs),
    /// A qv-nn model's loss on fixed unaugmented batches at each lookahead.
    NnLoss(nn_eval::NnLossArgs),
}

/// All word records from api.quran.com (public, no credentials), chapter by chapter.
fn api_reference() -> Result<qv_text::reference::Reference> {
    let agent: ureq::Agent = ureq::Agent::config_builder().ip_family(ureq::config::IpFamily::Ipv4Only).build().into();
    let mut records = Vec::new();
    for ch in 1..=114 {
        let mut page = 1;
        loop {
            let url = format!(
                "https://api.quran.com/api/v4/verses/by_chapter/{ch}?words=true&word_fields=text_uthmani_tajweed,text_imlaei,location,char_type_name&per_page=50&page={page}"
            );
            let j: serde_json::Value = serde_json::from_reader(agent.get(&url).call()?.into_body().into_reader())?;
            for v in j["verses"].as_array().into_iter().flatten() {
                for w in v["words"].as_array().into_iter().flatten() {
                    let mut w = w.clone();
                    w["record_type"] = "word".into();
                    records.push(w);
                }
            }
            match j["pagination"]["next_page"].as_u64() {
                Some(n) => page = n,
                None => break,
            }
        }
        eprint!("\rchapter {ch}/114");
    }
    eprintln!();
    qv_text::reference::Reference::from_records(&records)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if matches!(cli.cmd, Cmd::Listen { .. }) && std::env::var_os("PIPEWIRE_LATENCY").is_none() {
        // A 2.7 ms PipeWire quantum while listening (mic.rs small_buffer): 26.7 -> 6.7 ms of capture latency.
        // SAFETY: still single-threaded; nothing has read the environment concurrently.
        unsafe { std::env::set_var("PIPEWIRE_LATENCY", "128/48000") };
    }
    match cli.cmd {
        Cmd::Ref { snapshot, out, show, from_api } => {
            let r = if from_api { api_reference()? } else { qv_text::reference::Reference::from_content_sync(&snapshot)? };
            r.save(&out)?;
            let n: usize = r.words.iter().map(|w| w.connected.len()).sum();
            println!("{} verses, {} words, {} units -> {}", r.verses.len(), r.words.len(), n, out.display());
            for k in show {
                let (s, a) = k.split_once(':').unwrap();
                let (s, a) = (s.parse()?, a.parse()?);
                for w in r.verse_words(r.verse(s, a).unwrap()) {
                    println!("{}:{}:{} {}  | {}", w.surah, w.ayah, w.pos, w.text, qv_text::units::to_string(&w.connected));
                }
                println!("  span: {}", qv_text::units::to_string(&r.span_units(s, a, a).unwrap()));
            }
        }
        Cmd::Inspect { path } => inspect::run(&path)?,
        Cmd::Train(a) => train::run(a)?,
        Cmd::Average(a) => average::run(a)?,
        Cmd::ExportWeights(a) => export::run(a)?,
        Cmd::ImportWeights(a) => import::run(a)?,
        Cmd::ExportStep(a) => export_step::run(a)?,
        Cmd::NnTrain(a) => nn_train::run(a)?,
        Cmd::NnPost(a) => nn_post::run(a)?,
        Cmd::NnStream(a) => nn_stream::run(a)?,
        Cmd::NnAverage(a) => nn_eval::average(a)?,
        Cmd::NnLoss(a) => nn_eval::loss(a)?,
        Cmd::Enroll(a) => enroll::run(a)?,
        Cmd::BenchDrift(a) => drift::run(a)?,
        Cmd::BenchHold(a) => hold::run(a)?,
        Cmd::BenchPer(a) => bench_per::run(a)?,
        Cmd::BenchPerPro(a) => bench_per_pro::run(a)?,
        Cmd::ReplayLog(a) => replaylog::run(a)?,
        Cmd::BenchLatency(a) => latency::run(a)?,
        Cmd::JumpsGen(a) => jumps_gen::run(a)?,
        Cmd::Jumps2Gen(a) => jumps2_gen::run(a)?,
        Cmd::Amateur2Pool(a) => amateur2_pool::pool(a)?,
        Cmd::Dev2Align(a) => dev_align::run(a)?,
        Cmd::PrepDir { dir, reciter, out, reference } => {
            let r = qv_text::reference::Reference::load(&reference)?;
            let n = prep::ayah_dir(&dir, &reciter, &out, &r, 40.0)?;
            println!("{reciter}: {n} ayahs -> {}", out.display());
        }
        Cmd::FeedbackExport { root, out, reference, min_age_hours } => {
            let r = qv_text::reference::Reference::load(&reference)?;
            let n = feedback::export(&root, &r, &out, min_age_hours)?;
            println!("{n} verified stretches -> {}", out.display());
        }
        Cmd::ClipEval { run, reference, bad, good } => clipeval::run(&run, &reference, &bad, &good)?,
        Cmd::Errbench { run, reference, folders, cache, dump } => errbench::run(&run, &reference, &folders, &cache, dump.as_deref())?,
        Cmd::BenchScore { scenarios, timelines, locked, reference } => bench::score_external(&scenarios, &timelines, &locked, &reference)?,
        Cmd::MaddSurvey { dirs, run, reference, per } => survey::madd(&run, &reference, &dirs, per)?,
        Cmd::BenchSlides { run, reference, folder, cache, count } => slides::run(&run, &reference, &folder, &cache, count)?,
        Cmd::BenchAmateur(a) => amateur::run(a)?,
        Cmd::Bench { run, reference, folders, cache, out, visible, dump } => bench::run(&run, &reference, &folders, &cache, out.as_ref(), visible, dump.as_ref())?,
        Cmd::FetchSite { folders, count, out_dir, reference } => {
            let r = qv_text::reference::Reference::load(&reference)?;
            for f in folders {
                let stem = out_dir.join(f.replace('/', "_"));
                if stem.with_extension("json").exists() {
                    continue;
                }
                prep::everyayah_site(&f, count, &stem, &r, 40.0)?;
            }
        }
        Cmd::Fstats { audio } => {
            let x = qv_audio::decode_file_16k(&audio)?;
            let f = qv_audio::fbank::Fbank::new().compute(&x);
            let n = f.len() / 80;
            let bin = |b: usize| (0..n).map(|i| f[i * 80 + b]).sum::<f32>() / n as f32;
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            println!("frames {n} ({:.2}s) mean {:.2} bins {:.2} {:.2} {:.2} {:.2} | peak {peak:.3}", n as f32 / 100.0, f.iter().sum::<f32>() / f.len() as f32, bin(2), bin(30), bin(60), bin(78));
            println!("all bins: {}", (0..80).map(|b| format!("{:.1}", bin(b))).collect::<Vec<_>>().join(" "));
        }
        Cmd::DebugInput { feats, run, reference } => train::input_sensitivity(&run, &reference, &feats)?,
        Cmd::LabelAudit { feats, run, reference, out, chunk, limit } => audit::label_audit(&run, &reference, &feats, &out, chunk, limit)?,
        Cmd::EvalPer { feats, run, reference, limit, chunk, checkpoint } => train::eval_dir(&run, &reference, &feats, limit, chunk, checkpoint.as_deref())?,
        Cmd::Check { audio, span, run, reference } => checkcmd::run(&run, &reference, &audio, &span)?,
        Cmd::EvalPointer { audio, timing, run, reference, lead, visible, onset, jump_speech, kappa, timeline } => eval::pointer(&run, &reference, &audio, &timing, qv_track::Options { lead_secs: lead, jump_onset: onset, jump_speech, kappa, ..Default::default() }, visible, timeline.as_deref())?,
        Cmd::Listen { run, reference, port, file, experimental, fast, cue, save, state, chunk } => listen::run(&run, &reference, port, file.as_deref(), experimental, fast, cue, save.as_deref(), &state, chunk)?,
        Cmd::Follow { audio, run, reference, greedy, kappa, eps } => follow::run(&run, &reference, &audio, greedy, qv_track::Options { kappa, eps_ins: eps, ..Default::default() })?,
        Cmd::Prep { reference, out_dir, max_secs, text_col, reciter_col, labels, shards } => {
            let r = qv_text::reference::Reference::load(&reference)?;
            for s in shards {
                let stem = out_dir.join(s.file_stem().unwrap());
                prep::everyayah(&s, &stem, &r, max_secs, &text_col, &reciter_col, &labels)?;
            }
        }
    }
    Ok(())
}
