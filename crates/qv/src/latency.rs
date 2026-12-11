//! `qv bench-latency`: end-to-end latency (acoustic onset → posteriors out, Locked, message) of `qv listen`'s live
//! arithmetic on public recordings, the step gate before and after its fix, the sliding-end lookahead proxy, and
//! precision on the long public sets with block and per-frame messages.
use crate::infer::Listener;
use crate::latency_onset::{Hit, hits, report};
use crate::latency_prec::{self as prec, Tally};
use crate::latency_replay::{Display, Front, Law, Row, Trace, follow_law, live};
use crate::latency_truth::{Recording, onset_set};
use anyhow::{Context, Result};
use qv_text::reference::Reference;
use qv_track::Chain;
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct LatencyArgs {
    /// Model run (config.json, norm.json, model.bpk). Without it, --post-dir.
    #[arg(long)]
    run: Option<PathBuf>,
    #[arg(long, default_value = "data/ref.json")]
    reference: PathBuf,
    /// Model steps replayed, in 40 ms frames.
    #[arg(long, value_delimiter = ',', default_value = "8")]
    chunk: Vec<usize>,
    /// The step gate: fixed (today's), old (one frame later, before 26 Nov) or both.
    #[arg(long, default_value = "fixed")]
    gate: String,
    /// Feed pieces in 16 kHz samples (160: the 10 ms `qv listen --file` feeds).
    #[arg(long, default_value_t = 160)]
    piece: usize,
    /// Lookaheads R of the sliding-end proxy (each frame taken where its chunk ends R frames later), e.g. 0,1,2.
    #[arg(long, value_delimiter = ',')]
    sliding: Vec<usize>,
    /// Precision on data/{test2,test3,fresh}: wrong places while Locked, block vs per-frame messages.
    #[arg(long)]
    long: bool,
    /// Posteriors before and after the gate fix (bit for bit) and with 100 ms vs --piece feeds.
    #[arg(long)]
    identity: bool,
    /// Posteriors made elsewhere, <dir>/<recording>.logp: f32 little-endian, 36 log-probs a 40 ms frame.
    #[arg(long)]
    post_dir: Option<PathBuf>,
    /// With --post-dir: when frame f comes out, chunk:C or frame:R (R frames of lookahead).
    #[arg(long, default_value = "chunk:8")]
    release: String,
    /// Write each replay's posteriors as <dir>/c<chunk>/<recording>.logp (--post-dir's input), and its messages as
    /// .msgs (loc, state, confidence, `t` as `qv listen` prints them); with --post-dir, each onset's outcome as <dir>/hits.tsv.
    #[arg(long)]
    dump: Option<PathBuf>,
    /// Posteriors of the whole recording at once (`Listener::run`, level matched over the whole file, as follow and
    /// eval-pointer make them) released by the chunk law, instead of the live replay: the measurement pass's method.
    #[arg(long)]
    offline: bool,
    /// Print every onset: recording, time, word, silence before.
    #[arg(long)]
    onsets: bool,
    /// The tracker's display lead: on (`qv listen`'s: measured wait + spike delay) or off (`set_lead(0)`).
    #[arg(long, value_enum, default_value = "on")]
    lead: Lead,
    /// Every arm (A0..A4, S8R1..3, S4R1..3, the exploratory hybrid) under every --modes on shared posteriors: one JSON
    /// (--out) and a text table, paired against A1 (lead on).
    #[arg(long)]
    matrix: bool,
    /// --matrix's JSON.
    #[arg(long, default_value = "matrix.json")]
    out: PathBuf,
    /// --matrix: the item sets, of onset (the onset set), long (data/{test2,test3,fresh}), amateur and jumps
    /// (`qv jumps-gen`, docs/latency/jumps.md; not by default), amateur2 and jumps2 (docs/latency/evalx.md: `qv
    /// amateur2-pool`, `qv jumps2-gen`; their own columns), and the tuning sets dev-onset, dev-long, dev-amateur,
    /// dev-amateur2 and dev-jumps2.
    #[arg(long, value_delimiter = ',', default_value = "onset,long,amateur")]
    sets: Vec<String>,
    /// --matrix: amateur readings (four consecutive ayahs from held-out tlog test shards) per shard; 0: none.
    #[arg(long, default_value_t = 40)]
    amateur: usize,
    /// --matrix: display modes, the first the reference (on: listen --fast's lead; mic:<ms>: a microphone's, the
    /// step's compute and <ms> of capture latency added; off: no lead; bare: no lead nor display forecast).
    #[arg(long, value_delimiter = ',', default_value = "on,mic:20,mic:100,off,bare")]
    modes: Vec<crate::latency_arms::Mode>,
    /// --matrix: the listener judging which amateur clips hold and open with their ayah.
    #[arg(long, value_enum, default_value = "whole")]
    verify: crate::latency_verify::Verify,
    /// --matrix --verify whole: the Burn run whose unmasked forward judges the clips (--run when left out; amateur2:
    /// its pool's panel, runs/v5).
    #[arg(long)]
    verify_run: Option<PathBuf>,
    /// --matrix: the built-in arms to run (A1 among them), all when empty.
    #[arg(long, value_delimiter = ',')]
    arms: Vec<String>,
    /// --matrix: an arm of posteriors made elsewhere, NAME=DIR:R:STEP_MS (`qv nn-post --sets onset,long,amateur`'s
    /// DIR, released frame by frame at lookahead R, a model step of STEP_MS per 40 ms frame); repeatable.
    #[arg(long)]
    post_arm: Vec<crate::latency_arms::PostArm>,
    /// Each wrong-place episode of the long and amateur sets classified by cause, with the hypothesis set's coverage
    /// of the truth (latency_cause): for --arms (c8 arms; A1 when empty) and every --post-arm, under --modes (no mic).
    /// With --dump, a TSV of the episodes per arm and mode.
    #[arg(long)]
    cause: bool,
    /// --cause: also cover the truth with H's switchable members on (qv_track::hyp::Opts, e.g. fwd5+backw3+basmala8+echo40),
    /// built at the same frames of the same replays; a table (and with --dump a TSV) per variant.
    #[arg(long)]
    hyp: Vec<qv_track::hyp::Opts>,
    /// --cause, --matrix: only the items whose name holds one of these (--matrix: one led by '!' leaves out the items
    /// whose name holds the rest of it).
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
    /// --matrix: oracle arms (docs/latency/prompted/plan.md §2c), KINDS[@W][/BASE] each: KINDS joined by '+' from land,
    /// set, veto, escape, emit, wrong; W the landing's share (1) and twice the emission's; BASE a --post-arm or A1 (the
    /// first --post-arm when left out). Arm O-<spec>.
    #[arg(long, value_delimiter = ',')]
    oracle: Vec<String>,
    /// --matrix: M1's arms (latency_pd), NAME=SPEC[/BASE]: SPEC the tracker's prompted decisions (qv_track::hyp::pd::Opts,
    /// e.g. land@0.5,3+veto@4,3+lost@-0.4+escape@1), BASE a --post-arm or A1 (the first --post-arm when left out).
    #[arg(long)]
    pd: Vec<String>,
    /// --matrix: the hypothesis set's cover of the truth before each onset and at each wrong episode (a second replay
    /// per arm and mode).
    #[arg(long)]
    cover: bool,
    /// --matrix: also pair every arm against this one (lead on), e.g. X7R1.
    #[arg(long)]
    pair: Option<String>,
    /// N1a (latency_filter_run): the closed-graph filter loss and plain CTC loss per event of the long and amateur
    /// items for every --post-arm, against what the tracker showed.
    #[arg(long)]
    filter: bool,
    /// --filter: the filter's settings (latency_filter::Opts, e.g. x=0.2,gamma=0.3); repeatable, the default when none.
    #[arg(long)]
    filter_opts: Vec<crate::latency_filter::Opts>,
    /// --filter: a calibrated variant of a --post-arm, ARM@KAPPA:D; repeatable.
    #[arg(long)]
    cal: Vec<crate::latency_filter_events::Cal>,
    /// --filter: an arm's held-out CTC loss, NAME=LOSS; repeatable.
    #[arg(long, value_parser = heldout)]
    heldout: Vec<(String, f64)>,
    #[arg(long, default_value_t = 4)]
    jobs: usize,
}

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
pub enum Lead {
    On,
    Off,
}

impl Lead {
    fn display(self) -> Display {
        if self == Lead::On { Display::On } else { Display::Off }
    }
}

fn heldout(s: &str) -> Result<(String, f64), String> {
    let (n, v) = s.split_once('=').ok_or_else(|| format!("--heldout {s}: NAME=LOSS"))?;
    Ok((n.into(), v.parse().map_err(|_| format!("--heldout {s}: NAME=LOSS"))?))
}

/// The level the front end matches without a model (`Listener`'s default; QV_LEVEL is not read here).
pub(crate) const SPEECH_LEVEL: f32 = -3.64;

/// `f` over `items` on up to `jobs` threads, in order.
pub fn par<T: Sync, U: Send>(items: &[T], jobs: usize, f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let mut out = Vec::with_capacity(items.len());
    for batch in items.chunks(jobs.max(1)) {
        let got: Vec<U> = std::thread::scope(|s| batch.iter().map(|x| s.spawn(|| f(x))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        out.extend(got);
    }
    out
}

fn listener(run: &Path, chunk: usize) -> Result<Listener> {
    let mut l = Listener::load(run, None)?;
    l.set_chunk(chunk)?;
    Ok(l)
}

fn write_logp(path: &Path, rows: &[Row]) -> Result<()> {
    let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).with_context(|| path.display().to_string())
}

pub(crate) fn read_logp(path: &Path) -> Result<Vec<Row>> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok(v.as_chunks::<{ crate::infer::CLASSES }>().0.to_vec())
}

/// Each recording's posteriors and messages (loc, state, confidence and `t` as `qv listen` prints them).
fn dump(dir: &Path, recs: &[Recording], traces: &[Trace], c: usize) -> Result<()> {
    let dir = dir.join(format!("c{c}"));
    std::fs::create_dir_all(&dir)?;
    for (rec, t) in recs.iter().zip(traces) {
        write_logp(&dir.join(format!("{}.logp", rec.name)), &t.logp)?;
        let line = |(at, p): &(usize, qv_track::Pointer)| {
            let done = t.release.partition_point(|r| r <= at);
            format!("{}:{}:{} {:?} {:.3} {:.2}\n", p.loc.0, p.loc.1, p.loc.2, p.state, p.confidence, done as f32 * 0.04)
        };
        std::fs::write(dir.join(format!("{}.msgs", rec.name)), t.msgs.iter().map(line).collect::<String>())?;
    }
    Ok(())
}

fn all_hits(recs: &[Recording], traces: &[Trace]) -> Vec<Hit> {
    recs.iter().zip(traces).flat_map(|(r, t)| hits(r, t, &t.msgs)).collect()
}

pub fn run(a: LatencyArgs) -> Result<()> {
    let r = Reference::load(&a.reference)?;
    let chain = Chain::new(&r);
    let recs = onset_set(&r)?;
    println!("onset set: {} recordings, {} onsets after >=250 ms silence", recs.len(), recs.iter().map(|x| x.onsets.len()).sum::<usize>());
    if a.onsets {
        for rec in &recs {
            for o in &rec.onsets {
                let (s, y, w) = rec.words[o.word].loc;
                println!(" onset {} {:.2} {s}:{y}:{w} pause {:.2}", rec.name, o.t, o.pause);
            }
        }
    }
    if let Some(dir) = &a.post_dir {
        let law = Law::parse(&a.release)?;
        let traces = par(&recs, a.jobs, |rec| -> Result<Trace> {
            let logp = read_logp(&dir.join(format!("{}.logp", rec.name)))?;
            let (e, v) = Front::of(&rec.samples, SPEECH_LEVEL, a.piece).levels(logp.len());
            Ok(follow_law(&chain, &logp, (&e, &v), law, a.piece, rec.samples.len(), a.lead.display()))
        });
        let traces: Vec<Trace> = traces.into_iter().collect::<Result<_>>()?;
        println!("== {} released {law:?}", dir.display());
        let h = all_hits(&recs, &traces);
        print!("{}", report(&h, if let Law::Chunk { c, .. } = law { c } else { 1 }));
        if let Some(d) = &a.dump {
            std::fs::create_dir_all(d)?;
            std::fs::write(d.join("hits.tsv"), crate::latency_onset::tsv(&recs, &h))?;
        }
        return Ok(());
    }
    let run = a.run.as_deref().context("--run or --post-dir")?;
    anyhow::ensure!(a.matrix || a.post_arm.iter().all(|p| p.blank.is_none()), "--post-arm ..:blank=D: --matrix only");
    if a.filter {
        let filter = if a.filter_opts.is_empty() { vec![crate::latency_filter::Opts::default()] } else { a.filter_opts.clone() };
        let opts = crate::latency_filter_run::Opts { piece: a.piece, jobs: a.jobs, amateur: a.amateur, verify: a.verify, sets: a.sets.clone(), only: a.only.clone(), dump: a.dump.clone(), filter, cal: a.cal.clone(), heldout: a.heldout.clone() };
        return crate::latency_filter_run::run(run, &r, &a.post_arm, &opts);
    }
    if a.cause {
        let pick = if a.arms.is_empty() { vec!["A1".to_string()] } else { a.arms.clone() };
        let (arms, _) = crate::latency_arms::arms(&pick, &a.post_arm).map_err(anyhow::Error::msg)?;
        let opts = crate::latency_cause_run::Opts { piece: a.piece, jobs: a.jobs, amateur: a.amateur, verify: a.verify, sets: a.sets.clone(), only: a.only.clone(), modes: a.modes.clone(), dump: a.dump.clone(), hyp: a.hyp.clone() };
        return crate::latency_cause_run::run(run, &r, &arms, &a.post_arm, &opts);
    }
    if a.matrix {
        let (mut arms, rf) = crate::latency_arms::arms(&a.arms, &a.post_arm).map_err(anyhow::Error::msg)?;
        let oracles = crate::latency_oracle::add(&a.oracle, &mut arms, &a.post_arm).map_err(anyhow::Error::msg)?;
        let pds = crate::latency_pd::add(&a.pd, &mut arms, &a.post_arm).map_err(anyhow::Error::msg)?;
        let pair = a.pair.as_ref().map(|p| arms.iter().position(|x| x.name == p.as_str()).with_context(|| format!("--pair: no arm {p}"))).transpose()?;
        let (posts, cover, only) = (a.post_arm.clone(), a.cover, a.only.clone());
        let setup = crate::latency_matrix::Setup { modes: a.modes.clone(), verify: a.verify, verify_run: a.verify_run.clone(), arms, rf, posts, oracles, pds, cover, pair, only };
        return crate::latency_matrix::run(run, &r, recs, (a.piece, a.amateur, a.jobs), &a.sets, &setup, &a.out);
    }
    let gates: Vec<bool> = match a.gate.as_str() {
        "fixed" => vec![false],
        "old" => vec![true],
        "both" => vec![true, false],
        g => anyhow::bail!("--gate {g}: fixed, old or both"),
    };
    let mut first: Option<(Vec<Tally>, Vec<Tally>)> = None;
    for &c in &a.chunk {
        let l = listener(run, c)?;
        let mut fixed: Option<(Vec<Trace>, Vec<Front>)> = None;
        let mut old: Option<Vec<Trace>> = None;
        for &late in &gates {
            let (traces, fronts): (Vec<Trace>, Vec<Front>) = if a.offline {
                let law = Law::Chunk { c, late: usize::from(late) };
                par(&recs, a.jobs, |rec| {
                    let post = l.run(&l.fbank(&rec.samples));
                    (follow_law(&chain, &post.logp, (&post.energy, &post.voice), law, a.piece, rec.samples.len(), Display::On), Front::new(0.0))
                })
                .into_iter()
                .unzip()
            } else {
                par(&recs, a.jobs, |rec| live(&l, &chain, &rec.samples, a.piece, late, a.lead.display())).into_iter().unzip()
            };
            let how = if a.offline { "offline posteriors" } else { "live replay" };
            println!("== {} chunk {c}, {} gate, {} ms feed, {how}", run.display(), if late { "old" } else { "fixed" }, a.piece as f32 / 16.0);
            print!("{}", report(&all_hits(&recs, &traces), c));
            if late {
                old = Some(traces);
            } else {
                if let Some(dir) = &a.dump {
                    dump(dir, &recs, &traces, c)?;
                }
                fixed = Some((traces, fronts));
            }
        }
        if a.identity {
            identity(&l, &chain, &recs, &a, old, fixed.as_ref().map(|f| &f.0))?;
        }
        if !a.sliding.is_empty() {
            let fronts = match &fixed {
                Some((_, f)) if !a.offline => f,
                _ => &recs.iter().map(|x| live(&l, &chain, &x.samples, a.piece, false, Display::On).1).collect(),
            };
            crate::latency_x2::run(&l, &chain, &recs, fronts, &a.sliding, a.piece, a.jobs);
        }
        if a.long {
            let rs: Vec<usize> = a.sliding.iter().copied().filter(|&r| r < c).collect();
            let t = crate::latency_long::long(&l, &chain, a.piece, &rs, a.jobs)?;
            println!("== precision, chunk {c} (block: qv listen's messages; frame: every change, sent when its frame came out)");
            let b: Vec<Tally> = t.iter().map(|x| x.0).collect();
            let f: Vec<Tally> = t.iter().map(|x| x.1).collect();
            println!("{}", prec::line("block", &b));
            println!("{}", prec::line("per frame", &f));
            println!("{}", prec::diff("per frame - block", &b, &f));
            for (k, r) in rs.iter().enumerate() {
                let s: Vec<Tally> = t.iter().map(|x| x.2[k]).collect();
                println!("{}", prec::line(&format!("sliding R={r}"), &s));
                println!("{}", prec::diff(&format!("sliding R={r} - block"), &b, &s));
            }
            match &first {
                None => first = Some((b, f)),
                Some((b0, f0)) => {
                    println!("{}", prec::diff(&format!("block c{c} - c{}", a.chunk[0]), b0, &b));
                    println!("{}", prec::diff(&format!("per frame c{c} - c{}", a.chunk[0]), f0, &f));
                }
            }
        }
    }
    Ok(())
}

/// Posteriors with the old gate against the fixed one, and with `qv listen`'s former 100 ms feed against `--piece`.
fn identity(l: &Listener, chain: &Chain, recs: &[Recording], a: &LatencyArgs, old: Option<Vec<Trace>>, fixed: Option<&Vec<Trace>>) -> Result<()> {
    let run = |piece: usize, late: bool| par(recs, a.jobs, |rec| live(l, chain, &rec.samples, piece, late, Display::On).0);
    let fixed = fixed.map_or_else(|| run(a.piece, false), |f| f.iter().map(|t| Trace { logp: t.logp.clone(), ..Trace::default() }).collect());
    let old = old.unwrap_or_else(|| run(a.piece, true));
    let coarse = run(1600, false);
    for ((rec, f), (o, c)) in recs.iter().zip(&fixed).zip(old.iter().zip(&coarse)) {
        let n = f.logp.len().min(o.logp.len());
        let same = f.logp[..n].iter().zip(&o.logp[..n]).all(|(x, y)| x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()));
        let m = f.logp.len().min(c.logp.len());
        let worst = f.logp[..m].iter().zip(&c.logp[..m]).flat_map(|(x, y)| x.iter().zip(y).map(|(a, b)| (a.exp() - b.exp()).abs())).fold(0f32, f32::max);
        let argmax = |r: &Row| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let differ = f.logp[..m].iter().zip(&c.logp[..m]).filter(|(x, y)| argmax(x) != argmax(y)).count();
        println!(
            " {:<40} old vs fixed gate: {} of {} frames ({}) | 100 ms vs {} ms feed: max |dP| {worst:.2e}, argmax differs in {differ}/{m}",
            rec.name,
            if same { "bit-identical" } else { "DIFFERENT" },
            n,
            if f.logp.len() == o.logp.len() { "same count".to_string() } else { format!("{} vs {}", f.logp.len(), o.logp.len()) },
            a.piece as f32 / 16.0
        );
    }
    Ok(())
}
