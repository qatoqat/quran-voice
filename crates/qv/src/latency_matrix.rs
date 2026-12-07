//! `qv bench-latency --matrix`: every arm under every display mode, on posteriors computed once per stream (the
//! chunk-8 and chunk-4 live replays and their shifted grids), over the onset set, the long public sets and the amateur
//! readings, whose clips are checked by a listener no arm is built on. Each item is measured on its own thread;
//! latency_mreport pools and pairs the measures.
use crate::infer::Listener;
use crate::latency_arms::{Arm, Lat, Mode, PostArm, Src};
use crate::latency_cont::{self as cont, Cont};
use crate::latency_mhyp::{self as mhyp, HypM};
use crate::latency_msrc::Streams;
use crate::latency_oracle::{Counts, Spec, Truth};
use crate::latency_items::{Item, Kind, biases, items};
use crate::latency_jump_score::JumpM;
use crate::latency_onset::hits;
use crate::latency_phase::{at_lookahead, cpu_ns, grids, spike_phases};
use crate::latency_phase_score::{ReadM, score};
use crate::latency_prec::{self as prec, Tally};
use crate::latency_replay::{Display, Front, Row, Trace, live};
use crate::latency_mtrace::{level_diff, lv, post_in, post_path, posts_present, print, same};
use crate::latency_verify::{Verify, all_of, clips};
use crate::latency_truth::{Loc, Recording};
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::{Chain, State};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One onset: the first unit's posteriors out (a miss: deleted), Locked on the word, a message naming it.
pub struct OnsetM {
    pub pause: f64,
    pub post: Lat,
    pub locked: Lat,
    pub msg: Lat,
    /// The first unit's spike frame.
    pub spike: Option<usize>,
}

#[derive(Default)]
pub struct Meas {
    pub onsets: Vec<OnsetM>,
    pub cont: Option<Cont>,
    /// Cold start (s): Some(None) when never Locked correctly.
    pub cold: Option<Option<f64>>,
    pub tally: Option<Tally>,
    /// Frames shown Locked on a word past the filter's best word, on one more than a word past it, and frames shown
    /// Locked.
    pub ahead: (f64, f64, f64),
    pub tracker_ns: f64,
    pub model_ns: f64,
    pub steps: f64,
    /// Spike starts (a non-blank unit reaching P ≥ 0.5) by frame index mod 8.
    pub phase: [f64; 8],
    pub hyp: HypM,
    pub reading: Option<ReadM>,
    pub jumps: Option<JumpM>,
}

pub struct Out {
    pub kind: Kind,
    pub name: String,
    /// A jumps-set reading's plan (the bootstrap cluster of its readings by every reciter), an amateur2 reading's run.
    pub cluster: Option<String>,
    pub secs: f64,
    pub front_ns: f64,
    /// `[arm][mode]`, modes in the run's order.
    pub meas: Vec<Vec<Meas>>,
    /// Per onset: every arm and mode got the first unit's posteriors out, and was Locked on it after the onset.
    pub common: Vec<(bool, bool)>,
    /// A1 and A2 (lead on, those run) replayed from the shared posteriors show what the live replay showed, frame for
    /// frame.
    pub live: Vec<(&'static str, bool)>,
    /// `[arm][mode]`: showed and sent exactly what the first mode did.
    pub mode_same: Vec<Vec<bool>>,
    /// Amateur clips holding their ayah, holding and opening with it, of all.
    pub verified: (usize, usize, usize),
    /// Feature rows whose level match differs between the c8 and c4 fronts (each held by its own tracker), of all, and
    /// the largest difference (log-mel).
    pub level: (usize, usize, f32),
}

/// What the matrix runs: display modes (the first is the reference) and the amateur clips' judge.
pub struct Setup {
    pub modes: Vec<Mode>,
    pub verify: Verify,
    /// The run judging under `Verify::Whole` instead of the matrix's own.
    pub verify_run: Option<PathBuf>,
    /// The arms run (`latency_arms::arms`), A1's index, and the posterior-dir arms' files.
    pub arms: Vec<Arm>,
    pub rf: usize,
    pub posts: Vec<PostArm>,
    /// The oracle arms' specs (latency_oracle), the hypothesis-set cover columns (a second replay per arm), the arm
    /// paired against besides A1, and the items run (those whose name holds one of `only`; all when empty).
    pub oracles: Vec<Spec>,
    /// M1's arms (latency_pd).
    pub pds: Vec<crate::latency_pd::Spec>,
    pub cover: bool,
    pub pair: Option<usize>,
    pub only: Vec<String>,
}

struct Ctx<'a> {
    l8: Listener,
    l4: Listener,
    whole: Option<Mutex<Listener>>,
    chain: Chain,
    piece: usize,
    known: HashSet<Loc>,
    bias: &'a BTreeMap<String, (f32, f32, f32, usize)>,
    setup: &'a Setup,
}

fn measure(it: &Item, tr: &Trace, frame_msgs: bool, cx: &Ctx, ph: Option<&crate::latency_phase_tl::Input>) -> Meas {
    let msgs = if frame_msgs { tr.frame_msgs() } else { tr.msgs.clone() };
    let onsets = it.rec.as_ref().map_or(vec![], |rec: &Recording| {
        hits(rec, tr, &msgs)
            .iter()
            .map(|h| OnsetM { pause: h.pause, post: Lat::of(h.out_a, false, h.o), locked: Lat::of(h.out_b, h.pre, h.o), msg: Lat::of(h.msg, h.mpre, h.o), spike: h.ja })
            .collect()
    });
    let cont = it.reciter.as_ref().map(|r| cont::continuous(tr, &it.words, &it.paused, cx.bias[r].0, |l| cx.known.contains(&l)));
    let cold = it.first.filter(|_| !it.spans.is_empty()).map(|first| cont::cold(tr, first, |t, p| prec::formula(&cx.chain, p, it.surah) || prec::off(&it.spans, t, p.word) == 0));
    let tally = (matches!(it.kind, Kind::Long | Kind::Amateur | Kind::Amateur2) && it.precise).then(|| prec::tally(&msgs, &it.spans, &cx.chain, it.surah, it.end));
    let locked = tr.shown.iter().zip(&tr.best).filter_map(|(p, &b)| p.filter(|p| p.state == State::Locked).map(|p| p.word.saturating_sub(b)));
    let ahead = locked.fold((0.0, 0.0, 0.0), |(a, f, n), d| (a + f64::from(u8::from(d > 0)), f + f64::from(u8::from(d > 1)), n + 1.0));
    let ev: Vec<(f32, qv_track::Pointer)> = msgs.iter().map(|m| (m.0 as f32 / 16000.0, m.1)).collect();
    let formula = |p: &qv_track::Pointer| prec::formula(&cx.chain, p, it.surah);
    let reading = ph.map(|(spans, runs, n)| score(&ev, spans, runs, *n, formula));
    let jumps = it.jump.as_ref().zip(ph).map(|(jt, (spans, runs, n))| crate::latency_jump_score::score(&ev, jt, spans, runs, *n, formula));
    Meas { onsets, cont, cold, tally, ahead, phase: spike_phases(&tr.logp), reading, jumps, ..Meas::default() }
}

/// An amateur reading's clips judged by `Setup::verify`; `streams`: every stream an arm is built on, c8 first.
fn judge(cx: &Ctx, it: &Item, x: &[f32], streams: &[&[Row]]) -> Vec<(bool, bool)> {
    match cx.setup.verify {
        Verify::None => vec![(true, true); it.spans.len()],
        Verify::C8 => clips(&cx.chain, streams[0], &it.spans, it.end),
        Verify::Consensus => all_of(&cx.chain, streams, &it.spans, it.end),
        Verify::Whole => {
            let w = cx.whole.as_ref().expect("whole listener").lock().unwrap();
            let lp = w.run_whole(&w.fbank(x), None);
            drop(w);
            clips(&cx.chain, &lp, &it.spans, it.end)
        }
    }
}

fn run_item(it: &Item, cx: &Ctx) -> Result<Out> {
    let x = it.samples()?;
    let (piece, n) = (cx.piece, x.len());
    let t = cpu_ns();
    drop(Front::of(&x, cx.l8.speech_level, piece));
    let front_ns = (cpu_ns() - t) as f64;
    let (t8, f8) = live(&cx.l8, &cx.chain, &x, piece, false, Display::On);
    let (t4, f4) = live(&cx.l4, &cx.chain, &x, piece, false, Display::On);
    let arms = &cx.setup.arms;
    let need = |f: fn(&Src) -> bool| arms.iter().any(|a| f(&a.src));
    let (g8, ns8, st8) = grids(&cx.l8, &f8.feats, if need(|s| matches!(s, Src::S8(_))) { 8 } else { 1 });
    let (g4, ns4, st4) = grids(&cx.l4, &f4.feats, if need(|s| matches!(s, Src::S4(_) | Src::Hybrid)) { 4 } else { 1 });
    let ahead = |g: &[Vec<Row>]| -> Vec<Vec<Row>> { if g.len() == 1 { vec![] } else { (1..=3).map(|r| at_lookahead(g, r)).collect() } };
    let (s8, s4) = (ahead(&g8), ahead(&g4));
    drop((g8, g4));
    let posts: Vec<Vec<Row>> = cx.setup.posts.iter().map(|p| crate::latency::read_logp(&post_path(p, it))).collect::<Result<_>>()?;
    let fast: Vec<Option<Vec<Row>>> = cx.setup.posts.iter().map(|p| p.gate.as_ref().map(|g| crate::latency::read_logp(&post_in(&g.fast_dir, it))).transpose()).collect::<Result<_>>()?;
    let len = |v: &[Vec<Row>]| v.iter().map(Vec::len).max().unwrap_or(0);
    let frames = len(&s8).max(len(&s4)).max(len(&posts)).max(t8.logp.len()).max(t4.logp.len());
    let (lv8, lv4) = (f8.levels(frames), f4.levels(frames));
    let checked;
    let (it, verified) = if it.kind.amateur() {
        let streams: Vec<&[Row]> = [&t8.logp, &t4.logp].into_iter().chain(&s8).chain(&s4).map(Vec::as_slice).collect();
        let ok = judge(cx, it, &x, &streams);
        checked = it.checked(&ok);
        (&checked, (ok.iter().filter(|x| x.0).count(), ok.iter().filter(|x| x.0 && x.1).count(), ok.len()))
    } else {
        (it, (0, 0, 0))
    };
    let ph = crate::latency_phase_tl::input(it, &x);
    let ss = Streams { chain: &cx.chain, name: &it.name, setup: cx.setup, piece, n, t8: &t8.logp, t4: &t4.logp, s8: &s8, s4: &s4, posts: &posts, fast: &fast, lv8: lv(&lv8), lv4: lv(&lv4), ns8: &ns8, st8: &st8, ns4: &ns4, st4: &st4 };
    let truth = Truth::of(it, &cx.chain, it.reciter.as_ref().and_then(|r| cx.bias.get(r)).filter(|b| b.3 > 0).map(|b| b.0));
    let modes = &cx.setup.modes;
    let mut meas: Vec<Vec<Meas>> = arms.iter().map(|_| Vec::new()).collect();
    let mut prints: Vec<Vec<u64>> = arms.iter().map(|_| Vec::new()).collect();
    let mut live = Vec::new();
    for &mode in modes {
        let mut traces: Vec<Option<(Trace, f64, Option<Counts>)>> = arms.iter().map(|_| None).collect();
        for (k, a) in arms.iter().enumerate() {
            let d = mode.display(ss.compute(a.src));
            if a.reuse.is_none() {
                let t = cpu_ns();
                let (tr, counts) = ss.replay(a, d, truth.as_ref(), None).expect("a replay without a hook");
                traces[k] = Some((tr, (cpu_ns() - t) as f64, counts));
            }
            let (tr, ns, counts) = traces[a.reuse.unwrap_or(k)].as_ref().unwrap();
            let mut m = measure(it, tr, a.frame_msgs, cx, ph.as_ref());
            (m.model_ns, m.steps) = ss.cost(a.src);
            m.tracker_ns = *ns;
            if cx.setup.cover {
                let msgs = if a.frame_msgs { tr.frame_msgs() } else { tr.msgs.clone() };
                m.hyp = mhyp::cover(&ss, it, a, d, truth.as_ref(), (tr, &msgs)).unwrap_or_default();
            }
            m.hyp.land = it.rec.as_ref().map_or(vec![], |r| mhyp::land(r, tr));
            m.hyp.oracle = *counts;
            if let Src::Gated(i) = a.src {
                let ons: Vec<f32> = it.rec.iter().flat_map(|r| r.onsets.iter().map(|o| o.t)).collect();
                crate::latency_gate::log(&[a.name, &mode.name(), &it.name], tr, (fast[i].as_deref().unwrap_or(&[]), &posts[i]), &ons);
            }
            meas[k].push(m);
            prints[k].push(print(tr));
        }
        if mode == Mode::On {
            for (name, t) in [("A1", &t8), ("A2", &t4)] {
                if let Some(k) = arms.iter().position(|a| a.name == name) {
                    live.push((name, same(&traces[k].as_ref().unwrap().0, t)));
                }
            }
        }
    }
    let mode_same = prints.iter().map(|p| p.iter().map(|&x| x == p[0]).collect()).collect();
    // Oracles are bounds, not arms; M1's, N3's and the +antT arms are left out too, so adding them changes no other arm's
    // columns: the onsets every arm reached leave them out.
    let all = || meas.iter().zip(arms).filter(|(_, a)| !a.ant_tent && !matches!(a.src, Src::Oracle(_) | Src::Pd(_) | Src::Gated(_))).flat_map(|(m, _)| m);
    let common = (0..meas[0][0].onsets.len()).map(|j| (all().all(|m| m.onsets[j].post.found().is_some()), all().all(|m| m.onsets[j].locked.found().is_some()))).collect();
    let level = level_diff(&f8.feats, &f4.feats);
    Ok(Out { kind: it.kind, name: it.name.clone(), cluster: it.cluster(), secs: n as f64 / 16000.0, front_ns, meas, common, live, mode_same, verified, level })
}

/// Items on `jobs` threads, longest first, results in item order.
fn work(items: &[Item], cx: &Ctx, jobs: usize) -> Result<Vec<Out>> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(items[i].wav.as_ref().map_or(0, |w| std::fs::metadata(w).map_or(0, |m| m.len())).max(items[i].rec.as_ref().map_or(0, |r| 4 * r.samples.len() as u64))));
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let slots: Mutex<Vec<Option<Result<Out>>>> = Mutex::new(items.iter().map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| {
                while let Some(&i) = order.get(next.fetch_add(1, Ordering::SeqCst)) {
                    let got = run_item(&items[i], cx);
                    eprintln!("[{}/{}] {}", done.fetch_add(1, Ordering::SeqCst) + 1, items.len(), items[i].name);
                    slots.lock().unwrap()[i] = Some(got);
                }
            });
        }
    });
    slots.into_inner().unwrap().into_iter().map(|x| x.unwrap()).collect()
}

pub fn run(run: &Path, r: &Reference, recs: Vec<Recording>, (piece, amateur, jobs): (usize, usize, usize), sets: &[String], setup: &Setup, out: &Path) -> Result<()> {
    anyhow::ensure!(setup.modes.first() == Some(&Mode::On), "--modes: the first is the reference and must be on");
    let chain = Chain::new(r);
    let mut items = items(r, &chain, recs, (amateur, jobs), sets)?;
    items.retain(|i| crate::latency_sets2::picked(&setup.only, &i.name));
    posts_present(&setup.posts, &items)?;
    let bias = biases(&items);
    eprintln!("matrix: {} items ({} amateur readings)", items.len(), items.iter().filter(|i| i.kind.amateur()).count());
    let (mut l8, mut l4) = (Listener::load(run, None)?, Listener::load(run, None)?);
    l8.set_chunk(8)?;
    l4.set_chunk(4)?;
    let amateur = items.iter().any(|i| i.kind.amateur());
    let judge = setup.verify_run.as_deref().unwrap_or(run);
    let whole = if amateur && setup.verify == Verify::Whole { Some(Mutex::new(Listener::load_burn(judge, None)?)) } else { None };
    let known = chain.loc.iter().copied().collect();
    let cx = Ctx { l8, l4, whole, chain, piece, known, bias: &bias, setup };
    let mut outs = work(&items, &cx, jobs)?;
    let names: Vec<String> = setup.modes.iter().map(|m| m.name()).collect();
    let by = setup.verify_run.as_ref().map_or(String::new(), |v| format!(" ({})", v.display()));
    let model = format!("{} piece {piece} samples, amateur clips judged by {:?}{by}", run.display(), setup.verify);
    let modes: Vec<&str> = names.iter().map(String::as_str).collect();
    let arms = (&setup.arms[..], setup.rf, setup.pair);
    if std::env::var("QV_AM2_CLUSTER").is_ok_and(|v| v == "both") {
        // amateur2 with one cluster per run (the first evalx report's) beside the blocks, as a sensitivity check.
        crate::latency_mreport::report(&outs, &bias, &modes, arms, &model, &out.with_extension("runs.json"), false)?;
    }
    crate::latency_sets2::blocks(&mut outs);
    crate::latency_mreport::report(&outs, &bias, &modes, arms, &model, out, true)
}
