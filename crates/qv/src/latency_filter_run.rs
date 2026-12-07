//! `qv bench-latency --filter` (N1a): for each `--post-arm` (and `--cal` variant) on the long and amateur items, the
//! tracker replayed as the matrix replays it, its flow weights fed to the closed-graph filter (latency_filter) under each
//! `--filter-opts`; per event (stamped word starts, onsets, a reading's cold start) the filter loss, the plain CTC loss
//! of the event's word (amateur: ayah) and what the tracker showed in the 2 s after it.
use crate::infer::Listener;
use crate::latency::read_logp;
use crate::latency_arms::PostArm;
use crate::latency_cause as cause;
use crate::latency_filter::{self as flt, Closed};
use crate::latency_filter_ctc::ctc;
use crate::latency_filter_events::{Cal, Def, Event, calibrate, defs, outcome};
use crate::latency_items::{Item, Kind, biases, items};
use crate::latency_mtrace::{lv, post_path};
use crate::latency_prec as prec;
use crate::latency_replay::{Display, Law, Row, follow_law_with, live};
use crate::latency_verify::{Verify, clips};
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::{Chain, Pointer};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub struct Opts {
    pub piece: usize,
    pub jobs: usize,
    pub amateur: usize,
    pub verify: Verify,
    pub sets: Vec<String>,
    pub only: Vec<String>,
    pub dump: Option<PathBuf>,
    pub filter: Vec<flt::Opts>,
    pub cal: Vec<Cal>,
    pub heldout: Vec<(String, f64)>,
}

pub struct Ev {
    pub kind: Event,
    pub t: f32,
    pub ctc: Option<f64>,
    /// Per --filter-opts: the loss, and the mean masses (truth, far, formula, sink).
    pub loss: Vec<f64>,
    pub mass: Vec<[f32; 4]>,
    /// In [t, t + 2 s): a wrong-place episode began; the place shown was wrong at some point; 3 x wrong s + unlocked s.
    pub new_wrong: bool,
    pub any_wrong: bool,
    pub cost: f64,
}

pub struct ArmRes {
    pub minutes: f64,
    pub wrong: f64,
    pub ev: Vec<Ev>,
}

pub struct ItemRes {
    pub name: String,
    pub long: bool,
    pub arms: Vec<ArmRes>,
}

/// An arm's name, its --post-arm and calibration (kappa, d).
type Var = (String, usize, Option<(f32, f32)>);

/// One item as every arm sees it: the truth, the events, the closed graph, the levels and the samples heard.
struct Scene<'a> {
    it: &'a Item,
    defs: Vec<Def>,
    g: Closed,
    levels: (&'a [f32], &'a [f32]),
    n: usize,
}

struct Ctx<'a> {
    l8: Listener,
    whole: Option<Mutex<Listener>>,
    chain: Chain,
    edges: Vec<(u32, u32)>,
    at: HashMap<(u16, u16, u16), u32>,
    bias: BTreeMap<String, (f32, f32, f32, usize)>,
    posts: &'a [PostArm],
    vars: Vec<Var>,
    opts: &'a Opts,
}

fn one(cx: &Ctx, sc: &Scene, rows: &[Row], r: usize) -> ArmRes {
    let (ch, it, g) = (&cx.chain, sc.it, &sc.g);
    let mut weights = vec![qv_track::filter::Weights::default(); rows.len()];
    let tr = follow_law_with(ch, rows, sc.levels, Law::Frame { r }, (cx.opts.piece, sc.n, Display::On), |f, t| weights[f] = t.weights());
    let msgs: Vec<(f32, Pointer)> = tr.frame_msgs().iter().map(|m| (m.0 as f32 / 16000.0, m.1)).collect();
    let tally = prec::tally(&tr.frame_msgs(), &it.spans, ch, it.surah, it.end);
    let starts: Vec<f32> = cause::starts(&tr.frame_msgs(), &it.spans, ch, it.surah, it.end).iter().map(|s| s.0).collect();
    let out = tr.release.len();
    let times: Vec<f32> = tr.release.iter().map(|&x| x as f32 / 16000.0).collect();
    let fw = &cx.opts.filter;
    let first: Vec<usize> = (0..fw.len()).map(|k| (0..=k).find(|&i| fw[i].same_forward(&fw[k])).unwrap()).collect();
    let runs: Vec<Vec<flt::Mass>> = fw.iter().enumerate().map(|(k, o)| if first[k] < k { Vec::new() } else { g.run(ch, &rows[..out], &weights[..out], &times, (&it.spans, it.surah), o) }).collect();
    let ev = sc.defs.iter().filter_map(|d| {
        let from = times.partition_point(|&x| x < d.t);
        if from >= out {
            return None;
        }
        let (loss, mass) = fw.iter().enumerate().map(|(k, o)| {
            let m = &runs[first[k]];
            let w = &m[from..times.partition_point(|&x| x < d.t + o.win).max(from + 1)];
            let k = w.len() as f64;
            let l = w.iter().map(|x| x.loss(o)).sum::<f64>() / k;
            let avg = |f: fn(&flt::Mass) -> f32| (w.iter().map(|x| f64::from(f(x))).sum::<f64>() / k) as f32;
            (l, [avg(|x| x.truth), avg(|x| x.far), avg(|x| x.formula), avg(|x| x.sink)])
        }).unzip();
        let fr = &rows[d.frames.0.min(rows.len())..d.frames.1.min(rows.len())];
        let (new_wrong, any_wrong, cost) = outcome(&msgs, it, ch, d.t, &starts);
        Some(Ev { kind: d.kind, t: d.t, ctc: ctc(ch, d.units, fr), loss, mass, new_wrong, any_wrong, cost })
    }).collect();
    ArmRes { minutes: tally.minutes, wrong: tally.wrong, ev }
}

fn run_item(cx: &Ctx, it: &Item) -> Result<Option<ItemRes>> {
    let x = it.samples()?;
    let (t8, f8) = live(&cx.l8, &cx.chain, &x, cx.opts.piece, false, Display::On);
    let posts: Vec<Vec<Row>> = cx.posts.iter().map(|p| read_logp(&post_path(p, it))).collect::<Result<_>>()?;
    let lv8 = f8.levels(posts.iter().map(Vec::len).max().unwrap_or(0).max(t8.logp.len()));
    let checked;
    let it = if it.kind.amateur() {
        let ok = match cx.opts.verify {
            Verify::None => vec![(true, true); it.spans.len()],
            Verify::C8 => clips(&cx.chain, &t8.logp, &it.spans, it.end),
            Verify::Whole => {
                let w = cx.whole.as_ref().expect("whole listener").lock().unwrap();
                let lp = w.run_whole(&w.fbank(&x), None);
                drop(w);
                clips(&cx.chain, &lp, &it.spans, it.end)
            }
            Verify::Consensus => anyhow::bail!("--filter: --verify whole, c8 or none"),
        };
        checked = it.checked(&ok);
        &checked
    } else {
        it
    };
    if !it.precise || it.spans.is_empty() {
        return Ok(None);
    }
    let bias = it.reciter.as_ref().map_or(0.0, |r| cx.bias.get(r).map_or(0.0, |b| b.0));
    let sc = Scene { it, defs: defs(&cx.chain, it, bias, &cx.at), g: flt::closed(&cx.chain, &it.spans, &cx.edges), levels: lv(&lv8), n: x.len() };
    let arms = cx.vars.iter().map(|(_, i, cal)| {
        let cal_rows;
        let rows = match cal {
            Some((k, d)) => {
                cal_rows = calibrate(&posts[*i], *k, *d);
                &cal_rows
            }
            None => &posts[*i],
        };
        one(cx, &sc, rows, cx.posts[*i].r)
    }).collect();
    Ok(Some(ItemRes { name: it.name.clone(), long: it.kind == Kind::Long, arms }))
}

pub fn run(run: &Path, r: &Reference, posts: &[PostArm], opts: &Opts) -> Result<()> {
    anyhow::ensure!(!posts.is_empty() && posts.iter().all(|p| p.gate.is_none()), "--filter: ungated --post-arm arms only");
    let chain = Chain::new(r);
    let mut vars: Vec<Var> = posts.iter().enumerate().map(|(i, p)| (p.name.clone(), i, None)).collect();
    for c in &opts.cal {
        let i = posts.iter().position(|p| p.name == c.arm).ok_or_else(|| anyhow::anyhow!("--cal: no --post-arm {}", c.arm))?;
        vars.push((format!("{}@{}:{}", c.arm, c.kappa, c.d), i, Some((c.kappa, c.d))));
    }
    let sets: Vec<String> = opts.sets.iter().filter(|s| *s != "onset").cloned().collect();
    let all = items(r, &chain, Vec::new(), (opts.amateur, opts.jobs), &sets)?;
    let its: Vec<Item> = all.into_iter().filter(|i| opts.only.is_empty() || opts.only.iter().any(|o| i.name.contains(o.as_str()))).collect();
    crate::latency_mtrace::posts_present(posts, &its)?;
    eprintln!("filter: {} items, {} arms, {} filter settings", its.len(), vars.len(), opts.filter.len());
    let mut l8 = Listener::load(run, None)?;
    l8.set_chunk(8)?;
    let amateur = its.iter().any(|i| i.kind.amateur());
    let whole = if amateur && opts.verify == Verify::Whole { Some(Mutex::new(Listener::load_burn(run, None)?)) } else { None };
    let at = chain.loc.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect();
    let edges = chain.slide_edges().0;
    let cx = Ctx { l8, whole, bias: biases(&its), chain, edges, at, posts, vars, opts };
    let outs: Vec<Option<ItemRes>> = crate::latency::par(&its, opts.jobs, |it| run_item(&cx, it)).into_iter().collect::<Result<_>>()?;
    let res: Vec<ItemRes> = outs.into_iter().flatten().collect();
    let names: Vec<String> = cx.vars.iter().map(|v| v.0.clone()).collect();
    print!("{}", crate::latency_filter_report::report(&names, &res, opts));
    if let Some(d) = &opts.dump {
        crate::latency_filter_report::dump(d, &names, &res, opts)?;
    }
    Ok(())
}
