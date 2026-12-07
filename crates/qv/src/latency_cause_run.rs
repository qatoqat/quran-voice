//! `qv bench-latency --cause`: latency_cause over the matrix's long and amateur items for c8 arms (A1) and
//! `--post-arm` arms on their existing posteriors, replayed as the matrix replays them; a table per arm, mode and set,
//! and per `--hyp` variant of H built at the same frames of the same replay.
use crate::infer::Listener;
use crate::latency::read_logp;
use crate::latency_arms::{Arm, Mode, PostArm, Src};
use crate::latency_cause::{self as cause, BEFORE, CAUSES, Cause, Text};
use crate::latency_items::{Item, Kind, items};
use crate::latency_mtrace::{lv, post_path, print};
use crate::latency_prec as prec;
use crate::latency_replay::{Display, Row, follow_law, follow_law_with, live};
use crate::latency_verify::{Verify, clips};
use anyhow::Result;
use qv_text::reference::Reference;
use qv_track::Chain;
use qv_track::hyp::{self, Hyp};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub struct Opts {
    pub piece: usize,
    pub jobs: usize,
    pub amateur: usize,
    pub verify: Verify,
    pub sets: Vec<String>,
    /// Items whose name holds one of these (all when empty).
    pub only: Vec<String>,
    pub modes: Vec<Mode>,
    pub dump: Option<PathBuf>,
    /// Variants of H's switchable members, each covered as the base is.
    pub hyp: Vec<hyp::Opts>,
}

struct Ep {
    t: f32,
    word: u32,
    truth: (u32, u32),
    cause: Cause,
    distinct: bool,
    /// Per H (the base, then each `--hyp`), at the start and `BEFORE` it: (a window reaches the truth ±1, an anchor
    /// is on it), None for an empty H; |H|; with QV_CAUSE_H, H's members (kind@place) at `BEFORE`.
    cover: Vec<[Option<(bool, bool)>; 2]>,
    k: Vec<[usize; 2]>,
    members: Vec<String>,
}

/// One item under one arm and mode.
struct Res {
    minutes: f64,
    wrong: f64,
    eps: Vec<Ep>,
    /// The replay that built H showed and sent what the plain one did.
    same: bool,
}

struct Ctx<'a> {
    l8: Listener,
    whole: Option<Mutex<Listener>>,
    chain: Chain,
    text: Text,
    arms: &'a [Arm],
    posts: &'a [PostArm],
    opts: &'a Opts,
}

fn one(cx: &Ctx, it: &Item, rows: &[Row], levels: (&[f32], &[f32]), arm: &Arm, feed: (usize, usize, Display)) -> Res {
    let ch = &cx.chain;
    let tr = follow_law(ch, rows, levels, arm.law, feed.0, feed.1, feed.2);
    let msgs = if arm.frame_msgs { tr.frame_msgs() } else { tr.msgs.clone() };
    let tally = prec::tally(&msgs, &it.spans, ch, it.surah, it.end);
    let starts = cause::starts(&msgs, &it.spans, ch, it.surah, it.end);
    let at = |t: f32| [cause::frame_at(&tr, t), cause::frame_at(&tr, t - BEFORE)];
    let nh = 1 + cx.opts.hyp.len();
    let mut sets: BTreeMap<usize, Vec<Vec<Hyp>>> = starts.iter().flat_map(|s| at(s.0)).flatten().map(|f| (f, vec![Vec::new(); nh])).collect();
    let tr2 = follow_law_with(ch, rows, levels, arm.law, feed, |f, t| {
        if let Some(hs) = sets.get_mut(&f) {
            t.hypotheses(&mut hs[0]);
            for (o, h) in cx.opts.hyp.iter().zip(&mut hs[1..]) {
                t.hypotheses_with(o, h);
            }
        }
    });
    let trace = std::env::var_os("QV_CAUSE_H").is_some();
    let same = print(&tr2) == print(&tr) && crate::latency_mtrace::same(&tr2, &tr);
    let jumps = cause::jumps(&tr);
    let eps = starts
        .iter()
        .map(|(t, p)| {
            let (c, distinct) = cause::classify(ch, &cx.text, &it.spans, &tr, &jumps, (*t, p));
            let truth = cause::truth_at(&it.spans, *t);
            let hs = at(*t).map(|f| f.and_then(|f| sets.get(&f)));
            let h = |v: usize| hs.map(|x| x.map(|x| &x[v]));
            let cover = (0..nh).map(|v| h(v).map(|h| h.and_then(|h| cause::covers(ch, h, truth)))).collect();
            let k = (0..nh).map(|v| h(v).map(|h| h.map_or(0, Vec::len))).collect();
            let members = if trace { (0..nh).map(|v| h(v)[1].map_or(String::new(), |h| hyp_text(ch, h))).collect() } else { vec![] };
            Ep { t: *t, word: p.word, truth, cause: c, distinct, cover, k, members }
        })
        .collect();
    Res { minutes: tally.minutes, wrong: tally.wrong, eps, same }
}

/// Per arm and mode (arm-major), or None when the item's precision is not scored.
fn run_item(cx: &Ctx, it: &Item) -> Result<Option<Vec<Res>>> {
    let x = it.samples()?;
    let (piece, n) = (cx.opts.piece, x.len());
    let (t8, f8) = live(&cx.l8, &cx.chain, &x, piece, false, Display::On);
    let posts: Vec<Vec<Row>> = cx.posts.iter().map(|p| read_logp(&post_path(p, it))).collect::<Result<_>>()?;
    let frames = posts.iter().map(Vec::len).max().unwrap_or(0).max(t8.logp.len());
    let lv8 = f8.levels(frames);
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
            Verify::Consensus => anyhow::bail!("--cause: --verify consensus needs the c4 and sliding streams; use whole, c8 or none"),
        };
        checked = it.checked(&ok);
        &checked
    } else {
        it
    };
    if !it.precise {
        return Ok(None);
    }
    let mut out = Vec::new();
    for a in cx.arms {
        let rows = match a.src {
            Src::C8 => &t8.logp,
            Src::Post(i) => &posts[i],
            _ => unreachable!("checked in run"),
        };
        for m in &cx.opts.modes {
            out.push(one(cx, it, rows, lv(&lv8), a, (piece, n, m.display(0.0))));
        }
    }
    Ok(Some(out))
}

fn pct(k: usize, n: usize) -> String {
    if n == 0 { "     -".into() } else { format!("{:6.1}", 100.0 * k as f64 / n as f64) }
}

/// H's members as kind@surah:ayah:word, equivalents after a '='.
fn hyp_text(ch: &Chain, h: &[Hyp]) -> String {
    let at = |p: usize| {
        let (s, a, w) = ch.loc[ch.word[p] as usize];
        format!("{s}:{a}:{w}")
    };
    h.iter().map(|x| x.places().map(at).collect::<Vec<_>>().join("=")).zip(h).map(|(p, x)| format!("{:?}@{p}", x.kind)).collect::<Vec<_>>().join(" ")
}

fn table(name: &str, rs: &[&Res], v: usize) -> String {
    let eps: Vec<&Ep> = rs.iter().flat_map(|r| &r.eps).collect();
    let (mins, wrong) = rs.iter().fold((0.0, 0.0), |(m, w), r| (m + r.minutes, w + r.wrong));
    let real = eps.iter().filter(|e| e.cause != Cause::Restart).count();
    let mut s = format!(
        "== cause: {name}: {} items, {mins:.1} min, {} episodes (latency_prec {wrong}), {:.3}/min, {:.3}/min without restart artifacts, replay building H identical: {}\n",
        rs.len(),
        eps.len(),
        eps.len() as f64 / mins.max(1e-9),
        real as f64 / mins.max(1e-9),
        if rs.iter().all(|r| r.same) { "yes" } else { "NO" }
    );
    s += "  cause                   n      %  cover@0 cover@-0.5s anchor@0 anchor@-0.5s distinct%  H=0@0 H=0@-0.5s (cover: H not empty)\n";
    let row = |label: &str, e: &[&Ep]| {
        let c = |f: &dyn Fn(&Ep) -> bool| pct(e.iter().filter(|x| f(x)).count(), e.len());
        let h = |i: usize, f: fn(&(bool, bool)) -> bool| {
            let k: Vec<bool> = e.iter().filter_map(|x| x.cover[v][i].as_ref().map(f)).collect();
            pct(k.iter().filter(|&&x| x).count(), k.len())
        };
        format!(
            "  {label:<20} {:>4} {}   {}      {}   {}       {}    {}  {}     {}\n",
            e.len(),
            pct(e.len(), eps.len()),
            h(0, |c| c.0),
            h(1, |c| c.0),
            h(0, |c| c.1),
            h(1, |c| c.1),
            c(&|x| x.distinct),
            c(&|x| x.cover[v][0].is_none()),
            c(&|x| x.cover[v][1].is_none())
        )
    };
    for k in CAUSES {
        s += &row(k.name(), &eps.iter().copied().filter(|e| e.cause == k).collect::<Vec<_>>());
    }
    s += &row("all", &eps);
    let mean = |i: usize| eps.iter().map(|e| e.k[v][i] as f64).sum::<f64>() / eps.len().max(1) as f64;
    let max = |i: usize| eps.iter().map(|e| e.k[v][i]).max().unwrap_or(0);
    let _ = writeln!(s, "  mean |H| {:.1} at the start, {:.1} at -{BEFORE} s (max {}, {})", mean(0), mean(1), max(0), max(1));
    s
}

/// The episodes of one arm and mode (`at` in each item's results) under H variant `v`, as a TSV.
fn tsv(cx: &Ctx, its: &[Item], outs: &[Option<Vec<Res>>], at: usize, v: usize) -> String {
    let mut tsv = String::from("item\tt\tshown\ttruth\tcause\tdistinct\tcover0\tcover1\tanchor0\tanchor1\tk0\tk1\n");
    for (it, o) in its.iter().zip(outs) {
        for e in o.as_ref().map_or(&[][..], |r| &r[at].eps) {
            let loc = |w: u32| cx.chain.loc[w as usize];
            let (s, y, w) = loc(e.word);
            let (ts, ty, tw) = loc(e.truth.0);
            let b = |x: bool| u8::from(x).to_string();
            let c = |i: usize, f: fn(&(bool, bool)) -> bool| e.cover[v][i].as_ref().map_or("-".into(), |x| b(f(x)));
            let (k, h) = (e.k[v], e.members.get(v).map_or(String::new(), |m| format!("\t{m}")));
            let _ = writeln!(tsv, "{}\t{:.2}\t{s}:{y}:{w}\t{ts}:{ty}:{tw}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}{h}", it.name, e.t, e.cause.name(), b(e.distinct), c(0, |x| x.0), c(1, |x| x.0), c(0, |x| x.1), c(1, |x| x.1), k[0], k[1]);
        }
    }
    tsv
}

pub fn run(run: &Path, r: &Reference, arms: &[Arm], posts: &[PostArm], opts: &Opts) -> Result<()> {
    anyhow::ensure!(arms.iter().all(|a| !a.ant_tent && a.blank.is_none() && matches!(a.src, Src::C8 | Src::Post(_))), "--cause: c8 arms (A0, A1) and --post-arm arms only");
    anyhow::ensure!(!opts.modes.iter().any(|m| matches!(m, Mode::Mic(_))), "--cause: modes on, off or bare");
    let chain = Chain::new(r);
    let sets: Vec<String> = opts.sets.iter().filter(|s| *s != "onset").cloned().collect();
    let all = items(r, &chain, Vec::new(), (opts.amateur, opts.jobs), &sets)?;
    let its: Vec<Item> = all.into_iter().filter(|i| opts.only.is_empty() || opts.only.iter().any(|o| i.name.contains(o.as_str()))).collect();
    eprintln!("cause: {} items", its.len());
    let mut l8 = Listener::load(run, None)?;
    l8.set_chunk(8)?;
    let amateur = its.iter().any(|i| i.kind.amateur());
    let whole = if amateur && opts.verify == Verify::Whole { Some(Mutex::new(Listener::load_burn(run, None)?)) } else { None };
    let cx = Ctx { l8, whole, text: Text::new(&chain), chain, arms, posts, opts };
    let outs: Vec<Option<Vec<Res>>> = crate::latency::par(&its, opts.jobs, |it| run_item(&cx, it)).into_iter().collect::<Result<_>>()?;
    let nm = opts.modes.len();
    let variants: Vec<String> = std::iter::once(String::new()).chain(opts.hyp.iter().map(|o| format!(" hyp={o}"))).collect();
    for (k, a) in arms.iter().enumerate() {
        for (m, mode) in opts.modes.iter().enumerate() {
            for (v, var) in variants.iter().enumerate() {
                for (kind, label) in [(Kind::Long, "long"), (Kind::Amateur, "amateur")] {
                    let rs: Vec<&Res> = its.iter().zip(&outs).filter(|(i, _)| i.kind == kind).filter_map(|(_, o)| o.as_ref().map(|r| &r[k * nm + m])).collect();
                    if !rs.is_empty() {
                        print!("{}", table(&format!("{} {} {label}{var}", a.name, mode.name()), &rs, v));
                    }
                }
                if let Some(d) = &opts.dump {
                    std::fs::create_dir_all(d)?;
                    let file = format!("cause-{}-{}{}.tsv", a.name, mode.name(), var.replace(" hyp=", "-"));
                    std::fs::write(d.join(file), tsv(&cx, &its, &outs, k * nm + m, v))?;
                }
            }
        }
    }
    let skipped = outs.iter().filter(|o| o.is_none()).count();
    println!("{skipped} amateur readings not scored for precision (a clip not holding its ayah, --verify {:?})", opts.verify);
    Ok(())
}
