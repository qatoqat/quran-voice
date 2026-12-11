use super::*;
use crate::infer::CLASSES;
use crate::latency_arms::arms;
use crate::latency_items::{Item, Kind as Set};
use crate::latency_prec::Span;
use crate::latency_replay::follow_law;
use crate::latency_truth::{Recording, Word};

fn chain() -> Option<Chain> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    Some(Chain::new(&qv_text::reference::Reference::load(&p).ok()?))
}

/// Peaky frames reading Ya-Sin from 36:2 for `words` words after 1 s of silence, 1 s more of it after the first
/// `pause` words; and the word-level spans, from each word's first unit.
fn reading(ch: &Chain, words: u32, pause: u32) -> (Vec<Row>, Vec<f32>, Vec<Span>) {
    let w0 = ch.loc.iter().position(|&l| l == (36, 2, 1)).unwrap() as u32;
    let (mut rows, mut energy, mut spans) = (Vec::new(), Vec::new(), Vec::new());
    let quiet = |rows: &mut Vec<Row>, energy: &mut Vec<f32>| {
        for _ in 0..25 {
            let mut r = [0.002f32.ln(); CLASSES];
            r[0] = 0.95f32.ln();
            rows.push(r);
            energy.push(0.0);
        }
    };
    quiet(&mut rows, &mut energy);
    for w in w0..w0 + words {
        if w == w0 + pause {
            quiet(&mut rows, &mut energy);
        }
        spans.push((rows.len() as f32 * 0.04, w, w));
        let (a, b) = (ch.word_start[w as usize] as usize, ch.word_start[w as usize + 1] as usize);
        for &u in &ch.unit[a..b] {
            let mut r = [0.002f32.ln(); CLASSES];
            (r[0], r[u as usize]) = (0.05f32.ln(), 0.9f32.ln());
            let mut gap = [0.002f32.ln(); CLASSES];
            gap[0] = 0.95f32.ln();
            rows.extend([r, gap]);
            energy.extend([6.0, 6.0]);
        }
    }
    (rows, energy, spans)
}

const FEED: (usize, usize, Display) = (160, usize::MAX, Display::Off);
const LAW: Law = Law::Frame { r: 1 };

fn spec(s: &str) -> Spec {
    let (mut a, _) = arms(&["A1".into()], &[]).unwrap();
    add(&[s.into()], &mut a, &[]).unwrap().remove(0)
}

fn run(ch: &Chain, (rows, energy): (&[Row], &[f32]), s: &Spec, spans: &[Span]) -> (Trace, Counts) {
    let voice = vec![f32::NAN; rows.len()];
    let truth = Truth { spans: spans.to_vec(), late: 0.0, surah: 36 };
    let feed = (FEED.0, rows.len() * 640 + 4000, FEED.2);
    follow(ch, rows, (energy, &voice), LAW, feed, (s, Some(&truth)), |_, _| {})
}

#[test]
fn specs_name_their_arms_and_pick_a_base() {
    let p: crate::latency_arms::PostArm = "X7R1=/p:1:1.73".parse().unwrap();
    let (mut a, _) = arms(&["A1".into()], std::slice::from_ref(&p)).unwrap();
    let s = add(&["land+veto+escape".into(), "wrong@0.25".into(), "set/A1".into()], &mut a, &[p]).unwrap();
    let names: Vec<&str> = a.iter().map(|a| a.name).collect();
    assert_eq!(names, vec!["A1", "X7R1", "O-land+veto+escape", "O-wrong@0.25", "O-set/A1"]);
    assert!(matches!((a[2].src, a[2].law), (Src::Oracle(0), Law::Frame { r: 1 })) && a[2].frame_msgs);
    assert!(matches!((s[0].base, s[2].base, a[4].law), (Src::Post(0), Src::C8, Law::Chunk { c: 8, late: 0 })));
    assert_eq!((s[0].kinds, s[0].weight), (Kinds { land: true, veto: true, escape: true, ..Kinds::default() }, 1.0));
    assert_eq!((s[1].kinds, s[1].weight), (Kinds { land: true, emit: true, wrong: true, ..Kinds::default() }, 0.25));
    assert!(add(&["fly".into()], &mut a, &[]).is_err() && add(&["land/Z".into()], &mut a, &[]).is_err());
}

#[test]
fn everyayah_truth_is_by_ayah_and_a_prompt_mixes_in_probability() {
    let Some(ch) = chain() else { return };
    let w = |l| Word { loc: l, start: f32::INFINITY, end: 0.0 };
    let words = vec![Word { start: 0.5, ..w((2, 1, 1)) }, Word { start: 3.0, ..w((2, 2, 1)) }, w((2, 2, 2)), w((2, 2, 3))];
    let rec = Recording { name: String::new(), samples: vec![], words, onsets: vec![] };
    let it = Item { kind: Set::Onset, name: String::new(), reciter: None, wav: None, rec: Some(rec), words: vec![], paused: vec![], late: vec![], spans: vec![], surah: 2, end: 0.0, first: None, precise: false, jump: None };
    let at = |l| ch.loc.iter().position(|&x| x == l).unwrap() as u32;
    assert_eq!(Truth::of(&it, &ch, None).unwrap().spans, vec![(0.5, at((2, 1, 1)), at((2, 1, 1))), (3.0, at((2, 2, 1)), at((2, 2, 3)))]);
    let mut row = [0.01f32.ln(); CLASSES];
    row[0] = 0.5f32.ln();
    let p = mix(&row, 7, 0.5).unwrap();
    let total: f32 = p.iter().map(|v| v.exp()).sum::<f32>();
    assert!((p[7].exp() - (0.5 * 0.01 + 0.5)).abs() < 1e-6 && (total - (0.5 + 0.5 * row.iter().map(|v| v.exp()).sum::<f32>())).abs() < 1e-5);
    row[0] = 0.9f32.ln();
    assert!(mix(&row, 7, 0.5).is_none(), "a frame of blank is left as it is");
}

#[test]
fn without_truth_an_oracle_replays_its_base_and_with_it_the_past_never_reads_the_future() {
    let Some(ch) = chain() else { return };
    let (rows, energy, spans) = reading(&ch, 30, 12);
    let voice = vec![f32::NAN; rows.len()];
    let feed = (FEED.0, rows.len() * 640 + 4000, FEED.2);
    let all = spec("land+veto+escape+emit");
    let plain = follow_law(&ch, &rows, (&energy, &voice), LAW, feed.0, feed.1, feed.2);
    let (none, c) = follow(&ch, &rows, (&energy, &voice), LAW, feed, (&all, None), |_, _| {});
    assert!(crate::latency_mtrace::same(&none, &plain) && c == Counts::default());
    let unbegun: Vec<Span> = spans.iter().map(|&(s, a, b)| (s + 1e3, a, b)).collect();
    let (early, c) = run(&ch, (&rows, &energy), &all, &unbegun);
    assert!(crate::latency_mtrace::same(&early, &plain) && c == Counts::default(), "nothing is known before the first span");
    // The truth after `t` swapped for a far place: every frame out by `t` - 0.3 s is as before, and later ones are not.
    let t = spans[18].0 + 0.5;
    let far = ch.loc.iter().position(|&l| l == (2, 255, 1)).unwrap() as u32;
    let moved: Vec<Span> = spans.iter().map(|&s| if s.0 > t { (s.0, far, far) } else { s }).collect();
    let ((a, ca), (b, cb)) = (run(&ch, (&rows, &energy), &all, &spans), run(&ch, (&rows, &energy), &all, &moved));
    let out = a.release.partition_point(|&r| r as f32 / 16000.0 + 0.3 <= t);
    assert!(out > 0 && a.shown[..out] == b.shown[..out] && a.release == b.release);
    assert!((&a.shown[out..], &a.best[out..]) != (&b.shown[out..], &b.best[out..]) && cb.escapes > ca.escapes, "the far truth makes it escape");
}

#[test]
fn a_truth_held_by_h_vetoes_and_one_outside_it_escapes() {
    let Some(ch) = chain() else { return };
    let (rows, energy, spans) = reading(&ch, 30, 30);
    // Told the reader is a whole ayah on (H holds the next ayah's start), and then far away (H does not).
    let shift = |to: u32| -> Vec<Span> { spans.iter().map(|&(s, _, _)| (s, to, to)).collect() };
    let next = ch.verse_first_word[ch.verse[spans[8].1 as usize] as usize + 2];
    let far = ch.loc.iter().position(|&l| l == (2, 255, 1)).unwrap() as u32;
    let veto = spec("veto+escape");
    let (a, ca) = run(&ch, (&rows, &energy), &veto, &shift(next));
    let (_, cb) = run(&ch, (&rows, &energy), &veto, &shift(far));
    let (_, right) = run(&ch, (&rows, &energy), &veto, &spans);
    assert!(ca.vetoes > 0, "{ca:?}");
    assert!(cb.escapes > 0 && cb.vetoes == 0, "{cb:?}");
    assert_eq!((right.vetoes, right.escapes), (0, 0), "told the truth, nothing to veto or escape");
    assert!(a.shown.iter().any(|p| p.is_some_and(|p| p.state == State::Tentative)));
    // Told the reader is 4 words on: the top lags (a timing error, vetoed without the slack), and 14 on.
    let ahead = |d: u32| -> Vec<Span> { spans.iter().map(|&(s, a, b)| (s, a + d, b + d)).collect() };
    let ((_, lag), (_, far)) = (run(&ch, (&rows, &energy), &spec("veto"), &ahead(4)), run(&ch, (&rows, &energy), &spec("veto"), &ahead(14)));
    assert_eq!((lag.vetoes, far.vetoes > 0), (0, true), "{lag:?} {far:?}");
}

#[test]
fn only_a_truth_audio_can_tell_from_the_top_is_held_and_wrong_feeds_the_best_scored_other() {
    let Some(ch) = chain() else { return };
    let w = |l| ch.loc.iter().position(|&x| x == l).unwrap() as u32;
    let p = |l| ch.word_start[w(l) as usize] as usize;
    let tr = Truth { spans: vec![(0.0, w((2, 5, 1)), w((2, 5, 1)))], late: 0.0, surah: 2 };
    let now = tr.now(&ch, 1.0, 1.0).unwrap();
    let hy = |kind, l, equiv: Vec<usize>| Hyp { kind, anchor: p(l), equiv };
    let top = hy(Kind::Cont, (2, 1, 1), vec![]);
    assert!(!held(&ch, &[hy(Kind::Cont, (2, 1, 1), vec![p((2, 5, 1))])], &now), "an equivalent of the top");
    assert!(held(&ch, &[top.clone(), hy(Kind::NextAyah, (2, 5, 1), vec![])], &now));
    assert!(!held(&ch, &[top.clone(), hy(Kind::Twin, (2, 5, 1), vec![p((3, 1, 1))])], &now), "equivalents elsewhere: none can be picked");
    let h = [top, hy(Kind::SkipAyah, (2, 7, 1), vec![]), hy(Kind::BackAyah, (2, 5, 1), vec![]), hy(Kind::Mode, (2, 3, 1), vec![])];
    let mut rows = Vec::new();
    for &u in &ch.unit[p((2, 3, 1))..p((2, 3, 1)) + 8] {
        let mut r = [0.002f32.ln(); CLASSES];
        (r[0], r[u as usize]) = (0.05f32.ln(), 0.9f32.ln());
        rows.push(r);
    }
    assert_eq!(distractor(&ch, &h, &now, &rows), Some(p((2, 3, 1))), "the mode read, not the ayah after next");
}

#[test]
fn landings_wait_for_a_first_lock_unless_cold() {
    let Some(ch) = chain() else { return };
    let (rows, energy, spans) = reading(&ch, 30, 12);
    let voice = vec![f32::NAN; rows.len()];
    let plain = follow_law(&ch, &rows, (&energy, &voice), LAW, FEED.0, rows.len() * 640 + 4000, FEED.2);
    let first = |t: &Trace| t.shown.iter().position(|p| p.is_some_and(|p| p.state == State::Locked));
    let (warm, cw) = run(&ch, (&rows, &energy), &spec("land"), &spans);
    let (cold, cc) = run(&ch, (&rows, &energy), &spec("land+cold"), &spans);
    assert_eq!(first(&warm), first(&plain), "no landing before the first lock");
    assert!(cc.landed > cw.landed && first(&cold) <= first(&plain), "{cw:?} {cc:?}");
}
