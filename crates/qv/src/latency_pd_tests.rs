use super::*;
use crate::infer::CLASSES;
use crate::latency_arms::arms;
use crate::latency_prec::Span;
use crate::latency_replay::follow_law;

fn chain() -> Option<Chain> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    Some(Chain::new(&qv_text::reference::Reference::load(&p).ok()?))
}

/// Peaky frames reading Ya-Sin from 36:2 for `words` words after 1 s of silence, then `junk` frames of phones read
/// in no ayah's order; and the word-level spans.
fn reading(ch: &Chain, words: u32, junk: usize) -> (Vec<Row>, Vec<f32>, Vec<Span>) {
    let w0 = ch.loc.iter().position(|&l| l == (36, 2, 1)).unwrap() as u32;
    let row = |u: Option<u8>| {
        let mut r = [0.002f32.ln(); CLASSES];
        match u {
            Some(u) => (r[0], r[u as usize]) = (0.05f32.ln(), 0.9f32.ln()),
            None => r[0] = 0.95f32.ln(),
        }
        r
    };
    let mut rows: Vec<Row> = (0..25).map(|_| row(None)).collect();
    let mut spans = Vec::new();
    for w in w0..w0 + words {
        spans.push((rows.len() as f32 * 0.04, w, w));
        let (a, b) = (ch.word_start[w as usize] as usize, ch.word_start[w as usize + 1] as usize);
        for &u in &ch.unit[a..b] {
            rows.extend([row(Some(u)), row(None)]);
        }
    }
    rows.extend((0..junk).map(|k| row((k % 2 == 0).then_some([3, 17, 9, 25, 3, 30][k / 2 % 6]))));
    let energy = (0..rows.len()).map(|k| if k < 25 { 0.0 } else { 6.0 }).collect();
    (rows, energy, spans)
}

#[test]
fn specs_name_their_arms_and_pick_a_base() {
    let p: crate::latency_arms::PostArm = "X7R1=/p:1:1.73".parse().unwrap();
    let (mut a, _) = arms(&["A1".into()], std::slice::from_ref(&p)).unwrap();
    let s = add(&["PD-all=land@0.5,3+veto+lost@-0.4+escape".into(), "PD-A1=lost/A1".into()], &mut a, &[p]).unwrap();
    let names: Vec<&str> = a.iter().map(|a| a.name).collect();
    assert_eq!(names, vec!["A1", "X7R1", "PD-all", "PD-A1"]);
    assert!(matches!((a[2].src, a[2].law, s[0].base, s[1].base), (Src::Pd(0), Law::Frame { r: 1 }, Src::Post(0), Src::C8)));
    assert_eq!((s[0].opts.land.map(|l| l.mu), s[0].opts.lost, s[1].opts.land), (Some(0.5), Some(-0.4), None));
    for bad in ["x", "PD=fly", "PD=lost/Z", "A1=lost"] {
        assert!(add(&[bad.into()], &mut a, &[]).is_err(), "{bad}");
    }
}

#[test]
fn switched_off_an_arm_replays_its_base_and_lost_holds_garbage_unlocked() {
    let Some(ch) = chain() else { return };
    let (rows, energy, spans) = reading(&ch, 30, 150);
    let voice = vec![f32::NAN; rows.len()];
    let feed = (160, rows.len() * 640 + 4000, Display::Off);
    let law = Law::Frame { r: 1 };
    let truth = Truth { spans: spans.clone(), late: 0.0, surah: 36 };
    let spec = |s: &str| Spec { opts: s.parse().unwrap(), base: Src::C8 };
    let plain = follow_law(&ch, &rows, (&energy, &voice), law, feed.0, feed.1, feed.2);
    let (off, c) = follow(&ch, &rows, (&energy, &voice), law, feed, (&spec("off"), Some(&truth), ""), |_, _| {});
    assert!(crate::latency_mtrace::same(&off, &plain) && c == Counts::default());
    let (dry, _) = follow(&ch, &rows, (&energy, &voice), law, feed, (&spec("land+veto+lost+escape+dry"), Some(&truth), ""), |_, _| {});
    assert!(crate::latency_mtrace::same(&dry, &plain), "dry decides and does nothing");
    let (lost, c) = follow(&ch, &rows, (&energy, &voice), law, feed, (&spec("lost@-0.3"), Some(&truth), ""), |_, _| {});
    let junk = rows.len() - 150;
    let locked = |tr: &Trace, r: std::ops::Range<usize>| tr.shown[r].iter().filter(|p| p.is_some_and(|p| p.state == State::Locked)).count();
    assert!(locked(&plain, junk + 40..rows.len()) > 0, "the plain arm stays Locked on the junk");
    assert_eq!(locked(&lost, junk + 40..rows.len()), 0);
    assert!(locked(&lost, 60..junk) > 100 && c.lost > 80, "{c:?}");
    let tentative = lost.shown.iter().filter(|p| p.is_some_and(|p| p.state == State::Tentative)).count();
    assert!(c.lost as usize <= tentative, "only frames a lock was shown Tentative count: {c:?} vs {tentative}");
}
