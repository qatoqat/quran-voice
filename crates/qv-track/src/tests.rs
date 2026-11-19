use super::*;
use qv_text::reference::Reference;
use std::path::Path;

fn tracker() -> Option<Tracker> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    let r = Reference::load(&p).ok()?;
    Some(Tracker::new(Chain::new(&r), Options::default()))
}

/// Peaky CTC-like frames for chain positions `from..to`: one spike per unit, then blanks.
fn recite(t: &mut Tracker, from: usize, to: usize, frames_per_unit: usize, log: &mut Vec<Pointer>) {
    let units: Vec<u8> = t.chain().unit[from..to].to_vec();
    for u in units {
        for k in 0..frames_per_unit {
            let mut lp = [(0.002f32).ln(); C];
            if k == 0 {
                lp[u as usize] = 0.9f32.ln();
                lp[0] = 0.05f32.ln();
            } else {
                lp[0] = 0.95f32.ln();
            }
            if let Some(p) = t.push(&lp, 6.0) {
                log.push(p);
            }
        }
    }
}

fn silence(t: &mut Tracker, frames: usize) {
    let mut lp = [(0.001f32).ln(); C];
    lp[0] = 0.97f32.ln();
    for _ in 0..frames {
        t.push(&lp, 0.0);
    }
}

fn noise(t: &mut Tracker, frames: usize) {
    let lp = [(1.0 / C as f32).ln(); C];
    for _ in 0..frames {
        t.push(&lp, 6.0);
    }
}

fn word_pos(t: &Tracker, loc: (u16, u16, u16)) -> usize {
    let w = t.chain().loc.iter().position(|&l| l == loc).unwrap();
    t.chain().word_start[w] as usize
}

#[test]
fn follows_traces_back_drifts_and_relocates() {
    let Some(mut t) = tracker() else { return };
    let mut log = vec![];
    silence(&mut t, 30);
    let (a, b) = (word_pos(&t, (2, 2, 1)), word_pos(&t, (2, 5, 1)));
    recite(&mut t, a, b, 5, &mut log);
    let p = t.current().unwrap();
    assert_eq!((p.loc.0, p.loc.1), (2, 4), "{p:?}");
    assert_eq!(p.state, State::Locked);

    silence(&mut t, 15);
    let c = word_pos(&t, (2, 3, 1));
    recite(&mut t, c, c + 12, 5, &mut log);
    let p = t.current().unwrap();
    assert_eq!((p.loc.0, p.loc.1), (2, 3), "traceback: {p:?}");

    let before = t.current().unwrap().word;
    noise(&mut t, 125);
    let p = t.current().unwrap();
    assert!(p.word > before, "drift should advance: {p:?}");

    silence(&mut t, 20);
    let held = t.current().unwrap().word;
    silence(&mut t, 50);
    assert_eq!(t.current().unwrap().word, held, "silence must not drift");

    let d = word_pos(&t, (36, 2, 1));
    recite(&mut t, d, d + 30, 5, &mut log);
    let p = t.current().unwrap();
    assert_eq!(p.loc.0, 36, "relocate: {p:?}");
}

#[test]
fn aligns_and_flags_wrong_vowel() {
    let Some(t) = tracker() else { return };
    let ch = t.chain();
    let (a, b) = (word_pos(&t, (1, 2, 1)), word_pos(&t, (1, 3, 1)));
    let target = (a..b).find(|&j| !ch.opt[j] && qv_text::units::name(ch.unit[j]) == "a").unwrap();
    let mut frames: Vec<[f32; C]> = Vec::new();
    for j in a..b {
        let mut u = ch.unit[j];
        if j == target {
            u = qv_text::units::id("i");
        }
        let long = matches!(qv_text::units::name(u), "A" | "I" | "U");
        for f in 0..if long { 8 } else { 4 } {
            let mut lp = [(0.002f32).ln(); C];
            if f < 2 {
                lp[u as usize] = 0.9f32.ln();
            } else {
                lp[0] = 0.9f32.ln();
            }
            frames.push(lp);
        }
    }
    let spans = align::viterbi(ch, &frames, a, b);
    assert!(spans.len() >= b - a - 2, "{} of {}", spans.len(), b - a);
    let (found, h) = check::check(ch, &frames, &spans, None);
    assert!(found.iter().any(|f| f.pos == target && matches!(f.issue, check::Issue::Vowel { .. })), "{found:?}");
    let madd: Vec<f32> = found.iter().filter_map(|f| if let check::Issue::Madd { counts, .. } = f.issue { Some(counts) } else { None }).collect();
    assert!(madd.iter().all(|c| (*c - 2.0).abs() < 0.6), "{madd:?} h={h}");
}
