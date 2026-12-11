use super::*;
use crate::{C, Options, Pointer};
use qv_text::reference::{Reference, Verse, Word};

/// Surah 2 of 8 ayahs, 4 words of 4 units each, made up: 2:3 and 2:6 open with the same three words (a look-alike
/// run, then they part), and 2:5 opens with hamzat al-wasl.
pub(crate) fn tiny() -> Chain {
    let mut r = Reference::default();
    for ayah in 1..=8u16 {
        r.verses.push(Verse { surah: 2, ayah, first_word: r.words.len() as u32, word_count: 4 });
        for pos in 1..=4u16 {
            let src = if ayah == 6 && pos < 4 { 3 } else { ayah };
            let mut x = (u64::from(src) * 131 + u64::from(pos) * 17) | 1;
            let units: Vec<u8> = (0..4)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    1 + ((x >> 33) % 34) as u8
                })
                .collect();
            let start = if (ayah, pos) == (5, 1) { [vec![35], units.clone()].concat() } else { units.clone() };
            let text = String::new();
            r.words.push(Word { surah: 2, ayah, pos, text: text.clone(), imlaei: text, connected: units.clone(), letters: vec![], madd: vec![], hold: vec![], pause: units, start });
        }
    }
    Chain::new(&r)
}

pub(crate) fn frame(u: Option<u8>) -> [f32; C] {
    let mut lp = [0.002f32.ln(); C];
    match u {
        Some(u) => {
            lp[u as usize] = 0.9f32.ln();
            lp[0] = 0.05f32.ln();
        }
        None => lp[0] = 0.95f32.ln(),
    }
    lp
}

/// Peaky frames reading positions `from..to`, 3 frames a unit.
pub(crate) fn reading(ch: &Chain, from: usize, to: usize) -> Vec<([f32; C], f32)> {
    ch.unit[from..to].iter().flat_map(|&u| [(frame(Some(u)), 6.0), (frame(None), 6.0), (frame(None), 6.0)]).collect()
}

pub(crate) fn vs(ch: &Chain, ayah: u16) -> usize {
    let w = ch.loc.iter().position(|&l| l == (2, ayah, 1)).unwrap();
    ch.word_start[w] as usize
}

fn locked_in_2_2() -> (Tracker, Vec<Hyp>) {
    let ch = tiny();
    let (from, to) = (vs(&ch, 1), vs(&ch, 2) + 6);
    let mut t = Tracker::new(ch.clone(), Options::default());
    for _ in 0..30 {
        t.push(&frame(None), 0.0);
    }
    for (lp, e) in reading(&ch, from, to) {
        t.push(&lp, e);
    }
    let mut h = Vec::new();
    t.hypotheses(&mut h);
    (t, h)
}

#[test]
fn a_cold_start_has_no_hypotheses() {
    let ch = tiny();
    let (a, b) = (ch.word[vs(&ch, 3)], ch.word[vs(&ch, 6)]);
    assert_eq!(ch.slide_edges().0, vec![(a + 2, b + 3), (b + 2, a + 3)], "the one look-alike run, both ways");
    let mut t = Tracker::new(ch, Options::default());
    let mut h = vec![Hyp { kind: Kind::Cont, anchor: 0, equiv: vec![] }];
    t.hypotheses(&mut h);
    assert!(h.is_empty());
    t.push(&frame(None), 0.0);
    t.hypotheses(&mut h);
    assert!(h.is_empty(), "nothing Locked yet");
}

#[test]
fn a_locked_reading_gets_the_chain_neighbours() {
    let (t, h) = locked_in_2_2();
    let ch = t.chain();
    assert_eq!(t.current().map(|p| p.state), Some(State::Locked));
    let j = t.top;
    let w = ch.word[j] as usize;
    assert_eq!(ch.loc[w].1, 2);
    assert_eq!((h[0].kind, h[0].anchor), (Kind::Cont, j));
    let has = |p: usize| h.iter().any(|x| x.places().any(|q| q == p));
    let ws = |w: usize| ch.word_start[w] as usize;
    for p in [ws(w + 2), ws(w + 3), ws(w), ws(w - 1), vs(ch, 2), vs(ch, 1), vs(ch, 3), vs(ch, 4)] {
        assert!(has(p), "{p} in {h:?}");
    }
    assert_eq!(h.iter().find(|x| x.anchor == vs(ch, 4)).map(|x| x.kind), Some(Kind::SkipAyah));
    assert!(h.len() <= K_LOCKED && !h.iter().any(|x| x.kind == Kind::Jump), "no jumps while following");
    for (a, x) in h.iter().enumerate() {
        for y in &h[a + 1..] {
            assert_ne!(x.units(ch), y.units(ch), "deduplicated by text");
        }
    }
}

#[test]
fn building_the_set_changes_nothing() {
    let ch = tiny();
    let mut ev = reading(&ch, vs(&ch, 1), vs(&ch, 3));
    ev.extend((0..20).map(|_| (frame(None), 0.0)));
    ev.extend(reading(&ch, vs(&ch, 5), vs(&ch, 6)));
    let (mut a, mut b) = (Tracker::new(ch.clone(), Options::default()), Tracker::new(ch, Options::default()));
    let mut h = Vec::new();
    let mut built = 0;
    for (lp, e) in &ev {
        let (pa, pb): (Option<Pointer>, Option<Pointer>) = (a.push(lp, *e), b.push(lp, *e));
        b.hypotheses(&mut h);
        built += usize::from(!h.is_empty());
        assert_eq!((pa, a.current(), a.best_word()), (pb, b.current(), b.best_word()));
        assert!(a.alpha.iter().zip(&b.alpha).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    assert!(built > 50);
}

#[test]
fn an_onset_opens_the_set_to_jumps_and_formulas_wait_for_a_pause_at_an_ayah_end() {
    let ch = tiny();
    let mut t = Tracker::new(ch.clone(), Options::default());
    for (lp, e) in reading(&ch, vs(&ch, 1), vs(&ch, 3)) {
        t.push(&lp, e);
    }
    for _ in 0..20 {
        t.push(&frame(None), 0.0);
    }
    let mut h = Vec::new();
    t.hypotheses(&mut h);
    assert!(h.len() <= K_OPEN && h.iter().any(|x| x.kind == Kind::Jump), "{h:?}");
    assert!(t.end_pause.is_some() && !h.iter().any(|x| x.kind == Kind::Formula), "this chain has no formulas");
    let next = vs(&ch, 3);
    assert!(h.iter().any(|x| x.kind == Kind::NextAyah && x.anchor == next));
}

#[test]
fn hamzat_al_wasl_gives_both_start_forms() {
    let ch = tiny();
    let mut t = Tracker::new(ch.clone(), Options::default());
    for (lp, e) in reading(&ch, vs(&ch, 3), vs(&ch, 5) - 2) {
        t.push(&lp, e);
    }
    let mut h = Vec::new();
    t.hypotheses(&mut h);
    let p = vs(&ch, 5);
    assert!(ch.wasl[p] && !ch.wasl[p + 1]);
    let next: Vec<usize> = h.iter().filter(|x| x.kind == Kind::NextAyah).map(|x| x.anchor).collect();
    assert_eq!(next, vec![p, p + 1], "{h:?}");
}

#[test]
fn look_alike_continuations_and_identical_windows() {
    let ch = tiny();
    let mut t = Tracker::new(ch.clone(), Options::default());
    for (lp, e) in reading(&ch, vs(&ch, 2), vs(&ch, 3) + 6) {
        t.push(&lp, e);
    }
    let mut h = Vec::new();
    t.hypotheses(&mut h);
    let twin_next = vs(&ch, 6) + 12;
    assert!(h.iter().any(|x| x.kind == Kind::Twin && x.anchor == twin_next), "{h:?}");
    let other = ch.word[vs(&ch, 6)] + 1;
    if let Some(p) = t.shown.as_mut() {
        (p.alts[0], p.n_alts) = (other, 1);
    }
    t.hypotheses(&mut h);
    assert!(h.iter().any(|x| x.kind == Kind::Mode && ch.word[x.anchor] == other), "the place shown's equivalent: {h:?}");
    let (a, b) = (vs(&ch, 3), vs(&ch, 6));
    assert_eq!(window(&ch, a).len(), L);
    let mut out = Vec::new();
    let mut set = Set { ch: &ch, ctx: &t.ctx, out: &mut out, cap: 2, formula: false };
    set.add(Kind::NextAyah, a);
    set.add(Kind::Jump, b);
    set.add(Kind::Jump, b);
    set.add(Kind::Jump, a + 1);
    set.add(Kind::Jump, a + 2);
    assert_eq!(out.len(), 2, "capped");
    assert_eq!((out[0].anchor, &out[0].equiv), (a, &vec![b]), "the same 12 units: one hypothesis, two places");
}
