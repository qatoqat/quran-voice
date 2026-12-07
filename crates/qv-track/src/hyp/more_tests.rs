use super::tests::{frame, reading, tiny, vs};
use super::more::SPAN;
use super::*;
use crate::Options;

fn locked_in(ch: &Chain, from: usize, to: usize) -> Tracker {
    let mut t = Tracker::new(ch.clone(), Options::default());
    for _ in 0..30 {
        t.push(&frame(None), 0.0);
    }
    for (lp, e) in reading(ch, from, to) {
        t.push(&lp, e);
    }
    t
}

fn has(h: &[Hyp], p: usize) -> bool {
    h.iter().any(|x| x.places().any(|q| q == p))
}

#[test]
fn switched_off_the_set_is_the_old_one_and_switched_on_it_only_grows() {
    let ch = tiny();
    let t = locked_in(&ch, vs(&ch, 1), vs(&ch, 2) + 6);
    let (mut base, mut off, mut on) = (Vec::new(), Vec::new(), Vec::new());
    t.hypotheses(&mut base);
    t.hypotheses_with(&Opts::default(), &mut off);
    t.hypotheses_with(&"fwd5+backw3+echo40+basmala8".parse().unwrap(), &mut on);
    assert_eq!(base, off);
    assert!(on.len() > base.len() && on.len() <= K_LOCKED);
    for (a, b) in base.iter().zip(&on) {
        assert_eq!((a.kind, a.anchor), (b.kind, b.anchor));
    }
    let w = ch.word[t.top] as usize;
    let ws = |w: usize| ch.word_start[w] as usize;
    assert!(has(&on, ws(w - 2)) && !has(&base, ws(w - 2)));
    assert!([5, 7].iter().all(|&a| has(&on, vs(&ch, a)) && !has(&base, vs(&ch, a))), "ayah starts v+3, v+5: {on:?}");
    assert!(has(&on, vs(&ch, 6)), "v+4 opens as 2:3 does: an equivalent");
}

#[test]
fn an_echo_is_the_same_phrase_said_nearby() {
    let ch = tiny();
    let t = locked_in(&ch, vs(&ch, 2), vs(&ch, 3) + 7);
    let mut h = Vec::new();
    t.hypotheses_with(&"echo40".parse().unwrap(), &mut h);
    let twin = t.top + vs(&ch, 6) - vs(&ch, 3);
    assert_eq!(ch.unit[twin], ch.unit[t.top]);
    assert!(t.echoes(t.top, 40).contains(&twin) && has(&h, twin), "{h:?}");
    assert!(t.echoes(t.top, 2).is_empty(), "out of reach");
}

#[test]
fn the_spelling_round_trips() {
    let o: Opts = "fwd5+backw3+basmala8+echo40".parse().unwrap();
    assert_eq!(o, Opts { fwd: 5, back_words: 3, basmala: 8, echo: 40, ..Opts::default() });
    assert_eq!((o.to_string(), Opts::default().to_string()), ("fwd5+backw3+basmala8+echo40".into(), "off".into()));
    assert_eq!("off".parse::<Opts>(), Ok(Opts::default()));
    assert!("fwd".parse::<Opts>().is_err() && "wide3".parse::<Opts>().is_err());
}

#[test]
fn after_the_basmala_the_openings_holding_mass_come_first() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    let Ok(r) = qv_text::reference::Reference::load(&p) else { return };
    let ch = Chain::new(&r);
    let mut t = Tracker::new(ch.clone(), Options::default());
    let start = |l: (u16, u16, u16)| ch.word_start[ch.loc.iter().position(|&x| x == l).unwrap()] as usize;
    let (b, mulk, yasin) = (ch.word[start((1, 1, 1))] as usize, start((67, 1, 1)), start((36, 1, 1)));
    t.alpha.iter_mut().for_each(|a| *a = 0.0);
    t.alpha[mulk + 1] = 0.2;
    t.alpha[yasin] = 0.1;
    let got = t.openings_by_mass(b, 3, SPAN);
    assert_eq!(&got[..2], &[mulk + 1, yasin], "by mass, where it is");
    assert_eq!(got.len(), 3);
    assert_eq!(t.openings_by_mass(b, 1, 1), vec![yasin], "over the first position only");
    assert!(t.openings_by_mass(ch.word[start((2, 5, 1))] as usize, 3, SPAN).is_empty(), "only from al-Fatiha or the isti'adha");
    let v = ch.verse[ch.word[start((36, 1, 1))] as usize] as usize;
    assert_eq!(t.ayahs_by_mass(v, 4, 0), vec![mulk + 1, yasin], "anywhere, only where mass is");
    assert_eq!(t.ayahs_by_mass(v, 4, 3), vec![yasin], "within 3 ayahs of 36:1");
}
