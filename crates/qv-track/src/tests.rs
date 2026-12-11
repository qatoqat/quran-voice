use super::*;
use qv_text::reference::Reference;
use std::path::Path;
use std::time::Instant;

fn tracker() -> Option<Tracker> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    let r = Reference::load(&p).ok()?;
    Some(Tracker::new(Chain::new(&r), Options::default()))
}

/// Peaky CTC-like frames for chain positions `from..to`: one spike per unit, then blanks.
fn recite(t: &mut Tracker, from: usize, to: usize, frames_per_unit: usize, log: &mut Vec<Pointer>) {
    let units: Vec<u8> = t.chain().unit[from..to].to_vec();
    recite_units(t, &units, frames_per_unit, log);
}

/// `recite` of the units heard.
fn recite_units(t: &mut Tracker, units: &[u8], frames_per_unit: usize, log: &mut Vec<Pointer>) {
    for &u in units {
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

/// The live pattern behind "when audio is quiet it keeps moving" (DESIGN §33), with the voice-band level: Locked
/// on 2:4's last word, 8 s of silence 1.3 nats under the reading in energy, 6 s of the room the level match raised
/// (energy 1.5 nats up, the voice band at its floor), then 2:5. Whether another word or Drifting was shown in the
/// quiet, whether it was shown Paused from its first second on, and frames from 2:5's first phone to its first word
/// shown.
fn quiet_room(quiet: bool, end_wait: bool) -> Option<(bool, bool, Option<usize>)> {
    let mut t = tracker()?;
    t.exp.quiet = quiet;
    t.exp.end_wait = end_wait;
    let rng = &mut Rng(0x2545f4914f6cdd1d);
    let read = |t: &mut Tracker, rng: &mut Rng, from: usize, to: usize, shown: &mut Vec<u32>| {
        let units: Vec<u8> = t.chain().unit[from..to].to_vec();
        for u in units {
            for k in 0..5 {
                let mut lp = [(0.002f32).ln(); C];
                (lp[0], lp[u as usize]) = if k == 0 { (0.05f32.ln(), 0.9f32.ln()) } else { (0.95f32.ln(), (0.002f32).ln()) };
                t.push_frame(&lp, 6.0, 2.0 + rng.f() - 0.5);
                shown.push(t.current().unwrap().word);
            }
        }
    };
    let (a, b) = (word_pos(&t, (2, 2, 1)), word_pos(&t, (2, 5, 1)));
    read(&mut t, rng, a, b, &mut vec![]);
    let p = t.current().unwrap();
    assert_eq!((p.loc, p.state), ((2, 4, t.chain().loc.iter().filter(|l| (l.0, l.1) == (2, 4)).count() as u16), State::Locked));
    let mut blank = [(0.001f32).ln(); C];
    blank[0] = 0.97f32.ln();
    let (mut wrong, mut paused) = (false, true);
    for i in 0..350 {
        let e = if i < 200 { 4.7 } else { 6.2 };
        t.push_frame(&blank, e + rng.f() - 0.5, -3.0 + rng.f() - 0.5);
        let q = t.current().unwrap();
        wrong |= q.word != p.word || q.state == State::Drifting;
        paused &= i < 25 || q.state == State::Paused;
    }
    let (c, mut shown) = (word_pos(&t, (2, 5, 1)), vec![]);
    read(&mut t, rng, c, c + 6, &mut shown);
    Some((wrong, paused, shown.iter().position(|&w| w == t.chain().word[c])))
}

/// With the quiet guard, and without it since QV_X_END_WAIT (the room has no phone in it).
#[test]
fn a_quiet_room_after_an_ayah_moves_nothing() {
    for (quiet, end_wait) in [(true, false), (true, true), (false, true)] {
        let Some((wrong, paused, shown)) = quiet_room(quiet, end_wait) else { return };
        assert!(!wrong, "another word or Drifting shown in the quiet (guard {quiet}, wait {end_wait})");
        assert!(paused, "shown other than Paused in the quiet (guard {quiet}, wait {end_wait})");
        assert!(shown.is_some_and(|f| f <= 3), "next ayah shown {shown:?} frames after its first phone");
    }
    let (wrong, paused, _) = quiet_room(false, false).unwrap();
    assert!(wrong && !paused, "with neither the pattern no longer shows the fault it was taken from");
}

/// QV_X_LEAD_HOLD: with a unit of display lead, the word shown with the top on إِنَّآ's munfasil madd (36:16:4), and
/// that word.
fn led_word(lead_hold: bool) -> Option<(u32, u32)> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    let mut t = Tracker::new(Chain::new(&Reference::load(&p).ok()?), Options { lead_secs: 0.3, ..Options::default() });
    t.exp.lead_hold = lead_hold;
    silence(&mut t, 30);
    let (a, b) = (word_pos(&t, (36, 14, 1)), word_pos(&t, (36, 16, 5)));
    recite(&mut t, a, b, 5, &mut vec![]);
    Some((t.current().unwrap().word, word_of(&t, (36, 16, 4))))
}

#[test]
fn the_lead_does_not_name_the_next_word_through_a_hold() {
    let Some((off, w)) = led_word(false) else { return };
    assert_eq!(off, w + 1, "without the knob the lead names the next word");
    assert_eq!(led_word(true).unwrap().0, w);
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

fn word_of(t: &Tracker, loc: (u16, u16, u16)) -> u32 {
    t.chain().loc.iter().position(|&l| l == loc).unwrap() as u32
}

/// Recites the words from `from` up to (not including) `to`.
fn recite_span(t: &mut Tracker, from: (u16, u16, u16), to: (u16, u16, u16), log: &mut Vec<Pointer>) {
    let (a, b) = (word_pos(t, from), word_pos(t, to));
    recite(t, a, b, 5, log);
}

/// Recites the formula located as surah 0 `ayah`.
fn recite_extra(t: &mut Tracker, ayah: u16, log: &mut Vec<Pointer>) {
    let (a, b) = t.chain().extra(ayah).unwrap();
    recite(t, a, b + 1, 5, log);
}

#[test]
fn basmala_waits_off_fatiha_and_leads_to_the_page() {
    let Some(mut t) = tracker() else { return };
    let r = word_of(&t, (67, 1, 1))..word_of(&t, (67, 13, 1));
    t.set_visible(r);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_extra(&mut t, ISTIADHA, &mut log);
    silence(&mut t, 15);
    let start = log.len();
    recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
    silence(&mut t, 15);
    recite_span(&mut t, (67, 1, 1), (67, 2, 1), &mut log);
    let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
    assert!(shown.iter().all(|(l, _)| l.0 != 1), "never al-Fatiha: {shown:?}");
    assert!(shown.iter().any(|(l, _)| (l.0, l.1) == (0, BASMALA)), "the basmala waits: {shown:?}");
    let p = t.current().unwrap();
    assert_eq!(((p.loc.0, p.loc.1), p.state), ((67, 1), State::Locked), "{shown:?}");
}

#[test]
fn basmala_is_fatihas_first_ayah_when_it_is_on_screen() {
    let Some(mut t) = tracker() else { return };
    let r = word_of(&t, (1, 1, 1))..word_of(&t, (2, 1, 1));
    t.set_visible(r);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_span(&mut t, (1, 1, 1), (1, 3, 1), &mut log);
    assert!(log.iter().any(|p| (p.loc.0, p.loc.1) == (1, 1) && p.state == State::Locked), "{log:?}");
    assert!(log.iter().all(|p| p.loc.0 != 0), "{log:?}");
    assert_eq!(t.current().unwrap().loc.1, 2);
}

#[test]
fn basmala_after_a_surah_leads_to_the_next_one() {
    let Some(mut t) = tracker() else { return };
    let r = word_of(&t, (66, 8, 1))..word_of(&t, (67, 1, 1));
    t.set_visible(r);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_span(&mut t, (66, 11, 1), (67, 1, 1), &mut log);
    silence(&mut t, 15);
    let start = log.len();
    recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
    silence(&mut t, 15);
    recite_span(&mut t, (67, 1, 1), (67, 2, 1), &mut log);
    let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
    assert!(shown.iter().all(|(l, _)| l.0 != 1), "{shown:?}");
    let p = t.current().unwrap();
    assert_eq!(((p.loc.0, p.loc.1), p.state), ((67, 1), State::Locked), "{shown:?}");
}

#[test]
fn closing_formula_is_heard_after_the_last_ayah_read() {
    for ayah in [CLOSING, CLOSING_LONG] {
        let Some(mut t) = tracker() else { return };
        let r = word_of(&t, (67, 13, 1))..word_of(&t, (67, 27, 1));
    t.set_visible(r);
        let mut log = vec![];
        silence(&mut t, 30);
        recite_span(&mut t, (67, 25, 1), (67, 27, 1), &mut log);
        silence(&mut t, 20);
        recite_extra(&mut t, ayah, &mut log);
        let p = t.current().unwrap();
        let words = t.chain().loc.iter().filter(|l| (l.0, l.1) == (0, ayah)).count() as u16;
        assert_eq!((p.loc, p.state), ((0, ayah, words), State::Locked), "{:?}", log.iter().map(|p| (p.loc, p.state)).collect::<Vec<_>>());
    }
}

#[test]
fn ayahs_with_sadaqa_allahu_do_not_end_the_reading() {
    for (from, to) in [((3, 93, 1), (3, 97, 1)), ((33, 21, 1), (33, 23, 1))] {
        let Some(mut t) = tracker() else { return };
        let r = word_of(&t, from)..word_of(&t, to);
    t.set_visible(r);
        let mut log = vec![];
        silence(&mut t, 30);
        let mut w = word_of(&t, from);
        while w < word_of(&t, to) {
            let ch = t.chain();
            let v = ch.verse[w as usize] as usize;
            let next = ch.verse_first_word[v + 1];
            let (a, b) = (ch.word_start[w as usize] as usize, ch.word_start[next as usize] as usize);
            recite(&mut t, a, b, 5, &mut log);
            silence(&mut t, 15);
            w = next;
        }
        assert!(log.iter().all(|p| p.loc.0 != 0), "{:?}", log.iter().filter(|p| p.loc.0 == 0).collect::<Vec<_>>());
    }
}

#[test]
fn takbir_between_late_surahs_waits_then_leads_on() {
    // After a pause, and said straight after the surah (no pause).
    for (form, pause) in [(TAHLIL, 15), (TAKBIR, 0), (TAHMID, 15)] {
        let Some(mut t) = tracker() else { return };
        let r = word_of(&t, (93, 1, 1))..word_of(&t, (95, 1, 1));
        t.set_visible(r);
        let mut log = vec![];
        silence(&mut t, 30);
        recite_span(&mut t, (93, 9, 1), (94, 1, 1), &mut log);
        silence(&mut t, pause);
        let start = log.len();
        recite_extra(&mut t, form, &mut log);
        silence(&mut t, 15);
        recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
        silence(&mut t, 15);
        recite_span(&mut t, (94, 1, 1), (94, 3, 1), &mut log);
        let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
        assert!(shown.iter().any(|(l, _)| (l.0, l.1) == (0, form)), "form {form} heard: {shown:?}");
        assert!(shown.iter().all(|(l, _)| l.0 != 1), "form {form}: never al-Fatiha: {shown:?}");
        let p = t.current().unwrap();
        assert_eq!(((p.loc.0, p.loc.1), p.state), ((94, 2), State::Locked), "form {form}: {shown:?}");
    }
}

#[test]
fn late_surahs_read_straight_on_without_the_takbir() {
    let Some(mut t) = tracker() else { return };
    let r = word_of(&t, (93, 1, 1))..word_of(&t, (95, 1, 1));
    t.set_visible(r);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_span(&mut t, (93, 10, 1), (94, 3, 1), &mut log);
    let p = t.current().unwrap();
    assert_eq!(((p.loc.0, p.loc.1), p.state), ((94, 2), State::Locked), "{:?}", log.iter().map(|p| (p.loc, p.state)).collect::<Vec<_>>());
    assert!(log.iter().filter(|p| p.loc.0 == 0).count() <= 2, "{:?}", log.iter().filter(|p| p.loc.0 == 0).collect::<Vec<_>>());
}

/// The page-first prior, its onset share and young locks on (DESIGN §32).
fn first_find(t: &mut Tracker) {
    t.exp.page_prior = 0.9;
    t.exp.page_onset = 0.6;
    t.exp.young = 3;
}

/// A voice the model hears poorly: each unit's spike shares its frame with blank and another unit, then
/// blanks. Logs each pointer with the number of units recited before it.
fn recite_thin(t: &mut Tracker, from: usize, to: usize, rng: &mut Rng, log: &mut Vec<(usize, Pointer)>) {
    let units: Vec<u8> = t.chain().unit[from..to].to_vec();
    for (k, u) in units.into_iter().enumerate() {
        for f in 0..4 {
            let mut p = [0.002f32; C];
            if f == 0 {
                p[u as usize] = 0.35;
                p[1 + rng.below(C - 1)] += 0.3;
                p[0] = 0.3;
            } else {
                p[0] = 0.9;
            }
            if let Some(ptr) = t.push(&frame(&p), 6.0) {
                log.push((k, ptr));
            }
        }
    }
}

fn page_of(t: &Tracker, from: (u16, u16, u16), to: (u16, u16, u16)) -> std::ops::Range<u32> {
    word_of(t, from)..word_of(t, to)
}

#[test]
fn a_page_the_reader_opened_is_found_sooner() {
    let mut units = [None; 2];
    for (on, n) in units.iter_mut().enumerate() {
        let Some(mut t) = tracker() else { return };
        if on == 1 {
            t.exp.page_prior = 0.9;
        }
        let page = page_of(&t, (67, 1, 1), (67, 13, 1));
        t.set_page(page.clone(), true);
        silence(&mut t, 30);
        let (a, b) = (word_pos(&t, (67, 1, 1)), word_pos(&t, (67, 6, 1)));
        let mut log = vec![];
        recite_thin(&mut t, a, b, &mut Rng(7), &mut log);
        *n = log.iter().find(|(_, p)| p.state == State::Locked && page.contains(&p.word)).map(|&(k, _)| k);
    }
    assert!(units[1].is_some_and(|on| units[0].is_none_or(|off| on < off)), "units before the first lock on the page, off / on: {units:?}");
}

#[test]
fn the_formulas_wait_on_the_readers_page() {
    let Some(mut t) = tracker() else { return };
    first_find(&mut t);
    let page = page_of(&t, (67, 1, 1), (67, 13, 1));
    t.set_page(page.clone(), true);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_extra(&mut t, ISTIADHA, &mut log);
    silence(&mut t, 15);
    recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
    silence(&mut t, 15);
    recite_span(&mut t, (67, 1, 1), (67, 3, 1), &mut log);
    let shown: Vec<_> = log.iter().map(|p| (p.loc, p.state)).collect();
    assert!(log.iter().all(|p| p.state != State::Locked || p.loc.0 == 0 || page.contains(&p.word)), "Locked off the page: {shown:?}");
    for f in [ISTIADHA, BASMALA] {
        assert!(shown.iter().any(|(l, _)| (l.0, l.1) == (0, f)), "0:{f} waited through: {shown:?}");
    }
    let p = t.current().unwrap();
    assert_eq!(((p.loc.0, p.loc.1), p.state), ((67, 2), State::Locked), "{shown:?}");
}

#[test]
fn a_page_the_pointer_opened_does_not_pull_a_search() {
    let Some(mut t) = tracker() else { return };
    first_find(&mut t);
    t.set_page(page_of(&t, (67, 1, 1), (67, 13, 1)), true);
    let mut log = vec![];
    silence(&mut t, 30);
    // Locked elsewhere, and the pointer goes there: the page it opens rescales nothing.
    recite_span(&mut t, (36, 2, 1), (36, 4, 1), &mut log);
    assert_eq!(t.current().map(|p| (p.loc.0, p.state)), Some((36, State::Locked)));
    let before: Vec<u32> = t.alpha.iter().map(|a| a.to_bits()).collect();
    t.set_visible(page_of(&t, (36, 1, 1), (36, 13, 1)));
    assert!(t.alpha.iter().map(|a| a.to_bits()).eq(before), "alpha rescaled by a page the pointer opened");
    // The reader, who was on the first page all along, is found there again.
    silence(&mut t, 40);
    noise(&mut t, 60);
    let start = log.len();
    recite_span(&mut t, (67, 1, 1), (67, 3, 1), &mut log);
    let p = t.current().unwrap();
    assert_eq!((p.loc.0, p.state), (67, State::Locked), "{:?}", log[start..].iter().map(|p| (p.loc, p.state)).collect::<Vec<_>>());
}

#[test]
fn reciting_from_memory_elsewhere_is_not_pulled_back() {
    // `trust`: the page still trusted when the search starts again (as if the lock elsewhere had not held).
    let run = |trust: bool| -> Option<(f32, bool)> {
        let mut t = tracker()?;
        first_find(&mut t);
        let page = page_of(&t, (18, 1, 1), (18, 6, 1));
        t.set_page(page.clone(), true);
        let ch = t.chain();
        let v = ch.verse[page.start as usize] as usize + 300;
        let at = |v: usize| ch.word_start[ch.verse_first_word[v] as usize] as usize;
        let (a, b, c) = (at(v), at(v + 2), at(v + 3));
        let on_page = t.chain().word_start[page.start as usize] as usize..t.chain().word_start[page.end as usize] as usize;
        let there = |p: &Pointer, t: &Tracker| t.chain().verse[p.word as usize] as usize >= v;
        silence(&mut t, 30);
        let mut log = vec![];
        recite(&mut t, a, b, 5, &mut log);
        let p = t.current().unwrap();
        assert!(p.state == State::Locked && there(&p, &t), "locks 300 ayahs from the page: {p:?}");
        assert!(!t.trusted, "a lock held off the page ends its pull");
        // A pause and a stretch the model cannot read, until the search starts again.
        for k in 0..440 {
            if t.state == Some(State::Searching) {
                break;
            }
            if trust {
                t.trusted = true;
                t.off_page = 0;
                t.untaken = 0;
            }
            if k < 40 { silence(&mut t, 1) } else { noise(&mut t, 1) }
        }
        assert_eq!(t.state, Some(State::Searching));
        noise(&mut t, 1);
        let pulled = t.mass(on_page.start, on_page.end).0;
        // The next ayah: followed there, never Locked on the page.
        let start = log.len();
        recite(&mut t, b, c, 5, &mut log);
        let p = t.current().unwrap();
        let stayed = p.state == State::Locked && there(&p, &t) && log[start..].iter().all(|p| p.state != State::Locked || !page.contains(&p.word));
        Some((pulled, stayed))
    };
    let Some((pulled, stayed)) = run(false) else { return };
    assert!(pulled < 0.5 && stayed, "page mass at the search {pulled}, followed on: {stayed}");
    let (pulled, _) = run(true).unwrap();
    assert!(pulled > 0.8, "a trusted page takes the search: {pulled}");
}

/// Units recited (`recite_thin`, from a cold start with 18:1-5 open) before the first Locked on four ayahs read
/// 300 on from there, or None; `on`: the page-first prior with `first_find`; `resend`: the page sent again every
/// second (the benches), else once (quran-eg).
fn thin_elsewhere(on: bool, resend: bool, seed: u64) -> Option<Option<usize>> {
    let mut t = tracker()?;
    if on {
        first_find(&mut t);
    }
    let page = page_of(&t, (18, 1, 1), (18, 6, 1));
    t.set_page(page.clone(), true);
    silence(&mut t, 30);
    let ch = t.chain();
    let v = ch.verse[page.start as usize] as usize + 300 + seed as usize * 7;
    let at = |v: usize| ch.word_start[ch.verse_first_word[v] as usize] as usize;
    let (a, b) = (at(v), at(v + 4));
    let mut rng = Rng(seed);
    let mut first = None;
    for k in 0..b - a {
        if resend {
            t.set_page(page.clone(), true);
        }
        let mut log = vec![];
        recite_thin(&mut t, a + k, a + k + 1, &mut rng, &mut log);
        if first.is_none() && t.current().is_some_and(|p| p.state == State::Locked && t.chain().verse[p.word as usize] as usize >= v) {
            first = Some(k);
        }
    }
    Some(first)
}

#[test]
fn a_thin_voice_reciting_elsewhere_loses_little_to_the_page() {
    // A voice the model hears poorly may never hold a lock off the page: the page's pull must run out by itself
    // and be undone (it used to pull every fall into Searching back: 4 of these 6 never locked).
    let (mut off_units, mut on_units) = (0, 0);
    for seed in 1..=6 {
        let Some(off) = thin_elsewhere(false, false, seed) else { return };
        let (off, on) = (off.unwrap(), thin_elsewhere(true, false, seed).unwrap());
        assert!(on.is_some_and(|on| on <= off + 30), "seed {seed}: units to the first lock there, off {off} / on {on:?}");
        (off_units, on_units) = (off_units + off, on_units + on.unwrap());
    }
    assert!(on_units * 100 <= off_units * 115, "units to the first lock there, in all: off {off_units} / on {on_units}");
}

#[test]
fn the_same_page_sent_again_changes_nothing() {
    // The benches send the page every second, quran-eg on change: a page is a new bet only when it is new.
    for seed in [1, 4] {
        let Some(once) = thin_elsewhere(true, false, seed) else { return };
        assert_eq!(once, thin_elsewhere(true, true, seed).unwrap(), "seed {seed}");
    }
}

type Loc = (u16, u16, u16);

/// The reader on 67:1-12 scrolls one ayah on (`scroll`) after 67:1-2, reads on with breaths to 67:16, past the
/// page's tail, pauses 1.2 s and starts 67:17; the messages from there.
fn past_the_page(on: bool, scroll: bool) -> Option<Vec<(Loc, State)>> {
    let mut t = tracker()?;
    if on {
        first_find(&mut t);
    }
    t.set_page(page_of(&t, (67, 1, 1), (67, 13, 1)), true);
    silence(&mut t, 30);
    let mut log = vec![];
    recite_span(&mut t, (67, 1, 1), (67, 3, 1), &mut log);
    if scroll {
        t.set_page(page_of(&t, (67, 2, 1), (67, 14, 1)), true);
        assert!(!t.refocus_due, "a page the place shown is on waits for nothing");
    }
    for a in 3..=16 {
        recite_span(&mut t, (67, a, 1), (67, a + 1, 1), &mut log);
        silence(&mut t, if a < 16 { 10 } else { 30 });
    }
    let start = log.len();
    recite_span(&mut t, (67, 17, 1), (67, 18, 1), &mut log);
    Some(log[start..].iter().map(|p| (p.loc, p.state)).collect())
}

#[test]
fn a_small_scroll_is_not_a_new_page() {
    // A pending refocus armed by the reader scrolling while followed on the page used to fire at the first long
    // pause past it and send the next ayah's start to the page's other words.
    let Some(off) = past_the_page(false, false) else { return };
    for scroll in [false, true] {
        let on = past_the_page(true, scroll).unwrap();
        assert_eq!(on.first(), Some(&((67, 17, 1), State::Locked)), "scroll {scroll}: {on:?}");
        assert_eq!(on, off, "scroll {scroll}");
    }
}

#[test]
fn the_formulas_after_a_scroll_lead_on_as_without_the_prior() {
    // After the tahlil or takbir and a pause, a pending refocus used to show 94:1:1 Locked at the basmala's first
    // frame.
    for form in [TAHLIL, TAKBIR, TAHMID] {
        let run = |on: bool| -> Option<Vec<(Loc, State)>> {
            let mut t = tracker()?;
            if on {
                first_find(&mut t);
            }
            t.set_page(word_of(&t, (93, 1, 1))..word_of(&t, (95, 1, 1)), true);
            silence(&mut t, 30);
            let mut log = vec![];
            recite_span(&mut t, (93, 9, 1), (93, 11, 1), &mut log);
            t.set_page(word_of(&t, (93, 2, 1))..word_of(&t, (95, 2, 1)), true);
            recite_span(&mut t, (93, 11, 1), (94, 1, 1), &mut log);
            let start = log.len();
            recite_extra(&mut t, form, &mut log);
            silence(&mut t, 30);
            recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
            silence(&mut t, 15);
            recite_span(&mut t, (94, 1, 1), (94, 3, 1), &mut log);
            Some(log[start..].iter().map(|p| (p.loc, p.state)).collect())
        };
        let Some(off) = run(false) else { return };
        assert_eq!(run(true).unwrap(), off, "form {form}");
    }
}

#[test]
fn a_page_turned_to_shows_nothing_until_the_reader_reads_it() {
    // Locked elsewhere, the reader turns to 67:1-12 and pauses: the refocus moves the mass onto the page, but no page
    // word shows until the reader's phones carry the place forward.
    let Some(mut t) = tracker() else { return };
    first_find(&mut t);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_span(&mut t, (36, 2, 1), (36, 4, 1), &mut log);
    assert_eq!(t.current().map(|p| (p.loc.0, p.state)), Some((36, State::Locked)));
    let page = page_of(&t, (67, 1, 1), (67, 13, 1));
    t.set_page(page.clone(), true);
    assert!(t.refocus_due);
    let start = log.len();
    for _ in 0..40 {
        silence(&mut t, 1);
        if let Some(p) = t.current() {
            log.push(p);
        }
    }
    assert!(!t.refocus_due, "refocused in the pause");
    assert!(page.contains(&t.best_word()), "the search is on the page");
    assert!(log[start..].iter().all(|p| p.state == State::Searching || !page.contains(&p.word)), "{:?}", &log[start..]);
    recite_span(&mut t, (67, 1, 1), (67, 3, 1), &mut log);
    assert_eq!(t.current().map(|p| (p.loc, p.state)), Some(((67, 2, 11), State::Locked)));
}

#[test]
fn a_place_is_young_after_a_new_find_only() {
    let Some(mut t) = tracker() else { return };
    t.exp.young = 3;
    let at = |t: &Tracker, k: usize| word_pos(t, (67, 5, 1)) + k;
    let show = |t: &mut Tracker, k: usize| {
        let j = at(t, k);
        place(t, &[(j, 1.0)]);
        t.update_display(true).unwrap_or_else(|| t.current().unwrap()).state
    };
    let spread = |t: &mut Tracker| {
        let n = t.chain().len();
        let at: Vec<(usize, f32)> = (0..20).map(|i| (i * (n / 20), 0.05)).collect();
        place(t, &at);
        t.update_display(true);
    };
    // The first find: nothing shows until the top has stepped on three times; a step back of one unit is neither.
    spread(&mut t);
    let found: Vec<State> = [1, 2, 1, 3, 4].into_iter().map(|k| show(&mut t, k)).collect();
    assert_eq!(found, [State::Searching, State::Searching, State::Searching, State::Searching, State::Locked]);
    // A dip into Searching in mid-recitation is no new find.
    for _ in 0..5 {
        spread(&mut t);
    }
    assert_eq!(show(&mut t, 5), State::Locked);
    // A long search is.
    for _ in 0..YOUNG_SEARCH {
        spread(&mut t);
    }
    assert_eq!(show(&mut t, 6), State::Searching);
}

/// Puts the whole mass on chain positions `at` (shares), as a frame would leave it.
fn place(t: &mut Tracker, at: &[(usize, f32)]) {
    t.alpha.iter_mut().for_each(|a| *a = 0.0);
    for &(j, m) in at {
        t.alpha[j] += m;
    }
    t.rescan();
}

/// The positions of word `w` with a letter after its first.
fn inner(t: &Tracker, w: u32) -> Vec<usize> {
    let ch = t.chain();
    (ch.word_start[w as usize] as usize..ch.word_start[w as usize + 1] as usize).filter(|&j| ch.letter[j] > 0).collect()
}

#[test]
fn the_letter_shown_belongs_to_the_word_shown() {
    let Some(mut t) = tracker() else { return };
    t.exp.letter_fix = true;
    let w = word_of(&t, (67, 1, 2));
    let (in_w, in_next) = (inner(&t, w), inner(&t, w + 2));
    // The filter's own word: its letter.
    let j = *in_w.last().unwrap();
    place(&mut t, &[(j, 1.0)]);
    let p = t.update_display(true).unwrap();
    assert_eq!((p.word, p.letter), (w, t.chain().letter[j]));
    // Held back by the back-step rule: where it was shown.
    let k = *in_next.last().unwrap();
    place(&mut t, &[(k, 1.0)]);
    let shown = t.update_display(true).unwrap();
    place(&mut t, &[(in_w[0], 1.0)]);
    let p = t.update_display(true).unwrap();
    assert_eq!((p.word, p.letter, p.state), (shown.word, shown.letter, State::Tentative), "held back");
    // An earlier word holding more mass than the top's: its last letter.
    let Some(mut t) = tracker() else { return };
    t.exp.letter_fix = true;
    let first = t.chain().word_start[w as usize + 1] as usize;
    place(&mut t, &[(in_w[0], 0.3), (j, 0.3), (first, 0.4)]);
    let p = t.update_display(true).unwrap();
    assert_eq!((p.word, p.letter), (w, t.chain().word_letters(w) - 1), "the word before by its mass");
    // An ayah's start shown ahead of the filter after a pause (anticipation): its first letter.
    for fix in [false, true] {
        let Some(mut t) = tracker() else { return };
        t.exp.letter_fix = fix;
        let end = word_of(&t, (67, 2, 1)) - 1;
        let last = t.chain().word_start[end as usize + 1] as usize - 1;
        place(&mut t, &[(last, 1.0)]);
        t.silent_frames = 5;
        let paused = t.update_display(false).unwrap();
        assert_eq!((paused.word, paused.state), (end, State::Paused));
        t.silent_frames = 0;
        // Its first phone heard (QV_X_END_WAIT: sound alone shows nothing).
        t.phone = Some(t.chain().unit[last + 1]);
        let p = t.update_display(true).unwrap();
        assert_eq!(p.word, end + 1, "anticipated");
        assert_eq!(p.letter, if fix { 0 } else { paused.letter }, "fix {fix}");
    }
}

fn chain() -> Option<Chain> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    let r = Reference::load(&p).ok()?;
    Some(Chain::new(&r))
}

/// Deterministic xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in [0, 1), 24 bits.
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// What a tracker is fed: a frame (log-posteriors, energy), the words on screen, or a known start.
enum Ev {
    Frame([f32; C], f32),
    Visible(std::ops::Range<u32>),
    Seed(u32),
}

/// Feeds `ev` to `t` through the reference push or the new one.
fn feed(t: &mut Tracker, ev: &Ev, reference: bool) -> Option<Pointer> {
    match ev {
        Ev::Visible(r) => t.set_visible(r.clone()),
        Ev::Seed(w) => t.seed(*w),
        Ev::Frame(lp, e) => return if reference { t.push_reference(lp, *e) } else { t.push(lp, *e) },
    }
    None
}

/// Log-posteriors of `probs` normalised.
fn frame(probs: &[f32; C]) -> [f32; C] {
    let z: f32 = probs.iter().sum();
    let mut lp = [0f32; C];
    for (l, p) in lp.iter_mut().zip(probs.iter()) {
        *l = (p / z).ln();
    }
    lp
}

/// About 3,000 frames through every path of the forward step: the isti'adha, the basmala, sloppy reading,
/// noise, a breath at an ayah's end, the closing formula, relocations (36:2, then 2:255), the 93–94 page with
/// the tahlil, a slide into a look-alike ayah after a seed, and an-Nas up to the formulas at the chain's end.
fn stream(ch: &Chain) -> Vec<Ev> {
    let rng = &mut Rng(0x9e3779b97f4a7c15);
    let mut out = Vec::new();
    let word = |loc: (u16, u16, u16)| ch.loc.iter().position(|&l| l == loc).unwrap() as u32;
    let pos = |loc: (u16, u16, u16)| ch.word_start[word(loc) as usize] as usize;
    let at = |w: u32| ch.word_start.get(w as usize).map_or(ch.len(), |&p| p as usize);
    let silence = |out: &mut Vec<Ev>, rng: &mut Rng, frames: usize| {
        for _ in 0..frames {
            let mut p = [0.001f32; C];
            p[0] = 0.97;
            p[1 + rng.below(C - 1)] += 0.01 * rng.f();
            out.push(Ev::Frame(frame(&p), 0.3 * rng.f()));
        }
    };
    let noise = |out: &mut Vec<Ev>, rng: &mut Rng, frames: usize| {
        for _ in 0..frames {
            let mut p = [0f32; C];
            p.iter_mut().for_each(|v| *v = 0.5 + rng.f());
            out.push(Ev::Frame(frame(&p), 5.5 + rng.f()));
        }
    };
    // Sound the energy calls voice with no phone in it.
    let breath = |out: &mut Vec<Ev>, rng: &mut Rng, frames: usize| {
        for _ in 0..frames {
            let mut p = [0.004f32 * (0.5 + rng.f()); C];
            p[0] = 0.85 + 0.1 * rng.f();
            out.push(Ev::Frame(frame(&p), 5.5 + rng.f()));
        }
    };
    // Peaky frames for positions from..to: a spike per unit (sometimes on its second acceptable unit) then
    // blanks, 2-4 frames a unit; sloppy readings drop or replace a unit now and then.
    let recite = |out: &mut Vec<Ev>, rng: &mut Rng, from: usize, to: usize, sloppy: bool| {
        for j in from..to {
            if sloppy && rng.f() < 0.04 {
                continue;
            }
            let mut u = if ch.alt[j] > 0 && rng.f() < 0.5 { ch.alt[j] } else { ch.unit[j] } as usize;
            if sloppy && rng.f() < 0.04 {
                u = 1 + rng.below(C - 1);
            }
            for k in 0..2 + rng.below(3) {
                let mut p = [0.002f32 * (0.5 + rng.f()); C];
                if k == 0 {
                    p[u] = 0.5 + 0.45 * rng.f();
                    p[0] = 0.05;
                    p[1 + rng.below(C - 1)] += 0.1 * rng.f();
                } else {
                    p[0] = 0.9 + 0.08 * rng.f();
                }
                out.push(Ev::Frame(frame(&p), 5.5 + rng.f()));
            }
        }
    };
    let extra = |a: u16| {
        let (f, l) = ch.extra(a).unwrap();
        (f, l + 1)
    };
    out.push(Ev::Visible(word((67, 1, 1))..word((67, 13, 1))));
    silence(&mut out, rng, 30);
    let (a, b) = extra(ISTIADHA);
    recite(&mut out, rng, a, b, false);
    silence(&mut out, rng, 12);
    recite(&mut out, rng, pos((1, 1, 1)), pos((1, 2, 1)), false);
    silence(&mut out, rng, 12);
    recite(&mut out, rng, pos((67, 1, 1)), pos((67, 3, 1)), true);
    noise(&mut out, rng, 50);
    recite(&mut out, rng, pos((67, 3, 1)), pos((67, 5, 1)), false);
    silence(&mut out, rng, 20);
    breath(&mut out, rng, 15);
    let (a, b) = extra(CLOSING);
    recite(&mut out, rng, a, b, false);
    silence(&mut out, rng, 15);
    recite(&mut out, rng, pos((36, 2, 1)), pos((36, 4, 1)), true);
    noise(&mut out, rng, 80);
    silence(&mut out, rng, 40);
    out.push(Ev::Visible(word((93, 1, 1))..word((95, 1, 1))));
    recite(&mut out, rng, pos((93, 10, 1)), pos((94, 1, 1)), false);
    let (a, b) = extra(TAHLIL);
    recite(&mut out, rng, a, b, false);
    silence(&mut out, rng, 12);
    recite(&mut out, rng, pos((1, 1, 1)), pos((1, 2, 1)), false);
    silence(&mut out, rng, 12);
    recite(&mut out, rng, pos((94, 1, 1)), pos((94, 3, 1)), false);
    silence(&mut out, rng, 20);
    // A slide: the ayah before A, A up to the end of the run it shares with B, then B's wording (as `qv
    // slides` stitches it), after a seed on the ayah before A.
    let verse = |w: u32| ch.verse[w as usize] as usize;
    let (edges, _) = ch.slide_edges();
    let &(f, tw) = edges.iter().find(|&&(f, t)| verse(f).abs_diff(verse(t)) > 2 && verse(f) > 0 && ch.loc[ch.verse_first_word[verse(f) - 1] as usize].0 == ch.loc[f as usize].0 && ch.loc[f as usize].0 > 2).unwrap();
    let (va, vb) = (verse(f), verse(tw));
    out.push(Ev::Visible(ch.verse_first_word[va.saturating_sub(5)]..ch.verse_first_word[va + 10]));
    out.push(Ev::Seed(ch.verse_first_word[va - 1]));
    recite(&mut out, rng, at(ch.verse_first_word[va - 1]), at(f + 1), false);
    recite(&mut out, rng, at(tw), at(ch.verse_first_word[vb + 1]), false);
    silence(&mut out, rng, 20);
    // A relocation into al-Baqarah, noise, sloppy reading, and an-Nas into the formulas after it.
    silence(&mut out, rng, 25);
    let e = pos((2, 255, 1));
    recite(&mut out, rng, e, e + 60, false);
    noise(&mut out, rng, 40);
    recite(&mut out, rng, e + 60, e + 120, true);
    silence(&mut out, rng, 20);
    recite(&mut out, rng, pos((114, 1, 1)), ch.extra(ISTIADHA).unwrap().0, false);
    silence(&mut out, rng, 20);
    out
}

/// Drives the reference push and the new one (as detected, and portable) with `stream`, the three in
/// rotating order each frame, and requires the same pointer, state and alpha bits after every frame.
fn lockstep(ch: &Chain, opts: Options, tweak: impl Fn(&mut Experiments), stream: &[Ev]) {
    let mut ts: Vec<Tracker> = (0..3).map(|_| Tracker::new(ch.clone(), opts.clone())).collect();
    for t in &mut ts {
        tweak(&mut t.exp);
    }
    ts[1].isa = step::Isa::detect();
    ts[2].isa = step::Isa::Portable;
    let (mut secs, mut i) = ([0f64; 3], 0);
    for ev in stream {
        let Ev::Frame(lp, energy) = ev else {
            ts.iter_mut().for_each(|t| _ = feed(t, ev, false));
            continue;
        };
        let mut shown = [None; 3];
        for k in 0..3 {
            let x = (i + k) % 3;
            let t0 = Instant::now();
            shown[x] = if x == 0 { ts[0].push_reference(lp, *energy) } else { ts[x].push(lp, *energy) };
            secs[x] += t0.elapsed().as_secs_f64();
        }
        let (r, new) = ts.split_first().unwrap();
        let best = r.best_reference();
        for (t, got) in new.iter().zip(&shown[1..]) {
            assert_eq!(*got, shown[0], "frame {i} {:?}", t.isa);
            assert_eq!(t.current(), r.current(), "frame {i} {:?}", t.isa);
            assert_eq!(t.quality().0.to_bits(), r.quality().0.to_bits(), "frame {i} {:?}", t.isa);
            assert_eq!(t.quality().1.to_bits(), r.quality().1.to_bits(), "frame {i} {:?}", t.isa);
            assert_eq!(t.top, best, "frame {i} {:?}", t.isa);
            assert_eq!(t.best_word(), r.chain.word[best], "frame {i} {:?}", t.isa);
            if let Some(at) = t.alpha.iter().zip(&r.alpha).position(|(a, b)| a.to_bits() != b.to_bits()) {
                let worst = t.alpha.iter().zip(&r.alpha).map(|(a, b)| ((a - b) / b).abs()).filter(|d| !d.is_nan()).fold(0f32, f32::max);
                panic!("frame {i} {:?}: alpha differs first at {at} ({:e} vs {:e}), by up to {worst:e} relative", t.isa, t.alpha[at], r.alpha[at]);
            }
            for (b, a) in t.alpha.chunks(BLOCK).enumerate() {
                assert_eq!(t.block_max[b], a.iter().fold(0, |m, v| m.max(v.to_bits())), "frame {i} {:?}: block {b}", t.isa);
            }
        }
        i += 1;
    }
    let ms = secs.map(|s| s / i as f64 * 1e3);
    eprintln!("{opts:?}, {i} frames: reference {:.3} ms/frame, detected {:.3} ({:.1}x), portable {:.3} ({:.1}x)", ms[0], ms[1], ms[0] / ms[1], ms[2], ms[0] / ms[2]);
}

#[test]
fn push_matches_the_reference_by_default() {
    let Some(ch) = chain() else { return };
    lockstep(&ch, Options::default(), |_| {}, &stream(&ch));
}

#[test]
fn push_matches_the_reference_with_other_options() {
    let Some(ch) = chain() else { return };
    let opts = Options { kappa: 0.6, eps_ins: 0.05, ..Default::default() };
    let tweak = |e: &mut Experiments| {
        e.twin_credit = 0.5;
        e.free_opt = false;
        e.old_basmala = true;
        e.drift_gap = 0;
        e.onset_gap = 0;
        e.back_frames = 0;
        e.anticipate_strict = false;
        e.speech_drop = 0.0;
        e.end_wait = false;
    };
    lockstep(&ch, opts, tweak, &stream(&ch));
}

#[test]
fn push_matches_the_reference_with_lead_and_no_slides() {
    let Some(ch) = chain() else { return };
    let opts = Options { lead_secs: 0.2, ..Default::default() };
    let tweak = |e: &mut Experiments| {
        e.visible_search = 0.0;
        e.slide = 0.0;
        e.drift_gap = 40;
    };
    lockstep(&ch, opts, tweak, &stream(&ch));
}

/// Keeps the lockstep stream from going trivial as the tracker is tuned.
#[test]
fn stream_covers_every_path() {
    let Some(ch) = chain() else { return };
    let mut t = Tracker::new(ch.clone(), Options::default());
    let shown: Vec<Pointer> = stream(&ch).iter().filter_map(|ev| feed(&mut t, ev, false)).collect();
    for s in [State::Searching, State::Tentative, State::Locked, State::Drifting, State::Paused] {
        assert!(shown.iter().any(|p| p.state == s), "{s:?} never shown");
    }
    assert!(shown.iter().any(|p| p.slid.is_some()), "no slide reported");
    assert!(shown.iter().any(|p| p.n_alts > 0), "no ambiguity reported");
}

/// 2^k as an f32 (subnormal below 2^-126).
fn pow2(k: i32) -> f32 {
    if k >= -126 { f32::from_bits(((k + 127) as u32) << 23) } else { f32::from_bits(1 << (k + 149)) }
}

/// Mostly diffuse mass with a peak here and there, like alpha.
fn alpha_like(rng: &mut Rng, len: usize, peaks: f32) -> Vec<f32> {
    (0..len).map(|_| if rng.f() < peaks { rng.f() } else { rng.f().powi(8) * 1e-6 }).collect()
}

#[test]
fn land_and_sum_is_the_old_loop_and_sum() {
    let isas = [step::Isa::Portable, step::Isa::detect()];
    let check = |x: &[f32], what: &str| {
        let want = x.iter().sum::<f32>();
        for isa in isas {
            let mut y = x.to_vec();
            let got = step::land_and_sum(isa, &mut y, None);
            assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "{what} {isa:?}: {got:e} for {want:e} from {x:?}");
            assert!(y.iter().zip(x).all(|(a, b)| a.to_bits() == b.to_bits()), "{what} {isa:?}: the values changed");
        }
    };
    let rng = &mut Rng(0x9e3779b97f4a7c15);
    for _ in 0..300 {
        let len = 1 + rng.below(5000);
        check(&alpha_like(rng, len, 0.01), "alpha-like");
    }
    // Two blocks, the second meeting a sum of exactly s0, its lanes on and around the grid of s0's binade.
    for _ in 0..1_000_000 {
        let e = rng.below(141) as i32 - 110;
        let s0 = pow2(e) * (1.0 + if rng.below(8) == 0 { 0.0 } else { rng.f() });
        let binade = (s0.to_bits() >> 23) as i32 - 127;
        let (u, top) = (pow2(binade - 23), pow2(binade + 1));
        let special = rng.below(2) == 0;
        let mut x = vec![0f32; 32];
        x[0] = s0;
        for v in &mut x[16..] {
            *v = match rng.below(if special { 13 } else { 9 }) {
                0 => 0.0,
                1 => f32::from_bits(1 + rng.below(0x7f_ffff) as u32),
                2 => rng.f() * u / 2.0,
                3 => u / 2.0,
                4 => (rng.below(8) as f32 + 0.5) * u,
                5 => rng.below(8) as f32 * u,
                6 => rng.f() * top,
                7 => top * (1.0 + rng.f()),
                8 => rng.f() * 4.0 * u,
                9 => -0.0,
                10 => -rng.f(),
                11 => f32::NAN,
                _ => f32::INFINITY,
            };
        }
        for _ in 0..rng.below(21) {
            x.push(rng.f() * 4.0 * u);
        }
        check(&x, "two blocks");
    }
    let edges: [&[f32]; 13] = [
        &[0.0; 100],
        &[1.0, pow2(-149), pow2(-130), f32::from_bits(0x7f_ffff), pow2(-140)],
        &[f32::MAX, 1e30],
        &[f32::MAX, pow2(103)],
        &[1.0, f32::INFINITY, 1.0],
        &[1.0, f32::NAN, 1.0],
        &[1.0, -0.5, 1e-9, 1e-9, 1e-9],
        &[1.0, pow2(-24)],
        &[1.0 + pow2(-23), pow2(-24)],
        &[1.0, pow2(-24) * (1.0 - pow2(-24))],
        &[2.0 - f32::EPSILON],
        &[1.0, 1.0 - pow2(-24)],
        &[2.0 - f32::EPSILON, pow2(-24), pow2(-24)],
    ];
    for x in edges {
        check(x, "edge");
        check(&[x, &[1e-9; 100]].concat(), "edge");
        // As whole blocks: the first value, then each other one filling a block of its own.
        let mut blocks = vec![0.0; 16];
        blocks[0] = x[0];
        for &v in &x[1..] {
            blocks.extend([v; 16]);
        }
        check(&blocks, "edge in blocks");
    }
    // The landing at the real word starts, then the sum.
    let Some(t) = tracker() else { return };
    let n = t.chain.len();
    for trial in 0..20 {
        let gk: [f32; 64] = std::array::from_fn(|_| if trial == 0 { 0.0 } else { rng.f() * 1e-6 });
        let x = alpha_like(rng, n, [1e-2, 1e-3, 1e-4, 1e-5][trial % 4]);
        let mut want = x.clone();
        for (w, &g) in t.global.iter().enumerate() {
            let pos = t.chain.word_start[w] as usize;
            want[pos] += gk[(t.cls[pos] & 63) as usize] * g;
        }
        let want_sum = want.iter().sum::<f32>();
        let landing = step::Landing { gk: &gk, cls: &t.cls, starts: &t.starts, global: &t.global };
        for isa in isas {
            let mut y = x.clone();
            let got = step::land_and_sum(isa, &mut y, Some(&landing));
            assert_eq!(got.to_bits(), want_sum.to_bits(), "trial {trial} {isa:?}: {got:e} for {want_sum:e}");
            assert!(y.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "trial {trial} {isa:?}: the landing differs");
        }
    }
}

/// Both kernels against the flow worked out a position at a time, stay and all, as `push` spells it out:
/// the kernels share the per-class factors, so this is what checks their rounding under any weights.
#[test]
fn dense_kernels_agree() {
    let Some(t) = tracker() else { return };
    let n = t.chain.len();
    let rng = &mut Rng(0x9e3779b97f4a7c15);
    for draw in 0..20 {
        let alpha: Vec<f32> = (0..n).map(|_| if rng.f() < 0.3 { 0.0 } else if rng.f() < 1e-4 { 1.0 } else { rng.f().powi(8) }).collect();
        let em: [f32; 64] = std::array::from_fn(|_| rng.f());
        let adv = rng.f();
        let opt = if rng.below(2) == 0 { 1.0 } else { 0.3 };
        let k = step::Step {
            q: if rng.below(2) == 0 { 1.0 } else { rng.f() },
            blank: rng.f(),
            eps: [0.0, 0.02, 0.05][rng.below(3)],
            w_stay: rng.f(),
            adv,
            skip2: [0.1 * adv, opt * adv],
            skip3: [0.02 * adv, opt * adv],
            skip4: if rng.below(2) == 0 { adv } else { 0.0 },
            keep: if rng.below(2) == 0 { 1.0 } else { 1.0 - 0.3 * rng.f() },
        };
        let temper = |x: f32| k.q * x + (1.0 - k.q) / C as f32;
        let want: Vec<f32> = (4..n)
            .map(|j| {
                let m = em[(t.cls[j] & 63) as usize];
                let stay = k.blank + m + k.eps * (1.0 - k.blank - m).max(0.0);
                let run = t.cls[j] >> 6;
                let (s2, s3) = (k.skip2[(run >= 1) as usize], k.skip3[(run >= 2) as usize]);
                let s4 = if run >= 3 { k.skip4 } else { 0.0 };
                (temper(stay) * k.w_stay * alpha[j] + temper(m) * ((k.adv * alpha[j - 1] + s2 * alpha[j - 2]) + (s3 * alpha[j - 3] + s4 * alpha[j - 4]))) * k.keep
            })
            .collect();
        for isa in [step::Isa::Portable, step::Isa::detect()] {
            let mut got = vec![0f32; n - 4];
            step::dense(isa, &mut got, &alpha, &t.cls[4..], &em, &k);
            if let Some(i) = got.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits()) {
                panic!("draw {draw} {isa:?}: position {} is {:e}, per position {:e}", i + 4, got[i], want[i]);
            }
        }
    }
}

#[test]
fn slide_edges_match_the_old_search() {
    let Some(ch) = chain() else { return };
    let t0 = Instant::now();
    let new = ch.slide_edges();
    let t1 = Instant::now();
    let old = ch.slide_edges_reference();
    let t2 = Instant::now();
    eprintln!("slide_edges: old {:.1} ms, new {:.1} ms", (t2 - t1).as_secs_f64() * 1e3, (t1 - t0).as_secs_f64() * 1e3);
    assert!(new == old, "the edges or the shared words differ");
}

/// The old push and the new one, as detected and portable, over the stream in alternating blocks of 50
/// events (warm caches for each).
#[test]
#[ignore]
fn push_speed() {
    let Some(ch) = chain() else { return };
    let c = ch.clone();
    let t0 = Instant::now();
    let t = Tracker::new(c, Options::default());
    eprintln!("Tracker::new {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let mut ts = [t, Tracker::new(ch.clone(), Options::default()), Tracker::new(ch.clone(), Options::default())];
    ts[1].isa = step::Isa::detect();
    ts[2].isa = step::Isa::Portable;
    let ev = stream(&ch);
    let mut secs = [0f64; 3];
    for (b, chunk) in ev.chunks(50).enumerate() {
        for k in 0..3 {
            let x = (b + k) % 3;
            let t0 = Instant::now();
            for e in chunk {
                feed(&mut ts[x], e, x == 0);
            }
            secs[x] += t0.elapsed().as_secs_f64();
        }
    }
    let frames = ev.iter().filter(|e| matches!(e, Ev::Frame(..))).count();
    let ms = secs.map(|s| s / frames as f64 * 1e3);
    eprintln!("{frames} frames in blocks of 50: old {:.3} ms/frame, detected {:.3}, portable {:.3}; old/detected {:.2}x, old/portable {:.2}x", ms[0], ms[1], ms[2], ms[0] / ms[1], ms[0] / ms[2]);
    for t in &ts[1..] {
        assert!(t.alpha.iter().zip(&ts[0].alpha).all(|(a, b)| a.to_bits() == b.to_bits()), "{:?}: alpha differs", t.isa);
    }
}

/// The step's kernels on realistic inputs (alpha and next after 300 frames of the stream), median of 30
/// interleaved runs.
#[test]
#[ignore]
fn kernel_speed() {
    let Some(ch) = chain() else { return };
    let mut t = Tracker::new(ch.clone(), Options::default());
    let ev = stream(&ch);
    let (mut peaky, mut frames) = (None, 0);
    for e in ev.iter() {
        if let Ev::Frame(lp, _) = e {
            if frames == 300 {
                break;
            }
            frames += 1;
            if lp[1..].iter().any(|&l| l > 0.5f32.ln()) {
                peaky = Some(*lp);
            }
        }
        feed(&mut t, e, false);
    }
    let p = peaky.unwrap().map(f32::exp);
    let mut em = [0f32; 64];
    for (e, &(u, al)) in em.iter_mut().zip(&t.classes) {
        *e = p[u as usize] + if al > 0 { p[al as usize] } else { 0.0 };
    }
    let k = step::Step { q: 0.9, blank: 0.6, eps: 0.02, w_stay: 0.95, adv: 0.9, skip2: [0.09, 0.9], skip3: [0.018, 0.9], skip4: 0.9, keep: 0.9998 };
    let n = t.alpha.len();
    let isas = [step::Isa::Portable, step::Isa::detect()];
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2] / n as f64 * 1e9
    };
    let mut out = vec![0f32; n - 4];
    let mut runs = vec![Vec::new(); isas.len()];
    for _ in 0..30 {
        for (r, &isa) in runs.iter_mut().zip(&isas) {
            let t0 = Instant::now();
            step::dense(isa, &mut out, &t.alpha, &t.cls[4..], &em, &k);
            r.push(t0.elapsed().as_secs_f64());
        }
    }
    let dense: Vec<f64> = runs.into_iter().map(median).collect();
    eprintln!("dense: portable {:.3} ns/position, detected {:.3} ({:.2}x)", dense[0], dense[1], dense[0] / dense[1]);
    let gk = [1e-9f32; 64];
    let landing = step::Landing { gk: &gk, cls: &t.cls, starts: &t.starts, global: &t.global };
    for (what, l) in [("no landing", None), ("landing", Some(&landing))] {
        let mut runs = vec![Vec::new(); isas.len()];
        let mut y = t.next.clone();
        for _ in 0..30 {
            for (r, &isa) in runs.iter_mut().zip(&isas) {
                y.copy_from_slice(&t.next);
                let t0 = Instant::now();
                std::hint::black_box(step::land_and_sum(isa, &mut y, l));
                r.push(t0.elapsed().as_secs_f64());
            }
        }
        let s: Vec<f64> = runs.into_iter().map(median).collect();
        eprintln!("land_and_sum, {what}: portable {:.3} ns/position, detected {:.3} ({:.2}x)", s[0], s[1], s[0] / s[1]);
    }
}

/// Voiced frames with no confident phone: speech after a pause starts with frames the energy calls voice
/// before the model hears a phone (a breath in, a consonant's onset).
fn breath(t: &mut Tracker, frames: usize) {
    let mut lp = [(0.004f32).ln(); C];
    lp[0] = 0.85f32.ln();
    for _ in 0..frames {
        t.push(&lp, 6.0);
    }
}

/// Like `recite` with weaker evidence, as a model gives on an ordinary voice: each unit's spike holds `p`,
/// the blank 60% of the rest.
fn recite_soft(t: &mut Tracker, from: (u16, u16, u16), to: (u16, u16, u16), p: f32, log: &mut Vec<Pointer>) {
    let (a, b) = (word_pos(t, from), word_pos(t, to));
    recite_soft_units(t, a, b, p, log);
}

fn recite_soft_units(t: &mut Tracker, from: usize, to: usize, p: f32, log: &mut Vec<Pointer>) {
    let units: Vec<u8> = t.chain().unit[from..to].to_vec();
    for lp in soft_frames(&units, p) {
        if let Some(q) = t.push(&lp, 6.0) {
            log.push(q);
        }
    }
}

/// `recite_soft_units`' frames: five per unit, its spike first.
fn soft_frames(units: &[u8], p: f32) -> Vec<[f32; C]> {
    let mut out = Vec::new();
    for &u in units {
        for k in 0..5 {
            let mut lp = [(0.1 / (C as f32 - 1.0)).ln(); C];
            lp[0] = 0.9f32.ln();
            if k == 0 {
                lp = [((1.0 - p) * 0.4 / (C as f32 - 2.0)).ln(); C];
                lp[u as usize] = p.ln();
                lp[0] = ((1.0 - p) * 0.6).ln();
            }
            out.push(lp);
        }
    }
    out
}

/// Followed softly through 2:2-2:4 and paused on 2:4's last word, with QV_X_END_WAIT on or off.
fn paused_after_2_4(end_wait: bool) -> Option<Tracker> {
    let mut t = tracker()?;
    t.exp.end_wait = end_wait;
    silence(&mut t, 30);
    recite_soft(&mut t, (2, 2, 1), (2, 5, 1), 0.5, &mut vec![]);
    silence(&mut t, 25);
    let p = t.current().unwrap();
    assert_eq!((p.word, p.state), (word_of(&t, (2, 5, 1)) - 1, State::Paused));
    Some(t)
}

/// After the pause at 2:4's end the reader breathes for 2 s (sound the energy calls voice, no phone in it): the place
/// stays on 2:4's last word, Paused, and nothing moves; then 2:5 is shown at its first phone. Without QV_X_END_WAIT the
/// breath showed 2:5's first word Locked.
#[test]
fn a_breath_at_an_ayahs_end_does_not_move_the_place() {
    for end_wait in [true, false] {
        let Some(mut t) = paused_after_2_4(end_wait) else { return };
        let (last, next) = (word_of(&t, (2, 5, 1)) - 1, word_of(&t, (2, 5, 1)));
        let mut during = vec![];
        for _ in 0..50 {
            breath(&mut t, 1);
            during.push(t.current().unwrap());
        }
        let moved: Vec<_> = during.iter().filter(|p| p.word != last || p.state != State::Paused).map(|p| (p.loc, p.state)).collect();
        if !end_wait {
            assert!(during.iter().any(|p| (p.word, p.state) == (next, State::Locked)), "without the wait the breath no longer shows the fault");
            continue;
        }
        assert!(moved.is_empty(), "the breath moved the place: {moved:?}");
        let units = opening(&t, (2, 5, 1), 3);
        t.push(&soft_frames(&units, 0.5)[0], 6.0);
        assert_eq!(t.current().unwrap().word, next, "2:5 shown at its first phone");
    }
}

/// After the pause, `lead_in` frames of breath and then 2:5 read softly: the frame (from 2:5's first phone) its first
/// word is first shown, and the first the filter's best word is it.
fn onset_after_2_4(lead_in: usize, end_wait: bool) -> Option<(Option<i64>, Option<i64>)> {
    let mut t = paused_after_2_4(end_wait)?;
    let next = word_of(&t, (2, 5, 1));
    let (a, b) = (word_pos(&t, (2, 5, 1)), word_pos(&t, (2, 5, 3)));
    let units: Vec<u8> = t.chain().unit[a..b].to_vec();
    let mut lp = [(0.004f32).ln(); C];
    lp[0] = 0.85f32.ln();
    let (mut shown, mut reached) = (None, None);
    for (f, lp) in std::iter::repeat_n(lp, lead_in).chain(soft_frames(&units, 0.5)).enumerate() {
        t.push(&lp, 6.0);
        let f = f as i64 - lead_in as i64;
        shown = shown.or((t.current().unwrap().word == next).then_some(f));
        reached = reached.or((t.best_word() == next).then_some(f));
    }
    Some((shown, reached))
}

/// A reader who goes on with 2:5 after the pause is followed as fast as before QV_X_END_WAIT, with or without a breath
/// before its first phone: shown and reached by the filter on the same frames as without the wait and the breath
/// (without the wait the breath showed 2:5's first word before any phone, and then 2:4's last word again).
#[test]
fn a_reader_who_starts_the_next_ayah_is_followed_as_fast_as_before() {
    let Some(before) = onset_after_2_4(0, false) else { return };
    assert!(before.0.is_some() && before.1.is_some(), "{before:?}");
    for lead_in in [0, 3] {
        assert_eq!(onset_after_2_4(lead_in, true), Some(before), "breath of {lead_in} frames");
    }
}

/// The reader stops for 0.48 s before 2:4's last two units (a held sound read quietly), says them, then pauses: the
/// word's own phones keep the next ayah waiting. Without QV_X_END_WAIT they showed 2:5's first word on the word's tail.
#[test]
fn the_last_words_own_phones_after_a_dip_do_not_show_the_next_ayah() {
    for end_wait in [true, false] {
        let Some(mut t) = tracker() else { return };
        t.exp.end_wait = end_wait;
        silence(&mut t, 30);
        let (a, b) = (word_pos(&t, (2, 2, 1)), word_pos(&t, (2, 5, 1)));
        recite_soft_units(&mut t, a, b - 3, 0.5, &mut vec![]);
        silence(&mut t, 12);
        assert_eq!(t.current().unwrap().state, State::Paused);
        let mut log = vec![];
        recite_soft_units(&mut t, b - 3, b - 1, 0.5, &mut log);
        silence(&mut t, 25);
        let next = word_of(&t, (2, 5, 1));
        let shown: Vec<_> = log.iter().map(|p| (p.loc, p.state)).collect();
        assert_eq!(log.iter().any(|p| p.word == next), !end_wait, "wait {end_wait}: {shown:?}");
        if end_wait {
            let p = t.current().unwrap();
            assert_eq!((p.word, p.state), (next - 1, State::Paused));
        }
    }
}

/// The reader pauses at the end of `last` (an ayah's last word), breathes in and says the formula: the
/// onset jump must still lead into it (the breath used to let the pause at the ayah's end go first).
#[test]
fn closing_formula_is_heard_when_speech_starts_with_a_breath() {
    for (page, from, end) in [((67, 13, 1), (67, 25, 1), (67, 27, 1)), ((58, 14, 1), (58, 21, 1), (59, 1, 1))] {
        for ayah in [CLOSING, CLOSING_LONG] {
            let Some(mut t) = tracker() else { return };
            let r = word_of(&t, page)..word_of(&t, end);
            t.set_visible(r);
            let mut log = vec![];
            silence(&mut t, 30);
            recite_soft(&mut t, from, end, 0.5, &mut log);
            silence(&mut t, 20);
            breath(&mut t, 2);
            let start = log.len();
            let (a, b) = t.chain().extra(ayah).unwrap();
            recite_soft_units(&mut t, a, b + 1, 0.5, &mut log);
            let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
            let words = t.chain().loc.iter().filter(|l| (l.0, l.1) == (0, ayah)).count() as u16;
            assert!(shown.contains(&((0, ayah, words), State::Locked)), "after {end:?}, formula {ayah}: {shown:?}");
        }
    }
}

/// The same at a surah's end for the basmala, and nothing there reads as the closing formula.
#[test]
fn basmala_after_a_surah_is_heard_when_speech_starts_with_a_breath() {
    let Some(mut t) = tracker() else { return };
    let r = word_of(&t, (58, 14, 1))..word_of(&t, (59, 4, 1));
    t.set_visible(r);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_soft(&mut t, (58, 21, 1), (59, 1, 1), 0.5, &mut log);
    silence(&mut t, 20);
    breath(&mut t, 2);
    let start = log.len();
    recite_soft(&mut t, (1, 1, 1), (1, 2, 1), 0.5, &mut log);
    silence(&mut t, 15);
    breath(&mut t, 2);
    recite_soft(&mut t, (59, 1, 1), (59, 2, 1), 0.5, &mut log);
    let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
    assert!(shown.iter().any(|(l, _)| (l.0, l.1) == (0, BASMALA)), "{shown:?}");
    assert!(shown.iter().all(|(l, _)| l.0 != 0 || l.1 == BASMALA), "{shown:?}");
    let p = t.current().unwrap();
    assert_eq!(((p.loc.0, p.loc.1), p.state), ((59, 1), State::Locked), "{shown:?}");
}

/// Recites the words from `from` up to `to` in their pause form, without the optional vowel ending.
fn recite_paused(t: &mut Tracker, from: (u16, u16, u16), to: (u16, u16, u16), log: &mut Vec<Pointer>) {
    let (a, mut b) = (word_pos(t, from), word_pos(t, to));
    while t.chain().opt[b - 1] {
        b -= 1;
    }
    recite(t, a, b, 5, log);
}

/// After al-Qalam's last ayah the reader says the basmala, pauses, breathes in and reads al-Haqqah (the user's,
/// live): on a page of many ayah starts the basmala leads to 69:1, never to al-Fatiha's 1:2, which opens alike
/// ("al-haqqah", "al-hamdu"). Both said in their pause forms, the flow leaves the basmala by the skip over its
/// optional ending.
#[test]
fn basmala_after_a_surah_leads_on_past_a_full_page() {
    let Some(mut t) = tracker() else { return };
    t.set_visible(page_of(&t, (68, 43, 1), (69, 9, 1)));
    let mut log = vec![];
    silence(&mut t, 30);
    recite_paused(&mut t, (68, 51, 1), (69, 1, 1), &mut log);
    silence(&mut t, 20);
    breath(&mut t, 2);
    let start = log.len();
    recite_paused(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
    silence(&mut t, 20);
    breath(&mut t, 10);
    recite_soft(&mut t, (69, 1, 1), (69, 3, 1), 0.5, &mut log);
    let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
    assert!(shown.iter().any(|(l, _)| (l.0, l.1) == (0, BASMALA)), "the basmala is followed: {shown:?}");
    assert!(shown.iter().all(|(l, _)| l.0 != 1), "never al-Fatiha: {shown:?}");
    let p = t.current().unwrap();
    assert_eq!((p.loc.0, p.state), (69, State::Locked), "{shown:?}");
}

/// `ayahs_with_sadaqa_allahu_do_not_end_the_reading` with a breath before each ayah and weaker evidence.
#[test]
fn ayahs_with_sadaqa_allahu_do_not_end_a_softly_heard_reading() {
    for (from, to) in [((3, 93, 1), (3, 97, 1)), ((33, 21, 1), (33, 23, 1))] {
        let Some(mut t) = tracker() else { return };
        let r = word_of(&t, from)..word_of(&t, to);
        t.set_visible(r);
        let mut log = vec![];
        silence(&mut t, 30);
        let mut w = word_of(&t, from);
        while w < word_of(&t, to) {
            let ch = t.chain();
            let next = ch.verse_first_word[ch.verse[w as usize] as usize + 1];
            let (a, b) = (ch.word_start[w as usize] as usize, ch.word_start[next as usize] as usize);
            breath(&mut t, 2);
            recite_soft_units(&mut t, a, b, 0.5, &mut log);
            silence(&mut t, 15);
            w = next;
        }
        assert!(log.iter().all(|p| p.loc.0 != 0 || ![CLOSING, CLOSING_LONG].contains(&p.loc.1)), "{:?}", log.iter().filter(|p| p.loc.0 == 0).collect::<Vec<_>>());
    }
}

/// After the isti'adha, and after an-Nas, the next ayah shown at the onset is never the formula that follows in the
/// chain (ṣadaqa-llāhu-l-ʿaẓīm after the isti'adha, the isti'adha after an-Nas): nothing leads there.
#[test]
fn the_onset_never_shows_a_formula_that_only_follows_in_the_chain() {
    let Some(mut t) = tracker() else { return };
    let r = word_of(&t, (67, 1, 1))..word_of(&t, (67, 13, 1));
    t.set_visible(r);
    let mut log = vec![];
    silence(&mut t, 30);
    recite_extra(&mut t, ISTIADHA, &mut log);
    silence(&mut t, 15);
    breath(&mut t, 2);
    recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
    silence(&mut t, 15);
    breath(&mut t, 2);
    recite_span(&mut t, (67, 1, 1), (67, 2, 1), &mut log);
    let closing: Vec<_> = log.iter().filter(|p| p.loc.0 == 0 && [CLOSING, CLOSING_LONG].contains(&p.loc.1)).map(|p| (p.loc, p.state)).collect();
    assert!(closing.is_empty(), "after the isti'adha: {closing:?}");

    let Some(mut t) = tracker() else { return };
    let r = word_of(&t, (113, 1, 1))..word_of(&t, (114, 6, 3));
    t.set_visible(r);
    let mut log = vec![];
    silence(&mut t, 30);
    let end = t.chain().loc.iter().rposition(|l| l.0 == 114).unwrap() as u32 + 1;
    let (a, b) = (word_pos(&t, (114, 1, 1)), t.chain().word_start[end as usize] as usize);
    recite(&mut t, a, b, 5, &mut log);
    silence(&mut t, 20);
    breath(&mut t, 2);
    let start = log.len();
    recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
    let istiadha: Vec<_> = log[start..].iter().filter(|p| (p.loc.0, p.loc.1) == (0, ISTIADHA)).map(|p| (p.loc, p.state)).collect();
    assert!(istiadha.is_empty(), "after an-Nas: {istiadha:?}");
}

/// Recites the words from `from` up to `to` with their first units heard as `heard`.
fn recite_misheard(t: &mut Tracker, from: (u16, u16, u16), to: (u16, u16, u16), heard: &[u8], log: &mut Vec<Pointer>) {
    let (a, b) = (word_pos(t, from), word_pos(t, to));
    let mut units = t.chain().unit[a..b].to_vec();
    units[..heard.len()].copy_from_slice(heard);
    recite_units(t, &units, 5, log);
}

/// The first `n` units of the word at `loc`.
fn opening(t: &Tracker, loc: (u16, u16, u16), n: usize) -> Vec<u8> {
    let p = word_pos(t, loc);
    t.chain().unit[p..p + n].to_vec()
}

/// Al-Jumu'ah 62:6-7 and al-Baqarah 2:94-95 differ in a few words. Read on its page (opened by the reader or by the
/// pointer), with the words telling 62:7 from 2:95 heard softly, 62:7 never slides into 2:96, off the page, even when
/// 62:8's "qu-" is heard as the "wa-" opening 2:96 (the user's reading of page 553, 43.8 s in).
#[test]
fn a_look_alike_off_the_page_is_not_slid_into() {
    for by_reader in [false, true] {
        let Some(mut t) = tracker() else { return };
        t.set_page(page_of(&t, (62, 1, 1), (62, 9, 1)), by_reader);
        let mut log = vec![];
        silence(&mut t, 30);
        recite_span(&mut t, (62, 6, 1), (62, 7, 1), &mut log);
        recite_soft(&mut t, (62, 7, 1), (62, 7, 3), 0.5, &mut log);
        recite_span(&mut t, (62, 7, 3), (62, 8, 1), &mut log);
        let heard = opening(&t, (2, 96, 1), 2);
        recite_misheard(&mut t, (62, 8, 1), (62, 9, 1), &heard, &mut log);
        let shown: Vec<_> = log.iter().map(|p| (p.loc, p.state)).collect();
        assert!(shown.iter().all(|(l, _)| l.0 != 2), "by reader {by_reader}: {shown:?}");
        let p = t.current().unwrap();
        assert_eq!((p.loc.0, p.loc.1, p.state), (62, 8, State::Locked), "by reader {by_reader}: {shown:?}");
    }
}

/// After al-Muzzammil the reader says the basmala, then al-Muddaththir, its "ya a-" heard as the "alla" opening 27:31 (the
/// user's, live): the basmala never slides into 27:31, which follows it inside an-Naml's 27:30, with the page known or not.
#[test]
fn the_basmala_never_slides_into_an_ayah() {
    for page in [false, true] {
        let Some(mut t) = tracker() else { return };
        if page {
            t.set_visible(page_of(&t, (73, 20, 1), (74, 18, 1)));
        }
        let mut log = vec![];
        silence(&mut t, 30);
        // 73:20's last twelve words.
        let end = word_of(&t, (74, 1, 1)) as usize;
        let (a, b) = (t.chain().word_start[end - 12] as usize, t.chain().word_start[end] as usize);
        recite(&mut t, a, b, 5, &mut log);
        silence(&mut t, 20);
        breath(&mut t, 2);
        let start = log.len();
        recite_span(&mut t, (1, 1, 1), (1, 2, 1), &mut log);
        silence(&mut t, 20);
        breath(&mut t, 2);
        let heard = opening(&t, (27, 31, 1), 4);
        recite_misheard(&mut t, (74, 1, 1), (74, 4, 1), &heard, &mut log);
        let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
        assert!(shown.iter().all(|(l, _)| l.0 != 27), "page {page}: {shown:?}");
        let p = t.current().unwrap();
        assert_eq!((p.loc.0, p.state), (74, State::Locked), "page {page}: {shown:?}");
    }
}

/// A reader who slides into a look-alike is still followed: from al-Qamar's 54:17 into 54:23 (after 54:22, the same ayah)
/// on their page, and from 62:7 into 2:96 with no page known or with 62:7's page open.
#[test]
fn a_reader_who_slides_into_a_look_alike_is_followed() {
    let cases = [(Some(((54, 7, 1), (54, 28, 1))), (54, 15, 1), (54, 18, 1), (54, 23, 1), (54, 25, 1)), (None, (62, 6, 1), (62, 8, 1), (2, 96, 1), (2, 97, 1)), (Some(((62, 1, 1), (62, 9, 1))), (62, 6, 1), (62, 8, 1), (2, 96, 1), (2, 97, 1))];
    for (page, from, end, twin, to) in cases {
        let Some(mut t) = tracker() else { return };
        if let Some((a, b)) = page {
            t.set_page(page_of(&t, a, b), true);
        }
        let mut log = vec![];
        silence(&mut t, 30);
        recite_span(&mut t, from, end, &mut log);
        let start = log.len();
        recite_span(&mut t, twin, to, &mut log);
        let shown: Vec<_> = log[start..].iter().map(|p| (p.loc, p.state)).collect();
        assert!(shown.iter().any(|&(l, s)| (l.0, l.1) == (twin.0, twin.1) && s == State::Locked), "{twin:?}: {shown:?}");
        let p = t.current().unwrap();
        assert_eq!((p.loc.0, p.loc.1 + 1, p.state), (to.0, to.1, State::Locked), "{twin:?}: {shown:?}");
    }
}

#[path = "ant_tests.rs"]
mod ant;
