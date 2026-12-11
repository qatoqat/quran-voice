//! QV_X_ANT_TENT: the next ayah's start shown ahead of the filter is Tentative until the filter's top reaches it.
use super::*;

/// A breath after the pause at 2:4's end (without QV_X_END_WAIT it anticipates 2:5), then 2:5 read softly: the states
/// 2:5's first word is shown in while the filter's best word is still before it, and once the filter is on it.
fn next_ayah_shown(tent: bool) -> Option<(Vec<State>, Vec<State>)> {
    let mut t = paused_after_2_4(false)?;
    t.set_ant_tent(tent);
    let next = word_of(&t, (2, 5, 1));
    let (a, b) = (word_pos(&t, (2, 5, 1)), word_pos(&t, (2, 5, 3)));
    let units: Vec<u8> = t.chain().unit[a..b].to_vec();
    let (mut early, mut reached) = (vec![], vec![]);
    let mut lp = [(0.004f32).ln(); C];
    lp[0] = 0.85f32.ln();
    for lp in std::iter::repeat_n(lp, 50).chain(soft_frames(&units, 0.5)) {
        t.push(&lp, 6.0);
        let p = t.current().unwrap();
        if p.word == next {
            if t.best_word() < next { early.push(p.state) } else { reached.push(p.state) }
        }
    }
    Some((early, reached))
}

#[test]
fn the_anticipated_ayah_is_tentative_until_the_filter_reaches_it() {
    let Some((early, reached)) = next_ayah_shown(false) else { return };
    assert!(early.contains(&State::Locked), "anticipation shows 2:5 Locked ahead of the filter: {early:?}");
    let (tent, after) = next_ayah_shown(true).unwrap();
    assert_eq!(tent.len(), early.len(), "shown at the same frames");
    let demoted = |(a, b): (&State, &State)| a == b || (*a == State::Locked && *b == State::Tentative);
    assert!(early.iter().zip(&tent).all(demoted), "only Locked shown Tentative: {early:?} {tent:?}");
    let locked = |v: &[State]| v.iter().filter(|&&s| s == State::Locked).count();
    assert!(locked(&tent) < locked(&early), "{tent:?}");
    assert_eq!(after, reached, "Locked as before once the filter is on it");
}
