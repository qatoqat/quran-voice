use super::*;
use crate::infer::CLASSES;
use crate::latency_mtrace::same;
use crate::latency_replay::follow_law_with;

fn gate(tau: f32, hyst: usize, quiet: usize) -> Gate {
    Gate { fast_dir: "/f".into(), fast_r: 0, tau, hyst, quiet, paused: false }
}

fn row(unit: Option<u8>) -> Row {
    let mut r = [0.002f32.ln(); CLASSES];
    r[0] = 0.95f32.ln();
    if let Some(u) = unit {
        (r[u as usize], r[0]) = (0.9f32.ln(), 0.05f32.ln());
    }
    r
}

#[test]
fn a_switch_waits_for_the_hysteresis_and_for_both_streams_to_be_blank() {
    let g = gate(0.5, 3, 1);
    let (quiet, spike) = (vec![row(None); 20], (0..20).map(|f| row((f == 7).then_some(5))).collect::<Vec<_>>());
    let mut s = Switch::new(&g, 1);
    let got: Vec<bool> = [true, true, false, true, true, true, true].iter().enumerate().map(|(f, &w)| s.next(f, w, &quiet, &quiet)).collect();
    assert_eq!(got, [false, false, false, false, false, true, true], "three wishes in a row; a break starts the count over");
    let mut s = Switch::new(&g, 1);
    let got: Vec<bool> = (6..14).map(|f| s.next(f, true, &quiet, &spike)).collect();
    assert_eq!(got, [false, false, false, true, true, true, true, true], "slow frame 7 (out with fast frame 8) holds it to 9");
    let mut s = Switch::new(&g, 1);
    assert!(!s.next(0, true, &[], &quiet) && !s.next(5, true, &[], &quiet), "no fast rows: slow");
    assert!(gate(2.0, 1, 0).spell() == "gate=2,1,0,l" && !g.sure(None));
}

/// Ya-Sin read from 36:2 after a second of silence, a unit every 4 frames; the fast rows' spikes a frame later.
type Reading = (Chain, Vec<Row>, Vec<Row>, Vec<f32>);

fn reading() -> Option<Reading> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    let chain = Chain::new(&qv_text::reference::Reference::load(&p).ok()?);
    let w = chain.loc.iter().position(|&l| l == (36, 2, 1))?;
    let from = chain.word_start[w] as usize;
    let units = &chain.unit[from..from + 60];
    let at = |k: usize| if k >= 25 && (k - 25).is_multiple_of(4) { units.get((k - 25) / 4).copied() } else { None };
    let n = 25 + 4 * units.len() + 8;
    let slow: Vec<Row> = (0..n).map(|k| row(at(k))).collect();
    let fast: Vec<Row> = (0..n).map(|k| row(k.checked_sub(1).and_then(at))).collect();
    let energy = (0..n).map(|k| if k < 25 { 0.0 } else { 6.0 }).collect();
    Some((chain, fast, slow, energy))
}

#[test]
fn never_sure_is_the_slow_arm_and_a_sure_reading_moves_to_the_fast_rows_without_losing_a_spike() {
    let Some((chain, fast, slow, energy)) = reading() else { return };
    let voice = vec![f32::NAN; energy.len()];
    let feed = (160, crate::listen::last_sample(slow.len() + 2), Display::On);
    let plain = follow_law_with(&chain, &slow, (&energy, &voice), Law::Frame { r: 1 }, feed, |_, _| {});
    let never = follow(&chain, (&fast, &slow), (&energy, &voice), (&gate(2.0, 3, 1), 1), feed, |_, _| {});
    assert!(same(&plain, &never) && plain.logp == never.logp);
    let g = gate(0.2, 3, 1);
    let tr = follow(&chain, (&fast, &slow), (&energy, &voice), (&g, 1), feed, |_, _| {});
    let (q, switches) = usage(&tr, &fast, &slow);
    assert!(q > 50 && switches >= 1, "fast frames {q}, switches {switches}");
    let spikes = |t: &Trace| t.logp.iter().filter(|r| !blank(r)).count();
    assert_eq!(spikes(&tr), spikes(&plain), "every spike once");
    assert!(tr.release.windows(2).all(|w| w[0] <= w[1]));
    let first = tr.logp.iter().enumerate().position(|(f, r)| *r == fast[f] && *r != slow[f]).unwrap();
    assert_eq!(tr.release[first], crate::listen::last_sample(first + 1).div_ceil(160) * 160, "a fast frame comes out by R=0's law");
}
