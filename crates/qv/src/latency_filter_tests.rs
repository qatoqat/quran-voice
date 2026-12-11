use super::*;
use qv_track::filter::Weights;

fn chain() -> Option<Chain> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
    Some(Chain::new(&qv_text::reference::Reference::load(&p).ok()?))
}

fn row(u: Option<u8>) -> Row {
    let mut r = [0.002f32.ln(); crate::infer::CLASSES];
    match u {
        Some(u) => {
            r[u as usize] = 0.9f32.ln();
            r[0] = 0.05f32.ln();
        }
        None => r[0] = 0.95f32.ln(),
    }
    r
}

fn word(ch: &Chain, l: (u16, u16, u16)) -> u32 {
    ch.loc.iter().position(|&x| x == l).unwrap() as u32
}

/// 1 s of silence, then the units of words `w0..w1` (3 frames a unit), with one span per word.
fn read(ch: &Chain, w0: u32, w1: u32, units: impl Fn(usize) -> u8) -> (Vec<Row>, Vec<Weights>, Vec<f32>, Vec<Span>) {
    let (mut rows, mut spans) = (vec![row(None); 25], Vec::new());
    for w in w0..w1 {
        spans.push((rows.len() as f32 * 0.04, w, w));
        for j in ch.word_start[w as usize] as usize..ch.word_start[w as usize + 1] as usize {
            rows.extend([row(Some(units(j))), row(None), row(None)]);
        }
    }
    let w = |f: usize| Weights { q: 0.9, w_stay: 1.0, adv: if f < 25 { 0.0 } else { 0.9 }, lt: if f == 25 { 0.25 } else { 2e-4 }, eps: 0.02, opt_skip: 1.0, free_opt: true };
    let times = (0..rows.len()).map(|f| f as f32 * 0.04 + 0.1).collect();
    ((rows.clone()), (0..rows.len()).map(w).collect(), times, spans)
}

#[test]
fn the_graph_holds_the_ayahs_around_the_truth_their_twins_and_the_formulas() {
    let Some(ch) = chain() else { return };
    let (a, b) = (word(&ch, (36, 10, 1)), word(&ch, (36, 12, 1)));
    let edges = ch.slide_edges().0;
    let g = closed(&ch, &[(0.0, a, a), (5.0, b, b)], &edges);
    assert!(g.g.pos[..4].iter().all(Option::is_none));
    let has = |l: (u16, u16, u16)| g.word.contains(&word(&ch, l));
    assert!(has((36, 7, 1)) && has((36, 15, 1)) && !has((36, 6, 1)) && !has((36, 16, 1)), "3 ayahs either side");
    assert!(has((1, 1, 1)) && has((1, 3, 1)) && !has((1, 4, 1)), "the basmala and al-Fatiha's start");
    let twins: Vec<u32> = edges.iter().filter(|e| (7..=15).contains(&ch.loc[e.0 as usize].1) && ch.loc[e.0 as usize].0 == 36).map(|e| e.1).collect();
    assert!(twins.iter().all(|&t| g.word.contains(&t)), "every look-alike continuation");
    let gaps = g.g.pos.windows(2).filter(|w| w[0].is_some() && w[1].is_none()).count();
    assert!(gaps >= 2 && g.starts.iter().all(|&(w, i)| g.g.pos[i] == Some(ch.word_start[w as usize] as usize)));
}

#[test]
fn reading_the_truth_holds_it_and_garbage_goes_to_the_sink() {
    let Some(ch) = chain() else { return };
    let (a, b) = (word(&ch, (36, 2, 1)), word(&ch, (36, 6, 1)));
    let edges = ch.slide_edges().0;
    let o = Opts::default();
    let (rows, w, times, spans) = read(&ch, a, b, |j| ch.unit[j]);
    let g = closed(&ch, &spans, &edges);
    let m = g.run(&ch, &rows, &w, &times, (&spans, 36), &o);
    let last = m.last().unwrap();
    assert!(last.truth > 0.9 && last.sink < 0.05 && last.loss(&o) < 0.1, "{last:?}");
    let (rows, ..) = read(&ch, a, b, |j| 1 + ((ch.unit[j] as usize * 7 + j) % 30) as u8);
    let m = g.run(&ch, &rows, &w, &times, (&spans, 36), &o);
    let last = m.last().unwrap();
    assert!(last.sink > last.truth && last.loss(&o) > 1.0, "{last:?}");
    let x: Opts = "x=0.5,gamma=0.1,c=2,m0=0.4,win=1,sigma=0.2".parse().unwrap();
    assert_eq!((x.x, x.gamma, x.c, x.m0, x.win, x.sigma), (0.5, 0.1, 2.0, 0.4, 1.0, 0.2));
    assert_eq!(x.to_string().parse::<Opts>().unwrap(), x);
    assert!("y=1".parse::<Opts>().is_err());
}
