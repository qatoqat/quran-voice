//! Plain CTC loss of one event (the N1a control): −ln P(units | frames) per frame over chain positions `from..to`,
//! a unit read as itself or its second form, optional units skippable (as the tracker's chain reads them).
use crate::latency_replay::Row;
use qv_track::Chain;

fn lse(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// None when the frames cannot hold the units.
pub fn ctc(ch: &Chain, (from, to): (usize, usize), rows: &[Row]) -> Option<f64> {
    let k = to.checked_sub(from).filter(|&k| k > 0)?;
    let lab = |i: usize| ch.unit[from + i];
    let opt = |i: usize| ch.opt[from + i];
    let required = (0..k).filter(|&i| !opt(i)).count();
    if rows.len() < required.max(1) {
        return None;
    }
    let emit = |r: &Row, i: usize| {
        let (u, a) = (ch.unit[from + i] as usize, ch.alt[from + i] as usize);
        let p = f64::from(r[u]).exp() + if a > 0 { f64::from(r[a]).exp() } else { 0.0 };
        p.max(1e-300).ln()
    };
    // State 2i: the blank before unit i (2k: the last blank); 2i + 1: unit i. Skipping optional units i-d+1..i-1
    // enters unit i from the blank before the first of them or from unit i-d.
    let skippable = |a: usize, b: usize| (a..b).all(opt);
    let ns = 2 * k + 1;
    let mut al = vec![f64::NEG_INFINITY; ns];
    al[0] = f64::from(rows[0][0]);
    for i in (0..k).filter(|&i| skippable(0, i)) {
        al[2 * i + 1] = emit(&rows[0], i);
    }
    let mut nx = vec![f64::NEG_INFINITY; ns];
    for r in &rows[1..] {
        for s in 0..ns {
            let mut v = al[s];
            if s % 2 == 0 {
                if s > 0 {
                    v = lse(v, al[s - 1]);
                }
                nx[s] = v + f64::from(r[0]);
            } else {
                let i = s / 2;
                for d in 1..=(i + 1).min(4) {
                    if !skippable(i + 1 - d, i) {
                        break;
                    }
                    v = lse(v, al[2 * (i + 1 - d)]);
                    if d <= i && lab(i - d) != lab(i) {
                        v = lse(v, al[2 * (i - d) + 1]);
                    }
                }
                nx[s] = v + emit(r, i);
            }
        }
        std::mem::swap(&mut al, &mut nx);
    }
    let mut end = f64::NEG_INFINITY;
    for i in (0..=k).filter(|&i| skippable(i, k)) {
        end = lse(end, al[2 * i]);
        if i > 0 {
            end = lse(end, al[2 * i - 1]);
        }
    }
    end.is_finite().then(|| -end / rows.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain() -> Option<Chain> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ref.json");
        Some(Chain::new(&qv_text::reference::Reference::load(&p).ok()?))
    }

    fn row(u: Option<u8>, p: f32) -> Row {
        let mut r = [((1.0 - p) / 40.0).ln(); crate::infer::CLASSES];
        r[u.map_or(0, usize::from)] = p.ln();
        r
    }

    #[test]
    fn a_clean_reading_costs_little_and_a_wrong_one_much() {
        let Some(ch) = chain() else { return };
        let w = ch.loc.iter().position(|&l| l == (36, 2, 1)).unwrap();
        let (a, b) = (ch.word_start[w] as usize, ch.word_start[w + 1] as usize);
        let units = |off: usize| -> Vec<Row> { (a..b).filter(|&j| off > 0 || !ch.opt[j]).flat_map(|j| [row(Some(ch.unit[j + off]), 0.9), row(None, 0.9)]).collect() };
        let good = ctc(&ch, (a, b), &units(0)).unwrap();
        let bad = ctc(&ch, (a, b), &units(b - a + 7)).unwrap_or(f64::INFINITY);
        assert!(good < 0.2 && bad > 1.0, "{good} {bad}");
        let all: Vec<Row> = (a..b).flat_map(|j| [row(Some(ch.unit[j]), 0.9), row(None, 0.9)]).collect();
        assert!(ctc(&ch, (a, b), &all).unwrap() < 0.2, "optional units may be read too");
        assert_eq!(ctc(&ch, (a, b), &units(0)[..1]), None, "too few frames");
    }

    #[test]
    fn units_come_in_order() {
        let Some(ch) = chain() else { return };
        let j = (1..ch.len() - 2).find(|&j| !ch.opt[j] && !ch.opt[j + 1] && !ch.opt[j + 2] && ch.unit[j] != ch.unit[j + 1] && ch.alt[j] == 0 && ch.alt[j + 1] == 0).unwrap();
        let (u, v) = (ch.unit[j], ch.unit[j + 1]);
        let tight = ctc(&ch, (j, j + 2), &[row(Some(u), 0.99), row(Some(v), 0.99)]).unwrap();
        assert!(tight < 0.05, "{tight}");
        assert!(ctc(&ch, (j, j + 2), &[row(Some(u), 0.99), row(Some(u), 0.99)]).unwrap() > 1.0);
    }
}
