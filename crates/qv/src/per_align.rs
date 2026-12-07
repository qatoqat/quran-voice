//! Unit alignment for `qv bench-per-pro`: the edit distance `train::edit_distance` counts, split into substitutions,
//! deletions and insertions with the pairs behind them, optionally with free edges (hypothesis units before the first
//! and after the last reference unit cost nothing: the isti'adha and basmala a whole-surah recording opens with).
use qv_text::units;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ops {
    pub sub: usize,
    pub del: usize,
    pub ins: usize,
    /// Hypothesis units left out at the free edges.
    pub freed: usize,
    /// (reference, hypothesis) of each substitution.
    pub subs: Vec<(u8, u8)>,
    pub dels: Vec<u8>,
    pub inss: Vec<u8>,
}

impl Ops {
    pub fn errors(&self) -> usize {
        self.sub + self.del + self.ins
    }
}

const DIAG: u8 = 0;
const DEL: u8 = 1;
const INS: u8 = 2;

/// A minimum-cost alignment of `hyp` to `refr`; ties prefer a diagonal step, then a deletion.
pub fn align(hyp: &[u8], refr: &[u8], free_edges: bool) -> Ops {
    let (n, m) = (refr.len(), hyp.len());
    let w = m + 1;
    let mut tr = vec![INS; (n + 1) * w];
    let mut prev: Vec<u32> = (0..=m as u32).map(|j| if free_edges { 0 } else { j }).collect();
    let mut cur = vec![0u32; w];
    for i in 1..=n {
        cur[0] = i as u32;
        tr[i * w] = DEL;
        for j in 1..=m {
            let d = prev[j - 1] + u32::from(refr[i - 1] != hyp[j - 1]);
            let (del, ins) = (prev[j] + 1, cur[j - 1] + 1);
            (cur[j], tr[i * w + j]) = if d <= del && d <= ins { (d, DIAG) } else if del <= ins { (del, DEL) } else { (ins, INS) };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let end = if free_edges { (0..=m).min_by_key(|&j| (prev[j], std::cmp::Reverse(j))).unwrap_or(m) } else { m };
    let mut o = Ops { freed: m - end, ..Ops::default() };
    let (mut i, mut j) = (n, end);
    while i > 0 || j > 0 {
        if i == 0 {
            if free_edges {
                o.freed += j;
                break;
            }
            o.ins += 1;
            o.inss.push(hyp[j - 1]);
            j -= 1;
            continue;
        }
        match tr[i * w + j] {
            DIAG => {
                if refr[i - 1] != hyp[j - 1] {
                    o.sub += 1;
                    o.subs.push((refr[i - 1], hyp[j - 1]));
                }
                (i, j) = (i - 1, j - 1);
            }
            DEL => {
                o.del += 1;
                o.dels.push(refr[i - 1]);
                i -= 1;
            }
            _ => {
                o.ins += 1;
                o.inss.push(hyp[j - 1]);
                j -= 1;
            }
        }
    }
    o.subs.reverse();
    o.dels.reverse();
    o.inss.reverse();
    o
}

/// Long vowels as their short ones (A→a, I→i, U→u), repeats merged as CTC merges them: a diagnostic, how much of the
/// error is vowel length alone.
pub fn length_merged(u: &[u8]) -> Vec<u8> {
    let short = |x: u8| match units::name(x) {
        "A" => units::id("a"),
        "I" => units::id("i"),
        "U" => units::id("u"),
        _ => x,
    };
    let mut out: Vec<u8> = Vec::with_capacity(u.len());
    for x in u.iter().map(|&x| short(x)) {
        if out.last() != Some(&x) {
            out.push(x);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::edit_distance;

    fn rng_seq(seed: &mut u64, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                1 + ((*seed >> 33) % 5) as u8
            })
            .collect()
    }

    #[test]
    fn strict_counts_are_the_trainers_edit_distance_split() {
        let mut s = 7u64;
        for k in 0..300 {
            let (a, b) = (rng_seq(&mut s, k % 23), rng_seq(&mut s, (k * 7) % 19));
            let o = align(&a, &b, false);
            assert_eq!(o.errors(), edit_distance(&a, &b), "{a:?} {b:?}");
            assert_eq!((o.subs.len(), o.dels.len(), o.inss.len(), o.freed), (o.sub, o.del, o.ins, 0));
            assert_eq!(b.len() + o.ins, a.len() + o.del, "every reference unit is matched, substituted or deleted");
            let free = align(&a, &b, true);
            assert!(free.errors() <= o.errors() && o.errors() <= free.errors() + free.freed);
            assert_eq!(b.len() + free.ins + free.freed, a.len() + free.del);
        }
    }

    #[test]
    fn ops_name_the_units() {
        let o = align(&[1, 9, 3, 5, 4], &[1, 2, 3, 4], false);
        assert_eq!((o.sub, o.del, o.ins, o.subs, o.inss), (1, 0, 1, vec![(2, 9)], vec![5]));
        let o = align(&[1, 3], &[1, 2, 3], false);
        assert_eq!((o.del, o.dels.clone(), o.errors()), (1, vec![2], 1));
        assert_eq!(align(&[], &[1, 2], false).dels, [1, 2]);
        assert_eq!(align(&[1, 2], &[], false).inss, [1, 2]);
    }

    #[test]
    fn free_edges_drop_only_the_outer_hypothesis() {
        let (pre, text, post) = ([7u8, 8, 9, 7, 8], [1u8, 2, 3, 4, 5, 6], [9u8, 9]);
        let hyp: Vec<u8> = pre.iter().chain(&text).chain(&post).copied().collect();
        let o = align(&hyp, &text, true);
        assert_eq!((o.errors(), o.freed), (0, 7));
        assert_eq!(align(&hyp, &text, false).errors(), 7);
        let mut inner = text.to_vec();
        inner.insert(3, 9);
        let o = align(&[&pre[..], &inner].concat(), &text, true);
        assert_eq!((o.ins, o.inss.clone(), o.freed), (1, vec![9], 5), "an insertion inside the text still counts");
        assert_eq!(align(&[], &text, true).del, 6);
    }

    #[test]
    fn length_merge_maps_long_vowels_and_merges_repeats() {
        let u = |s: &str| s.split(' ').map(units::id).collect::<Vec<u8>>();
        assert_eq!(length_merged(&u("q a A l a I n")), u("q a l a i n"));
        assert_eq!(length_merged(&u("r a H m A n i")), u("r a H m a n i"));
    }
}
