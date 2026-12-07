//! Bootstrap over clusters (files, or single onsets): a statistic of the values pooled from resampled clusters, and the
//! paired difference of two arms measured on the same clusters (the same resample drawn for both).
use crate::latency_stats::interval;

#[derive(Clone, Copy, Debug)]
pub enum Stat {
    /// numpy's linear percentile, q in 0..=1.
    Q(f64),
    Mean,
}

/// Estimate, 95% interval and the values behind it; a paired difference also counts the clusters whose values differ
/// between the arms (its interval is only as wide as they make it: none differing gives a zero-width interval, which
/// does not estimate the difference).
#[derive(Clone, Copy, Debug)]
pub struct Est {
    pub x: f64,
    pub lo: f64,
    pub hi: f64,
    pub n: usize,
    pub d: Option<usize>,
}

fn select(v: &mut [f64], q: f64) -> f64 {
    let pos = (v.len() - 1) as f64 * q;
    let i = pos.floor() as usize;
    let (_, &mut a, right) = v.select_nth_unstable_by(i, f64::total_cmp);
    let b = right.iter().copied().fold(f64::INFINITY, f64::min);
    if right.is_empty() { a } else { a + (pos - i as f64) * (b - a) }
}

fn stat(v: &mut [f64], s: Stat) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    match s {
        Stat::Q(q) => select(v, q),
        Stat::Mean => v.iter().sum::<f64>() / v.len() as f64,
    }
}

fn pooled(cl: &[Vec<f64>], idx: &[usize], buf: &mut Vec<f64>) {
    buf.clear();
    idx.iter().for_each(|&i| buf.extend_from_slice(&cl[i]));
}

pub fn est(cl: &[Vec<f64>], s: Stat, seed: u64) -> Est {
    let all: Vec<usize> = (0..cl.len()).collect();
    let mut buf = Vec::new();
    pooled(cl, &all, &mut buf);
    let n = buf.len();
    let x = stat(&mut buf, s);
    if cl.is_empty() || n == 0 {
        return Est { x, lo: f64::NAN, hi: f64::NAN, n, d: None };
    }
    let (lo, hi) = interval(cl.len(), seed, |idx| {
        pooled(cl, idx, &mut buf);
        stat(&mut buf, s)
    });
    Est { x, lo, hi, n, d: None }
}

/// b − a on the same clusters.
pub fn diff(a: &[Vec<f64>], b: &[Vec<f64>], s: Stat, seed: u64) -> Est {
    assert_eq!(a.len(), b.len(), "paired arms need the same clusters");
    let (mut ba, mut bb) = (Vec::new(), Vec::new());
    let mut d = |idx: &[usize]| {
        pooled(a, idx, &mut ba);
        pooled(b, idx, &mut bb);
        stat(&mut bb, s) - stat(&mut ba, s)
    };
    let all: Vec<usize> = (0..a.len()).collect();
    let x = d(&all);
    let n = a.iter().zip(b).filter(|(x, y)| !x.is_empty() && !y.is_empty()).count();
    let differ = Some(a.iter().zip(b).filter(|(x, y)| x.iter().map(|v| v.to_bits()).ne(y.iter().map(|v| v.to_bits()))).count());
    if a.is_empty() {
        return Est { x, lo: f64::NAN, hi: f64::NAN, n, d: differ };
    }
    let (lo, hi) = interval(a.len(), seed, d);
    Est { x, lo, hi, n, d: differ }
}

/// A pooled ratio Σnum/Σden over clusters `(num, den)`, resampling clusters.
pub fn ratio(cl: &[(f64, f64)], seed: u64) -> Est {
    let r = |idx: &[usize]| {
        let (a, b) = idx.iter().fold((0.0, 0.0), |(a, b), &i| (a + cl[i].0, b + cl[i].1));
        a / b
    };
    let all: Vec<usize> = (0..cl.len()).collect();
    let (lo, hi) = if cl.is_empty() { (f64::NAN, f64::NAN) } else { interval(cl.len(), seed, r) };
    Est { x: r(&all), lo, hi, n: cl.len(), d: None }
}

/// b − a of pooled ratios on the same clusters.
pub fn ratio_diff(a: &[(f64, f64)], b: &[(f64, f64)], seed: u64) -> Est {
    assert_eq!(a.len(), b.len(), "paired arms need the same clusters");
    let r = |v: &[(f64, f64)], idx: &[usize]| {
        let (x, y) = idx.iter().fold((0.0, 0.0), |(x, y), &i| (x + v[i].0, y + v[i].1));
        x / y
    };
    let d = |idx: &[usize]| r(b, idx) - r(a, idx);
    let all: Vec<usize> = (0..a.len()).collect();
    let (lo, hi) = if a.is_empty() { (f64::NAN, f64::NAN) } else { interval(a.len(), seed, d) };
    let differ = a.iter().zip(b).filter(|(x, y)| x.0.to_bits() != y.0.to_bits() || x.1.to_bits() != y.1.to_bits()).count();
    Est { x: d(&all), lo, hi, n: a.len(), d: Some(differ) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_matches_sorted_percentiles() {
        let mut v = vec![4.0, 1.0, 3.0, 2.0];
        assert_eq!(select(&mut v, 0.5), 2.5);
        assert!((select(&mut v, 0.1) - 1.3).abs() < 1e-12);
        assert_eq!(select(&mut [7.0], 0.9), 7.0);
    }

    #[test]
    fn a_constant_shift_is_paired_exactly_and_clusters_pool() {
        let a: Vec<Vec<f64>> = (0..30).map(|i| vec![f64::from(i), f64::from(i) + 0.5]).collect();
        let b: Vec<Vec<f64>> = a.iter().map(|c| c.iter().map(|x| x + 10.0).collect()).collect();
        let d = diff(&a, &b, Stat::Q(0.5), 1);
        assert!((d.x - 10.0).abs() < 1e-9 && (d.lo - 10.0).abs() < 1e-9 && (d.hi - 10.0).abs() < 1e-9);
        assert_eq!((d.d, diff(&a, &a, Stat::Mean, 1).d), (Some(30), Some(0)), "clusters differing");
        let e = est(&a, Stat::Mean, 1);
        assert_eq!(e.n, 60);
        assert!(e.lo <= e.x && e.x <= e.hi);
        let r = ratio(&[(1.0, 2.0), (3.0, 2.0)], 1);
        assert_eq!(r.x, 1.0);
        assert_eq!(ratio_diff(&[(1.0, 1.0); 5], &[(3.0, 1.0); 5], 1).x, 2.0);
        let mut b = [(1.0, 1.0); 5];
        b[2].0 = 0.0;
        assert_eq!(ratio_diff(&[(1.0, 1.0); 5], &b, 1).d, Some(1));
    }
}
