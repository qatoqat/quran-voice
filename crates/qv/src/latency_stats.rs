//! Percentiles with bootstrap confidence intervals, over events or over files (clusters).

/// Bootstrap draws for every interval.
const DRAWS: usize = 2000;

/// splitmix64: a fixed seed, so every report is reproducible.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// numpy's linear percentile of sorted values, q in 0..=1.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = (sorted.len() - 1) as f64 * q;
    let i = pos.floor() as usize;
    let next = sorted[(i + 1).min(sorted.len() - 1)];
    sorted[i] + (pos - i as f64) * (next - sorted[i])
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

/// The 95% percentile interval of `stat` over resamples of `n` items.
pub fn interval(n: usize, seed: u64, mut stat: impl FnMut(&[usize]) -> f64) -> (f64, f64) {
    let mut rng = Rng::new(seed);
    let mut idx = vec![0; n];
    let mut draws: Vec<f64> = (0..DRAWS)
        .map(|_| {
            idx.iter_mut().for_each(|i| *i = rng.below(n));
            stat(&idx)
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    (quantile(&draws, 0.025), quantile(&draws, 0.975))
}

/// `name n=.. p10 x [lo hi] p50 .. p90 .. mean ..`, in ms of seconds `v`.
pub fn line(name: &str, v: &[f64]) -> String {
    if v.is_empty() {
        return format!("{name:<44} n=  0");
    }
    let ms: Vec<f64> = v.iter().map(|x| x * 1000.0).collect();
    let s = sorted(&ms);
    let mut out = format!("{name:<44} n={:3}", v.len());
    for q in [0.1, 0.5, 0.9] {
        let (lo, hi) = interval(ms.len(), 7 + (q * 100.0) as u64, |idx| quantile(&sorted(&idx.iter().map(|&i| ms[i]).collect::<Vec<_>>()), q));
        out += &format!("  p{:<2} {:5.0} [{lo:4.0} {hi:4.0}]", (q * 100.0) as u32, quantile(&s, q));
    }
    out + &format!("  mean {:5.0}", ms.iter().sum::<f64>() / ms.len() as f64)
}

/// A share of `k` in `n` with its 95% interval, over items.
pub fn share(k: usize, n: usize) -> String {
    let hits: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i < k))).collect();
    if n == 0 {
        return "0/0".into();
    }
    let (lo, hi) = interval(n, 3, |idx| idx.iter().map(|&i| hits[i]).sum::<f64>() / n as f64);
    format!("{k}/{n} = {:.1}% [{:.1} {:.1}]", 100.0 * k as f64 / n as f64, 100.0 * lo, 100.0 * hi)
}

/// A rate per minute pooled over files (`(count, minutes)` each), with its 95% interval resampling files.
pub fn rate(files: &[(f64, f64)]) -> (f64, f64, f64) {
    let pooled = |idx: &[usize]| {
        let (c, m) = idx.iter().fold((0.0, 0.0), |(c, m), &i| (c + files[i].0, m + files[i].1));
        c / m.max(1e-9)
    };
    let all: Vec<usize> = (0..files.len()).collect();
    let (lo, hi) = interval(files.len(), 11, pooled);
    (pooled(&all), lo, hi)
}

/// The difference of two pooled rates on the same files (b − a), with its paired 95% interval.
pub fn paired(a: &[(f64, f64)], b: &[(f64, f64)]) -> (f64, f64, f64) {
    let diff = |idx: &[usize]| {
        let r = |v: &[(f64, f64)]| {
            let (c, m) = idx.iter().fold((0.0, 0.0), |(c, m), &i| (c + v[i].0, m + v[i].1));
            c / m.max(1e-9)
        };
        r(b) - r(a)
    };
    let all: Vec<usize> = (0..a.len()).collect();
    let (lo, hi) = interval(a.len(), 13, diff);
    (diff(&all), lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_interpolate_and_intervals_hold_the_estimate() {
        let s = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(quantile(&s, 0.5), 2.5);
        assert!((quantile(&s, 0.1) - 1.3).abs() < 1e-12);
        let v: Vec<f64> = (0..201).map(|i| f64::from(i) / 1000.0).collect();
        let l = line("x", &v);
        assert!(l.contains("p50   100"), "{l}");
        let (r, lo, hi) = rate(&[(2.0, 1.0), (4.0, 1.0), (0.0, 2.0)]);
        assert!((r - 1.5).abs() < 1e-12 && lo <= r && r <= hi);
        let (d, lo, hi) = paired(&[(1.0, 1.0), (1.0, 1.0)], &[(2.0, 1.0), (2.0, 1.0)]);
        assert_eq!((d, lo, hi), (1.0, 1.0, 1.0));
    }
}
