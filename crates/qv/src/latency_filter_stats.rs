//! N1a's statistics: AUC (Mann-Whitney, ties halved), Spearman's rho (average ranks), and bootstrap intervals over
//! items (clusters).
use crate::latency_stats::Rng;

/// Average ranks (1-based) of `v`.
pub fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        idx[i..=j].iter().for_each(|&k| r[k] = avg);
        i = j + 1;
    }
    r
}

/// P(score of a positive > score of a negative); None without both.
pub fn auc(score: &[f64], pos: &[bool]) -> Option<f64> {
    let np = pos.iter().filter(|&&p| p).count();
    let nn = pos.len() - np;
    if np == 0 || nn == 0 {
        return None;
    }
    let r = ranks(score);
    let sum: f64 = r.iter().zip(pos).filter(|x| *x.1).map(|x| *x.0).sum();
    Some((sum - (np * (np + 1)) as f64 / 2.0) / (np * nn) as f64)
}

pub fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len() as f64;
    if x.len() < 3 {
        return None;
    }
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let cov: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let (vx, vy) = (x.iter().map(|a| (a - mx).powi(2)).sum::<f64>(), y.iter().map(|b| (b - my).powi(2)).sum::<f64>());
    (vx > 0.0 && vy > 0.0).then(|| cov / (vx * vy).sqrt())
}

pub fn spearman(x: &[f64], y: &[f64]) -> Option<f64> {
    pearson(&ranks(x), &ranks(y))
}

/// The 95% interval of `stat` over `draws` resamples of `n` clusters (None draws are left out).
pub fn boot(n: usize, draws: usize, seed: u64, mut stat: impl FnMut(&[usize]) -> Option<f64>) -> Option<(f64, f64)> {
    let mut rng = Rng::new(seed);
    let mut idx = vec![0; n];
    let mut v: Vec<f64> = (0..draws)
        .filter_map(|_| {
            idx.iter_mut().for_each(|i| *i = rng.below(n));
            stat(&idx)
        })
        .collect();
    if v.len() < draws / 2 {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    Some((q(0.025), q(0.975)))
}

pub fn fmt(x: Option<f64>) -> String {
    x.map_or("     -".into(), |v| format!("{v:6.3}"))
}

pub fn fmt_ci(x: Option<(f64, f64)>) -> String {
    x.map_or("[-]".into(), |(a, b)| format!("[{a:+.3} {b:+.3}]"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_and_rank_correlation_on_known_cases() {
        assert_eq!(ranks(&[3.0, 1.0, 3.0, 2.0]), vec![3.5, 1.0, 3.5, 2.0]);
        assert_eq!(auc(&[0.1, 0.4, 0.35, 0.8], &[false, false, true, true]), Some(0.75));
        assert_eq!(auc(&[1.0, 1.0], &[true, false]), Some(0.5));
        assert_eq!(auc(&[1.0], &[true]), None);
        let s = spearman(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 15.0, 40.0]).unwrap();
        assert!((s - 0.8).abs() < 1e-12, "{s}");
        assert_eq!(spearman(&[1.0, 2.0, 3.0], &[5.0, 5.0, 5.0]), None);
        let ci = boot(50, 200, 3, |idx| Some(idx.iter().map(|&i| i as f64).sum::<f64>() / idx.len() as f64)).unwrap();
        assert!(ci.0 < 24.5 && ci.1 > 24.5 && ci.1 - ci.0 < 20.0, "{ci:?}");
    }
}
