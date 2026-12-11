//! The trainer's checkpoint chores and log line: pruning while training, the teacher's hash, the
//! per-log-interval accumulator.
use qv_nn::model::train::StepOut;
use std::path::Path;

/// Checkpoint steps to delete: all but the newest `keep` and the multiples of `every` (`keep` 0 deletes nothing).
pub fn prunable(steps: &[usize], keep: usize, every: usize) -> Vec<usize> {
    if keep == 0 {
        return vec![];
    }
    let mut s = steps.to_vec();
    s.sort_unstable();
    let cut = s.len().saturating_sub(keep);
    s[..cut].iter().copied().filter(|&n| every == 0 || n % every != 0).collect()
}

/// `prunable` applied to `dir`'s ckpt-N.qvw while training runs, so a long arm's checkpoints never pile up.
pub fn prune(dir: &Path, keep: usize, every: usize) -> anyhow::Result<usize> {
    let steps: Vec<usize> = std::fs::read_dir(dir)?
        .flatten()
        .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_prefix("ckpt-")?.strip_suffix(".qvw")?.parse().ok()))
        .collect();
    let gone = prunable(&steps, keep, every);
    for n in &gone {
        std::fs::remove_file(dir.join(format!("ckpt-{n}.qvw")))?;
    }
    Ok(gone.len())
}

/// FNV-1a over a file: which teacher a KD student learned from, in its `nn.kd`.
pub fn fnv64(path: &Path) -> anyhow::Result<u64> {
    use std::io::Read;
    let mut f = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
    let (mut h, mut buf) = (0xcbf2_9ce4_8422_2325u64, vec![0u8; 1 << 20]);
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(h);
        }
        for &b in &buf[..n] {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
}

#[derive(Default)]
pub struct Acc {
    n: usize,
    loss: f64,
    kd: f64,
    pub teacher: f64,
    heard: [usize; 2],
    rows: usize,
    secs: [f64; 3],
    pub wait: f64,
    clipped: usize,
    pub skipped: usize,
    rs: [usize; 4],
}

impl Acc {
    pub fn add(&mut self, out: &StepOut, rows: usize, r: usize) {
        self.n += 1;
        self.loss += out.loss.loss;
        self.kd += out.loss.kd;
        self.heard.iter_mut().zip(out.loss.heard).for_each(|(a, h)| *a += h);
        self.rows += rows;
        self.secs.iter_mut().zip(out.secs).for_each(|(a, s)| *a += s);
        self.clipped += out.norms.iter().filter(|&&n| n > 5.0).count();
        self.rs[r.min(3)] += 1;
    }

    pub fn line(&self, step: usize, lr: f64, dt: f64, mem: [f64; 4], (scale, total): (f32, u64)) -> String {
        let n = self.n.max(1) as f64;
        format!(
            "step {step} loss {:.4} kd {:.4} pause {:.2}% lr {lr:.2e} R0..3 {:?} | {:.2} s/step (fwd {:.2} bwd {:.2} adamw {:.3} teacher {:.2} loader wait {:.2}), {:.0}x realtime, {} clipped, {} skipped ({total} in all, S {scale}) | RSS {:.0} MB (anon {:.0}, file {:.0}, peak {:.0})",
            self.loss / n, self.kd / n, 100.0 * self.heard[0] as f64 / self.heard[1].max(1) as f64, self.rs, dt / n, self.secs[0] / n, self.secs[1] / n, self.secs[2] / n, self.teacher / n, self.wait / n, self.rows as f64 / 100.0 / dt, self.clipped, self.skipped, mem[0], mem[1], mem[2], mem[3]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pruning_keeps_the_newest_and_the_milestones() {
        let s: Vec<usize> = (1..=12).map(|i| i * 250).collect();
        assert_eq!(prunable(&s, 4, 1000), [250, 500, 750, 1250, 1500, 1750]);
        assert_eq!(prunable(&s, 0, 1000), Vec::<usize>::new());
        assert_eq!(prunable(&s[..3], 4, 1000), Vec::<usize>::new());
        assert_eq!(prunable(&[30, 10, 20, 50, 40, 60], 4, 0), [10, 20]);
        let d = std::env::temp_dir().join(format!("qv-prune-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for n in [10, 20, 30, 40, 50, 60] {
            std::fs::write(d.join(format!("ckpt-{n}.qvw")), b"x").unwrap();
        }
        std::fs::write(d.join("ckpt.part"), b"x").unwrap();
        assert_eq!(prune(&d, 4, 20).unwrap(), 1);
        let mut left: Vec<String> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["ckpt-20.qvw", "ckpt-30.qvw", "ckpt-40.qvw", "ckpt-50.qvw", "ckpt-60.qvw", "ckpt.part"]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
