//! Causal-window distillation: student frame f matches the teacher frame g ∈ [f − lag, f] of its
//! segment whose distribution it is closest to, KL(p_t(g) ‖ p_s(f)). The student may lag the
//! teacher but never lead it. The teacher is a constant.

/// One segment of the loss: frames `seg.start + from..seg.end()` count, each with `weight`; teacher
/// frames before `from` may still be matched.
#[derive(Clone, Copy, Debug)]
pub struct KdSeg {
    pub seg: Seg,
    pub from: usize,
    pub weight: f64,
}

impl KdSeg {
    /// Every frame of each segment with one weight.
    pub fn all(segs: &[Seg], weight: f64) -> Vec<KdSeg> {
        segs.iter().map(|&seg| KdSeg { seg, from: 0, weight }).collect()
    }
}

use crate::ops::par::{Out, blocks};
use crate::ops::{Cx, Seg};
use crate::real::Real;

/// KL(p_t ‖ p_s) of one row pair of log-probs.
fn kl<T: Real>(t: &[T], s: &[T]) -> f64 {
    t.iter().zip(s).map(|(&t, &s)| t.f64().exp() * (t.f64() - s.f64())).sum()
}

/// Σ_seg weight·Σ_f min_g KL; adds −weight·p_t(g) into `dlp` (so dz = weight·(p_s − p_t(g))).
pub fn kd<T: Real>(cx: &Cx, student: &[T], teacher: &[T], c: usize, segs: &[KdSeg], lag: usize, dlp: Option<&mut [T]>) -> f64 {
    crate::ops::assert_disjoint(&segs.iter().map(|k| k.seg).collect::<Vec<_>>());
    assert_eq!(student.len(), teacher.len(), "student and teacher rows");
    let rows = student.len() / c;
    let mut per = vec![0f64; rows];
    let po = Out::new(&mut per);
    let go = dlp.map(Out::new);
    for &KdSeg { seg: g, from, weight } in segs {
        blocks(cx, g.len.saturating_sub(from), 64, &|lo, hi| {
            for f in g.start + from + lo..g.start + from + hi {
                let s = &student[f * c..][..c];
                let (mut best, mut at) = (f64::INFINITY, f);
                for src in (f.saturating_sub(lag).max(g.start)..=f).rev() {
                    let v = kl(&teacher[src * c..][..c], s);
                    if v < best {
                        (best, at) = (v, src);
                    }
                }
                // SAFETY: each row is written by one task.
                let p = unsafe { po.slice(f, 1) };
                p[0] = weight * best;
                if let Some(go) = go {
                    let d = unsafe { go.slice(f * c, c) };
                    for (d, &t) in d.iter_mut().zip(&teacher[at * c..][..c]) {
                        *d -= T::of(weight * t.f64().exp());
                    }
                }
            }
        });
    }
    segs.iter().flat_map(|k| &per[k.seg.start + k.from.min(k.seg.len)..k.seg.end()]).sum()
}

/// The teacher `d` frames later within each segment: row f takes row max(start, f − d), so a student
/// frame f is matched to teacher frames in [f − d − lag, f − d]. A teacher with more context than the
/// student spikes early; delaying it by its lead keeps the student from being pulled ahead of what it
/// can hear.
pub fn delayed<T: Real>(teacher: &[T], c: usize, segs: &[Seg], d: usize) -> Vec<T> {
    let mut out = teacher.to_vec();
    if d == 0 {
        return out;
    }
    for g in segs {
        for f in g.start..g.end() {
            let src = f.saturating_sub(d).max(g.start);
            out[f * c..][..c].copy_from_slice(&teacher[src * c..][..c]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{grad_check, randn};
    use crate::ops::packed;
    use crate::ops::softmax::{log_softmax_bwd, log_softmax_fwd};

    fn case<T: Real>() {
        let (c, segs) = (5, packed(&[8, 1, 6]));
        let segs = [KdSeg { seg: segs[0], from: 3, weight: 0.5 }, KdSeg { seg: segs[1], from: 0, weight: 0.2 }, KdSeg { seg: segs[2], from: 1, weight: 0.7 }];
        let rows = 15;
        let mut teacher = vec![T::ZERO; rows * c];
        log_softmax_fwd(&Cx::serial(), &randn::<T>(rows * c, 2.0, 91), c, &mut teacher);
        for lag in [0, 2] {
            let loss = |cx: &Cx, z: &[T], dz: Option<&mut [T]>| {
                let mut lp = vec![T::ZERO; rows * c];
                log_softmax_fwd(cx, z, c, &mut lp);
                let mut dlp = vec![T::ZERO; rows * c];
                let l = kd(cx, &lp, &teacher, c, &segs, lag, Some(&mut dlp));
                if let Some(dz) = dz {
                    log_softmax_bwd(cx, &lp, c, &dlp, dz);
                }
                vec![T::of(l)]
            };
            let fwd = |cx: &Cx, v: &[Vec<T>]| loss(cx, &v[0], None);
            let bwd = |cx: &Cx, v: &[Vec<T>], dy: &[T]| {
                let mut dz = vec![T::ZERO; rows * c];
                loss(cx, &v[0], Some(&mut dz));
                dz.iter_mut().for_each(|g| *g *= dy[0]);
                vec![dz]
            };
            grad_check(&format!("kd lag {lag}"), &[randn(rows * c, 1.5, 92)], &[0], &fwd, &bwd);
        }
    }

    #[test]
    fn kd_gradients() {
        case::<f64>();
        case::<f32>();
    }

    #[test]
    fn never_matches_a_later_teacher_frame() {
        // The teacher spikes at frame 3; a student spiking at frame 2 cannot be matched to it.
        let c = 3;
        let mut t = [(0.98f64).ln(), (0.01f64).ln(), (0.01f64).ln()].repeat(6);
        t[3 * c..4 * c].copy_from_slice(&[(0.01f64).ln(), (0.98f64).ln(), (0.01f64).ln()]);
        let mut early = t.clone();
        early[2 * c..3 * c].copy_from_slice(&t[3 * c..4 * c]);
        early[3 * c..4 * c].copy_from_slice(&t[..c]);
        let segs = KdSeg::all(&packed(&[6]), 1.0);
        let (on_time, lagging, leading) = (kd(&Cx::serial(), &t, &t, c, &segs, 2, None), {
            let mut late = t.clone();
            late[4 * c..5 * c].copy_from_slice(&t[3 * c..4 * c]);
            late[3 * c..4 * c].copy_from_slice(&t[..c]);
            kd(&Cx::serial(), &late, &t, c, &segs, 2, None)
        }, kd(&Cx::serial(), &early, &t, c, &segs, 2, None));
        assert!(on_time.abs() < 1e-12 && lagging < 1e-12, "{on_time} {lagging}");
        assert!(leading > 1.0, "{leading}");
    }

    #[test]
    fn a_delayed_teacher_moves_its_spike_within_the_segment() {
        let c = 2;
        let segs = packed(&[4, 3]);
        let t: Vec<f64> = (0..7 * c).map(|i| i as f64).collect();
        let d = delayed(&t, c, &segs, 2);
        let rows: Vec<f64> = d.chunks(c).map(|r| r[0] / 2.0).collect();
        assert_eq!(rows, vec![0.0, 0.0, 0.0, 1.0, 4.0, 4.0, 4.0]);
        assert_eq!(delayed(&t, c, &segs, 0), t);
    }
}
