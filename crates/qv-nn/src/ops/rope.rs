//! Rotary position embedding, half-split: (x₁, x₂) → (x₁cos θ − x₂sin θ, x₁sin θ + x₂cos θ) with
//! θᵢ = pos·base^(−2i/dh). Angles are computed in f64. The backward is the rotation by −θ.

use crate::real::Real;

pub const BASE: f64 = 10000.0;

/// cos/sin of every (position, pair) up to `max_pos`.
#[derive(Clone, Debug)]
pub struct Rope<T> {
    pub dh: usize,
    cos: Vec<T>,
    sin: Vec<T>,
}

impl<T: Real> Rope<T> {
    pub fn new(dh: usize, max_pos: usize) -> Rope<T> {
        Self::range(dh, 0..max_pos, false)
    }

    /// The tables as Burn's `rotate` computes them: f32 frequencies and angles, f32 cos/sin. G-B
    /// was trained on these; at a few thousand frames they are ~1e-4 rad off the exact angles.
    pub fn burn(dh: usize, max_pos: usize) -> Rope<T> {
        Self::range(dh, 0..max_pos, true)
    }

    /// Position `p` alone (apply it at 0), with the bits `new`'s or (`burn`) `burn`'s table holds there.
    pub fn one(dh: usize, p: usize, burn: bool) -> Rope<T> {
        Self::range(dh, p..p + 1, burn)
    }

    fn range(dh: usize, ps: std::ops::Range<usize>, burn: bool) -> Rope<T> {
        assert!(dh.is_multiple_of(2), "rope needs an even head width, not {dh}");
        let half = dh / 2;
        let (mut cos, mut sin) = (Vec::with_capacity(ps.len() * half), Vec::with_capacity(ps.len() * half));
        let inv: Vec<f32> = (0..half).map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / dh as f32)).collect();
        for p in ps {
            for (i, &f) in inv.iter().enumerate() {
                let (s, c) = if burn {
                    let a = p as f32 * f;
                    (a.sin() as f64, a.cos() as f64)
                } else {
                    (p as f64 * BASE.powf(-2.0 * i as f64 / dh as f64)).sin_cos()
                };
                cos.push(T::of(c));
                sin.push(T::of(s));
            }
        }
        Rope { dh, cos, sin }
    }

    /// The tables from position `p0` on: position i of the result is position p0 + i of `self`.
    pub fn shifted(&self, p0: usize) -> Rope<T> {
        let half = self.dh / 2;
        Rope { dh: self.dh, cos: self.cos[p0 * half..].to_vec(), sin: self.sin[p0 * half..].to_vec() }
    }

    pub fn max_pos(&self) -> usize {
        self.cos.len() / (self.dh / 2).max(1)
    }

    /// Rotates one head vector `x` (dh values) at `pos` into `y`; `inverse` rotates by −θ.
    #[inline]
    pub fn apply(&self, pos: usize, x: &[T], y: &mut [T], inverse: bool) {
        let half = self.dh / 2;
        let (cos, sin) = (&self.cos[pos * half..][..half], &self.sin[pos * half..][..half]);
        let (x1, x2) = x.split_at(half);
        let (y1, y2) = y.split_at_mut(half);
        for i in 0..half {
            let s = if inverse { -sin[i] } else { sin[i] };
            y1[i] = x1[i] * cos[i] - x2[i] * s;
            y2[i] = x1[i] * s + x2[i] * cos[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::randn;

    #[test]
    fn inverse_and_angles() {
        let rope = Rope::<f64>::new(8, 50);
        let x = randn::<f64>(8, 1.0, 1);
        let (mut y, mut z) = (vec![0.0; 8], vec![0.0; 8]);
        rope.apply(37, &x, &mut y, false);
        rope.apply(37, &y, &mut z, true);
        assert!(x.iter().zip(&z).all(|(a, b)| (a - b).abs() < 1e-14));
        // Pair 1 of dh 8 turns by 10000^(−1/4) = 0.1 rad per position.
        let mut e = vec![0.0; 8];
        e[1] = 1.0;
        rope.apply(3, &e, &mut y, false);
        assert!((y[1] - 0.3f64.cos()).abs() < 1e-14 && (y[5] - 0.3f64.sin()).abs() < 1e-14);
        // q·k after rotation depends on the offset only.
        let (q, k) = (randn::<f64>(8, 1.0, 2), randn::<f64>(8, 1.0, 3));
        let dot_at = |a: usize, b: usize| {
            let (mut qa, mut kb) = (vec![0.0; 8], vec![0.0; 8]);
            rope.apply(a, &q, &mut qa, false);
            rope.apply(b, &k, &mut kb, false);
            qa.iter().zip(&kb).map(|(x, y)| x * y).sum::<f64>()
        };
        assert!((dot_at(10, 4) - dot_at(30, 24)).abs() < 1e-12);
    }
}
