//! Shaped, row-major, cache-line-aligned f32 tensors.

use crate::buf::AVec;
use crate::rng::Rng;
use std::ops::{Deref, DerefMut};

#[derive(Clone, Debug, Default)]
pub struct Tensor {
    shape: Vec<usize>,
    data: AVec,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor { shape: shape.to_vec(), data: AVec::zeros(shape.iter().product()) }
    }

    pub fn from_slice(shape: &[usize], v: &[f32]) -> Tensor {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "shape {shape:?} needs {} values", v.len());
        Tensor { shape: shape.to_vec(), data: AVec::from_slice(v) }
    }

    /// Normal(0, std) values from `rng`.
    pub fn randn(shape: &[usize], std: f32, rng: &mut Rng) -> Tensor {
        let mut t = Tensor::zeros(shape);
        t.iter_mut().for_each(|v| *v = rng.normal() * std);
        t
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Product of every dimension but the last: the row count of the 2-D view.
    pub fn rows(&self) -> usize {
        self.shape.split_last().map_or(1, |(_, r)| r.iter().product())
    }

    /// The last dimension: the row width of the 2-D view.
    pub fn cols(&self) -> usize {
        self.shape.last().copied().unwrap_or(1)
    }

    pub fn row(&self, i: usize) -> &[f32] {
        let c = self.cols();
        &self.data[i * c..][..c]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        let c = self.cols();
        &mut self.data[i * c..][..c]
    }

    pub fn reshape(mut self, shape: &[usize]) -> Tensor {
        assert_eq!(shape.iter().product::<usize>(), self.len(), "cannot view {:?} as {shape:?}", self.shape);
        self.shape = shape.to_vec();
        self
    }
}

impl Deref for Tensor {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.data
    }
}

impl DerefMut for Tensor {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_and_reshape() {
        let t = Tensor::from_slice(&[2, 3, 2], &(0..12).map(|v| v as f32).collect::<Vec<_>>());
        assert_eq!((t.rows(), t.cols()), (6, 2));
        assert_eq!(t.row(4), &[8.0, 9.0]);
        let t = t.reshape(&[3, 4]);
        assert_eq!(t.row(2), &[8.0, 9.0, 10.0, 11.0]);
        assert_eq!(Tensor::zeros(&[]).len(), 1);
    }
}
