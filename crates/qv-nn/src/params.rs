//! Every parameter in one aligned arena with a name/shape/offset table; gradients and optimizer
//! moments are parallel arenas of the same layout.

use crate::buf::{AVec, LINE};
use crate::ckpt::Checkpoint;
use crate::tensor::Tensor;
use std::collections::HashMap;
use std::io;

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub len: usize,
    /// Whether AdamW's weight decay applies.
    pub decay: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ParamSet {
    pub specs: Vec<ParamSpec>,
    pub data: AVec,
    index: HashMap<String, usize>,
}

impl ParamSet {
    /// Adds a zeroed tensor on its own cache line; returns its index.
    pub fn add(&mut self, name: &str, shape: &[usize], decay: bool) -> usize {
        assert!(!self.index.contains_key(name), "parameter {name} added twice");
        let len = shape.iter().product();
        let offset = self.data.len().next_multiple_of(LINE);
        self.data.resize(offset + len);
        self.specs.push(ParamSpec { name: name.to_string(), shape: shape.to_vec(), offset, len, decay });
        self.index.insert(name.to_string(), self.specs.len() - 1);
        self.specs.len() - 1
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    pub fn get(&self, i: usize) -> &[f32] {
        let s = &self.specs[i];
        &self.data[s.offset..][..s.len]
    }

    pub fn get_mut(&mut self, i: usize) -> &mut [f32] {
        let s = &self.specs[i];
        &mut self.data[s.offset..][..s.len]
    }

    /// Total parameters, excluding alignment padding.
    pub fn count(&self) -> usize {
        self.specs.iter().map(|s| s.len).sum()
    }

    /// A zeroed arena of the same layout, for gradients or moments.
    pub fn zeros_like(&self) -> AVec {
        AVec::zeros(self.data.len())
    }

    /// The tensors of `arena` (this set's layout) into `ck` as `<prefix><name>`.
    pub fn export(&self, arena: &[f32], prefix: &str, ck: &mut Checkpoint) {
        for s in &self.specs {
            ck.insert(&format!("{prefix}{}", s.name), Tensor::from_slice(&s.shape, &arena[s.offset..][..s.len]));
        }
    }

    /// Fills `arena` from `ck`'s `<prefix><name>` tensors; every one must be present and shaped
    /// alike.
    pub fn import(&self, arena: &mut [f32], prefix: &str, ck: &Checkpoint) -> io::Result<()> {
        for s in &self.specs {
            let key = format!("{prefix}{}", s.name);
            let t = ck.get(&key).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("checkpoint lacks {key}")))?;
            if t.shape() != s.shape.as_slice() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{key} is {:?}, expected {:?}", t.shape(), s.shape)));
            }
            arena[s.offset..][..s.len].copy_from_slice(t);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_checkpoint_round_trip() {
        let mut p = ParamSet::default();
        let w = p.add("w", &[3, 7], true);
        let b = p.add("b", &[7], false);
        assert_eq!((p.specs[b].offset % LINE, p.count()), (0, 28));
        p.get_mut(w).iter_mut().enumerate().for_each(|(i, v)| *v = i as f32);
        p.get_mut(b).fill(-1.0);
        let mut ck = Checkpoint::default();
        p.export(&p.data, "", &mut ck);
        let mut arena = p.zeros_like();
        p.import(&mut arena, "", &ck).unwrap();
        assert_eq!(&arena[..], &p.data[..]);
        assert!(p.import(&mut arena, "m/", &ck).is_err());
    }
}
