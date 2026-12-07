//! A training batch as qv's loader builds it (`crates/qv/src/data.rs` `Batch`), packed without
//! padding, and its encoding in a checkpoint so batches cross from the Burn workspace once.

use crate::ckpt::Checkpoint;
use crate::ops::{Seg, packed};
use crate::tensor::Tensor;
use std::io;
use std::ops::Range;

/// One utterance. Frame ranges are model frames (40 ms) from the item's start.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Item {
    /// fbank rows (10 ms).
    pub rows: usize,
    pub targets: Vec<u8>,
    /// The first frame of the loss: earlier frames hear an unlabelled prefix.
    pub loss_from: usize,
    /// Free lead and trail states in each clip's alignment.
    pub free: bool,
    /// Stretches aligned to consecutive runs of `targets`: (frames, units).
    pub clips: Vec<(Range<usize>, usize)>,
    /// Pause frames of a strict item asked to be blank beside its stretch.
    pub blank: Vec<Range<usize>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    pub n_mels: usize,
    /// Normalized fbank, the items' rows back to back.
    pub feats: Vec<f32>,
    pub items: Vec<Item>,
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

impl Batch {
    /// The items' fbank row segments.
    pub fn segs(&self) -> Vec<Seg> {
        packed(&self.items.iter().map(|i| i.rows).collect::<Vec<_>>())
    }

    /// fbank rows in all (100 per second of audio).
    pub fn rows(&self) -> usize {
        self.items.iter().map(|i| i.rows).sum()
    }

    pub fn write(&self, ck: &mut Checkpoint, prefix: &str) {
        let t = |rows: Vec<[usize; 4]>| Tensor::from_slice(&[rows.len(), 4], &rows.iter().flatten().map(|&v| v as f32).collect::<Vec<_>>());
        ck.insert(&format!("{prefix}feats"), Tensor::from_slice(&[self.rows(), self.n_mels], &self.feats));
        ck.insert(&format!("{prefix}items"), t(self.items.iter().map(|i| [i.rows, i.loss_from, i.free as usize, i.targets.len()]).collect()));
        let targets: Vec<f32> = self.items.iter().flat_map(|i| i.targets.iter().map(|&u| u as f32)).collect();
        ck.insert(&format!("{prefix}targets"), Tensor::from_slice(&[targets.len()], &targets));
        let each = |f: &dyn Fn(usize, &Item) -> Vec<[usize; 4]>| self.items.iter().enumerate().flat_map(|(n, i)| f(n, i)).collect();
        ck.insert(&format!("{prefix}clips"), t(each(&|n, i| i.clips.iter().map(|(r, u)| [n, r.start, r.end, *u]).collect())));
        ck.insert(&format!("{prefix}blank"), t(each(&|n, i| i.blank.iter().map(|r| [n, r.start, r.end, 0]).collect())));
    }

    pub fn read(ck: &Checkpoint, prefix: &str) -> io::Result<Batch> {
        let get = |name: &str| ck.get(&format!("{prefix}{name}")).ok_or_else(|| bad(format!("no {prefix}{name}")));
        let rows4 = |name: &str| -> io::Result<Vec<[usize; 4]>> {
            let t = get(name)?;
            if t.shape().len() != 2 || t.shape()[1] != 4 {
                return Err(bad(format!("{prefix}{name} is {:?}, not [n, 4]", t.shape())));
            }
            Ok(t.as_chunks::<4>().0.iter().map(|r| (*r).map(|v| v as usize)).collect())
        };
        let feats = get("feats")?;
        let n_mels = *feats.shape().get(1).ok_or_else(|| bad("feats is not 2-D".into()))?;
        let targets = get("targets")?;
        let mut items = Vec::new();
        let mut at = 0;
        for [rows, loss_from, free, n] in rows4("items")? {
            let units = targets.get(at..at + n).ok_or_else(|| bad("targets too short".into()))?;
            items.push(Item { rows, loss_from, free: free != 0, targets: units.iter().map(|&u| u as u8).collect(), ..Item::default() });
            at += n;
        }
        let n = items.len();
        let item = |i: usize| if i < n { Ok(i) } else { Err(bad(format!("item {i} of {n}"))) };
        for [i, a, b, u] in rows4("clips")? {
            items[item(i)?].clips.push((a..b, u));
        }
        for [i, a, b, _] in rows4("blank")? {
            items[item(i)?].blank.push(a..b);
        }
        let batch = Batch { n_mels, feats: feats.to_vec(), items };
        if batch.rows() * n_mels != batch.feats.len() {
            return Err(bad(format!("{} feature rows for items of {} rows", batch.feats.len() / n_mels, batch.rows())));
        }
        Ok(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_round_trip() {
        let items = vec![
            Item { rows: 3, targets: vec![4, 5], loss_from: 1, free: false, clips: vec![(1..9, 2)], blank: vec![0..1, 7..9] },
            Item { rows: 2, targets: vec![7], loss_from: 0, free: true, clips: vec![(0..4, 1)], blank: vec![] },
        ];
        let b = Batch { n_mels: 2, feats: (0..10).map(|v| v as f32).collect(), items };
        let mut ck = Checkpoint::default();
        b.write(&mut ck, "b/");
        let mut bytes = Vec::new();
        ck.write(&mut bytes).unwrap();
        assert_eq!(Batch::read(&Checkpoint::read(&bytes[..]).unwrap(), "b/").unwrap(), b);
    }
}
