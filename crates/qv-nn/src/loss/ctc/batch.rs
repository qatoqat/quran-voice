//! CTC over a packed batch: one alignment per item, in parallel on the pool.

use super::{Edges, occupancies};
use crate::ops::par::Out;
use crate::ops::{Cx, Seg};
use crate::real::Real;

/// One alignment: log-prob rows `rows` (the item's frames up to the stretch's end) against
/// `target`, the loss starting at `edges.from` within them. Several stretches of one item (clips)
/// share its leading rows; the rows each one writes, from..len, must not overlap.
#[derive(Clone, Copy, Debug)]
pub struct CtcItem<'a> {
    pub rows: Seg,
    pub target: &'a [u8],
    pub edges: Edges,
    pub weight: f64,
}

impl CtcItem<'_> {
    fn written(&self) -> (usize, usize) {
        (self.rows.start + self.edges.from.min(self.rows.len), self.rows.end())
    }
}

/// Each item's NLL (None: no alignment exists, and the item is skipped, as zero_infinity does);
/// adds −weight·γ into `dlp` for the others.
pub fn ctc<T: Real>(cx: &Cx, lp: &[T], c: usize, items: &[CtcItem], dlp: Option<&mut [T]>) -> Vec<Option<f64>> {
    let mut spans: Vec<(usize, usize)> = items.iter().map(CtcItem::written).collect();
    spans.sort();
    assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "CTC items write overlapping rows");
    let out = dlp.map(Out::new);
    let mut nll = vec![None; items.len()];
    let res = Out::new(&mut nll);
    cx.run(items.len(), &|i| {
        let it = &items[i];
        let (lo, hi) = it.written();
        let x = &lp[it.rows.start * c..it.rows.end() * c];
        // SAFETY: items write disjoint rows (checked above) and one result each.
        let g = out.map(|o| unsafe { o.slice(lo * c, (hi - lo) * c) });
        let r = unsafe { res.slice(i, 1) };
        r[0] = occupancies(x, it.rows.len, c, it.target, 0.0, -it.weight, g, it.edges);
    });
    nll
}
