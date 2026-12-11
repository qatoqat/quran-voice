//! The device CTC (`op::ctc`) against qv-nn's host `model::loss::ctc_loss` on synthetic
//! log-probs: strict and free items, several clips, a loss that starts late, pause and blank
//! frames, an empty target and an item that cannot align. The device's f64 exp and ln are not
//! glibc's, so dlp agrees to f32 rounding (1e-7) and the loss to 1e-9 relative.

use crate::dev;
use crate::error::Result;
use crate::exec::Exec;
use crate::gemm::Path;
use crate::validate_ops::{Dev, Report, Tol, compare, randn};
use qv_nn::Cx;
use qv_nn::model::Item;
use qv_nn::model::loss::ctc_loss;
use qv_nn::ops::packed;

#[cfg(test)]
mod tests;

fn item(targets: &[u8], loss_from: usize, free: bool, clips: &[(std::ops::Range<usize>, usize)], blank: &[std::ops::Range<usize>]) -> Item {
    Item { rows: 0, targets: targets.to_vec(), loss_from, free, clips: clips.to_vec(), blank: blank.to_vec() }
}

#[allow(clippy::single_range_in_vec_init)]
pub fn items() -> (Vec<usize>, Vec<Item>) {
    let lens = vec![40, 25, 33, 9, 50];
    let items = vec![
        item(&[1, 3, 3, 2, 5, 1], 0, false, &[(0..20, 3), (20..40, 3)], &[38..45]),
        item(&[2, 4], 2, true, &[(3..20, 2)], &[]),
        item(&[1; 10], 0, false, &[(0..12, 10)], &[0..3]),
        item(&[], 1, false, &[], &[4..6]),
        item(&[6, 5, 4], 10, true, &[(5..50, 3)], &[1..4, 2..8]),
    ];
    (lens, items)
}

pub fn ctc(e: &dyn Exec) -> Result<Vec<Report>> {
    let (lens, items) = items();
    let segs = packed(&lens);
    let (rows, c) = (lens.iter().sum::<usize>(), 7);
    let mut lp = randn(rows * c, 2.0, 81);
    for r in lp.chunks_mut(c) {
        let m = r.iter().cloned().fold(f32::MIN, f32::max);
        let z: f32 = r.iter().map(|v| (v - m).exp()).sum();
        r.iter_mut().for_each(|v| *v = *v - m - z.ln());
    }
    let mut want = vec![0f32; lp.len()];
    let host = ctc_loss(&Cx::serial(), &lp, c, &segs, &items, 0.7, Some(&mut want));
    let dv = Dev::new(e, Path::Simt);
    let (tl, td) = (dv.up(&lp)?, dv.up(&vec![1.0; lp.len()])?);
    let run = dv.o.ctc_dev(tl, c, &segs, &items, 0.7, td)?;
    let got = dv.o.ctc_read(&run)?;
    let rel = (got.loss - host.loss).abs() / host.loss.abs().max(1e-300);
    let counts = got.aligned == host.aligned && got.heard == host.heard && host.aligned == 4;
    Ok(vec![
        compare("ctc dlp", &dev::read(e, td)?, &want, Tol::Rel(1e-7)),
        Report { name: format!("ctc loss {} vs {}", got.loss, host.loss), ok: rel <= 1e-9, err: rel, tol: Tol::Rel(1e-9) },
        Report { name: format!("ctc aligned {} heard {:?} (host {} {:?})", got.aligned, got.heard, host.aligned, host.heard), ok: counts, err: 0.0, tol: Tol::Exact },
    ])
}
