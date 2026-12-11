//! The matrix's per-item helpers: a replay's fingerprint and equality, the two fronts' level difference, and where a
//! posterior-dir arm's files are.
use crate::latency_arms::PostArm;
use crate::latency_items::{Item, Kind};
use crate::latency_replay::Trace;
use qv_audio::fbank::N_MELS;

pub(crate) fn lv(l: &(Vec<f32>, Vec<f32>)) -> (&[f32], &[f32]) {
    (&l.0, &l.1)
}

/// FNV-1a over every frame's place shown and every message.
pub(crate) fn print(t: &Trace) -> u64 {
    let shown = t.shown.iter().flat_map(|p| p.map_or([u32::MAX; 4], |p| [p.word, p.state as u32, u32::from(p.letter), p.confidence.to_bits()]));
    let msgs = t.msgs.iter().flat_map(|(at, p)| [*at as u32, p.word, p.state as u32]);
    shown.chain(msgs).flat_map(u32::to_le_bytes).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

pub(crate) fn same(a: &Trace, b: &Trace) -> bool {
    a.shown == b.shown && a.release == b.release && a.msgs.len() == b.msgs.len() && a.msgs.iter().zip(&b.msgs).all(|(x, y)| x == y)
}

/// Rows of the two fronts whose level shift differs, of all, and the largest difference.
pub(crate) fn level_diff(a: &[f32], b: &[f32]) -> (usize, usize, f32) {
    let rows = a.len().min(b.len()) / N_MELS;
    (0..rows).fold((0, rows, 0f32), |(d, n, m), r| {
        let x = a[r * N_MELS..(r + 1) * N_MELS].iter().zip(&b[r * N_MELS..]).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        (d + usize::from(x > 1e-4), n, m.max(x))
    })
}

/// Where `qv nn-post --sets onset,long,amateur,jumps,amateur2,jumps2` put an item's posteriors (a dev-onset item's are its dev-long
/// item's).
pub(crate) fn post_path(p: &PostArm, it: &Item) -> std::path::PathBuf {
    post_in(&p.dir, it)
}

pub(crate) fn post_in(dir: &std::path::Path, it: &Item) -> std::path::PathBuf {
    let file = format!("{}.logp", it.name.replace('/', "_"));
    match it.kind {
        Kind::Onset if it.name.contains('/') => dir.join("long").join(file),
        Kind::Onset => dir.join(file),
        Kind::Long => dir.join("long").join(file),
        Kind::Amateur => dir.join("amateur").join(file),
        Kind::Jump => dir.join("jumps").join(file),
        Kind::Amateur2 => dir.join("amateur2").join(file),
        Kind::Jump2 => dir.join("jumps2").join(file),
    }
}

/// Every posterior-dir arm has every item's file (a gated arm's fast rows too), checked before hours of replay.
pub(crate) fn posts_present(posts: &[PostArm], items: &[Item]) -> anyhow::Result<()> {
    let dirs = posts.iter().flat_map(|p| std::iter::once(&p.dir).chain(p.gate.as_ref().map(|g| &g.fast_dir)));
    let missing: Vec<std::path::PathBuf> = dirs.flat_map(|d| items.iter().map(|it| post_in(d, it))).filter(|f| !f.exists()).collect();
    let first = missing.first().map_or(String::new(), |f| f.display().to_string());
    anyhow::ensure!(missing.is_empty(), "{} posterior files missing, e.g. {first} (`qv nn-post --sets ...` into each --post-arm dir)", missing.len());
    Ok(())
}
