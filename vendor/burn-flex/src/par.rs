//! quran-voice: element loops on all cores above 64K elements (upstream runs these generic loops on
//! the calling thread, which made it the bottleneck of CPU training).

const MIN: usize = 64 * 1024;
#[cfg(feature = "rayon")]
const CHUNK: usize = 16 * 1024;

pub(crate) fn map_inplace<E: Copy + Send + Sync, Op: Fn(E) -> E + Sync>(s: &mut [E], op: Op) {
    #[cfg(feature = "rayon")]
    if s.len() >= MIN {
        use rayon::prelude::*;
        s.par_chunks_mut(CHUNK).for_each(|c| c.iter_mut().for_each(|x| *x = op(*x)));
        return;
    }
    let _ = MIN;
    s.iter_mut().for_each(|x| *x = op(*x));
}

pub(crate) fn zip_inplace<E: Copy + Send + Sync, Op: Fn(E, E) -> E + Sync>(a: &mut [E], b: &[E], op: Op) {
    #[cfg(feature = "rayon")]
    if a.len() >= MIN {
        use rayon::prelude::*;
        a.par_chunks_mut(CHUNK).zip(b.par_chunks(CHUNK)).for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(l, &r)| *l = op(*l, r)));
        return;
    }
    a.iter_mut().zip(b).for_each(|(l, &r)| *l = op(*l, r));
}
