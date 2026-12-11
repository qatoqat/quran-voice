//! An order-keeping parallel map on std threads (rayon's `par_iter().map().collect()` for prep).
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Threads: QV_THREADS, else RAYON_NUM_THREADS (as the Kaggle scripts set it), else every CPU.
pub fn threads() -> usize {
    ["QV_THREADS", "RAYON_NUM_THREADS"].iter().find_map(|k| std::env::var(k).ok()?.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())).max(1)
}

pub fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads().min(items.len()) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(x) = items.get(i) else { return };
                    *out[i].lock().unwrap() = Some(f(x));
                }
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn keeps_order() {
        let v: Vec<u64> = (0..1000).collect();
        assert_eq!(super::par_map(&v, |x| x * x), v.iter().map(|x| x * x).collect::<Vec<_>>());
        assert!(super::par_map(&[] as &[u8], |x| *x).is_empty());
    }
}
