//! A persistent std-thread pool. `run(n, f)` calls `f(0..n)` across the workers and the caller and
//! returns only when every call has finished, so `f` may borrow the caller's stack (scoped use of
//! long-lived threads). Workers spin briefly between jobs, then sleep on a condvar.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A raw pointer tasks write disjoint parts of while the job's owner holds the unique borrow.
#[derive(Clone, Copy)]
pub(crate) struct SyncPtr(pub(crate) *mut f32);
// SAFETY: only used for disjoint writes inside one `run`, as above.
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

impl SyncPtr {
    /// The pointer `i` values in; a method, so closures capture the Sync wrapper, not the field.
    pub(crate) fn at(self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

const SPIN: Duration = Duration::from_micros(200);

struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync),
    n: usize,
}

struct Inner {
    /// Odd while a job is open; each job moves it by two (open, then closed).
    state: AtomicU64,
    job: AtomicPtr<Job<'static>>,
    next: AtomicUsize,
    done: AtomicUsize,
    /// Workers that may be touching the open job; the caller waits for zero after closing it.
    active: AtomicUsize,
    sleepers: AtomicUsize,
    busy: AtomicBool,
    quit: AtomicBool,
    panicked: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

pub struct Pool {
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    /// A pool of `threads` threads in all: the caller plus `threads - 1` workers.
    pub fn new(threads: usize) -> Pool {
        let inner = Arc::new(Inner {
            state: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        });
        let workers = (1..threads.max(1))
            .map(|i| {
                let inner = inner.clone();
                std::thread::Builder::new().name(format!("qv-nn-{i}")).spawn(move || worker(&inner)).expect("spawn pool worker")
            })
            .collect();
        Pool { inner, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `f(i)` for every i in 0..n, in any order and on any thread, and waits for all of them.
    /// A nested or concurrent call runs inline on its own thread. A panic in any call is re-raised
    /// here after the job has fully stopped.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let inner = &*self.inner;
        if n <= 1 || self.workers.is_empty() || inner.busy.swap(true, SeqCst) {
            (0..n).for_each(f);
            return;
        }
        let job = Job { f, n };
        inner.next.store(0, SeqCst);
        inner.done.store(0, SeqCst);
        inner.job.store((&job as *const Job<'_>).cast::<Job<'static>>().cast_mut(), SeqCst);
        let open = inner.state.load(SeqCst) + 1;
        inner.state.store(open, SeqCst);
        if inner.sleepers.load(SeqCst) > 0 {
            let _g = inner.lock.lock().unwrap_or_else(|e| e.into_inner());
            inner.cv.notify_all();
        }
        work(inner, &job);
        while inner.done.load(SeqCst) < n {
            std::hint::spin_loop();
        }
        inner.state.store(open + 1, SeqCst);
        while inner.active.load(SeqCst) != 0 {
            std::hint::spin_loop();
        }
        inner.job.store(std::ptr::null_mut(), SeqCst);
        inner.busy.store(false, SeqCst);
        if inner.panicked.swap(false, SeqCst) {
            panic!("a pool task panicked");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.quit.store(true, SeqCst);
        {
            let _g = self.inner.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.inner.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn work(inner: &Inner, job: &Job<'_>) {
    loop {
        let i = inner.next.fetch_add(1, SeqCst);
        if i >= job.n {
            return;
        }
        if catch_unwind(AssertUnwindSafe(|| (job.f)(i))).is_err() {
            inner.panicked.store(true, SeqCst);
        }
        inner.done.fetch_add(1, SeqCst);
    }
}

fn worker(inner: &Inner) {
    let mut seen = 0u64;
    let fresh = |seen: u64| {
        let s = inner.state.load(SeqCst);
        (s % 2 == 1 && s != seen).then_some(s)
    };
    loop {
        let t0 = Instant::now();
        let mut spins = 0u32;
        let s = loop {
            if inner.quit.load(SeqCst) {
                return;
            }
            if let Some(s) = fresh(seen) {
                break Some(s);
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(64) && t0.elapsed() > SPIN {
                break None;
            }
            std::hint::spin_loop();
        };
        let s = match s {
            Some(s) => s,
            None => {
                let mut g = inner.lock.lock().unwrap_or_else(|e| e.into_inner());
                inner.sleepers.fetch_add(1, SeqCst);
                let s = loop {
                    if inner.quit.load(SeqCst) {
                        inner.sleepers.fetch_sub(1, SeqCst);
                        return;
                    }
                    if let Some(s) = fresh(seen) {
                        break s;
                    }
                    g = inner.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                };
                inner.sleepers.fetch_sub(1, SeqCst);
                s
            }
        };
        seen = s;
        inner.active.fetch_add(1, SeqCst);
        // Dekker with the caller's close-then-wait: either it sees this worker active, or this
        // load sees the job closed. Only an open job's pointer is followed.
        if inner.state.load(SeqCst) == s {
            // SAFETY: the job is open and this worker is counted active, so the caller is still
            // inside `run` and `job` points at its live stack value.
            work(inner, unsafe { &*inner.job.load(SeqCst) });
        }
        inner.active.fetch_sub(1, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_runs_once() {
        let pool = Pool::new(4);
        for n in [0, 1, 2, 7, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, SeqCst);
            });
            assert!(hits.iter().all(|h| h.load(SeqCst) == 1));
        }
    }

    #[test]
    fn many_short_jobs_and_sleeping_workers() {
        let pool = Pool::new(6);
        let sum = AtomicUsize::new(0);
        for round in 0..2000 {
            pool.run(13, &|i| {
                sum.fetch_add(i, SeqCst);
            });
            if round == 1000 {
                std::thread::sleep(SPIN * 3);
            }
        }
        assert_eq!(sum.load(SeqCst), 2000 * 78);
    }

    #[test]
    fn nested_runs_inline_and_panics_propagate() {
        let pool = Pool::new(3);
        let count = AtomicUsize::new(0);
        pool.run(4, &|_| {
            pool.run(5, &|_| {
                count.fetch_add(1, SeqCst);
            })
        });
        assert_eq!(count.load(SeqCst), 20);
        let r = catch_unwind(AssertUnwindSafe(|| pool.run(8, &|i| assert!(i != 5))));
        assert!(r.is_err());
        pool.run(3, &|_| {
            count.fetch_add(1, SeqCst);
        });
        assert_eq!(count.load(SeqCst), 23);
    }
}
