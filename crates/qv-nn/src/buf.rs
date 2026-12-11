//! 64-byte-aligned f32 storage and a bump arena that hands out disjoint scratch slices.

use std::cell::Cell;
use std::ops::{Deref, DerefMut};

pub const LINE: usize = 16;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; LINE]);

/// A growable f32 buffer whose data starts on a cache line.
#[derive(Clone, Default)]
pub struct AVec {
    lines: Vec<Line>,
    len: usize,
}

impl AVec {
    pub fn zeros(len: usize) -> AVec {
        AVec { lines: vec![Line([0.0; LINE]); len.div_ceil(LINE)], len }
    }

    pub fn from_slice(v: &[f32]) -> AVec {
        let mut a = AVec::zeros(v.len());
        a.copy_from_slice(v);
        a
    }

    /// Sets the length, zeroing any new values; existing values are kept.
    pub fn resize(&mut self, len: usize) {
        if len > self.len {
            let old = self.len;
            self.lines.resize(len.div_ceil(LINE), Line([0.0; LINE]));
            self.len = len;
            self[old..].fill(0.0);
        } else {
            self.len = len;
        }
    }

    /// Grows to at least `len` without clearing; for scratch whose every read value is written first.
    pub fn reserve_len(&mut self, len: usize) -> &mut [f32] {
        if len > self.len {
            self.resize(len);
        }
        &mut self[..len]
    }
}

impl Deref for AVec {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: Line is 16 f32 with no padding and `len` ≤ 16·lines.len().
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl DerefMut for AVec {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in deref, and the borrow is unique.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

impl std::fmt::Debug for AVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AVec(len {})", self.len)
    }
}

/// A fixed-capacity bump allocator. Every slice starts on a cache line; `reset` (which needs every
/// slice returned) makes the whole capacity available again. Steady-state steps allocate nothing.
pub struct Arena {
    store: AVec,
    base: *mut f32,
    top: Cell<usize>,
    peak: Cell<usize>,
}

// SAFETY: the arena owns its storage; `base` only points into it.
unsafe impl Send for Arena {}

impl Arena {
    pub fn new(capacity: usize) -> Arena {
        let mut store = AVec::zeros(capacity.next_multiple_of(LINE));
        let base = store.as_mut_ptr();
        Arena { store, base, top: Cell::new(0), peak: Cell::new(0) }
    }

    pub fn capacity(&self) -> usize {
        self.store.len()
    }

    /// Floats handed out since the last reset, counting alignment padding.
    pub fn used(&self) -> usize {
        self.top.get()
    }

    /// Most floats ever in use at once: what a plan should size the arena to.
    pub fn peak(&self) -> usize {
        self.peak.get()
    }

    /// `len` floats holding whatever a previous step left there.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc(&self, len: usize) -> &mut [f32] {
        let start = self.top.get();
        let end = start + len.next_multiple_of(LINE);
        assert!(end <= self.capacity(), "arena of {} floats cannot fit {len} more after {start}", self.capacity());
        self.top.set(end);
        self.peak.set(self.peak.get().max(end));
        // SAFETY: [start, start+len) is inside the storage and no earlier slice since the last
        // reset overlaps it; `reset` takes &mut self, so no slice outlives it.
        unsafe { std::slice::from_raw_parts_mut(self.base.add(start), len) }
    }

    #[allow(clippy::mut_from_ref)]
    pub fn alloc_zeroed(&self, len: usize) -> &mut [f32] {
        let s = self.alloc(len);
        s.fill(0.0);
        s
    }

    pub fn reset(&mut self) {
        self.top.set(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avec_aligned_and_resizes() {
        let mut v = AVec::zeros(5);
        assert_eq!(v.as_ptr() as usize % 64, 0);
        v[4] = 3.0;
        v.resize(40);
        assert_eq!((v.len(), v[4], v[39]), (40, 3.0, 0.0));
        v.resize(2);
        v.resize(6);
        assert_eq!(v[4], 0.0);
    }

    #[test]
    fn arena_slices_are_disjoint_and_aligned() {
        let mut a = Arena::new(100);
        let x = a.alloc_zeroed(3);
        let y = a.alloc(17);
        x[2] = 1.0;
        y.fill(2.0);
        assert_eq!(x, &[0.0, 0.0, 1.0]);
        assert_eq!(y.as_ptr() as usize % 64, 0);
        assert_eq!((a.used(), a.peak()), (48, 48));
        a.reset();
        assert_eq!(a.used(), 0);
        a.alloc(10);
        assert_eq!(a.peak(), 48);
    }

    #[test]
    #[should_panic(expected = "cannot fit")]
    fn arena_overflow_panics() {
        let a = Arena::new(32);
        a.alloc(20);
        a.alloc(20);
    }
}
