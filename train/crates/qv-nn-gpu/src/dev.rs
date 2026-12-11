//! Device spans and the named buffers a model keeps across steps: a buffer grows when a step needs
//! more and is otherwise reused, so steady-state steps allocate nothing.

use crate::error::{Result, invalid};
use crate::exec::{Buf, Exec};
use crate::gemm::DMat;
use crate::ptx::args::Arg;
use qv_nn::Op;
use std::cell::RefCell;
use std::collections::HashMap;

/// `len` f32 (or u32) elements at `ptr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T {
    pub ptr: u64,
    pub len: usize,
}

impl T {
    pub fn at(self, off: usize, len: usize) -> T {
        assert!(off + len <= self.len, "span {off}+{len} past {}", self.len);
        T { ptr: self.ptr + 4 * off as u64, len }
    }

    pub fn range(self, r: &std::ops::Range<usize>) -> T {
        self.at(r.start, r.len())
    }

    pub fn arg(self) -> Arg {
        Arg::U64(self.ptr)
    }

    pub fn n(self, ld: usize) -> DMat {
        DMat { ptr: self.ptr, bytes: self.len * 4, ld, op: Op::N }
    }

    pub fn t(self, ld: usize) -> DMat {
        DMat { ptr: self.ptr, bytes: self.len * 4, ld, op: Op::T }
    }
}

/// Named device buffers, grown on demand. A span stays valid until its name is asked for with a
/// larger size.
pub struct Store<'e> {
    e: &'e dyn Exec,
    bufs: RefCell<HashMap<String, Buf<'e>>>,
    lens: RefCell<HashMap<String, usize>>,
}

impl<'e> Store<'e> {
    pub fn new(e: &'e dyn Exec) -> Store<'e> {
        Store { e, bufs: RefCell::default(), lens: RefCell::default() }
    }

    pub fn exec(&self) -> &'e dyn Exec {
        self.e
    }

    /// `n` elements under `name`, contents unspecified.
    pub fn get(&self, name: &str, n: usize) -> Result<T> {
        let mut bufs = self.bufs.borrow_mut();
        let have = bufs.get(name).map_or(0, |b| b.bytes);
        if have < n * 4 {
            bufs.remove(name);
            let cap = (n * 4).max(4).next_multiple_of(256);
            bufs.insert(name.to_string(), Buf::new(self.e, cap)?);
        }
        self.lens.borrow_mut().insert(name.to_string(), n);
        Ok(T { ptr: bufs[name].ptr, len: n })
    }

    /// Every buffer as last asked for: (name, span), sorted by name.
    pub fn spans(&self) -> Vec<(String, T)> {
        let bufs = self.bufs.borrow();
        let mut v: Vec<(String, T)> = self.lens.borrow().iter().map(|(k, &n)| (k.clone(), T { ptr: bufs[k].ptr, len: n })).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// `v` uploaded under `name`.
    pub fn put(&self, name: &str, v: &[f32]) -> Result<T> {
        let t = self.get(name, v.len())?;
        write(self.e, t, v)?;
        Ok(t)
    }

    pub fn put_u32(&self, name: &str, v: &[u32]) -> Result<T> {
        let t = self.get(name, v.len())?;
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.e.write(t.ptr, &bytes)?;
        Ok(t)
    }

    /// Bytes held on the device.
    pub fn bytes(&self) -> usize {
        self.bufs.borrow().values().map(|b| b.bytes).sum()
    }
}

pub fn write(e: &dyn Exec, t: T, v: &[f32]) -> Result<()> {
    if v.len() > t.len {
        return invalid(format!("writing {} values into a span of {}", v.len(), t.len));
    }
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    e.write(t.ptr, &bytes)
}

pub fn read(e: &dyn Exec, t: T) -> Result<Vec<f32>> {
    let mut b = vec![0u8; t.len * 4];
    e.read(t.ptr, &mut b)?;
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

pub fn read_f64(e: &dyn Exec, ptr: u64, n: usize) -> Result<Vec<f64>> {
    let mut b = vec![0u8; n * 8];
    e.read(ptr, &mut b)?;
    Ok(b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect())
}
