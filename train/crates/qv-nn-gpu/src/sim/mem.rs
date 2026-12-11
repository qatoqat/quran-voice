//! Simulated device memory: separate allocations at 256-byte-aligned addresses from 2^32, with
//! every access bounds- and alignment-checked against one allocation.

use crate::error::{Error, Result};
use std::collections::BTreeMap;

#[derive(Default)]
pub struct Mem {
    allocs: BTreeMap<u64, Vec<u8>>,
    next: u64,
}

impl Mem {
    pub fn alloc(&mut self, bytes: usize) -> u64 {
        if self.next == 0 {
            self.next = 1 << 32;
        }
        let at = self.next;
        self.next += (bytes as u64).max(1).next_multiple_of(256) + 256;
        self.allocs.insert(at, vec![0xFF; bytes]);
        at
    }

    pub fn free(&mut self, ptr: u64) {
        self.allocs.remove(&ptr);
    }

    fn find(&mut self, addr: u64, n: usize) -> Result<&mut [u8]> {
        let bad = || Error::Sim(format!("global access of {n} bytes at {addr:#x} is outside every allocation"));
        let (&start, buf) = self.allocs.range_mut(..=addr).next_back().ok_or_else(bad)?;
        let off = (addr - start) as usize;
        if off + n > buf.len() {
            return Err(bad());
        }
        Ok(&mut buf[off..off + n])
    }

    pub fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<()> {
        let n = out.len();
        out.copy_from_slice(self.find(addr, n)?);
        Ok(())
    }

    pub fn write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        self.find(addr, data.len())?.copy_from_slice(data);
        Ok(())
    }
}

/// Little-endian value of `n` ≤ 8 bytes.
pub fn get(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |v, &x| (v << 8) | x as u64)
}

pub fn put(b: &mut [u8], v: u64) {
    for (i, x) in b.iter_mut().enumerate() {
        *x = (v >> (8 * i)) as u8;
    }
}

pub fn aligned(addr: u64, n: usize) -> Result<()> {
    if addr.is_multiple_of(n as u64) { Ok(()) } else { Err(Error::Sim(format!("misaligned {n}-byte access at {addr:#x}"))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_and_alignment() {
        let mut m = Mem::default();
        let a = m.alloc(16);
        let b = m.alloc(8);
        m.write(a + 12, &[1, 2, 3, 4]).unwrap();
        let mut x = [0u8; 4];
        m.read(a + 12, &mut x).unwrap();
        assert_eq!(get(&x), 0x0403_0201);
        assert!(m.write(a + 13, &[0; 4]).is_err());
        assert!(m.read(b + 8, &mut x).is_err());
        assert!(m.read(a - 4, &mut x).is_err());
        assert!(aligned(a + 4, 8).is_err() && aligned(a + 16, 16).is_ok());
        m.free(a);
        assert!(m.read(a, &mut x).is_err());
    }
}
