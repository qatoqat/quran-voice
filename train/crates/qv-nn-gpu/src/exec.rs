//! Where kernels run: `Gpu` (the CUDA driver, one compute stream) or `sim::Sim` (the PTX
//! interpreter). Host code is written once against `Exec`, so the Kaggle check runs locally too.

use crate::cuda::api::{DevBuf, Driver, Event, Stream};
use crate::cuda::module::{Func, Module};
use crate::error::{Error, Result};
use crate::kern::{self, Arch};
use crate::ptx::args::{Arg, check_args};
use crate::ptx::build::Kernel;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

pub trait Exec {
    fn arch(&self) -> Arch;
    fn alloc(&self, bytes: usize) -> Result<u64>;
    fn free(&self, ptr: u64);
    fn write(&self, ptr: u64, data: &[u8]) -> Result<()>;
    fn read(&self, ptr: u64, out: &mut [u8]) -> Result<()>;
    /// Queues kernel `name` with its own block size.
    fn launch(&self, name: &str, grid: [u32; 3], args: &[Arg]) -> Result<()>;
    fn sync(&self) -> Result<()>;
    /// Seconds per call of `f`: one warm-up call, then the mean of `reps`.
    fn time(&self, reps: usize, f: &mut dyn FnMut() -> Result<()>) -> Result<f64>;
    /// Starts (or stops) timing every launch with a pair of events.
    fn profile(&self, _on: bool) -> Result<()> {
        Ok(())
    }
    /// (kernel, launches, milliseconds) since `profile(true)`, sorted by time.
    fn profile_report(&self) -> Result<Vec<(String, usize, f64)>> {
        Ok(vec![])
    }
}

/// A device buffer freed on drop.
pub struct Buf<'e> {
    e: &'e dyn Exec,
    pub ptr: u64,
    pub bytes: usize,
}

impl<'e> Buf<'e> {
    pub fn new(e: &'e dyn Exec, bytes: usize) -> Result<Buf<'e>> {
        Ok(Buf { e, ptr: e.alloc(bytes)?, bytes })
    }

    pub fn from_f32(e: &'e dyn Exec, v: &[f32]) -> Result<Buf<'e>> {
        let b = Buf::new(e, v.len() * 4)?;
        b.write_f32(v)?;
        Ok(b)
    }

    pub fn write_f32(&self, v: &[f32]) -> Result<()> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.e.write(self.ptr, &bytes)
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; self.bytes];
        self.e.read(self.ptr, &mut b)?;
        Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    pub fn arg(&self) -> Arg {
        Arg::U64(self.ptr)
    }
}

impl Drop for Buf<'_> {
    fn drop(&mut self) {
        self.e.free(self.ptr);
    }
}

pub struct Gpu {
    pub drv: Arc<Driver>,
    pub stream: Stream,
    pub arch: Arch,
    pub jit_log: String,
    pub funcs: HashMap<String, (Func, Kernel)>,
    bufs: RefCell<HashMap<u64, DevBuf>>,
    prof: RefCell<Option<Vec<(String, Event, Event)>>>,
    _module: Module,
}

impl Gpu {
    /// Opens device `ordinal` and JIT-compiles every kernel of its architecture.
    pub fn open(ordinal: usize) -> Result<Gpu> {
        let drv = Driver::open(ordinal)?;
        let (major, minor) = drv.info.cc;
        let arch = Arch::from_cc(major, minor).ok_or_else(|| Error::Invalid(format!("compute capability {major}.{minor} < 6.0")))?;
        let kernels = kern::all(arch);
        let (module, jit_log) = Module::load(&drv, &kern::module(arch, &kernels))?;
        let mut funcs = HashMap::new();
        for k in kernels {
            funcs.insert(k.name.clone(), (module.func(&k.name)?, k));
        }
        let stream = Stream::new(&drv)?;
        Ok(Gpu { drv, stream, arch, jit_log, funcs, bufs: RefCell::default(), prof: RefCell::default(), _module: module })
    }
}

impl Exec for Gpu {
    fn arch(&self) -> Arch {
        self.arch
    }

    fn alloc(&self, bytes: usize) -> Result<u64> {
        let b = DevBuf::new(&self.drv, bytes)?;
        let p = b.ptr;
        self.bufs.borrow_mut().insert(p, b);
        Ok(p)
    }

    fn free(&self, ptr: u64) {
        let _ = self.stream.sync();
        self.bufs.borrow_mut().remove(&ptr);
    }

    fn write(&self, ptr: u64, data: &[u8]) -> Result<()> {
        self.stream.upload(ptr, data)
    }

    fn read(&self, ptr: u64, out: &mut [u8]) -> Result<()> {
        self.stream.download(out, ptr)
    }

    fn launch(&self, name: &str, grid: [u32; 3], args: &[Arg]) -> Result<()> {
        let (f, k) = self.funcs.get(name).ok_or_else(|| Error::Invalid(format!("no kernel {name} for {:?}", self.arch)))?;
        check_args(name, &k.params, args)?;
        let mut prof = self.prof.borrow_mut();
        let Some(events) = prof.as_mut() else { return self.stream.launch(f, grid, k.block, 0, args) };
        let (a, b) = (Event::new(&self.drv)?, Event::new(&self.drv)?);
        a.record(&self.stream)?;
        self.stream.launch(f, grid, k.block, 0, args)?;
        b.record(&self.stream)?;
        events.push((name.to_string(), a, b));
        Ok(())
    }

    fn profile(&self, on: bool) -> Result<()> {
        self.stream.sync()?;
        *self.prof.borrow_mut() = on.then(Vec::new);
        Ok(())
    }

    fn profile_report(&self) -> Result<Vec<(String, usize, f64)>> {
        self.stream.sync()?;
        let mut by: HashMap<String, (usize, f64)> = HashMap::new();
        for (name, a, b) in self.prof.borrow().iter().flatten() {
            let e = by.entry(name.clone()).or_default();
            *e = (e.0 + 1, e.1 + b.since(a)? as f64);
        }
        let mut v: Vec<(String, usize, f64)> = by.into_iter().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|x, y| y.2.total_cmp(&x.2));
        Ok(v)
    }

    fn sync(&self) -> Result<()> {
        self.stream.sync()
    }

    fn time(&self, reps: usize, f: &mut dyn FnMut() -> Result<()>) -> Result<f64> {
        f()?;
        let (a, b) = (Event::new(&self.drv)?, Event::new(&self.drv)?);
        a.record(&self.stream)?;
        for _ in 0..reps {
            f()?;
        }
        b.record(&self.stream)?;
        Ok(b.since(&a)? as f64 / 1e3 / reps as f64)
    }
}
