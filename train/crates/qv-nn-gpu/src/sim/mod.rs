//! A PTX interpreter for the subset our kernels use, so kernels are executed and checked without
//! a GPU: global and shared accesses are bounds- and alignment-checked, shared memory starts as
//! NaN bytes, barriers and warp collectives must be reached by every thread together, and
//! ldmatrix/mma follow PTX's fragment layouts. It models semantics, not timing.

pub mod alu;
pub mod half;
pub mod ins;
pub mod mem;
pub mod parse;
pub mod run;
pub mod warp;

use crate::error::{Error, Result};
use crate::exec::Exec;
use crate::kern::{self, Arch};
use crate::ptx::args::{Arg, check_args};
use crate::ptx::build::Kernel;
use mem::{Mem, put};
use parse::Code;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

pub struct Sim {
    arch: Arch,
    code: HashMap<String, Code>,
    kernels: HashMap<String, Kernel>,
    mem: RefCell<Mem>,
    pub steps: Cell<u64>,
    /// Launches and interpreted instructions per kernel while `profile(true)` is on.
    census: RefCell<Option<HashMap<String, (usize, u64)>>>,
}

impl Sim {
    /// Builds and parses `arch`'s whole module, exactly the text the driver would JIT.
    pub fn new(arch: Arch) -> Result<Sim> {
        Sim::with(arch, kern::all(arch))
    }

    pub fn with(arch: Arch, kernels: Vec<Kernel>) -> Result<Sim> {
        let code = parse::module(&kern::module(arch, &kernels))?;
        let kernels = kernels.into_iter().map(|k| (k.name.clone(), k)).collect();
        Ok(Sim { arch, code, kernels, mem: RefCell::default(), steps: Cell::new(0), census: RefCell::default() })
    }
}

impl Exec for Sim {
    fn arch(&self) -> Arch {
        self.arch
    }

    fn alloc(&self, bytes: usize) -> Result<u64> {
        Ok(self.mem.borrow_mut().alloc(bytes))
    }

    fn free(&self, ptr: u64) {
        self.mem.borrow_mut().free(ptr);
    }

    fn write(&self, ptr: u64, data: &[u8]) -> Result<()> {
        self.mem.borrow_mut().write(ptr, data)
    }

    fn read(&self, ptr: u64, out: &mut [u8]) -> Result<()> {
        self.mem.borrow_mut().read(ptr, out)
    }

    fn launch(&self, name: &str, grid: [u32; 3], args: &[Arg]) -> Result<()> {
        let k = self.kernels.get(name).ok_or_else(|| Error::Invalid(format!("no kernel {name} for {:?}", self.arch)))?;
        check_args(name, &k.params, args)?;
        let code = &self.code[name];
        if code.maxntid != k.block {
            return Err(Error::Sim(format!("{name}: .maxntid {} but block {}", code.maxntid, k.block)));
        }
        let mut params = vec![0u8; code.param_bytes];
        for (&(ty, off), a) in code.params.iter().zip(args) {
            put(&mut params[off..off + ty.bytes()], a.slot());
        }
        let before = self.steps.get();
        let mut mem = self.mem.borrow_mut();
        let mut cx = run::Cx { code, params: &params, ctaid: [0; 3], nctaid: grid, ntid: k.block, shared: vec![], mem: &mut mem, steps: 0 };
        for z in 0..grid[2] {
            for y in 0..grid[1] {
                for x in 0..grid[0] {
                    cx.ctaid = [x, y, z];
                    cx.shared = vec![0xFF; code.shared];
                    run::cta(&mut cx).map_err(|e| Error::Sim(format!("{name}: {e}")))?;
                    self.steps.set(self.steps.get() + cx.steps);
                    cx.steps = 0;
                }
            }
        }
        if let Some(c) = self.census.borrow_mut().as_mut() {
            let e = c.entry(name.to_string()).or_default();
            *e = (e.0 + 1, e.1 + self.steps.get() - before);
        }
        Ok(())
    }

    fn profile(&self, on: bool) -> Result<()> {
        *self.census.borrow_mut() = on.then(HashMap::new);
        Ok(())
    }

    /// (kernel, launches, millions of interpreted instructions): a count, not a time.
    fn profile_report(&self) -> Result<Vec<(String, usize, f64)>> {
        let mut v: Vec<_> = self.census.borrow().iter().flatten().map(|(k, &(n, s))| (k.clone(), n, s as f64 / 1e6)).collect();
        v.sort_by(|x, y| y.2.total_cmp(&x.2));
        Ok(v)
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }

    fn time(&self, reps: usize, f: &mut dyn FnMut() -> Result<()>) -> Result<f64> {
        f()?;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            f()?;
        }
        Ok(t.elapsed().as_secs_f64() / reps as f64)
    }
}
