//! JIT-loaded PTX modules and their functions (with the registers, local and shared bytes the
//! driver's ptxas gave each kernel).

use super::api::Driver;
use super::sys::{Handle, attr, jit};
use crate::error::{Error, Result};
use std::ffi::{CString, c_void};
use std::sync::Arc;

pub struct Module {
    drv: Arc<Driver>,
    pub raw: Handle,
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { (self.drv.api.module_unload)(self.raw) };
    }
}

pub struct Func {
    pub raw: Handle,
    pub regs: i32,
    pub local_bytes: i32,
    pub smem_bytes: i32,
}

impl Module {
    /// JIT-compiles `ptx` at optimisation level 4; the result also carries the JIT's info log.
    pub fn load(drv: &Arc<Driver>, ptx: &str) -> Result<(Module, String)> {
        let text = CString::new(ptx).map_err(|_| Error::Invalid("PTX contains NUL".into()))?;
        let (mut info, mut errs) = (vec![0u8; 1 << 16], vec![0u8; 1 << 16]);
        let mut opts = [jit::INFO_LOG, jit::INFO_LOG_SIZE, jit::ERROR_LOG, jit::ERROR_LOG_SIZE, jit::OPT_LEVEL, jit::LOG_VERBOSE];
        let mut vals: [*mut c_void; 6] = [
            info.as_mut_ptr().cast(),
            std::ptr::without_provenance_mut(info.len()),
            errs.as_mut_ptr().cast(),
            std::ptr::without_provenance_mut(errs.len()),
            std::ptr::without_provenance_mut(4),
            std::ptr::without_provenance_mut(1),
        ];
        let mut raw = std::ptr::null_mut();
        let r = unsafe { (drv.api.module_load)(&mut raw, text.as_ptr().cast(), 6, opts.as_mut_ptr(), vals.as_mut_ptr()) };
        let log = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned();
        if r != 0 {
            return Err(Error::Jit { code: r, log: log(&errs) });
        }
        Ok((Module { drv: drv.clone(), raw }, log(&info)))
    }

    pub fn func(&self, name: &str) -> Result<Func> {
        let a = &self.drv.api;
        let c = CString::new(name).unwrap();
        let mut raw = std::ptr::null_mut();
        a.check("cuModuleGetFunction", unsafe { (a.module_func)(&mut raw, self.raw, c.as_ptr()) })?;
        let at = |k| {
            let mut v = 0;
            a.check("cuFuncGetAttribute", unsafe { (a.func_attr)(&mut v, k, raw) }).map(|_| v)
        };
        Ok(Func { raw, regs: at(attr::FUNC_NUM_REGS)?, local_bytes: at(attr::FUNC_LOCAL_BYTES)?, smem_bytes: at(attr::FUNC_SHARED_BYTES)? })
    }
}
