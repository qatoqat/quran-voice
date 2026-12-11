//! libcuda.so.1 loaded at run time with glibc's dlopen (libc.so.6 already links it, so there is
//! no #[link]), and the driver entry points resolved by their explicit versioned names.

use crate::error::{Error, Result};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};

unsafe extern "C" {
    fn dlopen(file: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

pub type CuResult = c_int;
pub type Device = c_int;
pub type DPtr = u64;
pub type Handle = *mut c_void;

fn last_dl_error() -> String {
    // SAFETY: dlerror returns null or a NUL-terminated string owned by libc.
    let e = unsafe { dlerror() };
    if e.is_null() { "unknown dlopen error".into() } else { unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned() }
}

macro_rules! api {
    ($($field:ident = $sym:literal ($($arg:ty),*);)*) => {
        /// The driver entry points used, each `unsafe extern "C" fn(..) -> CUresult`.
        pub struct Api {
            $(pub $field: unsafe extern "C" fn($($arg),*) -> CuResult,)*
        }

        impl Api {
            pub fn load(lib: &str) -> Result<Api> {
                let name = CString::new(lib).unwrap();
                // SAFETY: dlopen with a valid C string; a null handle is turned into an error.
                let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
                if h.is_null() {
                    return Err(Error::NoDriver(last_dl_error()));
                }
                let sym = |s: &str| -> Result<*mut c_void> {
                    let c = CString::new(s).unwrap();
                    // SAFETY: h is a live handle from dlopen; the library is never closed.
                    let p = unsafe { dlsym(h, c.as_ptr()) };
                    if p.is_null() { Err(Error::Symbol(s.into())) } else { Ok(p) }
                };
                // SAFETY: each symbol is the driver function of this exact signature (cuda.h).
                Ok(Api { $($field: unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CuResult>(sym($sym)?) },)* })
            }
        }
    };
}

api! {
    init = "cuInit"(c_uint);
    driver_version = "cuDriverGetVersion"(*mut c_int);
    device_count = "cuDeviceGetCount"(*mut c_int);
    device_get = "cuDeviceGet"(*mut Device, c_int);
    device_name = "cuDeviceGetName"(*mut c_char, c_int, Device);
    device_attr = "cuDeviceGetAttribute"(*mut c_int, c_int, Device);
    device_mem = "cuDeviceTotalMem_v2"(*mut usize, Device);
    primary_retain = "cuDevicePrimaryCtxRetain"(*mut Handle, Device);
    primary_release = "cuDevicePrimaryCtxRelease_v2"(Device);
    ctx_set = "cuCtxSetCurrent"(Handle);
    ctx_sync = "cuCtxSynchronize"();
    mem_alloc = "cuMemAlloc_v2"(*mut DPtr, usize);
    mem_free = "cuMemFree_v2"(DPtr);
    mem_info = "cuMemGetInfo_v2"(*mut usize, *mut usize);
    host_alloc = "cuMemHostAlloc"(*mut *mut c_void, usize, c_uint);
    host_free = "cuMemFreeHost"(*mut c_void);
    htod = "cuMemcpyHtoDAsync_v2"(DPtr, *const c_void, usize, Handle);
    dtoh = "cuMemcpyDtoHAsync_v2"(*mut c_void, DPtr, usize, Handle);
    memset32 = "cuMemsetD32Async"(DPtr, c_uint, usize, Handle);
    stream_create = "cuStreamCreate"(*mut Handle, c_uint);
    stream_destroy = "cuStreamDestroy_v2"(Handle);
    stream_sync = "cuStreamSynchronize"(Handle);
    stream_wait = "cuStreamWaitEvent"(Handle, Handle, c_uint);
    event_create = "cuEventCreate"(*mut Handle, c_uint);
    event_destroy = "cuEventDestroy_v2"(Handle);
    event_record = "cuEventRecord"(Handle, Handle);
    event_sync = "cuEventSynchronize"(Handle);
    event_elapsed = "cuEventElapsedTime"(*mut f32, Handle, Handle);
    module_load = "cuModuleLoadDataEx"(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_unload = "cuModuleUnload"(Handle);
    module_func = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    func_attr = "cuFuncGetAttribute"(*mut c_int, c_int, Handle);
    launch = "cuLaunchKernel"(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void);
    err_name = "cuGetErrorName"(CuResult, *mut *const c_char);
    err_str = "cuGetErrorString"(CuResult, *mut *const c_char);
}

pub mod attr {
    pub const MAX_THREADS_PER_BLOCK: i32 = 1;
    pub const MAX_SHARED_PER_BLOCK: i32 = 8;
    pub const CLOCK_KHZ: i32 = 13;
    pub const SMS: i32 = 16;
    pub const MEM_CLOCK_KHZ: i32 = 36;
    pub const BUS_BITS: i32 = 37;
    pub const L2_BYTES: i32 = 38;
    pub const CC_MAJOR: i32 = 75;
    pub const CC_MINOR: i32 = 76;
    pub const FUNC_LOCAL_BYTES: i32 = 3;
    pub const FUNC_NUM_REGS: i32 = 4;
    pub const FUNC_SHARED_BYTES: i32 = 1;
}

pub mod jit {
    pub const INFO_LOG: i32 = 3;
    pub const INFO_LOG_SIZE: i32 = 4;
    pub const ERROR_LOG: i32 = 5;
    pub const ERROR_LOG_SIZE: i32 = 6;
    pub const OPT_LEVEL: i32 = 7;
    pub const LOG_VERBOSE: i32 = 12;
}

impl Api {
    /// `r` as a Result, with the driver's name and description of a failure.
    pub fn check(&self, call: &'static str, r: CuResult) -> Result<()> {
        if r == 0 {
            return Ok(());
        }
        let text = |f: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult| {
            let mut p: *const c_char = std::ptr::null();
            // SAFETY: the driver writes a pointer to a static string, or leaves null.
            if unsafe { f(r, &mut p) } == 0 && !p.is_null() { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() } else { "?".into() }
        };
        Err(Error::Cuda { call, code: r, name: text(self.err_name), msg: text(self.err_str) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_library_is_a_clean_error() {
        match Api::load("libqv-no-such-driver.so.1") {
            Err(Error::NoDriver(msg)) => assert!(msg.contains("libqv-no-such-driver")),
            Err(e) => panic!("wrong error {e}"),
            Ok(_) => panic!("loaded a library that does not exist"),
        }
    }

    #[test]
    fn missing_symbol_is_named() {
        // libc is always there and has none of the driver's symbols.
        match Api::load("libc.so.6") {
            Err(Error::Symbol(s)) => assert_eq!(s, "cuInit"),
            Err(e) => panic!("wrong error {e}"),
            Ok(_) => panic!("libc is not a CUDA driver"),
        }
    }
}
