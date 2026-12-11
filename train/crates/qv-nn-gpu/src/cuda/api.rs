//! RAII wrappers over the driver API: the primary context of one device, device and pinned host
//! buffers, streams, events and kernel launch.

use super::module::Func;
use super::sys::{Api, DPtr, Device, Handle, attr};
use crate::error::{Error, Result};
use crate::ptx::args::Arg;
use std::ffi::{c_char, c_void};
use std::sync::Arc;

#[derive(Clone, Debug, Default)]
pub struct Info {
    pub name: String,
    pub driver: i32,
    pub cc: (i32, i32),
    pub sms: i32,
    pub clock_khz: i32,
    pub mem_clock_khz: i32,
    pub bus_bits: i32,
    pub l2_bytes: i32,
    pub smem_per_block: i32,
    pub total_mem: usize,
}

pub struct Driver {
    pub api: Api,
    dev: Device,
    ctx: Handle,
    pub info: Info,
}

// SAFETY: the driver API is thread-safe; the context handle is only passed back to the driver.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

impl Driver {
    /// Loads libcuda.so.1, initialises it and makes device `ordinal`'s primary context current.
    pub fn open(ordinal: usize) -> Result<Arc<Driver>> {
        let api = Api::load("libcuda.so.1")?;
        // SAFETY (all calls below): out-pointers are valid locals; handles come from the driver.
        api.check("cuInit", unsafe { (api.init)(0) })?;
        let mut count = 0;
        api.check("cuDeviceGetCount", unsafe { (api.device_count)(&mut count) })?;
        if ordinal >= count as usize {
            return Err(Error::Invalid(format!("device {ordinal} requested, {count} present")));
        }
        let mut dev = 0;
        api.check("cuDeviceGet", unsafe { (api.device_get)(&mut dev, ordinal as i32) })?;
        let mut ctx = std::ptr::null_mut();
        api.check("cuDevicePrimaryCtxRetain", unsafe { (api.primary_retain)(&mut ctx, dev) })?;
        let mut d = Driver { api, dev, ctx, info: Info::default() };
        d.bind()?;
        d.info = d.query()?;
        Ok(Arc::new(d))
    }

    /// Makes the context current on the calling thread.
    pub fn bind(&self) -> Result<()> {
        self.api.check("cuCtxSetCurrent", unsafe { (self.api.ctx_set)(self.ctx) })
    }

    fn query(&self) -> Result<Info> {
        let a = &self.api;
        let at = |k| {
            let mut v = 0;
            a.check("cuDeviceGetAttribute", unsafe { (a.device_attr)(&mut v, k, self.dev) }).map(|_| v)
        };
        let mut name = [0 as c_char; 256];
        a.check("cuDeviceGetName", unsafe { (a.device_name)(name.as_mut_ptr(), 256, self.dev) })?;
        let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
        let (mut driver, mut total_mem) = (0, 0);
        a.check("cuDriverGetVersion", unsafe { (a.driver_version)(&mut driver) })?;
        a.check("cuDeviceTotalMem_v2", unsafe { (a.device_mem)(&mut total_mem, self.dev) })?;
        Ok(Info {
            name,
            driver,
            cc: (at(attr::CC_MAJOR)?, at(attr::CC_MINOR)?),
            sms: at(attr::SMS)?,
            clock_khz: at(attr::CLOCK_KHZ)?,
            mem_clock_khz: at(attr::MEM_CLOCK_KHZ)?,
            bus_bits: at(attr::BUS_BITS)?,
            l2_bytes: at(attr::L2_BYTES)?,
            smem_per_block: at(attr::MAX_SHARED_PER_BLOCK)?,
            total_mem,
        })
    }

    /// (free, total) device bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0, 0);
        self.api.check("cuMemGetInfo_v2", unsafe { (self.api.mem_info)(&mut f, &mut t) }).map(|_| (f, t))
    }

    pub fn sync(&self) -> Result<()> {
        self.api.check("cuCtxSynchronize", unsafe { (self.api.ctx_sync)() })
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        unsafe { (self.api.primary_release)(self.dev) };
    }
}

pub struct DevBuf {
    drv: Arc<Driver>,
    pub ptr: DPtr,
    pub bytes: usize,
}

impl DevBuf {
    pub fn new(drv: &Arc<Driver>, bytes: usize) -> Result<DevBuf> {
        let mut ptr = 0;
        drv.api.check("cuMemAlloc_v2", unsafe { (drv.api.mem_alloc)(&mut ptr, bytes.max(4)) })?;
        Ok(DevBuf { drv: drv.clone(), ptr, bytes })
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { (self.drv.api.mem_free)(self.ptr) };
    }
}

/// Page-locked host memory, for copies that overlap compute.
pub struct HostBuf {
    drv: Arc<Driver>,
    ptr: *mut u8,
    pub bytes: usize,
}

impl HostBuf {
    pub fn new(drv: &Arc<Driver>, bytes: usize) -> Result<HostBuf> {
        let mut p = std::ptr::null_mut();
        drv.api.check("cuMemHostAlloc", unsafe { (drv.api.host_alloc)(&mut p, bytes.max(1), 0) })?;
        Ok(HostBuf { drv: drv.clone(), ptr: p.cast(), bytes })
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the driver allocated `bytes` bytes at ptr, owned by self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe { (self.drv.api.host_free)(self.ptr.cast()) };
    }
}

macro_rules! handle {
    ($name:ident, $destroy:ident) => {
        pub struct $name {
            drv: Arc<Driver>,
            pub raw: Handle,
        }

        impl Drop for $name {
            fn drop(&mut self) {
                unsafe { (self.drv.api.$destroy)(self.raw) };
            }
        }
    };
}

handle!(Stream, stream_destroy);
handle!(Event, event_destroy);

impl Stream {
    pub fn new(drv: &Arc<Driver>) -> Result<Stream> {
        let mut raw = std::ptr::null_mut();
        drv.api.check("cuStreamCreate", unsafe { (drv.api.stream_create)(&mut raw, 1) })?;
        Ok(Stream { drv: drv.clone(), raw })
    }

    pub fn sync(&self) -> Result<()> {
        self.drv.api.check("cuStreamSynchronize", unsafe { (self.drv.api.stream_sync)(self.raw) })
    }

    pub fn wait(&self, e: &Event) -> Result<()> {
        self.drv.api.check("cuStreamWaitEvent", unsafe { (self.drv.api.stream_wait)(self.raw, e.raw, 0) })
    }

    /// Queues a host → device copy and returns before it runs.
    ///
    /// # Safety
    /// `src` (pinned memory such as a HostBuf is read by DMA after this returns) must not be
    /// freed or written until the stream has passed the copy (`sync`, or an event after it).
    pub unsafe fn upload_async(&self, dst: DPtr, src: &[u8]) -> Result<()> {
        self.drv.api.check("cuMemcpyHtoDAsync_v2", unsafe { (self.drv.api.htod)(dst, src.as_ptr().cast(), src.len(), self.raw) })
    }

    /// Queues a device → host copy and returns before it runs.
    ///
    /// # Safety
    /// `dst` must not be freed, read or written until the stream has passed the copy.
    pub unsafe fn download_async(&self, dst: &mut [u8], src: DPtr) -> Result<()> {
        self.drv.api.check("cuMemcpyDtoHAsync_v2", unsafe { (self.drv.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len(), self.raw) })
    }

    /// Host → device, done when it returns (the stream is synced while `src` is borrowed).
    pub fn upload(&self, dst: DPtr, src: &[u8]) -> Result<()> {
        // SAFETY: the sync below waits for the copy while `src` is still borrowed.
        unsafe { self.upload_async(dst, src)? };
        self.sync()
    }

    /// Device → host, done when it returns.
    pub fn download(&self, dst: &mut [u8], src: DPtr) -> Result<()> {
        // SAFETY: as upload.
        unsafe { self.download_async(dst, src)? };
        self.sync()
    }

    pub fn fill32(&self, dst: DPtr, value: u32, count: usize) -> Result<()> {
        self.drv.api.check("cuMemsetD32Async", unsafe { (self.drv.api.memset32)(dst, value, count, self.raw) })
    }

    /// Launches `f` with `args` (checked against its parameter list by the caller).
    pub fn launch(&self, f: &Func, grid: [u32; 3], block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let mut slots: Vec<u64> = args.iter().map(|a| a.slot()).collect();
        let mut ptrs: Vec<*mut c_void> = slots.iter_mut().map(|s| (s as *mut u64).cast()).collect();
        let a = &self.drv.api;
        let r = unsafe { (a.launch)(f.raw, grid[0], grid[1], grid[2], block, 1, 1, smem, self.raw, ptrs.as_mut_ptr(), std::ptr::null_mut()) };
        a.check("cuLaunchKernel", r)
    }
}

impl Event {
    pub fn new(drv: &Arc<Driver>) -> Result<Event> {
        let mut raw = std::ptr::null_mut();
        drv.api.check("cuEventCreate", unsafe { (drv.api.event_create)(&mut raw, 0) })?;
        Ok(Event { drv: drv.clone(), raw })
    }

    pub fn record(&self, s: &Stream) -> Result<()> {
        self.drv.api.check("cuEventRecord", unsafe { (self.drv.api.event_record)(self.raw, s.raw) })
    }

    /// Milliseconds from `start` to this event (both recorded, this one completed).
    pub fn since(&self, start: &Event) -> Result<f32> {
        let a = &self.drv.api;
        a.check("cuEventSynchronize", unsafe { (a.event_sync)(self.raw) })?;
        let mut ms = 0f32;
        a.check("cuEventElapsedTime", unsafe { (a.event_elapsed)(&mut ms, start.raw, self.raw) }).map(|_| ms)
    }
}
