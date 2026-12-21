//! A thin FFI to the CUDA driver API, resolved at RUN time with `dlopen("libcuda.so.1")`, so this crate builds and its
//! tests run on a machine without CUDA. Only what the engine needs; every call's result is checked and a failure is
//! reported by the driver's own error name.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_void, CStr, CString};
use std::rc::Rc;

type CuResult = i32;
pub type DevPtr = u64;

/// TESTING (`CudaOptions::say_lifetime`): say, on stderr, the driver's return code of a creation or a destruction of
/// the CUDA context or the cuBLAS handle. A destruction's code is otherwise dropped: it happens in a `Drop`.
pub(crate) fn say_lifetime(on: bool, call: &str, code: i32) {
    if on {
        eprintln!("LIFETIME {call} -> {code}");
    }
}

/// What a CUDA context is opened with, chosen by its CALLER (the library reads no environment). The
/// default: no kernel timer, nothing said.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaOptions {
    /// Time each kernel (`KTIME` lines; it synchronizes at every launch, so it slows the run it measures).
    pub kernel_times: bool,
    /// TESTING: say each creation and destruction of the context and of the cuBLAS handle.
    pub say_lifetime: bool,
    /// The device to open, by its driver ordinal (0: the first). Several cards each open their own (`--gpu-devices`).
    pub ordinal: i32,
}
type Handle = *mut c_void;

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: i32 = 2;

/// Device attributes the engine reads (`CUdevice_attribute`).
pub(crate) const ATTR_MEMORY_CLOCK_RATE_KHZ: i32 = 36;
pub(crate) const ATTR_GLOBAL_MEMORY_BUS_WIDTH_BITS: i32 = 37;

/// The driver's `CUDA_MEMCPY2D` (cuda.h, `CUDA_MEMCPY2D_v2`), field for field: a source and a destination, each an offset,
/// a memory type (2: device), a host pointer, a device pointer, an array and a pitch; then the width and the height.
#[repr(C)]
pub(crate) struct Memcpy2d {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: u32,
    src_host: *const c_void,
    src_device: DevPtr,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: u32,
    dst_host: *mut c_void,
    dst_device: DevPtr,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

/// `CUDA_MEMCPY3D_PEER`: a 2-D (Depth 1) copy between two contexts' device memory (`cuMemcpy3DPeer`).
#[repr(C)]
pub(crate) struct Memcpy3dPeer {
    src_x_in_bytes: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_memory_type: u32,
    src_host: *const c_void,
    src_device: DevPtr,
    src_array: *mut c_void,
    src_context: Handle,
    src_pitch: usize,
    src_height: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_z: usize,
    dst_lod: usize,
    dst_memory_type: u32,
    dst_host: *mut c_void,
    dst_device: DevPtr,
    dst_array: *mut c_void,
    dst_context: Handle,
    dst_pitch: usize,
    dst_height: usize,
    width_in_bytes: usize,
    height: usize,
    depth: usize,
}

/// `CU_MEMORYTYPE_DEVICE`.
const MEMORYTYPE_DEVICE: u32 = 2;

/// `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED`.
const PEER_ACCESS_ALREADY_ENABLED: CuResult = 704;

macro_rules! driver {
    ($($name:ident : fn($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Fns { $($name: unsafe extern "C" fn($($arg),*) -> CuResult,)* }
        fn load_fns(lib: *mut c_void) -> Result<Fns, String> {
            Ok(Fns { $($name: unsafe {
                let sym = CString::new(stringify!($name)).unwrap();
                let p = dlsym(lib, sym.as_ptr());
                if p.is_null() { return Err(format!("libcuda.so.1 has no `{}`", stringify!($name))); }
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CuResult>(p)
            },)* })
        }
    };
}

driver! {
    cuInit: fn(u32);
    cuDeviceGet: fn(*mut i32, i32);
    cuDeviceGetName: fn(*mut c_char, i32, i32);
    cuDeviceGetAttribute: fn(*mut i32, i32, i32);
    cuCtxCreate_v2: fn(*mut Handle, u32, i32);
    cuCtxDestroy_v2: fn(Handle);
    cuCtxSynchronize: fn();
    cuCtxSetCurrent: fn(Handle);
    cuDeviceGetCount: fn(*mut i32);
    cuModuleLoadData: fn(*mut Handle, *const c_void);
    cuModuleGetFunction: fn(*mut Handle, Handle, *const c_char);
    cuMemAlloc_v2: fn(*mut DevPtr, usize);
    cuMemFree_v2: fn(DevPtr);
    cuMemcpyHtoD_v2: fn(DevPtr, *const c_void, usize);
    cuMemcpyDtoH_v2: fn(*mut c_void, DevPtr, usize);
    cuMemcpyDtoD_v2: fn(DevPtr, DevPtr, usize);
    cuMemcpy2D_v2: fn(*const Memcpy2d);
    cuMemsetD8_v2: fn(DevPtr, u8, usize);
    cuLaunchKernel: fn(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void);
    cuEventCreate: fn(*mut Handle, u32);
    cuEventRecord: fn(Handle, Handle);
    cuEventSynchronize: fn(Handle);
    cuEventElapsedTime: fn(*mut f32, Handle, Handle);
    cuEventDestroy_v2: fn(Handle);
    cuDeviceCanAccessPeer: fn(*mut i32, i32, i32);
    cuCtxEnablePeerAccess: fn(Handle, u32);
    cuMemcpyPeer: fn(DevPtr, Handle, DevPtr, Handle, usize);
    cuMemcpy3DPeer: fn(*const Memcpy3dPeer);
}

thread_local! {
    /// The context this thread made current last (0: none known). Several cards in one thread each bind their own
    /// before a driver call; one card binds once, at its creation.
    static CURRENT_CTX: Cell<usize> = const { Cell::new(0) };
}

/// Make `ctx` this thread's current context, unless it already is.
fn bind_ctx(set_current: unsafe extern "C" fn(Handle) -> CuResult, ctx: Handle) -> Result<(), String> {
    if ctx.is_null() || CURRENT_CTX.with(|c| c.get()) == ctx as usize {
        return Ok(());
    }
    let r = unsafe { set_current(ctx) };
    if r != 0 {
        return Err(format!("cuCtxSetCurrent: error {r}"));
    }
    CURRENT_CTX.with(|c| c.set(ctx as usize));
    Ok(())
}

/// The device time of every kernel launch, by kernel name (`--kernel-times 1`; off by default). A driver
/// event is recorded before and after each launch on the default stream; the pairs are folded into per-name totals at a
/// report (after a context sync), or every 8,192 launches. Diagnostic: the events add work, so a run's ms/token is read
/// from a run WITHOUT it.
pub struct KTimer {
    sync: unsafe extern "C" fn() -> CuResult,
    set_current: unsafe extern "C" fn(Handle) -> CuResult,
    /// The context its events belong to (set once the context exists): bound before a fold.
    ctx: Cell<usize>,
    elapsed: unsafe extern "C" fn(*mut f32, Handle, Handle) -> CuResult,
    destroy: unsafe extern "C" fn(Handle) -> CuResult,
    names: RefCell<HashMap<usize, String>>,
    pending: RefCell<Vec<(usize, Handle, Handle)>>,
    totals: RefCell<BTreeMap<String, (u64, f64)>>,
}

impl std::fmt::Debug for KTimer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KTimer({} pending)", self.pending.borrow().len())
    }
}

impl KTimer {
    fn fold(&self) -> Result<(), String> {
        let ok = |r: CuResult, what: &str| if r == 0 { Ok(()) } else { Err(format!("{what}: error {r}")) };
        bind_ctx(self.set_current, self.ctx.get() as Handle)?;
        ok(unsafe { (self.sync)() }, "cuCtxSynchronize")?;
        let names = self.names.borrow();
        let mut totals = self.totals.borrow_mut();
        for (f, a, b) in self.pending.borrow_mut().drain(..) {
            let mut ms = 0f32;
            ok(unsafe { (self.elapsed)(&mut ms, a, b) }, "cuEventElapsedTime")?;
            ok(unsafe { (self.destroy)(a) }, "cuEventDestroy_v2")?;
            ok(unsafe { (self.destroy)(b) }, "cuEventDestroy_v2")?;
            let e = totals.entry(names.get(&f).cloned().unwrap_or_else(|| "?".into())).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ms as f64;
        }
        Ok(())
    }

    /// Every kernel's launches and total device milliseconds so far, by name.
    pub fn report(&self) -> Result<Vec<(String, u64, f64)>, String> {
        self.fold()?;
        Ok(self.totals.borrow().iter().map(|(n, &(c, ms))| (n.clone(), c, ms)).collect())
    }

    /// Drop everything timed so far (the pending events folded, the totals cleared): a later [`KTimer::report`] counts
    /// only the launches after this call.
    pub fn reset(&self) -> Result<(), String> {
        self.fold()?;
        self.totals.borrow_mut().clear();
        Ok(())
    }
}

/// The driver, a context on the device `CudaOptions::ordinal` names, and the error-name lookup.
pub struct Cuda {
    f: Fns,
    err_name: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
    dev: i32,
    _ctx: Handle,
    /// `Some` when opened with `CudaOptions::kernel_times`.
    pub ktimer: Option<Rc<KTimer>>,
    /// `CudaOptions::say_lifetime`, kept for the `Drop`.
    say: bool,
}

impl Drop for Cuda {
    /// **Destroy the context with its owner**: a replaced backend in the same process otherwise
    /// leaves the context (and any device buffer it still holds) to process exit. The release path syncs first.
    fn drop(&mut self) {
        if !self._ctx.is_null() {
            let gone = unsafe { (self.f.cuCtxDestroy_v2)(self._ctx) };
            CURRENT_CTX.with(|c| if c.get() == self._ctx as usize { c.set(0) });
            say_lifetime(self.say, "cuCtxDestroy_v2", gone);
        }
    }
}


impl Cuda {
    /// Open the driver and create a context on device 0, with the default options. `Err` names what is missing (no
    /// driver, no device).
    pub fn open() -> Result<Cuda, String> {
        Self::open_with(CudaOptions::default())
    }

    /// [`Self::open`] with the caller's options.
    pub fn open_with(opts: CudaOptions) -> Result<Cuda, String> {
        let (f, err_name) = Self::load()?;
        let ktimer = opts.kernel_times.then(|| {
            Rc::new(KTimer {
                sync: f.cuCtxSynchronize,
                set_current: f.cuCtxSetCurrent,
                ctx: Cell::new(0),
                elapsed: f.cuEventElapsedTime,
                destroy: f.cuEventDestroy_v2,
                names: RefCell::default(),
                pending: RefCell::default(),
                totals: RefCell::default(),
            })
        });
        let mut c = Cuda { f, err_name, dev: 0, _ctx: std::ptr::null_mut(), ktimer, say: opts.say_lifetime };
        c.check(unsafe { (c.f.cuInit)(0) }, "cuInit")?;
        let mut count = 0;
        c.check(unsafe { (c.f.cuDeviceGetCount)(&mut count) }, "cuDeviceGetCount")?;
        if opts.ordinal < 0 || opts.ordinal >= count {
            return Err(format!("no CUDA device {} (the driver counts {count})", opts.ordinal));
        }
        let mut dev = 0;
        c.check(unsafe { (c.f.cuDeviceGet)(&mut dev, opts.ordinal) }, "cuDeviceGet")?;
        c.dev = dev;
        let mut ctx = std::ptr::null_mut();
        let made = unsafe { (c.f.cuCtxCreate_v2)(&mut ctx, 0, dev) };
        say_lifetime(c.say, "cuCtxCreate_v2", made);
        c.check(made, "cuCtxCreate_v2")?;
        c._ctx = ctx;
        // A new context is the thread's current one.
        CURRENT_CTX.with(|cc| cc.set(ctx as usize));
        if let Some(t) = &c.ktimer {
            t.ctx.set(ctx as usize);
        }
        Ok(c)
    }

    /// The number of CUDA devices the driver sees (no context is created).
    pub fn device_count() -> Result<i32, String> {
        let (f, err_name) = Self::load()?;
        let c = Cuda { f, err_name, dev: 0, _ctx: std::ptr::null_mut(), ktimer: None, say: false };
        c.check(unsafe { (c.f.cuInit)(0) }, "cuInit")?;
        let mut count = 0;
        c.check(unsafe { (c.f.cuDeviceGetCount)(&mut count) }, "cuDeviceGetCount")?;
        Ok(count)
    }

    /// Make this context the thread's current one (a no-op when it already is): every driver call does it first, so
    /// several cards may be driven from one thread.
    pub fn bind(&self) -> Result<(), String> {
        bind_ctx(self.f.cuCtxSetCurrent, self._ctx)
    }

    #[allow(clippy::type_complexity)]
    fn load() -> Result<(Fns, unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult), String> {
        let name = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            let why = unsafe { dlerror() };
            let why = if why.is_null() { "unknown".to_string() } else { unsafe { CStr::from_ptr(why) }.to_string_lossy().into_owned() };
            return Err(format!("no CUDA driver: dlopen(libcuda.so.1) failed: {why}"));
        }
        let f = load_fns(lib)?;
        let err_name = unsafe {
            let sym = CString::new("cuGetErrorName").unwrap();
            let p = dlsym(lib, sym.as_ptr());
            if p.is_null() {
                return Err("libcuda.so.1 has no `cuGetErrorName`".into());
            }
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult>(p)
        };
        Ok((f, err_name))
    }

    fn check(&self, r: CuResult, what: &str) -> Result<(), String> {
        if r == 0 {
            return Ok(());
        }
        let mut s: *const c_char = std::ptr::null();
        unsafe { (self.err_name)(r, &mut s) };
        let name = if s.is_null() { format!("error {r}") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
        Err(format!("{what}: {name}"))
    }

    pub fn device_name(&self) -> Result<String, String> {
        let mut buf = vec![0 as c_char; 256];
        self.check(unsafe { (self.f.cuDeviceGetName)(buf.as_mut_ptr(), 256, self.dev) }, "cuDeviceGetName")?;
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
    }

    pub fn attribute(&self, attr: i32) -> Result<i32, String> {
        let mut v = 0;
        self.check(unsafe { (self.f.cuDeviceGetAttribute)(&mut v, attr, self.dev) }, "cuDeviceGetAttribute")?;
        Ok(v)
    }

    /// The card's peak memory bandwidth in bytes a second: 2 transfers a clock × clock × bus width.
    pub fn peak_bandwidth(&self) -> Result<f64, String> {
        let khz = self.attribute(ATTR_MEMORY_CLOCK_RATE_KHZ)? as f64;
        let bits = self.attribute(ATTR_GLOBAL_MEMORY_BUS_WIDTH_BITS)? as f64;
        Ok(2.0 * khz * 1e3 * bits / 8.0)
    }

    /// Load a PTX module (NUL-terminated text).
    pub fn module(&self, ptx: &str) -> Result<Handle, String> {
        self.bind()?;
        let text = CString::new(ptx).map_err(|_| "the PTX holds a NUL byte".to_string())?;
        let mut m = std::ptr::null_mut();
        self.check(unsafe { (self.f.cuModuleLoadData)(&mut m, text.as_ptr() as *const c_void) }, "cuModuleLoadData")?;
        Ok(m)
    }

    pub fn function(&self, module: Handle, name: &str) -> Result<Handle, String> {
        self.bind()?;
        let n = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        self.check(unsafe { (self.f.cuModuleGetFunction)(&mut f, module, n.as_ptr()) }, &format!("cuModuleGetFunction({name})"))?;
        if let Some(t) = &self.ktimer {
            t.names.borrow_mut().insert(f as usize, name.to_string());
        }
        Ok(f)
    }

    pub fn alloc(&self, bytes: usize) -> Result<DevPtr, String> {
        self.bind()?;
        let mut p = 0;
        self.check(unsafe { (self.f.cuMemAlloc_v2)(&mut p, bytes.max(1)) }, "cuMemAlloc_v2")?;
        Ok(p)
    }

    pub fn free(&self, p: DevPtr) -> Result<(), String> {
        self.bind()?;
        self.check(unsafe { (self.f.cuMemFree_v2)(p) }, "cuMemFree_v2")
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<DevPtr, String> {
        self.bind()?;
        let bytes = std::mem::size_of_val(data);
        let p = self.alloc(bytes)?;
        if bytes > 0 {
            self.check(unsafe { (self.f.cuMemcpyHtoD_v2)(p, data.as_ptr() as *const c_void, bytes) }, "cuMemcpyHtoD_v2")?;
        }
        Ok(p)
    }

    /// Copy `data` into the existing allocation `p` (which must hold at least its bytes).
    pub fn write<T: Copy>(&self, p: DevPtr, data: &[T]) -> Result<(), String> {
        self.bind()?;
        let bytes = std::mem::size_of_val(data);
        if bytes > 0 {
            self.check(unsafe { (self.f.cuMemcpyHtoD_v2)(p, data.as_ptr() as *const c_void, bytes) }, "cuMemcpyHtoD_v2")?;
        }
        Ok(())
    }

    /// Copy `bytes` between two allocations on the device, ordered after the launches before it on the default stream.
    pub fn copy(&self, dst: DevPtr, src: DevPtr, bytes: usize) -> Result<(), String> {
        self.bind()?;
        if bytes > 0 {
            self.check(unsafe { (self.f.cuMemcpyDtoD_v2)(dst, src, bytes) }, "cuMemcpyDtoD_v2")?;
        }
        Ok(())
    }

    /// `rows` copies of `width` bytes on the device, row i from `src + i·spitch` to `dst + i·dpitch`, in ONE driver call
    /// ordered after the launches before it on the default stream (a device-to-device copy waits for no host).
    pub fn copy2d(&self, dst: DevPtr, dpitch: usize, src: DevPtr, spitch: usize, width: usize, rows: usize) -> Result<(), String> {
        self.bind()?;
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let m = Memcpy2d {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device: src,
            src_array: std::ptr::null_mut(),
            src_pitch: spitch,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: MEMORYTYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device: dst,
            dst_array: std::ptr::null_mut(),
            dst_pitch: dpitch,
            width_in_bytes: width,
            height: rows,
        };
        self.check(unsafe { (self.f.cuMemcpy2D_v2)(&m) }, "cuMemcpy2D_v2")
    }

    /// Whether this context's device can address `peer`'s memory directly. When it can, enable it (once a pair; an
    /// access already enabled is not an error). `false`: copies between the two still work (`copy_peer`), staged by the
    /// driver.
    pub fn enable_peer(&self, peer: &Cuda) -> Result<bool, String> {
        let mut can = 0;
        self.check(unsafe { (self.f.cuDeviceCanAccessPeer)(&mut can, self.dev, peer.dev) }, "cuDeviceCanAccessPeer")?;
        if can == 0 {
            return Ok(false);
        }
        self.bind()?;
        let r = unsafe { (self.f.cuCtxEnablePeerAccess)(peer._ctx, 0) };
        if r != PEER_ACCESS_ALREADY_ENABLED {
            self.check(r, "cuCtxEnablePeerAccess")?;
        }
        Ok(true)
    }

    /// `bytes` from `src` in `from`'s context to `dst` in this one (`cuMemcpyPeer`: correct with or without peer access).
    pub fn copy_peer(&self, dst: DevPtr, from: &Cuda, src: DevPtr, bytes: usize) -> Result<(), String> {
        self.bind()?;
        if bytes == 0 {
            return Ok(());
        }
        self.check(unsafe { (self.f.cuMemcpyPeer)(dst, self._ctx, src, from._ctx, bytes) }, "cuMemcpyPeer")
    }

    /// `rows` copies of `width` bytes from `from`'s memory (row i at `src + i·spitch`) to this context's (row i at
    /// `dst + i·dpitch`), in ONE driver call (`cuMemcpy3DPeer`, depth 1).
    #[allow(clippy::too_many_arguments)]
    pub fn copy2d_peer(&self, dst: DevPtr, dpitch: usize, from: &Cuda, src: DevPtr, spitch: usize, width: usize, rows: usize) -> Result<(), String> {
        self.bind()?;
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let m = Memcpy3dPeer {
            src_x_in_bytes: 0,
            src_y: 0,
            src_z: 0,
            src_lod: 0,
            src_memory_type: MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device: src,
            src_array: std::ptr::null_mut(),
            src_context: from._ctx,
            src_pitch: spitch,
            src_height: rows,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            dst_lod: 0,
            dst_memory_type: MEMORYTYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device: dst,
            dst_array: std::ptr::null_mut(),
            dst_context: self._ctx,
            dst_pitch: dpitch,
            dst_height: rows,
            width_in_bytes: width,
            height: rows,
            depth: 1,
        };
        self.check(unsafe { (self.f.cuMemcpy3DPeer)(&m) }, "cuMemcpy3DPeer")
    }

    pub fn zeros(&self, bytes: usize) -> Result<DevPtr, String> {
        self.bind()?;
        let p = self.alloc(bytes)?;
        self.check(unsafe { (self.f.cuMemsetD8_v2)(p, 0, bytes.max(1)) }, "cuMemsetD8_v2")?;
        Ok(p)
    }

    pub fn download<T: Copy + Default>(&self, p: DevPtr, n: usize) -> Result<Vec<T>, String> {
        self.bind()?;
        let mut v = vec![T::default(); n];
        let bytes = std::mem::size_of::<T>() * n;
        if bytes > 0 {
            self.check(unsafe { (self.f.cuMemcpyDtoH_v2)(v.as_mut_ptr() as *mut c_void, p, bytes) }, "cuMemcpyDtoH_v2")?;
        }
        Ok(v)
    }

    /// Launch `f` on `grid` blocks of `block` threads; `args` are pointers to each kernel argument, in order.
    pub fn launch(&self, f: Handle, grid: u32, block: u32, args: &mut [*mut c_void]) -> Result<(), String> {
        self.bind()?;
        if let Some(t) = &self.ktimer {
            let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
            self.check(unsafe { (self.f.cuEventCreate)(&mut a, 0) }, "cuEventCreate")?;
            self.check(unsafe { (self.f.cuEventCreate)(&mut b, 0) }, "cuEventCreate")?;
            self.check(unsafe { (self.f.cuEventRecord)(a, std::ptr::null_mut()) }, "cuEventRecord")?;
            self.check(
                unsafe {
                    (self.f.cuLaunchKernel)(f, grid, 1, 1, block, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut())
                },
                "cuLaunchKernel",
            )?;
            self.check(unsafe { (self.f.cuEventRecord)(b, std::ptr::null_mut()) }, "cuEventRecord")?;
            let full = {
                let mut p = t.pending.borrow_mut();
                p.push((f as usize, a, b));
                p.len() >= 8192
            };
            if full {
                t.fold()?;
            }
            return Ok(());
        }
        self.check(
            unsafe {
                (self.f.cuLaunchKernel)(f, grid, 1, 1, block, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut())
            },
            "cuLaunchKernel",
        )
    }

    pub fn sync(&self) -> Result<(), String> {
        self.bind()?;
        self.check(unsafe { (self.f.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }

    /// Milliseconds of GPU time `body` takes, by driver events on the default stream.
    pub fn time(&self, mut body: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
        self.bind()?;
        let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
        self.check(unsafe { (self.f.cuEventCreate)(&mut a, 0) }, "cuEventCreate")?;
        self.check(unsafe { (self.f.cuEventCreate)(&mut b, 0) }, "cuEventCreate")?;
        self.check(unsafe { (self.f.cuEventRecord)(a, std::ptr::null_mut()) }, "cuEventRecord")?;
        body()?;
        self.check(unsafe { (self.f.cuEventRecord)(b, std::ptr::null_mut()) }, "cuEventRecord")?;
        self.check(unsafe { (self.f.cuEventSynchronize)(b) }, "cuEventSynchronize")?;
        let mut ms = 0f32;
        self.check(unsafe { (self.f.cuEventElapsedTime)(&mut ms, a, b) }, "cuEventElapsedTime")?;
        Ok(ms as f64)
    }
}

/// A kernel argument: a pointer to the value, as `cuLaunchKernel` takes it.
pub fn arg<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

#[cfg(test)]
mod memcpy2d_layout {
    /// cuda.h's `CUDA_MEMCPY2D_v2` on a 64-bit host, from its declaration: 128 bytes; each memory type a 4-byte enum padded
    /// to the next pointer; the destination's fields from byte 56; the width at 112 and the height at 120. A field out of
    /// order or of another width would hand the driver other pitches (no card here to show it).
    #[test]
    fn the_2d_copy_struct_has_the_drivers_layout() {
        use super::Memcpy2d;
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<Memcpy2d>(), 128);
        let src = (offset_of!(Memcpy2d, src_y), offset_of!(Memcpy2d, src_memory_type), offset_of!(Memcpy2d, src_host), offset_of!(Memcpy2d, src_device),
                   offset_of!(Memcpy2d, src_array), offset_of!(Memcpy2d, src_pitch));
        assert_eq!(src, (8, 16, 24, 32, 40, 48));
        let dst = (offset_of!(Memcpy2d, dst_x_in_bytes), offset_of!(Memcpy2d, dst_y), offset_of!(Memcpy2d, dst_memory_type), offset_of!(Memcpy2d, dst_host),
                   offset_of!(Memcpy2d, dst_device), offset_of!(Memcpy2d, dst_array), offset_of!(Memcpy2d, dst_pitch));
        assert_eq!(dst, (56, 64, 72, 80, 88, 96, 104));
        assert_eq!((offset_of!(Memcpy2d, width_in_bytes), offset_of!(Memcpy2d, height)), (112, 120));
    }
}
