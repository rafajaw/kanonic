//! cuBLAS FP64 DGEMM, resolved at RUN time with `dlopen("libcublas.so.12")`, exactly as `cuda.rs` resolves the driver:
//! this crate still builds and tests on a machine without CUDA, and the route is refused by name when the library or a
//! symbol is missing.
//!
//! **Exactness is why this exists and why it is self-tested.** FP64 accumulation reproduces an integer dot exactly while
//! every partial sum is an integer < 2^53; the machine's bound is < 2^50 (i16 x 22-bit, up to 7,168 terms). The caller
//! MUST self-test the route against the integer ALU on the machine's own values before trusting it (see
//! `GpuBackend::fp64_selftest`): a library or driver that accumulates otherwise, or a card where FP64 is emulated at
//! reduced precision, is refused rather than used silently.

use std::ffi::{c_char, c_void, CStr, CString};

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: i32 = 2;

type Status = i32;
type Handle = *mut c_void;
const CUBLAS_OP_N: i32 = 0;

/// One cuBLAS handle and the one call the route uses. `None` from `open` names what is missing.
pub(crate) struct Cublas {
    lib: *mut c_void,
    handle: Handle,
    /// TESTING: say the handle's creation and destruction (`CudaOptions::say_lifetime`).
    say: bool,
    create: unsafe extern "C" fn(*mut Handle) -> Status,
    destroy: unsafe extern "C" fn(Handle) -> Status,
    dgemm: unsafe extern "C" fn(
        Handle,
        i32,
        i32,
        i32,
        i32,
        i32,
        *const f64,
        *const f64,
        i32,
        *const f64,
        i32,
        *const f64,
        *mut f64,
        i32,
    ) -> Status,
}

fn sym(lib: *mut c_void, name: &str) -> Option<*mut c_void> {
    let n = CString::new(name).ok()?;
    let p = unsafe { dlsym(lib, n.as_ptr()) };
    (!p.is_null()).then_some(p)
}

impl Cublas {
    /// `libcublas.so.12`, then `.13`, then the unversioned name (the CUDA 12 toolkit and its images ship the first).
    pub fn open(say: bool) -> Result<Cublas, String> {
        let mut last = String::from("no libcublas found");
        for name in ["libcublas.so.12", "libcublas.so.13", "libcublas.so"] {
            let c = CString::new(name).expect("no NUL");
            let lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            if lib.is_null() {
                let why = unsafe { dlerror() };
                last = if why.is_null() {
                    format!("dlopen({name}) failed")
                } else {
                    unsafe { CStr::from_ptr(why) }.to_string_lossy().into_owned()
                };
                continue;
            }
            let (Some(pc), Some(pd), Some(pg)) = (
                sym(lib, "cublasCreate_v2"),
                sym(lib, "cublasDestroy_v2"),
                sym(lib, "cublasDgemm_v2"),
            ) else {
                return Err(format!("{name} is present but lacks cublasCreate_v2/cublasDestroy_v2/cublasDgemm_v2"));
            };
            let create = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Handle) -> Status>(pc) };
            let destroy = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle) -> Status>(pd) };
            let dgemm = unsafe {
                std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(Handle, i32, i32, i32, i32, i32, *const f64, *const f64, i32, *const f64, i32, *const f64, *mut f64, i32) -> Status,
                >(pg)
            };
            let mut handle: Handle = std::ptr::null_mut();
            let st = unsafe { create(&mut handle) };
            crate::cuda::say_lifetime(say, "cublasCreate_v2", st);
            if st != 0 || handle.is_null() {
                return Err(format!("cublasCreate_v2 failed with status {st}"));
            }
            return Ok(Cublas { lib, handle, create, destroy, dgemm, say });
        }
        Err(last)
    }

    /// `C[t][r] = sum_c A(t,c) * B(c,r)`: `a` is the T x cols operand in COLUMN-major (`t + c*T`), `b` the cols x rows
    /// one (`c + r*cols`), `c` the T x rows output (`t + r*T`). Returns the cuBLAS status, 0 on success.
    #[allow(clippy::too_many_arguments)]
    pub fn dgemm_nt(&self, t: usize, rows: usize, cols: usize, a: u64, b: u64, c: u64) -> Status {
        let one = 1.0f64;
        let zero = 0.0f64;
        unsafe {
            (self.dgemm)(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                t as i32,
                rows as i32,
                cols as i32,
                &one,
                a as *const f64,
                t as i32,
                b as *const f64,
                cols as i32,
                &zero,
                c as *mut f64,
                t as i32,
            )
        }
    }

    /// The status name, for the refusal message.
    pub fn status_name(st: i32) -> &'static str {
        match st {
            0 => "CUBLAS_STATUS_SUCCESS",
            1 => "CUBLAS_STATUS_NOT_INITIALIZED",
            3 => "CUBLAS_STATUS_ALLOC_FAILED",
            4 => "CUBLAS_STATUS_INVALID_VALUE",
            5 => "CUBLAS_STATUS_ARCH_MISMATCH",
            6 => "CUBLAS_STATUS_MAPPING_ERROR",
            7 => "CUBLAS_STATUS_EXECUTION_FAILED",
            8 => "CUBLAS_STATUS_INTERNAL_ERROR",
            13 => "CUBLAS_STATUS_NOT_SUPPORTED",
            _ => "unknown status",
        }
    }
}

impl Drop for Cublas {
    fn drop(&mut self) {
        unsafe {
            let st = (self.destroy)(self.handle);
            crate::cuda::say_lifetime(self.say, "cublasDestroy_v2", st);
            let _ = self.create; // kept for symmetry with `open`'s resolution
            let _ = self.lib; // the library stays loaded for the process' life
        }
    }
}

// The handle is used from one thread at a time by the backend, which is not Sync; this only marks the pointer wrapper
// sendable for the Box<dyn MatmulBackend> the model holds.
unsafe impl Send for Cublas {}
