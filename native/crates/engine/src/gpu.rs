//! Cross-platform GPU and BLAS acceleration for dense matrix multiplication (`C = A · Bᵀ`).
//!
//! Zero external Rust dependencies:
//! - **macOS**: Apple Metal + `MetalPerformanceShaders` (`MPSMatrixMultiplication`) over shared
//!   unified-memory `MTLBuffer`s for large batched GEMMs (`m >= 8`, `m·n·k >= 8_000_000`),
//!   automatically falling back to Accelerate AMX/BLAS for smaller shapes or virtualised hosts.
//! - **Linux & Windows**: runtime dynamic probing (`dlopen` / `LoadLibraryA`) with zero link-time
//!   dependency on GPU or BLAS runtimes:
//!   1. NVIDIA CUDA cuBLAS (`libcublas` + `libcudart`) when `m·n·k >= 2_000_000`.
//!   2. System OpenBLAS / Intel MKL / CBLAS (`cblas_sgemm`).
//!
//! Set `MODELDIVE_NO_GPU=1` to disable GPU offload for deterministic CPU testing.

use std::sync::OnceLock;

/// Returns `true` when an environment variable value requests disabling GPU offload.
fn env_disables_gpu(val: Option<&std::ffi::OsStr>) -> bool {
    match val {
        None => false,
        Some(v) => !v.is_empty() && v != "0",
    }
}

/// Whether `MODELDIVE_NO_GPU` disables GPU offload.
/// Cached once via [`OnceLock`] so dispatch and [`backend_name`] always stay in sync.
pub(crate) fn gpu_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| env_disables_gpu(std::env::var_os("MODELDIVE_NO_GPU").as_deref()))
}

/// Maximum per-buffer scratch allocation kept cached across calls (64 MiB).
/// Larger transient buffers (e.g. a single `lm_head` prefill) are released right after use so
/// they never permanently pin hundreds of megabytes of unified memory or VRAM.
const SCRATCH_KEEP_CAP: usize = 64 << 20;

/// Human-readable description of the best active compute backend on this machine.
///
/// Probed once and cached via [`OnceLock`] so repeated queries have zero overhead.
pub fn backend_name() -> &'static str {
    static NAME: OnceLock<&'static str> = OnceLock::new();
    NAME.get_or_init(detect_backend_name)
}

#[cfg(target_os = "macos")]
fn detect_backend_name() -> &'static str {
    let has_metal = !gpu_disabled() && metal::is_available();
    #[cfg(target_arch = "aarch64")]
    {
        if has_metal {
            "Metal MPS + Accelerate AMX + NEON"
        } else {
            "Accelerate AMX + NEON"
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let avx2_fma = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        match (has_metal, avx2_fma) {
            (true, true) => "Metal MPS + Accelerate BLAS + AVX2/FMA",
            (true, false) => "Metal MPS + Accelerate BLAS",
            (false, true) => "Accelerate BLAS + AVX2/FMA",
            (false, false) => "Accelerate BLAS",
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        if has_metal {
            "Metal MPS + Accelerate BLAS"
        } else {
            "Accelerate BLAS"
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_backend_name() -> &'static str {
    let has_cuda = !gpu_disabled() && cuda::is_available();
    let has_blas = !has_cuda && blas::is_available();

    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        let fma = std::arch::is_x86_feature_detected!("fma");
        if has_cuda {
            if avx2 && fma {
                "CUDA cuBLAS + AVX2/FMA"
            } else if avx2 {
                "CUDA cuBLAS + AVX2"
            } else {
                "CUDA cuBLAS"
            }
        } else if has_blas {
            if avx2 && fma {
                "OpenBLAS + AVX2/FMA"
            } else if avx2 {
                "OpenBLAS + AVX2"
            } else {
                "OpenBLAS"
            }
        } else if avx2 && fma {
            "AVX2/FMA SIMD"
        } else if avx2 {
            "AVX2 SIMD"
        } else {
            "Scalar CPU"
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_cuda {
            "CUDA cuBLAS + NEON"
        } else if has_blas {
            "OpenBLAS + NEON"
        } else {
            "NEON SIMD"
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        if has_cuda {
            "CUDA cuBLAS"
        } else if has_blas {
            "OpenBLAS"
        } else {
            "Scalar CPU"
        }
    }
}

/// Computes row-major `C[m × n] = A[m × k] · B[n × k]ᵀ` on an accelerated GPU or BLAS backend.
///
/// Returns `true` if the operation was completed by an accelerated backend and `false` if the
/// caller should fall back to its CPU kernel (e.g., shape below offload threshold, `MODELDIVE_NO_GPU=1`,
/// or no compatible runtime found).
pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    let (Some(a_req), Some(b_req), Some(c_req)) = (m.checked_mul(k), n.checked_mul(k), m.checked_mul(n)) else {
        return false;
    };
    if a.len() < a_req || b.len() < b_req || c.len() < c_req {
        return false;
    }
    let a = &a[..a_req];
    let b = &b[..b_req];
    let c = &mut c[..c_req];

    #[cfg(target_os = "macos")]
    {
        let flops = (m as u64).saturating_mul(n as u64).saturating_mul(k as u64);
        if !gpu_disabled() && m >= 8 && flops >= 8_000_000 {
            return metal::sgemm_nt(m, n, k, a, b, c);
        }
        false
    }

    #[cfg(not(target_os = "macos"))]
    {
        let flops = (m as u64).saturating_mul(n as u64).saturating_mul(k as u64);
        if !gpu_disabled() && flops >= 2_000_000 && cuda::sgemm_nt(m, n, k, a, b, c) {
            return true;
        }
        blas::sgemm_nt(m, n, k, a, b, c)
    }
}

// =================================================================================================
// macOS: Apple Metal + MetalPerformanceShaders (`MPSMatrixMultiplication`)
// =================================================================================================

#[cfg(target_os = "macos")]
mod metal {
    use std::ffi::{c_char, c_void};
    use std::sync::{Mutex, OnceLock};

    type Id = *mut c_void;
    type Sel = *const c_void;

    /// `MTLResourceStorageModeShared` (`MTLStorageModeShared << 4 = 0`).
    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    /// `MPSDataTypeFloat32 = MPSDataTypeFloatBit (0x1000_0000) | 32`.
    const MPS_DATA_TYPE_FLOAT32: u32 = 0x1000_0020;
    /// `MTLCommandBufferStatusCompleted = 4`.
    const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    #[link(name = "MetalPerformanceShaders", kind = "framework")]
    extern "C" {
        fn MPSSupportsMTLDevice(device: Id) -> bool;
    }

    struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        #[inline]
        fn new() -> Self {
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for AutoreleasePool {
        #[inline]
        fn drop(&mut self) {
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }

    /// RAII guard for a retained Objective-C object created via `alloc`/`init` or `new*`.
    struct OwnedObj {
        ptr: Id,
        sel_release: Sel,
    }

    impl OwnedObj {
        #[inline]
        fn new(ptr: Id, sel_release: Sel) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                Some(Self { ptr, sel_release })
            }
        }
    }

    impl Drop for OwnedObj {
        #[inline]
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
                    f(self.ptr, self.sel_release);
                }
            }
        }
    }

    struct MetalScratch {
        buf_a: (Id, usize),
        buf_b: (Id, usize),
        buf_c: (Id, usize),
    }

    struct MetalContext {
        device: Id,
        queue: Id,
        cls_desc: Id,
        cls_mat: Id,
        cls_mul: Id,
        sel_alloc: Sel,
        sel_release: Sel,
        sel_new_buf: Sel,
        sel_contents: Sel,
        sel_cmd_buf: Sel,
        sel_commit: Sel,
        sel_wait: Sel,
        sel_status: Sel,
        sel_desc: Sel,
        sel_init_mat: Sel,
        sel_init_mul: Sel,
        sel_encode: Sel,
        scratch: Mutex<MetalScratch>,
    }

    // SAFETY: `MTLDevice`, `MTLCommandQueue`, Objective-C classes, and selectors are thread-safe
    // process-lifetime handles, and mutable scratch buffers are serialized behind `Mutex`.
    unsafe impl Send for MetalContext {}
    unsafe impl Sync for MetalContext {}

    impl MetalContext {
        fn init() -> Option<Self> {
            unsafe {
                let _pool = AutoreleasePool::new();
                let sel_release = sel_registerName(c"release".as_ptr());
                let release_raw = |obj: Id| {
                    if !obj.is_null() {
                        let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
                        f(obj, sel_release);
                    }
                };
                let device = MTLCreateSystemDefaultDevice();
                if device.is_null() {
                    return None;
                }
                if !MPSSupportsMTLDevice(device) {
                    release_raw(device);
                    return None;
                }
                let cls_desc = objc_getClass(c"MPSMatrixDescriptor".as_ptr());
                let cls_mat = objc_getClass(c"MPSMatrix".as_ptr());
                let cls_mul = objc_getClass(c"MPSMatrixMultiplication".as_ptr());
                if cls_desc.is_null() || cls_mat.is_null() || cls_mul.is_null() {
                    release_raw(device);
                    return None;
                }
                let sel_new_queue = sel_registerName(c"newCommandQueue".as_ptr());
                let f_queue: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
                let queue = f_queue(device, sel_new_queue);
                if queue.is_null() {
                    release_raw(device);
                    return None;
                }
                Some(Self {
                    device,
                    queue,
                    cls_desc,
                    cls_mat,
                    cls_mul,
                    sel_alloc: sel_registerName(c"alloc".as_ptr()),
                    sel_release,
                    sel_new_buf: sel_registerName(c"newBufferWithLength:options:".as_ptr()),
                    sel_contents: sel_registerName(c"contents".as_ptr()),
                    sel_cmd_buf: sel_registerName(c"commandBuffer".as_ptr()),
                    sel_commit: sel_registerName(c"commit".as_ptr()),
                    sel_wait: sel_registerName(c"waitUntilCompleted".as_ptr()),
                    sel_status: sel_registerName(c"status".as_ptr()),
                    sel_desc: sel_registerName(c"matrixDescriptorWithRows:columns:rowBytes:dataType:".as_ptr()),
                    sel_init_mat: sel_registerName(c"initWithBuffer:descriptor:".as_ptr()),
                    sel_init_mul: sel_registerName(
                        c"initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:".as_ptr(),
                    ),
                    sel_encode: sel_registerName(c"encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:".as_ptr()),
                    scratch: Mutex::new(MetalScratch {
                        buf_a: (std::ptr::null_mut(), 0),
                        buf_b: (std::ptr::null_mut(), 0),
                        buf_c: (std::ptr::null_mut(), 0),
                    }),
                })
            }
        }

        #[inline]
        unsafe fn release(&self, obj: Id) {
            let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
            f(obj, self.sel_release);
        }

        #[inline]
        unsafe fn alloc(&self, cls: Id) -> Id {
            let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            f(cls, self.sel_alloc)
        }

        #[inline]
        unsafe fn ensure_shared_buffer(&self, slot: &mut (Id, usize), bytes: usize) -> Option<Id> {
            if bytes == 0 {
                return None;
            }
            if !slot.0.is_null() && slot.1 >= bytes {
                return Some(slot.0);
            }
            let alloc_bytes = bytes.checked_add(4095).map_or(bytes, |v| v & !4095);
            let f_new: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            let new_buf = f_new(self.device, self.sel_new_buf, alloc_bytes, MTL_RESOURCE_STORAGE_MODE_SHARED);
            if new_buf.is_null() {
                return None;
            }
            if !slot.0.is_null() {
                self.release(slot.0);
            }
            *slot = (new_buf, alloc_bytes);
            Some(new_buf)
        }

        #[inline]
        unsafe fn buffer_contents(&self, buf: Id) -> *mut c_void {
            let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void = std::mem::transmute(objc_msgSend as *const c_void);
            f(buf, self.sel_contents)
        }

        #[inline]
        unsafe fn make_descriptor(&self, rows: usize, cols: usize, row_bytes: usize) -> Id {
            let f: unsafe extern "C" fn(Id, Sel, usize, usize, usize, u32) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            f(self.cls_desc, self.sel_desc, rows, cols, row_bytes, MPS_DATA_TYPE_FLOAT32)
        }

        #[inline]
        unsafe fn make_matrix(&self, buf: Id, desc: Id) -> Option<OwnedObj> {
            let raw = self.alloc(self.cls_mat);
            if raw.is_null() {
                return None;
            }
            let f: unsafe extern "C" fn(Id, Sel, Id, Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            OwnedObj::new(f(raw, self.sel_init_mat, buf, desc), self.sel_release)
        }

        #[inline]
        unsafe fn make_matmul(&self, m: usize, n: usize, k: usize) -> Option<OwnedObj> {
            let raw = self.alloc(self.cls_mul);
            if raw.is_null() {
                return None;
            }
            let f: unsafe extern "C" fn(Id, Sel, Id, bool, bool, usize, usize, usize, f64, f64) -> Id =
                std::mem::transmute(objc_msgSend as *const c_void);
            OwnedObj::new(f(raw, self.sel_init_mul, self.device, false, true, m, n, k, 1.0f64, 0.0f64), self.sel_release)
        }

        #[inline]
        unsafe fn trim_slot(&self, slot: &mut (Id, usize)) {
            if !slot.0.is_null() && slot.1 > super::SCRATCH_KEEP_CAP {
                self.release(slot.0);
                *slot = (std::ptr::null_mut(), 0);
            }
        }

        fn sgemm_nt(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
            let (Some(a_bytes), Some(b_bytes), Some(c_bytes)) =
                (a.len().checked_mul(4), b.len().checked_mul(4), c.len().checked_mul(4))
            else {
                return false;
            };
            let (Some(a_row_bytes), Some(b_row_bytes), Some(c_row_bytes)) =
                (k.checked_mul(4), k.checked_mul(4), n.checked_mul(4))
            else {
                return false;
            };

            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _pool = AutoreleasePool::new();
                let mut run = || -> bool {
                    let Some(buf_a) = self.ensure_shared_buffer(&mut scratch.buf_a, a_bytes) else {
                        return false;
                    };
                    let Some(buf_b) = self.ensure_shared_buffer(&mut scratch.buf_b, b_bytes) else {
                        return false;
                    };
                    let Some(buf_c) = self.ensure_shared_buffer(&mut scratch.buf_c, c_bytes) else {
                        return false;
                    };

                    let ptr_a = self.buffer_contents(buf_a) as *mut f32;
                    let ptr_b = self.buffer_contents(buf_b) as *mut f32;
                    let ptr_c = self.buffer_contents(buf_c) as *mut f32;
                    if ptr_a.is_null() || ptr_b.is_null() || ptr_c.is_null() {
                        return false;
                    }
                    std::ptr::copy_nonoverlapping(a.as_ptr(), ptr_a, a.len());
                    std::ptr::copy_nonoverlapping(b.as_ptr(), ptr_b, b.len());

                    let desc_a = self.make_descriptor(m, k, a_row_bytes);
                    let desc_b = self.make_descriptor(n, k, b_row_bytes);
                    let desc_c = self.make_descriptor(m, n, c_row_bytes);
                    if desc_a.is_null() || desc_b.is_null() || desc_c.is_null() {
                        return false;
                    }

                    let Some(mat_a) = self.make_matrix(buf_a, desc_a) else {
                        return false;
                    };
                    let Some(mat_b) = self.make_matrix(buf_b, desc_b) else {
                        return false;
                    };
                    let Some(mat_c) = self.make_matrix(buf_c, desc_c) else {
                        return false;
                    };
                    let Some(mul) = self.make_matmul(m, n, k) else {
                        return false;
                    };

                    let f_cmd: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
                    let cmd = f_cmd(self.queue, self.sel_cmd_buf);
                    if cmd.is_null() {
                        return false;
                    }

                    let f_encode: unsafe extern "C" fn(Id, Sel, Id, Id, Id, Id) = std::mem::transmute(objc_msgSend as *const c_void);
                    f_encode(mul.ptr, self.sel_encode, cmd, mat_a.ptr, mat_b.ptr, mat_c.ptr);

                    let f_void: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
                    f_void(cmd, self.sel_commit);
                    f_void(cmd, self.sel_wait);

                    let f_status: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc_msgSend as *const c_void);
                    if f_status(cmd, self.sel_status) != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                        return false;
                    }

                    std::ptr::copy_nonoverlapping(ptr_c, c.as_mut_ptr(), c.len());
                    true
                };
                let ok = run();
                // Release oversized (> 64 MiB) transient scratch buffers after use.
                self.trim_slot(&mut scratch.buf_a);
                self.trim_slot(&mut scratch.buf_b);
                self.trim_slot(&mut scratch.buf_c);
                ok
            }
        }
    }

    fn context() -> Option<&'static MetalContext> {
        static CTX: OnceLock<Option<MetalContext>> = OnceLock::new();
        CTX.get_or_init(MetalContext::init).as_ref()
    }

    pub fn is_available() -> bool {
        context().is_some()
    }

    pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
        match context() {
            Some(ctx) => ctx.sgemm_nt(m, n, k, a, b, c),
            None => false,
        }
    }
}

// =================================================================================================
// Linux & Windows: Dynamic Library Loader (`dlopen` / `LoadLibraryA`)
// =================================================================================================

#[cfg(not(target_os = "macos"))]
mod dynlib {
    use std::ffi::{c_char, c_void, CStr};

    #[cfg(unix)]
    extern "C" {
        fn dlopen(name: *const c_char, flags: std::ffi::c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> std::ffi::c_int;
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    /// Open a single dynamic library by name.
    pub unsafe fn open_one(name: &CStr) -> *mut c_void {
        #[cfg(unix)]
        {
            dlopen(name.as_ptr(), 2 /* RTLD_NOW */)
        }
        #[cfg(windows)]
        {
            LoadLibraryA(name.as_ptr())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = name;
            std::ptr::null_mut()
        }
    }

    /// Release a handle opened with [`open_one`].
    pub unsafe fn close(handle: *mut c_void) {
        if handle.is_null() {
            return;
        }
        #[cfg(unix)]
        {
            let _ = dlclose(handle);
        }
        #[cfg(windows)]
        {
            let _ = FreeLibrary(handle);
        }
    }

    /// Resolve a typed function pointer symbol from an open dynamic library handle.
    pub unsafe fn symbol<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        if handle.is_null() {
            return None;
        }
        #[cfg(unix)]
        let ptr = dlsym(handle, name.as_ptr());
        #[cfg(windows)]
        let ptr = GetProcAddress(handle, name.as_ptr());
        #[cfg(not(any(unix, windows)))]
        let ptr: *mut c_void = {
            let _ = name;
            std::ptr::null_mut()
        };
        if ptr.is_null() {
            return None;
        }
        Some(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
    }
}

// =================================================================================================
// Linux & Windows: Dynamic NVIDIA CUDA cuBLAS
// =================================================================================================

#[cfg(not(target_os = "macos"))]
mod cuda {
    use std::ffi::{c_int, c_void, CStr};
    use std::sync::{Mutex, OnceLock};

    use super::dynlib;

    const CUDA_SUCCESS: c_int = 0;
    const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
    const CUBLAS_STATUS_SUCCESS: c_int = 0;
    const CUBLAS_OP_N: c_int = 0;
    const CUBLAS_OP_T: c_int = 1;

    type CudaMallocFn = unsafe extern "system" fn(*mut *mut c_void, usize) -> c_int;
    type CudaMemcpyFn = unsafe extern "system" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
    type CudaFreeFn = unsafe extern "system" fn(*mut c_void) -> c_int;
    type CublasCreateFn = unsafe extern "system" fn(*mut *mut c_void) -> c_int;
    type CublasSgemmFn = unsafe extern "system" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        *const f32,
        *mut f32,
        c_int,
    ) -> c_int;

    struct CudaScratch {
        handle: *mut c_void,
        d_a: (*mut c_void, usize),
        d_b: (*mut c_void, usize),
        d_c: (*mut c_void, usize),
    }

    struct CudaContext {
        cuda_malloc: CudaMallocFn,
        cuda_memcpy: CudaMemcpyFn,
        cuda_free: CudaFreeFn,
        cublas_sgemm: CublasSgemmFn,
        state: Mutex<CudaScratch>,
    }

    // SAFETY: cuBLAS handle and device scratch pointers are exclusively accessed while holding
    // `state: Mutex<CudaScratch>`, and the resolved function pointers are immutable process-wide.
    unsafe impl Send for CudaContext {}
    unsafe impl Sync for CudaContext {}

    impl CudaContext {
        fn init() -> Option<Self> {
            // Always pair matching CUDA major versions so cublas and cudart never mismatch ABIs.
            #[cfg(unix)]
            const PAIRS: &[(u8, &CStr, &CStr)] = &[
                (13, c"libcublas.so.13", c"libcudart.so.13"),
                (12, c"libcublas.so.12", c"libcudart.so.12"),
                (11, c"libcublas.so.11", c"libcudart.so.11"),
                (0, c"libcublas.so", c"libcudart.so"),
            ];

            #[cfg(windows)]
            const PAIRS: &[(u8, &CStr, &CStr)] = &[
                (13, c"cublas64_13.dll", c"cudart64_13.dll"),
                (12, c"cublas64_12.dll", c"cudart64_12.dll"),
                (11, c"cublas64_11.dll", c"cudart64_110.dll"),
            ];

            #[cfg(not(any(unix, windows)))]
            const PAIRS: &[(u8, &CStr, &CStr)] = &[];

            for &(_major, cublas_name, cudart_name) in PAIRS {
                unsafe {
                    let cublas_lib = dynlib::open_one(cublas_name);
                    if cublas_lib.is_null() {
                        continue;
                    }
                    let cudart_lib = dynlib::open_one(cudart_name);
                    if cudart_lib.is_null() {
                        dynlib::close(cublas_lib);
                        continue;
                    }
                    let syms = (
                        dynlib::symbol::<CublasCreateFn>(cublas_lib, c"cublasCreate_v2"),
                        dynlib::symbol::<CublasSgemmFn>(cublas_lib, c"cublasSgemm_v2"),
                        dynlib::symbol::<CudaMallocFn>(cudart_lib, c"cudaMalloc"),
                        dynlib::symbol::<CudaMemcpyFn>(cudart_lib, c"cudaMemcpy"),
                        dynlib::symbol::<CudaFreeFn>(cudart_lib, c"cudaFree"),
                    );
                    let (Some(cublas_create), Some(cublas_sgemm), Some(cuda_malloc), Some(cuda_memcpy), Some(cuda_free)) = syms else {
                        dynlib::close(cudart_lib);
                        dynlib::close(cublas_lib);
                        continue;
                    };
                    let mut handle: *mut c_void = std::ptr::null_mut();
                    if cublas_create(&mut handle) != CUBLAS_STATUS_SUCCESS || handle.is_null() {
                        dynlib::close(cudart_lib);
                        dynlib::close(cublas_lib);
                        continue;
                    }
                    return Some(Self {
                        cuda_malloc,
                        cuda_memcpy,
                        cuda_free,
                        cublas_sgemm,
                        state: Mutex::new(CudaScratch {
                            handle,
                            d_a: (std::ptr::null_mut(), 0),
                            d_b: (std::ptr::null_mut(), 0),
                            d_c: (std::ptr::null_mut(), 0),
                        }),
                    });
                }
            }
            None
        }

        unsafe fn ensure_dev_buf(&self, slot: &mut (*mut c_void, usize), bytes: usize) -> Option<*mut c_void> {
            if bytes == 0 {
                return None;
            }
            if !slot.0.is_null() && slot.1 >= bytes {
                return Some(slot.0);
            }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            if (self.cuda_malloc)(&mut ptr, bytes) != CUDA_SUCCESS || ptr.is_null() {
                return None;
            }
            if !slot.0.is_null() {
                let _ = (self.cuda_free)(slot.0);
            }
            *slot = (ptr, bytes);
            Some(ptr)
        }

        #[inline]
        unsafe fn trim_slot(&self, slot: &mut (*mut c_void, usize)) {
            if !slot.0.is_null() && slot.1 > super::SCRATCH_KEEP_CAP {
                let _ = (self.cuda_free)(slot.0);
                *slot = (std::ptr::null_mut(), 0);
            }
        }

        fn sgemm_nt(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
            if m > c_int::MAX as usize || n > c_int::MAX as usize || k > c_int::MAX as usize {
                return false;
            }
            let (Some(a_bytes), Some(b_bytes), Some(c_bytes)) =
                (a.len().checked_mul(4), b.len().checked_mul(4), c.len().checked_mul(4))
            else {
                return false;
            };

            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let mut run = || -> bool {
                    let Some(d_a) = self.ensure_dev_buf(&mut st.d_a, a_bytes) else {
                        return false;
                    };
                    let Some(d_b) = self.ensure_dev_buf(&mut st.d_b, b_bytes) else {
                        return false;
                    };
                    let Some(d_c) = self.ensure_dev_buf(&mut st.d_c, c_bytes) else {
                        return false;
                    };

                    if (self.cuda_memcpy)(d_a, a.as_ptr() as *const c_void, a_bytes, CUDA_MEMCPY_HOST_TO_DEVICE) != CUDA_SUCCESS {
                        return false;
                    }
                    if (self.cuda_memcpy)(d_b, b.as_ptr() as *const c_void, b_bytes, CUDA_MEMCPY_HOST_TO_DEVICE) != CUDA_SUCCESS {
                        return false;
                    }

                    // Row-major C[m×n] = A[m×k] · B[n×k]ᵀ is equivalent in column-major storage to
                    // C_col[n×m] = B_col[k×n]ᵀ · A_col[k×m], with lda = k, ldb = k, ldc = n.
                    let alpha = 1.0f32;
                    let beta = 0.0f32;
                    let status = (self.cublas_sgemm)(
                        st.handle,
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        n as c_int,
                        m as c_int,
                        k as c_int,
                        &alpha,
                        d_b as *const f32,
                        k as c_int,
                        d_a as *const f32,
                        k as c_int,
                        &beta,
                        d_c as *mut f32,
                        n as c_int,
                    );
                    if status != CUBLAS_STATUS_SUCCESS {
                        return false;
                    }

                    (self.cuda_memcpy)(c.as_mut_ptr() as *mut c_void, d_c as *const c_void, c_bytes, CUDA_MEMCPY_DEVICE_TO_HOST) == CUDA_SUCCESS
                };
                let ok = run();
                // Release oversized (> 64 MiB) VRAM scratch buffers after use.
                self.trim_slot(&mut st.d_a);
                self.trim_slot(&mut st.d_b);
                self.trim_slot(&mut st.d_c);
                ok
            }
        }
    }

    fn context() -> Option<&'static CudaContext> {
        static CTX: OnceLock<Option<CudaContext>> = OnceLock::new();
        CTX.get_or_init(CudaContext::init).as_ref()
    }

    pub fn is_available() -> bool {
        context().is_some()
    }

    pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
        match context() {
            Some(ctx) => ctx.sgemm_nt(m, n, k, a, b, c),
            None => false,
        }
    }
}

// =================================================================================================
// Linux & Windows: Dynamic OpenBLAS / Intel MKL / System CBLAS
// =================================================================================================

#[cfg(not(target_os = "macos"))]
mod blas {
    use std::ffi::{c_int, CStr};
    use std::sync::{Mutex, OnceLock};

    use super::dynlib;

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    type CblasSgemmFn = unsafe extern "C" fn(
        order: c_int,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
    type SetThreadsFn = unsafe extern "C" fn(c_int);
    type GetThreadsFn = unsafe extern "C" fn() -> c_int;
    type MklSetThreadsLocalFn = unsafe extern "C" fn(c_int) -> c_int;

    #[derive(Clone, Copy)]
    struct BlasApi {
        sgemm: CblasSgemmFn,
        openblas_set_threads: Option<SetThreadsFn>,
        openblas_get_threads: Option<GetThreadsFn>,
        mkl_set_threads_local: Option<MklSetThreadsLocalFn>,
    }

    fn load_blas_api() -> Option<BlasApi> {
        #[cfg(unix)]
        const LIBS: &[&CStr] = &[
            c"libopenblas.so.0",
            c"libopenblas.so",
            c"libmkl_rt.so.2",
            c"libmkl_rt.so",
            c"libcblas.so.3",
            c"libcblas.so",
        ];

        #[cfg(windows)]
        const LIBS: &[&CStr] = &[c"libopenblas.dll", c"openblas.dll", c"mkl_rt.2.dll", c"mkl_rt.dll"];

        #[cfg(not(any(unix, windows)))]
        const LIBS: &[&CStr] = &[];

        for &lib_name in LIBS {
            unsafe {
                let handle = dynlib::open_one(lib_name);
                if handle.is_null() {
                    continue;
                }
                if let Some(sgemm) = dynlib::symbol::<CblasSgemmFn>(handle, c"cblas_sgemm") {
                    return Some(BlasApi {
                        sgemm,
                        openblas_set_threads: dynlib::symbol::<SetThreadsFn>(handle, c"openblas_set_num_threads"),
                        openblas_get_threads: dynlib::symbol::<GetThreadsFn>(handle, c"openblas_get_num_threads"),
                        mkl_set_threads_local: dynlib::symbol::<MklSetThreadsLocalFn>(handle, c"MKL_Set_Num_Threads_Local"),
                    });
                }
                dynlib::close(handle);
            }
        }
        None
    }

    fn api() -> Option<BlasApi> {
        static API: OnceLock<Option<BlasApi>> = OnceLock::new();
        *API.get_or_init(load_blas_api)
    }

    pub fn is_available() -> bool {
        api().is_some()
    }

    pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
        if m > c_int::MAX as usize || n > c_int::MAX as usize || k > c_int::MAX as usize {
            return false;
        }
        let Some(api) = api() else {
            return false;
        };
        let in_worker = crate::pool::in_parallel();
        unsafe {
            if in_worker {
                if let Some(mkl_local) = api.mkl_set_threads_local {
                    let prev = mkl_local(1);
                    (api.sgemm)(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        1.0,
                        a.as_ptr(),
                        k as c_int,
                        b.as_ptr(),
                        k as c_int,
                        0.0,
                        c.as_mut_ptr(),
                        n as c_int,
                    );
                    let _ = mkl_local(prev);
                    return true;
                }
                if let Some(set_t) = api.openblas_set_threads {
                    // Prevent N×N OpenBLAS oversubscription when invoked inside parallel workers.
                    static OB_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
                    let _g = OB_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner());
                    let prev = api.openblas_get_threads.map(|f| f());
                    set_t(1);
                    (api.sgemm)(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        1.0,
                        a.as_ptr(),
                        k as c_int,
                        b.as_ptr(),
                        k as c_int,
                        0.0,
                        c.as_mut_ptr(),
                        n as c_int,
                    );
                    if let Some(p) = prev {
                        if p > 0 {
                            set_t(p);
                        }
                    }
                    return true;
                }
            }
            (api.sgemm)(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as c_int,
                n as c_int,
                k as c_int,
                1.0,
                a.as_ptr(),
                k as c_int,
                b.as_ptr(),
                k as c_int,
                0.0,
                c.as_mut_ptr(),
                n as c_int,
            );
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += a[i * k + p] as f64 * b[j * k + p] as f64;
                }
                out[i * n + j] = acc as f32;
            }
        }
        out
    }

    fn fill_pseudo_random(len: usize, mut seed: u64) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = (seed >> 33) as u32;
            v.push((bits % 2000) as f32 / 1000.0 - 1.0);
        }
        v
    }

    #[test]
    fn backend_name_is_non_empty_and_cached() {
        let first = backend_name();
        let second = backend_name();
        println!("modeldive-engine backend_name: {first}");
        assert!(!first.is_empty());
        assert_eq!(first, second);
    }

    #[test]
    fn env_disable_parsing() {
        assert!(!env_disables_gpu(None));
        assert!(!env_disables_gpu(Some(std::ffi::OsStr::new(""))));
        assert!(!env_disables_gpu(Some(std::ffi::OsStr::new("0"))));
        assert!(env_disables_gpu(Some(std::ffi::OsStr::new("1"))));
        assert!(env_disables_gpu(Some(std::ffi::OsStr::new("true"))));
    }

    #[test]
    fn sgemm_nt_rejects_empty_and_short_buffers() {
        let a = vec![1.0f32; 8];
        let b = vec![1.0f32; 8];
        let mut c = vec![0.0f32; 4];
        assert!(!sgemm_nt(0, 2, 4, &a, &b, &mut c));
        assert!(!sgemm_nt(2, 0, 4, &a, &b, &mut c));
        assert!(!sgemm_nt(2, 2, 0, &a, &b, &mut c));
        assert!(!sgemm_nt(4, 4, 4, &a, &b, &mut c));
    }

    #[test]
    fn sgemm_nt_large_matches_scalar_reference() {
        // 32 * 512 * 512 = 8_388_608 >= 8_000_000 (triggers Metal MPS on Apple Silicon and CUDA on Linux/Windows).
        let (m, n, k) = (32, 512, 512);
        let a = fill_pseudo_random(m * k, 0x1234_5678);
        let b = fill_pseudo_random(n * k, 0x9ABC_DEF0);
        let mut c = vec![0.0f32; m * n];
        let handled = sgemm_nt(m, n, k, &a, &b, &mut c);
        #[cfg(target_os = "macos")]
        if gpu_disabled() {
            assert!(!handled, "MODELDIVE_NO_GPU=1 must disable Metal MPS offload");
        } else if metal::is_available() {
            assert!(handled, "expected Metal MPS to handle 32x512x512 GEMM");
        }
        if handled {
            let want = scalar_sgemm_nt(m, n, k, &a, &b);
            let mut max_err = 0.0f32;
            for (got, ref_val) in c.iter().zip(&want) {
                let err = (got - ref_val).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            println!("sgemm_nt(32x512x512) handled=true max_err={max_err:.3e}");
            assert!(max_err <= 1e-3, "accelerated sgemm_nt max error {max_err} exceeded 1e-3");
        } else {
            println!("sgemm_nt(32x512x512) handled=false (fallback)");
        }
    }

    #[test]
    fn sgemm_nt_odd_dimensions_matches_scalar_reference() {
        // Non-power-of-two dimensions: 17 * 513 * 1003 = 8_747_163 >= 8_000_000.
        let (m, n, k) = (17, 513, 1003);
        let a = fill_pseudo_random(m * k, 0xDEAD_BEEF);
        let b = fill_pseudo_random(n * k, 0xCAFE_BABE);
        let mut c = vec![0.0f32; m * n];
        let handled = sgemm_nt(m, n, k, &a, &b, &mut c);
        if handled {
            let want = scalar_sgemm_nt(m, n, k, &a, &b);
            let mut max_err = 0.0f32;
            for (got, ref_val) in c.iter().zip(&want) {
                let err = (got - ref_val).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            println!("sgemm_nt(17x513x1003) handled=true max_err={max_err:.3e}");
            assert!(max_err <= 1e-3, "odd-shape sgemm_nt max error {max_err} exceeded 1e-3");
        }
    }
}
