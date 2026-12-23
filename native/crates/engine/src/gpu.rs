//! Cross-platform GPU and BLAS acceleration for dense matrix multiplication (`C = A · Bᵀ`).
//!
//! Zero external Rust dependencies:
//! - **macOS**: Apple Metal + `MetalPerformanceShaders` (`MPSMatrixMultiplication`) over shared
//!   unified-memory `MTLBuffer`s for f32 products of long batches (see `mps_pays_off`), Accelerate
//!   AMX/BLAS for the rest and on virtualised hosts. Compute kernels that keep weights of any
//!   [`WeightKind`] on the GPU exist too, but the CPU is faster: see [`worth_offloading`].
//! - **Linux & Windows**: runtime dynamic probing (`dlopen` / `LoadLibraryA`) with zero link-time
//!   dependency on GPU or BLAS runtimes:
//!   1. NVIDIA CUDA cuBLAS (`libcublas` + `libcudart`) when `m·n·k >= 2_000_000`.
//!   2. System OpenBLAS / Intel MKL / CBLAS (`cblas_sgemm`).
//!
//! Set `MODELDIVE_NO_GPU=1` to disable GPU offload for deterministic CPU testing.
//!
//! Where a product runs changes its rounding, so the same seed can pick another token once two
//! candidates are nearly level. The CPU kernels for quantised weights also round activations to 8
//! bits for up to 32 tokens and the GPU ones never do, a larger difference. The rules below
//! therefore look only at the machine, the weight type and the shape, never at load or timing: the
//! same run on the same machine and settings gives the same text.

use std::sync::OnceLock;

/// Whether an environment switch is on: set, not empty and not `0`.
fn env_flag(val: Option<&std::ffi::OsStr>) -> bool {
    match val {
        None => false,
        Some(v) => !v.is_empty() && v != "0",
    }
}

/// Whether `MODELDIVE_NO_GPU` disables GPU offload.
/// Cached once via [`OnceLock`] so dispatch and [`backend_name`] always stay in sync.
pub(crate) fn gpu_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| env_flag(std::env::var_os("MODELDIVE_NO_GPU").as_deref()))
}

/// Maximum per-buffer scratch allocation kept cached across calls (64 MiB).
/// Larger transient buffers (e.g. a single `lm_head` prefill) are released right after use so
/// they never permanently pin hundreds of megabytes of unified memory or VRAM.
const SCRATCH_KEEP_CAP: usize = 64 << 20;

/// Human-readable description of the compute backends in use on this machine, the one that does
/// most of the work first.
///
/// Probed once and cached via [`OnceLock`] so repeated queries have zero overhead.
pub fn backend_name() -> &'static str {
    static NAME: OnceLock<&'static str> = OnceLock::new();
    NAME.get_or_init(detect_backend_name)
}

/// Returns `true` when NVIDIA CUDA cuBLAS is loaded and ready for GPU matrix offload.
pub fn cuda_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        false
    }
    #[cfg(not(target_os = "macos"))]
    {
        !gpu_disabled() && cuda::is_available()
    }
}

/// Returns `true` when a Google Cloud TPU (`libtpu.so` / PJRT) or Coral Edge TPU (`libedgetpu`)
/// runtime library is installed and reachable on this machine.
pub fn tpu_runtime_available() -> bool {
    static TPU_RT: OnceLock<bool> = OnceLock::new();
    *TPU_RT.get_or_init(|| {
        if let Ok(p) = std::env::var("TPU_LIBRARY_PATH") {
            if !p.is_empty() && std::path::Path::new(&p).is_file() {
                return true;
            }
        }
        if std::env::var("PJRT_DEVICE").is_ok_and(|v| v.eq_ignore_ascii_case("tpu")) {
            return true;
        }
        #[cfg(target_os = "linux")]
        const CANDIDATES: &[&str] = &[
            "/lib/libtpu.so",
            "/usr/lib/libtpu.so",
            "/usr/local/lib/libtpu.so",
            "/usr/lib/x86_64-linux-gnu/libedgetpu.so.1",
            "/usr/lib/aarch64-linux-gnu/libedgetpu.so.1",
            "/usr/lib/libedgetpu.so.1",
        ];
        #[cfg(target_os = "macos")]
        const CANDIDATES: &[&str] = &[
            "/usr/local/lib/libedgetpu.1.dylib",
            "/opt/homebrew/lib/libedgetpu.1.dylib",
        ];
        #[cfg(target_os = "windows")]
        const CANDIDATES: &[&str] = &[
            "C:\\Windows\\System32\\edgetpu.dll",
            "edgetpu.dll",
        ];
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        const CANDIDATES: &[&str] = &[];
        CANDIDATES.iter().any(|p| std::path::Path::new(p).is_file())
    })
}

/// Returns `true` when a native Neural Engine / NPU runtime framework is available
/// (CoreML / ANE on Apple Silicon macOS, Linux `/dev/accel` NPU drivers, or DirectML on Windows).
pub fn npu_runtime_available() -> bool {
    static NPU_RT: OnceLock<bool> = OnceLock::new();
    *NPU_RT.get_or_init(|| {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            std::path::Path::new("/System/Library/Frameworks/CoreML.framework").exists()
        }
        #[cfg(target_os = "linux")]
        {
            std::path::Path::new("/dev/accel/accel0").exists() || std::path::Path::new("/dev/rknpu").exists()
        }
        #[cfg(target_os = "windows")]
        {
            std::path::Path::new("C:\\Windows\\System32\\DirectML.dll").exists()
        }
        #[cfg(not(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "linux", target_os = "windows")))]
        {
            false
        }
    })
}

/// Returns the installed NVIDIA CUDA driver version `(major, minor)` from `nvcuda.dll` /
/// `libcuda.so.1`, even if the CUDA Toolkit / cuBLAS libraries are not installed yet.
pub fn cuda_driver_version() -> Option<(u32, u32)> {
    #[cfg(target_os = "macos")]
    {
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        cuda::driver_version()
    }
}

#[cfg(target_os = "macos")]
fn detect_backend_name() -> &'static str {
    let has_metal = !gpu_disabled() && metal::is_available();
    #[cfg(target_arch = "aarch64")]
    {
        if has_metal {
            "Accelerate AMX + NEON + Metal MPS (long batches)"
        } else {
            "Accelerate AMX + NEON"
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let avx2_fma = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        match (has_metal, avx2_fma) {
            (true, true) => "Accelerate BLAS + AVX2/FMA + Metal MPS (long batches)",
            (true, false) => "Accelerate BLAS + Metal MPS (long batches)",
            (false, true) => "Accelerate BLAS + AVX2/FMA",
            (false, false) => "Accelerate BLAS",
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        if has_metal {
            "Accelerate BLAS + Metal MPS (long batches)"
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
        let wanted = match PLACEMENT.load(std::sync::atomic::Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => mps_pays_off(m, n, k),
        };
        if wanted && !gpu_disabled() {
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

/// Whether an f32 product is faster on MPS although its weights are copied to the GPU for the call:
/// a long batch on a large matrix, with every buffer small enough to be kept between calls (new
/// ones cost more than the product). Measured on an M4 Pro against Accelerate: 0.9 to 1.9 times the
/// speed inside this rule, 0.1 to 0.7 at up to 128 tokens (`examples/gpu_placement.rs uploads`).
#[cfg(target_os = "macos")]
fn mps_pays_off(m: usize, n: usize, k: usize) -> bool {
    let kept = |a: usize, b: usize| a.saturating_mul(b).saturating_mul(4) <= SCRATCH_KEEP_CAP;
    m >= 512 && n.saturating_mul(k) >= 2_000_000 && kept(m, k) && kept(n, k) && kept(m, n)
}

/// Weight storage layout for persistent GPU matmul/matvec dispatch (no per-call weight upload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightKind {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
}

impl WeightKind {
    /// The kind of a ggml tensor type, when a kernel exists for it.
    pub fn from_ggml(type_id: u32) -> Option<WeightKind> {
        Some(match type_id {
            0 => WeightKind::F32,
            1 => WeightKind::F16,
            2 => WeightKind::Q4_0,
            8 => WeightKind::Q8_0,
            10 => WeightKind::Q2K,
            11 => WeightKind::Q3K,
            12 => WeightKind::Q4K,
            13 => WeightKind::Q5K,
            14 => WeightKind::Q6K,
            23 => WeightKind::Iq4Xs,
            30 => WeightKind::BF16,
            _ => return None,
        })
    }

    /// Bytes of one row of `k` weights, or None when `k` does not fill whole blocks.
    pub fn row_bytes(self, k: usize) -> Option<usize> {
        let (per, bytes) = match self {
            WeightKind::F32 => (1, 4),
            WeightKind::F16 | WeightKind::BF16 => (1, 2),
            WeightKind::Q8_0 => (32, 34),
            WeightKind::Q4_0 => (32, 18),
            WeightKind::Q2K => (256, 84),
            WeightKind::Q3K => (256, 110),
            WeightKind::Q4K => (256, 144),
            WeightKind::Q5K => (256, 176),
            WeightKind::Q6K => (256, 210),
            WeightKind::Iq4Xs => (256, 136),
        };
        k.is_multiple_of(per).then(|| (k / per).checked_mul(bytes)).flatten()
    }
}

/// Where products on uploaded weights run.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// By the measured rule in [`worth_offloading`].
    Auto,
    /// Never on uploaded weights.
    Cpu,
    /// Wherever a kernel exists.
    Gpu,
}

static PLACEMENT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Override the placement for the whole process (tests and `examples/gpu_placement.rs`).
#[doc(hidden)]
pub fn set_placement(p: Placement) {
    PLACEMENT.store(p as u8, std::sync::atomic::Ordering::SeqCst);
}

/// Whether this product should run on weights uploaded to the GPU.
///
/// - CUDA: large f32 matrices.
/// - Metal: nowhere, unless `MODELDIVE_METAL_WEIGHTS=1` asks for it. The kernels are correct, but
///   each product is its own command buffer that the CPU waits for, and whole models run slower
///   that way than on NEON / AMX. Measured on an M4 Pro (busy machine, runs interleaved,
///   Qwen2.5-1.5B, tokens per second CPU / Metal): Q4_K_M prefill 182 / 86, decode 24 / 19; Q6_K
///   156 / 103, 16 / 12; IQ4_XS 138 / 88, 17 / 11; F16 decode 10.7 / 4.5. It would also hold a
///   second copy of the weights. `examples/gpu_placement.rs` repeats the comparison.
pub fn worth_offloading(kind: WeightKind, rows: usize, cols: usize) -> bool {
    match PLACEMENT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ if cfg!(target_os = "macos") => rows.saturating_mul(cols) >= 131_072 && metal_weights_wanted(),
        _ => kind == WeightKind::F32 && rows.saturating_mul(cols) >= 131_072,
    }
}

fn metal_weights_wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| env_flag(std::env::var_os("MODELDIVE_METAL_WEIGHTS").as_deref()))
}

/// Opaque handle to a weight matrix kept resident on the GPU and freed on `Drop`.
pub struct ResidentWeights {
    #[cfg(target_os = "macos")]
    inner: metal::ResidentBuf,
    #[cfg(not(target_os = "macos"))]
    inner: cuda::ResidentBuf,
}

/// Upload a weight tensor once to persistent GPU memory (capped at 4 GiB total resident budget).
pub fn upload_weights(bytes: &[u8], kind: WeightKind) -> Option<ResidentWeights> {
    if gpu_disabled() || bytes.is_empty() {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        metal::upload_weights(bytes, kind).map(|inner| ResidentWeights { inner })
    }
    #[cfg(not(target_os = "macos"))]
    {
        cuda::upload_weights(bytes, kind).map(|inner| ResidentWeights { inner })
    }
}

/// Compute `C[m, n] = A[m, k] · W[n, k]ᵀ` directly on persistent GPU weights (supports both
/// single-token decode `m = 1` and multi-token prefill `m > 1`).
pub fn matmul_resident(m: usize, n: usize, k: usize, a: &[f32], w: &ResidentWeights, c: &mut [f32]) -> bool {
    if gpu_disabled() || m == 0 || n == 0 || k == 0 {
        return false;
    }
    let (Some(a_req), Some(c_req)) = (m.checked_mul(k), m.checked_mul(n)) else {
        return false;
    };
    if a.len() < a_req || c.len() < c_req {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        metal::matmul_resident(m, n, k, &a[..a_req], &w.inner, &mut c[..c_req])
    }
    #[cfg(not(target_os = "macos"))]
    {
        cuda::matmul_resident(m, n, k, &a[..a_req], &w.inner, &mut c[..c_req])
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
            // Release the old buffer first so resizing never peaks at 2× unified memory.
            if !slot.0.is_null() {
                self.release(slot.0);
                *slot = (std::ptr::null_mut(), 0);
            }
            let alloc_bytes = bytes.checked_add(4095).map_or(bytes, |v| v & !4095);
            let f_new: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            let new_buf = f_new(self.device, self.sel_new_buf, alloc_bytes, MTL_RESOURCE_STORAGE_MODE_SHARED);
            if new_buf.is_null() {
                return None;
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

    // ---------------------------------------------------------------------------------------------
    // Persistent Metal resident weight buffers + fused simdgroup compute kernels (F32/F16/BF16/Q8_0/Q4_0)
    // ---------------------------------------------------------------------------------------------

    use std::sync::atomic::{AtomicUsize, Ordering};
    use super::WeightKind;

    /// Cap total persistent resident Metal weight memory at 4 GiB so multi-model sessions don't OOM.
    const MAX_RESIDENT_BYTES: usize = 4 * 1024 * 1024 * 1024;
    static RESIDENT_BYTES: AtomicUsize = AtomicUsize::new(0);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MtlSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    const MSL_KERNELS: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Little-endian IEEE half at any byte offset. `ushort | ushort` promotes to `int`, which
// `as_type<half>` rejects, so the result is narrowed first.
inline half half_le(device const uchar* p) {
    return as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8u)));
}

kernel void mv_f32(
    device const float* a [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    device const float* ax = a + row_a * k;
    device const float* wx = w + row_w * k;
    float sum = 0.0f;
    for (uint i = tid; i < k; i += 32u) {
        sum += ax[i] * wx[i];
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_f16(
    device const float* a [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    device const float* ax = a + row_a * k;
    device const half* wx = w + row_w * k;
    float sum = 0.0f;
    for (uint i = tid; i < k; i += 32u) {
        sum += ax[i] * float(wx[i]);
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_bf16(
    device const float* a [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    device const float* ax = a + row_a * k;
    device const ushort* wx = w + row_w * k;
    float sum = 0.0f;
    for (uint i = tid; i < k; i += 32u) {
        float wv = as_type<float>(uint(wx[i]) << 16u);
        sum += ax[i] * wv;
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_q8_0(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 5u;
    device const float* ax = a + row_a * k;
    float sum = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint off = (row_w * nb + b) * 34u;
        half d = half_le(w + off);
        char q = as_type<char>(w[off + 2u + tid]);
        sum += ax[(b << 5u) + tid] * (float(d) * float(q));
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_q4_0(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 5u;
    device const float* ax = a + row_a * k;
    float sum = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint off = (row_w * nb + b) * 18u;
        half d = half_le(w + off);
        uchar bv = w[off + 2u + (tid & 15u)];
        int q = (tid < 16u) ? (int(bv & 0x0Fu) - 8) : (int(bv >> 4u) - 8);
        sum += ax[(b << 5u) + tid] * (float(d) * float(q));
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

inline void scale_min_k4(uint j, device const uchar* sc, thread float& out_s, thread float& out_m) {
    if (j < 4u) {
        out_s = float(sc[j] & 63u);
        out_m = float(sc[j + 4u] & 63u);
    } else {
        out_s = float((sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6u) << 4u));
        out_m = float((sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u));
    }
}

kernel void mv_q4_k(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 8u;
    device const float* ax = a + row_a * k;
    float sum = 0.0f;
    for (uint bi = 0u; bi < nb; ++bi) {
        device const uchar* blk = w + (row_w * nb + bi) * 144u;
        float d = float(half_le(blk + 0));
        float dmin = float(half_le(blk + 2));
        device const uchar* scales = blk + 4u;
        device const uchar* qs = blk + 16u;
        for (uint step = 0u; step < 4u; ++step) {
            uchar qv = qs[step * 32u + tid];
            float lo = float(qv & 0x0Fu);
            float hi = float(qv >> 4u);
            float sc1, m1, sc2, m2;
            scale_min_k4(step * 2u, scales, sc1, m1);
            scale_min_k4(step * 2u + 1u, scales, sc2, m2);
            uint base = bi * 256u + step * 64u;
            sum += ax[base + tid] * (d * sc1 * lo - dmin * m1);
            sum += ax[base + 32u + tid] * (d * sc2 * hi - dmin * m2);
        }
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_q5_k(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 8u;
    device const float* ax = a + row_a * k;
    float sum = 0.0f;
    for (uint bi = 0u; bi < nb; ++bi) {
        device const uchar* blk = w + (row_w * nb + bi) * 176u;
        float d = float(half_le(blk + 0));
        float dmin = float(half_le(blk + 2));
        device const uchar* scales = blk + 4u;
        device const uchar* qh = blk + 16u;
        device const uchar* qs = blk + 48u;
        uchar qhb = qh[tid];
        uint u1 = 1u;
        uint u2 = 2u;
        for (uint step = 0u; step < 4u; ++step) {
            uchar qv = qs[step * 32u + tid];
            float lo = float((qv & 0x0Fu) + ((qhb & u1) != 0u ? 16u : 0u));
            float hi = float((qv >> 4u) + ((qhb & u2) != 0u ? 16u : 0u));
            float sc1, m1, sc2, m2;
            scale_min_k4(step * 2u, scales, sc1, m1);
            scale_min_k4(step * 2u + 1u, scales, sc2, m2);
            uint base = bi * 256u + step * 64u;
            sum += ax[base + tid] * (d * sc1 * lo - dmin * m1);
            sum += ax[base + 32u + tid] * (d * sc2 * hi - dmin * m2);
            u1 <<= 2u;
            u2 <<= 2u;
        }
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_q6_k(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 8u;
    device const float* ax = a + row_a * k;
    uint is_hi16 = tid >> 4u;
    float sum = 0.0f;
    for (uint bi = 0u; bi < nb; ++bi) {
        device const uchar* blk = w + (row_w * nb + bi) * 210u;
        float d = float(half_le(blk + 208));
        for (uint h = 0u; h < 2u; ++h) {
            device const uchar* ql = blk + h * 64u;
            device const uchar* qh = blk + 128u + h * 32u;
            device const uchar* sc = blk + 192u + h * 8u;
            uchar qhb = qh[tid];
            int q1 = int((ql[tid] & 0x0Fu) | ((qhb & 3u) << 4u)) - 32;
            int q2 = int((ql[tid + 32u] & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32;
            int q3 = int((ql[tid] >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
            int q4 = int((ql[tid + 32u] >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
            float s1 = float(as_type<char>(sc[0u + is_hi16]));
            float s2 = float(as_type<char>(sc[2u + is_hi16]));
            float s3 = float(as_type<char>(sc[4u + is_hi16]));
            float s4 = float(as_type<char>(sc[6u + is_hi16]));
            uint base = bi * 256u + h * 128u;
            sum += d * (
                s1 * float(q1) * ax[base + tid] +
                s2 * float(q2) * ax[base + 32u + tid] +
                s3 * float(q3) * ax[base + 64u + tid] +
                s4 * float(q4) * ax[base + 96u + tid]
            );
        }
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_q2_k(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 8u;
    device const float* ax = a + row_a * k;
    uint half_blk = tid >> 4u;
    float sum = 0.0f;
    for (uint bi = 0u; bi < nb; ++bi) {
        device const uchar* blk = w + (row_w * nb + bi) * 84u;
        device const uchar* scales = blk;
        device const uchar* qs = blk + 16u;
        float d = float(half_le(blk + 80));
        float dmin = float(half_le(blk + 82));
        for (uint g = 0u; g < 2u; ++g) {
            uchar qv = qs[g * 32u + tid];
            for (uint s = 0u; s < 4u; ++s) {
                uchar sc = scales[g * 8u + s * 2u + half_blk];
                float dl = d * float(sc & 0x0Fu);
                float ml = dmin * float(sc >> 4u);
                float q_val = float((qv >> (s * 2u)) & 3u);
                sum += ax[bi * 256u + g * 128u + s * 32u + tid] * (dl * q_val - ml);
            }
        }
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

kernel void mv_q3_k(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 8u;
    device const float* ax = a + row_a * k;
    uint half_blk = tid >> 4u;
    float sum = 0.0f;
    for (uint bi = 0u; bi < nb; ++bi) {
        device const uchar* blk = w + (row_w * nb + bi) * 110u;
        device const uchar* hmask = blk;
        device const uchar* qs = blk + 32u;
        device const uchar* raw = blk + 96u;
        float d_all = float(half_le(blk + 108));
        uint a0 = uint(raw[0]) | (uint(raw[1]) << 8u) | (uint(raw[2]) << 16u) | (uint(raw[3]) << 24u);
        uint a1 = uint(raw[4]) | (uint(raw[5]) << 8u) | (uint(raw[6]) << 16u) | (uint(raw[7]) << 24u);
        uint a2 = uint(raw[8]) | (uint(raw[9]) << 8u) | (uint(raw[10]) << 16u) | (uint(raw[11]) << 24u);
        uint kmask1 = 0x03030303u;
        uint kmask2 = 0x0f0f0f0fu;
        uint aux0 = (a0 & kmask2) | ((a2 & kmask1) << 4u);
        uint aux1 = (a1 & kmask2) | (((a2 >> 2u) & kmask1) << 4u);
        uint aux2 = ((a0 >> 4u) & kmask2) | (((a2 >> 4u) & kmask1) << 4u);
        uint aux3 = ((a1 >> 4u) & kmask2) | (((a2 >> 6u) & kmask1) << 4u);
        uchar hm = hmask[tid];
        uint m = 1u;
        for (uint g = 0u; g < 2u; ++g) {
            uchar qv = qs[g * 32u + tid];
            for (uint s = 0u; s < 4u; ++s) {
                uint is = g * 8u + s * 2u + half_blk;
                uint word = (is < 4u) ? aux0 : (is < 8u) ? aux1 : (is < 12u) ? aux2 : aux3;
                int sc = int((word >> ((is & 3u) * 8u)) & 0xFFu) - 32;
                int low = int((qv >> (s * 2u)) & 3u);
                int high = ((hm & m) != 0u) ? 0 : 4;
                sum += ax[bi * 256u + g * 128u + s * 32u + tid] * (d_all * float(sc) * float(low - high));
                m <<= 1u;
            }
        }
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}

constant char IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

kernel void mv_iq4_xs(
    device const float* a [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row_w = tgid.x;
    uint row_a = tgid.y;
    uint n = dims[1];
    uint k = dims[2];
    uint nb = k >> 8u;
    device const float* ax = a + row_a * k;
    uint l = tid & 15u;
    bool hi = tid >= 16u;
    float sum = 0.0f;
    for (uint bi = 0u; bi < nb; ++bi) {
        device const uchar* blk = w + (row_w * nb + bi) * 136u;
        float d = float(half_le(blk + 0));
        ushort scales_h = ushort(blk[2]) | (ushort(blk[3]) << 8u);
        device const uchar* scales_l = blk + 4u;
        device const uchar* qs = blk + 8u;
        for (uint ib = 0u; ib < 8u; ++ib) {
            int ls = int((scales_l[ib >> 1u] >> (4u * (ib & 1u))) & 0x0Fu)
                   | (int((scales_h >> (2u * ib)) & 3u) << 4);
            float dl = d * float(ls - 32);
            uchar qv = qs[ib * 16u + l];
            uint nib = hi ? (qv >> 4u) : (qv & 0x0Fu);
            sum += ax[bi * 256u + ib * 32u + tid] * (float(IQ4NL[nib]) * dl);
        }
    }
    sum = simd_sum(sum);
    if (tid == 0u) c[row_a * n + row_w] = sum;
}
"#;

    /// Threads per group, and the SIMD group width the kernels need.
    const SIMD_WIDTH: usize = 32;

    /// One kernel per [`WeightKind`], in its order.
    const KERNEL_NAMES: [&std::ffi::CStr; 11] =
        [c"mv_f32", c"mv_f16", c"mv_bf16", c"mv_q8_0", c"mv_q4_0", c"mv_q2_k", c"mv_q3_k", c"mv_q4_k", c"mv_q5_k", c"mv_q6_k", c"mv_iq4_xs"];

    struct ComputePipelines {
        kernels: [Id; KERNEL_NAMES.len()],
        sel_compute_enc: Sel,
        sel_set_pso: Sel,
        sel_set_buf: Sel,
        sel_set_bytes: Sel,
        sel_dispatch: Sel,
        sel_end_enc: Sel,
    }
    unsafe impl Send for ComputePipelines {}
    unsafe impl Sync for ComputePipelines {}

    /// `NSError.localizedDescription`, or a stand-in when there is none.
    unsafe fn error_text(err: Id) -> String {
        if err.is_null() {
            return "no error given".into();
        }
        let f_id: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
        let text = f_id(err, sel_registerName(c"localizedDescription".as_ptr()));
        if text.is_null() {
            return "no error given".into();
        }
        let f_utf8: unsafe extern "C" fn(Id, Sel) -> *const c_char = std::mem::transmute(objc_msgSend as *const c_void);
        let chars = f_utf8(text, sel_registerName(c"UTF8String".as_ptr()));
        if chars.is_null() {
            return "no error given".into();
        }
        std::ffi::CStr::from_ptr(chars).to_string_lossy().into_owned()
    }

    /// The compiled kernels, or why there are none. A failure is reported once on stderr and
    /// leaves the CPU path in charge.
    fn compiled() -> &'static Result<ComputePipelines, String> {
        static PIPES: OnceLock<Result<ComputePipelines, String>> = OnceLock::new();
        PIPES.get_or_init(|| {
            let Some(ctx) = context() else { return Err(NO_DEVICE.into()) };
            let built = build_pipelines(ctx);
            if let Err(e) = &built {
                eprintln!("ModelDive: the Metal weight kernels are off, the CPU does that work: {e}");
            }
            built
        })
    }

    fn pipelines() -> Option<&'static ComputePipelines> {
        compiled().as_ref().ok()
    }

    /// Why the kernels cannot run: no device, a GPU they do not fit, or a compile error.
    #[cfg(test)]
    pub fn kernel_error() -> Option<&'static str> {
        compiled().as_ref().err().map(String::as_str)
    }

    pub const NO_DEVICE: &str = "no Metal device";

    fn build_pipelines(ctx: &MetalContext) -> Result<ComputePipelines, String> {
        unsafe {
            let _pool = AutoreleasePool::new();
            let ns_str_cls = objc_getClass(c"NSString".as_ptr());
            if ns_str_cls.is_null() {
                return Err("NSString is missing".into());
            }
            let sel_str_utf8 = sel_registerName(c"stringWithUTF8String:".as_ptr());
            let f_str: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            let src_c = std::ffi::CString::new(MSL_KERNELS).map_err(|e| e.to_string())?;
            let ns_src = f_str(ns_str_cls, sel_str_utf8, src_c.as_ptr());
            if ns_src.is_null() {
                return Err("the kernel source is not a string".into());
            }
            let sel_new_lib = sel_registerName(c"newLibraryWithSource:options:error:".as_ptr());
            let mut err: Id = std::ptr::null_mut();
            let f_lib: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            let lib = OwnedObj::new(f_lib(ctx.device, sel_new_lib, ns_src, std::ptr::null_mut(), &mut err), ctx.sel_release)
                .ok_or_else(|| format!("compile error: {}", error_text(err)))?;

            let sel_new_fn = sel_registerName(c"newFunctionWithName:".as_ptr());
            let sel_new_pso = sel_registerName(c"newComputePipelineStateWithFunction:error:".as_ptr());
            let f_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            let f_pso: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);

            let sel_width = sel_registerName(c"threadExecutionWidth".as_ptr());
            let f_width: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc_msgSend as *const c_void);
            let mut built: Vec<OwnedObj> = Vec::new();
            for name in KERNEL_NAMES {
                let ns_name = f_str(ns_str_cls, sel_str_utf8, name.as_ptr());
                let func = OwnedObj::new(f_fn(lib.ptr, sel_new_fn, ns_name), ctx.sel_release).ok_or_else(|| format!("no function {name:?}"))?;
                let mut perr: Id = std::ptr::null_mut();
                let pso = OwnedObj::new(f_pso(ctx.device, sel_new_pso, func.ptr, &mut perr), ctx.sel_release)
                    .ok_or_else(|| format!("{name:?}: {}", error_text(perr)))?;
                // Each kernel adds up one 32-thread group with a single `simd_sum`: on a GPU
                // whose SIMD groups are narrower that would drop most of the row.
                let width = f_width(pso.ptr, sel_width);
                if width != SIMD_WIDTH {
                    return Err(format!("this GPU runs {name:?} in SIMD groups of {width}, the kernels need {SIMD_WIDTH}"));
                }
                built.push(pso);
            }
            let mut ids = [std::ptr::null_mut(); KERNEL_NAMES.len()];
            for (slot, o) in ids.iter_mut().zip(built) {
                // Kept for the life of the process.
                *slot = o.ptr;
                std::mem::forget(o);
            }

            Ok(ComputePipelines {
                kernels: ids,
                sel_compute_enc: sel_registerName(c"computeCommandEncoder".as_ptr()),
                sel_set_pso: sel_registerName(c"setComputePipelineState:".as_ptr()),
                sel_set_buf: sel_registerName(c"setBuffer:offset:atIndex:".as_ptr()),
                sel_set_bytes: sel_registerName(c"setBytes:length:atIndex:".as_ptr()),
                sel_dispatch: sel_registerName(c"dispatchThreadgroups:threadsPerThreadgroup:".as_ptr()),
                sel_end_enc: sel_registerName(c"endEncoding".as_ptr()),
            })
        }
    }

    pub struct ResidentBuf {
        buf: Id,
        /// Bytes allocated (counted against the budget) and bytes of weights in them.
        bytes: usize,
        len: usize,
        kind: WeightKind,
        sel_release: Sel,
    }
    unsafe impl Send for ResidentBuf {}
    unsafe impl Sync for ResidentBuf {}

    impl Drop for ResidentBuf {
        fn drop(&mut self) {
            if !self.buf.is_null() {
                RESIDENT_BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
                unsafe {
                    let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);
                    f(self.buf, self.sel_release);
                }
            }
        }
    }

    pub fn upload_weights(bytes: &[u8], kind: WeightKind) -> Option<ResidentBuf> {
        let ctx = context()?;
        let _ = pipelines()?;
        let len = bytes.len();
        if len == 0 {
            return None;
        }
        let alloc_bytes = len.checked_add(4095).map_or(len, |v| v & !4095);
        let prev = RESIDENT_BYTES.fetch_add(alloc_bytes, Ordering::Relaxed);
        if prev.saturating_add(alloc_bytes) > MAX_RESIDENT_BYTES {
            RESIDENT_BYTES.fetch_sub(alloc_bytes, Ordering::Relaxed);
            return None;
        }
        unsafe {
            let _pool = AutoreleasePool::new();
            let f_new: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            let buf = f_new(ctx.device, ctx.sel_new_buf, alloc_bytes, MTL_RESOURCE_STORAGE_MODE_SHARED);
            if buf.is_null() {
                RESIDENT_BYTES.fetch_sub(alloc_bytes, Ordering::Relaxed);
                return None;
            }
            let ptr = ctx.buffer_contents(buf) as *mut u8;
            if ptr.is_null() {
                ctx.release(buf);
                RESIDENT_BYTES.fetch_sub(alloc_bytes, Ordering::Relaxed);
                return None;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, len);
            Some(ResidentBuf { buf, bytes: alloc_bytes, len, kind, sel_release: ctx.sel_release })
        }
    }

    pub fn matmul_resident(m: usize, n: usize, k: usize, a: &[f32], w: &ResidentBuf, c: &mut [f32]) -> bool {
        let Some(ctx) = context() else { return false };
        let Some(pipes) = pipelines() else { return false };
        // The matrix must be the one uploaded, and every index must fit the kernels' 32-bit maths.
        if w.kind.row_bytes(k).and_then(|b| b.checked_mul(n)) != Some(w.len) {
            return false;
        }
        if [m, n, k].iter().any(|&v| v > u32::MAX as usize) || a.len() > u32::MAX as usize || c.len() > u32::MAX as usize || w.len > u32::MAX as usize {
            return false;
        }
        let (Some(a_bytes), Some(c_bytes)) = (a.len().checked_mul(4), c.len().checked_mul(4)) else {
            return false;
        };
        let pso = pipes.kernels[w.kind as usize];
        let mut scratch = ctx.scratch.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _pool = AutoreleasePool::new();
            let mut run = || -> bool {
                let Some(buf_a) = ctx.ensure_shared_buffer(&mut scratch.buf_a, a_bytes) else { return false };
                let Some(buf_c) = ctx.ensure_shared_buffer(&mut scratch.buf_c, c_bytes) else { return false };
                let ptr_a = ctx.buffer_contents(buf_a) as *mut f32;
                let ptr_c = ctx.buffer_contents(buf_c) as *mut f32;
                if ptr_a.is_null() || ptr_c.is_null() {
                    return false;
                }
                std::ptr::copy_nonoverlapping(a.as_ptr(), ptr_a, a.len());

                let f_cmd: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
                let cmd = f_cmd(ctx.queue, ctx.sel_cmd_buf);
                if cmd.is_null() {
                    return false;
                }
                let enc = f_cmd(cmd, pipes.sel_compute_enc);
                if enc.is_null() {
                    return false;
                }
                let f_set_pso: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc_msgSend as *const c_void);
                let f_set_buf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) = std::mem::transmute(objc_msgSend as *const c_void);
                let f_set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) = std::mem::transmute(objc_msgSend as *const c_void);
                let f_dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) = std::mem::transmute(objc_msgSend as *const c_void);
                let f_void: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const c_void);

                let dims: [u32; 4] = [m as u32, n as u32, k as u32, 0];
                f_set_pso(enc, pipes.sel_set_pso, pso);
                f_set_buf(enc, pipes.sel_set_buf, buf_a, 0, 0);
                f_set_buf(enc, pipes.sel_set_buf, w.buf, 0, 1);
                f_set_buf(enc, pipes.sel_set_buf, buf_c, 0, 2);
                f_set_bytes(enc, pipes.sel_set_bytes, dims.as_ptr() as *const c_void, 16, 3);
                f_dispatch(enc, pipes.sel_dispatch, MtlSize { width: n, height: m, depth: 1 }, MtlSize { width: SIMD_WIDTH, height: 1, depth: 1 });
                f_void(enc, pipes.sel_end_enc);
                f_void(cmd, ctx.sel_commit);
                f_void(cmd, ctx.sel_wait);

                let f_status: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc_msgSend as *const c_void);
                if f_status(cmd, ctx.sel_status) != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                    return false;
                }
                std::ptr::copy_nonoverlapping(ptr_c, c.as_mut_ptr(), c.len());
                true
            };
            let ok = run();
            ctx.trim_slot(&mut scratch.buf_a);
            ctx.trim_slot(&mut scratch.buf_c);
            ok
        }
    }
}

// =================================================================================================
// Linux & Windows: Dynamic Library Loader (`dlopen` / `LoadLibraryExW`)
// =================================================================================================

#[cfg(not(target_os = "macos"))]
mod dynlib {
    use std::ffi::{c_char, c_void, CStr};
    use std::path::{Path, PathBuf};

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
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    /// Open a single dynamic library by name using the OS default search path.
    pub unsafe fn open_one(name: &CStr) -> *mut c_void {
        open_one_flags(name, false)
    }

    pub unsafe fn open_one_flags(name: &CStr, global: bool) -> *mut c_void {
        #[cfg(unix)]
        {
            let flags = if global { 2 | 0x100 } else { 2 };
            dlopen(name.as_ptr(), flags)
        }
        #[cfg(windows)]
        {
            let _ = global;
            LoadLibraryA(name.as_ptr())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (name, global);
            std::ptr::null_mut()
        }
    }

    /// Open a dynamic library from an explicit filesystem path.
    ///
    /// On Windows this uses `LoadLibraryExW` with `LOAD_WITH_ALTERED_SEARCH_PATH` so sibling
    /// dependencies (like `cublasLt64_12.dll` next to `cublas64_12.dll`) resolve automatically
    /// even when the CUDA directory is not on `%PATH%`, and supports Unicode paths.
    /// On Unix, setting `global = true` loads with `RTLD_GLOBAL` so dependent libraries (such as
    /// `libcublas.so.*` needing `libcublasLt.so.*`) resolve preloaded siblings without
    /// `LD_LIBRARY_PATH`.
    pub unsafe fn open_path(path: &Path, global: bool) -> *mut c_void {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let Ok(cpath) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
                return std::ptr::null_mut();
            };
            // On Linux glibc/musl: RTLD_NOW = 2, RTLD_GLOBAL = 0x100.
            let flags = if global { 2 | 0x100 } else { 2 };
            dlopen(cpath.as_ptr(), flags)
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let _ = global;
            const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
            let h = LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
            if !h.is_null() {
                h
            } else {
                LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0)
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (path, global);
            std::ptr::null_mut()
        }
    }

    /// Open a library either by bare name (OS search path) or from any directory in `dirs`.
    /// Returns `(handle, Some(dir))` when loaded from an explicit directory, or `(handle, None)`
    /// when resolved via the OS search path.
    pub unsafe fn open_in_dirs(name: &CStr, dirs: &[PathBuf], global: bool) -> (*mut c_void, Option<PathBuf>) {
        let h = open_one_flags(name, global);
        if !h.is_null() {
            return (h, None);
        }
        let Ok(fname) = name.to_str() else {
            return (std::ptr::null_mut(), None);
        };
        for dir in dirs {
            let full = dir.join(fname);
            if full.is_file() {
                let h = open_path(&full, global);
                if !h.is_null() {
                    return (h, Some(dir.clone()));
                }
            }
        }
        (std::ptr::null_mut(), None)
    }

    /// Release a handle opened with [`open_one`] or [`open_path`].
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
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    use super::dynlib;

    const CUDA_SUCCESS: c_int = 0;
    const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
    const CUBLAS_STATUS_SUCCESS: c_int = 0;
    const CUBLAS_OP_N: c_int = 0;
    const CUBLAS_OP_T: c_int = 1;

    type CudaGetDeviceCountFn = unsafe extern "system" fn(*mut c_int) -> c_int;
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

    /// Parse a `(major, minor)` version tuple from strings like `"v12.10"`, `"cuda-12.6"`, `"CUDA_PATH_V12_8"`.
    fn parse_cuda_version(s: &str) -> (u32, u32) {
        let mut nums = s.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).filter_map(|t| t.parse::<u32>().ok());
        (nums.next().unwrap_or(0), nums.next().unwrap_or(0))
    }

    /// Collect candidate directories where NVIDIA CUDA runtime / cuBLAS shared libraries live on
    /// real Windows and Linux machines — including CUDA Toolkit installs (v11–v13), `CUDA_PATH` /
    /// `CUDA_HOME`, Ollama's bundled CUDA runtimes, Conda / Python venv NVIDIA packages, and
    /// distro / NixOS library paths.
    fn cuda_search_dirs() -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let mut push_dir = |p: PathBuf| {
            if p.is_dir() && !dirs.iter().any(|existing| existing == &p) {
                dirs.push(p);
            }
        };

        // 1. Next to our own executable (bundled or user-dropped DLLs / .so files).
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                push_dir(parent.to_path_buf());
                push_dir(parent.join("cuda"));
            }
        }

        // 2. Explicit CUDA environment variables (`CUDA_PATH`, `CUDA_HOME`, `CUDA_PATH_V12_6`, ...).
        let mut env_roots: Vec<(String, PathBuf)> = Vec::new();
        for (k, v) in std::env::vars_os() {
            let ks = k.to_string_lossy();
            if ks == "CUDA_PATH" || ks == "CUDA_HOME" || ks.starts_with("CUDA_PATH_V") {
                env_roots.push((ks.into_owned(), PathBuf::from(v)));
            }
        }
        // Sort newest numeric versioned CUDA_PATH_V* first, with plain CUDA_PATH/CUDA_HOME at the top.
        env_roots.sort_by(|a, b| {
            let a_plain = a.0 == "CUDA_PATH" || a.0 == "CUDA_HOME";
            let b_plain = b.0 == "CUDA_PATH" || b.0 == "CUDA_HOME";
            b_plain.cmp(&a_plain).then_with(|| parse_cuda_version(&b.0).cmp(&parse_cuda_version(&a.0)))
        });
        for (_, root) in env_roots {
            #[cfg(windows)]
            {
                push_dir(root.join("bin").join("x64"));
                push_dir(root.join("bin"));
            }
            #[cfg(unix)]
            {
                push_dir(root.join("lib64"));
                push_dir(root.join("targets").join("x86_64-linux").join("lib"));
                push_dir(root.join("targets").join("sbsa-linux").join("lib"));
                push_dir(root.join("lib"));
            }
        }

        // 3. Standard OS CUDA Toolkit & popular bundled runtimes.
        #[cfg(windows)]
        {
            for root_env in ["ProgramFiles", "ProgramW6432"] {
                if let Some(pf) = std::env::var_os(root_env) {
                    let toolkit = PathBuf::from(&pf).join("NVIDIA GPU Computing Toolkit").join("CUDA");
                    if let Ok(entries) = std::fs::read_dir(&toolkit) {
                        let mut versions: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
                        versions.sort_by(|a, b| {
                            let av = a.file_name().and_then(|n| n.to_str()).map(parse_cuda_version).unwrap_or((0, 0));
                            let bv = b.file_name().and_then(|n| n.to_str()).map(parse_cuda_version).unwrap_or((0, 0));
                            bv.cmp(&av)
                        });
                        for v in versions {
                            push_dir(v.join("bin").join("x64"));
                            push_dir(v.join("bin"));
                        }
                    }
                    let ollama_sys = PathBuf::from(&pf).join("Ollama").join("lib").join("ollama");
                    for sub in ["cuda_v13", "cuda_v12", "cuda_v11"] {
                        push_dir(ollama_sys.join(sub));
                    }
                }
            }
            if let Some(local) = std::env::var_os("LOCALAPPDATA") {
                let ollama = PathBuf::from(local).join("Programs").join("Ollama").join("lib").join("ollama");
                for sub in ["cuda_v13", "cuda_v12", "cuda_v11"] {
                    push_dir(ollama.join(sub));
                }
            }
            for env_var in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
                if let Some(prefix) = std::env::var_os(env_var) {
                    let p = PathBuf::from(prefix);
                    push_dir(p.join("Library").join("bin"));
                    push_dir(p.join("Lib").join("site-packages").join("nvidia").join("cublas").join("bin"));
                    push_dir(p.join("Lib").join("site-packages").join("nvidia").join("cuda_runtime").join("bin"));
                }
            }
        }

        #[cfg(unix)]
        {
            push_dir(PathBuf::from("/usr/local/cuda/lib64"));
            push_dir(PathBuf::from("/usr/local/cuda/targets/x86_64-linux/lib"));
            push_dir(PathBuf::from("/usr/local/cuda/targets/sbsa-linux/lib"));
            if let Ok(entries) = std::fs::read_dir("/usr/local") {
                let mut versioned: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("cuda-")))
                    .collect();
                versioned.sort_by(|a, b| {
                    let av = a.file_name().and_then(|n| n.to_str()).map(parse_cuda_version).unwrap_or((0, 0));
                    let bv = b.file_name().and_then(|n| n.to_str()).map(parse_cuda_version).unwrap_or((0, 0));
                    bv.cmp(&av)
                });
                for v in versioned {
                    push_dir(v.join("lib64"));
                    push_dir(v.join("targets").join("x86_64-linux").join("lib"));
                    push_dir(v.join("targets").join("sbsa-linux").join("lib"));
                }
            }
            for p in [
                "/opt/cuda/lib64",
                "/opt/cuda/targets/x86_64-linux/lib",
                "/usr/lib/x86_64-linux-gnu",
                "/usr/lib/aarch64-linux-gnu",
                "/usr/lib64",
                "/usr/lib",
                "/run/opengl-driver/lib",
                "/usr/local/lib/ollama/cuda_v13",
                "/usr/local/lib/ollama/cuda_v12",
                "/usr/local/lib/ollama/cuda_v11",
                "/usr/lib/ollama/cuda_v13",
                "/usr/lib/ollama/cuda_v12",
            ] {
                push_dir(PathBuf::from(p));
            }
            for env_var in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
                if let Some(prefix) = std::env::var_os(env_var) {
                    let p = PathBuf::from(prefix);
                    push_dir(p.join("lib"));
                    if let Ok(py_dirs) = std::fs::read_dir(p.join("lib")) {
                        for entry in py_dirs.flatten() {
                            if entry.file_name().to_str().is_some_and(|n| n.starts_with("python")) {
                                let nv = entry.path().join("site-packages").join("nvidia");
                                push_dir(nv.join("cublas").join("lib"));
                                push_dir(nv.join("cuda_runtime").join("lib"));
                            }
                        }
                    }
                }
            }
        }

        dirs
    }

    /// Query the installed NVIDIA CUDA Driver API version (`nvcuda.dll` / `libcuda.so.1`) without
    /// creating a GPU context. Returns `(major, minor)` such as `(12, 6)`.
    pub fn driver_version() -> Option<(u32, u32)> {
        static VER: OnceLock<Option<(u32, u32)>> = OnceLock::new();
        *VER.get_or_init(|| unsafe {
            #[cfg(windows)]
            const PATHS: &[&CStr] = &[c"nvcuda.dll", c"C:\\Windows\\System32\\nvcuda.dll"];
            #[cfg(unix)]
            const PATHS: &[&CStr] = &[
                c"libcuda.so.1",
                c"libcuda.so",
                c"/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                c"/usr/lib/aarch64-linux-gnu/libcuda.so.1",
                c"/usr/lib64/libcuda.so.1",
                c"/usr/lib/libcuda.so.1",
                c"/usr/lib/wsl/lib/libcuda.so.1",
                c"/run/opengl-driver/lib/libcuda.so.1",
            ];
            #[cfg(not(any(unix, windows)))]
            const PATHS: &[&CStr] = &[];

            type CuDriverGetVersionFn = unsafe extern "system" fn(*mut c_int) -> c_int;
            for &p in PATHS {
                let h = dynlib::open_one(p);
                if h.is_null() {
                    continue;
                }
                if let Some(get_ver) = dynlib::symbol::<CuDriverGetVersionFn>(h, c"cuDriverGetVersion") {
                    let mut v: c_int = 0;
                    if get_ver(&mut v) == 0 && v >= 1000 {
                        let major = (v / 1000) as u32;
                        let minor = ((v % 1000) / 10) as u32;
                        dynlib::close(h);
                        return Some((major, minor));
                    }
                }
                dynlib::close(h);
            }
            None
        })
    }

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
            // Always pair matching CUDA major versions so cublasLt, cublas, and cudart never mismatch ABIs.
            #[cfg(unix)]
            const PAIRS: &[(u8, &CStr, &CStr, &CStr)] = &[
                (13, c"libcublasLt.so.13", c"libcublas.so.13", c"libcudart.so.13"),
                (12, c"libcublasLt.so.12", c"libcublas.so.12", c"libcudart.so.12"),
                (11, c"libcublasLt.so.11", c"libcublas.so.11", c"libcudart.so.11"),
                (0, c"libcublasLt.so", c"libcublas.so", c"libcudart.so"),
            ];

            #[cfg(windows)]
            const PAIRS: &[(u8, &CStr, &CStr, &CStr)] = &[
                (13, c"cublasLt64_13.dll", c"cublas64_13.dll", c"cudart64_13.dll"),
                (12, c"cublasLt64_12.dll", c"cublas64_12.dll", c"cudart64_12.dll"),
                (11, c"cublasLt64_11.dll", c"cublas64_11.dll", c"cudart64_110.dll"),
            ];

            #[cfg(not(any(unix, windows)))]
            const PAIRS: &[(u8, &CStr, &CStr, &CStr)] = &[];

            let dirs = cuda_search_dirs();

            for &(_major, cublas_lt_name, cublas_name, cudart_name) in PAIRS {
                unsafe {
                    // Preload cublasLt with RTLD_GLOBAL on Unix so loading libcublas from an explicit
                    // toolkit path succeeds even when LD_LIBRARY_PATH does not include the CUDA dir.
                    #[cfg(unix)]
                    let (lt_lib, lt_dir) = dynlib::open_in_dirs(cublas_lt_name, &dirs, true);
                    #[cfg(not(unix))]
                    let (lt_lib, lt_dir): (*mut c_void, Option<PathBuf>) = {
                        let _ = cublas_lt_name;
                        (std::ptr::null_mut(), None)
                    };

                    let cublas_dirs: Vec<PathBuf> = match &lt_dir {
                        Some(d) => std::iter::once(d.clone()).chain(dirs.iter().cloned()).collect(),
                        None => dirs.clone(),
                    };
                    let (cublas_lib, cublas_dir) = dynlib::open_in_dirs(cublas_name, &cublas_dirs, false);
                    if cublas_lib.is_null() {
                        dynlib::close(lt_lib);
                        continue;
                    }
                    // Prefer cudart from the same directory as cublas when available, then all dirs.
                    let cudart_dirs: Vec<PathBuf> = match &cublas_dir {
                        Some(d) => std::iter::once(d.clone()).chain(dirs.iter().cloned()).collect(),
                        None => dirs.clone(),
                    };
                    let (cudart_lib, _) = dynlib::open_in_dirs(cudart_name, &cudart_dirs, false);
                    if cudart_lib.is_null() {
                        dynlib::close(cublas_lib);
                        dynlib::close(lt_lib);
                        continue;
                    }
                    // Verify at least one CUDA-capable GPU is actually visible before creating cuBLAS.
                    if let Some(get_dev_count) = dynlib::symbol::<CudaGetDeviceCountFn>(cudart_lib, c"cudaGetDeviceCount") {
                        let mut dev_count: c_int = 0;
                        if get_dev_count(&mut dev_count) != CUDA_SUCCESS || dev_count <= 0 {
                            dynlib::close(cudart_lib);
                            dynlib::close(cublas_lib);
                            dynlib::close(lt_lib);
                            continue;
                        }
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
                        dynlib::close(lt_lib);
                        continue;
                    };
                    let mut handle: *mut c_void = std::ptr::null_mut();
                    if cublas_create(&mut handle) != CUBLAS_STATUS_SUCCESS || handle.is_null() {
                        dynlib::close(cudart_lib);
                        dynlib::close(cublas_lib);
                        dynlib::close(lt_lib);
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
            // Free the old device buffer before allocating the larger one so VRAM never peaks at 2×.
            if !slot.0.is_null() {
                let _ = (self.cuda_free)(slot.0);
                *slot = (std::ptr::null_mut(), 0);
            }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            if (self.cuda_malloc)(&mut ptr, bytes) != CUDA_SUCCESS || ptr.is_null() {
                return None;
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

    // ---------------------------------------------------------------------------------------------
    // Persistent CUDA VRAM weight residency (avoids H2D weight copies on every GEMM)
    // ---------------------------------------------------------------------------------------------

    use std::sync::atomic::{AtomicUsize, Ordering};
    use super::WeightKind;

    const MAX_CUDA_RESIDENT_BYTES: usize = 4 * 1024 * 1024 * 1024;
    static CUDA_RESIDENT_BYTES: AtomicUsize = AtomicUsize::new(0);

    pub struct ResidentBuf {
        d_ptr: *mut c_void,
        bytes: usize,
        cuda_free: CudaFreeFn,
    }
    unsafe impl Send for ResidentBuf {}
    unsafe impl Sync for ResidentBuf {}

    impl Drop for ResidentBuf {
        fn drop(&mut self) {
            if !self.d_ptr.is_null() {
                CUDA_RESIDENT_BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
                unsafe {
                    let _ = (self.cuda_free)(self.d_ptr);
                }
            }
        }
    }

    pub fn upload_weights(bytes: &[u8], kind: WeightKind) -> Option<ResidentBuf> {
        if kind != WeightKind::F32 || bytes.is_empty() {
            return None;
        }
        let ctx = context()?;
        let len = bytes.len();
        let prev = CUDA_RESIDENT_BYTES.fetch_add(len, Ordering::Relaxed);
        if prev.saturating_add(len) > MAX_CUDA_RESIDENT_BYTES {
            CUDA_RESIDENT_BYTES.fetch_sub(len, Ordering::Relaxed);
            return None;
        }
        unsafe {
            let mut d_ptr: *mut c_void = std::ptr::null_mut();
            if (ctx.cuda_malloc)(&mut d_ptr, len) != CUDA_SUCCESS || d_ptr.is_null() {
                CUDA_RESIDENT_BYTES.fetch_sub(len, Ordering::Relaxed);
                return None;
            }
            if (ctx.cuda_memcpy)(d_ptr, bytes.as_ptr() as *const c_void, len, CUDA_MEMCPY_HOST_TO_DEVICE) != CUDA_SUCCESS {
                let _ = (ctx.cuda_free)(d_ptr);
                CUDA_RESIDENT_BYTES.fetch_sub(len, Ordering::Relaxed);
                return None;
            }
            Some(ResidentBuf { d_ptr, bytes: len, cuda_free: ctx.cuda_free })
        }
    }

    pub fn matmul_resident(m: usize, n: usize, k: usize, a: &[f32], w: &ResidentBuf, c: &mut [f32]) -> bool {
        let Some(ctx) = context() else { return false };
        if m > c_int::MAX as usize || n > c_int::MAX as usize || k > c_int::MAX as usize {
            return false;
        }
        let (Some(a_bytes), Some(c_bytes)) = (a.len().checked_mul(4), c.len().checked_mul(4)) else {
            return false;
        };
        let mut st = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut run = || -> bool {
                let Some(d_a) = ctx.ensure_dev_buf(&mut st.d_a, a_bytes) else { return false };
                let Some(d_c) = ctx.ensure_dev_buf(&mut st.d_c, c_bytes) else { return false };
                if (ctx.cuda_memcpy)(d_a, a.as_ptr() as *const c_void, a_bytes, CUDA_MEMCPY_HOST_TO_DEVICE) != CUDA_SUCCESS {
                    return false;
                }
                let alpha = 1.0f32;
                let beta = 0.0f32;
                let status = (ctx.cublas_sgemm)(
                    st.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha,
                    w.d_ptr as *const f32,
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
                (ctx.cuda_memcpy)(c.as_mut_ptr() as *mut c_void, d_c as *const c_void, c_bytes, CUDA_MEMCPY_DEVICE_TO_HOST) == CUDA_SUCCESS
            };
            let ok = run();
            ctx.trim_slot(&mut st.d_a);
            ctx.trim_slot(&mut st.d_c);
            ok
        }
    }
}

// =================================================================================================
// Linux & Windows: Dynamic OpenBLAS / Intel MKL / System CBLAS
// =================================================================================================

#[cfg(not(target_os = "macos"))]
mod blas {
    use std::ffi::{c_int, CStr};
    use std::sync::OnceLock;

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
    type MklSetThreadsLocalFn = unsafe extern "C" fn(c_int) -> c_int;

    #[derive(Clone, Copy)]
    struct BlasApi {
        sgemm: CblasSgemmFn,
        openblas_set_threads_local: Option<SetThreadsFn>,
        openblas_has_global_threads: bool,
        mkl_set_threads_local: Option<MklSetThreadsLocalFn>,
    }

    fn load_blas_api() -> Option<BlasApi> {
        #[cfg(unix)]
        const LIBS: &[&CStr] = &[
            c"libopenblas.so.0",
            c"libopenblas.so",
            c"/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so.0",
            c"/usr/lib/aarch64-linux-gnu/openblas-pthread/libopenblas.so.0",
            c"/usr/lib64/libopenblas.so.0",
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
                    let openblas_set_threads_local = dynlib::symbol::<SetThreadsFn>(handle, c"openblas_set_num_threads_local");
                    let openblas_has_global_threads = dynlib::symbol::<SetThreadsFn>(handle, c"openblas_set_num_threads").is_some();
                    return Some(BlasApi {
                        sgemm,
                        openblas_set_threads_local,
                        openblas_has_global_threads,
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
                if let Some(set_local) = api.openblas_set_threads_local {
                    set_local(1);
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
                    // Restore thread-local OpenBLAS override back to global default so the calling thread isn't pinned to 1.
                    set_local(0);
                    return true;
                }
                // Without thread-local thread capping, invoking multi-threaded OpenBLAS from inside
                // parallel workers would either oversubscribe N×N or serialize all workers behind a
                // global mutex; fall back to our lock-free parallel SIMD kernel instead.
                if api.openblas_has_global_threads {
                    return false;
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
        assert!(!env_flag(None));
        assert!(!env_flag(Some(std::ffi::OsStr::new(""))));
        assert!(!env_flag(Some(std::ffi::OsStr::new("0"))));
        assert!(env_flag(Some(std::ffi::OsStr::new("1"))));
        assert!(env_flag(Some(std::ffi::OsStr::new("true"))));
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

    /// The accelerated product whatever its size: MPS on a Mac with a GPU, which must succeed.
    fn accelerated(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
        #[cfg(target_os = "macos")]
        if metal::is_available() {
            assert!(metal::sgemm_nt(m, n, k, a, b, c), "Metal MPS failed on {m}x{n}x{k}");
            return true;
        }
        sgemm_nt(m, n, k, a, b, c)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn short_batches_stay_on_the_cpu() {
        for (m, n, k) in [(8, 4096, 4096), (128, 12288, 4096), (512, 65536, 1536), (2048, 12288, 4096), (4096, 512, 512)] {
            assert!(!mps_pays_off(m, n, k), "{m} tokens on {n}x{k}");
        }
        assert!(mps_pays_off(512, 4096, 4096) && mps_pays_off(1024, 8960, 1536));
        assert!(!mps_pays_off(usize::MAX, usize::MAX, usize::MAX));
        // Uploaded weights: nowhere unless asked for.
        if !metal_weights_wanted() {
            assert!(KINDS.iter().all(|&(kind, _)| !worth_offloading(kind, 65536, 4096)));
        }
    }

    #[test]
    fn sgemm_nt_large_matches_scalar_reference() {
        // 32 * 512 * 512 = 8_388_608 >= 2_000_000 triggers CUDA on Linux/Windows; Metal is called directly.
        let (m, n, k) = (32, 512, 512);
        let a = fill_pseudo_random(m * k, 0x1234_5678);
        let b = fill_pseudo_random(n * k, 0x9ABC_DEF0);
        let mut c = vec![0.0f32; m * n];
        let handled = accelerated(m, n, k, &a, &b, &mut c);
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
        // Non-power-of-two dimensions.
        let (m, n, k) = (17, 513, 1003);
        let a = fill_pseudo_random(m * k, 0xDEAD_BEEF);
        let b = fill_pseudo_random(n * k, 0xCAFE_BABE);
        let mut c = vec![0.0f32; m * n];
        let handled = accelerated(m, n, k, &a, &b, &mut c);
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

    #[cfg(target_os = "macos")]
    const KINDS: [(WeightKind, u32); 11] = [
        (WeightKind::F32, 0),
        (WeightKind::F16, 1),
        (WeightKind::BF16, 30),
        (WeightKind::Q8_0, 8),
        (WeightKind::Q4_0, 2),
        (WeightKind::Q2K, 10),
        (WeightKind::Q3K, 11),
        (WeightKind::Q4K, 12),
        (WeightKind::Q5K, 13),
        (WeightKind::Q6K, 14),
        (WeightKind::Iq4Xs, 23),
    ];

    #[cfg(target_os = "macos")]
    /// Random stored rows of a kind and their values. Quantised blocks take any bit pattern, with
    /// the half-precision scales kept finite: subnormal, tiny and up to 2^`top`.
    fn random_weights(kind: WeightKind, type_id: u32, rows: usize, cols: usize, seed: u64, top: i32) -> (Vec<u8>, Vec<f32>) {
        let mut seed = seed;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut half = move || ((next() & 0x83FF) | ((next() % (15 + top) as u32) << 10)) as u16;
        let row = kind.row_bytes(cols).unwrap();
        let mut bytes: Vec<u8> = fill_pseudo_random(rows * row, seed ^ 0xABCD).iter().map(|v| (v * 1000.0) as i32 as u8).collect();
        let mut values = Vec::new();
        match kind {
            WeightKind::F32 => {
                values = fill_pseudo_random(rows * cols, seed).iter().map(|v| v * 2f32.powi(top)).collect();
                bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
            WeightKind::F16 => {
                let h: Vec<u16> = (0..rows * cols).map(|_| half()).collect();
                values = h.iter().map(|&h| crate::weights::f16::f16_value(h)).collect();
                bytes = h.iter().flat_map(|h| h.to_le_bytes()).collect();
            }
            WeightKind::BF16 => {
                let h: Vec<u16> = fill_pseudo_random(rows * cols, seed).iter().map(|v| ((v * 2f32.powi(top)).to_bits() >> 16) as u16).collect();
                values = h.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
                bytes = h.iter().flat_map(|h| h.to_le_bytes()).collect();
            }
            _ => {
                let (block, scales): (usize, &[usize]) = match kind {
                    WeightKind::Q8_0 => (34, &[0]),
                    WeightKind::Q4_0 => (18, &[0]),
                    WeightKind::Q2K => (84, &[80, 82]),
                    WeightKind::Q3K => (110, &[108]),
                    WeightKind::Q4K => (144, &[0, 2]),
                    WeightKind::Q5K => (176, &[0, 2]),
                    WeightKind::Q6K => (210, &[208]),
                    _ => (136, &[0]),
                };
                for b in bytes.chunks_exact_mut(block) {
                    for &at in scales {
                        b[at..at + 2].copy_from_slice(&half().to_le_bytes());
                    }
                }
                modeldive_core::readers::quant::decode(type_id, &bytes, &mut values);
            }
        }
        assert_eq!(values.len(), rows * cols);
        (bytes, values)
    }

    /// `C = A · Wᵀ` within rounding of the exact sum, relative to the size of its terms.
    #[cfg(target_os = "macos")]
    fn assert_close(what: &str, k: usize, a: &[f32], w: &[f32], got: &[f32]) {
        let n = w.len() / k;
        for (i, row) in got.chunks_exact(n).enumerate() {
            for (j, &g) in row.iter().enumerate() {
                let terms = a[i * k..(i + 1) * k].iter().zip(&w[j * k..(j + 1) * k]).map(|(&x, &y)| x as f64 * y as f64);
                let (want, size) = terms.fold((0f64, 0f64), |(s, t), v| (s + v, t + v.abs()));
                assert!((g as f64 - want).abs() <= 4e-6 * size + 1e-30, "{what} [{i},{j}]: {g} instead of {want} (terms add up to {size})");
            }
        }
    }

    /// Whether the resident kernels can be tested here, saying so when they cannot. A Mac with a
    /// GPU the kernels are made for must compile them: anything else is a failure, not a skip.
    #[cfg(target_os = "macos")]
    fn kernels_testable(test: &str) -> bool {
        if gpu_disabled() {
            println!("SKIPPED {test}: MODELDIVE_NO_GPU is set");
            return false;
        }
        match metal::kernel_error() {
            None => true,
            Some(e) if e == metal::NO_DEVICE || e.contains("SIMD groups of") => {
                println!("SKIPPED {test}: {e}");
                false
            }
            Some(e) => panic!("the Metal kernels must build on this Mac: {e}"),
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resident_metal_kernels_match_reference() {
        if !kernels_testable("resident_metal_kernels_match_reference") {
            return;
        }
        for (kind, type_id) in KINDS {
            let per = if kind.row_bytes(1).is_some() { 1 } else if kind.row_bytes(32).is_some() { 32 } else { 256 };
            // Odd and even rows, one to many tokens, and (for floats) widths that are not
            // multiples of the 32 lanes.
            let widths: &[usize] = if per == 1 { &[1, 31, 32, 33, 257, 1003] } else { &[1, 2, 3, 7] };
            for (s, &w) in widths.iter().enumerate() {
                let k = w * per;
                for (m, n) in [(1, 1), (1, 513), (2, 64), (3, 129), (4, 7), (33, 65)] {
                    for (top, size) in [(0, 1.0f32), (9, 1e4), (0, 1e-6)] {
                        let seed = (s * 1000 + m * 100 + n) as u64 + type_id as u64 * 7919;
                        let (bytes, values) = random_weights(kind, type_id, n, k, seed, top);
                        let a: Vec<f32> = fill_pseudo_random(m * k, seed ^ 0x5555).iter().map(|v| v * size).collect();
                        let rw = upload_weights(&bytes, kind).expect("uploaded");
                        // A slot the kernel leaves out keeps the NaN.
                        let mut c = vec![f32::NAN; m * n];
                        assert!(matmul_resident(m, n, k, &a, &rw, &mut c), "{kind:?} {m}x{n}x{k}");
                        assert_close(&format!("{kind:?} {m}x{n}x{k}"), k, &a, &values, &c);
                        // Another shape than the one uploaded is refused, never read past the end.
                        assert!(!matmul_resident(m, n + 1, k, &a, &rw, &mut vec![0.0; m * (n + 1)]));
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resident_kernels_serve_many_threads() {
        if !kernels_testable("resident_kernels_serve_many_threads") {
            return;
        }
        let (n, k) = (300, 512);
        std::thread::scope(|scope| {
            for (t, &(kind, type_id)) in KINDS.iter().enumerate() {
                scope.spawn(move || {
                    let (bytes, values) = random_weights(kind, type_id, n, k, 77 + t as u64, 0);
                    let rw = upload_weights(&bytes, kind).expect("uploaded");
                    std::thread::scope(|inner| {
                        for caller in 0..3usize {
                            let (rw, values) = (&rw, &values);
                            inner.spawn(move || {
                                for round in 0..6 {
                                    let m = 1 + (caller * 5 + round) % 9;
                                    let a = fill_pseudo_random(m * k, (t * 100 + caller * 10 + round) as u64);
                                    let mut c = vec![f32::NAN; m * n];
                                    assert!(matmul_resident(m, n, k, &a, rw, &mut c));
                                    assert_close(&format!("{kind:?} caller {caller} round {round}"), k, &a, values, &c);
                                }
                            });
                        }
                    });
                });
            }
        });
    }
}
