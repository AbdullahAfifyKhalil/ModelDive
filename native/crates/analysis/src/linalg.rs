//! The linear algebra the analyses need: matrix products, symmetric eigenproblems, singular values.
//!
//! On macOS these call Apple's Accelerate framework, which ships with the system. On Windows and
//! Linux, matrix products probe system OpenBLAS/MKL (`cblas_sgemm` / `cblas_dgemm`) at run time and
//! fall back to a cache-blocked tiled SIMD kernel (AVX2/FMA on `x86_64`, NEON on `aarch64`, blocked
//! scalar elsewhere) scheduled on a persistent thread pool.

/// A dense row-major matrix of f64.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Matrix {
        let len = rows.checked_mul(cols).expect("Matrix dimensions overflow");
        Matrix { rows, cols, data: vec![0.0; len] }
    }

    pub fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

#[cfg(target_os = "macos")]
mod accelerate {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        pub fn cblas_sgemm(
            order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32,
            c: *mut f32, ldc: i32,
        );
        pub fn cblas_dgemm(
            order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f64, a: *const f64, lda: i32, b: *const f64, ldb: i32, beta: f64,
            c: *mut f64, ldc: i32,
        );
        pub fn dsyevd_(
            jobz: *const u8, uplo: *const u8, n: *const i32, a: *mut f64, lda: *const i32, w: *mut f64, work: *mut f64, lwork: *const i32,
            iwork: *mut i32, liwork: *const i32, info: *mut i32,
        );
        pub fn dgesdd_(
            jobz: *const u8, m: *const i32, n: *const i32, a: *mut f64, lda: *const i32, s: *mut f64, u: *mut f64, ldu: *const i32,
            vt: *mut f64, ldvt: *const i32, work: *mut f64, lwork: *const i32, iwork: *mut i32, info: *mut i32,
        );
    }
    pub const ROW_MAJOR: i32 = 101;
    pub const NO_TRANS: i32 = 111;
    pub const TRANS: i32 = 112;
}

#[cfg(not(target_os = "macos"))]
mod ext_blas {
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::sync::{Mutex, OnceLock};

    pub const ROW_MAJOR: c_int = 101;
    pub const NO_TRANS: c_int = 111;
    pub const TRANS: c_int = 112;

    type SgemmFn = unsafe extern "C" fn(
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

    type DgemmFn = unsafe extern "C" fn(
        order: c_int,
        ta: c_int,
        tb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );

    #[cfg(unix)]
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    unsafe fn open_lib(name: &CStr) -> *mut c_void {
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

    unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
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
            None
        } else {
            Some(std::mem::transmute_copy(&ptr))
        }
    }

    type DsyevdFn = unsafe extern "C" fn(
        jobz: *const u8,
        uplo: *const u8,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        w: *mut f64,
        work: *mut f64,
        lwork: *const c_int,
        iwork: *mut c_int,
        liwork: *const c_int,
        info: *mut c_int,
    );

    struct BlasFns {
        sgemm: Option<SgemmFn>,
        dgemm: Option<DgemmFn>,
        dsyevd: Option<DsyevdFn>,
    }

    fn probe() -> BlasFns {
        #[cfg(unix)]
        const LIBS: &[&CStr] = &[
            c"libopenblas.so.0",
            c"libopenblas.so",
            c"libmkl_rt.so.2",
            c"libmkl_rt.so",
            c"liblapack.so.3",
            c"liblapack.so",
            c"libcblas.so.3",
            c"libcblas.so",
        ];
        #[cfg(windows)]
        const LIBS: &[&CStr] = &[c"libopenblas.dll", c"openblas.dll", c"mkl_rt.2.dll", c"mkl_rt.dll"];
        #[cfg(not(any(unix, windows)))]
        const LIBS: &[&CStr] = &[];

        let mut sgemm = None;
        let mut dgemm = None;
        let mut dsyevd = None;
        for &lib in LIBS {
            unsafe {
                let h = open_lib(lib);
                if h.is_null() {
                    continue;
                }
                if sgemm.is_none() {
                    sgemm = load_sym::<SgemmFn>(h, c"cblas_sgemm");
                }
                if dgemm.is_none() {
                    dgemm = load_sym::<DgemmFn>(h, c"cblas_dgemm");
                }
                if dsyevd.is_none() {
                    dsyevd = load_sym::<DsyevdFn>(h, c"dsyevd_").or_else(|| load_sym::<DsyevdFn>(h, c"DSYEVD"));
                }
                if sgemm.is_some() && dgemm.is_some() && dsyevd.is_some() {
                    break;
                }
            }
        }
        BlasFns { sgemm, dgemm, dsyevd }
    }

    fn fns() -> &'static BlasFns {
        static FNS: OnceLock<BlasFns> = OnceLock::new();
        FNS.get_or_init(probe)
    }

    /// Serializes calls into runtime-loaded CBLAS so non-locking builds stay thread-safe and
    /// multi-threaded Rust callers never trigger N×N OpenBLAS/MKL thread oversubscription.
    fn blas_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_sgemm(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) -> bool {
        let Some(sgemm) = fns().sgemm else { return false };
        let (lda, ldb) = (if ta { m } else { k }, if tb { k } else { n });
        if m > c_int::MAX as usize || n > c_int::MAX as usize || k > c_int::MAX as usize || lda > c_int::MAX as usize || ldb > c_int::MAX as usize {
            return false;
        }
        let _guard = blas_lock().lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            sgemm(
                ROW_MAJOR,
                if ta { TRANS } else { NO_TRANS },
                if tb { TRANS } else { NO_TRANS },
                m as c_int,
                n as c_int,
                k as c_int,
                alpha,
                a.as_ptr(),
                lda as c_int,
                b.as_ptr(),
                ldb as c_int,
                beta,
                c.as_mut_ptr(),
                n as c_int,
            );
        }
        true
    }

    pub fn try_dgemm(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) -> bool {
        let Some(dgemm) = fns().dgemm else { return false };
        if m > c_int::MAX as usize || n > c_int::MAX as usize || k > c_int::MAX as usize {
            return false;
        }
        let _guard = blas_lock().lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m as c_int, n as c_int, k as c_int, 1.0, a.as_ptr(), k as c_int, b.as_ptr(), n as c_int, 0.0, c.as_mut_ptr(), n as c_int);
        }
        true
    }

    pub fn try_dgemm_gram(a: &[f64], rows: usize, cols: usize, transpose: bool, c: &mut [f64]) -> bool {
        let Some(dgemm) = fns().dgemm else { return false };
        let side = if transpose { cols } else { rows };
        let inner = if transpose { rows } else { cols };
        if side > c_int::MAX as usize || inner > c_int::MAX as usize || cols > c_int::MAX as usize {
            return false;
        }
        let _guard = blas_lock().lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if transpose {
                dgemm(ROW_MAJOR, TRANS, NO_TRANS, cols as c_int, cols as c_int, rows as c_int, 1.0, a.as_ptr(), cols as c_int, a.as_ptr(), cols as c_int, 1.0, c.as_mut_ptr(), cols as c_int);
            } else {
                dgemm(ROW_MAJOR, NO_TRANS, TRANS, rows as c_int, rows as c_int, cols as c_int, 1.0, a.as_ptr(), cols as c_int, a.as_ptr(), cols as c_int, 1.0, c.as_mut_ptr(), rows as c_int);
            }
        }
        true
    }

    pub fn try_dsyevd(data: &[f64], n: usize, vectors: bool) -> Option<(Vec<f64>, Option<Vec<f64>>)> {
        let dsyevd = fns().dsyevd?;
        if n == 0 || n > c_int::MAX as usize {
            return None;
        }
        let _guard = blas_lock().lock().unwrap_or_else(|e| e.into_inner());
        let mut a = data.to_vec();
        let mut w = vec![0f64; n];
        let jobz = if vectors { b'V' } else { b'N' };
        let (uplo, n32) = (b'U', n as c_int);
        let mut info = 0 as c_int;
        let (mut work_size, mut iwork_size) = (0f64, 0 as c_int);
        let query = -1 as c_int;
        unsafe {
            dsyevd(&jobz, &uplo, &n32, a.as_mut_ptr(), &n32, w.as_mut_ptr(), &mut work_size, &query, &mut iwork_size, &query, &mut info);
        }
        const MAX_WORK: c_int = 1 << 28;
        if info != 0 || !work_size.is_finite() || work_size < 1.0 || work_size > MAX_WORK as f64 || !(1..=MAX_WORK).contains(&iwork_size) {
            return None;
        }
        let lwork = (work_size.ceil() as c_int).clamp(1, MAX_WORK);
        let liwork = iwork_size;
        let mut work = vec![0f64; lwork as usize];
        let mut iwork = vec![0 as c_int; liwork as usize];
        unsafe {
            dsyevd(&jobz, &uplo, &n32, a.as_mut_ptr(), &n32, w.as_mut_ptr(), work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &liwork, &mut info);
        }
        if info != 0 {
            return None;
        }
        let order: Vec<usize> = (0..n).rev().collect();
        let values = order.iter().map(|&k| w[k]).collect();
        let vecs = vectors.then(|| {
            let mut out = vec![0f64; n * n];
            for (r, &k) in order.iter().enumerate() {
                out[r * n..(r + 1) * n].copy_from_slice(&a[k * n..(k + 1) * n]);
            }
            out
        });
        Some((values, vecs))
    }
}

/// Lightweight persistent worker pool for leaf BLAS kernels (zero per-call OS thread creation).
mod pool {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    struct Job {
        run: unsafe fn(usize),
        ctx: usize,
    }

    struct State {
        generation: u64,
        remaining: usize,
        job: Option<Job>,
        panic: Option<Box<dyn std::any::Any + Send>>,
    }

    struct Shared {
        state: Mutex<State>,
        wake: Condvar,
        done: Condvar,
    }

    struct Pool {
        workers: usize,
        dispatch: Mutex<()>,
        shared: Arc<Shared>,
    }

    struct DoneGuard<'a>(&'a Shared);
    impl Drop for DoneGuard<'_> {
        fn drop(&mut self) {
            let mut st = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            st.remaining = st.remaining.saturating_sub(1);
            if st.remaining == 0 {
                self.0.done.notify_one();
            }
        }
    }

    impl Pool {
        fn global() -> &'static Pool {
            static POOL: OnceLock<Pool> = OnceLock::new();
            POOL.get_or_init(|| {
                let total = super::threads().clamp(1, 32);
                let workers = total.saturating_sub(1);
                let shared = Arc::new(Shared {
                    state: Mutex::new(State { generation: 0, remaining: 0, job: None, panic: None }),
                    wake: Condvar::new(),
                    done: Condvar::new(),
                });
                let mut spawned = 0usize;
                for idx in 0..workers {
                    let s = Arc::clone(&shared);
                    let res = std::thread::Builder::new().name(format!("modeldive-blas-{idx}")).spawn(move || {
                        let mut seen = 0u64;
                        loop {
                            let (run, ctx) = {
                                let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
                                while st.generation == seen {
                                    st = s.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                                }
                                seen = st.generation;
                                match &st.job {
                                    Some(j) => (j.run, j.ctx),
                                    None => {
                                        st.remaining = st.remaining.saturating_sub(1);
                                        if st.remaining == 0 {
                                            s.done.notify_one();
                                        }
                                        continue;
                                    }
                                }
                            };
                            let _done = DoneGuard(&s);
                            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { run(ctx) })) {
                                let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
                                if st.panic.is_none() {
                                    st.panic = Some(payload);
                                }
                            }
                        }
                    });
                    if res.is_ok() {
                        spawned += 1;
                    }
                }
                Pool { workers: spawned, dispatch: Mutex::new(()), shared }
            })
        }
    }

    struct Ctx<'a, F> {
        count: usize,
        next: AtomicUsize,
        f: &'a F,
    }

    unsafe fn run_ctx<F: Fn(usize) + Sync>(ptr: usize) {
        let ctx = &*(ptr as *const Ctx<'_, F>);
        loop {
            let i = ctx.next.fetch_add(1, Ordering::Relaxed);
            if i >= ctx.count {
                break;
            }
            (ctx.f)(i);
        }
    }

    /// Runs `f(0..count)` across the persistent pool when idle, or inline on the calling thread
    /// when all pool workers are already busy (avoiding nested deadlocks and oversubscription).
    pub fn parallel_for<F: Fn(usize) + Sync>(count: usize, f: F) {
        if count == 0 {
            return;
        }
        if count == 1 {
            f(0);
            return;
        }
        let pool = Pool::global();
        if pool.workers == 0 {
            for i in 0..count {
                f(i);
            }
            return;
        }
        let Ok(_dispatch) = pool.dispatch.try_lock() else {
            for i in 0..count {
                f(i);
            }
            return;
        };
        let ctx = Ctx { count, next: AtomicUsize::new(0), f: &f };
        let ctx_ptr = (&ctx as *const Ctx<'_, F>) as usize;
        {
            let mut st = pool.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(Job { run: run_ctx::<F>, ctx: ctx_ptr });
            st.remaining = pool.workers;
            st.panic = None;
            st.generation = st.generation.wrapping_add(1);
            pool.shared.wake.notify_all();
        }
        // Calling thread participates as worker 0; `ctx` remains alive until every worker finishes.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { run_ctx::<F>(ctx_ptr) }));
        let worker_panic = {
            let mut st = pool.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.remaining > 0 {
                st = pool.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.job = None;
            st.panic.take()
        };
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            std::panic::resume_unwind(payload);
        }
    }
}

/// `c += a · aᵀ` when `transpose` is false (a is `rows × cols`, c is `rows × rows`),
/// or `c += aᵀ · a` when true (c is `cols × cols`). `a` is f32 row-major; `c` is accumulated
/// in full `f64` precision so small singular values are not destroyed by f32 squaring.
pub fn accumulate_gram(a: &[f32], rows: usize, cols: usize, transpose: bool, c: &mut [f64]) {
    let side = if transpose { cols } else { rows };
    let c_len = side.checked_mul(side).expect("accumulate_gram output dimensions overflow");
    let a_len = rows.checked_mul(cols).expect("accumulate_gram input dimensions overflow");
    assert_eq!(c.len(), c_len);
    assert_eq!(a.len(), a_len);
    if rows == 0 || cols == 0 {
        return;
    }
    let a64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    #[cfg(target_os = "macos")]
    if rows <= i32::MAX as usize && cols <= i32::MAX as usize {
        unsafe {
            use accelerate::*;
            if transpose {
                cblas_dgemm(ROW_MAJOR, TRANS, NO_TRANS, cols as i32, cols as i32, rows as i32, 1.0, a64.as_ptr(), cols as i32, a64.as_ptr(), cols as i32, 1.0, c.as_mut_ptr(), cols as i32);
            } else {
                cblas_dgemm(ROW_MAJOR, NO_TRANS, TRANS, rows as i32, rows as i32, cols as i32, 1.0, a64.as_ptr(), cols as i32, a64.as_ptr(), cols as i32, 1.0, c.as_mut_ptr(), rows as i32);
            }
        }
        return;
    }
    #[cfg(not(target_os = "macos"))]
    if ext_blas::try_dgemm_gram(&a64, rows, cols, transpose, c) {
        return;
    }
    // Cache-blocked f64 Gram fallback (exploits symmetry).
    if transpose {
        for r in 0..rows {
            let row = &a64[r * cols..(r + 1) * cols];
            for i in 0..cols {
                let ai = row[i];
                if ai == 0.0 {
                    continue;
                }
                let ci = &mut c[i * cols..i * cols + cols];
                for j in i..cols {
                    ci[j] += ai * row[j];
                }
            }
        }
    } else {
        for i in 0..rows {
            let ri = &a64[i * cols..(i + 1) * cols];
            for j in i..rows {
                let rj = &a64[j * cols..(j + 1) * cols];
                let dot: f64 = ri.iter().zip(rj).map(|(x, y)| x * y).sum();
                c[i * rows + j] += dot;
            }
        }
    }
    for i in 0..side {
        for j in (i + 1)..side {
            c[j * side + i] = c[i * side + j];
        }
    }
}

/// `a · b` for f64 matrices.
pub fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    assert_eq!(a.cols, b.rows);
    let a_len = a.rows.checked_mul(a.cols).expect("matmul lhs dimensions overflow");
    let b_len = b.rows.checked_mul(b.cols).expect("matmul rhs dimensions overflow");
    assert_eq!(a.data.len(), a_len);
    assert_eq!(b.data.len(), b_len);
    let mut c = Matrix::zeros(a.rows, b.cols);
    if a.rows == 0 || b.cols == 0 || a.cols == 0 {
        return c;
    }
    #[cfg(target_os = "macos")]
    if a.rows <= i32::MAX as usize && b.cols <= i32::MAX as usize && a.cols <= i32::MAX as usize {
        unsafe {
            use accelerate::*;
            cblas_dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, a.rows as i32, b.cols as i32, a.cols as i32, 1.0, a.data.as_ptr(), a.cols as i32, b.data.as_ptr(), b.cols as i32, 0.0, c.data.as_mut_ptr(), b.cols as i32);
        }
        return c;
    }
    #[cfg(not(target_os = "macos"))]
    if a.rows.saturating_mul(b.cols).saturating_mul(a.cols) >= 32_768
        && ext_blas::try_dgemm(a.rows, b.cols, a.cols, &a.data, &b.data, &mut c.data)
    {
        return c;
    }
    // Cache-blocked f64 GEMM fallback (64×64×64 tiles).
    const B: usize = 64;
    let (m, n, k) = (a.rows, b.cols, a.cols);
    for i0 in (0..m).step_by(B) {
        let imax = (i0 + B).min(m);
        for p0 in (0..k).step_by(B) {
            let pmax = (p0 + B).min(k);
            for j0 in (0..n).step_by(B) {
                let jmax = (j0 + B).min(n);
                for i in i0..imax {
                    let crow = &mut c.data[i * n + j0..i * n + jmax];
                    for p in p0..pmax {
                        let x = a.data[i * k + p];
                        if x == 0.0 {
                            continue;
                        }
                        let brow = &b.data[p * n + j0..p * n + jmax];
                        for (cd, &bd) in crow.iter_mut().zip(brow) {
                            *cd += x * bd;
                        }
                    }
                }
            }
        }
    }
    c
}

/// Eigenvalues of a symmetric matrix, descending, and (if asked) the eigenvectors as the rows of a matrix.
pub fn eigh(matrix: &Matrix, vectors: bool) -> (Vec<f64>, Option<Matrix>) {
    let n = matrix.rows;
    assert_eq!(n, matrix.cols);
    let expected = n.checked_mul(n).expect("eigh matrix dimensions overflow");
    assert_eq!(matrix.data.len(), expected);
    if n == 0 {
        return (Vec::new(), vectors.then(|| Matrix::zeros(0, 0)));
    }
    #[cfg(target_os = "macos")]
    if n <= i32::MAX as usize {
        // LAPACK is column-major; a symmetric matrix is its own transpose.
        let mut a = matrix.data.clone();
        let mut w = vec![0f64; n];
        let jobz = if vectors { b'V' } else { b'N' };
        let (uplo, n32) = (b'U', n as i32);
        let mut info = 0i32;
        let (mut work_size, mut iwork_size) = (0f64, 0i32);
        let query = -1i32;
        unsafe {
            accelerate::dsyevd_(&jobz, &uplo, &n32, a.as_mut_ptr(), &n32, w.as_mut_ptr(), &mut work_size, &query, &mut iwork_size, &query, &mut info);
        }
        const MAX_WORK: i32 = 1 << 28;
        if info == 0
            && work_size.is_finite()
            && work_size >= 1.0
            && work_size <= MAX_WORK as f64
            && (1..=MAX_WORK).contains(&iwork_size)
        {
            let lwork = (work_size.ceil() as i32).clamp(1, MAX_WORK);
            let liwork = iwork_size;
            let mut work = vec![0f64; lwork as usize];
            let mut iwork = vec![0i32; liwork as usize];
            unsafe {
                accelerate::dsyevd_(&jobz, &uplo, &n32, a.as_mut_ptr(), &n32, w.as_mut_ptr(), work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &liwork, &mut info);
            }
            if info == 0 {
                // Ascending from LAPACK; eigenvector k is column k, i.e. row k of the row-major buffer.
                let order: Vec<usize> = (0..n).rev().collect();
                let values = order.iter().map(|&k| w[k]).collect();
                let vecs = vectors.then(|| {
                    let mut m = Matrix::zeros(n, n);
                    for (out_row, &k) in order.iter().enumerate() {
                        m.data[out_row * n..(out_row + 1) * n].copy_from_slice(&a[k * n..(k + 1) * n]);
                    }
                    m
                });
                return (values, vecs);
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    if let Some((values, vecs)) = ext_blas::try_dsyevd(&matrix.data, n, vectors) {
        return (values, vecs.map(|data| Matrix { rows: n, cols: n, data }));
    }
    jacobi(matrix, vectors)
}

/// Cyclic Jacobi: slow for large matrices but simple and accurate; used where LAPACK is not available.
fn jacobi(matrix: &Matrix, vectors: bool) -> (Vec<f64>, Option<Matrix>) {
    let n = matrix.rows;
    let mut a = matrix.data.clone();
    let mut v = if vectors {
        let mut id = vec![0f64; n * n];
        for i in 0..n {
            id[i * n + i] = 1.0;
        }
        id
    } else {
        Vec::new()
    };
    for _sweep in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off < 1e-22 * (1.0 + (0..n).map(|i| a[i * n + i].powi(2)).sum::<f64>()) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                if vectors {
                    for k in 0..n {
                        let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                        v[k * n + p] = c * vkp - s * vkq;
                        v[k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| a[y * n + y].total_cmp(&a[x * n + x]));
    let values = order.iter().map(|&k| a[k * n + k]).collect();
    let vecs = vectors.then(|| {
        let mut m = Matrix::zeros(n, n);
        for (r, &k) in order.iter().enumerate() {
            for i in 0..n {
                m.data[r * n + i] = v[i * n + k];
            }
        }
        m
    });
    (values, vecs)
}

/// Singular values of a row-major f32 matrix, descending.
pub fn singular_values(a: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let expected = rows.checked_mul(cols).expect("singular_values dimensions overflow");
    assert_eq!(a.len(), expected);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    {
        let min_dim = rows.min(cols);
        if rows <= i32::MAX as usize && cols <= i32::MAX as usize && min_dim <= (i32::MAX as usize) / 8 {
            // Column-major view of the row-major data is the transpose, which has the same singular values.
            let (m, n) = (cols as i32, rows as i32);
            let mut buf: Vec<f64> = a.iter().map(|&x| x as f64).collect();
            let mut s = vec![0f64; min_dim];
            let (jobz, one) = (b'N', 1i32);
            let mut info = 0i32;
            let mut size = 0f64;
            let query = -1i32;
            let mut iwork = vec![0i32; (8 * min_dim).max(1)];
            let (mut u, mut vt) = (0f64, 0f64);
            unsafe {
                accelerate::dgesdd_(&jobz, &m, &n, buf.as_mut_ptr(), &m, s.as_mut_ptr(), &mut u, &one, &mut vt, &one, &mut size, &query, iwork.as_mut_ptr(), &mut info);
            }
            const MAX_WORK: i32 = 1 << 28;
            if info == 0 && size.is_finite() && size >= 1.0 && size <= MAX_WORK as f64 {
                let lwork = (size.ceil() as i32).clamp(1, MAX_WORK);
                let mut work = vec![0f64; lwork as usize];
                unsafe {
                    accelerate::dgesdd_(&jobz, &m, &n, buf.as_mut_ptr(), &m, s.as_mut_ptr(), &mut u, &one, &mut vt, &one, work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &mut info);
                }
                if info == 0 {
                    return s;
                }
            }
        }
    }
    // Through the Gram matrix of the shorter side.
    let transpose = rows > cols;
    let side = rows.min(cols);
    let mut gram = vec![0f64; side * side];
    accumulate_gram(a, rows, cols, transpose, &mut gram);
    let (values, _) = eigh(&Matrix { rows: side, cols: side, data: gram }, false);
    values.into_iter().map(|v| v.max(0.0).sqrt()).collect()
}



const MR: usize = 4;
const NR: usize = 16;
const MC: usize = 64;
const KC: usize = 256;
const NC: usize = 256;

#[inline]
fn pack_a(ta: bool, m: usize, k: usize, i0: usize, mc: usize, p0: usize, kc: usize, a: &[f32], out: &mut [f32]) {
    let mut dst = 0usize;
    let strips = mc.div_ceil(MR);
    for s in 0..strips {
        let ir = i0 + s * MR;
        let rm = (mc - s * MR).min(MR);
        for p in 0..kc {
            let pp = p0 + p;
            if ta {
                let row_off = pp * m + ir;
                out[dst..dst + rm].copy_from_slice(&a[row_off..row_off + rm]);
            } else {
                for r in 0..rm {
                    out[dst + r] = a[(ir + r) * k + pp];
                }
            }
            for r in rm..MR {
                out[dst + r] = 0.0;
            }
            dst += MR;
        }
    }
}

#[inline]
fn pack_b(tb: bool, n: usize, k: usize, p0: usize, kc: usize, j0: usize, nc: usize, b: &[f32], out: &mut [f32]) {
    let mut dst = 0usize;
    let strips = nc.div_ceil(NR);
    for s in 0..strips {
        let jc = j0 + s * NR;
        let rn = (nc - s * NR).min(NR);
        for p in 0..kc {
            let pp = p0 + p;
            if !tb && rn == NR {
                let src = pp * n + jc;
                out[dst..dst + NR].copy_from_slice(&b[src..src + NR]);
            } else if tb {
                for c in 0..rn {
                    out[dst + c] = b[(jc + c) * k + pp];
                }
                for c in rn..NR {
                    out[dst + c] = 0.0;
                }
            } else {
                let src = pp * n + jc;
                out[dst..dst + rn].copy_from_slice(&b[src..src + rn]);
                for c in rn..NR {
                    out[dst + c] = 0.0;
                }
            }
            dst += NR;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn micro_4x16_avx2(kc: usize, ap: *const f32, bp: *const f32, out: &mut [f32; MR * NR]) {
    use std::arch::x86_64::*;
    // 8 accumulator YMMs + 2 B YMMs + 1 A broadcast YMM = 11 / 16 YMM registers (zero spills).
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();

    let mut a = ap;
    let mut b = bp;
    for _ in 0..kc {
        let b0 = _mm256_loadu_ps(b);
        let b1 = _mm256_loadu_ps(b.add(8));

        let a0 = _mm256_broadcast_ss(&*a);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        let a1 = _mm256_broadcast_ss(&*a.add(1));
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        let a2 = _mm256_broadcast_ss(&*a.add(2));
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        let a3 = _mm256_broadcast_ss(&*a.add(3));
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);

        a = a.add(MR);
        b = b.add(NR);
    }

    let p = out.as_mut_ptr();
    _mm256_storeu_ps(p, c00);
    _mm256_storeu_ps(p.add(8), c01);
    _mm256_storeu_ps(p.add(16), c10);
    _mm256_storeu_ps(p.add(24), c11);
    _mm256_storeu_ps(p.add(32), c20);
    _mm256_storeu_ps(p.add(40), c21);
    _mm256_storeu_ps(p.add(48), c30);
    _mm256_storeu_ps(p.add(56), c31);
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn micro_4x16_neon(kc: usize, ap: *const f32, bp: *const f32, out: &mut [f32; MR * NR]) {
    use std::arch::aarch64::*;
    // 16 accumulator V-regs + 4 B V-regs + 1 A V-reg = 21 / 32 NEON registers.
    let z = vdupq_n_f32(0.0);
    let (mut c00, mut c01, mut c02, mut c03) = (z, z, z, z);
    let (mut c10, mut c11, mut c12, mut c13) = (z, z, z, z);
    let (mut c20, mut c21, mut c22, mut c23) = (z, z, z, z);
    let (mut c30, mut c31, mut c32, mut c33) = (z, z, z, z);

    let mut a = ap;
    let mut b = bp;
    for _ in 0..kc {
        let av = vld1q_f32(a);
        let b0 = vld1q_f32(b);
        let b1 = vld1q_f32(b.add(4));
        let b2 = vld1q_f32(b.add(8));
        let b3 = vld1q_f32(b.add(12));

        c00 = vfmaq_laneq_f32::<0>(c00, b0, av);
        c01 = vfmaq_laneq_f32::<0>(c01, b1, av);
        c02 = vfmaq_laneq_f32::<0>(c02, b2, av);
        c03 = vfmaq_laneq_f32::<0>(c03, b3, av);

        c10 = vfmaq_laneq_f32::<1>(c10, b0, av);
        c11 = vfmaq_laneq_f32::<1>(c11, b1, av);
        c12 = vfmaq_laneq_f32::<1>(c12, b2, av);
        c13 = vfmaq_laneq_f32::<1>(c13, b3, av);

        c20 = vfmaq_laneq_f32::<2>(c20, b0, av);
        c21 = vfmaq_laneq_f32::<2>(c21, b1, av);
        c22 = vfmaq_laneq_f32::<2>(c22, b2, av);
        c23 = vfmaq_laneq_f32::<2>(c23, b3, av);

        c30 = vfmaq_laneq_f32::<3>(c30, b0, av);
        c31 = vfmaq_laneq_f32::<3>(c31, b1, av);
        c32 = vfmaq_laneq_f32::<3>(c32, b2, av);
        c33 = vfmaq_laneq_f32::<3>(c33, b3, av);

        a = a.add(MR);
        b = b.add(NR);
    }

    let p = out.as_mut_ptr();
    vst1q_f32(p, c00);
    vst1q_f32(p.add(4), c01);
    vst1q_f32(p.add(8), c02);
    vst1q_f32(p.add(12), c03);
    vst1q_f32(p.add(16), c10);
    vst1q_f32(p.add(20), c11);
    vst1q_f32(p.add(24), c12);
    vst1q_f32(p.add(28), c13);
    vst1q_f32(p.add(32), c20);
    vst1q_f32(p.add(36), c21);
    vst1q_f32(p.add(40), c22);
    vst1q_f32(p.add(44), c23);
    vst1q_f32(p.add(48), c30);
    vst1q_f32(p.add(52), c31);
    vst1q_f32(p.add(56), c32);
    vst1q_f32(p.add(60), c33);
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn micro_4x16_scalar(kc: usize, ap: &[f32], bp: &[f32], out: &mut [f32; MR * NR]) {
    out.fill(0.0);
    for p in 0..kc {
        let a_off = p * MR;
        let b_off = p * NR;
        let b = &bp[b_off..b_off + NR];
        for r in 0..MR {
            let av = ap[a_off + r];
            let dst = &mut out[r * NR..(r + 1) * NR];
            for col in 0..NR {
                dst[col] += av * b[col];
            }
        }
    }
}

#[inline]
fn micro_4x16(kc: usize, ap: &[f32], bp: &[f32], out: &mut [f32; MR * NR], use_avx2: bool) {
    debug_assert!(ap.len() >= kc * MR && bp.len() >= kc * NR);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        unsafe { micro_4x16_avx2(kc, ap.as_ptr(), bp.as_ptr(), out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx2;
        unsafe { micro_4x16_neon(kc, ap.as_ptr(), bp.as_ptr(), out) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = use_avx2;
        micro_4x16_scalar(kc, ap, bp, out);
    }
}

#[derive(Clone, Copy)]
struct MutF32Ptr(*mut f32);
unsafe impl Send for MutF32Ptr {}
unsafe impl Sync for MutF32Ptr {}

/// Writes a single `(mc × nc)` micro-panel product (`packed_a * packed_b`) into `c[i0..i0+mc, j0..j0+nc]`.
/// Safety: caller must ensure no two threads concurrently touch overlapping `(i, j)` cells of `c`.
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_panel(
    mc: usize,
    nc: usize,
    kc: usize,
    i0: usize,
    j0: usize,
    ldc: usize,
    alpha: f32,
    beta: f32,
    first_k: bool,
    packed_a: &[f32],
    packed_b: &[f32],
    c_ptr: *mut f32,
    use_avx2: bool,
) {
    let mut acc = [0f32; MR * NR];
    let n_strips = nc.div_ceil(NR);
    let m_strips = mc.div_ceil(MR);
    for js in 0..n_strips {
        let jc = js * NR;
        let rn = (nc - jc).min(NR);
        let bp = &packed_b[js * NR * kc..(js + 1) * NR * kc];
        for is in 0..m_strips {
            let ir = is * MR;
            let rm = (mc - ir).min(MR);
            let ap = &packed_a[is * MR * kc..(is + 1) * MR * kc];
            micro_4x16(kc, ap, bp, &mut acc, use_avx2);
            for r in 0..rm {
                let row_ptr = c_ptr.add((i0 + ir + r) * ldc + j0 + jc);
                let src = &acc[r * NR..r * NR + rn];
                if first_k {
                    if beta == 0.0 {
                        for col in 0..rn {
                            *row_ptr.add(col) = alpha * src[col];
                        }
                    } else {
                        for col in 0..rn {
                            let dst = row_ptr.add(col);
                            *dst = alpha * src[col] + beta * *dst;
                        }
                    }
                } else {
                    for col in 0..rn {
                        let dst = row_ptr.add(col);
                        *dst += alpha * src[col];
                    }
                }
            }
        }
    }
}

/// Cache-blocked tiled SIMD SGEMM fallback (AVX2/FMA on x86_64, NEON on aarch64, blocked scalar
/// elsewhere), scheduled on the persistent worker pool when the problem size warrants parallelism.
#[allow(clippy::too_many_arguments)]
fn sgemm_blocked(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let work = (m as u128) * (n as u128) * (k as u128);
    let c_ptr = MutF32Ptr(c.as_mut_ptr());

    if work < 262_144 {
        let mut pa = vec![0f32; MC.min(m).div_ceil(MR) * MR * KC.min(k)];
        let mut pb = vec![0f32; NC.min(n).div_ceil(NR) * NR * KC.min(k)];
        for p0 in (0..k).step_by(KC) {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            for j0 in (0..n).step_by(NC) {
                let nc = (n - j0).min(NC);
                let pb_len = nc.div_ceil(NR) * NR * kc;
                pack_b(tb, n, k, p0, kc, j0, nc, b, &mut pb[..pb_len]);
                for i0 in (0..m).step_by(MC) {
                    let mc = (m - i0).min(MC);
                    let pa_len = mc.div_ceil(MR) * MR * kc;
                    pack_a(ta, m, k, i0, mc, p0, kc, a, &mut pa[..pa_len]);
                    unsafe { kernel_panel(mc, nc, kc, i0, j0, n, alpha, beta, first_k, &pa[..pa_len], &pb[..pb_len], c_ptr.0, use_avx2) };
                }
            }
        }
        return;
    }

    // Parallelize over M-blocks (sharing packed B across cores) when M has enough tiles;
    // otherwise parallelize over cache-line-aligned N-panels (handles small-M / decode shapes).
    if m >= 2 * MR && m * 4 >= n {
        let m_blocks = m.div_ceil(MC);
        let mut pb = vec![0f32; NC.min(n).div_ceil(NR) * NR * KC.min(k)];
        for p0 in (0..k).step_by(KC) {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            for j0 in (0..n).step_by(NC) {
                let nc = (n - j0).min(NC);
                let pb_len = nc.div_ceil(NR) * NR * kc;
                pack_b(tb, n, k, p0, kc, j0, nc, b, &mut pb[..pb_len]);
                let pb_slice = &pb[..pb_len];
                pool::parallel_for(m_blocks, |mb| {
                    let i0 = mb * MC;
                    let mc = (m - i0).min(MC);
                    let mut pa = vec![0f32; mc.div_ceil(MR) * MR * kc];
                    pack_a(ta, m, k, i0, mc, p0, kc, a, &mut pa);
                    let cp = c_ptr;
                    unsafe { kernel_panel(mc, nc, kc, i0, j0, n, alpha, beta, first_k, &pa, pb_slice, cp.0, use_avx2) };
                });
            }
        }
    } else {
        let n_blocks = n.div_ceil(NC);
        let mut pa = vec![0f32; MC.min(m).div_ceil(MR) * MR * KC.min(k)];
        for p0 in (0..k).step_by(KC) {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            for i0 in (0..m).step_by(MC) {
                let mc = (m - i0).min(MC);
                let pa_len = mc.div_ceil(MR) * MR * kc;
                pack_a(ta, m, k, i0, mc, p0, kc, a, &mut pa[..pa_len]);
                let pa_slice = &pa[..pa_len];
                pool::parallel_for(n_blocks, |nb| {
                    let j0 = nb * NC;
                    let nc = (n - j0).min(NC);
                    let mut pb = vec![0f32; nc.div_ceil(NR) * NR * kc];
                    pack_b(tb, n, k, p0, kc, j0, nc, b, &mut pb);
                    let cp = c_ptr;
                    unsafe { kernel_panel(mc, nc, kc, i0, j0, n, alpha, beta, first_k, pa_slice, &pb, cp.0, use_avx2) };
                });
            }
        }
    }
}

/// `c = alpha · op(a) · op(b) + beta · c` for row-major f32 matrices, where op(a) is `m × k`
/// (`a` is `k × m` when `ta`), op(b) is `k × n` (`b` is `n × k` when `tb`) and `c` is `m × n`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    let a_req = m.checked_mul(k).expect("sgemm a dimensions overflow");
    let b_req = k.checked_mul(n).expect("sgemm b dimensions overflow");
    let c_req = m.checked_mul(n).expect("sgemm c dimensions overflow");
    assert!(a.len() >= a_req && b.len() >= b_req && c.len() >= c_req);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        if beta == 0.0 {
            c[..c_req].fill(0.0);
        } else {
            for v in &mut c[..c_req] {
                *v *= beta;
            }
        }
        return;
    }
    #[cfg(target_os = "macos")]
    {
        let (lda, ldb) = (if ta { m } else { k }, if tb { k } else { n });
        if m <= i32::MAX as usize
            && n <= i32::MAX as usize
            && k <= i32::MAX as usize
            && lda <= i32::MAX as usize
            && ldb <= i32::MAX as usize
        {
            unsafe {
                use accelerate::*;
                cblas_sgemm(ROW_MAJOR, if ta { TRANS } else { NO_TRANS }, if tb { TRANS } else { NO_TRANS }, m as i32, n as i32, k as i32, alpha, a.as_ptr(), lda as i32, b.as_ptr(), ldb as i32, beta, c.as_mut_ptr(), n as i32);
            }
            return;
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let work = (m as u128) * (n as u128) * (k as u128);
        if work >= 65_536 && ext_blas::try_sgemm(ta, tb, m, n, k, alpha, a, b, beta, c) {
            return;
        }
    }
    sgemm_blocked(ta, tb, m, n, k, alpha, a, b, beta, c);
}

/// Solve `a · x = b` for a symmetric positive-definite `a` (`n × n`, f64, row-major) and `b`
/// with `cols` right-hand sides (`n × cols`), by Cholesky. Returns None when `a` is not positive definite.
pub fn solve_spd(a: &[f64], n: usize, b: &[f64], cols: usize) -> Option<Vec<f64>> {
    let a_req = n.checked_mul(n)?;
    let b_req = n.checked_mul(cols)?;
    if a.len() < a_req || b.len() < b_req {
        return None;
    }
    if n == 0 {
        return Some(Vec::new());
    }
    let mut l = a[..a_req].to_vec();
    // Lower Cholesky factor in place (row-major).
    for j in 0..n {
        let mut d = l[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return None;
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        let (head, tail) = l.split_at_mut((j + 1) * n);
        let lj = &head[j * n..j * n + j];
        let rows: Vec<&mut [f64]> = tail.chunks_mut(n).collect();
        let work = |row: &mut [f64]| {
            let s: f64 = row[..j].iter().zip(lj).map(|(x, y)| x * y).sum();
            row[j] = (row[j] - s) / d;
        };
        if rows.len() > 256 {
            let workers = threads();
            let per = rows.len().div_ceil(workers);
            let mut rows = rows;
            std::thread::scope(|s| {
                while !rows.is_empty() {
                    let take = per.min(rows.len());
                    let part: Vec<&mut [f64]> = rows.drain(..take).collect();
                    s.spawn(move || part.into_iter().for_each(work));
                }
            });
        } else {
            rows.into_iter().for_each(work);
        }
    }
    // Forward then backward substitution, every right-hand side at once.
    let mut x = b[..b_req].to_vec();
    for i in 0..n {
        for k in 0..i {
            let f = l[i * n + k];
            if f != 0.0 {
                for c in 0..cols {
                    x[i * cols + c] -= f * x[k * cols + c];
                }
            }
        }
        let d = l[i * n + i];
        x[i * cols..(i + 1) * cols].iter_mut().for_each(|v| *v /= d);
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            let f = l[k * n + i];
            if f != 0.0 {
                for c in 0..cols {
                    x[i * cols + c] -= f * x[k * cols + c];
                }
            }
        }
        let d = l[i * n + i];
        x[i * cols..(i + 1) * cols].iter_mut().for_each(|v| *v /= d);
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_and_svd() {
        let m = Matrix { rows: 3, cols: 3, data: vec![2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0] };
        let (values, vectors) = eigh(&m, true);
        assert!((values[0] - 5.0).abs() < 1e-9 && (values[1] - 3.0).abs() < 1e-9 && (values[2] - 1.0).abs() < 1e-9);
        let v = vectors.unwrap();
        assert!((v.at(0, 2).abs() - 1.0).abs() < 1e-9);
        let (jv, _) = jacobi(&m, false);
        assert!((jv[1] - 3.0).abs() < 1e-9);
        let a = [3.0f32, 0.0, 0.0, 0.0, 4.0, 0.0];
        let s = singular_values(&a, 2, 3);
        assert!((s[0] - 4.0).abs() < 1e-6 && (s[1] - 3.0).abs() < 1e-6);
        let mut g = vec![0f64; 4];
        accumulate_gram(&a, 2, 3, false, &mut g);
        assert_eq!(g, vec![9.0, 0.0, 0.0, 16.0]);
    }

    fn ref_sgemm(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    let av = if ta { a[p * m + i] } else { a[i * k + p] };
                    let bv = if tb { b[j * k + p] } else { b[p * n + j] };
                    sum += av as f64 * bv as f64;
                }
                let idx = i * n + j;
                c[idx] = (alpha as f64 * sum + if beta == 0.0 { 0.0 } else { beta as f64 * c[idx] as f64 }) as f32;
            }
        }
    }

    #[test]
    fn sgemm_blocked_matches_reference_all_modes_and_shapes() {
        let gen = |len: usize, seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (((s >> 33) as i32 % 1000) as f32) * 0.002 - 1.0
                })
                .collect()
        };
        // Small inline, odd tails, multi-KC, M-parallel, and small-M/large-N parallel shapes.
        let shapes = [(1, 1, 1), (5, 19, 13), (70, 83, 270), (3, 300, 300), (140, 130, 65)];
        for &(m, n, k) in &shapes {
            let a = gen(m * k, 11 + m as u64);
            let b = gen(k * n, 29 + n as u64);
            let c0 = gen(m * n, 47 + k as u64);
            for ta in [false, true] {
                for tb in [false, true] {
                    for &(alpha, beta) in &[(1.0f32, 0.0f32), (0.75, 1.25)] {
                        let mut got = if beta == 0.0 { vec![f32::NAN; m * n] } else { c0.clone() };
                        let mut want = c0.clone();
                        sgemm_blocked(ta, tb, m, n, k, alpha, &a, &b, beta, &mut got);
                        ref_sgemm(ta, tb, m, n, k, alpha, &a, &b, beta, &mut want);
                        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                            assert!(g.is_finite() && (g - w).abs() < 1e-3, "shape=({m},{n},{k}) ta={ta} tb={tb} beta={beta} idx={idx}: got={g} want={w}");
                        }
                    }
                }
            }
        }
        // Concurrent multi-threaded callers must never deadlock or corrupt results.
        let a = gen(96 * 96, 101);
        let b = gen(96 * 96, 202);
        let mut want = vec![0.0f32; 96 * 96];
        ref_sgemm(false, true, 96, 96, 96, 1.0, &a, &b, 0.0, &mut want);
        std::thread::scope(|sc| {
            for _ in 0..4 {
                let (a, b, want) = (&a, &b, &want);
                sc.spawn(move || {
                    let mut c = vec![0.0f32; 96 * 96];
                    sgemm_blocked(false, true, 96, 96, 96, 1.0, a, b, 0.0, &mut c);
                    for (&g, &w) in c.iter().zip(want) {
                        assert!((g - w).abs() < 1e-3);
                    }
                });
            }
        });
    }
}
