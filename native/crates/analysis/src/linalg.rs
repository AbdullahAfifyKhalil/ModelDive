//! The linear algebra the analyses need: matrix products, symmetric eigenproblems, singular values.
//!
//! On macOS these call Apple's Accelerate framework, which ships with the system; elsewhere they
//! fall back to plain implementations here, which are correct but slower.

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

/// `c += a · aᵀ` when `transpose` is false (a is `rows × cols`, c is `rows × rows`),
/// or `c += aᵀ · a` when true (c is `cols × cols`). `a` is f32 row-major; `c` is f64.
pub fn accumulate_gram(a: &[f32], rows: usize, cols: usize, transpose: bool, c: &mut [f64]) {
    let side = if transpose { cols } else { rows };
    let c_len = side.checked_mul(side).expect("accumulate_gram output dimensions overflow");
    let a_len = rows.checked_mul(cols).expect("accumulate_gram input dimensions overflow");
    assert_eq!(c.len(), c_len);
    assert_eq!(a.len(), a_len);
    if rows == 0 || cols == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    if rows <= i32::MAX as usize && cols <= i32::MAX as usize {
        use accelerate::*;
        let mut out = vec![0f32; c_len];
        unsafe {
            if transpose {
                cblas_sgemm(ROW_MAJOR, TRANS, NO_TRANS, cols as i32, cols as i32, rows as i32, 1.0, a.as_ptr(), cols as i32, a.as_ptr(), cols as i32, 0.0, out.as_mut_ptr(), cols as i32);
            } else {
                cblas_sgemm(ROW_MAJOR, NO_TRANS, TRANS, rows as i32, rows as i32, cols as i32, 1.0, a.as_ptr(), cols as i32, a.as_ptr(), cols as i32, 0.0, out.as_mut_ptr(), rows as i32);
            }
        }
        for (dst, src) in c.iter_mut().zip(out) {
            *dst += src as f64;
        }
        return;
    }
    let workers = threads().clamp(1, side);
    let chunk = side.div_ceil(workers);
    std::thread::scope(|s| {
        for (w, block) in c.chunks_mut(chunk * side).enumerate() {
            s.spawn(move || {
                for (offset, out_row) in block.chunks_mut(side).enumerate() {
                    let i = w * chunk + offset;
                    for j in 0..side {
                        let mut sum = 0f64;
                        if transpose {
                            for r in 0..rows {
                                sum += a[r * cols + i] as f64 * a[r * cols + j] as f64;
                            }
                        } else {
                            let (x, y) = (&a[i * cols..(i + 1) * cols], &a[j * cols..(j + 1) * cols]);
                            sum = x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum();
                        }
                        out_row[j] += sum;
                    }
                }
            });
        }
    });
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
    for i in 0..a.rows {
        for k in 0..a.cols {
            let x = a.data[i * a.cols + k];
            if x == 0.0 {
                continue;
            }
            for j in 0..b.cols {
                c.data[i * b.cols + j] += x * b.data[k * b.cols + j];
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
    jacobi(matrix, vectors)
}

/// Cyclic Jacobi: slow for large matrices but simple and accurate; used where LAPACK is not available.
fn jacobi(matrix: &Matrix, vectors: bool) -> (Vec<f64>, Option<Matrix>) {
    let n = matrix.rows;
    let mut a = matrix.data.clone();
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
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
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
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
    if k == 0 {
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
    let workers = threads().clamp(1, m);
    let chunk = m.div_ceil(workers);
    std::thread::scope(|s| {
        for (w, block) in c[..c_req].chunks_mut(chunk * n).enumerate() {
            s.spawn(move || {
                let mut row = vec![0f32; n];
                for (off, out) in block.chunks_mut(n).enumerate() {
                    let i = w * chunk + off;
                    row.iter_mut().for_each(|v| *v = 0.0);
                    for p in 0..k {
                        let x = if ta { a[p * m + i] } else { a[i * k + p] };
                        if x == 0.0 {
                            continue;
                        }
                        if tb {
                            for (j, r) in row.iter_mut().enumerate() {
                                *r += x * b[j * k + p];
                            }
                        } else {
                            for (r, bv) in row.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                                *r += x * bv;
                            }
                        }
                    }
                    for (o, r) in out.iter_mut().zip(&row) {
                        *o = alpha * r + if beta == 0.0 { 0.0 } else { beta * *o };
                    }
                }
            });
        }
    });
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
}
