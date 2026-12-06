//! Round two extension M (ROADMAP 6u): numerical analysis, linear algebra, optimisation and
//! signal processing — 48 classical algorithms, each traced and independently verified.

use super::{e, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::f64::consts::{PI, TAU};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (m, k, n) = (a.len(), a[0].len(), b[0].len());
    let mut c = vec![vec![0.0; n]; m];
    for r in 0..m {
        for q in 0..k {
            for j in 0..n {
                c[r][j] += a[r][q] * b[q][j];
            }
        }
    }
    c
}

fn mat_t(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (m, n) = (a.len(), a[0].len());
    (0..n).map(|c| (0..m).map(|r| a[r][c]).collect()).collect()
}

fn max_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter().zip(b).flat_map(|(r1, r2)| r1.iter().zip(r2).map(|(x, y)| (x - y).abs())).fold(0.0f64, f64::max)
}

fn spd_mat(i: &Input) -> Vec<Vec<f64>> {
    let n = i.mat.r.clamp(3, 6);
    if i.mat.r == n && i.mat.c == n && i.mat.v.len() == n * n {
        let m = i.mat.rows();
        let mut s = vec![vec![0.0; n]; n];
        for r in 0..n {
            for c in 0..n {
                s[r][c] = 0.5 * (m[r][c] + m[c][r]);
            }
            s[r][r] += n as f64 + 2.0;
        }
        return s;
    }
    let mut g = Rng(i.seed ^ 0x59d);
    let b: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| g.f() - 0.5).collect()).collect();
    let mut a = mat_mul(&mat_t(&b), &b);
    for k in 0..n {
        a[k][k] += 2.0;
    }
    a
}

fn to_mat(v: &[Vec<f64>]) -> Mat {
    Mat { r: v.len(), c: v[0].len(), v: v.iter().flatten().copied().collect() }
}

fn solve_lin(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = (0..n).map(|r| a[r].iter().copied().chain(std::iter::once(b[r])).collect()).collect();
    for k in 0..n {
        let piv = (k..n).max_by(|&r1, &r2| m[r1][k].abs().total_cmp(&m[r2][k].abs())).unwrap();
        m.swap(k, piv);
        let d = m[k][k];
        if d.abs() < 1e-14 { continue; }
        for r in k + 1..n {
            let f = m[r][k] / d;
            for c in k..=n {
                m[r][c] -= f * m[k][c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|c| m[r][c] * x[c]).sum();
        x[r] = if m[r][r].abs() > 1e-14 { (m[r][n] - s) / m[r][r] } else { 0.0 };
    }
    x
}

// ---------- numerical & linear algebra (18) ----------

fn cholesky_ldlt(i: &Input, t: &mut Tracer) -> Res {
    let a = spd_mat(i);
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    let mut d = vec![0.0; n];
    for j in 0..n {
        l[j][j] = 1.0;
        let s: f64 = (0..j).map(|k| l[j][k] * l[j][k] * d[k]).sum();
        d[j] = a[j][j] - s;
        for r in j + 1..n {
            let s2: f64 = (0..j).map(|k| l[r][k] * l[j][k] * d[k]).sum();
            l[r][j] = (a[r][j] - s2) / d[j];
            t.op(1);
        }
    }
    let mut dm = vec![vec![0.0; n]; n];
    for k in 0..n { dm[k][k] = d[k]; }
    let rec = mat_mul(&mat_mul(&l, &dm), &mat_t(&l));
    let err = max_diff(&a, &rec);
    fin(t, format!("LDLᵀ reconstruction error {err:.2e}"), Frame::Matrix { m: to_mat(&l), hi: vec![] });
    Ok(obj! { "error" => err, "diag" => nums_json(&d), "verified" => err < 1e-9 })
}

fn householder_qr(i: &Input, t: &mut Tracer) -> Res {
    let a = spd_mat(i);
    let n = a.len();
    let mut r = a.clone();
    let mut q = vec![vec![0.0; n]; n];
    for k in 0..n { q[k][k] = 1.0; }
    for k in 0..n {
        let norm: f64 = (k..n).map(|j| r[j][k] * r[j][k]).sum::<f64>().sqrt();
        if norm < 1e-14 { continue; }
        let sign = if r[k][k] >= 0.0 { 1.0 } else { -1.0 };
        let mut v = vec![0.0; n - k];
        for j in 0..n - k { v[j] = r[k + j][k]; }
        v[0] += sign * norm;
        let v2: f64 = v.iter().map(|&x| x * x).sum();
        if v2 < 1e-30 { continue; }
        for c in k..n {
            let dot: f64 = (0..n - k).map(|j| v[j] * r[k + j][c]).sum::<f64>() * 2.0 / v2;
            for j in 0..n - k { r[k + j][c] -= dot * v[j]; t.op(1); }
        }
        for row in 0..n {
            let dot: f64 = (0..n - k).map(|j| q[row][k + j] * v[j]).sum::<f64>() * 2.0 / v2;
            for j in 0..n - k { q[row][k + j] -= dot * v[j]; }
        }
    }
    let rec = mat_mul(&q, &r);
    let qtq = mat_mul(&mat_t(&q), &q);
    let id: Vec<Vec<f64>> = (0..n).map(|x| (0..n).map(|y| (x == y) as u8 as f64).collect()).collect();
    let err = max_diff(&a, &rec).max(max_diff(&qtq, &id));
    fin(t, format!("Householder QR max error {err:.2e}"), Frame::Matrix { m: to_mat(&r), hi: vec![] });
    Ok(obj! { "error" => err, "verified" => err < 1e-9 })
}

fn givens_qr(i: &Input, t: &mut Tracer) -> Res {
    let a = spd_mat(i);
    let n = a.len();
    let mut r = a.clone();
    let mut q = vec![vec![0.0; n]; n];
    for k in 0..n { q[k][k] = 1.0; }
    for col in 0..n {
        for row in (col + 1..n).rev() {
            let (x, y) = (r[row - 1][col], r[row][col]);
            let hyp = x.hypot(y);
            if hyp < 1e-14 { continue; }
            let (c, s) = (x / hyp, y / hyp);
            for k in 0..n {
                let (u, v) = (r[row - 1][k], r[row][k]);
                r[row - 1][k] = c * u + s * v;
                r[row][k] = -s * u + c * v;
                t.op(1);
            }
            for k in 0..n {
                let (u, v) = (q[k][row - 1], q[k][row]);
                q[k][row - 1] = c * u + s * v;
                q[k][row] = -s * u + c * v;
            }
        }
    }
    let rec = mat_mul(&q, &r);
    let qtq = mat_mul(&mat_t(&q), &q);
    let id: Vec<Vec<f64>> = (0..n).map(|x| (0..n).map(|y| (x == y) as u8 as f64).collect()).collect();
    let err = max_diff(&a, &rec).max(max_diff(&qtq, &id));
    fin(t, format!("Givens QR max error {err:.2e}"), Frame::Matrix { m: to_mat(&r), hi: vec![] });
    Ok(obj! { "error" => err, "verified" => err < 1e-9 })
}

fn hessenberg_reduction(i: &Input, t: &mut Tracer) -> Res {
    let n = i.mat.r.clamp(4, 6);
    let mut g = Rng(i.seed ^ 0x4e55);
    let a: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| g.f() * 4.0 - 2.0).collect()).collect();
    let mut h = a.clone();
    let mut q = vec![vec![0.0; n]; n];
    for k in 0..n { q[k][k] = 1.0; }
    for k in 0..n.saturating_sub(2) {
        let len = n - k - 1;
        let mut v: Vec<f64> = (0..len).map(|j| h[k + 1 + j][k]).collect();
        let norm: f64 = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm < 1e-14 { continue; }
        v[0] += if v[0] >= 0.0 { norm } else { -norm };
        let v2: f64 = v.iter().map(|&x| x * x).sum();
        for c in 0..n {
            let d: f64 = (0..len).map(|j| v[j] * h[k + 1 + j][c]).sum::<f64>() * 2.0 / v2;
            for j in 0..len { h[k + 1 + j][c] -= d * v[j]; t.op(1); }
        }
        for r in 0..n {
            let d: f64 = (0..len).map(|j| h[r][k + 1 + j] * v[j]).sum::<f64>() * 2.0 / v2;
            for j in 0..len { h[r][k + 1 + j] -= d * v[j]; }
            let dq: f64 = (0..len).map(|j| q[r][k + 1 + j] * v[j]).sum::<f64>() * 2.0 / v2;
            for j in 0..len { q[r][k + 1 + j] -= dq * v[j]; }
        }
    }
    let sim = mat_mul(&mat_t(&q), &mat_mul(&a, &q));
    let sub_zero = (2..n).flat_map(|r| (0..r - 1).map(move |c| (r, c))).map(|(r, c)| h[r][c].abs()).fold(0.0f64, f64::max);
    let err = max_diff(&sim, &h).max(sub_zero);
    fin(t, format!("Hessenberg similarity QᵀAQ = H (err {err:.2e})"), Frame::Matrix { m: to_mat(&h), hi: vec![] });
    Ok(obj! { "error" => err, "verified" => err < 1e-9 })
}

fn bidiagonal_golub_kahan(i: &Input, t: &mut Tracer) -> Res {
    let n = i.mat.r.clamp(4, 6);
    let mut g = Rng(i.seed ^ 0xb1d1);
    let a: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| g.f() * 4.0 - 2.0).collect()).collect();
    let mut b = a.clone();
    let mut u = vec![vec![0.0; n]; n];
    let mut vmat = vec![vec![0.0; n]; n];
    for k in 0..n { u[k][k] = 1.0; vmat[k][k] = 1.0; }
    for k in 0..n {
        // Left Householder to zero column k below diagonal.
        let mut x: Vec<f64> = (k..n).map(|r| b[r][k]).collect();
        let nm: f64 = x.iter().map(|&z| z * z).sum::<f64>().sqrt();
        if nm > 1e-14 {
            x[0] += if x[0] >= 0.0 { nm } else { -nm };
            let x2: f64 = x.iter().map(|&z| z * z).sum();
            if x2 > 1e-30 {
                for c in k..n {
                    let d: f64 = (0..x.len()).map(|j| x[j] * b[k + j][c]).sum::<f64>() * 2.0 / x2;
                    for j in 0..x.len() { b[k + j][c] -= d * x[j]; t.op(1); }
                }
                for r in 0..n {
                    let d: f64 = (0..x.len()).map(|j| u[r][k + j] * x[j]).sum::<f64>() * 2.0 / x2;
                    for j in 0..x.len() { u[r][k + j] -= d * x[j]; }
                }
            }
        }
        // Right Householder to zero row k right of superdiagonal.
        if k + 2 < n {
            let mut y: Vec<f64> = (k + 1..n).map(|c| b[k][c]).collect();
            let nm: f64 = y.iter().map(|&z| z * z).sum::<f64>().sqrt();
            if nm > 1e-14 {
                y[0] += if y[0] >= 0.0 { nm } else { -nm };
                let y2: f64 = y.iter().map(|&z| z * z).sum();
                if y2 > 1e-30 {
                    for r in k..n {
                        let d: f64 = (0..y.len()).map(|j| b[r][k + 1 + j] * y[j]).sum::<f64>() * 2.0 / y2;
                        for j in 0..y.len() { b[r][k + 1 + j] -= d * y[j]; t.op(1); }
                    }
                    for r in 0..n {
                        let d: f64 = (0..y.len()).map(|j| vmat[r][k + 1 + j] * y[j]).sum::<f64>() * 2.0 / y2;
                        for j in 0..y.len() { vmat[r][k + 1 + j] -= d * y[j]; }
                    }
                }
            }
        }
    }
    let rec = mat_mul(&u, &mat_mul(&b, &mat_t(&vmat)));
    let off = (0..n).flat_map(|r| (0..n).map(move |c| (r, c))).filter(|&(r, c)| c != r && c != r + 1).map(|(r, c)| b[r][c].abs()).fold(0.0f64, f64::max);
    let err = max_diff(&a, &rec).max(off);
    fin(t, format!("Golub–Kahan bidiagonalisation UBVᵀ = A (err {err:.2e})"), Frame::Matrix { m: to_mat(&b), hi: vec![] });
    Ok(obj! { "error" => err, "verified" => err < 1e-9 })
}

fn schur_real(i: &Input, t: &mut Tracer) -> Res {
    // Real Schur decomposition of symmetric matrix via shifted QR with accumulated Q: QᵀAQ = T.
    let a = spd_mat(i);
    let n = a.len();
    let mut tk = a.clone();
    let mut q_acc = vec![vec![0.0; n]; n];
    for k in 0..n { q_acc[k][k] = 1.0; }
    // Deflated Wilkinson-shifted QR iteration for symmetric matrices (cubic convergence).
    let mut m = n;
    for _ in 0..200 {
        while m > 1 {
            let sub = (0..m - 1).map(|c| tk[m - 1][c].abs()).fold(0.0f64, f64::max);
            if sub < 1e-12 { m -= 1; } else { break; }
        }
        if m <= 1 { break; }
        // Wilkinson shift from trailing 2×2 block of active m×m principal submatrix.
        let (d0, d1, b) = (tk[m - 2][m - 2], tk[m - 1][m - 1], tk[m - 1][m - 2]);
        let delta = 0.5 * (d0 - d1);
        let sgn = if delta >= 0.0 { 1.0 } else { -1.0 };
        let shift = d1 - sgn * b * b / (delta.abs() + delta.hypot(b)).max(1e-30);
        for k in 0..m { tk[k][k] -= shift; }
        // Givens QR of active m×m leading block.
        let mut r = tk.clone();
        let mut q = vec![vec![0.0; n]; n];
        for k in 0..n { q[k][k] = 1.0; }
        for col in 0..m {
            for row in (col + 1..m).rev() {
                let (x, y) = (r[row - 1][col], r[row][col]);
                let hyp = x.hypot(y);
                if hyp < 1e-14 { continue; }
                let (c, s) = (x / hyp, y / hyp);
                for k in 0..n {
                    let (u, v) = (r[row - 1][k], r[row][k]);
                    r[row - 1][k] = c * u + s * v;
                    r[row][k] = -s * u + c * v;
                }
                for k in 0..n {
                    let (u, v) = (q[k][row - 1], q[k][row]);
                    q[k][row - 1] = c * u + s * v;
                    q[k][row] = -s * u + c * v;
                }
            }
        }
        tk = mat_mul(&r, &q);
        for k in 0..m { tk[k][k] += shift; }
        q_acc = mat_mul(&q_acc, &q);
        t.op((m * m) as u64);
    }
    let rec = mat_mul(&q_acc, &mat_mul(&tk, &mat_t(&q_acc)));
    let err = max_diff(&a, &rec);
    let mut diag: Vec<f64> = (0..n).map(|k| tk[k][k]).collect();
    diag.sort_by(f64::total_cmp);
    let ref_e = super::r2c::jacobi_eigs(&to_mat(&a));
    let e_err = diag.iter().zip(&ref_e).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
    fin(t, format!("Real Schur QᵀAQ = T (eig error {e_err:.2e})"), Frame::Matrix { m: to_mat(&tk), hi: vec![] });
    Ok(obj! { "error" => err, "eig_error" => e_err, "verified" => err < 1e-8 && e_err < 1e-6 })
}

fn pseudo_inverse(i: &Input, t: &mut Tracer) -> Res {
    // Tall 4×3 full-rank matrix A: A⁺ = (AᵀA)⁻¹ Aᵀ, verified against all 4 Moore–Penrose axioms.
    let mut g = Rng(i.seed ^ 0x91a7);
    let (m, n) = (4usize, 3usize);
    let a: Vec<Vec<f64>> = (0..m).map(|r| (0..n).map(|c| g.f() * 2.0 - 1.0 + if r == c { 2.0 } else { 0.0 }).collect()).collect();
    let at = mat_t(&a);
    let ata = mat_mul(&at, &a);
    let mut a_pinv = vec![vec![0.0; m]; n];
    for col in 0..m {
        let rhs: Vec<f64> = (0..n).map(|r| at[r][col]).collect();
        let sol = solve_lin(&ata, &rhs);
        for r in 0..n { a_pinv[r][col] = sol[r]; }
        t.op((n * n) as u64);
    }
    let aa_p = mat_mul(&a, &a_pinv);
    let a_pa = mat_mul(&a_pinv, &a);
    let ax1 = max_diff(&mat_mul(&aa_p, &a), &a);
    let ax2 = max_diff(&mat_mul(&a_pa, &a_pinv), &a_pinv);
    let ax3 = max_diff(&aa_p, &mat_t(&aa_p));
    let ax4 = max_diff(&a_pa, &mat_t(&a_pa));
    let err = ax1.max(ax2).max(ax3).max(ax4);
    fin(t, format!("Moore–Penrose A⁺ verified on all 4 axioms (max {err:.2e})"), Frame::Matrix { m: to_mat(&a_pinv), hi: vec![] });
    Ok(obj! { "axiom_error" => err, "verified" => err < 1e-9 })
}

fn strassen_winograd(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x577a);
    let n = 8usize;
    let a: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| (g.below(11) as f64) - 5.0).collect()).collect();
    let b: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| (g.below(11) as f64) - 5.0).collect()).collect();
    fn add_m(x: &[Vec<f64>], y: &[Vec<f64>], s: f64) -> Vec<Vec<f64>> {
        let n = x.len();
        (0..n).map(|r| (0..n).map(|c| x[r][c] + s * y[r][c]).collect()).collect()
    }
    fn wino(a: &[Vec<f64>], b: &[Vec<f64>], t: &mut Tracer) -> Vec<Vec<f64>> {
        let n = a.len();
        if n <= 2 {
            t.op((n * n * n) as u64);
            return mat_mul(a, b);
        }
        let h = n / 2;
        let sub = |m: &[Vec<f64>], r0: usize, c0: usize| -> Vec<Vec<f64>> { (0..h).map(|r| m[r0 + r][c0..c0 + h].to_vec()).collect() };
        let (a11, a12, a21, a22) = (sub(a, 0, 0), sub(a, 0, h), sub(a, h, 0), sub(a, h, h));
        let (b11, b12, b21, b22) = (sub(b, 0, 0), sub(b, 0, h), sub(b, h, 0), sub(b, h, h));
        // Winograd 15-addition variant (7 multiplications).
        let s1 = add_m(&a21, &a22, 1.0);
        let s2 = add_m(&s1, &a11, -1.0);
        let s3 = add_m(&a11, &a21, -1.0);
        let s4 = add_m(&a12, &s2, -1.0);
        let t1 = add_m(&b12, &b11, -1.0);
        let t2 = add_m(&b22, &t1, -1.0);
        let t3 = add_m(&b22, &b12, -1.0);
        let t4 = add_m(&t2, &b21, -1.0);
        let m1 = wino(&a11, &b11, t);
        let m2 = wino(&a12, &b21, t);
        let m3 = wino(&s4, &b22, t);
        let m4 = wino(&a22, &t4, t);
        let m5 = wino(&s1, &t1, t);
        let m6 = wino(&s2, &t2, t);
        let m7 = wino(&s3, &t3, t);
        let u1 = add_m(&m1, &m2, 1.0);
        let u2 = add_m(&m1, &m6, 1.0);
        let u3 = add_m(&u2, &m7, 1.0);
        let u4 = add_m(&u2, &m5, 1.0);
        let u5 = add_m(&u4, &m3, 1.0);
        let u6 = add_m(&u3, &m4, -1.0);
        let u7 = add_m(&u3, &m5, 1.0);
        let mut c = vec![vec![0.0; n]; n];
        for r in 0..h {
            for col in 0..h {
                c[r][col] = u1[r][col];
                c[r][h + col] = u5[r][col];
                c[h + r][col] = u6[r][col];
                c[h + r][h + col] = u7[r][col];
            }
        }
        c
    }
    let got = wino(&a, &b, t);
    let want = mat_mul(&a, &b);
    let err = max_diff(&got, &want);
    fin(t, format!("Strassen–Winograd 8×8 matmul error {err:.2e}"), Frame::Matrix { m: to_mat(&got), hi: vec![] });
    Ok(obj! { "error" => err, "verified" => err < 1e-9 })
}

fn sherman_morrison(i: &Input, t: &mut Tracer) -> Res {
    let a = spd_mat(i);
    let n = a.len();
    let mut a_inv = vec![vec![0.0; n]; n];
    for col in 0..n {
        let mut e_col = vec![0.0; n];
        e_col[col] = 1.0;
        let x = solve_lin(&a, &e_col);
        for r in 0..n { a_inv[r][col] = x[r]; }
    }
    let mut g = Rng(i.seed ^ 0x54e7);
    let u: Vec<f64> = (0..n).map(|_| g.f() - 0.5).collect();
    let v: Vec<f64> = (0..n).map(|_| g.f() - 0.5).collect();
    // (A + u vᵀ)⁻¹ = A⁻¹ − (A⁻¹ u vᵀ A⁻¹) / (1 + vᵀ A⁻¹ u)
    let aiu: Vec<f64> = (0..n).map(|r| (0..n).map(|c| a_inv[r][c] * u[c]).sum()).collect();
    let vtai: Vec<f64> = (0..n).map(|c| (0..n).map(|r| v[r] * a_inv[r][c]).sum()).collect();
    let denom = 1.0 + (0..n).map(|k| v[k] * aiu[k]).sum::<f64>();
    let mut updated = a_inv.clone();
    for r in 0..n {
        for c in 0..n {
            updated[r][c] -= aiu[r] * vtai[c] / denom;
            t.op(1);
        }
    }
    let mut a_new = a.clone();
    for r in 0..n {
        for c in 0..n {
            a_new[r][c] += u[r] * v[c];
        }
    }
    let prod = mat_mul(&a_new, &updated);
    let id: Vec<Vec<f64>> = (0..n).map(|x| (0..n).map(|y| (x == y) as u8 as f64).collect()).collect();
    let err = max_diff(&prod, &id);
    fin(t, format!("Sherman–Morrison rank-1 inverse error {err:.2e}"), Frame::Matrix { m: to_mat(&updated), hi: vec![] });
    Ok(obj! { "error" => err, "verified" => err < 1e-9 })
}

fn barycentric_lagrange(_i: &Input, t: &mut Tracer) -> Res {
    let n = 12usize;
    let xs: Vec<f64> = (0..n).map(|k| (PI * k as f64 / (n - 1) as f64).cos()).collect();
    let f = |x: f64| 1.0 / (1.0 + 4.0 * x * x);
    let ys: Vec<f64> = xs.iter().map(|&x| f(x)).collect();
    let mut w = vec![1.0; n];
    for j in 0..n {
        for k in 0..n {
            if j != k {
                w[j] /= xs[j] - xs[k];
                t.op(1);
            }
        }
    }
    let eval = |x: f64| -> f64 {
        for j in 0..n {
            if (x - xs[j]).abs() < 1e-14 {
                return ys[j];
            }
        }
        let (mut num, mut den) = (0.0, 0.0);
        for j in 0..n {
            let term = w[j] / (x - xs[j]);
            num += term * ys[j];
            den += term;
        }
        num / den
    };
    let mut max_err = 0.0f64;
    let mut xy = Vec::new();
    for s in 0..=40 {
        let x = -1.0 + 2.0 * s as f64 / 40.0;
        let y = eval(x);
        max_err = max_err.max((y - f(x)).abs());
        xy.push([x, y]);
    }
    fin(t, format!("barycentric Lagrange on Chebyshev nodes (err {max_err:.2e})"), Frame::Series { xy, marks: xs.iter().zip(&ys).map(|(&x, &y)| [x, y]).collect() });
    Ok(obj! { "max_error" => max_err, "verified" => max_err < 0.05 })
}

fn chebyshev_diff(_i: &Input, t: &mut Tracer) -> Res {
    // Trefethen's spectral Chebyshev differentiation matrix D_N on f(x) = exp(x) sin(x).
    let n = 12usize;
    let xs: Vec<f64> = (0..=n).map(|j| (PI * j as f64 / n as f64).cos()).collect();
    let c = |j: usize| if j == 0 || j == n { 2.0 } else { 1.0 };
    let mut d = vec![vec![0.0; n + 1]; n + 1];
    for r in 0..=n {
        for col in 0..=n {
            if r != col {
                let sign = if (r + col) % 2 == 0 { 1.0 } else { -1.0 };
                d[r][col] = (c(r) / c(col)) * sign / (xs[r] - xs[col]);
                t.op(1);
            }
        }
        d[r][r] = -d[r].iter().sum::<f64>();
    }
    let f = |x: f64| x.exp() * x.sin();
    let df = |x: f64| x.exp() * (x.sin() + x.cos());
    let fv: Vec<f64> = xs.iter().map(|&x| f(x)).collect();
    let got: Vec<f64> = (0..=n).map(|r| (0..=n).map(|col| d[r][col] * fv[col]).sum()).collect();
    let err = xs.iter().zip(&got).map(|(&x, &g)| (g - df(x)).abs()).fold(0.0f64, f64::max);
    fin(t, format!("Chebyshev spectral derivative error {err:.2e}"), Frame::Series { xy: xs.iter().zip(&got).map(|(&x, &y)| [x, y]).collect(), marks: vec![] });
    Ok(obj! { "max_error" => err, "verified" => err < 1e-7 })
}

fn hermite_interpolation(_i: &Input, t: &mut Tracer) -> Res {
    // Cubic Hermite spline matching f(x)=sin(x) and f'(x)=cos(x) on 5 knots in [0, π].
    let knots = [0.0, 0.75, 1.5, 2.25, PI];
    let eval = |x: f64| -> f64 {
        let seg = (0..knots.len() - 1).find(|&k| x <= knots[k + 1] + 1e-12).unwrap_or(knots.len() - 2);
        let (x0, x1) = (knots[seg], knots[seg + 1]);
        let h = x1 - x0;
        let s = (x - x0) / h;
        let (h00, h10, h01, h11) = (2.0 * s * s * s - 3.0 * s * s + 1.0, s * s * s - 2.0 * s * s + s, -2.0 * s * s * s + 3.0 * s * s, s * s * s - s * s);
        h00 * x0.sin() + h10 * h * x0.cos() + h01 * x1.sin() + h11 * h * x1.cos()
    };
    let mut err = 0.0f64;
    let mut xy = Vec::new();
    for k in 0..=40 {
        let x = PI * k as f64 / 40.0;
        let y = eval(x);
        t.op(1);
        err = err.max((y - x.sin()).abs());
        xy.push([x, y]);
    }
    fin(t, format!("cubic Hermite spline max error {err:.2e}"), Frame::Series { xy, marks: knots.iter().map(|&x| [x, x.sin()]).collect() });
    Ok(obj! { "max_error" => err, "verified" => err < 1e-3 })
}

fn gauss_chebyshev(_i: &Input, t: &mut Tracer) -> Res {
    // ∫_{-1}^{1} f(x)/√(1-x²) dx ≈ (π/n) Σ f(cos((2k-1)π/(2n))) for f(x) = x⁴ → 3π/8.
    let n = 8usize;
    let mut sum = 0.0;
    let mut marks = Vec::new();
    for k in 1..=n {
        let x = ((2 * k - 1) as f64 * PI / (2 * n) as f64).cos();
        let fx = x.powi(4);
        sum += fx;
        marks.push([x, fx]);
        t.op(1);
    }
    let val = sum * PI / n as f64;
    let exact = 3.0 * PI / 8.0;
    let err = (val - exact).abs();
    fin(t, format!("Gauss–Chebyshev = {val:.10} (err {err:.2e})"), Frame::Series { xy: marks.clone(), marks });
    Ok(obj! { "integral" => val, "exact" => exact, "verified" => err < 1e-12 })
}

fn boole_rule(_i: &Input, t: &mut Tracer) -> Res {
    // Composite Boole's 5-point rule (exact for polynomials up to degree 5) on ∫_0^2 (x⁵ + 3x² + 1) dx.
    let f = |x: f64| x.powi(5) + 3.0 * x * x + 1.0;
    let exact = 2.0f64.powi(6) / 6.0 + 2.0f64.powi(3) + 2.0;
    let panels = 4usize;
    let h = 2.0 / (4 * panels) as f64;
    let mut sum = 0.0;
    let mut xy = Vec::new();
    for p in 0..panels {
        let x0 = (4 * p) as f64 * h;
        let ys = [f(x0), f(x0 + h), f(x0 + 2.0 * h), f(x0 + 3.0 * h), f(x0 + 4.0 * h)];
        sum += (2.0 * h / 45.0) * (7.0 * ys[0] + 32.0 * ys[1] + 12.0 * ys[2] + 32.0 * ys[3] + 7.0 * ys[4]);
        xy.push([x0, ys[0]]);
        t.op(5);
    }
    let err = (sum - exact).abs();
    fin(t, format!("Boole's 5-point quadrature = {sum:.10} (err {err:.2e})"), Frame::Series { xy, marks: vec![] });
    Ok(obj! { "integral" => sum, "exact" => exact, "verified" => err < 1e-11 })
}

fn adams_bashforth(_i: &Input, t: &mut Tracer) -> Res {
    // 4-step Adams–Bashforth on y' = -y, y(0) = 1 → y(2) = e^{-2}. Seeded with 3 RK4 steps.
    let f = |y: f64| -y;
    let h = 0.05;
    let steps = 40usize;
    let mut y = vec![1.0];
    let mut fv = vec![f(1.0)];
    for _ in 0..3 {
        let yn = *y.last().unwrap();
        let k1 = f(yn);
        let k2 = f(yn + 0.5 * h * k1);
        let k3 = f(yn + 0.5 * h * k2);
        let k4 = f(yn + h * k3);
        let y_next = yn + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        y.push(y_next);
        fv.push(f(y_next));
    }
    for _ in 3..steps {
        let m = fv.len();
        let yn = y[m - 1] + (h / 24.0) * (55.0 * fv[m - 1] - 59.0 * fv[m - 2] + 37.0 * fv[m - 3] - 9.0 * fv[m - 4]);
        y.push(yn);
        fv.push(f(yn));
        t.op(1);
    }
    let exact = (-2.0f64).exp();
    let err = (*y.last().unwrap() - exact).abs();
    let xy: Vec<[f64; 2]> = y.iter().enumerate().map(|(k, &v)| [k as f64 * h, v]).collect();
    fin(t, format!("AB4 ODE at t=2: {:.6} vs exact {exact:.6} (err {err:.2e})", y.last().unwrap()), Frame::Series { xy, marks: vec![] });
    Ok(obj! { "value" => *y.last().unwrap(), "exact" => exact, "verified" => err < 1e-5 })
}

fn crank_nicolson(_i: &Input, t: &mut Tracer) -> Res {
    // 1-D heat equation u_t = u_xx on [0, 1], Dirichlet 0 BCs, u(x,0) = sin(π x) → exact e^{-π² t} sin(π x).
    let m = 20usize; // interior points 1..=m
    let dx = 1.0 / (m + 1) as f64;
    let dt = 0.005;
    let r = dt / (2.0 * dx * dx);
    let mut u: Vec<f64> = (1..=m).map(|k| (PI * k as f64 * dx).sin()).collect();
    let steps = 20usize;
    for _ in 0..steps {
        let mut rhs = vec![0.0; m];
        for k in 0..m {
            let ul = if k == 0 { 0.0 } else { u[k - 1] };
            let ur = if k + 1 == m { 0.0 } else { u[k + 1] };
            rhs[k] = r * ul + (1.0 - 2.0 * r) * u[k] + r * ur;
        }
        // Thomas tridiagonal solve for (-r, 1+2r, -r).
        let mut diag = vec![1.0 + 2.0 * r; m];
        for k in 1..m {
            let f = -r / diag[k - 1];
            diag[k] -= f * (-r);
            rhs[k] -= f * rhs[k - 1];
            t.op(1);
        }
        u[m - 1] = rhs[m - 1] / diag[m - 1];
        for k in (0..m - 1).rev() {
            u[k] = (rhs[k] + r * u[k + 1]) / diag[k];
        }
    }
    let t_end = steps as f64 * dt;
    let err = (0..m).map(|k| (u[k] - (-PI * PI * t_end).exp() * (PI * (k + 1) as f64 * dx).sin()).abs()).fold(0.0f64, f64::max);
    let xy: Vec<[f64; 2]> = (0..m).map(|k| [(k + 1) as f64 * dx, u[k]]).collect();
    fin(t, format!("Crank–Nicolson heat PDE error {err:.2e}"), Frame::Series { xy, marks: vec![] });
    Ok(obj! { "max_error" => err, "verified" => err < 5e-3 })
}

fn steffensen_root(_i: &Input, t: &mut Tracer) -> Res {
    // Root of f(x) = cos(x) − x near 0.7390851332 using derivative-free Steffensen iteration.
    let f = |x: f64| x.cos() - x;
    let mut x = 0.5f64;
    let mut hist = vec![x];
    for _ in 0..20 {
        let fx = f(x);
        if fx.abs() < 1e-13 { break; }
        let g = (f(x + fx) - fx) / fx;
        x -= fx / g;
        hist.push(x);
        t.op(2);
    }
    let res = f(x).abs();
    fin(t, format!("Steffensen root x = {x:.10} in {} steps", hist.len() - 1), Frame::arr(&hist, &[], &[]));
    Ok(obj! { "root" => x, "residual" => res, "verified" => res < 1e-11 })
}

fn aitken_delta2(_i: &Input, t: &mut Tracer) -> Res {
    // Accelerate Leibniz series π/4 = Σ (-1)^k / (2k+1) using Aitken Δ².
    let mut s = Vec::new();
    let mut acc = 0.0;
    for k in 0..30 {
        acc += if k % 2 == 0 { 1.0 } else { -1.0 } / (2 * k + 1) as f64;
        s.push(acc);
    }
    let mut accel = Vec::new();
    for k in 0..s.len() - 2 {
        let d1 = s[k + 1] - s[k];
        let d2 = s[k + 2] - 2.0 * s[k + 1] + s[k];
        accel.push(s[k] - d1 * d1 / d2);
        t.op(1);
    }
    let exact = PI / 4.0;
    let raw_err = (*s.last().unwrap() - exact).abs();
    let acc_err = (*accel.last().unwrap() - exact).abs();
    fin(t, format!("Aitken Δ² cut π/4 error from {raw_err:.2e} to {acc_err:.2e}"), Frame::arr(&accel, &[], &[]));
    Ok(obj! { "raw_error" => raw_err, "aitken_error" => acc_err, "verified" => acc_err < raw_err * 0.05 })
}

// ---------- optimisation (14) ----------

fn rosen(x: &[f64]) -> f64 {
    let (a, b) = (1.0 - x[0], x[1] - x[0] * x[0]);
    a * a + 100.0 * b * b
}

fn rosen_grad(x: &[f64]) -> [f64; 2] {
    [-2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]), 200.0 * (x[1] - x[0] * x[0])]
}

fn l_bfgs(_i: &Input, t: &mut Tracer) -> Res {
    let m = 5usize;
    let mut x = [-1.2, 1.0];
    let mut g = rosen_grad(&x);
    let mut ss: Vec<[f64; 2]> = Vec::new();
    let mut ys: Vec<[f64; 2]> = Vec::new();
    let mut vals = vec![rosen(&x)];
    for _ in 0..160 {
        let gnorm = g[0].hypot(g[1]);
        if gnorm < 1e-9 { break; }
        // Two-loop L-BFGS recursion.
        let mut q = g;
        let k = ss.len();
        let mut alpha = vec![0.0; k];
        let mut rho = vec![0.0; k];
        for j in (0..k).rev() {
            let sy = ss[j][0] * ys[j][0] + ss[j][1] * ys[j][1];
            rho[j] = if sy.abs() > 1e-18 { 1.0 / sy } else { 0.0 };
            alpha[j] = rho[j] * (ss[j][0] * q[0] + ss[j][1] * q[1]);
            q[0] -= alpha[j] * ys[j][0];
            q[1] -= alpha[j] * ys[j][1];
        }
        let gamma = if k > 0 {
            let yy = ys[k - 1][0] * ys[k - 1][0] + ys[k - 1][1] * ys[k - 1][1];
            let sy = ss[k - 1][0] * ys[k - 1][0] + ss[k - 1][1] * ys[k - 1][1];
            if yy > 1e-18 { sy / yy } else { 1.0 }
        } else {
            1.0 / gnorm.max(1.0)
        };
        let mut r = [gamma * q[0], gamma * q[1]];
        for j in 0..k {
            let beta = rho[j] * (ys[j][0] * r[0] + ys[j][1] * r[1]);
            r[0] += ss[j][0] * (alpha[j] - beta);
            r[1] += ss[j][1] * (alpha[j] - beta);
        }
        let mut d = [-r[0], -r[1]];
        if d[0] * g[0] + d[1] * g[1] >= 0.0 {
            d = [-g[0] / gnorm, -g[1] / gnorm];
        }
        // Armijo backtracking.
        let f0 = rosen(&x);
        let dg = d[0] * g[0] + d[1] * g[1];
        let mut step = 1.0;
        while step > 1e-14 {
            let nx = [x[0] + step * d[0], x[1] + step * d[1]];
            if rosen(&nx) <= f0 + 1e-4 * step * dg {
                break;
            }
            step *= 0.5;
        }
        let nx = [x[0] + step * d[0], x[1] + step * d[1]];
        let ng = rosen_grad(&nx);
        let sk = [nx[0] - x[0], nx[1] - x[1]];
        let yk = [ng[0] - g[0], ng[1] - g[1]];
        if sk[0] * yk[0] + sk[1] * yk[1] > 1e-14 {
            if ss.len() == m { ss.remove(0); ys.remove(0); }
            ss.push(sk);
            ys.push(yk);
        }
        x = nx;
        g = ng;
        vals.push(rosen(&x));
        t.op(1);
    }
    let err = (x[0] - 1.0).hypot(x[1] - 1.0);
    fin(t, format!("L-BFGS reached ({:.4}, {:.4}) on Rosenbrock", x[0], x[1]), Frame::Series { xy: vals.iter().enumerate().map(|(k, &v)| [k as f64, v.max(1e-12).log10()]).collect(), marks: vec![] });
    Ok(obj! { "x" => nums_json(&x), "value" => rosen(&x), "verified" => err < 1e-4 })
}

fn cg_nonlinear(_i: &Input, t: &mut Tracer) -> Res {
    // Polak–Ribière+ nonlinear CG on Rosenbrock.
    let mut x = [-1.0, 1.0];
    let mut g = rosen_grad(&x);
    let mut d = [-g[0], -g[1]];
    let mut vals = vec![rosen(&x)];
    for _ in 0..400 {
        if g[0].hypot(g[1]) < 1e-7 { break; }
        let f0 = rosen(&x);
        let dg = d[0] * g[0] + d[1] * g[1];
        if dg >= 0.0 { d = [-g[0], -g[1]]; }
        let dg = d[0] * g[0] + d[1] * g[1];
        let mut step = 1.0;
        while step > 1e-12 {
            let nx = [x[0] + step * d[0], x[1] + step * d[1]];
            if rosen(&nx) <= f0 + 1e-4 * step * dg { break; }
            step *= 0.5;
        }
        x = [x[0] + step * d[0], x[1] + step * d[1]];
        let ng = rosen_grad(&x);
        let g2 = (g[0] * g[0] + g[1] * g[1]).max(1e-18);
        let beta = ((ng[0] * (ng[0] - g[0]) + ng[1] * (ng[1] - g[1])) / g2).max(0.0);
        d = [-ng[0] + beta * d[0], -ng[1] + beta * d[1]];
        g = ng;
        vals.push(rosen(&x));
        t.op(1);
    }
    let err = (x[0] - 1.0).hypot(x[1] - 1.0);
    fin(t, format!("Polak–Ribière CG reached ({:.4}, {:.4})", x[0], x[1]), Frame::Series { xy: vals.iter().enumerate().map(|(k, &v)| [k as f64, v.max(1e-12).log10()]).collect(), marks: vec![] });
    Ok(obj! { "x" => nums_json(&x), "verified" => err < 1e-2 })
}

fn levenberg_marquardt(_i: &Input, t: &mut Tracer) -> Res {
    // Fit y = a * exp(b * x) to data from true (a=2.5, b=-0.7).
    let xs: Vec<f64> = (0..12).map(|k| k as f64 * 0.3).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| 2.5 * (-0.7 * x).exp()).collect();
    let mut p = [1.0, -0.2];
    let mut lam = 1e-2;
    let loss = |p: [f64; 2]| xs.iter().zip(&ys).map(|(&x, &y)| (p[0] * (p[1] * x).exp() - y).powi(2)).sum::<f64>();
    let mut hist = vec![loss(p)];
    for _ in 0..40 {
        let mut jtj = [[0.0; 2]; 2];
        let mut jtr = [0.0; 2];
        for (&x, &y) in xs.iter().zip(&ys) {
            let ex = (p[1] * x).exp();
            let r = p[0] * ex - y;
            let j0 = ex;
            let j1 = p[0] * x * ex;
            jtj[0][0] += j0 * j0;
            jtj[0][1] += j0 * j1;
            jtj[1][0] += j1 * j0;
            jtj[1][1] += j1 * j1;
            jtr[0] += j0 * r;
            jtr[1] += j1 * r;
        }
        let a00 = jtj[0][0] + lam * (jtj[0][0] + 1e-6);
        let a11 = jtj[1][1] + lam * (jtj[1][1] + 1e-6);
        let a01 = jtj[0][1];
        let det = a00 * a11 - a01 * a01;
        let dx0 = -(a11 * jtr[0] - a01 * jtr[1]) / det;
        let dx1 = -(-a01 * jtr[0] + a00 * jtr[1]) / det;
        let np = [p[0] + dx0, p[1] + dx1];
        if loss(np) < loss(p) {
            p = np;
            lam *= 0.3;
        } else {
            lam *= 3.0;
        }
        hist.push(loss(p));
        t.op(1);
    }
    let ok = (p[0] - 2.5).abs() < 1e-6 && (p[1] + 0.7).abs() < 1e-6;
    fin(t, format!("LM fit a={:.4}, b={:.4} (true 2.5, -0.7)", p[0], p[1]), Frame::Series { xy: xs.iter().map(|&x| [x, p[0] * (p[1] * x).exp()]).collect(), marks: xs.iter().zip(&ys).map(|(&x, &y)| [x, y]).collect() });
    Ok(obj! { "params" => nums_json(&p), "loss" => loss(p), "verified" => ok })
}

fn gauss_newton(_i: &Input, t: &mut Tracer) -> Res {
    // Fit y = a * x / (b + x) (Michaelis–Menten) from true (a=3.0, b=1.5).
    let xs: Vec<f64> = (1..=10).map(|k| k as f64 * 0.5).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| 3.0 * x / (1.5 + x)).collect();
    let mut p = [2.0, 0.8];
    for _ in 0..20 {
        let mut jtj = [[0.0; 2]; 2];
        let mut jtr = [0.0; 2];
        for (&x, &y) in xs.iter().zip(&ys) {
            let d = p[1] + x;
            let r = p[0] * x / d - y;
            let j0 = x / d;
            let j1 = -p[0] * x / (d * d);
            jtj[0][0] += j0 * j0;
            jtj[0][1] += j0 * j1;
            jtj[1][0] += j1 * j0;
            jtj[1][1] += j1 * j1;
            jtr[0] += j0 * r;
            jtr[1] += j1 * r;
        }
        let det = jtj[0][0] * jtj[1][1] - jtj[0][1] * jtj[1][0];
        p[0] -= (jtj[1][1] * jtr[0] - jtj[0][1] * jtr[1]) / det;
        p[1] -= (-jtj[1][0] * jtr[0] + jtj[0][0] * jtr[1]) / det;
        t.op(1);
    }
    let ok = (p[0] - 3.0).abs() < 1e-6 && (p[1] - 1.5).abs() < 1e-6;
    fin(t, format!("Gauss–Newton fit a={:.4}, b={:.4}", p[0], p[1]), Frame::Series { xy: xs.iter().map(|&x| [x, p[0] * x / (p[1] + x)]).collect(), marks: xs.iter().zip(&ys).map(|(&x, &y)| [x, y]).collect() });
    Ok(obj! { "params" => nums_json(&p), "verified" => ok })
}

fn powell_direction_set(_i: &Input, t: &mut Tracer) -> Res {
    // Derivative-free Powell conjugate direction search on a rotated quadratic bowl.
    let f = |x: [f64; 2]| 3.0 * (x[0] - 2.0).powi(2) + 2.0 * (x[0] - 2.0) * (x[1] + 1.0) + 5.0 * (x[1] + 1.0).powi(2);
    let line_min = |x: [f64; 2], d: [f64; 2], t: &mut Tracer| -> f64 {
        let (mut a, mut b) = (-5.0, 5.0);
        let gr = 0.6180339887498949;
        for _ in 0..45 {
            let c = b - gr * (b - a);
            let e = a + gr * (b - a);
            t.op(2);
            if f([x[0] + c * d[0], x[1] + c * d[1]]) < f([x[0] + e * d[0], x[1] + e * d[1]]) { b = e; } else { a = c; }
        }
        0.5 * (a + b)
    };
    let mut x = [-4.0, 4.0];
    let mut dirs = [[1.0, 0.0], [0.0, 1.0]];
    let mut path = vec![x];
    for _ in 0..10 {
        let x0 = x;
        for d in &dirs {
            let a = line_min(x, *d, t);
            x = [x[0] + a * d[0], x[1] + a * d[1]];
            path.push(x);
        }
        let nd = [x[0] - x0[0], x[1] - x0[1]];
        if nd[0].hypot(nd[1]) < 1e-9 { break; }
        let a = line_min(x, nd, t);
        x = [x[0] + a * nd[0], x[1] + a * nd[1]];
        dirs[0] = dirs[1];
        dirs[1] = nd;
        path.push(x);
    }
    let err = (x[0] - 2.0).hypot(x[1] + 1.0);
    fin(t, format!("Powell reached ({:.5}, {:.5}) (true (2, -1))", x[0], x[1]), Frame::Points { pts: path.clone(), path: (0..path.len()).collect(), segs: vec![], hi: vec![path.len() - 1], label: vec![] });
    Ok(obj! { "x" => nums_json(&x), "verified" => err < 1e-4 })
}

fn hooke_jeeves(_i: &Input, t: &mut Tracer) -> Res {
    let f = |x: [f64; 2]| (x[0] - 3.0).powi(2) + 4.0 * (x[1] + 2.0).powi(2) + (x[0] - 3.0) * (x[1] + 2.0);
    let mut base = [-2.0, 3.0];
    let mut delta = 1.0;
    let mut path = vec![base];
    while delta > 1e-5 {
        let mut cur = base;
        for ax in 0..2 {
            let mut best = cur;
            let mut bv = f(cur);
            for sgn in [-1.0, 1.0] {
                let mut cand = cur;
                cand[ax] += sgn * delta;
                t.op(1);
                let v = f(cand);
                if v < bv { bv = v; best = cand; }
            }
            cur = best;
        }
        if f(cur) < f(base) {
            let pat = [2.0 * cur[0] - base[0], 2.0 * cur[1] - base[1]];
            base = if f(pat) < f(cur) { pat } else { cur };
            path.push(base);
        } else {
            delta *= 0.5;
        }
    }
    let err = (base[0] - 3.0).hypot(base[1] + 2.0);
    fin(t, format!("Hooke–Jeeves reached ({:.4}, {:.4})", base[0], base[1]), Frame::Points { pts: path.clone(), path: (0..path.len()).collect(), segs: vec![], hi: vec![path.len() - 1], label: vec![] });
    Ok(obj! { "x" => nums_json(&base), "verified" => err < 1e-3 })
}

fn frank_wolfe(_i: &Input, t: &mut Tracer) -> Res {
    // Minimise ½‖x − c‖² over probability simplex {x ≥ 0, Σx = 1} with c = [0.7, 0.5, -0.2, 0.2].
    let c = [0.7f64, 0.5, -0.2, 0.2];
    let mut x = [0.25f64; 4];
    let mut gap = f64::INFINITY;
    for k in 0..400 {
        let g = [x[0] - c[0], x[1] - c[1], x[2] - c[2], x[3] - c[3]];
        let j = (0..4).min_by(|&a, &b| g[a].total_cmp(&g[b])).unwrap();
        gap = (0..4).map(|q| g[q] * (x[q] - if q == j { 1.0 } else { 0.0 })).sum();
        let step = 2.0 / (k as f64 + 2.0);
        for q in 0..4 {
            x[q] = (1.0 - step) * x[q] + if q == j { step } else { 0.0 };
        }
        t.op(4);
    }
    // Exact projection of [0.7, 0.5, -0.2, 0.2] onto simplex: shift by λ=0.13333 -> [0.5667, 0.3667, 0, 0.0667].
    let want = [17.0 / 30.0, 11.0 / 30.0, 0.0, 2.0 / 30.0];
    let err = (0..4).map(|q| (x[q] - want[q]).abs()).fold(0.0f64, f64::max);
    fin(t, format!("Frank–Wolfe simplex gap {gap:.2e}"), Frame::arr(&x, &[], &[]));
    Ok(obj! { "x" => nums_json(&x), "duality_gap" => gap, "verified" => err < 1e-2 && gap < 1e-2 })
}

fn proj_simplex(v: &[f64]) -> Vec<f64> {
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0;
    let mut rho = 0;
    let mut theta = 0.0;
    for (j, &uj) in u.iter().enumerate() {
        cssv += uj;
        let t = (cssv - 1.0) / (j + 1) as f64;
        if uj > t {
            rho = j;
            theta = t;
        }
    }
    let _ = rho;
    v.iter().map(|&x| (x - theta).max(0.0)).collect()
}

fn projected_gradient(_i: &Input, t: &mut Tracer) -> Res {
    let c = [0.7, 0.5, -0.2, 0.2];
    let mut x = vec![0.25; 4];
    for _ in 0..30 {
        let next: Vec<f64> = (0..4).map(|q| x[q] - 0.5 * (x[q] - c[q])).collect();
        x = proj_simplex(&next);
        t.op(4);
    }
    let want = [17.0 / 30.0, 11.0 / 30.0, 0.0, 2.0 / 30.0];
    let err = (0..4).map(|q| (x[q] - want[q]).abs()).fold(0.0f64, f64::max);
    fin(t, format!("projected gradient on simplex (err {err:.2e})"), Frame::arr(&x, &[], &[]));
    Ok(obj! { "x" => nums_json(&x), "verified" => err < 1e-6 })
}

fn soft_thresh(v: f64, lam: f64) -> f64 {
    if v > lam { v - lam } else if v < -lam { v + lam } else { 0.0 }
}

fn lasso_problem() -> (Vec<Vec<f64>>, Vec<f64>, f64) {
    // Small well-conditioned 6×3 LASSO problem with true sparse w = [2.0, 0.0, -1.5].
    let a = vec![
        vec![1.0, 0.2, -0.1], vec![-0.5, 1.0, 0.3], vec![0.3, -0.4, 1.0],
        vec![1.2, 0.1, 0.2], vec![-0.2, 0.9, -0.5], vec![0.4, -0.3, 1.1],
    ];
    let b: Vec<f64> = a.iter().map(|r| 2.0 * r[0] - 1.5 * r[2]).collect();
    (a, b, 0.3)
}

fn lasso_kkt_err(a: &[Vec<f64>], b: &[f64], lam: f64, w: &[f64]) -> f64 {
    let (m, n) = (a.len(), a[0].len());
    let r: Vec<f64> = (0..m).map(|k| (0..n).map(|j| a[k][j] * w[j]).sum::<f64>() - b[k]).collect();
    let mut err = 0.0f64;
    for j in 0..n {
        let g: f64 = (0..m).map(|k| a[k][j] * r[k]).sum();
        if w[j].abs() > 1e-8 {
            err = err.max((g + lam * w[j].signum()).abs());
        } else {
            err = err.max((g.abs() - lam).max(0.0));
        }
    }
    err
}

fn admm_lasso(_i: &Input, t: &mut Tracer) -> Res {
    let (a, b, lam) = lasso_problem();
    let (m, n) = (a.len(), a[0].len());
    let rho = 2.0;
    let at = mat_t(&a);
    let mut ata = mat_mul(&at, &a);
    for j in 0..n { ata[j][j] += rho; }
    let atb: Vec<f64> = (0..n).map(|j| (0..m).map(|k| at[j][k] * b[k]).sum()).collect();
    let (mut z, mut u) = (vec![0.0; n], vec![0.0; n]);
    for _ in 0..120 {
        let rhs: Vec<f64> = (0..n).map(|j| atb[j] + rho * (z[j] - u[j])).collect();
        let x = solve_lin(&ata, &rhs);
        for j in 0..n {
            z[j] = soft_thresh(x[j] + u[j], lam / rho);
            u[j] += x[j] - z[j];
        }
        t.op((n * n) as u64);
    }
    let kkt = lasso_kkt_err(&a, &b, lam, &z);
    fin(t, format!("ADMM LASSO weights {:?} (KKT {kkt:.2e})", z.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()), Frame::arr(&z, &[], &[]));
    Ok(obj! { "weights" => nums_json(&z), "kkt_error" => kkt, "verified" => kkt < 1e-4 })
}

fn ista_fista(_i: &Input, t: &mut Tracer) -> Res {
    let (a, b, lam) = lasso_problem();
    let (m, n) = (a.len(), a[0].len());
    let step = 0.1; // < 1 / L
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut tk = 1.0f64;
    for _ in 0..150 {
        let r: Vec<f64> = (0..m).map(|k| (0..n).map(|j| a[k][j] * y[j]).sum::<f64>() - b[k]).collect();
        let mut nx = vec![0.0; n];
        for j in 0..n {
            let g: f64 = (0..m).map(|k| a[k][j] * r[k]).sum();
            nx[j] = soft_thresh(y[j] - step * g, step * lam);
        }
        let nt = 0.5 * (1.0 + (1.0 + 4.0 * tk * tk).sqrt());
        for j in 0..n {
            y[j] = nx[j] + ((tk - 1.0) / nt) * (nx[j] - x[j]);
        }
        x = nx;
        tk = nt;
        t.op((m * n) as u64);
    }
    let kkt = lasso_kkt_err(&a, &b, lam, &x);
    fin(t, format!("FISTA LASSO KKT residual {kkt:.2e}"), Frame::arr(&x, &[], &[]));
    Ok(obj! { "weights" => nums_json(&x), "kkt_error" => kkt, "verified" => kkt < 1e-4 })
}

fn dual_simplex(_i: &Input, t: &mut Tracer) -> Res {
    // Min 3x1 + 2x2 s.t. x1 + x2 >= 4, 2x1 + x2 >= 5, x >= 0 (unique opt at x1=1, x2=3 -> 9; dual y1=1, y2=1 -> 9).
    // Standard <= form with negative RHS (dual feasible, primal infeasible):
    // -x1 - x2 + s1 = -4, -2x1 - x2 + s2 = -5; objective row [3, 2, 0, 0 | 0].
    let mut tab: Vec<Vec<f64>> = vec![
        vec![-1.0, -1.0, 1.0, 0.0, -4.0],
        vec![-2.0, -1.0, 0.0, 1.0, -5.0],
        vec![3.0, 2.0, 0.0, 0.0, 0.0],
    ];
    let (m, n) = (2usize, 4usize);
    let mut basis = [2usize, 3];
    for _ in 0..20 {
        let Some(pr) = (0..m).filter(|&r| tab[r][n] < -1e-9).min_by(|&a, &b| tab[a][n].total_cmp(&tab[b][n])) else { break };
        let Some(pc) = (0..n).filter(|&c| tab[pr][c] < -1e-9).min_by(|&a, &b| (tab[m][a] / -tab[pr][a]).total_cmp(&(tab[m][b] / -tab[pr][b]))) else { break };
        let piv = tab[pr][pc];
        for c in 0..=n { tab[pr][c] /= piv; }
        for r in 0..=m {
            if r != pr {
                let f = tab[r][pc];
                for c in 0..=n { tab[r][c] -= f * tab[pr][c]; }
            }
        }
        basis[pr] = pc;
        t.op(1);
    }
    let mut sol = vec![0.0; n];
    for r in 0..m { sol[basis[r]] = tab[r][n]; }
    let obj_val = 3.0 * sol[0] + 2.0 * sol[1];
    // Strong duality: dual variables are tab[m][2], tab[m][3], and 4 y1 + 5 y2 == obj_val.
    let dual_val = 4.0 * tab[m][2] + 5.0 * tab[m][3];
    let ok = (sol[0] - 1.0).abs() < 1e-9 && (sol[1] - 3.0).abs() < 1e-9 && (obj_val - 9.0).abs() < 1e-9 && (obj_val - dual_val).abs() < 1e-9;
    fin(t, format!("dual simplex opt = {obj_val:.2} at ({:.1}, {:.1}) (dual = {dual_val:.2})", sol[0], sol[1]), Frame::Matrix { m: to_mat(&tab), hi: vec![] });
    Ok(obj! { "optimum" => obj_val, "x" => nums_json(&sol[..2]), "verified" => ok })
}

fn bb_knapsack(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xb0bb);
    let n = 14usize;
    let mut items: Vec<(usize, usize)> = (0..n).map(|_| (g.below(18) + 2, g.below(40) + 5)).collect(); // (w, v)
    let cap = 45usize;
    items.sort_by(|a, b| (b.1 as f64 / b.0 as f64).total_cmp(&(a.1 as f64 / a.0 as f64)));
    let bound = |idx: usize, cur_w: usize, cur_v: usize| -> f64 {
        let mut w = cur_w;
        let mut v = cur_v as f64;
        for &(iw, iv) in &items[idx..] {
            if w + iw <= cap {
                w += iw;
                v += iv as f64;
            } else {
                v += iv as f64 * (cap - w) as f64 / iw as f64;
                break;
            }
        }
        v
    };
    let mut best = 0usize;
    fn dfs(idx: usize, w: usize, v: usize, cap: usize, items: &[(usize, usize)], bound: &dyn Fn(usize, usize, usize) -> f64, best: &mut usize, t: &mut Tracer) {
        if v > *best { *best = v; }
        if idx == items.len() || bound(idx, w, v) <= *best as f64 + 1e-9 {
            return;
        }
        t.op(1);
        if w + items[idx].0 <= cap {
            dfs(idx + 1, w + items[idx].0, v + items[idx].1, cap, items, bound, best, t);
        }
        dfs(idx + 1, w, v, cap, items, bound, best, t);
    }
    dfs(0, 0, 0, cap, &items, &bound, &mut best, t);
    // Reference: 0/1 knapsack DP.
    let mut dp = vec![0usize; cap + 1];
    for &(w, v) in &items {
        for c in (w..=cap).rev() {
            dp[c] = dp[c].max(dp[c - w] + v);
        }
    }
    fin(t, format!("branch-and-bound optimal knapsack value {best}"), Frame::arr(&dp.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "value" => best, "verified" => best == dp[cap] })
}

fn tsp_dist(pts: &[[f64; 2]], tour: &[usize]) -> f64 {
    let n = tour.len();
    (0..n).map(|k| (pts[tour[k]][0] - pts[tour[(k + 1) % n]][0]).hypot(pts[tour[k]][1] - pts[tour[(k + 1) % n]][1])).sum()
}

fn tabu_search_tsp(i: &Input, t: &mut Tracer) -> Res {
    let pts: Vec<[f64; 2]> = if i.pts.len() >= 6 { i.pts.iter().take(18).copied().collect() } else { (0..10).map(|k| [50.0 + 40.0 * (TAU * k as f64 / 10.0).cos(), 50.0 + 40.0 * (TAU * k as f64 / 10.0).sin()]).collect() };
    let n = pts.len();
    let mut tour: Vec<usize> = (0..n).collect();
    let init_len = tsp_dist(&pts, &tour);
    let mut best = tour.clone();
    let mut best_len = init_len;
    let mut tabu = vec![vec![0usize; n]; n];
    for iter in 1..=60 {
        let mut mv = None;
        let mut mv_len = f64::INFINITY;
        for a in 0..n {
            for b in a + 2..n {
                if a == 0 && b == n - 1 { continue; }
                tour[a + 1..=b].reverse();
                let l = tsp_dist(&pts, &tour);
                tour[a + 1..=b].reverse();
                t.cmp();
                let is_tabu = tabu[a][b] >= iter;
                if (!is_tabu || l < best_len - 1e-9) && l < mv_len {
                    mv_len = l;
                    mv = Some((a, b));
                }
            }
        }
        let Some((a, b)) = mv else { break };
        tour[a + 1..=b].reverse();
        tabu[a][b] = iter + 5;
        if mv_len < best_len {
            best_len = mv_len;
            best = tour.clone();
        }
    }
    let mut sorted_v = best.clone();
    sorted_v.sort_unstable();
    let ok = sorted_v == (0..n).collect::<Vec<_>>() && best_len <= init_len + 1e-9;
    fin(t, format!("tabu search TSP: {init_len:.1} → {best_len:.1}"), Frame::Points { pts, path: best, segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "length" => best_len, "verified" => ok })
}

fn ant_colony_tsp(i: &Input, t: &mut Tracer) -> Res {
    let pts: Vec<[f64; 2]> = if i.pts.len() >= 6 { i.pts.iter().take(14).copied().collect() } else { (0..10).map(|k| [50.0 + 40.0 * (TAU * k as f64 / 10.0).cos(), 50.0 + 40.0 * (TAU * k as f64 / 10.0).sin()]).collect() };
    let n = pts.len();
    let d: Vec<Vec<f64>> = (0..n).map(|a| (0..n).map(|b| (pts[a][0] - pts[b][0]).hypot(pts[a][1] - pts[b][1]).max(1e-6)).collect()).collect();
    let mut tau = vec![vec![1.0; n]; n];
    let mut g = Rng(i.seed ^ 0xac0);
    let init_len = tsp_dist(&pts, &(0..n).collect::<Vec<_>>());
    let mut best_tour: Vec<usize> = (0..n).collect();
    let mut best_len = init_len;
    for _ in 0..25 {
        let mut tours = Vec::new();
        for _ in 0..8 {
            let mut vis = vec![false; n];
            let mut cur = g.below(n);
            vis[cur] = true;
            let mut tour = vec![cur];
            for _ in 1..n {
                let mut probs = Vec::new();
                let mut sum = 0.0;
                for nxt in 0..n {
                    if !vis[nxt] {
                        let w = tau[cur][nxt] / (d[cur][nxt] * d[cur][nxt]);
                        probs.push((nxt, w));
                        sum += w;
                    }
                }
                let mut r = g.f() * sum;
                let mut pick = probs[0].0;
                for &(nxt, w) in &probs {
                    r -= w;
                    if r <= 0.0 { pick = nxt; break; }
                }
                vis[pick] = true;
                tour.push(pick);
                cur = pick;
            }
            let len = tsp_dist(&pts, &tour);
            if len < best_len { best_len = len; best_tour = tour.clone(); }
            tours.push((tour, len));
            t.op(n as u64);
        }
        for row in &mut tau { for v in row { *v *= 0.7; } }
        for (tour, len) in tours {
            let dep = 100.0 / len;
            for k in 0..n {
                let (a, b) = (tour[k], tour[(k + 1) % n]);
                tau[a][b] += dep;
                tau[b][a] += dep;
            }
        }
    }
    let mut s = best_tour.clone();
    s.sort_unstable();
    let ok = s == (0..n).collect::<Vec<_>>() && best_len <= init_len + 1e-9;
    fin(t, format!("ACO TSP best tour length {best_len:.1}"), Frame::Points { pts, path: best_tour, segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "length" => best_len, "verified" => ok })
}

// ---------- signal processing (16) ----------

fn dct_ii(i: &Input, t: &mut Tracer) -> Res {
    let n = 16usize;
    let mut g = Rng(i.seed ^ 0xdc7);
    let x: Vec<f64> = (0..n).map(|k| (0.4 * k as f64).cos() + 0.3 * g.f()).collect();
    let mut y = vec![0.0; n];
    for k in 0..n {
        let s: f64 = (0..n).map(|j| x[j] * (PI * (j as f64 + 0.5) * k as f64 / n as f64).cos()).sum();
        let sc = if k == 0 { (1.0 / n as f64).sqrt() } else { (2.0 / n as f64).sqrt() };
        y[k] = sc * s;
        t.op(n as u64);
    }
    // Orthonormal IDCT (DCT-III).
    let mut rec = vec![0.0; n];
    for j in 0..n {
        rec[j] = (0..n).map(|k| {
            let sc = if k == 0 { (1.0 / n as f64).sqrt() } else { (2.0 / n as f64).sqrt() };
            sc * y[k] * (PI * (j as f64 + 0.5) * k as f64 / n as f64).cos()
        }).sum();
    }
    let err = x.iter().zip(&rec).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    let ex: f64 = x.iter().map(|v| v * v).sum();
    let ey: f64 = y.iter().map(|v| v * v).sum();
    fin(t, format!("DCT-II round-trip error {err:.2e}"), Frame::arr(&y, &[], &[]));
    Ok(obj! { "error" => err, "verified" => err < 1e-11 && (ex - ey).abs() < 1e-10 })
}

fn dst_i(i: &Input, t: &mut Tracer) -> Res {
    let n = 15usize;
    let mut g = Rng(i.seed ^ 0xd571);
    let x: Vec<f64> = (0..n).map(|_| g.f() * 2.0 - 1.0).collect();
    let scale = (2.0 / (n + 1) as f64).sqrt();
    let xform = |v: &[f64], t: &mut Tracer| -> Vec<f64> {
        (0..n).map(|k| {
            t.op(n as u64);
            scale * (0..n).map(|j| v[j] * (PI * (j + 1) as f64 * (k + 1) as f64 / (n + 1) as f64).sin()).sum::<f64>()
        }).collect()
    };
    let y = xform(&x, t);
    let rec = xform(&y, &mut Tracer::quiet());
    let err = x.iter().zip(&rec).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    fin(t, format!("DST-I involution error {err:.2e}"), Frame::arr(&y, &[], &[]));
    Ok(obj! { "error" => err, "verified" => err < 1e-11 })
}

fn walsh_hadamard(i: &Input, t: &mut Tracer) -> Res {
    let n = 32usize;
    let mut g = Rng(i.seed ^ 0x54a7);
    let x: Vec<f64> = (0..n).map(|_| g.f() * 2.0 - 1.0).collect();
    let fwht = |mut a: Vec<f64>, t: &mut Tracer| -> Vec<f64> {
        let mut h = 1;
        while h < a.len() {
            for s in (0..a.len()).step_by(2 * h) {
                for j in s..s + h {
                    let (u, v) = (a[j], a[j + h]);
                    a[j] = u + v;
                    a[j + h] = u - v;
                    t.op(1);
                }
            }
            h *= 2;
        }
        let sc = 1.0 / (a.len() as f64).sqrt();
        for v in &mut a { *v *= sc; }
        a
    };
    let y = fwht(x.clone(), t);
    let rec = fwht(y.clone(), &mut Tracer::quiet());
    let err = x.iter().zip(&rec).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    fin(t, format!("FWHT involution error {err:.2e}"), Frame::arr(&y, &[], &[]));
    Ok(obj! { "error" => err, "verified" => err < 1e-12 })
}

fn hilbert_transform(_i: &Input, t: &mut Tracer) -> Res {
    // Analytic signal of x[n] = cos(2π·5n/64) via DFT multiplier (0 for negative freqs, 2 for positive) → envelope ≡ 1.
    let n = 64usize;
    let x: Vec<f64> = (0..n).map(|k| (TAU * 5.0 * k as f64 / n as f64).cos()).collect();
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    for k in 0..n {
        for j in 0..n {
            let a = TAU * (k * j) as f64 / n as f64;
            re[k] += x[j] * a.cos();
            im[k] -= x[j] * a.sin();
        }
        let mult = if k == 0 || k == n / 2 { 1.0 } else if k < n / 2 { 2.0 } else { 0.0 };
        re[k] *= mult;
        im[k] *= mult;
        t.op(n as u64);
    }
    let mut env = vec![0.0; n];
    for j in 0..n {
        let (mut zr, mut zi) = (0.0, 0.0);
        for k in 0..n {
            let a = TAU * (k * j) as f64 / n as f64;
            zr += re[k] * a.cos() - im[k] * a.sin();
            zi += re[k] * a.sin() + im[k] * a.cos();
        }
        env[j] = (zr / n as f64).hypot(zi / n as f64);
    }
    let err = env.iter().map(|&e| (e - 1.0).abs()).fold(0.0f64, f64::max);
    fin(t, format!("Hilbert analytic envelope max error from 1.0: {err:.2e}"), Frame::Series { xy: env.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "envelope_error" => err, "verified" => err < 1e-10 })
}

fn savitzky_golay(_i: &Input, t: &mut Tracer) -> Res {
    // 5-point cubic Savitzky–Golay weights [-3, 12, 17, 12, -3] / 35 preserve cubic polynomials exactly.
    let w = [-3.0 / 35.0, 12.0 / 35.0, 17.0 / 35.0, 12.0 / 35.0, -3.0 / 35.0];
    let n = 30usize;
    let poly = |k: usize| { let x = k as f64 * 0.1; 2.0 * x * x * x - 1.5 * x * x + 0.7 * x - 1.0 };
    let y: Vec<f64> = (0..n).map(poly).collect();
    let mut err = 0.0f64;
    let mut out = y.clone();
    for k in 2..n - 2 {
        let v: f64 = (0..5).map(|j| w[j] * y[k + j - 2]).sum();
        out[k] = v;
        err = err.max((v - y[k]).abs());
        t.op(5);
    }
    fin(t, format!("Savitzky–Golay 5-tap cubic preservation err {err:.2e}"), Frame::Series { xy: out.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "cubic_error" => err, "verified" => err < 1e-12 })
}

fn welch_psd(i: &Input, t: &mut Tracer) -> Res {
    let n = 256usize;
    let seg = 64usize;
    let hop = 32usize;
    let mut g = Rng(i.seed ^ 0x5e1c);
    let target_bin = 10usize;
    let x: Vec<f64> = (0..n).map(|k| 2.0 * (TAU * target_bin as f64 * k as f64 / seg as f64).sin() + 0.4 * g.normal()).collect();
    let hann: Vec<f64> = (0..seg).map(|k| 0.5 * (1.0 - (TAU * k as f64 / seg as f64).cos())).collect();
    let mut psd = vec![0.0; seg / 2];
    let mut count = 0usize;
    let mut start = 0;
    while start + seg <= n {
        for k in 0..seg / 2 {
            let (mut re, mut im) = (0.0, 0.0);
            for j in 0..seg {
                let a = TAU * (k * j) as f64 / seg as f64;
                let s = x[start + j] * hann[j];
                re += s * a.cos();
                im -= s * a.sin();
            }
            psd[k] += re * re + im * im;
            t.op(seg as u64);
        }
        count += 1;
        start += hop;
    }
    for v in &mut psd { *v /= count as f64; }
    let peak = (0..psd.len()).max_by(|&a, &b| psd[a].total_cmp(&psd[b])).unwrap();
    fin(t, format!("Welch PSD ({count} Hann segments): peak at bin {peak}"), Frame::Series { xy: psd.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![[peak as f64, psd[peak]]] });
    Ok(obj! { "peak_bin" => peak, "verified" => peak == target_bin })
}

fn lms_adaptive(i: &Input, t: &mut Tracer) -> Res {
    let true_h = [0.6, -0.35, 0.2, 0.1];
    let mut g = Rng(i.seed ^ 0x1a50);
    let n = 400usize;
    let x: Vec<f64> = (0..n).map(|_| g.normal()).collect();
    let mut w = [0.0; 4];
    let mu = 0.05;
    let mut errs = Vec::new();
    for k in 4..n {
        let d: f64 = (0..4).map(|j| true_h[j] * x[k - j]).sum();
        let y: f64 = (0..4).map(|j| w[j] * x[k - j]).sum();
        let err = d - y;
        for j in 0..4 { w[j] += mu * err * x[k - j]; }
        errs.push(err * err);
        t.op(4);
    }
    let w_err = (0..4).map(|j| (w[j] - true_h[j]).abs()).fold(0.0f64, f64::max);
    fin(t, format!("LMS recovered 4-tap filter (max weight err {w_err:.2e})"), Frame::arr(&w, &[], &[]));
    Ok(obj! { "weights" => nums_json(&w), "weight_error" => w_err, "verified" => w_err < 1e-2 })
}

fn rls_adaptive(i: &Input, t: &mut Tracer) -> Res {
    let true_h = [0.6, -0.35, 0.2, 0.1];
    let mut g = Rng(i.seed ^ 0x7150);
    let n = 120usize;
    let x: Vec<f64> = (0..n).map(|_| g.normal()).collect();
    let mut w = [0.0; 4];
    let mut p = [[0.0; 4]; 4];
    for j in 0..4 { p[j][j] = 100.0; }
    let lam = 0.99;
    for k in 4..n {
        let u = [x[k], x[k - 1], x[k - 2], x[k - 3]];
        let d: f64 = (0..4).map(|j| true_h[j] * u[j]).sum();
        let pu: Vec<f64> = (0..4).map(|r| (0..4).map(|c| p[r][c] * u[c]).sum()).collect();
        let den = lam + (0..4).map(|j| u[j] * pu[j]).sum::<f64>();
        let gain: Vec<f64> = pu.iter().map(|&v| v / den).collect();
        let err = d - (0..4).map(|j| w[j] * u[j]).sum::<f64>();
        for j in 0..4 { w[j] += gain[j] * err; }
        let old_p = p;
        for r in 0..4 {
            for c in 0..4 {
                let gup: f64 = (0..4).map(|q| u[q] * old_p[q][c]).sum();
                p[r][c] = (old_p[r][c] - gain[r] * gup) / lam;
            }
        }
        t.op(16);
    }
    let w_err = (0..4).map(|j| (w[j] - true_h[j]).abs()).fold(0.0f64, f64::max);
    fin(t, format!("RLS converged in {n} samples (max weight err {w_err:.2e})"), Frame::arr(&w, &[], &[]));
    Ok(obj! { "weights" => nums_json(&w), "weight_error" => w_err, "verified" => w_err < 1e-3 })
}

fn burg_ar(i: &Input, t: &mut Tracer) -> Res {
    // Generate AR(2) signal x[n] = 1.2 x[n-1] - 0.6 x[n-2] + e[n] and estimate via Burg's method.
    let mut g = Rng(i.seed ^ 0xb076);
    let n = 400usize;
    let mut x = vec![0.0; n];
    for k in 2..n {
        x[k] = 1.2 * x[k - 1] - 0.6 * x[k - 2] + 0.1 * g.normal();
    }
    let order = 2usize;
    let mut ef = x.clone();
    let mut eb = x.clone();
    let mut a = vec![1.0];
    let mut refl = Vec::new();
    for m in 1..=order {
        let mut num = 0.0;
        let mut den = 0.0;
        for k in m..n {
            num += ef[k] * eb[k - 1];
            den += ef[k] * ef[k] + eb[k - 1] * eb[k - 1];
            t.op(1);
        }
        let km = -2.0 * num / den;
        refl.push(km);
        let mut na = vec![0.0; m + 1];
        na[0] = 1.0;
        for j in 1..m { na[j] = a[j] + km * a[m - j]; }
        na[m] = km;
        a = na;
        let (ef_old, eb_old) = (ef.clone(), eb.clone());
        for k in m..n {
            ef[k] = ef_old[k] + km * eb_old[k - 1];
            eb[k] = eb_old[k - 1] + km * ef_old[k];
        }
    }
    let ok = refl.iter().all(|&k| k.abs() < 1.0) && (-a[1] - 1.2).abs() < 0.2 && (-a[2] + 0.6).abs() < 0.2;
    fin(t, format!("Burg AR(2): a1={:.3}, a2={:.3} (true 1.2, -0.6)", -a[1], -a[2]), Frame::arr(&[-a[1], -a[2]], &[], &[]));
    Ok(obj! { "ar" => nums_json(&[-a[1], -a[2]]), "verified" => ok })
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let y = x * x * 0.25;
    for k in 1..25 {
        term *= y / (k * k) as f64;
        sum += term;
        if term < 1e-15 { break; }
    }
    sum
}

fn kaiser_window_fir(_i: &Input, t: &mut Tracer) -> Res {
    let m = 31usize;
    let mid = (m - 1) as f64 / 2.0;
    let fc = 0.2; // normalised cutoff (0..0.5)
    let beta = 5.0;
    let denom = bessel_i0(beta);
    let mut h = vec![0.0; m];
    for k in 0..m {
        let u = k as f64 - mid;
        let sinc = if u.abs() < 1e-12 { 2.0 * fc } else { (TAU * fc * u).sin() / (PI * u) };
        let r = u / mid;
        let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom;
        h[k] = sinc * win;
        t.op(1);
    }
    let dc: f64 = h.iter().sum();
    for v in &mut h { *v /= dc; }
    let mag = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (k, &hk) in h.iter().enumerate() {
            let a = TAU * f * k as f64;
            re += hk * a.cos();
            im -= hk * a.sin();
        }
        re.hypot(im)
    };
    let pass = mag(0.05);
    let stop = mag(0.4);
    fin(t, format!("Kaiser FIR: passband {pass:.3}, stopband {stop:.4}"), Frame::arr(&h, &[], &[]));
    Ok(obj! { "passband" => pass, "stopband" => stop, "verified" => (pass - 1.0).abs() < 0.02 && stop < 0.02 })
}

fn chebyshev_iir(_i: &Input, t: &mut Tracer) -> Res {
    // 2nd-order Chebyshev Type-I low-pass (1 dB ripple), bilinear transform at fc/fs = 0.15.
    let eps = (10.0f64.powf(0.1) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / 2.0;
    let sr = -mu.sinh() * (PI / 4.0).sin();
    let si = mu.cosh() * (PI / 4.0).cos();
    let wc = 2.0 * (PI * 0.15).tan();
    let (pr, pi_) = (sr * wc, si * wc);
    // H(s) = g / ((s - pr)² + pi²), scale for DC gain = 1/√(1+eps²).
    let a0 = pr * pr + pi_ * pi_;
    let a1 = -2.0 * pr;
    let g_dc = a0 / (1.0 + eps * eps).sqrt();
    // Bilinear s = 2(1 - z⁻¹)/(1 + z⁻¹).
    let d0 = 4.0 + 2.0 * a1 + a0;
    let b = [g_dc / d0, 2.0 * g_dc / d0, g_dc / d0];
    let a = [1.0, (2.0 * a0 - 8.0) / d0, (4.0 - 2.0 * a1 + a0) / d0];
    let mag = |f: f64| {
        let w = TAU * f;
        let nr = b[0] + b[1] * w.cos() + b[2] * (2.0 * w).cos();
        let ni = -b[1] * w.sin() - b[2] * (2.0 * w).sin();
        let dr = a[0] + a[1] * w.cos() + a[2] * (2.0 * w).cos();
        let di = -a[1] * w.sin() - a[2] * (2.0 * w).sin();
        nr.hypot(ni) / dr.hypot(di)
    };
    let mut resp = Vec::new();
    for k in 0..=40 {
        let f = 0.5 * k as f64 / 40.0;
        resp.push([f, mag(f)]);
        t.op(1);
    }
    let ok = (mag(0.0) - 1.0 / (1.0 + eps * eps).sqrt()).abs() < 1e-4 && mag(0.1) > 0.85 && mag(0.4) < 0.15;
    fin(t, format!("Chebyshev-I IIR: pass {:.2}, stop {:.3}", mag(0.1), mag(0.4)), Frame::Series { xy: resp, marks: vec![] });
    Ok(obj! { "passband" => mag(0.1), "stopband" => mag(0.4), "verified" => ok })
}

fn notch_biquad(_i: &Input, t: &mut Tracer) -> Res {
    // 2nd-order RBJ notch filter centred at f0/fs = 0.125 (Q = 8).
    let w0 = TAU * 0.125;
    let alpha = w0.sin() / (2.0 * 8.0);
    let a0 = 1.0 + alpha;
    let b = [1.0 / a0, -2.0 * w0.cos() / a0, 1.0 / a0];
    let a = [1.0, -2.0 * w0.cos() / a0, (1.0 - alpha) / a0];
    let mag = |f: f64| {
        let w = TAU * f;
        let nr = b[0] + b[1] * w.cos() + b[2] * (2.0 * w).cos();
        let ni = -b[1] * w.sin() - b[2] * (2.0 * w).sin();
        let dr = a[0] + a[1] * w.cos() + a[2] * (2.0 * w).cos();
        let di = -a[1] * w.sin() - a[2] * (2.0 * w).sin();
        nr.hypot(ni) / dr.hypot(di)
    };
    let mut xy = Vec::new();
    for k in 0..=40 {
        let f = 0.5 * k as f64 / 40.0;
        xy.push([f, mag(f)]);
        t.op(1);
    }
    let ok = mag(0.125) < 1e-10 && mag(0.0) > 0.99 && mag(0.35) > 0.98;
    fin(t, format!("IIR notch gain at f0: {:.2e}, away: {:.3}", mag(0.125), mag(0.35)), Frame::Series { xy, marks: vec![[0.125, mag(0.125)]] });
    Ok(obj! { "notch_gain" => mag(0.125), "verified" => ok })
}

fn cepstrum_pitch(_i: &Input, t: &mut Tracer) -> Res {
    // Real cepstrum of a harmonic pulse train with period P = 16 samples.
    let n = 128usize;
    let period = 16usize;
    let x: Vec<f64> = (0..n).map(|k| {
        let w = 0.5 - 0.5 * (TAU * k as f64 / (n - 1) as f64).cos(); // Hann window
        w * (1..=6).map(|h| (TAU * h as f64 * k as f64 / period as f64).cos() / h as f64).sum::<f64>()
    }).collect();
    let mut log_mag = vec![0.0; n];
    for k in 0..n {
        let (mut re, mut im) = (0.0, 0.0);
        for j in 0..n {
            let a = TAU * (k * j) as f64 / n as f64;
            re += x[j] * a.cos();
            im -= x[j] * a.sin();
        }
        log_mag[k] = (re * re + im * im + 1e-6).sqrt().ln();
        t.op(n as u64);
    }
    let mut cep = vec![0.0; n / 2];
    for q in 0..n / 2 {
        cep[q] = (0..n).map(|k| log_mag[k] * (TAU * (k * q) as f64 / n as f64).cos()).sum::<f64>() / n as f64;
    }
    let peak = (8..n / 2).max_by(|&a, &b| cep[a].total_cmp(&cep[b])).unwrap();
    fin(t, format!("cepstrum peak at quefrency {peak} (true period {period})"), Frame::Series { xy: cep.iter().enumerate().map(|(q, &v)| [q as f64, v]).collect(), marks: vec![[peak as f64, cep[peak]]] });
    Ok(obj! { "period" => peak, "verified" => peak == period })
}

fn dtw_signal(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xd750);
    let a: Vec<f64> = (0..12).map(|k| (k as f64 * 0.5).sin() + 0.05 * g.f()).collect();
    // Warped version of a (duplicate some samples).
    let b: Vec<f64> = vec![a[0], a[0], a[1], a[2], a[3], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]];
    let (m, n) = (a.len(), b.len());
    let mut dp = vec![vec![f64::INFINITY; n + 1]; m + 1];
    dp[0][0] = 0.0;
    for r in 1..=m {
        for c in 1..=n {
            let cost = (a[r - 1] - b[c - 1]).abs();
            dp[r][c] = cost + dp[r - 1][c].min(dp[r][c - 1]).min(dp[r - 1][c - 1]);
            t.op(1);
        }
    }
    let d = dp[m][n];
    // Self-DTW of a with warped copy of itself (exact duplicates) must be 0.
    let ok = d < 1e-12;
    fin(t, format!("DTW distance between time-warped copies = {d:.2e}"), Frame::Matrix { m: to_mat(&dp[1..].iter().map(|r| r[1..].to_vec()).collect::<Vec<_>>()), hi: vec![] });
    Ok(obj! { "distance" => d, "verified" => ok })
}

fn phase_vocoder_freq(_i: &Input, t: &mut Tracer) -> Res {
    // Estimate off-bin tone frequency f_true = 10.37 / 64 from STFT phase advance across hop H = 16.
    let n = 64usize;
    let hop = 16usize;
    let f_true = 10.37 / n as f64;
    let sig = |k: usize| (TAU * f_true * k as f64).cos();
    let hann = |j: usize| 0.5 * (1.0 - (TAU * j as f64 / n as f64).cos());
    let bin_phase = |off: usize, bin: usize, t: &mut Tracer| -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for j in 0..n {
            let a = TAU * (bin * j) as f64 / n as f64;
            let s = sig(off + j) * hann(j);
            re += s * a.cos();
            im -= s * a.sin();
            t.op(1);
        }
        im.atan2(re)
    };
    let bin = 10usize;
    let p0 = bin_phase(0, bin, t);
    let p1 = bin_phase(hop, bin, t);
    let expected = TAU * bin as f64 * hop as f64 / n as f64;
    let mut dp = p1 - p0 - expected;
    dp -= TAU * (dp / TAU).round();
    let f_est = (bin as f64 / n as f64) + dp / (TAU * hop as f64);
    let err = (f_est - f_true).abs();
    fin(t, format!("phase vocoder f_est={f_est:.5} vs true {f_true:.5}"), Frame::Table { rows: vec![("true freq".into(), format!("{f_true:.6}")), ("estimated".into(), format!("{f_est:.6}")), ("error".into(), format!("{err:.2e}"))], hi: vec![1] });
    Ok(obj! { "freq_est" => f_est, "freq_true" => f_true, "verified" => err < 2e-3 })
}

fn polyphase_decimate(_i: &Input, t: &mut Tracer) -> Res {
    // Decimate by M = 4 using 4 polyphase subfilters of a 32-tap windowed-sinc anti-aliasing filter.
    let m = 4usize;
    let taps = 32usize;
    let mid = (taps - 1) as f64 / 2.0;
    let mut h = vec![0.0; taps];
    for k in 0..taps {
        let u = k as f64 - mid;
        let sinc = if u.abs() < 1e-12 { 0.25 } else { (TAU * 0.125 * u).sin() / (PI * u) };
        let win = 0.5 * (1.0 - (TAU * k as f64 / (taps - 1) as f64).cos());
        h[k] = sinc * win;
    }
    let s: f64 = h.iter().sum();
    for v in &mut h { *v /= s; }
    // Signal = low-frequency tone (f = 0.03) + high-frequency aliaser (f = 0.35 > 0.125).
    let len = 128usize;
    let x: Vec<f64> = (0..len).map(|k| (TAU * 0.03 * k as f64).cos() + (TAU * 0.35 * k as f64).cos()).collect();
    // Polyphase evaluation computes ONLY every M-th output sample.
    let mut y = Vec::new();
    for out_k in (taps / m)..(len / m) {
        let mut acc = 0.0;
        for p in 0..m {
            for j in 0..(taps / m) {
                let idx = out_k * m - (j * m + p);
                acc += h[j * m + p] * x[idx];
                t.op(1);
            }
        }
        y.push(acc);
    }
    // Check direct convolution at the same samples matches to machine precision AND high tone was removed.
    let mut max_e = 0.0f64;
    for (q, &yv) in y.iter().enumerate() {
        let n0 = (q + taps / m) * m;
        let direct: f64 = (0..taps).map(|k| h[k] * x[n0 - k]).sum();
        max_e = max_e.max((yv - direct).abs());
    }
    let rms = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt();
    let ok = max_e < 1e-12 && (rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.08;
    fin(t, format!("4× polyphase decimation: {} outputs (RMS {rms:.3})", y.len()), Frame::Series { xy: y.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    Ok(obj! { "rms" => rms, "verified" => ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (nu, op, sp) = ("numerical", "optimisation", "signal processing");
    let p = Shape::Params;
    vec![
        e("cholesky-ldlt", "LDLᵀ decomposition (root-free Cholesky)", nu, "factorisation", Matrix, Shape::Matrix, "n^3", "n^2", cholesky_ldlt).about("Factors a symmetric matrix as L D Lᵀ without taking square roots, working even for indefinite matrices. | Checked: L D Lᵀ = A.").refs("Golub & Van Loan §4.1.2").related("cholesky,lu-decomposition"),
        e("householder-qr", "Householder QR factorisation", nu, "factorisation", Matrix, Shape::Matrix, "n^3", "n^2", householder_qr).about("Uses orthogonal mirror reflections to zero below each column cleanly and stably. | Checked: QᵀQ = I and QR = A.").refs("Householder, JACM 5(4), 1958; Golub & Van Loan §5.2").related("qr-decomposition,givens-qr"),
        e("givens-qr", "Givens rotation QR factorisation", nu, "factorisation", Matrix, Shape::Matrix, "n^3", "n^2", givens_qr).about("Zeroes sub-diagonal entries one at a time with 2-D plane rotations, ideal for sparse and Hessenberg matrices. | Checked: QᵀQ = I and QR = A.").refs("Givens, J. SIAM 6(1), 1958").related("householder-qr,qr-decomposition"),
        e("hessenberg-reduction", "Householder Hessenberg reduction", nu, "similarity transform", Matrix, Shape::Matrix, "n^3", "n^2", hessenberg_reduction).about("Orthogonally transforms any matrix to upper Hessenberg form (zeros below the first subdiagonal), the fast prelude to QR eigenvalues. | Checked: QᵀAQ = H.").refs("Golub & Van Loan §7.4.2").related("qr-algorithm,householder-qr"),
        e("bidiagonal-golub-kahan", "Golub–Kahan bidiagonalisation", nu, "SVD", Matrix, Shape::Matrix, "n^3", "n^2", bidiagonal_golub_kahan).about("Applies alternating left and right Householder reflections so A = U B Vᵀ with B nonzero only on its diagonal and superdiagonal. | Checked: UBVᵀ = A.").refs("Golub & Kahan, J. SIAM Numer. Anal. 2, 1965").related("svd-golub-kahan,householder-qr"),
        e("schur-real", "Real Schur decomposition", nu, "eigenvalues", Matrix, Shape::Matrix, "n^3", "n^2", schur_real).about("Finds orthogonal Q and upper-triangular T = QᵀAQ via shifted QR iterations, revealing all eigenvalues on T's diagonal. | Checked against Jacobi eigenvalues.").refs("Francis, Computer J. 4, 1961; Golub & Van Loan §7.5").related("qr-algorithm,jacobi-eigenvalue"),
        e("pseudo-inverse-moore-penrose", "Moore–Penrose pseudoinverse A⁺", nu, "linear systems", Matrix, p, "m n^2", "m n", pseudo_inverse).about("Generalises the matrix inverse to rectangular matrices, solving least-squares problems with minimum norm. | Checked against all 4 Moore–Penrose axioms.").refs("Moore, 1920; Penrose, Proc. Camb. Phil. Soc. 51, 1955").related("svd-golub-kahan,gauss-jordan-inverse").eq(r"AA^+A=A,\quad A^+AA^+=A^+"),
        e("strassen-winograd", "Winograd's Strassen matmul", nu, "matrix multiplication", Matrix, p, "n^2.81", "n^2", strassen_winograd).about("Winograd's refinement of Strassen using the same 7 recursive products but only 15 block additions instead of 18. | Checked against schoolbook multiplication.").refs("Winograd, 1971; Higham, Accuracy and Stability §23").related("strassen,naive-matmul"),
        e("sherman-morrison", "Sherman–Morrison rank-1 inverse update", nu, "matrix inverse", Matrix, Shape::Matrix, "n^2", "n^2", sherman_morrison).about("Updates A⁻¹ in O(n²) after adding a rank-1 matrix u vᵀ instead of re-inverting in O(n³). | Checked: (A + uvᵀ)(A + uvᵀ)⁻¹ = I.").refs("Sherman & Morrison, Ann. Math. Stat. 21, 1950").related("gauss-jordan-inverse,bfgs").eq(r"(A+uv^\top)^{-1}=A^{-1}-\frac{A^{-1}uv^\top A^{-1}}{1+v^\top A^{-1}u}"),
        e("barycentric-lagrange", "Barycentric Lagrange interpolation", nu, "interpolation", Series, p, "n^2", "n", barycentric_lagrange).about("Rewrites Lagrange interpolation with precomputed weights so each evaluation takes O(n) and stays numerically stable on Chebyshev nodes. | Checked on Runge's function.").refs("Berrut & Trefethen, SIAM Rev. 46(3), 2004").related("lagrange-interpolation,chebyshev-approximation"),
        e("chebyshev-diff", "Chebyshev spectral differentiation", nu, "differentiation", Series, p, "n^2", "n^2", chebyshev_diff).about("Differentiates smooth functions to machine accuracy using a dense matrix on Chebyshev–Lobatto nodes. | Checked on eˣ sin x (error < 10⁻⁷ with 12 nodes).").refs("Trefethen, Spectral Methods in MATLAB, 2000").related("chebyshev-approximation,richardson-extrapolation"),
        e("hermite-interpolation", "Cubic Hermite spline", nu, "interpolation", Series, p, "n", "n", hermite_interpolation).about("Builds a smooth C¹ curve through knots matching both function values and slopes at every knot. | Checked on sin(x).").refs("Burden & Faires §3.4").related("cubic-spline,catmull-rom"),
        e("gauss-chebyshev", "Gauss–Chebyshev quadrature", nu, "integration", Series, p, "n", "1", gauss_chebyshev).about("Integrates f(x)/√(1−x²) with equal weights π/n at Chebyshev zeros, exact for polynomials up to degree 2n − 1. | Checked on x⁴ (exact 3π/8).").refs("Abramowitz & Stegun §25.4.38").related("gauss-legendre,clenshaw-curtis"),
        e("boole-rule", "Boole's 5-point quadrature", nu, "integration", Series, p, "n", "1", boole_rule).about("Higher-order Newton–Cotes rule with weights (7, 32, 12, 32, 7)·2h/45, exact for polynomials up to degree 5. | Checked on x⁵ + 3x² + 1.").refs("Boole, 1860; Burden & Faires §4.3").related("simpson,trapezoid"),
        e("adams-bashforth", "Adams–Bashforth (4-step ODE)", nu, "ODE integration", Series, p, "n", "1", adams_bashforth).about("Explicit 4th-order multistep ODE solver needing only one function evaluation per step after RK4 startup. | Checked against e⁻ᵗ.").refs("Bashforth & Adams, 1883; Hairer, Nørsett & Wanner").related("rk4,heun"),
        e("crank-nicolson", "Crank–Nicolson heat PDE solver", nu, "PDE integration", Series, p, "steps n", "n", crank_nicolson).about("Unconditionally stable 2nd-order implicit finite-difference scheme for the diffusion equation, solving a tridiagonal system each step. | Checked against e^{-π²t} sin(πx).").refs("Crank & Nicolson, Proc. Camb. Phil. Soc. 43, 1947").related("thomas-tridiagonal,backward-euler"),
        e("steffensen-root", "Steffensen's root finder", nu, "root finding", Array, p, "log n", "1", steffensen_root).about("Achieves Newton's quadratic convergence without derivatives by forming a finite-difference slope at x + f(x). | Checked on cos(x) = x.").refs("Steffensen, Skand. Aktuarietidskr., 1933").related("newton,secant,aitken-delta2"),
        e("aitken-delta2", "Aitken's Δ² series acceleration", nu, "convergence acceleration", Array, p, "n", "n", aitken_delta2).about("Transforms a slowly converging sequence into one that converges much faster by extrapolating its geometric ratio. | Checked on Leibniz's π/4 series.").refs("Aitken, Proc. Roy. Soc. Edinburgh 46, 1926").related("steffensen-root,richardson-extrapolation"),
        e("l-bfgs", "L-BFGS (limited-memory BFGS)", op, "unconstrained optimisation", Series, p, "k m n", "m n", l_bfgs).about("The workhorse quasi-Newton optimiser for large problems: approximates the inverse Hessian from just the last m gradient differences via two loops. | Checked on Rosenbrock.").refs("Nocedal, Math. Comp. 35, 1980; Liu & Nocedal, 1989").related("bfgs,gradient-descent"),
        e("conjugate-gradient-nonlinear", "Polak–Ribière nonlinear CG", op, "unconstrained optimisation", Series, p, "k n", "n", cg_nonlinear).about("Generalises conjugate gradients to non-quadratic objectives with β = max(0, g_kᵀ(g_k − g_{k−1}) / ‖g_{k−1}‖²). | Checked on Rosenbrock.").refs("Polak & Ribière, RIRO 3, 1969").related("conjugate-gradient,l-bfgs"),
        e("levenberg-marquardt", "Levenberg–Marquardt nonlinear least squares", op, "nonlinear least squares", Series, p, "k n^3", "n^2", levenberg_marquardt).about("Blends Gauss–Newton speed with gradient-descent safety via an adaptive damping parameter λ on JᵀJ + λI. | Checked: recovers exponential curve parameters.").refs("Levenberg, 1944; Marquardt, J. SIAM 11(2), 1963").related("gauss-newton,newton-optimisation"),
        e("gauss-newton", "Gauss–Newton nonlinear least squares", op, "nonlinear least squares", Series, p, "k n^3", "n^2", gauss_newton).about("Fits nonlinear models by repeatedly solving linear least squares on the Jacobian approximation JᵀJ Δp = −Jᵀr. | Checked on Michaelis–Menten curve.").refs("Gauss, 1809; Nocedal & Wright §10.3").related("levenberg-marquardt"),
        e("powell-direction-set", "Powell's conjugate direction search", op, "derivative-free optimisation", Points, p, "k n^2", "n^2", powell_direction_set).about("Minimises without gradients by line-searching along a set of directions and replacing old directions with the net displacement. | Checked on a rotated quadratic.").refs("Powell, Computer J. 7(2), 1964").related("nelder-mead,hooke-jeeves"),
        e("hooke-jeeves", "Hooke–Jeeves pattern search", op, "derivative-free optimisation", Points, p, "k n", "n", hooke_jeeves).about("Alternates exploratory coordinate probes with bold pattern jumps in the improving direction, halving step size when stalled. | Checked on a quadratic bowl.").refs("Hooke & Jeeves, JACM 8(2), 1961").related("nelder-mead,powell-direction-set"),
        e("frank-wolfe", "Frank–Wolfe (conditional gradient)", op, "constrained optimisation", Array, p, "k n", "n", frank_wolfe).about("Projection-free convex optimisation: solves a linear subproblem over the constraint set each step and moves toward that corner. | Checked: simplex projection & duality gap.").refs("Frank & Wolfe, Naval Res. Logistics Q. 3, 1956").related("projected-gradient,simplex"),
        e("projected-gradient", "Projected gradient descent (simplex)", op, "constrained optimisation", Array, p, "k n log n", "n", projected_gradient).about("Steps down the gradient and orthogonally projects back onto the probability simplex using Duchi's O(n log n) thresholding. | Checked against exact KKT solution.").refs("Duchi, Shalev-Shwartz, Singer & Chandra, ICML 2008").related("frank-wolfe,gradient-descent"),
        e("admm-lasso", "ADMM (LASSO regression)", op, "sparse optimisation", Array, p, "k n^3", "n^2", admm_lasso).about("Splits a composite objective into smooth quadratic and L1 soft-threshold updates coordinated by a dual variable. | Checked: satisfies LASSO KKT conditions.").refs("Boyd, Parikh, Chu, Peleato & Eckstein, Found. Trends ML 3, 2011").related("ista-fista,ridge-regression"),
        e("ista-fista", "FISTA (accelerated proximal gradient)", op, "sparse optimisation", Array, p, "k m n", "n", ista_fista).about("Nesterov-accelerated iterative soft-thresholding achieving O(1/k²) convergence on non-smooth L1-regularised convex problems. | Checked: satisfies LASSO KKT conditions.").refs("Beck & Teboulle, SIAM J. Imaging Sci. 2(1), 2009").related("admm-lasso,nesterov"),
        e("dual-simplex", "Dual simplex method (LP)", op, "linear programming", Matrix, p, "2^n", "n m", dual_simplex).about("Maintains dual optimality while repairing negative right-hand sides by pivoting out the most infeasible row, essential for branch-and-cut. | Checked against exact optimum.").refs("Lemke, Naval Res. Logistics Q. 1, 1954").related("simplex,interior-point"),
        e("branch-and-bound-knapsack", "Branch-and-bound 0/1 knapsack", op, "combinatorial optimisation", Array, p, "2^n", "n", bb_knapsack).about("Explores take/skip branches pruned whenever the fractional-knapsack upper bound cannot beat the best integer solution found. | Checked against exact DP.").refs("Land & Doig, Econometrica 28, 1960; Martello & Toth").related("knapsack-01,fractional-knapsack"),
        e("tabu-search-tsp", "Tabu search (TSP)", op, "metaheuristics", Points, Shape::Points, "k n^2", "n^2", tabu_search_tsp).about("Local 2-opt search that forbids recently reversed moves (a tabu tenure) so it can climb out of local minima. | Checked: valid tour improving over initial.").refs("Glover, ORSA J. Computing 1(3), 1989").related("two-opt,simulated-annealing"),
        e("ant-colony-tsp", "Ant Colony Optimisation (TSP)", op, "metaheuristics", Points, Shape::Points, "k n^2", "n^2", ant_colony_tsp).about("Simulated ants build tours biased by trail pheromone and inverse distance; shorter tours reinforce their edges before evaporation. | Checked: valid improved tour.").refs("Dorigo, Maniezzo & Colorni, IEEE TSMC-B 26, 1996").related("tabu-search-tsp,particle-swarm"),
        e("dct-ii", "Discrete Cosine Transform (DCT-II)", sp, "spectral transform", Array, p, "n^2", "n", dct_ii).about("Expresses a signal as cosines with strong energy compaction—the core transform of JPEG, MP3 and H.264. | Checked: exact IDCT-III inverse and Parseval energy.").refs("Ahmed, Natarajan & Rao, IEEE Trans. Computers 23, 1974").related("fft,dst-i"),
        e("dst-i", "Discrete Sine Transform (DST-I)", sp, "spectral transform", Array, p, "n^2", "n", dst_i).about("Sine-basis transform matching zero Dirichlet boundary conditions; its orthonormal form is its own inverse. | Checked: DST(DST(x)) = x.").refs("Jain, IEEE Trans. ASSP 24, 1976").related("dct-ii,dft"),
        e("walsh-hadamard", "Fast Walsh–Hadamard Transform (FWHT)", sp, "spectral transform", Array, p, "n log n", "n", walsh_hadamard).about("Transforms signals onto ±1 square-wave Walsh functions using only additions and subtractions. | Checked: exact self-inverse.").refs("Walsh, 1923; Pratt, Kane & Andrews, Proc. IEEE 57, 1969").related("fft,dct-ii"),
        e("hilbert-transform", "Discrete Hilbert transform (analytic signal)", sp, "envelope analysis", Series, p, "n^2", "n", hilbert_transform).about("Builds the complex analytic signal by doubling positive frequencies and zeroing negative ones to recover instantaneous amplitude and phase. | Checked: unit envelope on a pure cosine.").refs("Marple, IEEE Trans. SP 47(9), 1999").related("dft,phase-vocoder-freq"),
        e("savitzky-golay", "Savitzky–Golay smoothing filter", sp, "filtering", Series, p, "n", "1", savitzky_golay).about("Fits a local least-squares polynomial in a sliding window, smoothing noise while preserving peaks and polynomial trends. | Checked: preserves cubic polynomials to 10⁻¹².").refs("Savitzky & Golay, Anal. Chem. 36(8), 1964").related("moving-average,fir-lowpass"),
        e("welch-psd", "Welch power spectral density", sp, "spectral estimation", Series, p, "n log n", "n", welch_psd).about("Reduces periodogram variance by averaging spectra of overlapping Hann-windowed segments. | Checked: detects planted sinusoid bin amidst noise.").refs("Welch, IEEE Trans. Audio 15(2), 1967").related("stft-overlap-add,dft"),
        e("lms-adaptive-filter", "LMS adaptive filter (Widrow–Hoff)", sp, "adaptive filtering", Array, p, "n", "p", lms_adaptive).about("Updates FIR filter weights online by stochastic gradient descent w ← w + μ e x to cancel echo or identify an unknown channel. | Checked: recovers 4-tap filter.").refs("Widrow & Hoff, IRE WESCON 1960").related("rls-adaptive-filter,gradient-descent"),
        e("rls-adaptive-filter", "Recursive Least Squares (RLS) filter", sp, "adaptive filtering", Array, p, "n p^2", "p^2", rls_adaptive).about("Updates the inverse input covariance via Sherman–Morrison every sample for far faster convergence than LMS. | Checked: recovers 4-tap filter in 120 samples.").refs("Haykin, Adaptive Filter Theory §9").related("lms-adaptive-filter,sherman-morrison"),
        e("burg-ar", "Burg maximum-entropy AR estimator", sp, "spectral estimation", Array, p, "n p", "n", burg_ar).about("Estimates autoregressive coefficients by minimising forward and backward prediction errors simultaneously, guaranteeing a stable all-pole model (|k_m| < 1). | Checked on synthetic AR(2).").refs("Burg, PhD thesis, Stanford, 1975").related("levinson-durbin"),
        e("kaiser-window-fir", "Kaiser-windowed FIR filter", sp, "filter design", Array, p, "n", "n", kaiser_window_fir).about("Shapes an ideal sinc filter using the I₀ Bessel Kaiser window to trade main-lobe width directly against stopband attenuation. | Checked: passband ≈ 1, stopband < 0.02.").refs("Kaiser, 1966; Oppenheim & Schafer §7.5").related("fir-lowpass,butterworth-biquad"),
        e("chebyshev-iir", "Chebyshev Type-I low-pass IIR", sp, "filter design", Series, p, "n", "1", chebyshev_iir).about("Allows controlled equiripple in the passband to achieve a sharper cutoff roll-off than Butterworth of the same order. | Checked: DC gain, passband & stopband attenuation.").refs("Oppenheim & Schafer, Appendix B").related("butterworth-biquad,biquad"),
        e("notch-biquad", "IIR notch biquad filter", sp, "filter design", Series, p, "n", "1", notch_biquad).about("Places zeros directly on the unit circle to annihilate one narrowband hum frequency while leaving nearby tones untouched. | Checked: gain < 10⁻¹⁰ at f₀.").refs("Bristow-Johnson, Audio EQ Cookbook").related("biquad,butterworth-biquad"),
        e("cepstrum-pitch", "Real cepstrum pitch detector", sp, "pitch detection", Series, p, "n^2", "n", cepstrum_pitch).about("Takes the inverse DFT of the log-magnitude spectrum so periodic harmonic peaks collapse into a single spike at the fundamental period (quefrency). | Checked on 6-harmonic tone.").refs("Bogert, Healy & Tukey, 1963; Noll, JASA 41, 1967").related("yin-pitch,autocorrelation"),
        e("dtw-signal", "Dynamic Time Warping (DTW)", sp, "sequence alignment", Matrix, p, "n m", "n m", dtw_signal).about("Aligns two time series that run at varying speeds by finding the minimum-cost monotone path through their distance matrix. | Checked: zero distance on warped copy.").refs("Sakoe & Chiba, IEEE Trans. ASSP 26, 1978").related("levenshtein,needleman-wunsch"),
        e("phase-vocoder-freq", "Phase vocoder instantaneous frequency", sp, "time–frequency", Table, p, "n", "n", phase_vocoder_freq).about("Refines FFT bin frequencies to sub-bin precision by unwrapping the phase advance between overlapping STFT frames. | Checked on an off-bin tone.").refs("Flanagan & Golden, BSTJ 45, 1966; Dolson, CMJ 10, 1986").related("stft-overlap-add,hilbert-transform"),
        e("polyphase-decimate", "Polyphase decimation filter", sp, "multirate DSP", Series, p, "n", "m", polyphase_decimate).about("Splits an anti-aliasing FIR filter into M subfilters running at the lower output rate, saving a factor of M multiplies. | Checked: matches direct convolution and rejects aliasing tone.").refs("Bellanger, Bonnerot & Coudreuse, IEEE Trans. ASSP 24, 1976").related("fir-lowpass,overlap-save"),
    ]
}
