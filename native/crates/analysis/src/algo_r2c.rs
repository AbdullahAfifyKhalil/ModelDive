//! Round two (ROADMAP 6u): former numerical / number-theory / optimisation / sampling stubs —
//! LLL, AKS, the shifted QR algorithm, Golub–Kahan SVD, a primal–dual interior-point LP solver,
//! Hamiltonian Monte Carlo and Schönhage–Strassen multiplication. Each run checks itself
//! against an independent reference and reports `verified`.

use super::{e, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::obj;

fn mat_of(rows: &[Vec<f64>]) -> Mat {
    let r = rows.len();
    let c = rows.first().map_or(0, |x| x.len());
    Mat { r, c, v: rows.iter().flatten().copied().collect() }
}

// ---------- LLL ----------

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn gram_schmidt(b: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = b.len();
    let mut bs: Vec<Vec<f64>> = Vec::new();
    let mut mu = vec![vec![0.0; n]; n];
    for i in 0..n {
        let mut v = b[i].clone();
        for j in 0..i {
            mu[i][j] = dot(&b[i], &bs[j]) / dot(&bs[j], &bs[j]);
            for k in 0..v.len() {
                v[k] -= mu[i][j] * bs[j][k];
            }
        }
        bs.push(v);
    }
    (bs, mu)
}

/// Exact integer determinant (Bareiss).
pub fn det_int(m: &[Vec<i128>]) -> i128 {
    let n = m.len();
    let mut a = m.to_vec();
    let mut sign = 1i128;
    let mut prev = 1i128;
    for k in 0..n {
        if a[k][k] == 0 {
            let Some(p) = (k + 1..n).find(|&r| a[r][k] != 0) else { return 0 };
            a.swap(k, p);
            sign = -sign;
        }
        for i in k + 1..n {
            for j in k + 1..n {
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) / prev;
            }
        }
        prev = a[k][k];
    }
    sign * a[n - 1][n - 1]
}

pub fn lll_reduce(b: &mut [Vec<f64>], delta: f64, t: &mut Tracer) {
    let n = b.len();
    let mut k = 1;
    let mut guard = 0;
    while k < n && guard < 100_000 {
        guard += 1;
        for j in (0..k).rev() {
            let (_, mu) = gram_schmidt(b);
            let q = mu[k][j].round();
            if q != 0.0 {
                for c in 0..b[k].len() {
                    b[k][c] -= q * b[j][c];
                }
                t.op(1);
            }
        }
        let (bs, mu) = gram_schmidt(b);
        t.cmp();
        if dot(&bs[k], &bs[k]) >= (delta - mu[k][k - 1].powi(2)) * dot(&bs[k - 1], &bs[k - 1]) {
            k += 1;
        } else {
            b.swap(k, k - 1);
            t.swap();
            k = (k - 1).max(1);
        }
        let m = mat_of(b);
        let kk = k;
        t.lazy(|| format!("k = {kk}: basis lengths {:?}", b.iter().map(|v| dot(v, v).sqrt().round()).collect::<Vec<_>>()), || Frame::Matrix { m, hi: (0..m_cols(b)).map(|c| (kk.min(n - 1), c)).collect() });
    }
}

fn m_cols(b: &[Vec<f64>]) -> usize {
    b.first().map_or(0, |r| r.len())
}

fn lll(i: &Input, t: &mut Tracer) -> Res {
    let d = i.p("dim", 4.0).clamp(2.0, 8.0) as usize;
    let mut g = Rng(i.seed ^ 0x111);
    let mut b: Vec<Vec<f64>>;
    loop {
        b = (0..d).map(|_| (0..d).map(|_| (g.below(201) as f64) - 100.0).collect()).collect();
        if det_int(&to_int(&b)) != 0 {
            break;
        }
    }
    let det0 = det_int(&to_int(&b)).abs();
    let orig = b.clone();
    lll_reduce(&mut b, 0.75, t);
    let (bs, mu) = gram_schmidt(&b);
    let mut ok = det_int(&to_int(&b)).abs() == det0 && b.iter().flatten().all(|x| x.fract() == 0.0);
    for k in 1..d {
        for j in 0..k {
            ok &= mu[k][j].abs() <= 0.5 + 1e-9;
        }
        ok &= dot(&bs[k], &bs[k]) >= (0.75 - mu[k][k - 1].powi(2)) * dot(&bs[k - 1], &bs[k - 1]) - 1e-6;
    }
    let first = dot(&b[0], &b[0]).sqrt();
    Ok(obj! { "basis_before" => mat_of(&orig).rows().iter().map(|r| nums_json(r)).collect::<Vec<_>>(), "reduced" => b.iter().map(|r| nums_json(r)).collect::<Vec<_>>(), "shortest_length" => first, "determinant" => det0 as f64, "verified" => ok })
}

fn to_int(b: &[Vec<f64>]) -> Vec<Vec<i128>> {
    b.iter().map(|r| r.iter().map(|&x| x as i128).collect()).collect()
}

// ---------- AKS ----------

fn mulmod(a: u64, b: u64, m: u64) -> u64 {
    (a as u128 * b as u128 % m as u128) as u64
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn polymul(a: &[u64], b: &[u64], r: usize, n: u64, t: &mut Tracer) -> Vec<u64> {
    let mut c = vec![0u64; r];
    for (i, &x) in a.iter().enumerate() {
        if x == 0 {
            continue;
        }
        for (j, &y) in b.iter().enumerate() {
            let k = (i + j) % r;
            c[k] = (c[k] + mulmod(x, y, n)) % n;
        }
        t.op(b.len() as u64);
    }
    c
}

/// AKS (Agrawal–Kayal–Saxena 2004), with the Lenstra–Pomerance r bound left as in the paper.
pub fn aks(n: u64, t: &mut Tracer) -> (bool, String) {
    if n < 2 {
        return (false, "below 2".into());
    }
    // 1. Perfect power?
    for b in 2..64u32 {
        let a = (n as f64).powf(1.0 / b as f64).round() as u64;
        for c in a.saturating_sub(1)..=a + 1 {
            if c >= 2 && c.checked_pow(b) == Some(n) {
                return (false, format!("{c}^{b}"));
            }
        }
    }
    // 2. Smallest r with ord_r(n) > log2(n)^2.
    let lg = (n as f64).log2();
    let lim = (lg * lg).floor() as u64;
    let mut r = 2u64;
    loop {
        if gcd(r, n) == 1 {
            let mut k = 1u64;
            let mut x = n % r;
            while x != 1 && k <= lim {
                x = mulmod(x, n, r);
                k += 1;
            }
            if k > lim {
                break;
            }
        }
        r += 1;
    }
    // 3. Small factors.
    for a in 2..=r.min(n - 1) {
        let g = gcd(a, n);
        if g > 1 && g < n {
            return (false, format!("factor {g}"));
        }
    }
    // 4.
    if n <= r {
        return (true, format!("n ≤ r = {r}"));
    }
    // 5. (X + a)^n ≡ X^n + a mod (X^r − 1, n) for a ≤ √φ(r)·log2 n.
    let phi = (1..=r).filter(|&k| gcd(k, r) == 1).count() as f64;
    let amax = (phi.sqrt() * lg).floor() as u64;
    let ru = r as usize;
    for a in 1..=amax {
        let mut base = vec![0u64; ru];
        base[0] = a % n;
        base[1 % ru] = (base[1 % ru] + 1) % n;
        let mut res = vec![0u64; ru];
        res[0] = 1;
        let mut e = n;
        while e > 0 {
            if e & 1 == 1 {
                res = polymul(&res, &base, ru, n, t);
            }
            base = polymul(&base, &base, ru, n, t);
            e >>= 1;
        }
        let mut want = vec![0u64; ru];
        want[(n % r) as usize] = 1;
        want[0] = (want[0] + a) % n;
        if res != want {
            return (false, format!("(X+{a})^n test fails (r = {r})"));
        }
    }
    (true, format!("passes all {amax} polynomial checks with r = {r}"))
}

fn trial(n: u64) -> bool {
    n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| n % d != 0)
}

fn aks_e(i: &Input, t: &mut Tracer) -> Res {
    let lo = (i.target.max(0.0) as u64) * 3 + 2;
    let mut rows = Vec::new();
    let mut ok = true;
    let mut primes = Vec::new();
    for n in lo..lo + 24 {
        let (p, why) = aks(n, t);
        ok &= p == trial(n);
        if p {
            primes.push(n as f64);
        }
        rows.push((n.to_string(), format!("{} — {why}", if p { "prime" } else { "composite" })));
        let r2 = rows.clone();
        let hi = vec![r2.len() - 1];
        t.lazy(|| format!("{n}: {}", if p { "prime" } else { "composite" }), || Frame::Table { rows: r2, hi });
    }
    Ok(obj! { "range" => format!("{lo}..{}", lo + 24), "primes" => nums_json(&primes), "verified" => ok })
}

// ---------- eigenvalues: shifted QR, Jacobi reference ----------

/// Cyclic Jacobi eigenvalues of a symmetric matrix (the reference), sorted ascending.
pub fn jacobi_eigs(a: &Mat) -> Vec<f64> {
    let n = a.r;
    let mut m = a.rows();
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|p| (0..n).filter(move |&q| q != p).map(move |q| (p, q))).map(|(p, q)| m[p][q] * m[p][q]).sum();
        if off < 1e-22 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if m[p][q].abs() < 1e-300 {
                    continue;
                }
                let th = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let tt = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let tt = if th == 0.0 { 1.0 } else { tt };
                let c = 1.0 / (tt * tt + 1.0).sqrt();
                let s = tt * c;
                for k in 0..n {
                    let (x, y) = (m[k][p], m[k][q]);
                    m[k][p] = c * x - s * y;
                    m[k][q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (m[p][k], m[q][k]);
                    m[p][k] = c * x - s * y;
                    m[q][k] = s * x + c * y;
                }
            }
        }
    }
    let mut v: Vec<f64> = (0..n).map(|k| m[k][k]).collect();
    v.sort_by(f64::total_cmp);
    v
}

/// Hessenberg reduction then Wilkinson-shifted QR steps (Givens) with deflation; real
/// eigenvalues (symmetric input), sorted ascending.
pub fn qr_eigs(a: &Mat, t: &mut Tracer) -> Vec<f64> {
    let n = a.r;
    let mut h = a.rows();
    // Householder to upper Hessenberg.
    for k in 0..n.saturating_sub(2) {
        let x: Vec<f64> = (k + 1..n).map(|r| h[r][k]).collect();
        let al = -x[0].signum().max(0.0).mul_add(2.0, -1.0) * dot(&x, &x).sqrt();
        let mut v = x.clone();
        v[0] -= al;
        let vn = dot(&v, &v);
        if vn < 1e-30 {
            continue;
        }
        for c in 0..n {
            let s: f64 = (0..v.len()).map(|q| v[q] * h[k + 1 + q][c]).sum::<f64>() * 2.0 / vn;
            for q in 0..v.len() {
                h[k + 1 + q][c] -= s * v[q];
            }
        }
        for r in 0..n {
            let s: f64 = (0..v.len()).map(|q| v[q] * h[r][k + 1 + q]).sum::<f64>() * 2.0 / vn;
            for q in 0..v.len() {
                h[r][k + 1 + q] -= s * v[q];
            }
        }
        t.op((n * n) as u64);
    }
    let mut out = Vec::new();
    let mut hi = n;
    let mut iters = 0;
    while hi > 0 && iters < 10_000 {
        iters += 1;
        if hi == 1 {
            out.push(h[0][0]);
            break;
        }
        let m = hi - 1;
        if h[m][m - 1].abs() <= 1e-14 * (h[m][m].abs() + h[m - 1][m - 1].abs()) {
            out.push(h[m][m]);
            hi -= 1;
            continue;
        }
        // Wilkinson shift from the trailing 2×2.
        let (aa, bb, cc, dd) = (h[m - 1][m - 1], h[m - 1][m], h[m][m - 1], h[m][m]);
        let tr = aa + dd;
        let det = aa * dd - bb * cc;
        let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
        let (l1, l2) = (tr / 2.0 + disc, tr / 2.0 - disc);
        let mu = if (l1 - dd).abs() < (l2 - dd).abs() { l1 } else { l2 };
        for k in 0..hi {
            h[k][k] -= mu;
        }
        let mut rots = Vec::new();
        for k in 0..hi - 1 {
            let (x, y) = (h[k][k], h[k + 1][k]);
            let r = x.hypot(y);
            let (c, s) = if r == 0.0 { (1.0, 0.0) } else { (x / r, y / r) };
            for col in 0..n {
                let (p, q) = (h[k][col], h[k + 1][col]);
                h[k][col] = c * p + s * q;
                h[k + 1][col] = -s * p + c * q;
            }
            rots.push((c, s));
        }
        for (k, &(c, s)) in rots.iter().enumerate() {
            for row in 0..n {
                let (p, q) = (h[row][k], h[row][k + 1]);
                h[row][k] = c * p + s * q;
                h[row][k + 1] = -s * p + c * q;
            }
        }
        for k in 0..hi {
            h[k][k] += mu;
        }
        t.op((4 * n * hi) as u64);
        let snap = mat_of(&h);
        let it = iters;
        t.lazy(|| format!("QR step {it}, shift {mu:.4}, sub-diagonal {:.2e}", h[m][m - 1].abs()), || Frame::Matrix { m: snap, hi: vec![(m, m - 1)] });
    }
    out.sort_by(f64::total_cmp);
    out
}

fn is_sym(a: &Mat) -> bool {
    a.r == a.c && (0..a.r).all(|p| (0..a.c).all(|q| (a.at(p, q) - a.at(q, p)).abs() < 1e-9))
}

fn qr_algorithm(i: &Input, t: &mut Tracer) -> Res {
    let a = &i.mat;
    if a.r == 0 || a.r != a.c {
        return Err("needs a square matrix".into());
    }
    let ev = qr_eigs(a, t);
    let ok = is_sym(a) && {
        let want = jacobi_eigs(a);
        ev.len() == want.len() && ev.iter().zip(&want).all(|(x, y)| (x - y).abs() < 1e-8 * (1.0 + y.abs()))
    };
    Ok(obj! { "eigenvalues" => nums_json(&ev), "reference" => "cyclic Jacobi (symmetric input)", "verified" => ok })
}

// ---------- Golub–Kahan SVD ----------

fn householder_vec(x: &[f64]) -> Option<Vec<f64>> {
    let nx = dot(x, x).sqrt();
    if nx < 1e-300 {
        return None;
    }
    let mut v = x.to_vec();
    v[0] += if x[0] >= 0.0 { nx } else { -nx };
    let nv = dot(&v, &v).sqrt();
    if nv < 1e-300 {
        return None;
    }
    Some(v.iter().map(|z| z / nv).collect())
}

/// A = U Σ Vᵀ for square A: Householder bidiagonalisation, then implicit-shift Golub–Kahan steps.
pub fn gk_svd(a: &Mat, t: &mut Tracer) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
    let n = a.r;
    let mut b = a.rows();
    let eye = |n: usize| (0..n).map(|r| (0..n).map(|c| if r == c { 1.0 } else { 0.0 }).collect::<Vec<f64>>()).collect::<Vec<_>>();
    let (mut u, mut v) = (eye(n), eye(n));
    for k in 0..n {
        let x: Vec<f64> = (k..n).map(|r| b[r][k]).collect();
        if let Some(h) = householder_vec(&x) {
            for c in 0..n {
                let s: f64 = (0..h.len()).map(|q| h[q] * b[k + q][c]).sum::<f64>() * 2.0;
                for q in 0..h.len() {
                    b[k + q][c] -= s * h[q];
                }
            }
            for r in 0..n {
                let s: f64 = (0..h.len()).map(|q| h[q] * u[r][k + q]).sum::<f64>() * 2.0;
                for q in 0..h.len() {
                    u[r][k + q] -= s * h[q];
                }
            }
        }
        if k + 2 <= n.saturating_sub(1) {
            let x: Vec<f64> = (k + 1..n).map(|c| b[k][c]).collect();
            if let Some(h) = householder_vec(&x) {
                for r in 0..n {
                    let s: f64 = (0..h.len()).map(|q| h[q] * b[r][k + 1 + q]).sum::<f64>() * 2.0;
                    for q in 0..h.len() {
                        b[r][k + 1 + q] -= s * h[q];
                    }
                    let s: f64 = (0..h.len()).map(|q| h[q] * v[r][k + 1 + q]).sum::<f64>() * 2.0;
                    for q in 0..h.len() {
                        v[r][k + 1 + q] -= s * h[q];
                    }
                }
            }
        }
        t.op((n * n) as u64);
    }
    let snap = mat_of(&b);
    t.lazy(|| "bidiagonal form A = U B Vᵀ".to_string(), || Frame::Matrix { m: snap, hi: vec![] });
    let col_rot = |m: &mut Vec<Vec<f64>>, k: usize, j: usize, c: f64, s: f64| {
        for row in m.iter_mut() {
            let (p, q) = (row[k], row[j]);
            row[k] = c * p + s * q;
            row[j] = -s * p + c * q;
        }
    };
    let giv = |y: f64, z: f64| {
        let r = y.hypot(z);
        if r == 0.0 { (1.0, 0.0) } else { (y / r, z / r) }
    };
    let mut iters = 0;
    while iters < 200 * n.max(1) {
        iters += 1;
        for k in 0..n.saturating_sub(1) {
            if b[k][k + 1].abs() <= 1e-15 * (b[k][k].abs() + b[k + 1][k + 1].abs()) {
                b[k][k + 1] = 0.0;
            }
        }
        let mut hi = n.saturating_sub(1);
        while hi > 0 && b[hi - 1][hi] == 0.0 {
            hi -= 1;
        }
        if hi == 0 {
            break;
        }
        let mut lo = hi - 1;
        while lo > 0 && b[lo - 1][lo] != 0.0 {
            lo -= 1;
        }
        // A zero on the diagonal: rotate its row's super-diagonal away (to the right).
        if let Some(z) = (lo..hi).find(|&k| b[k][k].abs() < 1e-300) {
            for j in z + 1..=hi {
                let (c, s) = giv(b[j][j], b[z][j]);
                for col in 0..n {
                    let (p, q) = (b[j][col], b[z][col]);
                    b[j][col] = c * p + s * q;
                    b[z][col] = -s * p + c * q;
                }
                col_rot(&mut u, j, z, c, s);
            }
            continue;
        }
        let dm = b[hi - 1][hi - 1];
        let fm = if hi - 1 > lo { b[hi - 2][hi - 1] } else { 0.0 };
        let (dn, fnn) = (b[hi][hi], b[hi - 1][hi]);
        let (t11, t12, t22) = (dm * dm + fm * fm, dm * fnn, dn * dn + fnn * fnn);
        let dd = (t11 - t22) / 2.0;
        let den = dd + if dd >= 0.0 { 1.0 } else { -1.0 } * (dd * dd + t12 * t12).sqrt();
        let mu = if den == 0.0 { t22 } else { t22 - t12 * t12 / den };
        let mut y = b[lo][lo] * b[lo][lo] - mu;
        let mut z = b[lo][lo] * b[lo][lo + 1];
        for k in lo..hi {
            let (c, s) = giv(y, z);
            col_rot(&mut b, k, k + 1, c, s);
            col_rot(&mut v, k, k + 1, c, s);
            y = b[k][k];
            z = b[k + 1][k];
            let (c, s) = giv(y, z);
            for col in 0..n {
                let (p, q) = (b[k][col], b[k + 1][col]);
                b[k][col] = c * p + s * q;
                b[k + 1][col] = -s * p + c * q;
            }
            col_rot(&mut u, k, k + 1, c, s);
            if k + 1 < hi {
                y = b[k][k + 1];
                z = b[k][k + 2];
            }
        }
        t.op((8 * n * (hi - lo + 1)) as u64);
        let snap = mat_of(&b);
        let (l, h) = (lo, hi);
        t.lazy(|| format!("Golub–Kahan step on rows {l}..{h}, shift {mu:.4}"), || Frame::Matrix { m: snap, hi: (l..h).map(|k| (k, k + 1)).collect() });
    }
    let mut s: Vec<f64> = (0..n).map(|k| b[k][k]).collect();
    for k in 0..n {
        if s[k] < 0.0 {
            s[k] = -s[k];
            for row in u.iter_mut() {
                row[k] = -row[k];
            }
        }
    }
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&p, &q| s[q].total_cmp(&s[p]));
    let s2: Vec<f64> = ord.iter().map(|&k| s[k]).collect();
    let pu: Vec<Vec<f64>> = u.iter().map(|r| ord.iter().map(|&k| r[k]).collect()).collect();
    let pv: Vec<Vec<f64>> = v.iter().map(|r| ord.iter().map(|&k| r[k]).collect()).collect();
    (pu, s2, pv)
}

fn svd_gk(i: &Input, t: &mut Tracer) -> Res {
    let a = &i.mat;
    if a.r == 0 || a.r != a.c {
        return Err("needs a square matrix".into());
    }
    let n = a.r;
    let (u, s, v) = gk_svd(a, t);
    let mut err: f64 = 0.0;
    let mut orth: f64 = 0.0;
    for p in 0..n {
        for q in 0..n {
            let x: f64 = (0..n).map(|k| u[p][k] * s[k] * v[q][k]).sum();
            err = err.max((x - a.at(p, q)).abs());
            let uu: f64 = (0..n).map(|k| u[k][p] * u[k][q]).sum();
            let vv: f64 = (0..n).map(|k| v[k][p] * v[k][q]).sum();
            let id = if p == q { 1.0 } else { 0.0 };
            orth = orth.max((uu - id).abs()).max((vv - id).abs());
        }
    }
    // Reference: singular values = √eig(AᵀA) by Jacobi.
    let mut ata = Mat::new(n, n);
    for p in 0..n {
        for q in 0..n {
            ata.set(p, q, (0..n).map(|k| a.at(k, p) * a.at(k, q)).sum());
        }
    }
    let mut want: Vec<f64> = jacobi_eigs(&ata).iter().map(|x| x.max(0.0).sqrt()).collect();
    want.reverse();
    let scale = 1.0 + want.first().copied().unwrap_or(0.0);
    let ok = err < 1e-9 * scale && orth < 1e-9 && s.iter().zip(&want).all(|(x, y)| (x - y).abs() < 1e-7 * scale);
    Ok(obj! { "singular_values" => nums_json(&s), "reconstruction_error" => err, "orthogonality_error" => orth, "verified" => ok })
}

// ---------- interior point LP ----------

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[p][c].abs() < 1e-14 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in 0..n {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    Some((0..n).map(|k| b[k] / a[k][k]).collect())
}

/// Primal–dual path following for min cᵀx, Ax = b, x ≥ 0. Returns (x, iterations).
pub fn interior_point_lp(a: &[Vec<f64>], b: &[f64], c: &[f64], t: &mut Tracer) -> (Vec<f64>, usize) {
    let (m, n) = (a.len(), c.len());
    let (mut x, mut s, mut y) = (vec![1.0; n], vec![1.0; n], vec![0.0; m]);
    let mut it = 0;
    while it < 200 {
        it += 1;
        let rp: Vec<f64> = (0..m).map(|r| b[r] - dot(&a[r], &x)).collect();
        let rd: Vec<f64> = (0..n).map(|j| c[j] - (0..m).map(|r| a[r][j] * y[r]).sum::<f64>() - s[j]).collect();
        let mu = dot(&x, &s) / n as f64;
        if mu < 1e-10 && rp.iter().chain(&rd).all(|v| v.abs() < 1e-8) {
            break;
        }
        let sigma = 0.1;
        let rc: Vec<f64> = (0..n).map(|j| sigma * mu - x[j] * s[j]).collect();
        let d: Vec<f64> = (0..n).map(|j| x[j] / s[j]).collect();
        let mut mm = vec![vec![0.0; m]; m];
        for p in 0..m {
            for q in 0..m {
                mm[p][q] = (0..n).map(|j| a[p][j] * d[j] * a[q][j]).sum();
            }
        }
        let rhs: Vec<f64> = (0..m).map(|p| rp[p] + (0..n).map(|j| a[p][j] * (d[j] * rd[j] - rc[j] / s[j])).sum::<f64>()).collect();
        let Some(dy) = solve(mm, rhs) else { break };
        let dx: Vec<f64> = (0..n).map(|j| d[j] * ((0..m).map(|r| a[r][j] * dy[r]).sum::<f64>() - rd[j]) + rc[j] / s[j]).collect();
        let ds: Vec<f64> = (0..n).map(|j| (rc[j] - s[j] * dx[j]) / x[j]).collect();
        let step = |v: &[f64], dv: &[f64]| (0..n).filter(|&j| dv[j] < 0.0).map(|j| -v[j] / dv[j]).fold(1.0f64, f64::min);
        let (ap, ad) = ((0.99 * step(&x, &dx)).min(1.0), (0.99 * step(&s, &ds)).min(1.0));
        for j in 0..n {
            x[j] += ap * dx[j];
            s[j] += ad * ds[j];
        }
        for r in 0..m {
            y[r] += ad * dy[r];
        }
        t.op((n * m * m) as u64);
        let xs = x.clone();
        t.lazy(|| format!("iteration {it}: duality measure μ = {mu:.3e}"), || Frame::Series { xy: xs.iter().enumerate().map(|(k, &v)| [k as f64, v]).collect(), marks: vec![] });
    }
    (x, it)
}

fn interior_point(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x1e);
    let (m, n) = (3usize, 4usize);
    let gm: Vec<Vec<f64>> = (0..m).map(|_| (0..n).map(|_| 1.0 + g.below(9) as f64).collect()).collect();
    let h: Vec<f64> = (0..m).map(|_| 20.0 + g.below(30) as f64).collect();
    let p: Vec<f64> = (0..n).map(|_| 1.0 + g.below(9) as f64).collect();
    // Standard form with slacks: min −pᵀx, [G I][x; w] = h.
    let a: Vec<Vec<f64>> = (0..m).map(|r| (0..n + m).map(|j| if j < n { gm[r][j] } else if j - n == r { 1.0 } else { 0.0 }).collect()).collect();
    let c: Vec<f64> = (0..n + m).map(|j| if j < n { -p[j] } else { 0.0 }).collect();
    let (x, its) = interior_point_lp(&a, &h, &c, t);
    let val = -dot(&c, &x);
    // Reference: best basic feasible solution over all m-column bases.
    let cols = n + m;
    let mut best = f64::NEG_INFINITY;
    for mask in 0u32..(1 << cols) {
        if mask.count_ones() as usize != m {
            continue;
        }
        let idx: Vec<usize> = (0..cols).filter(|&j| mask >> j & 1 == 1).collect();
        let bm: Vec<Vec<f64>> = (0..m).map(|r| idx.iter().map(|&j| a[r][j]).collect()).collect();
        if let Some(xb) = solve(bm, h.clone()) {
            if xb.iter().all(|&v| v >= -1e-9) {
                best = best.max(idx.iter().zip(&xb).map(|(&j, &v)| -c[j] * v).sum());
            }
        }
    }
    Ok(obj! { "objective" => val, "x" => nums_json(&x[..n]), "iterations" => its, "vertex_enumeration_optimum" => best, "verified" => (val - best).abs() < 1e-6 * (1.0 + best.abs()) })
}

// ---------- Hamiltonian Monte Carlo ----------

fn hmc(i: &Input, t: &mut Tracer) -> Res {
    let rho = i.p("rho", 0.8).clamp(-0.95, 0.95);
    let ns = i.p("samples", 3000.0).clamp(100.0, 100_000.0) as usize;
    let (eps, steps) = (i.p("step", 0.15), i.p("leapfrog", 20.0) as usize);
    let det = 1.0 - rho * rho;
    // U(q) = ½ qᵀ Σ⁻¹ q, Σ⁻¹ = [[1, −ρ], [−ρ, 1]] / (1 − ρ²).
    let grad = |q: [f64; 2]| [(q[0] - rho * q[1]) / det, (q[1] - rho * q[0]) / det];
    let u = |q: [f64; 2]| 0.5 * (q[0] * q[0] - 2.0 * rho * q[0] * q[1] + q[1] * q[1]) / det;
    let mut g = Rng(i.seed ^ 0x4c);
    let mut q = [2.0, -2.0];
    let mut samples = Vec::with_capacity(ns);
    let mut acc = 0usize;
    let mut max_dh: f64 = 0.0;
    for k in 0..ns {
        let p0 = [g.normal(), g.normal()];
        let (mut qn, mut p) = (q, p0);
        let gr = grad(qn);
        p = [p[0] - eps / 2.0 * gr[0], p[1] - eps / 2.0 * gr[1]];
        for s in 0..steps {
            qn = [qn[0] + eps * p[0], qn[1] + eps * p[1]];
            let gr = grad(qn);
            let f = if s + 1 == steps { eps / 2.0 } else { eps };
            p = [p[0] - f * gr[0], p[1] - f * gr[1]];
            t.op(1);
        }
        let h0 = u(q) + 0.5 * (p0[0] * p0[0] + p0[1] * p0[1]);
        let h1 = u(qn) + 0.5 * (p[0] * p[0] + p[1] * p[1]);
        max_dh = max_dh.max((h1 - h0).abs());
        if g.f() < (h0 - h1).exp() {
            q = qn;
            acc += 1;
        }
        samples.push(q);
        if k < 300 {
            let s2 = samples.clone();
            t.lazy(|| format!("sample {k}: ({:.2}, {:.2}), ΔH = {:.3}", q[0], q[1], h1 - h0), || Frame::Series { xy: s2, marks: vec![q] });
        }
    }
    let burn = ns / 10;
    let s = &samples[burn..];
    let m = s.len() as f64;
    let mx = s.iter().map(|v| v[0]).sum::<f64>() / m;
    let my = s.iter().map(|v| v[1]).sum::<f64>() / m;
    let vx = s.iter().map(|v| (v[0] - mx).powi(2)).sum::<f64>() / m;
    let vy = s.iter().map(|v| (v[1] - my).powi(2)).sum::<f64>() / m;
    let cxy = s.iter().map(|v| (v[0] - mx) * (v[1] - my)).sum::<f64>() / m;
    let ok = mx.abs() < 0.15 && my.abs() < 0.15 && (vx - 1.0).abs() < 0.2 && (vy - 1.0).abs() < 0.2 && (cxy - rho).abs() < 0.15;
    Ok(obj! { "mean" => nums_json(&[mx, my]), "covariance" => nums_json(&[vx, cxy, vy]), "target_covariance" => nums_json(&[1.0, rho, 1.0]), "acceptance" => acc as f64 / ns as f64, "max_energy_error" => max_dh, "verified" => ok })
}

// ---------- Schönhage–Strassen ----------

type Big = Vec<u64>; // base 2³², little endian, each limb < 2³²

fn trim(mut a: Big) -> Big {
    while a.len() > 1 && *a.last().unwrap() == 0 {
        a.pop();
    }
    if a.is_empty() {
        a.push(0);
    }
    a
}
fn big_cmp(a: &Big, b: &Big) -> std::cmp::Ordering {
    let (a, b) = (trim(a.clone()), trim(b.clone()));
    a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev()))
}
fn big_add(a: &Big, b: &Big) -> Big {
    let mut r = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut c = 0u64;
    for k in 0..a.len().max(b.len()) {
        let s = a.get(k).copied().unwrap_or(0) + b.get(k).copied().unwrap_or(0) + c;
        r.push(s & 0xffff_ffff);
        c = s >> 32;
    }
    r.push(c);
    trim(r)
}
fn big_sub(a: &Big, b: &Big) -> Big {
    let mut r = Vec::with_capacity(a.len());
    let mut br = 0i64;
    for k in 0..a.len() {
        let mut s = a[k] as i64 - b.get(k).copied().unwrap_or(0) as i64 - br;
        br = 0;
        if s < 0 {
            s += 1 << 32;
            br = 1;
        }
        r.push(s as u64);
    }
    trim(r)
}
pub fn big_mul(a: &Big, b: &Big, t: &mut Tracer) -> Big {
    let mut r = vec![0u64; a.len() + b.len() + 1];
    for (i, &x) in a.iter().enumerate() {
        let mut c = 0u64;
        for (j, &y) in b.iter().enumerate() {
            let s = r[i + j] + x * y + c;
            r[i + j] = s & 0xffff_ffff;
            c = s >> 32;
        }
        let mut k = i + b.len();
        while c > 0 {
            let s = r[k] + c;
            r[k] = s & 0xffff_ffff;
            c = s >> 32;
            k += 1;
        }
        t.op(b.len() as u64);
    }
    trim(r)
}
fn big_shl(a: &Big, s: usize) -> Big {
    let (w, b) = (s / 32, s % 32);
    let mut r = vec![0u64; w];
    let mut c = 0u64;
    for &x in a {
        let v = (x << b) | c;
        r.push(v & 0xffff_ffff);
        c = v >> 32;
    }
    r.push(c);
    trim(r)
}
fn big_bits(a: &Big, lo: usize, len: usize) -> Big {
    // Bits [lo, lo+len) as a number.
    let mut r = vec![0u64; len / 32 + 1];
    for k in 0..len {
        let p = lo + k;
        if a.get(p / 32).is_some_and(|&x| x >> (p % 32) & 1 == 1) {
            r[k / 32] |= 1 << (k % 32);
        }
    }
    trim(r)
}
fn big_from_dec(s: &str) -> Big {
    let mut r: Big = vec![0];
    for ch in s.bytes().filter(u8::is_ascii_digit) {
        let mut c = (ch - b'0') as u64;
        for x in r.iter_mut() {
            let v = *x * 10 + c;
            *x = v & 0xffff_ffff;
            c = v >> 32;
        }
        if c > 0 {
            r.push(c);
        }
    }
    trim(r)
}
pub fn big_to_dec(a: &Big) -> String {
    let mut a = trim(a.clone());
    if a == vec![0] {
        return "0".into();
    }
    let mut out = Vec::new();
    while a != vec![0] {
        let mut rem = 0u64;
        for x in a.iter_mut().rev() {
            let v = (rem << 32) | *x;
            *x = v / 1_000_000_000;
            rem = v % 1_000_000_000;
        }
        a = trim(a);
        out.push(rem);
    }
    let mut s = out.last().unwrap().to_string();
    for x in out.iter().rev().skip(1) {
        s.push_str(&format!("{x:09}"));
    }
    s
}

/// Reduce modulo 2^K + 1: alternating sum of K-bit chunks (2^K ≡ −1).
fn fmod(a: &Big, k: usize) -> Big {
    let f = big_add(&big_shl(&vec![1], k), &vec![1]);
    let x = trim(a.clone());
    if big_cmp(&x, &f) == std::cmp::Ordering::Less {
        return x;
    }
    let (mut pos, mut neg): (Big, Big) = (vec![0], vec![0]);
    let bits = x.len() * 32;
    let mut c = 0;
    while c * k < bits {
        let ch = big_bits(&x, c * k, k);
        if c % 2 == 0 {
            pos = big_add(&pos, &ch);
        } else {
            neg = big_add(&neg, &ch);
        }
        c += 1;
    }
    let (p, q) = (fmod(&pos, k), fmod(&neg, k));
    if big_cmp(&p, &q) != std::cmp::Ordering::Less { big_sub(&p, &q) } else { big_sub(&big_add(&p, &f), &q) }
}

/// One level of Schönhage–Strassen: pieces of b bits, a length-N negacyclic-free cyclic NTT
/// over Z/(2^K + 1) where 2 is a 2K-th root of unity, pointwise products (schoolbook).
pub fn ssa_mul(a: &Big, b: &Big, t: &mut Tracer) -> Big {
    let bits = |x: &Big| trim(x.clone()).len() * 32;
    let total = bits(a).max(bits(b)).max(32);
    let mut nn = 4usize;
    let (mut pb, mut kk);
    loop {
        pb = total.div_ceil(nn / 2);
        kk = (2 * pb + nn.trailing_zeros() as usize + 2).div_ceil(32) * 32;
        while (2 * kk) % nn != 0 {
            kk += 32;
        }
        if pb <= 64 || nn >= 1024 {
            break;
        }
        nn *= 2;
    }
    let piece = |x: &Big| (0..nn).map(|j| if j < nn / 2 { big_bits(x, j * pb, pb) } else { vec![0] }).collect::<Vec<Big>>();
    let (mut fa, mut fb) = (piece(a), piece(b));
    let lg = nn.trailing_zeros() as usize;
    let f = big_add(&big_shl(&vec![1], kk), &vec![1]);
    let ntt = |v: &mut Vec<Big>, inv: bool, t: &mut Tracer| {
        for i in 1..nn {
            let mut j = 0;
            for bt in 0..lg {
                j |= ((i >> bt) & 1) << (lg - 1 - bt);
            }
            if i < j {
                v.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= nn {
            // ω_len = 2^(2K/len); the inverse is 2^(2K − 2K/len).
            let step = 2 * kk / len;
            for s in (0..nn).step_by(len) {
                for j in 0..len / 2 {
                    let e = if inv { (2 * kk - step * j % (2 * kk)) % (2 * kk) } else { step * j % (2 * kk) };
                    let w = fmod(&big_shl(&v[s + j + len / 2], e), kk);
                    let u = v[s + j].clone();
                    v[s + j] = fmod(&big_add(&u, &w), kk);
                    v[s + j + len / 2] = fmod(&big_sub(&big_add(&u, &f), &w), kk);
                    t.op(1);
                }
            }
            len *= 2;
        }
    };
    ntt(&mut fa, false, t);
    ntt(&mut fb, false, t);
    t.lazy(|| format!("forward transforms: N = {nn} pieces of {pb} bits mod 2^{kk}+1"), || Frame::Bits { bytes: vec![], hi: vec![] });
    let mut fc: Vec<Big> = (0..nn).map(|j| fmod(&big_mul(&fa[j], &fb[j], t), kk)).collect();
    ntt(&mut fc, true, t);
    let mut r: Big = vec![0];
    for (j, c) in fc.iter().enumerate() {
        // Divide by N: multiply by 2^(2K − log N).
        let c = fmod(&big_shl(c, 2 * kk - lg), kk);
        r = big_add(&r, &big_shl(&c, j * pb));
        if j < 64 {
            let bytes: Vec<u8> = c.iter().flat_map(|x| (*x as u32).to_le_bytes()).collect();
            t.lazy(|| format!("coefficient {j} carried into place"), || Frame::Bits { bytes, hi: vec![] });
        }
    }
    trim(r)
}

fn schonhage(i: &Input, t: &mut Tracer) -> Res {
    let digits: String = i.nums.iter().map(|x| ((x.abs() as u64) % 10).to_string()).collect();
    let half = digits.len().div_ceil(2);
    let (sa, sb) = (format!("9{}", &digits[..half]), format!("7{}", &digits[half..]));
    let (a, b) = (big_from_dec(&sa), big_from_dec(&sb));
    let p = ssa_mul(&a, &b, t);
    let want = big_mul(&a, &b, &mut Tracer::quiet());
    Ok(obj! { "a" => sa.as_str(), "b" => sb.as_str(), "product" => big_to_dec(&p), "verified" => big_cmp(&p, &want) == std::cmp::Ordering::Equal })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    vec![
        e("lll", "LLL lattice reduction", "number theory", "lattice reduction", Matrix, Shape::Params, "d^5 log^3 B", "d^2", lll).param("dim", 4.0, 2.0, 8.0, "lattice dimension").about("Turns a skewed basis of a lattice into short, nearly orthogonal vectors. | Size-reduce each vector against the earlier ones (Gram–Schmidt coefficients |μ| ≤ ½), swap neighbours when the Lovász condition fails (δ = ¾). | Polynomial time; the first vector is within 2^{(d−1)/2} of the shortest. Gram–Schmidt in f64 here (exact for these small entries); checked by the conditions and the exact determinant.").refs("Lenstra, Lenstra & Lovász, Math. Ann. 261, 1982").eq(r"\|b_k^*\|^2\ge(\delta-\mu_{k,k-1}^2)\|b_{k-1}^*\|^2"),
        e("aks", "AKS primality test", "number theory", "primality", Table, Shape::Params, "log^{7.5} n", "log^2 n", aks_e).about("The first proof that primality can be decided in polynomial time without any unproven assumption. | Rule out perfect powers, find r with ord_r(n) > log²n, check small gcds, then test (X+a)ⁿ ≡ Xⁿ + a mod (Xʳ − 1, n). | Õ(log^7.5 n) as in the paper; far slower than Miller–Rabin in practice. Checked against trial division.").refs("Agrawal, Kayal & Saxena, Annals of Math. 160(2), 2004").related("miller-rabin").eq(r"(X+a)^n\equiv X^n+a \pmod{X^r-1,\,n}"),
        e("qr-algorithm", "QR algorithm (shifted)", "numerical", "eigenvalues", Matrix, Shape::Matrix, "n^3", "n^2", qr_algorithm).about("Finds every eigenvalue by factoring A = QR and multiplying back RQ again and again. | Householder reduction to Hessenberg form, Wilkinson shifts, Givens rotations and deflation of converged rows. | O(n³) overall; checked against cyclic Jacobi on symmetric input.").refs("Francis, Computer J. 4, 1961; Kublanovskaya, 1961; Golub & Van Loan §7.5").related("jacobi-eigenvalue,power-iteration").eq(r"A_k-\mu_kI=Q_kR_k,\quad A_{k+1}=R_kQ_k+\mu_kI"),
        e("svd-golub-kahan", "Golub–Kahan SVD", "numerical", "SVD", Matrix, Shape::Matrix, "n^3", "n^2", svd_gk).about("Splits a matrix into rotation × stretch × rotation (A = UΣVᵀ). | Householder bidiagonalisation, then implicit-shift Golub–Kahan QR sweeps on the bidiagonal with deflation (zero diagonals are chased out). | O(n³); checked by reconstruction, orthogonality and √eig(AᵀA).").refs("Golub & Kahan, SIAM J. Numer. Anal. 2, 1965; Golub & Reinsch, Numer. Math. 14, 1970").related("qr-algorithm").eq(r"A=U\Sigma V^\top"),
        e("interior-point", "Interior-point LP (primal–dual)", "optimisation", "linear programming", Series, Shape::Params, "sqrt(n) L iterations", "n^2", interior_point).about("Solves a linear program by walking through the inside of the feasible region instead of along its edges. | Newton steps on the perturbed KKT conditions (σ = 0.1) via the normal equations, step lengths keep x, s > 0. | Polynomial (O(√n L) iterations for short-step variants); checked against vertex enumeration on a random 3×4 LP.").refs("Karmarkar, Combinatorica 4, 1984; Wright, Primal-Dual Interior-Point Methods, 1997").related("simplex").eq(r"\begin{pmatrix}0&A^\top&I\\A&0&0\\S&0&X\end{pmatrix}\begin{pmatrix}\Delta x\\\Delta y\\\Delta s\end{pmatrix}=\begin{pmatrix}r_d\\r_p\\\sigma\mu e-XSe\end{pmatrix}"),
        e("hmc", "Hamiltonian Monte Carlo", "probability and statistics", "sampling", Series, Shape::Params, "N L", "N", hmc).param("rho", 0.8, -0.95, 0.95, "correlation of the target").param("samples", 3000.0, 100.0, 100000.0, "samples").param("step", 0.15, 0.01, 1.0, "leapfrog step").param("leapfrog", 20.0, 1.0, 200.0, "leapfrog steps").about("Samples a distribution by rolling a ball over its negative log-density with random kicks. | Leapfrog integration of Hamilton's equations, Metropolis accept on the energy error. | Checked: sample mean and covariance of a correlated 2-D Gaussian.").refs("Duane et al., Phys. Lett. B 195, 1987; Neal, 'MCMC using Hamiltonian dynamics', 2011").related("metropolis-hastings,gibbs-sampling").eq(r"H(q,p)=U(q)+\tfrac12 p^\top p"),
        e("schonhage-strassen", "Schönhage–Strassen", "number theory", "multiplication", Bits, Shape::Params, "n log n log log n", "n", schonhage).about("Multiplies huge numbers by treating their digits as a signal and convolving with a fast transform. | Split into N pieces, number-theoretic transform over Z/(2^K+1) where multiplying by a root of unity is a shift, pointwise multiply, inverse, carry. | One recursion level here (pointwise products are schoolbook), so it shows the method rather than the asymptotics. Checked against schoolbook.").refs("Schönhage & Strassen, Computing 7, 1971").related("karatsuba,fft").eq(r"\omega=2^{2K/N}\ \text{in}\ \mathbb{Z}/(2^K+1)"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ssa_matches_schoolbook() {
        let mut g = Rng(3);
        for len in [1usize, 5, 20, 80, 300] {
            let a: String = (0..len).map(|_| char::from(b'1' + g.below(9) as u8)).collect();
            let b: String = (0..len + 3).map(|_| char::from(b'1' + g.below(9) as u8)).collect();
            let (x, y) = (big_from_dec(&a), big_from_dec(&b));
            assert_eq!(big_to_dec(&ssa_mul(&x, &y, &mut Tracer::quiet())), big_to_dec(&big_mul(&x, &y, &mut Tracer::quiet())), "{len}");
        }
    }
}
