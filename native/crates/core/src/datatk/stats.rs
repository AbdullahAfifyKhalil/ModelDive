//! Statistics with the same definitions as pandas / NumPy / SciPy / scikit-learn, so the numbers
//! the toolkit shows can be checked against them (tests in `datatk/tests.rs`).

use std::collections::HashMap;

/// Finite values only.
pub fn finite(v: &[f64]) -> Vec<f64> {
    v.iter().copied().filter(|x| x.is_finite()).collect()
}

pub fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = finite(v);
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    // Pairwise-free compensated sum (Kahan–Neumaier), close to NumPy's pairwise sum.
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for &x in v {
        let t = s + x;
        if s.abs() >= x.abs() { c += (s - t) + x } else { c += (x - t) + s }
        s = t;
    }
    (s + c) / v.len() as f64
}

/// Variance with `ddof` (pandas default 1, NumPy / scikit-learn 0).
pub fn var(v: &[f64], ddof: usize) -> f64 {
    let n = v.len();
    if n <= ddof {
        return f64::NAN;
    }
    let m = mean(v);
    v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - ddof) as f64
}

pub fn std(v: &[f64], ddof: usize) -> f64 {
    var(v, ddof).sqrt()
}

/// pandas `Series.skew()`: adjusted Fisher–Pearson coefficient G1.
pub fn skew(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    if n < 3.0 {
        return f64::NAN;
    }
    let m = mean(v);
    let m2 = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n;
    let m3 = v.iter().map(|x| (x - m).powi(3)).sum::<f64>() / n;
    if m2 == 0.0 {
        return 0.0;
    }
    (n * (n - 1.0)).sqrt() / (n - 2.0) * m3 / m2.powf(1.5)
}

/// pandas `Series.kurt()`: bias-corrected excess kurtosis G2.
pub fn kurt(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    if n < 4.0 {
        return f64::NAN;
    }
    let m = mean(v);
    let m2 = v.iter().map(|x| (x - m).powi(2)).sum::<f64>();
    let m4 = v.iter().map(|x| (x - m).powi(4)).sum::<f64>();
    if m2 == 0.0 {
        return 0.0;
    }
    let a = n * (n + 1.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0)) * m4 / (m2 * m2);
    a - 3.0 * (n - 1.0).powi(2) / ((n - 2.0) * (n - 3.0))
}

/// Linear-interpolation quantile of sorted values (NumPy / pandas default).
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = (n - 1) as f64 * q.clamp(0.0, 1.0);
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

pub fn median(v: &[f64]) -> f64 {
    quantile(&sorted(v), 0.5)
}

/// Average ranks (1-based; ties get their mean rank), as `scipy.stats.rankdata`.
pub fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

/// Pairs where both are finite.
fn pairs(a: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>) {
    a.iter().zip(b).filter(|(x, y)| x.is_finite() && y.is_finite()).map(|(x, y)| (*x, *y)).unzip()
}

pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let (x, y) = pairs(a, b);
    if x.len() < 2 {
        return f64::NAN;
    }
    let (mx, my) = (mean(&x), mean(&y));
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (p, q) in x.iter().zip(&y) {
        sxy += (p - mx) * (q - my);
        sxx += (p - mx).powi(2);
        syy += (q - my).powi(2);
    }
    if sxx == 0.0 || syy == 0.0 {
        return f64::NAN;
    }
    (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0)
}

pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let (x, y) = pairs(a, b);
    pearson(&ranks(&x), &ranks(&y))
}

/// Kendall's tau-b (pandas `corr(method="kendall")` / `scipy.stats.kendalltau`), O(n²) on at
/// most `cap` pairs of rows (the first `cap` complete rows).
pub fn kendall(a: &[f64], b: &[f64], cap: usize) -> f64 {
    let (mut x, mut y) = pairs(a, b);
    x.truncate(cap);
    y.truncate(cap);
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let (mut con, mut dis, mut tx, mut ty) = (0i64, 0i64, 0i64, 0i64);
    for i in 0..n {
        for j in i + 1..n {
            let dx = (x[i] - x[j]).partial_cmp(&0.0).map_or(0, |o| o as i64);
            let dy = (y[i] - y[j]).partial_cmp(&0.0).map_or(0, |o| o as i64);
            if dx == 0 && dy == 0 {
                continue;
            } else if dx == 0 {
                tx += 1;
            } else if dy == 0 {
                ty += 1;
            } else if dx == dy {
                con += 1;
            } else {
                dis += 1;
            }
        }
    }
    let d = (((con + dis + tx) as f64) * ((con + dis + ty) as f64)).sqrt();
    if d == 0.0 { f64::NAN } else { (con - dis) as f64 / d }
}

/// Contingency table of two label lists.
fn contingency(a: &[String], b: &[String]) -> (Vec<Vec<f64>>, usize) {
    let mut ia: HashMap<&str, usize> = HashMap::new();
    let mut ib: HashMap<&str, usize> = HashMap::new();
    for s in a {
        let n = ia.len();
        ia.entry(s).or_insert(n);
    }
    for s in b {
        let n = ib.len();
        ib.entry(s).or_insert(n);
    }
    let mut t = vec![vec![0.0; ib.len()]; ia.len()];
    for (x, y) in a.iter().zip(b) {
        t[ia[x.as_str()]][ib[y.as_str()]] += 1.0;
    }
    (t, a.len())
}

/// Pearson's chi² of independence (no continuity correction).
pub fn chi2(a: &[String], b: &[String]) -> f64 {
    let (t, n) = contingency(a, b);
    let n = n as f64;
    let rows: Vec<f64> = t.iter().map(|r| r.iter().sum()).collect();
    let cols: Vec<f64> = (0..t.first().map_or(0, |r| r.len())).map(|j| t.iter().map(|r| r[j]).sum()).collect();
    let mut c = 0.0;
    for (i, r) in t.iter().enumerate() {
        for (j, &o) in r.iter().enumerate() {
            let e = rows[i] * cols[j] / n;
            if e > 0.0 {
                c += (o - e).powi(2) / e;
            }
        }
    }
    c
}

/// Cramér's V = √(χ²/n / (min(r, c) − 1)), as `scipy.stats.contingency.association(method="cramer")`.
pub fn cramers_v(a: &[String], b: &[String]) -> f64 {
    let (t, n) = contingency(a, b);
    let k = t.len().min(t.first().map_or(0, |r| r.len()));
    if k < 2 || n == 0 {
        return f64::NAN;
    }
    (chi2(a, b) / n as f64 / (k - 1) as f64).sqrt()
}

/// Mutual information in nats of two label lists (`sklearn.metrics.mutual_info_score`).
pub fn mutual_info(a: &[String], b: &[String]) -> f64 {
    let (t, n) = contingency(a, b);
    let n = n as f64;
    let rows: Vec<f64> = t.iter().map(|r| r.iter().sum()).collect();
    let cols: Vec<f64> = (0..t.first().map_or(0, |r| r.len())).map(|j| t.iter().map(|r| r[j]).sum()).collect();
    let mut mi = 0.0;
    for (i, r) in t.iter().enumerate() {
        for (j, &o) in r.iter().enumerate() {
            if o > 0.0 {
                mi += o / n * (o * n / (rows[i] * cols[j])).ln();
            }
        }
    }
    mi.max(0.0)
}

/// Inverse of the standard normal CDF (Acklam's rational approximation refined by one Halley
/// step: ~1e-15 relative error).
#[allow(clippy::excessive_precision)]
pub fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    let pl = 0.02425;
    let x = if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - pl {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // One Halley refinement.
    let e = 0.5 * erfc(-x / std::f64::consts::SQRT_2) - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * (x * x / 2.0).exp();
    x - u / (1.0 + x * u / 2.0)
}

/// Complementary error function (W. J. Cody's rational approximations; ~1e-16).
pub fn erfc(x: f64) -> f64 {
    // Numerical Recipes erfc via Chebyshev (relative error < 1.2e-7) is not enough for the
    // refinement above; use the continued-fraction / series pair instead.
    let z = x.abs();
    let r = if z < 2.0 {
        // Series for erf.
        let mut sum = z;
        let mut term = z;
        let z2 = z * z;
        let mut k = 0.0;
        while k < 200.0 {
            k += 1.0;
            term *= -z2 / k;
            let add = term / (2.0 * k + 1.0);
            sum += add;
            if add.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        1.0 - 2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // Lentz continued fraction for erfc.
        let tiny = 1e-300;
        let mut f = z;
        let mut c = z;
        let mut d = 0.0;
        for i in 1..300 {
            let a = i as f64 / 2.0;
            d = z + a * d;
            d = if d.abs() < tiny { tiny } else { d };
            c = z + a / c;
            c = if c.abs() < tiny { tiny } else { c };
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (-z * z).exp() / f / std::f64::consts::PI.sqrt()
    };
    if x < 0.0 { 2.0 - r } else { r }
}

pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

/// NumPy `histogram_bin_edges(bins="auto")`: the smaller width of Sturges and Freedman–Diaconis
/// (FD skipped when the IQR is 0).
pub fn auto_bins(s: &[f64]) -> usize {
    let n = s.len();
    if n < 2 {
        return 1;
    }
    let (lo, hi) = (s[0], s[n - 1]);
    if hi == lo {
        return 1;
    }
    let sturges = (hi - lo) / ((n as f64).log2() + 1.0);
    let iqr = quantile(s, 0.75) - quantile(s, 0.25);
    let fd = 2.0 * iqr / (n as f64).cbrt();
    let w = if fd > 0.0 { fd.min(sturges) } else { sturges };
    (((hi - lo) / w).ceil() as usize).clamp(1, 10_000)
}

/// Equal-width histogram over [lo, hi] (last bin closed, as NumPy).
pub fn histogram(v: &[f64], bins: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut c = vec![0.0; bins.max(1)];
    let w = (hi - lo) / bins.max(1) as f64;
    for &x in v {
        if !x.is_finite() || x < lo || x > hi {
            continue;
        }
        let i = if w > 0.0 { (((x - lo) / w) as usize).min(bins - 1) } else { 0 };
        c[i] += 1.0;
    }
    c
}

/// Gaussian KDE with Scott's bandwidth (`scipy.stats.gaussian_kde` default), at `points`.
pub fn kde(v: &[f64], points: &[f64]) -> Vec<f64> {
    let x = finite(v);
    let n = x.len() as f64;
    if n < 2.0 {
        return vec![0.0; points.len()];
    }
    let h = std(&x, 1) * n.powf(-0.2);
    if h <= 0.0 {
        return vec![0.0; points.len()];
    }
    let norm = 1.0 / (n * h * (2.0 * std::f64::consts::PI).sqrt());
    points.iter().map(|&p| x.iter().map(|&xi| (-0.5 * ((p - xi) / h).powi(2)).exp()).sum::<f64>() * norm).collect()
}

/// Order statistic medians for a normal probability plot (`scipy.stats.probplot`, Filliben).
pub fn probplot_quantiles(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let nf = n as f64;
    let mut m: Vec<f64> = (1..=n).map(|i| (i as f64 - 0.3175) / (nf + 0.365)).collect();
    m[n - 1] = 0.5f64.powf(1.0 / nf);
    m[0] = 1.0 - m[n - 1];
    m.iter().map(|&p| norm_ppf(p)).collect()
}

/// Least-squares line y = a + b x.
pub fn linfit(x: &[f64], y: &[f64]) -> (f64, f64) {
    let (mx, my) = (mean(x), mean(y));
    let sxx: f64 = x.iter().map(|v| (v - mx).powi(2)).sum();
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let b = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    (my - b * mx, b)
}
