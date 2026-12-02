//! Checks between splits and on rows: drift (PSI, two-sample Kolmogorov–Smirnov, χ²
//! contingency as SciPy), duplicate / group / target leakage, anomaly scores (isolation forest
//! as scikit-learn's algorithm, local outlier factor exactly as `LocalOutlierFactor`), the
//! iterative imputer (`IterativeImputer` with `BayesianRidge`, scikit-learn's defaults), schema
//! validation and unit parsing.

use std::collections::{HashMap, HashSet};

use super::frame::{Data, Frame};
use super::stats as st;
use crate::datasets::Rng;
use crate::{bail, obj, Json, Result};

// ---------------------------------------------------------------- special functions

pub fn ln_gamma(x: f64) -> f64 {
    // Lanczos (g = 7, n = 9).
    const C: [f64; 9] = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Regularised upper incomplete gamma Q(a, x).
pub fn gammaincc(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let lg = ln_gamma(a);
    if x < a + 1.0 {
        let (mut sum, mut del, mut ap) = (1.0 / a, 1.0 / a, a);
        for _ in 0..10_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        1.0 - sum * (-x + a * x.ln() - lg).exp()
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (-x + a * x.ln() - lg).exp() * h
    }
}

pub fn chi2_sf(x: f64, dof: f64) -> f64 {
    gammaincc(dof / 2.0, x / 2.0)
}

/// Kolmogorov's limiting distribution, P(K > x) (`scipy.stats.kstwobign.sf`).
pub fn kolmogorov_sf(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x < 1.18 {
        // P(K ≤ x) = √(2π)/x Σ exp(−(2k−1)²π²/(8x²))
        let s: f64 = (1..50).map(|k| (-((2 * k - 1) as f64).powi(2) * std::f64::consts::PI.powi(2) / (8.0 * x * x)).exp()).sum();
        1.0 - (2.0 * std::f64::consts::PI).sqrt() / x * s
    } else {
        let s: f64 = (1..100).map(|k| (if k % 2 == 1 { 1.0 } else { -1.0 }) * (-2.0 * (k * k) as f64 * x * x).exp()).sum();
        (2.0 * s).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------- drift

/// Two-sample KS statistic D (as `scipy.stats.ks_2samp`) and its asymptotic p-value.
pub fn ks_2samp(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (a, b) = (st::sorted(a), st::sorted(b));
    if a.is_empty() || b.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let (n, m) = (a.len() as f64, b.len() as f64);
    let (mut i, mut j, mut d) = (0usize, 0usize, 0f64);
    while i < a.len() && j < b.len() {
        let x = a[i].min(b[j]);
        while i < a.len() && a[i] <= x {
            i += 1;
        }
        while j < b.len() && b[j] <= x {
            j += 1;
        }
        d = d.max((i as f64 / n - j as f64 / m).abs());
    }
    let en = n * m / (n + m);
    (d, kolmogorov_sf(en.sqrt() * d))
}

const PSI_EPS: f64 = 1e-4;

fn psi_of(e: &[f64], a: &[f64]) -> f64 {
    e.iter().zip(a).map(|(&e, &a)| {
        let (e, a) = (e.max(PSI_EPS), a.max(PSI_EPS));
        (a - e) * (a / e).ln()
    }).sum()
}

/// Population stability index of numbers, `bins` quantile bins of the reference (edges at the
/// reference's linear quantiles, outer bins open).
pub fn psi_numeric(reference: &[f64], actual: &[f64], bins: usize) -> f64 {
    let r = st::sorted(reference);
    let a = st::finite(actual);
    if r.is_empty() || a.is_empty() {
        return f64::NAN;
    }
    let mut edges: Vec<f64> = (1..bins).map(|i| st::quantile(&r, i as f64 / bins as f64)).collect();
    edges.dedup();
    let share = |v: &[f64]| -> Vec<f64> {
        let mut c = vec![0f64; edges.len() + 1];
        for &x in v {
            c[edges.partition_point(|&e| e < x)] += 1.0;
        }
        c.iter().map(|k| k / v.len() as f64).collect()
    };
    psi_of(&share(&r), &share(&a))
}

pub fn psi_categorical(reference: &[String], actual: &[String]) -> f64 {
    let mut keys: Vec<&String> = reference.iter().chain(actual).collect::<HashSet<_>>().into_iter().collect();
    keys.sort();
    let share = |v: &[String]| -> Vec<f64> {
        let mut m: HashMap<&String, f64> = HashMap::new();
        for x in v {
            *m.entry(x).or_insert(0.0) += 1.0;
        }
        keys.iter().map(|k| m.get(*k).copied().unwrap_or(0.0) / v.len().max(1) as f64).collect()
    };
    psi_of(&share(reference), &share(actual))
}

/// `scipy.stats.chi2_contingency` (Yates' correction when dof = 1): (χ², p, dof).
pub fn chi2_contingency(table: &[Vec<f64>]) -> (f64, f64, usize) {
    let rows: Vec<f64> = table.iter().map(|r| r.iter().sum()).collect();
    let ncol = table.first().map_or(0, Vec::len);
    let cols: Vec<f64> = (0..ncol).map(|j| table.iter().map(|r| r[j]).sum()).collect();
    let total: f64 = rows.iter().sum();
    let dof = (rows.iter().filter(|&&r| r > 0.0).count().saturating_sub(1)) * (cols.iter().filter(|&&c| c > 0.0).count().saturating_sub(1));
    if dof == 0 || total == 0.0 {
        return (0.0, 1.0, dof);
    }
    let mut chi = 0.0;
    for (i, r) in table.iter().enumerate() {
        for (j, &o) in r.iter().enumerate() {
            let e = rows[i] * cols[j] / total;
            if e > 0.0 {
                let mut d = o - e;
                if dof == 1 {
                    d = d.signum() * (d.abs() - 0.5f64.min(d.abs()));
                }
                chi += d * d / e;
            }
        }
    }
    (chi, chi2_sf(chi, dof as f64), dof)
}

fn split_rows(f: &Frame, split: &str) -> Result<Vec<(String, Vec<usize>)>> {
    let d = &f.col(split)?.data;
    let mut m: HashMap<String, Vec<usize>> = HashMap::new();
    for i in 0..f.rows() {
        if !d.is_null(i) {
            m.entry(d.cell(i).text()).or_default().push(i);
        }
    }
    let order = ["train", "validation", "val", "valid", "test"];
    let mut v: Vec<(String, Vec<usize>)> = m.into_iter().collect();
    v.sort_by_key(|(k, rows)| (order.iter().position(|o| o == k).unwrap_or(9), std::cmp::Reverse(rows.len()), k.clone()));
    Ok(v)
}

/// Drift of every column between the first split (reference, normally `train`) and the others.
pub fn drift(f: &Frame, split: &str, columns: &[String]) -> Result<Json> {
    let parts = split_rows(f, split)?;
    if parts.len() < 2 {
        bail!("Column {split} has fewer than two splits");
    }
    let (ref_name, ref_rows) = &parts[0];
    let cs: Vec<String> = if columns.is_empty() { f.names().into_iter().filter(|c| c != split).collect() } else { columns.to_vec() };
    let mut out = Vec::new();
    for c in &cs {
        let col = f.col(c)?;
        for (name, rows) in &parts[1..] {
            let mut o = obj! {"column" => c.clone(), "reference" => ref_name.clone(), "split" => name.clone()};
            match &col.data {
                Data::Num(v) | Data::Time(v) => {
                    let a: Vec<f64> = ref_rows.iter().map(|&i| v[i]).filter(|x| x.is_finite()).collect();
                    let b: Vec<f64> = rows.iter().map(|&i| v[i]).filter(|x| x.is_finite()).collect();
                    let (d, p) = ks_2samp(&a, &b);
                    let psi = psi_numeric(&a, &b, 10);
                    o.insert("kind", "numeric");
                    o.insert("psi", psi);
                    o.insert("ks", d);
                    o.insert("p", p);
                    o.insert("drift", psi > 0.2 || p < 0.01);
                }
                d => {
                    let a: Vec<String> = ref_rows.iter().filter(|&&i| !d.is_null(i)).map(|&i| d.cell(i).text()).collect();
                    let b: Vec<String> = rows.iter().filter(|&&i| !d.is_null(i)).map(|&i| d.cell(i).text()).collect();
                    let psi = psi_categorical(&a, &b);
                    let mut keys: Vec<&String> = a.iter().chain(&b).collect::<HashSet<_>>().into_iter().collect();
                    keys.sort();
                    let count = |v: &[String]| -> Vec<f64> {
                        let mut m: HashMap<&String, f64> = HashMap::new();
                        for x in v {
                            *m.entry(x).or_insert(0.0) += 1.0;
                        }
                        keys.iter().map(|k| m.get(*k).copied().unwrap_or(0.0)).collect()
                    };
                    let (chi, p, dof) = if keys.len() <= 500 { chi2_contingency(&[count(&a), count(&b)]) } else { (f64::NAN, f64::NAN, 0) };
                    o.insert("kind", "categorical");
                    o.insert("psi", psi);
                    o.insert("chi2", chi);
                    o.insert("dof", dof);
                    o.insert("p", p);
                    o.insert("drift", psi > 0.2 || p < 0.01);
                }
            }
            out.push(o);
        }
    }
    Ok(Json::Array(out))
}

/// Leakage between splits: identical rows (all columns but the split, or `keys`), groups seen in
/// more than one split, and features that predict the target almost perfectly.
pub fn leakage(f: &Frame, split: &str, keys: &[String], group: &str, target: &str) -> Result<Json> {
    let parts = split_rows(f, split)?;
    let kcols: Vec<usize> = if keys.is_empty() { (0..f.cols.len()).filter(|&i| f.cols[i].name != split).collect() } else { keys.iter().map(|k| f.index(k).ok_or_else(|| crate::Error::new(format!("No column {k}")))).collect::<Result<_>>()? };
    let mut seen: HashMap<u64, (usize, usize)> = HashMap::new();
    let mut pairs: Vec<Json> = Vec::new();
    let mut dup = HashMap::<String, usize>::new();
    for (pi, (_, rows)) in parts.iter().enumerate() {
        for &r in rows {
            let h = f.row_hash(r, &kcols);
            match seen.get(&h) {
                Some(&(pj, r0)) if pj != pi => {
                    *dup.entry(format!("{} / {}", parts[pj].0, parts[pi].0)).or_insert(0) += 1;
                    if pairs.len() < 20 {
                        pairs.push(obj! {"row" => r, "same_as" => r0, "splits" => format!("{} / {}", parts[pj].0, parts[pi].0)});
                    }
                }
                Some(_) => {}
                None => {
                    seen.insert(h, (pi, r));
                }
            }
        }
    }
    let mut out = obj! {
        "duplicates" => Json::Array(dup.iter().map(|(k, v)| obj! {"splits" => k.clone(), "rows" => *v}).collect()),
        "duplicate_rows" => dup.values().sum::<usize>(),
        "examples" => Json::Array(pairs),
    };
    if !group.is_empty() {
        let g = &f.col(group)?.data;
        let mut where_: HashMap<String, HashSet<usize>> = HashMap::new();
        for (pi, (_, rows)) in parts.iter().enumerate() {
            for &r in rows {
                where_.entry(g.cell(r).text()).or_default().insert(pi);
            }
        }
        out.insert("groups_in_several_splits", where_.values().filter(|s| s.len() > 1).count());
    }
    if !target.is_empty() {
        let t = f.col(target)?;
        let tl: Vec<String> = (0..f.rows()).map(|i| t.data.cell(i).text()).collect();
        let tnum = matches!(t.data, Data::Num(_));
        let mut sus = Vec::new();
        for c in &f.cols {
            if c.name == target || c.name == split {
                continue;
            }
            let score = match (&c.data, tnum) {
                (Data::Num(v), true) => st::pearson(v, &t.data.to_f64()).abs(),
                (Data::Num(v), false) => {
                    let s = st::sorted(v);
                    if s.is_empty() {
                        continue;
                    }
                    let edges: Vec<f64> = (1..10).map(|i| st::quantile(&s, i as f64 / 10.0)).collect();
                    let b: Vec<String> = v.iter().map(|x| if x.is_finite() { edges.partition_point(|e| e < x).to_string() } else { "na".into() }).collect();
                    st::cramers_v(&b, &tl)
                }
                (d, _) => {
                    let a: Vec<String> = (0..f.rows()).map(|i| d.cell(i).text()).collect();
                    let distinct = a.iter().collect::<HashSet<_>>().len();
                    if distinct > f.rows() / 2 {
                        continue; // identifiers carry no generalisable signal
                    }
                    st::cramers_v(&a, &tl)
                }
            };
            if score.is_finite() && score >= 0.95 {
                sus.push(obj! {"column" => c.name.clone(), "association" => score});
            }
        }
        out.insert("target_leaks", Json::Array(sus));
    }
    Ok(out)
}

// ---------------------------------------------------------------- anomaly scores

/// Numeric feature matrix (row-major), missing values set to the column median.
pub fn matrix(f: &Frame, cols: &[String], standardise: bool) -> Result<(Vec<f64>, usize)> {
    let n = f.rows();
    let p = cols.len();
    let mut x = vec![0f64; n * p];
    for (j, c) in cols.iter().enumerate() {
        let v = f.col(c)?.data.to_f64();
        let fin = st::finite(&v);
        let med = st::median(&fin);
        let (m, s) = (st::mean(&fin), st::std(&fin, 0));
        for i in 0..n {
            let mut a = if v[i].is_finite() { v[i] } else { med };
            if standardise && s > 0.0 {
                a = (a - m) / s;
            }
            x[i * p + j] = a;
        }
    }
    Ok((x, p))
}

fn avg_path(n: f64) -> f64 {
    if n <= 1.0 {
        0.0
    } else if n <= 2.0 {
        1.0
    } else {
        2.0 * ((n - 1.0).ln() + std::f64::consts::EULER_GAMMA) - 2.0 * (n - 1.0) / n
    }
}

enum Node {
    Leaf(usize),
    Split(usize, f64, Box<Node>, Box<Node>),
}

fn grow(x: &[f64], p: usize, rows: &mut [usize], depth: usize, max_depth: usize, rng: &mut Rng) -> Node {
    if rows.len() <= 1 || depth >= max_depth {
        return Node::Leaf(rows.len());
    }
    // A random feature that is not constant here (as scikit-learn's random splitter).
    let mut feats: Vec<usize> = (0..p).collect();
    while !feats.is_empty() {
        let k = rng.below(feats.len());
        let j = feats.swap_remove(k);
        let (lo, hi) = rows.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &r| (a.min(x[r * p + j]), b.max(x[r * p + j])));
        if hi > lo {
            let t = lo + (hi - lo) * ((rng.next() >> 11) as f64 / (1u64 << 53) as f64);
            let t = if t >= hi { lo } else { t };
            let mid = itertools_partition(rows, |&r| x[r * p + j] <= t);
            let (l, r) = rows.split_at_mut(mid);
            return Node::Split(j, t, Box::new(grow(x, p, l, depth + 1, max_depth, rng)), Box::new(grow(x, p, r, depth + 1, max_depth, rng)));
        }
    }
    Node::Leaf(rows.len())
}

fn itertools_partition(v: &mut [usize], pred: impl Fn(&usize) -> bool) -> usize {
    let mut i = 0;
    for j in 0..v.len() {
        if pred(&v[j]) {
            v.swap(i, j);
            i += 1;
        }
    }
    i
}

fn path(node: &Node, x: &[f64], depth: f64) -> f64 {
    match node {
        Node::Leaf(n) => depth + avg_path(*n as f64),
        Node::Split(j, t, l, r) => path(if x[*j] <= *t { l } else { r }, x, depth + 1.0),
    }
}

/// Isolation forest anomaly scores 2^(−E[h(x)]/c(ψ)) (> 0.5 is anomalous; scikit-learn's
/// `-score_samples`), 100 trees of ψ = min(256, n) rows.
pub fn isolation_forest(x: &[f64], p: usize, trees: usize, seed: u64) -> Vec<f64> {
    let n = x.len().checked_div(p).unwrap_or(0);
    if n == 0 {
        return Vec::new();
    }
    let psi = n.min(256);
    let max_depth = (psi as f64).log2().ceil().max(1.0) as usize;
    let mut rng = Rng::new(seed);
    let forest: Vec<Node> = (0..trees)
        .map(|_| {
            // ψ rows without replacement (partial Fisher–Yates).
            let mut idx: Vec<usize> = (0..n).collect();
            for i in 0..psi {
                let j = i + rng.below(n - i);
                idx.swap(i, j);
            }
            let mut rows = idx[..psi].to_vec();
            grow(x, p, &mut rows, 0, max_depth, &mut rng)
        })
        .collect();
    let c = avg_path(psi as f64);
    (0..n).map(|i| {
        let h: f64 = forest.iter().map(|t| path(t, &x[i * p..(i + 1) * p], 0.0)).sum::<f64>() / trees as f64;
        2f64.powf(-h / c)
    }).collect()
}

/// k nearest neighbours of every row (Euclidean, excluding itself): distances and indices,
/// nearest first (ties by index, as a brute-force search).
pub fn knn(x: &[f64], p: usize, k: usize) -> Vec<Vec<(f64, usize)>> {
    let n = x.len() / p.max(1);
    (0..n)
        .map(|i| {
            let mut d: Vec<(f64, usize)> = (0..n).filter(|&j| j != i).map(|j| ((0..p).map(|t| (x[i * p + t] - x[j * p + t]).powi(2)).sum::<f64>().sqrt(), j)).collect();
            let k = k.min(d.len());
            if k < d.len() {
                d.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                d.truncate(k);
            }
            d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            d
        })
        .collect()
}

/// Local outlier factor of every row (scikit-learn `-negative_outlier_factor_`, k = 20).
pub fn lof(x: &[f64], p: usize, k: usize) -> Vec<f64> {
    let n = x.len() / p.max(1);
    if n < 2 {
        return vec![1.0; n];
    }
    let k = k.min(n - 1);
    let nb = knn(x, p, k);
    let kdist: Vec<f64> = nb.iter().map(|v| v[k - 1].0).collect();
    let lrd: Vec<f64> = nb.iter().map(|v| 1.0 / (v.iter().map(|&(d, j)| d.max(kdist[j])).sum::<f64>() / k as f64 + 1e-10)).collect();
    nb.iter().enumerate().map(|(i, v)| v.iter().map(|&(_, j)| lrd[j] / lrd[i]).sum::<f64>() / k as f64).collect()
}

// ---------------------------------------------------------------- iterative imputer

/// Eigen-decomposition of a symmetric matrix (cyclic Jacobi): eigenvalues, eigenvectors (columns).
pub fn sym_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off < 1e-30 {
            break;
        }
        for pp in 0..n {
            for q in pp + 1..n {
                let apq = a[pp * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[pp * n + pp]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + pp], a[k * n + q]);
                    a[k * n + pp] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[pp * n + k], a[q * n + k]);
                    a[pp * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + pp], v[k * n + q]);
                    v[k * n + pp] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

/// scikit-learn `BayesianRidge()` fitted on rows `x` (n × p) and `y`: (coef, intercept).
pub fn bayesian_ridge(x: &[f64], p: usize, y: &[f64]) -> (Vec<f64>, f64) {
    let n = y.len();
    let xm: Vec<f64> = (0..p).map(|j| (0..n).map(|i| x[i * p + j]).sum::<f64>() / n as f64).collect();
    let ym = y.iter().sum::<f64>() / n as f64;
    let xc: Vec<f64> = (0..n * p).map(|k| x[k] - xm[k % p]).collect();
    let yc: Vec<f64> = y.iter().map(|v| v - ym).collect();
    let mut xtx = vec![0f64; p * p];
    let mut xty = vec![0f64; p];
    for i in 0..n {
        for a in 0..p {
            xty[a] += xc[i * p + a] * yc[i];
            for b in 0..p {
                xtx[a * p + b] += xc[i * p + a] * xc[i * p + b];
            }
        }
    }
    let (eig, q) = sym_eigen(&xtx, p);
    let eig: Vec<f64> = eig.iter().map(|e| e.max(0.0)).collect();
    let qty: Vec<f64> = (0..p).map(|k| (0..p).map(|a| q[a * p + k] * xty[a]).sum()).collect();
    let coef_of = |ratio: f64| -> Vec<f64> { (0..p).map(|a| (0..p).map(|k| q[a * p + k] * qty[k] / (eig[k] + ratio)).sum()).collect() };
    let rmse_of = |c: &[f64]| -> f64 { (0..n).map(|i| (yc[i] - (0..p).map(|a| xc[i * p + a] * c[a]).sum::<f64>()).powi(2)).sum() };
    let eps = f64::EPSILON;
    let mut alpha = 1.0 / (st::var(&yc, 0) + eps);
    let mut lambda = 1.0;
    let (a1, a2, l1, l2) = (1e-6, 1e-6, 1e-6, 1e-6);
    let mut old: Option<Vec<f64>> = None;
    for _ in 0..300 {
        let c = coef_of(lambda / alpha);
        let rmse = rmse_of(&c);
        let gamma: f64 = eig.iter().map(|&e| alpha * e / (lambda + alpha * e)).sum();
        lambda = (gamma + 2.0 * l1) / (c.iter().map(|v| v * v).sum::<f64>() + 2.0 * l2);
        alpha = (n as f64 - gamma + 2.0 * a1) / (rmse + 2.0 * a2);
        let done = old.as_ref().is_some_and(|o| o.iter().zip(&c).map(|(a, b)| (a - b).abs()).sum::<f64>() < 1e-3);
        old = Some(c);
        if done {
            break;
        }
    }
    let c = coef_of(lambda / alpha);
    let intercept = ym - xm.iter().zip(&c).map(|(a, b)| a * b).sum::<f64>();
    (c, intercept)
}

/// scikit-learn `IterativeImputer()` (BayesianRidge, mean start, ascending order, 10 rounds,
/// tol 1e-3) on the numeric columns `cols`; returns the number of cells filled.
pub fn iterative_impute(f: &mut Frame, cols: &[String], max_iter: usize) -> Result<usize> {
    let n = f.rows();
    let mut keep: Vec<String> = Vec::new();
    let mut x: Vec<Vec<f64>> = Vec::new();
    for c in cols {
        let v = f.col(c)?.data.as_num().ok_or_else(|| crate::Error::new(format!("{c} is not numeric")))?.to_vec();
        if v.iter().any(|x| x.is_finite()) {
            keep.push(c.clone());
            x.push(v);
        }
    }
    let p = keep.len();
    let mask: Vec<Vec<bool>> = x.iter().map(|v| v.iter().map(|a| !a.is_finite()).collect()).collect();
    let filled: usize = mask.iter().flatten().filter(|m| **m).count();
    if p < 2 || filled == 0 {
        return Ok(0);
    }
    let tol = 1e-3 * x.iter().flatten().filter(|a| a.is_finite()).fold(0f64, |a, &b| a.max(b.abs()));
    for (j, v) in x.iter_mut().enumerate() {
        let m = st::mean(&st::finite(v));
        for (i, a) in v.iter_mut().enumerate() {
            if mask[j][i] {
                *a = m;
            }
        }
    }
    let frac: Vec<usize> = mask.iter().map(|m| m.iter().filter(|b| **b).count()).collect();
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by_key(|&j| frac[j]); // stable, as mergesort
    let mut prev = x.clone();
    for _ in 0..max_iter.max(1) {
        for &j in &order {
            if frac[j] == 0 {
                continue;
            }
            let others: Vec<usize> = (0..p).filter(|&k| k != j).collect();
            let train: Vec<usize> = (0..n).filter(|&i| !mask[j][i]).collect();
            let xt: Vec<f64> = train.iter().flat_map(|&i| others.iter().map(move |&k| (i, k))).map(|(i, k)| x[k][i]).collect();
            let yt: Vec<f64> = train.iter().map(|&i| x[j][i]).collect();
            let (coef, b) = bayesian_ridge(&xt, others.len(), &yt);
            for i in 0..n {
                if mask[j][i] {
                    x[j][i] = b + others.iter().zip(&coef).map(|(&k, c)| x[k][i] * c).sum::<f64>();
                }
            }
        }
        // Matrix infinity norm (largest row sum) of the change.
        let change = (0..n).map(|i| (0..p).map(|j| (x[j][i] - prev[j][i]).abs()).sum::<f64>()).fold(0f64, f64::max);
        if change < tol {
            break;
        }
        prev = x.clone();
    }
    for (c, v) in keep.iter().zip(x) {
        f.col_mut(c)?.data = Data::Num(v);
    }
    Ok(filled)
}

// ---------------------------------------------------------------- schema

/// A schema inferred from the data: per column type, nullability, range / allowed values.
pub fn infer_schema(f: &Frame) -> Json {
    let mut o = Json::object();
    for c in &f.cols {
        let nulls = (0..c.data.len()).filter(|&i| c.data.is_null(i)).count();
        let mut s = obj! {"type" => match &c.data { Data::Num(v) => if v.iter().all(|x| !x.is_finite() || x.fract() == 0.0) { "integer" } else { "number" }, Data::Str(_) => "text", Data::Bool(_) => "boolean", Data::Time(_) => "datetime" }, "nullable" => nulls > 0};
        match &c.data {
            Data::Num(v) | Data::Time(v) => {
                let s2 = st::sorted(v);
                if let (Some(a), Some(b)) = (s2.first(), s2.last()) {
                    s.insert("min", *a);
                    s.insert("max", *b);
                }
            }
            Data::Str(v) => {
                let set: HashSet<&str> = v.iter().flatten().map(String::as_str).collect();
                if set.len() <= 20 && set.len() * 4 < v.len().max(1) {
                    let mut a: Vec<&str> = set.into_iter().collect();
                    a.sort();
                    s.insert("allowed", Json::Array(a.into_iter().map(Json::from).collect()));
                }
                s.insert("max_length", v.iter().flatten().map(|t| t.chars().count()).max().unwrap_or(0));
            }
            _ => {}
        }
        o.insert(c.name.clone(), s);
    }
    o
}

/// `*` / `?` wildcard match (whole value).
pub fn glob(p: &str, t: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (p.chars().collect(), t.chars().collect());
    let (mut i, mut j, mut star, mut mark) = (0usize, 0usize, None, 0usize);
    while j < t.len() {
        if i < p.len() && (p[i] == '?' || p[i] == t[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star = Some(i);
            mark = j;
            i += 1;
        } else if let Some(s) = star {
            i = s + 1;
            mark += 1;
            j = mark;
        } else {
            return false;
        }
    }
    while i < p.len() && p[i] == '*' {
        i += 1;
    }
    i == p.len()
}

/// Check rows against a schema `{column: {type, nullable, min, max, allowed, unique,
/// min_length, max_length, pattern}}`: a per-row "valid" mask and the violations found.
pub fn validate(f: &Frame, schema: &Json) -> Result<(Vec<bool>, Json)> {
    let n = f.rows();
    let mut ok = vec![true; n];
    let mut found = Vec::new();
    let Some(map) = schema.as_object() else { bail!("The schema must be an object of columns") };
    for (c, rule) in map {
        let mut bad: HashMap<&'static str, Vec<usize>> = HashMap::new();
        let Ok(col) = f.col(c) else {
            found.push(obj! {"column" => c.clone(), "rule" => "missing_column", "rows" => n});
            continue;
        };
        let d = &col.data;
        let want = rule.get("type").and_then(Json::as_str).unwrap_or("");
        let type_ok = match want {
            "number" => matches!(d, Data::Num(_)),
            "integer" => matches!(d, Data::Num(v) if v.iter().all(|x| !x.is_finite() || x.fract() == 0.0)),
            "text" | "string" => true,
            "boolean" => matches!(d, Data::Bool(_)),
            "datetime" => matches!(d, Data::Time(_)),
            _ => true,
        };
        if !type_ok {
            found.push(obj! {"column" => c.clone(), "rule" => "type", "expected" => want, "found" => d.kind()});
        }
        let nullable = rule.get("nullable").and_then(Json::as_bool).unwrap_or(true);
        let lo = rule.get("min").and_then(Json::as_f64);
        let hi = rule.get("max").and_then(Json::as_f64);
        let allowed: Option<HashSet<String>> = rule.get("allowed").and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())).collect());
        let minl = rule.get("min_length").and_then(Json::as_f64);
        let maxl = rule.get("max_length").and_then(Json::as_f64);
        let pattern = rule.get("pattern").and_then(Json::as_str);
        let mut seen = HashSet::new();
        let unique = rule.get("unique").and_then(Json::as_bool).unwrap_or(false);
        for i in 0..n {
            if d.is_null(i) {
                if !nullable {
                    bad.entry("nullable").or_default().push(i);
                }
                continue;
            }
            let cell = d.cell(i);
            if let Some(x) = cell.num() {
                if lo.is_some_and(|l| x < l) {
                    bad.entry("min").or_default().push(i);
                }
                if hi.is_some_and(|h| x > h) {
                    bad.entry("max").or_default().push(i);
                }
            }
            let t = cell.text();
            if allowed.as_ref().is_some_and(|a| !a.contains(&t)) {
                bad.entry("allowed").or_default().push(i);
            }
            let len = t.chars().count() as f64;
            if minl.is_some_and(|l| len < l) {
                bad.entry("min_length").or_default().push(i);
            }
            if maxl.is_some_and(|l| len > l) {
                bad.entry("max_length").or_default().push(i);
            }
            if pattern.is_some_and(|p| !glob(p, &t)) {
                bad.entry("pattern").or_default().push(i);
            }
            if unique && !seen.insert(t) {
                bad.entry("unique").or_default().push(i);
            }
        }
        let mut rules: Vec<_> = bad.into_iter().collect();
        rules.sort_by_key(|r| r.0);
        for (r, rows) in rules {
            for &i in &rows {
                ok[i] = false;
            }
            found.push(obj! {"column" => c.clone(), "rule" => r, "rows" => rows.len(), "first" => Json::Array(rows.iter().take(10).map(|&i| Json::from(i)).collect())});
        }
    }
    Ok((ok, Json::Array(found)))
}

// ---------------------------------------------------------------- units

/// (unit, family, factor to the family's base unit, offset) — value_base = v·factor + offset.
const UNITS: &[(&str, &str, f64, f64)] = &[
    ("mm", "length", 0.001, 0.0), ("cm", "length", 0.01, 0.0), ("m", "length", 1.0, 0.0), ("km", "length", 1000.0, 0.0),
    ("in", "length", 0.0254, 0.0), ("\"", "length", 0.0254, 0.0), ("ft", "length", 0.3048, 0.0), ("'", "length", 0.3048, 0.0), ("yd", "length", 0.9144, 0.0), ("mi", "length", 1609.344, 0.0),
    ("mg", "mass", 1e-6, 0.0), ("g", "mass", 0.001, 0.0), ("kg", "mass", 1.0, 0.0), ("t", "mass", 1000.0, 0.0), ("lb", "mass", 0.453_592_37, 0.0), ("lbs", "mass", 0.453_592_37, 0.0), ("oz", "mass", 0.028_349_523_125, 0.0),
    ("ms", "time", 0.001, 0.0), ("s", "time", 1.0, 0.0), ("sec", "time", 1.0, 0.0), ("min", "time", 60.0, 0.0), ("h", "time", 3600.0, 0.0), ("hr", "time", 3600.0, 0.0), ("d", "time", 86400.0, 0.0), ("day", "time", 86400.0, 0.0), ("days", "time", 86400.0, 0.0),
    ("ml", "volume", 0.001, 0.0), ("l", "volume", 1.0, 0.0), ("gal", "volume", 3.785_411_784, 0.0),
    ("b", "data", 1.0, 0.0), ("kb", "data", 1e3, 0.0), ("mb", "data", 1e6, 0.0), ("gb", "data", 1e9, 0.0), ("tb", "data", 1e12, 0.0),
    ("kib", "data", 1024.0, 0.0), ("mib", "data", 1_048_576.0, 0.0), ("gib", "data", 1_073_741_824.0, 0.0), ("tib", "data", 1_099_511_627_776.0, 0.0),
    ("c", "temperature", 1.0, 0.0), ("°c", "temperature", 1.0, 0.0), ("f", "temperature", 5.0 / 9.0, -32.0 * 5.0 / 9.0), ("°f", "temperature", 5.0 / 9.0, -32.0 * 5.0 / 9.0), ("k", "temperature", 1.0, -273.15),
    ("m/s", "speed", 1.0, 0.0), ("km/h", "speed", 1.0 / 3.6, 0.0), ("kph", "speed", 1.0 / 3.6, 0.0), ("mph", "speed", 0.447_04, 0.0), ("kn", "speed", 0.514_444, 0.0),
];

pub fn unit(u: &str) -> Option<(&'static str, f64, f64)> {
    let u = u.trim().to_lowercase();
    UNITS.iter().find(|x| x.0 == u).map(|x| (x.1, x.2, x.3))
}

/// "5.2 kg", "3km", "1,200 MB", "-4 °F", "5'11\"" → (value, unit) pairs.
pub fn parse_quantity(t: &str) -> Option<Vec<(f64, String)>> {
    let mut out = Vec::new();
    let s: Vec<char> = t.trim().chars().collect();
    let mut i = 0;
    while i < s.len() {
        while i < s.len() && s[i].is_whitespace() {
            i += 1;
        }
        if i >= s.len() {
            break;
        }
        let st0 = i;
        if s[i] == '-' || s[i] == '+' {
            i += 1;
        }
        while i < s.len() && (s[i].is_ascii_digit() || s[i] == '.' || s[i] == ',' || s[i] == '_') {
            i += 1;
        }
        let num: String = s[st0..i].iter().filter(|c| **c != ',' && **c != '_').collect();
        let v: f64 = num.parse().ok()?;
        while i < s.len() && s[i] == ' ' {
            i += 1;
        }
        let u0 = i;
        while i < s.len() && !s[i].is_ascii_digit() && s[i] != ' ' && s[i] != '-' && s[i] != '+' {
            i += 1;
            if s[i - 1] == '\'' || s[i - 1] == '"' {
                break;
            }
        }
        out.push((v, s[u0..i].iter().collect()));
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Convert a text quantity to `to` (or the family's base unit); `default` is the unit of bare
/// numbers. Compound values ("5 ft 11 in") are summed.
pub fn convert(t: &str, to: &str, default: &str) -> Option<f64> {
    let parts = parse_quantity(t)?;
    let target = if to.is_empty() { None } else { Some(unit(to)?) };
    let mut fam: Option<&str> = target.map(|t| t.0);
    let mut base = 0.0;
    for (v, u) in parts {
        let (f, k, off) = unit(if u.is_empty() { default } else { &u })?;
        if fam.is_some_and(|x| x != f) {
            return None;
        }
        fam = Some(f);
        base += v * k + off;
    }
    Some(match target {
        Some((_, k, off)) => (base - off) / k,
        None => base,
    })
}
