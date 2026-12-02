//! Profiling: per-column types, missing values, distinct values, distributions, top values;
//! correlations (Pearson / Spearman / Kendall between numbers, Cramér's V and mutual information
//! between categories); duplicate rows; class balance. `Streaming` does the same over chunks of a
//! file larger than memory (exact counts, moments and extremes; quantiles and distinct counts
//! from a sample / capped set, flagged as approximate).

use std::collections::{HashMap, HashSet};

use super::frame::{Cell, Data, Frame};
use super::stats as st;
use crate::{obj, Json};

/// Columns with at most this many distinct values count as categories for V / MI.
pub const CATEGORY_MAX: usize = 50;

pub fn column(f: &Frame, i: usize) -> Json {
    let c = &f.cols[i];
    let n = c.data.len();
    let missing = (0..n).filter(|&r| c.data.is_null(r)).count();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for r in 0..n {
        let cell = c.data.cell(r);
        if !cell.is_null() {
            *counts.entry(cell.text()).or_insert(0) += 1;
        }
    }
    let mut top: Vec<(String, usize)> = counts.iter().map(|(k, v)| (k.clone(), *v)).collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut o = obj! {
        "name" => c.name.clone(),
        "type" => c.data.kind(),
        "count" => n - missing,
        "missing" => missing,
        "missing_percent" => if n > 0 { 100.0 * missing as f64 / n as f64 } else { 0.0 },
        "unique" => counts.len(),
        "top" => Json::Array(top.iter().take(10).map(|(k, v)| obj! {"value" => k.clone(), "count" => *v}).collect()),
    };
    match &c.data {
        Data::Num(v) | Data::Time(v) => {
            let fin = st::finite(v);
            o.insert("numeric", numeric(&fin));
        }
        Data::Str(v) => {
            let lens: Vec<f64> = v.iter().flatten().map(|s| s.chars().count() as f64).collect();
            let words: Vec<f64> = v.iter().flatten().map(|s| s.split_whitespace().count() as f64).collect();
            let looks_numeric = v.iter().flatten().filter(|s| super::frame::parse_number(s.trim()).is_some()).count();
            let looks_time = v.iter().flatten().take(500).filter(|s| super::frame::parse_time(s, false).is_some()).count();
            o.insert("text", obj! {
                "length" => numeric(&lens),
                "words" => numeric(&words),
                "numeric_like" => looks_numeric,
                "datetime_like_of_500" => looks_time,
            });
        }
        Data::Bool(v) => {
            let t = v.iter().filter(|b| **b == Some(true)).count();
            o.insert("true", t);
        }
    }
    o
}

pub fn numeric(fin: &[f64]) -> Json {
    if fin.is_empty() {
        return Json::Null;
    }
    let s = st::sorted(fin);
    let lo = s[0];
    let hi = s[s.len() - 1];
    let bins = st::auto_bins(&s).min(60);
    obj! {
        "mean" => st::mean(fin),
        "std" => st::std(fin, 1),
        "min" => lo,
        "q25" => st::quantile(&s, 0.25),
        "median" => st::quantile(&s, 0.5),
        "q75" => st::quantile(&s, 0.75),
        "max" => hi,
        "skew" => st::skew(fin),
        "kurtosis" => st::kurt(fin),
        "zeros" => fin.iter().filter(|x| **x == 0.0).count(),
        "negative" => fin.iter().filter(|x| **x < 0.0).count(),
        "histogram" => obj! {"lo" => lo, "hi" => hi, "counts" => st::histogram(&s, bins, lo, hi)},
    }
}

/// Values of a column as category labels (text of each cell; missing as "").
pub fn labels(d: &Data) -> Vec<String> {
    (0..d.len()).map(|i| d.cell(i).text()).collect()
}

fn is_category(d: &Data) -> bool {
    match d {
        Data::Str(_) | Data::Bool(_) => {
            let mut s = HashSet::new();
            for i in 0..d.len() {
                if let Cell::Str(x) = d.cell(i) {
                    s.insert(x);
                    if s.len() > CATEGORY_MAX {
                        return false;
                    }
                }
            }
            true
        }
        Data::Num(v) => {
            let mut s = HashSet::new();
            for x in v.iter().filter(|x| !x.is_nan()) {
                if x.fract() != 0.0 {
                    return false;
                }
                s.insert(x.to_bits());
                if s.len() > 12 {
                    return false;
                }
            }
            true
        }
        Data::Time(_) => false,
    }
}

/// Correlation matrices: `method` = pearson | spearman | kendall over numeric columns, and
/// cramers_v / mutual_info over category columns (text with ≤50 values, small whole numbers).
pub fn correlations(f: &Frame, method: &str) -> Json {
    let (names, m) = matrix(f, method);
    obj! {"method" => method, "columns" => names.into_iter().map(Json::Str).collect::<Vec<_>>(), "matrix" => Json::Array(m.into_iter().map(|r| Json::Array(r.into_iter().map(nan_null).collect())).collect())}
}

pub fn nan_null(x: f64) -> Json {
    if x.is_finite() { Json::Float(x) } else { Json::Null }
}

pub fn matrix(f: &Frame, method: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let categorical = matches!(method, "cramers_v" | "mutual_info");
    let cols: Vec<usize> = (0..f.cols.len())
        .filter(|&i| if categorical { is_category(&f.cols[i].data) } else { matches!(f.cols[i].data, Data::Num(_) | Data::Bool(_)) })
        .take(40)
        .collect();
    let names: Vec<String> = cols.iter().map(|&i| f.cols[i].name.clone()).collect();
    let k = cols.len();
    let mut m = vec![vec![f64::NAN; k]; k];
    if categorical {
        let labs: Vec<Vec<String>> = cols.iter().map(|&i| labels(&f.cols[i].data)).collect();
        for a in 0..k {
            for b in a..k {
                let v = if method == "cramers_v" { st::cramers_v(&labs[a], &labs[b]) } else { st::mutual_info(&labs[a], &labs[b]) };
                m[a][b] = v;
                m[b][a] = v;
            }
        }
    } else {
        let vals: Vec<Vec<f64>> = cols.iter().map(|&i| f.cols[i].data.to_f64()).collect();
        for a in 0..k {
            for b in a..k {
                let v = match method {
                    "spearman" => st::spearman(&vals[a], &vals[b]),
                    "kendall" => st::kendall(&vals[a], &vals[b], 3000),
                    _ => st::pearson(&vals[a], &vals[b]),
                };
                m[a][b] = v;
                m[b][a] = v;
            }
        }
    }
    (names, m)
}

/// Exact duplicate rows (beyond the first of each).
pub fn duplicate_rows(f: &Frame) -> usize {
    let mut seen = HashSet::with_capacity(f.rows());
    (0..f.rows()).filter(|&i| !seen.insert(f.row_hash(i, &[]))).count()
}

/// The whole profile of a frame in memory.
pub fn profile(f: &Frame) -> Json {
    let cols: Vec<Json> = (0..f.cols.len()).map(|i| column(f, i)).collect();
    let missing_cells: usize = f.cols.iter().map(|c| (0..c.data.len()).filter(|&r| c.data.is_null(r)).count()).sum();
    let mut imbalance = Json::Null;
    if let Some(label) = guess_label(f) {
        let c = f.col(&label).unwrap();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for s in labels(&c.data) {
            *counts.entry(s).or_insert(0) += 1;
        }
        let max = counts.values().max().copied().unwrap_or(0);
        let min = counts.values().min().copied().unwrap_or(0);
        imbalance = obj! {"column" => label, "classes" => counts.len(), "ratio" => if min > 0 { max as f64 / min as f64 } else { f64::INFINITY }};
    }
    obj! {
        "rows" => f.rows(),
        "columns" => f.cols.len(),
        "missing_cells" => missing_cells,
        "duplicate_rows" => duplicate_rows(f),
        "approximate" => false,
        "column_profiles" => Json::Array(cols),
        "correlations" => correlations(f, "pearson"),
        "imbalance" => imbalance,
    }
}

/// A column that looks like a label: named label/target/class/y…, or the last category column.
pub fn guess_label(f: &Frame) -> Option<String> {
    for want in ["label", "labels", "target", "class", "y", "category", "species", "outcome"] {
        if let Some(c) = f.cols.iter().find(|c| c.name.eq_ignore_ascii_case(want)) {
            return Some(c.name.clone());
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Streaming

const SAMPLE: usize = 50_000;
const DISTINCT_CAP: usize = 200_000;

#[derive(Default, Clone)]
struct Acc {
    kind: &'static str,
    n: u64,
    missing: u64,
    // Moments (Welford / Chan).
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min: f64,
    max: f64,
    zeros: u64,
    sample: Vec<f64>,
    seen_num: u64,
    distinct: HashSet<u64>,
    distinct_capped: bool,
    top: HashMap<String, u64>,
    top_capped: bool,
    len_sum: f64,
}

/// Profiles a file chunk by chunk.
pub struct Streaming {
    names: Vec<String>,
    accs: Vec<Acc>,
    rows: u64,
    rng: crate::datasets::Rng,
    row_hashes: HashSet<u64>,
    dup: u64,
    hash_capped: bool,
    /// A uniform sample of whole rows, for correlations.
    rows_sample: Frame,
    rows_seen: u64,
}

impl Default for Streaming {
    fn default() -> Self {
        Streaming { names: Vec::new(), accs: Vec::new(), rows: 0, rng: crate::datasets::Rng::new(7), row_hashes: HashSet::new(), dup: 0, hash_capped: false, rows_sample: Frame::default(), rows_seen: 0 }
    }
}

impl Streaming {
    pub fn rows(&self) -> u64 {
        self.rows
    }
    pub fn push(&mut self, f: &Frame) {
        for (ci, c) in f.cols.iter().enumerate() {
            let k = match self.names.iter().position(|n| *n == c.name) {
                Some(k) => k,
                None => {
                    self.names.push(c.name.clone());
                    self.accs.push(Acc { min: f64::INFINITY, max: f64::NEG_INFINITY, missing: self.rows, ..Default::default() });
                    self.names.len() - 1
                }
            };
            let _ = ci;
            let a = &mut self.accs[k];
            let kind = c.data.kind();
            a.kind = match (a.kind, kind) {
                ("", k) => k,
                ("integer", "float") | ("float", "integer") => "float",
                (x, y) if x == y => x,
                _ => "text",
            };
            for r in 0..c.data.len() {
                let cell = c.data.cell(r);
                if cell.is_null() {
                    a.missing += 1;
                    continue;
                }
                if let (Cell::Num(x) | Cell::Time(x), true) = (cell, matches!(c.data, Data::Num(_) | Data::Time(_))) {
                    a.n += 1;
                    let n = a.n as f64;
                    let d = x - a.mean;
                    let dn = d / n;
                    let dn2 = dn * dn;
                    let t1 = d * dn * (n - 1.0);
                    a.mean += dn;
                    a.m4 += t1 * dn2 * (n * n - 3.0 * n + 3.0) + 6.0 * dn2 * a.m2 - 4.0 * dn * a.m3;
                    a.m3 += t1 * dn * (n - 2.0) - 3.0 * dn * a.m2;
                    a.m2 += t1;
                    a.min = a.min.min(x);
                    a.max = a.max.max(x);
                    if x == 0.0 {
                        a.zeros += 1;
                    }
                    a.seen_num += 1;
                    if a.sample.len() < SAMPLE {
                        a.sample.push(x);
                    } else {
                        let j = (self.rng.next() % a.seen_num) as usize;
                        if j < SAMPLE {
                            a.sample[j] = x;
                        }
                    }
                    if !a.distinct_capped {
                        a.distinct.insert(x.to_bits());
                    }
                } else {
                    a.n += 1;
                    let s = cell.text();
                    a.len_sum += s.chars().count() as f64;
                    if !a.distinct_capped {
                        a.distinct.insert(hash_str(&s));
                    }
                    if !a.top_capped || a.top.contains_key(&s) {
                        *a.top.entry(s).or_insert(0) += 1;
                        if a.top.len() > 20_000 {
                            a.top_capped = true;
                        }
                    }
                }
                if a.distinct.len() > DISTINCT_CAP {
                    a.distinct_capped = true;
                }
            }
        }
        // Columns missing from this chunk.
        for (k, name) in self.names.iter().enumerate() {
            if f.index(name).is_none() {
                self.accs[k].missing += f.rows() as u64;
            }
        }
        for i in 0..f.rows() {
            if self.row_hashes.len() < 20_000_000 {
                if !self.row_hashes.insert(f.row_hash(i, &[])) {
                    self.dup += 1;
                }
            } else {
                self.hash_capped = true;
            }
        }
        // Row sample for correlations (reservoir of 20 000 rows).
        let want = 20_000usize;
        let mut keep = Vec::new();
        let mut replace = Vec::new();
        for i in 0..f.rows() {
            self.rows_seen += 1;
            let have = self.rows_sample.rows() + keep.len();
            if have < want {
                keep.push(i);
            } else {
                let j = (self.rng.next() % self.rows_seen) as usize;
                if j < want {
                    replace.push((j, i));
                }
            }
        }
        if !keep.is_empty() {
            self.rows_sample.append(f.take(&keep));
        }
        for (j, i) in replace {
            for c in &mut self.rows_sample.cols {
                if let Some(src) = f.index(&c.name) {
                    set_cell(&mut c.data, j, &f.cols[src].data, i);
                }
            }
        }
        self.rows += f.rows() as u64;
    }

    pub fn finish(&self) -> Json {
        let cols: Vec<Json> = self
            .names
            .iter()
            .zip(&self.accs)
            .map(|(name, a)| {
                let numeric = a.kind == "integer" || a.kind == "float" || a.kind == "datetime";
                let n = a.n as f64;
                let mut o = obj! {
                    "name" => name.clone(),
                    "type" => a.kind,
                    "count" => a.n,
                    "missing" => a.missing,
                    "missing_percent" => if self.rows > 0 { 100.0 * a.missing as f64 / self.rows as f64 } else { 0.0 },
                    "unique" => a.distinct.len(),
                    "unique_at_least" => a.distinct_capped,
                };
                if numeric && a.n > 0 {
                    let s = st::sorted(&a.sample);
                    let var = if n > 1.0 { a.m2 / (n - 1.0) } else { f64::NAN };
                    let skew = if n > 2.0 && a.m2 > 0.0 { (n * (n - 1.0)).sqrt() / (n - 2.0) * ((a.m3 / n) / (a.m2 / n).powf(1.5)) } else { f64::NAN };
                    let kurt = if n > 3.0 && a.m2 > 0.0 { n * (n + 1.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0)) * a.m4 / (a.m2 * a.m2) - 3.0 * (n - 1.0).powi(2) / ((n - 2.0) * (n - 3.0)) } else { f64::NAN };
                    let bins = st::auto_bins(&s).min(60);
                    o.insert("numeric", obj! {
                        "mean" => a.mean, "std" => var.sqrt(), "min" => a.min, "max" => a.max,
                        "q25" => st::quantile(&s, 0.25), "median" => st::quantile(&s, 0.5), "q75" => st::quantile(&s, 0.75),
                        "quantiles_from_sample" => a.seen_num as usize > a.sample.len(),
                        "skew" => skew, "kurtosis" => kurt, "zeros" => a.zeros,
                        "histogram" => obj! {"lo" => a.min, "hi" => a.max, "counts" => st::histogram(&s, bins, a.min, a.max), "from_sample" => a.seen_num as usize > a.sample.len()},
                    });
                } else {
                    let mut top: Vec<(&String, &u64)> = a.top.iter().collect();
                    top.sort_by(|x, y| y.1.cmp(x.1).then(x.0.cmp(y.0)));
                    o.insert("top", Json::Array(top.iter().take(10).map(|(k, v)| obj! {"value" => (*k).clone(), "count" => **v}).collect()));
                    o.insert("text", obj! {"mean_length" => if n > 0.0 { a.len_sum / n } else { 0.0 }, "top_approximate" => a.top_capped});
                }
                o
            })
            .collect();
        obj! {
            "rows" => self.rows,
            "columns" => self.names.len(),
            "missing_cells" => self.accs.iter().map(|a| a.missing).sum::<u64>(),
            "duplicate_rows" => self.dup,
            "duplicates_approximate" => self.hash_capped,
            "approximate" => true,
            "column_profiles" => Json::Array(cols),
            "correlations" => correlations(&self.rows_sample, "pearson"),
            "correlations_from_rows" => self.rows_sample.rows(),
        }
    }
}

fn set_cell(dst: &mut Data, j: usize, src: &Data, i: usize) {
    match (dst, src) {
        (Data::Num(d), Data::Num(s)) | (Data::Time(d), Data::Time(s)) => d[j] = s[i],
        (Data::Str(d), s) => d[j] = (!s.is_null(i)).then(|| s.cell(i).text()),
        (Data::Bool(d), Data::Bool(s)) => d[j] = s[i],
        (Data::Num(d), s) => d[j] = s.cell(i).num().unwrap_or(f64::NAN),
        _ => {}
    }
}

fn hash_str(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
