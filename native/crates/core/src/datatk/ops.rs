//! Recipe steps. A step is a JSON object `{"op": "...", ...}`; `apply` runs it on a frame and
//! returns what it did. Steps that learn something from the data (means, categories, bin edges,
//! bounds) do it in `fit`, so the same step can be fitted on a whole file in a streaming pass and
//! then applied chunk by chunk (`stream.rs`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::expr;
use super::frame::{Cell, Column, Data, Frame};
use super::stats as st;
use super::text;
use crate::datasets::Rng;
use crate::{bail, obj, Json, Result};

/// Every op, with its family and whether it streams (`row`: chunk by chunk, `fit`: a fitting
/// pass then chunk by chunk, `state`: chunk by chunk with memory of earlier chunks, `memory`:
/// needs all rows at once).
pub const OPS: &[(&str, &str, &str)] = &[
    ("drop_missing", "clean", "row"),
    ("fill_missing", "clean", "fit"),
    ("cast", "clean", "row"),
    ("infer_types", "clean", "fit"),
    ("outliers", "clean", "fit"),
    ("dedup", "clean", "state"),
    ("near_dedup", "clean", "memory"),
    ("normalize_text", "clean", "row"),
    ("pii", "clean", "row"),
    ("label_noise", "clean", "memory"),
    ("replace", "clean", "row"),
    ("clip", "clean", "row"),
    ("filter", "transform", "row"),
    ("select", "transform", "row"),
    ("drop", "transform", "row"),
    ("rename", "transform", "row"),
    ("sort", "transform", "memory"),
    ("derive", "transform", "row"),
    ("group", "transform", "memory"),
    ("join", "transform", "row"),
    ("pivot", "transform", "memory"),
    ("melt", "transform", "row"),
    ("window", "transform", "memory"),
    ("scale", "features", "fit"),
    ("encode", "features", "fit"),
    ("bin", "features", "fit"),
    ("datetime_parts", "features", "row"),
    ("text_features", "features", "row"),
    ("chunk_text", "text", "row"),
    ("split", "split", "row"),
    ("sample", "sample", "memory"),
    ("balance", "sample", "memory"),
];

pub fn mode(step: &Json) -> &'static str {
    let op = step.get("op").and_then(Json::as_str).unwrap_or("");
    let m = OPS.iter().chain(super::ops2::OPS2).find(|o| o.0 == op).map_or("memory", |o| o.2);
    // Some variants need every row.
    match op {
        "fill_missing" if matches!(s(step, "strategy").as_str(), "ffill" | "bfill" | "interpolate" | "knn" | "iterative") => "memory",
        "encode" if s(step, "method") == "target" => "memory",
        "split" if s(step, "method") != "random" && !s(step, "method").is_empty() => "memory",
        "dedup" if s(step, "keep") == "last" => "memory",
        _ => m,
    }
}

pub fn s(step: &Json, k: &str) -> String {
    step.get(k).and_then(Json::as_str).unwrap_or("").to_string()
}
fn num(step: &Json, k: &str, d: f64) -> f64 {
    step.get(k).and_then(Json::as_f64).unwrap_or(d)
}
fn flag(step: &Json, k: &str) -> bool {
    step.get(k).and_then(Json::as_bool).unwrap_or(false)
}
/// "columns" (list or comma-separated text) or "column".
pub fn cols(step: &Json, f: Option<&Frame>) -> Vec<String> {
    let mut v: Vec<String> = match step.get("columns") {
        Some(Json::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        Some(Json::Str(t)) => t.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        _ => Vec::new(),
    };
    if v.is_empty() {
        let c = s(step, "column");
        if !c.is_empty() {
            v.push(c);
        }
    }
    if v.is_empty() {
        if let Some(f) = f {
            let op = s(step, "op");
            let numeric_only = matches!(op.as_str(), "scale" | "outliers");
            v = f.cols.iter().filter(|c| !numeric_only || matches!(c.data, Data::Num(_))).map(|c| c.name.clone()).collect();
        }
    }
    v
}
fn list(step: &Json, k: &str) -> Vec<String> {
    match step.get(k) {
        Some(Json::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        Some(Json::Str(t)) => t.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        _ => Vec::new(),
    }
}

/// Count, mean, population standard deviation and extremes of a column's numbers.
#[derive(Debug, Clone, Copy, Default)]
pub struct Summary {
    pub n: f64,
    pub mean: f64,
    pub std0: f64,
    pub min: f64,
    pub max: f64,
    pub maxabs: f64,
}

impl Summary {
    pub fn of(v: &[f64]) -> Summary {
        let fin = st::finite(v);
        Summary {
            n: fin.len() as f64,
            mean: st::mean(&fin),
            std0: st::std(&fin, 0),
            min: fin.iter().copied().fold(f64::INFINITY, f64::min),
            max: fin.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            maxabs: fin.iter().fold(0.0f64, |a, x| a.max(x.abs())),
        }
    }
}

/// What a fitting pass must know about the data for a step: exact in memory; in a streaming
/// pass exact for the summary and labels, from a uniform sample for quantiles.
pub trait Stats {
    fn summary(&self, col: &str) -> Result<Summary>;
    fn quantile(&self, col: &str, q: f64) -> Result<f64>;
    /// The values themselves (all of them in memory; a uniform sample when streaming).
    fn sample(&self, col: &str) -> Result<Vec<f64>>;
    fn labels(&self, col: &str) -> Result<Vec<(String, usize)>>;
    /// Rows in the data.
    fn rows(&self) -> usize;
}

/// Exact statistics of a frame in memory.
pub struct InMemory<'a>(pub &'a Frame);

impl Stats for InMemory<'_> {
    fn rows(&self) -> usize {
        self.0.rows()
    }
    fn summary(&self, col: &str) -> Result<Summary> {
        Ok(Summary::of(&self.0.col(col)?.data.to_f64()))
    }
    fn quantile(&self, col: &str, q: f64) -> Result<f64> {
        Ok(st::quantile(&st::sorted(&self.0.col(col)?.data.to_f64()), q))
    }
    fn sample(&self, col: &str) -> Result<Vec<f64>> {
        Ok(st::finite(&self.0.col(col)?.data.to_f64()))
    }
    fn labels(&self, col: &str) -> Result<Vec<(String, usize)>> {
        let d = &self.0.col(col)?.data;
        let mut m: HashMap<String, usize> = HashMap::new();
        for i in 0..d.len() {
            let c = d.cell(i);
            if !c.is_null() {
                *m.entry(c.text()).or_insert(0) += 1;
            }
        }
        Ok(m.into_iter().collect())
    }
}

/// Learn what the step needs (Null when it learns nothing).
pub fn fit(step: &Json, f: &Frame, stats: &dyn Stats) -> Result<Json> {
    let op = s(step, "op");
    let mut out = Json::object();
    match op.as_str() {
        "fill_missing" => {
            let strat = s(step, "strategy");
            for c in cols(step, Some(f)) {
                let v = match strat.as_str() {
                    "mean" => Json::Float(stats.summary(&c)?.mean),
                    "median" => Json::Float(stats.quantile(&c, 0.5)?),
                    "mode" => {
                        let mut l = stats.labels(&c)?;
                        // pandas mode(): most frequent, ties broken by the smallest value.
                        let numeric = f.col(&c).is_ok_and(|x| matches!(x.data, Data::Num(_)));
                        l.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| if numeric { a.0.parse::<f64>().unwrap_or(0.0).total_cmp(&b.0.parse::<f64>().unwrap_or(0.0)) } else { a.0.cmp(&b.0) }));
                        l.first().map_or(Json::Null, |x| Json::Str(x.0.clone()))
                    }
                    _ => continue,
                };
                // A column of words has no average: its empty cells stay empty.
                let v = if matches!(v, Json::Float(x) if !x.is_finite()) { Json::Null } else { v };
                out.insert(c, v);
            }
        }
        "outliers" => {
            let method = s(step, "method");
            for c in cols(step, Some(f)) {
                let k = num(step, "threshold", if method == "iqr" || method.is_empty() { 1.5 } else { 3.0 });
                let (lo, hi) = match method.as_str() {
                    "zscore" => {
                        let m = stats.summary(&c)?;
                        (m.mean - k * m.std0, m.mean + k * m.std0)
                    }
                    "robust_z" => bounds(&method, &stats.sample(&c)?, k),
                    _ => {
                        let (q1, q3) = (stats.quantile(&c, 0.25)?, stats.quantile(&c, 0.75)?);
                        (q1 - k * (q3 - q1), q3 + k * (q3 - q1))
                    }
                };
                out.insert(c, Json::Array(vec![Json::Float(lo), Json::Float(hi)]));
            }
        }
        "scale" => {
            let method = s(step, "method");
            for c in cols(step, Some(f)) {
                let (center, scale) = match method.as_str() {
                    "minmax" => {
                        let m = stats.summary(&c)?;
                        (m.min, if m.max > m.min { m.max - m.min } else { 1.0 })
                    }
                    "robust" => {
                        let iqr = stats.quantile(&c, 0.75)? - stats.quantile(&c, 0.25)?;
                        (stats.quantile(&c, 0.5)?, if iqr > 0.0 { iqr } else { 1.0 })
                    }
                    "maxabs" => {
                        let m = stats.summary(&c)?.maxabs;
                        (0.0, if m > 0.0 { m } else { 1.0 })
                    }
                    "log1p" => (0.0, 1.0),
                    _ => {
                        let m = stats.summary(&c)?;
                        (m.mean, if m.std0 > 0.0 { m.std0 } else { 1.0 })
                    }
                };
                out.insert(c, Json::Array(vec![Json::Float(center), Json::Float(scale)]));
            }
        }
        "encode" => {
            let method = s(step, "method");
            for c in cols(step, Some(f)) {
                match method.as_str() {
                    "hash" => {}
                    "frequency" => {
                        let l = stats.labels(&c)?;
                        let total: usize = stats.rows().max(1);
                        let mut o = Json::object();
                        for (k, n) in l {
                            o.insert(k, n as f64 / total as f64);
                        }
                        out.insert(c, o);
                    }
                    "target" => {
                        let target = s(step, "target");
                        let m = num(step, "smoothing", 10.0);
                        let keys = &f.col(&c)?.data;
                        let y = f.col(&target)?.data.to_f64();
                        let global = st::mean(&st::finite(&y));
                        let mut acc: HashMap<String, (f64, f64)> = HashMap::new();
                        for (i, &yv) in y.iter().enumerate() {
                            let k = keys.cell(i);
                            if k.is_null() || !yv.is_finite() {
                                continue;
                            }
                            let e = acc.entry(k.text()).or_insert((0.0, 0.0));
                            e.0 += yv;
                            e.1 += 1.0;
                        }
                        let mut o = obj! {"__global__" => global};
                        for (k, (sum, n)) in acc {
                            o.insert(k, (sum + m * global) / (n + m));
                        }
                        out.insert(c, o);
                    }
                    _ => {
                        let numeric = f.col(&c).is_ok_and(|x| matches!(x.data, Data::Num(_)));
                        let mut cats: Vec<String> = stats.labels(&c)?.into_iter().map(|x| x.0).collect();
                        sort_labels(&mut cats, numeric);
                        out.insert(c, Json::Array(cats.into_iter().map(Json::Str).collect()));
                    }
                }
            }
        }
        "bin" => {
            let method = s(step, "method");
            let bins = num(step, "bins", 5.0).max(1.0) as usize;
            for c in cols(step, Some(f)) {
                let edges: Vec<f64> = match method.as_str() {
                    "edges" => step.get("edges").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_default(),
                    "quantile" => {
                        let mut e: Vec<f64> = (0..=bins).map(|i| stats.quantile(&c, i as f64 / bins as f64)).collect::<Result<_>>()?;
                        e.dedup();
                        e
                    }
                    _ => {
                        let m = stats.summary(&c)?;
                        let (lo, hi) = (m.min, m.max);
                        let mut e: Vec<f64> = (0..=bins).map(|i| lo + (hi - lo) * i as f64 / bins as f64).collect();
                        // pd.cut widens the range by 0.1% on the left.
                        e[0] -= if hi > lo { (hi - lo) * 0.001 } else { lo.abs() * 0.001 };
                        e
                    }
                };
                out.insert(c, Json::Array(edges.into_iter().map(Json::Float).collect()));
            }
        }
        "infer_types" => {
            for c in &f.cols {
                if let Data::Str(v) = &c.data {
                    let vals: Vec<&str> = v.iter().flatten().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
                    if vals.is_empty() {
                        continue;
                    }
                    let nums = vals.iter().filter(|s| super::frame::parse_number(&clean_number(s)).is_some()).count();
                    let times = vals.iter().filter(|s| super::frame::parse_time(s, false).is_some()).count();
                    let bools = vals.iter().filter(|s| matches!(s.to_ascii_lowercase().as_str(), "true" | "false" | "yes" | "no")).count();
                    let share = num(step, "share", 0.95);
                    let n = vals.len() as f64;
                    let to = if nums as f64 / n >= share { "number" } else if times as f64 / n >= share { "datetime" } else if bools as f64 / n >= share { "boolean" } else { continue };
                    out.insert(c.name.clone(), to);
                }
            }
        }
        _ => return Ok(Json::Null),
    }
    Ok(out)
}

fn sort_labels(v: &mut [String], numeric: bool) {
    if numeric {
        v.sort_by(|a, b| a.parse::<f64>().unwrap_or(f64::NAN).total_cmp(&b.parse::<f64>().unwrap_or(f64::NAN)));
    } else {
        v.sort();
    }
}

/// Lower and upper bounds for outliers: IQR fences, mean ± k·sd, or median ± k·MAD/0.6745.
pub fn bounds(method: &str, v: &[f64], k: f64) -> (f64, f64) {
    let srt = st::sorted(v);
    match method {
        "zscore" => {
            let (m, sd) = (st::mean(v), st::std(v, 0));
            (m - k * sd, m + k * sd)
        }
        "robust_z" => {
            let med = st::quantile(&srt, 0.5);
            let dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
            let mad = st::quantile(&st::sorted(&dev), 0.5);
            let w = k * mad / 0.6745;
            (med - w, med + w)
        }
        _ => {
            let (q1, q3) = (st::quantile(&srt, 0.25), st::quantile(&srt, 0.75));
            (q1 - k * (q3 - q1), q3 + k * (q3 - q1))
        }
    }
}

/// Context for applying a step.
#[derive(Default)]
pub struct Env<'a> {
    /// Folder relative paths (a join's other file) are read from.
    pub base: Option<&'a Path>,
    /// Index of the first row of this chunk in the whole file (streaming).
    pub offset: u64,
    /// Rows already seen by stateful steps (dedup across chunks), per step.
    pub seen: Option<&'a mut HashSet<u64>>,
}


/// Run a step: fit on this frame when it needs fitting and carries no `fitted` values.
pub fn apply(step: &Json, f: Frame, env: &mut Env) -> Result<(Frame, Json)> {
    let fitted = match step.get("fitted") {
        Some(v) if !v.is_null() => v.clone(),
        _ => fit(step, &f, &InMemory(&f))?,
    };
    apply_fitted(step, f, &fitted, env)
}

fn col_f64(f: &Frame, c: &str) -> Result<Vec<f64>> {
    Ok(f.col(c)?.data.to_f64())
}

fn clean_number(s: &str) -> String {
    // "1,234.5", "$12", "45%", " 7 " → numbers (percent stays the number before the sign).
    s.trim().trim_start_matches(['$', '€', '£', '¥']).trim_end_matches('%').replace([',', '_', ' '], "")
}

pub fn apply_fitted(step: &Json, mut f: Frame, fitted: &Json, env: &mut Env) -> Result<(Frame, Json)> {
    let op = s(step, "op");
    let n0 = f.rows();
    let mut report = Json::object();
    match op.as_str() {
        "drop_missing" => {
            let cs = cols(step, None);
            let idx: Vec<usize> = if cs.is_empty() { (0..f.cols.len()).collect() } else { cs.iter().map(|c| f.index(c).ok_or_else(|| crate::Error::new(format!("No column {c}")))).collect::<Result<_>>()? };
            let all = s(step, "how") == "all";
            let keep: Vec<bool> = (0..n0).map(|r| {
                let miss = idx.iter().filter(|&&c| f.cols[c].data.is_null(r)).count();
                if all { miss < idx.len() } else { miss == 0 }
            }).collect();
            f = f.filter(&keep);
        }
        "fill_missing" => {
            let strat = s(step, "strategy");
            let mut filled = 0usize;
            let cs = cols(step, Some(&f));
            if strat == "knn" {
                filled = knn_impute(&mut f, &cs, num(step, "k", 5.0) as usize)?;
            } else if strat == "iterative" {
                let numeric: Vec<String> = cs.iter().filter(|c| f.col(c).is_ok_and(|x| matches!(x.data, Data::Num(_)))).cloned().collect();
                filled = super::checks::iterative_impute(&mut f, &numeric, num(step, "max_iter", 10.0) as usize)?;
            } else {
                for c in &cs {
                    let col = f.col_mut(c)?;
                    let before = (0..col.data.len()).filter(|&i| col.data.is_null(i)).count();
                    match strat.as_str() {
                        "ffill" | "bfill" => fill_direction(&mut col.data, strat == "bfill"),
                        "interpolate" => {
                            if let Data::Num(v) = &mut col.data {
                                interpolate(v);
                            }
                        }
                        "constant" | "" => fill_value(&mut col.data, step.get("value").unwrap_or(&Json::Null)),
                        _ => fill_value(&mut col.data, fitted.get(c).unwrap_or(&Json::Null)),
                    }
                    let after = (0..col.data.len()).filter(|&i| col.data.is_null(i)).count();
                    filled += before - after;
                }
            }
            report.insert("filled", filled);
        }
        "cast" | "infer_types" => {
            let todo: Vec<(String, String)> = if op == "cast" { cols(step, None).into_iter().map(|c| (c, s(step, "to"))).collect() } else { fitted.as_object().unwrap_or(&[]).iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect() };
            let mut failed = 0usize;
            for (c, to) in &todo {
                let col = f.col_mut(c)?;
                let (d, bad) = cast(&col.data, to, flag(step, "dayfirst"))?;
                col.data = d;
                failed += bad;
            }
            report.insert("columns", Json::Array(todo.iter().map(|(c, t)| obj! {"column" => c.clone(), "to" => t.clone()}).collect()));
            report.insert("unparsed", failed);
        }
        "outliers" => {
            let action = s(step, "action");
            let mut out_mask = vec![false; n0];
            for c in cols(step, Some(&f)) {
                let b = fitted.get(&c).and_then(Json::as_array).unwrap_or(&[]);
                let (lo, hi) = (b.first().and_then(Json::as_f64).unwrap_or(f64::NEG_INFINITY), b.get(1).and_then(Json::as_f64).unwrap_or(f64::INFINITY));
                let col = f.col_mut(&c)?;
                if let Data::Num(v) = &mut col.data {
                    for (i, x) in v.iter_mut().enumerate() {
                        if x.is_finite() && (*x < lo || *x > hi) {
                            out_mask[i] = true;
                            if action == "clip" {
                                *x = x.clamp(lo, hi);
                            }
                        }
                    }
                }
            }
            let count = out_mask.iter().filter(|b| **b).count();
            report.insert("outliers", count);
            match action.as_str() {
                "clip" => {}
                "flag" => f.set(&format!("{}_outlier", step.get("as").and_then(Json::as_str).unwrap_or("is")), Data::Bool(out_mask.iter().map(|b| Some(*b)).collect())),
                _ => f = f.filter(&out_mask.iter().map(|b| !b).collect::<Vec<_>>()),
            }
        }
        "dedup" => {
            let idx: Vec<usize> = cols(step, None).iter().map(|c| f.index(c).ok_or_else(|| crate::Error::new(format!("No column {c}")))).collect::<Result<_>>()?;
            let last = s(step, "keep") == "last";
            let mut local = HashSet::new();
            let seen = match env.seen.as_deref_mut() {
                Some(s) => s,
                None => &mut local,
            };
            let mut keep = vec![false; n0];
            let order: Vec<usize> = if last { (0..n0).rev().collect() } else { (0..n0).collect() };
            for i in order {
                keep[i] = seen.insert(f.row_hash(i, &idx));
            }
            f = f.filter(&keep);
        }
        "near_dedup" => {
            let c = s(step, "column");
            let texts: Vec<String> = f.col(&c)?.data.to_text().into_iter().map(|x| x.unwrap_or_default()).collect();
            let dup = crate::datasets::minhash::near_duplicates(&texts, num(step, "shingle", 3.0) as usize, num(step, "threshold", 0.8) as f32);
            let drop: HashSet<usize> = dup.into_iter().collect();
            let keep: Vec<bool> = (0..n0).map(|i| !drop.contains(&i)).collect();
            if s(step, "action") == "flag" {
                f.set("near_duplicate", Data::Bool(keep.iter().map(|k| Some(!k)).collect()));
            } else {
                f = f.filter(&keep);
            }
        }
        "normalize_text" => {
            let ops = list(step, "ops");
            let ops = if ops.is_empty() { vec!["nfkc".into(), "strip_control".into(), "collapse_spaces".into(), "trim".into()] } else { ops };
            let mut changed = 0usize;
            for c in cols(step, Some(&f)) {
                if let Data::Str(v) = &mut f.col_mut(&c)?.data {
                    for x in v.iter_mut().flatten() {
                        let y = text::normalise(x, &ops);
                        if y != *x {
                            changed += 1;
                            *x = y;
                        }
                    }
                }
            }
            report.insert("changed", changed);
        }
        "pii" => {
            let kinds = list(step, "kinds");
            let action = s(step, "action");
            let mut hits = vec![0usize; n0];
            let mut by_kind: HashMap<&'static str, usize> = HashMap::new();
            let targets: Vec<String> = cols(step, Some(&f)).into_iter().filter(|c| f.col(c).is_ok_and(|x| matches!(x.data, Data::Str(_)))).collect();
            for c in &targets {
                if let Data::Str(v) = &mut f.col_mut(c)?.data {
                    for (i, x) in v.iter_mut().enumerate() {
                        let Some(t) = x else { continue };
                        for sp in text::find_pii(t, &kinds) {
                            *by_kind.entry(sp.kind).or_insert(0) += 1;
                            hits[i] += 1;
                        }
                        if action == "redact" || action.is_empty() {
                            *t = text::redact(t, &kinds).0;
                        }
                    }
                }
            }
            let rows_with = hits.iter().filter(|h| **h > 0).count();
            report.insert("rows_with_pii", rows_with);
            report.insert("found", Json::Object(by_kind.into_iter().map(|(k, v)| (k.to_string(), Json::from(v))).collect()));
            match action.as_str() {
                "flag" => f.set("has_pii", Data::Bool(hits.iter().map(|h| Some(*h > 0)).collect())),
                "drop_rows" => f = f.filter(&hits.iter().map(|h| *h == 0).collect::<Vec<_>>()),
                _ => {}
            }
        }
        "label_noise" => {
            let label = s(step, "label");
            let feats = list(step, "features");
            let (issues, suggested) = label_issues(&f, &label, &feats, num(step, "k", 10.0) as usize)?;
            report.insert("issues", issues.iter().filter(|b| **b).count());
            if s(step, "action") == "remove" {
                f = f.filter(&issues.iter().map(|b| !b).collect::<Vec<_>>());
            } else {
                f.set("label_issue", Data::Bool(issues.iter().map(|b| Some(*b)).collect()));
                f.set("suggested_label", Data::Str(suggested));
            }
        }
        "replace" => {
            let from = step.get("from").cloned().unwrap_or(Json::Null);
            let to = step.get("to").cloned().unwrap_or(Json::Null);
            let mut n = 0usize;
            for c in cols(step, Some(&f)) {
                let col = f.col_mut(&c)?;
                n += replace(&mut col.data, &from, &to);
            }
            report.insert("replaced", n);
        }
        "clip" => {
            let (lo, hi) = (num(step, "lower", f64::NEG_INFINITY), num(step, "upper", f64::INFINITY));
            for c in cols(step, Some(&f)) {
                if let Data::Num(v) = &mut f.col_mut(&c)?.data {
                    for x in v.iter_mut().filter(|x| !x.is_nan()) {
                        *x = x.clamp(lo, hi);
                    }
                }
            }
        }
        "filter" => {
            let e = expr::parse(&s(step, "expr"))?;
            let keep = expr::eval(&e, &f)?.truthy();
            f = f.filter(&keep);
        }
        "select" => {
            let cs = cols(step, None);
            let mut out = Vec::new();
            for c in &cs {
                out.push(f.col(c)?.clone());
            }
            f = Frame::new(out);
        }
        "drop" => {
            let cs = cols(step, None);
            for c in &cs {
                f.col(c)?;
            }
            f.cols.retain(|c| !cs.contains(&c.name));
        }
        "rename" => {
            if let Some(m) = step.get("map").and_then(Json::as_object) {
                for (a, b) in m {
                    let to = b.as_str().unwrap_or("").to_string();
                    f.col_mut(a)?.name = to;
                }
            }
        }
        "sort" => {
            let by = list(step, "by");
            let desc: Vec<bool> = match step.get("descending") {
                Some(Json::Array(a)) => a.iter().map(|x| x.as_bool().unwrap_or(false)).collect(),
                Some(Json::Bool(b)) => vec![*b; by.len()],
                _ => vec![false; by.len()],
            };
            let keys: Vec<&Data> = by.iter().map(|c| f.col(c).map(|c| &c.data)).collect::<Result<_>>()?;
            let mut idx: Vec<usize> = (0..n0).collect();
            idx.sort_by(|&a, &b| {
                for (k, d) in keys.iter().enumerate() {
                    let o = cmp_cells(d.cell(a), d.cell(b), *desc.get(k).unwrap_or(&false));
                    if o != std::cmp::Ordering::Equal {
                        return o;
                    }
                }
                std::cmp::Ordering::Equal
            });
            f = f.take(&idx);
        }
        "derive" => {
            let e = expr::parse(&s(step, "expr"))?;
            let name = s(step, "name");
            if name.is_empty() {
                bail!("derive needs a name for the new column");
            }
            let v = expr::eval(&e, &f)?;
            f.set(&name, v.into_data());
        }
        "group" => f = group(&f, &list(step, "by"), step.get("aggs").and_then(Json::as_array).unwrap_or(&[]))?,
        "join" => {
            let p = s(step, "path");
            let path = match env.base {
                Some(b) if Path::new(&p).is_relative() => b.join(&p),
                _ => Path::new(&p).to_path_buf(),
            };
            let right = super::frame::read(&path, usize::MAX, &|_, _| true)?;
            f = join(&f, &right, &list(step, "on"), &s(step, "how"))?;
        }
        "pivot" => f = pivot(&f, &s(step, "index"), &s(step, "columns"), &s(step, "values"), &s(step, "fn"))?,
        "melt" => {
            let ids = list(step, "id_vars");
            let mut vals = list(step, "value_vars");
            if vals.is_empty() {
                vals = f.names().into_iter().filter(|c| !ids.contains(c)).collect();
            }
            let var = step.get("var_name").and_then(Json::as_str).unwrap_or("variable").to_string();
            let value = step.get("value_name").and_then(Json::as_str).unwrap_or("value").to_string();
            let mut out = Frame::default();
            for v in &vals {
                let mut part = Frame::new(ids.iter().map(|c| f.col(c).cloned()).collect::<Result<_>>()?);
                part.cols.push(Column { name: var.clone(), data: Data::Str(vec![Some(v.clone()); n0]) });
                part.cols.push(Column { name: value.clone(), data: f.col(v)?.data.clone() });
                out.append(part);
            }
            f = out;
        }
        "window" => window(&mut f, step)?,
        "scale" => {
            let method = s(step, "method");
            for c in cols(step, Some(&f)) {
                let p = fitted.get(&c).and_then(Json::as_array).unwrap_or(&[]);
                let (center, scale) = (p.first().and_then(Json::as_f64).unwrap_or(0.0), p.get(1).and_then(Json::as_f64).unwrap_or(1.0));
                let v = col_f64(&f, &c)?;
                let out: Vec<f64> = if method == "log1p" { v.iter().map(|x| x.ln_1p()).collect() } else { v.iter().map(|x| (x - center) / scale).collect() };
                f.col_mut(&c)?.data = Data::Num(out);
            }
        }
        "encode" => {
            let method = s(step, "method");
            for c in cols(step, Some(&f)) {
                let d = f.col(&c)?.data.clone();
                let text_of = |i: usize| -> Option<String> { let x = d.cell(i); (!x.is_null()).then(|| x.text()) };
                match method.as_str() {
                    "ordinal" => {
                        let cats: Vec<String> = fitted.get(&c).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|x| x.as_str().map(String::from)).collect();
                        let at: HashMap<&str, usize> = cats.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
                        let out: Vec<f64> = (0..d.len()).map(|i| text_of(i).and_then(|t| at.get(t.as_str()).map(|&k| k as f64)).unwrap_or(f64::NAN)).collect();
                        f.col_mut(&c)?.data = Data::Num(out);
                    }
                    "frequency" | "target" => {
                        let m = fitted.get(&c).cloned().unwrap_or(Json::Null);
                        let fallback = m.get("__global__").and_then(Json::as_f64).unwrap_or(if method == "frequency" { 0.0 } else { f64::NAN });
                        let out: Vec<f64> = (0..d.len()).map(|i| text_of(i).map_or(f64::NAN, |t| m.get(&t).and_then(Json::as_f64).unwrap_or(fallback))).collect();
                        let name = if method == "target" { format!("{c}_target") } else { format!("{c}_freq") };
                        f.set(&name, Data::Num(out));
                    }
                    "hash" => {
                        let nb = num(step, "n", 16.0).max(1.0) as u64;
                        let out: Vec<f64> = (0..d.len()).map(|i| text_of(i).map_or(f64::NAN, |t| (fnv(&t) % nb) as f64)).collect();
                        f.set(&format!("{c}_hash"), Data::Num(out));
                    }
                    _ => {
                        let cats: Vec<String> = fitted.get(&c).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|x| x.as_str().map(String::from)).collect();
                        // pd.get_dummies: the original column goes, the dummies go last.
                        let pos = f.index(&c).unwrap();
                        f.cols.remove(pos);
                        for cat in &cats {
                            let v: Vec<Option<bool>> = (0..d.len()).map(|i| Some(text_of(i).as_deref() == Some(cat.as_str()))).collect();
                            f.cols.push(Column { name: format!("{c}_{cat}"), data: Data::Bool(v) });
                        }
                    }
                }
            }
        }
        "bin" => {
            for c in cols(step, Some(&f)) {
                let e: Vec<f64> = fitted.get(&c).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
                let v = col_f64(&f, &c)?;
                let lowest = s(step, "method") == "quantile";
                let out: Vec<f64> = v.iter().map(|&x| bin_of(x, &e, lowest)).collect();
                let name = step.get("as").and_then(Json::as_str).map(String::from).unwrap_or(format!("{c}_bin"));
                f.set(&name, Data::Num(out));
            }
        }
        "datetime_parts" => {
            let parts = { let p = list(step, "parts"); if p.is_empty() { vec!["year".into(), "month".into(), "day".into(), "weekday".into(), "hour".into()] } else { p } };
            for c in cols(step, None) {
                for p in &parts {
                    let e = expr::Expr::Call(p.clone(), vec![expr::Expr::Col(c.clone())]);
                    let v = expr::eval(&e, &f)?;
                    f.set(&format!("{c}_{p}"), v.into_data());
                }
            }
        }
        "text_features" => {
            for c in cols(step, None) {
                let t = f.col(&c)?.data.to_text();
                f.set(&format!("{c}_chars"), Data::Num(t.iter().map(|x| x.as_deref().map_or(f64::NAN, |s| s.chars().count() as f64)).collect()));
                f.set(&format!("{c}_words"), Data::Num(t.iter().map(|x| x.as_deref().map_or(f64::NAN, |s| s.split_whitespace().count() as f64)).collect()));
            }
        }
        "chunk_text" => {
            let c = s(step, "column");
            let t = f.col(&c)?.data.to_text();
            let (size, overlap) = (num(step, "size", 200.0) as usize, num(step, "overlap", 0.0) as usize);
            let mut idx = Vec::new();
            let mut pieces = Vec::new();
            let mut part = Vec::new();
            for (i, x) in t.iter().enumerate() {
                for (k, ch) in text::chunk_words(x.as_deref().unwrap_or(""), size, overlap).into_iter().enumerate() {
                    idx.push(i);
                    pieces.push(Some(ch));
                    part.push(k as f64);
                }
            }
            f = f.take(&idx);
            f.col_mut(&c)?.data = Data::Str(pieces);
            f.set(&format!("{c}_chunk"), Data::Num(part));
        }
        "split" => {
            let names = split(&f, step, env.offset)?;
            let col = step.get("as").and_then(Json::as_str).unwrap_or("split").to_string();
            let mut counts: HashMap<String, usize> = HashMap::new();
            for n in &names {
                *counts.entry(n.clone()).or_insert(0) += 1;
            }
            report.insert("counts", Json::Object(counts.into_iter().map(|(k, v)| (k, Json::from(v))).collect()));
            f.set(&col, Data::Str(names.into_iter().map(Some).collect()));
        }
        "sample" => {
            let idx = sample(&f, step)?;
            f = f.take(&idx);
        }
        "balance" => f = balance(&f, step)?,
        "" => bail!("A step needs an \"op\""),
        other => match super::ops2::apply(other, step, f, env, &mut report)? {
            Some(g) => f = g,
            None => bail!("Unknown step \"{other}\" (known: {})", OPS.iter().chain(super::ops2::OPS2).map(|o| o.0).collect::<Vec<_>>().join(", ")),
        },
    }
    report.insert("rows_before", n0);
    report.insert("rows_after", f.rows());
    Ok((f, report))
}

pub fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Bin index for right-closed bins `(e[i], e[i+1]]`; `lowest` includes the first left edge.
fn bin_of(x: f64, e: &[f64], lowest: bool) -> f64 {
    if !x.is_finite() || e.len() < 2 {
        return f64::NAN;
    }
    if lowest && x == e[0] {
        return 0.0;
    }
    for i in 0..e.len() - 1 {
        if x > e[i] && x <= e[i + 1] {
            return i as f64;
        }
    }
    f64::NAN
}

fn cmp_cells(a: Cell, b: Cell, desc: bool) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    // Missing values last either way (pandas na_position="last").
    match (a.is_null(), b.is_null()) {
        (true, true) => return Equal,
        (true, false) => return Greater,
        (false, true) => return Less,
        _ => {}
    }
    let o = match (a, b) {
        (Cell::Str(x), Cell::Str(y)) => x.cmp(y),
        _ => a.num().unwrap_or(f64::NAN).total_cmp(&b.num().unwrap_or(f64::NAN)),
    };
    if desc { o.reverse() } else { o }
}

fn fill_value(d: &mut Data, v: &Json) {
    match d {
        Data::Num(x) | Data::Time(x) => {
            let val = v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap_or(f64::NAN);
            x.iter_mut().filter(|y| y.is_nan()).for_each(|y| *y = val);
        }
        Data::Str(x) => {
            let val = match v {
                Json::Null => return,
                Json::Str(s) => s.clone(),
                other => other.to_compact(),
            };
            x.iter_mut().filter(|y| y.is_none()).for_each(|y| *y = Some(val.clone()));
        }
        Data::Bool(x) => {
            let val = v.as_bool().or_else(|| v.as_str().map(|s| s.eq_ignore_ascii_case("true")));
            x.iter_mut().filter(|y| y.is_none()).for_each(|y| *y = val);
        }
    }
}

fn fill_direction(d: &mut Data, back: bool) {
    let n = d.len();
    let order: Vec<usize> = if back { (0..n).rev().collect() } else { (0..n).collect() };
    let mut last: Option<usize> = None;
    let src = d.clone();
    let mut idx: Vec<Option<usize>> = vec![None; n];
    for i in order {
        if !src.is_null(i) {
            last = Some(i);
        }
        idx[i] = if src.is_null(i) { last } else { Some(i) };
    }
    *d = src.take_opt(&idx);
}

/// pandas `interpolate()` (linear by position; leading missing values stay missing).
fn interpolate(v: &mut [f64]) {
    let known: Vec<usize> = (0..v.len()).filter(|&i| !v[i].is_nan()).collect();
    for w in known.windows(2) {
        let (a, b) = (w[0], w[1]);
        for i in a + 1..b {
            v[i] = v[a] + (v[b] - v[a]) * (i - a) as f64 / (b - a) as f64;
        }
    }
    if let Some(&last) = known.last() {
        let val = v[last];
        v[last + 1..].iter_mut().for_each(|x| *x = val);
    }
}

/// scikit-learn `KNNImputer` (nan-Euclidean distance, uniform weights) over these columns.
fn knn_impute(f: &mut Frame, cs: &[String], k: usize) -> Result<usize> {
    let x: Vec<Vec<f64>> = cs.iter().map(|c| col_f64(f, c)).collect::<Result<_>>()?;
    let n = f.rows();
    if n > 50_000 {
        bail!("KNN filling compares every row with every other; at most 50 000 rows (this has {n}). Sample first or use median.");
    }
    let p = cs.len();
    let dist = |a: usize, b: usize| -> f64 {
        let (mut s, mut m) = (0.0, 0usize);
        for col in &x {
            let (u, v) = (col[a], col[b]);
            if !u.is_nan() && !v.is_nan() {
                s += (u - v) * (u - v);
                m += 1;
            }
        }
        if m == 0 { f64::NAN } else { (s * p as f64 / m as f64).sqrt() }
    };
    let mut out = x.clone();
    let mut filled = 0;
    for (j, col) in x.iter().enumerate() {
        let donors: Vec<usize> = (0..n).filter(|&i| !col[i].is_nan()).collect();
        for i in (0..n).filter(|&i| col[i].is_nan()) {
            let mut d: Vec<(f64, usize)> = donors.iter().map(|&r| (dist(i, r), r)).filter(|(d, _)| !d.is_nan()).collect();
            if d.is_empty() {
                // scikit-learn falls back to the column mean.
                out[j][i] = st::mean(&st::finite(col));
            } else {
                d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let take = &d[..k.min(d.len())];
                out[j][i] = take.iter().map(|(_, r)| col[*r]).sum::<f64>() / take.len() as f64;
            }
            filled += 1;
        }
    }
    for (c, v) in cs.iter().zip(out) {
        f.col_mut(c)?.data = Data::Num(v);
    }
    Ok(filled)
}

fn cast(d: &Data, to: &str, dayfirst: bool) -> Result<(Data, usize)> {
    let mut bad = 0usize;
    let n = d.len();
    Ok((
        match to {
            "number" | "float" | "integer" | "int" => Data::Num(
                (0..n)
                    .map(|i| match d.cell(i) {
                        Cell::Null => f64::NAN,
                        Cell::Str(s) => super::frame::parse_number(&clean_number(s)).unwrap_or_else(|| {
                            bad += 1;
                            f64::NAN
                        }),
                        c => c.num().unwrap_or(f64::NAN),
                    })
                    .map(|x| if matches!(to, "integer" | "int") { x.trunc() } else { x })
                    .collect(),
            ),
            "text" | "string" => Data::Str(d.to_text()),
            "datetime" | "date" => Data::Time(
                (0..n)
                    .map(|i| match d.cell(i) {
                        Cell::Null => f64::NAN,
                        Cell::Time(t) => t,
                        Cell::Num(x) => x,
                        c => super::frame::parse_time(&c.text(), dayfirst).unwrap_or_else(|| {
                            bad += 1;
                            f64::NAN
                        }),
                    })
                    .collect(),
            ),
            "boolean" | "bool" => Data::Bool(
                (0..n)
                    .map(|i| match d.cell(i) {
                        Cell::Null => None,
                        Cell::Bool(b) => Some(b),
                        Cell::Num(x) => Some(x != 0.0),
                        c => match c.text().trim().to_ascii_lowercase().as_str() {
                            "true" | "yes" | "y" | "1" | "t" => Some(true),
                            "false" | "no" | "n" | "0" | "f" => Some(false),
                            _ => {
                                bad += 1;
                                None
                            }
                        },
                    })
                    .collect(),
            ),
            "category" => Data::Str(d.to_text()),
            other => bail!("Cannot cast to \"{other}\" (number, integer, text, datetime, boolean)"),
        },
        bad,
    ))
}

fn replace(d: &mut Data, from: &Json, to: &Json) -> usize {
    let mut n = 0;
    match d {
        Data::Str(v) => {
            let f = match from {
                Json::Str(s) => Some(s.clone()),
                Json::Null => None,
                other => Some(other.to_compact()),
            };
            let t = match to {
                Json::Str(s) => Some(s.clone()),
                Json::Null => None,
                other => Some(other.to_compact()),
            };
            for x in v.iter_mut() {
                if *x == f {
                    *x = t.clone();
                    n += 1;
                }
            }
        }
        Data::Num(v) | Data::Time(v) => {
            let f = from.as_f64().unwrap_or(f64::NAN);
            let t = to.as_f64().unwrap_or(f64::NAN);
            for x in v.iter_mut() {
                if *x == f || (f.is_nan() && x.is_nan() && from.is_null()) {
                    *x = t;
                    n += 1;
                }
            }
        }
        Data::Bool(v) => {
            for x in v.iter_mut() {
                if *x == from.as_bool() {
                    *x = to.as_bool();
                    n += 1;
                }
            }
        }
    }
    n
}

// ---------------------------------------------------------------------------------------------
// Group, join, pivot, window

fn key_sort(f: &Frame, keys: &[usize], a: usize, b: usize) -> std::cmp::Ordering {
    for &k in keys {
        let o = cmp_cells(f.cols[k].data.cell(a), f.cols[k].data.cell(b), false);
        if o != std::cmp::Ordering::Equal {
            return o;
        }
    }
    std::cmp::Ordering::Equal
}

/// pandas `groupby(by).agg(...)` with sorted keys and rows with a missing key dropped.
pub fn group(f: &Frame, by: &[String], aggs: &[Json]) -> Result<Frame> {
    let keys: Vec<usize> = by.iter().map(|c| f.index(c).ok_or_else(|| crate::Error::new(format!("No column {c}")))).collect::<Result<_>>()?;
    let mut groups: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut first: Vec<(u64, usize)> = Vec::new();
    for i in 0..f.rows() {
        if keys.iter().any(|&k| f.cols[k].data.is_null(i)) {
            continue;
        }
        let h = f.row_hash(i, &keys);
        let e = groups.entry(h).or_default();
        if e.is_empty() {
            first.push((h, i));
        }
        e.push(i);
    }
    first.sort_by(|a, b| key_sort(f, &keys, a.1, b.1));
    let reps: Vec<usize> = first.iter().map(|x| x.1).collect();
    let mut out = Frame::new(keys.iter().map(|&k| Column { name: f.cols[k].name.clone(), data: f.cols[k].data.take(&reps) }).collect());
    let aggs: Vec<Json> = if aggs.is_empty() { vec![obj! {"column" => by.first().cloned().unwrap_or_default(), "fn" => "size", "as" => "size"}] } else { aggs.to_vec() };
    for a in &aggs {
        let c = s(a, "column");
        let func = { let x = s(a, "fn"); if x.is_empty() { "mean".to_string() } else { x } };
        let name = a.get("as").and_then(Json::as_str).map(String::from).unwrap_or(format!("{c}_{func}"));
        let d = &f.col(&c)?.data;
        let vals = d.to_f64();
        let mut out_num = Vec::new();
        let mut out_txt: Vec<Option<String>> = Vec::new();
        let texty = matches!(func.as_str(), "first" | "last" | "min" | "max") && matches!(d, Data::Str(_));
        for (h, _) in &first {
            let rows = &groups[h];
            if texty {
                let mut t: Vec<String> = rows.iter().filter(|&&r| !d.is_null(r)).map(|&r| d.cell(r).text()).collect();
                let v = match func.as_str() {
                    "first" => t.first().cloned(),
                    "last" => t.last().cloned(),
                    "min" => { t.sort(); t.first().cloned() }
                    _ => { t.sort(); t.last().cloned() }
                };
                out_txt.push(v);
                continue;
            }
            let v: Vec<f64> = rows.iter().map(|&r| vals[r]).filter(|x| !x.is_nan()).collect();
            let r = match func.as_str() {
                "size" => rows.len() as f64,
                "count" => rows.iter().filter(|&&r| !d.is_null(r)).count() as f64,
                "sum" => v.iter().sum(),
                "mean" => st::mean(&v),
                "median" => st::median(&v),
                "min" => v.iter().copied().fold(f64::NAN, f64::min),
                "max" => v.iter().copied().fold(f64::NAN, f64::max),
                "std" => st::std(&v, 1),
                "var" => st::var(&v, 1),
                "nunique" => rows.iter().filter(|&&r| !d.is_null(r)).map(|&r| d.cell(r).text()).collect::<HashSet<_>>().len() as f64,
                "first" => v.first().copied().unwrap_or(f64::NAN),
                "last" => v.last().copied().unwrap_or(f64::NAN),
                other => bail!("Unknown aggregate \"{other}\" (size, count, sum, mean, median, min, max, std, var, nunique, first, last)"),
            };
            out_num.push(r);
        }
        out.cols.push(Column { name, data: if texty { Data::Str(out_txt) } else { Data::Num(out_num) } });
    }
    Ok(out)
}

/// pandas `merge(left, right, on, how, sort=False)` with suffixes _x / _y.
pub fn join(l: &Frame, r: &Frame, on: &[String], how: &str) -> Result<Frame> {
    if on.is_empty() {
        bail!("join needs the key column(s) in \"on\"");
    }
    let lk: Vec<usize> = on.iter().map(|c| l.index(c).ok_or_else(|| crate::Error::new(format!("No column {c} on the left")))).collect::<Result<_>>()?;
    let rk: Vec<usize> = on.iter().map(|c| r.index(c).ok_or_else(|| crate::Error::new(format!("No column {c} in the joined file")))).collect::<Result<_>>()?;
    // Hash keys by their text so 1 and 1.0 / "1" in two files still match.
    let key = |f: &Frame, ks: &[usize], i: usize| -> Option<String> {
        let mut s = String::new();
        for &k in ks {
            let c = f.cols[k].data.cell(i);
            if c.is_null() {
                return None;
            }
            s.push_str(&c.text());
            s.push('\u{1f}');
        }
        Some(s)
    };
    let mut rmap: HashMap<String, Vec<usize>> = HashMap::new();
    let mut rorder = Vec::new();
    for i in 0..r.rows() {
        if let Some(k) = key(r, &rk, i) {
            let e = rmap.entry(k.clone()).or_default();
            if e.is_empty() {
                rorder.push(k);
            }
            e.push(i);
        }
    }
    let mut li: Vec<Option<usize>> = Vec::new();
    let mut ri: Vec<Option<usize>> = Vec::new();
    let mut matched: HashSet<usize> = HashSet::new();
    if how == "right" {
        let mut lmap: HashMap<String, Vec<usize>> = HashMap::new();
        for i in 0..l.rows() {
            if let Some(k) = key(l, &lk, i) {
                lmap.entry(k).or_default().push(i);
            }
        }
        for i in 0..r.rows() {
            match key(r, &rk, i).and_then(|k| lmap.get(&k)) {
                Some(ls) => ls.iter().for_each(|&a| {
                    li.push(Some(a));
                    ri.push(Some(i));
                }),
                None => {
                    li.push(None);
                    ri.push(Some(i));
                }
            }
        }
    } else {
        for i in 0..l.rows() {
            match key(l, &lk, i).and_then(|k| rmap.get(&k)) {
                Some(rs) => rs.iter().for_each(|&b| {
                    li.push(Some(i));
                    ri.push(Some(b));
                    matched.insert(b);
                }),
                None if how == "left" || how == "outer" => {
                    li.push(Some(i));
                    ri.push(None);
                }
                None => {}
            }
        }
        if how == "outer" {
            for i in 0..r.rows() {
                if !matched.contains(&i) {
                    li.push(None);
                    ri.push(Some(i));
                }
            }
        }
    }
    let mut out = Frame::default();
    for (ci, c) in l.cols.iter().enumerate() {
        let mut d = c.data.take_opt(&li);
        if let Some(pos) = lk.iter().position(|&k| k == ci) {
            // Keys come from whichever side has the row.
            let rd = r.cols[rk[pos]].data.take_opt(&ri);
            for (row, l) in li.iter().enumerate() {
                if l.is_none() {
                    set_from(&mut d, row, &rd);
                }
            }
        }
        let clash = !lk.contains(&ci) && r.index(&c.name).is_some_and(|j| !rk.contains(&j));
        out.cols.push(Column { name: if clash { format!("{}_x", c.name) } else { c.name.clone() }, data: d });
    }
    for (cj, c) in r.cols.iter().enumerate() {
        if rk.contains(&cj) {
            continue;
        }
        let clash = l.index(&c.name).is_some_and(|i| !lk.contains(&i));
        out.cols.push(Column { name: if clash { format!("{}_y", c.name) } else { c.name.clone() }, data: c.data.take_opt(&ri) });
    }
    Ok(out)
}

fn set_from(d: &mut Data, row: usize, src: &Data) {
    match (d, src) {
        (Data::Num(a), Data::Num(b)) | (Data::Time(a), Data::Time(b)) => a[row] = b[row],
        (Data::Str(a), b) => a[row] = (!b.is_null(row)).then(|| b.cell(row).text()),
        (Data::Bool(a), Data::Bool(b)) => a[row] = b[row],
        (Data::Num(a), b) => a[row] = b.cell(row).num().unwrap_or(f64::NAN),
        _ => {}
    }
}

/// pandas `pivot_table(index, columns, values, aggfunc)`: sorted rows and columns.
pub fn pivot(f: &Frame, index: &str, columns: &str, values: &str, func: &str) -> Result<Frame> {
    let func = if func.is_empty() { "mean" } else { func };
    let g = group(f, &[index.to_string(), columns.to_string()], &[obj! {"column" => values, "fn" => func, "as" => "__v"}])?;
    let idx = &g.cols[0].data;
    let colk = &g.cols[1].data;
    let val = g.cols[2].data.to_f64();
    let mut row_keys: Vec<usize> = Vec::new();
    let mut col_names: Vec<(String, usize)> = Vec::new();
    for i in 0..g.rows() {
        let k = idx.cell(i).text();
        if row_keys.last().map(|&r| idx.cell(r).text()) != Some(k) {
            row_keys.push(i);
        }
        let c = colk.cell(i).text();
        if !col_names.iter().any(|x| x.0 == c) {
            col_names.push((c, i));
        }
    }
    let src = Frame::new(vec![g.cols[1].clone()]);
    col_names.sort_by(|a, b| key_sort(&src, &[0], a.1, b.1));
    let mut out = Frame::new(vec![Column { name: index.to_string(), data: idx.take(&row_keys) }]);
    let rpos: HashMap<String, usize> = row_keys.iter().enumerate().map(|(p, &r)| (idx.cell(r).text(), p)).collect();
    for (c, _) in &col_names {
        let mut v = vec![if func == "count" || func == "size" || func == "sum" { 0.0 } else { f64::NAN }; row_keys.len()];
        if func != "count" && func != "size" && func != "sum" {
            v.iter_mut().for_each(|x| *x = f64::NAN);
        }
        for i in 0..g.rows() {
            if colk.cell(i).text() == *c {
                v[rpos[&idx.cell(i).text()]] = val[i];
            }
        }
        // pivot_table leaves combinations that never occur missing, also for sum / count.
        let present: HashSet<usize> = (0..g.rows()).filter(|&i| colk.cell(i).text() == *c).map(|i| rpos[&idx.cell(i).text()]).collect();
        for (p, x) in v.iter_mut().enumerate() {
            if !present.contains(&p) {
                *x = f64::NAN;
            }
        }
        out.cols.push(Column { name: c.clone(), data: Data::Num(v) });
    }
    Ok(out)
}

fn window(f: &mut Frame, step: &Json) -> Result<()> {
    let c = s(step, "column");
    let func = s(step, "fn");
    let w = num(step, "window", 3.0).max(1.0) as usize;
    let by = list(step, "by");
    let name = step.get("as").and_then(Json::as_str).map(String::from).unwrap_or(format!("{c}_{func}"));
    let v = col_f64(f, &c)?;
    let n = v.len();
    let groups: Vec<Vec<usize>> = if by.is_empty() {
        vec![(0..n).collect()]
    } else {
        let keys: Vec<usize> = by.iter().map(|b| f.index(b).ok_or_else(|| crate::Error::new(format!("No column {b}")))).collect::<Result<_>>()?;
        let mut m: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut order = Vec::new();
        for i in 0..n {
            let h = f.row_hash(i, &keys);
            let e = m.entry(h).or_default();
            if e.is_empty() {
                order.push(h);
            }
            e.push(i);
        }
        order.into_iter().map(|h| m.remove(&h).unwrap()).collect()
    };
    let mut out = vec![f64::NAN; n];
    for g in groups {
        let x: Vec<f64> = g.iter().map(|&i| v[i]).collect();
        let y: Vec<f64> = match func.as_str() {
            "rolling_mean" | "rolling_sum" | "rolling_min" | "rolling_max" | "rolling_std" => (0..x.len())
                .map(|i| {
                    if i + 1 < w {
                        return f64::NAN;
                    }
                    let win = &x[i + 1 - w..=i];
                    if win.iter().any(|z| z.is_nan()) {
                        return f64::NAN;
                    }
                    match func.as_str() {
                        "rolling_mean" => st::mean(win),
                        "rolling_sum" => win.iter().sum(),
                        "rolling_min" => win.iter().copied().fold(f64::INFINITY, f64::min),
                        "rolling_max" => win.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        _ => st::std(win, 1),
                    }
                })
                .collect(),
            "lag" | "lead" => {
                let k = w as isize * if func == "lag" { 1 } else { -1 };
                (0..x.len() as isize).map(|i| x.get((i - k) as usize).copied().filter(|_| i - k >= 0).unwrap_or(f64::NAN)).collect()
            }
            "diff" => (0..x.len()).map(|i| if i >= w { x[i] - x[i - w] } else { f64::NAN }).collect(),
            "pct_change" => (0..x.len()).map(|i| if i >= w { x[i] / x[i - w] - 1.0 } else { f64::NAN }).collect(),
            "cumsum" => {
                let mut acc = 0.0;
                x.iter().map(|z| if z.is_nan() { f64::NAN } else { acc += z; acc }).collect()
            }
            "rank" => {
                let present: Vec<usize> = (0..x.len()).filter(|&i| !x[i].is_nan()).collect();
                let r = st::ranks(&present.iter().map(|&i| x[i]).collect::<Vec<_>>());
                let mut y = vec![f64::NAN; x.len()];
                for (p, &i) in present.iter().enumerate() {
                    y[i] = r[p];
                }
                y
            }
            other => bail!("Unknown window function \"{other}\" (rolling_mean, rolling_sum, rolling_min, rolling_max, rolling_std, lag, lead, diff, pct_change, cumsum, rank)"),
        };
        for (p, &i) in g.iter().enumerate() {
            out[i] = y[p];
        }
    }
    f.set(&name, Data::Num(out));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Splits, sampling, balancing, label noise

fn ratios(step: &Json) -> Vec<(String, f64)> {
    let r: Vec<f64> = step.get("ratios").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_else(|| vec![0.8, 0.1, 0.1]);
    let names = ["train", "validation", "test"];
    let total: f64 = r.iter().sum::<f64>().max(1e-12);
    r.iter().enumerate().map(|(i, x)| (names.get(i).map_or(format!("part{i}"), |s| s.to_string()), x / total)).collect()
}

/// Counts per part for n rows by largest remainder.
fn allocate(n: usize, r: &[(String, f64)]) -> Vec<usize> {
    let raw: Vec<f64> = r.iter().map(|x| x.1 * n as f64).collect();
    let mut c: Vec<usize> = raw.iter().map(|x| x.floor() as usize).collect();
    let mut left = n - c.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..r.len()).collect();
    order.sort_by(|&a, &b| (raw[b] - raw[b].floor()).total_cmp(&(raw[a] - raw[a].floor())).then(a.cmp(&b)));
    for &i in order.iter().cycle() {
        if left == 0 {
            break;
        }
        c[i] += 1;
        left -= 1;
    }
    c
}

fn shuffle(v: &mut [usize], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
}

fn split(f: &Frame, step: &Json, offset: u64) -> Result<Vec<String>> {
    let r = ratios(step);
    let seed = num(step, "seed", 42.0) as u64;
    let n = f.rows();
    let mut out = vec![String::new(); n];
    let assign = |rows: &[usize], out: &mut Vec<String>| {
        let counts = allocate(rows.len(), &r);
        let mut at = 0;
        for (k, c) in counts.iter().enumerate() {
            for &i in &rows[at..at + c] {
                out[i] = r[k].0.clone();
            }
            at += c;
        }
    };
    match s(step, "method").as_str() {
        "stratified" => {
            let by = s(step, "by");
            let d = &f.col(&by)?.data;
            let mut classes: HashMap<String, Vec<usize>> = HashMap::new();
            let mut order = Vec::new();
            for i in 0..n {
                let k = d.cell(i).text();
                let e = classes.entry(k.clone()).or_default();
                if e.is_empty() {
                    order.push(k);
                }
                e.push(i);
            }
            order.sort();
            let mut rng = Rng::new(seed);
            for k in order {
                let mut rows = classes.remove(&k).unwrap();
                shuffle(&mut rows, &mut rng);
                assign(&rows, &mut out);
            }
        }
        "group" => {
            let by = s(step, "by");
            let d = &f.col(&by)?.data;
            let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
            let mut order = Vec::new();
            for i in 0..n {
                let k = d.cell(i).text();
                let e = groups.entry(k.clone()).or_default();
                if e.is_empty() {
                    order.push(k);
                }
                e.push(i);
            }
            order.sort();
            let mut gi: Vec<usize> = (0..order.len()).collect();
            shuffle(&mut gi, &mut Rng::new(seed));
            // Whole groups go to the part furthest below its share.
            let mut have = vec![0usize; r.len()];
            for g in gi {
                let rows = &groups[&order[g]];
                let k = (0..r.len()).max_by(|&a, &b| (r[a].1 * n as f64 - have[a] as f64).total_cmp(&(r[b].1 * n as f64 - have[b] as f64)).then(b.cmp(&a))).unwrap();
                have[k] += rows.len();
                for &i in rows {
                    out[i] = r[k].0.clone();
                }
            }
        }
        "time" => {
            let by = s(step, "by");
            let d = &f.col(&by)?.data;
            let mut rows: Vec<usize> = (0..n).collect();
            let t: Vec<f64> = (0..n).map(|i| match d.cell(i) { Cell::Str(s) => super::frame::parse_time(s, false).unwrap_or(f64::NAN), c => c.num().unwrap_or(f64::NAN) }).collect();
            rows.sort_by(|&a, &b| t[a].total_cmp(&t[b]).then(a.cmp(&b)));
            assign(&rows, &mut out);
        }
        _ => {
            if flag(step, "exact") || offset == u64::MAX {
                let mut rows: Vec<usize> = (0..n).collect();
                shuffle(&mut rows, &mut Rng::new(seed));
                assign(&rows, &mut out);
            } else {
                // Per-row hash of (seed, row number): the same row gets the same part whether
                // the file is processed whole or in chunks.
                for (i, o) in out.iter_mut().enumerate() {
                    let mut x = (offset + i as u64) ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    x ^= x >> 31;
                    let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                    let mut acc = 0.0;
                    *o = r.last().unwrap().0.clone();
                    for (name, share) in &r {
                        acc += share;
                        if u < acc {
                            *o = name.clone();
                            break;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

fn sample(f: &Frame, step: &Json) -> Result<Vec<usize>> {
    let n = f.rows();
    let mut rng = Rng::new(num(step, "seed", 42.0) as u64);
    let want = match (step.get("n").and_then(Json::as_f64), step.get("frac").and_then(Json::as_f64)) {
        (Some(k), _) => (k as usize).min(n),
        (None, Some(fr)) => ((fr * n as f64).round() as usize).min(n),
        _ => n.min(1000),
    };
    Ok(match s(step, "method").as_str() {
        "stratified" => {
            let d = &f.col(&s(step, "by"))?.data;
            let mut classes: HashMap<String, Vec<usize>> = HashMap::new();
            for i in 0..n {
                classes.entry(d.cell(i).text()).or_default().push(i);
            }
            let mut keys: Vec<String> = classes.keys().cloned().collect();
            keys.sort();
            let shares: Vec<(String, f64)> = keys.iter().map(|k| (k.clone(), classes[k].len() as f64 / n as f64)).collect();
            let counts = allocate(want, &shares);
            let mut out = Vec::new();
            for (k, c) in keys.iter().zip(counts) {
                let mut rows = classes[k].clone();
                shuffle(&mut rows, &mut rng);
                out.extend(rows.into_iter().take(c));
            }
            out.sort();
            out
        }
        "weighted" => {
            let w = col_f64(f, &s(step, "weights"))?;
            // Efraimidis–Spirakis: keep the largest u^(1/w).
            let mut keyed: Vec<(f64, usize)> = (0..n)
                .filter(|&i| w[i] > 0.0)
                .map(|i| {
                    let u = ((rng.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                    (u.ln() / w[i], i)
                })
                .collect();
            keyed.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut out: Vec<usize> = keyed.into_iter().take(want).map(|x| x.1).collect();
            out.sort();
            out
        }
        _ => {
            let mut rows: Vec<usize> = (0..n).collect();
            shuffle(&mut rows, &mut rng);
            rows.truncate(want);
            rows.sort();
            rows
        }
    })
}

fn balance(f: &Frame, step: &Json) -> Result<Frame> {
    let label = s(step, "label");
    let d = &f.col(&label)?.data;
    let n = f.rows();
    let mut classes: HashMap<String, Vec<usize>> = HashMap::new();
    for i in 0..n {
        if !d.is_null(i) {
            classes.entry(d.cell(i).text()).or_default().push(i);
        }
    }
    let mut keys: Vec<String> = classes.keys().cloned().collect();
    keys.sort();
    let mut rng = Rng::new(num(step, "seed", 42.0) as u64);
    let min = classes.values().map(Vec::len).min().unwrap_or(0);
    let max = classes.values().map(Vec::len).max().unwrap_or(0);
    let method = s(step, "method");
    match method.as_str() {
        "oversample" | "smote" => {
            let mut idx: Vec<usize> = (0..n).collect();
            let mut synth = Frame::default();
            for k in &keys {
                let rows = &classes[k];
                let need = max - rows.len();
                if need == 0 {
                    continue;
                }
                if method == "oversample" {
                    for _ in 0..need {
                        idx.push(rows[rng.below(rows.len())]);
                    }
                } else {
                    synth.append(smote(f, rows, need, num(step, "k", 5.0) as usize, &label, &mut rng)?);
                }
            }
            let mut out = f.take(&idx);
            if synth.rows() > 0 {
                out.append(synth);
            }
            Ok(out)
        }
        _ => {
            let mut idx = Vec::new();
            for k in &keys {
                let mut rows = classes[k].clone();
                shuffle(&mut rows, &mut rng);
                idx.extend(rows.into_iter().take(min));
            }
            idx.sort();
            Ok(f.take(&idx))
        }
    }
}

/// SMOTE: new rows between a minority row and one of its k nearest same-class neighbours in the
/// numeric columns; other columns are copied from the base row.
fn smote(f: &Frame, rows: &[usize], need: usize, k: usize, label: &str, rng: &mut Rng) -> Result<Frame> {
    let num_cols: Vec<usize> = (0..f.cols.len()).filter(|&c| matches!(f.cols[c].data, Data::Num(_)) && f.cols[c].name != label).collect();
    if rows.len() < 2 || num_cols.is_empty() {
        let idx: Vec<usize> = (0..need).map(|_| rows[rng.below(rows.len())]).collect();
        return Ok(f.take(&idx));
    }
    let x: Vec<Vec<f64>> = rows.iter().map(|&r| num_cols.iter().map(|&c| f.cols[c].data.to_f64()[r]).collect()).collect();
    let mut base = Vec::new();
    let mut new_vals: Vec<Vec<f64>> = vec![Vec::new(); num_cols.len()];
    for _ in 0..need {
        let a = rng.below(rows.len());
        let mut d: Vec<(f64, usize)> = (0..rows.len()).filter(|&b| b != a).map(|b| (x[a].iter().zip(&x[b]).map(|(p, q)| (p - q).powi(2)).sum::<f64>(), b)).collect();
        d.sort_by(|p, q| p.0.total_cmp(&q.0));
        let nb = d[rng.below(k.min(d.len()))].1;
        let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        for (j, col) in new_vals.iter_mut().enumerate() {
            col.push(x[a][j] + u * (x[nb][j] - x[a][j]));
        }
        base.push(rows[a]);
    }
    let mut out = f.take(&base);
    for (j, &c) in num_cols.iter().enumerate() {
        out.cols[c].data = Data::Num(std::mem::take(&mut new_vals[j]));
    }
    Ok(out)
}

/// Confident learning (Northcutt et al.) with out-of-sample probabilities from a leave-one-out
/// k-nearest-neighbour vote on standardised numeric features: a row is an issue when its given
/// label is not the class it belongs to with confidence above that class's own threshold.
pub fn label_issues(f: &Frame, label: &str, feats: &[String], k: usize) -> Result<(Vec<bool>, Vec<Option<String>>)> {
    let n = f.rows();
    if n > 20_000 {
        bail!("Label checking compares every row with every other; at most 20 000 rows (this has {n}). Sample first.");
    }
    let feats: Vec<String> = if feats.is_empty() { f.cols.iter().filter(|c| matches!(c.data, Data::Num(_)) && c.name != label).map(|c| c.name.clone()).collect() } else { feats.to_vec() };
    if feats.is_empty() {
        bail!("Label checking needs numeric feature columns");
    }
    let y: Vec<String> = f.col(label)?.data.to_text().into_iter().map(|x| x.unwrap_or_default()).collect();
    let mut classes: Vec<String> = y.iter().cloned().collect::<HashSet<_>>().into_iter().collect();
    classes.sort();
    let ci: HashMap<&str, usize> = classes.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
    let mut x: Vec<Vec<f64>> = Vec::new();
    for c in &feats {
        let v = col_f64(f, c)?;
        let fin = st::finite(&v);
        let (m, sd) = (st::mean(&fin), st::std(&fin, 0).max(1e-12));
        x.push(v.iter().map(|z| if z.is_nan() { 0.0 } else { (z - m) / sd }).collect());
    }
    let kc = classes.len();
    let mut p = vec![vec![0.0; kc]; n];
    for i in 0..n {
        let mut d: Vec<(f64, usize)> = (0..n).filter(|&j| j != i).map(|j| (x.iter().map(|col| (col[i] - col[j]).powi(2)).sum::<f64>(), j)).collect();
        let kk = k.min(d.len());
        if kk == 0 {
            continue;
        }
        d.select_nth_unstable_by(kk - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, j) in &d[..kk] {
            p[i][ci[y[j].as_str()]] += 1.0;
        }
        for v in &mut p[i] {
            *v = (*v + 1.0 / kc as f64) / (kk as f64 + 1.0);
        }
    }
    let thresholds: Vec<f64> = (0..kc)
        .map(|c| {
            let v: Vec<f64> = (0..n).filter(|&i| ci[y[i].as_str()] == c).map(|i| p[i][c]).collect();
            st::mean(&v)
        })
        .collect();
    let mut issues = vec![false; n];
    let mut suggested = vec![None; n];
    for i in 0..n {
        let given = ci[y[i].as_str()];
        let best = (0..kc).filter(|&c| p[i][c] >= thresholds[c]).max_by(|&a, &b| p[i][a].total_cmp(&p[i][b]));
        if let Some(b) = best {
            if b != given && p[i][b] > p[i][given] {
                issues[i] = true;
                suggested[i] = Some(classes[b].clone());
            }
        }
    }
    Ok((issues, suggested))
}

/// The round-two ops, for listings.
pub fn ops2_table() -> std::slice::Iter<'static, (&'static str, &'static str, &'static str)> {
    super::ops2::OPS2.iter()
}
