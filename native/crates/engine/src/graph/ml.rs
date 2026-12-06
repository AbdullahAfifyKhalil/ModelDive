//! ONNX-ML operators (domain `ai.onnx.ml`): tree ensembles, linear models, SVMs and scalers.
//!
//! The classical-ML readers (scikit-learn, XGBoost, LightGBM, CatBoost, PMML) lower their models
//! to these, so ONNX-ML files and those formats share one runner. Inputs are [N, F] rows.

use super::{ops, Node, Tensor};
use modeldive_core::{bail, Result};

/// One decision tree in flat arrays.
#[derive(Debug, Clone, Default)]
pub struct Tree {
    /// Per node: feature, threshold, mode, true child, false child, missing goes true.
    pub feature: Vec<usize>,
    pub value: Vec<f32>,
    pub mode: Vec<Mode>,
    pub yes: Vec<usize>,
    pub no: Vec<usize>,
    pub missing_yes: Vec<bool>,
    /// Leaf contributions per node: (target or class, weight).
    pub leaf: Vec<Vec<(usize, f32)>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Leq,
    Lt,
    Gte,
    Gt,
    Eq,
    Neq,
    Leaf,
}

impl Mode {
    fn parse(s: &str) -> Mode {
        match s {
            "BRANCH_LEQ" => Mode::Leq,
            "BRANCH_LT" => Mode::Lt,
            "BRANCH_GTE" => Mode::Gte,
            "BRANCH_GT" => Mode::Gt,
            "BRANCH_EQ" => Mode::Eq,
            "BRANCH_NEQ" => Mode::Neq,
            _ => Mode::Leaf,
        }
    }
}

impl Tree {
    /// The nodes visited from the root to a leaf for one row.
    pub fn path(&self, row: &[f32]) -> Vec<usize> {
        let mut at = 0;
        let mut out = Vec::new();
        for _ in 0..self.feature.len() + 1 {
            out.push(at);
            if at >= self.mode.len() || self.mode[at] == Mode::Leaf {
                break;
            }
            let x = row.get(self.feature[at]).copied().unwrap_or(f32::NAN);
            let t = self.value[at];
            let go = if x.is_nan() {
                self.missing_yes[at]
            } else {
                match self.mode[at] {
                    Mode::Leq => x <= t,
                    Mode::Lt => x < t,
                    Mode::Gte => x >= t,
                    Mode::Gt => x > t,
                    Mode::Eq => x == t,
                    Mode::Neq => x != t,
                    Mode::Leaf => true,
                }
            };
            at = if go { self.yes[at] } else { self.no[at] };
        }
        out
    }
}

/// Read the ONNX tree attributes (prefix "target" or "class") into trees.
pub fn trees(node: &Node, prefix: &str) -> Result<Vec<Tree>> {
    let ids = node.ints("nodes_treeids").unwrap_or_default();
    let nids = node.ints("nodes_nodeids").unwrap_or_default();
    let feats = node.ints("nodes_featureids").unwrap_or_default();
    let vals = node.floats("nodes_values").unwrap_or_default();
    let modes = node.strs("nodes_modes").unwrap_or_default();
    let yes = node.ints("nodes_truenodeids").unwrap_or_default();
    let no = node.ints("nodes_falsenodeids").unwrap_or_default();
    let miss = node.ints("nodes_missing_value_tracks_true").unwrap_or_default();
    let n = ids.len();
    if [nids.len(), feats.len(), vals.len(), modes.len(), yes.len(), no.len()].iter().any(|&l| l != n) {
        bail!("{}: tree attributes have different lengths", node.name);
    }
    let mut tree_index: Vec<i64> = ids.clone();
    tree_index.sort_unstable();
    tree_index.dedup();
    if tree_index.len() > 1 << 20 {
        bail!("{}: too many trees", node.name);
    }
    let mut out: Vec<Tree> = vec![Tree::default(); tree_index.len()];
    // Node ids within a tree may be sparse: map them to positions.
    let mut pos: std::collections::HashMap<(i64, i64), usize> = std::collections::HashMap::new();
    for i in 0..n {
        let t = tree_index.binary_search(&ids[i]).unwrap_or(0);
        let tree = &mut out[t];
        pos.insert((ids[i], nids[i]), tree.feature.len());
        tree.feature.push(feats[i].max(0) as usize);
        tree.value.push(vals[i]);
        tree.mode.push(Mode::parse(&modes[i]));
        tree.missing_yes.push(miss.get(i).copied().unwrap_or(0) != 0);
        tree.leaf.push(Vec::new());
    }
    for i in 0..n {
        let t = tree_index.binary_search(&ids[i]).unwrap_or(0);
        let me = pos[&(ids[i], nids[i])];
        let tree = &mut out[t];
        let resolve = |id: i64| pos.get(&(ids[i], id)).copied();
        let leaf = tree.mode[me] == Mode::Leaf;
        let (y, f) = if leaf { (Some(me), Some(me)) } else { (resolve(yes[i]), resolve(no[i])) };
        let (Some(y), Some(f)) = (y, f) else { bail!("{}: a tree node points to a missing child", node.name) };
        tree.yes.push(y);
        tree.no.push(f);
    }
    // The root of each tree must be its first node (ids are sorted that way by every writer).
    let tids = node.ints(&format!("{prefix}_treeids")).unwrap_or_default();
    let tnids = node.ints(&format!("{prefix}_nodeids")).unwrap_or_default();
    let tids2 = node.ints(&format!("{prefix}_ids")).unwrap_or_default();
    let tw = node.floats(&format!("{prefix}_weights")).unwrap_or_default();
    for k in 0..tids.len().min(tnids.len()).min(tids2.len()).min(tw.len()) {
        let Ok(t) = tree_index.binary_search(&tids[k]) else { continue };
        if let Some(&p) = pos.get(&(tids[k], tnids[k])) {
            out[t].leaf[p].push((tids2[k].max(0) as usize, tw[k]));
        }
    }
    Ok(out)
}

fn rows(x: &Tensor) -> (usize, usize) {
    match x.shape.as_slice() {
        [] => (1, 1),
        [f] => (1, *f),
        [n, rest @ ..] => (*n, rest.iter().product()),
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// Apply an ONNX-ML post transform to one row of scores.
fn post(scores: &mut [f32], how: &str) {
    match how {
        "LOGISTIC" => scores.iter_mut().for_each(|v| *v = sigmoid(*v)),
        "SOFTMAX" | "SOFTMAX_ZERO" => {
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for v in scores.iter_mut() {
                *v = if how == "SOFTMAX_ZERO" && *v == 0.0 { 0.0 } else { (*v - m).exp() };
                sum += *v;
            }
            if sum > 0.0 {
                scores.iter_mut().for_each(|v| *v /= sum);
            }
        }
        _ => {}
    }
}

/// Per-row scores of a tree ensemble: sum (or average/min/max) of leaf weights, plus base values.
fn ensemble(x: &Tensor, trees: &[Tree], width: usize, aggregate: &str, base: &[f32]) -> Vec<f32> {
    let (n, f) = rows(x);
    let mut out = vec![0f32; n * width];
    for r in 0..n {
        let row = &x.data[r * f..(r + 1) * f];
        let scores = &mut out[r * width..(r + 1) * width];
        let mut seen = vec![false; width];
        for t in trees {
            let Some(&leaf) = t.path(row).last() else { continue };
            for &(k, w) in t.leaf.get(leaf).map_or(&[][..], Vec::as_slice) {
                if k >= width {
                    continue;
                }
                match aggregate {
                    "MIN" => scores[k] = if seen[k] { scores[k].min(w) } else { w },
                    "MAX" => scores[k] = if seen[k] { scores[k].max(w) } else { w },
                    _ => scores[k] += w,
                }
                seen[k] = true;
            }
        }
        if aggregate == "AVERAGE" && !trees.is_empty() {
            scores.iter_mut().for_each(|v| *v /= trees.len() as f32);
        }
        for (k, v) in scores.iter_mut().enumerate() {
            *v += base.get(k).copied().unwrap_or(0.0);
        }
    }
    out
}

/// The label tensor for the best class of each row.
fn labels(node: &Node, scores: &[f32], n: usize, width: usize) -> Tensor {
    let best: Vec<usize> = (0..n)
        .map(|r| {
            let row = &scores[r * width..(r + 1) * width];
            row.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
        })
        .collect();
    if let Some(s) = node.strs("classlabels_strings").filter(|s| !s.is_empty()) {
        return Tensor::strings(vec![n], best.iter().map(|&i| s.get(i).cloned().unwrap_or_default()).collect());
    }
    let ints = node.ints("classlabels_int64s").unwrap_or_default();
    Tensor::new(vec![n], best.iter().map(|&i| ints.get(i).copied().unwrap_or(i as i64) as f32).collect())
}

fn class_count(node: &Node) -> usize {
    node.strs("classlabels_strings").filter(|s| !s.is_empty()).map(|s| s.len()).or_else(|| node.ints("classlabels_int64s").map(|v| v.len())).unwrap_or(0)
}

/// Two classes scored in one column: expand to [1 - p, p] (or [-s, s] before a transform).
fn binary(scores: Vec<f32>, n: usize, how: &str) -> Vec<f32> {
    let mut out = Vec::with_capacity(2 * n);
    for &s in scores.iter().take(n) {
        match how {
            "LOGISTIC" => {
                let p = sigmoid(s);
                out.extend([1.0 - p, p]);
            }
            "NONE" | "" => out.extend([1.0 - s, s]),
            _ => {
                let mut row = [-s, s];
                post(&mut row, how);
                out.extend(row);
            }
        }
    }
    out
}

pub fn eval(node: &Node, ins: &[Option<&Tensor>]) -> Result<Option<Vec<Tensor>>> {
    let x = || ops::input(ins, 0, node);
    let how = node.str("post_transform").unwrap_or("NONE").to_string();
    match node.op.as_str() {
        "TreeEnsembleRegressor" => {
            let x = x()?;
            let width = node.int("n_targets", 1).max(1) as usize;
            let t = trees(node, "target")?;
            let base = node.floats("base_values").unwrap_or_default();
            let mut y = ensemble(x, &t, width, node.str("aggregate_function").unwrap_or("SUM"), &base);
            let n = rows(x).0;
            for r in 0..n {
                post(&mut y[r * width..(r + 1) * width], &how);
            }
            Ok(Some(vec![Tensor::new(vec![n, width], y)]))
        }
        "TreeEnsembleClassifier" => {
            let x = x()?;
            let classes = class_count(node).max(1);
            let t = trees(node, "class")?;
            let ids: Vec<i64> = node.ints("class_ids").unwrap_or_default();
            let single = classes == 2 && ids.iter().all(|&i| i == ids.first().copied().unwrap_or(0));
            let base = node.floats("base_values").unwrap_or_default();
            let n = rows(x).0;
            let scores = if single {
                // Leaf weights all go to one class: one column of scores.
                let mut tt = t.clone();
                tt.iter_mut().for_each(|tr| tr.leaf.iter_mut().for_each(|l| l.iter_mut().for_each(|e| e.0 = 0)));
                let raw = ensemble(x, &tt, 1, "SUM", &base[..base.len().min(1)]);
                binary(raw, n, &how)
            } else {
                let mut s = ensemble(x, &t, classes, "SUM", &base);
                for r in 0..n {
                    post(&mut s[r * classes..(r + 1) * classes], &how);
                }
                s
            };
            Ok(Some(vec![labels(node, &scores, n, classes), Tensor::new(vec![n, classes], scores)]))
        }
        "LinearRegressor" => {
            let x = x()?;
            let (n, f) = rows(x);
            let targets = node.int("targets", 1).max(1) as usize;
            let coef = node.floats("coefficients").unwrap_or_default();
            let icp = node.floats("intercepts").unwrap_or_default();
            if coef.len() != targets * f {
                bail!("{}: {} coefficients for {targets} targets of {f} features", node.name, coef.len());
            }
            let mut y = vec![0f32; n * targets];
            for r in 0..n {
                for t in 0..targets {
                    let dot: f64 = (0..f).map(|j| coef[t * f + j] as f64 * x.data[r * f + j] as f64).sum();
                    y[r * targets + t] = dot as f32 + icp.get(t).copied().unwrap_or(0.0);
                }
                post(&mut y[r * targets..(r + 1) * targets], &how);
            }
            Ok(Some(vec![Tensor::new(vec![n, targets], y)]))
        }
        "LinearClassifier" => {
            let x = x()?;
            let (n, f) = rows(x);
            let coef = node.floats("coefficients").unwrap_or_default();
            let icp = node.floats("intercepts").unwrap_or_default();
            let rows_c = coef.len() / f.max(1);
            if rows_c == 0 || rows_c * f != coef.len() {
                bail!("{}: coefficients do not match {f} features", node.name);
            }
            let mut s = vec![0f32; n * rows_c];
            for r in 0..n {
                for c in 0..rows_c {
                    let dot: f64 = (0..f).map(|j| coef[c * f + j] as f64 * x.data[r * f + j] as f64).sum();
                    s[r * rows_c + c] = dot as f32 + icp.get(c).copied().unwrap_or(0.0);
                }
            }
            let classes = class_count(node).max(rows_c);
            let scores = if rows_c == 1 && classes == 2 {
                binary(s, n, &how)
            } else {
                for r in 0..n {
                    post(&mut s[r * rows_c..(r + 1) * rows_c], &how);
                }
                s
            };
            let width = scores.len() / n.max(1);
            Ok(Some(vec![labels(node, &scores, n, width), Tensor::new(vec![n, width], scores)]))
        }
        "Scaler" => {
            let x = x()?;
            let (_, f) = rows(x);
            let off = node.floats("offset").unwrap_or_default();
            let sc = node.floats("scale").unwrap_or_default();
            let pick = |v: &[f32], j: usize, d: f32| if v.len() == 1 { v[0] } else { v.get(j).copied().unwrap_or(d) };
            let data = x.data.iter().enumerate().map(|(i, &v)| (v - pick(&off, i % f.max(1), 0.0)) * pick(&sc, i % f.max(1), 1.0)).collect();
            Ok(Some(vec![Tensor::new(x.shape.clone(), data)]))
        }
        "Normalizer" => {
            let x = x()?;
            let (n, f) = rows(x);
            let mut data = x.data.clone();
            for r in 0..n {
                let row = &mut data[r * f..(r + 1) * f];
                let norm = match node.str("norm").unwrap_or("MAX") {
                    "L1" => row.iter().map(|v| v.abs()).sum::<f32>(),
                    "L2" => row.iter().map(|v| v * v).sum::<f32>().sqrt(),
                    _ => row.iter().map(|v| v.abs()).fold(0.0, f32::max),
                };
                if norm > 0.0 {
                    row.iter_mut().for_each(|v| *v /= norm);
                }
            }
            Ok(Some(vec![Tensor::new(x.shape.clone(), data)]))
        }
        "SVMRegressor" | "SVMClassifier" => svm(node, x()?, &how).map(Some),
        "CatBoostPreprocess" => catboost_preprocess(node, ins).map(Some),
        "ZipMap" => Ok(Some(vec![x()?.clone()])),
        "ArrayFeatureExtractor" => {
            // Pick columns of the last axis: X[..., Y].
            let x = x()?;
            let idx = ops::input(ins, 1, node)?.ints();
            let width = *x.shape.last().unwrap_or(&1);
            if width == 0 {
                bail!("ArrayFeatureExtractor on an empty axis");
            }
            let mut cols = Vec::with_capacity(idx.len());
            for &i in &idx {
                let i = if i < 0 { i + width as i64 } else { i };
                if i < 0 || i as usize >= width {
                    bail!("ArrayFeatureExtractor index {i} outside {width} columns");
                }
                cols.push(i as usize);
            }
            let rows = x.data.len() / width;
            let data: Vec<f32> = (0..rows).flat_map(|r| cols.iter().map(move |&c| (r, c))).map(|(r, c)| x.data[r * width + c]).collect();
            let mut shape = x.shape.clone();
            if shape.is_empty() {
                shape.push(1);
            }
            if let Some(last) = shape.last_mut() {
                *last = cols.len();
            }
            Ok(Some(vec![Tensor::new(shape, data)]))
        }
        _ => Ok(None),
    }
}

fn kernel(kind: &str, p: &[f32], a: &[f32], b: &[f32]) -> f32 {
    let (gamma, coef0, degree) = (p.first().copied().unwrap_or(0.0), p.get(1).copied().unwrap_or(0.0), p.get(2).copied().unwrap_or(3.0));
    let dot = || a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum::<f64>() as f32;
    match kind {
        "RBF" => (-gamma * a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()).exp(),
        "POLY" => (gamma * dot() + coef0).powf(degree),
        "SIGMOID" => (gamma * dot() + coef0).tanh(),
        _ => dot(),
    }
}

/// Support vector machines (one-vs-one for classifiers, as libsvm and scikit-learn).
/// Class probabilities from one-vs-one decision values: libsvm's `sigmoid_predict` per pair and
/// `multiclass_probability` (Wu, Lin and Weng's coupling), as scikit-learn's `predict_proba`.
fn platt(dec: &[f32], a: &[f32], b: &[f32], k: usize) -> Vec<f32> {
    let mut r = vec![vec![0f64; k]; k];
    let mut p = 0;
    for i in 0..k {
        for j in i + 1..k {
            let f = dec[p] as f64 * a[p] as f64 + b[p] as f64;
            let s = if f >= 0.0 { (-f).exp() / (1.0 + (-f).exp()) } else { 1.0 / (1.0 + f.exp()) };
            let s = s.clamp(1e-7, 1.0 - 1e-7);
            r[i][j] = s;
            r[j][i] = 1.0 - s;
            p += 1;
        }
    }
    // Run libsvm's multiclass_probability iterative solver for all k >= 2 (including k == 2,
    // matching libsvm's svm_predict_probability stopping threshold 0.005 / k).
    let mut q = vec![vec![0f64; k]; k];
    for t in 0..k {
        for j in 0..k {
            if j != t {
                q[t][t] += r[j][t] * r[j][t];
                q[t][j] = -r[j][t] * r[t][j];
            }
        }
    }
    let mut pr = vec![1.0 / k as f64; k];
    let mut qp = vec![0f64; k];
    for _ in 0..100.max(k) {
        let mut pqp = 0.0;
        for t in 0..k {
            qp[t] = (0..k).map(|j| q[t][j] * pr[j]).sum();
            pqp += pr[t] * qp[t];
        }
        let max_err = qp.iter().map(|&v| (v - pqp).abs()).fold(0.0, f64::max);
        if max_err < 0.005 / k as f64 {
            break;
        }
        for t in 0..k {
            if q[t][t] == 0.0 {
                continue;
            }
            let diff = (-qp[t] + pqp) / q[t][t];
            pr[t] += diff;
            pqp = (pqp + diff * (diff * q[t][t] + 2.0 * qp[t])) / (1.0 + diff) / (1.0 + diff);
            for j in 0..k {
                qp[j] = (qp[j] + diff * q[t][j]) / (1.0 + diff);
                pr[j] /= 1.0 + diff;
            }
        }
    }
    pr.into_iter().map(|v| v as f32).collect()
}

fn svm(node: &Node, x: &Tensor, how: &str) -> Result<Vec<Tensor>> {
    let (n, f) = rows(x);
    let kind = node.str("kernel_type").unwrap_or("LINEAR").to_string();
    let params = node.floats("kernel_params").unwrap_or_default();
    let sv = node.floats("support_vectors").unwrap_or_default();
    let coef = node.floats("coefficients").unwrap_or_default();
    let rho = node.floats("rho").unwrap_or_default();
    let nsv = sv.len() / f.max(1);
    if nsv * f != sv.len() {
        bail!("{}: support vectors do not match {f} features", node.name);
    }
    let kvals = |r: usize| -> Vec<f32> { (0..nsv).map(|s| kernel(&kind, &params, &x.data[r * f..(r + 1) * f], &sv[s * f..(s + 1) * f])).collect() };
    if node.op == "SVMRegressor" {
        let mut y = Vec::with_capacity(n);
        for r in 0..n {
            let k = kvals(r);
            y.push(k.iter().zip(&coef).map(|(a, b)| a * b).sum::<f32>() + rho.first().copied().unwrap_or(0.0));
        }
        return Ok(vec![Tensor::new(vec![n, 1], y)]);
    }
    let per: Vec<usize> = node.ints("vectors_per_class").unwrap_or_default().into_iter().map(|v| v.max(0) as usize).collect();
    let classes = per.len();
    if classes < 2 || per.iter().sum::<usize>() != nsv {
        bail!("{}: vectors_per_class does not match the support vectors", node.name);
    }
    let starts: Vec<usize> = per.iter().scan(0, |a, &p| {
        let s = *a;
        *a += p;
        Some(s)
    }).collect();
    let pairs = classes * (classes - 1) / 2;
    let prob_a = node.floats("prob_a").unwrap_or_default();
    let prob_b = node.floats("prob_b").unwrap_or_default();
    if !prob_a.is_empty() && (prob_a.len() != pairs || prob_b.len() != pairs) {
        bail!("{}: prob_a/prob_b need one value per class pair", node.name);
    }
    let mut scores = Vec::with_capacity(n * classes);
    let mut all_votes = Vec::with_capacity(n * classes);
    let mut decisions = Vec::new();
    for r in 0..n {
        let k = kvals(r);
        let mut votes = vec![0f32; classes];
        let mut idx = 0;
        let mut dec = Vec::with_capacity(pairs);
        for i in 0..classes {
            for j in i + 1..classes {
                // libsvm layout: coefficients[(j-1)*nsv + sv of class i], coefficients[i*nsv + sv of class j]
                let mut s = 0.0;
                for (m, kv) in k.iter().enumerate().skip(starts[i]).take(per[i]) {
                    s += coef.get((j - 1) * nsv + m).copied().unwrap_or(0.0) * kv;
                }
                for (m, kv) in k.iter().enumerate().skip(starts[j]).take(per[j]) {
                    s += coef.get(i * nsv + m).copied().unwrap_or(0.0) * kv;
                }
                s += rho.get(idx).copied().unwrap_or(0.0);
                if s > 0.0 { votes[i] += 1.0 } else { votes[j] += 1.0 }
                dec.push(s);
                idx += 1;
            }
        }
        all_votes.extend(votes);
        if !prob_a.is_empty() {
            // Platt scaling (libsvm's sigmoid_predict), then libsvm's multiclass coupling.
            let mut sc = platt(&dec, &prob_a, &prob_b, classes);
            if how != "NONE" {
                post(&mut sc, how);
            }
            scores.extend(sc);
            decisions.extend(dec);
            continue;
        }
        // onnxruntime's scores without probabilities: [-s, s] for two classes, else the
        // one-vs-one decision values (converters build one-vs-rest scores from them).
        let mut sc = if classes == 2 { vec![-dec[0], dec[0]] } else { dec.clone() };
        if how != "NONE" {
            post(&mut sc, how);
        }
        scores.extend(sc);
        decisions.extend(dec);
    }
    let lab = labels(node, &all_votes, n, classes);
    let width = if !prob_a.is_empty() { classes } else if classes == 2 { 2 } else { pairs };
    Ok(vec![lab, Tensor::new(vec![n, width], scores), Tensor::new(vec![n, pairs], decisions)])
}

/// Google CityHash64 v1.0.3 (matching CatBoost / Yandex `util/digest/city.cpp`).
fn cityhash64_v103(s: &[u8]) -> u64 {
    const K0: u64 = 0xc3a5c85c97cb3127;
    const K1: u64 = 0xb492b66fbe98f273;
    const K2: u64 = 0x9ae16a3b2f90404f;
    const K3: u64 = 0xc949d7c7509e6557;
    let fetch64 = |off: usize| u64::from_le_bytes(s[off..off + 8].try_into().unwrap());
    let fetch32 = |off: usize| u32::from_le_bytes(s[off..off + 4].try_into().unwrap()) as u64;
    let shift_mix = |v: u64| v ^ (v >> 47);
    let hash16 = |u: u64, v: u64| -> u64 {
        const KMUL: u64 = 0x9ddfea08eb382d69;
        let mut a = (u ^ v).wrapping_mul(KMUL);
        a ^= a >> 47;
        let mut b = (v ^ a).wrapping_mul(KMUL);
        b ^= b >> 47;
        b.wrapping_mul(KMUL)
    };
    let weak32 = |off: usize, mut a: u64, mut b: u64| -> (u64, u64) {
        let (w, x, y, z) = (fetch64(off), fetch64(off + 8), fetch64(off + 16), fetch64(off + 24));
        a = a.wrapping_add(w);
        b = b.wrapping_add(a).wrapping_add(z).rotate_right(21);
        let c = a;
        a = a.wrapping_add(x).wrapping_add(y);
        b = b.wrapping_add(a.rotate_right(44));
        (a.wrapping_add(z), b.wrapping_add(c))
    };
    let n = s.len();
    if n <= 16 {
        if n > 8 {
            let a = fetch64(0);
            let b = fetch64(n - 8);
            return hash16(a, b.wrapping_add(n as u64).rotate_right(n as u32)) ^ b;
        }
        if n >= 4 {
            let a = fetch32(0);
            return hash16((n as u64).wrapping_add(a << 3), fetch32(n - 4));
        }
        if n > 0 {
            let y = (s[0] as u64) + ((s[n >> 1] as u64) << 8);
            let z = (n as u64) + ((s[n - 1] as u64) << 2);
            return shift_mix(y.wrapping_mul(K2) ^ z.wrapping_mul(K3)).wrapping_mul(K2);
        }
        return K2;
    }
    if n <= 32 {
        let a = fetch64(0).wrapping_mul(K1);
        let b = fetch64(8);
        let c = fetch64(n - 8).wrapping_mul(K2);
        let d = fetch64(n - 16).wrapping_mul(K0);
        return hash16(
            a.wrapping_sub(b).rotate_right(43).wrapping_add(c.rotate_right(30)).wrapping_add(d),
            a.wrapping_add((b ^ K3).rotate_right(20)).wrapping_sub(c).wrapping_add(n as u64),
        );
    }
    if n <= 64 {
        let mut z = fetch64(24);
        let mut a = fetch64(0).wrapping_add((n as u64).wrapping_add(fetch64(n - 16)).wrapping_mul(K0));
        let mut b = a.wrapping_add(z).rotate_right(52);
        let mut c = a.rotate_right(37);
        a = a.wrapping_add(fetch64(8));
        c = c.wrapping_add(a.rotate_right(7));
        a = a.wrapping_add(fetch64(16));
        let vf = a.wrapping_add(z);
        let vs = b.wrapping_add(a.rotate_right(31)).wrapping_add(c);
        a = fetch64(16).wrapping_add(fetch64(n - 32));
        z = fetch64(n - 8);
        b = a.wrapping_add(z).rotate_right(52);
        c = a.rotate_right(37);
        a = a.wrapping_add(fetch64(n - 24));
        c = c.wrapping_add(a.rotate_right(7));
        a = a.wrapping_add(fetch64(n - 16));
        let wf = a.wrapping_add(z);
        let ws = b.wrapping_add(a.rotate_right(31)).wrapping_add(c);
        let r = shift_mix(vf.wrapping_add(ws).wrapping_mul(K2).wrapping_add(wf.wrapping_add(vs).wrapping_mul(K0)));
        return shift_mix(r.wrapping_mul(K0).wrapping_add(vs)).wrapping_mul(K2);
    }
    let mut x = fetch64(0);
    let mut y = fetch64(n - 16) ^ K1;
    let mut z = fetch64(n - 56) ^ K0;
    let mut v = weak32(n - 64, n as u64, y);
    let mut w = weak32(n - 32, (n as u64).wrapping_mul(K1), K0);
    z = z.wrapping_add(shift_mix(v.1).wrapping_mul(K1));
    x = z.wrapping_add(x).rotate_right(39).wrapping_mul(K1);
    y = y.rotate_right(33).wrapping_mul(K1);
    let mut off = 0usize;
    let mut rem = (n - 1) & !63;
    loop {
        x = x.wrapping_add(y).wrapping_add(v.0).wrapping_add(fetch64(off + 16)).rotate_right(37).wrapping_mul(K1);
        y = y.wrapping_add(v.1).wrapping_add(fetch64(off + 48)).rotate_right(42).wrapping_mul(K1);
        x ^= w.1;
        y ^= v.0;
        z = (z ^ w.0).rotate_right(33);
        v = weak32(off, v.1.wrapping_mul(K1), x.wrapping_add(w.0));
        w = weak32(off + 32, z.wrapping_add(w.1), y);
        std::mem::swap(&mut z, &mut x);
        off += 64;
        rem -= 64;
        if rem == 0 {
            break;
        }
    }
    hash16(
        hash16(v.0, w.0).wrapping_add(shift_mix(y).wrapping_mul(K1)).wrapping_add(z),
        hash16(v.1, w.1).wrapping_add(x),
    )
}

#[inline]
fn calc_cb_hash(a: u64, b: u64) -> u64 {
    const MAGIC_MULT: u64 = 0x4906_ba49_4954_cb65;
    MAGIC_MULT.wrapping_mul(a.wrapping_add(MAGIC_MULT.wrapping_mul(b)))
}

struct CbCtrTable {
    counter_denom: f64,
    target_classes: usize,
    map: std::collections::HashMap<u64, usize>,
    values: Vec<i64>,
    mean_sums: Vec<f64>,
}

struct CbCtrSpec {
    table_idx: usize,
    ctr_type: i64,
    target_border_idx: usize,
    prior_num: f64,
    prior_denom: f64,
    shift: f64,
    scale: f64,
    cats: Vec<usize>,
    floats: Vec<(usize, f32)>,
    one_hots: Vec<(usize, i32)>,
}

/// MurmurHash64A (seed 0) matching CatBoost's `MMapDictionary` token & n-gram hashing.
fn murmurhash64a(data: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4a7935bd1e995;
    const R: u32 = 47;
    let mut h = seed ^ (data.len() as u64).wrapping_mul(M);
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let mut k = u64::from_le_bytes(c.try_into().unwrap());
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h ^= k;
        h = h.wrapping_mul(M);
    }
    let rem = chunks.remainder();
    for (i, &b) in rem.iter().enumerate().rev() {
        h ^= (b as u64) << (8 * i);
    }
    if !rem.is_empty() {
        h = h.wrapping_mul(M);
    }
    h ^= h >> R;
    h = h.wrapping_mul(M);
    h ^= h >> R;
    h
}

struct CbTextTokenizer {
    lowercasing: bool,
    separator_type: u32,
    delimiter: String,
    split_by_set: bool,
    skip_empty: bool,
    number_process_policy: u32,
    number_token: String,
}

impl CbTextTokenizer {
    fn tokenize(&self, text: &str) -> Vec<String> {
        let owned;
        let s = if self.lowercasing {
            owned = text.to_lowercase();
            owned.as_str()
        } else {
            text
        };
        let mut raw: Vec<String> = Vec::new();
        if self.separator_type == 1 {
            // BySense: contiguous alphanumeric runs and individual punctuation runs, skipping whitespace.
            let mut cur = String::new();
            let mut cur_alnum: Option<bool> = None;
            for ch in s.chars() {
                if ch.is_whitespace() {
                    if !cur.is_empty() {
                        raw.push(std::mem::take(&mut cur));
                        cur_alnum = None;
                    }
                } else {
                    let is_a = ch.is_alphanumeric();
                    if cur_alnum.is_some_and(|prev| prev != is_a) && !cur.is_empty() {
                        raw.push(std::mem::take(&mut cur));
                    }
                    cur.push(ch);
                    cur_alnum = Some(is_a);
                }
            }
            if !cur.is_empty() {
                raw.push(cur);
            }
        } else if self.split_by_set && !self.delimiter.is_empty() {
            let delims: Vec<char> = self.delimiter.chars().collect();
            for part in s.split(|c| delims.contains(&c)) {
                if !part.is_empty() || !self.skip_empty {
                    raw.push(part.to_string());
                }
            }
        } else if !self.delimiter.is_empty() {
            for part in s.split(&self.delimiter) {
                if !part.is_empty() || !self.skip_empty {
                    raw.push(part.to_string());
                }
            }
        } else if !s.is_empty() || !self.skip_empty {
            raw.push(s.to_string());
        }
        // Apply NumberProcessPolicy: 0 = LeaveAsIs, 1 = Skip, 2 = Replace.
        if self.number_process_policy == 0 {
            return raw;
        }
        let mut out = Vec::with_capacity(raw.len());
        for t in raw {
            let is_num = !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
            if is_num {
                if self.number_process_policy == 2 && !self.number_token.is_empty() {
                    out.push(self.number_token.clone());
                }
            } else {
                out.push(t);
            }
        }
        out
    }
}

struct CbTextDict {
    gram_order: usize,
    skip_step: usize,
    unigrams: std::collections::HashMap<u64, u32>,
    ngrams: std::collections::HashMap<u64, u32>,
}

impl CbTextDict {
    fn encode(&self, tokens: &[String]) -> Vec<u32> {
        if self.gram_order <= 1 {
            let mut ids = Vec::with_capacity(tokens.len());
            for t in tokens {
                if let Some(&id) = self.unigrams.get(&murmurhash64a(t.as_bytes(), 0)) {
                    ids.push(id);
                }
            }
            return ids;
        }
        let uids: Vec<u32> = tokens
            .iter()
            .map(|t| self.unigrams.get(&murmurhash64a(t.as_bytes(), 0)).copied().unwrap_or(u32::MAX))
            .collect();
        let ng = self.gram_order;
        let stride = self.skip_step + 1;
        let mut ids = Vec::new();
        let mut packed = Vec::with_capacity(ng * 4);
        let max_start = uids.len().saturating_sub((ng - 1).saturating_mul(stride));
        for start in 0..max_start {
            packed.clear();
            let mut ok = true;
            for k in 0..ng {
                let uid = uids[start + k * stride];
                if uid == u32::MAX {
                    ok = false;
                    break;
                }
                packed.extend_from_slice(&uid.to_le_bytes());
            }
            if ok {
                if let Some(&id) = self.ngrams.get(&murmurhash64a(&packed, 0)) {
                    ids.push(id);
                }
            }
        }
        ids
    }
}

enum CbTextCalcerKind {
    Bow,
    NaiveBayes {
        num_classes: usize,
        class_prior: f64,
        token_prior: f64,
        num_seen_tokens: f64,
        class_docs: Vec<f64>,
        class_total_tokens: Vec<f64>,
        freqs: Vec<std::collections::HashMap<u32, u32>>,
    },
    Bm25 {
        num_classes: usize,
        k: f64,
        b: f64,
        prior: f64,
        total_tokens: f64,
        class_total_tokens: Vec<f64>,
        freqs: Vec<std::collections::HashMap<u32, u32>>,
    },
}

struct CbTextCalcer {
    tok_idx: usize,
    dict_idx: usize,
    active: Vec<u32>,
    kind: CbTextCalcerKind,
}

enum CbEmbedCalcerKind {
    Lda {
        dim: usize,
        proj_dim: usize,
        proj: Vec<f32>,
    },
    Knn {
        dim: usize,
        k: usize,
        is_classification: bool,
        targets_cls: Vec<u32>,
        targets_reg: Vec<f32>,
        vecs: Vec<f32>,
    },
}

struct CbEmbedCalcer {
    active: Vec<u32>,
    kind: CbEmbedCalcerKind,
}

struct CbEstimatedSpec {
    source_type: u8,
    source_idx: usize,
    calcer_idx: usize,
    local_idx: usize,
}

fn parse_freq_maps(obj: &modeldive_core::Json) -> Vec<std::collections::HashMap<u32, u32>> {
    use modeldive_core::Json;
    let ks = obj.get("freq_keys").and_then(Json::as_array).unwrap_or(&[]);
    let vs = obj.get("freq_vals").and_then(Json::as_array).unwrap_or(&[]);
    ks.iter()
        .zip(vs)
        .map(|(karr, varr)| {
            let ka = karr.as_array().unwrap_or(&[]);
            let va = varr.as_array().unwrap_or(&[]);
            let mut m = std::collections::HashMap::with_capacity(ka.len());
            for (k, v) in ka.iter().zip(va) {
                if let (Some(ki), Some(vi)) = (k.as_i64(), v.as_i64()) {
                    m.insert(ki as u32, vi as u32);
                }
            }
            m
        })
        .collect()
}

/// CatBoost categorical feature hashing (CityHash64 v1.0.3), one-hot matching, CTR lookup,
/// text estimated features (BoW, NaiveBayes, BM25), and embedding estimated features (LDA, KNN).
/// Emits `[N, n_floats + n_onehots + n_ctrs + n_estimated]` for the downstream `TreeEnsemble*` node.
fn catboost_preprocess(node: &Node, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    use modeldive_core::Json;
    let float_flats: Vec<usize> = node.ints("float_flat_indices").unwrap_or_default().into_iter().map(|v| v.max(0) as usize).collect();
    let float_nan_true: Vec<bool> = node.ints("float_nan_as_true").unwrap_or_default().into_iter().map(|v| v != 0).collect();
    let cat_flats: Vec<usize> = node.ints("cat_flat_indices").unwrap_or_default().into_iter().map(|v| v.max(0) as usize).collect();
    let text_flats: Vec<usize> = node.ints("text_flat_indices").unwrap_or_default().into_iter().map(|v| v.max(0) as usize).collect();
    let emb_dims: Vec<usize> = node.ints("embedding_dims").unwrap_or_default().into_iter().map(|v| v.max(0) as usize).collect();
    let total_flat = node.int("total_flat_cols", 0).max(0) as usize;
    let oh_cats: Vec<usize> = node.ints("onehot_cat_indices").unwrap_or_default().into_iter().map(|v| v.max(0) as usize).collect();
    let oh_vals: Vec<i32> = node.ints("onehot_values").unwrap_or_default().into_iter().map(|v| v as i32).collect();
    let n_floats = float_flats.len();
    let n_cats = cat_flats.len();
    let n_texts = text_flats.len();
    let n_embs = emb_dims.len();
    let total_emb_dim: usize = emb_dims.iter().sum();
    let n_oh = oh_cats.len().min(oh_vals.len());

    let mut tables = Vec::new();
    for tb in node.attrs.get("ctr_tables").and_then(Json::as_array).unwrap_or(&[]) {
        let counter_denom = tb.get("counter_denominator").and_then(Json::as_i64).unwrap_or(0) as f64;
        let target_classes = tb.get("target_classes_count").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        let keys = tb.get("keys").and_then(Json::as_array).unwrap_or(&[]);
        let mut map = std::collections::HashMap::with_capacity(keys.len());
        for (i, kv) in keys.iter().enumerate() {
            if let Some(k) = kv.as_i64() {
                map.insert(k as u64, i);
            }
        }
        let values: Vec<i64> = tb.get("values").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect();
        let mean_sums: Vec<f64> = tb.get("mean_sums").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
        tables.push(CbCtrTable { counter_denom, target_classes, map, values, mean_sums });
    }

    let mut specs = Vec::new();
    for sp in node.attrs.get("ctr_specs").and_then(Json::as_array).unwrap_or(&[]) {
        let cats: Vec<usize> = sp.get("cats").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v.max(0) as usize).collect();
        let fi: Vec<usize> = sp.get("float_indices").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v.max(0) as usize).collect();
        let fb: Vec<f32> = sp.get("float_borders").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
        let oi: Vec<usize> = sp.get("oh_cat_indices").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v.max(0) as usize).collect();
        let ov: Vec<i32> = sp.get("oh_values").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as i32).collect();
        specs.push(CbCtrSpec {
            table_idx: sp.get("table_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            ctr_type: sp.get("ctr_type").and_then(Json::as_i64).unwrap_or(0),
            target_border_idx: sp.get("target_border_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            prior_num: sp.get("prior_num").and_then(Json::as_f64).unwrap_or(0.0),
            prior_denom: sp.get("prior_denom").and_then(Json::as_f64).unwrap_or(1.0),
            shift: sp.get("shift").and_then(Json::as_f64).unwrap_or(0.0),
            scale: sp.get("scale").and_then(Json::as_f64).unwrap_or(1.0),
            cats,
            floats: fi.into_iter().zip(fb).collect(),
            one_hots: oi.into_iter().zip(ov).collect(),
        });
    }

    // Parse text tokenizers, dictionaries, text calcers, embedding calcers, and estimated specs.
    let mut tokenizers = Vec::new();
    for tk in node.attrs.get("text_tokenizers").and_then(Json::as_array).unwrap_or(&[]) {
        tokenizers.push(CbTextTokenizer {
            lowercasing: tk.get("lowercasing").and_then(Json::as_i64).unwrap_or(0) != 0,
            separator_type: tk.get("separator_type").and_then(Json::as_i64).unwrap_or(0).max(0) as u32,
            delimiter: tk.get("delimiter").and_then(Json::as_str).unwrap_or(" ").to_string(),
            split_by_set: tk.get("split_by_set").and_then(Json::as_i64).unwrap_or(0) != 0,
            skip_empty: tk.get("skip_empty").and_then(Json::as_i64).unwrap_or(1) != 0,
            number_process_policy: tk.get("number_process_policy").and_then(Json::as_i64).unwrap_or(0).max(0) as u32,
            number_token: tk.get("number_token").and_then(Json::as_str).unwrap_or("").to_string(),
        });
    }
    let mut dicts = Vec::new();
    for d in node.attrs.get("text_dicts").and_then(Json::as_array).unwrap_or(&[]) {
        let mut unigrams = std::collections::HashMap::new();
        let uk = d.get("uni_keys").and_then(Json::as_array).unwrap_or(&[]);
        let uv = d.get("uni_vals").and_then(Json::as_array).unwrap_or(&[]);
        for (k, v) in uk.iter().zip(uv) {
            if let (Some(ki), Some(vi)) = (k.as_i64(), v.as_i64()) {
                unigrams.insert(ki as u64, vi as u32);
            }
        }
        let mut ngrams = std::collections::HashMap::new();
        let nk = d.get("ng_keys").and_then(Json::as_array).unwrap_or(&[]);
        let nv = d.get("ng_vals").and_then(Json::as_array).unwrap_or(&[]);
        for (k, v) in nk.iter().zip(nv) {
            if let (Some(ki), Some(vi)) = (k.as_i64(), v.as_i64()) {
                ngrams.insert(ki as u64, vi as u32);
            }
        }
        dicts.push(CbTextDict {
            gram_order: d.get("gram_order").and_then(Json::as_i64).unwrap_or(1).max(1) as usize,
            skip_step: d.get("skip_step").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            unigrams,
            ngrams,
        });
    }
    let mut tcalcers = Vec::new();
    for c in node.attrs.get("text_calcers").and_then(Json::as_array).unwrap_or(&[]) {
        let tok_idx = c.get("tok_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        let dict_idx = c.get("dict_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        let active: Vec<u32> = c.get("active").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
        let kind = match c.get("kind").and_then(Json::as_str).unwrap_or("bow") {
            "nb" => CbTextCalcerKind::NaiveBayes {
                num_classes: c.get("num_classes").and_then(Json::as_i64).unwrap_or(2).max(1) as usize,
                class_prior: c.get("class_prior").and_then(Json::as_f64).unwrap_or(0.5),
                token_prior: c.get("token_prior").and_then(Json::as_f64).unwrap_or(0.5),
                num_seen_tokens: c.get("num_seen_tokens").and_then(Json::as_i64).unwrap_or(0).max(0) as f64,
                class_docs: c.get("class_docs").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as f64).collect(),
                class_total_tokens: c.get("class_total_tokens").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u64 as f64).collect(),
                freqs: parse_freq_maps(c),
            },
            "bm25" => CbTextCalcerKind::Bm25 {
                num_classes: c.get("num_classes").and_then(Json::as_i64).unwrap_or(2).max(1) as usize,
                k: c.get("k").and_then(Json::as_f64).unwrap_or(1.5),
                b: c.get("b").and_then(Json::as_f64).unwrap_or(0.75),
                prior: c.get("prior").and_then(Json::as_f64).unwrap_or(1e-3),
                total_tokens: c.get("total_tokens").and_then(Json::as_i64).unwrap_or(0).max(0) as u64 as f64,
                class_total_tokens: c.get("class_total_tokens").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u64 as f64).collect(),
                freqs: parse_freq_maps(c),
            },
            _ => CbTextCalcerKind::Bow,
        };
        tcalcers.push(CbTextCalcer { tok_idx, dict_idx, active, kind });
    }
    let mut ecalcers = Vec::new();
    for c in node.attrs.get("embed_calcers").and_then(Json::as_array).unwrap_or(&[]) {
        let active: Vec<u32> = c.get("active").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
        let kind = match c.get("kind").and_then(Json::as_str).unwrap_or("lda") {
            "knn" => CbEmbedCalcerKind::Knn {
                dim: c.get("dim").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
                k: c.get("k").and_then(Json::as_i64).unwrap_or(5).max(1) as usize,
                is_classification: c.get("is_classification").and_then(Json::as_i64).unwrap_or(1) != 0,
                targets_cls: c.get("targets_cls").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect(),
                targets_reg: c.get("targets_reg").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect(),
                vecs: c.get("vecs").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect(),
            },
            _ => CbEmbedCalcerKind::Lda {
                dim: c.get("dim").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
                proj_dim: c.get("proj_dim").and_then(Json::as_i64).unwrap_or(1).max(1) as usize,
                proj: c.get("proj").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect(),
            },
        };
        ecalcers.push(CbEmbedCalcer { active, kind });
    }
    let mut est_specs = Vec::new();
    for e in node.attrs.get("estimated_specs").and_then(Json::as_array).unwrap_or(&[]) {
        est_specs.push(CbEstimatedSpec {
            source_type: e.get("source_type").and_then(Json::as_i64).unwrap_or(0).max(0) as u8,
            source_idx: e.get("source_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            calcer_idx: e.get("calcer_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            local_idx: e.get("local_idx").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
        });
    }

    // Resolve input tensors by `input_kinds` when present, falling back to legacy 1/2-input convention.
    let input_kinds = node.strs("input_kinds").unwrap_or_default();
    let mut float_in: Option<&Tensor> = None;
    let mut cat_in: Option<&Tensor> = None;
    let mut text_in: Option<&Tensor> = None;
    let mut emb_in: Option<&Tensor> = None;
    if !input_kinds.is_empty() {
        for (slot, k) in input_kinds.iter().enumerate() {
            let t = ops::optional(ins, slot);
            match k.as_str() {
                "float" => float_in = t,
                "cat" => cat_in = t,
                "text" => text_in = t,
                "embedding" => emb_in = t,
                _ => {}
            }
        }
    } else if n_floats == 0 {
        cat_in = ops::optional(ins, 0);
    } else {
        float_in = ops::optional(ins, 0);
        cat_in = ops::optional(ins, 1);
    }
    let first_in = float_in.or(cat_in).or(text_in).or(emb_in).ok_or_else(|| modeldive_core::Error::new("CatBoostPreprocess: no input tensor"))?;
    let n = rows(first_in).0;
    let v_width = n_floats + n_oh + specs.len() + est_specs.len();
    let mut out = Vec::with_capacity(n * v_width);
    let mut fvals = vec![0f32; n_floats];
    let mut chashes = vec![0i32; n_cats];
    let mut tvals = vec![String::new(); n_texts];
    let mut evals = vec![0f32; total_emb_dim];
    let mut emb_offsets = Vec::with_capacity(n_embs);
    {
        let mut acc = 0usize;
        for &d in &emb_dims {
            emb_offsets.push(acc);
            acc += d;
        }
    }

    for r in 0..n {
        // Populate float features.
        if n_floats > 0 {
            if let Some(ft) = float_in.filter(|t| t.numel() > 0) {
                let (_, fw) = rows(ft);
                if let Some(ss) = ft.as_strings() {
                    for fi in 0..n_floats {
                        let col = if fw == n_floats { fi } else { float_flats[fi] };
                        fvals[fi] = ss.get(r * fw + col).and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(f32::NAN);
                    }
                } else {
                    for fi in 0..n_floats {
                        let col = if fw == n_floats { fi } else { float_flats[fi] };
                        fvals[fi] = ft.data.get(r * fw + col).copied().unwrap_or(f32::NAN);
                    }
                }
            } else {
                fvals.fill(0.0);
            }
        }
        // Populate categorical hashes.
        if n_cats > 0 {
            if let Some(ct) = cat_in.filter(|t| t.numel() > 0) {
                let (_, cw) = rows(ct);
                if let Some(ss) = ct.as_strings() {
                    for ci in 0..n_cats {
                        let col = if cw == n_cats { ci } else if cw >= total_flat { cat_flats[ci] } else { ci };
                        let s = ss.get(r * cw + col).map(String::as_str).unwrap_or("");
                        chashes[ci] = cityhash64_v103(s.as_bytes()) as i32;
                    }
                } else {
                    for ci in 0..n_cats {
                        let col = if cw == n_cats { ci } else if cw >= total_flat { cat_flats[ci] } else { ci };
                        chashes[ci] = ct.data.get(r * cw + col).copied().unwrap_or(0.0) as i32;
                    }
                }
            } else if let Some(ft) = float_in.filter(|t| t.numel() > 0) {
                // Single-tensor fallback (2D string table or numeric smoke run).
                let (_, fw) = rows(ft);
                if let Some(ss) = ft.as_strings() {
                    for ci in 0..n_cats {
                        let s = ss.get(r * fw + cat_flats[ci]).map(String::as_str).unwrap_or("");
                        chashes[ci] = cityhash64_v103(s.as_bytes()) as i32;
                    }
                } else {
                    for ci in 0..n_cats {
                        chashes[ci] = if fw >= total_flat { ft.data.get(r * fw + cat_flats[ci]).copied().unwrap_or(0.0) as i32 } else { 0 };
                    }
                }
            } else {
                chashes.fill(0);
            }
        }
        // Populate text strings.
        if n_texts > 0 {
            if let Some(tt) = text_in.filter(|t| t.numel() > 0) {
                let (_, tw) = rows(tt);
                if let Some(ss) = tt.as_strings() {
                    for ti in 0..n_texts {
                        let col = if tw == n_texts { ti } else if tw >= total_flat { text_flats[ti] } else { ti };
                        tvals[ti] = ss.get(r * tw + col).cloned().unwrap_or_default();
                    }
                } else {
                    for slot in &mut tvals {
                        slot.clear();
                    }
                }
            } else if let Some(ft) = float_in.and_then(Tensor::as_strings) {
                let (_, fw) = rows(float_in.unwrap());
                for ti in 0..n_texts {
                    tvals[ti] = ft.get(r * fw + text_flats[ti]).cloned().unwrap_or_default();
                }
            } else {
                for slot in &mut tvals {
                    slot.clear();
                }
            }
        }
        // Populate embedding vectors.
        if total_emb_dim > 0 {
            if let Some(et) = emb_in.filter(|t| t.numel() > 0) {
                let (_, ew) = rows(et);
                for j in 0..total_emb_dim {
                    evals[j] = et.data.get(r * ew + j).copied().unwrap_or(0.0);
                }
            } else {
                evals.fill(0.0);
            }
        }

        // 1. Float features
        out.extend_from_slice(&fvals);

        // 2. One-hot indicators
        for slot in 0..n_oh {
            let hit = chashes.get(oh_cats[slot]).copied().unwrap_or(0) == oh_vals[slot];
            out.push(if hit { 1.0 } else { 0.0 });
        }

        // 3. Online CTR features
        for sp in &specs {
            // Canonical CatBoost combination hash order: CatFeatures -> FloatSplits -> OneHotSplits.
            let mut h = 0u64;
            for &ci in &sp.cats {
                let hv = chashes.get(ci).copied().unwrap_or(0);
                h = calc_cb_hash(h, hv as i64 as u64);
            }
            for &(fi, border) in &sp.floats {
                let xv = fvals.get(fi).copied().unwrap_or(f32::NAN);
                let nan_true = float_nan_true.get(fi).copied().unwrap_or(false);
                let bit = if xv.is_nan() { u64::from(nan_true) } else { u64::from(xv > border) };
                h = calc_cb_hash(h, bit);
            }
            for &(ci, expected) in &sp.one_hots {
                let bit = u64::from(chashes.get(ci).copied().unwrap_or(0) == expected);
                h = calc_cb_hash(h, bit);
            }
            let val = if let Some(tb) = tables.get(sp.table_idx) {
                match sp.ctr_type {
                    0 => {
                        let (num, den) = if let Some(&ei) = tb.map.get(&h) {
                            let tcc = tb.target_classes.max(2);
                            let base = ei * tcc;
                            let end = (base + tcc).min(tb.values.len());
                            let slice = &tb.values[base.min(end)..end];
                            let den: f64 = slice.iter().map(|&v| v as f64).sum();
                            let start = (sp.target_border_idx + 1).min(slice.len());
                            let num: f64 = slice[start..].iter().map(|&v| v as f64).sum();
                            (num, den)
                        } else {
                            (0.0, 0.0)
                        };
                        (((num + sp.prior_num) / (den + sp.prior_denom) + sp.shift) * sp.scale) as f32
                    }
                    1 => {
                        let (num, den) = if let Some(&ei) = tb.map.get(&h) {
                            let tcc = tb.target_classes.max(2);
                            let base = ei * tcc;
                            let end = (base + tcc).min(tb.values.len());
                            let slice = &tb.values[base.min(end)..end];
                            let den: f64 = slice.iter().map(|&v| v as f64).sum();
                            let num = slice.get(sp.target_border_idx).copied().unwrap_or(0) as f64;
                            (num, den)
                        } else {
                            (0.0, 0.0)
                        };
                        (((num + sp.prior_num) / (den + sp.prior_denom) + sp.shift) * sp.scale) as f32
                    }
                    2 | 3 => {
                        let (num, den) = if let Some(&ei) = tb.map.get(&h) {
                            (tb.mean_sums.get(ei).copied().unwrap_or(0.0), tb.values.get(ei).copied().unwrap_or(0) as f64)
                        } else {
                            (0.0, 0.0)
                        };
                        (((num + sp.prior_num) / (den + sp.prior_denom) + sp.shift) * sp.scale) as f32
                    }
                    _ => {
                        let cnt = tb.map.get(&h).and_then(|&ei| tb.values.get(ei).copied()).unwrap_or(0) as f64;
                        (((cnt + sp.prior_num) / (tb.counter_denom + sp.prior_denom) + sp.shift) * sp.scale) as f32
                    }
                }
            } else {
                0.0
            };
            out.push(val);
        }

        // 4. Text & embedding estimated features (cached per row across shared calcers/dicts).
        if !est_specs.is_empty() {
            let mut tok_cache: std::collections::HashMap<(usize, usize, usize), Vec<u32>> = std::collections::HashMap::new();
            let mut nb_cache: std::collections::HashMap<(usize, usize), Vec<f32>> = std::collections::HashMap::new();
            let mut knn_cache: std::collections::HashMap<(usize, usize), Vec<usize>> = std::collections::HashMap::new();
            for es in &est_specs {
                let val = if es.source_type == 0 {
                    // Text estimated feature (BoW, NaiveBayes, BM25).
                    if let Some(calc) = tcalcers.get(es.calcer_idx) {
                        let tids = tok_cache.entry((es.source_idx, calc.tok_idx, calc.dict_idx)).or_insert_with(|| {
                            let s = tvals.get(es.source_idx).map(String::as_str).unwrap_or("");
                            let toks = tokenizers.get(calc.tok_idx).map_or_else(
                                || s.split_whitespace().map(str::to_string).collect(),
                                |tk| tk.tokenize(s),
                            );
                            dicts.get(calc.dict_idx).map_or_else(Vec::new, |d| d.encode(&toks))
                        });
                        match &calc.kind {
                            CbTextCalcerKind::Bow => {
                                let target_tok = calc.active.get(es.local_idx).copied().unwrap_or(es.local_idx as u32);
                                if tids.contains(&target_tok) { 1.0 } else { 0.0 }
                            }
                            CbTextCalcerKind::NaiveBayes {
                                num_classes,
                                class_prior,
                                token_prior,
                                num_seen_tokens,
                                class_docs,
                                class_total_tokens,
                                freqs,
                            } => {
                                let probs = nb_cache.entry((es.source_idx, es.calcer_idx)).or_insert_with(|| {
                                    let nc = (*num_classes).max(1);
                                    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
                                    for &tid in tids.iter() {
                                        *counts.entry(tid).or_insert(0) += 1;
                                    }
                                    let tot_docs: f64 = class_docs.iter().sum();
                                    let mut log_p = Vec::with_capacity(nc);
                                    for c in 0..nc {
                                        let cd = class_docs.get(c).copied().unwrap_or(0.0);
                                        let ct = class_total_tokens.get(c).copied().unwrap_or(0.0);
                                        let mut lp = (cd + class_prior).ln() - (tot_docs + nc as f64 * class_prior).ln();
                                        let denom = (ct + num_seen_tokens * token_prior).max(1e-30);
                                        let fmap = freqs.get(c);
                                        for (&tk, &cnt) in &counts {
                                            let tf = fmap.and_then(|m| m.get(&tk)).copied().unwrap_or(0) as f64;
                                            lp += cnt as f64 * ((tf + token_prior).ln() - denom.ln());
                                        }
                                        log_p.push(lp);
                                    }
                                    let mx = log_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                    let exps: Vec<f64> = log_p.iter().map(|&x| (x - mx).exp()).collect();
                                    let s: f64 = exps.iter().sum();
                                    exps.into_iter().map(|x| if s > 0.0 { (x / s) as f32 } else { 0.0 }).collect()
                                });
                                let cls = calc.active.get(es.local_idx).copied().unwrap_or(es.local_idx as u32) as usize;
                                probs.get(cls).copied().unwrap_or(0.0)
                            }
                            CbTextCalcerKind::Bm25 { num_classes, k, b, prior, total_tokens, class_total_tokens, freqs } => {
                                let nc = (*num_classes).max(1);
                                let cls = calc.active.get(es.local_idx).copied().unwrap_or(es.local_idx as u32) as usize;
                                let sum_ctot: f64 = class_total_tokens.iter().sum();
                                let avg_len = if *total_tokens > 0.0 {
                                    *total_tokens / nc as f64
                                } else if sum_ctot > 0.0 {
                                    sum_ctot / nc as f64
                                } else {
                                    1.0
                                };
                                let ct = class_total_tokens.get(cls).copied().unwrap_or(0.0);
                                let bc = (1.0 - b) + b * (ct / avg_len);
                                let mut uniq = tids.clone();
                                uniq.sort_unstable();
                                uniq.dedup();
                                let mut score = 0.0f64;
                                for tk in uniq {
                                    let df = freqs.iter().filter(|m| m.get(&tk).copied().unwrap_or(0) > 0).count() as f64;
                                    let idf = (((nc as f64 - df + 0.5) / (df + 0.5)).ln()).max(*prior);
                                    let tf = freqs.get(cls).and_then(|m| m.get(&tk)).copied().unwrap_or(0) as f64;
                                    if tf > 0.0 {
                                        score += idf * tf * (k + 1.0) / (tf + k * bc);
                                    }
                                }
                                score as f32
                            }
                        }
                    } else {
                        0.0
                    }
                } else if let Some(calc) = ecalcers.get(es.calcer_idx) {
                    // Embedding estimated feature (LDA or KNN).
                    let off = emb_offsets.get(es.source_idx).copied().unwrap_or(0);
                    let edim = emb_dims.get(es.source_idx).copied().unwrap_or(0);
                    let evec = evals.get(off..off.saturating_add(edim)).unwrap_or(&[]);
                    match &calc.kind {
                        CbEmbedCalcerKind::Lda { dim, proj_dim, proj } => {
                            let row_idx = es.local_idx;
                            if *dim > 0 && row_idx < *proj_dim {
                                let start = row_idx * dim;
                                if let Some(row) = proj.get(start..start + dim) {
                                    row.iter().zip(evec).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32
                                } else {
                                    0.0
                                }
                            } else {
                                0.0
                            }
                        }
                        CbEmbedCalcerKind::Knn { dim, k, is_classification, targets_cls, targets_reg, vecs } => {
                            let neighbors = knn_cache.entry((es.source_idx, es.calcer_idx)).or_insert_with(|| {
                                if *dim == 0 {
                                    return Vec::new();
                                }
                                let n_pts = vecs.len() / dim;
                                let mut dists: Vec<(f32, usize)> = (0..n_pts)
                                    .map(|i| {
                                        let v = &vecs[i * dim..(i + 1) * dim];
                                        let d: f32 = v.iter().zip(evec).map(|(&a, &b)| (a - b) * (a - b)).sum();
                                        (d, i)
                                    })
                                    .collect();
                                dists.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                                dists.into_iter().take(*k).map(|(_, i)| i).collect()
                            });
                            if *is_classification {
                                let target_cls = calc.active.get(es.local_idx).copied().unwrap_or(es.local_idx as u32);
                                neighbors.iter().filter(|&&i| targets_cls.get(i).copied() == Some(target_cls)).count() as f32
                            } else if neighbors.is_empty() {
                                0.0
                            } else {
                                let sum: f64 = neighbors.iter().map(|&i| f64::from(targets_reg.get(i).copied().unwrap_or(0.0))).sum();
                                (sum / neighbors.len() as f64) as f32
                            }
                        }
                    }
                } else {
                    0.0
                };
                out.push(val);
            }
        }
    }
    Ok(vec![Tensor::new(vec![n, v_width], out)])
}
