//! scikit-learn models saved with `pickle` or `joblib` (`.pkl`, `.pickle`, `.joblib`, `.sav`).
//!
//! The pickle is read by `readers::pickle`, which executes nothing: every class is an inert
//! stand-in holding the attributes the pickle set. The fitted attributes (coef_, support_vectors_,
//! tree_.nodes, estimators_, ...) are decoded as data and the estimator is rebuilt as a graph of
//! ONNX / ONNX-ML operators that `engine::graph` runs:
//! scalers, Normalizer, PCA -> standard ops; LinearRegression/Ridge/Lasso -> LinearRegressor;
//! LogisticRegression, LinearSVC -> LinearClassifier; SVC/SVR -> SVM*; decision trees, random
//! forests, extra trees, gradient boosting, histogram gradient boosting -> TreeEnsemble*;
//! KMeans -> distances + ArgMin; Pipeline and ColumnTransformer -> the chain / Gather + Concat.
//! Everything else that predicts is in `sklearn/more.rs`.

mod more;
mod parts;

use std::path::Path;

use super::memory::{read_file, MemorySource};
use super::pickle::{self, lookup, Value, CLASS_KEY};
use super::tabular::Trees;
use crate::codec::npickle::{self, Array};
use crate::{bail, obj, Error, Json, Result};

/// A pickle (protocol 2+) with a file name scikit-learn users give it, or mentioning sklearn early.
pub fn sniff(head: &[u8], ext: &str) -> bool {
    let pickle = head.first() == Some(&0x80) && head.get(1).is_some_and(|&p| (2..=5).contains(&p));
    // joblib's compressed files (zlib, gzip, ZF, xz/lzma, bz2) by their extension.
    let compressed = ext == "joblib"
        && (head.first() == Some(&0x78) || head.starts_with(&[0x1f, 0x8b]) || head.starts_with(b"ZF") || head.starts_with(&[0xfd, b'7', b'z']) || head.starts_with(&[0x5d, 0, 0]) || head.starts_with(b"BZh") || head.starts_with(&[0x04, 0x22, 0x4d, 0x18]));
    compressed || pickle && (matches!(ext, "pkl" | "pickle" | "joblib" | "sav") || head.windows(8).any(|w| w == b"sklearn."))
}

fn class(v: &Value) -> String {
    lookup(v, CLASS_KEY).and_then(|c| c.as_str().map(str::to_string)).unwrap_or_default()
}

fn short(v: &Value) -> String {
    let c = class(v);
    c.rsplit('.').next().unwrap_or("").to_string()
}

fn arr(v: &Value, key: &str) -> Option<Array> {
    lookup(v, key).as_ref().and_then(npickle::array)
}

fn num(v: &Value, key: &str) -> Option<f64> {
    lookup(v, key).as_ref().and_then(npickle::number)
}

fn text(v: &Value, key: &str) -> Option<String> {
    lookup(v, key).and_then(|s| s.as_str().map(str::to_string))
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// The graph being built.
struct G {
    nodes: Vec<Json>,
    count: usize,
    source: MemorySource,
    depth: usize,
    /// Every tree ensemble, merged for the Overview / Live summaries.
    trees: Option<Trees>,
    /// Labels as class positions 0, 1, 2, … (members of an ensemble).
    plain: bool,
    /// Scores before the last transform: a model's `decision_function`.
    raw: bool,
}

/// What a lowered step produces.
struct Out {
    /// The data output (transformers) or [label, scores] / [prediction] (final estimators).
    names: Vec<String>,
    width: usize,
}

impl G {
    fn temp(&mut self, hint: &str) -> String {
        self.count += 1;
        format!("{hint}_{}", self.count)
    }
    fn node(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json, ml: bool) {
        let mut n = obj! { "name" => format!("{op}_{}", self.nodes.len()), "op" => op, "inputs" => inputs.to_vec(), "outputs" => outputs.to_vec(), "attrs" => attrs };
        if ml {
            n.insert("domain", "ai.onnx.ml");
        }
        self.nodes.push(n);
    }
    fn constant(&mut self, hint: &str, shape: Vec<u64>, values: Vec<f32>) -> String {
        let name = self.temp(hint);
        self.nodes.push(obj! { "name" => format!("const_{name}"), "op" => "Constant", "inputs" => Json::Array(vec![]), "outputs" => vec![name.clone()], "attrs" => obj! { "value" => obj! { "tensor" => shape, "dtype" => "float32", "values" => values } } });
        name
    }
    fn binary(&mut self, op: &str, x: &str, hint: &str, values: &[f64]) -> String {
        let c = self.constant(hint, vec![values.len() as u64], f32s(values));
        let out = self.temp(hint);
        self.node(op, &[x, &c], &[&out], Json::object(), false);
        out
    }
    /// Show a fitted array as a tensor.
    fn publish(&mut self, prefix: &str, name: &str, a: &Array) {
        if a.values.is_empty() {
            return;
        }
        let shape: Vec<u64> = a.shape.iter().map(|&d| d as u64).collect();
        let n = a.values.len() as u64;
        self.source.push(format!("{prefix}{name}"), shape, "float64", n * 8, f32s(&a.values));
    }
}

/// Class labels: ints or strings.
fn class_attrs(est: &Value, attrs: &mut Json, plain: bool) -> usize {
    let Some(c) = arr(est, "classes_") else { return 0 };
    if plain {
        let n = c.values.len().max(c.objects.len());
        attrs.insert("classlabels_int64s", (0..n as i64).collect::<Vec<_>>());
        return n;
    }
    if !c.objects.is_empty() {
        let labels: Vec<String> = c.objects.iter().map(|o| o.as_str().map(str::to_string).or_else(|| npickle::number(o).map(|v| v.to_string())).unwrap_or_default()).collect();
        let n = labels.len();
        attrs.insert("classlabels_strings", labels);
        return n;
    }
    let ints: Vec<i64> = c.values.iter().map(|&v| v as i64).collect();
    let n = ints.len();
    attrs.insert("classlabels_int64s", ints);
    n
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let bytes = decompress(read_file(path)?)?;
    let root = pickle::load(&bytes).map_err(|e| Error::new(format!("not a readable pickle: {e}")))?;
    let mut g = G { nodes: Vec::new(), count: 0, source: MemorySource::new(path, "sklearn"), depth: 0, trees: None, plain: false, raw: false };
    let top = class(&root);
    if !top.starts_with("sklearn.") {
        bail!("This pickle holds a {} object, not a scikit-learn estimator", if top.is_empty() { "plain Python".into() } else { top });
    }
    let features = num(&root, "n_features_in_").map(|v| v as usize).or_else(|| first_step_features(&root, 0)).unwrap_or(0);
    g.source.metadata = obj! {
        "estimator" => top.clone(),
        "sklearn_version" => text(&root, "_sklearn_version").unwrap_or_default(),
        "n_features_in" => features,
        "params" => params(&root),
        "opsets" => obj! { "ai.onnx" => 17, "ai.onnx.ml" => 3 },
    };
    if let Some(steps) = pipeline_steps(&root) {
        g.source.metadata.insert("steps", steps.iter().map(|(n, e)| format!("{n}: {}", short(e))).collect::<Vec<_>>());
    }
    match lower(&mut g, &root, "X", features.max(1), "") {
        Ok(out) => {
            let outputs: Vec<Json> = out.names.iter().map(|o| obj! { "name" => o.as_str(), "shape" => Json::Array(vec![]) }).collect();
            g.source.graph = Some(obj! {
                "nodes" => std::mem::take(&mut g.nodes),
                "inputs" => vec![obj! { "name" => "X", "shape" => vec![Json::Int(1), Json::Int(features as i64)] }],
                "outputs" => outputs,
                "tabular" => true,
            });
        }
        Err(e) => g.source.metadata.insert("graph_note", e.0),
    }
    if let Some(t) = g.trees.take() {
        t.publish(&mut g.source, features);
    }
    // `feature_names_in_` (set when fitted on a DataFrame), on the estimator or its first step.
    let names = feature_names_in(&root).unwrap_or_default();
    let classes: Vec<String> = arr(&root, "classes_").map(|c| c.objects.iter().map(|o| o.as_str().map(str::to_string).or_else(|| npickle::number(o).map(|v| v.to_string())).unwrap_or_default()).collect()).unwrap_or_default();
    super::tabular::set_names(&mut g.source, names, classes);
    Ok(g.source)
}

/// joblib's compressed files: zlib (`compress=True`/`'zlib'`), gzip, and the old `ZF` format
/// (`ZF`, the length in hex padded to 19 bytes, a zlib stream). The pickle inside is the same.
fn decompress(bytes: Vec<u8>) -> Result<Vec<u8>> {
    let limit = super::memory::MAX_MEMORY_FILE as usize;
    let zlib = |b: &[u8]| -> Result<Vec<u8>> {
        if b.len() < 6 || b[0] & 0x0f != 8 || (u16::from(b[0]) << 8 | u16::from(b[1])) % 31 != 0 {
            bail!("not a zlib stream");
        }
        super::inflate::inflate_max(&b[2..], b.len().saturating_mul(4), limit)
    };
    if bytes.first() == Some(&0x78) {
        return zlib(&bytes).map_err(|e| Error::new(format!("a zlib-compressed joblib file that does not decompress: {e}")));
    }
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return crate::datasets::compress::gzip(&bytes, bytes.len().saturating_mul(4)).map_err(|e| Error::new(format!("a gzip-compressed joblib file that does not decompress: {e}")));
    }
    if bytes.starts_with(b"ZF") {
        return bytes.get(21..).ok_or_else(|| Error::new("a ZF joblib file that ends early")).and_then(zlib);
    }
    if crate::codec::xz::sniff_xz(&bytes) {
        return crate::codec::xz::decompress_xz(&bytes, limit).map_err(|e| Error::new(format!("an xz-compressed joblib file that does not decompress: {e}")));
    }
    if crate::codec::xz::sniff_lzma(&bytes) {
        return crate::codec::xz::decompress_lzma(&bytes, limit).map_err(|e| Error::new(format!("an lzma-compressed joblib file that does not decompress: {e}")));
    }
    if bytes.starts_with(b"BZh") {
        return crate::codec::bzip2::decompress(&bytes, limit).map_err(|e| Error::new(format!("a bz2-compressed joblib file that does not decompress: {e}")));
    }
    if bytes.starts_with(&[0x04, 0x22, 0x4d, 0x18]) {
        let out = crate::datasets::compress::lz4_frame(&bytes).map_err(|e| Error::new(format!("an lz4-compressed joblib file that does not decompress: {e}")))?;
        if out.len() > limit {
            bail!("This lz4 joblib file expands past {limit} bytes");
        }
        return Ok(out);
    }
    Ok(bytes)
}

/// Simple constructor parameters (the attributes without a trailing underscore).
fn params(v: &Value) -> Json {
    let mut out = Json::object();
    if let Value::Dict(d) = v {
        for (k, val) in d.borrow().iter() {
            let Some(k) = k.as_str() else { continue };
            if k.ends_with('_') || k.starts_with('_') {
                continue;
            }
            let j = match val {
                Value::Int(i) => Json::Int(*i),
                Value::Float(f) => Json::Float(*f),
                Value::Bool(b) => Json::Bool(*b),
                Value::Str(s) => Json::Str(s.clone()),
                Value::None => Json::Null,
                other if !class(other).is_empty() => Json::Str(short(other)),
                _ => continue,
            };
            out.insert(k, j);
        }
    }
    out
}

fn pipeline_steps(v: &Value) -> Option<Vec<(String, Value)>> {
    if short(v) != "Pipeline" {
        return None;
    }
    let steps = lookup(v, "steps")?.items()?;
    Some(steps.iter().filter_map(|s| s.items()).filter_map(|p| Some((p.first()?.as_str()?.to_string(), p.get(1)?.clone()))).collect())
}

fn feature_names_in(v: &Value) -> Option<Vec<String>> {
    let of = |e: &Value| arr(e, "feature_names_in_").map(|a| a.objects.iter().map(|o| o.as_str().unwrap_or("").to_string()).collect::<Vec<_>>()).filter(|n| !n.is_empty());
    of(v).or_else(|| pipeline_steps(v)?.iter().find_map(|(_, e)| of(e)))
}

/// Wrappers do not always store their input width: ask the first fitted estimator inside.
fn first_step_features(v: &Value, depth: usize) -> Option<usize> {
    if depth > 12 {
        return None;
    }
    let of = |e: &Value| num(e, "n_features_in_").map(|n| n as usize).or_else(|| first_step_features(e, depth + 1));
    if let Some(steps) = pipeline_steps(v) {
        return steps.iter().find_map(|(_, e)| of(e));
    }
    for key in ["best_estimator_", "estimator_", "regressor_", "estimator"] {
        if let Some(n) = lookup(v, key).filter(|e| !matches!(e, Value::None)).and_then(|e| of(&e)) {
            return Some(n);
        }
    }
    let list = |key: &str| lookup(v, key).and_then(|e| e.items());
    if let Some(n) = list("estimators_").and_then(|e| e.iter().find_map(&of)) {
        return Some(n);
    }
    list("transformer_list").and_then(|l| l.iter().filter_map(|p| p.items()?.get(1).cloned()).find_map(|e| of(&e)))
}

/// Lower an estimator reading `x` (width `features`).
fn lower(g: &mut G, est: &Value, x: &str, features: usize, prefix: &str) -> Result<Out> {
    g.depth += 1;
    if g.depth > 24 {
        bail!("estimators nested too deeply");
    }
    let r = lower_inner(g, est, x, features, prefix);
    g.depth -= 1;
    r
}

fn need(v: Option<Array>, what: &str) -> Result<Array> {
    v.filter(|a| !a.values.is_empty()).ok_or_else(|| Error::new(format!("{what} is missing or not a number array")))
}

fn lower_inner(g: &mut G, est: &Value, x: &str, features: usize, prefix: &str) -> Result<Out> {
    let name = short(est);
    let p = |s: &str| format!("{prefix}{s}");
    match name.as_str() {
        "Pipeline" => {
            let steps = pipeline_steps(est).unwrap_or_default();
            let mut cur = Out { names: vec![x.to_string()], width: features };
            for (i, (sname, step)) in steps.iter().enumerate() {
                if matches!(step, Value::None) || step.as_str() == Some("passthrough") {
                    continue;
                }
                let input = cur.names.first().cloned().unwrap_or_default();
                cur = lower(g, step, &input, cur.width, &format!("{prefix}{sname}/"))?;
                if i + 1 < steps.len() && cur.names.len() != 1 {
                    bail!("pipeline step {sname} is not a transformer");
                }
            }
            Ok(cur)
        }
        "ColumnTransformer" => {
            let parts = lookup(est, "transformers_").and_then(|t| t.items()).ok_or_else(|| Error::new("ColumnTransformer without fitted transformers_"))?;
            let mut outs = Vec::new();
            let mut width = 0;
            for part in parts {
                let Some(items) = part.items() else { continue };
                let (Some(tname), Some(t), Some(cols)) = (items.first().and_then(Value::as_str), items.get(1), items.get(2)) else { continue };
                if t.as_str() == Some("drop") {
                    continue;
                }
                // Columns by position, or by name through the transformer's feature_names_in_.
                let names_in = feature_names_in(est).unwrap_or_default();
                let by_name = |n: &str| names_in.iter().position(|c| c == n).map(|i| i as f64);
                let idx: Vec<f64> = match npickle::array(cols) {
                    // A boolean mask over the columns.
                    Some(a) if !a.values.is_empty() && a.descr.contains('b') && !a.descr.contains("i") => a.values.iter().enumerate().filter(|(_, &v)| v != 0.0).map(|(i, _)| i as f64).collect(),
                    Some(a) if !a.values.is_empty() => a.values.clone(),
                    Some(a) if !a.objects.is_empty() => a.objects.iter().filter_map(|o| o.as_str().and_then(by_name)).collect(),
                    _ => match cols.as_str() {
                        Some(one) => by_name(one).into_iter().collect(),
                        None => cols.items().unwrap_or_default().iter().filter_map(|c| npickle::number(c).or_else(|| c.as_str().and_then(by_name))).collect(),
                    },
                };
                if idx.is_empty() {
                    continue;
                }
                if idx.iter().any(|&i| i < 0.0 || i as usize >= features) {
                    bail!("ColumnTransformer selects columns out of range (or by a name it does not list)");
                }
                let ic = g.constant(&p("cols"), vec![idx.len() as u64], f32s(&idx));
                let sel = g.temp(&p(tname));
                g.node("Gather", &[x, &ic], &[&sel], obj! { "axis" => 1 }, false);
                if t.as_str() == Some("passthrough") {
                    outs.push(sel);
                    width += idx.len();
                    continue;
                }
                let o = lower(g, t, &sel, idx.len(), &format!("{prefix}{tname}/"))?;
                width += o.width;
                outs.push(o.names.into_iter().next().unwrap_or_default());
            }
            let out = g.temp(&p("concat"));
            let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&out], obj! { "axis" => 1 }, false);
            Ok(Out { names: vec![out], width })
        }
        "FunctionTransformer" => {
            // Without a function it passes its input through (HistGradientBoosting's remainder).
            // check_array (wrapped in functools.partial by HistGradientBoosting) only validates.
            let validates_only = lookup(est, "func").is_some_and(|f| format!("{f:?}").contains("check_array"));
            if !validates_only && lookup(est, "func").is_some_and(|f| !matches!(f, Value::None)) {
                bail!("FunctionTransformer with a Python function is not lowered (code is never run)");
            }
            Ok(Out { names: vec![x.to_string()], width: features })
        }
        "OneHotEncoder" | "OrdinalEncoder" => {
            // Per input column, compare with its categories_ (numeric categories only).
            let cats = lookup(est, "categories_").and_then(|c| c.items()).ok_or_else(|| Error::new(format!("{name} without fitted categories_")))?;
            if cats.len() != features {
                bail!("{name}: {} category lists for {features} columns", cats.len());
            }
            if lookup(est, "_infrequent_enabled").is_some_and(|v| matches!(v, Value::Bool(true))) {
                bail!("{name}: infrequent-category grouping is not lowered");
            }
            let drops: Vec<Option<usize>> = match arr(est, "drop_idx_") {
                Some(d) if !d.objects.is_empty() => d.objects.iter().map(|o| npickle::number(o).map(|v| v as usize)).collect(),
                Some(d) => d.values.iter().map(|&v| Some(v as usize)).collect(),
                None => vec![None; features],
            };
            let onehot = name == "OneHotEncoder";
            let unknown = num(est, "unknown_value").unwrap_or(f64::NAN);
            let mut outs = Vec::new();
            let mut width = 0;
            for (j, c) in cats.iter().enumerate() {
                let a = npickle::array(c).ok_or_else(|| Error::new(format!("{name}: categories of column {j} are not an array")))?;
                if !a.objects.is_empty() && a.values.is_empty() {
                    bail!("{name}: column {j} has text categories; only numeric inputs are lowered");
                }
                let mut values = a.values.clone();
                if onehot {
                    if let Some(Some(d)) = drops.get(j) {
                        if *d < values.len() {
                            values.remove(*d);
                        }
                    }
                }
                let k = values.len();
                let col = g.constant(&p("col"), vec![1], vec![j as f32]);
                let xj = g.temp(&p("x"));
                g.node("Gather", &[x, &col], &[&xj], obj! { "axis" => 1 }, false);
                let cv = g.constant(&p("categories"), vec![1, k as u64], f32s(&values));
                let (eq, hot) = (g.temp(&p("eq")), g.temp(&p("onehot")));
                g.node("Equal", &[&xj, &cv], &[&eq], Json::object(), false);
                g.node("Cast", &[&eq], &[&hot], obj! { "to" => 1 }, false);
                if onehot {
                    outs.push(hot);
                    width += k;
                    continue;
                }
                // Ordinal: the index of the match, or unknown_value when none matches.
                let ids = g.constant(&p("codes"), vec![k as u64, 1], (0..k).map(|i| i as f32).collect());
                let (code, any, both) = (g.temp(&p("code")), g.temp(&p("any")), g.temp(&p("ordinal")));
                g.node("MatMul", &[&hot, &ids], &[&code], Json::object(), false);
                let axes = g.constant(&p("axes"), vec![1], vec![1.0]);
                g.node("ReduceSum", &[&hot, &axes], &[&any], obj! { "keepdims" => 1 }, false);
                // Where, not arithmetic: unknown_value may be NaN.
                let u = g.constant(&p("unknown"), vec![], vec![unknown as f32]);
                g.node("Where", &[&any, &code, &u], &[&both], Json::object(), false);
                outs.push(both);
                width += 1;
            }
            let out = g.temp(&p("encoded"));
            let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&out], obj! { "axis" => 1 }, false);
            Ok(Out { names: vec![out], width })
        }
        "StandardScaler" | "RobustScaler" | "MaxAbsScaler" => {
            let mut cur = x.to_string();
            let center = if name == "RobustScaler" { arr(est, "center_") } else { arr(est, "mean_") };
            if let Some(c) = center.filter(|c| !c.values.is_empty() && name != "MaxAbsScaler") {
                g.publish(prefix, if name == "RobustScaler" { "center_" } else { "mean_" }, &c);
                cur = g.binary("Sub", &cur, &p("center"), &c.values);
            }
            if let Some(s) = arr(est, "scale_").filter(|s| !s.values.is_empty()) {
                g.publish(prefix, "scale_", &s);
                let safe: Vec<f64> = s.values.iter().map(|&v| if v == 0.0 { 1.0 } else { v }).collect();
                cur = g.binary("Div", &cur, &p("scale"), &safe);
            }
            Ok(Out { names: vec![cur], width: features })
        }
        "MinMaxScaler" => {
            let s = need(arr(est, "scale_"), "MinMaxScaler.scale_")?;
            let m = need(arr(est, "min_"), "MinMaxScaler.min_")?;
            g.publish(prefix, "scale_", &s);
            g.publish(prefix, "min_", &m);
            let a = g.binary("Mul", x, &p("scale"), &s.values);
            let b = g.binary("Add", &a, &p("min"), &m.values);
            Ok(Out { names: vec![b], width: features })
        }
        "Normalizer" => {
            let norm = text(est, "norm").unwrap_or_else(|| "l2".into()).to_uppercase();
            let out = g.temp(&p("normalized"));
            g.node("Normalizer", &[x], &[&out], obj! { "norm" => norm }, true);
            Ok(Out { names: vec![out], width: features })
        }
        "PCA" | "IncrementalPCA" | "TruncatedSVD" => {
            let comps = need(arr(est, "components_"), "components_")?;
            let k = comps.shape.first().copied().unwrap_or(0);
            if k == 0 || comps.values.len() != k * features {
                bail!("{name}: components_ do not match {features} features");
            }
            g.publish(prefix, "components_", &comps);
            let mut cur = x.to_string();
            if let Some(m) = arr(est, "mean_").filter(|m| m.values.len() == features) {
                cur = g.binary("Sub", &cur, &p("mean"), &m.values);
            }
            // components_ is [k, F]; MatMul needs [F, k].
            let mut t = vec![0f32; k * features];
            for i in 0..k {
                for j in 0..features {
                    t[j * k + i] = comps.values[i * features + j] as f32;
                }
            }
            let w = g.constant(&p("components"), vec![features as u64, k as u64], t);
            let y = g.temp(&p("projected"));
            g.node("MatMul", &[&cur, &w], &[&y], Json::object(), false);
            let mut cur = y;
            if lookup(est, "whiten").is_some_and(|w| matches!(w, Value::Bool(true))) {
                let ev = need(arr(est, "explained_variance_"), "explained_variance_")?;
                let s: Vec<f64> = ev.values.iter().map(|v| v.sqrt().max(1e-300)).collect();
                cur = g.binary("Div", &cur, &p("whiten"), &s);
            }
            Ok(Out { names: vec![cur], width: k })
        }
        "LinearRegression" | "Ridge" | "Lasso" | "ElasticNet" | "LinearSVR" | "SGDRegressor" | "BayesianRidge" | "ARDRegression" | "HuberRegressor" | "Lars" | "LassoLars" | "RidgeCV" | "LassoCV" | "ElasticNetCV" | "LarsCV" | "LassoLarsCV" | "LassoLarsIC" | "MultiTaskLasso" | "MultiTaskLassoCV" | "MultiTaskElasticNet" | "MultiTaskElasticNetCV"
        | "OrthogonalMatchingPursuit" | "OrthogonalMatchingPursuitCV" | "PassiveAggressiveRegressor" | "QuantileRegressor" | "TheilSenRegressor" => {
            let coef = need(arr(est, "coef_"), "coef_")?;
            let targets = (coef.values.len() / features.max(1)).max(1);
            if coef.values.len() != targets * features {
                bail!("{name}: {} coefficients for {features} features", coef.values.len());
            }
            g.publish(prefix, "coef_", &coef);
            let icp: Vec<f64> = arr(est, "intercept_").map(|a| a.values).filter(|v| !v.is_empty()).or_else(|| num(est, "intercept_").map(|v| vec![v])).unwrap_or_else(|| vec![0.0; targets]);
            let out = g.temp(&p("variable"));
            g.node("LinearRegressor", &[x], &[&out], obj! { "coefficients" => f32s(&coef.values), "intercepts" => f32s(&icp), "targets" => targets }, true);
            Ok(Out { names: vec![out], width: targets })
        }
        "LogisticRegression" | "LogisticRegressionCV" | "LinearSVC" | "SGDClassifier" | "RidgeClassifier" | "RidgeClassifierCV" | "Perceptron" | "PassiveAggressiveClassifier" | "LinearDiscriminantAnalysis" => {
            let coef = need(arr(est, "coef_"), "coef_")?;
            let rows = coef.values.len() / features.max(1);
            if rows == 0 || rows * features != coef.values.len() {
                bail!("{name}: coef_ does not match {features} features");
            }
            g.publish(prefix, "coef_", &coef);
            let icp: Vec<f64> = arr(est, "intercept_").map(|a| a.values).filter(|v| v.len() == rows).unwrap_or_else(|| vec![0.0; rows]);
            let mut attrs = Json::object();
            let classes = class_attrs(est, &mut attrs, g.plain);
            let loss = if name == "SGDClassifier" { text(est, "loss").unwrap_or_default() } else { String::new() };
            if matches!(loss.as_str(), "log_loss" | "log" | "modified_huber") {
                // The label of the largest decision (sigmoids of far-off ones are all 1), and
                // predict_proba's own formula beside it. The other losses have only decisions.
                let d = g.linear(x, &coef.values, &icp, rows, &p("decision"));
                let scores = more::sgd_proba(g, &d, rows, loss == "modified_huber");
                let best = if rows == 1 { more::both(g, d, 2) } else { d };
                let label = g.classified(est, best, classes, prefix).names.remove(0);
                return Ok(Out { names: vec![label, scores], width: classes });
            }
            let logistic = name.starts_with("LogisticRegression") || name == "LinearDiscriminantAnalysis";
            if logistic && text(est, "multi_class").as_deref() == Some("ovr") && rows > 1 {
                // One-vs-rest: a sigmoid per class, normalised to sum to one (predict_proba).
                attrs.insert("coefficients", f32s(&coef.values));
                attrs.insert("intercepts", f32s(&icp));
                attrs.insert("post_transform", "LOGISTIC");
                let (label, raw, sum, scores) = (g.temp(&p("label")), g.temp(&p("sigmoids")), g.temp(&p("sum")), g.temp(&p("scores")));
                g.node("LinearClassifier", &[x], &[&label, &raw], attrs, true);
                let axes = g.constant(&p("axes"), vec![1], vec![1.0]);
                g.node("ReduceSum", &[&raw, &axes], &[&sum], obj! { "keepdims" => 1 }, false);
                g.node("Div", &[&raw, &sum], &[&scores], Json::object(), false);
                return Ok(Out { names: vec![label, scores], width: classes.max(rows) });
            }
            let (c, i, how) = if rows == 1 && classes == 2 && !logistic {
                // Decision scores: two rows [-w, w] so the label is the larger and scores are (-d, d).
                let mut c: Vec<f64> = coef.values.iter().map(|v| -v).collect();
                c.extend(&coef.values);
                (c, vec![-icp[0], icp[0]], "NONE")
            } else {
                (coef.values.clone(), icp, if !logistic { "NONE" } else if rows == 1 { "LOGISTIC" } else { "SOFTMAX" })
            };
            attrs.insert("coefficients", f32s(&c));
            attrs.insert("intercepts", f32s(&i));
            attrs.insert("post_transform", how);
            let (label, scores) = (g.temp(&p("label")), g.temp(&p("scores")));
            g.node("LinearClassifier", &[x], &[&label, &scores], attrs, true);
            Ok(Out { names: vec![label, scores], width: classes.max(rows) })
        }
        "SVC" | "NuSVC" | "SVR" | "NuSVR" => {
            let sv = need(arr(est, "support_vectors_"), "support_vectors_")?;
            let nsv = sv.shape.first().copied().unwrap_or(0);
            if nsv * features != sv.values.len() {
                bail!("{name}: support vectors do not match {features} features");
            }
            g.publish(prefix, "support_vectors_", &sv);
            // libsvm's own signs (scikit-learn flips them for two classes in the public attributes).
            let dual = need(arr(est, "_dual_coef_").or_else(|| arr(est, "dual_coef_")), "dual_coef_")?;
            let icp = need(arr(est, "_intercept_").or_else(|| arr(est, "intercept_")), "intercept_")?;
            let kernel = text(est, "kernel").unwrap_or_else(|| "rbf".into());
            if !matches!(kernel.as_str(), "linear" | "poly" | "rbf" | "sigmoid") {
                bail!("{name}: kernel {kernel} is not supported");
            }
            let gamma = num(est, "_gamma").unwrap_or(1.0);
            let params = vec![gamma, num(est, "coef0").unwrap_or(0.0), num(est, "degree").unwrap_or(3.0)];
            let mut attrs = obj! {
                "kernel_type" => kernel.to_uppercase(),
                "kernel_params" => f32s(&params),
                "support_vectors" => f32s(&sv.values),
                "coefficients" => f32s(&dual.values),
                "rho" => f32s(&icp.values),
                "post_transform" => "NONE",
            };
            if name.ends_with("SVR") {
                attrs.insert("n_supports", nsv);
                let out = g.temp(&p("variable"));
                g.node("SVMRegressor", &[x], &[&out], attrs, true);
                return Ok(Out { names: vec![out], width: 1 });
            }
            let per = arr(est, "_n_support").or_else(|| arr(est, "n_support_")).map(|a| a.values).unwrap_or_default();
            attrs.insert("vectors_per_class", per.iter().map(|&v| v as i64).collect::<Vec<_>>());
            let classes = class_attrs(est, &mut attrs, g.plain);
            let (label, scores) = (g.temp(&p("label")), g.temp(&p("scores")));
            if g.raw {
                let d = g.temp(&p("libsvm_scores"));
                g.node("SVMClassifier", &[x], &[&label, &scores, &d], attrs, true);
                let out = g.temp(&p("decision"));
                g.node("Neg", &[&d], &[&out], Json::object(), false);
                return Ok(Out { names: vec![out], width: classes * classes.saturating_sub(1) / 2 });
            }
            // probability=True: libsvm's Platt parameters, one pair per class pair.
            let pa = arr(est, "_probA").or_else(|| arr(est, "probA_")).map(|a| a.values).unwrap_or_default();
            let pb = arr(est, "_probB").or_else(|| arr(est, "probB_")).map(|a| a.values).unwrap_or_default();
            if !pa.is_empty() && pa.len() == pb.len() {
                attrs.insert("prob_a", f32s(&pa));
                attrs.insert("prob_b", f32s(&pb));
                g.node("SVMClassifier", &[x], &[&label, &scores], attrs, true);
                return Ok(Out { names: vec![label, scores], width: classes });
            }
            if classes == 2 {
                // Two classes: scikit-learn's decision is libsvm's negated; the votes stay as they are.
                let raw = g.temp(&p("libsvm_scores"));
                g.node("SVMClassifier", &[x], &[&label, &raw], attrs, true);
                g.node("Neg", &[&raw], &[&scores], Json::object(), false);
            } else if text(est, "decision_function_shape").as_deref() == Some("ovo") {
                g.node("SVMClassifier", &[x], &[&label, &scores], attrs, true);
            } else {
                // decision_function: one score per class from the pairs' votes and confidences.
                let (pairs, d) = (g.temp(&p("pairs")), g.temp(&p("libsvm_scores")));
                g.node("SVMClassifier", &[x], &[&label, &pairs, &d], attrs, true);
                let flipped = g.temp(&p("decision"));
                g.node("Neg", &[&d], &[&flipped], Json::object(), false);
                return Ok(Out { names: vec![label, more::pair_scores(g, &flipped, classes)], width: classes });
            }
            Ok(Out { names: vec![label, scores], width: classes })
        }
        "DecisionTreeClassifier" | "DecisionTreeRegressor" | "ExtraTreeClassifier" | "ExtraTreeRegressor" | "RandomForestClassifier" | "RandomForestRegressor" | "ExtraTreesClassifier" | "ExtraTreesRegressor" => {
            let classifier = name.ends_with("Classifier");
            let members: Vec<Value> = if name.contains("Forest") || name.starts_with("ExtraTrees") {
                lookup(est, "estimators_").and_then(|e| e.items()).ok_or_else(|| Error::new("forest without estimators_"))?
            } else {
                vec![est.clone()]
            };
            if members.is_empty() {
                bail!("{name} has no trees");
            }
            let mut t = Trees::default();
            let scale = 1.0 / members.len() as f64;
            let mut classes = 1;
            for (k, m) in members.iter().enumerate() {
                let tree = lookup(m, "tree_").ok_or_else(|| Error::new("a tree without tree_"))?;
                classes = sk_tree(&mut t, k, &tree, if classifier { Leaf::Proportions(scale) } else { Leaf::Targets(scale) })?;
            }
            finish_trees(g, est, x, t, classifier, classes.max(1), "NONE", vec![], prefix)
        }
        "GradientBoostingClassifier" | "GradientBoostingRegressor" => {
            let lr = num(est, "learning_rate").unwrap_or(0.1);
            let grid = lookup(est, "estimators_").ok_or_else(|| Error::new("GradientBoosting without estimators_"))?;
            let grid = npickle::array(&grid).filter(|a| !a.objects.is_empty()).ok_or_else(|| Error::new("estimators_ is not an object array"))?;
            let k = grid.shape.get(1).copied().unwrap_or(1).max(1);
            let classifier = name.ends_with("Classifier");
            let mut t = Trees::default();
            for (i, m) in grid.objects.iter().enumerate() {
                let tree = lookup(m, "tree_").ok_or_else(|| Error::new("a stage without tree_"))?;
                sk_tree(&mut t, i, &tree, Leaf::Value(lr, i % k))?;
            }
            // The starting raw score: the init estimator's prior (log-odds / log-priors / mean).
            let init = lookup(est, "init_");
            let base: Vec<f64> = match init.as_ref().map(short).as_deref() {
                Some("DummyClassifier") => {
                    let prior = init.as_ref().and_then(|i| arr(i, "class_prior_")).map(|a| a.values).unwrap_or_default();
                    if k == 1 && prior.len() == 2 {
                        vec![(prior[1] / prior[0]).ln()]
                    } else {
                        {
                        // The multinomial link: log priors around their mean.
                        let l: Vec<f64> = prior.iter().map(|p| p.max(f64::MIN_POSITIVE).ln()).collect();
                        let mean = l.iter().sum::<f64>() / l.len().max(1) as f64;
                        l.iter().map(|v| v - mean).collect()
                    }
                    }
                }
                Some("DummyRegressor") => init.as_ref().and_then(|i| arr(i, "constant_")).map(|a| a.values).unwrap_or_default(),
                _ if init.as_ref().and_then(Value::as_str) == Some("zero") => vec![0.0; k],
                Some(other) => bail!("GradientBoosting init estimator {other} is not supported"),
                None => vec![0.0; k],
            };
            if g.raw {
                return finish_trees(g, est, x, t, false, k, "NONE", base, prefix);
            }
            let how = if !classifier { "NONE" } else if k == 1 { "LOGISTIC" } else { "SOFTMAX" };
            let classes = if classifier { if k == 1 { 2 } else { k } } else { 1 };
            finish_trees(g, est, x, t, classifier, classes, how, base, prefix)
        }
        "HistGradientBoostingClassifier" | "HistGradientBoostingRegressor" => {
            let preds = lookup(est, "_predictors").and_then(|p| p.items()).ok_or_else(|| Error::new("HistGradientBoosting without _predictors"))?;
            // With categorical features, an internal ColumnTransformer (OrdinalEncoder first,
            // the rest passed through) maps the inputs before the trees see them.
            let pre_out = match lookup(est, "_preprocessor") {
                Some(pre) if !matches!(pre, Value::None) => Some(lower(g, &pre, x, features, &format!("{prefix}preprocessor/"))?.names.into_iter().next().unwrap_or_default()),
                _ => None,
            };
            let x = pre_out.as_deref().unwrap_or(x);
            let classifier = name.ends_with("Classifier");
            let mut t = Trees::default();
            let mut k = 1;
            let mut tree_index = 0;
            for stage in &preds {
                let per = stage.items().unwrap_or_default();
                k = per.len().max(1);
                for (c, pred) in per.iter().enumerate() {
                    hist_tree(&mut t, tree_index, pred, c)?;
                    tree_index += 1;
                }
            }
            let base = arr(est, "_baseline_prediction").map(|a| a.values).or_else(|| num(est, "_baseline_prediction").map(|v| vec![v])).unwrap_or_else(|| vec![0.0; k]);
            if g.raw {
                return finish_trees(g, est, x, t, false, k, "NONE", base, prefix);
            }
            let how = if !classifier { "NONE" } else if k == 1 { "LOGISTIC" } else { "SOFTMAX" };
            let classes = if classifier { if k == 1 { 2 } else { k } } else { 1 };
            if !classifier {
                let loss = lookup(est, "_loss").map(|l| short(&l)).unwrap_or_default();
                if loss.contains("Poisson") || loss.contains("Gamma") {
                    let raw = finish_trees(g, est, x, t, false, 1, "NONE", base, prefix)?.names.remove(0);
                    let out = g.temp(&p("variable"));
                    g.node("Exp", &[&raw], &[&out], Json::object(), false);
                    return Ok(Out { names: vec![out], width: 1 });
                }
                if !loss.is_empty() && !loss.contains("Squared") && !loss.contains("Absolute") && !loss.contains("Quantile") {
                    bail!("HistGradientBoostingRegressor with loss {loss} needs a link function that is not lowered yet");
                }
            }
            finish_trees(g, est, x, t, classifier, classes, how, base, prefix)
        }
        "KMeans" | "MiniBatchKMeans" => {
            let c = need(arr(est, "cluster_centers_"), "cluster_centers_")?;
            let k = c.shape.first().copied().unwrap_or(0);
            if k == 0 || c.values.len() != k * features {
                bail!("{name}: centres do not match {features} features");
            }
            g.publish(prefix, "cluster_centers_", &c);
            // d2[n, k] = sum_f (x[n, f] - c[k, f])^2, exactly (no |x|^2 - 2xc + |c|^2 cancellation).
            let shape = g.constant(&p("shape"), vec![3], vec![-1.0, 1.0, features as f32]);
            let x3 = g.temp(&p("x3"));
            g.node("Reshape", &[x, &shape], &[&x3], Json::object(), false);
            let centres = g.constant(&p("centres"), vec![k as u64, features as u64], f32s(&c.values));
            let (diff, sq, d2, axes) = (g.temp(&p("diff")), g.temp(&p("sq")), g.temp(&p("d2")), g.constant(&p("axes"), vec![1], vec![2.0]));
            g.node("Sub", &[&x3, &centres], &[&diff], Json::object(), false);
            g.node("Mul", &[&diff, &diff], &[&sq], Json::object(), false);
            g.node("ReduceSum", &[&sq, &axes], &[&d2], obj! { "keepdims" => 0 }, false);
            let (label, dist) = (g.temp(&p("label")), g.temp(&p("distances")));
            g.node("ArgMin", &[&d2], &[&label], obj! { "axis" => 1, "keepdims" => 0 }, false);
            g.node("Sqrt", &[&d2], &[&dist], Json::object(), false);
            Ok(Out { names: vec![label, dist], width: k })
        }
        "" => bail!("not an estimator object"),
        _ => more::lower_more(g, est, x, features, prefix),
    }
}

/// How a leaf's stored value becomes leaf weights.
#[derive(Clone, Copy)]
enum Leaf {
    /// Class proportions (normalised value row), times this factor (1 / trees for forests).
    Proportions(f64),
    /// One value per target (value[leaf, target, 0]), times this factor.
    Targets(f64),
    /// value[leaf, 0, 0] times this factor, to this class / target id.
    Value(f64, usize),
}

/// One scikit-learn `tree_` (sklearn.tree._tree.Tree): nodes records + values. Returns the classes,
/// or for `Leaf::Targets` the targets.
/// Trees from a file are bounded: nodes shared through the pickle memo can make a small file
/// describe millions of nodes.
const MAX_TREE_NODES: usize = 4_000_000;

fn sk_tree(t: &mut Trees, k: usize, tree: &Value, leaf: Leaf) -> Result<usize> {
    let nodes = arr(tree, "nodes").filter(|a| !a.fields.is_empty()).ok_or_else(|| Error::new("tree_.nodes is not a record array"))?;
    let values = need(arr(tree, "values"), "tree_.values")?;
    let get = |f: &str| nodes.field(f).ok_or_else(|| Error::new(format!("tree_.nodes has no field {f}")));
    let (left, right, feature, threshold) = (get("left_child")?, get("right_child")?, get("feature")?, get("threshold")?);
    let impurity = nodes.field("impurity").unwrap_or_default();
    let weight = nodes.field("weighted_n_node_samples").unwrap_or_default();
    let missing = nodes.field("missing_go_to_left").unwrap_or_default();
    let n = left.len();
    if t.nodes() + n > MAX_TREE_NODES || right.len() != n || feature.len() != n || threshold.len() != n {
        bail!("the tree's node fields disagree or the ensemble has more than {MAX_TREE_NODES} nodes");
    }
    if n == 0 || values.shape.first().copied() != Some(n) {
        bail!("tree_.values does not match {n} nodes");
    }
    let per = values.values.len() / n;
    let classes = values.shape.get(2).copied().unwrap_or(1).max(1);
    let targets = values.shape.get(1).copied().unwrap_or(1).max(1);
    if per != targets * classes {
        bail!("tree_.values does not match its shape");
    }
    if targets > 1 && !matches!(leaf, Leaf::Targets(_)) {
        bail!("this tree predicts {targets} labels per row; classifiers with more than one label per row are not supported");
    }
    for i in 0..n {
        let (l, r) = (left[i], right[i]);
        if l < 0.0 || r < 0.0 {
            let row = &values.values[i * per..(i + 1) * per];
            let w: Vec<(usize, f64)> = match leaf {
                Leaf::Proportions(s) => {
                    let sum: f64 = row.iter().take(classes).sum();
                    row.iter().take(classes).enumerate().map(|(c, v)| (c, if sum > 0.0 { v / sum * s } else { 0.0 })).collect()
                }
                Leaf::Targets(s) => row.iter().step_by(classes).enumerate().map(|(id, v)| (id, v * s)).collect(),
                Leaf::Value(s, id) => vec![(id, row.first().copied().unwrap_or(0.0) * s)],
            };
            t.leaf(k, i, &w);
        } else {
            let (l, r) = (l as usize, r as usize);
            if l >= n || r >= n {
                bail!("a tree node points outside the tree");
            }
            let gain = match (impurity.get(i), weight.get(i)) {
                (Some(&im), Some(&w)) => (w * im - weight.get(l).unwrap_or(&0.0) * impurity.get(l).unwrap_or(&0.0) - weight.get(r).unwrap_or(&0.0) * impurity.get(r).unwrap_or(&0.0)).max(0.0),
                _ => 0.0,
            };
            t.branch(k, i, feature[i].max(0.0) as usize, threshold[i], "BRANCH_LEQ", l, r, missing.get(i).copied().unwrap_or(0.0) != 0.0, gain);
        }
    }
    Ok(if matches!(leaf, Leaf::Targets(_)) { targets } else { classes })
}

/// One histogram-gradient-boosting `TreePredictor`: nodes records with value / left / right.
fn hist_tree(t: &mut Trees, k: usize, pred: &Value, class: usize) -> Result<()> {
    // Categorical splits: the categories in the node's raw bitset go left (8 × u32 words each).
    let bitsets = arr(pred, "raw_left_cat_bitsets").map(|a| a.values).unwrap_or_default();
    let nodes = arr(pred, "nodes").filter(|a| !a.fields.is_empty()).ok_or_else(|| Error::new("TreePredictor.nodes is not a record array"))?;
    let get = |f: &str| nodes.field(f).ok_or_else(|| Error::new(format!("TreePredictor.nodes has no field {f}")));
    let (value, feature, thr, left, right, is_leaf) = (get("value")?, get("feature_idx")?, get("num_threshold")?, get("left")?, get("right")?, get("is_leaf")?);
    let missing = nodes.field("missing_go_to_left").unwrap_or_default();
    let categorical = nodes.field("is_categorical").unwrap_or_default();
    let gain = nodes.field("gain").unwrap_or_default();
    let bitset_idx = nodes.field("bitset_idx").unwrap_or_default();
    let n = value.len();
    let mut extra = n;
    if t.nodes() + n > MAX_TREE_NODES || [feature.len(), thr.len(), left.len(), right.len(), is_leaf.len()].iter().any(|&l| l != n) {
        bail!("a TreePredictor's node fields disagree or the ensemble is too large");
    }
    for i in 0..n {
        if is_leaf[i] != 0.0 {
            t.leaf(k, i, &[(class, value[i])]);
            continue;
        }
        let (l, r) = (left[i] as usize, right[i] as usize);
        if l >= n || r >= n {
            bail!("a tree node points outside the tree");
        }
        if categorical.get(i).copied().unwrap_or(0.0) != 0.0 {
            // x == c1 ? left : x == c2 ? left : … : right; NaN follows missing_go_to_left.
            let at = bitset_idx.get(i).copied().unwrap_or(0.0).max(0.0) as usize * 8;
            let words = bitsets.get(at..at + 8).ok_or_else(|| Error::new("a categorical split points outside raw_left_cat_bitsets"))?;
            let mut cats: Vec<f64> = (0..256).filter(|&c| (words[c / 32] as u64) >> (c % 32) & 1 == 1).map(|c| c as f64).collect();
            if cats.is_empty() {
                cats.push(-0.5);
            }
            let miss = missing.get(i).copied().unwrap_or(0.0) != 0.0;
            let gn = gain.get(i).copied().unwrap_or(0.0).max(0.0);
            for (j, &c) in cats.iter().enumerate() {
                let id = if j == 0 { i } else { extra + j - 1 };
                let next = if j + 1 == cats.len() { r } else { extra + j };
                t.branch(k, id, feature[i].max(0.0) as usize, c, "BRANCH_EQ", l, next, miss, if j == 0 { gn } else { 0.0 });
            }
            extra += cats.len() - 1;
            continue;
        }
        t.branch(k, i, feature[i].max(0.0) as usize, thr[i], "BRANCH_LEQ", l, r, missing.get(i).copied().unwrap_or(0.0) != 0.0, gain.get(i).copied().unwrap_or(0.0).max(0.0));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finish_trees(g: &mut G, est: &Value, x: &str, t: Trees, classifier: bool, classes: usize, how: &str, base: Vec<f64>, prefix: &str) -> Result<Out> {
    let p = |s: &str| format!("{prefix}{s}");
    let mut attrs = t.attrs(if classifier { "class" } else { "target" });
    attrs.insert("post_transform", how);
    if !base.is_empty() {
        attrs.insert("base_values", f32s(&base));
    }
    let out = if classifier {
        let n = class_attrs(est, &mut attrs, g.plain);
        if n == 0 {
            attrs.insert("classlabels_int64s", (0..classes as i64).collect::<Vec<_>>());
        }
        let (label, scores) = (g.temp(&p("label")), g.temp(&p("probabilities")));
        g.node("TreeEnsembleClassifier", &[x], &[&label, &scores], attrs, true);
        Out { names: vec![label, scores], width: classes }
    } else {
        attrs.insert("n_targets", classes.max(1));
        let y = g.temp(&p("variable"));
        g.node("TreeEnsembleRegressor", &[x], &[&y], attrs, true);
        Out { names: vec![y], width: classes.max(1) }
    };
    // Merge for the summaries (first ensemble only: one model per file in practice).
    if g.trees.is_none() {
        g.trees = Some(t);
    }
    Ok(out)
}
