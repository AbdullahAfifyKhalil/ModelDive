//! HDF5 weight files and Keras models.
//!
//! * Any HDF5 file: every numeric dataset becomes a tensor named by its path.
//! * Keras 2 `.h5` (`model_config` attribute + `model_weights` group, or `save_weights` files) and
//!   Keras 3 `.keras` (a zip of `config.json` + `model.weights.h5`, weights under
//!   `layers/<name>/vars/<i>`): tensors per layer, and the layer config lowered to an ONNX-style
//!   graph for Sequential and Functional models of standard layers (channels-last).

use std::collections::HashMap;
use std::path::Path;

use super::memory::{read_file, MemorySource};
use crate::codec::hdf5::{self, File, Value};
use crate::{bail, obj, Error, Json, Result};

const MAX_DATASETS: usize = 100_000;

fn value_json(v: &Value) -> Json {
    match v {
        Value::Numbers(n) if n.len() == 1 => Json::Float(n[0]),
        Value::Numbers(n) => Json::Array(n.iter().take(64).map(|&x| Json::Float(x)).collect()),
        Value::Strings(s) if s.len() == 1 => Json::Str(s[0].chars().take(4000).collect()),
        Value::Strings(s) => Json::Array(s.iter().take(64).map(|x| Json::Str(x.clone())).collect()),
        Value::Other(t) => Json::Str(format!("<{t}>")),
    }
}

/// Read every numeric dataset of an HDF5 buffer into a source; returns it and the root object.
fn load_h5(path: &Path, bytes: &[u8], format: &str) -> Result<(MemorySource, hdf5::Object)> {
    let file = File::open(bytes)?;
    let root = file.object(file.root())?;
    let mut source = MemorySource::new(path, format);
    let mut budget = hdf5::ReadBudget::new(bytes.len());
    for (name, obj) in file.datasets(MAX_DATASETS)? {
        let shape = obj.shape.clone().unwrap_or_default();
        let dtype = obj.dtype.as_ref().map_or("?".into(), hdf5::Dtype::name);
        let size = obj.dtype.as_ref().map_or(0, |d| d.size) as u64;
        let numel: u64 = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).unwrap_or(u64::MAX);
        let nbytes = numel.saturating_mul(size);
        match budget.values(&file, &obj) {
            Ok(v) => source.push(name, shape, &dtype, nbytes, v),
            Err(e) => source.push_unreadable(name, shape, &dtype, nbytes, &e.0),
        }
    }
    let attrs: Vec<(String, Json)> = root.attributes.iter().filter(|(k, _)| k != "model_config" && k != "training_config").map(|(k, v)| (k.clone(), value_json(v))).collect();
    source.metadata = Json::Object(attrs);
    Ok((source, root))
}

/// Open an HDF5 file: a Keras model when it carries a Keras config or layer list, else plain.
pub fn open_h5(path: &Path) -> Result<MemorySource> {
    let mapped = crate::map::Mapping::open(path).ok().filter(|m| (m.bytes().len() as u64) <= super::memory::MAX_MEMORY_FILE);
    let owned = if mapped.is_none() { Some(read_file(path)?) } else { None };
    let bytes: &[u8] = match (&mapped, &owned) {
        (Some(m), _) => m.bytes(),
        (_, Some(v)) => v.as_slice(),
        _ => &[],
    };
    let file = File::open(bytes)?;
    let root = file.object(file.root())?;
    let keras = root.attr("model_config").is_some() || root.attr("layer_names").is_some() || root.attr("keras_version").is_some();
    let (mut source, root) = load_h5(path, bytes, if keras { "keras" } else { "hdf5" })?;
    if !keras {
        return Ok(source);
    }
    let config = root.attr("model_config").and_then(Value::text).and_then(|t| Json::parse(&t).ok());
    // Layer weight order: the `weight_names` attribute of each layer group.
    let prefix = if source.tensors.iter().any(|t| t.name.starts_with("model_weights/")) { "model_weights/" } else { "" };
    let mut per_layer: HashMap<String, Vec<String>> = HashMap::new();
    let layer_group = |name: &str| file.lookup(&format!("{prefix}{name}")).ok();
    let names: Vec<String> = file
        .lookup(prefix.trim_end_matches('/'))
        .ok()
        .and_then(|g| g.attr("layer_names").map(Value::strings))
        .unwrap_or_default();
    for layer in &names {
        if let Some(g) = layer_group(layer) {
            let order = g.attr("weight_names").map(Value::strings).unwrap_or_default();
            per_layer.insert(layer.clone(), order.into_iter().map(|w| format!("{prefix}{layer}/{w}")).collect());
        }
    }
    if let Some(c) = &config {
        source.config = c.clone();
        match lower(c, &|layer: &str| per_layer.get(layer).cloned().unwrap_or_default(), &source) {
            Ok(g) => source.graph = Some(g),
            Err(e) => source.metadata.insert("graph_note", e.0),
        }
    }
    source.metadata.insert("opsets", obj! { "ai.onnx" => 17 });
    Ok(source)
}

/// Open a Keras 3 `.keras` archive.
pub fn open_keras(path: &Path) -> Result<MemorySource> {
    let blob = crate::blob::Blob::open(path)?;
    let zip = super::zip::Zip::open(&blob)?;
    let entry = |n: &str| zip.find(n).ok_or_else(|| Error::new(format!("The .keras archive has no {n}")));
    let config_text = entry("config.json")?.read_all(&blob)?;
    let config = Json::parse(&String::from_utf8_lossy(&config_text)).map_err(|_| Error::new("The .keras config.json is not valid JSON"))?;
    let weights = entry("model.weights.h5")?.read_all(&blob)?;
    let (mut source, _) = load_h5(path, &weights, "keras")?;
    if let Some(meta) = zip.find("metadata.json").and_then(|e| e.read_all(&blob).ok()).and_then(|t| Json::parse(&String::from_utf8_lossy(&t)).ok()) {
        source.metadata = meta;
    }
    // Weights live under layers/<name>/vars/<i> or nested layers/<parent>/<sublayer>/vars/<i>.
    // Key by the full relative path before `/vars` so identically named sublayers (e.g.
    // `mha_0/query_dense` vs `mha_1/query_dense`) never collide, while top-level `layers/<name>`
    // also remains accessible by `<name>`.
    let mut per_layer: HashMap<String, Vec<(usize, String)>> = HashMap::new();
    for t in &source.tensors {
        let parts: Vec<&str> = t.name.split('/').collect();
        if let Some(v) = parts.iter().position(|p| *p == "vars") {
            if v >= 1 {
                let index = parts.get(v + 1).and_then(|i| i.parse().ok()).unwrap_or(0);
                let full_key = parts[..v].join("/");
                per_layer.entry(full_key.clone()).or_default().push((index, t.name.clone()));
                if let Some(rel) = full_key.strip_prefix("layers/") {
                    per_layer.entry(rel.to_string()).or_default().push((index, t.name.clone()));
                } else if v == 1 {
                    per_layer.entry(parts[0].to_string()).or_default().push((index, t.name.clone()));
                }
            }
        }
    }
    let per_layer: HashMap<String, Vec<String>> = per_layer
        .into_iter()
        .map(|(k, mut v)| {
            v.sort();
            v.dedup();
            (k, v.into_iter().map(|(_, n)| n).collect())
        })
        .collect();
    source.config = config.clone();
    match lower(
        &config,
        &|layer: &str| {
            per_layer
                .get(&format!("layers/{layer}"))
                .or_else(|| per_layer.get(layer))
                .cloned()
                .unwrap_or_default()
        },
        &source,
    ) {
        Ok(g) => source.graph = Some(g),
        Err(e) => source.metadata.insert("graph_note", e.0),
    }
    source.metadata.insert("opsets", obj! { "ai.onnx" => 17 });
    Ok(source)
}

struct Builder<'a> {
    nodes: Vec<Json>,
    count: usize,
    source: &'a MemorySource,
}

impl Builder<'_> {
    fn node(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json) {
        let name = format!("{op}_{}", self.nodes.len());
        self.nodes.push(obj! { "name" => name, "op" => op, "inputs" => inputs.to_vec(), "outputs" => outputs.to_vec(), "attrs" => attrs });
    }
    fn temp(&mut self, hint: &str) -> String {
        self.count += 1;
        format!("{hint}__k{}", self.count)
    }
    fn constant(&mut self, hint: &str, shape: Vec<i64>, values: Vec<f32>) -> String {
        let name = self.temp(hint);
        self.node("Constant", &[], &[&name], obj! { "value" => obj! { "tensor" => shape, "dtype" => "float32", "values" => values } });
        name
    }
    fn unary(&mut self, op: &str, x: &str, attrs: Json) -> String {
        let y = self.temp(x);
        self.node(op, &[x], &[&y], attrs);
        y
    }
    fn binary(&mut self, op: &str, a: &str, b: &str) -> String {
        let y = self.temp(a);
        self.node(op, &[a, b], &[&y], Json::object());
        y
    }
    fn transpose(&mut self, x: &str, perm: &[i64]) -> String {
        self.unary("Transpose", x, obj! { "perm" => perm.to_vec() })
    }
    fn reshape(&mut self, x: &str, shape: &[i64]) -> String {
        let s = self.constant("shape", vec![shape.len() as i64], shape.iter().map(|&d| d as f32).collect());
        self.binary("Reshape", x, &s)
    }
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        self.source.get(name).map(<[f32]>::to_vec).ok_or_else(|| Error::new(format!("weight {name} is missing")))
    }
    fn shape(&self, name: &str) -> Vec<i64> {
        self.source.tensors.iter().find(|t| t.name == name).map(|t| t.shape.iter().map(|&d| d as i64).collect()).unwrap_or_default()
    }
    fn activation(&mut self, x: &str, act: &str) -> Result<String> {
        Ok(match act {
            "" | "linear" | "None" => x.to_string(),
            "relu" => self.unary("Relu", x, Json::object()),
            "sigmoid" => self.unary("Sigmoid", x, Json::object()),
            "tanh" => self.unary("Tanh", x, Json::object()),
            "softmax" => self.unary("Softmax", x, obj! { "axis" => -1 }),
            "elu" => self.unary("Elu", x, obj! { "alpha" => 1.0 }),
            "selu" => self.unary("Selu", x, Json::object()),
            "softplus" => self.unary("Softplus", x, Json::object()),
            "softsign" => self.unary("Softsign", x, Json::object()),
            "gelu" => self.unary("Gelu", x, Json::object()),
            "exponential" => self.unary("Exp", x, Json::object()),
            "swish" | "silu" => {
                let s = self.unary("Sigmoid", x, Json::object());
                self.binary("Mul", x, &s)
            }
            "relu6" => {
                let lo = self.constant("lo", vec![], vec![0.0]);
                let hi = self.constant("hi", vec![], vec![6.0]);
                let y = self.temp(x);
                self.node("Clip", &[x, &lo, &hi], &[&y], Json::object());
                y
            }
            other => bail!("activation {other} is not supported"),
        })
    }
}

fn cfg_str<'a>(c: &'a Json, key: &str) -> &'a str {
    c.get(key).and_then(Json::as_str).unwrap_or("")
}
fn cfg_ints(c: &Json, key: &str, n: usize, default: i64) -> Vec<i64> {
    match c.get(key) {
        Some(Json::Array(a)) if !a.is_empty() => a.iter().map(|v| v.as_i64().unwrap_or(default)).collect(),
        Some(Json::Array(_)) => vec![default; n],
        Some(v) => vec![v.as_i64().unwrap_or(default); n],
        None => vec![default; n],
    }
}
/// An activation given as a name or (Keras 3) as a serialised object.
fn cfg_activation(c: &Json) -> String {
    match c.get("activation") {
        Some(Json::Str(s)) => s.clone(),
        Some(o @ Json::Object(_)) => o.at(&["config", "name"]).or_else(|| o.get("class_name")).and_then(Json::as_str).unwrap_or("linear").to_string(),
        _ => "linear".into(),
    }
}

/// Names of the layers feeding a functional layer (first call only).
fn inbound(layer: &Json) -> Vec<String> {
    let Some(nodes) = layer.get("inbound_nodes").and_then(Json::as_array) else { return Vec::new() };
    let Some(first) = nodes.first() else { return Vec::new() };
    match first {
        // Keras 2: [["name", node, tensor, {}], ...]
        Json::Array(items) => items.iter().filter_map(|i| i.as_array().and_then(|a| a.first()).and_then(Json::as_str).map(str::to_string)).collect(),
        // Keras 3: {"args": [keras_tensor | [keras_tensor, ...]], "kwargs": {}}
        Json::Object(_) => {
            let mut out = Vec::new();
            fn collect(v: &Json, out: &mut Vec<String>) {
                if let Some(h) = v.at(&["config", "keras_history"]).and_then(Json::as_array) {
                    if let Some(n) = h.first().and_then(Json::as_str) {
                        out.push(n.to_string());
                    }
                    return;
                }
                if let Some(a) = v.as_array() {
                    a.iter().for_each(|x| collect(x, out));
                }
            }
            if let Some(args) = first.get("args") {
                collect(args, &mut out);
            }
            out
        }
        _ => Vec::new(),
    }
}

fn input_shape(c: &Json) -> Option<Vec<i64>> {
    let s = c.get("batch_input_shape").or_else(|| c.get("batch_shape"))?.as_array()?;
    Some(s.iter().map(|d| d.as_i64().unwrap_or(-1)).collect())
}

/// Lower a Keras model config to a graph. `weights(layer)` lists a layer's tensors in order.
pub fn lower(config: &Json, weights: &dyn Fn(&str) -> Vec<String>, source: &MemorySource) -> Result<Json> {
    let class = cfg_str(config, "class_name");
    let inner = config.get("config").ok_or_else(|| Error::new("the Keras config has no layers"))?;
    let layers = inner.get("layers").and_then(Json::as_array).ok_or_else(|| Error::new("the Keras config has no layer list"))?;
    let sequential = class == "Sequential";
    let mut b = Builder { nodes: Vec::new(), count: 0, source };
    let mut inputs = Vec::new();
    let mut produced: HashMap<String, String> = HashMap::new();
    let mut last = String::new();
    if sequential {
        let shape = layers.first().and_then(|l| l.get("config")).and_then(input_shape).or_else(|| {
            inner.at(&["build_config", "input_shape"]).and_then(Json::as_array).map(|a| a.iter().map(|d| d.as_i64().unwrap_or(-1)).collect())
        });
        let shape = shape.ok_or_else(|| Error::new("the Sequential model does not record its input shape"))?;
        inputs.push(obj! { "name" => "input", "shape" => shape });
        last = "input".into();
    } else if class != "Functional" && class != "Model" {
        bail!("Keras model class {class} is not lowered (Sequential and Functional are)");
    }
    for layer in layers {
        let lc = layer.get("class_name").and_then(Json::as_str).unwrap_or("");
        let c = layer.get("config").cloned().unwrap_or_else(Json::object);
        let name = layer.get("name").and_then(Json::as_str).unwrap_or_else(|| cfg_str(&c, "name")).to_string();
        let srcs: Vec<String> = if sequential {
            vec![last.clone()]
        } else {
            inbound(layer).iter().map(|n| produced.get(n).cloned().ok_or_else(|| Error::new(format!("layer {name} reads {n}, which is not produced earlier")))).collect::<Result<_>>()?
        };
        if lc == "InputLayer" {
            if !sequential {
                let shape = input_shape(&c).unwrap_or_default();
                inputs.push(obj! { "name" => name.clone(), "shape" => shape });
                produced.insert(name.clone(), name.clone());
            }
            continue;
        }
        let x = srcs.first().cloned().ok_or_else(|| Error::new(format!("layer {name} has no input")))?;
        let w = weights(&name);
        let wv = |i: usize| -> Result<String> { w.get(i).cloned().ok_or_else(|| Error::new(format!("layer {name} is missing weight {i}"))) };
        let use_bias = c.get("use_bias").and_then(Json::as_bool).unwrap_or(true);
        let y = match lc {
            "Dense" => {
                let mut y = b.binary("MatMul", &x, &wv(0)?);
                if use_bias {
                    y = b.binary("Add", &y, &wv(1)?);
                }
                b.activation(&y, &cfg_activation(&c))?
            }
            "Conv2D" | "DepthwiseConv2D" | "Conv1D" => {
                let one_d = lc == "Conv1D";
                let rank = if one_d { 1 } else { 2 };
                if cfg_str(&c, "data_format") == "channels_first" {
                    bail!("channels_first convolutions are not lowered");
                }
                let kernel = wv(0)?;
                let ks = b.shape(&kernel);
                let xn = b.transpose(&x, if one_d { &[0, 2, 1] } else { &[0, 3, 1, 2] });
                let (wt, group) = if lc == "DepthwiseConv2D" {
                    // [H, W, C, M] -> [C, M, H, W] -> [C*M, 1, H, W]
                    let t = b.transpose(&kernel, &[2, 3, 0, 1]);
                    let (h, wd, ch, m) = (ks.first().copied().unwrap_or(1), ks.get(1).copied().unwrap_or(1), ks.get(2).copied().unwrap_or(1), ks.get(3).copied().unwrap_or(1));
                    (b.reshape(&t, &[ch * m, 1, h, wd]), ch)
                } else if one_d {
                    (b.transpose(&kernel, &[2, 1, 0]), cfg_ints(&c, "groups", 1, 1).first().copied().unwrap_or(1))
                } else {
                    (b.transpose(&kernel, &[3, 2, 0, 1]), cfg_ints(&c, "groups", 1, 1).first().copied().unwrap_or(1))
                };
                let k: Vec<i64> = if one_d { vec![ks.first().copied().unwrap_or(1)] } else { vec![ks.first().copied().unwrap_or(1), ks.get(1).copied().unwrap_or(1)] };
                let mut attrs = obj! { "strides" => cfg_ints(&c, "strides", rank, 1), "dilations" => cfg_ints(&c, "dilation_rate", rank, 1), "kernel_shape" => k, "group" => group };
                match cfg_str(&c, "padding") {
                    "same" => attrs.insert("auto_pad", "SAME_UPPER"),
                    "valid" | "" => attrs.insert("pads", vec![0i64; 2 * rank]),
                    p => bail!("padding {p} is not lowered"),
                }
                let y = b.temp(&name);
                if use_bias {
                    let bias = wv(1)?;
                    b.node("Conv", &[&xn, &wt, &bias], &[&y], attrs);
                } else {
                    b.node("Conv", &[&xn, &wt], &[&y], attrs);
                }
                let yt = b.transpose(&y, if one_d { &[0, 2, 1] } else { &[0, 2, 3, 1] });
                b.activation(&yt, &cfg_activation(&c))?
            }
            "MaxPooling2D" | "AveragePooling2D" | "MaxPooling1D" | "AveragePooling1D" => {
                let one_d = lc.ends_with("1D");
                let rank = if one_d { 1 } else { 2 };
                let pool = cfg_ints(&c, "pool_size", rank, 2);
                let strides = match c.get("strides") {
                    Some(Json::Null) | None => pool.clone(),
                    _ => cfg_ints(&c, "strides", rank, 2),
                };
                let xn = b.transpose(&x, if one_d { &[0, 2, 1] } else { &[0, 3, 1, 2] });
                let mut attrs = obj! { "kernel_shape" => pool, "strides" => strides, "count_include_pad" => 0 };
                if cfg_str(&c, "padding") == "same" {
                    attrs.insert("auto_pad", "SAME_UPPER");
                }
                let y = b.unary(if lc.starts_with("Max") { "MaxPool" } else { "AveragePool" }, &xn, attrs);
                b.transpose(&y, if one_d { &[0, 2, 1] } else { &[0, 2, 3, 1] })
            }
            "GlobalAveragePooling2D" | "GlobalMaxPooling2D" | "GlobalAveragePooling1D" | "GlobalMaxPooling1D" => {
                let axes: Vec<i64> = if lc.ends_with("1D") { vec![1] } else { vec![1, 2] };
                let keep = i64::from(c.get("keepdims").and_then(Json::as_bool).unwrap_or(false));
                if lc.contains("Max") {
                    b.unary("ReduceMax", &x, obj! { "axes" => axes, "keepdims" => keep })
                } else {
                    b.unary("ReduceMean", &x, obj! { "axes" => axes, "keepdims" => keep })
                }
            }
            "Flatten" => b.unary("Flatten", &x, obj! { "axis" => 1 }),
            "Reshape" => {
                let mut target = vec![0i64];
                target.extend(cfg_ints(&c, "target_shape", 0, -1));
                b.reshape(&x, &target)
            }
            "Dropout" | "SpatialDropout1D" | "SpatialDropout2D" | "GaussianNoise" | "GaussianDropout" | "AlphaDropout" | "ActivityRegularization" => x.clone(),
            "Activation" => b.activation(&x, &cfg_activation(&c))?,
            "ReLU" => {
                let max = c.get("max_value").and_then(Json::as_f64);
                match max {
                    Some(m) => {
                        let lo = b.constant("lo", vec![], vec![0.0]);
                        let hi = b.constant("hi", vec![], vec![m as f32]);
                        let y = b.temp(&name);
                        b.node("Clip", &[&x, &lo, &hi], &[&y], Json::object());
                        y
                    }
                    None => b.unary("Relu", &x, Json::object()),
                }
            }
            "LeakyReLU" => {
                let alpha = c.get("negative_slope").or_else(|| c.get("alpha")).and_then(Json::as_f64).unwrap_or(0.3);
                b.unary("LeakyRelu", &x, obj! { "alpha" => alpha })
            }
            "Softmax" => b.unary("Softmax", &x, obj! { "axis" => -1 }),
            "BatchNormalization" => {
                let eps = c.get("epsilon").and_then(Json::as_f64).unwrap_or(1e-3) as f32;
                let scale_on = c.get("scale").and_then(Json::as_bool).unwrap_or(true);
                let center_on = c.get("center").and_then(Json::as_bool).unwrap_or(true);
                let mut k = 0;
                let mut next = || {
                    k += 1;
                    k - 1
                };
                let gamma = if scale_on { Some(b.values(&wv(next())?)?) } else { None };
                let beta = if center_on { Some(b.values(&wv(next())?)?) } else { None };
                let mean = b.values(&wv(next())?)?;
                let var = b.values(&wv(next())?)?;
                let n = mean.len();
                let scale: Vec<f32> = (0..n).map(|i| gamma.as_ref().map_or(1.0, |g| g.get(i).copied().unwrap_or(1.0)) / (var.get(i).copied().unwrap_or(1.0) + eps).sqrt()).collect();
                let shift: Vec<f32> = (0..n).map(|i| beta.as_ref().map_or(0.0, |v| v.get(i).copied().unwrap_or(0.0)) - mean[i] * scale[i]).collect();
                let s = b.constant("bn_scale", vec![n as i64], scale);
                let t = b.constant("bn_shift", vec![n as i64], shift);
                let m = b.binary("Mul", &x, &s);
                b.binary("Add", &m, &t)
            }
            "LayerNormalization" => {
                let eps = c.get("epsilon").and_then(Json::as_f64).unwrap_or(1e-3);
                let (g, bt) = (wv(0)?, wv(1)?);
                let y = b.temp(&name);
                b.node("LayerNormalization", &[&x, &g, &bt], &[&y], obj! { "axis" => -1, "epsilon" => eps });
                y
            }
            "Embedding" => b.binary("Gather", &wv(0)?, &x),
            "Add" | "Multiply" | "Subtract" | "Maximum" | "Minimum" | "Average" => {
                let op = match lc { "Add" | "Average" => "Add", "Multiply" => "Mul", "Subtract" => "Sub", "Maximum" => "Max", _ => "Min" };
                let mut acc = x.clone();
                for s in &srcs[1..] {
                    acc = b.binary(op, &acc, s);
                }
                if lc == "Average" {
                    let d = b.constant("count", vec![], vec![srcs.len() as f32]);
                    acc = b.binary("Div", &acc, &d);
                }
                acc
            }
            "Concatenate" => {
                let axis = c.get("axis").and_then(Json::as_i64).unwrap_or(-1);
                let refs: Vec<&str> = srcs.iter().map(String::as_str).collect();
                let y = b.temp(&name);
                b.node("Concat", &refs, &[&y], obj! { "axis" => axis });
                y
            }
            "ZeroPadding2D" => {
                let p = cfg_ints(&c, "padding", 2, 1);
                let (top, bottom, left, right) = match p.len() {
                    4 => (p[0], p[1], p[2], p[3]),
                    2 => (p[0], p[0], p[1], p[1]),
                    _ => {
                        let d = p.first().copied().unwrap_or(1);
                        (d, d, d, d)
                    }
                };
                let pads = b.constant("pads", vec![8], vec![0.0, top as f32, left as f32, 0.0, 0.0, bottom as f32, right as f32, 0.0]);
                b.binary("Pad", &x, &pads)
            }
            "LSTM" | "GRU" => {
                let units = c.get("units").and_then(Json::as_i64).unwrap_or(0);
                if units <= 0 || c.get("go_backwards").and_then(Json::as_bool) == Some(true) || c.get("stateful").and_then(Json::as_bool) == Some(true) {
                    bail!("layer {name}: a {lc} that is backwards, stateful or has no units");
                }
                if cfg_activation(&c) != "tanh" || !matches!(c.get("recurrent_activation").and_then(Json::as_str).unwrap_or("sigmoid"), "sigmoid") {
                    bail!("layer {name}: {lc} activations other than tanh/sigmoid are not lowered");
                }
                // Keras 3 keeps the cell's weights under layers/<name>/cell/vars/<i>.
                let cell = |i: usize| -> Result<String> {
                    let n = format!("layers/{name}/cell/vars/{i}");
                    if b.source.get(&n).is_some() { Ok(n) } else { wv(i) }
                };
                let (kn, rn) = (cell(0)?, cell(1)?);
                let (k, r) = (b.values(&kn)?, b.values(&rn)?);
                let u = units as usize;
                let gates = if lc == "LSTM" { 4 } else { 3 };
                let f = k.len() / (gates * u).max(1);
                if f == 0 || k.len() != f * gates * u || r.len() != u * gates * u {
                    bail!("layer {name}: {lc} weights do not match {units} units");
                }
                // Keras gate order: LSTM i f c o, GRU z r h; ONNX: LSTM i o f c, GRU z r h.
                let order: Vec<usize> = if lc == "LSTM" { vec![0, 3, 1, 2] } else { vec![0, 1, 2] };
                let rows = |m: &[f32], width: usize| -> Vec<f32> {
                    let mut out = Vec::with_capacity(m.len());
                    for &g in &order {
                        for j in 0..u {
                            for i in 0..width {
                                out.push(m[i * gates * u + g * u + j]);
                            }
                        }
                    }
                    out
                };
                let w = b.constant("W", vec![1, (gates * u) as i64, f as i64], rows(&k, f));
                let rr = b.constant("R", vec![1, (gates * u) as i64, units], rows(&r, u));
                let bias: Vec<f32> = if use_bias { b.values(&cell(2)?)? } else { Vec::new() };
                let pick = |v: &[f32]| -> Vec<f32> { order.iter().flat_map(|&g| v.get(g * u..(g + 1) * u).unwrap_or(&[]).to_vec()).collect() };
                let reset_after = lc == "GRU" && c.get("reset_after").and_then(Json::as_bool).unwrap_or(true);
                let mut bvals = vec![0f32; 2 * gates * u];
                if bias.len() == gates * u {
                    bvals[..gates * u].copy_from_slice(&pick(&bias));
                } else if reset_after && bias.len() == 2 * gates * u {
                    bvals[..gates * u].copy_from_slice(&pick(&bias[..gates * u]));
                    bvals[gates * u..].copy_from_slice(&pick(&bias[gates * u..]));
                } else if !bias.is_empty() {
                    bail!("layer {name}: a {lc} bias of {} values", bias.len());
                }
                let bb = b.constant("B", vec![1, (2 * gates * u) as i64], bvals);
                let xt = b.transpose(&x, &[1, 0, 2]);
                let (yall, ylast) = (b.temp(&name), b.temp(&name));
                let mut attrs = obj! { "hidden_size" => units };
                if lc == "GRU" {
                    attrs.insert("linear_before_reset", i64::from(reset_after));
                }
                b.node(lc, &[&xt, &w, &rr, &bb], &[&yall, &ylast], attrs);
                if c.get("return_sequences").and_then(Json::as_bool) == Some(true) {
                    let ax = b.constant("axes", vec![1], vec![1.0]);
                    let sq = b.binary("Squeeze", &yall, &ax);
                    b.transpose(&sq, &[1, 0, 2])
                } else {
                    let ax = b.constant("axes", vec![1], vec![0.0]);
                    b.binary("Squeeze", &ylast, &ax)
                }
            }
            "MultiHeadAttention" | "Attention" => {
                let query = x.clone();
                let value = srcs.get(1).cloned().unwrap_or_else(|| x.clone());
                let key = srcs.get(2).cloned().unwrap_or_else(|| value.clone());
                if lc == "Attention" {
                    // Dot-product attention (Luong): softmax(q kᵀ [× scale]) v.
                    if c.get("use_scale").and_then(Json::as_bool) == Some(true) || c.get("score_mode").and_then(Json::as_str).is_some_and(|m| m != "dot") {
                        bail!("layer {name}: scaled or concat-scored Attention is not lowered");
                    }
                    let kt = b.transpose(&key, &[0, 2, 1]);
                    let sc = b.binary("MatMul", &query, &kt);
                    let p = b.unary("Softmax", &sc, obj! { "axis" => -1 });
                    b.binary("MatMul", &p, &value)
                } else {
                    let heads = c.get("num_heads").and_then(Json::as_i64).unwrap_or(1).max(1);
                    let kd = c.get("key_dim").and_then(Json::as_i64).unwrap_or(1).max(1);
                    let vd = c.get("value_dim").and_then(Json::as_i64).unwrap_or(kd);
                    let part = |b: &mut Builder, sub: &str, x: &str, dim: i64| -> Result<String> {
                        let (kn, bn) = (format!("layers/{name}/{sub}/vars/0"), format!("layers/{name}/{sub}/vars/1"));
                        let din = b.shape(&kn).first().copied().unwrap_or(0);
                        let wk = b.reshape(&kn, &[din, heads * dim]);
                        let mut y = b.binary("MatMul", x, &wk);
                        if use_bias {
                            let bk = b.reshape(&bn, &[heads * dim]);
                            y = b.binary("Add", &y, &bk);
                        }
                        let y = b.reshape(&y, &[0, 0, heads, dim]);
                        Ok(b.transpose(&y, &[0, 2, 1, 3]))
                    };
                    let q = part(&mut b, "query_dense", &query, kd)?;
                    let k = part(&mut b, "key_dense", &key, kd)?;
                    let v = part(&mut b, "value_dense", &value, vd)?;
                    let scale = b.constant("scale", vec![], vec![1.0 / (kd as f32).sqrt()]);
                    let q = b.binary("Mul", &q, &scale);
                    let kt = b.transpose(&k, &[0, 1, 3, 2]);
                    let sc = b.binary("MatMul", &q, &kt);
                    let p = b.unary("Softmax", &sc, obj! { "axis" => -1 });
                    let ctx = b.binary("MatMul", &p, &v);
                    let ctx = b.transpose(&ctx, &[0, 2, 1, 3]);
                    let ctx = b.reshape(&ctx, &[0, 0, heads * vd]);
                    let on = format!("layers/{name}/output_dense/vars/0");
                    let dout = b.shape(&on).last().copied().unwrap_or(0);
                    let wo = b.reshape(&on, &[heads * vd, dout]);
                    let mut y = b.binary("MatMul", &ctx, &wo);
                    if use_bias {
                        y = b.binary("Add", &y, &format!("layers/{name}/output_dense/vars/1"));
                    }
                    y
                }
            }
            other => bail!("Keras layer {other} is not lowered yet"),
        };
        // Name the layer's output after the layer.
        b.node("Identity", &[&y], &[&name], Json::object());
        produced.insert(name.clone(), name.clone());
        last = name;
    }
    let outputs: Vec<Json> = if sequential {
        vec![obj! { "name" => last, "shape" => Json::Array(vec![]) }]
    } else {
        let list = inner.get("output_layers").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
        // Keras 2: [["name", 0, 0], ...]; Keras 3 may give one ["name", 0, 0].
        let names: Vec<String> = if list.first().is_some_and(|f| f.as_str().is_some()) {
            list.first().and_then(Json::as_str).map(str::to_string).into_iter().collect()
        } else {
            list.iter().filter_map(|o| o.as_array().and_then(|a| a.first()).and_then(Json::as_str).map(str::to_string)).collect()
        };
        names.into_iter().map(|n| obj! { "name" => n, "shape" => Json::Array(vec![]) }).collect()
    };
    let inputs: Vec<Json> = inputs.into_iter().map(|mut i| {
        if let Some(Json::Array(s)) = i.get("shape").cloned() {
            // An unknown batch is one example; other unknown sizes stay unknown.
            i.insert("shape", Json::Array(s.into_iter().enumerate().map(|(k, d)| match d.as_i64() {
                Some(v) if v > 0 => d,
                _ if k == 0 => Json::Int(1),
                _ => Json::Null,
            }).collect()));
        }
        i
    }).collect();
    Ok(obj! { "nodes" => Json::Array(b.nodes), "inputs" => inputs, "outputs" => outputs })
}
