//! Core ML: `.mlmodel` files (a protobuf `Model`) and `.mlpackage` folders (Manifest.json, an
//! ML Program spec and its weight blob file).
//!
//! - NeuralNetwork / NeuralNetworkClassifier / NeuralNetworkRegressor layers are lowered to ONNX
//!   ops on NCHW tensors (rank-3 [C, H, W] inputs get a batch axis).
//! - ML Programs (MIL) are lowered op by op; `const` values come inline or from `weight.bin`
//!   (blob storage: a 64-byte header, then per blob a 64-byte metadata record whose sentinel is
//!   0xDEADBEEF, with the data's size and offset).
//! - Tree ensembles and GLMs become ONNX-ML trees / linear models, pipelines are chained by
//!   feature name.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::memory::{decode_exact, read_file, MemorySource};
use super::tabular::Trees;
use crate::codec::proto::Msg;
use crate::{bail, obj, Error, Json, Result, Storage};

const MAX_NUMEL: u64 = 1 << 28;
const MAX_DEPTH: usize = 16;

/// A `.mlmodel` spec starts with `specificationVersion` (field 1, varint) and its description.
pub fn sniff(head: &[u8]) -> bool {
    head.len() > 2 && head[0] == 0x08 && head[1] > 0 && head[1] < 0x40
}

pub fn is_package(path: &Path) -> bool {
    path.is_dir() && path.join("Manifest.json").is_file() && path.join("Data").is_dir()
}

// ---------------------------------------------------------------- feature descriptions

struct Feature {
    name: String,
    kind: String,
    shape: Vec<i64>,
    note: String,
}

fn feature(m: &Msg) -> Feature {
    let t = m.msg(3).unwrap_or_default();
    let (kind, shape, note) = if let Some(a) = t.msg(5) {
        let dt = match a.uint(2) {
            65568 => "float32",
            65600 => "float64",
            131104 => "int32",
            131080 => "int8",
            65552 => "float16",
            _ => "array",
        };
        ("multiArray", a.ints(1), dt.to_string())
    } else if let Some(i) = t.msg(4) {
        let cs = match i.uint(3) {
            10 => "grayscale",
            20 => "RGB",
            30 => "BGR",
            40 => "grayscale float16",
            _ => "image",
        };
        let c = if matches!(i.uint(3), 10 | 40) { 1 } else { 3 };
        ("image", vec![c, i.int(2), i.int(1)], cs.to_string())
    } else if t.has(2) {
        ("double", vec![1], String::new())
    } else if t.has(1) {
        ("int64", vec![1], String::new())
    } else if t.has(3) {
        ("string", vec![], String::new())
    } else if t.has(6) {
        ("dictionary", vec![], String::new())
    } else {
        ("other", vec![], String::new())
    };
    Feature { name: m.string(1), kind: kind.into(), shape, note }
}

fn feature_json(f: &Feature) -> Json {
    obj! { "name" => f.name.clone(), "type" => f.kind.clone(), "shape" => f.shape.clone(), "detail" => f.note.clone() }
}

/// Which kind of model a spec holds (Model.Type oneof field numbers).
fn kind_name(model: &Msg) -> &'static str {
    let table: [(u32, &str); 22] = [
        (200, "pipelineClassifier"), (201, "pipelineRegressor"), (202, "pipeline"), (300, "glmRegressor"),
        (301, "supportVectorRegressor"), (302, "treeEnsembleRegressor"), (303, "neuralNetworkRegressor"),
        (400, "glmClassifier"), (401, "supportVectorClassifier"), (402, "treeEnsembleClassifier"),
        (403, "neuralNetworkClassifier"), (404, "kNearestNeighborsClassifier"), (500, "neuralNetwork"),
        (502, "mlProgram"), (555, "customModel"), (556, "linkedModel"), (600, "oneHotEncoder"), (601, "imputer"),
        (602, "featureVectorizer"), (604, "scaler"), (607, "normalizer"), (900, "identity"),
    ];
    table.iter().find(|(n, _)| model.has(*n)).map_or("other", |(_, s)| s)
}

// ---------------------------------------------------------------- graph builder

struct G<'s> {
    nodes: Vec<Json>,
    count: usize,
    shapes: HashMap<String, Vec<i64>>,
    consts: HashMap<String, Vec<f32>>,
    strings: HashMap<String, Vec<String>>,
    source: &'s mut MemorySource,
    blob: Option<Vec<u8>>,
    tabular: bool,
}

impl G<'_> {
    fn node(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json) {
        let name = format!("{op}_{}", self.nodes.len());
        self.nodes.push(obj! { "name" => name, "op" => op, "inputs" => inputs.to_vec(), "outputs" => outputs.to_vec(), "attrs" => attrs });
    }
    fn ml(&mut self, op: &str, input: &str, outputs: &[&str], attrs: Json) {
        let name = format!("{op}_{}", self.nodes.len());
        self.nodes.push(obj! { "name" => name, "op" => op, "domain" => "ai.onnx.ml", "inputs" => vec![input.to_string()], "outputs" => outputs.to_vec(), "attrs" => attrs });
        self.tabular = true;
    }
    fn temp(&mut self, hint: &str) -> String {
        self.count += 1;
        format!("{hint}__t{}", self.count)
    }
    fn constant_named(&mut self, name: &str, shape: Vec<i64>, values: Vec<f32>) {
        self.nodes.push(obj! { "name" => format!("const_{name}"), "op" => "Constant", "inputs" => Json::Array(vec![]), "outputs" => vec![name.to_string()], "attrs" => obj! { "value" => obj! { "tensor" => shape.clone(), "dtype" => "float32", "values" => values.clone() } } });
        self.shapes.insert(name.to_string(), shape);
        self.consts.insert(name.to_string(), values);
    }
    fn constant(&mut self, hint: &str, shape: Vec<i64>, values: Vec<f32>) -> String {
        let name = self.temp(hint);
        self.constant_named(&name, shape, values);
        name
    }
    fn ints(&mut self, v: &[i64]) -> String {
        self.constant("c", vec![v.len() as i64], v.iter().map(|&x| x as f32).collect())
    }
    fn scalar(&mut self, v: f32) -> String {
        self.constant("s", vec![], vec![v])
    }
    fn un(&mut self, op: &str, x: &str, out: &str) {
        self.node(op, &[x], &[out], Json::object());
    }
    fn bin(&mut self, op: &str, a: &str, b: &str, out: &str) {
        self.node(op, &[a, b], &[out], Json::object());
    }
    fn reshape(&mut self, x: &str, shape: &[i64], out: &str) {
        let s = self.ints(shape);
        self.bin("Reshape", x, &s, out);
    }
    /// A weight: a stored tensor when large, a Constant otherwise. Returns its graph name.
    fn weight(&mut self, name: &str, shape: Vec<i64>, values: Vec<f32>) -> String {
        if values.len() > 16 && !self.source.tensors.iter().any(|t| t.name == name) {
            let n = values.len() as u64;
            self.source.push(name, shape.iter().map(|&d| d.max(0) as u64).collect(), "float32", n * 4, values);
            self.shapes.insert(name.to_string(), shape);
            name.to_string()
        } else {
            let unique = if self.consts.contains_key(name) { self.temp(name) } else { name.to_string() };
            self.constant_named(&unique, shape, values);
            unique
        }
    }
    fn values(&self, name: &str) -> Option<Vec<f32>> {
        self.consts.get(name).cloned().or_else(|| self.source.get(name).map(<[f32]>::to_vec))
    }
}

/// Core ML NeuralNetwork WeightParams: float, half, raw (float32) values.
fn weights(m: Option<Msg>) -> Vec<f32> {
    let Some(m) = m else { return Vec::new() };
    let f = m.f32s(1);
    if !f.is_empty() {
        return f;
    }
    if let Some(h) = m.bytes(2).filter(|b| !b.is_empty()) {
        return h.chunks_exact(2).map(|c| crate::dtype::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
    }
    if let Some(r) = m.bytes(30).filter(|b| b.len() % 4 == 0 && !b.is_empty()) {
        return r.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    }
    Vec::new()
}

// ---------------------------------------------------------------- NeuralNetwork layers

fn layer_kind(l: &Msg) -> (u32, &'static str) {
    let table: [(u32, &str); 34] = [
        (100, "convolution"), (120, "pooling"), (130, "activation"), (140, "innerProduct"), (150, "embedding"),
        (160, "batchnorm"), (170, "l2normalize"), (175, "softmax"), (200, "padding"), (210, "upsample"),
        (220, "unary"), (230, "add"), (231, "multiply"), (240, "average"), (245, "scale"), (250, "bias"),
        (260, "max"), (261, "min"), (280, "reduce"), (290, "loadConstant"), (300, "reshape"), (301, "flatten"),
        (310, "permute"), (320, "concat"), (330, "split"), (350, "slice"), (410, "gru"), (420, "uniDirectionalLSTM"),
        (430, "biDirectionalLSTM"), (500, "custom"), (760, "tanh"), (795, "gelu"), (950, "softmaxND"), (1045, "batchedMatmul"),
    ];
    table.iter().find(|(n, _)| l.has(*n)).copied().unwrap_or((0, "other"))
}

/// Lower a NeuralNetwork (field order of NeuralNetwork, NeuralNetworkClassifier/Regressor).
fn lower_nn(g: &mut G, nn: &Msg, inputs: &[Feature], prefix: &str) -> Result<Vec<String>> {
    let layers = nn.msgs(1);
    let mut name_map: HashMap<String, String> = HashMap::new();
    // Inputs get a batch axis: [C, H, W] -> [1, C, H, W], [C] -> [1, C, 1, 1].
    let scalers: HashMap<String, Msg> = nn.msgs(2).into_iter().filter_map(|p| p.msg(10).map(|s| (p.string(1), s))).collect();
    for f in inputs {
        let blob = format!("{prefix}{}", f.name);
        let shape: Vec<i64> = match f.shape.len() {
            3 => vec![-1, f.shape[0], f.shape[1], f.shape[2]],
            1 => vec![-1, f.shape[0], 1, 1],
            _ => vec![-1, f.shape.iter().product::<i64>().max(1), 1, 1],
        };
        let mut cur = g.temp(&blob);
        g.reshape(&f.name, &shape, &cur);
        if let Some(s) = scalers.get(&f.name) {
            let scale = g.scalar(s.f32(10).unwrap_or(1.0));
            let biases = if f.shape.first() == Some(&1) { vec![s.f32(30).unwrap_or(0.0)] } else if f.note == "BGR" { vec![s.f32(20).unwrap_or(0.0), s.f32(21).unwrap_or(0.0), s.f32(22).unwrap_or(0.0)] } else { vec![s.f32(22).unwrap_or(0.0), s.f32(21).unwrap_or(0.0), s.f32(20).unwrap_or(0.0)] };
            let n = biases.len() as i64;
            let b = g.constant("bias", vec![1, n, 1, 1], biases);
            let (m, a) = (g.temp(&blob), g.temp(&blob));
            g.bin("Mul", &cur, &scale, &m);
            g.bin("Add", &m, &b, &a);
            cur = a;
        }
        name_map.insert(f.name.clone(), cur);
    }
    let mut last = Vec::new();
    for l in &layers {
        let lname = l.string(1);
        let ins: Vec<String> = l.strings(2).iter().map(|n| name_map.get(n).cloned().unwrap_or_else(|| format!("{prefix}{n}"))).collect();
        let outs: Vec<String> = l.strings(3).iter().map(|n| format!("{prefix}{n}")).collect();
        let (field, kind) = layer_kind(l);
        let p = l.msg(field).unwrap_or_default();
        let x = ins.first().cloned().unwrap_or_default();
        let out = outs.first().cloned().ok_or_else(|| Error::new(format!("layer {lname} has no output")))?;
        let wname = |s: &str| format!("{prefix}{lname}/{s}");
        match kind {
            "convolution" => {
                let (oc, kc, groups) = (p.int(1), p.int(2), p.int(10).max(1));
                let k = p.ints(20);
                let k = if k.len() == 2 { k } else { vec![3, 3] };
                let w = weights(p.msg(90));
                let deconv = p.bool(60);
                // Deconvolution weights are [kernelChannels, outputChannels / nGroups, kH, kW].
                let wshape = if deconv { vec![kc, oc / groups, k[0], k[1]] } else { vec![oc, kc, k[0], k[1]] };
                let w = g.weight(&wname("weights"), wshape, w);
                if deconv {
                    let strides = p.ints(30);
                    let dil = p.ints(40);
                    let mut attrs = obj! { "kernel_shape" => k.clone(), "strides" => if strides.len() == 2 { strides } else { vec![1, 1] }, "dilations" => if dil.len() == 2 { dil } else { vec![1, 1] }, "group" => groups };
                    let shape = p.ints(100);
                    if shape.len() == 2 {
                        attrs.insert("output_shape", shape);
                    }
                    if p.msg(51).is_some() {
                        attrs.insert("auto_pad", "SAME_UPPER");
                    } else {
                        let b = p.msg(50).and_then(|v| v.msg(1)).map(|a| a.msgs(10)).unwrap_or_default();
                        let edge = |i: usize, f: u32| b.get(i).map_or(0, |e| e.int(f));
                        attrs.insert("pads", vec![edge(0, 1), edge(1, 1), edge(0, 2), edge(1, 2)]);
                    }
                    let mut ins_: Vec<String> = vec![x.clone(), w];
                    if p.bool(70) {
                        ins_.push(g.weight(&wname("bias"), vec![oc], weights(p.msg(91))));
                    }
                    let refs: Vec<&str> = ins_.iter().map(String::as_str).collect();
                    g.node("ConvTranspose", &refs, &[&out], attrs);
                } else {
                let strides = p.ints(30);
                let dil = p.ints(40);
                let mut attrs = obj! { "kernel_shape" => k.clone(), "strides" => if strides.len() == 2 { strides } else { vec![1, 1] }, "dilations" => if dil.len() == 2 { dil } else { vec![1, 1] }, "group" => groups };
                if let Some(same) = p.msg(51) {
                    attrs.insert("auto_pad", if same.uint(1) == 1 { "SAME_LOWER" } else { "SAME_UPPER" });
                } else {
                    let b = p.msg(50).and_then(|v| v.msg(1)).map(|a| a.msgs(10)).unwrap_or_default();
                    let edge = |i: usize, f: u32| b.get(i).map_or(0, |e| e.int(f));
                    attrs.insert("pads", vec![edge(0, 1), edge(1, 1), edge(0, 2), edge(1, 2)]);
                }
                if p.bool(70) {
                    let b = g.weight(&wname("bias"), vec![oc], weights(p.msg(91)));
                    g.node("Conv", &[&x, &w, &b], &[&out], attrs);
                } else {
                    g.node("Conv", &[&x, &w], &[&out], attrs);
                }
                }
            }
            "pooling" => {
                let avg = p.uint(1) == 1;
                if p.uint(1) == 2 {
                    bail!("layer {lname}: L2 pooling is not lowered");
                }
                if p.bool(60) {
                    g.un(if avg { "GlobalAveragePool" } else { "GlobalMaxPool" }, &x, &out);
                } else {
                    let k = p.ints(10);
                    let s = p.ints(20);
                    let mut attrs = obj! { "kernel_shape" => if k.len() == 2 { k } else { vec![2, 2] }, "strides" => if s.len() == 2 { s } else { vec![1, 1] } };
                    if let Some(same) = p.msg(31) {
                        attrs.insert("auto_pad", if same.uint(1) == 1 { "SAME_LOWER" } else { "SAME_UPPER" });
                    } else if p.has(32) {
                        let pa = p.msg(32).map(|v| v.ints(10)).unwrap_or_default();
                        let (h, w) = (pa.first().copied().unwrap_or(0), pa.get(1).copied().unwrap_or(0));
                        attrs.insert("pads", vec![h, w, h, w]);
                        attrs.insert("ceil_mode", 1);
                    } else {
                        let b = p.msg(30).and_then(|v| v.msg(1)).map(|a| a.msgs(10)).unwrap_or_default();
                        let edge = |i: usize, f: u32| b.get(i).map_or(0, |e| e.int(f));
                        attrs.insert("pads", vec![edge(0, 1), edge(1, 1), edge(0, 2), edge(1, 2)]);
                    }
                    if avg {
                        attrs.insert("count_include_pad", i64::from(!p.bool(50)));
                    }
                    g.node(if avg { "AveragePool" } else { "MaxPool" }, &[&x], &[&out], attrs);
                }
            }
            "activation" => lower_activation(g, &p, &x, &out, &wname("alpha"))?,
            "innerProduct" => {
                let (ic, oc) = (p.int(1), p.int(2));
                let w = g.weight(&wname("weights"), vec![oc, ic], weights(p.msg(20)));
                let flat = g.temp(&out);
                g.reshape(&x, &[-1, ic], &flat);
                let y = g.temp(&out);
                if p.bool(10) {
                    let b = g.weight(&wname("bias"), vec![oc], weights(p.msg(21)));
                    g.node("Gemm", &[&flat, &w, &b], &[&y], obj! { "transB" => 1 });
                } else {
                    g.node("Gemm", &[&flat, &w], &[&y], obj! { "transB" => 1 });
                }
                g.reshape(&y, &[-1, oc, 1, 1], &out);
            }
            "batchnorm" => {
                let c = p.int(1);
                if p.bool(5) || p.bool(6) {
                    bail!("layer {lname}: batch norm that computes its own statistics is not lowered");
                }
                let names: Vec<String> = [(15, "gamma"), (16, "beta"), (17, "mean"), (18, "variance")].iter().map(|&(f, n)| g.weight(&wname(n), vec![c], weights(p.msg(f)))).collect();
                g.node("BatchNormalization", &[&x, &names[0], &names[1], &names[2], &names[3]], &[&out], obj! { "epsilon" => p.f32(10).unwrap_or(1e-5) });
            }
            "softmax" => g.node("Softmax", &[&x], &[&out], obj! { "axis" => 1 }),
            "softmaxND" => g.node("Softmax", &[&x], &[&out], obj! { "axis" => p.int(1) }),
            "tanh" => g.un("Tanh", &x, &out),
            "gelu" => {
                if p.uint(1) == 0 {
                    g.un("Gelu", &x, &out);
                } else {
                    g.node("Gelu", &[&x], &[&out], obj! { "approximate" => "tanh" });
                }
            }
            "add" | "multiply" | "max" | "min" | "average" => {
                let op = match kind { "add" | "average" => "Add", "multiply" => "Mul", "max" => "Max", _ => "Min" };
                if ins.len() == 1 {
                    let a = g.scalar(p.f32(1).unwrap_or(if kind == "multiply" { 1.0 } else { 0.0 }));
                    g.bin(op, &x, &a, &out);
                } else {
                    let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
                    let target = if kind == "average" { g.temp(&out) } else { out.clone() };
                    g.node(if op == "Add" { "Sum" } else { op }, &refs, &[&target], Json::object());
                    if kind == "average" {
                        let n = g.scalar(ins.len() as f32);
                        g.bin("Div", &target, &n, &out);
                    }
                }
            }
            "scale" | "bias" => {
                let (shape_field, w_field) = if kind == "scale" { (1, 2) } else { (1, 2) };
                let shape = p.ints(shape_field);
                let s4: Vec<i64> = std::iter::once(1).chain(match shape.len() { 1 => vec![shape[0], 1, 1], 3 => shape.clone(), _ => vec![1, 1, 1] }).collect();
                let w = g.weight(&wname(kind), s4, weights(p.msg(w_field)));
                if kind == "scale" && p.bool(3) {
                    let bs = p.ints(4);
                    let b4: Vec<i64> = std::iter::once(1).chain(match bs.len() { 1 => vec![bs[0], 1, 1], 3 => bs.clone(), _ => vec![1, 1, 1] }).collect();
                    let b = g.weight(&wname("bias"), b4, weights(p.msg(5)));
                    let m = g.temp(&out);
                    g.bin("Mul", &x, &w, &m);
                    g.bin("Add", &m, &b, &out);
                } else {
                    g.bin(if kind == "scale" { "Mul" } else { "Add" }, &x, &w, &out);
                }
            }
            "unary" => {
                let (alpha, eps, shift, scale) = (p.f32(2).unwrap_or(0.0), p.f32(3).unwrap_or(1e-6), p.f32(4).unwrap_or(0.0), p.f32(5).unwrap_or(1.0));
                let (sc, sh) = (g.scalar(scale), g.scalar(shift));
                let (a, b) = (g.temp(&out), g.temp(&out));
                g.bin("Mul", &x, &sc, &a);
                g.bin("Add", &a, &sh, &b);
                match p.uint(1) {
                    0 => g.un("Sqrt", &b, &out),
                    1 | 2 => {
                        let e = g.scalar(eps);
                        let c = g.temp(&out);
                        g.bin("Add", &b, &e, &c);
                        if p.uint(1) == 1 {
                            let d = g.temp(&out);
                            g.un("Sqrt", &c, &d);
                            g.un("Reciprocal", &d, &out);
                        } else {
                            g.un("Reciprocal", &c, &out);
                        }
                    }
                    3 => {
                        let e = g.scalar(alpha);
                        g.bin("Pow", &b, &e, &out);
                    }
                    4 => g.un("Exp", &b, &out),
                    5 => g.un("Log", &b, &out),
                    6 => g.un("Abs", &b, &out),
                    _ => {
                        let e = g.scalar(alpha);
                        g.bin("Max", &b, &e, &out);
                    }
                }
            }
            "flatten" => {
                if p.uint(1) == 1 {
                    let t = g.temp(&out);
                    g.node("Transpose", &[&x], &[&t], obj! { "perm" => vec![0i64, 2, 3, 1] });
                    g.reshape(&t, &[0, -1, 1, 1], &out);
                } else {
                    g.reshape(&x, &[0, -1, 1, 1], &out);
                }
            }
            "reshape" => {
                if p.uint(2) == 1 {
                    bail!("layer {lname}: channel-last reshape is not lowered");
                }
                let t = p.ints(1);
                let t3: Vec<i64> = if t.len() == 4 { t[1..].to_vec() } else { t };
                let shape: Vec<i64> = std::iter::once(-1).chain(t3).collect();
                g.reshape(&x, &shape, &out);
            }
            "concat" => {
                if p.bool(100) {
                    bail!("layer {lname}: sequence concat is not lowered");
                }
                let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
                g.node("Concat", &refs, &[&out], obj! { "axis" => 1 });
            }
            "padding" => {
                let b = p.msg(10).map(|a| a.msgs(10)).unwrap_or_default();
                let edge = |i: usize, f: u32| b.get(i).map_or(0, |e| e.int(f));
                let pads = g.ints(&[0, 0, edge(0, 1), edge(1, 1), 0, 0, edge(0, 2), edge(1, 2)]);
                let (mode, value) = if p.has(2) { ("reflect", 0.0) } else if p.has(3) { ("edge", 0.0) } else { ("constant", p.msg(1).and_then(|c| c.f32(1)).unwrap_or(0.0)) };
                let v = g.scalar(value);
                g.node("Pad", &[&x, &pads, &v], &[&out], obj! { "mode" => mode });
            }
            "upsample" => {
                let f = p.ints(1);
                let (sh, sw) = (f.first().copied().unwrap_or(1) as f32, f.get(1).copied().unwrap_or(1) as f32);
                let scales = g.constant("scales", vec![4], vec![1.0, 1.0, sh, sw]);
                let linear = p.uint(5) == 1;
                let ct = match (linear, p.uint(6)) { (false, _) => "asymmetric", (true, 1) => "align_corners", (true, 2) => "half_pixel", _ => "align_corners" };
                g.node("Resize", &[&x, "", &scales], &[&out], obj! { "mode" => if linear { "linear" } else { "nearest" }, "coordinate_transformation_mode" => ct, "nearest_mode" => "floor" });
            }
            "batchedMatmul" => {
                if p.bool(1) || p.bool(2) {
                    bail!("layer {lname}: transposed batched matmul is not lowered");
                }
                g.bin("MatMul", &x, ins.get(1).map_or(&x, |v| v), &out);
            }
            "permute" => {
                // Axes over (Seq, C, H, W); the batch-1 sequence axis is the graph's batch axis.
                let a = p.ints(1);
                if a.len() != 4 || a[0] != 0 {
                    bail!("layer {lname}: a permute that moves the sequence axis ({a:?})");
                }
                g.node("Transpose", &[&x], &[&out], obj! { "perm" => a });
            }
            "slice" => {
                // SliceLayerParams: startIndex, endIndex (exclusive, negative from the end), stride,
                // axis CHANNEL / HEIGHT / WIDTH.
                let axis = 1 + p.uint(4).min(2) as i64;
                let (start, end, stride) = (p.int(1), p.int(2), p.int(3).max(1));
                let starts = g.ints(&[start]);
                let ends = g.ints(&[if end == 0 { 1 << 31 } else { end }]);
                let axes = g.ints(&[axis]);
                let steps = g.ints(&[stride]);
                g.node("Slice", &[&x, &starts, &ends, &axes, &steps], &[&out], Json::object());
            }
            "embedding" => {
                // W [outputChannels, inputDim]; the input holds indices (one per sequence step).
                let (dim, oc) = (p.int(1), p.int(2));
                let w = g.weight(&wname("weights"), vec![oc, dim], weights(p.msg(20)));
                let wt = g.temp(&out);
                g.node("Transpose", &[&w], &[&wt], obj! { "perm" => vec![1i64, 0] });
                let flat = g.temp(&out);
                g.reshape(&x, &[-1], &flat);
                let idx = g.temp(&out);
                g.node("Cast", &[&flat], &[&idx], obj! { "to" => 7 });
                let e = g.temp(&out);
                g.node("Gather", &[&wt, &idx], &[&e], obj! { "axis" => 0 });
                let e = if p.bool(10) {
                    let b = g.weight(&wname("bias"), vec![oc], weights(p.msg(21)));
                    let eb = g.temp(&out);
                    g.bin("Add", &e, &b, &eb);
                    eb
                } else {
                    e
                };
                g.reshape(&e, &[-1, oc, 1, 1], &out);
            }
            "uniDirectionalLSTM" | "biDirectionalLSTM" | "gru" => {
                // Inputs [S, C, 1, 1] or [S, 1, C, 1, 1] (batch 1) → ONNX LSTM / GRU.
                let bidir = kind == "biDirectionalLSTM";
                let lstm = kind != "gru";
                let (i_size, h_size) = (p.int(1), p.int(2));
                if i_size <= 0 || h_size <= 0 || i_size > 1 << 16 || h_size > 1 << 16 {
                    bail!("layer {lname}: recurrent sizes missing or out of range");
                }
                let parse_acts = |msgs: &[Msg]| -> (Vec<String>, Vec<(f32, f32)>) {
                    let names = msgs
                        .iter()
                        .map(|a| match (40..=41).find(|f| a.has(*f)).or_else(|| [5u32, 10, 30].into_iter().find(|f| a.has(*f))) {
                            Some(40) => "Sigmoid".to_string(),
                            Some(41) => "HardSigmoid".to_string(),
                            Some(30) => "Tanh".to_string(),
                            Some(10) => "Relu".to_string(),
                            Some(5) => "Affine".to_string(),
                            _ => "?".to_string(),
                        })
                        .collect();
                    let hard = msgs.iter().map(|a| a.msg(41).map_or((0.2, 0.5), |h| (h.f32(1).unwrap_or(0.2), h.f32(2).unwrap_or(0.5)))).collect();
                    (names, hard)
                };
                let (mut acts, mut hard) = parse_acts(&p.msgs(10));
                if bidir {
                    let bwd_msgs = p.msgs(11);
                    let (b_acts, b_hard) = parse_acts(&bwd_msgs);
                    if acts.is_empty() {
                        acts = vec!["Sigmoid".into(), "Tanh".into(), "Tanh".into()];
                        hard = vec![(0.2, 0.5); 3];
                    }
                    if b_acts.is_empty() {
                        acts.extend(["Sigmoid".into(), "Tanh".into(), "Tanh".into()]);
                        hard.extend([(0.2, 0.5); 3]);
                    } else {
                        acts.extend(b_acts);
                        hard.extend(b_hard);
                    }
                }
                if acts.iter().any(|a| a == "?" || a == "Affine") {
                    bail!("layer {lname}: recurrent activations {acts:?} are not lowered");
                }
                let (h, i) = (h_size as usize, i_size as usize);
                // Per direction: (W, R, B, P) in ONNX gate order.
                let lp_msg = if lstm { p.msg(15).unwrap_or_default() } else { Msg::default() };
                let (seq_out, has_bias, reverse) = if lstm {
                    (lp_msg.bool(10), lp_msg.bool(20), !bidir && p.bool(100))
                } else {
                    (p.bool(15), p.bool(20), p.bool(100))
                };
                let _forget_bias = lstm && lp_msg.bool(30);
                let peep = lstm && lp_msg.bool(40);
                let coupled = lstm && lp_msg.bool(50);
                let cell_clip = if lstm {
                    let raw = lp_msg.f32(60).unwrap_or(0.0);
                    if raw > 0.0 { raw } else { 50.0 }
                } else {
                    0.0
                };
                let dirs: Vec<Msg> = if lstm {
                    if bidir { p.msgs(20) } else { p.msg(20).into_iter().collect() }
                } else {
                    vec![p.clone()]
                };
                if dirs.is_empty() || (bidir && dirs.len() != 2) {
                    bail!("layer {lname}: recurrent weights missing");
                }
                let gates = if lstm { 4 } else { 3 };
                let (mut wv, mut rv, mut bv, mut pv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for d in &dirs {
                    let take = |f: u32, n: usize, optional_zero: bool| -> Result<Vec<f32>> {
                        let v = weights(d.msg(f));
                        if v.is_empty() && optional_zero {
                            return Ok(vec![0f32; n]);
                        }
                        if v.len() != n {
                            bail!("layer {lname}: a recurrent weight has {} values, expected {n}", v.len());
                        }
                        Ok(v)
                    };
                    // ONNX order: LSTM i, o, f, c (Core ML fields: input 1, forget 2, block 3, output 4);
                    // GRU z, r, h (Core ML update 30, reset 31, output 32).
                    let (wf, rf, bf): (Vec<u32>, Vec<u32>, Vec<u32>) = if lstm { (vec![1, 4, 2, 3], vec![20, 23, 21, 22], vec![40, 43, 41, 42]) } else { (vec![30, 31, 32], vec![50, 51, 52], vec![70, 71, 72]) };
                    for (gi, f) in wf.iter().enumerate() {
                        wv.extend(take(*f, h * i, coupled && gi == 2)?);
                    }
                    for (gi, f) in rf.iter().enumerate() {
                        rv.extend(take(*f, h * h, coupled && gi == 2)?);
                    }
                    for (gi, f) in bf.iter().enumerate() {
                        let bvec = if has_bias { take(*f, h, coupled && gi == 2)? } else { vec![0f32; h] };
                        bv.extend(bvec);
                    }
                    bv.extend(vec![0f32; gates * h]);
                    if peep {
                        // ONNX P order: [p_i (60), p_o (62), p_f (61)]
                        for (pi, f) in [60u32, 62, 61].iter().enumerate() {
                            pv.extend(take(*f, h, coupled && pi == 2)?);
                        }
                    }
                }
                let nd = dirs.len() as i64;
                let gh = gates as i64 * h_size;
                let w = g.weight(&wname("W"), vec![nd, gh, i_size], wv);
                let r = g.weight(&wname("R"), vec![nd, gh, h_size], rv);
                let b = g.weight(&wname("B"), vec![nd, 2 * gh], bv);
                let seq = g.temp(&out);
                g.reshape(&x, &[-1, 1, i_size], &seq);
                let mut rin = vec![seq.clone(), w, r, b, String::new()];
                if bidir {
                    // BiDirectionalLSTM optional inputs: [x, h_fwd, c_fwd, h_bwd, c_bwd]
                    if ins.len() >= 5 {
                        let hf = g.temp(&out);
                        let hb = g.temp(&out);
                        let h_cat = g.temp(&out);
                        g.reshape(&ins[1], &[1, 1, h_size], &hf);
                        g.reshape(&ins[3], &[1, 1, h_size], &hb);
                        g.node("Concat", &[&hf, &hb], &[&h_cat], obj! { "axis" => 0i64 });
                        let cf = g.temp(&out);
                        let cb = g.temp(&out);
                        let c_cat = g.temp(&out);
                        g.reshape(&ins[2], &[1, 1, h_size], &cf);
                        g.reshape(&ins[4], &[1, 1, h_size], &cb);
                        g.node("Concat", &[&cf, &cb], &[&c_cat], obj! { "axis" => 0i64 });
                        rin.push(h_cat);
                        rin.push(c_cat);
                    }
                } else {
                    for (k, init) in ins.iter().skip(1).take(if lstm { 2 } else { 1 }).enumerate() {
                        let t = g.temp(&out);
                        g.reshape(init, &[nd, 1, h_size], &t);
                        if rin.len() < 6 + k {
                            rin.resize(6 + k, String::new());
                        }
                        rin[5 + k] = t;
                    }
                }
                if peep {
                    rin.resize(7, String::new());
                    let pw = g.weight(&wname("P"), vec![nd, 3 * h_size], pv);
                    rin.push(pw);
                }
                let (y, yh, yc) = (g.temp(&out), g.temp(&out), g.temp(&out));
                let mut ro = vec![y.clone(), yh.clone()];
                if lstm {
                    ro.push(yc.clone());
                }
                let mut attrs = obj! { "hidden_size" => h_size, "direction" => if bidir { "bidirectional" } else if reverse { "reverse" } else { "forward" } };
                let mut names: Vec<String> = acts.clone();
                if names.is_empty() {
                    names = if lstm { vec!["Sigmoid".into(), "Tanh".into(), "Tanh".into()] } else { vec!["Sigmoid".into(), "Tanh".into()] };
                }
                if acts.iter().any(|a| a == "HardSigmoid") {
                    let (al, be): (Vec<f32>, Vec<f32>) = hard.iter().copied().unzip();
                    attrs.insert("activation_alpha", al.iter().map(|&v| Json::Float(v as f64)).collect::<Vec<_>>());
                    attrs.insert("activation_beta", be.iter().map(|&v| Json::Float(v as f64)).collect::<Vec<_>>());
                }
                attrs.insert("activations", names);
                if lstm {
                    if coupled {
                        attrs.insert("input_forget", 1i64);
                    }
                    attrs.insert("cell_clip", cell_clip as f64);
                } else {
                    // Core ML: o = tanh(W x + R (r ⊙ h) + b).
                    attrs.insert("linear_before_reset", 0i64);
                }
                while rin.last().is_some_and(String::is_empty) {
                    rin.pop();
                }
                let rr: Vec<&str> = rin.iter().map(String::as_str).collect();
                let oo: Vec<&str> = ro.iter().map(String::as_str).collect();
                g.node(if lstm { "LSTM" } else { "GRU" }, &rr, &oo, attrs);
                // Y [S, dirs, 1, H] → [S, dirs·H, 1, 1] (sequence output) or the last step.
                if seq_out {
                    let t = g.temp(&out);
                    g.node("Transpose", &[&y], &[&t], obj! { "perm" => vec![0i64, 2, 1, 3] });
                    g.reshape(&t, &[-1, nd * h_size, 1, 1], &out);
                } else {
                    let t = g.temp(&out);
                    g.node("Transpose", &[&yh], &[&t], obj! { "perm" => vec![1i64, 0, 2] });
                    g.reshape(&t, &[1, nd * h_size, 1, 1], &out);
                }
                if bidir {
                    // BiDirectionalLSTM outputs: [y, h_fwd, c_fwd, h_bwd, c_bwd]
                    let slice_dir = |g: &mut G, src: &str, dir: i64, dst: &str| {
                        let s0 = g.ints(&[dir]);
                        let e0 = g.ints(&[dir + 1]);
                        let ax = g.ints(&[0]);
                        let sl = g.temp(dst);
                        g.node("Slice", &[src, &s0, &e0, &ax], &[&sl], Json::object());
                        g.reshape(&sl, &[1, h_size, 1, 1], dst);
                    };
                    if let Some(o) = outs.get(1) {
                        slice_dir(g, &yh, 0, o);
                    }
                    if let Some(o) = outs.get(2) {
                        slice_dir(g, &yc, 0, o);
                    }
                    if let Some(o) = outs.get(3) {
                        slice_dir(g, &yh, 1, o);
                    }
                    if let Some(o) = outs.get(4) {
                        slice_dir(g, &yc, 1, o);
                    }
                } else {
                    if let Some(o2) = outs.get(1) {
                        g.reshape(&yh, &[1, h_size, 1, 1], o2);
                    }
                    if let (Some(o3), true) = (outs.get(2), lstm) {
                        g.reshape(&yc, &[1, h_size, 1, 1], o3);
                    }
                }
            }
            other => bail!("layer {lname}: {other} layers are not lowered yet"),
        }
        for (i, n) in l.strings(3).iter().enumerate() {
            name_map.insert(n.clone(), outs[i].clone());
        }
        last = outs;
    }
    let _ = &g.strings;
    Ok(last)
}

fn lower_activation(g: &mut G, a: &Msg, x: &str, out: &str, alpha_name: &str) -> Result<()> {
    let f = |n: u32| a.msg(n).unwrap_or_default();
    if a.has(10) {
        g.un("Relu", x, out);
    } else if a.has(15) {
        g.node("LeakyRelu", &[x], &[out], obj! { "alpha" => f(15).f32(1).unwrap_or(0.3) });
    } else if a.has(20) {
        g.node("ThresholdedRelu", &[x], &[out], obj! { "alpha" => f(20).f32(1).unwrap_or(1.0) });
    } else if a.has(25) {
        let w = weights(f(25).msg(1));
        let n = w.len() as i64;
        let al = g.weight(alpha_name, vec![n, 1, 1], w);
        g.bin("PRelu", x, &al, out);
    } else if a.has(30) {
        g.un("Tanh", x, out);
    } else if a.has(31) {
        let (al, be) = (g.scalar(f(31).f32(1).unwrap_or(1.0)), g.scalar(f(31).f32(2).unwrap_or(1.0)));
        let (m, t) = (g.temp(out), g.temp(out));
        g.bin("Mul", x, &be, &m);
        g.un("Tanh", &m, &t);
        g.bin("Mul", &t, &al, out);
    } else if a.has(40) {
        g.un("Sigmoid", x, out);
    } else if a.has(41) {
        g.node("HardSigmoid", &[x], &[out], obj! { "alpha" => f(41).f32(1).unwrap_or(0.2), "beta" => f(41).f32(2).unwrap_or(0.5) });
    } else if a.has(50) {
        g.node("Elu", &[x], &[out], obj! { "alpha" => f(50).f32(1).unwrap_or(1.0) });
    } else if a.has(60) {
        g.un("Softsign", x, out);
    } else if a.has(70) {
        g.un("Softplus", x, out);
    } else if a.has(5) {
        let (al, be) = (g.scalar(f(5).f32(1).unwrap_or(1.0)), g.scalar(f(5).f32(2).unwrap_or(0.0)));
        let m = g.temp(out);
        g.bin("Mul", x, &al, &m);
        g.bin("Add", &m, &be, out);
    } else {
        bail!("an activation that is not lowered yet");
    }
    Ok(())
}

// ---------------------------------------------------------------- ML Program (MIL)

/// MIL DataType -> (name, storage).
fn mil_type(code: u64) -> (&'static str, Option<Storage>) {
    match code {
        1 => ("bool", Some(Storage::Bool)),
        2 => ("string", None),
        10 => ("float16", Some(Storage::F16)),
        11 => ("float32", Some(Storage::F32)),
        12 => ("float64", Some(Storage::F64)),
        13 => ("bfloat16", Some(Storage::BF16)),
        21 => ("int8", Some(Storage::I8)),
        22 => ("int16", Some(Storage::I16)),
        23 => ("int32", Some(Storage::I32)),
        24 => ("int64", Some(Storage::I64)),
        31 => ("uint8", Some(Storage::U8)),
        32 => ("uint16", Some(Storage::U16)),
        33 => ("uint32", Some(Storage::U32)),
        34 => ("uint64", Some(Storage::U64)),
        40 => ("float8_e4m3fn", Some(Storage::F8E4M3)),
        41 => ("float8_e5m2", Some(Storage::F8E5M2)),
        25 => ("int4", None),
        35 => ("uint4", None),
        36 => ("uint2", None),
        37 => ("uint1", None),
        38 => ("uint6", None),
        39 => ("uint3", None),
        _ => ("unknown", None),
    }
}

/// (dtype code, shape) of a MIL ValueType (tensorType only).
fn value_type(m: Option<Msg>) -> (u64, Vec<i64>) {
    let Some(t) = m.and_then(|v| v.msg(1)) else { return (0, Vec::new()) };
    let dims = t.msgs(3).iter().map(|d| d.msg(1).map_or(-1, |c| c.int(1))).collect();
    (t.uint(1), dims)
}

struct MilValue {
    dtype: u64,
    shape: Vec<i64>,
    values: Vec<f32>,
    strings: Vec<String>,
    nbytes: u64,
}

/// Decode a MIL Value: immediate, or a blob in weight.bin.
/// Bits per element of the sub-byte MIL types (int4, uint1…uint6), with signedness.
fn sub_byte(dtype: u64) -> Option<(usize, bool)> {
    Some(match dtype {
        25 => (4, true),
        35 => (4, false),
        36 => (2, false),
        37 => (1, false),
        38 => (6, false),
        39 => (3, false),
        _ => return None,
    })
}

/// `n` packed `bits`-wide values, least significant bit first (coremltools' packing).
fn unpack_bits(raw: &[u8], bits: usize, signed: bool, n: u64) -> Vec<f32> {
    let n = n as usize;
    if bits == 0 || raw.len().saturating_mul(8) < n.saturating_mul(bits) {
        return Vec::new();
    }
    (0..n)
        .map(|i| {
            let mut v = 0u32;
            for b in 0..bits {
                let at = i * bits + b;
                v |= u32::from(raw[at / 8] >> (at % 8) & 1) << b;
            }
            if signed && v >> (bits - 1) & 1 == 1 {
                (v as i32 - (1 << bits)) as f32
            } else {
                v as f32
            }
        })
        .collect()
}

fn mil_value(v: &Msg, blob: Option<&[u8]>) -> Result<MilValue> {
    let (dtype, shape) = value_type(v.msg(2));
    let n = shape.iter().fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64));
    if n > MAX_NUMEL {
        bail!("a constant with {n} elements is too large");
    }
    let (_, storage) = mil_type(dtype);
    let mut out = MilValue { dtype, shape, values: Vec::new(), strings: Vec::new(), nbytes: 0 };
    if let Some(imm) = v.msg(3) {
        let Some(t) = imm.msg(1) else { bail!("a non-tensor immediate value") };
        if let Some(f) = t.msg(1) {
            out.values = f.f32s(1);
        } else if let Some(i) = t.msg(2) {
            out.values = i.ints(1).into_iter().map(|x| x as i32 as f32).collect();
        } else if let Some(b) = t.msg(3) {
            out.values = b.uints(1).into_iter().map(|x| (x != 0) as u8 as f32).collect();
        } else if let Some(s) = t.msg(4) {
            out.strings = s.strings(1);
        } else if let Some(l) = t.msg(5) {
            out.values = l.ints(1).into_iter().map(|x| x as f32).collect();
        } else if let Some(d) = t.msg(6) {
            out.values = d.f64s(1).into_iter().map(|x| x as f32).collect();
        } else if let Some(b) = t.msg(7) {
            let raw = b.bytes(1).unwrap_or_default();
            out.values = match (storage, sub_byte(dtype)) {
                (Some(s), _) => decode_exact(s, raw, n),
                (None, Some((bits, signed))) => unpack_bits(raw, bits, signed, n),
                _ => Vec::new(),
            };
        }
        out.nbytes = n.saturating_mul(storage.map_or(4, |s| s.size() as u64));
        return Ok(out);
    }
    if let Some(bf) = v.msg(5) {
        let Some(blob) = blob else { bail!("the weights file {} is missing", bf.string(1)) };
        let off = usize::try_from(bf.uint(2)).unwrap_or(usize::MAX);
        let meta = off.checked_add(64).and_then(|e| blob.get(off..e)).ok_or_else(|| Error::new("a weight lies outside weight.bin"))?;
        let u32_at = |i: usize| u32::from_le_bytes(meta[i..i + 4].try_into().unwrap_or([0; 4]));
        let u64_at = |i: usize| u64::from_le_bytes(meta[i..i + 8].try_into().unwrap_or([0; 8]));
        if u32_at(0) != 0xDEAD_BEEF {
            bail!("a weight record in weight.bin has no sentinel");
        }
        let (size, data) = (u64_at(8), u64_at(16));
        let raw = usize::try_from(data).ok().zip(usize::try_from(size).ok()).and_then(|(d, s)| blob.get(d..d.checked_add(s)?)).ok_or_else(|| Error::new("weight data lies outside weight.bin"))?;
        out.nbytes = size;
        out.values = match (storage, sub_byte(dtype)) {
            (Some(s), _) => decode_exact(s, raw, n),
            (None, Some((bits, signed))) => unpack_bits(raw, bits, signed, n),
            _ => Vec::new(),
        };
        return Ok(out);
    }
    bail!("a value with no data")
}

struct Op<'a> {
    kind: String,
    inputs: Vec<(String, Vec<Msg<'a>>)>,
    outputs: Vec<(String, u64, Vec<i64>)>,
    attrs: Vec<(String, Msg<'a>)>,
}

impl<'a> Op<'a> {
    fn parse(m: &Msg<'a>) -> Op<'a> {
        Op {
            kind: m.string(1),
            inputs: m.map(2).into_iter().map(|(k, a)| (k, a.msgs(1))).collect(),
            outputs: m.msgs(3).iter().map(|o| {
                let (t, s) = value_type(o.msg(2));
                (o.string(1), t, s)
            }).collect(),
            attrs: m.map(5),
        }
    }
}

/// The graph name of one binding (a named value or an inline constant).
fn binding(g: &mut G, b: &Msg, hint: &str) -> Result<String> {
    if b.has(1) {
        return Ok(b.string(1));
    }
    let v = b.msg(2).ok_or_else(|| Error::new("an empty argument binding"))?;
    let blob = g.blob.take();
    let r = mil_value(&v, blob.as_deref());
    g.blob = blob;
    let r = r?;
    let name = g.temp(hint);
    if !r.strings.is_empty() {
        g.strings.insert(name.clone(), r.strings);
        return Ok(name);
    }
    g.constant_named(&name, r.shape, r.values);
    Ok(name)
}

fn lower_mil(g: &mut G, program: &Msg) -> Result<(Vec<(String, Vec<i64>)>, Vec<String>, String)> {
    let funcs = program.map(2);
    let (_, main) = funcs.iter().find(|(k, _)| k == "main").or(funcs.first()).cloned().ok_or_else(|| Error::new("the ML Program has no functions"))?;
    let opset = main.string(2);
    let blocks = main.map(3);
    let block = blocks.iter().find(|(k, _)| *k == opset).or(blocks.first()).map(|(_, b)| b.clone()).ok_or_else(|| Error::new("the ML Program's main function has no block"))?;
    let inputs: Vec<(String, Vec<i64>)> = main.msgs(1).iter().map(|nv| (nv.string(1), value_type(nv.msg(2)).1)).collect();
    for (n, s) in &inputs {
        g.shapes.insert(n.clone(), s.clone());
    }
    lower_block(g, &block, 0)?;
    Ok((inputs, block.strings(2), opset))
}

fn lower_block(g: &mut G, block: &Msg, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        bail!("blocks nest too deeply");
    }
    let mut first_err: Option<Error> = None;
    for m in block.msgs(3) {
        let op = Op::parse(&m);
        if first_err.is_some() && op.kind != "const" {
            continue;
        }
        if let Err(e) = lower_op(g, &op) {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn lower_op(g: &mut G, op: &Op) -> Result<()> {
    for (n, _, s) in &op.outputs {
        g.shapes.insert(n.clone(), s.clone());
    }
    let out = op.outputs.first().map(|o| o.0.clone()).unwrap_or_default();
    if op.kind == "const" {
        let v = op.attrs.iter().find(|(k, _)| k == "val").map(|(_, v)| v.clone()).ok_or_else(|| Error::new(format!("{out}: a const without a value")))?;
        let blob = g.blob.take();
        let r = mil_value(&v, blob.as_deref());
        g.blob = blob;
        let r = r?;
        if !r.strings.is_empty() || r.dtype == 2 {
            g.strings.insert(out, r.strings);
            return Ok(());
        }
        let (dt, _) = mil_type(r.dtype);
        let numel = r.shape.iter().fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64));
        if r.values.len() as u64 != numel {
            bail!("{out}: a {dt} constant ModelDive cannot decode");
        }
        if numel > 16 && dt.starts_with("float") || numel > 16 && dt.starts_with("bfloat") {
            g.source.push(out.clone(), r.shape.iter().map(|&d| d.max(0) as u64).collect(), dt, r.nbytes, r.values);
            g.shapes.insert(out, r.shape);
        } else {
            g.constant_named(&out, r.shape, r.values);
        }
        return Ok(());
    }
    // Every argument as graph names (inline values become constants).
    let mut args: HashMap<String, Vec<String>> = HashMap::new();
    for (k, binds) in &op.inputs {
        let mut names = Vec::new();
        for b in binds {
            names.push(binding(g, b, &format!("{out}_{k}"))?);
        }
        args.insert(k.clone(), names);
    }
    let arg = |k: &str| args.get(k).and_then(|v| v.first()).cloned();
    let x = arg("x").unwrap_or_default();
    let num = |g: &G, k: &str| -> Option<Vec<f32>> { arg(k).and_then(|n| g.values(&n)) };
    let ints = |g: &G, k: &str| -> Option<Vec<i64>> { num(g, k).map(|v| v.into_iter().map(|f| f as i64).collect()) };
    let flag = |g: &G, k: &str| -> bool { num(g, k).and_then(|v| v.first().copied()).is_some_and(|v| v != 0.0) };
    let text = |g: &G, k: &str| -> String { arg(k).and_then(|n| g.strings.get(&n).and_then(|s| s.first().cloned())).unwrap_or_default() };
    let scalar = |g: &G, k: &str, d: f32| -> f32 { num(g, k).and_then(|v| v.first().copied()).unwrap_or(d) };
    let need = |v: Option<Vec<i64>>, what: &str| v.ok_or_else(|| Error::new(format!("{out} ({}): {what} must be a constant", op.kind)));
    let rank = |g: &G, n: &str| g.shapes.get(n).map_or(0, Vec::len) as i64;
    let k = op.kind.as_str();
    let unary = match k {
        "relu" => Some("Relu"),
        "sigmoid" => Some("Sigmoid"),
        "tanh" => Some("Tanh"),
        "exp" => Some("Exp"),
        "log" => Some("Log"),
        "sqrt" => Some("Sqrt"),
        "abs" => Some("Abs"),
        "erf" => Some("Erf"),
        "sin" => Some("Sin"),
        "cos" => Some("Cos"),
        "floor" => Some("Floor"),
        "ceil" => Some("Ceil"),
        "round" => Some("Round"),
        "sign" => Some("Sign"),
        "softplus" => Some("Softplus"),
        "softsign" => Some("Softsign"),
        "identity" => Some("Identity"),
        "logical_not" => Some("Not"),
        _ => None,
    };
    if let Some(u) = unary {
        g.un(u, &x, &out);
        return Ok(());
    }
    let binary = match k {
        "add" => Some("Add"),
        "sub" => Some("Sub"),
        "mul" => Some("Mul"),
        "real_div" => Some("Div"),
        "pow" => Some("Pow"),
        "maximum" => Some("Max"),
        "minimum" => Some("Min"),
        "equal" => Some("Equal"),
        "less" => Some("Less"),
        "less_equal" => Some("LessOrEqual"),
        "greater" => Some("Greater"),
        "greater_equal" => Some("GreaterOrEqual"),
        "logical_and" => Some("And"),
        "logical_or" => Some("Or"),
        _ => None,
    };
    if let Some(b) = binary {
        let y = arg("y").unwrap_or_default();
        g.bin(b, &x, &y, &out);
        return Ok(());
    }
    match k {
        "floor_div" => {
            let t = g.temp(&out);
            g.bin("Div", &x, &arg("y").unwrap_or_default(), &t);
            g.un("Floor", &t, &out);
        }
        "square" => g.bin("Mul", &x, &x, &out),
        "rsqrt" | "inverse" => {
            let e = g.scalar(scalar(g, "epsilon", 1e-12));
            let (a, s) = (g.temp(&out), g.temp(&out));
            g.bin("Add", &x, &e, &a);
            if k == "rsqrt" {
                g.un("Sqrt", &a, &s);
                g.un("Reciprocal", &s, &out);
            } else {
                g.un("Reciprocal", &a, &out);
            }
        }
        "relu6" => {
            let (lo, hi) = (g.scalar(0.0), g.scalar(6.0));
            g.node("Clip", &[&x, &lo, &hi], &[&out], Json::object());
        }
        "clip" => {
            let (lo, hi) = (g.scalar(scalar(g, "alpha", 0.0)), g.scalar(scalar(g, "beta", 1.0)));
            g.node("Clip", &[&x, &lo, &hi], &[&out], Json::object());
        }
        "silu" => {
            let s = g.temp(&out);
            g.un("Sigmoid", &x, &s);
            g.bin("Mul", &x, &s, &out);
        }
        "gelu" => match text(g, "mode").as_str() {
            "TANH_APPROXIMATION" => g.node("Gelu", &[&x], &[&out], obj! { "approximate" => "tanh" }),
            "SIGMOID_APPROXIMATION" => {
                let (c, m, s) = (g.scalar(1.702), g.temp(&out), g.temp(&out));
                g.bin("Mul", &x, &c, &m);
                g.un("Sigmoid", &m, &s);
                g.bin("Mul", &x, &s, &out);
            }
            _ => g.un("Gelu", &x, &out),
        },
        "elu" => g.node("Elu", &[&x], &[&out], obj! { "alpha" => scalar(g, "alpha", 1.0) }),
        "leaky_relu" => g.node("LeakyRelu", &[&x], &[&out], obj! { "alpha" => scalar(g, "alpha", 0.01) }),
        "sigmoid_hard" => g.node("HardSigmoid", &[&x], &[&out], obj! { "alpha" => scalar(g, "alpha", 0.2), "beta" => scalar(g, "beta", 0.5) }),
        "prelu" => {
            let a = arg("alpha").unwrap_or_default();
            let r = rank(g, &x).max(2);
            let mut shape = vec![-1i64];
            shape.extend(std::iter::repeat_n(1, (r - 2) as usize));
            let t = g.temp(&a);
            g.reshape(&a, &shape, &t);
            g.bin("PRelu", &x, &t, &out);
        }
        "softmax" => g.node("Softmax", &[&x], &[&out], obj! { "axis" => scalar(g, "axis", -1.0) as i64 }),
        "conv" => {
            let w = arg("weight").unwrap_or_default();
            let ws = g.shapes.get(&w).cloned().unwrap_or_default();
            let spatial = ws.len().saturating_sub(2).max(1);
            let mut attrs = obj! { "group" => scalar(g, "groups", 1.0) as i64 };
            if let Some(s) = ints(g, "strides") {
                attrs.insert("strides", s);
            }
            if let Some(d) = ints(g, "dilations") {
                attrs.insert("dilations", d);
            }
            if ws.len() >= 3 {
                attrs.insert("kernel_shape", ws[2..].to_vec());
            }
            pool_pads(g, &text(g, "pad_type"), ints(g, "pad"), spatial, &mut attrs);
            match arg("bias") {
                Some(b) => g.node("Conv", &[&x, &w, &b], &[&out], attrs),
                None => g.node("Conv", &[&x, &w], &[&out], attrs),
            }
        }
        "max_pool" | "avg_pool" => {
            let kernel = need(ints(g, "kernel_sizes"), "kernel_sizes")?;
            let mut attrs = obj! { "kernel_shape" => kernel.clone(), "strides" => ints(g, "strides").unwrap_or_else(|| vec![1; kernel.len()]), "ceil_mode" => i64::from(flag(g, "ceil_mode")) };
            pool_pads(g, &text(g, "pad_type"), ints(g, "pad"), kernel.len(), &mut attrs);
            if k == "avg_pool" {
                attrs.insert("count_include_pad", i64::from(!flag(g, "exclude_padding_from_average")));
            }
            g.node(if k == "max_pool" { "MaxPool" } else { "AveragePool" }, &[&x], &[&out], attrs);
        }
        "linear" => {
            let w = arg("weight").unwrap_or_default();
            let wt = g.temp(&w);
            g.node("Transpose", &[&w], &[&wt], obj! { "perm" => vec![1i64, 0] });
            match arg("bias") {
                Some(b) => {
                    let m = g.temp(&out);
                    g.bin("MatMul", &x, &wt, &m);
                    g.bin("Add", &m, &b, &out);
                }
                None => g.bin("MatMul", &x, &wt, &out),
            }
        }
        "matmul" => {
            let mut a = x.clone();
            let mut b = arg("y").unwrap_or_default();
            for (name, key) in [(&mut a, "transpose_x"), (&mut b, "transpose_y")] {
                if flag(g, key) {
                    let r = rank(g, name);
                    if r < 2 {
                        bail!("{out}: a transposed matmul input of unknown rank");
                    }
                    let mut perm: Vec<i64> = (0..r).collect();
                    perm.swap(r as usize - 2, r as usize - 1);
                    let t = g.temp(name);
                    g.node("Transpose", &[name], &[&t], obj! { "perm" => perm });
                    *name = t;
                }
            }
            g.bin("MatMul", &a, &b, &out);
        }
        "batch_norm" => {
            let c = g.shapes.get(&arg("mean").unwrap_or_default()).and_then(|s| s.first().copied()).unwrap_or(1);
            if c <= 0 || c > 1 << 20 {
                bail!("{out}: batch_norm channel count {c} out of range");
            }
            let gamma = match arg("gamma") { Some(v) => v, None => g.constant("ones", vec![c], vec![1.0; c as usize]) };
            let beta = match arg("beta") { Some(v) => v, None => g.constant("zeros", vec![c], vec![0.0; c as usize]) };
            g.node("BatchNormalization", &[&x, &gamma, &beta, &arg("mean").unwrap_or_default(), &arg("variance").unwrap_or_default()], &[&out], obj! { "epsilon" => scalar(g, "epsilon", 1e-5) });
        }
        "layer_norm" | "instance_norm" => {
            let axes = if k == "instance_norm" { (2..rank(g, &x).max(3)).collect() } else { ints(g, "axes").unwrap_or_else(|| vec![-1]) };
            let eps = g.scalar(scalar(g, "epsilon", 1e-5));
            let [m, d, d2, v, ve, sd, n] = [0; 7].map(|_| g.temp(&out));
            g.node("ReduceMean", &[&x], &[&m], obj! { "axes" => axes.clone(), "keepdims" => 1 });
            g.bin("Sub", &x, &m, &d);
            g.bin("Mul", &d, &d, &d2);
            g.node("ReduceMean", &[&d2], &[&v], obj! { "axes" => axes, "keepdims" => 1 });
            g.bin("Add", &v, &eps, &ve);
            g.un("Sqrt", &ve, &sd);
            g.bin("Div", &d, &sd, &n);
            let (gamma, beta) = (arg("gamma"), arg("beta"));
            let shaped = |g: &mut G, p: String| -> String {
                if k == "instance_norm" {
                    let t = g.temp(&p);
                    g.reshape(&p, &[-1, 1, 1], &t);
                    t
                } else {
                    p
                }
            };
            let after_gamma = match gamma {
                Some(gm) => {
                    let gm = shaped(g, gm);
                    let t = if beta.is_some() { g.temp(&out) } else { out.clone() };
                    g.bin("Mul", &n, &gm, &t);
                    t
                }
                None => n,
            };
            match beta {
                Some(b) => {
                    let b = shaped(g, b);
                    g.bin("Add", &after_gamma, &b, &out);
                }
                None if after_gamma != out => g.un("Identity", &after_gamma, &out),
                None => {}
            }
        }
        "reshape" => g.bin("Reshape", &x, &arg("shape").unwrap_or_default(), &out),
        "transpose" => {
            let perm = need(ints(g, "perm"), "perm")?;
            g.node("Transpose", &[&x], &[&out], obj! { "perm" => perm });
        }
        "concat" => {
            if flag(g, "interleave") {
                bail!("{out}: interleaved concat is not lowered");
            }
            let values = args.get("values").cloned().unwrap_or_default();
            let refs: Vec<&str> = values.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&out], obj! { "axis" => scalar(g, "axis", 0.0) as i64 });
        }
        "stack" => {
            let axis = scalar(g, "axis", 0.0) as i64;
            let a = g.ints(&[axis]);
            let mut parts = Vec::new();
            for v in args.get("values").cloned().unwrap_or_default() {
                let u = g.temp(&out);
                g.bin("Unsqueeze", &v, &a, &u);
                parts.push(u);
            }
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&out], obj! { "axis" => axis });
        }
        "split" => {
            let axis = scalar(g, "axis", 0.0) as i64;
            let outs: Vec<String> = op.outputs.iter().map(|o| o.0.clone()).collect();
            let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
            match ints(g, "split_sizes") {
                Some(s) => {
                    let c = g.ints(&s);
                    g.node("Split", &[&x, &c], &refs, obj! { "axis" => axis });
                }
                None => g.node("Split", &[&x], &refs, obj! { "axis" => axis, "num_outputs" => outs.len() }),
            }
        }
        "slice_by_index" => {
            let begin = need(ints(g, "begin"), "begin")?;
            let end = need(ints(g, "end"), "end")?;
            let r = begin.len();
            let stride = ints(g, "stride").unwrap_or_else(|| vec![1; r]);
            let bits = |g: &G, key: &str| -> Vec<bool> { num(g, key).map(|v| v.into_iter().map(|b| b != 0.0).collect()).unwrap_or_else(|| vec![false; r]) };
            let (bm, em, sm) = (bits(g, "begin_mask"), bits(g, "end_mask"), bits(g, "squeeze_mask"));
            let big = 1i64 << 31;
            let mut starts = Vec::new();
            let mut ends = Vec::new();
            let mut squeeze = Vec::new();
            for i in 0..r {
                let st = stride.get(i).copied().unwrap_or(1);
                if *sm.get(i).unwrap_or(&false) {
                    starts.push(begin[i]);
                    ends.push(if begin[i] == -1 { big } else { begin[i] + 1 });
                    squeeze.push(i as i64);
                    continue;
                }
                starts.push(if *bm.get(i).unwrap_or(&false) { if st > 0 { 0 } else { big } } else { begin[i] });
                ends.push(if *em.get(i).unwrap_or(&false) { if st > 0 { big } else { -big } } else { end.get(i).copied().unwrap_or(big) });
            }
            let axes: Vec<i64> = (0..r as i64).collect();
            let steps: Vec<i64> = (0..r).map(|i| if sm[i] { 1 } else { stride.get(i).copied().unwrap_or(1) }).collect();
            let (s, e, a, st) = (g.ints(&starts), g.ints(&ends), g.ints(&axes), g.ints(&steps));
            if squeeze.is_empty() {
                g.node("Slice", &[&x, &s, &e, &a, &st], &[&out], Json::object());
            } else {
                let t = g.temp(&out);
                g.node("Slice", &[&x, &s, &e, &a, &st], &[&t], Json::object());
                let q = g.ints(&squeeze);
                g.bin("Squeeze", &t, &q, &out);
            }
        }
        "slice_by_size" => {
            let begin = need(ints(g, "begin"), "begin")?;
            let size = need(ints(g, "size"), "size")?;
            let ends: Vec<i64> = begin.iter().zip(&size).map(|(&b, &s)| if s < 0 { 1 << 31 } else { b + s }).collect();
            let axes: Vec<i64> = (0..begin.len() as i64).collect();
            let (s, e, a) = (g.ints(&begin), g.ints(&ends), g.ints(&axes));
            g.node("Slice", &[&x, &s, &e, &a], &[&out], Json::object());
        }
        "squeeze" => match ints(g, "axes") {
            Some(a) => {
                let c = g.ints(&a);
                g.bin("Squeeze", &x, &c, &out);
            }
            None => g.un("Squeeze", &x, &out),
        },
        "expand_dims" => {
            let a = need(ints(g, "axes"), "axes")?;
            let c = g.ints(&a);
            g.bin("Unsqueeze", &x, &c, &out);
        }
        "gather" => {
            if scalar(g, "batch_dims", 0.0) != 0.0 {
                bail!("{out}: gather with batch_dims is not lowered");
            }
            g.node("Gather", &[&x, &arg("indices").unwrap_or_default()], &[&out], obj! { "axis" => scalar(g, "axis", 0.0) as i64 });
        }
        "reduce_mean" | "reduce_sum" | "reduce_max" | "reduce_min" | "reduce_prod" | "reduce_l2_norm" | "reduce_sum_square" => {
            let axes = ints(g, "axes");
            let keep = i64::from(flag(g, "keep_dims"));
            let name = match k { "reduce_mean" => "ReduceMean", "reduce_sum" => "ReduceSum", "reduce_max" => "ReduceMax", "reduce_min" => "ReduceMin", "reduce_prod" => "ReduceProd", "reduce_l2_norm" => "ReduceL2", _ => "ReduceSumSquare" };
            if name == "ReduceSum" {
                match axes {
                    Some(a) => {
                        let c = g.ints(&a);
                        g.node(name, &[&x, &c], &[&out], obj! { "keepdims" => keep });
                    }
                    None => g.node(name, &[&x], &[&out], obj! { "keepdims" => keep }),
                }
            } else {
                let mut attrs = obj! { "keepdims" => keep };
                if let Some(a) = axes {
                    attrs.insert("axes", a);
                }
                g.node(name, &[&x], &[&out], attrs);
            }
        }
        "reduce_argmax" | "reduce_argmin" => g.node(if k == "reduce_argmax" { "ArgMax" } else { "ArgMin" }, &[&x], &[&out], obj! { "axis" => scalar(g, "axis", -1.0) as i64, "keepdims" => i64::from(flag(g, "keep_dims")) }),
        "cast" => {
            let to = match text(g, "dtype").as_str() {
                "int32" => 6,
                "int64" => 7,
                "int16" => 5,
                "int8" => 3,
                "uint8" => 2,
                "bool" => 9,
                "fp16" => 10,
                _ => 1,
            };
            g.node("Cast", &[&x], &[&out], obj! { "to" => to });
        }
        "pad" => {
            let p = need(ints(g, "pad"), "pad")?;
            let r = rank(g, &x).max((p.len() / 2) as i64) as usize;
            let lead = r - p.len() / 2;
            let mut begins = vec![0i64; r];
            let mut ends = vec![0i64; r];
            for i in 0..p.len() / 2 {
                begins[lead + i] = p[2 * i];
                ends[lead + i] = p[2 * i + 1];
            }
            begins.extend(ends);
            let c = g.ints(&begins);
            let v = g.scalar(scalar(g, "constant_val", 0.0));
            let mode = match text(g, "mode").as_str() { "reflect" => "reflect", "replicate" => "edge", _ => "constant" };
            g.node("Pad", &[&x, &c, &v], &[&out], obj! { "mode" => mode });
        }
        "upsample_nearest_neighbor" | "upsample_bilinear" | "resize_bilinear" | "resize_nearest_neighbor" => {
            let (sh, sw) = (scalar(g, "scale_factor_height", 1.0), scalar(g, "scale_factor_width", 1.0));
            let linear = k.contains("bilinear");
            let ct = if flag(g, "align_corners") { "align_corners" } else if linear { "half_pixel" } else { "asymmetric" };
            let sizes = if k.starts_with("resize") { Some((scalar(g, "target_size_height", 1.0) as i64, scalar(g, "target_size_width", 1.0) as i64)) } else { None };
            match sizes {
                Some((h, w)) => {
                    let xs = g.shapes.get(&x).cloned().filter(|s| s.len() == 4 && s[0] > 0 && s[1] > 0).ok_or_else(|| Error::new(format!("{out}: a resize of unknown input shape")))?;
                    let s = g.ints(&[xs[0], xs[1], h, w]);
                    g.node("Resize", &[&x, "", "", &s], &[&out], obj! { "mode" => if linear { "linear" } else { "nearest" }, "coordinate_transformation_mode" => ct, "nearest_mode" => "floor" });
                }
                None => {
                    let s = g.constant("scales", vec![4], vec![1.0, 1.0, sh, sw]);
                    g.node("Resize", &[&x, "", &s], &[&out], obj! { "mode" => if linear { "linear" } else { "nearest" }, "coordinate_transformation_mode" => ct, "nearest_mode" => "floor" });
                }
            }
        }
        "shape" => g.un("Shape", &x, &out),
        "tile" => g.bin("Tile", &x, &arg("reps").unwrap_or_default(), &out),
        "select" => g.node("Where", &[&arg("cond").unwrap_or_default(), &arg("a").unwrap_or_default(), &arg("b").unwrap_or_default()], &[&out], Json::object()),
        "einsum" => {
            let values = args.get("values").cloned().unwrap_or_default();
            let refs: Vec<&str> = values.iter().map(String::as_str).collect();
            g.node("Einsum", &refs, &[&out], obj! { "equation" => text(g, "equation") });
        }
        "constexpr_affine_dequantize" => {
            let q = op.attrs.iter().find(|(k, _)| k == "quantized_data").map(|(_, v)| v.clone());
            let z = op.attrs.iter().find(|(k, _)| k == "zero_point").map(|(_, v)| v.clone());
            let s = op.attrs.iter().find(|(k, _)| k == "scale").map(|(_, v)| v.clone());
            let axis = op.attrs.iter().find(|(k, _)| k == "axis").and_then(|(_, v)| mil_value(v, None).ok()).and_then(|v| v.values.first().copied()).unwrap_or(0.0) as usize;
            let (Some(q), Some(z), Some(s)) = (q, z, s) else { bail!("{out}: an incomplete affine dequantization") };
            let blob = g.blob.take();
            let (q, z, s) = (mil_value(&q, blob.as_deref()), mil_value(&z, blob.as_deref()), mil_value(&s, blob.as_deref()));
            g.blob = blob;
            let (q, z, s) = (q?, z?, s?);
            let dims: Vec<usize> = q.shape.iter().map(|&d| d.max(0) as usize).collect();
            let inner: usize = dims.get(axis + 1..).map_or(1, |r| r.iter().product::<usize>()).max(1);
            let per = |v: &[f32], i: usize| -> f32 { if v.len() <= 1 { v.first().copied().unwrap_or(0.0) } else { v[((i / inner) % v.len()).min(v.len() - 1)] } };
            let values: Vec<f32> = q.values.iter().enumerate().map(|(i, &x)| (x - per(&z.values, i)) * per(&s.values, i)).collect();
            if !values.is_empty() {
                g.source.push(out.clone(), dims.iter().map(|&d| d as u64).collect(), "int8 (affine)", q.nbytes, values);
                g.shapes.insert(out, q.shape);
            }
        }
        "constexpr_lut_to_dense" => {
            // iOS 16: attributes lut [2^bits], indices packed in uint8, shape. iOS 18: inputs indices
            // (uintN, the weight's shape) and lut [blocks per axis…, palette, vector size].
            let blob = g.blob.take();
            let fetch = |key: &str| -> Option<Result<MilValue>> {
                if let Some((_, v)) = op.attrs.iter().find(|(k, _)| k == key) {
                    return Some(mil_value(v, blob.as_deref()));
                }
                let b = op.inputs.iter().find(|(k, _)| k == key)?.1.first()?.msg(2)?;
                Some(mil_value(&b, blob.as_deref()))
            };
            let (lut, idx, shape, vaxis) = (fetch("lut"), fetch("indices"), fetch("shape"), fetch("vector_axis"));
            g.blob = blob;
            let (Some(lut), Some(idx)) = (lut, idx) else { bail!("{out}: a palettised weight without its table or indices") };
            let (lut, idx) = (lut?, idx?);
            let vaxis = vaxis.transpose()?;
            let (dims, codes): (Vec<i64>, Vec<f32>) = match shape {
                Some(sh) => {
                    // iOS 16: the bits per index follow from the table size.
                    let dims: Vec<i64> = sh?.values.iter().map(|&v| v as i64).collect();
                    let n = dims.iter().fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64));
                    let bits = (lut.values.len().max(2) as f64).log2().ceil() as usize;
                    let raw: Vec<u8> = idx.values.iter().map(|&v| v as u8).collect();
                    (dims, unpack_bits(&raw, bits, false, n))
                }
                None => (idx.shape.clone(), idx.values.clone()),
            };
            let n = dims.iter().fold(1usize, |a, &d| a.saturating_mul(d.max(0) as usize));
            if n > MAX_NUMEL as usize || codes.len() != n {
                bail!("{out}: palettised indices do not match the weight shape {dims:?}");
            }
            // Per-block tables (iOS 18): lut rank = weight rank + 2, last dim is vector size (cluster_dim).
            let rank = dims.len();
            let blocks: Vec<usize> = if lut.shape.len() == rank + 2 { lut.shape[..rank].iter().map(|&d| d.max(1) as usize).collect() } else { vec![1; rank] };
            let palette = if lut.shape.len() == rank + 2 { lut.shape[rank].max(1) as usize } else { lut.values.len().max(1) };
            let vec_size = if lut.shape.len() == rank + 2 { lut.shape[rank + 1].max(1) as usize } else { 1 };
            let ud: Vec<usize> = dims.iter().map(|&d| d.max(0) as usize).collect();
            let mut out_dims = dims.clone();
            let mut out_ud = ud.clone();
            let va = if vec_size > 1 && rank > 0 {
                let raw = vaxis.and_then(|v| v.values.first().copied()).unwrap_or(0.0) as i64;
                let ax = if raw < 0 { raw + rank as i64 } else { raw };
                if ax < 0 || ax as usize >= rank {
                    bail!("{out}: vector_axis {raw} is outside rank {rank}");
                }
                let ax = ax as usize;
                out_dims[ax] = out_dims[ax].saturating_mul(vec_size as i64);
                out_ud[ax] = out_ud[ax].saturating_mul(vec_size);
                ax
            } else {
                0
            };
            let total = out_ud.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).unwrap_or(usize::MAX);
            if total > MAX_NUMEL as usize {
                bail!("{out}: palettised weight exceeds size limit");
            }
            let mut values = vec![0f32; total];
            let mut out_strides = vec![1usize; rank];
            for d in (0..rank.saturating_sub(1)).rev() {
                out_strides[d] = out_strides[d + 1] * out_ud[d + 1];
            }
            let mut at = vec![0usize; rank];
            for (flat_idx, &c) in codes.iter().enumerate() {
                let mut table = 0usize;
                for d in 0..rank {
                    let per = (ud[d] / blocks[d]).max(1);
                    table = table * blocks[d] + (at[d] / per).min(blocks[d] - 1);
                }
                let entry = (table * palette + (c as usize).min(palette - 1)) * vec_size;
                if vec_size == 1 {
                    values[flat_idx] = lut.values.get(entry).copied().unwrap_or(0.0);
                } else {
                    let base: usize = (0..rank).map(|d| (if d == va { at[d] * vec_size } else { at[d] }) * out_strides[d]).sum();
                    for v in 0..vec_size {
                        values[base + v * out_strides[va]] = lut.values.get(entry + v).copied().unwrap_or(0.0);
                    }
                }
                for d in (0..rank).rev() {
                    at[d] += 1;
                    if at[d] < ud[d] {
                        break;
                    }
                    at[d] = 0;
                }
            }
            let label = if vec_size > 1 { "palettised (vector LUT)" } else { "palettised (LUT)" };
            g.source.push(out.clone(), out_ud.iter().map(|&d| d as u64).collect(), label, idx.nbytes + lut.nbytes, values);
            g.shapes.insert(out, out_dims);
        }
        "constexpr_sparse_to_dense" => {
            // iOS 17: attributes nonzero_data, mask (uint1 bits, the weight's size), shape.
            // iOS 18: inputs nonzero_data and mask (a bool tensor of the weight's shape).
            let blob = g.blob.take();
            let fetch = |key: &str| -> Option<Result<MilValue>> {
                if let Some((_, v)) = op.attrs.iter().find(|(k, _)| k == key) {
                    return Some(mil_value(v, blob.as_deref()));
                }
                let b = op.inputs.iter().find(|(k, _)| k == key)?.1.first()?.msg(2)?;
                Some(mil_value(&b, blob.as_deref()))
            };
            let (nz, mask, shape) = (fetch("nonzero_data"), fetch("mask"), fetch("shape"));
            g.blob = blob;
            let (Some(nz), Some(mask)) = (nz, mask) else { bail!("{out}: a sparse weight without its values or mask") };
            let (nz, mask) = (nz?, mask?);
            let dims: Vec<i64> = match shape {
                Some(s) => s?.values.iter().map(|&v| v as i64).collect(),
                None => mask.shape.clone(),
            };
            let n = dims.iter().fold(1usize, |a, &d| a.saturating_mul(d.max(0) as usize));
            // iOS 17 packs the mask in bytes, lowest bit first (numpy packbits, little bit order).
            let mut mask = mask;
            if mask.values.len() < n && mask.values.len() * 8 >= n {
                mask.values = (0..n).map(|i| ((mask.values[i / 8] as u32 >> (i % 8)) & 1) as f32).collect();
            }
            if n > MAX_NUMEL as usize || mask.values.len() < n {
                bail!("{out}: the sparsity mask does not cover the weight shape {dims:?}");
            }
            let mut it = nz.values.iter();
            let values: Vec<f32> = mask.values[..n].iter().map(|&m| if m != 0.0 { it.next().copied().unwrap_or(0.0) } else { 0.0 }).collect();
            g.source.push(out.clone(), dims.iter().map(|&d| d.max(0) as u64).collect(), "sparse (mask)", nz.nbytes + mask.nbytes, values);
            g.shapes.insert(out, dims);
        }
        other => bail!("{out}: MIL op {other} is not lowered yet"),
    }
    Ok(())
}

fn pool_pads(_g: &G, pad_type: &str, pad: Option<Vec<i64>>, spatial: usize, attrs: &mut Json) {
    match pad_type {
        "same" => attrs.insert("auto_pad", "SAME_UPPER"),
        "same_lower" => attrs.insert("auto_pad", "SAME_LOWER"),
        "custom" => {
            let p = pad.unwrap_or_default();
            if p.len() == 2 * spatial {
                let mut pads: Vec<i64> = (0..spatial).map(|i| p[2 * i]).collect();
                pads.extend((0..spatial).map(|i| p[2 * i + 1]));
                attrs.insert("pads", pads);
            }
        }
        _ => attrs.insert("pads", vec![0i64; 2 * spatial]),
    }
}

// ---------------------------------------------------------------- classical models

fn class_labels(m: &Msg) -> Vec<String> {
    if let Some(s) = m.msg(100) {
        return s.strings(1);
    }
    if let Some(i) = m.msg(101) {
        return i.ints(1).into_iter().map(|v| v.to_string()).collect();
    }
    Vec::new()
}

fn lower_trees(g: &mut G, ens: &Msg, classifier: bool, input: &str, features: i64, outs: &[String]) -> Result<()> {
    let p = ens.msg(1).unwrap_or_default();
    let nodes = p.msgs(1);
    if nodes.len() > 4_000_000 {
        bail!("the tree ensemble has too many nodes");
    }
    let mut by_tree: HashMap<u64, Vec<&Msg>> = HashMap::new();
    for n in &nodes {
        by_tree.entry(n.uint(1)).or_default().push(n);
    }
    let mut trees = Trees::default();
    let mut tree_ids: Vec<u64> = by_tree.keys().copied().collect();
    tree_ids.sort_unstable();
    for (ti, tid) in tree_ids.iter().enumerate() {
        let list = &by_tree[tid];
        let by_id: HashMap<u64, &Msg> = list.iter().map(|n| (n.uint(2), *n)).collect();
        let children: std::collections::HashSet<u64> = list.iter().filter(|n| n.uint(3) != 6).flat_map(|n| [n.uint(12), n.uint(13)]).collect();
        let Some(root) = list.iter().map(|n| n.uint(2)).find(|id| !children.contains(id)) else { continue };
        // Root first, then breadth first.
        let mut queue = std::collections::VecDeque::from([root]);
        let mut seen = std::collections::HashSet::new();
        while let Some(id) = queue.pop_front() {
            if !seen.insert(id) || seen.len() > list.len() {
                continue;
            }
            let Some(n) = by_id.get(&id) else { continue };
            let behavior = n.uint(3);
            if behavior == 6 {
                let w: Vec<(usize, f64)> = n.msgs(20).iter().map(|e| (e.uint(1) as usize, e.f64(2).unwrap_or(0.0))).collect();
                trees.leaf(ti, id as usize, &w);
            } else {
                let mode = match behavior { 0 => "BRANCH_LEQ", 1 => "BRANCH_LT", 2 => "BRANCH_GTE", 3 => "BRANCH_GT", 4 => "BRANCH_EQ", _ => "BRANCH_NEQ" };
                trees.branch(ti, id as usize, n.uint(10) as usize, n.f64(11).unwrap_or(0.0), mode, n.uint(12) as usize, n.uint(13) as usize, n.bool(14), 0.0);
                queue.push_back(n.uint(12));
                queue.push_back(n.uint(13));
            }
        }
    }
    let dims = p.uint(2).max(1) as usize;
    let base: Vec<Json> = p.f64s(3).into_iter().map(Json::Float).collect();
    let post = match ens.uint(2) { 1 => "SOFTMAX", 2 => "LOGISTIC", 3 => "SOFTMAX_ZERO", _ => "NONE" };
    trees.publish(&mut *g.source, features.max(0) as usize);
    let flat = g.temp(input);
    g.reshape(input, &[-1, features.max(1)], &flat);
    if classifier {
        let labels = class_labels(ens);
        let mut a = trees.attrs("class");
        let n = labels.len().max(dims);
        a.insert("classlabels_int64s", (0..n as i64).collect::<Vec<_>>());
        if !base.is_empty() {
            a.insert("base_values", base);
        }
        a.insert("post_transform", post);
        let label = g.temp("label");
        let probs = outs.get(1).cloned().unwrap_or_else(|| "probabilities".into());
        g.ml("TreeEnsembleClassifier", &flat, &[&label, &probs], a);
        if let Some(o) = outs.first() {
            g.un("Identity", &label, o);
        }
        g.source.metadata.insert("labels", labels);
    } else {
        let mut a = trees.attrs("target");
        a.insert("n_targets", dims);
        if !base.is_empty() {
            a.insert("base_values", base);
        }
        a.insert("post_transform", post);
        let o = outs.first().cloned().unwrap_or_else(|| "variable".into());
        g.ml("TreeEnsembleRegressor", &flat, &[&o], a);
    }
    Ok(())
}

fn lower_glm(g: &mut G, m: &Msg, classifier: bool, input: &str, features: i64, outs: &[String]) -> Result<()> {
    let w: Vec<Vec<f64>> = m.msgs(1).iter().map(|a| a.f64s(1)).collect();
    let icp = m.f64s(2);
    let f = features.max(1) as usize;
    let coef: Vec<f32> = w.iter().flat_map(|r| (0..f).map(|i| r.get(i).copied().unwrap_or(0.0) as f32)).collect();
    let n = w.len() as u64;
    g.source.push("glm/weights", vec![n, f as u64], "float64", n * f as u64 * 8, coef.clone());
    g.source.push("glm/offset", vec![icp.len() as u64], "float64", icp.len() as u64 * 8, icp.iter().map(|&v| v as f32).collect());
    let flat = g.temp(input);
    g.reshape(input, &[-1, features.max(1)], &flat);
    if classifier {
        let labels = class_labels(m);
        let post = if m.uint(3) == 1 { "PROBIT" } else { "LOGISTIC" };
        if post == "PROBIT" {
            bail!("probit GLM classifiers are not lowered");
        }
        let one_vs_rest = m.uint(4) == 1;
        let attrs = obj! { "coefficients" => coef, "intercepts" => icp.iter().map(|&v| v as f32).collect::<Vec<_>>(), "classlabels_ints" => (0..labels.len().max(2) as i64).collect::<Vec<_>>(), "post_transform" => if one_vs_rest || w.len() == 1 { "LOGISTIC" } else { "SOFTMAX" } };
        let label = g.temp("label");
        let probs = outs.get(1).cloned().unwrap_or_else(|| "probabilities".into());
        g.ml("LinearClassifier", &flat, &[&label, &probs], attrs);
        if let Some(o) = outs.first() {
            g.un("Identity", &label, o);
        }
        g.source.metadata.insert("labels", labels);
    } else {
        let post = m.uint(3);
        let o = outs.first().cloned().unwrap_or_else(|| "variable".into());
        let lin = if post == 0 { o.clone() } else { g.temp(&o) };
        g.ml("LinearRegressor", &flat, &[&lin], obj! { "coefficients" => coef, "intercepts" => icp.iter().map(|&v| v as f32).collect::<Vec<_>>(), "targets" => w.len() });
        match post {
            0 => {}
            1 => g.un("Sigmoid", &lin, &o),
            _ => bail!("probit GLM regressors are not lowered"),
        }
    }
    Ok(())
}

/// Core ML `SupportVectorRegressor` (301) and `SupportVectorClassifier` (401) -> ONNX-ML `SVM*`.
/// Core ML follows libsvm's sign convention (subtracts `rho`), while ONNX-ML adds `rho`, so `rho`
/// is negated here.
fn lower_svm(g: &mut G, m: &Msg, classifier: bool, input: &str, features: i64, outs: &[String]) -> Result<()> {
    let f = features.max(1) as usize;
    let kernel = m.msg(1).unwrap_or_default();
    let (ktype, kparams): (&str, Vec<f32>) = if let Some(rbf) = kernel.msg(2) {
        ("RBF", vec![rbf.f64(1).unwrap_or(1.0) as f32, 0.0, 0.0])
    } else if let Some(poly) = kernel.msg(3) {
        // PolyKernel: degree = 1, c = 2, gamma = 3; ONNX-ML kernel_params = [gamma, coef0, degree].
        ("POLY", vec![poly.f64(3).unwrap_or(1.0) as f32, poly.f64(2).unwrap_or(0.0) as f32, poly.int(1) as f32])
    } else if let Some(sig) = kernel.msg(4) {
        ("SIGMOID", vec![sig.f64(1).unwrap_or(1.0) as f32, sig.f64(2).unwrap_or(0.0) as f32, 0.0])
    } else {
        ("LINEAR", vec![0.0, 0.0, 0.0])
    };
    let (sparse_tag, dense_tag) = if classifier { (3, 4) } else { (2, 3) };
    let (nsv, sv) = if let Some(dense) = m.msg(dense_tag) {
        let vecs = dense.msgs(1);
        let nsv = vecs.len();
        if nsv.saturating_mul(f) > MAX_NUMEL as usize {
            bail!("support vectors exceed size limit");
        }
        let mut sv = Vec::with_capacity(nsv * f);
        for v in vecs {
            let vals = v.f64s(1);
            for j in 0..f {
                sv.push(vals.get(j).copied().unwrap_or(0.0) as f32);
            }
        }
        (nsv, sv)
    } else if let Some(sparse) = m.msg(sparse_tag) {
        let vecs = sparse.msgs(1);
        let nsv = vecs.len();
        if nsv.saturating_mul(f) > MAX_NUMEL as usize {
            bail!("support vectors exceed size limit");
        }
        let mut sv = vec![0.0f32; nsv * f];
        for (i, v) in vecs.iter().enumerate() {
            for node in v.msgs(1) {
                // Core ML SparseNode indices are 1-based (libsvm convention).
                let idx = node.int(1);
                if (1..=f as i64).contains(&idx) {
                    sv[i * f + (idx - 1) as usize] = node.f64(2).unwrap_or(0.0) as f32;
                }
            }
        }
        (nsv, sv)
    } else {
        bail!("SVM model has no support vectors");
    };
    if nsv > 0 {
        g.source.push("svm/support_vectors", vec![nsv as u64, f as u64], "float64", (nsv * f * 8) as u64, sv.clone());
    }
    let flat = g.temp(input);
    g.reshape(input, &[-1, f as i64], &flat);
    if !classifier {
        let coef: Vec<f32> = m.msg(4).map(|c| c.f64s(1).into_iter().map(|v| v as f32).collect()).unwrap_or_default();
        let rho = vec![-m.f64(5).unwrap_or(0.0) as f32];
        let o = outs.first().cloned().unwrap_or_else(|| "variable".into());
        g.ml(
            "SVMRegressor",
            &flat,
            &[&o],
            obj! {
                "kernel_type" => ktype,
                "kernel_params" => kparams,
                "support_vectors" => sv,
                "coefficients" => coef,
                "rho" => rho,
                "n_supports" => nsv,
                "post_transform" => "NONE",
            },
        );
        return Ok(());
    }
    let per: Vec<i64> = m.ints(2);
    let coef: Vec<f32> = m.msgs(5).into_iter().flat_map(|c| c.f64s(1).into_iter().map(|v| v as f32)).collect();
    let rho: Vec<f32> = m.f64s(6).into_iter().map(|v| -v as f32).collect();
    let prob_a: Vec<f32> = m.f64s(7).into_iter().map(|v| v as f32).collect();
    let prob_b: Vec<f32> = m.f64s(8).into_iter().map(|v| v as f32).collect();
    let mut attrs = obj! {
        "kernel_type" => ktype,
        "kernel_params" => kparams,
        "support_vectors" => sv,
        "coefficients" => coef,
        "rho" => rho,
        "vectors_per_class" => per,
        "post_transform" => "NONE",
    };
    let has_platt = !prob_a.is_empty() && prob_a.len() == prob_b.len();
    if has_platt {
        attrs.insert("prob_a", prob_a);
        attrs.insert("prob_b", prob_b);
    }
    let labels = class_labels(m);
    let int_labels = m.msg(101).map(|v| v.ints(1));
    if let Some(sv_lbls) = m.msg(100) {
        attrs.insert("classlabels_strings", sv_lbls.strings(1));
    } else if let Some(ref iv) = int_labels {
        attrs.insert("classlabels_int64s", iv.clone());
    } else {
        let k = m.ints(2).len().max(2);
        attrs.insert("classlabels_int64s", (0..k as i64).collect::<Vec<_>>());
    }
    let label = outs.first().filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| "label".into());
    let probs = outs.get(1).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| g.temp("probabilities"));
    if has_platt {
        // Core ML's SupportVectorClassifier uses libsvm's svm_predict_probability, which picks
        // argmax(probabilities) rather than one-vs-one vote counts.
        let vote_label = g.temp("vote_label");
        g.ml("SVMClassifier", &flat, &[&vote_label, &probs], attrs);
        let best = g.temp("best");
        g.node("ArgMax", &[&probs], &[&best], obj! { "axis" => 1, "keepdims" => 0 });
        if let Some(iv) = int_labels {
            let class_ids = g.constant("svm_class_ids", vec![iv.len() as i64], iv.iter().map(|&v| v as f32).collect());
            g.node("Gather", &[&class_ids, &best], &[&label], obj! { "axis" => 0 });
        } else {
            g.un("Identity", &best, &label);
        }
    } else {
        g.ml("SVMClassifier", &flat, &[&label, &probs], attrs);
    }
    g.source.metadata.insert("labels", labels);
    Ok(())
}

/// Core ML `KNearestNeighborsClassifier` (404) -> squared Euclidean distances, TopK, uniform or
/// inverse-distance weighted class votes.
fn lower_knn(g: &mut G, m: &Msg, input: &str, features: i64, outs: &[String]) -> Result<()> {
    let idx = m.msg(1).unwrap_or_default();
    let dim = idx.int(1).max(features).max(1) as usize;
    let raw_samples = idx.msgs(2);
    let n = raw_samples.len();
    if n.saturating_mul(dim) > MAX_NUMEL as usize {
        bail!("kNN samples exceed size limit");
    }
    let label_out = outs.first().filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| "label".into());
    let probs_out = outs.get(1).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| g.temp("probabilities"));
    if n == 0 {
        let def = m.int(111) as f32;
        g.constant_named(&label_out, vec![1], vec![def]);
        g.constant_named(&probs_out, vec![1, 1], vec![1.0]);
        g.tabular = true;
        return Ok(());
    }
    let mut samples = Vec::with_capacity(n * dim);
    for s in &raw_samples {
        let v = s.f32s(1);
        for j in 0..dim {
            samples.push(v.get(j).copied().unwrap_or(0.0));
        }
    }
    let k = m.msg(3).map_or(1, |p| p.int(1)).clamp(1, n as i64) as usize;
    let inverse = m.has(210);
    // Labels are stored one per training sample; map them to sorted unique classes.
    let (uniq_ints, uniq_strs, sample_cls): (Vec<i64>, Vec<String>, Vec<usize>) = if let Some(sv) = m.msg(100) {
        let raw = sv.strings(1);
        let mut uniq: Vec<String> = raw.clone();
        uniq.sort();
        uniq.dedup();
        if uniq.is_empty() {
            uniq.push(m.string(110));
        }
        let ids: Vec<usize> = (0..n).map(|i| raw.get(i).and_then(|s| uniq.binary_search(s).ok()).unwrap_or(0)).collect();
        (Vec::new(), uniq, ids)
    } else {
        let raw = m.msg(101).map(|v| v.ints(1)).unwrap_or_default();
        let mut uniq: Vec<i64> = raw.clone();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.is_empty() {
            uniq.push(m.int(111));
        }
        let ids: Vec<usize> = (0..n).map(|i| raw.get(i).and_then(|v| uniq.binary_search(v).ok()).unwrap_or(0)).collect();
        let strs = uniq.iter().map(i64::to_string).collect();
        (uniq, strs, ids)
    };
    let classes = uniq_strs.len().max(1);
    let mut onehot = vec![0f32; n * classes];
    for (i, &c) in sample_cls.iter().enumerate() {
        onehot[i * classes + c] = 1.0;
    }
    let samp_name = g.weight("knn/samples", vec![n as i64, dim as i64], samples);
    let oh_name = g.weight("knn/onehot", vec![n as i64, classes as i64], onehot);
    // x3 [B, 1, D] - samples [N, D] -> d2 [B, N]
    let (x3, diff, sq, d2) = (g.temp(input), g.temp("diff"), g.temp("sq"), g.temp("d2"));
    g.reshape(input, &[-1, 1, dim as i64], &x3);
    g.bin("Sub", &x3, &samp_name, &diff);
    g.bin("Mul", &diff, &diff, &sq);
    let ax2 = g.ints(&[2]);
    g.node("ReduceSum", &[&sq, &ax2], &[&d2], obj! { "keepdims" => 0 });
    // k smallest distances: topk_d2 [B, k], topk_idx [B, k]
    let k_const = g.ints(&[k as i64]);
    let (tk_d2, tk_idx) = (g.temp("tk_d2"), g.temp("tk_idx"));
    g.node("TopK", &[&d2, &k_const], &[&tk_d2, &tk_idx], obj! { "axis" => 1, "largest" => 0 });
    // Gather neighbor one-hot labels [B, k, C]
    let nb_oh = g.temp("nb_oh");
    g.node("Gather", &[&oh_name, &tk_idx], &[&nb_oh], obj! { "axis" => 0 });
    if inverse {
        // Weight = 1 / (d2 + eps), normalised over the k neighbours.
        let eps = g.scalar(1e-12);
        let (denom, w_raw, w3, wsum, wnorm, weighted) = (g.temp("denom"), g.temp("w"), g.temp("w3"), g.temp("wsum"), g.temp("wnorm"), g.temp("weighted"));
        g.bin("Add", &tk_d2, &eps, &denom);
        g.un("Reciprocal", &denom, &w_raw);
        g.reshape(&w_raw, &[-1, k as i64, 1], &w3);
        let ax1 = g.ints(&[1]);
        g.node("ReduceSum", &[&w3, &ax1], &[&wsum], obj! { "keepdims" => 1 });
        g.bin("Div", &w3, &wsum, &wnorm);
        g.bin("Mul", &nb_oh, &wnorm, &weighted);
        g.node("ReduceSum", &[&weighted, &ax1], &[&probs_out], obj! { "keepdims" => 0 });
    } else {
        let ax1 = g.ints(&[1]);
        g.node("ReduceMean", &[&nb_oh, &ax1], &[&probs_out], obj! { "keepdims" => 0 });
    }
    let best = g.temp("best");
    g.node("ArgMax", &[&probs_out], &[&best], obj! { "axis" => 1, "keepdims" => 0 });
    if !uniq_ints.is_empty() {
        let class_ids = g.constant("class_ids", vec![uniq_ints.len() as i64], uniq_ints.iter().map(|&v| v as f32).collect());
        g.node("Gather", &[&class_ids, &best], &[&label_out], obj! { "axis" => 0 });
    } else {
        g.un("Identity", &best, &label_out);
    }
    g.source.metadata.insert("labels", uniq_strs);
    g.tabular = true;
    Ok(())
}

// ---------------------------------------------------------------- models

/// Lower one model whose description gives its feature names; returns the graph output values.
fn lower_model(g: &mut G, model: &Msg, prefix: &str, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        bail!("pipelines nest too deeply");
    }
    let desc = model.msg(2).unwrap_or_default();
    let inputs: Vec<Feature> = desc.msgs(1).iter().map(feature).collect();
    let outputs: Vec<Feature> = desc.msgs(10).iter().map(feature).collect();
    let out_names: Vec<String> = outputs.iter().map(|f| f.name.clone()).collect();
    let first = inputs.first().map(|f| f.name.clone()).unwrap_or_default();
    let width = inputs.first().map_or(1, |f| f.shape.iter().product::<i64>().max(1));
    match kind_name(model) {
        "neuralNetwork" | "neuralNetworkClassifier" | "neuralNetworkRegressor" => {
            let field = match kind_name(model) { "neuralNetwork" => 500, "neuralNetworkClassifier" => 403, _ => 303 };
            let nn = model.msg(field).unwrap_or_default();
            let last = lower_nn(g, &nn, &inputs, prefix)?;
            let probs_layer = nn.string(200);
            let predicted_probs = desc.string(12);
            for (i, f) in outputs.iter().enumerate() {
                let blob = format!("{prefix}{}", f.name);
                let src = if f.kind == "dictionary" || f.name == predicted_probs {
                    if probs_layer.is_empty() { last.first().cloned().unwrap_or(blob) } else { format!("{prefix}{probs_layer}") }
                } else if f.kind == "string" || f.kind == "int64" && field == 403 {
                    continue;
                } else {
                    blob
                };
                if src != f.name {
                    g.un("Identity", &src, &f.name);
                }
                let _ = i;
            }
            if field == 403 {
                g.source.metadata.insert("labels", class_labels(&nn));
            }
        }
        "mlProgram" => {
            let program = model.msg(502).unwrap_or_default();
            let (_, outs, opset) = lower_mil(g, &program)?;
            g.source.metadata.insert("mil_opset", opset);
            for (o, f) in outs.iter().zip(&out_names) {
                if o != f {
                    g.un("Identity", o, f);
                }
            }
        }
        "treeEnsembleRegressor" => lower_trees(g, &model.msg(302).unwrap_or_default(), false, &first, width, &out_names)?,
        "treeEnsembleClassifier" => {
            let mut outs = vec![desc.string(11)];
            outs.push(desc.string(12));
            lower_trees(g, &model.msg(402).unwrap_or_default(), true, &first, width, &outs)?;
        }
        "glmRegressor" => lower_glm(g, &model.msg(300).unwrap_or_default(), false, &first, width, &out_names)?,
        "glmClassifier" => {
            let outs = vec![desc.string(11), desc.string(12)];
            lower_glm(g, &model.msg(400).unwrap_or_default(), true, &first, width, &outs)?;
        }
        "supportVectorRegressor" => lower_svm(g, &model.msg(301).unwrap_or_default(), false, &first, width, &out_names)?,
        "supportVectorClassifier" => {
            let outs = vec![desc.string(11), desc.string(12)];
            lower_svm(g, &model.msg(401).unwrap_or_default(), true, &first, width, &outs)?;
        }
        "kNearestNeighborsClassifier" => {
            let outs = vec![desc.string(11), desc.string(12)];
            lower_knn(g, &model.msg(404).unwrap_or_default(), &first, width, &outs)?;
        }
        "pipeline" | "pipelineClassifier" | "pipelineRegressor" => {
            let p = match kind_name(model) { "pipeline" => model.msg(202), "pipelineClassifier" => model.msg(200).and_then(|p| p.msg(1)), _ => model.msg(201).and_then(|p| p.msg(1)) }.unwrap_or_default();
            for (i, sub) in p.msgs(1).iter().enumerate() {
                lower_model(g, sub, &format!("{prefix}m{i}/"), depth + 1)?;
            }
        }
        "scaler" => {
            let s = model.msg(604).unwrap_or_default();
            let (shift, scale) = (s.f64s(1), s.f64s(2));
            let o = out_names.first().cloned().unwrap_or_default();
            let flat = g.temp(&first);
            g.reshape(&first, &[-1, width], &flat);
            let (a, b) = (g.constant("shift", vec![shift.len() as i64], shift.iter().map(|&v| v as f32).collect()), g.constant("scale", vec![scale.len() as i64], scale.iter().map(|&v| v as f32).collect()));
            let t = g.temp(&o);
            g.bin("Add", &flat, &a, &t);
            g.bin("Mul", &t, &b, &o);
        }
        "identity" => {
            for (i, o) in inputs.iter().zip(&out_names) {
                g.un("Identity", &i.name, o);
            }
        }
        other => bail!("{other} models are not lowered yet"),
    }
    Ok(())
}

fn describe(source: &mut MemorySource, model: &Msg) {
    let desc = model.msg(2).unwrap_or_default();
    let meta = desc.msg(100).unwrap_or_default();
    let inputs: Vec<Json> = desc.msgs(1).iter().map(|m| feature_json(&feature(m))).collect();
    let outputs: Vec<Json> = desc.msgs(10).iter().map(|m| feature_json(&feature(m))).collect();
    let mut md = obj! {
        "opsets" => obj! { "ai.onnx" => 17, "ai.onnx.ml" => 3 },
        "specification_version" => model.int(1),
        "model_type" => kind_name(model),
        "inputs" => inputs,
        "outputs" => outputs,
    };
    for (key, field) in [("description", 1), ("version", 2), ("author", 3), ("license", 4)] {
        let v = meta.string(field);
        if !v.is_empty() {
            md.insert(key, v);
        }
    }
    let user: Vec<(String, String)> = meta.string_map(100);
    if !user.is_empty() {
        md.insert("user_defined", Json::Object(user.into_iter().map(|(k, v)| (k, Json::Str(v))).collect()));
    }
    // Image preprocessing of a NeuralNetwork.
    for field in [500u32, 403, 303] {
        if let Some(nn) = model.msg(field) {
            let pre: Vec<Json> = nn.msgs(2).iter().filter_map(|p| p.msg(10).map(|s| obj! { "input" => p.string(1), "scale" => s.f32(10).unwrap_or(1.0), "red_bias" => s.f32(22).unwrap_or(0.0), "green_bias" => s.f32(21).unwrap_or(0.0), "blue_bias" => s.f32(20).unwrap_or(0.0), "gray_bias" => s.f32(30).unwrap_or(0.0) })).collect();
            if !pre.is_empty() {
                md.insert("image_preprocessing", pre);
            }
            let mut counts: Vec<(String, i64)> = Vec::new();
            for l in nn.msgs(1) {
                let k = layer_kind(&l).1.to_string();
                match counts.iter_mut().find(|e| e.0 == k) {
                    Some(e) => e.1 += 1,
                    None => counts.push((k, 1)),
                }
            }
            source.extras.insert("operators", Json::Object(counts.into_iter().map(|(k, v)| (k, Json::Int(v))).collect()));
        }
    }
    source.metadata = md;
}

fn build(path: &Path, format: &str, spec: &[u8], blob: Option<Vec<u8>>) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    let model = Msg::parse(spec).map_err(|e| Error::new(format!("{name} is not a Core ML model: {e}")))?;
    if model.int(1) <= 0 || !model.has(2) {
        bail!("{name} is not a Core ML model (no specification version or description)");
    }
    let mut source = MemorySource::new(path, format);
    describe(&mut source, &model);
    if let Some(p) = model.msg(502) {
        // MIL op census.
        let mut counts: Vec<(String, i64)> = Vec::new();
        for (_, f) in p.map(2) {
            for (_, b) in f.map(3) {
                for op in b.msgs(3) {
                    let k = op.string(1);
                    if k == "const" {
                        continue;
                    }
                    match counts.iter_mut().find(|e| e.0 == k) {
                        Some(e) => e.1 += 1,
                        None => counts.push((k, 1)),
                    }
                }
            }
        }
        source.extras.insert("operators", Json::Object(counts.into_iter().map(|(k, v)| (k, Json::Int(v))).collect()));
    }
    let desc = model.msg(2).unwrap_or_default();
    let inputs: Vec<Feature> = desc.msgs(1).iter().map(feature).collect();
    let outputs: Vec<Feature> = desc.msgs(10).iter().map(feature).collect();
    let mut g = G { nodes: Vec::new(), count: 0, shapes: HashMap::new(), consts: HashMap::new(), strings: HashMap::new(), source: &mut source, blob, tabular: false };
    let result = lower_model(&mut g, &model, "", 0);
    let (nodes, tabular) = (std::mem::take(&mut g.nodes), g.tabular);
    match result {
        Ok(()) => {
            let port = |f: &Feature, batch: bool| {
                let shape: Vec<i64> = if batch && f.kind != "multiArray" || f.kind == "double" || f.kind == "int64" { vec![1] } else { f.shape.clone() };
                obj! { "name" => f.name.clone(), "shape" => shape }
            };
            let produced: std::collections::HashSet<String> = nodes
                .iter()
                .flat_map(|n| n.get("outputs").and_then(Json::as_array).into_iter().flatten())
                .filter_map(Json::as_str)
                .map(str::to_string)
                .collect();
            let ins: Vec<Json> = inputs.iter().filter(|f| !matches!(f.kind.as_str(), "string" | "dictionary")).map(|f| port(f, false)).collect();
            let outs: Vec<Json> = outputs
                .iter()
                .filter(|f| !matches!(f.kind.as_str(), "string"))
                .filter(|f| f.kind != "dictionary" || !tabular || produced.contains(&f.name))
                .map(|f| port(f, false))
                .collect();
            let mut graph = obj! { "nodes" => Json::Array(nodes), "inputs" => ins, "outputs" => outs };
            if tabular {
                graph.insert("tabular", true);
            }
            source.graph = Some(graph);
            if tabular {
                // Scalar inputs are the features, by name; a single array input has no names.
                let scalars: Vec<String> = inputs.iter().filter(|f| matches!(f.kind.as_str(), "double" | "int64")).map(|f| f.name.clone()).collect();
                let names = if scalars.len() > 1 { scalars } else { Vec::new() };
                let labels: Vec<String> = source.metadata.get("labels").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect();
                super::tabular::set_names(&mut source, names, labels);
            }
        }
        Err(e) => source.metadata.insert("graph_note", e.0),
    }
    Ok(source)
}

/// Parse a `.mlmodel` protobuf (and optional `weight.bin` blob) directly from memory.
pub(crate) fn open_bytes(path: &Path, spec: &[u8], blob: Option<Vec<u8>>) -> Result<MemorySource> {
    build(path, "coreml", spec, blob)
}

/// A `.mlmodel` file.
pub fn open(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    // A loose spec may sit beside a weights folder (an unpacked package).
    let blob = path.parent().map(|d| d.join("weights").join("weight.bin")).filter(|p| p.is_file()).and_then(|p| read_file(&p).ok());
    build(path, "coreml", &bytes, blob)
}

/// The spec file inside a package, from its manifest.
fn package_spec(dir: &Path) -> Result<PathBuf> {
    let manifest = std::fs::read_to_string(dir.join("Manifest.json"))?;
    let j = Json::parse(&manifest)?;
    let root = j.get("rootModelIdentifier").and_then(Json::as_str).unwrap_or("");
    let entry = j.at(&["itemInfoEntries", root]).and_then(|e| e.get("path")).and_then(Json::as_str).unwrap_or("com.apple.CoreML/model.mlmodel");
    crate::map::safe_rel_path(&dir.join("Data"), entry).map_err(|_| Error::new("the package manifest points outside the package"))
}

/// A `.mlpackage` folder.
pub fn open_package(path: &Path) -> Result<MemorySource> {
    let spec = package_spec(path)?;
    let bytes = read_file(&spec)?;
    let weights = spec.parent().map(|d| d.join("weights").join("weight.bin"));
    let blob = weights.filter(|p| p.is_file()).map(|p| read_file(&p)).transpose()?;
    let mut s = build(path, "coreml_package", &bytes, blob)?;
    s.metadata.insert("package", true);
    Ok(s)
}
