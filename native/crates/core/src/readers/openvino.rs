//! OpenVINO IR: an `.xml` graph (layers with typed ports, edges between ports) and a `.bin` file
//! holding every `Const` layer's bytes at its `offset`/`size`.
//!
//! Large float constants become tensors; the layers are lowered to ONNX ops (OpenVINO is NCHW
//! like ONNX, so convolutions map directly). Port shapes in the XML are static wherever the IR
//! fixed them; they give ranks and resize targets.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::memory::{decode_exact, read_file, MemorySource};
use crate::codec::xml::{self, Element};
use crate::{bail, obj, Error, Json, Result, Storage};

const MAX_NUMEL: u64 = 1 << 28;

pub fn sniff(head: &[u8], ext: &str) -> bool {
    if ext != "xml" {
        return false;
    }
    let text = String::from_utf8_lossy(&head[..head.len().min(1024)]);
    text.contains("<net ") || text.contains("<net>")
}

/// The `.xml` beside an OpenVINO `.bin`, if there is one.
pub fn xml_for_bin(path: &Path) -> Option<PathBuf> {
    let x = path.with_extension("xml");
    if !x.is_file() {
        return None;
    }
    let head = std::fs::read(&x).ok()?;
    sniff(&head[..head.len().min(1024)], "xml").then_some(x)
}

/// OpenVINO's packed types: u4/i4 two per byte, low nibble first; u1 eight per byte, first
/// element in the most significant bit.
fn unpack_low_bits(dt: &str, raw: &[u8], n: usize) -> Vec<f32> {
    let (bits, signed, msb_first) = match dt {
        "uint4" => (4, false, false),
        "int4" => (4, true, false),
        "uint1" => (1, false, true),
        _ => return Vec::new(),
    };
    let per = 8 / bits;
    if raw.len() < n.div_ceil(per) {
        return Vec::new();
    }
    let mask = (1u8 << bits) - 1;
    (0..n)
        .map(|i| {
            let k = i % per;
            let shift = if msb_first { 8 - bits * (k + 1) } else { bits * k };
            let v = raw[i / per] >> shift & mask;
            if signed && v >> (bits - 1) == 1 { f32::from(v) - f32::from(1u8 << bits) } else { f32::from(v) }
        })
        .collect()
}

fn element_type(t: &str) -> (&'static str, Option<Storage>) {
    match t.to_ascii_lowercase().as_str() {
        "f32" => ("float32", Some(Storage::F32)),
        "f16" => ("float16", Some(Storage::F16)),
        "bf16" => ("bfloat16", Some(Storage::BF16)),
        "f64" => ("float64", Some(Storage::F64)),
        "i64" => ("int64", Some(Storage::I64)),
        "i32" => ("int32", Some(Storage::I32)),
        "i16" => ("int16", Some(Storage::I16)),
        "i8" => ("int8", Some(Storage::I8)),
        "u8" => ("uint8", Some(Storage::U8)),
        "u16" => ("uint16", Some(Storage::U16)),
        "u32" => ("uint32", Some(Storage::U32)),
        "u64" => ("uint64", Some(Storage::U64)),
        "boolean" => ("bool", Some(Storage::Bool)),
        "f8e4m3" => ("float8_e4m3fn", Some(Storage::F8E4M3)),
        "f8e5m2" => ("float8_e5m2", Some(Storage::F8E5M2)),
        "u4" => ("uint4", None),
        "i4" => ("int4", None),
        "u1" => ("uint1", None),
        _ => ("unknown", None),
    }
}

fn onnx_type(t: &str) -> i64 {
    match t.to_ascii_lowercase().as_str() {
        "i32" => 6,
        "i64" => 7,
        "i8" => 3,
        "u8" => 2,
        "i16" => 5,
        "u16" => 4,
        "boolean" => 9,
        "f16" => 10,
        "f64" => 11,
        _ => 1,
    }
}

fn list(s: Option<&str>) -> Vec<i64> {
    s.unwrap_or("").split(',').filter_map(|v| v.trim().parse::<i64>().ok()).collect()
}

fn dims(port: &Element) -> Vec<i64> {
    port.all("dim").map(|d| d.text.trim().parse::<i64>().unwrap_or(-1)).collect()
}

struct Layer<'e> {
    id: String,
    name: String,
    kind: String,
    el: &'e Element,
    data: Option<&'e Element>,
    /// Input port ids in order, output (port id, dims, names).
    in_ports: Vec<(String, Vec<i64>)>,
    out_ports: Vec<(String, Vec<i64>, String)>,
}

impl Layer<'_> {
    fn attr(&self, k: &str) -> Option<&str> {
        self.data.and_then(|d| d.attr(k))
    }
    fn ints(&self, k: &str) -> Vec<i64> {
        list(self.attr(k))
    }
    fn float(&self, k: &str, d: f32) -> f32 {
        self.attr(k).and_then(|v| v.trim().parse().ok()).unwrap_or(d)
    }
    fn int(&self, k: &str, d: i64) -> i64 {
        self.attr(k).and_then(|v| v.trim().parse().ok()).unwrap_or(d)
    }
    fn flag(&self, k: &str) -> bool {
        self.attr(k).is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
    }
}

struct G {
    nodes: Vec<Json>,
    count: usize,
    consts: HashMap<String, Vec<f32>>,
    shapes: HashMap<String, Vec<i64>>,
}

impl G {
    fn node(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json) {
        let name = format!("{op}_{}", self.nodes.len());
        self.nodes.push(obj! { "name" => name, "op" => op, "inputs" => inputs.to_vec(), "outputs" => outputs.to_vec(), "attrs" => attrs });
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
        let n = self.temp(hint);
        self.constant_named(&n, shape, values);
        n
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
    fn transpose(&mut self, x: &str, perm: &[i64]) -> String {
        let t = self.temp(x);
        self.node("Transpose", &[x], &[&t], obj! { "perm" => perm.to_vec() });
        t
    }
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let xml_path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("bin")) { path.with_extension("xml") } else { path.to_path_buf() };
    let name = crate::source::display_name(&xml_path);
    let text = String::from_utf8_lossy(&read_file(&xml_path)?).into_owned();
    let root = xml::parse(&text)?;
    if root.local() != "net" {
        bail!("{name} is not an OpenVINO IR (the root element is <{}>)", root.local());
    }
    let bin_path = xml_path.with_extension("bin");
    let bin = if bin_path.is_file() { Some(read_file(&bin_path)?) } else { None };
    let mut source = MemorySource::new(path, "openvino");
    let layers_el = root.child("layers").ok_or_else(|| Error::new(format!("{name} has no <layers>")))?;
    let layers: Vec<Layer> = layers_el
        .all("layer")
        .map(|l| Layer {
            id: l.attr("id").unwrap_or("").to_string(),
            name: l.attr("name").unwrap_or("").to_string(),
            kind: l.attr("type").unwrap_or("").to_string(),
            el: l,
            data: l.child("data"),
            in_ports: l.child("input").map(|i| i.all("port").map(|p| (p.attr("id").unwrap_or("").to_string(), dims(p))).collect()).unwrap_or_default(),
            out_ports: l.child("output").map(|o| o.all("port").map(|p| (p.attr("id").unwrap_or("").to_string(), dims(p), p.attr("names").unwrap_or("").to_string())).collect()).unwrap_or_default(),
        })
        .collect();
    // Edges: (to layer, to port) -> (from layer, from port).
    let mut edges: HashMap<(String, String), (String, String)> = HashMap::new();
    if let Some(e) = root.child("edges") {
        for edge in e.all("edge") {
            let a = |k: &str| edge.attr(k).unwrap_or("").to_string();
            edges.insert((a("to-layer"), a("to-port")), (a("from-layer"), a("from-port")));
        }
    }
    let by_id: HashMap<&str, usize> = layers.iter().enumerate().map(|(i, l)| (l.id.as_str(), i)).collect();
    // Value names: a layer's first output is its name, others "name:port".
    let value = |layer: &str, port: &str| -> String {
        match by_id.get(layer).map(|&i| &layers[i]) {
            Some(l) if l.out_ports.first().is_some_and(|p| p.0 == port) => l.name.clone(),
            Some(l) => format!("{}:{port}", l.name),
            None => format!("{layer}:{port}"),
        }
    };
    let mut g = G { nodes: Vec::new(), count: 0, consts: HashMap::new(), shapes: HashMap::new() };
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut census: Vec<(String, i64)> = Vec::new();
    let mut failure: Option<String> = None;
    // Constants first (they become tensors), then everything else in file order.
    for l in layers.iter().filter(|l| l.kind == "Const") {
        let out = l.out_ports.first().map(|p| value(&l.id, &p.0)).unwrap_or_else(|| l.name.clone());
        let (dt, storage) = element_type(l.attr("element_type").unwrap_or("f32"));
        let shape = l.ints("shape");
        let numel = shape.iter().fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64));
        let (off, size) = (l.int("offset", 0).max(0) as usize, l.int("size", 0).max(0) as usize);
        let raw = bin.as_deref().and_then(|b| b.get(off..off.checked_add(size)?));
        let values = match (raw, storage) {
            (Some(r), Some(s)) if numel <= MAX_NUMEL => decode_exact(s, r, numel),
            (Some(r), None) if numel <= MAX_NUMEL => unpack_low_bits(dt, r, numel as usize),
            _ => Vec::new(),
        };
        let ushape: Vec<u64> = shape.iter().map(|&d| d.max(0) as u64).collect();
        if numel > 16 && dt.starts_with("float") || numel > 16 && dt.starts_with("bfloat") || values.len() as u64 != numel {
            if values.len() as u64 == numel {
                source.push(out.clone(), ushape, dt, size as u64, values);
            } else {
                source.push_unreadable(out.clone(), ushape, dt, size as u64, if bin.is_none() { "the .bin file is missing" } else { "the constant's bytes are outside the .bin file or in a packed type" });
                failure.get_or_insert_with(|| format!("{}: a constant ModelDive cannot decode", l.name));
            }
            g.shapes.insert(out, shape);
        } else {
            g.constant_named(&out, shape, values);
        }
    }
    for l in &layers {
        match census.iter_mut().find(|e| e.0 == l.kind) {
            Some(e) => e.1 += 1,
            None => census.push((l.kind.clone(), 1)),
        }
        for (k, (port, d, _)) in l.out_ports.iter().enumerate() {
            let _ = k;
            g.shapes.insert(value(&l.id, port), d.clone());
        }
        let ins: Vec<String> = l.in_ports.iter().map(|(p, _)| edges.get(&(l.id.clone(), p.clone())).map(|(fl, fp)| value(fl, fp)).unwrap_or_default()).collect();
        let out = l.out_ports.first().map(|p| value(&l.id, &p.0)).unwrap_or_else(|| l.name.clone());
        match l.kind.as_str() {
            "Const" => {}
            "Parameter" => {
                let shape = list(l.attr("shape").map(|s| s.replace('?', "-1")).as_deref());
                let mut shape = if shape.is_empty() { l.out_ports.first().map(|p| p.1.clone()).unwrap_or_default() } else { shape };
                // A dynamic batch runs as one example.
                if shape.first() == Some(&-1) && shape.len() > 1 {
                    shape[0] = 1;
                }
                let name = l.out_ports.first().map(|p| p.2.split(',').next().unwrap_or("").trim().to_string()).filter(|n| !n.is_empty()).unwrap_or_else(|| l.name.clone());
                if name != out {
                    g.un("Identity", &name, &out);
                }
                inputs.push(obj! { "name" => name, "shape" => shape });
            }
            "Result" => {
                let src = ins.first().cloned().unwrap_or_default();
                // Name the output after the producing port's tensor names, else the Result.
                let produced = l.in_ports.first().and_then(|(p, _)| edges.get(&(l.id.clone(), p.clone()))).and_then(|(fl, fp)| by_id.get(fl.as_str()).and_then(|&i| layers[i].out_ports.iter().find(|q| &q.0 == fp)).map(|q| q.2.split(',').next().unwrap_or("").trim().to_string())).filter(|n| !n.is_empty());
                let name = produced.filter(|n| *n != src).unwrap_or_else(|| l.name.clone());
                g.un("Identity", &src, &name);
                outputs.push(obj! { "name" => name, "shape" => l.in_ports.first().map(|p| p.1.clone()).unwrap_or_default() });
            }
            _ => {
                if failure.is_none() {
                    if let Err(e) = lower_layer(&mut g, &source, l, &ins, &out, &value) {
                        failure = Some(e.0);
                    }
                }
            }
        }
    }
    source.metadata = obj! {
        "opsets" => obj! { "ai.onnx" => 17 },
        "ir_version" => root.attr("version").unwrap_or(""),
        "model_name" => root.attr("name").unwrap_or(""),
        "layers" => layers.len(),
        "inputs" => inputs.clone(),
        "outputs" => outputs.clone(),
    };
    if bin.is_none() {
        source.metadata.insert("note", "the .bin weights file beside the .xml is missing");
    }
    if let Some(rt) = root.child("rt_info") {
        let mut info = Json::object();
        for c in rt.children.iter().take(64) {
            if let Some(v) = c.attr("value") {
                info.insert(c.local(), v);
            }
        }
        if !info.is_empty() {
            source.metadata.insert("rt_info", info);
        }
    }
    source.extras = obj! { "operators" => Json::Object(census.into_iter().map(|(k, v)| (k, Json::Int(v))).collect()) };
    match failure {
        Some(f) => source.metadata.insert("graph_note", f),
        None => source.graph = Some(obj! { "nodes" => Json::Array(g.nodes), "inputs" => inputs, "outputs" => outputs }),
    }
    Ok(source)
}

fn pads(l: &Layer, attrs: &mut Json, spatial: usize) {
    match l.attr("auto_pad").unwrap_or("explicit") {
        "same_upper" => attrs.insert("auto_pad", "SAME_UPPER"),
        "same_lower" => attrs.insert("auto_pad", "SAME_LOWER"),
        "valid" => attrs.insert("pads", vec![0i64; 2 * spatial]),
        _ => {
            let (mut b, e) = (l.ints("pads_begin"), l.ints("pads_end"));
            b.resize(spatial, 0);
            let mut e = e;
            e.resize(spatial, 0);
            b.extend(e);
            attrs.insert("pads", b);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn lower_layer(g: &mut G, source: &MemorySource, l: &Layer, ins: &[String], out: &str, value: &dyn Fn(&str, &str) -> String) -> Result<()> {
    let x = ins.first().cloned().unwrap_or_default();
    let y = ins.get(1).cloned().unwrap_or_default();
    let rank_in = |k: usize| l.in_ports.get(k).map_or(0, |p| p.1.len()) as i64;
    let int_values = |g: &G, n: &str| -> Option<Vec<i64>> { g.consts.get(n).map(Vec::as_slice).or_else(|| source.get(n)).map(|v| v.iter().map(|&f| f as i64).collect()) };
    let need = |v: Option<Vec<i64>>, what: &str| v.ok_or_else(|| Error::new(format!("{} ({}): {what} must be a constant", l.name, l.kind)));
    let simple = match l.kind.as_str() {
        "ReLU" | "Relu" => Some("Relu"),
        "Sigmoid" => Some("Sigmoid"),
        "Tanh" => Some("Tanh"),
        "Exp" => Some("Exp"),
        "Log" => Some("Log"),
        "Sqrt" => Some("Sqrt"),
        "Abs" => Some("Abs"),
        "Negative" => Some("Neg"),
        "Floor" => Some("Floor"),
        "Ceiling" => Some("Ceil"),
        "Erf" => Some("Erf"),
        "Sin" => Some("Sin"),
        "Cos" => Some("Cos"),
        "HSwish" => Some("HardSwish"),
        "Mish" => Some("Mish"),
        "SoftPlus" => Some("Softplus"),
        "SoftSign" => Some("Softsign"),
        "Sign" => Some("Sign"),
        "LogicalNot" => Some("Not"),
        "ShapeOf" => Some("Shape"),
        _ => None,
    };
    if let Some(op) = simple {
        g.un(op, &x, out);
        return Ok(());
    }
    let binary = match l.kind.as_str() {
        "Add" => Some("Add"),
        "Subtract" => Some("Sub"),
        "Multiply" => Some("Mul"),
        "Divide" => Some("Div"),
        "Maximum" => Some("Max"),
        "Minimum" => Some("Min"),
        "Power" => Some("Pow"),
        "Equal" => Some("Equal"),
        "Less" => Some("Less"),
        "LessEqual" => Some("LessOrEqual"),
        "Greater" => Some("Greater"),
        "GreaterEqual" => Some("GreaterOrEqual"),
        "LogicalAnd" => Some("And"),
        "LogicalOr" => Some("Or"),
        _ => None,
    };
    if let Some(op) = binary {
        g.bin(op, &x, &y, out);
        return Ok(());
    }
    match l.kind.as_str() {
        "SquaredDifference" => {
            let d = g.temp(out);
            g.bin("Sub", &x, &y, &d);
            g.bin("Mul", &d, &d, out);
        }
        "HSigmoid" => g.node("HardSigmoid", &[&x], &[out], obj! { "alpha" => 1.0 / 6.0, "beta" => 0.5 }),
        "Gelu" => {
            if l.attr("approximation_mode").is_some_and(|m| m.eq_ignore_ascii_case("tanh")) {
                g.node("Gelu", &[&x], &[out], obj! { "approximate" => "tanh" });
            } else {
                g.un("Gelu", &x, out);
            }
        }
        "Swish" => {
            let s = g.temp(out);
            if ins.len() > 1 {
                let m = g.temp(out);
                g.bin("Mul", &x, &y, &m);
                g.un("Sigmoid", &m, &s);
            } else {
                g.un("Sigmoid", &x, &s);
            }
            g.bin("Mul", &x, &s, out);
        }
        "Elu" => g.node("Elu", &[&x], &[out], obj! { "alpha" => l.float("alpha", 1.0) }),
        "Selu" => {
            let first = |n: &str| g.consts.get(n).map(Vec::as_slice).or_else(|| source.get(n)).and_then(|v| v.first().copied());
            let (alpha, gamma) = (first(&y), ins.get(2).and_then(|n| first(n)));
            let (Some(alpha), Some(gamma)) = (alpha, gamma) else { bail!("{}: Selu parameters must be constants", l.name) };
            g.node("Selu", &[&x], &[out], obj! { "alpha" => alpha, "gamma" => gamma });
        }
        "Clamp" => {
            let (lo, hi) = (g.scalar(l.float("min", f32::MIN)), g.scalar(l.float("max", f32::MAX)));
            g.node("Clip", &[&x, &lo, &hi], &[out], Json::object());
        }
        "PRelu" | "PReLU" => {
            let slope_rank = l.in_ports.get(1).map_or(0, |p| p.1.len());
            let r = rank_in(0);
            if slope_rank == 1 && (3..=16).contains(&r) {
                let mut shape = vec![-1i64];
                shape.extend(std::iter::repeat_n(1, (r - 2) as usize));
                let s = g.ints(&shape);
                let t = g.temp(&y);
                g.bin("Reshape", &y, &s, &t);
                g.bin("PRelu", &x, &t, out);
            } else {
                g.bin("PRelu", &x, &y, out);
            }
        }
        "SoftMax" | "Softmax" => g.node("Softmax", &[&x], &[out], obj! { "axis" => l.int("axis", 1) }),
        "LogSoftmax" => g.node("LogSoftmax", &[&x], &[out], obj! { "axis" => l.int("axis", 1) }),
        "Convolution" | "GroupConvolution" => {
            let ws = l.in_ports.get(1).map(|p| p.1.clone()).unwrap_or_default();
            let group = l.kind == "GroupConvolution";
            let spatial = ws.len().saturating_sub(if group { 3 } else { 2 });
            if spatial == 0 {
                bail!("{}: a filter of rank {}", l.name, ws.len());
            }
            let (w, groups) = if group {
                if ws[0] <= 0 || ws[1] <= 0 {
                    bail!("{}: invalid GroupConvolution filter shape {:?}", l.name, ws);
                }
                let out_ch = ws[0].checked_mul(ws[1]).ok_or_else(|| Error::new(format!("{}: GroupConvolution channel overflow", l.name)))?;
                let mut shape = vec![out_ch, ws[2]];
                shape.extend_from_slice(&ws[3..]);
                let s = g.ints(&shape);
                let t = g.temp(&y);
                g.bin("Reshape", &y, &s, &t);
                (t, ws[0])
            } else {
                (y.clone(), 1)
            };
            let mut attrs = obj! { "strides" => l.ints("strides"), "dilations" => l.ints("dilations"), "group" => groups, "kernel_shape" => ws[ws.len() - spatial..].to_vec() };
            pads(l, &mut attrs, spatial);
            g.node("Conv", &[&x, &w], &[out], attrs);
        }
        "MaxPool" | "AvgPool" => {
            let kernel = l.ints("kernel");
            let mut attrs = obj! { "kernel_shape" => kernel.clone(), "strides" => l.ints("strides"), "ceil_mode" => i64::from(l.attr("rounding_type").is_some_and(|r| r.eq_ignore_ascii_case("ceil"))) };
            pads(l, &mut attrs, kernel.len());
            if l.kind == "AvgPool" {
                attrs.insert("count_include_pad", i64::from(!l.flag("exclude-pad")));
                g.node("AveragePool", &[&x], &[out], attrs);
            } else {
                let d = l.ints("dilations");
                if !d.is_empty() {
                    attrs.insert("dilations", d);
                }
                g.node("MaxPool", &[&x], &[out], attrs);
            }
        }
        "MatMul" => {
            let mut a = x.clone();
            let mut b = y.clone();
            for (k, name, flag) in [(0usize, &mut a, l.flag("transpose_a")), (1, &mut b, l.flag("transpose_b"))] {
                let r = rank_in(k);
                if flag && r >= 2 {
                    let mut perm: Vec<i64> = (0..r).collect();
                    perm.swap(r as usize - 2, r as usize - 1);
                    *name = g.transpose(name, &perm);
                }
            }
            g.bin("MatMul", &a, &b, out);
        }
        "Reshape" => g.bin("Reshape", &x, &y, out),
        "Transpose" => {
            let perm = need(int_values(g, &y), "the order")?;
            g.node("Transpose", &[&x], &[out], obj! { "perm" => perm });
        }
        "Concat" => {
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[out], obj! { "axis" => l.int("axis", 0) });
        }
        "Squeeze" => {
            if ins.len() > 1 {
                g.bin("Squeeze", &x, &y, out);
            } else {
                g.un("Squeeze", &x, out);
            }
        }
        "Unsqueeze" => g.bin("Unsqueeze", &x, &y, out),
        "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceL2" => {
            let axes = need(int_values(g, &y), "the axes")?;
            let keep = i64::from(l.flag("keep_dims"));
            if l.kind == "ReduceSum" {
                g.node("ReduceSum", &[&x, &y], &[out], obj! { "keepdims" => keep });
            } else {
                g.node(&l.kind, &[&x], &[out], obj! { "axes" => axes, "keepdims" => keep });
            }
        }
        "StridedSlice" => {
            let begin = need(int_values(g, &y), "begin")?;
            let end = need(ins.get(2).and_then(|n| int_values(g, n)), "end")?;
            let strides = ins.get(3).and_then(|n| int_values(g, n)).unwrap_or_else(|| vec![1; begin.len()]);
            let mask = |k: &str| l.ints(k);
            let (bm, em, nm, sm, el) = (mask("begin_mask"), mask("end_mask"), mask("new_axis_mask"), mask("shrink_axis_mask"), mask("ellipsis_mask"));
            let on = |m: &[i64], i: usize| m.get(i).copied().unwrap_or(0) == 1;
            let m = begin.len().min(end.len());
            let ell = if (0..m).any(|i| on(&el, i)) {
                let used = (0..m).filter(|&i| !on(&nm, i) && !on(&el, i)).count() as i64;
                (rank_in(0) - used).max(0)
            } else {
                0
            };
            let big = 1i64 << 31;
            let (mut axes, mut starts, mut ends, mut steps, mut shrink, mut new_axes) = (vec![], vec![], vec![], vec![], vec![], vec![]);
            let (mut ia, mut op) = (0i64, 0i64);
            for i in 0..m {
                if on(&el, i) {
                    ia += ell;
                    op += ell;
                    continue;
                }
                if on(&nm, i) {
                    new_axes.push(op);
                    op += 1;
                    continue;
                }
                let st = strides.get(i).copied().filter(|&s| s != 0).unwrap_or(1);
                if on(&sm, i) {
                    starts.push(begin[i]);
                    ends.push(if begin[i] == -1 { big } else { begin[i] + 1 });
                    steps.push(1);
                    shrink.push(ia);
                } else {
                    starts.push(if on(&bm, i) { if st > 0 { 0 } else { big } } else { begin[i] });
                    ends.push(if on(&em, i) { if st > 0 { big } else { -big } } else { end[i] });
                    steps.push(st);
                    op += 1;
                }
                axes.push(ia);
                ia += 1;
            }
            let (s, e, a, st) = (g.ints(&starts), g.ints(&ends), g.ints(&axes), g.ints(&steps));
            let mut cur = g.temp(out);
            g.node("Slice", &[&x, &s, &e, &a, &st], &[&cur], Json::object());
            if !shrink.is_empty() {
                let q = g.ints(&shrink);
                let n = g.temp(out);
                g.bin("Squeeze", &cur, &q, &n);
                cur = n;
            }
            if !new_axes.is_empty() {
                let q = g.ints(&new_axes);
                let n = g.temp(out);
                g.bin("Unsqueeze", &cur, &q, &n);
                cur = n;
            }
            g.un("Identity", &cur, out);
        }
        "Gather" => {
            if l.int("batch_dims", 0) != 0 {
                bail!("{}: gather with batch_dims is not lowered", l.name);
            }
            let axis = ins.get(2).and_then(|n| int_values(g, n)).and_then(|v| v.first().copied()).unwrap_or(0);
            g.node("Gather", &[&x, &y], &[out], obj! { "axis" => axis });
        }
        "Interpolate" => {
            let want = l.out_ports.first().map(|p| p.1.clone()).unwrap_or_default();
            if want.iter().any(|&d| d <= 0) {
                bail!("{}: a resize to a dynamic size", l.name);
            }
            let mode = match l.attr("mode").unwrap_or("nearest") {
                "linear" | "linear_onnx" | "bilinear_pillow" => "linear",
                "cubic" | "bicubic_pillow" => "cubic",
                _ => "nearest",
            };
            let nearest = match l.attr("nearest_mode").unwrap_or("round_prefer_floor") {
                "simple" => "floor",
                m => m,
            };
            let ct = l.attr("coordinate_transformation_mode").unwrap_or("half_pixel");
            let sizes = g.ints(&want);
            g.node("Resize", &[&x, "", "", &sizes], &[out], obj! { "mode" => mode, "coordinate_transformation_mode" => ct, "nearest_mode" => nearest, "cubic_coeff_a" => l.float("cube_coeff", -0.75) });
        }
        "FakeQuantize" => {
            if ins.len() < 5 {
                bail!("{}: FakeQuantize needs five inputs", l.name);
            }
            let levels = (l.int("levels", 256) - 1).max(1) as f32;
            let (il, ih, ol, oh) = (&ins[1], &ins[2], &ins[3], &ins[4]);
            let lv = g.scalar(levels);
            let [c, d, r, q, qr, s, od, t] = [0; 8].map(|_| g.temp(out));
            g.bin("Max", &x, il, &c);
            let c2 = g.temp(out);
            g.bin("Min", &c, ih, &c2);
            g.bin("Sub", &c2, il, &d);
            g.bin("Sub", ih, il, &r);
            g.bin("Div", &d, &r, &q);
            g.bin("Mul", &q, &lv, &qr);
            let rq = g.temp(out);
            g.un("Round", &qr, &rq);
            g.bin("Div", &rq, &lv, &s);
            g.bin("Sub", oh, ol, &od);
            g.bin("Mul", &s, &od, &t);
            g.bin("Add", &t, ol, out);
        }
        "Convert" => g.node("Cast", &[&x], &[out], obj! { "to" => onnx_type(l.attr("destination_type").unwrap_or("f32")) }),
        "Broadcast" => {
            if l.attr("mode").is_some_and(|m| m != "numpy" && m != "bidirectional") {
                bail!("{}: broadcast mode {:?} is not lowered", l.name, l.attr("mode"));
            }
            g.bin("Expand", &x, &y, out);
        }
        "Select" => g.node("Where", &[&x, &y, ins.get(2).map_or("", String::as_str)], &[out], Json::object()),
        "Tile" => g.bin("Tile", &x, &y, out),
        "Range" => g.node("Range", &[&x, &y, ins.get(2).map_or("", String::as_str)], &[out], Json::object()),
        "Einsum" => {
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("Einsum", &refs, &[out], obj! { "equation" => l.attr("equation").unwrap_or("") });
        }
        "Pad" => {
            let b = need(int_values(g, &y), "pads_begin")?;
            let e = need(ins.get(2).and_then(|n| int_values(g, n)), "pads_end")?;
            let mut p = b;
            p.extend(e);
            let c = g.ints(&p);
            let mode = match l.attr("pad_mode").unwrap_or("constant") { "reflect" => "reflect", "edge" => "edge", "constant" => "constant", m => bail!("{}: pad mode {m} is not lowered", l.name) };
            match ins.get(3) {
                Some(v) => g.node("Pad", &[&x, &c, v], &[out], obj! { "mode" => mode }),
                None => g.node("Pad", &[&x, &c], &[out], obj! { "mode" => mode }),
            }
        }
        "Split" | "VariadicSplit" => {
            let axis = need(int_values(g, &y), "the axis")?.first().copied().unwrap_or(0);
            let outs: Vec<String> = l.out_ports.iter().map(|p| value(&l.id, &p.0)).collect();
            let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
            if l.kind == "VariadicSplit" {
                let mut sizes = need(ins.get(2).and_then(|n| int_values(g, n)), "the split lengths")?;
                if let Some(i) = sizes.iter().position(|&s| s < 0) {
                    let r = rank_in(0);
                    let a = if axis < 0 { axis + r } else { axis };
                    let dim = l.in_ports.first().and_then(|p| p.1.get(a.max(0) as usize).copied()).filter(|&d| d >= 0).ok_or_else(|| Error::new(format!("{}: a split of a dynamic dimension", l.name)))?;
                    let rest: i64 = sizes.iter().filter(|&&s| s >= 0).fold(0i64, |a, &b| a.saturating_add(b));
                    if dim < rest {
                        bail!("{}: split lengths exceed dimension {dim}", l.name);
                    }
                    sizes[i] = dim - rest;
                }
                let s = g.ints(&sizes);
                g.node("Split", &[&x, &s], &refs, obj! { "axis" => axis });
            } else {
                g.node("Split", &[&x], &refs, obj! { "axis" => axis, "num_outputs" => outs.len() });
            }
        }
        "MVN" => {
            let axes = if ins.len() > 1 { need(int_values(g, &y), "the axes")? } else { (1..rank_in(0)).collect() };
            let eps = g.scalar(l.float("eps", 1e-9));
            let [m, d, d2, v, ve, sd] = [0; 6].map(|_| g.temp(out));
            g.node("ReduceMean", &[&x], &[&m], obj! { "axes" => axes.clone(), "keepdims" => 1 });
            g.bin("Sub", &x, &m, &d);
            if l.attr("normalize_variance").is_some_and(|v| v == "false") {
                g.un("Identity", &d, out);
                return Ok(());
            }
            g.bin("Mul", &d, &d, &d2);
            g.node("ReduceMean", &[&d2], &[&v], obj! { "axes" => axes, "keepdims" => 1 });
            if l.attr("eps_mode").is_some_and(|m| m.eq_ignore_ascii_case("outside_sqrt")) {
                g.un("Sqrt", &v, &sd);
                g.bin("Add", &sd, &eps, &ve);
                g.bin("Div", &d, &ve, out);
            } else {
                g.bin("Add", &v, &eps, &ve);
                g.un("Sqrt", &ve, &sd);
                g.bin("Div", &d, &sd, out);
            }
        }
        "GRUSequence" | "LSTMSequence" => {
            let lstm = l.kind == "LSTMSequence";
            let dir = l.attr("direction").unwrap_or("forward");
            let hidden = l.int("hidden_size", 0);
            if !(1..=(1 << 16)).contains(&hidden) {
                bail!("{}: invalid recurrent hidden_size {hidden}", l.name);
            }
            if l.attr("activations").is_some_and(|a| a.replace(' ', "") != if lstm { "sigmoid,tanh,tanh" } else { "sigmoid,tanh" }) || l.float("clip", 0.0) != 0.0 {
                bail!("{}: recurrent layers with custom activations or clipping are not lowered", l.name);
            }
            // Inputs: X, H0, (C0), seq_lengths, W, R, B.
            let (h0, c0, w, r, b) = if lstm && ins.len() >= 7 { (&ins[1], Some(&ins[2]), &ins[4], &ins[5], &ins[6]) } else if !lstm && ins.len() >= 6 { (&ins[1], None, &ins[3], &ins[4], &ins[5]) } else { bail!("{}: a recurrent layer with {} inputs", l.name, ins.len()) };
            let bv = g.consts.get(b).map(Vec::as_slice).or_else(|| source.get(b)).map(<[f32]>::to_vec);
            let gates = if lstm { 4 } else { 3 };
            let dirs = if dir == "bidirectional" { 2 } else { 1 };
            // Reorder gates and build the ONNX bias [W biases, R biases].
            let reorder = |g: &mut G, t: &str, rows_per_gate: i64, inner: i64| -> String {
                if !lstm {
                    return t.to_string();
                }
                // OpenVINO LSTM gates are f, i, c, o; ONNX wants i, o, f, c.
                let parts: Vec<String> = (0..4).map(|_| g.temp(t)).collect();
                let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
                g.node("Split", &[t], &refs, obj! { "axis" => 1, "num_outputs" => 4 });
                let out = g.temp(t);
                g.node("Concat", &[&parts[1], &parts[3], &parts[0], &parts[2]], &[&out], obj! { "axis" => 1 });
                let _ = (rows_per_gate, inner);
                out
            };
            let wo = reorder(g, w, hidden, 0);
            let ro = reorder(g, r, hidden, 0);
            let bias_len = l.in_ports.get(if lstm { 6 } else { 5 }).and_then(|p| p.1.get(1).copied()).unwrap_or(gates * hidden);
            let linear_before_reset = l.flag("linear_before_reset");
            let bo = if !lstm && linear_before_reset && bias_len == 4 * hidden {
                // [zr (W+R), hW, hR] -> W biases [z r hW], R biases [0 0 hR].
                let bvals = bv.ok_or_else(|| Error::new(format!("{}: the bias must be a constant", l.name)))?;
                let h = hidden as usize;
                let need_len = dirs * 4 * h;
                if bvals.len() < need_len {
                    bail!("{}: GRU bias has {} values, expected at least {need_len}", l.name, bvals.len());
                }
                let mut full = Vec::with_capacity(dirs * 6 * h);
                for d in 0..dirs {
                    let s = &bvals[d * 4 * h..(d + 1) * 4 * h];
                    full.extend_from_slice(&s[..3 * h]);
                    full.extend(std::iter::repeat_n(0.0, 2 * h));
                    full.extend_from_slice(&s[3 * h..4 * h]);
                }
                g.constant("gru_bias", vec![dirs as i64, 6 * hidden], full)
            } else {
                let bb = reorder(g, b, hidden, 0);
                let z = g.constant("zeros", vec![dirs as i64, gates * hidden], vec![0.0; dirs * (gates * hidden) as usize]);
                let o = g.temp(b);
                g.node("Concat", &[&bb, &z], &[&o], obj! { "axis" => 1 });
                o
            };
            let xt = g.transpose(&x, &[1, 0, 2]);
            let h0t = g.transpose(h0, &[1, 0, 2]);
            let (yv, hv) = (g.temp(out), g.temp(out));
            let mut attrs = obj! { "hidden_size" => hidden, "direction" => match dir { "reverse" => "reverse", "bidirectional" => "bidirectional", _ => "forward" } };
            if !lstm {
                attrs.insert("linear_before_reset", i64::from(linear_before_reset));
            }
            let outs: Vec<String> = l.out_ports.iter().map(|p| value(&l.id, &p.0)).collect();
            if lstm {
                let c0t = g.transpose(c0.map_or("", String::as_str), &[1, 0, 2]);
                let cv = g.temp(out);
                g.node("LSTM", &[&xt, &wo, &ro, &bo, "", &h0t, &c0t], &[&yv, &hv, &cv], attrs);
                if let Some(o) = outs.get(2) {
                    g.node("Transpose", &[&cv], &[o], obj! { "perm" => vec![1i64, 0, 2] });
                }
            } else {
                g.node("GRU", &[&xt, &wo, &ro, &bo, "", &h0t], &[&yv, &hv], attrs);
            }
            if let Some(o) = outs.first() {
                g.node("Transpose", &[&yv], &[o], obj! { "perm" => vec![2i64, 1, 0, 3] });
            }
            if let Some(o) = outs.get(1) {
                g.node("Transpose", &[&hv], &[o], obj! { "perm" => vec![1i64, 0, 2] });
            }
        }
        other => bail!("{}: OpenVINO layer {other} is not lowered yet", l.name),
    }
    let _ = &l.el;
    Ok(())
}
