//! Apache MXNet: `NAME-symbol.json` (the graph: `nodes` with `op`, `name`, `attrs`, `inputs` as
//! [node, output, version]; `heads`) and `NAME-EPOCH.params` (an NDArray list).
//!
//! The list (src/ndarray/ndarray.cc): u64 magic 0x112, u64 reserved, u64 count, the arrays, u64
//! count, the names (u64 length + bytes, `arg:` / `aux:` prefixes). An array starts with a u32
//! magic: V2 0xF993FAC9 / V3 0xF993FACA (i32 storage type, shape as i32 ndim + i64 dims, context
//! i32 dev_type + i32 dev_id, i32 type flag, data), V1 0xF993FAC8 (no storage type), or the
//! legacy layout where the first u32 is ndim and dims are u32. Only dense arrays are read.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::memory::{decode_exact, read_file, MemorySource};
use super::netbuild::{census, numel, Net, MAX_NUMEL};
use crate::{bail, obj, Json, Result, Storage};

const LIST_MAGIC: u64 = 0x112;
const V1: u32 = 0xF993_FAC8;
const V2: u32 = 0xF993_FAC9;
const V3: u32 = 0xF993_FACA;

pub fn sniff_params(head: &[u8]) -> bool {
    head.len() >= 16 && u64::from_le_bytes(head[..8].try_into().unwrap_or([0; 8])) == LIST_MAGIC && head[8..16].iter().all(|&b| b == 0)
}

pub fn sniff_symbol(head: &[u8]) -> bool {
    let t = String::from_utf8_lossy(&head[..head.len().min(4096)]);
    t.trim_start().starts_with('{') && t.contains("\"nodes\"") && t.contains("\"op\"") && t.contains("\"inputs\"") && (t.contains("\"null\"") || t.contains("\"arg_nodes\"") || t.contains("\"heads\""))
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| crate::Error::new("the .params file ends early"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap_or([0; 8])))
    }
}

/// (shape, dtype name, values) of one array; None for an empty one.
type Array = Option<(Vec<i64>, &'static str, Vec<f32>, u64)>;

fn read_array(r: &mut Reader) -> Result<Array> {
    let magic = r.u32()?;
    let shape: Vec<i64> = match magic {
        V2 | V3 => {
            let stype = r.u32()? as i32;
            if stype != 0 {
                bail!("sparse arrays (storage type {stype}) are not read");
            }
            let nd = r.u32()? as i32;
            if nd < 0 {
                return Ok(None);
            }
            if nd > 32 {
                bail!("array with {nd} dims");
            }
            (0..nd).map(|_| r.u64().map(|v| v as i64)).collect::<Result<_>>()?
        }
        V1 => {
            let nd = r.u32()? as usize;
            if nd > 32 {
                bail!("array with {nd} dims");
            }
            (0..nd).map(|_| r.u64().map(|v| v as i64)).collect::<Result<_>>()?
        }
        nd => {
            if nd > 32 {
                bail!("unknown array header {nd:#x}");
            }
            (0..nd).map(|_| r.u32().map(i64::from)).collect::<Result<_>>()?
        }
    };
    if shape.is_empty() && magic != V3 || shape.iter().any(|&d| d < 0) {
        return Ok(None);
    }
    let _ctx = r.take(8)?;
    let flag = r.u32()? as i32;
    let (dt, storage, size) = match flag {
        0 => ("float32", Storage::F32, 4),
        1 => ("float64", Storage::F64, 8),
        2 => ("float16", Storage::F16, 2),
        3 => ("uint8", Storage::U8, 1),
        4 => ("int32", Storage::I32, 4),
        5 => ("int8", Storage::I8, 1),
        6 => ("int64", Storage::I64, 8),
        7 => ("bool", Storage::Bool, 1),
        12 => ("bfloat16", Storage::BF16, 2),
        other => bail!("array type flag {other}"),
    };
    let n = numel(&shape);
    if n > MAX_NUMEL {
        bail!("array too large");
    }
    let bytes = r.take(n as usize * size)?;
    Ok(Some((shape, dt, decode_exact(storage, bytes, n), n * size as u64)))
}

/// Name -> array from a .params file.
fn read_params(b: &[u8]) -> Result<Vec<(String, Vec<i64>, &'static str, Vec<f32>, u64)>> {
    let mut r = Reader { b, pos: 0 };
    if r.u64()? != LIST_MAGIC {
        bail!("not an MXNet NDArray list");
    }
    let _ = r.u64()?;
    let n = r.u64()?;
    if n > 1 << 20 {
        bail!("too many arrays");
    }
    let arrays = (0..n).map(|_| read_array(&mut r)).collect::<Result<Vec<_>>>()?;
    let k = r.u64()?;
    if k != 0 && k != n {
        bail!("{n} arrays but {k} names");
    }
    let mut names = Vec::new();
    for _ in 0..k {
        let len = r.u64()? as usize;
        if len > 1 << 16 {
            bail!("name too long");
        }
        names.push(String::from_utf8_lossy(r.take(len)?).into_owned());
    }
    Ok(arrays.into_iter().enumerate().filter_map(|(i, a)| {
        let (s, d, v, nb) = a?;
        let name = names.get(i).cloned().unwrap_or_else(|| format!("array{i}"));
        let name = name.strip_prefix("arg:").or_else(|| name.strip_prefix("aux:")).map(String::from).unwrap_or(name);
        Some((name, s, d, v, nb))
    }).collect())
}

fn pair(path: &Path) -> (Option<PathBuf>, Option<PathBuf>) {
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let fname = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    if let Some(stem) = fname.strip_suffix("-symbol.json") {
        // The last epoch's params.
        let mut found: Vec<PathBuf> = std::fs::read_dir(&dir).map(|r| r.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| {
            let n = n.to_string_lossy();
            n.starts_with(&format!("{stem}-")) && n.ends_with(".params")
        })).collect()).unwrap_or_default();
        found.sort();
        let single = dir.join(format!("{stem}.params"));
        return (Some(path.to_path_buf()), found.pop().or_else(|| single.is_file().then_some(single)));
    }
    if fname.ends_with(".params") {
        let base = fname.trim_end_matches(".params");
        let stem = base.rsplit_once('-').filter(|(_, e)| e.chars().all(|c| c.is_ascii_digit())).map_or(base, |(s, _)| s);
        let sym = dir.join(format!("{stem}-symbol.json"));
        return (sym.is_file().then_some(sym), Some(path.to_path_buf()));
    }
    (Some(path.to_path_buf()), None)
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    let (sym_path, params_path) = pair(path);
    let mut source = MemorySource::new(path, "mxnet");
    let mut weights: HashMap<String, (Vec<i64>, Vec<f32>)> = HashMap::new();
    if let Some(p) = &params_path {
        let list = read_params(&read_file(p)?).map_err(|e| crate::Error::new(format!("{}: {e}", crate::source::display_name(p))))?;
        for (n, s, d, v, nb) in list {
            source.push(n.clone(), s.iter().map(|&x| x as u64).collect(), d, nb, v.clone());
            weights.insert(n, (s, v));
        }
    }
    source.metadata = obj! { "opsets" => obj! { "ai.onnx" => 17 }, "params" => params_path.as_deref().map(crate::source::display_name).unwrap_or_default() };
    let Some(sym_path) = sym_path else {
        source.metadata.insert("note", "no -symbol.json beside the .params: weights only");
        return Ok(source);
    };
    let text = String::from_utf8_lossy(&read_file(&sym_path)?).into_owned();
    let sym = Json::parse(&text).map_err(|e| crate::Error::new(format!("{name}: {e}")))?;
    let nodes = sym.get("nodes").and_then(Json::as_array).ok_or_else(|| crate::Error::new(format!("{name} has no nodes")))?;
    if let Some(v) = sym.at(&["attrs", "mxnet_version"]).and_then(Json::as_array).and_then(|a| a.get(1)).and_then(Json::as_i64) {
        source.metadata.insert("mxnet_version", format!("{}.{}.{}", v / 10000, v / 100 % 100, v % 100));
    }
    source.metadata.insert("nodes", nodes.len());
    let kinds: Vec<String> = nodes.iter().filter_map(|n| n.get("op").and_then(Json::as_str)).filter(|o| *o != "null").map(String::from).collect();
    source.extras = obj! { "operators" => census(&kinds) };
    if params_path.is_none() {
        source.metadata.insert("note", "no .params beside the symbol: structure only");
    }
    match lower(&mut source, &sym, nodes, &weights) {
        Ok(g) if params_path.is_some() => source.graph = Some(g),
        Ok(_) => {}
        Err(e) => source.metadata.insert("graph_note", e),
    }
    Ok(source)
}

fn attrs(n: &Json) -> HashMap<String, String> {
    let a = n.get("attrs").or_else(|| n.get("attr")).or_else(|| n.get("param"));
    a.and_then(Json::as_object).map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_str().map(String::from).unwrap_or_else(|| v.to_compact()))).collect()).unwrap_or_default()
}

fn tuple(s: Option<&String>) -> Vec<i64> {
    s.map(|s| s.trim_matches(|c| c == '(' || c == ')' || c == '[' || c == ']').split(',').filter_map(|v| v.trim().trim_end_matches('L').parse().ok()).collect()).unwrap_or_default()
}

fn flag(s: Option<&String>, d: bool) -> bool {
    s.map_or(d, |v| matches!(v.trim(), "True" | "true" | "1"))
}

fn num(s: Option<&String>, d: f32) -> f32 {
    s.and_then(|v| v.trim().parse().ok()).unwrap_or(d)
}

fn lower(source: &mut MemorySource, sym: &Json, nodes: &[Json], weights: &HashMap<String, (Vec<i64>, Vec<f32>)>) -> std::result::Result<Json, String> {
    let mut g = Net::default();
    let names: Vec<String> = nodes.iter().map(|n| n.get("name").and_then(Json::as_str).unwrap_or("").to_string()).collect();
    let value = |id: usize, k: usize| -> String {
        let n = names.get(id).cloned().unwrap_or_default();
        if k == 0 { n } else { format!("{n}:{k}") }
    };
    for (i, n) in nodes.iter().enumerate() {
        let op = n.get("op").and_then(Json::as_str).unwrap_or("");
        let a = attrs(n);
        let ins: Vec<String> = n.get("inputs").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|e| {
            let e = e.as_array()?;
            Some(value(e.first()?.as_i64()? as usize, e.get(1).and_then(Json::as_i64).unwrap_or(0) as usize))
        }).collect();
        let out = names[i].clone();
        if op == "null" {
            if weights.contains_key(&out) || out.ends_with("_label") {
                continue;
            }
            let mut shape = tuple(a.get("__shape__"));
            if shape.is_empty() {
                shape = guess_input(nodes, i, weights);
            }
            if shape.first() == Some(&0) {
                shape[0] = 1;
            }
            g.input(&out, shape);
            continue;
        }
        lower_node(&mut g, source, op, &a, &ins, &out, weights).map_err(|e| format!("node {out} ({op}): {e}"))?;
    }
    for h in sym.get("heads").and_then(Json::as_array).unwrap_or(&[]) {
        if let Some(e) = h.as_array() {
            let id = e.first().and_then(Json::as_i64).unwrap_or(-1);
            if id >= 0 && (id as usize) < nodes.len() {
                g.output(&value(id as usize, e.get(1).and_then(Json::as_i64).unwrap_or(0) as usize));
            }
        }
    }
    if g.inputs.is_empty() || g.outputs.is_empty() {
        return Err("the symbol has no data input or no output".into());
    }
    Ok(g.graph())
}

/// An input shape from the first layer that reads the variable.
fn guess_input(nodes: &[Json], id: usize, weights: &HashMap<String, (Vec<i64>, Vec<f32>)>) -> Vec<i64> {
    for n in nodes {
        let reads = n.get("inputs").and_then(Json::as_array).is_some_and(|ins| ins.first().and_then(Json::as_array).and_then(|e| e.first()).and_then(Json::as_i64) == Some(id as i64));
        if !reads {
            continue;
        }
        let wname = n.get("inputs").and_then(Json::as_array).and_then(|ins| ins.get(1)).and_then(Json::as_array).and_then(|e| e.first()).and_then(Json::as_i64).and_then(|w| nodes.get(w as usize)).and_then(|w| w.get("name")).and_then(Json::as_str).unwrap_or("");
        let w = weights.get(wname).map(|w| w.0.clone()).unwrap_or_default();
        return match n.get("op").and_then(Json::as_str) {
            Some("Convolution") if w.len() == 4 => vec![1, w[1] * tuple(attrs(n).get("num_group")).first().copied().unwrap_or(1), 224, 224],
            Some("FullyConnected") if w.len() == 2 => vec![1, w[1]],
            _ => vec![1, 3, 224, 224],
        };
    }
    vec![1, 3, 224, 224]
}

fn lower_node(g: &mut Net, source: &mut MemorySource, op: &str, a: &HashMap<String, String>, ins: &[String], out: &str, weights: &HashMap<String, (Vec<i64>, Vec<f32>)>) -> std::result::Result<(), String> {
    let x = ins.first().cloned().ok_or("no input")?;
    let input = |k: usize| ins.get(k).cloned().ok_or_else(|| format!("input {k} is missing"));
    let scalar = |g: &mut Net| g.scalar(num(a.get("scalar"), 0.0));
    let _ = source;
    match op {
        "Convolution" | "Deconvolution" => {
            let k = tuple(a.get("kernel"));
            let nd = k.len();
            let pick = |key: &str, d: i64| -> Vec<i64> { let v = tuple(a.get(key)); if v.len() == nd { v } else { vec![d; nd] } };
            let (s, p, d) = (pick("stride", 1), pick("pad", 0), pick("dilate", 1));
            let group = tuple(a.get("num_group")).first().copied().unwrap_or(1);
            if a.get("layout").is_some_and(|l| !l.starts_with("NC") && l != "None") {
                return Err("a channels-last layout".into());
            }
            let mut pads = p.clone();
            pads.extend(&p);
            let mut attrs = obj! { "kernel_shape" => k, "strides" => s, "pads" => pads, "dilations" => d, "group" => group };
            let mut list = vec![x, input(1)?];
            if !flag(a.get("no_bias"), op == "Deconvolution") {
                list.push(input(2)?);
            }
            if op == "Deconvolution" {
                let adj = tuple(a.get("adj"));
                if adj.iter().any(|&v| v != 0) {
                    attrs.insert("output_padding", adj);
                }
                if !tuple(a.get("target_shape")).is_empty() {
                    return Err("a target shape".into());
                }
            }
            let refs: Vec<&str> = list.iter().map(String::as_str).collect();
            g.node(if op == "Convolution" { "Conv" } else { "ConvTranspose" }, &refs, &[out], attrs);
        }
        "FullyConnected" => {
            let mut list = vec![];
            if flag(a.get("flatten"), true) {
                let f = g.temp(out);
                g.node("Flatten", &[&x], &[&f], obj! { "axis" => 1 });
                list.push(f);
            } else {
                return Err("fully connected without flatten".into());
            }
            list.push(input(1)?);
            if !flag(a.get("no_bias"), false) {
                list.push(input(2)?);
            }
            let refs: Vec<&str> = list.iter().map(String::as_str).collect();
            g.node("Gemm", &refs, &[out], obj! { "transB" => 1 });
        }
        "Pooling" => {
            let pt = a.get("pool_type").map_or("max", String::as_str);
            if flag(a.get("global_pool"), false) {
                match pt {
                    "max" => g.un("GlobalMaxPool", &x, out),
                    "avg" => g.un("GlobalAveragePool", &x, out),
                    other => return Err(format!("global {other} pooling")),
                }
                return Ok(());
            }
            let k = tuple(a.get("kernel"));
            let nd = k.len();
            let pick = |key: &str, d: i64| -> Vec<i64> { let v = tuple(a.get(key)); if v.len() == nd { v } else { vec![d; nd] } };
            let (s, p) = (pick("stride", 1), pick("pad", 0));
            let mut pads = p.clone();
            pads.extend(&p);
            let full = a.get("pooling_convention").is_some_and(|c| c == "full");
            let mut attrs = obj! { "kernel_shape" => k, "strides" => s, "pads" => pads, "ceil_mode" => i64::from(full) };
            match pt {
                "max" => g.node("MaxPool", &[&x], &[out], attrs),
                "avg" => {
                    attrs.insert("count_include_pad", i64::from(flag(a.get("count_include_pad"), true)));
                    g.node("AveragePool", &[&x], &[out], attrs);
                }
                other => return Err(format!("{other} pooling")),
            }
        }
        "Activation" => {
            let t = a.get("act_type").map_or("relu", String::as_str);
            match t {
                "relu" => g.un("Relu", &x, out),
                "sigmoid" => g.un("Sigmoid", &x, out),
                "tanh" => g.un("Tanh", &x, out),
                "softrelu" => g.un("Softplus", &x, out),
                "softsign" => g.un("Softsign", &x, out),
                other => return Err(format!("activation {other}")),
            }
        }
        "relu" => g.un("Relu", &x, out),
        "sigmoid" => g.un("Sigmoid", &x, out),
        "tanh" => g.un("Tanh", &x, out),
        "exp" => g.un("Exp", &x, out),
        "sqrt" => g.un("Sqrt", &x, out),
        "LeakyReLU" => match a.get("act_type").map_or("leaky", String::as_str) {
            "leaky" => g.node("LeakyRelu", &[&x], &[out], obj! { "alpha" => num(a.get("slope"), 0.25) }),
            "elu" => g.node("Elu", &[&x], &[out], obj! { "alpha" => num(a.get("slope"), 0.25) }),
            "selu" => g.un("Selu", &x, out),
            "gelu" => g.un("Gelu", &x, out),
            "prelu" => {
                let gname = input(1)?;
                let c = weights.get(&gname).map_or(1, |w| numel(&w.0) as i64);
                let r = g.temp(&gname);
                g.reshape(&gname, &[c, 1, 1], &r);
                g.bin("PRelu", &x, &r, out);
            }
            other => return Err(format!("LeakyReLU {other}")),
        },
        "BatchNorm" => {
            let eps = num(a.get("eps"), 1e-3);
            let (gamma, beta, mean, var) = (input(1)?, input(2)?, input(3)?, input(4)?);
            if flag(a.get("fix_gamma"), true) {
                // MXNet ignores gamma (uses 1) when fix_gamma is set.
                let c = weights.get(&gamma).map_or(1, |w| numel(&w.0) as usize);
                let one = g.constant(&format!("{out}_one"), vec![c as i64], vec![1.0; c]);
                g.node("BatchNormalization", &[&x, &one, &beta, &mean, &var], &[out], obj! { "epsilon" => eps });
            } else {
                g.node("BatchNormalization", &[&x, &gamma, &beta, &mean, &var], &[out], obj! { "epsilon" => eps });
            }
            if a.get("axis").is_some_and(|v| v.trim() != "1") {
                return Err("batch norm on an axis other than 1".into());
            }
        }
        "Flatten" | "flatten" => g.node("Flatten", &[&x], &[out], obj! { "axis" => 1 }),
        "SoftmaxOutput" | "softmax" | "SoftmaxActivation" => {
            let axis = if op == "softmax" { tuple(a.get("axis")).first().copied().unwrap_or(-1) } else { 1 };
            g.node("Softmax", &[&x], &[out], obj! { "axis" => axis });
        }
        "log_softmax" => g.node("LogSoftmax", &[&x], &[out], obj! { "axis" => tuple(a.get("axis")).first().copied().unwrap_or(-1) }),
        "Concat" | "concat" => {
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[out], obj! { "axis" => tuple(a.get("dim")).first().copied().unwrap_or(1) });
        }
        "elemwise_add" | "_Plus" | "_plus" | "broadcast_add" | "_add" => g.bin("Add", &x, &input(1)?, out),
        "elemwise_sub" | "_Minus" | "_minus" | "broadcast_sub" | "_sub" => g.bin("Sub", &x, &input(1)?, out),
        "elemwise_mul" | "_Mul" | "_mul" | "broadcast_mul" => g.bin("Mul", &x, &input(1)?, out),
        "elemwise_div" | "_Div" | "_div" | "broadcast_div" => g.bin("Div", &x, &input(1)?, out),
        "add_n" | "ElementWiseSum" => {
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("Sum", &refs, &[out], Json::object());
        }
        "_plus_scalar" | "_PlusScalar" => { let s = scalar(g); g.bin("Add", &x, &s, out) }
        "_minus_scalar" | "_MinusScalar" => { let s = scalar(g); g.bin("Sub", &x, &s, out) }
        "_rminus_scalar" | "_RMinusScalar" => { let s = scalar(g); g.bin("Sub", &s, &x, out) }
        "_mul_scalar" | "_MulScalar" => { let s = scalar(g); g.bin("Mul", &x, &s, out) }
        "_div_scalar" | "_DivScalar" => { let s = scalar(g); g.bin("Div", &x, &s, out) }
        "Dropout" | "_copy" | "identity" | "BlockGrad" | "stop_gradient" => g.un("Identity", &x, out),
        "clip" => g.clip(&x, out, num(a.get("a_min"), f32::MIN), num(a.get("a_max"), f32::MAX)),
        "Reshape" | "reshape" => {
            let shape = tuple(a.get("shape"));
            if shape.is_empty() || shape.iter().any(|&d| d < -1) || flag(a.get("reverse"), false) {
                return Err("reshape codes other than 0 / -1".into());
            }
            g.reshape(&x, &shape, out);
        }
        "transpose" => {
            let axes = tuple(a.get("axes"));
            if axes.is_empty() {
                return Err("transpose without axes".into());
            }
            g.transpose(&x, &axes, out);
        }
        "mean" => {
            let axes = tuple(a.get("axis"));
            let keep = i64::from(flag(a.get("keepdims"), false));
            let mut at = obj! { "keepdims" => keep };
            if !axes.is_empty() {
                at.insert("axes", axes);
            }
            g.node("ReduceMean", &[&x], &[out], at);
        }
        "UpSampling" => {
            if a.get("sample_type").is_some_and(|t| t != "nearest") {
                return Err("bilinear upsampling".into());
            }
            let s = num(a.get("scale"), 2.0);
            let sc = g.constant(out, vec![4], vec![1.0, 1.0, s, s]);
            g.node("Resize", &[&x, "", &sc], &[out], obj! { "mode" => "nearest", "coordinate_transformation_mode" => "asymmetric", "nearest_mode" => "floor" });
        }
        "slice_axis" => {
            let ax = tuple(a.get("axis")).first().copied().unwrap_or(0);
            let b = tuple(a.get("begin")).first().copied().unwrap_or(0);
            let e = tuple(a.get("end")).first().copied().unwrap_or(i64::MAX / 2);
            let (bs, es, axs) = (g.ints(&[b]), g.ints(&[e]), g.ints(&[ax]));
            g.node("Slice", &[&x, &bs, &es, &axs], &[out], Json::object());
        }
        "expand_dims" => {
            let ax = g.ints(&[tuple(a.get("axis")).first().copied().unwrap_or(0)]);
            g.node("Unsqueeze", &[&x, &ax], &[out], Json::object());
        }
        "LRN" => g.node("LRN", &[&x], &[out], obj! { "size" => num(a.get("nsize"), 5.0) as i64, "alpha" => num(a.get("alpha"), 1e-4), "beta" => num(a.get("beta"), 0.75), "bias" => num(a.get("knorm"), 2.0) }),
        other => return Err(format!("{other} is not run")),
    }
    Ok(())
}
