//! PaddlePaddle inference models: `.pdmodel` (or `__model__`, a `ProgramDesc` protobuf: blocks
//! with vars and ops, field numbers from paddle/fluid/framework/framework.proto) with weights in a
//! combined `.pdiparams` file (persistable vars in sorted name order) or one file per var; and
//! dygraph `.pdparams` state dicts (a pickle of NumPy arrays, read with the safe pickle reader).
//!
//! A serialised tensor: u32 version, u64 LoD level count and each level (u64 byte size + data),
//! u32 tensor version, i32 desc size, a `VarType.TensorDesc` (data_type, dims), raw data.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::memory::{decode_exact, read_file, MemorySource};
use super::netbuild::{census, numel, Net, MAX_NUMEL};
use crate::codec::proto::Msg;
use crate::{bail, obj, Json, Result, Storage};

/// The start of a ProgramDesc: blocks (field 1) whose first fields are idx (1) and parent_idx (2).
pub fn sniff_program(head: &[u8]) -> bool {
    if head.first() != Some(&0x0a) {
        return false;
    }
    let mut pos = 1;
    if crate::codec::proto::varint(head, &mut pos).is_err() {
        return false;
    }
    head.get(pos) == Some(&0x08) && head.get(pos + 2) == Some(&0x10)
}

fn dtype(code: i64) -> Option<(&'static str, Storage, usize)> {
    Some(match code {
        0 => ("bool", Storage::Bool, 1),
        1 => ("int16", Storage::I16, 2),
        2 => ("int32", Storage::I32, 4),
        3 => ("int64", Storage::I64, 8),
        4 => ("float16", Storage::F16, 2),
        5 => ("float32", Storage::F32, 4),
        6 => ("float64", Storage::F64, 8),
        20 => ("uint8", Storage::U8, 1),
        21 => ("int8", Storage::I8, 1),
        22 => ("bfloat16", Storage::BF16, 2),
        _ => return None,
    })
}

pub(crate) struct TensorStream<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> TensorStream<'a> {
    pub(crate) fn new(b: &'a [u8]) -> Self {
        TensorStream { b, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| crate::Error::new("the parameter file ends early"))?;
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
    /// One serialised dense tensor: (dims, dtype, values, bytes).
    pub(crate) fn tensor(&mut self) -> Result<(Vec<i64>, &'static str, Vec<f32>, u64)> {
        let _version = self.u32()?;
        let levels = self.u64()?;
        if levels > 64 {
            bail!("bad LoD level count");
        }
        for _ in 0..levels {
            let n = self.u64()?;
            self.take(usize::try_from(n).map_err(|_| crate::Error::new("bad LoD size"))?)?;
        }
        let _tv = self.u32()?;
        let size = self.u32()? as usize;
        if size > 1 << 16 {
            bail!("bad tensor description size");
        }
        let desc = Msg::parse(self.take(size)?)?;
        let dims = desc.ints(2);
        let Some((name, storage, bytes)) = dtype(desc.int(1)) else { bail!("tensor data type {}", desc.int(1)) };
        if dims.iter().any(|&d| d < 0) || numel(&dims) > MAX_NUMEL {
            bail!("bad tensor dims {dims:?}");
        }
        let n = numel(&dims);
        let raw = self.take(n as usize * bytes)?;
        Ok((dims, name, decode_exact(storage, raw, n), n * bytes as u64))
    }
}

struct Var {
    name: String,
    dims: Vec<i64>,
    persistable: bool,
    kind: i64,
}

struct Op<'a> {
    kind: String,
    inputs: Vec<(String, Vec<String>)>,
    outputs: Vec<(String, Vec<String>)>,
    attrs: Vec<Msg<'a>>,
}

impl Op<'_> {
    fn input(&self, k: &str) -> Option<String> {
        self.inputs.iter().find(|(p, _)| p == k).and_then(|(_, a)| a.first().cloned())
    }
    fn output(&self, k: &str) -> Option<String> {
        self.outputs.iter().find(|(p, _)| p == k).and_then(|(_, a)| a.first().cloned())
    }
    fn outputs_of(&self, k: &str) -> Vec<String> {
        self.outputs.iter().find(|(p, _)| p == k).map(|(_, a)| a.clone()).unwrap_or_default()
    }
    fn attr(&self, k: &str) -> Option<&Msg<'_>> {
        self.attrs.iter().find(|a| a.string(1) == k)
    }
    fn int(&self, k: &str, d: i64) -> i64 {
        match self.attr(k) {
            Some(a) if a.has(13) => a.int(13),
            Some(a) if a.has(3) => a.int(3) as i32 as i64,
            Some(a) if a.has(10) => i64::from(a.bool(10)),
            _ => d,
        }
    }
    fn float(&self, k: &str, d: f32) -> f32 {
        match self.attr(k) {
            Some(a) if a.has(4) => a.f32(4).unwrap_or(d),
            Some(a) if a.has(19) => a.f64(19).map_or(d, |v| v as f32),
            Some(a) if a.has(3) => a.int(3) as i32 as f32,
            _ => d,
        }
    }
    fn flag(&self, k: &str, d: bool) -> bool {
        self.attr(k).map_or(d, |a| if a.has(10) { a.bool(10) } else { a.int(3) != 0 })
    }
    fn ints(&self, k: &str) -> Vec<i64> {
        match self.attr(k) {
            Some(a) if a.has(15) => a.ints(15),
            Some(a) => a.ints(6).into_iter().map(|v| v as i32 as i64).collect(),
            None => Vec::new(),
        }
    }
    fn floats(&self, k: &str) -> Vec<f32> {
        self.attr(k).map(|a| a.f32s(7)).unwrap_or_default()
    }
    fn string(&self, k: &str) -> String {
        self.attr(k).map(|a| a.string(5)).unwrap_or_default()
    }
}

fn companions(path: &Path) -> (PathBuf, Option<PathBuf>) {
    let lower = path.to_string_lossy().to_lowercase();
    if lower.ends_with(".pdiparams") {
        return (path.with_extension("pdmodel"), Some(path.to_path_buf()));
    }
    let p = path.with_extension("pdiparams");
    let dir_params = path.parent().map(|d| d.join("__params__")).filter(|p| p.is_file());
    (path.to_path_buf(), if p.is_file() && p != path { Some(p) } else { dir_params })
}

/// A `.pdparams` dygraph state dict: tensors only.
pub fn open_state_dict(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    let v = super::pickle::load(&bytes)?;
    let mut source = MemorySource::new(path, "paddle");
    let items = match &v {
        super::pickle::Value::Dict(d) => d.borrow().clone(),
        _ => bail!("{} is not a Paddle state dict", crate::source::display_name(path)),
    };
    let mut skipped = 0;
    for (k, val) in items.iter().take(1 << 20) {
        let Some(name) = k.as_str() else { continue };
        match crate::codec::npickle::array(val) {
            Some(a) if !a.values.is_empty() || a.is_empty() => {
                let shape: Vec<u64> = a.shape.iter().map(|&d| d as u64).collect();
                let dt = match a.descr.trim_start_matches(['<', '>', '|', '=']) { "f4" => "float32", "f8" => "float64", "f2" => "float16", "i8" => "int64", "i4" => "int32", "u1" => "uint8", "i1" => "int8", "b1" => "bool", _ => "float32" };
                let values: Vec<f32> = a.values.iter().map(|&x| x as f32).collect();
                source.push(name, shape, dt, (a.len() * a.itemsize.max(1)) as u64, values);
            }
            _ => skipped += 1,
        }
    }
    source.metadata = obj! { "kind" => "dygraph state dict (.pdparams)", "tensors" => source.tensors.len() };
    if skipped > 0 {
        source.metadata.insert("non_tensor_entries", skipped);
    }
    Ok(source)
}

pub fn open(path: &Path) -> Result<MemorySource> {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdparams")) {
        return open_state_dict(path);
    }
    // Paddle 3.x: a PIR JSON program (or its .pdiparams with the JSON beside it, no .pdmodel).
    let is_json = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let params_of_json = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdiparams")) && !path.with_extension("pdmodel").is_file() && path.with_extension("json").is_file();
    if is_json || params_of_json {
        return super::paddle_pir::open(path);
    }
    let name = crate::source::display_name(path);
    let (model_path, params_path) = companions(path);
    let bytes = read_file(&model_path)?;
    let program = Msg::parse(&bytes).map_err(|e| crate::Error::new(format!("{name} is not a Paddle ProgramDesc: {e}")))?;
    let blocks = program.msgs(1);
    let Some(block) = blocks.first() else { bail!("{name} has no program blocks") };
    let vars: Vec<Var> = block.msgs(3).iter().map(|v| {
        let t = v.msg(2).unwrap_or_default();
        let desc = t.msg(3).and_then(|d| d.msg(1)).unwrap_or_default();
        Var { name: v.string(1), dims: desc.ints(2), persistable: v.bool(3), kind: t.int(1) }
    }).collect();
    let ops: Vec<Op> = block.msgs(4).iter().map(|o| {
        let side = |n: u32| o.msgs(n).iter().map(|v| (v.string(1), v.strings(2))).collect();
        Op { kind: o.string(3), inputs: side(1), outputs: side(2), attrs: o.msgs(4) }
    }).collect();
    let mut source = MemorySource::new(path, "paddle");
    // Weights: persistable dense tensors (not feed/fetch), sorted by name.
    let mut persist: Vec<&Var> = vars.iter().filter(|v| v.persistable && v.kind == 7 && v.name != "feed" && v.name != "fetch").collect();
    persist.sort_by(|a, b| a.name.cmp(&b.name));
    let mut loaded = 0;
    let mut weight_note = None;
    let dir = model_path.parent().map(Path::to_path_buf).unwrap_or_default();
    match &params_path {
        Some(p) => {
            let pb = read_file(p)?;
            let mut s = TensorStream { b: &pb, pos: 0 };
            for v in &persist {
                match s.tensor() {
                    Ok((dims, dt, values, nb)) => {
                        source.push(v.name.clone(), dims.iter().map(|&d| d as u64).collect(), dt, nb, values);
                        loaded += 1;
                    }
                    Err(e) => {
                        weight_note = Some(format!("{}: {e}", v.name));
                        break;
                    }
                }
            }
        }
        None => {
            // One file per parameter, named after it (strictly confined to `dir`).
            for v in &persist {
                let Ok(f) = crate::map::safe_rel_path(&dir, &v.name) else {
                    continue;
                };
                if !f.is_file() {
                    continue;
                }
                let pb = read_file(&f)?;
                if let Ok((dims, dt, values, nb)) = (TensorStream { b: &pb, pos: 0 }).tensor() {
                    source.push(v.name.clone(), dims.iter().map(|&d| d as u64).collect(), dt, nb, values);
                    loaded += 1;
                }
            }
            if loaded < persist.len() {
                weight_note = Some(format!("{} of {} parameters found (no .pdiparams beside the model)", loaded, persist.len()));
            }
        }
    }
    let kinds: Vec<String> = ops.iter().map(|o| o.kind.clone()).collect();
    source.extras = obj! { "operators" => census(&kinds) };
    source.metadata = obj! {
        "opsets" => obj! { "ai.onnx" => 17 },
        "blocks" => blocks.len(),
        "ops" => ops.len(),
        "vars" => vars.len(),
        "parameters" => persist.len(),
        "params_file" => params_path.as_deref().map(crate::source::display_name).unwrap_or_default(),
    };
    if let Some(v) = program.msg(4) {
        source.metadata.insert("version", v.int(1));
    }
    if let Some(n) = &weight_note {
        source.metadata.insert("note", n.clone());
    }
    if blocks.len() > 1 {
        source.metadata.insert("sub_blocks", "control-flow sub-blocks are listed, not run");
    }
    let shapes: HashMap<&str, &Var> = vars.iter().map(|v| (v.name.as_str(), v)).collect();
    if loaded == persist.len() {
        match lower(&ops, &shapes) {
            Ok(g) => source.graph = Some(g),
            Err(e) => source.metadata.insert("graph_note", e),
        }
    }
    Ok(source)
}

fn rank(shapes: &HashMap<&str, &Var>, v: &str) -> usize {
    shapes.get(v).map_or(4, |x| x.dims.len())
}

fn lower(ops: &[Op], shapes: &HashMap<&str, &Var>) -> std::result::Result<Json, String> {
    let mut g = Net::default();
    let mut feeds: Vec<(i64, String)> = Vec::new();
    let mut fetches: Vec<(i64, String)> = Vec::new();
    for op in ops {
        match op.kind.as_str() {
            "feed" => {
                let out = op.output("Out").ok_or("feed without output")?;
                feeds.push((op.int("col", 0), out));
            }
            "fetch" | "fetch_v2" => {
                let x = op.input("X").ok_or("fetch without input")?;
                fetches.push((op.int("col", 0), x));
            }
            _ => lower_op(&mut g, op, shapes).map_err(|e| format!("op {} ({}): {e}", op.output("Out").or_else(|| op.output("Y")).or_else(|| op.output("Output")).unwrap_or_default(), op.kind))?,
        }
    }
    feeds.sort();
    fetches.sort();
    for (_, f) in &feeds {
        let mut dims = shapes.get(f.as_str()).map(|v| v.dims.clone()).unwrap_or_default();
        for d in &mut dims {
            if *d < 0 {
                *d = 1;
            }
        }
        g.input(f, dims);
    }
    for (_, f) in &fetches {
        g.output(f);
    }
    if g.inputs.is_empty() || g.outputs.is_empty() {
        return Err("the program has no feed or fetch ops".into());
    }
    // Inputs first in the node list is not required; the engine orders by dependency.
    Ok(g.graph())
}

/// ONNX pads [top, left, bottom, right] from Paddle's 2 or 4 paddings ([top, bottom, left, right]).
fn pads(p: &[i64]) -> Vec<i64> {
    match p.len() {
        2 => vec![p[0], p[1], p[0], p[1]],
        4 => vec![p[0], p[2], p[1], p[3]],
        _ => vec![0; 4],
    }
}

fn padding_attrs(op: &Op, attrs: &mut Json) {
    match op.string("padding_algorithm").as_str() {
        "SAME" => attrs.insert("auto_pad", "SAME_UPPER"),
        "VALID" => attrs.insert("pads", vec![0i64; 4]),
        _ => attrs.insert("pads", pads(&op.ints("paddings"))),
    }
}

fn lower_op(g: &mut Net, op: &Op, shapes: &HashMap<&str, &Var>) -> std::result::Result<(), String> {
    let get = |k: &str| op.input(k).ok_or_else(|| format!("input {k} is missing"));
    let put = |k: &str| op.output(k).ok_or_else(|| format!("output {k} is missing"));
    if op.string("data_format") == "NHWC" || op.string("data_layout") == "NHWC" {
        return Err("NHWC layout".into());
    }
    match op.kind.as_str() {
        "conv2d" | "depthwise_conv2d" | "conv2d_transpose" | "depthwise_conv2d_transpose" => {
            let (x, w, out) = (get("Input")?, get("Filter")?, put("Output")?);
            let wd = shapes.get(w.as_str()).map(|v| v.dims.clone()).unwrap_or_default();
            if wd.len() != 4 {
                return Err("filter is not 4-D".into());
            }
            let mut attrs = obj! { "kernel_shape" => wd[2..].to_vec(), "strides" => op.ints("strides"), "dilations" => op.ints("dilations"), "group" => op.int("groups", 1).max(1) };
            padding_attrs(op, &mut attrs);
            let transposed = op.kind.ends_with("transpose");
            if transposed {
                let opad = op.ints("output_padding");
                if !opad.is_empty() {
                    attrs.insert("output_padding", opad);
                }
            }
            let mut ins = vec![x, w];
            if let Some(b) = op.input("Bias") {
                ins.push(b);
            }
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node(if transposed { "ConvTranspose" } else { "Conv" }, &refs, &[&out], attrs);
        }
        "pool2d" => {
            let (x, out) = (get("X")?, put("Out")?);
            let max = op.string("pooling_type") != "avg";
            let k = op.ints("ksize");
            let global = op.flag("global_pooling", false) || op.flag("adaptive", false) && k.iter().all(|&v| v == 1);
            if global {
                g.un(if max { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, &out);
            } else {
                if op.flag("adaptive", false) {
                    return Err("adaptive pooling to a size other than 1".into());
                }
                let mut attrs = obj! { "kernel_shape" => k, "strides" => op.ints("strides"), "ceil_mode" => i64::from(op.flag("ceil_mode", false)) };
                padding_attrs(op, &mut attrs);
                if !max {
                    attrs.insert("count_include_pad", i64::from(!op.flag("exclusive", true)));
                }
                g.node(if max { "MaxPool" } else { "AveragePool" }, &[&x], &[&out], attrs);
            }
        }
        "batch_norm" => {
            let (x, out) = (get("X")?, put("Y")?);
            let (s, b, m, v) = (get("Scale")?, get("Bias")?, get("Mean")?, get("Variance")?);
            g.node("BatchNormalization", &[&x, &s, &b, &m, &v], &[&out], obj! { "epsilon" => op.float("epsilon", 1e-5) });
        }
        "relu" => g.un("Relu", &get("X")?, &put("Out")?),
        "sigmoid" => g.un("Sigmoid", &get("X")?, &put("Out")?),
        "tanh" => g.un("Tanh", &get("X")?, &put("Out")?),
        "exp" => g.un("Exp", &get("X")?, &put("Out")?),
        "sqrt" => g.un("Sqrt", &get("X")?, &put("Out")?),
        "abs" => g.un("Abs", &get("X")?, &put("Out")?),
        "silu" => g.un("Swish", &get("X")?, &put("Out")?),
        "relu6" => g.clip(&get("X")?, &put("Out")?, 0.0, op.float("threshold", 6.0)),
        "leaky_relu" => g.node("LeakyRelu", &[&get("X")?], &[&put("Out")?], obj! { "alpha" => op.float("alpha", 0.02) }),
        "hard_sigmoid" => g.node("HardSigmoid", &[&get("X")?], &[&put("Out")?], obj! { "alpha" => op.float("slope", 0.1666667), "beta" => op.float("offset", 0.5) }),
        "hard_swish" => {
            let (x, out) = (get("X")?, put("Out")?);
            let (th, sc, off) = (op.float("threshold", 6.0), op.float("scale", 6.0), op.float("offset", 3.0));
            if (th, sc, off) == (6.0, 6.0, 3.0) {
                g.un("HardSwish", &x, &out);
            } else {
                let (o, t1, t2) = (g.scalar(off), g.temp(&out), g.temp(&out));
                g.bin("Add", &x, &o, &t1);
                g.clip(&t1, &t2, 0.0, th);
                let (t3, s) = (g.temp(&out), g.scalar(sc));
                g.bin("Mul", &x, &t2, &t3);
                g.bin("Div", &t3, &s, &out);
            }
        }
        "swish" => {
            let (x, out) = (get("X")?, put("Out")?);
            let beta = op.float("beta", 1.0);
            if beta == 1.0 {
                g.un("Swish", &x, &out);
            } else {
                let (b, t, s) = (g.scalar(beta), g.temp(&out), g.temp(&out));
                g.bin("Mul", &x, &b, &t);
                g.un("Sigmoid", &t, &s);
                g.bin("Mul", &x, &s, &out);
            }
        }
        "gelu" => g.node("Gelu", &[&get("X")?], &[&put("Out")?], if op.flag("approximate", false) { obj! { "approximate" => "tanh" } } else { Json::object() }),
        "softmax" => g.node("Softmax", &[&get("X")?], &[&put("Out")?], obj! { "axis" => op.int("axis", -1) }),
        "elementwise_add" | "elementwise_sub" | "elementwise_mul" | "elementwise_div" | "elementwise_max" | "elementwise_min" | "elementwise_pow" => {
            let (x, y, out) = (get("X")?, get("Y")?, put("Out")?);
            let onnx = match op.kind.as_str() {
                "elementwise_add" => "Add",
                "elementwise_sub" => "Sub",
                "elementwise_mul" => "Mul",
                "elementwise_div" => "Div",
                "elementwise_max" => "Max",
                "elementwise_min" => "Min",
                _ => "Pow",
            };
            let (rx, ry) = (rank(shapes, &x), rank(shapes, &y));
            let axis = op.int("axis", -1);
            // Paddle aligns Y's dims with X's starting at `axis`: pad Y with trailing ones.
            let y2 = if axis >= 0 && ry < rx && (axis as usize) + ry < rx {
                let yd = shapes.get(y.as_str()).map(|v| v.dims.clone()).unwrap_or_default();
                let mut s = yd.clone();
                s.extend(std::iter::repeat_n(1, rx - axis as usize - ry));
                let t = g.temp(&y);
                g.reshape(&y, &s, &t);
                t
            } else {
                y
            };
            g.bin(onnx, &x, &y2, &out);
        }
        "matmul_v2" | "matmul" => {
            let (x, y, out) = (get("X")?, get("Y")?, put("Out")?);
            let (tx, ty) = if op.kind == "matmul" { (op.flag("transpose_X", false), op.flag("transpose_Y", false)) } else { (op.flag("trans_x", false), op.flag("trans_y", false)) };
            let swap = |v: String, t: bool, g: &mut Net| -> String {
                if !t {
                    return v;
                }
                let r = rank(shapes, &v);
                let mut perm: Vec<i64> = (0..r as i64).collect();
                if r >= 2 {
                    perm.swap(r - 1, r - 2);
                }
                let n = g.temp(&v);
                g.transpose(&v, &perm, &n);
                n
            };
            let (a, b) = (swap(x, tx, g), swap(y, ty, g));
            let alpha = op.float("alpha", 1.0);
            if alpha != 1.0 {
                let (t, s) = (g.temp(&out), g.scalar(alpha));
                g.bin("MatMul", &a, &b, &t);
                g.bin("Mul", &t, &s, &out);
            } else {
                g.bin("MatMul", &a, &b, &out);
            }
        }
        "mul" => {
            let (x, y, out) = (get("X")?, get("Y")?, put("Out")?);
            let (xn, yn) = (op.int("x_num_col_dims", 1), op.int("y_num_col_dims", 1));
            if yn != 1 || rank(shapes, &y) != 2 {
                return Err("mul with a non-matrix weight".into());
            }
            let f = g.temp(&out);
            g.node("Flatten", &[&x], &[&f], obj! { "axis" => xn });
            if xn == 1 {
                g.bin("MatMul", &f, &y, &out);
            } else {
                let t = g.temp(&out);
                g.bin("MatMul", &f, &y, &t);
                let od: Vec<i64> = shapes.get(out.as_str()).map(|v| v.dims.iter().map(|&d| if d < 0 { 1 } else { d }).collect()).unwrap_or_default();
                g.reshape(&t, &od, &out);
            }
        }
        "fc" => {
            let (x, w, out) = (get("Input")?, get("W")?, put("Out")?);
            let f = g.temp(&out);
            g.node("Flatten", &[&x], &[&f], obj! { "axis" => op.int("in_num_col_dims", 1) });
            let mm = g.temp(&out);
            g.bin("MatMul", &f, &w, &mm);
            let biased = match op.input("Bias") {
                Some(b) => {
                    let t = g.temp(&out);
                    g.bin("Add", &mm, &b, &t);
                    t
                }
                None => mm,
            };
            match op.string("activation_type").as_str() {
                "" => g.un("Identity", &biased, &out),
                "relu" => g.un("Relu", &biased, &out),
                other => return Err(format!("fc activation {other}")),
            }
        }
        "scale" => {
            let (x, out) = (get("X")?, put("Out")?);
            if op.input("ScaleTensor").is_some() {
                return Err("scale from a tensor".into());
            }
            let (s, b) = (op.float("scale", 1.0), op.float("bias", 0.0));
            let after = op.flag("bias_after_scale", true);
            let (sc, bc, t) = (g.scalar(s), g.scalar(b), g.temp(&out));
            if after {
                g.bin("Mul", &x, &sc, &t);
                g.bin("Add", &t, &bc, &out);
            } else {
                g.bin("Add", &x, &bc, &t);
                g.bin("Mul", &t, &sc, &out);
            }
        }
        "dropout" => {
            let (x, out) = (get("X")?, put("Out")?);
            if op.string("dropout_implementation") == "upscale_in_train" {
                g.un("Identity", &x, &out);
            } else {
                let k = g.scalar(1.0 - op.float("dropout_prob", 0.5));
                g.bin("Mul", &x, &k, &out);
            }
        }
        "assign" | "share_data" | "identity" => g.un("Identity", &get("X")?, &put("Out")?),
        "reshape2" | "reshape" => {
            let (x, out) = (get("X")?, put("Out")?);
            if op.input("Shape").is_some() || op.inputs.iter().any(|(p, a)| p == "ShapeTensor" && !a.is_empty()) {
                return Err("shape from a tensor".into());
            }
            g.reshape(&x, &op.ints("shape"), &out);
        }
        "transpose2" | "transpose" => g.transpose(&get("X")?, &op.ints("axis"), &put("Out")?),
        "flatten_contiguous_range" | "flatten2" | "flatten" => {
            let (x, out) = (get("X")?, put("Out")?);
            let r = rank(shapes, &x) as i64;
            let (start, stop) = if op.kind == "flatten_contiguous_range" { (op.int("start_axis", 1), op.int("stop_axis", -1)) } else { (op.int("axis", 1), -1) };
            let stop = if stop < 0 { stop + r } else { stop };
            if op.kind != "flatten_contiguous_range" || start == 1 && stop == r - 1 {
                g.node("Flatten", &[&x], &[&out], obj! { "axis" => start });
            } else {
                let od: Vec<i64> = shapes.get(out.as_str()).map(|v| v.dims.iter().map(|&d| if d < 0 { 1 } else { d }).collect()).unwrap_or_default();
                g.reshape(&x, &od, &out);
            }
        }
        "concat" => {
            if op.input("AxisTensor").is_some() {
                return Err("axis from a tensor".into());
            }
            let ins: Vec<String> = op.inputs.iter().find(|(p, _)| p == "X").map(|(_, a)| a.clone()).unwrap_or_default();
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&put("Out")?], obj! { "axis" => op.int("axis", 0) });
        }
        "split" => {
            let x = get("X")?;
            let outs = op.outputs_of("Out");
            let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
            let axis = op.int("axis", 0);
            let sections = op.ints("sections");
            if sections.is_empty() {
                g.node("Split", &[&x], &refs, obj! { "axis" => axis, "num_outputs" => outs.len() as i64 });
            } else {
                if sections.iter().any(|&s| s < 0) {
                    return Err("inferred split section".into());
                }
                let s = g.ints(&sections);
                g.node("Split", &[&x, &s], &refs, obj! { "axis" => axis });
            }
        }
        "slice" => {
            let (x, out) = (get("Input")?, put("Out")?);
            let (axes, starts, ends) = (op.ints("axes"), op.ints("starts"), op.ints("ends"));
            let dec = op.ints("decrease_axis");
            let (s, e, a) = (g.ints(&starts), g.ints(&ends.iter().map(|&v| v.min(i64::MAX / 2)).collect::<Vec<_>>()), g.ints(&axes));
            if dec.is_empty() {
                g.node("Slice", &[&x, &s, &e, &a], &[&out], Json::object());
            } else {
                let t = g.temp(&out);
                g.node("Slice", &[&x, &s, &e, &a], &[&t], Json::object());
                let d = g.ints(&dec);
                g.node("Squeeze", &[&t, &d], &[&out], Json::object());
            }
        }
        "squeeze2" | "squeeze" => {
            let (x, out) = (get("X")?, put("Out")?);
            let axes = op.ints("axes");
            if axes.is_empty() {
                g.un("Squeeze", &x, &out);
            } else {
                let a = g.ints(&axes);
                g.node("Squeeze", &[&x, &a], &[&out], Json::object());
            }
        }
        "unsqueeze2" | "unsqueeze" => {
            let a = g.ints(&op.ints("axes"));
            g.node("Unsqueeze", &[&get("X")?, &a], &[&put("Out")?], Json::object());
        }
        "mean" => g.node("ReduceMean", &[&get("X")?], &[&put("Out")?], obj! { "keepdims" => 0 }),
        "reduce_mean" | "reduce_sum" | "reduce_max" => {
            let (x, out) = (get("X")?, put("Out")?);
            let onnx = match op.kind.as_str() { "reduce_mean" => "ReduceMean", "reduce_sum" => "ReduceSum", _ => "ReduceMax" };
            let keep = i64::from(op.flag("keep_dim", false));
            if op.flag("reduce_all", false) {
                g.node(onnx, &[&x], &[&out], obj! { "keepdims" => keep });
            } else {
                let dims = op.ints("dim");
                if onnx == "ReduceSum" {
                    let a = g.ints(&dims);
                    g.node(onnx, &[&x, &a], &[&out], obj! { "keepdims" => keep });
                } else {
                    g.node(onnx, &[&x], &[&out], obj! { "axes" => dims, "keepdims" => keep });
                }
            }
        }
        "nearest_interp_v2" | "bilinear_interp_v2" | "nearest_interp" | "bilinear_interp" => {
            let (x, out) = (get("X")?, put("Out")?);
            let nearest = op.kind.starts_with("nearest");
            let align = op.flag("align_corners", false);
            let mode = op.int("align_mode", 1);
            let ct = if nearest { "asymmetric" } else if align { "align_corners" } else if mode == 0 { "half_pixel" } else { "asymmetric" };
            let attrs = obj! { "mode" => if nearest { "nearest" } else { "linear" }, "coordinate_transformation_mode" => ct, "nearest_mode" => "floor" };
            let scale = op.floats("scale");
            let (oh, ow) = (op.int("out_h", -1), op.int("out_w", -1));
            if op.input("OutSize").is_some() || op.input("Scale").is_some() {
                return Err("size from a tensor".into());
            }
            if scale.len() >= 2 && scale[0] > 0.0 {
                let sc = g.constant(&out, vec![4], vec![1.0, 1.0, scale[0], scale[1]]);
                g.node("Resize", &[&x, "", &sc], &[&out], attrs);
            } else if oh > 0 && ow > 0 {
                let xd = shapes.get(x.as_str()).map(|v| v.dims.clone()).unwrap_or_default();
                if xd.len() != 4 || xd[1] < 0 {
                    return Err("resize of an input with unknown channels".into());
                }
                let sz = g.ints(&[1, xd[1], oh, ow]);
                g.node("Resize", &[&x, "", "", &sz], &[&out], attrs);
            } else {
                return Err("resize without a size".into());
            }
        }
        "pad3d" | "pad2d" => return Err("padding ops are not run".into()),
        other => return Err(format!("{other} is not run")),
    }
    Ok(())
}
