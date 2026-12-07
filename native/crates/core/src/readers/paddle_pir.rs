//! PaddlePaddle 3.x programs saved as PIR JSON (`paddle.jit.save` → `model.json` +
//! `model.pdiparams`). The program is `program.regions[0].blocks[0].ops`; every op names its
//! kind in `#` (`1.conv2d`: dialect 1 = pd_op, 0 = builtin; a trailing `_` marks an in-place
//! variant), reads values by id (`I: [{"%": id}]`), writes `O` (with each value's type and dims
//! in `TT`), and carries attributes `A: [{"N": name, "AT": {"#": type, "D": value}}]`. Parameter
//! ops (`#: "p"`) carry the parameter name as the last element of `A`.
//!
//! Weights: the `.pdiparams` beside it holds the parameters as serialised dense tensors in sorted
//! name order, as the legacy format does. The program is lowered to the ONNX-style graph the
//! engine runs, for the common inference ops (convolutions, batch norm, pooling, matmul,
//! elementwise arithmetic, activations, reshape/flatten/transpose/concat, softmax).

use std::collections::HashMap;
use std::path::Path;

use super::memory::{read_file, MemorySource};
use super::netbuild::{census, Net};
use crate::{bail, obj, Json, Result};

/// A PIR JSON program: `{"base_code": {"magic": "pir", ...}, "program": ...}`.
pub fn sniff(head: &[u8]) -> bool {
    let s = String::from_utf8_lossy(&head[..head.len().min(256)]);
    s.trim_start().starts_with('{') && s.contains("\"base_code\"") && s.contains("\"pir\"")
}

struct Value {
    dims: Vec<i64>,
}

struct Op {
    kind: String,
    inputs: Vec<i64>,
    outputs: Vec<i64>,
    attrs: HashMap<String, Json>,
    /// A parameter op's name.
    param: Option<String>,
}

/// An attribute value as plain JSON: arrays of typed scalars become arrays of numbers.
fn plain(at: &Json) -> Json {
    plain_at(at, 0)
}

fn plain_at(at: &Json, depth: usize) -> Json {
    if depth >= 32 {
        return Json::Null;
    }
    match at.get("D") {
        Some(Json::Array(a)) if a.iter().all(|v| v.get("#").is_some()) => Json::Array(a.iter().map(|v| plain_at(v, depth + 1)).collect()),
        Some(d) => d.clone(),
        None => Json::Null,
    }
}

impl Op {
    fn int(&self, k: &str, d: i64) -> i64 {
        self.attrs.get(k).and_then(|v| v.as_i64().or_else(|| v.as_bool().map(i64::from))).unwrap_or(d)
    }
    fn float(&self, k: &str, d: f32) -> f32 {
        self.attrs.get(k).and_then(Json::as_f64).map_or(d, |v| v as f32)
    }
    fn flag(&self, k: &str, d: bool) -> bool {
        self.attrs.get(k).and_then(Json::as_bool).unwrap_or(d)
    }
    fn ints(&self, k: &str) -> Vec<i64> {
        self.attrs.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).collect()).unwrap_or_default()
    }
    fn string(&self, k: &str) -> String {
        self.attrs.get(k).and_then(Json::as_str).unwrap_or("").to_string()
    }
}

fn parse_ops(block: &Json) -> (Vec<Op>, HashMap<i64, Value>) {
    let mut values = HashMap::new();
    let mut ops = Vec::new();
    for o in block.get("ops").and_then(Json::as_array).unwrap_or(&[]) {
        let kind = o.get("#").and_then(Json::as_str).unwrap_or("").to_string();
        let ids = |v: Option<&Json>| -> Vec<(i64, Vec<i64>)> {
            let list: Vec<&Json> = match v {
                Some(Json::Array(a)) => a.iter().collect(),
                Some(j @ Json::Object(_)) => vec![j],
                _ => Vec::new(),
            };
            list.iter()
                .map(|x| {
                    let id = x.get("%").and_then(Json::as_i64).unwrap_or(-1);
                    let dims = x.get("TT").and_then(|t| t.get("D")).and_then(Json::as_array).and_then(|d| d.get(1)).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).collect()).unwrap_or_default();
                    (id, dims)
                })
                .collect()
        };
        let outs = ids(o.get("O"));
        for (id, dims) in &outs {
            values.insert(*id, Value { dims: dims.clone() });
        }
        let mut attrs = HashMap::new();
        let mut param = None;
        if kind == "p" {
            param = o.get("A").and_then(Json::as_array).and_then(|a| a.last()).and_then(Json::as_str).map(str::to_string);
        } else {
            for a in o.get("A").and_then(Json::as_array).unwrap_or(&[]) {
                if let (Some(n), Some(at)) = (a.get("N").and_then(Json::as_str), a.get("AT")) {
                    attrs.insert(n.to_string(), plain(at));
                }
            }
        }
        ops.push(Op { kind, inputs: ids(o.get("I")).into_iter().map(|(i, _)| i).collect(), outputs: outs.into_iter().map(|(i, _)| i).collect(), attrs, param });
    }
    (ops, values)
}

/// The op's name without its dialect prefix and in-place suffix (`1.batch_norm_` → `batch_norm`).
fn base(kind: &str) -> &str {
    let k = kind.split_once('.').map_or(kind, |(_, k)| k);
    k.strip_suffix('_').unwrap_or(k)
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    let model_path = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdiparams")) { path.with_extension("json") } else { path.to_path_buf() };
    let text = String::from_utf8_lossy(&read_file(&model_path)?).into_owned();
    let j = Json::parse(&text).map_err(|e| crate::Error::new(format!("{name} is not a Paddle PIR program: {e}")))?;
    if j.get("base_code").and_then(|b| b.get("magic")).and_then(Json::as_str) != Some("pir") {
        bail!("{name} is not a Paddle PIR program (no base_code.magic \"pir\")");
    }
    let regions = j.get("program").and_then(|p| p.get("regions")).and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
    let blocks: Vec<Json> = regions.iter().flat_map(|r| r.get("blocks").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default()).collect();
    let Some(block) = blocks.first() else { bail!("{name} has no program blocks") };
    let (ops, values) = parse_ops(block);
    let mut source = MemorySource::new(path, "paddle");
    // Parameters in sorted name order, read from the .pdiparams beside the program.
    let mut params: Vec<(String, i64)> = ops.iter().filter_map(|o| Some((o.param.clone()?, *o.outputs.first()?))).collect();
    params.sort_by(|a, b| a.0.cmp(&b.0));
    params.dedup_by(|a, b| a.0 == b.0);
    let params_path = model_path.with_extension("pdiparams");
    let mut loaded = 0;
    let mut note = None;
    if params_path.is_file() {
        let pb = read_file(&params_path)?;
        let mut s = super::paddle::TensorStream::new(&pb);
        for (pname, _) in &params {
            match s.tensor() {
                Ok((dims, dt, vals, nb)) => {
                    source.push(pname.clone(), dims.iter().map(|&d| d as u64).collect(), dt, nb, vals);
                    loaded += 1;
                }
                Err(e) => {
                    note = Some(format!("{pname}: {e}"));
                    break;
                }
            }
        }
    } else {
        note = Some(format!("no {} beside the program", crate::source::display_name(&params_path)));
    }
    let kinds: Vec<String> = ops.iter().map(|o| base(&o.kind).to_string()).collect();
    source.extras = obj! { "operators" => census(&kinds) };
    source.metadata = obj! {
        "kind" => "PIR program (Paddle 3.x JSON)",
        "opsets" => obj! { "ai.onnx" => 17 },
        "pir_version" => j.get("base_code").and_then(|b| b.get("version")).cloned().unwrap_or(Json::Null),
        "ops" => ops.len(),
        "parameters" => params.len(),
        "params_file" => if params_path.is_file() { crate::source::display_name(&params_path) } else { String::new() },
    };
    if blocks.len() > 1 {
        source.metadata.insert("sub_blocks", "control-flow sub-blocks are listed, not run");
    }
    if let Some(n) = note {
        source.metadata.insert("note", n);
    }
    if loaded == params.len() {
        match lower(&ops, &values, &params) {
            Ok(g) => source.graph = Some(g),
            Err(e) => source.metadata.insert("graph_note", e),
        }
    }
    Ok(source)
}

/// Graph names: parameters keep theirs, other values are `v<id>`.
fn lower(ops: &[Op], values: &HashMap<i64, Value>, params: &[(String, i64)]) -> std::result::Result<Json, String> {
    let mut names: HashMap<i64, String> = params.iter().map(|(n, id)| (*id, n.clone())).collect();
    let name = |names: &HashMap<i64, String>, id: i64| names.get(&id).cloned().unwrap_or_else(|| format!("v{id}"));
    // Constant integer lists (full_int_array) and scalars (full), and value lists (builtin.combine).
    let mut int_consts: HashMap<i64, Vec<i64>> = HashMap::new();
    let mut scalars: HashMap<i64, f32> = HashMap::new();
    let mut lists: HashMap<i64, Vec<i64>> = HashMap::new();
    // Vector values from split ops: (input, axis, sections or an even count).
    let mut splits: HashMap<i64, (String, i64, Vec<i64>, i64)> = HashMap::new();
    let mut g = Net::default();
    let mut outputs = Vec::new();
    for op in ops {
        let kind = base(&op.kind);
        let ins: Vec<String> = op.inputs.iter().map(|&i| name(&names, i)).collect();
        let out_id = op.outputs.first().copied().unwrap_or(-1);
        let out = name(&names, out_id);
        let dims = |id: i64| values.get(&id).map(|v| v.dims.clone()).unwrap_or_default();
        let x = || ins.first().cloned().ok_or_else(|| format!("{kind} without inputs"));
        let x2 = || -> std::result::Result<(String, String), String> {
            let a = ins.first().cloned().ok_or_else(|| format!("{kind} missing first input"))?;
            let b = ins.get(1).cloned().ok_or_else(|| format!("{kind} missing second input"))?;
            Ok((a, b))
        };
        if op.kind == "0.split" {
            // builtin.split: the parts of a vector value.
            let src = op.inputs.first().and_then(|i| splits.get(i)).cloned().ok_or("split of a value that is not a split result")?;
            let outs: Vec<String> = op.outputs.iter().map(|&i| name(&names, i)).collect();
            let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
            if src.2.is_empty() {
                g.node("Split", &[&src.0], &refs, obj! { "axis" => src.1, "num_outputs" => src.3 });
            } else {
                let s = g.ints(&src.2);
                g.node("Split", &[&src.0, &s], &refs, obj! { "axis" => src.1 });
            }
            continue;
        }
        match kind {
            "p" => {}
            "split_with_num" => {
                let axis = op.inputs.get(1).and_then(|i| scalars.get(i)).map_or(0, |v| *v as i64);
                splits.insert(out_id, (x()?, axis, Vec::new(), op.int("num", 1)));
            }
            "split" => {
                let sections = op.inputs.get(1).and_then(|i| int_consts.get(i)).cloned().unwrap_or_default();
                let axis = op.inputs.get(2).and_then(|i| scalars.get(i)).map_or(0, |v| *v as i64);
                splits.insert(out_id, (x()?, axis, sections, 0));
            }
            "data" => {
                let mut d = op.ints("shape");
                if d.is_empty() {
                    d = dims(out_id);
                }
                d.iter_mut().for_each(|v| *v = (*v).max(1));
                let n = op.string("name");
                let n = if n.is_empty() { out.clone() } else { n };
                names.insert(out_id, n.clone());
                g.input(&n, d);
            }
            "fetch" => outputs.push(x()?),
            "full_int_array" => {
                let v = op.ints("value");
                int_consts.insert(out_id, v.clone());
                let c = g.ints(&v);
                names.insert(out_id, c);
            }
            "full" => {
                let v = op.float("value", 0.0);
                scalars.insert(out_id, v);
                let shape: Vec<i64> = op.ints("shape");
                let n = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| usize::try_from(d).ok().and_then(|u| acc.checked_mul(u)))
                    .ok_or_else(|| "full op has invalid or overflowing shape".to_string())?
                    .max(1);
                if n > 1 << 20 {
                    return Err(format!("full op constant size {n} exceeds limit"));
                }
                let c = g.constant("full", shape, vec![v; n]);
                names.insert(out_id, c);
            }
            "combine" => {
                lists.insert(out_id, op.inputs.clone());
            }
            "conv2d" | "depthwise_conv2d" => {
                let (in0, in1) = x2()?;
                let wd = dims(*op.inputs.get(1).ok_or_else(|| format!("{kind} missing filter input"))?);
                if wd.len() != 4 {
                    return Err(format!("{kind}: the filter is not 4-D"));
                }
                if op.string("data_format") == "NHWC" {
                    return Err(format!("{kind}: NHWC layout"));
                }
                let mut attrs = obj! { "kernel_shape" => wd[2..].to_vec(), "strides" => op.ints("strides"), "dilations" => op.ints("dilations"), "group" => op.int("groups", 1).max(1) };
                pad_attrs(op, &mut attrs);
                g.node("Conv", &[&in0, &in1], &[&out], attrs);
            }
            "batch_norm" => {
                // PIR order: x, mean, variance, scale, bias.
                if ins.len() < 5 {
                    return Err("batch_norm with fewer than 5 inputs".into());
                }
                g.node("BatchNormalization", &[&ins[0], &ins[3], &ins[4], &ins[1], &ins[2]], &[&out], obj! { "epsilon" => op.float("epsilon", 1e-5) });
            }
            "pool2d" => {
                let in0 = x()?;
                let k = op.inputs.get(1).and_then(|i| int_consts.get(i)).cloned().unwrap_or_default();
                let max = op.string("pooling_type") != "avg";
                if op.flag("global_pooling", false) || op.flag("adaptive", false) && k.iter().all(|&v| v == 1) {
                    g.un(if max { "GlobalMaxPool" } else { "GlobalAveragePool" }, &in0, &out);
                } else {
                    if op.flag("adaptive", false) {
                        return Err("adaptive pooling to a size other than 1".into());
                    }
                    let mut attrs = obj! { "kernel_shape" => k, "strides" => op.ints("strides"), "ceil_mode" => i64::from(op.flag("ceil_mode", false)) };
                    pad_attrs(op, &mut attrs);
                    if !max {
                        attrs.insert("count_include_pad", i64::from(!op.flag("exclusive", true)));
                    }
                    g.node(if max { "MaxPool" } else { "AveragePool" }, &[&in0], &[&out], attrs);
                }
            }
            "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum" | "elementwise_pow" => {
                let (in0, in1) = x2()?;
                let o = match kind {
                    "add" => "Add",
                    "subtract" => "Sub",
                    "multiply" => "Mul",
                    "divide" => "Div",
                    "maximum" => "Max",
                    "minimum" => "Min",
                    _ => "Pow",
                };
                g.bin(o, &in0, &in1, &out);
            }
            "relu" | "sigmoid" | "tanh" | "exp" | "sqrt" | "abs" | "silu" | "swish" | "hardswish" | "floor" | "erf" | "log" | "rsqrt" => {
                let in0 = x()?;
                let o = match kind {
                    "relu" => "Relu",
                    "sigmoid" => "Sigmoid",
                    "tanh" => "Tanh",
                    "exp" => "Exp",
                    "sqrt" => "Sqrt",
                    "abs" => "Abs",
                    "silu" | "swish" => "Swish",
                    "hardswish" => "HardSwish",
                    "floor" => "Floor",
                    "erf" => "Erf",
                    "log" => "Log",
                    _ => {
                        let t = g.temp(&out);
                        g.un("Sqrt", &in0, &t);
                        g.un("Reciprocal", &t, &out);
                        continue;
                    }
                };
                g.un(o, &in0, &out);
            }
            "gelu" => {
                let in0 = x()?;
                let approx = op.flag("approximate", false);
                g.node("Gelu", &[&in0], &[&out], obj! { "approximate" => if approx { "tanh" } else { "none" } });
            }
            "relu6" => g.clip(&x()?, &out, 0.0, 6.0),
            "leaky_relu" => g.node("LeakyRelu", &[&x()?], &[&out], obj! { "alpha" => op.float("negative_slope", 0.01) }),
            "hardsigmoid" => g.node("HardSigmoid", &[&x()?], &[&out], obj! { "alpha" => op.float("slope", 0.1666667), "beta" => op.float("offset", 0.5) }),
            "softmax" | "log_softmax" => g.node(if kind == "softmax" { "Softmax" } else { "LogSoftmax" }, &[&x()?], &[&out], obj! { "axis" => op.int("axis", -1) }),
            "scale" => {
                let in0 = x()?;
                // out = x · s + b (or (x + b) · s).
                let s = op.inputs.get(1).and_then(|i| scalars.get(i)).copied().unwrap_or_else(|| op.float("scale", 1.0));
                let b = op.float("bias", 0.0);
                let (sn, bn) = (g.scalar(s), g.scalar(b));
                let t = g.temp(&out);
                if op.flag("bias_after_scale", true) {
                    g.bin("Mul", &in0, &sn, &t);
                    g.bin("Add", &t, &bn, &out);
                } else {
                    g.bin("Add", &in0, &bn, &t);
                    g.bin("Mul", &t, &sn, &out);
                }
            }
            "matmul" => {
                let (mut a, mut b) = x2()?;
                if op.inputs.len() < 2 {
                    return Err("matmul missing input ids".into());
                }
                for (flag, v, id) in [("transpose_x", &mut a, op.inputs[0]), ("transpose_y", &mut b, op.inputs[1])] {
                    if op.flag(flag, false) {
                        let r = dims(id).len().max(2) as i64;
                        let mut perm: Vec<i64> = (0..r).collect();
                        perm.swap((r - 1) as usize, (r - 2) as usize);
                        let t = g.temp(v);
                        g.transpose(v, &perm, &t);
                        *v = t;
                    }
                }
                g.bin("MatMul", &a, &b, &out);
            }
            "reshape" | "flatten" | "squeeze" | "unsqueeze" => {
                let in0 = x()?;
                // The output type has the static dims: reshape to them (batch kept by 0).
                let mut d = dims(out_id);
                if kind == "reshape" {
                    if let Some(v) = op.inputs.get(1).and_then(|i| int_consts.get(i)) {
                        d = v.clone();
                    }
                }
                if d.iter().filter(|&&v| v < 0).count() > 1 {
                    return Err(format!("{kind}: more than one unknown dimension"));
                }
                g.reshape(&in0, &d, &out);
            }
            "transpose" => g.transpose(&x()?, &op.ints("perm"), &out),
            "concat" => {
                let parts = op.inputs.first().and_then(|i| lists.get(i)).cloned().ok_or("concat without a combined input")?;
                let axis = op.inputs.get(1).and_then(|i| scalars.get(i)).map_or(0, |v| *v as i64);
                let names_in: Vec<String> = parts.iter().map(|&i| name(&names, i)).collect();
                let refs: Vec<&str> = names_in.iter().map(String::as_str).collect();
                g.node("Concat", &refs, &[&out], obj! { "axis" => axis });
            }
            "mean" | "sum" => {
                let in0 = x()?;
                let axes = op.inputs.get(1).and_then(|i| int_consts.get(i)).cloned().unwrap_or_else(|| op.ints("axis"));
                let keep = op.flag("keepdim", false);
                let o = if kind == "mean" { "ReduceMean" } else { "ReduceSum" };
                if axes.is_empty() {
                    g.node(o, &[&in0], &[&out], obj! { "keepdims" => i64::from(keep) });
                } else {
                    let a = g.ints(&axes);
                    g.node(o, &[&in0, &a], &[&out], obj! { "keepdims" => i64::from(keep) });
                }
            }
            "dropout" | "assign" | "share_data" => g.un("Identity", &x()?, &out),
            "shadow_output" => {}
            other => return Err(format!("operator {other} is not lowered yet")),
        }
    }
    if outputs.is_empty() {
        // Saved programs end in shadow_output ops naming their results.
        for op in ops.iter().filter(|o| base(&o.kind) == "shadow_output") {
            if let Some(&i) = op.inputs.first() {
                outputs.push(name(&names, i));
            }
        }
    }
    for o in &outputs {
        g.output(o);
    }
    if g.inputs.is_empty() || g.outputs.is_empty() {
        return Err("the program has no data or fetch ops".into());
    }
    Ok(g.graph())
}

fn pad_attrs(op: &Op, attrs: &mut Json) {
    match op.string("padding_algorithm").as_str() {
        "SAME" => attrs.insert("auto_pad", "SAME_UPPER"),
        "VALID" => attrs.insert("pads", vec![0i64; 4]),
        _ => {
            let p = op.ints("paddings");
            let pads = match p.len() {
                2 => vec![p[0], p[1], p[0], p[1]],
                4 => vec![p[0], p[2], p[1], p[3]],
                _ => vec![0; 4],
            };
            attrs.insert("pads", pads);
        }
    }
}
