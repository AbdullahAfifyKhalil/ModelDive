//! TensorFlow: SavedModel folders (`saved_model.pb` + `variables/`), frozen GraphDef `.pb` files
//! and checkpoints (`.ckpt.index` + `.data-*` shards, TF1 name-based and TF2 object-based).
//!
//! Variables come from the checkpoint bundle: the `.index` file is a sorted table of
//! `BundleEntryProto`s (dtype, shape, shard, offset, size) and the bytes live in the data shards.
//! In a TF2 SavedModel the object graph ties each concrete function's captured inputs to object
//! nodes, and the checkpoint's own object graph gives each node's checkpoint key.
//!
//! The graph is flattened (PartitionedCall / StatefulPartitionedCall bodies are inlined, variable
//! reads become the variables themselves) and lowered to ONNX-style JSON for `engine::graph`.
//! TensorFlow is NHWC: convolutions and pools are wrapped in transposes to NCHW and back.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::memory::{decode_exact, read_file, MemorySource, MAX_MEMORY_FILE};
use crate::codec::proto::Msg;
use crate::codec::sstable;
use crate::{bail, obj, Error, Json, Result, Storage};

/// Elements a single constant or variable may have before it is refused.
const MAX_NUMEL: u64 = 1 << 28;
/// Nodes a flattened graph may have (functions inlined).
const MAX_NODES: usize = 400_000;
const MAX_DEPTH: usize = 24;

// ---------------------------------------------------------------- sniffing

/// A checkpoint index: a sorted table whose first entry is the empty-keyed bundle header.
pub fn is_index(head: &[u8], ext: &str) -> bool {
    ext == "index" && head.len() >= 4 && head[0] == 0 && head[1] == 0
}

/// Names of the TensorFlow DataType enum (types.proto).
fn dtype(code: u64) -> (&'static str, Option<Storage>) {
    match code % 100 {
        1 => ("float32", Some(Storage::F32)),
        2 => ("float64", Some(Storage::F64)),
        3 => ("int32", Some(Storage::I32)),
        4 => ("uint8", Some(Storage::U8)),
        5 => ("int16", Some(Storage::I16)),
        6 => ("int8", Some(Storage::I8)),
        7 => ("string", None),
        8 => ("complex64", None),
        9 => ("int64", Some(Storage::I64)),
        10 => ("bool", Some(Storage::Bool)),
        11 => ("qint8", Some(Storage::I8)),
        12 => ("quint8", Some(Storage::U8)),
        13 => ("qint32", Some(Storage::I32)),
        14 => ("bfloat16", Some(Storage::BF16)),
        15 => ("qint16", Some(Storage::I16)),
        16 => ("quint16", Some(Storage::U16)),
        17 => ("uint16", Some(Storage::U16)),
        18 => ("complex128", None),
        19 => ("float16", Some(Storage::F16)),
        20 => ("resource", None),
        21 => ("variant", None),
        22 => ("uint32", Some(Storage::U32)),
        23 => ("uint64", Some(Storage::U64)),
        24 => ("float8_e5m2", Some(Storage::F8E5M2)),
        25 => ("float8_e4m3fn", Some(Storage::F8E4M3)),
        _ => ("unknown", None),
    }
}

/// ONNX TensorProto element type for a TF DataType (for Cast).
fn onnx_type(code: u64) -> i64 {
    match code % 100 {
        2 => 11,
        3 => 6,
        4 => 2,
        5 => 5,
        6 => 3,
        9 => 7,
        10 => 9,
        14 => 16,
        17 => 4,
        19 => 10,
        22 => 12,
        23 => 13,
        _ => 1,
    }
}

fn shape_of(m: Option<Msg>) -> Option<Vec<i64>> {
    let m = m?;
    if m.bool(3) {
        return None;
    }
    Some(m.msgs(2).iter().map(|d| d.int(1)).collect())
}

fn numel(shape: &[i64]) -> u64 {
    shape.iter().fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64))
}

// ---------------------------------------------------------------- checkpoint bundles

struct BundleTensor {
    key: String,
    dtype: &'static str,
    shape: Vec<i64>,
    values: Vec<f32>,
    nbytes: u64,
    note: Option<String>,
}

struct Bundle {
    tensors: Vec<BundleTensor>,
    /// `_CHECKPOINTABLE_OBJECT_GRAPH` (a serialized TrackableObjectGraph), when present.
    object_graph: Option<Vec<u8>>,
    num_shards: i64,
}

/// TF string tensors in a bundle: varint lengths, a 4-byte checksum, then the bytes.
fn bundle_strings(data: &[u8], count: u64) -> Vec<Vec<u8>> {
    let mut pos = 0;
    let mut lens = Vec::new();
    for _ in 0..count.min(1 << 20) {
        match crate::codec::proto::varint(data, &mut pos) {
            Ok(l) => lens.push(l as usize),
            Err(_) => return Vec::new(),
        }
    }
    pos += 4;
    let mut out = Vec::new();
    for l in lens {
        let Some(s) = pos.checked_add(l).and_then(|e| data.get(pos..e)) else { return out };
        out.push(s.to_vec());
        pos += l;
    }
    out
}

fn shard_path(prefix: &Path, shard: i64, shards: i64) -> PathBuf {
    let mut name = prefix.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    name.push_str(&format!(".data-{shard:05}-of-{shards:05}"));
    prefix.with_file_name(name)
}

/// Read a checkpoint from its `.index` file (the prefix is the path without `.index`).
fn read_bundle(index: &Path) -> Result<Bundle> {
    let bytes = read_file(index)?;
    let entries = sstable::read(&bytes)?;
    let prefix = index.with_extension("");
    let mut num_shards = 1;
    let mut shards: HashMap<i64, Option<Vec<u8>>> = HashMap::new();
    let mut budget = MAX_MEMORY_FILE;
    let mut out = Bundle { tensors: Vec::new(), object_graph: None, num_shards: 1 };
    for (key, value) in entries {
        let m = Msg::lenient(&value);
        if key.is_empty() {
            num_shards = m.int(1).clamp(1, 100_000);
            if m.int(2) == 1 {
                bail!("big-endian checkpoints are not supported");
            }
            out.num_shards = num_shards;
            continue;
        }
        let key = String::from_utf8_lossy(&key).into_owned();
        let code = m.uint(1);
        let (name, storage) = dtype(code);
        let shape = shape_of(m.msg(2)).unwrap_or_default();
        let (shard, offset, size) = (m.int(3), m.uint(4), m.uint(5));
        let count = numel(&shape);
        let mut t = BundleTensor { key: key.clone(), dtype: name, shape, values: Vec::new(), nbytes: size, note: None };
        if !m.msgs(7).is_empty() {
            t.note = Some("a partitioned variable (slices are not joined)".into());
            out.tensors.push(t);
            continue;
        }
        let data = shards.entry(shard).or_insert_with(|| {
            let p = shard_path(&prefix, shard, num_shards);
            let len = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(u64::MAX);
            if len > budget {
                return None;
            }
            budget -= len;
            std::fs::read(&p).ok()
        });
        let Some(data) = data.as_ref() else {
            t.note = Some(format!("data shard {shard} of {num_shards} is missing or too large"));
            out.tensors.push(t);
            continue;
        };
        let raw = usize::try_from(offset).ok().zip(usize::try_from(size).ok()).and_then(|(o, s)| data.get(o..o.checked_add(s)?));
        let Some(raw) = raw else {
            t.note = Some("the tensor lies outside its data shard".into());
            out.tensors.push(t);
            continue;
        };
        if key == "_CHECKPOINTABLE_OBJECT_GRAPH" {
            out.object_graph = bundle_strings(raw, 1).into_iter().next();
            continue;
        }
        if count > MAX_NUMEL {
            t.note = Some("too large to decode".into());
        } else if let Some(s) = storage {
            t.values = decode_exact(s, raw, count);
        } else {
            t.note = Some(format!("{name} values are not shown"));
        }
        out.tensors.push(t);
    }
    Ok(out)
}

fn push_bundle(source: &mut MemorySource, t: BundleTensor, name: &str) {
    let shape: Vec<u64> = t.shape.iter().map(|&d| d.max(0) as u64).collect();
    match t.note {
        Some(note) if t.values.is_empty() => source.push_unreadable(name, shape, t.dtype, t.nbytes, &note),
        _ => source.push(name, shape, t.dtype, t.nbytes, t.values),
    }
}

/// Strip the TF2 object-graph suffix from a checkpoint key.
fn pretty_key(key: &str) -> String {
    key.strip_suffix("/.ATTRIBUTES/VARIABLE_VALUE").unwrap_or(key).to_string()
}

/// A checkpoint on its own: its tensors.
pub fn open_checkpoint(path: &Path) -> Result<MemorySource> {
    let index = if path.extension().is_some_and(|e| e == "index") {
        path.to_path_buf()
    } else {
        // A data shard was chosen: find the index beside it.
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let prefix = name.split(".data-").next().unwrap_or(&name).to_string();
        path.with_file_name(format!("{prefix}.index"))
    };
    let bundle = read_bundle(&index)?;
    let mut source = MemorySource::new(path, "tf_checkpoint");
    let style = if bundle.object_graph.is_some() { "TF2 object-based" } else { "TF1 name-based" };
    let shards = bundle.num_shards;
    for t in bundle.tensors {
        let name = pretty_key(&t.key);
        push_bundle(&mut source, t, &name);
    }
    source.metadata = obj! { "checkpoint" => style, "shards" => shards };
    Ok(source)
}

// ---------------------------------------------------------------- graphs

struct NodeDef<'a> {
    name: String,
    op: String,
    inputs: Vec<String>,
    attrs: Vec<(String, Msg<'a>)>,
}

impl<'a> NodeDef<'a> {
    fn parse(m: &Msg<'a>) -> NodeDef<'a> {
        NodeDef { name: m.string(1), op: m.string(2), inputs: m.strings(3), attrs: m.map(5) }
    }
    fn attr(&self, key: &str) -> Option<&Msg<'a>> {
        self.attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn int(&self, key: &str, default: i64) -> i64 {
        self.attr(key).filter(|a| a.has(3)).map_or(default, |a| a.int(3))
    }
    fn float(&self, key: &str, default: f32) -> f32 {
        self.attr(key).and_then(|a| a.f32(4)).unwrap_or(default)
    }
    fn flag(&self, key: &str) -> bool {
        self.attr(key).is_some_and(|a| a.bool(5))
    }
    fn str(&self, key: &str) -> String {
        self.attr(key).map(|a| a.string(2)).unwrap_or_default()
    }
    fn ints(&self, key: &str) -> Vec<i64> {
        self.attr(key).and_then(|a| a.msg(1)).map(|l| l.ints(3)).unwrap_or_default()
    }
    fn type_attr(&self, key: &str) -> u64 {
        self.attr(key).map_or(1, |a| a.uint(6))
    }
    fn func(&self) -> String {
        self.attr("f").and_then(|a| a.msg(10)).map(|f| f.string(1)).unwrap_or_default()
    }
    fn output_shapes(&self) -> Vec<Option<Vec<i64>>> {
        self.attr("_output_shapes").and_then(|a| a.msg(1)).map(|l| l.msgs(7).into_iter().map(|s| shape_of(Some(s))).collect()).unwrap_or_default()
    }
}

struct FuncDef<'a> {
    name: String,
    args: Vec<String>,
    outs: Vec<String>,
    ret: HashMap<String, String>,
    nodes: Vec<NodeDef<'a>>,
}

fn func_def<'a>(m: &Msg<'a>) -> FuncDef<'a> {
    let sig = m.msg(1).unwrap_or_default();
    FuncDef {
        name: sig.string(1),
        args: sig.msgs(2).iter().map(|a| a.string(1)).collect(),
        outs: sig.msgs(3).iter().map(|a| a.string(1)).collect(),
        ret: m.string_map(4).into_iter().collect(),
        nodes: m.msgs(3).iter().map(NodeDef::parse).collect(),
    }
}

/// A decoded TensorProto.
struct Constant {
    dtype: u64,
    shape: Vec<i64>,
    values: Vec<f32>,
    strings: Vec<String>,
}

fn tensor_proto(m: &Msg) -> Result<Constant> {
    let code = m.uint(1);
    let shape = shape_of(m.msg(2)).unwrap_or_default();
    let n = numel(&shape);
    if n > MAX_NUMEL {
        bail!("a constant with {n} elements is too large");
    }
    let (_, storage) = dtype(code);
    let mut values: Vec<f32>;
    let mut strings = Vec::new();
    if code % 100 == 7 {
        // DT_STRING: either repeated string_val (field 8) or varint-length-prefixed tensor_content (field 4).
        strings = m.strings(8);
        if strings.is_empty() {
            if let Some(raw) = m.bytes(4).filter(|b| !b.is_empty()) {
                let mut pos = 0usize;
                while pos < raw.len() && (strings.len() as u64) < n.max(1) {
                    let mut len = 0u64;
                    let mut shift = 0u32;
                    while pos < raw.len() {
                        let b = raw[pos];
                        pos += 1;
                        len |= ((b & 0x7F) as u64) << shift;
                        if b & 0x80 == 0 {
                            break;
                        }
                        shift += 7;
                        if shift >= 64 {
                            break;
                        }
                    }
                    let end = pos.saturating_add(len as usize).min(raw.len());
                    strings.push(String::from_utf8_lossy(&raw[pos..end]).into_owned());
                    pos = end;
                }
            }
        }
        if (strings.len() as u64) < n && n <= 1 << 22 {
            let last = strings.last().cloned().unwrap_or_default();
            strings.resize(n as usize, last);
        }
        strings.truncate(n as usize);
        values = Vec::new();
    } else if let (Some(raw), Some(s)) = (m.bytes(4).filter(|b| !b.is_empty()), storage) {
        values = decode_exact(s, raw, n);
        if values.is_empty() && n > 0 {
            bail!("a constant's bytes do not match its shape");
        }
    } else {
        values = match code % 100 {
            1 => m.f32s(5),
            2 => m.f64s(6).into_iter().map(|v| v as f32).collect(),
            9 => m.ints(10).into_iter().map(|v| v as f32).collect(),
            10 => m.uints(11).into_iter().map(|v| (v != 0) as u8 as f32).collect(),
            19 => m.uints(13).into_iter().map(|v| crate::dtype::f16_to_f32(v as u16)).collect(),
            14 => m.uints(13).into_iter().map(|v| f32::from_bits((v as u32) << 16)).collect(),
            22 => m.uints(16).into_iter().map(|v| v as f32).collect(),
            23 => m.uints(17).into_iter().map(|v| v as f32).collect(),
            _ => m.ints(7).into_iter().map(|v| v as i32 as f32).collect(),
        };
        // TF repeats the last value to fill the shape (bounded: the file does not pay for it).
        if (values.len() as u64) < n && n > 1 << 22 {
            bail!("a constant repeats one value {n} times, which is too large");
        }
        if (values.len() as u64) < n {
            let last = values.last().copied().unwrap_or(0.0);
            values.resize(n as usize, last);
        }
        values.truncate(n as usize);
    }
    Ok(Constant { dtype: code, shape, values, strings })
}

/// Which flat output an op's named output argument starts at (function bodies name outputs).
fn output_offset(op: &str, arg: &str) -> usize {
    let names: &[&str] = match op {
        "FusedBatchNorm" | "FusedBatchNormV2" | "FusedBatchNormV3" => &["y", "batch_mean", "batch_variance", "reserve_space_1", "reserve_space_2", "reserve_space_3"],
        "TopKV2" => &["values", "indices"],
        "Unique" => &["y", "idx"],
        "StringSplit" | "StringSplitV2" => &["indices", "values", "shape"],
        "LookupTableFindV2" | "LookupTableFind" => &["values"],
        "HashTableV2" | "HashTable" | "MutableHashTableV2" => &["table_handle"],
        _ => &[],
    };
    names.iter().position(|n| *n == arg).unwrap_or(0)
}

/// A node of the flattened graph: global name, inputs as value names ("node:k").
struct Flat<'a, 'b> {
    name: String,
    inputs: Vec<String>,
    def: &'b NodeDef<'a>,
}

struct Flattener<'a, 'b> {
    funcs: HashMap<&'b str, &'b FuncDef<'a>>,
    /// Concrete function -> tensors its trailing (captured) arguments are bound to.
    bound: HashMap<String, Vec<String>>,
    /// Variable handles (by node name or shared name) -> tensor.
    variables: HashMap<String, String>,
    out: Vec<Flat<'a, 'b>>,
    alias: HashMap<String, String>,
}

/// How references inside one scope are read.
struct Scope<'s> {
    prefix: String,
    /// Function argument -> value (None for the top-level graph).
    args: Option<HashMap<String, String>>,
    ops: HashMap<&'s str, &'s str>,
}

impl Scope<'_> {
    fn reference(&self, r: &str) -> Option<String> {
        if r.starts_with('^') {
            return None;
        }
        match &self.args {
            None => Some(match r.rsplit_once(':') {
                Some((n, k)) if k.parse::<usize>().is_ok() => format!("{}{n}:{k}", self.prefix),
                _ => format!("{}{r}:0", self.prefix),
            }),
            Some(args) => {
                let parts: Vec<&str> = r.split(':').collect();
                match parts.as_slice() {
                    [arg] => Some(args.get(*arg).cloned().unwrap_or_else(|| format!("{}{arg}:0", self.prefix))),
                    [node, k] if k.parse::<usize>().is_ok() => Some(format!("{}{node}:{k}", self.prefix)),
                    [node, out, k] => {
                        let op = self.ops.get(node).copied().unwrap_or("");
                        let idx = output_offset(op, out) + k.parse::<usize>().unwrap_or(0);
                        Some(format!("{}{node}:{idx}", self.prefix))
                    }
                    _ => Some(format!("{}{r}:0", self.prefix)),
                }
            }
        }
    }
}

impl<'a, 'b> Flattener<'a, 'b> {
    fn resolve(&self, v: &str) -> String {
        let mut cur = v.to_string();
        for _ in 0..256 {
            match self.alias.get(&cur) {
                Some(next) if *next != cur => cur = next.clone(),
                _ => break,
            }
        }
        cur
    }

    fn inline(&mut self, nodes: &'b [NodeDef<'a>], scope: &Scope<'b>, depth: usize) -> Result<()> {
        for def in nodes {
            if self.out.len() > MAX_NODES {
                bail!("the graph has more than {MAX_NODES} nodes once functions are inlined");
            }
            let name = format!("{}{}", scope.prefix, def.name);
            let inputs: Vec<String> = def.inputs.iter().filter_map(|r| scope.reference(r)).collect();
            match def.op.as_str() {
                "StatefulPartitionedCall" | "PartitionedCall" => {
                    let fname = def.func();
                    let Some(f) = self.funcs.get(fname.as_str()).copied() else {
                        self.out.push(Flat { name, inputs, def });
                        continue;
                    };
                    if depth >= MAX_DEPTH {
                        bail!("functions nest deeper than {MAX_DEPTH} calls");
                    }
                    let mut args: HashMap<String, String> = f.args.iter().cloned().zip(inputs.iter().cloned()).collect();
                    if let Some(bound) = self.bound.get(&f.name) {
                        let start = f.args.len().saturating_sub(bound.len());
                        for (arg, t) in f.args[start..].iter().zip(bound) {
                            args.insert(arg.clone(), t.clone());
                        }
                    }
                    let inner = Scope { prefix: format!("{name}/"), args: Some(args), ops: f.nodes.iter().map(|n| (n.name.as_str(), n.op.as_str())).collect() };
                    self.inline(&f.nodes, &inner, depth + 1)?;
                    for (k, out) in f.outs.iter().enumerate() {
                        if let Some(target) = f.ret.get(out).and_then(|r| inner.reference(r)) {
                            self.alias.insert(format!("{name}:{k}"), target);
                        }
                    }
                }
                "Identity" | "ReadVariableOp" | "StopGradient" | "Snapshot" | "PreventGradient" | "EnsureShape" | "CheckNumerics" | "PlaceholderWithDefault" => {
                    if let Some(x) = inputs.first() {
                        self.alias.insert(format!("{name}:0"), x.clone());
                    }
                }
                "IdentityN" => {
                    for (k, x) in inputs.iter().enumerate() {
                        self.alias.insert(format!("{name}:{k}"), x.clone());
                    }
                }
                "VarHandleOp" | "VariableV2" | "Variable" => {
                    let shared = def.str("shared_name");
                    let t = self.variables.get(&shared).or_else(|| self.variables.get(&def.name)).cloned();
                    match t {
                        Some(t) => {
                            self.alias.insert(format!("{name}:0"), t);
                        }
                        None => self.out.push(Flat { name, inputs, def }),
                    }
                }
                _ => self.out.push(Flat { name, inputs, def }),
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- lowering

/// A resolved TensorFlow HashTableV2 / StaticHashTable lookup table.
#[derive(Clone, Debug)]
struct TableEntries {
    str_keys: Option<Vec<String>>,
    num_keys: Option<Vec<f32>>,
    str_vals: Option<Vec<String>>,
    num_vals: Option<Vec<f32>>,
}

struct Lower<'s> {
    nodes: Vec<Json>,
    count: usize,
    shapes: HashMap<String, Vec<i64>>,
    consts: HashMap<String, Vec<f32>>,
    tables: &'s HashMap<String, TableEntries>,
    source: &'s MemorySource,
}

impl Lower<'_> {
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
    fn string_constant_named(&mut self, name: &str, shape: Vec<i64>, strings: Vec<String>) {
        self.nodes.push(obj! {
            "name" => format!("const_{name}"),
            "op" => "Constant",
            "inputs" => Json::Array(vec![]),
            "outputs" => vec![name.to_string()],
            "attrs" => obj! { "value" => obj! { "tensor" => shape.clone(), "dtype" => "string", "strings" => Json::Array(strings.into_iter().map(Json::from).collect()) } }
        });
        self.shapes.insert(name.to_string(), shape);
    }
    fn constant(&mut self, hint: &str, shape: Vec<i64>, values: Vec<f32>) -> String {
        let name = self.temp(hint);
        self.constant_named(&name, shape, values);
        name
    }
    fn ints(&mut self, values: &[i64]) -> String {
        self.constant("c", vec![values.len() as i64], values.iter().map(|&v| v as f32).collect())
    }
    fn scalar(&mut self, v: f32) -> String {
        self.constant("s", vec![], vec![v])
    }
    fn unary(&mut self, op: &str, x: &str, out: &str) {
        self.node(op, &[x], &[out], Json::object());
    }
    fn binary(&mut self, op: &str, a: &str, b: &str, out: &str) {
        self.node(op, &[a, b], &[out], Json::object());
    }
    fn transpose(&mut self, x: &str, perm: &[i64]) -> String {
        let out = self.temp(x);
        self.node("Transpose", &[x], &[&out], obj! { "perm" => perm.to_vec() });
        out
    }
    /// The values of a constant (a Const node or a stored tensor).
    fn value(&self, name: &str) -> Option<Vec<f32>> {
        self.consts.get(name).cloned().or_else(|| self.source.get(name).map(<[f32]>::to_vec))
    }
    fn int_values(&self, name: &str) -> Option<Vec<i64>> {
        self.value(name).map(|v| v.into_iter().map(|x| x as i64).collect())
    }
    fn shape(&self, name: &str) -> Option<Vec<i64>> {
        self.shapes.get(name).cloned().or_else(|| self.source.tensors.iter().find(|t| t.name == name).map(|t| t.shape.iter().map(|&d| d as i64).collect()))
    }
}

const BIG: i64 = 1 << 31;

fn need<T>(v: Option<T>, what: &str, node: &str) -> Result<T> {
    v.ok_or_else(|| Error::new(format!("{node}: {what} must be a constant")))
}

/// The spatial attributes of a TF conv/pool: (strides, dilations or ksize, pads attrs).
fn spatial(def: &NodeDef, nchw: bool, key: &str) -> Vec<i64> {
    let v = def.ints(key);
    if v.len() == 4 {
        if nchw {
            vec![v[2], v[3]]
        } else {
            vec![v[1], v[2]]
        }
    } else {
        vec![1, 1]
    }
}

fn pad_attrs(def: &NodeDef, nchw: bool, attrs: &mut Json) {
    match def.str("padding").as_str() {
        "SAME" => attrs.insert("auto_pad", "SAME_UPPER"),
        "EXPLICIT" => {
            let p = def.ints("explicit_paddings");
            if p.len() == 8 {
                let (h, w) = if nchw { (4, 6) } else { (2, 4) };
                attrs.insert("pads", vec![p[h], p[w], p[h + 1], p[w + 1]]);
            }
        }
        _ => attrs.insert("pads", vec![0i64, 0, 0, 0]),
    }
}

fn lower_node(l: &mut Lower, f: &Flat, ins: &[String], out: &str) -> Result<()> {
    let def = f.def;
    let op = def.op.as_str();
    let x = ins.first().cloned().unwrap_or_default();
    let y = ins.get(1).cloned().unwrap_or_default();
    let nchw = def.str("data_format") == "NCHW";
    let simple_unary = |op: &str| -> Option<&'static str> {
        Some(match op {
            "Relu" => "Relu",
            "Elu" => "Elu",
            "Selu" => "Selu",
            "Tanh" => "Tanh",
            "Sigmoid" => "Sigmoid",
            "Softplus" => "Softplus",
            "Softsign" => "Softsign",
            "Exp" => "Exp",
            "Log" => "Log",
            "Neg" => "Neg",
            "Abs" => "Abs",
            "Sqrt" => "Sqrt",
            "Erf" => "Erf",
            "Floor" => "Floor",
            "Ceil" => "Ceil",
            "Round" => "Round",
            "Sign" => "Sign",
            "Sin" => "Sin",
            "Cos" => "Cos",
            "Reciprocal" | "Inv" => "Reciprocal",
            "IsNan" => "IsNaN",
            "LogicalNot" => "Not",
            _ => return None,
        })
    };
    let simple_binary = |op: &str| -> Option<&'static str> {
        Some(match op {
            "Add" | "AddV2" => "Add",
            "Sub" => "Sub",
            "Mul" => "Mul",
            "RealDiv" | "Div" | "DivNoNan" => "Div",
            "Maximum" => "Max",
            "Minimum" => "Min",
            "Pow" => "Pow",
            "Less" => "Less",
            "LessEqual" => "LessOrEqual",
            "Greater" => "Greater",
            "GreaterEqual" => "GreaterOrEqual",
            "Equal" => "Equal",
            "LogicalAnd" => "And",
            "LogicalOr" => "Or",
            _ => return None,
        })
    };
    if let Some(o) = simple_unary(op) {
        l.unary(o, &x, out);
        return Ok(());
    }
    if let Some(o) = simple_binary(op) {
        l.binary(o, &x, &y, out);
        return Ok(());
    }
    match op {
        "NotEqual" => {
            let e = l.temp(out);
            l.binary("Equal", &x, &y, &e);
            l.unary("Not", &e, out);
        }
        "AddN" => {
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            l.node("Sum", &refs, &[out], Json::object());
        }
        "FloorDiv" => {
            let d = l.temp(out);
            l.binary("Div", &x, &y, &d);
            l.unary("Floor", &d, out);
        }
        "FloorMod" => {
            let (d, fl, m) = (l.temp(out), l.temp(out), l.temp(out));
            l.binary("Div", &x, &y, &d);
            l.unary("Floor", &d, &fl);
            l.binary("Mul", &fl, &y, &m);
            l.binary("Sub", &x, &m, out);
        }
        "SquaredDifference" => {
            let d = l.temp(out);
            l.binary("Sub", &x, &y, &d);
            l.binary("Mul", &d, &d, out);
        }
        "Square" => l.binary("Mul", &x, &x, out),
        "Rsqrt" => {
            let s = l.temp(out);
            l.unary("Sqrt", &x, &s);
            l.unary("Reciprocal", &s, out);
        }
        "Erfc" => {
            let (e, one) = (l.temp(out), l.scalar(1.0));
            l.unary("Erf", &x, &e);
            l.binary("Sub", &one, &e, out);
        }
        "Log1p" => {
            let (a, one) = (l.temp(out), l.scalar(1.0));
            l.binary("Add", &x, &one, &a);
            l.unary("Log", &a, out);
        }
        "Relu6" => {
            let (lo, hi) = (l.scalar(0.0), l.scalar(6.0));
            l.node("Clip", &[&x, &lo, &hi], &[out], Json::object());
        }
        "ClipByValue" => l.node("Clip", &[&x, &y, ins.get(2).map_or("", String::as_str)], &[out], Json::object()),
        "LeakyRelu" => l.node("LeakyRelu", &[&x], &[out], obj! { "alpha" => def.float("alpha", 0.2) }),
        "Softmax" => l.node("Softmax", &[&x], &[out], obj! { "axis" => -1 }),
        "LogSoftmax" => l.node("LogSoftmax", &[&x], &[out], obj! { "axis" => -1 }),
        "BiasAdd" | "BiasAddV1" => {
            if nchw {
                let s = l.ints(&[-1, 1, 1]);
                let b = l.temp(&y);
                l.node("Reshape", &[&y, &s], &[&b], Json::object());
                l.binary("Add", &x, &b, out);
            } else {
                l.binary("Add", &x, &y, out);
            }
        }
        "MatMul" => {
            let attrs = obj! { "transA" => i64::from(def.flag("transpose_a")), "transB" => i64::from(def.flag("transpose_b")) };
            l.node("Gemm", &[&x, &y], &[out], attrs);
        }
        "BatchMatMul" | "BatchMatMulV2" | "BatchMatMulV3" => {
            let mut a = x.clone();
            let mut b = y.clone();
            for (name, flag) in [(&mut a, def.flag("adj_x")), (&mut b, def.flag("adj_y"))] {
                if flag {
                    let r = need(l.shape(name), "the rank of an adjoint matmul input", &f.name)?.len() as i64;
                    let mut perm: Vec<i64> = (0..r).collect();
                    perm.swap(r as usize - 2, r as usize - 1);
                    *name = l.transpose(name, &perm);
                }
            }
            l.binary("MatMul", &a, &b, out);
        }
        "Einsum" => l.node("Einsum", &ins.iter().map(String::as_str).collect::<Vec<_>>(), &[out], obj! { "equation" => def.str("equation") }),
        "Conv2D" | "DepthwiseConv2dNative" => {
            let ws = need(l.shape(&y), "the filter shape", &f.name)?;
            if ws.len() != 4 {
                bail!("{}: a filter of rank {}", f.name, ws.len());
            }
            let depthwise = op == "DepthwiseConv2dNative";
            let w = if depthwise {
                let s = l.ints(&[ws[0], ws[1], 1, ws[2] * ws[3]]);
                let r = l.temp(&y);
                l.node("Reshape", &[&y, &s], &[&r], Json::object());
                l.transpose(&r, &[3, 2, 0, 1])
            } else {
                l.transpose(&y, &[3, 2, 0, 1])
            };
            let xn = if nchw { x.clone() } else { l.transpose(&x, &[0, 3, 1, 2]) };
            let mut attrs = obj! { "strides" => spatial(def, nchw, "strides"), "dilations" => spatial(def, nchw, "dilations"), "kernel_shape" => vec![ws[0], ws[1]] };
            pad_attrs(def, nchw, &mut attrs);
            if depthwise {
                attrs.insert("group", ws[2]);
            } else if let Some(c) = l.shape(&x).and_then(|s| s.get(if nchw { 1 } else { 3 }).copied()).filter(|&c| c > 0 && ws[2] > 0 && c != ws[2]) {
                attrs.insert("group", c / ws[2]);
            }
            if nchw {
                l.node("Conv", &[&xn, &w], &[out], attrs);
            } else {
                let t = l.temp(out);
                l.node("Conv", &[&xn, &w], &[&t], attrs);
                l.node("Transpose", &[&t], &[out], obj! { "perm" => vec![0i64, 2, 3, 1] });
            }
        }
        "Conv2DBackpropInput" => {
            // (input_sizes, filter [kh, kw, out_c, in_c], out_backprop): a transposed convolution
            // whose result has the forward conv's input size.
            let sizes = need(l.int_values(&x), "the output size", &f.name)?;
            let ws = need(l.shape(&y), "the filter shape", &f.name)?;
            let g = ins.get(2).cloned().unwrap_or_default();
            let gs = need(l.shape(&g).filter(|s| s.len() == 4), "the input shape", &f.name)?;
            if ws.len() != 4 || sizes.len() != 4 {
                bail!("{}: a filter of rank {} / output size {sizes:?}", f.name, ws.len());
            }
            let (strides, dil) = (spatial(def, nchw, "strides"), spatial(def, nchw, "dilations"));
            let (big, small) = if nchw { ([sizes[2], sizes[3]], [gs[2], gs[3]]) } else { ([sizes[1], sizes[2]], [gs[1], gs[2]]) };
            let mut pads = [0i64; 4];
            let mut extra = [0i64; 2];
            for d in 0..2 {
                let k = (ws[d] - 1) * dil[d] + 1;
                let total = match def.str("padding").as_str() {
                    "SAME" => ((small[d] - 1) * strides[d] + k - big[d]).max(0),
                    "EXPLICIT" => {
                        let p = def.ints("explicit_paddings");
                        let at = if nchw { 4 + 2 * d } else { 2 + 2 * d };
                        let (a, b) = (p.get(at).copied().unwrap_or(0), p.get(at + 1).copied().unwrap_or(0));
                        pads[d] = a;
                        pads[d + 2] = b;
                        a + b
                    }
                    _ => 0,
                };
                if def.str("padding") == "SAME" {
                    pads[d] = total / 2;
                    pads[d + 2] = total - total / 2;
                }
                extra[d] = big[d] - (strides[d] * (small[d] - 1) + k - total);
                if extra[d] < 0 || extra[d] >= strides[d].max(dil[d]).max(1) {
                    bail!("{}: output size {big:?} does not fit input {small:?}", f.name);
                }
            }
            let w = l.transpose(&y, &[3, 2, 0, 1]);
            let gn = if nchw { g.clone() } else { l.transpose(&g, &[0, 3, 1, 2]) };
            let attrs = obj! { "strides" => strides, "dilations" => dil, "kernel_shape" => vec![ws[0], ws[1]], "pads" => pads.to_vec(), "output_padding" => extra.to_vec() };
            if nchw {
                l.node("ConvTranspose", &[&gn, &w], &[out], attrs);
            } else {
                let t = l.temp(out);
                l.node("ConvTranspose", &[&gn, &w], &[&t], attrs);
                l.node("Transpose", &[&t], &[out], obj! { "perm" => vec![0i64, 2, 3, 1] });
            }
        }
        "MaxPool" | "AvgPool" => {
            let xn = if nchw { x.clone() } else { l.transpose(&x, &[0, 3, 1, 2]) };
            let mut attrs = obj! { "kernel_shape" => spatial(def, nchw, "ksize"), "strides" => spatial(def, nchw, "strides") };
            pad_attrs(def, nchw, &mut attrs);
            if op == "AvgPool" {
                attrs.insert("count_include_pad", 0);
            }
            let name = if op == "MaxPool" { "MaxPool" } else { "AveragePool" };
            if nchw {
                l.node(name, &[&xn], &[out], attrs);
            } else {
                let t = l.temp(out);
                l.node(name, &[&xn], &[&t], attrs);
                l.node("Transpose", &[&t], &[out], obj! { "perm" => vec![0i64, 2, 3, 1] });
            }
        }
        "FusedBatchNorm" | "FusedBatchNormV2" | "FusedBatchNormV3" => {
            if ins.len() < 5 {
                bail!("{}: a batch norm with {} inputs", f.name, ins.len());
            }
            let eps = l.scalar(def.float("epsilon", 1e-4));
            let [v, sd, a, ma, b] = [0; 5].map(|_| l.temp(out));
            l.binary("Add", &ins[4], &eps, &v);
            l.unary("Sqrt", &v, &sd);
            l.binary("Div", &ins[1], &sd, &a);
            l.binary("Mul", &ins[3], &a, &ma);
            l.binary("Sub", &ins[2], &ma, &b);
            let (a, b) = if nchw {
                let s = l.ints(&[-1, 1, 1]);
                let (a2, b2) = (l.temp(out), l.temp(out));
                l.node("Reshape", &[&a, &s], &[&a2], Json::object());
                l.node("Reshape", &[&b, &s], &[&b2], Json::object());
                (a2, b2)
            } else {
                (a, b)
            };
            let m = l.temp(out);
            l.binary("Mul", &x, &a, &m);
            l.binary("Add", &m, &b, out);
        }
        "Mean" | "Sum" | "Max" | "Min" | "Prod" => {
            let keep = i64::from(def.flag("keep_dims"));
            let name = match op { "Mean" => "ReduceMean", "Sum" => "ReduceSum", "Max" => "ReduceMax", "Min" => "ReduceMin", _ => "ReduceProd" };
            let Some(axes) = l.int_values(&y) else {
                // Axes computed at run time (Range(0, Rank(x))): an input; TF reduces nothing for none.
                l.node(name, &[&x, &y], &[out], obj! { "keepdims" => keep, "noop_with_empty_axes" => 1 });
                return Ok(());
            };
            if op == "Sum" {
                let a = l.ints(&axes);
                l.node(name, &[&x, &a], &[out], obj! { "keepdims" => keep });
            } else {
                l.node(name, &[&x], &[out], obj! { "axes" => axes, "keepdims" => keep });
            }
        }
        "ArgMax" | "ArgMin" => {
            let axis = need(l.int_values(&y), "the axis", &f.name)?.first().copied().unwrap_or(0);
            l.node(op, &[&x], &[out], obj! { "axis" => axis, "keepdims" => 0 });
        }
        "Pad" | "PadV2" | "MirrorPad" => {
            let p = need(l.int_values(&y), "the paddings", &f.name)?;
            let rank = p.len() / 2;
            let mut pads: Vec<i64> = (0..rank).map(|r| p[2 * r]).collect();
            pads.extend((0..rank).map(|r| p[2 * r + 1]));
            let c = l.ints(&pads);
            let mode = match (op, def.str("mode").as_str()) {
                ("MirrorPad", "REFLECT") => "reflect",
                ("MirrorPad", "SYMMETRIC") => "symmetric",
                ("MirrorPad", m) => bail!("{}: mirror padding mode {m} is not lowered", f.name),
                _ => "constant",
            };
            if op == "PadV2" {
                l.node("Pad", &[&x, &c, ins.get(2).map_or("", String::as_str)], &[out], obj! { "mode" => mode });
            } else {
                l.node("Pad", &[&x, &c], &[out], obj! { "mode" => mode });
            }
        }
        "Reshape" => l.binary("Reshape", &x, &y, out),
        "Squeeze" => {
            let dims = def.ints("squeeze_dims");
            if dims.is_empty() {
                l.unary("Squeeze", &x, out);
            } else {
                let a = l.ints(&dims);
                l.binary("Squeeze", &x, &a, out);
            }
        }
        "ExpandDims" => {
            let axis = need(l.int_values(&y), "the axis", &f.name)?;
            let a = l.ints(&axis);
            l.binary("Unsqueeze", &x, &a, out);
        }
        "ConcatV2" | "Concat" => {
            let (axis_at, parts) = if op == "ConcatV2" { (ins.len().saturating_sub(1), &ins[..ins.len().saturating_sub(1)]) } else { (0, ins.get(1..).unwrap_or(&[])) };
            let axis = need(ins.get(axis_at).and_then(|a| l.int_values(a)), "the axis", &f.name)?.first().copied().unwrap_or(0);
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            l.node("Concat", &refs, &[out], obj! { "axis" => axis });
        }
        "Pack" => {
            let axis = def.int("axis", 0);
            let a = l.ints(&[axis]);
            let mut parts = Vec::new();
            for i in ins {
                let u = l.temp(out);
                l.binary("Unsqueeze", i, &a, &u);
                parts.push(u);
            }
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            l.node("Concat", &refs, &[out], obj! { "axis" => axis });
        }
        "Unpack" => {
            let num = def.int("num", 1).clamp(1, 65_536) as usize;
            let axis = def.int("axis", 0);
            let parts: Vec<String> = (0..num).map(|_| l.temp(out)).collect();
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            l.node("Split", &[&x], &refs, obj! { "axis" => axis, "num_outputs" => num });
            let a = l.ints(&[axis]);
            for (k, p) in parts.iter().enumerate() {
                l.binary("Squeeze", p, &a, &format!("{}:{k}", f.name));
            }
        }
        "Split" | "SplitV" => {
            let (data, axis_name) = if op == "Split" { (y.clone(), x.clone()) } else { (x.clone(), ins.get(2).cloned().unwrap_or_default()) };
            let axis = need(l.int_values(&axis_name), "the axis", &f.name)?.first().copied().unwrap_or(0);
            let num = if op == "Split" { def.int("num_split", 1) } else { def.int("num_split", 1) }.clamp(1, 65_536) as usize;
            let outs: Vec<String> = (0..num).map(|k| format!("{}:{k}", f.name)).collect();
            let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
            if op == "SplitV" {
                let mut sizes = need(l.int_values(&y), "the split sizes", &f.name)?;
                if let Some(i) = sizes.iter().position(|&s| s < 0) {
                    let dim = l.shape(&data).and_then(|s| s.get(if axis < 0 { (s.len() as i64 + axis).max(0) as usize } else { axis as usize }).copied()).filter(|&d| d >= 0);
                    let dim = need(dim, "the split dimension", &f.name)?;
                    let rest: i64 = sizes.iter().filter(|&&s| s >= 0).sum();
                    sizes[i] = dim - rest;
                }
                let s = l.ints(&sizes);
                l.node("Split", &[&data, &s], &refs, obj! { "axis" => axis });
            } else {
                l.node("Split", &[&data], &refs, obj! { "axis" => axis, "num_outputs" => num });
            }
        }
        "StridedSlice" => {
            let begin = need(l.int_values(&y), "begin", &f.name)?;
            let end = need(ins.get(2).and_then(|n| l.int_values(n)), "end", &f.name)?;
            let strides = need(ins.get(3).and_then(|n| l.int_values(n)), "strides", &f.name)?;
            let bit = |key: &str, i: usize| (def.int(key, 0) >> i) & 1 == 1;
            let m = begin.len().min(end.len()).min(strides.len());
            let ell_cover = if (0..m).any(|i| bit("ellipsis_mask", i)) {
                let rank = need(l.shape(&x), "the input rank (for an ellipsis)", &f.name)?.len() as i64;
                let used = (0..m).filter(|&i| !bit("new_axis_mask", i) && !bit("ellipsis_mask", i)).count() as i64;
                (rank - used).max(0)
            } else {
                0
            };
            let (mut axes, mut starts, mut ends, mut steps, mut shrink, mut new_axes) = (vec![], vec![], vec![], vec![], vec![], vec![]);
            let (mut in_axis, mut out_pos) = (0i64, 0i64);
            for i in 0..m {
                if bit("ellipsis_mask", i) {
                    in_axis += ell_cover;
                    out_pos += ell_cover;
                    continue;
                }
                if bit("new_axis_mask", i) {
                    new_axes.push(out_pos);
                    out_pos += 1;
                    continue;
                }
                let st = if strides[i] == 0 { 1 } else { strides[i] };
                if bit("shrink_axis_mask", i) {
                    let b = begin[i];
                    starts.push(b);
                    ends.push(if b == -1 { BIG } else { b + 1 });
                    steps.push(1);
                    shrink.push(in_axis);
                } else {
                    starts.push(if bit("begin_mask", i) { if st > 0 { 0 } else { BIG } } else { begin[i] });
                    ends.push(if bit("end_mask", i) { if st > 0 { BIG } else { -BIG } } else { end[i] });
                    steps.push(st);
                    out_pos += 1;
                }
                axes.push(in_axis);
                in_axis += 1;
            }
            let (s, e, a, st) = (l.ints(&starts), l.ints(&ends), l.ints(&axes), l.ints(&steps));
            let mut cur = l.temp(out);
            l.node("Slice", &[&x, &s, &e, &a, &st], &[&cur], Json::object());
            if !shrink.is_empty() {
                let q = l.ints(&shrink);
                let n = l.temp(out);
                l.binary("Squeeze", &cur, &q, &n);
                cur = n;
            }
            if !new_axes.is_empty() {
                let q = l.ints(&new_axes);
                let n = l.temp(out);
                l.binary("Unsqueeze", &cur, &q, &n);
                cur = n;
            }
            l.unary("Identity", &cur, out);
        }
        "Slice" => {
            let begin = need(l.int_values(&y), "begin", &f.name)?;
            let size = need(ins.get(2).and_then(|n| l.int_values(n)), "size", &f.name)?;
            let ends: Vec<i64> = begin.iter().zip(&size).map(|(&b, &s)| if s < 0 { BIG } else { b + s }).collect();
            let axes: Vec<i64> = (0..begin.len() as i64).collect();
            let (s, e, a) = (l.ints(&begin), l.ints(&ends), l.ints(&axes));
            l.node("Slice", &[&x, &s, &e, &a], &[out], Json::object());
        }
        "Transpose" => {
            let perm = need(l.int_values(&y), "the permutation", &f.name)?;
            l.node("Transpose", &[&x], &[out], obj! { "perm" => perm });
        }
        "Shape" => l.unary("Shape", &x, out),
        "Size" => l.unary("Size", &x, out),
        "Cast" => l.node("Cast", &[&x], &[out], obj! { "to" => onnx_type(def.type_attr("DstT")) }),
        "GatherV2" | "Gather" | "ResourceGather" => {
            let axis = if op == "GatherV2" { need(ins.get(2).and_then(|n| l.int_values(n)), "the axis", &f.name)?.first().copied().unwrap_or(0) } else { 0 };
            let mut bd = def.int("batch_dims", 0);
            let rank_x = l.shape(&x).map(|s| s.len() as i64);
            let rank_i = l.shape(&y).map(|s| s.len() as i64);
            if bd < 0 {
                bd += need(rank_i, "the index rank (negative batch_dims)", &f.name)?;
            }
            let axis = if axis < 0 { axis + need(rank_x, "the input rank (negative axis)", &f.name)? } else { axis };
            l.node("Gather", &[&x, &y], &[out], obj! { "axis" => axis, "batch_dims" => bd });
        }
        "GatherNd" => l.binary("GatherND", &x, &y, out),
        "ResizeBilinear" | "ResizeNearestNeighbor" => {
            let size = need(l.int_values(&y), "the size", &f.name)?;
            let xs = need(l.shape(&x).filter(|s| s.len() == 4 && s[0] > 0 && s[3] > 0), "the input shape", &f.name)?;
            if size.len() != 2 {
                bail!("{}: a resize to {size:?}", f.name);
            }
            let xn = l.transpose(&x, &[0, 3, 1, 2]);
            let sizes = l.ints(&[xs[0], xs[3], size[0], size[1]]);
            let linear = op == "ResizeBilinear";
            let ct = if def.flag("align_corners") { "align_corners" } else if def.flag("half_pixel_centers") { if linear { "half_pixel" } else { "tf_half_pixel_for_nn" } } else { "asymmetric" };
            let nearest = if def.flag("align_corners") { "round_prefer_ceil" } else { "floor" };
            let t = l.temp(out);
            l.node("Resize", &[&xn, "", "", &sizes], &[&t], obj! { "mode" => if linear { "linear" } else { "nearest" }, "coordinate_transformation_mode" => ct, "nearest_mode" => nearest });
            l.node("Transpose", &[&t], &[out], obj! { "perm" => vec![0i64, 2, 3, 1] });
        }
        "Fill" => l.binary("Expand", &y, &x, out),
        "ZerosLike" | "OnesLike" => {
            let z = l.scalar(if op == "ZerosLike" { 0.0 } else { 1.0 });
            let s = l.temp(out);
            l.unary("Shape", &x, &s);
            l.binary("Expand", &z, &s, out);
        }
        "Select" | "SelectV2" => l.node("Where", &[&x, &y, ins.get(2).map_or("", String::as_str)], &[out], Json::object()),
        "Tile" => l.binary("Tile", &x, &y, out),
        "Range" => l.node("Range", &[&x, &y, ins.get(2).map_or("", String::as_str)], &[out], Json::object()),
        "BroadcastTo" => l.binary("Expand", &x, &y, out),
        // TensorLists (TensorArrays in tf.while_loop) as tensors with the list along axis 0.
        "TensorListReserve" | "EmptyTensorList" => l.constant_named(out, vec![0], Vec::new()),
        "TensorListFromTensor" | "TensorListStack" => l.unary("Identity", &x, out),
        "TensorListGetItem" => l.node("Gather", &[&x, &y], &[out], obj! { "axis" => 0 }),
        "TensorListSetItem" => l.node("ListSetItem", &[&x, &y, ins.get(2).map_or("", String::as_str)], &[out], Json::object()),
        "TensorListLength" => {
            let s = l.temp(out);
            l.unary("Shape", &x, &s);
            let zero = l.scalar(0.0);
            l.node("Gather", &[&s, &zero], &[out], obj! { "axis" => 0 });
        }
        "HashTableV2" | "HashTable" | "MutableHashTableV2" | "MutableHashTable" => {
            // Table handle placeholder (table entries are resolved in collect_tables and bound at LookupTableFindV2).
            l.constant_named(out, vec![], vec![0.0]);
        }
        "LookupTableImportV2" | "LookupTableImport" | "InitializeTableFromTextFileV2" | "InitializeTableFromTextFile" => {}
        "LookupTableFindV2" | "LookupTableFind" => {
            let table_key = ins.first().map(String::as_str).unwrap_or("");
            let keys_in = ins.get(1).map(String::as_str).ok_or_else(|| Error::new(format!("{}: LookupTableFind missing keys input", f.name)))?;
            let def_in = ins.get(2).map(String::as_str).ok_or_else(|| Error::new(format!("{}: LookupTableFind missing default_value input", f.name)))?;
            let entries = l
                .tables
                .get(table_key)
                .or_else(|| l.tables.get(table_key.trim_end_matches(":0")))
                .ok_or_else(|| Error::new(format!("{}: LookupTableFind references uninitialized table {table_key}", f.name)))?;
            let mut attrs = Json::object();
            if let Some(sk) = &entries.str_keys {
                attrs.insert("str_keys", Json::Array(sk.iter().map(|s| Json::from(s.as_str())).collect()));
            }
            if let Some(nk) = &entries.num_keys {
                attrs.insert("num_keys", nk.iter().map(|&v| Json::Float(v as f64)).collect::<Vec<_>>());
            }
            if let Some(sv) = &entries.str_vals {
                attrs.insert("str_vals", Json::Array(sv.iter().map(|s| Json::from(s.as_str())).collect()));
            }
            if let Some(nv) = &entries.num_vals {
                attrs.insert("num_vals", nv.iter().map(|&v| Json::Float(v as f64)).collect::<Vec<_>>());
            }
            l.node("TfLookupTableFind", &[keys_in, def_in], &[out], attrs);
        }
        "StringToHashBucketFast" => {
            let num_buckets = def.int("num_buckets", 1).max(1);
            l.node("TfStringToHashBucketFast", &[&x], &[out], obj! { "num_buckets" => num_buckets });
        }
        "StringToHashBucketStrong" => {
            let num_buckets = def.int("num_buckets", 1).max(1);
            let key = def.ints("key");
            l.node("TfStringToHashBucketStrong", &[&x], &[out], obj! { "num_buckets" => num_buckets, "key" => key });
        }
        "StringLower" => {
            let encoding = def.str("encoding");
            l.node("TfStringLower", &[&x], &[out], obj! { "encoding" => encoding });
        }
        "StringStrip" => {
            l.node("TfStringStrip", &[&x], &[out], Json::object());
        }
        "StringJoin" => {
            let sep = def.str("separator");
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            l.node("TfStringJoin", &refs, &[out], obj! { "separator" => sep });
        }
        "StringSplit" | "StringSplitV2" => {
            let maxsplit = def.int("maxsplit", -1);
            let skip_empty = op == "StringSplit" && def.attr("skip_empty").is_none_or(|a| a.bool(5));
            let o0 = format!("{}:0", f.name);
            let o1 = format!("{}:1", f.name);
            let o2 = format!("{}:2", f.name);
            let sep_in = ins.get(1).map(String::as_str).unwrap_or("");
            l.node(
                "TfStringSplit",
                &[&x, sep_in],
                &[&o0, &o1, &o2],
                obj! { "maxsplit" => maxsplit, "skip_empty" => i64::from(skip_empty), "v2" => i64::from(op == "StringSplitV2") },
            );
        }
        "Case" => bail!("{}: control flow ({op}) is not lowered yet (a recurrent layer that is not unrolled?)", f.name),
        other => bail!("{}: operator {other} is not lowered yet", f.name),
    }
    Ok(())
}

/// One graph port: TF value name, port name, shape.
struct Port {
    value: String,
    name: String,
    shape: Vec<i64>,
}

fn lower(flat: &Flattener, inputs: &[Port], outputs: &[Port], source: &MemorySource, tables: &HashMap<String, TableEntries>) -> Result<Json> {
    let mut count = 0;
    lower_in(flat, inputs, outputs, source, tables, &mut count, None, 0)
}

/// Seed values a subgraph knows from the graph around it: shapes and constant values by name.
type Known<'k> = (&'k HashMap<String, Vec<i64>>, &'k HashMap<String, Vec<f32>>);

/// Lower the part of `flat` the outputs need. `count` numbers temporaries across nested graphs so
/// names never clash; `known` seeds shapes/constants of values from an enclosing graph.
#[allow(clippy::too_many_arguments)]
fn lower_in(flat: &Flattener, inputs: &[Port], outputs: &[Port], source: &MemorySource, tables: &HashMap<String, TableEntries>, count: &mut usize, known: Option<Known>, depth: usize) -> Result<Json> {
    if depth > MAX_DEPTH {
        bail!("control flow nests deeper than {MAX_DEPTH} levels");
    }
    // Which node writes each value.
    let mut writer: HashMap<String, usize> = HashMap::new();
    for (i, n) in flat.out.iter().enumerate() {
        let outs = match n.def.op.as_str() {
            "Unpack" => n.def.int("num", 1).clamp(1, 65_536) as usize,
            "Split" | "SplitV" => n.def.int("num_split", 1).clamp(1, 65_536) as usize,
            "FusedBatchNorm" | "FusedBatchNormV2" | "FusedBatchNormV3" => 6,
            "StringSplit" | "StringSplitV2" => 3,
            // One output per loop variable / branch result.
            "While" | "StatelessWhile" => n.inputs.len().clamp(1, 65_536),
            "If" | "StatelessIf" => n.def.attr("Tout").and_then(|a| a.msg(1)).map_or(1, |l| l.uints(6).len()).clamp(1, 65_536),
            _ => 1,
        };
        for k in 0..outs {
            writer.insert(format!("{}:{k}", n.name), i);
        }
    }
    let input_values: HashSet<String> = inputs.iter().map(|p| flat.resolve(&p.value)).collect();
    // Visit what the outputs need, depth first without recursion.
    let mut order = Vec::new();
    let mut state = vec![0u8; flat.out.len()];
    let mut stack: Vec<(usize, bool)> = outputs.iter().filter_map(|p| writer.get(&flat.resolve(&p.value)).map(|&i| (i, false))).collect();
    while let Some((i, done)) = stack.pop() {
        if done {
            state[i] = 2;
            order.push(i);
            continue;
        }
        if state[i] != 0 {
            continue;
        }
        state[i] = 1;
        stack.push((i, true));
        for v in &flat.out[i].inputs {
            let v = flat.resolve(v);
            if input_values.contains(&v) {
                continue;
            }
            if let Some(&j) = writer.get(&v) {
                if state[j] == 0 {
                    stack.push((j, false));
                }
            }
        }
    }
    let (shapes, consts) = known.map(|(a, b)| (a.clone(), b.clone())).unwrap_or_default();
    let mut l = Lower { nodes: Vec::new(), count: *count, shapes, consts, tables, source };
    for p in inputs {
        l.shapes.insert(p.name.clone(), p.shape.clone());
    }
    for p in inputs {
        let v = flat.resolve(&p.value);
        l.unary("Identity", &p.name, &v);
        l.shapes.insert(v, p.shape.clone());
    }
    let mut census: Vec<(String, i64)> = Vec::new();
    for i in order {
        let n = &flat.out[i];
        let out = format!("{}:0", n.name);
        if input_values.contains(&out) {
            continue;
        }
        match census.iter_mut().find(|e| e.0 == n.def.op) {
            Some(e) => e.1 += 1,
            None => census.push((n.def.op.clone(), 1)),
        }
        let ins: Vec<String> = n.inputs.iter().map(|v| flat.resolve(v)).collect();
        for (k, s) in n.def.output_shapes().into_iter().enumerate() {
            if let Some(s) = s {
                l.shapes.insert(format!("{}:{k}", n.name), s);
            }
        }
        match n.def.op.as_str() {
            "Const" => {
                let c = n.def.attr("value").and_then(|a| a.msg(8)).ok_or_else(|| Error::new(format!("{}: a Const without a value", n.name)))?;
                let c = tensor_proto(&c)?;
                if !c.strings.is_empty() || c.dtype % 100 == 7 {
                    l.string_constant_named(&out, c.shape, c.strings);
                } else {
                    l.constant_named(&out, c.shape, c.values);
                }
            }
            "Placeholder" => bail!("{}: an input that the signature does not list", n.name),
            "NoOp" => {}
            "While" | "StatelessWhile" => lower_while(&mut l, flat, n, &ins, depth)?,
            "If" | "StatelessIf" => lower_if(&mut l, flat, n, &ins, depth)?,
            _ => lower_node(&mut l, n, &ins, &out)?,
        }
    }
    *count = l.count;
    for p in outputs {
        let v = flat.resolve(&p.value);
        l.unary("Identity", &v, &p.name);
    }
    let port = |p: &Port| obj! { "name" => p.name.clone(), "shape" => p.shape.clone() };
    Ok(obj! {
        "nodes" => Json::Array(l.nodes),
        "inputs" => inputs.iter().map(port).collect::<Vec<_>>(),
        "outputs" => outputs.iter().map(port).collect::<Vec<_>>(),
        "census" => Json::Object(census.into_iter().map(|(k, v)| (k, Json::Int(v))).collect()),
    })
}

// ---------------------------------------------------------------- control flow

/// A function attribute's name (`cond`, `body`, `then_branch`, …).
fn func_attr(def: &NodeDef, key: &str) -> String {
    def.attr(key).and_then(|a| a.msg(10)).map(|f| f.string(1)).unwrap_or_default()
}

/// Inline function `fname` into a fresh flattener whose arguments are `args` (value names); the
/// function's results as value names.
fn inline_function<'a, 'b>(flat: &Flattener<'a, 'b>, sub: &mut Flattener<'a, 'b>, fname: &str, args: &[String], prefix: &str, node: &str) -> Result<Vec<String>> {
    let Some(f) = flat.funcs.get(fname).copied() else { bail!("{node}: the function {fname} is not in the graph's library") };
    if f.args.len() != args.len() {
        bail!("{node}: {fname} takes {} arguments, given {}", f.args.len(), args.len());
    }
    let map: HashMap<String, String> = f.args.iter().cloned().zip(args.iter().cloned()).collect();
    let scope = Scope { prefix: prefix.to_string(), args: Some(map), ops: f.nodes.iter().map(|n| (n.name.as_str(), n.op.as_str())).collect() };
    sub.inline(&f.nodes, &scope, 1)?;
    f.outs.iter().map(|o| f.ret.get(o).and_then(|r| scope.reference(r)).ok_or_else(|| Error::new(format!("{node}: {fname} does not return {o}")))).collect()
}

fn sub_flattener<'a, 'b>(flat: &Flattener<'a, 'b>) -> Flattener<'a, 'b> {
    Flattener { funcs: flat.funcs.clone(), bound: HashMap::new(), variables: flat.variables.clone(), out: Vec::new(), alias: HashMap::new() }
}

/// TF `While(vars) {cond, body}` → ONNX `Loop("", cond(vars), vars)` whose body computes
/// `body(vars)` and then `cond` of the new values.
fn lower_while(l: &mut Lower, flat: &Flattener, n: &Flat, ins: &[String], depth: usize) -> Result<()> {
    let (cond_f, body_f) = (func_attr(n.def, "cond"), func_attr(n.def, "body"));
    let vars = ins.len();
    // The first test, on the initial values, in this graph.
    let mut first = sub_flattener(flat);
    let c0 = inline_function(flat, &mut first, &cond_f, ins, &format!("{}/cond0/", n.name), &n.name)?;
    let c0_name = format!("{}/cond0", n.name);
    let outs0 = [Port { value: c0.first().cloned().unwrap_or_default(), name: c0_name.clone(), shape: vec![] }];
    let g0 = lower_in(&first, &[], &outs0, l.source, l.tables, &mut l.count, Some((&l.shapes, &l.consts)), depth + 1)?;
    for node in g0.get("nodes").and_then(Json::as_array).unwrap_or(&[]) {
        l.nodes.push(node.clone());
    }
    // The body subgraph: (iteration, condition, vars...) -> (condition, vars...).
    let arg = |k: usize| format!("{}/body/arg{k}", n.name);
    let args: Vec<String> = (0..vars).map(|k| format!("{}:0", arg(k))).collect();
    let mut sub = sub_flattener(flat);
    let next = inline_function(flat, &mut sub, &body_f, &args, &format!("{}/body/", n.name), &n.name)?;
    let test = inline_function(flat, &mut sub, &cond_f, &next, &format!("{}/cond/", n.name), &n.name)?;
    let mut ports_in = vec![Port { value: format!("{}/iter:0", n.name), name: format!("{}/iter", n.name), shape: vec![] }, Port { value: format!("{}/cond_in:0", n.name), name: format!("{}/cond_in", n.name), shape: vec![] }];
    let mut seed = l.shapes.clone();
    for (k, x) in ins.iter().enumerate() {
        let shape = l.shapes.get(x).cloned().unwrap_or_default();
        ports_in.push(Port { value: args[k].clone(), name: arg(k), shape: shape.clone() });
        seed.insert(args[k].clone(), shape);
    }
    let mut ports_out = vec![Port { value: test.first().cloned().unwrap_or_default(), name: format!("{}/body/cond_out", n.name), shape: vec![] }];
    for (k, v) in next.iter().enumerate() {
        ports_out.push(Port { value: v.clone(), name: format!("{}/body/out{k}", n.name), shape: vec![] });
    }
    // Shapes of the loop variables seed the body, constants do not (they change per iteration).
    let none = HashMap::new();
    let mut body = lower_in(&sub, &ports_in, &ports_out, l.source, l.tables, &mut l.count, Some((&seed, &none)), depth + 1)?;
    body.insert("graph", true);
    let mut inputs: Vec<&str> = vec!["", &c0_name];
    inputs.extend(ins.iter().map(String::as_str));
    let outputs: Vec<String> = (0..vars).map(|k| format!("{}:{k}", n.name)).collect();
    let outputs_ref: Vec<&str> = outputs.iter().map(String::as_str).collect();
    for (k, x) in ins.iter().enumerate() {
        if let Some(s) = l.shapes.get(x).cloned() {
            l.shapes.insert(outputs[k].clone(), s);
        }
    }
    l.node("Loop", &inputs, &outputs_ref, obj! { "body" => body });
    Ok(())
}

/// TF `If(cond, args) {then_branch, else_branch}` → ONNX `If` whose branches read the outer values.
fn lower_if(l: &mut Lower, flat: &Flattener, n: &Flat, ins: &[String], depth: usize) -> Result<()> {
    let Some((cond, args)) = ins.split_first() else { bail!("{}: an If without a condition", n.name) };
    let mut attrs = Json::object();
    let mut width = 0;
    for (key, prefix) in [("then_branch", "then"), ("else_branch", "else")] {
        let mut sub = sub_flattener(flat);
        let res = inline_function(flat, &mut sub, &func_attr(n.def, key), args, &format!("{}/{prefix}/", n.name), &n.name)?;
        width = res.len();
        let outs: Vec<Port> = res.iter().enumerate().map(|(k, v)| Port { value: v.clone(), name: format!("{}/{prefix}/out{k}", n.name), shape: vec![] }).collect();
        let mut g = lower_in(&sub, &[], &outs, l.source, l.tables, &mut l.count, Some((&l.shapes, &l.consts)), depth + 1)?;
        g.insert("graph", true);
        attrs.insert(key, g);
    }
    let outputs: Vec<String> = (0..width).map(|k| format!("{}:{k}", n.name)).collect();
    let refs: Vec<&str> = outputs.iter().map(String::as_str).collect();
    l.node("If", &[cond], &refs, attrs);
    Ok(())
}

/// Push the graph's large float constants as tensors (frozen graphs keep their weights there).
fn constants_as_tensors(flat: &mut Flattener, source: &mut MemorySource) {
    let mut seen: HashSet<String> = source.tensors.iter().map(|t| t.name.clone()).collect();
    let mut moved = Vec::new();
    for n in &flat.out {
        if n.def.op != "Const" {
            continue;
        }
        let Some(c) = n.def.attr("value").and_then(|a| a.msg(8)) else { continue };
        let code = c.uint(1) % 100;
        let shape = shape_of(c.msg(2)).unwrap_or_default();
        if !matches!(code, 1 | 2 | 14 | 19) || numel(&shape) <= 16 {
            continue;
        }
        let Ok(c) = tensor_proto(&c) else { continue };
        let name = n.name.strip_suffix("/ReadVariableOp/resource").or_else(|| n.name.strip_suffix("/resource")).unwrap_or(&n.name).to_string();
        if !seen.insert(name.clone()) {
            continue;
        }
        let (dt, storage) = dtype(c.dtype);
        let size = storage.map_or(0, |s| s.size() as u64) * numel(&c.shape);
        source.push(name.clone(), c.shape.iter().map(|&d| d.max(0) as u64).collect(), dt, size, c.values);
        moved.push((format!("{}:0", n.name), name));
    }
    let moved_set: HashSet<String> = moved.iter().map(|(v, _)| v.clone()).collect();
    flat.out.retain(|n| !moved_set.contains(&format!("{}:0", n.name)));
    for (v, t) in moved {
        flat.alias.insert(v, t);
    }
}

fn census_of(flat: &Flattener) -> Json {
    let mut counts: Vec<(String, i64)> = Vec::new();
    for n in &flat.out {
        match counts.iter_mut().find(|e| e.0 == n.def.op) {
            Some(e) => e.1 += 1,
            None => counts.push((n.def.op.clone(), 1)),
        }
    }
    Json::Object(counts.into_iter().map(|(k, v)| (k, Json::Int(v))).collect())
}

/// Resolve `HashTableV2` / `HashTable` lookup tables populated by `LookupTableImportV2` or
/// `InitializeTableFromTextFileV2` (either in the top-level graph or in inlined initializer functions).
const MAX_TF_ASSET_BYTES: u64 = 16 << 20;

/// Resolve a SavedModel lookup-table asset path strictly inside `<savedmodel_dir>/assets/`.
/// Rejects absolute paths, `..`, backslashes, drive prefixes, symlinks (at any path component),
/// special files (FIFOs/sockets/devices), and files larger than 16 MiB.
fn safe_tf_asset(base_dir: Option<&Path>, raw: &str) -> Option<PathBuf> {
    let dir = base_dir?;
    if raw.is_empty() || raw.starts_with('/') || raw.starts_with('\\') || Path::new(raw).is_absolute() {
        return None;
    }
    let rel = raw.strip_prefix("assets/").unwrap_or(raw);
    let rel_pb = crate::map::validate_rel_path(rel).ok()?;
    let assets_dir = dir.join("assets");
    let assets_meta = std::fs::symlink_metadata(&assets_dir).ok()?;
    if assets_meta.file_type().is_symlink() || !assets_meta.is_dir() {
        return None;
    }
    let assets_canon = assets_dir.canonicalize().ok()?;
    // Walk every component from `assets/` downward and reject any symlink.
    let mut cur = assets_dir.clone();
    for comp in rel_pb.components() {
        cur.push(comp);
        let m = std::fs::symlink_metadata(&cur).ok()?;
        if m.file_type().is_symlink() {
            return None;
        }
    }
    let meta = std::fs::symlink_metadata(&cur).ok()?;
    if !meta.file_type().is_file() || meta.len() > MAX_TF_ASSET_BYTES {
        return None;
    }
    let canon = cur.canonicalize().ok()?;
    if !canon.starts_with(&assets_canon) {
        return None;
    }
    Some(canon)
}

fn read_tf_asset_text(base_dir: Option<&Path>, cand: &Path) -> Option<String> {
    use std::io::Read;
    let dir = base_dir?;
    let assets_dir = dir.join("assets");
    let assets_meta = std::fs::symlink_metadata(&assets_dir).ok()?;
    if assets_meta.file_type().is_symlink() || !assets_meta.is_dir() {
        return None;
    }
    let assets_canon = assets_dir.canonicalize().ok()?;
    let meta = std::fs::symlink_metadata(cand).ok()?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() || meta.len() > MAX_TF_ASSET_BYTES {
        return None;
    }
    let canon = cand.canonicalize().ok()?;
    if !canon.starts_with(&assets_canon) {
        return None;
    }
    let f = std::fs::File::open(&canon).ok()?;
    let fmeta = f.metadata().ok()?;
    if !fmeta.file_type().is_file() || fmeta.len() > MAX_TF_ASSET_BYTES {
        return None;
    }
    let mut buf = Vec::new();
    f.take(MAX_TF_ASSET_BYTES + 1).read_to_end(&mut buf).ok()?;
    if buf.len() as u64 > MAX_TF_ASSET_BYTES {
        return None;
    }
    String::from_utf8(buf).ok()
}

fn collect_tables(flat: &Flattener, assets: &[(String, PathBuf)], base_dir: Option<&Path>) -> HashMap<String, TableEntries> {
    let mut consts: HashMap<String, Constant> = HashMap::new();
    let mut asset_paths: HashMap<String, PathBuf> = HashMap::new();
    for (tname, p) in assets {
        let norm = if tname.contains(':') { tname.clone() } else { format!("{tname}:0") };
        asset_paths.insert(norm.clone(), p.clone());
        asset_paths.insert(flat.resolve(&norm), p.clone());
    }
    let mut table_dtypes: HashMap<String, (u64, u64)> = HashMap::new();
    for n in &flat.out {
        match n.def.op.as_str() {
            "Const" => {
                if let Some(c) = n.def.attr("value").and_then(|a| a.msg(8)).and_then(|m| tensor_proto(&m).ok()) {
                    let key = format!("{}:0", n.name);
                    consts.insert(key, c);
                }
            }
            "HashTableV2" | "HashTable" | "MutableHashTableV2" | "MutableHashTable" => {
                let kd = n.def.type_attr("key_dtype");
                let vd = n.def.type_attr("value_dtype");
                table_dtypes.insert(format!("{}:0", n.name), (kd, vd));
                table_dtypes.insert(n.name.clone(), (kd, vd));
            }
            "AssignVariableOp" | "Assign" if n.inputs.len() >= 2 => {
                let dst = flat.resolve(&n.inputs[0]);
                let src = flat.resolve(&n.inputs[1]);
                if let Some(p) = asset_paths.get(&src).cloned() {
                    asset_paths.insert(dst, p);
                }
            }
            _ => {}
        }
    }
    let mut tables: HashMap<String, TableEntries> = HashMap::new();
    for n in &flat.out {
        match n.def.op.as_str() {
            "LookupTableImportV2" | "LookupTableImport" if n.inputs.len() >= 3 => {
                let th = flat.resolve(&n.inputs[0]);
                let kv = flat.resolve(&n.inputs[1]);
                let vv = flat.resolve(&n.inputs[2]);
                if let (Some(kc), Some(vc)) = (consts.get(&kv), consts.get(&vv)) {
                    let entry = TableEntries {
                        str_keys: if kc.dtype % 100 == 7 || !kc.strings.is_empty() { Some(kc.strings.clone()) } else { None },
                        num_keys: if kc.dtype % 100 != 7 && kc.strings.is_empty() { Some(kc.values.clone()) } else { None },
                        str_vals: if vc.dtype % 100 == 7 || !vc.strings.is_empty() { Some(vc.strings.clone()) } else { None },
                        num_vals: if vc.dtype % 100 != 7 && vc.strings.is_empty() { Some(vc.values.clone()) } else { None },
                    };
                    tables.insert(th.clone(), entry.clone());
                    tables.insert(th.trim_end_matches(":0").to_string(), entry);
                }
            }
            "InitializeTableFromTextFileV2" | "InitializeTableFromTextFile" if n.inputs.len() >= 2 => {
                let th = flat.resolve(&n.inputs[0]);
                let fv = flat.resolve(&n.inputs[1]);
                let path = asset_paths
                    .get(&fv)
                    .cloned()
                    .or_else(|| consts.get(&fv).and_then(|c| c.strings.first()).and_then(|s| safe_tf_asset(base_dir, s)))
                    .or_else(|| (assets.len() == 1).then(|| assets[0].1.clone()));
                let Some(path) = path else { continue };
                let Some(text) = read_tf_asset_text(base_dir, &path) else { continue };
                let key_index = n.def.int("key_index", -2);
                let val_index = n.def.int("value_index", -1);
                let delim = {
                    let d = n.def.str("delimiter");
                    if d.is_empty() { "\t".to_string() } else { d }
                };
                let vocab_size = n.def.int("vocab_size", -1);
                let offset = n.def.int("offset", 0);
                let (kd, vd) = table_dtypes.get(&th).copied().unwrap_or((7, 9));
                let key_is_str = key_index != -1 && (kd % 100 == 7);
                let val_is_str = val_index != -1 && (vd % 100 == 7);
                let mut sk = Vec::new();
                let mut nk = Vec::new();
                let mut sv = Vec::new();
                let mut nv = Vec::new();
                for (li, raw_line) in text.lines().enumerate() {
                    if vocab_size > 0 && li as i64 >= vocab_size {
                        break;
                    }
                    let line = raw_line.trim_end_matches('\r');
                    let extract = |idx: i64| -> Option<String> {
                        if idx == -2 {
                            Some(line.to_string())
                        } else if idx == -1 {
                            Some((li as i64 + offset).to_string())
                        } else {
                            line.split(&delim).nth(idx as usize).map(str::to_string)
                        }
                    };
                    let (Some(ks), Some(vs)) = (extract(key_index), extract(val_index)) else { continue };
                    if key_is_str {
                        sk.push(ks);
                    } else if let Ok(v) = ks.parse::<f32>() {
                        nk.push(v);
                    } else {
                        continue;
                    }
                    if val_is_str {
                        sv.push(vs);
                    } else if let Ok(v) = vs.parse::<f32>() {
                        nv.push(v);
                    } else {
                        if key_is_str { sk.pop(); } else { nk.pop(); }
                    }
                }
                let entry = TableEntries {
                    str_keys: key_is_str.then_some(sk),
                    num_keys: (!key_is_str).then_some(nk),
                    str_vals: val_is_str.then_some(sv),
                    num_vals: (!val_is_str).then_some(nv),
                };
                tables.insert(th.clone(), entry.clone());
                tables.insert(th.trim_end_matches(":0").to_string(), entry);
            }
            _ => {}
        }
    }
    tables
}

/// Shared by SavedModels and frozen graphs: flatten, lower, record the outcome.
#[allow(clippy::too_many_arguments)]
fn build(
    source: &mut MemorySource,
    graph: &Msg,
    bound: HashMap<String, Vec<String>>,
    variables: HashMap<String, String>,
    ports: Option<(Vec<Port>, Vec<Port>)>,
    assets: &[(String, PathBuf)],
    base_dir: Option<&Path>,
) -> Result<()> {
    let main: Vec<NodeDef> = graph.msgs(1).iter().map(NodeDef::parse).collect();
    let funcs: Vec<FuncDef> = graph.msg(2).map(|lib| lib.msgs(1).iter().map(func_def).collect()).unwrap_or_default();
    let mut flat = Flattener { funcs: funcs.iter().map(|f| (f.name.as_str(), f)).collect(), bound, variables, out: Vec::new(), alias: HashMap::new() };
    let top = Scope { prefix: String::new(), args: None, ops: HashMap::new() };
    flat.inline(&main, &top, 0)?;
    let tables = collect_tables(&flat, assets, base_dir);
    constants_as_tensors(&mut flat, source);
    source.metadata.insert("functions", funcs.len());
    source.metadata.insert("graph_nodes", main.len());
    let (inputs, outputs) = match ports {
        Some(p) => p,
        None => {
            // A frozen graph: placeholders in, unconsumed values out.
            let consumed: HashSet<&str> = main.iter().flat_map(|n| n.inputs.iter().map(|r| r.trim_start_matches('^').split(':').next().unwrap_or(""))).collect();
            let inputs: Vec<Port> = main.iter().filter(|n| n.op == "Placeholder").map(|n| Port { value: format!("{}:0", n.name), name: n.name.clone(), shape: n.attr("shape").and_then(|a| shape_of(a.msg(7))).unwrap_or_default() }).collect();
            let skip = ["Const", "NoOp", "Placeholder", "Assign", "AssignVariableOp", "SaveV2", "RestoreV2", "VarHandleOp", "VariableV2", "HashTableV2", "HashTable", "LookupTableImportV2", "LookupTableImport", "InitializeTableFromTextFileV2", "InitializeTableFromTextFile"];
            let mut outputs = Vec::new();
            for n in &main {
                if skip.contains(&n.op.as_str()) {
                    continue;
                }
                let v = format!("{}:0", n.name);
                if !consumed.contains(n.name.as_str()) {
                    outputs.push(Port { value: v, name: n.name.clone(), shape: n.output_shapes().into_iter().next().flatten().unwrap_or_default() });
                }
            }
            (inputs, outputs)
        }
    };
    // An unknown batch size runs as one example.
    let mut inputs = inputs;
    for p in &mut inputs {
        if p.shape.first() == Some(&-1) {
            p.shape[0] = 1;
        }
    }
    source.metadata.insert("inputs", inputs.iter().map(|p| obj! { "name" => p.name.clone(), "shape" => p.shape.clone() }).collect::<Vec<_>>());
    source.metadata.insert("outputs", outputs.iter().map(|p| obj! { "name" => p.name.clone(), "shape" => p.shape.clone() }).collect::<Vec<_>>());
    source.extras = obj! { "operators" => census_of(&flat) };
    if outputs.is_empty() {
        source.metadata.insert("graph_note", "the graph has no outputs to run");
        return Ok(());
    }
    match lower(&flat, &inputs, &outputs, source, &tables) {
        Ok(mut g) => {
            if let Some(c) = g.remove("census") {
                source.extras.insert("operators", c);
            }
            source.graph = Some(g);
        }
        Err(e) => source.metadata.insert("graph_note", e.0),
    }
    Ok(())
}

/// A frozen GraphDef (`.pb`).
pub fn open_graph_def(path: &Path) -> Result<MemorySource> {
    let bytes = read_file(path)?;
    let name = crate::source::display_name(path);
    let graph = Msg::parse(&bytes).map_err(|e| Error::new(format!("{name} is not a TensorFlow GraphDef: {e}")))?;
    if graph.msgs(1).is_empty() {
        bail!("{name} has no graph nodes (not a TensorFlow GraphDef?)");
    }
    let mut source = MemorySource::new(path, "tf_graphdef");
    source.metadata = obj! { "opsets" => obj! { "ai.onnx" => 17 } };
    if let Some(v) = graph.msg(4) {
        source.metadata.insert("producer", v.int(1));
    }
    build(&mut source, &graph, HashMap::new(), HashMap::new(), None, &[], None)?;
    Ok(source)
}

/// The SavedModel folder for a path (the folder itself or its `saved_model.pb`).
pub fn saved_model_dir(path: &Path) -> Option<PathBuf> {
    if path.is_dir() && (path.join("saved_model.pb").is_file() || path.join("saved_model.pbtxt").is_file()) {
        return Some(path.to_path_buf());
    }
    if path.file_name().is_some_and(|n| n == "saved_model.pb") {
        return path.parent().map(Path::to_path_buf);
    }
    None
}

/// A SavedModel folder: signatures, variables, the serving graph.
pub fn open_saved_model(path: &Path) -> Result<MemorySource> {
    let Some(dir) = saved_model_dir(path) else { bail!("{} is not a SavedModel folder", path.display()) };
    let pb = dir.join("saved_model.pb");
    let bytes = if pb.is_file() {
        read_file(&pb)?
    } else {
        // A text SavedModel: parse the text format and encode it as the binary message.
        let text = crate::codec::textproto::parse(&read_file(&dir.join("saved_model.pbtxt"))?).map_err(|e| Error::new(format!("saved_model.pbtxt: {e}")))?;
        crate::codec::textproto::encode(&text, pbtxt::SAVED_MODEL)
    };
    let sm = Msg::parse(&bytes).map_err(|e| Error::new(format!("saved_model.pb is not a SavedModel: {e}")))?;
    let metas = sm.msgs(2);
    // Prefer the "serve" meta graph.
    let meta = metas.iter().find(|m| m.msg(1).is_some_and(|i| i.strings(4).iter().any(|t| t == "serve"))).or(metas.first()).cloned().ok_or_else(|| Error::new("the SavedModel has no meta graph"))?;
    let info = meta.msg(1).unwrap_or_default();
    let mut source = MemorySource::new(path, "tf_savedmodel");
    source.metadata = obj! {
        "opsets" => obj! { "ai.onnx" => 17 },
        "saved_model_schema_version" => sm.int(1),
        "meta_graphs" => metas.len(),
        "tags" => info.strings(4),
        "tensorflow_version" => info.string(5),
    };
    // Variables: the checkpoint, named after the object graph's variables.
    let index = dir.join("variables").join("variables.index");
    let mut bundle = if index.is_file() { Some(read_bundle(&index)?) } else { None };
    let objects = meta.msg(7).unwrap_or_default();
    let nodes = objects.msgs(1);
    let object_graph = bundle.as_mut().and_then(|b| b.object_graph.take()).unwrap_or_default();
    let tracked: Vec<Msg> = Msg::lenient(&object_graph).msgs(1);
    let key_of_node = |i: usize| -> Option<String> {
        tracked.get(i)?.msgs(2).into_iter().find(|a| a.string(1) == "VARIABLE_VALUE").map(|a| a.string(3))
    };
    // Checkpoint key -> tensor name; duplicates (same variable saved twice) share one tensor.
    let mut key_name: HashMap<String, String> = HashMap::new();
    let mut by_name: HashMap<String, (Vec<i64>, String)> = HashMap::new();
    let mut variables = HashMap::new();
    if let Some(bundle) = bundle {
        let mut pretty: HashMap<String, String> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            if let (Some(v), Some(k)) = (n.msg(7), key_of_node(i)) {
                let name = v.string(6);
                if !name.is_empty() {
                    pretty.insert(k, name);
                }
            }
        }
        let mut dropped = 0;
        for t in bundle.tensors {
            let name = pretty.get(&t.key).cloned().unwrap_or_else(|| pretty_key(&t.key));
            match by_name.get(&name) {
                Some((shape, existing)) if *shape == t.shape => {
                    key_name.insert(t.key.clone(), existing.clone());
                    dropped += 1;
                    continue;
                }
                Some(_) => {
                    let unique = format!("{name} ({})", pretty_key(&t.key));
                    key_name.insert(t.key.clone(), unique.clone());
                    variables.insert(t.key.clone(), unique.clone());
                    push_bundle(&mut source, t, &unique);
                    continue;
                }
                None => {}
            }
            by_name.insert(name.clone(), (t.shape.clone(), name.clone()));
            key_name.insert(t.key.clone(), name.clone());
            variables.insert(t.key.clone(), name.clone());
            variables.insert(name.clone(), name.clone());
            push_bundle(&mut source, t, &name);
        }
        if dropped > 0 {
            source.metadata.insert("duplicate_variables", dropped);
        }
    }
    // Concrete functions' captured inputs -> tensors.
    let mut bound = HashMap::new();
    for (fname, cf) in objects.map(2) {
        let ids = cf.ints(2);
        let names: Vec<String> = ids.iter().map(|&i| usize::try_from(i).ok().and_then(key_of_node).and_then(|k| key_name.get(&k).cloned()).unwrap_or_default()).collect();
        if !names.is_empty() && names.iter().all(|n| !n.is_empty()) {
            bound.insert(fname, names);
        }
    }
    // Signatures: serving_default first.
    let mut sigs = meta.map(5);
    sigs.retain(|(k, _)| !k.starts_with("__"));
    sigs.sort_by_key(|(k, _)| (k != "serving_default", k.clone()));
    source.metadata.insert("signatures", sigs.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>());
    let ports = sigs.first().map(|(_, s)| {
        let side = |n: u32| -> Vec<Port> {
            let mut v: Vec<Port> = s.map(n).into_iter().map(|(key, t)| {
                let raw = t.string(1);
                let value = match raw.rsplit_once(':') {
                    Some((a, b)) if b.parse::<usize>().is_ok() => format!("{a}:{b}"),
                    _ => format!("{raw}:0"),
                };
                Port { value, name: key, shape: shape_of(t.msg(3)).unwrap_or_default() }
            }).collect();
            v.sort_by(|a, b| a.name.cmp(&b.name));
            v
        };
        (side(1), side(2))
    });
    let assets: Vec<(String, PathBuf)> = meta
        .msgs(6)
        .into_iter()
        .filter_map(|a| {
            let tname = a.msg(1).map(|ti| ti.string(1)).unwrap_or_default();
            let fname = a.string(2);
            safe_tf_asset(Some(&dir), &fname).map(|p| (tname, p))
        })
        .collect();
    let graph = meta.msg(2).unwrap_or_default();
    build(&mut source, &graph, bound, variables, ports, &assets, Some(&dir))?;
    Ok(source)
}

/// Field tables for text SavedModels (tensorflow/core/framework/*.proto, core/protobuf/*.proto):
/// the parts this reader uses.
mod pbtxt {
    use crate::codec::textproto::{f, Field, Kind};

    const DT: &[(&str, i64)] = &[
        ("DT_INVALID", 0), ("DT_FLOAT", 1), ("DT_DOUBLE", 2), ("DT_INT32", 3), ("DT_UINT8", 4), ("DT_INT16", 5), ("DT_INT8", 6), ("DT_STRING", 7), ("DT_COMPLEX64", 8), ("DT_INT64", 9),
        ("DT_BOOL", 10), ("DT_QINT8", 11), ("DT_QUINT8", 12), ("DT_QINT32", 13), ("DT_BFLOAT16", 14), ("DT_QINT16", 15), ("DT_QUINT16", 16), ("DT_UINT16", 17), ("DT_COMPLEX128", 18),
        ("DT_HALF", 19), ("DT_RESOURCE", 20), ("DT_VARIANT", 21), ("DT_UINT32", 22), ("DT_UINT64", 23), ("DT_FLOAT8_E5M2", 24), ("DT_FLOAT8_E4M3FN", 25), ("DT_INT4", 29), ("DT_UINT4", 30),
        ("DT_FLOAT_REF", 101), ("DT_DOUBLE_REF", 102), ("DT_INT32_REF", 103), ("DT_INT64_REF", 109), ("DT_RESOURCE_REF", 120),
    ];
    const DIM: &[Field] = &[f("size", 1, Kind::Int), f("name", 2, Kind::Bytes)];
    const SHAPE: &[Field] = &[f("dim", 2, Kind::Msg(DIM)), f("unknown_rank", 3, Kind::Bool)];
    const TENSOR: &[Field] = &[
        f("dtype", 1, Kind::Enum(DT)), f("tensor_shape", 2, Kind::Msg(SHAPE)), f("version_number", 3, Kind::Int), f("tensor_content", 4, Kind::Bytes), f("half_val", 13, Kind::Int),
        f("float_val", 5, Kind::Float), f("double_val", 6, Kind::Double), f("int_val", 7, Kind::Int), f("string_val", 8, Kind::Bytes), f("int64_val", 10, Kind::Int), f("bool_val", 11, Kind::Bool),
        f("uint32_val", 16, Kind::Int), f("uint64_val", 17, Kind::Int),
    ];
    /// A function reference's own attrs (one level: no nested functions).
    const INNER_ATTR: &[Field] = &[f("s", 2, Kind::Bytes), f("i", 3, Kind::Int), f("f", 4, Kind::Float), f("b", 5, Kind::Bool), f("type", 6, Kind::Enum(DT)), f("shape", 7, Kind::Msg(SHAPE))];
    const NAME_ATTR: &[Field] = &[f("name", 1, Kind::Bytes), f("attr", 2, Kind::Map(&Kind::Bytes, &Kind::Msg(INNER_ATTR)))];
    const LIST: &[Field] = &[
        f("s", 2, Kind::Bytes), f("i", 3, Kind::Int), f("f", 4, Kind::Float), f("b", 5, Kind::Bool), f("type", 6, Kind::Enum(DT)), f("shape", 7, Kind::Msg(SHAPE)), f("tensor", 8, Kind::Msg(TENSOR)),
        f("func", 9, Kind::Msg(NAME_ATTR)),
    ];
    const ATTR: &[Field] = &[
        f("list", 1, Kind::Msg(LIST)), f("s", 2, Kind::Bytes), f("i", 3, Kind::Int), f("f", 4, Kind::Float), f("b", 5, Kind::Bool), f("type", 6, Kind::Enum(DT)), f("shape", 7, Kind::Msg(SHAPE)),
        f("tensor", 8, Kind::Msg(TENSOR)), f("placeholder", 9, Kind::Bytes), f("func", 10, Kind::Msg(NAME_ATTR)),
    ];
    const NODE: &[Field] = &[f("name", 1, Kind::Bytes), f("op", 2, Kind::Bytes), f("input", 3, Kind::Bytes), f("device", 4, Kind::Bytes), f("attr", 5, Kind::Map(&Kind::Bytes, &Kind::Msg(ATTR)))];
    const ARG: &[Field] = &[f("name", 1, Kind::Bytes), f("description", 2, Kind::Bytes), f("type", 3, Kind::Enum(DT)), f("type_attr", 4, Kind::Bytes), f("number_attr", 5, Kind::Bytes), f("type_list_attr", 6, Kind::Bytes), f("is_ref", 16, Kind::Bool)];
    const ATTR_DEF: &[Field] = &[f("name", 1, Kind::Bytes), f("type", 2, Kind::Bytes), f("default_value", 3, Kind::Msg(ATTR))];
    const OP_DEF: &[Field] = &[f("name", 1, Kind::Bytes), f("input_arg", 2, Kind::Msg(ARG)), f("output_arg", 3, Kind::Msg(ARG)), f("attr", 4, Kind::Msg(ATTR_DEF)), f("control_output", 20, Kind::Bytes)];
    const FUNCTION: &[Field] = &[
        f("signature", 1, Kind::Msg(OP_DEF)), f("attr", 5, Kind::Map(&Kind::Bytes, &Kind::Msg(ATTR))), f("node_def", 3, Kind::Msg(NODE)), f("ret", 4, Kind::Map(&Kind::Bytes, &Kind::Bytes)),
        f("control_ret", 6, Kind::Map(&Kind::Bytes, &Kind::Bytes)),
    ];
    const LIBRARY: &[Field] = &[f("function", 1, Kind::Msg(FUNCTION))];
    const VERSIONS: &[Field] = &[f("producer", 1, Kind::Int), f("min_consumer", 2, Kind::Int)];
    const GRAPH: &[Field] = &[f("node", 1, Kind::Msg(NODE)), f("library", 2, Kind::Msg(LIBRARY)), f("version", 3, Kind::Int), f("versions", 4, Kind::Msg(VERSIONS))];
    const TENSOR_INFO: &[Field] = &[f("name", 1, Kind::Bytes), f("dtype", 2, Kind::Enum(DT)), f("tensor_shape", 3, Kind::Msg(SHAPE))];
    const SIGNATURE: &[Field] = &[f("inputs", 1, Kind::Map(&Kind::Bytes, &Kind::Msg(TENSOR_INFO))), f("outputs", 2, Kind::Map(&Kind::Bytes, &Kind::Msg(TENSOR_INFO))), f("method_name", 3, Kind::Bytes)];
    const META_INFO: &[Field] = &[f("meta_graph_version", 1, Kind::Bytes), f("tags", 4, Kind::Bytes), f("tensorflow_version", 5, Kind::Bytes), f("tensorflow_git_version", 6, Kind::Bytes)];
    const SAVED_VARIABLE: &[Field] = &[f("dtype", 1, Kind::Enum(DT)), f("shape", 2, Kind::Msg(SHAPE)), f("trainable", 3, Kind::Bool), f("name", 6, Kind::Bytes), f("device", 7, Kind::Bytes)];
    const OBJECT_REF: &[Field] = &[f("node_id", 1, Kind::Int), f("local_name", 2, Kind::Bytes)];
    const SAVED_FUNCTION: &[Field] = &[f("concrete_functions", 1, Kind::Bytes)];
    const BARE_FUNCTION: &[Field] = &[f("concrete_function_name", 1, Kind::Bytes), f("argument_keywords", 2, Kind::Bytes), f("allowed_positional_arguments", 3, Kind::Int)];
    const USER_OBJECT: &[Field] = &[f("identifier", 1, Kind::Bytes)];
    const SAVED_OBJECT: &[Field] = &[
        f("children", 1, Kind::Msg(OBJECT_REF)), f("user_object", 4, Kind::Msg(USER_OBJECT)), f("function", 6, Kind::Msg(SAVED_FUNCTION)), f("variable", 7, Kind::Msg(SAVED_VARIABLE)),
        f("bare_concrete_function", 8, Kind::Msg(BARE_FUNCTION)),
    ];
    const CONCRETE: &[Field] = &[f("bound_inputs", 2, Kind::Int)];
    const OBJECT_GRAPH: &[Field] = &[f("nodes", 1, Kind::Msg(SAVED_OBJECT)), f("concrete_functions", 2, Kind::Map(&Kind::Bytes, &Kind::Msg(CONCRETE)))];
    const ASSET_FILE_DEF: &[Field] = &[f("tensor_info", 1, Kind::Msg(TENSOR_INFO)), f("filename", 2, Kind::Bytes)];
    const META_GRAPH: &[Field] = &[
        f("meta_info_def", 1, Kind::Msg(META_INFO)), f("graph_def", 2, Kind::Msg(GRAPH)), f("signature_def", 5, Kind::Map(&Kind::Bytes, &Kind::Msg(SIGNATURE))), f("asset_file_def", 6, Kind::Msg(ASSET_FILE_DEF)), f("object_graph_def", 7, Kind::Msg(OBJECT_GRAPH)),
    ];
    pub const SAVED_MODEL: &[Field] = &[f("saved_model_schema_version", 1, Kind::Int), f("meta_graphs", 2, Kind::Msg(META_GRAPH))];
}
