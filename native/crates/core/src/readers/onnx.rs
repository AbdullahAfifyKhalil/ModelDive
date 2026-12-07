//! ONNX: weights are the graph's initializers, and the graph itself is summarised.
//!
//! ONNX files are protocol buffers; this module decodes the wire format directly. Tensor bytes are
//! not kept: their positions are recorded and read from the file when asked for.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::common::sibling_config;
use crate::blob::Blob;
use crate::source::check_range;
use crate::{bail, obj, Error, Json, Result, Source, Storage, TensorInfo};

const MAX_FILE: u64 = 4 << 30;

/// One field of a protocol buffer message.
#[derive(Clone, Copy)]
enum Field<'a> {
    Varint(u64),
    Fixed64(u64),
    Fixed32(u32),
    /// Bytes, and where they start in the whole file.
    Bytes(&'a [u8], usize),
}

struct Message<'a> {
    bytes: &'a [u8],
    /// Offset of `bytes[0]` within the file.
    base: usize,
}

impl<'a> Message<'a> {
    fn fields(&self) -> Result<Vec<(u32, Field<'a>)>> {
        let mut out = Vec::new();
        let mut pos = 0;
        let b = self.bytes;
        while pos < b.len() {
            let key = varint(b, &mut pos)?;
            let number = (key >> 3) as u32;
            let field = match key & 7 {
                0 => Field::Varint(varint(b, &mut pos)?),
                1 => {
                    let end = pos.checked_add(8).ok_or_else(truncated)?;
                    let raw = b.get(pos..end).ok_or_else(truncated)?;
                    pos = end;
                    Field::Fixed64(u64::from_le_bytes(raw.try_into().unwrap()))
                }
                5 => {
                    let end = pos.checked_add(4).ok_or_else(truncated)?;
                    let raw = b.get(pos..end).ok_or_else(truncated)?;
                    pos = end;
                    Field::Fixed32(u32::from_le_bytes(raw.try_into().unwrap()))
                }
                2 => {
                    let len = usize::try_from(varint(b, &mut pos)?).map_err(|_| truncated())?;
                    let end = pos.checked_add(len).ok_or_else(truncated)?;
                    let raw = b.get(pos..end).ok_or_else(truncated)?;
                    let at = self.base.checked_add(pos).ok_or_else(truncated)?;
                    pos = end;
                    Field::Bytes(raw, at)
                }
                other => bail!("The ONNX file uses protobuf wire type {other}, which is not supported"),
            };
            out.push((number, field));
        }
        Ok(out)
    }
}

fn truncated() -> Error {
    Error::new("The ONNX file is truncated")
}

fn varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*pos).ok_or_else(truncated)?;
        *pos += 1;
        value |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    bail!("The ONNX file has a malformed number")
}

fn text(field: Field) -> String {
    match field {
        Field::Bytes(raw, _) => String::from_utf8_lossy(raw).into_owned(),
        _ => String::new(),
    }
}

fn sub(field: Field) -> Option<Message> {
    match field {
        Field::Bytes(bytes, base) => Some(Message { bytes, base }),
        _ => None,
    }
}

/// Repeated int64 values, packed or not.
fn ints(fields: &[(u32, Field)], number: u32) -> Result<Vec<i64>> {
    let mut out = Vec::new();
    for (n, f) in fields {
        if *n != number {
            continue;
        }
        match f {
            Field::Varint(v) => out.push(*v as i64),
            Field::Bytes(raw, _) => {
                let mut pos = 0;
                while pos < raw.len() {
                    out.push(varint(raw, &mut pos)? as i64);
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

fn storage(data_type: i64) -> Option<Storage> {
    Some(match data_type {
        1 => Storage::F32,
        2 => Storage::U8,
        3 => Storage::I8,
        4 => Storage::U16,
        5 => Storage::I16,
        6 => Storage::I32,
        7 => Storage::I64,
        9 => Storage::Bool,
        10 => Storage::F16,
        11 => Storage::F64,
        12 => Storage::U32,
        13 => Storage::U64,
        14 => Storage::C64,
        15 => Storage::C128,
        16 => Storage::BF16,
        17 => Storage::F8E4M3,
        18 => Storage::F8E4M3FNUZ,
        19 => Storage::F8E5M2,
        20 => Storage::F8E5M2FNUZ,
        24 => Storage::F8E8M0,
        _ => return None,
    })
}

fn data_type_name(data_type: i64) -> String {
    match data_type {
        8 => "string".into(),
        21 => "uint4".into(),
        22 => "int4".into(),
        23 => "float4e2m1".into(),
        25 => "uint2".into(),
        26 => "int2".into(),
        other => storage(other).map_or_else(|| format!("type{other}"), |s| s.name().to_string()),
    }
}

/// Bits per element for packed sub-byte ONNX opset 20–29 dtypes (UINT4, INT4, FLOAT4E2M1, UINT2, INT2).
fn subbyte_bits(data_type: i64) -> Option<u64> {
    match data_type {
        21..=23 => Some(4),
        25 | 26 => Some(2),
        _ => None,
    }
}

fn decode_subbyte(data_type: i64, raw: &[u8], numel: usize) -> Vec<f32> {
    match data_type {
        21 => crate::dtype::decode_int4_packed(raw, numel, false),
        22 => crate::dtype::decode_int4_packed(raw, numel, true),
        23 => {
            let mut out = Vec::with_capacity(numel);
            crate::dtype::decode_f4_packed(raw, 0, numel, &mut out);
            out
        }
        25 => crate::dtype::decode_uint2_packed(raw, numel),
        26 => crate::dtype::decode_int2_packed(raw, numel),
        _ => Vec::new(),
    }
}

/// Where a tensor's values live.
enum Data {
    /// Raw little-endian bytes in this file.
    Raw { offset: u64 },
    /// Raw little-endian bytes decoded from an in-memory buffer (e.g. text-format `.onnxtxt`).
    Inline(Vec<u8>),
    /// Raw bytes in a file beside this one.
    External { file: PathBuf, offset: u64 },
    /// Values stored as a typed protobuf list, decoded at open.
    Decoded(Vec<f32>),
    Missing,
}

pub struct OnnxSource {
    path: PathBuf,
    blob: Blob,
    tensors: Vec<TensorInfo>,
    data: Vec<(Storage, Data)>,
    metadata: Json,
    extras: Json,
    graph: Json,
    config: Json,
}

fn dims_of(value_info: &Message) -> Result<Vec<Json>> {
    // ValueInfoProto.type(2) -> TypeProto.tensor_type(1) -> shape(2) -> dim(1)*
    let mut dims = Vec::new();
    for (n, f) in value_info.fields()? {
        if n != 2 {
            continue;
        }
        for (n, f) in sub(f).map(|m| m.fields()).transpose()?.unwrap_or_default() {
            if n != 1 {
                continue;
            }
            for (n, f) in sub(f).map(|m| m.fields()).transpose()?.unwrap_or_default() {
                if n != 2 {
                    continue;
                }
                for (n, f) in sub(f).map(|m| m.fields()).transpose()?.unwrap_or_default() {
                    if n != 1 {
                        continue;
                    }
                    let mut dim = Json::Str("?".into());
                    for (n, f) in sub(f).map(|m| m.fields()).transpose()?.unwrap_or_default() {
                        match (n, f) {
                            (1, Field::Varint(v)) => dim = Json::Int(v as i64),
                            (2, f) => {
                                let t = text(f);
                                if !t.is_empty() {
                                    dim = Json::Str(t);
                                }
                            }
                            _ => {}
                        }
                    }
                    dims.push(dim);
                }
            }
        }
    }
    Ok(dims)
}

fn value_info(field: Field) -> Result<(String, Json)> {
    let m = sub(field).ok_or_else(truncated)?;
    let name = m.fields()?.into_iter().find(|(n, _)| *n == 1).map(|(_, f)| text(f)).unwrap_or_default();
    Ok((name, Json::Array(dims_of(&m)?)))
}

fn attribute(field: Field, depth: usize) -> Result<(String, Json)> {
    if depth > 32 {
        bail!("The ONNX file has nested subgraphs deeper than 32 levels");
    }
    let m = sub(field).ok_or_else(truncated)?;
    let fields = m.fields()?;
    let mut name = String::new();
    let mut kind = 0u64;
    for (n, f) in &fields {
        match (n, f) {
            (1, f) => name = text(*f),
            (20, Field::Varint(v)) => kind = *v,
            _ => {}
        }
    }
    let first = |number: u32| fields.iter().find(|(n, _)| *n == number).map(|(_, f)| *f);
    let value = match kind {
        1 => first(2).map_or(Json::Null, |f| match f {
            Field::Fixed32(v) => Json::Float(f32::from_bits(v) as f64),
            _ => Json::Null,
        }),
        2 => first(3).map_or(Json::Null, |f| match f {
            Field::Varint(v) => Json::Int(v as i64),
            _ => Json::Null,
        }),
        3 => first(4).map_or(Json::Null, |f| Json::Str(text(f))),
        4 | 11 => match first(5).and_then(sub) {
            // Small tensors (Constant nodes) keep their values, so the graph can be run.
            Some(t) => tensor_json(&t, 1 << 20)?,
            None => Json::Null,
        },
        // Subgraphs (If branches, Loop and Scan bodies) are kept whole, so they can be run.
        5 => match first(6) {
            Some(f) => subgraph(f, depth + 1)?,
            None => Json::Null,
        },
        10 => Json::Array(fields.iter().filter(|(n, _)| *n == 11).map(|(_, f)| subgraph(*f, depth + 1)).collect::<Result<_>>()?),
        6 => {
            let mut values = Vec::new();
            for (n, f) in &fields {
                match (n, f) {
                    (7, Field::Fixed32(v)) => values.push(Json::Float(f32::from_bits(*v) as f64)),
                    (7, Field::Bytes(raw, _)) => {
                        values.extend(raw.chunks_exact(4).map(|c| Json::Float(f32::from_le_bytes(c.try_into().unwrap()) as f64)))
                    }
                    _ => {}
                }
            }
            Json::Array(values)
        }
        7 => Json::Array(ints(&fields, 8)?.into_iter().map(Json::Int).collect()),
        8 => Json::Array(fields.iter().filter(|(n, _)| *n == 9).map(|(_, f)| Json::Str(text(*f))).collect()),
        _ => Json::Null,
    };
    Ok((name, value))
}

/// A tensor message as JSON: its dims, dtype and (when it has at most `limit` values) the values.
fn tensor_json(t: &Message, limit: i64) -> Result<Json> {
    let f = t.fields()?;
    let dims = ints(&f, 1)?;
    let data_type = f.iter().find_map(|(n, v)| match (n, v) { (2, Field::Varint(d)) => Some(*d as i64), _ => None }).unwrap_or(1);
    let name = f.iter().find(|(n, _)| *n == 8).map(|(_, v)| text(*v)).unwrap_or_default();
    let numel = dims
        .iter()
        .try_fold(1i64, |acc, &d| if d < 0 { None } else { acc.checked_mul(d) })
        .unwrap_or(limit.saturating_add(1));
    let mut values = Vec::new();
    if numel <= limit {
        if let Some(raw) = f.iter().find_map(|(n, v)| match (n, v) { (9, Field::Bytes(r, _)) => Some(*r), _ => None }) {
            if let Some(s) = storage(data_type) {
                s.decode(raw, &mut values)?;
            } else if subbyte_bits(data_type).is_some() {
                values = decode_subbyte(data_type, raw, numel.max(0) as usize);
            }
        } else {
            values = typed_values(&f, data_type)?;
        }
    }
    let mut out = obj! {
        "name" => name,
        "tensor" => Json::Array(dims.iter().map(|&d| Json::Int(d)).collect()),
        "dtype" => data_type_name(data_type),
        "values" => Json::Array(values.into_iter().map(|v| Json::Float(v as f64)).collect()),
    };
    // String tensors (dtype 8) keep their strings (string_data, field 6).
    if data_type == 8 && numel <= limit {
        out.insert("strings", Json::Array(f.iter().filter(|(n, _)| *n == 6).map(|(_, v)| Json::Str(text(*v))).collect()));
    }
    Ok(out)
}

/// A NodeProto as JSON: name, op, domain, inputs, outputs and attributes.
fn node_json(field: Field, depth: usize) -> Result<Json> {
    if depth > 32 {
        bail!("The ONNX file has nested subgraphs deeper than 32 levels");
    }
    let node = sub(field).ok_or_else(truncated)?;
    let mut entry = obj! { "name" => "", "op" => "", "inputs" => Json::Array(vec![]), "outputs" => Json::Array(vec![]) };
    let (mut ins, mut outs, mut attrs) = (Vec::new(), Vec::new(), Json::object());
    for (n, f) in node.fields()? {
        match n {
            1 => ins.push(Json::Str(text(f))),
            2 => outs.push(Json::Str(text(f))),
            3 => entry.insert("name", text(f)),
            4 => entry.insert("op", text(f)),
            7 => entry.insert("domain", text(f)),
            5 => {
                let (k, v) = attribute(f, depth)?;
                attrs.insert(k, v);
            }
            _ => {}
        }
    }
    entry.insert("inputs", Json::Array(ins));
    entry.insert("outputs", Json::Array(outs));
    entry.insert("attrs", attrs);
    Ok(entry)
}

/// A GraphProto held in an attribute: its nodes, inputs, outputs and initializers (with values).
fn subgraph(field: Field, depth: usize) -> Result<Json> {
    if depth > 32 {
        bail!("The ONNX file has nested subgraphs deeper than 32 levels");
    }
    let g = sub(field).ok_or_else(truncated)?;
    let (mut nodes, mut inputs, mut outputs, mut inits) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (n, f) in g.fields()? {
        match n {
            1 => nodes.push(node_json(f, depth)?),
            5 => inits.push(tensor_json(&sub(f).ok_or_else(truncated)?, 1 << 26)?),
            11 | 12 => {
                let (name, dims) = value_info(f)?;
                let entry = obj! { "name" => name, "shape" => dims };
                if n == 11 { inputs.push(entry) } else { outputs.push(entry) }
            }
            _ => {}
        }
    }
    Ok(obj! { "graph" => true, "nodes" => Json::Array(nodes), "inputs" => Json::Array(inputs), "outputs" => Json::Array(outputs), "initializers" => Json::Array(inits) })
}

/// Whether `head` looks like ONNX text format (protobuf text format `.onnxtxt`/`.textproto`,
/// or ONNX's textual syntax `< ir_version: ... > graph (...) => (...) { ... }`).
pub fn sniff_text(head: &[u8], ext: &str) -> bool {
    if head.is_empty() || head.contains(&0) {
        return false;
    }
    let Ok(s) = std::str::from_utf8(head) else { return false };
    let t = skip_ws_comments(s);
    if t.is_empty() {
        return false;
    }
    if ext == "onnxtxt" {
        return true;
    }
    let has_ir = t.contains("ir_version:") || t.contains("ir_version :");
    let has_opset = t.contains("opset_import");
    let has_graph = t.contains("graph {") || t.contains("graph{") || t.contains("graph <") || t.contains("graph:");
    let has_op_type = t.contains("op_type:");
    if t.starts_with('<') && (has_ir || has_opset) {
        return true;
    }
    (has_ir && (has_graph || has_opset)) || (has_graph && has_op_type)
}

fn skip_ws_comments(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix('#') {
            s = rest.split_once('\n').map_or("", |(_, tail)| tail);
        } else if let Some(rest) = s.strip_prefix("//") {
            s = rest.split_once('\n').map_or("", |(_, tail)| tail);
        } else {
            return s;
        }
    }
}

fn is_dsl_text(bytes: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(bytes) else { return false };
    let t = skip_ws_comments(s);
    if t.starts_with('<') {
        return true;
    }
    // Headerless ONNX DSL: `graph_name (inputs) => (outputs) { ... }`
    let first_line = t.lines().next().unwrap_or("");
    first_line.contains("=>") && first_line.contains('(')
}

impl OnnxSource {
    pub fn open(path: &Path) -> Result<OnnxSource> {
        let blob = Blob::open(path)?;
        let name = blob.name();
        if blob.len() > MAX_FILE {
            bail!("{name} is larger than an ONNX file can be");
        }
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        // Memory-map local binary `.onnx` files to avoid copying multi-GB weights into heap RAM.
        let mut owned_bytes: Vec<u8> = Vec::new();
        let mut mapped_file: Option<std::sync::Arc<crate::map::Mapping>> = None;
        let from_text: bool;
        if blob.is_remote() && blob.len() > 2 << 20 && ext != "onnxtxt" && ext != "textproto" {
            owned_bytes = super::onnx_skim::skeleton(&blob, &name)?;
            from_text = false;
        } else if !blob.is_remote() && ext != "onnxtxt" && ext != "textproto" {
            if let Ok(map) = crate::map::Mapping::open(path) {
                let head = &map.bytes()[..map.bytes().len().min(4096)];
                if sniff_text(head, &ext) {
                    from_text = true;
                    owned_bytes = if is_dsl_text(map.bytes()) {
                        parse_onnx_dsl(map.bytes()).map_err(|e| Error::new(format!("Could not parse {name}: {e}")))?
                    } else {
                        let tm = crate::codec::textproto::parse(map.bytes()).map_err(|e| Error::new(format!("Could not parse {name}: {e}")))?;
                        encode_textproto_model(&tm)
                    };
                } else {
                    from_text = false;
                    mapped_file = Some(map);
                }
            } else {
                let raw_bytes = blob.read(0, blob.len() as usize)?;
                let head = &raw_bytes[..raw_bytes.len().min(4096)];
                from_text = sniff_text(head, &ext);
                owned_bytes = if from_text {
                    if is_dsl_text(&raw_bytes) {
                        parse_onnx_dsl(&raw_bytes).map_err(|e| Error::new(format!("Could not parse {name}: {e}")))?
                    } else {
                        let tm = crate::codec::textproto::parse(&raw_bytes).map_err(|e| Error::new(format!("Could not parse {name}: {e}")))?;
                        encode_textproto_model(&tm)
                    }
                } else {
                    raw_bytes
                };
            }
        } else {
            let raw_bytes = blob.read(0, blob.len() as usize)?;
            let head = &raw_bytes[..raw_bytes.len().min(4096)];
            from_text = sniff_text(head, &ext);
            owned_bytes = if from_text {
                if is_dsl_text(&raw_bytes) {
                    parse_onnx_dsl(&raw_bytes).map_err(|e| Error::new(format!("Could not parse {name}: {e}")))?
                } else {
                    let tm = crate::codec::textproto::parse(&raw_bytes).map_err(|e| Error::new(format!("Could not parse {name}: {e}")))?;
                    encode_textproto_model(&tm)
                }
            } else {
                raw_bytes
            };
        }
        let bytes: &[u8] = match &mapped_file {
            Some(m) => m.bytes(),
            None => &owned_bytes,
        };
        let model = Message { bytes, base: 0 };
        let mut metadata = Json::object();
        let mut opsets = Json::object();
        let mut producer = (String::new(), String::new());
        let mut graph_message = None;
        let mut props = Vec::new();
        for (n, f) in model.fields().map_err(|e| Error::new(format!("Could not parse {name}: {e}")))? {
            match (n, f) {
                (1, Field::Varint(v)) => metadata.insert("ir_version", v as i64),
                (2, f) => producer.0 = text(f),
                (3, f) => producer.1 = text(f),
                (7, f) => graph_message = sub(f),
                (8, f) => {
                    let mut domain = String::new();
                    let mut version = 0i64;
                    for (n, f) in sub(f).map(|m| m.fields()).transpose()?.unwrap_or_default() {
                        match (n, f) {
                            (1, f) => domain = text(f),
                            (2, Field::Varint(v)) => version = v as i64,
                            _ => {}
                        }
                    }
                    opsets.insert(if domain.is_empty() { "ai.onnx".to_string() } else { domain }, version);
                }
                (14, f) => {
                    let entry = sub(f).map(|m| m.fields()).transpose()?.unwrap_or_default();
                    let key = entry.iter().find(|(n, _)| *n == 1).map(|(_, f)| text(*f)).unwrap_or_default();
                    let value = entry.iter().find(|(n, _)| *n == 2).map(|(_, f)| text(*f)).unwrap_or_default();
                    props.push((key, value));
                }
                _ => {}
            }
        }
        metadata.insert("producer", format!("{} {}", producer.0, producer.1).trim().to_string());
        metadata.insert("opsets", opsets);
        for (k, v) in props {
            metadata.insert(k, v);
        }
        let graph = graph_message.ok_or_else(|| Error::new(format!("{name} contains no ONNX graph")))?;

        let mut graph_name = String::new();
        let mut nodes = Vec::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut shapes = Json::object();
        let mut tensors = Vec::new();
        let mut data = Vec::new();
        let folder = path.parent().map(Path::to_path_buf).unwrap_or_default();
        for (n, f) in graph.fields()? {
            match n {
                1 => nodes.push(node_json(f, 0)?),
                2 => graph_name = text(f),
                5 => {
                    let t = sub(f).ok_or_else(truncated)?;
                    let fields = t.fields()?;
                    let dims: Vec<u64> = ints(&fields, 1)?.into_iter().map(|d| d.max(0) as u64).collect();
                    let mut data_type = 0i64;
                    let mut tensor_name = String::new();
                    let mut raw: Option<(usize, usize)> = None;
                    let mut external = false;
                    let mut ext = HashMap::new();
                    for (n, f) in &fields {
                        match (n, f) {
                            (2, Field::Varint(v)) => data_type = *v as i64,
                            (8, f) => tensor_name = text(*f),
                            (9, Field::Bytes(r, at)) => raw = Some((*at, r.len())),
                            (13, f) => {
                                let kv = sub(*f).map(|m| m.fields()).transpose()?.unwrap_or_default();
                                let k = kv.iter().find(|(n, _)| *n == 1).map(|(_, f)| text(*f)).unwrap_or_default();
                                let v = kv.iter().find(|(n, _)| *n == 2).map(|(_, f)| text(*f)).unwrap_or_default();
                                ext.insert(k, v);
                            }
                            (14, Field::Varint(1)) => external = true,
                            _ => {}
                        }
                    }
                    let numel: u64 = dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).ok_or_else(|| Error::new(format!("{name}: initializer {tensor_name} shape {dims:?} overflows")))?;
                    match storage(data_type) {
                        Some(s) => {
                            let need = numel.checked_mul(s.size() as u64).ok_or_else(|| Error::new(format!("{name}: initializer {tensor_name} size overflows")))?;
                            let place = if external {
                                let loc = ext.get("location").map(String::as_str).unwrap_or("");
                                let safe_file = crate::map::safe_rel_path(&folder, loc).ok();
                                let length = ext.get("length").and_then(|o| o.parse::<u64>().ok());
                                let offset = ext.get("offset").and_then(|o| o.parse::<u64>().ok()).unwrap_or(0);
                                if length.is_some_and(|l| l != need) {
                                    bail!("{name}: initializer {tensor_name} says its external data is {} bytes, but shape {dims:?} needs {need}", length.unwrap_or(0));
                                }
                                if let Some(file) = safe_file {
                                    let fits = std::fs::metadata(&file).map(|m| m.len()).ok().or_else(|| crate::remote::lookup(&file).map(|r| r.size)).is_some_and(|n| offset.checked_add(need).is_some_and(|end| end <= n));
                                    if file.is_file() && (fits || crate::remote::lookup(&file).is_some()) {
                                        Data::External { file, offset }
                                    } else {
                                        Data::Missing
                                    }
                                } else {
                                    Data::Missing
                                }
                            } else if let Some((at, len)) = raw {
                                if len as u64 != need {
                                    bail!("{name}: initializer {tensor_name} has {len} bytes for shape {dims:?}");
                                }
                                if from_text {
                                    Data::Inline(bytes[at..at + len].to_vec())
                                } else {
                                    Data::Raw { offset: at as u64 }
                                }
                            } else {
                                Data::Decoded(typed_values(&fields, data_type)?)
                            };
                            let mut info = TensorInfo::new(&tensor_name, dims, data_type_name(data_type), need);
                            if matches!(place, Data::Missing) {
                                info = info.unreadable(format!("External data for {tensor_name} not found next to {name}"));
                            }
                            tensors.push(info);
                            data.push((s, place));
                        }
                        None if subbyte_bits(data_type).is_some() => {
                            let bits = subbyte_bits(data_type).unwrap();
                            let need = numel.checked_mul(bits).map(|b| b.div_ceil(8)).ok_or_else(|| Error::new(format!("{name}: initializer {tensor_name} size overflows")))?;
                            let decoded = if let Some((at, len)) = raw {
                                if (len as u64) < need || numel > 1 << 28 {
                                    None
                                } else {
                                    Some(decode_subbyte(data_type, &bytes[at..at + len], numel as usize))
                                }
                            } else {
                                let v = typed_values(&fields, data_type)?;
                                (v.len() as u64 == numel).then_some(v)
                            };
                            match decoded {
                                Some(vals) => {
                                    tensors.push(TensorInfo::new(&tensor_name, dims, data_type_name(data_type), need));
                                    data.push((Storage::F32, Data::Decoded(vals)));
                                }
                                None => {
                                    tensors.push(
                                        TensorInfo::new(&tensor_name, dims, data_type_name(data_type), need)
                                            .unreadable(format!("Sub-byte ONNX tensor {tensor_name} ({}) data is missing or truncated", data_type_name(data_type))),
                                    );
                                    data.push((Storage::U8, Data::Missing));
                                }
                            }
                        }
                        None => {
                            tensors.push(
                                TensorInfo::new(&tensor_name, dims, data_type_name(data_type), 0)
                                    .unreadable(format!("Unsupported ONNX dtype {}", data_type_name(data_type))),
                            );
                            data.push((Storage::U8, Data::Missing));
                        }
                    }
                }
                11 => inputs.push(value_info(f)?),
                12 => outputs.push(value_info(f)?),
                13 => {
                    let (k, v) = value_info(f)?;
                    shapes.insert(k, v);
                }
                _ => {}
            }
        }
        if nodes.is_empty() && tensors.is_empty() {
            bail!("{name} contains no ONNX graph");
        }
        let weights: std::collections::HashSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
        let as_json = |list: &[(String, Json)], skip_weights: bool| -> Json {
            Json::Array(
                list.iter()
                    .filter(|(n, _)| !skip_weights || !weights.contains(n.as_str()))
                    .map(|(n, s)| obj! { "name" => n.clone(), "shape" => s.clone() })
                    .collect(),
            )
        };
        let mut census: Vec<(String, usize)> = Vec::new();
        for node in &nodes {
            let op = node.get("op").and_then(Json::as_str).unwrap_or("").to_string();
            match census.iter_mut().find(|(o, _)| *o == op) {
                Some(slot) => slot.1 += 1,
                None => census.push((op, 1)),
            }
        }
        census.sort_by_key(|a| std::cmp::Reverse(a.1));
        let extras = obj! {
            "graph" => obj! {
                "name" => graph_name,
                "nodes" => nodes.len(),
                "ops" => Json::Array(census.into_iter().map(|(op, count)| obj! { "op" => op, "count" => count }).collect()),
                "inputs" => as_json(&inputs, true),
                "outputs" => as_json(&outputs, false),
            }
        };
        let graph = obj! {
            "inputs" => as_json(&inputs, true),
            "outputs" => as_json(&outputs, false),
            "nodes" => Json::Array(nodes),
            "shapes" => shapes,
        };
        drop(owned_bytes);
        drop(mapped_file);
        Ok(OnnxSource { config: sibling_config(path), path: path.to_path_buf(), blob, tensors, data, metadata, extras, graph })
    }
}

/// Values kept in ONNX's typed lists rather than as raw bytes.
fn typed_values(fields: &[(u32, Field)], data_type: i64) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    match data_type {
        1 => {
            for (n, f) in fields {
                match (n, f) {
                    (4, Field::Fixed32(v)) => out.push(f32::from_bits(*v)),
                    (4, Field::Bytes(raw, _)) => out.extend(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))),
                    _ => {}
                }
            }
        }
        11 => {
            for (n, f) in fields {
                match (n, f) {
                    (10, Field::Fixed64(v)) => out.push(f64::from_bits(*v) as f32),
                    (10, Field::Bytes(raw, _)) => out.extend(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)),
                    _ => {}
                }
            }
        }
        7 => out.extend(ints(fields, 7)?.into_iter().map(|v| v as f32)),
        13 | 12 => out.extend(ints(fields, 11)?.into_iter().map(|v| v as u64 as f32)),
        10 | 16 => {
            // Half floats are stored as their bits in int32_data.
            let decode = if data_type == 10 { crate::dtype::f16_to_f32 } else { crate::dtype::bf16_to_f32 };
            out.extend(ints(fields, 5)?.into_iter().map(|v| decode(v as u16)));
        }
        17 => out.extend(ints(fields, 5)?.into_iter().map(|v| crate::dtype::f8e4m3_to_f32(v as u8))),
        18 => out.extend(ints(fields, 5)?.into_iter().map(|v| crate::dtype::f8e4m3fnuz_to_f32(v as u8))),
        19 => out.extend(ints(fields, 5)?.into_iter().map(|v| crate::dtype::f8e5m2_to_f32(v as u8))),
        20 => out.extend(ints(fields, 5)?.into_iter().map(|v| crate::dtype::f8e5m2fnuz_to_f32(v as u8))),
        24 => out.extend(ints(fields, 5)?.into_iter().map(|v| crate::dtype::f8e8m0_to_f32(v as u8))),
        _ => out.extend(ints(fields, 5)?.into_iter().map(|v| v as i32 as f32)),
    }
    Ok(out)
}

impl Source for OnnxSource {
    fn format(&self) -> String {
        "onnx".into()
    }
    fn path(&self) -> &Path {
        &self.path
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn metadata(&self) -> Json {
        self.metadata.clone()
    }
    fn config(&self) -> Json {
        self.config.clone()
    }
    fn extras(&self) -> Json {
        self.extras.clone()
    }
    fn graph(&self) -> Option<Json> {
        Some(self.graph.clone())
    }

    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let index = self.tensors.iter().position(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        check_range(&self.tensors[index], start, count)?;
        let (s, place) = &self.data[index];
        match place {
            Data::Raw { offset } => super::common::read_plain(&self.blob, *offset, *s, start, count),
            Data::Inline(raw) => {
                let sz = s.size();
                let from = (start as usize).saturating_mul(sz);
                let to = from.saturating_add((count as usize).saturating_mul(sz));
                let slice = raw.get(from..to).ok_or_else(|| Error::new(format!("{name} inline bytes out of bounds")))?;
                let mut out = Vec::with_capacity(count as usize);
                s.decode(slice, &mut out)?;
                Ok(out)
            }
            Data::External { file, offset } => super::common::read_plain(&Blob::open(file)?, *offset, *s, start, count),
            Data::Decoded(values) => values
                .get(start as usize..(start + count) as usize)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| Error::new(format!("{name} has fewer values than its shape says"))),
            Data::Missing => bail!("Cannot read {name}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Text-format ONNX support:
// 1) Protobuf text format (`textproto`, via `crate::codec::textproto`)
// 2) ONNX textual syntax (`onnx.printer.to_text` / `.onnxtxt`)
// Both encode into standard binary ONNX ModelProto wire bytes so the main
// reader and `engine::graph` execute them identically to `.onnx`.
// ---------------------------------------------------------------------------

fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn pb_key(out: &mut Vec<u8>, num: u32, wire: u8) {
    pb_varint(out, (u64::from(num) << 3) | u64::from(wire));
}

fn pb_int(out: &mut Vec<u8>, num: u32, v: i64) {
    pb_key(out, num, 0);
    pb_varint(out, v as u64);
}

fn pb_uint(out: &mut Vec<u8>, num: u32, v: u64) {
    pb_key(out, num, 0);
    pb_varint(out, v);
}

fn pb_f32(out: &mut Vec<u8>, num: u32, v: f32) {
    pb_key(out, num, 5);
    out.extend_from_slice(&v.to_le_bytes());
}

fn pb_f64(out: &mut Vec<u8>, num: u32, v: f64) {
    pb_key(out, num, 1);
    out.extend_from_slice(&v.to_le_bytes());
}

fn pb_bytes(out: &mut Vec<u8>, num: u32, b: &[u8]) {
    pb_key(out, num, 2);
    pb_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn onnx_dtype_from_name(s: &str) -> Option<i64> {
    Some(match s.to_ascii_uppercase().as_str() {
        "FLOAT" | "FLOAT32" => 1,
        "UINT8" => 2,
        "INT8" => 3,
        "UINT16" => 4,
        "INT16" => 5,
        "INT32" => 6,
        "INT64" => 7,
        "STRING" => 8,
        "BOOL" => 9,
        "FLOAT16" => 10,
        "DOUBLE" | "FLOAT64" => 11,
        "UINT32" => 12,
        "UINT64" => 13,
        "COMPLEX64" => 14,
        "COMPLEX128" => 15,
        "BFLOAT16" => 16,
        "FLOAT8E4M3FN" => 17,
        "FLOAT8E4M3FNUZ" => 18,
        "FLOAT8E5M2" => 19,
        "FLOAT8E5M2FNUZ" => 20,
        "UINT4" => 21,
        "INT4" => 22,
        "FLOAT4E2M1" => 23,
        "FLOAT8E8M0" => 24,
        "UINT2" => 25,
        "INT2" => 26,
        _ => return None,
    })
}

fn onnx_attr_type_from_name(s: &str) -> Option<i64> {
    Some(match s.to_ascii_uppercase().as_str() {
        "FLOAT" => 1,
        "INT" => 2,
        "STRING" => 3,
        "TENSOR" => 4,
        "GRAPH" => 5,
        "FLOATS" => 6,
        "INTS" => 7,
        "STRINGS" => 8,
        "TENSORS" => 9,
        "GRAPHS" => 10,
        "SPARSE_TENSOR" => 11,
        _ => return None,
    })
}

fn tp_parse_i64(v: &crate::codec::textproto::Value) -> Option<i64> {
    let crate::codec::textproto::Value::Token(t) = v else { return None };
    if let Ok(i) = t.parse::<i64>() {
        return Some(i);
    }
    if let Ok(u) = t.parse::<u64>() {
        return Some(u as i64);
    }
    crate::codec::textproto::parse_number(t).filter(|x| x.is_finite()).map(|x| x as i64)
}

fn tp_parse_u64(v: &crate::codec::textproto::Value) -> Option<u64> {
    let crate::codec::textproto::Value::Token(t) = v else { return None };
    if let Ok(u) = t.parse::<u64>() {
        return Some(u);
    }
    if let Ok(i) = t.parse::<i64>() {
        return Some(i as u64);
    }
    crate::codec::textproto::parse_number(t).filter(|x| x.is_finite()).map(|x| x as u64)
}

fn tp_bytes(v: &crate::codec::textproto::Value) -> Option<&[u8]> {
    match v {
        crate::codec::textproto::Value::Bytes(b) => Some(b.as_slice()),
        crate::codec::textproto::Value::Token(t) => Some(t.as_bytes()),
        _ => None,
    }
}

fn encode_textproto_model(m: &crate::codec::textproto::Message) -> Vec<u8> {
    use crate::codec::textproto::Value as V;
    let mut out = Vec::new();
    for (k, v) in &m.fields {
        match (k.as_str(), v) {
            ("ir_version", _) => if let Some(i) = tp_parse_i64(v) { pb_int(&mut out, 1, i); },
            ("producer_name", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 2, b); },
            ("producer_version", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 3, b); },
            ("domain", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 4, b); },
            ("model_version", _) => if let Some(i) = tp_parse_i64(v) { pb_int(&mut out, 5, i); },
            ("doc_string", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 6, b); },
            ("graph", V::Msg(g)) => {
                let gb = encode_textproto_graph(g, 0);
                pb_bytes(&mut out, 7, &gb);
            }
            ("opset_import", V::Msg(op)) => {
                let mut ob = Vec::new();
                for (ok, ov) in &op.fields {
                    match ok.as_str() {
                        "domain" => if let Some(b) = tp_bytes(ov) { pb_bytes(&mut ob, 1, b); },
                        "version" => if let Some(i) = tp_parse_i64(ov) { pb_int(&mut ob, 2, i); },
                        _ => {}
                    }
                }
                pb_bytes(&mut out, 8, &ob);
            }
            ("metadata_props", V::Msg(kv)) => {
                let mut kb = Vec::new();
                for (kk, kvv) in &kv.fields {
                    match kk.as_str() {
                        "key" => if let Some(b) = tp_bytes(kvv) { pb_bytes(&mut kb, 1, b); },
                        "value" => if let Some(b) = tp_bytes(kvv) { pb_bytes(&mut kb, 2, b); },
                        _ => {}
                    }
                }
                pb_bytes(&mut out, 14, &kb);
            }
            _ => {}
        }
    }
    out
}

fn encode_textproto_graph(g: &crate::codec::textproto::Message, depth: usize) -> Vec<u8> {
    use crate::codec::textproto::Value as V;
    let mut out = Vec::new();
    if depth > 16 {
        return out;
    }
    for (k, v) in &g.fields {
        match (k.as_str(), v) {
            ("node", V::Msg(n)) => {
                let nb = encode_textproto_node(n, depth);
                pb_bytes(&mut out, 1, &nb);
            }
            ("name", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 2, b); },
            ("initializer", V::Msg(t)) => {
                let tb = encode_textproto_tensor(t);
                pb_bytes(&mut out, 5, &tb);
            }
            ("input", V::Msg(vi)) => {
                let vb = encode_textproto_value_info(vi);
                pb_bytes(&mut out, 11, &vb);
            }
            ("output", V::Msg(vi)) => {
                let vb = encode_textproto_value_info(vi);
                pb_bytes(&mut out, 12, &vb);
            }
            ("value_info", V::Msg(vi)) => {
                let vb = encode_textproto_value_info(vi);
                pb_bytes(&mut out, 13, &vb);
            }
            _ => {}
        }
    }
    out
}

fn encode_textproto_node(n: &crate::codec::textproto::Message, depth: usize) -> Vec<u8> {
    use crate::codec::textproto::Value as V;
    let mut out = Vec::new();
    for (k, v) in &n.fields {
        match (k.as_str(), v) {
            ("input", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 1, b); },
            ("output", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 2, b); },
            ("name", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 3, b); },
            ("op_type", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 4, b); },
            ("attribute", V::Msg(a)) => {
                let ab = encode_textproto_attr(a, depth);
                pb_bytes(&mut out, 5, &ab);
            }
            ("domain", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 7, b); },
            _ => {}
        }
    }
    out
}

fn encode_textproto_attr(a: &crate::codec::textproto::Message, depth: usize) -> Vec<u8> {
    use crate::codec::textproto::Value as V;
    let mut out = Vec::new();
    let mut has_type = false;
    let mut inferred = 0i64;
    for (k, v) in &a.fields {
        match (k.as_str(), v) {
            ("name", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 1, b); },
            ("f", _) => if let Some(x) = v.f64() { pb_f32(&mut out, 2, x as f32); inferred = 1; },
            ("i", _) => if let Some(i) = tp_parse_i64(v) { pb_int(&mut out, 3, i); inferred = 2; },
            ("s", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 4, b); inferred = 3; },
            ("t", V::Msg(t)) => {
                let tb = encode_textproto_tensor(t);
                pb_bytes(&mut out, 5, &tb);
                inferred = 4;
            }
            ("g", V::Msg(g)) => {
                let gb = encode_textproto_graph(g, depth + 1);
                pb_bytes(&mut out, 6, &gb);
                inferred = 5;
            }
            ("floats", _) => if let Some(x) = v.f64() { pb_f32(&mut out, 7, x as f32); inferred = 6; },
            ("ints", _) => if let Some(i) = tp_parse_i64(v) { pb_int(&mut out, 8, i); inferred = 7; },
            ("strings", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 9, b); inferred = 8; },
            ("tensors", V::Msg(t)) => {
                let tb = encode_textproto_tensor(t);
                pb_bytes(&mut out, 10, &tb);
                inferred = 9;
            }
            ("graphs", V::Msg(g)) => {
                let gb = encode_textproto_graph(g, depth + 1);
                pb_bytes(&mut out, 11, &gb);
                inferred = 10;
            }
            ("type", V::Token(t)) => {
                if let Some(ty) = onnx_attr_type_from_name(t).or_else(|| tp_parse_i64(v)) {
                    pb_int(&mut out, 20, ty);
                    has_type = true;
                }
            }
            _ => {}
        }
    }
    if !has_type && inferred != 0 {
        pb_int(&mut out, 20, inferred);
    }
    out
}

fn encode_textproto_tensor(t: &crate::codec::textproto::Message) -> Vec<u8> {
    use crate::codec::textproto::Value as V;
    let mut out = Vec::new();
    for (k, v) in &t.fields {
        match (k.as_str(), v) {
            ("dims", _) => if let Some(d) = tp_parse_i64(v) { pb_int(&mut out, 1, d); },
            ("data_type", V::Token(tok)) => {
                if let Some(dt) = onnx_dtype_from_name(tok).or_else(|| tp_parse_i64(v)) {
                    pb_int(&mut out, 2, dt);
                }
            }
            ("float_data", _) => if let Some(x) = v.f64() { pb_f32(&mut out, 4, x as f32); },
            ("int32_data", _) => if let Some(i) = tp_parse_i64(v) { pb_int(&mut out, 5, i); },
            ("string_data", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 6, b); },
            ("int64_data", _) => if let Some(i) = tp_parse_i64(v) { pb_int(&mut out, 7, i); },
            ("name", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 8, b); },
            ("raw_data", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 9, b); },
            ("double_data", _) => if let Some(x) = v.f64() { pb_f64(&mut out, 10, x); },
            ("uint64_data", _) => if let Some(u) = tp_parse_u64(v) { pb_uint(&mut out, 11, u); },
            ("external_data", V::Msg(kv)) => {
                let mut kb = Vec::new();
                for (kk, kvv) in &kv.fields {
                    match kk.as_str() {
                        "key" => if let Some(b) = tp_bytes(kvv) { pb_bytes(&mut kb, 1, b); },
                        "value" => if let Some(b) = tp_bytes(kvv) { pb_bytes(&mut kb, 2, b); },
                        _ => {}
                    }
                }
                pb_bytes(&mut out, 13, &kb);
            }
            ("data_location", V::Token(tok)) => {
                let loc = match tok.as_str() {
                    "DEFAULT" => Some(0),
                    "EXTERNAL" => Some(1),
                    _ => tp_parse_i64(v),
                };
                if let Some(l) = loc {
                    pb_int(&mut out, 14, l);
                }
            }
            _ => {}
        }
    }
    out
}

fn encode_textproto_value_info(vi: &crate::codec::textproto::Message) -> Vec<u8> {
    use crate::codec::textproto::Value as V;
    let mut out = Vec::new();
    for (k, v) in &vi.fields {
        match (k.as_str(), v) {
            ("name", _) => if let Some(b) = tp_bytes(v) { pb_bytes(&mut out, 1, b); },
            ("type", V::Msg(ty)) => {
                let mut tb = Vec::new();
                if let Some(tt) = ty.msg("tensor_type") {
                    let mut ttb = Vec::new();
                    if let Some(V::Token(tok)) = tt.get("elem_type") {
                        if let Some(dt) = onnx_dtype_from_name(tok).or_else(|| tp_parse_i64(tt.get("elem_type").unwrap())) {
                            pb_int(&mut ttb, 1, dt);
                        }
                    }
                    if let Some(sh) = tt.msg("shape") {
                        let mut shb = Vec::new();
                        for dm in sh.msgs("dim") {
                            let mut db = Vec::new();
                            if let Some(dv) = dm.get("dim_value").and_then(tp_parse_i64) {
                                pb_int(&mut db, 1, dv);
                            }
                            if let Some(dp) = dm.get("dim_param").and_then(tp_bytes) {
                                pb_bytes(&mut db, 2, dp);
                            }
                            pb_bytes(&mut shb, 1, &db);
                        }
                        pb_bytes(&mut ttb, 2, &shb);
                    }
                    pb_bytes(&mut tb, 1, &ttb);
                }
                pb_bytes(&mut out, 2, &tb);
            }
            _ => {}
        }
    }
    out
}

// --- ONNX textual DSL parser (`onnx.printer.to_text` / `.onnxtxt`) ---

struct Dsl<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Dsl<'a> {
    fn skip(&mut self) {
        while self.pos < self.b.len() {
            match self.b[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                b'#' => {
                    while self.pos < self.b.len() && self.b[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                b'/' if self.b.get(self.pos + 1) == Some(&b'/') => {
                    while self.pos < self.b.len() && self.b[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.b.get(self.pos).copied()
    }

    fn eat(&mut self, ch: u8) -> bool {
        if self.peek() == Some(ch) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, ch: u8) -> Result<()> {
        if self.eat(ch) {
            Ok(())
        } else {
            bail!("ONNX text: expected '{}' at byte {}", ch as char, self.pos)
        }
    }

    fn string(&mut self) -> Result<String> {
        self.skip();
        let Some(&q) = self.b.get(self.pos) else { bail!("ONNX text: expected string") };
        if q != b'"' && q != b'\'' {
            bail!("ONNX text: expected quoted string at byte {}", self.pos);
        }
        self.pos += 1;
        let mut out = Vec::new();
        while let Some(&c) = self.b.get(self.pos) {
            self.pos += 1;
            if c == q {
                return Ok(String::from_utf8_lossy(&out).into_owned());
            }
            if c == b'\\' {
                let Some(&e) = self.b.get(self.pos) else { bail!("ONNX text: truncated escape") };
                self.pos += 1;
                match e {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'x' | b'X' => {
                        let mut v = 0u8;
                        for _ in 0..2 {
                            if let Some(&h) = self.b.get(self.pos).filter(|x| x.is_ascii_hexdigit()) {
                                v = v * 16 + (h as char).to_digit(16).unwrap_or(0) as u8;
                                self.pos += 1;
                            }
                        }
                        out.push(v);
                    }
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
        }
        bail!("ONNX text: unterminated string")
    }

    fn ident(&mut self) -> Result<String> {
        self.skip();
        if matches!(self.b.get(self.pos), Some(b'"' | b'\'')) {
            return self.string();
        }
        let start = self.pos;
        while let Some(&c) = self.b.get(self.pos) {
            if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-' | b'+' | b'/' | b'$') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            bail!("ONNX text: expected identifier at byte {}", self.pos);
        }
        Ok(String::from_utf8_lossy(&self.b[start..self.pos]).into_owned())
    }

    fn parse_value_info(&mut self) -> Result<Vec<u8>> {
        let dtype_tok = self.ident()?;
        let dt = onnx_dtype_from_name(&dtype_tok).unwrap_or(1);
        let mut dims: Vec<(Option<i64>, Option<String>)> = Vec::new();
        if self.eat(b'[') {
            while !self.eat(b']') {
                let tok = self.ident()?;
                if let Ok(n) = tok.parse::<i64>() {
                    dims.push((Some(n), None));
                } else {
                    dims.push((None, Some(tok)));
                }
                let _ = self.eat(b',');
            }
        }
        let vname = self.ident()?;
        let mut shb = Vec::new();
        for (dv, dp) in dims {
            let mut db = Vec::new();
            if let Some(n) = dv {
                pb_int(&mut db, 1, n);
            } else if let Some(p) = dp {
                pb_bytes(&mut db, 2, p.as_bytes());
            }
            pb_bytes(&mut shb, 1, &db);
        }
        let mut ttb = Vec::new();
        pb_int(&mut ttb, 1, dt);
        pb_bytes(&mut ttb, 2, &shb);
        let mut tb = Vec::new();
        pb_bytes(&mut tb, 1, &ttb);
        let mut vi = Vec::new();
        pb_bytes(&mut vi, 1, vname.as_bytes());
        pb_bytes(&mut vi, 2, &tb);
        Ok(vi)
    }

    fn parse_tensor(&mut self, require_eq: bool) -> Result<Vec<u8>> {
        let dtype_tok = self.ident()?;
        let dt = onnx_dtype_from_name(&dtype_tok).ok_or_else(|| Error::new(format!("ONNX text: unknown tensor dtype {dtype_tok}")))?;
        let mut dims = Vec::new();
        if self.eat(b'[') {
            while !self.eat(b']') {
                let d = self.ident()?.parse::<i64>().map_err(|_| Error::new("ONNX text: bad tensor dim"))?;
                dims.push(d);
                let _ = self.eat(b',');
            }
        }
        let mut name = String::new();
        if self.peek() != Some(b'{') && self.peek() != Some(b'=') {
            name = self.ident()?;
        }
        if require_eq {
            self.expect(b'=')?;
        } else {
            let _ = self.eat(b'=');
        }
        let mut tb = Vec::new();
        for d in dims {
            pb_int(&mut tb, 1, d);
        }
        pb_int(&mut tb, 2, dt);
        if !name.is_empty() {
            pb_bytes(&mut tb, 8, name.as_bytes());
        }
        if self.eat(b'{') {
            while !self.eat(b'}') {
                self.push_tensor_elem(&mut tb, dt)?;
                let _ = self.eat(b',');
            }
        } else {
            self.push_tensor_elem(&mut tb, dt)?;
        }
        Ok(tb)
    }

    fn push_tensor_elem(&mut self, tb: &mut Vec<u8>, dt: i64) -> Result<()> {
        if dt == 8 {
            let s = self.string()?;
            pb_bytes(tb, 6, s.as_bytes());
            return Ok(());
        }
        let tok = self.ident()?;
        match dt {
            1 => {
                let v = crate::codec::textproto::parse_number(&tok).unwrap_or(0.0) as f32;
                pb_f32(tb, 4, v);
            }
            11 => {
                let v = crate::codec::textproto::parse_number(&tok).unwrap_or(0.0);
                pb_f64(tb, 10, v);
            }
            7 => {
                let v = tok.parse::<i64>().unwrap_or(0);
                pb_int(tb, 7, v);
            }
            12 | 13 => {
                let v = tok.parse::<u64>().unwrap_or(0);
                pb_uint(tb, 11, v);
            }
            9 => {
                let v = i64::from(matches!(tok.as_str(), "true" | "True" | "1"));
                pb_int(tb, 5, v);
            }
            10 => {
                let v = crate::codec::textproto::parse_number(&tok).unwrap_or(0.0) as f32;
                pb_int(tb, 5, i64::from(crate::dtype::f32_to_f16(v)));
            }
            16 => {
                let v = crate::codec::textproto::parse_number(&tok).unwrap_or(0.0) as f32;
                pb_int(tb, 5, i64::from(crate::dtype::f32_to_bf16(v)));
            }
            _ => {
                let v = tok.parse::<i64>().unwrap_or_else(|_| crate::codec::textproto::parse_number(&tok).unwrap_or(0.0) as i64);
                pb_int(tb, 5, v);
            }
        }
        Ok(())
    }

    fn parse_attr(&mut self) -> Result<Vec<u8>> {
        let name = self.ident()?;
        let explicit_type = if self.eat(b':') {
            Some(self.ident()?)
        } else {
            None
        };
        self.expect(b'=')?;
        let mut ab = Vec::new();
        pb_bytes(&mut ab, 1, name.as_bytes());
        let ty_hint = explicit_type.as_deref().and_then(onnx_attr_type_from_name);
        if ty_hint == Some(4) {
            let tb = self.parse_tensor(false)?;
            pb_bytes(&mut ab, 5, &tb);
            pb_int(&mut ab, 20, 4);
            return Ok(ab);
        }
        if self.eat(b'[') {
            let mut items: Vec<(bool, String)> = Vec::new();
            while !self.eat(b']') {
                if matches!(self.peek(), Some(b'"' | b'\'')) {
                    items.push((true, self.string()?));
                } else {
                    items.push((false, self.ident()?));
                }
                let _ = self.eat(b',');
            }
            let kind = ty_hint.unwrap_or_else(|| {
                if items.first().is_some_and(|(s, _)| *s) {
                    8
                } else if items.iter().any(|(_, t)| t.contains('.') || t.contains('e') || t.contains('E')) {
                    6
                } else {
                    7
                }
            });
            pb_int(&mut ab, 20, kind);
            match kind {
                6 => for (_, t) in items { pb_f32(&mut ab, 7, crate::codec::textproto::parse_number(&t).unwrap_or(0.0) as f32); },
                8 => for (_, t) in items { pb_bytes(&mut ab, 9, t.as_bytes()); },
                _ => for (_, t) in items { pb_int(&mut ab, 8, t.parse::<i64>().unwrap_or(0)); },
            }
            return Ok(ab);
        }
        if matches!(self.peek(), Some(b'"' | b'\'')) {
            let s = self.string()?;
            pb_bytes(&mut ab, 4, s.as_bytes());
            pb_int(&mut ab, 20, 3);
            return Ok(ab);
        }
        // Check for untyped inline tensor (e.g. `float[2] {1.0, 2.0}`).
        let save = self.pos;
        if let Ok(tok) = self.ident() {
            if onnx_dtype_from_name(&tok).is_some() && matches!(self.peek(), Some(b'[' | b'{')) {
                self.pos = save;
                let tb = self.parse_tensor(false)?;
                pb_bytes(&mut ab, 5, &tb);
                pb_int(&mut ab, 20, 4);
                return Ok(ab);
            }
            let kind = ty_hint.unwrap_or_else(|| if tok.contains('.') || tok.contains('e') || tok.contains('E') { 1 } else { 2 });
            pb_int(&mut ab, 20, kind);
            match kind {
                1 => pb_f32(&mut ab, 2, crate::codec::textproto::parse_number(&tok).unwrap_or(0.0) as f32),
                3 => pb_bytes(&mut ab, 4, tok.as_bytes()),
                _ => pb_int(&mut ab, 3, tok.parse::<i64>().unwrap_or(0)),
            }
            return Ok(ab);
        }
        bail!("ONNX text: invalid attribute value for {name}")
    }
}

fn parse_onnx_dsl(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut d = Dsl { b: bytes, pos: 0 };
    let mut model = Vec::new();
    // Optional model metadata header `< ir_version: 14, opset_import: ["" : 17], ... >`
    if d.eat(b'<') {
        while !d.eat(b'>') {
            let key = d.ident()?;
            d.expect(b':')?;
            match key.as_str() {
                "ir_version" => {
                    let v = d.ident()?.parse::<i64>().unwrap_or(10);
                    pb_int(&mut model, 1, v);
                }
                "producer_name" => {
                    let s = d.string()?;
                    pb_bytes(&mut model, 2, s.as_bytes());
                }
                "producer_version" => {
                    let s = d.string()?;
                    pb_bytes(&mut model, 3, s.as_bytes());
                }
                "domain" => {
                    let s = d.string()?;
                    pb_bytes(&mut model, 4, s.as_bytes());
                }
                "model_version" => {
                    let v = d.ident()?.parse::<i64>().unwrap_or(0);
                    pb_int(&mut model, 5, v);
                }
                "doc_string" => {
                    let s = d.string()?;
                    pb_bytes(&mut model, 6, s.as_bytes());
                }
                "opset_import" => {
                    d.expect(b'[')?;
                    while !d.eat(b']') {
                        let dom = d.string()?;
                        d.expect(b':')?;
                        let ver = d.ident()?.parse::<i64>().unwrap_or(17);
                        let mut ob = Vec::new();
                        pb_bytes(&mut ob, 1, dom.as_bytes());
                        pb_int(&mut ob, 2, ver);
                        pb_bytes(&mut model, 8, &ob);
                        let _ = d.eat(b',');
                    }
                }
                "metadata_props" => {
                    d.expect(b'[')?;
                    while !d.eat(b']') {
                        let k = d.string()?;
                        d.expect(b':')?;
                        let v = d.string()?;
                        let mut kb = Vec::new();
                        pb_bytes(&mut kb, 1, k.as_bytes());
                        pb_bytes(&mut kb, 2, v.as_bytes());
                        pb_bytes(&mut model, 14, &kb);
                        let _ = d.eat(b',');
                    }
                }
                _ => {
                    // Skip unknown header value
                    if matches!(d.peek(), Some(b'"' | b'\'')) {
                        let _ = d.string()?;
                    } else if d.eat(b'[') {
                        let mut depth = 1usize;
                        while depth > 0 && d.pos < d.b.len() {
                            match d.b[d.pos] {
                                b'[' => depth += 1,
                                b']' => depth -= 1,
                                _ => {}
                            }
                            d.pos += 1;
                        }
                    } else {
                        let _ = d.ident()?;
                    }
                }
            }
            let _ = d.eat(b',');
        }
    }
    // Graph signature: `name (inputs) => (outputs)`
    let mut graph = Vec::new();
    let gname = d.ident()?;
    pb_bytes(&mut graph, 2, gname.as_bytes());
    d.expect(b'(')?;
    while !d.eat(b')') {
        let vi = d.parse_value_info()?;
        pb_bytes(&mut graph, 11, &vi);
        let _ = d.eat(b',');
    }
    d.expect(b'=')?;
    d.expect(b'>')?;
    d.expect(b'(')?;
    while !d.eat(b')') {
        let vi = d.parse_value_info()?;
        pb_bytes(&mut graph, 12, &vi);
        let _ = d.eat(b',');
    }
    // Optional initializers `< float[2,3] W = { ... }, ... >`
    if d.eat(b'<') {
        while !d.eat(b'>') {
            let tb = d.parse_tensor(true)?;
            pb_bytes(&mut graph, 5, &tb);
            let _ = d.eat(b',');
        }
    }
    // Body `{ [name] outs = Op <attrs> (ins) ... }`
    d.expect(b'{')?;
    while !d.eat(b'}') {
        let mut node = Vec::new();
        if d.eat(b'[') {
            let nname = d.ident()?;
            d.expect(b']')?;
            pb_bytes(&mut node, 3, nname.as_bytes());
        }
        // Output list before `=`
        loop {
            let out_name = d.ident()?;
            pb_bytes(&mut node, 2, out_name.as_bytes());
            if !d.eat(b',') {
                break;
            }
        }
        d.expect(b'=')?;
        let op_raw = d.ident()?;
        let (domain, op_type) = match op_raw.rsplit_once('.') {
            Some((dom, op)) => (dom, op),
            None => ("", op_raw.as_str()),
        };
        if !domain.is_empty() {
            pb_bytes(&mut node, 7, domain.as_bytes());
        }
        pb_bytes(&mut node, 4, op_type.as_bytes());
        if d.eat(b'<') {
            while !d.eat(b'>') {
                let ab = d.parse_attr()?;
                pb_bytes(&mut node, 5, &ab);
                let _ = d.eat(b',');
            }
        }
        d.expect(b'(')?;
        while !d.eat(b')') {
            let in_name = if matches!(d.peek(), Some(b'"' | b'\'')) { d.string()? } else { d.ident()? };
            pb_bytes(&mut node, 1, in_name.as_bytes());
            let _ = d.eat(b',');
        }
        let _ = d.eat(b';');
        pb_bytes(&mut graph, 1, &node);
    }
    pb_bytes(&mut model, 7, &graph);
    Ok(model)
}
