//! ONNX Runtime's `.ort` format: a FlatBuffer (file identifier "ORTM"). Field slots, from the
//! classes onnxruntime generates for its `ort.fbs` (tools/ort_format_model/ort_flatbuffers_py):
//! InferenceSession: 0 ort_version, 1 model. Model: 0 ir_version, 1 opset_import, 2 producer_name,
//! 3 producer_version, 7 graph. Graph: 0 initializers, 1 node_args, 2 nodes, 5 inputs, 6 outputs.
//! Tensor: 0 name, 2 dims (int64), 3 data_type, 4 raw_data, 5 string_data, 6 external_data_offset.
//! Node: 0 name, 2 domain, 5 op_type, 8 inputs, 9 outputs, 10 attributes.
//! Attribute: 0 name, 2 type, 3 f, 4 i, 5 s, 6 t, 7 g, 8 floats, 9 ints, 10 strings.
//! OperatorSetId: 0 domain, 1 version.
//!
//! Initializers become tensors and the FlatBuffer graph (nodes, attributes, subgraphs, shapes) is
//! topologically sorted and lowered into ModelDive's executable graph IR.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

use super::plain::{Enc, PlainSource};
use crate::codec::flatbuf::{self, Table};
use crate::{bail, obj, Json, Result, Storage};

pub fn sniff(head: &[u8]) -> bool {
    head.get(4..8) == Some(b"ORTM")
}

fn storage(t: i32) -> Option<Storage> {
    Some(match t {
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
        16 => Storage::BF16,
        17 => Storage::F8E4M3,
        19 => Storage::F8E5M2,
        _ => return None,
    })
}

fn decode_tensor_json(t: &Table) -> Option<Json> {
    let dims = t.i64s(2);
    let dt = t.i32(3, 0);
    if dt == 8 {
        let strs = t.strings(5);
        return Some(obj! {
            "tensor" => dims,
            "dtype" => "string",
            "strings" => Json::Array(strs.into_iter().map(Json::from).collect()),
        });
    }
    let st = storage(dt)?;
    let raw = t.bytes(4)?;
    let numel = dims.iter().fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64));
    if raw.len() as u64 != numel.saturating_mul(st.size() as u64) || numel > super::netbuild::MAX_NUMEL {
        return None;
    }
    let mut vals = Vec::with_capacity(numel as usize);
    st.decode(raw, &mut vals).ok()?;
    Some(obj! {
        "tensor" => dims,
        "dtype" => st.name(),
        "values" => vals,
    })
}

fn value_info_shapes(graph: &Table) -> HashMap<String, Vec<Json>> {
    let mut map = HashMap::new();
    for vi in graph.tables(1).iter().take(1_000_000) {
        let name = vi.string(0).unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        let Some(ti) = vi.table(2) else { continue };
        // TypeInfo: slot 1 = value_type (1 = tensor_type), slot 2 = value (TensorTypeAndShape)
        if ti.u8(1, 0) != 1 {
            continue;
        }
        let Some(tts) = ti.table(2) else { continue };
        let Some(shape) = tts.table(1) else { continue };
        let dims: Vec<Json> = shape
            .tables(0)
            .iter()
            .map(|dim| {
                if let Some(dv) = dim.table(0) {
                    // DimensionValue: slot 0 = dim_type (1 = VALUE, 2 = PARAM), slot 1 = dim_value (i64)
                    if dv.u8(0, 0) == 1 {
                        return Json::Int(dv.i64(1, 0));
                    }
                }
                Json::Int(-1)
            })
            .collect();
        map.insert(name, dims);
    }
    map
}

fn parse_attr(a: &Table, depth: usize) -> Option<(String, Json)> {
    let name = a.string(0)?;
    let atype = a.i32(2, 0);
    let val = match atype {
        1 => Json::Float(a.f32(3, 0.0) as f64),
        2 => Json::Int(a.i64(4, 0)),
        3 => Json::Str(a.string(5).unwrap_or_default()),
        4 => a.table(6).and_then(|t| decode_tensor_json(&t))?,
        5 => {
            if depth >= 16 {
                return None;
            }
            a.table(7).map(|g| lower_graph(&g, true, depth + 1))?
        }
        6 => Json::Array(a.f32s(8).into_iter().map(|v| Json::Float(v as f64)).collect()),
        7 => Json::Array(a.i64s(9).into_iter().map(Json::Int).collect()),
        8 => Json::Array(a.strings(10).into_iter().map(Json::Str).collect()),
        _ => return None,
    };
    Some((name, val))
}

fn lower_graph(graph: &Table, is_subgraph: bool, depth: usize) -> Json {
    let shapes = value_info_shapes(graph);
    let in_names = graph.strings(5);
    let out_names = graph.strings(6);

    let mut init_names: HashSet<String> = HashSet::new();
    let mut sub_inits = Vec::new();
    for t in graph.tables(0).iter().take(1_000_000) {
        let tname = t.string(0).unwrap_or_default();
        init_names.insert(tname.clone());
        if is_subgraph {
            if let Some(mut tj) = decode_tensor_json(t) {
                tj.insert("name", tname);
                sub_inits.push(tj);
            }
        }
    }

    let raw_nodes = graph.tables(2);
    struct RawNode {
        name: String,
        op: String,
        inputs: Vec<String>,
        outputs: Vec<String>,
        attrs: Json,
    }
    let mut parsed = Vec::with_capacity(raw_nodes.len());
    for (idx, n) in raw_nodes.iter().take(1_000_000).enumerate() {
        let mut name = n.string(0).unwrap_or_default();
        let op = n.string(5).unwrap_or_default();
        if name.is_empty() {
            name = format!("{op}_{idx}");
        }
        let inputs = n.strings(8);
        let outputs = n.strings(9);
        let mut attrs = Json::object();
        for a in n.tables(10).iter().take(1024) {
            if let Some((k, v)) = parse_attr(a, depth) {
                attrs.insert(k, v);
            }
        }
        parsed.push(RawNode { name, op, inputs, outputs, attrs });
    }

    // ORT FlatBuffer nodes are stored by NodeIndex (post-optimization rewrites append new nodes
    // at higher indices), so sort topologically while preserving original order on ties.
    let mut producer: HashMap<&str, usize> = HashMap::new();
    for (i, n) in parsed.iter().enumerate() {
        for o in &n.outputs {
            if !o.is_empty() {
                producer.insert(o.as_str(), i);
            }
        }
    }
    let nlen = parsed.len();
    let mut indeg = vec![0usize; nlen];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nlen];
    for (i, n) in parsed.iter().enumerate() {
        let mut seen_p = HashSet::new();
        for inp in &n.inputs {
            if inp.is_empty() || init_names.contains(inp) {
                continue;
            }
            if let Some(&p) = producer.get(inp.as_str()) {
                if p != i && seen_p.insert(p) {
                    adj[p].push(i);
                    indeg[i] += 1;
                }
            }
        }
    }
    let mut q: VecDeque<usize> = VecDeque::new();
    for (i, &d) in indeg.iter().enumerate() {
        if d == 0 {
            q.push_back(i);
        }
    }
    let mut order = Vec::with_capacity(nlen);
    let mut placed = vec![false; nlen];
    while let Some(u) = q.pop_front() {
        placed[u] = true;
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    for (i, &p) in placed.iter().enumerate() {
        if !p {
            order.push(i);
        }
    }

    let nodes_json: Vec<Json> = order
        .into_iter()
        .map(|i| {
            let n = &parsed[i];
            obj! {
                "name" => n.name.clone(),
                "op" => n.op.clone(),
                "inputs" => n.inputs.clone(),
                "outputs" => n.outputs.clone(),
                "attrs" => n.attrs.clone(),
            }
        })
        .collect();

    let port = |name: &String| -> Json {
        let sh = shapes.get(name).cloned().unwrap_or_default();
        obj! { "name" => name.clone(), "shape" => Json::Array(sh) }
    };
    let inputs_json: Vec<Json> = in_names.iter().filter(|n| !init_names.contains(*n)).map(port).collect();
    let outputs_json: Vec<Json> = out_names.iter().map(port).collect();

    let mut g = obj! {
        "inputs" => Json::Array(inputs_json),
        "outputs" => Json::Array(outputs_json),
        "nodes" => Json::Array(nodes_json),
    };
    if is_subgraph {
        g.insert("graph", true);
        g.insert("initializers", Json::Array(sub_inits));
    }
    g
}

pub fn open(path: &Path) -> Result<PlainSource> {
    let mut src = PlainSource::new(path, "ort")?;
    let name = src.blob.name();
    if src.blob.len() > super::memory::MAX_MEMORY_FILE {
        bail!("{name} is too large");
    }
    let buf = src.blob.read(0, src.blob.len() as usize)?;
    let session = flatbuf::root(&buf).filter(|_| sniff(&buf)).ok_or_else(|| crate::Error::new(format!("{name} is not an ORT format model")))?;
    let model = session.table(1).ok_or_else(|| crate::Error::new(format!("{name}: no model")))?;
    let graph = model.table(7).ok_or_else(|| crate::Error::new(format!("{name}: no graph")))?;
    let mut unreadable_init = false;
    for t in graph.tables(0).iter().take(1_000_000) {
        let tname = t.string(0).unwrap_or_default();
        let shape: Vec<u64> = t.i64s(2).iter().map(|&d| d.max(0) as u64).collect();
        let dt = t.i32(3, 0);
        match (storage(dt), t.bytes(4)) {
            (Some(s), Some(raw)) => {
                let at = raw.as_ptr() as usize - buf.as_ptr() as usize;
                if raw.len() as u64 != crate::readers::common::product(&shape).saturating_mul(s.size() as u64) {
                    bail!("{name}: initializer {tname} has {} bytes for shape {shape:?}", raw.len());
                }
                src.add(tname, shape, Enc::Plain(s), at as u64);
            }
            (Some(s), None) => {
                unreadable_init = true;
                src.add_note(tname, shape, s.name(), 0, "Its data is stored outside the .ort file (external data): listed, not read");
            }
            (None, _) => {
                unreadable_init = true;
                src.add_note(tname, shape, &format!("onnx type {dt}"), 0, "This ONNX data type is not decoded");
            }
        }
    }
    let mut ops = Json::object();
    let mut census: Vec<(String, u64)> = Vec::new();
    for n in graph.tables(2).iter().take(1_000_000) {
        let dom = n.string(2).unwrap_or_default();
        let op = n.string(5).unwrap_or_default();
        let key = if dom.is_empty() { op } else { format!("{dom}::{op}") };
        match census.iter_mut().find(|(k, _)| *k == key) {
            Some(e) => e.1 += 1,
            None => census.push((key, 1)),
        }
    }
    let nodes: u64 = census.iter().map(|c| c.1).sum();
    for (k, c) in census {
        ops.insert(k, c);
    }
    let mut opset_map = Json::object();
    for o in model.tables(1) {
        let dom = o.string(0).unwrap_or_default();
        let key = if dom.is_empty() { "ai.onnx".to_string() } else { dom };
        opset_map.insert(key, o.u64(1, 17));
    }
    if !unreadable_init && nodes > 0 {
        src.graph = Some(lower_graph(&graph, false, 0));
    }
    src.metadata = obj! {
        "container" => "ONNX Runtime ORT format",
        "ort_version" => session.string(0).unwrap_or_default(),
        "ir_version" => model.u64(0, 0),
        "producer" => model.string(2).unwrap_or_default(),
        "opsets" => opset_map,
        "nodes" => nodes,
        "inputs" => Json::Array(graph.strings(5).into_iter().map(Json::from).collect()),
        "outputs" => Json::Array(graph.strings(6).into_iter().map(Json::from).collect()),
    };
    if unreadable_init {
        src.metadata.insert("graph_note", "some initializers use external data or unsupported ONNX dtypes");
    }
    src.extras = obj! { "operators" => ops };
    Ok(src)
}
