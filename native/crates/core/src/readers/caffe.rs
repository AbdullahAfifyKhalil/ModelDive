//! Caffe: a `.caffemodel` (binary `NetParameter` with weight blobs) and/or a `.prototxt` (the
//! same message in protobuf text format, usually the deploy net without weights). Both the
//! current `layer` list and the legacy V1 `layers` list (enum layer types) are read.
//!
//! Field numbers follow BVLC `caffe.proto`. When both files are present the prototxt gives the
//! structure and the caffemodel the blobs, matched by layer name. Layers lower to ONNX ops
//! (Caffe is NCHW): pooling keeps Caffe's ceil rounding, BatchNorm divides by the stored scale
//! factor, in-place layers (top == bottom) get fresh value names.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::memory::{read_file, MemorySource};
use super::netbuild::{census, numel, Net, MAX_NUMEL};
use crate::codec::proto::Msg;
use crate::codec::textproto::{self, f, Field, Kind, Message};
use crate::{bail, obj, Json, Result};

// ---- schema (caffe.proto) ----
const BLOB_SHAPE: &[Field] = &[f("dim", 1, Kind::Int)];
const FILLER: &[Field] = &[f("type", 1, Kind::Bytes), f("value", 2, Kind::Float)];
const CONV: &[Field] = &[
    f("num_output", 1, Kind::Int), f("bias_term", 2, Kind::Bool), f("pad", 3, Kind::Int), f("kernel_size", 4, Kind::Int), f("group", 5, Kind::Int), f("stride", 6, Kind::Int),
    f("pad_h", 9, Kind::Int), f("pad_w", 10, Kind::Int), f("kernel_h", 11, Kind::Int), f("kernel_w", 12, Kind::Int), f("stride_h", 13, Kind::Int), f("stride_w", 14, Kind::Int), f("axis", 16, Kind::Int), f("dilation", 18, Kind::Int),
    f("weight_filler", 7, Kind::Msg(FILLER)),
];
const POOL_METHOD: &[(&str, i64)] = &[("MAX", 0), ("AVE", 1), ("STOCHASTIC", 2)];
const ROUND: &[(&str, i64)] = &[("CEIL", 0), ("FLOOR", 1)];
const POOL: &[Field] = &[
    f("pool", 1, Kind::Enum(POOL_METHOD)), f("kernel_size", 2, Kind::Int), f("stride", 3, Kind::Int), f("pad", 4, Kind::Int), f("kernel_h", 5, Kind::Int), f("kernel_w", 6, Kind::Int),
    f("stride_h", 7, Kind::Int), f("stride_w", 8, Kind::Int), f("pad_h", 9, Kind::Int), f("pad_w", 10, Kind::Int), f("global_pooling", 12, Kind::Bool), f("round_mode", 13, Kind::Enum(ROUND)),
];
const IP: &[Field] = &[f("num_output", 1, Kind::Int), f("bias_term", 2, Kind::Bool), f("axis", 5, Kind::Int), f("transpose", 6, Kind::Bool)];
const NORM_REGION: &[(&str, i64)] = &[("ACROSS_CHANNELS", 0), ("WITHIN_CHANNEL", 1)];
const LRN: &[Field] = &[f("local_size", 1, Kind::Int), f("alpha", 2, Kind::Float), f("beta", 3, Kind::Float), f("norm_region", 4, Kind::Enum(NORM_REGION)), f("k", 5, Kind::Float)];
const BN: &[Field] = &[f("use_global_stats", 1, Kind::Bool), f("moving_average_fraction", 2, Kind::Float), f("eps", 3, Kind::Float)];
const SCALE: &[Field] = &[f("axis", 1, Kind::Int), f("num_axes", 2, Kind::Int), f("bias_term", 4, Kind::Bool)];
const BIAS: &[Field] = &[f("axis", 1, Kind::Int), f("num_axes", 2, Kind::Int)];
const ELT_OP: &[(&str, i64)] = &[("PROD", 0), ("SUM", 1), ("MAX", 2)];
const ELTWISE: &[Field] = &[f("operation", 1, Kind::Enum(ELT_OP)), f("coeff", 2, Kind::Float)];
const CONCAT: &[Field] = &[f("concat_dim", 1, Kind::Int), f("axis", 2, Kind::Int)];
const SOFTMAX: &[Field] = &[f("axis", 2, Kind::Int)];
const RESHAPE: &[Field] = &[f("shape", 1, Kind::Msg(BLOB_SHAPE)), f("axis", 2, Kind::Int), f("num_axes", 3, Kind::Int)];
const SLICE: &[Field] = &[f("slice_dim", 1, Kind::Int), f("slice_point", 2, Kind::Int), f("axis", 3, Kind::Int)];
const ELU: &[Field] = &[f("alpha", 1, Kind::Float)];
const RELU: &[Field] = &[f("negative_slope", 1, Kind::Float)];
const PRELU: &[Field] = &[f("channel_shared", 2, Kind::Bool)];
const FLATTEN: &[Field] = &[f("axis", 1, Kind::Int), f("end_axis", 2, Kind::Int)];
const INPUT: &[Field] = &[f("shape", 1, Kind::Msg(BLOB_SHAPE))];
const DROPOUT: &[Field] = &[f("dropout_ratio", 1, Kind::Float)];
const POWER: &[Field] = &[f("power", 1, Kind::Float), f("scale", 2, Kind::Float), f("shift", 3, Kind::Float)];
const CROP: &[Field] = &[f("axis", 1, Kind::Int), f("offset", 2, Kind::Int)];
const MVN: &[Field] = &[f("normalize_variance", 1, Kind::Bool), f("across_channels", 2, Kind::Bool), f("eps", 3, Kind::Float)];
const EMBED: &[Field] = &[f("num_output", 1, Kind::Int), f("input_dim", 2, Kind::Int), f("bias_term", 3, Kind::Bool)];
const RECURRENT: &[Field] = &[f("num_output", 1, Kind::Int), f("debug_info", 4, Kind::Bool), f("expose_hidden", 5, Kind::Bool)];
const PHASE: &[(&str, i64)] = &[("TRAIN", 0), ("TEST", 1)];
const RULE: &[Field] = &[f("phase", 1, Kind::Enum(PHASE))];
const LAYER: &[Field] = &[
    f("name", 1, Kind::Bytes), f("type", 2, Kind::Bytes), f("bottom", 3, Kind::Bytes), f("top", 4, Kind::Bytes), f("phase", 10, Kind::Enum(PHASE)), f("include", 8, Kind::Msg(RULE)),
    f("batch_norm_param", 139, Kind::Msg(BN)), f("bias_param", 141, Kind::Msg(BIAS)), f("concat_param", 104, Kind::Msg(CONCAT)), f("convolution_param", 106, Kind::Msg(CONV)),
    f("crop_param", 144, Kind::Msg(CROP)), f("dropout_param", 108, Kind::Msg(DROPOUT)), f("eltwise_param", 110, Kind::Msg(ELTWISE)), f("elu_param", 140, Kind::Msg(ELU)),
    f("embed_param", 137, Kind::Msg(EMBED)), f("flatten_param", 135, Kind::Msg(FLATTEN)), f("inner_product_param", 117, Kind::Msg(IP)), f("input_param", 143, Kind::Msg(INPUT)),
    f("lrn_param", 118, Kind::Msg(LRN)), f("mvn_param", 120, Kind::Msg(MVN)), f("pooling_param", 121, Kind::Msg(POOL)), f("power_param", 122, Kind::Msg(POWER)),
    f("prelu_param", 131, Kind::Msg(PRELU)), f("recurrent_param", 146, Kind::Msg(RECURRENT)), f("relu_param", 123, Kind::Msg(RELU)), f("reshape_param", 133, Kind::Msg(RESHAPE)),
    f("scale_param", 142, Kind::Msg(SCALE)), f("softmax_param", 125, Kind::Msg(SOFTMAX)), f("slice_param", 126, Kind::Msg(SLICE)),
];
/// V1LayerParameter.LayerType.
const V1_TYPES: &[(&str, i64)] = &[
    ("NONE", 0), ("ABSVAL", 35), ("ACCURACY", 1), ("ARGMAX", 30), ("BNLL", 2), ("CONCAT", 3), ("CONTRASTIVE_LOSS", 37), ("CONVOLUTION", 4), ("DATA", 5), ("DECONVOLUTION", 39), ("DROPOUT", 6),
    ("DUMMY_DATA", 32), ("EUCLIDEAN_LOSS", 7), ("ELTWISE", 25), ("EXP", 38), ("FLATTEN", 8), ("HDF5_DATA", 9), ("HDF5_OUTPUT", 10), ("HINGE_LOSS", 28), ("IM2COL", 11), ("IMAGE_DATA", 12),
    ("INFOGAIN_LOSS", 13), ("INNER_PRODUCT", 14), ("LRN", 15), ("MEMORY_DATA", 29), ("MULTINOMIAL_LOGISTIC_LOSS", 16), ("MVN", 34), ("POOLING", 17), ("POWER", 26), ("RELU", 18),
    ("SIGMOID", 19), ("SIGMOID_CROSS_ENTROPY_LOSS", 27), ("SILENCE", 36), ("SOFTMAX", 20), ("SOFTMAX_LOSS", 21), ("SPLIT", 22), ("SLICE", 33), ("TANH", 23), ("WINDOW_DATA", 24), ("THRESHOLD", 31),
];
const V1_LAYER: &[Field] = &[
    f("bottom", 2, Kind::Bytes), f("top", 3, Kind::Bytes), f("name", 4, Kind::Bytes), f("type", 5, Kind::Enum(V1_TYPES)), f("include", 32, Kind::Msg(RULE)),
    f("concat_param", 9, Kind::Msg(CONCAT)), f("convolution_param", 10, Kind::Msg(CONV)), f("dropout_param", 12, Kind::Msg(DROPOUT)), f("eltwise_param", 24, Kind::Msg(ELTWISE)),
    f("inner_product_param", 17, Kind::Msg(IP)), f("lrn_param", 18, Kind::Msg(LRN)), f("pooling_param", 19, Kind::Msg(POOL)), f("power_param", 21, Kind::Msg(POWER)),
    f("relu_param", 30, Kind::Msg(RELU)), f("softmax_param", 39, Kind::Msg(SOFTMAX)), f("slice_param", 31, Kind::Msg(SLICE)),
];
const NET: &[Field] = &[f("name", 1, Kind::Bytes), f("input", 3, Kind::Bytes), f("input_dim", 4, Kind::Int), f("input_shape", 8, Kind::Msg(BLOB_SHAPE))];

/// V1 enum names as V2 type strings.
fn v1_type(t: &str) -> String {
    let m = match t {
        "ABSVAL" => "AbsVal", "ACCURACY" => "Accuracy", "ARGMAX" => "ArgMax", "BNLL" => "BNLL", "CONCAT" => "Concat", "CONVOLUTION" => "Convolution", "DATA" => "Data",
        "DECONVOLUTION" => "Deconvolution", "DROPOUT" => "Dropout", "DUMMY_DATA" => "DummyData", "ELTWISE" => "Eltwise", "EXP" => "Exp", "FLATTEN" => "Flatten", "HDF5_DATA" => "HDF5Data",
        "IMAGE_DATA" => "ImageData", "INNER_PRODUCT" => "InnerProduct", "LRN" => "LRN", "MEMORY_DATA" => "MemoryData", "MVN" => "MVN", "POOLING" => "Pooling", "POWER" => "Power",
        "RELU" => "ReLU", "SIGMOID" => "Sigmoid", "SILENCE" => "Silence", "SOFTMAX" => "Softmax", "SOFTMAX_LOSS" => "SoftmaxWithLoss", "SPLIT" => "Split", "SLICE" => "Slice",
        "TANH" => "TanH", "THRESHOLD" => "Threshold", "WINDOW_DATA" => "WindowData", other => return other.to_string(),
    };
    m.to_string()
}

/// Is this the start of a binary NetParameter? (name string, then a `layer` (100) or V1 `layers` (2) / input fields.)
pub fn sniff_binary(head: &[u8]) -> bool {
    let mut pos = 0usize;
    let mut seen_layer = false;
    for _ in 0..64 {
        let Ok(key) = crate::codec::proto::varint(head, &mut pos) else { return false };
        let (num, wire) = (key >> 3, key & 7);
        if wire != 2 && !(num == 4 && wire == 0) {
            return false;
        }
        if wire == 0 {
            if crate::codec::proto::varint(head, &mut pos).is_err() {
                return false;
            }
            continue;
        }
        let Ok(len) = crate::codec::proto::varint(head, &mut pos) else { return false };
        let len = len as usize;
        match num {
            1 | 3 => {
                let Some(s) = head.get(pos..pos.saturating_add(len)) else { return false };
                if len == 0 || len > 256 || !s.iter().all(|c| c.is_ascii_graphic() || *c == b' ') {
                    return false;
                }
            }
            100 | 2 => {
                // A layer: its first field is the name (V2 tag 0x0a) or bottom/top/name (V1 0x12/0x1a/0x22).
                let first = head.get(pos).copied();
                if !matches!((num, first), (100, Some(0x0a)) | (2, Some(0x12 | 0x1a | 0x22 | 0x0a))) {
                    return false;
                }
                seen_layer = true;
                break;
            }
            4 | 8 => {}
            _ => return false,
        }
        pos = pos.saturating_add(len);
    }
    seen_layer
}

/// A Caffe prototxt: text with layer blocks that name their blobs.
pub fn sniff_text(head: &[u8]) -> bool {
    let t = String::from_utf8_lossy(&head[..head.len().min(4096)]);
    if t.contains('\0') {
        return false;
    }
    let layer = t.contains("layer {") || t.contains("layers {") || t.contains("layer{") || t.contains("layers{");
    layer && (t.contains("top:") || t.contains("bottom:")) && t.contains("type:")
}

fn sibling(path: &Path, ext: &str) -> Option<PathBuf> {
    let stem = path.file_stem()?.to_string_lossy().to_string();
    let dir = path.parent()?;
    let mut names = vec![format!("{stem}.{ext}")];
    if ext == "prototxt" {
        names.push(format!("{stem}_deploy.prototxt"));
        names.push(format!("{stem}.deploy.prototxt"));
        names.push("deploy.prototxt".into());
    } else {
        for suffix in ["_deploy", ".deploy", "-deploy"] {
            if let Some(s) = stem.strip_suffix(suffix) {
                names.push(format!("{s}.{ext}"));
            }
        }
    }
    names.into_iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

struct Layer {
    name: String,
    kind: String,
    bottoms: Vec<String>,
    tops: Vec<String>,
    p: Message,
    /// Blobs: (shape, values).
    blobs: Vec<(Vec<i64>, Vec<f32>)>,
    train_only: bool,
}

fn blob(m: &Msg) -> Option<(Vec<i64>, Vec<f32>)> {
    let shape = match m.msg(7) {
        Some(s) => s.ints(1),
        None => {
            let d: Vec<i64> = (1..=4).map(|k| m.int(k)).collect();
            if d.iter().all(|&x| x == 0) { Vec::new() } else { d }
        }
    };
    if shape.iter().any(|&d| d < 0) || numel(&shape) > MAX_NUMEL {
        return None;
    }
    let mut data = m.f32s(5);
    if data.is_empty() {
        data = m.f64s(8).into_iter().map(|v| v as f32).collect();
    }
    let shape = if shape.is_empty() { vec![data.len() as i64] } else { shape };
    (numel(&shape) == data.len() as u64).then_some((shape, data))
}

fn text_blob(m: &Message) -> Option<(Vec<i64>, Vec<f32>)> {
    let shape = m.msg("shape").map(|s| s.ints("dim")).unwrap_or_default();
    let data: Vec<f32> = m.f64s("data").into_iter().map(|v| v as f32).collect();
    let shape = if shape.is_empty() { vec![data.len() as i64] } else { shape };
    (numel(&shape) == data.len() as u64).then_some((shape, data))
}

fn layers_of_binary(net: &Msg) -> (Vec<Layer>, bool) {
    let v2 = net.msgs(100);
    let v1 = v2.is_empty();
    let list = if v1 { net.msgs(2) } else { v2 };
    let layers = list
        .iter()
        .take(1 << 16)
        .map(|raw| {
            let bytes = reencode(raw);
            let p = textproto::decode(&bytes, if v1 { V1_LAYER } else { LAYER });
            let blobs = raw.msgs(if v1 { 6 } else { 7 }).iter().filter_map(blob).collect();
            make_layer(p, blobs, v1)
        })
        .collect();
    (layers, v1)
}

/// The bytes of a parsed message, minus blobs (so the text decoder never sees weight data).
fn reencode(m: &Msg) -> Vec<u8> {
    use crate::codec::proto::Value as W;
    let mut out = Vec::new();
    let put = |mut v: u64, out: &mut Vec<u8>| {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    };
    for (n, v) in &m.fields {
        if (*n == 6 || *n == 7) && matches!(v, W::Bytes(b) if b.len() > 64) {
            continue;
        }
        match v {
            W::Varint(x) => {
                put(u64::from(*n) << 3, &mut out);
                put(*x, &mut out);
            }
            W::Fixed64(x) => {
                put((u64::from(*n) << 3) | 1, &mut out);
                out.extend_from_slice(&x.to_le_bytes());
            }
            W::Fixed32(x) => {
                put((u64::from(*n) << 3) | 5, &mut out);
                out.extend_from_slice(&x.to_le_bytes());
            }
            W::Bytes(b) => {
                put((u64::from(*n) << 3) | 2, &mut out);
                put(b.len() as u64, &mut out);
                out.extend_from_slice(b);
            }
        }
    }
    out
}

fn make_layer(p: Message, blobs: Vec<(Vec<i64>, Vec<f32>)>, v1: bool) -> Layer {
    let raw_kind = p.str("type").unwrap_or_default();
    let kind = if v1 || raw_kind.chars().all(|c| c.is_ascii_uppercase() || c == '_') && raw_kind.len() > 1 { v1_type(&raw_kind) } else { raw_kind };
    let train_only = p.msgs("include").iter().any(|r| r.str("phase").as_deref() == Some("TRAIN")) || p.str("phase").as_deref() == Some("TRAIN");
    Layer { name: p.str("name").unwrap_or_default(), kind, bottoms: p.strs("bottom"), tops: p.strs("top"), blobs, train_only, p }
}

fn layers_of_text(net: &Message) -> Vec<Layer> {
    let v2 = net.msgs("layer");
    let (list, v1) = if v2.is_empty() { (net.msgs("layers"), true) } else { (v2, false) };
    list.into_iter().take(1 << 16).map(|l| {
        let blobs = l.msgs("blobs").into_iter().filter_map(text_blob).collect();
        make_layer(l.clone(), blobs, v1)
    }).collect()
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    let is_text = path.extension().is_some_and(|e| matches!(e.to_string_lossy().to_lowercase().as_str(), "prototxt" | "pbtxt" | "txt"));
    let (text_path, bin_path) = if is_text { (Some(path.to_path_buf()), sibling(path, "caffemodel")) } else { (sibling(path, "prototxt"), Some(path.to_path_buf())) };
    let bin_bytes = match &bin_path {
        Some(p) => Some(read_file(p)?),
        None => None,
    };
    let bin_net = match &bin_bytes {
        Some(b) => Some(Msg::parse(b).map_err(|e| crate::Error::new(format!("{} is not a Caffe NetParameter: {e}", bin_path.as_deref().map(crate::source::display_name).unwrap_or_default())))?),
        None => None,
    };
    let text_net = match &text_path {
        Some(p) => match textproto::parse(&read_file(p)?) {
            Ok(m) => Some(m),
            Err(e) if is_text => bail!("{name} is not a Caffe prototxt: {e}"),
            Err(_) => None,
        },
        None => None,
    };
    let (bin_layers, v1_bin) = bin_net.as_ref().map(layers_of_binary).unwrap_or_default();
    let mut source = MemorySource::new(path, "caffe");
    let (header, mut layers, v1) = match &text_net {
        Some(t) => {
            let ls = layers_of_text(t);
            let v1 = !t.has("layer") && t.has("layers");
            (t.clone(), ls, v1)
        }
        None => match &bin_net {
            Some(b) => (textproto::decode(&reencode_net_header(b), NET), bin_layers, v1_bin),
            None => bail!("{name}: no Caffe network found"),
        },
    };
    if layers.is_empty() {
        bail!("{name} has no Caffe layers");
    }
    // Weights from the caffemodel, by layer name, when the structure came from the prototxt.
    let mut weight_note = None;
    if text_net.is_some() {
        if let Some(b) = &bin_net {
            let (bl, _) = layers_of_binary(b);
            let mut by: HashMap<String, Vec<(Vec<i64>, Vec<f32>)>> = bl.into_iter().map(|l| (l.name, l.blobs)).collect();
            for l in &mut layers {
                if l.blobs.is_empty() {
                    if let Some(bs) = by.remove(&l.name) {
                        l.blobs = bs;
                    }
                }
            }
        } else {
            weight_note = Some("no .caffemodel beside the prototxt: structure only");
        }
    }
    // Blobs as tensors.
    for l in &layers {
        for (i, (shape, values)) in l.blobs.iter().enumerate() {
            let tn = blob_name(l, i);
            let ushape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            source.push(tn, ushape, "float32", values.len() as u64 * 4, values.clone());
        }
    }
    let kinds: Vec<String> = layers.iter().map(|l| l.kind.clone()).collect();
    source.extras = obj! { "operators" => census(&kinds) };
    source.metadata = obj! {
        "opsets" => obj! { "ai.onnx" => 17 },
        "network" => header.str("name").unwrap_or_default(),
        "layers" => layers.len(),
        "layer_format" => if v1 { "V1 (legacy enum types)" } else { "V2" },
        "structure" => text_path.as_deref().map(crate::source::display_name).unwrap_or_else(|| "caffemodel".into()),
        "weights" => bin_path.as_deref().map(crate::source::display_name).unwrap_or_default(),
    };
    if let Some(n) = weight_note {
        source.metadata.insert("note", n);
    }
    match lower(&mut source, &header, &layers) {
        Ok(g) => source.graph = Some(g),
        Err(e) => source.metadata.insert("graph_note", e),
    }
    Ok(source)
}

fn reencode_net_header(b: &Msg) -> Vec<u8> {
    let keep = Msg { fields: b.fields.iter().filter(|(n, _)| matches!(n, 1 | 3 | 4 | 8)).copied().collect() };
    reencode(&keep)
}

fn blob_name(l: &Layer, i: usize) -> String {
    let suffix = match (l.kind.as_str(), i) {
        ("Convolution" | "Deconvolution" | "InnerProduct" | "Scale" | "PReLU" | "Embed", 0) => "weight",
        ("Convolution" | "Deconvolution" | "InnerProduct" | "Scale" | "Embed", 1) => "bias",
        ("Bias", 0) => "bias",
        ("BatchNorm", 0) => "mean",
        ("BatchNorm", 1) => "variance",
        ("BatchNorm", 2) => "scale_factor",
        _ => return format!("{}.blob{i}", l.name),
    };
    format!("{}.{suffix}", l.name)
}

fn pair(p: &Message, one: &str, h: &str, w: &str, default: i64) -> [i64; 2] {
    let v = p.ints(one);
    let base = [v.first().copied().unwrap_or(default), v.get(1).or(v.first()).copied().unwrap_or(default)];
    [p.int(h, base[0]), p.int(w, base[1])]
}

const DATA_LAYERS: [&str; 8] = ["Input", "Data", "ImageData", "MemoryData", "DummyData", "HDF5Data", "WindowData", "AnnotatedData"];

fn lower(source: &mut MemorySource, header: &Message, layers: &[Layer]) -> std::result::Result<Json, String> {
    let mut g = Net::default();
    // Blob name -> current value name.
    let mut cur: HashMap<String, String> = HashMap::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut consumed: HashSet<String> = HashSet::new();
    let mut order: Vec<String> = Vec::new();
    // Declared inputs.
    let declared = header.strs("input");
    let shapes: Vec<Vec<i64>> = header.msgs("input_shape").iter().map(|s| s.ints("dim")).collect();
    let dims = header.ints("input_dim");
    for (i, n) in declared.iter().enumerate() {
        let shape = shapes.get(i).cloned().or_else(|| dims.get(i * 4..i * 4 + 4).map(<[i64]>::to_vec)).unwrap_or_default();
        let shape = fix_shape(shape, layers, n);
        g.input(n, shape);
        cur.insert(n.clone(), n.clone());
        used.insert(n.clone());
    }
    let define = |blob: &str, layer: &str, used: &mut HashSet<String>, cur: &mut HashMap<String, String>, order: &mut Vec<String>| -> String {
        let mut v = if used.contains(blob) { layer.to_string() } else { blob.to_string() };
        let mut k = 1;
        while used.contains(&v) {
            k += 1;
            v = format!("{blob}#{k}");
        }
        used.insert(v.clone());
        cur.insert(blob.to_string(), v.clone());
        if !order.contains(&blob.to_string()) {
            order.push(blob.to_string());
        }
        v
    };
    for l in layers {
        if l.train_only || l.kind.ends_with("Loss") || matches!(l.kind.as_str(), "Accuracy" | "Silence") {
            continue;
        }
        if DATA_LAYERS.contains(&l.kind.as_str()) {
            let given: Vec<Vec<i64>> = l.p.msg("input_param").map(|ip| ip.msgs("shape").iter().map(|s| s.ints("dim")).collect()).unwrap_or_default();
            for (i, t) in l.tops.iter().enumerate() {
                if i > 0 && l.kind != "Input" {
                    break; // labels
                }
                let shape = fix_shape(given.get(i).cloned().unwrap_or_default(), layers, t);
                g.input(t, shape);
                cur.insert(t.clone(), t.clone());
                used.insert(t.clone());
            }
            continue;
        }
        let ins: Vec<String> = l.bottoms.iter().map(|b| {
            consumed.insert(b.clone());
            cur.get(b).cloned().ok_or_else(|| format!("layer {}: input blob {b} is not produced by an earlier layer", l.name))
        }).collect::<std::result::Result<_, _>>()?;
        let outs: Vec<String> = l.tops.iter().map(|t| define(t, &l.name, &mut used, &mut cur, &mut order)).collect();
        for t in &l.tops {
            consumed.remove(t);
        }
        lower_layer(&mut g, source, l, &ins, &outs).map_err(|e| format!("layer {} ({}): {e}", l.name, l.kind))?;
    }
    if g.inputs.is_empty() {
        return Err("the network declares no input".into());
    }
    for b in &order {
        if !consumed.contains(b) {
            if let Some(v) = cur.get(b) {
                g.output(&v.clone());
            }
        }
    }
    if g.outputs.is_empty() {
        return Err("the network has no output".into());
    }
    Ok(g.graph())
}

/// A missing input shape guessed from the first layer that reads it.
fn fix_shape(shape: Vec<i64>, layers: &[Layer], blob: &str) -> Vec<i64> {
    let mut s = shape;
    if !s.is_empty() {
        if s[0] <= 0 {
            s[0] = 1;
        }
        return s;
    }
    let first = layers.iter().find(|l| l.bottoms.iter().any(|b| b == blob));
    match first {
        Some(l) if l.kind == "InnerProduct" => {
            let k = l.blobs.first().map(|b| if l.p.msg("inner_product_param").is_some_and(|p| p.bool("transpose", false)) { b.0.first().copied().unwrap_or(1) } else { b.0.last().copied().unwrap_or(1) }).unwrap_or(1);
            vec![1, k]
        }
        Some(l) if l.kind == "Convolution" => {
            let c = l.blobs.first().and_then(|b| b.0.get(1).copied()).unwrap_or(3) * l.p.msg("convolution_param").map_or(1, |p| p.int("group", 1)).max(1);
            vec![1, c, 224, 224]
        }
        _ => vec![1, 3, 224, 224],
    }
}

fn lower_layer(g: &mut Net, source: &mut MemorySource, l: &Layer, ins: &[String], outs: &[String]) -> std::result::Result<(), String> {
    let x = ins.first().cloned().unwrap_or_default();
    let out = outs.first().cloned().unwrap_or_default();
    let blob = |i: usize| -> std::result::Result<&(Vec<i64>, Vec<f32>), String> { l.blobs.get(i).ok_or_else(|| format!("blob {i} is missing (no weights?)")) };
    let empty = Message::default();
    let param = |k: &str| l.p.msg(k).unwrap_or(&empty);
    match l.kind.as_str() {
        "Convolution" | "Deconvolution" => {
            let p = param("convolution_param");
            let k = pair(p, "kernel_size", "kernel_h", "kernel_w", 1);
            let s = pair(p, "stride", "stride_h", "stride_w", 1);
            let pd = pair(p, "pad", "pad_h", "pad_w", 0);
            let d = pair(p, "dilation", "dilation_h", "dilation_w", 1);
            let group = p.int("group", 1).max(1);
            let (ws, wv) = blob(0)?.clone();
            if ws.len() != 4 {
                return Err(format!("weights have shape {ws:?}, expected 4 dims"));
            }
            let w = g.weight(source, &blob_name(l, 0), ws.clone(), wv);
            let mut inputs = vec![x.clone(), w];
            if p.bool("bias_term", true) {
                if let Ok((bs, bv)) = blob(1).cloned() {
                    inputs.push(g.weight(source, &blob_name(l, 1), vec![numel(&bs) as i64], bv));
                }
            }
            let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            let attrs = obj! { "kernel_shape" => k.to_vec(), "strides" => s.to_vec(), "pads" => vec![pd[0], pd[1], pd[0], pd[1]], "dilations" => d.to_vec(), "group" => group };
            g.node(if l.kind == "Convolution" { "Conv" } else { "ConvTranspose" }, &refs, &[&out], attrs);
        }
        "InnerProduct" => {
            let p = param("inner_product_param");
            let axis = p.int("axis", 1);
            let (ws, wv) = blob(0)?.clone();
            let ws2 = if ws.len() == 4 { vec![ws[2], ws[3]] } else if ws.len() >= 2 { ws[ws.len() - 2..].to_vec() } else { return Err("bad weight shape".into()) };
            let w = g.weight(source, &blob_name(l, 0), ws2, wv);
            let flat = g.temp(&out);
            g.node("Flatten", &[&x], &[&flat], obj! { "axis" => axis });
            let mut inputs = vec![flat, w];
            if p.bool("bias_term", true) {
                if let Ok((bs, bv)) = blob(1).cloned() {
                    inputs.push(g.weight(source, &blob_name(l, 1), vec![numel(&bs) as i64], bv));
                }
            }
            let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            g.node("Gemm", &refs, &[&out], obj! { "transB" => i64::from(!p.bool("transpose", false)) });
        }
        "Pooling" => {
            let p = param("pooling_param");
            let max = matches!(p.str("pool").as_deref(), None | Some("MAX") | Some("0"));
            if matches!(p.str("pool").as_deref(), Some("STOCHASTIC") | Some("2")) {
                return Err("stochastic pooling".into());
            }
            if p.bool("global_pooling", false) {
                g.un(if max { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, &out);
            } else {
                let k = pair(p, "kernel_size", "kernel_h", "kernel_w", 1);
                let s = pair(p, "stride", "stride_h", "stride_w", 1);
                let pd = pair(p, "pad", "pad_h", "pad_w", 0);
                let ceil = !matches!(p.str("round_mode").as_deref(), Some("FLOOR") | Some("1"));
                let mut attrs = obj! { "kernel_shape" => k.to_vec(), "strides" => s.to_vec(), "pads" => vec![pd[0], pd[1], pd[0], pd[1]], "ceil_mode" => i64::from(ceil) };
                if !max {
                    attrs.insert("count_include_pad", 1);
                }
                g.node(if max { "MaxPool" } else { "AveragePool" }, &[&x], &[&out], attrs);
            }
        }
        "ReLU" => {
            let slope = param("relu_param").float("negative_slope", 0.0);
            if slope == 0.0 {
                g.un("Relu", &x, &out);
            } else {
                g.node("LeakyRelu", &[&x], &[&out], obj! { "alpha" => slope });
            }
        }
        "PReLU" => {
            let (_, v) = blob(0)?.clone();
            let n = v.len() as i64;
            let w = g.weight(source, &blob_name(l, 0), vec![n, 1, 1], v);
            g.bin("PRelu", &x, &w, &out);
        }
        "Sigmoid" => g.un("Sigmoid", &x, &out),
        "TanH" => g.un("Tanh", &x, &out),
        "AbsVal" => g.un("Abs", &x, &out),
        "BNLL" => g.un("Softplus", &x, &out),
        "ELU" => g.node("Elu", &[&x], &[&out], obj! { "alpha" => param("elu_param").float("alpha", 1.0) }),
        "Power" => {
            let p = param("power_param");
            let (pw, sc, sh) = (p.float("power", 1.0), p.float("scale", 1.0), p.float("shift", 0.0));
            let (a, b, c) = (g.scalar(sc), g.scalar(sh), g.scalar(pw));
            let (t1, t2) = (g.temp(&out), g.temp(&out));
            g.bin("Mul", &x, &a, &t1);
            g.bin("Add", &t1, &b, &t2);
            g.bin("Pow", &t2, &c, &out);
        }
        "LRN" => {
            let p = param("lrn_param");
            if matches!(p.str("norm_region").as_deref(), Some("WITHIN_CHANNEL") | Some("1")) {
                return Err("LRN within channel".into());
            }
            g.node("LRN", &[&x], &[&out], obj! { "size" => p.int("local_size", 5), "alpha" => p.float("alpha", 1.0), "beta" => p.float("beta", 0.75), "bias" => p.float("k", 1.0) });
        }
        "BatchNorm" => {
            let eps = param("batch_norm_param").float("eps", 1e-5);
            let (ms, mut mean) = blob(0)?.clone();
            let (_, mut var) = blob(1)?.clone();
            let sf = blob(2).ok().and_then(|b| b.1.first().copied()).unwrap_or(1.0);
            let k = if sf == 0.0 { 0.0 } else { 1.0 / sf };
            mean.iter_mut().for_each(|v| *v *= k);
            var.iter_mut().for_each(|v| *v *= k);
            let c = numel(&ms) as usize;
            if var.len() != c {
                return Err("mean and variance differ in size".into());
            }
            let m = g.weight(source, &format!("{}.mean_scaled", l.name), vec![c as i64], mean);
            let vv = g.weight(source, &format!("{}.variance_scaled", l.name), vec![c as i64], var);
            let one = g.constant(&format!("{}_one", l.name), vec![c as i64], vec![1.0; c]);
            let zero = g.constant(&format!("{}_zero", l.name), vec![c as i64], vec![0.0; c]);
            g.node("BatchNormalization", &[&x, &one, &zero, &m, &vv], &[&out], obj! { "epsilon" => eps });
        }
        "Scale" | "Bias" => {
            let is_scale = l.kind == "Scale";
            let p = param(if is_scale { "scale_param" } else { "bias_param" });
            if ins.len() > 1 {
                return Err("a scale/bias taken from a second input".into());
            }
            if p.int("axis", 1) != 1 {
                return Err("axis other than 1".into());
            }
            let mut cur = x.clone();
            let mut k = 0;
            if is_scale {
                let (s, v) = blob(0)?.clone();
                let w = g.weight(source, &blob_name(l, 0), with_trailing(&s), v);
                let t = if p.bool("bias_term", false) { g.temp(&out) } else { out.clone() };
                g.bin("Mul", &cur, &w, &t);
                cur = t;
                k = 1;
            }
            if !is_scale || p.bool("bias_term", false) {
                let (s, v) = blob(k)?.clone();
                let b = g.weight(source, &blob_name(l, k), with_trailing(&s), v);
                g.bin("Add", &cur, &b, &out);
            }
        }
        "Eltwise" => {
            let p = param("eltwise_param");
            let op = p.str("operation").unwrap_or_else(|| "SUM".into());
            let coeff: Vec<f32> = p.f64s("coeff").into_iter().map(|v| v as f32).collect();
            let mut terms: Vec<String> = Vec::new();
            for (i, v) in ins.iter().enumerate() {
                match coeff.get(i) {
                    Some(&c) if c != 1.0 && matches!(op.as_str(), "SUM" | "1") => {
                        let s = g.scalar(c);
                        let t = g.temp(&out);
                        g.bin("Mul", v, &s, &t);
                        terms.push(t);
                    }
                    _ => terms.push(v.clone()),
                }
            }
            let onnx = match op.as_str() {
                "SUM" | "1" => "Sum",
                "PROD" | "0" => "Mul",
                "MAX" | "2" => "Max",
                other => return Err(format!("operation {other}")),
            };
            if onnx == "Mul" {
                let mut acc = terms.first().cloned().unwrap_or_default();
                for (i, t) in terms.iter().enumerate().skip(1) {
                    let o = if i + 1 == terms.len() { out.clone() } else { g.temp(&out) };
                    g.bin("Mul", &acc, t, &o);
                    acc = o;
                }
                if terms.len() == 1 {
                    g.un("Identity", &acc, &out);
                }
            } else {
                let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
                g.node(onnx, &refs, &[&out], Json::object());
            }
        }
        "Concat" => {
            let p = param("concat_param");
            let axis = if p.has("axis") { p.int("axis", 1) } else { p.int("concat_dim", 1) };
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&out], obj! { "axis" => axis });
        }
        "Softmax" => g.node("Softmax", &[&x], &[&out], obj! { "axis" => param("softmax_param").int("axis", 1) }),
        "Dropout" => g.un("Identity", &x, &out),
        "Split" => {
            for o in outs {
                g.un("Identity", &x, o);
            }
        }
        "Flatten" => {
            let p = param("flatten_param");
            if p.int("end_axis", -1) != -1 {
                return Err("flatten with an end axis".into());
            }
            g.node("Flatten", &[&x], &[&out], obj! { "axis" => p.int("axis", 1) });
        }
        "Reshape" => {
            let p = param("reshape_param");
            if p.int("axis", 0) != 0 || p.int("num_axes", -1) != -1 {
                return Err("reshape of a sub-range of axes".into());
            }
            let dims = p.msg("shape").map(|s| s.ints("dim")).unwrap_or_default();
            g.reshape(&x, &dims, &out);
        }
        "Slice" => {
            let p = param("slice_param");
            let axis = if p.has("axis") { p.int("axis", 1) } else { p.int("slice_dim", 1) };
            let points = p.ints("slice_point");
            if points.is_empty() {
                let refs: Vec<&str> = outs.iter().map(String::as_str).collect();
                g.node("Split", &[&x], &refs, obj! { "axis" => axis, "num_outputs" => outs.len() as i64 });
            } else {
                if points.len() + 1 != outs.len() {
                    return Err("slice points and tops differ in number".into());
                }
                for (i, o) in outs.iter().enumerate() {
                    let start = if i == 0 { 0 } else { points[i - 1] };
                    let end = points.get(i).copied().unwrap_or(i64::MAX / 2);
                    let (s, e, a) = (g.ints(&[start]), g.ints(&[end]), g.ints(&[axis]));
                    g.node("Slice", &[&x, &s, &e, &a], &[o], Json::object());
                }
            }
        }
        "Crop" => {
            let Some(ref_blob) = ins.get(1) else {
                return Err("Crop needs two bottom blobs (input and reference shape)".into());
            };
            let p = param("crop_param");
            let axis = p.int("axis", 2);
            let offsets = p.ints("offset");
            // crop_dims = ref.shape[axis..], rank = len(ref.shape), norm_axis = rank - len(crop_dims)
            let (full_shape, crop_dims, rank_t, k_t, norm_ax, axes) = (
                g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out),
            );
            g.node("Shape", &[ref_blob], &[&full_shape], Json::object());
            g.node("Shape", &[ref_blob], &[&crop_dims], obj! { "start" => axis });
            g.node("Shape", &[&full_shape], &[&rank_t], Json::object());
            g.node("Shape", &[&crop_dims], &[&k_t], Json::object());
            g.bin("Sub", &rank_t, &k_t, &norm_ax);
            let one = g.scalar(1.0);
            g.node("Range", &[&norm_ax, &rank_t, &one], &[&axes], Json::object());
            let starts = if offsets.len() <= 1 {
                let off = offsets.first().copied().unwrap_or(0) as f32;
                let (zero, off_s, zs, st) = (g.scalar(0.0), g.scalar(off), g.temp(&out), g.temp(&out));
                g.bin("Mul", &crop_dims, &zero, &zs);
                g.bin("Add", &zs, &off_s, &st);
                st
            } else {
                g.ints(&offsets)
            };
            let ends = g.temp(&out);
            g.bin("Add", &starts, &crop_dims, &ends);
            g.node("Slice", &[&x, &starts, &ends, &axes], &[&out], Json::object());
        }
        "MVN" => {
            let p = param("mvn_param");
            let norm_var = p.bool("normalize_variance", true);
            let across = p.bool("across_channels", false);
            let eps = p.float("eps", 1e-9);
            // Reduce over axes [start..rank]: [1..rank] when across_channels, else [2..rank].
            let (full_shape, rank_t, axes) = (g.temp(&out), g.temp(&out), g.temp(&out));
            g.node("Shape", &[&x], &[&full_shape], Json::object());
            g.node("Shape", &[&full_shape], &[&rank_t], Json::object());
            let start_ax = g.scalar(if across { 1.0 } else { 2.0 });
            let one = g.scalar(1.0);
            g.node("Range", &[&start_ax, &rank_t, &one], &[&axes], Json::object());
            let mean = g.temp(&out);
            g.node("ReduceMean", &[&x, &axes], &[&mean], obj! { "keepdims" => 1 });
            if !norm_var {
                g.bin("Sub", &x, &mean, &out);
            } else {
                // Caffe mvn_layer.cpp: (x - mean) / (sqrt(mean((x - mean)^2)) + eps)
                let (centered, sq, var, std, denom) = (g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out), g.temp(&out));
                g.bin("Sub", &x, &mean, &centered);
                g.bin("Mul", &centered, &centered, &sq);
                g.node("ReduceMean", &[&sq, &axes], &[&var], obj! { "keepdims" => 1 });
                g.un("Sqrt", &var, &std);
                let eps_s = g.scalar(eps);
                g.bin("Add", &std, &eps_s, &denom);
                g.bin("Div", &centered, &denom, &out);
            }
        }
        "Embed" => {
            let p = param("embed_param");
            let (ws, wv) = blob(0)?.clone();
            let ws2 = if ws.len() == 4 {
                vec![ws[2], ws[3]]
            } else if ws.len() >= 2 {
                ws[ws.len() - 2..].to_vec()
            } else {
                return Err(format!("Embed weights have shape {ws:?}, expected at least 2 dims"));
            };
            let w = g.weight(source, &blob_name(l, 0), ws2, wv);
            let idx = g.temp(&out);
            g.node("Cast", &[&x], &[&idx], obj! { "to" => 7 });
            let has_bias = p.bool("bias_term", true) && blob(1).is_ok();
            let gather_out = if has_bias { g.temp(&out) } else { out.clone() };
            g.node("Gather", &[&w, &idx], &[&gather_out], obj! { "axis" => 0 });
            if has_bias {
                let (bs, bv) = blob(1)?.clone();
                let b = g.weight(source, &blob_name(l, 1), vec![numel(&bs) as i64], bv);
                g.bin("Add", &gather_out, &b, &out);
            }
        }
        "RNN" => {
            // Caffe RNNLayer: bottoms = [x, cont, (x_static), (h_0 if expose_hidden)]
            // blobs = [W_xh (H,I), b_h (H), (W_xh_static (H,I_s)), W_hh (H,H), W_ho (H,H), b_o (H)]
            if ins.len() < 2 {
                return Err("RNN requires at least 2 bottom blobs (x, cont)".into());
            }
            let p = param("recurrent_param");
            let expose_hidden = p.bool("expose_hidden", false);
            let cont = ins[1].clone();
            let (x_static, h0): (Option<&String>, Option<&String>) = if expose_hidden {
                match ins.len() {
                    4.. => (Some(&ins[2]), Some(&ins[3])),
                    3 => (None, Some(&ins[2])),
                    _ => (None, None),
                }
            } else {
                (ins.get(2), None)
            };
            let has_static = x_static.is_some();
            let (wxh_s, wxh_v) = blob(0)?.clone();
            let (_, bh_v) = blob(1)?.clone();
            let h = p.int("num_output", wxh_s.first().copied().unwrap_or(0));
            if !(1..=(1 << 16)).contains(&h) || wxh_v.is_empty() || wxh_v.len() % (h as usize) != 0 {
                return Err(format!("invalid RNN W_xh shape {wxh_s:?} for hidden size {h}"));
            }
            let in_dim = (wxh_v.len() / (h as usize)) as i64;
            let mut bi = 2usize;
            let static_blob = if has_static {
                let b = blob(bi)?.clone();
                bi += 1;
                Some(b)
            } else {
                None
            };
            let (_, whh_v) = blob(bi)?.clone();
            let (_, who_v) = blob(bi + 1)?.clone();
            let (_, bo_v) = blob(bi + 2)?.clone();
            if whh_v.len() != (h * h) as usize || who_v.len() != (h * h) as usize || bh_v.len() != h as usize || bo_v.len() != h as usize {
                return Err("RNN weight/bias blob size mismatch".into());
            }
            let w_name = g.weight(source, &format!("{}.W_xh", l.name), vec![1, h, in_dim], wxh_v);
            let r_name = g.weight(source, &format!("{}.W_hh", l.name), vec![1, h, h], whh_v);
            let mut b_full = bh_v;
            b_full.extend(vec![0f32; h as usize]);
            let b_name = g.weight(source, &format!("{}.b_h", l.name), vec![1, 2 * h], b_full);
            // Reshape x -> [T, N, I] using Shape(cont) = [T, N] + [I]
            let (tn_sh, i_sh, x_sh, x3d) = (g.temp(&out), g.ints(&[in_dim]), g.temp(&out), g.temp(&out));
            g.node("Shape", &[&cont], &[&tn_sh], Json::object());
            g.node("Concat", &[&tn_sh, &i_sh], &[&x_sh], obj! { "axis" => 0 });
            g.node("Reshape", &[&x, &x_sh], &[&x3d], Json::object());
            let mut rin = vec![x3d, w_name, r_name, b_name, String::new()];
            let h0_3d = if let Some(h0_in) = h0 {
                let t = g.temp(&out);
                g.reshape(h0_in, &[1, -1, h], &t);
                t
            } else {
                String::new()
            };
            rin.push(h0_3d); // 5: initial_h
            rin.push(String::new()); // 6: initial_c
            rin.push(String::new()); // 7: P
            rin.push(cont); // 8: cont
            if let (Some(xs_in), Some((_, ws_v))) = (x_static, static_blob) {
                if ws_v.is_empty() || ws_v.len() % (h as usize) != 0 {
                    return Err("RNN W_xh_static blob size mismatch".into());
                }
                let is_dim = (ws_v.len() / (h as usize)) as i64;
                let ws_t = transpose_2d(&ws_v, h as usize, is_dim as usize)?;
                let ws_name = g.weight(source, &format!("{}.W_xh_static_T", l.name), vec![is_dim, h], ws_t);
                let (xs_flat, sb) = (g.temp(&out), g.temp(&out));
                g.reshape(xs_in, &[-1, is_dim], &xs_flat);
                g.bin("MatMul", &xs_flat, &ws_name, &sb);
                rin.push(sb); // 9: static_bias [N, H]
            }
            let (y4d, yh3d) = (g.temp(&out), g.temp(&out));
            let rr: Vec<&str> = rin.iter().map(String::as_str).collect();
            g.node("RNN", &rr, &[&y4d, &yh3d], obj! { "hidden_size" => h, "activations" => vec!["Tanh"] });
            // h_seq = Squeeze(y4d, axis=1) -> [T, N, H]; o = Tanh(h_seq @ W_ho^T + b_o)
            let (h_seq, proj, pre_o) = (g.temp(&out), g.temp(&out), g.temp(&out));
            let ax1 = g.ints(&[1]);
            g.node("Squeeze", &[&y4d, &ax1], &[&h_seq], Json::object());
            let who_t = transpose_2d(&who_v, h as usize, h as usize)?;
            let who_name = g.weight(source, &format!("{}.W_ho_T", l.name), vec![h, h], who_t);
            let bo_name = g.weight(source, &format!("{}.b_o", l.name), vec![h], bo_v);
            g.bin("MatMul", &h_seq, &who_name, &proj);
            g.bin("Add", &proj, &bo_name, &pre_o);
            g.un("Tanh", &pre_o, &out);
            if expose_hidden {
                if let Some(h_out) = outs.get(1) {
                    g.un("Identity", &yh3d, h_out);
                }
            }
        }
        "LSTM" => {
            // Caffe LSTMLayer: bottoms = [x, cont, (x_static), (h_0, c_0 if expose_hidden)]
            // blobs = [W_xc (4H,I), b_c (4H), (W_xc_static (4H,I_s)), W_hc (4H,H)]
            // Caffe gate order is [i, f, o, g]; ONNX LSTM gate order is [i, o, f, g].
            if ins.len() < 2 {
                return Err("LSTM requires at least 2 bottom blobs (x, cont)".into());
            }
            let p = param("recurrent_param");
            let expose_hidden = p.bool("expose_hidden", false);
            let cont = ins[1].clone();
            let (x_static, h0, c0): (Option<&String>, Option<&String>, Option<&String>) = if expose_hidden {
                match ins.len() {
                    5.. => (Some(&ins[2]), Some(&ins[3]), Some(&ins[4])),
                    4 => (None, Some(&ins[2]), Some(&ins[3])),
                    _ => (None, None, None),
                }
            } else {
                (ins.get(2), None, None)
            };
            let has_static = x_static.is_some();
            let (wxc_s, wxc_v) = blob(0)?.clone();
            let (_, bc_v) = blob(1)?.clone();
            let h = p.int("num_output", wxc_s.first().copied().unwrap_or(0) / 4);
            if !(1..=(1 << 16)).contains(&h) || wxc_v.is_empty() || wxc_v.len() % (4 * h as usize) != 0 {
                return Err(format!("invalid LSTM W_xc shape {wxc_s:?} for hidden size {h}"));
            }
            let in_dim = (wxc_v.len() / (4 * h as usize)) as i64;
            let mut bi = 2usize;
            let static_blob = if has_static {
                let b = blob(bi)?.clone();
                bi += 1;
                Some(b)
            } else {
                None
            };
            let (_, whc_v) = blob(bi)?.clone();
            if whc_v.len() != (4 * h * h) as usize || bc_v.len() != (4 * h) as usize {
                return Err("LSTM weight/bias blob size mismatch".into());
            }
            // Reorder gates from Caffe [i, f, o, g] -> ONNX [i, o, f, g]
            let wxc_onnx = reorder_ifog_to_iofg(&wxc_v, h as usize, in_dim as usize)?;
            let whc_onnx = reorder_ifog_to_iofg(&whc_v, h as usize, h as usize)?;
            let mut b_full = reorder_ifog_to_iofg(&bc_v, h as usize, 1)?;
            b_full.extend(vec![0f32; 4 * h as usize]);
            let w_name = g.weight(source, &format!("{}.W_xc", l.name), vec![1, 4 * h, in_dim], wxc_onnx);
            let r_name = g.weight(source, &format!("{}.W_hc", l.name), vec![1, 4 * h, h], whc_onnx);
            let b_name = g.weight(source, &format!("{}.b_c", l.name), vec![1, 8 * h], b_full);
            let (tn_sh, i_sh, x_sh, x3d) = (g.temp(&out), g.ints(&[in_dim]), g.temp(&out), g.temp(&out));
            g.node("Shape", &[&cont], &[&tn_sh], Json::object());
            g.node("Concat", &[&tn_sh, &i_sh], &[&x_sh], obj! { "axis" => 0 });
            g.node("Reshape", &[&x, &x_sh], &[&x3d], Json::object());
            let mut rin = vec![x3d, w_name, r_name, b_name, String::new()];
            let h0_3d = if let Some(h0_in) = h0 {
                let t = g.temp(&out);
                g.reshape(h0_in, &[1, -1, h], &t);
                t
            } else {
                String::new()
            };
            let c0_3d = if let Some(c0_in) = c0 {
                let t = g.temp(&out);
                g.reshape(c0_in, &[1, -1, h], &t);
                t
            } else {
                String::new()
            };
            rin.push(h0_3d); // 5: initial_h
            rin.push(c0_3d); // 6: initial_c
            rin.push(String::new()); // 7: P
            rin.push(cont); // 8: cont
            if let (Some(xs_in), Some((_, ws_v))) = (x_static, static_blob) {
                if ws_v.is_empty() || ws_v.len() % (4 * h as usize) != 0 {
                    return Err("LSTM W_xc_static blob size mismatch".into());
                }
                let is_dim = (ws_v.len() / (4 * h as usize)) as i64;
                let ws_onnx = reorder_ifog_to_iofg(&ws_v, h as usize, is_dim as usize)?;
                let ws_t = transpose_2d(&ws_onnx, (4 * h) as usize, is_dim as usize)?;
                let ws_name = g.weight(source, &format!("{}.W_xc_static_T", l.name), vec![is_dim, 4 * h], ws_t);
                let (xs_flat, sb) = (g.temp(&out), g.temp(&out));
                g.reshape(xs_in, &[-1, is_dim], &xs_flat);
                g.bin("MatMul", &xs_flat, &ws_name, &sb);
                rin.push(sb); // 9: static_bias [N, 4H]
            }
            let (y4d, yh3d, yc3d) = (g.temp(&out), g.temp(&out), g.temp(&out));
            let rr: Vec<&str> = rin.iter().map(String::as_str).collect();
            g.node("LSTM", &rr, &[&y4d, &yh3d, &yc3d], obj! { "hidden_size" => h });
            let ax1 = g.ints(&[1]);
            g.node("Squeeze", &[&y4d, &ax1], &[&out], Json::object());
            if expose_hidden {
                if let Some(h_out) = outs.get(1) {
                    g.un("Identity", &yh3d, h_out);
                }
                if let Some(c_out) = outs.get(2) {
                    g.un("Identity", &yc3d, c_out);
                }
            }
        }
        other => return Err(format!("layer type {other} is not run")),
    }
    Ok(())
}

/// Reorder a `[4*H, cols]` matrix/vector from Caffe gate order `[i, f, o, g]` to ONNX `[i, o, f, g]`.
fn reorder_ifog_to_iofg(src: &[f32], h: usize, cols: usize) -> std::result::Result<Vec<f32>, String> {
    let chunk = h.checked_mul(cols).ok_or_else(|| "recurrent gate matrix size overflow".to_string())?;
    let total = chunk.checked_mul(4).ok_or_else(|| "recurrent gate matrix size overflow".to_string())?;
    if src.len() < total {
        return Err(format!("recurrent gate matrix too short: {} < {total}", src.len()));
    }
    let mut out = Vec::with_capacity(total);
    for g in [0usize, 2, 1, 3] {
        out.extend_from_slice(&src[g * chunk..(g + 1) * chunk]);
    }
    Ok(out)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> std::result::Result<Vec<f32>, String> {
    let total = rows.checked_mul(cols).ok_or_else(|| "transpose matrix size overflow".to_string())?;
    if src.len() < total {
        return Err(format!("transpose matrix too short: {} < {total}", src.len()));
    }
    let mut out = vec![0f32; total];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    Ok(out)
}

/// A per-channel parameter [C] as [C, 1, 1] so it broadcasts over NCHW (and [C] for 2-D inputs: rank-agnostic via
/// trailing ones matching an image; vectors stay as is for 2-D inputs only when C is the last axis).
fn with_trailing(s: &[i64]) -> Vec<i64> {
    let mut v = s.to_vec();
    if v.len() == 1 {
        v.extend([1, 1]);
    }
    v
}
