//! TensorFlow Lite (`.tflite`): a FlatBuffer holding tensors, buffers and a list of operators.
//!
//! Tensors with constant data become ModelDive tensors (stored values, quantisation parameters in
//! the note). The operators are lowered to an ONNX-style graph so `engine::graph` can run them:
//! TFLite is NHWC, so convolutions and pools are wrapped in transposes to NCHW and back, and
//! filters (OHWI) are transposed to OIHW by constant Transpose nodes.

use std::path::Path;

use super::memory::{decode_exact, read_file, MemorySource};
use crate::codec::flatbuf::{self, Table};
use crate::{bail, obj, Json, Result, Storage};

pub fn is_tflite(bytes: &[u8]) -> bool {
    flatbuf::identifier(bytes) == Some(b"TFL3")
}

pub fn tensor_type(code: u8) -> (&'static str, Option<Storage>) {
    match code {
        0 => ("float32", Some(Storage::F32)),
        1 => ("float16", Some(Storage::F16)),
        2 => ("int32", Some(Storage::I32)),
        3 => ("uint8", Some(Storage::U8)),
        4 => ("int64", Some(Storage::I64)),
        5 => ("string", None),
        6 => ("bool", Some(Storage::Bool)),
        7 => ("int16", Some(Storage::I16)),
        8 => ("complex64", Some(Storage::C64)),
        9 => ("int8", Some(Storage::I8)),
        10 => ("float64", Some(Storage::F64)),
        11 => ("complex128", Some(Storage::C128)),
        12 => ("uint64", Some(Storage::U64)),
        13 => ("resource", None),
        14 => ("variant", None),
        15 => ("uint32", Some(Storage::U32)),
        16 => ("uint16", Some(Storage::U16)),
        17 => ("int4", None),
        18 => ("bfloat16", Some(Storage::BF16)),
        19 => ("int2", None),
        20 => ("uint4", None),
        21 => ("float8_e4m3fn", Some(Storage::F8E4M3)),
        22 => ("float8_e5m2", Some(Storage::F8E5M2)),
        _ => ("unknown", None),
    }
}

/// Names of the builtin operators ModelDive knows (TFLite schema `BuiltinOperator`).
/// Names from TensorFlow's `schema.fbs` (BuiltinOperator, checked 2026-11-11).
pub fn builtin_name(code: i32) -> String {
    let name = match code {
        0 => "ADD",
        1 => "AVERAGE_POOL_2D",
        2 => "CONCATENATION",
        3 => "CONV_2D",
        4 => "DEPTHWISE_CONV_2D",
        5 => "DEPTH_TO_SPACE",
        6 => "DEQUANTIZE",
        7 => "EMBEDDING_LOOKUP",
        8 => "FLOOR",
        9 => "FULLY_CONNECTED",
        10 => "HASHTABLE_LOOKUP",
        11 => "L2_NORMALIZATION",
        12 => "L2_POOL_2D",
        13 => "LOCAL_RESPONSE_NORMALIZATION",
        14 => "LOGISTIC",
        15 => "LSH_PROJECTION",
        16 => "LSTM",
        17 => "MAX_POOL_2D",
        18 => "MUL",
        19 => "RELU",
        20 => "RELU_N1_TO_1",
        21 => "RELU6",
        22 => "RESHAPE",
        23 => "RESIZE_BILINEAR",
        24 => "RNN",
        25 => "SOFTMAX",
        26 => "SPACE_TO_DEPTH",
        27 => "SVDF",
        28 => "TANH",
        29 => "CONCAT_EMBEDDINGS",
        30 => "SKIP_GRAM",
        31 => "CALL",
        32 => "CUSTOM",
        33 => "EMBEDDING_LOOKUP_SPARSE",
        34 => "PAD",
        35 => "UNIDIRECTIONAL_SEQUENCE_RNN",
        36 => "GATHER",
        37 => "BATCH_TO_SPACE_ND",
        38 => "SPACE_TO_BATCH_ND",
        39 => "TRANSPOSE",
        40 => "MEAN",
        41 => "SUB",
        42 => "DIV",
        43 => "SQUEEZE",
        44 => "UNIDIRECTIONAL_SEQUENCE_LSTM",
        45 => "STRIDED_SLICE",
        46 => "BIDIRECTIONAL_SEQUENCE_RNN",
        47 => "EXP",
        48 => "TOPK_V2",
        49 => "SPLIT",
        50 => "LOG_SOFTMAX",
        51 => "DELEGATE",
        52 => "BIDIRECTIONAL_SEQUENCE_LSTM",
        53 => "CAST",
        54 => "PRELU",
        55 => "MAXIMUM",
        56 => "ARG_MAX",
        57 => "MINIMUM",
        58 => "LESS",
        59 => "NEG",
        60 => "PADV2",
        61 => "GREATER",
        62 => "GREATER_EQUAL",
        63 => "LESS_EQUAL",
        64 => "SELECT",
        65 => "SLICE",
        66 => "SIN",
        67 => "TRANSPOSE_CONV",
        68 => "SPARSE_TO_DENSE",
        69 => "TILE",
        70 => "EXPAND_DIMS",
        71 => "EQUAL",
        72 => "NOT_EQUAL",
        73 => "LOG",
        74 => "SUM",
        75 => "SQRT",
        76 => "RSQRT",
        77 => "SHAPE",
        78 => "POW",
        79 => "ARG_MIN",
        80 => "FAKE_QUANT",
        81 => "REDUCE_PROD",
        82 => "REDUCE_MAX",
        83 => "PACK",
        84 => "LOGICAL_OR",
        85 => "ONE_HOT",
        86 => "LOGICAL_AND",
        87 => "LOGICAL_NOT",
        88 => "UNPACK",
        89 => "REDUCE_MIN",
        90 => "FLOOR_DIV",
        91 => "REDUCE_ANY",
        92 => "SQUARE",
        93 => "ZEROS_LIKE",
        94 => "FILL",
        95 => "FLOOR_MOD",
        96 => "RANGE",
        97 => "RESIZE_NEAREST_NEIGHBOR",
        98 => "LEAKY_RELU",
        99 => "SQUARED_DIFFERENCE",
        100 => "MIRROR_PAD",
        101 => "ABS",
        102 => "SPLIT_V",
        103 => "UNIQUE",
        104 => "CEIL",
        105 => "REVERSE_V2",
        106 => "ADD_N",
        107 => "GATHER_ND",
        108 => "COS",
        109 => "WHERE",
        110 => "RANK",
        111 => "ELU",
        112 => "REVERSE_SEQUENCE",
        113 => "MATRIX_DIAG",
        114 => "QUANTIZE",
        115 => "MATRIX_SET_DIAG",
        116 => "ROUND",
        117 => "HARD_SWISH",
        118 => "IF",
        119 => "WHILE",
        120 => "NON_MAX_SUPPRESSION_V4",
        121 => "NON_MAX_SUPPRESSION_V5",
        122 => "SCATTER_ND",
        123 => "SELECT_V2",
        124 => "DENSIFY",
        125 => "SEGMENT_SUM",
        126 => "BATCH_MATMUL",
        127 => "PLACEHOLDER_FOR_GREATER_OP_CODES",
        128 => "CUMSUM",
        129 => "CALL_ONCE",
        130 => "BROADCAST_TO",
        131 => "RFFT2D",
        132 => "CONV_3D",
        133 => "IMAG",
        134 => "REAL",
        135 => "COMPLEX_ABS",
        136 => "HASHTABLE",
        137 => "HASHTABLE_FIND",
        138 => "HASHTABLE_IMPORT",
        139 => "HASHTABLE_SIZE",
        140 => "REDUCE_ALL",
        141 => "CONV_3D_TRANSPOSE",
        142 => "VAR_HANDLE",
        143 => "READ_VARIABLE",
        144 => "ASSIGN_VARIABLE",
        145 => "BROADCAST_ARGS",
        146 => "RANDOM_STANDARD_NORMAL",
        147 => "BUCKETIZE",
        148 => "RANDOM_UNIFORM",
        149 => "MULTINOMIAL",
        150 => "GELU",
        151 => "DYNAMIC_UPDATE_SLICE",
        152 => "RELU_0_TO_1",
        153 => "UNSORTED_SEGMENT_PROD",
        154 => "UNSORTED_SEGMENT_MAX",
        155 => "UNSORTED_SEGMENT_SUM",
        156 => "ATAN2",
        157 => "UNSORTED_SEGMENT_MIN",
        158 => "SIGN",
        159 => "BITCAST",
        160 => "BITWISE_XOR",
        161 => "RIGHT_SHIFT",
        162 => "STABLEHLO_LOGISTIC",
        163 => "STABLEHLO_ADD",
        164 => "STABLEHLO_DIVIDE",
        165 => "STABLEHLO_MULTIPLY",
        166 => "STABLEHLO_MAXIMUM",
        167 => "STABLEHLO_RESHAPE",
        168 => "STABLEHLO_CLAMP",
        169 => "STABLEHLO_CONCATENATE",
        170 => "STABLEHLO_BROADCAST_IN_DIM",
        171 => "STABLEHLO_CONVOLUTION",
        172 => "STABLEHLO_SLICE",
        173 => "STABLEHLO_CUSTOM_CALL",
        174 => "STABLEHLO_REDUCE",
        175 => "STABLEHLO_ABS",
        176 => "STABLEHLO_AND",
        177 => "STABLEHLO_COSINE",
        178 => "STABLEHLO_EXPONENTIAL",
        179 => "STABLEHLO_FLOOR",
        180 => "STABLEHLO_LOG",
        181 => "STABLEHLO_MINIMUM",
        182 => "STABLEHLO_NEGATE",
        183 => "STABLEHLO_OR",
        184 => "STABLEHLO_POWER",
        185 => "STABLEHLO_REMAINDER",
        186 => "STABLEHLO_RSQRT",
        187 => "STABLEHLO_SELECT",
        188 => "STABLEHLO_SUBTRACT",
        189 => "STABLEHLO_TANH",
        190 => "STABLEHLO_SCATTER",
        191 => "STABLEHLO_COMPARE",
        192 => "STABLEHLO_CONVERT",
        193 => "STABLEHLO_DYNAMIC_SLICE",
        194 => "STABLEHLO_DYNAMIC_UPDATE_SLICE",
        195 => "STABLEHLO_PAD",
        196 => "STABLEHLO_IOTA",
        197 => "STABLEHLO_DOT_GENERAL",
        198 => "STABLEHLO_REDUCE_WINDOW",
        199 => "STABLEHLO_SORT",
        200 => "STABLEHLO_WHILE",
        201 => "STABLEHLO_GATHER",
        202 => "STABLEHLO_TRANSPOSE",
        203 => "DILATE",
        204 => "STABLEHLO_RNG_BIT_GENERATOR",
        205 => "REDUCE_WINDOW",
        206 => "STABLEHLO_COMPOSITE",
        207 => "STABLEHLO_SHIFT_LEFT",
        208 => "STABLEHLO_CBRT",
        209 => "STABLEHLO_CASE",
        _ => return format!("BUILTIN_{code}"),
    };
    name.to_string()
}

struct Tensor {
    name: String,
    shape: Vec<i64>,
    dtype: &'static str,
    constant: bool,
    scale: Vec<f32>,
    zero: Vec<i64>,
    /// The axis per-axis scales run along (`QuantizationParameters.quantized_dimension`).
    qdim: usize,
    /// Imaginary part for constant complex64 / complex128 buffers (used by REAL / IMAG / COMPLEX_ABS).
    imag: Option<Vec<f32>>,
}

impl Tensor {
    /// The integer range of a quantised activation tensor, None for float or constant tensors.
    fn qrange(&self) -> Option<(f32, f32)> {
        if self.constant || self.scale.is_empty() {
            return None;
        }
        match self.dtype {
            "int2" => Some((-2.0, 1.0)),
            "int4" => Some((-8.0, 7.0)),
            "uint4" => Some((0.0, 15.0)),
            "int8" => Some((-128.0, 127.0)),
            "uint8" => Some((0.0, 255.0)),
            "int16" => Some((-32768.0, 32767.0)),
            _ => None,
        }
    }
}

/// The graph being built: nodes and extra constants.
struct Lower {
    nodes: Vec<Json>,
    consts: Vec<(String, Vec<u64>, Vec<f32>)>,
    count: usize,
}

impl Lower {
    fn node(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json) {
        let name = format!("{op}_{}", self.nodes.len());
        self.nodes.push(obj! { "name" => name, "op" => op, "inputs" => inputs.to_vec(), "outputs" => outputs.to_vec(), "attrs" => attrs });
    }
    fn temp(&mut self, hint: &str) -> String {
        self.count += 1;
        format!("{hint}__t{}", self.count)
    }
    fn constant(&mut self, hint: &str, shape: Vec<u64>, values: Vec<f32>) -> String {
        let name = self.temp(hint);
        self.consts.push((name.clone(), shape, values));
        name
    }
    fn transpose(&mut self, x: &str, perm: &[i64]) -> String {
        let out = self.temp(x);
        self.node("Transpose", &[x], &[&out], obj! { "perm" => perm.to_vec() });
        out
    }
    /// Clip with its bounds as constant inputs (opset 11 and later).
    fn clip(&mut self, x: &str, out: &str, lo: f32, hi: f32) {
        let a = self.constant("lo", vec![], vec![lo]);
        let b = self.constant("hi", vec![], vec![hi]);
        self.node("Clip", &[x, &a, &b], &[out], Json::object());
    }
    /// Apply a fused activation (TFLite `ActivationFunctionType`) to `x`, writing `out`.
    fn activation(&mut self, x: &str, out: &str, code: u8) {
        match code {
            1 => self.node("Relu", &[x], &[out], Json::object()),
            2 => self.clip(x, out, -1.0, 1.0),
            3 => self.clip(x, out, 0.0, 6.0),
            4 => self.node("Tanh", &[x], &[out], Json::object()),
            _ => self.node("Identity", &[x], &[out], Json::object()),
        }
    }
    /// Snap a real-valued `x` onto a quantised tensor's grid the way TFLite's integer kernels
    /// do: q = clamp(round_half_away(x / scale) + zero, lo, hi). `integer` writes q itself,
    /// otherwise the real value (q - zero) * scale.
    fn fake_quant(&mut self, x: &str, out: &str, scale: f32, zero: f32, (lo, hi): (f32, f32), integer: bool) {
        let s = self.constant("q_scale", vec![], vec![scale]);
        let half = self.constant("q_half", vec![], vec![0.5]);
        let z = self.constant("q_zero", vec![], vec![zero]);
        let [v, a, a2, f, sg, r, q] = [0; 7].map(|_| self.temp(out));
        self.node("Div", &[x, &s], &[&v], Json::object());
        self.node("Abs", &[&v], &[&a], Json::object());
        self.node("Add", &[&a, &half], &[&a2], Json::object());
        self.node("Floor", &[&a2], &[&f], Json::object());
        self.node("Sign", &[&v], &[&sg], Json::object());
        self.node("Mul", &[&f, &sg], &[&r], Json::object());
        self.node("Add", &[&r, &z], &[&q], Json::object());
        if integer {
            self.clip(&q, out, lo, hi);
        } else {
            let c = self.temp(out);
            self.clip(&q, &c, lo, hi);
            let d = self.temp(out);
            self.node("Sub", &[&c, &z], &[&d], Json::object());
            self.node("Mul", &[&d, &s], &[out], Json::object());
        }
    }
}

/// TF "SAME" padding for one spatial axis: (begin, end).
fn same_pad(input: i64, kernel: i64, stride: i64, dilation: i64) -> (i64, i64) {
    let stride = stride.max(1);
    let out = input.saturating_add(stride - 1) / stride;
    let k = kernel.saturating_sub(1).saturating_mul(dilation).saturating_add(1);
    let total = out.saturating_sub(1).saturating_mul(stride).saturating_add(k).saturating_sub(input).max(0);
    (total / 2, total - total / 2)
}

pub fn open(path: &Path) -> Result<MemorySource> {
    if let Ok(map) = crate::map::Mapping::open(path) {
        if (map.bytes().len() as u64) <= super::memory::MAX_MEMORY_FILE {
            return parse(path, map.bytes());
        }
    }
    let bytes = read_file(path)?;
    parse(path, &bytes)
}

pub fn parse(path: &Path, bytes: &[u8]) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    if !is_tflite(bytes) {
        bail!("{name} is not a TensorFlow Lite file (no TFL3 identifier)");
    }
    let Some(model) = flatbuf::root(bytes) else { bail!("{name}: corrupt TensorFlow Lite header") };
    let codes: Vec<(i32, Option<String>)> = model
        .tables(1)
        .iter()
        .map(|c| {
            let code = c.i32(3, 0).max(c.u8(0, 0) as i8 as i32);
            (code, c.string(1))
        })
        .collect();
    let buffers = model.tables(4);
    let subgraphs = model.tables(2);
    let Some(graph) = subgraphs.first() else { bail!("{name}: the TensorFlow Lite model has no subgraph") };
    let mut source = MemorySource::new(path, "tflite");
    let buffer_data = |index: u32| -> Option<&[u8]> {
        let b = buffers.get(index as usize)?;
        if let Some(d) = b.bytes(0).filter(|d| !d.is_empty()) {
            return Some(d);
        }
        // Large models keep buffers after the FlatBuffer: an offset and size into the file.
        let (offset, size) = (b.u64(1, 0), b.u64(2, 0));
        (offset > 1 && size > 0).then(|| bytes.get(offset as usize..(offset as usize).checked_add(size as usize)?)).flatten()
    };
    let mut tensors = Vec::new();
    // Names must be unique for both `source` constants and the graph; TFLite allows repeats.
    let mut seen = std::collections::HashSet::new();
    for (i, t) in graph.tables(0).iter().enumerate() {
        let shape: Vec<i64> = t.i32s(0).into_iter().map(i64::from).collect();
        let type_code = t.u8(1, 0);
        let (dtype, storage) = tensor_type(type_code);
        let raw_name = t.string(3).filter(|s| !s.is_empty()).unwrap_or_else(|| format!("tensor_{i}"));
        let tname = if seen.insert(raw_name.clone()) { raw_name } else { format!("{raw_name}#{i}") };
        let q = t.table(4);
        let scale = q.map(|q| q.f32s(2)).unwrap_or_default();
        let zero = q.map(|q| q.i64s(3)).unwrap_or_default();
        let qdim = q.map_or(0, |q| q.i32(6, 0).max(0) as usize);
        let data = buffer_data(t.u32(2, 0));
        let constant = data.is_some();
        let mut imag = None;
        if let Some(data) = data {
            let ushape: Vec<u64> = shape.iter().map(|&d| d.max(0) as u64).collect();
            let numel: u64 = ushape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).unwrap_or(u64::MAX);
            let values = if numel == u64::MAX || numel > data.len() as u64 * 4 {
                Vec::new()
            } else {
                match type_code {
                    17 => crate::dtype::decode_int4_packed(data, numel as usize, true),
                    19 => crate::dtype::decode_int2_packed(data, numel as usize),
                    20 => crate::dtype::decode_int4_packed(data, numel as usize, false),
                    _ => storage.map(|s| decode_exact(s, data, numel)).unwrap_or_default(),
                }
            };
            if type_code == 8 && (data.len() as u64) == numel.saturating_mul(8) {
                imag = Some(data.chunks_exact(8).map(|c| f32::from_le_bytes(c[4..8].try_into().unwrap())).collect());
            } else if type_code == 11 && (data.len() as u64) == numel.saturating_mul(16) {
                imag = Some(data.chunks_exact(16).map(|c| f64::from_le_bytes(c[8..16].try_into().unwrap()) as f32).collect());
            }
            source.push(tname.clone(), ushape, dtype, data.len() as u64, values);
            if let Some(info) = source.tensors.last_mut() {
                if !scale.is_empty() {
                    info.note = Some(format!("quantised: scale {:?}, zero point {:?}", &scale[..scale.len().min(4)], &zero[..zero.len().min(4)]));
                } else if matches!(type_code, 8 | 11) && info.readable {
                    info.note = Some(format!("{dtype} (re + im pairs); values shown are real parts."));
                }
            }
        }
        tensors.push(Tensor { name: tname, shape, dtype, constant, scale, zero, qdim, imag });
    }
    let census: Vec<String> = graph.tables(3).iter().map(|op| codes.get(op.u32(0, 0) as usize).map_or_else(|| "?".into(), |(c, custom)| custom.clone().unwrap_or_else(|| builtin_name(*c)))).collect();
    let mut counts: Vec<(String, i64)> = Vec::new();
    for c in &census {
        match counts.iter_mut().find(|e| &e.0 == c) {
            Some(e) => e.1 += 1,
            None => counts.push((c.clone(), 1)),
        }
    }
    source.metadata = obj! {
        "tflite_version" => model.u32(0, 0),
        "description" => model.string(3).unwrap_or_default(),
        "subgraphs" => subgraphs.len(),
        "operators" => census.len(),
        "opsets" => obj! { "ai.onnx" => 17 },
    };
    source.extras = obj! { "operators" => Json::Object(counts.into_iter().map(|(k, v)| (k, Json::Int(v))).collect()) };
    if let Some(sigs) = Some(model.tables(7)).filter(|s| !s.is_empty()) {
        source.metadata.insert("signatures", sigs.iter().filter_map(|s| s.string(2)).collect::<Vec<_>>());
    }
    match lower(graph, &codes, &tensors, &source) {
        Ok(g) => source.graph = Some(g),
        Err(e) => source.metadata.insert("graph_note", e.0),
    }
    Ok(source)
}

fn lower(graph: &Table, codes: &[(i32, Option<String>)], tensors: &[Tensor], source: &MemorySource) -> Result<Json> {
    let mut l = Lower { nodes: Vec::new(), consts: Vec::new(), count: 0 };
    let tname = |i: i32| -> String { usize::try_from(i).ok().and_then(|i| tensors.get(i)).map(|t| t.name.clone()).unwrap_or_default() };
    let shape = |i: i32| -> Vec<i64> { usize::try_from(i).ok().and_then(|i| tensors.get(i)).map(|t| t.shape.clone()).unwrap_or_default() };
    let consts = |i: i32| -> Option<Vec<f32>> { source.get(&tname(i)).map(<[f32]>::to_vec) };
    // Constant inputs that are quantised: dequantise into a float copy for the graph.
    let mut dequantised = std::collections::HashMap::new();
    // Int32 biases carry scale = input scale x weight scale and are dequantised the same way.
    for t in tensors.iter().filter(|t| t.constant && !t.scale.is_empty() && t.dtype != "float32") {
        if let Some(v) = source.get(&t.name) {
            let per_axis = t.scale.len() > 1;
            // Elements after the quantised axis share one scale: index -> (index / inner) % dim.
            let dims: Vec<usize> = t.shape.iter().map(|&d| d.max(0) as usize).collect();
            let inner: usize = dims.get(t.qdim + 1..).map_or(1, |r| r.iter().fold(1usize, |a, &d| a.saturating_mul(d))).max(1);
            let f: Vec<f32> = v.iter().enumerate().map(|(k, &q)| {
                let c = if per_axis { ((k / inner) % t.scale.len()).min(t.scale.len() - 1) } else { 0 };
                (q - *t.zero.get(c).or(t.zero.first()).unwrap_or(&0) as f32) * t.scale[c]
            }).collect();
            let name = l.constant(&t.name, t.shape.iter().map(|&d| d.max(0) as u64).collect(), f);
            dequantised.insert(t.name.clone(), name);
        }
    }
    let get_t = |i: i32| usize::try_from(i).ok().and_then(|i| tensors.get(i));
    // Quantised graph inputs arrive as integers: turn them into real values once.
    let graph_outputs = graph.i32s(2);
    for k in graph.i32s(1) {
        if let Some(t) = get_t(k).filter(|t| t.qrange().is_some()) {
            let s = l.constant("in_scale", vec![], vec![t.scale[0]]);
            let z = l.constant("in_zero", vec![], vec![*t.zero.first().unwrap_or(&0) as f32]);
            let (d, r) = (l.temp(&t.name), l.temp(&t.name));
            l.node("Sub", &[&t.name, &z], &[&d], Json::object());
            l.node("Mul", &[&d, &s], &[&r], Json::object());
            dequantised.insert(t.name.clone(), r);
        }
    }
    for op in graph.tables(3) {
        let input_name = |i: i32| -> String {
            let n = tname(i);
            dequantised.get(&n).cloned().unwrap_or(n)
        };
        let (code, custom) = codes.get(op.u32(0, 0) as usize).cloned().unwrap_or((-1, None));
        let ins = op.i32s(1);
        let outs = op.i32s(2);
        let opts = op.table(4);
        let i = |k: usize| ins.get(k).copied().unwrap_or(-1);
        let x = input_name(i(0));
        let Some(&out_index) = outs.first() else { continue };
        // Ops write real values; quantised outputs are snapped onto their grid afterwards.
        let written: Vec<String> = outs.iter().map(|&k| if get_t(k).and_then(Tensor::qrange).is_some() { l.temp(&tname(k)) } else { tname(k) }).collect();
        let out = written[0].clone();
        let act = |field: usize| opts.map_or(0, |o| o.u8(field, 0));
        if let Some(c) = custom {
            bail!("custom operator {c} cannot be run");
        }
        match code {
            0 | 18 | 41 | 42 => {
                let op_name = match code { 0 => "Add", 18 => "Mul", 41 => "Sub", _ => "Div" };
                let t = l.temp(&out);
                l.node(op_name, &[&x, &input_name(i(1))], &[&t], Json::object());
                l.activation(&t, &out, act(0));
            }
            55 => l.node("Max", &[&x, &input_name(i(1))], &[&out], Json::object()),
            57 => l.node("Min", &[&x, &input_name(i(1))], &[&out], Json::object()),
            78 => l.node("Pow", &[&x, &input_name(i(1))], &[&out], Json::object()),
            99 => {
                let d = l.temp(&out);
                l.node("Sub", &[&x, &input_name(i(1))], &[&d], Json::object());
                l.node("Mul", &[&d, &d], &[&out], Json::object());
            }
            3 | 4 => {
                let o = opts.ok_or_else(|| crate::Error::new("convolution without options"))?;
                let depthwise = code == 4;
                let (pad, sw, sh) = (o.u8(0, 0), o.i32(1, 1) as i64, o.i32(2, 1) as i64);
                let (dw, dh, act_code) = if depthwise { (o.i32(5, 1) as i64, o.i32(6, 1) as i64, o.u8(4, 0)) } else { (o.i32(4, 1) as i64, o.i32(5, 1) as i64, o.u8(3, 0)) };
                let xs = shape(i(0));
                let ws = shape(i(1));
                if xs.len() != 4 || ws.len() != 4 {
                    bail!("convolution with unexpected shapes {xs:?} {ws:?}");
                }
                let (kh, kw) = (ws[1], ws[2]);
                let (pt, pb) = if pad == 0 { same_pad(xs[1], kh, sh, dh) } else { (0, 0) };
                let (pl, pr) = if pad == 0 { same_pad(xs[2], kw, sw, dw) } else { (0, 0) };
                let xn = l.transpose(&x, &[0, 3, 1, 2]);
                // OHWI -> OIHW; depthwise [1, H, W, C*M] -> [C*M, 1, H, W].
                let w = l.transpose(&input_name(i(1)), if depthwise { &[3, 0, 1, 2] } else { &[0, 3, 1, 2] });
                let mut attrs = obj! { "strides" => vec![sh, sw], "dilations" => vec![dh, dw], "pads" => vec![pt, pl, pb, pr], "kernel_shape" => vec![kh, kw] };
                if depthwise {
                    attrs.insert("group", xs[3]);
                }
                let y = l.temp(&out);
                let b = if i(2) >= 0 { input_name(i(2)) } else { String::new() };
                if b.is_empty() { l.node("Conv", &[&xn, &w], &[&y], attrs) } else { l.node("Conv", &[&xn, &w, &b], &[&y], attrs) }
                let yt = l.transpose(&y, &[0, 2, 3, 1]);
                l.activation(&yt, &out, act_code);
            }
            1 | 17 => {
                let o = opts.ok_or_else(|| crate::Error::new("pool without options"))?;
                let (pad, sw, sh, fw, fh) = (o.u8(0, 0), o.i32(1, 1) as i64, o.i32(2, 1) as i64, o.i32(3, 1) as i64, o.i32(4, 1) as i64);
                let xs = shape(i(0));
                if xs.len() != 4 {
                    bail!("pool with unexpected shape {xs:?}");
                }
                let (pt, pb) = if pad == 0 { same_pad(xs[1], fh, sh, 1) } else { (0, 0) };
                let (pl, pr) = if pad == 0 { same_pad(xs[2], fw, sw, 1) } else { (0, 0) };
                let xn = l.transpose(&x, &[0, 3, 1, 2]);
                let y = l.temp(&out);
                // TFLite's average pool divides by the elements inside the image only.
                let op_name = if code == 1 { "AveragePool" } else { "MaxPool" };
                l.node(op_name, &[&xn], &[&y], obj! { "kernel_shape" => vec![fh, fw], "strides" => vec![sh, sw], "pads" => vec![pt, pl, pb, pr], "count_include_pad" => 0 });
                let yt = l.transpose(&y, &[0, 2, 3, 1]);
                l.activation(&yt, &out, o.u8(5, 0));
            }
            9 => {
                let ws = shape(i(1));
                let inner = *ws.get(1).unwrap_or(&-1);
                let flat = l.temp(&x);
                let target = l.constant("fc_shape", vec![2], vec![-1.0, inner as f32]);
                l.node("Reshape", &[&x, &target], &[&flat], Json::object());
                let y = l.temp(&out);
                let b = if i(2) >= 0 { input_name(i(2)) } else { String::new() };
                if b.is_empty() {
                    l.node("Gemm", &[&flat, &input_name(i(1))], &[&y], obj! { "transB" => 1 });
                } else {
                    l.node("Gemm", &[&flat, &input_name(i(1)), &b], &[&y], obj! { "transB" => 1 });
                }
                let want = shape(out_index);
                let y = if want.len() > 2 {
                    let r = l.temp(&out);
                    let s = l.constant("fc_out", vec![want.len() as u64], want.iter().map(|&d| d as f32).collect());
                    l.node("Reshape", &[&y, &s], &[&r], Json::object());
                    r
                } else {
                    y
                };
                l.activation(&y, &out, act(0));
            }
            14 => l.node("Sigmoid", &[&x], &[&out], Json::object()),
            19 => l.node("Relu", &[&x], &[&out], Json::object()),
            21 => l.clip(&x, &out, 0.0, 6.0),
            28 => l.node("Tanh", &[&x], &[&out], Json::object()),
            8 => l.node("Floor", &[&x], &[&out], Json::object()),
            47 => l.node("Exp", &[&x], &[&out], Json::object()),
            59 => l.node("Neg", &[&x], &[&out], Json::object()),
            75 => l.node("Sqrt", &[&x], &[&out], Json::object()),
            76 => {
                let s = l.temp(&out);
                l.node("Sqrt", &[&x], &[&s], Json::object());
                l.node("Reciprocal", &[&s], &[&out], Json::object());
            }
            92 => l.node("Mul", &[&x, &x], &[&out], Json::object()),
            117 => l.node("HardSwish", &[&x], &[&out], Json::object()),
            150 => l.node("Gelu", &[&x], &[&out], Json::object()),
            98 => l.node("LeakyRelu", &[&x], &[&out], obj! { "alpha" => opts.map_or(0.2, |o| o.f32(0, 0.2)) }),
            6 | 114 => l.node("Identity", &[&x], &[&out], Json::object()),
            25 => {
                let beta = opts.map_or(1.0, |o| o.f32(0, 1.0));
                if (beta - 1.0).abs() > 1e-6 {
                    let b = l.constant("beta", vec![], vec![beta]);
                    let s = l.temp(&out);
                    l.node("Mul", &[&x, &b], &[&s], Json::object());
                    l.node("Softmax", &[&s], &[&out], obj! { "axis" => -1 });
                } else {
                    l.node("Softmax", &[&x], &[&out], obj! { "axis" => -1 });
                }
            }
            50 => l.node("LogSoftmax", &[&x], &[&out], obj! { "axis" => -1 }),
            22 => {
                let want = shape(out_index);
                let s = l.constant("shape", vec![want.len() as u64], want.iter().map(|&d| d as f32).collect());
                l.node("Reshape", &[&x, &s], &[&out], Json::object());
            }
            43 | 70 => {
                let want = shape(out_index);
                let s = l.constant("shape", vec![want.len() as u64], want.iter().map(|&d| d as f32).collect());
                l.node("Reshape", &[&x, &s], &[&out], Json::object());
            }
            2 => {
                let names: Vec<String> = ins.iter().map(|&k| input_name(k)).collect();
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let rank = shape(i(0)).len() as i32;
                let mut axis = opts.map_or(0, |o| o.i32(0, 0));
                if axis < 0 {
                    axis += rank;
                }
                let t = l.temp(&out);
                l.node("Concat", &refs, &[&t], obj! { "axis" => axis });
                l.activation(&t, &out, opts.map_or(0, |o| o.u8(1, 0)));
            }
            40 | 74 => {
                let axes: Vec<i64> = consts(i(1)).unwrap_or_default().into_iter().map(|v| v as i64).collect();
                let keep = opts.is_some_and(|o| o.bool(0));
                if code == 40 {
                    l.node("ReduceMean", &[&x], &[&out], obj! { "axes" => axes, "keepdims" => i64::from(keep) });
                } else {
                    let a = l.constant("axes", vec![axes.len() as u64], axes.iter().map(|&v| v as f32).collect());
                    l.node("ReduceSum", &[&x, &a], &[&out], obj! { "keepdims" => i64::from(keep) });
                }
            }
            39 => {
                let perm: Vec<i64> = consts(i(1)).unwrap_or_default().into_iter().map(|v| v as i64).collect();
                l.node("Transpose", &[&x], &[&out], obj! { "perm" => perm });
            }
            34 => {
                let p = consts(i(1)).unwrap_or_default();
                let rank = p.len() / 2;
                let mut pads: Vec<f32> = (0..rank).map(|r| p[2 * r]).collect();
                pads.extend((0..rank).map(|r| p[2 * r + 1]));
                let c = l.constant("pads", vec![pads.len() as u64], pads);
                l.node("Pad", &[&x, &c], &[&out], obj! { "mode" => "constant" });
            }
            36 => {
                let axis = opts.map_or(0, |o| o.i32(0, 0));
                l.node("Gather", &[&x, &input_name(i(1))], &[&out], obj! { "axis" => axis });
            }
            126 => {
                // BatchMatMulOptions: slot 0 = adj_x, slot 1 = adj_y.
                let adj_x = opts.is_some_and(|o| o.bool(0));
                let adj_y = opts.is_some_and(|o| o.bool(1));
                let mut a = x.clone();
                let mut b = input_name(i(1));
                if adj_x {
                    let r = shape(i(0)).len().max(2);
                    let mut perm: Vec<i64> = (0..r as i64).collect();
                    perm.swap(r - 1, r - 2);
                    a = l.transpose(&a, &perm);
                }
                if adj_y {
                    let r = shape(i(1)).len().max(2);
                    let mut perm: Vec<i64> = (0..r as i64).collect();
                    perm.swap(r - 1, r - 2);
                    b = l.transpose(&b, &perm);
                }
                l.node("MatMul", &[&a, &b], &[&out], Json::object());
            }
            // IMAG (133), REAL (134), COMPLEX_ABS (135).
            133..=135 => {
                let in_t = get_t(i(0));
                let is_complex = in_t.is_some_and(|t| matches!(t.dtype, "complex64" | "complex128"));
                if is_complex {
                    let Some(t) = in_t else { bail!("missing input tensor") };
                    let (Some(re), Some(im)) = (source.get(&t.name), t.imag.as_deref()) else {
                        bail!("operator {} on a non-constant complex tensor is not lowered yet", builtin_name(code));
                    };
                    let vals: Vec<f32> = match code {
                        134 => re.to_vec(),
                        133 => im.to_vec(),
                        _ => re.iter().zip(im).map(|(r, im_v)| r.hypot(*im_v)).collect(),
                    };
                    let ushape: Vec<u64> = t.shape.iter().map(|&d| d.max(0) as u64).collect();
                    let c = l.constant(&out, ushape, vals);
                    l.node("Identity", &[&c], &[&out], Json::object());
                } else {
                    match code {
                        134 => l.node("Identity", &[&x], &[&out], Json::object()),
                        133 => {
                            let z = l.constant("zero", vec![], vec![0.0]);
                            l.node("Mul", &[&x, &z], &[&out], Json::object());
                        }
                        _ => l.node("Abs", &[&x], &[&out], Json::object()),
                    }
                }
            }
            // SPLIT: [axis, input]; SPLIT_V: [input, size_splits, axis].
            49 | 102 => {
                let (data, axis_at) = if code == 49 { (i(1), i(0)) } else { (i(0), i(2)) };
                let rank = shape(data).len() as i64;
                let mut axis = consts(axis_at).and_then(|v| v.first().copied()).unwrap_or(0.0) as i64;
                if axis < 0 {
                    axis += rank;
                }
                if axis < 0 || axis >= rank.max(1) {
                    bail!("split along axis {axis} of a rank {rank} tensor");
                }
                let sizes: Vec<f32> = outs.iter().map(|&k| *shape(k).get(axis as usize).unwrap_or(&0) as f32).collect();
                let sz = l.constant("split", vec![sizes.len() as u64], sizes);
                let refs: Vec<&str> = written.iter().map(String::as_str).collect();
                l.node("Split", &[&input_name(data), &sz], &refs, obj! { "axis" => axis });
            }
            other => bail!("operator {} is not lowered yet", builtin_name(other)),
        }
        for (&k, w) in outs.iter().zip(&written) {
            let Some(t) = get_t(k) else { continue };
            let Some(range) = t.qrange() else { continue };
            let zero = *t.zero.first().unwrap_or(&0) as f32;
            if graph_outputs.contains(&k) {
                // The graph returns the integers, as the TFLite interpreter does; later ops read reals.
                l.fake_quant(w, &t.name, t.scale[0], zero, range, true);
                let r = l.temp(&t.name);
                l.fake_quant(w, &r, t.scale[0], zero, range, false);
                dequantised.insert(t.name.clone(), r);
            } else {
                l.fake_quant(w, &t.name, t.scale[0], zero, range, false);
            }
        }
    }
    let port = |k: i32| obj! { "name" => tname(k), "shape" => shape(k) };
    let inputs: Vec<Json> = graph.i32s(1).into_iter().map(port).collect();
    let outputs: Vec<Json> = graph.i32s(2).into_iter().map(port).collect();
    let mut nodes: Vec<Json> = l.consts.iter().map(|(n, s, v)| obj! { "name" => format!("const_{n}"), "op" => "Constant", "inputs" => Json::Array(vec![]), "outputs" => vec![n.clone()], "attrs" => obj! { "value" => obj! { "tensor" => s.clone(), "dtype" => "float32", "values" => v.clone() } } }).collect();
    nodes.extend(l.nodes);
    Ok(obj! { "nodes" => Json::Array(nodes), "inputs" => inputs, "outputs" => outputs })
}
