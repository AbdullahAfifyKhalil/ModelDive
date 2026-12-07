//! MNN (Alibaba): a FlatBuffer `Net` (schema/default/MNN.fbs) with an op list over numbered
//! tensors (`tensorName`), weights inline in each op's parameter table.
//!
//! Field slots follow the schema's declaration order (a union takes two: type, value): Net
//! oplists 3, outputName 4, tensorName 7; Op inputIndexes 0, main 2, name 3, outputIndexes 4,
//! type 5. NC4HW4 is a packed NCHW layout in memory, so `ConvertTensor` between it and NCHW is
//! an identity here; NHWC conversions become transposes. `Raster` (MNN's generic region copy)
//! and quantised weights are listed, not run.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::memory::{read_file, MemorySource};
use super::netbuild::{census, Net};
use crate::codec::flatbuf::{self, Table};
use crate::{bail, obj, Json, Result};

/// OpType values (MNN.fbs enum OpType, counted from the schema).
fn op_name(t: i32) -> String {
    let s = match t {
        0 => "AbsVal", 7 => "BinaryOp", 9 => "Cast", 10 => "Concat", 11 => "Const", 12 => "Convolution", 13 => "ConvolutionDepthwise", 17 => "Deconvolution", 18 => "DeconvolutionDepthwise",
        21 => "Dropout", 22 => "Eltwise", 23 => "ELU", 26 => "ExpandDims", 28 => "Flatten", 30 => "Gather", 31 => "GatherV2", 33 => "InnerProduct", 34 => "Input", 35 => "Interp", 39 => "MatMul",
        45 => "Padding", 46 => "Permute", 47 => "Pooling", 49 => "PReLU", 66 => "Rank", 69 => "ReLU", 70 => "ReLU6", 73 => "Reshape", 74 => "Resize", 77 => "Scale", 78 => "Selu", 80 => "Shape",
        81 => "Sigmoid", 83 => "Slice", 84 => "SliceTf", 85 => "Softmax", 90 => "Squeeze", 91 => "StridedSlice", 95 => "TanH", 100 => "Transpose", 101 => "UnaryOp", 107 => "Unsqueeze",
        112 => "Pooling3D", 257 => "Select", 128 => "Raster", 129 => "ConvertTensor", 262 => "Identity", 267 => "BatchNorm", 603 => "LayerNorm", other => return format!("OpType{other}"),
    };
    s.to_string()
}

pub fn sniff(head: &[u8], ext: &str) -> bool {
    ext == "mnn" && head.len() >= 8 && flatbuf::root(head).is_some_and(|t| t.has(3) || t.has(7))
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    let buf = read_file(path)?;
    let Some(net) = flatbuf::root(&buf) else { bail!("{name} is not an MNN model") };
    let ops = net.tables(3);
    let tensor_names = net.strings(7);
    if ops.is_empty() {
        bail!("{name} has no MNN ops");
    }
    // Net slot 1: extraTensorDescribe (used by OpType_Raster for Region views and output shapes).
    let mut extra_desc: HashMap<i32, TensorDesc> = HashMap::new();
    for td in net.tables(1) {
        let idx = td.i32(1, 0);
        let dims: Vec<i64> = td.table(0).map(|b| b.i32s(0).into_iter().map(i64::from).collect()).unwrap_or_default();
        let regions: Vec<MnnRegion> = td
            .tables(3)
            .into_iter()
            .map(|r| {
                let view = |slot: usize| -> (i64, [i64; 3]) {
                    match r.table(slot) {
                        Some(v) => {
                            let off = i64::from(v.i32(0, 0));
                            let st = v.i32s(1);
                            (
                                off,
                                [
                                    i64::from(st.first().copied().unwrap_or(1)),
                                    i64::from(st.get(1).copied().unwrap_or(1)),
                                    i64::from(st.get(2).copied().unwrap_or(1)),
                                ],
                            )
                        }
                        None => (0, [1, 1, 1]),
                    }
                };
                let (src_off, src_stride) = view(0);
                let (dst_off, dst_stride) = view(1);
                let sz = r.i32s(2);
                let size = [
                    i64::from(sz.first().copied().unwrap_or(1)),
                    i64::from(sz.get(1).copied().unwrap_or(1)),
                    i64::from(sz.get(2).copied().unwrap_or(1)),
                ];
                let origin = if r.has(3) { r.i32(3, 0) } else { -1 };
                MnnRegion { src_off, src_stride, dst_off, dst_stride, size, origin }
            })
            .collect();
        extra_desc.insert(idx, TensorDesc { dims, regions });
    }
    let mut source = MemorySource::new(path, "mnn");
    let kinds: Vec<String> = ops.iter().map(|o| op_name(o.i32(5, 0))).collect();
    source.extras = obj! { "operators" => census(&kinds) };
    let source_type = ["TENSORFLOW", "CAFFE", "ONNX", "TFLITE", "TORCH"];
    source.metadata = obj! {
        "opsets" => obj! { "ai.onnx" => 17 },
        "ops" => ops.len(),
        "tensors" => tensor_names.len(),
        "biz_code" => net.string(0).unwrap_or_default(),
        "converted_from" => source_type.get(net.i32(6, 1) as usize).copied().unwrap_or("?"),
        "outputs" => net.strings(4),
    };
    if let Some(u) = net.string(11) {
        source.metadata.insert("uuid", u);
    }
    let tname = |i: i32| -> String { usize::try_from(i).ok().and_then(|k| tensor_names.get(k).cloned()).unwrap_or_else(|| format!("t{i}")) };
    let mut g = Net::default();
    let mut failure: Option<String> = None;
    let mut consumed = HashSet::new();
    let mut produced = Vec::new();
    let mut ranks: HashMap<String, usize> = HashMap::new();
    for (k, op) in ops.iter().enumerate() {
        let kind = &kinds[k];
        let ins: Vec<String> = op.i32s(0).into_iter().map(tname).collect();
        let outs: Vec<String> = op.i32s(4).into_iter().map(tname).collect();
        let lname = op.string(3).unwrap_or_else(|| format!("op{k}"));
        for i in &ins {
            consumed.insert(i.clone());
        }
        produced.extend(outs.iter().cloned());
        let r = lower_op(&mut g, &mut source, kind, op, &lname, &ins, &outs, &mut ranks, &extra_desc);
        if let Err(e) = r {
            failure.get_or_insert_with(|| format!("op {lname} ({kind}): {e}"));
        }
    }
    let declared = net.strings(4);
    let outputs: Vec<String> = if declared.is_empty() { produced.iter().filter(|p| !consumed.contains(*p)).cloned().collect() } else { declared };
    for o in &outputs {
        g.output(o);
    }
    match failure {
        Some(f) => source.metadata.insert("graph_note", f),
        None if !g.inputs.is_empty() => source.graph = Some(g.graph()),
        None => source.metadata.insert("graph_note", "the model has no Input op"),
    }
    Ok(source)
}

struct MnnRegion {
    src_off: i64,
    src_stride: [i64; 3],
    dst_off: i64,
    dst_stride: [i64; 3],
    size: [i64; 3],
    origin: i32,
}

struct TensorDesc {
    dims: Vec<i64>,
    regions: Vec<MnnRegion>,
}

fn int_const(g: &mut Net, name: &str, shape: Vec<i64>, values: Vec<i64>) {
    g.nodes.push(obj! { "name" => format!("const_{name}"), "op" => "Constant", "inputs" => Json::Array(vec![]), "outputs" => vec![name.to_string()], "attrs" => obj! { "value" => obj! { "tensor" => shape, "dtype" => "int64", "values" => values } } });
}

const MAX_IDST_WEIGHTS: usize = 64 << 20;
const MAX_IDST_CONST_WEIGHTS: usize = 4 << 20;

fn decode_idst_quan(qp: &Table, out_c: usize, expected_w: Option<usize>) -> std::result::Result<Vec<f32>, String> {
    let buf = qp.bytes(0).ok_or("IDSTQuan missing buffer")?;
    let alpha = qp.f32s(1);
    let qtype = qp.i32(2, 0);
    let quant_scale = {
        let s = qp.f32(4, 0.0);
        if s == 0.0 { 1.0 } else { s }
    };
    let a_max_or_bits = qp.i32(7, 0);
    let a_min = qp.i32(8, 0);
    let read_type = qp.i32(9, 0);
    let shape_i32 = qp.bool(11);
    let weight_size = qp.u32(12, 0) as usize;

    match qtype {
        3 => {
            // FP16 raw weights stored in `buffer`.
            if !buf.len().is_multiple_of(2) {
                return Err("IDSTQuan FP16 buffer has odd length".into());
            }
            let n = buf.len() / 2;
            if n > MAX_IDST_WEIGHTS {
                return Err(format!("IDSTQuan FP16 buffer has {n} weights, exceeding cap"));
            }
            let mut out = Vec::with_capacity(n);
            for c in buf.chunks_exact(2) {
                out.push(crate::dtype::f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        0 | 1 => {
            // MNN IDST dense packed lookup table (`ReadQuanData_c`).
            let q = decode_idst_dense_buf(buf, shape_i32)?;
            dequant_idst(&q, &alpha, read_type, a_min, quant_scale, out_c)
        }
        2 => {
            // MNN IDST sparse packed lookup table (`ReadSparseQuanData_c`).
            let q = decode_idst_sparse_buf(buf, shape_i32)?;
            dequant_idst(&q, &alpha, read_type, a_min, quant_scale, out_c)
        }
        4 => {
            // Raw int8 or packed int4 weights (no IDST header).
            let target_n = if weight_size > 0 {
                weight_size
            } else if let Some(ew) = expected_w {
                ew
            } else if a_max_or_bits == 4 {
                buf.len().saturating_mul(2)
            } else {
                buf.len()
            };
            let is_4bit = a_max_or_bits == 4 || (target_n > buf.len() && buf.len().saturating_mul(2) >= target_n);
            let max_from_buf = if is_4bit { buf.len().saturating_mul(2) } else { buf.len() };
            if target_n > MAX_IDST_WEIGHTS || target_n > max_from_buf {
                return Err(format!("IDSTQuan type=4 target size {target_n} exceeds buffer capacity {max_from_buf}"));
            }
            let mut q = Vec::with_capacity(target_n);
            if is_4bit {
                let offset = if a_min != 0 { a_min } else { -8 };
                for &b in buf {
                    if q.len() < target_n {
                        q.push(((b >> 4) as i32).wrapping_add(offset));
                    }
                    if q.len() < target_n {
                        q.push(((b & 0x0F) as i32).wrapping_add(offset));
                    }
                }
            } else {
                for &b in buf.iter().take(target_n) {
                    q.push(b as i8 as i32);
                }
            }
            if q.len() != target_n {
                return Err(format!("IDSTQuan type=4 buffer decoded {} weights, expected {target_n}", q.len()));
            }
            dequant_idst(&q, &alpha, read_type, a_min, quant_scale, out_c)
        }
        other => Err(format!("IDSTQuan type {other} is not supported")),
    }
}

fn decode_idst_header(buf: &[u8], shape_i32: bool) -> std::result::Result<(usize, Vec<i32>, usize), String> {
    if buf.is_empty() {
        return Err("IDSTQuan buffer is empty".into());
    }
    let ndims = buf[0] as usize;
    let mut pos = 1usize;
    let mut total = 1usize;
    for _ in 0..ndims {
        let d = if shape_i32 {
            if pos.checked_add(4).is_none_or(|e| e > buf.len()) {
                return Err("IDSTQuan truncated i32 shape".into());
            }
            let v = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            v
        } else {
            if pos.checked_add(2).is_none_or(|e| e > buf.len()) {
                return Err("IDSTQuan truncated u16 shape".into());
            }
            let v = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            v
        };
        total = total.checked_mul(d).ok_or("IDSTQuan shape overflow")?;
        if total > MAX_IDST_WEIGHTS {
            return Err(format!("IDSTQuan shape product {total} exceeds cap"));
        }
    }
    if pos >= buf.len() {
        return Err("IDSTQuan missing sample table length".into());
    }
    let sample_len = match buf[pos] as usize {
        0 => 256,
        n => n,
    };
    pos += 1;
    if pos.checked_add(sample_len).is_none_or(|e| e > buf.len()) {
        return Err("IDSTQuan truncated sample table".into());
    }
    let samples: Vec<i32> = buf[pos..pos + sample_len].iter().map(|&b| b as i8 as i32).collect();
    pos += sample_len;
    Ok((total, samples, pos))
}

fn decode_idst_dense_buf(buf: &[u8], shape_i32: bool) -> std::result::Result<Vec<i32>, String> {
    let (total, samples, mut pos) = decode_idst_header(buf, shape_i32)?;
    if samples.len() == 1 {
        if total > MAX_IDST_CONST_WEIGHTS {
            return Err(format!("IDSTQuan constant tensor size {total} exceeds cap"));
        }
        return Ok(vec![samples[0]; total]);
    }
    let mut bits = 1usize;
    while (1usize << bits) < samples.len() {
        bits += 1;
    }
    let avail_bytes = buf.len().saturating_sub(pos);
    let need_bytes = total.checked_mul(bits).map(|b| b.div_ceil(8)).ok_or("IDSTQuan packed size overflow")?;
    if need_bytes > avail_bytes {
        return Err("IDSTQuan truncated packed indices".into());
    }
    let mut out = Vec::with_capacity(total);
    if bits == 8 {
        for &b in &buf[pos..pos + total] {
            let idx = b as usize;
            if idx >= samples.len() {
                return Err("IDSTQuan sample index OOB".into());
            }
            out.push(samples[idx]);
        }
    } else {
        let mask = (1u32 << bits) - 1;
        let mut bit_buf = 0u32;
        let mut bit_cnt = 0usize;
        for _ in 0..total {
            while bit_cnt < bits {
                let byte = *buf.get(pos).ok_or("IDSTQuan truncated packed bitstream")?;
                pos += 1;
                bit_buf = (bit_buf << 8) | (byte as u32);
                bit_cnt += 8;
            }
            bit_cnt -= bits;
            let idx = ((bit_buf >> bit_cnt) & mask) as usize;
            if idx >= samples.len() {
                return Err("IDSTQuan packed sample index OOB".into());
            }
            out.push(samples[idx]);
        }
    }
    Ok(out)
}

fn decode_idst_sparse_buf(buf: &[u8], shape_i32: bool) -> std::result::Result<Vec<i32>, String> {
    let (total, samples, mut pos) = decode_idst_header(buf, shape_i32)?;
    let idx_bits = *buf.get(pos).ok_or("IDSTQuan sparse missing index bitwidth")? as usize;
    pos += 1;
    if idx_bits > 32 {
        return Err(format!("IDSTQuan sparse invalid index bitwidth {idx_bits}"));
    }
    let mut val_bits = 1usize;
    while (1usize << val_bits) < samples.len() {
        val_bits += 1;
    }
    if total > MAX_IDST_CONST_WEIGHTS && total > buf.len().saturating_sub(pos).saturating_mul(256) {
        return Err(format!("IDSTQuan sparse tensor size {total} exceeds expansion cap"));
    }
    let mut out = vec![0i32; total];
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0usize;
    let mut read_bits = |n: usize| -> Option<usize> {
        if n == 0 {
            return Some(0);
        }
        while bit_cnt < n {
            let byte = *buf.get(pos)?;
            pos += 1;
            bit_buf = (bit_buf << 8) | (byte as u64);
            bit_cnt += 8;
        }
        bit_cnt -= n;
        let mask = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
        Some(((bit_buf >> bit_cnt) & mask) as usize)
    };
    let mut wi = 0usize;
    while wi < total {
        let Some(gap) = read_bits(idx_bits) else { break };
        let Some(next) = wi.checked_add(gap) else { break };
        wi = next;
        if wi >= total {
            break;
        }
        let Some(sidx) = read_bits(val_bits) else { break };
        if sidx >= samples.len() {
            return Err("IDSTQuan sparse sample index OOB".into());
        }
        out[wi] = samples[sidx];
        wi += 1;
    }
    Ok(out)
}

fn dequant_idst(q: &[i32], alpha: &[f32], read_type: i32, a_min: i32, q_scale: f32, out_c: usize) -> std::result::Result<Vec<f32>, String> {
    if alpha.is_empty() {
        return Ok(q.iter().map(|&v| v as f32 * q_scale).collect());
    }
    let asym = read_type != 0 || (out_c > 0 && alpha.len() == 2 * out_c && a_min != 0);
    let num_blocks = if asym { alpha.len() / 2 } else { alpha.len() };
    if num_blocks == 0 || !q.len().is_multiple_of(num_blocks) {
        return Err(format!("IDSTQuan alpha len {} (asym={asym}) does not divide {} weights", alpha.len(), q.len()));
    }
    let block_sz = q.len() / num_blocks;
    let mut out = Vec::with_capacity(q.len());
    for b in 0..num_blocks {
        let slice = &q[b * block_sz..(b + 1) * block_sz];
        if asym {
            let mn = alpha[2 * b];
            let sc = alpha[2 * b + 1];
            for &v in slice {
                out.push(((i64::from(v) - i64::from(a_min)) as f32 * sc + mn) * q_scale);
            }
        } else {
            let sc = alpha[b];
            for &v in slice {
                out.push((v as f32 * sc) * q_scale);
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn lower_op(
    g: &mut Net,
    source: &mut MemorySource,
    kind: &str,
    op: &Table,
    lname: &str,
    ins: &[String],
    outs: &[String],
    ranks: &mut HashMap<String, usize>,
    extra_desc: &HashMap<i32, TensorDesc>,
) -> std::result::Result<(), String> {
    let x = ins.first().cloned().unwrap_or_default();
    let out = outs.first().cloned().unwrap_or_default();
    let p = op.table(2);
    let pi = |i: usize, d: i32| p.as_ref().map_or(d, |t| t.i32(i, d));
    let pf = |i: usize, d: f32| p.as_ref().map_or(d, |t| t.f32(i, d));
    let pu = |i: usize, d: u8| p.as_ref().map_or(d, |t| t.u8(i, d));
    let xr = ranks.get(&x).copied().unwrap_or(4);
    let mut rank = xr;
    match kind {
        "Input" => {
            let dims: Vec<i64> = p.as_ref().map(|t| t.i32s(0)).unwrap_or_default().into_iter().map(|d| if d < 0 { 1 } else { i64::from(d) }).collect();
            if pu(2, 2) == 1 {
                return Err("an NHWC input".into());
            }
            rank = dims.len();
            g.input(&out, dims);
        }
        "Const" => {
            let t = p.ok_or("no blob")?;
            let dims: Vec<i64> = t.i32s(0).into_iter().map(i64::from).collect();
            rank = dims.len();
            match t.i32(2, 1) {
                1 => {
                    let v = t.f32s(7);
                    if v.len() as u64 != super::netbuild::numel(&dims) {
                        return Err("constant data and shape differ".into());
                    }
                    if v.len() > 16 {
                        g.weight(source, &out, dims, v);
                    } else {
                        g.constant_named(&out, dims, v);
                    }
                }
                3 => int_const(g, &out, dims, t.i32s(5).into_iter().map(i64::from).collect()),
                9 => int_const(g, &out, dims, t.i64s(6)),
                other => return Err(format!("constant of data type {other}")),
            }
        }
        "Convolution" | "ConvolutionDepthwise" => {
            let t = p.ok_or("no parameters")?;
            let c = t.table(0).ok_or("no common parameters")?;
            if t.has(6) {
                return Err("weights in an external file".into());
            }
            let (kx, ky) = (c.i32(2, 1).max(1) as i64, c.i32(3, 1).max(1) as i64);
            let o = c.i32(10, 0) as i64;
            let in_c = c.i32(11, 0) as i64;
            let group = c.i32(9, 1).max(1) as i64;
            let expected_w = if o > 0 && in_c > 0 && group > 0 {
                o.checked_mul(in_c / group)
                    .and_then(|v| v.checked_mul(ky))
                    .and_then(|v| v.checked_mul(kx))
                    .and_then(|v| usize::try_from(v).ok())
            } else {
                None
            };
            let mut w = t.f32s(1);
            if w.is_empty() {
                if let Some(qp) = t.table(3) {
                    w = decode_idst_quan(&qp, o.max(0) as usize, expected_w)?;
                } else if let Some(sq) = t.table(4) {
                    // QuantizedFloatParam (symmetricQuan): slot 0 = weight i8, slot 2 = scale f32
                    let raw = sq.bytes(0).ok_or("symmetricQuan missing weight")?;
                    let sc = sq.f32s(2);
                    let q: Vec<i32> = raw.iter().map(|&b| b as i8 as i32).collect();
                    w = dequant_idst(&q, &sc, 0, 0, 1.0, o.max(0) as usize)?;
                }
            }
            let b = t.f32s(2);
            let denom = o.checked_mul(kx).and_then(|v| v.checked_mul(ky)).filter(|&v| v > 0);
            let Some(denom) = denom else {
                return Err("weights do not match the output count and kernel".into());
            };
            if o < 1 || w.is_empty() || (w.len() as i64) % denom != 0 {
                return Err("weights do not match the output count and kernel".into());
            }
            let inner = w.len() as i64 / denom;
            let wn = g.weight(source, &format!("{lname}.weight"), vec![o, inner, ky, kx], w);
            let mut attrs = obj! { "kernel_shape" => vec![ky, kx], "strides" => vec![c.i32(5, 1) as i64, c.i32(4, 1) as i64], "dilations" => vec![c.i32(7, 1) as i64, c.i32(6, 1) as i64], "group" => group };
            match c.u8(8, 0) {
                1 => attrs.insert("pads", vec![0i64; 4]),
                2 => attrs.insert("auto_pad", "SAME_UPPER"),
                _ => {
                    let pads = c.i32s(14);
                    let pads: Vec<i64> = if pads.len() == 4 { pads.into_iter().map(i64::from).collect() } else { let (px, py) = (c.i32(0, 0) as i64, c.i32(1, 0) as i64); vec![py, px, py, px] };
                    attrs.insert("pads", pads);
                }
            }
            let mut inputs = vec![x.clone(), wn];
            if b.len() as i64 == o {
                inputs.push(g.weight(source, &format!("{lname}.bias"), vec![o], b));
            }
            let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            let (relu, relu6) = (c.bool(12), c.bool(13));
            let t1 = if relu || relu6 { g.temp(&out) } else { out.clone() };
            g.node("Conv", &refs, &[&t1], attrs);
            if relu6 {
                g.clip(&t1, &out, 0.0, 6.0);
            } else if relu {
                g.un("Relu", &t1, &out);
            }
            rank = 4;
        }
        "Pooling" => {
            let max = pu(7, 0) == 0;
            if p.as_ref().is_some_and(|t| t.bool(2)) {
                g.un(if max { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, &out);
            } else {
                let t = p.ok_or("no parameters")?;
                let k = vec![t.i32(4, 1) as i64, t.i32(3, 1) as i64];
                let s = vec![t.i32(6, 1) as i64, t.i32(5, 1) as i64];
                let mut attrs = obj! { "kernel_shape" => k, "strides" => s, "ceil_mode" => i64::from(t.u8(10, 1) != 0) };
                match t.u8(8, 0) {
                    1 => attrs.insert("pads", vec![0i64; 4]),
                    2 => attrs.insert("auto_pad", "SAME_UPPER"),
                    _ => {
                        let pads = t.i32s(11);
                        let pads: Vec<i64> = if pads.len() == 4 { pads.into_iter().map(i64::from).collect() } else { let (px, py) = (t.i32(0, 0) as i64, t.i32(1, 0) as i64); vec![py, px, py, px] };
                        attrs.insert("pads", pads);
                    }
                }
                if !max {
                    attrs.insert("count_include_pad", i64::from(t.u8(12, 0) != 2));
                }
                g.node(if max { "MaxPool" } else { "AveragePool" }, &[&x], &[&out], attrs);
            }
        }
        "Pooling3D" => {
            let t = p.ok_or("no parameters")?;
            if !t.bool(5) {
                return Err("3-D pooling".into());
            }
            g.un(if t.u8(3, 0) == 0 { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, &out);
        }
        "ConvertTensor" => {
            let (s, d) = (pu(0, 0), pu(1, 0));
            let nhwc = |f: u8| f == 1 || f == 3;
            match (nhwc(s), nhwc(d)) {
                (false, true) => g.transpose(&x, &[0, 2, 3, 1], &out),
                (true, false) => g.transpose(&x, &[0, 3, 1, 2], &out),
                _ => g.un("Identity", &x, &out),
            }
        }
        "ReLU" => {
            let s = pf(0, 0.0);
            if s == 0.0 {
                g.un("Relu", &x, &out);
            } else {
                g.node("LeakyRelu", &[&x], &[&out], obj! { "alpha" => s });
            }
        }
        "ReLU6" => g.clip(&x, &out, pf(0, 0.0), pf(1, 6.0)),
        "Sigmoid" => g.un("Sigmoid", &x, &out),
        "TanH" => g.un("Tanh", &x, &out),
        "ELU" => g.node("Elu", &[&x], &[&out], obj! { "alpha" => pf(0, 1.0) }),
        "Selu" => g.un("Selu", &x, &out),
        "Dropout" | "Identity" | "Cast" => g.un("Identity", &x, &out),
        "PReLU" => {
            let slope = p.as_ref().map(|t| t.f32s(1)).unwrap_or_default();
            let n = slope.len() as i64;
            let s = g.weight(source, &format!("{lname}.slope"), vec![n, 1, 1], slope);
            g.bin("PRelu", &x, &s, &out);
        }
        "UnaryOp" => {
            let o = match pi(0, 0) {
                0 => "Abs", 1 => "Neg", 2 => "Floor", 3 => "Ceil", 5 => "Sqrt", 7 => "Exp", 8 => "Log", 9 => "Sin", 10 => "Cos", 11 => "Tan", 12 => "Asin", 13 => "Acos", 14 => "Atan",
                15 => "Reciprocal", 22 => "Sign", 23 => "Round", 25 => "Erf", 29 => "Sigmoid", 30 => "Tanh", 31 => "HardSwish", 32 | 33 => "Gelu", 34 => "Swish",
                4 => {
                    g.bin("Mul", &x, &x, &out);
                    ""
                }
                6 => {
                    let t = g.temp(&out);
                    g.un("Sqrt", &x, &t);
                    g.un("Reciprocal", &t, &out);
                    ""
                }
                other => return Err(format!("unary op {other}")),
            };
            if !o.is_empty() {
                g.un(o, &x, &out);
            }
        }
        "BinaryOp" => {
            let o = match pi(0, 0) {
                0 => "Add", 1 => "Sub", 2 => "Mul", 3 | 7 => "Div", 4 | 9 => "Max", 5 | 8 => "Min", 6 => "Pow", 10 => "Greater", 11 => "GreaterOrEqual", 12 => "Less", 15 => "Equal", 16 => "LessOrEqual",
                other => return Err(format!("binary op {other}")),
            };
            let y = ins.get(1).cloned().ok_or("second input missing")?;
            rank = xr.max(ranks.get(&y).copied().unwrap_or(4));
            if pi(2, 0) == 1 {
                let t = g.temp(&out);
                g.bin(o, &x, &y, &t);
                g.un("Relu", &t, &out);
            } else {
                g.bin(o, &x, &y, &out);
            }
        }
        "Eltwise" => {
            let t = pu(0, 1);
            let coeff = p.as_ref().map(|t| t.f32s(1)).unwrap_or_default();
            if coeff.iter().any(|&c| c != 1.0) {
                return Err("eltwise coefficients".into());
            }
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            match t {
                0 => {
                    let mut acc = x.clone();
                    for (i, v) in ins.iter().enumerate().skip(1) {
                        let o = if i + 1 == ins.len() { out.clone() } else { g.temp(&out) };
                        g.bin("Mul", &acc, v, &o);
                        acc = o;
                    }
                }
                1 => g.node("Sum", &refs, &[&out], Json::object()),
                2 => g.node("Max", &refs, &[&out], Json::object()),
                _ => g.bin("Sub", &x, refs.get(1).copied().unwrap_or(""), &out),
            }
        }
        "Softmax" => g.node("Softmax", &[&x], &[&out], obj! { "axis" => pi(0, 1) }),
        "Concat" => {
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("Concat", &refs, &[&out], obj! { "axis" => pi(0, 0) });
        }
        "Flatten" => {
            g.node("Flatten", &[&x], &[&out], obj! { "axis" => pi(0, 1) });
            rank = 2;
        }
        "Reshape" => {
            if pu(1, 0) == 1 {
                return Err("an NHWC reshape".into());
            }
            if let Some(s) = ins.get(1) {
                g.bin("Reshape", &x, s, &out);
            } else {
                let dims: Vec<i64> = p.as_ref().map(|t| t.i32s(0)).unwrap_or_default().into_iter().map(i64::from).collect();
                rank = dims.len();
                g.reshape(&x, &dims, &out);
            }
        }
        "Shape" => {
            g.un("Shape", &x, &out);
            rank = 1;
        }
        "Rank" => {
            let t = g.temp(&out);
            g.un("Shape", &x, &t);
            g.un("Size", &t, &out);
            rank = 0;
        }
        "SliceTf" => {
            let (b, s) = (ins.get(1).cloned().ok_or("begin missing")?, ins.get(2).cloned().ok_or("size missing")?);
            let e = g.temp(&out);
            g.bin("Add", &b, &s, &e);
            g.node("Slice", &[&x, &b, &e], &[&out], Json::object());
        }
        "StridedSlice" => {
            let from_onnx = pi(7, 0) == 1;
            if !from_onnx && (2..=6).any(|i| pi(i, 0) != 0) {
                return Err("strided slice masks".into());
            }
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            if from_onnx {
                g.node("Slice", &refs, &[&out], Json::object());
            } else {
                // TensorFlow order (x, begin, end, strides): axes are all leading ones.
                let (b, e) = (refs.get(1).copied().unwrap_or(""), refs.get(2).copied().unwrap_or(""));
                let st = refs.get(3).copied().unwrap_or("");
                let (sh, n, ax) = (g.temp(&out), g.temp(&out), g.temp(&out));
                g.un("Shape", b, &sh);
                g.node("ReduceProd", &[&sh], &[&n], obj! { "keepdims" => 0 });
                let (z, one) = (g.scalar(0.0), g.scalar(1.0));
                g.node("Range", &[&z, &n, &one], &[&ax], Json::object());
                g.node("Slice", &[&x, b, e, &ax, st], &[&out], Json::object());
            }
        }
        "Unsqueeze" | "Squeeze" | "ExpandDims" => {
            let dims: Vec<i64> = p.as_ref().map(|t| t.i32s(0)).unwrap_or_default().into_iter().map(i64::from).collect();
            let onnx = if kind == "Squeeze" { "Squeeze" } else { "Unsqueeze" };
            if let (true, Some(a)) = (dims.is_empty() && kind == "ExpandDims", ins.get(1)) {
                g.bin("Unsqueeze", &x, a, &out);
            } else {
                let a = g.ints(&dims);
                g.bin(onnx, &x, &a, &out);
            }
            rank = if onnx == "Squeeze" { xr.saturating_sub(dims.len()) } else { xr + dims.len() };
        }
        "Scale" => {
            let t = p.ok_or("no parameters")?;
            let (s, b) = (t.f32s(1), t.f32s(2));
            let n = s.len() as i64;
            let sn = g.weight(source, &format!("{lname}.scale"), vec![n, 1, 1], s);
            if b.len() as i64 == n {
                let bn = g.weight(source, &format!("{lname}.bias"), vec![n, 1, 1], b);
                let t1 = g.temp(&out);
                g.bin("Mul", &x, &sn, &t1);
                g.bin("Add", &t1, &bn, &out);
            } else {
                g.bin("Mul", &x, &sn, &out);
            }
        }
        "InnerProduct" => {
            let t = p.ok_or("no parameters")?;
            let o = t.i32(0, 0) as i64;
            let mut w = t.f32s(3);
            if w.is_empty() {
                if let Some(qp) = t.table(7) {
                    w = decode_idst_quan(&qp, o.max(0) as usize, None)?;
                }
            }
            if o < 1 || w.is_empty() || w.len() as i64 % o != 0 {
                return Err("weights do not match the output count".into());
            }
            let k = w.len() as i64 / o;
            let wn = g.weight(source, &format!("{lname}.weight"), if t.bool(6) { vec![k, o] } else { vec![o, k] }, w);
            let f = g.temp(&out);
            g.node("Flatten", &[&x], &[&f], obj! { "axis" => t.i32(5, 1).max(1) });
            let mut inputs = vec![f, wn];
            let b = t.f32s(4);
            if b.len() as i64 == o {
                inputs.push(g.weight(source, &format!("{lname}.bias"), vec![o], b));
            }
            let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            g.node("Gemm", &refs, &[&out], obj! { "transB" => i64::from(!t.bool(6)) });
            rank = 2;
        }
        "MatMul" => {
            let t = p.ok_or("no parameters")?;
            let trans_a = t.bool(1);
            let trans_b = t.bool(2);
            let mut a = x.clone();
            if trans_a {
                let ta = g.temp(&out);
                g.transpose(&a, &[1, 0], &ta);
                a = ta;
            }
            let b_in = if let Some(b_name) = ins.get(1) {
                if trans_b {
                    let tb = g.temp(&out);
                    g.transpose(b_name, &[1, 0], &tb);
                    tb
                } else {
                    b_name.clone()
                }
            } else {
                let w = t.f32s(3);
                if w.is_empty() {
                    return Err("MatMul missing second input and weight".into());
                }
                let bias = t.f32s(4);
                let n = if !bias.is_empty() { bias.len() as i64 } else { 1 };
                let k = (w.len() as i64) / n.max(1);
                let shape = if trans_b { vec![n, k] } else { vec![k, n] };
                let wn = g.weight(source, &format!("{lname}.weight"), shape, w);
                if trans_b {
                    let tb = g.temp(&out);
                    g.transpose(&wn, &[1, 0], &tb);
                    tb
                } else {
                    wn
                }
            };
            let bias_v = t.f32s(4);
            if !bias_v.is_empty() {
                let mm = g.temp(&out);
                g.bin("MatMul", &a, &b_in, &mm);
                let bn = g.weight(source, &format!("{lname}.bias"), vec![bias_v.len() as i64], bias_v);
                g.bin("Add", &mm, &bn, &out);
            } else if let Some(b3) = ins.get(2) {
                let mm = g.temp(&out);
                g.bin("MatMul", &a, &b_in, &mm);
                g.bin("Add", &mm, b3, &out);
            } else {
                g.bin("MatMul", &a, &b_in, &out);
            }
        }
        "Permute" => {
            let perm: Vec<i64> = p.as_ref().map(|t| t.i32s(0)).unwrap_or_default().into_iter().map(i64::from).collect();
            g.transpose(&x, &perm, &out);
        }
        "Transpose" => {
            if let Some(perm_in) = ins.get(1) {
                // Static perm from Constant node if present.
                let perm: Option<Vec<i64>> = g.nodes.iter().find_map(|n| {
                    if n.get("outputs").and_then(Json::as_array).and_then(|a| a.first()).and_then(Json::as_str) == Some(perm_in.as_str()) {
                        n.at(&["attrs", "value", "values"]).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).collect())
                    } else {
                        None
                    }
                });
                if let Some(pm) = perm {
                    g.transpose(&x, &pm, &out);
                } else {
                    return Err("dynamic Transpose perm".into());
                }
            } else {
                g.node("Transpose", &[&x], &[&out], Json::object());
            }
        }
        "Raster" => {
            let out_idx = op.i32s(4).first().copied().unwrap_or(-1);
            let in_idxs = op.i32s(0);
            let desc = extra_desc.get(&out_idx).ok_or("Raster missing extraTensorDescribe")?;
            let dims = desc.dims.clone();
            rank = dims.len();
            let mut flat_regs: Vec<i64> = Vec::with_capacity(desc.regions.len() * 12);
            for (ri, r) in desc.regions.iter().enumerate() {
                let src_slot = if r.origin >= 0 {
                    in_idxs.iter().position(|&id| id == r.origin).unwrap_or(ri.min(ins.len().saturating_sub(1)))
                } else {
                    ri.min(ins.len().saturating_sub(1))
                };
                flat_regs.extend([
                    src_slot as i64,
                    r.src_off,
                    r.src_stride[0],
                    r.src_stride[1],
                    r.src_stride[2],
                    r.dst_off,
                    r.dst_stride[0],
                    r.dst_stride[1],
                    r.dst_stride[2],
                    r.size[0],
                    r.size[1],
                    r.size[2],
                ]);
            }
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            g.node("MnnRaster", &refs, &[&out], obj! { "dims" => dims, "regions" => flat_regs });
        }
        "Interp" => {
            let t = p.ok_or("no parameters")?;
            let (ws, hs) = (t.f32(0, 0.0), t.f32(1, 0.0));
            let mode = match t.i32(4, 1) {
                1 => "nearest",
                2 => "linear",
                3 => "cubic",
                other => return Err(format!("resize type {other}")),
            };
            let ct = match t.u8(10, 0) {
                1 => "align_corners",
                2 => "half_pixel",
                3 => "pytorch_half_pixel",
                4 => "asymmetric",
                5 => "tf_half_pixel_for_nn",
                _ if t.bool(5) => "align_corners",
                _ if t.bool(6) => "half_pixel",
                _ => "asymmetric",
            };
            let attrs = obj! { "mode" => mode, "coordinate_transformation_mode" => ct, "nearest_mode" => "floor", "cubic_coeff_a" => t.f32(9, -0.75) };
            if let Some(second) = ins.get(1) {
                // A second input: float scales [n, c, h, w], or integer output sizes.
                let int = g.nodes.iter().any(|n| n.get("outputs").and_then(Json::as_array).is_some_and(|o| o.first().and_then(Json::as_str) == Some(second.as_str())) && n.at(&["attrs", "value", "dtype"]).and_then(Json::as_str) == Some("int64"));
                if int {
                    g.node("Resize", &[&x, "", "", second], &[&out], attrs);
                } else {
                    g.node("Resize", &[&x, "", second], &[&out], attrs);
                }
            } else if ws > 0.0 && hs > 0.0 {
                let sc = g.constant(&out, vec![4], vec![1.0, 1.0, hs, ws]);
                g.node("Resize", &[&x, "", &sc], &[&out], attrs);
            } else {
                return Err("resize without scales".into());
            }
        }
        "Select" => {
            let refs: Vec<&str> = ins.iter().map(String::as_str).collect();
            if refs.len() != 3 {
                return Err("select needs three inputs".into());
            }
            g.node("Where", &refs, &[&out], Json::object());
        }
        other => return Err(format!("{other} is not run")),
    }
    for o in outs {
        ranks.insert(o.clone(), rank);
    }
    Ok(())
}
