//! NCNN: a `.param` file (text: magic 7767517, layer and blob counts, one layer per line with
//! `id=value` parameters, arrays as `-233xx=n,v,...`; or binary `.param.bin` with layer type
//! indices from ncnn's layer registry) and a `.bin` file of weights read layer by layer.
//!
//! Weights that ncnn loads with "auto" type start with a 4-byte tag: 0x01306B47 fp16,
//! 0x01348B83 bf16, 0x000D4B38 int8, 0x0002C056 raw fp32, any other non-zero tag a 256-entry
//! float table followed by uint8 indices, zero raw fp32 (data padded to 4 bytes). Blobs in ncnn
//! have no batch axis; the graph adds one (ncnn axis a is ONNX axis a + 1).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::memory::{read_file, MemorySource};
use super::netbuild::{census, f16, f32s, Net, MAX_NUMEL};
use crate::{bail, obj, Json, Result};

const MAGIC: u32 = 7_767_517;

/// ncnn's layer registry order (src/CMakeLists.txt `ncnn_add_layer`), for binary params.
const REGISTRY: [&str; 110] = [
    "AbsVal", "ArgMax", "BatchNorm", "Bias", "BNLL", "Concat", "Convolution", "Crop", "Deconvolution", "Dropout", "Eltwise", "ELU", "Embed", "Exp", "Flatten", "InnerProduct", "Input", "Log", "LRN",
    "MemoryData", "MVN", "Pooling", "Power", "PReLU", "Proposal", "Reduction", "ReLU", "Reshape", "ROIPooling", "Scale", "Sigmoid", "Slice", "Softmax", "Split", "SPP", "TanH", "Threshold", "Tile",
    "RNN", "LSTM", "BinaryOp", "UnaryOp", "ConvolutionDepthWise", "Padding", "Squeeze", "ExpandDims", "Normalize", "Permute", "PriorBox", "DetectionOutput", "Interp", "DeconvolutionDepthWise",
    "ShuffleChannel", "InstanceNorm", "Clip", "Reorg", "YoloDetectionOutput", "Quantize", "Dequantize", "Yolov3DetectionOutput", "PSROIPooling", "ROIAlign", "Packing", "Requantize", "Cast",
    "HardSigmoid", "SELU", "HardSwish", "Noop", "PixelShuffle", "DeepCopy", "Mish", "StatisticsPooling", "Swish", "Gemm", "GroupNorm", "LayerNorm", "Softplus", "GRU", "MultiHeadAttention", "GELU",
    "Convolution1D", "Pooling1D", "ConvolutionDepthWise1D", "Convolution3D", "ConvolutionDepthWise3D", "Pooling3D", "MatMul", "Deconvolution1D", "DeconvolutionDepthWise1D", "Deconvolution3D",
    "DeconvolutionDepthWise3D", "Einsum", "DeformableConv2D", "GLU", "Fold", "Unfold", "GridSample", "CumulativeSum", "CopyTo", "Erf", "Diag", "CELU", "Shrink", "RMSNorm", "Spectrogram",
    "InverseSpectrogram", "Flip", "SDPA", "RotaryEmbed",
];

pub fn sniff_text(head: &[u8]) -> bool {
    let t = String::from_utf8_lossy(&head[..head.len().min(256)]);
    let mut lines = t.lines();
    lines.next().map(str::trim) == Some("7767517") && lines.next().is_some_and(|l| l.split_whitespace().count() == 2 && l.split_whitespace().all(|v| v.parse::<u32>().is_ok()))
}

pub fn sniff_binary(head: &[u8]) -> bool {
    head.len() >= 12 && u32::from_le_bytes([head[0], head[1], head[2], head[3]]) == MAGIC
}

/// One parameter: raw 32-bit words; `float` says how text spelled it (None for binary files).
#[derive(Clone)]
struct PVal {
    words: Vec<u32>,
    float: Option<bool>,
    array: bool,
}

#[derive(Default, Clone)]
struct Params(HashMap<i32, PVal>);

impl Params {
    fn int(&self, id: i32, d: i32) -> i32 {
        match self.0.get(&id) {
            Some(v) if !v.words.is_empty() => if v.float == Some(true) { f32::from_bits(v.words[0]) as i32 } else { v.words[0] as i32 },
            _ => d,
        }
    }
    fn float(&self, id: i32, d: f32) -> f32 {
        match self.0.get(&id) {
            Some(v) if !v.words.is_empty() => if v.float == Some(false) { v.words[0] as i32 as f32 } else { f32::from_bits(v.words[0]) },
            _ => d,
        }
    }
    fn ints(&self, id: i32) -> Vec<i32> {
        self.0.get(&id).filter(|v| v.array).map(|v| v.words.iter().map(|&w| if v.float == Some(true) { f32::from_bits(w) as i32 } else { w as i32 }).collect()).unwrap_or_default()
    }
    fn floats(&self, id: i32) -> Vec<f32> {
        self.0.get(&id).filter(|v| v.array).map(|v| v.words.iter().map(|&w| if v.float == Some(false) { w as i32 as f32 } else { f32::from_bits(w) }).collect()).unwrap_or_default()
    }
}

struct Layer {
    kind: String,
    name: String,
    bottoms: Vec<String>,
    tops: Vec<String>,
    p: Params,
}

fn text_value(v: &str) -> Option<(u32, bool)> {
    let v = v.trim();
    let is_float = v.contains('.') || v.contains('e') || v.contains('E');
    if is_float {
        v.parse::<f32>().ok().map(|f| (f.to_bits(), true))
    } else {
        v.parse::<i64>().ok().map(|i| (i as i32 as u32, false))
    }
}

fn parse_text(text: &str) -> Result<Vec<Layer>> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    if lines.next().map(str::trim) != Some("7767517") {
        bail!("not an ncnn param file (magic 7767517 missing)");
    }
    let counts: Vec<usize> = lines.next().unwrap_or("").split_whitespace().filter_map(|v| v.parse().ok()).collect();
    let n = counts.first().copied().unwrap_or(0).min(1 << 16);
    let mut out = Vec::with_capacity(n);
    for line in lines.take(n) {
        let mut tok = line.split_whitespace();
        let (Some(kind), Some(name), Some(ni), Some(no)) = (tok.next(), tok.next(), tok.next(), tok.next()) else { bail!("short layer line: {line}") };
        let (ni, no): (usize, usize) = (ni.parse().unwrap_or(usize::MAX), no.parse().unwrap_or(usize::MAX));
        if ni > 4096 || no > 4096 {
            bail!("layer {name}: bad blob counts");
        }
        let bottoms: Vec<String> = tok.by_ref().take(ni).map(String::from).collect();
        let tops: Vec<String> = tok.by_ref().take(no).map(String::from).collect();
        if bottoms.len() != ni || tops.len() != no {
            bail!("layer {name}: missing blob names");
        }
        let mut p = Params::default();
        for kv in tok {
            let Some((k, v)) = kv.split_once('=') else { continue };
            let Ok(id) = k.parse::<i32>() else { continue };
            if id <= -23300 {
                let Some(key) = id.checked_neg().and_then(|v| v.checked_sub(23300)) else { continue };
                let mut parts = v.split(',');
                let count: usize = parts.next().and_then(|c| c.trim().parse().ok()).unwrap_or(0);
                let vals: Vec<(u32, bool)> = parts.take(count.min(1 << 16)).filter_map(text_value).collect();
                let float = vals.iter().any(|v| v.1);
                let words = vals.iter().map(|&(w, f)| if float && !f { (w as i32 as f32).to_bits() } else { w }).collect();
                p.0.insert(key, PVal { words, float: Some(float), array: true });
            } else if let Some((w, f)) = text_value(v) {
                p.0.insert(id, PVal { words: vec![w], float: Some(f), array: false });
            }
        }
        out.push(Layer { kind: kind.to_string(), name: name.to_string(), bottoms, tops, p });
    }
    Ok(out)
}

fn parse_binary(b: &[u8]) -> Result<Vec<Layer>> {
    let mut pos = 0usize;
    let mut word = || -> Result<u32> {
        let end = pos.checked_add(4).ok_or_else(|| crate::Error::new("the binary param ends early"))?;
        let s = b.get(pos..end).ok_or_else(|| crate::Error::new("the binary param ends early"))?;
        pos = end;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    if word()? != MAGIC {
        bail!("not an ncnn binary param");
    }
    let layers = word()? as usize;
    let _blobs = word()?;
    if layers > 1 << 16 {
        bail!("too many layers");
    }
    let mut out = Vec::with_capacity(layers);
    for i in 0..layers {
        let t = word()? as usize;
        let kind = if t & 0x100 != 0 { format!("custom{}", t & 0xff) } else { REGISTRY.get(t).map_or_else(|| format!("type{t}"), |s| s.to_string()) };
        let (ni, no) = (word()? as usize, word()? as usize);
        if ni > 4096 || no > 4096 {
            bail!("layer {i}: bad blob counts");
        }
        let bottoms = (0..ni).map(|_| word().map(|w| format!("blob{w}"))).collect::<Result<Vec<_>>>()?;
        let tops = (0..no).map(|_| word().map(|w| format!("blob{w}"))).collect::<Result<Vec<_>>>()?;
        let mut p = Params::default();
        for _ in 0..4096 {
            let id = word()? as i32;
            if id == -233 {
                break;
            }
            if id <= -23300 {
                let Some(key) = id.checked_neg().and_then(|v| v.checked_sub(23300)) else {
                    bail!("layer {i}: bad parameter id");
                };
                let n = word()? as usize;
                if n > 1 << 20 {
                    bail!("layer {i}: parameter array too long");
                }
                let words = (0..n).map(|_| word()).collect::<Result<Vec<_>>>()?;
                p.0.insert(key, PVal { words, float: None, array: true });
            } else {
                p.0.insert(id, PVal { words: vec![word()?], float: None, array: false });
            }
        }
        out.push(Layer { kind, name: format!("{}_{i}", REGISTRY.get(t).copied().unwrap_or("layer")), bottoms, tops, p });
    }
    Ok(out)
}

struct ModelBin<'a> {
    b: &'a [u8],
    pos: usize,
}

impl ModelBin<'_> {
    fn raw(&mut self, n: usize) -> Option<Vec<f32>> {
        let end = self.pos.checked_add(n.checked_mul(4)?)?;
        let s = self.b.get(self.pos..end)?;
        self.pos = end;
        Some(f32s(s))
    }
    fn skip(&mut self, n: usize) -> Option<&[u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.b.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    /// `load(n, 0)`: a tagged array; returns values and the stored type.
    fn auto(&mut self, n: usize) -> Option<(Vec<f32>, &'static str)> {
        let tag = self.skip(4)?;
        let (f0, tagv) = (tag[0], u32::from_le_bytes([tag[0], tag[1], tag[2], tag[3]]));
        let flag: u32 = tag.iter().map(|&x| u32::from(x)).sum();
        let pad4 = |x: usize| x.checked_add(3).map(|v| (v / 4) * 4);
        match tagv {
            0x0130_6B47 => {
                let s = self.skip(pad4(n.checked_mul(2)?)?)?;
                Some((s.chunks_exact(2).take(n).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect(), "float16"))
            }
            0x0134_8B83 => {
                let s = self.skip(pad4(n.checked_mul(2)?)?)?;
                Some((s.chunks_exact(2).take(n).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(), "bfloat16"))
            }
            0x000D_4B38 => {
                let v: Vec<f32> = self.skip(pad4(n)?)?.iter().take(n).map(|&v| f32::from(v as i8)).collect();
                Some((v, "int8"))
            }
            0x0002_C056 => self.raw(n).map(|v| (v, "float32")),
            _ if flag != 0 => {
                let table = self.raw(256)?;
                let idx = self.skip(pad4(n)?)?;
                Some((idx.iter().take(n).map(|&i| table[i as usize]).collect(), "uint8 table"))
            }
            _ if f0 == 0 => self.raw(n).map(|v| (v, "float32")),
            _ => None,
        }
    }
}

/// Layers ncnn gives no weights.
const WEIGHTLESS: [&str; 40] = [
    "Input", "ReLU", "Sigmoid", "TanH", "Pooling", "BinaryOp", "UnaryOp", "Eltwise", "Concat", "Split", "Slice", "Softmax", "Reshape", "Flatten", "Interp", "Clip", "HardSigmoid", "HardSwish",
    "Mish", "Swish", "Dropout", "Noop", "ELU", "GELU", "Softplus", "AbsVal", "BNLL", "Exp", "Log", "Power", "ShuffleChannel", "Squeeze", "ExpandDims", "PixelShuffle", "Permute", "Crop", "Erf",
    "SELU", "Reorg", "LRN",
];

fn companion(path: &Path) -> (PathBuf, Option<PathBuf>) {
    let s = path.to_string_lossy().to_string();
    let lower = s.to_lowercase();
    if lower.ends_with(".param.bin") {
        let base = &s[..s.len() - ".param.bin".len()];
        return (path.to_path_buf(), Some(PathBuf::from(format!("{base}.bin"))).filter(|p| p.is_file()));
    }
    if lower.ends_with(".param") {
        return (path.to_path_buf(), Some(path.with_extension("bin")).filter(|p| p.is_file()));
    }
    // A .bin: its .param (text) or .param.bin.
    let base = path.with_extension("");
    let text = base.with_extension("param");
    let bin = PathBuf::from(format!("{}.param.bin", base.to_string_lossy()));
    (if text.is_file() { text } else { bin }, Some(path.to_path_buf()))
}

/// A `.param.bin`, or a weights `.bin` with its `.param` / `.param.bin` beside it.
pub fn is_ncnn_bin(path: &Path) -> bool {
    let name = path.to_string_lossy().to_lowercase();
    if name.ends_with(".param.bin") {
        let mut head = [0u8; 12];
        return std::fs::File::open(path).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head)).is_ok() && sniff_binary(&head);
    }
    let (p, _) = companion(path);
    p != path && p.is_file()
}

pub fn open(path: &Path) -> Result<MemorySource> {
    let name = crate::source::display_name(path);
    let (param_path, bin_path) = companion(path);
    let pbytes = read_file(&param_path)?;
    let binary = sniff_binary(&pbytes);
    let layers = if binary { parse_binary(&pbytes) } else { parse_text(&String::from_utf8_lossy(&pbytes)) }.map_err(|e| crate::Error::new(format!("{name}: {e}")))?;
    let wbytes = match &bin_path {
        Some(p) => Some(read_file(p)?),
        None => None,
    };
    let mut source = MemorySource::new(path, "ncnn");
    let kinds: Vec<String> = layers.iter().map(|l| l.kind.clone()).collect();
    source.extras = obj! { "operators" => census(&kinds) };
    source.metadata = obj! {
        "opsets" => obj! { "ai.onnx" => 17 },
        "layers" => layers.len(),
        "param_format" => if binary { "binary (.param.bin)" } else { "text" },
        "param" => crate::source::display_name(&param_path),
    };
    let mut mb = wbytes.as_deref().map(|b| ModelBin { b, pos: 0 });
    let result = lower(&mut source, &layers, mb.as_mut());
    if let Some(m) = &mb {
        source.metadata.insert("weight_bytes_read", m.pos);
    } else {
        source.metadata.insert("note", "no .bin weights beside the .param: structure only");
    }
    match result {
        Ok(g) if mb.is_some() => source.graph = Some(g),
        Ok(_) => {}
        Err(e) => source.metadata.insert("graph_note", e),
    }
    Ok(source)
}

struct Ctx<'s, 'b, 'm> {
    g: Net,
    source: &'s mut MemorySource,
    mb: Option<&'m mut ModelBin<'b>>,
    /// ONNX rank of each value (with the batch axis).
    rank: HashMap<String, usize>,
    /// Blobs currently carrying quantized int8 integer values (in [-127, 127]) with their scale.
    int8_scale: HashMap<String, f32>,
}

impl Ctx<'_, '_, '_> {
    fn raw(&mut self, n: i64, what: &str, layer: &str) -> std::result::Result<Vec<f32>, String> {
        let n = usize::try_from(n).ok().filter(|&n| n as u64 <= MAX_NUMEL).ok_or_else(|| format!("{layer}: bad {what} size"))?;
        match self.mb.as_deref_mut() {
            Some(m) => m.raw(n).ok_or_else(|| format!("{layer}: the .bin ends before its {what}")),
            None => Ok(Vec::new()),
        }
    }
    fn auto(&mut self, n: i64, what: &str, layer: &str) -> std::result::Result<(Vec<f32>, &'static str), String> {
        let n = usize::try_from(n).ok().filter(|&n| n as u64 <= MAX_NUMEL).ok_or_else(|| format!("{layer}: bad {what} size"))?;
        match self.mb.as_deref_mut() {
            Some(m) => m.auto(n).ok_or_else(|| format!("{layer}: the .bin ends before its {what}")),
            None => Ok((Vec::new(), "float32")),
        }
    }
    fn tensor(&mut self, name: &str, shape: Vec<i64>, values: Vec<f32>, dtype: &str) -> String {
        if !values.is_empty() && super::netbuild::numel(&shape) == values.len() as u64 {
            let us: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            let per = match dtype { "float16" | "bfloat16" => 2, "int8" | "uint8 table" => 1, _ => 4 };
            if dtype != "float32" {
                // The decoded values are what the graph uses; the stored type is shown in the name's info.
                self.source.push(name, us, "float32", values.len() as u64 * per, values);
            } else {
                self.source.push(name, us, "float32", values.len() as u64 * 4, values);
            }
            name.to_string()
        } else {
            self.g.weight(self.source, name, shape, values)
        }
    }
}

fn lower(source: &mut MemorySource, layers: &[Layer], mb: Option<&mut ModelBin>) -> std::result::Result<Json, String> {
    let mut cx = Ctx { g: Net::default(), source, mb, rank: HashMap::new(), int8_scale: HashMap::new() };
    let mut consumed: HashSet<String> = HashSet::new();
    let mut produced: Vec<String> = Vec::new();
    for l in layers {
        for b in &l.bottoms {
            consumed.insert(b.clone());
        }
        produced.extend(l.tops.iter().cloned());
        lower_layer(&mut cx, l).map_err(|e| format!("layer {} ({}): {e}", l.name, l.kind))?;
    }
    if cx.g.inputs.is_empty() {
        return Err("the network has no Input layer".into());
    }
    for p in &produced {
        if !consumed.contains(p) && !cx.g.inputs.iter().any(|i| i.get("name").and_then(Json::as_str) == Some(p)) {
            cx.g.output(p);
        }
    }
    Ok(cx.g.graph())
}

fn act(cx: &mut Ctx, l: &Layer, x: &str, out: &str) -> std::result::Result<(), String> {
    let p = l.p.floats(10);
    let g = &mut cx.g;
    match l.p.int(9, 0) {
        0 => g.un("Identity", x, out),
        1 => g.un("Relu", x, out),
        2 => g.node("LeakyRelu", &[x], &[out], obj! { "alpha" => p.first().copied().unwrap_or(0.0) }),
        3 => g.clip(x, out, p.first().copied().unwrap_or(f32::MIN), p.get(1).copied().unwrap_or(f32::MAX)),
        4 => g.un("Sigmoid", x, out),
        5 => g.un("Mish", x, out),
        6 => {
            // ncnn HardSwish = x * hardsigmoid(x).
            let t = g.temp(out);
            g.node("HardSigmoid", &[x], &[&t], obj! { "alpha" => p.first().copied().unwrap_or(0.2), "beta" => p.get(1).copied().unwrap_or(0.5) });
            g.bin("Mul", x, &t, out);
        }
        other => return Err(format!("fused activation {other}")),
    }
    Ok(())
}

fn lower_layer(cx: &mut Ctx, l: &Layer) -> std::result::Result<(), String> {
    let x = l.bottoms.first().cloned().unwrap_or_default();
    let out = l.tops.first().cloned().unwrap_or_default();
    let xr = cx.rank.get(&x).copied().unwrap_or(4);
    let p = &l.p;
    // ncnn axis (no batch) -> ONNX axis.
    let axis = |a: i32, r: usize| -> i64 { (if a < 0 { a + r as i32 - 1 } else { a }) as i64 + 1 };
    let mut rank_out = xr;
    match l.kind.as_str() {
        "Input" => {
            let (w, h, c) = (p.int(0, 0), p.int(1, 0), p.int(2, 0));
            let shape: Vec<i64> = match (w > 0, h > 0, c > 0) {
                (true, true, true) => vec![1, c as i64, h as i64, w as i64],
                (true, true, false) => vec![1, h as i64, w as i64],
                (true, false, false) => vec![1, w as i64],
                _ => vec![1, 3, 224, 224],
            };
            rank_out = shape.len();
            for t in &l.tops {
                cx.g.input(t, shape.clone());
                cx.rank.insert(t.clone(), rank_out);
            }
            return Ok(());
        }
        "MemoryData" => {
            let (w, h, c) = (p.int(0, 0).max(0) as i64, p.int(1, 0).max(0) as i64, p.int(2, 0).max(0) as i64);
            let shape: Vec<i64> = if c > 0 { vec![1, c, h.max(1), w.max(1)] } else if h > 0 { vec![1, h, w.max(1)] } else { vec![1, w.max(1)] };
            let v = cx.raw(super::netbuild::numel(&shape) as i64, "data", &l.name)?;
            rank_out = shape.len();
            let t = cx.tensor(&format!("{}.data", l.name), shape, v, "float32");
            cx.g.un("Identity", &t, &out);
        }
        "Convolution" | "ConvolutionDepthWise" | "Deconvolution" | "DeconvolutionDepthWise" => {
            let deconv = l.kind.starts_with("Deconv");
            let o = p.int(0, 0) as i64;
            let kw = p.int(1, 0) as i64;
            let kh = p.int(11, kw as i32) as i64;
            let dw = p.int(2, 1) as i64;
            let dh = p.int(12, dw as i32) as i64;
            let sw = p.int(3, 1) as i64;
            let sh = p.int(13, sw as i32) as i64;
            let pl = p.int(4, 0);
            let pr = p.int(15, pl);
            let pt = p.int(14, pl);
            let pb = p.int(16, pt);
            let bias = p.int(5, 0) != 0;
            let size = p.int(6, 0) as i64;
            let group = if l.kind.ends_with("DepthWise") { p.int(7, 1).max(1) as i64 } else { 1 };
            let int8 = p.int(8, 0);
            let kvol = o.checked_mul(kw).and_then(|v| v.checked_mul(kh));
            if o < 1 || kw < 1 || kh < 1 || size < 1 || sw < 1 || sh < 1 {
                return Err("bad convolution parameters".into());
            }
            let Some(kvol) = kvol.filter(|&v| v > 0 && size % v == 0) else {
                return Err("bad convolution parameters".into());
            };
            if p.int(19, 0) != 0 {
                return Err("dynamic weights".into());
            }
            let inner = size / kvol;
            let (wv, dt) = cx.auto(size, "weights", &l.name)?;
            let bv = if bias { cx.raw(o, "bias", &l.name)? } else { Vec::new() };
            let mut int8_info: Option<(Vec<f32>, f32, Option<f32>)> = None;
            if int8 != 0 {
                let n_wscales = if group > 1 { group } else { o };
                let scales = cx.raw(n_wscales, "int8 scales", &l.name)?;
                let in_s = cx.raw(1, "input scale", &l.name)?;
                let out_s = if int8 > 100 { Some(cx.raw(1, "output scale", &l.name)?) } else { None };
                let in_scale = in_s.first().copied().unwrap_or(1.0);
                let out_scale = out_s.and_then(|v| v.first().copied());
                if dt == "int8" && !scales.is_empty() {
                    int8_info = Some((scales, in_scale, out_scale));
                }
            }
            let wname = cx.tensor(&format!("{}.weight", l.name), vec![o, inner, kh, kw], wv, dt);
            let mut attrs = obj! { "kernel_shape" => vec![kh, kw], "strides" => vec![sh, sw], "dilations" => vec![dh, dw], "group" => group };
            match pl {
                -233 => attrs.insert("auto_pad", "SAME_UPPER"),
                -234 => attrs.insert("auto_pad", "SAME_LOWER"),
                _ => attrs.insert("pads", vec![pt as i64, pl as i64, pb as i64, pr as i64]),
            }
            let wfinal = if deconv {
                // ncnn stores [out, in/g, kh, kw] per group; ONNX ConvTranspose wants [in, out/g, kh, kw].
                let t = cx.g.temp(&wname);
                if group == 1 {
                    cx.g.transpose(&wname, &[1, 0, 2, 3], &t);
                } else {
                    let (r1, tr) = (cx.g.temp(&wname), cx.g.temp(&wname));
                    cx.g.reshape(&wname, &[group, o / group, inner, kh, kw], &r1);
                    cx.g.transpose(&r1, &[0, 2, 1, 3, 4], &tr);
                    cx.g.reshape(&tr, &[group * inner, o / group, kh, kw], &t);
                }
                let opr = p.int(18, 0) as i64;
                let opb = p.int(19, opr as i32) as i64;
                if opr != 0 || opb != 0 {
                    attrs.insert("output_padding", vec![opb, opr]);
                }
                if p.int(20, 0) != 0 {
                    return Err("explicit output size".into());
                }
                t
            } else {
                wname
            };
            if let Some((w_scales, in_scale, out_scale)) = int8_info {
                // NCNN int8 path: quantize float activation to int8 [-127, 127] (unless already int8),
                // accumulate int8 x int8 exactly, dequantize by 1/(in_scale * w_scale[oc]), add bias,
                // apply activation, and requantize to int8 [-127, 127] when int8_scale_term > 100.
                let xq = ncnn_quantize_input(cx, &x, in_scale, &out);
                let acc = cx.g.temp(&out);
                cx.g.node(if deconv { "ConvTranspose" } else { "Conv" }, &[&xq, &wfinal], &[&acc], attrs);
                let per_scale = (o as usize / w_scales.len().max(1)).max(1);
                let deq_vals: Vec<f32> = (0..o as usize)
                    .map(|oc| {
                        let ws = w_scales.get(oc / per_scale).copied().unwrap_or(1.0);
                        if in_scale == 0.0 || ws == 0.0 { 0.0 } else { 1.0 / (in_scale * ws) }
                    })
                    .collect();
                let deq_t = cx.g.constant(&out, vec![1, o, 1, 1], deq_vals);
                let deq_out = cx.g.temp(&out);
                cx.g.bin("Mul", &acc, &deq_t, &deq_out);
                let pre_act = if bias {
                    let bt = cx.tensor(&format!("{}.bias", l.name), vec![1, o, 1, 1], bv, "float32");
                    let added = cx.g.temp(&out);
                    cx.g.bin("Add", &deq_out, &bt, &added);
                    added
                } else {
                    deq_out
                };
                if let Some(os) = out_scale {
                    let act_out = cx.g.temp(&out);
                    act(cx, l, &pre_act, &act_out)?;
                    ncnn_quantize_to(cx, &act_out, os, &out);
                    cx.int8_scale.insert(out.clone(), os);
                } else {
                    act(cx, l, &pre_act, &out)?;
                }
            } else {
                let mut inputs = vec![x.clone(), wfinal];
                if bias {
                    inputs.push(cx.tensor(&format!("{}.bias", l.name), vec![o], bv, "float32"));
                }
                let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                let t = cx.g.temp(&out);
                cx.g.node(if deconv { "ConvTranspose" } else { "Conv" }, &refs, &[&t], attrs);
                act(cx, l, &t, &out)?;
            }
            rank_out = 4;
        }
        "InnerProduct" => {
            let o = p.int(0, 0) as i64;
            let bias = p.int(1, 0) != 0;
            let size = p.int(2, 0) as i64;
            let int8 = p.int(8, 0);
            if o < 1 || size < 1 || size % o != 0 {
                return Err("bad inner product parameters".into());
            }
            let (wv, dt) = cx.auto(size, "weights", &l.name)?;
            let bv = if bias { cx.raw(o, "bias", &l.name)? } else { Vec::new() };
            let mut int8_info: Option<(Vec<f32>, f32)> = None;
            if int8 != 0 {
                let scales = cx.raw(o, "int8 scales", &l.name)?;
                let in_s = cx.raw(1, "input scale", &l.name)?;
                let in_scale = in_s.first().copied().unwrap_or(1.0);
                if dt == "int8" && !scales.is_empty() {
                    int8_info = Some((scales, in_scale));
                }
            }
            let w = cx.tensor(&format!("{}.weight", l.name), vec![o, size / o], wv, dt);
            let flat = cx.g.temp(&out);
            cx.g.node("Flatten", &[&x], &[&flat], obj! { "axis" => 1 });
            if let Some((w_scales, in_scale)) = int8_info {
                let already_i8 = cx.int8_scale.contains_key(&x);
                let xq = if already_i8 {
                    flat
                } else {
                    let q = cx.g.temp(&out);
                    ncnn_quantize_to(cx, &flat, in_scale, &q);
                    q
                };
                let acc = cx.g.temp(&out);
                cx.g.node("Gemm", &[&xq, &w], &[&acc], obj! { "transB" => 1 });
                let deq_vals: Vec<f32> = (0..o as usize)
                    .map(|oc| {
                        let ws = w_scales.get(oc).copied().unwrap_or(1.0);
                        if in_scale == 0.0 || ws == 0.0 { 0.0 } else { 1.0 / (in_scale * ws) }
                    })
                    .collect();
                let deq_t = cx.g.constant(&out, vec![1, o], deq_vals);
                let deq_out = cx.g.temp(&out);
                cx.g.bin("Mul", &acc, &deq_t, &deq_out);
                let pre_act = if bias {
                    let bt = cx.tensor(&format!("{}.bias", l.name), vec![o], bv, "float32");
                    let added = cx.g.temp(&out);
                    cx.g.bin("Add", &deq_out, &bt, &added);
                    added
                } else {
                    deq_out
                };
                act(cx, l, &pre_act, &out)?;
            } else {
                let mut inputs = vec![flat, w];
                if bias {
                    inputs.push(cx.tensor(&format!("{}.bias", l.name), vec![o], bv, "float32"));
                }
                let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
                let t = cx.g.temp(&out);
                cx.g.node("Gemm", &refs, &[&t], obj! { "transB" => 1 });
                act(cx, l, &t, &out)?;
            }
            rank_out = 2;
        }
        "BatchNorm" => {
            let c = p.int(0, 0) as i64;
            let eps = p.float(1, 0.0);
            let slope = cx.raw(c, "slope", &l.name)?;
            let mean = cx.raw(c, "mean", &l.name)?;
            let var = cx.raw(c, "variance", &l.name)?;
            let bias = cx.raw(c, "bias", &l.name)?;
            let names: Vec<String> = [("slope", slope), ("bias", bias), ("mean", mean), ("variance", var)].into_iter().map(|(k, v)| cx.tensor(&format!("{}.{k}", l.name), vec![c], v, "float32")).collect();
            cx.g.node("BatchNormalization", &[&x, &names[0], &names[1], &names[2], &names[3]], &[&out], obj! { "epsilon" => eps });
        }
        "Scale" => {
            let n = p.int(0, 0) as i64;
            if n == -233 {
                return Err("scale from a second input".into());
            }
            let s = cx.raw(n, "scale", &l.name)?;
            let shape = chan_shape(n, xr);
            let sname = cx.tensor(&format!("{}.scale", l.name), shape.clone(), s, "float32");
            if p.int(1, 0) != 0 {
                let b = cx.raw(n, "bias", &l.name)?;
                let bname = cx.tensor(&format!("{}.bias", l.name), shape, b, "float32");
                let t = cx.g.temp(&out);
                cx.g.bin("Mul", &x, &sname, &t);
                cx.g.bin("Add", &t, &bname, &out);
            } else {
                cx.g.bin("Mul", &x, &sname, &out);
            }
        }
        "PReLU" => {
            let n = p.int(0, 0) as i64;
            let s = cx.raw(n, "slope", &l.name)?;
            let shape = if n == 1 { vec![1] } else { chan_shape(n, xr) };
            let sname = cx.tensor(&format!("{}.slope", l.name), shape, s, "float32");
            cx.g.bin("PRelu", &x, &sname, &out);
        }
        "ReLU" => {
            let s = p.float(0, 0.0);
            if s == 0.0 {
                cx.g.un("Relu", &x, &out);
            } else {
                cx.g.node("LeakyRelu", &[&x], &[&out], obj! { "alpha" => s });
            }
        }
        "Sigmoid" => cx.g.un("Sigmoid", &x, &out),
        "TanH" => cx.g.un("Tanh", &x, &out),
        "Mish" => cx.g.un("Mish", &x, &out),
        "Swish" => cx.g.un("Swish", &x, &out),
        "GELU" => cx.g.un("Gelu", &x, &out),
        "ELU" => cx.g.node("Elu", &[&x], &[&out], obj! { "alpha" => p.float(0, 0.1) }),
        "AbsVal" => cx.g.un("Abs", &x, &out),
        "Softplus" => cx.g.un("Softplus", &x, &out),
        "Erf" => cx.g.un("Erf", &x, &out),
        "Dropout" | "Noop" => {
            let s = p.float(0, 1.0);
            if s == 1.0 {
                cx.g.un("Identity", &x, &out);
            } else {
                let k = cx.g.scalar(s);
                cx.g.bin("Mul", &x, &k, &out);
            }
        }
        "Clip" => cx.g.clip(&x, &out, p.float(0, f32::MIN), p.float(1, f32::MAX)),
        "HardSigmoid" => cx.g.node("HardSigmoid", &[&x], &[&out], obj! { "alpha" => p.float(0, 0.2), "beta" => p.float(1, 0.5) }),
        "HardSwish" => {
            let t = cx.g.temp(&out);
            cx.g.node("HardSigmoid", &[&x], &[&t], obj! { "alpha" => p.float(0, 0.2), "beta" => p.float(1, 0.5) });
            cx.g.bin("Mul", &x, &t, &out);
        }
        "Split" => {
            for t in &l.tops {
                cx.g.un("Identity", &x, t);
                cx.rank.insert(t.clone(), xr);
            }
            return Ok(());
        }
        "Concat" => {
            let a = axis(p.int(0, 0), xr);
            let refs: Vec<&str> = l.bottoms.iter().map(String::as_str).collect();
            cx.g.node("Concat", &refs, &[&out], obj! { "axis" => a });
        }
        "Softmax" => cx.g.node("Softmax", &[&x], &[&out], obj! { "axis" => axis(p.int(0, 0), xr) }),
        "Flatten" => {
            cx.g.node("Flatten", &[&x], &[&out], obj! { "axis" => 1 });
            rank_out = 2;
        }
        "Reshape" => {
            if !p.ints(6).is_empty() || p.0.contains_key(&6) {
                return Err("reshape by expression".into());
            }
            let (w, h, d, c) = (p.int(0, -233), p.int(1, -233), p.int(11, -233), p.int(2, -233));
            let dims: Vec<i64> = [c, d, h, w].iter().filter(|&&v| v != -233).map(|&v| v as i64).collect();
            if dims.is_empty() {
                return Err("reshape without a shape".into());
            }
            let mut shape = vec![1];
            shape.extend(&dims);
            rank_out = shape.len();
            cx.g.reshape(&x, &shape, &out);
        }
        "Pooling" => {
            let kind = p.int(0, 0);
            let kw = p.int(1, 0) as i64;
            let kh = p.int(11, kw as i32) as i64;
            let sw = p.int(2, 1) as i64;
            let sh = p.int(12, sw as i32) as i64;
            let pl = p.int(3, 0) as i64;
            let pr = p.int(14, pl as i32) as i64;
            let pt = p.int(13, pl as i32) as i64;
            let pb = p.int(15, pt as i32) as i64;
            let global = p.int(4, 0) != 0;
            let mode = p.int(5, 0);
            let include = p.int(6, 0);
            if p.int(7, 0) != 0 {
                let (ow, oh) = (p.int(8, 0), p.int(18, p.int(8, 0)));
                if ow == 1 && oh == 1 {
                    cx.g.un(if kind == 0 { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, &out);
                } else {
                    return Err("adaptive pooling to a size other than 1".into());
                }
            } else if global {
                // ncnn global pooling gives a flat [c] blob.
                let t = cx.g.temp(&out);
                cx.g.un(if kind == 0 { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, &t);
                cx.g.node("Flatten", &[&t], &[&out], obj! { "axis" => 1 });
                rank_out = 2;
            } else {
                let mut attrs = obj! { "kernel_shape" => vec![kh, kw], "strides" => vec![sh, sw] };
                match mode {
                    0 => {
                        attrs.insert("pads", vec![pt, pl, pb, pr]);
                        attrs.insert("ceil_mode", 1);
                    }
                    1 => attrs.insert("pads", vec![pt, pl, pb, pr]),
                    2 => attrs.insert("auto_pad", "SAME_UPPER"),
                    _ => attrs.insert("auto_pad", "SAME_LOWER"),
                }
                if kind == 1 {
                    attrs.insert("count_include_pad", i64::from(include != 0));
                }
                cx.g.node(if kind == 0 { "MaxPool" } else { "AveragePool" }, &[&x], &[&out], attrs);
            }
        }
        "BinaryOp" => {
            let op = p.int(0, 0);
            let onnx = ["Add", "Sub", "Mul", "Div", "Max", "Min", "Pow", "Sub", "Div", "Pow"];
            let Some(&name) = onnx.get(op as usize) else { return Err(format!("binary op {op}")) };
            let reverse = (7..=9).contains(&op);
            let b = if p.int(1, 0) != 0 {
                cx.g.scalar(p.float(2, 0.0))
            } else {
                let b = l.bottoms.get(1).cloned().ok_or("a second input is missing")?;
                let br = cx.rank.get(&b).copied().unwrap_or(4);
                // ncnn broadcasts a [c] vector over the channels of a [c,h,w] blob.
                if br == 2 && xr == 4 {
                    let t = cx.g.temp(&b);
                    let s = cx.g.ints(&[2, 3]);
                    cx.g.node("Unsqueeze", &[&b, &s], &[&t], Json::object());
                    t
                } else {
                    b
                }
            };
            if reverse {
                cx.g.bin(name, &b, &x, &out);
            } else {
                cx.g.bin(name, &x, &b, &out);
            }
        }
        "UnaryOp" => {
            let op = p.int(0, 0);
            let ops = ["Abs", "Neg", "Floor", "Ceil", "", "Sqrt", "", "Exp", "Log", "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Reciprocal", "Tanh"];
            match op {
                4 => cx.g.bin("Mul", &x, &x, &out),
                6 => {
                    let t = cx.g.temp(&out);
                    cx.g.un("Sqrt", &x, &t);
                    cx.g.un("Reciprocal", &t, &out);
                }
                _ => match ops.get(op as usize) {
                    Some(o) if !o.is_empty() => cx.g.un(o, &x, &out),
                    _ => return Err(format!("unary op {op}")),
                },
            }
        }
        "Eltwise" => {
            let op = p.int(0, 0);
            let coeffs = p.floats(1);
            let mut terms = Vec::new();
            for (i, b) in l.bottoms.iter().enumerate() {
                match coeffs.get(i) {
                    Some(&c) if op == 1 && c != 1.0 => {
                        let s = cx.g.scalar(c);
                        let t = cx.g.temp(&out);
                        cx.g.bin("Mul", b, &s, &t);
                        terms.push(t);
                    }
                    _ => terms.push(b.clone()),
                }
            }
            let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
            match op {
                0 => {
                    let mut acc = refs.first().map(|s| s.to_string()).unwrap_or_default();
                    for (i, t) in refs.iter().enumerate().skip(1) {
                        let o = if i + 1 == refs.len() { out.clone() } else { cx.g.temp(&out) };
                        cx.g.bin("Mul", &acc, t, &o);
                        acc = o;
                    }
                    if refs.len() < 2 {
                        cx.g.un("Identity", &acc, &out);
                    }
                }
                1 => cx.g.node("Sum", &refs, &[&out], Json::object()),
                2 => cx.g.node("Max", &refs, &[&out], Json::object()),
                _ => return Err(format!("eltwise op {op}")),
            }
        }
        "Slice" => {
            let slices = p.ints(0);
            let a = axis(p.int(1, 0), xr);
            if slices.len() != l.tops.len() || slices.iter().filter(|&&s| s == -233).count() > 1 && slices.iter().any(|&s| s != -233) {
                return Err("slice sizes".into());
            }
            if slices.iter().all(|&s| s == -233) {
                let refs: Vec<&str> = l.tops.iter().map(String::as_str).collect();
                cx.g.node("Split", &[&x], &refs, obj! { "axis" => a, "num_outputs" => refs.len() as i64 });
            } else {
                let mut start = 0i64;
                for (i, t) in l.tops.iter().enumerate() {
                    let s = slices[i];
                    let end = if s == -233 { i64::MAX / 2 } else { start + i64::from(s) };
                    let (sv, ev, av) = (cx.g.ints(&[start]), cx.g.ints(&[end]), cx.g.ints(&[a]));
                    cx.g.node("Slice", &[&x, &sv, &ev, &av], &[t], Json::object());
                    start = end;
                }
            }
            for t in &l.tops {
                cx.rank.insert(t.clone(), xr);
            }
            return Ok(());
        }
        "Interp" => {
            let rt = p.int(0, 0);
            let (hs, ws) = (p.float(1, 1.0), p.float(2, 1.0));
            let (oh, ow) = (p.int(3, 0) as i64, p.int(4, 0) as i64);
            let align = p.int(6, 0) != 0;
            let mode = match rt {
                1 => "nearest",
                2 => "linear",
                3 => "cubic",
                _ => return Err(format!("resize type {rt}")),
            };
            let ct = if rt == 1 { "asymmetric" } else if align { "align_corners" } else { "half_pixel" };
            let mut attrs = obj! { "mode" => mode, "coordinate_transformation_mode" => ct, "nearest_mode" => "floor" };
            if rt == 3 {
                attrs.insert("cubic_coeff_a", -0.75f32);
            }
            if oh > 0 && ow > 0 {
                // Sizes need the channel count: take it from the input's shape.
                let (shp, c1, cat) = (cx.g.temp(&out), cx.g.temp(&out), cx.g.temp(&out));
                cx.g.node("Shape", &[&x], &[&shp], Json::object());
                let (s0, s2) = (cx.g.ints(&[0]), cx.g.ints(&[2]));
                cx.g.node("Slice", &[&shp, &s0, &s2], &[&c1], Json::object());
                let tail = cx.g.ints(&[oh, ow]);
                cx.g.node("Concat", &[&c1, &tail], &[&cat], obj! { "axis" => 0 });
                cx.g.node("Resize", &[&x, "", "", &cat], &[&out], attrs);
            } else {
                let sc = cx.g.constant(&out, vec![4], vec![1.0, 1.0, hs, ws]);
                cx.g.node("Resize", &[&x, "", &sc], &[&out], attrs);
            }
        }
        "Padding" => {
            let (t, b, le, r) = (p.int(0, 0) as i64, p.int(1, 0) as i64, p.int(2, 0) as i64, p.int(3, 0) as i64);
            let mode = ["constant", "edge", "reflect"].get(p.int(4, 0) as usize).copied().unwrap_or("constant");
            if p.int(6, 0) != 0 {
                return Err("per-channel padding values".into());
            }
            let pads = cx.g.ints(&[0, 0, t, le, 0, 0, b, r]);
            let v = cx.g.scalar(p.float(5, 0.0));
            cx.g.node("Pad", &[&x, &pads, &v], &[&out], obj! { "mode" => mode });
        }
        "Quantize" => {
            let n = p.int(0, 1).max(1) as i64;
            let scales = cx.raw(n, "quantize scales", &l.name)?;
            let s = scales.first().copied().unwrap_or(1.0);
            if n == 1 {
                ncnn_quantize_to(cx, &x, s, &out);
                cx.int8_scale.insert(out.clone(), s);
            } else {
                let st = cx.g.constant(&out, chan_shape(n, xr), scales);
                let (m, r) = (cx.g.temp(&out), cx.g.temp(&out));
                cx.g.bin("Mul", &x, &st, &m);
                cx.g.un("Round", &m, &r);
                cx.g.clip(&r, &out, -127.0, 127.0);
                cx.int8_scale.insert(out.clone(), s);
            }
        }
        "Dequantize" => {
            let ns = p.int(0, 1).max(1) as i64;
            let nb = p.int(1, 0).max(0) as i64;
            let scales = cx.raw(ns, "dequantize scales", &l.name)?;
            let bias_v = if nb > 0 { cx.raw(nb, "dequantize bias", &l.name)? } else { Vec::new() };
            let st = if ns == 1 { cx.g.scalar(scales.first().copied().unwrap_or(1.0)) } else { cx.g.constant(&out, chan_shape(ns, xr), scales) };
            if nb > 0 {
                let m = cx.g.temp(&out);
                cx.g.bin("Mul", &x, &st, &m);
                let bt = if nb == 1 { cx.g.scalar(bias_v[0]) } else { cx.g.constant(&out, chan_shape(nb, xr), bias_v) };
                cx.g.bin("Add", &m, &bt, &out);
            } else {
                cx.g.bin("Mul", &x, &st, &out);
            }
        }
        other => {
            if !WEIGHTLESS.contains(&other) {
                return Err(format!("{other} is not read (its weights would shift the rest of the .bin)"));
            }
            return Err(format!("{other} is not run"));
        }
    }
    if matches!(l.kind.as_str(), "Pooling" | "Split" | "Reshape" | "Flatten" | "Slice" | "Permute" | "Squeeze" | "ExpandDims" | "Noop" | "DeepCopy" | "Dropout" | "Padding" | "ReLU") {
        if let Some(&sc) = cx.int8_scale.get(&x) {
            for t in &l.tops {
                cx.int8_scale.insert(t.clone(), sc);
            }
        }
    }
    for t in &l.tops {
        cx.rank.insert(t.clone(), rank_out);
    }
    Ok(())
}

fn ncnn_quantize_to(cx: &mut Ctx, x: &str, scale: f32, out: &str) {
    let s = cx.g.scalar(scale);
    let m = cx.g.temp(out);
    let r = cx.g.temp(out);
    cx.g.bin("Mul", x, &s, &m);
    cx.g.un("Round", &m, &r);
    cx.g.clip(&r, out, -127.0, 127.0);
}

fn ncnn_quantize_input(cx: &mut Ctx, x: &str, scale: f32, hint: &str) -> String {
    if cx.int8_scale.contains_key(x) {
        return x.to_string();
    }
    let q = cx.g.temp(hint);
    ncnn_quantize_to(cx, x, scale, &q);
    q
}

/// A per-channel vector shaped to broadcast over an input of ONNX rank `r` ([C,1,1] for images).
fn chan_shape(n: i64, r: usize) -> Vec<i64> {
    let mut s = vec![n];
    s.extend(std::iter::repeat_n(1, r.saturating_sub(2)));
    s
}
