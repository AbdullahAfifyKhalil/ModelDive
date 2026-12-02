//! Hugging Face quantised checkpoints: GPTQ (AutoGPTQ / GPTQModel `checkpoint_format: gptq`),
//! AWQ (AutoAWQ GEMM), bitsandbytes NF4 / FP4 / int8 (transformers' serialised form), FP8 and
//! HQQ (mobiusml/hqq as transformers saves it), int8 with scales (compressed-tensors `float-quantized` / `int-quantized`, transformers'
//! fine-grained `fp8` with `weight_scale_inv`) and compressed-tensors `pack-quantized` int4/int8.
//!
//! The stored pieces of each layer (`qweight` + `qzeros` + `scales` + `g_idx`, …) are presented as
//! the one `weight` they stand for, dequantised to f32, so every view and runner reads such a
//! folder like a plain one. The formulas follow the reference loaders' dequantisation exactly
//! (GPTQModel's torch kernel, AutoAWQ's `dequantize_gemm`, bitsandbytes' `dequantize_4bit`,
//! compressed-tensors' `dequantize`).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

use crate::source::check_range;
use crate::{Error, Json, Result, Source, TensorInfo};

/// AutoAWQ's nibble order inside a packed word: nibble k holds output column 8·j + ORDER[k].
pub const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// bitsandbytes' NF4 code book (`get_4bit_type("nf4")`).
#[allow(clippy::excessive_precision)]
pub const NF4: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// bitsandbytes' FP4 (e2m1) code book, normalised to a maximum of 1 (`get_4bit_type("fp4")`).
#[allow(clippy::excessive_precision)]
pub const FP4: [f32; 16] = [
    0.0,
    0.0052083333,
    0.6666667,
    1.0,
    0.33333334,
    0.5,
    0.16666667,
    0.25,
    -0.0,
    -0.0052083333,
    -0.6666667,
    -1.0,
    -0.33333334,
    -0.5,
    -0.16666667,
    -0.25,
];

/// bitsandbytes' signed dynamic 8-bit map (`create_dynamic_map()`, sorted), as f32 bits; the
/// code book of double-quantised absmax.
pub const DYNAMIC_MAP: [u32; 256] = [
    0xbf7e3333, 0xbf7a999a, 0xbf770000, 0xbf736666, 0xbf6fcccd, 0xbf6c3333, 0xbf68999a, 0xbf650000,
    0xbf616666, 0xbf5dcccd, 0xbf5a3333, 0xbf56999a, 0xbf530000, 0xbf4f6666, 0xbf4bcccd, 0xbf483333,
    0xbf44999a, 0xbf410000, 0xbf3d6666, 0xbf39cccd, 0xbf363334, 0xbf32999a, 0xbf2f0000, 0xbf2b6666,
    0xbf27cccd, 0xbf243334, 0xbf20999a, 0xbf1d0000, 0xbf196666, 0xbf15cccd, 0xbf123334, 0xbf0e999a,
    0xbf0b0000, 0xbf076666, 0xbf03cccc, 0xbf003333, 0xbef93332, 0xbef20000, 0xbeeacccc, 0xbee3999a,
    0xbedc6666, 0xbed53333, 0xbece0000, 0xbec6cccc, 0xbebf999a, 0xbeb86666, 0xbeb13333, 0xbeaa0000,
    0xbea2cccc, 0xbe9b999a, 0xbe946666, 0xbe8d3334, 0xbe860000, 0xbe7d9999, 0xbe6f3333, 0xbe60cccd,
    0xbe526666, 0xbe440000, 0xbe35999a, 0xbe273333, 0xbe18cccd, 0xbe0a6666, 0xbdf80000, 0xbddb3334,
    0xbdc9eb85, 0xbdc428f7, 0xbdbe6667, 0xbdb8a3d7, 0xbdb2e148, 0xbdad1eb8, 0xbda75c2a, 0xbda1999a,
    0xbd9bd70a, 0xbd96147b, 0xbd9051eb, 0xbd8a8f5d, 0xbd84cccd, 0xbd7e147b, 0xbd728f5d, 0xbd670a3d,
    0xbd5b851f, 0xbd500000, 0xbd447ae1, 0xbd38f5c3, 0xbd2d70a3, 0xbd21eb85, 0xbd166667, 0xbd0ae148,
    0xbcfeb852, 0xbce7ae15, 0xbcd0a3d7, 0xbcb9999a, 0xbca28f5d, 0xbc8b851f, 0xbc68f5c3, 0xbc3ae148,
    0xbc1f3b64, 0xbc160418, 0xbc0ccccd, 0xbc039581, 0xbbf4bc6a, 0xbbe24dd3, 0xbbcfdf3b, 0xbbbd70a4,
    0xbbab020d, 0xbb989374, 0xbb8624dd, 0xbb676c8a, 0xbb428f5c, 0xbb1db22d, 0xbaf1a9fc, 0xbaa7ef9d,
    0xba7765ff, 0xba59e83e, 0xba3c6a80, 0xba1eecc1, 0xba016f01, 0xb9c7e283, 0xb98ce705, 0xb923d70b,
    0xb8ba1f4b, 0xb88aefb3, 0xb8378034, 0xb7b24206, 0xb70205ff, 0xb65a1a94, 0xb513a3b7, 0x00000000,
    0x3513a3b7, 0x365a1a94, 0x370205ff, 0x37b24206, 0x38378034, 0x388aefb3, 0x38ba1f4b, 0x3923d70b,
    0x398ce705, 0x39c7e283, 0x3a016f01, 0x3a1eecc1, 0x3a3c6a80, 0x3a59e83e, 0x3a7765ff, 0x3aa7ef9d,
    0x3af1a9fc, 0x3b1db22d, 0x3b428f5c, 0x3b676c8a, 0x3b8624dd, 0x3b989374, 0x3bab020d, 0x3bbd70a4,
    0x3bcfdf3b, 0x3be24dd3, 0x3bf4bc6a, 0x3c039581, 0x3c0ccccd, 0x3c160418, 0x3c1f3b64, 0x3c3ae148,
    0x3c68f5c3, 0x3c8b851f, 0x3ca28f5d, 0x3cb9999a, 0x3cd0a3d7, 0x3ce7ae15, 0x3cfeb852, 0x3d0ae148,
    0x3d166667, 0x3d21eb85, 0x3d2d70a3, 0x3d38f5c3, 0x3d447ae1, 0x3d500000, 0x3d5b851f, 0x3d670a3d,
    0x3d728f5d, 0x3d7e147b, 0x3d84cccd, 0x3d8a8f5d, 0x3d9051eb, 0x3d96147b, 0x3d9bd70a, 0x3da1999a,
    0x3da75c2a, 0x3dad1eb8, 0x3db2e148, 0x3db8a3d7, 0x3dbe6667, 0x3dc428f7, 0x3dc9eb85, 0x3ddb3334,
    0x3df80000, 0x3e0a6666, 0x3e18cccd, 0x3e273333, 0x3e35999a, 0x3e440000, 0x3e526666, 0x3e60cccd,
    0x3e6f3333, 0x3e7d9999, 0x3e860000, 0x3e8d3334, 0x3e946666, 0x3e9b999a, 0x3ea2cccc, 0x3eaa0000,
    0x3eb13333, 0x3eb86666, 0x3ebf999a, 0x3ec6cccc, 0x3ece0000, 0x3ed53333, 0x3edc6666, 0x3ee3999a,
    0x3eeacccc, 0x3ef20000, 0x3ef93332, 0x3f003333, 0x3f03cccc, 0x3f076666, 0x3f0b0000, 0x3f0e999a,
    0x3f123334, 0x3f15cccd, 0x3f196666, 0x3f1d0000, 0x3f20999a, 0x3f243334, 0x3f27cccd, 0x3f2b6666,
    0x3f2f0000, 0x3f32999a, 0x3f363334, 0x3f39cccd, 0x3f3d6666, 0x3f410000, 0x3f44999a, 0x3f483333,
    0x3f4bcccd, 0x3f4f6666, 0x3f530000, 0x3f56999a, 0x3f5a3333, 0x3f5dcccd, 0x3f616666, 0x3f650000,
    0x3f68999a, 0x3f6c3333, 0x3f6fcccd, 0x3f736666, 0x3f770000, 0x3f7a999a, 0x3f7e3333, 0x3f800000,
];

#[derive(Clone, Debug, PartialEq)]
pub enum Scheme {
    /// GPTQ v1 (zeros stored minus one) or v2.
    Gptq { bits: u32, v2: bool },
    Awq { bits: u32 },
    /// bitsandbytes 4-bit: code book, block size, double-quantised absmax.
    Bnb4 { fp4: bool, block: usize, nested: Option<(usize, f32)> },
    Bnb8,
    /// A float8 / int8 weight times a scale (per tensor, per row, per group or per 2-D block).
    Scaled { scale: String },
    /// compressed-tensors pack-quantized: int32 words along each row.
    Packed { bits: u32 },
    /// HQQ: packed codes `[rows/parts, group]`, `1/s` and zero per group, axis 0 or 1, the
    /// compute dtype the reference dequantises in.
    Hqq { bits: u32, axis: u32, round: Round },
    /// exllamav2 EXL2: mixed-bit groups along the act-order permuted input.
    Exl2,
    /// QuIP# E8P12: packed lattice codes with Hadamard incoherence signs.
    Quip,
    /// AQLM: additive codebooks over groups (`codes`, `codebooks`, `scales`).
    Aqlm { nbits: u32 },
}

/// The float type an operation's result is rounded to (torch computes in the compute dtype).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    F32,
    Bf16,
    F16,
}

impl Round {
    /// From a stored dtype label ("BF16", "bfloat16", "F16", …).
    pub fn of(d: &str) -> Round {
        match d.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" | "torch.bfloat16" => Round::Bf16,
            "f16" | "float16" | "torch.float16" => Round::F16,
            _ => Round::F32,
        }
    }
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Round::F32 => x,
            Round::Bf16 => {
                let b = x.to_bits();
                if x.is_nan() {
                    return x;
                }
                f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1))) & 0xffff_0000)
            }
            Round::F16 => crate::dtype::f16_to_f32(f32_to_f16(x)),
        }
    }
}

/// f32 → IEEE half, round to nearest even.
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1 << shift) - 1);
        let mut v = m >> shift;
        if rest > half || (rest == half && v & 1 == 1) {
            v += 1;
        }
        return sign | v as u16;
    }
    let mut v = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && v & 1 == 1) {
        v += 1;
    }
    sign | v as u16
}

/// The keys hqq's `HQQLinear.state_dict` stores beside `W_q`.
pub const HQQ_KEYS: [&str; 20] = [
    "W_q", "nbits", "group_size", "shape", "scale", "zero", "axis", "packing", "unpack_view_dtype", "view_as_float", "quant_scale", "quant_zero", "compute_dtype", "offload_meta", "encoded_state_dict", "stores_quant_config", "channel_wise", "optimize", "round_zero", "zero_scale",
];

/// hqq `Quantizer.dequantize`: unpack (u8 slices, first slice in the high bits; 3 bits as ten
/// slices of an int32), keep the first `rows·cols/group` code rows (axis 1) or `group` (axis 0),
/// then `(q − zero) · scale` with each operation rounded to the compute dtype.
#[allow(clippy::too_many_arguments)]
pub fn decode_hqq(wq: &[u8], prow: usize, pcol: usize, bits: u32, scale: &[f32], zero: &[f32], rows: usize, cols: usize, axis: u32, round: Round) -> Vec<f32> {
    let n = rows * cols;
    let (urows, ucols) = if axis == 1 { (n / pcol.max(1), pcol) } else { (n / pcol.max(1), pcol) };
    let mut codes = vec![0u8; urows * ucols];
    if bits == 3 {
        for r in 0..prow {
            for c in 0..pcol {
                let o = (r * pcol + c) * 4;
                let v = u32::from_le_bytes([wq[o], wq[o + 1], wq[o + 2], wq[o + 3]]);
                for k in 0..10 {
                    let row = k * prow + r;
                    if row < urows {
                        codes[row * ucols + c] = ((v >> (27 - 3 * k)) & 7) as u8;
                    }
                }
            }
        }
    } else {
        let parts = (8 / bits) as usize;
        let mask = ((1u32 << bits) - 1) as u8;
        for k in 0..parts {
            let shift = 8 - bits as usize * (k + 1);
            for r in 0..prow {
                let row = k * prow + r;
                if row >= urows {
                    continue;
                }
                for c in 0..pcol {
                    codes[row * ucols + c] = (wq[r * pcol + c] >> shift) & mask;
                }
            }
        }
    }
    codes
        .iter()
        .enumerate()
        .map(|(i, &q)| {
            // axis 1: one scale per code row; axis 0: one per code column.
            let g = if axis == 1 { i / ucols } else { i % ucols };
            round.apply(round.apply(q as f32 - zero[g]) * scale[g])
        })
        .collect()
}

struct Layer {
    prefix: String,
    scheme: Scheme,
    rows: u64,
    cols: u64,
}

pub struct HfQuantSource {
    inner: Box<dyn Source>,
    tensors: Vec<TensorInfo>,
    layers: HashMap<String, Layer>,
    method: String,
    cache: Mutex<Option<(String, std::sync::Arc<Vec<f32>>)>>,
}

fn qconfig(config: &Json) -> Option<&Json> {
    config.get("quantization_config").or_else(|| config.get("text_config").and_then(|t| t.get("quantization_config")))
}

/// The quantisation method a folder's config names (gptq, awq, bitsandbytes, fp8, compressed-tensors…).
pub fn method_of(config: &Json) -> Option<String> {
    let q = qconfig(config)?;
    if let Some(m) = q.get("quant_method").and_then(Json::as_str) {
        return Some(m.to_ascii_lowercase());
    }
    if q.get("load_in_4bit").and_then(Json::as_bool) == Some(true) || q.get("load_in_8bit").and_then(Json::as_bool) == Some(true) {
        return Some("bitsandbytes".into());
    }
    None
}

fn int(j: Option<&Json>, k: &str) -> Option<i64> {
    j.and_then(|j| j.get(k)).and_then(Json::as_i64)
}

pub fn is_hf_quant(source: &dyn Source) -> bool {
    let names: HashSet<&str> = source.tensors().iter().map(|t| t.name.as_str()).collect();
    source.tensors().iter().any(|t| {
        let n = t.name.as_str();
        n.ends_with(".qweight")
            || n.ends_with(".q_weight")
            || n.ends_with(".Qidxs")
            || (n.ends_with(".codebooks") && names.contains(n.replace(".codebooks", ".codes").as_str()))
            || n.ends_with(".W_q")
            || n.ends_with(".weight_packed")
            || n.ends_with(".SCB")
            || n.ends_with(".weight.absmax")
            || ((n.ends_with(".weight_scale") || n.ends_with(".weight_scale_inv")) && {
                let p = n.rsplit_once('.').map(|x| x.0).unwrap_or("");
                names.contains(format!("{p}.weight").as_str())
            })
    })
}

/// Present `source` with its quantised layers dequantised, if it has any.
pub fn wrap(source: Box<dyn Source>) -> Box<dyn Source> {
    if !is_hf_quant(source.as_ref()) {
        return source;
    }
    let config = source.config();
    let method = method_of(&config).unwrap_or_default();
    let q = qconfig(&config);
    let by_name: HashMap<&str, &TensorInfo> = source.tensors().iter().map(|t| (t.name.as_str(), t)).collect();
    let mut layers: HashMap<String, Layer> = HashMap::new();
    let mut hidden: HashSet<String> = HashSet::new();
    let shape = |n: &str| by_name.get(n).map(|t| t.shape.clone());
    let v2 = q.and_then(|q| q.get("checkpoint_format")).and_then(Json::as_str) == Some("gptq_v2");
    for t in source.tensors() {
        let n = t.name.as_str();
        if let Some(p) = n.strip_suffix(".qweight") {
            let (Some(qw), Some(sc)) = (shape(n), shape(&format!("{p}.scales"))) else { continue };
            if qw.len() != 2 || sc.len() != 2 {
                continue;
            }
            let qz = shape(&format!("{p}.qzeros"));
            let awq_like = method == "awq" || (method != "gptq" && sc[1] != qw[1]);
            let (rows, cols, scheme) = if awq_like {
                let out = sc[1];
                let bits = (qw[1] * 32 / out.max(1)) as u32;
                (out, qw[0], Scheme::Awq { bits })
            } else {
                let out = qw[1];
                let bits = int(q, "bits").map(|b| b as u32).unwrap_or_else(|| qz.as_ref().map(|z| (z[1] * 32 / out.max(1)) as u32).unwrap_or(4));
                (out, qw[0] * 32 / bits as u64, Scheme::Gptq { bits, v2 })
            };
            for s in ["qweight", "qzeros", "scales", "g_idx"] {
                hidden.insert(format!("{p}.{s}"));
            }
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme, rows, cols });
        } else if let Some(p) = n.strip_suffix(".q_weight") {
            let (Some(qw), Some(ip)) = (shape(n), shape(&format!("{p}.q_invperm"))) else { continue };
            if qw.len() != 2 || shape(&format!("{p}.q_scale_max")).is_none() {
                continue;
            }
            for s in EXL2_KEYS {
                hidden.insert(format!("{p}.{s}"));
            }
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme: Scheme::Exl2, rows: qw[1], cols: ip[0] });
        } else if let Some(p) = n.strip_suffix(".codebooks") {
            let (Some(cb), Some(codes)) = (shape(n), shape(&format!("{p}.codes"))) else { continue };
            if cb.len() != 4 || codes.len() != 3 {
                continue;
            }
            let nbits = (cb[1] as f64).log2().round() as u32;
            for s in AQLM_KEYS {
                hidden.insert(format!("{p}.{s}"));
            }
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme: Scheme::Aqlm { nbits }, rows: codes[0] * cb[2], cols: codes[1] * cb[3] });
        } else if let Some(p) = n.strip_suffix(".Qidxs") {
            let (Some(su), Some(sv)) = (shape(&format!("{p}.SU")), shape(&format!("{p}.SV"))) else { continue };
            // Only the E8P12 codebook (id 7) and the unfused, unpacked-out layout.
            if let Some(cb) = by_name.get(format!("{p}.codebook_id").as_str()) {
                if source.read_range(&cb.name, 0, 1).ok().and_then(|v| v.first().copied()) != Some(7.0) {
                    continue;
                }
            }
            for s in QUIP_KEYS {
                hidden.insert(format!("{p}.{s}"));
            }
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme: Scheme::Quip, rows: sv[0], cols: su[0] });
        } else if let Some(p) = n.strip_suffix(".W_q") {
            let int = |k: &str| -> Option<i64> {
                let t = by_name.get(format!("{p}.{k}").as_str())?;
                let b = source.read_bytes(&t.name, 0, t.shape.iter().product::<u64>().max(1)).ok()?;
                Some(match t.dtype.as_str() {
                    "int64" => i64::from_le_bytes(b.get(..8)?.try_into().ok()?),
                    "int32" => i32::from_le_bytes(b.get(..4)?.try_into().ok()?) as i64,
                    _ => *b.first()? as i64,
                })
            };
            let Some(st) = by_name.get(format!("{p}.shape").as_str()) else { continue };
            let Ok(sb) = source.read_bytes(&st.name, 0, 2) else { continue };
            if sb.len() < 16 {
                continue;
            }
            let rows = i64::from_le_bytes(sb[..8].try_into().unwrap()) as u64;
            let cols = i64::from_le_bytes(sb[8..16].try_into().unwrap()) as u64;
            let bits = int("nbits").unwrap_or(4) as u32;
            let axis = int("axis").unwrap_or(1) as u32;
            // Quantised scale/zero (quant_scale / quant_zero) and offloaded meta are not read.
            if int("quant_scale").unwrap_or(0) != 0 || int("quant_zero").unwrap_or(0) != 0 || int("offload_meta").unwrap_or(0) != 0 || int("view_as_float").unwrap_or(0) != 0 {
                continue;
            }
            let Some(sc) = by_name.get(format!("{p}.scale").as_str()) else { continue };
            let round = Round::of(&sc.dtype);
            for s in HQQ_KEYS {
                hidden.insert(format!("{p}.{s}"));
            }
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme: Scheme::Hqq { bits, axis, round }, rows, cols });
        } else if let Some(p) = n.strip_suffix(".weight_packed") {
            let Some(ws) = by_name.get(format!("{p}.weight_shape").as_str()) else { continue };
            let dims = source.read_range(&ws.name, 0, 2).unwrap_or_default();
            if dims.len() != 2 {
                continue;
            }
            let (rows, cols) = (dims[0] as u64, dims[1] as u64);
            let packed = shape(n).unwrap_or_default();
            let bits = (packed.get(1).copied().unwrap_or(0) * 32 / cols.max(1)) as u32;
            for s in ["weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx"] {
                hidden.insert(format!("{p}.{s}"));
            }
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme: Scheme::Packed { bits }, rows, cols });
        } else if let Some(p) = n.strip_suffix(".SCB") {
            let Some(w) = by_name.get(format!("{p}.weight").as_str()) else { continue };
            if w.shape.len() != 2 {
                continue;
            }
            hidden.insert(n.into());
            hidden.insert(format!("{p}.weight_format"));
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme: Scheme::Bnb8, rows: w.shape[0], cols: w.shape[1] });
        } else if let Some(w) = n.strip_suffix(".absmax") {
            // `<p>.weight.absmax`: the quant state's JSON tells the shape.
            let Some(state) = source.tensors().iter().find(|s| s.name.starts_with(&format!("{w}.quant_state.bitsandbytes__"))) else { continue };
            let Ok(bytes) = source.read_bytes(&state.name, 0, state.nbytes) else { continue };
            let Some(js) = std::str::from_utf8(&bytes).ok().and_then(|s| Json::parse(s).ok()) else { continue };
            let dims: Vec<u64> = js.get("shape").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|d| d as u64).collect()).unwrap_or_default();
            if dims.is_empty() {
                continue;
            }
            let cols = *dims.last().unwrap();
            let rows = dims.iter().product::<u64>() / cols.max(1);
            let fp4 = state.name.ends_with("fp4");
            let block = js.get("blocksize").and_then(Json::as_i64).unwrap_or(64) as usize;
            let nested = js.get("nested_blocksize").and_then(Json::as_i64).map(|b| (b as usize, js.get("nested_offset").and_then(Json::as_f64).unwrap_or(0.0) as f32));
            for s in ["absmax", "quant_map", "nested_absmax", "nested_quant_map"] {
                hidden.insert(format!("{w}.{s}"));
            }
            hidden.insert(state.name.clone());
            let p = w.strip_suffix(".weight").unwrap_or(w);
            layers.insert(w.into(), Layer { prefix: p.into(), scheme: Scheme::Bnb4 { fp4, block, nested }, rows, cols });
        } else if let Some(p) = n.strip_suffix(".weight_scale_inv").or_else(|| n.strip_suffix(".weight_scale")) {
            let Some(w) = by_name.get(format!("{p}.weight").as_str()) else { continue };
            if w.shape.len() != 2 || !matches!(w.dtype.as_str(), "float8_e4m3" | "float8_e5m2" | "int8") {
                continue;
            }
            hidden.insert(n.into());
            for s in ["input_scale", "weight_zero_point", "input_zero_point"] {
                hidden.insert(format!("{p}.{s}"));
            }
            layers.insert(format!("{p}.weight"), Layer { prefix: p.into(), scheme: Scheme::Scaled { scale: n.into() }, rows: w.shape[0], cols: w.shape[1] });
        }
    }
    if layers.is_empty() {
        return source;
    }
    let mut tensors = Vec::new();
    let mut placed = HashSet::new();
    for t in source.tensors() {
        if let Some(l) = layers.get(&t.name).filter(|_| !placed.contains(&t.name)) {
            placed.insert(t.name.clone());
            tensors.push(decoded_info(&t.name, l, source.as_ref()));
            continue;
        }
        if hidden.contains(&t.name) {
            // The first stored piece of a layer stands in for its (absent) `weight`.
            if let Some((wn, l)) = layers.iter().find(|(wn, l)| !placed.contains(*wn) && t.name.starts_with(&format!("{}.", l.prefix)) && !by_name.contains_key(wn.as_str())) {
                placed.insert(wn.clone());
                tensors.push(decoded_info(wn, l, source.as_ref()));
            }
            continue;
        }
        tensors.push(t.clone());
    }
    Box::new(HfQuantSource { inner: source, tensors, layers, method, cache: Mutex::new(None) })
}

fn stored_bytes(l: &Layer, s: &dyn Source) -> u64 {
    s.tensors().iter().filter(|t| t.name.starts_with(&format!("{}.", l.prefix)) && t.name != format!("{}.bias", l.prefix)).map(|t| t.nbytes).sum()
}

fn decoded_info(name: &str, l: &Layer, s: &dyn Source) -> TensorInfo {
    let bytes = stored_bytes(l, s);
    let bpw = bytes as f64 * 8.0 / (l.rows * l.cols).max(1) as f64;
    let (label, what) = match &l.scheme {
        Scheme::Gptq { bits, .. } => (format!("GPTQ_INT{bits}"), format!("GPTQ {bits}-bit")),
        Scheme::Awq { bits } => (format!("AWQ_INT{bits}"), format!("AWQ {bits}-bit (GEMM)")),
        Scheme::Bnb4 { fp4, .. } => (if *fp4 { "BNB_FP4" } else { "BNB_NF4" }.into(), format!("bitsandbytes {}", if *fp4 { "FP4" } else { "NF4" })),
        Scheme::Bnb8 => ("BNB_INT8".into(), "bitsandbytes LLM.int8()".into()),
        Scheme::Scaled { scale } => {
            let d = s.info(&format!("{}.weight", l.prefix)).map(|t| t.dtype.clone()).unwrap_or_default();
            let kind = if d == "int8" { "INT8" } else if d == "float8_e5m2" { "FP8_E5M2" } else { "FP8_E4M3" };
            (kind.into(), format!("{kind} with {}", scale.rsplit('.').next().unwrap_or("weight_scale")))
        }
        Scheme::Packed { bits } => (format!("CT_INT{bits}"), format!("compressed-tensors pack-quantized {bits}-bit")),
        Scheme::Hqq { bits, .. } => (format!("HQQ_INT{bits}"), format!("HQQ {bits}-bit")),
        Scheme::Exl2 => ("EXL2".into(), "EXL2 (exllamav2, mixed bits)".into()),
        Scheme::Quip => ("QUIP_E8P".into(), "QuIP# E8P12 2-bit".into()),
        Scheme::Aqlm { nbits } => (format!("AQLM_{nbits}"), format!("AQLM additive codebooks ({nbits}-bit codes)")),
    };
    let mut t = TensorInfo::new(name, vec![l.rows, l.cols], label, bytes);
    t.note = Some(format!("Quantised: {what} ({bpw:.2} bits per weight with its scales). Values shown are dequantised."));
    t
}

/// AQLM's `QuantizedLinear` buffers (besides `bias`).
pub const AQLM_KEYS: [&str; 3] = ["codes", "codebooks", "scales"];

/// AQLM (`aqlm.utils._dequantize_weight`): codes `[out groups, in groups, codebooks]` (signed
/// storage, taken mod 2^nbits), codebooks `[codebooks, size, out group, in group]`, scales per
/// out group. The sum of the codebook vectors times the scale, in the codebooks' dtype.
pub fn decode_aqlm(codes: &[i64], cshape: &[u64], book: &[f32], bshape: &[u64], scales: &[f32], nbits: u32, round: Round) -> Vec<f32> {
    let (og, ig, nc) = (cshape[0] as usize, cshape[1] as usize, cshape[2] as usize);
    let (size, ogs, igs) = (bshape[1] as usize, bshape[2] as usize, bshape[3] as usize);
    let (rows, cols) = (og * ogs, ig * igs);
    let m = 1i64 << nbits;
    let mut w = vec![0f32; rows * cols];
    for o in 0..og {
        for i in 0..ig {
            for a in 0..ogs {
                for b in 0..igs {
                    let mut s = 0f32;
                    for c in 0..nc {
                        let code = codes[(o * ig + i) * nc + c].rem_euclid(m) as usize;
                        s += book[((c * size + code) * ogs + a) * igs + b];
                    }
                    let k = scales.get(o * scales.len() / og.max(1)).copied().unwrap_or(1.0);
                    w[(o * ogs + a) * cols + i * igs + b] = round.apply(round.apply(s) * k);
                }
            }
        }
    }
    w
}

/// QuIP#'s `QuantizedLinear` buffers (besides `bias`).
pub const QUIP_KEYS: [&str; 7] = ["Qidxs", "SU", "SV", "Wscale", "codebook_id", "A", "B"];

/// The keys exllamav2 stores per quantised linear (besides `bias`).
pub const EXL2_KEYS: [&str; 6] = ["q_weight", "q_invperm", "q_perm", "q_scale", "q_scale_max", "q_groups"];

/// EXL2 (exllamav2's `reconstruct`): `q_weight` `[packed rows, out]` words, `q_scale` `[groups, out/8]`
/// words of 4-bit codes minus one, `q_scale_max` per group (f16 values), `q_groups` (bits, first
/// packed row) pairs, `q_invperm` `[in]`. Half arithmetic as the CUDA kernel: scale =
/// f16((qs+1)²)·f16(q_scale_max/256), weight = f16((q − 2^(b−1))·scale). Returns `[out, in]`.
pub fn decode_exl2(qw: &[u32], qs: &[u32], qmax: &[f32], qgroups: &[i32], invperm: &[i32], out: usize, inp: usize) -> Vec<f32> {
    let h = Round::F16;
    let g = qmax.len();
    let qrows_total = qw.len() / out.max(1);
    let mut perm_rows = vec![0f32; inp * out];
    let mut row = 0usize;
    for gi in 0..g {
        let bits = qgroups[2 * gi] as usize;
        let start = qgroups[2 * gi + 1] as usize;
        let end = if gi + 1 < g { qgroups[2 * gi + 3] as usize } else { qrows_total };
        let n = ((end - start) * 32 / bits.max(1)).min(inp - row);
        let ms = h.apply(h.apply(qmax[gi]) * h.apply(1.0 / 256.0));
        let zero = (1u32 << (bits - 1)) as f32;
        let mask = (1u64 << bits) - 1;
        for c in 0..out {
            let code = (qs[gi * (out / 8) + c / 8] >> ((c % 8) * 4)) & 15;
            let s = h.apply(h.apply(((code + 1) * (code + 1)) as f32) * ms);
            for i in 0..n {
                let bit = i * bits;
                let (wi, sh) = (start + bit / 32, bit % 32);
                let lo = qw[wi * out + c] as u64;
                let hi = if sh + bits > 32 { qw[(wi + 1) * out + c] as u64 } else { 0 };
                let q = (((lo | (hi << 32)) >> sh) & mask) as f32;
                perm_rows[(row + i) * out + c] = h.apply((q - zero) * s);
            }
        }
        row += n;
    }
    let mut w = vec![0f32; out * inp];
    for (i, &k) in invperm.iter().enumerate() {
        let k = k as usize;
        for o in 0..out {
            w[o * inp + i] = perm_rows[k * out + o];
        }
    }
    w
}

/// Unpack `bits`-wide fields from little-endian i32 words, lowest bits first.
fn fields(words: &[u8], bits: u32) -> Vec<u32> {
    let per = 32 / bits as usize;
    let mask = (1u64 << bits) - 1;
    let mut out = Vec::with_capacity(words.len() / 4 * per);
    for w in words.chunks_exact(4) {
        let v = u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as u64;
        for k in 0..per {
            out.push(((v >> (k as u32 * bits)) & mask) as u32);
        }
    }
    out
}

/// GPTQ: qweight `[in·bits/32, out]` packs along the input, qzeros `[groups, out·bits/32]`,
/// scales `[groups, out]`; `w[o][i] = scale[g][o] · (q[i][o] − zero[g][o])`, g = g_idx[i]. v1
/// stores `zero − 1` (GPTQModel decodes, adds one and wraps per field).
#[allow(clippy::too_many_arguments)]
pub fn decode_gptq(qweight: &[u8], qzeros: &[u8], scales: &[f32], g_idx: Option<&[i32]>, rows: usize, cols: usize, bits: u32, v2: bool) -> Vec<f32> {
    let maxq = (1u32 << bits) - 1;
    let word = |b: &[u8], k: usize| -> u64 { b.get(4 * k..4 * k + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as u64).unwrap_or(0) };
    // Field `i` of a little-endian bit stream whose words are `stride` apart starting at `base`
    // (3-bit fields straddle words, as AutoGPTQ packs them).
    let field = |b: &[u8], base: usize, stride: usize, i: usize| -> u32 {
        let bit = i * bits as usize;
        let lo = word(b, base + (bit / 32) * stride);
        let v = if bit % 32 + bits as usize > 32 { lo | (word(b, base + (bit / 32 + 1) * stride) << 32) } else { lo };
        ((v >> (bit % 32)) & maxq as u64) as u32
    };
    let groups = scales.len() / rows.max(1);
    let zwords = rows * bits as usize / 32;
    let mut out = vec![0f32; rows * cols];
    for i in 0..cols {
        let g = g_idx.map(|g| g[i] as usize).unwrap_or(i * groups / cols.max(1)).min(groups.saturating_sub(1));
        for o in 0..rows {
            // qweight [in·bits/32, out]: column o's stream runs down the rows.
            let qv = field(qweight, o, rows, i);
            let zs = field(qzeros, g * zwords, 1, o);
            let zero = if v2 { zs } else { (zs + 1) & maxq };
            out[o * cols + i] = scales[g * rows + o] * (qv as f32 - zero as f32);
        }
    }
    out
}

/// AWQ GEMM: qweight `[in, out/8]`, qzeros `[in/group, out/8]`, scales `[in/group, out]`, nibbles
/// in AutoAWQ's order; `w[o][i] = (q − z) · s`.
pub fn decode_awq(qweight: &[u8], qzeros: &[u8], scales: &[f32], rows: usize, cols: usize, bits: u32) -> Vec<f32> {
    let per = (32 / bits) as usize;
    let unorder = |f: &[u32]| -> Vec<u32> {
        let mut v = vec![0u32; f.len()];
        for (w, chunk) in f.chunks(per).enumerate() {
            for (k, &x) in chunk.iter().enumerate() {
                let at = if per == 8 { AWQ_ORDER[k] } else { k };
                v[w * per + at] = x;
            }
        }
        v
    };
    let q = unorder(&fields(qweight, bits)); // [in][out]
    let z = unorder(&fields(qzeros, bits)); // [groups][out]
    let groups = scales.len() / rows.max(1);
    let group = cols / groups.max(1);
    let mut out = vec![0f32; rows * cols];
    for i in 0..cols {
        let g = i / group.max(1);
        for o in 0..rows {
            out[o * cols + i] = (q[i * rows + o] as f32 - z[g * rows + o] as f32) * scales[g * rows + o];
        }
    }
    out
}

/// bitsandbytes 4-bit: two codes per byte, high nibble first; `w = code[nibble] · absmax[block]`.
pub fn decode_bnb4(packed: &[u8], absmax: &[f32], code: &[f32], block: usize, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = packed[i / 2];
        let nib = if i % 2 == 0 { b >> 4 } else { b & 15 };
        out.push(code[nib as usize] * absmax[i / block]);
    }
    out
}

impl HfQuantSource {
    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.inner.info(name)?;
        self.inner.read_range(name, 0, t.shape.iter().product::<u64>().max(1))
    }

    fn ints(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.inner.info(name)?;
        self.inner.read_bytes(name, 0, t.shape.iter().product::<u64>().max(1))
    }

    fn decode(&self, l: &Layer) -> Result<Vec<f32>> {
        let p = &l.prefix;
        let (rows, cols) = (l.rows as usize, l.cols as usize);
        Ok(match &l.scheme {
            Scheme::Gptq { bits, v2 } => {
                let g_idx = match self.inner.info(&format!("{p}.g_idx")) {
                    Ok(_) => Some(self.floats(&format!("{p}.g_idx"))?.into_iter().map(|v| v as i32).collect::<Vec<i32>>()),
                    Err(_) => None,
                };
                let qz = match self.inner.info(&format!("{p}.qzeros")) {
                    Ok(_) => self.ints(&format!("{p}.qzeros"))?,
                    Err(_) => Vec::new(),
                };
                let sc = self.floats(&format!("{p}.scales"))?;
                let qz = if qz.is_empty() {
                    // Symmetric without stored zeros: the middle code.
                    let mid = 1u32 << (bits - 1);
                    let stored = if *v2 { mid } else { mid - 1 };
                    let n = sc.len() * *bits as usize;
                    let mut w = vec![0u32; n.div_ceil(32)];
                    for i in 0..sc.len() {
                        let bit = i * *bits as usize;
                        let wide = (stored as u64) << (bit % 32);
                        w[bit / 32] |= wide as u32;
                        if bit % 32 + *bits as usize > 32 {
                            w[bit / 32 + 1] |= (wide >> 32) as u32;
                        }
                    }
                    w.iter().flat_map(|x| x.to_le_bytes()).collect()
                } else {
                    qz
                };
                decode_gptq(&self.ints(&format!("{p}.qweight"))?, &qz, &sc, g_idx.as_deref(), rows, cols, *bits, *v2)
            }
            Scheme::Awq { bits } => decode_awq(&self.ints(&format!("{p}.qweight"))?, &self.ints(&format!("{p}.qzeros"))?, &self.floats(&format!("{p}.scales"))?, rows, cols, *bits),
            Scheme::Bnb4 { fp4, block, nested } => {
                let w = format!("{p}.weight");
                let code = match self.inner.info(&format!("{w}.quant_map")) {
                    Ok(_) => self.floats(&format!("{w}.quant_map"))?,
                    Err(_) => if *fp4 { FP4.to_vec() } else { NF4.to_vec() },
                };
                let mut absmax = self.floats(&format!("{w}.absmax"))?;
                if let Some((nb, offset)) = nested {
                    let raw = self.ints(&format!("{w}.absmax"))?;
                    let nq = self.floats(&format!("{w}.nested_quant_map"))?;
                    let na = self.floats(&format!("{w}.nested_absmax"))?;
                    absmax = raw.iter().enumerate().map(|(i, &c)| nq[c as usize] * na[i / nb] + offset).collect();
                }
                decode_bnb4(&self.ints(&w)?, &absmax, &code, *block, rows * cols)
            }
            Scheme::Bnb8 => {
                let scb = self.floats(&format!("{p}.SCB"))?;
                let w = self.floats(&format!("{p}.weight"))?;
                w.iter().enumerate().map(|(i, &q)| q * scb[i / cols] / 127.0).collect()
            }
            Scheme::Scaled { scale } => {
                let w = self.floats(&format!("{p}.weight"))?;
                let st = self.inner.info(scale)?.shape.clone();
                let s = self.floats(scale)?;
                apply_scale(&w, &s, &st, rows, cols)
            }
            Scheme::Packed { bits } => {
                let q = fields(&self.ints(&format!("{p}.weight_packed"))?, *bits);
                let s = self.floats(&format!("{p}.weight_scale"))?;
                let groups = s.len() / rows.max(1);
                let group = cols / groups.max(1);
                let zp: Option<Vec<u32>> = match self.inner.info(&format!("{p}.weight_zero_point")) {
                    Ok(zi) if zi.dtype == "int32" && zi.shape.first() != Some(&(rows as u64)) => Some(fields(&self.ints(&zi.name)?, *bits)),
                    Ok(zi) => Some(self.floats(&zi.name)?.into_iter().map(|v| (v as i64 + (1i64 << (bits - 1))) as u32).collect()),
                    Err(_) => None,
                };
                let per_row = q.len() / rows.max(1);
                let mid = 1i64 << (bits - 1);
                let mut out = vec![0f32; rows * cols];
                for o in 0..rows {
                    for i in 0..cols {
                        let g = o * groups + i / group.max(1);
                        // Stored unsigned with an offset of 2^(bits-1); the zero point is signed.
                        let v = q[o * per_row + i] as i64 - mid;
                        let z = match &zp {
                            // Packed along the output dimension: [ceil(rows·bits/32), groups].
                            Some(z) => {
                                let per = (32 / bits) as usize;
                                z.get((o / per) * groups * per + (i / group.max(1)) * per + o % per).map(|&x| x as i64 - mid).unwrap_or(0)
                            }
                            None => 0,
                        };
                        out[o * cols + i] = (v - z) as f32 * s[g];
                    }
                }
                out
            }
            Scheme::Aqlm { nbits } => {
                let ci = self.inner.info(&format!("{p}.codes"))?;
                let bi = self.inner.info(&format!("{p}.codebooks"))?;
                let codes: Vec<i64> = self.floats(&ci.name)?.into_iter().map(|v| v as i64).collect();
                let book = self.floats(&bi.name)?;
                let sc = self.floats(&format!("{p}.scales")).unwrap_or_default();
                let round = Round::of(&bi.dtype);
                decode_aqlm(&codes, &ci.shape, &book, &bi.shape, &sc, *nbits, round)
            }
            Scheme::Quip => {
                let raw = self.ints(&format!("{p}.Qidxs"))?;
                let words: Vec<u64> = raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                let idx = crate::quip::unpack_idxs(&words, rows, cols / 8);
                let mut sv = self.floats(&format!("{p}.SV"))?;
                // Legacy checkpoints keep Wscale apart (QuantizedLinear fuses it at load).
                if let Ok(ws) = self.floats(&format!("{p}.Wscale")) {
                    let k = ws.first().copied().unwrap_or(1.0);
                    sv.iter_mut().for_each(|v| *v = Round::F16.apply(*v * k));
                }
                crate::quip::dequantize(&idx, &self.floats(&format!("{p}.SU"))?, &sv, rows, cols)
            }
            Scheme::Exl2 => {
                let words = |b: Vec<u8>| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
                let qw = words(self.ints(&format!("{p}.q_weight"))?);
                let qs = words(self.ints(&format!("{p}.q_scale"))?);
                let ip: Vec<i32> = self.floats(&format!("{p}.q_invperm"))?.into_iter().map(|v| v as i32).collect();
                let qm = self.floats(&format!("{p}.q_scale_max"))?;
                let qg: Vec<i32> = self.floats(&format!("{p}.q_groups"))?.into_iter().map(|v| v as i32).collect();
                decode_exl2(&qw, &qs, &qm, &qg, &ip, rows, cols)
            }
            Scheme::Hqq { bits, axis, round } => {
                let wi = self.inner.info(&format!("{p}.W_q"))?;
                let (prow, pcol) = (wi.shape[0] as usize, wi.shape.get(1).copied().unwrap_or(1) as usize);
                let wq = self.ints(&wi.name)?;
                decode_hqq(&wq, prow, pcol, *bits, &self.floats(&format!("{p}.scale"))?, &self.floats(&format!("{p}.zero"))?, rows, cols, *axis, *round)
            }
        })
    }
}

/// `w · scale`, the scale per tensor `[1]`/`[]`, per row `[rows, 1]`, per group `[rows, groups]`
/// or per 2-D block `[ceil(rows/bh), ceil(cols/bw)]` (block sizes inferred from the shape).
pub fn apply_scale(w: &[f32], s: &[f32], shape: &[u64], rows: usize, cols: usize) -> Vec<f32> {
    let numel: usize = shape.iter().product::<u64>().max(1) as usize;
    if numel <= 1 {
        let k = s.first().copied().unwrap_or(1.0);
        return w.iter().map(|v| v * k).collect();
    }
    let (a, b) = if shape.len() >= 2 { (shape[0] as usize, shape[1] as usize) } else { (shape[0] as usize, 1) };
    if a == rows && b == 1 {
        return w.iter().enumerate().map(|(i, v)| v * s[i / cols]).collect();
    }
    if a == rows {
        let group = cols.div_ceil(b);
        return w.iter().enumerate().map(|(i, v)| v * s[(i / cols) * b + (i % cols) / group]).collect();
    }
    let (bh, bw) = (rows.div_ceil(a), cols.div_ceil(b));
    w.iter().enumerate().map(|(i, v)| v * s[((i / cols) / bh) * b + (i % cols) / bw]).collect()
}

impl Source for HfQuantSource {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn metadata(&self) -> Json {
        let mut m = self.inner.metadata();
        if let Json::Object(_) = m {
            m.insert("quant_method", self.method.as_str());
        }
        m
    }
    fn config(&self) -> Json {
        self.inner.config()
    }
    fn extras(&self) -> Json {
        self.inner.extras()
    }
    fn graph(&self) -> Option<Json> {
        self.inner.graph()
    }
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.inner.embedded_tokens()
    }
    fn folder(&self) -> std::path::PathBuf {
        self.inner.folder()
    }
    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        if self.layers.contains_key(name) {
            return None;
        }
        self.inner.mapped(name)
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        if self.layers.contains_key(name) {
            return Err(Error::new(format!("{name} is quantised; read it as values")));
        }
        self.inner.read_bytes(name, start, count)
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let Some(l) = self.layers.get(name) else { return self.inner.read_range(name, start, count) };
        let info = self.tensors.iter().find(|t| t.name == name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        check_range(info, start, count)?;
        let cached = self.cache.lock().unwrap().as_ref().filter(|c| c.0 == name).map(|c| c.1.clone());
        let all = match cached {
            Some(v) => v,
            None => {
                let v = std::sync::Arc::new(self.decode(l)?);
                *self.cache.lock().unwrap() = Some((name.to_string(), v.clone()));
                v
            }
        };
        Ok(all[start as usize..(start + count) as usize].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_layouts() {
        let w = vec![1.0f32; 4 * 4];
        let per_row = apply_scale(&w, &[1.0, 2.0, 3.0, 4.0], &[4, 1], 4, 4);
        assert_eq!(per_row[5], 2.0);
        let block = apply_scale(&w, &[1.0, 2.0, 3.0, 4.0], &[2, 2], 4, 4);
        assert_eq!((block[0], block[3], block[8], block[15]), (1.0, 2.0, 3.0, 4.0));
        let t = apply_scale(&w, &[0.5], &[1], 4, 4);
        assert_eq!(t[7], 0.5);
    }

    #[test]
    fn awq_order_round_trip() {
        // One word holding outputs 0..8 with values 0..8 in AutoAWQ's order.
        let mut word = 0u32;
        for (k, &o) in AWQ_ORDER.iter().enumerate() {
            word |= (o as u32) << (4 * k);
        }
        let zeros = 0u32.to_le_bytes();
        let w = decode_awq(&word.to_le_bytes(), &zeros, &[1.0; 8], 8, 1, 4);
        assert_eq!(w, (0..8).map(|v| v as f32).collect::<Vec<_>>());
    }
}
