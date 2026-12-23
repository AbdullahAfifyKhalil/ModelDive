//! Quantising a whole model to GGUF: llama.cpp's presets (Q4_K_M, …) with its per-tensor type
//! rules (`llama_tensor_get_type`), per-tensor overrides from a recipe, an optional importance
//! matrix, and a streaming writer (rows are read, quantised and written a chunk at a time).

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{bail, obj, Json, Result};

use super::gguf_file::{Value, Writer};
use super::input::{InTensor, Input};
use super::quants::{quantize_row, QType, QK_K};

/// A llama.cpp file type (`llama_ftype`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Preset {
    pub name: &'static str,
    pub ftype: u32,
    pub default: QType,
}

pub const PRESETS: &[Preset] = &[
    Preset { name: "F32", ftype: 0, default: QType::F32 },
    Preset { name: "F16", ftype: 1, default: QType::F16 },
    Preset { name: "BF16", ftype: 32, default: QType::BF16 },
    Preset { name: "Q8_0", ftype: 7, default: QType::Q8_0 },
    Preset { name: "Q6_K", ftype: 18, default: QType::Q6K },
    Preset { name: "Q5_K_M", ftype: 17, default: QType::Q5K },
    Preset { name: "Q5_K_S", ftype: 16, default: QType::Q5K },
    Preset { name: "Q4_K_M", ftype: 15, default: QType::Q4K },
    Preset { name: "Q4_K_S", ftype: 14, default: QType::Q4K },
    Preset { name: "Q3_K_L", ftype: 13, default: QType::Q3K },
    Preset { name: "Q3_K_M", ftype: 12, default: QType::Q3K },
    Preset { name: "Q3_K_S", ftype: 11, default: QType::Q3K },
    Preset { name: "Q2_K", ftype: 10, default: QType::Q2K },
    Preset { name: "IQ4_NL", ftype: 25, default: QType::IQ4NL },
    Preset { name: "IQ4_XS", ftype: 30, default: QType::IQ4XS },
    Preset { name: "Q5_1", ftype: 9, default: QType::Q5_1 },
    Preset { name: "Q5_0", ftype: 8, default: QType::Q5_0 },
    Preset { name: "Q4_1", ftype: 3, default: QType::Q4_1 },
    Preset { name: "Q4_0", ftype: 2, default: QType::Q4_0 },
    Preset { name: "TQ2_0", ftype: 37, default: QType::TQ2_0 },
    Preset { name: "TQ1_0", ftype: 36, default: QType::TQ1_0 },
    Preset { name: "IQ3_M", ftype: 27, default: QType::IQ3S },
    Preset { name: "IQ3_S", ftype: 26, default: QType::IQ3S },
    Preset { name: "IQ3_XS", ftype: 22, default: QType::IQ3S },
    Preset { name: "IQ3_XXS", ftype: 23, default: QType::IQ3XXS },
    Preset { name: "IQ2_M", ftype: 29, default: QType::IQ2S },
    Preset { name: "IQ2_S", ftype: 28, default: QType::IQ2XS },
    Preset { name: "IQ2_XS", ftype: 20, default: QType::IQ2XS },
    Preset { name: "IQ2_XXS", ftype: 19, default: QType::IQ2XXS },
    Preset { name: "IQ1_M", ftype: 31, default: QType::IQ1M },
    Preset { name: "IQ1_S", ftype: 24, default: QType::IQ1S },
];

impl Preset {
    /// llama.cpp's "low-bit" i-quant mixtures (IQ1_*, IQ2_*), which share one set of rules.
    fn low_iq(&self) -> bool {
        matches!(self.name, "IQ2_XXS" | "IQ2_XS" | "IQ1_S" | "IQ2_S" | "IQ2_M" | "IQ1_M")
    }

    /// Whether the mixture cannot be made without an importance matrix (llama-quantize refuses).
    pub fn needs_imatrix(&self) -> bool {
        self.low_iq() || self.name == "IQ3_XXS"
    }
}

/// llama.cpp's `tensor_requires_imatrix`: the grid types need one, except on the token embedding
/// and the output (and our IQ2_XXS / IQ2_XS / IQ1_S searches cannot run without it at all).
pub fn tensor_requires_imatrix(name: &str, to: QType) -> bool {
    let exempt = name == "token_embd.weight" || name == "output.weight";
    matches!(to, QType::IQ2XXS | QType::IQ2XS | QType::IQ1S) || (!exempt && matches!(to, QType::IQ3XXS | QType::IQ2S | QType::IQ1M))
}

pub fn preset(name: &str) -> Option<Preset> {
    let n = name.to_ascii_uppercase();
    PRESETS.iter().copied().find(|p| p.name == n)
}

/// What a quantisation job does.
#[derive(Clone, Debug)]
pub struct Options {
    pub preset: Preset,
    /// (glob pattern on the GGUF tensor name, type) applied after llama.cpp's rules; first match wins.
    pub overrides: Vec<(String, QType)>,
    /// Use the preset's type everywhere (llama-quantize --pure).
    pub pure: bool,
    pub output_type: Option<QType>,
    pub embedding_type: Option<QType>,
    /// Importance matrix per GGUF tensor name (one value per column).
    pub imatrix: Option<HashMap<String, Vec<f32>>>,
    pub imatrix_info: Option<(String, String, i64)>,
    /// Upper bound for the f32 values held per chunk (the job's working set).
    pub chunk_bytes: usize,
}

impl Options {
    pub fn new(preset: Preset) -> Options {
        Options { preset, overrides: Vec::new(), pure: false, output_type: None, embedding_type: None, imatrix: None, imatrix_info: None, chunk_bytes: 64 << 20 }
    }
}

/// One output tensor of the plan.
#[derive(Clone, Debug)]
pub struct Planned {
    pub index: usize,
    pub name: String,
    pub dims: Vec<u64>,
    pub from: u32,
    pub to: QType,
    pub why: &'static str,
}

impl Planned {
    pub fn bytes(&self) -> u64 {
        super::gguf_file::type_bytes(self.to.id(), self.dims.iter().product())
    }
}

pub fn glob(pattern: &str, name: &str) -> bool {
    let (p, s) = (pattern.as_bytes(), name.as_bytes());
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star_p, mut star_s) = (None, 0usize);
    let mut matched = true;
    while si < s.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            star_s = si;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_s += 1;
            si = star_s;
        } else {
            matched = false;
            break;
        }
    }
    if matched {
        while pi < p.len() && p[pi] == b'*' {
            pi += 1;
        }
        matched = pi == p.len();
    }
    matched || (!pattern.contains('*') && name.contains(pattern))
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn use_more_bits(i: usize, n: usize) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i as i64 - (n / 8) as i64) % 3 == 2
}

fn should_quantize(t: &InTensor) -> bool {
    let n = t.name.as_str();
    n.ends_with("weight") && t.dims.len() >= 2 && !n.contains("_norm.weight") && !n.contains("norm.weight") && !n.contains("position_embd") && !n.contains("rope_freqs") && !n.contains("ffn_gate_inp") && !n.contains("token_types")
}

/// Fallback when the row length is not a whole number of blocks (llama.cpp's choices).
fn fallback(t: QType, cols: usize) -> QType {
    if cols.is_multiple_of(t.block().0) {
        return t;
    }
    let f = match t {
        QType::IQ1S | QType::IQ1M | QType::IQ2XXS | QType::IQ2XS | QType::IQ2S | QType::IQ3XXS | QType::IQ3S | QType::IQ4XS => QType::IQ4NL,
        QType::Q2K | QType::Q3K | QType::TQ1_0 | QType::TQ2_0 => QType::Q4_0,
        QType::Q4K => QType::Q5_0,
        QType::Q5K => QType::Q5_1,
        QType::Q6K => QType::Q8_0,
        other => other,
    };
    if cols.is_multiple_of(f.block().0) {
        f
    } else {
        QType::F16
    }
}

/// The per-tensor types for a model: llama.cpp's rules, then the recipe's overrides.
pub fn plan(input: &Input, opts: &Options) -> Vec<Planned> {
    let preset = opts.preset;
    let name = preset.name;
    let gqa = input.heads.checked_div(input.kv_heads).unwrap_or(1);
    let has_output = input.has_output();
    // Counters for tensors without a layer number follow llama.cpp's name order.
    let mut order: Vec<usize> = (0..input.tensors.len()).collect();
    order.sort_by(|&a, &b| input.tensors[a].name.cmp(&input.tensors[b].name));
    let n_wv = input.tensors.iter().filter(|t| t.name.contains("attn_v.weight")).count();
    let n_down = input.tensors.iter().filter(|t| t.name.contains("ffn_down")).count();
    let n_up = input.tensors.iter().filter(|t| t.name.contains("ffn_up")).count();
    let n_gate = input.tensors.iter().filter(|t| t.name.contains("ffn_gate")).count();
    let (mut i_wv, mut i_down) = (0usize, 0usize);
    let mut out = Vec::new();
    for idx in order {
        let t = &input.tensors[idx];
        let cols = t.cols();
        let keep = || match t.type_id {
            0 => QType::F32,
            1 => QType::F16,
            30 => QType::BF16,
            other => QType::from_id(other).unwrap_or(QType::F32),
        };
        let (mut to, mut why) = if !should_quantize(t) {
            // From safetensors, vectors (norms, biases) are written as F32, as convert_hf_to_gguf
            // does (llama.cpp's CPU kernels add/multiply them only as F32); a GGUF keeps its own.
            (if !input.is_gguf() || t.type_id == 0 || QType::from_id(t.type_id).is_none() { QType::F32 } else { keep() }, "kept (not a matrix)")
        } else {
            (preset.default, "preset")
        };
        if should_quantize(t) && !opts.pure && !matches!(preset.default, QType::F32 | QType::F16 | QType::BF16) {
            let n = t.name.as_str();
            let has_im = opts.imatrix.is_some();
            if n == "output.weight" || (!has_output && n == "token_embd.weight") {
                if !cols.is_multiple_of(QK_K) {
                    to = QType::Q8_0;
                } else if preset.low_iq() || name == "IQ3_XXS" {
                    to = QType::Q5K;
                } else if to != QType::Q8_0 {
                    to = QType::Q6K;
                }
                why = "output: higher precision";
            } else if n == "token_embd.weight" && matches!(name, "TQ1_0" | "TQ2_0") {
                to = QType::Q4K;
                why = "token_embd: Q4_K";
            } else if n == "token_embd.weight" && (preset.low_iq() || name == "IQ3_XXS") {
                to = if matches!(name, "IQ2_XXS" | "IQ2_XS" | "IQ1_S" | "IQ1_M") { QType::Q2K } else { QType::IQ3S };
                why = "token_embd: i-quant rule";
            } else if preset.low_iq() {
                // llama.cpp's shared branch for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ2_M.
                let s_or_m = matches!(name, "IQ2_S" | "IQ2_M");
                if n.contains("attn_v.weight") {
                    to = if gqa >= 4 || input.n_expert >= 4 { QType::Q4K } else if s_or_m { QType::IQ3S } else { QType::Q2K };
                    why = "attn_v bump";
                    i_wv += 1;
                } else if n.contains("ffn_down") {
                    let li = layer_of(n).unwrap_or(i_down);
                    if li < n_down / 8 {
                        to = if s_or_m { QType::IQ3S } else { QType::Q2K };
                        why = "ffn_down bump";
                    }
                    i_down += 1;
                } else if n.contains("attn_output.weight") {
                    if matches!(name, "IQ1_S" | "IQ1_M") {
                        to = QType::IQ2XXS;
                        why = "attn_output bump";
                    } else if s_or_m {
                        to = QType::IQ3S;
                        why = "attn_output bump";
                    }
                }
            } else if n.contains("attn_v.weight") {
                // llama.cpp counts these in layer order (checked on Qwen2.5-1.5B's 28 layers).
                let li = layer_of(n).unwrap_or(i_wv);
                let more = use_more_bits(li, n_wv);
                let bumped = match name {
                    "Q2_K" => Some(if gqa >= 4 { QType::Q4K } else { QType::Q3K }),
                    "Q3_K_M" => Some(if li < 2 { QType::Q5K } else { QType::Q4K }),
                    "Q3_K_L" => Some(QType::Q5K),
                    _ if input.n_expert == 8 => Some(QType::Q8_0),
                    "IQ4_NL" | "IQ4_XS" if gqa >= 4 => Some(QType::Q5K),
                    "IQ3_XXS" => Some(if gqa >= 4 { QType::Q4K } else if !has_im { QType::IQ3S } else { QType::IQ3XXS }),
                    "IQ3_XS" | "IQ3_S" if gqa >= 4 => Some(QType::Q4K),
                    "IQ3_M" => Some(QType::Q4K),
                    "Q4_K_M" | "Q5_K_M" if more => Some(QType::Q6K),
                    "Q4_K_S" if li < 4 => Some(QType::Q5K),
                    _ => None,
                };
                if let Some(b) = bumped {
                    to = b;
                    why = "attn_v bump";
                }
                i_wv += 1;
            } else if n.contains("ffn_down") {
                let (i, nl) = (layer_of(n).unwrap_or(i_down), n_down);
                let bumped = match name {
                    "Q2_K" => Some(QType::Q3K),
                    "IQ3_XXS" if !has_im => Some(if i < nl / 8 { QType::Q4K } else { QType::Q3K }),
                    "Q3_K_M" => Some(if i < nl / 16 { QType::Q5K } else { QType::Q4K }),
                    "IQ3_M" if i < nl / 8 => Some(QType::Q4K),
                    "Q3_K_L" => Some(QType::Q5K),
                    "Q4_K_M" if use_more_bits(i, nl) => Some(QType::Q6K),
                    "IQ4_NL" | "IQ4_XS" if i < nl / 8 && !has_im => Some(QType::Q5K),
                    "Q5_K_M" if use_more_bits(i, nl) => Some(QType::Q6K),
                    "Q4_K_S" if i < nl / 8 => Some(QType::Q5K),
                    _ => None,
                };
                if let Some(b) = bumped {
                    to = b;
                    why = "ffn_down bump";
                }
                i_down += 1;
            } else if n.contains("attn_output.weight") {
                let bumped = match name {
                    "Q2_K" => Some(QType::Q3K),
                    "IQ3_XXS" => Some(QType::IQ3S),
                    "Q3_K_M" => Some(QType::Q4K),
                    "Q3_K_L" => Some(QType::Q5K),
                    "IQ3_M" => Some(QType::Q4K),
                    _ => None,
                };
                if let Some(b) = bumped {
                    to = b;
                    why = "attn_output bump";
                }
            } else if n.contains("attn_k.weight") || n.contains("attn_q.weight") {
                match name {
                    "IQ3_XS" => (to, why) = (QType::IQ3XXS, "attn_q/k: i-quant rule"),
                    "IQ3_XXS" => (to, why) = (QType::IQ2S, "attn_q/k: i-quant rule"),
                    _ => {}
                }
            } else if n.contains("attn_qkv.weight") {
                let bumped = match name {
                    "Q3_K_M" | "Q3_K_L" | "IQ3_M" => Some(QType::Q4K),
                    "Q4_K_M" => Some(QType::Q5K),
                    "Q5_K_M" => Some(QType::Q6K),
                    _ => None,
                };
                if let Some(b) = bumped {
                    to = b;
                    why = "attn_qkv bump";
                }
            } else if (n.contains("ffn_up") || n.contains("ffn_gate")) && name == "IQ3_XS" {
                let (i, nl) = (layer_of(n).unwrap_or(0), if n.contains("ffn_up") { n_up } else { n_gate });
                if i >= nl / 8 && i < 7 * nl / 8 {
                    to = QType::IQ3XXS;
                    why = "ffn_up/gate: i-quant rule";
                }
            }
        } else if should_quantize(t) {
            if t.name.contains("attn_v.weight") {
                i_wv += 1;
            } else if t.name.contains("ffn_down") {
                i_down += 1;
            }
        }
        if should_quantize(t) {
            if t.name == "output.weight" || (!has_output && t.name == "token_embd.weight") {
                if let Some(o) = opts.output_type {
                    to = o;
                    why = "output type";
                }
            }
            if t.name == "token_embd.weight" {
                if let Some(o) = opts.embedding_type {
                    to = o;
                    why = "embedding type";
                }
            }
            if let Some((_, o)) = opts.overrides.iter().find(|(p, _)| glob(p, &t.name)) {
                to = *o;
                why = "recipe";
            }
            let f = fallback(to, cols);
            if f != to {
                to = f;
                why = "fallback (row length)";
            }
        }
        out.push(Planned { index: idx, name: t.name.clone(), dims: t.dims.clone(), from: t.type_id, to, why });
    }
    out
}

/// The header for the output file.
pub fn output_kvs(input: &Input, opts: &Options) -> Result<Vec<(String, Value)>> {
    let mut kvs: Vec<(String, Value)> = match input.gguf() {
        Some(g) => g.kvs.iter().filter(|(k, _)| !k.starts_with("split.") && !k.starts_with("quantize.imatrix.") && !matches!(k.as_str(), "general.file_type" | "general.quantization_version" | "general.quantized_by")).cloned().collect(),
        None => {
            let config = input.config().unwrap();
            super::hfmeta::check_supported(config)?;
            let folder = input.folder().unwrap();
            let name = folder.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
            let mut kv = super::hfmeta::architecture_kvs(&input.arch, config, &name);
            let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
            if mt == "bert" {
                if let Some(p) = super::hfmeta::pooling_type(folder) {
                    kv.push(("bert.pooling_type".into(), Value::U32(p)));
                }
            }
            kv.extend(super::hfmeta::tokenizer_kvs(folder, config, mt)?);
            kv
        }
    };
    kvs.push(("general.quantization_version".into(), Value::U32(2)));
    kvs.push(("general.file_type".into(), Value::U32(opts.preset.ftype)));
    if let Some((file, dataset, chunks)) = &opts.imatrix_info {
        kvs.push(("quantize.imatrix.file".into(), Value::Str(file.clone())));
        kvs.push(("quantize.imatrix.dataset".into(), Value::Str(dataset.clone())));
        kvs.push(("quantize.imatrix.entries_count".into(), Value::I32(opts.imatrix.as_ref().map_or(0, |m| m.len()) as i32)));
        kvs.push(("quantize.imatrix.chunks_count".into(), Value::I32(*chunks as i32)));
    }
    kvs.push(("general.quantized_by".into(), Value::Str("ModelDive".into())));
    Ok(kvs)
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub in_bytes: u64,
    pub out_bytes: u64,
    pub tensors: usize,
    pub seconds: f64,
    /// Largest f32 chunk held at once.
    pub peak_chunk_bytes: usize,
    pub params: u64,
    /// (name, type, relative RMS error of the tensor's first rows).
    pub types: Vec<(String, String, f64)>,
}

impl Report {
    pub fn to_json(&self) -> Json {
        let mut by_type: Vec<(String, i64)> = Vec::new();
        for (_, t, _) in &self.types {
            match by_type.iter_mut().find(|(n, _)| n == t) {
                Some(e) => e.1 += 1,
                None => by_type.push((t.clone(), 1)),
            }
        }
        obj! {
            "in_bytes" => self.in_bytes as i64,
            "out_bytes" => self.out_bytes as i64,
            "tensors" => self.tensors as i64,
            "seconds" => self.seconds,
            "peak_chunk_bytes" => self.peak_chunk_bytes as i64,
            "params" => self.params as i64,
            "bits_per_weight" => self.out_bytes as f64 * 8.0 / self.params.max(1) as f64,
            "types" => Json::Object(by_type.into_iter().map(|(k, v)| (k, Json::Int(v))).collect()),
            "tensor_types" => Json::Array(self.types.iter().map(|(n, t, e)| obj! { "name" => n.as_str(), "type" => t.as_str(), "rel_rmse" => *e }).collect()),
        }
    }
}

/// Quantise `input` to `out` (GGUF). `progress(fraction, message)`; cancel through
/// `modeldive_core::stop`.
pub fn run(input: &Input, out: &Path, opts: &Options, progress: &dyn Fn(f64, &str)) -> Result<Report> {
    let started = std::time::Instant::now();
    if input.tensors.is_empty() {
        bail!("The model has no tensors");
    }
    let planned = plan(input, opts);
    for p in &planned {
        let t = &input.tensors[p.index];
        let has = opts.imatrix.as_ref().and_then(|m| m.get(&p.name)).is_some_and(|v| v.len() == t.cols() || v.len() == t.cols() * t.dims.get(2).copied().unwrap_or(1) as usize);
        if tensor_requires_imatrix(&p.name, p.to) && !has {
            bail!("This quantization requires an importance matrix ({} → {}). Compute one in the Importance tab first.", p.name, p.to.name());
        }
    }
    let kvs = output_kvs(input, opts)?;
    let decl: Vec<(String, Vec<u64>, u32)> = planned.iter().map(|p| (p.name.clone(), p.dims.clone(), p.to.id())).collect();
    let tmp = super::output::append(out, ".part");
    let mut w = Writer::create(&tmp, &kvs, &decl)?;
    let total: u64 = planned.iter().map(|p| p.dims.iter().product::<u64>()).sum();
    let mut done = 0u64;
    let mut report = Report { in_bytes: input.in_bytes(), tensors: planned.len(), params: total, ..Default::default() };
    let result = (|| -> Result<()> {
        for p in &planned {
            modeldive_core::stop::check()?;
            let t = &input.tensors[p.index];
            let (cols, rows) = (t.cols(), t.rows());
            let rows_per = (opts.chunk_bytes / (cols * 4).max(1)).max(1).min(rows.max(1));
            // One imatrix row per expert for stacked expert tensors (llama.cpp's layout).
            let n_mat = (t.dims.get(2).copied().unwrap_or(1)).max(1) as usize;
            let per_expert = rows / n_mat;
            let stacked_ok = per_expert > 0 && rows == per_expert * n_mat;
            let qw = opts.imatrix.as_ref().and_then(|m| m.get(&p.name)).filter(|v| (v.len() == cols || (stacked_ok && v.len() == cols * n_mat)) && p.to.uses_imatrix());
            let mut row = 0;
            let mut err = (0f64, 0f64);
            while row < rows {
                modeldive_core::stop::check()?;
                let n = rows_per.min(rows - row);
                if p.to.id() == t.type_id {
                    if let Some(raw) = input.raw_rows(t, row, n)? {
                        w.write_tensor_part(&raw)?;
                        row += n;
                        done += (n * cols) as u64;
                        continue;
                    }
                }
                let x = input.read_rows(t, row, n)?;
                report.peak_chunk_bytes = report.peak_chunk_bytes.max(x.len() * 4);
                let rb = p.to.row_bytes(cols);
                let mut q = vec![0u8; rb * n];
                {
                    let qp = SharedBytes(q.as_mut_ptr());
                    let x = &x;
                    let q_err: std::sync::Mutex<Option<modeldive_core::Error>> = std::sync::Mutex::new(None);
                    crate::pool::run(n, |r| {
                        let qp = &qp;
                        // Each row writes its own slice.
                        let o = unsafe { std::slice::from_raw_parts_mut(qp.0.add(r * rb), rb) };
                        let w = qw.map(|v| {
                            if v.len() == cols {
                                v.as_slice()
                            } else {
                                let e = ((row + r) / per_expert.max(1)).min(n_mat - 1);
                                &v[e * cols..(e + 1) * cols]
                            }
                        });
                        if let Err(e) = quantize_row(p.to, &x[r * cols..(r + 1) * cols], w, o) {
                            let mut slot = q_err.lock().unwrap_or_else(|p| p.into_inner());
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                        }
                    });
                    if let Some(e) = q_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
                        return Err(e);
                    }
                }
                if row == 0 && cols > 0 {
                    // Error of the first rows, a cheap fidelity hint per tensor.
                    let m = n.min(16);
                    let mut back = Vec::new();
                    super::quants::dequantize(p.to, &q[..rb * m], &mut back);
                    for (a, b) in x[..m * cols].iter().zip(&back) {
                        err.0 += ((a - b) as f64).powi(2);
                        err.1 += (*a as f64).powi(2);
                    }
                }
                w.write_tensor_part(&q)?;
                row += n;
                done += (n * cols) as u64;
                progress(done as f64 / total.max(1) as f64, &p.name);
            }
            w.end_tensor()?;
            let rel = if err.1 > 0.0 { (err.0 / err.1).sqrt() } else { 0.0 };
            progress(done as f64 / total.max(1) as f64, &format!("{} · error={rel:.5}", p.name));
            report.types.push((p.name.clone(), p.to.name().to_string(), rel));
        }
        Ok(())
    })();
    match result {
        Ok(()) => {
            report.out_bytes = w.finish()?;
            if let Err(e) = std::fs::rename(&tmp, out) {
                std::fs::remove_file(&tmp).ok();
                return Err(e.into());
            }
            report.seconds = started.elapsed().as_secs_f64();
            progress(1.0, "done");
            Ok(report)
        }
        Err(e) => {
            drop(w);
            std::fs::remove_file(&tmp).ok();
            Err(e)
        }
    }
}

struct SharedBytes(*mut u8);
unsafe impl Sync for SharedBytes {}
