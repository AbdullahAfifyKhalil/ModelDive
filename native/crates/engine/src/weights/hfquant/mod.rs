//! Quantising to the Hugging Face quantised layouts that transformers, vLLM, GPTQModel, AutoAWQ,
//! bitsandbytes and compressed-tensors read: GPTQ (with act-order, groups, sym/asym; GPTQModel /
//! AutoGPTQ v1 safetensors layout), AWQ (activation-aware scale search + clipping, AutoAWQ GEMM
//! layout), FP8 E4M3 / E5M2 (per tensor, per channel or 128×128 blocks; compressed-tensors or
//! transformers' fine-grained `fp8` layout), bitsandbytes NF4 / FP4 / LLM.int8() (transformers'
//! serialised form) and plain round-to-nearest int4/int8 in the GPTQ layout for families that have
//! no text calibration. The folders open in ModelDive too (`core::readers::hfquant`).
//!
//! Calibration statistics (GPTQ's Hessian `XᵀX`, AWQ's activation means and samples) come from one
//! forward pass of the full-precision model over the calibration text, through `linear::Tap`.
//! Unlike GPTQModel / AutoAWQ, later layers see full-precision inputs (not those of the already
//! quantised earlier layers), and AWQ's scale search scores the concatenated outputs of the
//! layers that share an input rather than the whole attention / MLP block.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use modeldive_core::{bail, obj, Error, Json, Result, Source};

use super::f16::{f16_bits, f16_value};
use super::quants::bf16_bits;
use super::st_write::{Decl, Dtype, ShardedStWriter, MAX_SHARD_BYTES};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Gptq,
    Awq,
    /// Round to nearest, stored in the GPTQ layout (no calibration).
    Rtn,
    Fp8,
    Nf4,
    Fp4,
    Int8,
    /// Half-Quadratic Quantisation (mobiusml/hqq, transformers' `HqqConfig` layout).
    Hqq,
    /// SmoothQuant W8A8: activation outliers migrated into the weights, int8 per channel
    /// (compressed-tensors `int-quantized`, dynamic int8 per-token activations declared).
    SmoothQuant,
    /// Symmetric int4/int8 weights in compressed-tensors `pack-quantized` (vLLM's W4A16 / W8A16).
    PackQuantized,
    /// exllamav2's EXL2: mixed-bit GPTQ per module, chosen by a measurement pass for a target
    /// bits per weight (`weights::exl2`).
    Exl2,
    /// QuIP# with the E8P12 2-bit lattice codebook (incoherence processing + LDLQ; `weights::quip`).
    Quip,
}

pub const METHODS: &[&str] = &["gptq", "awq", "rtn", "fp8", "nf4", "fp4", "int8", "hqq", "smoothquant", "w4a16", "exl2", "quip#"];

impl Method {
    pub fn from_name(s: &str) -> Option<Method> {
        Some(match s.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "gptq" => Method::Gptq,
            "awq" => Method::Awq,
            "rtn" => Method::Rtn,
            "fp8" | "fp8e4m3" | "fp8e5m2" => Method::Fp8,
            "nf4" | "bnbnf4" => Method::Nf4,
            "fp4" | "bnbfp4" => Method::Fp4,
            "int8" | "bnbint8" | "llmint8" => Method::Int8,
            "hqq" => Method::Hqq,
            "smoothquant" | "sq" | "w8a8" => Method::SmoothQuant,
            "w4a16" | "w8a16" | "packquantized" | "ctint" => Method::PackQuantized,
            "exl2" | "exllamav2" => Method::Exl2,
            "quip#" | "quip" | "quipsharp" | "e8p" | "e8p12" => Method::Quip,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Method::Gptq => "gptq",
            Method::Awq => "awq",
            Method::Rtn => "rtn",
            Method::Fp8 => "fp8",
            Method::Nf4 => "nf4",
            Method::Fp4 => "fp4",
            Method::Int8 => "int8",
            Method::Hqq => "hqq",
            Method::SmoothQuant => "smoothquant",
            Method::PackQuantized => "w4a16",
            Method::Exl2 => "exl2",
            Method::Quip => "quip#",
        }
    }
    pub fn calibrated(self) -> bool {
        matches!(self, Method::Gptq | Method::Awq | Method::SmoothQuant | Method::Exl2 | Method::Quip)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8Scheme {
    Tensor,
    Channel,
    Block,
}

#[derive(Clone, Debug)]
pub struct HqOptions {
    pub method: Method,
    pub bits: u32,
    /// Group size along the input; 0 = one group per row (per channel).
    pub group: usize,
    pub sym: bool,
    /// GPTQ act-order (`desc_act`).
    pub act_order: bool,
    pub damp: f64,
    pub block: usize,
    pub e5m2: bool,
    pub fp8_scheme: Fp8Scheme,
    /// FP8: transformers' fine-grained layout (`weight_scale_inv`, quant_method "fp8") instead of
    /// compressed-tensors.
    pub hf_fp8: bool,
    /// bitsandbytes 4-bit block size.
    pub bnb_block: usize,
    /// Calibration text (None = the built-in text), tokens per chunk, chunks.
    pub text: Option<String>,
    pub chunk: usize,
    pub chunks: usize,
    /// Glob patterns of layers kept in full precision (besides the defaults).
    pub skip: Vec<String>,
    /// Bytes of calibration statistics held at once (layers are processed in passes).
    pub stats_budget: u64,
    /// SmoothQuant migration strength α (llm-compressor `smoothing_strength`).
    pub alpha: f64,
    /// Fuse the norms and rotate the residual stream by a randomised Hadamard matrix before
    /// quantising (QuaRot / SpinQuant R1, offline only).
    pub rotate: bool,
    /// bitsandbytes 4-bit: double-quantise the absmax (`bnb_4bit_use_double_quant`).
    pub double_quant: bool,
    /// GPTQ / AWQ: calibrate layer by layer, each layer seeing the outputs of the already
    /// quantised earlier ones (GPTQModel / AutoAWQ order) instead of one full-precision pass.
    pub sequential: bool,
    /// With `sequential`: inside each layer, calibrate q/k/v, then o_proj, then gate/up, then
    /// down_proj, each group seeing the earlier groups of the same layer quantised (GPTQModel's
    /// `true_sequential`). One forward per group.
    pub true_sequential: bool,
    /// Calibration pictures / recordings for vision and audio models (files or folders).
    pub images: Vec<String>,
    pub audio: Vec<String>,
    pub seed: u64,
    /// EXL2: target bits per weight over the decoder layers' linears.
    pub bpw: f64,
    /// EXL2: a measurement.json to reuse (ours or exllamav2's) instead of measuring.
    pub measurement: Option<String>,
    /// EXL2: the option chosen for each matrix (filled by the measurement + optimisation).
    pub exl2_plan: HashMap<String, super::exl2::QParams>,
    /// QuIP#: LDLQ tune iterations (quip-sharp's `quip_tune_iters`, default 10) and `sigma_reg`.
    pub tune_iters: usize,
    /// AWQ: score each norm-preceded group on its whole block's output (AutoAWQ `module2inspect`:
    /// the MLP for gate/up, the attention for q/k/v) instead of the group's own outputs.
    pub awq_block_loss: bool,
    pub sigma_reg: f64,
}

impl Default for HqOptions {
    fn default() -> Self {
        HqOptions {
            method: Method::Gptq,
            bits: 4,
            group: 128,
            sym: true,
            act_order: false,
            // GPTQModel uses 0.05 with ~256k calibration tokens; with the few thousand tokens of a
            // local text, 0.1 generalises better (Qwen2.5-1.5B layer probe, ARCHITECTURE part B).
            damp: 0.1,
            block: 128,
            e5m2: false,
            fp8_scheme: Fp8Scheme::Channel,
            hf_fp8: false,
            bnb_block: 64,
            text: None,
            chunk: 512,
            chunks: 16,
            skip: Vec::new(),
            stats_budget: 6 << 30,
            alpha: 0.5,
            rotate: false,
            double_quant: false,
            sequential: false,
            true_sequential: false,
            images: Vec::new(),
            audio: Vec::new(),
            seed: 0,
            bpw: 4.0,
            measurement: None,
            exl2_plan: HashMap::new(),
            tune_iters: 10,
            awq_block_loss: true,
            sigma_reg: 0.01,
        }
    }
}

fn num(a: &Json, k: &str) -> Option<f64> {
    a.get(k).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
}

fn flag(a: &Json, k: &str) -> Option<bool> {
    a.get(k).and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "true" || s == "1")))
}

impl HqOptions {
    /// From catalog / CLI arguments: `method`, `bits`, `group_size` (-1 = per channel), `sym`,
    /// `desc_act`, `damp_percent`, `fp8_format` (e4m3|e5m2), `fp8_scheme` (tensor|channel|block),
    /// `layout` (compressed-tensors|hf), `bnb_blocksize`, `text_file`/`text`, `chunk_size`,
    /// `chunks`, `skip` (globs).
    pub fn from_json(a: &Json) -> Result<HqOptions> {
        let m = a.get("method").and_then(Json::as_str).unwrap_or("gptq");
        let method = Method::from_name(m).ok_or_else(|| Error::new(format!("Unknown quantisation method {m}; one of {}", METHODS.join(", "))))?;
        let mut o = HqOptions { method, ..Default::default() };
        if matches!(method, Method::Int8 | Method::SmoothQuant) || m.eq_ignore_ascii_case("w8a16") {
            o.bits = 8;
        }
        o.rotate = flag(a, "rotate").unwrap_or(false) || a.get("rotate").and_then(Json::as_str) == Some("hadamard");
        if let Some(v) = num(a, "seed") {
            o.seed = v as u64;
        }
        if let Some(a) = num(a, "smoothing_strength").or_else(|| num(a, "alpha")) {
            o.alpha = a;
        }
        if method == Method::Hqq {
            // transformers' HqqConfig defaults: 4 bits, group 64, axis 1.
            o.group = 64;
        }
        if let Some(b) = num(a, "bits") {
            o.bits = b as u32;
            o.bpw = b;
        }
        if let Some(b) = num(a, "bpw") {
            o.bpw = b;
        }
        if let Some(t) = num(a, "tune_iters").or_else(|| num(a, "quip_tune_iters")) {
            o.tune_iters = t as usize;
        }
        if let Some(b) = flag(a, "block_loss") {
            o.awq_block_loss = b;
        }
        if let Some(t) = num(a, "sigma_reg") {
            o.sigma_reg = t;
        }
        o.measurement = a.get("measurement").and_then(Json::as_str).filter(|s| !s.is_empty()).map(String::from);
        if let Some(g) = num(a, "group_size") {
            o.group = if g <= 0.0 { 0 } else { g as usize };
        }
        if let Some(s) = flag(a, "sym") {
            o.sym = s;
        }
        if method == Method::Awq && flag(a, "sym").is_none() {
            o.sym = false;
        }
        if let Some(s) = flag(a, "desc_act").or_else(|| flag(a, "act_order")) {
            o.act_order = s;
        }
        if let Some(d) = num(a, "damp_percent") {
            o.damp = d;
        }
        let f = a.get("fp8_format").and_then(Json::as_str).unwrap_or(if m.to_ascii_lowercase().contains("e5m2") { "e5m2" } else { "e4m3" });
        o.e5m2 = f.eq_ignore_ascii_case("e5m2");
        o.fp8_scheme = match a.get("fp8_scheme").and_then(Json::as_str).unwrap_or("channel") {
            "tensor" => Fp8Scheme::Tensor,
            "block" => Fp8Scheme::Block,
            "channel" => Fp8Scheme::Channel,
            other => bail!("fp8_scheme {other}: tensor, channel or block"),
        };
        o.hf_fp8 = matches!(a.get("layout").and_then(Json::as_str), Some("hf" | "transformers" | "fp8"));
        if o.hf_fp8 {
            o.fp8_scheme = Fp8Scheme::Block;
        }
        o.true_sequential = flag(a, "true_sequential").unwrap_or(false);
        o.sequential = flag(a, "sequential").unwrap_or(false) || o.true_sequential;
        let list = |k: &str| -> Vec<String> {
            match a.get(k) {
                Some(Json::Array(v)) => v.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
                Some(Json::Str(t)) => t.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
                _ => Vec::new(),
            }
        };
        o.images = list("images");
        o.audio = list("audio");
        o.double_quant = flag(a, "double_quant").or_else(|| flag(a, "bnb_4bit_use_double_quant")).unwrap_or(false);
        if let Some(b) = num(a, "bnb_blocksize") {
            o.bnb_block = b as usize;
        }
        o.text = match (a.get("text_file").and_then(Json::as_str), a.get("text").and_then(Json::as_str)) {
            (Some(f), _) if !f.is_empty() => Some(std::fs::read_to_string(f).map_err(|e| Error::new(format!("{f}: {e}")))?),
            (_, Some(t)) if !t.is_empty() => Some(t.to_string()),
            _ => None,
        };
        if let Some(c) = num(a, "chunk_size") {
            o.chunk = c as usize;
        }
        if let Some(c) = num(a, "chunks") {
            o.chunks = c as usize;
        }
        o.skip = match a.get("skip") {
            Some(Json::Array(v)) => v.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
            Some(Json::Str(t)) => t.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
            _ => Vec::new(),
        };
        o.check()?;
        Ok(o)
    }

    pub fn check(&self) -> Result<()> {
        match self.method {
            Method::Gptq | Method::Rtn if ![2, 3, 4, 8].contains(&self.bits) => bail!("GPTQ packs 2, 3, 4 or 8 bits"),
            Method::Awq if self.bits != 4 => bail!("AutoAWQ's GEMM layout is 4-bit only"),
            Method::Awq if self.group == 0 => bail!("AWQ needs a group size (AutoAWQ uses 128)"),
            Method::Hqq if ![1, 2, 3, 4, 8].contains(&self.bits) => bail!("HQQ packs 1, 2, 3, 4 or 8 bits"),
            Method::Awq if self.true_sequential => bail!("true_sequential is for GPTQ: AWQ moves each group's scales into the previous linear, so a layer's scales are searched before any of its matrices is quantised (AutoAWQ order)"),
            _ if self.sequential && self.rotate => bail!("Sequential calibration with rotation is not supported yet"),
            Method::SmoothQuant if self.rotate => bail!("Rotation with SmoothQuant is not supported (pick one)"),
            Method::PackQuantized if ![4, 8].contains(&self.bits) => bail!("pack-quantized here writes 4 or 8 bits"),
            Method::SmoothQuant if self.bits != 8 => bail!("SmoothQuant here writes int8 weights (W8A8)"),
            Method::SmoothQuant if !(0.0..=1.0).contains(&self.alpha) => bail!("smoothing_strength is between 0 and 1"),
            Method::Quip if self.sequential || self.rotate => bail!("QuIP# rotates every matrix itself (no sequential or offline rotation)"),
            Method::Exl2 if !(2.0..=8.0).contains(&self.bpw) => bail!("EXL2 targets 2 to 8 bits per weight"),
            Method::Exl2 if self.sequential || self.rotate => bail!("EXL2 here measures and quantises in one full-precision pass (no sequential or rotation)"),
            Method::Hqq if self.group == 0 => bail!("HQQ here needs a group size (transformers uses 64)"),
            Method::Fp8 if self.e5m2 && self.hf_fp8 => bail!("transformers' fp8 layout is E4M3 only; use the compressed-tensors layout for E5M2"),
            _ => Ok(()),
        }
    }

    /// The bits per weight a quantised matrix takes with its scales (an estimate before writing).
    pub fn bits_per_weight(&self, rows: u64, cols: u64) -> f64 {
        let n = (rows * cols).max(1) as f64;
        let groups = if self.group == 0 { 1 } else { cols.div_ceil(self.group as u64) } as f64;
        match self.method {
            Method::Gptq | Method::Rtn => self.bits as f64 + (groups * rows as f64 * (16.0 + self.bits as f64) + cols as f64 * 32.0) / n,
            Method::Awq => 4.0 + groups * rows as f64 * 20.0 / n,
            Method::Fp8 => {
                8.0 + match self.fp8_scheme {
                    Fp8Scheme::Tensor => 32.0 / n,
                    Fp8Scheme::Channel => rows as f64 * 32.0 / n,
                    Fp8Scheme::Block => (rows.div_ceil(128) * cols.div_ceil(128)) as f64 * 32.0 / n,
                }
            }
            Method::Nf4 | Method::Fp4 if self.double_quant => 4.0 + 8.0 / self.bnb_block as f64 + 32.0 / (256 * self.bnb_block) as f64,
            Method::Nf4 | Method::Fp4 => 4.0 + 32.0 / self.bnb_block as f64,
            Method::Int8 => 8.0 + 32.0 / cols as f64,
            Method::SmoothQuant => 8.0 + 16.0 / cols as f64,
            Method::PackQuantized => self.bits as f64 + groups * rows as f64 * 16.0 / n,
            Method::Hqq => (if self.bits == 3 { 3.2 } else { self.bits as f64 }) + 32.0 / self.group.max(1) as f64,
            Method::Exl2 => self.bpw,
            // 16 bits per 8 weights, plus f16 SU / SV.
            Method::Quip => 2.0 + 16.0 * (rows + cols) as f64 / n,
        }
    }
}

/// Whether a tensor is a weight matrix this method quantises (defaults per family: embeddings,
/// heads, norms, routers and convolutions stay in full precision).
pub fn quantisable(name: &str, shape: &[u64], o: &HqOptions) -> bool {
    if shape.len() != 2 || !name.ends_with(".weight") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    const KEEP: [&str; 16] = ["embed", "lm_head", "norm", "wte.", "wpe.", "position", "classifier", "pooler", "router", ".gate.weight", "shared.weight", "patch", "score.weight", "head.weight", "time_emb", "proj_out_head"];
    if KEEP.iter().any(|k| lower.contains(k)) {
        return false;
    }
    let path = name.trim_end_matches(".weight");
    if o.skip.iter().any(|p| super::quantize::glob(p, path) || super::quantize::glob(p, name)) {
        return false;
    }
    let (rows, cols) = (shape[0] as usize, shape[1] as usize);
    if rows < 16 || cols < 16 {
        return false;
    }
    match o.method {
        Method::Gptq | Method::Rtn => {
            // Whole int32 words along both packed dimensions (32 values for 3 bits).
            let per = if o.bits == 3 { 32 } else { 32 / o.bits as usize };
            cols % per == 0 && rows % per == 0 && (o.group == 0 || cols % o.group == 0)
        }
        Method::Awq => rows % 8 == 0 && cols % o.group == 0,
        Method::Nf4 | Method::Fp4 => (rows * cols) % o.bnb_block == 0 && (rows * cols) % 2 == 0,
        Method::Fp8 | Method::Int8 | Method::SmoothQuant => true,
        // q_scale packs 8 outputs per word; the kernels want whole 32-wide column tiles.
        Method::Exl2 => rows % 32 == 0 && cols >= 32,
        Method::Quip => cols % 128 == 0 && rows % 16 == 0 && modeldive_core::quip::has_hadamard(rows) && modeldive_core::quip::has_hadamard(cols),
        Method::PackQuantized => cols % (32 / o.bits as usize) == 0 && (o.group == 0 || cols % o.group == 0),
        Method::Hqq => {
            let g = o.group.max(1);
            let per = match o.bits { 4 => 2, 2 => 4, 1 => 8, _ => 1 };
            cols % g == 0 && ((rows * cols) / g).is_multiple_of(per)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dense linear algebra for GPTQ.

/// Lower Cholesky factor of a symmetric positive definite row-major matrix, in place (the upper
/// triangle is left as it was). Returns false if it is not positive definite.
pub(crate) fn cholesky_lower(a: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let d = a[j * n + j] - a[j * n..j * n + j].iter().map(|v| v * v).sum::<f64>();
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        a[j * n + j] = d.sqrt();
        let lj: Vec<f64> = a[j * n..j * n + j + 1].to_vec();
        let rest = &mut a[(j + 1) * n..];
        let shared = SharedPtr(rest.as_mut_ptr());
        let rows = n - j - 1;
        crate::pool::run(rows.div_ceil(64), |b| {
            let s = &shared;
            for r in b * 64..((b + 1) * 64).min(rows) {
                // Each task owns its rows.
                let row = unsafe { std::slice::from_raw_parts_mut(s.0.add(r * n), n) };
                let dot: f64 = row[..j].iter().zip(&lj[..j]).map(|(x, y)| x * y).sum();
                row[j] = (row[j] - dot) / lj[j];
            }
        });
    }
    true
}

struct SharedPtr(*mut f64);
unsafe impl Sync for SharedPtr {}
struct SharedPtr32(*mut f32);
unsafe impl Sync for SharedPtr32 {}

/// Inverse of a lower-triangular row-major matrix, in place.
pub(crate) fn invert_lower(a: &mut [f64], n: usize) {
    // Column c of the inverse solves L m = e_c; columns are independent.
    let l = a.to_vec();
    let shared = SharedPtr(a.as_mut_ptr());
    crate::pool::run(n, |c| {
        let s = &shared;
        let mut m = vec![0f64; n];
        m[c] = 1.0 / l[c * n + c];
        for i in c + 1..n {
            let row = &l[i * n..i * n + i];
            let dot: f64 = row[c..i].iter().zip(&m[c..i]).map(|(x, y)| x * y).sum();
            m[i] = -dot / l[i * n + i];
        }
        for (i, v) in m.iter().enumerate().skip(c) {
            unsafe { *s.0.add(i * n + c) = *v };
        }
    });
}

/// The upper-triangular `U` with `Uᵀ U = H⁻¹` (what GPTQ calls `Hinv`, torch's
/// `cholesky(cholesky_inverse(cholesky(H)), upper=True)`), via the Cholesky factor of H with its
/// rows and columns reversed. None if H is not positive definite.
pub fn inverse_cholesky_upper(h: &[f64], n: usize) -> Option<Vec<f32>> {
    let mut r = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            r[i * n + j] = h[(n - 1 - i) * n + (n - 1 - j)];
        }
    }
    if !cholesky_lower(&mut r, n) {
        return None;
    }
    for i in 0..n {
        for j in i + 1..n {
            r[i * n + j] = 0.0;
        }
    }
    invert_lower(&mut r, n);
    let mut u = vec![0f32; n * n];
    for i in 0..n {
        for j in i..n {
            u[i * n + j] = r[(n - 1 - i) * n + (n - 1 - j)] as f32;
        }
    }
    Some(u)
}


mod methods;
mod rotation;
mod writer;
#[cfg(test)]
mod tests;

pub use methods::*;
use rotation::*;
pub use writer::*;
