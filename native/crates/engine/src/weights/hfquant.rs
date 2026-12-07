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

// ---------------------------------------------------------------------------------------------
// GPTQ.

/// A matrix quantised to integer codes with per-group scales and zero points.
pub struct IntQuant {
    pub rows: usize,
    pub cols: usize,
    /// rows × cols codes, original column order.
    pub q: Vec<u8>,
    /// groups × rows.
    pub scales: Vec<f32>,
    pub zeros: Vec<u32>,
    /// Group of each input column.
    pub g_idx: Vec<i32>,
    pub groups: usize,
}

/// GPTQ's `Quantizer.find_params(weight=True)` for one row's values.
fn find_params(x: &[f32], maxq: u32, sym: bool) -> (f32, f32) {
    let mut xmin = x.iter().cloned().fold(f32::INFINITY, f32::min).min(0.0);
    let mut xmax = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max).max(0.0);
    if sym {
        xmax = xmax.max(xmin.abs());
        if xmin < 0.0 {
            xmin = -xmax;
        }
    }
    if xmin == 0.0 && xmax == 0.0 {
        xmin = -1.0;
        xmax = 1.0;
    }
    let scale = (xmax - xmin) / maxq as f32;
    let zero = if sym { maxq.div_ceil(2) as f32 } else { (-xmin / scale).round_ties_even() };
    (scale, zero)
}

fn quant_code(x: f32, scale: f32, zero: f32, maxq: u32) -> f32 {
    if scale == 0.0 || !scale.is_finite() {
        return zero.clamp(0.0, maxq as f32);
    }
    ((x / scale).round_ties_even() + zero).clamp(0.0, maxq as f32)
}

/// GPTQ (IST-DASLab / AutoGPTQ `fasterquant`, blocksize 128, static_groups off) of `w`
/// (rows × cols, outputs × inputs) with Hessian `h` (cols × cols, `2/n · Σ x xᵀ`); without a
/// Hessian it is round-to-nearest with the same parameters.
#[allow(clippy::too_many_arguments)]
pub fn gptq(w: &[f32], rows: usize, cols: usize, h: Option<&[f32]>, bits: u32, group: usize, sym: bool, act_order: bool, damp: f64) -> Result<IntQuant> {
    if !(1..=8).contains(&bits) {
        bail!("GPTQ bits must be in 1..=8 (got {bits})");
    }
    let w_req = rows.checked_mul(cols).ok_or_else(|| Error::new("GPTQ matrix dimensions overflow"))?;
    let h_req = cols.checked_mul(cols).ok_or_else(|| Error::new("GPTQ Hessian dimensions overflow"))?;
    if rows == 0 || cols == 0 {
        bail!("GPTQ matrix dimensions must be positive (got {rows}×{cols})");
    }
    if w.len() < w_req {
        bail!("GPTQ weight length {} is smaller than {rows}×{cols}", w.len());
    }
    if let Some(h) = h {
        if h.len() < h_req {
            bail!("GPTQ Hessian length {} is smaller than {cols}×{cols}", h.len());
        }
    }
    let maxq = (1u32 << bits) - 1;
    let group = if group == 0 { cols } else { group };
    // Column-major copy: wt[c] is column c (all rows).
    let mut wt = vec![0f32; w_req];
    for r in 0..rows {
        for c in 0..cols {
            wt[c * rows + r] = w[r * cols + c];
        }
    }
    let mut hh: Vec<f64> = match h {
        Some(h) => h[..h_req].iter().map(|&v| v as f64).collect(),
        None => {
            let mut e = vec![0f64; h_req];
            (0..cols).for_each(|i| e[i * cols + i] = 1.0);
            e
        }
    };
    for i in 0..cols {
        if hh[i * cols + i] == 0.0 {
            hh[i * cols + i] = 1.0;
            wt[i * rows..(i + 1) * rows].iter_mut().for_each(|v| *v = 0.0);
        }
    }
    let mut perm: Vec<usize> = (0..cols).collect();
    if act_order {
        perm.sort_by(|&a, &b| hh[b * cols + b].total_cmp(&hh[a * cols + a]));
        let old_w = wt.clone();
        for (j, &p) in perm.iter().enumerate() {
            wt[j * rows..(j + 1) * rows].copy_from_slice(&old_w[p * rows..(p + 1) * rows]);
        }
        let old_h = hh.clone();
        for i in 0..cols {
            for j in 0..cols {
                hh[i * cols + j] = old_h[perm[i] * cols + perm[j]];
            }
        }
    }
    let mean_diag = (0..cols).map(|i| hh[i * cols + i]).sum::<f64>() / cols as f64;
    let d = damp * mean_diag;
    (0..cols).for_each(|i| hh[i * cols + i] += d);
    let u = if h.is_none() {
        // Identity Hessian: Hinv's factor is diagonal (1/sqrt(1 + damp)); no error is spread.
        let mut u = vec![0f32; cols * cols];
        (0..cols).for_each(|i| u[i * cols + i] = (1.0 / hh[i * cols + i].sqrt()) as f32);
        u
    } else {
        inverse_cholesky_upper(&hh, cols).ok_or_else(|| Error::new("GPTQ: the Hessian is not positive definite (try a larger damp_percent)"))?
    };
    drop(hh);
    let groups = cols.div_ceil(group);
    let mut q_perm = vec![0u8; rows * cols]; // column-major, permuted
    let mut scales = vec![0f32; groups * rows];
    let mut zeros = vec![0f32; groups * rows];
    let (mut sc, mut zc) = (vec![0f32; rows], vec![0f32; rows]);
    let block = 128usize;
    let mut i1 = 0;
    while i1 < cols {
        let i2 = (i1 + block).min(cols);
        let count = i2 - i1;
        let mut w1 = wt[i1 * rows..i2 * rows].to_vec();
        let mut err1 = vec![0f32; count * rows];
        for i in 0..count {
            let col = i1 + i;
            if col % group == 0 {
                // Parameters from the outer W (not yet updated by errors inside this block).
                let g = col / group;
                let end = (col + group).min(cols);
                let shared_s = SharedPtr32(sc.as_mut_ptr());
                let shared_z = SharedPtr32(zc.as_mut_ptr());
                let wt_ref = &wt;
                crate::pool::run(rows.div_ceil(256), |b| {
                    let (ss, zz) = (&shared_s, &shared_z);
                    let mut vals = Vec::with_capacity(end - col);
                    for r in b * 256..((b + 1) * 256).min(rows) {
                        vals.clear();
                        vals.extend((col..end).map(|c| wt_ref[c * rows + r]));
                        let (s, z) = find_params(&vals, maxq, sym);
                        unsafe {
                            *ss.0.add(r) = s;
                            *zz.0.add(r) = z;
                        }
                    }
                });
                scales[g * rows..(g + 1) * rows].copy_from_slice(&sc);
                zeros[g * rows..(g + 1) * rows].copy_from_slice(&zc);
            }
            let dval = u[col * cols + col];
            let (wcol, rest) = w1[i * rows..].split_at_mut(rows);
            let e = &mut err1[i * rows..(i + 1) * rows];
            for r in 0..rows {
                let qv = quant_code(wcol[r], sc[r], zc[r], maxq);
                q_perm[col * rows + r] = qv as u8;
                let deq = sc[r] * (qv - zc[r]);
                e[r] = if dval.abs() > 1e-30 && dval.is_finite() { (wcol[r] - deq) / dval } else { 0.0 };
            }
            // W1[:, i+1:] -= err ⊗ Hinv1[i, i+1:]
            let urow = &u[col * cols + col + 1..col * cols + i2];
            let e: &[f32] = e;
            let shared = SharedPtr32(rest.as_mut_ptr());
            let n_rest = count - i - 1;
            crate::pool::run(n_rest.div_ceil(16), |b| {
                let s = &shared;
                for j in b * 16..((b + 1) * 16).min(n_rest) {
                    let k = urow[j];
                    let c = unsafe { std::slice::from_raw_parts_mut(s.0.add(j * rows), rows) };
                    for (v, &ev) in c.iter_mut().zip(e) {
                        *v -= ev * k;
                    }
                }
            });
        }
        wt[i1 * rows..i2 * rows].copy_from_slice(&w1);
        if i2 < cols {
            // W[:, i2:] -= Err1 · Hinv[i1:i2, i2:]  (column-major: wt[i2..] (n2 × rows) -= Ublkᵀ · err1)
            let n2 = cols - i2;
            let mut ub = vec![0f32; count * n2];
            for i in 0..count {
                ub[i * n2..(i + 1) * n2].copy_from_slice(&u[(i1 + i) * cols + i2..(i1 + i + 1) * cols]);
            }
            modeldive_analysis::linalg::sgemm(true, false, n2, rows, count, -1.0, &ub, &err1, 1.0, &mut wt[i2 * rows..]);
        }
        i1 = i2;
    }
    let mut q = vec![0u8; rows * cols];
    let mut g_idx = vec![0i32; cols];
    for (j, &p) in perm.iter().enumerate() {
        g_idx[p] = (j / group) as i32;
        for r in 0..rows {
            q[r * cols + p] = q_perm[j * rows + r];
        }
    }
    Ok(IntQuant { rows, cols, q, scales, zeros: zeros.iter().map(|&z| z as u32).collect(), g_idx, groups })
}

/// GPTQ v1 tensors: (qweight `[cols·bits/32, rows]`, qzeros `[groups, rows·bits/32]` holding zero−1,
/// scales f16 `[groups, rows]`, g_idx `[cols]`), as little-endian bytes.
pub fn pack_gptq(q: &IntQuant, bits: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    // Fields form one little-endian bit stream along the packed dimension (for 3 bits, 32
    // values over 3 words with fields straddling words, exactly AutoGPTQ's 3-bit `pack`).
    let maxq = (1u32 << bits) - 1;
    let (rows, cols) = (q.rows, q.cols);
    let stream = |n: usize, val: &dyn Fn(usize) -> u32| -> Vec<u32> {
        let mut w = vec![0u32; n * bits as usize / 32];
        for i in 0..n {
            let (bit, v) = (i * bits as usize, val(i) as u64);
            let wide = v << (bit % 32);
            w[bit / 32] |= wide as u32;
            if bit % 32 + bits as usize > 32 {
                w[bit / 32 + 1] |= (wide >> 32) as u32;
            }
        }
        w
    };
    let words = cols * bits as usize / 32;
    let per_out: Vec<Vec<u32>> = (0..rows).map(|o| stream(cols, &|i| q.q[o * cols + i] as u32)).collect();
    let mut qw = Vec::with_capacity(words * rows * 4);
    for wr in 0..words {
        for col in &per_out {
            qw.extend(col[wr].to_le_bytes());
        }
    }
    let mut qz = Vec::new();
    for g in 0..q.groups {
        for w in stream(rows, &|o| q.zeros[g * rows + o].wrapping_sub(1) & maxq) {
            qz.extend(w.to_le_bytes());
        }
    }
    let sc: Vec<u8> = q.scales.iter().flat_map(|&s| f16_bits(s).to_le_bytes()).collect();
    let gi: Vec<u8> = q.g_idx.iter().flat_map(|g| g.to_le_bytes()).collect();
    (qw, qz, sc, gi)
}

// ---------------------------------------------------------------------------------------------
// AWQ.

/// AutoAWQ's `pseudo_quantize_tensor` (zero point, groups) of rows × cols in place; returns the
/// codes, scales and zeros per (row, group) when `codes` is set.
fn awq_quant(w: &mut [f32], cols: usize, group: usize, bits: u32, mut codes: Option<&mut IntQuant>) {
    let maxq = ((1u32 << bits) - 1) as f32;
    let gpr = cols / group;
    for (gi, chunk) in w.chunks_mut(group).enumerate() {
        let max = chunk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min = chunk.iter().cloned().fold(f32::INFINITY, f32::min);
        let scale = ((max - min).max(1e-5)) / maxq;
        let zero = (-(min / scale).round_ties_even()).clamp(0.0, maxq);
        let (r, g) = (gi / gpr, gi % gpr);
        for (i, v) in chunk.iter_mut().enumerate() {
            let c = ((*v / scale).round_ties_even() + zero).clamp(0.0, maxq);
            if let Some(q) = codes.as_deref_mut() {
                q.q[r * cols + g * group + i] = c as u8;
            }
            *v = (c - zero) * scale;
        }
        if let Some(q) = codes.as_deref_mut() {
            q.scales[g * q.rows + r] = scale;
            q.zeros[g * q.rows + r] = zero as u32;
        }
    }
}

pub fn awq_codes(w: &[f32], rows: usize, cols: usize, group: usize) -> IntQuant {
    let groups = cols / group;
    let mut q = IntQuant { rows, cols, q: vec![0; rows * cols], scales: vec![0.0; groups * rows], zeros: vec![0; groups * rows], g_idx: (0..cols).map(|c| (c / group) as i32).collect(), groups };
    let mut copy = w.to_vec();
    awq_quant(&mut copy, cols, group, 4, Some(&mut q));
    q
}

/// AutoAWQ GEMM tensors: qweight `[cols, rows/8]`, qzeros `[groups, rows/8]` (nibbles in AWQ
/// order), scales f16 `[groups, rows]`.
pub fn pack_awq(q: &IntQuant) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    use modeldive_core::readers::hfquant::AWQ_ORDER;
    let (rows, cols) = (q.rows, q.cols);
    let mut qw = Vec::with_capacity(cols * rows / 2);
    for i in 0..cols {
        for j in 0..rows / 8 {
            let mut word = 0u32;
            for (k, &o) in AWQ_ORDER.iter().enumerate() {
                word |= (q.q[(j * 8 + o) * cols + i] as u32) << (4 * k);
            }
            qw.extend(word.to_le_bytes());
        }
    }
    let mut qz = Vec::new();
    for g in 0..q.groups {
        for j in 0..rows / 8 {
            let mut word = 0u32;
            for (k, &o) in AWQ_ORDER.iter().enumerate() {
                word |= q.zeros[g * rows + j * 8 + o] << (4 * k);
            }
            qz.extend(word.to_le_bytes());
        }
    }
    let sc = q.scales.iter().flat_map(|&s| f16_bits(s).to_le_bytes()).collect();
    (qw, qz, sc)
}

/// Mean squared difference between `x · Wᵀ` for the original and the quantised matrices.
fn out_mse(x: &[f32], tokens: usize, cols: usize, mats: &[(&[f32], &[f32], usize)]) -> f64 {
    let mut total = 0f64;
    let mut n = 0usize;
    for (a, b, rows) in mats {
        let mut ya = vec![0f32; tokens * rows];
        let mut yb = vec![0f32; tokens * rows];
        modeldive_analysis::linalg::sgemm(false, true, tokens, *rows, cols, 1.0, x, a, 0.0, &mut ya);
        modeldive_analysis::linalg::sgemm(false, true, tokens, *rows, cols, 1.0, x, b, 0.0, &mut yb);
        total += ya.iter().zip(&yb).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>();
        n += ya.len();
    }
    total / n.max(1) as f64
}

/// AutoAWQ's `_search_best_scale` (duo scaling, grid of 20) for linears sharing the input `x`
/// (tokens × cols): the per-input-channel scales s (weights are multiplied by s, the previous
/// operation divided by it).
pub fn awq_search(x: &[f32], tokens: usize, cols: usize, linears: &[(&[f32], usize)], group: usize) -> Vec<f32> {
    awq_search_block(x, tokens, cols, linears, group, None)
}

/// The block AutoAWQ scores a group on (`module2inspect`): the whole MLP for gate/up, the whole
/// attention for q/k/v. Given the group's (fake-quantised) weights, returns the block output.
pub type AwqBlock<'a> = &'a dyn Fn(&[&[f32]]) -> Vec<f32>;

/// [`awq_search`] with the loss on `block`'s output instead of the group's own outputs.
pub fn awq_search_block(x: &[f32], tokens: usize, cols: usize, linears: &[(&[f32], usize)], group: usize, block: Option<AwqBlock>) -> Vec<f32> {
    let mut x_mean = vec![0f64; cols];
    for t in 0..tokens {
        for (m, v) in x_mean.iter_mut().zip(&x[t * cols..(t + 1) * cols]) {
            *m += v.abs() as f64;
        }
    }
    let x_mean: Vec<f32> = x_mean.iter().map(|v| (v / tokens.max(1) as f64) as f32).collect();
    // w_mean: |w| / max|w| per group, averaged over all rows of all linears.
    let mut w_mean = vec![0f64; cols];
    let mut total_rows = 0usize;
    for (w, rows) in linears {
        for r in 0..*rows {
            let row = &w[r * cols..(r + 1) * cols];
            for g in 0..cols / group {
                let part = &row[g * group..(g + 1) * group];
                let m = part.iter().fold(0f32, |a, v| a.max(v.abs())) + 1e-6;
                for (i, v) in part.iter().enumerate() {
                    w_mean[g * group + i] += (v.abs() / m) as f64;
                }
            }
        }
        total_rows += rows;
    }
    let w_mean: Vec<f32> = w_mean.iter().map(|v| (v / total_rows.max(1) as f64) as f32).collect();
    let n_grid = 20;
    let mut best = (f64::INFINITY, vec![1f32; cols]);
    let reference = block.map(|b| b(&linears.iter().map(|(w, _)| *w).collect::<Vec<_>>()));
    for ratio in 0..n_grid {
        let r = ratio as f32 / n_grid as f32;
        let mut s: Vec<f32> = x_mean.iter().zip(&w_mean).map(|(&xm, &wm)| (xm.powf(r) / (wm.powf(1.0 - r) + 1e-4)).max(1e-4)).collect();
        let (mx, mn) = s.iter().fold((f32::NEG_INFINITY, f32::INFINITY), |(a, b), &v| (a.max(v), b.min(v)));
        let norm = (mx * mn).sqrt();
        s.iter_mut().for_each(|v| *v /= norm);
        let mut qs = Vec::new();
        for (w, _) in linears {
            let mut q: Vec<f32> = w.iter().enumerate().map(|(i, v)| v * s[i % cols]).collect();
            awq_quant(&mut q, cols, group, 4, None);
            q.iter_mut().enumerate().for_each(|(i, v)| *v /= s[i % cols]);
            qs.push(q);
        }
        let loss = match (block, &reference) {
            (Some(b), Some(r)) => {
                let y = b(&qs.iter().map(|q| q.as_slice()).collect::<Vec<_>>());
                y.iter().zip(r).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / y.len().max(1) as f64
            }
            _ => {
                let mats: Vec<(&[f32], &[f32], usize)> = linears.iter().zip(&qs).map(|((w, r), q)| (*w, q.as_slice(), *r)).collect();
                out_mse(x, tokens, cols, &mats)
            }
        };
        if loss < best.0 {
            best = (loss, s);
        }
    }
    best.1
}

/// AutoAWQ's `_compute_best_clip` (512 sampled tokens, shrink up to 50 % in 20 steps) and
/// `apply_clip`, in place on rows × cols.
pub fn awq_clip(w: &mut [f32], rows: usize, cols: usize, x: &[f32], tokens: usize, group: usize) {
    let w_req = rows.checked_mul(cols).expect("awq_clip weight dimensions overflow");
    let x_req = tokens.checked_mul(cols).expect("awq_clip input dimensions overflow");
    assert!(group > 0, "awq_clip group size must be positive");
    assert!(w.len() >= w_req && x.len() >= x_req, "awq_clip buffer lengths do not fit dimensions");
    if rows == 0 || cols == 0 || tokens == 0 {
        return;
    }
    let step = (tokens / 512).max(1);
    let sample: Vec<usize> = (0..tokens).step_by(step).collect();
    let n_grid = 20;
    let gpr = cols / group;
    if gpr == 0 {
        return;
    }
    let shared = SharedPtr32(w.as_mut_ptr());
    crate::pool::run(rows, |r| {
        let s = &shared;
        let row = unsafe { std::slice::from_raw_parts_mut(s.0.add(r * cols), cols) };
        for g in 0..gpr {
            let part = &mut row[g * group..(g + 1) * group];
            let org_max = part.iter().fold(0f32, |a, v| a.max(v.abs()));
            let org_out: Vec<f32> = sample.iter().map(|&t| x[t * cols + g * group..t * cols + (g + 1) * group].iter().zip(part.iter()).map(|(a, b)| a * b).sum()).collect();
            let (mut best_err, mut best_max) = (1e9f32, org_max);
            let mut cur = vec![0f32; group];
            for i_s in 0..n_grid / 2 {
                let max_val = org_max * (1.0 - i_s as f32 / n_grid as f32);
                for (c, v) in cur.iter_mut().zip(part.iter()) {
                    *c = v.clamp(-max_val, max_val);
                }
                awq_quant(&mut cur, group, group, 4, None);
                let err = sample.iter().zip(&org_out).map(|(&t, &o)| {
                    let y: f32 = x[t * cols + g * group..t * cols + (g + 1) * group].iter().zip(&cur).map(|(a, b)| a * b).sum();
                    (y - o) * (y - o)
                }).sum::<f32>() / sample.len().max(1) as f32;
                if err < best_err {
                    best_err = err;
                    best_max = max_val;
                }
            }
            part.iter_mut().for_each(|v| *v = v.clamp(-best_max, best_max));
        }
    });
}

// ---------------------------------------------------------------------------------------------
// FP8 / bitsandbytes / int8.

/// float32 → float8 e5m2 (c10's `fp8e5m2_from_fp32_value`, round to nearest even).
pub fn to_e5m2(x: f32) -> u8 {
    let fp8_max = 143u32 << 23;
    let denorm_mask = 134u32 << 23;
    let mut f = x.to_bits();
    let sign = f & 0x8000_0000;
    f ^= sign;
    let r = if f >= fp8_max {
        0x7B // saturate to the largest finite value (inputs are clamped first)
    } else if f < (113 << 23) {
        let v = (f32::from_bits(f) + f32::from_bits(denorm_mask)).to_bits();
        v.wrapping_sub(denorm_mask) as u8
    } else {
        let mant_odd = (f >> 21) & 1;
        let v = f.wrapping_add((15u32.wrapping_sub(127) << 23).wrapping_add(0xFFFFF)).wrapping_add(mant_odd);
        (v >> 21) as u8
    };
    r | (sign >> 24) as u8
}

pub fn from_e5m2(b: u8) -> f32 {
    f16_value((b as u16) << 8)
}

pub struct Fp8Out {
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
    pub scale_shape: Vec<u64>,
}

/// FP8 with absmax scales (`scale = max|w| / fp8_max`, `q = clamp(w / scale)`), the scale rounded
/// to `sd` first as compressed-tensors does.
pub fn fp8(w: &[f32], rows: usize, cols: usize, scheme: Fp8Scheme, e5m2: bool, sd: Dtype) -> Fp8Out {
    let fmax = if e5m2 { 57344.0f32 } else { 448.0 };
    let round = |v: f32| match sd {
        Dtype::BF16 => f32::from_bits((bf16_bits(v) as u32) << 16),
        Dtype::F16 => f16_value(f16_bits(v)),
        Dtype::F32 => v,
    };
    let (bh, bw) = match scheme {
        Fp8Scheme::Tensor => (rows, cols),
        Fp8Scheme::Channel => (1, cols),
        Fp8Scheme::Block => (128, 128),
    };
    let (gr, gc) = (rows.div_ceil(bh), cols.div_ceil(bw));
    let mut scales = vec![0f32; gr * gc];
    for r in 0..rows {
        for c in 0..cols {
            let k = (r / bh) * gc + c / bw;
            scales[k] = scales[k].max(w[r * cols + c].abs());
        }
    }
    for s in scales.iter_mut() {
        let v = (*s / fmax).max(f32::MIN_POSITIVE);
        *s = round(if *s == 0.0 { 1.0 } else { v });
    }
    let mut data = vec![0u8; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let s = scales[(r / bh) * gc + c / bw];
            // compressed-tensors divides in the model's dtype before the cast.
            let v = round(w[r * cols + c] / s).clamp(-fmax, fmax);
            data[r * cols + c] = if e5m2 { to_e5m2(v) } else { super::mlx_out::to_fp8(v) };
        }
    }
    let scale_shape = match scheme {
        Fp8Scheme::Tensor => vec![1],
        Fp8Scheme::Channel => vec![rows as u64, 1],
        Fp8Scheme::Block => vec![gr as u64, gc as u64],
    };
    Fp8Out { data, scales, scale_shape }
}

/// bitsandbytes `quantize_4bit` (blockwise absmax, nearest code; `fp4` picks the FP4 book).
pub fn bnb4(w: &[f32], block: usize, fp4: bool) -> (Vec<u8>, Vec<f32>) {
    use modeldive_core::readers::hfquant::{FP4, NF4};
    let code: &[f32; 16] = if fp4 { &FP4 } else { &NF4 };
    // bitsandbytes' default kernel: bucketize against the midpoints of the sorted book
    // (stable order, so FP4's +0 sorts before −0), then map back to the book's index.
    let block = block.max(1);
    let mut order: Vec<usize> = (0..16).collect();
    order.sort_by(|&a, &b| code[a].total_cmp(&code[b]));
    let bounds: Vec<f32> = (0..15).map(|k| (code[order[k]] + code[order[k + 1]]) / 2.0).collect();
    let mut absmax = Vec::with_capacity(w.len().div_ceil(block));
    let mut packed = vec![0u8; w.len().div_ceil(2)];
    for (b, chunk) in w.chunks(block).enumerate() {
        let m = chunk.iter().fold(0f32, |a, v| a.max(v.abs()));
        absmax.push(m);
        let inv = 1.0 / m.max(1e-38);
        for (i, &v) in chunk.iter().enumerate() {
            let x = (v * inv).clamp(-1.0, 1.0);
            let q = bounds.iter().filter(|&&t| t < x).count();
            let best = (0f32, order[q] as u8);
            let at = b * block + i;
            if at.is_multiple_of(2) {
                packed[at / 2] |= best.1 << 4;
            } else {
                packed[at / 2] |= best.1;
            }
        }
    }
    (packed, absmax)
}

// ---------------------------------------------------------------------------------------------
// HQQ (mobiusml/hqq 0.2.x `Quantizer.quantize` with `optimize_weights_proximal_legacy`).

pub struct HqqQuant {
    /// Codes in hqq's grouped order: `[n/group, group]` (axis 1: a group is `group` consecutive
    /// inputs of one row).
    pub codes: Vec<u8>,
    /// Dequantisation scale (hqq stores `1/s`) and zero per group.
    pub scale: Vec<f32>,
    pub zero: Vec<f32>,
}

fn hqq_shrink(x: f32, beta: f32, lp: f32) -> f32 {
    // shrink_lp_op: sign(x)·relu(|x| − |x|^(p−1)/β)
    let a = x.abs();
    let v = (a - (1.0 / beta) * a.powf(lp - 1.0)).max(0.0);
    if x > 0.0 {
        v
    } else if x < 0.0 {
        -v
    } else {
        0.0
    }
}

/// HQQ with axis 1, channel-wise groups, `round_zero` and the proximal optimiser (hqq defaults:
/// lp 0.7, β 10, 20 iterations with early stop on the mean absolute error), in f32 as on CPU.
pub fn hqq(w: &[f32], bits: u32, group: usize) -> HqqQuant {
    // hqq_base_quant_config: round_zero only at 4 bits.
    let round_zero = bits == 4;
    let maxv = ((1u32 << bits) - 1) as f32;
    let ng = w.len() / group;
    let mut scale = vec![0f32; ng];
    let mut zero = vec![0f32; ng];
    for (g, x) in w.chunks_exact(group).enumerate() {
        let (mn, mx) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let denom = mx - mn;
        // torch's `int / tensor` is `tensor.reciprocal() * int`.
        let mut s = (1.0 / denom) * maxv;
        if denom.abs() <= 1e-4 {
            s = 1.0;
        }
        s = s.min(2e4);
        scale[g] = s;
        zero[g] = if round_zero { (-mn * s).round_ties_even() } else { -mn * s };
    }
    let (beta, lp) = (10f32, 0.7f32);
    let q = |v: f32, s: f32, z: f32| (v * s + z).round_ties_even().clamp(0.0, maxv);
    let mut best = f64::INFINITY;
    for _ in 0..20 {
        let mut err = 0f64;
        let mut nz = vec![0f32; ng];
        for (g, x) in w.chunks_exact(group).enumerate() {
            let (s, z) = (scale[g], zero[g]);
            let mut acc = 0f64;
            for &v in x {
                let wq = q(v, s, z);
                let wr = (wq - z) / s;
                let we = hqq_shrink(v - wr, beta, lp);
                acc += (wq - (v - we) * s) as f64;
                err += (v - wr).abs() as f64;
            }
            nz[g] = (acc / group as f64) as f32;
        }
        zero = nz;
        let e = err / w.len() as f64;
        if e < best {
            best = e;
        } else {
            break;
        }
    }
    let mut codes = vec![0u8; w.len()];
    for (g, x) in w.chunks_exact(group).enumerate() {
        for (i, &v) in x.iter().enumerate() {
            codes[g * group + i] = q(v, scale[g], zero[g]) as u8;
        }
    }
    HqqQuant { codes, scale: scale.iter().map(|s| 1.0 / s).collect(), zero }
}

pub fn hqq_packing(bits: u32) -> &'static str {
    match bits {
        4 => "4bit_u8",
        3 => "3bit_32",
        2 => "2bit_u8",
        1 => "1bit_u8",
        _ => "8bit_u8",
    }
}

/// hqq's BitPack: rows of the `[rows, cols]` code matrix are split into equal slices that share a
/// byte (u8 packings, first slice in the high bits) or an int32 word (3 bits, 10 slices, rows
/// padded to a multiple of 10). Returns bytes, packed rows and the safetensors dtype.
pub fn pack_hqq(codes: &[u8], rows: usize, cols: usize, bits: u32) -> (Vec<u8>, usize, &'static str) {
    if bits == 3 {
        let padded = rows.div_ceil(10) * 10;
        let step = padded / 10;
        let mut out = Vec::with_capacity(step * cols * 4);
        for r in 0..step {
            for c in 0..cols {
                let mut v = 0u32;
                for k in 0..10 {
                    let row = k * step + r;
                    let code = if row < rows { codes[row * cols + c] as u32 } else { 0 };
                    v |= code << (27 - 3 * k);
                }
                out.extend((v as i32).to_le_bytes());
            }
        }
        return (out, step, "I32");
    }
    let parts = (8 / bits) as usize;
    if parts == 1 {
        return (codes.to_vec(), rows, "U8");
    }
    let step = rows / parts;
    let mut out = vec![0u8; step * cols];
    for k in 0..parts {
        let shift = 8 - bits as usize * (k + 1);
        for r in 0..step {
            for c in 0..cols {
                out[r * cols + c] |= codes[(k * step + r) * cols + c] << shift;
            }
        }
    }
    (out, step, "U8")
}

/// `v` rounded to a stored float type.
fn round_to(v: f32, d: Dtype) -> f32 {
    match d {
        Dtype::BF16 => f32::from_bits((bf16_bits(v) as u32) << 16),
        Dtype::F16 => f16_value(f16_bits(v)),
        Dtype::F32 => v,
    }
}

/// SmoothQuant scales (llm-compressor `_calculate_smoothing_scales`): per input column
/// `s = amax_x^α / amax_w^(1−α)`, `amax_w` over all linears of the group; columns whose weights
/// are all zero take `amax_x`.
pub fn smooth_scales(amax: &[f32], ws: &[&[f32]], cols: usize, alpha: f32) -> Vec<f32> {
    let mut wmax = vec![0f32; cols];
    for w in ws {
        for row in w.chunks_exact(cols) {
            wmax.iter_mut().zip(row).for_each(|(a, v)| *a = a.max(v.abs()));
        }
    }
    amax.iter().zip(&wmax).map(|(&a, &w)| if w > 0.0 { a.powf(alpha) / w.powf(1.0 - alpha) } else { a }).collect()
}

/// compressed-tensors int8 symmetric per channel: `scale = absmax / 127.5` in the model dtype
/// (0 → the dtype's eps), `q = clamp(round(w / scale), −128, 127)` with the quotient rounded to
/// the model dtype first.
pub fn int8_channel(w: &[f32], cols: usize, d: Dtype) -> (Vec<u8>, Vec<f32>) {
    int_sym(w, cols, 8, d)
}

/// compressed-tensors symmetric int quantisation per (row, group of `group` inputs):
/// `scale = absmax / ((2^bits − 1) / 2)`, codes in `[−2^(bits−1), 2^(bits−1) − 1]` as i8 bytes.
pub fn int_sym(w: &[f32], group: usize, bits: u32, d: Dtype) -> (Vec<u8>, Vec<f32>) {
    let half = ((1u32 << bits) - 1) as f32 / 2.0;
    let (lo, hi) = (-((1i32 << (bits - 1)) as f32), ((1i32 << (bits - 1)) - 1) as f32);
    let round = |v: f32| round_to(v, d);
    let eps = match d {
        Dtype::BF16 => 0.0078125,
        Dtype::F16 => 0.0009765625,
        Dtype::F32 => f32::EPSILON,
    };
    let mut scales = Vec::with_capacity(w.len() / group);
    let mut q = Vec::with_capacity(w.len());
    for blk in w.chunks_exact(group) {
        let m = blk.iter().fold(0f32, |a, v| a.max(round(*v).abs()));
        let mut s = round(m / half);
        if s == 0.0 {
            s = eps;
        }
        scales.push(s);
        q.extend(blk.iter().map(|v| (round(round(*v) / s).round_ties_even().clamp(lo, hi) as i8) as u8));
    }
    (q, scales)
}

/// bitsandbytes `compress_statistics`: offset = mean(absmax), then `quantize_blockwise(absmax −
/// offset, blocksize=256)` with the dynamic map. On CPU bitsandbytes runs its C kernel
/// (`quantize_block`): `x / absmax`, binary search for the code at or left of it, then the
/// nearer neighbour (ties keep the left one). Returns codes, per-256 absmax, offset.
pub fn bnb_double(absmax: &[f32]) -> (Vec<u8>, Vec<f32>, f32) {
    let offset = (absmax.iter().map(|&v| v as f64).sum::<f64>() / absmax.len().max(1) as f64) as f32;
    let x: Vec<f32> = absmax.iter().map(|v| v - offset).collect();
    let code: Vec<f32> = modeldive_core::readers::hfquant::DYNAMIC_MAP.iter().map(|b| f32::from_bits(*b)).collect();
    let mut nested = Vec::new();
    let mut codes = Vec::with_capacity(x.len());
    for blk in x.chunks(256) {
        let am = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        nested.push(am);
        for &v in blk {
            let n = if am > 0.0 { v / am } else { 0.0 };
            let mut idx = code.partition_point(|c| *c <= n).saturating_sub(1);
            if idx < 255 && (n - code[idx + 1]).abs() < (n - code[idx]).abs() {
                idx += 1;
            }
            codes.push(idx as u8);
        }
    }
    (codes, nested, offset)
}

/// LLM.int8() weights: per-row absmax `SCB`, `q = round(w · 127 / SCB)`.
pub fn int8_rows(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut scb = Vec::with_capacity(rows);
    let mut q = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let m = row.iter().fold(0f32, |a, v| a.max(v.abs()));
        scb.push(m);
        let k = if m == 0.0 { 0.0 } else { 127.0 / m };
        q.extend(row.iter().map(|v| ((v * k).round_ties_even().clamp(-127.0, 127.0) as i8) as u8));
    }
    (q, scb)
}

// ---------------------------------------------------------------------------------------------
// Hadamard rotation (QuaRot / SpinQuant R1, offline part).

/// An orthogonal n×n matrix: `D · (H_{2^k} ⊗ R_m)` for n = 2^k·m, H the normalised Sylvester
/// Hadamard matrix, R_m a seeded random orthogonal matrix (identity when m = 1) and D random
/// signs (QuaRot's randomised Hadamard; QuaRot uses fixed Hadamard tables for m = 12, 20, 28…,
/// here R_m is random instead).
pub fn random_hadamard(n: usize, seed: u64) -> Vec<f32> {
    // Widths K·2^k with a known order-K Hadamard matrix (QuaRot / quip-sharp tables: 12, 20, 28,
    // 36, 52, 60, 108, …, 172): a true Hadamard matrix with random signs, no random odd factor.
    if !n.is_power_of_two() && modeldive_core::quip::has_hadamard(n) {
        return table_hadamard(n, seed);
    }
    let mut k = 1usize;
    while n.is_multiple_of(k * 2) {
        k *= 2;
    }
    let m = n / k;
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut gauss = || {
        let u1 = ((next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let u2 = ((next() >> 11) as f64) / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    // R_m by Gram–Schmidt of Gaussian rows.
    let mut r = vec![0f64; m * m];
    if m == 1 {
        r[0] = 1.0;
    } else {
        for i in 0..m {
            let mut v: Vec<f64> = (0..m).map(|_| gauss()).collect();
            for j in 0..i {
                let d: f64 = (0..m).map(|c| v[c] * r[j * m + c]).sum();
                (0..m).for_each(|c| v[c] -= d * r[j * m + c]);
            }
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            (0..m).for_each(|c| r[i * m + c] = v[c] / nrm);
        }
    }
    let signs: Vec<f64> = (0..n).map(|_| if gauss() < 0.0 { -1.0 } else { 1.0 }).collect();
    let h = 1.0 / (k as f64).sqrt();
    let mut q = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let had = if ((i / m) & (j / m)).count_ones().is_multiple_of(2) { h } else { -h };
            q[i * n + j] = (signs[i] * had * r[(i % m) * m + j % m]) as f32;
        }
    }
    q
}

/// diag(random signs) · H_n / √n with H_n from quip-sharp's `matmul_hadU` (Sylvester ⊗ table).
pub fn table_hadamard(n: usize, seed: u64) -> Vec<f32> {
    let mut q = vec![0f32; n * n];
    (0..n).for_each(|i| q[i * n + i] = 1.0);
    modeldive_core::quip::had_u(&mut q, n, false);
    // Rows of had_u(I) are H's columns; transpose to H, then sign the rows.
    let mut h = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = q[j * n + i];
        }
    }
    let signs = super::quip::signs(n, seed ^ 0x51A7);
    for (i, row) in h.chunks_mut(n).enumerate() {
        row.iter_mut().for_each(|v| *v *= signs[i]);
    }
    h
}

/// Streaming in-place $O(n \log n)$ orthogonal Hadamard operator $Q = \text{diag}(s) \cdot H_n$:
/// stores only $O(n + m^2)$ parameters instead of a dense $n \times n$ matrix, matching
/// `random_hadamard(n, seed)` identically while applying right-multiply ($A \cdot Q$) and
/// left-transpose multiply ($Q^\top \cdot W$) in place.
enum HadamardKind {
    Pow2,
    Table,
    Factor { k: usize, m: usize, r: Vec<f32> },
}

struct HadamardOp {
    n: usize,
    signs: Vec<f32>,
    kind: HadamardKind,
}

impl HadamardOp {
    fn new(n: usize, seed: u64) -> HadamardOp {
        if !n.is_power_of_two() && modeldive_core::quip::has_hadamard(n) {
            return HadamardOp { n, signs: super::quip::signs(n, seed ^ 0x51A7), kind: HadamardKind::Table };
        }
        let mut k = 1usize;
        while n > 0 && n.is_multiple_of(k * 2) {
            k *= 2;
        }
        let m = n / k.max(1);
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut gauss = || {
            let u1 = ((next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u2 = ((next() >> 11) as f64) / (1u64 << 53) as f64;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let mut r = vec![0f64; m * m];
        if m == 1 {
            r[0] = 1.0;
        } else {
            for i in 0..m {
                let mut v: Vec<f64> = (0..m).map(|_| gauss()).collect();
                for j in 0..i {
                    let d: f64 = (0..m).map(|c| v[c] * r[j * m + c]).sum();
                    (0..m).for_each(|c| v[c] -= d * r[j * m + c]);
                }
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
                (0..m).for_each(|c| r[i * m + c] = v[c] / nrm);
            }
        }
        let signs: Vec<f32> = (0..n).map(|_| if gauss() < 0.0 { -1.0 } else { 1.0 }).collect();
        let kind = if m == 1 {
            HadamardKind::Pow2
        } else {
            HadamardKind::Factor { k, m, r: r.into_iter().map(|v| v as f32).collect() }
        };
        HadamardOp { n, signs, kind }
    }

    fn fwht_pow2(row: &mut [f32]) {
        let n = row.len();
        let mut step = 1usize;
        while step < n {
            let pair = step * 2;
            let mut base = 0;
            while base < n {
                for off in 0..step {
                    let a = row[base + off];
                    let b = row[base + off + step];
                    row[base + off] = a + b;
                    row[base + off + step] = a - b;
                }
                base += pair;
            }
            step = pair;
        }
        let inv = 1.0 / (n as f32).sqrt();
        row.iter_mut().for_each(|v| *v *= inv);
    }

    /// In-place `A ← A · Q` for row-major `A` (`rows × n`).
    fn apply_right(&self, a: &mut [f32]) {
        let n = self.n;
        if n == 0 || a.is_empty() {
            return;
        }
        match &self.kind {
            HadamardKind::Pow2 => {
                for row in a.chunks_exact_mut(n) {
                    for (x, &s) in row.iter_mut().zip(&self.signs) {
                        *x *= s;
                    }
                    Self::fwht_pow2(row);
                }
            }
            HadamardKind::Table => {
                for row in a.chunks_exact_mut(n) {
                    for (x, &s) in row.iter_mut().zip(&self.signs) {
                        *x *= s;
                    }
                    modeldive_core::quip::had_u(row, n, true);
                }
            }
            HadamardKind::Factor { k, m, r } => {
                let (k, m) = (*k, *m);
                let inv = 1.0 / (k as f32).sqrt();
                let mut tmp = vec![0f32; m];
                for row in a.chunks_exact_mut(n) {
                    for (x, &s) in row.iter_mut().zip(&self.signs) {
                        *x *= s;
                    }
                    // FWHT across the `k` chunks of width `m`.
                    let mut step = 1usize;
                    while step < k {
                        let pair = step * 2;
                        let mut base = 0;
                        while base < k {
                            for off in 0..step {
                                let (ca, cb) = ((base + off) * m, (base + off + step) * m);
                                for j in 0..m {
                                    let u = row[ca + j];
                                    let v = row[cb + j];
                                    row[ca + j] = u + v;
                                    row[cb + j] = u - v;
                                }
                            }
                            base += pair;
                        }
                        step = pair;
                    }
                    // Multiply each width-`m` chunk on the right by `R_m` and scale by `1/√k`.
                    for chunk in row.chunks_exact_mut(m) {
                        for j in 0..m {
                            let mut acc = 0f32;
                            for i in 0..m {
                                acc += chunk[i] * r[i * m + j];
                            }
                            tmp[j] = acc * inv;
                        }
                        chunk.copy_from_slice(&tmp);
                    }
                }
            }
        }
    }

    /// In-place `W ← Qᵀ · W` for row-major `W` (`n × cols`).
    fn apply_left_t(&self, w: &mut [f32], cols: usize) {
        let n = self.n;
        if n == 0 || cols == 0 || w.is_empty() {
            return;
        }
        if matches!(self.kind, HadamardKind::Pow2) {
            for (r, &s) in self.signs.iter().enumerate() {
                if s < 0.0 {
                    w[r * cols..(r + 1) * cols].iter_mut().for_each(|v| *v = -*v);
                }
            }
            // Cache-sequential row butterflies along axis 0 (zero transpose!).
            let mut step = 1usize;
            while step < n {
                let pair = step * 2;
                let mut base = 0;
                while base < n {
                    for off in 0..step {
                        let (ra, rb) = (base + off, base + off + step);
                        let (lo, hi) = w.split_at_mut(rb * cols);
                        let row_a = &mut lo[ra * cols..(ra + 1) * cols];
                        let row_b = &mut hi[..cols];
                        for (x, y) in row_a.iter_mut().zip(row_b.iter_mut()) {
                            let (u, v) = (*x, *y);
                            *x = u + v;
                            *y = u - v;
                        }
                    }
                    base += pair;
                }
                step = pair;
            }
            let inv = 1.0 / (n as f32).sqrt();
            w.iter_mut().for_each(|v| *v *= inv);
            return;
        }
        // Tiled column-to-row transform (64 columns at a time -> <= 2 MiB scratch).
        const TILE: usize = 64;
        let mut buf = vec![0f32; TILE * n];
        let mut c0 = 0;
        while c0 < cols {
            let ch = TILE.min(cols - c0);
            for r in 0..n {
                for j in 0..ch {
                    buf[j * n + r] = w[r * cols + c0 + j];
                }
            }
            self.apply_right(&mut buf[..ch * n]);
            for r in 0..n {
                for j in 0..ch {
                    w[r * cols + c0 + j] = buf[j * n + r];
                }
            }
            c0 += ch;
        }
    }

    /// Calibration statistics of a rotated input: `x' = (x / γ) · Q`, so `H' = Qᵀ Γ⁻¹ H Γ⁻¹ Q`.
    fn apply_stat(&self, st: &mut Stat, g: &[f32]) {
        let n = g.len();
        let inv: Vec<f32> = g.iter().map(|v| if *v != 0.0 { 1.0 / v } else { 0.0 }).collect();
        if !st.h.is_empty() {
            for i in 0..n {
                let ii = inv[i];
                for j in 0..n {
                    st.h[i * n + j] *= ii * inv[j];
                }
            }
            self.apply_right(&mut st.h);
            self.apply_left_t(&mut st.h, n);
        }
        if !st.x.is_empty() {
            st.x.chunks_mut(n).for_each(|row| row.iter_mut().zip(&inv).for_each(|(v, k)| *v *= k));
            self.apply_right(&mut st.x);
        }
    }
}

/// Lightweight streaming plan for QuaRot Hadamard rotation (stores only tensor name rules +
/// `O(n)` FWHT operator, never copying the model's weights into RAM).
struct RotationPlan {
    n: usize,
    op: HadamardOp,
    untied: bool,
    /// Matrix name → preceding RMSNorm weight tensor name fused into its input columns.
    input_norm: HashMap<String, String>,
    /// Calibration input key → preceding RMSNorm weight tensor name.
    stat_norm: HashMap<String, String>,
    /// Matrix names whose output rows are left-multiplied by `Qᵀ` (`o_proj`, `down_proj`).
    output_rot: HashSet<String>,
    /// Bias names right-multiplied by `Q`.
    bias_rot: HashSet<String>,
    /// Norm names fused away (replaced by all-1 vectors on read).
    fused_norms: HashSet<String>,
}

impl RotationPlan {
    fn plan(shapes: &HashMap<String, Vec<u64>>, config: &Json, seed: u64) -> Result<RotationPlan> {
        let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
        if mt.starts_with("gemma") || !shapes.contains_key("model.embed_tokens.weight") || !shapes.contains_key("model.norm.weight") {
            bail!("Hadamard rotation supports Llama-style decoders with RMSNorm (model.embed_tokens, model.layers.N, model.norm); this model is {mt}");
        }
        let n = shapes["model.embed_tokens.weight"][1] as usize;
        let op = HadamardOp::new(n, seed);
        let mut input_norm = HashMap::new();
        let mut stat_norm = HashMap::new();
        let mut output_rot = HashSet::new();
        let mut bias_rot = HashSet::new();
        let mut fused_norms = HashSet::new();
        let layers = (0..).take_while(|i| shapes.contains_key(&format!("model.layers.{i}.input_layernorm.weight"))).count();
        for l in 0..layers {
            let pre = format!("model.layers.{l}");
            for (norm, group) in [("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"].as_slice()), ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"].as_slice())] {
                let nn = format!("{pre}.{norm}.weight");
                if shapes.contains_key(&format!("{pre}.{norm}.bias")) {
                    bail!("Hadamard rotation needs RMSNorm (found a norm bias in {pre})");
                }
                for lin in group {
                    let wn = format!("{pre}.{lin}.weight");
                    if !shapes.contains_key(&wn) {
                        bail!("Hadamard rotation: {wn} missing (Llama-style layers only)");
                    }
                    input_norm.insert(wn, nn.clone());
                }
                stat_norm.insert(format!("{pre}.{}.weight", group[0]), nn.clone());
                fused_norms.insert(nn);
            }
            for lin in ["self_attn.o_proj", "mlp.down_proj"] {
                let wn = format!("{pre}.{lin}.weight");
                if !shapes.contains_key(&wn) {
                    bail!("Hadamard rotation: {wn} missing");
                }
                output_rot.insert(wn);
                let bn = format!("{pre}.{lin}.bias");
                if shapes.contains_key(&bn) {
                    bias_rot.insert(bn);
                }
            }
        }
        let untied = !shapes.contains_key("lm_head.weight");
        input_norm.insert("lm_head.weight".into(), "model.norm.weight".into());
        fused_norms.insert("model.norm.weight".into());
        Ok(RotationPlan { n, op, untied, input_norm, stat_norm, output_rot, bias_rot, fused_norms })
    }

    /// Reads one tensor from `read_src` and applies its QuaRot Hadamard rotation on the fly.
    fn read_rotated(&self, name: &str, shapes: &HashMap<String, Vec<u64>>, read_src: &dyn Fn(&str) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        if self.fused_norms.contains(name) {
            return Ok(vec![1.0; self.n]);
        }
        if name == "model.embed_tokens.weight" {
            let mut w = read_src(name)?;
            self.op.apply_right(&mut w);
            return Ok(w);
        }
        if let Some(nn) = self.input_norm.get(name) {
            let g = read_src(nn)?;
            let mut w = if name == "lm_head.weight" && self.untied {
                read_src("model.embed_tokens.weight")?
            } else {
                read_src(name)?
            };
            w.chunks_mut(self.n).for_each(|row| row.iter_mut().zip(&g).for_each(|(v, k)| *v *= k));
            self.op.apply_right(&mut w);
            return Ok(w);
        }
        if self.output_rot.contains(name) {
            let cols = shapes.get(name).and_then(|s| s.get(1)).copied().unwrap_or(0) as usize;
            let mut w = read_src(name)?;
            self.op.apply_left_t(&mut w, cols);
            return Ok(w);
        }
        if self.bias_rot.contains(name) {
            let mut b = read_src(name)?;
            self.op.apply_right(&mut b);
            return Ok(b);
        }
        read_src(name)
    }
}

// ---------------------------------------------------------------------------------------------
// Calibration statistics.

#[derive(Default)]
struct Stat {
    /// Σ x xᵀ (GPTQ), cols × cols.
    h: Vec<f32>,
    /// Kept input rows (AWQ), tokens × cols.
    x: Vec<f32>,
    /// Largest |x| per input column (SmoothQuant).
    amax: Vec<f32>,
    tokens: usize,
}

/// The tensor whose input a linear shares (q/k/v read the same normed hidden state; gate/up too).
fn input_key(name: &str) -> String {
    for (a, b) in [("k_proj.", "q_proj."), ("v_proj.", "q_proj."), ("up_proj.", "gate_proj."), (".key.", ".query."), (".value.", ".query."), (".w3.", ".w1.")] {
        if name.contains(a) {
            return name.replacen(a, b, 1);
        }
    }
    name.to_string()
}

fn layer_of(name: &str) -> Option<usize> {
    name.split('.').find_map(|p| p.parse::<usize>().ok())
}

fn collect(model: &crate::model::Model, ids: &[u32], o: &HqOptions, wanted: &HashSet<String>, progress: &dyn Fn(f64, &str), base: f64, span: f64) -> Result<HashMap<String, Stat>> {
    use crate::model::{Controls, Record, Trace};
    let chunk = o.chunk.max(8).min(model.max_positions.max(8));
    let n = (ids.len() / chunk).min(o.chunks.max(1)).max(1);
    let run = |c: usize| -> Result<()> {
        let start = c * chunk;
        let part = &ids[start..(start + chunk).min(ids.len())];
        let mut cache = model.new_cache();
        let mut trace = Trace::default();
        model.forward(part, &mut cache, &Controls::default(), Record::default(), &mut trace)?;
        Ok(())
    };
    collect_with(n, &run, o, wanted, progress, base, span)
}

/// Calibration inputs other than text: pictures through a ViT-family classifier or recordings
/// through a speech encoder (wav2vec 2.0 / HuBERT / WavLM).
enum Media {
    Vision(Box<crate::vit::Vit>, Vec<std::path::PathBuf>),
    Speech(Box<crate::speech::Speech>, Vec<std::path::PathBuf>),
}

fn media_files(list: &[String], exts: &[&str]) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for p in list {
        let p = std::path::PathBuf::from(p);
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(&p).map(|d| d.flatten().map(|e| e.path()).filter(|f| f.extension().is_some_and(|x| exts.contains(&x.to_string_lossy().to_ascii_lowercase().as_str()))).collect()).unwrap_or_default();
            v.sort();
            out.extend(v);
        } else {
            out.push(p);
        }
    }
    out
}

fn collect_media(m: &Media, o: &HqOptions, wanted: &HashSet<String>, progress: &dyn Fn(f64, &str), base: f64, span: f64) -> Result<HashMap<String, Stat>> {
    match m {
        Media::Vision(v, files) => {
            let run = |i: usize| -> Result<()> {
                let img = crate::image::open(&files[i])?;
                v.classify(&img, crate::vit::Focus::Class, |_| {})?;
                Ok(())
            };
            collect_with(files.len(), &run, o, wanted, progress, base, span)
        }
        Media::Speech(sp, files) => {
            let run = |i: usize| -> Result<()> {
                let samples = crate::audio::load_rate(&files[i], 16000)?;
                sp.forward(&samples, &[], |_, _| {})?;
                Ok(())
            };
            collect_with(files.len(), &run, o, wanted, progress, base, span)
        }
    }
}

fn collect_with(n: usize, run: &dyn Fn(usize) -> Result<()>, o: &HqOptions, wanted: &HashSet<String>, progress: &dyn Fn(f64, &str), base: f64, span: f64) -> Result<HashMap<String, Stat>> {
    let acc: Arc<Mutex<HashMap<String, Stat>>> = Arc::new(Mutex::new(HashMap::new()));
    let sink = acc.clone();
    let want = wanted.clone();
    let gptq = matches!(o.method, Method::Gptq | Method::Exl2 | Method::Quip);
    let sq = o.method == Method::SmoothQuant;
    let tap: Arc<crate::linear::Tap> = Arc::new(move |name: &str, x: &[f32], tokens: usize| {
        if !want.contains(name) {
            return;
        }
        let key = input_key(name);
        if key != name && want.contains(&key) {
            return;
        }
        let cols = x.len() / tokens.max(1);
        let mut m = sink.lock().unwrap();
        let s = m.entry(key).or_default();
        if gptq {
            if s.h.is_empty() {
                s.h = vec![0f32; cols * cols];
            }
            modeldive_analysis::linalg::sgemm(true, false, cols, cols, tokens, 2.0, x, x, 1.0, &mut s.h);
        } else if sq {
            if s.amax.is_empty() {
                s.amax = vec![0f32; cols];
            }
            for row in x.chunks_exact(cols) {
                s.amax.iter_mut().zip(row).for_each(|(a, v)| *a = a.max(v.abs()));
            }
        } else {
            s.x.extend_from_slice(x);
        }
        s.tokens += tokens;
    });
    let guard = crate::linear::TapGuard::install(tap);
    for c in 0..n {
        modeldive_core::stop::check()?;
        run(c)?;
        progress(base + span * (c + 1) as f64 / n as f64, &format!("calibration chunk {} of {n}", c + 1));
    }
    drop(guard);
    let mut m = std::mem::take(&mut *acc.lock().unwrap());
    for s in m.values_mut() {
        let k = 1.0 / s.tokens.max(1) as f32;
        s.h.iter_mut().for_each(|v| *v *= k);
    }
    Ok(m)
}

// ---------------------------------------------------------------------------------------------
// Writing.

struct Pick {
    name: String,
    shape: Vec<u64>,
    dtype: Dtype,
    quant: bool,
}

fn plan_picks(source: &dyn Source, o: &HqOptions) -> Vec<Pick> {
    source
        .tensors()
        .iter()
        .filter(|t| t.readable)
        .map(|t| Pick { name: t.name.clone(), shape: t.shape.clone(), dtype: Dtype::like(&t.dtype), quant: quantisable(&t.name, &t.shape, o) })
        .collect()
}

/// What a run would do: which tensors are quantised, output size, bits per weight.
pub fn plan(src: &Path, o: &HqOptions) -> Result<Json> {
    o.check()?;
    let source = crate::gguf::open(src)?;
    let picks = plan_picks(source.as_ref(), o);
    let (mut qn, mut qbits, mut out) = (0u64, 0f64, 0u64);
    let mut rows = Vec::new();
    for p in &picks {
        let n: u64 = p.shape.iter().product();
        let bytes = if p.quant {
            let b = o.bits_per_weight(p.shape[0], p.shape[1]);
            qn += n;
            qbits += b * n as f64;
            (b * n as f64 / 8.0) as u64
        } else {
            n * p.dtype.size() as u64
        };
        out += bytes;
        let from = format!("{:?}", p.dtype).to_ascii_uppercase();
        let to = if p.quant { quant_label(o) } else { from.clone() };
        rows.push(obj! { "name" => p.name.as_str(), "shape" => Json::Array(p.shape.iter().map(|&d| Json::Int(d as i64)).collect()), "quantised" => p.quant, "from" => from, "to" => to, "why" => if p.quant { "preset" } else { "kept (not a matrix)" }, "bytes" => bytes as i64 });
    }
    // Rotation unties a tied head: the written folder gains lm_head.weight (kept in the model dtype).
    let tied = source.config().get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false) && !picks.iter().any(|p| p.name == "lm_head.weight");
    if o.rotate && tied {
        if let Some(e) = picks.iter().find(|p| p.name.ends_with("embed_tokens.weight")) {
            let n: u64 = e.shape.iter().product();
            let bytes = n * e.dtype.size() as u64;
            out += bytes;
            let from = format!("{:?}", e.dtype).to_ascii_uppercase();
            rows.push(obj! { "name" => "lm_head.weight", "shape" => Json::Array(e.shape.iter().map(|&d| Json::Int(d as i64)).collect()), "quantised" => false, "from" => from.clone(), "to" => from, "why" => "untied by the rotation (a copy of the rotated embeddings)", "bytes" => bytes as i64 });
        }
    }
    let calibrated = o.method.calibrated();
    Ok(obj! {
        "method" => o.method.name(),
        "format" => format_name(o),
        "tensors" => Json::Array(rows),
        "quantised" => picks.iter().filter(|p| p.quant).count() as i64,
        "out_bytes" => out as i64,
        "bits_per_weight" => if qn > 0 { qbits / qn as f64 } else { 0.0 },
        "calibration" => calibrated,
    })
}

/// Short type label for the plan ("GPTQ 4b g128", "FP8 E4M3 channel", "NF4"…).
pub fn quant_label(o: &HqOptions) -> String {
    let g = if o.group == 0 { "ch".to_string() } else { format!("g{}", o.group) };
    match o.method {
        Method::Gptq => format!("GPTQ {}b {g}{}", o.bits, if o.act_order { " act" } else { "" }),
        Method::Rtn => format!("RTN {}b {g}", o.bits),
        Method::Awq => format!("AWQ 4b {g}"),
        Method::Fp8 => format!("FP8 {} {}", if o.e5m2 { "E5M2" } else { "E4M3" }, match o.fp8_scheme { Fp8Scheme::Tensor => "tensor", Fp8Scheme::Channel => "channel", Fp8Scheme::Block => "block" }),
        Method::Nf4 => "NF4".into(),
        Method::Fp4 => "FP4".into(),
        Method::Int8 => "INT8".into(),
        Method::Hqq => format!("HQQ {}b {g}", o.bits),
        Method::SmoothQuant => format!("W8A8 SQ α{}", o.alpha),
        Method::PackQuantized => format!("W{}A16 {g}", o.bits),
        Method::Exl2 => format!("EXL2 {:.2} bpw", o.bpw),
        Method::Quip => "QuIP# E8P 2b".into(),
    }
}

pub fn format_name(o: &HqOptions) -> &'static str {
    match o.method {
        Method::Gptq | Method::Rtn => "gptq",
        Method::Awq => "awq",
        Method::Fp8 if o.hf_fp8 => "fp8",
        Method::Fp8 | Method::SmoothQuant | Method::PackQuantized => "compressed-tensors",
        Method::Nf4 | Method::Fp4 | Method::Int8 => "bitsandbytes",
        Method::Hqq => "hqq",
        Method::Exl2 => "exl2",
        Method::Quip => "quip#",
    }
}

fn dtype_name(d: Dtype) -> &'static str {
    match d {
        Dtype::BF16 => "bfloat16",
        Dtype::F16 => "float16",
        Dtype::F32 => "float32",
    }
}

fn quant_config(o: &HqOptions, d: Dtype, kept: &[String]) -> Json {
    let not_converted = Json::Array(kept.iter().map(|k| Json::Str(k.clone())).collect());
    match o.method {
        Method::Gptq | Method::Rtn => obj! {
            "quant_method" => "gptq",
            "bits" => o.bits as i64,
            "group_size" => if o.group == 0 { -1 } else { o.group as i64 },
            "desc_act" => o.act_order,
            "sym" => o.sym,
            "damp_percent" => o.damp,
            "true_sequential" => o.true_sequential,
            "static_groups" => false,
            "lm_head" => false,
            "modules_to_not_convert" => not_converted,
            "checkpoint_format" => "gptq",
            "format" => "gptq",
            "pack_dtype" => "int32",
            "meta" => obj! { "quantizer" => Json::Array(vec![Json::Str(format!("modeldive:{}", o.method.name()))]) },
        },
        Method::Awq => obj! {
            "quant_method" => "awq",
            "bits" => 4,
            "group_size" => o.group as i64,
            "zero_point" => true,
            "version" => "gemm",
            "modules_to_not_convert" => not_converted,
        },
        Method::Fp8 if o.hf_fp8 => obj! {
            "quant_method" => "fp8",
            "activation_scheme" => "dynamic",
            "weight_block_size" => Json::Array(vec![Json::Int(128), Json::Int(128)]),
            "modules_to_not_convert" => not_converted,
        },
        Method::Fp8 => {
            let (strategy, block) = match o.fp8_scheme {
                Fp8Scheme::Tensor => ("tensor", Json::Null),
                Fp8Scheme::Channel => ("channel", Json::Null),
                Fp8Scheme::Block => ("block", Json::Array(vec![Json::Int(128), Json::Int(128)])),
            };
            let act = if o.fp8_scheme == Fp8Scheme::Block {
                obj! { "num_bits" => 8, "type" => "float", "symmetric" => true, "strategy" => "group", "group_size" => 128, "dynamic" => true, "observer" => Json::Null }
            } else {
                obj! { "num_bits" => 8, "type" => "float", "symmetric" => true, "strategy" => "token", "dynamic" => true, "observer" => Json::Null }
            };
            let mut weights = obj! { "num_bits" => 8, "type" => "float", "symmetric" => true, "strategy" => strategy, "dynamic" => false, "group_size" => Json::Null, "block_structure" => block, "observer" => "minmax", "actorder" => Json::Null };
            if o.e5m2 {
                weights.insert("modeldive_fp8_format", "e5m2");
            }
            obj! {
                "quant_method" => "compressed-tensors",
                "format" => "float-quantized",
                "quantization_status" => "compressed",
                "config_groups" => obj! { "group_0" => obj! { "targets" => Json::Array(vec![Json::Str("Linear".into())]), "weights" => weights, "input_activations" => if o.e5m2 { Json::Null } else { act }, "output_activations" => Json::Null } },
                "ignore" => not_converted,
                "kv_cache_scheme" => Json::Null,
                "global_compression_ratio" => Json::Null,
            }
        }
        Method::Nf4 | Method::Fp4 => obj! {
            "quant_method" => "bitsandbytes",
            "_load_in_4bit" => true,
            "_load_in_8bit" => false,
            "load_in_4bit" => true,
            "load_in_8bit" => false,
            "bnb_4bit_quant_type" => if o.method == Method::Fp4 { "fp4" } else { "nf4" },
            "bnb_4bit_use_double_quant" => o.double_quant,
            "bnb_4bit_compute_dtype" => dtype_name(d),
            "bnb_4bit_quant_storage" => "uint8",
            "llm_int8_threshold" => 6.0,
            "llm_int8_skip_modules" => not_converted,
            "llm_int8_enable_fp32_cpu_offload" => false,
            "llm_int8_has_fp16_weight" => false,
        },
        Method::Int8 => obj! {
            "quant_method" => "bitsandbytes",
            "_load_in_4bit" => false,
            "_load_in_8bit" => true,
            "load_in_4bit" => false,
            "load_in_8bit" => true,
            "llm_int8_threshold" => 6.0,
            "llm_int8_skip_modules" => not_converted,
            "llm_int8_enable_fp32_cpu_offload" => false,
            "llm_int8_has_fp16_weight" => false,
        },
        Method::PackQuantized => obj! {
            "quant_method" => "compressed-tensors",
            "format" => "pack-quantized",
            "quantization_status" => "compressed",
            "config_groups" => obj! { "group_0" => obj! {
                "targets" => Json::Array(vec![Json::Str("Linear".into())]),
                "weights" => obj! { "num_bits" => o.bits as i64, "type" => "int", "symmetric" => true, "strategy" => if o.group == 0 { "channel" } else { "group" }, "dynamic" => false, "group_size" => if o.group == 0 { Json::Null } else { Json::Int(o.group as i64) }, "block_structure" => Json::Null, "observer" => "minmax", "actorder" => Json::Null },
                "input_activations" => Json::Null,
                "output_activations" => Json::Null,
            } },
            "ignore" => not_converted,
            "kv_cache_scheme" => Json::Null,
            "global_compression_ratio" => Json::Null,
        },
        Method::SmoothQuant => obj! {
            "quant_method" => "compressed-tensors",
            "format" => "int-quantized",
            "quantization_status" => "compressed",
            "config_groups" => obj! { "group_0" => obj! {
                "targets" => Json::Array(vec![Json::Str("Linear".into())]),
                "weights" => obj! { "num_bits" => 8, "type" => "int", "symmetric" => true, "strategy" => "channel", "dynamic" => false, "group_size" => Json::Null, "block_structure" => Json::Null, "observer" => "minmax", "actorder" => Json::Null },
                "input_activations" => obj! { "num_bits" => 8, "type" => "int", "symmetric" => true, "strategy" => "token", "dynamic" => true, "observer" => Json::Null },
                "output_activations" => Json::Null,
            } },
            "ignore" => not_converted,
            "kv_cache_scheme" => Json::Null,
            "global_compression_ratio" => Json::Null,
            "modeldive_smoothing_strength" => o.alpha,
        },
        Method::Exl2 => obj! {
            "quant_method" => "exl2",
            "version" => "0.3.2",
            "bits" => o.bpw,
            "head_bits" => 16,
            "calibration" => obj! { "rows" => o.chunks as i64, "length" => o.chunk as i64, "dataset" => if o.text.is_some() { "text_file" } else { "(built-in)" } },
            "modeldive" => obj! { "measurement" => "Hessian-weighted output error per module (not exllamav2's module forward)", "head" => "kept in the model dtype" },
        },
        Method::Quip => obj! {
            "quant_method" => "quip#",
            "codebook" => "E8P12",
            "codebook_version" => 1,
            "codesz" => 8,
            "packsz" => 4,
            "pack_out" => false,
            "idx_dtype" => "torch.int64",
            "lora_rank" => 0,
            "rescale_WH" => false,
            "resid_scale_override" => -1,
            "fused" => false,
            "modeldive" => obj! { "quip_tune_iters" => o.tune_iters as i64, "sigma_reg" => o.sigma_reg, "finetune" => false, "seed" => o.seed as i64 },
        },
        Method::Hqq => obj! {
            "quant_method" => "hqq",
            "quant_config" => obj! {
                "weight_quant_params" => hqq_params(o),
                "scale_quant_params" => Json::Null,
                "zero_quant_params" => Json::Null,
                "offload_meta" => false,
            },
            "skip_modules" => not_converted,
        },
    }
}

/// hqq's `BaseQuantizeConfig(nbits, group_size, axis=1)` weight parameters.
fn hqq_params(o: &HqOptions) -> Json {
    obj! { "nbits" => o.bits as i64, "channel_wise" => true, "group_size" => o.group as i64, "optimize" => true, "round_zero" => o.bits == 4, "axis" => 1, "view_as_float" => false }
}

/// One output tensor: declaration and bytes.
type Out = Vec<(Decl, Vec<u8>)>;

fn raw(name: &str, shape: &[u64], dtype: &str, data: Vec<u8>) -> (Decl, Vec<u8>) {
    (Decl { name: name.into(), shape: shape.to_vec(), dtype: dtype.into(), bytes: data.len() as u64 }, data)
}

fn floats(name: &str, shape: &[u64], d: Dtype, x: &[f32]) -> (Decl, Vec<u8>) {
    let mut b = Vec::with_capacity(x.len() * d.size());
    d.encode(x, &mut b);
    raw(name, shape, d.code(), b)
}

const BNB_STATE_PAD: usize = 256;

fn decl_only(name: &str, shape: &[u64], dtype: &str, elem_bytes: u64) -> Decl {
    Decl { name: name.into(), shape: shape.to_vec(), dtype: dtype.into(), bytes: shape.iter().product::<u64>() * elem_bytes }
}

/// Deterministic Pass-1 safetensors declarations for one quantised matrix (exact byte sizes
/// computed without loading weights or running quantisation).
fn plan_decls_for_matrix(name: &str, rows: usize, cols: usize, d: Dtype, o: &HqOptions) -> Vec<Decl> {
    let p = name.trim_end_matches(".weight");
    let (r, c) = (rows as u64, cols as u64);
    let ds = d.size() as u64;
    let dc = d.code();
    match o.method {
        Method::Gptq | Method::Rtn => {
            let g = cols.checked_div(o.group).unwrap_or(1) as u64;
            let b = o.bits as u64;
            vec![
                decl_only(&format!("{p}.qweight"), &[c * b / 32, r], "I32", 4),
                decl_only(&format!("{p}.qzeros"), &[g, r * b / 32], "I32", 4),
                decl_only(&format!("{p}.scales"), &[g, r], "F16", 2),
                decl_only(&format!("{p}.g_idx"), &[c], "I32", 4),
            ]
        }
        Method::Awq => {
            let g = (cols / o.group) as u64;
            vec![
                decl_only(&format!("{p}.qweight"), &[c, r / 8], "I32", 4),
                decl_only(&format!("{p}.qzeros"), &[g, r / 8], "I32", 4),
                decl_only(&format!("{p}.scales"), &[g, r], "F16", 2),
            ]
        }
        Method::Fp8 => {
            let sd = if o.hf_fp8 { Dtype::F32 } else { d };
            let scale_name = if o.hf_fp8 { format!("{p}.weight_scale_inv") } else { format!("{p}.weight_scale") };
            let scale_shape: Vec<u64> = match o.fp8_scheme {
                Fp8Scheme::Tensor => vec![],
                Fp8Scheme::Channel => vec![r, 1],
                Fp8Scheme::Block => vec![r.div_ceil(128), c.div_ceil(128)],
            };
            vec![
                decl_only(name, &[r, c], if o.e5m2 { "F8_E5M2" } else { "F8_E4M3" }, 1),
                decl_only(&scale_name, &scale_shape, sd.code(), sd.size() as u64),
            ]
        }
        Method::Nf4 | Method::Fp4 => {
            let kind = if o.method == Method::Fp4 { "fp4" } else { "nf4" };
            let numel = r * c;
            let packed_len = numel.div_ceil(2);
            let absmax_len = numel.div_ceil(o.bnb_block.max(1) as u64);
            let mut out = vec![decl_only(name, &[packed_len, 1], "U8", 1)];
            if o.double_quant {
                let nested_len = absmax_len.div_ceil(256);
                out.push(decl_only(&format!("{name}.absmax"), &[absmax_len], "U8", 1));
                out.push(decl_only(&format!("{name}.quant_map"), &[16], "F32", 4));
                out.push(decl_only(&format!("{name}.nested_absmax"), &[nested_len], "F32", 4));
                out.push(decl_only(&format!("{name}.nested_quant_map"), &[256], "F32", 4));
            } else {
                out.push(decl_only(&format!("{name}.absmax"), &[absmax_len], "F32", 4));
                out.push(decl_only(&format!("{name}.quant_map"), &[16], "F32", 4));
            }
            out.push(decl_only(&format!("{name}.quant_state.bitsandbytes__{kind}"), &[BNB_STATE_PAD as u64], "U8", 1));
            out
        }
        Method::Int8 => vec![
            decl_only(name, &[r, c], "I8", 1),
            decl_only(&format!("{p}.SCB"), &[r], "F32", 4),
        ],
        Method::PackQuantized => {
            let g = if o.group == 0 { cols } else { o.group };
            let per = (32 / o.bits) as u64;
            vec![
                decl_only(&format!("{p}.weight_packed"), &[r, c / per], "I32", 4),
                decl_only(&format!("{p}.weight_scale"), &[r, (cols / g) as u64], dc, ds),
                decl_only(&format!("{p}.weight_shape"), &[2], "I64", 8),
            ]
        }
        Method::SmoothQuant => vec![
            decl_only(name, &[r, c], "I8", 1),
            decl_only(&format!("{p}.weight_scale"), &[r, 1], dc, ds),
        ],
        Method::Exl2 => {
            let qp = o.exl2_plan.get(name).cloned().unwrap_or_else(|| {
                let (slot, mlp) = super::exl2::module_of(name).map(|m| (m.1, m.2)).unwrap_or((0, false));
                super::exl2::fixed_option(o.bpw, cols, rows, slot, mlp)
            });
            let bg = qp.groups(cols);
            let mut g_count = 0u64;
            let mut out_row = 0u64;
            let mut b = 0usize;
            for (bi, &bits) in qp.bits.iter().enumerate() {
                for _ in 0..bg[bi] {
                    let a = b;
                    b = (a + qp.group[bi]).min(cols);
                    if a >= b {
                        break;
                    }
                    g_count += 1;
                    out_row += ((b - a) * bits as usize).div_ceil(32) as u64;
                }
            }
            vec![
                decl_only(&format!("{p}.q_invperm"), &[c], "I32", 4),
                decl_only(&format!("{p}.q_scale_max"), &[g_count], "F16", 2),
                decl_only(&format!("{p}.q_groups"), &[2 * g_count], "I16", 2),
                decl_only(&format!("{p}.q_scale"), &[g_count, r / 8], "I32", 4),
                decl_only(&format!("{p}.q_weight"), &[out_row, r], "I32", 4),
            ]
        }
        Method::Quip => vec![
            decl_only(&format!("{p}.Qidxs"), &[r, c / 32], "I64", 8),
            decl_only(&format!("{p}.codebook_id"), &[], "I64", 8),
            decl_only(&format!("{p}.SU"), &[c], "F16", 2),
            decl_only(&format!("{p}.SV"), &[r], "F16", 2),
            decl_only(&format!("{p}.Wscale"), &[], "F32", 4),
        ],
        Method::Hqq => {
            let n_groups = (rows * cols) / o.group;
            let (prow, pdt, pdt_sz) = if o.bits == 3 {
                (n_groups.div_ceil(10), "I32", 4u64)
            } else {
                let parts = (8 / o.bits) as usize;
                (if parts <= 1 { n_groups } else { n_groups / parts }, "U8", 1u64)
            };
            let n = n_groups as u64;
            let compute = format!("torch.{}", dtype_name(d));
            let pack_s = hqq_packing(o.bits);
            let unpack_s = if o.bits == 3 { "torch.int32" } else { "torch.uint8" };
            vec![
                decl_only(&format!("{p}.W_q"), &[prow as u64, o.group as u64], pdt, pdt_sz),
                decl_only(&format!("{p}.nbits"), &[], "I32", 4),
                decl_only(&format!("{p}.group_size"), &[], "I32", 4),
                decl_only(&format!("{p}.shape"), &[2], "I64", 8),
                decl_only(&format!("{p}.scale"), &[n, 1], dc, ds),
                decl_only(&format!("{p}.zero"), &[n, 1], dc, ds),
                decl_only(&format!("{p}.axis"), &[], "I32", 4),
                decl_only(&format!("{p}.packing"), &[pack_s.len() as u64], "U8", 1),
                decl_only(&format!("{p}.unpack_view_dtype"), &[unpack_s.len() as u64], "U8", 1),
                decl_only(&format!("{p}.view_as_float"), &[], "U8", 1),
                decl_only(&format!("{p}.quant_scale"), &[], "U8", 1),
                decl_only(&format!("{p}.quant_zero"), &[], "U8", 1),
                decl_only(&format!("{p}.compute_dtype"), &[compute.len() as u64], "U8", 1),
                decl_only(&format!("{p}.offload_meta"), &[], "U8", 1),
                decl_only(&format!("{p}.encoded_state_dict"), &[], "U8", 1),
                decl_only(&format!("{p}.stores_quant_config"), &[], "U8", 1),
                decl_only(&format!("{p}.channel_wise"), &[], "U8", 1),
                decl_only(&format!("{p}.optimize"), &[], "U8", 1),
                decl_only(&format!("{p}.round_zero"), &[], "U8", 1),
            ]
        }
    }
}

/// Quantise one matrix into its stored tensors; returns them and the dequantised error stats.
#[allow(clippy::too_many_arguments)]
fn encode_matrix(name: &str, w: &[f32], rows: usize, cols: usize, d: Dtype, o: &HqOptions, h: Option<&[f32]>, exl2_prep: Option<&super::exl2::Prepared>) -> Result<Out> {
    let p = name.trim_end_matches(".weight");
    let (r, c) = (rows as u64, cols as u64);
    Ok(match o.method {
        Method::Gptq | Method::Rtn => {
            let q = gptq(w, rows, cols, if o.method == Method::Gptq { h } else { None }, o.bits, o.group, o.sym, o.act_order, o.damp)?;
            let (qw, qz, sc, gi) = pack_gptq(&q, o.bits);
            let b = o.bits as u64;
            vec![
                raw(&format!("{p}.qweight"), &[c * b / 32, r], "I32", qw),
                raw(&format!("{p}.qzeros"), &[q.groups as u64, r * b / 32], "I32", qz),
                raw(&format!("{p}.scales"), &[q.groups as u64, r], "F16", sc),
                raw(&format!("{p}.g_idx"), &[c], "I32", gi),
            ]
        }
        Method::Awq => {
            let q = awq_codes(w, rows, cols, o.group);
            let (qw, qz, sc) = pack_awq(&q);
            vec![
                raw(&format!("{p}.qweight"), &[c, r / 8], "I32", qw),
                raw(&format!("{p}.qzeros"), &[q.groups as u64, r / 8], "I32", qz),
                raw(&format!("{p}.scales"), &[q.groups as u64, r], "F16", sc),
            ]
        }
        Method::Fp8 => {
            let sd = if o.hf_fp8 { Dtype::F32 } else { d };
            let f = fp8(w, rows, cols, o.fp8_scheme, o.e5m2, sd);
            let scale_name = if o.hf_fp8 { format!("{p}.weight_scale_inv") } else { format!("{p}.weight_scale") };
            vec![raw(name, &[r, c], if o.e5m2 { "F8_E5M2" } else { "F8_E4M3" }, f.data), floats(&scale_name, &f.scale_shape, sd, &f.scales)]
        }
        Method::Nf4 | Method::Fp4 => {
            use modeldive_core::readers::hfquant::{FP4, NF4};
            let fp4 = o.method == Method::Fp4;
            let (packed, absmax) = bnb4(w, o.bnb_block, fp4);
            let kind = if fp4 { "fp4" } else { "nf4" };
            let mut state = obj! { "quant_type" => kind, "blocksize" => o.bnb_block as i64, "dtype" => dtype_name(d), "shape" => Json::Array(vec![Json::Int(r as i64), Json::Int(c as i64)]) };
            let mut out = vec![raw(name, &[packed.len() as u64, 1], "U8", packed)];
            if o.double_quant {
                let (codes, nested, offset) = bnb_double(&absmax);
                state.insert("nested_blocksize", 256);
                state.insert("nested_dtype", "float32");
                state.insert("nested_offset", offset as f64);
                let map: Vec<f32> = modeldive_core::readers::hfquant::DYNAMIC_MAP.iter().map(|b| f32::from_bits(*b)).collect();
                out.push(raw(&format!("{name}.absmax"), &[codes.len() as u64], "U8", codes));
                out.push(floats(&format!("{name}.quant_map"), &[16], Dtype::F32, if fp4 { &FP4 } else { &NF4 }));
                out.push(floats(&format!("{name}.nested_absmax"), &[nested.len() as u64], Dtype::F32, &nested));
                out.push(floats(&format!("{name}.nested_quant_map"), &[256], Dtype::F32, &map));
            } else {
                out.push(floats(&format!("{name}.absmax"), &[absmax.len() as u64], Dtype::F32, &absmax));
                out.push(floats(&format!("{name}.quant_map"), &[16], Dtype::F32, if fp4 { &FP4 } else { &NF4 }));
            }
            let mut js = state.to_compact().into_bytes();
            if js.len() < BNB_STATE_PAD {
                js.resize(BNB_STATE_PAD, b' ');
            }
            out.push(raw(&format!("{name}.quant_state.bitsandbytes__{kind}"), &[js.len() as u64], "U8", js));
            out
        }
        Method::Int8 => {
            let (q, scb) = int8_rows(w, rows, cols);
            vec![raw(name, &[r, c], "I8", q), floats(&format!("{p}.SCB"), &[r], Dtype::F32, &scb)]
        }
        Method::PackQuantized => {
            let g = if o.group == 0 { cols } else { o.group };
            let (q, scale) = int_sym(w, g, o.bits, d);
            let per = 32 / o.bits as usize;
            let off = 1i32 << (o.bits - 1);
            let mut packed = Vec::with_capacity(rows * cols / per * 4);
            for row in q.chunks_exact(cols) {
                for wds in row.chunks_exact(per) {
                    let word = wds.iter().enumerate().fold(0u32, |a, (k, &v)| a | (((v as i8 as i32 + off) as u32) << (k as u32 * o.bits)));
                    packed.extend(word.to_le_bytes());
                }
            }
            let shape: Vec<u8> = [r as i64, c as i64].iter().flat_map(|v| v.to_le_bytes()).collect();
            vec![
                raw(&format!("{p}.weight_packed"), &[r, c / per as u64], "I32", packed),
                floats(&format!("{p}.weight_scale"), &[r, (cols / g) as u64], d, &scale),
                raw(&format!("{p}.weight_shape"), &[2], "I64", shape),
            ]
        }
        Method::SmoothQuant => {
            let (q, scale) = int8_channel(w, cols, d);
            vec![raw(name, &[r, c], "I8", q), floats(&format!("{p}.weight_scale"), &[r, 1], d, &scale)]
        }
        Method::Exl2 => {
            let qp = o.exl2_plan.get(name).cloned().unwrap_or_else(|| {
                let (slot, mlp) = super::exl2::module_of(name).map(|m| (m.1, m.2)).unwrap_or((0, false));
                super::exl2::fixed_option(o.bpw, cols, rows, slot, mlp)
            });
            let owned;
            let prep = match exl2_prep {
                Some(pr) => pr,
                None => {
                    owned = super::exl2::prepare(w, rows, cols, h)?;
                    &owned
                }
            };
            let m = super::exl2::quantize(prep, &qp);
            super::exl2::pack(prep, &m)?.into_iter().map(|(k, shape, dt, b)| raw(&format!("{p}.{k}"), &shape, dt, b)).collect()
        }
        Method::Quip => {
            let seed = name.bytes().fold(o.seed ^ 0xC0DE, |a, b| a.wrapping_mul(0x100000001B3).wrapping_add(b as u64));
            let su = super::quip::signs(cols, seed);
            let sv = super::quip::signs(rows, seed ^ 0xABCD);
            let q = super::quip::quantize(w, rows, cols, h, &su, &sv, o.tune_iters, o.sigma_reg as f32)?;
            let packed = modeldive_core::quip::pack_idxs(&q.idx, rows, cols / 8);
            let f16v = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|&v| f16_bits(v).to_le_bytes()).collect() };
            vec![
                raw(&format!("{p}.Qidxs"), &[r, c / 32], "I64", packed.iter().flat_map(|v| v.to_le_bytes()).collect()),
                raw(&format!("{p}.codebook_id"), &[], "I64", 7i64.to_le_bytes().to_vec()),
                raw(&format!("{p}.SU"), &[c], "F16", f16v(&q.su)),
                raw(&format!("{p}.SV"), &[r], "F16", f16v(&q.sv)),
                raw(&format!("{p}.Wscale"), &[], "F32", 1f32.to_le_bytes().to_vec()),
            ]
        }
        Method::Hqq => {
            let q = hqq(w, o.bits, o.group);
            let (packed, prow, pdt) = pack_hqq(&q.codes, q.codes.len() / o.group, o.group, o.bits);
            let n = q.scale.len() as u64;
            let s = |v: &str| v.bytes().collect::<Vec<u8>>();
            let text = |k: &str, v: &str| raw(&format!("{p}.{k}"), &[v.len() as u64], "U8", s(v));
            let byte = |k: &str, v: u8| raw(&format!("{p}.{k}"), &[], "U8", vec![v]);
            let int = |k: &str, v: i32| raw(&format!("{p}.{k}"), &[], "I32", v.to_le_bytes().to_vec());
            let shape: Vec<u8> = [r as i64, c as i64].iter().flat_map(|v| v.to_le_bytes()).collect();
            let compute = format!("torch.{}", dtype_name(d));
            // Keys in hqq's `HQQLinear.state_dict` order (bias stays a tensor of its own).
            vec![
                raw(&format!("{p}.W_q"), &[prow as u64, o.group as u64], pdt, packed),
                int("nbits", o.bits as i32),
                int("group_size", o.group as i32),
                raw(&format!("{p}.shape"), &[2], "I64", shape),
                floats(&format!("{p}.scale"), &[n, 1], d, &q.scale),
                floats(&format!("{p}.zero"), &[n, 1], d, &q.zero),
                int("axis", 1),
                text("packing", hqq_packing(o.bits)),
                text("unpack_view_dtype", if o.bits == 3 { "torch.int32" } else { "torch.uint8" }),
                byte("view_as_float", 0),
                byte("quant_scale", 0),
                byte("quant_zero", 0),
                text("compute_dtype", &compute),
                byte("offload_meta", 0),
                byte("encoded_state_dict", 1),
                byte("stores_quant_config", 1),
                byte("channel_wise", 1),
                byte("optimize", 1),
                byte("round_zero", (o.bits == 4) as u8),
            ]
        }
    })
}

/// AWQ scale folding for one layer: which linears share an input and what precedes them.
struct AwqGroup {
    linears: Vec<String>,
    /// A norm weight (and bias) or a previous linear whose output rows are divided by s.
    prev: Option<String>,
}

/// Extracts the layer prefix (e.g. `model.layers.0`, `transformer.h.0`, `transformer.blocks.0`)
/// regardless of nesting depth inside MoE expert modules.
fn layer_prefix(name: &str) -> String {
    let parts: Vec<&str> = name.split('.').collect();
    if let Some(i) = parts.iter().position(|p| p.parse::<usize>().is_ok()) {
        return parts[..=i].join(".");
    }
    let base = name.rsplit_once('.').map(|x| x.0).unwrap_or(name);
    let parent = base.rsplit_once('.').map(|x| x.0).unwrap_or("");
    parent.rsplit_once('.').map(|x| x.0).unwrap_or("").to_string()
}

fn awq_groups(names: &[String], all: &HashMap<String, Vec<u64>>) -> Vec<AwqGroup> {
    let mut out = Vec::new();
    let mut done = HashSet::new();
    for n in names {
        if done.contains(n) {
            continue;
        }
        let key = input_key(n);
        let members: Vec<String> = names.iter().filter(|m| input_key(m) == key).cloned().collect();
        members.iter().for_each(|m| {
            done.insert(m.clone());
        });
        let layer = layer_prefix(n);
        let find_any = |cands: &[String]| -> Option<String> { cands.iter().find(|c| all.contains_key(*c)).cloned() };
        let prev = if key.contains("q_proj.") || key.contains("qkv_proj.") || key.contains("c_attn.") || key.contains("query_key_value.") || key.contains(".query.") {
            // Attention input projections: Llama/Qwen/Mistral/Gemma/Phi-3 (`input_layernorm`),
            // GPT-2/Falcon (`ln_1`/`ln_attn`), OPT/RoBERTa (`self_attn_layer_norm`), Phi-2 (`input_layernorm`).
            find_any(&[
                format!("{layer}.input_layernorm.weight"),
                format!("{layer}.ln_1.weight"),
                format!("{layer}.ln_attn.weight"),
                format!("{layer}.self_attn_layer_norm.weight"),
            ])
        } else if key.contains("gate_proj.")
            || key.contains("gate_up_proj.")
            || key.contains(".w1.")
            || key.contains(".fc1.")
            || key.contains(".c_fc.")
            || key.contains("dense_h_to_4h.")
        {
            // MLP / MoE expert input projections: Gemma 2/3 (`pre_feedforward_layernorm`),
            // Llama/Qwen/Mistral/Mixtral/Phi-3 (`post_attention_layernorm`), GPT-2 (`ln_2`),
            // Falcon (`ln_mlp` or `input_layernorm` for parallel blocks), OPT (`final_layer_norm`).
            find_any(&[
                format!("{layer}.pre_feedforward_layernorm.weight"),
                format!("{layer}.post_attention_layernorm.weight"),
                format!("{layer}.ln_2.weight"),
                format!("{layer}.ln_mlp.weight"),
                format!("{layer}.final_layer_norm.weight"),
                format!("{layer}.input_layernorm.weight"),
            ])
        } else if n.contains("down_proj.") {
            let up = n.replace("down_proj.", "up_proj.");
            let gate_up = n.replace("down_proj.", "gate_up_proj.");
            match (all.get(&up), all.get(&gate_up), all.get(n)) {
                (Some(us), _, Some(ds)) if us.len() == 2 && ds.len() == 2 && us[0] == ds[1] => Some(up),
                (_, Some(gus), Some(ds)) if gus.len() == 2 && ds.len() == 2 && gus[0] == 2 * ds[1] => Some(gate_up),
                _ => None,
            }
        } else if n.contains(".w2.") {
            let w3 = n.replace(".w2.", ".w3.");
            match (all.get(&w3), all.get(n)) {
                (Some(ws), Some(ds)) if ws.len() == 2 && ds.len() == 2 && ws[0] == ds[1] => Some(w3),
                _ => None,
            }
        } else if n.contains("o_proj.") {
            // Only when v_proj's output dimension matches o_proj's input dimension (`vs[0] == os[1]`),
            // allowing non-square o_proj (e.g. Gemma 2/3, Qwen3) while still rejecting GQA sharing.
            let v = n.replace("o_proj.", "v_proj.");
            match (all.get(&v), all.get(n)) {
                (Some(vs), Some(os)) if vs.len() == 2 && os.len() == 2 && vs[0] == os[1] => Some(v),
                _ => None,
            }
        } else {
            None
        };
        out.push(AwqGroup { linears: members, prev });
    }
    out
}

/// Quantise `src` into a Hugging Face quantised folder at `out_dir`, streaming tensor-by-tensor
/// in two passes into sharded `<= 4.5 GB` safetensors (zero whole-model RAM accumulation).
pub fn write(src: &Path, out_dir: &Path, o: &HqOptions, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    o.check()?;
    if out_dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf")) {
        bail!("The output is a folder (config.json + model.safetensors); give a folder path");
    }
    let source = crate::gguf::open(src)?;
    if modeldive_core::readers::hfquant::is_hf_quant(source.as_ref()) || modeldive_core::readers::mlx::is_mlx(source.as_ref()) {
        // Quantising an already quantised model works from its dequantised values; say so.
    }
    let src_config = source.config();
    let is_gemma = src_config.get("model_type").and_then(Json::as_str).is_some_and(|m| m.starts_with("gemma"));
    let mut picks = plan_picks(source.as_ref(), o);
    let mut shapes: HashMap<String, Vec<u64>> = picks.iter().map(|p| (p.name.clone(), p.shape.clone())).collect();
    let qnames: Vec<String> = picks.iter().filter(|p| p.quant).map(|p| p.name.clone()).collect();
    if qnames.is_empty() {
        bail!("No weight matrix of this model fits {} (shapes, group size or the skip list rule them all out)", o.method.name());
    }
    let model_dtype = picks.iter().find(|p| p.quant).map(|p| p.dtype).unwrap_or(Dtype::BF16);
    // Streaming Hadamard rotation plan (`O(n)` RAM, zero weight copy!).
    let rotation: Option<RotationPlan> = if o.rotate {
        Some(RotationPlan::plan(&shapes, &src_config, o.seed)?)
    } else {
        None
    };
    let untied = rotation.as_ref().is_some_and(|r| r.untied);
    if untied {
        let e = &shapes["model.embed_tokens.weight"];
        picks.push(Pick { name: "lm_head.weight".into(), shape: e.clone(), dtype: model_dtype, quant: false });
    }
    let shapes: HashMap<String, Vec<u64>> = {
        shapes.extend(picks.iter().map(|p| (p.name.clone(), p.shape.clone())));
        shapes
    };
    let read_raw = |n: &str| -> Result<Vec<f32>> {
        let numel: u64 = shapes.get(n).map(|s| s.iter().product()).unwrap_or(0);
        source.read_range(n, 0, numel)
    };
    let read_eff = |n: &str| -> Result<Vec<f32>> {
        match &rotation {
            Some(rot) => rot.read_rotated(n, &shapes, &read_raw),
            None => read_raw(n),
        }
    };
    // Calibration: only for methods that use it, and only where the engine runs the model on text.
    let mut calibration = "none".to_string();
    let mut model = if o.method.calibrated() {
        match crate::model::Model::load(source.as_ref(), &|_, _| {}) {
            Ok(m) => Some(m),
            Err(e) => {
                calibration = format!("none ({}; quantised without activations, i.e. round-to-nearest with {}'s layout; give images= or audio= to calibrate vision / speech models)", e.0.lines().next().unwrap_or(""), o.method.name());
                None
            }
        }
    } else {
        None
    };
    let media = if model.is_none() && o.method.calibrated() && (!o.images.is_empty() || !o.audio.is_empty()) {
        let folder = source.folder();
        if !o.images.is_empty() {
            let files = media_files(&o.images, &["jpg", "jpeg", "png", "bmp", "webp"]);
            if files.is_empty() {
                bail!("No pictures found in images=");
            }
            let v = crate::vit::open(&folder).map_err(|e| Error::new(format!("Image calibration needs a ViT-family classifier the engine runs: {}", e.0)))?;
            calibration = format!("{} pictures", files.len());
            Some(Media::Vision(Box::new(v), files))
        } else {
            let files = media_files(&o.audio, &["wav", "flac", "mp3", "ogg"]);
            if files.is_empty() {
                bail!("No recordings found in audio=");
            }
            let sp = crate::speech::open(&folder).map_err(|e| Error::new(format!("Audio calibration needs a wav2vec 2.0 / HuBERT / WavLM model: {}", e.0)))?;
            calibration = format!("{} recordings", files.len());
            Some(Media::Speech(Box::new(sp), files))
        }
    } else {
        None
    };
    let mut cal_tokens = 0usize;
    let ids = match &model {
        Some(_) => {
            let tok = crate::gguf::tokenizer(source.as_ref())?;
            let text = o.text.clone().unwrap_or_else(|| super::ops::CALIBRATION.to_string());
            let ids = tok.encode(&text);
            cal_tokens = (ids.len() / o.chunk.max(1)).clamp(1, o.chunks.max(1)) * o.chunk;
            calibration = format!("{} tokens ({} chunks of {})", (ids.len()).min(o.chunk * o.chunks), (ids.len() / o.chunk.max(1)).clamp(1, o.chunks.max(1)), o.chunk);
            ids
        }
        None => Vec::new(),
    };
    // Layers in passes, so the statistics held at once stay under the budget.
    let stat_bytes = |n: &String| -> u64 {
        let c = shapes[n][1];
        if matches!(o.method, Method::Gptq | Method::Exl2 | Method::Quip) {
            c * c * 4
        } else if o.method == Method::SmoothQuant {
            c * 4
        } else {
            c * (o.chunk * o.chunks) as u64 * 4
        }
    };
    let mut passes: Vec<Vec<String>> = Vec::new();
    {
        let mut by_layer: Vec<(Option<usize>, Vec<String>)> = Vec::new();
        for n in &qnames {
            let l = layer_of(n);
            match by_layer.iter_mut().find(|(k, _)| *k == l) {
                Some((_, v)) => v.push(n.clone()),
                None => by_layer.push((l, vec![n.clone()])),
            }
        }
        let mut cur: Vec<String> = Vec::new();
        let mut cur_bytes = 0u64;
        let sequential = o.sequential && model.is_some() && matches!(o.method, Method::Gptq | Method::Awq);
        for (_, names) in by_layer {
            if sequential {
                if !cur.is_empty() {
                    passes.push(std::mem::take(&mut cur));
                }
                if o.true_sequential && o.method != Method::Awq {
                    // Module order inside the layer: attention inputs, attention output, MLP inputs, MLP output.
                    let rank = |n: &str| ["q_proj", "o_proj", "gate_proj", "down_proj"].iter().position(|k| input_key(n).contains(k)).unwrap_or(4);
                    let mut groups: Vec<(usize, Vec<String>)> = Vec::new();
                    for n in names {
                        let r = rank(&n);
                        match groups.iter_mut().find(|(k, _)| *k == r) {
                            Some((_, v)) => v.push(n),
                            None => groups.push((r, vec![n])),
                        }
                    }
                    groups.sort_by_key(|g| g.0);
                    passes.extend(groups.into_iter().map(|g| g.1));
                } else {
                    passes.push(names);
                }
                continue;
            }
            let b: u64 = names.iter().filter(|n| input_key(n) == **n).map(stat_bytes).sum();
            if !cur.is_empty() && cur_bytes + b > o.stats_budget {
                passes.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
            cur.extend(names);
            cur_bytes += b;
        }
        if !cur.is_empty() {
            passes.push(cur);
        }
    }
    let mut o_plan = o.clone();
    let mut exl2_report = Json::Null;
    let mut exl2_cached: HashMap<String, super::exl2::Prepared> = HashMap::new();
    if o.method == Method::Exl2 {
        let (rep, cached) = exl2_measure(
            &mut o_plan,
            out_dir,
            &passes,
            &qnames,
            &shapes,
            &read_eff,
            &|pass| match &model {
                Some(m) => collect(m, &ids, o, &pass.iter().cloned().collect(), &|_, _| {}, 0.0, 0.0),
                None => Ok(HashMap::new()),
            },
            progress,
        )?;
        exl2_report = rep;
        exl2_cached = cached;
    }
    let o = &o_plan;

    // Pass 1: Plan deterministic emission order & safetensors shard layout (`<= 4.5 GB` per shard).
    // Attach each layer's unquantised tensors (norms, biases) to the last pass touching that layer
    // so AWQ/SmoothQuant folding finishes before they stream out; global tensors stream at the end.
    let mut last_pass_for_layer: HashMap<usize, usize> = HashMap::new();
    for (pi, pass) in passes.iter().enumerate() {
        for n in pass {
            if let Some(l) = layer_of(n) {
                last_pass_for_layer.insert(l, pi);
            }
        }
    }
    let mut flush_after_pass: Vec<Vec<usize>> = vec![Vec::new(); passes.len()];
    let mut trailing_unquant: Vec<usize> = Vec::new();
    for (idx, p) in picks.iter().enumerate() {
        if p.quant {
            continue;
        }
        if let Some(pi) = layer_of(&p.name).and_then(|l| last_pass_for_layer.get(&l).copied()) {
            flush_after_pass[pi].push(idx);
        } else {
            trailing_unquant.push(idx);
        }
    }
    // Pre-compute each pass's exact quantisation emission order so Pass 1 decls and Pass 2 writes match 1-to-1.
    let pass_orders: Vec<Vec<String>> = passes
        .iter()
        .map(|pass| {
            if matches!(o.method, Method::Awq | Method::SmoothQuant) {
                awq_groups(pass, &shapes).into_iter().flat_map(|g| g.linears).collect()
            } else {
                pass.clone()
            }
        })
        .collect();
    let mut decl_groups: Vec<Vec<Decl>> = Vec::new();
    for (pi, order_names) in pass_orders.iter().enumerate() {
        for n in order_names {
            let (rows, cols) = (shapes[n][0] as usize, shapes[n][1] as usize);
            decl_groups.push(plan_decls_for_matrix(n, rows, cols, model_dtype, o));
        }
        for &idx in &flush_after_pass[pi] {
            let p = &picks[idx];
            decl_groups.push(vec![Decl::new(&p.name, &p.shape, p.dtype)]);
        }
    }
    for &idx in &trailing_unquant {
        let p = &picks[idx];
        decl_groups.push(vec![Decl::new(&p.name, &p.shape, p.dtype)]);
    }
    std::fs::create_dir_all(out_dir)?;
    let mut writer = ShardedStWriter::create(out_dir, Some(&out_dir.join("model.safetensors")), decl_groups, vec![("format".into(), "pt".into())], MAX_SHARD_BYTES)?;

    // Pass 2: Stream each pass's quantised & layer-local unquantised tensors directly to disk.
    let n_passes = passes.len().max(1) as f64;
    let total_q: u64 = qnames.iter().map(|n| shapes[n].iter().product::<u64>()).sum();
    let mut done_q = 0u64;
    // Only holds layer-local AWQ/SmoothQuant modified tensors for the CURRENT pass (flushed & dropped right after).
    let mut changed: HashMap<String, Vec<f32>> = HashMap::new();
    let mut errors: Vec<Json> = Vec::new();
    let mut deq_pass: HashMap<String, Vec<f32>> = HashMap::new();
    let mut seq_updates = 0usize;
    let mut block_groups: Vec<Json> = Vec::new();
    let mut q_written_bytes = 0u64;
    for (pi, pass) in passes.iter().enumerate() {
        let base = 0.9 * pi as f64 / n_passes;
        let span = 0.9 / n_passes;
        let mut stats = match &model {
            Some(m) => collect(m, &ids, o, &pass.iter().cloned().collect(), progress, base, span * 0.3)?,
            None => match &media {
                Some(md) => collect_media(md, o, &pass.iter().cloned().collect(), progress, base, span * 0.3)?,
                None => HashMap::new(),
            },
        };
        if let Some(rot) = &rotation {
            for (k, st) in stats.iter_mut() {
                if let Some(nn) = rot.stat_norm.get(k) {
                    let g = read_raw(nn)?;
                    rot.op.apply_stat(st, &g);
                }
            }
        }
        if o.method == Method::Awq {
            for g in awq_groups(pass, &shapes) {
                modeldive_core::stop::check()?;
                let key = input_key(&g.linears[0]);
                let cols = shapes[&g.linears[0]][1] as usize;
                let mut ws: Vec<Vec<f32>> = g.linears.iter().map(|n| changed.remove(n).map(Ok).unwrap_or_else(|| read_eff(n))).collect::<Result<_>>()?;
                if let Some(st) = stats.get(&key).filter(|s| s.tokens > 0) {
                    let tokens = st.tokens;
                    let mut x = st.x.clone();
                    if let Some(prev) = &g.prev {
                        let rows: Vec<usize> = g.linears.iter().map(|n| shapes[n][0] as usize).collect();
                        let lin: Vec<(&[f32], usize)> = ws.iter().zip(&rows).map(|(w, &r)| (w.as_slice(), r)).collect();
                        let blk = if o.awq_block_loss {
                            let cur = |n: &str| -> Result<Vec<f32>> { changed.get(n).cloned().map(Ok).unwrap_or_else(|| read_eff(n)) };
                            awq_block(&g.linears, &shapes, &cur, &src_config, o.chunk.max(8).min(model.as_ref().map(|m| m.max_positions.max(8)).unwrap_or(usize::MAX)))
                        } else {
                            None
                        };
                        if let Some(b) = &blk {
                            block_groups.push(Json::from(format!("{} ({})", key, match b { AwqBlockKind::Mlp { .. } => "mlp", AwqBlockKind::Attn { .. } => "attention" })));
                        }
                        let s = {
                            let xr = &x;
                            let blk_fn = blk.as_ref().map(|b| move |ws: &[&[f32]]| b.forward(xr, tokens, ws));
                            awq_search_block(&x, tokens, cols, &lin, o.group, blk_fn.as_ref().map(|f| f as AwqBlock))
                        };
                        for w in ws.iter_mut() {
                            w.iter_mut().enumerate().for_each(|(i, v)| *v *= s[i % cols]);
                        }
                        let mut pv = changed.remove(prev).map(Ok).unwrap_or_else(|| read_eff(prev))?;
                        let pshape = &shapes[prev];
                        if pshape.len() == 1 {
                            if is_gemma {
                                pv.iter_mut().zip(&s).for_each(|(v, k)| *v = (1.0 + *v) / k - 1.0);
                            } else {
                                pv.iter_mut().zip(&s).for_each(|(v, k)| *v /= k);
                            }
                            let bias = prev.replace(".weight", ".bias");
                            if shapes.contains_key(&bias) {
                                let mut b = changed.remove(&bias).map(Ok).unwrap_or_else(|| read_eff(&bias))?;
                                b.iter_mut().zip(&s).for_each(|(v, k)| *v /= k);
                                changed.insert(bias, b);
                            }
                        } else {
                            let pc = pshape[1] as usize;
                            let pr = pshape[0] as usize;
                            let off = pr - cols;
                            for r in 0..cols {
                                pv[(off + r) * pc..(off + r + 1) * pc].iter_mut().for_each(|v| *v /= s[r]);
                            }
                            let bias = prev.replace(".weight", ".bias");
                            if shapes.contains_key(&bias) {
                                let mut b = changed.remove(&bias).map(Ok).unwrap_or_else(|| read_eff(&bias))?;
                                b[off..].iter_mut().zip(&s).for_each(|(v, k)| *v /= k);
                                changed.insert(bias, b);
                            }
                        }
                        changed.insert(prev.clone(), pv);
                        x.chunks_mut(cols).for_each(|row| row.iter_mut().zip(&s).for_each(|(v, k)| *v /= k));
                    }
                    for (n, w) in g.linears.iter().zip(ws.iter_mut()) {
                        let lower = n.to_ascii_lowercase();
                        if !["q_", "k_", "query", "key", "wqkv"].iter().any(|k| lower.contains(k)) {
                            awq_clip(w, shapes[n][0] as usize, cols, &x, tokens, o.group);
                        }
                    }
                }
                for (n, w) in g.linears.iter().zip(ws) {
                    changed.insert(n.clone(), w);
                }
            }
        } else if o.method == Method::SmoothQuant {
            for g in awq_groups(pass, &shapes) {
                modeldive_core::stop::check()?;
                let key = input_key(&g.linears[0]);
                let cols = shapes[&g.linears[0]][1] as usize;
                if let (Some(prev), Some(st)) = (g.prev.as_ref().filter(|p| shapes[*p].len() == 1), stats.get(&key).filter(|s| !s.amax.is_empty())) {
                    let mut ws: Vec<Vec<f32>> = g.linears.iter().map(|n| changed.remove(n).map(Ok).unwrap_or_else(|| read_eff(n))).collect::<Result<_>>()?;
                    let s = smooth_scales(&st.amax, &ws.iter().map(|w| w.as_slice()).collect::<Vec<_>>(), cols, o.alpha as f32);
                    let round = |v: f32| round_to(v, model_dtype);
                    for w in ws.iter_mut() {
                        w.iter_mut().enumerate().for_each(|(i, v)| *v = round(*v * s[i % cols]));
                    }
                    let mut pv = changed.remove(prev).map(Ok).unwrap_or_else(|| read_eff(prev))?;
                    if is_gemma {
                        pv.iter_mut().zip(&s).for_each(|(v, k)| *v = round((1.0 + *v) / k - 1.0));
                    } else {
                        pv.iter_mut().zip(&s).for_each(|(v, k)| *v = round(*v / k));
                    }
                    changed.insert(prev.clone(), pv);
                    let bias = prev.replace(".weight", ".bias");
                    if shapes.contains_key(&bias) {
                        let mut b = changed.remove(&bias).map(Ok).unwrap_or_else(|| read_eff(&bias))?;
                        b.iter_mut().zip(&s).for_each(|(v, k)| *v = round(*v / k));
                        changed.insert(bias, b);
                    }
                    for (n, w) in g.linears.iter().zip(ws) {
                        changed.insert(n.clone(), w);
                    }
                }
            }
        }
        // Encode and immediately stream each quantised matrix to disk (zero whole-model HashMap!).
        for n in &pass_orders[pi] {
            modeldive_core::stop::check()?;
            let (rows, cols) = (shapes[n][0] as usize, shapes[n][1] as usize);
            let w = changed.remove(n).map(Ok).unwrap_or_else(|| read_eff(n))?;
            let h = stats.get(&input_key(n)).filter(|s| !s.h.is_empty()).map(|s| s.h.as_slice());
            let prep = exl2_cached.remove(n);
            let enc = encode_matrix(n, &w, rows, cols, model_dtype, o, h, prep.as_ref())?;
            let deq = dequant_out(n, &enc, rows, cols);
            let err = rel_err(&w, &deq);
            errors.push(obj! { "name" => n.as_str(), "rel_err" => err });
            done_q += (rows * cols) as u64;
            progress(base + span * (0.3 + 0.7 * done_q as f64 / total_q.max(1) as f64 * n_passes / (pi as f64 + 1.0)).min(span), &format!("{} {n} · error {:.4}", o.method.name(), err));
            if o.sequential {
                deq_pass.insert(n.clone(), deq);
            }
            for (_, b) in enc {
                q_written_bytes += b.len() as u64;
                writer.tensor(&b)?;
            }
        }
        if let (true, Some(m)) = (o.sequential, model.as_mut()) {
            let norms: HashMap<String, Vec<f32>> = changed.iter().filter(|(k, _)| k.contains("norm") || k.contains("ln_")).map(|(k, v)| (k.clone(), v.clone())).collect();
            seq_updates += m.replace_weights(&|name| deq_pass.get(name).cloned().or_else(|| norms.get(name).cloned()));
            deq_pass.clear();
        }
        // Immediately stream layer-local unquantised tensors (norms, biases) and drop them from `changed`.
        for &idx in &flush_after_pass[pi] {
            modeldive_core::stop::check()?;
            let p = &picks[idx];
            let x = match changed.remove(&p.name) {
                Some(v) => v,
                None => read_eff(&p.name)?,
            };
            let mut b = Vec::with_capacity(x.len() * p.dtype.size());
            p.dtype.encode(&x, &mut b);
            writer.tensor(&b)?;
        }
    }
    drop(model);
    // Stream trailing global unquantised tensors (embeddings, final norm, lm_head).
    for (i, &idx) in trailing_unquant.iter().enumerate() {
        modeldive_core::stop::check()?;
        let p = &picks[idx];
        progress(0.9 + 0.1 * i as f64 / trailing_unquant.len().max(1) as f64, &format!("writing {}", p.name));
        let x = match changed.remove(&p.name) {
            Some(v) => v,
            None => read_eff(&p.name)?,
        };
        let mut b = Vec::with_capacity(x.len() * p.dtype.size());
        p.dtype.encode(&x, &mut b);
        writer.tensor(&b)?;
    }
    let (written, files) = writer.finish()?;
    let src_dir = source.folder();
    super::tools::copy_sidecars(&src_dir, out_dir);
    let mut config = match std::fs::read_to_string(src_dir.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()) {
        Some(c) => c,
        None => src_config,
    };
    let mut kept: Vec<String> = picks.iter().filter(|p| !p.quant && p.shape.len() == 2 && p.name.ends_with(".weight")).map(|p| p.name.trim_end_matches(".weight").to_string()).collect();
    if !kept.iter().any(|k| k == "lm_head") {
        kept.push("lm_head".into());
    }
    config.remove("quantization");
    config.remove("modeldive_interleaved_rope");
    if untied {
        config.insert("tie_word_embeddings", false);
    }
    config.insert("quantization_config", quant_config(o, model_dtype, &kept));
    if config.get("torch_dtype").is_none() && config.get("dtype").is_none() {
        config.insert("torch_dtype", dtype_name(model_dtype));
    }
    modeldive_core::map::atomic_write(&out_dir.join("config.json"), config.to_pretty().as_bytes())?;
    let qbytes: u64 = picks.iter().filter(|p| p.quant).map(|p| p.shape.iter().product::<u64>()).sum();
    let mean_err = errors.iter().filter_map(|e| e.get("rel_err").and_then(Json::as_f64)).sum::<f64>() / errors.len().max(1) as f64;
    let qstored = q_written_bytes;
    // A Hessian X·Xᵀ from fewer tokens than input columns is rank deficient: GPTQ then fits the
    // calibration text instead of the model (the part-B2 sequential row used 2.6 k tokens).
    let widest = qnames.iter().map(|n| shapes[n][1] as usize).max().unwrap_or(0);
    let cal_warning = if matches!(o.method, Method::Gptq | Method::Exl2 | Method::Quip) && cal_tokens > 0 && cal_tokens < widest {
        format!("{cal_tokens} calibration tokens for inputs up to {widest} wide: the Hessian is rank deficient; give at least {widest} tokens (text_file= with more text)")
    } else {
        String::new()
    };
    progress(1.0, "done");
    Ok(obj! {
        "format" => format_name(o),
        "method" => o.method.name(),
        "output" => out_dir.to_string_lossy().to_string(),
        "files" => Json::Array(files.into_iter().map(Json::Str).collect()),
        "bytes" => written as i64,
        "in_bytes" => source.tensors().iter().map(|t| t.nbytes).sum::<u64>() as i64,
        "quantised" => qnames.len() as i64,
        "bits_per_weight" => qstored as f64 * 8.0 / qbytes.max(1) as f64,
        "calibration" => calibration,
        "rotation" => if o.rotate { "hadamard" } else { "none" },
        "sequential" => o.sequential && o.method.calibrated(),
        "true_sequential" => o.true_sequential && o.method.calibrated(),
        "sequential_updates" => seq_updates as i64,
        "calibration_warning" => cal_warning,
        "exl2" => exl2_report,
        "awq_block_loss" => Json::Array(block_groups),
        "passes" => passes.len() as i64,
        "mean_rel_err" => mean_err,
        "tensors" => Json::Array(errors),
        "seconds" => started.elapsed().as_secs_f64(),
    })
}

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

/// Dequantise freshly encoded tensors the way the reader does (a check of the layout, and the
/// error shown live).
fn dequant_out(name: &str, enc: &Out, rows: usize, cols: usize) -> Vec<f32> {
    use modeldive_core::readers::hfquant as hq;
    let get = |suffix: &str| enc.iter().find(|(d, _)| d.name.ends_with(suffix)).map(|(d, b)| (d, b.as_slice()));
    let f16s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]]))).collect() };
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let decode_floats = |d: &Decl, b: &[u8]| -> Vec<f32> {
        match d.dtype.as_str() {
            "F16" => f16s(b),
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            _ => f32s(b),
        }
    };
    if let (Some((qd, qw)), Some((_, qz)), Some((_, sc))) = (get(".qweight"), get(".qzeros"), get(".scales")) {
        let gi = get(".g_idx").map(|(_, b)| b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<i32>>());
        if gi.is_some() {
            let bits = (qd.shape[0] * 32 / cols as u64) as u32;
            return hq::decode_gptq(qw, qz, &f16s(sc), gi.as_deref(), rows, cols, bits, false);
        }
        return hq::decode_awq(qw, qz, &f16s(sc), rows, cols, 4);
    }
    if let (Some((_, qw)), Some((_, qs)), Some((_, qm)), Some((_, qg)), Some((_, ip))) = (get(".q_weight"), get(".q_scale"), get(".q_scale_max"), get(".q_groups"), get(".q_invperm")) {
        let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        let qg: Vec<i32> = qg.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as i32).collect();
        let ip: Vec<i32> = words(ip).into_iter().map(|v| v as i32).collect();
        return hq::decode_exl2(&words(qw), &words(qs), &f16s(qm), &qg, &ip, rows, cols);
    }
    if let (Some((_, qi)), Some((_, su)), Some((_, sv))) = (get(".Qidxs"), get(".SU"), get(".SV")) {
        let words: Vec<u64> = qi.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let idx = modeldive_core::quip::unpack_idxs(&words, rows, cols / 8);
        return modeldive_core::quip::dequantize(&idx, &f16s(su), &f16s(sv), rows, cols);
    }
    if let Some((qd, wq)) = get(".W_q") {
        let (sd, sb) = get(".scale").unwrap();
        let (_, zb) = get(".zero").unwrap();
        let bits = get(".nbits").map(|(_, b)| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32).unwrap_or(4);
        let round = hq::Round::of(&sd.dtype);
        return hq::decode_hqq(wq, qd.shape[0] as usize, qd.shape[1] as usize, bits, &decode_floats(sd, sb), &decode_floats(sd, zb), rows, cols, 1, round);
    }
    if let Some((ad, absmax)) = get(".absmax") {
        let (_, map) = get(".quant_map").unwrap();
        let (_, packed) = enc.iter().find(|(d, _)| d.name == name).map(|(d, b)| (d, b.as_slice())).unwrap();
        let am: Vec<f32> = if ad.dtype == "U8" {
            let (_, na) = get(".nested_absmax").unwrap();
            let na = f32s(na);
            let off = get("bitsandbytes__nf4").or_else(|| get("bitsandbytes__fp4")).and_then(|(_, b)| Json::parse(std::str::from_utf8(b).ok()?).ok()).and_then(|j| j.get("nested_offset").and_then(Json::as_f64)).unwrap_or(0.0) as f32;
            absmax.iter().enumerate().map(|(i, &c)| f32::from_bits(hq::DYNAMIC_MAP[c as usize]) * na[i / 256] + off).collect()
        } else {
            f32s(absmax)
        };
        let block = (rows * cols) / am.len().max(1);
        return hq::decode_bnb4(packed, &am, &f32s(map), block, rows * cols);
    }
    if let Some((_, scb)) = get(".SCB") {
        let (_, q) = enc.iter().find(|(d, _)| d.name == name).map(|(d, b)| (d, b.as_slice())).unwrap();
        let s = f32s(scb);
        return q.iter().enumerate().map(|(i, &v)| v as i8 as f32 * s[i / cols] / 127.0).collect();
    }
    if let (Some((pd, pb)), Some((sd, sb))) = (get(".weight_packed"), get(".weight_scale")) {
        let bits = (32 * pd.shape[1] / cols as u64) as u32;
        let (per, off, mask) = (32 / bits as usize, 1i32 << (bits - 1), (1u32 << bits) - 1);
        let s = decode_floats(sd, sb);
        let groups = s.len() / rows.max(1);
        let group = cols / groups.max(1);
        let words: Vec<u32> = pb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        return (0..rows * cols)
            .map(|i| {
                let (o, c) = (i / cols, i % cols);
                let v = ((words[o * (cols / per) + c / per] >> ((c % per) as u32 * bits)) & mask) as i32 - off;
                v as f32 * s[o * groups + c / group]
            })
            .collect();
    }
    if let Some((sd, sb)) = get(".weight_scale").or_else(|| get(".weight_scale_inv")) {
        let (wd, q) = enc.iter().find(|(d, _)| d.name == name).map(|(d, b)| (d, b.as_slice())).unwrap();
        let w: Vec<f32> = if wd.dtype == "I8" {
            q.iter().map(|&b| b as i8 as f32).collect()
        } else if wd.dtype == "F8_E5M2" { q.iter().map(|&b| from_e5m2(b)).collect() } else { q.iter().map(|&b| super::mlx_out::from_fp8(b)).collect() };
        return hq::apply_scale(&w, &decode_floats(sd, sb), &sd.shape, rows, cols);
    }
    vec![0.0; rows * cols]
}

// ---------------------------------------------------------------------------------------------
// Fidelity for speech encoders (CTC).

/// Compare two CTC speech models (wav2vec 2.0 / HuBERT / WavLM) over recordings: mean KL of the
/// per-frame token distributions, frame argmax agreement, word error rate of the quantised
/// transcript against the base transcript.
pub fn audio_fidelity(base: &Path, quant: &Path, clips: &[std::path::PathBuf], progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let a = crate::speech::open(base)?;
    let b = crate::speech::open(quant)?;
    if a.task() != "ctc" {
        bail!("audio fidelity compares CTC speech models (this one is {})", a.task());
    }
    let (mut kl, mut agree, mut frames, mut errs, mut words) = (0f64, 0usize, 0usize, 0usize, 0usize);
    let mut rows = Vec::new();
    for (i, path) in clips.iter().enumerate() {
        modeldive_core::stop::check()?;
        let x = crate::audio::load_rate(path, 16000)?;
        let oa = a.forward(&x, &[], |_, _| {})?;
        let ob = b.forward(&x, &[], |_, _| {})?;
        let v = oa.logits.len() / oa.frames.max(1);
        for (ra, rb) in oa.logits.chunks_exact(v).zip(ob.logits.chunks_exact(v)) {
            let lse = |r: &[f32]| {
                let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                m + r.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln()
            };
            let (la, lb) = (lse(ra), lse(rb));
            kl += ra.iter().zip(rb).map(|(p, q)| ((*p as f64 - la).exp()) * ((*p as f64 - la) - (*q as f64 - lb))).sum::<f64>();
            let am = |r: &[f32]| r.iter().enumerate().fold((0, f32::NEG_INFINITY), |acc, (k, &x)| if x > acc.1 { (k, x) } else { acc }).0;
            agree += (am(ra) == am(rb)) as usize;
            frames += 1;
        }
        let (ta, tb) = (a.ctc_decode(&oa).text, b.ctc_decode(&ob).text);
        let (e, n) = crate::audio_model::error_rate(&ta, &tb, false);
        errs += e;
        words += n;
        rows.push(obj! { "clip" => path.to_string_lossy().to_string(), "base" => ta, "quant" => tb });
        progress((i + 1) as f64 / clips.len() as f64, &format!("clip {} of {}", i + 1, clips.len()));
    }
    Ok(obj! {
        "clips" => clips.len() as i64,
        "frames" => frames as i64,
        "kl_mean" => kl / frames.max(1) as f64,
        "frame_agree" => agree as f64 / frames.max(1) as f64,
        "wer_vs_base" => errs as f64 / words.max(1) as f64,
        "transcripts" => Json::Array(rows),
    })
}

// ---------------------------------------------------------------------------------------------
// Fidelity for non-text families: image classifiers.

/// Compare two image classifiers (e.g. a model and its quantised copy) over the pictures in
/// `images` (files or a folder): mean KL of the class distributions, top-1 agreement, top-5
/// overlap.
pub fn vision_fidelity(base: &Path, quant: &Path, images: &[std::path::PathBuf], progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let a = crate::vit::open(base)?;
    let b = crate::vit::open(quant)?;
    let (mut kl, mut agree, mut top5, mut n) = (0f64, 0usize, 0f64, 0usize);
    let softmax = |l: &[f32]| -> Vec<f64> {
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = l.iter().map(|v| ((v - m) as f64).exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|v| v / s).collect()
    };
    let top = |p: &[f64], k: usize| -> Vec<usize> {
        let mut i: Vec<usize> = (0..p.len()).collect();
        i.sort_by(|x, y| p[*y].partial_cmp(&p[*x]).unwrap_or(std::cmp::Ordering::Equal));
        i.truncate(k);
        i
    };
    for (i, path) in images.iter().enumerate() {
        modeldive_core::stop::check()?;
        let img = crate::image::open(path)?;
        let (_, oa) = a.classify(&img, crate::vit::Focus::Class, |_| {})?;
        let (_, ob) = b.classify(&img, crate::vit::Focus::Class, |_| {})?;
        if oa.logits.is_empty() || oa.logits.len() != ob.logits.len() {
            bail!("{} has no classifier head to compare", base.display());
        }
        let (pa, pb) = (softmax(&oa.logits), softmax(&ob.logits));
        kl += pa.iter().zip(&pb).map(|(p, q)| if *p > 0.0 { p * (p / q.max(1e-30)).ln() } else { 0.0 }).sum::<f64>();
        let (ta, tb) = (top(&pa, 5), top(&pb, 5));
        agree += (ta[0] == tb[0]) as usize;
        top5 += ta.iter().filter(|x| tb.contains(x)).count() as f64 / 5.0;
        n += 1;
        progress((i + 1) as f64 / images.len() as f64, &format!("image {} of {} · top-1 agreement {:.3}", i + 1, images.len(), agree as f64 / n as f64));
    }
    Ok(obj! { "images" => n as i64, "kl_mean" => kl / n.max(1) as f64, "top1_agree" => agree as f64 / n.max(1) as f64, "top5_overlap" => top5 / n.max(1) as f64 })
}

/// EXL2 measurement (or a reused measurement.json) and the optimisation that turns it into one
/// option per matrix for the target bits per weight; writes `measurement.json` into `out_dir`.
#[allow(clippy::too_many_arguments)]
fn exl2_measure(
    o: &mut HqOptions,
    out_dir: &Path,
    passes: &[Vec<String>],
    qnames: &[String],
    shapes: &HashMap<String, Vec<u64>>,
    read: &dyn Fn(&str) -> Result<Vec<f32>>,
    stats_for: &dyn Fn(&[String]) -> Result<HashMap<String, Stat>>,
    progress: &dyn Fn(f64, &str),
) -> Result<(Json, HashMap<String, super::exl2::Prepared>)> {
    use super::exl2;
    let started = std::time::Instant::now();
    let mut cached: HashMap<String, exl2::Prepared> = HashMap::new();
    let mut cached_bytes = 0u64;
    let cache_budget = o.stats_budget.max(128 << 20);
    let measurement: Json = match &o.measurement {
        Some(p) => {
            let j = Json::parse(&std::fs::read_to_string(p).map_err(|e| Error::new(format!("{p}: {e}")))?).map_err(|e| Error::new(format!("{p}: {}", e.0)))?;
            j.get("measurement").cloned().unwrap_or(j)
        }
        None => {
            let mut modules: Vec<(String, bool, HashMap<usize, (String, exl2::Measured)>)> = Vec::new();
            let total: usize = passes.iter().map(|p| p.len()).sum();
            let mut done = 0usize;
            for pass in passes {
                let stats = stats_for(pass)?;
                for n in pass {
                    modeldive_core::stop::check()?;
                    done += 1;
                    let Some((module, slot, mlp)) = exl2::module_of(n) else { continue };
                    let (rows, cols) = (shapes[n][0] as usize, shapes[n][1] as usize);
                    let w = read(n)?;
                    let hs = stats.get(&input_key(n)).filter(|s| !s.h.is_empty()).map(|s| s.h.as_slice());
                    let prep = exl2::prepare(&w, rows, cols, hs)?;
                    let column: Vec<exl2::QParams> = if mlp { exl2::mlp_options().into_iter().map(|r| r[slot].clone()).collect() } else { exl2::attn_options().into_iter().map(|r| r[slot].clone()).collect() };
                    let bias = shapes.contains_key(&n.replace(".weight", ".bias"));
                    let mut measured = exl2::Measured::new();
                    for qp in column {
                        if measured.contains_key(&qp.desc()) {
                            continue;
                        }
                        let m = exl2::quantize(&prep, &qp);
                        let (e, base) = exl2::output_error(&prep, &m);
                        measured.insert(qp.desc(), (e, base, qp.total_bits(cols, rows, bias)));
                    }
                    let prep_bytes = ((prep.wt.len() + prep.hinv.len() + prep.hp.len()) * 4) as u64;
                    if cached_bytes.saturating_add(prep_bytes) <= cache_budget {
                        cached_bytes += prep_bytes;
                        cached.insert(n.clone(), prep);
                    }
                    progress(0.45 * done as f64 / total.max(1) as f64, &format!("EXL2 measuring {n} ({} options)", measured.len()));
                    match modules.iter_mut().find(|m| m.0 == module) {
                        Some(m) => {
                            m.2.insert(slot, (n.clone(), measured));
                        }
                        None => modules.push((module.clone(), mlp, HashMap::from([(slot, (n.clone(), measured))]))),
                    }
                }
            }
            let mut j = Json::Object(Vec::new());
            for (module, mlp, members) in &modules {
                j.insert(module, Json::Array(exl2::module_records(module, *mlp, members)));
            }
            j
        }
    };
    let measure_seconds = started.elapsed().as_secs_f64();
    std::fs::create_dir_all(out_dir)?;
    modeldive_core::map::atomic_write(
        &out_dir.join("measurement.json"),
        obj! { "measurement" => measurement.clone(), "modeldive" => obj! { "error" => "Hessian-weighted output error of each module's linears", "seconds" => measure_seconds } }.to_pretty().as_bytes(),
    )?;
    // Slots in model order; the budget covers the matrices of measured modules.
    let mut keys: Vec<String> = Vec::new();
    let mut numel = 0u64;
    for n in qnames {
        if let Some((m, _, _)) = exl2::module_of(n) {
            if measurement.get(&m).is_some() {
                numel += shapes[n].iter().product::<u64>();
                if !keys.contains(&m) {
                    keys.push(m);
                }
            }
        }
    }
    let mut slots = Vec::new();
    let mut recs = Vec::new();
    for k in &keys {
        let list = measurement.get(k).and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        let slot: Vec<(u64, f32)> = list.iter().map(|r| (r.get("total_bits").and_then(Json::as_f64).unwrap_or(0.0) as u64, (1.0 - r.get("accuracy").and_then(Json::as_f64).unwrap_or(0.0)) as f32)).collect();
        if slot.is_empty() {
            bail!("measurement for {k} has no options");
        }
        slots.push(slot);
        recs.push(list);
    }
    let budget = (numel as f64 * o.bpw) as u64;
    let pick = if slots.is_empty() { Vec::new() } else { exl2::optimize(&slots, budget, o.seed, &|f, m| progress(0.45 + 0.05 * f, m)) };
    let mut strategy = Vec::new();
    let mut bits_total = 0u64;
    for ((k, list), &i) in keys.iter().zip(&recs).zip(&pick) {
        let r = &list[i];
        bits_total += r.get("total_bits").and_then(Json::as_f64).unwrap_or(0.0) as u64;
        if let Json::Object(fields) = r {
            for (leaf, v) in fields.iter() {
                if let Some(qp) = exl2::QParams::from_json(v) {
                    o.exl2_plan.insert(format!("{k}.{leaf}.weight"), qp);
                }
            }
        }
        strategy.push(obj! { "module" => k.as_str(), "option" => i as i64, "accuracy" => r.get("accuracy").cloned().unwrap_or(Json::Null), "total_bits" => r.get("total_bits").cloned().unwrap_or(Json::Null) });
    }
    Ok((
        obj! {
            "target_bpw" => o.bpw,
            "planned_bpw" => bits_total as f64 / numel.max(1) as f64,
            "modules" => keys.len() as i64,
            "measured" => o.measurement.is_none(),
            "measure_seconds" => measure_seconds,
            "strategy" => Json::Array(strategy),
        },
        cached,
    ))
}

/// The block an AWQ group is scored on (AutoAWQ `module2inspect`), for Llama / Qwen2 / Mistral
/// style decoders: SwiGLU MLP (gate/up → down) or causal RoPE attention (q/k/v → o_proj).
enum AwqBlockKind {
    /// `at`: where gate / up sit in the group (the group follows the file's tensor order).
    Mlp { down: Vec<f32>, inter: usize, hidden: usize, at: [usize; 2] },
    /// `at`: where q / k / v sit in the group.
    Attn { o: Vec<f32>, bias: [Option<Vec<f32>>; 3], heads: usize, kv: usize, hd: usize, theta: f32, seq: usize, hidden: usize, at: [usize; 3] },
}

impl AwqBlockKind {
    fn forward(&self, x: &[f32], tokens: usize, ws: &[&[f32]]) -> Vec<f32> {
        use modeldive_analysis::linalg::sgemm;
        match self {
            AwqBlockKind::Mlp { down, inter, hidden, at } => {
                let cols = x.len() / tokens.max(1);
                let (mut g, mut u) = (vec![0f32; tokens * inter], vec![0f32; tokens * inter]);
                sgemm(false, true, tokens, *inter, cols, 1.0, x, ws[at[0]], 0.0, &mut g);
                sgemm(false, true, tokens, *inter, cols, 1.0, x, ws[at[1]], 0.0, &mut u);
                g.iter_mut().zip(&u).for_each(|(a, b)| *a = *a / (1.0 + (-*a).exp()) * b);
                let mut y = vec![0f32; tokens * hidden];
                sgemm(false, true, tokens, *hidden, *inter, 1.0, &g, down, 0.0, &mut y);
                y
            }
            AwqBlockKind::Attn { o, bias, heads, kv, hd, theta, seq, hidden, at } => {
                let (heads, kv, hd, theta, seq, hidden) = (*heads, *kv, *hd, *theta, *seq, *hidden);
                if tokens == 0 || heads == 0 || kv == 0 || hd == 0 || seq == 0 || hidden == 0 {
                    return vec![0f32; tokens.saturating_mul(hidden)];
                }
                let cols = x.len() / tokens;
                let proj = |w: &[f32], rows: usize, b: &Option<Vec<f32>>| {
                    let mut y = vec![0f32; tokens * rows];
                    sgemm(false, true, tokens, rows, cols, 1.0, x, w, 0.0, &mut y);
                    if let Some(b) = b {
                        y.chunks_mut(rows).for_each(|r| r.iter_mut().zip(b).for_each(|(v, k)| *v += k));
                    }
                    y
                };
                let (mut q, mut k, v) = (proj(ws[at[0]], heads * hd, &bias[0]), proj(ws[at[1]], kv * hd, &bias[1]), proj(ws[at[2]], kv * hd, &bias[2]));
                // RoPE (rotate-half), positions restart every `seq` tokens.
                let half = hd / 2;
                let rope = |m: &mut [f32], nh: usize| {
                    for t in 0..tokens {
                        let pos = (t % seq) as f32;
                        for h in 0..nh {
                            let base = t * nh * hd + h * hd;
                            for i in 0..half {
                                let f = pos / theta.powf(2.0 * i as f32 / hd as f32);
                                let (c, sn) = (f.cos(), f.sin());
                                let (a, b) = (m[base + i], m[base + half + i]);
                                m[base + i] = a * c - b * sn;
                                m[base + half + i] = b * c + a * sn;
                            }
                        }
                    }
                };
                rope(&mut q, heads);
                rope(&mut k, kv);
                let mut att = vec![0f32; tokens * heads * hd];
                let scale = 1.0 / (hd as f32).sqrt();
                let group = (heads / kv).max(1);
                let shared = AttnPtr(att.as_mut_ptr());
                let sp = &shared;
                crate::pool::run(tokens.div_ceil(seq) * heads, |job| {
                    let (sq, h) = (job / heads, job % heads);
                    let kh = (h / group).min(kv - 1);
                    let t0 = sq * seq;
                    let t1 = ((sq + 1) * seq).min(tokens);
                    let mut p = vec![0f32; seq];
                    for t in t0..t1 {
                        let qv = &q[t * heads * hd + h * hd..][..hd];
                        let mut mx = f32::NEG_INFINITY;
                        for (j, u) in (t0..=t).enumerate() {
                            let kv_ = &k[u * kv * hd + kh * hd..][..hd];
                            p[j] = qv.iter().zip(kv_).map(|(a, b)| a * b).sum::<f32>() * scale;
                            mx = mx.max(p[j]);
                        }
                        let n = t - t0 + 1;
                        let mut z = 0f32;
                        if mx.is_finite() {
                            p[..n].iter_mut().for_each(|v| {
                                *v = (*v - mx).exp();
                                z += *v;
                            });
                        }
                        let out = unsafe { std::slice::from_raw_parts_mut(sp.0.add(t * heads * hd + h * hd), hd) };
                        out.iter_mut().for_each(|v| *v = 0.0);
                        if z > 0.0 && z.is_finite() {
                            for (j, u) in (t0..=t).enumerate() {
                                let vv = &v[u * kv * hd + kh * hd..][..hd];
                                let wgt = p[j] / z;
                                out.iter_mut().zip(vv).for_each(|(a, b)| *a += wgt * b);
                            }
                        }
                    }
                });
                let mut y = vec![0f32; tokens * hidden];
                sgemm(false, true, tokens, hidden, heads * hd, 1.0, &att, o, 0.0, &mut y);
                y
            }
        }
    }
}

struct AttnPtr(*mut f32);
unsafe impl Sync for AttnPtr {}

fn awq_block(linears: &[String], shapes: &HashMap<String, Vec<u64>>, read: &dyn Fn(&str) -> Result<Vec<f32>>, config: &Json, seq: usize) -> Option<AwqBlockKind> {
    let pos = |k: &str| linears.iter().position(|n| n.contains(k));
    let first = linears.first()?;
    let cfg = config.get("text_config").unwrap_or(config);
    let hidden = cfg.get("hidden_size").and_then(Json::as_i64)? as usize;
    let _ = first;
    if let (Some(g), Some(u), 2) = (pos("gate_proj."), pos("up_proj."), linears.len()) {
        let down = linears[g].replace("gate_proj.", "down_proj.");
        let inter = *shapes.get(&down)?.get(1)? as usize;
        return Some(AwqBlockKind::Mlp { down: read(&down).ok()?, inter, hidden, at: [g, u] });
    }
    if let (Some(qi), Some(ki), Some(vi), 3) = (pos("q_proj."), pos("k_proj."), pos("v_proj."), linears.len()) {
        let first = &linears[qi];
        let heads = cfg.get("num_attention_heads").and_then(Json::as_i64)? as usize;
        let kv = cfg.get("num_key_value_heads").and_then(Json::as_i64).unwrap_or(heads as i64) as usize;
        let hd = cfg.get("head_dim").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(hidden / heads);
        // Only plain RoPE (no scaling, full rotary width).
        // transformers 5 writes `rope_parameters` ({rope_theta, rope_type}); older configs `rope_scaling`.
        let rp = cfg.get("rope_parameters").or_else(|| cfg.get("rope_scaling")).filter(|r| !matches!(r, Json::Null));
        let kind = rp.and_then(|r| r.get("rope_type").or_else(|| r.get("type"))).and_then(Json::as_str).unwrap_or("default");
        if kind != "default" || cfg.get("partial_rotary_factor").is_some_and(|p| p.as_f64() != Some(1.0)) {
            return None;
        }
        let theta = cfg.get("rope_theta").or_else(|| rp.and_then(|r| r.get("rope_theta"))).and_then(Json::as_f64).unwrap_or(10000.0) as f32;
        let o = first.replace("q_proj.", "o_proj.");
        if shapes.get(&o.replace(".weight", ".bias")).is_some() {
            return None;
        }
        let b = |n: &String| -> Option<Vec<f32>> {
            let bn = n.replace(".weight", ".bias");
            shapes.contains_key(&bn).then(|| read(&bn).ok()).flatten()
        };
        return Some(AwqBlockKind::Attn { o: read(&o).ok()?, bias: [b(&linears[qi]), b(&linears[ki]), b(&linears[vi])], heads, kv, hd, theta, seq, hidden, at: [qi, ki, vi] });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..rows * cols)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    }

    #[test]
    fn inverse_cholesky_matches_definition() {
        let n = 5;
        let x = sample(20, n, 3);
        let mut h = vec![0f64; n * n];
        for t in 0..20 {
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += (x[t * n + i] * x[t * n + j]) as f64;
                }
            }
        }
        (0..n).for_each(|i| h[i * n + i] += 0.01);
        let u = inverse_cholesky_upper(&h, n).unwrap();
        // Uᵀ U H = I
        for i in 0..n {
            for j in 0..n {
                let mut v = 0f64;
                for k in 0..n {
                    let mut utu = 0f64;
                    for m in 0..n {
                        utu += u[m * n + i] as f64 * u[m * n + k] as f64;
                    }
                    v += utu * h[k * n + j];
                }
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-4, "{i} {j} {v}");
            }
        }
    }

    #[test]
    fn gptq_round_trips_through_the_reader_layout() {
        let (rows, cols) = (16, 64);
        let w = sample(rows, cols, 7);
        let x = sample(40, cols, 9);
        let mut h = vec![0f32; cols * cols];
        modeldive_analysis::linalg::sgemm(true, false, cols, cols, 40, 2.0 / 40.0, &x, &x, 0.0, &mut h);
        for (sym, act) in [(true, false), (false, true)] {
            let q = gptq(&w, rows, cols, Some(&h), 4, 32, sym, act, 0.01).unwrap();
            let (qw, qz, sc, gi) = pack_gptq(&q, 4);
            let scales: Vec<f32> = sc.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]]))).collect();
            let g: Vec<i32> = gi.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let d = modeldive_core::readers::hfquant::decode_gptq(&qw, &qz, &scales, Some(&g), rows, cols, 4, false);
            assert!(rel_err(&w, &d) < 0.15, "{}", rel_err(&w, &d));
        }
    }

    #[test]
    fn awq_bnb_int8_fp8_round_trip() {
        let (rows, cols) = (16, 128);
        let w = sample(rows, cols, 5);
        let q = awq_codes(&w, rows, cols, 64);
        let (qw, qz, sc) = pack_awq(&q);
        let scales: Vec<f32> = sc.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]]))).collect();
        let d = modeldive_core::readers::hfquant::decode_awq(&qw, &qz, &scales, rows, cols, 4);
        assert!(rel_err(&w, &d) < 0.15);
        let (p, a) = bnb4(&w, 64, false);
        let d = modeldive_core::readers::hfquant::decode_bnb4(&p, &a, &modeldive_core::readers::hfquant::NF4, 64, rows * cols);
        assert!(rel_err(&w, &d) < 0.15);
        for scheme in [Fp8Scheme::Tensor, Fp8Scheme::Channel, Fp8Scheme::Block] {
            let o = HqOptions { method: Method::Fp8, fp8_scheme: scheme, ..Default::default() };
            let enc = encode_matrix("a.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
            let planned = plan_decls_for_matrix("a.weight", rows, cols, Dtype::F32, &o);
            assert_eq!(planned.len(), enc.len());
            for (pd, (ed, eb)) in planned.iter().zip(&enc) {
                assert_eq!(pd.name, ed.name);
                assert_eq!(pd.bytes, eb.len() as u64);
            }
            assert!(rel_err(&w, &dequant_out("a.weight", &enc, rows, cols)) < 0.05);
        }
        assert_eq!(from_e5m2(to_e5m2(1.5)), 1.5);
        assert_eq!(from_e5m2(to_e5m2(57344.0)), 57344.0);
        let o = HqOptions { method: Method::Int8, ..Default::default() };
        let enc = encode_matrix("a.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
        assert!(rel_err(&w, &dequant_out("a.weight", &enc, rows, cols)) < 0.02);
    }

    #[test]
    fn hadamard_is_orthogonal() {
        for n in [64usize, 72, 80, 96, 192] {
            let q = random_hadamard(n, 3);
            if n % 12 == 0 || n % 20 == 0 {
                // A real Hadamard matrix (fixed table): every entry ±1/√n.
                assert!(q.iter().all(|v| (v.abs() - 1.0 / (n as f32).sqrt()).abs() < 1e-5), "n {n}");
            }
            for i in 0..n {
                for j in 0..n {
                    let d: f32 = (0..n).map(|k| q[i * n + k] * q[j * n + k]).sum();
                    assert!((d - if i == j { 1.0 } else { 0.0 }).abs() < 1e-4, "n {n} ({i},{j}) {d}");
                }
            }
        }
        // Streaming O(n log n) HadamardOp must match dense `random_hadamard` on Pow2, Table, and Factor widths.
        for n in [64usize, 48, 20, 24] {
            let q = random_hadamard(n, 7);
            let op = HadamardOp::new(n, 7);
            let a = sample(5, n, 11);
            let mut fast_r = a.clone();
            op.apply_right(&mut fast_r);
            let mut ref_r = vec![0f32; a.len()];
            modeldive_analysis::linalg::sgemm(false, false, 5, n, n, 1.0, &a, &q, 0.0, &mut ref_r);
            assert!(rel_err(&ref_r, &fast_r) < 1e-5, "apply_right mismatch for n={n}");

            let w = sample(n, 7, 13);
            let mut fast_l = w.clone();
            op.apply_left_t(&mut fast_l, 7);
            let mut ref_l = vec![0f32; w.len()];
            modeldive_analysis::linalg::sgemm(true, false, n, 7, n, 1.0, &q, &w, 0.0, &mut ref_l);
            assert!(rel_err(&ref_l, &fast_l) < 1e-5, "apply_left_t mismatch for n={n}");
        }
    }

    #[test]
    fn exl2_and_quip_round_trip() {
        let (rows, cols) = (64, 128);
        let w = sample(rows, cols, 9);
        for (method, limit) in [(Method::Exl2, 0.12), (Method::Quip, 0.45)] {
            let o = HqOptions { method, bpw: 4.0, tune_iters: 1, ..Default::default() };
            assert!(quantisable("model.layers.0.mlp.up_proj.weight", &[rows as u64, cols as u64], &o));
            let enc = encode_matrix("model.layers.0.mlp.up_proj.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
            let planned = plan_decls_for_matrix("model.layers.0.mlp.up_proj.weight", rows, cols, Dtype::F32, &o);
            assert_eq!(planned.len(), enc.len());
            for (pd, (ed, eb)) in planned.iter().zip(&enc) {
                assert_eq!(pd.name, ed.name);
                assert_eq!(pd.bytes, eb.len() as u64);
            }
            let e = rel_err(&w, &dequant_out("model.layers.0.mlp.up_proj.weight", &enc, rows, cols));
            assert!(e < limit, "{method:?} error {e}");
        }
    }

    #[test]
    fn new_layouts_round_trip() {
        let (rows, cols) = (64, 128);
        let w = sample(rows, cols, 7);
        for (method, bits, double) in [
            (Method::Hqq, 4, false),
            (Method::Hqq, 3, false),
            (Method::Hqq, 2, false),
            (Method::Rtn, 3, false),
            (Method::Awq, 4, false),
            (Method::SmoothQuant, 8, false),
            (Method::PackQuantized, 4, false),
            (Method::Nf4, 4, true),
            (Method::Nf4, 4, false),
        ] {
            let o = HqOptions { method, bits, group: 64, double_quant: double, ..Default::default() };
            let enc = encode_matrix("a.weight", &w, rows, cols, Dtype::F32, &o, None, None).unwrap();
            let planned = plan_decls_for_matrix("a.weight", rows, cols, Dtype::F32, &o);
            assert_eq!(planned.len(), enc.len(), "{method:?} decl count mismatch");
            for (pd, (ed, eb)) in planned.iter().zip(&enc) {
                assert_eq!(pd.name, ed.name);
                assert_eq!(pd.bytes, eb.len() as u64, "{method:?} {} bytes mismatch", pd.name);
            }
            let e = rel_err(&w, &dequant_out("a.weight", &enc, rows, cols));
            let limit = match bits { 8 => 0.01, 4 => 0.15, 3 => 0.3, _ => 0.6 };
            assert!(e < limit, "{method:?} {bits}: {e}");
        }
    }
}
