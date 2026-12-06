//! Writing an mlx-lm model folder: `config.json` with a `quantization` block (and per-module
//! overrides for mixed bits), safetensors where each quantised Linear / Embedding keeps
//! `weight` (packed uint32), `scales` and — for affine — `biases`, and the tokenizer files.
//!
//! The arithmetic follows MLX 0.32's CPU kernels (`mlx/backend/cpu/quantized.cpp` for affine,
//! the `fp_quantize` fallback in `mlx/ops.cpp` for mxfp4 / mxfp8 / nvfp4) so the bytes match
//! `mlx.core.quantize(w, stream=mx.cpu)` for the same input.

use std::path::Path;

use modeldive_core::{bail, obj, Json, Result, Source};

use super::f16::{f16_bits, f16_value};
use super::quantize::glob;
use super::quants::bf16_bits;
use super::st_write::{Decl, Dtype, StWriter};
use super::tools::{check_names, copy_sidecars, shard_groups, shard_path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Affine,
    Mxfp4,
    Mxfp8,
    Nvfp4,
}

impl Mode {
    pub fn from_name(s: &str) -> Option<Mode> {
        Some(match s.to_ascii_lowercase().as_str() {
            "affine" => Mode::Affine,
            "mxfp4" => Mode::Mxfp4,
            "mxfp8" => Mode::Mxfp8,
            "nvfp4" => Mode::Nvfp4,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::Affine => "affine",
            Mode::Mxfp4 => "mxfp4",
            Mode::Mxfp8 => "mxfp8",
            Mode::Nvfp4 => "nvfp4",
        }
    }
    /// mlx-lm's defaults (group size, bits).
    pub fn defaults(self) -> (usize, u32) {
        match self {
            Mode::Affine => (64, 4),
            Mode::Mxfp4 => (32, 4),
            Mode::Mxfp8 => (32, 8),
            Mode::Nvfp4 => (16, 4),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub mode: Mode,
    pub group: usize,
    pub bits: u32,
}

impl Params {
    pub fn check(&self) -> Result<()> {
        match self.mode {
            Mode::Affine => {
                if ![32, 64, 128].contains(&self.group) {
                    bail!("MLX affine group size must be 32, 64 or 128 (got {})", self.group);
                }
                if ![2, 3, 4, 5, 6, 8].contains(&self.bits) {
                    bail!("MLX affine bits must be 2, 3, 4, 5, 6 or 8 (got {})", self.bits);
                }
            }
            m => {
                let (g, b) = m.defaults();
                if self.group != g || self.bits != b {
                    bail!("MLX {} needs group size {g} and {b} bits", m.name());
                }
            }
        }
        Ok(())
    }
    fn json(&self) -> Json {
        obj! { "group_size" => self.group as i64, "bits" => self.bits as i64, "mode" => self.mode.name() }
    }
    /// Bytes of the packed weight + scales (+ biases) for `n` values whose float type is `d`.
    pub fn bytes(&self, n: u64, d: Dtype) -> u64 {
        let groups = n / self.group as u64;
        let w = n * self.bits as u64 / 8;
        match self.mode {
            Mode::Affine => w + groups * 2 * d.size() as u64,
            _ => w + groups,
        }
    }
}

/// Round to the float type the values live in (MLX does each op in the array's dtype).
pub fn round_to(d: Dtype, v: f32) -> f32 {
    match d {
        Dtype::F32 => v,
        Dtype::BF16 => f32::from_bits((bf16_bits(v) as u32) << 16),
        Dtype::F16 => f16_value(f16_bits(v)),
    }
}

/// Pack `bits`-wide codes as one little-endian bit stream (what MLX does for 2/4/8 bits in
/// uint32 words and for 3/5/6 bits in 3- or 5-byte packs).
fn pack(codes: &[u32], bits: u32, out: &mut Vec<u32>) {
    let mut acc: u64 = 0;
    let mut have = 0u32;
    for &c in codes {
        acc |= (c as u64) << have;
        have += bits;
        while have >= 32 {
            out.push(acc as u32);
            acc >>= 32;
            have -= 32;
        }
    }
    debug_assert_eq!(have, 0);
}

fn unpack(words: &[u32], bits: u32, n: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mask = (1u64 << bits) - 1;
    let (mut acc, mut have, mut wi) = (0u64, 0u32, 0usize);
    while out.len() < n {
        if have < bits {
            acc |= (words[wi] as u64) << have;
            wi += 1;
            have += 32;
        }
        out.push((acc & mask) as u32);
        acc >>= bits;
        have -= bits;
    }
    out
}

/// ToFP8 (e4m3fn) as MLX's CPU kernel does it.
pub fn to_fp8(x: f32) -> u8 {
    let fp8_max = 543u32 << 21;
    let denorm_mask = 141u32 << 23;
    let mut f = x.to_bits();
    let sign = f & 0x8000_0000;
    f ^= sign;
    let low = (f32::from_bits(f) + f32::from_bits(denorm_mask)).to_bits();
    let result_low = low.wrapping_sub(denorm_mask) as u8;
    let mant_odd = (f >> 20) & 1;
    let high = f.wrapping_add((7u32.wrapping_sub(127) << 23).wrapping_add(0x7FFFF)).wrapping_add(mant_odd);
    let result_high = (high >> 20) as u8;
    let mut r = if f < (121 << 23) { result_low } else { result_high };
    if f >= fp8_max {
        r = 0x7E;
    }
    r | (sign >> 24) as u8
}

pub fn from_fp8(x: u8) -> f32 {
    let v = (x & 127) as u16;
    let sign = (((x >> 7) & 1) as u16) << 15;
    let u = (v << 7) | (((v + 1) >> 7) << 14) | sign;
    f16_value(u) * 256.0
}

const FP4: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// A quantised tensor: packed words, scales (dtype values for affine, e8m0/e4m3 codes as f32
/// for the fp modes) and biases (affine only).
pub struct Quantized {
    pub words: Vec<u32>,
    pub scales: Vec<f32>,
    pub biases: Vec<f32>,
}

/// Quantise rows of `cols` values (already values of dtype `d`).
pub fn quantize(x: &[f32], p: Params, d: Dtype) -> Quantized {
    quantize_on(x, p, d, Kernel::Metal)
}

/// MLX's CPU and Metal kernels round differently; mlx-lm converts on the GPU (Metal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Cpu,
    Metal,
}

pub fn quantize_on(x: &[f32], p: Params, d: Dtype, kernel: Kernel) -> Quantized {
    let metal = kernel == Kernel::Metal;
    let g = p.group;
    let n_groups = x.len() / g;
    let mut q = Quantized { words: Vec::with_capacity(x.len() * p.bits as usize / 32), scales: Vec::with_capacity(n_groups), biases: Vec::new() };
    let mut codes = vec![0u32; g];
    let r = |v: f32| round_to(d, v);
    for w in x.chunks_exact(g) {
        match p.mode {
            Mode::Affine => {
                let n_bins = ((1u32 << p.bits) - 1) as f32;
                // Metal starts the max at 0 (and the min at the type's largest value).
                let (mut lo, mut hi) = if metal { (f32::MAX, 0f32) } else { (f32::INFINITY, f32::NEG_INFINITY) };
                for &v in w {
                    hi = hi.max(v);
                    lo = lo.min(v);
                }
                let mask = lo.abs() > hi.abs();
                let mut scale = ((hi - lo) / n_bins).max(1e-7);
                if !mask {
                    scale = -scale;
                }
                let edge = if mask { lo } else { hi };
                let rnd = |v: f32| if metal { v.round() } else { v.round_ties_even() };
                let q0 = rnd(edge / scale);
                let mut bias = 0f32;
                if q0 != 0.0 {
                    scale = edge / q0;
                    bias = edge;
                }
                for (c, &v) in codes.iter_mut().zip(w) {
                    *c = rnd((v - bias) / scale).clamp(0.0, n_bins) as u32;
                }
                q.scales.push(r(scale));
                q.biases.push(r(bias));
            }
            Mode::Nvfp4 | Mode::Mxfp4 | Mode::Mxfp8 if metal => {
                // Metal's fp_quantize: all in f32, values times the reciprocal of the scale.
                let maxval = if p.bits == 4 { 6.0 } else { 448.0 };
                let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
                let s = amax / maxval;
                let (code, dec) = if p.mode == Mode::Nvfp4 {
                    let c = to_fp8(s);
                    (c, from_fp8(c))
                } else {
                    let mut c = e8m0_code(s);
                    if c < 0xFE && e8m0(c) < s {
                        c += 1;
                    }
                    (c, e8m0(c))
                };
                let enc = if dec == 0.0 { 0.0 } else { 1.0 / dec };
                for (c, &v) in codes.iter_mut().zip(w) {
                    *c = if p.bits == 4 { fp4_bits(v * enc) } else { to_fp8(v * enc) as u32 };
                }
                q.scales.push(code as f32);
            }
            Mode::Nvfp4 => {
                let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
                let s = r(amax / 6.0);
                let code = to_fp8(s);
                let dec = r(from_fp8(code));
                for (c, &v) in codes.iter_mut().zip(w) {
                    // divide in dtype, then the f32 scale_encode (1.0) promotes to f32.
                    let y = r(v / dec);
                    *c = nearest_fp4(y, |a, b| (a - b).abs());
                }
                q.scales.push(code as f32);
            }
            Mode::Mxfp4 | Mode::Mxfp8 => {
                let maxval = if p.bits == 4 { 6.0 } else { 448.0 };
                let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
                let s = r(amax / maxval);
                let e = if s == 0.0 {
                    0
                } else {
                    let mut e = r(s.log2()).round_ties_even() as i32;
                    if 2f32.powi(e) < s {
                        e += 1;
                    }
                    e
                };
                let div = r(2f32.powi(e));
                for (c, &v) in codes.iter_mut().zip(w) {
                    let y = r(v / div);
                    *c = if p.bits == 4 { nearest_fp4(y, |a, b| r(r(a - b).abs())) } else { to_fp8(y) as u32 };
                }
                q.scales.push(r(e as f32 + 127.0) as u8 as f32);
            }
        }
        pack(&codes, p.bits, &mut q.words);
    }
    q
}

fn nearest_fp4(y: f32, dist: impl Fn(f32, f32) -> f32) -> u32 {
    let mut best = 0;
    let mut bd = dist(y, FP4[0]);
    for (k, &l) in FP4.iter().enumerate().skip(1) {
        let dd = dist(y, l);
        if dd < bd {
            bd = dd;
            best = k;
        }
    }
    best as u32
}

fn e8m0_code(x: f32) -> u8 {
    if !x.is_finite() {
        return 0xFF;
    }
    if x < 0.0 {
        return 0;
    }
    let n = if x == 0.0 { -127 } else { (x.log2().round() as i32).clamp(-127, 127) };
    (n + 127) as u8
}

/// MLX's fp4_e2m1 rounding thresholds.
fn fp4_bits(x: f32) -> u32 {
    if x.is_nan() {
        return 7;
    }
    let sign = if x.is_sign_negative() { 8 } else { 0 };
    let a = x.abs();
    let b = if a > 5.0 {
        7
    } else if a >= 3.5 {
        6
    } else if a > 2.5 {
        5
    } else if a >= 1.75 {
        4
    } else if a > 1.25 {
        3
    } else if a >= 0.75 {
        2
    } else if a > 0.25 {
        1
    } else {
        0
    };
    b | sign
}

fn e8m0(s: u8) -> f32 {
    if s == 0 {
        f32::from_bits(0x40 << 16)
    } else {
        f32::from_bits((s as u32) << 23)
    }
}

/// Back to values (f32), as MLX's dequantize does.
pub fn dequantize(q: &Quantized, n: usize, p: Params) -> Vec<f32> {
    let codes = unpack(&q.words, p.bits, n);
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let gi = i / p.group;
            match p.mode {
                Mode::Affine => c as f32 * q.scales[gi] + q.biases[gi],
                Mode::Nvfp4 => FP4[c as usize] * from_fp8(q.scales[gi] as u8),
                Mode::Mxfp4 => FP4[c as usize] * e8m0(q.scales[gi] as u8),
                Mode::Mxfp8 => from_fp8(c as u8) * e8m0(q.scales[gi] as u8),
            }
        })
        .collect()
}

/// What to write.
#[derive(Clone, Debug)]
pub struct MlxOptions {
    pub params: Params,
    /// mlx-lm's mixed recipes: mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6.
    pub recipe: Option<String>,
    /// (glob over module paths, params or None = keep in float).
    pub overrides: Vec<(String, Option<Params>)>,
    /// Float type for the kept tensors and the scales (None = the input's).
    pub dtype: Option<Dtype>,
    pub shard_bytes: u64,
}

pub const RECIPES: &[&str] = &["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"];

/// mlx-lm's `mixed_quant_predicate_builder` (convert.py), for a module path.
fn recipe_params(recipe: &str, path: &str, layers: usize, group: usize) -> Option<Params> {
    let (low, high) = match recipe {
        "mixed_2_6" => (2, 6),
        "mixed_3_4" => (3, 4),
        "mixed_3_6" => (3, 6),
        "mixed_4_6" => (4, 6),
        _ => return None,
    };
    let index = path.split('.').find_map(|p| p.parse::<usize>().ok()).unwrap_or(0) as i64;
    let n = layers as i64;
    let more = index < n / 8 || index >= 7 * n / 8 || (index - n / 8).rem_euclid(3) == 2;
    let bits = if ((path.contains("v_proj") || path.contains("v_a_proj") || path.contains("v_b_proj")) && more) || (path.contains("down_proj") && more) || path.contains("lm_head") { high } else { low };
    Some(Params { mode: Mode::Affine, group, bits })
}

/// Whether mlx-lm would quantise this tensor (a Linear / Embedding weight, or a SwitchLinear's
/// stacked experts).
fn quantisable(name: &str, shape: &[u64]) -> bool {
    let switch = shape.len() == 3 && name.contains(".switch_mlp.");
    (shape.len() == 2 || switch) && name.ends_with(".weight") && !name.contains("norm") && !name.contains("conv") && !name.contains("position")
}

/// An expert weight as mlx-lm's `sanitize` stacks it: (stacked name, expert index), e.g.
/// Mixtral's `model.layers.3.block_sparse_moe.experts.5.w1.weight` →
/// `model.layers.3.block_sparse_moe.switch_mlp.gate_proj.weight`, Qwen's
/// `model.layers.3.mlp.experts.5.up_proj.weight` → `model.layers.3.mlp.switch_mlp.up_proj.weight`.
fn switch_name(name: &str) -> Option<(String, usize)> {
    let (head, rest) = name.split_once(".experts.")?;
    if !head.ends_with(".mlp") && !head.ends_with(".block_sparse_moe") {
        return None;
    }
    let (e, w) = rest.split_once('.')?;
    let e: usize = e.parse().ok()?;
    let proj = match w {
        "w1.weight" | "gate_proj.weight" => "gate_proj",
        "w2.weight" | "down_proj.weight" => "down_proj",
        "w3.weight" | "up_proj.weight" => "up_proj",
        _ => return None,
    };
    Some((format!("{head}.switch_mlp.{proj}.weight"), e))
}

/// The model's own `quant_predicate` in mlx-lm (only the families converted here): Qwen3-MoE
/// keeps its router `mlp.gate` at 8 bits, group 64.
fn model_predicate(model_type: &str, path: &str) -> Option<Params> {
    match model_type {
        "qwen3_moe" if path.ends_with("mlp.gate") => Some(Params { mode: Mode::Affine, group: 64, bits: 8 }),
        _ => None,
    }
}

struct Pick {
    /// Source tensors: one, or every expert of a stacked SwitchLinear weight in order.
    srcs: Vec<String>,
    name: String,
    shape: Vec<u64>,
    d: Dtype,
    q: Option<Params>,
    /// The stored type of the source.
    from: String,
    /// Why the tensor gets its type (the plan table's Why column).
    why: &'static str,
    /// mlx-lm's per-module config entry when the model's predicate chose the parameters.
    qjson: Option<Json>,
}

impl Pick {
    /// `count` values from `start` of the (possibly stacked) tensor.
    fn read(&self, source: &dyn Source, start: u64, count: u64) -> Result<Vec<f32>> {
        if self.srcs.len() == 1 {
            return super::tools::read_hf(source, &self.srcs[0], start, count);
        }
        let per: u64 = self.shape[1..].iter().product();
        let mut out = Vec::with_capacity(count as usize);
        let mut at = start;
        while at < start + count {
            let (e, i) = ((at / per) as usize, at % per);
            let take = (per - i).min(start + count - at);
            out.extend(super::tools::read_hf(source, &self.srcs[e], i, take)?);
            at += take;
        }
        Ok(out)
    }
}

fn plan_tensors(source: &dyn Source, o: &MlxOptions) -> Result<Vec<Pick>> {
    let config = source.config();
    let cfg = config.get("text_config").filter(|c| c.get("num_hidden_layers").is_some()).unwrap_or(&config);
    let layers = cfg.get("num_hidden_layers").and_then(Json::as_i64).unwrap_or(0) as usize;
    let model_type = cfg.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
    let mut picks: Vec<Pick> = Vec::new();
    // Experts are stacked first (mlx-lm's sanitize), in expert order.
    let mut stacks: Vec<(String, Vec<(usize, String)>, Vec<u64>, String)> = Vec::new();
    for t in source.tensors() {
        if !t.readable {
            continue;
        }
        if let Some((name, e)) = switch_name(&t.name) {
            match stacks.iter_mut().find(|s| s.0 == name) {
                Some(s) => s.1.push((e, t.name.clone())),
                None => stacks.push((name, vec![(e, t.name.clone())], t.shape.clone(), t.dtype.clone())),
            }
        }
    }
    let mut stacked_src = std::collections::HashSet::new();
    let mut stack_of = std::collections::HashMap::new();
    for (name, mut parts, shape, dtype) in stacks {
        parts.sort();
        if parts.iter().enumerate().any(|(i, (e, _))| *e != i) {
            bail!("{name}: some experts are missing");
        }
        let first = parts[0].1.clone();
        let srcs: Vec<String> = parts.into_iter().map(|p| p.1).collect();
        srcs.iter().for_each(|x| {
            stacked_src.insert(x.clone());
        });
        let mut sh = vec![srcs.len() as u64];
        sh.extend(shape);
        stack_of.insert(first, (name, srcs, sh, dtype));
    }
    for t in source.tensors() {
        if !t.readable {
            continue;
        }
        let (srcs, name, shape) = match stack_of.remove(&t.name) {
            Some((name, srcs, sh, _)) => (srcs, name, sh),
            None if stacked_src.contains(&t.name) => continue,
            None => (vec![t.name.clone()], t.name.clone(), t.shape.clone()),
        };
        let stored = t.dtype.as_str();
        let float = matches!(stored, "float32" | "float16" | "bfloat16" | "float64" | "F32") || stored.starts_with('Q') || stored.starts_with("IQ") || stored.starts_with("MLX") || stored.starts_with("TQ");
        if !float {
            continue;
        }
        let d = o.dtype.unwrap_or(match stored {
            "bfloat16" | "float16" | "float32" | "F32" | "float64" => Dtype::like(stored),
            _ => Dtype::F16,
        });
        let mut q = None;
        let mut why = "kept (not a matrix)";
        let mut qjson = None;
        if quantisable(&name, &shape) {
            let path = name.trim_end_matches(".weight");
            let mp = model_predicate(&model_type, path).filter(|_| o.recipe.is_none());
            let mut p = match (&o.recipe, mp) {
                (Some(r), _) => recipe_params(r, path, layers, o.params.group),
                (None, Some(m)) => Some(m),
                (None, None) => Some(o.params),
            };
            why = if o.recipe.is_some() { "recipe" } else if mp.is_some() { "model rule" } else { "preset" };
            for (pat, pp) in &o.overrides {
                if glob(pat, path) || glob(pat, &name) {
                    p = *pp;
                    why = "override";
                }
            }
            let last = *shape.last().unwrap();
            // mlx-lm checks the row length against the default group size.
            if last % o.params.group as u64 != 0 {
                p = None;
                why = "fallback (row length)";
            }
            if let Some(p) = p.filter(|p| last % p.group as u64 == 0) {
                p.check()?;
                q = Some(p);
                if why == "model rule" {
                    qjson = Some(obj! { "group_size" => p.group as i64, "bits" => p.bits as i64 });
                }
            } else if why == "override" {
                why = "kept (override)";
            } else if why != "fallback (row length)" {
                why = "fallback (row length)";
            }
        }
        picks.push(Pick { srcs, name, shape, d, q, from: t.dtype.clone(), why, qjson });
    }
    Ok(picks)
}

fn decls(p: &Pick) -> Vec<Decl> {
    match p.q {
        None => vec![Decl::new(&p.name, &p.shape, p.d)],
        Some(q) => {
            let base = p.name.trim_end_matches(".weight");
            let cols = *p.shape.last().unwrap();
            let rows: u64 = p.shape.iter().product::<u64>() / cols.max(1);
            let groups = cols / q.group as u64;
            let lead = &p.shape[..p.shape.len() - 1];
            let with = |last: u64| -> Vec<u64> { lead.iter().copied().chain([last]).collect() };
            let mut v = vec![Decl { name: format!("{base}.weight"), shape: with(cols * q.bits as u64 / 32), dtype: "U32".into(), bytes: rows * cols * q.bits as u64 / 8 }];
            if q.mode == Mode::Affine {
                v.push(Decl::new(&format!("{base}.scales"), &with(groups), p.d));
                v.push(Decl::new(&format!("{base}.biases"), &with(groups), p.d));
            } else {
                v.push(Decl { name: format!("{base}.scales"), shape: with(groups), dtype: "U8".into(), bytes: rows * groups });
            }
            v
        }
    }
}

/// The planned output: (tensor, shape, from, to, bytes) rows plus totals.
pub fn plan(src: &Path, o: &MlxOptions) -> Result<Json> {
    let source = crate::gguf::open(src)?;
    let picks = plan_tensors(source.as_ref(), o)?;
    let mut rows = Vec::new();
    let (mut out, mut qn, mut qbits) = (0u64, 0u64, 0f64);
    for p in &picks {
        let b: u64 = decls(p).iter().map(|d| d.bytes).sum();
        out += b;
        let n: u64 = p.shape.iter().product();
        if p.q.is_some() {
            qn += n;
            qbits += b as f64 * 8.0;
        }
        let to = match p.q {
            Some(q) => format!("{} {}b g{}", q.mode.name(), q.bits, q.group),
            None => p.d.code().to_string(),
        };
        let from = match p.from.as_str() {
            "bfloat16" => "BF16",
            "float16" => "F16",
            "float32" => "F32",
            "float64" => "F64",
            f => f,
        };
        let from = if p.srcs.len() > 1 { format!("{from} ×{}", p.srcs.len()) } else { from.to_string() };
        rows.push(obj! { "name" => p.name.as_str(), "shape" => Json::Array(p.shape.iter().map(|&d| Json::Int(d as i64)).collect()), "from" => from, "to" => to, "why" => p.why, "bytes" => b as i64 });
    }
    Ok(obj! {
        "format" => "mlx",
        "in_bytes" => source.tensors().iter().map(|t| t.nbytes).sum::<u64>() as i64,
        "out_bytes" => out as i64,
        "bits_per_weight" => if qn > 0 { qbits / qn as f64 } else { 0.0 },
        "tensors" => Json::Array(rows),
    })
}

fn encode(d: Dtype, v: &[f32], out: &mut Vec<u8>) {
    d.encode(v, out);
}

/// Write the mlx-lm folder `out_dir`.
pub fn write(src: &Path, out_dir: &Path, o: &MlxOptions, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    o.params.check()?;
    if let Some(r) = &o.recipe {
        if !RECIPES.contains(&r.as_str()) {
            bail!("Unknown MLX recipe {r} (mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6)");
        }
        if o.params.mode != Mode::Affine {
            bail!("Mixed recipes only use affine quantisation (as in mlx-lm)");
        }
    }
    if out_dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf")) {
        bail!("An MLX model is a folder; give a folder path");
    }
    std::fs::create_dir_all(out_dir)?;
    let source = crate::gguf::open(src)?;
    let picks = plan_tensors(source.as_ref(), o)?;
    if picks.iter().all(|p| p.q.is_none()) && !picks.is_empty() {
        // Nothing to quantise is fine (a cast), but say so in the report.
    }
    let all: Vec<Decl> = picks.iter().flat_map(decls).collect();
    check_names(&all.iter().map(|d| d.name.clone()).collect::<Vec<_>>(), false)?;
    let sizes: Vec<u64> = picks.iter().map(|p| decls(p).iter().map(|d| d.bytes).sum()).collect();
    let groups = shard_groups(&sizes, o.shard_bytes);
    let n = groups.len();
    let total: u64 = sizes.iter().sum();
    let metadata = vec![("format".to_string(), "mlx".to_string())];
    let out = out_dir.join("model.safetensors");
    let mut done = 0u64;
    let mut written = 0u64;
    let mut weight_map = Vec::new();
    let mut files = Vec::new();
    let (mut qn, mut qbytes) = (0u64, 0u64);
    let mut overrides: Vec<(String, Json)> = Vec::new();
    for group in &groups {
        let path = shard_path(&out, files.len(), n, "safetensors");
        let part = path.with_extension("safetensors.part");
        let gdecls: Vec<Decl> = group.iter().flat_map(|&i| decls(&picks[i])).collect();
        let mut w = StWriter::create(&part, gdecls.clone(), &metadata)?;
        let r = (|| -> Result<()> {
            for &i in group {
                let p = &picks[i];
                modeldive_core::stop::check()?;
                progress(done as f64 / total.max(1) as f64, &p.name);
                let numel: u64 = p.shape.iter().product();
                match p.q {
                    None => {
                        let step = 4u64 << 20;
                        let mut at = 0;
                        while at < numel {
                            let c = step.min(numel - at);
                            let x = p.read(source.as_ref(), at, c)?;
                            let mut b = Vec::with_capacity(x.len() * p.d.size());
                            encode(p.d, &x, &mut b);
                            w.part(&b)?;
                            at += c;
                        }
                        w.end()?;
                    }
                    Some(q) => {
                        let cols = p.shape.last().copied().unwrap_or(0);
                        if cols == 0 {
                            bail!("Tensor {} has zero columns and cannot be quantised", p.name);
                        }
                        let nrows = numel / cols;
                        let rows_per = ((8u64 << 20) / cols).max(1);
                        let mut sc = Vec::new();
                        let mut bi = Vec::new();
                        let mut r0 = 0;
                        while r0 < nrows {
                            modeldive_core::stop::check()?;
                            let nr = rows_per.min(nrows - r0);
                            let mut x = p.read(source.as_ref(), r0 * cols, nr * cols)?;
                            for v in x.iter_mut() {
                                *v = round_to(p.d, *v);
                            }
                            let qq = quantize(&x, q, p.d);
                            let mut b = Vec::with_capacity(qq.words.len() * 4);
                            qq.words.iter().for_each(|v| b.extend(v.to_le_bytes()));
                            w.part(&b)?;
                            sc.extend(qq.scales);
                            bi.extend(qq.biases);
                            r0 += nr;
                            progress((done as f64 + (r0 * cols) as f64 / numel as f64 * sizes[i] as f64) / total.max(1) as f64, &p.name);
                        }
                        w.end()?;
                        let mut b = Vec::new();
                        if q.mode == Mode::Affine {
                            encode(p.d, &sc, &mut b);
                            w.tensor(&b)?;
                            b.clear();
                            encode(p.d, &bi, &mut b);
                            w.tensor(&b)?;
                        } else {
                            b.extend(sc.iter().map(|&v| v as u8));
                            w.tensor(&b)?;
                        }
                        qn += numel;
                        qbytes += sizes[i];
                        let path = p.name.trim_end_matches(".weight").to_string();
                        if let Some(j) = &p.qjson {
                            overrides.push((path, j.clone()));
                        } else if o.recipe.is_some() && p.why == "recipe" {
                            // mlx-lm stores the predicate's dict as returned (no mode).
                            overrides.push((path, obj! { "group_size" => q.group as i64, "bits" => q.bits as i64 }));
                        } else if q != o.params || o.recipe.is_some() {
                            overrides.push((path, q.json()));
                        }
                    }
                }
                done += sizes[i];
            }
            Ok(())
        })();
        match r {
            Ok(()) => {
                written += w.finish()?;
                if let Err(e) = std::fs::rename(&part, &path) {
                    std::fs::remove_file(&part).ok();
                    return Err(e.into());
                }
                let fname = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model.safetensors".into());
                for &i in group {
                    for d in decls(&picks[i]) {
                        weight_map.push((d.name, fname.clone()));
                    }
                }
                files.push(path.to_string_lossy().to_string());
            }
            Err(e) => {
                drop(w);
                std::fs::remove_file(&part).ok();
                return Err(e);
            }
        }
    }
    if n > 1 {
        let index = obj! {
            "metadata" => obj! { "total_size" => total as i64 },
            "weight_map" => Json::Object(weight_map.into_iter().map(|(k, v)| (k, Json::Str(v))).collect()),
        };
        std::fs::write(out_dir.join("model.safetensors.index.json"), index.to_pretty())?;
    }
    // Picks that mlx-lm's predicate would quantise but we kept in float must say so per module.
    for p in &picks {
        if p.q.is_none() && quantisable(&p.name, &p.shape) && o.overrides.iter().any(|(pat, pp)| pp.is_none() && glob(pat, p.name.trim_end_matches(".weight"))) {
            overrides.push((p.name.trim_end_matches(".weight").to_string(), Json::Bool(false)));
        }
    }
    let src_dir = source.folder();
    copy_sidecars(&src_dir, out_dir);
    // A GGUF carries its tokenizer inside; mlx-lm needs tokenizer.json beside the weights.
    if src.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && !out_dir.join("tokenizer.json").exists() {
        let g = super::gguf_file::GgufFile::open(src)?;
        super::hfmeta::tokenizer_json_from_gguf(&g, out_dir)?;
    }
    let mut config = match std::fs::read_to_string(src_dir.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()) {
        Some(c) if src_dir != out_dir => c,
        _ => source.config(),
    };
    config.remove("modeldive_interleaved_rope");
    // mlx-lm takes the end-of-sequence ids from generation_config.json when it has them.
    if let Some(eos) = std::fs::read_to_string(src_dir.join("generation_config.json")).ok().and_then(|t| Json::parse(&t).ok()).and_then(|g| g.get("eos_token_id").cloned()) {
        config.insert("eos_token_id", eos);
    }
    config.remove("quantization_config");
    let mut qblock = o.params.json();
    if o.recipe.is_some() {
        // mlx-lm keeps the top-level defaults and lists every quantised module.
        qblock = obj! { "group_size" => o.params.group as i64, "bits" => o.params.bits as i64, "mode" => "affine" };
    }
    for (k, v) in overrides {
        qblock.insert(k, v);
    }
    if qn > 0 {
        config.insert("quantization", qblock.clone());
        config.insert("quantization_config", qblock);
    } else {
        config.remove("quantization");
    }
    if let Some(d) = o.dtype {
        config.insert("torch_dtype", match d {
            Dtype::BF16 => "bfloat16",
            Dtype::F16 => "float16",
            Dtype::F32 => "float32",
        });
    }
    std::fs::write(out_dir.join("config.json"), config.to_pretty())?;
    Ok(obj! {
        "format" => "mlx",
        "output" => out_dir.to_string_lossy().to_string(),
        "files" => Json::Array(files.into_iter().map(Json::Str).collect()),
        "tensors" => all.len() as i64,
        "bytes" => written as i64,
        "in_bytes" => source.tensors().iter().map(|t| t.nbytes).sum::<u64>() as i64,
        "bits_per_weight" => if qn > 0 { qbytes as f64 * 8.0 / qn as f64 } else { 0.0 },
        "tokenizer" => out_dir.join("tokenizer.json").exists() || out_dir.join("tokenizer.model").exists(),
        "seconds" => started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_three_bits_like_mlx() {
        // mx.quantize(arange(64), group_size=64, bits=3) → first word 0xb6db7fff, scale -9, bias 63.
        let x: Vec<f32> = (0..64).map(|v| v as f32).collect();
        let q = quantize(&x, Params { mode: Mode::Affine, group: 64, bits: 3 }, Dtype::F32);
        assert_eq!(q.words[0], 0xb6db7fff);
        assert_eq!(q.words[1], 0xdb6db76d);
        assert_eq!(q.scales[0], -9.0);
        assert_eq!(q.biases[0], 63.0);
        assert_eq!(q.words.len(), 6);
    }

    #[test]
    fn round_trips_all_modes() {
        let x: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0).collect();
        for p in [
            Params { mode: Mode::Affine, group: 32, bits: 8 },
            Params { mode: Mode::Affine, group: 64, bits: 5 },
            Params { mode: Mode::Mxfp4, group: 32, bits: 4 },
            Params { mode: Mode::Mxfp8, group: 32, bits: 8 },
            Params { mode: Mode::Nvfp4, group: 16, bits: 4 },
        ] {
            let q = quantize(&x, p, Dtype::F32);
            let y = dequantize(&q, x.len(), p);
            let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 0.8, "{p:?} {err}");
        }
        assert_eq!(from_fp8(to_fp8(1.5)), 1.5);
        assert_eq!(from_fp8(to_fp8(448.0)), 448.0);
    }
}
