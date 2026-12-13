//! Convert: the weights tools. Quantise to GGUF (llama.cpp presets and rules, importance
//! matrices, per-tensor recipes), check what quantising cost (KL divergence, top-1 agreement,
//! perplexity, error per layer and per tensor), pick types per tensor from that sensitivity and
//! keep it as a recipe, cast / dequantise / split / merge shards / edit metadata, merge models
//! and work with LoRA adapters. Every job streams (files larger than memory work), shows an
//! estimate before it starts, progress while it runs, can be cancelled, and lands in the results
//! store. The engine side is `modeldive_engine::weights`.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Json};
use modeldive_engine::weights::ops;
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{ButtonKind, Font, Ui};

use super::{error, segmented, stat, ActionSpec, Section, View};
use crate::components::{act, pill_width, small_pill};
use crate::jobs::Job;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::{Ctx, ModelKind};

const TABS: [&str; 6] = [mark("Quantise"), mark("Fidelity"), mark("Mixed precision"), mark("Files"), mark("Merge"), mark("LoRA")];
const PRESETS: [&str; 25] = ["Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q3_K_M", "Q3_K_S", "Q2_K", "IQ4_NL", "IQ4_XS", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S", "TQ2_0", "TQ1_0", "F16", "BF16"];
const TYPES: [&str; 22] = ["F32", "F16", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "IQ4_NL", "IQ4_XS", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S", "Q5_0", "Q4_0", "TQ2_0", "TQ1_0"];
/// Output formats of the Quantise tab.
const FORMATS: [&str; 3] = ["GGUF", "MLX", "Hugging Face"];
/// Hugging Face quantised layouts (format 2): method, bits, group, FP8 scheme.
const HQ_METHODS: [&str; 12] = ["gptq", "awq", "rtn", "fp8", "nf4", "fp4", "int8", "hqq", "smoothquant", "w4a16", "exl2", "quip#"];
const HQ_NAMES: [&str; 12] = ["GPTQ", "AWQ", mark("RTN (GPTQ layout)"), "FP8", "bitsandbytes NF4", "bitsandbytes FP4", "bitsandbytes int8", "HQQ", mark("SmoothQuant W8A8"), mark("compressed-tensors int (W4A16 / W8A16)"), mark("EXL2 (exllamav2, mixed bits)"), mark("QuIP# (E8P lattice, 2 bits)")];
/// EXL2 target bits per weight.
const HQ_BPW: [&str; 8] = ["2.5", "3.0", "3.5", "4.0", "4.65", "5.0", "6.0", "8.0"];
/// GPTQ / RTN take 2, 4, 8; HQQ all five.
const HQ_BITS: [&str; 5] = ["1", "2", "3", "4", "8"];
const HQ_GROUPS: [&str; 4] = ["32", "64", "128", "-1"];
const HQ_FP8: [&str; 5] = ["channel", "tensor", "block", "block-hf", "e5m2"];
const MLX_MODES: [&str; 4] = ["affine", "mxfp4", "mxfp8", "nvfp4"];
const MLX_BITS: [&str; 6] = ["2", "3", "4", "5", "6", "8"];
const MLX_GROUPS: [&str; 3] = ["32", "64", "128"];
/// mlx-lm's mixed recipes (empty = one width everywhere).
const MLX_MIXED: [&str; 5] = ["", "mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"];
const MLX_TYPES: [&str; 7] = ["2", "3", "4", "5", "6", "8", "float"];

/// Which tools can load an output (shown under the chooser).
fn runs_in(format: usize, preset: &str) -> String {
    if format == 1 {
        return tr("Runs in: mlx-lm, LM Studio (MLX engine) and ModelDive. Not llama.cpp or Ollama.");
    }
    if format == 2 {
        return match preset {
            "gptq" | "rtn" => tr("Runs in: transformers (with GPTQModel), vLLM, SGLang, TGI, ExLlama and ModelDive (GPTQ v1 layout)."),
            "awq" => tr("Runs in: transformers, vLLM, SGLang, TGI and AutoAWQ (GEMM layout), and ModelDive."),
            "fp8" => tr("Runs in: vLLM, SGLang and transformers (compressed-tensors or fine-grained FP8), and ModelDive. Fast FP8 kernels need a recent NVIDIA GPU."),
            "w4a16" => tr("Runs in: vLLM and SGLang (Marlin / Machete kernels), transformers with compressed-tensors, and ModelDive."),
            "smoothquant" => tr("Runs in: vLLM and SGLang (W8A8 int8 kernels), transformers with compressed-tensors, and ModelDive."),
            "hqq" => tr("Runs in: transformers with hqq (HqqConfig layout) and ModelDive."),
            "exl2" => tr("Runs in: exllamav2 / TabbyAPI (NVIDIA GPUs) and ModelDive."),
            "quip#" => tr("Runs in: quip-sharp's QuantizedLinear (NVIDIA GPUs) and ModelDive; the layout is per linear, not fused q/k/v."),
            _ => tr("Runs in: transformers with bitsandbytes (CUDA, CPU, Apple GPU) and ModelDive."),
        };
    }
    match preset {
        "TQ1_0" | "TQ2_0" => tr("Runs in: llama.cpp (CPU and Metal) and ModelDive. Ternary types suit models trained for them (BitNet-style); others lose a lot."),
        p if p.starts_with("IQ1") || p.starts_with("IQ2") || p == "IQ3_XXS" => tr("Runs in: llama.cpp, LM Studio, Ollama, Jan and ModelDive. Needs an importance matrix (Compute one above); below 3 bits quality drops fast."),
        _ => tr("Runs in: llama.cpp, LM Studio, Ollama, Jan and ModelDive."),
    }
}
const FILE_OPS: [&str; 4] = [mark("Cast"), mark("Split"), mark("Metadata"), mark("Rename / strip")];
const DTYPES: [&str; 3] = ["bf16", "f16", "f32"];
const METHODS: [&str; 6] = ["linear", "slerp", "task_arithmetic", "ties", "dare_ties", "dare_linear"];
const LORA_MODES: [&str; 3] = ["merge", "extract", "resize"];
const LORA_NAMES: [&str; 3] = [mark("Merge into a model"), mark("Extract from a fine-tune"), mark("Change the rank")];
/// Why a tensor got its type (from the engine's plan).
const WHY: [&str; 19] = [mark("untied by the rotation (a copy of the rotated embeddings)"), mark("preset"), mark("kept (not a matrix)"), mark("output: higher precision"), mark("attn_v bump"), mark("ffn_down bump"), mark("attn_output bump"), mark("output type"), mark("embedding type"), mark("recipe"), mark("fallback (row length)"), mark("token_embd: Q4_K"), mark("token_embd: i-quant rule"), mark("attn_q/k: i-quant rule"), mark("attn_qkv bump"), mark("ffn_up/gate: i-quant rule"), mark("model rule"), mark("override"), mark("kept (override)")];

fn why(w: &str) -> String {
    WHY.iter().find(|x| **x == w).map(|x| tr(x)).unwrap_or_else(|| w.to_string())
}
const TAB_IDS: [&str; 6] = ["quantise", "fidelity", "mixed", "files", "merge", "lora"];

pub struct Convert {
    tab: usize,
    input: String,
    output: String,
    /// The output was chosen by the user (typed, picked or given to an action): changing the
    /// preset, format or dtype then keeps it instead of putting back the default name.
    output_custom: bool,
    preset: usize,
    imatrix: String,
    overrides: Vec<(String, String)>,
    new_pattern: String,
    new_type: usize,
    recipe: String,
    plan: Option<Job<Json>>,
    plan_key: String,
    job: Option<Job<Json>>,
    job_op: String,
    last: Option<(String, Result<Json, String>)>,
    fid_base: String,
    fid_quant: String,
    fid: Option<Json>,
    /// Parity check after a conversion (ROADMAP E22): on by default.
    auto_parity: bool,
    parity: Option<Json>,
    parity_tol: (f64, f64),
    mixed: Vec<(String, String, f64, i64)>,
    file_op: usize,
    dtype: usize,
    shard: String,
    meta: Option<Json>,
    meta_key: String,
    meta_value: String,
    edits: Vec<(String, String)>,
    rename: String,
    strip: String,
    method: usize,
    models: String,
    base: String,
    t: f32,
    density: f32,
    lora_mode: usize,
    lora_a: String,
    lora_b: String,
    rank: f32,
    table: crate::components::table::Table,
    model_path: String,
    format: usize,
    hq_method: usize,
    hq_bits: usize,
    hq_group: usize,
    hq_fp8: usize,
    hq_act: bool,
    hq_sym: bool,
    /// Hadamard rotation before quantising.
    hq_rot: bool,
    /// bitsandbytes double quantisation; GPTQ / AWQ sequential calibration.
    hq_dq: bool,
    hq_seq: bool,
    /// GPTQ true_sequential: module order inside each layer too.
    hq_tseq: bool,
    /// EXL2 target bits per weight (index into HQ_BPW).
    hq_bpw: usize,
    mlx_mode: usize,
    mlx_bits: usize,
    mlx_group: usize,
    mlx_mixed: usize,
    mlx_overrides: Vec<(String, String)>,
    new_mlx_type: usize,
    /// Pending OS file picker target: 1 = Input, 2 = Output, 3 = Imatrix.
    pick_target: Option<u8>,
    /// Cached saved recipes from `recipes_dir()` (avoids disk walks every frame).
    saved_recipes: Option<Vec<(String, Json)>>,
    /// Background metadata read job & the input path it was started for (avoids UI-thread stalls and error retry loops).
    meta_job: Option<Job<Json>>,
    meta_for: String,
    advanced: bool,
}

impl Default for Convert {
    fn default() -> Self {
        Convert {
            tab: 0,
            input: String::new(),
            output: String::new(),
            output_custom: false,
            preset: 4,
            imatrix: String::new(),
            overrides: Vec::new(),
            new_pattern: String::new(),
            new_type: 4,
            recipe: String::new(),
            plan: None,
            plan_key: String::new(),
            job: None,
            job_op: String::new(),
            last: None,
            fid_base: String::new(),
            fid_quant: String::new(),
            fid: None,
            auto_parity: std::env::var("MODELDIVE_CONVERT_PARITY").map_or(true, |v| v != "0"),
            parity: None,
            parity_tol: (0.1, 0.85),
            mixed: Vec::new(),
            file_op: 0,
            dtype: 0,
            shard: String::new(),
            meta: None,
            meta_key: String::new(),
            meta_value: String::new(),
            edits: Vec::new(),
            rename: String::new(),
            strip: String::new(),
            method: 0,
            models: String::new(),
            base: String::new(),
            t: 0.5,
            density: 0.5,
            lora_mode: 0,
            lora_a: String::new(),
            lora_b: String::new(),
            rank: 16.0,
            table: Default::default(),
            model_path: String::new(),
            format: 0,
            hq_method: 0,
            hq_bits: 3,
            hq_group: 2,
            hq_fp8: 0,
            hq_act: false,
            hq_sym: true,
            hq_rot: false,
            hq_dq: false,
            hq_seq: false,
            hq_tseq: false,
            hq_bpw: 3,
            mlx_mode: 0,
            mlx_bits: 2,
            mlx_group: 1,
            mlx_mixed: 0,
            mlx_overrides: Vec::new(),
            new_mlx_type: 4,
            pick_target: None,
            saved_recipes: None,
            meta_job: None,
            meta_for: String::new(),
            advanced: false,
        }
    }
}

fn out_dir() -> PathBuf {
    crate::settings::dir().join("converted")
}

fn recipes_dir() -> PathBuf {
    crate::settings::dir().join("recipes")
}

fn stem(p: &str) -> String {
    let path = Path::new(p);
    let name = if path.is_dir() || path.extension().is_none() { path.file_name() } else { path.file_stem() };
    name.map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into())
}

fn s<'a>(j: &'a Json, k: &str) -> &'a str {
    j.get(k).and_then(Json::as_str).unwrap_or("")
}

fn f(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(0.0)
}

fn bytes(v: f64) -> String {
    crate::util::bytes(v)
}

fn seconds(v: f64) -> String {
    if v < 90.0 {
        trf("{} s", &[&format!("{v:.0}")])
    } else {
        trf("{} min", &[&format!("{:.1}", v / 60.0)])
    }
}

impl Convert {
    fn sync_paths(&mut self, ctx: &Ctx) {
        let Some(m) = ctx.model.as_ref() else { return };
        let p = m.path.to_string_lossy().to_string();
        if p != self.model_path {
            self.model_path = p.clone();
            self.input = p.clone();
            self.fid_base = p.clone();
            self.base = p.clone();
            self.lora_a = p.clone();
            self.output.clear();
            self.output_custom = false;
            self.meta = None;
            self.plan = None;
        }
        if self.output.is_empty() {
            self.reset_output();
        }
    }

    /// Put back the default output name unless the user chose the output.
    fn reset_output(&mut self) {
        if !self.output_custom || self.output.is_empty() {
            self.output = self.default_output();
        }
    }

    /// The user chose this output (an empty one goes back to the default name).
    fn choose_output(&mut self, o: String) {
        self.output_custom = !o.is_empty();
        self.output = o;
        if self.output.is_empty() {
            self.output = self.default_output();
        }
    }

    fn default_output(&self) -> String {
        let name = stem(&self.input);
        let file = match self.tab {
            0 if self.format == 1 => match self.mlx_mode {
                0 if self.mlx_mixed > 0 => format!("{name}-mlx-{}", MLX_MIXED[self.mlx_mixed]),
                0 => format!("{name}-mlx-{}bit-g{}", MLX_BITS[self.mlx_bits], MLX_GROUPS[self.mlx_group]),
                m => format!("{name}-mlx-{}", MLX_MODES[m]),
            },
            0 if self.format == 2 => format!("{name}-{}", self.hq_label().to_ascii_lowercase().replace(' ', "-")),
            0 => format!("{name}-{}.gguf", PRESETS[self.preset]),
            3 if self.file_op == 0 && self.input.ends_with(".gguf") => format!("{name}-{}", DTYPES[self.dtype]),
            3 if self.input.ends_with(".gguf") => format!("{name}-edited.gguf"),
            3 => format!("{name}-{}", DTYPES[self.dtype]),
            4 => format!("{name}-{}", METHODS[self.method]),
            5 => format!("{name}-lora-{}", LORA_MODES[self.lora_mode]),
            _ => format!("{name}-out"),
        };
        out_dir().join(file).to_string_lossy().to_string()
    }

    fn hq_label(&self) -> String {
        let m = HQ_METHODS[self.hq_method];
        let base = match m {
            "gptq" | "rtn" => format!("{m} {}b g{}{}", HQ_BITS[self.hq_bits], HQ_GROUPS[self.hq_group].replace("-1", "ch"), if self.hq_act && m == "gptq" { " act" } else { "" }),
            "awq" => format!("awq 4b g{}", HQ_GROUPS[self.hq_group].replace("-1", "128")),
            "fp8" => format!("fp8 {}", HQ_FP8[self.hq_fp8]),
            "hqq" => format!("hqq {}b g{}", HQ_BITS[self.hq_bits], HQ_GROUPS[self.hq_group].replace("-1", "64")),
            "smoothquant" => "smoothquant w8a8".into(),
            "w4a16" => format!("w{}a16 g{}", if HQ_BITS[self.hq_bits] == "8" { "8" } else { "4" }, HQ_GROUPS[self.hq_group].replace("-1", "ch")),
            "exl2" => format!("exl2 {}bpw", HQ_BPW[self.hq_bpw]),
            "quip#" => "quip# e8p".into(),
            _ => m.to_string(),
        };
        let mut label = base;
        if self.hq_rot && !matches!(m, "smoothquant" | "exl2" | "quip#") {
            label.push_str(" rot");
        }
        if self.hq_seq && !self.hq_rot && matches!(m, "gptq" | "awq") {
            label.push_str(if self.hq_tseq && m == "gptq" { " tseq" } else { " seq" });
        }
        if self.hq_dq && matches!(m, "nf4" | "fp4") {
            label.push_str(" dq");
        }
        label
    }

    fn recipe_json(&self) -> Json {
        if self.format == 2 {
            let m = HQ_METHODS[self.hq_method];
            let mut j = obj! { "format" => "hf", "method" => m };
            match m {
                "gptq" | "rtn" => {
                    j.insert("bits", HQ_BITS[self.hq_bits].parse::<i64>().unwrap_or(4));
                    j.insert("group_size", HQ_GROUPS[self.hq_group].parse::<i64>().unwrap_or(128));
                    j.insert("sym", self.hq_sym);
                    j.insert("desc_act", self.hq_act);
                }
                "awq" => {
                    j.insert("group_size", HQ_GROUPS[self.hq_group].parse::<i64>().unwrap_or(128).max(32));
                }
                "w4a16" => {
                    j.insert("bits", if HQ_BITS[self.hq_bits] == "8" { 8 } else { 4 });
                    j.insert("group_size", HQ_GROUPS[self.hq_group].parse::<i64>().unwrap_or(128));
                }
                "nf4" | "fp4" => {
                    j.insert("double_quant", self.hq_dq);
                }
                "hqq" => {
                    j.insert("bits", HQ_BITS[self.hq_bits].parse::<i64>().unwrap_or(4));
                    let g = HQ_GROUPS[self.hq_group].parse::<i64>().unwrap_or(64);
                    j.insert("group_size", if g <= 0 { 64 } else { g });
                }
                "exl2" => {
                    j.insert("bits", HQ_BPW[self.hq_bpw].parse::<f64>().unwrap_or(4.0));
                }
                "fp8" => match HQ_FP8[self.hq_fp8] {
                    "block-hf" => j.insert("layout", "hf"),
                    "e5m2" => j.insert("fp8_format", "e5m2"),
                    sch => j.insert("fp8_scheme", sch),
                },
                _ => {}
            }
            if self.hq_rot && !matches!(m, "smoothquant" | "exl2" | "quip#") {
                j.insert("rotate", true);
            }
            if self.hq_seq && matches!(m, "gptq" | "awq") && !self.hq_rot {
                j.insert("sequential", true);
                if self.hq_tseq && m == "gptq" {
                    j.insert("true_sequential", true);
                }
            }
            return j;
        }
        if self.format == 1 {
            let mut j = obj! {
                "format" => "mlx",
                "mode" => MLX_MODES[self.mlx_mode],
                "overrides" => Json::Array(self.mlx_overrides.iter().map(|(p, t)| obj! { "pattern" => p.as_str(), "type" => t.as_str() }).collect()),
            };
            if self.mlx_mode == 0 {
                j.insert("bits", MLX_BITS[self.mlx_bits].parse::<i64>().unwrap_or(4));
                j.insert("group_size", MLX_GROUPS[self.mlx_group].parse::<i64>().unwrap_or(64));
                if self.mlx_mixed > 0 {
                    j.insert("mixed", MLX_MIXED[self.mlx_mixed]);
                }
            }
            return j;
        }
        obj! {
            "preset" => PRESETS[self.preset],
            "imatrix" => self.imatrix.as_str(),
            "overrides" => Json::Array(self.overrides.iter().map(|(p, t)| obj! { "pattern" => p.as_str(), "type" => t.as_str() }).collect()),
        }
    }

    fn quant_args(&self) -> Json {
        let mut a = self.recipe_json();
        a.insert("input", self.input.as_str());
        a.insert("output", self.output.as_str());
        a
    }

    fn plan_op(&self) -> &'static str {
        if self.format == 2 {
            "hfquant_plan"
        } else if self.format == 1 {
            "mlx_plan"
        } else {
            "plan"
        }
    }

    fn mlx_label(&self) -> String {
        match self.mlx_mode {
            0 if self.mlx_mixed > 0 => MLX_MIXED[self.mlx_mixed].to_string(),
            0 => format!("{}-bit, group {}", MLX_BITS[self.mlx_bits], MLX_GROUPS[self.mlx_group]),
            m => MLX_MODES[m].to_string(),
        }
    }

    fn running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    /// Start a weights operation as a cancellable job.
    fn start(&mut self, op: &str, args: Json, label: String) -> String {
        if self.running() {
            return tr("Another conversion is running; wait for it or cancel it.");
        }
        let op_s = op.to_string();
        let model_job = matches!(op, "imatrix" | "kld" | "parity");
        let run = move |p: &crate::jobs::Progress| -> Result<Json, String> {
            let pr = |k: f64, m: &str| p.set(k as f32, m.to_string());
            ops::run(&op_s, &args, &pr).map_err(|e| e.to_string())
        };
        let job = if model_job { Job::spawn_model(run) } else { Job::spawn(run) };
        self.job = Some(job.named(&label));
        self.job_op = op.to_string();
        self.last = None;
        label
    }

    fn collect(&mut self, ctx: &Ctx) {
        let Some(job) = self.job.as_mut() else { return };
        let Some(r) = job.done().cloned() else { return };
        let op = self.job_op.clone();
        if let Ok(j) = &r {
            let model = ctx.model.as_ref().map(|m| m.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()).unwrap_or_default();
            let (title, metrics): (String, Vec<(String, f64)>) = match op.as_str() {
                "hfquant" => (format!("HF {}", self.hq_label()), vec![("out_bytes".into(), f(j, "bytes")), ("bits_per_weight".into(), f(j, "bits_per_weight")), ("seconds".into(), f(j, "seconds"))]),
                "mlx" => (format!("MLX {}", self.mlx_label()), vec![("out_bytes".into(), f(j, "bytes")), ("bits_per_weight".into(), f(j, "bits_per_weight")), ("seconds".into(), f(j, "seconds"))]),
                "quantize" => (format!("Quantise {}", s(j, "preset")), vec![("out_bytes".into(), f(j, "out_bytes")), ("bits_per_weight".into(), f(j, "bits_per_weight")), ("seconds".into(), f(j, "seconds"))]),
                "parity" => (format!("Parity {}", s(j, "verdict")), vec![("kld_mean".into(), f(j, "kld_mean")), ("top1_agreement".into(), f(j, "top1_agreement")), ("logit_max_diff".into(), f(j, "logit_max_diff")), ("pass".into(), if j.get("pass").and_then(Json::as_bool) == Some(true) { 1.0 } else { 0.0 })]),
                "kld" => ("KL divergence".into(), vec![("kld_mean".into(), f(j, "kld_mean")), ("kld_p99".into(), f(j, "kld_p99")), ("top1_agreement".into(), f(j, "top1_agreement")), ("ppl_base".into(), f(j, "ppl_base")), ("ppl_quant".into(), f(j, "ppl_quant"))]),
                other => (other.to_string(), vec![("seconds".into(), f(j, "seconds"))]),
            };
            let mut rec = crate::results::Record::new(&format!("convert.{op}"), &model, &title, metrics);
            rec.detail = j.clone();
            crate::results::append(&rec);
            if op == "kld" {
                self.fid = Some(j.clone());
                self.mixed_from(j);
            }
            if op == "meta_read" {
                self.meta = Some(j.clone());
            }
            if op == "parity" {
                self.parity = Some(j.clone());
            }
            if op == "quantize" || op == "mlx" || op == "hfquant" {
                self.fid_quant = s(j, "output").to_string();
                self.fid_base = self.input.clone();
            }
        }
        let converted = match (&r, op.as_str()) {
            (Ok(j), "quantize" | "mlx" | "hfquant" | "cast" | "meta_edit") => Some(if s(j, "output").is_empty() { self.output.clone() } else { s(j, "output").to_string() }),
            _ => None,
        };
        if op == "parity" {
            if let Err(e) = &r {
                self.parity = Some(obj! { "verdict" => "not_checked", "error" => e.as_str() });
            }
        }
        self.last = Some((op, r));
        self.job = None;
        if let Some(out) = converted {
            if self.auto_parity && !out.is_empty() && Path::new(&out).exists() {
                self.start_parity(self.input.clone(), out);
            }
        }
    }

    /// Run the original and the converted model on the same tokens (ROADMAP E22).
    fn start_parity(&mut self, base: String, converted: String) -> String {
        self.parity = Some(obj! { "verdict" => "running", "base" => base.as_str(), "converted" => converted.as_str() });
        let a = obj! { "base" => base.as_str(), "converted" => converted.as_str(), "chunks" => 2, "ctx" => 256, "kl_tol" => self.parity_tol.0, "top1_min" => self.parity_tol.1 };
        let keep = self.last.clone();
        let said = self.start("parity", a, tr("Checking parity with the original"));
        self.last = keep;
        said
    }

    /// Sensitivity table for the mixed-precision picker, from a fidelity report's tensor errors.
    fn mixed_from(&mut self, j: &Json) {
        let Some(Json::Array(rows)) = j.get("tensors") else { return };
        self.mixed = rows
            .iter()
            .map(|r| {
                let e = r.get("weighted_rel_rmse").and_then(Json::as_f64).unwrap_or_else(|| f(r, "rel_rmse"));
                (s(r, "name").to_string(), s(r, "type").to_string(), e, r.get("params").and_then(Json::as_i64).unwrap_or(0))
            })
            .collect();
    }

    fn set_override(&mut self, pattern: &str, ty: &str) {
        self.overrides.retain(|(p, _)| p != pattern);
        if !ty.is_empty() {
            self.overrides.push((pattern.to_string(), ty.to_string()));
        }
        self.plan = None;
    }

    fn load_recipe(&mut self, j: &Json) {
        if s(j, "format") == "hf" {
            self.format = 2;
            let pos = |list: &[&str], v: String| list.iter().position(|x| *x == v);
            let num = |k: &str| j.get(k).and_then(Json::as_i64).map(|v| v.to_string()).unwrap_or_default();
            self.hq_method = pos(&HQ_METHODS, s(j, "method").to_string()).unwrap_or(0);
            self.hq_bits = pos(&HQ_BITS, num("bits")).unwrap_or(3);
            self.hq_group = pos(&HQ_GROUPS, num("group_size")).unwrap_or(2);
            self.hq_sym = j.get("sym").and_then(Json::as_bool).unwrap_or(true);
            self.hq_act = j.get("desc_act").and_then(Json::as_bool).unwrap_or(false);
            self.hq_rot = j.get("rotate").and_then(Json::as_bool).unwrap_or(false);
            self.hq_dq = j.get("double_quant").and_then(Json::as_bool).unwrap_or(false);
            self.hq_seq = j.get("sequential").and_then(Json::as_bool).unwrap_or(false);
            self.hq_tseq = j.get("true_sequential").and_then(Json::as_bool).unwrap_or(false);
            self.hq_seq |= self.hq_tseq;
            if let Some(b) = j.get("bits").and_then(Json::as_f64) {
                if let Some(k) = HQ_BPW.iter().position(|x| x.parse::<f64>().ok() == Some(b)) {
                    self.hq_bpw = k;
                }
            }
            self.hq_fp8 = if s(j, "layout") == "hf" { 3 } else if s(j, "fp8_format") == "e5m2" { 4 } else { pos(&HQ_FP8, s(j, "fp8_scheme").to_string()).unwrap_or(0) };
            self.plan = None;
            return;
        }
        if s(j, "format") == "mlx" {
            self.format = 1;
            let pos = |list: &[&str], v: String| list.iter().position(|x| *x == v);
            self.mlx_mode = pos(&MLX_MODES, s(j, "mode").to_string()).unwrap_or(0);
            let num = |k: &str| j.get(k).and_then(Json::as_i64).map(|v| v.to_string()).unwrap_or_default();
            self.mlx_bits = pos(&MLX_BITS, num("bits")).unwrap_or(2);
            self.mlx_group = pos(&MLX_GROUPS, num("group_size")).unwrap_or(1);
            self.mlx_mixed = pos(&MLX_MIXED, s(j, "mixed").to_string()).unwrap_or(0);
            self.mlx_overrides = match j.get("overrides") {
                Some(Json::Array(v)) => v.iter().map(|o| (s(o, "pattern").to_string(), s(o, "type").to_string())).collect(),
                _ => Vec::new(),
            };
            self.plan = None;
            return;
        }
        self.format = 0;
        if let Some(p) = j.get("preset").and_then(Json::as_str).and_then(|p| PRESETS.iter().position(|x| *x == p)) {
            self.preset = p;
        }
        self.imatrix = s(j, "imatrix").to_string();
        self.overrides = match j.get("overrides") {
            Some(Json::Array(v)) => v.iter().map(|o| (s(o, "pattern").to_string(), s(o, "type").to_string())).collect(),
            _ => Vec::new(),
        };
        self.plan = None;
    }
}

impl Convert {
    fn as_pipeline(&self, _ctx: &Ctx) -> crate::pipeline::Pipeline {
        crate::pipeline::recipes::convert(&self.input, &self.output, &self.recipe_json())
    }
}

impl View for Convert {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Convert")
    }
    fn group(&self) -> &'static str {
        mark("Convert")
    }
    fn hint(&self) -> &'static str {
        mark("Quantise to GGUF, measure what it costs, cast, split, edit metadata, merge models and LoRA adapters")
    }
    fn section(&self) -> Section {
        Section::Convert
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.running() || self.plan.as_ref().is_some_and(|p| p.result.is_none())
    }
    fn wants_path(&self) -> bool {
        self.pick_target.is_some()
    }
    fn cancel_path(&mut self) {
        self.pick_target = None;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        match self.pick_target.take() {
            Some(1) => {
                self.input = path.to_string();
                self.fid_base = path.to_string();
                if !self.output_custom {
                    self.output = self.default_output();
                }
                self.plan = None;
                self.meta = None;
            }
            Some(3) => {
                self.imatrix = path.to_string();
                self.plan = None;
            }
            _ => {}
        }
    }
    fn save_to(&mut self, _ctx: &mut Ctx, path: &str) {
        if self.pick_target.take() == Some(2) {
            self.choose_output(path.to_string());
        }
    }
    fn reset(&mut self) {
        let tab = self.tab;
        let advanced = self.advanced;
        *self = Convert { tab, advanced, ..Default::default() };
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut c = format!("Convert view, {} tab. Input {}; output {}; preset {}; {} recipe overrides.", TABS[self.tab], self.input, self.output, PRESETS[self.preset], self.overrides.len());
        if let Some(fj) = &self.fid {
            c.push_str(&format!(" Last fidelity: KL mean {:.4}, p99 {:.4}, top-1 {:.1}%, perplexity {:.3} → {:.3}.", f(fj, "kld_mean"), f(fj, "kld_p99"), f(fj, "top1_agreement") * 100.0, f(fj, "ppl_base"), f(fj, "ppl_quant")));
        }
        if self.running() {
            c.push_str(&format!(" Running: {}.", self.job_op));
        }
        match self.plan.as_ref().and_then(|p| p.result.as_ref()) {
            Some(Ok(p)) => {
                let est = p.get("estimate").cloned().unwrap_or(Json::Null);
                c.push_str(&format!(" Plan: output about {} bytes, memory about {} bytes, about {:.1} s.", f(p, "out_bytes") as u64, f(&est, "ram_bytes") as u64, f(&est, "seconds")));
            }
            Some(Err(e)) => c.push_str(&format!(" Plan failed: {e}.")),
            None => {}
        }
        c
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let (k, msg) = self.job.as_ref().map(|j| j.progress.get()).unwrap_or_default();
        obj! {
            "tab" => TAB_IDS[self.tab],
            "input" => self.input.as_str(),
            "output" => self.output.as_str(),
            "recipe" => self.recipe_json(),
            "running" => if self.running() { Json::Str(self.job_op.clone()) } else { Json::Null },
            "progress" => k as f64,
            "progress_message" => msg,
            "last" => match &self.last {
                Some((op, Ok(j))) => obj! { "op" => op.as_str(), "result" => j.clone() },
                Some((op, Err(e))) => obj! { "op" => op.as_str(), "error" => e.as_str() },
                None => Json::Null,
            },
            "fidelity" => self.fid.clone().unwrap_or(Json::Null),
            "parity" => self.parity.clone().unwrap_or(Json::Null),
            "auto_parity" => self.auto_parity,
            "plan" => match self.plan.as_ref().and_then(|p| p.result.as_ref()) {
                Some(Ok(p)) => obj! { "out_bytes" => p.get("out_bytes").cloned().unwrap_or(Json::Null), "estimate" => p.get("estimate").cloned().unwrap_or(Json::Null), "tensors" => p.get("tensors").and_then(Json::as_array).map(|a| a.len() as i64).map(Json::from).unwrap_or(Json::Null) },
                Some(Err(e)) => obj! { "error" => e.as_str() },
                None => Json::Null,
            },
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        let res = t("object", "tab, input, output, recipe {preset, imatrix, overrides [{pattern, type}]} or for MLX {format: mlx, mode, bits, group_size, mixed, overrides}, running (op or null), progress, last {op, result | error}, fidelity (KL report).");
        vec![
            ActionSpec::new("open_in_canvas", mark("Open in canvas"), "Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block.").returns("data", crate::catalog::spec::t("object", "The view's state.")),
            ActionSpec::new("tab", mark("Show a Convert tab"), "Switch the Convert view to one of its tabs: quantise, fidelity, mixed (per-tensor precision), files (cast, split, metadata, rename), merge, lora.").choice("tab", "The tab.", &TAB_IDS).req().returns("data", res.clone()),
            ActionSpec::new("paths", mark("Set input and output"), "Set the input model (safetensors file or folder, or a GGUF) and the output path used by the Convert view's next job.").path("input", "Input model path.").path("output", "Output path (a .gguf file for quantising; a folder or .safetensors for casts and merges).").returns("data", res.clone()),
            ActionSpec::new("format", mark("Choose the output format"), "Choose what the Quantise tab writes: GGUF (llama.cpp) or MLX (an mlx-lm folder: config.json with a quantization block, packed uint32 weights with scales and biases, tokenizer files).").choice("format", "gguf, mlx or hugging face (GPTQ / AWQ / FP8 / bitsandbytes folders).", &["gguf", "mlx", "hugging face"]).req().returns("data", res.clone()),
            ActionSpec::new("hf_options", mark("Set the Hugging Face quantisation options"), "Hugging Face quantised folders: method (gptq, awq, rtn, fp8, nf4, fp4, int8, hqq, smoothquant, w4a16, exl2, quip#), bits (2, 4, 8 for gptq/rtn; 1, 2, 3, 4, 8 for hqq), bpw (exl2 target: 2.5, 3.0, 3.5, 4.0, 4.65, 5.0, 6.0, 8.0), group_size (32, 64, 128, -1 = per channel), fp8 (channel, tensor, block, block-hf, e5m2), sym, desc_act. Selects the Hugging Face format.").choice("method", "Quantisation method.", &HQ_METHODS).choice("bits", "Bits (GPTQ / RTN / HQQ).", &HQ_BITS).choice("bpw", "EXL2 target bits per weight.", &HQ_BPW).choice("group_size", "Group size.", &HQ_GROUPS).choice("fp8", "FP8 scales / layout.", &HQ_FP8).bool("sym", "Symmetric (GPTQ).").bool("desc_act", "Act-order (GPTQ).").bool("rotate", "Hadamard rotation first (Llama-style decoders; not with smoothquant).").bool("double_quant", "bitsandbytes 4-bit: double-quantise the absmax.").bool("sequential", "GPTQ / AWQ: calibrate layer by layer on the quantised earlier layers.").bool("true_sequential", "GPTQ: also order q/k/v, o_proj, gate/up, down_proj inside each layer (implies sequential).").returns("data", res.clone()),
            ActionSpec::new("mlx_options", mark("Set the MLX options"), "MLX output: mode (affine, mxfp4, mxfp8, nvfp4), bits (2, 3, 4, 5, 6, 8; affine), group_size (32, 64, 128; affine), mixed (mlx-lm's mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6, or empty), and an optional per-module rule: pattern (glob on Hugging Face module names) with type (bits or float; empty removes it). Selects the MLX format.").choice("mode", "Quantisation mode.", &MLX_MODES).choice("bits", "Bits per weight (affine).", &MLX_BITS).choice("group_size", "Values per scale (affine).", &MLX_GROUPS).choice("mixed", "mlx-lm mixed recipe, or empty.", &MLX_MIXED).str("pattern", "Module glob for a rule, e.g. model.layers.*.mlp.down_proj.").str("type", "2, 3, 4, 5, 6, 8 or float; empty removes the rule.").returns("data", res.clone()),
            ActionSpec::new("preset", mark("Choose a quantisation preset"), "Choose the llama.cpp quantisation preset (file type) for the next quantisation: Q8_0, Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S, Q3_K_M, Q3_K_S, Q2_K, IQ4_NL, IQ4_XS, IQ3_M, IQ3_S, IQ3_XS, IQ3_XXS, IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, TQ2_0, TQ1_0, F16 or BF16 (IQ1/IQ2 and IQ3_XXS need an importance matrix).").choice("preset", "The preset.", &PRESETS).req().returns("data", res.clone()),
            ActionSpec::new("override", mark("Set a tensor's type"), "Add a per-tensor rule to the recipe: tensors whose GGUF name matches the pattern (glob with *, e.g. blk.*.ffn_down.weight) get this type. An empty type removes the rule.").str("pattern", "Glob on GGUF tensor names.").req().str("type", "F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, Q5_0, Q4_0, TQ2_0 or TQ1_0; empty to remove.").returns("data", res.clone()),
            ActionSpec::new("imatrix_file", mark("Use an importance matrix"), "Use an importance matrix file (llama.cpp .dat or imatrix.gguf) in the next quantisation; empty for none.").path("file", "The imatrix file.").returns("data", res.clone()),
            ActionSpec::new("save_recipe", mark("Save the recipe"), "Save the current recipe (preset, importance matrix, per-tensor rules) under a name to reuse it later.").str("name", "The recipe's name.").req().returns("data", res.clone()),
            ActionSpec::new("load_recipe", mark("Load a recipe"), "Load a saved recipe by name into the Convert view.").str("name", "The recipe's name.").req().returns("data", res.clone()),
            ActionSpec::new("plan", mark("Plan the quantisation"), "Work out each tensor's type (llama.cpp's rules plus the recipe), the output size, memory and time, without writing anything.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("quantize", mark("Quantise"), "Quantise the input model with the current recipe — to GGUF, or to an MLX folder when the format is MLX (streamed; cancellable). The result lands in the results store.").path("input", "Input model (defaults to the view's input).").path("output", "Output .gguf (defaults to the view's output).").choice("preset", "Preset (defaults to the view's).", &PRESETS).long().returns("data", res.clone()),
            ActionSpec::new("imatrix", mark("Compute an importance matrix"), "Run the model over a calibration text and save llama.cpp's importance matrix (sum of squared activations per input column of every weight matrix).").path("text_file", "Calibration text (default: a built-in text).").int("chunks", "Chunks of chunk_size tokens to use (0 = all).").range(0.0, 100000.0).int("chunk_size", "Tokens per chunk (default 512).").range(16.0, 32768.0).path("output", "Output .dat or .gguf (default beside the converted files).").long().returns("data", res.clone()),
            ActionSpec::new("fidelity", mark("Measure quantisation fidelity"), "Compare the quantised model with the original on a text: KL divergence of next-token distributions (mean, median, p90, p99, max), top-1 agreement, perplexity of both, error after every block, and which tensors suffer most.").path("base", "The original model.").path("quant", "The quantised model.").path("text_file", "Evaluation text (default: a built-in text).").int("chunks", "Windows of ctx tokens (0 = all).").range(0.0, 100000.0).int("ctx", "Window length (default 512).").range(16.0, 32768.0).long().returns("data", res.clone()),
            ActionSpec::new("parity", mark("Check parity with the original"), "Run the original and a converted model on the same text and compare their next-token distributions: KL divergence (mean, p99, max), top-1 agreement, largest logit difference, and a verdict identical / pass / fail (pass: KL mean ≤ kl_tol and top-1 ≥ top1_min). Runs automatically after every quantise, MLX, Hugging Face, cast or metadata write unless auto is off. Text models the engine can run (GGUF, safetensors, MLX, Hugging Face quantised folders).").path("base", "The original (default: the view's input).").path("converted", "The converted model (default: the last output).").num("kl_tol", "Largest mean KL that passes (default 0.1).").range(0.0, 10.0).num("top1_min", "Smallest top-1 agreement that passes (default 0.85).").range(0.0, 1.0).bool("auto", "Turn the automatic check after conversions on or off (no check is run when only this is given).").long().returns("data", res.clone()),
            ActionSpec::new("mixed_type", mark("Change a tensor's precision"), "In the mixed-precision table, set one tensor's type (adds an exact-name rule to the recipe).").str("tensor", "GGUF tensor name.").req().choice("type", "The type.", &TYPES).req().returns("data", res.clone()),
            ActionSpec::new("file_op", mark("Choose a file operation"), "Choose the Files operation: cast (dequantise / change dtype to safetensors or GGUF F16/BF16/F32), split (shards), metadata (edit keys), rename (rename or strip tensors).").choice("op", "The operation.", &["cast", "split", "metadata", "rename"]).req().returns("data", res.clone()),
            ActionSpec::new("cast", mark("Cast or dequantise"), "Write the input as safetensors (or GGUF if the output ends in .gguf) in a dtype; GGUF quantised tensors are dequantised. Also merges shards (give a sharded folder) and splits (shard_size).").choice("dtype", "bf16, f16 or f32.", &DTYPES).str("shard_size", "Largest output file, e.g. 2G (empty = one file).").path("output", "Output path.").long().returns("data", res.clone()),
            ActionSpec::new("read_meta", mark("Read the metadata"), "Read the input's metadata: GGUF keys with their types, or safetensors __metadata__.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("set_meta", mark("Edit a metadata key"), "Queue a metadata change for the next write: set a key (typed like the existing key for GGUF) or remove it (remove = true).").str("key", "The key.").req().str("value", "The new value as text.").bool("remove", "Remove the key instead.").returns("data", res.clone()),
            ActionSpec::new("write_meta", mark("Write the edited file"), "Write a copy of the input with the queued metadata changes, renames (from:to,…) and stripped tensors (globs), validated first.").str("rename", "Renames as old:new pairs separated by commas (globs allowed).").str("strip", "Globs of tensors to drop, separated by commas.").str("shard_size", "Split into files of at most this size (GGUF gguf-split layout).").long().returns("data", res.clone()),
            ActionSpec::new("merge", mark("Merge models"), "Merge models of the same architecture: linear, slerp (two models, t), task_arithmetic, ties (density), dare_ties or dare_linear (density, seed). Writes safetensors.").choice("method", "Merge method.", &METHODS).str("models", "Model paths, comma separated, each optionally path:weight.").path("base", "Base model (task arithmetic, TIES, DARE).").num("t", "SLERP position (0 = first model, 1 = second).").range(0.0, 1.0).num("density", "Share of each task vector kept (TIES/DARE).").range(0.0, 1.0).long().returns("data", res.clone()),
            ActionSpec::new("lora", mark("LoRA tools"), "LoRA adapters (PEFT format): merge one into a model, extract one from a fine-tune (SVD of the difference at a rank), or change an adapter's rank.").choice("mode", "merge, extract or resize.", &LORA_MODES).req().path("model", "merge: base model; extract: base model; resize: the adapter.").path("other", "merge: the adapter; extract: the fine-tuned model.").int("rank", "Rank for extract / resize.").range(1.0, 4096.0).path("output", "Output folder.").long().returns("data", res.clone()),
            ActionSpec::new("cancel", mark("Cancel the conversion"), "Stop the running Convert job (the partial output is removed).").returns("data", res.clone()),
            ActionSpec::new("read", mark("Read the Convert state"), "The Convert view's state, the last result and the last fidelity report, as data.").read_only().returns("data", res),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        self.sync_paths(ctx);
        let arg = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        match action {
            "open_in_canvas" => {
                ctx.to_canvas = Some(self.as_pipeline(ctx));
                ctx.open_in("Canvas", crate::workspace::Target::new());
                Some("opened on the canvas".into())
            }
            "tab" => {
                self.tab = TAB_IDS.iter().position(|t| Some(*t) == args.get("tab").and_then(Json::as_str))?;
                self.reset_output();
                Some(format!("showing {}", TAB_IDS[self.tab]))
            }
            "paths" => {
                if let Some(i) = arg("input") {
                    self.input = i.clone();
                    self.fid_base = i;
                    self.plan = None;
                    self.meta = None;
                }
                match arg("output") {
                    Some(o) => self.choose_output(o),
                    None => self.reset_output(),
                }
                Some(format!("input {}, output {}", self.input, self.output))
            }
            "format" => {
                self.format = FORMATS.iter().position(|p| Some(p.to_ascii_lowercase()) == args.get("format").and_then(Json::as_str).map(str::to_ascii_lowercase))?;
                self.tab = 0;
                self.reset_output();
                self.plan = None;
                Some(format!("format {}", FORMATS[self.format]))
            }
            "hf_options" => {
                let pick = |list: &[&str], k: &str| args.get(k).map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())).and_then(|v| list.iter().position(|x| *x == v));
                if let Some(m) = pick(&HQ_METHODS, "method") {
                    self.hq_method = m;
                }
                if let Some(b) = pick(&HQ_BITS, "bits") {
                    self.hq_bits = b;
                }
                if let Some(b) = args.get("bpw").and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok()))) {
                    if let Some(k) = HQ_BPW.iter().position(|x| x.parse::<f64>().ok() == Some(b)) {
                        self.hq_bpw = k;
                    }
                }
                if let Some(g) = pick(&HQ_GROUPS, "group_size") {
                    self.hq_group = g;
                }
                if let Some(x) = pick(&HQ_FP8, "fp8") {
                    self.hq_fp8 = x;
                }
                if let Some(b) = args.get("sym").and_then(Json::as_bool) {
                    self.hq_sym = b;
                }
                if let Some(b) = args.get("desc_act").and_then(Json::as_bool) {
                    self.hq_act = b;
                }
                if let Some(b) = args.get("rotate").and_then(Json::as_bool) {
                    self.hq_rot = b;
                }
                if let Some(b) = args.get("double_quant").and_then(Json::as_bool) {
                    self.hq_dq = b;
                }
                if let Some(b) = args.get("sequential").and_then(Json::as_bool) {
                    self.hq_seq = b;
                }
                if let Some(b) = args.get("true_sequential").and_then(Json::as_bool) {
                    self.hq_tseq = b;
                    self.hq_seq |= b;
                }
                self.format = 2;
                self.reset_output();
                self.plan = None;
                Some(format!("HF {}", self.hq_label()))
            }
            "mlx_options" => {
                let pick = |list: &[&str], k: &str| args.get(k).map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())).and_then(|v| list.iter().position(|x| *x == v));
                if let Some(m) = pick(&MLX_MODES, "mode") {
                    self.mlx_mode = m;
                }
                if let Some(b) = pick(&MLX_BITS, "bits") {
                    self.mlx_bits = b;
                }
                if let Some(g) = pick(&MLX_GROUPS, "group_size") {
                    self.mlx_group = g;
                }
                if let Some(m) = pick(&MLX_MIXED, "mixed") {
                    self.mlx_mixed = m;
                }
                if let Some(p) = arg("pattern") {
                    let ty = arg("type").unwrap_or_default();
                    if !ty.is_empty() && !MLX_TYPES.contains(&ty.as_str()) {
                        return Some(format!("unknown MLX type {ty}"));
                    }
                    self.mlx_overrides.retain(|(q, _)| *q != p);
                    if !ty.is_empty() {
                        self.mlx_overrides.push((p, ty));
                    }
                }
                self.format = 1;
                self.reset_output();
                self.plan = None;
                Some(format!("MLX {}", self.mlx_label()))
            }
            "preset" => {
                self.preset = PRESETS.iter().position(|p| Some(*p) == args.get("preset").and_then(Json::as_str))?;
                self.reset_output();
                self.plan = None;
                Some(format!("preset {}", PRESETS[self.preset]))
            }
            "override" => {
                let p = arg("pattern")?;
                let t = arg("type").unwrap_or_default().to_ascii_uppercase();
                if !t.is_empty() && !TYPES.contains(&t.as_str()) {
                    return Some(format!("unknown type {t}"));
                }
                self.set_override(&p, &t);
                Some(format!("{} rules", self.overrides.len()))
            }
            "imatrix_file" => {
                self.imatrix = arg("file").unwrap_or_default();
                self.plan = None;
                Some(format!("imatrix {}", self.imatrix))
            }
            "save_recipe" => {
                let name = arg("name")?;
                match ops::save_recipe(&recipes_dir(), &name, &self.recipe_json()) {
                    Ok(p) => {
                        self.recipe = name;
                        self.saved_recipes = None;
                        Some(format!("saved {}", p.display()))
                    }
                    Err(e) => Some(e.to_string()),
                }
            }
            "load_recipe" => {
                let name = arg("name")?;
                let found = ops::list_recipes(&recipes_dir()).into_iter().find(|(n, _)| *n == name)?;
                self.load_recipe(&found.1);
                self.recipe = name;
                Some(format!("loaded {}", self.recipe))
            }
            "plan" => {
                let a = self.quant_args();
                self.plan_key = a.to_compact();
                let op = self.plan_op();
                self.plan = Some(Job::spawn(move |_| ops::run(op, &a, &|_, _| {}).map_err(|e| e.to_string())));
                Some("planning".into())
            }
            "quantize" => {
                if let Some(i) = arg("input") {
                    self.input = i;
                }
                if let Some(p) = args.get("preset").and_then(Json::as_str).and_then(|p| PRESETS.iter().position(|x| *x == p)) {
                    self.preset = p;
                    self.reset_output();
                }
                if let Some(o) = arg("output") {
                    self.choose_output(o);
                }
                if self.format == 2 {
                    let label = trf("Quantising to {}", &[&self.hq_label()]);
                    return Some(self.start("hfquant", self.quant_args(), label));
                }
                if self.format == 1 {
                    let label = trf("Writing MLX ({})", &[&self.mlx_label()]);
                    return Some(self.start("mlx", self.quant_args(), label));
                }
                let label = trf("Quantising to {}", &[&PRESETS[self.preset]]);
                Some(self.start("quantize", self.quant_args(), label))
            }
            "imatrix" => {
                let mut a = obj! { "model" => self.input.as_str() };
                for k in ["text_file", "chunks", "chunk_size"] {
                    if let Some(v) = args.get(k) {
                        a.insert(k, v.clone());
                    }
                }
                let out = arg("output").unwrap_or_else(|| out_dir().join(format!("{}.imatrix.gguf", stem(&self.input))).to_string_lossy().to_string());
                a.insert("output", out.as_str());
                self.imatrix = out;
                Some(self.start("imatrix", a, tr("Computing an importance matrix")))
            }
            "fidelity" => {
                if let Some(b) = arg("base") {
                    self.fid_base = b;
                }
                if let Some(q) = arg("quant") {
                    self.fid_quant = q;
                }
                if self.fid_quant.is_empty() {
                    return Some(tr("Choose the quantised model to compare first"));
                }
                let mut a = obj! { "base" => self.fid_base.as_str(), "quant" => self.fid_quant.as_str(), "tensors" => true };
                for k in ["text_file", "chunks", "ctx"] {
                    if let Some(v) = args.get(k) {
                        a.insert(k, v.clone());
                    }
                }
                if a.get("chunks").is_none() {
                    a.insert("chunks", 4);
                }
                if !self.imatrix.is_empty() {
                    a.insert("imatrix", self.imatrix.as_str());
                }
                self.tab = 1;
                Some(self.start("kld", a, tr("Measuring quantisation fidelity")))
            }
            "parity" => {
                if let Some(on) = args.get("auto").and_then(Json::as_bool) {
                    self.auto_parity = on;
                    if args.get("converted").is_none() && args.get("base").is_none() {
                        return Some(format!("automatic parity check {}", if on { "on" } else { "off" }));
                    }
                }
                let base = arg("base").unwrap_or_else(|| self.input.clone());
                let conv = arg("converted").or_else(|| (!self.fid_quant.is_empty()).then(|| self.fid_quant.clone())).unwrap_or_else(|| self.output.clone());
                if conv.is_empty() || !Path::new(&conv).exists() {
                    return Some(tr("Choose the converted model to compare first"));
                }
                self.parity_tol = (args.get("kl_tol").and_then(Json::as_f64).unwrap_or(0.1), args.get("top1_min").and_then(Json::as_f64).unwrap_or(0.85));
                Some(self.start_parity(base, conv))
            }
            "mixed_type" => {
                let name = arg("tensor")?;
                let t = arg("type")?;
                self.set_override(&name, &t);
                Some(format!("{name} → {t}"))
            }
            "file_op" => {
                self.file_op = ["cast", "split", "metadata", "rename"].iter().position(|o| Some(*o) == args.get("op").and_then(Json::as_str))?;
                self.tab = 3;
                self.reset_output();
                Some(format!("file operation {}", FILE_OPS[self.file_op]))
            }
            "cast" => {
                if let Some(d) = args.get("dtype").and_then(Json::as_str).and_then(|d| DTYPES.iter().position(|x| *x == d)) {
                    self.dtype = d;
                }
                if let Some(sh) = arg("shard_size") {
                    self.shard = sh;
                }
                if let Some(o) = arg("output") {
                    self.choose_output(o);
                }
                let a = obj! { "input" => self.input.as_str(), "output" => self.output.as_str(), "dtype" => DTYPES[self.dtype], "shard_size" => self.shard.as_str() };
                Some(self.start("cast", a, trf("Casting to {}", &[&DTYPES[self.dtype]])))
            }
            "read_meta" => Some(self.start("meta_read", obj! { "input" => self.input.as_str() }, tr("Reading metadata"))),
            "set_meta" => {
                let k = arg("key")?;
                let remove = args.get("remove").and_then(Json::as_bool).unwrap_or(false);
                self.edits.retain(|(e, _)| *e != k);
                self.edits.push((k.clone(), if remove { "\u{0}remove".into() } else { arg("value").unwrap_or_default() }));
                Some(format!("{} changes queued", self.edits.len()))
            }
            "write_meta" => {
                if let Some(v) = arg("rename") {
                    self.rename = v;
                }
                if let Some(v) = arg("strip") {
                    self.strip = v;
                }
                if let Some(v) = arg("shard_size") {
                    self.shard = v;
                }
                let set: Vec<Json> = self.edits.iter().filter(|(_, v)| !v.starts_with('\u{0}')).map(|(k, v)| Json::Str(format!("{k}={v}"))).collect();
                let remove: Vec<Json> = self.edits.iter().filter(|(_, v)| v.starts_with('\u{0}')).map(|(k, _)| Json::Str(k.clone())).collect();
                let a = obj! { "input" => self.input.as_str(), "output" => self.output.as_str(), "set" => Json::Array(set), "remove" => Json::Array(remove), "rename" => self.rename.as_str(), "strip" => self.strip.as_str(), "shard_size" => self.shard.as_str() };
                Some(self.start("meta_edit", a, tr("Writing the edited file")))
            }
            "merge" => {
                if let Some(m) = args.get("method").and_then(Json::as_str).and_then(|m| METHODS.iter().position(|x| *x == m)) {
                    self.method = m;
                }
                if let Some(v) = arg("models") {
                    self.models = v;
                }
                if let Some(v) = arg("base") {
                    self.base = v;
                }
                if let Some(v) = args.get("t").and_then(Json::as_f64) {
                    self.t = v as f32;
                }
                if let Some(v) = args.get("density").and_then(Json::as_f64) {
                    self.density = v as f32;
                }
                self.tab = 4;
                match arg("output") {
                    Some(o) => self.choose_output(o),
                    None => self.reset_output(),
                }
                let models: Vec<Json> = self
                    .models
                    .split(',')
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .map(|m| match m.rsplit_once(':') {
                        Some((p, w)) if w.parse::<f64>().is_ok() => obj! { "path" => p, "weight" => w.parse::<f64>().unwrap() },
                        _ => obj! { "path" => m, "weight" => 1.0 },
                    })
                    .collect();
                let a = obj! { "method" => METHODS[self.method], "models" => Json::Array(models), "base" => self.base.as_str(), "t" => self.t as f64, "density" => self.density as f64, "output" => self.output.as_str() };
                Some(self.start("merge", a, trf("Merging ({})", &[&METHODS[self.method]])))
            }
            "lora" => {
                self.lora_mode = LORA_MODES.iter().position(|x| Some(*x) == args.get("mode").and_then(Json::as_str))?;
                if let Some(v) = arg("model") {
                    self.lora_a = v;
                }
                if let Some(v) = arg("other") {
                    self.lora_b = v;
                }
                if let Some(v) = args.get("rank").and_then(Json::as_f64) {
                    self.rank = v as f32;
                }
                self.tab = 5;
                match arg("output") {
                    Some(o) => self.choose_output(o),
                    None => self.reset_output(),
                }
                let (op, a) = match self.lora_mode {
                    0 => ("lora_merge", obj! { "base" => self.lora_a.as_str(), "adapter" => self.lora_b.as_str(), "output" => self.output.as_str() }),
                    1 => ("lora_extract", obj! { "base" => self.lora_a.as_str(), "tuned" => self.lora_b.as_str(), "output" => self.output.as_str(), "rank" => self.rank as i64 }),
                    _ => ("lora_resize", obj! { "adapter" => self.lora_a.as_str(), "output" => self.output.as_str(), "rank" => self.rank as i64 }),
                };
                Some(self.start(op, a, trf("LoRA: {}", &[&LORA_MODES[self.lora_mode]])))
            }
            "cancel" => {
                self.job.as_ref()?.cancel();
                Some("cancelling".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.sync_paths(ctx);
        self.collect(ctx);
        // Collect the plan whichever tab shows (a "plan" call waits for it).
        if let Some(p) = self.plan.as_mut() {
            p.running();
        }
        let t = ui.theme.clone();
        let (body, canvas_click) = crate::components::header::header_bound(ui, r, &tr("Convert"), &tr("Quantise, measure the cost, cast and edit files, merge models and adapters. Every job streams, so files larger than memory work."), &[tr("Open in canvas")], &["open_in_canvas"]);
        if canvas_click == Some(0) {
            self.act(ctx, "open_in_canvas", &Json::object());
        }
        let words: Vec<String> = TABS.iter().map(|t| tr(t)).collect();
        let names: Vec<&str> = words.iter().map(String::as_str).collect();
        self.advanced = ctx.settings.is_advanced();
        let tabs_w = body.w.clamp(160.0, 760.0);
        if let Some(k) = act::tabs(ui, "tab", ui.at(body, 0.0, tabs_w, body.y, 30.0), &names, self.tab) {
            self.tab = k;
            self.output_custom = false;
            self.output = self.default_output();
        }
        let y = body.y + 44.0;
        // The running job (any tab) sits on top with its progress and Cancel.
        let mut top = y;
        if let Some(job) = self.job.as_ref() {
            let (k, msg) = job.progress.get();
            let card = Rect::new(body.x, top, body.w, 64.0);
            ui.card(card);
            let cancel_w = 104.0f32.min((card.w * 0.28).max(74.0));
            let watch_w = if !self.output.is_empty() && card.w >= 460.0 { 122.0 } else { 0.0 };
            let btns_w = cancel_w + if watch_w > 0.0 { watch_w + 10.0 } else { 0.0 } + 24.0;
            let bar_w = (card.w - btns_w - 14.0).max(40.0);
            ui.label(ui.at(card, 14.0, bar_w, card.y + 8.0, 20.0), &format!("{} — {:.0}%", tr_dyn(&self.job_op_title()), k * 100.0), 13.0, Font::Medium, t.ink);
            ui.progress(ui.at(card, 14.0, bar_w, card.y + 34.0, 8.0), k);
            ui.label(ui.at(card, 14.0, bar_w, card.y + 44.0, 18.0), &msg, 11.0, Font::Mono, t.muted);
            if act::button(ui, "cancel", ui.at(card, card.w - 14.0 - cancel_w, cancel_w, card.y + 16.0, 32.0), &tr("Cancel"), ButtonKind::Normal) {
                job.cancel();
            }
            // The output's file map filling in as it is written.
            if watch_w > 0.0 && ui.button(ui.at(card, card.w - 14.0 - cancel_w - 10.0 - watch_w, watch_w, card.y + 16.0, 32.0), &tr("Watch live"), ButtonKind::Ghost) {
                ctx.open_in("Architecture map", crate::workspace::Target::new().action("watch", modeldive_core::obj! { "path" => self.output.as_str() }));
            }
            top += 76.0;
        } else if let Some((op, r)) = self.last.clone() {
            let card = Rect::new(body.x, top, body.w, 40.0);
            match &r {
                Ok(j) => {
                    let line = summary_line(&op, j);
                    let show_measure = op == "quantize" || op == "mlx" || op == "hfquant";
                    let mw = if show_measure { 170.0f32.min((card.w * 0.36).max(90.0)) } else { 0.0 };
                    ui.label(ui.at(card, 0.0, (card.w - mw - 10.0).max(40.0), card.y + 8.0, 22.0), &line, 12.5, Font::Regular, t.good);
                    // After a quantisation, the fidelity check is one click away (the paths are set).
                    if show_measure && act::button(ui, "fidelity", ui.at(card, card.w - mw, mw, card.y + 4.0, 30.0), &tr("Measure"), ButtonKind::Primary) {
                        self.act(ctx, "fidelity", &Json::object());
                    }
                }
                Err(e) => ui.label(Rect::new(card.x, card.y + 8.0, card.w, 22.0), &trf("Failed: {}", &[e]), 12.5, Font::Regular, t.critical),
            }
            top += 40.0;
        }
        if let Some(p) = self.parity.clone() {
            top = self.draw_parity(ui, Rect::new(body.x, top, body.w, 56.0), &p);
        }
        let area = Rect::new(body.x, top, body.w, (r.bottom() - top - 8.0).max(200.0));
        match self.tab {
            0 => self.draw_quantise(ui, ctx, area),
            1 => self.draw_fidelity(ui, ctx, area),
            2 => self.draw_mixed(ui, ctx, area),
            3 => self.draw_files(ui, ctx, area),
            4 => self.draw_merge(ui, ctx, area),
            _ => self.draw_lora(ui, ctx, area),
        }
    }
}

fn summary_line(op: &str, j: &Json) -> String {
    match op {
        "hfquant" => trf("Wrote a {} folder of {} ({} bits per weight, mean weight error {}) in {}", &[&s(j, "format").to_string(), &bytes(f(j, "bytes")), &format!("{:.2}", f(j, "bits_per_weight")), &format!("{:.4}", f(j, "mean_rel_err")), &seconds(f(j, "seconds"))]),
        "mlx" => trf("Wrote an MLX folder of {} ({} bits per weight) in {}", &[&bytes(f(j, "bytes")), &format!("{:.2}", f(j, "bits_per_weight")), &seconds(f(j, "seconds"))]),
        "quantize" => trf("Wrote {} ({} bits per weight) in {}", &[&bytes(f(j, "out_bytes")), &format!("{:.2}", f(j, "bits_per_weight")), &seconds(f(j, "seconds"))]),
        "kld" => trf("KL divergence {} (p99 {}), top-1 agreement {}", &[&format!("{:.4}", f(j, "kld_mean")), &format!("{:.4}", f(j, "kld_p99")), &format!("{:.1}%", f(j, "top1_agreement") * 100.0)]),
        "imatrix" => trf("Importance matrix for {} matrices from {} chunks", &[&f(j, "entries"), &f(j, "chunks")]),
        "meta_read" => trf("{} metadata keys", &[&j.get("keys").and_then(Json::as_array).map_or(0, |a| a.len())]),
        _ => {
            let b = f(j, "bytes");
            if b > 0.0 {
                trf("Done: wrote {} in {}", &[&bytes(b), &seconds(f(j, "seconds"))])
            } else {
                tr("Done")
            }
        }
    }
}

impl Convert {
    /// The parity verdict strip under the job card; returns the next free y.
    fn draw_parity(&mut self, ui: &mut Ui, r: Rect, p: &Json) -> f32 {
        let t = ui.theme.clone();
        let verdict = s(p, "verdict").to_string();
        if verdict == "running" && !self.running() {
            return r.y;
        }
        ui.card(r);
        let (word, color) = match verdict.as_str() {
            "identical" => (tr("Identical"), t.good),
            "pass" => (tr("Pass"), t.good),
            "fail" => (tr("Fail"), t.critical),
            "running" => (tr("Checking…"), t.muted),
            _ => (tr("Not checked"), t.warning),
        };
        let badge = ui.at(r, 12.0, 96.0, r.y + 14.0, 28.0);
        ui.canvas.fill_round_rect(badge, 14.0, color.with_alpha(0.16));
        ui.label(badge.inset(0.0).pad(10.0, 0.0, 0.0, 0.0), &word, 12.5, Font::Bold, color);
        let line = match verdict.as_str() {
            "running" => tr("Running the original and the converted model on the same text…"),
            "identical" | "pass" | "fail" => trf("Parity with the original: KL {} (p99 {}), top-1 agreement {}, largest logit difference {} over {} tokens", &[&format!("{:.4}", f(p, "kld_mean")), &format!("{:.4}", f(p, "kld_p99")), &format!("{:.1}%", f(p, "top1_agreement") * 100.0), &format!("{:.3}", f(p, "logit_max_diff")), &format!("{}", f(p, "tokens") as i64)]),
            _ => trf("Parity not checked: {}", &[&s(p, "error").to_string()]),
        };
        ui.label(ui.at(r, 120.0, r.w - 300.0, r.y + 6.0, 24.0), &line, 12.0, Font::Medium, t.ink);
        let sub = if verdict == "running" { String::new() } else { trf("Pass when KL ≤ {} and top-1 ≥ {}. Runs after every conversion.", &[&format!("{}", p.get("kl_tol").and_then(Json::as_f64).unwrap_or(0.1)), &format!("{:.0}%", p.get("top1_min").and_then(Json::as_f64).unwrap_or(0.85) * 100.0)]) };
        ui.label(ui.at(r, 120.0, r.w - 300.0, r.y + 28.0, 20.0), &sub, 11.0, Font::Regular, t.muted);
        let mut on = self.auto_parity;
        if act::checkbox(ui, "parity", ui.at(r, r.w - 170.0, 160.0, r.y + 16.0, 24.0), &tr("Check automatically"), &mut on) {
            self.auto_parity = on;
        }
        r.bottom() + 10.0
    }

    fn job_op_title(&self) -> String {
        match self.job_op.as_str() {
            "quantize" => mark("Quantising").to_string(),
            "mlx" => mark("Writing MLX").to_string(),
            "hfquant" => mark("Quantising").to_string(),
            "imatrix" => mark("Importance matrix").to_string(),
            "kld" => mark("Fidelity").to_string(),
            "parity" => mark("Parity check").to_string(),
            "merge" => mark("Merging").to_string(),
            "cast" => mark("Casting").to_string(),
            "meta_edit" => mark("Writing").to_string(),
            "meta_read" => mark("Reading metadata").to_string(),
            _ => mark("LoRA").to_string(),
        }
    }

    fn path_row(&mut self, ui: &mut Ui, x: f32, y: f32, w: f32, label: &str, id: u64, value: &mut String) -> f32 {
        let t = ui.theme.clone();
        ui.label(Rect::new(x, y, 110.0, 30.0), label, 12.0, Font::Regular, t.muted);
        act::text_field(ui, "paths", id, Rect::new(x + 112.0, y, w - 112.0, 30.0), value, &tr("Choose a model file or folder…"));
        y + 38.0
    }

    #[allow(clippy::too_many_arguments)]
    fn path_row_browse(
        &mut self,
        ui: &mut Ui,
        x: f32,
        y: f32,
        w: f32,
        label: &str,
        placeholder: &str,
        help_md: &'static str,
        id: u64,
        value: &mut String,
        save: bool,
        target: u8,
    ) -> f32 {
        let t = ui.theme.clone();
        let browse_lbl = tr("Browse…");
        let bw = ui.button_width(&browse_lbl).clamp(64.0, 92.0);
        let lbl_col = if w < 310.0 { 78.0 } else { 112.0 };
        let lw = ui.text_width(label, 12.0, Font::Regular).min(lbl_col - 26.0).max(24.0);
        ui.label(Rect::new(x, y, lw + 4.0, 30.0), label, 12.0, Font::Regular, t.muted);
        crate::components::help::info_at(ui, x + lw + 6.0, y + 7.0, label, || help_md.to_string());
        let field_w = (w - lbl_col - bw - 6.0).max(24.0);
        act::text_field(ui, "paths", id, Rect::new(x + lbl_col, y, field_w, 30.0), value, placeholder);
        if ui.button(Rect::new(x + lbl_col + field_w + 6.0, y, bw.min((w - lbl_col - field_w - 6.0).max(0.0)), 30.0), &browse_lbl, ButtonKind::Normal) {
            self.pick_target = Some(target);
            if save {
                let suggested = Path::new(value.as_str())
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "model.gguf".into());
                modeldive_ui::request_save(&suggested);
            } else {
                modeldive_ui::request_open(true);
            }
        }
        y + 38.0
    }

    fn estimate_line(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let key = self.quant_args().to_compact();
        if self.plan.is_none() || self.plan_key != key {
            if !self.input.is_empty() && Path::new(&self.input).exists() {
                let a = self.quant_args();
                self.plan_key = key;
                let op = self.plan_op();
                self.plan = Some(Job::spawn(move |_| ops::run(op, &a, &|_, _| {}).map_err(|e| e.to_string())));
            }
            return;
        }
        let Some(job) = self.plan.as_mut() else { return };
        match job.done() {
            None => ui.label(r, &tr("Working out the plan…"), 12.0, Font::Regular, t.muted),
            Some(Err(e)) => ui.label(r, &e.clone(), 12.0, Font::Regular, t.critical),
            Some(Ok(p)) => {
                let est = p.get("estimate").cloned().unwrap_or(Json::Null);
                let line = trf("Before running: output about {}, memory about {}, about {}", &[&bytes(f(p, "out_bytes")), &bytes(f(&est, "ram_bytes")), &seconds(f(&est, "seconds"))]);
                ui.label(r, &line, 12.5, Font::Medium, t.ink2);
            }
        }
    }

    fn draw_quantise(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let (left, right) = (Rect::new(r.x, r.y, r.w * 0.42, r.h), Rect::new(r.x + r.w * 0.42 + 16.0, r.y, r.w * 0.58 - 16.0, r.h));
        let inner_box = ui.panel(left, &tr("Recipe"));
        ui.scroll(modeldive_ui::id("convert-recipe-scroll"), inner_box, |ui, inner| {
        let mut y = inner.y;
        // 1-click quick recipes (always visible in Basic & Advanced).
        ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr("Quick recipes"), 11.5, Font::Medium, t.muted);
        y += 20.0;
        let quick = [
            (tr("GGUF Q4_K_M"), self.format == 0 && self.preset == 4, 0u8),
            (tr("GGUF Q8_0"), self.format == 0 && self.preset == 0, 1u8),
            (tr("MLX 4-bit"), self.format == 1 && self.mlx_mode == 0 && self.mlx_bits == 2, 2u8),
            (tr("HF FP8"), self.format == 2 && self.hq_method == 3, 3u8),
        ];
        let q_widths: Vec<f32> = quick.iter().map(|(lbl, _, _)| pill_width(ui, lbl)).collect();
        let q_tot: f32 = q_widths.iter().sum::<f32>() + (quick.len().saturating_sub(1)) as f32 * 6.0;
        let mut picked_q: Option<u8> = None;
        crate::components::hstrip(ui, modeldive_ui::id("conv-quick-recipes"), Rect::new(inner.x, y, inner.w, 26.0), q_tot, t.surface, |ui, sr, sx| {
            let mut qx = 0.0f32;
            for ((lbl, active, kind), &qw) in quick.iter().zip(&q_widths) {
                if small_pill(ui, ui.at(sr, qx - sx, qw, sr.y + 1.0, 24.0), lbl, *active, None) {
                    picked_q = Some(*kind);
                }
                qx += qw + 6.0;
            }
        });
        if let Some(kind) = picked_q {
            match kind {
                0 => {
                    self.format = 0;
                    self.preset = 4;
                }
                1 => {
                    self.format = 0;
                    self.preset = 0;
                }
                2 => {
                    self.format = 1;
                    self.mlx_mode = 0;
                    self.mlx_bits = 2;
                    self.mlx_group = 1;
                    self.mlx_mixed = 0;
                }
                _ => {
                    self.format = 2;
                    self.hq_method = 3;
                }
            }
            self.reset_output();
            self.plan = None;
        }
        y += 34.0;

        let (mut input, mut output) = (self.input.clone(), self.output.clone());
        y = self.path_row_browse(
            ui,
            inner.x,
            y,
            inner.w,
            &tr("Input"),
            &tr("Select a model file or folder…"),
            "### Source Model\nPath to the model folder (`safetensors`) or `.gguf` file you want to quantise or convert.\n### How to use\n1. Click **Browse…** to pick a local model folder or file (or open any model in ModelDive to auto-fill).\n2. ModelDive reads weights in place without loading the whole file into RAM.",
            0xC0_01,
            &mut input,
            false,
            1,
        );
        y = self.path_row_browse(
            ui,
            inner.x,
            y,
            inner.w,
            &tr("Output"),
            &tr("Auto-generated output path…"),
            "### Destination Path\nWhere the converted `.gguf` file or `MLX` / `Hugging Face` folder will be written.\n> Automatically filled once **Input** is set — click **Browse…** only if you want a custom location.",
            0xC0_02,
            &mut output,
            true,
            2,
        );
        if input != self.input {
            self.input = input;
            if !self.output_custom && !self.input.is_empty() {
                self.output = self.default_output();
            }
            self.plan = None;
        }
        if output != self.output {
            self.choose_output(output);
        }
        let fmt_lbl = tr("Format");
        let flw = ui.text_width(&fmt_lbl, 12.0, Font::Regular).min(86.0);
        ui.label(Rect::new(inner.x, y, flw + 4.0, 30.0), &fmt_lbl, 12.0, Font::Regular, t.muted);
        crate::components::help::info_at(ui, inner.x + flw + 6.0, y + 7.0, &fmt_lbl, || {
            "### Output Format\n- **GGUF**: Runs in `llama.cpp`, `Ollama`, `LM Studio`, and `ModelDive`.\n- **MLX**: Apple Silicon folder layout for `mlx-lm` and `ModelDive`.\n- **Hugging Face**: `GPTQ`, `AWQ`, `FP8`, `EXL2`, `HQQ`, `bitsandbytes`, and `QuIP#` folders.".into()
        });
        let fnames: Vec<&str> = FORMATS.to_vec();
        if let Some(k) = act::tabs(ui, "format", Rect::new(inner.x + 112.0, y, (inner.w - 112.0).min(320.0), 30.0), &fnames, self.format) {
            self.format = k;
            self.reset_output();
            self.plan = None;
        }
        y += 38.0;
        if self.format == 2 {
            y = self.draw_hf_recipe(ui, inner, y);
        } else if self.format == 1 {
            y = self.draw_mlx_recipe(ui, inner, y);
        } else {
            let preset_lbl = tr("Preset");
            let plw = ui.text_width(&preset_lbl, 12.0, Font::Regular).min(130.0);
            ui.label(Rect::new(inner.x, y, plw + 4.0, 20.0), &preset_lbl, 12.0, Font::Regular, t.muted);
            crate::components::help::info_at(ui, inner.x + plw + 6.0, y + 2.0, &preset_lbl, || {
                "### Quantisation Preset\nChoose precision vs. size:\n- `Q4_K_M`: Best everyday balance (~4.8 bpw, great quality).\n- `Q8_0`: Near-lossless 8-bit.\n- `IQ2_*` / `IQ1_*`: Ultra-small — pair with an **Importance matrix**.".into()
            });
            y += 22.0;
            let br_lbl = tr("Browse…");
            let cmp_lbl = tr("Compute");
            let br_w = ui.button_width(&br_lbl).clamp(64.0, 92.0);
            let cmp_w = ui.button_width(&cmp_lbl).clamp(76.0, 108.0);
            let side_by_side = inner.w >= 164.0 + br_w + cmp_w + 92.0;
            let opts: Vec<String> = PRESETS.iter().map(|p| p.to_string()).collect();
            let preset_w = if self.advanced && side_by_side { 150.0 } else { inner.w.min(220.0) };
            if let Some(k) = act::dropdown(ui, "preset", 0xC0_03, Rect::new(inner.x, y, preset_w, 30.0), &opts, self.preset) {
                self.preset = k;
                self.reset_output();
            }
            if self.advanced {
                let (im_x, im_w, im_y) = if side_by_side {
                    (inner.x + 164.0, inner.w - 164.0, y)
                } else {
                    y += 40.0;
                    (inner.x, inner.w, y + 22.0)
                };
                let im_lbl = tr("Importance matrix (optional)");
                let ilw = ui.text_width(&im_lbl, 12.0, Font::Regular).min((im_w - 26.0).max(80.0));
                ui.label(Rect::new(im_x, im_y - 22.0, ilw + 4.0, 20.0), &im_lbl, 12.0, Font::Regular, t.muted);
                crate::components::help::info_at(ui, im_x + ilw + 6.0, im_y - 20.0, &im_lbl, || {
                    "### Importance Matrix (`imatrix`)\nMeasures which weights matter most on calibration text so 2-bit and 3-bit quants stay sharp.\n1. Leave blank for `Q4_K_M` / `Q8_0`.\n2. Click **Browse…** to load an `.imatrix` file or **Compute** to generate one automatically.".into()
                });
                let mut im = self.imatrix.clone();
                let one_row_fw = im_w - br_w - cmp_w - 12.0;
                if one_row_fw >= 72.0 {
                    act::text_field(ui, "imatrix_file", 0xC0_04, Rect::new(im_x, im_y, one_row_fw, 30.0), &mut im, &tr("none"));
                    if ui.button(Rect::new(im_x + one_row_fw + 6.0, im_y, br_w, 30.0), &br_lbl, ButtonKind::Normal) {
                        self.pick_target = Some(3);
                        modeldive_ui::request_open(false);
                    }
                    if act::button_enabled(ui, "imatrix", Rect::new(im_x + im_w - cmp_w, im_y, cmp_w, 30.0), &cmp_lbl, ButtonKind::Normal, !self.running()) {
                        self.act(ctx, "imatrix", &Json::object());
                    }
                    y = im_y + 42.0;
                } else {
                    act::text_field(ui, "imatrix_file", 0xC0_04, Rect::new(im_x, im_y, im_w, 30.0), &mut im, &tr("none"));
                    let by = im_y + 36.0;
                    if ui.button(Rect::new(im_x, by, br_w, 30.0), &br_lbl, ButtonKind::Normal) {
                        self.pick_target = Some(3);
                        modeldive_ui::request_open(false);
                    }
                    if act::button_enabled(ui, "imatrix", Rect::new(im_x + br_w + 8.0, by, cmp_w, 30.0), &cmp_lbl, ButtonKind::Normal, !self.running()) {
                        self.act(ctx, "imatrix", &Json::object());
                    }
                    y = by + 42.0;
                }
                self.imatrix = im;
                ui.label(Rect::new(inner.x, y, inner.w, 20.0), &tr("Per-tensor rules (applied after llama.cpp's)"), 12.0, Font::Medium, t.ink2);
                y += 24.0;
                let mut remove = None;
                for (i, (p, ty)) in self.overrides.iter().enumerate().take(8) {
                    ui.label(Rect::new(inner.x, y, inner.w - 130.0, 24.0), p, 12.0, Font::Mono, t.ink);
                    ui.label(Rect::new(inner.right() - 124.0, y, 70.0, 24.0), ty, 12.0, Font::Medium, t.series_strong);
                    if act::button(ui, "override", Rect::new(inner.right() - 48.0, y, 48.0, 24.0), "×", ButtonKind::Ghost) {
                        remove = Some(i);
                    }
                    y += 26.0;
                }
                if let Some(i) = remove {
                    self.overrides.remove(i);
                    self.plan = None;
                }
                let mut pat = self.new_pattern.clone();
                act::text_field(ui, "override", 0xC0_05, Rect::new(inner.x, y, inner.w - 190.0, 30.0), &mut pat, "blk.*.ffn_down.weight");
                self.new_pattern = pat;
                let topts: Vec<String> = TYPES.iter().map(|p| p.to_string()).collect();
                if let Some(k) = act::dropdown(ui, "override", 0xC0_06, Rect::new(inner.right() - 182.0, y, 100.0, 30.0), &topts, self.new_type) {
                    self.new_type = k;
                }
                if act::button_enabled(ui, "override", Rect::new(inner.right() - 74.0, y, 74.0, 30.0), &tr("Add"), ButtonKind::Normal, !self.new_pattern.trim().is_empty()) {
                    let p = self.new_pattern.trim().to_string();
                    self.set_override(&p, TYPES[self.new_type]);
                    self.new_pattern.clear();
                }
                y += 44.0;
            } else {
                y += 40.0;
            }
        }
        let h = ui.paragraph(Rect::new(inner.x, y, inner.w, 34.0), &runs_in(self.format, if self.format == 2 { HQ_METHODS[self.hq_method] } else { PRESETS[self.preset] }), 11.5, Font::Regular, t.muted);
        y += h.max(17.0) + 12.0;
        if self.advanced {
            let mut name = self.recipe.clone();
            act::text_field(ui, "save_recipe", 0xC0_07, Rect::new(inner.x, y, inner.w - 100.0, 30.0), &mut name, &tr("Recipe name"));
            self.recipe = name;
            if act::button_enabled(ui, "save_recipe", Rect::new(inner.right() - 92.0, y, 92.0, 30.0), &tr("Save"), ButtonKind::Normal, !self.recipe.trim().is_empty()) {
                let n = self.recipe.clone();
                self.act(ctx, "save_recipe", &obj! { "name" => n });
            }
            y += 38.0;
            let saved = self.saved_recipes.get_or_insert_with(|| ops::list_recipes(&recipes_dir())).clone();
            if !saved.is_empty() {
                let sws: Vec<f32> = saved.iter().map(|(n, _)| ui.button_width(n) + 8.0).collect();
                let stot: f32 = sws.iter().sum::<f32>() + (saved.len().saturating_sub(1)) as f32 * 6.0;
                let mut picked_saved: Option<usize> = None;
                crate::components::hstrip(ui, modeldive_ui::id("conv-saved-recipes"), Rect::new(inner.x, y, inner.w, 28.0), stot, t.surface, |ui, sr, sx| {
                    let mut x = 0.0f32;
                    for (idx, ((n, _), &w)) in saved.iter().zip(&sws).enumerate() {
                        if act::button(ui, "load_recipe", ui.at(sr, x - sx, w, sr.y + 1.0, 26.0), n, ButtonKind::Ghost) {
                            picked_saved = Some(idx);
                        }
                        x += w + 6.0;
                    }
                });
                if let Some(idx) = picked_saved {
                    self.load_recipe(&saved[idx].1);
                    self.recipe = saved[idx].0.clone();
                }
            }
            y += 40.0;
        }
        self.estimate_line(ui, Rect::new(inner.x, y, inner.w, 22.0));
        y += 30.0;
        if act::button_enabled(ui, "quantize", Rect::new(inner.x, y, 150.0, 36.0), &tr("Quantise"), ButtonKind::Primary, !self.running() && !self.input.trim().is_empty()) {
            self.act(ctx, "quantize", &Json::object());
        }
        (y + 44.0 - inner.y).max(0.0)
        });
        // The plan: every tensor's type and why.
        let inner = ui.panel(right, &tr("What each tensor becomes"));
        let rows: Vec<Json> = match self.plan.as_mut().and_then(|j| j.ok()) {
            Some(p) => p.get("tensors").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default(),
            None => Vec::new(),
        };
        if rows.is_empty() {
            ui.label(inner, &tr("The plan appears here once the input can be read."), 12.0, Font::Regular, t.muted);
            return;
        }
        // Counts per type first.
        let mut counts: Vec<(String, usize, f64)> = Vec::new();
        for row in &rows {
            let ty = s(row, "to").to_string();
            match counts.iter_mut().find(|c| c.0 == ty) {
                Some(c) => {
                    c.1 += 1;
                    c.2 += f(row, "bytes");
                }
                None => counts.push((ty, 1, f(row, "bytes"))),
            }
        }
        let mut x = inner.x;
        for (i, (ty, n, b)) in counts.iter().enumerate().take(6) {
            let w = (inner.w / counts.len().min(6) as f32).min(160.0) - 8.0;
            stat(ui, Rect::new(x, inner.y, w, 54.0), &format!("{ty} × {n}"), &bytes(*b));
            x += w + 8.0;
            let _ = i;
        }
        use crate::components::table::{Column, Value};
        let cols = [Column::new(mark("Tensor"), 0.42).mono(), Column::new(mark("From"), 0.12), Column::new(mark("To"), 0.12), Column::new(mark("Why"), 0.2), Column::new(mark("Size"), 0.14)];
        let cell = |i: usize, c: usize| {
            let row = &rows[i];
            match c {
                0 => Value::Text(s(row, "name").to_string()),
                1 => Value::Text(s(row, "from").to_string()),
                2 => Value::Text(s(row, "to").to_string()),
                3 => Value::Text(why(s(row, "why"))),
                _ => Value::Num(f(row, "bytes"), bytes(f(row, "bytes"))),
            }
        };
        let tr_rect = Rect::new(inner.x, inner.y + 66.0, inner.w, inner.h - 66.0);
        self.table.draw(ui, ctx, "convert-plan", tr_rect, &cols, rows.len(), 24.0, &cell, None);
    }

    /// The Hugging Face half of the recipe: method, bits, group, FP8 scheme, GPTQ options.
    fn draw_hf_recipe(&mut self, ui: &mut Ui, inner: Rect, mut y: f32) -> f32 {
        let t = ui.theme.clone();
        let m = HQ_METHODS[self.hq_method];
        let w = (inner.w - 24.0) / 4.0;
        ui.label(Rect::new(inner.x, y, 2.0 * w, 20.0), &tr("Method"), 12.0, Font::Regular, t.muted);
        let int_method = matches!(m, "gptq" | "rtn" | "awq" | "hqq" | "w4a16");
        if int_method {
            if m != "awq" {
                ui.label(Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 20.0), &tr("Bits"), 12.0, Font::Regular, t.muted);
            }
            if self.advanced {
                ui.label(Rect::new(inner.x + 3.0 * (w + 8.0), y, w, 20.0), &tr("Group size"), 12.0, Font::Regular, t.muted);
            }
        } else if m == "fp8" && self.advanced {
            ui.label(Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w, 20.0), &tr("Scales"), 12.0, Font::Regular, t.muted);
        } else if m == "exl2" {
            ui.label(Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w, 20.0), &tr("Bits per weight (target)"), 12.0, Font::Regular, t.muted);
        }
        y += 22.0;
        let names: Vec<String> = HQ_NAMES.iter().map(|x| tr(x)).collect();
        let mut changed = false;
        if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_50, Rect::new(inner.x, y, 2.0 * w + 8.0, 30.0), &names, self.hq_method) {
            self.hq_method = k;
            changed = true;
        }
        let opt = |v: &[&str]| v.iter().map(|x| if *x == "-1" { tr("per channel") } else { x.to_string() }).collect::<Vec<String>>();
        if int_method {
            if m != "awq" {
                if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_51, Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 30.0), &opt(&HQ_BITS), self.hq_bits) {
                    self.hq_bits = k;
                    changed = true;
                }
            }
            if self.advanced {
                if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_52, Rect::new(inner.x + 3.0 * (w + 8.0), y, w, 30.0), &opt(&HQ_GROUPS), self.hq_group) {
                    self.hq_group = k;
                    changed = true;
                }
            }
        } else if m == "exl2" {
            let bpw: Vec<String> = HQ_BPW.iter().map(|x| x.to_string()).collect();
            if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_54, Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 30.0), &bpw, self.hq_bpw) {
                self.hq_bpw = k;
                changed = true;
            }
        } else if m == "fp8" && self.advanced {
            let fp8: Vec<String> = [mark("per channel"), mark("per tensor"), mark("128×128 blocks"), mark("blocks (transformers fp8)"), mark("E5M2, per channel")].iter().map(|x| tr(x)).collect();
            if let Some(k) = act::dropdown(ui, "hf_options", 0xC0_53, Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w + 8.0, 30.0), &fp8, self.hq_fp8) {
                self.hq_fp8 = k;
                changed = true;
            }
        }
        y += 40.0;
        if self.advanced {
            if matches!(m, "gptq" | "rtn") {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, 2.0 * w, 26.0), &tr("Symmetric"), &mut self.hq_sym) {
                    changed = true;
                }
                if m == "gptq" && act::checkbox(ui, "hf_options", Rect::new(inner.x + 2.0 * (w + 8.0), y, 2.0 * w, 26.0), &tr("Act-order (desc_act)"), &mut self.hq_act) {
                    changed = true;
                }
                y += 34.0;
            }
            if !matches!(m, "smoothquant" | "exl2" | "quip#") {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Hadamard rotation first (QuaRot / SpinQuant; Llama-style decoders)"), &mut self.hq_rot) {
                    changed = true;
                }
                y += 34.0;
            }
            if matches!(m, "gptq" | "awq") && !self.hq_rot {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Sequential calibration (each layer sees the quantised earlier ones; slower)"), &mut self.hq_seq) {
                    changed = true;
                }
                y += 34.0;
                if m == "gptq" && self.hq_seq {
                    if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Within each layer too: q/k/v, then o_proj, then gate/up, then down_proj (true_sequential)"), &mut self.hq_tseq) {
                        changed = true;
                    }
                    y += 34.0;
                }
            }
            if matches!(m, "nf4" | "fp4") {
                if act::checkbox(ui, "hf_options", Rect::new(inner.x, y, inner.w, 26.0), &tr("Double quantisation (absmax stored in 8 bits)"), &mut self.hq_dq) {
                    changed = true;
                }
                y += 34.0;
            }
        }
        let note = match m {
            "gptq" => tr("GPTQ: second-order error correction from activations on the built-in calibration text."),
            "awq" => tr("AWQ: activation-aware per-channel scales folded into the norms, then clipping; 4-bit with zero points."),
            "rtn" => tr("Round to nearest, no calibration: works for every family (vision, audio, encoders)."),
            "fp8" => tr("FP8: 8-bit floats with absmax scales; no calibration."),
            "w4a16" => tr("compressed-tensors pack-quantized: symmetric int4 or int8 weights per group, no calibration (vLLM's W4A16 / W8A16)."),
            "smoothquant" => tr("SmoothQuant: activation outliers moved into the weights using the calibration text, then int8 weights per channel (activations stay in float here)."),
            "hqq" => tr("HQQ: half-quadratic optimisation of zero points per group, no calibration; 1, 2, 3, 4 or 8 bits."),
            "exl2" => tr("EXL2: a measurement pass tries exllamav2's mixed-bit options on every attention and MLP block, then picks one per block to hit the target bits per weight; GPTQ with act-order inside. Writes measurement.json for reuse."),
            "quip#" => tr("QuIP#: random Hadamard rotations of weights and activations, then LDLQ rounding to the E8 lattice codebook (2 bits per weight). Slow; no fine-tuning stage."),
            _ => tr("bitsandbytes: no calibration; embeddings, norms and heads stay in full precision."),
        };
        let h = ui.paragraph(Rect::new(inner.x, y, inner.w, 34.0), &note, 11.5, Font::Regular, t.muted);
        if changed {
            self.reset_output();
            self.plan = None;
        }
        y + h.max(17.0) + 10.0
    }

    /// The MLX half of the recipe: mode, bits, group, mlx-lm's mixed recipes, per-module rules.
    fn draw_mlx_recipe(&mut self, ui: &mut Ui, inner: Rect, mut y: f32) -> f32 {
        let t = ui.theme.clone();
        let cols = if self.advanced { 4 } else { 2 };
        let w = (inner.w - (cols - 1) as f32 * 8.0) / cols as f32;
        let labels = [tr("Mode"), tr("Bits"), tr("Group size"), tr("Mixed recipe")];
        for (i, l) in labels.iter().take(cols).enumerate() {
            ui.label(Rect::new(inner.x + i as f32 * (w + 8.0), y, w, 20.0), l, 12.0, Font::Regular, t.muted);
        }
        y += 22.0;
        let opt = |v: &[&str]| v.iter().map(|x| if x.is_empty() { tr("none") } else { x.to_string() }).collect::<Vec<String>>();
        let affine = self.mlx_mode == 0;
        let mut changed = false;
        if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_40, Rect::new(inner.x, y, w, 30.0), &opt(&MLX_MODES), self.mlx_mode) {
            self.mlx_mode = k;
            changed = true;
        }
        if affine {
            if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_41, Rect::new(inner.x + w + 8.0, y, w, 30.0), &opt(&MLX_BITS), self.mlx_bits) {
                self.mlx_bits = k;
                changed = true;
            }
            if self.advanced {
                if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_42, Rect::new(inner.x + 2.0 * (w + 8.0), y, w, 30.0), &opt(&MLX_GROUPS), self.mlx_group) {
                    self.mlx_group = k;
                    changed = true;
                }
                if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_43, Rect::new(inner.x + 3.0 * (w + 8.0), y, w, 30.0), &opt(&MLX_MIXED), self.mlx_mixed) {
                    self.mlx_mixed = k;
                    changed = true;
                }
            }
        } else {
            let (g, b) = match self.mlx_mode {
                3 => (16, 4),
                2 => (32, 8),
                _ => (32, 4),
            };
            ui.label(Rect::new(inner.x + w + 8.0, y, (inner.w - w - 8.0).max(80.0), 30.0), &trf("{} bits, group {} (fixed by the format)", &[&b, &g]), 12.0, Font::Regular, t.ink2);
        }
        if changed {
            self.reset_output();
            self.plan = None;
        }
        y += 42.0;
        if !self.advanced {
            return y;
        }
        ui.label(Rect::new(inner.x, y, inner.w, 20.0), &tr("Per-module rules (Hugging Face names; bits or float)"), 12.0, Font::Medium, t.ink2);
        y += 24.0;
        let mut remove = None;
        for (i, (p, ty)) in self.mlx_overrides.iter().enumerate().take(6) {
            ui.label(Rect::new(inner.x, y, inner.w - 130.0, 24.0), p, 12.0, Font::Mono, t.ink);
            ui.label(Rect::new(inner.right() - 124.0, y, 70.0, 24.0), ty, 12.0, Font::Medium, t.series_strong);
            if act::button(ui, "mlx_options", Rect::new(inner.right() - 48.0, y, 48.0, 24.0), "×", ButtonKind::Ghost) {
                remove = Some(i);
            }
            y += 26.0;
        }
        if let Some(i) = remove {
            self.mlx_overrides.remove(i);
            self.plan = None;
        }
        let mut pat = self.new_pattern.clone();
        act::text_field(ui, "mlx_options", 0xC0_44, Rect::new(inner.x, y, inner.w - 190.0, 30.0), &mut pat, "model.layers.*.mlp.down_proj");
        self.new_pattern = pat;
        if let Some(k) = act::dropdown(ui, "mlx_options", 0xC0_45, Rect::new(inner.right() - 182.0, y, 100.0, 30.0), &opt(&MLX_TYPES), self.new_mlx_type) {
            self.new_mlx_type = k;
        }
        if act::button_enabled(ui, "mlx_options", Rect::new(inner.right() - 74.0, y, 74.0, 30.0), &tr("Add"), ButtonKind::Normal, !self.new_pattern.trim().is_empty()) {
            let p = self.new_pattern.trim().to_string();
            self.mlx_overrides.retain(|(q, _)| *q != p);
            self.mlx_overrides.push((p, MLX_TYPES[self.new_mlx_type].to_string()));
            self.new_pattern.clear();
            self.plan = None;
        }
        y + 44.0
    }

    fn draw_fidelity(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let mut y = r.y;
        let (mut b, mut q) = (self.fid_base.clone(), self.fid_quant.clone());
        y = self.path_row(ui, r.x, y, r.w * 0.6, &tr("Original"), 0xC1_01, &mut b);
        let y2 = self.path_row(ui, r.x, y, r.w * 0.6, &tr("Quantised"), 0xC1_02, &mut q);
        self.fid_base = b;
        self.fid_quant = q;
        if act::button_enabled(ui, "fidelity", Rect::new(r.x + r.w * 0.6 + 16.0, y - 38.0, 170.0, 36.0), &tr("Measure"), ButtonKind::Primary, !self.running() && !self.fid_quant.is_empty()) {
            self.act(ctx, "fidelity", &Json::object());
        }
        y = y2 + 6.0;
        let Some(j) = self.fid.clone() else {
            ui.label(Rect::new(r.x, y, r.w, 40.0), &tr("Runs both models on the same text and compares their next-token distributions token by token."), 12.5, Font::Regular, t.muted);
            return;
        };
        let cards = [
            (tr("KL divergence (mean)"), format!("{:.5}", f(&j, "kld_mean"))),
            (tr("KL p99"), format!("{:.4}", f(&j, "kld_p99"))),
            (tr("KL max"), format!("{:.3}", f(&j, "kld_max"))),
            (tr("Same top token"), format!("{:.1}%", f(&j, "top1_agreement") * 100.0)),
            (tr("Perplexity"), format!("{:.3} → {:.3}", f(&j, "ppl_base"), f(&j, "ppl_quant"))),
            (tr("Tokens scored"), format!("{}", f(&j, "tokens") as i64)),
        ];
        let w = (r.w - 5.0 * 8.0) / 6.0;
        for (i, (k, v)) in cards.iter().enumerate() {
            stat(ui, Rect::new(r.x + i as f32 * (w + 8.0), y, w, 58.0), k, v);
        }
        y += 70.0;
        let h = (r.bottom() - y).max(220.0);
        let (chart_r, table_r) = (Rect::new(r.x, y, r.w * 0.5 - 8.0, h), Rect::new(r.x + r.w * 0.5 + 8.0, y, r.w * 0.5 - 8.0, h));
        let inner = ui.panel(chart_r, &tr("Error after each block (relative)"));
        let vals: Vec<f32> = j.get("layer_rel_mse").and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0).sqrt() as f32).collect()).unwrap_or_default();
        let series = [Series { name: &tr("relative RMS error"), values: &vals, color: t.series_strong }];
        charts::line_chart(ui, inner, &series, &|i| trf("block {}", &[&i]));
        let inner = ui.panel(table_r, &tr("Which tensors suffer most"));
        self.draw_sensitivity(ui, ctx, inner, false);
    }

    fn draw_sensitivity(&mut self, ui: &mut Ui, ctx: &mut Ctx, inner: Rect, picker: bool) {
        let t = ui.theme.clone();
        if self.mixed.is_empty() {
            ui.label(inner, &tr("Measure fidelity first: the per-tensor errors fill this table."), 12.0, Font::Regular, t.muted);
            return;
        }
        use crate::components::table::{Column, Value};
        let rows = self.mixed.clone();
        let overrides = self.overrides.clone();
        let cols = [Column::new(mark("Tensor"), 0.5).mono(), Column::new(mark("Type"), 0.14), Column::new(mark("Error"), 0.18), Column::new(mark("Recipe"), 0.18)];
        let cell = |i: usize, c: usize| {
            let (n, ty, e, _) = &rows[i];
            match c {
                0 => Value::Text(n.clone()),
                1 => Value::Text(ty.clone()),
                2 => Value::Num(*e, format!("{:.4}", e)),
                _ => Value::Text(overrides.iter().find(|(p, _)| p == n).map(|o| o.1.clone()).unwrap_or_default()),
            }
        };
        let ev = self.table.draw(ui, ctx, if picker { "convert-mixed" } else { "convert-sens" }, inner, &cols, rows.len(), 24.0, &cell, None);
        if picker {
            if let Some(i) = ev.activated.or(ev.clicked) {
                // A click steps the tensor one precision up (cycle back to the preset's).
                let name = rows[i].0.clone();
                let ladder = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16"];
                let now = self.overrides.iter().find(|(p, _)| *p == name).map(|o| o.1.clone());
                let next = match now.as_deref().and_then(|n| ladder.iter().position(|x| *x == n)) {
                    Some(k) if k + 1 < ladder.len() => ladder[k + 1].to_string(),
                    Some(_) => String::new(),
                    None => ladder[1].to_string(),
                };
                self.act(ctx, "mixed_type", &obj! { "tensor" => name, "type" => next });
            }
        }
    }

    fn draw_mixed(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        ui.label(Rect::new(r.x, r.y, r.w, 20.0), &tr("Click a tensor to raise its precision; the rules join the recipe on the Quantise tab and can be saved."), 12.5, Font::Regular, t.muted);
        let total: f64 = self.mixed.iter().map(|m| m.3 as f64).sum();
        let raised: f64 = self.mixed.iter().filter(|m| self.overrides.iter().any(|(p, _)| *p == m.0)).map(|m| m.3 as f64).sum();
        if total > 0.0 {
            ui.label(Rect::new(r.x, r.y + 22.0, r.w, 20.0), &trf("{} of the weights have their own type", &[&format!("{:.1}%", raised / total * 100.0)]), 12.0, Font::Medium, t.ink2);
        }
        let inner = Rect::new(r.x, r.y + 48.0, r.w, r.h - 48.0);
        self.draw_sensitivity(ui, ctx, inner, true);
    }

    fn draw_files(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let mut y = r.y;
        if self.advanced {
            if let Some(k) = segmented(ui, Rect::new(r.x, y, r.w.min(460.0), 30.0), &FILE_OPS, self.file_op) {
                let op = ["cast", "split", "metadata", "rename"][k];
                self.act(ctx, "file_op", &obj! { "op" => op });
            }
            y += 42.0;
        } else if self.file_op != 0 {
            ui.label(Rect::new(r.x, y, r.w, 20.0), &tr("Switch to Advanced to edit split/metadata/rename options."), 12.0, Font::Regular, t.muted);
            y += 28.0;
        }
        let (mut input, mut output) = (self.input.clone(), self.output.clone());
        y = self.path_row(ui, r.x, y, r.w * 0.6, &tr("Input"), 0xC3_01, &mut input);
        y = self.path_row(ui, r.x, y, r.w * 0.6, &tr("Output"), 0xC3_02, &mut output);
        if input != self.input {
            self.input = input;
            self.meta = None;
        }
        if output != self.output {
            self.choose_output(output);
        }
        match self.file_op {
            0 | 1 => {
                if let Some(k) = segmented(ui, Rect::new(r.x, y, 240.0, 30.0), &DTYPES, self.dtype) {
                    self.dtype = k;
                    self.reset_output();
                }
                if self.advanced {
                    let mut sh = self.shard.clone();
                    act::text_field(ui, "cast", 0xC3_03, Rect::new(r.x + 256.0, y, 140.0, 30.0), &mut sh, &tr("shard size, e.g. 2G"));
                    self.shard = sh;
                }
                y += 44.0;
                ui.paragraph(Rect::new(r.x, y, r.w * 0.6, 60.0), &tr("GGUF quantised tensors are dequantised; safetensors are re-encoded. Give a sharded folder to merge shards into one file; give a shard size to split."), 12.0, Font::Regular, t.muted);
                y += 56.0;
                if act::button_enabled(ui, "cast", Rect::new(r.x, y, 150.0, 36.0), &tr("Write"), ButtonKind::Primary, !self.running() && !self.input.trim().is_empty()) {
                    self.act(ctx, "cast", &Json::object());
                }
            }
            _ => {
                if let Some(j) = self.meta_job.as_mut() {
                    if let Some(res) = j.done().cloned() {
                        self.meta_job = None;
                        if let Ok(m) = res {
                            self.meta = Some(m);
                        }
                    } else {
                        ui.state.animating = true;
                    }
                } else if self.meta.is_none() && self.meta_for != self.input && !self.running() && !self.input.trim().is_empty() {
                    self.meta_for = self.input.clone();
                    let inp = self.input.clone();
                    self.meta_job = Some(
                        Job::spawn(move |_| ops::run("meta_read", &obj! { "input" => inp.as_str() }, &|_, _| {}).map_err(|e| e.to_string()))
                            .named(&tr("Reading metadata")),
                    );
                }
                if self.file_op == 3 {
                    let (mut rn, mut st) = (self.rename.clone(), self.strip.clone());
                    act::text_field(ui, "write_meta", 0xC3_04, Rect::new(r.x, y, r.w * 0.6, 30.0), &mut rn, &tr("rename old:new, … (globs allowed)"));
                    y += 38.0;
                    act::text_field(ui, "write_meta", 0xC3_05, Rect::new(r.x, y, r.w * 0.6, 30.0), &mut st, &tr("strip glob, …"));
                    y += 42.0;
                    self.rename = rn;
                    self.strip = st;
                } else {
                    let (mut k, mut v) = (self.meta_key.clone(), self.meta_value.clone());
                    act::text_field(ui, "set_meta", 0xC3_06, Rect::new(r.x, y, 240.0, 30.0), &mut k, &tr("key"));
                    act::text_field(ui, "set_meta", 0xC3_07, Rect::new(r.x + 248.0, y, r.w * 0.6 - 340.0, 30.0), &mut v, &tr("value"));
                    self.meta_key = k;
                    self.meta_value = v;
                    if act::button_enabled(ui, "set_meta", Rect::new(r.x + r.w * 0.6 - 84.0, y, 84.0, 30.0), &tr("Queue"), ButtonKind::Normal, !self.meta_key.trim().is_empty()) {
                        let (k, v) = (self.meta_key.trim().to_string(), self.meta_value.clone());
                        self.act(ctx, "set_meta", &obj! { "key" => k, "value" => v });
                    }
                    y += 40.0;
                    for (k, v) in self.edits.iter().take(5) {
                        let shown = if v.starts_with('\u{0}') { tr("remove") } else { v.clone() };
                        ui.label(Rect::new(r.x, y, r.w * 0.6, 20.0), &format!("{k} = {shown}"), 12.0, Font::Mono, t.series_strong);
                        y += 22.0;
                    }
                }
                if act::button_enabled(ui, "write_meta", Rect::new(r.x, y, 180.0, 36.0), &tr("Write edited copy"), ButtonKind::Primary, !self.running()) {
                    self.act(ctx, "write_meta", &Json::object());
                }
                y += 48.0;
                if let Some(m) = self.meta.clone() {
                    let keys = m.get("keys").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
                    let panel = Rect::new(r.x, y, r.w, (r.bottom() - y).max(120.0));
                    let inner = ui.panel(panel, &trf("{} keys", &[&keys.len()]));
                    use crate::components::table::{Column, Value};
                    let cols = [Column::new(mark("Key"), 0.4).mono(), Column::new(mark("Type"), 0.1), Column::new(mark("Value"), 0.5).mono()];
                    let cell = |i: usize, c: usize| {
                        let k = &keys[i];
                        match c {
                            0 => Value::Text(s(k, "key").to_string()),
                            1 => Value::Text(s(k, "type").to_string()),
                            _ => Value::Text(k.get("value").map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())).unwrap_or_default().chars().take(120).collect()),
                        }
                    };
                    let ev = self.table.draw(ui, ctx, "convert-meta", inner, &cols, keys.len(), 24.0, &cell, None);
                    if let Some(i) = ev.clicked {
                        self.meta_key = s(&keys[i], "key").to_string();
                        self.meta_value = keys[i].get("value").and_then(Json::as_str).unwrap_or("").to_string();
                    }
                }
            }
        }
    }

    fn draw_merge(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let names: Vec<&str> = METHODS.to_vec();
        if let Some(k) = segmented(ui, Rect::new(r.x, r.y, r.w.min(640.0), 30.0), &names, self.method) {
            self.method = k;
            self.reset_output();
        }
        let mut y = r.y + 44.0;
        let w = r.w * 0.62;
        let mut models = self.models.clone();
        ui.label(Rect::new(r.x, y, 110.0, 30.0), &tr("Models"), 12.0, Font::Regular, t.muted);
        act::text_field(ui, "merge", 0xC4_01, Rect::new(r.x + 112.0, y, w - 112.0, 30.0), &mut models, &tr("path:weight, path:weight"));
        self.models = models;
        y += 38.0;
        let mut base = self.base.clone();
        y = self.path_row(ui, r.x, y, w, &tr("Base"), 0xC4_02, &mut base);
        self.base = base;
        let mut out = self.output.clone();
        y = self.path_row(ui, r.x, y, w, &tr("Output"), 0xC4_03, &mut out);
        if out != self.output {
            self.choose_output(out);
        }
        let m = METHODS[self.method];
        if m == "slerp" {
            ui.label(Rect::new(r.x, y, 110.0, 24.0), &trf("t = {}", &[&format!("{:.2}", self.t)]), 12.0, Font::Regular, t.ink2);
            act::slider(ui, "merge", 0xC4_04, Rect::new(r.x + 112.0, y, 260.0, 24.0), &mut self.t, 0.0, 1.0);
            y += 34.0;
        }
        if m.contains("ties") || m.contains("dare") {
            ui.label(Rect::new(r.x, y, 110.0, 24.0), &trf("density = {}", &[&format!("{:.2}", self.density)]), 12.0, Font::Regular, t.ink2);
            act::slider(ui, "merge", 0xC4_05, Rect::new(r.x + 112.0, y, 260.0, 24.0), &mut self.density, 0.05, 1.0);
            y += 34.0;
        }
        let what = match m {
            "linear" => mark("A weighted average of the models' weights."),
            "slerp" => mark("Spherical interpolation between two models, tensor by tensor."),
            "task_arithmetic" => mark("Adds each model's difference from the base, weighted."),
            "ties" => mark("Keeps the largest changes of each model, resolves sign conflicts by majority, then adds them to the base."),
            "dare_ties" => mark("Randomly drops changes and rescales the rest (DARE), then TIES' sign vote."),
            _ => mark("Randomly drops changes and rescales the rest (DARE), then adds them to the base."),
        };
        ui.paragraph(Rect::new(r.x, y, w, 40.0), &tr(what), 12.0, Font::Regular, t.muted);
        y += 46.0;
        if act::button_enabled(ui, "merge", Rect::new(r.x, y, 150.0, 36.0), &tr("Merge"), ButtonKind::Primary, !self.running() && !self.models.trim().is_empty()) {
            self.act(ctx, "merge", &Json::object());
        }
        if let Some((op, Ok(j))) = &self.last {
            if op == "merge" {
                let y = y + 56.0;
                stat(ui, Rect::new(r.x, y, 200.0, 56.0), &tr("Tensors merged"), &format!("{}", f(j, "tensors") as i64));
                stat(ui, Rect::new(r.x + 208.0, y, 200.0, 56.0), &tr("Written"), &bytes(f(j, "bytes")));
                ui.label(Rect::new(r.x, y + 64.0, r.w, 20.0), s(j, "file"), 11.5, Font::Mono, t.muted);
            }
        }
    }

    fn draw_lora(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if let Some(k) = segmented(ui, Rect::new(r.x, r.y, 520.0, 30.0), &LORA_NAMES, self.lora_mode) {
            self.lora_mode = k;
            self.reset_output();
        }
        let w = r.w * 0.62;
        let mut y = r.y + 44.0;
        let (la, lb) = match self.lora_mode {
            0 => (tr("Base model"), tr("Adapter")),
            1 => (tr("Base model"), tr("Fine-tuned model")),
            _ => (tr("Adapter"), String::new()),
        };
        let mut a = self.lora_a.clone();
        y = self.path_row(ui, r.x, y, w, &la, 0xC5_01, &mut a);
        self.lora_a = a;
        if !lb.is_empty() {
            let mut b = self.lora_b.clone();
            y = self.path_row(ui, r.x, y, w, &lb, 0xC5_02, &mut b);
            self.lora_b = b;
        }
        let mut out = self.output.clone();
        y = self.path_row(ui, r.x, y, w, &tr("Output"), 0xC5_03, &mut out);
        if out != self.output {
            self.choose_output(out);
        }
        if self.lora_mode > 0 {
            ui.label(Rect::new(r.x, y, 110.0, 24.0), &trf("rank = {}", &[&(self.rank as i64)]), 12.0, Font::Regular, t.ink2);
            act::slider(ui, "lora", 0xC5_04, Rect::new(r.x + 112.0, y, 260.0, 24.0), &mut self.rank, 1.0, 256.0);
            self.rank = self.rank.round();
            y += 34.0;
        }
        let mode = LORA_MODES[self.lora_mode];
        if act::button_enabled(ui, "lora", Rect::new(r.x, y, 150.0, 36.0), &tr("Run"), ButtonKind::Primary, !self.running()) {
            self.act(ctx, "lora", &obj! { "mode" => mode });
        }
        if let Some((op, Ok(j))) = &self.last {
            if op.starts_with("lora") {
                let y = y + 52.0;
                let err = j.get("mean_rel_error").or_else(|| j.get("max_rel_error")).and_then(Json::as_f64);
                stat(ui, Rect::new(r.x, y, 200.0, 56.0), &tr("Matrices"), &format!("{}", j.get("matrices").or_else(|| j.get("merged_matrices")).and_then(Json::as_i64).unwrap_or(0)));
                if let Some(e) = err {
                    stat(ui, Rect::new(r.x + 208.0, y, 200.0, 56.0), &tr("Relative error"), &format!("{:.4}", e));
                }
            }
        }
        let _ = error;
    }
}
