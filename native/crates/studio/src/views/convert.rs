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
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{segmented, stat, ActionSpec, Section, View};
use crate::components::act;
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
    /// Pending OS file picker target:
    /// 1 = Input, 2 = Output, 3 = Imatrix, 4 = Fidelity base, 5 = Fidelity quant,
    /// 6 = Merge models (append), 7 = Merge base, 8 = LoRA A, 9 = LoRA B.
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
            tab: std::env::var("MODELDIVE_CONVERT_TAB")
                .ok()
                .and_then(|t| TAB_IDS.iter().position(|x| *x == t))
                .unwrap_or(0),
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
            Some(4) => {
                self.fid_base = path.to_string();
            }
            Some(5) => {
                self.fid_quant = path.to_string();
            }
            Some(6) => {
                if self.models.trim().is_empty() {
                    self.models = format!("{path}:0.5");
                } else {
                    self.models = format!("{}, {path}:0.5", self.models.trim());
                }
                self.reset_output();
            }
            Some(7) => {
                self.base = path.to_string();
                self.reset_output();
            }
            Some(8) => {
                self.lora_a = path.to_string();
                self.reset_output();
            }
            Some(9) => {
                self.lora_b = path.to_string();
                self.reset_output();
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
        self.advanced = ctx.settings.is_advanced();
        if let Some(k) = draw_convert_mode_bar(ui, Rect::new(body.x, body.y, body.w, 36.0), self.tab) {
            self.tab = k;
            self.output_custom = false;
            self.output = self.default_output();
        }
        let y = body.y + 46.0;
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

    #[allow(clippy::too_many_arguments)]
    fn path_row_pick(
        &mut self,
        ui: &mut Ui,
        row: Rect,
        label: &str,
        placeholder: &str,
        id: u64,
        value: &mut String,
        save: bool,
        target: u8,
    ) -> f32 {
        let t = ui.theme.clone();
        let browse_lbl = tr("Browse…");
        let bw = ui.button_width(&browse_lbl).clamp(68.0, 96.0);
        let lbl_col = if row.w < 330.0 { 76.0 } else { 104.0 };
        ui.label(ui.at(row, 0.0, lbl_col - 6.0, row.y, 30.0), label, 12.0, Font::Medium, t.muted);
        let field_w = (row.w - lbl_col - bw - 8.0).max(40.0);
        act::text_field(ui, "paths", id, ui.at(row, lbl_col, field_w, row.y, 30.0), value, placeholder);
        if ui.button(ui.at(row, lbl_col + field_w + 8.0, bw, row.y, 30.0), &browse_lbl, ButtonKind::Normal) {
            self.pick_target = Some(target);
            if save {
                let suggested = Path::new(value.as_str())
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "model.safetensors".into());
                modeldive_ui::request_save(&suggested);
            } else {
                modeldive_ui::request_open(true);
            }
        }
        row.y + 38.0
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
        let row = Rect::new(x, y, w, 30.0);
        let browse_lbl = tr("Browse…");
        let bw = ui.button_width(&browse_lbl).clamp(64.0, 92.0);
        let lbl_col = if w < 310.0 { 78.0 } else { 106.0 };
        let lw = ui.text_width(label, 12.0, Font::Medium).min(lbl_col - 26.0).max(24.0);
        ui.label(ui.at(row, 0.0, lw + 4.0, y, 30.0), label, 12.0, Font::Medium, t.muted);
        let info_r = ui.at(row, lw + 6.0, 16.0, y + 7.0, 16.0);
        crate::components::help::info_at(ui, info_r.x, info_r.y, label, || help_md.to_string());
        let field_w = (w - lbl_col - bw - 6.0).max(24.0);
        act::text_field(ui, "paths", id, ui.at(row, lbl_col, field_w, y, 30.0), value, placeholder);
        if ui.button(ui.at(row, lbl_col + field_w + 6.0, bw.min((w - lbl_col - field_w - 6.0).max(0.0)), y, 30.0), &browse_lbl, ButtonKind::Normal) {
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
        let accent = convert_tab_color(0, t.dark);
        let ok_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
        let lw = (r.w * 0.45).clamp(320.0, (r.w - 300.0).max(300.0)).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(240.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(220.0), r.y, r.h);

        let inner_box = ui.panel(left, &tr("Quantisation Recipe"));
        let mut open_zoo = false;
        ui.scroll(id("convert-recipe-scroll"), inner_box, |ui, inner| {
            let mut y = inner.y;
            let iw = (inner.w - 6.0).max(160.0);

            // 1) Icon-equipped 1-click Quick Recipes strip.
            ui.label(ui.at(Rect::new(inner.x, y, iw, 18.0), 0.0, iw, y, 18.0), &tr("Quick recipes"), 11.5, Font::Bold, t.muted);
            y += 22.0;
            let quick: [(String, &str, bool, u8, Color); 4] = [
                (tr("GGUF Q4_K_M"), "4-bit", self.format == 0 && self.preset == 4, 0, convert_tab_color(0, t.dark)),
                (tr("GGUF Q8_0"), "8-bit", self.format == 0 && self.preset == 0, 1, convert_tab_color(1, t.dark)),
                (tr("MLX 4-bit"), "Apple", self.format == 1 && self.mlx_mode == 0 && self.mlx_bits == 2, 2, convert_tab_color(2, t.dark)),
                (tr("HF FP8"), "GPU", self.format == 2 && self.hq_method == 3, 3, convert_tab_color(4, t.dark)),
            ];
            let q_widths: Vec<f32> = quick
                .iter()
                .map(|(lbl, tag, _, _, _)| ui.text_width(lbl, 11.0, Font::Bold) + ui.text_width(tag, 9.0, Font::Medium) + 46.0)
                .collect();
            let q_tot: f32 = q_widths.iter().sum::<f32>() + (quick.len().saturating_sub(1)) as f32 * 7.0;
            let mut picked_q: Option<u8> = None;
            crate::components::hstrip(ui, id("conv-quick-recipes"), Rect::new(inner.x, y, iw, 32.0), q_tot, t.surface, |ui, sr, sx| {
                let mut qx = 0.0f32;
                for ((lbl, tag, active, kind, col), &qw) in quick.iter().zip(&q_widths) {
                    let cr = ui.at(sr, qx - sx, qw, sr.y + 1.0, 30.0);
                    let hov = ui.hover(cr);
                    ui.canvas.fill_round_rect(
                        cr,
                        8.0,
                        if *active {
                            col.with_alpha(if t.dark { 0.24 } else { 0.13 })
                        } else if hov {
                            t.surface.mix(*col, if t.dark { 0.10 } else { 0.05 })
                        } else {
                            t.wash.with_alpha(if t.dark { 0.45 } else { 0.55 })
                        },
                    );
                    ui.canvas.stroke_round_rect(
                        cr,
                        8.0,
                        if *active { 1.3 } else { 1.0 },
                        if *active { col.with_alpha(0.78) } else if hov { col.with_alpha(0.42) } else { t.border.with_alpha(0.68) },
                    );
                    let ic = ui.at(cr, 8.0, 14.0, cr.y + 8.0, 14.0);
                    draw_quick_recipe_icon(ui.canvas, ic, *kind, if *active || hov { *col } else { t.muted });
                    let lw_t = ui.text_width(lbl, 11.0, Font::Bold);
                    ui.label(ui.at(cr, 26.0, lw_t + 4.0, cr.y + 6.0, 18.0), lbl, 11.0, if *active { Font::Bold } else { Font::Medium }, if *active { *col } else { t.ink });
                    let tag_w = ui.text_width(tag, 9.0, Font::Medium) + 8.0;
                    let tr_r = ui.at(cr, cr.w - tag_w - 6.0, tag_w, cr.y + 7.0, 16.0);
                    ui.canvas.fill_round_rect(tr_r, 4.0, col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                    ui.label_center(tr_r, tag, 9.0, Font::Medium, *col);
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, cr, lbl, *active) {
                        picked_q = Some(*kind);
                    }
                    qx += qw + 7.0;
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
            y += 42.0;

            // 2) Input & Output path pickers.
            let (mut input, mut output) = (self.input.clone(), self.output.clone());
            y = self.path_row_browse(
                ui,
                inner.x,
                y,
                iw,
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
                iw,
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
            y += 4.0;

            // 3) Visual Output Format Selector with bespoke icons (GGUF / MLX / Hugging Face).
            let fmt_row = Rect::new(inner.x, y, iw, 20.0);
            let fmt_lbl = tr("Output format");
            let flw = ui.text_width(&fmt_lbl, 11.5, Font::Bold).min(iw - 26.0);
            ui.label(ui.at(fmt_row, 0.0, flw + 4.0, y, 18.0), &fmt_lbl, 11.5, Font::Bold, t.muted);
            let info_r = ui.at(fmt_row, flw + 6.0, 16.0, y + 1.0, 16.0);
            crate::components::help::info_at(ui, info_r.x, info_r.y, &fmt_lbl, || {
                "### Output Format\n- **GGUF**: Runs in `llama.cpp`, `Ollama`, `LM Studio`, and `ModelDive`.\n- **MLX**: Apple Silicon folder layout for `mlx-lm` and `ModelDive`.\n- **Hugging Face**: `GPTQ`, `AWQ`, `FP8`, `EXL2`, `HQQ`, `bitsandbytes`, and `QuIP#` folders.".into()
            });
            y += 22.0;
            modeldive_ui::audit::bind("format");
            let f_gap = 8.0;
            let fw = (iw - 2.0 * f_gap) / 3.0;
            let f_subs = [tr("Universal"), tr("Apple GPU"), tr("vLLM / PyTorch")];
            for (k, &fname) in FORMATS.iter().enumerate() {
                let fr = ui.at(Rect::new(inner.x, y, iw, 44.0), k as f32 * (fw + f_gap), fw, y, 44.0);
                let on = self.format == k;
                let hov = ui.hover(fr);
                let fc = match k {
                    0 => convert_tab_color(0, t.dark),
                    1 => convert_tab_color(2, t.dark),
                    _ => convert_tab_color(4, t.dark),
                };
                ui.canvas.fill_round_rect(
                    fr,
                    8.5,
                    if on {
                        fc.with_alpha(if t.dark { 0.22 } else { 0.11 })
                    } else if hov {
                        t.surface.mix(fc, if t.dark { 0.09 } else { 0.045 })
                    } else {
                        t.wash.with_alpha(if t.dark { 0.42 } else { 0.45 })
                    },
                );
                ui.canvas.stroke_round_rect(
                    fr,
                    8.5,
                    if on { 1.35 } else { 1.0 },
                    if on { fc.with_alpha(0.78) } else if hov { fc.with_alpha(0.40) } else { t.border.with_alpha(0.65) },
                );
                let ic = ui.at(fr, 9.0, 18.0, fr.y + 13.0, 18.0);
                draw_format_icon(ui.canvas, ic, k, if on || hov { fc } else { t.muted });
                ui.label(ui.at(fr, 32.0, (fr.w - 38.0).max(24.0), fr.y + 6.0, 16.0), fname, 11.5, if on { Font::Bold } else { Font::Medium }, if on { fc } else { t.ink });
                ui.label(ui.at(fr, 32.0, (fr.w - 38.0).max(24.0), fr.y + 23.0, 14.0), &f_subs[k], 9.5, Font::Regular, t.muted);
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(fr) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, fr, fname, on) {
                    self.format = k;
                    self.reset_output();
                    self.plan = None;
                }
            }
            y += 54.0;

            // 4) Format-specific precision controls.
            if self.format == 2 {
                y = self.draw_hf_recipe(ui, Rect::new(inner.x, y, iw, inner.h), y);
            } else if self.format == 1 {
                y = self.draw_mlx_recipe(ui, Rect::new(inner.x, y, iw, inner.h), y);
            } else {
                let preset_row = Rect::new(inner.x, y, iw, 20.0);
                let preset_lbl = tr("Quantisation preset");
                let plw = ui.text_width(&preset_lbl, 11.5, Font::Bold).min(iw - 26.0);
                ui.label(ui.at(preset_row, 0.0, plw + 4.0, y, 18.0), &preset_lbl, 11.5, Font::Bold, t.muted);
                let pinfo = ui.at(preset_row, plw + 6.0, 16.0, y + 1.0, 16.0);
                crate::components::help::info_at(ui, pinfo.x, pinfo.y, &preset_lbl, || {
                    "### Quantisation Preset\nChoose precision vs. size:\n- `Q4_K_M`: Best everyday balance (~4.8 bpw, great quality).\n- `Q8_0`: Near-lossless 8-bit.\n- `IQ2_*` / `IQ1_*`: Ultra-small — pair with an **Importance matrix**.".into()
                });
                y += 22.0;
                let br_lbl = tr("Browse…");
                let cmp_lbl = tr("Compute");
                let br_w = ui.button_width(&br_lbl).clamp(64.0, 92.0);
                let cmp_w = ui.button_width(&cmp_lbl).clamp(76.0, 108.0);
                let side_by_side = iw >= 164.0 + br_w + cmp_w + 92.0;
                let opts: Vec<String> = PRESETS.iter().map(|p| p.to_string()).collect();
                let preset_w = if self.advanced && side_by_side { 150.0 } else { iw.min(240.0) };
                if let Some(k) = act::dropdown(ui, "preset", 0xC0_03, ui.at(Rect::new(inner.x, y, iw, 30.0), 0.0, preset_w, y, 30.0), &opts, self.preset) {
                    self.preset = k;
                    self.reset_output();
                }
                if self.advanced {
                    let (im_x, im_w, im_y) = if side_by_side {
                        (inner.x + 164.0, iw - 164.0, y)
                    } else {
                        y += 40.0;
                        (inner.x, iw, y + 22.0)
                    };
                    let im_lbl = tr("Importance matrix (optional)");
                    let ilw = ui.text_width(&im_lbl, 11.5, Font::Medium).min((im_w - 26.0).max(80.0));
                    ui.label(Rect::new(im_x, im_y - 22.0, ilw + 4.0, 20.0), &im_lbl, 11.5, Font::Medium, t.muted);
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
                        y = im_y + 40.0;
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
                        y = by + 40.0;
                    }
                    self.imatrix = im;
                    ui.label(Rect::new(inner.x, y, iw, 20.0), &tr("Per-tensor rules (applied after llama.cpp's)"), 11.5, Font::Bold, t.ink2);
                    y += 22.0;
                    let mut remove = None;
                    for (i, (p, ty)) in self.overrides.iter().enumerate().take(8) {
                        ui.label(Rect::new(inner.x, y, iw - 130.0, 24.0), p, 11.5, Font::Mono, t.ink);
                        ui.label(Rect::new(inner.x + iw - 124.0, y, 70.0, 24.0), ty, 11.5, Font::Medium, t.series_strong);
                        if act::button(ui, "override", Rect::new(inner.x + iw - 48.0, y, 48.0, 24.0), "×", ButtonKind::Ghost) {
                            remove = Some(i);
                        }
                        y += 26.0;
                    }
                    if let Some(i) = remove {
                        self.overrides.remove(i);
                        self.plan = None;
                    }
                    let mut pat = self.new_pattern.clone();
                    act::text_field(ui, "override", 0xC0_05, Rect::new(inner.x, y, iw - 190.0, 30.0), &mut pat, "blk.*.ffn_down.weight");
                    self.new_pattern = pat;
                    let topts: Vec<String> = TYPES.iter().map(|p| p.to_string()).collect();
                    if let Some(k) = act::dropdown(ui, "override", 0xC0_06, Rect::new(inner.x + iw - 182.0, y, 100.0, 30.0), &topts, self.new_type) {
                        self.new_type = k;
                    }
                    if act::button_enabled(ui, "override", Rect::new(inner.x + iw - 74.0, y, 74.0, 30.0), &tr("Add"), ButtonKind::Normal, !self.new_pattern.trim().is_empty()) {
                        let p = self.new_pattern.trim().to_string();
                        self.set_override(&p, TYPES[self.new_type]);
                        self.new_pattern.clear();
                    }
                    y += 42.0;
                } else {
                    y += 40.0;
                }
            }

            // 5) Runtime Compatibility Callout Strip.
            let run_txt = runs_in(self.format, if self.format == 2 { HQ_METHODS[self.hq_method] } else { PRESETS[self.preset] });
            let run_h = ui.paragraph_height(iw - 40.0, &run_txt, 11.0, Font::Regular).max(16.0) + 18.0;
            let run_r = Rect::new(inner.x, y, iw, run_h);
            ui.canvas.fill_round_rect(run_r, 8.0, accent.with_alpha(if t.dark { 0.12 } else { 0.06 }));
            ui.canvas.stroke_round_rect(run_r, 8.0, 1.0, accent.with_alpha(if t.dark { 0.28 } else { 0.20 }));
            let r_ic = ui.at(run_r, 10.0, 16.0, run_r.y + 9.0, 16.0);
            ui.canvas.stroke_circle(r_ic.x + 8.0, r_ic.y + 8.0, 6.5, 1.25, accent);
            ui.canvas.polyline(&[(r_ic.x + 5.2, r_ic.y + 8.0), (r_ic.x + 7.2, r_ic.y + 10.2), (r_ic.x + 10.8, r_ic.y + 6.0)], 1.3, accent);
            ui.paragraph(ui.at(run_r, 32.0, (iw - 40.0).max(40.0), run_r.y + 9.0, run_h - 14.0), &run_txt, 11.0, Font::Regular, t.ink2);
            y += run_h + 12.0;

            if self.advanced {
                let mut name = self.recipe.clone();
                act::text_field(ui, "save_recipe", 0xC0_07, Rect::new(inner.x, y, iw - 100.0, 30.0), &mut name, &tr("Recipe name"));
                self.recipe = name;
                if act::button_enabled(ui, "save_recipe", Rect::new(inner.x + iw - 92.0, y, 92.0, 30.0), &tr("Save"), ButtonKind::Normal, !self.recipe.trim().is_empty()) {
                    let n = self.recipe.clone();
                    self.act(ctx, "save_recipe", &obj! { "name" => n });
                }
                y += 38.0;
                let saved = self.saved_recipes.get_or_insert_with(|| ops::list_recipes(&recipes_dir())).clone();
                if !saved.is_empty() {
                    let sws: Vec<f32> = saved.iter().map(|(n, _)| ui.button_width(n) + 8.0).collect();
                    let stot: f32 = sws.iter().sum::<f32>() + (saved.len().saturating_sub(1)) as f32 * 6.0;
                    let mut picked_saved: Option<usize> = None;
                    crate::components::hstrip(ui, id("conv-saved-recipes"), Rect::new(inner.x, y, iw, 28.0), stot, t.surface, |ui, sr, sx| {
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
                    y += 36.0;
                }
            }

            // 6) Readiness checklist OR live pre-run estimate.
            let has_input = !self.input.trim().is_empty();
            if has_input {
                self.estimate_line(ui, Rect::new(inner.x, y, iw, 22.0));
                y += 28.0;
            } else {
                let chk_r = Rect::new(inner.x, y, iw, 68.0);
                ui.canvas.fill_round_rect(chk_r, 8.5, t.wash.with_alpha(if t.dark { 0.45 } else { 0.60 }));
                let items = [
                    (false, tr("Pick a local safetensors folder or .gguf file above")),
                    (true, trf("Target ready: {} · {}", &[&FORMATS[self.format], &self.active_target_label()])),
                    (self.auto_parity, tr("Automatic fidelity parity check enabled after export")),
                ];
                for (idx, (ok, txt)) in items.iter().enumerate() {
                    let ry = chk_r.y + 8.0 + idx as f32 * 18.0;
                    let dot = ui.at(chk_r, 10.0, 12.0, ry + 2.0, 12.0);
                    let dc = if *ok { ok_col } else { t.muted };
                    if *ok {
                        ui.canvas.fill_circle(dot.x + 6.0, dot.y + 6.0, 5.5, dc.with_alpha(if t.dark { 0.25 } else { 0.15 }));
                        ui.canvas.polyline(&[(dot.x + 3.6, dot.y + 6.1), (dot.x + 5.2, dot.y + 7.8), (dot.x + 8.4, dot.y + 4.4)], 1.25, dc);
                    } else {
                        ui.canvas.stroke_circle(dot.x + 6.0, dot.y + 6.0, 4.8, 1.1, dc);
                    }
                    ui.label(ui.at(chk_r, 28.0, (iw - 38.0).max(40.0), ry, 16.0), txt, 10.5, Font::Regular, if *ok { t.ink2 } else { t.muted });
                }
                y += chk_r.h + 12.0;
            }

            // 7) Primary CTA Row.
            let arrow = if ui.state.rtl { "←" } else { "→" };
            let q_lbl = format!("{} {arrow}", tr("Quantise"));
            let q_w = ui.button_width(&q_lbl).clamp(136.0, 190.0);
            let act_row = Rect::new(inner.x, y, iw, 36.0);
            if act::button_enabled(ui, "quantize", ui.at(act_row, 0.0, q_w, y, 36.0), &q_lbl, ButtonKind::Primary, !self.running() && has_input) {
                self.act(ctx, "quantize", &Json::object());
            }
            if !has_input {
                let zoo_lbl = tr("Model Zoo");
                let zw = ui.button_width(&zoo_lbl).clamp(96.0, 140.0);
                if q_w + 10.0 + zw <= iw && ui.button(ui.at(act_row, q_w + 10.0, zw, y, 36.0), &zoo_lbl, ButtonKind::Ghost) {
                    open_zoo = true;
                }
            }
            (y + 44.0 - inner.y).max(0.0)
        });
        if open_zoo {
            ctx.open_in("Model zoo", crate::workspace::Target::new());
        }

        // Right column: Compression Blueprint (when idle) OR Live Per-Tensor Plan (when input loaded).
        let rows: Vec<Json> = match self.plan.as_mut().and_then(|j| j.ok()) {
            Some(p) => p.get("tensors").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default(),
            None => Vec::new(),
        };
        if rows.is_empty() {
            let panel = ui.panel(right, &tr("Compression Blueprint & Preset Guide"));
            let mut browse_now = false;
            let mut zoo_now = false;
            let mut pick_preset: Option<(usize, usize)> = None;
            ui.scroll(id("convert-blueprint-scroll"), panel, |ui, a| {
                let mut y = a.y;
                let aw = (a.w - 6.0).max(180.0);
                let (bpw, quality_lbl, note) = self.active_preset_profile();
                let ratio = (bpw / 16.0).clamp(0.08, 1.0);
                let save_pct = ((1.0 - ratio) * 100.0).max(0.0).round() as i32;
                let shrink_x = (16.0 / bpw.max(1.0)).max(1.0);

                // A) Live Pure-Vector Compression Pipeline Visual Card.
                let diag_r = Rect::new(a.x, y, aw, 118.0);
                draw_compression_diagram(ui, diag_r, FORMATS[self.format], &self.active_target_label(), bpw, save_pct, accent, ok_col);
                y += diag_r.h + 12.0;

                // B) 3 Dynamic Metric KPI Tiles.
                let kw = (aw - 16.0) / 3.0;
                let kpis = [
                    (tr("Precision"), format!("~{bpw:.1} bits/wt"), accent, 0u8),
                    (tr("Size Shrink"), format!("~{shrink_x:.1}× smaller"), ok_col, 1u8),
                    (tr("Quality"), tr(quality_lbl), if t.dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) }, 2u8),
                ];
                let krow = Rect::new(a.x, y, aw, 58.0);
                for (i, (k_lbl, k_val, kc, kind)) in kpis.iter().enumerate() {
                    let tile = ui.at(krow, i as f32 * (kw + 8.0), kw, y, 58.0);
                    ui.card(tile);
                    let ic = ui.at(tile, 10.0, 24.0, tile.y + 17.0, 24.0);
                    ui.canvas.fill_round_rect(ic, 6.5, kc.with_alpha(if t.dark { 0.22 } else { 0.11 }));
                    draw_convert_kpi_icon(ui.canvas, ic.inset(4.5), *kind, *kc);
                    ui.label(ui.at(tile, 42.0, (tile.w - 48.0).max(24.0), tile.y + 10.0, 14.0), k_lbl, 10.0, Font::Medium, t.muted);
                    ui.label(ui.at(tile, 42.0, (tile.w - 48.0).max(24.0), tile.y + 27.0, 18.0), k_val, 13.0, Font::Bold, t.ink);
                }
                y += 70.0;

                // C) Interactive Format Preset Comparison Chart (click any row to select it!).
                ui.label(ui.at(Rect::new(a.x, y, aw, 18.0), 0.0, aw, y, 18.0), &tr("Compare presets (click a row to apply)"), 11.5, Font::Bold, t.ink);
                y += 22.0;
                let cmp_rows: Vec<(&str, f32, &str, bool, usize, usize)> = match self.format {
                    0 => vec![
                        ("Q8_0", 8.5, mark("Near-lossless · largest"), self.preset == 0, 0, 0),
                        ("Q6_K", 6.6, mark("High fidelity · great for coding"), self.preset == 1, 0, 1),
                        ("Q4_K_M", 4.8, mark("Best everyday balance (recommended)"), self.preset == 4, 0, 4),
                        ("Q3_K_M", 3.9, mark("Compact · fits tighter RAM"), self.preset == 6, 0, 6),
                    ],
                    1 => vec![
                        ("MLX 8-bit", 8.0, mark("Near-lossless Apple Silicon"), self.mlx_mode == 0 && self.mlx_bits == 5, 1, 5),
                        ("MLX 4-bit", 4.0, mark("Fast & balanced (recommended)"), self.mlx_mode == 0 && self.mlx_bits == 2, 1, 2),
                        ("MLX 3-bit", 3.0, mark("Compact for 8–16 GB Macs"), self.mlx_mode == 0 && self.mlx_bits == 1, 1, 1),
                        ("MLX 2-bit", 2.0, mark("Smallest footprint · lower fidelity"), self.mlx_mode == 0 && self.mlx_bits == 0, 1, 0),
                    ],
                    _ => vec![
                        ("FP8", 8.0, mark("Fast NVIDIA Hopper/Ada · high fidelity"), self.hq_method == 3, 2, 3),
                        ("AWQ 4-bit", 4.5, mark("Activation-aware · vLLM / TGI"), self.hq_method == 1, 2, 1),
                        ("GPTQ 4-bit", 4.5, mark("Calibrated 4-bit · broad support"), self.hq_method == 0, 2, 0),
                        ("NF4 4-bit", 4.5, mark("Zero-calibration bitsandbytes"), self.hq_method == 4, 2, 4),
                    ],
                };
                for (name, r_bpw, desc, on, fmt_k, idx_k) in cmp_rows {
                    let row = Rect::new(a.x, y, aw, 34.0);
                    let hov = ui.hover(row);
                    ui.canvas.fill_round_rect(
                        row,
                        7.5,
                        if on { accent.with_alpha(if t.dark { 0.20 } else { 0.10 }) } else if hov { t.wash } else { t.surface },
                    );
                    ui.canvas.stroke_round_rect(
                        row,
                        7.5,
                        if on { 1.25 } else { 1.0 },
                        if on { accent.with_alpha(0.75) } else { t.border.with_alpha(0.55) },
                    );
                    let name_w = 88.0;
                    ui.label(ui.at(row, 10.0, name_w, row.y + 8.0, 18.0), name, 11.5, Font::Bold, if on { accent } else { t.ink });
                    let bar_w = (aw * 0.24).clamp(64.0, 118.0);
                    let br = ui.at(row, name_w + 10.0, bar_w, row.y + 13.0, 8.0);
                    ui.canvas.fill_round_rect(br, 4.0, t.track);
                    ui.canvas.fill_round_rect(ui.at(br, 0.0, (br.w * (r_bpw / 10.0).clamp(0.12, 1.0)).max(6.0), br.y, br.h), 4.0, if on { accent } else { ok_col.with_alpha(0.72) });
                    let dx = name_w + bar_w + 20.0;
                    ui.label(ui.at(row, dx, (aw - dx - 10.0).max(40.0), row.y + 8.0, 18.0), &tr(desc), 10.5, Font::Regular, if on { t.ink } else { t.muted });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(row) {
                        pick_preset = Some((fmt_k, idx_k));
                    }
                    y += 40.0;
                }
                y += 6.0;

                // D) Actionable Get-Started Footer Banner.
                let tip_r = Rect::new(a.x, y, aw, 68.0);
                ui.canvas.fill_round_rect(tip_r, 9.0, t.wash.with_alpha(if t.dark { 0.55 } else { 0.72 }));
                ui.canvas.stroke_round_rect(tip_r, 9.0, 1.0, t.border.with_alpha(0.60));
                ui.label(ui.at(tip_r, 12.0, (aw - 24.0).max(40.0), tip_r.y + 8.0, 16.0), &tr(note), 11.0, Font::Medium, t.ink2);
                let b1_lbl = tr("Browse Input Model…");
                let b2_lbl = tr("Explore Model Zoo");
                let b1w = ui.button_width(&b1_lbl).clamp(132.0, 186.0);
                let b2w = ui.button_width(&b2_lbl).clamp(124.0, 176.0);
                if ui.button(ui.at(tip_r, 12.0, b1w, tip_r.y + 32.0, 28.0), &b1_lbl, ButtonKind::Primary) {
                    browse_now = true;
                }
                if 12.0 + b1w + 10.0 + b2w <= aw && ui.button(ui.at(tip_r, 12.0 + b1w + 10.0, b2w, tip_r.y + 32.0, 28.0), &b2_lbl, ButtonKind::Normal) {
                    zoo_now = true;
                }
                y += tip_r.h + 8.0;
                y - a.y
            });
            if let Some((fmt_k, idx_k)) = pick_preset {
                self.format = fmt_k;
                match fmt_k {
                    0 => self.preset = idx_k,
                    1 => {
                        self.mlx_mode = 0;
                        self.mlx_bits = idx_k;
                    }
                    _ => self.hq_method = idx_k,
                }
                self.reset_output();
                self.plan = None;
            }
            if browse_now {
                self.pick_target = Some(1);
                modeldive_ui::request_open(true);
            }
            if zoo_now {
                ctx.open_in("Model zoo", crate::workspace::Target::new());
            }
            return;
        }

        // Loaded tensor plan view.
        let inner = ui.panel(right, &tr("What each tensor becomes"));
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
        let mut x = 0.0f32;
        let show_n = counts.len().clamp(1, 6);
        let sw = (inner.w / show_n as f32).min(160.0) - 8.0;
        for (ty, n, b) in counts.iter().take(6) {
            stat(ui, ui.at(inner, x, sw, inner.y, 54.0), &format!("{ty} × {n}"), &bytes(*b));
            x += sw + 8.0;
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

    fn active_target_label(&self) -> String {
        match self.format {
            0 => PRESETS[self.preset].to_string(),
            1 => self.mlx_label(),
            _ => self.hq_label(),
        }
    }

    /// Estimated bits-per-weight, plain-English quality tier, and practical tip for the current recipe.
    fn active_preset_profile(&self) -> (f32, &'static str, &'static str) {
        match self.format {
            0 => match PRESETS[self.preset] {
                "F16" | "BF16" => (16.0, mark("Lossless"), mark("Pick a model to inspect exact per-tensor sizes and memory estimates.")),
                "Q8_0" => (8.5, mark("Near-Lossless"), mark("8-bit keeps almost identical outputs while cutting RAM nearly in half.")),
                "Q6_K" => (6.6, mark("Very High"), mark("6-bit is ideal for coding & math models when you want extra precision.")),
                "Q5_K_M" | "Q5_K_S" => (5.6, mark("Very High"), mark("5-bit balances sharp reasoning with ~3× smaller model files.")),
                "Q4_K_M" | "Q4_K_S" | "IQ4_NL" | "IQ4_XS" => (4.8, mark("Sweet Spot"), mark("4-bit Q4_K_M is the #1 everyday choice — ~70% smaller with minimal quality loss.")),
                "Q3_K_M" | "Q3_K_S" | "IQ3_M" | "IQ3_S" | "IQ3_XS" | "IQ3_XXS" => (3.6, mark("Compact"), mark("3-bit fits larger models onto 8–12 GB machines; pair with an imatrix for best quality.")),
                _ => (2.3, mark("Ultra-Tiny"), mark("Sub-3-bit maximises compression — use an Importance Matrix in Advanced mode.")),
            },
            1 => {
                let bits = match self.mlx_mode {
                    0 => MLX_BITS[self.mlx_bits].parse::<f32>().unwrap_or(4.0),
                    2 => 8.0,
                    _ => 4.0,
                };
                if bits >= 7.5 {
                    (bits, mark("Near-Lossless"), mark("Apple Silicon native MLX 8-bit — fast Metal kernels with near-original accuracy."))
                } else if bits >= 3.8 {
                    (bits, mark("Sweet Spot"), mark("Apple Silicon MLX 4-bit — ~4× smaller with unified-memory Metal acceleration."))
                } else {
                    (bits, mark("Compact"), mark("Compact MLX quantisation for running larger models on MacBooks."))
                }
            }
            _ => match HQ_METHODS[self.hq_method] {
                "fp8" | "int8" | "smoothquant" => (8.0, mark("Near-Lossless"), mark("8-bit Hugging Face folder — ideal for fast vLLM / SGLang GPU serving.")),
                "exl2" => (HQ_BPW[self.hq_bpw].parse::<f32>().unwrap_or(4.5), mark("Mixed-Bit"), mark("EXL2 measures every block to allocate extra bits where accuracy matters most.")),
                "quip#" => (2.0, mark("Ultra-Tiny"), mark("QuIP# uses Hadamard rotations + E8 lattice coding for 2-bit GPU compression.")),
                _ => (4.5, mark("High Quality"), mark("4-bit Hugging Face folder ready for transformers, vLLM, and ModelDive.")),
            },
        }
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
        let accent = convert_tab_color(1, t.dark);
        let arrow = if ui.state.rtl { "←" } else { "→" };

        if let Some(j) = self.fid.clone() {
            // Measured Fidelity Results: top setup bar + 6 KPI cards + Block RMS chart + Tensor sensitivity table.
            let mut y = r.y;
            let bar = Rect::new(r.x, y, r.w, 84.0);
            let inner_b = ui.panel(bar, &tr("Fidelity Comparison Setup"));
            let col_w = (inner_b.w - 190.0).max(200.0);
            let (mut b, mut q) = (self.fid_base.clone(), self.fid_quant.clone());
            let mut py = inner_b.y;
            py = self.path_row_pick(ui, ui.at(inner_b, 0.0, col_w, py, 30.0), &tr("Original"), &tr("Original full-precision model…"), 0xC1_01, &mut b, false, 4);
            let _ = self.path_row_pick(ui, ui.at(inner_b, 0.0, col_w, py, 30.0), &tr("Quantised"), &tr("Quantised model to verify…"), 0xC1_02, &mut q, false, 5);
            self.fid_base = b;
            self.fid_quant = q;
            let ml = format!("{} {arrow}", tr("Measure"));
            if act::button_enabled(ui, "fidelity", ui.at(inner_b, col_w + 16.0, 168.0, inner_b.y + 18.0, 36.0), &ml, ButtonKind::Primary, !self.running() && !self.fid_quant.is_empty()) {
                self.act(ctx, "fidelity", &Json::object());
            }
            y += 96.0;
            let cards = [
                (tr("KL divergence (mean)"), format!("{:.5}", f(&j, "kld_mean"))),
                (tr("KL p99"), format!("{:.4}", f(&j, "kld_p99"))),
                (tr("KL max"), format!("{:.3}", f(&j, "kld_max"))),
                (tr("Same top token"), format!("{:.1}%", f(&j, "top1_agreement") * 100.0)),
                (tr("Perplexity"), format!("{:.3} → {:.3}", f(&j, "ppl_base"), f(&j, "ppl_quant"))),
                (tr("Tokens scored"), format!("{}", f(&j, "tokens") as i64)),
            ];
            let w = (r.w - 5.0 * 8.0) / 6.0;
            let crow = Rect::new(r.x, y, r.w, 58.0);
            for (i, (k, v)) in cards.iter().enumerate() {
                stat(ui, ui.at(crow, i as f32 * (w + 8.0), w, y, 58.0), k, v);
            }
            y += 70.0;
            let h = (r.bottom() - y).max(200.0);
            let hrow = Rect::new(r.x, y, r.w, h);
            let chart_r = ui.at(hrow, 0.0, r.w * 0.5 - 8.0, y, h);
            let table_r = ui.at(hrow, r.w * 0.5 + 8.0, r.w * 0.5 - 8.0, y, h);
            let inner = ui.panel(chart_r, &tr("Error after each block (relative)"));
            let vals: Vec<f32> = j.get("layer_rel_mse").and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0).sqrt() as f32).collect()).unwrap_or_default();
            let series = [Series { name: &tr("relative RMS error"), values: &vals, color: accent }];
            charts::line_chart(ui, inner, &series, &|i| trf("block {}", &[&i]));
            let inner = ui.panel(table_r, &tr("Which tensors suffer most"));
            self.draw_sensitivity(ui, ctx, inner, false);
            return;
        }

        // Idle Fidelity Interface: 2-column setup + visual KL distribution diagram & metric guide.
        let lw = (r.w * 0.45).clamp(310.0, (r.w - 290.0).max(290.0)).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(240.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(220.0), r.y, r.h);

        let lp = ui.panel(left, &tr("Compare Original vs Quantised"));
        ui.scroll(id("convert-fid-left"), lp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(160.0);
            ui.paragraph(Rect::new(a.x, y, aw, 36.0), &tr("Run both models on identical calibration text to measure exact token-by-token drift and pinpoint which layers lose precision."), 11.5, Font::Regular, t.ink2);
            y += 42.0;
            let (mut b, mut q) = (self.fid_base.clone(), self.fid_quant.clone());
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Original"), &tr("Base FP16 / BF16 model…"), 0xC1_01, &mut b, false, 4);
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Quantised"), &tr("Quantised .gguf / MLX / HF model…"), 0xC1_02, &mut q, false, 5);
            self.fid_base = b;
            self.fid_quant = q;
            y += 8.0;
            let mut auto = self.auto_parity;
            if act::checkbox(ui, "parity", ui.at(Rect::new(a.x, y, aw, 24.0), 0.0, aw, y, 24.0), &tr("Run automatic parity check after every conversion"), &mut auto) {
                self.auto_parity = auto;
            }
            y += 34.0;
            let ml = format!("{} {arrow}", tr("Measure Fidelity"));
            let mw = ui.button_width(&ml).clamp(150.0, 220.0);
            if act::button_enabled(ui, "fidelity", ui.at(Rect::new(a.x, y, aw, 36.0), 0.0, mw, y, 36.0), &ml, ButtonKind::Primary, !self.running() && !self.fid_quant.trim().is_empty()) {
                self.act(ctx, "fidelity", &Json::object());
            }
            y + 44.0 - a.y
        });

        let rp = ui.panel(right, &tr("How Fidelity Verification Works"));
        ui.scroll(id("convert-fid-right"), rp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(180.0);
            let diag = Rect::new(a.x, y, aw, 132.0);
            draw_fidelity_diagram(ui, diag, accent, convert_tab_color(0, t.dark));
            y += diag.h + 14.0;

            let guides = [
                (tr("KL Divergence (< 0.05 = Excellent)"), tr("Measures how far the quantised next-token probability distribution drifts from the full-precision model."), accent),
                (tr("Top-1 Token Match (> 95% = Crisp)"), tr("Share of positions where both models pick the exact same most-likely next token."), convert_tab_color(0, t.dark)),
                (tr("Per-Tensor Sensitivity Map"), tr("Ranks every attention & MLP weight matrix by RMS error so Mixed Precision can protect weak layers."), convert_tab_color(2, t.dark)),
            ];
            for (title, desc, col) in guides {
                let dh = ui.paragraph_height(aw - 48.0, &desc, 11.0, Font::Regular).max(16.0);
                let ch = (36.0 + dh).max(58.0);
                let card = Rect::new(a.x, y, aw, ch);
                ui.card(card);
                let dot = ui.at(card, 12.0, 22.0, card.y + 12.0, 22.0);
                ui.canvas.fill_round_rect(dot, 6.0, col.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                ui.canvas.fill_circle(dot.x + 11.0, dot.y + 11.0, 4.0, col);
                ui.label(ui.at(card, 42.0, (aw - 52.0).max(40.0), card.y + 10.0, 16.0), &title, 12.0, Font::Bold, t.ink);
                ui.paragraph(ui.at(card, 42.0, (aw - 52.0).max(40.0), card.y + 28.0, dh + 4.0), &desc, 11.0, Font::Regular, t.muted);
                y += ch + 8.0;
            }
            y + 8.0 - a.y
        });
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
        let accent = convert_tab_color(2, t.dark);
        let arrow = if ui.state.rtl { "←" } else { "→" };

        if self.mixed.is_empty() {
            let panel = ui.panel(r, &tr("Per-Tensor Mixed Precision Tuner"));
            let mut goto_fid = false;
            let mut goto_quant = false;
            ui.scroll(id("convert-mixed-empty"), panel, |ui, a| {
                let mut y = a.y;
                let aw = (a.w - 6.0).max(200.0);
                // Precision upgrade ladder banner.
                let ladder_r = Rect::new(a.x, y, aw, 74.0);
                ui.canvas.fill_round_rect(ladder_r, 10.0, accent.with_alpha(if t.dark { 0.14 } else { 0.06 }));
                ui.canvas.stroke_round_rect(ladder_r, 10.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));
                ui.label(ui.at(ladder_r, 14.0, aw - 28.0, ladder_r.y + 10.0, 18.0), &tr("Keep most tensors small (4-bit) while upgrading only the sensitive ones"), 12.5, Font::Bold, t.ink);
                let steps = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16"];
                let mut sx = 14.0f32;
                for (i, st) in steps.iter().enumerate() {
                    let chip = ui.at(ladder_r, sx, 54.0, ladder_r.y + 38.0, 24.0);
                    let alpha = 0.12 + i as f32 * 0.07;
                    ui.canvas.fill_round_rect(chip, 6.0, accent.with_alpha(alpha.min(0.45)));
                    ui.label_center(chip, st, 10.5, Font::Bold, accent);
                    sx += 58.0;
                    if i + 1 < steps.len() {
                        ui.label_center(ui.at(ladder_r, sx, 14.0, ladder_r.y + 38.0, 24.0), arrow, 11.0, Font::Bold, t.muted);
                        sx += 18.0;
                    }
                }
                y += ladder_r.h + 16.0;

                // 3-step visual workflow cards.
                let gap = 12.0;
                let cw = (aw - 2.0 * gap) / 3.0;
                let cards = [
                    ("1", tr("Quantise a model"), tr("Create a fast 4-bit GGUF or MLX baseline on the Quantise tab."), convert_tab_color(0, t.dark)),
                    ("2", tr("Measure fidelity"), tr("Score every weight matrix on calibration text to rank error."), convert_tab_color(1, t.dark)),
                    ("3", tr("Bump sensitive layers"), tr("Click any high-error tensor here to step its precision upward."), accent),
                ];
                let row = Rect::new(a.x, y, aw, 108.0);
                for (i, (num, title, desc, col)) in cards.iter().enumerate() {
                    let card = ui.at(row, i as f32 * (cw + gap), cw, y, 108.0);
                    ui.card(card);
                    let bdg = ui.at(card, 12.0, 24.0, card.y + 12.0, 24.0);
                    ui.canvas.fill_circle(bdg.x + 12.0, bdg.y + 12.0, 11.5, col.with_alpha(if t.dark { 0.25 } else { 0.14 }));
                    ui.label_center(bdg, num, 11.0, Font::Bold, *col);
                    ui.label(ui.at(card, 44.0, (card.w - 54.0).max(40.0), card.y + 14.0, 18.0), title, 12.0, Font::Bold, t.ink);
                    ui.paragraph(ui.at(card, 12.0, (card.w - 24.0).max(40.0), card.y + 44.0, 52.0), desc, 11.0, Font::Regular, t.muted);
                }
                y += 124.0;

                let b1 = format!("{} {arrow}", tr("Go to Fidelity"));
                let b2 = tr("Back to Quantise");
                let b1w = ui.button_width(&b1).clamp(132.0, 190.0);
                let b2w = ui.button_width(&b2).clamp(132.0, 190.0);
                let brow = Rect::new(a.x, y, aw, 34.0);
                if ui.button(ui.at(brow, 0.0, b1w, y, 34.0), &b1, ButtonKind::Primary) {
                    goto_fid = true;
                }
                if b1w + 10.0 + b2w <= aw && ui.button(ui.at(brow, b1w + 10.0, b2w, y, 34.0), &b2, ButtonKind::Normal) {
                    goto_quant = true;
                }
                y + 42.0 - a.y
            });
            if goto_fid {
                self.tab = 1;
            } else if goto_quant {
                self.tab = 0;
            }
            return;
        }

        let panel = ui.panel(r, &tr("Per-Tensor Mixed Precision Tuner"));
        ui.label(Rect::new(panel.x, panel.y, panel.w, 20.0), &tr("Click a tensor to raise its precision; the rules join the recipe on the Quantise tab and can be saved."), 12.0, Font::Regular, t.muted);
        let total: f64 = self.mixed.iter().map(|m| m.3 as f64).sum();
        let raised: f64 = self.mixed.iter().filter(|m| self.overrides.iter().any(|(p, _)| *p == m.0)).map(|m| m.3 as f64).sum();
        if total > 0.0 {
            let frac = (raised / total).clamp(0.0, 1.0) as f32;
            let bar_r = Rect::new(panel.x, panel.y + 26.0, panel.w.min(340.0), 8.0);
            ui.canvas.fill_round_rect(bar_r, 4.0, t.track);
            ui.canvas.fill_round_rect(ui.at(bar_r, 0.0, (bar_r.w * frac).max(4.0), bar_r.y, bar_r.h), 4.0, accent);
            ui.label(ui.at(Rect::new(panel.x, panel.y + 20.0, panel.w, 20.0), bar_r.w + 12.0, (panel.w - bar_r.w - 16.0).max(80.0), panel.y + 20.0, 20.0), &trf("{} of weights customised", &[&format!("{:.1}%", frac * 100.0)]), 11.5, Font::Bold, accent);
        }
        let inner = Rect::new(panel.x, panel.y + 48.0, panel.w, (panel.h - 48.0).max(120.0));
        self.draw_sensitivity(ui, ctx, inner, true);
    }

    fn draw_files(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = convert_tab_color(3, t.dark);
        let arrow = if ui.state.rtl { "←" } else { "→" };
        let lw = (r.w * 0.48).clamp(320.0, (r.w - 280.0).max(280.0)).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(240.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(220.0), r.y, r.h);

        let lp = ui.panel(left, &tr("Cast, Split & File Utilities"));
        ui.scroll(id("convert-files-left"), lp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(160.0);
            if self.advanced {
                if let Some(k) = segmented(ui, ui.at(Rect::new(a.x, y, aw, 30.0), 0.0, aw.min(440.0), y, 30.0), &FILE_OPS, self.file_op) {
                    let op = ["cast", "split", "metadata", "rename"][k];
                    self.act(ctx, "file_op", &obj! { "op" => op });
                }
                y += 40.0;
            } else if self.file_op != 0 {
                ui.label(Rect::new(a.x, y, aw, 20.0), &tr("Switch to Advanced to edit split/metadata/rename options."), 11.5, Font::Regular, t.muted);
                y += 26.0;
            }
            let (mut input, mut output) = (self.input.clone(), self.output.clone());
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Input"), &tr("GGUF or safetensors file/folder…"), 0xC3_01, &mut input, false, 1);
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Output"), &tr("Output path…"), 0xC3_02, &mut output, true, 2);
            if input != self.input {
                self.input = input;
                self.meta = None;
            }
            if output != self.output {
                self.choose_output(output);
            }
            y += 4.0;
            match self.file_op {
                0 | 1 => {
                    ui.label(ui.at(Rect::new(a.x, y, aw, 18.0), 0.0, aw, y, 18.0), &tr("Target precision"), 11.5, Font::Bold, t.muted);
                    y += 22.0;
                    let d_subs = [tr("Training std"), tr("Half float"), tr("Full float")];
                    let dw = (aw - 16.0) / 3.0;
                    let drow = Rect::new(a.x, y, aw, 42.0);
                    for (k, &dt) in DTYPES.iter().enumerate() {
                        let dr = ui.at(drow, k as f32 * (dw + 8.0), dw, y, 42.0);
                        let on = self.dtype == k;
                        let hov = ui.hover(dr);
                        ui.canvas.fill_round_rect(dr, 8.0, if on { accent.with_alpha(if t.dark { 0.22 } else { 0.11 }) } else if hov { t.wash } else { t.wash.with_alpha(0.45) });
                        ui.canvas.stroke_round_rect(dr, 8.0, if on { 1.3 } else { 1.0 }, if on { accent.with_alpha(0.75) } else { t.border.with_alpha(0.65) });
                        ui.label_center(Rect::new(dr.x, dr.y + 5.0, dr.w, 16.0), &dt.to_uppercase(), 12.0, Font::Bold, if on { accent } else { t.ink });
                        ui.label_center(Rect::new(dr.x, dr.y + 22.0, dr.w, 14.0), &d_subs[k], 9.5, Font::Regular, t.muted);
                        if hov {
                            ui.set_cursor(Cursor::Hand);
                        }
                        if ui.clicked(dr) {
                            self.dtype = k;
                            self.reset_output();
                        }
                    }
                    y += 52.0;
                    if self.advanced {
                        ui.label(ui.at(Rect::new(a.x, y, aw, 18.0), 0.0, aw, y, 18.0), &tr("Max shard size (optional)"), 11.5, Font::Medium, t.muted);
                        y += 20.0;
                        let mut sh = self.shard.clone();
                        act::text_field(ui, "cast", 0xC3_03, ui.at(Rect::new(a.x, y, aw, 30.0), 0.0, aw.min(200.0), y, 30.0), &mut sh, &tr("e.g. 2G or 4G"));
                        self.shard = sh;
                        y += 38.0;
                    }
                    let note = tr("GGUF quantised tensors are dequantised; safetensors are re-encoded. Give a sharded folder to merge shards, or set a shard size in Advanced to split.");
                    let nh = ui.paragraph_height(aw, &note, 11.0, Font::Regular).max(20.0);
                    ui.paragraph(Rect::new(a.x, y, aw, nh + 4.0), &note, 11.0, Font::Regular, t.muted);
                    y += nh + 14.0;
                    let wl = format!("{} {arrow}", tr("Write Cast Copy"));
                    let ww = ui.button_width(&wl).clamp(146.0, 210.0);
                    if act::button_enabled(ui, "cast", ui.at(Rect::new(a.x, y, aw, 36.0), 0.0, ww, y, 36.0), &wl, ButtonKind::Primary, !self.running() && !self.input.trim().is_empty()) {
                        self.act(ctx, "cast", &Json::object());
                    }
                    y += 44.0;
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
                        act::text_field(ui, "write_meta", 0xC3_04, Rect::new(a.x, y, aw, 30.0), &mut rn, &tr("rename old:new, … (globs allowed)"));
                        y += 38.0;
                        act::text_field(ui, "write_meta", 0xC3_05, Rect::new(a.x, y, aw, 30.0), &mut st, &tr("strip glob, …"));
                        y += 42.0;
                        self.rename = rn;
                        self.strip = st;
                    } else {
                        let (mut k, mut v) = (self.meta_key.clone(), self.meta_value.clone());
                        let qw = 80.0;
                        let kw = ((aw - qw - 16.0) * 0.45).max(80.0);
                        let vw = (aw - kw - qw - 16.0).max(80.0);
                        let mrow = Rect::new(a.x, y, aw, 30.0);
                        act::text_field(ui, "set_meta", 0xC3_06, ui.at(mrow, 0.0, kw, y, 30.0), &mut k, &tr("key"));
                        act::text_field(ui, "set_meta", 0xC3_07, ui.at(mrow, kw + 8.0, vw, y, 30.0), &mut v, &tr("value"));
                        self.meta_key = k;
                        self.meta_value = v;
                        if act::button_enabled(ui, "set_meta", ui.at(mrow, kw + vw + 16.0, qw, y, 30.0), &tr("Queue"), ButtonKind::Normal, !self.meta_key.trim().is_empty()) {
                            let (k, v) = (self.meta_key.trim().to_string(), self.meta_value.clone());
                            self.act(ctx, "set_meta", &obj! { "key" => k, "value" => v });
                        }
                        y += 40.0;
                        for (k, v) in self.edits.iter().take(5) {
                            let shown = if v.starts_with('\u{0}') { tr("remove") } else { v.clone() };
                            ui.label(Rect::new(a.x, y, aw, 20.0), &format!("{k} = {shown}"), 11.5, Font::Mono, accent);
                            y += 22.0;
                        }
                    }
                    let wl = format!("{} {arrow}", tr("Write edited copy"));
                    let ww = ui.button_width(&wl).clamp(150.0, 220.0);
                    if act::button_enabled(ui, "write_meta", ui.at(Rect::new(a.x, y, aw, 36.0), 0.0, ww, y, 36.0), &wl, ButtonKind::Primary, !self.running()) {
                        self.act(ctx, "write_meta", &Json::object());
                    }
                    y += 44.0;
                }
            }
            y - a.y
        });

        // Right column: Live Metadata Inspector (when metadata is loaded) OR Streaming File Pipeline Visual.
        if self.file_op >= 2 {
            if let Some(m) = self.meta.clone() {
                let keys = m.get("keys").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
                let inner = ui.panel(right, &trf("File Metadata ({} keys)", &[&keys.len()]));
                use crate::components::table::{Column, Value};
                let cols = [Column::new(mark("Key"), 0.4).mono(), Column::new(mark("Type"), 0.14), Column::new(mark("Value"), 0.46).mono()];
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
                return;
            }
        }
        let rp = ui.panel(right, &tr("Zero-RAM Streaming File Pipeline"));
        ui.scroll(id("convert-files-right"), rp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(180.0);
            let diag = Rect::new(a.x, y, aw, 122.0);
            draw_files_pipeline_diagram(ui, diag, &DTYPES[self.dtype].to_uppercase(), self.file_op, accent);
            y += diag.h + 14.0;
            let bullets = [
                (tr("Dequantise & Re-encode"), tr("Convert any quantised GGUF back to clean BF16 / F16 / F32 safetensors for fine-tuning or merging.")),
                (tr("Shard Merge & Split"), tr("Point Input at a multi-shard folder to combine shards, or enter a shard cap (e.g. 4G) in Advanced mode.")),
                (tr("Safe Metadata & Tensor Edits"), tr("Edit GGUF chat templates, model metadata keys, or strip/rename tensors without touching raw weight values.")),
            ];
            for (title, desc) in bullets {
                let dh = ui.paragraph_height(aw - 42.0, &desc, 11.0, Font::Regular).max(16.0);
                let ch = (34.0 + dh).max(56.0);
                let card = Rect::new(a.x, y, aw, ch);
                ui.card(card);
                let ic = ui.at(card, 12.0, 20.0, card.y + 12.0, 20.0);
                ui.canvas.fill_round_rect(ic, 5.5, accent.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                ui.canvas.polyline(&[(ic.x + 5.5, ic.y + 10.2), (ic.x + 8.5, ic.y + 13.4), (ic.x + 14.8, ic.y + 6.8)], 1.4, accent);
                ui.label(ui.at(card, 40.0, (aw - 50.0).max(40.0), card.y + 9.0, 16.0), &title, 12.0, Font::Bold, t.ink);
                ui.paragraph(ui.at(card, 40.0, (aw - 50.0).max(40.0), card.y + 27.0, dh + 4.0), &desc, 11.0, Font::Regular, t.muted);
                y += ch + 8.0;
            }
            y + 8.0 - a.y
        });
    }

    fn draw_merge(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = convert_tab_color(4, t.dark);
        let arrow = if ui.state.rtl { "←" } else { "→" };
        let lw = (r.w * 0.48).clamp(320.0, (r.w - 280.0).max(280.0)).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(240.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(220.0), r.y, r.h);

        let lp = ui.panel(left, &tr("Model Merge Recipe"));
        ui.scroll(id("convert-merge-left"), lp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(160.0);
            // Single-line scrollable method pills.
            ui.label(ui.at(Rect::new(a.x, y, aw, 18.0), 0.0, aw, y, 18.0), &tr("Merge algorithm"), 11.5, Font::Bold, t.muted);
            y += 22.0;
            let m_labels = ["Linear", "SLERP", "Task Arith", "TIES", "DARE-TIES", "DARE-Lin"];
            let m_ws: Vec<f32> = m_labels.iter().map(|l| ui.text_width(l, 11.5, Font::Bold) + 24.0).collect();
            let m_tot: f32 = m_ws.iter().sum::<f32>() + (m_labels.len() - 1) as f32 * 6.0;
            let mut pick_m = None;
            crate::components::hstrip(ui, id("conv-merge-methods"), Rect::new(a.x, y, aw, 30.0), m_tot, t.surface, |ui, sr, sx| {
                let mut mx = 0.0f32;
                for (i, (&lbl, &mw)) in m_labels.iter().zip(&m_ws).enumerate() {
                    let cr = ui.at(sr, mx - sx, mw, sr.y + 1.0, 28.0);
                    let on = self.method == i;
                    let hov = ui.hover(cr);
                    ui.canvas.fill_round_rect(cr, 7.5, if on { accent.with_alpha(if t.dark { 0.24 } else { 0.13 }) } else if hov { t.wash } else { t.wash.with_alpha(0.45) });
                    ui.canvas.stroke_round_rect(cr, 7.5, if on { 1.3 } else { 1.0 }, if on { accent.with_alpha(0.75) } else { t.border.with_alpha(0.65) });
                    ui.label_center(cr, lbl, 11.5, if on { Font::Bold } else { Font::Medium }, if on { accent } else { t.ink2 });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(cr) {
                        pick_m = Some(i);
                    }
                    mx += mw + 6.0;
                }
            });
            if let Some(k) = pick_m {
                self.method = k;
                self.reset_output();
            }
            y += 40.0;

            // Models (with + Add Browse picker), Base, Output.
            let mut models = self.models.clone();
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Models"), &tr("pathA:0.5, pathB:0.5"), 0xC4_01, &mut models, false, 6);
            self.models = models;
            let mut base = self.base.clone();
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Base"), &tr("Base model (for TIES / DARE / Task)"), 0xC4_02, &mut base, false, 7);
            self.base = base;
            let mut out = self.output.clone();
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Output"), &tr("Merged safetensors path…"), 0xC4_03, &mut out, true, 2);
            if out != self.output {
                self.choose_output(out);
            }
            let m = METHODS[self.method];
            if m == "slerp" {
                let srow = Rect::new(a.x, y, aw, 24.0);
                ui.label(ui.at(srow, 0.0, 104.0, y, 24.0), &trf("t = {}", &[&format!("{:.2}", self.t)]), 11.5, Font::Bold, accent);
                act::slider(ui, "merge", 0xC4_04, ui.at(srow, 106.0, (aw - 106.0).min(240.0), y, 24.0), &mut self.t, 0.0, 1.0);
                y += 34.0;
            }
            if m.contains("ties") || m.contains("dare") {
                let srow = Rect::new(a.x, y, aw, 24.0);
                ui.label(ui.at(srow, 0.0, 104.0, y, 24.0), &trf("density = {}", &[&format!("{:.2}", self.density)]), 11.5, Font::Bold, accent);
                act::slider(ui, "merge", 0xC4_05, ui.at(srow, 106.0, (aw - 106.0).min(240.0), y, 24.0), &mut self.density, 0.05, 1.0);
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
            let w_txt = tr(what);
            let wh = ui.paragraph_height(aw - 24.0, &w_txt, 11.0, Font::Regular).max(18.0) + 18.0;
            let wr = Rect::new(a.x, y, aw, wh);
            ui.canvas.fill_round_rect(wr, 8.0, accent.with_alpha(if t.dark { 0.12 } else { 0.06 }));
            ui.paragraph(wr.inset(10.0), &w_txt, 11.0, Font::Regular, t.ink2);
            y += wh + 14.0;

            let ml = format!("{} {arrow}", tr("Merge Models"));
            let mw = ui.button_width(&ml).clamp(146.0, 210.0);
            if act::button_enabled(ui, "merge", ui.at(Rect::new(a.x, y, aw, 36.0), 0.0, mw, y, 36.0), &ml, ButtonKind::Primary, !self.running() && !self.models.trim().is_empty()) {
                self.act(ctx, "merge", &Json::object());
            }
            y + 44.0 - a.y
        });

        let rp = ui.panel(right, &tr("Live Merge Topology"));
        ui.scroll(id("convert-merge-right"), rp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(180.0);
            let diag = Rect::new(a.x, y, aw, 154.0);
            draw_merge_diagram(ui, diag, METHODS[self.method], self.t, self.density, accent);
            y += diag.h + 14.0;
            if let Some((op, Ok(j))) = &self.last {
                if op == "merge" {
                    let srow = Rect::new(a.x, y, aw, 58.0);
                    let sw = (aw - 10.0) / 2.0;
                    stat(ui, ui.at(srow, 0.0, sw, y, 58.0), &tr("Tensors merged"), &format!("{}", f(j, "tensors") as i64));
                    stat(ui, ui.at(srow, sw + 10.0, sw, y, 58.0), &tr("Written"), &bytes(f(j, "bytes")));
                    y += 66.0;
                    ui.label(Rect::new(a.x, y, aw, 20.0), s(j, "file"), 11.5, Font::Mono, t.muted);
                    y += 28.0;
                }
            } else {
                let card = Rect::new(a.x, y, aw, 74.0);
                ui.card(card);
                ui.label(ui.at(card, 14.0, aw - 28.0, card.y + 10.0, 18.0), &tr("Requirement: matching architecture"), 12.0, Font::Bold, t.ink);
                ui.paragraph(ui.at(card, 14.0, aw - 28.0, card.y + 30.0, 36.0), &tr("All merged models must share the same layer count and hidden dimensions. Streams tensor-by-tensor so 70B merges fit on laptop RAM."), 11.0, Font::Regular, t.muted);
                y += 82.0;
            }
            y - a.y
        });
    }

    fn draw_lora(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = convert_tab_color(5, t.dark);
        let arrow = if ui.state.rtl { "←" } else { "→" };
        let lw = (r.w * 0.48).clamp(320.0, (r.w - 280.0).max(280.0)).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(240.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(220.0), r.y, r.h);

        let lp = ui.panel(left, &tr("LoRA Adapter Toolkit"));
        ui.scroll(id("convert-lora-left"), lp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(160.0);
            ui.label(ui.at(Rect::new(a.x, y, aw, 18.0), 0.0, aw, y, 18.0), &tr("Operation"), 11.5, Font::Bold, t.muted);
            y += 22.0;
            let mode_ws: Vec<f32> = LORA_NAMES.iter().map(|n| ui.text_width(&tr(n), 11.5, Font::Bold) + 26.0).collect();
            let mode_tot: f32 = mode_ws.iter().sum::<f32>() + (LORA_NAMES.len() - 1) as f32 * 6.0;
            let mut pick_l = None;
            crate::components::hstrip(ui, id("conv-lora-modes"), Rect::new(a.x, y, aw, 30.0), mode_tot, t.surface, |ui, sr, sx| {
                let mut lx = 0.0f32;
                for (i, (&name, &mw)) in LORA_NAMES.iter().zip(&mode_ws).enumerate() {
                    let cr = ui.at(sr, lx - sx, mw, sr.y + 1.0, 28.0);
                    let on = self.lora_mode == i;
                    let hov = ui.hover(cr);
                    let lbl = tr(name);
                    ui.canvas.fill_round_rect(cr, 7.5, if on { accent.with_alpha(if t.dark { 0.24 } else { 0.13 }) } else if hov { t.wash } else { t.wash.with_alpha(0.45) });
                    ui.canvas.stroke_round_rect(cr, 7.5, if on { 1.3 } else { 1.0 }, if on { accent.with_alpha(0.75) } else { t.border.with_alpha(0.65) });
                    ui.label_center(cr, &lbl, 11.5, if on { Font::Bold } else { Font::Medium }, if on { accent } else { t.ink2 });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(cr) {
                        pick_l = Some(i);
                    }
                    lx += mw + 6.0;
                }
            });
            if let Some(k) = pick_l {
                self.lora_mode = k;
                self.reset_output();
            }
            y += 40.0;

            let (la, lb) = match self.lora_mode {
                0 => (tr("Base model"), tr("Adapter")),
                1 => (tr("Base model"), tr("Fine-tuned")),
                _ => (tr("Adapter"), String::new()),
            };
            let mut va = self.lora_a.clone();
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &la, &tr("Select folder or safetensors…"), 0xC5_01, &mut va, false, 8);
            self.lora_a = va;
            if !lb.is_empty() {
                let mut vb = self.lora_b.clone();
                y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &lb, &tr("Select adapter or fine-tuned model…"), 0xC5_02, &mut vb, false, 9);
                self.lora_b = vb;
            }
            let mut out = self.output.clone();
            y = self.path_row_pick(ui, Rect::new(a.x, y, aw, 30.0), &tr("Output"), &tr("Output folder…"), 0xC5_03, &mut out, true, 2);
            if out != self.output {
                self.choose_output(out);
            }
            if self.lora_mode > 0 {
                let srow = Rect::new(a.x, y, aw, 24.0);
                ui.label(ui.at(srow, 0.0, 104.0, y, 24.0), &trf("rank = {}", &[&(self.rank as i64)]), 11.5, Font::Bold, accent);
                act::slider(ui, "lora", 0xC5_04, ui.at(srow, 106.0, (aw - 106.0).min(240.0), y, 24.0), &mut self.rank, 1.0, 256.0);
                self.rank = self.rank.round();
                y += 34.0;
            }
            y += 6.0;
            let mode = LORA_MODES[self.lora_mode];
            let rl = format!("{} {arrow}", tr("Run LoRA Job"));
            let rw = ui.button_width(&rl).clamp(146.0, 210.0);
            let lora_ready = !self.lora_a.trim().is_empty() && (self.lora_mode == 2 || !self.lora_b.trim().is_empty());
            if act::button_enabled(ui, "lora", ui.at(Rect::new(a.x, y, aw, 36.0), 0.0, rw, y, 36.0), &rl, ButtonKind::Primary, !self.running() && lora_ready) {
                self.act(ctx, "lora", &obj! { "mode" => mode });
            }
            y + 44.0 - a.y
        });

        let rp = ui.panel(right, &tr("Adapter Matrix Blueprint"));
        ui.scroll(id("convert-lora-right"), rp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(180.0);
            let diag = Rect::new(a.x, y, aw, 152.0);
            draw_lora_diagram(ui, diag, self.lora_mode, self.rank as i64, accent);
            y += diag.h + 14.0;
            if let Some((op, Ok(j))) = &self.last {
                if op.starts_with("lora") {
                    let err = j.get("mean_rel_error").or_else(|| j.get("max_rel_error")).and_then(Json::as_f64);
                    let srow = Rect::new(a.x, y, aw, 58.0);
                    let sw = (aw - 10.0) / 2.0;
                    stat(ui, ui.at(srow, 0.0, sw, y, 58.0), &tr("Matrices"), &format!("{}", j.get("matrices").or_else(|| j.get("merged_matrices")).and_then(Json::as_i64).unwrap_or(0)));
                    if let Some(e) = err {
                        stat(ui, ui.at(srow, sw + 10.0, sw, y, 58.0), &tr("Relative error"), &format!("{:.4}", e));
                    }
                    y += 68.0;
                }
            } else {
                let info_txt = match self.lora_mode {
                    0 => tr("Folds low-rank PEFT adapters (B × A) directly into base weights W so the merged model runs anywhere with zero inference overhead."),
                    1 => tr("Computes truncated SVD of (Fine-tuned − Base) to produce a compact PEFT LoRA adapter you can share or swap at runtime."),
                    _ => tr("Compresses or expands an existing PEFT adapter to a new target rank via exact SVD re-factorisation."),
                };
                let ih = ui.paragraph_height(aw - 28.0, &info_txt, 11.5, Font::Regular).max(20.0) + 28.0;
                let card = Rect::new(a.x, y, aw, ih);
                ui.card(card);
                ui.paragraph(card.inset(14.0), &info_txt, 11.5, Font::Regular, t.ink2);
                y += ih + 8.0;
            }
            y - a.y
        });
    }
}

/// Distinct semantic accent color for each Convert workspace tab.
fn convert_tab_color(idx: usize, dark: bool) -> Color {
    match idx {
        0 => if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }, // Quantise (Blue)
        1 => if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }, // Fidelity (Emerald)
        2 => if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) }, // Mixed precision (Violet)
        3 => if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) }, // Files (Teal)
        4 => if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }, // Merge (Amber)
        _ => if dark { Color::hex(0xfb7185) } else { Color::hex(0xe11d48) }, // LoRA (Rose)
    }
}

/// Bespoke pure-vector icon per Convert workspace tab.
fn draw_convert_tab_icon(c: &mut Canvas, r: Rect, idx: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.75);
    let sw = 1.35;
    match idx {
        0 => {
            // Quantise: opposing compression arrows pressing inward on a weight bar.
            c.line(cx - 5.6 * k, cy, cx - 1.8 * k, cy, sw, col);
            c.polyline(&[(cx - 3.6 * k, cy - 2.2 * k), (cx - 1.6 * k, cy), (cx - 3.6 * k, cy + 2.2 * k)], sw, col);
            c.line(cx + 5.6 * k, cy, cx + 1.8 * k, cy, sw, col);
            c.polyline(&[(cx + 3.6 * k, cy - 2.2 * k), (cx + 1.6 * k, cy), (cx + 3.6 * k, cy + 2.2 * k)], sw, col);
            c.line(cx, cy - 4.6 * k, cx, cy + 4.6 * k, 1.4, col.with_alpha(0.75));
        }
        1 => {
            // Fidelity: twin overlapping distribution bell waves.
            c.polyline(&[(cx - 5.4 * k, cy + 3.4 * k), (cx - 2.4 * k, cy + 1.8 * k), (cx - 0.6 * k, cy - 3.8 * k), (cx + 1.8 * k, cy + 1.8 * k), (cx + 5.2 * k, cy + 3.4 * k)], sw, col);
            c.polyline(&[(cx - 4.4 * k, cy + 3.4 * k), (cx + 0.8 * k, cy - 2.2 * k), (cx + 5.4 * k, cy + 3.4 * k)], 1.15, col.with_alpha(0.55));
        }
        2 => {
            // Mixed precision: stepped vertical precision bars.
            let bw = 2.4 * k;
            let g = 1.6 * k;
            let x0 = cx - (bw * 3.0 + g * 2.0) * 0.5;
            let base = cy + 4.8 * k;
            for (i, &bh) in [4.2f32, 9.6, 6.8].iter().enumerate() {
                c.fill_round_rect(Rect::new(x0 + i as f32 * (bw + g), base - bh * k, bw, bh * k), 0.9, col.with_alpha(0.55 + (i % 2) as f32 * 0.45));
            }
        }
        3 => {
            // Files: stacked cast/split sheets.
            c.stroke_round_rect(Rect::new(cx - 4.8 * k, cy - 5.0 * k, 7.6 * k, 8.2 * k), 1.4, 1.2, col);
            c.polyline(&[(cx + 3.0 * k, cy - 2.6 * k), (cx + 4.8 * k, cy - 2.6 * k), (cx + 4.8 * k, cy + 5.2 * k), (cx - 2.2 * k, cy + 5.2 * k), (cx - 2.2 * k, cy + 3.4 * k)], 1.2, col.with_alpha(0.72));
        }
        4 => {
            // Merge: two branches converging into one output node.
            c.fill_circle(cx - 4.4 * k, cy - 3.6 * k, 1.6 * k, col);
            c.fill_circle(cx - 4.4 * k, cy + 3.6 * k, 1.6 * k, col.with_alpha(0.70));
            c.polyline(&[(cx - 3.0 * k, cy - 3.6 * k), (cx + 0.2 * k, cy), (cx + 4.6 * k, cy)], 1.3, col);
            c.polyline(&[(cx - 3.0 * k, cy + 3.6 * k), (cx + 0.2 * k, cy)], 1.3, col.with_alpha(0.70));
            c.fill_circle(cx + 4.6 * k, cy, 1.8 * k, col);
        }
        _ => {
            // LoRA: adapter bolt / low-rank matrix pair A×B.
            c.fill_round_rect(Rect::new(cx - 5.2 * k, cy - 4.4 * k, 3.2 * k, 8.8 * k), 1.0, col);
            c.fill_round_rect(Rect::new(cx - 0.6 * k, cy - 1.8 * k, 5.8 * k, 3.6 * k), 1.0, col.with_alpha(0.72));
        }
    }
}

/// Icon-equipped horizontal mode switcher bar for Convert (single-line, RTL-safe, capability-bound).
fn draw_convert_mode_bar(ui: &mut Ui, r: Rect, active: usize) -> Option<usize> {
    let t = ui.theme.clone();
    let subs = [
        tr("Compress models to GGUF, MLX, or Hugging Face quantised formats"),
        tr("Compare quantised vs original token distributions (KL, top-1, PPL)"),
        tr("Upgrade sensitive tensors individually for hybrid precision"),
        tr("Cast dtypes (BF16/F16/F32), split shards & edit metadata"),
        tr("Blend two or more models with Linear, SLERP, TIES or DARE"),
        tr("Merge, extract, or resize PEFT LoRA adapters"),
    ];
    let items: Vec<(String, String, Color, f32)> = TABS
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let lbl = tr(name);
            let col = convert_tab_color(i, t.dark);
            let w = (ui.text_width(&lbl, 12.0, Font::Bold) + 42.0).max(98.0);
            (lbl, subs[i].clone(), col, w)
        })
        .collect();
    let total_w: f32 = items.iter().map(|it| it.3).sum::<f32>() + (items.len().saturating_sub(1)) as f32 * 8.0;
    let mut picked = None;
    modeldive_ui::audit::bind("tab");
    crate::components::hstrip(ui, id("convert-mode-tabs"), r, total_w, t.page, |ui, sr, sx| {
        let mut ox = 0.0f32;
        for (i, (lbl, sub, col, w)) in items.iter().enumerate() {
            let cr = ui.at(sr, ox - sx, *w, sr.y + 1.0, 34.0);
            let on = i == active;
            let hov = ui.hover(cr);
            ui.canvas.fill_round_rect(
                cr,
                9.0,
                if on { col.with_alpha(if t.dark { 0.22 } else { 0.12 }) } else if hov { t.surface.mix(*col, if t.dark { 0.10 } else { 0.05 }) } else { t.surface },
            );
            ui.canvas.stroke_round_rect(
                cr,
                9.0,
                if on { 1.35 } else { 1.0 },
                if on { col.with_alpha(0.78) } else if hov { col.with_alpha(0.42) } else { t.border.with_alpha(0.70) },
            );
            let ic = ui.at(cr, 10.0, 16.0, cr.y + 9.0, 16.0);
            draw_convert_tab_icon(ui.canvas, ic, i, if on || hov { *col } else { t.muted });
            ui.label(
                ui.at(cr, 31.0, (cr.w - 38.0).max(24.0), cr.y + 8.0, 18.0),
                lbl,
                12.0,
                if on { Font::Bold } else { Font::Medium },
                if on { *col } else if hov { t.ink } else { t.ink2 },
            );
            if hov {
                ui.set_cursor(Cursor::Hand);
                ui.tooltip(cr, sub.clone());
            }
            if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, cr, lbl, on) {
                picked = Some(i);
            }
            ox += *w + 8.0;
        }
    });
    picked
}

fn draw_quick_recipe_icon(c: &mut Canvas, r: Rect, kind: u8, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 14.0).max(0.75);
    match kind {
        0 => {
            // 4-bit compression bar.
            c.fill_round_rect(Rect::new(cx - 4.6 * k, cy - 3.6 * k, 9.2 * k, 2.4 * k), 0.9, col.with_alpha(0.45));
            c.fill_round_rect(Rect::new(cx - 4.6 * k, cy + 1.0 * k, 5.4 * k, 2.6 * k), 0.9, col);
        }
        1 => {
            // 8-bit shield diamond.
            c.polyline(&[(cx, cy - 4.8 * k), (cx + 4.4 * k, cy - 1.6 * k), (cx + 3.2 * k, cy + 3.6 * k), (cx, cy + 5.0 * k), (cx - 3.2 * k, cy + 3.6 * k), (cx - 4.4 * k, cy - 1.6 * k), (cx, cy - 4.8 * k)], 1.25, col);
        }
        2 => {
            // Apple Silicon MLX diamond.
            c.polyline(&[(cx, cy - 4.8 * k), (cx + 4.8 * k, cy), (cx, cy + 4.8 * k), (cx - 4.8 * k, cy), (cx, cy - 4.8 * k)], 1.25, col);
            c.fill_circle(cx, cy, 1.6 * k, col);
        }
        _ => {
            // GPU FP8 bolt.
            c.polyline(&[(cx + 0.8 * k, cy - 4.8 * k), (cx - 2.8 * k, cy + 0.4 * k), (cx + 0.6 * k, cy + 0.4 * k), (cx - 1.0 * k, cy + 4.8 * k)], 1.4, col);
        }
    }
}

fn draw_format_icon(c: &mut Canvas, r: Rect, fmt: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.75);
    match fmt {
        0 => {
            // GGUF universal cube.
            c.polyline(&[(cx, cy - 5.4 * k), (cx + 5.0 * k, cy - 2.4 * k), (cx + 5.0 * k, cy + 2.8 * k), (cx, cy + 5.6 * k), (cx - 5.0 * k, cy + 2.8 * k), (cx - 5.0 * k, cy - 2.4 * k), (cx, cy - 5.4 * k)], 1.25, col);
            c.line(cx, cy - 0.2 * k, cx, cy + 5.4 * k, 1.15, col.with_alpha(0.70));
        }
        1 => {
            // MLX Apple Silicon unified diamond.
            c.polyline(&[(cx, cy - 5.4 * k), (cx + 5.4 * k, cy), (cx, cy + 5.4 * k), (cx - 5.4 * k, cy), (cx, cy - 5.4 * k)], 1.3, col);
            c.fill_circle(cx, cy, 2.0 * k, col);
        }
        _ => {
            // Hugging Face folder / checkpoint.
            c.stroke_round_rect(Rect::new(cx - 5.4 * k, cy - 3.6 * k, 10.8 * k, 8.0 * k), 1.6, 1.25, col);
            c.fill_round_rect(Rect::new(cx - 5.4 * k, cy - 5.4 * k, 4.8 * k, 2.2 * k), 0.9, col);
        }
    }
}

fn draw_convert_kpi_icon(c: &mut Canvas, r: Rect, kind: u8, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 14.0).max(0.7);
    match kind {
        0 => {
            // Bits grid.
            for dx in [-2.8f32, 2.8] {
                for dy in [-2.8f32, 2.8] {
                    c.fill_round_rect(Rect::new(cx + dx * k - 1.5 * k, cy + dy * k - 1.5 * k, 3.0 * k, 3.0 * k), 0.7, col);
                }
            }
        }
        1 => {
            // Downward shrink arrow.
            c.line(cx, cy - 4.8 * k, cx, cy + 4.2 * k, 1.5, col);
            c.polyline(&[(cx - 3.2 * k, cy + 1.2 * k), (cx, cy + 4.6 * k), (cx + 3.2 * k, cy + 1.2 * k)], 1.5, col);
        }
        _ => {
            // Quality star / spark.
            c.line(cx, cy - 4.8 * k, cx, cy + 4.8 * k, 1.35, col);
            c.line(cx - 4.8 * k, cy, cx + 4.8 * k, cy, 1.35, col);
            c.fill_circle(cx, cy, 1.8 * k, col);
        }
    }
}

/// Live visual compression blueprint diagram (FP16 Source → Selected Format/Preset + proportional size bars).
#[allow(clippy::too_many_arguments)]
fn draw_compression_diagram(ui: &mut Ui, r: Rect, fmt: &str, target: &str, bpw: f32, save_pct: i32, accent: Color, ok_col: Color) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.wash.with_alpha(if t.dark { 0.50 } else { 0.65 }));
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));

    let pad = 14.0;
    let box_w = ((r.w - 2.0 * pad - 44.0) * 0.46).max(100.0);
    let src_r = ui.at(r, pad, box_w, r.y + 12.0, 44.0);
    let dst_r = ui.at(r, r.w - pad - box_w, box_w, r.y + 12.0, 44.0);

    // Source box (FP16).
    ui.canvas.fill_round_rect(src_r, 8.0, t.surface);
    ui.canvas.stroke_round_rect(src_r, 8.0, 1.0, t.border);
    ui.label(ui.at(src_r, 10.0, src_r.w - 20.0, src_r.y + 6.0, 15.0), &tr("Source Weights"), 10.5, Font::Bold, t.muted);
    ui.label(ui.at(src_r, 10.0, src_r.w - 20.0, src_r.y + 22.0, 16.0), "FP16 / BF16 · 16 bpw", 11.5, Font::Mono, t.ink);

    // Connecting arrow in middle.
    let mid_x = r.x + r.w * 0.5;
    let mid_y = r.y + 34.0;
    let dir = if ui.state.rtl { -1.0 } else { 1.0 };
    ui.canvas.line(mid_x - 14.0 * dir, mid_y, mid_x + 14.0 * dir, mid_y, 1.6, accent);
    ui.canvas.polyline(&[(mid_x + 8.0 * dir, mid_y - 4.5), (mid_x + 14.5 * dir, mid_y), (mid_x + 8.0 * dir, mid_y + 4.5)], 1.6, accent);

    // Target box (Active Format + Preset).
    ui.canvas.fill_round_rect(dst_r, 8.0, accent.with_alpha(if t.dark { 0.22 } else { 0.11 }));
    ui.canvas.stroke_round_rect(dst_r, 8.0, 1.25, accent.with_alpha(0.75));
    ui.label(ui.at(dst_r, 10.0, dst_r.w - 20.0, dst_r.y + 6.0, 15.0), &format!("{fmt} · {target}"), 10.5, Font::Bold, accent);
    ui.label(ui.at(dst_r, 10.0, dst_r.w - 20.0, dst_r.y + 22.0, 16.0), &format!("~{bpw:.1} bits / weight"), 11.5, Font::Mono, t.ink);

    // Bottom proportional memory-footprint shrink comparison bar.
    let bar_y = r.y + 72.0;
    let badge_w = 112.0;
    let bar_w = (r.w - 2.0 * pad - badge_w - 12.0).max(80.0);
    let track = ui.at(r, pad, bar_w, bar_y, 10.0);
    ui.canvas.fill_round_rect(track, 5.0, t.border.with_alpha(if t.dark { 0.55 } else { 0.45 }));
    let fill_frac = (bpw / 16.0).clamp(0.08, 1.0);
    ui.canvas.fill_round_rect(ui.at(track, 0.0, (track.w * fill_frac).max(10.0), track.y, track.h), 5.0, accent);

    let save_txt = if save_pct > 0 { trf("Saves ~{}% RAM", &[&save_pct]) } else { tr("Full precision") };
    let bdg = ui.at(r, r.w - pad - badge_w, badge_w, bar_y - 5.0, 20.0);
    ui.canvas.fill_round_rect(bdg, 6.0, ok_col.with_alpha(if t.dark { 0.24 } else { 0.13 }));
    ui.label_center(bdg, &save_txt, 10.0, Font::Bold, ok_col);

    ui.label(ui.at(r, pad, r.w - 2.0 * pad, r.y + 92.0, 16.0), &tr("Streams tensor-by-tensor directly to disk — never loads full model weights into RAM."), 10.5, Font::Regular, t.muted);
}

/// Twin probability distribution diagram for the Fidelity tab.
fn draw_fidelity_diagram(ui: &mut Ui, r: Rect, accent: Color, base_col: Color) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.wash.with_alpha(if t.dark { 0.48 } else { 0.62 }));
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, accent.with_alpha(0.28));

    let pad = 16.0;
    let w = (r.w - 2.0 * pad).max(80.0);
    let base_y = r.y + 90.0;
    ui.canvas.line(r.x + pad, base_y, r.x + pad + w, base_y, 1.0, t.border);

    let mut p_pts = Vec::with_capacity(25);
    let mut q_pts = Vec::with_capacity(25);
    for i in 0..=24 {
        let u = i as f32 / 24.0;
        let x = r.x + pad + u * w;
        let g1 = (-(u - 0.46).powi(2) / 0.028).exp() * 58.0;
        let g2 = (-(u - 0.51).powi(2) / 0.036).exp() * 51.0;
        p_pts.push((x, base_y - g1));
        q_pts.push((x, base_y - g2));
    }
    ui.canvas.polyline(&p_pts, 2.0, base_col);
    ui.canvas.polyline(&q_pts, 2.0, accent);

    // Legend pills at top.
    let l1 = ui.at(r, pad, 124.0, r.y + 10.0, 20.0);
    ui.canvas.fill_circle(l1.x + 6.0, l1.y + 10.0, 4.0, base_col);
    ui.label(Rect::new(l1.x + 15.0, l1.y + 2.0, 108.0, 16.0), &tr("Original p(token)"), 10.5, Font::Bold, base_col);
    let l2 = ui.at(r, pad + 132.0, 136.0, r.y + 10.0, 20.0);
    ui.canvas.fill_circle(l2.x + 6.0, l2.y + 10.0, 4.0, accent);
    ui.label(Rect::new(l2.x + 15.0, l2.y + 2.0, 120.0, 16.0), &tr("Quantised q(token)"), 10.5, Font::Bold, accent);

    ui.label(ui.at(r, pad, w, r.y + 102.0, 18.0), &tr("Smaller gap between p and q = higher fidelity & lower KL divergence."), 10.5, Font::Regular, t.muted);
}

/// Streaming pipeline diagram for the Files tab.
fn draw_files_pipeline_diagram(ui: &mut Ui, r: Rect, dtype_lbl: &str, op: usize, accent: Color) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.wash.with_alpha(if t.dark { 0.48 } else { 0.62 }));
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, accent.with_alpha(0.28));

    let pad = 14.0;
    let bw = ((r.w - 2.0 * pad - 60.0) / 3.0).max(70.0);
    let b1 = ui.at(r, pad, bw, r.y + 22.0, 56.0);
    let b2 = ui.at(r, pad + bw + 30.0, bw, r.y + 22.0, 56.0);
    let b3 = ui.at(r, pad + 2.0 * (bw + 30.0), bw, r.y + 22.0, 56.0);
    let mid_lbl = match op {
        1 => tr("Split Shards"),
        2 => tr("Patch Header"),
        3 => tr("Rename / Strip"),
        _ => trf("Cast → {}", &[&dtype_lbl]),
    };
    let nodes = [
        (b1, tr("Input File"), tr("GGUF / Safetensors"), false),
        (b2, mid_lbl, tr("1 tensor at a time"), true),
        (b3, tr("Output File"), tr("Verified copy"), false),
    ];
    for (box_r, title, sub, hi) in nodes {
        ui.canvas.fill_round_rect(box_r, 8.0, if hi { accent.with_alpha(if t.dark { 0.22 } else { 0.12 }) } else { t.surface });
        ui.canvas.stroke_round_rect(box_r, 8.0, if hi { 1.3 } else { 1.0 }, if hi { accent } else { t.border });
        ui.label_center(Rect::new(box_r.x + 4.0, box_r.y + 11.0, box_r.w - 8.0, 16.0), &title, 11.0, Font::Bold, if hi { accent } else { t.ink });
        ui.label_center(Rect::new(box_r.x + 4.0, box_r.y + 30.0, box_r.w - 8.0, 15.0), &sub, 9.5, Font::Regular, t.muted);
    }
    let my = r.y + 50.0;
    for pair in [(b1, b2), (b2, b3)] {
        let (x0, x1) = if pair.0.x < pair.1.x { (pair.0.right() + 4.0, pair.1.x - 4.0) } else { (pair.0.x - 4.0, pair.1.right() + 4.0) };
        let dir = if x1 > x0 { 1.0 } else { -1.0 };
        ui.canvas.line(x0, my, x1, my, 1.5, accent);
        ui.canvas.polyline(&[(x1 - 5.0 * dir, my - 3.5), (x1, my), (x1 - 5.0 * dir, my + 3.5)], 1.5, accent);
    }
    ui.label(ui.at(r, pad, r.w - 2.0 * pad, r.y + 92.0, 18.0), &tr("Original model files are never modified in place — ModelDive always writes a clean copy."), 10.5, Font::Regular, t.muted);
}

/// Live merge topology diagram for Linear / SLERP / Task Arithmetic / TIES / DARE.
fn draw_merge_diagram(ui: &mut Ui, r: Rect, method: &str, slerp_t: f32, density: f32, accent: Color) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.wash.with_alpha(if t.dark { 0.48 } else { 0.62 }));
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, accent.with_alpha(0.30));

    let pad = 16.0;
    let nw = ((r.w - 2.0 * pad) * 0.28).clamp(84.0, 130.0);
    let ma = ui.at(r, pad, nw, r.y + 16.0, 38.0);
    let mb = ui.at(r, pad, nw, r.y + 72.0, 38.0);
    let out = ui.at(r, r.w - pad - nw, nw, r.y + 44.0, 42.0);
    let mid_r = ui.at(r, (r.w - nw * 1.08) * 0.5, nw * 1.08, r.y + 42.0, 46.0);

    for (box_r, lbl, sub) in [(ma, tr("Model A"), "w₁"), (mb, tr("Model B"), "w₂")] {
        ui.canvas.fill_round_rect(box_r, 8.0, t.surface);
        ui.canvas.stroke_round_rect(box_r, 8.0, 1.0, t.border);
        ui.label_center(Rect::new(box_r.x, box_r.y + 5.0, box_r.w, 15.0), &lbl, 11.0, Font::Bold, t.ink);
        ui.label_center(Rect::new(box_r.x, box_r.y + 21.0, box_r.w, 13.0), sub, 9.5, Font::Mono, t.muted);
    }

    // Center operator card.
    ui.canvas.fill_round_rect(mid_r, 9.0, accent.with_alpha(if t.dark { 0.22 } else { 0.12 }));
    ui.canvas.stroke_round_rect(mid_r, 9.0, 1.3, accent);
    let op_sub = match method {
        "slerp" => format!("arc t = {:.2}", slerp_t),
        "ties" | "dare_ties" | "dare_linear" => format!("keep {:.0}%", density * 100.0),
        "task_arithmetic" => "base + Σ w·Δ".into(),
        _ => "Σ wᵢ · θᵢ".into(),
    };
    ui.label_center(Rect::new(mid_r.x + 4.0, mid_r.y + 7.0, mid_r.w - 8.0, 16.0), &method.to_uppercase(), 10.5, Font::Bold, accent);
    ui.label_center(Rect::new(mid_r.x + 4.0, mid_r.y + 25.0, mid_r.w - 8.0, 15.0), &op_sub, 10.0, Font::Mono, t.ink);

    // Output card.
    ui.canvas.fill_round_rect(out, 8.0, t.surface);
    ui.canvas.stroke_round_rect(out, 8.0, 1.2, accent.with_alpha(0.65));
    ui.label_center(Rect::new(out.x, out.y + 6.0, out.w, 16.0), &tr("Merged"), 11.0, Font::Bold, accent);
    ui.label_center(Rect::new(out.x, out.y + 23.0, out.w, 14.0), "safetensors", 9.5, Font::Mono, t.muted);

    // Lines connecting A & B -> op -> Merged.
    let (ax, mx0, mx1, ox) = if ma.x < mid_r.x {
        (ma.right() + 2.0, mid_r.x - 2.0, mid_r.right() + 2.0, out.x - 2.0)
    } else {
        (ma.x - 2.0, mid_r.right() + 2.0, mid_r.x - 2.0, out.right() + 2.0)
    };
    ui.canvas.line(ax, ma.y + ma.h * 0.5, mx0, mid_r.y + mid_r.h * 0.42, 1.4, accent.with_alpha(0.8));
    ui.canvas.line(ax, mb.y + mb.h * 0.5, mx0, mid_r.y + mid_r.h * 0.58, 1.4, accent.with_alpha(0.8));
    ui.canvas.line(mx1, mid_r.y + mid_r.h * 0.5, ox, out.y + out.h * 0.5, 1.6, accent);

    ui.label(ui.at(r, pad, r.w - 2.0 * pad, r.y + 124.0, 18.0), &tr("Tip: SLERP preserves weight norms well for 2-model blends; TIES/DARE excel for 3+ task models."), 10.5, Font::Regular, t.muted);
}

/// Live LoRA matrix equation diagram (Merge / Extract / Resize).
fn draw_lora_diagram(ui: &mut Ui, r: Rect, mode: usize, rank: i64, accent: Color) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.wash.with_alpha(if t.dark { 0.48 } else { 0.62 }));
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, accent.with_alpha(0.30));

    let pad = 14.0;
    let bw = ((r.w - 2.0 * pad - 56.0) / 3.0).max(74.0);
    let b1 = ui.at(r, pad, bw, r.y + 24.0, 62.0);
    let b2 = ui.at(r, pad + bw + 28.0, bw, r.y + 24.0, 62.0);
    let b3 = ui.at(r, pad + 2.0 * (bw + 28.0), bw, r.y + 24.0, 62.0);
    let (t1, s1, op_sym, t2, s2, t3, s3) = match mode {
        0 => (tr("Base W"), "d × d", "+", tr("LoRA B·A"), "low-rank", tr("Merged W'"), "zero overhead"),
        1 => (tr("Fine-tuned"), "W_ft", "−", tr("Base W"), "SVD rank", tr("LoRA A, B"), "PEFT adapter"),
        _ => (tr("Adapter"), "rank r₁", "→", tr("SVD Trim"), "exact top-k", tr("Resized"), "new rank"),
    };
    let s3_dyn = if mode > 0 { format!("r = {rank}") } else { s3.to_string() };
    for (box_r, title, sub, hi) in [(b1, t1, s1.to_string(), false), (b2, t2, s2.to_string(), true), (b3, t3, s3_dyn, true)] {
        ui.canvas.fill_round_rect(box_r, 8.5, if hi { accent.with_alpha(if t.dark { 0.20 } else { 0.10 }) } else { t.surface });
        ui.canvas.stroke_round_rect(box_r, 8.5, if hi { 1.25 } else { 1.0 }, if hi { accent.with_alpha(0.75) } else { t.border });
        ui.label_center(Rect::new(box_r.x + 4.0, box_r.y + 13.0, box_r.w - 8.0, 16.0), &title, 11.5, Font::Bold, if hi { accent } else { t.ink });
        ui.label_center(Rect::new(box_r.x + 4.0, box_r.y + 34.0, box_r.w - 8.0, 15.0), &sub, 10.0, Font::Mono, t.muted);
    }
    let eq_sym = if mode == 2 { if ui.state.rtl { "←" } else { "→" } } else { "=" };
    let mid1 = ui.at(r, pad + bw, 28.0, r.y + 42.0, 24.0);
    let mid2 = ui.at(r, pad + 2.0 * bw + 28.0, 28.0, r.y + 42.0, 24.0);
    ui.label_center(mid1, op_sym, 15.0, Font::Bold, accent);
    ui.label_center(mid2, eq_sym, 15.0, Font::Bold, accent);

    let footer_note = if mode == 0 {
        tr("Writes a standalone merged safetensors model with the LoRA adapter baked in.")
    } else {
        tr("Writes standard Hugging Face PEFT adapter_model.safetensors + adapter_config.json.")
    };
    ui.label(ui.at(r, pad, r.w - 2.0 * pad, r.y + 110.0, 18.0), &footer_note, 10.5, Font::Regular, t.muted);
}
