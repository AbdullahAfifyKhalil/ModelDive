//! Deployment advisor (ROADMAP E17): for a model, which precision fits which kind of machine,
//! how fast it would roughly answer there, and what to run it with.
//!
//! Sizes: parameters × bits per weight of each precision (llama.cpp's averages for the K-quants:
//! Q8_0 8.5, Q6_K 6.56, Q5_K_M 5.69, Q4_K_M 4.89, Q3_K_M 3.91, Q2_K 3.35), plus the KV cache for
//! the chosen context at 16 bits and 10 % for the runtime. Speed: a decoder reads every active
//! weight once per token, so tokens/s ≲ memory bandwidth / bytes per token (the same limit the
//! Hardware view uses); real numbers land at 50–80 % of it. Targets carry typical memory and
//! bandwidth from vendor sheets; they are classes, not benchmarks of a particular machine.

use modeldive_core::{obj, Json};
use crate::ModelKind;

pub struct Target {
    pub id: &'static str,
    pub name: &'static str,
    /// Memory a model may use (GB): VRAM, or the share of unified / system memory left after the OS.
    pub memory_gb: f64,
    pub bandwidth_gb_s: f64,
    pub gpu: bool,
}

pub const TARGETS: [Target; 10] = [
    Target { id: "phone", name: "Phone (8 GB)", memory_gb: 3.5, bandwidth_gb_s: 60.0, gpu: false },
    Target { id: "laptop16", name: "Laptop, 16 GB, CPU only", memory_gb: 10.0, bandwidth_gb_s: 80.0, gpu: false },
    Target { id: "mac16", name: "Mac, 16 GB unified", memory_gb: 11.0, bandwidth_gb_s: 120.0, gpu: true },
    Target { id: "mac64", name: "Mac, 64 GB unified (Max)", memory_gb: 48.0, bandwidth_gb_s: 400.0, gpu: true },
    Target { id: "mac192", name: "Mac, 192 GB unified (Ultra)", memory_gb: 150.0, bandwidth_gb_s: 800.0, gpu: true },
    Target { id: "gpu8", name: "GPU, 8 GB", memory_gb: 7.2, bandwidth_gb_s: 300.0, gpu: true },
    Target { id: "gpu24", name: "GPU, 24 GB", memory_gb: 22.5, bandwidth_gb_s: 1000.0, gpu: true },
    Target { id: "gpu48", name: "GPU, 48 GB", memory_gb: 46.0, bandwidth_gb_s: 860.0, gpu: true },
    Target { id: "gpu80", name: "GPU, 80 GB (data centre)", memory_gb: 78.0, bandwidth_gb_s: 3350.0, gpu: true },
    Target { id: "server", name: "CPU server, 512 GB", memory_gb: 480.0, bandwidth_gb_s: 300.0, gpu: false },
];

/// (name, bits per weight), best first.
pub const PRECISIONS: [(&str, f64); 8] = [("F16", 16.0), ("Q8_0", 8.5), ("Q6_K", 6.5625), ("Q5_K_M", 5.69), ("Q4_K_M", 4.89), ("Q3_K_M", 3.91), ("Q2_K", 3.35), ("F32", 32.0)];

fn num(c: &Json, keys: &[&str]) -> f64 {
    keys.iter().find_map(|k| c.get(k).and_then(Json::as_f64)).unwrap_or(0.0)
}

/// KV-cache bytes per token at 16 bits, from config.json (0 when it has no attention layers).
pub fn kv_per_token(config: &Json) -> f64 {
    let c = config.get("text_config").cloned().unwrap_or_else(|| config.clone());
    let layers = num(&c, &["num_hidden_layers", "n_layer", "num_layers"]);
    let heads = num(&c, &["num_attention_heads", "n_head"]).max(1.0);
    let kv = c.get("num_key_value_heads").and_then(Json::as_f64).unwrap_or(heads);
    let hd = c.get("head_dim").and_then(Json::as_f64).unwrap_or(num(&c, &["hidden_size", "n_embd", "d_model"]) / heads);
    2.0 * layers * kv * hd * 2.0
}

/// The share of weights read per token: all for dense models, the active experts for MoE.
fn active_share(config: &Json) -> f64 {
    let c = config.get("text_config").cloned().unwrap_or_else(|| config.clone());
    let e = num(&c, &["num_local_experts", "num_experts", "n_routed_experts"]);
    let k = num(&c, &["num_experts_per_tok", "num_experts_per_token", "moe_top_k"]);
    if e > 0.0 && k > 0.0 {
        0.25 + 0.75 * k / e
    } else {
        1.0
    }
}

fn runtimes(kind: ModelKind, format: &str, t: &Target) -> &'static str {
    let gguf = format.eq_ignore_ascii_case("gguf");
    match kind {
        ModelKind::TextGeneration => match (t.id, gguf) {
            ("phone", _) => "llama.cpp (Android / iOS), MLC LLM",
            (id, _) if id.starts_with("mac") => "llama.cpp / Ollama / LM Studio (GGUF) or MLX",
            ("gpu24" | "gpu48" | "gpu80", false) => "vLLM, SGLang or TGI (safetensors, AWQ / GPTQ / FP8)",
            (_, _) if t.gpu => "llama.cpp with GPU offload, Ollama, ExLlamaV2",
            _ => "llama.cpp / Ollama (GGUF, CPU)",
        },
        ModelKind::ImageGeneration => if t.id.starts_with("mac") { "Core ML (ml-stable-diffusion), MLX, diffusers (MPS)" } else if t.gpu { "diffusers, ComfyUI" } else { "stable-diffusion.cpp, OpenVINO" },
        ModelKind::SpeechToText => if t.id == "phone" { "whisper.cpp, WhisperKit" } else { "whisper.cpp, faster-whisper (CTranslate2)" },
        _ => if t.id == "phone" { "ONNX Runtime Mobile, Core ML, TensorFlow Lite" } else if t.gpu { "ONNX Runtime (CUDA / CoreML), TensorRT" } else { "ONNX Runtime, OpenVINO" },
    }
}

/// The advice for a model with `params` parameters and `bytes` on disk.
pub fn advise(params: f64, bytes: f64, kind: ModelKind, format: &str, config: &Json, context: f64) -> Json {
    let params = if params > 0.0 { params } else { bytes / 2.0 };
    let kv = kv_per_token(config) * context;
    let share = active_share(config);
    let decoder = matches!(kind, ModelKind::TextGeneration) || kv > 0.0;
    let sizes: Vec<Json> = PRECISIONS.iter().map(|(n, b)| obj! { "precision" => *n, "bits" => *b, "weights" => params * b / 8.0, "total" => (params * b / 8.0 + kv) * 1.1 }).collect();
    let mut rows = vec![];
    for t in &TARGETS {
        let budget = t.memory_gb * 1e9;
        // The best precision that fits, F32 only for small non-decoders.
        let pick = PRECISIONS.iter().take(7).find(|(_, b)| (params * b / 8.0 + kv) * 1.1 <= budget);
        let row = match pick {
            Some((name, b)) => {
                let w = params * b / 8.0;
                let total = (w + kv) * 1.1;
                let tps = t.bandwidth_gb_s * 1e9 / (w * share).max(1.0);
                let quality = match *name {
                    "F16" | "Q8_0" => "lossless",
                    "Q6_K" | "Q5_K_M" => "near",
                    "Q4_K_M" => "small",
                    _ => "noticeable",
                };
                obj! { "target" => t.id, "name" => t.name, "fits" => true, "precision" => *name, "memory" => total, "headroom" => budget - total, "tokens_per_second" => if decoder { Json::from(tps) } else { Json::Null }, "quality" => quality, "runtime" => runtimes(kind, format, t) }
            }
            None => obj! { "target" => t.id, "name" => t.name, "fits" => false, "precision" => Json::Null, "memory" => (params * 3.35 / 8.0 + kv) * 1.1, "headroom" => budget - (params * 3.35 / 8.0 + kv) * 1.1, "tokens_per_second" => Json::Null, "quality" => "", "runtime" => "" },
        };
        rows.push(row);
    }
    let best = rows.iter().find(|r| r.get("fits").and_then(Json::as_bool) == Some(true) && matches!(r.get("quality").and_then(Json::as_str), Some("lossless" | "near"))).and_then(|r| r.get("target").and_then(Json::as_str)).unwrap_or("").to_string();
    obj! { "params" => params, "bytes" => bytes, "format" => format, "kind" => kind.title(), "context" => context, "kv_cache" => kv, "active_share" => share, "decoder" => decoder, "sizes" => Json::Array(sizes), "targets" => Json::Array(rows), "smallest_good" => best }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seven_b_llama() {
        let cfg = Json::parse(r#"{"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"hidden_size":4096}"#).unwrap();
        // 32 layers × 8 heads × 128 × 2 (K,V) × 2 bytes = 131 072 bytes per token.
        assert_eq!(kv_per_token(&cfg), 131072.0);
        let a = advise(7e9, 14e9, ModelKind::TextGeneration, "safetensors", &cfg, 4096.0);
        let t = a.get("targets").unwrap().as_array().unwrap();
        let get = |id: &str| t.iter().find(|r| r.get("target").and_then(Json::as_str) == Some(id)).unwrap().clone();
        assert_eq!(get("gpu24").get("precision").and_then(Json::as_str), Some("F16"));
        assert_eq!(get("gpu8").get("precision").and_then(Json::as_str), Some("Q6_K"));
        assert_eq!(get("phone").get("fits").and_then(Json::as_bool), Some(false));
    }
}
