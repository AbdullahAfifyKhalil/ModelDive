//! What a model's configuration says about how to run it.

use modeldive_core::{bail, Json, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Llama, Mistral, SmolLM, Qwen 2 and 3: pre-norm blocks, rotary positions, gated feed-forward.
    Llama,
    /// Gemma 1-3: as Llama, with (1 + w) norms, a scaled embedding, GELU, extra norms and soft caps.
    Gemma,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    Silu,
    GeluTanh,
    Gelu,
}

#[derive(Debug, Clone)]
pub enum RopeScaling {
    None,
    Linear(f64),
    Llama3 { factor: f64, low: f64, high: f64, original: f64 },
}

#[derive(Debug, Clone)]
pub struct Config {
    pub family: Family,
    pub model_type: String,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub rope_local_theta: Option<f64>,
    pub rope_scaling: RopeScaling,
    pub activation: Activation,
    pub tie_embeddings: bool,
    /// Per layer: the attention window, or `None` for full attention.
    pub window: Vec<Option<usize>>,
    pub qk_norm: bool,
    pub attn_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    /// What scores are divided by the square root of (normally head_dim).
    pub query_scale: f32,
    pub max_positions: usize,
}

fn int(c: &Json, keys: &[&str]) -> Option<usize> {
    keys.iter().find_map(|k| c.get(k).and_then(Json::as_i64)).map(|v| v as usize)
}

fn float(c: &Json, key: &str) -> Option<f64> {
    c.get(key).and_then(Json::as_f64)
}

impl Config {
    pub fn from_json(root: &Json) -> Result<Config> {
        // Multimodal checkpoints keep the language model's settings under text_config.
        let c = match root.get("text_config") {
            Some(t @ Json::Object(_)) => t,
            _ => root,
        };
        let model_type = c.get("model_type").or_else(|| root.get("model_type")).and_then(Json::as_str).unwrap_or("").to_string();
        let family = match model_type.as_str() {
            "llama" | "mistral" | "qwen2" | "qwen3" | "smollm" | "smollm3" | "granite" | "olmo" | "olmo2" | "phi3" => Family::Llama,
            "gemma" | "gemma2" | "gemma3" | "gemma3_text" => Family::Gemma,
            other => bail!(
                "ModelDive's engine does not run {} models yet. It runs Llama, Mistral, Qwen 2 and 3, SmolLM and Gemma 1 to 3.",
                if other.is_empty() { "these" } else { other }
            ),
        };
        let hidden = int(c, &["hidden_size"]).unwrap_or(0);
        let heads = int(c, &["num_attention_heads"]).unwrap_or(1);
        let layers = int(c, &["num_hidden_layers"]).unwrap_or(0);
        if layers > 512 {
            bail!("The model config specifies {layers} layers, which exceeds the supported limit");
        }
        let head_dim = int(c, &["head_dim"]).unwrap_or(hidden / heads.max(1));
        let activation = match c.get("hidden_activation").or_else(|| c.get("hidden_act")).and_then(Json::as_str).unwrap_or("silu") {
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Activation::GeluTanh,
            "gelu" => Activation::Gelu,
            _ => Activation::Silu,
        };
        // Newer configs keep rotary settings in rope_parameters (per layer type for some models).
        let parameters = c.get("rope_parameters").filter(|p| !p.is_null());
        let global_parameters = parameters.map(|p| p.get("full_attention").unwrap_or(p));
        let local_parameters = parameters.and_then(|p| p.get("sliding_attention"));
        let scaling = c.get("rope_scaling").filter(|s| !s.is_null()).or(global_parameters);
        let rope_scaling = match scaling.and_then(|s| s.get("rope_type").or_else(|| s.get("type"))).and_then(Json::as_str) {
            Some("linear") => RopeScaling::Linear(scaling.and_then(|s| float(s, "factor")).unwrap_or(1.0)),
            Some("llama3") => {
                let s = scaling.unwrap();
                RopeScaling::Llama3 {
                    factor: float(s, "factor").unwrap_or(8.0),
                    low: float(s, "low_freq_factor").unwrap_or(1.0),
                    high: float(s, "high_freq_factor").unwrap_or(4.0),
                    original: float(s, "original_max_position_embeddings").unwrap_or(8192.0),
                }
            }
            Some("default") | None => RopeScaling::None,
            Some(other) => bail!("The {other} rotary scaling is not supported yet"),
        };
        // Sliding-window layers: an explicit list, a repeating pattern, or every layer.
        let window_size = int(c, &["sliding_window"]);
        let window: Vec<Option<usize>> = if let Some(types) = c.get("layer_types").and_then(Json::as_array) {
            types.iter().map(|t| if t.as_str() == Some("sliding_attention") { window_size } else { None }).collect()
        } else if model_type == "gemma2" {
            (0..layers).map(|i| if i % 2 == 0 { window_size } else { None }).collect()
        } else if let Some(pattern) = int(c, &["sliding_window_pattern"]).filter(|&p| p > 0 && model_type.starts_with("gemma3")) {
            (0..layers).map(|i| if (i + 1) % pattern != 0 { window_size } else { None }).collect()
        } else if c.get("use_sliding_window").and_then(Json::as_bool) == Some(false) {
            vec![None; layers]
        } else {
            vec![window_size; layers]
        };
        let gemma = family == Family::Gemma;
        Ok(Config {
            family,
            hidden,
            layers,
            heads,
            kv_heads: int(c, &["num_key_value_heads"]).unwrap_or(heads),
            head_dim,
            intermediate: int(c, &["intermediate_size"]).unwrap_or(4 * hidden),
            vocab: int(c, &["vocab_size"]).unwrap_or(0),
            eps: float(c, "rms_norm_eps").or_else(|| float(c, "layer_norm_eps")).unwrap_or(1e-6) as f32,
            rope_theta: float(c, "rope_theta").or_else(|| global_parameters.and_then(|p| float(p, "rope_theta"))).unwrap_or(10000.0),
            rope_local_theta: float(c, "rope_local_base_freq").or_else(|| local_parameters.and_then(|p| float(p, "rope_theta"))),
            rope_scaling,
            activation,
            tie_embeddings: c.get("tie_word_embeddings").or_else(|| root.get("tie_word_embeddings")).and_then(Json::as_bool).unwrap_or(gemma),
            window,
            qk_norm: model_type == "qwen3" || model_type.starts_with("gemma3") || model_type == "olmo2",
            attn_softcap: float(c, "attn_logit_softcapping").map(|v| v as f32),
            final_softcap: float(c, "final_logit_softcapping").map(|v| v as f32),
            query_scale: float(c, "query_pre_attn_scalar").map_or(head_dim as f32, |v| v as f32),
            max_positions: int(c, &["max_position_embeddings"]).unwrap_or(4096),
            model_type,
        })
    }
}
