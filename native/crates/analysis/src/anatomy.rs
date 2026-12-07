//! How a model is built: its dimensions, the techniques it uses, and where to read more.
//!
//! Nothing here reads tensor values. Everything comes from what the files record: the config, the
//! format's metadata, tensor names and shapes, the tokenizer and the model card. Each technique is
//! reported with the evidence it was inferred from.

use std::path::Path;

use modeldive_core::{obj, Json, Source};

use crate::knowledge::knowledge;
use crate::scan::{short, thousands};

const MAX_CARD_BYTES: u64 = 1 << 20;

#[derive(Default, Clone)]
pub struct Dimensions {
    pub layers: Option<i64>,
    pub width: Option<i64>,
    pub heads: Option<i64>,
    pub kv_heads: Option<i64>,
    pub feed_forward: Option<i64>,
    pub vocabulary: Option<i64>,
    pub context: Option<i64>,
}

/// The numbers that define a transformer's size, wherever they are recorded.
pub fn dimensions(config: &Json, metadata: &Json) -> Dimensions {
    // Scope VLM configs cleanly: if text_config exists, never cross-pollute missing text keys from vision_config.
    let scopes: Vec<&Json> = if let Some(text @ Json::Object(_)) = config.get("text_config") {
        vec![text, config]
    } else if let Some(vision @ Json::Object(_)) = config.get("vision_config") {
        vec![config, vision]
    } else {
        vec![config]
    };
    let prefix = metadata.get("general.architecture").and_then(Json::as_str);
    let find = |keys: &[&str], gguf: &str| -> Option<i64> {
        for scope in &scopes {
            if let Some(v) = keys.iter().find_map(|k| scope.get(k).filter(|v| !v.is_null())) {
                return v.as_i64();
            }
        }
        prefix.and_then(|p| metadata.get(&format!("{p}.{gguf}"))).and_then(Json::as_i64)
    };
    let mut vocabulary = find(&["vocab_size"], "vocab_size");
    if vocabulary.is_none() {
        vocabulary = metadata.at(&["tokenizer.ggml.tokens", "array_length"]).and_then(Json::as_i64);
    }
    Dimensions {
        layers: find(&["num_hidden_layers", "n_layer", "num_layers", "encoder_layers"], "block_count"),
        width: find(&["hidden_size", "n_embd", "d_model"], "embedding_length"),
        heads: find(&["num_attention_heads", "n_head", "num_heads", "encoder_attention_heads"], "attention.head_count"),
        kv_heads: find(&["num_key_value_heads"], "attention.head_count_kv"),
        feed_forward: find(&["intermediate_size", "n_inner", "d_ff", "encoder_ffn_dim"], "feed_forward_length"),
        vocabulary,
        context: find(&["max_position_embeddings", "n_positions", "n_ctx", "max_seq_len"], "context_length"),
    }
}

fn tokenizer_kind(source: &dyn Source) -> Option<(String, String)> {
    if let Some(kind) = source.metadata().get("tokenizer.ggml.model").and_then(Json::as_str) {
        let name = match kind {
            "gpt2" => "BPE",
            "llama" => "SentencePiece",
            "bert" => "WordPiece",
            "t5" => "Unigram",
            other => other,
        };
        return Some((name.to_string(), format!("GGUF tokenizer.ggml.model \"{kind}\"")));
    }
    let path = source.folder().join("tokenizer.json");
    let ok = std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() <= 32 << 20);
    if !ok {
        return None;
    }
    let data = Json::parse(&std::fs::read_to_string(&path).ok()?).ok()?;
    data.at(&["model", "type"]).and_then(Json::as_str).map(|t| (t.to_string(), "tokenizer.json".to_string()))
}

fn contains_any(text: &str, words: &[&str]) -> bool {
    words.iter().any(|w| text.contains(w))
}

/// `word` at the start of the text or right after a '.'.
fn after_dot(text: &str, word: &str) -> bool {
    text.match_indices(word).any(|(i, _)| i == 0 || text.as_bytes()[i - 1] == b'.')
}

fn numbered_block(text: &str, prefix: &str) -> bool {
    text.match_indices(prefix).any(|(i, _)| {
        let rest = &text[i + prefix.len()..];
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        digits > 0 && rest[digits..].starts_with('.')
    })
}

fn is_quant_type(dtype: &str) -> bool {
    let d = dtype.strip_prefix('I').unwrap_or(dtype);
    (d.starts_with('Q') && d[1..].starts_with(|c: char| c.is_ascii_digit())) || (dtype.starts_with("TQ") && dtype[2..].starts_with(|c: char| c.is_ascii_digit()))
}

/// (technique id, evidence, basis) for everything recognisable, most certain first.
pub fn techniques(source: &dyn Source, dims: &Dimensions, family: Option<&str>) -> Vec<(String, String, &'static str)> {
    let config = source.config();
    let metadata = source.metadata();
    let cfg_scopes: Vec<&Json> = if let Some(text @ Json::Object(_)) = config.get("text_config") {
        vec![text, &config]
    } else {
        vec![&config]
    };
    let cfg_get = |key: &str| -> Option<&Json> { cfg_scopes.iter().find_map(|s| s.get(key).filter(|v| !v.is_null())) };
    let names: Vec<&str> = source.tensors().iter().map(|t| t.name.as_str()).collect();
    let lowered: Vec<String> = names.iter().map(|n| n.to_lowercase()).collect();
    let name_set: std::collections::HashSet<&str> = names.iter().copied().collect();
    let mut found: Vec<(String, String, &'static str)> = Vec::new();
    let mut add = |technique: &str, evidence: String, basis: &'static str| {
        if !found.iter().any(|(t, ..)| t == technique) {
            found.push((technique.to_string(), evidence, basis));
        }
    };
    let any_name = |test: &dyn Fn(&str) -> bool| -> Option<&str> { names.iter().zip(&lowered).find(|(_, low)| test(low)).map(|(n, _)| *n) };
    let (config_basis, weights, meta, typical) = ("config", "weights", "metadata", "typical");

    // Attention
    let mla_rank = cfg_get("kv_lora_rank").and_then(Json::as_i64).filter(|&r| r > 0);
    let mla_tensor = any_name(&|n| contains_any(n, &["kv_a_proj", "kv_b_proj", "attn_kv_a", "kv_a_layernorm"]));
    if mla_rank.is_some() || mla_tensor.is_some() {
        let (evidence, basis) = match mla_rank {
            Some(r) => (format!("kv_lora_rank = {r}"), config_basis),
            None => (format!("tensor {}", mla_tensor.unwrap()), weights),
        };
        add("technique.mla", evidence, basis);
    }
    if let (Some(h), Some(kv)) = (dims.heads, dims.kv_heads) {
        if kv < h {
            let technique = if kv == 1 { "technique.mqa" } else { "technique.gqa" };
            add(technique, format!("{h} query heads share {kv} key/value head{}", if kv > 1 { "s" } else { "" }), config_basis);
        }
    }
    let qk_norm_cfg = ["qk_norm", "use_qk_norm", "qk_layernorm"].iter().any(|k| cfg_get(k).and_then(Json::as_bool) == Some(true));
    let qk_norm_tensor = any_name(&|n| {
        after_dot(n, "q_norm.")
            || after_dot(n, "k_norm.")
            || after_dot(n, "q_layernorm.")
            || after_dot(n, "k_layernorm.")
            || after_dot(n, "norm_q.")
            || after_dot(n, "norm_k.")
            || contains_any(n, &["attn_q_norm", "attn_k_norm"])
    });
    if qk_norm_cfg || qk_norm_tensor.is_some() {
        let (evidence, basis) = match qk_norm_tensor {
            Some(t) => (format!("tensor {t}"), weights),
            None => ("qk_norm is enabled".into(), config_basis),
        };
        add("technique.qk_norm", evidence, basis);
    }
    let attention = any_name(&|n| contains_any(n, &["attn", "attention", "q_proj", "query"]));
    if dims.heads.is_some() || attention.is_some() {
        let (evidence, basis) = match dims.heads {
            Some(h) => (format!("{h} heads per layer"), config_basis),
            None => (format!("tensor {}", attention.unwrap()), weights),
        };
        add("technique.self_attention", evidence, basis);
    }
    if let Some(cross) = any_name(&|n| contains_any(n, &["encoder_attn", "crossattention", "cross_attn", ".attn2."])) {
        add("technique.cross_attention", format!("tensor {cross}"), weights);
    }
    if let Some(window) = cfg_get("sliding_window").filter(|v| v.as_bool() != Some(false) && v.as_i64() != Some(0)) {
        add("technique.sliding_window_attention", format!("sliding_window = {}", window.to_compact()), config_basis);
    }

    // Position
    let mut rope_keys: Vec<String> = cfg_scopes
        .iter()
        .flat_map(|s| s.as_object().unwrap_or(&[]).iter().map(|(k, _)| k.clone()).filter(|k| k.starts_with("rope_")))
        .collect();
    rope_keys.extend(metadata.as_object().unwrap_or(&[]).iter().map(|(k, _)| k.clone()).filter(|k| k.contains(".rope.")));
    if !rope_keys.is_empty() || cfg_get("position_embedding_type").and_then(Json::as_str) == Some("rotary") {
        let base = cfg_get("rope_theta")
            .and_then(Json::as_f64)
            .or_else(|| cfg_get("rope_parameters").and_then(|p| p.get("rope_theta")).and_then(Json::as_f64))
            .or_else(|| metadata.as_object().unwrap_or(&[]).iter().find(|(k, _)| k.ends_with(".rope.freq_base")).and_then(|(_, v)| v.as_f64()));
        let evidence = match base {
            Some(b) => format!("base frequency {}", short(b)),
            None => rope_keys.first().cloned().unwrap_or_else(|| "position_embedding_type = rotary".into()),
        };
        add("technique.rope", evidence, config_basis);
    }
    if let Some(p) = any_name(&|n| after_dot(n, "wpe.") || contains_any(n, &["position_embeddings", "embed_positions", "pos_embed", "positional_embedding"])) {
        add("technique.learned_positions", format!("tensor {p}"), weights);
    }
    if let Some(p) = any_name(&|n| contains_any(n, &["relative_attention_bias", "relative_position_bias", "rel_pos"])) {
        add("technique.relative_position_bias", format!("tensor {p}"), weights);
    }

    // Normalisation
    let norms: Vec<&str> = names
        .iter()
        .zip(&lowered)
        .filter(|(_, low)| {
            low.ends_with(".weight") && {
                let stem = &low[..low.len() - 7];
                let last = stem.rsplit('.').next().unwrap_or(stem);
                low.contains("norm") || last.starts_with("ln")
            }
        })
        .map(|(n, _)| *n)
        .collect();
    let with_bias: Vec<&str> = norms.iter().copied().filter(|n| name_set.contains(format!("{}bias", &n[..n.len() - 6]).as_str())).collect();
    let batch = any_name(&|n| n.ends_with("running_mean"));
    if let Some(b) = batch {
        add("technique.batchnorm", format!("tensor {b}"), weights);
    }
    let rms_config = cfg_scopes.iter().any(|s| s.as_object().unwrap_or(&[]).iter().any(|(k, _)| k.starts_with("rms_norm")))
        || metadata.as_object().unwrap_or(&[]).iter().any(|(k, _)| k.contains("rms_epsilon"));
    if rms_config {
        add("technique.rmsnorm", "rms_norm_eps is set".into(), config_basis);
    } else if !norms.is_empty() && with_bias.is_empty() && batch.is_none() {
        add("technique.rmsnorm", format!("{} norm layers have a gain and no bias", norms.len()), weights);
    } else if !with_bias.is_empty() && batch.is_none() {
        add("technique.layernorm", format!("{} norm layers have a gain and a bias", with_bias.len()), weights);
    }

    // Feed-forward
    let gated = any_name(&|n| contains_any(n, &["gate_proj", "ffn_gate", "gate_up_proj"]));
    let activation = ["hidden_act", "activation_function", "hidden_activation", "act_fn", "feed_forward_proj"]
        .iter()
        .find_map(|k| cfg_get(k).and_then(Json::as_str))
        .unwrap_or("")
        .to_string();
    let act_low = activation.to_lowercase();
    let is_gelu = act_low.contains("gelu");
    let is_gemma_family = matches!(
        family,
        Some("architecture.gemma" | "architecture.gemma2" | "architecture.gemma3" | "architecture.gemma4" | "architecture.paligemma")
    );
    if gated.is_some() || act_low.contains("geglu") || act_low.contains("gated-gelu") || act_low.contains("swiglu") || act_low.contains("gated-silu") {
        let is_geglu = is_gelu || act_low.contains("geglu") || (is_gemma_family && !act_low.contains("silu") && !act_low.contains("swish"));
        if is_geglu {
            let (evidence, basis) = match (gated, activation.is_empty()) {
                (Some(g), false) => (format!("gated projection ({g}) with \"{activation}\""), config_basis),
                (Some(g), true) => (format!("gate, up and down projections (tensor {g})"), weights),
                (None, _) => (format!("activation \"{activation}\""), config_basis),
            };
            add("technique.geglu", evidence, basis);
        } else {
            let (evidence, basis) = match gated {
                Some(g) => (format!("gate, up and down projections (tensor {g})"), weights),
                None => (format!("activation \"{activation}\""), config_basis),
            };
            add("technique.swiglu", evidence, basis);
        }
    } else if is_gelu {
        add("technique.gelu", format!("activation \"{activation}\""), config_basis);
    }
    let experts = ["num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"]
        .iter()
        .find_map(|k| cfg_get(k).and_then(Json::as_i64))
        .or_else(|| metadata.as_object().unwrap_or(&[]).iter().find(|(k, _)| k.ends_with(".expert_count")).and_then(|(_, v)| v.as_i64()));
    let expert_tensor = any_name(&|n| contains_any(n, &[".experts.", "_exps", ".block_sparse_moe."]));
    if experts.is_some_and(|e| e > 1) || expert_tensor.is_some() {
        let (evidence, basis) = match experts {
            Some(e) if e > 0 => (format!("{e} experts per layer"), config_basis),
            _ => (format!("tensor {}", expert_tensor.unwrap_or("")), weights),
        };
        add("technique.moe", evidence, basis);
    }

    // Sequence mixing (SSM / RWKV)
    let ssm_tensor = any_name(&|n| contains_any(n, &[".a_log", "ssm_a", "ssm_d", ".dt_proj.", ".mamba."]));
    let ssm_cfg = cfg_get("ssm_state_size").is_some() || cfg_get("mamba_d_state").is_some() || cfg_get("state_size").is_some() && matches!(family, Some("architecture.mamba" | "architecture.mamba2" | "architecture.jamba" | "architecture.nemotron"));
    if ssm_cfg || ssm_tensor.is_some() {
        let (evidence, basis) = match ssm_tensor {
            Some(t) => (format!("tensor {t}"), weights),
            None => ("state-space configuration".into(), config_basis),
        };
        add("technique.ssm", evidence, basis);
    }
    let rwkv_tensor = any_name(&|n| contains_any(n, &["time_decay", "time_mix", "time_maa", "time_first", "time_faaaa"]));
    if rwkv_tensor.is_some() || family == Some("architecture.rwkv") {
        let (evidence, basis) = match rwkv_tensor {
            Some(t) => (format!("tensor {t}"), weights),
            None => ("RWKV architecture".into(), config_basis),
        };
        add("technique.rwkv", evidence, basis);
    }

    // Embeddings and tokens
    let has_embedding = any_name(&|n| contains_any(n, &["embed_tokens", "token_embd", "word_embeddings"]) || after_dot(n, "wte."));
    let has_head = any_name(&|n| n.ends_with("lm_head.weight") || n == "output.weight" || n.ends_with(".output.weight"));
    let has_mlm_head = any_name(&|n| contains_any(n, &["cls.predictions", "lm_head", "vocab_projector", "decoder.weight"]));
    let arch_names: Vec<&str> = config
        .get("architectures")
        .and_then(Json::as_array)
        .map(|a| a.iter().filter_map(Json::as_str).collect())
        .unwrap_or_default();
    let has_lm_head_arch = arch_names.iter().any(|a| {
        a.ends_with("ForCausalLM")
            || a.ends_with("LMHeadModel")
            || a.ends_with("ForMaskedLM")
            || a.ends_with("ForConditionalGeneration")
            || a.ends_with("WithLMHead")
    });
    let bare_encoder_arch = !arch_names.is_empty()
        && !has_lm_head_arch
        && arch_names.iter().any(|a| {
            a.ends_with("Model")
                || a.ends_with("Encoder")
                || a.ends_with("ForSequenceClassification")
                || a.ends_with("ForTokenClassification")
                || a.ends_with("ForQuestionAnswering")
                || a.ends_with("ForMultipleChoice")
        });
    let encoder_only_family = matches!(
        family,
        Some(
            "architecture.bert"
                | "architecture.roberta"
                | "architecture.distilbert"
                | "architecture.deberta"
                | "architecture.modernbert"
                | "architecture.esm"
                | "architecture.clip"
                | "architecture.siglip"
        )
    );
    let can_have_tied_head = !bare_encoder_arch && (!encoder_only_family || has_lm_head_arch || has_mlm_head.is_some());
    if can_have_tied_head {
        if cfg_get("tie_word_embeddings").and_then(Json::as_bool) == Some(true) {
            add("technique.tied_embeddings", "tie_word_embeddings is true".into(), config_basis);
        } else if has_embedding.is_some() && has_head.is_none() && dims.vocabulary.is_some() && cfg_get("tie_word_embeddings").is_none() {
            add("technique.tied_embeddings", "there is an embedding table but no separate output matrix".into(), weights);
        }
    }
    if let Some((kind, origin)) = tokenizer_kind(source) {
        add("technique.subword_tokenizer", format!("{kind} ({origin})"), meta);
    }
    let patches = any_name(&|n| n.contains("patch_embed"));
    if let Some(p) = patches {
        add("technique.patch_embedding", format!("tensor {p}"), weights);
    }

    // Structure
    let convolutions: Vec<&str> = source
        .tensors()
        .iter()
        .filter(|t| t.shape.len() >= 3 && contains_any(&t.name.to_lowercase(), &["conv", "downsample", "stem"]))
        .map(|t| t.name.as_str())
        .collect();
    if (!convolutions.is_empty() && patches.is_none()) || convolutions.len() > 2 {
        add("technique.convolution", format!("{} convolution weights, such as {}", convolutions.len(), convolutions[0]), weights);
    }

    // Compression and adapters
    if let Some(l) = any_name(&|n| contains_any(n, &["lora_a", "lora_b", "lora_down", "lora_up", "lora.down", "lora.up"])) {
        add("technique.lora", format!("tensor {l}"), weights);
    }
    let mut dtypes: Vec<&str> = source.tensors().iter().map(|t| t.dtype.as_str()).collect();
    dtypes.sort();
    dtypes.dedup();
    let gguf_types: Vec<&str> = dtypes.iter().copied().filter(|d| is_quant_type(d)).collect();
    if !gguf_types.is_empty() {
        let tuned = if metadata.as_object().unwrap_or(&[]).iter().any(|(k, _)| k.starts_with("quantize.imatrix")) { " tuned on sample text (imatrix)" } else { "" };
        add("technique.gguf_quantization", format!("tensor types {}{tuned}", gguf_types.join(", ")), weights);
    }
    let mlx_types: Vec<&str> = dtypes.iter().copied().filter(|d| d.starts_with("MLX_Q")).collect();
    if !mlx_types.is_empty() {
        add("technique.mlx_quantization", format!("tensor types {}", mlx_types.join(", ")), weights);
    }
    let fp8_types: Vec<&str> = dtypes
        .iter()
        .copied()
        .filter(|d| {
            let low = d.to_lowercase();
            low.starts_with("f8_") || low.starts_with("float8") || low == "fp8"
        })
        .collect();
    if !fp8_types.is_empty() {
        add("technique.fp8_quantization", format!("tensor types {}", fp8_types.join(", ")), weights);
    }
    let fp4_types: Vec<&str> = dtypes
        .iter()
        .copied()
        .filter(|d| {
            let low = d.to_lowercase();
            low.contains("mxfp4") || low.contains("nvfp4") || low == "fp4" || low == "f4"
        })
        .collect();
    if !fp4_types.is_empty() {
        add("technique.mxfp4", format!("tensor types {}", fp4_types.join(", ")), weights);
    }
    if let Some(q @ Json::Object(_)) = cfg_get("quantization_config") {
        let method = q.get("quant_method").and_then(Json::as_str).unwrap_or("").to_lowercase();
        let is_bnb = method == "bitsandbytes"
            || (method.is_empty()
                && (q.get("bnb_4bit_quant_type").is_some()
                    || q.get("load_in_4bit").and_then(Json::as_bool) == Some(true)
                    || q.get("load_in_8bit").and_then(Json::as_bool) == Some(true)));
        if method.contains("fp8") {
            add("technique.fp8_quantization", format!("quant_method = {method}"), config_basis);
        } else if method == "awq" {
            let bits = q.get("bits").and_then(Json::as_i64).map_or_else(String::new, |b| format!(" ({b}-bit)"));
            add("technique.awq", format!("quant_method = awq{bits}"), config_basis);
        } else if method == "gptq" || method == "exl2" || method == "marlin" {
            let bits = q.get("bits").and_then(Json::as_i64).map_or_else(String::new, |b| format!(" ({b}-bit)"));
            add("technique.gptq", format!("quant_method = {method}{bits}"), config_basis);
        } else if method == "compressed-tensors" || method == "compressed_tensors" {
            add("technique.compressed_tensors", format!("quant_method = {method}"), config_basis);
        } else if method.contains("mxfp4") || method.contains("nvfp4") || method == "fp4" {
            add("technique.mxfp4", format!("quant_method = {method}"), config_basis);
        } else if is_bnb {
            let scheme = q.get("bnb_4bit_quant_type").and_then(Json::as_str).unwrap_or("bitsandbytes");
            add("technique.bitsandbytes", format!("quantization_config ({scheme})"), config_basis);
        } else if !method.is_empty() {
            add("technique.integer_quantization", format!("quant_method = {method}"), config_basis);
        }
    }
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum::<u64>().max(1);
    let integers: u64 = source.tensors().iter().filter(|t| t.dtype == "int8" || t.dtype == "uint8").map(|t| t.numel()).sum();
    if integers as f64 / total as f64 > 0.5 {
        add("technique.integer_quantization", format!("{:.0}% of parameters are 8-bit integers", integers as f64 / total as f64 * 100.0), weights);
    }

    // Image, audio and video
    let mut classes: Vec<String> = config
        .get("components")
        .and_then(Json::as_object)
        .unwrap_or(&[])
        .iter()
        .filter_map(|(_, c)| c.get("_class_name").and_then(Json::as_str).map(str::to_string))
        .collect();
    classes.push(config.at(&["model_index", "_class_name"]).and_then(Json::as_str).unwrap_or("").to_string());
    classes.push(config.get("_class_name").and_then(Json::as_str).unwrap_or("").to_string());
    let classes = classes.join(" ");
    let unet = any_name(&|n| numbered_block(n, "down_blocks.")).is_some() && any_name(&|n| numbered_block(n, "up_blocks.")).is_some();
    if classes.contains("UNet") || unet {
        let (evidence, basis) = if unet { ("down, middle and up blocks".to_string(), weights) } else { (format!("class {}", classes.trim()), config_basis) };
        add("technique.unet", evidence, basis);
    }
    if ["Transformer2DModel", "Transformer3DModel", "DiT", "Flux", "SD3", "MMDiT", "Wan", "CogVideo", "HunyuanVideo", "Mochi", "LTX"]
        .iter()
        .any(|w| classes.contains(w))
    {
        add("technique.diffusion_transformer", format!("class {}", classes.trim()), config_basis);
    }
    if classes.contains("AutoencoderKL") || any_name(&|n| n.starts_with("vae/") || n.contains("/vae/") || n.contains("quant_conv")).is_some() {
        add("technique.vae", "a VAE component".into(), if classes.contains("Autoencoder") { config_basis } else { weights });
    }
    if matches!(
        family,
        Some("architecture.stable_diffusion" | "architecture.flux" | "architecture.sd3" | "architecture.video_diffusion")
    ) {
        let pipeline = config.at(&["model_index", "_class_name"]).and_then(Json::as_str).unwrap_or("");
        add("technique.latent_diffusion", format!("pipeline {pipeline}").trim().to_string(), config_basis);
    }
    if let Some(a) = any_name(&|n| contains_any(n, &["feature_extractor.conv", "encoder.conv1.weight"])) {
        add("technique.audio_frontend", format!("tensor {a}"), weights);
    }
    if let Some(list) = family.and_then(|f| knowledge().typical.get(f)) {
        for technique in list {
            add(technique, "part of this architecture's design; it leaves no trace in the files".into(), typical);
        }
    }
    found
}

/// (architecture entry id, the key it was found from).
pub fn family(source: &dyn Source) -> (Option<String>, Option<String>) {
    let config = source.config();
    let metadata = source.metadata();
    let index_class = config.at(&["model_index", "_class_name"]).and_then(Json::as_str);
    let top_class = config.get("_class_name").and_then(Json::as_str);
    let transformer_class = config.at(&["components", "transformer", "_class_name"]).and_then(Json::as_str);
    if let Some(class) = index_class.or(top_class) {
        let combined = format!("{} {} {}", index_class.unwrap_or(""), top_class.unwrap_or(""), transformer_class.unwrap_or(""));
        let low = combined.to_lowercase();
        let arch = if low.contains("flux") {
            Some("architecture.flux".into())
        } else if low.contains("stablediffusion3") || low.contains("sd3") {
            Some("architecture.sd3".into())
        } else if contains_any(&low, &["video", "wan", "cogvideo", "hunyuanvideo", "mochi", "ltx", "animatediff", "svd", "allegro", "skyreels"]) {
            Some("architecture.video_diffusion".into())
        } else if low.contains("stablediffusion") || low.contains("latentdiffusion") || low.contains("sdxl") {
            Some("architecture.stable_diffusion".into())
        } else {
            None
        };
        if arch.is_some() || index_class.is_some() {
            return (arch, Some(class.to_string()));
        }
    }
    let key = config.get("model_type").and_then(Json::as_str).or_else(|| metadata.get("general.architecture").and_then(Json::as_str));
    match key {
        Some(k) => (knowledge().model_types.get(&k.to_lowercase()).cloned(), Some(k.to_string())),
        None => (None, None),
    }
}

/// The model top to bottom, in words, when it is a plain stack of transformer blocks.
pub fn stack(dims: &Dimensions, tied: bool) -> Vec<String> {
    let (Some(layers), Some(width)) = (dims.layers, dims.width) else { return Vec::new() };
    let mut steps = Vec::new();
    if let Some(v) = dims.vocabulary {
        steps.push(format!("Token embedding: {} tokens, each a vector of {} numbers", thousands(v as u64), thousands(width as u64)));
    }
    let mut attention = dims.heads.map_or_else(|| "attention".to_string(), |h| format!("attention with {h} heads"));
    if let (Some(h), Some(kv)) = (dims.heads, dims.kv_heads) {
        if kv < h {
            attention += &format!(" sharing {kv} key/value heads");
        }
    }
    let mut block = format!("{layers} identical blocks, each: {attention}");
    if let Some(ff) = dims.feed_forward {
        block += &format!(", then a feed-forward block {} wide", thousands(ff as u64));
    }
    steps.push(block);
    steps.push("Final normalisation".into());
    if dims.vocabulary.is_some() {
        steps.push(format!("Output layer scoring every token{}", if tied { ", reusing the embedding matrix" } else { "" }));
    }
    steps
}

fn arxiv_ids(text: &str) -> Vec<String> {
    let low = text.to_lowercase();
    let mut ids: Vec<String> = Vec::new();
    for (i, _) in low.match_indices("arxiv") {
        let rest = &low[i + 5..];
        let rest = if let Some(r) = rest.strip_prefix(".org/abs/").or_else(|| rest.strip_prefix(".org/pdf/")) {
            r
        } else if let Some(r) = rest.strip_prefix(':') {
            r
        } else {
            continue;
        };
        let bytes = rest.as_bytes();
        let four = bytes.len() >= 5 && bytes[..4].iter().all(u8::is_ascii_digit) && bytes[4] == b'.';
        if !four {
            continue;
        }
        let tail = bytes[5..].iter().take_while(|b| b.is_ascii_digit()).count().min(5);
        if tail >= 4 {
            let id = rest[..5 + tail].to_string();
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

fn front_matter_value(header: &str, key: &str) -> Option<String> {
    let lines: Vec<&str> = header.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        let Some(rest) = line.strip_prefix(&format!("{key}:")) else { continue };
        let value = rest.trim();
        if !value.is_empty() {
            return Some(value.trim_matches(['\'', '"', '[', ']']).to_string());
        }
        let items: Vec<String> = lines[i + 1..]
            .iter()
            .take_while(|l| l.trim_start().starts_with('-'))
            .map(|l| l.trim_start().trim_start_matches('-').trim().to_string())
            .collect();
        if !items.is_empty() {
            return Some(items.join(", "));
        }
    }
    None
}

/// What the model's own card and metadata say: its papers, origin and licence.
fn card(source: &dyn Source, library: &[(String, String)]) -> Json {
    let config = source.config();
    let metadata = source.metadata();
    let readme = source.folder().join("README.md");
    let mut text = String::new();
    let fits = std::fs::metadata(&readme).is_ok_and(|m| m.is_file() && m.len() <= MAX_CARD_BYTES);
    if fits && (source.path().is_dir() || !config.is_empty()) {
        text = std::fs::read(&readme).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    }
    let header = text.strip_prefix("---").and_then(|rest| rest.find("\n---").map(|end| rest[..end].trim_start_matches(['\r', '\n']).to_string())).unwrap_or_default();
    let mut facts = Vec::new();
    for (label, key) in [("Licence", "license"), ("Built from", "base_model"), ("Task", "pipeline_tag"), ("Library", "library_name"), ("Languages", "language"), ("Training data", "datasets")] {
        let value = front_matter_value(&header, key).or_else(|| (key == "license").then(|| metadata.get("general.license").and_then(Json::as_str).map(str::to_string)).flatten());
        if let Some(v) = value.filter(|v| !v.is_empty()) {
            facts.push(obj! { "label" => label, "value" => v });
        }
    }
    for (label, key) in [("Name", "general.name"), ("Organisation", "general.organization"), ("Fine-tune", "general.finetune")] {
        if let Some(v) = metadata.get(key).filter(|v| !v.is_null()) {
            facts.push(obj! { "label" => label, "value" => v.as_str().map_or_else(|| v.to_compact(), str::to_string) });
        }
    }
    let papers: Vec<Json> = arxiv_ids(&text)
        .into_iter()
        .map(|id| {
            let label = library.iter().find(|(k, _)| *k == id).map(|(_, l)| l.clone()).unwrap_or_else(|| format!("arXiv:{id}"));
            obj! { "label" => label, "url" => format!("https://arxiv.org/abs/{id}") }
        })
        .collect();
    let mut links: Vec<Json> = Vec::new();
    if let Some(repo) = config.get("_name_or_path").and_then(Json::as_str) {
        let parts: Vec<&str> = repo.split('/').collect();
        let id_like = parts.len() == 2 && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_alphanumeric() || "_.-".contains(c)));
        if id_like && !Path::new(repo).exists() {
            links.push(obj! { "label" => format!("{repo} on Hugging Face"), "url" => format!("https://huggingface.co/{repo}") });
        }
    }
    for key in ["general.url", "general.repo_url", "general.source.url", "general.base_model.0.repo_url"] {
        if let Some(url) = metadata.get(key).and_then(Json::as_str).filter(|u| u.starts_with("https://")) {
            if !links.iter().any(|l| l.get("url").and_then(Json::as_str) == Some(url)) {
                links.push(obj! { "label" => url.trim_start_matches("https://"), "url" => url });
            }
        }
    }
    obj! { "facts" => Json::Array(facts), "papers" => Json::Array(papers), "links" => Json::Array(links), "has_card" => !text.is_empty() }
}

/// The Architecture tab.
pub fn describe(source: &dyn Source) -> Json {
    let k = knowledge();
    let config = source.config();
    let dims = dimensions(&config, &source.metadata());
    let (family_id, key) = family(source);
    let family = family_id.as_deref().and_then(|f| k.get(f)).cloned();
    let mut found = Vec::new();
    for (technique, evidence, basis) in techniques(source, &dims, family_id.as_deref()) {
        if let Some(Json::Object(entry)) = k.get(&technique) {
            let mut entry = Json::Object(entry.clone());
            entry.insert("evidence", evidence);
            entry.insert("basis", basis);
            found.push(entry);
        }
    }
    let tied = found.iter().any(|t| t.get("id").and_then(Json::as_str) == Some("technique.tied_embeddings"));
    let labels = [
        ("Layers", dims.layers),
        ("Width", dims.width),
        ("Attention heads", dims.heads),
        ("Key/value heads", dims.kv_heads),
        ("Feed-forward width", dims.feed_forward),
        ("Vocabulary", dims.vocabulary),
        ("Context length", dims.context),
    ];
    let library: Vec<(String, String)> = k
        .entries
        .iter()
        .flat_map(|e| e.get("links").and_then(Json::as_array).unwrap_or(&[]).to_vec())
        .filter_map(|l| {
            let url = l.get("url").and_then(Json::as_str)?;
            url.contains("arxiv.org/abs/").then(|| (url.rsplit('/').next().unwrap_or("").to_string(), l.get("label").and_then(Json::as_str).unwrap_or("").to_string()))
        })
        .collect();
    obj! {
        "family" => family,
        "key" => key,
        "classes" => config.get("architectures").cloned().unwrap_or(Json::Array(vec![])),
        "dimensions" => Json::Array(labels.iter().filter_map(|(l, v)| v.map(|v| obj! { "label" => *l, "value" => v })).collect()),
        "stack" => stack(&dims, tied),
        "techniques" => Json::Array(found),
        "card" => card(source, &library),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::{Result, TensorInfo};

    struct MockSource {
        cfg: Json,
        meta: Json,
        infos: Vec<TensorInfo>,
    }

    impl Source for MockSource {
        fn path(&self) -> &Path {
            Path::new("mock.safetensors")
        }
        fn format(&self) -> String {
            "safetensors".into()
        }
        fn config(&self) -> Json {
            self.cfg.clone()
        }
        fn metadata(&self) -> Json {
            self.meta.clone()
        }
        fn tensors(&self) -> &[TensorInfo] {
            &self.infos
        }
        fn read_range(&self, _: &str, _: u64, _: u64) -> Result<Vec<f32>> {
            unreachable!()
        }
    }

    fn tensor(name: &str, shape: Vec<u64>, dtype: &str) -> TensorInfo {
        let nbytes = shape.iter().product::<u64>() * 2;
        TensorInfo::new(name, shape, dtype, nbytes)
    }

    fn tech_ids(src: &dyn Source) -> Vec<String> {
        let dims = dimensions(&src.config(), &src.metadata());
        let (fam, _) = family(src);
        techniques(src, &dims, fam.as_deref()).into_iter().map(|(id, _, _)| id).collect()
    }

    #[test]
    fn every_architecture_and_typical_technique_exists_in_knowledge() {
        let k = knowledge();
        assert!(!k.model_types.is_empty());
        for (mt, arch_id) in &k.model_types {
            assert!(k.get(arch_id).is_some(), "missing knowledge entry for model_type={mt} -> {arch_id}");
        }
        for (arch_id, techs) in &k.typical {
            assert!(k.get(arch_id).is_some(), "missing knowledge entry for typical arch {arch_id}");
            for t in techs {
                assert!(k.get(t).is_some(), "missing knowledge entry for typical technique {t} of {arch_id}");
            }
        }
        assert_eq!(k.model_types.get("phi").map(String::as_str), Some("architecture.phi"));
        assert_eq!(k.model_types.get("phi3").map(String::as_str), Some("architecture.phi3"));
        assert_eq!(k.model_types.get("phi4").map(String::as_str), Some("architecture.phi4"));
        assert_eq!(k.model_types.get("deepseek_v3").map(String::as_str), Some("architecture.deepseek"));
        assert_eq!(k.model_types.get("llama4").map(String::as_str), Some("architecture.llama4"));
        assert_eq!(k.model_types.get("qwen3_moe").map(String::as_str), Some("architecture.qwen3"));
        assert_eq!(k.model_types.get("gemma4").map(String::as_str), Some("architecture.gemma4"));
        assert_eq!(k.model_types.get("esm2").map(String::as_str), Some("architecture.esm"));
    }

    #[test]
    fn vlm_dimensions_never_cross_pollute_from_vision_config() {
        let cfg = obj! {
            "model_type" => "gemma3",
            "text_config" => obj! {
                "num_hidden_layers" => 34,
                "hidden_size" => 2560,
                "num_attention_heads" => 8,
                "vocab_size" => 262208,
            },
            "vision_config" => obj! {
                "num_hidden_layers" => 27,
                "hidden_size" => 1152,
                "num_attention_heads" => 16,
                "num_key_value_heads" => 16,
                "intermediate_size" => 4304,
                "max_position_embeddings" => 4096,
            },
        };
        let d = dimensions(&cfg, &Json::object());
        assert_eq!(d.layers, Some(34));
        assert_eq!(d.width, Some(2560));
        assert_eq!(d.heads, Some(8));
        assert_eq!(d.kv_heads, None, "must not leak vision_config.num_key_value_heads");
        assert_eq!(d.feed_forward, None, "must not leak vision_config.intermediate_size");
        assert_eq!(d.context, None, "must not leak vision_config.max_position_embeddings");
    }

    #[test]
    fn techniques_detect_geglu_mla_qknorm_moe_ssm_rwkv_and_quant_methods() {
        // Gemma 3 multimodal: GeGLU + QK-Norm + RoPE + RMSNorm inside text_config
        let gemma = MockSource {
            cfg: obj! {
                "model_type" => "gemma3",
                "text_config" => obj! {
                    "hidden_activation" => "gelu_pytorch_tanh",
                    "rms_norm_eps" => 1e-6,
                    "rope_theta" => 1_000_000.0,
                    "sliding_window" => 1024,
                },
            },
            meta: Json::object(),
            infos: vec![
                tensor("language_model.model.layers.0.mlp.gate_proj.weight", vec![128, 64], "bfloat16"),
                tensor("language_model.model.layers.0.self_attn.q_norm.weight", vec![32], "bfloat16"),
            ],
        };
        let t = tech_ids(&gemma);
        assert!(t.contains(&"technique.geglu".to_string()), "gemma should be GeGLU: {t:?}");
        assert!(!t.contains(&"technique.swiglu".to_string()), "gemma must not be SwiGLU: {t:?}");
        assert!(t.contains(&"technique.qk_norm".to_string()));
        assert!(t.contains(&"technique.rope".to_string()));
        assert!(t.contains(&"technique.sliding_window_attention".to_string()));

        // DeepSeek V3: MLA + MoE (n_routed_experts) + FP8 (NOT bitsandbytes!)
        let ds = MockSource {
            cfg: obj! {
                "model_type" => "deepseek_v3",
                "hidden_act" => "silu",
                "kv_lora_rank" => 512,
                "n_routed_experts" => 256,
                "quantization_config" => obj! { "quant_method" => "fp8" },
            },
            meta: Json::object(),
            infos: vec![
                tensor("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", vec![576, 64], "F8_E4M3"),
                tensor("model.layers.0.mlp.gate_proj.weight", vec![128, 64], "F8_E4M3"),
            ],
        };
        let t = tech_ids(&ds);
        assert!(t.contains(&"technique.mla".to_string()));
        assert!(t.contains(&"technique.moe".to_string()));
        assert!(t.contains(&"technique.swiglu".to_string()));
        assert!(t.contains(&"technique.fp8_quantization".to_string()));
        assert!(!t.contains(&"technique.bitsandbytes".to_string()));

        // Quantization method branching: AWQ, GPTQ, compressed-tensors, MXFP4, BnB
        for (method, expected) in [
            ("awq", "technique.awq"),
            ("gptq", "technique.gptq"),
            ("compressed-tensors", "technique.compressed_tensors"),
            ("mxfp4", "technique.mxfp4"),
            ("bitsandbytes", "technique.bitsandbytes"),
        ] {
            let src = MockSource {
                cfg: obj! { "model_type" => "llama", "quantization_config" => obj! { "quant_method" => method } },
                meta: Json::object(),
                infos: vec![tensor("model.layers.0.mlp.down_proj.weight", vec![64, 64], "bfloat16")],
            };
            let t = tech_ids(&src);
            assert!(t.contains(&expected.to_string()), "method={method} got {t:?}");
            if expected != "technique.bitsandbytes" {
                assert!(!t.contains(&"technique.bitsandbytes".to_string()), "method={method} leaked bnb");
            }
        }

        // SSM & RWKV & GGUF _exps MoE
        let ssm = MockSource {
            cfg: obj! { "model_type" => "mamba2", "ssm_state_size" => 128 },
            meta: Json::object(),
            infos: vec![tensor("backbone.layers.0.mixer.A_log", vec![64], "float32")],
        };
        assert!(tech_ids(&ssm).contains(&"technique.ssm".to_string()));

        let rwkv = MockSource {
            cfg: obj! { "model_type" => "rwkv6" },
            meta: Json::object(),
            infos: vec![tensor("blocks.0.att.time_decay", vec![64], "float32")],
        };
        assert!(tech_ids(&rwkv).contains(&"technique.rwkv".to_string()));

        let gguf_moe = MockSource {
            cfg: Json::object(),
            meta: Json::object(),
            infos: vec![tensor("blk.0.ffn_gate_exps.weight", vec![8, 64, 64], "Q4_K")],
        };
        assert!(tech_ids(&gguf_moe).contains(&"technique.moe".to_string()));
    }

    #[test]
    fn encoders_without_lm_head_not_marked_tied_and_diffusers_classified_accurately() {
        let bert_encoder = MockSource {
            cfg: obj! {
                "model_type" => "bert",
                "architectures" => vec!["BertModel"],
                "vocab_size" => 30522,
                "tie_word_embeddings" => true,
            },
            meta: Json::object(),
            infos: vec![tensor("embeddings.word_embeddings.weight", vec![30522, 768], "float32")],
        };
        assert!(!tech_ids(&bert_encoder).contains(&"technique.tied_embeddings".to_string()));

        let bert_mlm = MockSource {
            cfg: obj! {
                "model_type" => "bert",
                "architectures" => vec!["BertForMaskedLM"],
                "vocab_size" => 30522,
                "tie_word_embeddings" => true,
            },
            meta: Json::object(),
            infos: vec![tensor("bert.embeddings.word_embeddings.weight", vec![30522, 768], "float32")],
        };
        assert!(tech_ids(&bert_mlm).contains(&"technique.tied_embeddings".to_string()));

        for (pipe, expected) in [
            ("FluxPipeline", Some("architecture.flux")),
            ("StableDiffusion3Pipeline", Some("architecture.sd3")),
            ("WanPipeline", Some("architecture.video_diffusion")),
            ("StableDiffusionXLPipeline", Some("architecture.stable_diffusion")),
            ("PixArtAlphaPipeline", None),
        ] {
            let src = MockSource {
                cfg: obj! { "model_index" => obj! { "_class_name" => pipe } },
                meta: Json::object(),
                infos: vec![tensor("transformer/proj.weight", vec![16, 16], "bfloat16")],
            };
            let (fam, key) = family(&src);
            assert_eq!(fam.as_deref(), expected, "pipeline={pipe}");
            assert_eq!(key.as_deref(), Some(pipe));
        }
    }
}
