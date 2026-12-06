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
    let mut scopes = vec![config];
    for key in ["text_config", "vision_config"] {
        if let Some(scope @ Json::Object(_)) = config.get(key) {
            scopes.push(scope);
        }
    }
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
        context: find(&["max_position_embeddings", "n_positions", "n_ctx"], "context_length"),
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
    if let (Some(h), Some(kv)) = (dims.heads, dims.kv_heads) {
        if kv < h {
            let technique = if kv == 1 { "technique.mqa" } else { "technique.gqa" };
            add(technique, format!("{h} query heads share {kv} key/value head{}", if kv > 1 { "s" } else { "" }), config_basis);
        }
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
    if let Some(window) = config.get("sliding_window").filter(|v| !v.is_null() && v.as_bool() != Some(false) && v.as_i64() != Some(0)) {
        add("technique.sliding_window_attention", format!("sliding_window = {}", window.to_compact()), config_basis);
    }

    // Position
    let mut rope_keys: Vec<String> = config.as_object().unwrap_or(&[]).iter().map(|(k, _)| k.clone()).filter(|k| k.starts_with("rope_")).collect();
    rope_keys.extend(metadata.as_object().unwrap_or(&[]).iter().map(|(k, _)| k.clone()).filter(|k| k.contains(".rope.")));
    if !rope_keys.is_empty() || config.get("position_embedding_type").and_then(Json::as_str) == Some("rotary") {
        let base = config.get("rope_theta").filter(|v| !v.is_null()).and_then(Json::as_f64).or_else(|| {
            metadata.as_object().unwrap_or(&[]).iter().find(|(k, _)| k.ends_with(".rope.freq_base")).and_then(|(_, v)| v.as_f64())
        });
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
    let rms_config = config.as_object().unwrap_or(&[]).iter().any(|(k, _)| k.starts_with("rms_norm"))
        || metadata.as_object().unwrap_or(&[]).iter().any(|(k, _)| k.contains("rms_epsilon"));
    if rms_config {
        add("technique.rmsnorm", "rms_norm_eps is set".into(), config_basis);
    } else if !norms.is_empty() && with_bias.is_empty() && batch.is_none() {
        add("technique.rmsnorm", format!("{} norm layers have a gain and no bias", norms.len()), weights);
    } else if !with_bias.is_empty() && batch.is_none() {
        add("technique.layernorm", format!("{} norm layers have a gain and a bias", with_bias.len()), weights);
    }

    // Feed-forward
    let gated = any_name(&|n| contains_any(n, &["gate_proj", "ffn_gate"]));
    let activation = ["hidden_act", "activation_function", "hidden_activation", "act_fn"]
        .iter()
        .find_map(|k| config.get(k).and_then(Json::as_str))
        .unwrap_or("")
        .to_string();
    if let Some(g) = gated {
        add("technique.swiglu", format!("gate, up and down projections (tensor {g})"), weights);
    } else if activation.to_lowercase().contains("gelu") {
        add("technique.gelu", format!("activation \"{activation}\""), config_basis);
    }
    let experts = config.get("num_local_experts").or_else(|| config.get("num_experts")).and_then(Json::as_i64);
    let expert_tensor = any_name(&|n| n.contains(".experts."));
    if experts.is_some_and(|e| e > 1) || expert_tensor.is_some() {
        let (evidence, basis) = match experts {
            Some(e) if e > 0 => (format!("{e} experts per layer"), config_basis),
            _ => (format!("tensor {}", expert_tensor.unwrap_or("")), weights),
        };
        add("technique.moe", evidence, basis);
    }

    // Embeddings and tokens
    let has_embedding = any_name(&|n| contains_any(n, &["embed_tokens", "token_embd", "word_embeddings"]) || after_dot(n, "wte."));
    let has_head = any_name(&|n| n.ends_with("lm_head.weight") || n == "output.weight" || n.ends_with(".output.weight"));
    if config.get("tie_word_embeddings").and_then(Json::as_bool) == Some(true) {
        add("technique.tied_embeddings", "tie_word_embeddings is true".into(), config_basis);
    } else if has_embedding.is_some() && has_head.is_none() && dims.vocabulary.is_some() && config.get("tie_word_embeddings").is_none() {
        add("technique.tied_embeddings", "there is an embedding table but no separate output matrix".into(), weights);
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
    if let Some(q @ Json::Object(_)) = config.get("quantization_config") {
        let scheme = q.get("bnb_4bit_quant_type").and_then(Json::as_str).or_else(|| q.get("quant_method").and_then(Json::as_str));
        let evidence = scheme.map_or_else(|| "quantization_config is present".into(), |s| format!("quantization_config ({s})"));
        add("technique.bitsandbytes", evidence, config_basis);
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
    if ["Transformer2DModel", "Transformer3DModel", "DiT", "Flux", "SD3"].iter().any(|w| classes.contains(w)) {
        add("technique.diffusion_transformer", format!("class {}", classes.trim()), config_basis);
    }
    if classes.contains("AutoencoderKL") || any_name(&|n| n.starts_with("vae/") || n.contains("/vae/") || n.contains("quant_conv")).is_some() {
        add("technique.vae", "a VAE component".into(), if classes.contains("Autoencoder") { config_basis } else { weights });
    }
    if family == Some("architecture.stable_diffusion") {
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
    if index_class.is_some() || config.get("_class_name").and_then(Json::as_str).is_some_and(|c| c.contains("Diffusion")) {
        let class = index_class.or_else(|| config.get("_class_name").and_then(Json::as_str)).unwrap_or("");
        return (Some("architecture.stable_diffusion".into()), Some(class.to_string()));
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
