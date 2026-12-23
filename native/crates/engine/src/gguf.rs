//! Running llama.cpp (GGUF) files: the file is shown to the engine as a Hugging Face-style model.
//!
//! Tensor names are translated (`blk.3.attn_q.weight` -> `model.layers.3.self_attn.q_proj.weight`),
//! a config is built from the `{arch}.*` metadata, stacked expert tensors are offered as one matrix
//! per expert, and the conversion changes llama.cpp makes are undone (Gemma's `1 + w` norms).
//! Quantised blocks stay quantised: the engine decodes them a row at a time.

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::map::Mapped;
use modeldive_core::{obj, Error, Json, Result, Source, TensorInfo};

struct Entry {
    /// The tensor's name inside the GGUF file.
    inner: String,
    /// For one expert of a stacked tensor: (expert, elements per expert).
    slice: Option<(u64, u64)>,
    /// Gemma norms are stored as 1 + w.
    minus_one: bool,
}

pub struct GgufModel {
    inner: Box<dyn Source>,
    tensors: Vec<TensorInfo>,
    entries: HashMap<String, Entry>,
    config: Json,
}

/// llama.cpp architecture name -> transformers model_type.
fn model_type(arch: &str) -> &str {
    match arch {
        "gemma3" => "gemma3_text",
        "qwen2moe" => "qwen2_moe",
        "qwen3moe" => "qwen3_moe",
        "deepseek2" => "deepseek_v2",
        "deepseek3" => "deepseek_v3",
        "command-r" | "cohere2" => "cohere",
        "gptneox" => "gpt_neox",
        "mistral3" => "mistral",
        other => other,
    }
}

/// Architectures whose query/key rows llama.cpp reorders for its interleaved rotary layout.
fn interleaved_rope(arch: &str) -> bool {
    matches!(arch, "llama" | "mistral" | "mistral3" | "granite" | "granitemoe" | "mixtral" | "deci" | "minicpm" | "baichuan" | "orion" | "xverse" | "falcon" | "deepseek2" | "deepseek3")
}

fn layer_part(rest: &str, gemma_norms: bool) -> Option<String> {
    Some(
        match rest {
            "attn_norm.weight" => "input_layernorm.weight",
            "attn_norm.bias" => "input_layernorm.bias",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_output.bias" => "self_attn.o_proj.bias",
            "attn_qkv.weight" => "self_attn.qkv_proj.weight",
            "attn_qkv.bias" => "self_attn.qkv_proj.bias",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            // DeepSeek V2/V3 Multi-Head Latent Attention (MLA).
            "attn_q_a.weight" => "self_attn.q_a_proj.weight",
            "attn_q_a_norm.weight" => "self_attn.q_a_layernorm.weight",
            "attn_q_b.weight" => "self_attn.q_b_proj.weight",
            "attn_kv_a_mqa.weight" => "self_attn.kv_a_proj_with_mqa.weight",
            "attn_kv_a_norm.weight" => "self_attn.kv_a_layernorm.weight",
            "attn_kv_b.weight" => "self_attn.kv_b_proj.weight",
            "attn_sinks.weight" => "self_attn.sinks",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "ffn_norm.weight" if gemma_norms => "pre_feedforward_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "ffn_norm.bias" => "post_attention_layernorm.bias",
            "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_up.bias" => "mlp.up_proj.bias",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_down.bias" => "mlp.down_proj.bias",
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "exp_probs_b.bias" => "mlp.gate.e_score_correction_bias",
            "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
            "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
            "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
            "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
            // Mamba (v1), as llama.cpp's converter writes it.
            "ssm_in.weight" => "mixer.in_proj.weight",
            "ssm_conv1d.weight" => "mixer.conv1d.weight",
            "ssm_conv1d.bias" => "mixer.conv1d.bias",
            "ssm_x.weight" => "mixer.x_proj.weight",
            "ssm_dt.weight" => "mixer.dt_proj.weight",
            "ssm_dt.bias" => "mixer.dt_proj.bias",
            "ssm_a" => "mixer.A",
            "ssm_d" => "mixer.D",
            "ssm_out.weight" => "mixer.out_proj.weight",
            _ => return None,
        }
        .to_string(),
    )
}

impl GgufModel {
    pub fn wrap(inner: Box<dyn Source>) -> Result<GgufModel> {
        let meta = inner.metadata();
        let arch = meta.get("general.architecture").and_then(Json::as_str).unwrap_or("llama").to_string();
        let gemma = arch.starts_with("gemma");
        let key = |k: &str| meta.get(&format!("{arch}.{k}")).cloned();
        let int = |k: &str| {
            key(k).and_then(|v| match v {
                Json::Array(a) => a.iter().filter_map(Json::as_i64).max(),
                other => other.as_i64(),
            })
        };
        let num = |k: &str| key(k).and_then(|v| v.as_f64());

        let mut tensors = Vec::new();
        let mut entries = HashMap::new();
        // Stacked experts get one name each; the count comes from a shape, not from the data.
        const MAX_EXPERTS: u64 = 1 << 20;
        let mut stacked = 0u64;
        let mut add = |name: String, info: &TensorInfo, shape: Vec<u64>, slice: Option<(u64, u64)>, minus_one: bool| {
            let share = slice.map_or(1, |_| info.shape.first().copied().unwrap_or(1).max(1));
            let nbytes = info.nbytes / share;
            let mut t = TensorInfo::new(name.clone(), shape, info.dtype.clone(), nbytes);
            t.readable = info.readable;
            t.note = info.note.clone();
            tensors.push(t);
            entries.insert(name, Entry { inner: info.name.clone(), slice, minus_one });
        };
        for info in inner.tensors() {
            let n = info.name.as_str();
            let norm = gemma && n.ends_with("norm.weight");
            let top = match n {
                "token_embd.weight" => Some("model.embed_tokens.weight".to_string()),
                "output_norm.weight" => Some("model.norm.weight".to_string()),
                "output_norm.bias" => Some("model.norm.bias".to_string()),
                "output.weight" => Some("lm_head.weight".to_string()),
                "position_embd.weight" => Some("model.embed_positions.weight".to_string()),
                "rope_freqs.weight" => Some("model.rope_freqs.weight".to_string()),
                _ => None,
            };
            if let Some(name) = top {
                add(name, info, info.shape.clone(), None, norm);
                continue;
            }
            let Some(rest) = n.strip_prefix("blk.") else { continue };
            let Some((layer, part)) = rest.split_once('.') else { continue };
            let lead = format!("model.layers.{layer}.");
            if let Some(stem) = part.strip_suffix("_exps.weight") {
                // Stacked experts (experts × rows × cols): one matrix per expert.
                let proj = match stem {
                    "ffn_gate" => "gate_proj",
                    "ffn_up" => "up_proj",
                    "ffn_down" => "down_proj",
                    "ffn_gate_up" => "gate_up_proj",
                    _ => continue,
                };
                if info.shape.len() != 3 {
                    continue;
                }
                let (e, r, c) = (info.shape[0], info.shape[1], info.shape[2]);
                stacked = stacked.saturating_add(e);
                let per = r.checked_mul(c).filter(|p| p.checked_mul(e).is_some());
                let (Some(per), true) = (per, stacked <= MAX_EXPERTS) else {
                    modeldive_core::bail!("{n} has an impossible shape {:?}", info.shape);
                };
                for x in 0..e {
                    add(format!("{lead}mlp.experts.{x}.{proj}.weight"), info, vec![r, c], Some((x, per)), false);
                }
                continue;
            }
            if let Some(hf) = layer_part(part, gemma && arch != "gemma") {
                add(format!("{lead}{hf}"), info, info.shape.clone(), None, norm);
            }
        }

        let vocab = inner.info("token_embd.weight").ok().and_then(|i| i.shape.first().copied()).unwrap_or(0);
        let heads = int("attention.head_count").unwrap_or(1);
        let hidden = int("embedding_length").unwrap_or(0);
        let head_dim = int("attention.key_length").unwrap_or(hidden / heads.max(1));
        let layers = int("block_count").unwrap_or(0);
        let mut c = obj! {
            "model_type" => model_type(&arch),
            "hidden_size" => hidden,
            "num_hidden_layers" => layers,
            "num_attention_heads" => heads,
            "num_key_value_heads" => int("attention.head_count_kv").unwrap_or(heads),
            "head_dim" => head_dim,
            "intermediate_size" => int("feed_forward_length").unwrap_or(0),
            "vocab_size" => vocab,
            "max_position_embeddings" => int("context_length").unwrap_or(4096),
            "tie_word_embeddings" => inner.info("output.weight").is_err(),
        };
        if let Some(Json::Array(arr)) = key("attention.head_count_kv") {
            c.insert("modeldive_layer_kv_heads", Json::Array(arr));
        }
        if let Some(Json::Array(arr)) = key("feed_forward_length") {
            c.insert("modeldive_layer_ff_len", Json::Array(arr));
        }
        if let Some(e) = num("attention.layer_norm_rms_epsilon") {
            c.insert("rms_norm_eps", e);
        }
        if let Some(e) = num("attention.layer_norm_epsilon") {
            c.insert("layer_norm_eps", e);
        }
        if let Some(t) = num("rope.freq_base") {
            c.insert("rope_theta", t);
        }
        if let Some(d) = int("rope.dimension_count") {
            if head_dim > 0 && d != head_dim {
                c.insert("partial_rotary_factor", d as f64 / head_dim as f64);
            }
        }
        // DeepSeek MLA metadata.
        if let Some(rank) = int("attention.kv_lora_rank") {
            c.insert("kv_lora_rank", rank);
            let rope_dim = int("rope.dimension_count").unwrap_or(64);
            let key_len = int("attention.key_length_mla").or_else(|| int("attention.key_length")).unwrap_or(128 + rope_dim);
            c.insert("qk_rope_head_dim", rope_dim);
            c.insert("qk_nope_head_dim", key_len.saturating_sub(rope_dim).max(0));
            if let Some(v_len) = int("attention.value_length_mla").or_else(|| int("attention.value_length")) {
                c.insert("v_head_dim", v_len);
            }
            if let Some(q_rank) = int("attention.q_lora_rank") {
                c.insert("q_lora_rank", q_rank);
            }
        }
        if let Some(kind) = key("rope.scaling.type").and_then(|v| v.as_str().map(String::from)) {
            if kind != "none" {
                let mut s = obj! { "rope_type" => kind.as_str(), "type" => kind.as_str(), "factor" => num("rope.scaling.factor").unwrap_or(1.0) };
                if let Some(o) = int("rope.scaling.original_context_length") {
                    s.insert("original_max_position_embeddings", o);
                }
                if let Some(v) = num("rope.scaling.attn_factor").or_else(|| num("rope.scaling.yarn_attn_factor")) {
                    s.insert("attention_factor", v);
                }
                if let Some(v) = num("rope.scaling.yarn_beta_fast") {
                    s.insert("beta_fast", v);
                }
                if let Some(v) = num("rope.scaling.yarn_beta_slow") {
                    s.insert("beta_slow", v);
                }
                if let Some(v) = num("rope.scaling.yarn_log_multiplier") {
                    s.insert("mscale_all_dim", v);
                }
                if let Some(v) = num("rope.scaling.yarn_ext_factor") {
                    s.insert("extrapolation_factor", v);
                }
                c.insert("rope_scaling", s);
            }
        }
        if let Some(e) = int("expert_count") {
            c.insert("num_experts", e);
            c.insert("num_local_experts", e);
            c.insert("num_experts_per_tok", int("expert_used_count").unwrap_or(2));
            c.insert("norm_topk_prob", key("expert_weights_norm").and_then(|v| v.as_bool()).unwrap_or(true));
            if let Some(f) = int("expert_feed_forward_length") {
                c.insert("moe_intermediate_size", f);
            }
            if let Some(f) = int("expert_shared_feed_forward_length") {
                c.insert("shared_expert_intermediate_size", f);
            }
            if let Some(g) = int("expert_group_count") {
                c.insert("n_group", g);
            }
            if let Some(gk) = int("expert_group_used_count") {
                c.insert("topk_group", gk);
            }
            if let Some(sc) = num("expert_weights_scale") {
                c.insert("routed_scaling_factor", sc);
            }
            if let Some(gf) = int("expert_gating_func") {
                if gf == 2 {
                    c.insert("scoring_func", "sigmoid");
                } else if gf == 1 {
                    c.insert("scoring_func", "softmax");
                }
            }
        }
        if let Some(w) = int("attention.sliding_window") {
            c.insert("sliding_window", w);
            // llama.cpp fixes the local/global pattern per architecture.
            let every = match arch.as_str() {
                "gemma2" => Some(2),
                "gemma3" => Some(6),
                _ => None,
            };
            if let Some(every) = every {
                // No more layers than tensors: block_count is only a number in the header.
                let types: Vec<Json> = (0..layers.min(inner.tensors().len() as i64)).map(|i| Json::from(if (i + 1) % every == 0 { "full_attention" } else { "sliding_attention" })).collect();
                c.insert("layer_types", Json::Array(types));
                c.insert("rope_local_base_freq", 10000.0);
                if arch == "gemma3" {
                    let global = num("rope.freq_base").unwrap_or(1_000_000.0);
                    c.insert("rope_parameters", obj! {
                        "full_attention" => obj! { "rope_theta" => global, "rope_type" => "default" },
                        "sliding_attention" => obj! { "rope_theta" => 10000.0, "rope_type" => "default" },
                    });
                }
            }
        }
        if let Some(s) = num("attn_logit_softcapping") {
            c.insert("attn_logit_softcapping", s);
        }
        if let Some(s) = num("final_logit_softcapping") {
            c.insert("final_logit_softcapping", s);
        }
        if interleaved_rope(&arch) {
            c.insert("modeldive_interleaved_rope", true);
        }
        if gemma {
            c.insert("hidden_act", "gelu_pytorch_tanh");
            c.insert("hidden_activation", "gelu_pytorch_tanh");
        }
        if gemma {
            // llama.cpp keeps 1/sqrt(query_pre_attn_scalar) as attention.scale when it differs from the head size.
            let scalar = num("attention.scale").map(|s| 1.0 / (s * s)).unwrap_or(head_dim as f64);
            c.insert("query_pre_attn_scalar", scalar);
        }
        if arch.starts_with("granite") {
            for (from, to) in [("embedding_scale", "embedding_multiplier"), ("residual_scale", "residual_multiplier"), ("attention.scale", "attention_multiplier"), ("logit_scale", "logits_scaling")] {
                if let Some(v) = num(from) {
                    c.insert(to, v);
                }
            }
        }
        Ok(GgufModel { inner, tensors, entries, config: c })
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))
    }

    fn sub(m: Mapped, info: &TensorInfo, slice: Option<(u64, u64)>) -> Option<Mapped> {
        let Some((x, per)) = slice else { return Some(m) };
        let bytes = usize::try_from(m.len as u128 * per as u128 / info.numel().max(1) as u128).ok()?;
        let offset = usize::try_from(x).ok()?.checked_mul(bytes)?;
        if offset.checked_add(bytes)? > m.len {
            return None;
        }
        Some(Mapped { offset: m.offset + offset, len: bytes, mapping: m.mapping })
    }
}

impl Source for GgufModel {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn metadata(&self) -> Json {
        self.inner.metadata()
    }
    fn config(&self) -> Json {
        self.config.clone()
    }
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.inner.embedded_tokens()
    }
    fn tokenizer_entries(&self) -> Option<Json> {
        self.inner.tokenizer_entries()
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        let base = e.slice.map_or(0, |(x, per)| x * per);
        let mut v = self.inner.read_range(&e.inner, base + start, count)?;
        if e.minus_one {
            v.iter_mut().for_each(|x| *x -= 1.0);
        }
        Ok(v)
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        let base = e.slice.map_or(0, |(x, per)| x * per);
        self.inner.read_bytes(&e.inner, base + start, count)
    }
    fn mapped(&self, name: &str) -> Option<Mapped> {
        let e = self.entries.get(name)?;
        if e.minus_one {
            return None;
        }
        let info = self.inner.info(&e.inner).ok()?;
        GgufModel::sub(self.inner.mapped(&e.inner)?, info, e.slice)
    }
    fn quantized(&self, name: &str) -> Option<(u32, Mapped)> {
        let e = self.entries.get(name)?;
        let info = self.inner.info(&e.inner).ok()?;
        let (t, m) = self.inner.quantized(&e.inner)?;
        Some((t, GgufModel::sub(m, info, e.slice)?))
    }
}

/// Open a model for running: GGUF files are translated, everything else is used as it is.
pub fn open(path: &Path) -> Result<Box<dyn Source>> {
    let source = modeldive_core::open(path)?;
    if source.format() == "gguf" {
        return Ok(Box::new(GgufModel::wrap(source)?));
    }
    Ok(source)
}

const LLAMA3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const JAIS2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1}";
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT2_PATTERN: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const GPT4O_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN_NUM3_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DEEPSEEK3_MAIN: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[ \t\p{N}\p{M}]?[\p{L}\p{M}]+| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;
const SPARK25_MAIN: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[ \t\p{N}\p{M}]?[\p{L}\p{M}]+| ?[^\s\p{L}\p{M}\p{N}]+|[\r\n]|\s+(?!\S)|\s+"##;
const FLINT_MAIN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const YOUTU_MAIN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const BLOOM_PATTERN: &str = r" ?[^(\s|.,!?…。，、।۔،)]+";
const BAILINGMOE_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
const SEED_CODER_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+";
const UFAKZEKA_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const EXAONE_MOE_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";
const MINICPM5_MAIN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const K2_HORIZON_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const ZONOS3_PATTERN: &str = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)";
const KIMI_K2_MAIN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

struct PreSpec {
    patterns: &'static [&'static str],
    byte_encode: bool,
    escape_whitespaces: bool,
}

fn pre_spec(pre: &str) -> Option<PreSpec> {
    let (group, _) = PRE_TOKENIZERS.iter().find(|(_, names)| names.contains(&pre))?;
    let bpe = |patterns: &'static [&'static str]| PreSpec { patterns, byte_encode: true, escape_whitespaces: false };
    Some(match *group {
        "llama3" => bpe(&[LLAMA3_PATTERN]),
        "jais2" => bpe(&[JAIS2_PATTERN]),
        "qwen2" => bpe(&[QWEN2_PATTERN]),
        "qwen35" => bpe(&[QWEN35_PATTERN]),
        "gpt2" => bpe(&[GPT2_PATTERN]),
        "starcoder" => bpe(&[r"\p{N}", GPT2_PATTERN]),
        "default" => bpe(&[r"[^\s\p{L}\p{M}\p{N}]+", GPT2_PATTERN, r"\p{N}+", r"[0-9][0-9][0-9]"]),
        "falcon" => bpe(&[r"[^\s\p{L}\p{M}\p{N}]+", GPT2_PATTERN, r"[0-9][0-9][0-9]"]),
        "gpt4o" => bpe(&[GPT4O_PATTERN]),
        "tekken" => bpe(&[TEKKEN_PATTERN]),
        "tekken-num3" => bpe(&[TEKKEN_NUM3_PATTERN]),
        "tiny-aya" => bpe(&[r"\d{1,3}(?=(?:\d{3})*(?!\d))", GPT4O_PATTERN]),
        "deepseek-llm" => bpe(&[
            r"[\r\n]",
            r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
            r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
            r"\s+$",
            r"[一-龥ࠀ-一가-퟿]+",
            r"\p{N}+",
        ]),
        "deepseek-coder" => bpe(&[r"[\r\n]", r"\s?\p{L}+", r"\s?[^\s\p{L}\p{M}\p{N}]+", r"[一-龥ࠀ-一가-퟿]+", r"\p{N}"]),
        "deepseek-v3" => bpe(&[r"\p{N}{1,3}", r"[一-龥぀-ゟ゠-ヿ]+", DEEPSEEK3_MAIN]),
        "spark2_5" => bpe(&[r"\p{N}{1,3}", r"[一-龥぀-ゟ゠-ヿ]+", SPARK25_MAIN, r"\p{N}"]),
        "flint" => bpe(&[r"\p{N}{1,3}", r"[一-龥぀-ゟ゠-ヿ]+", FLINT_MAIN]),
        "youtu" => bpe(&[r"[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+", YOUTU_MAIN]),
        "bloom" => bpe(&[BLOOM_PATTERN]),
        "viking" => bpe(&[BLOOM_PATTERN, r"\p{N}"]),
        "chameleon" => bpe(&[concat!(
            r"<sentinel:[0-9]+>",
            r"|(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z",
            r"|([\t\n]|    |  )",
            r"|\p{N}",
            r"|[^\s\p{L}\p{M}\p{N}]",
            r"|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
        )]),
        "bailingmoe" => bpe(&[BAILINGMOE_PATTERN]),
        "seed-coder" => bpe(&[SEED_CODER_PATTERN]),
        "ufakzeka" => bpe(&[UFAKZEKA_PATTERN]),
        "kimi-k2" => bpe(&[r"[一-鿿㐀-䶿]+", r"\p{N}{1,3}", KIMI_K2_MAIN]),
        "superbpe" => bpe(&[r"\p{N}+", r"\d{1,3}(?=(?:\d{3})*(?!\d))"]),
        "afmoe" => bpe(&[
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
            r"[一-鿿㐀-䶿豈-﫿぀-ゟ゠-ヿ･-ﾟ⼀-⿟เ-๿຀-໿ក-៿က-႟ꩠ-ꩿꧠ-꧿가-힯ᄀ-ᇿ]+",
            DEEPSEEK3_MAIN,
        ]),
        "laguna" => bpe(&[r"[^\n]+|[\n]+", QWEN2_PATTERN]),
        "exaone-moe" => bpe(&[EXAONE_MOE_PATTERN]),
        "minicpm5" => bpe(&[r"\p{N}{1,3}", MINICPM5_MAIN]),
        "k2-horizon" => bpe(&[K2_HORIZON_PATTERN]),
        "zonos3" => bpe(&[ZONOS3_PATTERN]),
        "spm-bpe" => PreSpec { patterns: &[r"[^\n]+|[\n]+"], byte_encode: false, escape_whitespaces: true },
        "whitespace" => PreSpec { patterns: &[r"\S+"], byte_encode: false, escape_whitespaces: false },
        "soprano" => PreSpec { patterns: &[r"\p{N}", r"\s+|[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]+"], byte_encode: false, escape_whitespaces: false },
        _ => bpe(&[LLAMA3_PATTERN]),
    })
}

fn pre_ignores_merges(pre: &str) -> bool {
    matches!(
        pre,
        "llama3"
            | "llama-v3"
            | "llama-bpe"
            | "falcon3"
            | "falcon-h1"
            | "midm-2.0"
            | "jina-v5-nano"
            | "lfm2"
            | "minicpm5"
            | "youtu"
            | "glm4"
            | "glm5"
            | "tekken"
            | "pixtral"
            | "tekken-num3"
            | "inkling2"
            | "granite-embed-multi-97m"
            | "nemotron-3.5-embed"
    )
}

/// The tokenizer a model comes with: the one inside a GGUF file, or tokenizer.json beside the weights.
pub fn tokenizer(source: &dyn Source) -> Result<crate::Tokenizer> {
    let Some(t) = source.tokenizer_entries() else { return crate::Tokenizer::open(&source.folder()) };
    let strs = |k: &str| -> Vec<String> { t.get(k).and_then(Json::as_array).map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default() };
    let tokens = strs("tokenizer.ggml.tokens");
    if tokens.is_empty() {
        return crate::Tokenizer::open(&source.folder());
    }
    let types: Vec<i64> = t.get("tokenizer.ggml.token_type").and_then(Json::as_array).map(|a| a.iter().map(|x| x.as_i64().unwrap_or(1)).collect()).unwrap_or_default();
    let scores: Vec<f64> = t.get("tokenizer.ggml.scores").and_then(Json::as_array).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default();
    let kind = t.get("tokenizer.ggml.model").and_then(Json::as_str).unwrap_or("gpt2").to_string();
    let pre = t.get("tokenizer.ggml.pre").and_then(Json::as_str).unwrap_or(if kind == "gemma4" { "gemma4" } else { "default" }).to_string();
    let id = |k: &str| t.get(k).and_then(Json::as_i64);
    let flag = |k: &str| t.get(k).and_then(Json::as_bool);
    let spm = kind == "llama";

    let vocab = Json::Object(tokens.iter().enumerate().map(|(i, s)| (s.clone(), Json::from(i as i64))).collect());
    let mut merges: Vec<Json> = strs("tokenizer.ggml.merges").into_iter().map(Json::from).collect();
    if spm && merges.is_empty() {
        // SentencePiece merges the adjacent pair whose joined piece scores highest: the same as BPE
        // with pairs ranked by the score of what they make.
        let index: HashMap<&str, usize> = tokens.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        let mut pairs: Vec<(f64, String)> = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            if types.get(i).copied().unwrap_or(1) != 1 {
                continue;
            }
            let bounds: Vec<usize> = tok.char_indices().map(|(b, _)| b).skip(1).collect();
            for b in bounds {
                let (l, r) = tok.split_at(b);
                if index.contains_key(l) && index.contains_key(r) {
                    pairs.push((scores.get(i).copied().unwrap_or(0.0), format!("{l} {r}")));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        merges = pairs.into_iter().map(|(_, m)| Json::from(m)).collect();
    }
    let added: Vec<Json> = tokens
        .iter()
        .enumerate()
        .filter(|(i, _)| matches!(types.get(*i), Some(3) | Some(4)))
        .map(|(i, s)| obj! { "id" => i as i64, "content" => s.as_str(), "special" => types[i] == 3, "lstrip" => false, "rstrip" => false, "normalized" => false, "single_word" => false })
        .collect();
    let unk = id("tokenizer.ggml.unknown_token_id").and_then(|i| tokens.get(i as usize)).cloned();
    let spec = pre_spec(&pre).unwrap_or(PreSpec { patterns: &[LLAMA3_PATTERN], byte_encode: true, escape_whitespaces: false });
    let mut model = obj! { "type" => "BPE", "vocab" => vocab, "merges" => Json::Array(merges), "byte_fallback" => spm || spec.escape_whitespaces, "ignore_merges" => pre.starts_with("llama") || pre_ignores_merges(&pre) };
    if let Some(u) = unk {
        model.insert("unk_token", u);
    }
    let mut data = obj! { "model" => model, "added_tokens" => Json::Array(added) };
    if spm {
        let mut norms = Vec::new();
        if flag("tokenizer.ggml.add_space_prefix").unwrap_or(true) {
            norms.push(obj! { "type" => "Prepend", "prepend" => "▁" });
        }
        norms.push(obj! { "type" => "Replace", "pattern" => obj! { "String" => " " }, "content" => "▁" });
        data.insert("normalizer", obj! { "type" => "Sequence", "normalizers" => Json::Array(norms) });
        let mut decs = vec![obj! { "type" => "Replace", "pattern" => obj! { "String" => "▁" }, "content" => " " }, obj! { "type" => "ByteFallback" }, obj! { "type" => "Fuse" }];
        if flag("tokenizer.ggml.add_space_prefix").unwrap_or(true) {
            decs.push(obj! { "type" => "Strip", "content" => " ", "start" => 1, "stop" => 0 });
        }
        data.insert("decoder", obj! { "type" => "Sequence", "decoders" => Json::Array(decs) });
    } else {
        if spec.escape_whitespaces {
            let mut norms = Vec::new();
            if flag("tokenizer.ggml.add_space_prefix").unwrap_or(false) {
                norms.push(obj! { "type" => "Prepend", "prepend" => "▁" });
            }
            norms.push(obj! { "type" => "Replace", "pattern" => obj! { "String" => " " }, "content" => "▁" });
            data.insert("normalizer", obj! { "type" => "Sequence", "normalizers" => Json::Array(norms) });
        }
        let mut pts: Vec<Json> = spec
            .patterns
            .iter()
            .map(|&pat| obj! { "type" => "Split", "pattern" => obj! { "Regex" => pat }, "behavior" => "Isolated", "invert" => false })
            .collect();
        if spec.byte_encode {
            pts.push(obj! { "type" => "ByteLevel", "add_prefix_space" => false, "use_regex" => false });
            data.insert("decoder", obj! { "type" => "ByteLevel" });
        } else if spec.escape_whitespaces {
            data.insert(
                "decoder",
                obj! { "type" => "Sequence", "decoders" => Json::Array(vec![
                    obj! { "type" => "Replace", "pattern" => obj! { "String" => "▁" }, "content" => " " },
                    obj! { "type" => "ByteFallback" },
                    obj! { "type" => "Fuse" },
                ]) },
            );
        } else {
            data.insert("decoder", obj! { "type" => "Fuse" });
        }
        data.insert("pre_tokenizer", obj! { "type" => "Sequence", "pretokenizers" => Json::Array(pts) });
    }
    let mut model_config = Json::object();
    let adds = flag("tokenizer.ggml.add_bos_token").unwrap_or(spm);
    model_config.insert("add_bos_token", adds);
    if let Some(b) = id("tokenizer.ggml.bos_token_id") {
        model_config.insert("bos_token_id", b);
    }
    if let Some(e) = id("tokenizer.ggml.eos_token_id") {
        model_config.insert("eos_token_id", e);
    }
    crate::Tokenizer::from_json(&data, &Json::object(), &model_config)
}

/// `tokenizer.ggml.pre` values with their own split pattern (the upstream tracker compares this
/// list with llama.cpp's).
pub const PRE_TOKENIZERS: &[(&str, &[&str])] = &[
    ("llama3", &["llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", "lfm2", "dbrx", "smaug-bpe", "chatglm-bpe", "glm4", "glm5"]),
    ("jais2", &["jais-2"]),
    ("qwen2", &["qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge", "stablelm2", "megrez", "hunyuan", "grok-2", "solar-open"]),
    ("qwen35", &["qwen35"]),
    ("gpt2", &["gpt-2", "gpt2", "phi-2", "mpt", "olmo", "jais", "trillion", "granite-docling", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0", "mellum", "modern-bert", "jina-v1-en", "jina-v2-code", "roberta-bpe", "exaone4"]),
    ("starcoder", &["starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", "mellum2"]),
    ("default", &["default"]),
    ("falcon", &["falcon"]),
    ("gpt4o", &["gpt-4o", "llama4", "kanana2", "talkie", "inkling2", "granite-embed-multi-97m", "minimax-m2"]),
    ("tekken", &["tekken", "pixtral", "nemotron-3.5-embed"]),
    ("tekken-num3", &["tekken-num3"]),
    ("tiny-aya", &["tiny_aya", "cohere2moe"]),
    ("deepseek-llm", &["deepseek-llm"]),
    ("deepseek-coder", &["deepseek-coder"]),
    ("deepseek-v3", &["deepseek-v3", "hunyuan-dense", "joyai-llm", "hy_v4"]),
    ("spark2_5", &["spark2_5"]),
    ("flint", &["flint"]),
    ("youtu", &["youtu"]),
    ("bloom", &["bloom", "poro-chat", "gpt3-finnish"]),
    ("viking", &["viking"]),
    ("chameleon", &["chameleon"]),
    ("bailingmoe", &["bailingmoe", "bailingmoe2", "llada-moe"]),
    ("seed-coder", &["seed-coder"]),
    ("ufakzeka", &["ufakzeka"]),
    ("kimi-k2", &["kimi-k2"]),
    ("superbpe", &["superbpe"]),
    ("afmoe", &["afmoe"]),
    ("laguna", &["laguna"]),
    ("exaone-moe", &["exaone-moe"]),
    ("minicpm5", &["minicpm5"]),
    ("k2-horizon", &["k2-horizon"]),
    ("zonos3", &["zonos3"]),
    ("spm-bpe", &["gemma4", "granite-embed-multi-311m", "mmbert", "sarvam-moe", "domyn-small"]),
    ("whitespace", &["whitespace"]),
    ("soprano", &["soprano"]),
];

/// Split `text` using the pre-tokenizer pattern pipeline of `pre` (exposed for tests and tooling).
pub fn pre_tokenize_split(pre: &str, text: &str) -> Result<Vec<String>> {
    let spec = pre_spec(pre).ok_or_else(|| Error::new(format!("Unknown GGUF pre-tokenizer {pre:?}")))?;
    let mut pieces = vec![if spec.escape_whitespaces { text.replace(' ', "▁") } else { text.to_string() }];
    for &pat in spec.patterns {
        let re = crate::regex::Regex::new(pat).map_err(|e| Error::new(format!("pre-tokenizer {pre:?} regex {pat:?}: {e}")))?;
        let mut next = Vec::new();
        for p in pieces {
            let chars: Vec<char> = p.chars().collect();
            let matches = re.find_iter(&chars);
            let mut at = 0usize;
            for (a, b) in matches {
                if a > at {
                    next.push(chars[at..a].iter().collect());
                }
                if b > a {
                    next.push(chars[a..b].iter().collect());
                }
                at = b;
            }
            if at < chars.len() {
                next.push(chars[at..].iter().collect());
            }
        }
        pieces = next;
    }
    Ok(pieces)
}

/// The chat template a model carries, if any (GGUF metadata or tokenizer_config.json).
pub fn chat_template(source: &dyn Source) -> Option<String> {
    if let Some(t) = source.tokenizer_entries().and_then(|t| t.get("tokenizer.chat_template").and_then(Json::as_str).map(String::from)) {
        return Some(t);
    }
    let folder = source.folder();
    if let Ok(t) = std::fs::read_to_string(folder.join("chat_template.jinja")) {
        return Some(t);
    }
    let cfg = std::fs::read_to_string(folder.join("tokenizer_config.json")).ok().and_then(|t| Json::parse(&t).ok())?;
    cfg.get("chat_template").and_then(Json::as_str).map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_pre_tokenizers_compile_and_split() {
        let sample = "Hello world's 123456! 你好\n  foo_bar";
        let mut seen = std::collections::HashSet::new();
        for (group, names) in PRE_TOKENIZERS {
            assert!(!names.is_empty(), "empty group {group}");
            for &name in *names {
                assert!(seen.insert(name), "duplicate pre-tokenizer {name}");
                let parts = pre_tokenize_split(name, sample).unwrap_or_else(|e| panic!("pre-tokenizer {name} ({group}) failed: {e}"));
                assert!(!parts.is_empty(), "{name}: empty split");
                if *group != "spm-bpe" && *group != "whitespace" {
                    assert_eq!(parts.concat(), sample, "{name} ({group}) did not preserve text");
                }
            }
        }
        assert!(seen.len() >= 101, "expected >= 101 pre-tokenizers, got {}", seen.len());
    }

    #[test]
    fn pre_tokenizer_class_behaviors() {
        // Llama3 groups digits 1-3 left-to-right; Qwen2 splits individual digits.
        assert_eq!(pre_tokenize_split("llama3", "12345").unwrap(), vec!["123", "45"]);
        assert_eq!(pre_tokenize_split("qwen2", "12345").unwrap(), vec!["1", "2", "3", "4", "5"]);
        // Tekken-num3 and TinyAya group digits right-to-left in threes (12345 -> 12, 345).
        assert_eq!(pre_tokenize_split("tekken-num3", "12345").unwrap(), vec!["12", "345"]);
        assert_eq!(pre_tokenize_split("tiny_aya", "12345").unwrap(), vec!["12", "345"]);
        assert_eq!(pre_tokenize_split("afmoe", "12345").unwrap(), vec!["12", "345"]);
        // Starcoder / Command-R / SmolLM isolate individual digits before GPT-2.
        assert_eq!(pre_tokenize_split("command-r", "a12b").unwrap(), vec!["a", "1", "2", "b"]);
        // DeepSeek-v3 isolates CJK runs and 1-3 digit runs.
        assert_eq!(pre_tokenize_split("deepseek-v3", "abc你好1234").unwrap(), vec!["abc", "你好", "123", "4"]);
        // Gemma4 / Sarvam-MoE use SPM-style BPE (space -> ▁, split on newlines only).
        assert_eq!(pre_tokenize_split("gemma4", "hi there\nnext").unwrap(), vec!["hi▁there", "\n", "next"]);
        // Whitespace pre-tokenizer keeps non-whitespace runs.
        let ws = pre_tokenize_split("whitespace", "foo  bar\tbaz").unwrap();
        assert!(ws.contains(&"foo".to_string()) && ws.contains(&"bar".to_string()) && ws.contains(&"baz".to_string()));
        // UfakZeka (Turkish) omits English contractions so 'te stays intact (unlike Llama3's 't + e).
        assert_eq!(pre_tokenize_split("ufakzeka", "Ali'te").unwrap(), vec!["Ali", "'te"]);
        assert_eq!(pre_tokenize_split("llama3", "Ali'te").unwrap(), vec!["Ali", "'t", "e"]);
        // GPT-4o splits CamelCase differently from Llama3.
        assert_eq!(pre_tokenize_split("gpt-4o", "HelloWorld").unwrap(), vec!["Hello", "World"]);
        assert_eq!(pre_tokenize_split("llama3", "HelloWorld").unwrap(), vec!["HelloWorld"]);
        // Chameleon isolates sentinel and IMGIMG tokens.
        assert_eq!(pre_tokenize_split("chameleon", "<sentinel:0>IMGIMGABZ").unwrap(), vec!["<sentinel:0>", "IMGIMGABZ"]);
    }
}
