//! GGUF embedding files in llama.cpp's `bert`, `nomic-bert` and `jina-bert-v2` layouts (what `convert_hf_to_gguf.py` writes for
//! BERT / MiniLM / BGE / E5 sentence encoders, F32/F16 or block-quantised): the tensors are
//! presented under their Hugging Face names, the hyper-parameters as a `config.json`, and the
//! WordPiece vocabulary stored in the metadata (llama.cpp marks word starts with `▁` instead of
//! continuations with `##`) as a tokenizer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Error, Json, Result, Source, TensorInfo};

use crate::enc_tok::EncoderTokenizer;

/// A source whose tensors carry other names.
pub struct Renamed {
    inner: Box<dyn Source>,
    infos: Vec<TensorInfo>,
    to_inner: HashMap<String, String>,
    config: Json,
}

impl Renamed {
    fn inner_name<'a>(&'a self, name: &'a str) -> &'a str {
        self.to_inner.get(name).map_or(name, String::as_str)
    }
}

impl Source for Renamed {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }
    fn metadata(&self) -> Json {
        self.inner.metadata()
    }
    fn config(&self) -> Json {
        self.config.clone()
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        self.inner.read_range(self.inner_name(name), start, count)
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        self.inner.read_bytes(self.inner_name(name), start, count)
    }
    fn mapped(&self, name: &str) -> Option<modeldive_core::map::Mapped> {
        self.inner.mapped(self.inner_name(name))
    }
    fn quantized(&self, name: &str) -> Option<(u32, modeldive_core::map::Mapped)> {
        self.inner.quantized(self.inner_name(name))
    }
    fn folder(&self) -> PathBuf {
        self.inner.folder()
    }
}

const LAYER: &[(&str, &str)] = &[
    ("attn_q", "attention.self.query"),
    ("attn_k", "attention.self.key"),
    ("attn_v", "attention.self.value"),
    ("attn_output", "attention.output.dense"),
    ("attn_output_norm", "attention.output.LayerNorm"),
    ("ffn_up", "intermediate.dense"),
    ("ffn_down", "output.dense"),
    ("layer_output_norm", "output.LayerNorm"),
];

const TOP: &[(&str, &str)] = &[
    ("token_embd", "embeddings.word_embeddings"),
    ("position_embd", "embeddings.position_embeddings"),
    ("token_types", "embeddings.token_type_embeddings"),
    ("token_embd_norm", "embeddings.LayerNorm"),
];

/// llama.cpp's `nomic-bert` names (NomicBERT's own: fc11 is up, fc12 the SiLU gate).
const NOMIC_LAYER: &[(&str, &str)] = &[
    ("attn_qkv", "attn.Wqkv"),
    ("attn_output", "attn.out_proj"),
    ("attn_output_norm", "norm1"),
    ("ffn_up", "mlp.fc11"),
    ("ffn_gate", "mlp.fc12"),
    ("ffn_down", "mlp.fc2"),
    ("layer_output_norm", "norm2"),
];

/// llama.cpp's `jina-bert-v2` names (`gated_layers` split: `_w` the gated half, `_v` the other).
const JINA_LAYER: &[(&str, &str)] = &[
    ("attn_q", "attention.self.query"),
    ("attn_k", "attention.self.key"),
    ("attn_v", "attention.self.value"),
    ("attn_q_norm", "attention.self.layer_norm_q"),
    ("attn_k_norm", "attention.self.layer_norm_k"),
    ("attn_output", "attention.output.dense"),
    ("attn_output_norm", "attention.output.LayerNorm"),
    ("ffn_gate", "mlp.gated_layers_w"),
    ("ffn_up", "mlp.gated_layers_v"),
    ("ffn_down", "mlp.wo"),
    ("layer_output_norm", "mlp.layernorm"),
];

fn hf_name(arch: &str, gguf: &str) -> Option<String> {
    let (base, suffix) = gguf.rsplit_once('.')?;
    let nomic = arch == "nomic-bert";
    if let Some(rest) = base.strip_prefix("blk.") {
        let (l, part) = rest.split_once('.')?;
        let table = match arch {
            "nomic-bert" => NOMIC_LAYER,
            "jina-bert-v2" => JINA_LAYER,
            _ => LAYER,
        };
        let to = table.iter().find(|(g, _)| *g == part)?.1;
        return Some(if nomic { format!("encoder.layers.{l}.{to}.{suffix}") } else { format!("encoder.layer.{l}.{to}.{suffix}") });
    }
    if nomic && base == "token_embd_norm" {
        return Some(format!("emb_ln.{suffix}"));
    }
    TOP.iter().find(|(g, _)| *g == base).map(|(_, h)| format!("{h}.{suffix}"))
}

/// Whether a GGUF file holds a BERT-style encoder this runner reads.
pub fn is_encoder_gguf(path: &Path) -> Option<String> {
    if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
        return None;
    }
    let source = modeldive_core::open(path).ok()?;
    let arch = source.metadata().get("general.architecture").and_then(Json::as_str)?.to_string();
    matches!(arch.as_str(), "bert" | "nomic-bert" | "jina-bert-v2" | "nomic-bert-moe").then_some(arch)
}

/// The source (renamed), its config, and its tokenizer.
pub fn open(path: &Path) -> Result<(Box<dyn Source>, EncoderTokenizer)> {
    let inner = modeldive_core::open(path)?;
    let meta = inner.metadata();
    let arch = meta.get("general.architecture").and_then(Json::as_str).unwrap_or("").to_string();
    if !matches!(arch.as_str(), "bert" | "nomic-bert" | "jina-bert-v2") {
        bail!("GGUF encoders in the {arch:?} layout are not supported yet; llama.cpp's \"bert\", \"nomic-bert\" and \"jina-bert-v2\" layouts are");
    }
    let key = |k: &str| meta.get(&format!("{arch}.{k}")).cloned().unwrap_or(Json::Null);
    let int = |k: &str| key(k).as_i64();
    let hidden = int("embedding_length").ok_or_else(|| Error::new("The GGUF file has no embedding length"))?;
    let pooling = match int("pooling_type") {
        Some(2) => "cls",
        Some(3) => "last",
        _ => "mean",
    };
    let mut infos = Vec::new();
    let mut to_inner = HashMap::new();
    for t in inner.tensors() {
        if let Some(h) = hf_name(&arch, &t.name) {
            to_inner.insert(h.clone(), t.name.clone());
            infos.push(TensorInfo { name: h, ..t.clone() });
        }
    }
    let heads = int("attention.head_count").unwrap_or(12);
    let layers = int("block_count").unwrap_or(12);
    let eps = key("attention.layer_norm_epsilon").as_f64().unwrap_or(1e-12);
    let context = int("context_length").unwrap_or(512);
    let config = if arch == "nomic-bert" {
        obj! {
            "model_type" => "nomic_bert",
            "n_embd" => hidden,
            "n_head" => heads,
            "n_layer" => layers,
            "n_inner" => int("feed_forward_length").unwrap_or(4 * hidden),
            "layer_norm_epsilon" => eps,
            "rotary_emb_fraction" => 1.0,
            "rotary_emb_base" => key("rope.freq_base").as_f64().unwrap_or(1000.0),
            "activation_function" => "swiglu",
            "max_trained_positions" => context,
            "gguf_pooling" => pooling
        }
    } else if arch == "jina-bert-v2" {
        obj! {
            "model_type" => "bert",
            "position_embedding_type" => "alibi",
            "feed_forward_type" => "geglu",
            "hidden_size" => hidden,
            "num_attention_heads" => heads,
            "num_hidden_layers" => layers,
            "intermediate_size" => int("feed_forward_length").unwrap_or(4 * hidden),
            "max_position_embeddings" => context,
            "layer_norm_eps" => eps,
            "hidden_act" => "gelu",
            "gguf_pooling" => pooling
        }
    } else {
        obj! {
        "model_type" => "bert",
        "hidden_size" => hidden,
        "num_attention_heads" => int("attention.head_count").unwrap_or(12),
        "num_hidden_layers" => int("block_count").unwrap_or(12),
        "intermediate_size" => int("feed_forward_length").unwrap_or(4 * hidden),
        "max_position_embeddings" => int("context_length").unwrap_or(512),
        "layer_norm_eps" => key("attention.layer_norm_epsilon").as_f64().unwrap_or(1e-12),
        "hidden_act" => "gelu",
        "gguf_pooling" => pooling
        }
    };
    let tokenizer = tokenizer(inner.as_ref())?;
    Ok((Box::new(Renamed { inner, infos, to_inner, config }), tokenizer))
}

/// Whether a WPM vocabulary is lowercased: an explicit `tokenizer.ggml.do_lower_case` (or
/// `bert.do_lower_case`) wins; otherwise a vocabulary whose ordinary pieces contain upper-case
/// letters is cased (`bert-base-cased` has "The", uncased vocabularies never do).
fn lowercases(t: &Json, tokens: &[Json], types: &[Json]) -> bool {
    if let Some(b) = ["tokenizer.ggml.do_lower_case", "bert.do_lower_case", "tokenizer.ggml.lowercase"].iter().find_map(|k| t.get(k).and_then(Json::as_bool)) {
        return b;
    }
    let upper = tokens.iter().enumerate().filter(|(i, _)| types.get(*i).and_then(Json::as_i64) != Some(3)).filter_map(|(_, s)| s.as_str()).filter(|s| !(s.starts_with('[') && s.ends_with(']'))).filter(|s| s.chars().any(char::is_uppercase)).take(20).count();
    upper < 20
}

/// llama.cpp's WPM vocabulary as a tokenizer.json WordPiece model (BERT normaliser, lowercasing
/// only when the vocabulary is uncased).
fn tokenizer(source: &dyn Source) -> Result<EncoderTokenizer> {
    let t = source.tokenizer_entries().ok_or_else(|| Error::new("The GGUF file carries no tokenizer"))?;
    let model = t.get("tokenizer.ggml.model").and_then(Json::as_str).unwrap_or("");
    if model != "bert" {
        bail!("The GGUF encoder's tokenizer is {model:?}; only WordPiece (\"bert\") is read so far");
    }
    let tokens = t.get("tokenizer.ggml.tokens").and_then(Json::as_array).ok_or_else(|| Error::new("The GGUF tokenizer has no tokens"))?;
    let types = t.get("tokenizer.ggml.token_type").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
    let mut vocab = Vec::new();
    let mut added = Vec::new();
    for (i, tok) in tokens.iter().enumerate() {
        let s = tok.as_str().unwrap_or("");
        let control = types.get(i).and_then(Json::as_i64) == Some(3);
        let piece = if control {
            added.push(obj! { "id" => i, "content" => s, "special" => true, "normalized" => false });
            s.to_string()
        } else if let Some(word) = s.strip_prefix('\u{2581}') {
            word.to_string()
        } else {
            format!("##{s}")
        };
        vocab.push((piece, Json::from(i as i64)));
    }
    let id = |k: &str| t.get(k).and_then(Json::as_i64).unwrap_or(-1);
    let name = |i: i64| tokens.get(i.max(0) as usize).and_then(Json::as_str).unwrap_or("").to_string();
    let (cls, sep) = (id("tokenizer.ggml.cls_token_id").max(id("tokenizer.ggml.bos_token_id")), id("tokenizer.ggml.seperator_token_id").max(id("tokenizer.ggml.eos_token_id")));
    let data = obj! {
        "added_tokens" => Json::Array(added),
        "normalizer" => obj! { "type" => "BertNormalizer", "lowercase" => lowercases(&t, tokens, &types) },
        "pre_tokenizer" => obj! { "type" => "BertPreTokenizer" },
        "post_processor" => obj! { "type" => "BertProcessing", "cls" => Json::Array(vec![Json::from(name(cls)), Json::from(cls)]), "sep" => Json::Array(vec![Json::from(name(sep)), Json::from(sep)]) },
        "model" => obj! { "type" => "WordPiece", "unk_token" => name(id("tokenizer.ggml.unknown_token_id")), "vocab" => Json::Object(vocab) }
    };
    let config = obj! { "mask_token" => name(id("tokenizer.ggml.mask_token_id")), "pad_token" => name(id("tokenizer.ggml.padding_token_id")) };
    EncoderTokenizer::from_json(&data, &config, &Json::Null)
}

#[cfg(test)]
mod casing_tests {
    use super::*;

    fn arr(v: &[&str]) -> Vec<Json> {
        v.iter().map(|s| Json::from(*s)).collect()
    }

    #[test]
    fn vocabulary_casing_decides_lowercasing() {
        let mut cased: Vec<&str> = vec!["[CLS]", "[SEP]", "the"];
        let caps = ["The", "And", "Paris", "London", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q"];
        cased.extend(caps);
        assert!(!lowercases(&Json::Null, &arr(&cased), &[]));
        assert!(lowercases(&Json::Null, &arr(&["[CLS]", "[SEP]", "the", "and", "##s"]), &[]));
        let explicit = obj! { "tokenizer.ggml.do_lower_case" => false };
        assert!(!lowercases(&explicit, &arr(&["the"]), &[]));
    }
}
