//! GGUF metadata for a Hugging Face model: architecture keys from config.json and the tokenizer
//! (tokens, token types, merges, special ids, chat template) from tokenizer.json /
//! tokenizer_config.json, as `convert_hf_to_gguf.py` writes them for byte-level BPE tokenizers.

use std::path::Path;

use modeldive_core::{bail, obj, Json, Result};

use super::gguf_file::Value;

fn read_json(p: &Path) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(p).ok()?).ok()
}

/// convert_hf_to_gguf's `does_token_look_special`.
fn looks_special(t: &str) -> bool {
    matches!(t, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]") || (t.starts_with("<|") && t.ends_with("|>")) || (t.starts_with("<｜") && t.ends_with("｜>")) || (t.starts_with("<unused") && t.ends_with('>'))
}

/// The rope parameters as transformers ≥ 5 writes them (`rope_parameters`, per layer kind for
/// Gemma 3) or older configs do (`rope_theta` + `rope_scaling`): (kind, values) for full attention.
pub fn rope_params(config: &Json) -> Vec<(String, Json)> {
    if let Some(Json::Object(rp)) = config.get("rope_parameters") {
        if let Some((_, Json::Object(full))) = rp.iter().find(|(k, _)| k == "full_attention") {
            return full.clone();
        }
        return rp.clone();
    }
    let mut out: Vec<(String, Json)> = match config.get("rope_scaling") {
        Some(Json::Object(rs)) => rs.clone(),
        _ => Vec::new(),
    };
    if let Some(t) = config.get("rope_theta") {
        out.push(("rope_theta".into(), t.clone()));
    }
    out
}

fn rp_num(rp: &[(String, Json)], k: &str) -> Option<f64> {
    rp.iter().find(|(n, _)| n == k).and_then(|(_, v)| v.as_f64())
}

fn rp_kind(rp: &[(String, Json)]) -> String {
    rp.iter().find(|(k, _)| k == "rope_type" || k == "type").and_then(|(_, v)| v.as_str()).unwrap_or("").to_ascii_lowercase()
}

/// llama.cpp's `rope_freqs` for Llama 3.x rope scaling (`LlamaModel.generate_extra_tensors`),
/// in f32 as torch computes it there.
pub fn llama3_rope_freqs(config: &Json) -> Option<Vec<f32>> {
    let rp = rope_params(config);
    if rp_kind(&rp) != "llama3" {
        return None;
    }
    let base = rp_num(&rp, "rope_theta").unwrap_or(10000.0) as f32;
    let heads = config.get("num_attention_heads").and_then(Json::as_i64).unwrap_or(1).max(1);
    let dim = config.get("head_dim").and_then(Json::as_i64).unwrap_or(config.get("hidden_size").and_then(Json::as_i64).unwrap_or(0) / heads) as usize;
    let factor = rp_num(&rp, "factor").unwrap_or(8.0) as f32;
    let low = rp_num(&rp, "low_freq_factor").unwrap_or(1.0) as f32;
    let high = rp_num(&rp, "high_freq_factor").unwrap_or(4.0) as f32;
    let old = rp_num(&rp, "original_max_position_embeddings").unwrap_or(8192.0) as f32;
    let (low_wl, high_wl) = (old / low, old / high);
    Some(
        (0..dim / 2)
            .map(|i| {
                let freq = 1.0 / base.powf((2 * i) as f32 / dim as f32);
                let wavelen = 2.0 * std::f32::consts::PI / freq;
                if wavelen < high_wl {
                    1.0
                } else if wavelen > low_wl {
                    factor
                } else {
                    let smooth = (old / wavelen - low) / (high - low);
                    1.0 / ((1.0 - smooth) / factor + smooth)
                }
            })
            .collect(),
    )
}

pub fn architecture_kvs(arch: &str, config: &Json, name: &str) -> Vec<(String, Value)> {
    let int = |k: &str| config.get(k).and_then(Json::as_i64);
    if arch == "bert" {
        return bert_kvs(config, name);
    }
    let rp = rope_params(config);
    let num = |k: &str| if k == "rope_theta" { rp_num(&rp, k) } else { config.get(k).and_then(Json::as_f64) };
    let mut kv = vec![
        ("general.architecture".to_string(), Value::Str(arch.to_string())),
        ("general.type".into(), Value::Str("model".into())),
        ("general.name".into(), Value::Str(name.to_string())),
    ];
    let a = |k: &str| format!("{arch}.{k}");
    let heads = int("num_attention_heads").unwrap_or(0);
    if let Some(v) = int("num_hidden_layers") {
        kv.push((a("block_count"), Value::U32(v as u32)));
    }
    if let Some(v) = int("max_position_embeddings") {
        kv.push((a("context_length"), Value::U32(v as u32)));
    }
    if let Some(v) = int("hidden_size") {
        kv.push((a("embedding_length"), Value::U32(v as u32)));
    }
    if let Some(v) = int("intermediate_size") {
        kv.push((a("feed_forward_length"), Value::U32(v as u32)));
    }
    kv.push((a("attention.head_count"), Value::U32(heads as u32)));
    kv.push((a("attention.head_count_kv"), Value::U32(int("num_key_value_heads").unwrap_or(heads) as u32)));
    if let Some(v) = num("rope_theta").filter(|_| !matches!(arch, "gemma" | "gemma2" | "phi3")) {
        kv.push((a("rope.freq_base"), Value::F32(v as f32)));
    }
    if arch == "gemma3" {
        if let Some(Json::Object(rp)) = config.get("rope_parameters") {
            if let Some(t) = rp.iter().find(|(k, _)| k == "sliding_attention").and_then(|(_, v)| v.get("rope_theta")).and_then(Json::as_f64) {
                kv.push((a("rope.freq_base_swa"), Value::F32(t as f32)));
            }
        }
    }
    if let Some(v) = num("rms_norm_eps") {
        kv.push((a("attention.layer_norm_rms_epsilon"), Value::F32(v as f32)));
    }
    if let Some(hd) = int("head_dim") {
        kv.push((a("attention.key_length"), Value::U32(hd as u32)));
        kv.push((a("attention.value_length"), Value::U32(hd as u32)));
    }
    let experts = int("num_local_experts").or(int("num_experts"));
    if let Some(e) = experts {
        kv.push((a("expert_count"), Value::U32(e as u32)));
        if let Some(u) = int("num_experts_per_tok") {
            kv.push((a("expert_used_count"), Value::U32(u as u32)));
        }
        if let Some(f) = int("moe_intermediate_size").filter(|_| arch.ends_with("moe")) {
            kv.push((a("expert_feed_forward_length"), Value::U32(f as u32)));
        }
        if let Some(f) = int("shared_expert_intermediate_size").filter(|_| arch.ends_with("moe")) {
            kv.push((a("expert_shared_feed_forward_length"), Value::U32(f as u32)));
        }
    }
    match arch {
        "gemma2" => {
            for k in ["attn_logit_softcapping", "final_logit_softcapping"] {
                if let Some(v) = num(k) {
                    kv.push((a(k), Value::F32(v as f32)));
                }
            }
            if let Some(v) = int("sliding_window") {
                kv.push((a("attention.sliding_window"), Value::U32(v as u32)));
            }
        }
        "gemma3" => {
            if let Some(v) = num("final_logit_softcapping") {
                kv.push((a("final_logit_softcapping"), Value::F32(v as f32)));
            }
            if int("sliding_window_pattern") != Some(1) {
                if let Some(v) = int("sliding_window") {
                    kv.push((a("attention.sliding_window"), Value::U32(v as u32)));
                }
            }
        }
        "phi3" => {
            let orig = rp_num(&rp, "original_max_position_embeddings").or(num("original_max_position_embeddings")).unwrap_or(0.0);
            kv.push((a("rope.scaling.original_context_length"), Value::U32(orig as u32)));
            let pct = rp_num(&rp, "partial_rotary_factor").unwrap_or(1.0);
            let dims = (pct * int("hidden_size").unwrap_or(0) as f64) as i64 / heads.max(1);
            kv.push((a("rope.dimension_count"), Value::U32(dims as u32)));
            if let Some(v) = rp_num(&rp, "rope_theta") {
                kv.push((a("rope.freq_base"), Value::F32(v as f32)));
            }
            kv.push((a("attention.sliding_window"), Value::U32(int("sliding_window").unwrap_or(0) as u32)));
        }
        _ => {}
    }
    if arch == "llama" {
        if let Some(v) = int("vocab_size") {
            kv.push((a("vocab_size"), Value::U32(v as u32)));
        }
        let hd = int("head_dim").unwrap_or(int("hidden_size").unwrap_or(0) / heads.max(1));
        kv.push((a("rope.dimension_count"), Value::U32(hd as u32)));
    }
    // `TextModel.set_gguf_parameters`; Gemma 1/2 and Phi-3 write their own keys instead.
    if !matches!(arch, "gemma" | "gemma2" | "phi3") {
        let factor = rp_num(&rp, "factor");
        match (rp_kind(&rp).as_str(), factor) {
            ("linear", Some(f)) => {
                kv.push((a("rope.scaling.type"), Value::Str("linear".into())));
                kv.push((a("rope.scaling.factor"), Value::F32(f as f32)));
            }
            ("yarn", Some(f)) => {
                kv.push((a("rope.scaling.type"), Value::Str("yarn".into())));
                kv.push((a("rope.scaling.factor"), Value::F32(f as f32)));
                let orig = rp_num(&rp, "original_max_position_embeddings").unwrap_or(0.0);
                kv.push((a("rope.scaling.original_context_length"), Value::U32(orig as u32)));
                if let Some(t) = rp.iter().find(|(k, _)| k == "truncate").and_then(|(_, v)| v.as_bool()) {
                    kv.push((a("rope.scaling.yarn_truncate"), Value::Bool(t)));
                }
                let attn = rp_num(&rp, "attention_factor").or(rp_num(&rp, "attn_factor"));
                for (k, v) in [("yarn_ext_factor", rp_num(&rp, "extrapolation_factor")), ("yarn_attn_factor", attn), ("yarn_beta_fast", rp_num(&rp, "beta_fast")), ("yarn_beta_slow", rp_num(&rp, "beta_slow"))] {
                    if let Some(v) = v {
                        kv.push((a(&format!("rope.scaling.{k}")), Value::F32(v as f32)));
                    }
                }
            }
            ("su" | "longrope", _) => kv.push((a("rope.scaling.type"), Value::Str("longrope".into()))),
            _ => {}
        }
    }
    if arch == "phi3" {
        if let Some(f) = phi3_attn_factor(config) {
            kv.push((a("rope.scaling.attn_factor"), Value::F32(f as f32)));
        }
    }
    kv
}

/// `BertModel.set_gguf_parameters`: `TextModel`'s keys (no kv heads, no rope), not causal, and the
/// sentence-transformers pooling when modules.json names one.
fn bert_kvs(config: &Json, name: &str) -> Vec<(String, Value)> {
    let int = |k: &str| config.get(k).and_then(Json::as_i64);
    let mut kv = vec![
        ("general.architecture".to_string(), Value::Str("bert".into())),
        ("general.type".into(), Value::Str("model".into())),
        ("general.name".into(), Value::Str(name.to_string())),
    ];
    for (k, hf) in [("block_count", "num_hidden_layers"), ("context_length", "max_position_embeddings"), ("embedding_length", "hidden_size"), ("feed_forward_length", "intermediate_size"), ("attention.head_count", "num_attention_heads")] {
        if let Some(v) = int(hf) {
            kv.push((format!("bert.{k}"), Value::U32(v as u32)));
        }
    }
    if let Some(v) = int("num_key_value_heads") {
        kv.push(("bert.attention.head_count_kv".into(), Value::U32(v as u32)));
    }
    if let Some(e) = config.get("layer_norm_eps").and_then(Json::as_f64) {
        kv.push(("bert.attention.layer_norm_epsilon".into(), Value::F32(e as f32)));
    }
    kv.push(("bert.attention.causal".into(), Value::Bool(false)));
    kv
}

/// sentence-transformers pooling (`_try_set_pooling_type`): 1 mean, 2 cls, 3 last token.
pub fn pooling_type(folder: &Path) -> Option<u32> {
    let modules = read_json(&folder.join("modules.json"))?;
    let Json::Array(mods) = modules else { return None };
    let path = mods.iter().find(|m| m.get("type").and_then(Json::as_str).is_some_and(|t| t.ends_with("Pooling")))?.get("path")?.as_str()?.to_string();
    let p = read_json(&folder.join(path).join("config.json"))?;
    let on = |k: &str| p.get(k).and_then(Json::as_bool).unwrap_or(false);
    if on("pooling_mode_mean_tokens") {
        Some(1)
    } else if on("pooling_mode_cls_token") {
        Some(2)
    } else if on("pooling_mode_lasttoken") {
        Some(3)
    } else {
        match p.get("pooling_mode").and_then(Json::as_str)? {
            "mean" => Some(1),
            "cls" => Some(2),
            "lasttoken" => Some(3),
            _ => None,
        }
    }
}

/// How many embedding rows Gemma 3's converter keeps: the SentencePiece vocabulary as padded to
/// `vocab_size`, or tokenizer.json's vocabulary plus any added tokens not already in `model.vocab`.
pub fn gemma3_vocab_rows(path: &Path, config: &Json) -> Option<usize> {
    let folder = if path.is_dir() { path } else { path.parent()? };
    if folder.join("tokenizer.model").is_file() {
        let n = config.get("vocab_size").and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize);
        return n.or_else(|| sentencepiece_pieces(&std::fs::read(folder.join("tokenizer.model")).ok()?).ok().map(|p| p.len()));
    }
    let tok = read_json(&folder.join("tokenizer.json"))?;
    let mut seen = std::collections::HashSet::<String>::new();
    let mut max_id = 0usize;
    let vocab = match tok.get("model")?.get("vocab")? {
        Json::Object(v) => {
            for (k, id) in v {
                seen.insert(k.clone());
                if let Some(i) = id.as_i64().filter(|&x| x >= 0) {
                    max_id = max_id.max(i as usize + 1);
                }
            }
            v.len()
        }
        Json::Array(v) => {
            for (i, item) in v.iter().enumerate() {
                if let Some(s) = item.as_array().and_then(|a| a.first()).and_then(Json::as_str) {
                    seen.insert(s.to_string());
                }
                max_id = max_id.max(i + 1);
            }
            v.len()
        }
        _ => return None,
    };
    let mut extra = 0usize;
    if let Some(Json::Array(a)) = tok.get("added_tokens") {
        for item in a {
            let content = item.get("content").and_then(Json::as_str);
            let id = item.get("id").and_then(Json::as_i64).filter(|&x| x >= 0).map(|x| x as usize);
            if let Some(i) = id {
                max_id = max_id.max(i + 1);
            }
            if let Some(c) = content {
                if seen.insert(c.to_string()) {
                    extra += 1;
                }
            }
        }
    }
    Some((vocab + extra).max(max_id))
}

/// Phi-3's long-context factors (`Phi3MiniModel.generate_extra_tensors`): `rope_factors_long`
/// and `rope_factors_short`, plus the attention factor it writes beside them.
pub fn phi3_rope_factors(config: &Json) -> Option<(Vec<f32>, Vec<f32>)> {
    let rp = rope_params(config);
    let get = |k: &str| match rp.iter().find(|(n, _)| n == k).map(|(_, v)| v) {
        Some(Json::Array(v)) if !v.is_empty() => Some(v.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<f32>>()),
        _ => None,
    };
    Some((get("long_factor")?, get("short_factor")?))
}

fn phi3_attn_factor(config: &Json) -> Option<f64> {
    phi3_rope_factors(config)?;
    let rp = rope_params(config);
    let max = config.get("max_position_embeddings").and_then(Json::as_f64)?;
    let orig = rp_num(&rp, "original_max_position_embeddings").or(config.get("original_max_position_embeddings").and_then(Json::as_f64))?;
    let scale = max / orig;
    Some(match rp_kind(&rp).as_str() {
        "su" | "longrope" if scale > 1.0 => (1.0 + scale.ln() / orig.ln()).sqrt(),
        "yarn" if scale > 1.0 => 0.1 * scale.ln() + 1.0,
        _ => 1.0,
    })
}

/// Refuse configurations whose GGUF form needs extra tensors we do not make.
pub fn check_supported(config: &Json) -> Result<()> {
    let kind = rp_kind(&rope_params(config));
    let phi3 = config.get("model_type").and_then(Json::as_str) == Some("phi3");
    let ok = match kind.as_str() {
        "" | "linear" | "default" | "llama3" | "yarn" => true,
        "su" | "longrope" => phi3 && phi3_rope_factors(config).is_some(),
        _ => false,
    };
    if !ok {
        bail!("rope scaling \"{kind}\" is not converted for this architecture yet; convert this model with llama.cpp first");
    }
    Ok(())
}

/// One SentencePiece piece from `tokenizer.model` (piece, score, type).
pub struct Piece {
    pub piece: String,
    pub score: f32,
    pub kind: u32,
}

fn varint(b: &[u8], at: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*at)?;
        *at += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Some(v);
        }
    }
    None
}

/// The pieces of a SentencePiece `ModelProto` (field 1, repeated; each piece = 1 text, 2 score,
/// 3 type with NORMAL=1 UNKNOWN=2 CONTROL=3 USER_DEFINED=4 UNUSED=5 BYTE=6). Protobuf by hand.
pub fn sentencepiece_pieces(b: &[u8]) -> Result<Vec<Piece>> {
    let bad = || modeldive_core::Error::new("tokenizer.model is not a SentencePiece model");
    let mut out = Vec::new();
    let mut at = 0;
    while at < b.len() {
        let key = varint(b, &mut at).ok_or_else(bad)?;
        let (field, wire) = (key >> 3, key & 7);
        let skip = |at: &mut usize| -> Option<std::ops::Range<usize>> {
            match wire {
                0 => varint(b, at).map(|_| 0..0),
                1 => {
                    let end = at.checked_add(8)?;
                    if end > b.len() {
                        return None;
                    }
                    *at = end;
                    Some(0..0)
                }
                2 => {
                    let n = usize::try_from(varint(b, at)?).ok()?;
                    let end = at.checked_add(n)?;
                    if end > b.len() {
                        return None;
                    }
                    let r = *at..end;
                    *at = end;
                    Some(r)
                }
                5 => {
                    let end = at.checked_add(4)?;
                    if end > b.len() {
                        return None;
                    }
                    *at = end;
                    Some(0..0)
                }
                _ => None,
            }
        };
        let r = skip(&mut at).ok_or_else(bad)?;
        if field != 1 || wire != 2 {
            continue;
        }
        let m = &b[r];
        let mut p = Piece { piece: String::new(), score: 0.0, kind: 1 };
        let mut i = 0;
        while i < m.len() {
            let k = varint(m, &mut i).ok_or_else(bad)?;
            match (k >> 3, k & 7) {
                (1, 2) => {
                    let n = usize::try_from(varint(m, &mut i).ok_or_else(bad)?).map_err(|_| bad())?;
                    let end = i.checked_add(n).ok_or_else(bad)?;
                    p.piece = String::from_utf8_lossy(m.get(i..end).ok_or_else(bad)?).to_string();
                    i = end;
                }
                (2, 5) => {
                    let end = i.checked_add(4).ok_or_else(bad)?;
                    p.score = f32::from_le_bytes(m.get(i..end).ok_or_else(bad)?.try_into().unwrap());
                    i = end;
                }
                (3, 0) => p.kind = varint(m, &mut i).ok_or_else(bad)? as u32,
                (_, 0) => {
                    varint(m, &mut i).ok_or_else(bad)?;
                }
                (_, 2) => {
                    let n = usize::try_from(varint(m, &mut i).ok_or_else(bad)?).map_err(|_| bad())?;
                    let end = i.checked_add(n).ok_or_else(bad)?;
                    if end > m.len() {
                        return Err(bad());
                    }
                    i = end;
                }
                (_, 5) => {
                    let end = i.checked_add(4).ok_or_else(bad)?;
                    if end > m.len() {
                        return Err(bad());
                    }
                    i = end;
                }
                (_, 1) => {
                    let end = i.checked_add(8).ok_or_else(bad)?;
                    if end > m.len() {
                        return Err(bad());
                    }
                    i = end;
                }
                _ => return Err(bad()),
            }
        }
        out.push(p);
    }
    if out.is_empty() {
        return Err(bad());
    }
    Ok(out)
}

/// `convert_hf_to_gguf`'s `_create_vocab_sentencepiece` (and Phi-3's variant) + `SpecialVocab`
/// for a folder without tokenizer.json: tokens, scores and types, special ids from config.json.
fn sentencepiece_kvs(folder: &Path, config: &Json, model_type: &str) -> Result<Vec<(String, Value)>> {
    let pieces = sentencepiece_pieces(&std::fs::read(folder.join("tokenizer.model"))?)?;
    let vocab_size = config.get("vocab_size").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(pieces.len());
    let mut tokens: Vec<String> = (0..vocab_size).map(|i| format!("[PAD{i}]")).collect();
    let mut scores = vec![-10000f32; vocab_size];
    let mut types = vec![5i32; vocab_size];
    for (i, p) in pieces.iter().enumerate().take(vocab_size) {
        tokens[i] = p.piece.clone();
        scores[i] = p.score;
        types[i] = match p.kind {
            2 => 2,
            3 => 3,
            5 => 5,
            6 => 6,
            _ => 1,
        };
    }
    if let Some(Json::Object(added)) = read_json(&folder.join("added_tokens.json")) {
        for (k, id) in added {
            if let Some(id) = id.as_i64().map(|v| v as usize).filter(|&v| v < vocab_size) {
                tokens[id] = k;
                scores[id] = -1000.0;
                types[id] = 4;
            }
        }
    }
    let tc = read_json(&folder.join("tokenizer_config.json")).unwrap_or(Json::Null);
    let phi3 = model_type == "phi3";
    if let Some(Json::Object(dec)) = tc.get("added_tokens_decoder") {
        for (id, data) in dec {
            let (Ok(id), Some(content)) = (id.parse::<usize>(), data.get("content").and_then(Json::as_str)) else { continue };
            if id >= vocab_size {
                continue;
            }
            let special = data.get("special").and_then(Json::as_bool).unwrap_or(false);
            if special || (!phi3 && looks_special(content)) {
                types[id] = 3;
                tokens[id] = content.to_string();
            } else {
                types[id] = 4;
                tokens[id] = if phi3 { content.to_string() } else { content.replace('\u{2581}', " ") };
            }
            scores[id] = -1000.0;
        }
    }
    if phi3 {
        if let Some(Json::Array(added)) = read_json(&folder.join("tokenizer.json")).and_then(|t| t.get("added_tokens").cloned()) {
            for a in added {
                let (Some(id), Some(c)) = (a.get("id").and_then(Json::as_i64), a.get("content").and_then(Json::as_str)) else { continue };
                let id = id as usize;
                if id < vocab_size {
                    tokens[id] = c.to_string();
                    scores[id] = -1000.0;
                    types[id] = if a.get("special").and_then(Json::as_bool).unwrap_or(false) { 3 } else { 4 };
                }
            }
        }
    }
    let mut kv = vec![
        ("tokenizer.ggml.model".to_string(), Value::Str("llama".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("default".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(8, tokens.into_iter().map(Value::Str).collect())),
        ("tokenizer.ggml.scores".into(), Value::Array(6, scores.into_iter().map(Value::F32).collect())),
        ("tokenizer.ggml.token_type".into(), Value::Array(5, types.into_iter().map(Value::I32).collect())),
    ];
    // SpecialVocab: with tokenizer.json, tokenizer_config's token strings; else config.json ids.
    let has_tj = folder.join("tokenizer.json").is_file();
    let names: Vec<String> = match &kv[2].1 {
        Value::Array(_, t) => t.iter().map(|v| if let Value::Str(s) = v { s.clone() } else { String::new() }).collect(),
        _ => Vec::new(),
    };
    for (key, ck) in [("bos", "bos"), ("eos", "eos"), ("unknown", "unk"), ("seperator", "sep"), ("padding", "pad"), ("cls", "cls"), ("mask", "mask")] {
        let by_str = || -> Option<i64> {
            let s = match tc.get(&format!("{ck}_token"))? {
                Json::Str(s) => s.clone(),
                Json::Object(o) => o.iter().find(|(k, _)| k == "content")?.1.as_str()?.to_string(),
                _ => return None,
            };
            names.iter().position(|t| *t == s).map(|i| i as i64)
        };
        let id = if has_tj { by_str() } else { config.get(&format!("{ck}_token_id")).and_then(Json::as_i64) };
        if let Some(id) = id.filter(|&v| v >= 0 && (v as usize) < vocab_size) {
            kv.push((format!("tokenizer.ggml.{key}_token_id"), Value::U32(id as u32)));
        }
    }
    for k in ["bos", "eos"] {
        if let Some(b) = tc.get(&format!("add_{k}_token")).and_then(Json::as_bool) {
            kv.push((format!("tokenizer.ggml.add_{k}_token"), Value::Bool(b)));
        }
    }
    if let Some(t) = tc.get("chat_template").and_then(Json::as_str) {
        kv.push(("tokenizer.chat_template".into(), Value::Str(t.to_string())));
    } else if let Ok(t) = std::fs::read_to_string(folder.join("chat_template.jinja")) {
        kv.push(("tokenizer.chat_template".into(), Value::Str(t)));
    }
    if model_type == "gemma" && 107 < vocab_size {
        kv.push(("tokenizer.ggml.eot_token_id".into(), Value::U32(107)));
    }
    if model_type.starts_with("gemma") {
        kv.push(("tokenizer.ggml.add_space_prefix".into(), Value::Bool(false)));
    }
    Ok(kv)
}

pub fn tokenizer_kvs(folder: &Path, config: &Json, model_type: &str) -> Result<Vec<(String, Value)>> {
    // convert_hf_to_gguf tries SentencePiece first for these families (Phi-3 unless its
    // tokenizer_config names GPT2Tokenizer).
    let spm_family = matches!(model_type, "llama" | "mistral" | "mixtral" | "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "phi3");
    let gpt2_phi = model_type == "phi3" && read_json(&folder.join("tokenizer_config.json")).and_then(|t| t.get("tokenizer_class").and_then(Json::as_str).map(|s| s == "GPT2Tokenizer")).unwrap_or(false);
    if spm_family && !gpt2_phi && folder.join("tokenizer.model").is_file() {
        return sentencepiece_kvs(folder, config, model_type);
    }
    let Some(tok) = read_json(&folder.join("tokenizer.json")) else { bail!("No tokenizer.json beside the weights: GGUF files carry the tokenizer, so it is needed") };
    let model = tok.get("model").cloned().unwrap_or(Json::Null);
    let bert = model_type == "bert";
    let mtype = model.get("type").and_then(Json::as_str);
    if bert && mtype != Some("WordPiece") {
        bail!("BERT models convert with a WordPiece tokenizer.json; this one is {}", mtype.unwrap_or("unknown"));
    }
    if !bert && mtype != Some("BPE") {
        bail!("Only byte-level BPE tokenizers (GPT-2 / Qwen / Llama 3 style) are converted to GGUF here");
    }
    if model.get("byte_fallback").and_then(Json::as_bool) == Some(true) && !model_type.starts_with("gemma3") {
        bail!("SentencePiece-style tokenizers (byte fallback) are not converted yet");
    }
    let tc = read_json(&folder.join("tokenizer_config.json")).unwrap_or(Json::Null);
    let mut by_id: Vec<Option<String>> = Vec::new();
    let put = |by_id: &mut Vec<Option<String>>, id: usize, s: String| {
        if by_id.len() <= id {
            by_id.resize(id + 1, None);
        }
        by_id[id] = Some(s);
    };
    if let Some(Json::Object(v)) = model.get("vocab") {
        for (s, id) in v {
            if let Some(i) = id.as_i64() {
                put(&mut by_id, i as usize, s.clone());
            }
        }
    }
    let mut special = std::collections::HashMap::new();
    if let Some(Json::Array(added)) = tok.get("added_tokens") {
        for a in added {
            let (Some(id), Some(c)) = (a.get("id").and_then(Json::as_i64), a.get("content").and_then(Json::as_str)) else { continue };
            put(&mut by_id, id as usize, c.to_string());
            special.insert(id as usize, a.get("special").and_then(Json::as_bool).unwrap_or(false));
        }
    }
    let vocab_size = config.get("vocab_size").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(by_id.len()).max(by_id.len());
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        match by_id.get(i).cloned().flatten() {
            Some(s) => {
                let t = match special.get(&i) {
                    Some(true) => 3,
                    Some(false) if looks_special(&s) => 3,
                    Some(false) => 4,
                    None => 1,
                };
                tokens.push(Value::Str(s));
                types.push(Value::I32(t));
            }
            None => {
                tokens.push(Value::Str(format!("[PAD{i}]")));
                types.push(Value::I32(5));
            }
        }
    }
    if bert {
        // `BertModel.set_vocab`: a phantom-space vocabulary (word starts get ▁, ## pieces lose ##).
        for (t, ty) in tokens.iter_mut().zip(&types) {
            if let (Value::Str(s), Value::I32(ty)) = (t, ty) {
                if *ty != 3 {
                    *s = match s.strip_prefix("##") {
                        Some(r) => r.to_string(),
                        None => format!("\u{2581}{s}"),
                    };
                }
            }
        }
    }
    let merges: Vec<Value> = match model.get("merges") {
        Some(Json::Array(m)) => m
            .iter()
            .filter_map(|x| match x {
                Json::Str(s) => Some(Value::Str(s.clone())),
                Json::Array(p) if p.len() == 2 => Some(Value::Str(format!("{} {}", p[0].as_str()?, p[1].as_str()?))),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let pre = match model_type {
        "qwen2" | "qwen3" | "qwen2_moe" | "qwen3_moe" => "qwen2",
        "llama" => "llama-bpe",
        _ => "default",
    };
    let mut kv = if bert {
        let ttc = config.get("type_vocab_size").and_then(Json::as_i64).unwrap_or(1);
        vec![
            ("tokenizer.ggml.token_type_count".to_string(), Value::U32(ttc as u32)),
            ("tokenizer.ggml.model".into(), Value::Str("bert".into())),
            ("tokenizer.ggml.pre".into(), Value::Str("default".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(8, tokens)),
            ("tokenizer.ggml.token_type".into(), Value::Array(5, types)),
        ]
    } else {
        vec![
            ("tokenizer.ggml.model".to_string(), Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::Str(pre.into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(8, tokens)),
            ("tokenizer.ggml.token_type".into(), Value::Array(5, types)),
            ("tokenizer.ggml.merges".into(), Value::Array(8, merges)),
        ]
    };
    // Special ids: tokenizer_config's token strings first, config.json's ids second.
    let id_of = |s: &str| by_id.iter().position(|t| t.as_deref() == Some(s));
    let tc_token = |k: &str| -> Option<usize> {
        match tc.get(k)? {
            Json::Str(s) => id_of(s),
            Json::Object(o) => o.iter().find(|(k, _)| k == "content").and_then(|(_, v)| v.as_str()).and_then(id_of),
            _ => None,
        }
    };
    // SpecialVocab: cls stands in for a missing bos, sep for a missing eos.
    let tc_or = |a: &str, b: &str| tc_token(a).or_else(|| if tc.get(a).is_none() { tc_token(b) } else { None });
    for (key, tck, cfk) in [("bos", "bos_token", "bos_token_id"), ("eos", "eos_token", "eos_token_id"), ("unknown", "unk_token", ""), ("seperator", "sep_token", "sep_token_id"), ("padding", "pad_token", "pad_token_id"), ("mask", "mask_token", "")] {
        let tcv = match tck {
            "bos_token" => tc_or("bos_token", "cls_token"),
            "eos_token" => tc_or("eos_token", "sep_token"),
            _ => tc_token(tck),
        };
        let id = tcv.or_else(|| if cfk.is_empty() { None } else { config.get(cfk).and_then(Json::as_i64).map(|v| v as usize) });
        if let Some(id) = id {
            kv.push((format!("tokenizer.ggml.{key}_token_id"), Value::U32(id as u32)));
        }
    }
    // gguf-py's SpecialVocab normalizer flags (newer converters write them).
    fn norm_flags(n: &Json, out: &mut [Option<bool>; 3]) {
        match n.get("type").and_then(Json::as_str) {
            Some("Lowercase") => out[1] = Some(true),
            Some("NFC") => out[0] = Some(true),
            Some("StripAccents") => out[2] = Some(true),
            Some("BertNormalizer") => {
                if let Some(b) = n.get("lowercase").and_then(Json::as_bool) {
                    out[1] = Some(b);
                }
                if let Some(b) = n.get("strip_accents").and_then(Json::as_bool) {
                    out[2] = Some(b);
                }
            }
            Some("Sequence") => {
                if let Some(Json::Array(v)) = n.get("normalizers") {
                    v.iter().for_each(|x| norm_flags(x, out));
                }
            }
            _ => {}
        }
    }
    let mut flags = [None; 3];
    if let Some(n) = tok.get("normalizer") {
        norm_flags(n, &mut flags);
    }
    // TemplateProcessing / RobertaProcessing decide which specials are added (they win over
    // tokenizer_config, as in gguf-py's SpecialVocab).
    let (mut p_bos, mut p_eos, mut p_sep) = (None, None, None);
    if bert {
        let content = |k: &str| match tc.get(k) {
            Some(Json::Str(s)) => Some(s.clone()),
            Some(Json::Object(o)) => o.iter().find(|(k, _)| k == "content").and_then(|(_, v)| v.as_str()).map(str::to_string),
            _ => None,
        };
        let (bos_s, cls_s) = (content("bos_token").or(content("cls_token")), content("cls_token"));
        let (eos_s, sep_s) = (content("eos_token").or(content("sep_token")), content("sep_token"));
        let procs: Vec<Json> = match tok.get("post_processor") {
            Some(pp) => match pp.get("processors") {
                Some(Json::Array(v)) => v.clone(),
                _ => vec![pp.clone()],
            },
            None => Vec::new(),
        };
        let sp = |e: &Json| e.get("SpecialToken").and_then(|s| s.get("id")).and_then(Json::as_str).map(str::to_string);
        let sq = |e: &Json| e.get("Sequence").and_then(|s| s.get("id")).and_then(Json::as_str).map(str::to_string);
        for p in &procs {
            match p.get("type").and_then(Json::as_str) {
                Some("RobertaProcessing") => (p_bos, p_eos, p_sep) = (Some(true), Some(true), Some(true)),
                Some("TemplateProcessing") => {
                    let single = match p.get("single") { Some(Json::Array(v)) => v.clone(), _ => Vec::new() };
                    let pair = match p.get("pair") { Some(Json::Array(v)) => v.clone(), _ => Vec::new() };
                    let (mut first, mut last) = (None, None);
                    if single.len() > 1 {
                        first = sp(&single[0]);
                        if let Some(f) = &first {
                            p_bos = Some(Some(f) == bos_s.as_ref() || Some(f) == cls_s.as_ref());
                        }
                        last = sp(&single[single.len() - 1]);
                        if let Some(l) = &last {
                            p_eos = Some(Some(l) == eos_s.as_ref());
                        }
                    }
                    if !pair.is_empty() {
                        let start = usize::from(first.is_some() && sp(&pair[0]) == first);
                        let stop = if last.is_some() && sp(&pair[pair.len() - 1]) == last { pair.len() - 1 } else { pair.len() };
                        let mid = if start < stop { &pair[start..stop] } else { &pair[0..0] };
                        if mid.len() > 2 && sq(&mid[0]).as_deref() == Some("A") && sq(&mid[mid.len() - 1]).as_deref() == Some("B") {
                            let inner = &mid[1..mid.len() - 1];
                            let is_sep = |e: &Json| sp(e).is_some_and(|x| Some(&x) == sep_s.as_ref() || Some(&x) == eos_s.as_ref());
                            let mut add = is_sep(&inner[0]) && last.is_none();
                            if inner.len() == 2 && is_sep(&inner[1]) {
                                add = true;
                            }
                            p_sep = Some(add);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let add_bos = p_bos.or(tc.get("add_bos_token").and_then(Json::as_bool));
    if let Some(b) = if bert { add_bos } else { Some(add_bos.unwrap_or(false)) } {
        kv.push(("tokenizer.ggml.add_bos_token".into(), Value::Bool(b)));
    }
    if let Some(b) = p_sep.or(tc.get("add_sep_token").and_then(Json::as_bool)).filter(|_| bert) {
        kv.push(("tokenizer.ggml.add_sep_token".into(), Value::Bool(b)));
    }
    // gguf-py: a ByteLevel post-processor means "add neither"; tokenizer_config can say otherwise.
    let byte_level = match tok.get("post_processor") {
        Some(pp) => pp.get("type").and_then(Json::as_str) == Some("ByteLevel") || matches!(pp.get("processors"), Some(Json::Array(v)) if v.iter().any(|p| p.get("type").and_then(Json::as_str) == Some("ByteLevel"))),
        None => false,
    };
    if let Some(b) = p_eos.or(tc.get("add_eos_token").and_then(Json::as_bool)).or(byte_level.then_some(false)) {
        kv.push(("tokenizer.ggml.add_eos_token".into(), Value::Bool(b)));
    }
    for (f, k) in flags.iter().zip(["nfc", "lowercase", "strip_accents"]) {
        if let Some(b) = f {
            kv.push((format!("tokenizer.ggml.normalizer.{k}"), Value::Bool(*b)));
        }
    }
    if let Some(t) = tc.get("chat_template").and_then(Json::as_str) {
        kv.push(("tokenizer.chat_template".into(), Value::Str(t.to_string())));
    } else if let Ok(t) = std::fs::read_to_string(folder.join("chat_template.jinja")) {
        kv.push(("tokenizer.chat_template".into(), Value::Str(t)));
    }
    Ok(kv)
}

/// Rebuild Hugging Face tokenizer files from a GGUF's byte-level BPE vocabulary (`gpt2` model):
/// tokenizer.json (vocab, merges, added tokens, the pre-tokenizer split for the GGUF's `pre`) and
/// tokenizer_config.json (special tokens, chat template). For MLX output from a GGUF. Returns
/// false when the GGUF's tokenizer is not one this can rebuild (SentencePiece, WordPiece …).
pub fn tokenizer_json_from_gguf(g: &super::gguf_file::GgufFile, out_dir: &Path) -> Result<bool> {
    let s = |k: &str| g.get(k).and_then(Value::as_str).map(str::to_string);
    if s("tokenizer.ggml.model").as_deref() != Some("gpt2") {
        return Ok(false);
    }
    let list = |k: &str| match g.get(k) {
        Some(Value::Array(_, v)) => v.clone(),
        _ => Vec::new(),
    };
    let tokens: Vec<String> = list("tokenizer.ggml.tokens").iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
    let types: Vec<i64> = list("tokenizer.ggml.token_type").iter().map(|v| v.as_i64().unwrap_or(1)).collect();
    let merges: Vec<Json> = list("tokenizer.ggml.merges").iter().filter_map(|v| v.as_str()).map(|m| Json::Str(m.to_string())).collect();
    if tokens.is_empty() {
        return Ok(false);
    }
    let pre = s("tokenizer.ggml.pre").unwrap_or_default();
    // llama.cpp's pre-tokenizer regexes for these `pre` names (llama-vocab.cpp).
    let regex = match pre.as_str() {
        "qwen2" | "deepseek-r1-qwen" => Some(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        "llama-bpe" | "llama3" | "smaug-bpe" => Some(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
        _ => None,
    };
    let bl = |regex: bool| obj! { "type" => "ByteLevel", "add_prefix_space" => false, "trim_offsets" => false, "use_regex" => regex };
    let pre_tok = match regex {
        Some(r) => obj! { "type" => "Sequence", "pretokenizers" => Json::Array(vec![
            obj! { "type" => "Split", "pattern" => obj! { "Regex" => r }, "behavior" => "Isolated", "invert" => false },
            bl(false),
        ]) },
        None => bl(true),
    };
    let mut vocab = Json::object();
    let mut added = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        let ty = types.get(i).copied().unwrap_or(1);
        if ty == 3 || ty == 4 {
            added.push(obj! { "id" => i as i64, "content" => t.as_str(), "single_word" => false, "lstrip" => false, "rstrip" => false, "normalized" => ty == 4, "special" => ty == 3 });
        }
        if ty != 5 || !t.starts_with("[PAD") {
            vocab.insert(t.clone(), Json::Int(i as i64));
        }
    }
    let nfc = g.get("tokenizer.ggml.normalizer.nfc").is_some_and(|v| matches!(v, Value::Bool(true)));
    let tok = obj! {
        "version" => "1.0",
        "truncation" => Json::Null,
        "padding" => Json::Null,
        "added_tokens" => Json::Array(added),
        "normalizer" => if nfc { obj! { "type" => "NFC" } } else { Json::Null },
        "pre_tokenizer" => pre_tok,
        "post_processor" => bl(false),
        "decoder" => bl(false),
        "model" => obj! {
            "type" => "BPE", "dropout" => Json::Null, "unk_token" => Json::Null, "continuing_subword_prefix" => "", "end_of_word_suffix" => "",
            "fuse_unk" => false, "byte_fallback" => false, "ignore_merges" => pre == "llama-bpe", "vocab" => vocab, "merges" => Json::Array(merges),
        },
    };
    std::fs::write(out_dir.join("tokenizer.json"), tok.to_pretty())?;
    let id_tok = |k: &str| g.get(k).and_then(Value::as_i64).and_then(|i| tokens.get(i as usize)).map(|t| Json::Str(t.clone())).unwrap_or(Json::Null);
    let mut tc = obj! {
        "tokenizer_class" => "PreTrainedTokenizerFast",
        "bos_token" => id_tok("tokenizer.ggml.bos_token_id"),
        "eos_token" => id_tok("tokenizer.ggml.eos_token_id"),
        "pad_token" => id_tok("tokenizer.ggml.padding_token_id"),
        "unk_token" => id_tok("tokenizer.ggml.unknown_token_id"),
        "add_bos_token" => matches!(g.get("tokenizer.ggml.add_bos_token"), Some(Value::Bool(true))),
        "add_eos_token" => matches!(g.get("tokenizer.ggml.add_eos_token"), Some(Value::Bool(true))),
        "model_max_length" => g.get(&format!("{}.context_length", g.arch())).and_then(Value::as_i64).unwrap_or(2048),
    };
    if let Some(t) = s("tokenizer.chat_template") {
        tc.insert("chat_template", t);
    }
    std::fs::write(out_dir.join("tokenizer_config.json"), tc.to_pretty())?;
    Ok(true)
}
