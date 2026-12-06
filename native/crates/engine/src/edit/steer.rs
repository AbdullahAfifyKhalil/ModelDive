//! Steering vectors made permanent. The Steering view adds `strength × (state(A) − state(B))`
//! to the residual after one layer at every position; the same constant as a bias on that
//! layer's MLP down projection reproduces it exactly in the engine and llama.cpp. Transformers'
//! Qwen2 has no bias there, so `as_llama` rewrites a Qwen2 / Llama config as Llama with
//! `attention_bias` and `mlp_bias` (zero biases where the model had none), which transformers
//! loads with the bias. A rank-one alternative writes the vector through the MLP's average key
//! (approximate: it scales with how strongly the key is present). Control vectors are also
//! written in llama.cpp's GGUF format (`--control-vector`).

use std::path::Path;

use modeldive_core::{bail, obj, Error, Json, Result};

use super::eval::Lm;
use super::plan::{layer_name, Plan};
use crate::model::{FeedForward, Model};
use crate::weights::gguf_file::{Value, Writer};

fn list(e: &Json, k: &str) -> Vec<String> {
    match e.get(k) {
        Some(Json::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        Some(Json::Str(s)) if !s.is_empty() => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// The vector (strength applied), its layer and a report, from `towards` / `away` texts (one
/// each, as the Steering view; or lists), an SAE feature (`sae` folder + `feature`), or a
/// llama.cpp control vector (`vector_file`).
pub fn resolve_vector(lm: &Lm<'_>, e: &Json) -> Result<(Vec<f32>, usize, Json)> {
    let model = &lm.model;
    let layers = model.layers();
    let num = |k: &str| e.get(k).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())));
    let strength = num("strength").unwrap_or(4.0) as f32;
    let layer = num("layer").map(|v| v as usize).unwrap_or(layers / 2);
    if layer >= layers {
        bail!("The model has {layers} layers");
    }
    let (raw, from) = if let Some(f) = e.get("vector_file").and_then(Json::as_str) {
        let src = modeldive_core::open(Path::new(f))?;
        let v = crate::inspect::read_control_vector(src.as_ref())?;
        let (_, d) = v.into_iter().find(|(l, _)| *l == layer).ok_or_else(|| Error::new(format!("The control vector has no direction for layer {layer}")))?;
        (d, "control vector")
    } else if let Some(dir) = e.get("sae").and_then(Json::as_str) {
        let sae = crate::sae::Sae::open(Path::new(dir))?;
        let f = num("feature").ok_or_else(|| Error::new("An SAE steering edit needs feature"))? as usize;
        if f >= sae.d_sae {
            bail!("The SAE has {} features", sae.d_sae);
        }
        if e.get("layer").is_none() && sae.hook.steer_layer() != Some(layer) {
            bail!("Give the layer the SAE reads (its hook says {:?})", sae.hook.steer_layer());
        }
        (sae.direction(f).to_vec(), "sae feature")
    } else {
        let (a, b) = (list(e, "towards"), list(e, "away"));
        if a.is_empty() || b.is_empty() {
            bail!("A steering edit needs towards and away texts, an SAE feature or a vector_file");
        }
        let enc = |v: &[String]| v.iter().map(|t| lm.encode(t)).collect::<Vec<_>>();
        (crate::inspect::steering_vector(model, layer, &enc(&a), &enc(&b))?, "contrastive prompts")
    };
    if raw.len() != model.hidden {
        bail!("The vector has {} values; the model's width is {}", raw.len(), model.hidden);
    }
    let b = &model.blocks[layer];
    if b.post_ff_norm.is_some() || b.layer_scalar != 1.0 || model.residual_scale != 1.0 {
        bail!("This architecture normalises or scales the MLP output, so a bias would not equal the steering vector");
    }
    let v: Vec<f32> = raw.iter().map(|x| x * strength).collect();
    let rep = obj! { "kind" => "steer", "layer" => layer, "strength" => strength, "from" => from, "norm" => v.iter().map(|x| x * x).sum::<f32>().sqrt() };
    Ok((v, layer, rep))
}

/// Rank-one bake: ΔW_down = v k̄ᵀ / ‖k̄‖² with k̄ the mean MLP key on ordinary text, so the
/// average token gets v added. Returns (B `[d×1]`, A `[1×m]`).
pub fn rank_one(model: &Model, layer: usize, v: &[f32], texts: &[Vec<u32>]) -> Result<(Vec<f32>, Vec<f32>)> {
    let FeedForward::Dense(e) = &model.blocks[layer].feed_forward else { bail!("Layer {layer} has no dense MLP") };
    let m = e.down.cols;
    let mut k = vec![0f64; m];
    let mut n = 0usize;
    for ids in texts.iter().take(8) {
        let t = super::score::full(model, ids, &crate::model::Controls::default())?;
        let inner = super::score::mlp_inner(model, layer, &t, ids.len());
        for row in inner.chunks(m) {
            k.iter_mut().zip(row).for_each(|(a, b)| *a += *b as f64);
            n += 1;
        }
    }
    k.iter_mut().for_each(|x| *x /= n.max(1) as f64);
    let kk: f64 = k.iter().map(|x| x * x).sum::<f64>().max(1e-30);
    Ok((v.to_vec(), k.iter().map(|x| (x / kk) as f32).collect()))
}

/// Rewrite a Qwen2 / Llama / Mistral copy as Llama with every projection biased.
pub fn as_llama(plan: &mut Plan) -> Result<()> {
    let mt = plan.config.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
    if !matches!(mt.as_str(), "qwen2" | "llama" | "mistral") {
        bail!("The transformers-compatible bias rewrite covers Qwen2, Llama and Mistral; {mt} is not one of them");
    }
    let c = &plan.config;
    let hidden = c.get("hidden_size").and_then(Json::as_i64).unwrap_or(0) as usize;
    let nh = c.get("num_attention_heads").and_then(Json::as_i64).unwrap_or(1) as usize;
    let nk = c.get("num_key_value_heads").and_then(Json::as_i64).map_or(nh, |v| v as usize);
    let hd = c.get("head_dim").and_then(Json::as_i64).map_or(hidden / nh.max(1), |v| v as usize);
    let inter = c.get("intermediate_size").and_then(Json::as_i64).unwrap_or(0) as usize;
    for l in 0..plan.layers() {
        for (t, n) in [("self_attn.q_proj", nh * hd), ("self_attn.k_proj", nk * hd), ("self_attn.v_proj", nk * hd), ("self_attn.o_proj", hidden), ("mlp.gate_proj", inter), ("mlp.up_proj", inter), ("mlp.down_proj", hidden)] {
            let b = layer_name(l, &format!("{t}.bias"));
            if !plan.has(&b) {
                plan.add_vector(&b, vec![0.0; n])?;
            }
        }
    }
    plan.config.insert("model_type", "llama");
    plan.config.insert("architectures", Json::Array(vec![Json::from("LlamaForCausalLM")]));
    plan.config.insert("attention_bias", true);
    plan.config.insert("mlp_bias", true);
    plan.config.insert("head_dim", hd as i64);
    for k in ["use_sliding_window", "sliding_window", "max_window_layers"] {
        plan.config.remove(k);
    }
    Ok(())
}

/// Write a llama.cpp control vector: `direction.N` (N = layer + 1) for each (layer, vector).
pub fn write_control_vector(path: &Path, arch: &str, layers: usize, dirs: &[(usize, Vec<f32>)]) -> Result<Json> {
    let kvs = vec![
        ("general.architecture".to_string(), Value::Str("controlvector".into())),
        ("controlvector.model_hint".to_string(), Value::Str(arch.to_string())),
        ("controlvector.layer_count".to_string(), Value::I32(layers as i32)),
    ];
    let tensors: Vec<(String, Vec<u64>, u32)> = dirs.iter().map(|(l, v)| (format!("direction.{}", l + 1), vec![v.len() as u64], 0)).collect();
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut w = Writer::create(path, &kvs, &tensors)?;
    for (_, v) in dirs {
        let mut b = Vec::with_capacity(v.len() * 4);
        v.iter().for_each(|x| b.extend(x.to_le_bytes()));
        w.write_tensor(&b)?;
    }
    let bytes = w.finish()?;
    Ok(obj! { "file" => path.to_string_lossy().to_string(), "directions" => dirs.len(), "bytes" => bytes as i64 })
}

/// The llama.cpp architecture name for a config's model_type.
pub fn gguf_arch(model_type: &str) -> &str {
    match model_type {
        "mistral" => "llama",
        other => other,
    }
}
