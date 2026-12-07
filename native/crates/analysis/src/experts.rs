//! Mixture-of-experts models: find the experts, and measure how they differ.
//!
//! Files store experts in two ways, both handled here: one set of tensors per expert
//! (`...experts.3.w1.weight`), or all experts stacked along the first dimension of one tensor
//! (`...experts.down_proj` with shape experts × out × in).

use std::collections::{BTreeMap, HashMap};

use modeldive_core::{obj, Json, Result, Source};

use crate::scan::layer_role;
use crate::Progress;

const EXPERT_COUNT_KEYS: [&str; 4] = ["num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"];
const TOP_K_KEYS: [&str; 4] = ["num_experts_per_tok", "moe_topk", "num_experts_per_token", "top_k_experts"];
const CHUNK: u64 = 1 << 21;

fn configured(source: &dyn Source, keys: &[&str], gguf_key: &str) -> Option<u64> {
    let config = source.config();
    let text = config.get("text_config").cloned().unwrap_or_else(Json::object);
    for scope in [&config, &text] {
        for key in keys {
            if let Some(v) = scope.get(key).and_then(Json::as_i64).filter(|&v| v > 0) {
                return Some(v as u64);
            }
        }
    }
    let metadata = source.metadata();
    let arch = metadata.get("general.architecture").and_then(Json::as_str)?;
    metadata.get(&format!("{arch}.{gguf_key}")).and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as u64)
}

/// `module.experts.<n>.part`: (expert number, part).
pub fn per_expert(name: &str) -> Option<(u64, String)> {
    let bytes = name.as_bytes();
    for (i, _) in name.match_indices("expert") {
        if i == 0 || !matches!(bytes[i - 1], b'.' | b'/') {
            continue;
        }
        for end in [i + 7, i + 6] {
            if end > bytes.len() || (end == i + 7 && bytes.get(i + 6) != Some(&b's')) {
                continue;
            }
            let rest = &name[end..];
            let Some(rest) = rest.strip_prefix(['.', '/']) else { continue };
            let digits = rest.chars().take_while(char::is_ascii_digit).count();
            if digits == 0 {
                continue;
            }
            let Some(part) = rest[digits..].strip_prefix(['.', '/']) else { continue };
            if !part.is_empty() {
                return Some((rest[..digits].parse().ok()?, part.to_string()));
            }
        }
    }
    None
}

fn stacked_name(name: &str) -> bool {
    let low = name.to_lowercase();
    low.contains("expert") || low.contains("exps") || low.contains("moe")
}

fn router_name(name: &str) -> bool {
    let low = name.to_lowercase();
    if low.contains("ffn_gate_inp") {
        return true;
    }
    for word in ["gate", "router"] {
        for (i, _) in low.match_indices(word) {
            if i > 0 && !matches!(low.as_bytes()[i - 1], b'.' | b'/') {
                continue;
            }
            let rest = &low[i + word.len()..];
            let rest = rest.strip_prefix(".layer").or_else(|| rest.strip_prefix("/layer")).unwrap_or(rest);
            if rest == ".weight" || rest == "/weight" {
                return true;
            }
        }
    }
    false
}

type Layers = BTreeMap<u64, (BTreeMap<String, BTreeMap<u64, String>>, Vec<String>)>;

/// Per layer: the per-expert tensors grouped by part, and the stacked tensors.
fn raw_layers(source: &dyn Source) -> Layers {
    let count = configured(source, &EXPERT_COUNT_KEYS, "expert_count");
    let mut layers: Layers = BTreeMap::new();
    for info in source.tensors() {
        let (Some(index), _) = layer_role(&info.name) else { continue };
        let (separate, stacked) = layers.entry(index).or_default();
        if let Some((expert, part)) = per_expert(&info.name) {
            separate.entry(part).or_default().insert(expert, info.name.clone());
        } else if let Some(c) = count {
            if info.shape.len() >= 3 && info.shape[0] == c && stacked_name(&info.name) {
                stacked.push(info.name.clone());
            }
        }
    }
    layers
}

/// Where the experts and routers are, from tensor names and shapes alone.
pub fn find(source: &dyn Source) -> Json {
    let count = configured(source, &EXPERT_COUNT_KEYS, "expert_count");
    let top_k = configured(source, &TOP_K_KEYS, "expert_used_count");
    let mut found = Vec::new();
    for (index, (separate, stacked)) in raw_layers(source) {
        let separate: BTreeMap<String, BTreeMap<u64, String>> = separate.into_iter().filter(|(_, m)| m.len() >= 2).collect();
        let experts = if !separate.is_empty() {
            separate.values().map(|m| m.len() as u64).max().unwrap_or(0)
        } else if !stacked.is_empty() {
            count.unwrap_or(0)
        } else {
            0
        };
        if experts >= 2 {
            found.push((index, experts, separate, stacked));
        }
    }
    if found.is_empty() {
        return obj! { "is_moe" => false, "experts" => count, "top_k" => top_k, "layers" => Json::Array(vec![]) };
    }
    let experts = count.unwrap_or_else(|| found.iter().map(|f| f.1).max().unwrap_or(0));
    let by_name: HashMap<&str, &modeldive_core::TensorInfo> = source.tensors().iter().map(|t| (t.name.as_str(), t)).collect();
    let mut expert_params = 0u64;
    let mut expert_bytes = 0u64;
    let mut described = Vec::new();
    for (layer, n, separate, stacked) in &found {
        // A router is a small matrix with one row per expert, in the same layer as the experts.
        let router = source
            .tensors()
            .iter()
            .find(|t| t.shape.len() == 2 && t.shape.contains(n) && router_name(&t.name) && layer_role(&t.name).0 == Some(*layer) && per_expert(&t.name).is_none())
            .map(|t| t.name.clone());
        let names: Vec<&String> = separate.values().flat_map(|m| m.values()).chain(stacked.iter()).collect();
        let params: u64 = names.iter().map(|n| by_name[n.as_str()].numel()).sum();
        let bytes: u64 = names.iter().map(|n| by_name[n.as_str()].nbytes).sum();
        expert_params += params;
        expert_bytes += bytes;
        let open_at: Vec<Json> = match separate.values().next() {
            Some(first) => (0..*n).map(|e| Json::from(first.get(&e).cloned())).collect(),
            None => (0..*n).map(|_| Json::from(stacked[0].as_str())).collect(),
        };
        let parts: Vec<String> = if separate.is_empty() { stacked.clone() } else { separate.keys().cloned().collect() };
        described.push(obj! {
            "layer" => *layer, "experts" => *n, "layout" => if separate.is_empty() { "stacked" } else { "separate" },
            "parts" => parts, "params_per_expert" => params / n, "router" => router, "tensors" => Json::Array(open_at),
        });
    }
    let total: u64 = source.tensors().iter().map(|t| t.numel()).sum::<u64>().max(1);
    let total_bytes: u64 = source.tensors().iter().map(|t| t.nbytes).sum();
    let frac = top_k.map(|k| (k as f64 / experts.max(1) as f64).clamp(0.0, 1.0));
    let active = frac.map(|f| (total as f64 - expert_params as f64 * (1.0 - f)).round() as u64);
    let active_bytes = frac.map(|f| (total_bytes as f64 - expert_bytes as f64 * (1.0 - f)).round() as u64);
    obj! {
        "is_moe" => true, "experts" => experts, "top_k" => top_k, "layers" => Json::Array(described),
        "expert_params" => expert_params, "expert_bytes" => expert_bytes, "share" => expert_params as f64 / total as f64,
        "active_params" => active, "active_bytes" => active_bytes, "total_params" => total, "total_bytes" => total_bytes,
    }
}

fn cosine(gram: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let norms: Vec<f64> = (0..n).map(|i| gram[i * n + i].max(0.0).sqrt()).collect();
    let mut out = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let scale = (if norms[i] > 0.0 { norms[i] } else { 1.0 }) * (if norms[j] > 0.0 { norms[j] } else { 1.0 });
            out[i * n + j] = gram[i * n + j] / scale;
        }
    }
    (out, norms)
}

fn expert_gram(source: &dyn Source, count: usize, separate: &BTreeMap<String, BTreeMap<u64, String>>, stacked: &[String]) -> Result<Vec<f64>> {
    let mut gram = vec![0f64; count * count];
    let mut add = |blocks: &[Vec<f32>]| {
        for i in 0..count {
            for j in i..count {
                let dot: f64 = blocks[i].iter().zip(&blocks[j]).map(|(&a, &b)| a as f64 * b as f64).sum();
                gram[i * count + j] += dot;
                if i != j {
                    gram[j * count + i] += dot;
                }
            }
        }
    };
    for members in separate.values() {
        if members.keys().copied().collect::<Vec<_>>() != (0..count as u64).collect::<Vec<_>>() {
            continue;
        }
        let sizes: Vec<u64> = members.values().map(|n| source.info(n).map(|i| i.numel()).unwrap_or(0)).collect();
        if sizes.iter().any(|&s| s != sizes[0]) {
            continue;
        }
        let mut start = 0;
        while start < sizes[0] {
            let n = CHUNK.min(sizes[0] - start);
            let blocks: Vec<Vec<f32>> = members.values().map(|name| source.read_range(name, start, n)).collect::<Result<_>>()?;
            add(&blocks);
            start += n;
        }
    }
    for name in stacked {
        let per = source.info(name)?.numel() / count as u64;
        let mut start = 0;
        while start < per {
            let n = CHUNK.min(per - start);
            let blocks: Vec<Vec<f32>> = (0..count as u64).map(|e| source.read_range(name, e * per + start, n)).collect::<Result<_>>()?;
            add(&blocks);
            start += n;
        }
    }
    Ok(gram)
}

fn round4(values: &[f64], n: usize) -> Json {
    Json::Array(values.chunks(n).map(|row| Json::Array(row.iter().map(|v| Json::Float((v * 1e4).round_ties_even() / 1e4)).collect())).collect())
}

/// How similar the experts in each layer are to one another, and how the router separates them.
pub fn compare(source: &dyn Source, progress: &Progress) -> Result<Json> {
    let structure = find(source);
    let raw = raw_layers(source);
    let layers = structure.get("layers").and_then(Json::as_array).unwrap_or(&[]).to_vec();
    let mut results = Vec::new();
    for (position, entry) in layers.iter().enumerate() {
        let layer = entry.get("layer").and_then(Json::as_i64).unwrap_or(0) as u64;
        let count = entry.get("experts").and_then(Json::as_i64).unwrap_or(0) as usize;
        progress.update(position as f64 / layers.len().max(1) as f64, format!("Layer {layer}"))?;
        let (separate, stacked) = &raw[&layer];
        let separate: BTreeMap<String, BTreeMap<u64, String>> = separate.iter().filter(|(_, m)| m.len() >= 2).map(|(k, v)| (k.clone(), v.clone())).collect();
        let (similarity, norms) = cosine(&expert_gram(source, count, &separate, stacked)?, count);
        let off: Vec<f64> = (0..count).flat_map(|i| (0..count).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| similarity[i * count + j]).collect();
        let distinct: Vec<f64> = (0..count)
            .map(|i| 1.0 - ((0..count).map(|j| similarity[i * count + j]).sum::<f64>() - 1.0) / (count.saturating_sub(1).max(1)) as f64)
            .collect();
        let mut out = obj! {
            "layer" => layer, "similarity" => round4(&similarity, count), "norms" => norms,
            "mean_similarity" => (!off.is_empty()).then(|| off.iter().sum::<f64>() / off.len() as f64),
            "distinctness" => distinct,
        };
        if let Some(router) = entry.get("router").and_then(Json::as_str) {
            let values = source.read(router)?;
            let (r, c) = values.matrix();
            let (rows, len, at): (usize, usize, Box<dyn Fn(usize, usize) -> f64>) = if r == count {
                (r, c, Box::new(|i, k| values.data[i * c + k] as f64))
            } else {
                (c, r, Box::new(|i, k| values.data[k * c + i] as f64))
            };
            let mut gram = vec![0f64; rows * rows];
            for i in 0..rows {
                for j in 0..rows {
                    gram[i * rows + j] = (0..len).map(|k| at(i, k) * at(j, k)).sum();
                }
            }
            let (rs, rn) = cosine(&gram, rows);
            out.insert("router_similarity", round4(&rs, rows));
            out.insert("router_norms", rn);
        }
        results.push(out);
    }
    Ok(obj! { "layers" => Json::Array(results) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(per_expert("model.layers.0.mlp.experts.3.w1.weight"), Some((3, "w1.weight".into())));
        assert_eq!(per_expert("model.layers.0.mlp.experts.down_proj"), None);
        assert!(router_name("model.layers.0.mlp.gate.weight"));
        assert!(router_name("blk.0.ffn_gate_inp.weight"));
        assert!(!router_name("model.layers.0.mlp.gate_proj.weight"));
    }
}
