//! A very small language model with made-up weights, written as a Hugging Face folder: for tests
//! that need a transformer (dense, or a mixture of experts) when none is on the computer.

use std::path::Path;

/// Write the model into `dir`: two layers, a vocabulary of 96, and `experts` experts per layer of
/// which two are chosen (0 makes a dense model). The last expert is nearly a copy of the first.
#[doc(hidden)]
pub fn write(dir: &Path, experts: usize) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let (vocab, d, heads, kv, ff) = (96usize, 32usize, 4usize, 2usize, 48usize);
    let common = format!(r#""hidden_act":"silu","hidden_size":{d},"intermediate_size":{ff},"num_attention_heads":{heads},"num_key_value_heads":{kv},"num_hidden_layers":2,"max_position_embeddings":256,"rms_norm_eps":1e-06,"rope_theta":10000.0,"tie_word_embeddings":false,"vocab_size":{vocab}"#);
    let config = if experts > 0 {
        format!(r#"{{"architectures":["Qwen2MoeForCausalLM"],"model_type":"qwen2_moe",{common},"moe_intermediate_size":16,"shared_expert_intermediate_size":24,"num_experts":{experts},"num_experts_per_tok":2,"norm_topk_prob":false,"decoder_sparse_step":1,"mlp_only_layers":[]}}"#)
    } else {
        format!(r#"{{"architectures":["LlamaForCausalLM"],"model_type":"llama",{common}}}"#)
    };
    std::fs::write(dir.join("config.json"), config)?;
    let kvd = d / heads * kv;
    let mut tensors: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![vocab, d]), ("model.norm.weight".into(), vec![d]), ("lm_head.weight".into(), vec![vocab, d])];
    for l in 0..2 {
        let mut add = |name: &str, shape: &[usize]| tensors.push((format!("model.layers.{l}.{name}"), shape.to_vec()));
        for (p, out) in [("q_proj", d), ("k_proj", kvd), ("v_proj", kvd)] {
            add(&format!("self_attn.{p}.weight"), &[out, d]);
            if experts > 0 {
                add(&format!("self_attn.{p}.bias"), &[out]);
            }
        }
        add("self_attn.o_proj.weight", &[d, d]);
        add("input_layernorm.weight", &[d]);
        add("post_attention_layernorm.weight", &[d]);
        let mut nets = vec![("mlp".to_string(), ff)];
        if experts > 0 {
            add("mlp.gate.weight", &[experts, d]);
            add("mlp.shared_expert_gate.weight", &[1, d]);
            nets = (0..experts).map(|e| (format!("mlp.experts.{e}"), 16)).chain([("mlp.shared_expert".to_string(), 24)]).collect();
        }
        for (p, ff) in nets {
            add(&format!("{p}.gate_proj.weight"), &[ff, d]);
            add(&format!("{p}.up_proj.weight"), &[ff, d]);
            add(&format!("{p}.down_proj.weight"), &[d, ff]);
        }
    }
    let (mut header, mut body, mut seed) = (String::from("{"), Vec::<u8>::new(), 7u32);
    let mut first: std::collections::HashMap<String, Vec<f32>> = Default::default();
    let last = format!("experts.{}.", experts.max(1) - 1);
    for (k, (name, shape)) in tensors.iter().enumerate() {
        let start = body.len();
        let twin = first.get(&name.replace(&last, "experts.0.")).filter(|_| experts > 1 && name.contains(&last)).cloned();
        let v: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let r = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                match &twin {
                    Some(t) => t[i] + 0.05 * r,
                    None if name.contains("norm") => 1.0 + 0.2 * r,
                    None => 0.6 * r,
                }
            })
            .collect();
        v.iter().for_each(|x| body.extend_from_slice(&x.to_le_bytes()));
        if name.contains("experts.0.") {
            first.insert(name.clone(), v);
        }
        header += &format!("{}\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}", if k > 0 { "," } else { "" }, body.len());
    }
    header.push('}');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&body);
    std::fs::write(dir.join("model.safetensors"), file)
}

/// The dense model, loaded.
#[cfg(test)]
pub fn dense() -> crate::model::Model {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("modeldive-tiny-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    write(&dir, 0).unwrap();
    let m = crate::model::Model::load(modeldive_core::open(&dir).unwrap().as_ref(), &|_, _| {}).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    m
}
