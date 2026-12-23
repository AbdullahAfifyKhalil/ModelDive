//! Models whose headers do not match their data. Loading one must be an error, never a crash or
//! an allocation of whatever size the file names. Every file is made here.

use modeldive_engine::interp::write_safetensors;
use modeldive_engine::model::{Controls, Model, Record, Trace};
use std::path::{Path, PathBuf};

struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Temp {
        let dir = std::env::temp_dir().join(format!("modeldive-untrusted-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Temp(dir)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

type Shapes = Vec<(String, Vec<usize>)>;

/// One Llama layer: hidden 8, 2 heads of 4, 16 tokens.
fn llama() -> Shapes {
    [
        ("model.embed_tokens.weight", vec![16, 8]),
        ("model.layers.0.input_layernorm.weight", vec![8]),
        ("model.layers.0.self_attn.q_proj.weight", vec![8, 8]),
        ("model.layers.0.self_attn.k_proj.weight", vec![8, 8]),
        ("model.layers.0.self_attn.v_proj.weight", vec![8, 8]),
        ("model.layers.0.self_attn.o_proj.weight", vec![8, 8]),
        ("model.layers.0.post_attention_layernorm.weight", vec![8]),
        ("model.layers.0.mlp.gate_proj.weight", vec![12, 8]),
        ("model.layers.0.mlp.up_proj.weight", vec![12, 8]),
        ("model.layers.0.mlp.down_proj.weight", vec![8, 12]),
        ("model.norm.weight", vec![8]),
        ("lm_head.weight", vec![16, 8]),
    ]
    .map(|(n, s)| (n.to_string(), s))
    .to_vec()
}

const CONFIG: &str = r#"{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2, "num_hidden_layers": 1, "vocab_size": 16, "rms_norm_eps": 1e-6}"#;

fn load(dir: &Path) -> Result<Model, String> {
    let source = modeldive_engine::gguf::open(dir).map_err(|e| e.to_string())?;
    Model::load(source.as_ref(), &|_, _| {}).map_err(|e| e.to_string())
}

fn tried(name: &str, config: &str, shapes: &Shapes) -> Result<Model, String> {
    let dir = Temp::new(name);
    let data: Vec<Vec<f32>> = shapes.iter().map(|(_, s)| (0..s.iter().product::<usize>()).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect()).collect();
    let tensors: Vec<_> = shapes.iter().zip(&data).map(|((n, s), d)| (n.clone(), s.clone(), d.as_slice())).collect();
    write_safetensors(&dir.0.join("model.safetensors"), &tensors, &[]).unwrap();
    std::fs::write(dir.0.join("config.json"), config).unwrap();
    load(&dir.0)
}

fn logits(m: &Model) -> Vec<f32> {
    let out = m.forward(&[1, 2, 3], &mut m.new_cache(), &Controls::default(), Record::default(), &mut Trace::default()).unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
    out
}

fn refused(name: &str, config: &str, shapes: &Shapes, says: &str) {
    let e = tried(name, config, shapes).err().unwrap_or_else(|| panic!("{name} was loaded"));
    assert!(e.contains(says), "{name}: {e}");
}

fn reshaped(tensor: &str, shape: &[usize]) -> Shapes {
    let mut s = llama();
    s.iter_mut().find(|(n, _)| n.contains(tensor)).unwrap().1 = shape.to_vec();
    s
}

#[test]
fn a_model_that_fits_together_still_runs() {
    let m = tried("good", CONFIG, &llama()).unwrap();
    assert_eq!(logits(&m).len(), 3 * 16);
}

#[test]
fn shapes_that_do_not_fit_the_config_are_refused() {
    let with = |from: &str, to: &str| {
        assert!(CONFIG.contains(from));
        CONFIG.replace(from, to)
    };
    refused("hidden", &with("\"hidden_size\": 8", "\"hidden_size\": 900000000000"), &llama(), "hidden_size");
    refused("heads", &with("_heads\": 2, \"num_key_value_heads\": 2", "_heads\": 4000000000, \"num_key_value_heads\": 4000000000"), &llama(), "heads");
    refused("head_dim", &with("\"hidden_size\"", "\"head_dim\": 16, \"hidden_size\""), &llama(), "query projection");
    refused("o_proj", CONFIG, &reshaped("o_proj", &[8, 6]), "output projection");
    refused("k_proj", CONFIG, &reshaped("k_proj", &[4, 8]), "do not belong together");
    refused("down_proj", CONFIG, &reshaped("down_proj", &[8, 11]), "down projection");
    refused("lm_head", CONFIG, &reshaped("lm_head", &[16, 7]), "output head");
}

#[test]
fn counts_that_only_a_name_claims_are_refused() {
    let mut s = llama();
    s.push(("model.layers.4000000000.input_layernorm.weight".into(), vec![8]));
    refused("layers", CONFIG, &s, "4000000000");
    let mut s = llama();
    s.push(("model.layers.0.self_attn.q_proj.bias".into(), vec![3]));
    refused("bias", CONFIG, &s, "q_proj.bias");
    s.last_mut().unwrap().1 = vec![20];
    refused("bias-long", CONFIG, &s, "20 values for 8");
    let mut s: Shapes = llama().into_iter().filter(|(n, _)| !["q_proj", "k_proj", "v_proj"].iter().any(|p| n.contains(p))).collect();
    s.push(("model.layers.0.self_attn.qkv_proj.weight".into(), vec![20, 8]));
    refused("fused", CONFIG, &s, "fused");
    s.last_mut().unwrap().1 = vec![24, 8];
    tried("fused-good", CONFIG, &s).unwrap();
}

/// A GGUF of f32 tensors; dimensions in GGUF's order (innermost first).
fn gguf(name: &str, numbers: &[(&str, u32)], tensors: &[(&str, &[u64])]) -> Result<Model, String> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((numbers.len() as u64 + 1).to_le_bytes());
    let text = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    text(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    text(&mut b, "llama");
    for (k, v) in numbers {
        text(&mut b, k);
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    let mut at = 0u64;
    for (n, dims) in tensors {
        text(&mut b, n);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(0u32.to_le_bytes());
        b.extend(at.to_le_bytes());
        at += (dims.iter().product::<u64>() * 4).next_multiple_of(32);
    }
    b.resize(b.len().next_multiple_of(32) + at as usize, 0);
    let dir = Temp::new(name);
    let file = dir.0.join("m.gguf");
    std::fs::write(&file, b).unwrap();
    load(&file)
}

const NUMBERS: [(&str, u32); 4] = [("llama.block_count", 1), ("llama.embedding_length", 8), ("llama.attention.head_count", 2), ("llama.feed_forward_length", 12)];
const LAYER: [(&str, &[u64]); 10] = [
    ("blk.0.attn_norm.weight", &[8]),
    ("blk.0.attn_q.weight", &[8, 8]),
    ("blk.0.attn_k.weight", &[8, 8]),
    ("blk.0.attn_v.weight", &[8, 8]),
    ("blk.0.attn_output.weight", &[8, 8]),
    ("blk.0.ffn_norm.weight", &[8]),
    ("blk.0.ffn_gate.weight", &[8, 12]),
    ("blk.0.ffn_up.weight", &[8, 12]),
    ("blk.0.ffn_down.weight", &[12, 8]),
    ("output_norm.weight", &[8]),
];

#[test]
fn gguf_headers_that_lie_are_refused() {
    let with = |t: (&'static str, &'static [u64])| -> Vec<(&str, &[u64])> { LAYER.into_iter().chain([t]).collect() };
    let good = gguf("gguf-good", &NUMBERS, &with(("token_embd.weight", &[8, 16]))).unwrap();
    assert_eq!(logits(&good).len(), 3 * 16);
    // An embedding table without dimensions, and one of another width.
    assert!(gguf("gguf-0d", &NUMBERS, &with(("token_embd.weight", &[]))).is_err());
    assert!(gguf("gguf-width", &NUMBERS, &with(("token_embd.weight", &[4, 16]))).is_err());
    // Two billion experts without a value in any of them.
    let mut t = with(("token_embd.weight", &[8, 16]));
    t.push(("blk.0.ffn_up_exps.weight", &[8, 0, 2_000_000_000]));
    let e = gguf("gguf-experts", &NUMBERS, &t).err().unwrap();
    assert!(e.contains("impossible shape"), "{e}");
}
