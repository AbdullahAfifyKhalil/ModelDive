//! Built-in zero-download demo transformer (`Qwen2ForCausalLM`), generated on first use in a few
//! milliseconds with deterministic seeded weights so every interpretability view (Attention,
//! Logit Lens, Attribution, Patching, Steering, Circuits, SAE, 3-D World, Live Generation, and
//! LoRA Fine-Tuning) works immediately out of the box with no internet connection.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use modeldive_core::{obj, Json};
use modeldive_engine::weights::st_write::{Decl, Dtype, StWriter};

/// Bump whenever the demo architecture, weights, or vocabulary change.
pub const DEMO_VERSION: &str = "demo_v1";
const MARKER_FILE: &str = ".modeldive-demo-version";

const HIDDEN: usize = 64;
const INTER: usize = 128;
const LAYERS: usize = 4;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const VOCAB: usize = 320;
const BOS_ID: u32 = 317;
const IM_START_ID: u32 = 318;
const EOS_ID: u32 = 319;

/// Standard BPE bigrams/subwords (IDs 256..276) so arbitrary English words split cleanly and
/// BPE merge trees can be inspected in the Tokenizer view.
const MERGES: [(&str, &str); 20] = [
    ("Ġ", "t"),
    ("h", "e"),
    ("Ġt", "he"),
    ("i", "n"),
    ("a", "n"),
    ("e", "r"),
    ("o", "n"),
    ("Ġ", "a"),
    ("r", "e"),
    ("a", "t"),
    ("e", "n"),
    ("Ġ", "s"),
    ("o", "r"),
    ("e", "s"),
    ("Ġ", "w"),
    ("i", "s"),
    ("Ġ", "o"),
    ("i", "t"),
    ("a", "l"),
    ("Ġ", "c"),
];

/// Common whole-word demo tokens (IDs 276..317, 41 entries; 256 + 20 + 41 + 3 = 320).
/// Matched whole via `ignore_merges: true` while unseen pieces fall back through `MERGES` and
/// all 256 GPT-2 byte symbols so any UTF-8 prompt tokenizes without `<unk>`.
const DEMO_WORDS: [&str; 41] = [
    "The",          // 276
    "Ġcapital",     // 277
    "Ġof",          // 278
    "ĠFrance",      // 279
    "Ġis",          // 280
    "ĠParis",       // 281
    "ĠLondon",      // 282
    "ĠBerlin",      // 283
    "ĠTokyo",       // 284
    "ĠRome",        // 285
    "ĠGermany",     // 286
    "ĠJapan",       // 287
    "ĠEngland",     // 288
    "ĠItaly",       // 289
    "Ġmodel",       // 290
    "Ġlayer",       // 291
    "Ġattention",   // 292
    "Ġhead",        // 293
    "Ġtoken",       // 294
    "Ġneural",      // 295
    "Ġnetwork",     // 296
    "Hello",        // 297
    "hello",        // 298
    "Ġworld",       // 299
    "Ġin",          // 300
    "Ġto",          // 301
    "Ġand",         // 302
    "Ġfor",         // 303
    "Ġwith",        // 304
    "Ġfrom",        // 305
    "Ġthat",        // 306
    "Ġthis",        // 307
    "Ġare",         // 308
    "Ġwas",         // 309
    "Ġcity",        // 310
    "Ġcountry",     // 311
    "Ġtransformer", // 312
    "Ġfeature",     // 313
    "Ġcircuit",     // 314
    "Ġweights",     // 315
    "Ġprompt",      // 316
];

/// Where the built-in demo transformer lives inside ModelDive's settings folder.
pub fn demo_dir() -> PathBuf {
    crate::settings::dir().join("demo").join("modeldive-demo-qwen2")
}

/// Whether `dir` already contains a complete, up-to-date demo model matching `DEMO_VERSION`.
fn is_ready(dir: &Path) -> bool {
    let marker_ok = std::fs::read_to_string(dir.join(MARKER_FILE)).is_ok_and(|s| s.trim() == DEMO_VERSION);
    if !marker_ok {
        return false;
    }
    ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
        .iter()
        .all(|f| std::fs::metadata(dir.join(f)).is_ok_and(|m| m.is_file() && m.len() > 0))
}

/// Ensure the built-in demo `Qwen2ForCausalLM` exists on disk and return its folder path.
/// Generation is atomic (written to a sibling temporary folder and renamed into place) and
/// deterministic, taking only a few milliseconds.
pub fn ensure() -> Result<PathBuf, String> {
    let dst = demo_dir();
    if is_ready(&dst) {
        return Ok(dst);
    }
    let parent = dst.parent().ok_or_else(|| "demo folder has no parent".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| format!("could not create demo folder: {e}"))?;

    static TMP_N: AtomicU64 = AtomicU64::new(0);
    let n = TMP_N.fetch_add(1, Ordering::Relaxed);
    let stage = parent.join(format!(".modeldive-demo-qwen2.tmp.{}.{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&stage);
    std::fs::create_dir_all(&stage).map_err(|e| format!("could not create demo staging folder: {e}"))?;

    if let Err(e) = generate_into(&stage) {
        let _ = std::fs::remove_dir_all(&stage);
        return Err(e);
    }

    // Swap atomically into place. If a stale or older demo folder exists, move it aside first.
    let backup = parent.join(format!(".modeldive-demo-qwen2.old.{}.{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&backup);
    let had_dst = dst.exists();
    if had_dst && std::fs::rename(&dst, &backup).is_err() {
        let _ = std::fs::remove_dir_all(&dst);
    }
    match std::fs::rename(&stage, &dst) {
        Ok(()) => {
            let _ = std::fs::remove_dir_all(&backup);
            Ok(dst)
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&stage);
            if is_ready(&dst) {
                let _ = std::fs::remove_dir_all(&backup);
                Ok(dst)
            } else {
                if backup.exists() {
                    let _ = std::fs::rename(&backup, &dst);
                }
                Err(format!("could not install demo model: {e}"))
            }
        }
    }
}

/// Deterministic xorshift64* PRNG for reproducible demo weights across platforms.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in (0, 1].
    fn uniform(&mut self) -> f32 {
        let v = (self.next_u64() >> 40) as u32;
        ((v as f32) + 0.5) / ((1u32 << 24) as f32)
    }
    /// Standard normal via Box-Muller transform.
    fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn gaussian_vec(&mut self, len: usize, std_dev: f32) -> Vec<f32> {
        (0..len).map(|_| self.normal() * std_dev).collect()
    }
}

/// Build the structured embedding matrix (`VOCAB × HIDDEN`) so related demo concepts (capitals,
/// countries, interpretability terms, greetings, function words) form clean, interpretable
/// subspaces in PCA/UMAP, cosine similarity, attention, and activation patching.
fn build_embeddings(rng: &mut Rng) -> Vec<f32> {
    let mut emb = rng.gaussian_vec(VOCAB * HIDDEN, 0.35);

    // Semantic cluster subspaces in dims 16..32.
    let clusters: &[(&[usize], usize)] = &[
        (&[281, 282, 283, 284, 285, 310], 16),                             // capitals / city
        (&[279, 286, 287, 288, 289, 311], 20),                             // countries
        (&[290, 291, 292, 293, 294, 295, 296, 312, 313, 314, 315, 316], 24), // ML / interp terms
        (&[297, 298, 299], 28),                                            // greetings / world
        (&[276, 277, 278, 280, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309], 30), // syntax / prompt frame
    ];
    for &(ids, base) in clusters {
        for (k, &id) in ids.iter().enumerate() {
            let row = &mut emb[id * HIDDEN..(id + 1) * HIDDEN];
            row[base] += 1.25;
            row[base + 1] += 0.75 * ((k as f32) * 0.7).cos();
        }
    }

    // Factual association pairs in dims 32..48 so country -> capital and greeting -> world share
    // clean low-rank directions that later layers amplify.
    let pairs: &[(usize, usize, usize)] = &[
        (279, 281, 32), // France <-> Paris
        (288, 282, 34), // England <-> London
        (286, 283, 36), // Germany <-> Berlin
        (287, 284, 38), // Japan <-> Tokyo
        (289, 285, 40), // Italy <-> Rome
        (297, 299, 42), // Hello <-> world
        (298, 299, 42), // hello <-> world
        (290, 292, 44), // model <-> attention
        (291, 293, 46), // layer <-> head
    ];
    for &(src, dst, dim) in pairs {
        emb[src * HIDDEN + dim] += 1.35;
        emb[src * HIDDEN + dim + 1] += 0.65;
        emb[dst * HIDDEN + dim] += 1.35;
        emb[dst * HIDDEN + dim + 1] -= 0.45;
    }

    // Anchor boost for common prompt starters ("The", "Hello", BOS) in dims 0..4.
    for &id in &[276usize, 297, 298, BOS_ID as usize] {
        emb[id * HIDDEN] += 1.1;
        emb[id * HIDDEN + 1] += 0.6;
    }

    // Normalise every token row to a consistent RMS so residual magnitudes stay well-conditioned.
    for id in 0..VOCAB {
        let row = &mut emb[id * HIDDEN..(id + 1) * HIDDEN];
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / HIDDEN as f32).sqrt().max(1e-5);
        let scale = 0.65 / rms;
        for v in row.iter_mut() {
            *v *= scale;
        }
    }
    emb
}

/// Generate all files of the built-in demo Qwen2 model into `dir`.
pub fn generate_into(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create demo dir: {e}"))?;
    let mut rng = Rng::new(0x4D4F_4445_4C44_4956); // "MODELDIV"

    let emb = build_embeddings(&mut rng);
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::with_capacity(2 + LAYERS * 12);
    tensors.push(("model.embed_tokens.weight".into(), vec![VOCAB as u64, HIDDEN as u64], emb.clone()));

    let q_std = 0.75 / (HIDDEN as f32).sqrt();
    let o_std = 0.50 / (HIDDEN as f32).sqrt();
    let mlp_in_std = 0.65 / (HIDDEN as f32).sqrt();
    let mlp_out_std = 0.45 / (INTER as f32).sqrt();

    for l in 0..LAYERS {
        let p = format!("model.layers.{l}.");
        let in_norm: Vec<f32> = (0..HIDDEN).map(|_| 1.0 + rng.normal() * 0.04).collect();
        let post_norm: Vec<f32> = (0..HIDDEN).map(|_| 1.0 + rng.normal() * 0.04).collect();

        let mut q_w = rng.gaussian_vec(HEADS * HEAD_DIM * HIDDEN, q_std);
        let mut k_w = rng.gaussian_vec(KV_HEADS * HEAD_DIM * HIDDEN, q_std);
        let mut v_w = rng.gaussian_vec(KV_HEADS * HEAD_DIM * HIDDEN, q_std);
        let mut o_w = rng.gaussian_vec(HIDDEN * HEADS * HEAD_DIM, o_std);

        // Give each attention head a distinct functional profile so head heatmaps are crisp and
        // varied across layers (anchor focus, semantic subspace matching, factual copying).
        for d in 0..HEAD_DIM {
            // KV group 0 (heads 0 & 1): semantic & anchor subspace (dims 0..16 and 16..32).
            let src0 = (d + l * 4) % 32;
            k_w[d * HIDDEN + src0] += 0.45;
            q_w[d * HIDDEN + src0] += 0.45; // head 0: semantic matcher
            q_w[(HEAD_DIM + d) * HIDDEN + (d % 4)] += 0.55; // head 1: anchor/BOS focus
            v_w[d * HIDDEN + (32 + d)] += 0.40; // carry factual association subspace

            // KV group 1 (heads 2 & 3): factual association subspace (dims 32..48) & context mix.
            let src1 = 32 + d;
            k_w[(HEAD_DIM + d) * HIDDEN + src1] += 0.55;
            q_w[(2 * HEAD_DIM + d) * HIDDEN + src1] += 0.55; // head 2: factual bridge
            q_w[(3 * HEAD_DIM + d) * HIDDEN + (48 + d)] += 0.35; // head 3: contextual mix
            v_w[(HEAD_DIM + d) * HIDDEN + src1] += 0.50;

            // Route copied factual signal cleanly back into the residual stream.
            o_w[src1 * HIDDEN + (2 * HEAD_DIM + d)] += 0.32;
            o_w[(16 + d) * HIDDEN + d] += 0.25;
        }

        let q_b = rng.gaussian_vec(HEADS * HEAD_DIM, 0.04);
        let k_b = rng.gaussian_vec(KV_HEADS * HEAD_DIM, 0.04);
        let v_b = rng.gaussian_vec(KV_HEADS * HEAD_DIM, 0.04);

        let mut gate_w = rng.gaussian_vec(INTER * HIDDEN, mlp_in_std);
        let mut up_w = rng.gaussian_vec(INTER * HIDDEN, mlp_in_std);
        let mut down_w = rng.gaussian_vec(HIDDEN * INTER, mlp_out_std);

        // In deeper layers (2 & 3), wire dedicated MLP neurons to read factual pair subspaces
        // (dims 32..48) and write toward the associated target token's embedding row so Logit Lens
        // and Activation Patching visibly crystallise predictions layer by layer.
        if l >= 2 {
            let assoc: &[(usize, usize)] = &[
                (32, 281), // France -> Paris
                (34, 282), // England -> London
                (36, 283), // Germany -> Berlin
                (38, 284), // Japan -> Tokyo
                (40, 285), // Italy -> Rome
                (42, 299), // Hello -> world
                (44, 292), // model -> attention
                (46, 293), // layer -> head
            ];
            let gain = if l == 3 { 0.42 } else { 0.24 };
            for (idx, &(sub_dim, target_tok)) in assoc.iter().enumerate() {
                let neuron = idx * 2;
                gate_w[neuron * HIDDEN + sub_dim] += 0.95;
                up_w[neuron * HIDDEN + sub_dim] += 0.95;
                let target_row = &emb[target_tok * HIDDEN..(target_tok + 1) * HIDDEN];
                for h in 0..HIDDEN {
                    down_w[h * INTER + neuron] += gain * target_row[h];
                }
            }
        }

        tensors.push((format!("{p}input_layernorm.weight"), vec![HIDDEN as u64], in_norm));
        tensors.push((format!("{p}self_attn.q_proj.weight"), vec![(HEADS * HEAD_DIM) as u64, HIDDEN as u64], q_w));
        tensors.push((format!("{p}self_attn.q_proj.bias"), vec![(HEADS * HEAD_DIM) as u64], q_b));
        tensors.push((format!("{p}self_attn.k_proj.weight"), vec![(KV_HEADS * HEAD_DIM) as u64, HIDDEN as u64], k_w));
        tensors.push((format!("{p}self_attn.k_proj.bias"), vec![(KV_HEADS * HEAD_DIM) as u64], k_b));
        tensors.push((format!("{p}self_attn.v_proj.weight"), vec![(KV_HEADS * HEAD_DIM) as u64, HIDDEN as u64], v_w));
        tensors.push((format!("{p}self_attn.v_proj.bias"), vec![(KV_HEADS * HEAD_DIM) as u64], v_b));
        tensors.push((format!("{p}self_attn.o_proj.weight"), vec![HIDDEN as u64, (HEADS * HEAD_DIM) as u64], o_w));
        tensors.push((format!("{p}post_attention_layernorm.weight"), vec![HIDDEN as u64], post_norm));
        tensors.push((format!("{p}mlp.gate_proj.weight"), vec![INTER as u64, HIDDEN as u64], gate_w));
        tensors.push((format!("{p}mlp.up_proj.weight"), vec![INTER as u64, HIDDEN as u64], up_w));
        tensors.push((format!("{p}mlp.down_proj.weight"), vec![HIDDEN as u64, INTER as u64], down_w));
    }

    tensors.push(("model.norm.weight".into(), vec![HIDDEN as u64], vec![1.0f32; HIDDEN]));

    let decls: Vec<Decl> = tensors.iter().map(|(n, s, _)| Decl::new(n, s, Dtype::F32)).collect();
    let mut writer = StWriter::create(
        &dir.join("model.safetensors"),
        decls,
        &[("format".into(), "pt".into()), ("modeldive_demo".into(), DEMO_VERSION.into())],
    )
    .map_err(|e| format!("create demo safetensors: {e}"))?;
    let mut buf = Vec::new();
    for (_, _, values) in &tensors {
        buf.clear();
        Dtype::F32.encode(values, &mut buf);
        writer.tensor(&buf).map_err(|e| format!("write demo tensor: {e}"))?;
    }
    writer.finish().map_err(|e| format!("finish demo safetensors: {e}"))?;

    let config = obj! {
        "architectures" => Json::Array(vec![Json::from("Qwen2ForCausalLM")]),
        "model_type" => "qwen2",
        "hidden_size" => HIDDEN as i64,
        "intermediate_size" => INTER as i64,
        "num_hidden_layers" => LAYERS as i64,
        "num_attention_heads" => HEADS as i64,
        "num_key_value_heads" => KV_HEADS as i64,
        "vocab_size" => VOCAB as i64,
        "max_position_embeddings" => 512i64,
        "rms_norm_eps" => 1e-6f64,
        "rope_theta" => 10000.0f64,
        "tie_word_embeddings" => true,
        "hidden_act" => "silu",
        "bos_token_id" => BOS_ID as i64,
        "eos_token_id" => EOS_ID as i64,
        "torch_dtype" => "float32",
    };
    std::fs::write(dir.join("config.json"), config.to_pretty()).map_err(|e| format!("write config.json: {e}"))?;

    let tok_json = build_tokenizer_json();
    std::fs::write(dir.join("tokenizer.json"), tok_json.to_compact()).map_err(|e| format!("write tokenizer.json: {e}"))?;

    let tok_cfg = obj! {
        "add_bos_token" => false,
        "bos_token" => Json::Null,
        "eos_token" => "<|im_end|>",
        "pad_token" => "<|endoftext|>",
        "chat_template" => "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
    };
    std::fs::write(dir.join("tokenizer_config.json"), tok_cfg.to_compact()).map_err(|e| format!("write tokenizer_config.json: {e}"))?;

    let card = concat!(
        "---\n",
        "license: mit\n",
        "tags:\n",
        "  - modeldive-demo\n",
        "  - qwen2\n",
        "  - interpretability\n",
        "---\n\n",
        "# ModelDive Built-In Demo Transformer\n\n",
        "A self-contained 4-layer Qwen2-architecture transformer (`hidden_size=64`, `4` heads, `2` KV heads, ",
        "`vocab_size=320`) generated locally by ModelDive for instant offline exploration of attention maps, ",
        "logit lens, attribution, activation patching, steering, circuits, sparse autoencoders, 3-D world ",
        "visualisation, live generation, and LoRA fine-tuning.\n",
    );
    let _ = std::fs::write(dir.join("README.md"), card);

    std::fs::write(dir.join(MARKER_FILE), format!("{DEMO_VERSION}\n")).map_err(|e| format!("write demo marker: {e}"))?;
    Ok(())
}

/// GPT-2 byte-level BPE alphabet mapping every byte `0..=255` to a unique printable Unicode char.
fn byte_to_unicode(b: u32) -> char {
    match b {
        33..=126 | 161..=172 | 174..=255 => char::from_u32(b).unwrap_or('?'),
        _ => {
            let k = (0..b).filter(|x| !matches!(x, 33..=126 | 161..=172 | 174..=255)).count() as u32;
            char::from_u32(256 + k).unwrap_or('?')
        }
    }
}

fn build_tokenizer_json() -> Json {
    let mut vocab: Vec<(String, Json)> = Vec::with_capacity(VOCAB);
    for b in 0u32..256 {
        vocab.push((byte_to_unicode(b).to_string(), Json::Int(b as i64)));
    }
    let mut next_id = 256i64;
    let mut merges_json: Vec<Json> = Vec::with_capacity(MERGES.len());
    for (a, b) in MERGES {
        vocab.push((format!("{a}{b}"), Json::Int(next_id)));
        merges_json.push(Json::Str(format!("{a} {b}")));
        next_id += 1;
    }
    for word in DEMO_WORDS {
        vocab.push((word.to_string(), Json::Int(next_id)));
        next_id += 1;
    }
    debug_assert_eq!(next_id, BOS_ID as i64);

    let added = Json::Array(vec![
        obj! { "id" => BOS_ID as i64, "content" => "<|endoftext|>", "single_word" => false, "lstrip" => false, "rstrip" => false, "normalized" => false, "special" => true },
        obj! { "id" => IM_START_ID as i64, "content" => "<|im_start|>", "single_word" => false, "lstrip" => false, "rstrip" => false, "normalized" => false, "special" => true },
        obj! { "id" => EOS_ID as i64, "content" => "<|im_end|>", "single_word" => false, "lstrip" => false, "rstrip" => false, "normalized" => false, "special" => true },
    ]);

    let split_pre = obj! {
        "type" => "Split",
        "pattern" => obj! { "Regex" => "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" },
        "behavior" => "Isolated",
        "invert" => false,
    };
    let byte_level = obj! {
        "type" => "ByteLevel",
        "add_prefix_space" => false,
        "trim_offsets" => false,
        "use_regex" => false,
    };

    obj! {
        "version" => "1.0",
        "truncation" => Json::Null,
        "padding" => Json::Null,
        "added_tokens" => added,
        "normalizer" => obj! { "type" => "NFC" },
        "pre_tokenizer" => obj! { "type" => "Sequence", "pretokenizers" => Json::Array(vec![split_pre, byte_level.clone()]) },
        "post_processor" => byte_level.clone(),
        "decoder" => byte_level,
        "model" => obj! {
            "type" => "BPE",
            "dropout" => Json::Null,
            "unk_token" => Json::Null,
            "continuing_subword_prefix" => "",
            "end_of_word_suffix" => "",
            "fuse_unk" => false,
            "byte_fallback" => false,
            "ignore_merges" => true,
            "vocab" => Json::Object(vocab),
            "merges" => Json::Array(merges_json),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_engine::model::{Controls, Model, Record, Trace};

    #[test]
    fn ensure_generates_runnable_qwen2_demo_model() {
        let dir = ensure().expect("generate built-in demo model");
        assert_eq!(dir, demo_dir());
        assert!(is_ready(&dir));
        // Second call hits the fast path without regenerating.
        let again = ensure().expect("second ensure");
        assert_eq!(again, dir);

        let source = modeldive_core::open(&dir).expect("open demo source");
        let model = Model::load(source.as_ref(), &|_, _| {}).expect("load demo Qwen2");
        assert_eq!(model.layers(), LAYERS);
        assert_eq!(model.hidden, HIDDEN);
        assert_eq!(model.vocab, VOCAB);
        assert_eq!(model.blocks[0].attention.heads, HEADS);
        assert_eq!(model.blocks[0].attention.kv_heads, KV_HEADS);
        assert!(modeldive_engine::train::engine_grad::supported(&model));

        let tok = modeldive_engine::Tokenizer::open(&dir).expect("open demo tokenizer");
        assert_eq!(tok.vocab_size(), VOCAB);
        let prompt = "The capital of France is";
        let ids = tok.encode(prompt);
        assert_eq!(ids.len(), 5, "expected 5 clean word tokens for demo prompt, got {ids:?}");
        assert_eq!(tok.decode(&ids, true), prompt);

        let mut cache = model.new_cache();
        let mut trace = Trace::default();
        let rec = Record { attention: true, states: true, ..Record::default() };
        let logits = model.forward(&ids, &mut cache, &Controls::default(), rec, &mut trace).expect("demo forward");
        assert_eq!(logits.len(), ids.len() * VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()), "logits must be finite");
        assert_eq!(trace.attention.len(), LAYERS);
        for attn in &trace.attention {
            assert!(!attn.is_empty() && attn.iter().all(|v| v.is_finite()));
        }
    }
}
