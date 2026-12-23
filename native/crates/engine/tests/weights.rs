//! Weights tools: quantisers bit-exact with llama.cpp's libggml (fixtures from
//! `research/test-models/quant_ref.py fixtures`), round-trip error bounds, streaming under a small
//! memory cap, GGUF writing and reading back, metadata validation, imatrix files, merges and LoRA.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Json};
use modeldive_engine::weights::gguf_file::GgufFile;
use modeldive_engine::weights::quants::{dequantize, quantize, QType};
use modeldive_engine::weights::st_write::{Decl, Dtype, StWriter};
use modeldive_engine::weights::{franken, imatrix, input::Input, lora, merge, ops, quantize as q, st_write, tools};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/weights")
}

fn f32s(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("modeldive-weights-{}-{name}", std::process::id()));
    std::fs::remove_dir_all(&d).ok();
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn quantisers_are_bit_exact_with_libggml() {
    let x = f32s(&fixtures().join("x.f32"));
    let im = f32s(&fixtures().join("imatrix.f32"));
    let cols = 512;
    let mut checked = 0;
    for t in QType::ALL {
        if matches!(t, QType::F32 | QType::F16 | QType::BF16) {
            continue;
        }
        for with_im in [false, true] {
            let file = fixtures().join(format!("{}{}.bin", t.name(), if with_im { ".im" } else { "" }));
            let Ok(want) = std::fs::read(&file) else { continue };
            let got = quantize(t, &x, cols, with_im.then_some(&im[..]));
            assert_eq!(got.len(), want.len(), "{} size", t.name());
            let (_, b) = t.block();
            let bad = got.chunks(b).zip(want.chunks(b)).filter(|(a, w)| a != w).count();
            assert_eq!(bad, 0, "{} (imatrix {with_im}): {bad} blocks differ from libggml", t.name());
            checked += 1;
        }
    }
    assert!(checked >= 36, "only {checked} fixture files");
}

fn gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f64 + 0.5) / (1u64 << 24) as f64
    };
    (0..n).map(|_| ((-2.0 * next().ln()).sqrt() * (std::f64::consts::TAU * next()).cos()) as f32 * 0.02).collect()
}

#[test]
fn round_trips_stay_within_each_formats_bound() {
    let cols = 1024;
    let x = gaussian(cols * 32, 3);
    // Q8_0: every value within half a step (plus the half-precision rounding of the scale).
    let qd = quantize(QType::Q8_0, &x, cols, None);
    let mut back = Vec::new();
    dequantize(QType::Q8_0, &qd, &mut back);
    for (blk, (xb, yb)) in x.chunks(32).zip(back.chunks(32)).enumerate() {
        let d = xb.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
        for (a, b) in xb.iter().zip(yb) {
            // Half a step, plus the scale's half-precision rounding (≤ 2^-11 relative) times 127 levels.
            assert!((a - b).abs() <= d * (0.5 + 127.0 / 2048.0) + 1e-9, "Q8_0 block {blk}: {a} vs {b} (step {d})");
        }
    }
    // The others: relative RMS error under what their bit widths allow for gaussian weights
    // (uniform-noise estimate step/√12 with the block's range over the levels, with slack).
    for (t, limit) in [(QType::Q6K, 0.02), (QType::Q5K, 0.04), (QType::Q4K, 0.08), (QType::Q3K, 0.17), (QType::Q2K, 0.36), (QType::IQ4NL, 0.08), (QType::IQ4XS, 0.08), (QType::Q4_0, 0.1), (QType::Q5_1, 0.04)] {
        let qd = quantize(t, &x, cols, None);
        assert_eq!(qd.len(), t.row_bytes(cols) * 32);
        let mut back = Vec::new();
        dequantize(t, &qd, &mut back);
        let num: f64 = x.iter().zip(&back).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = x.iter().map(|a| (*a as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        assert!(rel < limit, "{}: relative RMS error {rel} over {limit}", t.name());
    }
}

/// A small Qwen2-shaped model written with our own safetensors writer.
fn tiny_model(dir: &Path, seed: u64) {
    let (h, inter, layers, heads, kv, vocab) = (256usize, 512usize, 2usize, 4usize, 2usize, 280usize);
    let hd = h / heads;
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = vec![("model.embed_tokens.weight".into(), vec![vocab as u64, h as u64], gaussian(vocab * h, seed))];
    for l in 0..layers {
        let p = format!("model.layers.{l}.");
        let mut add = |n: &str, shape: Vec<u64>, k: u64| {
            let numel: u64 = shape.iter().product();
            let v = if n.contains("norm") { vec![1.0; numel as usize] } else { gaussian(numel as usize, seed * 100 + k).iter().map(|v| v * 3.0).collect() };
            tensors.push((format!("{p}{n}"), shape, v));
        };
        add("input_layernorm.weight", vec![h as u64], 1);
        add("self_attn.q_proj.weight", vec![(heads * hd) as u64, h as u64], 2);
        add("self_attn.q_proj.bias", vec![(heads * hd) as u64], 3);
        add("self_attn.k_proj.weight", vec![(kv * hd) as u64, h as u64], 4);
        add("self_attn.k_proj.bias", vec![(kv * hd) as u64], 5);
        add("self_attn.v_proj.weight", vec![(kv * hd) as u64, h as u64], 6);
        add("self_attn.v_proj.bias", vec![(kv * hd) as u64], 7);
        add("self_attn.o_proj.weight", vec![h as u64, (heads * hd) as u64], 8);
        add("post_attention_layernorm.weight", vec![h as u64], 9);
        add("mlp.gate_proj.weight", vec![inter as u64, h as u64], 10);
        add("mlp.up_proj.weight", vec![inter as u64, h as u64], 11);
        add("mlp.down_proj.weight", vec![h as u64, inter as u64], 12);
    }
    tensors.push(("model.norm.weight".into(), vec![h as u64], vec![1.0; h]));
    let decls: Vec<Decl> = tensors.iter().map(|(n, s, _)| Decl::new(n, s, Dtype::BF16)).collect();
    let mut w = StWriter::create(&dir.join("model.safetensors"), decls, &[("format".into(), "pt".into())]).unwrap();
    for (_, _, v) in &tensors {
        let mut b = Vec::new();
        Dtype::BF16.encode(v, &mut b);
        w.tensor(&b).unwrap();
    }
    w.finish().unwrap();
    let config = obj! {
        "architectures" => Json::Array(vec![Json::from("Qwen2ForCausalLM")]), "model_type" => "qwen2", "hidden_size" => h as i64, "intermediate_size" => inter as i64,
        "num_hidden_layers" => layers as i64, "num_attention_heads" => heads as i64, "num_key_value_heads" => kv as i64, "vocab_size" => vocab as i64,
        "max_position_embeddings" => 1024, "rms_norm_eps" => 1e-6, "rope_theta" => 10000.0, "tie_word_embeddings" => true, "eos_token_id" => 279,
    };
    std::fs::write(dir.join("config.json"), config.to_pretty()).unwrap();
    // A byte-level BPE vocabulary: 256 byte symbols + a few specials (no merges).
    let mut vocab_j = Vec::new();
    for (n, b) in (0u32..256).enumerate() {
        let c = match b {
            33..=126 | 161..=172 | 174..=255 => char::from_u32(b).unwrap(),
            _ => {
                let k = (0..b).filter(|x| !matches!(x, 33..=126 | 161..=172 | 174..=255)).count() as u32;
                char::from_u32(256 + k).unwrap()
            }
        };
        vocab_j.push((c.to_string(), Json::Int(n as i64)));
    }
    let tok = obj! {
        "added_tokens" => Json::Array(vec![obj! { "id" => 277, "content" => "<|endoftext|>", "special" => true }, obj! { "id" => 278, "content" => "<|im_start|>", "special" => true }, obj! { "id" => 279, "content" => "<|im_end|>", "special" => true }]),
        "pre_tokenizer" => obj! { "type" => "ByteLevel", "add_prefix_space" => false, "use_regex" => true },
        "decoder" => obj! { "type" => "ByteLevel" },
        "model" => obj! { "type" => "BPE", "vocab" => Json::Object(vocab_j), "merges" => Json::Array(Vec::new()) },
    };
    std::fs::write(dir.join("tokenizer.json"), tok.to_compact()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), obj! { "eos_token" => "<|im_end|>", "chat_template" => "{% for m in messages %}{{ m['content'] }}{% endfor %}" }.to_compact()).unwrap();
}

#[test]
fn quantising_streams_under_a_small_memory_cap() {
    let dir = tmp("stream");
    tiny_model(&dir, 1);
    let input = Input::open(&dir).unwrap();
    let model_bytes = input.in_bytes();
    let mut small = q::Options::new(q::preset("Q4_K_M").unwrap());
    small.chunk_bytes = 16 << 10;
    let a = dir.join("small.gguf");
    let r = q::run(&input, &a, &small, &|_, _| {}).unwrap();
    assert!(r.peak_chunk_bytes <= 16 << 10, "held {} bytes at once", r.peak_chunk_bytes);
    assert!(model_bytes > 40 * (16 << 10), "the model must be much larger than the cap");
    let big = q::Options::new(q::preset("Q4_K_M").unwrap());
    let b = dir.join("big.gguf");
    q::run(&input, &b, &big, &|_, _| {}).unwrap();
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap(), "chunking must not change the bytes");
    // The file reads back: architecture, tokenizer, types by llama.cpp's rules.
    let g = GgufFile::open(&a).unwrap();
    assert_eq!(g.arch(), "qwen2");
    assert!(g.get("tokenizer.ggml.tokens").is_some() && g.get("tokenizer.chat_template").is_some());
    let ty = |n: &str| g.tensors.iter().find(|t| t.name == n).map(|t| t.type_id).unwrap();
    assert_eq!(ty("token_embd.weight"), 14, "tied embeddings take the output's Q6_K");
    assert_eq!(ty("blk.0.attn_q.weight"), 12);
    assert_eq!(ty("blk.0.attn_norm.weight"), 0);
    // And the engine runs it, close to the original.
    let base = modeldive_engine::gguf::open(&dir).unwrap();
    let quant = modeldive_engine::gguf::open(&a).unwrap();
    let mb = modeldive_engine::model::Model::load(base.as_ref(), &|_, _| {}).unwrap();
    let mq = modeldive_engine::model::Model::load(quant.as_ref(), &|_, _| {}).unwrap();
    let ids: Vec<u32> = (0..64).map(|i| (i * 37 % 250) as u32).collect();
    let rep = modeldive_engine::weights::fidelity::compare(&mb, &mq, &ids, &modeldive_engine::weights::fidelity::Options { ctx: 32, max_chunks: 0 }, &|_, _| {}).unwrap();
    let j = rep.to_json();
    assert!(j.get("kld_mean").and_then(Json::as_f64).unwrap() < 0.05, "{}", j.to_compact());
    let same = modeldive_engine::weights::fidelity::compare(&mb, &mb, &ids, &modeldive_engine::weights::fidelity::Options { ctx: 32, max_chunks: 0 }, &|_, _| {}).unwrap().to_json();
    assert!(same.get("kld_max").and_then(Json::as_f64).unwrap() < 1e-9 && same.get("top1_agreement").and_then(Json::as_f64) == Some(1.0));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn requantising_a_gguf_and_recipes_and_cancel() {
    let dir = tmp("requant");
    tiny_model(&dir, 2);
    let f16 = dir.join("f16.gguf");
    ops::run("quantize", &obj! { "input" => dir.to_str().unwrap(), "output" => f16.to_str().unwrap(), "preset" => "F16" }, &|_, _| {}).unwrap();
    let out = dir.join("q.gguf");
    let rec = obj! { "preset" => "Q5_K_M", "overrides" => Json::Array(vec![obj! { "pattern" => "blk.*.ffn_down.weight", "type" => "Q8_0" }]) };
    let r = ops::run("quantize", &obj! { "input" => f16.to_str().unwrap(), "output" => out.to_str().unwrap(), "recipe" => rec }, &|_, _| {}).unwrap();
    assert!(r.get("out_bytes").and_then(Json::as_i64).unwrap() > 0);
    let g = GgufFile::open(&out).unwrap();
    assert_eq!(g.tensors.iter().find(|t| t.name == "blk.1.ffn_down.weight").unwrap().type_id, 8);
    assert_eq!(g.get("general.file_type").and_then(|v| v.as_i64()), Some(17));
    // A cancelled job leaves no file behind.
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let _g = modeldive_core::stop::install(flag);
    let gone = dir.join("cancelled.gguf");
    assert!(ops::run("quantize", &obj! { "input" => f16.to_str().unwrap(), "output" => gone.to_str().unwrap(), "preset" => "Q4_K_M" }, &|_, _| {}).is_err());
    assert!(!gone.exists() && !gone.with_extension("gguf.part").exists());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn metadata_edits_are_validated() {
    let dir = tmp("meta");
    tiny_model(&dir, 3);
    let g1 = dir.join("a.gguf");
    ops::run("quantize", &obj! { "input" => dir.to_str().unwrap(), "output" => g1.to_str().unwrap(), "preset" => "Q8_0" }, &|_, _| {}).unwrap();
    let g2 = dir.join("b.gguf");
    let e = tools::Edits { set: vec![("general.name".into(), "Edited".into()), ("qwen2.context_length".into(), "4096".into())], rename: vec![("output_norm.weight".into(), "output_norm.weight".into())], strip: vec![], remove: vec![], shard_bytes: 0 };
    tools::gguf_rewrite(&g1, &g2, &e, &|_, _| {}).unwrap();
    let g = GgufFile::open(&g2).unwrap();
    assert_eq!(g.get("general.name").and_then(|v| v.as_str()), Some("Edited"));
    assert_eq!(g.get("qwen2.context_length").and_then(|v| v.as_i64()), Some(4096));
    // A number key given text, two tensors with one name, a too-long name: refused.
    let bad = tools::Edits { set: vec![("qwen2.context_length".into(), "many".into())], ..Default::default() };
    assert!(tools::gguf_rewrite(&g1, &dir.join("c.gguf"), &bad, &|_, _| {}).is_err());
    let clash = tools::Edits { rename: vec![("blk.0.attn_q.weight".into(), "blk.0.attn_k.weight".into())], ..Default::default() };
    assert!(tools::gguf_rewrite(&g1, &dir.join("c.gguf"), &clash, &|_, _| {}).is_err());
    let long = tools::Edits { rename: vec![("blk.0.attn_q.weight".into(), "x".repeat(70))], ..Default::default() };
    assert!(tools::gguf_rewrite(&g1, &dir.join("c.gguf"), &long, &|_, _| {}).is_err());
    // Split into parts and merge back: the same tensors byte for byte.
    let split = tools::Edits { shard_bytes: 400 << 10, ..Default::default() };
    let r = tools::gguf_rewrite(&g1, &dir.join("parts.gguf"), &split, &|_, _| {}).unwrap();
    let files = r.get("files").and_then(Json::as_array).unwrap().to_vec();
    assert!(files.len() > 1);
    let merged = dir.join("merged.gguf");
    tools::gguf_rewrite(Path::new(files[0].as_str().unwrap()), &merged, &tools::Edits::default(), &|_, _| {}).unwrap();
    let (a, b) = (GgufFile::open(&g1).unwrap(), GgufFile::open(&merged).unwrap());
    assert_eq!(a.tensors.len(), b.tensors.len());
    let (mut fa, mut fb) = (std::fs::File::open(&g1).unwrap(), std::fs::File::open(&merged).unwrap());
    for (x, y) in a.tensors.iter().zip(&b.tensors) {
        assert_eq!(x.name, y.name);
        assert_eq!(a.read_tensor(&mut fa, x).unwrap(), b.read_tensor(&mut fb, y).unwrap());
    }
    // GGUF → safetensors (dequantised) under Hugging Face names, and safetensors shards.
    let st = dir.join("st");
    let r = tools::to_safetensors(&g1, &st, Some(Dtype::F32), &tools::Edits { shard_bytes: 1 << 20, ..Default::default() }, &|_, _| {}).unwrap();
    assert!(r.get("files").and_then(Json::as_array).unwrap().len() > 1);
    let back = modeldive_core::open(&st).unwrap();
    assert!(back.info("model.layers.0.self_attn.q_proj.weight").is_ok());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn imatrix_files_round_trip_in_both_formats() {
    let dir = tmp("imatrix");
    let mut m = imatrix::Imatrix { chunks: 3, chunk_size: 8, dataset: "calib.txt".into(), ..Default::default() };
    m.entries.insert("blk.0.attn_q.weight".into(), imatrix::Entry { sums: vec![1.0, 4.0, 9.0], count: 24 });
    for name in ["m.dat", "m.gguf"] {
        let p = dir.join(name);
        m.save(&p).unwrap();
        let back = imatrix::Imatrix::load(&p).unwrap();
        let w = back.weights();
        let v = &w["blk.0.attn_q.weight"];
        // Means of x² per column survive (the .dat stores mean · ncall over ncall calls).
        for (a, b) in v.iter().zip([1.0 / 24.0, 4.0 / 24.0, 9.0 / 24.0]) {
            assert!((a - b).abs() < 1e-6, "{name}: {v:?}");
        }
        assert_eq!(back.dataset, "calib.txt");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn merge_formulas() {
    let o = |method, models: Vec<(String, f32)>| merge::Options { method, models, base: None, t: 0.3, density: 0.5, normalize: true, seed: 1, dtype: None };
    let a = vec![1.0f32, 0.0, 2.0, -1.0];
    let b = vec![0.0f32, 1.0, 2.0, 1.0];
    let lin = merge::merge_tensor(&o(merge::Method::Linear, vec![("a".into(), 1.0), ("b".into(), 3.0)]), "t", &[a.clone(), b.clone()], None);
    assert_eq!(lin, vec![0.25, 0.75, 2.0, 0.5]);
    let s0 = merge::slerp(0.0, &a, &b);
    assert!(s0.iter().zip(&a).all(|(x, y)| (x - y).abs() < 1e-6));
    let s1 = merge::slerp(1.0, &a, &b);
    assert!(s1.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6));
    // TIES by hand: deltas from base 0; keep the top half by magnitude; vote on signs.
    let base = vec![0.0f32; 4];
    let m1 = vec![3.0f32, -1.0, 0.5, 2.0];
    let m2 = vec![-1.0f32, -2.0, 0.1, 3.0];
    let mut ties = o(merge::Method::Ties, vec![("a".into(), 1.0), ("b".into(), 1.0)]);
    ties.base = Some("base".into());
    let y = merge::merge_tensor(&ties, "t", &[m1, m2], Some(&base));
    // m1 keeps 3, 2; m2 keeps -2, 3. Signs: +3, -2, 0, +5 → mean of agreeing entries.
    assert_eq!(y, vec![3.0, -2.0, 0.0, 2.5]);
}

#[test]
fn lora_extract_merge_and_resize() {
    let (out, cin, r) = (48usize, 32usize, 4usize);
    let bm = gaussian(out * r, 5);
    let am = gaussian(r * cin, 6);
    let mut d = vec![0f32; out * cin];
    lora::add_product(&mut d, &bm, &am, out, r, cin, 1.0);
    let (a, b, sv, err) = lora::low_rank(&d, out, cin, r);
    assert!(err < 1e-3, "rank-{r} change recovered with error {err}");
    assert!(sv[r] < sv[0] * 1e-3);
    let mut back = vec![0f32; out * cin];
    lora::add_product(&mut back, &b, &a, out, r, cin, 1.0);
    let rel = (d.iter().zip(&back).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / d.iter().map(|x| (*x as f64).powi(2)).sum::<f64>()).sqrt();
    assert!(rel < 1e-3, "{rel}");
    // Lower rank: the error equals the dropped singular values' share (Eckart–Young).
    let (_, _, sv2, err2) = lora::low_rank(&d, out, cin, 2);
    let want = (sv2[2..].iter().map(|s| s * s).sum::<f64>() / sv2.iter().map(|s| s * s).sum::<f64>()).sqrt();
    assert!((err2 - want).abs() < 1e-6);
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

fn snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    names(dir).into_iter().filter(|n| dir.join(n).is_file()).map(|n| (n.clone(), std::fs::read(dir.join(n)).unwrap())).collect()
}

fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

#[test]
fn no_operation_writes_onto_its_own_input() {
    let root = tmp("onto-itself");
    let (a, b) = (root.join("a"), root.join("b"));
    std::fs::create_dir_all(&a).unwrap();
    std::fs::create_dir_all(&b).unwrap();
    tiny_model(&a, 11);
    tiny_model(&b, 12);
    let gguf = root.join("m.gguf");
    ops::run("quantize", &obj! { "input" => text(&a), "output" => text(&gguf), "preset" => "F16" }, &|_, _| {}).unwrap();
    let sharded = root.join("sharded");
    ops::run("cast", &obj! { "input" => text(&a), "output" => text(&sharded), "shard_size" => 400 << 10 }, &|_, _| {}).unwrap();
    assert!(names(&sharded).len() > 4);
    let before: Vec<_> = [&root, &a, &b, &sharded].iter().map(|d| snapshot(d)).collect();
    let models = |x: &Path, y: &Path| Json::Array(vec![Json::Str(text(x)), Json::Str(text(y))]);
    let shard = names(&sharded).into_iter().find(|n| n.contains("-of-")).unwrap();
    for (op, args) in [
        ("quantize", obj! { "input" => text(&gguf), "output" => text(&gguf), "preset" => "Q2_K" }),
        ("quantize", obj! { "input" => text(&gguf), "output" => text(&root.join("new/../m.gguf")), "preset" => "Q8_0" }),
        ("cast", obj! { "input" => text(&gguf), "output" => text(&gguf), "dtype" => "BF16" }),
        ("meta_edit", obj! { "input" => text(&gguf), "output" => text(&gguf) }),
        ("cast", obj! { "input" => text(&a), "output" => text(&a), "dtype" => "F16" }),
        ("cast", obj! { "input" => text(&sharded), "output" => text(&sharded), "dtype" => "F16" }),
        ("cast", obj! { "input" => text(&sharded.join(&shard)), "output" => text(&sharded.join("model.safetensors")), "dtype" => "F16" }),
        ("mlx", obj! { "input" => text(&a), "output" => text(&a) }),
        ("hfquant", obj! { "input" => text(&a), "output" => text(&a), "method" => "rtn" }),
        ("merge", obj! { "models" => models(&a, &b), "output" => text(&b) }),
        ("merge", obj! { "models" => models(&a, &b), "output" => text(&b.join("merged.safetensors")) }),
        ("imatrix", obj! { "model" => text(&gguf), "output" => text(&gguf) }),
    ] {
        let e = ops::run(op, &args, &|_, _| {}).unwrap_err().to_string();
        assert!(e.contains("would overwrite"), "{op} {}: {e}", args.to_compact());
    }
    let slices = [franken::Slice { model: a.clone(), start: 0, end: 1 }];
    assert!(franken::run(&slices, &a, &|_, _| {}, &mut |_| {}).unwrap_err().to_string().contains("would overwrite"));
    let after: Vec<_> = [&root, &a, &b, &sharded].iter().map(|d| snapshot(d)).collect();
    assert!(before == after, "a refused operation must not touch any file");
    // Beside the input under another name is fine, and an earlier output may be replaced.
    for _ in 0..2 {
        ops::run("quantize", &obj! { "input" => text(&a), "output" => text(&a.join("q.gguf")), "preset" => "Q8_0" }, &|_, _| {}).unwrap();
        ops::run("cast", &obj! { "input" => text(&gguf), "output" => text(&root.join("out")), "dtype" => "F16" }, &|_, _| {}).unwrap();
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_new_export_replaces_the_shards_of_the_last_one() {
    let root = tmp("re-export");
    let (src, out) = (root.join("src"), root.join("out"));
    std::fs::create_dir_all(&src).unwrap();
    tiny_model(&src, 21);
    let cast = |dtype: &str, shard: i64| ops::run("cast", &obj! { "input" => text(&src), "output" => text(&out), "dtype" => dtype, "shard_size" => shard }, &|_, _| {});
    let weights = || names(&out).into_iter().filter(|n| n.contains("safetensors")).collect::<Vec<_>>();
    cast("F32", 400 << 10).unwrap();
    let many = weights().len();
    assert!(many > 3 && out.join("model.safetensors.index.json").exists());
    std::fs::write(out.join("model-notes.safetensors.txt"), "mine").unwrap();
    // Fewer shards, then a single file: only the last export is left, and the user's own file.
    let r = cast("F32", 1 << 20).unwrap();
    assert!(weights().len() < many && !r.get("removed").and_then(Json::as_array).unwrap().is_empty());
    let index = Json::parse(&std::fs::read_to_string(out.join("model.safetensors.index.json")).unwrap()).unwrap();
    let Some(Json::Object(map)) = index.get("weight_map") else { panic!("no weight map") };
    assert!(map.iter().all(|(_, f)| out.join(f.as_str().unwrap()).exists()));
    cast("BF16", 0).unwrap();
    assert_eq!(weights(), ["model-notes.safetensors.txt", "model.safetensors"]);
    let now = modeldive_core::open(&out).unwrap();
    assert!(now.tensors().iter().all(|t| t.dtype == "bfloat16"), "the old weights must not be read any more");
    // Shards beside a single file of the same name would be shadowed by it.
    let e = cast("F32", 400 << 10).unwrap_err().to_string();
    assert!(e.contains("already exists"), "{e}");
    assert_eq!(weights(), ["model-notes.safetensors.txt", "model.safetensors"]);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn another_sharded_model_in_the_folder_is_never_touched() {
    let root = tmp("foreign-shards");
    let (src, out) = (root.join("src"), root.join("download"));
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    tiny_model(&src, 22);
    std::fs::write(out.join("model-00001-of-00002.safetensors"), "a").unwrap();
    std::fs::write(out.join("model-00002-of-00002.safetensors"), "b").unwrap();
    // As the Hub's files have it, and one that is not even JSON.
    for index in [r#"{"metadata":{"total_size":2},"weight_map":{"x":"model-00001-of-00002.safetensors","y":"model-00002-of-00002.safetensors"}}"#, "{"] {
        std::fs::write(out.join("model.safetensors.index.json"), index).unwrap();
        let before = snapshot(&out);
        for shard in [0i64, 400 << 10] {
            let e = ops::run("cast", &obj! { "input" => text(&src), "output" => text(&out), "dtype" => "F32", "shard_size" => shard }, &|_, _| {}).unwrap_err().to_string();
            assert!(e.contains("belongs to another sharded model"), "{e}");
            assert!(snapshot(&out) == before);
        }
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_cancelled_sharded_export_leaves_the_folder_as_it_was() {
    use st_write::ShardedStWriter;
    let root = tmp("cancelled-shards");
    let file = root.join("model.safetensors");
    let decl = |n: &str| vec![Decl::new(n, &[4], Dtype::F32)];
    let write = |fill: u8, stop_after: usize| {
        let mut w = ShardedStWriter::create(&file, vec![decl("a"), decl("b"), decl("c")], Vec::new(), 16).unwrap();
        for _ in 0..stop_after {
            w.tensor(&[fill; 16]).unwrap();
        }
        w
    };
    assert_eq!(write(1, 3).finish().unwrap().files.len(), 3);
    let before = snapshot(&root);
    assert_eq!(before.len(), 4);
    // Dropped with two shards complete, and stopped in `finish` for want of the third.
    drop(write(2, 2));
    assert!(snapshot(&root) == before);
    assert!(write(2, 2).finish().is_err());
    assert!(snapshot(&root) == before, "neither the originals nor an index may change, and no parts stay");
    // Publishing fails at the second shard (a folder is in the way): the first stays published.
    let second = root.join("model-00002-of-00003.safetensors");
    std::fs::remove_file(&second).unwrap();
    std::fs::create_dir_all(second.join("in the way")).unwrap();
    assert!(write(3, 3).finish().is_err());
    assert!(std::fs::read(root.join("model-00001-of-00003.safetensors")).unwrap().ends_with(&[3; 16]));
    assert!(std::fs::read(root.join("model-00003-of-00003.safetensors")).unwrap().ends_with(&[1; 16]));
    assert!(!names(&root).iter().any(|n| n.ends_with(".part")));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn dotted_names_are_folders_with_their_own_config() {
    let root = tmp("dotted");
    let (a, b) = (root.join("Qwen2.5-1.5B"), root.join("Other-0.5B"));
    std::fs::create_dir_all(&a).unwrap();
    std::fs::create_dir_all(&b).unwrap();
    tiny_model(&a, 31);
    tiny_model(&b, 32);
    let out = root.join("converted");
    let list = Json::Array(vec![Json::Str(text(&a)), Json::Str(text(&a))]);
    ops::run("cast", &obj! { "input" => text(&a), "output" => text(&out.join("Qwen2.5-1.5B-f16")), "dtype" => "F16" }, &|_, _| {}).unwrap();
    ops::run("merge", &obj! { "models" => list, "output" => text(&out.join("Qwen2.5-1.5B-linear")) }, &|_, _| {}).unwrap();
    franken::run(&[franken::Slice { model: b.clone(), start: 0, end: 1 }], &out.join("Other-0.5B-short"), &|_, _| {}, &mut |_| {}).unwrap();
    assert_eq!(names(&out), ["Other-0.5B-short", "Qwen2.5-1.5B-f16", "Qwen2.5-1.5B-linear"], "nothing beside the folders");
    for (folder, layers) in [("Qwen2.5-1.5B-f16", 2), ("Qwen2.5-1.5B-linear", 2), ("Other-0.5B-short", 1)] {
        assert!(out.join(folder).join("model.safetensors").is_file() && out.join(folder).join("tokenizer.json").is_file());
        let s = modeldive_core::open(&out.join(folder)).unwrap();
        assert_eq!(s.config().get("num_hidden_layers").and_then(Json::as_i64), Some(layers), "{folder}");
    }
    // A name ending in .safetensors is still one file.
    ops::run("cast", &obj! { "input" => text(&a), "output" => text(&out.join("one/v1.5.safetensors")), "dtype" => "F16" }, &|_, _| {}).unwrap();
    assert!(out.join("one/v1.5.safetensors").is_file());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_cast_says_what_it_narrowed_and_skipped() {
    let root = tmp("narrowed");
    let src = root.join("in.safetensors");
    // Written by hand: a float64, a type ModelDive cannot read, and a float32.
    let header = r#"{"d":{"dtype":"F64","shape":[2],"data_offsets":[0,16]},"odd":{"dtype":"X99","shape":[4],"data_offsets":[16,20]},"f":{"dtype":"F32","shape":[1],"data_offsets":[20,24]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend([1.5f64, -2.0].iter().flat_map(|v| v.to_le_bytes()));
    file.extend([0u8; 4]);
    file.extend(3f32.to_le_bytes());
    std::fs::write(&src, file).unwrap();
    let list = |r: &Json, k: &str| r.get(k).and_then(Json::as_array).unwrap().to_vec();
    let r = ops::run("cast", &obj! { "input" => text(&src), "output" => text(&root.join("keep")) }, &|_, _| {}).unwrap();
    assert_eq!(list(&r, "float64_as_float32"), [Json::from("d")]);
    let skipped = list(&r, "skipped");
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].get("name").and_then(Json::as_str), Some("odd"));
    let named = ops::run("cast", &obj! { "input" => text(&src), "output" => text(&root.join("s")), "strip" => "odd" }, &|_, _| {}).unwrap();
    assert!(list(&named, "skipped").is_empty(), "left out on request");
    let back = modeldive_core::open(&root.join("keep")).unwrap();
    assert_eq!(back.read_range("d", 0, 2).unwrap(), [1.5, -2.0]);
    // Asked for by name, float32 is no surprise.
    let r = ops::run("cast", &obj! { "input" => text(&src), "output" => text(&root.join("f32")), "dtype" => "F32" }, &|_, _| {}).unwrap();
    assert!(list(&r, "float64_as_float32").is_empty());
    std::fs::remove_dir_all(&root).ok();
}
