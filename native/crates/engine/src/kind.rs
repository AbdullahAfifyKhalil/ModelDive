//! What kind of model a path holds, so the interface can choose what to show: a text generator
//! (the `model` engine), a translator (`seq2seq`), speech recognition (`whisper`) or a vision
//! encoder (`vision`).
//!
//! Only configuration files and headers are read, never the weights, so this is instant.

use std::path::{Path, PathBuf};

use modeldive_core::Json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// A decoder-only language model, run by `model::Model`.
    TextGeneration,
    /// An encoder-decoder translation model, run by `seq2seq::Seq2Seq`.
    Translation,
    /// Speech to text, run by `whisper::Whisper`.
    SpeechToText,
    /// An encoder-only text model (BERT family, embedders, rerankers), run by `encoder::Encoder`.
    Encoder,
    /// A picture encoder, run by `vision::Vision`.
    VisionEncoder,
    /// A general network (CNN, LSTM, MLP, autoencoder…), run by `graph::Network`.
    Network(crate::graph::Family),
    /// Text to speech (VITS / MMS-TTS), run by `vits::Vits`.
    TextToSpeech,
    /// A latent diffusion pipeline (Stable Diffusion 1.x / 2.x / XL), run by `sd_pipe::Pipeline`.
    ImageGeneration,
    /// A reinforcement-learning policy (SB3 zip, CleanRL state dict), run by `rl_policy::Policy`
    /// in the built-in environments of `rl_env`.
    Policy,
    /// A time-series forecaster (PatchTST, TimeSeriesTransformer, Informer, Autoformer, Chronos,
    /// Chronos-Bolt), run by `ts::Forecaster`.
    Forecaster,
    /// A graph neural network (PyTorch Geometric GCN / GraphSAGE / GAT / GIN), run by `gnn::Gnn`.
    Gnn,
    /// A GAN generator / discriminator (DCGAN, StyleGAN2) or a normalising flow (Glow, RealNVP),
    /// run by `gen::Gen`.
    Generative,
    /// A recommender (matrix factorisation, two-tower, NeuMF, Wide & Deep, DeepFM, DCN-v2,
    /// SASRec, BERT4Rec), run by `rec::Rec`.
    Recommender,
    /// Nothing ModelDive can run (it can still be opened and inspected).
    Unknown,
}

impl ModelKind {
    /// A short name for the kind.
    pub fn title(self) -> &'static str {
        match self {
            ModelKind::TextGeneration => "Text generation",
            ModelKind::Translation => "Translation",
            ModelKind::SpeechToText => "Speech to text",
            ModelKind::Encoder => "Text encoder",
            ModelKind::VisionEncoder => "Vision encoder",
            ModelKind::Network(_) => "Neural network",
            ModelKind::ImageGeneration => "Image generation",
            ModelKind::TextToSpeech => "Text to speech",
            ModelKind::Policy => "Reinforcement-learning policy",
            ModelKind::Forecaster => "Time-series forecaster",
            ModelKind::Gnn => "Graph neural network",
            ModelKind::Generative => "GAN or normalising flow",
            ModelKind::Recommender => "Recommender",
            ModelKind::Unknown => "Not runnable",
        }
    }
}

/// The kind of a model, with a sentence about it for the interface.
#[derive(Debug, Clone)]
pub struct Detected {
    pub kind: ModelKind,
    pub description: String,
    /// The paradigm registry's verdict from the folder's small files (config, model_index,
    /// modules, adapter config, model card). Add an opened source's tensors and metadata with
    /// `family::add_source` + `family::detect_from` for a finer answer.
    pub family: crate::family::Match,
}

fn detected(kind: ModelKind, description: impl Into<String>) -> Detected {
    let family = crate::family::Match { family: crate::family::unknown(), confidence: 0.0, evidence: Vec::new(), against: Vec::new() };
    Detected { kind, description: description.into(), family }
}

fn read_json(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

fn int(c: &Json, key: &str) -> Option<i64> {
    c.get(key).and_then(Json::as_i64)
}

/// Decide what a model file or folder is: the runner kind and the family from the registry.
pub fn detect(path: &Path) -> Detected {
    let mut d = detect_kind(path);
    let evidence = crate::family::evidence_for_path(path);
    d.family = crate::family::detect_from(&evidence);
    if d.kind == ModelKind::Forecaster {
        d.family = crate::family::Match { family: crate::family::by_id("time-series"), confidence: 1.0, evidence: vec![crate::family::Clue { source: "config.json", value: d.description.clone(), family: "time-series", weight: 1.0 }], against: Vec::new() };
    }
    if d.kind == ModelKind::Gnn {
        d.family = crate::family::Match { family: crate::family::by_id("gnn"), confidence: 1.0, evidence: vec![crate::family::Clue { source: "file layout", value: d.description.clone(), family: "gnn", weight: 1.0 }], against: Vec::new() };
    }
    if d.kind == ModelKind::Recommender {
        d.family = crate::family::Match { family: crate::family::by_id("recommender"), confidence: 1.0, evidence: vec![crate::family::Clue { source: "file layout", value: d.description.clone(), family: "recommender", weight: 1.0 }], against: Vec::new() };
    }
    if d.kind == ModelKind::Generative {
        let id = if d.description.starts_with("Glow") || d.description.starts_with("RealNVP") { "flow" } else { "gan" };
        d.family = crate::family::Match { family: crate::family::by_id(id), confidence: 1.0, evidence: vec![crate::family::Clue { source: "file layout", value: d.description.clone(), family: id, weight: 1.0 }], against: Vec::new() };
    }
    if d.kind == ModelKind::Policy {
        d.family = crate::family::Match { family: crate::family::by_id("rl-policy"), confidence: 1.0, evidence: vec![crate::family::Clue { source: "file layout", value: "Stable-Baselines3 / CleanRL policy".into(), family: "rl-policy", weight: 1.0 }], against: Vec::new() };
    }
    d
}

fn detect_kind(path: &Path) -> Detected {
    let folder: PathBuf = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    let file_name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();

    // CTranslate2 (faster-whisper and converted translation models).
    let ct2 = if path.is_file() { path.to_path_buf() } else { folder.join("model.bin") };
    if ct2.is_file() && modeldive_core::readers::ctranslate2::CTranslate2Source::is_ctranslate2(&ct2) {
        let spec = modeldive_core::readers::ctranslate2::CTranslate2Source::open(&ct2).ok().and_then(|s| {
            use modeldive_core::Source;
            s.metadata().get("spec").and_then(Json::as_str).map(str::to_string)
        });
        let config = read_json(&folder.join("config.json"));
        return match spec.as_deref() {
            Some("WhisperSpec") => {
                let languages = config.get("lang_ids").and_then(Json::as_array).map_or(0, |a| a.len());
                detected(ModelKind::SpeechToText, format!("Whisper speech recognition (CTranslate2), {languages} languages"))
            }
            Some(other) => detected(ModelKind::Unknown, format!("CTranslate2 model ({other}); only Whisper models in this format can run")),
            None => detected(ModelKind::Unknown, "A CTranslate2 model that could not be read"),
        };
    }

    // Stable-Baselines3 policy zip (policy.pth + data).
    if path.is_file() && file_name.ends_with(".zip") && crate::rl_policy::is_policy_zip(path) {
        let what = crate::rl_policy::Policy::open(path).map(|p| p.describe()).unwrap_or_else(|e| e.to_string());
        return detected(ModelKind::Policy, format!("Stable-Baselines3 {what}"));
    }

    // Stable Diffusion: a diffusers folder (model_index.json) or a single-file LDM checkpoint.
    if crate::sd_flowpipe::supports(path) {
        return detected(ModelKind::ImageGeneration, "Rectified-flow diffusion transformer (Stable Diffusion 3 / Flux: MMDiT, CLIP + T5 text encoders, 16-channel VAE, flow-matching sampler)");
    }
    if crate::sd_pipe::supports(path) {
        return detected(ModelKind::ImageGeneration, "Stable Diffusion pipeline (UNet, VAE, CLIP text encoder, sampler)");
    }

    // Recommenders: MF / two-tower / NeuMF / Wide & Deep / DeepFM / DCN-v2 / SASRec / BERT4Rec
    // parameter names, or an ONNX graph fed `user` + `item` or `seq`.
    if path.is_file() && [".pt", ".pth", ".onnx", ".bin", ".ckpt"].iter().any(|e| file_name.ends_with(e)) {
        if let Some(d) = rec_file(path) {
            return d;
        }
    }
    // GANs and normalising flows: StyleGAN2 / Glow / RealNVP tensor names, DCGAN-style
    // generator or discriminator classes, or a `<stem>.gen.json` sidecar.
    if path.is_file() && [".pt", ".pth", ".onnx", ".ckpt"].iter().any(|e| file_name.ends_with(e)) && crate::gen::looks_generative(path) {
        let what = crate::gen::Gen::open(path).map(|g| g.describe()).unwrap_or_else(|e| e.to_string());
        return detected(ModelKind::Generative, what);
    }
    // Graph neural networks: torch_geometric classes, PyG layer names, an `edge_index` input.
    if path.is_file() && [".pt", ".pth", ".onnx", ".bin"].iter().any(|e| file_name.ends_with(e)) {
        if let Some(d) = gnn_file(path) {
            return d;
        }
    }
    // An ONNX graph, or a plain state dict whose layers are recognisable, runs as a network.
    if file_name.ends_with(".onnx") && path.is_file() {
        return network_onnx(path);
    }
    // open_clip: weights beside open_clip_config.json, no config.json.
    if crate::clip::is_open_clip(&folder) && !folder.join("config.json").is_file() {
        let cfg = read_json(&folder.join("open_clip_config.json"));
        let width = cfg.at(&["model_cfg", "vision_cfg", "width"]).and_then(Json::as_i64).unwrap_or(0);
        return detected(ModelKind::VisionEncoder, format!("Contrastive image–text model (open_clip CLIP, image width {width})"));
    }
    let weights_only = [".pt", ".pth", ".bin", ".ckpt", ".safetensors"].iter().any(|e| file_name.ends_with(e)) && !folder.join("config.json").is_file();
    if weights_only && path.is_file() {
        if let Some(d) = cleanrl_state_dict(path) {
            return d;
        }
        if let Some(d) = network_state_dict(path) {
            return d;
        }
    }

    if file_name.ends_with(".gguf") {
        if let Some(arch) = crate::enc_gguf::is_encoder_gguf(path) {
            let runs = if arch == "bert" { "" } else { "; only the \"bert\" layout runs so far" };
            return detected(ModelKind::Encoder, format!("GGUF text encoder ({arch}){runs}"));
        }
        return detected(ModelKind::TextGeneration, "GGUF language model");
    }

    let config = read_json(&folder.join("config.json"));
    let model_type = config.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
    let architectures: Vec<String> = config.get("architectures").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect();

    // Audio models with a native runner (`audio_model`).
    match crate::audio_model::kind_of(&config) {
        Some("whisper") => {
            let langs = read_json(&folder.join("generation_config.json")).get("lang_to_id").and_then(Json::as_object).map_or(0, |o| o.len());
            return detected(ModelKind::SpeechToText, format!("Whisper speech recognition (transformers), {langs} languages"));
        }
        Some("speech") => {
            let what = if folder.join("vocab.json").is_file() && architectures.iter().any(|a| a.ends_with("ForCTC")) {
                "speech recognition (CTC, a character per 20 ms frame)"
            } else if architectures.iter().any(|a| a.contains("Classification")) {
                "audio classification"
            } else {
                "speech encoder (embeddings)"
            };
            return detected(ModelKind::SpeechToText, format!("{} {what}", match model_type.as_str() { "hubert" => "HuBERT", "wavlm" => "WavLM", _ => "wav2vec 2.0" }));
        }
        Some("ast") => {
            let labels = config.get("id2label").and_then(Json::as_object).map_or(0, |o| o.len());
            return detected(ModelKind::SpeechToText, format!("Audio Spectrogram Transformer, {labels} sound classes"));
        }
        Some("vits") => return detected(ModelKind::TextToSpeech, "VITS text to speech (MMS-TTS)"),
        Some("speecht5") => return detected(ModelKind::TextToSpeech, "SpeechT5 text to speech (speaker x-vector, HiFi-GAN vocoder)"),
        Some("musicgen") => {
            let k = config.at(&["decoder", "num_codebooks"]).and_then(Json::as_i64).unwrap_or(4);
            return detected(ModelKind::TextToSpeech, format!("MusicGen text to music ({k} EnCodec codebooks, delay pattern)"));
        }
        Some("encodec") => {
            let rate = config.get("sampling_rate").and_then(Json::as_i64).unwrap_or(24000);
            return detected(ModelKind::SpeechToText, format!("EnCodec neural audio codec ({} kHz; sound to tokens and back)", rate / 1000));
        }
        Some("clap") => {
            let fused = config.at(&["audio_config", "enable_fusion"]).and_then(Json::as_bool).unwrap_or(false);
            return detected(ModelKind::SpeechToText, format!("CLAP audio–text embeddings (HTSAT{} + RoBERTa): zero-shot sound classification", if fused { ", fused" } else { "" }));
        }
        _ => {}
    }

    // Forecasters (Chronos is a T5 underneath, so this comes before the text-to-text check).
    if let Some(arch) = crate::ts::Arch::detect(&config) {
        let ctx = config.at(&["chronos_config", "context_length"]).or_else(|| config.get("context_length")).and_then(Json::as_i64).unwrap_or(0);
        let pred = config.at(&["chronos_config", "prediction_length"]).or_else(|| config.get("prediction_length")).and_then(Json::as_i64).unwrap_or(0);
        return detected(ModelKind::Forecaster, format!("{} forecaster (context {ctx}, horizon {pred})", arch.title()));
    }
    if model_type == "marian" {
        let tokenizer = read_json(&folder.join("tokenizer_config.json"));
        let pair = match (tokenizer.get("source_lang").and_then(Json::as_str), tokenizer.get("target_lang").and_then(Json::as_str)) {
            (Some(a), Some(b)) => format!(", {a} → {b}"),
            _ => String::new(),
        };
        let layers = (int(&config, "encoder_layers").unwrap_or(0), int(&config, "decoder_layers").unwrap_or(0));
        return detected(ModelKind::Translation, format!("Marian translation model ({} encoder + {} decoder layers{pair})", layers.0, layers.1));
    }
    if model_type != "marian" && crate::s2s_arch::Family::from_model_type(&model_type).is_some() {
        let layers = (int(&config, "encoder_layers").or_else(|| int(&config, "num_layers")).unwrap_or(0), int(&config, "decoder_layers").or_else(|| int(&config, "num_decoder_layers")).or_else(|| int(&config, "num_layers")).unwrap_or(0));
        let name = crate::s2s_arch::Family::from_model_type(&model_type).map_or("", |f| f.name());
        return detected(ModelKind::Translation, format!("{name} text-to-text model ({} encoder + {} decoder layers)", layers.0, layers.1));
    }
    // A vision tower on its own: the settings of a Qwen2.5-VL vision encoder at the top level.
    let vision_alone = config.get("fullatt_block_indexes").is_some() && config.get("vocab_size").is_none();
    if vision_alone || model_type == "qwen2_5_vl_vision" {
        let depth = int(&config, "depth").unwrap_or(0);
        return detected(ModelKind::VisionEncoder, format!("Qwen2.5-VL vision encoder ({depth} layers, {} px patches)", int(&config, "patch_size").unwrap_or(14)));
    }
    if crate::clip::supports(&folder, &config) {
        let name = if model_type.starts_with("siglip") { "SigLIP" } else { "CLIP" };
        let naflex = if model_type == "siglip2" { "; NaFlex variant, not runnable yet" } else { "" };
        return detected(ModelKind::VisionEncoder, format!("Contrastive image–text model ({name}: image and text towers{naflex})"));
    }
    if crate::vlm::supports(&config) {
        let layers = config.at(&["text_config", "num_hidden_layers"]).and_then(Json::as_i64).unwrap_or(0);
        let layers = if layers == 0 { config.get("num_hidden_layers").and_then(Json::as_i64).unwrap_or(0) } else { layers };
        return detected(ModelKind::VisionEncoder, format!("Vision-language model ({}, {layers}-layer language model)", crate::vlm::describe(&config)));
    }
    if crate::vit::supports(&config) {
        let arch = config.get("architecture").and_then(Json::as_str).map(str::to_string).unwrap_or_else(|| architectures.first().cloned().unwrap_or_else(|| model_type.clone()));
        let labels = match config.get("id2label") {
            Some(Json::Object(m)) if !architectures.iter().all(|a| a.ends_with("Model")) => format!(", {} labels", m.len()),
            _ => String::new(),
        };
        let what = if crate::bb::supports(&config) { "Image backbone" } else { "Image transformer" };
        return detected(ModelKind::VisionEncoder, format!("{what} ({arch}{labels})"));
    }
    if model_type == "esm" {
        if config.get("is_folding_model").and_then(Json::as_bool) == Some(true) {
            return detected(ModelKind::Unknown, "ESMFold protein structure prediction (inspect only)");
        }
        let layers = int(&config, "num_hidden_layers").unwrap_or(0);
        if config.get("position_embedding_type").and_then(Json::as_str) == Some("rotary") {
            return detected(ModelKind::Encoder, format!("ESM-2 protein language model ({layers} layers; masked-LM, contacts, mutation scan, embeddings)"));
        }
        return detected(ModelKind::Unknown, format!("ESM-1b protein language model ({layers} layers, absolute positions; inspect only)"));
    }
    if crate::encoder::supports(&config) {
        let head = architectures.first().cloned().unwrap_or_else(|| model_type.clone());
        let what = if folder.join("modules.json").exists() { "sentence embedder".to_string() } else { head };
        return detected(ModelKind::Encoder, format!("Encoder-only text model ({model_type}, {what}, {} layers)", int(&config, "num_hidden_layers").or(int(&config, "n_layers")).unwrap_or(0)));
    }
    if config.get("is_encoder_decoder").and_then(Json::as_bool) == Some(true) {
        return detected(ModelKind::Unknown, format!("Encoder-decoder model ({model_type}); only Marian translation models run so far"));
    }
    let generates = architectures.iter().any(|a| a.ends_with("ForCausalLM") || a.ends_with("LMHeadModel") || a.ends_with("ForConditionalGeneration"));
    if generates || config.get("num_hidden_layers").is_some() {
        if let Some(cg) = crate::bio_cellgemma::detect(path, &config) {
            let dec = if cg.decoders.is_empty() { String::new() } else { format!(", {} expression decoders", cg.decoders.len()) };
            return detected(ModelKind::TextGeneration, format!("CellGemma single-cell perturbation model (Gemma 4 E4B, {} layers{dec})", cg.layers));
        }
        let name = architectures.first().cloned().unwrap_or_else(|| model_type.clone());
        return detected(ModelKind::TextGeneration, format!("Language model ({name})"));
    }
    // Any other file whose reader gives a graph (tabular models: XGBoost, LightGBM, scikit-learn,
    // CatBoost, PMML…; TFLite, Core ML, Keras…) runs as a network too.
    if path.is_file() && std::fs::metadata(path).map_or(0, |m| m.len()) <= 2 << 30 {
        if let Ok(source) = modeldive_core::open(path) {
            if source.graph().is_some() {
                let format = source.format().to_string();
                return network_from(source.as_ref(), &format);
            }
        }
    }
    detected(ModelKind::Unknown, "No configuration that says what this model does")
}

fn network_onnx(path: &Path) -> Detected {
    let size = std::fs::metadata(path).map_or(0, |m| m.len());
    if size > 2 << 30 {
        return detected(ModelKind::Unknown, "A large ONNX graph");
    }
    let Ok(source) = modeldive_core::readers::onnx::OnnxSource::open(path) else { return detected(ModelKind::Unknown, "An ONNX file that could not be read") };
    network_from(&source, "ONNX")
}

fn network_from(source: &dyn modeldive_core::Source, format: &str) -> Detected {
    let Some(graph) = source.graph() else { return detected(ModelKind::Unknown, "A file without a graph") };
    let nodes: Vec<crate::graph::Node> = graph
        .get("nodes")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|n| {
            let list = |k: &str| n.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().map(|v| v.as_str().unwrap_or("").to_string()).collect::<Vec<_>>();
            crate::graph::Node { name: String::new(), op: n.get("op").and_then(Json::as_str).unwrap_or("").into(), inputs: list("inputs"), outputs: list("outputs"), attrs: Json::object(), graphs: Vec::new(), captures: Vec::new() }
        })
        .collect();
    let port = |e: &Json| crate::graph::Port {
        name: e.get("name").and_then(Json::as_str).unwrap_or("").into(),
        dims: e.get("shape").and_then(Json::as_array).unwrap_or(&[]).iter().map(|d| d.as_i64().filter(|&v| v > 0).map(|v| v as usize)).collect(),
        integer: false,
    };
    let ports = |k: &str| graph.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().map(port).collect::<Vec<_>>();
    // Weight names only matter for spotting attention; empty tensors stand in for them.
    let weights = source.tensors().iter().map(|t| (t.name.clone(), std::sync::Arc::new(crate::graph::Tensor::default()))).collect();
    let family = crate::graph::classify(&nodes, &ports("inputs"), &ports("outputs"), &weights);
    let layers = nodes.iter().filter(|n| crate::graph::is_layer(&n.op)).count();
    detected(ModelKind::Network(family), format!("{} ({format}, {} nodes, {layers} layers)", family.title(), nodes.len()))
}

/// CleanRL-style torch policy: `actor.N` + `critic.N` (PPO) or `q_network.N` / `network.N` (DQN).
fn cleanrl_state_dict(path: &Path) -> Option<Detected> {
    let source = modeldive_core::open(path).ok()?;
    let names: Vec<&str> = source.tensors().iter().map(|t| t.name.as_str()).collect();
    let ppo = names.iter().any(|n| n.starts_with("actor.0.")) && names.iter().any(|n| n.starts_with("critic.0."));
    let dqn = names.iter().any(|n| n.starts_with("q_network.0.")) || (names.iter().all(|n| n.starts_with("network.")) && !names.is_empty());
    if !(ppo || dqn) || names.len() > 64 {
        return None;
    }
    let p = crate::rl_policy::Policy::from_state_dict(source.as_ref(), Json::object(), crate::rl_policy::Algo::CleanRl, path).ok()?;
    Some(detected(ModelKind::Policy, format!("CleanRL-style {}", p.describe())))
}

fn network_state_dict(path: &Path) -> Option<Detected> {
    let source = modeldive_core::open(path).ok()?;
    if source.tensors().len() > 400 {
        return None;
    }
    let (family, what) = crate::graph::torch::recognize(source.as_ref())?;
    Some(detected(ModelKind::Network(family), format!("{} (state dict: {what})", family.title())))
}

fn rec_file(path: &Path) -> Option<Detected> {
    let src = modeldive_core::open(path).ok()?;
    if !crate::rec_load::looks_like_rec(src.as_ref()) {
        return None;
    }
    let what = match crate::rec_load::open(path) {
        Ok(m) => m.summary(),
        Err(e) => format!("recommender that does not run yet: {e}"),
    };
    Some(detected(ModelKind::Recommender, format!("Recommender: {what}")))
}

fn gnn_file(path: &Path) -> Option<Detected> {
    let src = modeldive_core::open(path).ok()?;
    let named = crate::gnn_load::looks_like_gnn(src.as_ref());
    if !named && !(crate::gnn_load::said_beside(path) && crate::gnn_load::open(path).is_ok()) {
        return None;
    }
    let what = match crate::gnn_load::open(path) {
        Ok(m) => format!("{} ({})", m.summary(), m.origin),
        Err(e) => format!("PyTorch Geometric model that does not run yet: {e}"),
    };
    Some(detected(ModelKind::Gnn, format!("Graph neural network: {what}")))
}
