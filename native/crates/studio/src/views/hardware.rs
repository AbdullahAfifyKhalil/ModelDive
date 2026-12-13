//! Hardware: what the model asks of this computer, before it runs and while it runs.
//!
//! Before: the weights on disk, what stays in memory once loaded (mapped weights are read from
//! disk as needed, so a model larger than RAM still runs), the KV cache per context length, the
//! working memory of one step, a fits/doesn't-fit verdict against the memory the system can
//! give right now, and a speed estimate from the chip's memory bandwidth.
//! While running: memory in use, CPU of this process, memory pressure, each as a live line.

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::sys;
use modeldive_ui::{Font, Ui};

use super::{stat, View};
use crate::util;
use crate::{Ctx, Engine, ModelKind};

const HISTORY: usize = 240;

pub struct Hardware {
    machine: sys::Machine,
    gpu: Option<sys::GpuInfo>,
    gpus: Vec<sys::GpuInfo>,
    cuda_driver: Option<(u32, u32)>,
    memory: Vec<f32>,
    cpu: Vec<f32>,
    vram: Vec<f32>,
    used: u64,
    avail: u64,
    pressure: u8,
    last_cpu: f64,
    last_tick: f64,
    clock: std::time::Instant,
    context: f32,
}

impl Default for Hardware {
    fn default() -> Self {
        let gpus = sys::all_gpus();
        let gpu = gpus.first().cloned();
        Hardware {
            machine: sys::machine(),
            gpu,
            gpus,
            cuda_driver: modeldive_engine::gpu::cuda_driver_version(),
            memory: Vec::new(),
            cpu: Vec::new(),
            vram: Vec::new(),
            used: sys::memory_in_use().unwrap_or(0),
            avail: sys::memory_available().unwrap_or(0),
            pressure: sys::memory_pressure(),
            last_cpu: sys::cpu_seconds(),
            last_tick: -1.0,
            clock: std::time::Instant::now(),
            context: 4096.0,
        }
    }
}

impl Hardware {
    /// Active memory bandwidth used for token-generation ceiling estimates: Apple Silicon unified
    /// memory bandwidth on macOS, or the active NVIDIA GPU's VRAM bandwidth when CUDA cuBLAS is
    /// running on Linux/Windows.
    fn effective_bandwidth(&self) -> Option<f64> {
        self.machine.bandwidth.or_else(|| {
            modeldive_engine::gpu::cuda_available()
                .then(|| self.gpu.as_ref().and_then(|g| g.bandwidth_gb_s))
                .flatten()
        })
    }

    fn refresh_devices(&mut self) {
        self.machine = sys::machine();
        sys::refresh_gpu();
        self.gpus = sys::all_gpus();
        self.gpu = self.gpus.first().cloned();
        self.cuda_driver = modeldive_engine::gpu::cuda_driver_version();
    }
}

/// Compact GPU model label for narrow stat tiles (e.g. `"NVIDIA GeForce RTX 4070 Laptop GPU"` →
/// `"RTX 4070 Laptop"`, `"AMD Radeon RX 7900 XTX"` → `"RX 7900 XTX"`, `"Apple M3 Max"` → `"Apple M3 Max"`).
fn short_gpu_name(name: &str) -> String {
    let mut s = name.replace("(R)", "").replace("(TM)", "").replace("®", "").replace("™", "");
    s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    for prefix in ["NVIDIA GeForce ", "NVIDIA ", "AMD Radeon RX ", "AMD ", "Intel "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = if prefix == "AMD Radeon RX " { format!("RX {rest}") } else { rest.to_string() };
            break;
        }
    }
    for suffix in [" Laptop GPU", " Graphics", " GPU"] {
        if let Some(rest) = s.strip_suffix(suffix) {
            if !rest.is_empty() {
                s = if suffix == " Laptop GPU" { format!("{rest} Laptop") } else { rest.to_string() };
            }
            break;
        }
    }
    if s.is_empty() {
        name.to_string()
    } else {
        s
    }
}

fn gpu_json(g: &sys::GpuInfo) -> Json {
    modeldive_core::obj! {
        "name" => g.name.clone(),
        "vendor" => g.vendor.clone(),
        "vram_total" => g.vram_total as i64,
        "vram_used" => g.vram_used.map(|v| v as i64),
        "unified" => g.unified,
        "bandwidth_gb_s" => g.bandwidth_gb_s,
    }
}

/// What a text model needs, worked out from its shape.
struct Needs {
    weights_disk: u64,
    resident: u64,
    /// Bytes of KV cache per token of context (every layer, f32 keys and values).
    kv_per_token: u64,
    /// Working memory of one decoding step (activations, logits).
    step: u64,
    /// Recurrent models (Mamba, RWKV): the fixed state of every layer, whatever the context.
    state: u64,
    /// Bytes read per generated token (the whole active weight set).
    bytes_per_token: u64,
    layers: usize,
    note: String,
}

/// Free memory a model job on `m` is expected to need, beyond what is already loaded or mapped:
/// for a text model with its engine, the KV cache for 4,096 tokens and one step's working memory
/// (the Hardware view's estimate); for a speech, translation or vision model not yet loaded, its
/// weights (speech half-precision weights count twice, widened to 32-bit) — once loaded, a tenth of
/// them for activations; for a network, half its weights. The last two are rough.
pub fn job_need(m: &crate::Opened) -> u64 {
    let bytes = m.summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
    if let Some(e) = m.engine.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()) {
        let n = needs(&m.summary, Some(e));
        return n.kv_per_token * 4096 + n.step + n.state;
    }
    let loaded = m.translator.is_some() || m.listener.is_some() || m.vision.is_some() || m.vit.is_some() || m.clip.is_some();
    match m.kind {
        // Image transformers: weights, plus activations for one picture at the training grid
        // (a few copies of the residual stream and every head's attention matrix).
        ModelKind::VisionEncoder if m.contrastive => match m.clip.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()) {
            Some(c) => {
                let v = &c.vision;
                let n = v.prefix + v.grid.0 * v.grid.1;
                (bytes + (v.hidden * n * 4 * 12 + v.heads * n * n * 4 * 2) as f64 + (c.text.hidden * c.tok.max_len * 4 * 12) as f64) as u64
            }
            None => (bytes * 1.1) as u64,
        },
        ModelKind::VisionEncoder if m.image_classifier => match m.vit.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()) {
            // Hierarchical backbones: the first stage's map (the largest) a few times over, its
            // 4× wider feed-forward, and window attention (49 keys per cell) — no n × n matrix.
            Some(v) if v.backbone.is_some() => {
                let n = v.grid.0 * v.grid.1;
                (bytes + (v.hidden * n * 4 * 16 + v.heads * n * 49 * 4) as f64) as u64
            }
            Some(v) => {
                let n = v.prefix + v.grid.0 * v.grid.1;
                (bytes + (v.hidden * n * 4 * 12 + v.heads * n * n * 4 * 2) as f64) as u64
            }
            None => (bytes * 1.1) as u64,
        },
        ModelKind::SpeechToText if !loaded => (bytes * 2.0) as u64,
        ModelKind::Translation | ModelKind::VisionEncoder if !loaded => bytes as u64,
        ModelKind::Translation | ModelKind::VisionEncoder | ModelKind::SpeechToText => (bytes * 0.1) as u64,
        ModelKind::Network(_) => (bytes * 0.5) as u64,
        // Encoders: their weights (from the loaded runner when there is one) plus activations
        // for a 512-token text with every layer's attention kept.
        ModelKind::Encoder => match m.encoder.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()) {
            Some(e) => (e.hidden * 512 * 4 * (e.layers() + 1) + e.heads * 512 * 512 * 4 * e.layers()) as u64,
            None => bytes as u64,
        },
        _ => 0,
    }
}

/// The Overview's "Memory to run" rows after the weights, by what the model is: the KV cache
/// for language models; one picture's activations for image models (and a 77-token text for
/// two-tower ones); a 512-token text for encoders; per written token and a 512-piece source for
/// encoder–decoders; 30 s of audio for speech; a rough share of the weights for networks.
pub fn run_memory_rows(kind: ModelKind, contrastive: bool, sm: &Json) -> Vec<(String, String)> {
    let cfg = sm.get("config").cloned().unwrap_or_default();
    let num = |c: &Json, keys: &[&str]| keys.iter().find_map(|k| c.get(k).and_then(Json::as_f64)).unwrap_or(0.0);
    let bytes = sm.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
    let act = |hidden: f64, heads: f64, n: f64| hidden * n * 4.0 * 12.0 + heads * n * n * 4.0 * 2.0;
    match kind {
        ModelKind::VisionEncoder => {
            let v = cfg.get("vision_config").cloned().unwrap_or_else(|| cfg.clone());
            let hidden = num(&v, &["hidden_size", "width"]).max(384.0);
            let heads = num(&v, &["num_attention_heads", "num_heads"]).max(6.0);
            let (image, patch) = (num(&v, &["image_size"]).max(224.0), num(&v, &["patch_size"]).max(14.0));
            let n = (image / patch).powi(2) + 1.0;
            let mut rows = vec![(trf("One picture, {} patches", &[&util::count(n - 1.0)]), util::bytes(act(hidden, heads, n)))];
            if contrastive {
                let t = cfg.get("text_config").cloned().unwrap_or_default();
                let len = num(&t, &["max_position_embeddings"]).max(64.0);
                rows.push((trf("One text, {} tokens", &[&util::count(len)]), util::bytes(act(num(&t, &["hidden_size"]).max(256.0), num(&t, &["num_attention_heads"]).max(4.0), len))));
            }
            rows
        }
        ModelKind::Encoder => vec![(tr("Activations for a 512-token text"), util::bytes(act(num(&cfg, &["hidden_size", "dim"]).max(128.0), num(&cfg, &["num_attention_heads", "n_heads"]).max(2.0), 512.0) * num(&cfg, &["num_hidden_layers", "n_layers"]).max(1.0) / 4.0))],
        ModelKind::Translation => match seq2seq_needs(&cfg, bytes as u64) {
            Some(n) => vec![(tr("Decoder cache per written token"), util::bytes(n.kv_per_token as f64)), (tr("Working memory for a 512-piece source"), util::bytes(n.step as f64))],
            None => Vec::new(),
        },
        ModelKind::SpeechToText => match cfg.get("model_type").and_then(Json::as_str).unwrap_or("") {
            // Raw-waveform encoders: 50 frames a second; the convolution stack's 512 channels at
            // 16 kHz / 5 dominate the first layer.
            "wav2vec2" | "hubert" | "wavlm" => {
                let d = num(&cfg, &["hidden_size"]).max(256.0);
                let heads = num(&cfg, &["num_attention_heads"]).max(1.0);
                let conv = 512.0 * 16000.0 * 30.0 / 5.0 * 4.0 * 2.0;
                let wavlm_bias = if cfg.get("model_type").and_then(Json::as_str) == Some("wavlm") { heads * 1500.0 * 1500.0 * 4.0 } else { 0.0 };
                vec![(tr("Working memory for 30 s of audio"), util::bytes(conv + act(d, heads, 1500.0) + wavlm_bias))]
            }
            // CLAP: 10 s of 48 kHz audio → a 1001 × 64 mel folded to 256 × 256, 4 × 4 patches
            // (64 × 64 cells × 96 channels in the first, largest Swin stage, 8 × 8 windows), and
            // a RoBERTa pass per label.
            "clap" => {
                let a = cfg.get("audio_config").cloned().unwrap_or_default();
                let c0 = num(&a, &["patch_embeds_hidden_size"]).max(16.0);
                let spec = num(&a, &["spec_size"]).max(64.0);
                let cells = (spec / 4.0).powi(2);
                let t = cfg.get("text_config").cloned().unwrap_or_default();
                vec![
                    (tr("Working memory for one 10 s clip"), util::bytes(480000.0 * 4.0 + cells * c0 * 4.0 * 16.0 + cells * 64.0 * 4.0 * num(&a, &["num_attention_heads"]).max(4.0))),
                    (tr("Per label (one text pass, 16 tokens)"), util::bytes(act(num(&t, &["hidden_size"]).max(64.0), num(&t, &["num_attention_heads"]).max(1.0), 16.0))),
                ]
            }
            "encodec" => {
                let rate = num(&cfg, &["sampling_rate"]).max(8000.0);
                vec![(tr("Working memory per second of audio (encode + decode)"), util::bytes(rate * num(&cfg, &["num_filters"]).max(32.0) * 16.0 * 4.0 * 2.0))]
            }
            // AST: a fixed picture of max_length frames cut into overlapping 16 × 16 patches.
            "audio-spectrogram-transformer" => {
                let d = num(&cfg, &["hidden_size"]).max(256.0);
                let frames = num(&cfg, &["max_length"]).max(16.0);
                let tokens = 2.0 + (((128.0f64 - 16.0) / 10.0).floor() + 1.0) * (((frames - 16.0) / 10.0).floor() + 1.0);
                vec![(trf("Working memory for one {}-frame clip", &[&(frames as usize)]), util::bytes(act(d, num(&cfg, &["num_attention_heads"]).max(1.0), tokens)))]
            }
            _ => {
                let d = num(&cfg, &["d_model"]).max(512.0);
                vec![(tr("Working memory for 30 s of audio"), util::bytes(act(d, num(&cfg, &["encoder_attention_heads"]).max(8.0), 1500.0)))]
            }
        },
        // MusicGen: per decoder step every layer keeps a key and a value row, twice with
        // guidance (with and without the prompt); 50 steps a second at 32 kHz. EnCodec's decoder
        // then holds its widest maps (≈ 64 channels at the audio rate, a few copies).
        ModelKind::TextToSpeech if cfg.get("model_type").and_then(Json::as_str) == Some("musicgen") => {
            let dc = cfg.get("decoder").cloned().unwrap_or_default();
            let layers = num(&dc, &["num_hidden_layers"]).max(1.0);
            let d = num(&dc, &["hidden_size"]).max(64.0);
            let k = num(&dc, &["num_codebooks"]).max(1.0);
            let rate = cfg.at(&["audio_encoder", "sampling_rate"]).and_then(Json::as_f64).unwrap_or(32000.0);
            let fps = rate / cfg.at(&["audio_encoder", "upsampling_ratios"]).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).product::<f64>()).unwrap_or(640.0).max(1.0);
            let per_step = layers * 2.0 * d * 4.0 * 2.0;
            let steps = |secs: f64| secs * fps + k - 1.0;
            vec![
                (tr("Decoder cache per step (guided: two passes)"), util::bytes(per_step)),
                (tr("Decoder cache for 10 s of music"), util::bytes(per_step * steps(10.0))),
                (tr("EnCodec decoding, per second of audio"), util::bytes(rate * 64.0 * 4.0 * 3.0)),
                (tr("Speed (measured in Benchmark → Music speed)"), trf("{} decoder steps per second of music", &[&format!("{:.0}", fps)])),
            ]
        }
        // SpeechT5: one key/value row per decoder layer per step (2 mel frames a step at
        // 16 kHz / 256), plus the encoder's text states and HiFi-GAN's widest maps.
        ModelKind::TextToSpeech if cfg.get("model_type").and_then(Json::as_str) == Some("speecht5") => {
            let layers = num(&cfg, &["decoder_layers"]).max(1.0);
            let d = num(&cfg, &["hidden_size"]).max(64.0);
            let rate = num(&cfg, &["sampling_rate"]).max(8000.0);
            let reduction = num(&cfg, &["reduction_factor"]).max(1.0);
            let steps_per_second = rate / 256.0 / reduction;
            vec![
                (tr("Decoder cache per second of speech"), util::bytes(layers * 2.0 * d * 4.0 * steps_per_second)),
                (tr("Text states for a 200-character sentence"), util::bytes(200.0 * d * 4.0 * 12.0)),
                (tr("HiFi-GAN vocoder, per second of speech"), util::bytes(rate * 32.0 * 4.0 * 3.0 + rate / 256.0 * 512.0 * 4.0 * 3.0)),
            ]
        }
        ModelKind::TextToSpeech => {
            // VITS: the waveform is upsampled 256× from the latent frames; the decoder's widest
            // stage holds upsample_initial_channel / 2 channels at 4× the frame rate.
            let ch = num(&cfg, &["upsample_initial_channel"]).max(64.0);
            let rate = num(&cfg, &["sampling_rate"]).max(8000.0);
            let per_second = rate * ch / 2.0 * 4.0 * 3.0;
            vec![(tr("Working memory per second of speech"), util::bytes(per_second))]
        }
        ModelKind::Network(_) => vec![(tr("Working memory (rough)"), util::bytes(bytes * 0.5))],
        // A graph network: the node features and every layer's node rows stay in memory (the
        // views keep them all), plus the edge list and per-edge messages / attention.
        ModelKind::Gnn => {
            let per = |nodes: f64, edges: f64, width: f64| nodes * (width + 3.0 * 64.0) * 4.0 + edges * (8.0 + 4.0 * 8.0);
            vec![
                (tr("Graph and activations for Cora (2,708 nodes)"), util::bytes(per(2708.0, 10556.0, 1433.0))),
                (tr("Graph and activations for MUTAG (188 molecules)"), util::bytes(per(3371.0, 7442.0, 7.0))),
                (tr("Per extra 10,000 nodes with 100 features"), util::bytes(per(10000.0, 50000.0, 100.0))),
            ]
        }
        // A recommender: one score per catalogue item per query, the item vectors and the 2-D
        // map the views keep, and the dataset (MovieLens-100K: 100 000 ratings).
        ModelKind::Recommender => {
            let items = 1682.0;
            vec![
                (tr("Item vectors, map and scores for 1,682 items"), util::bytes(items * (64.0 + 4.0) * 4.0)),
                (tr("MovieLens-100K ratings in memory"), util::bytes(100_000.0 * 32.0)),
            ]
        }
        // A GAN or flow: one picture at a time; the largest activation dominates (StyleGAN2 at
        // 1024² keeps a few 32-channel maps), and the conv's column matrix bounds the rest.
        ModelKind::Generative => {
            let side = cfg.get("size").and_then(Json::as_f64).unwrap_or(64.0);
            let act = side * side * 64.0 * 4.0 * 3.0;
            vec![
                (trf("Activations for one {}×{} picture (about)", &[&side, &side]), util::bytes(act)),
                (tr("Pictures per second (measured in Benchmark)"), tr("depends on size: about 1 000/s at 32×32 for the small models here")),
            ]
        }
        // An RL policy: one observation at a time through a small MLP (activations ≈ widest layer).
        ModelKind::Policy => vec![(tr("Working memory per step"), util::bytes(4.0 * 4096.0)), (tr("Steps per second on one core (measured in Benchmark)"), "> 10 000".into())],
        // A forecaster: the context's pieces × width through every layer, and for samplers
        // (Chronos) one decoder cache per sample path.
        ModelKind::Forecaster => {
            let cc = cfg.get("chronos_config").cloned().unwrap_or_else(Json::object);
            let d = num(&cfg, &["d_model"]).max(16.0);
            let ctx = num(&cc, &["context_length"]).max(num(&cfg, &["context_length"])).max(32.0);
            let patch = num(&cfg, &["patch_stride"]).max(num(&cc, &["input_patch_stride"])).max(1.0);
            let pieces = ctx / patch;
            let layers = num(&cfg, &["num_layers"]).max(num(&cfg, &["num_hidden_layers"])).max(num(&cfg, &["encoder_layers"])).max(1.0);
            let heads = num(&cfg, &["num_heads"]).max(num(&cfg, &["num_attention_heads"])).max(num(&cfg, &["encoder_attention_heads"])).max(1.0);
            let enc = 4.0 * (pieces * d * 6.0 + heads * pieces * pieces) * layers.min(2.0);
            let pred = num(&cc, &["prediction_length"]).max(num(&cfg, &["prediction_length"])).max(1.0);
            let dec_layers = num(&cfg, &["num_decoder_layers"]).max(num(&cfg, &["decoder_layers"]));
            let per_sample = 2.0 * dec_layers * pred * d * 4.0;
            vec![
                (tr("Working memory for one context (encoder)"), util::bytes(enc)),
                (tr("Decoder cache per sample path"), util::bytes(per_sample)),
                (tr("For 100 sample paths"), util::bytes(per_sample * 100.0 + enc)),
            ]
        }
        _ => {
            let c = cfg.get("text_config").cloned().unwrap_or(cfg);
            let layers = num(&c, &["num_hidden_layers"]);
            let heads = num(&c, &["num_attention_heads"]).max(1.0);
            let kv = c.get("num_key_value_heads").and_then(Json::as_f64).unwrap_or(heads);
            let hd = c.get("head_dim").and_then(Json::as_f64).unwrap_or(num(&c, &["hidden_size"]) / heads);
            let per_token = 2.0 * layers * kv * hd * 4.0;
            if per_token > 0.0 {
                [4096.0, 32768.0].iter().map(|&n| (trf("Cache for {} tokens", &[&util::count(n)]), util::bytes(per_token * n))).collect()
            } else {
                Vec::new()
            }
        }
    }
}

/// An encoder–decoder model (T5, BART, Marian…) from its config.json: the decoder's self-attention
/// cache grows per target token; the cross-attention keys and values of a 512-piece source and the
/// encoder's activations are the working memory of a step.
fn seq2seq_needs(config: &Json, weights_disk: u64) -> Option<Needs> {
    let num = |keys: &[&str]| keys.iter().find_map(|k| config.get(k).and_then(Json::as_f64)).map(|v| v as u64);
    let d = num(&["d_model", "hidden_size"])?;
    let layers = num(&["num_decoder_layers", "decoder_layers", "num_layers"])?;
    let enc_layers = num(&["num_layers", "encoder_layers"]).unwrap_or(layers);
    let heads = num(&["num_heads", "decoder_attention_heads", "num_attention_heads"]).unwrap_or(1).max(1);
    let inner = num(&["d_kv"]).map_or(d, |k| k * heads);
    let vocab = num(&["vocab_size"]).unwrap_or(0);
    let src = 512u64;
    let kv = layers * 2 * inner * 4;
    let step = layers * 2 * inner * src * 4 + (d * src * 4) * 4 + enc_layers * heads * src * src * 4 / enc_layers.max(1) + vocab * 4 * 2;
    Some(Needs { weights_disk, resident: weights_disk, kv_per_token: kv, step, state: 0, bytes_per_token: weights_disk, layers: layers as usize, note: tr("Encoder–decoder: estimated from config.json for a 512-piece source; the decoder cache grows with each written token.") })
}

/// KV cache bytes per token of a multimodal model's language half, from `text_config` (f32).
fn text_kv_per_token(cfg: &Json) -> u64 {
    let t = cfg.get("text_config").cloned().unwrap_or_else(|| cfg.clone());
    let f = |k: &str| t.get(k).and_then(Json::as_f64);
    let (layers, heads, hidden) = (f("num_hidden_layers").unwrap_or(0.0), f("num_attention_heads").unwrap_or(1.0).max(1.0), f("hidden_size").unwrap_or(0.0));
    let kv = f("num_key_value_heads").unwrap_or(heads);
    let hd = f("head_dim").unwrap_or(hidden / heads);
    (2.0 * layers * kv * hd * 4.0) as u64
}

/// Image tokens per picture before the processor is loaded: fixed-grid families exactly
/// (LLaVA, PaliGemma: the tower's patch grid), the tiled and native-resolution ones at their
/// smallest (one tile; Qwen2-VL's minimum area is not in config.json, so none).
fn image_tokens_from_config(cfg: &Json) -> Option<usize> {
    let v = cfg.get("vision_config")?;
    let side = v.get("image_size").and_then(Json::as_f64)? / v.get("patch_size").and_then(Json::as_f64).unwrap_or(14.0).max(1.0);
    let grid = (side as usize).pow(2);
    match cfg.get("model_type").and_then(Json::as_str)? {
        "idefics3" | "smolvlm" => {
            let s = cfg.get("scale_factor").and_then(Json::as_f64).unwrap_or(2.0) as usize;
            Some(grid / (s * s).max(1))
        }
        "llava" | "llava_next" | "paligemma" => Some(grid),
        _ => None,
    }
}

fn needs(summary: &Json, engine: Option<&Arc<Engine>>) -> Needs {
    let weights_disk = summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0) as u64;
    let Some(e) = engine else {
        return Needs { weights_disk, resident: weights_disk, kv_per_token: 0, step: 0, state: 0, bytes_per_token: weights_disk, layers: 0, note: tr("Estimates from the file; load the engine for exact numbers.") };
    };
    let m = &e.model;
    let resident: usize = m.blocks.iter().map(|b| b.attention.q.resident() + b.attention.k.resident() + b.attention.v.resident() + b.attention.o.resident()).sum::<usize>() + m.embed.resident() + m.head.as_ref().map(|h| h.resident()).unwrap_or(0);
    let kv: u64 = m.blocks.iter().map(|b| 2 * b.attention.kv_heads as u64 * b.attention.head_dim as u64 * 4).sum();
    let step = (m.hidden as u64 * 16 + m.vocab as u64) * 4 + m.blocks.first().map(|b| b.attention.heads as u64 * 4096 * 4).unwrap_or(0);
    // Active weights per token: everything for dense models; for MoE only the chosen experts.
    let active = if m.experts > 0 && m.experts_per_token > 0 { (m.bytes as f64 * (0.25 + 0.75 * m.experts_per_token as f64 / m.experts as f64)) as u64 } else { m.bytes as u64 };
    let note = if resident == 0 { tr("Weights are mapped from disk and read as needed; nothing is copied into memory up front.") } else { trf("{} of the weights were decoded into memory (the rest stay mapped).", &[&util::bytes(resident as f64)]) };
    let state = m.blocks.iter().map(|b| b.state_floats() as u64 * 4).sum();
    Needs { weights_disk, resident: resident as u64, kv_per_token: kv, step, state, bytes_per_token: active, layers: m.layers(), note }
}

impl View for Hardware {
    fn name(&self) -> &'static str {
        mark("Hardware")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("What the model needs from this computer: memory before and while it runs, CPU, and whether it fits")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        let used = sys::memory_in_use().unwrap_or(0);
        let avail = sys::memory_available().unwrap_or(0);
        let bw = self.effective_bandwidth().unwrap_or(0.0);
        let mut s = format!("Hardware view. {} with {} cores ({} performance, {} efficiency), {} memory; ModelDive uses {} now, {} available, bandwidth about {} GB/s, compute backend {}. ", self.machine.chip, self.machine.cores, self.machine.performance_cores, self.machine.efficiency_cores, util::bytes(self.machine.memory as f64), util::bytes(used as f64), util::bytes(avail as f64), bw, modeldive_engine::gpu::backend_name());
        if !self.gpus.is_empty() {
            let list: Vec<String> = self.gpus.iter().map(|g| {
                if g.vram_total > 0 {
                    format!("{} ({})", g.name, util::mem_bytes(g.vram_total as f64))
                } else {
                    g.name.clone()
                }
            }).collect();
            s.push_str(&format!("Detected GPUs: {}. ", list.join(", ")));
        }
        if let Some((maj, min)) = self.cuda_driver {
            s.push_str(&format!("NVIDIA CUDA driver {maj}.{min} detected. "));
        }
        if let Some(m) = &ctx.model {
            let n = needs(&m.summary, None);
            s.push_str(&format!("The open model's weights are {} on disk. ", util::bytes(n.weights_disk as f64)));
        }
        s
    }

    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "machine {chip, cores, performance_cores, efficiency_cores, memory, bandwidth_gb_s}, gpu, gpus, compute_backend, cuda_driver, memory_in_use, memory_available, pressure, cpu_percent, and for the open model: context, weights_disk, resident, kv_cache, state, step, peak, bytes_per_token, tokens_per_second_limit, layers, verdict (fits, slow, too_big).");
        vec![
            A::new("context", mark("Set the context length"), "Set the context length the memory estimate uses (KV cache grows with it).").int("tokens", "Context length in tokens (512 to 131072, rounded to 512).").req().range(512.0, 131072.0).returns("data", data.clone()),
            A::new("read", mark("Read the estimate"), "This computer and what the open model needs from it (memory before and while running, the speed limit from bandwidth), as data.").read_only().returns("data", data.clone()),
            A::new("refresh", mark("Re-scan hardware"), "Re-probe CPUs, GPUs, VRAM, and compute drivers on this computer.").returns("data", data),
            A::new("measure_speed", mark("Measure the speed"), "Go to Benchmark with the Speed suite chosen, to measure what the estimate predicts."),
            A::new("per_tensor", mark("See the memory per tensor"), "Go to Tensors, where the weights are broken down tensor by tensor."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "context" => {
                let n = args.get("tokens").and_then(Json::as_f64)?.clamp(512.0, 131072.0);
                self.context = ((n / 512.0).round() * 512.0) as f32;
                Some(format!("context {} tokens", self.context as u64))
            }
            "read" => Some("read".into()),
            "refresh" => {
                self.refresh_devices();
                Some(format!("re-scanned hardware ({} GPU(s))", self.gpus.len()))
            }
            "measure_speed" => {
                ctx.open_in("Benchmark", crate::workspace::Target::new().action("suite", modeldive_core::obj! { "name" => "Speed" }));
                Some("opening Benchmark (Speed)".into())
            }
            "per_tensor" => {
                ctx.open_in("Tensors", crate::workspace::Target::new());
                Some("opening Tensors".into())
            }
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let used = sys::memory_in_use().unwrap_or(0);
        let avail = sys::memory_available().unwrap_or(0);
        let bw = self.effective_bandwidth();
        let gpus_json = Json::Array(self.gpus.iter().map(gpu_json).collect());
        let primary_gpu = self.gpu.as_ref().map(gpu_json).unwrap_or(Json::Null);
        let cuda_drv = self.cuda_driver.map(|(maj, min)| format!("{maj}.{min}"));
        let mut j = obj! {
            "machine" => obj! { "chip" => self.machine.chip.clone(), "cores" => self.machine.cores as i64, "performance_cores" => self.machine.performance_cores as i64, "efficiency_cores" => self.machine.efficiency_cores as i64, "memory" => self.machine.memory as i64, "bandwidth_gb_s" => bw },
            "gpu" => primary_gpu,
            "gpus" => gpus_json,
            "compute_backend" => modeldive_engine::gpu::backend_name(),
            "cuda_driver" => cuda_drv,
            "memory_in_use" => used as i64, "memory_available" => avail as i64, "pressure" => ["normal", "warning", "critical"][(sys::memory_pressure() as usize).min(2)],
            "cpu_percent" => self.cpu.last().map(|v| *v as f64), "context" => self.context as i64,
        };
        if let Some(m) = &ctx.model {
            let engine = m.engine.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok());
            let mut n = needs(&m.summary, engine);
            if m.kind == ModelKind::Translation {
                if let Some(s) = seq2seq_needs(&m.source.config(), n.weights_disk) {
                    n = s;
                }
            }
            let kv = n.kv_per_token * self.context as u64;
            let verdict = if n.weights_disk as f64 > self.machine.memory as f64 * 0.95 { "too_big" } else if n.weights_disk + kv > avail { "slow" } else { "fits" };
            j.insert("model", obj! {
                "weights_disk" => n.weights_disk as i64, "resident" => n.resident as i64, "kv_cache" => kv as i64, "kv_per_token" => n.kv_per_token as i64, "state" => n.state as i64, "step" => n.step as i64,
                "peak" => (n.resident + kv + n.step + n.state + used) as i64, "bytes_per_token" => n.bytes_per_token as i64,
                "tokens_per_second_limit" => bw.map(|b| b * 1e9 / n.bytes_per_token.max(1) as f64), "layers" => n.layers as i64, "verdict" => verdict, "note" => n.note.clone(),
            });
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        // Pick up background GPU discovery immediately when it lands without waiting for the 0.5 s tick.
        if self.gpu.is_none() {
            let fresh = sys::all_gpus();
            if !fresh.is_empty() {
                self.gpu = fresh.first().cloned();
                self.gpus = fresh;
            }
        }
        // Sample twice a second (and wake on a 0.5 s timer instead of spinning at 120 Hz while idle).
        let now = self.clock.elapsed().as_secs_f64();
        if self.last_tick < 0.0 || now - self.last_tick >= 0.5 {
            let dt = if self.last_tick < 0.0 { 0.5 } else { (now - self.last_tick).max(1e-3) };
            self.last_tick = now;
            let cpu = sys::cpu_seconds();
            self.cpu.push(((cpu - self.last_cpu) / dt / self.machine.cores.max(1) as f64 * 100.0).clamp(0.0, 100.0) as f32);
            self.last_cpu = cpu;
            self.used = sys::memory_in_use().unwrap_or(0);
            self.avail = sys::memory_available().unwrap_or(0);
            self.pressure = sys::memory_pressure();
            self.memory.push(self.used as f32 / (1u64 << 30) as f32);
            self.gpus = sys::all_gpus();
            self.gpu = self.gpus.first().cloned();
            let vram_gb = self.gpu.as_ref().and_then(|g| g.vram_used).unwrap_or(0) as f32 / (1u64 << 30) as f32;
            self.vram.push(vram_gb);
            if self.memory.len() > HISTORY {
                self.memory.remove(0);
                self.cpu.remove(0);
                self.vram.remove(0);
            }
        }
        ui.wake_in(if self.gpu.is_none() { 0.25 } else { 0.5 });
        let has_model = ctx.model.is_some();
        let actions: Vec<String> = if has_model {
            vec![tr("Measure the speed"), tr("See the memory per tensor")]
        } else {
            Vec::new()
        };
        let binds: &[&'static str] = if has_model { &["measure_speed", "per_tensor"] } else { &[] };
        let (r, clicked) = crate::components::header::header_bound(ui, r, &tr("Hardware"), &tr("What the model asks of this computer, before it runs and while it runs. Weights are mapped from disk, so a model larger than memory still runs — just slower — and this page says when that is about to happen."), &actions, binds);
        // The estimate here is checked by measuring (Benchmark) or broken down (Tensors).
        match clicked {
            Some(0) => ctx.open_in("Benchmark", crate::workspace::Target::new().action("suite", modeldive_core::obj! { "name" => "Speed" })),
            Some(1) => ctx.open_in("Tensors", crate::workspace::Target::new()),
            _ => {}
        }
        let used = self.used;
        let avail = self.avail;
        let pressure = (self.pressure as usize).min(2);
        let bw_display = self.effective_bandwidth().or_else(|| self.gpu.as_ref().and_then(|g| g.bandwidth_gb_s));
        let mut do_refresh = false;
        let mut do_demo = false;
        ui.scroll(modeldive_ui::id("hw-scroll"), r, |ui, r| {
            // Reserve a clean gutter on the scrollbar edge so trailing labels never touch the thumb in LTR or RTL.
            let r = if ui.state.rtl { r.pad(12.0, 0.0, 0.0, 0.0) } else { r.pad(0.0, 0.0, 12.0, 0.0) };
            // Device tiles (including live GPU model & VRAM tile when detected).
            if let Some(gpu) = &self.gpu {
                let tiles = Rect::new(r.x, r.y, r.w, 64.0).columns(6, 10.0);
                stat(ui, tiles[0], &tr("Chip"), &self.machine.chip);
                if ui.hover(tiles[0]) {
                    ui.tooltip(tiles[0], self.machine.chip.clone());
                }
                stat(ui, tiles[1], &tr("Cores"), &if self.machine.efficiency_cores > 0 { format!("{} ({}P + {}E)", self.machine.cores, self.machine.performance_cores, self.machine.efficiency_cores) } else { self.machine.cores.to_string() });
                stat(ui, tiles[2], &trf("Memory · {} free", &[&util::mem_bytes(avail as f64)]), &util::mem_bytes(self.machine.memory as f64));
                let short = short_gpu_name(&gpu.name);
                let (gpu_sub, gpu_val) = if gpu.vram_total > 0 {
                    (trf("GPU · {}", &[&short]), util::mem_bytes(gpu.vram_total as f64))
                } else {
                    (if gpu.unified { tr("GPU (Unified)") } else { tr("GPU VRAM") }, short)
                };
                stat(ui, tiles[3], &gpu_sub, &gpu_val);
                if ui.hover(tiles[3]) {
                    let kind = if gpu.unified { crate::lang::tr_s("Unified memory") } else { crate::lang::tr_s("Dedicated VRAM") };
                    let tip = if gpu.vram_total > 0 {
                        format!("{} · {} ({})", gpu.name, kind, util::mem_bytes(gpu.vram_total as f64))
                    } else {
                        format!("{} · {}", gpu.name, kind)
                    };
                    ui.tooltip(tiles[3], tip);
                }
                stat(ui, tiles[4], &tr("Bandwidth"), &bw_display.map(|b| format!("~{b:.0} GB/s")).unwrap_or(tr("unknown")));
                stat(ui, tiles[5], &tr("Pressure"), &tr([mark("normal"), mark("warning"), mark("critical")][pressure]));
            } else {
                let tiles = Rect::new(r.x, r.y, r.w, 64.0).columns(5, 10.0);
                stat(ui, tiles[0], &tr("Chip"), &self.machine.chip);
                if ui.hover(tiles[0]) {
                    ui.tooltip(tiles[0], self.machine.chip.clone());
                }
                stat(ui, tiles[1], &tr("Cores"), &if self.machine.efficiency_cores > 0 { format!("{} ({}P + {}E)", self.machine.cores, self.machine.performance_cores, self.machine.efficiency_cores) } else { self.machine.cores.to_string() });
                stat(ui, tiles[2], &trf("Memory · {} free", &[&util::mem_bytes(avail as f64)]), &util::mem_bytes(self.machine.memory as f64));
                stat(ui, tiles[3], &tr("Bandwidth"), &bw_display.map(|b| format!("~{b:.0} GB/s")).unwrap_or(tr("unknown")));
                stat(ui, tiles[4], &tr("Pressure"), &tr([mark("normal"), mark("warning"), mark("critical")][pressure]));
            }
            let mut y = r.y + 76.0;

            // Live lines: Process RAM, GPU/VRAM allocation (when available), and CPU.
            let has_gpu = self.gpu.as_ref().is_some_and(|g| g.vram_total > 0);
            let cols = Rect::new(r.x, y, r.w, 138.0).columns(if has_gpu { 3 } else { 2 }, 12.0);
            let ram_top = (self.machine.memory as f32 / (1u64 << 30) as f32).max(1.0);
            let vram_top = self.gpu.as_ref().map(|g| (g.vram_total as f32 / (1u64 << 30) as f32).max(1.0)).unwrap_or(1.0);
            let mut charts_list: Vec<(Rect, &'static str, &Vec<f32>, f32, &str)> = vec![
                (cols[0], mark("ModelDive memory"), &self.memory, ram_top, "GB"),
                (cols[1], mark("ModelDive CPU, all cores"), &self.cpu, 100.0, "%"),
            ];
            if has_gpu {
                charts_list.push((cols[2], mark("GPU / VRAM active"), &self.vram, vram_top, "GB"));
            }
            for (area, title, values, top, unit) in charts_list {
                let (head, body) = area.take_top(24.0);
                let last = values.last().copied().unwrap_or(0.0);
                ui.label(head, &tr(title), 13.0, Font::Medium, t.ink);
                ui.label_right(head, &format!("{last:.1} {unit}"), 12.5, Font::Mono, t.ink2);
                let plot = body.pad(0.0, 4.0, 0.0, 0.0);
                ui.canvas.fill_round_rect(plot, 6.0, t.surface);
                if values.len() > 1 {
                    let pts: Vec<(f32, f32)> = values.iter().enumerate().map(|(i, v)| (plot.x + i as f32 / (HISTORY - 1) as f32 * plot.w, plot.bottom() - (v / top).clamp(0.0, 1.0) * plot.h)).collect();
                    ui.canvas.fill_under(&pts, plot.bottom(), t.series.with_alpha(0.18));
                    ui.canvas.polyline(&pts, 1.5, t.series);
                }
                ui.label(Rect::new(plot.x + 8.0, plot.y + 4.0, 200.0, 14.0), &trf("last {} s", &[&(HISTORY / 2)]), 10.0, Font::Mono, t.muted);
            }
            y += 150.0;

            // Compute engine strip + detected GPUs + Refresh action (RTL-safe).
            let backend = modeldive_engine::gpu::backend_name();
            let cuda_active = modeldive_engine::gpu::cuda_available();
            let metal_active = cfg!(target_os = "macos") && backend.contains("Metal");
            let strip = Rect::new(r.x, y, r.w, 26.0);
            let refresh_lbl = tr("Refresh");
            let refresh_w = ui.button_width(&refresh_lbl).max(74.0);
            let refresh_r = ui.at(strip, strip.w - refresh_w, refresh_w, strip.y, 24.0);
            if crate::components::act::button(ui, "refresh", refresh_r, &refresh_lbl, modeldive_ui::ButtonKind::Ghost) {
                do_refresh = true;
            }
            let max_lead = (strip.w - refresh_w - 10.0).max(0.0);
            let eng_lbl = crate::lang::tr_s("Compute engine");
            let ew = (ui.text_width(eng_lbl, 11.5, Font::Medium) + 10.0).min(max_lead);
            ui.label(ui.at(strip, 0.0, ew, strip.y + 2.0, 20.0), eng_lbl, 11.5, Font::Medium, t.muted);
            let mut bx = ew;
            let bw_badge = ui.text_width(backend, 11.5, Font::Medium) + 14.0;
            if bx + bw_badge <= max_lead {
                let br = ui.at(strip, bx, bw_badge, strip.y + 2.0, 20.0);
                ui.badge(br.x, br.y, backend, t.series_strong);
                bx += bw_badge + 6.0;
            }
            if let Some((maj, min)) = self.cuda_driver {
                let drv = format!("CUDA {maj}.{min}");
                let dw = ui.text_width(&drv, 11.5, Font::Medium) + 14.0;
                if bx + dw <= max_lead {
                    let dr = ui.at(strip, bx, dw, strip.y + 2.0, 20.0);
                    ui.badge(dr.x, dr.y, &drv, if cuda_active { t.good } else { t.ink2 });
                }
            }
            y += 28.0;

            // Detected GPUs list (shows exact NVIDIA/AMD/Intel/Apple GPU names, VRAM, and bandwidth).
            if !self.gpus.is_empty() {
                let multi = self.gpus.len() > 1;
                for (idx, g) in self.gpus.iter().take(4).enumerate() {
                    let row = Rect::new(r.x, y, r.w, 22.0);
                    let active_card = (idx == 0 && metal_active) || (g.is_nvidia() && cuda_active);
                    let dot_col = if active_card { t.good } else { t.muted };
                    let dot_r = ui.at(row, 2.0, 7.0, row.y + 7.5, 7.0);
                    ui.canvas.fill_round_rect(dot_r, 3.5, dot_col);

                    let mut off = 15.0;
                    let mut name_w = ui.text_width(&g.name, 12.5, Font::Medium) + 8.0;
                    let pri_lbl = if multi && idx == 0 { Some(tr("Primary")) } else { None };
                    let pri_w = pri_lbl.as_ref().map(|p| ui.text_width(p, 11.5, Font::Medium) + 14.0).unwrap_or(0.0);

                    let kind = if g.unified { crate::lang::tr_s("Unified memory") } else { crate::lang::tr_s("Dedicated VRAM") };
                    let mut meta_parts: Vec<String> = vec![kind.to_string()];
                    if g.vram_total > 0 {
                        match g.vram_used {
                            Some(u) if u > 0 => meta_parts.push(format!("{} / {}", util::mem_bytes(u as f64), util::mem_bytes(g.vram_total as f64))),
                            _ => meta_parts.push(util::mem_bytes(g.vram_total as f64)),
                        }
                    }
                    if let Some(gb_s) = g.bandwidth_gb_s {
                        meta_parts.push(format!("~{gb_s:.0} GB/s"));
                    }
                    let meta = meta_parts.join(" · ");
                    let meta_w = ui.text_width(&meta, 11.5, Font::Mono) + 6.0;

                    // Keep name + optional Primary badge + metadata neatly inside row.w without overlap.
                    let avail_name = (row.w - off - if pri_w > 0.0 { pri_w + 8.0 } else { 0.0 }).max(80.0);
                    name_w = name_w.min(avail_name);
                    ui.label(ui.at(row, off, name_w, row.y + 1.0, 20.0), &g.name, 12.5, Font::Medium, t.ink);
                    off += name_w + 4.0;
                    if let Some(ref p) = pri_lbl {
                        if off + pri_w <= row.w {
                            let pr = ui.at(row, off, pri_w, row.y + 1.0, 20.0);
                            ui.badge(pr.x, pr.y, p, t.series_strong);
                            off += pri_w + 8.0;
                        }
                    }
                    let rem = row.w - off;
                    if rem > 48.0 {
                        let mw = meta_w.min(rem);
                        ui.label(ui.at(row, off, mw, row.y + 1.5, 20.0), &meta, 11.5, Font::Mono, t.muted);
                    }
                    if ui.hover(row) {
                        ui.tooltip(row, format!("{} · {}", g.name, meta));
                    }
                    y += 22.0;
                }
                // If an NVIDIA GPU is detected on Windows/Linux without CUDA cuBLAS active, explain clearly how to enable it.
                if !cfg!(target_os = "macos") && !cuda_active && self.gpus.iter().any(|g| g.is_nvidia()) {
                    let tip = match self.cuda_driver {
                        Some((maj, min)) => trf("NVIDIA driver detected (CUDA {}), but CUDA cuBLAS libraries were not found. Install the NVIDIA CUDA Toolkit to enable GPU acceleration.", &[&format!("{maj}.{min}")]),
                        None => tr("NVIDIA GPU detected, but the NVIDIA CUDA driver was not found. Install the NVIDIA driver and CUDA Toolkit to enable GPU acceleration."),
                    };
                    let th = ui.paragraph(Rect::new(r.x, y + 2.0, r.w, 40.0), &tip, 11.5, Font::Regular, t.warning);
                    y += th + 8.0;
                }
            } else if self.last_tick >= 0.5 {
                ui.label(Rect::new(r.x, y, r.w, 20.0), &tr("No dedicated GPU detected — running on CPU"), 11.5, Font::Regular, t.muted);
                y += 22.0;
            }
            y += 6.0;

            // The model.
            let Some(m) = ctx.model.as_mut() else {
                let empty_r = Rect::new(r.x, y, r.w, 160.0);
                let title = tr("No model open");
                let msg = tr("Open a model — or load the built-in demo model in one click to see its memory footprint, KV cache, and tokens-per-second estimate on this hardware.");
                let tw = empty_r.w.min(520.0);
                let bx = empty_r.x + (empty_r.w - tw) * 0.5;
                let by = empty_r.y + 18.0;
                ui.label(Rect::new(bx, by, tw, 24.0), &title, 15.0, Font::Bold, t.ink);
                let mh = ui.paragraph(Rect::new(bx, by + 28.0, tw, 64.0), &msg, 12.5, Font::Regular, t.ink2);
                let demo_l = crate::lang::tr_s("Try Demo Model (Instant)");
                let dw = (ui.button_width(demo_l) + 6.0).min(tw);
                if ui.button(Rect::new(bx, by + 38.0 + mh, dw, 30.0), demo_l, modeldive_ui::ButtonKind::Primary) {
                    do_demo = true;
                }
                return (by + 78.0 + mh) - r.y;
            };
            let engine = m.engine.as_mut().and_then(|j| j.ok().cloned());
            let mut n = needs(&m.summary, engine.as_ref());
            if m.kind == ModelKind::Translation {
                if let Some(s) = seq2seq_needs(&m.source.config(), n.weights_disk) {
                    n = s;
                }
            }
            // Vision-language models: a picture becomes image tokens in the context.
            let image = if m.vlm_model {
                let cfg = m.source.config();
                if n.kv_per_token == 0 {
                    n.kv_per_token = text_kv_per_token(&cfg);
                }
                let exact = m.vlm.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map(|v| v.image_tokens(1024, 768));
                exact.or_else(|| image_tokens_from_config(&cfg)).map(|k| (k, exact.is_some()))
            } else {
                None
            };
            let kind = m.kind;
            if kind == ModelKind::ImageGeneration && m.kind_description.starts_with("Rectified-flow") {
                let parts = modeldive_engine::sd_flowpipe::components(m.source.as_ref());
                let name = m.name();
                let fh = flow_fit(ui, Rect::new(r.x, y, r.w, 520.0), &name, &parts, self.machine.memory, avail);
                return (y + fh) - r.y + 16.0;
            }
            ui.label(Rect::new(r.x, y, r.w, 24.0), &format!("{} · {}", m.name(), crate::lang::tr_dyn(kind.title())), 15.0, Font::Bold, t.ink);
            y += 30.0;
            ui.label(Rect::new(r.x, y, r.w, 20.0), &n.note, 12.5, Font::Regular, t.ink2);
            y += 28.0;
            let ctx_len = self.context as u64;
            let kv = n.kv_per_token * ctx_len;
            let image_kv = image.map_or(0, |(k, _)| k as u64 * n.kv_per_token);
            let model_need = n.resident + kv + image_kv + n.step + n.state;
            let total = model_need + used;
            let fits = if n.weights_disk as f64 > self.machine.memory as f64 * 0.95 {
                (mark("Larger than this computer's memory: it will run from disk, slowly, and may stall the system."), t.critical)
            } else if n.weights_disk + kv + image_kv > avail {
                (mark("Does not fit in the memory free right now: parts will be read from disk as they are needed, so expect it to be slower."), t.warning)
            } else {
                (mark("Fits in memory with room to spare."), t.good)
            };
            let memory_row = if n.state > 0 && n.kv_per_token == 0 {
                (trf("Recurrent state at {} tokens of context", &[&ctx_len]), trf("{} (the same at any length)", &[&util::bytes(n.state as f64)]))
            } else {
                (trf("KV cache at {} tokens of context", &[&ctx_len]), if n.kv_per_token > 0 { trf("{} ({} per token)", &[&util::bytes(kv as f64), &util::bytes(n.kv_per_token as f64)]) } else { "—".into() })
            };
            let mut rows: Vec<(String, String)> = vec![
                (tr("Weights on disk"), util::bytes(n.weights_disk as f64)),
                (tr("Held in memory when loaded"), util::bytes(n.resident as f64)),
                memory_row,
                (tr("Working memory per step"), if n.step > 0 { util::bytes(n.step as f64) } else { "—".into() }),
                (tr("Peak while running (estimate)"), util::bytes(total as f64)),
                (tr("Bytes read per generated token"), util::bytes(n.bytes_per_token as f64)),
                (tr("Generation speed limit from bandwidth"), self.effective_bandwidth().map(|b| format!("~{:.0} tok/s", b * 1e9 / n.bytes_per_token.max(1) as f64)).unwrap_or("—".into())),
            ];
            if let Some((k, exact)) = image {
                let label = if exact { tr("Image tokens for a 1024 × 768 picture") } else { tr("Image tokens per picture (from the config, at least)") };
                rows.insert(3, (label, trf("{} tokens · {} of KV cache, on top of the context", &[&util::count(k as f64), &util::bytes(image_kv as f64)])));
            }
            let model_name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            let stacked = r.w < 680.0;
            let (table, side) = if stacked {
                let table_h = rows.len() as f32 * 26.0 + 100.0;
                (Rect::new(r.x, y, r.w, table_h), Rect::new(r.x, y + table_h + 12.0, r.w, 190.0))
            } else {
                let (tbl, sd) = ui.lead(Rect::new(r.x, y, r.w, 340.0), (r.w * 0.56).clamp(320.0, r.w - 220.0));
                let sd = if ui.state.rtl { sd.pad(0.0, 0.0, 16.0, 0.0) } else { sd.pad(16.0, 0.0, 0.0, 0.0) };
                (tbl, sd)
            };
            let h = crate::components::pairs_ask(ui, table, &rows, &format!("Hardware view: memory and speed estimate for running {model_name} on this computer ({}, {} cores, {} memory)", self.machine.chip, self.machine.cores, util::bytes(self.machine.memory as f64)));
            let sy = table.y + h + 10.0;
            let context = tr("context");
            let cw = ui.text_width(&context, 12.5, Font::Regular) + 12.0;
            let sl_w = (table.w - cw - 110.0).clamp(80.0, 220.0);
            ui.label(ui.at(table, 0.0, cw, sy, 24.0), &context, 12.5, Font::Regular, t.ink2);
            crate::components::act::slider(ui, "context", modeldive_ui::id("hw-ctx"), ui.at(table, cw, sl_w, sy, 24.0), &mut self.context, 512.0, 131072.0);
            self.context = (self.context / 512.0).round() * 512.0;
            ui.label(ui.at(table, cw + sl_w + 10.0, (table.w - cw - sl_w - 10.0).max(60.0), sy, 24.0), &trf("{} tokens", &[&(self.context as u64)]), 12.5, Font::Mono, t.ink);
            let fit_h = ui.paragraph(ui.at(table, 0.0, (table.w - 8.0).max(120.0), sy + 34.0, 80.0), &tr(fits.0), 13.0, Font::Medium, fits.1);
            let table_end = sy + 34.0 + fit_h;

            // Memory bar: this app, the model's needs, the rest of the system (RTL-safe).
            ui.label(ui.at(side, 0.0, side.w, side.y, 20.0), &tr("Memory, if the model runs now"), 13.0, Font::Bold, t.ink);
            let bar = ui.at(side, 0.0, side.w.min(420.0), side.y + 28.0, 22.0);
            ui.canvas.fill_round_rect(bar, 6.0, t.grid);
            let total_mem = self.machine.memory.max(1) as f32;
            let others = self.machine.memory.saturating_sub(avail).saturating_sub(used) as f32;
            let model_f = model_need as f32;
            let mut off_x = 0.0f32;
            for (bytes, col, label) in [(others, t.muted, mark("other apps and system")), (used as f32, t.palette[0], mark("ModelDive now")), (model_f, t.palette[1], mark("the model's needs"))] {
                let w = (bytes / total_mem * bar.w).min(bar.w - off_x).max(0.0);
                let seg = ui.at(bar, off_x, w, bar.y, bar.h);
                ui.canvas.fill_rect(seg, col);
                ui.tooltip(seg, format!("{}: {}", tr(label), util::bytes(bytes as f64)));
                off_x += w;
            }
            let mut ly = bar.bottom() + 10.0;
            for (col, label, bytes) in [(t.muted, mark("other apps and system"), others), (t.palette[0], mark("ModelDive now"), used as f32), (t.palette[1], mark("the model's needs"), model_f), (t.grid, mark("free"), (total_mem - others - used as f32 - model_f).max(0.0))] {
                ui.canvas.fill_round_rect(ui.at(side, 0.0, 10.0, ly + 5.0, 10.0), 2.0, col);
                ui.label(ui.at(side, 16.0, (side.w - 16.0).max(60.0), ly, 20.0), &format!("{} · {}", tr(label), util::bytes(bytes as f64)), 12.0, Font::Regular, t.ink2);
                ly += 20.0;
            }
            if n.layers > 0 {
                ui.label(ui.at(side, 0.0, side.w, ly + 10.0, 20.0), &trf("{} layers · each step touches every one", &[&n.layers]), 12.0, Font::Regular, t.muted);
                ly += 30.0;
            }
            let _ = ctx_len;
            table_end.max(ly) - r.y + 16.0
        });
        if do_refresh {
            self.refresh_devices();
        }
        if do_demo {
            match crate::demo_model::ensure() {
                Ok(dir) => ctx.opening = Some(crate::open(dir)),
                Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
            }
        }
    }
}

/// SD3 / Flux: what each part needs and, when the pipeline does not fit, which precision of the
/// transformer would (bf16 → GGUF Q8_0 … Q4_K), with the T5 encoder's share shown apart.
fn flow_fit(ui: &mut Ui, r: Rect, name: &str, parts: &[modeldive_engine::sd_flowpipe::Component], memory: u64, avail: u64) -> f32 {
    let t = ui.theme.clone();
    ui.label(Rect::new(r.x, r.y, r.w, 24.0), &trf("{} · diffusion transformer", &[&name]), 15.0, Font::Bold, t.ink);
    let mut y = r.y + 30.0;
    let transformer = parts.iter().find(|c| c.name.starts_with("transformer"));
    let t5 = parts.iter().find(|c| c.name.starts_with("text_encoder") && c.params > 1_000_000_000);
    let others: u64 = parts.iter().filter(|c| !c.name.starts_with("transformer")).map(|c| c.bytes).sum();
    // Working memory at 1024 px: a few copies of the 4,096-token joint sequence and the VAE decode.
    let work: u64 = 3 << 30;
    let mut rows: Vec<(String, String)> = parts.iter().map(|c| (c.name.clone(), trf("{} parameters · {}", &[&util::count(c.params as f64), &util::bytes(c.bytes as f64)]))).collect();
    if transformer.is_none() {
        rows.push((tr("text encoders and VAE"), tr("from the diffusers folder beside the file")));
    }
    rows.push((tr("Working memory at 1024 px (estimate)"), util::bytes(work as f64)));
    let total = parts.iter().map(|c| c.bytes).sum::<u64>() + work;
    rows.push((tr("Peak while running (estimate)"), util::bytes(total as f64)));
    let h = crate::components::pairs_ask(ui, Rect::new(r.x, y, (r.w * 0.55).max(360.0), r.h), &rows, &format!("Hardware view: memory needs of the diffusion transformer {name}"));
    y += h + 14.0;
    let (verdict, col) = if total <= avail {
        (tr("Fits in the memory free right now."), t.good)
    } else if total as f64 <= memory as f64 * 0.9 {
        (tr("Fits in this computer's memory, but not in what is free now (slow until other apps close)."), t.warning)
    } else {
        (tr("Won't fit in this computer's memory at this precision."), t.critical)
    };
    ui.paragraph(Rect::new(r.x, y, r.w - 20.0, 40.0), &verdict, 13.0, Font::Medium, col);
    y += 40.0;
    let Some(tr_) = transformer else { return y - r.y };
    // The transformer at each precision, with everything else as stored.
    ui.label(Rect::new(r.x, y, r.w, 18.0), &tr("The transformer at other precisions"), 12.5, Font::Bold, t.ink);
    y += 24.0;
    let rest = others + work;
    let budget = (memory as f64 * 0.9) as u64;
    for (p, b) in modeldive_engine::sd_flowpipe::PRECISIONS {
        let size = (tr_.params as f64 * b) as u64;
        let need = size + rest;
        let (mark_, c) = if need <= avail { ("✓", t.good) } else if need <= budget { ("~", t.warning) } else { ("✗", t.critical) };
        ui.label(Rect::new(r.x, y, 30.0, 18.0), mark_, 12.5, Font::Bold, c);
        ui.label(Rect::new(r.x + 30.0, y, 140.0, 18.0), p, 12.0, Font::Mono, t.ink);
        ui.label(Rect::new(r.x + 170.0, y, r.w - 170.0, 18.0), &trf("transformer {} · whole run {}", &[&util::bytes(size as f64), &util::bytes(need as f64)]), 12.0, Font::Regular, t.ink2);
        y += 20.0;
    }
    y += 8.0;
    // The largest precision that fits in the memory free now (else in the whole memory), with
    // T5 if it can stay, without it if only that helps.
    let fit = |rest: u64, room: u64| modeldive_engine::sd_flowpipe::fitting_precision(tr_.params, rest, room);
    let t5_bytes = t5.map_or(0, |c| c.bytes);
    let hint = if total <= avail {
        tr("Fits as stored; a GGUF would only save memory.")
    } else if let Some((p, size)) = fit(rest, avail) {
        trf("To fit: a {} GGUF transformer ({}), opened beside this folder.", &[&p, &util::bytes(size as f64)])
    } else if let Some((p, size)) = (t5_bytes > 0).then(|| fit(rest.saturating_sub(t5_bytes), avail)).flatten() {
        trf("To fit in the memory free now: a {} GGUF transformer ({}) and T5 left out.", &[&p, &util::bytes(size as f64)])
    } else if let Some((p, size)) = fit(rest, budget) {
        trf("To fit: a {} GGUF transformer ({}), opened beside this folder.", &[&p, &util::bytes(size as f64)])
    } else {
        tr("Even a 4-bit transformer does not fit.")
    };
    ui.paragraph(Rect::new(r.x, y, r.w - 20.0, 40.0), &hint, 12.5, Font::Regular, t.ink2);
    y += 40.0;
    if let Some(t5) = t5 {
        y += ui.paragraph(Rect::new(r.x, y, r.w - 20.0, 60.0), &trf("The T5 encoder alone is {}; Generate can leave it out (zero states).", &[&util::bytes(t5.bytes as f64)]), 12.5, Font::Regular, t.ink2) + 8.0;
    }
    y - r.y
}

#[cfg(test)]
mod tests {
    use super::short_gpu_name;

    #[test]
    fn short_gpu_name_compacts_common_vendors() {
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 4090"), "RTX 4090");
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 4070 Laptop GPU"), "RTX 4070 Laptop");
        assert_eq!(short_gpu_name("AMD Radeon RX 7900 XTX"), "RX 7900 XTX");
        assert_eq!(short_gpu_name("Intel(R) Arc(TM) A770 Graphics"), "Arc A770");
        assert_eq!(short_gpu_name("Apple M3 Max"), "Apple M3 Max");
    }
}
