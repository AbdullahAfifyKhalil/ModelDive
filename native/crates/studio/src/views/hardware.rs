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
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::sys;
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::View;
use crate::util;
use crate::{Ctx, Engine, ModelKind};

const HISTORY: usize = 240;

pub struct Hardware {
    machine: sys::Machine,
    gpu: Option<sys::GpuInfo>,
    gpus: Vec<sys::GpuInfo>,
    accelerators: Vec<sys::AiAccelerator>,
    cuda_driver: Option<(u32, u32)>,
    memory: Vec<f32>,
    cpu: Vec<f32>,
    vram: Vec<f32>,
    core_sampler: sys::CpuLoadSampler,
    core_loads: Vec<f32>,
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
        let accelerators = sys::ai_accelerators();
        let mut core_sampler = sys::CpuLoadSampler::default();
        let _ = core_sampler.sample(); // seed baseline so the first tick produces real per-core deltas
        Hardware {
            machine: sys::machine(),
            gpu,
            gpus,
            accelerators,
            cuda_driver: modeldive_engine::gpu::cuda_driver_version(),
            memory: Vec::new(),
            cpu: Vec::new(),
            vram: Vec::new(),
            core_sampler,
            core_loads: Vec::new(),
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
    /// memory bandwidth on macOS, active NVIDIA GPU VRAM bandwidth when CUDA cuBLAS is running,
    /// or Cloud TPU HBM bandwidth when attached on a TPU VM.
    fn effective_bandwidth(&self) -> Option<f64> {
        self.machine
            .bandwidth
            .or_else(|| {
                modeldive_engine::gpu::cuda_available()
                    .then(|| self.gpu.as_ref().and_then(|g| g.bandwidth_gb_s))
                    .flatten()
            })
            .or_else(|| {
                self.accelerators
                    .iter()
                    .find(|a| a.kind == sys::AcceleratorKind::Tpu)
                    .and_then(|a| a.bandwidth_gb_s)
            })
    }

    fn refresh_devices(&mut self) {
        self.machine = sys::machine();
        sys::refresh_gpu();
        self.gpus = sys::all_gpus();
        self.gpu = self.gpus.first().cloned();
        self.accelerators = sys::ai_accelerators();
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
        "cores" => g.cores.map(|v| v as i64),
        "core_unit" => g.core_unit,
        "clusters" => g.clusters.map(|v| v as i64),
        "tensor_cores" => g.tensor_cores.map(|v| v as i64),
        "utilization_pct" => g.utilization_pct.map(|v| v as f64),
        "arch" => g.arch.clone(),
    }
}

fn accelerator_json(a: &sys::AiAccelerator) -> Json {
    modeldive_core::obj! {
        "kind" => a.kind.label(),
        "badge" => a.kind.short_badge(),
        "name" => a.name.clone(),
        "vendor" => a.vendor.clone(),
        "cores" => a.cores.map(|v| v as i64),
        "core_unit" => a.core_unit,
        "peak_tops" => a.peak_tops.map(|v| v as f64),
        "tops_unit" => a.tops_unit,
        "precision" => a.precision.clone(),
        "memory_bytes" => a.memory_bytes.map(|v| v as i64),
        "bandwidth_gb_s" => a.bandwidth_gb_s,
        "backend" => a.backend.clone(),
        "device_count" => a.device_count as i64,
        "ready" => a.ready,
        "arch" => a.arch.clone(),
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

/// Pure-vector icons for the Hardware & System telemetry dashboard.
#[derive(Copy, Clone)]
enum HwIcon {
    Chip,
    Cores,
    Memory,
    Gpu,
    Neural,
    Tpu,
    Bandwidth,
    Health,
    Activity,
    Engine,
    Layers,
    Rocket,
}

#[derive(Copy, Clone)]
struct HwPalette {
    blue: Color,
    cyan: Color,
    emerald: Color,
    violet: Color,
    amber: Color,
    rose: Color,
    slate: Color,
}

fn hw_palette(dark: bool) -> HwPalette {
    if dark {
        HwPalette {
            blue: Color::hex(0x5B95FF),
            cyan: Color::hex(0x38B6C9),
            emerald: Color::hex(0x34C78A),
            violet: Color::hex(0x9580F0),
            amber: Color::hex(0xDFA542),
            rose: Color::hex(0xE0606A),
            slate: Color::hex(0x8B96AA),
        }
    } else {
        HwPalette {
            blue: Color::hex(0x2563EB),
            cyan: Color::hex(0x0E8599),
            emerald: Color::hex(0x159960),
            violet: Color::hex(0x6E56CF),
            amber: Color::hex(0xC98218),
            rose: Color::hex(0xCF404A),
            slate: Color::hex(0x556074),
        }
    }
}

fn os_arch_label() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "macOS · arm64",
        ("macos", "x86_64") => "macOS · x86_64",
        ("windows", "x86_64") => "Windows · x64",
        ("windows", "aarch64") => "Windows · ARM64",
        ("linux", "x86_64") => "Linux · x86_64",
        ("linux", "aarch64") => "Linux · ARM64",
        _ => std::env::consts::ARCH,
    }
}

/// Draw a clean tonal icon tile (`r`) containing a crisp pure-vector hardware glyph (no noisy outline).
fn draw_hw_icon_tile(c: &mut Canvas, r: Rect, icon: HwIcon, accent: Color, dark: bool) {
    let rad = (r.w.min(r.h) * 0.26).clamp(6.0, 10.0);
    c.fill_round_rect(r, rad, accent.with_alpha(if dark { 0.14 } else { 0.10 }));
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let s = (r.w.min(r.h) * 0.26).max(4.0);
    let sw = if r.w >= 30.0 { 1.6 } else { 1.4 };

    match icon {
        HwIcon::Chip => {
            let die = Rect::new(cx - s * 0.72, cy - s * 0.72, s * 1.44, s * 1.44);
            c.stroke_round_rect(die, 2.2, sw, accent);
            let inner = Rect::new(cx - s * 0.30, cy - s * 0.30, s * 0.60, s * 0.60);
            c.fill_round_rect(inner, 1.2, accent.with_alpha(0.75));
            for k in [-0.42f32, 0.0, 0.42] {
                let d = s * k;
                c.line(cx + d, die.y - s * 0.32, cx + d, die.y, 1.3, accent);
                c.line(cx + d, die.bottom(), cx + d, die.bottom() + s * 0.32, 1.3, accent);
                c.line(die.x - s * 0.32, cy + d, die.x, cy + d, 1.3, accent);
                c.line(die.right(), cy + d, die.right() + s * 0.32, cy + d, 1.3, accent);
            }
        }
        HwIcon::Cores => {
            let gap = s * 0.22;
            let cell = s * 0.76;
            let x0 = cx - cell - gap * 0.5;
            let x1 = cx + gap * 0.5;
            let y0 = cy - cell - gap * 0.5;
            let y1 = cy + gap * 0.5;
            c.fill_round_rect(Rect::new(x0, y0, cell, cell), 2.0, accent);
            c.fill_round_rect(Rect::new(x1, y0, cell, cell), 2.0, accent);
            c.fill_round_rect(Rect::new(x0, y1, cell, cell), 2.0, accent.with_alpha(0.42));
            c.stroke_round_rect(Rect::new(x1, y1, cell, cell), 2.0, 1.35, accent);
        }
        HwIcon::Memory => {
            let body = Rect::new(cx - s * 1.05, cy - s * 0.56, s * 2.10, s * 1.04);
            c.stroke_round_rect(body, 2.0, sw, accent);
            for k in [-0.62f32, 0.0, 0.62] {
                let chip = Rect::new(cx + s * k - s * 0.20, cy - s * 0.32, s * 0.40, s * 0.54);
                c.fill_round_rect(chip, 1.0, accent.with_alpha(0.82));
            }
            for k in [-0.72f32, -0.36, 0.0, 0.36, 0.72] {
                let x = cx + s * k;
                c.line(x, body.bottom(), x, body.bottom() + s * 0.30, 1.3, accent);
            }
        }
        HwIcon::Gpu => {
            let card = Rect::new(cx - s * 1.05, cy - s * 0.68, s * 2.10, s * 1.36);
            c.stroke_round_rect(card, 2.4, sw, accent);
            let f1x = cx - s * 0.38;
            let f2x = cx + s * 0.42;
            c.stroke_circle(f1x, cy, s * 0.38, 1.35, accent);
            c.fill_circle(f1x, cy, s * 0.14, accent);
            c.stroke_circle(f2x, cy, s * 0.38, 1.35, accent.with_alpha(0.72));
            c.fill_circle(f2x, cy, s * 0.14, accent.with_alpha(0.72));
            c.line(cx - s * 0.70, card.bottom() + s * 0.22, cx + s * 0.25, card.bottom() + s * 0.22, 1.4, accent);
        }
        HwIcon::Neural => {
            // Connected neural-engine matrix nodes (3-layer lattice)
            let left = [(cx - s * 0.72, cy - s * 0.50), (cx - s * 0.72, cy + s * 0.50)];
            let mid = [(cx, cy - s * 0.72), (cx, cy), (cx, cy + s * 0.72)];
            let right = [(cx + s * 0.72, cy - s * 0.42), (cx + s * 0.72, cy + s * 0.42)];
            for &(x0, y0) in &left {
                for &(x1, y1) in &mid {
                    c.line(x0, y0, x1, y1, 1.1, accent.with_alpha(0.45));
                }
            }
            for &(x0, y0) in &mid {
                for &(x1, y1) in &right {
                    c.line(x0, y0, x1, y1, 1.1, accent.with_alpha(0.45));
                }
            }
            for &(x, y) in left.iter().chain(mid.iter()).chain(right.iter()) {
                c.fill_circle(x, y, s * 0.22, accent);
            }
        }
        HwIcon::Tpu => {
            // 3×3 systolic tensor matrix grid (MXU) with active diagonal & side rails
            let step = s * 0.62;
            let cell = s * 0.44;
            for r_i in 0..3 {
                for c_i in 0..3 {
                    let x = cx + (c_i as f32 - 1.0) * step - cell * 0.5;
                    let y = cy + (r_i as f32 - 1.0) * step - cell * 0.5;
                    let col = if r_i == c_i { accent } else { accent.with_alpha(0.42) };
                    c.fill_round_rect(Rect::new(x, y, cell, cell), 1.3, col);
                }
            }
        }
        HwIcon::Bandwidth => {
            let pts = [
                (cx + s * 0.18, cy - s * 0.98),
                (cx - s * 0.62, cy + s * 0.08),
                (cx + s * 0.02, cy + s * 0.08),
                (cx - s * 0.20, cy + s * 0.98),
                (cx + s * 0.64, cy - s * 0.10),
                (cx - s * 0.02, cy - s * 0.10),
                (cx + s * 0.18, cy - s * 0.98),
            ];
            c.polyline(&pts, sw, accent);
        }
        HwIcon::Health => {
            let pts = [
                (cx - s * 1.05, cy + s * 0.08),
                (cx - s * 0.54, cy + s * 0.08),
                (cx - s * 0.26, cy - s * 0.72),
                (cx + s * 0.12, cy + s * 0.72),
                (cx + s * 0.44, cy - s * 0.20),
                (cx + s * 0.64, cy + s * 0.08),
                (cx + s * 1.05, cy + s * 0.08),
            ];
            c.polyline(&pts, sw, accent);
        }
        HwIcon::Activity => {
            let pts = [
                (cx - s * 0.95, cy + s * 0.50),
                (cx - s * 0.35, cy - s * 0.15),
                (cx + s * 0.15, cy + s * 0.22),
                (cx + s * 0.88, cy - s * 0.56),
            ];
            c.polyline(&pts, sw, accent);
            c.fill_circle(cx + s * 0.88, cy - s * 0.56, 2.2, accent);
        }
        HwIcon::Engine => {
            for (i, dy) in [-0.62f32, 0.0, 0.62].into_iter().enumerate() {
                let y = cy + s * dy;
                let w = s * (1.85 - i as f32 * 0.16);
                let bar = Rect::new(cx - w * 0.5, y - s * 0.18, w, s * 0.36);
                if i == 0 {
                    c.fill_round_rect(bar, 1.8, accent);
                } else {
                    c.stroke_round_rect(bar, 1.8, 1.35, accent.with_alpha(if i == 1 { 0.85 } else { 0.55 }));
                }
            }
        }
        HwIcon::Layers => {
            let top = [
                (cx, cy - s * 0.85),
                (cx + s * 0.95, cy - s * 0.32),
                (cx, cy + s * 0.20),
                (cx - s * 0.95, cy - s * 0.32),
                (cx, cy - s * 0.85),
            ];
            c.polyline(&top, sw, accent);
            let mid = [
                (cx - s * 0.92, cy + s * 0.16),
                (cx, cy + s * 0.68),
                (cx + s * 0.92, cy + s * 0.16),
            ];
            c.polyline(&mid, 1.35, accent.with_alpha(0.75));
            let bot = [
                (cx - s * 0.78, cy + s * 0.56),
                (cx, cy + s * 1.00),
                (cx + s * 0.78, cy + s * 0.56),
            ];
            c.polyline(&bot, 1.2, accent.with_alpha(0.45));
        }
        HwIcon::Rocket => {
            c.stroke_circle(cx, cy, s * 0.86, sw, accent);
            c.line(cx, cy, cx + s * 0.52, cy - s * 0.48, sw, accent);
            c.fill_circle(cx, cy, 2.2, accent);
            c.line(cx - s * 0.56, cy + s * 0.44, cx + s * 0.56, cy + s * 0.44, 1.2, accent.with_alpha(0.45));
        }
    }
}

/// Vendor-aware accent color for a detected GPU.
fn gpu_vendor_color(g: &sys::GpuInfo, pal: HwPalette) -> Color {
    let v = g.vendor.to_ascii_lowercase();
    let n = g.name.to_ascii_lowercase();
    if v.contains("nvidia") || n.contains("nvidia") || n.contains("rtx") || n.contains("gtx") {
        pal.emerald
    } else if v.contains("amd") || n.contains("radeon") {
        pal.rose
    } else if v.contains("intel") || n.contains("arc") || n.contains("iris") {
        pal.cyan
    } else if v.contains("apple") || n.contains("apple") {
        pal.violet
    } else {
        pal.blue
    }
}

/// Compact tonal pill badge drawn inline inside a rect (borderless except in high-contrast mode).
fn draw_pill(ui: &mut Ui, r: Rect, text: &str, fg: Color, bg: Color, border: Option<Color>, size: f32, font: Font) {
    let rad = (r.h * 0.48).min(9.0);
    ui.canvas.fill_round_rect(r, rad, bg);
    if ui.theme.high_contrast {
        if let Some(b) = border {
            ui.canvas.stroke_round_rect(r, rad, 1.0, b);
        }
    }
    ui.label_center(r, text, size, font, fg);
}

/// Compact horizontal progress bar with safe radius clamping (RTL-aware).
fn draw_meter(ui: &mut Ui, r: Rect, frac: f32, fill: Color, track: Color) {
    let rad = (r.h * 0.5).min(4.0);
    ui.canvas.fill_round_rect(r, rad, track);
    let fw = (r.w * frac.clamp(0.0, 1.0)).min(r.w);
    if fw >= 1.5 {
        let seg = ui.at(r, 0.0, fw, r.y, r.h);
        ui.canvas.fill_round_rect(seg, rad.min(fw * 0.5), fill);
    }
}

/// Format small byte counts cleanly for live telemetry pills (e.g. `464 KB` instead of `0.0 GB`).
fn format_live_mem(bytes: u64) -> String {
    if bytes == 0 {
        "0 MB".into()
    } else if bytes < (100u64 << 20) {
        util::mem_bytes(bytes as f64)
    } else {
        format!("{:.2} GB", bytes as f64 / (1u64 << 30) as f64)
    }
}

/// Practical local LLM tier evaluated live against this machine's RAM, VRAM, and memory bandwidth.
struct ModelTier {
    label: &'static str,
    examples: &'static str,
    /// Approximate Q4_K_M weight bytes read per generated token (in GiB).
    weights_gb: f64,
    /// Total runtime memory footprint including 4K context KV cache & activations (in GiB).
    total_gb: f64,
}

const MODEL_TIERS: [ModelTier; 5] = [
    ModelTier { label: "1B – 3B", examples: "Llama 3.2 · Qwen 2.5 · Gemma 3", weights_gb: 1.9, total_gb: 2.5 },
    ModelTier { label: "7B – 8B", examples: "Llama 3.1 · Mistral · Qwen 2.5", weights_gb: 4.7, total_gb: 5.8 },
    ModelTier { label: "14B", examples: "Qwen 2.5 14B · Phi-4 14B", weights_gb: 8.8, total_gb: 10.6 },
    ModelTier { label: "32B – 34B", examples: "Qwen 2.5 32B · DeepSeek-R1 32B", weights_gb: 19.5, total_gb: 22.5 },
    ModelTier { label: "70B", examples: "Llama 3.3 70B · Qwen 2.5 72B", weights_gb: 40.5, total_gb: 45.0 },
];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TierFit {
    Instant,
    Smooth,
    Tight,
    Exceeds,
}

/// Usable accelerator/RAM budget in GiB for running local 4-bit models smoothly without thrashing.
fn effective_usable_gb(machine: &sys::Machine, gpu: Option<&sys::GpuInfo>, accelerators: &[sys::AiAccelerator], cuda_active: bool) -> f64 {
    const GIB: f64 = (1u64 << 30) as f64;
    let total_ram_gb = (machine.memory as f64 / GIB).max(1.0);
    // Cloud TPU HBM takes priority when attached (e.g. 64 GB HBM across 4× TPU v5e).
    if let Some(tpu_mem) = accelerators.iter().filter(|a| a.kind == sys::AcceleratorKind::Tpu).filter_map(|a| a.memory_bytes).max() {
        let hbm_gb = tpu_mem as f64 / GIB;
        if hbm_gb >= 4.0 {
            return hbm_gb * 0.92;
        }
    }
    if let Some(g) = gpu {
        if g.vram_total > 0 {
            let vram_gb = g.vram_total as f64 / GIB;
            if g.unified {
                return vram_gb.min(total_ram_gb * 0.85);
            }
            if cuda_active {
                return vram_gb * 0.92;
            }
        }
    }
    total_ram_gb * 0.78
}

fn evaluate_tier(tier: &ModelTier, usable_gb: f64, total_ram_gb: f64, bandwidth_gb_s: Option<f64>) -> (TierFit, Option<f64>) {
    let fit = if tier.total_gb <= usable_gb * 0.45 {
        TierFit::Instant
    } else if tier.total_gb <= usable_gb * 0.90 {
        TierFit::Smooth
    } else if tier.total_gb <= total_ram_gb * 0.94 {
        TierFit::Tight
    } else {
        TierFit::Exceeds
    };
    let tok_s = bandwidth_gb_s.and_then(|bw| {
        if fit == TierFit::Exceeds || bw <= 0.0 {
            None
        } else {
            // Realistic ~72% bandwidth efficiency for 4-bit matvec; penalise tight disk/RAM-spill tiers.
            let eff = if fit == TierFit::Tight { 0.35 } else { 0.72 };
            Some((bw * eff / tier.weights_gb).clamp(0.5, 450.0))
        }
    });
    (fit, tok_s)
}

fn recommended_local_tiers(usable_gb: f64) -> (&'static str, &'static str) {
    if usable_gb >= 56.0 {
        (mark("Up to 70B (Q4_K_M) · 32B (Q8_0)"), mark("Up to 14B – 32B (QLoRA)"))
    } else if usable_gb >= 26.0 {
        (mark("Up to 32B (Q4_K_M) · 14B (Q8_0)"), mark("Up to 7B – 14B (QLoRA)"))
    } else if usable_gb >= 14.0 {
        (mark("Up to 14B (Q4_K_M) · 8B (Q8_0)"), mark("Up to 7B (QLoRA)"))
    } else if usable_gb >= 7.0 {
        (mark("Up to 8B (Q4_K_M) · 3B (Q8_0)"), mark("Up to 3B (QLoRA)"))
    } else {
        (mark("Up to 3B (Q4_K_M)"), mark("Tiny / 1B (LoRA)"))
    }
}

/// Render a framed pro KPI card with machined vector icon tile, title/badge row, bold metric,
/// and a custom bottom visual bar or caption.
#[allow(clippy::too_many_arguments)]
fn draw_kpi_card(
    ui: &mut Ui,
    r: Rect,
    icon: HwIcon,
    accent: Color,
    border_override: Option<Color>,
    caption: &str,
    pill: Option<(&str, Color)>,
    value: &str,
    value_color: Color,
    tooltip: String,
    bottom: impl FnOnce(&mut Ui, Rect),
) {
    let t = ui.theme.clone();
    let hov = ui.hover(r);
    ui.canvas.fill_round_rect(r, 10.0, if hov { t.surface.mix(t.ink, 0.03) } else { t.surface });
    if let Some(bcol) = border_override {
        ui.canvas.stroke_round_rect(r, 10.0, 1.0, bcol);
    } else if t.high_contrast {
        ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
    }

    // Leading machined 34x34 icon tile.
    let icon_r = ui.at(r, 12.0, 34.0, r.y + 11.0, 34.0);
    draw_hw_icon_tile(ui.canvas, icon_r, icon, accent, t.dark);

    let x_off = 54.0;
    let cw = (r.w - x_off - 12.0).max(40.0);

    // Top row: caption + optional trailing pill (only if both fit without overlap).
    let cap_w = ui.text_width(caption, 10.5, Font::Medium);
    let mut cap_avail = cw;
    if let Some((ptxt, pcol)) = pill {
        let pw = ui.text_width(ptxt, 10.0, Font::Mono) + 12.0;
        if cap_w + pw + 8.0 <= cw {
            let pr = ui.at(r, x_off + cw - pw, pw, r.y + 9.0, 17.0);
            draw_pill(
                ui,
                pr,
                ptxt,
                pcol,
                pcol.with_alpha(if t.dark { 0.18 } else { 0.11 }),
                Some(pcol.with_alpha(0.26)),
                10.0,
                Font::Mono,
            );
            cap_avail = (cw - pw - 6.0).max(24.0);
        }
    }
    ui.label(ui.at(r, x_off, cap_avail, r.y + 9.0, 16.0), caption, 10.5, Font::Medium, t.muted);

    // Middle row: bold value.
    ui.label(ui.at(r, x_off, cw, r.y + 26.0, 22.0), value, 15.5, Font::Bold, value_color);

    // Bottom visual strip (full card inner width).
    let foot = ui.at(r, 12.0, (r.w - 24.0).max(40.0), r.y + 53.0, 19.0);
    bottom(ui, foot);

    if hov {
        ui.tooltip(r, tooltip);
    }
}

/// Render a framed live telemetry sparkline card with gridlines, right-aligned live wave,
/// endpoint pulse dot, and peak/cap footer.
#[allow(clippy::too_many_arguments)]
fn draw_telemetry_card(
    ui: &mut Ui,
    r: Rect,
    icon: HwIcon,
    accent: Color,
    title: &str,
    live_badge: &str,
    values: &[f32],
    top: f32,
    top_label: &str,
    peak_label: &str,
    cap_label: &str,
) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.surface);
    if t.high_contrast {
        ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
    }

    let pad = 12.0;
    let inner_w = (r.w - pad * 2.0).max(60.0);

    // Header: icon tile + title + live colored value pill.
    let ic_r = ui.at(r, pad, 22.0, r.y + 10.0, 22.0);
    draw_hw_icon_tile(ui.canvas, ic_r, icon, accent, t.dark);
    let badge_w = (ui.text_width(live_badge, 11.0, Font::Mono) + 14.0).min(inner_w * 0.42);
    let badge_r = ui.at(r, r.w - pad - badge_w, badge_w, r.y + 11.0, 20.0);
    draw_pill(
        ui,
        badge_r,
        live_badge,
        accent,
        accent.with_alpha(if t.dark { 0.18 } else { 0.11 }),
        Some(accent.with_alpha(0.28)),
        11.0,
        Font::Mono,
    );
    let title_w = (inner_w - 28.0 - badge_w - 6.0).max(30.0);
    ui.label(ui.at(r, pad + 28.0, title_w, r.y + 12.0, 18.0), title, 12.5, Font::Bold, t.ink);

    // Plot well.
    let plot_h = (r.h - 66.0).max(46.0);
    let plot = Rect::new(r.x + pad, r.y + 38.0, inner_w, plot_h);
    ui.canvas.fill_round_rect(plot, 6.0, t.inset);
    ui.canvas.stroke_round_rect(plot, 6.0, 1.0, t.border.with_alpha(0.65));

    // Subtle horizontal reference gridlines (25%, 50%, 75%).
    for frac in [0.25f32, 0.50, 0.75] {
        let gy = plot.y + plot.h * frac;
        ui.canvas.line(plot.x + 1.0, gy, plot.right() - 1.0, gy, 1.0, t.grid.with_alpha(0.75));
    }

    // Plot curve anchored right-to-left (latest sample on trailing/right edge like Activity Monitor).
    let safe_top = top.max(1e-4);
    let inner_plot = plot.pad(4.0, 6.0, 4.0, 4.0);
    ui.canvas.push_clip(plot.inset(1.0));
    if !values.is_empty() {
        let n = values.len();
        let step_x = inner_plot.w / (HISTORY.saturating_sub(1).max(1)) as f32;
        let pts: Vec<(f32, f32)> = if n >= 2 {
            values
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let from_end = (n - 1 - i) as f32;
                    let x = (inner_plot.right() - from_end * step_x).clamp(inner_plot.x, inner_plot.right());
                    let frac = (*v / safe_top).clamp(0.0, 1.0);
                    let y = inner_plot.bottom() - frac * inner_plot.h;
                    (x, y)
                })
                .collect()
        } else {
            let frac = (values[0] / safe_top).clamp(0.0, 1.0);
            let y = inner_plot.bottom() - frac * inner_plot.h;
            let start_x = (inner_plot.right() - 22.0).max(inner_plot.x);
            vec![(start_x, y), (inner_plot.right(), y)]
        };
        if pts.len() >= 2 {
            ui.canvas.fill_under(&pts, plot.bottom() - 1.0, accent.with_alpha(if t.dark { 0.22 } else { 0.16 }));
            ui.canvas.polyline(&pts, 1.8, accent);
            if let Some(&(lx, ly)) = pts.last() {
                // Faint horizontal level reference across plot so low values are still visually legible.
                ui.canvas.line(inner_plot.x, ly, lx, ly, 1.0, accent.with_alpha(0.18));
                ui.canvas.fill_circle(lx, ly, 4.8, accent.with_alpha(0.24));
                ui.canvas.fill_circle(lx, ly, 2.4, accent);
            }
        }
    }
    ui.canvas.pop_clip();

    // Crisp scale captions inside plot corners.
    ui.label(Rect::new(plot.x + 6.0, plot.y + 3.0, 72.0, 13.0), top_label, 9.5, Font::Mono, t.muted);
    ui.label(Rect::new(plot.x + 6.0, plot.bottom() - 14.0, 36.0, 12.0), "0", 9.5, Font::Mono, t.muted.with_alpha(0.8));

    // Footer: peak on leading edge, capacity / window on trailing edge.
    let foot_y = plot.bottom() + 6.0;
    let half = inner_w * 0.54;
    ui.label(ui.at(r, pad, half, foot_y, 16.0), peak_label, 10.5, Font::Mono, t.muted);
    ui.label_right(ui.at(r, pad + half, inner_w - half, foot_y, 16.0), cap_label, 10.5, Font::Mono, t.muted);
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
                let mut parts = Vec::new();
                if let Some(cs) = g.core_summary() {
                    parts.push(cs);
                }
                if g.vram_total > 0 {
                    parts.push(util::mem_bytes(g.vram_total as f64));
                }
                if parts.is_empty() {
                    g.name.clone()
                } else {
                    format!("{} ({})", g.name, parts.join(", "))
                }
            }).collect();
            s.push_str(&format!("Detected GPUs: {}. ", list.join(", ")));
        }
        if !self.accelerators.is_empty() {
            let list: Vec<String> = self.accelerators.iter().map(|a| {
                let mut parts = Vec::new();
                if let Some(c) = a.cores {
                    parts.push(format!("{c} {}", a.core_unit));
                }
                if let Some(t) = a.peak_tops {
                    parts.push(format!("{t:.0} {}", a.tops_unit));
                }
                if let Some(m) = a.memory_bytes {
                    parts.push(format!("{} HBM", util::mem_bytes(m as f64)));
                }
                if parts.is_empty() {
                    a.name.clone()
                } else {
                    format!("{} ({})", a.name, parts.join(", "))
                }
            }).collect();
            s.push_str(&format!("Neural / NPU / TPU accelerators: {}. ", list.join(", ")));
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
        let accels_json = Json::Array(self.accelerators.iter().map(accelerator_json).collect());
        let cuda_drv = self.cuda_driver.map(|(maj, min)| format!("{maj}.{min}"));
        let cores_json = Json::Array(
            self.machine
                .core_list
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    obj! {
                        "id" => c.id as i64,
                        "type" => c.kind.label(),
                        "badge" => c.kind.badge(),
                        "cluster" => c.cluster as i64,
                        "logical_threads" => c.logical_threads as i64,
                        "max_mhz" => c.max_mhz.map(|v| v as i64),
                        "l2_kb" => c.l2_kb.map(|v| v as i64),
                        "load_pct" => self.core_loads.get(i).map(|&v| v as f64),
                    }
                })
                .collect(),
        );
        let mut j = obj! {
            "machine" => obj! {
                "chip" => self.machine.chip.clone(),
                "os" => self.machine.os_name,
                "arch" => self.machine.arch,
                "cores" => self.machine.cores as i64,
                "physical_cores" => self.machine.physical_cores as i64,
                "performance_cores" => self.machine.performance_cores as i64,
                "efficiency_cores" => self.machine.efficiency_cores as i64,
                "low_power_cores" => self.machine.low_power_cores as i64,
                "core_list" => cores_json,
                "memory" => self.machine.memory as i64,
                "bandwidth_gb_s" => bw,
            },
            "gpu" => primary_gpu,
            "gpus" => gpus_json,
            "accelerators" => accels_json,
            "tpu_supported" => true,
            "tpu_runtime_available" => modeldive_engine::gpu::tpu_runtime_available(),
            "npu_runtime_available" => modeldive_engine::gpu::npu_runtime_available(),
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
        let pal = hw_palette(t.dark);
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
            let logical_loads = self.core_sampler.sample();
            if !logical_loads.is_empty() {
                let mut per_phys = Vec::with_capacity(self.machine.core_list.len());
                let mut cursor = 0usize;
                for c in &self.machine.core_list {
                    let tcnt = (c.logical_threads as usize).max(1);
                    let end = (cursor + tcnt).min(logical_loads.len());
                    if cursor < end {
                        let sum: f32 = logical_loads[cursor..end].iter().sum();
                        per_phys.push((sum / (end - cursor) as f32).clamp(0.0, 100.0));
                        cursor = end;
                    } else if let Some(&v) = logical_loads.get(c.id) {
                        per_phys.push(v.clamp(0.0, 100.0));
                    } else {
                        per_phys.push(0.0);
                    }
                }
                self.core_loads = per_phys;
            }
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
        let (r, clicked) = crate::components::header::header_bound(
            ui,
            r,
            &tr("Hardware"),
            &tr("Live system telemetry, GPU accelerators, memory bandwidth, and local AI model capacity on this computer."),
            &actions,
            binds,
        );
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
        let backend = modeldive_engine::gpu::backend_name();
        let cuda_active = modeldive_engine::gpu::cuda_available();
        let metal_active = cfg!(target_os = "macos") && backend.contains("Metal");
        let gpu_accel_active = metal_active || cuda_active;
        let mut do_refresh = false;
        let mut do_demo = false;
        let mut do_open = false;
        let mut do_zoo = false;

        ui.scroll(id("hw-scroll"), r, |ui, r| {
            // Reserve a clean gutter on the scrollbar edge so trailing labels never touch the thumb in LTR or RTL.
            let r = if ui.state.rtl { r.pad(12.0, 0.0, 0.0, 0.0) } else { r.pad(0.0, 0.0, 12.0, 0.0) };
            let mut y = r.y;

            // =========================================================================
            // 1. SIX PRO HARDWARE KPI CARDS (3×2 on desktop/compact, 2×3 on narrow)
            // =========================================================================
            let kpi_cols = if r.w >= 640.0 { 3 } else { 2 };
            let kpi_rows = if kpi_cols == 3 { 2 } else { 3 };
            let kpi_h = 78.0;
            let kpi_gap = 9.0;
            let mut kpi_rects: Vec<Rect> = Vec::with_capacity(6);
            for row_i in 0..kpi_rows {
                let row_r = Rect::new(r.x, y + row_i as f32 * (kpi_h + kpi_gap), r.w, kpi_h);
                kpi_rects.extend(row_r.columns(kpi_cols, kpi_gap));
            }

            // Card 0: Processor / Chip
            let arch_lbl = os_arch_label();
            let apple_unified = self.machine.chip.contains("Apple")
                || self.gpu.as_ref().is_some_and(|g| g.vendor.eq_ignore_ascii_case("Apple"));
            let chip_sub = if self.gpu.as_ref().is_some_and(|g| g.unified) {
                if apple_unified {
                    tr("Unified SoC · Shared CPU/GPU memory")
                } else {
                    String::from("Integrated GPU · Shared RAM")
                }
            } else if gpu_accel_active {
                tr("Hardware-accelerated compute active")
            } else {
                tr("Multi-core SIMD CPU compute")
            };
            draw_kpi_card(
                ui,
                kpi_rects[0],
                HwIcon::Chip,
                pal.blue,
                None,
                &tr("PROCESSOR"),
                Some((arch_lbl, pal.blue)),
                &self.machine.chip,
                t.ink,
                format!("{} ({})", self.machine.chip, arch_lbl),
                |ui, foot| {
                    ui.label(foot, &chip_sub, 11.0, Font::Regular, t.muted);
                },
            );

            // Card 1: CPU Cores Topology
            let p_cores = self.machine.performance_cores;
            let e_cores = self.machine.efficiency_cores;
            let lp_cores = self.machine.low_power_cores;
            let phys_cores = self.machine.physical_cores;
            let core_pill = if lp_cores > 0 {
                format!("{p_cores}P+{e_cores}E+{lp_cores}LP")
            } else if e_cores > 0 {
                format!("{p_cores}P + {e_cores}E")
            } else if self.machine.cores > phys_cores {
                format!("{phys_cores}C / {}T", self.machine.cores)
            } else {
                tr("Symmetric")
            };
            let core_val = if self.machine.cores > phys_cores {
                trf("{} cores ({}T)", &[&phys_cores, &self.machine.cores])
            } else {
                trf("{} cores", &[&phys_cores])
            };
            draw_kpi_card(
                ui,
                kpi_rects[1],
                HwIcon::Cores,
                pal.cyan,
                None,
                &tr("CPU CORES"),
                Some((&core_pill, pal.cyan)),
                &core_val,
                t.ink,
                if lp_cores > 0 {
                    trf("{} physical cores ({}P + {}E + {}LP) · {} threads", &[&phys_cores, &p_cores, &e_cores, &lp_cores, &self.machine.cores])
                } else if e_cores > 0 {
                    trf("{} physical cores ({} performance + {} efficiency) · {} threads", &[&phys_cores, &p_cores, &e_cores, &self.machine.cores])
                } else {
                    trf("{} physical cores · {} logical threads", &[&phys_cores, &self.machine.cores])
                },
                |ui, foot| {
                    // Mini visual core topology blocks colored by tier (P blue, E emerald, LP amber, Std cyan).
                    let total_blocks = self.machine.core_list.len().clamp(1, 24);
                    let lbl = if e_cores > 0 || lp_cores > 0 {
                        tr("Hybrid cores")
                    } else if self.machine.cores > phys_cores {
                        tr("SMT layout")
                    } else {
                        tr("All cores")
                    };
                    let lw = ui.text_width(&lbl, 10.5, Font::Regular) + 6.0;
                    let bar_w = (foot.w - lw - 8.0).max(40.0);
                    let gap = 2.0;
                    let bw = ((bar_w - gap * (total_blocks.saturating_sub(1)) as f32) / total_blocks as f32).clamp(3.0, 12.0);
                    let step = (self.machine.core_list.len() as f32 / total_blocks as f32).max(1.0);
                    for i in 0..total_blocks {
                        let bx = i as f32 * (bw + gap);
                        if bx + bw > bar_w + 0.5 {
                            break;
                        }
                        let src_i = ((i as f32 * step).floor() as usize).min(self.machine.core_list.len().saturating_sub(1));
                        let col = match self.machine.core_list.get(src_i).map(|c| c.kind).unwrap_or(sys::CoreKind::Standard) {
                            sys::CoreKind::Performance => pal.blue,
                            sys::CoreKind::Efficiency => pal.emerald,
                            sys::CoreKind::LowPower => pal.amber,
                            sys::CoreKind::Standard => pal.cyan,
                        };
                        let br = ui.at(foot, bx, bw, foot.y + 5.0, 9.0);
                        ui.canvas.fill_round_rect(br, 2.0, col);
                    }
                    ui.label_right(ui.at(foot, foot.w - lw, lw, foot.y + 2.0, 16.0), &lbl, 10.5, Font::Regular, t.muted);
                },
            );

            // Card 2: System Memory (RAM)
            let total_mem = self.machine.memory.max(1);
            let used_sys = total_mem.saturating_sub(avail);
            let used_pct = (used_sys as f32 / total_mem as f32).clamp(0.0, 1.0);
            let app_frac = (used as f32 / total_mem as f32).clamp(0.0, 1.0);
            let other_frac = (used_pct - app_frac).max(0.0);
            let free_pill = trf("{} free", &[&util::mem_bytes(avail as f64)]);
            let mem_val = util::mem_bytes(self.machine.memory as f64);
            let ram_col = if pressure == 2 { pal.rose } else if pressure == 1 { pal.amber } else { pal.emerald };
            draw_kpi_card(
                ui,
                kpi_rects[2],
                HwIcon::Memory,
                pal.emerald,
                None,
                &tr("SYSTEM MEMORY"),
                Some((&free_pill, ram_col)),
                &mem_val,
                t.ink,
                trf("{} installed · {} used · {} available right now", &[&mem_val, &util::mem_bytes(used_sys as f64), &util::mem_bytes(avail as f64)]),
                |ui, foot| {
                    let pct_lbl = format!("{:.0}%", used_pct * 100.0);
                    let pw = ui.text_width(&pct_lbl, 10.5, Font::Mono) + 6.0;
                    let bar = ui.at(foot, 0.0, (foot.w - pw - 6.0).max(40.0), foot.y + 6.0, 7.0);
                    ui.canvas.fill_round_rect(bar, 3.5, t.track);
                    let ow = bar.w * other_frac;
                    let aw = bar.w * app_frac;
                    if ow >= 1.5 {
                        let seg = ui.at(bar, 0.0, ow, bar.y, bar.h);
                        ui.canvas.fill_round_rect(seg, 3.5f32.min(ow * 0.5), ram_col.with_alpha(0.62));
                    }
                    if aw >= 1.5 {
                        let seg = ui.at(bar, ow, aw.min(bar.w - ow), bar.y, bar.h);
                        ui.canvas.fill_round_rect(seg, 3.5f32.min(seg.w * 0.5), pal.blue);
                    }
                    ui.label_right(ui.at(foot, foot.w - pw, pw, foot.y + 2.0, 16.0), &pct_lbl, 10.5, Font::Mono, t.ink2);
                },
            );

            // Card 3: GPU & VRAM (with GPU Core Count pill & live GPU utilization!)
            if let Some(gpu) = &self.gpu {
                let short = short_gpu_name(&gpu.name);
                let core_badge = gpu.core_summary().unwrap_or_else(|| short.clone());
                let kind_cap = if gpu.unified {
                    if gpu.vendor.eq_ignore_ascii_case("Apple") || self.machine.chip.contains("Apple") {
                        tr("GPU · UNIFIED")
                    } else {
                        String::from("GPU · INTEGRATED")
                    }
                } else {
                    tr("GPU · DEDICATED")
                };
                let gpu_val = if gpu.vram_total > 0 { util::mem_bytes(gpu.vram_total as f64) } else { short.clone() };
                let vram_used = gpu.vram_used.unwrap_or(0);
                let vram_frac = if gpu.vram_total > 0 { (vram_used as f32 / gpu.vram_total as f32).clamp(0.0, 1.0) } else { 0.0 };
                let util_frac = gpu.utilization_pct.map(|u| (u / 100.0).clamp(0.0, 1.0));
                let vcol = gpu_vendor_color(gpu, pal);
                let mut tip_parts = vec![gpu.name.clone()];
                if let Some(cs) = gpu.core_summary() {
                    tip_parts.push(cs);
                }
                if let Some(tc) = gpu.tensor_cores {
                    tip_parts.push(format!("{tc} Tensor cores"));
                }
                if let Some(arch) = &gpu.arch {
                    tip_parts.push(arch.clone());
                }
                if gpu.vram_total > 0 {
                    tip_parts.push(format!("{} ({})", util::mem_bytes(gpu.vram_total as f64), if gpu.unified { tr("Unified memory") } else { tr("Dedicated VRAM") }));
                }
                let tip = tip_parts.join(" · ");
                draw_kpi_card(
                    ui,
                    kpi_rects[3],
                    HwIcon::Gpu,
                    vcol,
                    None,
                    &kind_cap,
                    Some((&core_badge, vcol)),
                    &gpu_val,
                    t.ink,
                    tip,
                    |ui, foot| {
                        let used_txt = match (gpu.utilization_pct, vram_used > 0) {
                            (Some(u), true) => format!("{u:.0}% · {}", format_live_mem(vram_used)),
                            (Some(u), false) => format!("{u:.0}% GPU"),
                            (None, true) => trf("{} active", &[&format_live_mem(vram_used)]),
                            (None, false) if gpu_accel_active => tr("Ready"),
                            (None, false) => tr("Idle"),
                        };
                        let uw = ui.text_width(&used_txt, 10.5, Font::Mono) + 6.0;
                        let bar = ui.at(foot, 0.0, (foot.w - uw - 6.0).max(40.0), foot.y + 6.0, 7.0);
                        let meter_f = util_frac.unwrap_or(vram_frac).max(if gpu_accel_active { 0.03 } else { 0.0 });
                        draw_meter(ui, bar, meter_f, vcol, t.track);
                        ui.label_right(ui.at(foot, foot.w - uw, uw, foot.y + 2.0, 16.0), &used_txt, 10.5, Font::Mono, t.ink2);
                    },
                );
            } else {
                draw_kpi_card(
                    ui,
                    kpi_rects[3],
                    HwIcon::Gpu,
                    pal.slate,
                    None,
                    &tr("GPU ACCELERATOR"),
                    Some((&tr("CPU only"), pal.slate)),
                    &tr("Not detected"),
                    t.ink2,
                    tr("No discrete or integrated GPU detected; inference runs on CPU SIMD."),
                    |ui, foot| {
                        ui.label(foot, &tr("Click Refresh below to re-probe GPUs"), 11.0, Font::Regular, t.muted);
                    },
                );
            }

            // Card 4: Memory Bandwidth
            let bw_val = bw_display.map(|b| format!("~{b:.0} GB/s")).unwrap_or_else(|| tr("Unknown"));
            let (bw_tier, bw_frac) = match bw_display {
                Some(b) if b >= 500.0 => (tr("Workstation"), ((b.ln() - 3.4) / 3.8).clamp(0.15, 1.0) as f32),
                Some(b) if b >= 200.0 => (tr("High-Speed"), ((b.ln() - 3.4) / 3.8).clamp(0.15, 1.0) as f32),
                Some(b) if b >= 80.0 => (tr("Standard"), ((b.ln() - 3.4) / 3.8).clamp(0.15, 1.0) as f32),
                Some(b) => (tr("Entry"), ((b.ln() - 3.4) / 3.8).clamp(0.12, 1.0) as f32),
                None => (tr("Unrated"), 0.0),
            };
            draw_kpi_card(
                ui,
                kpi_rects[4],
                HwIcon::Bandwidth,
                pal.amber,
                None,
                &tr("MEMORY BANDWIDTH"),
                Some((&bw_tier, pal.amber)),
                &bw_val,
                t.ink,
                tr("Peak memory bandwidth sets the upper bound for token generation speed (tok/s) in local LLMs."),
                |ui, foot| {
                    let note = tr("LLM tok/s ceiling");
                    let nw = ui.text_width(&note, 10.5, Font::Regular) + 6.0;
                    let bar = ui.at(foot, 0.0, (foot.w - nw - 6.0).max(40.0), foot.y + 6.0, 7.0);
                    draw_meter(ui, bar, bw_frac, pal.amber, t.track);
                    ui.label_right(ui.at(foot, foot.w - nw, nw, foot.y + 2.0, 16.0), &note, 10.5, Font::Regular, t.muted);
                },
            );

            // Card 5: Memory Pressure / Health (semantically colored!)
            let (p_col, p_lbl, p_pill, p_desc) = match pressure {
                0 => (pal.emerald, tr("Normal"), tr("Healthy"), tr("Plenty of headroom for local models")),
                1 => (pal.amber, tr("Warning"), tr("Elevated"), tr("Other apps use most RAM — close tabs for big models")),
                _ => (pal.rose, tr("Critical"), tr("High"), tr("RAM nearly full — prefer 4-bit or smaller models")),
            };
            let p_border = if pressure > 0 { Some(p_col.with_alpha(if t.dark { 0.55 } else { 0.45 })) } else { None };
            draw_kpi_card(
                ui,
                kpi_rects[5],
                HwIcon::Health,
                p_col,
                p_border,
                &tr("MEMORY HEALTH"),
                Some((&p_pill, p_col)),
                &p_lbl,
                p_col,
                p_desc.clone(),
                |ui, foot| {
                    ui.label(foot, &p_desc, 11.0, Font::Regular, t.ink2);
                },
            );

            y += kpi_rows as f32 * (kpi_h + kpi_gap) + 2.0;

            // =========================================================================
            // 2. LIVE TELEMETRY SPARKLINE CARDS (2 or 3 framed cards)
            // =========================================================================
            let has_gpu = self.gpu.as_ref().is_some_and(|g| g.vram_total > 0);
            let n_charts = if has_gpu { 3 } else { 2 };
            let chart_h = 124.0;
            let chart_rects = if r.w >= 640.0 {
                Rect::new(r.x, y, r.w, chart_h).columns(n_charts, 9.0)
            } else {
                (0..n_charts).map(|i| Rect::new(r.x, y + i as f32 * (chart_h + 9.0), r.w, chart_h)).collect()
            };
            let compact_charts = chart_rects[0].w < 260.0;
            let ram_top = (self.machine.memory as f32 / (1u64 << 30) as f32).max(1.0);
            let vram_top = self.gpu.as_ref().map(|g| (g.vram_total as f32 / (1u64 << 30) as f32).max(1.0)).unwrap_or(1.0);
            let mem_peak = self.memory.iter().copied().fold(0.0f32, f32::max);
            let cpu_peak = self.cpu.iter().copied().fold(0.0f32, f32::max);
            let vram_peak = self.vram.iter().copied().fold(0.0f32, f32::max);
            let live_cpu = self.cpu.last().copied().unwrap_or(0.0);
            let live_vram_bytes = self.gpu.as_ref().and_then(|g| g.vram_used).unwrap_or(0);

            let mem_peak_str = if mem_peak < 0.1 && used > 0 {
                format_live_mem(used.max((mem_peak * (1u64 << 30) as f32) as u64))
            } else {
                format!("{mem_peak:.2} GB")
            };
            let cpu_peak_str = format!("{cpu_peak:.1}");
            let mem_title = if compact_charts { tr("App memory") } else { tr("ModelDive memory") };
            let cpu_title = if compact_charts { tr("App CPU") } else { tr("ModelDive CPU") };
            let cpu_foot = if compact_charts {
                format!("{}c · {} s", self.machine.cores, HISTORY / 2)
            } else {
                trf("{} cores · {} s", &[&self.machine.cores, &(HISTORY / 2)])
            };

            draw_telemetry_card(
                ui,
                chart_rects[0],
                HwIcon::Memory,
                pal.blue,
                &mem_title,
                &format_live_mem(used),
                &self.memory,
                ram_top,
                &format!("{ram_top:.0} GB"),
                &trf("Peak {}", &[&mem_peak_str]),
                &trf("last {} s", &[&(HISTORY / 2)]),
            );
            draw_telemetry_card(
                ui,
                chart_rects[1],
                HwIcon::Activity,
                pal.cyan,
                &cpu_title,
                &format!("{live_cpu:.1} %"),
                &self.cpu,
                100.0,
                "100%",
                &trf("Peak {}%", &[&cpu_peak_str]),
                &cpu_foot,
            );
            if has_gpu {
                let vram_title = if compact_charts { tr("GPU VRAM") } else { tr("GPU / VRAM active") };
                let vram_cap_lbl = format!("Cap {}", util::mem_bytes(self.gpu.as_ref().map(|g| g.vram_total).unwrap_or(0) as f64));
                let vram_peak_lbl = if vram_peak < 0.05 && live_vram_bytes > 0 {
                    trf("Peak {}", &[&format_live_mem(live_vram_bytes)])
                } else {
                    trf("Peak {} GB", &[&format!("{vram_peak:.2}")])
                };
                draw_telemetry_card(
                    ui,
                    chart_rects[2],
                    HwIcon::Gpu,
                    pal.violet,
                    &vram_title,
                    &format_live_mem(live_vram_bytes),
                    &self.vram,
                    vram_top,
                    &format!("{vram_top:.0} GB"),
                    &vram_peak_lbl,
                    &vram_cap_lbl,
                );
            }
            let charts_total_h = if r.w >= 640.0 { chart_h } else { n_charts as f32 * (chart_h + 9.0) - 9.0 };
            y += charts_total_h + 10.0;

            // =========================================================================
            // 3. COMPUTE ENGINE & ACCELERATORS PANEL (GPUs, Neural Engine, NPUs & TPUs)
            // =========================================================================
            let gpu_count = self.gpus.len().min(4);
            let accel_count = self.accelerators.len().min(4);
            let has_tpu = self.accelerators.iter().any(|a| a.kind == sys::AcceleratorKind::Tpu);
            let show_tpu_slot = !has_tpu;
            let show_nvidia_tip = !cfg!(target_os = "macos") && !cuda_active && self.gpus.iter().any(|g| g.is_nvidia());
            let show_cpu_fallback = self.gpus.is_empty() && self.last_tick >= 0.5;
            let gpu_card_h = 58.0;
            let accel_card_h = 58.0;
            let tpu_slot_h = 40.0;
            let mut panel_h = 12.0 + 28.0 + 6.0 + 24.0 + 9.0; // top pad + header + gap + capability strip + gap
            let mut cards_added = 0usize;
            if gpu_count > 0 {
                panel_h += gpu_count as f32 * (gpu_card_h + 7.0);
                cards_added += gpu_count;
            } else if show_cpu_fallback {
                panel_h += 48.0;
                cards_added += 1;
            }
            if accel_count > 0 {
                panel_h += accel_count as f32 * (accel_card_h + 7.0);
                cards_added += accel_count;
            }
            if show_tpu_slot {
                panel_h += tpu_slot_h + 7.0;
                cards_added += 1;
            }
            if cards_added > 0 {
                panel_h -= 7.0;
            }
            if show_nvidia_tip {
                panel_h += 52.0;
            }
            panel_h += 12.0;

            let eng_panel = Rect::new(r.x, y, r.w, panel_h);
            ui.canvas.fill_round_rect(eng_panel, 10.0, t.surface);
            ui.canvas.stroke_round_rect(eng_panel, 10.0, 1.0, t.border);

            let pad = 12.0;
            let inner = eng_panel.pad(14.0, pad, 14.0, pad);
            let mut ey = inner.y;

            // Header row: icon + title + status pill + Refresh button (preserving `"refresh"` binding!).
            let refresh_lbl = tr("Refresh");
            let refresh_w = ui.button_width(&refresh_lbl).max(78.0);
            let refresh_r = ui.at(inner, inner.w - refresh_w, refresh_w, ey + 1.0, 26.0);
            if crate::components::act::button(ui, "refresh", refresh_r, &refresh_lbl, ButtonKind::Normal) {
                do_refresh = true;
            }
            let lead_avail = (inner.w - refresh_w - 12.0).max(80.0);
            let e_ic = ui.at(inner, 0.0, 26.0, ey + 1.0, 26.0);
            draw_hw_icon_tile(ui.canvas, e_ic, HwIcon::Engine, pal.blue, t.dark);
            let eng_title = tr("Compute Engine & Accelerators");
            let title_w = (ui.text_width(&eng_title, 13.5, Font::Bold) + 8.0).min((lead_avail - 34.0).max(40.0));
            ui.label(ui.at(inner, 34.0, title_w, ey + 5.0, 18.0), &eng_title, 13.5, Font::Bold, t.ink);

            let status_txt = if has_tpu {
                tr("TPU + GPU Ready")
            } else if gpu_accel_active && !self.accelerators.is_empty() {
                tr("GPU + Neural Ready")
            } else if gpu_accel_active {
                tr("GPU Accelerated")
            } else {
                tr("CPU Compute")
            };
            let status_col = if gpu_accel_active || has_tpu { pal.emerald } else { pal.slate };
            let status_w = ui.text_width(&status_txt, 10.5, Font::Medium) + 20.0;
            if 34.0 + title_w + 8.0 + status_w <= lead_avail {
                let sr = ui.at(inner, 34.0 + title_w + 6.0, status_w, ey + 4.0, 20.0);
                draw_pill(
                    ui,
                    sr,
                    &status_txt,
                    status_col,
                    status_col.with_alpha(if t.dark { 0.17 } else { 0.11 }),
                    Some(status_col.with_alpha(0.30)),
                    10.5,
                    Font::Medium,
                );
            }
            ey += 34.0;

            // Single-line scrollable capability chips (`hstrip` — never wraps to 2 lines!).
            let mut cap_chips: Vec<(String, Color, bool)> = Vec::new();
            for part in backend.split('+').map(str::trim).filter(|s| !s.is_empty()) {
                let active_dot = gpu_accel_active || part.contains("NEON") || part.contains("AVX") || part.contains("Accelerate");
                let col = if part.contains("Metal") || part.contains("CUDA") {
                    pal.emerald
                } else if part.contains("Accelerate") || part.contains("AMX") {
                    pal.blue
                } else {
                    pal.cyan
                };
                cap_chips.push((part.to_string(), col, active_dot));
            }
            for acc in &self.accelerators {
                let lbl = match (acc.cores, acc.peak_tops) {
                    (Some(c), Some(tp)) => format!("{} ({c}c · {tp:.0} {})", acc.kind.label(), acc.tops_unit),
                    (Some(c), None) => format!("{} ({c}c)", acc.kind.label()),
                    _ => acc.kind.label().to_string(),
                };
                let col = match acc.kind {
                    sys::AcceleratorKind::Tpu => pal.amber,
                    sys::AcceleratorKind::NeuralEngine => pal.violet,
                    sys::AcceleratorKind::Npu => pal.cyan,
                };
                cap_chips.push((lbl, col, acc.ready));
            }
            if !has_tpu {
                cap_chips.push((tr("TPU Ready (v2–v6e · Coral)"), pal.amber, modeldive_engine::gpu::tpu_runtime_available()));
            }
            if let Some((maj, min)) = self.cuda_driver {
                cap_chips.push((format!("CUDA {maj}.{min} Driver"), if cuda_active { pal.emerald } else { pal.amber }, cuda_active));
            }
            cap_chips.push((os_arch_label().to_string(), pal.slate, false));
            cap_chips.push((tr("Q4_K · Q8_0 · FP16 · BF16"), pal.violet, false));

            let chip_widths: Vec<f32> = cap_chips
                .iter()
                .map(|(txt, _, has_dot)| ui.text_width(txt, 11.0, Font::Medium) + if *has_dot { 24.0 } else { 16.0 })
                .collect();
            let total_chips_w: f32 = chip_widths.iter().sum::<f32>() + (chip_widths.len().saturating_sub(1)) as f32 * 6.0;
            let strip_r = Rect::new(inner.x, ey, inner.w, 24.0);
            crate::components::hstrip(ui, id("hw-caps-strip"), strip_r, total_chips_w, t.surface, |ui, view_r, off| {
                let mut cx = -off;
                for ((txt, col, has_dot), cw) in cap_chips.iter().zip(chip_widths.iter()) {
                    let cr = ui.at(view_r, cx, *cw, view_r.y + 1.0, 22.0);
                    ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                    ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                    if *has_dot {
                        let dot_r = ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0);
                        ui.canvas.fill_round_rect(dot_r, 3.0, *col);
                        ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                    } else {
                        ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                    }
                    cx += *cw + 6.0;
                }
            });
            ey += 32.0;

            // Detected GPUs as framed accelerator sub-cards (with GPU Core Count, Clusters, Tensor Cores & Live Load!).
            if gpu_count > 0 {
                let multi = self.gpus.len() > 1;
                for (idx, g) in self.gpus.iter().take(4).enumerate() {
                    let gc = Rect::new(inner.x, ey, inner.w, gpu_card_h);
                    let hov = ui.hover(gc);
                    ui.canvas.fill_round_rect(gc, 8.0, t.chrome);
                    ui.canvas.stroke_round_rect(gc, 8.0, 1.0, if hov { t.axis } else { t.border.with_alpha(0.75) });

                    let active_card = (idx == 0 && metal_active) || (g.is_nvidia() && cuda_active);
                    let vcol = gpu_vendor_color(g, pal);
                    let tile_r = ui.at(gc, 10.0, 36.0, gc.y + 11.0, 36.0);
                    draw_hw_icon_tile(ui.canvas, tile_r, HwIcon::Gpu, vcol, t.dark);

                    let show_meter = gc.w >= 600.0 && g.vram_total > 0;
                    let meter_w = if show_meter { 206.0 } else { 0.0 };
                    let mid_x = 58.0;
                    let mid_w = (gc.w - mid_x - meter_w - if show_meter { 22.0 } else { 12.0 }).max(100.0);

                    // Top line inside GPU card: Name + Active badge + GPU Core badge + optional Primary + Memory Type.
                    let mut ox = mid_x;
                    let name_w = (ui.text_width(&g.name, 13.0, Font::Bold) + 8.0).min(mid_w);
                    ui.label(ui.at(gc, ox, name_w, gc.y + 10.0, 19.0), &g.name, 13.0, Font::Bold, t.ink);
                    ox += name_w + 4.0;

                    let act_lbl = if active_card { tr("Active") } else { tr("Detected") };
                    let act_col = if active_card { pal.emerald } else { pal.slate };
                    let act_w = ui.text_width(&act_lbl, 10.0, Font::Medium) + 14.0;
                    if ox + act_w <= mid_x + mid_w {
                        let ar = ui.at(gc, ox, act_w, gc.y + 10.0, 18.0);
                        draw_pill(ui, ar, &act_lbl, act_col, act_col.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(act_col.with_alpha(0.30)), 10.0, Font::Medium);
                        ox += act_w + 6.0;
                    }
                    if let Some(core_lbl) = g.core_summary() {
                        let cw = ui.text_width(&core_lbl, 10.0, Font::Bold) + 14.0;
                        if ox + cw <= mid_x + mid_w {
                            let cr = ui.at(gc, ox, cw, gc.y + 10.0, 18.0);
                            draw_pill(ui, cr, &core_lbl, vcol, vcol.with_alpha(if t.dark { 0.20 } else { 0.11 }), Some(vcol.with_alpha(0.32)), 10.0, Font::Bold);
                            ox += cw + 6.0;
                        }
                    }
                    if multi && idx == 0 {
                        let pri = tr("Primary");
                        let pw = ui.text_width(&pri, 10.0, Font::Medium) + 14.0;
                        if ox + pw <= mid_x + mid_w {
                            let pr = ui.at(gc, ox, pw, gc.y + 10.0, 18.0);
                            draw_pill(ui, pr, &pri, pal.blue, pal.blue.with_alpha(0.12), Some(pal.blue.with_alpha(0.28)), 10.0, Font::Medium);
                            ox += pw + 6.0;
                        }
                    }
                    let mem_kind = if g.unified {
                        if g.vendor.eq_ignore_ascii_case("Apple") || self.machine.chip.contains("Apple") {
                            tr("Unified Memory")
                        } else {
                            String::from("Shared RAM")
                        }
                    } else {
                        tr("Dedicated VRAM")
                    };
                    let kw = ui.text_width(&mem_kind, 10.0, Font::Medium) + 14.0;
                    if ox + kw <= mid_x + mid_w {
                        let kr = ui.at(gc, ox, kw, gc.y + 10.0, 18.0);
                        draw_pill(ui, kr, &mem_kind, t.ink2, t.surface, Some(t.border), 10.0, Font::Medium);
                    }

                    // Bottom line inside GPU card: technical spec metadata (Vendor · Arch · Clusters/Tensor · VRAM · Bandwidth).
                    let mut meta_parts: Vec<String> = Vec::new();
                    if !g.vendor.is_empty() {
                        meta_parts.push(g.vendor.clone());
                    }
                    if let Some(arch) = &g.arch {
                        meta_parts.push(arch.clone());
                    }
                    if let Some(cl) = g.clusters {
                        let cl_lbl = if g.is_nvidia() { format!("{cl} SMs") } else { format!("{cl} clusters") };
                        meta_parts.push(cl_lbl);
                    }
                    if let Some(tc) = g.tensor_cores {
                        meta_parts.push(format!("{tc} Tensor cores"));
                    }
                    if g.vram_total > 0 {
                        match g.vram_used {
                            Some(u) if u > 0 => meta_parts.push(format!("{} / {}", format_live_mem(u), util::mem_bytes(g.vram_total as f64))),
                            _ => meta_parts.push(util::mem_bytes(g.vram_total as f64)),
                        }
                    }
                    if let Some(gb_s) = g.bandwidth_gb_s {
                        meta_parts.push(format!("~{gb_s:.0} GB/s"));
                    }
                    let meta = meta_parts.join("  ·  ");
                    ui.label(ui.at(gc, mid_x, mid_w, gc.y + 34.0, 17.0), &meta, 11.0, Font::Mono, t.ink2);

                    // Right-side Live GPU Utilization + VRAM gauge meter.
                    if show_meter {
                        let mx = gc.w - meter_w - 12.0;
                        let u_bytes = g.vram_used.unwrap_or(0);
                        let frac = (u_bytes as f32 / g.vram_total.max(1) as f32).clamp(0.0, 1.0);
                        let (top_lbl, top_val, bar_f) = if let Some(u_pct) = g.utilization_pct {
                            (tr("GPU load"), format!("{u_pct:.0}%"), (u_pct / 100.0).clamp(0.0, 1.0))
                        } else {
                            let pct_s = if u_bytes == 0 {
                                "0%".into()
                            } else if frac < 0.01 {
                                "< 1%".into()
                            } else {
                                format!("{:.0}%", frac * 100.0)
                            };
                            (tr("VRAM allocation"), pct_s, frac.max(if u_bytes > 0 { 0.02 } else { 0.0 }))
                        };
                        ui.label(ui.at(gc, mx, meter_w * 0.65, gc.y + 8.0, 15.0), &top_lbl, 10.5, Font::Medium, t.muted);
                        ui.label_right(ui.at(gc, mx + meter_w * 0.65, meter_w * 0.35, gc.y + 8.0, 15.0), &top_val, 10.5, Font::Mono, vcol);
                        let bar = ui.at(gc, mx, meter_w, gc.y + 26.0, 7.0);
                        draw_meter(ui, bar, bar_f, vcol, t.track);
                        let free_v = g.vram_total.saturating_sub(u_bytes);
                        ui.label(ui.at(gc, mx, meter_w, gc.y + 37.0, 14.0), &trf("{} available", &[&util::mem_bytes(free_v as f64)]), 10.5, Font::Mono, t.muted);
                    }

                    if hov {
                        ui.tooltip(gc, format!("{} · {}", g.name, meta));
                    }
                    ey += gpu_card_h + 7.0;
                }
            } else if show_cpu_fallback {
                let fb = Rect::new(inner.x, ey, inner.w, 42.0);
                ui.canvas.fill_round_rect(fb, 8.0, t.chrome);
                ui.canvas.stroke_round_rect(fb, 8.0, 1.0, t.border.with_alpha(0.75));
                ui.label(ui.at(fb, 12.0, (fb.w - 24.0).max(60.0), fb.y + 12.0, 18.0), &tr("No dedicated GPU detected — running on multi-core CPU SIMD."), 12.0, Font::Regular, t.ink2);
                ey += 48.0;
            }

            // Detected Dedicated AI Accelerators (Apple Neural Engine, NPUs, Cloud/Edge TPUs).
            for acc in self.accelerators.iter().take(4) {
                let ac = Rect::new(inner.x, ey, inner.w, accel_card_h);
                let hov = ui.hover(ac);
                let (acol, aicon) = match acc.kind {
                    sys::AcceleratorKind::Tpu => (pal.amber, HwIcon::Tpu),
                    sys::AcceleratorKind::NeuralEngine => (pal.violet, HwIcon::Neural),
                    sys::AcceleratorKind::Npu => (pal.cyan, HwIcon::Neural),
                };
                ui.canvas.fill_round_rect(ac, 8.0, t.chrome);
                ui.canvas.stroke_round_rect(ac, 8.0, 1.0, if hov { acol.with_alpha(0.75) } else { acol.with_alpha(if t.dark { 0.30 } else { 0.24 }) });

                let tile_r = ui.at(ac, 10.0, 36.0, ac.y + 11.0, 36.0);
                draw_hw_icon_tile(ui.canvas, tile_r, aicon, acol, t.dark);

                let show_right = ac.w >= 600.0;
                let right_w = if show_right { 206.0 } else { 0.0 };
                let mid_x = 58.0;
                let mid_w = (ac.w - mid_x - right_w - if show_right { 22.0 } else { 12.0 }).max(100.0);

                // Top line: Name + Ready pill + Core count pill + Peak TOPS pill.
                let mut ox = mid_x;
                let title_str = if acc.device_count > 1 {
                    format!("{}× {}", acc.device_count, acc.name)
                } else {
                    acc.name.clone()
                };
                let nw = (ui.text_width(&title_str, 13.0, Font::Bold) + 8.0).min(mid_w);
                ui.label(ui.at(ac, ox, nw, ac.y + 10.0, 19.0), &title_str, 13.0, Font::Bold, t.ink);
                ox += nw + 4.0;

                let st_lbl = if acc.ready { tr("Ready") } else { tr("Detected") };
                let st_col = if acc.ready { pal.emerald } else { pal.slate };
                let st_w = ui.text_width(&st_lbl, 10.0, Font::Medium) + 14.0;
                if ox + st_w <= mid_x + mid_w {
                    draw_pill(ui, ui.at(ac, ox, st_w, ac.y + 10.0, 18.0), &st_lbl, st_col, st_col.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(st_col.with_alpha(0.30)), 10.0, Font::Medium);
                    ox += st_w + 6.0;
                }
                if let Some(c) = acc.cores {
                    let clbl = format!("{c} {}", acc.core_unit);
                    let cw = ui.text_width(&clbl, 10.0, Font::Bold) + 14.0;
                    if ox + cw <= mid_x + mid_w {
                        draw_pill(ui, ui.at(ac, ox, cw, ac.y + 10.0, 18.0), &clbl, acol, acol.with_alpha(if t.dark { 0.20 } else { 0.11 }), Some(acol.with_alpha(0.32)), 10.0, Font::Bold);
                        ox += cw + 6.0;
                    }
                }
                if let Some(tp) = acc.peak_tops {
                    let tlbl = if tp >= 100.0 || (tp.fract()).abs() < 0.05 {
                        format!("{tp:.0} {}", acc.tops_unit)
                    } else {
                        format!("{tp:.1} {}", acc.tops_unit)
                    };
                    let tw = ui.text_width(&tlbl, 10.0, Font::Bold) + 14.0;
                    if ox + tw <= mid_x + mid_w {
                        draw_pill(ui, ui.at(ac, ox, tw, ac.y + 10.0, 18.0), &tlbl, pal.amber, pal.amber.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(pal.amber.with_alpha(0.32)), 10.0, Font::Bold);
                    }
                }

                // Bottom spec line: Vendor · Arch · Precision · HBM/Bandwidth · Backend.
                let mut parts = vec![acc.vendor.clone()];
                if let Some(arch) = &acc.arch {
                    parts.push(arch.clone());
                }
                if !acc.precision.is_empty() {
                    parts.push(acc.precision.clone());
                }
                if let Some(mem) = acc.memory_bytes {
                    parts.push(format!("{} HBM", util::mem_bytes(mem as f64)));
                }
                if let Some(bw) = acc.bandwidth_gb_s {
                    parts.push(format!("~{bw:.0} GB/s"));
                }
                parts.push(acc.backend.clone());
                let meta = parts.join("  ·  ");
                ui.label(ui.at(ac, mid_x, mid_w, ac.y + 34.0, 17.0), &meta, 11.0, Font::Mono, t.ink2);

                // Right-side visual Neural/TPU core array bar or HBM readout.
                if show_right {
                    let mx = ac.w - right_w - 12.0;
                    let top_l = match acc.kind {
                        sys::AcceleratorKind::Tpu => tr("TPU Matrix Array"),
                        sys::AcceleratorKind::NeuralEngine => tr("Neural Engine Array"),
                        sys::AcceleratorKind::Npu => tr("NPU Compute Array"),
                    };
                    let top_v = acc.peak_tops.map(|tp| format!("{tp:.0} {}", acc.tops_unit)).unwrap_or_else(|| acc.kind.short_badge().into());
                    ui.label(ui.at(ac, mx, right_w * 0.58, ac.y + 8.0, 15.0), &top_l, 10.5, Font::Medium, t.muted);
                    ui.label_right(ui.at(ac, mx + right_w * 0.58, right_w * 0.42, ac.y + 8.0, 15.0), &top_v, 10.5, Font::Mono, acol);
                    let blocks = acc.cores.unwrap_or(8).clamp(1, 24) as usize;
                    let gap = 2.0;
                    let bw = ((right_w - gap * (blocks.saturating_sub(1)) as f32) / blocks as f32).clamp(3.0, 14.0);
                    for bi in 0..blocks {
                        let bx = mx + bi as f32 * (bw + gap);
                        if bx + bw > mx + right_w + 0.5 {
                            break;
                        }
                        let br = ui.at(ac, bx, bw, ac.y + 26.0, 8.0);
                        ui.canvas.fill_round_rect(br, 2.0, acol.with_alpha(if bi % 2 == 0 { 0.88 } else { 0.55 }));
                    }
                    let sub_r = if let Some(mem) = acc.memory_bytes {
                        format!("{} HBM · {}", util::mem_bytes(mem as f64), acc.precision)
                    } else {
                        format!("{} · {}", tr("Shared memory"), acc.precision)
                    };
                    ui.label(ui.at(ac, mx, right_w, ac.y + 38.0, 14.0), &sub_r, 10.0, Font::Mono, t.muted);
                }

                if hov {
                    ui.tooltip(ac, format!("{title_str} · {meta}"));
                }
                ey += accel_card_h + 7.0;
            }

            // Compact TPU Accelerator Slot strip when no physical TPU is currently attached.
            if show_tpu_slot {
                let ts = Rect::new(inner.x, ey, inner.w, tpu_slot_h);
                ui.canvas.fill_round_rect(ts, 8.0, t.chrome.with_alpha(0.70));
                ui.canvas.stroke_round_rect(ts, 8.0, 1.0, t.border.with_alpha(0.65));
                let tic = ui.at(ts, 10.0, 24.0, ts.y + 8.0, 24.0);
                draw_hw_icon_tile(ui.canvas, tic, HwIcon::Tpu, pal.amber, t.dark);
                let mut tx = 42.0;
                let t_name = tr("TPU (Tensor Processing Unit)");
                let tnw = ui.text_width(&t_name, 12.0, Font::Bold) + 6.0;
                ui.label(ui.at(ts, tx, tnw, ts.y + 11.0, 18.0), &t_name, 12.0, Font::Bold, t.ink);
                tx += tnw + 4.0;
                let t_st = if modeldive_engine::gpu::tpu_runtime_available() { tr("Runtime Ready") } else { tr("None attached") };
                let t_sc = if modeldive_engine::gpu::tpu_runtime_available() { pal.emerald } else { pal.slate };
                let tsw = ui.text_width(&t_st, 10.0, Font::Medium) + 14.0;
                if tx + tsw <= ts.w - 12.0 {
                    draw_pill(ui, ui.at(ts, tx, tsw, ts.y + 11.0, 18.0), &t_st, t_sc, t_sc.with_alpha(if t.dark { 0.16 } else { 0.10 }), Some(t_sc.with_alpha(0.28)), 10.0, Font::Medium);
                    tx += tsw + 10.0;
                }
                if ts.w - tx > 120.0 {
                    let t_note = tr("Auto-detects Google Cloud TPU v2–v6e Trillium (PJRT / libtpu) & Coral Edge TPU (PCIe / USB)");
                    ui.label(ui.at(ts, tx, (ts.w - tx - 12.0).max(40.0), ts.y + 12.0, 16.0), &t_note, 11.0, Font::Regular, t.muted);
                }
                ey += tpu_slot_h + 7.0;
            }

            if show_nvidia_tip {
                let tip_r = Rect::new(inner.x, ey + 2.0, inner.w, 46.0);
                ui.canvas.fill_round_rect(tip_r, 8.0, pal.amber.with_alpha(if t.dark { 0.14 } else { 0.09 }));
                ui.canvas.stroke_round_rect(tip_r, 8.0, 1.0, pal.amber.with_alpha(0.35));
                let tip = match self.cuda_driver {
                    Some((maj, min)) => trf("NVIDIA driver detected (CUDA {}), but CUDA cuBLAS libraries were not found. Install the NVIDIA CUDA Toolkit to enable GPU acceleration.", &[&format!("{maj}.{min}")]),
                    None => tr("NVIDIA GPU detected, but the NVIDIA CUDA driver was not found. Install the NVIDIA driver and CUDA Toolkit to enable GPU acceleration."),
                };
                ui.paragraph(ui.at(tip_r, 12.0, (tip_r.w - 24.0).max(60.0), tip_r.y + 8.0, 34.0), &tip, 11.5, Font::Regular, pal.amber);
            }

            y = eng_panel.bottom() + 10.0;

            // =========================================================================
            // 3.5. PER-CORE CPU ARCHITECTURE & LIVE UTILIZATION GRID (ALL OSes & CPUs)
            // =========================================================================
            if !self.machine.core_list.is_empty() {
                let total_cores = self.machine.core_list.len();
                let show_n = total_cores.min(64);
                let cell_min_w = if show_n > 24 { 82.0 } else { 112.0 };
                let core_gap = 7.0;
                let inner_w = (r.w - 28.0).max(160.0);
                let cols = (((inner_w + core_gap) / (cell_min_w + core_gap)).floor() as usize).clamp(2, 12);
                let rows = show_n.div_ceil(cols);
                let cell_h = if show_n > 24 { 46.0 } else { 56.0 };
                let extra_note_h = if total_cores > show_n { 22.0 } else { 0.0 };
                let grid_h = rows as f32 * cell_h + rows.saturating_sub(1) as f32 * core_gap;
                let core_panel_h = 12.0 + 28.0 + 6.0 + 24.0 + 10.0 + grid_h + extra_note_h + 12.0;

                let core_panel = Rect::new(r.x, y, r.w, core_panel_h);
                ui.canvas.fill_round_rect(core_panel, 10.0, t.surface);
                ui.canvas.stroke_round_rect(core_panel, 10.0, 1.0, t.border);

                let cp = core_panel.pad(14.0, 12.0, 14.0, 12.0);
                let mut cy = cp.y;

                // Header row: icon + title + OS/Arch badge on trailing side.
                let c_ic = ui.at(cp, 0.0, 26.0, cy + 1.0, 26.0);
                draw_hw_icon_tile(ui.canvas, c_ic, HwIcon::Cores, pal.cyan, t.dark);
                let os_pill = format!("{} · {}", self.machine.os_name, self.machine.arch);
                let os_pw = ui.text_width(&os_pill, 10.5, Font::Mono) + 16.0;
                draw_pill(
                    ui,
                    ui.at(cp, cp.w - os_pw, os_pw, cy + 4.0, 20.0),
                    &os_pill,
                    t.ink2,
                    t.chrome,
                    Some(t.border),
                    10.5,
                    Font::Mono,
                );
                let c_title = tr("CPU Cores & Topology");
                let c_tw = (ui.text_width(&c_title, 13.5, Font::Bold) + 8.0).min((cp.w - os_pw - 42.0).max(60.0));
                ui.label(ui.at(cp, 34.0, c_tw, cy + 5.0, 18.0), &c_title, 13.5, Font::Bold, t.ink);
                let topo_sub = if self.machine.cores > self.machine.physical_cores {
                    trf("{} physical · {} logical threads", &[&self.machine.physical_cores, &self.machine.cores])
                } else {
                    trf("{} physical cores", &[&self.machine.physical_cores])
                };
                let sub_w = ui.text_width(&topo_sub, 11.0, Font::Regular) + 8.0;
                if 34.0 + c_tw + 8.0 + sub_w <= cp.w - os_pw - 8.0 {
                    ui.label(ui.at(cp, 34.0 + c_tw + 6.0, sub_w, cy + 6.0, 16.0), &topo_sub, 11.0, Font::Regular, t.muted);
                }
                cy += 34.0;

                // Single-line scrollable tier legend strip (`hstrip` — never wraps to 2 lines!).
                let std_cnt = self.machine.core_list.iter().filter(|c| c.kind == sys::CoreKind::Standard).count();
                let clusters: usize = self
                    .machine
                    .core_list
                    .iter()
                    .map(|c| c.cluster)
                    .fold(Vec::new(), |mut acc, cl| {
                        if !acc.contains(&cl) {
                            acc.push(cl);
                        }
                        acc
                    })
                    .len();
                let mut tier_chips: Vec<(String, Color, bool)> = Vec::new();
                if self.machine.performance_cores > 0 && self.machine.core_list.iter().any(|c| c.kind == sys::CoreKind::Performance) {
                    tier_chips.push((trf("{} Performance (P)", &[&self.machine.performance_cores]), pal.blue, true));
                }
                if self.machine.efficiency_cores > 0 {
                    tier_chips.push((trf("{} Efficiency (E)", &[&self.machine.efficiency_cores]), pal.emerald, true));
                }
                if self.machine.low_power_cores > 0 {
                    tier_chips.push((trf("{} Low-Power (LP)", &[&self.machine.low_power_cores]), pal.amber, true));
                }
                if std_cnt > 0 {
                    tier_chips.push((trf("{} Standard (C)", &[&std_cnt]), pal.cyan, true));
                }
                if clusters > 1 {
                    tier_chips.push((trf("{} clusters", &[&clusters]), pal.violet, false));
                }
                if self.machine.cores > self.machine.physical_cores {
                    tier_chips.push((tr("SMT / Hyper-Threading"), pal.slate, false));
                }
                if let Some(l2) = self.machine.core_list.iter().filter_map(|c| c.l2_kb).max() {
                    let l2_s = if l2 >= 1024 { format!("L2 {} MB", l2 / 1024) } else { format!("L2 {l2} KB") };
                    tier_chips.push((l2_s, pal.slate, false));
                }
                let t_widths: Vec<f32> = tier_chips
                    .iter()
                    .map(|(txt, _, dot)| ui.text_width(txt, 11.0, Font::Medium) + if *dot { 24.0 } else { 16.0 })
                    .collect();
                let t_total_w: f32 = t_widths.iter().sum::<f32>() + (t_widths.len().saturating_sub(1)) as f32 * 6.0;
                let t_strip = Rect::new(cp.x, cy, cp.w, 24.0);
                crate::components::hstrip(ui, id("hw-core-tiers"), t_strip, t_total_w, t.surface, |ui, view_r, off| {
                    let mut cx = -off;
                    for ((txt, col, has_dot), cw) in tier_chips.iter().zip(t_widths.iter()) {
                        let cr = ui.at(view_r, cx, *cw, view_r.y + 1.0, 22.0);
                        ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                        ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                        if *has_dot {
                            let dot_r = ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0);
                            ui.canvas.fill_round_rect(dot_r, 3.0, *col);
                            ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                        } else {
                            ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                        }
                        cx += *cw + 6.0;
                    }
                });
                cy += 34.0;

                // Per-core mini cards grid.
                let cell_w = ((cp.w - core_gap * (cols.saturating_sub(1)) as f32) / cols as f32).max(60.0);
                let compact_cell = cell_w < 104.0 || cell_h < 50.0;
                for (idx, core) in self.machine.core_list.iter().take(show_n).enumerate() {
                    let row_i = idx / cols;
                    let col_i = idx % cols;
                    let cell = ui.at(cp, col_i as f32 * (cell_w + core_gap), cell_w, cy + row_i as f32 * (cell_h + core_gap), cell_h);
                    let hov = ui.hover(cell);
                    let col = match core.kind {
                        sys::CoreKind::Performance => pal.blue,
                        sys::CoreKind::Efficiency => pal.emerald,
                        sys::CoreKind::LowPower => pal.amber,
                        sys::CoreKind::Standard => pal.cyan,
                    };
                    let load = self.core_loads.get(idx).copied();
                    let load_frac = load.map(|v| (v / 100.0).clamp(0.0, 1.0)).unwrap_or(0.0);

                    ui.canvas.fill_round_rect(cell, 7.0, if hov { t.wash } else { t.chrome });
                    ui.canvas.stroke_round_rect(cell, 7.0, 1.0, if hov { col.with_alpha(0.75) } else { col.with_alpha(if t.dark { 0.28 } else { 0.24 }) });

                    // Leading accent bar along the left (or right in RTL) edge of the core tile.
                    ui.canvas.fill_round_rect(ui.at(cell, 0.0, 3.0, cell.y + 6.0, cell.h - 12.0), 1.5, col.with_alpha(0.85));

                    let pad_c = cell.pad(8.0, 6.0, 7.0, 6.0);
                    // Top row: Core index + type badge (`P` / `E` / `LP` / `C`).
                    let badge = core.kind.badge();
                    let bw = (ui.text_width(badge, 10.0, Font::Bold) + 10.0).max(20.0);
                    let br = ui.at(pad_c, pad_c.w - bw, bw, pad_c.y, 16.0);
                    draw_pill(ui, br, badge, col, col.with_alpha(if t.dark { 0.20 } else { 0.13 }), Some(col.with_alpha(0.32)), 10.0, Font::Bold);
                    let cname = if compact_cell { format!("C{}", core.id) } else { trf("Core {}", &[&core.id]) };
                    ui.label(ui.at(pad_c, 0.0, (pad_c.w - bw - 4.0).max(24.0), pad_c.y, 16.0), &cname, 11.5, Font::Bold, t.ink);

                    // Middle row: type/clock/threads label + live load %.
                    let spec = if compact_cell {
                        if core.logical_threads > 1 {
                            format!("{}T", core.logical_threads)
                        } else if let Some(mhz) = core.max_mhz {
                            format!("{:.1}G", mhz as f32 / 1000.0)
                        } else {
                            tr(core.kind.label())
                        }
                    } else if let Some(mhz) = core.max_mhz {
                        if core.logical_threads > 1 {
                            format!("{:.1} GHz · {}T", mhz as f32 / 1000.0, core.logical_threads)
                        } else {
                            format!("{:.1} GHz", mhz as f32 / 1000.0)
                        }
                    } else if core.logical_threads > 1 {
                        format!("{} · {}T", tr(core.kind.label()), core.logical_threads)
                    } else {
                        tr(core.kind.label())
                    };
                    let pct_s = load.map(|v| format!("{v:.0}%")).unwrap_or_else(|| "—".into());
                    let pw = ui.text_width(&pct_s, 10.0, Font::Mono) + 4.0;
                    let mid_y = pad_c.y + if compact_cell { 17.0 } else { 19.0 };
                    ui.label(ui.at(pad_c, 0.0, (pad_c.w - pw - 4.0).max(24.0), mid_y, 14.0), &spec, 10.0, Font::Regular, t.muted);
                    ui.label_right(ui.at(pad_c, pad_c.w - pw, pw, mid_y, 14.0), &pct_s, 10.0, Font::Mono, if load.is_some_and(|v| v >= 80.0) { pal.amber } else { t.ink2 });

                    // Bottom row: live load meter bar.
                    let bar = Rect::new(pad_c.x, pad_c.bottom() - 5.0, pad_c.w, 5.0);
                    let bar_col = if load.is_some_and(|v| v >= 85.0) { pal.amber } else { col };
                    draw_meter(ui, bar, load_frac, bar_col, t.track);

                    if hov {
                        let mut parts = vec![
                            trf("Core {} · {} core", &[&core.id, &tr(core.kind.label())]),
                            trf("Cluster {}", &[&core.cluster]),
                            trf("{} thread(s)", &[&core.logical_threads]),
                        ];
                        if let Some(mhz) = core.max_mhz {
                            parts.push(format!("{:.2} GHz max", mhz as f32 / 1000.0));
                        }
                        if let Some(l2) = core.l2_kb {
                            parts.push(if l2 >= 1024 { format!("L2 {} MB", l2 / 1024) } else { format!("L2 {l2} KB") });
                        }
                        if let Some(v) = load {
                            parts.push(format!("{v:.1}% active"));
                        }
                        ui.tooltip(cell, parts.join(" · "));
                    }
                }

                if total_cores > show_n {
                    ui.label(
                        Rect::new(cp.x, cy + grid_h + 6.0, cp.w, 16.0),
                        &trf("Showing first {} of {} physical cores.", &[&show_n, &total_cores]),
                        11.0,
                        Font::Regular,
                        t.muted,
                    );
                }

                y = core_panel.bottom() + 10.0;
            }

            // =========================================================================
            // 3.6. GPU CORES & NEURAL / NPU / TPU CORE TOPOLOGY GRIDS
            // =========================================================================
            let gpu_grid_info = self.gpu.as_ref().and_then(|g| {
                // Visual tile count: show exact GPU cores / CUs / Xe-cores (or SMs on high-CUDA cards), capped at 32 tiles.
                let (total_units, tile_prefix, unit_label) = if g.is_nvidia() {
                    if let Some(sm) = g.clusters {
                        (sm, "SM", "SMs")
                    } else {
                        let c = g.cores?;
                        (c.min(32), "GPU", g.core_unit)
                    }
                } else {
                    let c = g.cores?;
                    (c, if g.core_unit.contains("CU") { "CU" } else if g.core_unit.contains("Xe") { "Xe" } else { "GPU" }, g.core_unit)
                };
                Some((g, total_units, tile_prefix, unit_label))
            });
            let primary_accel = self.accelerators.first();
            if gpu_grid_info.is_some() || primary_accel.is_some() {
                let inner_w = (r.w - 28.0).max(160.0);
                let g_gap = 6.0;
                let g_cell_h = 44.0;

                // Pre-calculate heights for GPU core grid + Neural/NPU/TPU core array grid.
                let (gpu_rows, gpu_cols, gpu_tiles, gpu_group_sz) = if let Some((_, total_u, _, _)) = gpu_grid_info {
                    let tiles = (total_u as usize).clamp(1, 32);
                    let group_sz = (total_u as usize).div_ceil(tiles).max(1);
                    let cols = (((inner_w + g_gap) / (86.0 + g_gap)).floor() as usize).clamp(2, 10).min(tiles.max(2));
                    let rows = tiles.div_ceil(cols);
                    (rows, cols, tiles, group_sz)
                } else {
                    (0, 1, 0, 1)
                };
                let (acc_rows, acc_cols, acc_tiles) = if let Some(acc) = primary_accel {
                    let tiles = acc.cores.unwrap_or(8).clamp(1, 32) as usize;
                    let cols = (((inner_w + g_gap) / (86.0 + g_gap)).floor() as usize).clamp(2, 10).min(tiles.max(2));
                    let rows = tiles.div_ceil(cols);
                    (rows, cols, tiles)
                } else {
                    (0, 1, 0)
                };

                let mut acc_panel_h = 12.0 + 12.0;
                if gpu_rows > 0 {
                    acc_panel_h += 28.0 + 6.0 + 24.0 + 8.0 + gpu_rows as f32 * g_cell_h + gpu_rows.saturating_sub(1) as f32 * g_gap;
                }
                if gpu_rows > 0 && acc_rows > 0 {
                    acc_panel_h += 18.0; // divider + breathing room
                }
                if acc_rows > 0 {
                    acc_panel_h += 28.0 + 6.0 + 24.0 + 8.0 + acc_rows as f32 * g_cell_h + acc_rows.saturating_sub(1) as f32 * g_gap;
                }

                let acc_panel = Rect::new(r.x, y, r.w, acc_panel_h);
                ui.canvas.fill_round_rect(acc_panel, 10.0, t.surface);
                ui.canvas.stroke_round_rect(acc_panel, 10.0, 1.0, t.border);
                let ap = acc_panel.pad(14.0, 12.0, 14.0, 12.0);
                let mut ay = ap.y;

                // --- Sub-block A: GPU Compute Cores Grid ---
                if let Some((g, total_u, tile_prefix, unit_label)) = gpu_grid_info {
                    let vcol = gpu_vendor_color(g, pal);
                    let g_ic = ui.at(ap, 0.0, 26.0, ay + 1.0, 26.0);
                    draw_hw_icon_tile(ui.canvas, g_ic, HwIcon::Gpu, vcol, t.dark);
                    let arch_pill = g.arch.clone().unwrap_or_else(|| g.vendor.clone());
                    let apw = ui.text_width(&arch_pill, 10.5, Font::Mono) + 16.0;
                    draw_pill(ui, ui.at(ap, ap.w - apw, apw, ay + 4.0, 20.0), &arch_pill, vcol, vcol.with_alpha(if t.dark { 0.16 } else { 0.09 }), Some(vcol.with_alpha(0.30)), 10.5, Font::Mono);
                    let g_title = tr("GPU Compute Cores");
                    let g_tw = (ui.text_width(&g_title, 13.5, Font::Bold) + 8.0).min((ap.w - apw - 42.0).max(60.0));
                    ui.label(ui.at(ap, 34.0, g_tw, ay + 5.0, 18.0), &g_title, 13.5, Font::Bold, t.ink);
                    if let Some(cs) = g.core_summary() {
                        let sub = if let Some(u) = g.utilization_pct { format!("{cs} · {u:.0}% active") } else { cs };
                        let sw = ui.text_width(&sub, 11.0, Font::Regular) + 8.0;
                        if 34.0 + g_tw + 8.0 + sw <= ap.w - apw - 8.0 {
                            ui.label(ui.at(ap, 34.0 + g_tw + 6.0, sw, ay + 6.0, 16.0), &sub, 11.0, Font::Regular, t.muted);
                        }
                    }
                    ay += 34.0;

                    // Single-line GPU topology chips (`hstrip`).
                    let mut g_chips: Vec<(String, Color, bool)> = Vec::new();
                    if let Some(cs) = g.core_summary() {
                        g_chips.push((cs, vcol, true));
                    }
                    if let Some(cl) = g.clusters {
                        let cl_s = if g.is_nvidia() { format!("{cl} SMs") } else { trf("{} shader clusters", &[&cl]) };
                        g_chips.push((cl_s, pal.blue, false));
                    }
                    if let Some(tc) = g.tensor_cores {
                        g_chips.push((format!("{tc} Tensor cores"), pal.amber, true));
                    }
                    if let Some(u) = g.utilization_pct {
                        g_chips.push((format!("Live load {u:.0}%"), if u >= 80.0 { pal.amber } else { pal.emerald }, true));
                    }
                    if let Some(bw) = g.bandwidth_gb_s {
                        g_chips.push((format!("~{bw:.0} GB/s"), pal.slate, false));
                    }
                    let g_ws: Vec<f32> = g_chips.iter().map(|(s, _, d)| ui.text_width(s, 11.0, Font::Medium) + if *d { 24.0 } else { 16.0 }).collect();
                    let g_tot: f32 = g_ws.iter().sum::<f32>() + (g_ws.len().saturating_sub(1)) as f32 * 6.0;
                    crate::components::hstrip(ui, id("hw-gpu-core-chips"), Rect::new(ap.x, ay, ap.w, 24.0), g_tot, t.surface, |ui, vr, off| {
                        let mut cx = -off;
                        for ((txt, col, dot), cw) in g_chips.iter().zip(g_ws.iter()) {
                            let cr = ui.at(vr, cx, *cw, vr.y + 1.0, 22.0);
                            ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                            ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                            if *dot {
                                ui.canvas.fill_round_rect(ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0), 3.0, *col);
                                ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                            } else {
                                ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                            }
                            cx += *cw + 6.0;
                        }
                    });
                    ay += 32.0;

                    let cw = ((ap.w - g_gap * (gpu_cols.saturating_sub(1)) as f32) / gpu_cols as f32).max(64.0);
                    let n_clusters = g.clusters.unwrap_or(1).max(1) as usize;
                    let per_cluster = gpu_tiles.div_ceil(n_clusters).max(1);
                    let util_f = g.utilization_pct.map(|u| (u / 100.0).clamp(0.0, 1.0));
                    for ti in 0..gpu_tiles {
                        let ri = ti / gpu_cols;
                        let ci = ti % gpu_cols;
                        let cell = ui.at(ap, ci as f32 * (cw + g_gap), cw, ay + ri as f32 * (g_cell_h + g_gap), g_cell_h);
                        let hov = ui.hover(cell);
                        let cl_idx = ti / per_cluster;
                        let ccol = if cl_idx % 2 == 0 { vcol } else { vcol.mix(pal.blue, 0.42) };
                        ui.canvas.fill_round_rect(cell, 7.0, if hov { t.wash } else { t.chrome });
                        ui.canvas.stroke_round_rect(cell, 7.0, 1.0, if hov { ccol.with_alpha(0.80) } else { ccol.with_alpha(if t.dark { 0.28 } else { 0.22 }) });
                        ui.canvas.fill_round_rect(ui.at(cell, 0.0, 3.0, cell.y + 5.0, cell.h - 10.0), 1.5, ccol.with_alpha(0.85));

                        let pc = cell.pad(8.0, 5.0, 7.0, 5.0);
                        let lbl = if gpu_group_sz > 1 {
                            let a = ti * gpu_group_sz;
                            let b = ((ti + 1) * gpu_group_sz - 1).min(total_u.saturating_sub(1) as usize);
                            format!("{tile_prefix} {a}-{b}")
                        } else {
                            format!("{tile_prefix} {ti}")
                        };
                        let badge = if n_clusters > 1 { format!("G{cl_idx}") } else { "G".into() };
                        let bw = (ui.text_width(&badge, 9.5, Font::Bold) + 8.0).max(18.0);
                        draw_pill(ui, ui.at(pc, pc.w - bw, bw, pc.y, 15.0), &badge, ccol, ccol.with_alpha(if t.dark { 0.20 } else { 0.12 }), None, 9.5, Font::Bold);
                        ui.label(ui.at(pc, 0.0, (pc.w - bw - 3.0).max(24.0), pc.y, 15.0), &lbl, 11.0, Font::Bold, t.ink);

                        let bar = Rect::new(pc.x, pc.bottom() - 5.0, pc.w, 5.0);
                        draw_meter(ui, bar, util_f.unwrap_or(if gpu_accel_active { 0.16 } else { 0.0 }), ccol, t.track);
                        let sub_l = if let Some(u) = g.utilization_pct {
                            format!("{u:.0}%")
                        } else if n_clusters > 1 {
                            format!("Cluster {cl_idx}")
                        } else {
                            unit_label.to_string()
                        };
                        ui.label(ui.at(pc, 0.0, pc.w, pc.y + 16.0, 13.0), &sub_l, 9.5, Font::Mono, t.muted);

                        if hov {
                            ui.tooltip(cell, format!("{} · {} · {} ({})", g.name, lbl, if n_clusters > 1 { format!("Cluster {cl_idx}") } else { unit_label.into() }, g.arch.as_deref().unwrap_or(&g.vendor)));
                        }
                    }
                    ay += gpu_rows as f32 * g_cell_h + gpu_rows.saturating_sub(1) as f32 * g_gap;
                }

                if gpu_rows > 0 && acc_rows > 0 {
                    ay += 9.0;
                    ui.canvas.fill_rect(Rect::new(ap.x, ay, ap.w, 1.0), t.border.with_alpha(0.65));
                    ay += 9.0;
                }

                // --- Sub-block B: Neural Engine / NPU / TPU Core Array Grid ---
                if let Some(acc) = primary_accel {
                    let (acol, aicon, prefix, badge_txt) = match acc.kind {
                        sys::AcceleratorKind::Tpu => (pal.amber, HwIcon::Tpu, "TPU", "MXU"),
                        sys::AcceleratorKind::NeuralEngine => (pal.violet, HwIcon::Neural, "ANE", "NE"),
                        sys::AcceleratorKind::Npu => (pal.cyan, HwIcon::Neural, "NPU", "AI"),
                    };
                    let a_ic = ui.at(ap, 0.0, 26.0, ay + 1.0, 26.0);
                    draw_hw_icon_tile(ui.canvas, a_ic, aicon, acol, t.dark);
                    let a_pill = acc.arch.clone().unwrap_or_else(|| acc.backend.clone());
                    let apw = ui.text_width(&a_pill, 10.5, Font::Mono) + 16.0;
                    draw_pill(ui, ui.at(ap, ap.w - apw, apw, ay + 4.0, 20.0), &a_pill, acol, acol.with_alpha(if t.dark { 0.16 } else { 0.09 }), Some(acol.with_alpha(0.30)), 10.5, Font::Mono);
                    let a_title = format!("{} Cores", acc.name);
                    let a_tw = (ui.text_width(&a_title, 13.5, Font::Bold) + 8.0).min((ap.w - apw - 42.0).max(60.0));
                    ui.label(ui.at(ap, 34.0, a_tw, ay + 5.0, 18.0), &a_title, 13.5, Font::Bold, t.ink);
                    let a_sub = match (acc.cores, acc.peak_tops) {
                        (Some(c), Some(tp)) => format!("{c} {} · {tp:.0} {}", acc.core_unit, acc.tops_unit),
                        (Some(c), None) => format!("{c} {}", acc.core_unit),
                        _ => acc.precision.clone(),
                    };
                    let sw = ui.text_width(&a_sub, 11.0, Font::Regular) + 8.0;
                    if 34.0 + a_tw + 8.0 + sw <= ap.w - apw - 8.0 {
                        ui.label(ui.at(ap, 34.0 + a_tw + 6.0, sw, ay + 6.0, 16.0), &a_sub, 11.0, Font::Regular, t.muted);
                    }
                    ay += 34.0;

                    // Single-line accelerator legend chips (`hstrip`).
                    let mut a_chips: Vec<(String, Color, bool)> = Vec::new();
                    if let Some(c) = acc.cores {
                        a_chips.push((format!("{c} {}", acc.core_unit), acol, true));
                    }
                    if let Some(tp) = acc.peak_tops {
                        a_chips.push((format!("{tp:.0} {}", acc.tops_unit), pal.amber, true));
                    }
                    if !acc.precision.is_empty() {
                        a_chips.push((acc.precision.clone(), pal.emerald, false));
                    }
                    if let Some(mem) = acc.memory_bytes {
                        a_chips.push((format!("{} HBM", util::mem_bytes(mem as f64)), pal.blue, false));
                    }
                    a_chips.push((acc.backend.clone(), pal.slate, false));
                    let a_ws: Vec<f32> = a_chips.iter().map(|(s, _, d)| ui.text_width(s, 11.0, Font::Medium) + if *d { 24.0 } else { 16.0 }).collect();
                    let a_tot: f32 = a_ws.iter().sum::<f32>() + (a_ws.len().saturating_sub(1)) as f32 * 6.0;
                    crate::components::hstrip(ui, id("hw-accel-core-chips"), Rect::new(ap.x, ay, ap.w, 24.0), a_tot, t.surface, |ui, vr, off| {
                        let mut cx = -off;
                        for ((txt, col, dot), cw) in a_chips.iter().zip(a_ws.iter()) {
                            let cr = ui.at(vr, cx, *cw, vr.y + 1.0, 22.0);
                            ui.canvas.fill_round_rect(cr, 11.0, col.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                            ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                            if *dot {
                                ui.canvas.fill_round_rect(ui.at(cr, 8.0, 6.0, cr.y + 8.0, 6.0), 3.0, *col);
                                ui.label(ui.at(cr, 18.0, (*cw - 22.0).max(16.0), cr.y + 3.0, 16.0), txt, 11.0, Font::Medium, if t.dark { *col } else { t.ink });
                            } else {
                                ui.label_center(cr, txt, 11.0, Font::Medium, if t.dark { col.mix(t.ink, 0.35) } else { t.ink2 });
                            }
                            cx += *cw + 6.0;
                        }
                    });
                    ay += 32.0;

                    let cw = ((ap.w - g_gap * (acc_cols.saturating_sub(1)) as f32) / acc_cols as f32).max(64.0);
                    for ti in 0..acc_tiles {
                        let ri = ti / acc_cols;
                        let ci = ti % acc_cols;
                        let cell = ui.at(ap, ci as f32 * (cw + g_gap), cw, ay + ri as f32 * (g_cell_h + g_gap), g_cell_h);
                        let hov = ui.hover(cell);
                        ui.canvas.fill_round_rect(cell, 7.0, if hov { t.wash } else { t.chrome });
                        ui.canvas.stroke_round_rect(cell, 7.0, 1.0, if hov { acol.with_alpha(0.80) } else { acol.with_alpha(if t.dark { 0.28 } else { 0.22 }) });
                        ui.canvas.fill_round_rect(ui.at(cell, 0.0, 3.0, cell.y + 5.0, cell.h - 10.0), 1.5, acol.with_alpha(0.85));

                        let pc = cell.pad(8.0, 5.0, 7.0, 5.0);
                        let lbl = format!("{prefix} {ti}");
                        let bw = (ui.text_width(badge_txt, 9.5, Font::Bold) + 8.0).max(22.0);
                        draw_pill(ui, ui.at(pc, pc.w - bw, bw, pc.y, 15.0), badge_txt, acol, acol.with_alpha(if t.dark { 0.20 } else { 0.12 }), None, 9.5, Font::Bold);
                        ui.label(ui.at(pc, 0.0, (pc.w - bw - 3.0).max(24.0), pc.y, 15.0), &lbl, 11.0, Font::Bold, t.ink);
                        let per_tops = acc.peak_tops.map(|tp| format!("{:.1} {}", tp / acc_tiles.max(1) as f32, if acc.tops_unit.contains("TFLOPS") { "TF" } else { "T" })).unwrap_or_else(|| tr("Ready"));
                        ui.label(ui.at(pc, 0.0, pc.w, pc.y + 16.0, 13.0), &per_tops, 9.5, Font::Mono, t.muted);
                        let bar = Rect::new(pc.x, pc.bottom() - 5.0, pc.w, 5.0);
                        draw_meter(ui, bar, if acc.ready { 0.22 } else { 0.0 }, acol, t.track);

                        if hov {
                            ui.tooltip(cell, format!("{} · {lbl} · {} · {}", acc.name, acc.precision, acc.backend));
                        }
                    }
                }

                y = acc_panel.bottom() + 10.0;
            }

            // =========================================================================
            // 4A. NO MODEL OPEN → LOCAL AI MODEL CAPACITY & SYSTEM READINESS DASHBOARD
            // =========================================================================
            let Some(m) = ctx.model.as_mut() else {
                const GIB: f64 = (1u64 << 30) as f64;
                let total_ram_gb = (self.machine.memory as f64 / GIB).max(1.0);
                let usable_gb = effective_usable_gb(&self.machine, self.gpu.as_ref(), &self.accelerators, cuda_active);
                let stacked = r.w < 780.0;
                let cap_h = 340.0;
                let ready_h = 340.0;
                let (left_r, right_r) = if stacked {
                    (Rect::new(r.x, y, r.w, cap_h), Rect::new(r.x, y + cap_h + 10.0, r.w, ready_h))
                } else {
                    let lw = (r.w * 0.58 - 5.0).max(340.0);
                    let rw = (r.w - lw - 10.0).max(260.0);
                    (ui.at(r, 0.0, lw, y, cap_h), ui.at(r, lw + 10.0, rw, y, ready_h))
                };

                // --- Left Card: Local AI Model Capacity Matrix ---
                ui.canvas.fill_round_rect(left_r, 10.0, t.surface);
                ui.canvas.stroke_round_rect(left_r, 10.0, 1.0, t.border);
                let lp = left_r.pad(14.0, 14.0, 14.0, 14.0);
                let l_ic = ui.at(lp, 0.0, 26.0, lp.y, 26.0);
                draw_hw_icon_tile(ui.canvas, l_ic, HwIcon::Layers, pal.violet, t.dark);
                let budget_pill = trf("{} GB usable", &[&format!("{usable_gb:.1}")]);
                let bpw = ui.text_width(&budget_pill, 10.5, Font::Mono) + 14.0;
                let bpr = ui.at(lp, lp.w - bpw, bpw, lp.y + 3.0, 20.0);
                draw_pill(ui, bpr, &budget_pill, pal.violet, pal.violet.with_alpha(if t.dark { 0.17 } else { 0.10 }), Some(pal.violet.with_alpha(0.28)), 10.5, Font::Mono);
                ui.label(ui.at(lp, 34.0, (lp.w - 38.0 - bpw).max(60.0), lp.y + 4.0, 18.0), &tr("Local AI Model Capacity"), 13.5, Font::Bold, t.ink);
                ui.label(ui.at(lp, 0.0, lp.w, lp.y + 31.0, 16.0), &tr("Estimated 4-bit (Q4_K_M) fit & generation speed at 4K context on this machine."), 11.5, Font::Regular, t.muted);

                let mut ty = lp.y + 54.0;
                let row_h = 44.0;
                for (i, tier) in MODEL_TIERS.iter().enumerate() {
                    let row = Rect::new(lp.x, ty, lp.w, row_h);
                    let hov = ui.hover(row);
                    if hov {
                        ui.canvas.fill_round_rect(row, 7.0, t.wash.with_alpha(0.65));
                    }
                    let (fit, tok_s) = evaluate_tier(tier, usable_gb, total_ram_gb, bw_display);
                    let (fit_lbl, fit_col) = match fit {
                        TierFit::Instant => (tr("Fast"), pal.emerald),
                        TierFit::Smooth => (tr("Smooth"), pal.emerald),
                        TierFit::Tight => (tr("Tight"), pal.amber),
                        TierFit::Exceeds => (tr("Exceeds"), pal.rose),
                    };

                    // Tier badge on leading edge.
                    let tb = ui.at(row, 4.0, 68.0, row.y + 6.0, 20.0);
                    draw_pill(ui, tb, tier.label, t.ink, t.chrome, Some(t.border), 11.0, Font::Bold);

                    // Verdict pill on trailing edge.
                    let vw = 68.0;
                    let vr = ui.at(row, row.w - vw - 4.0, vw, row.y + 6.0, 20.0);
                    draw_pill(
                        ui,
                        vr,
                        &fit_lbl,
                        fit_col,
                        fit_col.with_alpha(if t.dark { 0.18 } else { 0.11 }),
                        Some(fit_col.with_alpha(0.30)),
                        10.5,
                        Font::Medium,
                    );

                    // Speed readout next to verdict pill.
                    let spd_s = tok_s.map(|v| format!("~{v:.0} tok/s")).unwrap_or_else(|| "—".into());
                    let sw = 76.0;
                    ui.label_right(ui.at(row, row.w - vw - sw - 10.0, sw, row.y + 7.0, 18.0), &spd_s, 11.5, Font::Mono, if fit == TierFit::Exceeds { t.muted } else { t.ink });

                    // Center: model size + examples + proportional footprint bar.
                    let mid_x = 80.0;
                    let mid_w = (row.w - mid_x - vw - sw - 18.0).max(60.0);
                    let info = format!("~{:.1} GB · {}", tier.total_gb, tier.examples);
                    ui.label(ui.at(row, mid_x, mid_w, row.y + 5.0, 16.0), &info, 11.5, Font::Regular, t.ink2);
                    let bar_frac = (tier.total_gb / usable_gb.max(1.0)).clamp(0.03, 1.0) as f32;
                    let bar = ui.at(row, mid_x, mid_w, row.y + 26.0, 6.0);
                    draw_meter(ui, bar, bar_frac, fit_col, t.track);

                    if hov {
                        let tip = match tok_s {
                            Some(v) => format!("{} ({}) · ~{:.1} GB total · ~{:.0} tok/s ({})", tier.label, tier.examples, tier.total_gb, v, fit_lbl),
                            None => format!("{} ({}) · ~{:.1} GB total ({})", tier.label, tier.examples, tier.total_gb, fit_lbl),
                        };
                        ui.tooltip(row, tip);
                    }
                    if i + 1 < MODEL_TIERS.len() {
                        ui.canvas.line(lp.x + 4.0, row.bottom() + 1.0, lp.right() - 4.0, row.bottom() + 1.0, 1.0, t.grid.with_alpha(0.7));
                    }
                    ty += row_h + 2.0;
                }

                ui.label(
                    ui.at(lp, 0.0, lp.w, left_r.bottom() - 26.0, 15.0),
                    &tr("Weights stream from disk via mmap, so even oversized models can open slowly."),
                    10.5,
                    Font::Regular,
                    t.muted,
                );

                // --- Right Card: System Readiness & Quick Start ---
                ui.canvas.fill_round_rect(right_r, 10.0, t.surface);
                ui.canvas.stroke_round_rect(right_r, 10.0, 1.0, t.border);
                let rp = right_r.pad(14.0, 14.0, 14.0, 14.0);
                let r_ic = ui.at(rp, 0.0, 26.0, rp.y, 26.0);
                draw_hw_icon_tile(ui.canvas, r_ic, HwIcon::Rocket, pal.emerald, t.dark);
                ui.label(ui.at(rp, 34.0, (rp.w - 36.0).max(60.0), rp.y + 4.0, 18.0), &tr("System Readiness"), 13.5, Font::Bold, t.ink);

                // Live System RAM Allocation Bar.
                let mut ry = rp.y + 36.0;
                ui.label(ui.at(rp, 0.0, rp.w * 0.65, ry, 16.0), &tr("Live RAM breakdown"), 11.5, Font::Medium, t.ink2);
                ui.label_right(ui.at(rp, rp.w * 0.65, rp.w * 0.35, ry, 16.0), &util::mem_bytes(self.machine.memory as f64), 11.0, Font::Mono, t.muted);
                ry += 20.0;

                let rbar = Rect::new(rp.x, ry, rp.w, 12.0);
                ui.canvas.fill_round_rect(rbar, 6.0, t.track);
                let mem_f = self.machine.memory.max(1) as f32;
                let others_b = self.machine.memory.saturating_sub(avail).saturating_sub(used);
                let seg_other_w = (others_b as f32 / mem_f * rbar.w).clamp(0.0, rbar.w);
                let seg_app_w = (used as f32 / mem_f * rbar.w).clamp(0.0, rbar.w - seg_other_w);
                let seg_free_w = (rbar.w - seg_other_w - seg_app_w).max(0.0);
                if seg_other_w >= 1.5 {
                    let s = ui.at(rbar, 0.0, seg_other_w, rbar.y, rbar.h);
                    ui.canvas.fill_round_rect(s, 6.0f32.min(s.w * 0.5), pal.slate.with_alpha(0.55));
                    ui.tooltip(s, format!("{}: {}", tr("Other apps & OS"), util::mem_bytes(others_b as f64)));
                }
                if seg_app_w >= 1.5 {
                    let s = ui.at(rbar, seg_other_w, seg_app_w, rbar.y, rbar.h);
                    ui.canvas.fill_rect(s, pal.blue);
                    ui.tooltip(s, format!("{}: {}", tr("ModelDive"), util::mem_bytes(used as f64)));
                }
                if seg_free_w >= 1.5 {
                    let s = ui.at(rbar, seg_other_w + seg_app_w, seg_free_w, rbar.y, rbar.h);
                    ui.canvas.fill_round_rect(s, 6.0f32.min(s.w * 0.5), pal.emerald.with_alpha(0.35));
                    ui.tooltip(s, format!("{}: {}", tr("Free now"), util::mem_bytes(avail as f64)));
                }
                ry += 18.0;

                // Compact 3-item RAM legend.
                for (col, lbl, bytes_v) in [
                    (pal.slate.with_alpha(0.75), tr("Other apps & OS"), others_b),
                    (pal.blue, tr("ModelDive now"), used),
                    (pal.emerald, tr("Available now"), avail),
                ] {
                    ui.canvas.fill_round_rect(ui.at(rp, 0.0, 8.0, ry + 4.0, 8.0), 2.5, col);
                    ui.label(ui.at(rp, 14.0, rp.w * 0.58, ry, 16.0), &lbl, 11.5, Font::Regular, t.ink2);
                    ui.label_right(ui.at(rp, rp.w * 0.58 + 14.0, (rp.w * 0.42 - 14.0).max(40.0), ry, 16.0), &util::mem_bytes(bytes_v as f64), 11.5, Font::Mono, t.ink);
                    ry += 18.0;
                }
                ry += 6.0;

                // Hardware Sweet-Spot Callouts.
                let (rec_llm, rec_lora) = recommended_local_tiers(usable_gb);
                for (lbl, val, col) in [(tr("Sweet-spot LLM"), tr(rec_llm), pal.blue), (tr("Local fine-tuning"), tr(rec_lora), pal.violet)] {
                    let row = Rect::new(rp.x, ry, rp.w, 26.0);
                    ui.canvas.fill_round_rect(row, 6.0, t.chrome);
                    let lw = (rp.w * 0.42).min(130.0);
                    ui.label(ui.at(row, 10.0, lw, row.y + 5.0, 16.0), &lbl, 11.0, Font::Medium, t.muted);
                    ui.label_right(ui.at(row, lw + 12.0, (row.w - lw - 22.0).max(50.0), row.y + 5.0, 16.0), &val, 11.0, Font::Bold, col);
                    ry += 30.0;
                }
                ry += 6.0;

                // Live Model Profiler CTA Well.
                let cta_h = (rp.bottom() - ry).max(106.0);
                let cta = Rect::new(rp.x, ry, rp.w, cta_h);
                ui.canvas.fill_round_rect(cta, 8.0, pal.blue.with_alpha(if t.dark { 0.12 } else { 0.06 }));
                ui.canvas.stroke_round_rect(cta, 8.0, 1.0, pal.blue.with_alpha(if t.dark { 0.30 } else { 0.22 }));
                let cp = cta.pad(11.0, 9.0, 11.0, 9.0);
                ui.label(ui.at(cp, 0.0, cp.w, cp.y, 18.0), &tr("Profile a real model on this hardware"), 12.5, Font::Bold, t.ink);
                let msg_h = ui.paragraph(
                    ui.at(cp, 0.0, cp.w, cp.y + 20.0, 34.0),
                    &tr("See exact KV cache, disk-mapped weights, and live context scaling."),
                    11.0,
                    Font::Regular,
                    t.ink2,
                );
                let by = (cp.y + 24.0 + msg_h).min(cp.bottom() - 30.0);
                let demo_l = crate::lang::tr_s("Try Demo Model (Instant)");
                let open_l = tr("Open…");
                let zoo_l = tr("Model Zoo");
                let dw = (ui.button_width(demo_l) + 4.0).min(cp.w);
                let ow = ui.button_width(&open_l);
                let zw = ui.button_width(&zoo_l);
                if dw + ow + zw + 12.0 <= cp.w {
                    if ui.button(ui.at(cp, 0.0, dw, by, 28.0), demo_l, ButtonKind::Primary) {
                        do_demo = true;
                    }
                    if ui.button(ui.at(cp, dw + 6.0, ow, by, 28.0), &open_l, ButtonKind::Normal) {
                        do_open = true;
                    }
                    if ui.button(ui.at(cp, dw + ow + 12.0, zw, by, 28.0), &zoo_l, ButtonKind::Normal) {
                        do_zoo = true;
                    }
                } else if dw + ow + 6.0 <= cp.w {
                    if ui.button(ui.at(cp, 0.0, dw, by, 28.0), demo_l, ButtonKind::Primary) {
                        do_demo = true;
                    }
                    if ui.button(ui.at(cp, dw + 6.0, ow, by, 28.0), &open_l, ButtonKind::Normal) {
                        do_open = true;
                    }
                } else if ui.button(ui.at(cp, 0.0, dw, by, 28.0), demo_l, ButtonKind::Primary) {
                    do_demo = true;
                }

                return left_r.bottom().max(right_r.bottom()) - r.y + 18.0;
            };

            // =========================================================================
            // 4B. MODEL OPEN → FRAMED PRO MODEL FOOTPRINT & ALLOCATION STUDIO
            // =========================================================================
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
                let fh = flow_fit(ui, Rect::new(r.x, y, r.w, 540.0), &name, &parts, self.machine.memory, avail);
                return (y + fh) - r.y + 16.0;
            }

            let ctx_len = self.context as u64;
            let kv = n.kv_per_token * ctx_len;
            let image_kv = image.map_or(0, |(k, _)| k as u64 * n.kv_per_token);
            let model_need = n.resident + kv + image_kv + n.step + n.state;
            let total = model_need + used;
            let (fit_msg, fit_short, fit_col) = if n.weights_disk as f64 > self.machine.memory as f64 * 0.95 {
                (
                    mark("Larger than this computer's memory: it will run from disk, slowly, and may stall the system."),
                    mark("Exceeds RAM"),
                    pal.rose,
                )
            } else if n.weights_disk + kv + image_kv > avail {
                (
                    mark("Does not fit in the memory free right now: parts will be read from disk as they are needed, so expect it to be slower."),
                    mark("Disk-assisted"),
                    pal.amber,
                )
            } else {
                (mark("Fits in memory with room to spare."), mark("Fits comfortably"), pal.emerald)
            };

            // Framed Model Verdict Banner.
            let banner = Rect::new(r.x, y, r.w, 62.0);
            ui.canvas.fill_round_rect(banner, 10.0, t.surface);
            ui.canvas.stroke_round_rect(banner, 10.0, 1.0, fit_col.with_alpha(if t.dark { 0.45 } else { 0.35 }));
            let b_ic = ui.at(banner, 14.0, 34.0, banner.y + 14.0, 34.0);
            draw_hw_icon_tile(ui.canvas, b_ic, HwIcon::Layers, fit_col, t.dark);
            let badge_s = tr(fit_short);
            let bw_p = ui.text_width(&badge_s, 11.0, Font::Bold) + 18.0;
            let bp_r = ui.at(banner, banner.w - bw_p - 14.0, bw_p, banner.y + 18.0, 24.0);
            draw_pill(ui, bp_r, &badge_s, fit_col, fit_col.with_alpha(if t.dark { 0.18 } else { 0.11 }), Some(fit_col.with_alpha(0.32)), 11.0, Font::Bold);
            let b_txt_w = (banner.w - 58.0 - bw_p - 24.0).max(80.0);
            ui.label(ui.at(banner, 58.0, b_txt_w, banner.y + 11.0, 20.0), &format!("{} · {}", m.name(), crate::lang::tr_dyn(kind.title())), 14.5, Font::Bold, t.ink);
            ui.label(ui.at(banner, 58.0, b_txt_w, banner.y + 34.0, 18.0), &n.note, 11.5, Font::Regular, t.ink2);
            y += 74.0;

            let memory_row = if n.state > 0 && n.kv_per_token == 0 {
                (trf("Recurrent state at {} tokens of context", &[&ctx_len]), trf("{} (the same at any length)", &[&util::bytes(n.state as f64)]))
            } else {
                (
                    trf("KV cache at {} tokens of context", &[&ctx_len]),
                    if n.kv_per_token > 0 {
                        trf("{} ({} per token)", &[&util::bytes(kv as f64), &util::bytes(n.kv_per_token as f64)])
                    } else {
                        "—".into()
                    },
                )
            };
            let mut rows: Vec<(String, String)> = vec![
                (tr("Weights on disk"), util::bytes(n.weights_disk as f64)),
                (tr("Held in memory when loaded"), util::bytes(n.resident as f64)),
                memory_row,
                (tr("Working memory per step"), if n.step > 0 { util::bytes(n.step as f64) } else { "—".into() }),
                (tr("Peak while running (estimate)"), util::bytes(total as f64)),
                (tr("Bytes read per generated token"), util::bytes(n.bytes_per_token as f64)),
                (
                    tr("Generation speed limit from bandwidth"),
                    self.effective_bandwidth().map(|b| format!("~{:.0} tok/s", b * 1e9 / n.bytes_per_token.max(1) as f64)).unwrap_or("—".into()),
                ),
            ];
            if let Some((k, exact)) = image {
                let label = if exact { tr("Image tokens for a 1024 × 768 picture") } else { tr("Image tokens per picture (from the config, at least)") };
                rows.insert(3, (label, trf("{} tokens · {} of KV cache, on top of the context", &[&util::count(k as f64), &util::bytes(image_kv as f64)])));
            }
            let model_name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            let stacked = r.w < 720.0;
            let left_h = rows.len() as f32 * 28.0 + 160.0;
            let right_h = left_h.max(250.0);
            let (table_card, side_card) = if stacked {
                (Rect::new(r.x, y, r.w, left_h), Rect::new(r.x, y + left_h + 12.0, r.w, 240.0))
            } else {
                let lw = (r.w * 0.58 - 6.0).clamp(340.0, r.w - 250.0);
                let rw = (r.w - lw - 12.0).max(240.0);
                (ui.at(r, 0.0, lw, y, left_h), ui.at(r, lw + 12.0, rw, y, right_h))
            };

            // Left Card: Memory & Speed Breakdown + Context Slider.
            ui.canvas.fill_round_rect(table_card, 10.0, t.surface);
            ui.canvas.stroke_round_rect(table_card, 10.0, 1.0, t.border);
            let tp = table_card.pad(14.0, 14.0, 14.0, 14.0);
            ui.label(ui.at(tp, 0.0, tp.w, tp.y, 18.0), &tr("Memory & Speed Breakdown"), 13.0, Font::Bold, t.ink);
            let pairs_r = Rect::new(tp.x, tp.y + 26.0, tp.w, tp.h - 26.0);
            let h = crate::components::pairs_ask(
                ui,
                pairs_r,
                &rows,
                &format!("Hardware view: memory and speed estimate for running {model_name} on this computer ({}, {} cores, {} memory)", self.machine.chip, self.machine.cores, util::bytes(self.machine.memory as f64)),
            );
            let sy = pairs_r.y + h + 12.0;
            ui.canvas.line(tp.x, sy - 6.0, tp.right(), sy - 6.0, 1.0, t.grid);
            let context = tr("Context");
            let cw = ui.text_width(&context, 12.0, Font::Medium) + 10.0;
            let val_s = trf("{} tokens", &[&(self.context as u64)]);
            let val_w = (ui.text_width(&val_s, 11.5, Font::Mono) + 14.0).max(86.0);
            let sl_w = (tp.w - cw - val_w - 14.0).clamp(80.0, 260.0);
            ui.label(ui.at(tp, 0.0, cw, sy + 2.0, 22.0), &context, 12.0, Font::Medium, t.ink2);
            crate::components::act::slider(ui, "context", id("hw-ctx"), ui.at(tp, cw, sl_w, sy + 1.0, 24.0), &mut self.context, 512.0, 131072.0);
            self.context = (self.context / 512.0).round() * 512.0;
            let vr = ui.at(tp, cw + sl_w + 8.0, val_w, sy + 2.0, 22.0);
            draw_pill(ui, vr, &val_s, pal.blue, pal.blue.with_alpha(if t.dark { 0.16 } else { 0.10 }), Some(pal.blue.with_alpha(0.28)), 11.0, Font::Mono);

            // Quick context preset chips (2K / 4K / 8K / 32K) on one clean line.
            let py = sy + 30.0;
            let mut px = 0.0f32;
            for (lbl, tok) in [("2K", 2048.0f32), ("4K", 4096.0), ("8K", 8192.0), ("32K", 32768.0)] {
                let active_p = (self.context - tok).abs() < 256.0;
                let pw = 38.0;
                if px + pw <= tp.w {
                    let pr = ui.at(tp, px, pw, py, 20.0);
                    let hov = ui.hover(pr);
                    let bg = if active_p {
                        pal.blue.with_alpha(if t.dark { 0.24 } else { 0.14 })
                    } else if hov {
                        t.wash
                    } else {
                        t.chrome
                    };
                    draw_pill(ui, pr, lbl, if active_p { pal.blue } else { t.ink2 }, bg, Some(if active_p { pal.blue.with_alpha(0.45) } else { t.border }), 10.5, Font::Mono);
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(pr) {
                        self.context = tok;
                    }
                    px += pw + 6.0;
                }
            }
            let fit_h = ui.paragraph(ui.at(tp, 0.0, (tp.w - 4.0).max(120.0), py + 28.0, 56.0), &tr(fit_msg), 12.0, Font::Medium, fit_col);
            let table_end = (py + 28.0 + fit_h + 14.0).max(table_card.bottom());

            // Right Card: Live Memory Allocation Breakdown.
            ui.canvas.fill_round_rect(side_card, 10.0, t.surface);
            ui.canvas.stroke_round_rect(side_card, 10.0, 1.0, t.border);
            let sp = side_card.pad(14.0, 14.0, 14.0, 14.0);
            ui.label(ui.at(sp, 0.0, sp.w, sp.y, 20.0), &tr("Memory, if the model runs now"), 13.0, Font::Bold, t.ink);
            let bar = ui.at(sp, 0.0, sp.w, sp.y + 30.0, 20.0);
            ui.canvas.fill_round_rect(bar, 6.0, t.track);
            let total_mem = self.machine.memory.max(1) as f32;
            let others = self.machine.memory.saturating_sub(avail).saturating_sub(used) as f32;
            let model_f = model_need as f32;
            let mut off_x = 0.0f32;
            ui.canvas.push_clip(bar);
            for (bytes, col, label) in [
                (others, pal.slate.with_alpha(0.60), mark("other apps and system")),
                (used as f32, pal.blue, mark("ModelDive now")),
                (model_f, pal.violet, mark("the model's needs")),
            ] {
                let w = (bytes / total_mem * bar.w).min(bar.w - off_x).max(0.0);
                let seg = ui.at(bar, off_x, w, bar.y, bar.h);
                if w >= 0.5 {
                    ui.canvas.fill_rect(seg, col);
                    ui.tooltip(seg, format!("{}: {}", tr(label), util::bytes(bytes as f64)));
                }
                off_x += w;
            }
            ui.canvas.pop_clip();
            ui.canvas.stroke_round_rect(bar, 6.0, 1.0, t.border.with_alpha(0.65));

            let mut ly = bar.bottom() + 14.0;
            for (col, label, bytes) in [
                (pal.slate.with_alpha(0.75), mark("other apps and system"), others),
                (pal.blue, mark("ModelDive now"), used as f32),
                (pal.violet, mark("the model's needs"), model_f),
                (pal.emerald.with_alpha(0.55), mark("free"), (total_mem - others - used as f32 - model_f).max(0.0)),
            ] {
                ui.canvas.fill_round_rect(ui.at(sp, 0.0, 10.0, ly + 4.0, 10.0), 3.0, col);
                ui.label(ui.at(sp, 16.0, (sp.w * 0.62 - 16.0).max(50.0), ly, 18.0), &tr(label), 12.0, Font::Regular, t.ink2);
                ui.label_right(ui.at(sp, sp.w * 0.62, sp.w * 0.38, ly, 18.0), &util::bytes(bytes as f64), 12.0, Font::Mono, t.ink);
                ly += 22.0;
            }
            if n.layers > 0 {
                let lbox = Rect::new(sp.x, ly + 8.0, sp.w, 30.0);
                ui.canvas.fill_round_rect(lbox, 7.0, t.chrome);
                ui.label(ui.at(lbox, 10.0, (lbox.w - 20.0).max(60.0), lbox.y + 7.0, 16.0), &trf("{} layers · each step touches every one", &[&n.layers]), 11.5, Font::Regular, t.ink2);
                ly = lbox.bottom() + 12.0;
            }
            table_end.max(ly).max(side_card.bottom()) - r.y + 18.0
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
        if do_open {
            modeldive_ui::request_open(true);
        }
        if do_zoo {
            ctx.open_in("Model zoo", crate::workspace::Target::new());
        }
    }
}

/// SD3 / Flux: what each part needs and, when the pipeline does not fit, which precision of the
/// transformer would (bf16 → GGUF Q8_0 … Q4_K), with the T5 encoder's share shown apart.
fn flow_fit(ui: &mut Ui, r: Rect, name: &str, parts: &[modeldive_engine::sd_flowpipe::Component], memory: u64, avail: u64) -> f32 {
    let t = ui.theme.clone();
    let pal = hw_palette(t.dark);
    let card = Rect::new(r.x, r.y, r.w, r.h);
    ui.canvas.fill_round_rect(card, 10.0, t.surface);
    ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.border);
    let p = card.pad(14.0, 14.0, 14.0, 14.0);
    let ic = ui.at(p, 0.0, 26.0, p.y, 26.0);
    draw_hw_icon_tile(ui.canvas, ic, HwIcon::Layers, pal.violet, t.dark);
    ui.label(ui.at(p, 34.0, (p.w - 36.0).max(80.0), p.y + 3.0, 22.0), &trf("{} · diffusion transformer", &[&name]), 14.5, Font::Bold, t.ink);
    let mut y = p.y + 34.0;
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
    let h = crate::components::pairs_ask(ui, Rect::new(p.x, y, (p.w * 0.62).min(p.w).max(320.0), p.h), &rows, &format!("Hardware view: memory needs of the diffusion transformer {name}"));
    y += h + 14.0;
    let (verdict, col) = if total <= avail {
        (tr("Fits in the memory free right now."), pal.emerald)
    } else if total as f64 <= memory as f64 * 0.9 {
        (tr("Fits in this computer's memory, but not in what is free now (slow until other apps close)."), pal.amber)
    } else {
        (tr("Won't fit in this computer's memory at this precision."), pal.rose)
    };
    ui.paragraph(Rect::new(p.x, y, (p.w - 8.0).max(120.0), 40.0), &verdict, 12.5, Font::Medium, col);
    y += 38.0;
    let Some(tr_) = transformer else { return (y - r.y) + 16.0 };
    // The transformer at each precision, with everything else as stored.
    ui.label(ui.at(p, 0.0, p.w, y, 18.0), &tr("The transformer at other precisions"), 12.5, Font::Bold, t.ink);
    y += 24.0;
    let rest = others + work;
    let budget = (memory as f64 * 0.9) as u64;
    for (prec, b) in modeldive_engine::sd_flowpipe::PRECISIONS {
        let size = (tr_.params as f64 * b) as u64;
        let need = size + rest;
        let (mark_, c) = if need <= avail { ("✓", pal.emerald) } else if need <= budget { ("~", pal.amber) } else { ("✗", pal.rose) };
        ui.label(ui.at(p, 0.0, 26.0, y, 18.0), mark_, 12.5, Font::Bold, c);
        ui.label(ui.at(p, 26.0, 140.0, y, 18.0), prec, 12.0, Font::Mono, t.ink);
        ui.label(ui.at(p, 166.0, (p.w - 166.0).max(80.0), y, 18.0), &trf("transformer {} · whole run {}", &[&util::bytes(size as f64), &util::bytes(need as f64)]), 12.0, Font::Regular, t.ink2);
        y += 20.0;
    }
    y += 8.0;
    // The largest precision that fits in the memory free now (else in the whole memory), with
    // T5 if it can stay, without it if only that helps.
    let fit = |rest: u64, room: u64| modeldive_engine::sd_flowpipe::fitting_precision(tr_.params, rest, room);
    let t5_bytes = t5.map_or(0, |c| c.bytes);
    let hint = if total <= avail {
        tr("Fits as stored; a GGUF would only save memory.")
    } else if let Some((prec, size)) = fit(rest, avail) {
        trf("To fit: a {} GGUF transformer ({}), opened beside this folder.", &[&prec, &util::bytes(size as f64)])
    } else if let Some((prec, size)) = (t5_bytes > 0).then(|| fit(rest.saturating_sub(t5_bytes), avail)).flatten() {
        trf("To fit in the memory free now: a {} GGUF transformer ({}) and T5 left out.", &[&prec, &util::bytes(size as f64)])
    } else if let Some((prec, size)) = fit(rest, budget) {
        trf("To fit: a {} GGUF transformer ({}), opened beside this folder.", &[&prec, &util::bytes(size as f64)])
    } else {
        tr("Even a 4-bit transformer does not fit.")
    };
    ui.paragraph(Rect::new(p.x, y, (p.w - 8.0).max(120.0), 40.0), &hint, 12.5, Font::Regular, t.ink2);
    y += 38.0;
    if let Some(t5) = t5 {
        y += ui.paragraph(Rect::new(p.x, y, (p.w - 8.0).max(120.0), 60.0), &trf("The T5 encoder alone is {}; Generate can leave it out (zero states).", &[&util::bytes(t5.bytes as f64)]), 12.5, Font::Regular, t.ink2) + 8.0;
    }
    (y - r.y) + 14.0
}

#[cfg(test)]
mod tests {
    use super::{effective_usable_gb, evaluate_tier, recommended_local_tiers, short_gpu_name, TierFit, MODEL_TIERS};
    use modeldive_ui::sys::{GpuInfo, Machine};

    #[test]
    fn short_gpu_name_compacts_common_vendors() {
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 4090"), "RTX 4090");
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 4070 Laptop GPU"), "RTX 4070 Laptop");
        assert_eq!(short_gpu_name("AMD Radeon RX 7900 XTX"), "RX 7900 XTX");
        assert_eq!(short_gpu_name("Intel(R) Arc(TM) A770 Graphics"), "Arc A770");
        assert_eq!(short_gpu_name("Apple M3 Max"), "Apple M3 Max");
    }

    #[test]
    fn capacity_tiers_reflect_unified_and_small_machines() {
        let m4_pro = Machine {
            chip: "Apple M4 Pro".into(),
            cores: 14,
            physical_cores: 14,
            performance_cores: 10,
            efficiency_cores: 4,
            low_power_cores: 0,
            core_list: Vec::new(),
            os_name: "macOS",
            arch: "ARM64",
            memory: 48u64 << 30,
            bandwidth: Some(273.0),
        };
        let gpu = GpuInfo {
            name: "Apple M4 Pro".into(),
            vendor: "Apple".into(),
            vram_total: 37u64 << 30,
            vram_used: Some(0),
            unified: true,
            bandwidth_gb_s: Some(273.0),
            cores: Some(20),
            core_unit: "GPU cores",
            clusters: Some(2),
            tensor_cores: None,
            utilization_pct: Some(12.0),
            arch: Some("Apple GPU Gen 16 · Metal".into()),
        };
        let usable = effective_usable_gb(&m4_pro, Some(&gpu), &[], false);
        assert!((usable - 37.0).abs() < 0.1);
        let (fit_8b, spd_8b) = evaluate_tier(&MODEL_TIERS[1], usable, 48.0, Some(273.0));
        assert_eq!(fit_8b, TierFit::Instant);
        assert!(spd_8b.is_some_and(|v| v > 30.0 && v < 60.0));
        let (fit_32b, _) = evaluate_tier(&MODEL_TIERS[3], usable, 48.0, Some(273.0));
        assert_eq!(fit_32b, TierFit::Smooth);
        let (fit_70b, _) = evaluate_tier(&MODEL_TIERS[4], usable, 48.0, Some(273.0));
        assert_eq!(fit_70b, TierFit::Tight);

        let laptop_8gb = Machine {
            chip: "Entry CPU".into(),
            cores: 8,
            physical_cores: 8,
            performance_cores: 4,
            efficiency_cores: 4,
            low_power_cores: 0,
            core_list: Vec::new(),
            os_name: "Linux",
            arch: "x86_64",
            memory: 8u64 << 30,
            bandwidth: Some(60.0),
        };
        let u8 = effective_usable_gb(&laptop_8gb, None, &[], false);
        let (fit_70b_small, spd_70b_small) = evaluate_tier(&MODEL_TIERS[4], u8, 8.0, Some(60.0));
        assert_eq!(fit_70b_small, TierFit::Exceeds);
        assert!(spd_70b_small.is_none());
        let (rec_llm, _) = recommended_local_tiers(u8);
        assert!(rec_llm.contains("3B"));

        // Verify Cloud TPU HBM capacity is factored into usable accelerator memory.
        let tpu_v5e_4 = modeldive_ui::sys::AiAccelerator {
            kind: modeldive_ui::sys::AcceleratorKind::Tpu,
            name: "Google Cloud TPU v5e".into(),
            vendor: "Google".into(),
            cores: Some(4),
            core_unit: "TensorCores",
            peak_tops: Some(788.0),
            tops_unit: "TFLOPS BF16",
            precision: "BF16 · INT8".into(),
            memory_bytes: Some(64u64 << 30),
            bandwidth_gb_s: Some(3276.0),
            backend: "PJRT · XLA · libtpu".into(),
            device_count: 4,
            ready: true,
            arch: Some("TPU v5e".into()),
        };
        let u_tpu = effective_usable_gb(&laptop_8gb, None, &[tpu_v5e_4], false);
        assert!((u_tpu - 58.88).abs() < 0.2);
    }
}
