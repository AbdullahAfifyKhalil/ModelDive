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
    /// The part of the machine picture whose facts stay under it (a click chose it).
    pick: Option<usize>,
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
            pick: None,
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


mod draw;
#[cfg(test)]
mod tests;
