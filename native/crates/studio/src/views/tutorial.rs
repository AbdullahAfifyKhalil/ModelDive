//! Tutorial: an animated course about the model that is open, written from its own numbers.
//!
//! The lessons depend on the kind of model: a language model gets tokens, embeddings, attention,
//! heads, the feed-forward block (or its experts), the residual stream, positions, the output head
//! and, when its weights are quantised, quantisation; translation, speech and vision models get
//! their encoder–decoder, spectrogram and patch lessons; general networks get convolution and
//! pooling, recurrence and gates, layers and activations, or the bottleneck.
//!
//! Each lesson is a sequence of scenes: a motion graphic on the dark stage and a sentence of
//! narration that quotes the model's real sizes. Glossary words in the narration are underlined
//! and explain themselves on hover. The narration can be read aloud (see `voice`).
//!
//! For snapshots: MODELDIVE_LESSON (number or title), MODELDIVE_SCENE (number) and MODELDIVE_T
//! (seconds into the scene) freeze any moment; MODELDIVE_TERM opens a term's card;
//! MODELDIVE_TUTORIAL_PAGE=glossary shows the glossary.

use crate::lang::{mark, tr, tr_dyn, trf};
use std::collections::HashMap;

use modeldive_analysis::anatomy;
use modeldive_core::Json;
use modeldive_engine::graph::Family;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{self, arrow, ease, hash01, looped, phase, pulse, wave, Ease, Path};
use modeldive_ui::{id, Cursor, Font, Ui};

use super::{header, working, View};
use crate::glossary::{self, c, white, Anim, BG, BLUE, GOLD, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, TEAL};
use crate::util;
use crate::voice::{self, How, Speaker, State};
use crate::{Ctx, ModelKind, Runner};
use super::tutorial_data::{self as data, Measured};
use super::tutorial_seq as data_seq;
use super::tutorial_seq_draw as seq_draw;
use std::sync::Arc;

const SPEEDS: [(&str, f32); 4] = [("0.5×", 0.5), ("1×", 1.0), ("1.5×", 1.5), ("2×", 2.0)];

/// What the course knows about the model, read from its configuration, header and tensors.
#[derive(Debug, Clone, Default)]
pub struct Facts {
    pub kind: Option<ModelKind>,
    pub name: String,
    pub format: String,
    pub params: f64,
    pub bytes: f64,
    pub tensors: usize,
    pub layers: i64,
    pub width: i64,
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    pub ff: i64,
    pub vocab: i64,
    pub context: i64,
    pub experts: i64,
    pub experts_used: i64,
    pub rope: bool,
    pub rope_theta: f64,
    pub rms: bool,
    pub gated: bool,
    pub act: String,
    pub tied: bool,
    /// (format name, bits per weight) when the weights are quantised.
    pub quant: Option<(String, f64)>,
    /// A quantised tensor of the file with the exact levels of one of its blocks.
    pub file_quant: Option<std::sync::Arc<data::Hist>>,
    pub enc_layers: i64,
    pub dec_layers: i64,
    pub mel: i64,
    pub patch: i64,
    pub image: i64,
    // General networks.
    pub family: Option<Family>,
    pub nodes: usize,
    pub convs: usize,
    pub pools: usize,
    pub recurrent: Vec<String>,
    pub dense: usize,
    pub classes: usize,
    pub labels: Vec<String>,
    pub vocab_sample: Vec<(usize, String)>,
    /// The ids of the sample sentence's words in this vocabulary, where they are whole tokens.
    pub sentence_ids: Vec<Option<usize>>,
    /// Plausible next words with their ids, for the output scenes.
    pub next_words: Vec<(usize, String)>,
    /// A general network's operators and how often each is used, most first.
    pub census: Vec<(String, usize)>,
    /// Convolutions whose kernels have three spatial axes (video).
    pub conv3d: usize,
    /// Whether a graph transformer hides the future (a triangular mask in the graph).
    pub masked: bool,
    /// CLIP-style models: the text tower beside the picture tower, and the shared space.
    pub contrastive: bool,
    /// A vision-language model (tower + connector + language model).
    pub vlm: bool,
    /// A rectified-flow diffusion transformer (SD3, Flux).
    pub flow: bool,
    pub text_layers: i64,
    pub text_width: i64,
    pub text_heads: i64,
    pub proj: i64,
    /// Mamba or RWKV: a recurrent state instead of attention.
    pub state_lm: bool,
    pub rwkv: bool,
    /// Forecasters: the architecture, patch length and value-token bins.
    pub ts_arch: String,
    pub ts_patch: i64,
    pub ts_bins: i64,
    /// Graph networks: "GCN 1433→16→7 (node classification)", and the dataset it fits.
    pub gnn_summary: String,
    pub gnn_data: String,
    /// Recommenders: the model in words.
    pub rec_summary: String,
    /// Text-to-sound models: the config's model type ("musicgen", "speecht5"…).
    pub sound: String,
    /// GANs and flows: the model in words, and whether it is a flow / StyleGAN2.
    pub gen_summary: String,
    pub gen_flow: bool,
    pub gen_style: bool,
}

fn num_in(cfg: &Json, keys: &[&str]) -> Option<i64> {
    let mut scopes = vec![cfg];
    for k in ["text_config", "vision_config", "audio_config"] {
        if let Some(s @ Json::Object(_)) = cfg.get(k) {
            scopes.push(s);
        }
    }
    scopes.iter().find_map(|s| keys.iter().find_map(|k| s.get(k).and_then(Json::as_i64)))
}

fn f64_in(cfg: &Json, keys: &[&str]) -> Option<f64> {
    let mut scopes = vec![cfg];
    if let Some(s @ Json::Object(_)) = cfg.get("text_config") {
        scopes.push(s);
    }
    scopes.iter().find_map(|s| keys.iter().find_map(|k| s.get(k).and_then(Json::as_f64)))
}

/// The number of numbered blocks among tensor names that contain `scope` (e.g. "encoder").
fn count_blocks(names: &[&str], scope: &str) -> i64 {
    let mut most = -1i64;
    for n in names.iter().filter(|n| scope.is_empty() || n.contains(scope)) {
        for marker in ["layers.", "layer.", "layer_", "blk.", "blocks.", "h.", "block."] {
            for (i, _) in n.match_indices(marker) {
                if i > 0 && !matches!(n.as_bytes()[i - 1], b'.' | b'/' | b'_') {
                    continue;
                }
                let rest = &n[i + marker.len()..];
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                if let Ok(v) = digits.parse::<i64>() {
                    most = most.max(v);
                }
            }
        }
    }
    most + 1
}

impl Facts {
    /// Built-in textbook 4-layer Transformer facts used when no model file is open yet so beginners
    /// can explore the entire animated course and 100+ visual Glossary cards on frame 1.
    fn starter_transformer() -> Facts {
        Facts {
            kind: Some(ModelKind::TextGeneration),
            name: crate::lang::tr("Starter Transformer (Demo)"),
            format: "safetensors".into(),
            params: 12_800_000.0,
            bytes: 25_600_000.0,
            tensors: 42,
            layers: 4,
            width: 256,
            heads: 4,
            kv_heads: 4,
            head_dim: 64,
            ff: 768,
            vocab: 32_000,
            context: 2048,
            rope: true,
            rope_theta: 10_000.0,
            rms: true,
            gated: true,
            act: "SwiGLU".into(),
            tied: true,
            next_words: vec![
                (101, "Paris".into()),
                (102, "France".into()),
                (103, "the".into()),
                (104, "a".into()),
                (105, "known".into()),
            ],
            ..Default::default()
        }
    }

    fn read(ctx: &mut Ctx) -> Option<(Facts, bool)> {
        let m = ctx.model.as_mut()?;
        let src = m.source.clone();
        let cfg = src.config();
        let meta = src.metadata();
        let d = anatomy::dimensions(&cfg, &meta);
        let arch = meta.get("general.architecture").and_then(Json::as_str).unwrap_or("").to_string();
        let gg = |k: &str| meta.get(&format!("{arch}.{k}"));
        let names: Vec<&str> = src.tensors().iter().map(|t| t.name.as_str()).collect();
        let has = |w: &str| names.iter().any(|n| n.contains(w));
        let mut f = Facts { kind: Some(m.kind), name: m.name(), ..Default::default() };
        f.flow = m.kind == ModelKind::ImageGeneration && m.kind_description.starts_with("Rectified-flow");
        f.state_lm = modeldive_engine::family::recurrent(m.family.family.id) && m.family.family.runnable();
        f.rwkv = m.family.family.id == "rwkv";
        if m.kind == ModelKind::Forecaster {
            f.ts_arch = modeldive_engine::ts::Arch::detect(&cfg).map(|a| a.title().to_string()).unwrap_or_default();
            f.ts_patch = num_in(&cfg, &["patch_length"]).or_else(|| cfg.at(&["chronos_config", "input_patch_size"]).and_then(Json::as_i64)).unwrap_or(1);
            f.ts_bins = cfg.at(&["chronos_config", "n_tokens"]).and_then(Json::as_i64).map(|v| v - 3).unwrap_or(0);
        }
        if m.kind == ModelKind::Generative {
            // From the detected description (the runner may still be loading).
            f.gen_summary = m.kind_description.clone();
            f.gen_flow = f.gen_summary.starts_with("Glow") || f.gen_summary.starts_with("RealNVP");
            f.gen_style = f.gen_summary.starts_with("StyleGAN2");
        }
        if m.kind == ModelKind::TextToSpeech {
            f.sound = cfg.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
        }
        if m.kind == ModelKind::Recommender {
            f.rec_summary = m.kind_description.trim_start_matches("Recommender: ").to_string();
        }
        let mut waiting = false;
        if m.kind == ModelKind::Gnn {
            match m.gnn() {
                Runner::Ready(g) => {
                    f.gnn_summary = g.summary();
                    f.gnn_data = g.dataset.clone().unwrap_or_default();
                }
                Runner::Loading(..) => waiting = true,
                Runner::Failed(_) => {}
            }
        }
        f.format = m.summary.get("format").and_then(Json::as_str).unwrap_or("").to_string();
        f.params = m.summary.get("params").and_then(Json::as_f64).unwrap_or(0.0);
        f.bytes = m.summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
        f.tensors = m.summary.get("tensor_count").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(names.len());
        f.layers = d.layers.or_else(|| num_in(&cfg, &["depth", "n_layers"])).unwrap_or_else(|| count_blocks(&names, "")).max(0);
        // The embedding table gives the width and vocabulary when the configuration does not.
        let embed = src.tensors().iter().find(|t| ["embed_tokens", "token_embd", "wte", "word_embeddings", "shared.weight", "decoder.embeddings", "decoder/embeddings"].iter().any(|w| t.name.contains(w)) && t.shape.len() == 2);
        f.width = d.width.or_else(|| num_in(&cfg, &["embed_dim"])).or_else(|| embed.map(|e| e.shape[1] as i64)).unwrap_or(0);
        f.vocab = d.vocabulary.or_else(|| embed.map(|e| e.shape[0] as i64)).unwrap_or(0);
        f.heads = d.heads.or_else(|| num_in(&cfg, &["num_heads"])).unwrap_or(0);
        f.kv_heads = d.kv_heads.unwrap_or(f.heads);
        f.head_dim = num_in(&cfg, &["head_dim"]).or_else(|| gg("attention.key_length").and_then(Json::as_i64)).unwrap_or(if f.heads > 0 { f.width / f.heads } else { 0 });
        f.ff = d.feed_forward.or_else(|| num_in(&cfg, &["intermediate_size"])).unwrap_or(0);
        f.context = d.context.unwrap_or(0);
        f.experts = num_in(&cfg, &["num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"]).or_else(|| gg("expert_count").and_then(Json::as_i64)).unwrap_or(0);
        f.experts_used = num_in(&cfg, &["num_experts_per_tok", "moe_top_k", "top_k_experts"]).or_else(|| gg("expert_used_count").and_then(Json::as_i64)).unwrap_or(0);
        if f.experts > 0 {
            f.ff = num_in(&cfg, &["moe_intermediate_size", "expert_intermediate_size"]).or_else(|| gg("expert_feed_forward_length").and_then(Json::as_i64)).unwrap_or(f.ff);
        }
        let theta = f64_in(&cfg, &["rope_theta"]).or_else(|| gg("rope.freq_base").and_then(Json::as_f64));
        let absolute = has("wpe") || has("position_embedding") || has("embed_positions") || has("position_embd");
        f.rope = theta.is_some() || (!absolute && m.kind == ModelKind::TextGeneration);
        f.rope_theta = theta.unwrap_or(10000.0);
        f.rms = cfg.get("rms_norm_eps").is_some() || num_in(&cfg, &["rms_norm_eps"]).is_some() || gg("attention.layer_norm_rms_epsilon").is_some() || f64_in(&cfg, &["rms_norm_eps"]).is_some();
        f.gated = has("gate_proj") || has("ffn_gate.") || has("ffn_gate_exps") || has("w3.weight") || has("gate_up_proj");
        let act = ["hidden_act", "activation_function", "hidden_activation"].iter().find_map(|k| cfg.get(k).and_then(Json::as_str).map(str::to_string)).or_else(|| cfg.get("text_config").and_then(|t| t.get("hidden_act")).and_then(Json::as_str).map(str::to_string));
        f.act = match act.as_deref() {
            Some("silu" | "swish") => if f.gated { "SwiGLU".into() } else { "SiLU".into() },
            Some(a) if a.starts_with("gelu") => if f.gated { "GeGLU".into() } else { "GELU".into() },
            Some("relu") => "ReLU".into(),
            Some(other) => other.to_string(),
            None if f.gated => "SwiGLU".into(),
            None => "GELU".into(),
        };
        f.tied = cfg.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false) || (m.kind == ModelKind::TextGeneration && !has("lm_head") && !names.contains(&"output.weight"));
        // Quantisation: an MLX setting, or the format holding most of the bytes.
        if let Some(bits) = cfg.get("quantization").and_then(|q| q.get("bits")).and_then(Json::as_i64) {
            f.quant = Some((format!("MLX {bits}-bit"), bits as f64 + 0.5));
        } else if let Some(Json::Array(dt)) = m.summary.get("dtypes") {
            let top = dt.iter().max_by(|a, b| util::f(a, "bytes").total_cmp(&util::f(b, "bytes")));
            if let Some(top) = top {
                let name = util::s(top, "dtype").to_string();
                let (p, b) = (util::f(top, "params"), util::f(top, "bytes"));
                let bits = if p > 0.0 { b * 8.0 / p } else { 16.0 };
                let low = name.trim_start_matches('I');
                if (low.starts_with('Q') || name.starts_with("TQ") || name.starts_with("IQ")) && bits < 15.0 {
                    f.quant = Some((name, bits));
                }
            }
        }
        if f.quant.is_some() {
            f.file_quant = super::tutorial_quant::file_hist(src.as_ref()).map(std::sync::Arc::new);
        }
        f.enc_layers = num_in(&cfg, &["encoder_layers", "num_encoder_layers"]).unwrap_or_else(|| count_blocks(&names, "encoder"));
        f.dec_layers = num_in(&cfg, &["decoder_layers", "num_decoder_layers"]).unwrap_or_else(|| count_blocks(&names, "decoder"));
        f.mel = num_in(&cfg, &["num_mel_bins", "n_mels"]).unwrap_or_else(|| src.tensors().iter().find(|t| t.name.contains("conv1") && t.shape.len() == 3).map(|t| t.shape[1] as i64).unwrap_or(80));
        f.patch = num_in(&cfg, &["patch_size"]).unwrap_or(14);
        f.image = num_in(&cfg, &["image_size"]).unwrap_or(0);
        f.vlm = m.vlm_model;
        if m.contrastive {
            let get = |scope: &str, keys: &[&str]| cfg.get(scope).and_then(|s| keys.iter().find_map(|k| s.get(k).and_then(Json::as_i64)));
            f.contrastive = true;
            f.layers = get("vision_config", &["num_hidden_layers", "layers"]).unwrap_or(f.layers);
            f.width = get("vision_config", &["hidden_size", "width"]).unwrap_or(f.width);
            f.heads = get("vision_config", &["num_attention_heads", "heads"]).unwrap_or(f.heads);
            f.kv_heads = f.heads;
            f.text_layers = get("text_config", &["num_hidden_layers", "layers"]).unwrap_or(0);
            f.text_width = get("text_config", &["hidden_size", "width"]).unwrap_or(0);
            f.text_heads = get("text_config", &["num_attention_heads", "heads"]).unwrap_or(0);
            f.vocab = get("text_config", &["vocab_size"]).unwrap_or(f.vocab);
            f.proj = num_in(&cfg, &["projection_dim", "embed_dim"]).unwrap_or(0);
        }
        if f.heads == 0 && matches!(m.kind, ModelKind::SpeechToText | ModelKind::Translation | ModelKind::VisionEncoder) {
            f.heads = num_in(&cfg, &["encoder_attention_heads", "decoder_attention_heads"]).unwrap_or(0);
            f.kv_heads = f.heads;
        }
        // Whisper's converted files do not record the head count; its heads are 64 wide.
        if f.heads == 0 && f.width > 0 && m.kind == ModelKind::SpeechToText {
            f.heads = f.width / 64;
            f.kv_heads = f.heads;
            f.head_dim = 64;
        }
        if f.enc_layers > 0 && f.dec_layers > 0 && m.kind != ModelKind::TextGeneration {
            f.layers = f.enc_layers.max(f.dec_layers);
        }
        if let Some(tokens) = m.tokens.as_ref() {
            f.vocab_sample = sample_vocab(tokens);
            f.sentence_ids = SENTENCE.iter().map(|w| find_id(tokens, w)).collect();
            f.next_words = NEXT.iter().filter_map(|w| find_id(tokens, w).map(|i| (i, w.trim().to_string()))).collect();
            if f.vocab == 0 {
                f.vocab = tokens.len() as i64;
            }
        }
        // A general network: its operator census and outputs.
        if let ModelKind::Network(fam) = m.kind {
            f.family = Some(fam);
            match m.network() {
                Runner::Ready(net) => {
                    f.nodes = net.nodes.len();
                    f.params = net.params as f64;
                    let count = |ops: &[&str]| net.census.iter().filter(|(o, _)| ops.contains(&o.as_str())).map(|(_, n)| *n).sum::<usize>();
                    f.convs = count(&["Conv", "ConvTranspose"]);
                    f.pools = count(&["MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool"]);
                    f.dense = count(&["Gemm", "MatMul"]);
                    f.recurrent = net.census.iter().filter(|(o, _)| matches!(o.as_str(), "LSTM" | "GRU" | "RNN")).map(|(o, _)| o.clone()).collect();
                    f.labels = net.labels.clone();
                    f.census = net.census.iter().filter(|(o, _)| !matches!(o.as_str(), "Constant" | "Identity")).cloned().collect();
                    f.census.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    f.conv3d = net.nodes.iter().filter(|n| n.op == "Conv" && n.inputs.get(1).and_then(|w| net.weights.get(w)).is_some_and(|w| w.shape.len() == 5)).count();
                    f.masked = net.nodes.iter().any(|n| n.op == "Trilu" || n.name.to_lowercase().contains("causal"));
                    if fam == Family::Transformer {
                        let softmax = count(&["Softmax"]);
                        f.layers = softmax as i64;
                        if let Some(e) = net.embedding.as_ref().and_then(|e| net.weights.get(e)).filter(|e| e.shape.len() == 2) {
                            f.vocab = e.shape[0] as i64;
                            f.width = e.shape[1] as i64;
                        }
                        if !net.vocab.is_empty() {
                            f.vocab_sample = net.vocab.iter().enumerate().filter(|(_, w)| !w.trim().is_empty()).map(|(i, w)| (i, w.clone())).take(160).collect();
                        }
                    }
                    f.classes = net.outputs.first().and_then(|p| p.dims.last().copied().flatten()).unwrap_or(net.labels.len()).max(net.labels.len());
                    let hidden = net.nodes.iter().find(|n| matches!(n.op.as_str(), "LSTM" | "GRU" | "RNN")).and_then(|n| n.attrs.get("hidden_size")).and_then(Json::as_i64);
                    f.width = hidden.unwrap_or(f.width);
                }
                Runner::Loading(..) => waiting = true,
                Runner::Failed(_) => {}
            }
        }
        Some((f, waiting))
    }

    fn is_moe(&self) -> bool {
        self.experts > 1 && self.experts_used > 0
    }

    /// Bytes of keys and values kept per token (all layers), in 16-bit numbers.
    fn kv_bytes_per_token(&self) -> f64 {
        2.0 * self.layers as f64 * self.kv_heads.max(1) as f64 * self.head_dim as f64 * 2.0
    }
}

/// A few ordinary words from the vocabulary, with their ids, for the token scenes.
fn sample_vocab(tokens: &[String]) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let n = tokens.len();
    if n == 0 {
        return out;
    }
    let mut step = 0u32;
    while out.len() < 160 && step < 4000 {
        let k = (hash01(step, 77) * (n.min(60000) as f32)) as usize;
        step += 1;
        let t = &tokens[k.min(n - 1)];
        // Whole words (a leading space marker and letters) read best.
        let word = t.strip_prefix('Ġ').or_else(|| t.strip_prefix('▁')).unwrap_or("");
        let len = word.chars().count();
        if (3..=9).contains(&len) && word.chars().all(char::is_alphabetic) {
            out.push((k, word.to_string()));
        }
    }
    if out.len() < 40 {
        for (k, t) in tokens.iter().enumerate().take(20000).skip(200) {
            let shown = util::visible(t);
            if out.len() < 160 && (2..=9).contains(&shown.chars().count()) && shown.chars().all(|c| c.is_alphanumeric()) {
                out.push((k, shown));
            }
        }
    }
    out
}

/// The id of a word in the vocabulary, written the way BPE or SentencePiece writes it.
fn find_id(tokens: &[String], word: &str) -> Option<usize> {
    let w = word.trim_start();
    let forms: Vec<String> = if word.starts_with(' ') { vec![format!("Ġ{w}"), format!("▁{w}"), format!(" {w}")] } else { vec![w.to_string(), format!("▁{w}")] };
    forms.iter().find_map(|f| tokens.iter().position(|t| t == f))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Pic {
    File,
    Stack,
    Tokens,
    Vocab,
    Lookup,
    Map,
    Sweep,
    Weights,
    Causal,
    Heads,
    Groups,
    Cache,
    Ffn,
    Experts,
    Residual,
    Norm,
    Rope,
    Logits,
    /// The next-token probabilities.
    Probs,
    Sampling,
    Quant,
    QuantBlocks,
    EncDec,
    Cross,
    Spectro,
    SoundConv,
    Patches,
    Pooled,
    NetFile,
    Kernel,
    Maps,
    Pool,
    Activation,
    Lattice,
    Unroll,
    Gates,
    Swiglu,
    Hourglass,
    Classes,
    /// The graph's operator census as bars.
    Ops,
    /// The decoder's candidates at every step (translation).
    Beam,
    /// Every token written, special ones included (speech).
    Special,
    /// Sentences pooled into vectors, on a map (encoders).
    Sentences,
    /// The picture and text towers of a contrastive model.
    Towers,
    /// Picture and texts in the shared space, with their cosines.
    Contrast,
    /// Labels scored against the picture.
    ZeroShot,
    /// Recurrent models: every layer's half-life.
    Lanes,
    /// Recurrent models: one layer's fraction kept per token.
    Forget,
    /// Diffusion: a picture, its VAE latent channels and the decoded round trip.
    SdLatent,
    /// Diffusion: σ over the training timesteps and the run's steps on it.
    SdSchedule,
    /// Diffusion: one step's noisy latent, predicted noise, clean estimate and next latent.
    SdStep,
    /// Diffusion: the UNet's stages with their sizes and skip connections.
    SdUnet,
    /// Diffusion: cross-attention maps per prompt word.
    SdCross,
    /// Diffusion: conditional, unconditional and guided predictions.
    SdGuidance,
    /// Diffusion: samplers from the same seed, step by step.
    SdSamplers,
    FlowSchedule,
    FlowBlocks,
    FlowPack,
    /// Vision-language: tiles, patches and the image token count.
    VlmPatches,
    /// Vision-language: the connector's widths and the size of its rows.
    VlmConnector,
    /// Vision-language: the answer's attention share on the picture per layer.
    VlmShare,
    /// Vision-language: where the answer looked.
    VlmLooked,
    /// MusicGen: a chord as EnCodec tokens and the error per codebook.
    SoundCodec,
    /// MusicGen: the delay pattern of a real run.
    SoundDelay,
    /// MusicGen: one step's conditional, unconditional and guided predictions.
    SoundGuide,
    /// SpeechT5: one sentence with two speaker vectors.
    VoiceSwap,
    /// Recommenders: items as points, one item's nearest neighbours.
    RecEmbed,
    /// Recommenders: one score taken apart.
    RecDot,
    /// Recommenders: field-pair / cross-layer terms.
    RecCross,
    /// Recommenders: attention over a history.
    RecAttend,
    /// Graph networks: messages flowing into one node.
    GnnPass,
    /// Graph networks: the weight of each incoming edge (attention or fixed).
    GnnWeights,
    /// Graph networks: similarity of node vectors against rounds of message passing.
    GnnSmooth,
    /// GANs / flows: samples from consecutive seeds.
    GenGrid,
    /// GANs / flows: one sample's path through the layers.
    GenGrow,
    /// GANs / flows: a walk between two latents.
    GenWalk,
    /// Flows: per-layer log-determinants and the likelihood.
    GenLogdet,
    /// Forecasters: the context cut into patches, value tokens or lagged steps.
    TsPieces,
    /// Forecasters: where a forecast step looked.
    TsAttention,
    /// Forecasters: sample paths and the quantile fan.
    TsFan,
    Glyph(Anim),
}

struct Scene {
    pic: Pic,
    text: String,
}

struct Lesson {
    title: &'static str,
    scenes: Vec<Scene>,
}

fn scene(pic: Pic, text: String) -> Scene {
    Scene { pic, text }
}

/// A whole number for the narration, grouped the way the interface language writes it
/// (151,936 · 151.936 · 151 936; Persian digits in Persian).
fn n(v: i64) -> String {
    local_number(&util::thousands_western(v.max(0) as u64), crate::lang::code())
}

fn local_number(grouped: &str, code: &str) -> String {
    let sep = match code {
        "de" | "es" | "it" | "pt" | "nl" | "id" | "tr" | "vi" => ".",
        "fr" | "ru" | "uk" | "pl" | "sv" => "\u{202F}",
        "fa" => "٬",
        _ => ",",
    };
    crate::lang::digits_for(&grouped.replace(',', sep), code)
}

const L_FILE: &str = mark("What this file is");
const L_TOKENS: &str = mark("Tokens and the vocabulary");
const L_EMBED: &str = mark("Embeddings as a map");
const L_ATTN: &str = mark("One layer: attention");
const L_HEADS: &str = mark("Many heads");
const L_FFN: &str = mark("The feed-forward block");
const L_MOE: &str = mark("Experts and the router");
const L_RESID: &str = mark("The residual stream and normalisation");
const L_POS: &str = mark("Positions");
const L_OUT: &str = mark("The output head and sampling");
const L_QUANT: &str = mark("Quantisation");
const L_ENCDEC: &str = mark("Encoder and decoder");
const L_SOUND: &str = mark("Sound as a picture");
const L_PATCHES: &str = mark("Pictures as patches");
const L_VOUT: &str = mark("The output");
const L_CONV: &str = mark("Convolution and pooling");
const L_RNN: &str = mark("Recurrence and gates");
const L_LAYERS: &str = mark("Layers and activations");
const L_AGENT: &str = mark("Observe, act, reward");
const L_TS_PIECES: &str = mark("Cutting a series into pieces");
const L_GNN_PASS: &str = mark("Message passing");
const L_GEN_NOISE: &str = mark("Noise in, picture out");
const L_GEN_GROW: &str = mark("How the picture is built");
const L_GEN_WALK: &str = mark("Walking the latent space");
const L_GEN_EXACT: &str = mark("An exact likelihood");
const L_GNN_AGG: &str = mark("Aggregating the neighbours");
const L_GNN_SMOOTH: &str = mark("Over-smoothing");
const L_REC_EMBED: &str = mark("Items as vectors");
const L_SOUND_TOKENS: &str = mark("Sound as codec tokens");
const L_SOUND_DELAY: &str = mark("The delay pattern");
const L_SOUND_GUIDE: &str = mark("Classifier-free guidance");
const L_VOICE: &str = mark("How a voice is conditioned");
const L_REC_DOT: &str = mark("Scoring by dot product");
const L_REC_CROSS: &str = mark("Feature crosses");
const L_REC_ATTEND: &str = mark("Attention over a history");
const L_TS_ATTN: &str = mark("Attention over time");
const L_TS_PROB: &str = mark("Probabilistic forecasts");
const L_BOTTLE: &str = mark("The bottleneck");
const L_OPS: &str = mark("What the graph contains");
const L_NORM: &str = mark("Normalisation");
const L_POOL: &str = mark("Pooling");
const L_CTRL: &str = mark("Control flow");
const L_3D: &str = mark("3-D convolution");
const L_MASK: &str = mark("Filling in a masked word");
const L_SENT: &str = mark("One vector per sentence");
const L_TOWERS: &str = mark("Two towers");
const L_STATE: &str = mark("A state instead of attention");
const L_SELECT: &str = mark("Selective forgetting");

/// Mamba and RWKV: a fixed-size state per layer, updated token by token.
fn recurrent_lessons(f: &Facts) -> Vec<Lesson> {
    let forget = if f.rwkv {
        tr("RWKV decays every channel of its state by its own rate (from version 6 on, set by the token itself) and its receptance decides how much of the state is read out. Bright cells keep, dark ones forget.")
    } else {
        tr("The fraction kept depends on the token itself: Δ, computed from the input, decides how much of it to write and how much of the state to forget. Bright cells keep, dark ones forget.")
    };
    vec![
        Lesson {
            title: L_STATE,
            scenes: vec![
                scene(Pic::Unroll, trf("This model has no attention. Each of its {} layers keeps a state of fixed size, and every new token updates it: memory and time per token stay the same however long the text grows.", &[&n(f.layers)])),
                scene(Pic::Lanes, tr("Each layer forgets at its own pace. The bars are every layer's median half-life on the sample sentence: how many tokens until half of what it holds is gone.")),
            ],
        },
        Lesson { title: L_SELECT, scenes: vec![scene(Pic::Forget, forget)] },
    ]
}
const L_SD_LATENT: &str = mark("Latent space and the VAE");
const L_SD_SCHEDULE: &str = mark("The noise schedule");
const L_SD_STEP: &str = mark("One denoising step");
const L_SD_UNET: &str = mark("The UNet and its skip connections");
const L_SD_CROSS: &str = mark("Cross-attention to the prompt");
const L_SD_CFG: &str = mark("Classifier-free guidance");
const L_SD_SAMPLERS: &str = mark("Samplers compared");
const L_FLOW_LATENT: &str = mark("A 16-channel latent");
const L_FLOW_RECT: &str = mark("Rectified flow instead of noise prediction");
const L_FLOW_JOINT: &str = mark("Joint attention");
const L_FLOW_PACK: &str = mark("Packed latents and positions");
const L_FLOW_GUIDE: &str = mark("Guidance: two passes or one embedding");
const L_FLOW_SHIFT: &str = mark("Shifts compared");

/// Rectified-flow transformers (SD3, Flux): every lesson measured by one small run.
fn flow_lessons() -> Vec<Lesson> {
    let p = super::tutorial_sd::PROMPT;
    vec![
        Lesson { title: L_FLOW_LATENT, scenes: vec![scene(Pic::SdLatent, tr("The transformer works on a 16-channel VAE latent, eight times smaller on each side."))] },
        Lesson {
            title: L_FLOW_RECT,
            scenes: vec![
                scene(Pic::FlowSchedule, tr("Rectified flow joins the picture (σ = 0) and noise (σ = 1) by a straight line; the shift puts more steps near the noise.")),
                scene(Pic::SdStep, tr("The model predicts the velocity along that line (noise minus picture); an Euler step moves the sample by Δσ times it.")),
            ],
        },
        Lesson {
            title: L_FLOW_JOINT,
            scenes: vec![
                scene(Pic::FlowBlocks, tr("Text and image tokens go through the blocks side by side with their own weights and meet in one attention.")),
                scene(Pic::SdCross, trf("Image tokens' attention on each word of \"{}\", from this run's joint blocks.", &[&p])),
            ],
        },
        Lesson { title: L_FLOW_PACK, scenes: vec![scene(Pic::FlowPack, tr("Each 2×2 patch of latent pixels becomes a token with a position: RoPE over (row, column) in Flux, learned positions in SD3."))] },
        Lesson { title: L_FLOW_GUIDE, scenes: vec![scene(Pic::SdGuidance, tr("SD3 runs with and without the prompt and pushes past the difference; Flux dev takes guidance as an input and schnell needs none: one pass per step."))] },
        Lesson { title: L_FLOW_SHIFT, scenes: vec![scene(Pic::SdSamplers, tr("Same seed, the model's shift and shifts 1 and 6: where the steps fall changes the picture's path."))] },
    ]
}

/// Latent diffusion pipelines (Stable Diffusion): every lesson measured by one small run.
fn diffusion_lessons() -> Vec<Lesson> {
    let p = super::tutorial_sd::PROMPT;
    vec![
        Lesson {
            title: L_SD_LATENT,
            scenes: vec![
                scene(Pic::SdLatent, tr("The UNet never touches pixels: the VAE turns a picture into a latent eight times smaller on each side, with 4 channels, and back.")),
                scene(Pic::SdLatent, tr("This run's picture went through the VAE and back; its four latent channels are below.")),
            ],
        },
        Lesson { title: L_SD_SCHEDULE, scenes: vec![scene(Pic::SdSchedule, tr("The noise schedule gives the noise level at every training timestep; the dots are the few steps this run's sampler used."))] },
        Lesson { title: L_SD_STEP, scenes: vec![scene(Pic::SdStep, tr("The UNet predicts the noise in the latent (epsilon prediction); removing it gives a clean estimate, and the sampler moves part of the way there."))] },
        Lesson { title: L_SD_UNET, scenes: vec![scene(Pic::SdUnet, tr("The UNet shrinks the latent on the way down and rebuilds it on the way up; skip connections carry each level across."))] },
        Lesson { title: L_SD_CROSS, scenes: vec![scene(Pic::SdCross, trf("Cross-attention lets each latent position read the prompt \"{}\"; each map shows where one word mattered most.", &[&p]))] },
        Lesson { title: L_SD_CFG, scenes: vec![scene(Pic::SdGuidance, tr("Classifier-free guidance runs the UNet with and without the prompt and pushes past the difference: scale 1 is the plain prediction, 7.5 strengthens the prompt."))] },
        Lesson { title: L_SD_SAMPLERS, scenes: vec![scene(Pic::SdSamplers, tr("From the same seed, the Euler sampler, DDIM and DPM-Solver walk down the noise levels by different paths."))] },
    ]
}

const L_VLM_PATCHES: &str = mark("Patches to tokens");
const L_VLM_CONNECTOR: &str = mark("The connector");
const L_VLM_SHARE: &str = mark("How text attends to the image");
const L_VLM_LOOKED: &str = mark("Where the answer looked");

/// Vision-language models: every lesson measured by one question about the test picture.
fn vlm_lessons() -> Vec<Lesson> {
    vec![
        Lesson { title: L_VLM_PATCHES, scenes: vec![scene(Pic::VlmPatches, tr("The picture is cut into tiles the vision tower can read, and every tile into small square patches. Counting them gives the number of image tokens the language model will read."))] },
        Lesson { title: L_VLM_CONNECTOR, scenes: vec![scene(Pic::VlmConnector, tr("The vision tower turns patches into vectors; the connector folds neighbouring patches together and projects them to the language model's width, so each image token looks like a word embedding."))] },
        Lesson { title: L_VLM_SHARE, scenes: vec![scene(Pic::VlmShare, tr("While it answers, every layer of the language model splits its attention between the question, the image tokens and the words written so far. The bars are the share that lands on the picture."))] },
        Lesson { title: L_VLM_LOOKED, scenes: vec![scene(Pic::VlmLooked, tr("Attention from the answer back to the image tokens, laid on the picture: where each written word looked."))] },
    ]
}

const L_CONTRAST: &str = mark("Contrastive similarity");
const L_ZERO: &str = mark("Zero-shot");

/// CLIP and SigLIP: a picture tower and a text tower meeting in one space.
fn contrastive_lessons(f: &Facts) -> Vec<Lesson> {
    vec![
        Lesson {
            title: L_TOWERS,
            scenes: vec![scene(
                Pic::Towers,
                trf("Two encoders work side by side: a picture tower of {} layers ({} wide) and a text tower of {} layers ({} wide). Each ends in a projection into one shared space of {} numbers.", &[&n(f.layers), &n(f.width), &n(f.text_layers), &n(f.text_width), &n(f.proj)]),
            )],
        },
        Lesson {
            title: L_CONTRAST,
            scenes: vec![scene(Pic::Contrast, tr("Training pulls each picture towards its own caption and pushes it away from the others, so the cosine between a picture and a text says how well they match."))],
        },
        Lesson {
            title: L_ZERO,
            scenes: vec![scene(Pic::ZeroShot, tr("To classify without training, each label is written as a sentence, encoded by the text tower and compared with the picture; a softmax over the scaled cosines gives the probabilities."))],
        },
    ]
}

/// How many nodes of the graph use one of these operators, and which of them appear.
fn ops_in(f: &Facts, test: impl Fn(&str) -> bool) -> (usize, Vec<String>) {
    let hits: Vec<&(String, usize)> = f.census.iter().filter(|(o, _)| test(o)).collect();
    (hits.iter().map(|h| h.1).sum(), hits.iter().take(3).map(|h| h.0.clone()).collect())
}

const NORM_OPS: [&str; 6] = ["BatchNormalization", "LayerNormalization", "InstanceNormalization", "GroupNormalization", "LpNormalization", "SimplifiedLayerNormalization"];
const ACT_OPS: [&str; 16] = ["Relu", "Sigmoid", "Tanh", "Gelu", "Clip", "HardSwish", "HardSigmoid", "LeakyRelu", "Elu", "Selu", "Softplus", "Erf", "PRelu", "Mish", "Silu", "Swish"];

/// One lesson for every family of operators the graph actually contains, in the order data
/// meets them; for networks no other lesson set describes.
fn operator_lessons(f: &Facts) -> Vec<Lesson> {
    let mut out = Vec::new();
    let kinds = f.census.len();
    out.push(Lesson { title: L_OPS, scenes: vec![scene(Pic::Ops, trf("This graph uses {} different operators. The tallest bars are where its work happens.", &[&kinds]))] });
    let (quant, _) = ops_in(f, |o| o.contains("Quantize") || o.starts_with("QLinear") || o.ends_with("Integer"));
    let (conv, _) = ops_in(f, |o| matches!(o, "Conv" | "ConvTranspose" | "QLinearConv" | "ConvInteger"));
    if f.conv3d > 0 {
        out.push(Lesson { title: L_3D, scenes: vec![scene(Pic::Kernel, trf("{} of its convolutions are 3-D: their kernels slide through time as well as across the picture, so they see motion.", &[&f.conv3d]))] });
    }
    if conv > f.conv3d {
        out.push(Lesson { title: L_CONV, scenes: vec![scene(Pic::Kernel, trf("{} convolutions slide small kernels over their input and compute a weighted sum at every position.", &[&(conv - f.conv3d)])), scene(Pic::Maps, tr("Each kernel writes a feature map that lights up wherever its pattern was found: edges first, then shapes."))] });
    }
    let (norm, norm_names) = ops_in(f, |o| NORM_OPS.contains(&o));
    if norm > 0 {
        out.push(Lesson { title: L_NORM, scenes: vec![scene(Pic::Norm, trf("{} normalisation steps ({}) rescale the numbers that pass through them to a steady range.", &[&norm, &norm_names.join(", ")]))] });
    }
    let (act, act_names) = ops_in(f, |o| ACT_OPS.contains(&o));
    if act > 0 {
        out.push(Lesson { title: L_LAYERS, scenes: vec![scene(Pic::Activation, trf("{} activation functions ({}) bend the signal between layers; without them the whole graph would be one linear map.", &[&act, &act_names.join(", ")]))] });
    }
    let (pool, _) = ops_in(f, |o| o.ends_with("Pool"));
    if pool > 0 {
        out.push(Lesson { title: L_POOL, scenes: vec![scene(Pic::Pool, trf("{} pooling steps keep the strongest (or the average) response in each small window and shrink the map.", &[&pool]))] });
    }
    let (rnn, rnn_names) = ops_in(f, |o| matches!(o, "LSTM" | "GRU" | "RNN"));
    if rnn > 0 {
        out.push(Lesson { title: L_RNN, scenes: vec![scene(Pic::Unroll, trf("{} recurrent layers ({}) carry a hidden state from one step of the sequence to the next.", &[&rnn, &rnn_names.join(", ")]))] });
    }
    let (softmax, _) = ops_in(f, |o| o == "Softmax");
    let (dense, _) = ops_in(f, |o| matches!(o, "MatMul" | "Gemm" | "QLinearMatMul" | "MatMulInteger"));
    if softmax > 0 && dense >= 2 {
        out.push(Lesson { title: L_ATTN, scenes: vec![scene(Pic::Causal, trf("{} softmax steps after matrix products: this is attention, where every position weighs every other one.", &[&softmax]))] });
    }
    if dense > 0 {
        out.push(Lesson { title: L_LAYERS, scenes: vec![scene(Pic::Lattice, trf("{} matrix multiplications: every output is a weighted sum of all inputs.", &[&dense]))] });
    }
    if quant > 0 {
        out.push(Lesson { title: L_QUANT, scenes: vec![scene(Pic::Quant, trf("{} quantisation operators: weights are kept as 8-bit integers with a scale, and turned back into real numbers where they are used.", &[&quant]))] });
    }
    let (ctrl, _) = ops_in(f, |o| matches!(o, "If" | "Loop" | "Scan"));
    if ctrl > 0 {
        out.push(Lesson { title: L_CTRL, scenes: vec![scene(Pic::Ops, trf("{} control-flow operators (If, Loop, Scan) run a smaller graph inside the graph: a branch or a loop decided while it runs.", &[&ctrl]))] });
    }
    // Lessons that share a title are one lesson.
    let mut merged: Vec<Lesson> = Vec::new();
    for l in out {
        match merged.iter_mut().find(|m| m.title == l.title) {
            Some(m) => m.scenes.extend(l.scenes),
            None => merged.push(l),
        }
    }
    merged.push(Lesson { title: L_VOUT, scenes: vec![classes_scene(f)] });
    merged
}

/// A transformer stored as a graph: the attention lessons, with what the graph tells.
fn graph_transformer_lessons(f: &Facts) -> Vec<Lesson> {
    let mut out = Vec::new();
    if f.vocab > 0 {
        out.push(Lesson {
            title: L_TOKENS,
            scenes: vec![
                scene(Pic::Tokens, trf("This network reads text as tokens from a vocabulary of {}.", &[&n(f.vocab)])),
                scene(Pic::Lookup, trf("Each token selects one row of the embedding table: {} rows of {} numbers.", &[&n(f.vocab), &n(f.width)])),
            ],
        });
    }
    out.push(attention_lesson(f, f.masked));
    let (norm, _) = ops_in(f, |o| NORM_OPS.contains(&o));
    if norm > 0 {
        out.push(Lesson { title: L_RESID, scenes: vec![scene(Pic::Norm, trf("{} normalisation steps ({}) rescale the numbers that pass through them to a steady range.", &[&norm, &ops_in(f, |o| NORM_OPS.contains(&o)).1.join(", ")]))] });
    }
    let (dense, _) = ops_in(f, |o| matches!(o, "MatMul" | "Gemm"));
    out.push(Lesson { title: L_FFN, scenes: vec![scene(Pic::Lattice, trf("{} matrix multiplications: every output is a weighted sum of all inputs.", &[&dense]))] });
    out.push(Lesson { title: L_VOUT, scenes: vec![classes_scene(f)] });
    out
}

fn file_lesson(f: &Facts) -> Lesson {
    let mut s = vec![scene(Pic::File, trf("This file holds {} parameters in {} tensors, {} on disk, stored as {}.", &[&util::count(f.params), &n(f.tensors as i64), &util::bytes(f.bytes), &f.format]))];
    s.push(scene(Pic::Stack, trf("It is a transformer: {} layers stacked one on top of another, each working on vectors of {} numbers.", &[&n(f.layers), &n(f.width)])));
    Lesson { title: L_FILE, scenes: s }
}

fn attention_lesson(f: &Facts, causal: bool) -> Lesson {
    let mut s = vec![
        scene(Pic::Sweep, tr("In attention, every position sends a query and compares it with the key of every position it may see.")),
        scene(Pic::Weights, tr("The scores are scaled and passed through softmax to form the attention pattern; the output is the weighted sum of the values.")),
    ];
    if causal {
        s.push(scene(Pic::Causal, tr("A causal mask hides the future, so each token can only look back at itself and the tokens before it.")));
    } else {
        s.push(scene(Pic::Causal, tr("This is an encoder, so there is no causal mask: every position sees the whole input in both directions.")));
    }
    let _ = f;
    Lesson { title: L_ATTN, scenes: s }
}

fn heads_lesson(f: &Facts, cache: bool) -> Lesson {
    let mut s = vec![scene(Pic::Heads, trf("Each layer has {} attention heads, and each head works in {} dimensions of its own.", &[&n(f.heads), &n(f.head_dim)]))];
    if f.kv_heads > 0 && f.kv_heads < f.heads {
        s.push(scene(Pic::Groups, trf("Only {} key/value heads are kept: every {} query heads share one. This is grouped-query attention.", &[&n(f.kv_heads), &n(f.heads / f.kv_heads.max(1))])));
    } else {
        s.push(scene(Pic::Groups, tr("Every head has its own queries, keys and values: classic multi-head attention.")));
    }
    if cache {
        s.push(scene(Pic::Cache, trf("While writing, the keys and values of earlier tokens wait in the KV cache: about {} per token for this model.", &[&util::bytes(f.kv_bytes_per_token())])));
    }
    Lesson { title: L_HEADS, scenes: s }
}

fn ffn_lesson(f: &Facts) -> Lesson {
    if f.is_moe() {
        return Lesson {
            title: L_MOE,
            scenes: vec![
                scene(Pic::Experts, trf("Instead of one feed-forward network, each layer holds {} experts, and a router picks {} of them for every token.", &[&n(f.experts), &n(f.experts_used)])),
                scene(Pic::Glyph(Anim::Softmax), tr("The router's scores go through softmax; they choose the top-k experts and weight how their outputs are mixed.")),
                scene(Pic::Ffn, trf("Each expert is a small {} block of width {}, so most of the parameters rest while any one token is processed.", &[&f.act, &n(f.ff)])),
            ],
        };
    }
    let mut s = vec![scene(Pic::Ffn, trf("After attention, the feed-forward network widens each vector from {} to {} numbers, applies {}, and narrows it back.", &[&n(f.width), &n(f.ff), &f.act]))];
    if f.gated {
        s.push(scene(Pic::Swiglu, tr("Its block is gated: one projection, through SiLU, decides how much of another projection passes.")));
    } else {
        s.push(scene(Pic::Activation, tr("The activation function is the non-linear step; without it, all the layers together would be one linear map.")));
    }
    Lesson { title: L_FFN, scenes: s }
}

fn residual_lesson(f: &Facts) -> Lesson {
    let norm = if f.rms { "RMSNorm".to_string() } else { tr("layer norm") };
    Lesson {
        title: L_RESID,
        scenes: vec![
            scene(Pic::Residual, trf("Each layer adds its result to the residual stream instead of replacing it; after {} layers the stream carries all their contributions.", &[&n(f.layers)])),
            scene(Pic::Norm, trf("Before each block a copy of the stream is rescaled with {}, which keeps the numbers in a stable range.", &[&norm])),
        ],
    }
}

fn positions_lesson(f: &Facts) -> Lesson {
    let s = if f.rope {
        vec![
            scene(Pic::Glyph(Anim::Rotary), tr("Attention alone does not know word order. This model uses RoPE: queries and keys are rotated by an angle that grows with the position.")),
            scene(Pic::Rope, trf("Pairs of dimensions turn at different speeds, set by a base (theta) of {}. Its context window is {} tokens.", &[&theta_text(f.rope_theta), &n(f.context)])),
        ]
    } else {
        vec![scene(Pic::Glyph(Anim::Rotary), trf("Attention alone does not know word order, so this model adds a position vector to every token, for up to {} positions.", &[&n(f.context)]))]
    };
    Lesson { title: L_POS, scenes: s }
}

fn output_lesson(f: &Facts) -> Lesson {
    let mut s = vec![scene(Pic::Logits, trf("At the end, the output head turns the last vector into {} logits: one score for every token in the vocabulary.", &[&n(f.vocab)]))];
    if f.tied {
        s.push(scene(Pic::Glyph(Anim::Embed), tr("This model has tied embeddings: the output head is the embedding table itself, used the other way round.")));
    }
    s.push(scene(Pic::Probs, tr("Softmax turns the logits into probabilities. A temperature sharpens or flattens them before the choice.")));
    s.push(scene(Pic::Sampling, tr("Top-k, top-p or min-p sampling trims the unlikely tail, one token is drawn, and it is fed back in to predict the next.")));
    Lesson { title: L_OUT, scenes: s }
}

fn quant_lesson(f: &Facts) -> Option<Lesson> {
    let (name, bits) = f.quant.clone()?;
    Some(Lesson {
        title: L_QUANT,
        scenes: vec![
            scene(Pic::Quant, trf("The weights are stored as {}: about {} bits per weight instead of 16.", &[&name, &format!("{bits:.1}")])),
            scene(Pic::QuantBlocks, trf("They are grouped into small blocks, each with its own scale, so the file takes {} instead of about {} in bf16.", &[&util::bytes(f.bytes), &util::bytes(f.params * 2.0)])),
        ],
    })
}

fn encdec_lesson(f: &Facts, what: &str) -> Lesson {
    Lesson {
        title: L_ENCDEC,
        scenes: vec![
            scene(Pic::EncDec, trf("This is an encoder–decoder model: {} encoder layers read the whole {} at once, then {} decoder layers write the output token by token.", &[&n(f.enc_layers), &what, &n(f.dec_layers)])),
            scene(Pic::Cross, tr("In every decoder layer, cross-attention lets each new token look back at the encoded input.")),
        ],
    }
}

fn tokens_lesson(f: &Facts) -> Lesson {
    Lesson {
        title: L_TOKENS,
        scenes: vec![
            scene(Pic::Tokens, tr("Text first goes through the tokenizer, which cuts it into tokens: whole words, pieces of words or symbols.")),
            scene(Pic::Vocab, trf("The vocabulary has {} tokens. To the model each token is just an id, a whole number from 0 to {}.", &[&n(f.vocab), &n(f.vocab - 1)])),
        ],
    }
}

fn embed_lesson(f: &Facts) -> Lesson {
    Lesson {
        title: L_EMBED,
        scenes: vec![
            scene(Pic::Lookup, trf("Each id selects one row of the embedding table: a vector of {} numbers. The table has {} rows, one per token.", &[&n(f.width), &n(f.vocab)])),
            scene(Pic::Map, tr("Training places tokens that are used in similar ways close together, so directions in this space come to carry meaning.")),
        ],
    }
}

fn network_file(f: &Facts) -> Lesson {
    let fam = f.family.map(super::live_net::family_word).unwrap_or_default();
    Lesson { title: L_FILE, scenes: vec![scene(Pic::NetFile, trf("This is a {} with {} parameters, in a graph of {} operations.", &[&fam.to_lowercase(), &util::count(f.params), &n(f.nodes as i64)]))] }
}

fn classes_scene(f: &Facts) -> Scene {
    if f.classes > 1 {
        scene(Pic::Classes, trf("Last, a fully connected layer turns the features into {} scores, and softmax turns them into probabilities.", &[&n(f.classes as i64)]))
    } else {
        scene(Pic::Classes, tr("Last, a fully connected layer turns the features into the network's output."))
    }
}

fn lessons(f: &Facts) -> Vec<Lesson> {
    let kind = f.kind.unwrap_or(ModelKind::Unknown);
    let mut out = Vec::new();
    match kind {
        ModelKind::Forecaster => {
            out.push(file_lesson(f));
            let pieces = match f.ts_arch.as_str() {
                "PatchTST" | "Chronos-Bolt" => trf("{} does not read values one by one: it cuts the context into patches of {} steps, and each patch becomes one vector, like a word.", &[&f.ts_arch, &f.ts_patch]),
                "Chronos" => trf("Chronos turns numbers into words: it divides the context by its mean absolute value, then gives each value the number of one of {} bins. The model then reads and writes these value tokens like a language model.", &[&f.ts_bins]),
                _ => trf("{} reads one vector per time step: the value itself at several lags (one step ago, one season ago…), calendar features, and the series' scale.", &[&f.ts_arch]),
            };
            out.push(Lesson { title: L_TS_PIECES, scenes: vec![scene(Pic::TsPieces, pieces), scene(Pic::Glyph(Anim::Tokens), tr("Scaling first matters: the same model must forecast sales in units and temperatures in degrees, so every series is brought to a common size and scaled back at the end."))] });
            out.push(Lesson {
                title: L_TS_ATTN,
                scenes: vec![
                    scene(Pic::Glyph(Anim::Attention), tr("Attention lets every piece of the context compare itself with every other piece, so a peak can find the peak one season earlier.")),
                    scene(Pic::TsAttention, tr("Here is where each forecast step looked in this run: the pink bars are the weights over the context, the arcs point at the heaviest pieces.")),
                ],
            });
            out.push(Lesson {
                title: L_TS_PROB,
                scenes: vec![
                    scene(Pic::TsFan, tr("The future is uncertain, so these models give a distribution, not one line: sampled futures, or quantiles. The median is the orange line; the bands hold 80% and 90% of the outcomes.")),
                    scene(Pic::Glyph(Anim::Sampling), tr("A good forecast is sharp and honest: about 80% of real values should fall inside the 80% band. The Benchmark view measures exactly that, with the CRPS.")),
                ],
            });
        }
        ModelKind::Generative => {
            let what = if f.gen_flow { tr("It is a normalising flow: an invertible network that turns pictures into Gaussian noise and back, so it can also say exactly how likely a picture is.") } else { tr("It is the generator of a GAN: trained against a discriminator until its pictures from random noise could pass as real ones.") };
            out.push(Lesson { title: L_FILE, scenes: vec![scene(Pic::File, trf("This file holds {} parameters in {} tensors, {} on disk, stored as {}.", &[&util::count(f.params), &n(f.tensors as i64), &util::bytes(f.bytes), &f.format])), scene(Pic::Stack, trf("{} ({})", &[&what, &f.gen_summary]))] });
            out.push(Lesson { title: L_GEN_NOISE, scenes: vec![scene(Pic::GenGrid, tr("Every picture starts as a list of random numbers, the latent. The same seed gives the same numbers, so the same picture; another seed, another picture."))] });
            let grow = if f.gen_style {
                tr("StyleGAN2 first maps the latent through a small network to a style vector w, then starts from a learned 4×4 block and doubles the size again and again; at every size the style sets the strength of each convolution and noise adds fine detail.")
            } else if f.gen_flow {
                tr("A flow squeezes the picture into more channels at half the size, then mixes it with invertible steps: a normalisation, a 1×1 convolution and a coupling layer that changes half the channels using the other half.")
            } else {
                tr("A DCGAN generator treats the latent as a 1×1 picture with many channels and upsamples it with transposed convolutions, halving the channels and doubling the size each time.")
            };
            out.push(Lesson { title: L_GEN_GROW, scenes: vec![scene(Pic::GenGrow, grow)] });
            out.push(Lesson { title: L_GEN_WALK, scenes: vec![scene(Pic::GenWalk, tr("Points between two latents give pictures between the two pictures. Gaussian latents live near a sphere, so walking along it (spherical interpolation) stays among likely latents."))] });
            if f.gen_flow {
                out.push(Lesson { title: L_GEN_EXACT, scenes: vec![scene(Pic::GenLogdet, tr("Because every step can be undone, the change of variables formula gives the exact log-likelihood: the latent's Gaussian log-density plus every layer's log-determinant. Divided by the number of pixels and by ln 2, it is the bits per dimension."))] });
            }
        }
        ModelKind::Gnn => {
            out.push(Lesson { title: L_FILE, scenes: vec![scene(Pic::File, trf("This file holds {} parameters in {} tensors, {} on disk, stored as {}.", &[&util::count(f.params), &n(f.tensors as i64), &util::bytes(f.bytes), &f.format])), scene(Pic::Stack, trf("It is a graph neural network: {}. Its input is not a sequence or a picture but a graph: nodes with features, and edges between them.", &[&f.gnn_summary]))] });
            out.push(Lesson {
                title: L_GNN_PASS,
                scenes: vec![
                    scene(Pic::GnnPass, tr("Each layer, every node collects the vectors of its neighbours along the edges, combines them with its own, and gets a new vector. Information travels one hop per layer.")),
                    scene(Pic::Glyph(Anim::Mlp), tr("After two layers a node has heard from everything two hops away; that is why a citation network can be classified from a few labelled papers.")),
                ],
            });
            out.push(Lesson {
                title: L_GNN_AGG,
                scenes: vec![
                    scene(Pic::GnnWeights, tr("How the messages are combined is what separates the layer types: GCN weights each neighbour by its degree, GraphSAGE takes a mean or max, GIN a plain sum, and GAT learns an attention weight for every edge.")),
                    scene(Pic::Glyph(Anim::Attention), tr("Attention on edges works like attention over words: the node compares itself with each neighbour, and softmax turns the scores into weights that sum to one.")),
                ],
            });
            out.push(Lesson { title: L_GNN_SMOOTH, scenes: vec![scene(Pic::GnnSmooth, tr("Pass messages too many times and every node ends up with the average of the whole graph: node vectors become alike, and classes blur. This is over-smoothing, and why most GNNs have only two or three layers."))] });
        }
        ModelKind::TextToSpeech if f.sound == "musicgen" => {
            out.push(file_lesson(f));
            out.push(Lesson { title: L_SOUND_TOKENS, scenes: vec![scene(Pic::SoundCodec, tr("MusicGen never writes samples. A neural codec, EnCodec, turns sound into a few rows of whole numbers: each row is a codebook, each column a short frame of time. The first codebook carries the rough sound; each next one codes what the earlier ones left out."))] });
            out.push(Lesson { title: L_SOUND_DELAY, scenes: vec![scene(Pic::SoundDelay, tr("The decoder writes one column of tokens per step, one token per codebook. Codebook k runs k steps behind codebook 0 — the delay pattern — so when it writes its token for a frame, the coarser tokens of that frame are already known."))] });
            out.push(Lesson { title: L_SOUND_GUIDE, scenes: vec![scene(Pic::SoundGuide, tr("At every step the decoder runs twice: once reading the prompt, once with the prompt masked out. The two predictions are mixed — without + strength × (with − without) — which exaggerates whatever the prompt changes."))] });
        }
        ModelKind::TextToSpeech if f.sound == "speecht5" => {
            out.push(file_lesson(f));
            out.push(Lesson { title: L_VOICE, scenes: vec![scene(Pic::VoiceSwap, tr("SpeechT5 reads the text once, then writes the mel spectrogram step by step. Who is speaking is not in the text: a 512-number speaker vector (an x-vector) is joined to every decoder step. Swap the vector and the same words come out in another voice."))] });
        }
        ModelKind::Recommender => {
            out.push(Lesson { title: L_FILE, scenes: vec![scene(Pic::File, trf("This file holds {} parameters in {} tensors, {} on disk, stored as {}.", &[&util::count(f.params), &n(f.tensors as i64), &util::bytes(f.bytes), &f.format])), scene(Pic::Stack, trf("It is a recommender: {}. It ranks items for a user or after a history of items.", &[&f.rec_summary]))] });
            out.push(Lesson { title: L_REC_EMBED, scenes: vec![scene(Pic::RecEmbed, tr("Every item is a learned vector. Items liked by the same people end up close together."))] });
            out.push(Lesson { title: L_REC_DOT, scenes: vec![scene(Pic::RecDot, tr("A score is a dot product of the user and item vectors, plus biases. Each bar is one part of the score."))] });
            out.push(Lesson { title: L_REC_CROSS, scenes: vec![scene(Pic::RecCross, tr("Feature models read fields such as user, item, age and genre. Crosses let pairs of fields interact."))] });
            out.push(Lesson { title: L_REC_ATTEND, scenes: vec![scene(Pic::RecAttend, tr("A sequential recommender reads the history in order; the last position attends over earlier items to score the next one."))] });
        }
        ModelKind::Policy => {
            out.push(file_lesson(f));
            out.push(Lesson {
                title: L_AGENT,
                scenes: vec![
                    scene(Pic::Unroll, tr("A policy plays a game in steps: it reads an observation, picks an action, and the environment answers with the next observation and a reward.")),
                    scene(Pic::Glyph(Anim::Gate), tr("Training made it pick actions that collect the most reward over a whole episode, not just at the next step.")),
                ],
            });
            out.push(Lesson {
                title: L_LAYERS,
                scenes: vec![
                    scene(Pic::Lattice, tr("Its brain is a small stack of fully connected layers: the observation numbers go in, hidden layers mix them, action scores come out.")),
                    scene(Pic::Residual, tr("This is how big each hidden layer's signal is for the first observation of an episode.")),
                    scene(Pic::Activation, tr("Between layers, an activation function such as ReLU keeps the positive signals and sets the rest to zero.")),
                ],
            });
            out.push(Lesson { title: L_VOUT, scenes: vec![scene(Pic::Probs, tr("For that observation, these are the policy's action probabilities (or Q-values turned into probabilities). It takes the best one."))] });
        }
        ModelKind::Network(fam) => {
            out.push(network_file(f));
            match fam {
                Family::Convolutional => {
                    if f.conv3d > 0 {
                        out.push(Lesson { title: L_3D, scenes: vec![scene(Pic::Kernel, trf("{} of its convolutions are 3-D: their kernels slide through time as well as across the picture, so they see motion.", &[&f.conv3d]))] });
                    }
                    out.push(Lesson {
                        title: L_CONV,
                        scenes: vec![
                            scene(Pic::Kernel, trf("A convolution slides small kernels over the picture and computes a weighted sum at every position. This network has {} convolution layers.", &[&n(f.convs as i64)])),
                            scene(Pic::Maps, tr("Each kernel writes a feature map that lights up wherever its pattern was found: edges first, then shapes.")),
                            scene(Pic::Pool, tr("Pooling keeps the strongest response in each small window, halving the map and widening the receptive field.")),
                        ],
                    });
                    out.push(Lesson { title: L_LAYERS, scenes: vec![scene(Pic::Activation, tr("Between layers, an activation function such as ReLU keeps the positive signals and sets the rest to zero.")), classes_scene(f)] });
                }
                Family::Recurrent => {
                    let cell = f.recurrent.first().cloned().unwrap_or_else(|| "RNN".into());
                    let mut s = vec![scene(Pic::Unroll, trf("A recurrent network reads its input one step at a time and carries a hidden state of {} numbers from step to step.", &[&n(f.width)]))];
                    if cell == "LSTM" || cell == "GRU" {
                        s.push(scene(Pic::Gates, trf("It uses {} cells: gates, values between 0 and 1, decide at every step what to forget, what to store and what to pass on.", &[&cell])));
                    }
                    if cell == "LSTM" {
                        s.push(scene(Pic::Glyph(Anim::Gate), tr("The cell state is a long-term lane through time, changed only by gated additions, so memories can last many steps.")));
                    }
                    out.push(Lesson { title: L_RNN, scenes: s });
                    out.push(Lesson { title: L_VOUT, scenes: vec![classes_scene(f)] });
                }
                Family::Autoencoder => {
                    if f.convs > 0 {
                        out.push(Lesson { title: L_CONV, scenes: vec![scene(Pic::Kernel, trf("A convolution slides small kernels over the picture and computes a weighted sum at every position. This network has {} convolution layers.", &[&n(f.convs as i64)]))] });
                    }
                    out.push(Lesson {
                        title: L_BOTTLE,
                        scenes: vec![
                            scene(Pic::Hourglass, tr("The encoder squeezes the input through a narrow bottleneck; the decoder rebuilds the input from that small code.")),
                            scene(Pic::Glyph(Anim::Bottleneck), tr("Training to rebuild the input well forces the code to keep what matters and drop the noise.")),
                        ],
                    });
                }
                Family::Transformer => out.extend(graph_transformer_lessons(f)),
                Family::Other => out.extend(operator_lessons(f)),
                _ => {
                    out.push(Lesson {
                        title: L_LAYERS,
                        scenes: vec![
                            scene(Pic::Lattice, trf("This network is a stack of fully connected layers ({} matrix multiplications): every output is a weighted sum of all inputs.", &[&n(f.dense as i64)])),
                            scene(Pic::Activation, tr("Between layers, an activation function such as ReLU keeps the positive signals and sets the rest to zero.")),
                            classes_scene(f),
                        ],
                    });
                }
            }
        }
        ModelKind::Encoder => {
            out.push(file_lesson(f));
            out.push(tokens_lesson(f));
            out.push(embed_lesson(f));
            out.push(attention_lesson(f, false));
            out.push(heads_lesson(f, false));
            out.push(ffn_lesson(f));
            out.push(residual_lesson(f));
            out.push(positions_lesson(f));
            out.push(Lesson {
                title: L_MASK,
                scenes: vec![
                    scene(Pic::Logits, trf("Trained to fill in hidden words, the masked-word head scores all {} tokens of the vocabulary for the [MASK] position, using the words on both sides.", &[&n(f.vocab)])),
                    scene(Pic::Residual, tr("The masked position's vector is rebuilt layer by layer from its neighbours: this is how big it is after each layer.")),
                ],
            });
            out.push(Lesson {
                title: L_SENT,
                scenes: vec![scene(Pic::Sentences, tr("For search and similarity, the token vectors are pooled into one sentence vector (their mean, or the first token's). Sentences that mean the same land close together."))],
            });
        }
        ModelKind::Translation => {
            out.push(file_lesson(f));
            out.push(tokens_lesson(f));
            out.push(embed_lesson(f));
            out.push(encdec_lesson(f, &tr("source sentence")));
            out.push(attention_lesson(f, false));
            out.push(heads_lesson(f, false));
            out.push(ffn_lesson(f));
            out.push(residual_lesson(f));
            out.push(positions_lesson(f));
            out.push(Lesson {
                title: L_OUT,
                scenes: vec![
                    scene(Pic::Logits, trf("The decoder's output head scores all {} tokens of the vocabulary for the next word of the translation.", &[&n(f.vocab)])),
                    scene(Pic::Beam, tr("Beam search keeps the few most likely partial translations at every step and returns the best whole sentence.")),
                ],
            });
        }
        ModelKind::SpeechToText => {
            out.push(file_lesson(f));
            out.push(Lesson {
                title: L_SOUND,
                scenes: vec![
                    scene(Pic::Spectro, trf("Audio becomes a log-mel spectrogram: {} frequency bands, 100 frames a second, in windows of 30 seconds.", &[&n(f.mel)])),
                    scene(Pic::SoundConv, tr("Two convolutions slide along time and halve its length; each step then becomes one vector for the encoder.")),
                ],
            });
            out.push(encdec_lesson(f, &tr("recording")));
            out.push(attention_lesson(f, false));
            out.push(heads_lesson(f, false));
            out.push(ffn_lesson(f));
            out.push(residual_lesson(f));
            out.push(Lesson {
                title: L_OUT,
                scenes: vec![
                    scene(Pic::Logits, trf("The decoder writes the transcript one token at a time, scoring all {} tokens at each step.", &[&n(f.vocab)])),
                    scene(Pic::Special, tr("Special tokens set the language and the task, and mark the end of the transcript.")),
                ],
            });
        }
        ModelKind::VisionEncoder if f.vlm => {
            out.push(file_lesson(f));
            out.extend(vlm_lessons());
        }
        ModelKind::VisionEncoder => {
            out.push(file_lesson(f));
            out.push(Lesson {
                title: L_PATCHES,
                scenes: vec![
                    scene(Pic::Patches, trf("The picture is cut into patches of {}×{} pixels; each patch is flattened and becomes one token.", &[&f.patch, &f.patch])),
                    scene(Pic::Lookup, trf("A linear projection turns every patch into a vector of {} numbers, the patch embedding.", &[&n(f.width)])),
                ],
            });
            out.push(attention_lesson(f, false));
            out.push(heads_lesson(f, false));
            out.push(ffn_lesson(f));
            out.push(residual_lesson(f));
            out.push(positions_lesson(f));
            out.push(Lesson { title: L_VOUT, scenes: vec![scene(Pic::Pooled, tr("At the end the patch vectors are merged into image embeddings, which a language model or a text encoder can read."))] });
            if f.contrastive {
                out.extend(contrastive_lessons(f));
            }
        }
        ModelKind::ImageGeneration if f.flow => out.extend(flow_lessons()),
        ModelKind::ImageGeneration => out.extend(diffusion_lessons()),
        _ if f.state_lm => {
            out.push(file_lesson(f));
            out.push(tokens_lesson(f));
            out.push(embed_lesson(f));
            out.extend(recurrent_lessons(f));
            if f.rwkv {
                out.push(ffn_lesson(f));
            }
            out.push(residual_lesson(f));
            out.push(output_lesson(f));
            out.extend(quant_lesson(f));
        }
        _ => {
            out.push(file_lesson(f));
            out.push(tokens_lesson(f));
            out.push(embed_lesson(f));
            out.push(attention_lesson(f, true));
            out.push(heads_lesson(f, true));
            out.push(ffn_lesson(f));
            out.push(residual_lesson(f));
            out.push(positions_lesson(f));
            out.push(output_lesson(f));
            out.extend(quant_lesson(f));
        }
    }
    graph_extras(f, &mut out);
    out
}

/// Quantisation and control flow can sit in any family of network: give them their lessons too.
fn graph_extras(f: &Facts, out: &mut Vec<Lesson>) {
    if !matches!(f.family, Some(fam) if fam != Family::Other) {
        return;
    }
    for l in operator_lessons(f) {
        if (l.title == L_QUANT || l.title == L_CTRL) && !out.iter().any(|o| o.title == l.title) {
            let at = out.len().saturating_sub(if out.last().is_some_and(|o| o.title == L_VOUT) { 1 } else { 0 });
            out.insert(at, l);
        }
    }
}

/// How long a scene lasts when it is not read aloud, in scene seconds.
fn duration(text: &str) -> f32 {
    (text.chars().count() as f32 / 15.0 + 3.0).clamp(7.0, 16.0)
}

#[derive(Default, PartialEq, Clone, Copy)]
enum Page {
    #[default]
    Course,
    Glossary,
}

pub struct Tutorial {
    page: Page,
    built: Option<(String, Facts, Vec<Lesson>)>,
    waiting: bool,
    lesson: usize,
    scene: usize,
    t: f32,
    playing: bool,
    speed: usize,
    narrate: bool,
    voice: usize,
    speaker: Speaker,
    spoken: Option<(usize, usize)>,
    finished_at: Option<f32>,
    last_time: f64,
    env_done: bool,
    forced_term: Option<&'static str>,
    hover: Option<(Rect, &'static str)>,
    lines: HashMap<String, Vec<(std::ops::Range<usize>, &'static str)>>,
    search: String,
    selected: usize,
    selected_explicit: bool,
    scrub: bool,
    /// Real numbers for the scenes: the background run, its result, and why there is none.
    measure: Option<(String, crate::jobs::Job<Measured>)>,
    measured: Option<Arc<Measured>>,
    measure_why: Option<String>,
    measured_key: Option<String>,
}

impl Default for Tutorial {
    fn default() -> Self {
        Tutorial { page: Page::Course, built: None, waiting: false, lesson: 0, scene: 0, t: 0.0, playing: true, speed: 1, narrate: false, voice: 0, speaker: Speaker::default(), spoken: None, finished_at: None, last_time: 0.0, env_done: false, forced_term: None, hover: None, lines: HashMap::new(), search: String::new(), selected: 0, selected_explicit: false, scrub: false, measure: None, measured: None, measure_why: None, measured_key: None }
    }
}

impl Tutorial {
    fn lessons(&self) -> &[Lesson] {
        self.built.as_ref().map(|b| &b.2[..]).unwrap_or(&[])
    }

    fn current(&self) -> Option<&Scene> {
        self.lessons().get(self.lesson).and_then(|l| l.scenes.get(self.scene))
    }

    fn go(&mut self, lesson: usize, scene: usize) {
        self.lesson = lesson;
        self.scene = scene;
        self.t = 0.0;
        self.finished_at = None;
        if self.spoken != Some((lesson, scene)) {
            self.speaker.stop();
            self.spoken = None;
        }
    }

    fn next(&mut self) -> bool {
        let Some(l) = self.lessons().get(self.lesson) else { return false };
        if self.scene + 1 < l.scenes.len() {
            self.go(self.lesson, self.scene + 1);
            true
        } else if self.lesson + 1 < self.lessons().len() {
            self.go(self.lesson + 1, 0);
            true
        } else {
            false
        }
    }

    fn prev(&mut self) {
        if self.t > 1.5 {
            self.go(self.lesson, self.scene);
        } else if self.scene > 0 {
            self.go(self.lesson, self.scene - 1);
        } else if self.lesson > 0 {
            let s = self.lessons()[self.lesson - 1].scenes.len().saturating_sub(1);
            self.go(self.lesson - 1, s);
        }
    }

    /// The voices on offer: the service's when it can speak, then the system's.
    fn voices(&self, ctx: &Ctx) -> (Vec<String>, bool) {
        let p = ctx.settings.provider();
        let api = p.kind == crate::settings::ApiKind::OpenAi && !p.key(&ctx.settings).is_empty();
        let mut out = vec![tr("System voice")];
        out.extend(voice::system_voices().into_iter().map(|(n, _)| n));
        if api {
            out.extend(voice::API_VOICES.iter().map(|v| format!("{v} · {}", p.name)));
        }
        (out, api)
    }

    fn how(&self, ctx: &Ctx) -> (How, How) {
        let rate = SPEEDS[self.speed].1;
        let system_list = voice::system_voices();
        let system = |i: usize| How::System { voice: if i == 0 { None } else { system_list.get(i - 1).map(|v| v.0.clone()) }, rate };
        let first_api = 1 + system_list.len();
        if self.voice >= first_api {
            let p = ctx.settings.provider();
            let key = p.key(&ctx.settings);
            if let Some(v) = voice::API_VOICES.get(self.voice - first_api) {
                if p.kind == crate::settings::ApiKind::OpenAi && !key.is_empty() {
                    return (How::Api { base: p.base_url.clone(), key, voice: v.to_string() }, system(0));
                }
            }
        }
        (system(self.voice.min(system_list.len())), system(0))
    }

    fn apply_env(&mut self) {
        if self.env_done || self.built.is_none() || self.waiting {
            return;
        }
        self.env_done = true;
        if let Ok(v) = std::env::var("MODELDIVE_LESSON") {
            let found = v.parse::<usize>().ok().map(|i| i.saturating_sub(1)).or_else(|| self.lessons().iter().position(|l| l.title.eq_ignore_ascii_case(&v) || tr_dyn(l.title).eq_ignore_ascii_case(&v)));
            if let Some(i) = found {
                self.lesson = i.min(self.lessons().len().saturating_sub(1));
            }
        }
        if let Some(s) = std::env::var("MODELDIVE_SCENE").ok().and_then(|v| v.parse::<usize>().ok()) {
            let max = self.lessons().get(self.lesson).map_or(1, |l| l.scenes.len());
            self.scene = s.saturating_sub(1).min(max - 1);
        }
        if let Some(t) = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()) {
            self.t = t;
            self.playing = false;
        }
        if let Ok(id) = std::env::var("MODELDIVE_TERM") {
            if let Some(i) = glossary::TERMS.iter().position(|t| t.id == id) {
                self.forced_term = Some(glossary::TERMS[i].id);
                self.selected = i;
                self.selected_explicit = true;
            }
        }
        if std::env::var("MODELDIVE_TUTORIAL_PAGE").is_ok_and(|v| v == "glossary") {
            self.page = Page::Glossary;
        }
    }

    /// Advance the clock, the voice, and the scene.
    fn tick(&mut self, ui: &mut Ui, ctx: &Ctx) {
        let now = ui.input.time;
        let gap = now - self.last_time;
        // Coming back to the view after a while: speak the scene again from its start.
        if self.last_time > 0.0 && gap > 1.0 {
            self.spoken = None;
            self.finished_at = None;
        }
        let dt = if self.last_time > 0.0 { gap.clamp(0.0, 0.1) as f32 } else { 0.0 };
        self.last_time = now;
        self.speaker.beat();
        let state = self.speaker.poll();
        if !self.playing || ui.state.reduced_motion {
            return;
        }
        ui.state.animating = true;
        self.t += dt * SPEEDS[self.speed].1;
        let Some(text) = self.current().map(|s| s.text.clone()) else { return };
        if self.narrate {
            if self.spoken != Some((self.lesson, self.scene)) {
                let (how, fallback) = self.how(ctx);
                self.speaker.speak(&text, &how, fallback);
                self.spoken = Some((self.lesson, self.scene));
                self.finished_at = None;
            } else if state == State::Finished && self.finished_at.is_none() {
                self.finished_at = Some(self.t);
            }
            // A short breath after the voice ends, and never shorter than the picture needs.
            if let Some(at) = self.finished_at {
                if self.t > at + 0.8 && self.t > 4.0 && !self.next() {
                    self.playing = false;
                }
            }
        } else if self.t >= duration(&text) && !self.next() {
            self.finished_at = Some(self.t);
            self.playing = false;
        }
    }

    /// Run the model once in the background for the scenes' real numbers (one run at a time,
    /// never for a model that does not fit in free memory). Results are kept per model.
    fn measure(&mut self, ctx: &mut Ctx) {
        let Some(m) = ctx.model.as_mut() else {
            self.measure = None;
            self.measured = None;
            self.measure_why = None;
            self.measured_key = None;
            return;
        };
        let key = m.path.display().to_string();
        if self.measured_key.as_deref() != Some(key.as_str()) {
            self.measure = None;
            self.measured = None;
            self.measure_why = None;
            self.measured_key = Some(key.clone());
        }
        if self.measured.is_some() {
            return;
        }
        if let Some(c) = data::cached(&key) {
            self.measured = Some(c);
            return;
        }
        if let Some((_, job)) = self.measure.as_mut() {
            match job.done() {
                None => {}
                Some(Ok(v)) => {
                    let v = Arc::new(v.clone());
                    data::store(&key, v.clone());
                    self.measured = Some(v);
                }
                Some(Err(e)) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
            }
            return;
        }
        if std::env::var("MODELDIVE_TUTORIAL_SKETCH").is_ok() {
            self.measure_why = Some(tr("Sketch: illustrative numbers."));
            return;
        }
        let words = self.built.as_ref().map(|b| b.1.vocab_sample.clone()).unwrap_or_default();
        let bits = self.built.as_ref().and_then(|b| b.1.quant.as_ref().map(|q| q.1));
        match m.kind {
            ModelKind::TextGeneration | ModelKind::Unknown => {
                let bytes = m.summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
                let avail = modeldive_ui::sys::memory_available().unwrap_or(u64::MAX) as f64;
                if m.engine.is_none() && bytes > avail * 0.8 {
                    self.measure_why = Some(trf("Sketch: at {} this model is too large to run here now.", &[&util::bytes(bytes)]));
                    return;
                }
                let Some(e) = m.engine() else {
                    if let crate::EngineState::Failed(e) = m.engine_state() {
                        self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()]));
                    }
                    return;
                };
                // On the model queue: it waits while another view runs the model.
                let job = crate::jobs::Job::spawn_model(move |p| data::measure_lm(&e, bits, &words, p)).named(&tr("Measuring the model for the tutorial"));
                self.measure = Some((key, job));
            }
            // Diffusion: one small run of the pipeline (with the adapters already loaded).
            ModelKind::ImageGeneration => {
                let loras = m.diffusion.as_ref().map(|(l, _)| l.clone()).unwrap_or_default();
                match m.diffusion(&loras) {
                    Runner::Ready(pipe) => {
                        let job = crate::jobs::Job::spawn_model(move |p| super::tutorial_sd::measure(&pipe, p)).named(&tr("Measuring the model for the tutorial"));
                        self.measure = Some((key, job));
                    }
                    Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                    Runner::Loading(..) => {}
                }
            }
            ModelKind::Network(_) => match m.network() {
                Runner::Ready(net) => {
                    let job = crate::jobs::Job::spawn_model(move |p| data::measure_net(&net, p)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Translation | ModelKind::SpeechToText | ModelKind::VisionEncoder => self.measure_seq(m, key),
            ModelKind::TextToSpeech if m.audio_runner_kind().is_some_and(|k| k == "musicgen" || k == "speecht5") => match m.audio() {
                Runner::Ready(a) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_sound::measure(&a)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::TextToSpeech => self.measure_why = Some(tr("Sketch: illustrative numbers.")),
            ModelKind::Forecaster => match m.forecaster() {
                Runner::Ready(fc) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_ts::measure(&fc)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Generative => match m.generative() {
                Runner::Ready(g) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_gen::measure_gen(&g)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Recommender => match m.rec() {
                Runner::Ready(run) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_rec::measure(&run)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Gnn => match m.gnn() {
                Runner::Ready(g) => {
                    let job = crate::jobs::Job::spawn_model(move |_| super::tutorial_gnn::measure(&g)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Policy => match m.policy() {
                Runner::Ready(pol) => {
                    let job = crate::jobs::Job::spawn_model(move |_| data::measure_policy(&pol)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
            ModelKind::Encoder => match m.encoder() {
                Runner::Ready(enc) => {
                    let job = crate::jobs::Job::spawn_model(move |p| super::tutorial_enc::measure_encoder(&enc, p)).named(&tr("Measuring the model for the tutorial"));
                    self.measure = Some((key, job));
                }
                Runner::Failed(e) => self.measure_why = Some(trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()])),
                Runner::Loading(..) => {}
            },
        }
    }

    /// Start the translation, speech or vision run (one model job at a time, memory permitting).
    fn measure_seq(&mut self, m: &mut crate::Opened, key: String) {
        let bytes = m.summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
        // Half-precision weights are widened to 32-bit floats in memory.
        let need = if m.kind == ModelKind::SpeechToText { bytes * 2.0 } else { bytes };
        let avail = modeldive_ui::sys::memory_available().unwrap_or(u64::MAX) as f64;
        let loaded = m.vlm.is_some() || m.translator.is_some() || m.listener.is_some() || m.vision.is_some() || m.vit.is_some() || m.clip.is_some();
        if !loaded && need > avail * 0.8 {
            self.measure_why = Some(trf("Sketch: at {} this model is too large to run here now.", &[&util::bytes(bytes)]));
            return;
        }
        let label = tr("Measuring the model for the tutorial");
        let fail = |e: &str| trf("Sketch: the model could not be run ({}).", &[&e.chars().take(60).collect::<String>()]);
        let job = match m.kind {
            ModelKind::Translation => match m.translator() {
                Runner::Ready(s) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_translation(&s, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            ModelKind::SpeechToText => match m.listener() {
                Runner::Ready(w) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_speech(&w, data_seq::CLIP, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ if m.vlm_model => match m.vlm() {
                Runner::Ready(v) => crate::jobs::Job::spawn_model(move |p| super::tutorial_vlm::measure(&v, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ if m.contrastive => match m.clip() {
                Runner::Ready(c) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_vit(&c.vision, Some(&c), p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ if m.image_classifier => match m.vit() {
                Runner::Ready(v) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_vit(&v, None, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
            _ => match m.vision() {
                Runner::Ready(v) => crate::jobs::Job::spawn_model(move |p| data_seq::measure_vision(&v, p)),
                Runner::Failed(e) => return self.measure_why = Some(fail(&e)),
                _ => return,
            },
        };
        self.measure = Some((key, job.named(&label)));
    }

    fn pending(&self) -> bool {
        self.measured.is_none() && self.measure_why.is_none()
    }

    fn set_playing(&mut self, on: bool) {
        self.playing = on;
        if !on {
            self.speaker.stop();
            self.spoken = None;
        } else if self.spoken.is_none() {
            // Restart the voice (and the scene) when resuming.
            self.t = if self.narrate { 0.0 } else { self.t };
        }
    }
}

impl View for Tutorial {
    fn name(&self) -> &'static str {
        mark("Tutorial")
    }
    fn group(&self) -> &'static str {
        mark("Learn")
    }
    fn hint(&self) -> &'static str {
        mark("An animated course about the open model, built from its own numbers, with a glossary of every term")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        self.speaker.stop();
        *self = Tutorial::default();
    }
    fn busy(&self) -> bool {
        self.measure.as_ref().is_some_and(|(_, j)| j.result.is_none())
    }

    fn context(&self, _ctx: &Ctx) -> String {
        let Some((_, f, lessons)) = self.built.as_ref() else { return "Tutorial view: the course is being prepared.".into() };
        let list: Vec<String> = lessons.iter().enumerate().map(|(i, l)| format!("{}. {}", i + 1, l.title)).collect();
        let mut s = format!("Tutorial view (an animated course about this model, kind {:?}). Lessons: {}. ", f.kind.unwrap_or(ModelKind::Unknown), list.join("; "));
        if self.page == Page::Glossary {
            s.push_str(&format!("Showing the glossary ({} terms); selected: {}.", glossary::TERMS.len(), glossary::TERMS.get(self.selected).map_or("", |t| t.name)));
        } else if let (Some(l), Some(sc)) = (lessons.get(self.lesson), self.current()) {
            s.push_str(&format!("Now on lesson {} \"{}\", scene {} of {}{}. Narration: \"{}\"", self.lesson + 1, l.title, self.scene + 1, l.scenes.len(), if self.playing { ", playing" } else { ", paused" }, sc.text));
        }
        s
    }

    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "open_lesson" => {
                let name = args.get("name").and_then(Json::as_str).unwrap_or("").to_lowercase();
                let found = self.lessons().iter().position(|l| {
                    let (a, b) = (l.title.to_lowercase(), tr_dyn(l.title).to_lowercase());
                    !name.is_empty() && (a.contains(&name) || b.contains(&name) || name.contains(&a))
                });
                let found = found.or_else(|| name.parse::<usize>().ok().map(|i| i.saturating_sub(1)).filter(|i| *i < self.lessons().len()));
                match found {
                    Some(i) => {
                        self.page = Page::Course;
                        self.go(i, 0);
                        self.playing = true;
                        Some(format!("Opened lesson {} \"{}\".", i + 1, self.lessons()[i].title))
                    }
                    None => Some(format!("No lesson matches \"{name}\". Lessons: {}", self.lessons().iter().map(|l| l.title).collect::<Vec<_>>().join(", "))),
                }
            }
            "glossary" => {
                self.page = Page::Glossary;
                Some("Showing the glossary.".into())
            }
            "open_term" => {
                let name = args.get("name").and_then(Json::as_str).unwrap_or("").to_lowercase();
                let i = glossary::TERMS.iter().position(|t| t.id == name || t.name.to_lowercase() == name)?;
                self.page = Page::Glossary;
                self.selected = i;
                self.selected_explicit = true;
                Some(format!("Showing \"{}\" in the glossary.", glossary::TERMS[i].name))
            }
            _ => None,
        }
    }

    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("glossary", mark("Show the glossary"), "Show the Tutorial's glossary of terms."),
            A::new("open_lesson", mark("Open a lesson"), "Open a Tutorial lesson by title (or part of it) or by number, and play it.").str("name", "Lesson title, part of it, or its number from 1.").req(),
            A::new("open_term", mark("Open a glossary term"), "Show one glossary term's card.").str("name", "The term's id or name, e.g. attention or logit lens.").req(),
        ]
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(id) = target.term.as_deref() {
            if id.is_empty() {
                self.page = Page::Glossary;
                self.set_playing(false);
            } else if let Some(i) = glossary::TERMS.iter().position(|t| t.id == id) {
                self.page = Page::Glossary;
                self.selected = i;
                self.selected_explicit = true;
                self.set_playing(false);
            }
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let key = ctx
            .model
            .as_ref()
            .map(|m| format!("{}|{}", m.path.display(), crate::lang::code()))
            .unwrap_or_else(|| format!("starter|{}", crate::lang::code()));
        if self.built.as_ref().map(|b| &b.0) != Some(&key) || self.waiting {
            let (f, waiting) = Facts::read(ctx).unwrap_or_else(|| (Facts::starter_transformer(), false));
            let l = lessons(&f);
            let same = self.built.as_ref().is_some_and(|b| b.0 == key);
            self.waiting = waiting;
            self.lesson = self.lesson.min(l.len().saturating_sub(1));
            if !same {
                self.scene = 0;
            }
            self.scene = self.scene.min(l.get(self.lesson).map_or(1, |l| l.scenes.len()) - 1);
            self.built = Some((key, f, l));
            self.lines.clear();
        }
        self.apply_env();
        self.measure(ctx);
        let name = self.built.as_ref().map(|b| b.1.name.clone()).unwrap_or_default();
        let body = header(ui, r, &tr("Tutorial"), &trf("A short animated course about {}, told with its own numbers. Hover an underlined word for its explanation.", &[&name]));
        // The Tutorial draws its own term cards (in the stage's colours), so adopt any header-subtitle term hover/click.
        self.hover = crate::components::terms::take_hover();
        if let Some(term) = crate::components::terms::take_click() {
            if let Some(idx) = glossary::TERMS.iter().position(|t| t.id == term) {
                self.page = Page::Glossary;
                self.selected = idx;
                self.selected_explicit = true;
                self.set_playing(false);
            }
        }

        // Top control row (responsive so controls never collide on compact 680×500 windows).
        let compact_bar = body.w < 680.0;
        let row = Rect::new(body.x, body.y, body.w, 28.0);
        let seg_w = 210.0f32.min(row.w);
        if let Some(i) = super::segmented(ui, ui.at(row, 0.0, seg_w, row.y, 28.0), &[mark("Course"), mark("Glossary")], self.page as usize) {
            self.page = if i == 0 { Page::Course } else { Page::Glossary };
            if self.page == Page::Glossary {
                self.set_playing(false);
            }
        }
        let (names, _) = self.voices(ctx);
        self.voice = self.voice.min(names.len().saturating_sub(1));
        let nl = tr("Narrate");
        let nw = ui.text_width(&nl, 13.0, Font::Regular) + 30.0;
        if !compact_bar {
            let vw = 210.0f32.min((row.w - seg_w - nw - 60.0).max(120.0));
            let dd = ui.at(row, row.w - vw, vw, row.y, 28.0);
            if let Some(i) = ui.dropdown(id("tutorial-voice"), dd, &names, self.voice) {
                self.voice = i;
                self.speaker.stop();
                self.spoken = None;
            }
            let mut on = self.narrate;
            if ui.checkbox(ui.at(row, row.w - vw - 14.0 - nw, nw, row.y + 2.0, 24.0), &nl, &mut on) {
                self.narrate = on;
                self.speaker.stop();
                self.spoken = None;
                self.finished_at = None;
                if on {
                    self.t = 0.0;
                    self.playing = true;
                }
            }
            if let Some(e) = self.speaker.error.clone() {
                let short: String = e.chars().take(40).collect();
                let text = trf("Voice service failed ({}); using the system voice.", &[&short]);
                let ew = (ui.text_width(&text, 11.0, Font::Regular) + 8.0).min((row.w - vw - 28.0 - nw - seg_w - 20.0).max(80.0));
                if ew >= 80.0 {
                    let at = ui.at(row, row.w - vw - 28.0 - nw - ew, ew, row.y + 4.0, 20.0);
                    ui.label(at, &text, 11.0, Font::Regular, ui.theme.warning);
                    ui.tooltip(at, e);
                }
            }
            // Ask the assistant about the scene on screen when space permits.
            if self.page == Page::Course {
                let pw = crate::components::ask::width(ui);
                if seg_w + 12.0 + pw + 16.0 < row.w - vw - 14.0 - nw {
                    if let Some((l, sc)) = self.lessons().get(self.lesson).and_then(|l| l.scenes.get(self.scene).map(|sc| (l.title, sc.text.clone()))) {
                        let data = format!("tutorial lesson {} \"{}\", scene {}\nnarration: {}", self.lesson + 1, l, self.scene + 1, sc);
                        crate::components::ask::pill(ui, ui.at(row, seg_w + 12.0, pw, row.y + 3.0, 22.0), &tr("Explain this scene in more depth."), &trf("scene {}", &[&(self.scene + 1)]), &data);
                    }
                }
            }
        } else if row.w - seg_w - 10.0 >= nw {
            let mut on = self.narrate;
            if ui.checkbox(ui.at(row, row.w - nw, nw, row.y + 2.0, 24.0), &nl, &mut on) {
                self.narrate = on;
                self.speaker.stop();
                self.spoken = None;
                self.finished_at = None;
                if on {
                    self.t = 0.0;
                    self.playing = true;
                }
            }
        }
        let rest = body.pad(0.0, 40.0, 0.0, 0.0);
        if self.waiting {
            working(ui, rest, &tr("Loading the network"), 0.3);
            ui.state.animating = true;
            return;
        }
        match self.page {
            Page::Course => {
                self.tick(ui, ctx);
                self.course(ui, rest);
            }
            Page::Glossary => {
                self.speaker.beat();
                self.speaker.poll();
                self.glossary_page(ui, ctx, rest);
            }
        }
        // The hovered term's card, over everything (honours Settings → Hover explanations).
        let ct = self.clock(ui);
        if ctx.settings.hover_explanations {
            if let Some((rect, term)) = self.hover {
                if let Some(t) = glossary::get(term) {
                    glossary::term_card(ui, rect, t, ct);
                }
            }
        }
    }
}

impl Tutorial {
    /// Time for looping pictures outside the scene clock (cards, the glossary).
    fn clock(&self, ui: &Ui) -> f32 {
        if ui.input.time > 0.0 {
            ui.input.time as f32
        } else {
            self.t
        }
    }

    fn course(&mut self, ui: &mut Ui, r: Rect) {
        let th = ui.theme.clone();
        let list_w = (r.w * 0.30).clamp(146.0, 236.0);
        let (list, main) = ui.lead(r, list_w);
        let main = if ui.state.rtl { main.pad(0.0, 0.0, 16.0, 0.0) } else { main.pad(16.0, 0.0, 0.0, 0.0) };
        // Lessons (scrollable so 10+ lesson courses and compact panes never clip).
        ui.label(ui.at(list, 4.0, list.w - 8.0, list.y, 18.0), &tr("Lessons").to_uppercase(), 10.5, Font::Bold, th.muted);
        let mut chosen = None;
        let titles: Vec<(&'static str, usize)> = self.lessons().iter().map(|l| (l.title, l.scenes.len())).collect();
        let cur_lesson = self.lesson;
        let cur_scene = self.scene;
        let list_area = Rect::new(list.x, list.y + 24.0, list.w, (list.h - 24.0).max(40.0));
        ui.scroll(id("tutorial-lessons"), list_area, |ui, a| {
            let mut y = a.y;
            let iw = (a.w - 8.0).max(60.0);
            for (i, (title, scenes)) in titles.iter().enumerate() {
                let on = i == cur_lesson;
                let text = tr_dyn(title);
                let lines = ui.text.wrap(&text, (iw - 46.0).max(40.0), 13.0, if on { Font::Medium } else { Font::Regular }, ui.canvas.scale).len().max(1);
                let h = 12.0 + lines as f32 * 18.0 + if on { 14.0 } else { 0.0 };
                let item = Rect::new(a.x, y, iw, h);
                if y + h >= list_area.y && y <= list_area.bottom() {
                    if on {
                        ui.canvas.fill_round_rect(item, 8.0, th.series.with_alpha(if th.dark { 0.2 } else { 0.1 }));
                    } else if ui.hover(item) {
                        ui.canvas.fill_round_rect(item, 8.0, th.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let badge = ui.at(item, 8.0, 22.0, y + 8.0, 22.0);
                    ui.canvas.fill_circle(badge.x + 11.0, badge.y + 11.0, 11.0, if on { th.series_strong } else { th.grid });
                    ui.label_center(badge, &(i + 1).to_string(), 11.0, Font::Bold, if on { Color::WHITE } else { th.ink2 });
                    ui.paragraph(ui.at(item, 38.0, (item.w - 46.0).max(30.0), y + 6.0, h), &text, 13.0, if on { Font::Medium } else { Font::Regular }, if on { th.series_strong } else { th.ink });
                    if on {
                        for s in 0..*scenes {
                            let dot = ui.at(item, 38.0 + s as f32 * 14.0, 8.0, item.bottom() - 16.0, 8.0);
                            let col = if s < cur_scene { th.series } else if s == cur_scene { th.series_strong } else { th.grid };
                            ui.canvas.fill_circle(dot.x + 4.0, dot.y + 4.0, if s == cur_scene { 4.0 } else { 3.0 }, col);
                        }
                    }
                    if ui.clicked(item) {
                        chosen = Some(i);
                    }
                }
                y += h + 4.0;
            }
            y - a.y
        });
        if let Some(i) = chosen {
            self.go(i, 0);
            self.playing = true;
        }

        // The stage.
        ui.canvas.fill_round_rect(main, 12.0, c(BG));
        let (strip, rest) = main.take_top(34.0);
        let (controls, rest) = rest.take_bottom(46.0);
        let Some(lesson) = self.lessons().get(self.lesson) else { return };
        let title = tr_dyn(lesson.title);
        let count = lesson.scenes.len();
        let (pic_kind, text) = match lesson.scenes.get(self.scene) {
            Some(s) => (s.pic, s.text.clone()),
            None => return,
        };
        let narr_lines = ui.text.wrap(&text, (rest.w - 56.0).clamp(160.0, 1000.0), 16.0, Font::Regular, ui.canvas.scale).len().max(1);
        let narr_h = (narr_lines as f32 * (16.0 * 1.55) + 26.0).clamp(88.0, (rest.h * 0.44).max(88.0));
        let (narr, pic) = rest.take_bottom(narr_h);
        // The strip: where we are, and the model's key numbers.
        let head = format!("{} · {}", title, trf("scene {} of {}", &[&(self.scene + 1), &count]));
        ui.label(ui.at(strip, 16.0, strip.w * 0.55, strip.y + 8.0, 20.0), &head, 12.0, Font::Bold, c(INK));
        let facts = self.built.as_ref().map(|b| b.1.clone()).unwrap_or_default();
        let chips = chips(&facts);
        let mut dx = 16.0;
        for (k, v) in chips.iter().rev() {
            let v = &numeric(v);
            let kw = ui.text_width(k, 10.5, Font::Mono);
            let vw = ui.text_width(v, 11.5, Font::Mono);
            let w = kw + vw + 6.0;
            if dx + w > strip.w * 0.42 {
                break;
            }
            let at = ui.at(strip, strip.w - dx - w, w, strip.y + 9.0, 18.0);
            ui.text.draw(ui.canvas, k, at.x, at.y + 13.0, 10.5, Font::Mono, c(MUTED));
            ui.text.draw(ui.canvas, v, at.x + kw + 6.0, at.y + 13.0, 11.5, Font::Mono, c(INK));
            dx += w + 18.0;
        }
        ui.canvas.fill_rect(Rect::new(strip.x + 12.0, strip.bottom() - 1.0, strip.w - 24.0, 1.0), white(0.06));

        // The picture.
        let area = if uses_data(pic_kind, &facts) { pic.inset(24.0).pad(0.0, 18.0, 0.0, 0.0) } else { pic.inset(24.0) };
        ui.canvas.push_clip(pic);
        let measured = self.measured.clone();
        let m = measured.as_deref().filter(|m| has_data(pic_kind, m));
        draw_pic(ui, area, pic_kind, self.t, &facts, m);
        ui.canvas.pop_clip();
        // Say which numbers are measured and which are a sketch.
        if uses_data(pic_kind, &facts) {
            let (text, col) = match (m, &self.measure_why) {
                _ if pic_kind == Pic::Quant && facts.file_quant.is_some() => (tr("Read from this file's quantised weights"), c(TEAL)),
                (Some(m), _) if m.seq.as_ref().is_some_and(|s| s.kind == data_seq::SeqKind::Speech) => (tr("Measured on this model, with a short recording of speech"), c(TEAL)),
                (Some(m), _) => (if m.picture.is_some() && matches!(pic_kind, Pic::Kernel | Pic::Maps | Pic::Pool | Pic::Patches) { tr("Measured on this model, with a generated test picture") } else if m.tokens.is_empty() || matches!(pic_kind, Pic::Map | Pic::Quant) { tr("Measured on this model") } else { trf("Measured on this model: \"{}\"", &[&sample_text(m).trim()]) }, c(TEAL)),
                (None, Some(why)) => (why.clone(), c(MUTED)),
                (None, None) if self.pending() && measured.is_none() => (tr("Sketch: measuring the model…"), c(GOLD)),
                (None, None) => (tr("Sketch: illustrative numbers."), c(MUTED)),
            };
            let w = (ui.text_width(&text, 11.0, Font::Regular) + 30.0).min(pic.w - 24.0);
            let b = ui.at(pic, pic.w - 12.0 - w, w, pic.y + 8.0, 20.0);
            ui.canvas.fill_round_rect(b, 10.0, white(0.06));
            ui.canvas.fill_circle(if ui.state.rtl { b.right() - 10.0 } else { b.x + 10.0 }, b.y + 10.0, 3.0, col);
            ui.text.draw_in(ui.canvas, &text, b.pad(if ui.state.rtl { 6.0 } else { 18.0 }, 0.0, if ui.state.rtl { 18.0 } else { 6.0 }, 0.0), 11.0, Font::Regular, c(INK).with_alpha(0.85), if ui.state.rtl { 1.0 } else { 0.0 });
            if self.pending() {
                ui.state.animating = true;
            }
        }

        // The narration, with glossary words underlined.
        ui.canvas.fill_rect(Rect::new(narr.x + 12.0, narr.y, narr.w - 24.0, 1.0), white(0.06));
        let text_r = narr.pad(28.0, 14.0, 28.0, 8.0);
        let reveal = if ui.state.reduced_motion || !self.playing { 1.0 } else { 0.78 + 0.22 * phase(self.t, 0.0, 0.35, Ease::OutCubic) };
        let text_w = text_r.w.min(1000.0);
        let text_x = if ui.state.rtl { text_r.right() - text_w } else { text_r.x };
        self.narration(ui, Rect::new(text_x, text_r.y + 4.0 * (1.0 - reveal), text_w, text_r.h), &text, reveal);

        // Controls.
        self.controls(ui, controls.pad(16.0, 6.0, 16.0, 12.0));
        if let Some(id) = self.forced_term {
            if self.hover.is_none() {
                let anchor = Rect::new(main.x + main.w / 2.0 - 40.0, narr.y - 6.0, 80.0, 1.0);
                self.hover = Some((anchor, id));
            }
        }
    }

    fn narration(&mut self, ui: &mut Ui, r: Rect, text: &str, alpha: f32) {
        let size = 16.0;
        let lh = size * 1.55;
        let lines = ui.text.wrap(text, r.w, size, Font::Regular, ui.canvas.scale);
        let rtl = ui.state.rtl;
        for (i, line) in lines.iter().enumerate() {
            let y = r.y + i as f32 * lh;
            let right_to_left = |c: char| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF);
            let line_rtl = rtl && line.chars().any(right_to_left);
            let shown = if line_rtl { format!("\u{200F}{line}") } else { line.clone() };
            let lw = ui.text_width(&shown, size, Font::Regular);
            let x0 = if rtl { r.right() - lw } else { r.x };
            ui.text.draw(ui.canvas, &shown, x0, y + size * 1.1, size, Font::Regular, c(INK).with_alpha(alpha));
            let terms = self.lines.entry(line.clone()).or_insert_with(|| glossary::find_terms(line)).clone();
            let shift = shown.len() - line.len();
            for (range, term) in terms {
                // Where the term was really drawn (bidi-aware), else measured from the prefix.
                let pieces = ui.text.span(&shown, range.start + shift..range.end + shift, size, Font::Regular, ui.canvas.scale).filter(|p| !p.is_empty()).unwrap_or_else(|| {
                    let before = ui.text_width(&line[..range.start], size, Font::Regular);
                    let w = ui.text_width(&line[range.clone()], size, Font::Regular);
                    vec![if line_rtl { (lw - before - w, lw - before) } else { (before, before + w) }]
                });
                for (l, r) in pieces {
                let (x, w) = (x0 + l, r - l);
                let hit = Rect::new(x, y, w, lh);
                let hot = ui.hover(hit) || self.forced_term == Some(term);
                ui.canvas.fill_rect(Rect::new(x, y + size * 1.32, w, if hot { 2.0 } else { 1.2 }), c(TEAL).with_alpha(alpha * if hot { 1.0 } else { 0.7 }));
                if ui.hover(hit) {
                    ui.set_cursor(Cursor::Hand);
                    self.hover = Some((hit, term));
                    if ui.input.pressed {
                        if let Some(idx) = glossary::TERMS.iter().position(|t| t.id == term) {
                            self.page = Page::Glossary;
                            self.selected = idx;
                            self.selected_explicit = true;
                            self.set_playing(false);
                        }
                    }
                } else if self.forced_term == Some(term) && self.hover.is_none() {
                    self.hover = Some((hit, term));
                }
                }
            }
        }
    }

    fn controls(&mut self, ui: &mut Ui, r: Rect) {
        use crate::components::playback::{transport, Event, Transport};
        let Some(lesson) = self.lessons().get(self.lesson) else { return };
        // The rail: every scene of the lesson, as long as it takes to say.
        let durs: Vec<f32> = lesson.scenes.iter().map(|s| duration(&s.text)).collect();
        let scenes = lesson.scenes.len();
        let d = durs.get(self.scene).copied().unwrap_or(1.0).max(1e-3);
        let speeds: Vec<String> = SPEEDS.iter().map(|s| s.0.to_string()).collect();
        let bar = Transport {
            playing: self.playing,
            position: self.scene as f32 + (self.t / d).clamp(0.0, 1.0),
            len: scenes,
            speeds: &speeds,
            speed: self.speed,
            start: false,
            ticks: None,
            segments: Some(&durs),
            tip: None,
            count: format!("{} / {}", self.scene + 1, scenes),
            extra_w: 0.0,
            ink: c(INK),
            accent: c(TEAL),
        };
        let wid = id("tutorial-rail");
        let was_scrubbing = self.scrub;
        let (events, _) = transport(ui, Rect::new(r.x, r.y, r.w, 28.0), wid, &bar);
        self.scrub = ui.state.active == Some(wid);
        for e in events {
            match e {
                Event::Back => self.prev(),
                Event::Next => {
                    self.next();
                }
                Event::Toggle => {
                    let playing = self.playing;
                    if !playing && self.scene + 1 >= scenes && self.lesson + 1 >= self.lessons().len() && self.finished_at.is_some() {
                        self.go(0, 0);
                    }
                    self.set_playing(!playing);
                }
                Event::Speed(k) => self.speed = k,
                Event::Seek(p) => {
                    let i = (p.floor() as usize).min(scenes.saturating_sub(1));
                    if i != self.scene {
                        self.go(self.lesson, i);
                    }
                    self.t = (p - i as f32).clamp(0.0, 1.0) * durs.get(i).copied().unwrap_or(0.0);
                    self.speaker.stop();
                    self.spoken = None;
                    ui.state.animating = true;
                }
                Event::Start => self.go(self.lesson, 0),
            }
        }
        if was_scrubbing && !self.scrub && self.narrate {
            // Read the scene from its start after a scrub.
            self.spoken = None;
            self.t = 0.0;
        }
    }

    fn glossary_page(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let th = ui.theme.clone();
        let list_w = (r.w * 0.32).clamp(220.0f32.min(r.w * 0.44), 336.0);
        let (list, main) = ui.lead(r, list_w);
        let main = if ui.state.rtl { main.pad(0.0, 0.0, 16.0, 0.0) } else { main.pad(16.0, 0.0, 0.0, 0.0) };
        ui.text_field(id("glossary-search"), Rect::new(list.x, list.y, list.w, 30.0), &mut self.search, &tr("Search the glossary"));
        let q = self.search.to_lowercase();
        let shown: Vec<usize> = (0..glossary::TERMS.len())
            .filter(|&i| {
                let t = &glossary::TERMS[i];
                q.is_empty() || glossary::name(t).to_lowercase().contains(&q) || t.name.to_lowercase().contains(&q) || tr_dyn(t.short).to_lowercase().contains(&q)
            })
            .collect();
        let mut sorted = shown.clone();
        sorted.sort_by_key(|&i| glossary::name(&glossary::TERMS[i]).to_lowercase());
        if !self.selected_explicit && !sorted.is_empty() {
            self.selected = sorted[0];
            self.selected_explicit = true;
        }
        let count = trf("{} terms", &[&sorted.len()]);
        ui.label(Rect::new(list.x, list.y + 36.0, list.w, 16.0), &count, 11.0, Font::Regular, th.muted);
        ui.canvas.fill_rect(
            Rect::new(list.x, list.y + 55.0, list.w, 1.0),
            th.border.with_alpha(if th.dark { 0.45 } else { 0.55 }),
        );
        let area = Rect::new(list.x, list.y + 62.0, list.w, (list.h - 62.0).max(40.0));
        let mut pick = None;
        let selected = self.selected;
        let card_h = 58.0;
        let card_gap = 7.0;
        ui.scroll(id("glossary-list"), area, |ui, a| {
            let mut y = a.y;
            let cw = (a.w - 10.0).max(120.0);
            for &i in &sorted {
                let t = &glossary::TERMS[i];
                let row = Rect::new(a.x, y, cw, card_h);
                if y + card_h >= area.y && y <= area.bottom() {
                    let on = i == selected;
                    let hov = ui.hover(row);
                    let pressed = hov && ui.input.down;
                    let (topic_raw, col) = glossary_anim_meta(t.anim, th.dark);

                    // Subtle ambient drop shadow for physical card separation.
                    let sh_dy = if pressed { 0.5 } else if on || hov { 1.8 } else { 1.2 };
                    let sh_a = if on || hov {
                        if th.dark { 0.30 } else { 0.065 }
                    } else if th.dark {
                        0.20
                    } else {
                        0.04
                    };
                    ui.canvas.fill_round_rect(
                        Rect::new(row.x + 0.5, row.y + sh_dy, row.w - 1.0, row.h),
                        9.0,
                        Color::BLACK.with_alpha(sh_a),
                    );

                    // Pro rounded card surface + semantic border + leading accent rail.
                    let mut bg = if on {
                        th.surface.mix(col, if th.dark { 0.16 } else { 0.07 })
                    } else if hov {
                        th.surface.mix(col, if th.dark { 0.08 } else { 0.035 })
                    } else {
                        th.surface
                    };
                    if pressed {
                        bg = bg.mix(th.ink, if th.dark { 0.06 } else { 0.03 });
                    }
                    let bd = if on {
                        col.with_alpha(if th.dark { 0.80 } else { 0.62 })
                    } else if hov {
                        col.with_alpha(if th.dark { 0.48 } else { 0.42 })
                    } else {
                        th.border.with_alpha(if th.dark { 0.48 } else { 0.70 })
                    };
                    ui.canvas.fill_round_rect(row, 9.0, bg);
                    ui.canvas.stroke_round_rect(row, 9.0, if on { 1.35 } else if hov { 1.1 } else { 1.0 }, bd);
                    if on {
                        let bar = ui.at(row, 2.5, 3.2, row.y + 9.0, row.h - 18.0);
                        ui.canvas.fill_round_rect(bar, 1.6, col);
                    } else if hov {
                        let bar = ui.at(row, 2.5, 2.2, row.y + 13.0, row.h - 26.0);
                        ui.canvas.fill_round_rect(bar, 1.1, col.with_alpha(0.45));
                    }

                    // Machined 32x32 pure-vector concept icon badge on the leading edge.
                    let icon_r = ui.at(row, 10.0, 32.0, row.y + (row.h - 32.0) * 0.5, 32.0);
                    draw_glossary_icon(ui.canvas, icon_r, t.anim, col, on, th.dark);

                    // Top line: term name (leading) + semantic topic pill (trailing).
                    let tx = 50.0;
                    let avail_w = (row.w - tx - 10.0).max(40.0);
                    let topic_lbl = tr_dyn(topic_raw);
                    let topic_w = (ui.text_width(&topic_lbl, 9.0, Font::Medium) + 12.0).min(avail_w * 0.40);
                    let show_topic = avail_w >= topic_w + 56.0;
                    let title_w = if show_topic { (avail_w - topic_w - 6.0).max(36.0) } else { avail_w };
                    let title_font = if on { Font::Bold } else { Font::Medium };
                    let name_txt = glossary_ellipsize(ui, &glossary::name(t), title_w, 12.5, title_font);
                    ui.label(
                        ui.at(row, tx, title_w, row.y + 9.0, 16.0),
                        &name_txt,
                        12.5,
                        title_font,
                        if on { col } else { th.ink },
                    );

                    if show_topic {
                        let pr = ui.at(row, tx + avail_w - topic_w, topic_w, row.y + 9.0, 16.0);
                        ui.canvas.fill_round_rect(
                            pr,
                            4.5,
                            col.with_alpha(if on { if th.dark { 0.28 } else { 0.16 } } else if th.dark { 0.16 } else { 0.095 }),
                        );
                        let ptxt = glossary_ellipsize(ui, &topic_lbl, topic_w - 8.0, 9.0, Font::Medium);
                        ui.label_center(pr, &ptxt, 9.0, Font::Medium, col);
                    }

                    // Bottom line: concise 1-line plain-English definition.
                    let short_txt = glossary_ellipsize(ui, &tr_dyn(t.short), avail_w, 10.5, Font::Regular);
                    ui.label(
                        ui.at(row, tx, avail_w, row.y + 30.0, 15.0),
                        &short_txt,
                        10.5,
                        Font::Regular,
                        th.ink2.with_alpha(if th.dark { 0.84 } else { 0.78 }),
                    );

                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(row) | ui.a11y_control(modeldive_ui::a11y::Role::Button, row, &glossary::name(t), on) {
                        pick = Some(i);
                    }
                }
                y += card_h + card_gap;
            }
            y - a.y + 4.0
        });
        if let Some(i) = pick {
            self.selected = i;
            self.selected_explicit = true;
        }
        // The chosen term, large (scrollable on compact panes so formula & related chips never clip).
        let Some(term) = glossary::TERMS.get(self.selected) else { return };
        let (detail_topic, detail_col) = glossary_anim_meta(term.anim, th.dark);
        ui.canvas.fill_round_rect(main, 12.0, c(BG));
        let inner = main.inset(24.0);
        let anim_t = self.clock(ui);
        let mut next_selected = None;
        ui.scroll(id("glossary-detail"), inner, |ui, a| {
            let w = (a.w - 10.0).clamp(160.0, 820.0);
            let col = ui.at(a, 0.0, w, a.y, a.h);
            let mut y = col.y;
            // The view that shows this idea on the open model.
            let mut title_w = w;
            if let Some(view) = crate::components::terms::view_for(term.id).filter(|v| ctx.views_here.contains(v)) {
                let label = trf("See it in {}", &[&tr_dyn(crate::shell::sidebar::display_name(view))]);
                let bw = ui.text_width(&label, 12.0, Font::Medium) + 24.0;
                let b = ui.at(col, w - bw, bw, y + 4.0, 26.0);
                let hot = ui.hover(b);
                ui.canvas.fill_round_rect(b, 13.0, c(TEAL).with_alpha(if hot { 0.28 } else { 0.14 }));
                ui.label_center(b, &label, 12.0, Font::Medium, c(TEAL));
                if hot {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(b) {
                    ctx.open_in(view, crate::workspace::Target::new().term(term.id));
                }
                title_w = (w - bw - 10.0).max(60.0);
            }
            // Ask the assistant about the term (with model numbers if a model is open).
            let pw = crate::components::ask::width(ui);
            let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            let ask_prompt = if model.is_empty() {
                tr("Explain this term simply with a concrete example.")
            } else {
                tr("Explain this term with the open model's own numbers.")
            };
            let data = format!("glossary term: {}\nshort: {}\nlong: {}\nformula: {}\nopen model: {model}", glossary::name(term), term.short, term.long, term.formula);
            crate::components::ask::pill(ui, ui.at(col, (title_w - pw).max(0.0), pw, y + 6.0, 22.0), &ask_prompt, &glossary::name(term), &data);
            title_w = (title_w - pw - 8.0).max(60.0);

            // Matching glowing concept icon badge beside the large term heading.
            let hero_ic = ui.at(col, 0.0, 36.0, y, 36.0);
            draw_glossary_icon(ui.canvas, hero_ic, term.anim, detail_col, true, th.dark);
            let head_w = (title_w - 46.0).max(60.0);
            let head_txt = glossary_ellipsize(ui, &glossary::name(term), head_w, 22.0, Font::Bold);
            ui.label(ui.at(col, 46.0, head_w, y + 2.0, 30.0), &head_txt, 22.0, Font::Bold, c(INK));
            let topic_lbl = tr_dyn(detail_topic).to_uppercase();
            let tpw = ui.text_width(&topic_lbl, 9.5, Font::Bold) + 14.0;
            let tpr = ui.at(col, 46.0, tpw, y + 34.0, 17.0);
            ui.canvas.fill_round_rect(tpr, 5.0, detail_col.with_alpha(if th.dark { 0.22 } else { 0.14 }));
            ui.label_center(tpr, &topic_lbl, 9.5, Font::Bold, detail_col);
            y += 60.0;

            let short = tr_dyn(term.short);
            y += ui.paragraph(Rect::new(col.x, y, w, 120.0), &short, 15.0, Font::Medium, c(INK)) + 16.0;
            let stage_h = (inner.h * 0.36).clamp(140.0, 290.0);
            let stage = Rect::new(col.x, y, w, stage_h);
            ui.canvas.fill_round_rect(stage, 10.0, c(PANEL));
            ui.canvas.stroke_round_rect(stage, 10.0, 1.0, white(0.06));
            glossary::animate(ui, stage.inset(22.0), term.anim, anim_t);
            ui.state.animating = true;
            y += stage_h + 18.0;
            let long = tr_dyn(term.long);
            y += ui.paragraph(Rect::new(col.x, y, w, 240.0), &long, 13.5, Font::Regular, white(0.75)) + 14.0;
            if !term.formula.is_empty() {
                let f = Rect::new(col.x, y, w, 32.0);
                ui.canvas.fill_round_rect(f, 6.0, white(0.05));
                ui.text.draw_in(ui.canvas, term.formula, f.pad(14.0, 0.0, 14.0, 0.0), 14.0, Font::Mono, c(GOLD), 0.0);
                y += 46.0;
            }
            if !term.related.is_empty() {
                let label = tr("See also");
                let lw = ui.text_width(&label, 12.0, Font::Regular) + 10.0;
                ui.label(ui.at(col, 0.0, lw, y, 24.0), &label, 12.0, Font::Regular, c(MUTED));
                let rel_items: Vec<(usize, String, f32)> = term
                    .related
                    .iter()
                    .filter_map(|rid| {
                        let i = glossary::TERMS.iter().position(|t| t.id == *rid)?;
                        let n = glossary::name(&glossary::TERMS[i]);
                        let nw = ui.text_width(&n, 12.0, Font::Medium) + 18.0;
                        Some((i, n, nw))
                    })
                    .collect();
                let rel_tot: f32 = rel_items.iter().map(|(_, _, nw)| *nw).sum::<f32>() + (rel_items.len().saturating_sub(1)) as f32 * 8.0;
                let strip_r = ui.at(col, lw + 4.0, (w - lw - 4.0).max(60.0), y, 26.0);
                crate::components::hstrip(ui, id("glossary-see-also"), strip_r, rel_tot, c(BG), |ui, sr, sx| {
                    let mut dx = 0.0f32;
                    for (i, n, nw) in &rel_items {
                        let chip = ui.at(sr, dx - sx, *nw, sr.y + 1.0, 24.0);
                        let hot = ui.hover(chip);
                        ui.canvas.fill_round_rect(chip, 12.0, c(TEAL).with_alpha(if hot { 0.28 } else { 0.14 }));
                        ui.label_center(chip, n, 12.0, Font::Medium, c(TEAL));
                        if hot {
                            ui.set_cursor(Cursor::Hand);
                        }
                        if ui.clicked(chip) {
                            next_selected = Some(*i);
                        }
                        dx += *nw + 8.0;
                    }
                });
                y += 34.0;
            }
            y - col.y + 8.0
        });
        if let Some(i) = next_selected {
            self.selected = i;
            self.selected_explicit = true;
        }
    }
}

/// Semantic topic label and Light/Dark-tuned accent color for every Visual Glossary concept family.
fn glossary_anim_meta(anim: Anim, dark: bool) -> (&'static str, Color) {
    match anim {
        Anim::Tokens => ("Tokens", if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }),
        Anim::Embed => ("Embeddings", if dark { Color::hex(0x818cf8) } else { Color::hex(0x4f46e5) }),
        Anim::Attention | Anim::Heads | Anim::CrossAttention => ("Attention", if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) }),
        Anim::Cache | Anim::Window => ("Context", if dark { Color::hex(0x38bdf8) } else { Color::hex(0x0284c7) }),
        Anim::Residual | Anim::Norm => ("Layers", if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) }),
        Anim::Rotary => ("Position", if dark { Color::hex(0x22d3ee) } else { Color::hex(0x0891b2) }),
        Anim::Mlp | Anim::Activation | Anim::Experts => ("Neural Net", if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }),
        Anim::Softmax | Anim::Sampling | Anim::Curve => ("Probabilities", if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }),
        Anim::Quant | Anim::File | Anim::LowRank => ("Weights", if dark { Color::hex(0xfb923c) } else { Color::hex(0xea580c) }),
        Anim::Lens | Anim::Patch | Anim::Sparse => ("Interpret", if dark { Color::hex(0xf472b6) } else { Color::hex(0xdb2777) }),
        Anim::Spectrogram | Anim::Patches | Anim::Kernel | Anim::Pool => ("Multimodal", if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0f766e) }),
        Anim::Recurrent | Anim::Gate => ("Sequence", if dark { Color::hex(0xa5b4fc) } else { Color::hex(0x6366f1) }),
        Anim::Diffusion | Anim::Schedule | Anim::Guidance | Anim::UShape => ("Diffusion", if dark { Color::hex(0xc084fc) } else { Color::hex(0x9333ea) }),
        Anim::Bottleneck => ("Autoencoder", if dark { Color::hex(0xc084fc) } else { Color::hex(0x7c3aed) }),
        Anim::Speed | Anim::Bench | Anim::Train => ("Training", if dark { Color::hex(0xf87171) } else { Color::hex(0xdc2626) }),
    }
}

/// UTF-8 safe single-line ellipsis for glossary cards.
fn glossary_ellipsize(ui: &mut Ui, s: &str, max_w: f32, size: f32, font: Font) -> String {
    if s.is_empty() || max_w <= 8.0 {
        return String::new();
    }
    if ui.text_width(s, size, font) <= max_w {
        return s.to_string();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let byte_end = if mid < chars.len() { chars[mid].0 } else { s.len() };
        let cand = format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'));
        if ui.text_width(&cand, size, font) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        return "…".to_string();
    }
    let byte_end = if lo < chars.len() { chars[lo].0 } else { s.len() };
    format!("{}…", s[..byte_end].trim_end_matches(|c: char| c.is_whitespace() || c == ',' || c == ';'))
}

/// Pure-vector AI/ML concept emblem inside a machined rounded tile covering all 36 `glossary::Anim` variants.
fn draw_glossary_icon(c: &mut Canvas, r: Rect, anim: Anim, col: Color, selected: bool, dark: bool) {
    let bg_a = if selected {
        if dark { 0.28 } else { 0.16 }
    } else if dark {
        0.16
    } else {
        0.095
    };
    let bd_a = if selected {
        if dark { 0.54 } else { 0.42 }
    } else if dark {
        0.30
    } else {
        0.22
    };
    c.fill_round_rect(r, 8.5, col.with_alpha(bg_a));
    c.stroke_round_rect(r, 8.5, 1.0, col.with_alpha(bd_a));

    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 26.0).max(0.8);
    let sw = 1.4;

    match anim {
        Anim::Tokens => {
            // Segmented sub-word token chips.
            c.fill_round_rect(Rect::new(cx - 6.0 * k, cy - 3.6 * k, 5.2 * k, 3.0 * k), 1.2, col);
            c.fill_round_rect(Rect::new(cx + 0.6 * k, cy - 3.6 * k, 5.4 * k, 3.0 * k), 1.2, col.with_alpha(0.75));
            c.fill_round_rect(Rect::new(cx - 6.0 * k, cy + 0.8 * k, 7.2 * k, 3.0 * k), 1.2, col.with_alpha(0.85));
            c.fill_round_rect(Rect::new(cx + 2.6 * k, cy + 0.8 * k, 3.4 * k, 3.0 * k), 1.2, col.with_alpha(0.55));
        }
        Anim::Embed => {
            // Coordinate axes + semantic vector arrows.
            c.line(cx - 5.2 * k, cy + 4.8 * k, cx - 5.2 * k, cy - 5.0 * k, 1.1, col.with_alpha(0.45));
            c.line(cx - 5.2 * k, cy + 4.8 * k, cx + 5.4 * k, cy + 4.8 * k, 1.1, col.with_alpha(0.45));
            c.line(cx - 5.0 * k, cy + 4.6 * k, cx + 3.4 * k, cy - 3.6 * k, sw, col);
            c.fill_circle(cx + 3.4 * k, cy - 3.6 * k, 1.9 * k, col);
            c.fill_circle(cx - 0.6 * k, cy - 2.6 * k, 1.5 * k, col.with_alpha(0.7));
            c.fill_circle(cx + 3.8 * k, cy + 1.2 * k, 1.5 * k, col.with_alpha(0.7));
        }
        Anim::Attention | Anim::Heads | Anim::CrossAttention => {
            // Query-to-Key attention arcs connecting token nodes.
            let y_bot = cy + 3.8 * k;
            let xs = [cx - 4.8 * k, cx, cx + 4.8 * k];
            c.polyline(&[(xs[0], y_bot), (cx - 2.4 * k, cy - 2.2 * k), (xs[1], y_bot)], 1.2, col.with_alpha(0.75));
            c.polyline(&[(xs[0], y_bot), (cx, cy - 4.8 * k), (xs[2], y_bot)], sw, col);
            for &nx in &xs {
                c.fill_circle(nx, y_bot, 1.9 * k, col);
            }
        }
        Anim::Cache | Anim::Window => {
            // Sliding memory window / stacked KV cache blocks.
            c.stroke_round_rect(Rect::new(cx - 5.6 * k, cy - 4.4 * k, 11.2 * k, 8.8 * k), 2.0, 1.2, col.with_alpha(0.55));
            c.fill_round_rect(Rect::new(cx - 3.8 * k, cy - 2.5 * k, 3.4 * k, 5.0 * k), 1.0, col.with_alpha(0.65));
            c.fill_round_rect(Rect::new(cx + 0.4 * k, cy - 2.5 * k, 3.4 * k, 5.0 * k), 1.0, col);
        }
        Anim::Residual | Anim::Norm => {
            // Residual highway skip connection over layer block.
            c.stroke_round_rect(Rect::new(cx - 3.2 * k, cy - 1.2 * k, 6.4 * k, 5.0 * k), 1.6, 1.2, col.with_alpha(0.8));
            c.polyline(
                &[(cx - 5.4 * k, cy + 1.2 * k), (cx - 5.4 * k, cy - 4.4 * k), (cx + 5.4 * k, cy - 4.4 * k), (cx + 5.4 * k, cy + 1.2 * k)],
                sw,
                col,
            );
            c.fill_circle(cx + 5.4 * k, cy + 1.2 * k, 1.7 * k, col);
        }
        Anim::Rotary => {
            // Rotating positional phase circle + angle hand.
            c.stroke_circle(cx, cy, 5.0 * k, 1.25, col.with_alpha(0.72));
            c.line(cx, cy, cx + 3.4 * k, cy - 3.4 * k, sw, col);
            c.fill_circle(cx, cy, 1.4 * k, col);
            c.fill_circle(cx + 3.4 * k, cy - 3.4 * k, 1.8 * k, col);
        }
        Anim::Activation => {
            // Smooth S-curve / GELU activation plot.
            c.line(cx - 5.4 * k, cy + 3.8 * k, cx + 5.4 * k, cy + 3.8 * k, 0.9, col.with_alpha(0.38));
            c.polyline(
                &[
                    (cx - 5.2 * k, cy + 3.6 * k),
                    (cx - 1.6 * k, cy + 3.2 * k),
                    (cx + 0.6 * k, cy + 0.2 * k),
                    (cx + 4.8 * k, cy - 4.4 * k),
                ],
                1.6,
                col,
            );
        }
        Anim::Mlp | Anim::Experts => {
            // 2-layer feed-forward neural net nodes + synapses.
            let left = [(cx - 4.4 * k, cy - 3.2 * k), (cx - 4.4 * k, cy + 3.2 * k)];
            let right = [(cx + 4.4 * k, cy - 3.2 * k), (cx + 4.4 * k, cy + 3.2 * k)];
            for &a in &left {
                for &b in &right {
                    c.line(a.0, a.1, b.0, b.1, 1.0, col.with_alpha(0.55));
                }
            }
            for (nx, ny) in [left[0], left[1], right[0], right[1]] {
                c.fill_circle(nx, ny, 1.9 * k, col);
            }
        }
        Anim::Softmax | Anim::Sampling | Anim::Curve => {
            // Probability distribution bars.
            let bw = 2.6 * k;
            let gap = 1.6 * k;
            let x0 = cx - (bw * 3.0 + gap * 2.0) * 0.5;
            let base = cy + 5.4 * k;
            for (i, &(bh, a)) in [(4.8f32, 0.55), (10.8, 1.0), (6.6, 0.72)].iter().enumerate() {
                let h = bh * k;
                c.fill_round_rect(Rect::new(x0 + i as f32 * (bw + gap), base - h, bw, h), 1.1, col.with_alpha(a));
            }
        }
        Anim::Quant | Anim::File | Anim::LowRank => {
            // 2x2 quantised weight matrix / LoRA grid.
            let cell = 4.2 * k;
            let gap = 1.8 * k;
            let x0 = cx - cell - gap * 0.5;
            let y0 = cy - cell - gap * 0.5;
            c.fill_round_rect(Rect::new(x0, y0, cell, cell), 1.2, col);
            c.fill_round_rect(Rect::new(x0 + cell + gap, y0, cell, cell), 1.2, col.with_alpha(0.45));
            c.fill_round_rect(Rect::new(x0, y0 + cell + gap, cell, cell), 1.2, col.with_alpha(0.65));
            c.fill_round_rect(Rect::new(x0 + cell + gap, y0 + cell + gap, cell, cell), 1.2, col.with_alpha(0.9));
        }
        Anim::Lens | Anim::Patch | Anim::Sparse => {
            // Interpretability inspection lens / probe.
            c.stroke_circle(cx - 1.2 * k, cy - 1.2 * k, 4.1 * k, sw, col);
            c.line(cx + 1.8 * k, cy + 1.8 * k, cx + 5.4 * k, cy + 5.4 * k, 1.75, col);
            c.fill_circle(cx - 1.2 * k, cy - 1.2 * k, 1.4 * k, col.with_alpha(0.8));
        }
        Anim::Spectrogram | Anim::Patches | Anim::Kernel | Anim::Pool => {
            // Multimodal signal / feature wave.
            let mut pts = [(0.0f32, 0.0f32); 9];
            for (i, pt) in pts.iter_mut().enumerate() {
                let u = i as f32 / 8.0;
                *pt = (cx - 5.6 * k + u * 11.2 * k, cy - (u * std::f32::consts::TAU).sin() * 4.0 * k);
            }
            c.polyline(&pts, sw, col);
        }
        Anim::Recurrent | Anim::Gate => {
            // Recurrent feedback loop arrow.
            c.stroke_circle(cx, cy, 4.4 * k, 1.35, col.with_alpha(0.85));
            c.polyline(&[(cx + 2.4 * k, cy - 4.4 * k), (cx + 4.8 * k, cy - 2.6 * k), (cx + 2.2 * k, cy - 1.2 * k)], 1.3, col);
        }
        Anim::Diffusion | Anim::Schedule | Anim::Guidance | Anim::UShape => {
            // Denoising 4-point sparkle + orbiting noise grains.
            c.line(cx, cy - 5.2 * k, cx, cy + 5.2 * k, 1.4, col);
            c.line(cx - 5.2 * k, cy, cx + 5.2 * k, cy, 1.4, col);
            c.fill_circle(cx, cy, 2.0 * k, col);
            c.fill_circle(cx - 4.0 * k, cy - 3.8 * k, 1.2 * k, col.with_alpha(0.65));
            c.fill_circle(cx + 4.2 * k, cy + 3.6 * k, 1.2 * k, col.with_alpha(0.65));
        }
        Anim::Bottleneck => {
            // Hourglass autoencoder encoder -> latent -> decoder.
            c.polyline(
                &[
                    (cx - 5.2 * k, cy - 4.4 * k),
                    (cx - 1.2 * k, cy - 1.2 * k),
                    (cx + 1.2 * k, cy - 1.2 * k),
                    (cx + 5.2 * k, cy - 4.4 * k),
                ],
                sw,
                col,
            );
            c.polyline(
                &[
                    (cx - 5.2 * k, cy + 4.4 * k),
                    (cx - 1.2 * k, cy + 1.2 * k),
                    (cx + 1.2 * k, cy + 1.2 * k),
                    (cx + 5.2 * k, cy + 4.4 * k),
                ],
                sw,
                col,
            );
            c.fill_circle(cx, cy, 1.7 * k, col);
        }
        Anim::Speed | Anim::Bench | Anim::Train => {
            // Training loss descent curve.
            c.polyline(
                &[
                    (cx - 5.2 * k, cy - 4.2 * k),
                    (cx - 2.2 * k, cy + 0.6 * k),
                    (cx + 1.2 * k, cy + 2.8 * k),
                    (cx + 5.0 * k, cy + 3.8 * k),
                ],
                1.5,
                col,
            );
            c.fill_circle(cx + 5.0 * k, cy + 3.8 * k, 1.8 * k, col);
        }
    }
}

/// The model's key numbers in symbols, for the strip (no words, so nothing to translate).
fn chips(f: &Facts) -> Vec<(String, String)> {
    let mut v = Vec::new();
    if f.family.is_some() {
        v.push(("params".into(), util::count(f.params)));
        v.push(("ops".into(), f.nodes.to_string()));
        if f.classes > 0 {
            v.push(("out".into(), f.classes.to_string()));
        }
        return v;
    }
    if f.contrastive {
        // Both towers: the picture's numbers, then the text's.
        let pair = |a: i64, b: i64| format!("{a} | {b}");
        v.push(("L".into(), pair(f.layers, f.text_layers)));
        v.push(("d".into(), pair(f.width, f.text_width)));
        v.push(("H".into(), pair(f.heads, f.text_heads)));
        if f.proj > 0 {
            v.push(("emb".into(), f.proj.to_string()));
        }
        if f.vocab > 0 {
            v.push(("V".into(), util::thousands(f.vocab as u64)));
        }
        return v;
    }
    if f.layers > 0 {
        v.push(("L".into(), f.layers.to_string()));
    }
    if f.width > 0 {
        v.push(("d".into(), f.width.to_string()));
    }
    if f.heads > 0 {
        v.push(("H".into(), if f.kv_heads > 0 && f.kv_heads != f.heads { format!("{}/{}", f.heads, f.kv_heads) } else { f.heads.to_string() }));
    }
    if f.is_moe() {
        v.push(("E".into(), format!("{}/{}", f.experts_used, f.experts)));
    }
    if f.vocab > 0 {
        v.push(("V".into(), util::thousands(f.vocab as u64)));
    }
    v
}

// ---- the pictures ----

fn accent(i: usize) -> Color {
    c([ORANGE, TEAL, BLUE, PINK, GOLD, PURPLE][i % 6])
}

/// Text in the stage's ink, centred in `r`.
fn note(ui: &mut Ui, r: Rect, s: &str, size: f32, color: Color) {
    ui.text.draw_in(ui.canvas, &numeric(s), r, size, Font::Mono, color, 0.5);
}

/// A label that is only a quantity ("0.42", "86%", "+1.3", "16 × 16 = 256", "0.12  …  3.4") in
/// the interface's digits; anything else (formulas, ids, words) unchanged.
pub(super) fn numeric(s: &str) -> String {
    let quantity = s.chars().any(|c| c.is_ascii_digit()) && s.chars().all(|c| c.is_ascii_digit() || " .,%+-−×=…·".contains(c));
    if quantity {
        crate::lang::digits(s)
    } else {
        s.to_string()
    }
}

const NEXT: [&str; 8] = [" and", ",", ".", " per", " again", " only", " then", " time"];
const SENTENCE: [&str; 7] = ["The", " model", " reads", " one", " token", " at", " once"];

/// Whether a scene shows numbers that a run of the model can measure.
fn uses_data(pic: Pic, f: &Facts) -> bool {
    if matches!(pic, Pic::VlmPatches | Pic::VlmConnector | Pic::VlmShare | Pic::VlmLooked | Pic::TsPieces | Pic::TsAttention | Pic::TsFan | Pic::GnnPass | Pic::GnnWeights | Pic::GnnSmooth | Pic::RecEmbed | Pic::RecDot | Pic::RecCross | Pic::RecAttend | Pic::GenGrid | Pic::GenGrow | Pic::GenWalk | Pic::GenLogdet | Pic::SoundCodec | Pic::SoundDelay | Pic::SoundGuide | Pic::VoiceSwap) {
        return true;
    }
    if matches!(f.kind, Some(ModelKind::Translation | ModelKind::SpeechToText | ModelKind::VisionEncoder)) {
        return seq_draws(pic, f.kind) || matches!(pic, Pic::Contrast | Pic::ZeroShot | Pic::Tokens | Pic::Map | Pic::Logits | Pic::Probs | Pic::Residual | Pic::Norm | Pic::Sweep | Pic::Weights | Pic::Causal);
    }
    if matches!(pic, Pic::SdLatent | Pic::SdSchedule | Pic::SdStep | Pic::SdUnet | Pic::SdCross | Pic::SdGuidance | Pic::SdSamplers | Pic::FlowSchedule | Pic::FlowBlocks | Pic::FlowPack) {
        return true;
    }
    match pic {
        Pic::Tokens | Pic::Sweep | Pic::Causal | Pic::Logits | Pic::Probs | Pic::Residual | Pic::Map | Pic::Norm | Pic::Quant | Pic::Kernel | Pic::Maps | Pic::Pool | Pic::Sentences | Pic::Lanes | Pic::Forget => true,
        Pic::Weights => f.family.is_none() || f.family == Some(Family::Transformer),
        _ => false,
    }
}

/// Whether this run measured what a scene needs.
fn has_data(pic: Pic, m: &Measured) -> bool {
    if matches!(pic, Pic::TsPieces | Pic::TsAttention | Pic::TsFan) {
        return m.ts.is_some();
    }
    if matches!(pic, Pic::GnnPass | Pic::GnnWeights | Pic::GnnSmooth) {
        return m.gnn.is_some();
    }
    if matches!(pic, Pic::RecEmbed | Pic::RecDot | Pic::RecCross | Pic::RecAttend) {
        return m.rec.is_some();
    }
    if matches!(pic, Pic::SoundCodec | Pic::SoundDelay | Pic::SoundGuide) {
        return m.sound.as_ref().is_some_and(|s| s.music.is_some());
    }
    if pic == Pic::VoiceSwap {
        return m.sound.as_ref().is_some_and(|s| s.voice.is_some());
    }
    if matches!(pic, Pic::GenGrid | Pic::GenGrow | Pic::GenWalk) {
        return m.generative.is_some();
    }
    if matches!(pic, Pic::GenLogdet) {
        return m.generative.as_ref().is_some_and(|d| d.run.encoding.is_some());
    }
    if let Some(d) = &m.vlm {
        return matches!(pic, Pic::VlmPatches | Pic::VlmConnector) || (matches!(pic, Pic::VlmShare | Pic::VlmLooked) && !d.share.is_empty());
    }
    if let Some(d) = &m.sd {
        return match pic {
            Pic::SdLatent => !d.latents.is_empty(),
            Pic::SdSchedule => !d.train_sigmas.is_empty(),
            Pic::SdStep => d.step_maps.len() == 4,
            Pic::SdUnet => !d.stages.is_empty(),
            Pic::SdCross => !d.word_maps.is_empty(),
            Pic::SdGuidance => d.guidance.len() == 4,
            Pic::SdSamplers => !d.samplers.is_empty(),
            Pic::FlowSchedule => !d.shift_curves.is_empty(),
            Pic::FlowBlocks => !d.stages.is_empty(),
            Pic::FlowPack => d.grid.0 > 0 && !d.latents.is_empty(),
            _ => false,
        };
    }
    if let Some(s) = &m.seq {
        let vision = s.kind == data_seq::SeqKind::Vision;
        match pic {
            Pic::EncDec | Pic::Cross | Pic::Beam | Pic::Special => return !s.output.is_empty(),
            Pic::Spectro => return s.spectro.is_some(),
            Pic::SoundConv => return s.conv.is_some() && s.spectro.is_some(),
            Pic::Patches => return m.picture.is_some(),
            Pic::Lookup => return vision && s.patch_vecs.is_some(),
            Pic::Sweep | Pic::Weights | Pic::Causal if vision => return s.patch_attn.is_some(),
            Pic::Pooled => return s.pooled.is_some(),
            _ => {}
        }
    }
    match pic {
        Pic::Tokens => !m.tokens.is_empty() && m.tokens.iter().any(|t| t.1 != 0),
        Pic::Sweep | Pic::Causal | Pic::Weights => m.has_attention(),
        Pic::Logits | Pic::Probs => !m.top.is_empty(),
        Pic::Residual => m.stream.len() > 1,
        Pic::Map => m.points.len() > 4,
        Pic::Sentences | Pic::Contrast => m.sentences.len() > 2,
        Pic::ZeroShot => !m.top.is_empty(),
        Pic::Lanes => !m.lives.is_empty(),
        Pic::Forget => m.kept_bins > 0 && m.kept.len() == m.kept_bins * m.tokens.len(),
        Pic::Norm => !m.norm_before.is_empty(),
        Pic::Quant => m.hist.is_some(),
        Pic::Kernel => !m.kernels.is_empty() && !m.maps.is_empty() && m.picture.is_some(),
        Pic::Maps => !m.maps.is_empty(),
        Pic::Pool => !m.pooled.is_empty() && !m.maps.is_empty(),
        _ => false,
    }
}

fn draw_pic(ui: &mut Ui, r: Rect, pic: Pic, t: f32, f: &Facts, m: Option<&Measured>) {
    // The file's own quantisation beats any estimate made from dequantised values.
    if let (Pic::Quant, Some(h)) = (pic, &f.file_quant) {
        return hist_scene(ui, r, t, h);
    }
    if let Some(d) = m.and_then(|m| m.generative.as_ref()) {
        match pic {
            Pic::GenGrid => return super::tutorial_gen::grid(ui, r, t, d),
            Pic::GenGrow => return super::tutorial_gen::growing(ui, r, t, d),
            Pic::GenWalk => return super::tutorial_gen::walk(ui, r, t, d),
            Pic::GenLogdet => return super::tutorial_gen::logdets(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.sound.as_ref()) {
        match (pic, &d.music, &d.voice) {
            (Pic::SoundCodec, Some(mu), _) => return super::tutorial_sound::codec(ui, r, t, mu),
            (Pic::SoundDelay, Some(mu), _) => return super::tutorial_sound::delay(ui, r, t, mu),
            (Pic::SoundGuide, Some(mu), _) => return super::tutorial_sound::guidance(ui, r, t, mu),
            (Pic::VoiceSwap, _, Some(v)) => return super::tutorial_sound::voice(ui, r, t, v),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.rec.as_ref()) {
        match pic {
            Pic::RecEmbed => return super::tutorial_rec::embed(ui, r, t, d),
            Pic::RecDot => return super::tutorial_rec::dot(ui, r, t, d),
            Pic::RecCross => return super::tutorial_rec::cross(ui, r, t, d),
            Pic::RecAttend => return super::tutorial_rec::attend(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.gnn.as_ref()) {
        match pic {
            Pic::GnnPass => return super::tutorial_gnn::passing(ui, r, t, d),
            Pic::GnnWeights => return super::tutorial_gnn::weights(ui, r, t, d),
            Pic::GnnSmooth => return super::tutorial_gnn::smoothing(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.ts.as_ref()) {
        match pic {
            Pic::TsPieces => return super::tutorial_ts::pieces(ui, r, t, d),
            Pic::TsAttention => return super::tutorial_ts::attention(ui, r, t, d),
            Pic::TsFan => return super::tutorial_ts::probabilistic(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.vlm.as_ref()) {
        use super::tutorial_vlm as vlm;
        match pic {
            Pic::VlmPatches => return vlm::patches(ui, r, t, d),
            Pic::VlmConnector => return vlm::connector(ui, r, t, d),
            Pic::VlmShare => return vlm::share(ui, r, t, d),
            Pic::VlmLooked => return vlm::looked(ui, r, t, d),
            _ => {}
        }
    }
    if let Some(d) = m.and_then(|m| m.sd.as_ref()) {
        use super::tutorial_sd as sd;
        match pic {
            Pic::SdLatent => return sd::latent(ui, r, t, d),
            Pic::SdSchedule => return sd::schedule(ui, r, t, d),
            Pic::SdStep => return sd::step(ui, r, t, d),
            Pic::SdUnet => return sd::unet(ui, r, t, d),
            Pic::SdCross => return sd::cross(ui, r, t, d),
            Pic::SdGuidance => return sd::guidance(ui, r, t, d),
            Pic::SdSamplers => return sd::samplers(ui, r, t, d),
            Pic::FlowSchedule => return sd::flow_schedule(ui, r, t, d),
            Pic::FlowBlocks => return sd::blocks(ui, r, t, d),
            Pic::FlowPack => return sd::pack(ui, r, t, d),
            _ => {}
        }
    }
    if let Some((m, s)) = m.and_then(|m| m.seq.as_ref().map(|s| (m, s))) {
        let vision = s.kind == data_seq::SeqKind::Vision;
        match pic {
            Pic::EncDec => return seq_draw::encdec(ui, r, t, m, s),
            Pic::Cross => return seq_draw::cross(ui, r, t, s),
            Pic::Spectro => return seq_draw::spectro(ui, r, t, s),
            Pic::SoundConv => return seq_draw::conv(ui, r, t, s),
            Pic::Beam => return seq_draw::beam(ui, r, t, s),
            Pic::Special => return seq_draw::special(ui, r, t, s),
            Pic::Patches => return stage_patches(ui, r, t, f, Some(m)),
            Pic::Lookup if vision => return seq_draw::patch_embed(ui, r, t, m, s),
            Pic::Sweep | Pic::Weights | Pic::Causal if vision => return seq_draw::patch_attention(ui, r, t, m, s),
            Pic::Pooled => return seq_draw::pooled(ui, r, t, m, s),
            _ => {}
        }
    }
    if let Some(m) = m {
        match pic {
            Pic::Tokens => return real_tokens(ui, r, t, m),
            Pic::Sweep => return real_sweep(ui, r, t, m),
            Pic::Causal => return real_pattern(ui, r, t, m, f),
            Pic::Weights => return real_row(ui, r, t, m),
            Pic::Logits => return real_logits(ui, r, t, m, f),
            Pic::Probs => return real_probs(ui, r, t, m),
            Pic::Residual => return real_stream(ui, r, t, m),
            Pic::Map => return real_map(ui, r, t, m),
            Pic::Lanes if !m.lives.is_empty() => return real_lanes(ui, r, t, m),
            Pic::Forget if m.kept_bins > 0 && m.kept.len() == m.kept_bins * m.tokens.len() => return real_forget(ui, r, t, m),
            Pic::ZeroShot if !m.top.is_empty() => {
                real_bars(ui, r, ease(Ease::InOutCubic, (looped(t, 7.0) * 2.0 - 0.6).clamp(0.0, 1.0)), m);
                return note(ui, Rect::new(r.x, r.y, r.w, 18.0), "s = τ · cos(image, text)   →   p = softmax(s)", 13.0, c(MUTED));
            }
            Pic::Sentences | Pic::Contrast if m.sentences.len() > 2 => {
                scatter(ui, r, t, &m.sentences);
                return note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &m.pool_name, 11.0, c(MUTED));
            }
            Pic::Norm => return real_norm(ui, r, t, m),
            Pic::Quant => return real_quant(ui, r, t, m),
            Pic::Kernel => return real_kernel(ui, r, t, m),
            Pic::Maps => return real_maps(ui, r, t, m),
            Pic::Pool => return real_pool(ui, r, t, m),
            _ => {}
        }
    }
    match pic {
        Pic::Probs => pic_weights(ui, r, t),
        Pic::File => pic_file(ui, r, t, f),
        Pic::Stack => pic_stack(ui, r, t, f),
        Pic::Tokens => pic_tokens(ui, r, t, f),
        Pic::Vocab => pic_vocab(ui, r, t, f),
        Pic::Lookup => pic_lookup(ui, r, t, f),
        Pic::Map => sketch_map(ui, r, t, f),
        Pic::Sweep => pic_sweep(ui, r, t),
        Pic::Weights => pic_weights(ui, r, t),
        Pic::Causal => pic_causal(ui, r, t, f),
        Pic::Heads => pic_heads(ui, r, t, f),
        Pic::Groups => pic_groups(ui, r, t, f),
        Pic::Cache => pic_cache(ui, r, t, f),
        Pic::Ffn => pic_ffn(ui, r, t, f),
        Pic::Experts => pic_experts(ui, r, t, f),
        Pic::Residual => pic_residual(ui, r, t, f),
        Pic::Norm => sketch_norm(ui, r, t),
        Pic::Rope => pic_rope(ui, r, t, f),
        Pic::Logits => pic_logits(ui, r, t, f),
        Pic::Sampling => pic_sampling(ui, r, t),
        Pic::Quant => sketch_quant(ui, r, t, f),
        Pic::QuantBlocks => pic_qblocks(ui, r, t, f),
        Pic::EncDec => pic_encdec(ui, r, t, f),
        Pic::Cross => glyph(ui, r, Anim::CrossAttention, t),
        Pic::Spectro => pic_spectro(ui, r, t, f),
        Pic::SoundConv => pic_soundconv(ui, r, t),
        Pic::Patches => stage_patches(ui, r, t, f, m),
        Pic::Pooled | Pic::Sentences | Pic::Contrast => pic_pooled(ui, r, t),
        Pic::ZeroShot => pic_weights(ui, r, t),
        Pic::Towers => pic_towers(ui, r, t, f),
        Pic::Lanes => glyph(ui, r, Anim::Recurrent, t),
        Pic::Forget => pic_gates(ui, r, t),
        Pic::NetFile => pic_netfile(ui, r, t, f),
        Pic::Kernel => sketch_kernel(ui, r, t),
        Pic::Maps => real_maps(ui, r, t, &data::sketch_conv()),
        Pic::Pool => sketch_pool(ui, r, t),
        Pic::Activation => glyph(ui, r, Anim::Activation, t),
        Pic::Lattice => glyph(ui, r, Anim::Mlp, t),
        Pic::Unroll => glyph(ui, r, Anim::Recurrent, t),
        Pic::Gates => pic_gates(ui, r, t),
        Pic::Swiglu => pic_swiglu(ui, r, t, f),
        Pic::Hourglass => glyph(ui, r, Anim::Bottleneck, t),
        Pic::Classes => pic_classes(ui, r, t, f),
        Pic::Ops => pic_ops(ui, r, t, f),
        Pic::Beam => glyph(ui, r, Anim::Sampling, t),
        Pic::Special => glyph(ui, r, Anim::Tokens, t),
        Pic::Glyph(a) => glyph(ui, r, a, t),
        // Diffusion scenes while the run is pending (or could not be made): the term's picture.
        Pic::SdLatent => glyph(ui, r, Anim::Bottleneck, t),
        Pic::SdSchedule => glyph(ui, r, Anim::Schedule, t),
        Pic::SdStep | Pic::SdSamplers | Pic::FlowSchedule => glyph(ui, r, Anim::Diffusion, t),
        Pic::FlowBlocks | Pic::FlowPack => glyph(ui, r, Anim::CrossAttention, t),
        Pic::SdUnet => glyph(ui, r, Anim::UShape, t),
        Pic::SdCross => glyph(ui, r, Anim::CrossAttention, t),
        Pic::SdGuidance => glyph(ui, r, Anim::Guidance, t),
        Pic::VlmPatches => glyph(ui, r, Anim::Patches, t),
        Pic::VlmConnector => glyph(ui, r, Anim::Embed, t),
        Pic::VlmShare => glyph(ui, r, Anim::Attention, t),
        Pic::VlmLooked => glyph(ui, r, Anim::CrossAttention, t),
        Pic::TsPieces => glyph(ui, r, Anim::Patches, t),
        Pic::TsAttention => glyph(ui, r, Anim::Attention, t),
        Pic::TsFan => glyph(ui, r, Anim::Sampling, t),
        Pic::GnnPass => glyph(ui, r, Anim::Mlp, t),
        Pic::GnnWeights => glyph(ui, r, Anim::Attention, t),
        Pic::GnnSmooth => glyph(ui, r, Anim::Curve, t),
        Pic::SoundCodec => glyph(ui, r, Anim::Spectrogram, t),
        Pic::SoundDelay => glyph(ui, r, Anim::Tokens, t),
        Pic::SoundGuide => glyph(ui, r, Anim::Guidance, t),
        Pic::VoiceSwap => glyph(ui, r, Anim::Spectrogram, t),
        Pic::RecEmbed => glyph(ui, r, Anim::Embed, t),
        Pic::RecDot | Pic::RecCross => glyph(ui, r, Anim::Mlp, t),
        Pic::RecAttend => glyph(ui, r, Anim::Attention, t),
        Pic::GenGrid => glyph(ui, r, Anim::Sampling, t),
        Pic::GenGrow => glyph(ui, r, Anim::Diffusion, t),
        Pic::GenWalk | Pic::GenLogdet => glyph(ui, r, Anim::Curve, t),
    }
}

/// A glossary animation, centred at a comfortable size and faded in.
fn glyph(ui: &mut Ui, r: Rect, a: Anim, t: f32) {
    let w = r.w.min(760.0);
    let h = r.h.min(w * 0.42).min(320.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    glossary::animate(ui, g, a, t);
    fade_in(ui, r, t);
}

/// Cover the picture with the stage colour while it appears.
fn fade_in(ui: &mut Ui, r: Rect, t: f32) {
    let k = phase(t, 0.0, 0.7, Ease::OutCubic);
    if k < 1.0 {
        ui.canvas.fill_rect(r.inset(-24.0), c(BG).with_alpha(1.0 - k));
    }
}

fn pic_file(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let k = phase(t, 0.2, 1.2, Ease::OutCubic);
    let (cx, cy) = (r.x + r.w * 0.24, r.y + r.h / 2.0);
    let fw = (r.h * 0.5).min(150.0);
    let fh = fw * 1.25;
    let file = Rect::new(cx - fw / 2.0, cy - fh / 2.0, fw, fh);
    ui.canvas.fill_round_rect(file, 10.0, white(0.08));
    ui.canvas.stroke_round_rect(file, 10.0, 1.5, white(0.3));
    ui.canvas.fill_triangle([(file.right() - 26.0, file.y), (file.right(), file.y + 26.0), (file.right() - 26.0, file.y + 26.0)], white(0.2));
    note(ui, Rect::new(file.x, file.y + fh * 0.36, fw, 20.0), &f.format, 14.0, c(GOLD));
    note(ui, Rect::new(file.x, file.y + fh * 0.52, fw, 18.0), &util::bytes(f.bytes), 12.0, c(INK));
    note(ui, Rect::new(file.x, file.y + fh * 0.66, fw, 18.0), &trf("{} tensors", &[&n(f.tensors as i64)]), 11.0, c(MUTED));
    // Tensors fly out into a wall of blocks.
    let cols = 24usize;
    let rows = 10usize;
    let wall = Rect::new(r.x + r.w * 0.44, r.y + r.h * 0.12, r.w * 0.52, r.h * 0.76);
    let cw = wall.w / cols as f32;
    let ch = wall.h / rows as f32;
    for j in 0..rows {
        for i in 0..cols {
            let idx = j * cols + i;
            let delay = 0.2 + (idx as f32 / (cols * rows) as f32) * 1.4;
            let kk = ease(Ease::OutCubic, ((t - delay) / 0.6).clamp(0.0, 1.0));
            if kk <= 0.0 {
                continue;
            }
            let to = (wall.x + i as f32 * cw, wall.y + j as f32 * ch);
            let from = (file.right() - 10.0, cy);
            let x = motion::lerp(from.0, to.0, kk);
            let y = motion::lerp(from.1, to.1, kk);
            let v = hash01(i as u32, j as u32);
            let shimmer = 0.15 * wave(t, 3.0, v);
            ui.canvas.fill_round_rect(Rect::new(x, y, cw - 2.0, ch - 2.0), 2.0, accent((v * 3.0) as usize).with_alpha((0.25 + 0.5 * v + shimmer) * kk));
        }
    }
    note(ui, Rect::new(wall.x, wall.bottom() + 8.0, wall.w, 18.0), &trf("{} parameters", &[&util::count(f.params)]), 13.0, c(INK).with_alpha(k));
}

fn pic_stack(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let layers = f.layers.max(1) as usize;
    let shown = layers.min(40);
    let k = phase(t, 0.1, 1.6, Ease::OutCubic);
    let w = (r.w * 0.5).min(520.0);
    let x = r.x + (r.w - w) / 2.0;
    let slab = (r.h - 30.0) / shown as f32;
    for i in 0..shown {
        let appear = ease(Ease::OutBack, ((k * shown as f32 * 1.2 - i as f32) / 3.0).clamp(0.0, 1.0));
        let y = r.bottom() - 20.0 - (i + 1) as f32 * slab;
        let skew = 12.0 * (1.0 - appear);
        let col = c(BLUE).mix(c(TEAL), i as f32 / shown as f32);
        ui.canvas.fill_round_rect(Rect::new(x + skew, y + 1.0, w * appear, (slab - 2.0).max(1.5)), 2.0, col.with_alpha(0.35 + 0.3 * appear));
    }
    // A token climbing through the stack.
    let climb = looped(t, 4.0);
    let ty = r.bottom() - 20.0 - climb * shown as f32 * slab;
    ui.canvas.fill_circle(x + w / 2.0, ty, 7.0, c(ORANGE));
    ui.canvas.stroke_circle(x + w / 2.0, ty, 10.0 + 4.0 * pulse(t, 1.0), 1.0, c(ORANGE).with_alpha(0.5));
    let label = trf("{} layers", &[&layers]);
    note(ui, Rect::new(x + w + 16.0, r.y + r.h / 2.0 - 10.0, (r.right() - x - w - 16.0).max(60.0), 20.0), &label, 13.0, c(INK));
    // The width as a ruler under the stack.
    ui.canvas.line(x, r.bottom() - 6.0, x + w, r.bottom() - 6.0, 1.0, white(0.3));
    note(ui, Rect::new(x, r.bottom() - 4.0, w, 16.0), &format!("d = {}", f.width), 11.0, c(MUTED));
}

/// Two stacks of layers, picture and text, joined at the shared space.
fn pic_towers(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let k = phase(t, 0.1, 1.6, Ease::OutCubic);
    let w = (r.w * 0.22).min(240.0);
    let top = r.y + 40.0;
    let base = r.bottom() - 40.0;
    let towers = [(f.layers.max(1) as usize, f.width, r.x + r.w * 0.28, BLUE, "image"), (f.text_layers.max(1) as usize, f.text_width, r.x + r.w * 0.72, TEAL, "text")];
    let most = towers.iter().map(|t| t.0).max().unwrap_or(1).min(40);
    let slab = (base - top - 30.0) / most as f32;
    for (layers, width, cx, col, name) in towers {
        let shown = layers.min(40);
        for i in 0..shown {
            let appear = ((k * shown as f32 * 1.2 - i as f32) / 3.0).clamp(0.0, 1.0);
            let y = base - (i + 1) as f32 * slab;
            ui.canvas.fill_round_rect(Rect::new(cx - w / 2.0, y + 1.0, w * appear, (slab - 2.0).max(1.5)), 2.0, c(col).with_alpha(0.3 + 0.35 * appear));
        }
        note(ui, Rect::new(cx - w, base + 6.0, 2.0 * w, 16.0), &format!("{name}  L = {layers}  d = {width}"), 11.0, c(MUTED));
        let ty = base - looped(t, 4.0) * shown as f32 * slab;
        ui.canvas.fill_circle(cx, ty, 6.0, c(ORANGE));
        ui.canvas.line(cx, base - shown as f32 * slab, r.x + r.w / 2.0, top, 1.5, c(GOLD).with_alpha(0.6 * k));
    }
    ui.canvas.fill_circle(r.x + r.w / 2.0, top, 9.0 + 3.0 * pulse(t, 1.0), c(GOLD));
    note(ui, Rect::new(r.x, r.y + 4.0, r.w, 18.0), &format!("cos(image, text)   ·   {} dims", f.proj), 13.0, c(GOLD));
}

fn pic_tokens(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let size = 26.0;
    let split = phase(t, 0.8, 1.2, Ease::InOutCubic);
    let ids = phase(t, 2.2, 0.8, Ease::OutCubic);
    let gap = 18.0 * split;
    let widths: Vec<f32> = SENTENCE.iter().map(|p| ui.text_width(p, size, Font::Mono)).collect();
    let total: f32 = widths.iter().sum::<f32>() + gap * (SENTENCE.len() - 1) as f32;
    let mut x = r.x + (r.w - total) / 2.0;
    let y = r.y + r.h * 0.42;
    let vocab: Vec<(usize, String)> = f.vocab_sample.clone();
    for (i, p) in SENTENCE.iter().enumerate() {
        let w = widths[i];
        let chip = Rect::new(x - 6.0, y - size, w + 12.0, size * 1.5);
        ui.canvas.fill_round_rect(chip, 6.0, accent(i).with_alpha(0.06 + 0.22 * split));
        if split > 0.0 {
            ui.canvas.stroke_round_rect(chip, 6.0, 1.0, accent(i).with_alpha(0.6 * split));
        }
        ui.text.draw(ui.canvas, p, x, y + size * 0.15, size, Font::Mono, c(INK));
        let id = f.sentence_ids.get(i).copied().flatten().map(|v| v as i64).unwrap_or_else(|| (vocab.get(i * 3).map(|v| v.0).unwrap_or(100 + i * 997) as i64 % f.vocab.max(1)).max(0));
        ui.canvas.line(chip.x + chip.w / 2.0, chip.bottom() + 4.0, chip.x + chip.w / 2.0, chip.bottom() + 4.0 + 18.0 * ids, 1.0, accent(i).with_alpha(0.6 * ids));
        note(ui, Rect::new(chip.x - 20.0, chip.bottom() + 24.0, chip.w + 40.0, 20.0), &id.to_string(), 15.0, accent(i).with_alpha(ids));
        x += w + gap;
    }
}

fn pic_vocab(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let cols = 8usize;
    let rows = 7usize;
    let cw = r.w / cols as f32;
    let ch = (r.h - 30.0) / rows as f32;
    let scroll = (t * 0.6) as usize;
    let sample = &f.vocab_sample;
    for j in 0..rows {
        for i in 0..cols {
            let idx = (j + scroll) * cols + i;
            let appear = phase(t, (j * cols + i) as f32 * 0.015, 0.4, Ease::OutCubic);
            let cell = Rect::new(r.x + i as f32 * cw + 4.0, r.y + j as f32 * ch + 4.0, cw - 8.0, ch - 8.0);
            let lit = hash01(idx as u32, 3) > 0.9;
            ui.canvas.fill_round_rect(cell, 5.0, if lit { c(TEAL).with_alpha(0.22 * appear) } else { white(0.05 * appear) });
            let (tid, word) = if sample.is_empty() { (idx * 1013 % f.vocab.max(1) as usize, format!("#{}", idx)) } else { sample[idx % sample.len()].clone() };
            ui.text.draw_in(ui.canvas, &word, Rect::new(cell.x, cell.y + 4.0, cell.w, cell.h * 0.55), 14.0, Font::Mono, c(INK).with_alpha(appear), 0.5);
            ui.text.draw_in(ui.canvas, &tid.to_string(), Rect::new(cell.x, cell.y + cell.h * 0.55, cell.w, cell.h * 0.4), 10.5, Font::Mono, c(MUTED).with_alpha(appear), 0.5);
        }
    }
    note(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), &format!("V = {}", util::thousands(f.vocab.max(0) as u64)), 14.0, c(GOLD));
}

fn pic_lookup(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // The table: many rows, one picked, its row sliding out as a vector.
    let rows = 26usize;
    let table = Rect::new(r.x + r.w * 0.06, r.y, r.w * 0.36, r.h - 26.0);
    let rh = table.h / rows as f32;
    let pick = ((t / 3.0) as usize * 7 + 9) % rows;
    let k = ease(Ease::InOutCubic, (looped(t, 3.0) * 2.0 - 0.3).clamp(0.0, 1.0));
    for j in 0..rows {
        for i in 0..24 {
            let v = hash01(i as u32, j as u32 + 300);
            let cell = Rect::new(table.x + i as f32 * table.w / 24.0, table.y + j as f32 * rh, table.w / 24.0 - 1.0, rh - 1.0);
            let col = if v > 0.5 { c(ORANGE).with_alpha((v - 0.5) * 1.2) } else { c(BLUE).with_alpha((0.5 - v) * 1.2) };
            ui.canvas.fill_rect(cell, if j == pick { col.with_alpha(1.0) } else { col.with_alpha(0.35) });
        }
    }
    ui.canvas.stroke_round_rect(Rect::new(table.x - 3.0, table.y + pick as f32 * rh - 2.0, table.w + 6.0, rh + 3.0), 3.0, 1.5, c(GOLD));
    note(ui, Rect::new(table.x, table.bottom() + 4.0, table.w, 18.0), &format!("E ∈ ℝ^({} × {})", f.vocab, f.width), 12.0, c(MUTED));
    let id_r = Rect::new(table.x - r.w * 0.055, table.y + pick as f32 * rh - 8.0, r.w * 0.05, rh + 16.0);
    note(ui, id_r, &format!("{}", (pick * 4099) % f.vocab.max(1) as usize), 11.0, c(GOLD));
    // The vector.
    let vec_r = Rect::new(r.x + r.w * 0.56, r.y + r.h * 0.4, r.w * 0.38, 26.0);
    let from_y = table.y + pick as f32 * rh;
    let y = motion::lerp(from_y, vec_r.y, k);
    let x = motion::lerp(table.x, vec_r.x, k);
    let w = motion::lerp(table.w, vec_r.w, k);
    let h = motion::lerp(rh, vec_r.h, k);
    for i in 0..24 {
        let v = hash01(i as u32, pick as u32 + 300);
        let col = if v > 0.5 { c(ORANGE).with_alpha((v - 0.5) * 2.0) } else { c(BLUE).with_alpha((0.5 - v) * 2.0) };
        ui.canvas.fill_rect(Rect::new(x + i as f32 * w / 24.0, y, w / 24.0 - 1.0, h), col);
    }
    note(ui, Rect::new(vec_r.x, vec_r.bottom() + 10.0, vec_r.w, 18.0), &format!("x ∈ ℝ^{}", f.width), 13.0, c(INK).with_alpha(k));
}

/// The sample sentence as chips along a row; returns their centres.
fn token_row(ui: &mut Ui, r: Rect, y: f32, size: f32, lit: &dyn Fn(usize) -> f32) -> Vec<(f32, f32)> {
    let widths: Vec<f32> = SENTENCE.iter().map(|p| ui.text_width(p.trim(), size, Font::Mono) + 18.0).collect();
    let gap = 14.0;
    let total: f32 = widths.iter().sum::<f32>() + gap * (SENTENCE.len() - 1) as f32;
    let mut x = r.x + (r.w - total) / 2.0;
    let mut out = Vec::new();
    for (i, p) in SENTENCE.iter().enumerate() {
        let w = widths[i];
        let l = lit(i);
        let chip = Rect::new(x, y - size, w, size * 2.0);
        ui.canvas.fill_round_rect(chip, 6.0, c(BLUE).with_alpha(0.12 + 0.6 * l));
        ui.text.draw_in(ui.canvas, p.trim(), chip, size, Font::Mono, c(INK), 0.5);
        out.push((x + w / 2.0, y));
        x += w + gap;
    }
    out
}

fn pic_sweep(ui: &mut Ui, r: Rect, t: f32) {
    let n = SENTENCE.len();
    let q = ((t / 2.2) as usize + 2) % n;
    let local = looped(t, 2.2);
    let weights: Vec<f32> = (0..n).map(|j| if j <= q { (0.25 + hash01(q as u32, j as u32)).powi(2) * if j == q { 1.3 } else { 1.0 } } else { 0.0 }).collect();
    let s: f32 = weights.iter().sum::<f32>().max(1e-3);
    let keys_y = r.y + r.h * 0.3;
    let sweep = ease(Ease::InOutCubic, (local * 1.6).min(1.0));
    let lit = |j: usize| if j <= q && (j as f32) <= sweep * q as f32 + 0.01 { weights[j] / s } else { 0.0 };
    let centers = token_row(ui, r, keys_y, 15.0, &|j| lit(j) * 1.4);
    let (qx, _) = centers[q];
    let qy = r.bottom() - 50.0;
    for (j, (x, y)) in centers.iter().enumerate() {
        let w = lit(j);
        if j <= q && w > 0.0 {
            let pts = motion::bezier((qx, qy - 14.0), ((qx + x) / 2.0, (qy + y) / 2.0 + 30.0), (*x, y + 18.0), 20);
            ui.canvas.polyline(&pts, 1.0 + 7.0 * w, c(ORANGE).with_alpha(0.25 + 0.75 * w));
            note(ui, Rect::new(x - 30.0, y - 40.0, 60.0, 16.0), &format!("{:.2}", w), 11.0, c(GOLD).with_alpha(0.4 + 0.6 * w));
        } else if j > q {
            ui.canvas.fill_round_rect(Rect::new(x - 3.0, y - 3.0, 6.0, 6.0), 3.0, white(0.2));
        }
    }
    ui.canvas.fill_circle(qx, qy, 12.0, c(ORANGE));
    ui.canvas.stroke_circle(qx, qy, 16.0 + 6.0 * pulse(t, 1.1), 1.2, c(ORANGE).with_alpha(0.45));
    note(ui, Rect::new(qx - 60.0, qy + 16.0, 120.0, 16.0), "q", 13.0, c(ORANGE));

}

fn pic_weights(ui: &mut Ui, r: Rect, t: f32) {
    let w = r.w.min(720.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + 10.0, w, r.h - 50.0);
    glossary::softmax_bars(ui, g, t, 1.0);
    note(ui, Rect::new(r.x, r.bottom() - 26.0, r.w, 22.0), "pᵢ = e^{zᵢ} / Σ e^{zⱼ}", 15.0, c(GOLD));
    fade_in(ui, r, t);
}

fn pic_causal(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let n = 10usize;
    let side = (r.h - 20.0).min(r.w * 0.5);
    let cell = side / n as f32;
    let ox = r.x + (r.w - side) / 2.0;
    let oy = r.y + (r.h - side) / 2.0;
    let fill = phase(t, 0.3, 3.0, Ease::Linear) * (n * n) as f32;
    let causal = f.kind != Some(ModelKind::SpeechToText) && f.kind != Some(ModelKind::VisionEncoder);
    for i in 0..n {
        for j in 0..n {
            let idx = (i * n + j) as f32;
            let cr = Rect::new(ox + j as f32 * cell + 1.0, oy + i as f32 * cell + 1.0, cell - 2.0, cell - 2.0);
            let masked = causal && j > i;
            if masked {
                ui.canvas.fill_rect(cr, white(0.025));
                continue;
            }
            let v = hash01(i as u32, j as u32 + 17).powi(2) + if j == 0 { 0.4 } else { 0.0 } + if i == j { 0.3 } else { 0.0 };
            let a = if idx <= fill { 1.0 } else { 0.0 };
            ui.canvas.fill_rect(cr, c(TEAL).with_alpha((0.1 + 0.8 * v.min(1.0)) * a));
        }
    }
    if causal {
        let k = phase(t, 3.2, 0.8, Ease::OutCubic);
        ui.canvas.line(ox, oy, ox + side * k, oy + side * k, 2.0, c(GOLD).with_alpha(0.8));
        note(ui, Rect::new(ox + side * 0.55, oy + side * 0.12, side * 0.45, 18.0), "−∞", 15.0, c(MUTED).with_alpha(k));
    }
    note(ui, Rect::new(ox - 50.0, oy + side / 2.0 - 8.0, 40.0, 16.0), "q", 13.0, c(ORANGE));
    note(ui, Rect::new(ox, oy - 20.0, side, 16.0), "k", 13.0, c(BLUE));
}

fn pic_heads(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let heads = f.heads.max(1) as usize;
    let shown = heads.min(32);
    let split = ease(Ease::InOutCubic, (pulse(t, 6.0) * 1.6 - 0.2).clamp(0.0, 1.0));
    let k_in = phase(t, 0.0, 0.8, Ease::OutCubic);
    let w = r.w * 0.86;
    let x0 = r.x + (r.w - w) / 2.0;
    let seg = w / shown as f32;
    let cy = r.y + r.h * 0.5;
    note(ui, Rect::new(x0, r.y, w, 18.0), &format!("d = {} = {} × {}", f.width, heads, f.head_dim), 13.0, c(INK).with_alpha(k_in));
    for i in 0..shown {
        let spread = (i as f32 - (shown as f32 - 1.0) / 2.0) * 4.0 * split;
        let lift = (if i % 2 == 0 { -1.0 } else { 1.0 }) * r.h * 0.16 * split;
        let x = x0 + seg * i as f32 + spread;
        let rect = Rect::new(x + 1.0, cy - 10.0 + lift, seg - 3.0, 20.0);
        ui.canvas.fill_round_rect(rect, 3.0, accent(i).with_alpha(0.75 * k_in));
        if split > 0.4 {
            // Each head's own little attention pattern.
            let a = (split - 0.4) / 0.6;
            let py = if lift < 0.0 { rect.y - 26.0 } else { rect.bottom() + 6.0 };
            for b in 0..4 {
                let h = 4.0 + 16.0 * hash01(i as u32, b + (t * 0.5) as u32);
                ui.canvas.fill_rect(Rect::new(rect.x + b as f32 * (rect.w / 4.0), py + 20.0 - h, (rect.w / 4.0 - 1.0).max(1.0), h), accent(i).with_alpha(0.55 * a));
            }
        }
    }
    if heads > shown {
        note(ui, Rect::new(x0, r.bottom() - 18.0, w, 16.0), &trf("{} of {}", &[&shown, &heads]), 11.0, c(MUTED));
    }
}

fn pic_groups(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let heads = f.heads.max(1) as usize;
    let kv = f.kv_heads.clamp(1, heads as i64) as usize;
    let qs = heads.min(32);
    let ks = kv.min(qs);
    let w = r.w * 0.86;
    let x0 = r.x + (r.w - w) / 2.0;
    let qy = r.y + r.h * 0.22;
    let ky = r.y + r.h * 0.74;
    let k = phase(t, 0.3, 1.5, Ease::InOutCubic);
    let group = (qs / ks).max(1);
    let qx = |i: usize| x0 + w * (i as f32 + 0.5) / qs as f32;
    let kx = |j: usize| x0 + w * (j as f32 + 0.5) / ks as f32;
    for i in 0..qs {
        let g = (i / group).min(ks - 1);
        let lit = 0.35 + 0.65 * pulse(t + g as f32 * 0.3, 2.5);
        ui.canvas.line(qx(i), qy + 9.0, motion::lerp(qx(i), kx(g), k), motion::lerp(qy + 9.0, ky - 11.0, k), 1.2, accent(g).with_alpha(0.5 * lit));
    }
    let qw = (w / qs as f32 - 3.0).clamp(4.0, 22.0);
    for i in 0..qs {
        let g = (i / group).min(ks - 1);
        ui.canvas.fill_round_rect(Rect::new(qx(i) - qw / 2.0, qy - 9.0, qw, 18.0), 3.0, accent(g).with_alpha(0.8));
    }
    let kw = (w / ks as f32 - 8.0).clamp(10.0, 60.0);
    for j in 0..ks {
        ui.canvas.fill_round_rect(Rect::new(kx(j) - kw / 2.0, ky - 11.0, kw, 22.0), 4.0, accent(j));
    }
    note(ui, Rect::new(r.x, qy - 34.0, r.w, 16.0), &format!("Q × {heads}"), 12.0, c(INK));
    note(ui, Rect::new(r.x, ky + 18.0, r.w, 16.0), &format!("K, V × {kv}"), 12.0, c(INK));
}

fn pic_cache(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let layers = (f.layers.max(1) as usize).min(16);
    let steps = 24usize;
    let filled = ((looped(t, 8.0) * (steps as f32 + 4.0)) as usize).min(steps);
    let cw = (r.w - 60.0) / steps as f32;
    let rh = (r.h - 40.0) / layers as f32;
    for l in 0..layers {
        let y = r.y + l as f32 * rh;
        for s in 0..steps {
            let x = r.x + 50.0 + s as f32 * cw;
            let on = s < filled;
            let fresh = on && s + 1 == filled;
            let half = (rh - 3.0) / 2.0;
            ui.canvas.fill_rect(Rect::new(x, y, cw - 2.0, half), if fresh { c(ORANGE) } else if on { c(BLUE).with_alpha(0.6) } else { white(0.04) });
            ui.canvas.fill_rect(Rect::new(x, y + half + 1.0, cw - 2.0, half), if fresh { c(ORANGE) } else if on { c(TEAL).with_alpha(0.6) } else { white(0.04) });
        }
        if l == 0 {
            ui.text.draw(ui.canvas, "K V", r.x, y + rh * 0.8, 10.0, Font::Mono, c(MUTED));
        }
    }
    let total = f.kv_bytes_per_token() * filled as f64;
    note(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), &trf("{} tokens → {}", &[&filled, &util::bytes(total)]), 14.0, c(GOLD));
}

fn pic_ffn(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let d = f.width.max(1) as f32;
    let ff = f.ff.max(1) as f32;
    let ratio = (ff / d).clamp(1.0, 8.0);
    let base_h = r.h * 0.7 / ratio.sqrt().max(1.0);
    let wide_h = (base_h * ratio).min(r.h * 0.92);
    let cy = r.y + r.h / 2.0;
    let xs = [r.x + r.w * 0.14, r.x + r.w * 0.5, r.x + r.w * 0.86];
    let hs = [base_h, wide_h, base_h];
    let k = phase(t, 0.2, 1.2, Ease::OutCubic);
    let cols = [c(BLUE), c(PURPLE), c(TEAL)];
    for i in 0..3 {
        let h = hs[i] * if i == 1 { k } else { 1.0 };
        let rect = Rect::new(xs[i] - 14.0, cy - h / 2.0, 28.0, h);
        let cells = (h / 6.0) as usize;
        for c_ in 0..cells {
            let v = hash01(i as u32 * 97 + c_ as u32, (t * 1.5) as u32);
            let on = if i == 1 { v > 0.45 } else { true };
            ui.canvas.fill_rect(Rect::new(rect.x, rect.y + c_ as f32 * 6.0, rect.w, 5.0), cols[i].with_alpha(if on { 0.35 + 0.6 * v } else { 0.06 }));
        }
    }
    // Connections fanning out and back in, with signal flowing.
    for i in 0..2 {
        for s in 0..9 {
            let a = (s as f32 + 0.5) / 9.0;
            let (h0, h1) = (hs[i] * if i == 1 { k } else { 1.0 }, hs[i + 1] * if i == 0 { k } else { 1.0 });
            let p0 = (xs[i] + 16.0, cy - h0 / 2.0 + a * h0);
            let p1 = (xs[i + 1] - 16.0, cy - h1 / 2.0 + a * h1);
            let path = Path::new(vec![p0, p1]);
            ui.canvas.line(p0.0, p0.1, p1.0, p1.1, 1.0, white(0.08));
            motion::particles(ui.canvas, &path, t + s as f32 * 0.13 + i as f32 * 0.5, 2, 0.5, 2.2, cols[i + 1].with_alpha(0.9));
        }
    }
    note(ui, Rect::new(xs[0] - 60.0, cy + hs[0] / 2.0 + 10.0, 120.0, 18.0), &format!("d = {}", f.width), 12.0, c(INK));
    note(ui, Rect::new(xs[1] - 80.0, cy + wide_h * k / 2.0 + 6.0, 160.0, 18.0), &format!("{} = {}", f.act, f.ff), 12.0, c(INK));
    note(ui, Rect::new(xs[2] - 60.0, cy + hs[2] / 2.0 + 10.0, 120.0, 18.0), &format!("d = {}", f.width), 12.0, c(INK));
}

fn pic_experts(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let n = (f.experts.max(2) as usize).min(128);
    let k = (f.experts_used.max(1) as usize).min(n);
    let cols = (n as f32).sqrt().ceil() as usize * 2;
    let rows = n.div_ceil(cols);
    let grid = Rect::new(r.x + r.w * 0.34, r.y + 10.0, r.w * 0.62, r.h - 40.0);
    let cw = grid.w / cols as f32;
    let ch = (grid.h / rows as f32).min(cw);
    let step = (t / 1.6) as u32;
    let mut scores: Vec<(usize, f32)> = (0..n).map(|i| (i, hash01(step, i as u32))).collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let chosen: Vec<usize> = scores.iter().take(k).map(|s| s.0).collect();
    let local = ease(Ease::OutCubic, (looped(t, 1.6) * 2.5).min(1.0));
    let token = (r.x + r.w * 0.06, r.y + r.h / 2.0);
    let router = Rect::new(r.x + r.w * 0.18, r.y + r.h / 2.0 - 40.0, 26.0, 80.0);
    ui.canvas.fill_circle(token.0, token.1, 10.0, c(ORANGE));
    arrow(ui.canvas, (token.0 + 12.0, token.1), (router.x - 4.0, token.1), 1.5, 7.0, white(0.4));
    ui.canvas.fill_round_rect(router, 5.0, c(GOLD).with_alpha(0.85));
    note(ui, Rect::new(router.x - 50.0, router.bottom() + 6.0, router.w + 100.0, 16.0), &tr_dyn(glossary::get("router").map_or("Router", |t| t.name)), 11.0, c(GOLD));
    for i in 0..n {
        let (gx, gy) = (i % cols, i / cols);
        let cell = Rect::new(grid.x + gx as f32 * cw + 2.0, grid.y + gy as f32 * ch + 2.0, cw - 4.0, ch - 4.0);
        let on = chosen.contains(&i);
        if on {
            let (ex, ey) = (cell.x + cell.w / 2.0, cell.y + cell.h / 2.0);
            let (sx, sy) = (router.right(), router.y + router.h / 2.0);
            ui.canvas.line(sx, sy, motion::lerp(sx, ex, local), motion::lerp(sy, ey, local), 2.0, c(TEAL).with_alpha(0.85));
        }
        ui.canvas.fill_round_rect(cell, 3.0, if on { c(TEAL).with_alpha(0.3 + 0.7 * local) } else { white(0.07) });
    }
    note(ui, Rect::new(grid.x, r.bottom() - 22.0, grid.w, 20.0), &format!("top-{k} of {n}"), 14.0, c(GOLD));
}

fn pic_residual(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let layers = f.layers.max(1) as usize;
    let shown = layers.min(28);
    let y = r.y + r.h * 0.62;
    let k = phase(t, 0.0, 6.0, Ease::Linear);
    let x0 = r.x + 20.0;
    let x1 = r.right() - 20.0;
    let step = (x1 - x0) / shown as f32;
    // The stream thickens as layers write into it.
    for s in 0..shown {
        let a = x0 + s as f32 * step;
        let reached = (k * shown as f32 - s as f32).clamp(0.0, 1.0);
        let wdt = 3.0 + 10.0 * (s as f32 / shown as f32) * reached + 3.0 * (1.0 - reached) * 0.0;
        ui.canvas.line(a, y, a + step, y, wdt.max(3.0), c(TEAL).with_alpha(0.25 + 0.45 * reached));
    }
    for s in 0..shown {
        let bx = x0 + (s as f32 + 0.5) * step;
        let reached = (k * shown as f32 - s as f32).clamp(0.0, 1.0);
        let bh = r.h * 0.2;
        let block = Rect::new(bx - step * 0.32, r.y + r.h * 0.2, step * 0.64, bh);
        let lit = (1.0 - (k * shown as f32 - s as f32 - 0.5).abs()).clamp(0.0, 1.0);
        ui.canvas.fill_round_rect(block, 3.0, accent(s % 2 + 1).with_alpha(0.15 + 0.35 * reached + 0.4 * lit));
        ui.canvas.line(bx - step * 0.15, y - 4.0, bx - step * 0.15, block.bottom(), 1.0, white(0.15 + 0.3 * reached));
        arrow(ui.canvas, (bx + step * 0.15, block.bottom()), (bx + step * 0.15, y - 6.0), 1.2, 5.0, white(0.15 + 0.6 * lit));
    }
    let path = Path::new(vec![(x0, y), (x1, y)]);
    motion::particles(ui.canvas, &path, t, 10, 0.15, 2.5, c(INK));
    note(ui, Rect::new(x0, y + 22.0, x1 - x0, 18.0), &format!("h = x + Σ fₗ(h)   l = 1 … {layers}"), 13.0, c(GOLD));
}

fn pic_rope(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let d = f.head_dim.max(8) as f32;
    let picks = [0.0, d / 8.0, d / 4.0, d / 2.0 - 1.0];
    let pos = (t * 1.5).floor();
    let rad = (r.h * 0.28).min(r.w / 10.0);
    for (n_, i) in picks.iter().enumerate() {
        let theta = (f.rope_theta as f32).powf(-2.0 * i / d);
        let cx = r.x + r.w * (n_ as f32 + 0.5) / 4.0;
        let cy = r.y + r.h * 0.45;
        ui.canvas.stroke_circle(cx, cy, rad, 1.0, white(0.15));
        // Ticks at each earlier position, so the speed is visible.
        for p in 0..=(pos as i32).min(24) {
            let a = p as f32 * theta;
            ui.canvas.fill_circle(cx + a.cos() * rad, cy - a.sin() * rad, 2.0, accent(n_).with_alpha(0.25));
        }
        let a = (t * 1.5) * theta;
        arrow(ui.canvas, (cx, cy), (cx + a.cos() * rad, cy - a.sin() * rad), 2.5, 9.0, accent(n_));
        note(ui, Rect::new(cx - rad - 10.0, cy + rad + 12.0, 2.0 * rad + 20.0, 16.0), &format!("i = {}", *i as i64), 11.0, c(MUTED));
        note(ui, Rect::new(cx - rad - 10.0, cy + rad + 30.0, 2.0 * rad + 20.0, 16.0), &format!("θ = {:.2e}", theta), 11.0, c(INK));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("m = {}   base = {}", pos as i64, theta_text(f.rope_theta)), 13.0, c(GOLD));
}

fn pic_logits(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let words: Vec<String> = if f.next_words.len() >= 8 { f.next_words.iter().map(|v| v.1.clone()).collect() } else { NEXT.iter().map(|s| s.trim().to_string()).collect() };
    let logits = [3.1f32, 2.4, 1.7, 1.1, 0.6, 0.0, -0.6, -1.2];
    let k = ease(Ease::InOutCubic, (looped(t, 7.0) * 2.0 - 0.6).clamp(0.0, 1.0));
    let e: Vec<f32> = logits.iter().map(|z| (z - 3.1).exp()).collect();
    let s: f32 = e.iter().sum();
    let n_ = logits.len();
    let bw = r.w * 0.8 / n_ as f32;
    let x0 = r.x + r.w * 0.1;
    let base = r.y + r.h * 0.66;
    ui.canvas.fill_rect(Rect::new(x0, base, bw * n_ as f32, 1.0), white(0.2));
    for i in 0..n_ {
        let z = logits[i] / 3.5;
        let p = e[i] / s;
        let h = motion::lerp(z * r.h * 0.5, p * r.h * 0.62, k);
        let x = x0 + i as f32 * bw + bw * 0.15;
        let rect = if h >= 0.0 { Rect::new(x, base - h, bw * 0.7, h.max(1.0)) } else { Rect::new(x, base, bw * 0.7, -h) };
        ui.canvas.fill_round_rect(rect, 3.0, c(BLUE).mix(c(TEAL), k).with_alpha(0.9));
        let lbl = if k < 0.5 { format!("{:+.1}", logits[i]) } else { format!("{:.0}%", p * 100.0) };
        note(ui, Rect::new(x - 10.0, if h >= 0.0 { base - h - 18.0 } else { base - 18.0 }, bw * 0.7 + 20.0, 16.0), &lbl, 11.0, c(GOLD));
        note(ui, Rect::new(x - 10.0, base + r.h * 0.18, bw * 0.7 + 20.0, 16.0), &words[i], 13.0, c(INK));
        if let Some((id, _)) = f.next_words.get(i) {
            note(ui, Rect::new(x - 10.0, base + r.h * 0.18 + 18.0, bw * 0.7 + 20.0, 14.0), &id.to_string(), 10.5, c(MUTED));
        }
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), if k < 0.5 { "z = h · W_U" } else { "p = softmax(z)" }, 13.0, c(MUTED));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} of {}", &[&n_, &util::thousands(f.vocab.max(0) as u64)]), 11.0, c(MUTED));
}

fn pic_sampling(ui: &mut Ui, r: Rect, t: f32) {
    let w = r.w.min(720.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + 20.0, w, r.h - 60.0);
    glossary::animate(ui, g, Anim::Sampling, t);
    note(ui, Rect::new(r.x, r.bottom() - 26.0, r.w, 22.0), "t ~ p   (top-k · top-p · min-p)", 14.0, c(GOLD));
    fade_in(ui, r, t);
}

fn pic_qblocks(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let blocks = 6usize;
    let per = 32usize;
    let bw = r.w * 0.9 / blocks as f32;
    let x0 = r.x + r.w * 0.05;
    let cy = r.y + r.h * 0.45;
    let k = phase(t, 0.4, 2.0, Ease::InOutCubic);
    let bits = f.quant.as_ref().map(|q| q.1).unwrap_or(4.5);
    let levels = 2f32.powi(bits.floor().clamp(2.0, 8.0) as i32);
    for b in 0..blocks {
        let bx = x0 + b as f32 * bw;
        let scale = 0.5 + hash01(b as u32, 5);
        ui.canvas.fill_round_rect(Rect::new(bx + 2.0, cy - r.h * 0.3, bw - 4.0, r.h * 0.6), 6.0, white(0.04));
        for i in 0..per {
            let v = (hash01(b as u32, i as u32) - 0.5) * 2.0 * scale;
            let q = (v / scale * levels / 2.0).round() / (levels / 2.0) * scale;
            let y = motion::lerp(v, q, k);
            let x = bx + 6.0 + i as f32 * (bw - 12.0) / per as f32;
            ui.canvas.fill_rect(Rect::new(x, cy - y * r.h * 0.22 - 1.5, (bw - 12.0) / per as f32 - 1.0, 3.0), c(GOLD).mix(c(TEAL), k));
        }
        let sc = Rect::new(bx + bw / 2.0 - 24.0, cy + r.h * 0.3 + 6.0, 48.0, 18.0);
        ui.canvas.fill_round_rect(sc, 4.0, c(PINK).with_alpha(0.25 + 0.5 * k));
        note(ui, sc, &format!("×{scale:.2}"), 10.5, c(INK));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("{} · {} weights per block", &[&f.quant.as_ref().map(|q| q.0.clone()).unwrap_or_else(|| "Q4".into()), &per]), 13.0, c(GOLD));
}

fn pic_encdec(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let e = f.enc_layers.max(1) as usize;
    let d = f.dec_layers.max(1) as usize;
    let col_w = r.w * 0.26;
    let enc = Rect::new(r.x + r.w * 0.12, r.y + 16.0, col_w, r.h - 50.0);
    let dec = Rect::new(r.right() - r.w * 0.12 - col_w, r.y + 16.0, col_w, r.h - 50.0);
    let k = phase(t, 0.2, 1.4, Ease::OutCubic);
    for (stack, n_, col) in [(enc, e.min(24), c(BLUE)), (dec, d.min(24), c(ORANGE))] {
        let sh = stack.h / n_ as f32;
        for i in 0..n_ {
            let a = ((k * n_ as f32 * 1.3 - i as f32) / 2.0).clamp(0.0, 1.0);
            ui.canvas.fill_round_rect(Rect::new(stack.x, stack.bottom() - (i + 1) as f32 * sh + 1.0, stack.w * a, sh - 2.0), 3.0, col.with_alpha(0.3 + 0.4 * a));
        }
    }
    note(ui, Rect::new(enc.x, enc.bottom() + 8.0, enc.w, 18.0), &format!("{} × {e}", tr("Encoder")), 13.0, c(BLUE));
    note(ui, Rect::new(dec.x, dec.bottom() + 8.0, dec.w, 18.0), &format!("{} × {d}", tr("Decoder")), 13.0, c(ORANGE));
    // Cross-attention links from the top of the encoder into every decoder layer.
    let dn = d.min(24);
    let sh = dec.h / dn as f32;
    for i in 0..dn {
        let y = dec.bottom() - (i as f32 + 0.5) * sh;
        let lit = pulse(t + i as f32 * 0.15, 2.0);
        if i % 2 == 0 || dn < 10 {
            ui.canvas.line(enc.right() + 4.0, enc.y + 8.0, dec.x - 4.0, y, 1.0, c(GOLD).with_alpha(0.1 + 0.4 * lit * k));
        }
    }
    let path = Path::new(vec![(enc.right() + 4.0, enc.y + 8.0), (dec.x - 4.0, dec.y + dec.h / 2.0)]);
    motion::particles(ui.canvas, &path, t, 5, 0.4, 2.5, c(GOLD));
}

fn pic_spectro(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // A waveform on the left becomes the spectrogram on the right.
    let wave_r = Rect::new(r.x, r.y + r.h * 0.25, r.w * 0.3, r.h * 0.5);
    let mut pts = Vec::new();
    for i in 0..120 {
        let x = i as f32 / 120.0;
        let env = (x * 9.0 + t * 2.0).sin().abs() * 0.7 + 0.2;
        let y = (x * 140.0 + t * 25.0).sin() * env * (0.6 + 0.4 * (x * 31.0).sin());
        pts.push((wave_r.x + x * wave_r.w, wave_r.y + wave_r.h / 2.0 - y * wave_r.h * 0.45));
    }
    ui.canvas.polyline(&pts, 1.4, c(TEAL));
    arrow(ui.canvas, (wave_r.right() + 12.0, wave_r.y + wave_r.h / 2.0), (wave_r.right() + 52.0, wave_r.y + wave_r.h / 2.0), 2.0, 9.0, white(0.5));
    let spec = Rect::new(wave_r.right() + 66.0, r.y + 10.0, r.right() - wave_r.right() - 70.0, r.h - 40.0);
    glossary::animate(ui, spec, Anim::Spectrogram, t);
    note(ui, Rect::new(spec.x, spec.bottom() + 6.0, spec.w, 18.0), &trf("{} mel bands × 100 frames a second", &[&f.mel]), 12.0, c(GOLD));
    fade_in(ui, r, t);
}

fn pic_soundconv(ui: &mut Ui, r: Rect, t: f32) {
    let spec = Rect::new(r.x, r.y + 6.0, r.w, r.h * 0.45);
    glossary::animate(ui, spec, Anim::Spectrogram, t * 0.3);
    let k = looped(t, 5.0);
    let kx = spec.x + k * (spec.w - 40.0);
    ui.canvas.stroke_round_rect(Rect::new(kx, spec.y - 2.0, 40.0, spec.h + 4.0), 3.0, 2.0, c(ORANGE));
    // The shorter row of vectors it writes.
    let n_ = 30;
    let y = r.y + r.h * 0.7;
    let cw = r.w / n_ as f32;
    for i in 0..n_ {
        let done = (i as f32 / n_ as f32) <= k;
        ui.canvas.fill_round_rect(Rect::new(r.x + i as f32 * cw + 2.0, y, cw - 4.0, r.h * 0.18), 3.0, if done { c(BLUE).with_alpha(0.75) } else { white(0.05) });
    }
    arrow(ui.canvas, (kx + 20.0, spec.bottom() + 4.0), (r.x + (k * n_ as f32).floor() * cw + cw / 2.0, y - 4.0), 1.5, 7.0, c(ORANGE).with_alpha(0.7));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), "conv1d · stride 2", 12.0, c(MUTED));
}

fn pic_pooled(ui: &mut Ui, r: Rect, t: f32) {
    let g = 6usize;
    let side = (r.h * 0.8).min(r.w * 0.35);
    let cell = side / g as f32;
    let ox = r.x + r.w * 0.12;
    let oy = r.y + (r.h - side) / 2.0;
    let k = ease(Ease::InOutCubic, (pulse(t, 6.0) * 1.4 - 0.2).clamp(0.0, 1.0));
    let target = (r.x + r.w * 0.78, r.y + r.h / 2.0);
    for i in 0..g * g {
        let (gx, gy) = (i % g, i / g);
        let from = (ox + gx as f32 * cell + cell / 2.0, oy + gy as f32 * cell + cell / 2.0);
        let x = motion::lerp(from.0, target.0, k);
        let y = motion::lerp(from.1, target.1, k);
        let s = motion::lerp(cell - 3.0, 6.0, k);
        ui.canvas.fill_round_rect(Rect::new(x - s / 2.0, y - s / 2.0, s, s), 2.0, accent(i % 5).with_alpha(0.8 - 0.4 * k));
    }
    let bar = Rect::new(target.0 - 8.0, target.1 - r.h * 0.35, 16.0, r.h * 0.7);
    for j in 0..24 {
        let v = hash01(j, 9);
        ui.canvas.fill_rect(Rect::new(bar.x, bar.y + j as f32 * bar.h / 24.0, bar.w, bar.h / 24.0 - 1.0), c(GOLD).with_alpha(k * (0.3 + 0.7 * v)));
    }
}

fn pic_netfile(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // The graph as a chain of operator blocks lighting up in order.
    let ops = f.nodes.clamp(3, 18);
    let w = r.w / ops as f32;
    let y = r.y + r.h * 0.45;
    let k = looped(t, 6.0) * ops as f32;
    for i in 0..ops {
        let x = r.x + i as f32 * w + w / 2.0;
        let lit = (1.0 - (k - i as f32).abs()).clamp(0.0, 1.0);
        let h = 30.0 + 40.0 * hash01(i as u32, 2);
        ui.canvas.fill_round_rect(Rect::new(x - w * 0.35, y - h / 2.0, w * 0.7, h), 4.0, accent(i % 4).with_alpha(0.25 + 0.7 * lit));
        if i + 1 < ops {
            arrow(ui.canvas, (x + w * 0.36, y), (x + w * 0.64, y), 1.2, 5.0, white(0.3));
        }
    }
    note(ui, Rect::new(r.x, r.bottom() - 30.0, r.w, 20.0), &trf("{} operations · {} parameters", &[&f.nodes, &util::count(f.params)]), 14.0, c(GOLD));
}

/// The operators the graph contains, most used first (control flow highlighted).
fn pic_ops(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let shown: Vec<&(String, usize)> = f.census.iter().take(14).collect();
    if shown.is_empty() {
        return pic_netfile(ui, r, t, f);
    }
    let top = shown[0].1.max(1) as f32;
    let rh = ((r.h - 30.0) / shown.len() as f32).min(26.0);
    let lw = (r.w * 0.34).min(170.0);
    let x0 = r.x + r.w * 0.08 + lw;
    let bw = (r.w * 0.78 - lw).max(24.0);
    for (i, (op, k)) in shown.iter().enumerate() {
        let a = phase(t, 0.1 + i as f32 * 0.08, 0.6, Ease::OutCubic);
        let y = r.y + 10.0 + i as f32 * rh;
        let ctrl = matches!(op.as_str(), "If" | "Loop" | "Scan");
        ui.text.draw_in(ui.canvas, op, Rect::new(x0 - lw - 10.0, y, lw, rh), (rh * 0.55).min(13.0), Font::Mono, c(INK), 1.0);
        let w = (*k as f32 / top).sqrt() * bw * a;
        ui.canvas.fill_round_rect(Rect::new(x0, y + rh * 0.18, w.max(2.0), rh * 0.64), 3.0, if ctrl { c(PINK) } else { accent(i % 3 + 1) }.with_alpha(0.85));
        ui.text.draw(ui.canvas, &k.to_string(), x0 + w + 8.0, y + rh * 0.72, (rh * 0.5).min(12.0), Font::Mono, c(GOLD).with_alpha(a));
    }
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} operations · {} parameters", &[&f.nodes, &util::count(f.params)]), 12.0, c(MUTED));
}

fn pic_gates(ui: &mut Ui, r: Rect, t: f32) {
    // Three gates on three lanes: forget, input, output, each opening in its own rhythm.
    let names = ["f", "i", "o"];
    for (n_, name) in names.iter().enumerate() {
        let lane = Rect::new(r.x, r.y + r.h * (n_ as f32 / 3.0) + 6.0, r.w, r.h / 3.0 - 16.0);
        ui.canvas.fill_round_rect(lane, 8.0, white(0.025));
        let open = ease(Ease::InOutCubic, pulse(t + n_ as f32 * 0.9, 3.2));
        let y = lane.y + lane.h / 2.0;
        let gx = lane.x + lane.w * 0.5;
        let path_in = Path::new(vec![(lane.x + 40.0, y), (gx - 8.0, y)]);
        motion::particles(ui.canvas, &path_in, t + n_ as f32, 8, 0.5, 3.0, accent(n_ + 1));
        let half = lane.h * 0.45 * (1.0 - open);
        ui.canvas.fill_round_rect(Rect::new(gx - 5.0, lane.y, 10.0, half), 3.0, c(GOLD));
        ui.canvas.fill_round_rect(Rect::new(gx - 5.0, lane.bottom() - half, 10.0, half), 3.0, c(GOLD));
        for i in 0..8 {
            let kk = (t * 0.5 + i as f32 / 8.0).rem_euclid(1.0);
            let x = gx + 10.0 + kk * (lane.w * 0.45 - 20.0);
            ui.canvas.fill_circle(x, y, 3.0 * open.max(0.05), accent(n_ + 1).with_alpha(open * (kk * std::f32::consts::PI).sin()));
        }
        ui.text.draw(ui.canvas, name, lane.x + 8.0, y + 6.0, 16.0, Font::Mono, c(GOLD));
        note(ui, Rect::new(lane.right() - 90.0, y - 8.0, 90.0, 16.0), &format!("σ = {open:.2}"), 11.0, c(MUTED));
    }
}

fn theta_text(v: f64) -> String {
    if v.fract() == 0.0 && v < 1e12 {
        util::thousands(v as u64)
    } else {
        util::num(v)
    }
}

/// The gated block: the input splits into a gate path (through SiLU) and an up path; they
/// multiply, and the down projection brings the result back to the model's width.
fn pic_swiglu(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let cy = r.y + r.h / 2.0;
    let x_in = r.x + r.w * 0.08;
    let x_mid = r.x + r.w * 0.42;
    let x_mul = r.x + r.w * 0.64;
    let x_out = r.x + r.w * 0.9;
    let up_y = cy - r.h * 0.26;
    let gate_y = cy + r.h * 0.26;
    let open = ease(Ease::InOutCubic, pulse(t, 3.0));
    let bar = |ui: &mut Ui, x: f32, y: f32, h: f32, col: Color, label: &str| {
        let cells = (h / 7.0) as usize;
        for i in 0..cells {
            let v = hash01(i as u32, (x as u32) ^ (t * 1.3) as u32);
            ui.canvas.fill_rect(Rect::new(x - 12.0, y - h / 2.0 + i as f32 * 7.0, 24.0, 6.0), col.with_alpha(0.3 + 0.6 * v));
        }
        note(ui, Rect::new(x - 80.0, y + h / 2.0 + 6.0, 160.0, 16.0), label, 11.5, c(MUTED));
    };
    bar(ui, x_in, cy, r.h * 0.34, c(BLUE), &format!("x · {}", f.width));
    bar(ui, x_mid, up_y, r.h * 0.3, c(PURPLE), "x W_up");
    bar(ui, x_mid, gate_y, r.h * 0.3, c(GOLD), "SiLU(x W_gate)");
    for (y, col) in [(up_y, c(PURPLE)), (gate_y, c(GOLD))] {
        let p = Path::new(vec![(x_in + 14.0, cy), (x_mid - 16.0, y)]);
        ui.canvas.line(x_in + 14.0, cy, x_mid - 16.0, y, 1.2, white(0.12));
        motion::particles(ui.canvas, &p, t, 5, 0.6, 2.5, col);
    }
    // The gate path controls how much of the up path reaches the product.
    let p_up = Path::new(vec![(x_mid + 16.0, up_y), (x_mul - 18.0, cy - 4.0)]);
    ui.canvas.line(x_mid + 16.0, up_y, x_mul - 18.0, cy - 4.0, 1.2, white(0.12));
    for i in 0..6 {
        let k = (t * 0.6 + i as f32 / 6.0).rem_euclid(1.0);
        let (x, y) = p_up.at(k);
        ui.canvas.fill_circle(x, y, 2.6, c(PURPLE).with_alpha((0.2 + 0.8 * open) * (k * std::f32::consts::PI).sin()));
    }
    let p_gate = Path::new(vec![(x_mid + 16.0, gate_y), (x_mul - 18.0, cy + 4.0)]);
    ui.canvas.line(x_mid + 16.0, gate_y, x_mul - 18.0, cy + 4.0, 1.2 + 3.0 * open, c(GOLD).with_alpha(0.25 + 0.5 * open));
    motion::particles(ui.canvas, &p_gate, t, 4, 0.6, 2.5, c(GOLD));
    ui.canvas.fill_circle(x_mul, cy, 16.0, white(0.08));
    ui.canvas.stroke_circle(x_mul, cy, 16.0, 1.5, c(INK).with_alpha(0.5));
    note(ui, Rect::new(x_mul - 16.0, cy - 9.0, 32.0, 18.0), "⊙", 16.0, c(INK));
    note(ui, Rect::new(x_mul - 60.0, cy + 22.0, 120.0, 16.0), &format!("σ ≈ {open:.2}"), 11.0, c(GOLD));
    let p_out = Path::new(vec![(x_mul + 18.0, cy), (x_out - 16.0, cy)]);
    arrow(ui.canvas, (x_mul + 18.0, cy), (x_out - 16.0, cy), 1.5, 8.0, white(0.25));
    motion::particles(ui.canvas, &p_out, t, 4, 0.5, 3.0 * (0.3 + 0.7 * open), c(TEAL));
    bar(ui, x_out, cy, r.h * 0.34, c(TEAL), &format!("W_down · {}", f.width));
    fade_in(ui, r, t);
}

fn pic_classes(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let n_ = f.classes.clamp(2, 10);
    let labels: Vec<String> = (0..n_).map(|i| f.labels.get(i).cloned().unwrap_or_else(|| i.to_string())).collect();
    let win = (hash01((t / 4.0) as u32, 1) * n_ as f32) as usize % n_;
    let k = ease(Ease::OutCubic, (looped(t, 4.0) * 2.0).min(1.0));
    let bh = ((r.h - 20.0) / n_ as f32).min(44.0);
    let lw = r.w * 0.22;
    let r = Rect::new(r.x, r.y + (r.h - bh * n_ as f32) / 2.0, r.w, bh * n_ as f32);
    for i in 0..n_ {
        let p = if i == win { 0.62 } else { 0.38 / (n_ - 1) as f32 * (0.5 + hash01(i as u32, (t / 4.0) as u32)) };
        let y = r.y + i as f32 * bh;
        let lab = ui.text.fit(&labels[i], lw - 12.0, 13.0, Font::Mono, ui.canvas.scale);
        ui.text.draw_in(ui.canvas, &lab, Rect::new(r.x + r.w * 0.1, y, lw - 12.0, bh - 4.0), 13.0, Font::Mono, c(INK), 1.0);
        let bar = Rect::new(r.x + r.w * 0.1 + lw, y + 3.0, (r.w * 0.55) * p * k, bh - 8.0);
        ui.canvas.fill_round_rect(bar, 3.0, if i == win { c(ORANGE) } else { c(TEAL).with_alpha(0.5) });
        note(ui, Rect::new(bar.right() + 6.0, y, 60.0, bh - 4.0), &format!("{:.0}%", p * k * 100.0), 11.0, c(GOLD));
    }
}


// ---- scenes drawn from measured numbers ----

/// Words as chips along a row, shrunk to fit; returns their centres.
fn word_row(ui: &mut Ui, r: Rect, y: f32, size: f32, words: &[String], lit: &dyn Fn(usize) -> f32) -> Vec<(f32, f32)> {
    let gap = 10.0;
    let mut size = size;
    let mut widths: Vec<f32> = Vec::new();
    for _ in 0..4 {
        widths = words.iter().map(|p| ui.text_width(p.trim(), size, Font::Mono).max(size * 0.6) + 16.0).collect();
        if widths.iter().sum::<f32>() + gap * words.len().saturating_sub(1) as f32 <= r.w || size < 10.0 {
            break;
        }
        size *= 0.8;
    }
    let total: f32 = widths.iter().sum::<f32>() + gap * words.len().saturating_sub(1) as f32;
    let mut x = r.x + ((r.w - total) / 2.0).max(0.0);
    let mut out = Vec::new();
    for (i, p) in words.iter().enumerate() {
        let w = widths[i];
        let l = lit(i);
        let chip = Rect::new(x, y - size, w, size * 2.0);
        ui.canvas.fill_round_rect(chip, 6.0, c(BLUE).with_alpha(0.12 + 0.6 * l.min(1.0)));
        ui.text.draw_in(ui.canvas, p.trim(), chip, size, Font::Mono, c(INK), 0.5);
        out.push((x + w / 2.0, y));
        x += w + gap;
    }
    out
}

fn token_words(m: &Measured) -> Vec<String> {
    m.tokens.iter().map(|t| if t.0.trim().is_empty() { "␣".to_string() } else { t.0.clone() }).collect()
}

fn real_tokens(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let split = phase(t, 0.8, 1.2, Ease::InOutCubic);
    let ids = phase(t, 2.2, 0.8, Ease::OutCubic);
    let words = token_words(m);
    let y = r.y + r.h * 0.42;
    let centers = word_row(ui, r, y, 22.0, &words, &|i| 0.2 + 0.3 * split * (i % 2) as f32);
    for (i, (x, _)) in centers.iter().enumerate() {
        ui.canvas.line(*x, y + 26.0, *x, y + 26.0 + 18.0 * ids, 1.0, accent(i).with_alpha(0.6 * ids));
        // An id, not a quantity: always 0–9.
        ui.text.draw_in(ui.canvas, &m.tokens[i].1.to_string(), Rect::new(x - 40.0, y + 48.0, 80.0, 18.0), 14.0, Font::Mono, accent(i).with_alpha(ids), 0.5);
    }
    note(ui, Rect::new(r.x, r.bottom() - 20.0, r.w, 18.0), &trf("{} tokens", &[&m.tokens.len()]), 12.0, c(MUTED));
}

/// One query's real attention over the sample, the query moving along the sentence.
fn real_sweep(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.tokens.len();
    let q = ((t / 2.2) as usize + n / 2) % n;
    let local = looped(t, 2.2);
    let row = &m.attention[q * n..(q + 1) * n];
    let keys_y = r.y + r.h * 0.3;
    let sweep = ease(Ease::InOutCubic, (local * 1.6).min(1.0));
    let words = token_words(m);
    let lit = |j: usize| if (j as f32) <= sweep * n as f32 + 0.01 { row[j] } else { 0.0 };
    let centers = word_row(ui, r, keys_y, 15.0, &words, &|j| lit(j) * 1.4);
    let (qx, _) = centers[q];
    let qy = r.bottom() - 50.0;
    for (j, (x, y)) in centers.iter().enumerate() {
        let w = lit(j);
        if w > 0.004 {
            let pts = motion::bezier((qx, qy - 14.0), ((qx + x) / 2.0, (qy + y) / 2.0 + 30.0), (*x, y + 18.0), 20);
            ui.canvas.polyline(&pts, 1.0 + 7.0 * w, c(ORANGE).with_alpha(0.2 + 0.8 * w));
        }
        if row[j] > 0.0 || j <= q {
            note(ui, Rect::new(x - 30.0, y - 40.0, 60.0, 16.0), &format!("{:.2}", row[j]), 11.0, c(GOLD).with_alpha(0.3 + 0.7 * w.min(1.0)));
        }
    }
    ui.canvas.fill_circle(qx, qy, 12.0, c(ORANGE));
    ui.canvas.stroke_circle(qx, qy, 16.0 + 6.0 * pulse(t, 1.1), 1.2, c(ORANGE).with_alpha(0.45));
    note(ui, Rect::new(qx - 80.0, qy + 16.0, 160.0, 16.0), &format!("q = {}", words[q].trim()), 13.0, c(ORANGE));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w * 0.3, 16.0), &trf("layer {} · head {}", &[&(m.layer + 1), &(m.head + 1)]), 11.0, c(MUTED));
}

/// The real attention pattern: rows are queries, columns keys.
fn real_pattern(ui: &mut Ui, r: Rect, t: f32, m: &Measured, f: &Facts) {
    let n = m.tokens.len();
    let words = token_words(m);
    let labels = n <= 16;
    let lab_w = if labels { 90.0 } else { 0.0 };
    let side = (r.h - 40.0).min(r.w * 0.55 - lab_w);
    let cell = side / n as f32;
    let ox = r.x + (r.w - side) / 2.0 + lab_w / 2.0;
    let oy = r.y + (r.h - side) / 2.0 + 10.0;
    let fill = phase(t, 0.3, 3.0, Ease::Linear) * n as f32;
    for i in 0..n {
        for j in 0..n {
            let v = m.attention[i * n + j];
            let cr = Rect::new(ox + j as f32 * cell + 0.5, oy + i as f32 * cell + 0.5, cell - 1.0, cell - 1.0);
            if (i as f32) > fill {
                continue;
            }
            if v <= 0.0 && j > i {
                ui.canvas.fill_rect(cr, white(0.025));
            } else {
                ui.canvas.fill_rect(cr, c(TEAL).with_alpha(0.06 + 0.94 * v.sqrt()));
            }
        }
        if labels {
            ui.text.draw_in(ui.canvas, words[i].trim(), Rect::new(ox - lab_w - 6.0, oy + i as f32 * cell, lab_w, cell), (cell * 0.5).clamp(9.0, 13.0), Font::Mono, c(ORANGE).with_alpha(0.9), 1.0);
        }
    }
    let causal = (0..n).all(|i| ((i + 1)..n).all(|j| m.attention[i * n + j] <= 1e-6));
    if causal && n > 2 {
        let k = phase(t, 3.2, 0.8, Ease::OutCubic);
        note(ui, Rect::new(ox + side * 0.55, oy + side * 0.12, side * 0.45, 18.0), "−∞", 15.0, c(MUTED).with_alpha(k));
    }
    let _ = f;
    note(ui, Rect::new(ox, oy - 22.0, side, 16.0), &format!("k →   {}", trf("layer {} · head {}", &[&(m.layer + 1), &(m.head + 1)])), 12.0, c(MUTED));
}

/// The last query's real attention weights as bars.
fn real_row(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.tokens.len();
    let words = token_words(m);
    let q = n - 1;
    let row = &m.attention[q * n..(q + 1) * n];
    let k = phase(t, 0.3, 1.4, Ease::OutCubic);
    let shown = n.min(24);
    let start = n - shown;
    let bw = (r.w * 0.86 / shown as f32).min(80.0);
    let x0 = r.x + (r.w - bw * shown as f32) / 2.0;
    let base = r.y + r.h * 0.7;
    let top = row.iter().copied().fold(0f32, f32::max).max(1e-6);
    for (i, j) in (start..n).enumerate() {
        let h = row[j] / top * r.h * 0.55 * k;
        let x = x0 + i as f32 * bw;
        ui.canvas.fill_round_rect(Rect::new(x + bw * 0.15, base - h, bw * 0.7, h.max(1.0)), 3.0, c(TEAL).with_alpha(0.9));
        note(ui, Rect::new(x, base - h - 18.0, bw, 16.0), &format!("{:.2}", row[j]), 10.5, c(GOLD));
        ui.text.draw_in(ui.canvas, words[j].trim(), Rect::new(x, base + 6.0, bw, 18.0), 12.0, Font::Mono, c(INK), 0.5);
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("softmax(q·kᵀ/√d)   q = {}   ({})", words[q].trim(), trf("layer {} · head {}", &[&(m.layer + 1), &(m.head + 1)])), 13.0, c(MUTED));
}

fn real_bars(ui: &mut Ui, r: Rect, k: f32, m: &Measured) {
    let n_ = m.top.len();
    let bw = r.w * 0.8 / n_ as f32;
    let x0 = r.x + r.w * 0.1;
    let base = r.y + r.h * 0.66;
    let zmax = m.top.iter().map(|v| v.1.abs()).fold(1e-6f32, f32::max);
    ui.canvas.fill_rect(Rect::new(x0, base, bw * n_ as f32, 1.0), white(0.2));
    for (i, (word, z, p)) in m.top.iter().enumerate() {
        let h = motion::lerp(z / zmax * r.h * 0.5, p * r.h * 0.62, k);
        let x = x0 + i as f32 * bw + bw * 0.15;
        let rect = if h >= 0.0 { Rect::new(x, base - h, bw * 0.7, h.max(1.0)) } else { Rect::new(x, base, bw * 0.7, -h) };
        ui.canvas.fill_round_rect(rect, 3.0, c(BLUE).mix(c(TEAL), k).with_alpha(0.9));
        let lbl = if k < 0.5 { format!("{z:+.1}") } else if *p >= 0.01 { format!("{:.0}%", p * 100.0) } else { format!("{:.1}%", p * 100.0) };
        note(ui, Rect::new(x - 10.0, if h >= 0.0 { base - h - 18.0 } else { base - 18.0 }, bw * 0.7 + 20.0, 16.0), &lbl, 11.0, c(GOLD));
        let w = if word.trim().is_empty() { "␣".to_string() } else { word.clone() };
        ui.text.draw_in(ui.canvas, &w, Rect::new(x - 10.0, base + r.h * 0.18, bw * 0.7 + 20.0, 16.0), 13.0, Font::Mono, c(INK), 0.5);
    }
}

/// What the model read, for the labels: the seq sample, or the tokens joined.
fn sample_text(m: &Measured) -> String {
    match &m.seq {
        Some(s) => s.sample.clone(),
        None => m.tokens.iter().map(|t| t.0.as_str()).collect(),
    }
}

/// Whether a translation, speech or vision scene has a measured picture of its own.
fn seq_draws(pic: Pic, kind: Option<ModelKind>) -> bool {
    match kind {
        Some(ModelKind::Translation) => matches!(pic, Pic::EncDec | Pic::Cross | Pic::Beam),
        Some(ModelKind::SpeechToText) => matches!(pic, Pic::Spectro | Pic::SoundConv | Pic::EncDec | Pic::Cross | Pic::Special),
        Some(ModelKind::VisionEncoder) => matches!(pic, Pic::Patches | Pic::Lookup | Pic::Pooled),
        _ => false,
    }
}

fn real_logits(ui: &mut Ui, r: Rect, t: f32, m: &Measured, f: &Facts) {
    let k = ease(Ease::InOutCubic, (looped(t, 7.0) * 2.0 - 0.6).clamp(0.0, 1.0));
    real_bars(ui, r, k, m);
    let sample = sample_text(m);
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("{}   →   {}", sample.trim(), if k < 0.5 { "z = h · W_U" } else { "p = softmax(z)" }), 13.0, c(MUTED));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} of {}", &[&m.top.len(), &util::thousands(f.vocab.max(0) as u64)]), 11.0, c(MUTED));
}

fn real_probs(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let k = phase(t, 0.5, 1.5, Ease::InOutCubic);
    real_bars(ui, r, k, m);
    let sample = sample_text(m);
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("{} …", sample.trim()), 13.0, c(MUTED));
    note(ui, Rect::new(r.x, r.bottom() - 22.0, r.w, 20.0), "pᵢ = e^{zᵢ} / Σ e^{zⱼ}", 14.0, c(GOLD));
}

/// The size of the residual stream after each layer, as measured.
/// Every layer's median half-life, measured (log scale).
fn real_lanes(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.lives.len();
    let k = phase(t, 0.0, 3.0, Ease::Linear);
    let x0 = r.x + 40.0;
    let x1 = r.right() - 20.0;
    let base = r.y + r.h * 0.8;
    let top = m.lives.iter().map(|v| v.ln_1p()).fold(1e-6f32, f32::max);
    let step = (x1 - x0) / n as f32;
    ui.canvas.fill_rect(Rect::new(x0, base, x1 - x0, 1.0), white(0.2));
    for (i, v) in m.lives.iter().enumerate() {
        let reached = (k * n as f32 - i as f32).clamp(0.0, 1.0);
        let h = v.ln_1p() / top * r.h * 0.6 * reached;
        let x = x0 + i as f32 * step;
        ui.canvas.fill_rect(Rect::new(x + step * 0.15, base - h, step * 0.7, h.max(1.0)), accent(i).with_alpha(0.35 + 0.55 * reached));
        if n <= 48 && (i == 0 || i == n - 1 || i % (n / 6).max(1) == 0) {
            note(ui, Rect::new(x - 10.0, base + 6.0, step + 20.0, 14.0), &i.to_string(), 10.0, c(MUTED));
            if reached > 0.5 {
                let s = if *v >= 1e4 { "∞".to_string() } else if *v >= 100.0 { format!("{v:.0}") } else { format!("{v:.1}") };
                note(ui, Rect::new(x - 20.0, base - h - 16.0, step + 40.0, 14.0), &s, 10.0, c(GOLD));
            }
        }
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("half-life = ln ½ / ln(kept per token)   ·   state {}", &[&util::bytes(m.state_bytes)]), 13.0, c(GOLD));
}

/// One layer's fraction kept per token: tokens across, channel groups down (longest memory on top).
fn real_forget(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.tokens.len();
    let bins = m.kept_bins;
    let k = phase(t, 0.0, 3.0, Ease::Linear);
    let area = Rect::new(r.x + 40.0, r.y + 30.0, r.w - 60.0, r.h - 70.0);
    let cw = area.w / n as f32;
    let ch = area.h / bins as f32;
    for tk in 0..n {
        let shown = (k * n as f32 - tk as f32).clamp(0.0, 1.0);
        for b in 0..bins {
            let v = m.kept[tk * bins + b].clamp(0.0, 1.0);
            ui.canvas.fill_rect(Rect::new(area.x + tk as f32 * cw, area.y + b as f32 * ch, (cw - 1.0).max(1.0), (ch - 1.0).max(1.0)), c(TEAL).with_alpha((0.05 + 0.9 * v) * shown));
        }
        note(ui, Rect::new(area.x + tk as f32 * cw - 10.0, area.bottom() + 6.0, cw + 20.0, 14.0), m.tokens[tk].0.trim(), 10.0, c(MUTED));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &trf("layer {}: kept per token, hᵗ = a·hᵗ⁻¹ + b·xᵗ", &[&m.kept_layer]), 13.0, c(GOLD));
}

fn real_stream(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.stream.len();
    let k = phase(t, 0.0, 4.0, Ease::Linear);
    let x0 = r.x + 40.0;
    let x1 = r.right() - 20.0;
    let base = r.y + r.h * 0.78;
    let top = m.stream.iter().copied().fold(1e-6f32, f32::max);
    // A square-root scale keeps the early layers visible next to large late ones.
    let hgt = |v: f32| (v / top).sqrt() * r.h * 0.62;
    let step = (x1 - x0) / n as f32;
    ui.canvas.fill_rect(Rect::new(x0, base, x1 - x0, 1.0), white(0.2));
    for (i, v) in m.stream.iter().enumerate() {
        let reached = (k * n as f32 - i as f32).clamp(0.0, 1.0);
        let h = hgt(*v) * reached;
        let x = x0 + i as f32 * step;
        ui.canvas.fill_rect(Rect::new(x + step * 0.15, base - h, step * 0.7, h), (if i == 0 { c(GOLD) } else { c(TEAL) }).with_alpha(0.35 + 0.55 * reached));
        if n <= 40 && (i == 0 || i == n - 1 || i % (n / 6).max(1) == 0) {
            note(ui, Rect::new(x - 10.0, base + 6.0, step + 20.0, 14.0), &(if i == 0 { "E".to_string() } else { i.to_string() }), 10.0, c(MUTED));
            if reached > 0.5 {
                note(ui, Rect::new(x - 20.0, base - h - 16.0, step + 40.0, 14.0), &format!("{v:.2}"), 10.0, c(GOLD));
            }
        }
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("‖h‖ₗ  (RMS)   l = 0 … {}", n - 1), 13.0, c(GOLD));
}

/// Token embeddings on their first two principal components.
fn real_map(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    scatter(ui, r, t, &m.points);
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &trf("{} token embeddings · first two principal components", &[&m.points.len()]), 11.0, c(MUTED));
}

fn scatter(ui: &mut Ui, r: Rect, t: f32, pts: &[(String, f32, f32)]) {
    let (mut lo, mut hi) = ((f32::INFINITY, f32::INFINITY), (f32::NEG_INFINITY, f32::NEG_INFINITY));
    for (_, a, b) in pts {
        lo = (lo.0.min(*a), lo.1.min(*b));
        hi = (hi.0.max(*a), hi.1.max(*b));
    }
    let area = r.pad(30.0, 10.0, 30.0, 30.0);
    let k = phase(t, 0.2, 1.6, Ease::OutCubic);
    let (cx, cy) = (area.x + area.w / 2.0, area.y + area.h / 2.0);
    let mut placed: Vec<Rect> = Vec::new();
    for (i, (w, a, b)) in pts.iter().enumerate() {
        let x = area.x + (a - lo.0) / (hi.0 - lo.0).max(1e-9) * area.w;
        let y = area.y + (1.0 - (b - lo.1) / (hi.1 - lo.1).max(1e-9)) * area.h;
        let (x, y) = (motion::lerp(cx, x, k), motion::lerp(cy, y, k));
        ui.canvas.fill_circle(x, y, 3.0, accent(i).with_alpha(0.85));
        // Labels where they do not collide.
        let tw = ui.text_width(w, 11.0, Font::Mono);
        let lr = Rect::new(x + 5.0, y - 7.0, tw, 14.0);
        if k > 0.9 && !placed.iter().any(|p| p.intersect(&lr).w > 0.0 && p.intersect(&lr).h > 0.0) {
            ui.text.draw(ui.canvas, w, lr.x, lr.y + 11.0, 11.0, Font::Mono, c(INK).with_alpha(0.8));
            placed.push(lr);
        }
    }
}

/// A vector before and after a normalisation, as measured.
fn real_norm(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    norm_rows(ui, r, t, &m.norm_before, &m.norm_after, &m.norm_name);
}

fn norm_rows(ui: &mut Ui, r: Rect, t: f32, before: &[f32], after: &[f32], name: &str) {
    let k = phase(t, 1.0, 1.5, Ease::InOutCubic);
    let n = before.len().min(after.len()).max(1);
    let bw = r.w * 0.86 / n as f32;
    let x0 = r.x + r.w * 0.07;
    let rmsv = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    let mb = before.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
    let ma = after.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
    for (row, (vals, m, y, label)) in [(before, mb, r.y + r.h * 0.28, tr("before")), (after, ma, r.y + r.h * 0.7, tr("after"))].into_iter().enumerate() {
        let a = if row == 0 { 1.0 } else { k };
        ui.canvas.fill_rect(Rect::new(x0, y, bw * n as f32, 1.0), white(0.2 * a));
        for i in 0..n {
            let h = vals[i] / m * r.h * 0.17 * a;
            let x = x0 + i as f32 * bw;
            let col = if vals[i] >= 0.0 { c(ORANGE) } else { c(BLUE) };
            let rect = if h >= 0.0 { Rect::new(x + 0.5, y - h, bw - 1.0, h.max(0.5)) } else { Rect::new(x + 0.5, y, bw - 1.0, -h) };
            ui.canvas.fill_rect(rect, col.with_alpha(0.85 * a));
        }
        note(ui, Rect::new(r.x, y - r.h * 0.2 - 16.0, r.w, 16.0), &format!("{label}   RMS = {:.3}   max |x| = {:.3}", rmsv(vals), m), 12.0, c(GOLD).with_alpha(a));
    }
    arrow(ui.canvas, (r.x + r.w / 2.0, r.y + r.h * 0.4), (r.x + r.w / 2.0, r.y + r.h * 0.46), 1.4, 6.0, white(0.5 * k));
    note(ui, Rect::new(r.x, r.bottom() - 18.0, r.w, 16.0), &format!("{name} · {}", trf("first {} of the numbers", &[&n])), 11.0, c(MUTED));
}

fn sketch_norm(ui: &mut Ui, r: Rect, t: f32) {
    let before: Vec<f32> = (0..48).map(|i| (hash01(i, 41) - 0.5) * 6.0 * if i % 11 == 3 { 4.0 } else { 1.0 }).collect();
    let rms = (before.iter().map(|x| x * x).sum::<f32>() / 48.0).sqrt();
    let after: Vec<f32> = before.iter().map(|x| x / rms).collect();
    norm_rows(ui, r, t, &before, &after, "x / RMS(x)");
}

fn sketch_map(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    let pts: Vec<(String, f32, f32)> = f.vocab_sample.iter().take(60).enumerate().map(|(i, (_, w))| (w.clone(), hash01(i as u32, 5) + 0.3 * hash01(i as u32 / 6, 9), hash01(i as u32, 6) + 0.3 * hash01(i as u32 / 6, 10))).collect();
    if pts.len() > 4 {
        scatter(ui, r, t, &pts);
    } else {
        glyph(ui, r, Anim::Embed, t);
    }
}

/// A weight histogram with the levels its integers can hold.
fn real_quant(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let Some(h) = m.hist.as_ref() else { return };
    hist_scene(ui, r, t, h);
}

fn hist_scene(ui: &mut Ui, r: Rect, t: f32, h: &data::Hist) {
    let k = phase(t, 0.3, 1.5, Ease::OutCubic);
    let area = Rect::new(r.x + r.w * 0.06, r.y + 24.0, r.w * 0.88, r.h * 0.5);
    let n = h.bins.len().max(1);
    let top = h.bins.iter().copied().max().unwrap_or(1).max(1) as f32;
    let bw = area.w / n as f32;
    for (i, b) in h.bins.iter().enumerate() {
        let hh = (*b as f32 / top).sqrt() * area.h * k;
        ui.canvas.fill_rect(Rect::new(area.x + i as f32 * bw + 0.5, area.bottom() - hh, bw - 1.0, hh), c(BLUE).with_alpha(0.8));
    }
    let xof = |v: f32| area.x + (v - h.lo) / (h.hi - h.lo).max(1e-12) * area.w;
    let q = phase(t, 1.8, 1.2, Ease::OutCubic);
    // The grid of representable values.
    let lv: Vec<f32> = if h.block.is_empty() { h.levels.clone() } else { h.levels.clone() };
    for v in &lv {
        let x = xof(*v);
        if x >= area.x - 1.0 && x <= area.right() + 1.0 {
            ui.canvas.line(x, area.bottom() + 4.0, x, area.bottom() + 14.0, 1.0, c(GOLD).with_alpha(0.7 * q));
        }
    }
    note(ui, Rect::new(area.x, area.bottom() + 18.0, area.w, 16.0), &format!("{:.3}  …  {:.3}", h.lo, h.hi), 11.0, c(MUTED));
    // One real block snapping to its levels.
    if !h.block.is_empty() {
        let s = phase(t, 3.2, 1.4, Ease::InOutCubic);
        let row = Rect::new(area.x, area.bottom() + 46.0, area.w, r.bottom() - area.bottom() - 70.0);
        let bm = h.block.iter().fold(1e-9f32, |a, v| a.max(v.abs()));
        let per = h.block.len();
        for (i, v) in h.block.iter().enumerate() {
            let snapped = h.levels.iter().copied().min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs())).unwrap_or(*v);
            let y = motion::lerp(*v, snapped, s) / bm;
            let x = row.x + (i as f32 + 0.5) * row.w / per as f32;
            ui.canvas.fill_circle(x, row.y + row.h / 2.0 - y * row.h * 0.45, 3.0, c(GOLD).mix(c(TEAL), s));
        }
        ui.canvas.fill_rect(Rect::new(row.x, row.y + row.h / 2.0, row.w, 1.0), white(0.15));
        note(ui, Rect::new(row.x, row.bottom() + 2.0, row.w, 16.0), &trf("one block of {} weights → {} levels", &[&per, &h.levels.len()]), 11.0, c(MUTED));
    }
    note(ui, Rect::new(r.x, r.y, r.w, 18.0), &format!("{} · {} · {:.0}-bit", h.tensor, trf("{} weights", &[&util::thousands(h.count as u64)]), h.bits), 12.0, c(GOLD));
}

fn sketch_quant(ui: &mut Ui, r: Rect, t: f32, f: &Facts) {
    // A bell-shaped spread of made-up weights, cut to the real format's number of levels.
    let bits = f.quant.as_ref().map(|q| q.1).unwrap_or(4.0);
    let vals: Vec<f32> = (0..4000u32).map(|i| (0..6).map(|k| hash01(i, k + 70)).sum::<f32>() - 3.0).collect();
    let block: Vec<f32> = vals.iter().take(32).copied().collect();
    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut bins = vec![0u32; 64];
    for v in &vals {
        bins[(((v - lo) / (hi - lo)) * 64.0).min(63.0) as usize] += 1;
    }
    let b = bits.round().clamp(2.0, 8.0) as i32;
    let qn = (1 << (b - 1)) - 1;
    let bm = block.iter().fold(0f32, |a, v| a.max(v.abs()));
    let levels = (-qn - 1..=qn).map(|k| k as f32 * bm / qn as f32).collect();
    let h = data::Hist { tensor: f.quant.as_ref().map(|q| q.0.clone()).unwrap_or_else(|| "Q4".into()), count: vals.len(), lo, hi, bins, levels, block, bits };
    hist_scene(ui, r, t, &h);
}

/// The test picture cut at the model's patch size; the first patches leave as tokens.
fn stage_patches(ui: &mut Ui, r: Rect, t: f32, f: &Facts, m: Option<&Measured>) {
    static PIC: std::sync::OnceLock<(usize, usize, Vec<u32>)> = std::sync::OnceLock::new();
    let (pw, ph, px) = match m.and_then(|m| m.picture.as_ref()) {
        Some(p) => p.clone(),
        None => PIC.get_or_init(|| data::picture_px(224)).clone(),
    };
    let image = if f.image > 0 { f.image as usize } else { 224 };
    let patch = f.patch.max(1) as usize;
    let across = (image / patch).max(1);
    let side = (r.h - 40.0).min(r.w * 0.45);
    let ox = r.x + r.w * 0.06;
    let oy = r.y + (r.h - side) / 2.0;
    let pic = Rect::new(ox, oy, side, side);
    ui.canvas.draw_image(&px, pw, ph, pic, false);
    let g = phase(t, 0.6, 1.0, Ease::OutCubic);
    let cell = side / across as f32;
    for i in 0..=across {
        let p = i as f32 * cell;
        ui.canvas.line(ox + p, oy, ox + p, oy + side * g, 1.0, white(0.55 * g));
        ui.canvas.line(ox, oy + p, ox + side * g, oy + p, 1.0, white(0.55 * g));
    }
    // Patches from one row fly out to a row of tokens.
    let shown = 10.min(across * across);
    let tx = r.x + r.w * 0.58;
    let tw = (r.w * 0.38 / shown as f32).min(40.0);
    for k in 0..shown {
        let s = phase(t, 2.0 + k as f32 * 0.25, 0.9, Ease::InOutCubic);
        if s <= 0.0 {
            continue;
        }
        // A row of patches across the middle of the picture, where the shapes are.
        let (gx, gy) = ((k * across / shown).min(across - 1), (across * 38 / 100).min(across - 1));
        let from = Rect::new(ox + gx as f32 * cell, oy + gy as f32 * cell, cell, cell);
        let to = Rect::new(tx + k as f32 * tw, r.y + r.h * 0.45, tw - 4.0, tw - 4.0);
        let cur = Rect::new(motion::lerp(from.x, to.x, s), motion::lerp(from.y, to.y, s), motion::lerp(from.w, to.w, s), motion::lerp(from.h, to.h, s));
        // The patch's own pixels.
        let (sx, sy) = (gx * pw / across, gy * ph / across);
        let n = (pw / across).max(1);
        let sub: Vec<u32> = (0..n * n).map(|i| px[((sy + i / n).min(ph - 1)) * pw + (sx + i % n).min(pw - 1)]).collect();
        ui.canvas.draw_image(&sub, n, n, cur, false);
        ui.canvas.stroke_round_rect(cur, 2.0, 1.0, c(GOLD).with_alpha(s));
    }
    let q = phase(t, 2.0, 0.6, Ease::OutCubic);
    note(ui, Rect::new(tx, r.y + r.h * 0.45 + tw + 6.0, tw * shown as f32, 16.0), &format!("{} × {} = {}", across, across, across * across), 13.0, c(GOLD).with_alpha(q));
    note(ui, Rect::new(ox, oy + side + 4.0, side, 16.0), &trf("{} px patches on a {} px picture (generated test picture)", &[&patch, &image]), 11.0, c(MUTED));
}

/// Real first-layer kernels sliding over the picture, the feature map filling in behind.
fn real_kernel(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let Some((pw, ph, px)) = m.picture.as_ref() else { return };
    let side = (r.h - 50.0).min(r.w * 0.3);
    let y0 = r.y + (r.h - side) / 2.0;
    let pic = Rect::new(r.x + r.w * 0.04, y0, side, side);
    ui.canvas.draw_image(px, *pw, *ph, pic, false);
    let k = ((t / 5.0) as usize) % m.kernels.len().min(m.maps.len()).max(1);
    let kern = &m.kernels[k];
    let map = &m.maps[k.min(m.maps.len() - 1)];
    let scan = looped(t, 5.0);
    let pos = (scan * (map.w * map.h) as f32) as usize;
    let (mx, my) = (pos % map.w.max(1), pos / map.w.max(1));
    // The window on the picture.
    let ks = side * kern.w as f32 / *pw as f32 * (*pw as f32 / map.w as f32).max(1.0);
    let wx = pic.x + mx as f32 / map.w as f32 * side;
    let wy = pic.y + my as f32 / map.h as f32 * side;
    ui.canvas.stroke_round_rect(Rect::new(wx - ks / 2.0, wy - ks / 2.0, ks.max(6.0), ks.max(6.0)), 2.0, 1.6, c(GOLD));
    // The kernels, the current one highlighted.
    let kx = pic.right() + r.w * 0.05;
    let kcell = ((r.h - 40.0) / m.kernels.len().min(8) as f32).min(44.0);
    for (i, kn) in m.kernels.iter().take(8).enumerate() {
        let kr = Rect::new(kx, r.y + 20.0 + i as f32 * (kcell + 4.0), kcell, kcell);
        ui.canvas.draw_image(&kn.px, kn.w, kn.h, kr, false);
        if i == k {
            ui.canvas.stroke_round_rect(kr.inset(-2.0), 2.0, 1.6, c(GOLD));
            ui.canvas.line(wx + ks / 2.0, wy, kr.x - 4.0, kr.y + kr.h / 2.0, 1.0, c(GOLD).with_alpha(0.5));
        }
    }
    note(ui, Rect::new(kx - 10.0, r.y, kcell + 20.0, 16.0), &format!("{}×{}", kern.w, kern.h), 11.0, c(MUTED));
    // The feature map, written up to the window.
    let out = Rect::new(kx + kcell + r.w * 0.06, y0, side, side);
    let mut partial = map.px.clone();
    for (i, p) in partial.iter_mut().enumerate() {
        if i > pos {
            *p = modeldive_ui::canvas::pixel(c(0x0d0f16));
        }
    }
    ui.canvas.draw_image(&partial, map.w, map.h, out, false);
    ui.canvas.stroke_round_rect(out, 2.0, 1.0, white(0.2));
    let ox = out.x + mx as f32 / map.w as f32 * side;
    let oy = out.y + my as f32 / map.h as f32 * side;
    ui.canvas.fill_circle(ox, oy, 3.0, c(GOLD));
    note(ui, Rect::new(out.x, out.bottom() + 4.0, out.w, 16.0), &format!("{} × {}", map.w, map.h), 11.0, c(MUTED));
    note(ui, Rect::new(pic.x, pic.bottom() + 4.0, pic.w, 16.0), &format!("{} × {}", pw, ph), 11.0, c(MUTED));
}

fn real_maps(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let n = m.maps.len().min(8);
    let cols = if n > 4 { 4 } else { n.max(1) };
    let rows = n.div_ceil(cols);
    let side = ((r.w - 20.0) / cols as f32 - 12.0).min((r.h - 30.0) / rows as f32 - 12.0);
    let total_w = cols as f32 * (side + 12.0);
    let x0 = r.x + (r.w - total_w) / 2.0;
    for (i, map) in m.maps.iter().take(n).enumerate() {
        let a = phase(t, 0.2 + i as f32 * 0.15, 0.6, Ease::OutCubic);
        let cell = Rect::new(x0 + (i % cols) as f32 * (side + 12.0), r.y + 10.0 + (i / cols) as f32 * (side + 12.0), side, side);
        ui.canvas.draw_image(&map.px, map.w, map.h, cell, false);
        if a < 1.0 {
            ui.canvas.fill_rect(cell, c(BG).with_alpha(1.0 - a));
        }
        if let Some(k) = m.kernels.get(i) {
            let kr = Rect::new(cell.x + 4.0, cell.y + 4.0, side * 0.18, side * 0.18);
            ui.canvas.draw_image(&k.px, k.w, k.h, kr, false);
            ui.canvas.stroke_round_rect(kr, 1.0, 1.0, white(0.6));
        }
    }
}

fn real_pool(ui: &mut Ui, r: Rect, t: f32, m: &Measured) {
    let map = &m.maps[0];
    let pooled = &m.pooled[0];
    let side = (r.h - 40.0).min(r.w * 0.38);
    let y0 = r.y + (r.h - side) / 2.0;
    let a = Rect::new(r.x + r.w * 0.08, y0, side, side);
    let ps = side * pooled.w as f32 / map.w as f32;
    let b = Rect::new(r.right() - r.w * 0.08 - side, y0 + (side - ps) / 2.0, ps, ps * pooled.h as f32 / pooled.w as f32);
    ui.canvas.draw_image(&map.px, map.w, map.h, a, false);
    let k = phase(t, 0.5, 1.0, Ease::OutCubic);
    ui.canvas.draw_image(&pooled.px, pooled.w, pooled.h, b, false);
    if k < 1.0 {
        ui.canvas.fill_rect(b.inset(-1.0), c(BG).with_alpha(1.0 - k));
    }
    // The window moving over the map and the cell it writes.
    let scan = looped(t, 6.0);
    let i = (scan * (pooled.w * pooled.h) as f32) as usize % (pooled.w * pooled.h).max(1);
    let (px_, py_) = (i % pooled.w, i / pooled.w);
    let (fx, fy) = (map.w as f32 / pooled.w as f32, map.h as f32 / pooled.h as f32);
    let win = Rect::new(a.x + px_ as f32 * fx * side / map.w as f32, a.y + py_ as f32 * fy * side / map.h as f32, fx * side / map.w as f32, fy * side / map.h as f32);
    let cellr = Rect::new(b.x + px_ as f32 * b.w / pooled.w as f32, b.y + py_ as f32 * b.h / pooled.h as f32, b.w / pooled.w as f32, b.h / pooled.h as f32);
    ui.canvas.stroke_round_rect(win.inset(-1.5), 1.0, 1.5, c(GOLD));
    ui.canvas.stroke_round_rect(cellr.inset(-1.5), 1.0, 1.5, c(GOLD));
    ui.canvas.line(win.right(), win.y + win.h / 2.0, cellr.x, cellr.y + cellr.h / 2.0, 1.0, c(GOLD).with_alpha(0.5));
    note(ui, Rect::new(a.x, a.bottom() + 4.0, a.w, 16.0), &format!("{} × {}", map.w, map.h), 11.0, c(MUTED));
    note(ui, Rect::new(b.x - 40.0, b.bottom() + 4.0, b.w + 80.0, 16.0), &format!("{} → {} × {}", m.pool_name, pooled.w, pooled.h), 11.0, c(MUTED));
}

fn sketch_kernel(ui: &mut Ui, r: Rect, t: f32) {
    real_kernel(ui, r, t, &data::sketch_conv());
}

fn sketch_pool(ui: &mut Ui, r: Rect, t: f32) {
    real_pool(ui, r, t, &data::sketch_conv());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lm() -> Facts {
        Facts { kind: Some(ModelKind::TextGeneration), layers: 28, width: 1536, heads: 12, kv_heads: 2, head_dim: 128, ff: 8960, vocab: 151936, context: 32768, rope: true, rope_theta: 1e6, rms: true, gated: true, act: "SwiGLU".into(), ..Default::default() }
    }

    #[test]
    fn lessons_follow_the_kind() {
        let titles = |f: &Facts| lessons(f).iter().map(|l| l.title).collect::<Vec<_>>();
        let t = titles(&lm());
        assert!(t.contains(&L_TOKENS) && t.contains(&L_FFN) && !t.contains(&L_QUANT));
        let mut moe = lm();
        moe.experts = 64;
        moe.experts_used = 8;
        moe.quant = Some(("Q4_K".into(), 4.5));
        let t = titles(&moe);
        assert!(t.contains(&L_MOE) && t.contains(&L_QUANT) && !t.contains(&L_FFN));
        let cnn = Facts { kind: Some(ModelKind::Network(Family::Convolutional)), family: Some(Family::Convolutional), convs: 2, ..Default::default() };
        assert!(titles(&cnn).contains(&L_CONV));
        let rnn = Facts { kind: Some(ModelKind::Network(Family::Recurrent)), family: Some(Family::Recurrent), recurrent: vec!["LSTM".into()], ..Default::default() };
        assert!(titles(&rnn).contains(&L_RNN));
    }

    #[test]
    fn narration_quotes_real_numbers() {
        let all: String = lessons(&lm()).iter().flat_map(|l| l.scenes.iter().map(|s| s.text.clone())).collect::<Vec<_>>().join(" ");
        assert!(all.contains("28") && all.contains("128") && all.contains("151,936"), "{all}");
    }

    #[test]
    fn numbers_are_grouped_per_language() {
        assert_eq!(local_number("151,936", "en"), "151,936");
        assert_eq!(local_number("151,936", "de"), "151.936");
        assert_eq!(local_number("151,936", "fr"), "151\u{202F}936");
        assert_eq!(local_number("151,936", "fa"), "۱۵۱٬۹۳۶");
        assert_eq!(local_number("151,936", "ar"), "١٥١٬٩٣٦");
        assert_eq!(local_number("151,936", "bn"), "১৫১,৯৩৬");
        assert_eq!(local_number("151,936", "hi"), "151,936");
    }

    #[test]
    fn counts_numbered_blocks() {
        let names = ["model.layers.0.mlp", "model.layers.27.mlp", "encoder.layers.5.x"];
        assert_eq!(count_blocks(&names, "model."), 28);
        assert_eq!(count_blocks(&names, "encoder"), 6);
    }
}
