//! Model facts extraction & lesson plan generation for the Tutorial view.

use super::*;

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

pub(super) fn num_in(cfg: &Json, keys: &[&str]) -> Option<i64> {
    let mut scopes = vec![cfg];
    for k in ["text_config", "vision_config", "audio_config"] {
        if let Some(s @ Json::Object(_)) = cfg.get(k) {
            scopes.push(s);
        }
    }
    scopes.iter().find_map(|s| keys.iter().find_map(|k| s.get(k).and_then(Json::as_i64)))
}

pub(super) fn f64_in(cfg: &Json, keys: &[&str]) -> Option<f64> {
    let mut scopes = vec![cfg];
    if let Some(s @ Json::Object(_)) = cfg.get("text_config") {
        scopes.push(s);
    }
    scopes.iter().find_map(|s| keys.iter().find_map(|k| s.get(k).and_then(Json::as_f64)))
}

/// The number of numbered blocks among tensor names that contain `scope` (e.g. "encoder").
pub(super) fn count_blocks(names: &[&str], scope: &str) -> i64 {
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
    pub(super) fn starter_transformer() -> Facts {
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

    pub(super) fn read(ctx: &mut Ctx) -> Option<(Facts, bool)> {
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
            f.file_quant = crate::views::tutorial_quant::file_hist(src.as_ref()).map(std::sync::Arc::new);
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

    pub(super) fn is_moe(&self) -> bool {
        self.experts > 1 && self.experts_used > 0
    }

    /// Bytes of keys and values kept per token (all layers), in 16-bit numbers.
    pub(super) fn kv_bytes_per_token(&self) -> f64 {
        2.0 * self.layers as f64 * self.kv_heads.max(1) as f64 * self.head_dim as f64 * 2.0
    }
}

/// A few ordinary words from the vocabulary, with their ids, for the token scenes.
pub(super) fn sample_vocab(tokens: &[String]) -> Vec<(usize, String)> {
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
pub(super) fn find_id(tokens: &[String], word: &str) -> Option<usize> {
    let w = word.trim_start();
    let forms: Vec<String> = if word.starts_with(' ') { vec![format!("Ġ{w}"), format!("▁{w}"), format!(" {w}")] } else { vec![w.to_string(), format!("▁{w}")] };
    forms.iter().find_map(|f| tokens.iter().position(|t| t == f))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Pic {
    /// The question at the end of a lesson.
    Check,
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

pub(super) struct Scene {
    pub(super) pic: Pic,
    pub(super) text: String,
}

pub(super) struct Lesson {
    pub(super) title: &'static str,
    pub(super) scenes: Vec<Scene>,
}

pub(super) fn scene(pic: Pic, text: String) -> Scene {
    Scene { pic, text }
}

/// A whole number for the narration, grouped the way the interface language writes it
/// (151,936 · 151.936 · 151 936; Persian digits in Persian).
pub(super) fn n(v: i64) -> String {
    local_number(&util::thousands_western(v.max(0) as u64), crate::lang::code())
}

pub(super) fn local_number(grouped: &str, code: &str) -> String {
    let sep = match code {
        "de" | "es" | "it" | "pt" | "nl" | "id" | "tr" | "vi" => ".",
        "fr" | "ru" | "uk" | "pl" | "sv" => "\u{202F}",
        "fa" => "٬",
        _ => ",",
    };
    crate::lang::digits_for(&grouped.replace(',', sep), code)
}

pub(super) const L_FILE: &str = mark("What this file is");
pub(super) const L_TOKENS: &str = mark("Tokens and the vocabulary");
pub(super) const L_EMBED: &str = mark("Embeddings as a map");
pub(super) const L_ATTN: &str = mark("One layer: attention");
pub(super) const L_HEADS: &str = mark("Many heads");
pub(super) const L_FFN: &str = mark("The feed-forward block");
pub(super) const L_MOE: &str = mark("Experts and the router");
pub(super) const L_RESID: &str = mark("The residual stream and normalisation");
pub(super) const L_POS: &str = mark("Positions");
pub(super) const L_OUT: &str = mark("The output head and sampling");
pub(super) const L_QUANT: &str = mark("Quantisation");
pub(super) const L_ENCDEC: &str = mark("Encoder and decoder");
pub(super) const L_SOUND: &str = mark("Sound as a picture");
pub(super) const L_PATCHES: &str = mark("Pictures as patches");
pub(super) const L_VOUT: &str = mark("The output");
pub(super) const L_CONV: &str = mark("Convolution and pooling");
pub(super) const L_RNN: &str = mark("Recurrence and gates");
pub(super) const L_LAYERS: &str = mark("Layers and activations");
pub(super) const L_AGENT: &str = mark("Observe, act, reward");
pub(super) const L_TS_PIECES: &str = mark("Cutting a series into pieces");
pub(super) const L_GNN_PASS: &str = mark("Message passing");
pub(super) const L_GEN_NOISE: &str = mark("Noise in, picture out");
pub(super) const L_GEN_GROW: &str = mark("How the picture is built");
pub(super) const L_GEN_WALK: &str = mark("Walking the latent space");
pub(super) const L_GEN_EXACT: &str = mark("An exact likelihood");
pub(super) const L_GNN_AGG: &str = mark("Aggregating the neighbours");
pub(super) const L_GNN_SMOOTH: &str = mark("Over-smoothing");
pub(super) const L_REC_EMBED: &str = mark("Items as vectors");
pub(super) const L_SOUND_TOKENS: &str = mark("Sound as codec tokens");
pub(super) const L_SOUND_DELAY: &str = mark("The delay pattern");
pub(super) const L_SOUND_GUIDE: &str = mark("Classifier-free guidance");
pub(super) const L_VOICE: &str = mark("How a voice is conditioned");
pub(super) const L_REC_DOT: &str = mark("Scoring by dot product");
pub(super) const L_REC_CROSS: &str = mark("Feature crosses");
pub(super) const L_REC_ATTEND: &str = mark("Attention over a history");
pub(super) const L_TS_ATTN: &str = mark("Attention over time");
pub(super) const L_TS_PROB: &str = mark("Probabilistic forecasts");
pub(super) const L_BOTTLE: &str = mark("The bottleneck");
pub(super) const L_OPS: &str = mark("What the graph contains");
pub(super) const L_NORM: &str = mark("Normalisation");
pub(super) const L_POOL: &str = mark("Pooling");
pub(super) const L_CTRL: &str = mark("Control flow");
pub(super) const L_3D: &str = mark("3-D convolution");
pub(super) const L_MASK: &str = mark("Filling in a masked word");
pub(super) const L_SENT: &str = mark("One vector per sentence");
pub(super) const L_TOWERS: &str = mark("Two towers");
pub(super) const L_STATE: &str = mark("A state instead of attention");
pub(super) const L_SELECT: &str = mark("Selective forgetting");

/// Mamba and RWKV: a fixed-size state per layer, updated token by token.
pub(super) fn recurrent_lessons(f: &Facts) -> Vec<Lesson> {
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
pub(super) const L_SD_LATENT: &str = mark("Latent space and the VAE");
pub(super) const L_SD_SCHEDULE: &str = mark("The noise schedule");
pub(super) const L_SD_STEP: &str = mark("One denoising step");
pub(super) const L_SD_UNET: &str = mark("The UNet and its skip connections");
pub(super) const L_SD_CROSS: &str = mark("Cross-attention to the prompt");
pub(super) const L_SD_CFG: &str = mark("Classifier-free guidance");
pub(super) const L_SD_SAMPLERS: &str = mark("Samplers compared");
pub(super) const L_FLOW_LATENT: &str = mark("A 16-channel latent");
pub(super) const L_FLOW_RECT: &str = mark("Rectified flow instead of noise prediction");
pub(super) const L_FLOW_JOINT: &str = mark("Joint attention");
pub(super) const L_FLOW_PACK: &str = mark("Packed latents and positions");
pub(super) const L_FLOW_GUIDE: &str = mark("Guidance: two passes or one embedding");
pub(super) const L_FLOW_SHIFT: &str = mark("Shifts compared");

/// Rectified-flow transformers (SD3, Flux): every lesson measured by one small run.
pub(super) fn flow_lessons() -> Vec<Lesson> {
    let p = crate::views::tutorial_sd::PROMPT;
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
pub(super) fn diffusion_lessons() -> Vec<Lesson> {
    let p = crate::views::tutorial_sd::PROMPT;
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

pub(super) const L_VLM_PATCHES: &str = mark("Patches to tokens");
pub(super) const L_VLM_CONNECTOR: &str = mark("The connector");
pub(super) const L_VLM_SHARE: &str = mark("How text attends to the image");
pub(super) const L_VLM_LOOKED: &str = mark("Where the answer looked");

/// Vision-language models: every lesson measured by one question about the test picture.
pub(super) fn vlm_lessons() -> Vec<Lesson> {
    vec![
        Lesson { title: L_VLM_PATCHES, scenes: vec![scene(Pic::VlmPatches, tr("The picture is cut into tiles the vision tower can read, and every tile into small square patches. Counting them gives the number of image tokens the language model will read."))] },
        Lesson { title: L_VLM_CONNECTOR, scenes: vec![scene(Pic::VlmConnector, tr("The vision tower turns patches into vectors; the connector folds neighbouring patches together and projects them to the language model's width, so each image token looks like a word embedding."))] },
        Lesson { title: L_VLM_SHARE, scenes: vec![scene(Pic::VlmShare, tr("While it answers, every layer of the language model splits its attention between the question, the image tokens and the words written so far. The bars are the share that lands on the picture."))] },
        Lesson { title: L_VLM_LOOKED, scenes: vec![scene(Pic::VlmLooked, tr("Attention from the answer back to the image tokens, laid on the picture: where each written word looked."))] },
    ]
}

pub(super) const L_CONTRAST: &str = mark("Contrastive similarity");
pub(super) const L_ZERO: &str = mark("Zero-shot");

/// CLIP and SigLIP: a picture tower and a text tower meeting in one space.
pub(super) fn contrastive_lessons(f: &Facts) -> Vec<Lesson> {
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
pub(super) fn ops_in(f: &Facts, test: impl Fn(&str) -> bool) -> (usize, Vec<String>) {
    let hits: Vec<&(String, usize)> = f.census.iter().filter(|(o, _)| test(o)).collect();
    (hits.iter().map(|h| h.1).sum(), hits.iter().take(3).map(|h| h.0.clone()).collect())
}

pub(super) const NORM_OPS: [&str; 6] = ["BatchNormalization", "LayerNormalization", "InstanceNormalization", "GroupNormalization", "LpNormalization", "SimplifiedLayerNormalization"];
pub(super) const ACT_OPS: [&str; 16] = ["Relu", "Sigmoid", "Tanh", "Gelu", "Clip", "HardSwish", "HardSigmoid", "LeakyRelu", "Elu", "Selu", "Softplus", "Erf", "PRelu", "Mish", "Silu", "Swish"];

/// One lesson for every family of operators the graph actually contains, in the order data
/// meets them; for networks no other lesson set describes.
pub(super) fn operator_lessons(f: &Facts) -> Vec<Lesson> {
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
pub(super) fn graph_transformer_lessons(f: &Facts) -> Vec<Lesson> {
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

pub(super) fn file_lesson(f: &Facts) -> Lesson {
    let mut s = vec![scene(Pic::File, trf("This file holds {} parameters in {} tensors, {} on disk, stored as {}.", &[&util::count(f.params), &n(f.tensors as i64), &util::bytes(f.bytes), &f.format]))];
    s.push(scene(Pic::Stack, trf("It is a transformer: {} layers stacked one on top of another, each working on vectors of {} numbers.", &[&n(f.layers), &n(f.width)])));
    Lesson { title: L_FILE, scenes: s }
}

pub(super) fn attention_lesson(f: &Facts, causal: bool) -> Lesson {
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

pub(super) fn heads_lesson(f: &Facts, cache: bool) -> Lesson {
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

pub(super) fn ffn_lesson(f: &Facts) -> Lesson {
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

pub(super) fn residual_lesson(f: &Facts) -> Lesson {
    let norm = if f.rms { "RMSNorm".to_string() } else { tr("layer norm") };
    Lesson {
        title: L_RESID,
        scenes: vec![
            scene(Pic::Residual, trf("Each layer adds its result to the residual stream instead of replacing it; after {} layers the stream carries all their contributions.", &[&n(f.layers)])),
            scene(Pic::Norm, trf("Before each block a copy of the stream is rescaled with {}, which keeps the numbers in a stable range.", &[&norm])),
        ],
    }
}

pub(super) fn positions_lesson(f: &Facts) -> Lesson {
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

pub(super) fn output_lesson(f: &Facts) -> Lesson {
    let mut s = vec![scene(Pic::Logits, trf("At the end, the output head turns the last vector into {} logits: one score for every token in the vocabulary.", &[&n(f.vocab)]))];
    if f.tied {
        s.push(scene(Pic::Glyph(Anim::Embed), tr("This model has tied embeddings: the output head is the embedding table itself, used the other way round.")));
    }
    s.push(scene(Pic::Probs, tr("Softmax turns the logits into probabilities. A temperature sharpens or flattens them before the choice.")));
    s.push(scene(Pic::Sampling, tr("Top-k, top-p or min-p sampling trims the unlikely tail, one token is drawn, and it is fed back in to predict the next.")));
    Lesson { title: L_OUT, scenes: s }
}

pub(super) fn quant_lesson(f: &Facts) -> Option<Lesson> {
    let (name, bits) = f.quant.clone()?;
    Some(Lesson {
        title: L_QUANT,
        scenes: vec![
            scene(Pic::Quant, trf("The weights are stored as {}: about {} bits per weight instead of 16.", &[&name, &format!("{bits:.1}")])),
            scene(Pic::QuantBlocks, trf("They are grouped into small blocks, each with its own scale, so the file takes {} instead of about {} in bf16.", &[&util::bytes(f.bytes), &util::bytes(f.params * 2.0)])),
        ],
    })
}

pub(super) fn encdec_lesson(f: &Facts, what: &str) -> Lesson {
    Lesson {
        title: L_ENCDEC,
        scenes: vec![
            scene(Pic::EncDec, trf("This is an encoder–decoder model: {} encoder layers read the whole {} at once, then {} decoder layers write the output token by token.", &[&n(f.enc_layers), &what, &n(f.dec_layers)])),
            scene(Pic::Cross, tr("In every decoder layer, cross-attention lets each new token look back at the encoded input.")),
        ],
    }
}

pub(super) fn tokens_lesson(f: &Facts) -> Lesson {
    Lesson {
        title: L_TOKENS,
        scenes: vec![
            scene(Pic::Tokens, tr("Text first goes through the tokenizer, which cuts it into tokens: whole words, pieces of words or symbols.")),
            scene(Pic::Vocab, trf("The vocabulary has {} tokens. To the model each token is just an id, a whole number from 0 to {}.", &[&n(f.vocab), &n(f.vocab - 1)])),
        ],
    }
}

pub(super) fn embed_lesson(f: &Facts) -> Lesson {
    Lesson {
        title: L_EMBED,
        scenes: vec![
            scene(Pic::Lookup, trf("Each id selects one row of the embedding table: a vector of {} numbers. The table has {} rows, one per token.", &[&n(f.width), &n(f.vocab)])),
            scene(Pic::Map, tr("Training places tokens that are used in similar ways close together, so directions in this space come to carry meaning.")),
        ],
    }
}

pub(super) fn network_file(f: &Facts) -> Lesson {
    let fam = f.family.map(crate::views::live_net::family_word).unwrap_or_default();
    Lesson { title: L_FILE, scenes: vec![scene(Pic::NetFile, trf("This is a {} with {} parameters, in a graph of {} operations.", &[&fam.to_lowercase(), &util::count(f.params), &n(f.nodes as i64)]))] }
}

pub(super) fn classes_scene(f: &Facts) -> Scene {
    if f.classes > 1 {
        scene(Pic::Classes, trf("Last, a fully connected layer turns the features into {} scores, and softmax turns them into probabilities.", &[&n(f.classes as i64)]))
    } else {
        scene(Pic::Classes, tr("Last, a fully connected layer turns the features into the network's output."))
    }
}

pub(super) fn lessons(f: &Facts) -> Vec<Lesson> {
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
pub(super) fn graph_extras(f: &Facts, out: &mut Vec<Lesson>) {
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
pub(super) fn duration(text: &str) -> f32 {
    (text.chars().count() as f32 / 15.0 + 3.0).clamp(7.0, 16.0)
}

