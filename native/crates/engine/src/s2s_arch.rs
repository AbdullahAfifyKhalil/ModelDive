//! The layouts of the encoder–decoder families and the loading of their weights into one shared
//! set of blocks: Marian, BART, mBART, Pegasus, BlenderBot (small), M2M100 / NLLB and T5
//! (v1.0, v1.1 / Flan-T5, mT5, ByT5).
//!
//! What differs between them, and is read here once:
//! - positions: fixed sinusoids (Marian, Pegasus; M2M100's variant with `log(10000)/(d/2-1)` and
//!   an offset of `pad + 1`), learned tables (BART/mBART with an offset of 2, BlenderBot without),
//!   or T5's relative position buckets (one bias table per stack, in its first layer);
//! - norms: post-norm (Marian, BART, BlenderBot-small) or pre-norm with a final norm (mBART,
//!   Pegasus, BlenderBot, M2M100, T5); T5's is an RMS norm without bias; `layernorm_embedding`
//!   when present (BlenderBot-small's decoder applies it before adding positions);
//! - the embedding scale (√d with `scale_embedding`), T5's unscaled attention and its
//!   `d_model^-0.5` before a tied output head, `final_logits_bias`;
//! - the feed-forward: one matrix and an activation, or T5 v1.1's gated GELU.

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::nn;
use crate::ops::{Activation, Norm, NormKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Marian,
    Bart,
    MBart,
    Pegasus,
    BlenderbotSmall,
    Blenderbot,
    M2M100,
    T5,
}

impl Family {
    pub fn from_model_type(t: &str) -> Option<Family> {
        Some(match t {
            "marian" => Family::Marian,
            "bart" => Family::Bart,
            "mbart" => Family::MBart,
            "pegasus" => Family::Pegasus,
            "blenderbot-small" | "blenderbot_small" => Family::BlenderbotSmall,
            "blenderbot" => Family::Blenderbot,
            "m2m_100" | "nllb" => Family::M2M100,
            "t5" | "mt5" => Family::T5,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Family::Marian => "Marian",
            Family::Bart => "BART",
            Family::MBart => "mBART",
            Family::Pegasus => "Pegasus",
            Family::BlenderbotSmall => "BlenderBot-small",
            Family::Blenderbot => "BlenderBot",
            Family::M2M100 => "M2M100",
            Family::T5 => "T5",
        }
    }

    fn pre_norm(self) -> bool {
        !matches!(self, Family::Marian | Family::Bart | Family::BlenderbotSmall)
    }
}

/// Where positions come from.
pub enum Positions {
    /// rows × d added to the embeddings, starting at row `offset`.
    Table { rows: Vec<f32>, offset: usize, count: usize },
    /// T5: per-stack bias tables (buckets × heads).
    Relative { encoder: Vec<f32>, decoder: Vec<f32>, buckets: usize, max_distance: usize },
}

pub struct Attn {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub norm: Norm,
}

pub struct Ffn {
    pub wi: Linear,
    /// The gate's second input (T5 v1.1): `act(wi·x) * (wi2·x)`.
    pub wi2: Option<Linear>,
    pub wo: Linear,
    pub norm: Norm,
}

pub struct Layer {
    pub attn: Attn,
    pub cross: Option<Attn>,
    pub ffn: Ffn,
}

/// One stack (encoder or decoder).
pub struct Stack {
    pub layers: Vec<Layer>,
    pub embed_norm: Option<Norm>,
    pub final_norm: Option<Norm>,
    /// Separate learned positions per stack (BART-style tables).
    pub positions: Option<Vec<f32>>,
}

pub struct Weights {
    pub family: Family,
    pub model_type: String,
    pub hidden: usize,
    pub heads: usize,
    /// Per-head width (T5's `d_kv`; d_model / heads elsewhere).
    pub head_dim: usize,
    pub vocab: usize,
    pub pre_norm: bool,
    pub embed_scale: f32,
    /// BlenderBot-small's decoder normalises the embeddings before adding positions.
    pub norm_before_positions: bool,
    /// q·k scale (1 for T5).
    pub attn_scale: f32,
    /// Applied to the last state before a tied T5 head.
    pub head_scale: f32,
    pub activation: Activation,
    pub embed: Linear,
    pub head: Option<Linear>,
    pub final_logits_bias: Vec<f32>,
    pub positions: Positions,
    pub encoder: Stack,
    pub decoder: Stack,
}

fn int(c: &Json, key: &str) -> Option<usize> {
    c.get(key).and_then(Json::as_i64).map(|v| v.max(0) as usize)
}

/// A linear layer, with its bias when the file has one.
fn lin(s: &dyn Source, base: &str) -> Result<Linear> {
    let bias = format!("{base}.bias");
    Linear::load(s, &format!("{base}.weight"), s.info(&bias).is_ok().then_some(bias.as_str()))
}

fn rms(s: &dyn Source, name: &str, eps: f32) -> Result<Norm> {
    Ok(Norm { kind: NormKind::Rms, weight: Some(crate::linear::vector(s, name)?), bias: None, offset: false, eps })
}

fn ln_opt(s: &dyn Source, base: &str, eps: f32) -> Result<Option<Norm>> {
    if s.info(&format!("{base}.weight")).is_err() {
        return Ok(None);
    }
    nn::layer_norm(s, &format!("{base}.weight"), &format!("{base}.bias"), eps).map(Some)
}

/// M2M100's sinusoids: `log(10000)/(d/2 - 1)` frequencies, sines then cosines, row `pad` zero.
fn m2m_sinusoids(rows: usize, d: usize, pad: usize) -> Vec<f32> {
    let mut t = nn::sinusoids(rows, d, 10000.0, 1);
    if pad < rows {
        t[pad * d..(pad + 1) * d].iter_mut().for_each(|v| *v = 0.0);
    }
    t
}

fn load_t5(s: &dyn Source, c: &Json, model_type: &str) -> Result<Weights> {
    let hidden = int(c, "d_model").unwrap_or(512);
    let heads = int(c, "num_heads").unwrap_or(8);
    let head_dim = int(c, "d_kv").unwrap_or(hidden / heads.max(1));
    let eps = c.get("layer_norm_epsilon").and_then(Json::as_f64).unwrap_or(1e-6) as f32;
    let proj = c.get("feed_forward_proj").and_then(Json::as_str).unwrap_or("relu");
    let gated = proj.starts_with("gated-");
    let act = c.get("dense_act_fn").and_then(Json::as_str).unwrap_or(proj.trim_start_matches("gated-"));
    let activation = Activation::from_name(if act == "gelu" && gated { "gelu_new" } else { act });
    let embed_name = ["shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight"].into_iter().find(|n| s.info(n).is_ok()).unwrap_or("shared.weight");
    let embed = Linear::load(s, embed_name, None)?;
    let vocab = embed.rows;
    // transformers 5 writes `scale_decoder_outputs` (and always ties); older files say
    // `tie_word_embeddings: false` for v1.1 / mT5 / ByT5 and carry their own `lm_head`.
    let tied = c.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(true);
    // mT5 never scales (its code has no such step; its files say `tie_word_embeddings: false`).
    let scaled = model_type != "mt5" && c.get("scale_decoder_outputs").and_then(Json::as_bool).unwrap_or(tied);
    let head = if s.info("lm_head.weight").is_ok() && embed_name != "lm_head.weight" { Some(Linear::load(s, "lm_head.weight", None)?) } else { None };
    let ffn = |base: &str, norm: Norm| -> Result<Ffn> {
        Ok(if gated {
            Ffn { wi: lin(s, &format!("{base}.DenseReluDense.wi_0"))?, wi2: Some(lin(s, &format!("{base}.DenseReluDense.wi_1"))?), wo: lin(s, &format!("{base}.DenseReluDense.wo"))?, norm }
        } else {
            Ffn { wi: lin(s, &format!("{base}.DenseReluDense.wi"))?, wi2: None, wo: lin(s, &format!("{base}.DenseReluDense.wo"))?, norm }
        })
    };
    let attn = |base: &str, kind: &str| -> Result<Attn> {
        let a = format!("{base}.{kind}");
        Ok(Attn { q: lin(s, &format!("{a}.q"))?, k: lin(s, &format!("{a}.k"))?, v: lin(s, &format!("{a}.v"))?, o: lin(s, &format!("{a}.o"))?, norm: rms(s, &format!("{base}.layer_norm.weight"), eps)? })
    };
    let mut enc = Vec::new();
    for l in 0..int(c, "num_layers").unwrap_or(6) {
        let b = format!("encoder.block.{l}.layer");
        enc.push(Layer { attn: attn(&format!("{b}.0"), "SelfAttention")?, cross: None, ffn: ffn(&format!("{b}.1"), rms(s, &format!("{b}.1.layer_norm.weight"), eps)?)? });
    }
    let mut dec = Vec::new();
    // A T5 encoder alone (T5EncoderModel, MusicGen's text encoder) has no decoder stack.
    let has_decoder = s.info("decoder.block.0.layer.0.SelfAttention.q.weight").is_ok();
    let decoder_layers = if has_decoder { int(c, "num_decoder_layers").or_else(|| int(c, "num_layers")).unwrap_or(6) } else { 0 };
    for l in 0..decoder_layers {
        let b = format!("decoder.block.{l}.layer");
        dec.push(Layer { attn: attn(&format!("{b}.0"), "SelfAttention")?, cross: Some(attn(&format!("{b}.1"), "EncDecAttention")?), ffn: ffn(&format!("{b}.2"), rms(s, &format!("{b}.2.layer_norm.weight"), eps)?)? });
    }
    let bias = |side: &str| crate::linear::vector(s, &format!("{side}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"));
    Ok(Weights {
        family: Family::T5,
        model_type: model_type.to_string(),
        hidden,
        heads,
        head_dim,
        vocab,
        pre_norm: true,
        embed_scale: 1.0,
        norm_before_positions: false,
        attn_scale: 1.0,
        head_scale: if scaled { (hidden as f32).powf(-0.5) } else { 1.0 },
        activation,
        embed,
        head,
        final_logits_bias: Vec::new(),
        positions: Positions::Relative { encoder: bias("encoder")?, decoder: if has_decoder { bias("decoder")? } else { Vec::new() }, buckets: int(c, "relative_attention_num_buckets").unwrap_or(32), max_distance: int(c, "relative_attention_max_distance").unwrap_or(128) },
        encoder: Stack { layers: enc, embed_norm: None, final_norm: Some(rms(s, "encoder.final_layer_norm.weight", eps)?), positions: None },
        decoder: Stack { layers: dec, embed_norm: None, final_norm: if has_decoder { Some(rms(s, "decoder.final_layer_norm.weight", eps)?) } else { None }, positions: None },
    })
}

/// Load the weights of an encoder–decoder model of a known family.
pub fn load(s: &dyn Source, c: &Json) -> Result<Weights> {
    let model_type = c.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
    let Some(family) = Family::from_model_type(&model_type) else {
        bail!("This text-to-text runner handles Marian, BART, mBART, Pegasus, BlenderBot, M2M100/NLLB and T5 models; this one is {model_type:?}");
    };
    if family == Family::T5 {
        return load_t5(s, c, &model_type);
    }
    if family == Family::Marian && c.get("normalize_before").and_then(Json::as_bool) == Some(true) {
        bail!("This Marian model normalises before each layer, which is not supported yet");
    }
    let hidden = int(c, "d_model").unwrap_or(512);
    let heads = int(c, "encoder_attention_heads").unwrap_or(8);
    if int(c, "decoder_attention_heads").is_some_and(|h| h != heads) {
        bail!("The encoder and decoder have different head counts, which is not supported yet");
    }
    let max_positions = int(c, "max_position_embeddings").unwrap_or(1024);
    let eps = 1e-5;
    let pre = if s.info("model.shared.weight").is_ok() || s.info("model.encoder.layers.0.fc1.weight").is_ok() { "model." } else { "" };
    let p = |name: &str| format!("{pre}{name}");
    let embed_name = [p("shared.weight"), p("encoder.embed_tokens.weight"), p("decoder.embed_tokens.weight"), "lm_head.weight".to_string()].into_iter().find(|n| s.info(n).is_ok()).unwrap_or_else(|| p("shared.weight"));
    let embed = Linear::load(s, &embed_name, None)?;
    let vocab = embed.rows;
    let tied = c.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(true);
    let head = if !tied && s.info("lm_head.weight").is_ok() { Some(Linear::load(s, "lm_head.weight", None)?) } else { None };
    let attn = |base: &str, norm: &str| -> Result<Attn> {
        Ok(Attn { q: lin(s, &format!("{base}.q_proj"))?, k: lin(s, &format!("{base}.k_proj"))?, v: lin(s, &format!("{base}.v_proj"))?, o: lin(s, &format!("{base}.out_proj"))?, norm: nn::layer_norm(s, &format!("{norm}.weight"), &format!("{norm}.bias"), eps)? })
    };
    let stack = |side: &str, cross: bool, n: usize| -> Result<Stack> {
        let mut layers = Vec::new();
        for l in 0..n {
            let b = p(&format!("{side}.layers.{l}"));
            layers.push(Layer {
                attn: attn(&format!("{b}.self_attn"), &format!("{b}.self_attn_layer_norm"))?,
                cross: if cross { Some(attn(&format!("{b}.encoder_attn"), &format!("{b}.encoder_attn_layer_norm"))?) } else { None },
                ffn: Ffn { wi: lin(s, &format!("{b}.fc1"))?, wi2: None, wo: lin(s, &format!("{b}.fc2"))?, norm: nn::layer_norm(s, &format!("{b}.final_layer_norm.weight"), &format!("{b}.final_layer_norm.bias"), eps)? },
            });
        }
        let learned = p(&format!("{side}.embed_positions.weight"));
        let learned = matches!(family, Family::Bart | Family::MBart | Family::BlenderbotSmall | Family::Blenderbot) && s.info(&learned).is_ok();
        Ok(Stack {
            layers,
            embed_norm: ln_opt(s, &p(&format!("{side}.layernorm_embedding")), eps)?,
            final_norm: if family.pre_norm() { ln_opt(s, &p(&format!("{side}.layer_norm")), eps)? } else { None },
            positions: if learned { Some(crate::linear::vector(s, &p(&format!("{side}.embed_positions.weight")))?) } else { None },
        })
    };
    let encoder = stack("encoder", false, int(c, "encoder_layers").unwrap_or(6))?;
    let decoder = stack("decoder", true, int(c, "decoder_layers").unwrap_or(6))?;
    let pad = int(c, "pad_token_id").unwrap_or(1);
    let positions = match family {
        Family::Bart | Family::MBart => Positions::Table { rows: Vec::new(), offset: 2, count: max_positions },
        Family::BlenderbotSmall | Family::Blenderbot => Positions::Table { rows: Vec::new(), offset: 0, count: max_positions },
        Family::M2M100 => Positions::Table { rows: m2m_sinusoids(max_positions + pad + 1, hidden, pad), offset: pad + 1, count: max_positions },
        _ => Positions::Table { rows: nn::sinusoids(max_positions, hidden, 10000.0, 0), offset: 0, count: max_positions },
    };
    let final_logits_bias = [p("final_logits_bias"), "final_logits_bias".to_string()].into_iter().find(|n| s.info(n).is_ok()).map(|n| crate::linear::vector(s, &n)).transpose()?.unwrap_or_default();
    let scale = c.get("scale_embedding").and_then(Json::as_bool).unwrap_or(false);
    let act = c.get("activation_function").and_then(Json::as_str).unwrap_or(if family == Family::Marian { "swish" } else { "gelu" });
    Ok(Weights {
        family,
        model_type,
        hidden,
        heads,
        head_dim: hidden / heads.max(1),
        vocab,
        pre_norm: family.pre_norm(),
        embed_scale: if scale { (hidden as f32).sqrt() } else { 1.0 },
        norm_before_positions: family == Family::BlenderbotSmall,
        attn_scale: ((hidden / heads.max(1)) as f32).powf(-0.5),
        head_scale: 1.0,
        activation: Activation::from_name(act),
        embed,
        head,
        final_logits_bias,
        positions,
        encoder,
        decoder,
    })
}
