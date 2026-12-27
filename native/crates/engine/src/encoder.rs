//! Encoder-only transformers (BERT family), run so that every layer can be watched.
//!
//! All tokens are read at once and every layer refines all of them in parallel, each looking both
//! ways (no causal mask). Supported layouts: BERT (absolute, `relative_key` or
//! `relative_key_query` positions), RoBERTa / XLM-R (positions offset past the padding id),
//! DistilBERT, ELECTRA (embeddings projected up to the hidden width), ALBERT (factorised
//! embeddings, one set of layer weights shared by every layer), MPNet (bucketed relative
//! attention bias), DeBERTa-v2/v3 (`enc_deberta`), ModernBERT (`enc_modern`) and GGUF files in
//! llama.cpp's `bert` layout (`enc_gguf`). Heads: masked-word
//! prediction (tied to the input embeddings), sequence classification, token classification,
//! extractive question answering, and sentence embeddings (the sentence-transformers stack:
//! pooling, optional dense layers, normalisation, read from `modules.json`).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::enc_attn::{attend, bucket_bias, relative_key_bias};
use crate::enc_deberta::Deberta;
use crate::enc_glu::GluBody;
use crate::enc_modern::Modern;
use crate::enc_tok::{EncoderTokenizer, Encoding};
use crate::linear::Linear;
use crate::nn;
use crate::ops::{Activation, Norm};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Bert,
    Roberta,
    DistilBert,
    Electra,
    Albert,
    MpNet,
    Deberta,
    ModernBert,
    /// `nomic_bert`: rotary, fused QKV, SwiGLU (`enc_glu`).
    NomicBert,
    /// JinaBERT v2: `bert` with ALiBi and a GLU feed-forward (`enc_glu`).
    JinaBert,
}

impl Arch {
    pub fn from_model_type(t: &str) -> Option<Arch> {
        Some(match t {
            "bert" | "megatron-bert" => Arch::Bert,
            "mpnet" => Arch::MpNet,
            "deberta-v2" | "deberta" => Arch::Deberta,
            "modernbert" => Arch::ModernBert,
            "nomic_bert" => Arch::NomicBert,
            "jina_bert" => Arch::JinaBert,
            "roberta" | "xlm-roberta" | "camembert" | "data2vec-text" => Arch::Roberta,
            "distilbert" => Arch::DistilBert,
            "electra" => Arch::Electra,
            "albert" => Arch::Albert,
            _ => return None,
        })
    }
}

/// What the model was trained to output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    FillMask,
    Classify,
    Tag,
    Answer,
    Embed,
}

impl Task {
    pub fn name(self) -> &'static str {
        match self {
            Task::FillMask => "fill-mask",
            Task::Classify => "classify",
            Task::Tag => "tag",
            Task::Answer => "qa",
            Task::Embed => "embed",
        }
    }
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm1: Norm,
    up: Linear,
    down: Linear,
    norm2: Norm,
}

/// Masked-word head: transform, norm, then the (tied) vocabulary projection.
struct MlmHead {
    dense: Linear,
    act: Activation,
    norm: Norm,
    decoder: Linear,
}

enum Head {
    None,
    Mlm(MlmHead),
    /// Sequence classification: pool (first token, or the mean for ModernBERT), an optional
    /// dense + activation (+ norm), then the output.
    Classify { pool: Pool, dense: Option<(Linear, Activation)>, norm: Option<Norm>, out: Linear },
    Tag(Linear),
    Answer(Linear),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    Cls,
    Mean,
    Max,
    Last,
}

/// Extra attention scores from relative positions, for the BERT-shaped body.
enum PosBias {
    None,
    /// BERT `relative_key` (`with_key`: `relative_key_query`): a distance table of head vectors.
    RelKey { max: usize, with_key: bool },
    /// MPNet: buckets × heads, shared by every layer.
    Buckets { table: Vec<f32>, buckets: usize, max_distance: usize },
}

/// What turns embeddings into the last hidden states.
enum Body {
    /// Post-norm BERT layers (BERT, RoBERTa, DistilBERT, ELECTRA, ALBERT, MPNet).
    Post { layers: Vec<Layer>, layer_of: Vec<usize>, act: Activation, pos: PosBias },
    Deberta(Box<Deberta>),
    Modern(Box<Modern>),
    Glu(Box<GluBody>),
}

/// The sentence-transformers modules after the transformer.
struct SentenceStack {
    pool: Pool,
    dense: Vec<(Linear, Option<Activation>)>,
    normalize: bool,
}

pub struct Encoder {
    pub folder: PathBuf,
    pub arch: Arch,
    pub model_type: String,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub task: Task,
    /// Class names for classification and tagging heads (`id2label`).
    pub labels: Vec<String>,
    pub tokenizer: EncoderTokenizer,
    word: Linear,
    positions: Option<Linear>,
    types: Option<Linear>,
    embed_norm: Norm,
    project: Option<Linear>,
    /// DeBERTa projects the embeddings before normalising them; ELECTRA / ALBERT after.
    project_first: bool,
    body: Body,
    position_offset: usize,
    head: Head,
    /// A masked-word head kept alongside another head (for the logit lens), when the file has one.
    lens: Option<MlmHead>,
    sentence: Option<SentenceStack>,
    pub max_positions: usize,
    /// BERT `relative_key`: each layer's distance table.
    rel_tables: Vec<Vec<f32>>,
}

/// Everything one forward pass shows.
#[derive(Debug, Clone, Default)]
pub struct Pass {
    pub encoding: Encoding,
    /// Per layer (embeddings first): tokens × hidden.
    pub states: Vec<Vec<f32>>,
    /// Per layer: heads × tokens × tokens attention weights.
    pub attention: Vec<Vec<f32>>,
    pub seconds: f64,
}

/// One fill-mask guess.
#[derive(Debug, Clone)]
pub struct Guess {
    pub id: u32,
    pub text: String,
    pub p: f32,
}

/// A run of tagged tokens grouped into one span (`B-PER I-PER` → one PER).
#[derive(Debug, Clone)]
pub struct Span {
    pub label: String,
    pub text: String,
    pub first: usize,
    pub last: usize,
    pub score: f32,
}

fn int(c: &Json, key: &str) -> Option<usize> {
    c.get(key).and_then(Json::as_i64).map(|v| v as usize)
}

fn has(source: &dyn Source, name: &str) -> bool {
    source.info(name).is_ok()
}

fn lin(source: &dyn Source, base: &str) -> Result<Linear> {
    let bias = format!("{base}.bias");
    Linear::load(source, &format!("{base}.weight"), has(source, &bias).then_some(bias.as_str()))
}

fn norm(source: &dyn Source, base: &str, eps: f32) -> Result<Norm> {
    nn::layer_norm(source, &format!("{base}.weight"), &format!("{base}.bias"), eps)
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s.max(f32::MIN_POSITIVE)).collect()
}

fn mlm_head(source: &dyn Source, arch: Arch, word: &Linear, hidden_act: Activation, head_act: Activation, eps: f32) -> Result<Option<MlmHead>> {
    let (dense, norm_name, decoder, bias, act) = match arch {
        Arch::Bert => ("cls.predictions.transform.dense", "cls.predictions.transform.LayerNorm", "cls.predictions.decoder", "cls.predictions.bias", hidden_act),
        Arch::Deberta if has(source, "lm_predictions.lm_head.dense.weight") => ("lm_predictions.lm_head.dense", "lm_predictions.lm_head.LayerNorm", "", "lm_predictions.lm_head.bias", hidden_act),
        Arch::Deberta => ("cls.predictions.transform.dense", "cls.predictions.transform.LayerNorm", "cls.predictions.decoder", "cls.predictions.decoder.bias", hidden_act),
        Arch::Roberta | Arch::MpNet => ("lm_head.dense", "lm_head.layer_norm", "lm_head.decoder", "lm_head.bias", Activation::Gelu),
        Arch::DistilBert => ("vocab_transform", "vocab_layer_norm", "vocab_projector", "vocab_projector.bias", hidden_act),
        Arch::Electra => ("generator_predictions.dense", "generator_predictions.LayerNorm", "generator_lm_head", "generator_lm_head.bias", Activation::Gelu),
        Arch::Albert => ("predictions.dense", "predictions.LayerNorm", "predictions.decoder", "predictions.bias", hidden_act),
        Arch::ModernBert => ("head.dense", "head.norm", "decoder", "decoder.bias", head_act),
        Arch::NomicBert => ("cls.predictions.transform.dense", "cls.predictions.transform.layer_norm", "cls.predictions.decoder", "cls.predictions.decoder.bias", Activation::Gelu),
        Arch::JinaBert => ("cls.predictions.transform.dense", "cls.predictions.transform.LayerNorm", "cls.predictions.decoder", "cls.predictions.bias", hidden_act),
    };
    if !has(source, &format!("{dense}.weight")) {
        return Ok(None);
    }
    let bias = if has(source, bias) { bias.to_string() } else { "cls.predictions.bias".to_string() };
    let bias_values = if has(source, &bias) { Some(crate::linear::vector(source, &bias)?) } else { None };
    let decoder = if !decoder.is_empty() && has(source, &format!("{decoder}.weight")) {
        Linear::load(source, &format!("{decoder}.weight"), None)?
    } else {
        word.clone_rows()
    };
    Ok(Some(MlmHead { dense: lin(source, dense)?, act, norm: norm(source, norm_name, eps)?, decoder: decoder.with_bias(bias_values) }))
}

fn labels_of(c: &Json) -> Vec<String> {
    let mut pairs: Vec<(usize, String)> = c
        .get("id2label")
        .and_then(Json::as_object)
        .unwrap_or(&[])
        .iter()
        .filter_map(|(k, v)| Some((k.parse().ok()?, v.as_str()?.to_string())))
        .collect();
    pairs.sort();
    pairs.into_iter().map(|p| p.1).collect()
}

fn sentence_stack(folder: &Path) -> Result<Option<SentenceStack>> {
    let Ok(text) = std::fs::read_to_string(folder.join("modules.json")) else { return Ok(None) };
    let modules = Json::parse(&text)?;
    let mut stack = SentenceStack { pool: Pool::Cls, dense: Vec::new(), normalize: false };
    let mut pooled = false;
    for m in modules.as_array().unwrap_or(&[]) {
        let kind = m.get("type").and_then(Json::as_str).unwrap_or("");
        let path = folder.join(m.get("path").and_then(Json::as_str).unwrap_or(""));
        let config = std::fs::read_to_string(path.join("config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or(Json::Null);
        let flag = |k: &str| config.get(k).and_then(Json::as_bool).unwrap_or(false);
        if kind.ends_with("Pooling") {
            pooled = true;
            stack.pool = match config.get("pooling_mode").and_then(Json::as_str) {
                Some("mean") => Pool::Mean,
                Some("max") => Pool::Max,
                Some("lasttoken") => Pool::Last,
                Some("cls") => Pool::Cls,
                _ if flag("pooling_mode_mean_tokens") => Pool::Mean,
                _ if flag("pooling_mode_max_tokens") => Pool::Max,
                _ if flag("pooling_mode_lasttoken") => Pool::Last,
                _ => Pool::Cls,
            };
        } else if kind.ends_with("Dense") {
            let source = modeldive_core::open(&path)?;
            let act = config.get("activation_function").and_then(Json::as_str).unwrap_or("");
            let tanh = act.ends_with("Tanh");
            let act = if tanh { Some(Activation::Tanh) } else if act.ends_with("Identity") || act.is_empty() { None } else { Some(Activation::from_name(&act.rsplit('.').next().unwrap_or("").to_lowercase())) };
            stack.dense.push((lin(source.as_ref(), "linear")?, act));
        } else if kind.ends_with("Normalize") {
            stack.normalize = true;
        }
    }
    Ok(pooled.then_some(stack))
}

/// The post-norm layers of BERT-shaped models, and which weights each layer uses (ALBERT shares).
fn post_layers(s: &dyn Source, c: &Json, arch: Arch, prefix: &str, n_layers: usize, eps: f32) -> Result<(Vec<Layer>, Vec<usize>)> {
    let p = |n: &str| format!("{prefix}{n}");
    let mut layers = Vec::new();
    let mut layer_of = Vec::new();
    match arch {
        Arch::DistilBert => {
            for l in 0..n_layers {
                let b = p(&format!("transformer.layer.{l}"));
                layers.push(Layer {
                    q: lin(s, &format!("{b}.attention.q_lin"))?,
                    k: lin(s, &format!("{b}.attention.k_lin"))?,
                    v: lin(s, &format!("{b}.attention.v_lin"))?,
                    o: lin(s, &format!("{b}.attention.out_lin"))?,
                    norm1: norm(s, &format!("{b}.sa_layer_norm"), eps)?,
                    up: lin(s, &format!("{b}.ffn.lin1"))?,
                    down: lin(s, &format!("{b}.ffn.lin2"))?,
                    norm2: norm(s, &format!("{b}.output_layer_norm"), eps)?,
                });
                layer_of.push(l);
            }
        }
        Arch::Albert => {
            let groups = int(c, "num_hidden_groups").unwrap_or(1).max(1);
            let inner = int(c, "inner_group_num").unwrap_or(1).max(1);
            for g in 0..groups {
                for i in 0..inner {
                    let b = p(&format!("encoder.albert_layer_groups.{g}.albert_layers.{i}"));
                    layers.push(Layer {
                        q: lin(s, &format!("{b}.attention.query"))?,
                        k: lin(s, &format!("{b}.attention.key"))?,
                        v: lin(s, &format!("{b}.attention.value"))?,
                        o: lin(s, &format!("{b}.attention.dense"))?,
                        norm1: norm(s, &format!("{b}.attention.LayerNorm"), eps)?,
                        up: lin(s, &format!("{b}.ffn"))?,
                        down: lin(s, &format!("{b}.ffn_output"))?,
                        norm2: norm(s, &format!("{b}.full_layer_layer_norm"), eps)?,
                    });
                }
            }
            for l in 0..n_layers {
                let g = l * groups / n_layers.max(1);
                for i in 0..inner {
                    layer_of.push(g * inner + i);
                }
            }
        }
        Arch::MpNet => {
            for l in 0..n_layers {
                let b = p(&format!("encoder.layer.{l}"));
                layers.push(Layer {
                    q: lin(s, &format!("{b}.attention.attn.q"))?,
                    k: lin(s, &format!("{b}.attention.attn.k"))?,
                    v: lin(s, &format!("{b}.attention.attn.v"))?,
                    o: lin(s, &format!("{b}.attention.attn.o"))?,
                    norm1: norm(s, &format!("{b}.attention.LayerNorm"), eps)?,
                    up: lin(s, &format!("{b}.intermediate.dense"))?,
                    down: lin(s, &format!("{b}.output.dense"))?,
                    norm2: norm(s, &format!("{b}.output.LayerNorm"), eps)?,
                });
                layer_of.push(l);
            }
        }
        _ => {
            for l in 0..n_layers {
                let b = p(&format!("encoder.layer.{l}"));
                layers.push(Layer {
                    q: lin(s, &format!("{b}.attention.self.query"))?,
                    k: lin(s, &format!("{b}.attention.self.key"))?,
                    v: lin(s, &format!("{b}.attention.self.value"))?,
                    o: lin(s, &format!("{b}.attention.output.dense"))?,
                    norm1: norm(s, &format!("{b}.attention.output.LayerNorm"), eps)?,
                    up: lin(s, &format!("{b}.intermediate.dense"))?,
                    down: lin(s, &format!("{b}.output.dense"))?,
                    norm2: norm(s, &format!("{b}.output.LayerNorm"), eps)?,
                });
                layer_of.push(l);
            }
        }
    }
    Ok((layers, layer_of))
}

impl Linear {
    /// A copy of these weights as an independent matrix (for tied output projections).
    pub fn clone_rows(&self) -> Linear {
        self.select_rows(&[(0, self.rows)])
    }
}

impl Encoder {
    pub fn open(path: &Path) -> Result<Encoder> {
        let (source, gguf_tokenizer) = if crate::enc_gguf::is_encoder_gguf(path).is_some() {
            let (s, t) = crate::enc_gguf::open(path)?;
            (s, Some(t))
        } else {
            (modeldive_core::open(path)?, None)
        };
        Encoder::from_source(source.as_ref(), source.folder(), &source.config(), gguf_tokenizer)
    }

    /// An encoder from weights already open (`s` may be a prefixed view of a bigger checkpoint,
    /// as CLAP's `text_model.`) with its config; the tokenizer comes from `folder` unless given.
    pub fn from_source(s: &dyn Source, folder: PathBuf, c: &Json, gguf_tokenizer: Option<EncoderTokenizer>) -> Result<Encoder> {
        let c = c.clone();
        let model_type = c.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
        let Some(arch) = Arch::from_model_type(&model_type) else { bail!("This encoder runner handles BERT, RoBERTa, XLM-R, DistilBERT, ELECTRA, ALBERT, MPNet, DeBERTa-v2/v3, ModernBERT, NomicBERT and JinaBERT v2; this model is {model_type:?}") };
        let alibi = c.get("position_embedding_type").and_then(Json::as_str) == Some("alibi");
        let arch = if arch == Arch::Bert && alibi { Arch::JinaBert } else { arch };
        let nomic = arch == Arch::NomicBert;
        let distil = arch == Arch::DistilBert;
        let modern = arch == Arch::ModernBert;
        let hidden = int(&c, if distil { "dim" } else if nomic { "n_embd" } else { "hidden_size" }).unwrap_or(768);
        let heads = int(&c, if distil || nomic { "n_head" } else { "num_attention_heads" }).or_else(|| int(&c, "n_heads")).unwrap_or(12);
        let n_layers = int(&c, if distil { "n_layers" } else if nomic { "n_layer" } else { "num_hidden_layers" }).unwrap_or(12);
        let eps = c.get(if modern { "norm_eps" } else if nomic { "layer_norm_epsilon" } else { "layer_norm_eps" }).and_then(Json::as_f64).unwrap_or(if modern { 1e-5 } else { 1e-12 }) as f32;
        let act = Activation::from_name(c.get(if distil { "activation" } else { "hidden_act" }).and_then(Json::as_str).unwrap_or("gelu"));
        let head_act = Activation::from_name(c.get("classifier_activation").and_then(Json::as_str).unwrap_or("gelu"));
        if heads == 0 || !hidden.is_multiple_of(heads) {
            bail!("{hidden} hidden units do not split into {heads} heads");
        }
        let head_dim = hidden / heads;
        // The backbone's prefix: bert., roberta., ... or none (a bare AutoModel save).
        let names = ["bert", "roberta", "distilbert", "electra", "albert", "megatron-bert", "camembert", "data2vec_text", "mpnet", "deberta", "model"];
        let word_name = if modern { "embeddings.tok_embeddings.weight" } else { "embeddings.word_embeddings.weight" };
        let prefix = names.iter().map(|n| format!("{n}.")).find(|p| has(s, &format!("{p}{word_name}"))).unwrap_or_default();
        let p = |n: &str| format!("{prefix}{n}");
        let word = Linear::load(s, &p(word_name), None)?;
        // BERT with relative positions keeps an absolute table it does not use.
        let relative = c.get("position_embedding_type").and_then(Json::as_str).is_some_and(|k| k.starts_with("relative_key"));
        let positions = if !relative && !nomic && arch != Arch::JinaBert && has(s, &p("embeddings.position_embeddings.weight")) { Some(Linear::load(s, &p("embeddings.position_embeddings.weight"), None)?) } else { None };
        let types = if has(s, &p("embeddings.token_type_embeddings.weight")) { Some(Linear::load(s, &p("embeddings.token_type_embeddings.weight"), None)?) } else { None };
        let embed_norm = norm(s, &p(if modern { "embeddings.norm" } else if nomic { "emb_ln" } else { "embeddings.LayerNorm" }), eps)?;
        let (project, project_first) = if has(s, &p("embeddings_project.weight")) {
            (Some(lin(s, &p("embeddings_project"))?), false)
        } else if has(s, &p("encoder.embedding_hidden_mapping_in.weight")) {
            (Some(lin(s, &p("encoder.embedding_hidden_mapping_in"))?), false)
        } else if has(s, &p("embeddings.embed_proj.weight")) {
            (Some(lin(s, &p("embeddings.embed_proj"))?), true)
        } else {
            (None, false)
        };
        let body = match arch {
            Arch::Deberta => Body::Deberta(Box::new(Deberta::load(s, &c, &prefix, hidden, heads, n_layers, eps)?)),
            Arch::ModernBert => Body::Modern(Box::new(Modern::load(s, &c, &prefix, hidden, heads, n_layers, eps)?)),
            Arch::NomicBert => Body::Glu(Box::new(GluBody::nomic(s, &c, &prefix, hidden, heads, n_layers, eps)?)),
            Arch::JinaBert => Body::Glu(Box::new(GluBody::jina(s, &c, &prefix, hidden, heads, n_layers, eps)?)),
            _ => {
                let (layers, layer_of) = post_layers(s, &c, arch, &prefix, n_layers, eps)?;
                for l in &layers {
                    if l.q.cols != hidden || l.q.rows != hidden {
                        bail!("The attention weights do not match the hidden size {hidden}");
                    }
                }
                let kind = c.get("position_embedding_type").and_then(Json::as_str).unwrap_or("absolute");
                let max = int(&c, "max_position_embeddings").unwrap_or(512);
                let pos = match kind {
                    "relative_key" | "relative_key_query" => {
                        let base = format!("{}.attention.self.distance_embedding.weight", p("encoder.layer.0"));
                        if s.info(&base).map(|i| i.shape.iter().product::<u64>()).unwrap_or(0) != ((2 * max - 1) * head_dim) as u64 {
                            bail!("The relative position table does not match {max} positions");
                        }
                        // Every layer has its own table; they are read in `with_relative_tables`.
                        PosBias::RelKey { max, with_key: kind == "relative_key_query" }
                    }
                    "absolute" => PosBias::None,
                    _ if arch == Arch::MpNet => PosBias::None,
                    other => bail!("Position embeddings of type {other:?} are not supported"),
                };
                let pos = if arch == Arch::MpNet && has(s, &p("encoder.relative_attention_bias.weight")) {
                    // transformers buckets into 32 whatever the table size (`compute_position_bias` default).
                    let buckets = 32;
                    PosBias::Buckets { table: crate::linear::vector(s, &p("encoder.relative_attention_bias.weight"))?, buckets, max_distance: 128 }
                } else {
                    pos
                };
                Body::Post { layers, layer_of, act, pos }
            }
        };
        let mlm = mlm_head(s, arch, &word, act, head_act, eps)?;
        let labels = labels_of(&c);
        let first_arch = c.get("architectures").and_then(Json::as_array).and_then(|a| a.first()).and_then(Json::as_str).unwrap_or("").to_string();
        let head = if has(s, "qa_outputs.weight") {
            Head::Answer(lin(s, "qa_outputs")?)
        } else if has(s, "classifier.out_proj.weight") {
            // RoBERTa / ELECTRA / MPNet: dense + activation on the first token, then the output.
            Head::Classify { pool: Pool::Cls, dense: Some((lin(s, "classifier.dense")?, if arch == Arch::Electra { Activation::Gelu } else { Activation::Tanh })), norm: None, out: lin(s, "classifier.out_proj")? }
        } else if has(s, "pre_classifier.weight") {
            Head::Classify { pool: Pool::Cls, dense: Some((lin(s, "pre_classifier")?, Activation::Relu)), norm: None, out: lin(s, "classifier")? }
        } else if has(s, "classifier.weight") {
            let out = lin(s, "classifier")?;
            if first_arch.ends_with("ForTokenClassification") {
                Head::Tag(out)
            } else if modern {
                let pool = if c.get("classifier_pooling").and_then(Json::as_str) == Some("mean") { Pool::Mean } else { Pool::Cls };
                Head::Classify { pool, dense: Some((lin(s, "head.dense")?, head_act)), norm: Some(norm(s, "head.norm", eps)?), out }
            } else if arch == Arch::Deberta {
                let a = Activation::from_name(c.get("pooler_hidden_act").and_then(Json::as_str).unwrap_or("gelu"));
                let pooler = if has(s, "pooler.dense.weight") { Some((lin(s, "pooler.dense")?, a)) } else { None };
                Head::Classify { pool: Pool::Cls, dense: pooler, norm: None, out }
            } else {
                let pooler = if has(s, &p("pooler.dense.weight")) { Some((lin(s, &p("pooler.dense"))?, Activation::Tanh)) } else { None };
                Head::Classify { pool: Pool::Cls, dense: pooler, norm: None, out }
            }
        } else {
            Head::None
        };
        let mut sentence = sentence_stack(&folder)?;
        if sentence.is_none() {
            // A GGUF embedding file says how it pools.
            sentence = c.get("gguf_pooling").and_then(Json::as_str).map(|m| SentenceStack { pool: if m == "cls" { Pool::Cls } else if m == "last" { Pool::Last } else { Pool::Mean }, dense: Vec::new(), normalize: true });
        }
        let (head, lens, task) = match head {
            Head::None => match mlm {
                Some(m) if sentence.is_none() => (Head::Mlm(m), None, Task::FillMask),
                m => (Head::None, m, Task::Embed),
            },
            h => {
                let t = match &h {
                    Head::Classify { .. } => Task::Classify,
                    Head::Tag(_) => Task::Tag,
                    _ => Task::Answer,
                };
                (h, mlm, t)
            }
        };
        let tokenizer = match gguf_tokenizer {
            Some(t) => t,
            None => EncoderTokenizer::open(&folder)?,
        };
        // RoBERTa counts positions from past the padding id; MPNet always from 2.
        let position_offset = match arch {
            Arch::Roberta => int(&c, "pad_token_id").unwrap_or(1) + 1,
            Arch::MpNet => 2,
            _ => 0,
        };
        let max_positions = match &positions {
            Some(pos) => pos.rows.saturating_sub(position_offset),
            None if nomic => int(&c, "max_trained_positions").or_else(|| int(&c, "n_positions")).unwrap_or(2048),
            None => int(&c, "max_position_embeddings").unwrap_or(512),
        };
        Encoder {
            folder,
            arch,
            model_type,
            hidden,
            heads,
            head_dim,
            task,
            labels,
            tokenizer,
            word,
            positions,
            types,
            embed_norm,
            project,
            project_first,
            body,
            position_offset,
            head,
            lens,
            sentence,
            max_positions,
            rel_tables: Vec::new(),
        }
        .with_relative_tables(s, &prefix)
    }

    /// BERT `relative_key`: each layer's own distance table.
    fn with_relative_tables(mut self, s: &dyn Source, prefix: &str) -> Result<Encoder> {
        if let Body::Post { layers, pos: PosBias::RelKey { .. }, .. } = &self.body {
            for l in 0..layers.len() {
                self.rel_tables.push(crate::linear::vector(s, &format!("{prefix}encoder.layer.{l}.attention.self.distance_embedding.weight"))?);
            }
        }
        Ok(self)
    }

    pub fn layers(&self) -> usize {
        match &self.body {
            Body::Post { layer_of, .. } => layer_of.len(),
            Body::Deberta(d) => d.layer_count(),
            Body::Modern(m) => m.layer_count(),
            Body::Glu(g) => g.layer_count(),
        }
    }

    /// A token's row of the input embedding table.
    pub fn token_vector(&self, id: u32) -> Option<Vec<f32>> {
        if id as usize >= self.word.rows {
            return None;
        }
        let mut v = vec![0f32; self.word.cols];
        self.word.row(id as usize, &mut v);
        Some(v)
    }

    /// Task prefixes the model was trained with (NomicBERT's), for the Encode view to offer.
    pub fn task_prefixes(&self) -> &'static [&'static str] {
        if self.arch == Arch::NomicBert { crate::enc_glu::NOMIC_PREFIXES } else { &[] }
    }

    pub fn has_lens(&self) -> bool {
        matches!(self.head, Head::Mlm(_)) || self.lens.is_some()
    }

    /// Bytes of weights held (for the Hardware view's memory estimate).
    pub fn weight_bytes(&self) -> usize {
        let l: usize = match &self.body {
            Body::Post { layers, .. } => layers.iter().map(|l| l.q.bytes() + l.k.bytes() + l.v.bytes() + l.o.bytes() + l.up.bytes() + l.down.bytes()).sum(),
            Body::Deberta(d) => d.weight_bytes(),
            Body::Modern(m) => m.weight_bytes(),
            Body::Glu(g) => g.weight_bytes(),
        };
        l + self.word.bytes() + self.positions.as_ref().map_or(0, Linear::bytes)
    }

    /// Run the encoder over one text (or a pair). `keep` keeps every layer's states and attention.
    pub fn forward(&self, text: &str, pair: Option<&str>, keep: bool) -> Result<Pass> {
        self.forward_encoding(self.encoding(text, pair)?, keep)
    }

    /// The tokens the model reads for a text (or a pair), cut to its length.
    pub fn encoding(&self, text: &str, pair: Option<&str>) -> Result<crate::enc_tok::Encoding> {
        let mut encoding = self.tokenizer.encode(text, pair);
        if encoding.ids.is_empty() || self.max_positions == 0 {
            bail!("Nothing to read: the text gave no tokens");
        }
        // Longer texts are cut to what the model reads, keeping the closing separator.
        if encoding.ids.len() > self.max_positions {
            let keep = self.max_positions;
            let last = encoding.ids.len() - 1;
            let (id, piece, ty) = (encoding.ids[last], encoding.pieces[last].clone(), encoding.types[last]);
            encoding.ids.truncate(keep);
            encoding.pieces.truncate(keep);
            encoding.types.truncate(keep);
            if self.tokenizer.sep == Some(id) {
                encoding.ids[keep - 1] = id;
                encoding.pieces[keep - 1] = piece;
                encoding.types[keep - 1] = ty;
            }
        }
        Ok(encoding)
    }

    /// `forward` over tokens that are ready made (some of them masked or taken out).
    pub fn forward_encoding(&self, encoding: crate::enc_tok::Encoding, keep: bool) -> Result<Pass> {
        let started = std::time::Instant::now();
        let n = encoding.ids.len();
        if n == 0 {
            bail!("Nothing to read: the text gave no tokens");
        }
        let e = self.word.cols;
        let mut x = vec![0f32; n * e];
        let mut row = vec![0f32; e];
        for (t, &id) in encoding.ids.iter().enumerate() {
            if id as usize >= self.word.rows {
                bail!("Token id {id} is outside the vocabulary ({} entries)", self.word.rows);
            }
            let out = &mut x[t * e..(t + 1) * e];
            self.word.row(id as usize, out);
            if let Some(positions) = &self.positions {
                positions.row((t + self.position_offset).min(positions.rows - 1), &mut row);
                nn::add(out, &row);
            }
            if let Some(types) = &self.types {
                let ty = (encoding.types[t] as usize).min(types.rows - 1);
                types.row(ty, &mut row);
                nn::add(out, &row);
            }
        }
        let h = match (&self.project, self.project_first) {
            (Some(p), true) => {
                let mut h = p.forward(&x, n);
                self.embed_norm.apply(&mut h, self.hidden);
                h
            }
            (Some(p), false) => {
                self.embed_norm.apply(&mut x, e);
                p.forward(&x, n)
            }
            (None, _) => {
                self.embed_norm.apply(&mut x, e);
                x
            }
        };
        let mut states = Vec::new();
        let mut attention = Vec::new();
        if keep {
            states.push(h.clone());
        }
        let last = match &self.body {
            Body::Post { layers, layer_of, act, pos } => self.run_post(layers, layer_of, *act, pos, h, n, keep, &mut states, &mut attention)?,
            Body::Deberta(d) => d.run(h, n, keep, &mut states, &mut attention)?,
            Body::Modern(m) => m.run(h, n, keep, &mut states, &mut attention)?,
            Body::Glu(g) => g.run(h, n, keep, &mut states, &mut attention)?,
        };
        if !keep {
            states.push(last);
        }
        Ok(Pass { encoding, states, attention, seconds: started.elapsed().as_secs_f64() })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_post(&self, layers: &[Layer], layer_of: &[usize], act: Activation, pos: &PosBias, mut h: Vec<f32>, n: usize, keep: bool, states: &mut Vec<Vec<f32>>, attention: &mut Vec<Vec<f32>>) -> Result<Vec<f32>> {
        let d = self.hidden;
        let scale = (self.head_dim as f32).powf(-0.5);
        let shared = match pos {
            PosBias::Buckets { table, buckets, max_distance } => Some(bucket_bias(table, self.heads, n, *buckets, *max_distance)),
            _ => None,
        };
        for (at, &li) in layer_of.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(at) {
                continue;
            }
            let l = &layers[li];
            let (q, k, v) = (l.q.forward(&h, n), l.k.forward(&h, n), l.v.forward(&h, n));
            let own = match pos {
                PosBias::RelKey { max, with_key, .. } => self.rel_tables.get(li).map(|t| relative_key_bias(&q, &k, n, self.heads, self.head_dim, t, *max, *with_key, scale)),
                _ => None,
            };
            let bias = own.as_deref().or(shared.as_deref());
            let (mixed, probs) = attend(&q, &k, &v, n, self.heads, self.head_dim, scale, bias, None, keep);
            nn::add(&mut h, &l.o.forward(&mixed, n));
            l.norm1.apply(&mut h, d);
            let mut up = l.up.forward(&h, n);
            up.iter_mut().for_each(|v| *v = act.apply(*v));
            nn::add(&mut h, &l.down.forward(&up, n));
            l.norm2.apply(&mut h, d);
            crate::inner::layer(at, &mut h, d);
            if keep {
                states.push(h.clone());
                attention.push(probs);
            }
        }
        Ok(h)
    }

    fn mlm(&self) -> Option<&MlmHead> {
        match &self.head {
            Head::Mlm(m) => Some(m),
            _ => self.lens.as_ref(),
        }
    }

    /// Vocabulary logits for `tokens` rows of hidden states (any layer: the logit lens).
    pub fn vocab_logits(&self, states: &[f32], tokens: usize) -> Option<Vec<f32>> {
        let m = self.mlm()?;
        let mut t = m.dense.forward(states, tokens);
        t.iter_mut().for_each(|v| *v = m.act.apply(*v));
        m.norm.apply(&mut t, m.dense.rows);
        Some(m.decoder.forward(&t, tokens))
    }

    /// What the last matrix of a classifier reads, for teaching it.
    pub fn seen_by_last(&self, pass: &Pass) -> Option<Vec<f32>> {
        let (Head::Classify { pool, dense, norm, .. }, Some(last)) = (&self.head, pass.states.last()) else { return None };
        Some(self.before_last(last, pass.encoding.ids.len(), *pool, dense.as_ref(), norm.as_ref()))
    }

    fn before_last(&self, last: &[f32], n: usize, pool: Pool, dense: Option<&(Linear, Activation)>, norm: Option<&Norm>) -> Vec<f32> {
        let d = self.hidden;
        let mut first = match pool {
            Pool::Mean => (0..d).map(|i| (0..n).map(|t| last[t * d + i]).sum::<f32>() / n as f32).collect(),
            _ => last[..d].to_vec(),
        };
        if let Some((lin, a)) = dense {
            first = lin.forward(&first, 1);
            first.iter_mut().for_each(|v| *v = a.apply(*v));
        }
        if let Some(nm) = norm {
            nm.apply(&mut first, d);
        }
        first
    }

    /// The task head's raw output on the last layer: fill-mask n × vocab, classify labels,
    /// tag n × labels, answer n × 2 (start, end), embed the sentence vector.
    pub fn head_output(&self, pass: &Pass) -> Result<Vec<f32>> {
        let n = pass.encoding.ids.len();
        let Some(last) = pass.states.last() else { bail!("The pass kept no states") };
        Ok(match &self.head {
            Head::Mlm(_) => self.vocab_logits(last, n).unwrap_or_default(),
            Head::Classify { pool, dense, norm, out } => {
                out.forward(&self.before_last(last, n, *pool, dense.as_ref(), norm.as_ref()), 1)
            }
            Head::Tag(out) => out.forward(last, n),
            Head::Answer(out) => out.forward(last, n),
            Head::None => self.pool(last, n),
        })
    }

    /// The sentence vector: the sentence-transformers stack when there is one, mean pooling otherwise.
    pub fn pool(&self, last: &[f32], n: usize) -> Vec<f32> {
        let d = self.hidden;
        let mode = self.sentence.as_ref().map_or(Pool::Mean, |s| s.pool);
        let mut v = match mode {
            Pool::Cls => last[..d].to_vec(),
            Pool::Last => last[(n - 1) * d..n * d].to_vec(),
            Pool::Mean => (0..d).map(|i| (0..n).map(|t| last[t * d + i]).sum::<f32>() / n as f32).collect(),
            Pool::Max => (0..d).map(|i| (0..n).map(|t| last[t * d + i]).fold(f32::NEG_INFINITY, f32::max)).collect(),
        };
        if let Some(s) = &self.sentence {
            for (lin, act) in &s.dense {
                if lin.cols == v.len() {
                    v = lin.forward(&v, 1);
                    if let Some(a) = act {
                        v.iter_mut().for_each(|x| *x = a.apply(*x));
                    }
                }
            }
            if s.normalize {
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                v.iter_mut().for_each(|x| *x /= norm);
            }
        }
        v
    }

    /// One sentence's embedding.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let pass = self.forward(text, None, false)?;
        let n = pass.encoding.ids.len();
        Ok(self.pool(pass.states.last().map_or(&[][..], Vec::as_slice), n))
    }

    /// Top guesses for every mask position (or, without a mask, for the last real token).
    pub fn fill_mask(&self, pass: &Pass, k: usize) -> Vec<(usize, Vec<Guess>)> {
        let n = pass.encoding.ids.len();
        let Some(logits) = pass.states.last().and_then(|s| self.vocab_logits(s, n)) else { return Vec::new() };
        let v = logits.len() / n.max(1);
        let mask = self.tokenizer.mask;
        let positions: Vec<usize> = (0..n).filter(|&t| Some(pass.encoding.ids[t]) == mask).collect();
        positions.into_iter().map(|t| (t, self.top(&logits[t * v..(t + 1) * v], k))).collect()
    }

    pub fn top(&self, logits: &[f32], k: usize) -> Vec<Guess> {
        let p = softmax(logits);
        let mut idx: Vec<usize> = (0..p.len()).collect();
        idx.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
        idx.into_iter().take(k).map(|i| Guess { id: i as u32, text: self.tokenizer.display(i as u32), p: p[i] }).collect()
    }

    pub fn label(&self, i: usize) -> String {
        self.labels.get(i).cloned().unwrap_or_else(|| format!("LABEL_{i}"))
    }

    /// Group tagged tokens into spans (`B-X I-X…`, or runs of the same `X`), skipping `O`.
    pub fn spans(&self, pass: &Pass, logits: &[f32]) -> Vec<Span> {
        let n = pass.encoding.ids.len();
        let c = logits.len() / n.max(1);
        let mut spans: Vec<Span> = Vec::new();
        for t in 0..n {
            let id = pass.encoding.ids[t];
            if Some(id) == self.tokenizer.cls || Some(id) == self.tokenizer.sep {
                continue;
            }
            let p = softmax(&logits[t * c..(t + 1) * c]);
            let (best, score) = p.iter().enumerate().fold((0, 0f32), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            let label = self.label(best);
            if label == "O" {
                continue;
            }
            let (begin, entity) = match label.split_once('-') {
                Some((b, e)) if b == "B" || b == "I" => (b == "B", e.to_string()),
                _ => (false, label.clone()),
            };
            let word = self.tokenizer.display(id);
            let joined = self.tokenizer.continues(id);
            match spans.last_mut() {
                Some(s) if s.last + 1 == t && s.label == entity && (!begin || joined) => {
                    if !joined && !word.starts_with(' ') {
                        s.text.push(' ');
                    }
                    s.text.push_str(&word);
                    s.last = t;
                    s.score = s.score.min(score);
                }
                _ => spans.push(Span { label: entity, text: word.trim().to_string(), first: t, last: t, score }),
            }
        }
        spans
    }

    /// The best answer span (start ≤ end, at most 30 tokens, inside the context).
    pub fn answer(&self, pass: &Pass, logits: &[f32]) -> Option<(usize, usize, f32, String)> {
        let n = pass.encoding.ids.len();
        let start: Vec<f32> = (0..n).map(|t| logits[t * 2]).collect();
        let end: Vec<f32> = (0..n).map(|t| logits[t * 2 + 1]).collect();
        let (ps, pe) = (softmax(&start), softmax(&end));
        let context_from = pass.encoding.types.iter().position(|&t| t == 1).or_else(|| {
            let sep = self.tokenizer.sep?;
            pass.encoding.ids.iter().position(|&i| i == sep).map(|p| p + 1)
        })?;
        let mut best: Option<(usize, usize, f32)> = None;
        for s in context_from..n {
            for e in s..n.min(s + 30) {
                if Some(pass.encoding.ids[e]) == self.tokenizer.sep {
                    break;
                }
                let score = ps[s] * pe[e];
                if best.is_none_or(|b| score > b.2) {
                    best = Some((s, e, score));
                }
            }
        }
        let (s, e, score) = best?;
        let mut text = String::new();
        for &id in &pass.encoding.ids[s..=e] {
            let w = self.tokenizer.display(id);
            if !text.is_empty() && !self.tokenizer.continues(id) && !w.starts_with(' ') {
                text.push(' ');
            }
            text.push_str(&w);
        }
        Some((s, e, score, text.trim().to_string()))
    }
}

/// Cosine similarity.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

pub fn open(path: &Path) -> Result<Encoder> {
    Encoder::open(path)
}

/// Whether a path holds a model this runner can open (its config, or a GGUF encoder file).
pub fn supports_path(path: &Path) -> bool {
    crate::enc_gguf::is_encoder_gguf(path).is_some() || modeldive_core::open(path).is_ok_and(|s| supports(&s.config()))
}

/// Whether a folder holds a model this runner can open (by its config).
pub fn supports(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str).and_then(Arch::from_model_type).is_some()
}
