//! Contrastive image–text models: CLIP (transformers or open_clip folders) and SigLIP.
//!
//! Two towers map a picture and a text into one space; the score of a pair is the cosine of the
//! two vectors times `exp(logit_scale)` (plus `logit_bias` for SigLIP). CLIP turns a picture's
//! scores over several texts into probabilities with a softmax (the texts compete); SigLIP
//! judges every pair on its own with a sigmoid.
//!
//! The image tower is a `vit::Vit` (see `vit_clip`), the text tower `clip_text::TextTower`.
//! Tokenizers: CLIP's byte-pair one (`clip_tok`); SigLIP's SentencePiece and SigLIP 2's Gemma
//! tokenizer through the encoder pipeline (`enc_tok`), padded to the length the processor uses.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::clip_text::{TextLayer, TextOutput, TextTower};
use crate::clip_tok::ClipBpe;
use crate::enc_tok::EncoderTokenizer;
use crate::image::Image;
use crate::vit::{Focus, Layer, Output, Vit};
use crate::vit_prep::Pixels;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Clip,
    Siglip,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Clip => "CLIP",
            Kind::Siglip => "SigLIP",
        }
    }
}

pub enum TextTokenizer {
    Clip(ClipBpe),
    Pieces(Box<EncoderTokenizer>),
}

/// The tokenizer with the processor's cut and padding.
pub struct TextSide {
    pub tokenizer: TextTokenizer,
    /// Texts are cut (and, for SigLIP, padded) to this many tokens.
    pub max_len: usize,
    pub pad_to_max: bool,
    pub pad_id: u32,
    /// SigLIP's tokenizer class cleans the text first: lower case, every ASCII punctuation
    /// mark removed, whitespace folded (its tokenizer.json forgets `<` and `>`).
    pub canonicalize: bool,
}

/// SigLIP's `canonicalize_text` with lower casing.
fn canonical(text: &str) -> String {
    let kept: String = text.to_lowercase().chars().filter(|c| !c.is_ascii_punctuation()).collect();
    kept.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One tokenised text.
#[derive(Debug, Clone)]
pub struct Tokens {
    pub ids: Vec<u32>,
    /// Readable text of each id.
    pub pieces: Vec<String>,
    /// Ids before padding.
    pub real: usize,
}

pub struct Clip {
    pub folder: PathBuf,
    pub kind: Kind,
    /// Which files it came from ("transformers" or "open_clip").
    pub layout: &'static str,
    pub vision: std::sync::Arc<Vit>,
    pub text: TextTower,
    pub tok: TextSide,
    pub logit_scale: f32,
    pub logit_bias: Option<f32>,
}

fn read_json(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

fn has(s: &dyn Source, n: &str) -> bool {
    s.info(n).is_ok()
}

fn scalar(s: &dyn Source, n: &str) -> Option<f32> {
    if !has(s, n) {
        return None;
    }
    crate::linear::vector(s, n).ok().and_then(|v| v.first().copied())
}

const TYPES: [&str; 3] = ["clip", "siglip", "siglip2"];

/// Whether a folder holds a two-tower model this runner reads.
pub fn supports(folder: &Path, config: &Json) -> bool {
    let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
    TYPES.contains(&mt) || is_open_clip(folder)
}

pub fn is_open_clip(folder: &Path) -> bool {
    folder.join("open_clip_config.json").is_file()
}

/// L2-normalised copy.
pub fn normalized(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter().map(|x| x / n).collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl TextSide {
    /// From a folder's tokenizer files; `context` is the text tower's position count.
    pub fn open(folder: &Path, siglip: bool, context: usize) -> Result<TextSide> {
        let tconf = read_json(&folder.join("tokenizer_config.json"));
        let data = std::fs::read_to_string(folder.join("tokenizer.json")).ok().and_then(|t| Json::parse(&t).ok());
        let tokenizer = match &data {
            Some(d) if ClipBpe::is_clip(d) => TextTokenizer::Clip(ClipBpe::from_json(d)?),
            _ if !siglip => TextTokenizer::Clip(ClipBpe::open(folder)?),
            _ => TextTokenizer::Pieces(Box::new(EncoderTokenizer::open(folder)?)),
        };
        // SigLIP's processors pad to 64 (the position table's length); CLIP cuts at 77.
        let fixed = data.as_ref().and_then(|d| d.at(&["padding", "strategy", "Fixed"])).and_then(Json::as_i64).map(|v| v as usize);
        let model_max = tconf.get("model_max_length").and_then(Json::as_f64).filter(|&v| v > 0.0 && v < 1e6).map(|v| v as usize);
        let max_len = fixed.or(model_max).unwrap_or(context).min(context);
        let pad_id = match &tokenizer {
            TextTokenizer::Clip(t) => t.eos,
            TextTokenizer::Pieces(t) => data.as_ref().and_then(|d| d.at(&["padding", "pad_id"])).and_then(Json::as_i64).map_or(t.pad, |v| v as u32),
        };
        let canonicalize = tconf.get("tokenizer_class").and_then(Json::as_str) == Some("SiglipTokenizer");
        Ok(TextSide { tokenizer, max_len, pad_to_max: siglip, pad_id, canonicalize })
    }

    /// The ids the model reads for a text.
    pub fn tokenize(&self, text: &str) -> Tokens {
        let mut ids = match &self.tokenizer {
            TextTokenizer::Clip(t) => t.encode(text, self.max_len),
            TextTokenizer::Pieces(t) => {
                let clean = if self.canonicalize { canonical(text) } else { text.to_string() };
                let mut ids = t.encode(&clean, None).ids;
                if ids.len() > self.max_len {
                    // Truncation keeps the end token the template adds.
                    let last = ids.last().copied();
                    ids.truncate(self.max_len);
                    if let (Some(l), Some(sep)) = (last, t.sep) {
                        if l == sep {
                            if let Some(x) = ids.last_mut() {
                                *x = sep;
                            }
                        }
                    }
                }
                ids
            }
        };
        let real = ids.len();
        if self.pad_to_max && ids.len() < self.max_len {
            ids.resize(self.max_len, self.pad_id);
        }
        let pieces = ids.iter().map(|&i| self.piece(i)).collect();
        Tokens { ids, pieces, real }
    }

    pub fn piece(&self, id: u32) -> String {
        match &self.tokenizer {
            TextTokenizer::Clip(t) => t.display(id),
            TextTokenizer::Pieces(t) => t.display(id),
        }
    }
}

impl Clip {
    pub fn open(path: &Path) -> Result<Clip> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let config = source.config();
        Clip::from_source(source.as_ref(), folder, &config)
    }

    pub fn from_source(s: &dyn Source, folder: PathBuf, config: &Json) -> Result<Clip> {
        if is_open_clip(&folder) && !has(s, "vision_model.embeddings.patch_embedding.weight") {
            return Clip::open_clip(s, folder);
        }
        let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
        let kind = match mt {
            "clip" => Kind::Clip,
            "siglip" => Kind::Siglip,
            "siglip2" => bail!("SigLIP 2 NaFlex (model_type \"siglip2\": pictures at their own aspect ratio with a patch mask) is not supported yet; the fixed-resolution SigLIP 2 checkpoints (model_type \"siglip\") are"),
            _ => bail!("Not a CLIP or SigLIP model (model_type \"{mt}\")"),
        };
        let siglip = kind == Kind::Siglip;
        let vc = config.get("vision_config").cloned().unwrap_or_default();
        let tc = config.get("text_config").cloned().unwrap_or_default();
        let vision = std::sync::Arc::new(crate::vit_clip::hf_vision(s, folder.clone(), &vc, "vision_model.", siglip, Some("visual_projection.weight"))?);
        let text = TextTower::hf(s, &tc, "text_model.", siglip, Some("text_projection.weight"))?;
        let tok = TextSide::open(&folder, siglip, text.context)?;
        let logit_scale = scalar(s, "logit_scale").unwrap_or(config.get("logit_scale_init_value").and_then(Json::as_f64).unwrap_or(2.6592) as f32);
        let logit_bias = if siglip { Some(scalar(s, "logit_bias").unwrap_or(0.0)) } else { None };
        Ok(Clip { folder, kind, layout: "transformers", vision, text, tok, logit_scale, logit_bias })
    }

    fn open_clip(s: &dyn Source, folder: PathBuf) -> Result<Clip> {
        let cfg = read_json(&folder.join("open_clip_config.json"));
        let tc = cfg.at(&["model_cfg", "text_cfg"]).cloned().unwrap_or_default();
        if has(s, "logit_bias") || cfg.at(&["model_cfg", "init_logit_bias"]).is_some() {
            bail!("open_clip SigLIP models (timm image tower, sigmoid loss) are not read in open_clip form yet; transformers SigLIP folders are");
        }
        let vision = std::sync::Arc::new(crate::vit_clip::open_clip_visual(s, folder.clone(), &cfg)?);
        let text = TextTower::open_clip(s, &cfg)?;
        let tokenizer = TextTokenizer::Clip(ClipBpe::open(&folder)?);
        let max_len = tc.get("context_length").and_then(Json::as_i64).map_or(77, |v| v as usize).min(text.context);
        let tok = TextSide { tokenizer, max_len, pad_to_max: false, pad_id: 0, canonicalize: false };
        let logit_scale = scalar(s, "logit_scale").unwrap_or(4.6052);
        Ok(Clip { folder, kind: Kind::Clip, layout: "open_clip", vision, text, tok, logit_scale, logit_bias: None })
    }

    /// The ids the model reads for a text.
    pub fn tokenize(&self, text: &str) -> Tokens {
        self.tok.tokenize(text)
    }

    pub fn piece(&self, id: u32) -> String {
        self.tok.piece(id)
    }

    /// Prepare a picture as the processor does.
    pub fn prepare(&self, image: &Image) -> Pixels {
        self.vision.prepare(image)
    }

    /// The image tower on a prepared tensor.
    pub fn image(&self, pixels: &[f32], height: usize, width: usize, focus: Focus, on_layer: impl FnMut(&Layer)) -> Result<Output> {
        self.vision.forward(pixels, height, width, focus, on_layer)
    }

    pub fn image_embeds(&self, image: &Image) -> Result<Vec<f32>> {
        let px = self.prepare(image);
        Ok(self.image(&px.values, px.height, px.width, Focus::Class, |_| {})?.embeds)
    }

    /// The text tower on ids.
    pub fn text_ids(&self, ids: &[u32], on_layer: impl FnMut(&TextLayer)) -> Result<TextOutput> {
        self.text.forward(ids, on_layer)
    }

    pub fn text_embeds(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.text_ids(&self.tokenize(text).ids, |_| {})?.embeds)
    }

    /// The score of a pair from raw embeddings: `cos · exp(scale) (+ bias)`.
    pub fn logit(&self, image: &[f32], text: &[f32]) -> f32 {
        dot(&normalized(image), &normalized(text)) * self.logit_scale.exp() + self.logit_bias.unwrap_or(0.0)
    }

    /// `images × texts` scores.
    pub fn logits(&self, images: &[Vec<f32>], texts: &[Vec<f32>]) -> Vec<f32> {
        let ti: Vec<Vec<f32>> = texts.iter().map(|t| normalized(t)).collect();
        let scale = self.logit_scale.exp();
        images.iter().flat_map(|i| {
            let i = normalized(i);
            ti.iter().map(move |t| dot(&i, t) * scale + self.logit_bias.unwrap_or(0.0)).collect::<Vec<_>>()
        }).collect()
    }

    /// Probabilities from one picture's scores: softmax across texts (CLIP), or a sigmoid per
    /// text (SigLIP).
    pub fn probabilities(&self, scores: &[f32]) -> Vec<f32> {
        match self.kind {
            Kind::Siglip => scores.iter().map(|s| 1.0 / (1.0 + (-s).exp())).collect(),
            Kind::Clip => {
                let top = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                let sum = e.iter().sum::<f32>().max(f32::MIN_POSITIVE);
                e.into_iter().map(|v| v / sum).collect()
            }
        }
    }

    /// Patch–text similarity: each patch's final features through the image tower's last norm
    /// and projection, against the text's embedding (cosine). Not what the model was trained to
    /// output — an approximate localisation.
    pub fn patch_similarity(&self, out: &Output, text: &[f32]) -> Vec<f32> {
        let d = self.vision.hidden;
        let prefix = self.vision.prefix;
        let t = normalized(text);
        let np = out.grid_h * out.grid_w;
        let mut sims = Vec::with_capacity(np);
        for p in 0..np {
            let at = (prefix + p) * d;
            let mut v = out.hidden.get(at..at + d).map(<[f32]>::to_vec).unwrap_or_else(|| vec![0.0; d]);
            if self.vision.norm_pool_only {
                if let Some(n) = &self.vision.norm {
                    n.apply(&mut v, d);
                }
            }
            let e = match &self.vision.projection {
                Some(pr) => pr.forward(&v, 1),
                None => v,
            };
            if e.len() != t.len() {
                return Vec::new();
            }
            sims.push(dot(&normalized(&e), &t));
        }
        sims
    }

    /// A label's vector for zero-shot classification: the mean of its prompts' normalised
    /// embeddings (`{}` in each template is the label), normalised again.
    pub fn label_embedding(&self, label: &str, templates: &[&str]) -> Result<Vec<f32>> {
        let mut sum = vec![0f32; self.embed_dim()];
        let list: Vec<String> = if templates.is_empty() { vec![label.to_string()] } else { templates.iter().map(|t| t.replace("{}", label)).collect() };
        for t in &list {
            for (a, b) in sum.iter_mut().zip(normalized(&self.text_embeds(t)?)) {
                *a += b;
            }
        }
        Ok(normalized(&sum))
    }

    /// The shared space's width.
    pub fn embed_dim(&self) -> usize {
        self.text.embed_dim()
    }

    pub fn describe(&self) -> String {
        format!(
            "{} ({}; image tower {} layers, {} heads, {} px patches; text tower {} layers, {} tokens; shared space {})",
            self.kind.name(),
            self.layout,
            self.vision.layers(),
            self.vision.heads,
            self.vision.patch,
            self.text.layers(),
            self.tok.max_len,
            self.embed_dim()
        )
    }
}

/// OpenAI's 18 CIFAR-10 prompts.
pub const CIFAR_TEMPLATES: [&str; 18] = [
    "a photo of a {}.", "a blurry photo of a {}.", "a black and white photo of a {}.", "a low contrast photo of a {}.", "a high contrast photo of a {}.", "a bad photo of a {}.", "a good photo of a {}.", "a photo of a small {}.", "a photo of a big {}.",
    "a photo of the {}.", "a blurry photo of the {}.", "a black and white photo of the {}.", "a low contrast photo of the {}.", "a high contrast photo of the {}.", "a bad photo of the {}.", "a good photo of the {}.", "a photo of the small {}.", "a photo of the big {}.",
];

/// OpenAI's 7-prompt ImageNet ensemble (the subset its notebook recommends).
pub const TEMPLATES: [&str; 7] = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.", "a {} in a video game.", "art of the {}.", "a photo of the small {}."];

/// Open a model.
pub fn open(path: &Path) -> Result<Clip> {
    Clip::open(path)
}
