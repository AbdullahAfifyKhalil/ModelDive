//! Image classifiers and encoders built as plain vision transformers: ViT, DeiT (with its
//! distillation token), DINOv2 (with or without registers, SwiGLU in the giant model), BEiT
//! (relative position bias in every layer) — from transformers folders or timm `vit_*` /
//! `deit_*` checkpoints, safetensors or PyTorch.
//!
//! The picture becomes patches plus a few extra tokens in front (class, distillation,
//! registers); position embeddings are resized when the picture's patch grid differs from the
//! training one. After the blocks, the head reads the class token, the mean of the patch tokens,
//! or both side by side, and gives one score per label (`id2label`).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::image::Image;
use crate::linear::Linear;
use crate::ops::{Activation, Norm};
use crate::vit_core::{self, Block, Ffn, PatchEmbed, Resample};
use crate::vit_prep::{Pixels, Prep};

/// Which design a model follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Vit,
    Deit,
    Dinov2,
    Dinov2Registers,
    Beit,
    /// timm's VisionTransformer (`vit_*`, `deit_*`, `eva`-free variants).
    Timm,
    /// CLIP's image tower (transformers or open_clip layout): pre-norm on the embeddings, the
    /// final norm on the class token only.
    Clip,
    /// SigLIP's image tower: no class token, attention pooling (MAP head).
    Siglip,
    /// Hierarchical backbones (`bb`): window attention or convolutions, no tokens in front.
    Swin,
    Swinv2,
    ConvNext,
    ConvNextV2,
    ResNet,
}

impl Arch {
    pub fn name(self) -> &'static str {
        match self {
            Arch::Vit => "ViT",
            Arch::Deit => "DeiT",
            Arch::Dinov2 => "DINOv2",
            Arch::Dinov2Registers => "DINOv2 with registers",
            Arch::Beit => "BEiT",
            Arch::Timm => "timm ViT",
            Arch::Clip => "CLIP vision",
            Arch::Siglip => "SigLIP vision",
            Arch::Swin => "Swin",
            Arch::Swinv2 => "Swin-v2",
            Arch::ConvNext => "ConvNeXt",
            Arch::ConvNextV2 => "ConvNeXt-V2",
            Arch::ResNet => "ResNet",
        }
    }
}

/// What the head reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    /// The class token.
    Class,
    /// The mean of the patch tokens (then `fc_norm` if there is one).
    Mean,
    /// Class token and mean of patch tokens side by side (DINOv2's classifier).
    ClassAndMean,
    /// A learned query attending over every token (SigLIP's MAP head, timm `attn_pool`).
    Map,
}

pub(crate) struct Head {
    pub(crate) main: Linear,
    /// DeiT's distillation head, averaged with the main one.
    pub(crate) dist: Option<Linear>,
}

/// A loaded model.
pub struct Vit {
    pub folder: PathBuf,
    pub arch: Arch,
    pub hidden: usize,
    pub heads: usize,
    pub patch: usize,
    /// The patch grid the position table was trained for.
    pub grid: (usize, usize),
    /// Tokens in front of the patches: class, distillation, registers.
    pub prefix: usize,
    pub has_class: bool,
    pub registers: usize,
    pub pool: Pool,
    pub labels: Vec<String>,
    pub prep: Prep,
    pub(crate) embed: PatchEmbed,
    pub(crate) class_token: Option<Vec<f32>>,
    pub(crate) dist_token: Option<Vec<f32>>,
    pub(crate) reg_tokens: Vec<f32>,
    /// Rows: `pos_prefix` prefix tokens then the patch grid.
    pub(crate) pos: Option<Vec<f32>>,
    pub(crate) pos_prefix: usize,
    pub(crate) resample: Resample,
    pub(crate) blocks: Vec<Block>,
    /// BEiT: per layer (or one shared) table `((2h-1)(2w-1) + 3) × heads`.
    pub(crate) rel_tables: Vec<Vec<f32>>,
    pub(crate) shared_rel: bool,
    pub(crate) norm: Option<Norm>,
    pub(crate) fc_norm: Option<Norm>,
    pub(crate) pooler: Option<Linear>,
    pub(crate) head: Option<Head>,
    /// Norm on the embeddings before the blocks (CLIP's `pre_layrnorm`, timm `norm_pre`).
    pub(crate) pre_norm: Option<Norm>,
    /// The final norm reads the pooled token only (CLIP), not every token.
    pub(crate) norm_pool_only: bool,
    pub(crate) map: Option<vit_core::MapHead>,
    /// The image projection into the shared image–text space (CLIP's `visual_projection`).
    pub(crate) projection: Option<Linear>,
    /// A hierarchical backbone (Swin, ConvNeXt, ResNet) run instead of the blocks above.
    pub backbone: Option<Box<crate::bb::Backbone>>,
}

/// One layer as the interface sees it.
#[derive(Debug, Clone)]
pub struct Layer {
    pub layer: usize,
    pub layers: usize,
    /// heads × patches: where the focus query looked, per head, over the patch grid
    /// (renormalised over patches so the extra tokens do not dim the picture).
    pub heads: Vec<f32>,
    /// Attention the focus query gave the extra tokens (class, registers), per head.
    pub to_prefix: Vec<f32>,
    /// Size of each patch's features after this layer.
    pub norms: Vec<f32>,
    pub seconds: f64,
}

/// A model's result for one picture.
#[derive(Debug, Clone)]
pub struct Output {
    pub grid_h: usize,
    pub grid_w: usize,
    pub tokens: usize,
    /// `tokens × hidden`, after the final norm (transformers' `last_hidden_state`).
    pub hidden: Vec<f32>,
    /// transformers' `pooler_output` (class token, pooler, or normed mean).
    pub pooled: Vec<f32>,
    /// What the classifier reads.
    pub features: Vec<f32>,
    /// One per label; empty for an encoder without a head.
    pub logits: Vec<f32>,
    /// The pooled vector in the shared image–text space (projected when the model has a
    /// projection; otherwise the pooled output).
    pub embeds: Vec<f32>,
    /// The attention pool's weights over the patches (MAP head), heads averaged.
    pub pool_attn: Vec<f32>,
}

impl Output {
    /// The `k` best labels with their probabilities (softmax over the logits).
    pub fn top(&self, labels: &[String], k: usize) -> Vec<(usize, String, f32)> {
        let top = self.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = self.logits.iter().map(|v| (v - top).exp()).collect();
        let sum: f32 = exp.iter().sum();
        let mut order: Vec<usize> = (0..exp.len()).collect();
        order.sort_by(|a, b| exp[*b].total_cmp(&exp[*a]));
        order.into_iter().take(k).map(|i| (i, labels.get(i).cloned().unwrap_or_else(|| format!("class {i}")), exp[i] / sum.max(f32::MIN_POSITIVE))).collect()
    }
}

/// The query whose attention is reported.
#[derive(Debug, Clone, Copy)]
pub enum Focus {
    /// The class token (or the first patch for a model without one).
    Class,
    Patch(usize, usize),
}

const MODEL_TYPES: [&str; 8] = ["vit", "deit", "dinov2", "dinov2_with_registers", "beit", "data2vec-vision", "clip_vision_model", "siglip_vision_model"];

/// Whether a config describes a model this runner takes.
pub fn supports(config: &Json) -> bool {
    let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
    if MODEL_TYPES.contains(&mt) {
        return true;
    }
    timm_arch(config).is_some() || crate::bb::supports(config)
}

fn timm_arch(config: &Json) -> Option<String> {
    let a = config.get("architecture").and_then(Json::as_str)?;
    (a.starts_with("vit_") || a.starts_with("deit_") || a.starts_with("deit3_")).then(|| a.to_string())
}

fn int(c: &Json, k: &str) -> Option<usize> {
    c.get(k).and_then(Json::as_i64).filter(|&v| v >= 0).map(|v| v as usize)
}

fn has(s: &dyn Source, name: &str) -> bool {
    s.info(name).is_ok()
}

pub(crate) fn labels_from(c: &Json, n: usize) -> Vec<String> {
    let mut out: Vec<String> = (0..n).map(|i| format!("class {i}")).collect();
    if let Some(Json::Object(map)) = c.get("id2label") {
        for (k, v) in map {
            if let (Ok(i), Some(s)) = (k.parse::<usize>(), v.as_str()) {
                if i < n {
                    out[i] = s.to_string();
                }
            }
        }
    } else if let Some(a) = c.get("label_names").and_then(Json::as_array) {
        for (i, v) in a.iter().enumerate().take(n) {
            if let Some(s) = v.as_str() {
                out[i] = s.to_string();
            }
        }
    }
    out
}

fn perfect_square(n: usize) -> Option<usize> {
    let r = (n as f64).sqrt().round() as usize;
    (r * r == n && r > 0).then_some(r)
}

impl Vit {
    /// Open a model folder (or weights file beside its config.json).
    pub fn open(path: &Path) -> Result<Vit> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let config = source.config();
        Vit::from_source(source.as_ref(), folder, &config)
    }

    pub fn from_source(s: &dyn Source, folder: PathBuf, config: &Json) -> Result<Vit> {
        if let Some(v) = crate::bb::open(s, folder.clone(), config) {
            return v;
        }
        if let Some(name) = timm_arch(config) {
            return Vit::timm(s, folder, config, &name);
        }
        if let Some(v) = crate::vit_clip::vision_alone(s, &folder, config) {
            return v;
        }
        let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
        let arch = match mt {
            "vit" => Arch::Vit,
            "deit" => Arch::Deit,
            "dinov2" => Arch::Dinov2,
            "dinov2_with_registers" => Arch::Dinov2Registers,
            "beit" | "data2vec-vision" => Arch::Beit,
            _ => bail!("Not a ViT, DeiT, DINOv2 or BEiT model (model_type \"{mt}\")"),
        };
        let stem = match arch {
            Arch::Vit => "vit",
            Arch::Deit => "deit",
            Arch::Dinov2 => "dinov2",
            Arch::Dinov2Registers => "dinov2_with_registers",
            _ => if mt == "data2vec-vision" { "data2vec_vision" } else { "beit" },
        };
        let p = if has(s, &format!("{stem}.embeddings.patch_embeddings.projection.weight")) { format!("{stem}.") } else { String::new() };
        let e = format!("{p}embeddings.");
        if !has(s, &format!("{e}patch_embeddings.projection.weight")) {
            bail!("No patch embedding ({e}patch_embeddings.projection.weight) in the weights");
        }
        let hidden = int(config, "hidden_size").unwrap_or(768);
        let heads = int(config, "num_attention_heads").unwrap_or(12).max(1);
        let patch = int(config, "patch_size").unwrap_or(16);
        let eps = config.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(if matches!(arch, Arch::Dinov2 | Arch::Dinov2Registers) { 1e-6 } else { 1e-12 }) as f32;
        let act = Activation::from_name(config.get("hidden_act").and_then(Json::as_str).unwrap_or("gelu"));
        let ln = |w: &str| crate::nn::layer_norm(s, &format!("{w}.weight"), &format!("{w}.bias"), eps);
        let lin = |w: &str| Linear::load(s, &format!("{w}.weight"), Some(&format!("{w}.bias")));
        let opt_vec = |w: &str| if has(s, w) { crate::linear::vector(s, w).ok() } else { None };
        let embed = PatchEmbed::load(s, &format!("{e}patch_embeddings.projection.weight"), &format!("{e}patch_embeddings.projection.bias"), patch)?;
        let class_token = opt_vec(&format!("{e}cls_token"));
        let dist_token = opt_vec(&format!("{e}distillation_token"));
        let reg_tokens = opt_vec(&format!("{e}register_tokens")).unwrap_or_default();
        let registers = reg_tokens.len() / hidden.max(1);
        let pos = opt_vec(&format!("{e}position_embeddings"));
        let mut blocks = Vec::new();
        let mut rel_tables = Vec::new();
        let layers_prefix = format!("{p}encoder.layer");
        while has(s, &format!("{layers_prefix}.{}.attention.attention.query.weight", blocks.len())) {
            let b = format!("{layers_prefix}.{}", blocks.len());
            let a = format!("{b}.attention.attention");
            let qkv = vit_core::fuse_qkv(s, [&format!("{a}.query.weight"), &format!("{a}.key.weight"), &format!("{a}.value.weight")], [&format!("{a}.query.bias"), &format!("{a}.key.bias"), &format!("{a}.value.bias")])?;
            let dino = matches!(arch, Arch::Dinov2 | Arch::Dinov2Registers);
            let (n1, n2) = if dino { (format!("{b}.norm1"), format!("{b}.norm2")) } else { (format!("{b}.layernorm_before"), format!("{b}.layernorm_after")) };
            let ffn = if dino {
                if has(s, &format!("{b}.mlp.weights_in.weight")) {
                    Ffn::Glu { gate: lin(&format!("{b}.mlp.weights_in"))?, up: None, down: lin(&format!("{b}.mlp.weights_out"))?, act: Activation::Silu }
                } else if has(s, &format!("{b}.mlp.gate_proj.weight")) {
                    Ffn::Glu { gate: lin(&format!("{b}.mlp.gate_proj"))?, up: Some(lin(&format!("{b}.mlp.up_proj"))?), down: lin(&format!("{b}.mlp.down_proj"))?, act: Activation::Silu }
                } else {
                    Ffn::Mlp { fc1: lin(&format!("{b}.mlp.fc1"))?, fc2: lin(&format!("{b}.mlp.fc2"))?, act }
                }
            } else {
                Ffn::Mlp { fc1: lin(&format!("{b}.intermediate.dense"))?, fc2: lin(&format!("{b}.output.dense"))?, act }
            };
            let (ls1, ls2) = if dino { (opt_vec(&format!("{b}.layer_scale1.lambda1")), opt_vec(&format!("{b}.layer_scale2.lambda1"))) } else { (opt_vec(&format!("{b}.lambda_1")), opt_vec(&format!("{b}.lambda_2"))) };
            if let Some(t) = opt_vec(&format!("{a}.relative_position_bias.relative_position_bias_table")) {
                rel_tables.push(t);
            }
            blocks.push(Block { norm1: ln(&n1)?, qkv, proj: lin(&format!("{b}.attention.output.dense"))?, norm2: ln(&n2)?, ffn, ls1, ls2, qk_norm: None });
            crate::stop::check()?;
        }
        if blocks.is_empty() {
            bail!("No transformer layers ({layers_prefix}.0...) in the weights");
        }
        let shared = opt_vec(&format!("{p}encoder.relative_position_bias.relative_position_bias_table"));
        let shared_rel = shared.is_some();
        if let Some(t) = shared {
            rel_tables = vec![t];
        }
        let norm = if has(s, &format!("{p}layernorm.weight")) { Some(ln(&format!("{p}layernorm"))?) } else { None };
        let fc_norm = if has(s, &format!("{p}pooler.layernorm.weight")) { Some(ln(&format!("{p}pooler.layernorm"))?) } else { None };
        let pooler = if has(s, &format!("{p}pooler.dense.weight")) { Some(lin(&format!("{p}pooler.dense"))?) } else { None };
        let head = if has(s, "classifier.weight") {
            Some(Head { main: lin("classifier")?, dist: None })
        } else if has(s, "cls_classifier.weight") {
            Some(Head { main: lin("cls_classifier")?, dist: Some(lin("distillation_classifier")?) })
        } else {
            None
        };
        let prefix = class_token.is_some() as usize + dist_token.is_some() as usize + registers;
        let pos_prefix = (class_token.is_some() as usize + dist_token.is_some() as usize).min(prefix);
        let image = int(config, "image_size").unwrap_or(224);
        let pool = match (arch, &head) {
            (Arch::Beit, _) if fc_norm.is_some() => Pool::Mean,
            (Arch::Dinov2 | Arch::Dinov2Registers, Some(h)) if h.main.cols == 2 * hidden => Pool::ClassAndMean,
            _ => Pool::Class,
        };
        let resample = if arch == Arch::Dinov2Registers { Resample::BicubicAntialias } else { Resample::Bicubic };
        let mut grid = (image / patch, image / patch);
        if let Some(p) = &pos {
            let rows = p.len() / hidden.max(1);
            if let Some(side) = perfect_square(rows.saturating_sub(pos_prefix)) {
                grid = (side, side);
            }
        }
        let labels = head.as_ref().map(|h| labels_from(config, h.main.rows)).unwrap_or_default();
        let prep = std::fs::read_to_string(folder.join("preprocessor_config.json")).ok().and_then(|t| Json::parse(&t).ok()).map(|j| Prep::from_transformers(&j)).unwrap_or_default();
        Ok(Vit {
            folder,
            arch,
            hidden,
            heads,
            patch,
            grid,
            prefix,
            has_class: class_token.is_some(),
            registers,
            pool,
            labels,
            prep,
            embed,
            class_token,
            dist_token,
            reg_tokens,
            pos,
            pos_prefix,
            resample,
            blocks,
            rel_tables,
            shared_rel,
            norm,
            fc_norm,
            pooler,
            head,
            pre_norm: None,
            norm_pool_only: false,
            map: None,
            projection: None,
            backbone: None,
        })
    }

    /// timm's key layout: `patch_embed.proj`, `cls_token`, `reg_token`, `dist_token`, `pos_embed`,
    /// `blocks.N.{norm1,attn.qkv,attn.proj,ls1.gamma,norm2,mlp.fc1|fc2|w12|w3,ls2.gamma}`,
    /// `norm`, `fc_norm`, `head`, `head_dist`.
    fn timm(s: &dyn Source, folder: PathBuf, config: &Json, name: &str) -> Result<Vit> {
        let p = if has(s, "patch_embed.proj.weight") { "" } else if has(s, "model.patch_embed.proj.weight") { "model." } else { bail!("No patch_embed.proj.weight in the timm weights") };
        let w = |k: &str| format!("{p}{k}");
        let info = s.info(&w("patch_embed.proj.weight"))?;
        let patch = info.shape.last().copied().unwrap_or(16) as usize;
        let hidden = info.shape.first().copied().unwrap_or(768) as usize;
        let args = config.get("model_args").cloned().unwrap_or_default();
        let _ = name;
        let heads = int(&args, "num_heads").unwrap_or_else(|| heads_from_weights(s, &w("blocks.0.attn.q_norm.weight"), hidden));
        let eps = 1e-6;
        let ln = |k: &str| crate::nn::layer_norm(s, &w(&format!("{k}.weight")), &w(&format!("{k}.bias")), eps);
        let lin = |k: &str| Linear::load(s, &w(&format!("{k}.weight")), Some(&w(&format!("{k}.bias"))));
        let opt_vec = |k: &str| if has(s, &w(k)) { crate::linear::vector(s, &w(k)).ok() } else { None };
        let embed = PatchEmbed::load(s, &w("patch_embed.proj.weight"), &w("patch_embed.proj.bias"), patch)?;
        let class_token = opt_vec("cls_token");
        let dist_token = opt_vec("dist_token");
        let reg_tokens = opt_vec("reg_token").unwrap_or_default();
        let registers = reg_tokens.len() / hidden.max(1);
        let pos = opt_vec("pos_embed");
        let mut blocks = Vec::new();
        while has(s, &w(&format!("blocks.{}.attn.qkv.weight", blocks.len()))) {
            let b = format!("blocks.{}", blocks.len());
            let act = if config.get("quick_gelu").and_then(Json::as_bool).unwrap_or(false) || args.get("act_layer").and_then(Json::as_str) == Some("quick_gelu") { Activation::QuickGelu } else { Activation::Gelu };
            let ffn = if has(s, &w(&format!("{b}.mlp.w12.weight"))) {
                Ffn::Glu { gate: lin(&format!("{b}.mlp.w12"))?, up: None, down: lin(&format!("{b}.mlp.w3"))?, act: Activation::Silu }
            } else {
                Ffn::Mlp { fc1: lin(&format!("{b}.mlp.fc1"))?, fc2: lin(&format!("{b}.mlp.fc2"))?, act }
            };
            let qk_norm = if has(s, &w(&format!("{b}.attn.q_norm.weight"))) { Some((ln(&format!("{b}.attn.q_norm"))?, ln(&format!("{b}.attn.k_norm"))?)) } else { None };
            blocks.push(Block {
                norm1: ln(&format!("{b}.norm1"))?,
                qkv: lin(&format!("{b}.attn.qkv"))?,
                proj: lin(&format!("{b}.attn.proj"))?,
                norm2: ln(&format!("{b}.norm2"))?,
                ffn,
                ls1: opt_vec(&format!("{b}.ls1.gamma")),
                ls2: opt_vec(&format!("{b}.ls2.gamma")),
                qk_norm,
            });
            crate::stop::check()?;
        }
        if blocks.is_empty() {
            bail!("No transformer blocks (blocks.0...) in the timm weights");
        }
        let norm = if has(s, &w("norm.weight")) { Some(ln("norm")?) } else { None };
        let fc_norm = if has(s, &w("fc_norm.weight")) { Some(ln("fc_norm")?) } else { None };
        let head = if has(s, &w("head.weight")) { Some(Head { main: lin("head")?, dist: if has(s, &w("head_dist.weight")) { Some(lin("head_dist")?) } else { None } }) } else { None };
        let prefix = class_token.is_some() as usize + dist_token.is_some() as usize + registers;
        let map = if has(s, &w("attn_pool.latent")) { Some(crate::vit_clip::timm_map(s, p, hidden, heads)?) } else { None };
        let pre_norm = if has(s, &w("norm_pre.weight")) { Some(ln("norm_pre")?) } else { None };
        let global = config.get("global_pool").and_then(Json::as_str).or_else(|| args.get("global_pool").and_then(Json::as_str)).unwrap_or(if map.is_some() { "map" } else if fc_norm.is_some() || class_token.is_none() { "avg" } else { "token" });
        let pool = match global {
            "map" if map.is_some() => Pool::Map,
            "avg" => Pool::Mean,
            _ => Pool::Class,
        };
        // Which prefix tokens have rows in the position table.
        let rows = pos.as_ref().map_or(0, |p| p.len() / hidden.max(1));
        let pos_prefix = [prefix, 0, 1].into_iter().find(|&k| k <= prefix && rows >= k && perfect_square(rows - k).is_some()).unwrap_or(0);
        let side = perfect_square(rows.saturating_sub(pos_prefix)).unwrap_or(14);
        let pcfg = config.get("pretrained_cfg").cloned().unwrap_or_else(|| config.clone());
        let n_labels = head.as_ref().map_or(0, |h| h.main.rows);
        let labels = labels_from(if config.get("label_names").is_some() { config } else { &pcfg }, n_labels);
        Ok(Vit {
            folder,
            arch: Arch::Timm,
            hidden,
            heads,
            patch,
            grid: (side, side),
            prefix,
            has_class: class_token.is_some(),
            registers,
            pool,
            labels,
            prep: Prep::from_timm(&pcfg),
            embed,
            class_token,
            dist_token,
            reg_tokens,
            pos,
            pos_prefix,
            resample: Resample::BicubicAntialias,
            blocks,
            rel_tables: Vec::new(),
            shared_rel: false,
            norm,
            fc_norm,
            pooler: None,
            head,
            pre_norm,
            norm_pool_only: false,
            map,
            projection: None,
            backbone: None,
        })
    }

    pub fn layers(&self) -> usize {
        if let Some(b) = &self.backbone {
            return b.blocks;
        }
        self.blocks.len()
    }

    /// Whether layer `l` can be left out: its output has the shape of its input.
    pub fn can_skip(&self, l: usize) -> bool {
        match self.backbone.as_ref().map(|b| &b.net) {
            Some(crate::bb::Net::Conv(c)) => c.keeps_shape(l),
            _ => true,
        }
    }

    /// The patch embeddings alone (before positions): (grid rows, grid columns, `grid × hidden`).
    pub fn embed_patches(&self, pixels: &[f32], height: usize, width: usize) -> Result<(usize, usize, Vec<f32>)> {
        if let Some(b) = &self.backbone {
            let m = b.stem(pixels, height, width)?;
            return Ok((m.h, m.w, m.data));
        }
        self.embed.forward(pixels, height, width)
    }

    /// Prepare a picture as the model's processor does.
    pub fn prepare(&self, image: &Image) -> Pixels {
        self.prep.apply(image)
    }

    /// BEiT's bias for a `gh × gw` grid: `heads × n × n` with `n = gh·gw + 1` (class token first).
    pub(crate) fn relative_bias(&self, table: &[f32], gh: usize, gw: usize) -> Vec<f32> {
        let heads = self.heads;
        let (oh, ow) = (2 * self.grid.0 - 1, 2 * self.grid.1 - 1);
        let (nh, nw) = (2 * gh - 1, 2 * gw - 1);
        let sub = oh * ow;
        // The table's grid part is resized bilinearly (as a grid of (2h-1) × (2w-1); square when trained).
        let grid = vit_core::resize_grid(&table[..sub * heads], ow, oh, heads, nh, nw, Resample::Bilinear);
        let mut t = grid;
        t.extend_from_slice(&table[sub * heads..(sub + 3) * heads]);
        let new_sub = nh * nw;
        let area = gh * gw;
        let n = area + 1;
        let mut bias = vec![0f32; heads * n * n];
        for i in 0..n {
            for j in 0..n {
                let idx = match (i, j) {
                    (0, 0) => new_sub + 2,
                    (0, _) => new_sub,
                    (_, 0) => new_sub + 1,
                    _ => {
                        let (yi, xi) = ((i - 1) / gw, (i - 1) % gw);
                        let (yj, xj) = ((j - 1) / gw, (j - 1) % gw);
                        let dy = yi + gh - 1 - yj;
                        let dx = xi + gw - 1 - xj;
                        dy * (2 * gw - 1) + dx
                    }
                };
                for h in 0..heads {
                    bias[(h * n + i) * n + j] = t[idx * heads + h];
                }
            }
        }
        bias
    }

    /// Run the model on a prepared `3 × height × width` tensor, reporting every layer.
    pub fn forward(&self, pixels: &[f32], height: usize, width: usize, focus: Focus, mut on_layer: impl FnMut(&Layer)) -> Result<Output> {
        if let Some(b) = &self.backbone {
            return b.forward(pixels, height, width, focus, &mut on_layer);
        }
        let d = self.hidden;
        let (gh, gw, patches) = self.embed.forward(pixels, height, width)?;
        let np = gh * gw;
        let n = self.prefix + np;
        if n > 20_000 {
            bail!("The picture makes {np} patches, too many to attend over");
        }
        // Tokens: class, distillation, registers, patches.
        let mut h = Vec::with_capacity(n * d);
        let mut front: Vec<&[f32]> = Vec::new();
        if let Some(c) = &self.class_token {
            front.push(c);
        }
        if let Some(c) = &self.dist_token {
            front.push(c);
        }
        // Registers come after the position-embedded prefix tokens.
        let pos_tokens = front.len().min(self.pos_prefix);
        for t in &front {
            h.extend_from_slice(&t[..d]);
        }
        let mut patch_h = patches;
        if let Some(pos) = &self.pos {
            let (oh, ow) = self.grid;
            if pos.len() < (self.pos_prefix + oh * ow) * d {
                bail!("The position table is smaller than its patch grid");
            }
            for (i, v) in h[..pos_tokens * d].iter_mut().enumerate() {
                *v += pos[i];
            }
            let table = vit_core::resize_grid(&pos[self.pos_prefix * d..(self.pos_prefix + oh * ow) * d], oh, ow, d, gh, gw, self.resample);
            crate::nn::add(&mut patch_h, &table);
        }
        h.extend_from_slice(&self.reg_tokens[..self.registers * d]);
        h.extend_from_slice(&patch_h);
        if let Some(pre) = &self.pre_norm {
            pre.apply(&mut h, d);
        }
        let biases: Vec<Vec<f32>> = if self.arch == Arch::Beit && !self.rel_tables.is_empty() {
            if self.prefix != 1 {
                bail!("BEiT with relative positions expects exactly one class token");
            }
            self.rel_tables.iter().map(|t| self.relative_bias(t, gh, gw)).collect()
        } else {
            Vec::new()
        };
        let q = match focus {
            Focus::Patch(r, c) => self.prefix + r.min(gh - 1) * gw + c.min(gw - 1),
            Focus::Class => 0,
        };
        let layers = self.blocks.len();
        for (l, block) in self.blocks.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(l) {
                continue;
            }
            let started = std::time::Instant::now();
            let bias = if biases.is_empty() { None } else if self.shared_rel { Some(biases[0].as_slice()) } else { biases.get(l).map(Vec::as_slice) };
            let att = block.forward(&mut h, n, d, self.heads, bias, &[q]);
            crate::inner::layer(l, &mut h, d);
            let mut heads = vec![0f32; self.heads * np];
            let mut to_prefix = vec![0f32; self.heads];
            for hd in 0..self.heads {
                let row = &att.rows[hd * n..(hd + 1) * n];
                to_prefix[hd] = row[..self.prefix].iter().sum();
                let total: f32 = row[self.prefix..].iter().sum::<f32>().max(1e-12);
                for (o, v) in heads[hd * np..(hd + 1) * np].iter_mut().zip(&row[self.prefix..]) {
                    *o = v / total;
                }
            }
            let norms = crate::nn::row_norms(&h[self.prefix * d..], d);
            on_layer(&Layer { layer: l, layers, heads, to_prefix, norms, seconds: started.elapsed().as_secs_f64() });
        }
        let mut class = h[..d].to_vec();
        match &self.norm {
            Some(norm) if self.norm_pool_only => norm.apply(&mut class, d),
            Some(norm) => {
                norm.apply(&mut h, d);
                class = h[..d].to_vec();
            }
            None => {}
        }
        let mean: Vec<f32> = (0..d).map(|i| (self.prefix..n).map(|t| h[t * d + i]).sum::<f32>() / np as f32).collect();
        let mut pool_attn = Vec::new();
        let features = match self.pool {
            Pool::Map => match &self.map {
                Some(m) => {
                    let (mut x, a) = m.forward(&h, n, d);
                    pool_attn = a[self.prefix..].to_vec();
                    if let Some(f) = &self.fc_norm {
                        f.apply(&mut x, d);
                    }
                    x
                }
                None => class.clone(),
            },
            Pool::Class => class.clone(),
            Pool::Mean => {
                let mut m = mean.clone();
                if let Some(f) = &self.fc_norm {
                    f.apply(&mut m, d);
                }
                m
            }
            Pool::ClassAndMean => [class.clone(), mean.clone()].concat(),
        };
        let pooled = match (&self.pooler, self.pool) {
            (Some(p), _) => p.forward(&class, 1).into_iter().map(f32::tanh).collect(),
            // timm's distilled models pool the class and distillation tokens together.
            (None, Pool::Class) if self.arch == Arch::Timm && self.dist_token.is_some() => (0..d).map(|i| (h[i] + h[d + i]) / 2.0).collect(),
            (None, Pool::Mean | Pool::Map) => features.clone(),
            _ => class.clone(),
        };
        let logits = match &self.head {
            Some(head) => {
                let main_in = if self.dist_token.is_some() && head.dist.is_some() { &h[..d] } else { &features[..] };
                let mut y = head.main.forward(main_in, 1);
                if let Some(dist) = &head.dist {
                    let z = dist.forward(&h[d..2 * d], 1);
                    for (a, b) in y.iter_mut().zip(z) {
                        *a = (*a + b) / 2.0;
                    }
                }
                y
            }
            None => Vec::new(),
        };
        let embeds = match &self.projection {
            Some(p) => p.forward(&pooled, 1),
            None => pooled.clone(),
        };
        Ok(Output { grid_h: gh, grid_w: gw, tokens: n, hidden: h, pooled, features, logits, embeds, pool_attn })
    }

    /// Prepare and run a picture.
    pub fn classify(&self, image: &Image, focus: Focus, on_layer: impl FnMut(&Layer)) -> Result<(Pixels, Output)> {
        let px = self.prepare(image);
        let out = self.forward(&px.values, px.height, px.width, focus, on_layer)?;
        Ok((px, out))
    }

    /// A short description for the interface.
    pub fn describe(&self) -> String {
        if let Some(b) = &self.backbone {
            let what = if self.labels.is_empty() { "encoder".to_string() } else { format!("{} labels", self.labels.len()) };
            return format!("{} ({} blocks, {}, {what})", self.arch.name(), b.blocks, b.describe());
        }
        let mut extra = Vec::new();
        if self.dist_token.is_some() {
            extra.push("distillation token".to_string());
        }
        if self.registers > 0 {
            extra.push(format!("{} registers", self.registers));
        }
        if !self.rel_tables.is_empty() {
            extra.push("relative position bias".into());
        }
        let what = if self.head.is_some() { format!("{} labels", self.labels.len()) } else { "encoder".into() };
        format!("{} ({} layers, {} heads, {} px patches, {what}{}{})", self.arch.name(), self.layers(), self.heads, self.patch, if extra.is_empty() { "" } else { ", " }, extra.join(", "))
    }
}

impl Vit {
    /// A Vit that runs a hierarchical backbone (`bb`); the transformer fields stay empty.
    pub(crate) fn with_backbone(folder: PathBuf, arch: Arch, backbone: crate::bb::Backbone, labels: Vec<String>, prep: Prep, heads: usize) -> Vit {
        let hidden = backbone.stem_width;
        Vit {
            folder,
            arch,
            hidden,
            heads,
            patch: 4,
            grid: (56, 56),
            prefix: 0,
            has_class: false,
            registers: 0,
            pool: Pool::Mean,
            labels,
            prep,
            embed: PatchEmbed { proj: Linear::from_f32(1, 3, vec![0.0; 3]), patch: 1, channels: 3 },
            class_token: None,
            dist_token: None,
            reg_tokens: Vec::new(),
            pos: None,
            pos_prefix: 0,
            resample: Resample::Bicubic,
            blocks: Vec::new(),
            rel_tables: Vec::new(),
            shared_rel: false,
            norm: None,
            fc_norm: None,
            pooler: None,
            head: None,
            pre_norm: None,
            norm_pool_only: false,
            map: None,
            projection: None,
            backbone: Some(Box::new(backbone)),
        }
    }
}

/// timm's head count when the config does not give it, from the weights: the query norm's
/// width is the head size; otherwise timm's 64-wide heads, except the widths whose models use
/// 16 heads of another size (huge 1280, so400m 1152, giant 1408, gigantic 1664).
pub(crate) fn heads_from_weights(s: &dyn Source, q_norm: &str, hidden: usize) -> usize {
    if let Ok(info) = s.info(q_norm) {
        let hd = info.shape.first().copied().unwrap_or(0) as usize;
        if hd > 0 && hidden.is_multiple_of(hd) {
            return hidden / hd;
        }
    }
    match hidden {
        1152 | 1280 | 1408 | 1664 => 16,
        _ => (hidden / 64).max(1),
    }
}

/// Open a model.
pub fn open(path: &Path) -> Result<Vit> {
    Vit::open(path)
}
