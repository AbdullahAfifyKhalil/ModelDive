//! The image towers of contrastive models as `Vit`s, so the See view's patches, attention and
//! pooling work on them unchanged:
//!
//! - transformers CLIP (`vision_model.*`): patch convolution without bias, class token,
//!   `pre_layrnorm`, blocks, `post_layernorm` on the class token only, `visual_projection`;
//! - transformers SigLIP: patch convolution with bias, no class token, `post_layernorm` on every
//!   token, then the attention-pooling head (`head.probe`, `head.attention`, `head.mlp`);
//! - open_clip (`visual.*`): `conv1`, `class_embedding`, `ln_pre`, `transformer.resblocks.N`
//!   with packed `in_proj_weight`, `ln_post`, `proj` (stored transposed);
//! - timm's `attn_pool` (the same MAP head in `vit_*_siglip`).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::ops::{Activation, Norm};
use crate::vit::{Arch, Pool, Vit};
use crate::vit_core::{self, Block, Ffn, MapHead, PatchEmbed, Resample};
use crate::vit_prep::{Prep, Resize};

fn has(s: &dyn Source, name: &str) -> bool {
    s.info(name).is_ok()
}

fn int(c: &Json, k: &str) -> Option<usize> {
    c.get(k).and_then(Json::as_i64).filter(|&v| v >= 0).map(|v| v as usize)
}

fn vector(s: &dyn Source, name: &str) -> Result<Vec<f32>> {
    crate::linear::vector(s, name)
}

/// A matrix stored `inputs × outputs` (open_clip's `proj`, `text_projection`) as a Linear.
pub(crate) fn transposed(s: &dyn Source, name: &str) -> Result<Linear> {
    let info = s.info(name)?;
    let (r, c) = info.matrix_shape();
    let (r, c) = (r as usize, c as usize);
    let v = vector(s, name)?;
    if v.len() != r * c {
        bail!("{name} has an unexpected size");
    }
    let mut t = vec![0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            t[j * r + i] = v[i * c + j];
        }
    }
    Ok(Linear::from_f32(c, r, t))
}

/// Rows `[from, from + len)` of a packed projection (`in_proj_weight`) with their bias.
pub(crate) fn rows_of(s: &dyn Source, weight: &str, bias: &str, from: usize, len: usize) -> Result<Linear> {
    let info = s.info(weight)?;
    let (r, c) = info.matrix_shape();
    let (r, c) = (r as usize, c as usize);
    if from + len > r {
        bail!("{weight} is smaller than expected");
    }
    let w = vector(s, weight)?;
    let b = if has(s, bias) { Some(vector(s, bias)?[from..from + len].to_vec()) } else { None };
    Ok(Linear::from_f32(len, c, w[from * c..(from + len) * c].to_vec()).with_bias(b))
}

/// The HF CLIP / SigLIP encoder layer names, shared by the image and text towers.
pub(crate) fn hf_blocks(s: &dyn Source, prefix: &str, eps: f32, act: Activation) -> Result<Vec<Block>> {
    let ln = |w: &str| crate::nn::layer_norm(s, &format!("{w}.weight"), &format!("{w}.bias"), eps);
    let lin = |w: &str| Linear::load(s, &format!("{w}.weight"), Some(&format!("{w}.bias")));
    let mut blocks = Vec::new();
    while has(s, &format!("{prefix}encoder.layers.{}.self_attn.q_proj.weight", blocks.len())) {
        let b = format!("{prefix}encoder.layers.{}", blocks.len());
        let a = format!("{b}.self_attn");
        let qkv = vit_core::fuse_qkv(s, [&format!("{a}.q_proj.weight"), &format!("{a}.k_proj.weight"), &format!("{a}.v_proj.weight")], [&format!("{a}.q_proj.bias"), &format!("{a}.k_proj.bias"), &format!("{a}.v_proj.bias")])?;
        blocks.push(Block {
            norm1: ln(&format!("{b}.layer_norm1"))?,
            qkv,
            proj: lin(&format!("{a}.out_proj"))?,
            norm2: ln(&format!("{b}.layer_norm2"))?,
            ffn: Ffn::Mlp { fc1: lin(&format!("{b}.mlp.fc1"))?, fc2: lin(&format!("{b}.mlp.fc2"))?, act },
            ls1: None,
            ls2: None,
            qk_norm: None,
        });
        crate::stop::check()?;
    }
    if blocks.is_empty() {
        bail!("No encoder layers ({prefix}encoder.layers.0...) in the weights");
    }
    Ok(blocks)
}

/// open_clip's residual blocks (`transformer.resblocks.N`).
pub(crate) fn open_clip_blocks(s: &dyn Source, prefix: &str, act: Activation) -> Result<Vec<Block>> {
    let ln = |w: &str| crate::nn::layer_norm(s, &format!("{w}.weight"), &format!("{w}.bias"), 1e-5);
    let lin = |w: &str| Linear::load(s, &format!("{w}.weight"), Some(&format!("{w}.bias")));
    let opt = |w: &str| if has(s, w) { vector(s, w).ok() } else { None };
    let mut blocks = Vec::new();
    while has(s, &format!("{prefix}transformer.resblocks.{}.attn.in_proj_weight", blocks.len())) {
        let b = format!("{prefix}transformer.resblocks.{}", blocks.len());
        blocks.push(Block {
            norm1: ln(&format!("{b}.ln_1"))?,
            qkv: Linear::load(s, &format!("{b}.attn.in_proj_weight"), Some(&format!("{b}.attn.in_proj_bias")))?,
            proj: lin(&format!("{b}.attn.out_proj"))?,
            norm2: ln(&format!("{b}.ln_2"))?,
            ffn: Ffn::Mlp { fc1: lin(&format!("{b}.mlp.c_fc"))?, fc2: lin(&format!("{b}.mlp.c_proj"))?, act },
            ls1: opt(&format!("{b}.ls_1.gamma")),
            ls2: opt(&format!("{b}.ls_2.gamma")),
            qk_norm: None,
        });
        crate::stop::check()?;
    }
    if blocks.is_empty() {
        bail!("No residual blocks ({prefix}transformer.resblocks.0...) in the weights");
    }
    Ok(blocks)
}

fn read_json(path: &Path) -> Json {
    std::fs::read_to_string(path).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

/// CLIP's and SigLIP's processors when the file leaves settings out.
pub(crate) fn hf_prep(folder: &Path, siglip: bool, image: usize) -> Prep {
    let p = read_json(&folder.join("preprocessor_config.json"));
    let mut prep = Prep::from_transformers(&p);
    let given = |k: &str| p.get(k).is_some();
    if siglip {
        if !given("size") {
            prep.resize = Resize::Exact(image, image);
        }
        if !given("resample") {
            prep.filter = crate::image::Filter::Bicubic;
        }
    } else {
        // CLIP reads a bare number as the shorter side (default_to_square=False).
        if let Some(n) = p.get("size").and_then(Json::as_i64) {
            prep.resize = Resize::Shortest(n.max(1) as usize);
        }
        if !given("size") {
            prep.resize = Resize::Shortest(image);
        }
        if !given("do_center_crop") && prep.crop.is_none() {
            prep.crop = Some((image, image));
        }
        if !given("resample") {
            prep.filter = crate::image::Filter::Bicubic;
        }
        if !given("image_mean") {
            prep.mean = OPENAI_MEAN;
            prep.std = OPENAI_STD;
        }
    }
    prep
}

pub const OPENAI_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const OPENAI_STD: [f32; 3] = [0.268_629_5, 0.261_302_6, 0.275_777_1];

/// transformers' CLIP or SigLIP image tower under `prefix` (`vision_model.`), with the
/// projection when there is one.
pub fn hf_vision(s: &dyn Source, folder: PathBuf, vc: &Json, prefix: &str, siglip: bool, projection: Option<&str>) -> Result<Vit> {
    let e = format!("{prefix}embeddings.");
    let pw = format!("{e}patch_embedding.weight");
    let info = s.info(&pw).map_err(|_| modeldive_core::Error::new(format!("No patch embedding ({pw}) in the weights")))?;
    let patch = info.shape.last().copied().unwrap_or(16) as usize;
    let hidden = info.shape.first().copied().unwrap_or(768) as usize;
    let heads = int(vc, "num_attention_heads").unwrap_or((hidden / 64).max(1)).max(1);
    let eps = vc.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(if siglip { 1e-6 } else { 1e-5 }) as f32;
    let act = Activation::from_name(vc.get("hidden_act").and_then(Json::as_str).unwrap_or(if siglip { "gelu_pytorch_tanh" } else { "quick_gelu" }));
    let ln = |w: &str| crate::nn::layer_norm(s, &format!("{w}.weight"), &format!("{w}.bias"), eps);
    let embed = PatchEmbed::load(s, &pw, &format!("{e}patch_embedding.bias"), patch)?;
    let class_token = if has(s, &format!("{e}class_embedding")) { Some(vector(s, &format!("{e}class_embedding"))?) } else { None };
    let pos = vector(s, &format!("{e}position_embedding.weight"))?;
    let blocks = hf_blocks(s, prefix, eps, act)?;
    let pre_norm = if has(s, &format!("{prefix}pre_layrnorm.weight")) { Some(ln(&format!("{prefix}pre_layrnorm"))?) } else { None };
    let norm = if has(s, &format!("{prefix}post_layernorm.weight")) { Some(ln(&format!("{prefix}post_layernorm"))?) } else { None };
    let map = if siglip && has(s, &format!("{prefix}head.probe")) {
        let h = format!("{prefix}head.");
        let w = format!("{h}attention.in_proj_weight");
        let b = format!("{h}attention.in_proj_bias");
        Some(MapHead {
            probe: vector(s, &format!("{h}probe"))?,
            q: rows_of(s, &w, &b, 0, hidden)?,
            kv: rows_of(s, &w, &b, hidden, 2 * hidden)?,
            out: Linear::load(s, &format!("{h}attention.out_proj.weight"), Some(&format!("{h}attention.out_proj.bias")))?,
            norm: ln(&format!("{h}layernorm"))?,
            ffn: Ffn::Mlp { fc1: Linear::load(s, &format!("{h}mlp.fc1.weight"), Some(&format!("{h}mlp.fc1.bias")))?, fc2: Linear::load(s, &format!("{h}mlp.fc2.weight"), Some(&format!("{h}mlp.fc2.bias")))?, act },
            heads,
        })
    } else {
        None
    };
    let pos_prefix = class_token.is_some() as usize;
    let rows = pos.len() / hidden.max(1);
    let side = perfect_square(rows.saturating_sub(pos_prefix)).unwrap_or(int(vc, "image_size").unwrap_or(224) / patch.max(1));
    let image = int(vc, "image_size").unwrap_or(side * patch);
    let projection = match projection {
        Some(p) if has(s, p) => Some(Linear::load(s, p, None)?),
        _ => None,
    };
    let pool = if map.is_some() { Pool::Map } else { Pool::Class };
    Ok(assemble(folder, if siglip { Arch::Siglip } else { Arch::Clip }, hidden, heads, patch, side, embed, class_token, Some(pos), pos_prefix, blocks, pre_norm, norm, !siglip, map, pool, projection, hf_prep_from(s, siglip, image)))
}

fn hf_prep_from(s: &dyn Source, siglip: bool, image: usize) -> Prep {
    hf_prep(&s.folder(), siglip, image)
}

/// open_clip's `visual.*` tower.
pub fn open_clip_visual(s: &dyn Source, folder: PathBuf, cfg: &Json) -> Result<Vit> {
    let mc = cfg.get("model_cfg").cloned().unwrap_or_default();
    let vc = mc.get("vision_cfg").cloned().unwrap_or_default();
    if vc.get("timm_model_name").is_some() || !has(s, "visual.conv1.weight") {
        bail!("This open_clip model uses a timm image tower, which ModelDive does not read in open_clip form yet");
    }
    let info = s.info("visual.conv1.weight")?;
    let patch = info.shape.last().copied().unwrap_or(16) as usize;
    let hidden = info.shape.first().copied().unwrap_or(768) as usize;
    let head_width = int(&vc, "head_width").unwrap_or(64).max(1);
    let heads = (hidden / head_width).max(1);
    let act = if mc.get("quick_gelu").and_then(Json::as_bool).unwrap_or(false) { Activation::QuickGelu } else { Activation::Gelu };
    let ln = |w: &str| crate::nn::layer_norm(s, &format!("{w}.weight"), &format!("{w}.bias"), 1e-5);
    let embed = PatchEmbed::load(s, "visual.conv1.weight", "visual.conv1.bias", patch)?;
    let class_token = Some(vector(s, "visual.class_embedding")?);
    let pos = vector(s, "visual.positional_embedding")?;
    let blocks = open_clip_blocks(s, "visual.", act)?;
    let rows = pos.len() / hidden.max(1);
    let side = perfect_square(rows.saturating_sub(1)).unwrap_or(14);
    let image = match vc.get("image_size") {
        Some(Json::Array(a)) => a.first().and_then(Json::as_i64).unwrap_or(224) as usize,
        Some(v) => v.as_i64().unwrap_or(224) as usize,
        None => side * patch,
    };
    let pc = cfg.get("preprocess_cfg").cloned().unwrap_or_default();
    let three = |k: &str, d: [f32; 3]| -> [f32; 3] {
        match pc.get(k).and_then(Json::as_array) {
            Some(a) if a.len() == 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(d[i] as f64) as f32),
            _ => d,
        }
    };
    let prep = Prep {
        resize: if pc.get("resize_mode").and_then(Json::as_str) == Some("squash") { Resize::Exact(image, image) } else { Resize::Shortest(image) },
        filter: crate::image::Filter::from_name(pc.get("interpolation").and_then(Json::as_str).unwrap_or("bicubic")),
        crop: Some((image, image)),
        crop_rounds: true,
        rescale: Some(1.0 / 255.0),
        mean: three("mean", OPENAI_MEAN),
        std: three("std", OPENAI_STD),
        normalize: true,
        source: "open_clip_config.json",
    };
    let projection = if has(s, "visual.proj") { Some(transposed(s, "visual.proj")?) } else { None };
    let pre = Some(ln("visual.ln_pre")?);
    let post = Some(ln("visual.ln_post")?);
    Ok(assemble(folder, Arch::Clip, hidden, heads, patch, side, embed, class_token, Some(pos), 1, blocks, pre, post, false, None, Pool::Class, projection, prep))
}

/// timm's `attn_pool` (AttentionPoolLatent) as a MAP head.
pub fn timm_map(s: &dyn Source, p: &str, hidden: usize, heads: usize) -> Result<MapHead> {
    let w = |k: &str| format!("{p}attn_pool.{k}");
    let lin = |k: &str| Linear::load(s, &w(&format!("{k}.weight")), Some(&w(&format!("{k}.bias"))));
    if has(s, &w("q_norm.weight")) {
        bail!("This timm attention pool normalises queries and keys, which is not supported yet");
    }
    let _ = hidden;
    Ok(MapHead {
        probe: vector(s, &w("latent"))?,
        q: lin("q")?,
        kv: lin("kv")?,
        out: lin("proj")?,
        norm: crate::nn::layer_norm(s, &w("norm.weight"), &w("norm.bias"), 1e-6)?,
        ffn: Ffn::Mlp { fc1: lin("mlp.fc1")?, fc2: lin("mlp.fc2")?, act: Activation::Gelu },
        heads,
    })
}

fn perfect_square(n: usize) -> Option<usize> {
    let r = (n as f64).sqrt().round() as usize;
    (r * r == n && r > 0).then_some(r)
}

#[allow(clippy::too_many_arguments)]
fn assemble(folder: PathBuf, arch: Arch, hidden: usize, heads: usize, patch: usize, side: usize, embed: PatchEmbed, class_token: Option<Vec<f32>>, pos: Option<Vec<f32>>, pos_prefix: usize, blocks: Vec<Block>, pre_norm: Option<Norm>, norm: Option<Norm>, norm_pool_only: bool, map: Option<MapHead>, pool: Pool, projection: Option<Linear>, prep: Prep) -> Vit {
    Vit {
        folder,
        arch,
        hidden,
        heads,
        patch,
        grid: (side, side),
        prefix: class_token.is_some() as usize,
        has_class: class_token.is_some(),
        registers: 0,
        pool,
        labels: Vec::new(),
        prep,
        embed,
        class_token,
        dist_token: None,
        reg_tokens: Vec::new(),
        pos,
        pos_prefix,
        resample: Resample::Bicubic,
        blocks,
        rel_tables: Vec::new(),
        shared_rel: false,
        norm,
        fc_norm: None,
        pooler: None,
        head: None,
        pre_norm,
        norm_pool_only,
        map,
        projection,
        backbone: None,
    }
}

/// A repo with only the image tower (`CLIPVisionModel[WithProjection]`, `SiglipVisionModel`).
pub fn vision_alone(s: &dyn Source, folder: &Path, config: &Json) -> Option<Result<Vit>> {
    let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
    let siglip = match mt {
        "clip_vision_model" => false,
        "siglip_vision_model" => true,
        _ => return None,
    };
    let prefix = if has(s, "vision_model.embeddings.patch_embedding.weight") { "vision_model." } else { "" };
    Some(hf_vision(s, folder.to_path_buf(), config, prefix, siglip, Some("visual_projection.weight")))
}
