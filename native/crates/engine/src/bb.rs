//! Hierarchical image backbones run natively: Swin and Swin-v2 (`bb_swin`), ConvNeXt,
//! ConvNeXt-V2 and ResNet (`bb_conv`), from transformers folders or timm checkpoints
//! (safetensors or PyTorch).
//!
//! They live inside a `vit::Vit` (field `backbone`) so every caller of the image runner — the
//! See view, `modeldive classify`, the image benchmark, the Tutorial's measured scenes — takes
//! them unchanged. Unlike a plain ViT their grid shrinks stage by stage; each block reports its
//! maps on its own grid and they are drawn on the first stage's grid (the stem's output, 4
//! pixels per cell for all three designs), nearest-neighbour.
//!
//! What a block reports: Swin — per head, where the chosen cell looks inside its window (or,
//! with no cell chosen, how much attention each cell receives from its window); convolutional
//! blocks — one map: how much the block changed each cell (the size of its residual branch), or
//! with a cell chosen, how alike each cell's features are to that cell's (cosine, ≥ 0).

use std::path::PathBuf;
use std::time::Instant;

use modeldive_core::{bail, Json, Result, Source};

use crate::sd_nn::Map;
use crate::vit::{Arch, Focus, Layer, Output, Vit};
use crate::vit_prep::Prep;

/// One block's report on its own stage grid.
pub struct Report {
    pub h: usize,
    pub w: usize,
    pub heads: usize,
    /// `heads × h·w`.
    pub maps: Vec<f32>,
    /// Size of each cell's features after the block (`h·w`).
    pub norms: Vec<f32>,
}

/// The network inside.
pub enum Net {
    Swin(crate::bb_swin::Swin),
    Conv(crate::bb_conv::ConvNet),
}

/// A hierarchical backbone and how many blocks it reports.
pub struct Backbone {
    pub net: Net,
    pub blocks: usize,
    /// Channels of the stem's output (the first stage's width).
    pub stem_width: usize,
    /// "transformers" or "timm".
    pub layout: &'static str,
    /// Blocks per stage, and each stage's width, for the description.
    pub depths: Vec<usize>,
    pub widths: Vec<usize>,
}

/// The cell the user chose, as a fraction of the picture (so it maps to every stage's grid).
pub type FocusAt = Option<(f32, f32)>;

/// The cell of a `h × w` grid at a fractional position.
pub fn cell(at: (f32, f32), h: usize, w: usize) -> usize {
    let y = ((at.0 * h as f32) as usize).min(h.saturating_sub(1));
    let x = ((at.1 * w as f32) as usize).min(w.saturating_sub(1));
    y * w + x
}

/// Per-cell length of a pixel-major map.
pub fn norms(data: &[f32], c: usize) -> Vec<f32> {
    crate::nn::row_norms(data, c)
}

/// Cosine similarity (clamped at zero) of every cell's features with one cell's.
pub fn likeness(data: &[f32], c: usize, at: usize) -> Vec<f32> {
    let q = &data[at * c..(at + 1) * c];
    let qn = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    data.chunks(c)
        .map(|r| {
            let n = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            (r.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / (n * qn)).max(0.0)
        })
        .collect()
}

/// Mean over the cells of a pixel-major map.
pub fn mean_cells(x: &Map) -> Vec<f32> {
    let p = x.pixels().max(1) as f32;
    let mut m = vec![0f32; x.c];
    for row in x.data.chunks(x.c) {
        for (a, b) in m.iter_mut().zip(row) {
            *a += b;
        }
    }
    m.iter_mut().for_each(|v| *v /= p);
    m
}

/// Nearest-neighbour resampling of `planes × sh·sw` onto `gh × gw`.
fn upsample(v: &[f32], planes: usize, sh: usize, sw: usize, gh: usize, gw: usize) -> Vec<f32> {
    let mut out = vec![0f32; planes * gh * gw];
    for p in 0..planes {
        for y in 0..gh {
            let sy = (y * sh / gh.max(1)).min(sh.saturating_sub(1));
            for x in 0..gw {
                let sx = (x * sw / gw.max(1)).min(sw.saturating_sub(1));
                out[(p * gh + y) * gw + x] = v.get((p * sh + sy) * sw + sx).copied().unwrap_or(0.0);
            }
        }
    }
    out
}

pub(crate) fn int(c: &Json, k: &str) -> Option<usize> {
    c.get(k).and_then(Json::as_i64).filter(|&v| v >= 0).map(|v| v as usize)
}

pub(crate) fn ints(c: &Json, k: &str) -> Option<Vec<usize>> {
    c.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v.max(0) as usize).collect())
}

pub(crate) fn has(s: &dyn Source, name: &str) -> bool {
    s.info(name).is_ok()
}

/// timm's architecture name when it is one of ours.
fn timm_name(config: &Json) -> Option<&str> {
    let a = config.get("architecture").and_then(Json::as_str)?;
    let ours = (a.starts_with("swin_") || a.starts_with("swinv2_")) && !a.starts_with("swinv2_cr")
        || a.starts_with("convnext_") || a.starts_with("convnextv2_")
        || matches!(a.split('.').next().unwrap_or(""), "resnet10t" | "resnet14t" | "resnet18" | "resnet26" | "resnet34" | "resnet50" | "resnet101" | "resnet152" | "resnet200");
    ours.then_some(a)
}

const MODEL_TYPES: [&str; 5] = ["swin", "swinv2", "convnext", "convnextv2", "resnet"];

/// Whether a config describes a backbone this module runs.
pub fn supports(config: &Json) -> bool {
    MODEL_TYPES.contains(&config.get("model_type").and_then(Json::as_str).unwrap_or("")) || timm_name(config).is_some()
}

/// Open a backbone, or None when the config is not one.
pub fn open(s: &dyn Source, folder: PathBuf, config: &Json) -> Option<Result<Vit>> {
    if !supports(config) {
        return None;
    }
    Some(load(s, folder, config))
}

fn load(s: &dyn Source, folder: PathBuf, config: &Json) -> Result<Vit> {
    let timm = timm_name(config).map(str::to_string);
    let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
    let (arch, net, labels_n) = match (timm.as_deref(), mt) {
        (Some(a), _) if a.starts_with("swin") => {
            let sw = crate::bb_swin::Swin::timm(s, config, a)?;
            (if sw.v2 { Arch::Swinv2 } else { Arch::Swin }, Net::Swin(sw), 0)
        }
        (Some(a), _) if a.starts_with("convnext") => {
            let c = crate::bb_conv::ConvNet::timm_convnext(s)?;
            (if c.grn { Arch::ConvNextV2 } else { Arch::ConvNext }, Net::Conv(c), 0)
        }
        (Some(_), _) => (Arch::ResNet, Net::Conv(crate::bb_conv::ConvNet::timm_resnet(s)?), 0),
        (None, "swin" | "swinv2") => {
            let sw = crate::bb_swin::Swin::hf(s, config, mt == "swinv2")?;
            (if sw.v2 { Arch::Swinv2 } else { Arch::Swin }, Net::Swin(sw), 0)
        }
        (None, "convnext" | "convnextv2") => {
            let c = crate::bb_conv::ConvNet::hf_convnext(s, config, mt)?;
            (if mt == "convnextv2" { Arch::ConvNextV2 } else { Arch::ConvNext }, Net::Conv(c), 0)
        }
        (None, _) => (Arch::ResNet, Net::Conv(crate::bb_conv::ConvNet::hf_resnet(s, config)?), 0),
    };
    let _ = labels_n;
    let (classes, heads, depths, widths, stem_width) = match &net {
        Net::Swin(sw) => (sw.classes(), sw.max_heads(), sw.depths(), sw.widths(), sw.embed_dim()),
        Net::Conv(c) => (c.classes(), 1, c.depths.clone(), c.widths.clone(), c.stem_width),
    };
    let blocks = depths.iter().sum();
    let labels = if classes > 0 { crate::vit::labels_from(config, classes) } else { Vec::new() };
    let prep = match &timm {
        Some(_) => Prep::from_timm(config.get("pretrained_cfg").unwrap_or(config)),
        None => {
            let p = std::fs::read(folder.join("preprocessor_config.json")).ok().and_then(|b| Json::parse(&String::from_utf8_lossy(&b)).ok());
            match p {
                Some(p) => Prep::from_transformers(&p),
                None => {
                    let side = int(config, "image_size").unwrap_or(224);
                    Prep { resize: crate::vit_prep::Resize::Exact(side, side), filter: crate::image::Filter::Bicubic, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225], ..Prep::default() }
                }
            }
        }
    };
    let backbone = Backbone { net, blocks, stem_width, layout: if timm.is_some() { "timm" } else { "transformers" }, depths, widths };
    Ok(Vit::with_backbone(folder, arch, backbone, labels, prep, heads))
}

impl Backbone {
    /// The stem's output as rows of `stem_width` values: (grid rows, grid columns, values).
    pub fn stem(&self, pixels: &[f32], height: usize, width: usize) -> Result<Map> {
        if pixels.len() < 3 * height * width || height == 0 || width == 0 {
            bail!("The pixel tensor does not hold a 3 × {height} × {width} picture");
        }
        match &self.net {
            Net::Swin(s) => s.stem(pixels, height, width),
            Net::Conv(c) => c.stem(pixels, height, width),
        }
    }

    /// Run a prepared `3 × height × width` tensor, reporting every block on the stem's grid.
    pub fn forward(&self, pixels: &[f32], height: usize, width: usize, focus: Focus, on_layer: &mut dyn FnMut(&Layer)) -> Result<Output> {
        let x = self.stem(pixels, height, width)?;
        let (gh, gw) = (x.h, x.w);
        let at: FocusAt = match focus {
            Focus::Patch(r, c) => Some(((r.min(gh - 1) as f32 + 0.5) / gh as f32, (c.min(gw - 1) as f32 + 0.5) / gw as f32)),
            Focus::Class => None,
        };
        let layers = self.blocks;
        let mut l = 0;
        let mut started = Instant::now();
        let mut report = |r: Report| {
            let np = gh * gw;
            let heads = upsample(&r.maps, r.heads, r.h, r.w, gh, gw);
            // Each head's map sums to one on screen, as a ViT head's attention row does.
            let mut heads = heads;
            for hd in heads.chunks_mut(np) {
                let total: f32 = hd.iter().sum::<f32>().max(1e-12);
                hd.iter_mut().for_each(|v| *v /= total);
            }
            let norms = upsample(&r.norms, 1, r.h, r.w, gh, gw);
            on_layer(&Layer { layer: l, layers, heads, to_prefix: vec![0.0; r.heads], norms, seconds: started.elapsed().as_secs_f64() });
            l += 1;
            started = Instant::now();
        };
        let (hidden, pooled, logits) = match &self.net {
            Net::Swin(s) => s.run(x, at, &mut report)?,
            Net::Conv(c) => c.run(x, at, &mut report)?,
        };
        Ok(Output { grid_h: gh, grid_w: gw, tokens: hidden.pixels(), hidden: hidden.data, pooled: pooled.clone(), features: pooled.clone(), logits, embeds: pooled, pool_attn: Vec::new() })
    }

    pub fn describe(&self) -> String {
        format!("{} stages {:?}, widths {:?}, {} layout", self.depths.len(), self.depths, self.widths, self.layout)
    }
}
