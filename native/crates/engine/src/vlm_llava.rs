//! LLaVA (llava-hf `LlavaForConditionalGeneration`, the original LLaVA-1.5 layout) and
//! LLaVA-NeXT (`LlavaNextForConditionalGeneration`, "anyres" tiles): a CLIP or SigLIP tower read
//! at `vision_feature_layer` (the tower is cut after that layer, without its final norm, as
//! transformers' `hidden_states[layer]`), `vision_feature_select_strategy` ("default" drops the
//! class token, "full" keeps it), and the two-layer GELU `multi_modal_projector`.
//!
//! Processor (transformers' `LlavaImageProcessorPil` / `LlavaNextImageProcessorPil` on 8-bit
//! pictures): optional pad to a square with the mean colour, CLIP resize + centre crop. NeXT:
//! the grid pinpoint that keeps most of the picture (`select_best_resolution`), the picture
//! resized into it and padded with black to the pinpoint, cut into crop-size tiles row by row,
//! after a base tile (the picture squeezed to one tile). Features: the base tile's, then the tiles'
//! patch grid joined into one map, the padding rows / columns removed (`unpad_image`), and
//! `image_newline` after every row.
//!
//! The original layout (`mm_projector.0/2`, `mm_vision_tower` naming a separate CLIP folder)
//! tokenizes the text around each `<image>` on its own (LLaVA's `tokenizer_image_token`).
//! LLaVA-OneVision is refused (SigLIP anyres-max with feature downsampling is not built).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::image::Image;
use crate::linear::Linear;
use crate::ops::Activation;
use crate::vit::{Focus, Vit};
use crate::vit_prep::Prep;

pub struct Llava {
    pub tower: Vit,
    /// Keep the class token ("full") or drop it ("default").
    pub full: bool,
    pub fc1: Linear,
    pub fc2: Linear,
    pub act: Activation,
    pub prep: Prep,
    /// Pad to a square with this colour (8-bit levels) before resizing.
    pub pad: Option<[f32; 3]>,
    /// The tile side (crop size).
    pub tile: usize,
    /// LLaVA-NeXT: grid pinpoints (height, width) and the newline row.
    pub pinpoints: Vec<(usize, usize)>,
    pub newline: Option<Vec<f32>>,
    /// The original LLaVA layout: no `<image>` token in the vocabulary.
    pub original: bool,
    pub hidden: usize,
}

/// One picture laid out.
pub struct Laid {
    pub tiles: Vec<Image>,
    /// Tile grid of a NeXT picture (0 × 0 for a single tile).
    pub rows: usize,
    pub cols: usize,
    pub tokens: usize,
}

fn read(folder: &Path, f: &str) -> Json {
    std::fs::read_to_string(folder.join(f)).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
}

pub fn supports(config: &Json) -> bool {
    match config.get("model_type").and_then(Json::as_str) {
        Some("llava" | "llava_next") => true,
        Some("llava_llama" | "llava_mistral" | "llava_qwen") => config.get("mm_projector_type").is_some(),
        _ => false,
    }
}

/// Where the original layout's CLIP tower lives: the named folder beside the model, or the
/// Hugging Face cache.
fn tower_folder(model: &Path, name: &str) -> Option<PathBuf> {
    let base = name.rsplit('/').next().unwrap_or(name);
    for p in [model.join(name), model.join(base), model.parent().map(|p| p.join(base)).unwrap_or_default()] {
        if p.join("config.json").is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HF_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface"));
    let snaps = home.join("hub").join(format!("models--{}", name.replace('/', "--"))).join("snapshots");
    std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| p.join("config.json").is_file())
}

fn linear(s: &dyn Source, names: &[&str]) -> Result<Linear> {
    for n in names {
        if s.info(&format!("{n}.weight")).is_ok() {
            let b = format!("{n}.bias");
            return Linear::load(s, &format!("{n}.weight"), s.info(&b).is_ok().then_some(b.as_str()));
        }
    }
    bail!("No projector weights ({}) in the model", names.join(" / "))
}

/// The layer to read: `hidden_states[layer]` with `layers + 1` entries (negative from the end).
fn kept_layers(layer: i64, layers: usize) -> Result<usize> {
    let k = if layer < 0 { layers as i64 + 1 + layer } else { layer };
    if k < 0 || k as usize > layers {
        bail!("vision_feature_layer {layer} is outside a {layers}-layer tower");
    }
    Ok(k as usize)
}

impl Llava {
    pub fn load(s: &dyn Source, config: &Json) -> Result<Llava> {
        let folder = s.folder();
        let mt = config.get("model_type").and_then(Json::as_str).unwrap_or("");
        let original = config.get("mm_projector_type").is_some();
        let pp;
        let (tower, layer, full, fc1, fc2, act, newline, pinpoints);
        if original {
            let kind = config.get("mm_projector_type").and_then(Json::as_str).unwrap_or("");
            if kind != "mlp2x_gelu" {
                bail!("This LLaVA uses a {kind} projector; ModelDive runs the original mlp2x_gelu projector");
            }
            if config.get("image_aspect_ratio").and_then(Json::as_str).is_some_and(|a| a.starts_with("anyres")) {
                bail!("This is an original-layout LLaVA-NeXT (anyres); ModelDive runs LLaVA-NeXT in the llava-hf layout");
            }
            let name = config.get("mm_vision_tower").and_then(Json::as_str).unwrap_or("openai/clip-vit-large-patch14-336");
            let tf = tower_folder(&folder, name).ok_or_else(|| modeldive_core::Error::new(format!("The CLIP tower {name} this LLaVA names was not found beside the model or in the Hugging Face cache")))?;
            let ts = crate::gguf::open(&tf)?;
            let tc = ts.config();
            let prefix = if ts.info("vision_model.embeddings.patch_embedding.weight").is_ok() { "vision_model." } else { "" };
            let siglip = tc.get("model_type").and_then(Json::as_str).is_some_and(|m| m.contains("siglip"));
            tower = crate::vit_clip::hf_vision(ts.as_ref(), tf.clone(), &tc, prefix, siglip, None)?;
            pp = read(&tf, "preprocessor_config.json");
            layer = config.get("mm_vision_select_layer").and_then(Json::as_i64).unwrap_or(-2);
            full = config.get("mm_vision_select_feature").and_then(Json::as_str) == Some("cls_patch");
            fc1 = linear(s, &["model.mm_projector.0"])?;
            fc2 = linear(s, &["model.mm_projector.2"])?;
            act = Activation::Gelu;
            newline = None;
            pinpoints = Vec::new();
        } else {
            let vc = config.get("vision_config").cloned().unwrap_or_default();
            let vt = vc.get("model_type").and_then(Json::as_str).unwrap_or("clip_vision_model");
            if !(vt.contains("clip") || vt.contains("siglip")) {
                bail!("This LLaVA uses a {vt} vision tower; ModelDive runs CLIP and SigLIP towers");
            }
            let prefix = ["model.vision_tower.vision_model.", "vision_tower.vision_model.", "model.vision_tower.", "vision_tower."].into_iter().find(|p| s.info(&format!("{p}embeddings.patch_embedding.weight")).is_ok()).ok_or_else(|| modeldive_core::Error::new("No vision tower (vision_tower.vision_model...) in the weights"))?;
            tower = crate::vit_clip::hf_vision(s, folder.clone(), &vc, prefix, vt.contains("siglip"), None)?;
            pp = read(&folder, "preprocessor_config.json");
            layer = match config.get("vision_feature_layer") {
                None => -2,
                Some(Json::Array(_)) => bail!("This LLaVA joins several vision layers (a list vision_feature_layer), which is not supported yet"),
                Some(v) => v.as_i64().unwrap_or(-2),
            };
            full = config.get("vision_feature_select_strategy").and_then(Json::as_str) == Some("full");
            fc1 = linear(s, &["model.multi_modal_projector.linear_1", "multi_modal_projector.linear_1"])?;
            fc2 = linear(s, &["model.multi_modal_projector.linear_2", "multi_modal_projector.linear_2"])?;
            act = Activation::from_name(config.get("projector_hidden_act").and_then(Json::as_str).unwrap_or("gelu"));
            if mt == "llava_next" {
                let nl = ["model.image_newline", "image_newline"].into_iter().find(|n| s.info(n).is_ok()).ok_or_else(|| modeldive_core::Error::new("No image_newline in the weights"))?;
                newline = Some(crate::linear::vector(s, nl)?);
                let list = pp.get("image_grid_pinpoints").or_else(|| config.get("image_grid_pinpoints")).and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
                pinpoints = list.iter().filter_map(|p| p.as_array()).filter_map(|p| Some((p.first()?.as_i64()? as usize, p.get(1)?.as_i64()? as usize))).collect();
                if pinpoints.is_empty() {
                    bail!("This LLaVA-NeXT has no image_grid_pinpoints");
                }
                if full {
                    bail!("LLaVA-NeXT with the \"full\" feature strategy is not supported");
                }
            } else {
                newline = None;
                pinpoints = Vec::new();
            }
        }
        let mut tower = tower;
        let k = kept_layers(layer, tower.blocks.len())?;
        tower.blocks.truncate(k);
        // hidden_states[k] is taken before any final norm.
        tower.norm = None;
        tower.map = None;
        tower.projection = None;
        let siglip = tower.arch == crate::vit::Arch::Siglip;
        let prep = crate::vit_clip::hf_prep(if original { &tower.folder } else { &folder }, siglip, tower.grid.0 * tower.patch);
        let tile = match prep.crop {
            Some((w, _)) => w,
            None => match prep.resize {
                crate::vit_prep::Resize::Exact(w, _) | crate::vit_prep::Resize::Shortest(w) => w,
                crate::vit_prep::Resize::None => tower.grid.0 * tower.patch,
            },
        };
        let pads = if original { config.get("image_aspect_ratio").and_then(Json::as_str) == Some("pad") } else { pp.get("do_pad").and_then(Json::as_bool).unwrap_or(false) && pinpoints.is_empty() };
        let pad = pads.then(|| prep.mean.map(|m| (m as f64 * 255.0).trunc() as f32));
        if fc1.cols != tower.hidden {
            bail!("The projector expects {} features, the tower gives {}", fc1.cols, tower.hidden);
        }
        let hidden = fc2.rows;
        Ok(Llava { tower, full, fc1, fc2, act, prep, pad, tile, pinpoints, newline, original, hidden })
    }

    /// Patches per side of one tile.
    fn side(&self) -> usize {
        self.tile / self.tower.patch.max(1)
    }

    /// Feature rows one tile gives.
    fn per_tile(&self) -> usize {
        self.side() * self.side() + if self.full { self.tower.prefix } else { 0 }
    }

    /// The tiles of a picture and how many image tokens it becomes.
    pub fn lay_out(&self, image: &Image) -> Laid {
        if self.pinpoints.is_empty() {
            let img = match self.pad {
                Some(c) => pad_square(image, c),
                None => image.clone(),
            };
            return Laid { tiles: vec![img], rows: 0, cols: 0, tokens: self.per_tile() };
        }
        let (h, w) = (image.height, image.width);
        let (bh, bw) = best_resolution((h, w), &self.pinpoints);
        let (nh, nw) = patch_output_size((h, w), (bh, bw));
        let resized = image.resize_with(nw, nh, self.prep.filter);
        let padded = paste_center(&resized, bw, bh);
        let t = self.tile;
        let mut tiles = vec![image.resize_with(t, t, self.prep.filter)];
        let (rows, cols) = (bh / t, bw / t);
        for r in 0..rows {
            for c in 0..cols {
                tiles.push(padded.crop((c * t) as i64, (r * t) as i64, t, t));
            }
        }
        let side = self.side();
        let (ch, cw) = unpadded((h, w), rows * side, cols * side);
        Laid { tiles, rows, cols, tokens: side * side + ch * cw + ch }
    }

    pub fn pixels(&self, tile: &Image) -> Vec<f32> {
        self.prep.apply(tile).values
    }

    /// Tower + selection + projector for one tile: `per_tile × hidden`.
    fn tile_features(&self, pixels: &[f32]) -> Result<Vec<f32>> {
        let t = self.tile;
        let out = self.tower.forward(pixels, t, t, Focus::Class, |_| {})?;
        let d = self.tower.hidden;
        let skip = if self.full { 0 } else { self.tower.prefix };
        let rows = out.tokens - skip;
        let mut x = self.fc1.forward(&out.hidden[skip * d..out.tokens * d], rows);
        x.iter_mut().for_each(|v| *v = self.act.apply(*v));
        Ok(self.fc2.forward(&x, rows))
    }

    /// The image-token rows of one picture: its tiles' pixels, tile grid and original size.
    pub fn features(&self, pixels: &[Vec<f32>], rows: usize, cols: usize, size: (usize, usize)) -> Result<Vec<f32>> {
        let mut base = self.tile_features(&pixels[0])?;
        if self.pinpoints.is_empty() {
            return Ok(base);
        }
        let d = self.hidden;
        let side = self.side();
        let tiles: Vec<Vec<f32>> = pixels[1..].iter().map(|p| self.tile_features(p)).collect::<Result<_>>()?;
        if tiles.len() != rows * cols {
            bail!("{} tiles for a {rows} × {cols} grid", tiles.len());
        }
        let (fh, fw) = (rows * side, cols * side);
        let (ch, cw) = unpadded(size, fh, fw);
        let (top, left) = ((fh - ch) / 2, (fw - cw) / 2);
        let nl = self.newline.as_deref().unwrap_or(&[]);
        for y in top..top + ch {
            for x in left..left + cw {
                let tile = &tiles[(y / side) * cols + x / side];
                let r = (y % side) * side + x % side;
                base.extend_from_slice(&tile[r * d..(r + 1) * d]);
            }
            base.extend_from_slice(nl);
        }
        Ok(base)
    }
}

/// Pad to a square (the longer side) with a colour, the picture centred.
pub fn pad_square(image: &Image, color: [f32; 3]) -> Image {
    let (w, h) = (image.width, image.height);
    if w == h {
        return image.clone();
    }
    let m = w.max(h);
    let mut rgb: Vec<f32> = std::iter::repeat_n(color, m * m).flatten().collect();
    let (ox, oy) = if w > h { (0, (m - h) / 2) } else { ((m - w) / 2, 0) };
    for y in 0..h {
        let src = &image.rgb[y * w * 3..(y + 1) * w * 3];
        let at = ((y + oy) * m + ox) * 3;
        rgb[at..at + w * 3].copy_from_slice(src);
    }
    Image { width: m, height: m, rgb }
}

/// Black canvas `w × h` with the picture centred (`_pad_for_patching`).
fn paste_center(image: &Image, w: usize, h: usize) -> Image {
    let mut rgb = vec![0f32; w * h * 3];
    let (ox, oy) = ((w - image.width) / 2, (h - image.height) / 2);
    for y in 0..image.height {
        let at = ((y + oy) * w + ox) * 3;
        rgb[at..at + image.width * 3].copy_from_slice(&image.rgb[y * image.width * 3..(y + 1) * image.width * 3]);
    }
    Image { width: w, height: h, rgb }
}

/// transformers' `select_best_resolution` on (height, width) pairs.
pub fn best_resolution(size: (usize, usize), pins: &[(usize, usize)]) -> (usize, usize) {
    let (oh, ow) = (size.0 as f64, size.1 as f64);
    let (mut best, mut max_eff, mut min_waste) = (pins[0], 0f64, f64::INFINITY);
    for &(h, w) in pins {
        let scale = (w as f64 / ow).min(h as f64 / oh);
        let (dw, dh) = ((ow * scale) as i64 as f64, (oh * scale) as i64 as f64);
        let eff = (dw * dh).min(ow * oh);
        let waste = (w * h) as f64 - eff;
        if eff > max_eff || (eff == max_eff && waste < min_waste) {
            max_eff = eff;
            min_waste = waste;
            best = (h, w);
        }
    }
    best
}

/// `get_patch_output_size`: the picture's size inside the pinpoint, (height, width).
fn patch_output_size(size: (usize, usize), target: (usize, usize)) -> (usize, usize) {
    let (oh, ow) = (size.0 as f64, size.1 as f64);
    let (th, tw) = target;
    let (sw, sh) = (tw as f64 / ow, th as f64 / oh);
    if sw < sh {
        (((oh * sw).ceil() as usize).min(th), tw)
    } else {
        (th, ((ow * sh).ceil() as usize).min(tw))
    }
}

/// Python's `round(x, 7)` then `int`.
fn round7(x: f64) -> usize {
    ((x * 1e7).round() / 1e7) as usize
}

/// `unpad_image` on a feature map of `fh × fw` for a picture of `size` (height, width): the kept rows and columns.
pub(crate) fn unpadded(size: (usize, usize), fh: usize, fw: usize) -> (usize, usize) {
    let (oh, ow) = (size.0 as f64, size.1 as f64);
    if ow / oh > fw as f64 / fh as f64 {
        let nh = round7(oh * (fw as f64 / ow));
        let pad = (fh - nh.min(fh)) / 2;
        (fh - 2 * pad, fw)
    } else {
        let nw = round7(ow * (fh as f64 / oh));
        let pad = (fw - nw.min(fw)) / 2;
        (fh, fw - 2 * pad)
    }
}

/// The original LLaVA-1.5 conversation (Vicuna v1), for a folder that ships no chat template.
pub const ORIGINAL_TEMPLATE: &str = "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions. {% for message in messages %}{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}{% for item in message['content'] %}{% if item['type'] == 'image' %}<image>\n{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}{% endfor %}{% if message['role'] == 'user' %} {% else %}</s>{% endif %}{% endfor %}{% if add_generation_prompt %}ASSISTANT:{% endif %}";

/// Is this a LLaVA-OneVision config (refused with a reason)?
pub fn onevision(config: &Json) -> bool {
    config.get("model_type").and_then(Json::as_str) == Some("llava_onevision")
}
