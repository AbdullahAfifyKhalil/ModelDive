//! The Qwen2.5-VL vision encoder (its "ViT"), run so that what it looks at can be watched.
//!
//! A picture is resized to multiples of 28 pixels and cut into 14 × 14 patches (each patch seen
//! twice over, as two frames of a still "video"). Patches go through 32 pre-norm transformer
//! layers with RMSNorm, SwiGLU feed-forward and 2-D rotary positions (half of each head's angles
//! follow the patch's row, half its column). Most layers only attend inside windows of 8 × 8
//! patches (112 pixels); layers 7, 15, 23 and 31 see the whole picture. Finally a merger turns each
//! 2 × 2 block of patches into one embedding for the language model.
//!
//! `encode_live` reports every layer: where a chosen patch looked (or how much attention each
//! patch received on average), and how large each patch's features are, both in picture order so
//! they can be laid over the picture as heat.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::image::Image;
use crate::linear::Linear;
use crate::nn::{self, Keep, Mask};
use crate::ops::{Activation, Norm, NormKind};
use crate::vit_core::{Block, Ffn};

/// A loaded vision encoder.
pub struct Vision {
    pub folder: PathBuf,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub patch: usize,
    pub temporal_patch: usize,
    pub merge: usize,
    pub window: usize,
    pub out_hidden: usize,
    /// Layers that attend over the whole picture (the rest attend inside windows).
    pub full_attention: Vec<usize>,
    patch_embed: Linear,
    blocks: Vec<Block>,
    merger_norm: Norm,
    merger_up: Linear,
    merger_down: Linear,
    /// Rotary frequencies for one axis (a quarter of each head's dimensions).
    inv_freq: Vec<f64>,
    /// Qwen2-VL blocks (every layer attends over the whole picture).
    pub qwen2: bool,
}

/// How a picture is prepared, as Qwen2.5-VL's image processor does it.
#[derive(Debug, Clone)]
pub struct Preprocess {
    /// The picture is resized so its area lies between these (in pixels), sides multiples of 28.
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Default for Preprocess {
    /// The processor's normalisation, with at most 1280 merged tokens (1280 × 28 × 28 pixels),
    /// the limit Qwen recommends for most uses (its processor's own default allows 16384).
    fn default() -> Self {
        Preprocess { min_pixels: 56 * 56, max_pixels: 1280 * 28 * 28, mean: [0.481_454_66, 0.457_827_5, 0.408_210_73], std: [0.268_629_54, 0.261_302_6, 0.275_777_1] }
    }
}

/// A picture ready for the encoder.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// Size after resizing, in pixels.
    pub width: usize,
    pub height: usize,
    /// Patches down and across.
    pub grid_h: usize,
    pub grid_w: usize,
    /// One row per patch, in the processor's order (2 × 2 blocks of patches together), each
    /// channel × frame × 14 × 14 values.
    pub patches: Vec<f32>,
}

/// Which attention to report per layer.
#[derive(Debug, Clone, Copy)]
pub enum Focus {
    /// Where the patch at (row, column) of the patch grid looked.
    Patch(usize, usize),
    /// How much attention each patch received, averaged over all patches.
    Average,
}

/// The inside of one layer.
#[derive(Debug, Clone)]
pub struct Layer {
    pub layer: usize,
    pub layers: usize,
    /// Whether this layer saw the whole picture (otherwise only its window).
    pub full_attention: bool,
    /// One value per patch, row by row over the patch grid (`grid_h × grid_w`), averaged over heads.
    pub attention: Vec<f32>,
    /// Size of each patch's features after this layer, in the same order.
    pub norms: Vec<f32>,
    pub seconds: f64,
}

/// The encoder's result.
#[derive(Debug, Clone)]
pub struct Encoding {
    pub grid_h: usize,
    pub grid_w: usize,
    pub width: usize,
    pub height: usize,
    /// One embedding per 2 × 2 block of patches, row by row over the merged grid
    /// (`grid_h / 2 × grid_w / 2` rows of `out_hidden` values) — what the language model reads.
    pub merged: Vec<f32>,
    pub out_hidden: usize,
}

fn int(c: &Json, key: &str) -> Option<usize> {
    c.get(key).and_then(Json::as_i64).map(|v| v as usize)
}

/// Round half to even, as Python's `round`.
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// Qwen2-VL's `smart_resize`: sides that are multiples of `factor`, area within the limits,
/// shape as close to the original as that allows. Returns (height, width).
pub fn smart_resize(height: usize, width: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let mut h_bar = round_even(h / f) * f;
    let mut w_bar = round_even(w / f) * f;
    if h_bar * w_bar > max_pixels as f64 {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = f.max((h / beta / f).floor() * f);
        w_bar = f.max((w / beta / f).floor() * f);
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    (h_bar as usize, w_bar as usize)
}

impl Vision {
    /// Open a Qwen2.5-VL vision tower: a folder with a vision `config.json` and its safetensors
    /// (tensor names `patch_embed.*`, `blocks.N.*`, `merger.*`, optionally under `visual.`).
    pub fn open(path: &Path) -> Result<Vision> {
        let source = modeldive_core::open(path)?;
        let config = source.config();
        Vision::load(source.as_ref(), &config)
    }

    /// The tower of a Qwen2-VL / Qwen2.5-VL model (or a tower alone) from its weights. Qwen2-VL
    /// blocks (LayerNorm, `mlp.fc1/fc2`, every layer over the whole picture) and Qwen2.5-VL blocks
    /// (RMSNorm, SwiGLU, window attention) are told apart by their weight names.
    pub fn load(s: &dyn Source, config: &Json) -> Result<Vision> {
        let folder = s.folder();
        // A whole model keeps the vision settings under vision_config.
        let c = config.get("vision_config").cloned().unwrap_or(config.clone());
        let prefix = ["model.visual.", "visual.", ""].into_iter().find(|p| s.info(&format!("{p}patch_embed.proj.weight")).is_ok()).ok_or_else(|| modeldive_core::Error::new("This is not a Qwen2-VL / Qwen2.5-VL vision encoder (no patch_embed.proj.weight)"))?;
        let qwen2 = s.info(&format!("{prefix}blocks.0.mlp.fc1.weight")).is_ok();
        // Qwen2-VL: embed_dim is the tower's width and hidden_size what the merger gives out.
        let hidden = if qwen2 { int(&c, "embed_dim").unwrap_or(1280) } else { int(&c, "hidden_size").unwrap_or(1280) };
        let out_hidden = if qwen2 { int(&c, "hidden_size").unwrap_or(1536) } else { int(&c, "out_hidden_size").unwrap_or(2048) };
        let heads = int(&c, "num_heads").unwrap_or(16);
        let mut depth = 0;
        while s.info(&format!("{prefix}blocks.{depth}.attn.qkv.weight")).is_ok() {
            depth += 1;
        }
        if depth == 0 {
            bail!("The vision encoder has no blocks ({prefix}blocks.0...)");
        }
        let activation = Activation::from_name(c.get("hidden_act").and_then(Json::as_str).unwrap_or(if qwen2 { "quick_gelu" } else { "silu" }));
        let norm = |name: &str| -> Result<Norm> {
            if qwen2 {
                crate::nn::layer_norm(s, &format!("{name}.weight"), &format!("{name}.bias"), 1e-6)
            } else {
                Ok(Norm { kind: NormKind::Rms, weight: Some(crate::linear::vector(s, &format!("{name}.weight"))?), bias: None, offset: false, eps: 1e-6 })
            }
        };
        let lin = |name: &str| Linear::load(s, &format!("{name}.weight"), Some(&format!("{name}.bias")));
        let mut blocks = Vec::with_capacity(depth);
        for l in 0..depth {
            crate::stop::check()?;
            let b = format!("{prefix}blocks.{l}");
            let ffn = if qwen2 {
                Ffn::Mlp { fc1: lin(&format!("{b}.mlp.fc1"))?, fc2: lin(&format!("{b}.mlp.fc2"))?, act: activation }
            } else {
                Ffn::Glu { gate: lin(&format!("{b}.mlp.gate_proj"))?, up: Some(lin(&format!("{b}.mlp.up_proj"))?), down: lin(&format!("{b}.mlp.down_proj"))?, act: activation }
            };
            blocks.push(Block { norm1: norm(&format!("{b}.norm1"))?, qkv: lin(&format!("{b}.attn.qkv"))?, proj: lin(&format!("{b}.attn.proj"))?, norm2: norm(&format!("{b}.norm2"))?, ffn, ls1: None, ls2: None, qk_norm: None });
        }
        let head_dim = hidden / heads.max(1);
        // Axial rotary positions: frequencies over a quarter of the head (theta 10000).
        let axis = head_dim / 2;
        let inv_freq = (0..axis / 2).map(|i| 1.0 / 10000f64.powf(2.0 * i as f64 / axis as f64)).collect();
        let full_attention = if qwen2 {
            (0..depth).collect()
        } else {
            c.get("fullatt_block_indexes").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|i| i as usize).collect()).unwrap_or_else(|| vec![7, 15, 23, 31])
        };
        Ok(Vision {
            folder,
            hidden,
            heads,
            head_dim,
            patch: int(&c, "patch_size").or_else(|| int(&c, "spatial_patch_size")).unwrap_or(14),
            temporal_patch: int(&c, "temporal_patch_size").unwrap_or(2),
            merge: int(&c, "spatial_merge_size").unwrap_or(2),
            window: int(&c, "window_size").unwrap_or(112),
            out_hidden,
            full_attention,
            patch_embed: Linear::load(s, &format!("{prefix}patch_embed.proj.weight"), None)?,
            blocks,
            merger_norm: norm(&format!("{prefix}merger.ln_q"))?,
            merger_up: lin(&format!("{prefix}merger.mlp.0"))?,
            merger_down: lin(&format!("{prefix}merger.mlp.2"))?,
            inv_freq,
            qwen2,
        })
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    /// Resize, normalise and cut a picture into patches, as the Qwen2.5-VL image processor does.
    pub fn prepare(&self, image: &Image, options: &Preprocess) -> Result<Prepared> {
        let factor = self.patch * self.merge;
        if image.width == 0 || image.height == 0 {
            bail!("The picture is empty");
        }
        let (height, width) = smart_resize(image.height, image.width, factor, options.min_pixels, options.max_pixels);
        let resized = image.resize(width, height);
        let (grid_h, grid_w) = (height / self.patch, width / self.patch);
        let (p, t, m) = (self.patch, self.temporal_patch, self.merge);
        let row = 3 * t * p * p;
        let mut patches = vec![0f32; grid_h * grid_w * row];
        let mut k = 0;
        // Order: 2 × 2 blocks row by row, the patches of each block row by row; each patch's
        // values channel by channel, frame by frame (the same picture), then pixel rows.
        for bh in 0..grid_h / m {
            for bw in 0..grid_w / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let (py, px) = ((bh * m + mh) * p, (bw * m + mw) * p);
                        let out = &mut patches[k * row..(k + 1) * row];
                        let mut i = 0;
                        for c in 0..3 {
                            for _frame in 0..t {
                                for y in 0..p {
                                    for x in 0..p {
                                        let v = resized.rgb[((py + y) * width + px + x) * 3 + c] / 255.0;
                                        out[i] = (v - options.mean[c]) / options.std[c];
                                        i += 1;
                                    }
                                }
                            }
                        }
                        k += 1;
                    }
                }
            }
        }
        Ok(Prepared { width, height, grid_h, grid_w, patches })
    }

    /// Windows of merged blocks: the order blocks are processed in (window by window, row by row
    /// inside each) and the length of each window in patches.
    fn windows(&self, grid_h: usize, grid_w: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
        let (mh, mw) = (grid_h / self.merge, grid_w / self.merge);
        // Qwen2-VL has no windows: one window over the whole picture keeps the processor's order.
        let size = if self.qwen2 { mh.max(mw).max(1) } else { (self.window / self.merge / self.patch).max(1) };
        let unit = self.merge * self.merge;
        let mut order = Vec::with_capacity(mh * mw);
        let mut spans = Vec::new();
        let mut start = 0;
        for wy in 0..mh.div_ceil(size) {
            for wx in 0..mw.div_ceil(size) {
                let before = order.len();
                for y in wy * size..((wy + 1) * size).min(mh) {
                    for x in wx * size..((wx + 1) * size).min(mw) {
                        order.push(y * mw + x);
                    }
                }
                let len = (order.len() - before) * unit;
                if len > 0 {
                    spans.push((start, len));
                    start += len;
                }
            }
        }
        (order, spans)
    }

    /// Rotate queries or keys (`n × heads × head_dim`) by each patch's row and column angles.
    fn rotate(&self, x: &mut [f32], rows: &[usize], cols: &[usize]) {
        let (hd, quarter) = (self.head_dim, self.inv_freq.len());
        let half = hd / 2;
        for (t, (&r, &c)) in rows.iter().zip(cols).enumerate() {
            // Angles for the first half of the head: rows' frequencies, then columns'.
            let angles: Vec<(f32, f32)> = (0..half)
                .map(|i| {
                    let a = if i < quarter { r as f64 * self.inv_freq[i] } else { c as f64 * self.inv_freq[i - quarter] };
                    (a.cos() as f32, a.sin() as f32)
                })
                .collect();
            for h in 0..self.heads {
                let v = &mut x[(t * self.heads + h) * hd..(t * self.heads + h + 1) * hd];
                for (i, &(cos, sin)) in angles.iter().enumerate() {
                    let (a, b) = (v[i], v[i + half]);
                    v[i] = a * cos - b * sin;
                    v[i + half] = b * cos + a * sin;
                }
            }
        }
    }

    /// The patch embeddings of a prepared picture (`patches × hidden`), in the prepared order:
    /// block by block of `merge × merge` patches, each block row by row.
    pub fn embed_patches(&self, prepared: &Prepared) -> Vec<f32> {
        let n = prepared.grid_h * prepared.grid_w;
        if prepared.patches.len() != n * self.patch_embed.cols {
            return Vec::new();
        }
        self.patch_embed.forward(&prepared.patches, n)
    }

    /// Run the encoder over a prepared picture, calling `on_layer` after every layer.
    pub fn encode_prepared(&self, prepared: &Prepared, focus: Focus, mut on_layer: impl FnMut(&Layer)) -> Result<Encoding> {
        let (gh, gw) = (prepared.grid_h, prepared.grid_w);
        let n = gh * gw;
        let d = self.hidden;
        let m = self.merge;
        let unit = m * m;
        if prepared.patches.len() != n * self.patch_embed.cols {
            bail!("The prepared picture does not fit this encoder's patches");
        }
        let (order, spans) = self.windows(gh, gw);
        // Sequence position -> (row, column) on the patch grid, after reordering into windows.
        let mut rows = Vec::with_capacity(n);
        let mut cols = Vec::with_capacity(n);
        let mut raster = Vec::with_capacity(n);
        for &u in &order {
            let (bh, bw) = (u / (gw / m), u % (gw / m));
            for k in 0..unit {
                let (r, c) = (bh * m + k / m, bw * m + k % m);
                rows.push(r);
                cols.push(c);
                raster.push(r * gw + c);
            }
        }
        // Patch embedding (a 3-D convolution whose stride equals its kernel: one product per patch),
        // then the blocks reordered window by window.
        let embedded = self.patch_embed.forward(&prepared.patches, n);
        let mut h = vec![0f32; n * d];
        for (i, &u) in order.iter().enumerate() {
            h[i * unit * d..(i + 1) * unit * d].copy_from_slice(&embedded[u * unit * d..(u + 1) * unit * d]);
        }
        let focus_row = match focus {
            Focus::Patch(r, c) => raster.iter().position(|&p| p == r.min(gh - 1) * gw + c.min(gw - 1)),
            Focus::Average => None,
        };
        let scale = (self.head_dim as f32).powf(-0.5);
        let layers = self.blocks.len();
        for (l, block) in self.blocks.iter().enumerate() {
            crate::stop::check()?;
            let started = std::time::Instant::now();
            let (mut q, mut k, v) = block.project(&h, n, d);
            self.rotate(&mut q, &rows, &cols);
            self.rotate(&mut k, &rows, &cols);
            let full = self.full_attention.contains(&l);
            let mask = if full { Mask::Full } else { Mask::Spans(&spans) };
            let focus_rows = focus_row.map(|r| [r]);
            let keep = match &focus_rows {
                Some(r) => Keep::Rows(r),
                None => Keep::Mean,
            };
            let (mixed, probs) = nn::attention(&q, n, &k, &v, n, self.heads, self.head_dim, scale, mask, keep);
            block.finish(&mut h, &mixed, n, d);
            // Back into picture order, heads averaged.
            let mut attention = vec![0f32; n];
            for head in 0..self.heads {
                for (i, &p) in probs[head * n..(head + 1) * n].iter().enumerate() {
                    attention[raster[i]] += p / self.heads as f32;
                }
            }
            let mut norms = vec![0f32; n];
            for (i, value) in nn::row_norms(&h, d).into_iter().enumerate() {
                norms[raster[i]] = value;
            }
            on_layer(&Layer { layer: l, layers, full_attention: full, attention, norms, seconds: started.elapsed().as_secs_f64() });
        }
        // The merger: normalise, put each 2 × 2 block's four patches side by side, two layers.
        let mut x = h;
        self.merger_norm.apply(&mut x, d);
        let blocks = n / unit;
        let mut mid = self.merger_up.forward(&x, blocks);
        mid.iter_mut().for_each(|v| *v = Activation::Gelu.apply(*v));
        let out = self.merger_down.forward(&mid, blocks);
        // Undo the window order.
        let o = self.out_hidden;
        let mut merged = vec![0f32; blocks * o];
        for (i, &u) in order.iter().enumerate() {
            merged[u * o..(u + 1) * o].copy_from_slice(&out[i * o..(i + 1) * o]);
        }
        Ok(Encoding { grid_h: gh, grid_w: gw, width: prepared.width, height: prepared.height, merged, out_hidden: o })
    }

    /// Prepare and encode a picture, reporting every layer.
    pub fn encode_live(&self, image: &Image, focus: Focus, on_layer: impl FnMut(&Layer)) -> Result<Encoding> {
        let prepared = self.prepare(image, &Preprocess::default())?;
        self.encode_prepared(&prepared, focus, on_layer)
    }
}

/// Open a vision encoder.
pub fn open(path: &Path) -> Result<Vision> {
    Vision::open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resizes_like_the_processor() {
        // Values from transformers' smart_resize.
        assert_eq!(smart_resize(337, 640, 28, 3136, 1003520), (336, 644));
        assert_eq!(smart_resize(2160, 4096, 28, 3136, 1003520), (700, 1372));
        assert_eq!(smart_resize(20, 30, 28, 3136, 1003520), (56, 84));
    }
}
