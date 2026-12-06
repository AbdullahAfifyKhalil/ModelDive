//! Qwen2-VL / Qwen2.5-VL: the processor (`smart_resize` to multiples of patch × merge with the
//! area between min and max pixels, bicubic on 8-bit pictures, 14-px patches seen as two frames,
//! 2 × 2 blocks together), the vision tower of `vision.rs` (both block styles) and the M-RoPE
//! positions the language model reads (`rope_index`, transformers' `get_rope_index`).
//!
//! Each `<|image_pad|>` in the prompt (inside `<|vision_start|>…<|vision_end|>`) becomes
//! `grid_h · grid_w / merge²` copies.

use modeldive_core::{Json, Result, Source};

use crate::image::Image;
use crate::vision::{Focus, Prepared, Preprocess, Vision};

pub struct QwenVl {
    pub tower: Vision,
    pub options: Preprocess,
}

/// A whole Qwen2-VL / Qwen2.5-VL (a vision tower saved alone also says `qwen2_5_vl`, without a
/// language model: that one is the See view's encoder, not a VLM).
pub fn supports(config: &Json) -> bool {
    matches!(config.get("model_type").and_then(Json::as_str), Some("qwen2_vl" | "qwen2_5_vl")) && (config.get("text_config").is_some() || config.get("vocab_size").is_some())
}

fn three(j: Option<&Json>, d: [f32; 3]) -> [f32; 3] {
    match j.and_then(Json::as_array) {
        Some(a) if a.len() == 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(d[i] as f64) as f32),
        _ => d,
    }
}

impl QwenVl {
    pub fn load(s: &dyn Source, config: &Json) -> Result<QwenVl> {
        let tower = Vision::load(s, config)?;
        let pp = std::fs::read_to_string(s.folder().join("preprocessor_config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default();
        let d = Preprocess::default();
        let n = |keys: &[&[&str]]| keys.iter().find_map(|k| pp.at(k).and_then(Json::as_i64)).map(|v| v.max(1) as usize);
        // The processor's own default allows 16384 merged tokens; transformers reads the file's values.
        let options = Preprocess {
            min_pixels: n(&[&["min_pixels"], &["size", "shortest_edge"]]).unwrap_or(56 * 56),
            max_pixels: n(&[&["max_pixels"], &["size", "longest_edge"]]).unwrap_or(28 * 28 * 1280),
            mean: three(pp.get("image_mean"), d.mean),
            std: three(pp.get("image_std"), d.std),
        };
        Ok(QwenVl { tower, options })
    }

    /// The prepared picture and the shown (resized) picture.
    pub fn prepare(&self, image: &Image) -> Result<(Prepared, Image)> {
        let p = self.tower.prepare(image, &self.options)?;
        let shown = image.resize(p.width, p.height);
        Ok((p, shown))
    }

    /// Image tokens for a patch grid.
    pub fn tokens(&self, grid: (usize, usize)) -> usize {
        grid.0 * grid.1 / (self.tower.merge * self.tower.merge).max(1)
    }

    /// The merged features of one prepared picture: `tokens × out_hidden`.
    pub fn features(&self, patches: &[f32], grid: (usize, usize), size: (usize, usize)) -> Result<Vec<f32>> {
        let p = Prepared { width: size.1, height: size.0, grid_h: grid.0, grid_w: grid.1, patches: patches.to_vec() };
        Ok(self.tower.encode_prepared(&p, Focus::Average, |_| {})?.merged)
    }
}

/// transformers' `get_rope_index` for pictures: text tokens count on from the last position on
/// all three axes; picture `k`'s tokens (the runs of `image_token` in order) take
/// (start, start + row, start + column) on its merged grid, and the text after it starts at
/// `start + max(rows, columns)`. Returns the positions and the shift later tokens get
/// (`max position + 1 − length`).
pub fn rope_index(ids: &[u32], image_token: u32, merged_grids: &[(usize, usize)]) -> (Vec<[usize; 3]>, i64) {
    let mut out = Vec::with_capacity(ids.len());
    let mut cur = 0usize;
    let mut grids = merged_grids.iter();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] != image_token {
            out.push([cur; 3]);
            cur += 1;
            i += 1;
            continue;
        }
        let run = ids[i..].iter().take_while(|&&t| t == image_token).count();
        let mut left = run;
        // Adjacent pictures share one run of image tokens; split it by the grids.
        while left > 0 {
            let (h, w) = grids.next().copied().unwrap_or((1, left));
            let n = (h * w).min(left);
            for j in 0..n {
                out.push([cur, cur + j / w.max(1), cur + j % w.max(1)]);
            }
            cur += h.max(w);
            left -= n;
        }
        i += run;
    }
    let max = out.iter().flat_map(|p| p.iter().copied()).max().map_or(0, |m| m + 1);
    (out, max as i64 - ids.len() as i64)
}
