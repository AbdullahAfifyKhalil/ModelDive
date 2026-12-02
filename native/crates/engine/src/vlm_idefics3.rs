//! SmolVLM / Idefics3: the processor (resize, tiles + global image, token layout) and the
//! connector (pixel shuffle + linear projection) over a SigLIP tower (`vit_clip::hf_vision`).
//!
//! Processor, as transformers' `Idefics3ImageProcessorPil` + `Idefics3Processor`:
//! 1. resize so the longest edge is `size.longest_edge` (the other side rounded to even);
//! 2. resize up to whole multiples of `max_image_size.longest_edge` (the tile);
//! 3. if larger than one tile: cut rows × cols tiles, then add the picture resized to one tile
//!    (the global image); otherwise the single tile is the picture;
//! 4. each `<image>` in the prompt becomes
//!    `<fake_token_around_image><row_r_col_c><image>×N` per tile (a newline after each row), then
//!    `\n<fake_token_around_image><global-img><image>×N<fake_token_around_image>`
//!    (no split: `<fake_token_around_image><global-img><image>×N<fake_token_around_image>`).
//!
//! All resizes run on 8-bit pictures with Pillow's filters (LANCZOS in SmolVLM's configs).

use modeldive_core::{bail, Json, Result, Source};

use crate::image::{Filter, Image};
use crate::linear::Linear;
use crate::vit::{Focus, Vit};
use crate::vit_prep::{Prep, Resize};

pub struct Idefics3 {
    pub tower: Vit,
    pub proj: Linear,
    pub scale: usize,
    /// `<image>` tokens per tile.
    pub seq_len: usize,
    pub longest: usize,
    pub tile: usize,
    pub split: bool,
    pub resize: bool,
    pub filter: Filter,
    pub prep: Prep,
}

/// The tiles one picture becomes.
pub struct Tiles {
    pub tiles: Vec<Image>,
    pub rows: usize,
    pub cols: usize,
}

fn int(j: &Json, path: &[&str]) -> Option<usize> {
    j.at(path).and_then(Json::as_i64).filter(|v| *v > 0).map(|v| v as usize)
}

/// Whether a config is an Idefics3 / SmolVLM model.
pub fn supports(config: &Json) -> bool {
    matches!(config.get("model_type").and_then(Json::as_str), Some("idefics3" | "smolvlm"))
}

impl Idefics3 {
    pub fn load(s: &dyn Source, config: &Json) -> Result<Idefics3> {
        let folder = s.folder();
        let vc = config.get("vision_config").cloned().unwrap_or_default();
        let prefix = ["model.vision_model.", "vision_model.", "model.vision_tower."].into_iter().find(|p| s.info(&format!("{p}embeddings.patch_embedding.weight")).is_ok()).unwrap_or("model.vision_model.");
        let tower = crate::vit_clip::hf_vision(s, folder.to_path_buf(), &vc, prefix, true, None)?;
        let pname = ["model.connector.modality_projection.proj.weight", "connector.modality_projection.proj.weight"].into_iter().find(|n| s.info(n).is_ok()).unwrap_or("model.connector.modality_projection.proj.weight");
        let proj = Linear::load(s, pname, None)?;
        let scale = int(config, &["scale_factor"]).unwrap_or(2);
        let read = |f: &str| std::fs::read_to_string(folder.join(f)).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default();
        let pp = read("preprocessor_config.json");
        let pc = read("processor_config.json");
        let image = int(&vc, &["image_size"]).unwrap_or(512);
        let patch = int(&vc, &["patch_size"]).unwrap_or(16);
        let tile = int(&pp, &["max_image_size", "longest_edge"]).unwrap_or(image);
        let side = tile / patch.max(1);
        let seq_len = int(&pc, &["image_seq_len"]).or_else(|| int(&pp, &["image_seq_len"])).unwrap_or(side * side / (scale * scale).max(1));
        if proj.cols != tower.hidden * scale * scale {
            bail!("The connector expects {} inputs, the tower gives {} × {scale}²", proj.cols, tower.hidden);
        }
        if !side.is_multiple_of(scale.max(1)) || side * side / (scale * scale) != seq_len {
            bail!("Tiles of {tile} px make {} patches, which do not give {seq_len} image tokens after a {scale}× pixel shuffle", side * side);
        }
        let mut prep = Prep::from_transformers(&pp);
        prep.resize = Resize::None;
        prep.crop = None;
        if pp.get("image_mean").is_none() {
            prep.mean = [0.5; 3];
            prep.std = [0.5; 3];
        }
        let filter = pp.get("resample").and_then(Json::as_i64).map(Filter::from_pil).unwrap_or(Filter::Lanczos);
        Ok(Idefics3 {
            tower,
            proj,
            scale,
            seq_len,
            longest: int(&pp, &["size", "longest_edge"]).unwrap_or(4 * tile),
            tile,
            split: pp.get("do_image_splitting").and_then(Json::as_bool).unwrap_or(true),
            resize: pp.get("do_resize").and_then(Json::as_bool).unwrap_or(true),
            filter,
            prep,
        })
    }

    /// Step 1's size: (width, height).
    fn first_size(&self, w: usize, h: usize) -> (usize, usize) {
        let (mut w, mut h) = (w as f64, h as f64);
        let aspect = w / h;
        let l = self.longest as f64;
        if w >= h {
            w = l;
            h = (w / aspect).trunc();
            if h as i64 % 2 != 0 {
                h += 1.0;
            }
        } else {
            h = l;
            w = (h * aspect).trunc();
            if w as i64 % 2 != 0 {
                w += 1.0;
            }
        }
        let (mut w, mut h) = (w.max(1.0), h.max(1.0));
        // _resize_output_size_scale_below_upper_bound(4096)
        let aspect = w / h;
        if w >= h && w > 4096.0 {
            w = 4096.0;
            h = (w / aspect).trunc();
        } else if h > w && h > 4096.0 {
            h = 4096.0;
            w = (h * aspect).trunc();
        }
        (w.max(1.0) as usize, h.max(1.0) as usize)
    }

    /// Step 2's size: whole tiles.
    fn tile_size(&self, w: usize, h: usize) -> (usize, usize) {
        let m = self.tile as f64;
        let (w, h) = (w as f64, h as f64);
        let aspect = w / h;
        let (w, h) = if w >= h {
            let w2 = (w / m).ceil() * m;
            (w2, ((w2 / aspect).trunc() / m).ceil() * m)
        } else {
            let h2 = (h / m).ceil() * m;
            (((h2 * aspect).trunc() / m).ceil() * m, h2)
        };
        ((w as usize).max(1), (h as usize).max(1))
    }

    /// The tiles of a picture, in the processor's order (row by row, then the global image).
    pub fn tiles(&self, image: &Image) -> Tiles {
        let mut img = image.clone();
        if self.resize {
            let (w, h) = self.first_size(img.width, img.height);
            img = img.resize_with(w, h, self.filter);
        }
        if !self.split {
            return Tiles { tiles: vec![img.resize_with(self.tile, self.tile, self.filter)], rows: 0, cols: 0 };
        }
        let (w, h) = self.tile_size(img.width, img.height);
        let img = img.resize_with(w, h, self.filter);
        let m = self.tile;
        if img.height > m || img.width > m {
            let rows = (img.height - m) / m + 1;
            let cols = (img.width - m) / m + 1;
            let mut tiles = Vec::with_capacity(rows * cols + 1);
            for r in 0..rows {
                for c in 0..cols {
                    tiles.push(img.crop((c * m) as i64, (r * m) as i64, m, m));
                }
            }
            tiles.push(img.resize_with(m, m, self.filter));
            Tiles { tiles, rows, cols }
        } else {
            Tiles { tiles: vec![img], rows: 0, cols: 0 }
        }
    }

    /// The text that stands for one picture in the prompt.
    pub fn placeholder(&self, rows: usize, cols: usize) -> String {
        let images = "<image>".repeat(self.seq_len);
        if rows == 0 && cols == 0 {
            return format!("<fake_token_around_image><global-img>{images}<fake_token_around_image>");
        }
        let mut s = String::new();
        for r in 0..rows {
            for c in 0..cols {
                s += &format!("<fake_token_around_image><row_{}_col_{}>{images}", r + 1, c + 1);
            }
            s.push('\n');
        }
        s + &format!("\n<fake_token_around_image><global-img>{images}<fake_token_around_image>")
    }

    /// A tile's `3 × tile × tile` pixel values.
    pub fn pixels(&self, tile: &Image) -> Vec<f32> {
        self.prep.apply(tile).values
    }

    /// Tower + connector for one tile's pixels: `seq_len × text hidden`.
    pub fn features(&self, pixels: &[f32]) -> Result<Vec<f32>> {
        let out = self.tower.forward(pixels, self.tile, self.tile, Focus::Class, |_| {})?;
        let d = self.tower.hidden;
        let (gh, gw) = (out.grid_h, out.grid_w);
        let s = self.scale;
        if gh != gw || !gh.is_multiple_of(s.max(1)) || out.hidden.len() < gh * gw * d {
            bail!("The tower's {gh}×{gw} patch grid does not fit a {s}× pixel shuffle");
        }
        let shuffled = pixel_shuffle(&out.hidden[out.hidden.len() - gh * gw * d..], gh, d, s);
        Ok(self.proj.forward(&shuffled, gh * gw / (s * s)))
    }
}

/// Idefics3's pixel shuffle: token (h', w') of the `side/s` grid gathers the `s × s` block below
/// it, feature `(hr · s + wr) · d + e` from patch `(h'·s + hr, w'·s + wr)`.
pub fn pixel_shuffle(x: &[f32], side: usize, d: usize, s: usize) -> Vec<f32> {
    let n = side / s;
    let mut out = vec![0f32; side * side * d];
    for hp in 0..n {
        for wp in 0..n {
            let base = (hp * n + wp) * s * s * d;
            for hr in 0..s {
                for wr in 0..s {
                    let src = ((hp * s + hr) * side + wp * s + wr) * d;
                    let dst = base + (hr * s + wr) * d;
                    out[dst..dst + d].copy_from_slice(&x[src..src + d]);
                }
            }
        }
    }
    out
}

/// SmolVLM's chat template, for a folder that ships none.
pub const DEFAULT_TEMPLATE: &str = "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";
