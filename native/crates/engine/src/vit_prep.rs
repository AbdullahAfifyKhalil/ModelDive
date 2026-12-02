//! Preparing a picture for an image classifier or encoder, as its processor does.
//!
//! Two sources of settings: transformers' `preprocessor_config.json` (ViTImageProcessor,
//! DeiTImageProcessor, BitImageProcessor for DINOv2, BeitImageProcessor) and timm's
//! `pretrained_cfg` (in `config.json`). Steps: RGB with transparency laid over white (done by
//! the loader), resize (exact size, or shortest edge) with Pillow's filters and 8-bit
//! arithmetic, centre crop, rescale to 0..1, subtract the mean and divide by the standard
//! deviation. The result is a `3 × height × width` tensor, channel by channel.

use modeldive_core::Json;

use crate::image::{Filter, Image};

/// How the picture is resized before cropping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Resize {
    None,
    /// To exactly this width and height.
    Exact(usize, usize),
    /// The shorter side to this many pixels, keeping the aspect ratio.
    Shortest(usize),
}

/// A processor's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Prep {
    pub resize: Resize,
    pub filter: Filter,
    /// Centre crop to (width, height).
    pub crop: Option<(usize, usize)>,
    /// timm (torchvision) rounds the crop offset; transformers floors it.
    pub crop_rounds: bool,
    pub rescale: Option<f32>,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub normalize: bool,
    /// Where the settings came from, for the interface.
    pub source: &'static str,
}

impl Default for Prep {
    /// ViTImageProcessor's defaults.
    fn default() -> Self {
        Prep { resize: Resize::Exact(224, 224), filter: Filter::Bilinear, crop: None, crop_rounds: false, rescale: Some(1.0 / 255.0), mean: [0.5; 3], std: [0.5; 3], normalize: true, source: "defaults" }
    }
}

/// A prepared picture.
#[derive(Debug, Clone)]
pub struct Pixels {
    pub width: usize,
    pub height: usize,
    /// `3 × height × width`.
    pub values: Vec<f32>,
    /// The resized and cropped picture (0..255), to show.
    pub shown: Image,
}

fn three(j: Option<&Json>, default: [f32; 3]) -> [f32; 3] {
    match j {
        Some(Json::Array(a)) if a.len() == 3 => {
            let v: Vec<f32> = a.iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
            if v.len() == 3 {
                [v[0], v[1], v[2]]
            } else {
                default
            }
        }
        Some(j) => j.as_f64().map(|v| [v as f32; 3]).unwrap_or(default),
        None => default,
    }
}

fn int(j: &Json, k: &str) -> Option<usize> {
    j.get(k).and_then(Json::as_i64).filter(|&v| v > 0).map(|v| v as usize)
}

/// A transformers `size` / `crop_size` entry: `{height, width}`, `{shortest_edge}` or a number.
fn size_entry(j: Option<&Json>) -> Option<Resize> {
    let j = j?;
    if let Some(n) = j.as_i64() {
        return Some(Resize::Exact(n as usize, n as usize));
    }
    if let (Some(h), Some(w)) = (int(j, "height"), int(j, "width")) {
        return Some(Resize::Exact(w, h));
    }
    int(j, "shortest_edge").map(Resize::Shortest)
}

impl Prep {
    /// From transformers' `preprocessor_config.json`.
    pub fn from_transformers(p: &Json) -> Prep {
        let flag = |k: &str, d: bool| p.get(k).and_then(Json::as_bool).unwrap_or(d);
        // Each processor class has its own defaults for the keys a file leaves out.
        let class = p.get("image_processor_type").or_else(|| p.get("feature_extractor_type")).and_then(Json::as_str).unwrap_or("");
        let d = Prep::default();
        let (d_crop, d_filter) = match class {
            c if c.starts_with("DeiT") || c.starts_with("Bit") => (true, Filter::Bicubic),
            c if c.starts_with("Beit") || c.starts_with("ConvNext") => (false, Filter::Bicubic),
            _ => (false, Filter::Bilinear),
        };
        let d_resize = match class {
            c if c.starts_with("DeiT") => Resize::Exact(256, 256),
            c if c.starts_with("Bit") => Resize::Shortest(224),
            c if c.starts_with("ConvNext") => Resize::Shortest(384),
            _ => d.resize,
        };
        let d = Prep { resize: d_resize, filter: d_filter, ..d };
        let mut resize = if flag("do_resize", true) { size_entry(p.get("size")).unwrap_or(d.resize) } else { Resize::None };
        // ConvNeXt's processor (also ResNet's): below 384 the shorter side goes to
        // int(size / crop_pct), then a centre crop to size × size; from 384 up a plain warp.
        // (Older files give `size` as a bare number, meaning the shortest edge here.)
        if class.starts_with("ConvNext") {
            if let Some(n) = p.get("size").and_then(Json::as_i64) {
                resize = Resize::Shortest(n.max(1) as usize);
            }
        }
        let convnext_crop = match (class.starts_with("ConvNext"), resize) {
            (true, Resize::Shortest(s)) if s < 384 => {
                let pct = p.get("crop_pct").and_then(Json::as_f64).unwrap_or(224.0 / 256.0);
                resize = Resize::Shortest((s as f64 / pct) as usize);
                Some(Some((s, s)))
            }
            (true, Resize::Shortest(s)) => {
                resize = Resize::Exact(s, s);
                Some(None)
            }
            _ => None,
        };
        let crop = if let Some(c) = convnext_crop {
            c
        } else if flag("do_center_crop", d_crop) {
            match size_entry(p.get("crop_size")) {
                Some(Resize::Exact(w, h)) => Some((w, h)),
                Some(Resize::Shortest(s)) => Some((s, s)),
                _ => Some((224, 224)),
            }
        } else {
            None
        };
        Prep {
            resize,
            filter: p.get("resample").and_then(Json::as_i64).map(Filter::from_pil).unwrap_or(d.filter),
            crop,
            crop_rounds: false,
            rescale: if flag("do_rescale", true) { Some(p.get("rescale_factor").and_then(Json::as_f64).unwrap_or(1.0 / 255.0) as f32) } else { None },
            mean: three(p.get("image_mean"), d.mean),
            std: three(p.get("image_std"), d.std),
            normalize: flag("do_normalize", true),
            source: "preprocessor_config.json",
        }
    }

    /// From a timm `pretrained_cfg` (or the data config at the top of a timm config.json):
    /// resize the shorter side to `floor(size / crop_pct)`, centre crop to the input size.
    pub fn from_timm(c: &Json) -> Prep {
        let input = c.get("test_input_size").or_else(|| c.get("input_size")).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect::<Vec<_>>()).unwrap_or_default();
        let (h, w) = match input[..] {
            [_, h, w] => (h, w),
            _ => (224, 224),
        };
        let crop_pct = c.get("test_crop_pct").or_else(|| c.get("crop_pct")).and_then(Json::as_f64).unwrap_or(0.875);
        let mode = c.get("crop_mode").and_then(Json::as_str).unwrap_or("center");
        let resize = if mode == "squash" {
            Resize::Exact((w as f64 / crop_pct).floor() as usize, (h as f64 / crop_pct).floor() as usize)
        } else if h == w {
            Resize::Shortest((h as f64 / crop_pct).floor() as usize)
        } else {
            Resize::Exact((w as f64 / crop_pct).floor() as usize, (h as f64 / crop_pct).floor() as usize)
        };
        Prep {
            resize,
            filter: Filter::from_name(c.get("interpolation").and_then(Json::as_str).unwrap_or("bicubic")),
            crop: Some((w, h)),
            crop_rounds: true,
            rescale: Some(1.0 / 255.0),
            mean: three(c.get("mean"), [0.485, 0.456, 0.406]),
            std: three(c.get("std"), [0.229, 0.224, 0.225]),
            normalize: true,
            source: "timm pretrained_cfg",
        }
    }

    /// The size a picture of `width × height` is resized to.
    pub fn resized_size(&self, width: usize, height: usize) -> (usize, usize) {
        match self.resize {
            Resize::None => (width, height),
            Resize::Exact(w, h) => (w, h),
            Resize::Shortest(s) => {
                // int(size * long / short), as transformers and torchvision compute it.
                if width <= height {
                    (s, (s as f64 * height as f64 / width.max(1) as f64) as usize)
                } else {
                    ((s as f64 * width as f64 / height.max(1) as f64) as usize, s)
                }
            }
        }
    }

    /// Prepare a picture.
    pub fn apply(&self, image: &Image) -> Pixels {
        let (w, h) = self.resized_size(image.width, image.height);
        let mut shown = image.resize_with(w.max(1), h.max(1), self.filter);
        if let Some((cw, ch)) = self.crop {
            let offset = |full: usize, part: usize| -> i64 {
                let d = full as i64 - part as i64;
                if self.crop_rounds {
                    // Python's round(d / 2): halves go to the even neighbour.
                    let half = d as f64 / 2.0;
                    let r = half.round();
                    (if (half - half.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - half.signum() } else { r }) as i64
                } else {
                    d.div_euclid(2)
                }
            };
            shown = shown.crop(offset(shown.width, cw), offset(shown.height, ch), cw, ch);
        }
        let (width, height) = (shown.width, shown.height);
        let mut values = vec![0f32; 3 * width * height];
        for c in 0..3 {
            for i in 0..width * height {
                let mut v = shown.rgb[i * 3 + c] as f64;
                if let Some(s) = self.rescale {
                    // transformers rescales in double and stores single.
                    v = (v * s as f64) as f32 as f64;
                }
                let mut v = v as f32;
                if self.normalize {
                    v = (v - self.mean[c]) / self.std[c];
                }
                values[c * width * height + i] = v;
            }
        }
        Pixels { width, height, values, shown }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_processor_settings() {
        let p = Json::parse(r#"{"do_resize":true,"size":{"shortest_edge":256},"resample":3,"do_center_crop":true,"crop_size":{"height":224,"width":224},"image_mean":[0.485,0.456,0.406],"image_std":[0.229,0.224,0.225]}"#).unwrap_or_default();
        let prep = Prep::from_transformers(&p);
        assert_eq!(prep.resize, Resize::Shortest(256));
        assert_eq!(prep.filter, Filter::Bicubic);
        assert_eq!(prep.crop, Some((224, 224)));
        assert_eq!(prep.resized_size(640, 480), (341, 256));
        let t = Prep::from_timm(&Json::parse(r#"{"input_size":[3,224,224],"crop_pct":0.9,"interpolation":"bicubic"}"#).unwrap_or_default());
        assert_eq!(t.resize, Resize::Shortest(248));
        let img = Image { width: 300, height: 200, rgb: vec![128.0; 300 * 200 * 3] };
        let px = t.apply(&img);
        assert_eq!((px.width, px.height, px.values.len()), (224, 224, 3 * 224 * 224));
    }
}
