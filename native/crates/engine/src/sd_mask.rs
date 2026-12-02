//! Inpainting masks from pictures: a black-and-white mask picture (white = repaint, read as
//! Pillow's `L` grey) or a picture's transparency (transparent = repaint), at the output size.

use std::path::Path;

use modeldive_core::Result;

use crate::image::{Filter, Image};

/// Pillow's `convert("L")`: ITU-R 601 luma with 16-bit fixed-point rounding.
pub fn luma(r: f32, g: f32, b: f32) -> f32 {
    let c = |v: f32| v.round().clamp(0.0, 255.0) as u32;
    ((c(r) * 19595 + c(g) * 38470 + c(b) * 7471 + 0x8000) >> 16) as f32
}

/// One value in 0..1 per output pixel (≥ 0.5 = repaint).
pub fn load(path: &Path, from_alpha: bool, width: usize, height: usize) -> Result<Vec<f32>> {
    let (w, h, grey): (usize, usize, Vec<f32>) = if from_alpha {
        let (w, h, a) = crate::image::alpha(path)?;
        (w, h, a.iter().map(|&v| 255.0 - v as f32).collect())
    } else {
        let img = crate::image::open(path)?;
        let opaque = crate::image::alpha(path).map(|(_, _, a)| a.iter().all(|&v| v == 255)).unwrap_or(true);
        let alpha = if opaque { None } else { crate::image::alpha(path).ok() };
        let g = img
            .rgb
            .chunks_exact(3)
            .enumerate()
            .map(|(i, p)| {
                let l = luma(p[0], p[1], p[2]);
                match &alpha {
                    Some((_, _, a)) if a.get(i).copied().unwrap_or(255) < 128 => 255.0,
                    _ => l,
                }
            })
            .collect();
        (img.width, img.height, g)
    };
    let grey = if (w, h) != (width, height) {
        let img = Image { width: w, height: h, rgb: grey.iter().flat_map(|&v| [v, v, v]).collect() };
        img.resize_with(width, height, Filter::Lanczos).rgb.chunks_exact(3).map(|p| p[0].round().clamp(0.0, 255.0)).collect()
    } else {
        grey
    };
    Ok(grey.iter().map(|v| v / 255.0).collect())
}
