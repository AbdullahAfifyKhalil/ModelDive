//! Picture preprocessing as Pillow / torchvision do it: resizing with Pillow's filters and its
//! fixed-point arithmetic (bit-exact with `Image.resize`), crops, colour conversions (Pillow's
//! `L` and `HSV`, JPEG YCbCr), normalisation to tensors, seeded augmentations, and quality
//! checks — sharpness (variance of the Laplacian, as `scipy.ndimage.laplace`), exposure, and
//! perceptual hashes (average / difference / DCT pHash, as the `imagehash` package).

use super::media::{to_rgb, Img};
use crate::datasets::Rng;
use crate::{bail, obj, Json, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Filter {
    Nearest,
    Box,
    Bilinear,
    Hamming,
    Bicubic,
    Lanczos,
}

impl Filter {
    pub fn parse(s: &str) -> Filter {
        match s.to_ascii_lowercase().as_str() {
            "nearest" => Filter::Nearest,
            "box" => Filter::Box,
            "bilinear" | "linear" => Filter::Bilinear,
            "hamming" => Filter::Hamming,
            "lanczos" | "antialias" => Filter::Lanczos,
            _ => Filter::Bicubic,
        }
    }
    fn support(self) -> f64 {
        match self {
            Filter::Box => 0.5,
            Filter::Bilinear | Filter::Hamming => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
            Filter::Nearest => 0.0,
        }
    }
    fn weight(self, x: f64) -> f64 {
        use std::f64::consts::PI;
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * PI).sin() / (x * PI) };
        match self {
            Filter::Box => f64::from(u8::from(x > -0.5 && x <= 0.5)),
            Filter::Bilinear => {
                let x = x.abs();
                if x < 1.0 { 1.0 - x } else { 0.0 }
            }
            Filter::Hamming => {
                let x = x.abs();
                if x == 0.0 {
                    1.0
                } else if x >= 1.0 {
                    0.0
                } else {
                    let y = x * PI;
                    y.sin() / y * (0.54 + 0.46 * y.cos())
                }
            }
            Filter::Bicubic => {
                let a = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            }
            Filter::Lanczos => {
                if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
            }
            Filter::Nearest => 0.0,
        }
    }
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's per-axis coefficients (`precompute_coeffs` + `normalize_coeffs_8bpc`).
fn coeffs(input: usize, output: usize, f: Filter) -> Vec<(usize, Vec<i64>)> {
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = f.support() * filterscale;
    let ss = 1.0 / filterscale;
    (0..output)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let w: Vec<f64> = (xmin..xmax.max(xmin)).map(|x| f.weight((x as f64 - center + 0.5) * ss)).collect();
            let total: f64 = w.iter().sum();
            let k = w
                .iter()
                .map(|&v| {
                    let v = if total != 0.0 { v / total } else { v };
                    let p = v * (1u64 << PRECISION_BITS) as f64;
                    if v < 0.0 { (p - 0.5) as i64 } else { (p + 0.5) as i64 }
                })
                .collect();
            (xmin, k)
        })
        .collect()
}

fn clip8(v: i64) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `Image.resize((w, h), filter)`: horizontal pass, then vertical, rounding to 8 bits between.
pub fn resize(img: &Img, w: usize, h: usize, f: Filter) -> Img {
    let (w, h) = (w.max(1), h.max(1));
    let c = img.c;
    if f == Filter::Nearest {
        let (sx, sy) = (img.w as f64 / w as f64, img.h as f64 / h as f64);
        let mut out = Img::new(w, h, c);
        for y in 0..h {
            let yi = (((y as f64 + 0.5) * sy).floor() as usize).min(img.h - 1);
            for x in 0..w {
                let xi = (((x as f64 + 0.5) * sx).floor() as usize).min(img.w - 1);
                for ch in 0..c {
                    out.px[(y * w + x) * c + ch] = img.at(xi, yi, ch);
                }
            }
        }
        return out;
    }
    let mut cur = img.clone();
    if w != img.w {
        let k = coeffs(img.w, w, f);
        let mut out = Img::new(w, img.h, c);
        for y in 0..img.h {
            for (x, (xmin, kk)) in k.iter().enumerate() {
                for ch in 0..c {
                    let mut s: i64 = 1 << (PRECISION_BITS - 1);
                    for (j, &wv) in kk.iter().enumerate() {
                        s += cur.at(xmin + j, y, ch) as i64 * wv;
                    }
                    out.px[(y * w + x) * c + ch] = clip8(s);
                }
            }
        }
        cur = out;
    }
    if h != img.h {
        let k = coeffs(img.h, h, f);
        let mut out = Img::new(cur.w, h, c);
        for (y, (ymin, kk)) in k.iter().enumerate() {
            for x in 0..cur.w {
                for ch in 0..c {
                    let mut s: i64 = 1 << (PRECISION_BITS - 1);
                    for (j, &wv) in kk.iter().enumerate() {
                        s += cur.at(x, ymin + j, ch) as i64 * wv;
                    }
                    out.px[(y * cur.w + x) * c + ch] = clip8(s);
                }
            }
        }
        cur = out;
    }
    cur
}

/// Resize so the shorter side is `size` (torchvision `Resize(int)`), keeping the aspect.
pub fn resize_short(img: &Img, size: usize, f: Filter) -> Img {
    let (w, h) = if img.w <= img.h { (size, (size as f64 * img.h as f64 / img.w as f64) as usize) } else { ((size as f64 * img.w as f64 / img.h as f64) as usize, size) };
    resize(img, w, h, f)
}

/// The box `(x, y, w, h)`, areas outside the picture filled with 0 (as Pillow's `crop`).
pub fn crop(img: &Img, x: i64, y: i64, w: usize, h: usize) -> Img {
    let mut out = Img::new(w, h, img.c);
    for yy in 0..h {
        for xx in 0..w {
            let (sx, sy) = (x + xx as i64, y + yy as i64);
            if sx >= 0 && sy >= 0 && (sx as usize) < img.w && (sy as usize) < img.h {
                for ch in 0..img.c {
                    out.px[(yy * w + xx) * img.c + ch] = img.at(sx as usize, sy as usize, ch);
                }
            }
        }
    }
    out
}

/// torchvision `CenterCrop`: top = round((H − h) / 2), left = round((W − w) / 2).
pub fn center_crop(img: &Img, w: usize, h: usize) -> Img {
    let left = ((img.w as f64 - w as f64) / 2.0).round_ties_even() as i64;
    let top = ((img.h as f64 - h as f64) / 2.0).round_ties_even() as i64;
    crop(img, left, top, w, h)
}

/// Pillow `convert("L")`: (R·19595 + G·38470 + B·7471 + 2¹⁵) >> 16.
pub fn gray(img: &Img) -> Img {
    if img.c == 1 {
        return img.clone();
    }
    let rgb = to_rgb(img);
    Img { w: img.w, h: img.h, c: 1, px: rgb.px.chunks(3).map(|p| ((p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16) as u8).collect() }
}

/// Pillow `convert("HSV")` (hue and saturation truncated to 0..255).
pub fn hsv(img: &Img) -> Img {
    let rgb = to_rgb(img);
    let px = rgb
        .px
        .chunks(3)
        .flat_map(|p| {
            let (r, g, b) = (p[0], p[1], p[2]);
            let maxc = r.max(g).max(b);
            let minc = r.min(g).min(b);
            if maxc == minc {
                return [0, 0, maxc];
            }
            let cr = (maxc - minc) as f32;
            let s = cr / maxc as f32;
            let rc = (maxc - r) as f32 / cr;
            let gc = (maxc - g) as f32 / cr;
            let bc = (maxc - b) as f32 / cr;
            let h = if r == maxc { bc - gc } else if g == maxc { 2.0 + rc - bc } else { 4.0 + gc - rc };
            let h = (h / 6.0 + 1.0) % 1.0;
            [((h * 255.0) as i32).clamp(0, 255) as u8, ((s * 255.0) as i32).clamp(0, 255) as u8, maxc]
        })
        .collect();
    Img { w: img.w, h: img.h, c: 3, px }
}

/// JPEG (ITU-R BT.601 full range) YCbCr.
pub fn ycbcr(img: &Img) -> Img {
    let rgb = to_rgb(img);
    let px = rgb
        .px
        .chunks(3)
        .flat_map(|p| {
            let (r, g, b) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            [y.round().clamp(0.0, 255.0) as u8, cb.round().clamp(0.0, 255.0) as u8, cr.round().clamp(0.0, 255.0) as u8]
        })
        .collect();
    Img { w: img.w, h: img.h, c: 3, px }
}

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// torchvision `ToTensor` + `Normalize(mean, std)`: channels first, (v/255 − mean) / std.
pub fn normalise(img: &Img, mean: &[f32], std: &[f32]) -> Vec<f32> {
    let n = img.w * img.h;
    let mut out = vec![0f32; n * img.c];
    for ch in 0..img.c {
        let m = *mean.get(ch).or(mean.first()).unwrap_or(&0.0);
        let s = *std.get(ch).or(std.first()).unwrap_or(&1.0);
        for i in 0..n {
            out[ch * n + i] = (img.px[i * img.c + ch] as f32 / 255.0 - m) / s;
        }
    }
    out
}

pub fn hflip(img: &Img) -> Img {
    let mut out = img.clone();
    for y in 0..img.h {
        for x in 0..img.w {
            for ch in 0..img.c {
                out.px[(y * img.w + x) * img.c + ch] = img.at(img.w - 1 - x, y, ch);
            }
        }
    }
    out
}

pub fn vflip(img: &Img) -> Img {
    let mut out = img.clone();
    let row = img.w * img.c;
    for y in 0..img.h {
        out.px[y * row..(y + 1) * row].copy_from_slice(&img.px[(img.h - 1 - y) * row..(img.h - y) * row]);
    }
    out
}

/// Rotate 90° counter-clockwise (Pillow `transpose(ROTATE_90)`).
pub fn rot90(img: &Img) -> Img {
    let mut out = Img::new(img.h, img.w, img.c);
    for y in 0..out.h {
        for x in 0..out.w {
            for ch in 0..img.c {
                out.px[(y * out.w + x) * img.c + ch] = img.at(img.w - 1 - y, x, ch);
            }
        }
    }
    out
}

/// Pillow `ImageEnhance.Brightness/Contrast(f)` (contrast blends with the mean of `L`).
pub fn enhance(img: &Img, brightness: f64, contrast: f64) -> Img {
    let mut out = img.clone();
    if brightness != 1.0 {
        out.px.iter_mut().for_each(|v| *v = (*v as f64 * brightness).round().clamp(0.0, 255.0) as u8);
    }
    if contrast != 1.0 {
        let g = gray(&out);
        let mean = (g.px.iter().map(|&v| v as f64).sum::<f64>() / g.px.len().max(1) as f64 + 0.5).floor();
        out.px.iter_mut().for_each(|v| *v = (mean + (*v as f64 - mean) * contrast).round().clamp(0.0, 255.0) as u8);
    }
    out
}

fn uniform(rng: &mut Rng) -> f64 {
    (rng.next() >> 11) as f64 / (1u64 << 53) as f64
}

fn gauss(rng: &mut Rng) -> f64 {
    let u = uniform(rng).max(1e-300);
    let v = uniform(rng);
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

/// Seeded augmentations: `{flip: 0.5, vflip, rotate90, crop: 0.8 (scale), brightness: 0.2,
/// contrast: 0.2, noise: 5 (std in levels)}`; the same seed gives the same picture.
pub fn augment(img: &Img, spec: &Json, seed: u64) -> Img {
    let mut rng = Rng::new(seed);
    let p = |k: &str| spec.get(k).and_then(Json::as_f64).unwrap_or(0.0);
    let mut out = img.clone();
    if uniform(&mut rng) < p("flip") {
        out = hflip(&out);
    }
    if uniform(&mut rng) < p("vflip") {
        out = vflip(&out);
    }
    if uniform(&mut rng) < p("rotate90") {
        out = rot90(&out);
    }
    let s = p("crop");
    if s > 0.0 && s < 1.0 {
        let scale = s + (1.0 - s) * uniform(&mut rng);
        let (cw, ch) = (((out.w as f64) * scale.sqrt()).max(1.0) as usize, ((out.h as f64) * scale.sqrt()).max(1.0) as usize);
        let x = rng.below(out.w - cw + 1) as i64;
        let y = rng.below(out.h - ch + 1) as i64;
        out = resize(&crop(&out, x, y, cw, ch), img.w, img.h, Filter::Bilinear);
    }
    let (b, c) = (p("brightness"), p("contrast"));
    if b > 0.0 || c > 0.0 {
        let bf = 1.0 + b * (2.0 * uniform(&mut rng) - 1.0);
        let cf = 1.0 + c * (2.0 * uniform(&mut rng) - 1.0);
        out = enhance(&out, bf, cf);
    }
    let n = p("noise");
    if n > 0.0 {
        out.px.iter_mut().for_each(|v| *v = (*v as f64 + n * gauss(&mut rng)).round().clamp(0.0, 255.0) as u8);
    }
    out
}

/// Run an image pipeline: a list of `{op: resize|resize_short|crop|center_crop|gray|hsv|ycbcr|
/// hflip|vflip|rotate90|enhance|augment, ...}`.
pub fn pipeline(img: &Img, steps: &[Json], seed: u64) -> Result<Img> {
    let mut cur = img.clone();
    for st in steps {
        let g = |k: &str, d: f64| st.get(k).and_then(Json::as_f64).unwrap_or(d);
        let filter = Filter::parse(st.get("filter").and_then(Json::as_str).unwrap_or("bicubic"));
        cur = match st.get("op").and_then(Json::as_str).unwrap_or("") {
            "resize" => resize(&cur, g("width", 224.0) as usize, g("height", g("width", 224.0)) as usize, filter),
            "resize_short" => resize_short(&cur, g("size", 256.0) as usize, filter),
            "crop" => crop(&cur, g("x", 0.0) as i64, g("y", 0.0) as i64, g("width", cur.w as f64) as usize, g("height", cur.h as f64) as usize),
            "center_crop" => center_crop(&cur, g("width", 224.0) as usize, g("height", g("width", 224.0)) as usize),
            "gray" => gray(&cur),
            "rgb" => to_rgb(&cur),
            "hsv" => hsv(&cur),
            "ycbcr" => ycbcr(&cur),
            "hflip" => hflip(&cur),
            "vflip" => vflip(&cur),
            "rotate90" => rot90(&cur),
            "enhance" => enhance(&cur, g("brightness", 1.0), g("contrast", 1.0)),
            "augment" => augment(&cur, st, seed ^ g("seed", 0.0) as u64),
            o => bail!("Unknown image step {o:?}"),
        };
    }
    Ok(cur)
}

// ---------------------------------------------------------------- quality

/// Variance of the 4-neighbour Laplacian of the gray picture (borders reflected, as
/// `scipy.ndimage.laplace`); low values mean blur.
pub fn sharpness(img: &Img) -> f64 {
    let g = gray(img);
    let (w, h) = (g.w as i64, g.h as i64);
    let refl = |v: i64, n: i64| -> usize {
        // scipy "reflect": (d c b a | a b c d | d c b a)
        let m = 2 * n;
        let mut v = v.rem_euclid(m);
        if v >= n {
            v = m - 1 - v;
        }
        v as usize
    };
    let at = |x: i64, y: i64| g.px[refl(y, h) * g.w + refl(x, w)] as f64;
    let mut vals = Vec::with_capacity(g.px.len());
    for y in 0..h {
        for x in 0..w {
            vals.push(at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4.0 * at(x, y));
        }
    }
    super::stats::var(&vals, 0)
}

/// Mean brightness (0..1) and shares of nearly black (≤ 5) / nearly white (≥ 250) pixels.
pub fn exposure(img: &Img) -> (f64, f64, f64) {
    let g = gray(img);
    let n = g.px.len().max(1) as f64;
    let mean = g.px.iter().map(|&v| v as f64).sum::<f64>() / n / 255.0;
    let dark = g.px.iter().filter(|&&v| v <= 5).count() as f64 / n;
    let bright = g.px.iter().filter(|&&v| v >= 250).count() as f64 / n;
    (mean, dark, bright)
}

fn bits_to_u64(b: impl Iterator<Item = bool>) -> u64 {
    b.fold(0u64, |a, x| (a << 1) | u64::from(x))
}

/// `imagehash.average_hash` (8×8, Lanczos).
pub fn ahash(img: &Img) -> u64 {
    let s = resize(&gray(img), 8, 8, Filter::Lanczos);
    let mean = s.px.iter().map(|&v| v as f64).sum::<f64>() / 64.0;
    bits_to_u64(s.px.iter().map(|&v| v as f64 > mean))
}

/// `imagehash.dhash` (9×8, each pixel brighter than its left neighbour).
pub fn dhash(img: &Img) -> u64 {
    let s = resize(&gray(img), 9, 8, Filter::Lanczos);
    bits_to_u64((0..8).flat_map(|y| (0..8).map(move |x| (y, x))).map(|(y, x)| s.px[y * 9 + x + 1] > s.px[y * 9 + x]))
}

/// `imagehash.phash`: 32×32 Lanczos gray, 2-D DCT-II (scipy.fftpack, unnormalised), the top-left
/// 8×8 compared with its median.
pub fn phash(img: &Img) -> u64 {
    let s = resize(&gray(img), 32, 32, Filter::Lanczos);
    let n = 32;
    let cos: Vec<f64> = (0..n * n).map(|i| (std::f64::consts::PI * (i / n) as f64 * (2 * (i % n) + 1) as f64 / (2 * n) as f64).cos()).collect();
    // Along columns (axis 0) then rows (axis 1); only 8 outputs are needed in each.
    let mut a = vec![0f64; 8 * n];
    for k in 0..8 {
        for x in 0..n {
            a[k * n + x] = 2.0 * (0..n).map(|y| s.px[y * n + x] as f64 * cos[k * n + y]).sum::<f64>();
        }
    }
    let mut low = [0f64; 64];
    for k in 0..8 {
        for l in 0..8 {
            low[k * 8 + l] = 2.0 * (0..n).map(|x| a[k * n + x] * cos[l * n + x]).sum::<f64>();
        }
    }
    let med = super::stats::median(&low);
    bits_to_u64(low.iter().map(|&v| v > med))
}

pub fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Every quality measure of one picture.
pub fn quality(img: &Img) -> Json {
    let (mean, dark, bright) = exposure(img);
    obj! {
        "width" => img.w, "height" => img.h, "channels" => img.c,
        "sharpness" => sharpness(img), "brightness" => mean, "dark" => dark, "bright" => bright,
        "phash" => format!("{:016x}", phash(img)),
    }
}

/// Groups of pictures whose hashes are within `max_dist` bits (each index → its group's first).
pub fn hash_groups(hashes: &[Option<u64>], max_dist: u32) -> Vec<Option<usize>> {
    let mut first: Vec<Option<usize>> = vec![None; hashes.len()];
    for i in 0..hashes.len() {
        let Some(a) = hashes[i] else { continue };
        if first[i].is_some() {
            continue;
        }
        for j in i + 1..hashes.len() {
            if first[j].is_none() {
                if let Some(b) = hashes[j] {
                    if hamming(a, b) <= max_dist {
                        first[j] = Some(i);
                    }
                }
            }
        }
    }
    first
}
