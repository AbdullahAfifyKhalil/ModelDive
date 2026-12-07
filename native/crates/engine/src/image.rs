//! Reading pictures as RGB values, and resizing them the way image processors do.
//!
//! Binary PPM (P6), 8-bit PNG (including `tRNS` transparency on greyscale, RGB, and palette
//! images), and JPEG (baseline SOF0, extended SOF1, progressive SOF2, and EXIF orientation) are
//! decoded natively by our own zero-dependency code on every platform (macOS, Windows, and Linux).
//! On macOS, additional formats ImageIO knows (HEIC, TIFF, GIF, WebP, 16-bit/interlaced PNG...)
//! are decoded through ImageIO (with EXIF orientation applied) and drawn into an sRGB bitmap.
//! On Windows, additional formats (WebP, GIF, TIFF, BMP, HEIC, 16-bit PNG...) are decoded via
//! Windows Imaging Component (`windowscodecs.dll` / `ole32.dll`). Transparent pixels are laid over
//! white, as transformers' image processors do.

use std::path::Path;

use modeldive_core::{bail, Error, Result};

const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// A picture: `width × height` pixels, row by row, three values (R, G, B) each, in 0..255.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<f32>,
}

/// Decode a picture file to RGB, as `(width, height, values)` with values in 0..255.
pub fn load(path: &Path) -> Result<(usize, usize, Vec<f32>)> {
    let image = open(path)?;
    Ok((image.width, image.height, image.rgb))
}

/// Decode a picture file.
pub fn open(path: &Path) -> Result<Image> {
    let mut head = [0u8; 8];
    let n = {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| Error::new(format!("Could not open {}: {e}", path.display())))?;
        f.read(&mut head).unwrap_or(0)
    };
    if n >= 2 && &head[..2] == b"P6" {
        return read_ppm(&std::fs::read(path)?);
    }
    if n >= 8 && &head == PNG_SIG {
        match read_png(&std::fs::read(path)?) {
            Ok(img) => return Ok(img),
            #[cfg(target_os = "macos")]
            Err(_) => return mac::load(path),
            #[cfg(windows)]
            Err(_) => return win::load(path),
            #[cfg(not(any(target_os = "macos", windows)))]
            Err(e) => return Err(e),
        }
    }
    if n >= 2 && head[0] == 0xFF && head[1] == 0xD8 {
        match read_jpeg(&std::fs::read(path)?) {
            Ok(img) => return Ok(img),
            #[cfg(target_os = "macos")]
            Err(_) => return mac::load(path),
            #[cfg(windows)]
            Err(_) => return win::load(path),
            #[cfg(not(any(target_os = "macos", windows)))]
            Err(e) => return Err(e),
        }
    }
    #[cfg(target_os = "macos")]
    {
        mac::load(path)
    }
    #[cfg(windows)]
    {
        win::load(path)
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        bail!("{} is not a PNG, JPEG, or PPM file; other picture formats require macOS ImageIO or Windows WIC", path.display())
    }
}

/// A picture's alpha channel (255 = opaque), for masks drawn as transparency.
pub fn alpha(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
    let mut head = [0u8; 8];
    let n = {
        use std::io::Read;
        std::fs::File::open(path).ok().and_then(|mut f| f.read(&mut head).ok()).unwrap_or(0)
    };
    if n >= 8 && &head == PNG_SIG {
        match read_png_rgba(&std::fs::read(path)?) {
            Ok((w, h, rgba)) => return Ok((w, h, rgba.chunks_exact(4).map(|p| p[3]).collect())),
            #[cfg(target_os = "macos")]
            Err(_) => return mac::alpha(path),
            #[cfg(windows)]
            Err(_) => return win::alpha(path),
            #[cfg(not(any(target_os = "macos", windows)))]
            Err(e) => return Err(e),
        }
    }
    if n >= 2 && head[0] == 0xFF && head[1] == 0xD8 {
        if let Ok(img) = read_jpeg(&std::fs::read(path)?) {
            return Ok((img.width, img.height, vec![255u8; img.width * img.height]));
        }
    }
    #[cfg(target_os = "macos")]
    {
        mac::alpha(path)
    }
    #[cfg(windows)]
    {
        win::alpha(path)
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        bail!("Reading the transparency of {} requires a PNG/JPEG file, macOS, or Windows", path.display())
    }
}

/// Decode an 8-bit non-interlaced PNG (grey, RGB, indexed palette, grey+alpha, or RGBA) into
/// straight RGBA bytes (`4 * width * height`).
pub fn read_png_rgba(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    if bytes.len() < 8 || &bytes[..8] != PNG_SIG {
        bail!("Not a PNG file");
    }
    let (mut w, mut h, mut depth, mut kind, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut plte: Vec<u8> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut z: Vec<u8> = Vec::new();
    let mut at: usize = 8;
    while at.checked_add(8).is_some_and(|e| e <= bytes.len()) {
        let len = u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let name = &bytes[at + 4..at + 8];
        let body_start = at + 8;
        let Some(body_end) = body_start.checked_add(len) else { bail!("Truncated PNG chunk") };
        let Some(body) = bytes.get(body_start..body_end) else { bail!("Truncated PNG chunk") };
        match name {
            b"IHDR" if body.len() >= 13 => {
                w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
                h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                depth = body[8];
                kind = body[9];
                interlace = body[12];
            }
            b"PLTE" => plte.extend_from_slice(body),
            b"tRNS" => trns.extend_from_slice(body),
            b"IDAT" => z.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        let Some(next) = body_end.checked_add(4) else { bail!("Truncated PNG chunk") };
        at = next;
    }
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        bail!("Unsupported PNG dimensions {w}×{h}");
    }
    if depth != 8 || interlace != 0 {
        bail!("Only 8-bit non-interlaced PNG files are supported natively");
    }
    let channels = match kind {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => bail!("Unsupported PNG colour type {kind}"),
    };
    let Some(stride) = w.checked_mul(channels) else { bail!("PNG dimensions overflow") };
    let Some(expected) = stride.checked_add(1).and_then(|s| s.checked_mul(h)) else { bail!("PNG dimensions overflow") };
    if z.len() < 2 {
        bail!("Missing PNG image data");
    }
    let (cmf, flg) = (z[0], z[1]);
    if (cmf & 0x0F) != 8 || !(((cmf as u16) << 8) | flg as u16).is_multiple_of(31) || (flg & 0x20) != 0 {
        bail!("Invalid PNG zlib header");
    }
    let raw = modeldive_core::readers::inflate::inflate_max(&z[2..], expected, expected)?;
    if raw.len() < expected {
        bail!("Incomplete PNG image data");
    }
    let mut rows = vec![0u8; stride * h];
    for y in 0..h {
        let filter = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let a = if x >= channels { rows[y * stride + x - channels] } else { 0 };
            let b = if y > 0 { rows[(y - 1) * stride + x] } else { 0 };
            let c = if y > 0 && x >= channels { rows[(y - 1) * stride + x - channels] } else { 0 };
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) / 2) as u8,
                4 => {
                    let p = a as i16 + b as i16 - c as i16;
                    let (pa, pb, pc) = ((p - a as i16).abs(), (p - b as i16).abs(), (p - c as i16).abs());
                    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                }
                _ => bail!("Unknown PNG scanline filter {filter}"),
            };
            rows[y * stride + x] = src[x].wrapping_add(pred);
        }
    }
    let trns_gray = (kind == 0 && trns.len() >= 2).then(|| u16::from_be_bytes([trns[0], trns[1]]));
    let trns_rgb = (kind == 2 && trns.len() >= 6).then(|| (u16::from_be_bytes([trns[0], trns[1]]), u16::from_be_bytes([trns[2], trns[3]]), u16::from_be_bytes([trns[4], trns[5]])));
    let mut rgba = Vec::with_capacity(w * h * 4);
    for p in rows.chunks_exact(channels) {
        let px = match kind {
            0 => {
                let a = if trns_gray.is_some_and(|k| p[0] as u16 == k) { 0 } else { 255 };
                [p[0], p[0], p[0], a]
            }
            2 => {
                let a = if trns_rgb.is_some_and(|k| (p[0] as u16, p[1] as u16, p[2] as u16) == k) { 0 } else { 255 };
                [p[0], p[1], p[2], a]
            }
            3 => {
                let i = p[0] as usize;
                let base = i * 3;
                if base + 2 >= plte.len() {
                    bail!("PNG palette index {i} out of bounds");
                }
                [plte[base], plte[base + 1], plte[base + 2], trns.get(i).copied().unwrap_or(255)]
            }
            4 => [p[0], p[0], p[0], p[1]],
            _ => [p[0], p[1], p[2], p[3]],
        };
        rgba.extend_from_slice(&px);
    }
    Ok((w, h, rgba))
}

/// Decode an 8-bit PNG into an RGB `Image`, compositing transparent pixels over white.
pub fn read_png(bytes: &[u8]) -> Result<Image> {
    let (width, height, rgba) = read_png_rgba(bytes)?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for p in rgba.chunks_exact(4) {
        if p[3] == 255 {
            rgb.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
        } else {
            let a = p[3] as f32 / 255.0;
            let inv = 255.0 * (1.0 - a);
            rgb.extend_from_slice(&[p[0] as f32 * a + inv, p[1] as f32 * a + inv, p[2] as f32 * a + inv]);
        }
    }
    Ok(Image { width, height, rgb })
}

/// A binary PPM (P6) picture with 8-bit values.
pub fn read_ppm(bytes: &[u8]) -> Result<Image> {
    // Header: "P6", width, height, maximum value, separated by whitespace (with # comments).
    let mut fields = Vec::new();
    let mut pos = 2;
    while fields.len() < 3 && pos < bytes.len() {
        if bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
        } else if bytes[pos].is_ascii_digit() {
            let start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            fields.push(std::str::from_utf8(&bytes[start..pos]).unwrap().parse::<usize>().unwrap_or(0));
            continue;
        }
        pos += 1;
    }
    pos += 1; // the single whitespace after the maximum value
    let [width, height, max] = fields[..] else { bail!("The PPM header is incomplete") };
    let need = width.checked_mul(height).and_then(|n| n.checked_mul(3));
    let end = need.and_then(|n| pos.checked_add(n));
    if max == 0 || max > 255 || end.is_none_or(|e| bytes.len() < e) {
        bail!("Only complete 8-bit PPM files are supported");
    }
    let scale = 255.0 / max as f32;
    Ok(Image { width, height, rgb: bytes[pos..end.unwrap()].iter().map(|&b| b as f32 * scale).collect() })
}

/// Pillow's resampling filters (the numbers are PIL's `Image.Resampling` codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Nearest = 0,
    Lanczos = 1,
    Bilinear = 2,
    Bicubic = 3,
    Box = 4,
    Hamming = 5,
}

impl Filter {
    /// From a PIL resample code (transformers' `resample`), bicubic for anything unknown.
    pub fn from_pil(code: i64) -> Filter {
        match code {
            0 => Filter::Nearest,
            1 => Filter::Lanczos,
            2 => Filter::Bilinear,
            4 => Filter::Box,
            5 => Filter::Hamming,
            _ => Filter::Bicubic,
        }
    }

    /// From a name ("bicubic", "bilinear", ... as timm writes it).
    pub fn from_name(name: &str) -> Filter {
        match name.to_ascii_lowercase().as_str() {
            "nearest" => Filter::Nearest,
            "lanczos" => Filter::Lanczos,
            "bilinear" | "linear" => Filter::Bilinear,
            "box" => Filter::Box,
            "hamming" => Filter::Hamming,
            _ => Filter::Bicubic,
        }
    }

    fn support(self) -> f64 {
        match self {
            Filter::Nearest | Filter::Box => 0.5,
            Filter::Bilinear | Filter::Hamming => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    /// The filter's kernel, exactly as Pillow's Resample.c writes it.
    fn kernel(self, x: f64) -> f64 {
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI) };
        match self {
            Filter::Nearest | Filter::Box => {
                if x > -0.5 && x <= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Filter::Bilinear => {
                let x = x.abs();
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Filter::Hamming => {
                let x = x.abs();
                if x == 0.0 {
                    1.0
                } else if x >= 1.0 {
                    0.0
                } else {
                    let t = x * std::f64::consts::PI;
                    t.sin() / t * (0.54 + 0.46 * t.cos())
                }
            }
            Filter::Bicubic => cubic(x, -0.5),
            Filter::Lanczos => {
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// The cubic convolution kernel with parameter `a` (Pillow uses -0.5, torch's bicubic -0.75).
pub fn cubic(x: f64, a: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// For each output position along one axis: the first input index and the normalised weights,
/// computed as Pillow's `precompute_coeffs` does (the kernel widened by the scale when shrinking,
/// which is the antialiasing). torch's antialiased interpolation uses the same scheme.
pub fn axis_weights(input: usize, output: usize, filter: Filter) -> Vec<(usize, Vec<f64>)> {
    axis_weights_with(input, output, filter.support(), |x| filter.kernel(x))
}

/// `axis_weights` with any kernel of the given support.
pub fn axis_weights_with(input: usize, output: usize, support: f64, kernel: impl Fn(f64) -> f64) -> Vec<(usize, Vec<f64>)> {
    let scale = input as f64 / output.max(1) as f64;
    let filter_scale = scale.max(1.0);
    let support = support * filter_scale;
    (0..output)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale;
            // C's (int) truncates towards zero; negatives are clamped to 0 anyway.
            let first = ((centre - support + 0.5) as i64).max(0) as usize;
            let last = (((centre + support + 0.5) as i64).max(0) as usize).min(input);
            let mut w: Vec<f64> = (first..last.max(first)).map(|j| kernel((j as f64 - centre + 0.5) / filter_scale)).collect();
            let total: f64 = w.iter().sum();
            if total != 0.0 {
                w.iter_mut().for_each(|v| *v /= total);
            }
            (first, w)
        })
        .collect()
}

/// Pillow's 8-bit arithmetic: weights in fixed point with 22 fraction bits, rounding by adding
/// half before the shift, clipped to 0..255.
const PRECISION_BITS: u32 = 32 - 8 - 2;

fn fixed(weights: &[(usize, Vec<f64>)]) -> Vec<(usize, Vec<i64>)> {
    let one = (1i64 << PRECISION_BITS) as f64;
    weights.iter().map(|(first, w)| (*first, w.iter().map(|&v| if v < 0.0 { (-0.5 + v * one) as i64 } else { (0.5 + v * one) as i64 }).collect())).collect()
}

fn clip8(v: i64) -> u8 {
    if v >= 1i64 << (PRECISION_BITS + 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

/// One separable pass over 8-bit RGB rows: `lines` lines of `count` pixels each, `stride`
/// pixels apart along the pass (1 horizontally, the width vertically).
fn pass8(src: &[u8], src_w: usize, src_h: usize, out_w: usize, out_h: usize, horizontal: bool, weights: &[(usize, Vec<i64>)]) -> Vec<u8> {
    let mut out = vec![0u8; out_w * out_h * 3];
    let half = 1i64 << (PRECISION_BITS - 1);
    for y in 0..out_h {
        for x in 0..out_w {
            let (first, w) = if horizontal { &weights[x] } else { &weights[y] };
            for ch in 0..3 {
                let mut acc = half;
                for (k, &wk) in w.iter().enumerate() {
                    let (sx, sy) = if horizontal { (first + k, y) } else { (x, first + k) };
                    if sx < src_w && sy < src_h {
                        acc += src[(sy * src_w + sx) * 3 + ch] as i64 * wk;
                    }
                }
                out[(y * out_w + x) * 3 + ch] = clip8(acc);
            }
        }
    }
    out
}

impl Image {
    /// The picture as 8-bit values (they are whole numbers already for decoded files).
    pub fn bytes(&self) -> Vec<u8> {
        self.rgb.iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect()
    }

    /// Resize with Pillow's bicubic filter.
    pub fn resize(&self, width: usize, height: usize) -> Image {
        self.resize_with(width, height, Filter::Bicubic)
    }

    /// Resize exactly as Pillow's `Image.resize` does on an 8-bit RGB picture: a horizontal pass,
    /// then a vertical one, each with antialiased fixed-point weights and 8-bit rounding.
    pub fn resize_with(&self, width: usize, height: usize, filter: Filter) -> Image {
        if width == self.width && height == self.height || width == 0 || height == 0 || self.width == 0 || self.height == 0 {
            return if width == self.width && height == self.height { self.clone() } else { Image { width, height, rgb: vec![0.0; width * height * 3] } };
        }
        let src = self.bytes();
        let out = if filter == Filter::Nearest {
            let mut out = vec![0u8; width * height * 3];
            for y in 0..height {
                let sy = (((y as f64 + 0.5) * self.height as f64 / height as f64) as usize).min(self.height - 1);
                for x in 0..width {
                    let sx = (((x as f64 + 0.5) * self.width as f64 / width as f64) as usize).min(self.width - 1);
                    out[(y * width + x) * 3..(y * width + x) * 3 + 3].copy_from_slice(&src[(sy * self.width + sx) * 3..(sy * self.width + sx) * 3 + 3]);
                }
            }
            out
        } else {
            let mid = if width != self.width { pass8(&src, self.width, self.height, width, self.height, true, &fixed(&axis_weights(self.width, width, filter))) } else { src };
            if height != self.height {
                pass8(&mid, width, self.height, width, height, false, &fixed(&axis_weights(self.height, height, filter)))
            } else {
                mid
            }
        };
        Image { width, height, rgb: out.into_iter().map(f32::from).collect() }
    }

    /// The `width × height` part starting at (`left`, `top`); outside the picture is black
    /// (as a crop larger than the picture pads with zeros).
    pub fn crop(&self, left: i64, top: i64, width: usize, height: usize) -> Image {
        let mut rgb = vec![0f32; width * height * 3];
        for y in 0..height {
            let sy = top + y as i64;
            if sy < 0 || sy >= self.height as i64 {
                continue;
            }
            for x in 0..width {
                let sx = left + x as i64;
                if sx < 0 || sx >= self.width as i64 {
                    continue;
                }
                let (s, d) = ((sy as usize * self.width + sx as usize) * 3, (y * width + x) * 3);
                rgb[d..d + 3].copy_from_slice(&self.rgb[s..s + 3]);
            }
        }
        Image { width, height, rgb }
    }
}

/// Apply an EXIF orientation tag (1..=8) to a pixel buffer of `ch` elements per pixel.
fn apply_exif_orientation<T: Copy + Default>(w: usize, h: usize, ch: usize, src: Vec<T>, orient: u8) -> (usize, usize, Vec<T>) {
    if !(2..=8).contains(&orient) || w == 0 || h == 0 {
        return (w, h, src);
    }
    let (ow, oh) = if orient >= 5 { (h, w) } else { (w, h) };
    let mut dst = vec![T::default(); ow * oh * ch];
    for dy in 0..oh {
        for dx in 0..ow {
            let (sx, sy) = match orient {
                2 => (w - 1 - dx, dy),
                3 => (w - 1 - dx, h - 1 - dy),
                4 => (dx, h - 1 - dy),
                5 => (dy, dx),
                6 => (dy, h - 1 - dx),
                7 => (w - 1 - dy, h - 1 - dx),
                8 => (w - 1 - dy, dx),
                _ => (dx, dy),
            };
            let s = (sy * w + sx) * ch;
            let d = (dy * ow + dx) * ch;
            dst[d..d + ch].copy_from_slice(&src[s..s + ch]);
        }
    }
    (ow, oh, dst)
}

/// Decode a JPEG (baseline SOF0, extended SOF1, or progressive SOF2) into an RGB `Image`,
/// honoring EXIF orientation tags (1..=8). Pure zero-dependency Rust on all platforms.
pub fn read_jpeg(bytes: &[u8]) -> Result<Image> {
    jpeg::decode(bytes)
}

mod jpeg {
    use super::{apply_exif_orientation, Image};
    use modeldive_core::{bail, Error, Result};

    const ZIGZAG: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43,
        36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    #[derive(Clone)]
    struct HuffTable {
        fast_sym: [u8; 256],
        fast_len: [u8; 256],
        maxcode: [i32; 18],
        valoffset: [i32; 17],
        symbols: Vec<u8>,
    }

    impl HuffTable {
        fn build(counts: &[u8; 16], symbols: Vec<u8>) -> Result<Self> {
            let total: usize = counts.iter().map(|&c| c as usize).sum();
            if total != symbols.len() || total > 256 {
                bail!("Invalid JPEG Huffman table");
            }
            let mut fast_sym = [0u8; 256];
            let mut fast_len = [0u8; 256];
            let mut maxcode = [-1i32; 18];
            let mut valoffset = [0i32; 17];
            let mut code: u32 = 0;
            let mut idx: usize = 0;
            for bits in 1..=16usize {
                let count = counts[bits - 1] as usize;
                if count > 0 {
                    valoffset[bits] = idx as i32 - code as i32;
                    for _ in 0..count {
                        if code >= (1u32 << bits) {
                            bail!("Corrupt JPEG Huffman code table");
                        }
                        if bits <= 8 {
                            let shift = 8 - bits;
                            let base = (code as usize) << shift;
                            let fill = 1usize << shift;
                            let sym = symbols[idx];
                            for k in 0..fill {
                                fast_sym[base + k] = sym;
                                fast_len[base + k] = bits as u8;
                            }
                        }
                        code += 1;
                        idx += 1;
                    }
                    maxcode[bits] = (code - 1) as i32;
                }
                code <<= 1;
            }
            Ok(Self { fast_sym, fast_len, maxcode, valoffset, symbols })
        }
    }

    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
        buf: u32,
        bits: u8,
        marker: Option<u8>,
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8], pos: usize) -> Self {
            Self { data, pos, buf: 0, bits: 0, marker: None }
        }

        #[inline]
        fn fill(&mut self) {
            while self.bits <= 24 {
                if self.marker.is_some() || self.pos >= self.data.len() {
                    // Pad end of entropy segment with 1-bits (per ITU-T T.81).
                    self.buf = (self.buf << 8) | 0xFF;
                    self.bits += 8;
                    continue;
                }
                let b = self.data[self.pos];
                self.pos += 1;
                if b == 0xFF {
                    while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                        self.pos += 1;
                    }
                    if self.pos >= self.data.len() {
                        self.marker = Some(0xD9);
                        self.buf = (self.buf << 8) | 0xFF;
                        self.bits += 8;
                        continue;
                    }
                    let next = self.data[self.pos];
                    if next == 0x00 {
                        self.pos += 1;
                        self.buf = (self.buf << 8) | 0xFF;
                        self.bits += 8;
                    } else {
                        self.marker = Some(next);
                        // Leave `pos` pointing at the marker byte after 0xFF.
                        self.buf = (self.buf << 8) | 0xFF;
                        self.bits += 8;
                    }
                } else {
                    self.buf = (self.buf << 8) | b as u32;
                    self.bits += 8;
                }
            }
        }

        #[inline]
        fn peek(&mut self, n: u8) -> u32 {
            if self.bits < n {
                self.fill();
            }
            (self.buf >> (self.bits - n)) & ((1u32 << n) - 1)
        }

        #[inline]
        fn consume(&mut self, n: u8) {
            self.bits -= n;
        }

        #[inline]
        fn read_bits(&mut self, n: u8) -> u32 {
            if n == 0 {
                return 0;
            }
            let v = self.peek(n);
            self.consume(n);
            v
        }

        #[inline]
        fn decode_huff(&mut self, tbl: &HuffTable) -> Result<u8> {
            if self.bits < 16 {
                self.fill();
            }
            let top8 = ((self.buf >> (self.bits - 8)) & 0xFF) as usize;
            let fl = tbl.fast_len[top8];
            if fl > 0 {
                self.bits -= fl;
                return Ok(tbl.fast_sym[top8]);
            }
            let mut code = 0i32;
            for len in 1..=16usize {
                if self.bits < 1 {
                    self.fill();
                }
                self.bits -= 1;
                code = (code << 1) | ((self.buf >> self.bits) & 1) as i32;
                if code <= tbl.maxcode[len] {
                    let idx = (code + tbl.valoffset[len]) as usize;
                    return tbl.symbols.get(idx).copied().ok_or_else(|| Error::new("Corrupt JPEG Huffman symbol"));
                }
            }
            bail!("Invalid JPEG Huffman code")
        }

        #[inline]
        fn receive_extend(&mut self, n: u8) -> i32 {
            if n == 0 {
                return 0;
            }
            let v = self.read_bits(n) as i32;
            let threshold = 1i32 << (n - 1);
            if v < threshold {
                v - ((1i32 << n) - 1)
            } else {
                v
            }
        }

        fn handle_restart(&mut self) {
            self.buf = 0;
            self.bits = 0;
            if let Some(m) = self.marker {
                if (0xD0..=0xD7).contains(&m) {
                    self.pos += 1;
                    self.marker = None;
                }
            } else {
                // Skip to restart marker if byte-aligned.
                while self.pos + 1 < self.data.len() {
                    if self.data[self.pos] == 0xFF {
                        let mut p = self.pos + 1;
                        while p < self.data.len() && self.data[p] == 0xFF {
                            p += 1;
                        }
                        if p < self.data.len() && (0xD0..=0xD7).contains(&self.data[p]) {
                            self.pos = p + 1;
                        }
                        break;
                    }
                    self.pos += 1;
                }
            }
        }

        /// Advance `pos` back to the start of the terminating `0xFF <marker>` after the scan.
        fn finish_scan(&mut self) -> usize {
            if self.marker.is_some() {
                // `pos` currently points at the marker byte right after `0xFF`.
                return self.pos.saturating_sub(1);
            }
            while self.pos + 1 < self.data.len() {
                if self.data[self.pos] == 0xFF {
                    let mut p = self.pos + 1;
                    while p < self.data.len() && self.data[p] == 0xFF {
                        p += 1;
                    }
                    if p < self.data.len() && self.data[p] != 0x00 {
                        return p - 1;
                    }
                    self.pos = p + 1;
                } else {
                    self.pos += 1;
                }
            }
            self.data.len()
        }
    }

    #[derive(Clone)]
    struct Component {
        id: u8,
        h: usize,
        v: usize,
        qt: usize,
        blocks_x: usize,
        blocks_y: usize,
        stride_x: usize,
    }

    fn parse_exif_orientation(app1: &[u8]) -> Option<u8> {
        if app1.len() < 14 || &app1[..6] != b"Exif\0\0" {
            return None;
        }
        let tiff = &app1[6..];
        let le = match &tiff[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return None,
        };
        let u16_at = |o: usize| -> Option<u16> {
            let s = tiff.get(o..o + 2)?;
            Some(if le { u16::from_le_bytes([s[0], s[1]]) } else { u16::from_be_bytes([s[0], s[1]]) })
        };
        let u32_at = |o: usize| -> Option<u32> {
            let s = tiff.get(o..o + 4)?;
            Some(if le { u32::from_le_bytes([s[0], s[1], s[2], s[3]]) } else { u32::from_be_bytes([s[0], s[1], s[2], s[3]]) })
        };
        if u16_at(2)? != 42 {
            return None;
        }
        let ifd = u32_at(4)? as usize;
        let count = u16_at(ifd)? as usize;
        for i in 0..count.min(512) {
            let entry = ifd.checked_add(2)?.checked_add(i * 12)?;
            if entry + 12 > tiff.len() {
                break;
            }
            if u16_at(entry)? == 0x0112 {
                let orient = u16_at(entry + 8)?;
                if (1..=8).contains(&orient) {
                    return Some(orient as u8);
                }
            }
        }
        None
    }

    /// Precomputed 1D 8-point IDCT basis: `C[x][u] = alpha(u) / 2 * cos((2x + 1) * u * pi / 16)`.
    fn idct_basis() -> &'static [[f32; 8]; 8] {
        static TABLE: std::sync::OnceLock<[[f32; 8]; 8]> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| {
            let mut t = [[0f32; 8]; 8];
            let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
            for x in 0..8 {
                for u in 0..8 {
                    let alpha = if u == 0 { inv_sqrt2 } else { 1.0 };
                    let angle = (2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0;
                    t[x][u] = (0.5 * alpha * angle.cos()) as f32;
                }
            }
            t
        })
    }

    /// Separable 8×8 dequantize + IDCT + level shift (+128) + clamp [0, 255].
    fn idct_block(coeffs: &[i16; 64], qt: &[u16; 64], out: &mut [f32; 64]) {
        let c = idct_basis();
        let mut tmp = [0f32; 64];
        // Horizontal 1D IDCT on each row.
        for row in 0..8 {
            let base = row * 8;
            let mut dq = [0f32; 8];
            let mut all_ac_zero = true;
            dq[0] = coeffs[base] as f32 * qt[base] as f32;
            for u in 1..8 {
                let v = coeffs[base + u] as f32 * qt[base + u] as f32;
                dq[u] = v;
                if v != 0.0 {
                    all_ac_zero = false;
                }
            }
            if all_ac_zero {
                let dc = dq[0] * c[0][0];
                tmp[base..base + 8].fill(dc);
            } else {
                for x in 0..8 {
                    let cx = &c[x];
                    tmp[base + x] = dq[0] * cx[0]
                        + dq[1] * cx[1]
                        + dq[2] * cx[2]
                        + dq[3] * cx[3]
                        + dq[4] * cx[4]
                        + dq[5] * cx[5]
                        + dq[6] * cx[6]
                        + dq[7] * cx[7];
                }
            }
        }
        // Vertical 1D IDCT on each column.
        for col in 0..8 {
            for y in 0..8 {
                let cy = &c[y];
                let val = tmp[col] * cy[0]
                    + tmp[8 + col] * cy[1]
                    + tmp[16 + col] * cy[2]
                    + tmp[24 + col] * cy[3]
                    + tmp[32 + col] * cy[4]
                    + tmp[40 + col] * cy[5]
                    + tmp[48 + col] * cy[6]
                    + tmp[56 + col] * cy[7];
                out[y * 8 + col] = (val + 128.0).clamp(0.0, 255.0);
            }
        }
    }

    fn refine_ac_nonzero(val: &mut i16, br: &mut BitReader<'_>, p1: i16) {
        if br.read_bits(1) != 0 {
            if *val > 0 {
                *val = val.saturating_add(p1);
            } else {
                *val = val.saturating_sub(p1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block_sequential(
        br: &mut BitReader<'_>,
        dc_tbl: &HuffTable,
        ac_tbl: &HuffTable,
        dc_pred: &mut i32,
        block: &mut [i16; 64],
    ) -> Result<()> {
        let s = br.decode_huff(dc_tbl)?;
        if s > 15 {
            bail!("Invalid JPEG DC category {s}");
        }
        let diff = br.receive_extend(s);
        *dc_pred = dc_pred.wrapping_add(diff);
        block[0] = (*dc_pred).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let mut k = 1usize;
        while k < 64 {
            let rs = br.decode_huff(ac_tbl)?;
            let r = (rs >> 4) as usize;
            let s = rs & 0x0F;
            if s == 0 {
                if r == 15 {
                    k += 16;
                } else {
                    break;
                }
            } else {
                k += r;
                if k >= 64 {
                    break;
                }
                let v = br.receive_extend(s);
                block[ZIGZAG[k]] = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                k += 1;
            }
        }
        Ok(())
    }

    fn decode_dc_first(br: &mut BitReader<'_>, dc_tbl: &HuffTable, dc_pred: &mut i32, al: u8, block: &mut [i16; 64]) -> Result<()> {
        let s = br.decode_huff(dc_tbl)?;
        if s > 15 {
            bail!("Invalid JPEG progressive DC category {s}");
        }
        let diff = br.receive_extend(s);
        *dc_pred = dc_pred.wrapping_add(diff);
        let shifted = (*dc_pred).wrapping_shl(al as u32);
        block[0] = shifted.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        Ok(())
    }

    fn decode_dc_refine(br: &mut BitReader<'_>, al: u8, block: &mut [i16; 64]) {
        if br.read_bits(1) != 0 {
            block[0] |= 1i16 << al;
        }
    }

    fn decode_ac_first(
        br: &mut BitReader<'_>,
        ac_tbl: &HuffTable,
        ss: usize,
        se: usize,
        al: u8,
        eobrun: &mut u32,
        block: &mut [i16; 64],
    ) -> Result<()> {
        if *eobrun > 0 {
            *eobrun -= 1;
            return Ok(());
        }
        let mut k = ss;
        while k <= se {
            let rs = br.decode_huff(ac_tbl)?;
            let r = (rs >> 4) as usize;
            let s = rs & 0x0F;
            if s == 0 {
                if r == 15 {
                    k += 16;
                } else {
                    let mut run = 1u32 << r;
                    if r > 0 {
                        run += br.read_bits(r as u8);
                    }
                    *eobrun = run - 1;
                    break;
                }
            } else {
                k += r;
                if k > se {
                    break;
                }
                let v = br.receive_extend(s).wrapping_shl(al as u32);
                block[ZIGZAG[k]] = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                k += 1;
            }
        }
        Ok(())
    }

    fn decode_ac_refine(
        br: &mut BitReader<'_>,
        ac_tbl: &HuffTable,
        ss: usize,
        se: usize,
        al: u8,
        eobrun: &mut u32,
        block: &mut [i16; 64],
    ) -> Result<()> {
        let p1 = 1i16 << al;
        let mut k = ss;
        if *eobrun == 0 {
            while k <= se {
                let rs = br.decode_huff(ac_tbl)?;
                let mut r = (rs >> 4) as usize;
                let s = rs & 0x0F;
                let val = if s != 0 {
                    if s != 1 {
                        bail!("Invalid JPEG progressive AC refine magnitude {s}");
                    }
                    if br.read_bits(1) != 0 { p1 } else { -p1 }
                } else if r != 15 {
                    let mut run = 1u32 << r;
                    if r > 0 {
                        run += br.read_bits(r as u8);
                    }
                    *eobrun = run;
                    break;
                } else {
                    0i16
                };
                while k <= se {
                    let c = &mut block[ZIGZAG[k]];
                    if *c != 0 {
                        refine_ac_nonzero(c, br, p1);
                    } else if r == 0 {
                        break;
                    } else {
                        r -= 1;
                    }
                    k += 1;
                }
                if val != 0 && k <= se {
                    block[ZIGZAG[k]] = val;
                }
                k += 1;
            }
        }
        if *eobrun > 0 {
            while k <= se {
                let c = &mut block[ZIGZAG[k]];
                if *c != 0 {
                    refine_ac_nonzero(c, br, p1);
                }
                k += 1;
            }
            *eobrun -= 1;
        }
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Image> {
        if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
            bail!("Not a JPEG file");
        }
        let mut qtables: [Option<[u16; 64]>; 4] = [None, None, None, None];
        let mut dc_tables: [Option<HuffTable>; 4] = [None, None, None, None];
        let mut ac_tables: [Option<HuffTable>; 4] = [None, None, None, None];
        let mut restart_interval: usize = 0;
        let mut orientation: u8 = 1;
        let mut adobe_transform: Option<u8> = None;

        let mut width: usize = 0;
        let mut height: usize = 0;
        let mut progressive = false;
        let mut components: Vec<Component> = Vec::new();
        let mut coeffs: Vec<Vec<[i16; 64]>> = Vec::new();
        let (mut hmax, mut vmax) = (1usize, 1usize);
        let (mut mcu_cols, mut mcu_rows) = (0usize, 0usize);
        let mut has_scan = false;

        let mut pos = 2usize;
        while pos < bytes.len() {
            // Find next marker (0xFF followed by non-0xFF).
            if bytes[pos] != 0xFF {
                pos += 1;
                continue;
            }
            while pos < bytes.len() && bytes[pos] == 0xFF {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }
            let marker = bytes[pos];
            pos += 1;
            if marker == 0xD9 {
                break; // EOI
            }
            if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                continue;
            }
            if pos + 2 > bytes.len() {
                bail!("Truncated JPEG marker 0x{marker:02X}");
            }
            let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            if seg_len < 2 || pos + seg_len > bytes.len() {
                bail!("Truncated JPEG segment for marker 0x{marker:02X}");
            }
            let seg = &bytes[pos + 2..pos + seg_len];
            pos += seg_len;

            match marker {
                0xE1 => {
                    if let Some(o) = parse_exif_orientation(seg) {
                        orientation = o;
                    }
                }
                0xEE => {
                    if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                        adobe_transform = Some(seg[11]);
                    }
                }
                0xDB => {
                    // DQT
                    let mut p = 0usize;
                    while p < seg.len() {
                        let pq_tq = seg[p];
                        p += 1;
                        let prec = pq_tq >> 4;
                        let tq = (pq_tq & 0x0F) as usize;
                        if tq >= 4 || prec > 1 {
                            bail!("Unsupported JPEG quantization table (prec={prec}, id={tq})");
                        }
                        let need = if prec == 0 { 64 } else { 128 };
                        if p + need > seg.len() {
                            bail!("Truncated JPEG DQT");
                        }
                        let mut qt = [0u16; 64];
                        if prec == 0 {
                            for k in 0..64 {
                                qt[ZIGZAG[k]] = seg[p + k] as u16;
                            }
                        } else {
                            for k in 0..64 {
                                qt[ZIGZAG[k]] = u16::from_be_bytes([seg[p + k * 2], seg[p + k * 2 + 1]]);
                            }
                        }
                        qtables[tq] = Some(qt);
                        p += need;
                    }
                }
                0xC4 => {
                    // DHT
                    let mut p = 0usize;
                    while p < seg.len() {
                        if p + 17 > seg.len() {
                            bail!("Truncated JPEG DHT");
                        }
                        let tc_th = seg[p];
                        p += 1;
                        let tc = tc_th >> 4;
                        let th = (tc_th & 0x0F) as usize;
                        if tc > 1 || th >= 4 {
                            bail!("Invalid JPEG Huffman table class/id ({tc}, {th})");
                        }
                        let mut counts = [0u8; 16];
                        counts.copy_from_slice(&seg[p..p + 16]);
                        p += 16;
                        let total: usize = counts.iter().map(|&c| c as usize).sum();
                        if p + total > seg.len() {
                            bail!("Truncated JPEG DHT symbols");
                        }
                        let tbl = HuffTable::build(&counts, seg[p..p + total].to_vec())?;
                        p += total;
                        if tc == 0 {
                            dc_tables[th] = Some(tbl);
                        } else {
                            ac_tables[th] = Some(tbl);
                        }
                    }
                }
                0xDD => {
                    if seg.len() < 2 {
                        bail!("Truncated JPEG DRI");
                    }
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
                0xC0..=0xC2 => {
                    if seg.len() < 6 {
                        bail!("Truncated JPEG SOF");
                    }
                    let prec = seg[0];
                    if prec != 8 {
                        bail!("Only 8-bit JPEG precision is supported natively (got {prec})");
                    }
                    progressive = marker == 0xC2;
                    height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                    width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                    let nf = seg[5] as usize;
                    if width == 0 || height == 0 || width > 16384 || height > 16384 || width.saturating_mul(height) > 100_000_000 {
                        bail!("Unsupported JPEG dimensions {width}×{height}");
                    }
                    if !(nf == 1 || nf == 3 || nf == 4) || seg.len() < 6 + nf * 3 {
                        bail!("Unsupported JPEG component count {nf}");
                    }
                    components.clear();
                    hmax = 1;
                    vmax = 1;
                    for i in 0..nf {
                        let id = seg[6 + i * 3];
                        let hv = seg[6 + i * 3 + 1];
                        let h = (hv >> 4) as usize;
                        let v = (hv & 0x0F) as usize;
                        let qt = seg[6 + i * 3 + 2] as usize;
                        if !(1..=4).contains(&h) || !(1..=4).contains(&v) || qt >= 4 {
                            bail!("Invalid JPEG sampling factor ({h}×{v}) or qt {qt}");
                        }
                        hmax = hmax.max(h);
                        vmax = vmax.max(v);
                        components.push(Component { id, h, v, qt, blocks_x: 0, blocks_y: 0, stride_x: 0 });
                    }
                    mcu_cols = width.div_ceil(hmax * 8);
                    mcu_rows = height.div_ceil(vmax * 8);
                    coeffs.clear();
                    for c in &mut components {
                        c.blocks_x = (width * c.h).div_ceil(hmax * 8);
                        c.blocks_y = (height * c.v).div_ceil(vmax * 8);
                        c.stride_x = mcu_cols * c.h;
                        let total_blocks = c.stride_x.checked_mul(mcu_rows * c.v).ok_or_else(|| Error::new("JPEG block count overflow"))?;
                        if total_blocks > 4_000_000 {
                            bail!("JPEG block count exceeds safety cap");
                        }
                        coeffs.push(vec![[0i16; 64]; total_blocks]);
                    }
                }
                0xC3..=0xCF => {
                    bail!("Unsupported JPEG frame type SOF{}", marker - 0xC0);
                }
                0xDA => {
                    // SOS
                    if components.is_empty() || seg.is_empty() {
                        bail!("JPEG SOS before SOF");
                    }
                    let ns = seg[0] as usize;
                    if ns == 0 || ns > components.len() || seg.len() < 1 + ns * 2 + 3 {
                        bail!("Invalid JPEG SOS header");
                    }
                    let mut scan_comps: Vec<(usize, usize, usize)> = Vec::with_capacity(ns);
                    for i in 0..ns {
                        let cid = seg[1 + i * 2];
                        let td_ta = seg[1 + i * 2 + 1];
                        let td = (td_ta >> 4) as usize;
                        let ta = (td_ta & 0x0F) as usize;
                        let cidx = components.iter().position(|c| c.id == cid).ok_or_else(|| Error::new("Unknown component in JPEG SOS"))?;
                        if td >= 4 || ta >= 4 {
                            bail!("Invalid JPEG Huffman selector ({td}, {ta})");
                        }
                        scan_comps.push((cidx, td, ta));
                    }
                    let ss = seg[1 + ns * 2] as usize;
                    let se = seg[1 + ns * 2 + 1] as usize;
                    let ahal = seg[1 + ns * 2 + 2];
                    let ah = ahal >> 4;
                    let al = ahal & 0x0F;
                    if ss > se || se >= 64 || al > 13 || ah > 14 {
                        bail!("Invalid JPEG scan spectral parameters (Ss={ss}, Se={se}, Ah={ah}, Al={al})");
                    }

                    let mut br = BitReader::new(bytes, pos);
                    let mut dc_pred = [0i32; 4];
                    let mut eobrun = 0u32;
                    let mut mcus_until_restart = restart_interval;

                    if !progressive {
                        if ns == 1 {
                            let (cidx, td, ta) = scan_comps[0];
                            let dc_tbl = dc_tables[td].as_ref().ok_or_else(|| Error::new("Missing JPEG DC Huffman table"))?;
                            let ac_tbl = ac_tables[ta].as_ref().ok_or_else(|| Error::new("Missing JPEG AC Huffman table"))?;
                            let (bx_n, by_n, sx) = (components[cidx].blocks_x, components[cidx].blocks_y, components[cidx].stride_x);
                            for by in 0..by_n {
                                for bx in 0..bx_n {
                                    decode_block_sequential(&mut br, dc_tbl, ac_tbl, &mut dc_pred[0], &mut coeffs[cidx][by * sx + bx])?;
                                    if restart_interval > 0 {
                                        mcus_until_restart -= 1;
                                        if mcus_until_restart == 0 {
                                            br.handle_restart();
                                            dc_pred = [0; 4];
                                            mcus_until_restart = restart_interval;
                                        }
                                    }
                                }
                            }
                        } else {
                            for my in 0..mcu_rows {
                                for mx in 0..mcu_cols {
                                    for (si, &(cidx, td, ta)) in scan_comps.iter().enumerate() {
                                        let dc_tbl = dc_tables[td].as_ref().ok_or_else(|| Error::new("Missing JPEG DC Huffman table"))?;
                                        let ac_tbl = ac_tables[ta].as_ref().ok_or_else(|| Error::new("Missing JPEG AC Huffman table"))?;
                                        let (ch, cv, sx) = (components[cidx].h, components[cidx].v, components[cidx].stride_x);
                                        for vy in 0..cv {
                                            for vx in 0..ch {
                                                let bi = (my * cv + vy) * sx + (mx * ch + vx);
                                                decode_block_sequential(&mut br, dc_tbl, ac_tbl, &mut dc_pred[si], &mut coeffs[cidx][bi])?;
                                            }
                                        }
                                    }
                                    if restart_interval > 0 {
                                        mcus_until_restart -= 1;
                                        if mcus_until_restart == 0 {
                                            br.handle_restart();
                                            dc_pred = [0; 4];
                                            mcus_until_restart = restart_interval;
                                        }
                                    }
                                }
                            }
                        }
                    } else if ss == 0 {
                        // Progressive DC scan (interleaved or single component)
                        if se != 0 {
                            bail!("Invalid progressive JPEG DC scan (Se={se})");
                        }
                        if ns == 1 {
                            let (cidx, td, _) = scan_comps[0];
                            let (bx_n, by_n, sx) = (components[cidx].blocks_x, components[cidx].blocks_y, components[cidx].stride_x);
                            for by in 0..by_n {
                                for bx in 0..bx_n {
                                    let block = &mut coeffs[cidx][by * sx + bx];
                                    if ah == 0 {
                                        let dc_tbl = dc_tables[td].as_ref().ok_or_else(|| Error::new("Missing JPEG DC Huffman table"))?;
                                        decode_dc_first(&mut br, dc_tbl, &mut dc_pred[0], al, block)?;
                                    } else {
                                        decode_dc_refine(&mut br, al, block);
                                    }
                                    if restart_interval > 0 {
                                        mcus_until_restart -= 1;
                                        if mcus_until_restart == 0 {
                                            br.handle_restart();
                                            dc_pred = [0; 4];
                                            mcus_until_restart = restart_interval;
                                        }
                                    }
                                }
                            }
                        } else {
                            for my in 0..mcu_rows {
                                for mx in 0..mcu_cols {
                                    for (si, &(cidx, td, _)) in scan_comps.iter().enumerate() {
                                        let (ch, cv, sx) = (components[cidx].h, components[cidx].v, components[cidx].stride_x);
                                        for vy in 0..cv {
                                            for vx in 0..ch {
                                                let block = &mut coeffs[cidx][(my * cv + vy) * sx + (mx * ch + vx)];
                                                if ah == 0 {
                                                    let dc_tbl = dc_tables[td].as_ref().ok_or_else(|| Error::new("Missing JPEG DC Huffman table"))?;
                                                    decode_dc_first(&mut br, dc_tbl, &mut dc_pred[si], al, block)?;
                                                } else {
                                                    decode_dc_refine(&mut br, al, block);
                                                }
                                            }
                                        }
                                    }
                                    if restart_interval > 0 {
                                        mcus_until_restart -= 1;
                                        if mcus_until_restart == 0 {
                                            br.handle_restart();
                                            dc_pred = [0; 4];
                                            mcus_until_restart = restart_interval;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Progressive AC scan (always single component per ITU-T T.81)
                        if ns != 1 {
                            bail!("Progressive JPEG AC scan must contain a single component");
                        }
                        let (cidx, _, ta) = scan_comps[0];
                        let ac_tbl = ac_tables[ta].as_ref().ok_or_else(|| Error::new("Missing JPEG AC Huffman table"))?;
                        let (bx_n, by_n, sx) = (components[cidx].blocks_x, components[cidx].blocks_y, components[cidx].stride_x);
                        for by in 0..by_n {
                            for bx in 0..bx_n {
                                let block = &mut coeffs[cidx][by * sx + bx];
                                if ah == 0 {
                                    decode_ac_first(&mut br, ac_tbl, ss, se, al, &mut eobrun, block)?;
                                } else {
                                    decode_ac_refine(&mut br, ac_tbl, ss, se, al, &mut eobrun, block)?;
                                }
                                if restart_interval > 0 {
                                    mcus_until_restart -= 1;
                                    if mcus_until_restart == 0 {
                                        br.handle_restart();
                                        eobrun = 0;
                                        mcus_until_restart = restart_interval;
                                    }
                                }
                            }
                        }
                    }

                    has_scan = true;
                    pos = br.finish_scan();
                }
                _ => {}
            }
        }

        if !has_scan || components.is_empty() || width == 0 || height == 0 {
            bail!("Incomplete JPEG image");
        }

        // Inverse DCT every component into its native plane.
        let mut planes: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(components.len());
        for (ci, comp) in components.iter().enumerate() {
            let qt = qtables[comp.qt].as_ref().ok_or_else(|| Error::new("Missing JPEG quantization table"))?;
            let pw = comp.stride_x * 8;
            let ph = mcu_rows * comp.v * 8;
            let mut plane = vec![0f32; pw * ph];
            let mut blk = [0f32; 64];
            for by in 0..mcu_rows * comp.v {
                for bx in 0..comp.stride_x {
                    idct_block(&coeffs[ci][by * comp.stride_x + bx], qt, &mut blk);
                    for y in 0..8 {
                        let dst_off = (by * 8 + y) * pw + bx * 8;
                        plane[dst_off..dst_off + 8].copy_from_slice(&blk[y * 8..y * 8 + 8]);
                    }
                }
            }
            planes.push((pw, ph, plane));
        }

        // Sample component `ci` at full-resolution `(x, y)` using bilinear chroma upsampling when subsampled.
        let sample = |ci: usize, x: usize, y: usize| -> f32 {
            let comp = &components[ci];
            let (pw, _ph, ref plane) = planes[ci];
            if comp.h == hmax && comp.v == vmax {
                return plane[y * pw + x];
            }
            let max_cx = ((width * comp.h).div_ceil(hmax)).saturating_sub(1);
            let max_cy = ((height * comp.v).div_ceil(vmax)).saturating_sub(1);
            let fx = ((x as f32 + 0.5) * comp.h as f32 / hmax as f32 - 0.5).clamp(0.0, max_cx as f32);
            let fy = ((y as f32 + 0.5) * comp.v as f32 / vmax as f32 - 0.5).clamp(0.0, max_cy as f32);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(max_cx);
            let y1 = (y0 + 1).min(max_cy);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let p00 = plane[y0 * pw + x0];
            let p10 = plane[y0 * pw + x1];
            let p01 = plane[y1 * pw + x0];
            let p11 = plane[y1 * pw + x1];
            (p00 * (1.0 - tx) + p10 * tx) * (1.0 - ty) + (p01 * (1.0 - tx) + p11 * tx) * ty
        };

        let is_rgb = components.len() == 3
            && (adobe_transform == Some(0) || (components[0].id == b'R' && components[1].id == b'G' && components[2].id == b'B'));
        let mut rgb = Vec::with_capacity(width * height * 3);
        match components.len() {
            1 => {
                for y in 0..height {
                    for x in 0..width {
                        let g = sample(0, x, y).round().clamp(0.0, 255.0);
                        rgb.extend_from_slice(&[g, g, g]);
                    }
                }
            }
            3 if is_rgb => {
                for y in 0..height {
                    for x in 0..width {
                        rgb.push(sample(0, x, y).round().clamp(0.0, 255.0));
                        rgb.push(sample(1, x, y).round().clamp(0.0, 255.0));
                        rgb.push(sample(2, x, y).round().clamp(0.0, 255.0));
                    }
                }
            }
            3 => {
                for y in 0..height {
                    for x in 0..width {
                        let yy = sample(0, x, y);
                        let cb = sample(1, x, y) - 128.0;
                        let cr = sample(2, x, y) - 128.0;
                        let r = (yy + 1.402 * cr).round().clamp(0.0, 255.0);
                        let g = (yy - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0);
                        let b = (yy + 1.772 * cb).round().clamp(0.0, 255.0);
                        rgb.extend_from_slice(&[r, g, b]);
                    }
                }
            }
            4 => {
                let ycck = adobe_transform == Some(2);
                for y in 0..height {
                    for x in 0..width {
                        let (c0, c1, c2, k) = (sample(0, x, y), sample(1, x, y), sample(2, x, y), sample(3, x, y));
                        let (c, m, yv) = if ycck {
                            let cb = c1 - 128.0;
                            let cr = c2 - 128.0;
                            (
                                (255.0 - (c0 + 1.402 * cr)).clamp(0.0, 255.0),
                                (255.0 - (c0 - 0.344136 * cb - 0.714136 * cr)).clamp(0.0, 255.0),
                                (255.0 - (c0 + 1.772 * cb)).clamp(0.0, 255.0),
                            )
                        } else {
                            (255.0 - c0, 255.0 - c1, 255.0 - c2)
                        };
                        let kf = k / 255.0;
                        let r = ((255.0 - c) * kf).round().clamp(0.0, 255.0);
                        let g = ((255.0 - m) * kf).round().clamp(0.0, 255.0);
                        let b = ((255.0 - yv) * kf).round().clamp(0.0, 255.0);
                        rgb.extend_from_slice(&[r, g, b]);
                    }
                }
            }
            _ => bail!("Unsupported JPEG component count"),
        }

        let (width, height, rgb) = apply_exif_orientation(width, height, 3, rgb, orientation);
        Ok(Image { width, height, rgb })
    }
}

#[cfg(target_os = "macos")]
mod mac {
    //! ImageIO decodes the file; Core Graphics draws it into an 8-bit RGBA bitmap in sRGB,
    //! honoring `kCGImagePropertyOrientation` EXIF rotation.

    use std::ffi::c_void;
    use std::path::Path;

    use modeldive_core::{bail, Result};

    type CFTypeRef = *const c_void;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFURLCreateFromFileSystemRepresentation(allocator: CFTypeRef, path: *const u8, len: isize, directory: u8) -> CFTypeRef;
        fn CFDictionaryGetValue(dict: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
        fn CFNumberGetValue(number: CFTypeRef, kind: isize, value_ptr: *mut c_void) -> u8;
        fn CFRelease(object: CFTypeRef);
    }

    #[link(name = "ImageIO", kind = "framework")]
    extern "C" {
        static kCGImagePropertyOrientation: CFTypeRef;
        fn CGImageSourceCreateWithURL(url: CFTypeRef, options: CFTypeRef) -> CFTypeRef;
        fn CGImageSourceCopyPropertiesAtIndex(source: CFTypeRef, index: usize, options: CFTypeRef) -> CFTypeRef;
        fn CGImageSourceCreateImageAtIndex(source: CFTypeRef, index: usize, options: CFTypeRef) -> CFTypeRef;
    }

    #[repr(C)]
    struct Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        static kCGColorSpaceSRGB: CFTypeRef;
        fn CGColorSpaceCreateWithName(name: CFTypeRef) -> CFTypeRef;
        fn CGImageGetWidth(image: CFTypeRef) -> usize;
        fn CGImageGetHeight(image: CFTypeRef) -> usize;
        fn CGBitmapContextCreate(data: *mut c_void, width: usize, height: usize, bits: usize, row_bytes: usize, space: CFTypeRef, info: u32) -> CFTypeRef;
        fn CGContextSetRGBFillColor(context: CFTypeRef, r: f64, g: f64, b: f64, a: f64);
        fn CGContextFillRect(context: CFTypeRef, rect: Rect);
        fn CGContextDrawImage(context: CFTypeRef, rect: Rect, image: CFTypeRef);
    }

    /// kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big: bytes R, G, B, A.
    const RGBA: u32 = 1 | (4 << 12);
    /// kCFNumberSInt32Type
    const CF_NUMBER_SINT32: isize = 3;

    pub fn load(path: &Path) -> Result<super::Image> {
        let (width, height, pixels) = rgba(path, true)?;
        let rgb = pixels.chunks_exact(4).flat_map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
        Ok(super::Image { width, height, rgb })
    }

    /// The picture's alpha channel (255 where opaque).
    pub fn alpha(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
        let (w, h, pixels) = rgba(path, false)?;
        Ok((w, h, pixels.chunks_exact(4).map(|p| p[3]).collect()))
    }

    fn rgba(path: &Path, white: bool) -> Result<(usize, usize, Vec<u8>)> {
        use std::os::unix::ffi::OsStrExt;
        let bytes = path.as_os_str().as_bytes();
        unsafe {
            let url = CFURLCreateFromFileSystemRepresentation(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize, 0);
            if url.is_null() {
                bail!("Could not make a file URL for {}", path.display());
            }
            let source = CGImageSourceCreateWithURL(url, std::ptr::null());
            CFRelease(url);
            if source.is_null() {
                bail!("macOS could not open {} as a picture", path.display());
            }
            let mut orient: u8 = 1;
            let props = CGImageSourceCopyPropertiesAtIndex(source, 0, std::ptr::null());
            if !props.is_null() {
                let val = CFDictionaryGetValue(props, kCGImagePropertyOrientation);
                if !val.is_null() {
                    let mut o = 1i32;
                    if CFNumberGetValue(val, CF_NUMBER_SINT32, &mut o as *mut i32 as *mut c_void) != 0 && (1..=8).contains(&o) {
                        orient = o as u8;
                    }
                }
                CFRelease(props);
            }
            let image = CGImageSourceCreateImageAtIndex(source, 0, std::ptr::null());
            CFRelease(source);
            if image.is_null() {
                bail!("macOS could not decode {}", path.display());
            }
            let (width, height) = (CGImageGetWidth(image), CGImageGetHeight(image));
            let Some(pixel_count) = width.checked_mul(height) else {
                CFRelease(image);
                bail!("{} is {width} × {height} pixels, which cannot be read", path.display());
            };
            if width == 0 || height == 0 || pixel_count > 400_000_000 {
                CFRelease(image);
                bail!("{} is {width} × {height} pixels, which cannot be read", path.display());
            }
            let (Some(byte_len), Some(row_bytes)) = (pixel_count.checked_mul(4), width.checked_mul(4)) else {
                CFRelease(image);
                bail!("{} is {width} × {height} pixels, which cannot be read", path.display());
            };
            let mut pixels = vec![0u8; byte_len];
            let space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            if space.is_null() {
                CFRelease(image);
                bail!("Could not create sRGB color space for {}", path.display());
            }
            let context = CGBitmapContextCreate(pixels.as_mut_ptr() as *mut c_void, width, height, 8, row_bytes, space, RGBA);
            CFRelease(space);
            if context.is_null() {
                CFRelease(image);
                bail!("Could not make a bitmap for {}", path.display());
            }
            let all = || Rect { x: 0.0, y: 0.0, width: width as f64, height: height as f64 };
            // White underneath, so transparent parts come out white.
            if white {
                CGContextSetRGBFillColor(context, 1.0, 1.0, 1.0, 1.0);
                CGContextFillRect(context, all());
            }
            CGContextDrawImage(context, all(), image);
            CFRelease(context);
            CFRelease(image);
            Ok(super::apply_exif_orientation(width, height, 4, pixels, orient))
        }
    }
}

#[cfg(windows)]
mod win {
    //! Zero-dependency Windows Imaging Component (`windowscodecs.dll` / `ole32.dll`) decoder for
    //! WebP, GIF, TIFF, BMP, HEIC, 16-bit/interlaced PNG, and exotic JPEG files on Windows.

    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use modeldive_core::{bail, Result};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        d1: u32,
        d2: u16,
        d3: u16,
        d4: [u8; 8],
    }

    const CLSID_WIC_IMAGING_FACTORY: Guid = Guid { d1: 0xCACAF262, d2: 0x9370, d3: 0x4615, d4: [0xA1, 0x3B, 0x9F, 0x55, 0x39, 0xDA, 0x4C, 0x0A] };
    const IID_IWIC_IMAGING_FACTORY: Guid = Guid { d1: 0xEC5EC8A9, d2: 0xC395, d3: 0x4314, d4: [0x9C, 0x77, 0x54, 0xD7, 0xA9, 0x35, 0xFF, 0x70] };
    const GUID_WIC_PIXEL_FORMAT_32BPP_RGBA: Guid =
        Guid { d1: 0xF5C7AD2D, d2: 0x6A8D, d3: 0x43DD, d4: [0xA7, 0xA8, 0xA2, 0x99, 0x35, 0x26, 0x1A, 0xE9] };

    const CLSCTX_INPROC_SERVER: u32 = 1;
    const GENERIC_READ: u32 = 0x8000_0000;
    const COINIT_MULTITHREADED: u32 = 0;

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(clsid: *const Guid, outer: *mut c_void, clsctx: u32, riid: *const Guid, ppv: *mut *mut c_void) -> i32;
    }

    #[repr(C)]
    struct ComObj {
        vtbl: *const *const c_void,
    }

    unsafe fn release(ptr: *mut c_void) {
        if !ptr.is_null() {
            let vtbl = (*(ptr as *const ComObj)).vtbl;
            let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
            f(ptr);
        }
    }

    struct ComGuard(bool);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct ObjGuard(*mut c_void);
    impl Drop for ObjGuard {
        fn drop(&mut self) {
            unsafe { release(self.0) };
        }
    }

    pub fn load(path: &Path) -> Result<super::Image> {
        let (width, height, rgba) = decode_rgba(path)?;
        let mut rgb = Vec::with_capacity(width * height * 3);
        for p in rgba.chunks_exact(4) {
            if p[3] == 255 {
                rgb.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32]);
            } else {
                let a = p[3] as f32 / 255.0;
                let inv = 255.0 * (1.0 - a);
                rgb.extend_from_slice(&[p[0] as f32 * a + inv, p[1] as f32 * a + inv, p[2] as f32 * a + inv]);
            }
        }
        Ok(super::Image { width, height, rgb })
    }

    pub fn alpha(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
        let (w, h, rgba) = decode_rgba(path)?;
        Ok((w, h, rgba.chunks_exact(4).map(|p| p[3]).collect()))
    }

    fn decode_rgba(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        unsafe {
            let hr_init = CoInitializeEx(std::ptr::null_mut(), COINIT_MULTITHREADED);
            // S_OK (0) or S_FALSE (1) require matching CoUninitialize; RPC_E_CHANGED_MODE (0x80010106) means already initialized.
            let _com = ComGuard(hr_init == 0 || hr_init == 1);
            if hr_init < 0 && hr_init != -2147417850_i32 {
                bail!("Windows COM initialization failed (0x{:08X})", hr_init as u32);
            }

            let mut factory: *mut c_void = std::ptr::null_mut();
            let hr = CoCreateInstance(&CLSID_WIC_IMAGING_FACTORY, std::ptr::null_mut(), CLSCTX_INPROC_SERVER, &IID_IWIC_IMAGING_FACTORY, &mut factory);
            if hr < 0 || factory.is_null() {
                bail!("Windows WIC factory unavailable (0x{:08X})", hr as u32);
            }
            let _fg = ObjGuard(factory);

            // IWICImagingFactory::CreateDecoderFromFilename (vtable slot 3)
            let mut decoder: *mut c_void = std::ptr::null_mut();
            let f_vtbl = (*(factory as *const ComObj)).vtbl;
            let create_decoder: unsafe extern "system" fn(*mut c_void, *const u16, *const Guid, u32, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(*f_vtbl.add(3));
            let hr = create_decoder(factory, wide.as_ptr(), std::ptr::null(), GENERIC_READ, 0, &mut decoder);
            if hr < 0 || decoder.is_null() {
                bail!("Windows WIC could not open {} (0x{:08X})", path.display(), hr as u32);
            }
            let _dg = ObjGuard(decoder);

            // IWICBitmapDecoder::GetFrame (vtable slot 13)
            let mut frame: *mut c_void = std::ptr::null_mut();
            let d_vtbl = (*(decoder as *const ComObj)).vtbl;
            let get_frame: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 = std::mem::transmute(*d_vtbl.add(13));
            let hr = get_frame(decoder, 0, &mut frame);
            if hr < 0 || frame.is_null() {
                bail!("Windows WIC could not decode frame of {} (0x{:08X})", path.display(), hr as u32);
            }
            let _frg = ObjGuard(frame);

            // IWICBitmapSource::GetSize (vtable slot 3)
            let (mut w, mut h) = (0u32, 0u32);
            let fr_vtbl = (*(frame as *const ComObj)).vtbl;
            let get_size: unsafe extern "system" fn(*mut c_void, *mut u32, *mut u32) -> i32 = std::mem::transmute(*fr_vtbl.add(3));
            let hr = get_size(frame, &mut w, &mut h);
            if hr < 0 {
                bail!("Windows WIC could not read dimensions of {}", path.display());
            }
            let (width, height) = (w as usize, h as usize);
            let Some(pixel_count) = width.checked_mul(height) else {
                bail!("{} dimensions overflow", path.display());
            };
            if width == 0 || height == 0 || pixel_count > 400_000_000 {
                bail!("{} is {width} × {height} pixels, which cannot be read", path.display());
            }
            let Some(stride) = width.checked_mul(4).and_then(|s| u32::try_from(s).ok()) else {
                bail!("{} stride overflows", path.display());
            };
            let Some(buf_len) = pixel_count.checked_mul(4).and_then(|b| u32::try_from(b).ok()) else {
                bail!("{} buffer overflows", path.display());
            };

            // IWICImagingFactory::CreateFormatConverter (vtable slot 10)
            let mut conv: *mut c_void = std::ptr::null_mut();
            let create_conv: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 = std::mem::transmute(*f_vtbl.add(10));
            let hr = create_conv(factory, &mut conv);
            if hr < 0 || conv.is_null() {
                bail!("Windows WIC could not create format converter (0x{:08X})", hr as u32);
            }
            let _cg = ObjGuard(conv);

            // IWICFormatConverter::Initialize (vtable slot 8)
            let c_vtbl = (*(conv as *const ComObj)).vtbl;
            let init_conv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const Guid, u32, *mut c_void, f64, u32) -> i32 =
                std::mem::transmute(*c_vtbl.add(8));
            let hr = init_conv(conv, frame, &GUID_WIC_PIXEL_FORMAT_32BPP_RGBA, 0, std::ptr::null_mut(), 0.0, 0);
            if hr < 0 {
                bail!("Windows WIC format conversion failed for {} (0x{:08X})", path.display(), hr as u32);
            }

            // IWICBitmapSource::CopyPixels (vtable slot 7)
            let mut pixels = vec![0u8; buf_len as usize];
            let copy_pixels: unsafe extern "system" fn(*mut c_void, *const c_void, u32, u32, *mut u8) -> i32 = std::mem::transmute(*c_vtbl.add(7));
            let hr = copy_pixels(conv, std::ptr::null(), stride, buf_len, pixels.as_mut_ptr());
            if hr < 0 {
                bail!("Windows WIC pixel copy failed for {} (0x{:08X})", path.display(), hr as u32);
            }
            Ok((width, height, pixels))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_png(w: u32, h: u32, kind: u8, rows: &[u8]) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut c = !0u32;
            for &b in data {
                c ^= b as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
                }
            }
            !c
        }
        fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            let s = out.len();
            out.extend_from_slice(tag);
            out.extend_from_slice(body);
            out.extend_from_slice(&crc32(&out[s..]).to_be_bytes());
        }
        let mut z = vec![0x78, 0x01, 0x01];
        let len = rows.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(rows);
        let (mut a, mut b) = (1u32, 0u32);
        for &x in rows {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());
        let mut out = PNG_SIG.to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, kind, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &z);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn native_png_decoder_handles_rgba_and_alpha() {
        // 2x1 RGBA PNG: pixel 0 = opaque red, pixel 1 = transparent black (composites to white).
        let png = make_png(2, 1, 6, &[0, 220, 40, 30, 255, 0, 0, 0, 0]);
        let (w, h, rgba) = read_png_rgba(&png).expect("read_png_rgba");
        assert_eq!((w, h), (2, 1));
        assert_eq!(&rgba, &[220, 40, 30, 255, 0, 0, 0, 0]);
        let img = read_png(&png).expect("read_png");
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.rgb, vec![220.0, 40.0, 30.0, 255.0, 255.0, 255.0]);
        assert!(read_png(b"not a png").is_err());
    }

    fn make_png_with_trns(w: u32, h: u32, kind: u8, rows: &[u8], trns: &[u8]) -> Vec<u8> {
        let base = make_png(w, h, kind, rows);
        // Splice a tRNS chunk right after IHDR (8 sig + 25 IHDR = 33).
        let mut out = base[..33].to_vec();
        let mut crc = !0u32;
        let mut chunk_data = b"tRNS".to_vec();
        chunk_data.extend_from_slice(trns);
        for &b in &chunk_data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        out.extend_from_slice(&(trns.len() as u32).to_be_bytes());
        out.extend_from_slice(&chunk_data);
        out.extend_from_slice(&(!crc).to_be_bytes());
        out.extend_from_slice(&base[33..]);
        out
    }

    #[test]
    fn native_png_trns_grey_and_rgb() {
        // Color type 0 (greyscale): grey 42 is transparent, grey 100 is opaque.
        let g = make_png_with_trns(2, 1, 0, &[0, 42, 100], &[0, 42]);
        let (_, _, rgba) = read_png_rgba(&g).unwrap();
        assert_eq!(rgba, vec![42, 42, 42, 0, 100, 100, 100, 255]);
        // Color type 2 (RGB): (10, 20, 30) is transparent, (10, 20, 31) is opaque.
        let r = make_png_with_trns(2, 1, 2, &[0, 10, 20, 30, 10, 20, 31], &[0, 10, 0, 20, 0, 30]);
        let (_, _, rgba) = read_png_rgba(&r).unwrap();
        assert_eq!(rgba, vec![10, 20, 30, 0, 10, 20, 31, 255]);
    }

    fn make_minimal_jpeg(progressive: bool, orient: Option<u8>) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        if let Some(o) = orient {
            // APP1 Exif header (little-endian TIFF, 1 IFD entry: tag 0x0112 = o)
            let mut app1 = b"Exif\0\0II".to_vec();
            app1.extend_from_slice(&42u16.to_le_bytes());
            app1.extend_from_slice(&8u32.to_le_bytes());
            app1.extend_from_slice(&1u16.to_le_bytes());
            app1.extend_from_slice(&0x0112u16.to_le_bytes());
            app1.extend_from_slice(&3u16.to_le_bytes());
            app1.extend_from_slice(&1u32.to_le_bytes());
            app1.extend_from_slice(&(o as u16).to_le_bytes());
            app1.extend_from_slice(&0u16.to_le_bytes());
            app1.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&[0xFF, 0xE1]);
            out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(&app1);
        }
        // DQT table 0: all 1s
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend(std::iter::repeat_n(1u8, 64));
        // SOF0 or SOF2: 2x1 grayscale (1 component, 1x1 sampling)
        out.extend_from_slice(&[0xFF, if progressive { 0xC2 } else { 0xC0 }, 0x00, 11, 8, 0, 1, 0, 2, 1, 1, 0x11, 0]);
        // DHT DC table 0: code '0' -> 0, code '1' -> 6 (DC diff category 6)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 21, 0x00, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x06]);
        // DHT AC table 0: code '0' -> 0x00 (EOB), code '1' -> 0x01 (run 0, cat 1)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 21, 0x10, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x01]);
        if !progressive {
            // SOS: DC = +64 (cat 6: code '1', 6 bits '100000' -> +32? Wait: for 6 bits, '100000'=32, DC*c00*c00 = 32*(1/8)*8? No: 1D c00 = 1/(2*sqrt2), 2D = 1/8, so DC=320 -> +40 -> 168. With cat 6, '111111' = 63 -> 63/8 = +7.875 -> 136).
            // Bits: '1' (cat 6) + '111111' (+63) + '0' (AC EOB) = 1111_1110 = 0xFE
            out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0, 0xFE]);
        } else {
            // Progressive DC first scan (Al=1): '1' (cat 6) + '100000' (+32, shifted <<1 = +64 -> 128 + 8 = 136), padded 1s = 1100_0001 = 0xC1
            out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0x01, 0xC1]);
            // Progressive DC refine scan (Ah=1, Al=0): bit '0' -> stays +64; 0x7F
            out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0x10, 0x7F]);
            // Progressive AC first scan (Ss=1..Se=63, Al=0): EOB ('0') -> 0x7F
            out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 1, 63, 0x00, 0x7F]);
        }
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn native_jpeg_baseline_progressive_and_exif() {
        let base = read_jpeg(&make_minimal_jpeg(false, None)).expect("baseline jpeg");
        assert_eq!((base.width, base.height), (2, 1));
        assert!((base.rgb[0] - 136.0).abs() <= 1.0);

        let prog = read_jpeg(&make_minimal_jpeg(true, None)).expect("progressive jpeg");
        assert_eq!((prog.width, prog.height), (2, 1));
        assert!((prog.rgb[0] - 136.0).abs() <= 1.0);

        // EXIF orientation 6 rotates 2x1 -> 1x2.
        let rot = read_jpeg(&make_minimal_jpeg(false, Some(6))).expect("exif rotated jpeg");
        assert_eq!((rot.width, rot.height), (1, 2));
        assert!(read_jpeg(b"not a jpeg").is_err());
    }
}
