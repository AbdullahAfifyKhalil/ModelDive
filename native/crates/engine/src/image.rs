//! Reading pictures as RGB values, and resizing them the way image processors do.
//!
//! Binary PPM (P6) and 8-bit PNG files are decoded natively by our own zero-dependency code on
//! every platform (macOS, Windows, and Linux). On macOS, additional formats ImageIO knows (JPEG,
//! HEIC, TIFF, GIF, WebP, 16-bit/interlaced PNG...) are also decoded through ImageIO and drawn
//! into an sRGB bitmap. Transparent pixels are laid over white, as transformers' image processors
//! do.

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
            #[cfg(not(target_os = "macos"))]
            Err(e) => return Err(e),
        }
    }
    #[cfg(target_os = "macos")]
    {
        mac::load(path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("{} is not a PNG or PPM file; other picture formats are read through macOS", path.display())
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
            #[cfg(not(target_os = "macos"))]
            Err(e) => return Err(e),
        }
    }
    #[cfg(target_os = "macos")]
    {
        mac::alpha(path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("Reading the transparency of {} requires a PNG file or macOS", path.display())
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
    let mut rgba = Vec::with_capacity(w * h * 4);
    for p in rows.chunks_exact(channels) {
        let px = match kind {
            0 => [p[0], p[0], p[0], 255],
            2 => [p[0], p[1], p[2], 255],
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

#[cfg(target_os = "macos")]
mod mac {
    //! ImageIO decodes the file; Core Graphics draws it into an 8-bit RGBA bitmap in sRGB.

    use std::ffi::c_void;
    use std::path::Path;

    use modeldive_core::{bail, Result};

    type CFTypeRef = *const c_void;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFURLCreateFromFileSystemRepresentation(allocator: CFTypeRef, path: *const u8, len: isize, directory: u8) -> CFTypeRef;
        fn CFRelease(object: CFTypeRef);
    }

    #[link(name = "ImageIO", kind = "framework")]
    extern "C" {
        fn CGImageSourceCreateWithURL(url: CFTypeRef, options: CFTypeRef) -> CFTypeRef;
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
}
