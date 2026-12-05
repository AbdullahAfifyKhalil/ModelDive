//! Reading pictures as RGB values, and resizing them the way image processors do.
//!
//! On macOS any format ImageIO knows (JPEG, PNG, HEIC, TIFF, GIF, WebP...) is decoded through its
//! C interface and drawn into an sRGB bitmap. Transparent pixels are laid over white, as
//! transformers' image processors do. Binary PPM files (P6) are read by our own code everywhere.

use std::path::Path;

use modeldive_core::{bail, Error, Result};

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
    let mut head = [0u8; 2];
    {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| Error::new(format!("Could not open {}: {e}", path.display())))?;
        let _ = f.read(&mut head);
    }
    if &head == b"P6" {
        return read_ppm(&std::fs::read(path)?);
    }
    #[cfg(target_os = "macos")]
    {
        mac::load(path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("{} is not a PPM file; other picture formats are read through macOS", path.display())
    }
}

/// A picture's alpha channel (255 = opaque), for masks drawn as transparency.
pub fn alpha(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
    #[cfg(target_os = "macos")]
    {
        mac::alpha(path)
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("Reading the transparency of {} needs macOS", path.display())
    }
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
