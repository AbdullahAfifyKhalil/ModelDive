//! Pictures and sounds for the data toolkit: 8-bit images (PNG, PPM/PGM read and PNG written by
//! our own code; every other format through a decoder the app registers — ImageIO on macOS, via
//! the engine) and multi-channel audio (WAV read and written here; other formats through the
//! registered decoder). Also the hook for text / image encoders used by embedding near-dups.

use std::path::Path;
use std::sync::OnceLock;

use crate::{bail, Error, Result};

/// An 8-bit picture: `w × h` pixels, `c` channels (1 gray, 3 RGB, 4 RGBA), row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub px: Vec<u8>,
}

impl Img {
    pub fn new(w: usize, h: usize, c: usize) -> Img {
        Img { w, h, c, px: vec![0; w * h * c] }
    }
    pub fn at(&self, x: usize, y: usize, ch: usize) -> u8 {
        self.px[(y * self.w + x) * self.c + ch]
    }
}

/// Sound: one vector of samples (−1..1) per channel, all at `rate` Hz.
#[derive(Debug, Clone, PartialEq)]
pub struct Sound {
    pub rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl Sound {
    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn seconds(&self) -> f64 {
        self.len() as f64 / self.rate.max(1) as f64
    }
}

/// Decoders and encoders the app provides (the core has no OS frameworks or models).
pub struct Hooks {
    /// Any picture file → RGB pixels.
    pub image: fn(&Path) -> Result<Img>,
    /// Any sound file → mono samples and their rate.
    pub audio: fn(&Path) -> Result<Sound>,
    /// Embed texts (or picture paths when `images`) with the encoder at `model`.
    pub embed: fn(model: &Path, items: &[String], images: bool) -> Result<Vec<Vec<f32>>>,
}

static HOOKS: OnceLock<Hooks> = OnceLock::new();

/// Register the app's decoders (first call wins).
pub fn set_hooks(h: Hooks) {
    let _ = HOOKS.set(h);
}

pub fn hooks() -> Option<&'static Hooks> {
    HOOKS.get()
}

/// Embed with the registered encoder.
pub fn embed(model: &Path, items: &[String], images: bool) -> Result<Vec<Vec<f32>>> {
    match hooks() {
        Some(h) => (h.embed)(model, items, images),
        None => bail!("No encoder is available here (embedding needs the app or the CLI)"),
    }
}

// ---------------------------------------------------------------- images

pub fn read_image(path: &Path) -> Result<Img> {
    let bytes = std::fs::read(path).map_err(|e| Error::new(format!("Could not read {}: {e}", path.display())))?;
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        if let Ok(i) = decode_png(&bytes) {
            return Ok(i);
        }
    }
    if bytes.starts_with(b"P5") || bytes.starts_with(b"P6") {
        return decode_pnm(&bytes);
    }
    match hooks() {
        Some(h) => (h.image)(path),
        None => bail!("{} is not PNG or PPM, and no other picture decoder is available here", path.display()),
    }
}

/// Binary PGM (P5) / PPM (P6), 8-bit.
pub fn decode_pnm(b: &[u8]) -> Result<Img> {
    let c = if b.starts_with(b"P5") { 1 } else { 3 };
    let mut pos = 2;
    let mut nums = [0usize; 3];
    for n in nums.iter_mut() {
        loop {
            while pos < b.len() && b[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < b.len() && b[pos] == b'#' {
                while pos < b.len() && b[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        let start = pos;
        while pos < b.len() && b[pos].is_ascii_digit() {
            pos += 1;
        }
        *n = std::str::from_utf8(&b[start..pos]).ok().and_then(|t| t.parse().ok()).ok_or_else(|| Error::new("Bad PNM header".to_string()))?;
    }
    pos += 1;
    let [w, h, max] = nums;
    if max != 255 {
        bail!("Only 8-bit PNM is supported");
    }
    let need = w * h * c;
    if b.len() < pos + need {
        bail!("PNM data is short");
    }
    Ok(Img { w, h, c, px: b[pos..pos + need].to_vec() })
}

pub fn encode_pnm(i: &Img) -> Vec<u8> {
    let rgb = if i.c == 1 { i.clone() } else { to_rgb(i) };
    let mut out = format!("{}\n{} {}\n255\n", if rgb.c == 1 { "P5" } else { "P6" }, rgb.w, rgb.h).into_bytes();
    out.extend_from_slice(&rgb.px);
    out
}

/// Drop alpha (over white, as image processors do) / expand gray.
pub fn to_rgb(i: &Img) -> Img {
    match i.c {
        3 => i.clone(),
        1 => Img { w: i.w, h: i.h, c: 3, px: i.px.iter().flat_map(|&v| [v, v, v]).collect() },
        2 => Img { w: i.w, h: i.h, c: 3, px: i.px.chunks(2).flat_map(|p| { let v = over_white(p[0], p[1]); [v, v, v] }).collect() },
        _ => Img { w: i.w, h: i.h, c: 3, px: i.px.chunks(4).flat_map(|p| [over_white(p[0], p[3]), over_white(p[1], p[3]), over_white(p[2], p[3])]).collect() },
    }
}

fn over_white(v: u8, a: u8) -> u8 {
    ((v as u32 * a as u32 + 255 * (255 - a as u32) + 127) / 255) as u8
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Non-interlaced PNG, 8-bit gray / gray+alpha / RGB / RGBA / palette (and 16-bit, kept as the
/// high byte).
pub fn decode_png(b: &[u8]) -> Result<Img> {
    let mut pos = 8;
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut idat = Vec::new();
    let mut palette: Vec<u8> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    while pos + 8 <= b.len() {
        let len = be32(&b[pos..]) as usize;
        let kind = &b[pos + 4..pos + 8];
        let Some(body_end) = pos.checked_add(8).and_then(|v| v.checked_add(len)) else {
            bail!("PNG chunk length overflow");
        };
        let body = b.get(pos + 8..body_end).ok_or_else(|| Error::new("PNG is cut short".to_string()))?;
        match kind {
            b"IHDR" => {
                if body.len() < 13 {
                    bail!("PNG IHDR chunk is too short");
                }
                w = be32(body) as usize;
                h = be32(&body[4..]) as usize;
                depth = body[8];
                ctype = body[9];
                interlace = body[12];
            }
            b"PLTE" => palette = body.to_vec(),
            b"tRNS" => trns = body.to_vec(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos = match body_end.checked_add(4) {
            Some(p) => p,
            None => break,
        };
    }
    if interlace != 0 || !(depth == 8 || depth == 16) {
        bail!("PNG: only non-interlaced 8/16-bit images are read natively");
    }
    let chans = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => bail!("PNG colour type {ctype}"),
    };
    const MAX_PNG_BYTES: usize = 128 * 1024 * 1024;
    let bpp = chans * depth as usize / 8;
    let stride = w.checked_mul(bpp).ok_or_else(|| Error::new("PNG dimensions overflow"))?;
    let expected_raw = stride.checked_add(1).and_then(|s| s.checked_mul(h)).ok_or_else(|| Error::new("PNG dimensions overflow"))?;
    let out_len = stride.checked_mul(h).ok_or_else(|| Error::new("PNG dimensions overflow"))?;
    if expected_raw > MAX_PNG_BYTES || out_len > MAX_PNG_BYTES {
        bail!("PNG decoded size exceeds 128 MiB limit");
    }
    if idat.len() < 2 {
        bail!("PNG has no image data");
    }
    let raw = crate::readers::inflate::inflate_max(&idat[2..], expected_raw, MAX_PNG_BYTES)?;
    if raw.len() < expected_raw {
        bail!("PNG data is short");
    }
    let mut out = vec![0u8; out_len];
    for y in 0..h {
        let f = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let a = if x >= bpp { out[y * stride + x - bpp] } else { 0 } as i32;
            let up = if y > 0 { out[(y - 1) * stride + x] } else { 0 } as i32;
            let ul = if y > 0 && x >= bpp { out[(y - 1) * stride + x - bpp] } else { 0 } as i32;
            let v = src[x] as i32
                + match f {
                    1 => a,
                    2 => up,
                    3 => (a + up) / 2,
                    4 => {
                        let p = a + up - ul;
                        let (pa, pb, pc) = ((p - a).abs(), (p - up).abs(), (p - ul).abs());
                        if pa <= pb && pa <= pc { a } else if pb <= pc { up } else { ul }
                    }
                    _ => 0,
                };
            out[y * stride + x] = v as u8;
        }
    }
    let out: Vec<u8> = if depth == 16 { out.chunks(2).map(|p| p[0]).collect() } else { out };
    if ctype == 3 {
        let alpha = !trns.is_empty();
        let c = if alpha { 4 } else { 3 };
        let mut px = Vec::with_capacity(w * h * c);
        for &i in &out {
            let i = i as usize;
            px.extend_from_slice(palette.get(i * 3..i * 3 + 3).unwrap_or(&[0, 0, 0]));
            if alpha {
                px.push(*trns.get(i).unwrap_or(&255));
            }
        }
        return Ok(Img { w, h, c, px });
    }
    Ok(Img { w, h, c: chans, px: out })
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in d.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// PNG with stored (uncompressed) deflate blocks — larger than a compressor's, read by everyone.
pub fn encode_png(i: &Img) -> Vec<u8> {
    let ctype = match i.c {
        1 => 0,
        2 => 4,
        3 => 2,
        _ => 6,
    };
    let stride = i.w * i.c;
    let mut raw = Vec::with_capacity((stride + 1) * i.h);
    for y in 0..i.h {
        raw.push(0);
        raw.extend_from_slice(&i.px[y * stride..(y + 1) * stride]);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (k, bl) in blocks.iter().enumerate() {
        z.push(u8::from(k + 1 == blocks.len()));
        let n = bl.len() as u16;
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(bl);
    }
    if blocks.is_empty() {
        z.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], body: &[u8]| {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let mut c = kind.to_vec();
        c.extend_from_slice(body);
        out.extend_from_slice(&c);
        out.extend_from_slice(&crate::readers::zip::crc32(&c).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(i.w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(i.h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, ctype, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    out
}

pub fn write_image(i: &Img, path: &Path) -> Result<()> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let bytes = if ext == "ppm" || ext == "pgm" { encode_pnm(i) } else { encode_png(i) };
    std::fs::write(path, bytes).map_err(|e| Error::new(format!("Could not write {}: {e}", path.display())))
}

// ---------------------------------------------------------------- sound

pub fn read_sound(path: &Path) -> Result<Sound> {
    let bytes = std::fs::read(path).map_err(|e| Error::new(format!("Could not read {}: {e}", path.display())))?;
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav(&bytes);
    }
    match hooks() {
        Some(h) => (h.audio)(path),
        None => bail!("{} is not WAV, and no other sound decoder is available here", path.display()),
    }
}

/// WAV, every channel kept: 8/16/24/32-bit PCM, 32/64-bit float, plain or extensible.
pub fn decode_wav(b: &[u8]) -> Result<Sound> {
    let mut pos = 12;
    let mut fmt: Option<(u16, usize, u32, usize)> = None;
    let mut data: &[u8] = &[];
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let len = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
        let body = &b[pos + 8..(pos + 8 + len).min(b.len())];
        if id == b"fmt " && body.len() >= 16 {
            let mut tag = u16::from_le_bytes([body[0], body[1]]);
            if tag == 0xfffe && body.len() >= 26 {
                tag = u16::from_le_bytes([body[24], body[25]]);
            }
            fmt = Some((tag, u16::from_le_bytes([body[2], body[3]]) as usize, u32::from_le_bytes([body[4], body[5], body[6], body[7]]), u16::from_le_bytes([body[14], body[15]]) as usize));
        } else if id == b"data" {
            data = body;
        }
        pos += 8 + len + (len & 1);
    }
    let (tag, ch, rate, bits) = fmt.ok_or_else(|| Error::new("WAV has no format chunk".to_string()))?;
    let width = bits / 8;
    if ch == 0 || width == 0 {
        bail!("WAV format is empty");
    }
    let frames = data.len() / (width * ch);
    let mut channels = vec![Vec::with_capacity(frames); ch];
    for f in 0..frames {
        for (c, out) in channels.iter_mut().enumerate() {
            let s = &data[(f * ch + c) * width..(f * ch + c + 1) * width];
            let v = match (tag, bits) {
                (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (1, 24) => ((i32::from_le_bytes([0, s[0], s[1], s[2]])) >> 8) as f32 / 8_388_608.0,
                (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 64) => f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32,
                _ => bail!("WAV sample format {tag} with {bits} bits is not supported"),
            };
            out.push(v);
        }
    }
    Ok(Sound { rate, channels })
}

/// 16-bit PCM WAV (`float` = 32-bit float instead).
pub fn encode_wav(s: &Sound, float: bool) -> Vec<u8> {
    let ch = s.channels.len().max(1);
    let width = if float { 4 } else { 2 };
    let n = s.len();
    let mut out = Vec::with_capacity(44 + n * ch * width);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + n * ch * width) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(if float { 3u16 } else { 1 }).to_le_bytes());
    out.extend_from_slice(&(ch as u16).to_le_bytes());
    out.extend_from_slice(&s.rate.to_le_bytes());
    out.extend_from_slice(&(s.rate * (ch * width) as u32).to_le_bytes());
    out.extend_from_slice(&((ch * width) as u16).to_le_bytes());
    out.extend_from_slice(&((width * 8) as u16).to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&((n * ch * width) as u32).to_le_bytes());
    for i in 0..n {
        for c in &s.channels {
            let v = c[i];
            if float {
                out.extend_from_slice(&v.to_le_bytes());
            } else {
                out.extend_from_slice(&((v * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes());
            }
        }
    }
    out
}

pub fn write_sound(s: &Sound, path: &Path) -> Result<()> {
    std::fs::write(path, encode_wav(s, false)).map_err(|e| Error::new(format!("Could not write {}: {e}", path.display())))
}
