//! Image attachments for the assistant: sniff PNG/JPEG/GIF/WebP/BMP by magic bytes, transcode
//! BMP to PNG (so both Anthropic and OpenAI vision endpoints accept it), encode as RFC 4648
//! base64, build a small thumbnail for the panel, and pick files without blocking the window.

use std::path::Path;
use std::sync::mpsc::{channel, Receiver};

use crate::lang::{tr, trf};

/// Maximum encoded image payload (Anthropic's base64 image limit is 5 MB).
pub const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;
/// Maximum raw file size read before transcoding (e.g. an uncompressed BMP).
const MAX_RAW_BYTES: u64 = 20 * 1024 * 1024;

/// One local image ready to send to Anthropic (`image` base64 block) or OpenAI-compatible
/// (`image_url` data URL) vision endpoints.
#[derive(Debug, Clone)]
pub struct AttachedImage {
    pub name: String,
    pub path: String,
    pub media_type: String,
    pub base64: String,
    pub bytes: usize,
    /// Small premultiplied BGRA thumbnail `(w, h, pixels)` for the chip and chat bubble.
    pub thumb: Option<(usize, usize, Vec<u32>)>,
}

impl AttachedImage {
    /// `data:<media_type>;base64,<data>` for OpenAI-compatible `image_url` content parts.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.media_type, self.base64)
    }

    /// Short human label: `file.png · 12 KB`.
    pub fn chip_label(&self) -> String {
        format!("{} · {}", self.name, crate::util::bytes(self.bytes as f64))
    }
}

/// Content-based image MIME sniffing (magic bytes only, never trusting the file extension).
pub fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        Some("image/png")
    } else if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        Some("image/jpeg")
    } else if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.len() >= 54 && &bytes[..2] == b"BM" {
        Some("image/bmp")
    } else {
        None
    }
}

/// Load a local image file, sniffing its format, converting BMP to PNG so hosted vision APIs
/// accept it, checking the 5 MB limit, base64-encoding it, and building a preview thumbnail.
pub fn load(path: &Path) -> Result<AttachedImage, String> {
    let meta = std::fs::metadata(path).map_err(|e| trf("Could not read the picture: {}", &[&e.to_string()]))?;
    if meta.len() > MAX_RAW_BYTES {
        return Err(tr("The picture is too large (limit 5 MB)."));
    }
    let raw = std::fs::read(path).map_err(|e| trf("Could not read the picture: {}", &[&e.to_string()]))?;
    let mime = sniff_mime(&raw).ok_or_else(|| tr("Unsupported picture format (use PNG, JPEG, GIF, BMP or WebP)."))?;
    let (media_type, data, pre_thumb) = if mime == "image/bmp" {
        let (png, thumb) = bmp_to_png(path, &raw)?;
        ("image/png", png, thumb)
    } else {
        (mime, raw, None)
    };
    if data.len() > MAX_IMAGE_BYTES {
        return Err(tr("The picture is too large (limit 5 MB)."));
    }
    let bytes = data.len();
    let base64 = crate::catalog::util::base64(&data);
    let thumb = pre_thumb.or_else(|| make_thumb(path, media_type, &data));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("image").to_string();
    Ok(AttachedImage { name, path: path.display().to_string(), media_type: media_type.to_string(), base64, bytes, thumb })
}

/// Decode an uncompressed 24-bit or 32-bit BMP (bottom-up or top-down) into premultiplied BGRA
/// canvas pixels without OS dependencies.
fn decode_bmp(bytes: &[u8]) -> Option<(usize, usize, Vec<u32>)> {
    if bytes.len() < 54 || &bytes[..2] != b"BM" {
        return None;
    }
    let offset = u32::from_le_bytes(bytes[10..14].try_into().ok()?) as usize;
    let dib_size = u32::from_le_bytes(bytes[14..18].try_into().ok()?) as usize;
    if dib_size < 40 || offset > bytes.len() {
        return None;
    }
    let width = i32::from_le_bytes(bytes[18..22].try_into().ok()?);
    let height_signed = i32::from_le_bytes(bytes[22..26].try_into().ok()?);
    let planes = u16::from_le_bytes(bytes[26..28].try_into().ok()?);
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().ok()?);
    let compression = u32::from_le_bytes(bytes[30..34].try_into().ok()?);
    if width <= 0 || height_signed == 0 || planes != 1 || (bpp != 24 && bpp != 32) || compression != 0 {
        return None;
    }
    let w = width as usize;
    let h = height_signed.unsigned_abs() as usize;
    let top_down = height_signed < 0;
    if w > 8192 || h > 8192 || w.checked_mul(h).is_none_or(|n| n > 16_777_216) {
        return None;
    }
    let bpp_bytes = (bpp / 8) as usize;
    let row_stride = (w * bpp_bytes).div_ceil(4) * 4;
    if offset + row_stride.checked_mul(h)? > bytes.len() {
        return None;
    }
    let mut px = vec![0u32; w * h];
    let mut any_alpha = false;
    for y in 0..h {
        let src_row = if top_down { y } else { h - 1 - y };
        let row = &bytes[offset + src_row * row_stride..offset + (src_row + 1) * row_stride];
        for x in 0..w {
            let p = x * bpp_bytes;
            let (b, g, r) = (row[p] as u32, row[p + 1] as u32, row[p + 2] as u32);
            let a = if bpp == 32 {
                let a = row[p + 3] as u32;
                if a != 0 {
                    any_alpha = true;
                }
                a
            } else {
                255
            };
            px[y * w + x] = (a << 24) | (r << 16) | (g << 8) | b;
        }
    }
    if bpp == 32 {
        if !any_alpha {
            // Many 32-bit BMP writers leave the alpha byte 0 for opaque pixels.
            for p in &mut px {
                *p |= 0xFF00_0000;
            }
        } else {
            for p in &mut px {
                let a = (*p >> 24) & 0xFF;
                let r = (((*p >> 16) & 0xFF) * a + 127) / 255;
                let g = (((*p >> 8) & 0xFF) * a + 127) / 255;
                let b = ((*p & 0xFF) * a + 127) / 255;
                *p = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }
    }
    Some((w, h, px))
}

fn bmp_to_png(path: &Path, raw: &[u8]) -> Result<(Vec<u8>, Option<(usize, usize, Vec<u32>)>), String> {
    let (w, h, px) = match decode_bmp(raw) {
        Some(decoded) => decoded,
        None => {
            let img = modeldive_engine::image::open(path).map_err(|e| trf("Could not read the picture: {}", &[&e.to_string()]))?;
            let px: Vec<u32> = img
                .rgb
                .chunks(3)
                .map(|p| 0xFF00_0000 | ((p[0].clamp(0.0, 255.0) as u32) << 16) | ((p[1].clamp(0.0, 255.0) as u32) << 8) | p[2].clamp(0.0, 255.0) as u32)
                .collect();
            (img.width, img.height, px)
        }
    };
    let png = modeldive_ui::png::encode(&px, w, h);
    let thumb = Some(scale_nearest(w, h, &px, 96, 64));
    Ok((png, thumb))
}

fn scale_nearest(w: usize, h: usize, px: &[u32], max_w: usize, max_h: usize) -> (usize, usize, Vec<u32>) {
    if w == 0 || h == 0 {
        return (0, 0, Vec::new());
    }
    let scale = (max_w as f32 / w as f32).min(max_h as f32 / h as f32).min(1.0);
    let tw = ((w as f32 * scale).round() as usize).max(1);
    let th = ((h as f32 * scale).round() as usize).max(1);
    let mut out = Vec::with_capacity(tw * th);
    for y in 0..th {
        let sy = (y * h / th).min(h - 1);
        for x in 0..tw {
            let sx = (x * w / tw).min(w - 1);
            out.push(px[sy * w + sx]);
        }
    }
    (tw, th, out)
}

fn make_thumb(path: &Path, media_type: &str, bytes: &[u8]) -> Option<(usize, usize, Vec<u32>)> {
    if let Ok(img) = modeldive_engine::image::open(path) {
        let scale = (96.0 / img.width.max(1) as f32).min(64.0 / img.height.max(1) as f32).min(1.0);
        let tw = ((img.width as f32 * scale).round() as usize).max(1);
        let th = ((img.height as f32 * scale).round() as usize).max(1);
        let small = img.resize(tw, th);
        let px = small
            .rgb
            .chunks(3)
            .map(|p| 0xFF00_0000 | ((p[0].clamp(0.0, 255.0) as u32) << 16) | ((p[1].clamp(0.0, 255.0) as u32) << 8) | p[2].clamp(0.0, 255.0) as u32)
            .collect();
        return Some((tw, th, px));
    }
    if media_type == "image/png" {
        if let Some((w, h, px)) = modeldive_ui::png::decode(bytes) {
            return Some(scale_nearest(w, h, &px, 96, 64));
        }
    }
    None
}

/// Ask the user to choose a local image file on a background thread so the UI never stalls and
/// the shell's model-drop handler is untouched. Honours `MODELDIVE_OPEN_ANSWER` for automated
/// flows and tests.
pub fn pick_file_async() -> Receiver<Option<String>> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let picked = pick_file_blocking();
        let _ = tx.send(picked);
    });
    rx
}

fn pick_file_blocking() -> Option<String> {
    if let Ok(path) = std::env::var("MODELDIVE_OPEN_ANSWER") {
        let trimmed = path.trim().to_string();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("osascript")
            .args(["-e", "POSIX path of (choose file of type {\"public.image\"} with prompt \"Attach a picture\")"])
            .output()
            .ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        let script = "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Filter = 'Images (*.png;*.jpg;*.jpeg;*.gif;*.bmp;*.webp)|*.png;*.jpg;*.jpeg;*.gif;*.bmp;*.webp|All files (*.*)|*.*'; if ($d.ShowDialog() -eq 'OK') { [Console]::Out.Write($d.FileName) }";
        let out = std::process::Command::new("powershell").args(["-NoProfile", "-STA", "-Command", script]).output().ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        None
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        let out = std::process::Command::new("zenity")
            .args(["--file-selection", "--file-filter=Images | *.png *.jpg *.jpeg *.gif *.bmp *.webp"])
            .output()
            .or_else(|_| std::process::Command::new("kdialog").args(["--getopenfilename", ".", "*.png *.jpg *.jpeg *.gif *.bmp *.webp|Images"]).output())
            .ok()?;
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_24bit_bmp(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
        let row_stride = (w as usize * 3).div_ceil(4) * 4;
        let pixel_bytes = row_stride * h as usize;
        let file_size = 54 + pixel_bytes;
        let mut out = Vec::with_capacity(file_size);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(file_size as u32).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(w as i32).to_le_bytes());
        out.extend_from_slice(&(h as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
        out.extend_from_slice(&[0; 16]);
        for _ in 0..h {
            let mut row = vec![0u8; row_stride];
            for x in 0..w as usize {
                row[x * 3] = b;
                row[x * 3 + 1] = g;
                row[x * 3 + 2] = r;
            }
            out.extend_from_slice(&row);
        }
        out
    }

    #[test]
    fn sniffs_common_image_formats() {
        assert_eq!(sniff_mime(b"\x89PNG\r\n\x1a\nxxxx"), Some("image/png"));
        assert_eq!(sniff_mime(&[0xFF, 0xD8, 0xFF, 0xE0]), Some("image/jpeg"));
        assert_eq!(sniff_mime(b"GIF89a..."), Some("image/gif"));
        assert_eq!(sniff_mime(b"RIFF\x12\x00\x00\x00WEBPVP8 "), Some("image/webp"));
        assert_eq!(sniff_mime(&make_24bit_bmp(2, 2, 10, 20, 30)), Some("image/bmp"));
        assert_eq!(sniff_mime(b"plain text file"), None);
    }

    #[test]
    fn loads_png_and_transcodes_bmp_to_png() {
        let dir = std::env::temp_dir().join(format!("modeldive-img-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let png_path = dir.join("red.png");
        let px = vec![0xFFDC_1E1Eu32; 16];
        std::fs::write(&png_path, modeldive_ui::png::encode(&px, 4, 4)).unwrap();
        let img = load(&png_path).expect("load png");
        assert_eq!(img.media_type, "image/png");
        assert!(img.data_url().starts_with("data:image/png;base64,"));
        assert!(img.thumb.is_some());

        let bmp_path = dir.join("blue.bmp");
        std::fs::write(&bmp_path, make_24bit_bmp(3, 2, 10, 40, 220)).unwrap();
        let bmp = load(&bmp_path).expect("load bmp");
        assert_eq!(bmp.media_type, "image/png");
        let decoded_png = crate::catalog::util::base64_decode(&bmp.base64).expect("valid b64");
        assert_eq!(sniff_mime(&decoded_png), Some("image/png"));

        let bad_path = dir.join("not_img.txt");
        std::fs::write(&bad_path, b"hello world").unwrap();
        assert!(load(&bad_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
