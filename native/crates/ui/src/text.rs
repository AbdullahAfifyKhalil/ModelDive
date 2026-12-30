//! Text: shaped and rasterised by the operating system's text engine (CoreText on macOS, GDI on
//! Windows, FreeType with fontconfig on Linux), kept as alpha masks and drawn in any colour.
//! CoreText and GDI handle every script, right-to-left text, ligatures and fallback fonts; the
//! FreeType path does its own right-to-left order and Arabic forms (see `shape`).

use std::borrow::{Borrow, Cow};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::Arc;

/// Fast non-cryptographic hasher for internal text layout caches (3–4× faster than SipHash on
/// short UI strings with zero external crates).
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

use crate::canvas::{Canvas, Color, Mask, Rect};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Font {
    Regular,
    Medium,
    Bold,
    Mono,
}

/// The monospace faces (Menlo, Consolas, DejaVu Sans Mono) carry no Arabic, Hebrew, Indic,
/// Thai or CJK glyphs and do not shape them, so a mono line holding translated words is drawn
/// in the shaping system face instead; digits and Latin stay monospaced elsewhere.
pub fn shaping_font(s: &str, font: Font) -> Font {
    let complex = |c: char| matches!(c as u32, 0x0590..=0x08FF | 0x0900..=0x0DFF | 0x0E00..=0x0EFF | 0x1100..=0x11FF | 0x3040..=0x9FFF | 0xAC00..=0xD7AF | 0xFB1D..=0xFEFF);
    if font == Font::Mono && s.chars().any(complex) {
        Font::Regular
    } else {
        font
    }
}

/// One line of text, rendered at a pixel size.
pub struct Line {
    pub mask: Mask,
    /// Optional premultiplied BGRA color layer (`mask.w * mask.h`) for color emoji / COLR glyphs,
    /// composited in true color on top of `mask` without tinting.
    pub(crate) color: Option<Vec<u32>>,
    /// Logical width of the text.
    pub width: f32,
    pub ascent: f32,
    pub descent: f32,
    /// Pixels of padding on the left of the mask (glyphs may overhang).
    pub(crate) pad: i64,
    /// Where each glyph landed, in visual order: (byte index of its first character in the
    /// string, left x, right x) in logical units from the line's start. Empty when the text
    /// engine does not report positions (then spans are measured from prefixes).
    pub(crate) glyphs: Vec<(usize, f32, f32)>,
}

impl Line {
    fn mem_bytes(&self) -> usize {
        self.mask.data.len() + self.color.as_ref().map_or(0, |c| c.len() * 4)
    }
}

struct CachedLine {
    line: Line,
    used: u64,
}

trait LineKey {
    fn key(&self) -> (&str, u32, u16, Font);
}

#[derive(Clone)]
struct LineKeyOwned {
    s: String,
    px: u32,
    sc: u16,
    font: Font,
}

struct LineKeyRef<'a> {
    s: &'a str,
    px: u32,
    sc: u16,
    font: Font,
}

impl LineKey for LineKeyOwned {
    fn key(&self) -> (&str, u32, u16, Font) {
        (&self.s, self.px, self.sc, self.font)
    }
}

impl LineKey for LineKeyRef<'_> {
    fn key(&self) -> (&str, u32, u16, Font) {
        (self.s, self.px, self.sc, self.font)
    }
}

impl PartialEq for dyn LineKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for dyn LineKey + '_ {}

impl Hash for dyn LineKey + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl PartialEq for LineKeyOwned {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for LineKeyOwned {}

impl Hash for LineKeyOwned {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl<'a> Borrow<dyn LineKey + 'a> for LineKeyOwned {
    fn borrow(&self) -> &(dyn LineKey + 'a) {
        self
    }
}

trait WrapKey {
    fn key(&self) -> (&str, u32, u32, u16, Font, bool);
}

struct WrapKeyOwned {
    s: String,
    w: u32,
    px: u32,
    sc: u16,
    font: Font,
    preserve: bool,
}

struct WrapKeyRef<'a> {
    s: &'a str,
    w: u32,
    px: u32,
    sc: u16,
    font: Font,
    preserve: bool,
}

impl WrapKey for WrapKeyOwned {
    fn key(&self) -> (&str, u32, u32, u16, Font, bool) {
        (&self.s, self.w, self.px, self.sc, self.font, self.preserve)
    }
}

impl WrapKey for WrapKeyRef<'_> {
    fn key(&self) -> (&str, u32, u32, u16, Font, bool) {
        (self.s, self.w, self.px, self.sc, self.font, self.preserve)
    }
}

impl PartialEq for dyn WrapKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for dyn WrapKey + '_ {}

impl Hash for dyn WrapKey + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl PartialEq for WrapKeyOwned {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for WrapKeyOwned {}

impl Hash for WrapKeyOwned {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl<'a> Borrow<dyn WrapKey + 'a> for WrapKeyOwned {
    fn borrow(&self) -> &(dyn WrapKey + 'a) {
        self
    }
}

pub struct Text {
    wraps: FastMap<WrapKeyOwned, Arc<[String]>>,
    fits: FastMap<WrapKeyOwned, (String, f32)>,
    widths: FastMap<LineKeyOwned, f32>,
    cache: FastMap<LineKeyOwned, CachedLine>,
    cache_bytes: usize,
    frame: u64,
}

impl Default for Text {
    fn default() -> Self {
        Text::new()
    }
}

impl Text {
    pub fn new() -> Text {
        Text { wraps: FastMap::default(), fits: FastMap::default(), widths: FastMap::default(), cache: FastMap::default(), cache_bytes: 0, frame: 0 }
    }

    /// Call once per frame: enforce a hard entry + byte cap with LRU eviction.
    pub fn next_frame(&mut self) {
        self.frame += 1;
        const MAX_ENTRIES: usize = 3500;
        const MAX_BYTES: usize = 48 * 1024 * 1024;
        if self.cache.len() > MAX_ENTRIES || self.cache_bytes > MAX_BYTES {
            let mut order: Vec<(LineKeyOwned, u64)> = self.cache.iter().map(|(k, v)| (k.clone(), v.used)).collect();
            order.sort_by_key(|&(_, f)| f);
            let target_entries = MAX_ENTRIES * 3 / 4;
            let target_bytes = MAX_BYTES * 3 / 4;
            for (k, _) in order {
                if self.cache.len() <= target_entries && self.cache_bytes <= target_bytes {
                    break;
                }
                if let Some(removed) = self.cache.remove(&k) {
                    self.cache_bytes = self.cache_bytes.saturating_sub(removed.line.mem_bytes());
                }
            }
        }
    }

    fn line_mut(&mut self, s: &str, size: f32, font: Font, scale: f32) -> &mut Line {
        let scale = safe_scale(scale);
        let font = shaping_font(s, font);
        let px = (size * scale * 4.0).round().max(1.0) as u32; // quarter-pixel sizes
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let lookup = LineKeyRef { s, px, sc, font };
        if !self.cache.contains_key(&lookup as &dyn LineKey) {
            let line = render(s, px as f32 / 4.0 / scale, font, scale);
            self.cache_bytes = self.cache_bytes.saturating_add(line.mem_bytes());
            let key = LineKeyOwned { s: s.to_string(), px, sc, font };
            self.cache.insert(key, CachedLine { line, used: self.frame });
        }
        let entry = self.cache.get_mut(&lookup as &dyn LineKey).unwrap();
        entry.used = self.frame;
        &mut entry.line
    }

    #[cfg_attr(any(target_os = "macos", target_os = "windows", target_os = "linux"), allow(dead_code))]
    fn line(&mut self, s: &str, size: f32, font: Font, scale: f32) -> &Line {
        self.line_mut(s, size, font, scale)
    }

    /// The per-glyph visual boxes `(utf8_byte_start, left_x, right_x)` of a laid-out line,
    /// without cloning or re-sorting on every character lookup.
    pub(crate) fn line_glyphs(&mut self, s: &str, size: f32, font: Font, scale: f32) -> &[(usize, f32, f32)] {
        if s.is_empty() {
            return &[];
        }
        let scale = safe_scale(scale);
        let font = shaping_font(s, font);
        let px = (size * scale * 4.0).round().max(1.0) as u32;
        let line = self.line_mut(s, size, font, scale);
        #[cfg(target_os = "macos")]
        if line.glyphs.is_empty() {
            line.glyphs = mac_glyph_boxes(s, px as f32 / 4.0 / scale, font, scale);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = px;
        &line.glyphs
    }

    /// Logical width of a string (avoids rasterising a bitmap when only measuring).
    pub fn width(&mut self, s: &str, size: f32, font: Font, scale: f32) -> f32 {
        if s.is_empty() {
            return 0.0;
        }
        let scale = safe_scale(scale);
        let font = shaping_font(s, font);
        let px = (size * scale * 4.0).round().max(1.0) as u32;
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let lookup = LineKeyRef { s, px, sc, font };
        if let Some(&w) = self.widths.get(&lookup as &dyn LineKey) {
            return w;
        }
        if let Some(entry) = self.cache.get(&lookup as &dyn LineKey) {
            let w = entry.line.width;
            if self.widths.len() > 8000 {
                self.widths.clear();
            }
            self.widths.insert(LineKeyOwned { s: s.to_string(), px, sc, font }, w);
            return w;
        }
        #[cfg(target_os = "macos")]
        let w = mac_width(s, px as f32 / 4.0 / scale, font, scale);
        #[cfg(target_os = "windows")]
        let w = crate::text_win::width(s, px as f32 / 4.0 / scale, font, scale);
        #[cfg(target_os = "linux")]
        let w = crate::text_linux::width(s, px as f32 / 4.0 / scale, font, scale).unwrap_or_else(|| self.line(s, size, font, scale).width);
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        let w = self.line(s, size, font, scale).width;
        if self.widths.len() > 8000 {
            self.widths.clear();
        }
        self.widths.insert(LineKeyOwned { s: s.to_string(), px, sc, font }, w);
        w
    }

    /// The horizontal pieces covered by the bytes `range` of `s` once laid out, as (left, right)
    /// offsets from where the line starts, in logical units. Bidirectional text is placed as
    /// drawn: a Latin word inside a right-to-left line gives the word's real place. A range
    /// that crosses a change of direction gives several pieces. `None` when the platform's text
    /// engine reports no glyph positions.
    pub fn span(&mut self, s: &str, range: std::ops::Range<usize>, size: f32, font: Font, scale: f32) -> Option<Vec<(f32, f32)>> {
        if s.is_empty() || range.is_empty() {
            return Some(Vec::new());
        }
        let glyphs = self.line_glyphs(s, size, font, scale);
        if glyphs.is_empty() {
            return None;
        }
        // Walk the glyphs in drawn order; a run of glyphs inside the range is one piece.
        let mut all: Vec<(usize, f32, f32)> = glyphs.to_vec();
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut out: Vec<(f32, f32)> = Vec::new();
        let mut open = false;
        for (b, l, r) in all {
            if range.contains(&b) {
                match (open, out.last_mut()) {
                    (true, Some(last)) => last.1 = last.1.max(r),
                    _ => out.push((l, r)),
                }
                open = true;
            } else if r > l {
                open = false;
            }
        }
        Some(out)
    }

    /// Draw `s` with its baseline at logical y = `baseline`, starting at x.
    pub fn draw(&mut self, canvas: &mut Canvas, s: &str, x: f32, baseline: f32, size: f32, font: Font, color: Color) -> f32 {
        if s.is_empty() {
            return 0.0;
        }
        let raw_scale = canvas.scale;
        let scale = safe_scale(raw_scale);
        let font = shaping_font(s, font);
        let px = (size * scale * 4.0).round().max(1.0) as u32;
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let lookup = LineKeyRef { s, px, sc, font };
        // Fast single-probe path for cache hits (~99.9% of draws after Frame 1).
        if let Some(entry) = self.cache.get_mut(&lookup as &dyn LineKey) {
            entry.used = self.frame;
            let top = ((baseline - entry.line.ascent) * raw_scale).round() as i64;
            let left = (x * raw_scale).round() as i64 - entry.line.pad;
            canvas.draw_mask_px(&entry.line.mask, left, top, color);
            if let Some(ref cpx) = entry.line.color {
                canvas.draw_color_px(cpx, entry.line.mask.w, entry.line.mask.h, left, top, color.a);
            }
            return entry.line.width;
        }
        let line = render(s, px as f32 / 4.0 / scale, font, scale);
        self.cache_bytes = self.cache_bytes.saturating_add(line.mem_bytes());
        let top = ((baseline - line.ascent) * raw_scale).round() as i64;
        let left = (x * raw_scale).round() as i64 - line.pad;
        let w = line.width;
        canvas.draw_mask_px(&line.mask, left, top, color);
        if let Some(ref cpx) = line.color {
            canvas.draw_color_px(cpx, line.mask.w, line.mask.h, left, top, color.a);
        }
        let key = LineKeyOwned { s: s.to_string(), px, sc, font };
        self.cache.insert(key, CachedLine { line, used: self.frame });
        w
    }

    /// Pre-rasterise `s` into the glyph mask cache without drawing (used to warm fonts during idle frames).
    pub fn prewarm(&mut self, s: &str, size: f32, font: Font, scale: f32) {
        if !s.is_empty() {
            let _ = self.line_mut(s, size, font, scale);
        }
    }

    /// Draw text vertically centred in a rectangle; `align` 0 = left, 0.5 = centre, 1 = right.
    /// Text too wide is cut with an ellipsis.
    pub fn draw_in(&mut self, canvas: &mut Canvas, s: &str, r: Rect, size: f32, font: Font, color: Color, align: f32) {
        if s.is_empty() || r.w <= 0.0 {
            return;
        }
        let raw_scale = canvas.scale;
        let scale = safe_scale(raw_scale);
        let shaped_font = shaping_font(s, font);
        let px = (size * scale * 4.0).round().max(1.0) as u32;
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let lookup = LineKeyRef { s, px, sc, font: shaped_font };
        // Single-probe fast path: when `s` is already cached and fits inside `r.w`, skip separate
        // `fit_cow` + `width` + `line` lookups entirely.
        if let Some(entry) = self.cache.get_mut(&lookup as &dyn LineKey) {
            if entry.line.width <= r.w {
                entry.used = self.frame;
                let x = r.x + (r.w - entry.line.width).max(0.0) * align;
                let baseline = r.y + r.h / 2.0 + size * 0.36;
                let top = ((baseline - entry.line.ascent) * raw_scale).round() as i64;
                let left = (x * raw_scale).round() as i64 - entry.line.pad;
                canvas.draw_mask_px(&entry.line.mask, left, top, color);
                if let Some(ref cpx) = entry.line.color {
                    canvas.draw_color_px(cpx, entry.line.mask.w, entry.line.mask.h, left, top, color.a);
                }
                return;
            }
        }
        // Cached ellipsisation fast path: avoids re-running binary search & String allocs every
        // frame for truncated table cells, sidebar labels, and file paths.
        let w_key = (r.w * 4.0).max(0.0) as u32;
        let fit_lookup = WrapKeyRef { s, w: w_key, px, sc, font: shaped_font, preserve: false };
        if let Some((fitted, w)) = self.fits.get(&fit_lookup as &dyn WrapKey) {
            if fitted.is_empty() {
                return;
            }
            let x = r.x + (r.w - *w).max(0.0) * align;
            let baseline = r.y + r.h / 2.0 + size * 0.36;
            let fitted_lookup = LineKeyRef { s: fitted.as_str(), px, sc, font: shaped_font };
            if let Some(entry) = self.cache.get_mut(&fitted_lookup as &dyn LineKey) {
                entry.used = self.frame;
                let top = ((baseline - entry.line.ascent) * raw_scale).round() as i64;
                let left = (x * raw_scale).round() as i64 - entry.line.pad;
                canvas.draw_mask_px(&entry.line.mask, left, top, color);
                if let Some(ref cpx) = entry.line.color {
                    canvas.draw_color_px(cpx, entry.line.mask.w, entry.line.mask.h, left, top, color.a);
                }
                return;
            }
            let fitted_owned = fitted.clone();
            self.draw(canvas, &fitted_owned, x, baseline, size, font, color);
            return;
        }
        let (fitted, w) = self.fit_cow(s, r.w, size, font, raw_scale);
        if matches!(&fitted, Cow::Owned(_)) || fitted.is_empty() || fitted.as_ref() != s {
            if self.fits.len() > 2500 {
                self.fits.clear();
            }
            self.fits.insert(WrapKeyOwned { s: s.to_string(), w: w_key, px, sc, font: shaped_font, preserve: false }, (fitted.as_ref().to_string(), w));
        }
        if fitted.is_empty() {
            return;
        }
        let x = r.x + (r.w - w).max(0.0) * align;
        let baseline = r.y + r.h / 2.0 + size * 0.36;
        self.draw(canvas, &fitted, x, baseline, size, font, color);
    }

    /// `s`, shortened with "…" until it fits in `max_w`, along with its measured logical width.
    /// Returns `Cow::Borrowed(s)` without allocating when `s` already fits.
    pub fn fit_cow<'s>(&mut self, s: &'s str, max_w: f32, size: f32, font: Font, scale: f32) -> (Cow<'s, str>, f32) {
        if max_w <= 0.0 || s.is_empty() {
            return (Cow::Borrowed(""), 0.0);
        }
        let full_w = self.width(s, size, font, scale);
        if full_w <= max_w {
            return (Cow::Borrowed(s), full_w);
        }
        let chars: Vec<char> = s.chars().collect();
        let (mut lo, mut hi) = (0usize, chars.len().saturating_sub(1));
        let mut t = String::with_capacity(s.len() + 3);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            t.clear();
            t.extend(&chars[..mid]);
            t.push('…');
            if self.width(&t, size, font, scale) <= max_w {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        // Do not cleave a combining mark, variation selector, or ZWJ sequence off its base character.
        while lo > 0 && lo < chars.len() && is_cluster_continuation(chars[lo]) {
            lo -= 1;
        }
        while lo > 0 && chars[lo - 1] == '\u{200D}' {
            lo -= 1;
        }
        if lo == 0 {
            let ew = self.width("…", size, font, scale);
            if ew > max_w {
                return (Cow::Borrowed(""), 0.0);
            }
            return (Cow::Borrowed("…"), ew);
        }
        t.clear();
        t.extend(&chars[..lo]);
        t.push('…');
        let w = self.width(&t, size, font, scale);
        (Cow::Owned(t), w)
    }

    /// `s`, shortened with "…" until it fits in `width`.
    pub fn fit(&mut self, s: &str, width: f32, size: f32, font: Font, scale: f32) -> String {
        self.fit_cow(s, width, size, font, scale).0.into_owned()
    }

    /// Shared cached line-break result without cloning the underlying `Vec<String>`.
    pub(crate) fn wrap_shared(&mut self, s: &str, width: f32, size: f32, font: Font, scale: f32) -> Arc<[String]> {
        crate::audit::whole(s);
        let scale = safe_scale(scale);
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let w = (width * 4.0).max(0.0) as u32;
        let px = (size * scale * 4.0).round().max(1.0) as u32;
        let lookup = WrapKeyRef { s, w, px, sc, font, preserve: false };
        if let Some(v) = self.wraps.get(&lookup as &dyn WrapKey) {
            return Arc::clone(v);
        }
        if self.wraps.len() > 3000 {
            self.wraps.clear();
        }
        let mut out = Vec::new();
        for para in s.split('\n') {
            #[cfg(target_os = "macos")]
            {
                out.extend(mac_wrap(para, width, size, font, scale, true));
            }
            #[cfg(not(target_os = "macos"))]
            {
                out.extend(self.wrap_simple(para, width, size, font, scale, true));
            }
        }
        let shared: Arc<[String]> = Arc::from(out);
        self.wraps.insert(WrapKeyOwned { s: s.to_string(), w, px, sc, font, preserve: false }, Arc::clone(&shared));
        shared
    }

    /// Break text into lines no wider than `width`, where the language allows a break: at
    /// spaces, between Chinese, Japanese and Korean characters, and (on macOS, by the system's
    /// dictionary) between Thai, Lao or Khmer words. Results are cached.
    pub fn wrap(&mut self, s: &str, width: f32, size: f32, font: Font, scale: f32) -> Vec<String> {
        self.wrap_shared(s, width, size, font, scale).to_vec()
    }

    /// Cached shared variant of `wrap_preserving`.
    pub(crate) fn wrap_preserving_shared(&mut self, para: &str, width: f32, size: f32, font: Font, scale: f32) -> Arc<[String]> {
        crate::audit::whole(para);
        let scale = safe_scale(scale);
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let w = (width * 4.0).max(0.0) as u32;
        let px = (size * scale * 4.0).round().max(1.0) as u32;
        let lookup = WrapKeyRef { s: para, w, px, sc, font, preserve: true };
        if let Some(v) = self.wraps.get(&lookup as &dyn WrapKey) {
            return Arc::clone(v);
        }
        if self.wraps.len() > 3000 {
            self.wraps.clear();
        }
        #[cfg(target_os = "macos")]
        let out = mac_wrap(para, width, size, font, scale, false);
        #[cfg(not(target_os = "macos"))]
        let out = self.wrap_simple(para, width, size, font, scale, false);
        let shared: Arc<[String]> = Arc::from(out);
        self.wraps.insert(WrapKeyOwned { s: para.to_string(), w, px, sc, font, preserve: true }, Arc::clone(&shared));
        shared
    }

    /// Like `wrap`, but preserves every character (including trailing spaces) so each wrapped
    /// line maps contiguously back to character offsets in editable multi-line text.
    pub fn wrap_preserving(&mut self, para: &str, width: f32, size: f32, font: Font, scale: f32) -> Vec<String> {
        self.wrap_preserving_shared(para, width, size, font, scale).to_vec()
    }

    /// Breaks at spaces and between CJK characters, measuring as it goes; a piece longer than
    /// the line is cut by grapheme clusters (never splitting combining marks or ZWJ sequences).
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    fn wrap_simple(&mut self, para: &str, width: f32, size: f32, font: Font, scale: f32, trim: bool) -> Vec<String> {
        if para.is_empty() {
            return vec![String::new()];
        }
        let mut out = Vec::new();
        let mut pieces: Vec<&str> = Vec::new();
        for word in para.split_inclusive(' ') {
            let mut start = 0;
            for (i, ch) in word.char_indices() {
                if cjk(ch) {
                    let end = i + ch.len_utf8();
                    // Closing punctuation stays with the character before it.
                    let end = word[end..].chars().next().filter(|c| matches!(c, '。' | '、' | '，' | '．' | '：' | '；' | '！' | '？' | '）' | '」' | '』')).map_or(end, |c| end + c.len_utf8());
                    if end > start && i >= start {
                        pieces.push(&word[start..end]);
                        start = end;
                    }
                }
            }
            if start < word.len() {
                pieces.push(&word[start..]);
            }
        }
        let mut line = String::new();
        for word in pieces {
            let trial = format!("{line}{word}");
            let measure_trial = if trim { trial.trim_end() } else { trial.as_str() };
            if !line.is_empty() && self.width(measure_trial, size, font, scale) > width {
                out.push(if trim { line.trim_end().to_string() } else { line });
                line = word.to_string();
            } else {
                line = trial;
            }
            while {
                let m = if trim { line.trim_end() } else { line.as_str() };
                self.width(m, size, font, scale) > width
            } && line.chars().count() > 1
            {
                let chars: Vec<char> = line.chars().collect();
                let (mut lo, mut hi) = (1usize, chars.len() - 1);
                while lo < hi {
                    let mid = (lo + hi).div_ceil(2);
                    let candidate: String = chars[..mid].iter().collect();
                    if self.width(&candidate, size, font, scale) <= width {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                // Back up off cluster continuations / ZWJ so we never split a grapheme cluster.
                let mut cut = lo;
                while cut > 0 && cut < chars.len() && is_cluster_continuation(chars[cut]) {
                    cut -= 1;
                }
                while cut > 0 && chars[cut - 1] == '\u{200D}' {
                    cut -= 1;
                }
                // If the very first cluster alone exceeds `width`, take the whole first cluster.
                if cut == 0 {
                    cut = 1;
                    while cut < chars.len() && (is_cluster_continuation(chars[cut]) || chars[cut - 1] == '\u{200D}') {
                        cut += 1;
                    }
                    if cut >= chars.len() {
                        break;
                    }
                }
                out.push(chars[..cut].iter().collect());
                line = chars[cut..].iter().collect();
            }
        }
        out.push(if trim { line.trim_end().to_string() } else { line });
        out
    }
}

fn safe_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 { scale.max(0.25) } else { 1.0 }
}

pub(crate) fn is_cluster_continuation(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200D
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0x1F3FB..=0x1F3FF
    )
}

/// Chinese, Japanese and Korean characters, between which a line may break.
fn cjk(c: char) -> bool {
    matches!(c as u32, 0x2E80..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0xFF00..=0xFFEF | 0x20000..=0x2FFFF)
}

/// Line breaks by CoreText's typesetter (Unicode line breaking plus dictionaries for Thai and
/// other languages written without spaces).
#[cfg(target_os = "macos")]
fn mac_wrap(para: &str, width: f32, size: f32, font: Font, scale: f32, trim: bool) -> Vec<String> {
    // CoreText looks for each break from the start of its text, so one very long paragraph
    // would take minutes: give it a window at a time, and take the window's last lines, which
    // its end may have cut, again with the next one.
    let font = shaping_font(para, font);
    let (mut at, mut window, mut out) = (0, 4000, Vec::new());
    loop {
        let mut end = (at + window).min(para.len());
        while !para.is_char_boundary(end) {
            end += 1;
        }
        let mut lines = mac_wrap_window(&para[at..end], width, size, font, scale);
        if end < para.len() {
            if lines.len() < 4 {
                window *= 2;
                continue;
            }
            lines.truncate(lines.len() - 2);
        }
        at += lines.iter().map(String::len).sum::<usize>();
        out.extend(lines.into_iter().map(|l| if trim { l.trim_end().to_string() } else { l }));
        if end == para.len() {
            return out;
        }
    }
}

/// The lines of `para` with every character kept, in a font already chosen for it.
#[cfg(target_os = "macos")]
fn mac_wrap_window(para: &str, width: f32, size: f32, font: Font, scale: f32) -> Vec<String> {
    use sys::*;
    if para.is_empty() {
        return vec![String::new()];
    }
    let scale = safe_scale(scale);
    let mut map = Vec::with_capacity(para.len() + 1);
    for (b, ch) in para.char_indices() {
        for _ in 0..ch.len_utf16() {
            map.push(b);
        }
    }
    let n16 = map.len();
    map.push(para.len());
    let mut out = Vec::new();
    unsafe {
        let (_, attrs_measure) = cached_font_attrs(font, (size * scale) as f64);
        let text = CFStringCreateWithBytes(std::ptr::null(), para.as_ptr(), para.len() as isize, 0x0800_0100, 0);
        if attrs_measure.is_null() || text.is_null() {
            if !text.is_null() {
                CFRelease(text);
            }
            return vec![para.to_string()];
        }
        let attributed = CFAttributedStringCreate(std::ptr::null(), text, attrs_measure);
        let ts = if !attributed.is_null() { CTTypesetterCreateWithAttributedString(attributed) } else { std::ptr::null() };
        if !ts.is_null() {
            let mut start = 0usize;
            while start < n16 {
                let mut k = CTTypesetterSuggestLineBreak(ts, start as isize, (width * scale).max(1.0) as f64).max(1) as usize;
                k = k.min(n16 - start);
                // Never split a UTF-16 surrogate pair (map[start + k] equals map[start + k - 1]).
                while start + k < n16 && map[start + k] == map[start + k - 1] {
                    k += 1;
                }
                out.push(para[map[start]..map[start + k]].to_string());
                start += k;
            }
            CFRelease(ts);
        } else {
            out.push(para.to_string());
        }
        if !attributed.is_null() {
            CFRelease(attributed);
        }
        CFRelease(text);
    }
    out
}

/// Measure a single line's logical width with CoreText without allocating or drawing a bitmap.
#[cfg(target_os = "macos")]
fn mac_width(s: &str, size: f32, font: Font, scale: f32) -> f32 {
    use sys::*;
    let scale = safe_scale(scale);
    let font = shaping_font(s, font);
    unsafe {
        let (_, attrs_measure) = cached_font_attrs(font, (size * scale) as f64);
        let text = CFStringCreateWithBytes(std::ptr::null(), s.as_ptr(), s.len() as isize, 0x0800_0100, 0);
        if attrs_measure.is_null() || text.is_null() {
            if !text.is_null() {
                CFRelease(text);
            }
            return 0.0;
        }
        let attributed = CFAttributedStringCreate(std::ptr::null(), text, attrs_measure);
        let line = if !attributed.is_null() { CTLineCreateWithAttributedString(attributed) } else { std::ptr::null() };
        let mut w = 0f64;
        if !line.is_null() {
            let (mut ascent, mut descent, mut leading) = (0f64, 0f64, 0f64);
            w = CTLineGetTypographicBounds(line, &mut ascent, &mut descent, &mut leading);
            CFRelease(line);
        }
        if !attributed.is_null() {
            CFRelease(attributed);
        }
        CFRelease(text);
        (w as f32 / scale).max(0.0)
    }
}

#[cfg(target_os = "macos")]
struct CachedFonts(FastMap<(Font, u32), (usize, usize, usize)>);

#[cfg(target_os = "macos")]
impl Drop for CachedFonts {
    fn drop(&mut self) {
        unsafe {
            for &(f, dd, md) in self.0.values() {
                if dd != 0 {
                    sys::CFRelease(dd as sys::CFTypeRef);
                }
                if md != 0 {
                    sys::CFRelease(md as sys::CFTypeRef);
                }
                if f != 0 {
                    sys::CFRelease(f as sys::CFTypeRef);
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
struct CachedColorSpace(std::cell::Cell<usize>);

#[cfg(target_os = "macos")]
impl Drop for CachedColorSpace {
    fn drop(&mut self) {
        let p = self.0.get();
        if p != 0 {
            unsafe { sys::CFRelease(p as sys::CFTypeRef) };
        }
    }
}

/// Create a system UI font at `px` with genuine `Font::Medium` weight (`kCTFontWeightTrait = 0.23`),
/// distinct from both `Font::Regular` and `Font::Bold`.
#[cfg(target_os = "macos")]
unsafe fn mac_medium_font(px: f64) -> sys::CFTypeRef {
    use sys::*;
    let base = CTFontCreateUIFontForLanguage(2, px, std::ptr::null());
    if base.is_null() {
        return std::ptr::null();
    }
    let base_desc = CTFontCopyFontDescriptor(base);
    if base_desc.is_null() {
        return base;
    }
    let weight: f64 = 0.23; // Apple NSFontWeightMedium / UIFontWeightMedium
    const K_CF_NUMBER_FLOAT64_TYPE: isize = 6;
    let w_num = CFNumberCreate(std::ptr::null(), K_CF_NUMBER_FLOAT64_TYPE, &weight as *const f64 as *const _);
    if w_num.is_null() {
        CFRelease(base_desc);
        return base;
    }
    let traits_keys = [kCTFontWeightTrait];
    let traits_vals = [w_num];
    let traits_dict = CFDictionaryCreate(std::ptr::null(), traits_keys.as_ptr(), traits_vals.as_ptr(), 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(w_num);
    if traits_dict.is_null() {
        CFRelease(base_desc);
        return base;
    }
    let attr_keys = [kCTFontTraitsAttribute];
    let attr_vals = [traits_dict];
    let attr_dict = CFDictionaryCreate(std::ptr::null(), attr_keys.as_ptr(), attr_vals.as_ptr(), 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(traits_dict);
    if attr_dict.is_null() {
        CFRelease(base_desc);
        return base;
    }
    let med_desc = CTFontDescriptorCreateCopyWithAttributes(base_desc, attr_dict);
    CFRelease(attr_dict);
    CFRelease(base_desc);
    if med_desc.is_null() {
        return base;
    }
    let med = CTFontCreateCopyWithAttributes(base, px, std::ptr::null(), med_desc);
    CFRelease(med_desc);
    if med.is_null() {
        base
    } else {
        CFRelease(base);
        med
    }
}

/// Return cached `(attrs_draw, attrs_measure)` CoreFoundation dictionaries for `(font, px)` so
/// shaping and rasterising never recreate `CTFont` or `CFDictionary` per string.
#[cfg(target_os = "macos")]
unsafe fn cached_font_attrs(font: Font, px: f64) -> (sys::CFTypeRef, sys::CFTypeRef) {
    use std::cell::RefCell;
    use sys::*;
    thread_local! {
        static FONTS: RefCell<CachedFonts> = RefCell::new(CachedFonts(FastMap::default()));
    }
    if !px.is_finite() || px <= 0.0 {
        return (std::ptr::null(), std::ptr::null());
    }
    let key = (font, (px * 4.0).round() as u32);
    FONTS.with(|m| {
        let mut guard = m.borrow_mut();
        let m = &mut guard.0;
        if let Some(&(_, draw_d, meas_d)) = m.get(&key) {
            return (draw_d as CFTypeRef, meas_d as CFTypeRef);
        }
        if m.len() >= 256 {
            for &(f, dd, md) in m.values() {
                if dd != 0 {
                    CFRelease(dd as CFTypeRef);
                }
                if md != 0 {
                    CFRelease(md as CFTypeRef);
                }
                if f != 0 {
                    CFRelease(f as CFTypeRef);
                }
            }
            m.clear();
        }
        let f = match font {
            Font::Regular => CTFontCreateUIFontForLanguage(2, px, std::ptr::null()),
            Font::Medium => mac_medium_font(px),
            Font::Bold => CTFontCreateUIFontForLanguage(3, px, std::ptr::null()),
            Font::Mono => {
                let name = CFStringCreateWithBytes(std::ptr::null(), b"Menlo".as_ptr(), 5, 0x0800_0100, 0);
                if name.is_null() {
                    CTFontCreateUIFontForLanguage(2, px, std::ptr::null())
                } else {
                    let f = CTFontCreateWithName(name, px * 0.95, std::ptr::null());
                    CFRelease(name);
                    f
                }
            }
        };
        if f.is_null() {
            return (std::ptr::null(), std::ptr::null());
        }
        let draw_keys = [kCTFontAttributeName, kCTForegroundColorFromContextAttributeName];
        let draw_vals = [f, kCFBooleanTrue];
        let draw_d = CFDictionaryCreate(std::ptr::null(), draw_keys.as_ptr(), draw_vals.as_ptr(), 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        let meas_keys = [kCTFontAttributeName];
        let meas_vals = [f];
        let meas_d = CFDictionaryCreate(std::ptr::null(), meas_keys.as_ptr(), meas_vals.as_ptr(), 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        m.insert(key, (f as usize, draw_d as usize, meas_d as usize));
        (draw_d, meas_d)
    })
}

#[cfg(target_os = "macos")]
unsafe fn cached_gray_space() -> sys::CFTypeRef {
    thread_local! {
        static GRAY: CachedColorSpace = const { CachedColorSpace(std::cell::Cell::new(0)) };
    }
    GRAY.with(|g| {
        let p = g.0.get();
        if p != 0 {
            return p as sys::CFTypeRef;
        }
        let s = sys::CGColorSpaceCreateDeviceGray();
        if !s.is_null() {
            g.0.set(s as usize);
        }
        s
    })
}

#[cfg(target_os = "macos")]
unsafe fn cached_rgb_space() -> sys::CFTypeRef {
    thread_local! {
        static RGB: CachedColorSpace = const { CachedColorSpace(std::cell::Cell::new(0)) };
    }
    RGB.with(|g| {
        let p = g.0.get();
        if p != 0 {
            return p as sys::CFTypeRef;
        }
        let s = sys::CGColorSpaceCreateDeviceRGB();
        if !s.is_null() {
            g.0.set(s as usize);
        }
        s
    })
}

#[cfg(target_os = "macos")]
mod sys {
    use std::os::raw::c_void;
    pub type CFTypeRef = *const c_void;
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CFRange {
        pub location: isize,
        pub length: isize,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CGPoint {
        pub x: f64,
        pub y: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CGSize {
        pub width: f64,
        pub height: f64,
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        pub fn CFStringCreateWithBytes(alloc: CFTypeRef, bytes: *const u8, len: isize, encoding: u32, external: u8) -> CFTypeRef;
        pub fn CFNumberCreate(alloc: CFTypeRef, the_type: isize, value_ptr: *const c_void) -> CFTypeRef;
        pub fn CFDictionaryCreate(alloc: CFTypeRef, keys: *const CFTypeRef, values: *const CFTypeRef, n: isize, kcb: *const c_void, vcb: *const c_void) -> CFTypeRef;
        pub fn CFDictionaryGetValue(dict: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
        pub fn CFAttributedStringCreate(alloc: CFTypeRef, s: CFTypeRef, attrs: CFTypeRef) -> CFTypeRef;
        pub fn CFRelease(v: CFTypeRef);
        pub fn CFArrayGetCount(a: CFTypeRef) -> isize;
        pub fn CFArrayGetValueAtIndex(a: CFTypeRef, i: isize) -> CFTypeRef;
        pub static kCFTypeDictionaryKeyCallBacks: c_void;
        pub static kCFTypeDictionaryValueCallBacks: c_void;
        pub static kCFBooleanTrue: CFTypeRef;
    }
    #[link(name = "CoreText", kind = "framework")]
    extern "C" {
        pub fn CTFontCreateUIFontForLanguage(kind: u32, size: f64, lang: CFTypeRef) -> CFTypeRef;
        pub fn CTFontCreateWithName(name: CFTypeRef, size: f64, matrix: *const c_void) -> CFTypeRef;
        pub fn CTFontCopyFontDescriptor(font: CFTypeRef) -> CFTypeRef;
        pub fn CTFontDescriptorCreateCopyWithAttributes(original: CFTypeRef, attrs: CFTypeRef) -> CFTypeRef;
        pub fn CTFontCreateCopyWithAttributes(font: CFTypeRef, size: f64, matrix: *const c_void, attrs: CFTypeRef) -> CFTypeRef;
        pub fn CTFontGetSymbolicTraits(font: CFTypeRef) -> u32;
        pub fn CTLineCreateWithAttributedString(s: CFTypeRef) -> CFTypeRef;
        pub fn CTLineGetTypographicBounds(line: CFTypeRef, ascent: *mut f64, descent: *mut f64, leading: *mut f64) -> f64;
        pub fn CTLineDraw(line: CFTypeRef, ctx: CFTypeRef);
        pub fn CTTypesetterCreateWithAttributedString(s: CFTypeRef) -> CFTypeRef;
        pub fn CTTypesetterSuggestLineBreak(ts: CFTypeRef, start: isize, width: f64) -> isize;
        pub fn CTLineGetGlyphRuns(line: CFTypeRef) -> CFTypeRef;
        pub fn CTRunGetGlyphCount(run: CFTypeRef) -> isize;
        pub fn CTRunGetAttributes(run: CFTypeRef) -> CFTypeRef;
        pub fn CTRunDraw(run: CFTypeRef, ctx: CFTypeRef, range: CFRange);
        pub fn CTRunGetStringIndices(run: CFTypeRef, range: CFRange, buffer: *mut isize);
        pub fn CTRunGetPositions(run: CFTypeRef, range: CFRange, buffer: *mut CGPoint);
        pub fn CTRunGetAdvances(run: CFTypeRef, range: CFRange, buffer: *mut CGSize);
        pub static kCTFontAttributeName: CFTypeRef;
        pub static kCTForegroundColorFromContextAttributeName: CFTypeRef;
        pub static kCTFontTraitsAttribute: CFTypeRef;
        pub static kCTFontWeightTrait: CFTypeRef;
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        pub fn CGColorSpaceCreateDeviceGray() -> CFTypeRef;
        pub fn CGColorSpaceCreateDeviceRGB() -> CFTypeRef;
        pub fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bits: usize, row: usize, space: CFTypeRef, info: u32) -> CFTypeRef;
        pub fn CGContextSetGrayFillColor(ctx: CFTypeRef, gray: f64, alpha: f64);
        pub fn CGContextSetTextPosition(ctx: CFTypeRef, x: f64, y: f64);
        pub fn CGContextSetShouldSmoothFonts(ctx: CFTypeRef, v: bool);
        pub fn CGContextSetAllowsFontSmoothing(ctx: CFTypeRef, v: bool);
        pub fn CGContextRelease(ctx: CFTypeRef);
    }
}

#[cfg(target_os = "macos")]
fn render(s: &str, size: f32, font: Font, scale: f32) -> Line {
    use sys::*;
    let scale = safe_scale(scale);
    unsafe {
        let px = (size * scale) as f64;
        let (attrs_draw, _) = cached_font_attrs(font, px);
        let text = CFStringCreateWithBytes(std::ptr::null(), s.as_ptr(), s.len() as isize, 0x0800_0100, 0);
        if attrs_draw.is_null() || text.is_null() {
            if !text.is_null() {
                CFRelease(text);
            }
            return Line { mask: Mask { w: 1, h: 1, data: vec![0] }, color: None, width: 0.0, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() };
        }
        let attributed = CFAttributedStringCreate(std::ptr::null(), text, attrs_draw);
        let line = if !attributed.is_null() { CTLineCreateWithAttributedString(attributed) } else { std::ptr::null() };
        if line.is_null() {
            if !attributed.is_null() {
                CFRelease(attributed);
            }
            CFRelease(text);
            return Line { mask: Mask { w: 1, h: 1, data: vec![0] }, color: None, width: 0.0, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() };
        }
        let (mut ascent, mut descent, mut leading) = (0f64, 0f64, 0f64);
        let width = CTLineGetTypographicBounds(line, &mut ascent, &mut descent, &mut leading);
        let pad = 2i64;
        let w = (width.ceil() as i64 + pad * 2).clamp(1, 16384) as usize;
        let h = ((ascent + descent).ceil() as i64 + 2).clamp(1, 4096) as usize;
        let mut data = vec![0u8; w.saturating_mul(h)];
        let baseline_y = descent.ceil() + 1.0;

        // Check whether any run uses a color glyph font (e.g. Apple Color Emoji, kCTFontColorGlyphsTrait = 1 << 13).
        const K_CT_FONT_COLOR_GLYPHS_TRAIT: u32 = 1 << 13;
        let runs = CTLineGetGlyphRuns(line);
        let run_count = if runs.is_null() { 0 } else { CFArrayGetCount(runs) };
        let mut has_color = false;
        let run_is_color = |run: CFTypeRef| -> bool {
            if run.is_null() {
                return false;
            }
            let attrs = CTRunGetAttributes(run);
            if attrs.is_null() {
                return false;
            }
            let rf = CFDictionaryGetValue(attrs, kCTFontAttributeName);
            !rf.is_null() && (CTFontGetSymbolicTraits(rf) & K_CT_FONT_COLOR_GLYPHS_TRAIT) != 0
        };
        for r in 0..run_count {
            if run_is_color(CFArrayGetValueAtIndex(runs, r)) {
                has_color = true;
                break;
            }
        }

        let mut color_layer: Option<Vec<u32>> = None;
        if !has_color {
            let space = cached_gray_space();
            if !space.is_null() {
                let ctx = CGBitmapContextCreate(data.as_mut_ptr() as *mut _, w, h, 8, w, space, 0);
                if !ctx.is_null() {
                    CGContextSetAllowsFontSmoothing(ctx, false);
                    CGContextSetShouldSmoothFonts(ctx, false);
                    CGContextSetGrayFillColor(ctx, 1.0, 1.0);
                    CGContextSetTextPosition(ctx, pad as f64, baseline_y);
                    CTLineDraw(line, ctx);
                    CGContextRelease(ctx);
                }
            }
        } else {
            let gray_space = cached_gray_space();
            let rgb_space = cached_rgb_space();
            let mut color_px = vec![0u32; w.saturating_mul(h)];
            let gray_ctx = if !gray_space.is_null() {
                CGBitmapContextCreate(data.as_mut_ptr() as *mut _, w, h, 8, w, gray_space, 0)
            } else {
                std::ptr::null()
            };
            // Premultiplied BGRA (kCGBitmapByteOrder32Little = 2 << 12 | kCGImageAlphaPremultipliedFirst = 2 -> 0x2002)
            let color_ctx = if !rgb_space.is_null() {
                CGBitmapContextCreate(color_px.as_mut_ptr() as *mut _, w, h, 8, w * 4, rgb_space, 0x2002)
            } else {
                std::ptr::null()
            };
            if !gray_ctx.is_null() {
                CGContextSetAllowsFontSmoothing(gray_ctx, false);
                CGContextSetShouldSmoothFonts(gray_ctx, false);
                CGContextSetGrayFillColor(gray_ctx, 1.0, 1.0);
                CGContextSetTextPosition(gray_ctx, pad as f64, baseline_y);
            }
            if !color_ctx.is_null() {
                CGContextSetAllowsFontSmoothing(color_ctx, false);
                CGContextSetShouldSmoothFonts(color_ctx, false);
                CGContextSetTextPosition(color_ctx, pad as f64, baseline_y);
            }
            let all = CFRange { location: 0, length: 0 };
            for r in 0..run_count {
                let run = CFArrayGetValueAtIndex(runs, r);
                if run.is_null() {
                    continue;
                }
                if run_is_color(run) {
                    if !color_ctx.is_null() {
                        CTRunDraw(run, color_ctx, all);
                    }
                } else if !gray_ctx.is_null() {
                    CTRunDraw(run, gray_ctx, all);
                }
            }
            if !gray_ctx.is_null() {
                CGContextRelease(gray_ctx);
            }
            if !color_ctx.is_null() {
                CGContextRelease(color_ctx);
                color_layer = Some(color_px);
            }
        }
        CFRelease(line);
        CFRelease(attributed);
        CFRelease(text);
        let asc = ((h as f64) - descent.ceil() - 1.0) as f32;
        Line { mask: Mask { w, h, data }, color: color_layer, width: (width as f32 / scale).max(0.0), ascent: asc / scale, descent: descent as f32 / scale, pad, glyphs: Vec::new() }
    }
}

/// On-demand per-glyph boxes for caret hit-testing and text selection spans on macOS.
#[cfg(target_os = "macos")]
fn mac_glyph_boxes(s: &str, size: f32, font: Font, scale: f32) -> Vec<(usize, f32, f32)> {
    use sys::*;
    let scale = safe_scale(scale);
    let font = shaping_font(s, font);
    unsafe {
        let (_, attrs_measure) = cached_font_attrs(font, (size * scale) as f64);
        let text = CFStringCreateWithBytes(std::ptr::null(), s.as_ptr(), s.len() as isize, 0x0800_0100, 0);
        if attrs_measure.is_null() || text.is_null() {
            if !text.is_null() {
                CFRelease(text);
            }
            return Vec::new();
        }
        let attributed = CFAttributedStringCreate(std::ptr::null(), text, attrs_measure);
        let line = if !attributed.is_null() { CTLineCreateWithAttributedString(attributed) } else { std::ptr::null() };
        let glyphs = if !line.is_null() {
            let g = glyph_boxes(s, line, scale);
            CFRelease(line);
            g
        } else {
            Vec::new()
        };
        if !attributed.is_null() {
            CFRelease(attributed);
        }
        CFRelease(text);
        glyphs
    }
}

/// Every glyph's box from CoreText's runs: the string index of its character (turned into a
/// UTF-8 byte index) and its x extent.
#[cfg(target_os = "macos")]
unsafe fn glyph_boxes(s: &str, line: sys::CFTypeRef, scale: f32) -> Vec<(usize, f32, f32)> {
    use sys::*;
    // UTF-16 index -> UTF-8 byte index.
    let mut map = Vec::with_capacity(s.len() + 1);
    for (b, ch) in s.char_indices() {
        for _ in 0..ch.len_utf16() {
            map.push(b);
        }
    }
    map.push(s.len());
    let runs = CTLineGetGlyphRuns(line);
    if runs.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for r in 0..CFArrayGetCount(runs) {
        let run = CFArrayGetValueAtIndex(runs, r);
        if run.is_null() {
            continue;
        }
        let n = CTRunGetGlyphCount(run);
        if n <= 0 {
            continue;
        }
        let all = CFRange { location: 0, length: 0 };
        let mut idx = vec![0isize; n as usize];
        let mut pos = vec![CGPoint { x: 0.0, y: 0.0 }; n as usize];
        let mut adv = vec![CGSize { width: 0.0, height: 0.0 }; n as usize];
        CTRunGetStringIndices(run, all, idx.as_mut_ptr());
        CTRunGetPositions(run, all, pos.as_mut_ptr());
        CTRunGetAdvances(run, all, adv.as_mut_ptr());
        for g in 0..n as usize {
            let b = map.get(idx[g].max(0) as usize).copied().unwrap_or(s.len());
            let (x0, x1) = (pos[g].x, pos[g].x + adv[g].width);
            out.push((b, (x0.min(x1) as f32) / scale, (x0.max(x1) as f32) / scale));
        }
    }
    out
}

#[cfg(target_os = "windows")]
fn render(s: &str, size: f32, font: Font, scale: f32) -> Line {
    crate::text_win::render(s, size, font, scale)
}

#[cfg(target_os = "linux")]
fn render(s: &str, size: f32, font: Font, scale: f32) -> Line {
    crate::text_linux::render(s, size, font, scale).unwrap_or_else(|| placeholder(s, size, scale))
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
fn render(s: &str, size: f32, _font: Font, scale: f32) -> Line {
    placeholder(s, size, scale)
}

/// Grey boxes, one per character: what is drawn when no text engine is available (a Linux
/// without FreeType or fontconfig, or a platform without a text path).
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub(crate) fn placeholder(s: &str, size: f32, scale: f32) -> Line {
    let n = s.chars().count();
    let cw = (size * scale * 0.55).ceil() as usize;
    let h = (size * scale * 1.2).ceil() as usize;
    let w = (n * cw).max(1);
    let mut data = vec![0u8; w * h];
    for i in 0..n {
        for y in h / 4..h * 3 / 4 {
            for x in i * cw + 1..(i + 1) * cw - 1 {
                data[y * w + x] = 90;
            }
        }
    }
    Line { mask: Mask { w, h, data }, color: None, width: w as f32 / scale, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() }
}

#[cfg(all(test, target_os = "macos"))]
mod span_tests {
    use super::*;

    #[test]
    fn mac_medium_weight_and_color_emoji_render() {
        let reg = render("ModelDive", 20.0, Font::Regular, 2.0);
        let med = render("ModelDive", 20.0, Font::Medium, 2.0);
        let bold = render("ModelDive", 20.0, Font::Bold, 2.0);
        assert_ne!(med.mask.data, bold.mask.data, "Font::Medium must differ from Font::Bold on macOS");
        assert_ne!(med.mask.data, reg.mask.data, "Font::Medium must differ from Font::Regular on macOS");

        let emoji_line = render("Hello 🚀", 20.0, Font::Regular, 2.0);
        let color = emoji_line.color.as_ref().expect("color emoji line must carry RGBA color layer");
        assert!(color.iter().any(|&p| {
            let a = (p >> 24) & 0xFF;
            let r = (p >> 16) & 0xFF;
            let g = (p >> 8) & 0xFF;
            let b = p & 0xFF;
            a > 0 && (r != g || g != b)
        }), "color emoji layer must contain non-grayscale colored pixels");
        assert!(emoji_line.mask.data.iter().any(|&v| v > 128), "monochrome text beside emoji must still populate mask");
    }

    #[test]
    fn latin_word_in_an_rtl_line_is_found_where_it_is_drawn() {
        let mut t = Text::new();
        let s = "يستخدم النموذج RMSNorm قبل كل كتلة";
        let i = s.find("RMSNorm").unwrap();
        let spans = t.span(s, i..i + 7, 16.0, Font::Regular, 2.0).unwrap();
        assert_eq!(spans.len(), 1, "{spans:?}");
        let (l, r) = spans[0];
        let w = t.width("RMSNorm", 16.0, Font::Regular, 2.0);
        assert!(((r - l) - w).abs() < 2.0, "{l} {r} {w}");
        // The prefix method would put it at the prefix's width from the left; CoreText puts the
        // Latin word in the middle of the line, with the Arabic before it on its right.
        let total = t.width(s, 16.0, Font::Regular, 2.0);
        let after = t.width(&s[i + 7..], 16.0, Font::Regular, 2.0);
        assert!((l - after).abs() < 6.0, "left {l} vs width of the text after it {after} (line {total})");
        // An Arabic word: one piece too, inside the line.
        let j = s.find("كتلة").unwrap();
        let a = t.span(s, j..s.len(), 16.0, Font::Regular, 2.0).unwrap();
        assert_eq!(a.len(), 1);
        assert!(a[0].0 < 2.0, "the last Arabic word is drawn leftmost: {a:?}");
    }
}

#[cfg(test)]
mod wrap_tests {
    use super::*;

    #[test]
    fn a_very_long_paragraph_wraps_fast_and_whole() {
        let mut t = Text::new();
        let s = "lorem ipsum dolor سلام 世界 ".repeat(8000);
        let began = std::time::Instant::now();
        let lines = t.wrap_preserving(&s, 300.0, 13.0, Font::Regular, 2.0);
        assert!(began.elapsed().as_secs_f32() < 5.0, "{:?}", began.elapsed());
        assert_eq!(lines.concat(), s);
        for l in lines.iter().take(400) {
            assert!(t.width(l.trim_end(), 13.0, Font::Regular, 2.0) <= 302.0, "{l}");
        }
    }

    #[test]
    fn languages_without_spaces_wrap_within_the_width() {
        let mut t = Text::new();
        for s in ["ข้อความผ่านตัวตัดโทเค็นก่อนซึ่งตัดข้อความเป็นโทเค็นทั้งคำส่วนของคำหรือสัญลักษณ์", "Qwen2.5-1.5B-Instruct についての短いアニメーション講座。そのモデル自身の数値で説明します。", "文本首先经过分词器，分词器把它切成词元：整个单词、单词的一部分或符号。"] {
            let lines = t.wrap(s, 160.0, 14.0, Font::Regular, 2.0);
            assert!(lines.len() > 1, "{lines:?}");
            assert_eq!(lines.concat().replace(' ', ""), s.replace(' ', ""));
            for l in &lines {
                assert!(t.width(l, 14.0, Font::Regular, 2.0) <= 161.0, "{l}");
            }
            // The first line is filled, not cut short before a long run without spaces.
            assert!(t.width(&lines[0], 14.0, Font::Regular, 2.0) > 100.0, "{lines:?}");
        }
    }
}
