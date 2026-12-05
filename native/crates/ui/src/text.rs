//! Text: shaped and rasterised by the operating system's text engine (CoreText on macOS, GDI on
//! Windows, FreeType with fontconfig on Linux), kept as alpha masks and drawn in any colour.
//! CoreText and GDI handle every script, right-to-left text, ligatures and fallback fonts; the
//! FreeType path does its own right-to-left order and Arabic forms (see `shape`).

use std::collections::HashMap;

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

pub struct Text {
    wraps: HashMap<(String, u32, u32, u16, Font), Vec<String>>,
    widths: HashMap<(String, u32, u16, Font), f32>,
    cache: HashMap<(String, u32, u16, Font), Line>,
    used: HashMap<(String, u32, u16, Font), u64>,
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
        Text { wraps: HashMap::new(), widths: HashMap::new(), cache: HashMap::new(), used: HashMap::new(), cache_bytes: 0, frame: 0 }
    }

    /// Call once per frame: enforce a hard entry + byte cap with LRU eviction.
    pub fn next_frame(&mut self) {
        self.frame += 1;
        const MAX_ENTRIES: usize = 3500;
        const MAX_BYTES: usize = 48 * 1024 * 1024;
        if self.cache.len() > MAX_ENTRIES || self.cache_bytes > MAX_BYTES {
            let mut order: Vec<(_, u64)> = self.used.iter().map(|(k, &f)| (k.clone(), f)).collect();
            order.sort_by_key(|&(_, f)| f);
            let target_entries = MAX_ENTRIES * 3 / 4;
            let target_bytes = MAX_BYTES * 3 / 4;
            for (k, _) in order {
                if self.cache.len() <= target_entries && self.cache_bytes <= target_bytes {
                    break;
                }
                if let Some(removed) = self.cache.remove(&k) {
                    self.cache_bytes = self.cache_bytes.saturating_sub(removed.mask.data.len());
                }
                self.used.remove(&k);
            }
        }
    }

    fn line(&mut self, s: &str, size: f32, font: Font, scale: f32) -> &Line {
        let scale = safe_scale(scale);
        let font = shaping_font(s, font);
        let px = (size * scale * 4.0).round().max(1.0) as u32; // quarter-pixel sizes
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let key = (s.to_string(), px, sc, font);
        self.used.insert(key.clone(), self.frame);
        if !self.cache.contains_key(&key) {
            let line = render(s, px as f32 / 4.0 / scale, font, scale);
            self.cache_bytes = self.cache_bytes.saturating_add(line.mask.data.len());
            self.cache.insert(key.clone(), line);
        }
        &self.cache[&key]
    }

    /// The per-glyph visual boxes `(utf8_byte_start, left_x, right_x)` of a laid-out line,
    /// without cloning or re-sorting on every character lookup.
    pub(crate) fn line_glyphs(&mut self, s: &str, size: f32, font: Font, scale: f32) -> &[(usize, f32, f32)] {
        if s.is_empty() {
            return &[];
        }
        &self.line(s, size, font, scale).glyphs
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
        let key = (s.to_string(), px, sc, font);
        if let Some(&w) = self.widths.get(&key) {
            return w;
        }
        if let Some(l) = self.cache.get(&key) {
            let w = l.width;
            if self.widths.len() > 8000 {
                self.widths.clear();
            }
            self.widths.insert(key, w);
            return w;
        }
        #[cfg(target_os = "macos")]
        let w = mac_width(s, px as f32 / 4.0 / scale, font, scale);
        #[cfg(not(target_os = "macos"))]
        let w = self.line(s, size, font, scale).width;
        if self.widths.len() > 8000 {
            self.widths.clear();
        }
        self.widths.insert(key, w);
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
        let line = self.line(s, size, font, scale);
        if line.glyphs.is_empty() {
            return None;
        }
        // Walk the glyphs in drawn order; a run of glyphs inside the range is one piece.
        let mut all: Vec<(usize, f32, f32)> = line.glyphs.clone();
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
        let scale = canvas.scale;
        let line = self.line(s, size, font, scale);
        let top = ((baseline - line.ascent) * scale).round() as i64;
        let left = (x * scale).round() as i64 - line.pad;
        canvas.draw_mask_px(&line.mask, left, top, color);
        line.width
    }

    /// Draw text vertically centred in a rectangle; `align` 0 = left, 0.5 = centre, 1 = right.
    /// Text too wide is cut with an ellipsis.
    pub fn draw_in(&mut self, canvas: &mut Canvas, s: &str, r: Rect, size: f32, font: Font, color: Color, align: f32) {
        let scale = canvas.scale;
        let fitted = self.fit(s, r.w, size, font, scale);
        let w = self.width(&fitted, size, font, scale);
        let x = r.x + (r.w - w).max(0.0) * align;
        let baseline = r.y + r.h / 2.0 + size * 0.36;
        self.draw(canvas, &fitted, x, baseline, size, font, color);
    }

    /// `s`, shortened with "…" until it fits in `width`.
    pub fn fit(&mut self, s: &str, width: f32, size: f32, font: Font, scale: f32) -> String {
        if width <= 0.0 || s.is_empty() {
            return String::new();
        }
        if self.width(s, size, font, scale) <= width {
            return s.to_string();
        }
        let chars: Vec<char> = s.chars().collect();
        let (mut lo, mut hi) = (0usize, chars.len().saturating_sub(1));
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let t: String = chars[..mid].iter().collect::<String>() + "…";
            if self.width(&t, size, font, scale) <= width {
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
        if lo == 0 && self.width("…", size, font, scale) > width {
            return String::new();
        }
        chars[..lo].iter().collect::<String>() + "…"
    }

    /// Break text into lines no wider than `width`, where the language allows a break: at
    /// spaces, between Chinese, Japanese and Korean characters, and (on macOS, by the system's
    /// dictionary) between Thai, Lao or Khmer words. Results are cached.
    pub fn wrap(&mut self, s: &str, width: f32, size: f32, font: Font, scale: f32) -> Vec<String> {
        let scale = safe_scale(scale);
        let sc = (scale * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
        let key = (s.to_string(), (width * 4.0).max(0.0) as u32, (size * scale * 4.0).round().max(1.0) as u32, sc, font);
        if let Some(v) = self.wraps.get(&key) {
            return v.clone();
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
        self.wraps.insert(key, out.clone());
        out
    }

    /// Like `wrap`, but preserves every character (including trailing spaces) so each wrapped
    /// line maps contiguously back to character offsets in editable multi-line text.
    pub fn wrap_preserving(&mut self, para: &str, width: f32, size: f32, font: Font, scale: f32) -> Vec<String> {
        let scale = safe_scale(scale);
        #[cfg(target_os = "macos")]
        {
            mac_wrap(para, width, size, font, scale, false)
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.wrap_simple(para, width, size, font, scale, false)
        }
    }

    /// Breaks at spaces and between CJK characters, measuring as it goes; a piece longer than
    /// the line is cut by characters.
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
                out.push(chars[..lo].iter().collect());
                line = chars[lo..].iter().collect();
            }
        }
        out.push(if trim { line.trim_end().to_string() } else { line });
        out
    }
}

fn safe_scale(scale: f32) -> f32 {
    if scale.is_finite() && scale > 0.0 { scale.max(0.25) } else { 1.0 }
}

fn is_cluster_continuation(c: char) -> bool {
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
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200D
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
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
    use sys::*;
    if para.is_empty() {
        return vec![String::new()];
    }
    let scale = safe_scale(scale);
    let font = shaping_font(para, font);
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
        let ct_font = cached_font(font, (size * scale) as f64);
        let text = CFStringCreateWithBytes(std::ptr::null(), para.as_ptr(), para.len() as isize, 0x0800_0100, 0);
        if ct_font.is_null() || text.is_null() {
            if !text.is_null() {
                CFRelease(text);
            }
            return vec![if trim { para.trim_end().to_string() } else { para.to_string() }];
        }
        let keys = [kCTFontAttributeName];
        let values = [ct_font];
        let attrs = CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), values.as_ptr(), 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        let attributed = if !attrs.is_null() { CFAttributedStringCreate(std::ptr::null(), text, attrs) } else { std::ptr::null() };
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
                let slice = &para[map[start]..map[start + k]];
                out.push(if trim { slice.trim_end().to_string() } else { slice.to_string() });
                start += k;
            }
            CFRelease(ts);
        } else {
            out.push(if trim { para.trim_end().to_string() } else { para.to_string() });
        }
        if !attributed.is_null() {
            CFRelease(attributed);
        }
        if !attrs.is_null() {
            CFRelease(attrs);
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
        let ct_font = cached_font(font, (size * scale) as f64);
        let text = CFStringCreateWithBytes(std::ptr::null(), s.as_ptr(), s.len() as isize, 0x0800_0100, 0);
        if ct_font.is_null() || text.is_null() {
            if !text.is_null() {
                CFRelease(text);
            }
            return 0.0;
        }
        let keys = [kCTFontAttributeName];
        let values = [ct_font];
        let attrs = CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), values.as_ptr(), 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        let attributed = if !attrs.is_null() { CFAttributedStringCreate(std::ptr::null(), text, attrs) } else { std::ptr::null() };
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
        if !attrs.is_null() {
            CFRelease(attrs);
        }
        CFRelease(text);
        (w as f32 / scale).max(0.0)
    }
}

#[cfg(target_os = "macos")]
unsafe fn cached_font(font: Font, px: f64) -> sys::CFTypeRef {
    use std::cell::RefCell;
    use sys::*;
    thread_local! {
        static FONTS: RefCell<HashMap<(Font, u32), usize>> = RefCell::new(HashMap::new());
    }
    if !px.is_finite() || px <= 0.0 {
        return std::ptr::null();
    }
    let key = (font, (px * 4.0).round() as u32);
    FONTS.with(|m| {
        let mut m = m.borrow_mut();
        if let Some(&ptr) = m.get(&key) {
            return ptr as CFTypeRef;
        }
        if m.len() >= 256 {
            for &ptr in m.values() {
                if ptr != 0 {
                    CFRelease(ptr as CFTypeRef);
                }
            }
            m.clear();
        }
        let f = match font {
            Font::Regular => CTFontCreateUIFontForLanguage(2, px, std::ptr::null()),
            Font::Medium | Font::Bold => CTFontCreateUIFontForLanguage(3, px, std::ptr::null()),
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
        if !f.is_null() {
            m.insert(key, f as usize);
        }
        f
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
        pub fn CFDictionaryCreate(alloc: CFTypeRef, keys: *const CFTypeRef, values: *const CFTypeRef, n: isize, kcb: *const c_void, vcb: *const c_void) -> CFTypeRef;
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
        pub fn CTLineCreateWithAttributedString(s: CFTypeRef) -> CFTypeRef;
        pub fn CTLineGetTypographicBounds(line: CFTypeRef, ascent: *mut f64, descent: *mut f64, leading: *mut f64) -> f64;
        pub fn CTLineDraw(line: CFTypeRef, ctx: CFTypeRef);
        pub fn CTTypesetterCreateWithAttributedString(s: CFTypeRef) -> CFTypeRef;
        pub fn CTTypesetterSuggestLineBreak(ts: CFTypeRef, start: isize, width: f64) -> isize;
        pub fn CTLineGetGlyphRuns(line: CFTypeRef) -> CFTypeRef;
        pub fn CTRunGetGlyphCount(run: CFTypeRef) -> isize;
        pub fn CTRunGetStringIndices(run: CFTypeRef, range: CFRange, buffer: *mut isize);
        pub fn CTRunGetPositions(run: CFTypeRef, range: CFRange, buffer: *mut CGPoint);
        pub fn CTRunGetAdvances(run: CFTypeRef, range: CFRange, buffer: *mut CGSize);
        pub static kCTFontAttributeName: CFTypeRef;
        pub static kCTForegroundColorFromContextAttributeName: CFTypeRef;
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        pub fn CGColorSpaceCreateDeviceGray() -> CFTypeRef;
        pub fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bits: usize, row: usize, space: CFTypeRef, info: u32) -> CFTypeRef;
        pub fn CGContextSetGrayFillColor(ctx: CFTypeRef, gray: f64, alpha: f64);
        pub fn CGContextSetTextPosition(ctx: CFTypeRef, x: f64, y: f64);
        pub fn CGContextSetShouldSmoothFonts(ctx: CFTypeRef, v: bool);
        pub fn CGContextSetAllowsFontSmoothing(ctx: CFTypeRef, v: bool);
        pub fn CGContextRelease(ctx: CFTypeRef);
        pub fn CGColorSpaceRelease(space: CFTypeRef);
    }
}

#[cfg(target_os = "macos")]
fn render(s: &str, size: f32, font: Font, scale: f32) -> Line {
    use sys::*;
    let scale = safe_scale(scale);
    unsafe {
        let px = (size * scale) as f64;
        let ct_font = cached_font(font, px);
        let text = CFStringCreateWithBytes(std::ptr::null(), s.as_ptr(), s.len() as isize, 0x0800_0100, 0);
        if ct_font.is_null() || text.is_null() {
            if !text.is_null() {
                CFRelease(text);
            }
            return Line { mask: Mask { w: 1, h: 1, data: vec![0] }, width: 0.0, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() };
        }
        let keys = [kCTFontAttributeName, kCTForegroundColorFromContextAttributeName];
        let values = [ct_font, kCFBooleanTrue];
        let attrs = CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), values.as_ptr(), 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        let attributed = if !attrs.is_null() { CFAttributedStringCreate(std::ptr::null(), text, attrs) } else { std::ptr::null() };
        let line = if !attributed.is_null() { CTLineCreateWithAttributedString(attributed) } else { std::ptr::null() };
        if line.is_null() {
            if !attributed.is_null() {
                CFRelease(attributed);
            }
            if !attrs.is_null() {
                CFRelease(attrs);
            }
            CFRelease(text);
            return Line { mask: Mask { w: 1, h: 1, data: vec![0] }, width: 0.0, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() };
        }
        let (mut ascent, mut descent, mut leading) = (0f64, 0f64, 0f64);
        let width = CTLineGetTypographicBounds(line, &mut ascent, &mut descent, &mut leading);
        let pad = 2i64;
        let w = (width.ceil() as i64 + pad * 2).clamp(1, 16384) as usize;
        let h = ((ascent + descent).ceil() as i64 + 2).clamp(1, 4096) as usize;
        let mut data = vec![0u8; w.saturating_mul(h)];
        let space = CGColorSpaceCreateDeviceGray();
        if !space.is_null() {
            let ctx = CGBitmapContextCreate(data.as_mut_ptr() as *mut _, w, h, 8, w, space, 0);
            if !ctx.is_null() {
                CGContextSetAllowsFontSmoothing(ctx, false);
                CGContextSetShouldSmoothFonts(ctx, false);
                CGContextSetGrayFillColor(ctx, 1.0, 1.0);
                // CoreGraphics counts y upwards from the bottom; the baseline sits `descent` above it.
                CGContextSetTextPosition(ctx, pad as f64, descent.ceil() + 1.0);
                CTLineDraw(line, ctx);
                CGContextRelease(ctx);
            }
            CGColorSpaceRelease(space);
        }
        let glyphs = glyph_boxes(s, line, scale);
        CFRelease(line);
        CFRelease(attributed);
        CFRelease(attrs);
        CFRelease(text);
        // Rows come out top row first in memory, which is what the canvas expects.
        let asc = ((h as f64) - descent.ceil() - 1.0) as f32;
        Line { mask: Mask { w, h, data }, width: (width as f32 / scale).max(0.0), ascent: asc / scale, descent: descent as f32 / scale, pad, glyphs }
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
    Line { mask: Mask { w, h, data }, width: w as f32 / scale, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() }
}

#[cfg(all(test, target_os = "macos"))]
mod span_tests {
    use super::*;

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
