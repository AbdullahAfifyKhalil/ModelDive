//! Text on Windows through DirectWrite (`dwrite.dll`) with an automatic GDI fallback when
//! DirectWrite is unavailable.
//!
//! DirectWrite provides full OpenType GSUB/GPOS shaping (Arabic, Urdu Nastaliq, Devanagari,
//! Bengali, Thai, CJK, Hebrew), automatic system font fallback, fast measure-only layout
//! (`IDWriteTextLayout::GetMetrics`), and full-color emoji via `IDWriteFactory2::TranslateColorGlyphRun`.
//!
//! Zero external crates: COM interfaces are called directly through their documented `dwrite.h` /
//! `dwrite_2.h` vtables, and all COM/GDI handles are released in `Drop` wrappers.

#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;

use crate::canvas::Mask;
use crate::text::{Font, Line};

type HANDLE = *mut c_void;
type HMODULE = HANDLE;
type HDC = HANDLE;
type HFONT = HANDLE;
type HBITMAP = HANDLE;
type HGDIOBJ = HANDLE;
type BOOL = i32;
type UINT = u32;
type DWORD = u32;
type WORD = u16;
type LONG = i32;
type HRESULT = i32;
type LPCWSTR = *const u16;

#[repr(C)]
#[derive(Clone, Copy)]
struct GUID {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct RECT {
    left: LONG,
    top: LONG,
    right: LONG,
    bottom: LONG,
}

#[repr(C)]
#[derive(Default)]
struct SIZE {
    cx: LONG,
    cy: LONG,
}

#[repr(C)]
#[derive(Default)]
struct TEXTMETRICW {
    tmHeight: LONG,
    tmAscent: LONG,
    tmDescent: LONG,
    tmInternalLeading: LONG,
    tmExternalLeading: LONG,
    tmAveCharWidth: LONG,
    tmMaxCharWidth: LONG,
    tmWeight: LONG,
    tmOverhang: LONG,
    tmDigitizedAspectX: LONG,
    tmDigitizedAspectY: LONG,
    tmFirstChar: u16,
    tmLastChar: u16,
    tmDefaultChar: u16,
    tmBreakChar: u16,
    tmItalic: u8,
    tmUnderlined: u8,
    tmStruckOut: u8,
    tmPitchAndFamily: u8,
    tmCharSet: u8,
}

#[repr(C)]
struct BITMAPINFO {
    biSize: DWORD,
    biWidth: LONG,
    biHeight: LONG,
    biPlanes: WORD,
    biBitCount: WORD,
    biCompression: DWORD,
    biSizeImage: DWORD,
    biXPelsPerMeter: LONG,
    biYPelsPerMeter: LONG,
    biClrUsed: DWORD,
    biClrImportant: DWORD,
    bmiColors: [u32; 1],
}

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: LPCWSTR) -> HMODULE;
    fn GetProcAddress(module: HMODULE, name: *const u8) -> *const c_void;
}

#[link(name = "gdi32")]
extern "system" {
    fn CreateFontW(height: i32, width: i32, escapement: i32, orientation: i32, weight: i32, italic: DWORD, underline: DWORD, strike: DWORD, charset: DWORD, out_precision: DWORD, clip_precision: DWORD, quality: DWORD, pitch: DWORD, face: LPCWSTR) -> HFONT;
    fn CreateCompatibleDC(hdc: HDC) -> HDC;
    fn DeleteDC(hdc: HDC) -> BOOL;
    fn CreateDIBSection(hdc: HDC, info: *const BITMAPINFO, usage: UINT, bits: *mut *mut c_void, section: HANDLE, offset: DWORD) -> HBITMAP;
    fn SelectObject(hdc: HDC, obj: HGDIOBJ) -> HGDIOBJ;
    fn DeleteObject(obj: HGDIOBJ) -> BOOL;
    fn SetBkMode(hdc: HDC, mode: i32) -> i32;
    fn SetTextColor(hdc: HDC, color: DWORD) -> DWORD;
    fn SetTextAlign(hdc: HDC, align: UINT) -> UINT;
    fn GetTextMetricsW(hdc: HDC, tm: *mut TEXTMETRICW) -> BOOL;
    fn GetTextExtentPoint32W(hdc: HDC, s: LPCWSTR, n: i32, size: *mut SIZE) -> BOOL;
    fn GetTextExtentExPointW(hdc: HDC, s: LPCWSTR, n: i32, max: i32, fit: *mut i32, dx: *mut i32, size: *mut SIZE) -> BOOL;
    fn ExtTextOutW(hdc: HDC, x: i32, y: i32, options: UINT, rect: *const c_void, s: LPCWSTR, n: UINT, dx: *const i32) -> BOOL;
    fn GdiFlush() -> BOOL;
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

// ---------------------------------------------------------------------------------------------
// DirectWrite COM ABI (zero external crates)

const S_OK: HRESULT = 0;
const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;

const DWRITE_FACTORY_TYPE_SHARED: u32 = 0;
const DWRITE_FONT_WEIGHT_NORMAL: u32 = 400;
const DWRITE_FONT_WEIGHT_SEMI_BOLD: u32 = 600;
const DWRITE_FONT_WEIGHT_BOLD: u32 = 700;
const DWRITE_FONT_STYLE_NORMAL: u32 = 0;
const DWRITE_FONT_STRETCH_NORMAL: u32 = 5;
const DWRITE_WORD_WRAPPING_NO_WRAP: u32 = 1;
const DWRITE_MEASURING_MODE_NATURAL: u32 = 0;
const DWRITE_RENDERING_MODE_ALIASED: u32 = 1;
const DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC: u32 = 5;
const DWRITE_TEXTURE_ALIASED_1X1: u32 = 0;
const DWRITE_TEXTURE_CLEARTYPE_3X1: u32 = 1;

const IID_IUNKNOWN: GUID = GUID {
    data1: 0x0000_0000,
    data2: 0x0000,
    data3: 0x0000,
    data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};
const IID_IDWRITE_FACTORY: GUID = GUID {
    data1: 0xb859_ee5a,
    data2: 0xd838,
    data3: 0x4b5b,
    data4: [0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48],
};
const IID_IDWRITE_FACTORY2: GUID = GUID {
    data1: 0x0439_fc60,
    data2: 0xca44,
    data3: 0x4994,
    data4: [0x8d, 0xee, 0x3a, 0x9a, 0xf7, 0xb7, 0x32, 0xec],
};
const IID_IDWRITE_PIXEL_SNAPPING: GUID = GUID {
    data1: 0xeaf3_a2da,
    data2: 0xecf4,
    data3: 0x4d24,
    data4: [0xb6, 0x44, 0xb3, 0x4f, 0x68, 0x42, 0x02, 0x4b],
};
const IID_IDWRITE_TEXT_RENDERER: GUID = GUID {
    data1: 0xef8a_8135,
    data2: 0x5cc6,
    data3: 0x45fe,
    data4: [0x88, 0x25, 0xc5, 0xa0, 0x72, 0x4e, 0xb8, 0x19],
};

#[repr(C)]
#[derive(Clone, Copy)]
struct DWRITE_MATRIX {
    m11: f32,
    m12: f32,
    m21: f32,
    m22: f32,
    dx: f32,
    dy: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DWRITE_TEXT_METRICS {
    left: f32,
    top: f32,
    width: f32,
    widthIncludingTrailingWhitespace: f32,
    height: f32,
    layoutWidth: f32,
    layoutHeight: f32,
    maxBidiReorderingDepth: u32,
    lineCount: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DWRITE_LINE_METRICS {
    length: u32,
    trailingWhitespaceLength: u32,
    newlineLength: u32,
    height: f32,
    baseline: f32,
    isTrimmed: BOOL,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DWRITE_GLYPH_OFFSET {
    advanceOffset: f32,
    ascenderOffset: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DWRITE_GLYPH_RUN {
    fontFace: *mut c_void,
    fontEmSize: f32,
    glyphCount: u32,
    glyphIndices: *const u16,
    glyphAdvances: *const f32,
    glyphOffsets: *const DWRITE_GLYPH_OFFSET,
    isSideways: BOOL,
    bidiLevel: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DWRITE_GLYPH_RUN_DESCRIPTION {
    localeName: LPCWSTR,
    string: LPCWSTR,
    stringLength: u32,
    clusterMap: *const u16,
    textPosition: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DWRITE_COLOR_F {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DWRITE_COLOR_GLYPH_RUN {
    glyphRun: DWRITE_GLYPH_RUN,
    glyphRunDescription: *const DWRITE_GLYPH_RUN_DESCRIPTION,
    baselineOriginX: f32,
    baselineOriginY: f32,
    runColor: DWRITE_COLOR_F,
    paletteIndex: u16,
}

#[inline]
unsafe fn com_vtable(obj: *mut c_void) -> *const *const c_void {
    *(obj as *const *const *const c_void)
}

unsafe fn com_release(obj: *mut c_void) {
    if !obj.is_null() {
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*com_vtable(obj).add(2));
        f(obj);
    }
}

unsafe fn com_query_interface(obj: *mut c_void, iid: &GUID) -> *mut c_void {
    if obj.is_null() {
        return std::ptr::null_mut();
    }
    let f: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*com_vtable(obj));
    let mut out = std::ptr::null_mut();
    if f(obj, iid, &mut out) >= 0 {
        out
    } else {
        std::ptr::null_mut()
    }
}

fn guid_eq(a: &GUID, b: &GUID) -> bool {
    a.data1 == b.data1 && a.data2 == b.data2 && a.data3 == b.data3 && a.data4 == b.data4
}

struct ComPtr(*mut c_void);

impl Drop for ComPtr {
    fn drop(&mut self) {
        unsafe { com_release(self.0) };
        self.0 = std::ptr::null_mut();
    }
}

struct DWriteEngine {
    factory: *mut c_void,
    factory2: *mut c_void,
    formats: HashMap<(Font, u32), *mut c_void>,
}

impl Drop for DWriteEngine {
    fn drop(&mut self) {
        unsafe {
            for (_, fmt) in self.formats.drain() {
                com_release(fmt);
            }
            com_release(self.factory2);
            com_release(self.factory);
        }
        self.factory2 = std::ptr::null_mut();
        self.factory = std::ptr::null_mut();
    }
}

impl DWriteEngine {
    fn open() -> Option<Self> {
        unsafe {
            let dll = LoadLibraryW(wide("dwrite.dll").as_ptr());
            if dll.is_null() {
                return None;
            }
            let sym = GetProcAddress(dll, b"DWriteCreateFactory\0".as_ptr());
            if sym.is_null() {
                return None;
            }
            let create: unsafe extern "system" fn(u32, *const GUID, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(sym);
            let mut factory = std::ptr::null_mut();
            if create(DWRITE_FACTORY_TYPE_SHARED, &IID_IDWRITE_FACTORY, &mut factory) < 0 || factory.is_null() {
                return None;
            }
            let factory2 = com_query_interface(factory, &IID_IDWRITE_FACTORY2);
            Some(Self { factory, factory2, formats: HashMap::new() })
        }
    }

    fn format_for(&mut self, font: Font, px: f32) -> Option<*mut c_void> {
        let key = (font, (px * 4.0).round().max(1.0) as u32);
        if let Some(&fmt) = self.formats.get(&key) {
            return Some(fmt);
        }
        if self.formats.len() >= 256 {
            for (_, f) in self.formats.drain() {
                unsafe { com_release(f) };
            }
        }
        let (family, weight, size) = match font {
            Font::Regular => ("Segoe UI", DWRITE_FONT_WEIGHT_NORMAL, px),
            Font::Medium => ("Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, px),
            Font::Bold => ("Segoe UI", DWRITE_FONT_WEIGHT_BOLD, px),
            Font::Mono => ("Consolas", DWRITE_FONT_WEIGHT_NORMAL, px * 0.95),
        };
        let fam_w = wide(family);
        let loc_w = wide("");
        unsafe {
            // IDWriteFactory::CreateTextFormat is vtable slot 15.
            type CreateTextFormatFn = unsafe extern "system" fn(
                *mut c_void,
                LPCWSTR,
                *mut c_void,
                u32,
                u32,
                u32,
                f32,
                LPCWSTR,
                *mut *mut c_void,
            ) -> HRESULT;
            let create_fmt: CreateTextFormatFn = std::mem::transmute(*com_vtable(self.factory).add(15));
            let mut fmt = std::ptr::null_mut();
            let hr = create_fmt(
                self.factory,
                fam_w.as_ptr(),
                std::ptr::null_mut(),
                weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                size.max(1.0),
                loc_w.as_ptr(),
                &mut fmt,
            );
            if hr < 0 || fmt.is_null() {
                return None;
            }
            // IDWriteTextFormat::SetWordWrapping is vtable slot 5.
            let set_wrap: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT =
                std::mem::transmute(*com_vtable(fmt).add(5));
            let _ = set_wrap(fmt, DWRITE_WORD_WRAPPING_NO_WRAP);
            self.formats.insert(key, fmt);
            Some(fmt)
        }
    }

    fn create_layout(&mut self, utf16: &[u16], font: Font, px: f32) -> Option<ComPtr> {
        let fmt = self.format_for(font, px)?;
        unsafe {
            // IDWriteFactory::CreateTextLayout is vtable slot 18.
            type CreateLayoutFn = unsafe extern "system" fn(
                *mut c_void,
                LPCWSTR,
                u32,
                *mut c_void,
                f32,
                f32,
                *mut *mut c_void,
            ) -> HRESULT;
            let create: CreateLayoutFn = std::mem::transmute(*com_vtable(self.factory).add(18));
            let mut layout = std::ptr::null_mut();
            let hr = create(self.factory, utf16.as_ptr(), utf16.len() as u32, fmt, 1.0e6, 1.0e6, &mut layout);
            if hr < 0 || layout.is_null() {
                return None;
            }
            Some(ComPtr(layout))
        }
    }

    fn measure_width(&mut self, s: &str, size: f32, font: Font, scale: f32) -> Option<f32> {
        let scale = if scale.is_finite() && scale > 0.0 { scale.max(0.25) } else { 1.0 };
        let px = (size * scale).clamp(1.0, 512.0);
        let utf16: Vec<u16> = s.encode_utf16().collect();
        if utf16.is_empty() {
            return Some(0.0);
        }
        let layout = self.create_layout(&utf16, font, px)?;
        unsafe {
            // IDWriteTextLayout::GetMetrics is vtable slot 60.
            let get_metrics: unsafe extern "system" fn(*mut c_void, *mut DWRITE_TEXT_METRICS) -> HRESULT =
                std::mem::transmute(*com_vtable(layout.0).add(60));
            let mut tm = DWRITE_TEXT_METRICS::default();
            if get_metrics(layout.0, &mut tm) < 0 {
                return None;
            }
            Some((tm.widthIncludingTrailingWhitespace.max(tm.width) / scale).max(0.0))
        }
    }

    fn render(&mut self, s: &str, size: f32, font: Font, scale: f32) -> Option<Line> {
        let scale = if scale.is_finite() && scale > 0.0 { scale.max(0.25) } else { 1.0 };
        let px = (size * scale).clamp(1.0, 512.0);
        let mut utf16 = Vec::with_capacity(s.len());
        let mut u16_to_byte = Vec::with_capacity(s.len() + 1);
        for (b, ch) in s.char_indices() {
            let mut buf = [0u16; 2];
            for &u in ch.encode_utf16(&mut buf).iter() {
                utf16.push(u);
                u16_to_byte.push(b);
            }
        }
        u16_to_byte.push(s.len());
        if utf16.is_empty() {
            return Some(Line {
                mask: Mask { w: 1, h: 1, data: vec![0] },
                color: None,
                width: 0.0,
                ascent: size * 0.9,
                descent: size * 0.3,
                pad: 0,
                glyphs: Vec::new(),
            });
        }
        let layout = self.create_layout(&utf16, font, px)?;
        unsafe {
            let get_metrics: unsafe extern "system" fn(*mut c_void, *mut DWRITE_TEXT_METRICS) -> HRESULT =
                std::mem::transmute(*com_vtable(layout.0).add(60));
            let get_line_metrics: unsafe extern "system" fn(*mut c_void, *mut DWRITE_LINE_METRICS, u32, *mut u32) -> HRESULT =
                std::mem::transmute(*com_vtable(layout.0).add(59));
            let mut tm = DWRITE_TEXT_METRICS::default();
            if get_metrics(layout.0, &mut tm) < 0 {
                return None;
            }
            let mut lm = DWRITE_LINE_METRICS::default();
            let mut actual = 0u32;
            let _ = get_line_metrics(layout.0, &mut lm, 1, &mut actual);
            let width = tm.widthIncludingTrailingWhitespace.max(tm.width).max(0.0);
            let ascent = if lm.baseline > 0.5 { lm.baseline.ceil() } else { (px * 0.85).ceil().max(1.0) };
            let descent = if lm.height > lm.baseline { (lm.height - lm.baseline).ceil() } else { (px * 0.25).ceil() };
            let pad = 2i64;
            let w = (width.ceil() as i64 + pad * 2).clamp(1, 16384) as usize;
            let h = ((ascent + descent) as i64 + 2).clamp(1, 4096) as usize;
            let total = w.checked_mul(h)?;

            let mut ctx = DrawCtx {
                factory: self.factory,
                factory2: self.factory2,
                scale,
                pad,
                w,
                h,
                data: vec![0u8; total],
                color: None,
                glyphs: Vec::new(),
                u16_to_byte: &u16_to_byte,
                text_len: s.len(),
            };
            let mut renderer = TextRenderer { vtbl: &TEXT_RENDERER_VTBL };
            // IDWriteTextLayout::Draw is vtable slot 58.
            let draw_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, f32, f32) -> HRESULT =
                std::mem::transmute(*com_vtable(layout.0).add(58));
            let hr = draw_fn(
                layout.0,
                &mut ctx as *mut DrawCtx as *mut c_void,
                &mut renderer as *mut TextRenderer as *mut c_void,
                0.0,
                0.0,
            );
            if hr < 0 {
                return None;
            }
            Some(Line {
                mask: Mask { w, h, data: ctx.data },
                color: ctx.color,
                width: width / scale,
                ascent: (ascent + 1.0) / scale,
                descent: descent / scale,
                pad,
                glyphs: ctx.glyphs,
            })
        }
    }
}

struct DrawCtx<'a> {
    factory: *mut c_void,
    factory2: *mut c_void,
    scale: f32,
    pad: i64,
    w: usize,
    h: usize,
    data: Vec<u8>,
    color: Option<Vec<u32>>,
    glyphs: Vec<(usize, f32, f32)>,
    u16_to_byte: &'a [usize],
    text_len: usize,
}

unsafe fn rasterize_run(
    ctx: &mut DrawCtx<'_>,
    glyph_run: *const DWRITE_GLYPH_RUN,
    origin_x: f32,
    origin_y: f32,
    color: Option<DWRITE_COLOR_F>,
) {
    if glyph_run.is_null() || (*glyph_run).glyphCount == 0 {
        return;
    }
    // IDWriteFactory::CreateGlyphRunAnalysis is vtable slot 23.
    type CreateAnalysisFn = unsafe extern "system" fn(
        *mut c_void,
        *const DWRITE_GLYPH_RUN,
        f32,
        *const DWRITE_MATRIX,
        u32,
        u32,
        f32,
        f32,
        *mut *mut c_void,
    ) -> HRESULT;
    let create_analysis: CreateAnalysisFn = std::mem::transmute(*com_vtable(ctx.factory).add(23));
    let mut analysis = std::ptr::null_mut();
    let mut tex_type = DWRITE_TEXTURE_CLEARTYPE_3X1;
    let hr = create_analysis(
        ctx.factory,
        glyph_run,
        1.0,
        std::ptr::null(),
        DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC,
        DWRITE_MEASURING_MODE_NATURAL,
        origin_x,
        origin_y,
        &mut analysis,
    );
    if hr < 0 || analysis.is_null() {
        tex_type = DWRITE_TEXTURE_ALIASED_1X1;
        let hr2 = create_analysis(
            ctx.factory,
            glyph_run,
            1.0,
            std::ptr::null(),
            DWRITE_RENDERING_MODE_ALIASED,
            DWRITE_MEASURING_MODE_NATURAL,
            origin_x,
            origin_y,
            &mut analysis,
        );
        if hr2 < 0 || analysis.is_null() {
            return;
        }
    }
    let _guard = ComPtr(analysis);
    // IDWriteGlyphRunAnalysis::GetAlphaTextureBounds (slot 3), CreateAlphaTexture (slot 4).
    let get_bounds: unsafe extern "system" fn(*mut c_void, u32, *mut RECT) -> HRESULT =
        std::mem::transmute(*com_vtable(analysis).add(3));
    let create_tex: unsafe extern "system" fn(*mut c_void, u32, *const RECT, *mut u8, u32) -> HRESULT =
        std::mem::transmute(*com_vtable(analysis).add(4));
    let mut bounds = RECT::default();
    if get_bounds(analysis, tex_type, &mut bounds) < 0 {
        if tex_type == DWRITE_TEXTURE_CLEARTYPE_3X1 {
            tex_type = DWRITE_TEXTURE_ALIASED_1X1;
            if get_bounds(analysis, tex_type, &mut bounds) < 0 {
                return;
            }
        } else {
            return;
        }
    }
    let bw = (bounds.right - bounds.left).max(0) as usize;
    let bh = (bounds.bottom - bounds.top).max(0) as usize;
    if bw == 0 || bh == 0 || bw > 16384 || bh > 4096 {
        return;
    }
    let bpp = if tex_type == DWRITE_TEXTURE_CLEARTYPE_3X1 { 3usize } else { 1usize };
    let Some(buf_size) = bw.checked_mul(bh).and_then(|n| n.checked_mul(bpp)) else { return };
    if buf_size > u32::MAX as usize {
        return;
    }
    let mut alpha = vec![0u8; buf_size];
    if create_tex(analysis, tex_type, &bounds, alpha.as_mut_ptr(), buf_size as u32) < 0 {
        return;
    }
    let ox = bounds.left as i64 + ctx.pad;
    let oy = bounds.top as i64 + 1;
    if let Some(c) = color {
        let total = ctx.w * ctx.h;
        let dst_buf = ctx.color.get_or_insert_with(|| vec![0u32; total]);
        let ca = c.a.clamp(0.0, 1.0);
        let cr = c.r.clamp(0.0, 1.0);
        let cg = c.g.clamp(0.0, 1.0);
        let cb = c.b.clamp(0.0, 1.0);
        for ry in 0..bh {
            let y = oy + ry as i64;
            if y < 0 || y >= ctx.h as i64 {
                continue;
            }
            for rx in 0..bw {
                let x = ox + rx as i64;
                if x < 0 || x >= ctx.w as i64 {
                    continue;
                }
                let a = if bpp == 3 {
                    let i = (ry * bw + rx) * 3;
                    ((77u32 * alpha[i] as u32 + 150u32 * alpha[i + 1] as u32 + 29u32 * alpha[i + 2] as u32 + 128) >> 8) as u8
                } else {
                    alpha[ry * bw + rx]
                };
                if a == 0 {
                    continue;
                }
                let sa = (ca * a as f32).round().clamp(0.0, 255.0) as u32;
                if sa == 0 {
                    continue;
                }
                let sr = (cr * sa as f32 + 0.5).clamp(0.0, 255.0) as u32;
                let sg = (cg * sa as f32 + 0.5).clamp(0.0, 255.0) as u32;
                let sb = (cb * sa as f32 + 0.5).clamp(0.0, 255.0) as u32;
                let slot = &mut dst_buf[y as usize * ctx.w + x as usize];
                let inv = 255 - sa;
                let d = *slot;
                let da = ((((d >> 24) & 0xFF) * inv + 127) / 255 + sa).min(255);
                let dr = ((((d >> 16) & 0xFF) * inv + 127) / 255 + sr).min(255);
                let dg = ((((d >> 8) & 0xFF) * inv + 127) / 255 + sg).min(255);
                let db = (((d & 0xFF) * inv + 127) / 255 + sb).min(255);
                *slot = (da << 24) | (dr << 16) | (dg << 8) | db;
            }
        }
    } else {
        for ry in 0..bh {
            let y = oy + ry as i64;
            if y < 0 || y >= ctx.h as i64 {
                continue;
            }
            for rx in 0..bw {
                let x = ox + rx as i64;
                if x < 0 || x >= ctx.w as i64 {
                    continue;
                }
                let a = if bpp == 3 {
                    let i = (ry * bw + rx) * 3;
                    ((77u32 * alpha[i] as u32 + 150u32 * alpha[i + 1] as u32 + 29u32 * alpha[i + 2] as u32 + 128) >> 8) as u8
                } else {
                    alpha[ry * bw + rx]
                };
                let dst = &mut ctx.data[y as usize * ctx.w + x as usize];
                *dst = (*dst).max(a);
            }
        }
    }
}

#[repr(C)]
struct TextRendererVtbl {
    query_interface: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    is_pixel_snapping_disabled: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut BOOL) -> HRESULT,
    get_current_transform: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut DWRITE_MATRIX) -> HRESULT,
    get_pixels_per_dip: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut f32) -> HRESULT,
    draw_glyph_run: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        f32,
        f32,
        u32,
        *const DWRITE_GLYPH_RUN,
        *const DWRITE_GLYPH_RUN_DESCRIPTION,
        *mut c_void,
    ) -> HRESULT,
    draw_underline: unsafe extern "system" fn(*mut c_void, *mut c_void, f32, f32, *const c_void, *mut c_void) -> HRESULT,
    draw_strikethrough: unsafe extern "system" fn(*mut c_void, *mut c_void, f32, f32, *const c_void, *mut c_void) -> HRESULT,
    draw_inline_object: unsafe extern "system" fn(*mut c_void, *mut c_void, f32, f32, *mut c_void, BOOL, BOOL, *mut c_void) -> HRESULT,
}

#[repr(C)]
struct TextRenderer {
    vtbl: *const TextRendererVtbl,
}

static TEXT_RENDERER_VTBL: TextRendererVtbl = TextRendererVtbl {
    query_interface: tr_query_interface,
    add_ref: tr_add_ref,
    release: tr_release,
    is_pixel_snapping_disabled: tr_is_pixel_snapping_disabled,
    get_current_transform: tr_get_current_transform,
    get_pixels_per_dip: tr_get_pixels_per_dip,
    draw_glyph_run: tr_draw_glyph_run,
    draw_underline: tr_noop_underline,
    draw_strikethrough: tr_noop_underline,
    draw_inline_object: tr_noop_inline,
};

unsafe extern "system" fn tr_query_interface(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_NOINTERFACE;
    }
    if !iid.is_null() && (guid_eq(&*iid, &IID_IUNKNOWN) || guid_eq(&*iid, &IID_IDWRITE_PIXEL_SNAPPING) || guid_eq(&*iid, &IID_IDWRITE_TEXT_RENDERER)) {
        *out = this;
        S_OK
    } else {
        *out = std::ptr::null_mut();
        E_NOINTERFACE
    }
}

unsafe extern "system" fn tr_add_ref(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn tr_release(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn tr_is_pixel_snapping_disabled(_this: *mut c_void, _ctx: *mut c_void, out: *mut BOOL) -> HRESULT {
    if !out.is_null() {
        *out = 0;
    }
    S_OK
}

unsafe extern "system" fn tr_get_current_transform(_this: *mut c_void, _ctx: *mut c_void, out: *mut DWRITE_MATRIX) -> HRESULT {
    if !out.is_null() {
        *out = DWRITE_MATRIX { m11: 1.0, m12: 0.0, m21: 0.0, m22: 1.0, dx: 0.0, dy: 0.0 };
    }
    S_OK
}

unsafe extern "system" fn tr_get_pixels_per_dip(_this: *mut c_void, _ctx: *mut c_void, out: *mut f32) -> HRESULT {
    if !out.is_null() {
        *out = 1.0;
    }
    S_OK
}

unsafe extern "system" fn tr_noop_underline(_this: *mut c_void, _ctx: *mut c_void, _x: f32, _y: f32, _u: *const c_void, _eff: *mut c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn tr_noop_inline(_this: *mut c_void, _ctx: *mut c_void, _x: f32, _y: f32, _obj: *mut c_void, _sw: BOOL, _rtl: BOOL, _eff: *mut c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn tr_draw_glyph_run(
    _this: *mut c_void,
    client_ctx: *mut c_void,
    origin_x: f32,
    origin_y: f32,
    measuring_mode: u32,
    glyph_run: *const DWRITE_GLYPH_RUN,
    desc: *const DWRITE_GLYPH_RUN_DESCRIPTION,
    _eff: *mut c_void,
) -> HRESULT {
    if client_ctx.is_null() || glyph_run.is_null() {
        return S_OK;
    }
    let ctx = &mut *(client_ctx as *mut DrawCtx<'_>);
    let run = &*glyph_run;
    let n = run.glyphCount as usize;

    // Record per-glyph visual boxes `(src_byte, left_x, right_x)` in logical coordinates.
    if n > 0 && !run.glyphAdvances.is_null() {
        let advs = std::slice::from_raw_parts(run.glyphAdvances, n);
        // Map each glyph index to the first UTF-16 unit that maps to it via `clusterMap`.
        let mut glyph_u16 = vec![0usize; n];
        if !desc.is_null() {
            let d = &*desc;
            let base_pos = d.textPosition as usize;
            let slen = d.stringLength as usize;
            if !d.clusterMap.is_null() && slen > 0 {
                let cmap = std::slice::from_raw_parts(d.clusterMap, slen);
                let mut seen = vec![false; n];
                for (u_off, &gi) in cmap.iter().enumerate() {
                    let gi = gi as usize;
                    if gi < n && !seen[gi] {
                        seen[gi] = true;
                        glyph_u16[gi] = base_pos + u_off;
                    }
                }
                let mut last_u = base_pos;
                for gi in 0..n {
                    if seen[gi] {
                        last_u = glyph_u16[gi];
                    } else {
                        glyph_u16[gi] = last_u;
                    }
                }
            } else {
                for g in &mut glyph_u16 {
                    *g = base_pos;
                }
            }
        }
        let rtl = (run.bidiLevel & 1) != 0;
        let mut x = origin_x;
        for g in 0..n {
            let adv = advs[g];
            let (l, r) = if rtl {
                let nr = x;
                x -= adv;
                (x.min(nr), x.max(nr))
            } else {
                let nl = x;
                x += adv;
                (nl.min(x), nl.max(x))
            };
            let byte_idx = ctx.u16_to_byte.get(glyph_u16[g]).copied().unwrap_or(ctx.text_len);
            ctx.glyphs.push((byte_idx, l / ctx.scale, r / ctx.scale));
        }
    }

    // Try COLR/CPAL color glyph translation via IDWriteFactory2 (vtable slot 28).
    if !ctx.factory2.is_null() {
        type TranslateColorFn = unsafe extern "system" fn(
            *mut c_void,
            f32,
            f32,
            *const DWRITE_GLYPH_RUN,
            *const DWRITE_GLYPH_RUN_DESCRIPTION,
            u32,
            *const DWRITE_MATRIX,
            u32,
            *mut *mut c_void,
        ) -> HRESULT;
        let translate: TranslateColorFn = std::mem::transmute(*com_vtable(ctx.factory2).add(28));
        let mut enumerator = std::ptr::null_mut();
        if translate(
            ctx.factory2,
            origin_x,
            origin_y,
            glyph_run,
            desc,
            measuring_mode,
            std::ptr::null(),
            0,
            &mut enumerator,
        ) == S_OK
            && !enumerator.is_null()
        {
            let _enum_guard = ComPtr(enumerator);
            let move_next: unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT =
                std::mem::transmute(*com_vtable(enumerator).add(3));
            let get_cur: unsafe extern "system" fn(*mut c_void, *mut *const DWRITE_COLOR_GLYPH_RUN) -> HRESULT =
                std::mem::transmute(*com_vtable(enumerator).add(4));
            loop {
                let mut has_run: BOOL = 0;
                if move_next(enumerator, &mut has_run) < 0 || has_run == 0 {
                    break;
                }
                let mut crun: *const DWRITE_COLOR_GLYPH_RUN = std::ptr::null();
                if get_cur(enumerator, &mut crun) < 0 || crun.is_null() {
                    continue;
                }
                let cr = &*crun;
                let layer_color = if cr.paletteIndex == 0xFFFF { None } else { Some(cr.runColor) };
                rasterize_run(ctx, &cr.glyphRun, cr.baselineOriginX, cr.baselineOriginY, layer_color);
            }
            return S_OK;
        }
    }

    rasterize_run(ctx, glyph_run, origin_x, origin_y, None);
    S_OK
}

thread_local! {
    static DWRITE: RefCell<Option<Option<DWriteEngine>>> = const { RefCell::new(None) };
}

// ---------------------------------------------------------------------------------------------
// GDI fallback (with Drop-managed HFONT cache and Uniscribe shaping enabled)

const FW_NORMAL: i32 = 400;
const FW_SEMIBOLD: i32 = 600;
const FW_BOLD: i32 = 700;
const DEFAULT_CHARSET: DWORD = 1;
const OUT_TT_PRECIS: DWORD = 4;
const CLIP_DEFAULT_PRECIS: DWORD = 0;
const ANTIALIASED_QUALITY: DWORD = 4;
const DEFAULT_PITCH: DWORD = 0;
const TRANSPARENT: i32 = 1;
const TA_BASELINE: UINT = 24;
const DIB_RGB_COLORS: UINT = 0;

struct GdiFonts(HashMap<(Font, u32), HFONT>);

impl Drop for GdiFonts {
    fn drop(&mut self) {
        for (_, h) in self.0.drain() {
            if !h.is_null() {
                unsafe { DeleteObject(h) };
            }
        }
    }
}

thread_local! {
    static FONTS: RefCell<GdiFonts> = RefCell::new(GdiFonts(HashMap::new()));
}

fn font_for(font: Font, px: f32) -> HFONT {
    let key = (font, (px * 4.0).round().max(1.0) as u32);
    FONTS.with(|fonts| {
        let mut guard = fonts.borrow_mut();
        let map = &mut guard.0;
        if let Some(&h) = map.get(&key) {
            return h;
        }
        if map.len() >= 256 {
            for (_, h) in map.drain() {
                if !h.is_null() {
                    unsafe { DeleteObject(h) };
                }
            }
        }
        let (face, weight, size) = match font {
            Font::Regular => ("Segoe UI", FW_NORMAL, px),
            Font::Medium => ("Segoe UI Semibold", FW_SEMIBOLD, px),
            Font::Bold => ("Segoe UI", FW_BOLD, px),
            Font::Mono => ("Consolas", FW_NORMAL, px * 0.95),
        };
        let h = unsafe { CreateFontW(-(size.round() as i32).max(1), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, wide(face).as_ptr()) };
        if !h.is_null() {
            map.insert(key, h);
        }
        h
    })
}

fn gdi_width(s: &str, size: f32, font: Font, scale: f32) -> f32 {
    let scale = if scale.is_finite() && scale > 0.0 { scale.max(0.25) } else { 1.0 };
    let px = size * scale;
    let text: Vec<u16> = s.encode_utf16().collect();
    if text.is_empty() {
        return 0.0;
    }
    unsafe {
        let hdc = CreateCompatibleDC(std::ptr::null_mut());
        if hdc.is_null() {
            return 0.0;
        }
        let hfont = font_for(font, px);
        let old_font = SelectObject(hdc, hfont);
        let mut extent = SIZE::default();
        GetTextExtentPoint32W(hdc, text.as_ptr(), text.len() as i32, &mut extent);
        SelectObject(hdc, old_font);
        DeleteDC(hdc);
        extent.cx.max(0) as f32 / scale
    }
}

fn gdi_render(s: &str, size: f32, font: Font, scale: f32) -> Line {
    let scale = if scale.is_finite() && scale > 0.0 { scale.max(0.25) } else { 1.0 };
    let px = size * scale;
    // Pass logical UTF-16 without ETO_IGNORELANGUAGE so Uniscribe shapes Indic/Thai/Arabic/Hebrew.
    let mut text: Vec<u16> = Vec::with_capacity(s.len());
    let mut unit_byte: Vec<usize> = Vec::with_capacity(s.len());
    for (b, c) in s.char_indices() {
        let mut buf = [0u16; 2];
        for &u in c.encode_utf16(&mut buf).iter() {
            text.push(u);
            unit_byte.push(b);
        }
    }
    unsafe {
        let hdc = CreateCompatibleDC(std::ptr::null_mut());
        if hdc.is_null() {
            return Line { mask: Mask { w: 1, h: 1, data: vec![0] }, color: None, width: 0.0, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() };
        }
        let hfont = font_for(font, px);
        let old_font = SelectObject(hdc, hfont);
        let mut tm = TEXTMETRICW::default();
        GetTextMetricsW(hdc, &mut tm);
        let mut extent = SIZE::default();
        GetTextExtentPoint32W(hdc, text.as_ptr(), text.len() as i32, &mut extent);
        let width = extent.cx.max(0) as f32;
        let (ascent, descent) = (tm.tmAscent.max(1), tm.tmDescent.max(0));
        let pad = 2i64;
        let w = (width.ceil() as i64 + pad * 2).clamp(1, 16384) as usize;
        let h = ((ascent + descent) as i64 + 2).clamp(1, 4096) as usize;

        let info = BITMAPINFO { biSize: 40, biWidth: w as LONG, biHeight: -(h as LONG), biPlanes: 1, biBitCount: 32, biCompression: 0, biSizeImage: 0, biXPelsPerMeter: 0, biYPelsPerMeter: 0, biClrUsed: 0, biClrImportant: 0, bmiColors: [0] };
        let mut bits: *mut c_void = std::ptr::null_mut();
        let dib = CreateDIBSection(hdc, &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        let pixels_len = w.saturating_mul(h);
        let mut data = vec![0u8; pixels_len];
        if !dib.is_null() && !bits.is_null() {
            let old_bitmap = SelectObject(hdc, dib);
            let pixels = std::slice::from_raw_parts_mut(bits as *mut u32, pixels_len);
            pixels.fill(0);
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, 0x00FF_FFFF);
            SetTextAlign(hdc, TA_BASELINE);
            ExtTextOutW(hdc, pad as i32, ascent + 1, 0, std::ptr::null(), text.as_ptr(), text.len() as UINT, std::ptr::null());
            GdiFlush();
            for (d, &p) in data.iter_mut().zip(pixels.iter()) {
                *d = (p & 0xFF) as u8;
            }
            SelectObject(hdc, old_bitmap);
            DeleteObject(dib);
        }
        let mut ends = vec![0i32; text.len()];
        let mut fit = 0i32;
        let mut total = SIZE::default();
        let measured = !text.is_empty() && GetTextExtentExPointW(hdc, text.as_ptr(), text.len() as i32, i32::MAX, &mut fit, ends.as_mut_ptr(), &mut total) != 0;
        let mut glyphs = Vec::new();
        if measured {
            let mut left = 0i32;
            let mut k = 0usize;
            while k < ends.len() {
                let (right, step) = if k + 1 < ends.len()
                    && unit_byte[k + 1] == unit_byte[k]
                    && (0xD800..=0xDBFF).contains(&text[k])
                    && (0xDC00..=0xDFFF).contains(&text[k + 1])
                {
                    (ends[k + 1], 2)
                } else {
                    (ends[k], 1)
                };
                glyphs.push((unit_byte[k], left as f32 / scale, right as f32 / scale));
                left = right;
                k += step;
            }
        }
        SelectObject(hdc, old_font);
        DeleteDC(hdc);
        Line { mask: Mask { w, h, data }, color: None, width: width / scale, ascent: (ascent + 1) as f32 / scale, descent: descent as f32 / scale, pad, glyphs }
    }
}

/// Fast measure-only logical width on Windows (DirectWrite `GetMetrics`, GDI fallback).
pub fn width(s: &str, size: f32, font: Font, scale: f32) -> f32 {
    let dw = DWRITE.with(|e| {
        let mut e = e.borrow_mut();
        let engine = e.get_or_insert_with(DWriteEngine::open);
        engine.as_mut().and_then(|eng| eng.measure_width(s, size, font, scale))
    });
    dw.unwrap_or_else(|| gdi_width(s, size, font, scale))
}

/// Render one line with DirectWrite (full OpenType shaping + color emoji) or GDI fallback.
pub fn render(s: &str, size: f32, font: Font, scale: f32) -> Line {
    let dw = DWRITE.with(|e| {
        let mut e = e.borrow_mut();
        let engine = e.get_or_insert_with(DWriteEngine::open);
        engine.as_mut().and_then(|eng| eng.render(s, size, font, scale))
    });
    dw.unwrap_or_else(|| gdi_render(s, size, font, scale))
}
