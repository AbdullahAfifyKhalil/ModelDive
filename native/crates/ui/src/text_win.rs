//! Text on Windows through GDI: Segoe UI (regular and semibold) and Consolas, drawn white on
//! black into a 32-bit DIB section with grey-scale anti-aliasing, then read back as an alpha
//! mask. GDI shapes complex scripts and right-to-left text on its own (through Uniscribe), so
//! Arabic and Hebrew come out right without help.
//!
//! Each declaration is annotated with the C prototype it matches.

#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;

use crate::canvas::Mask;
use crate::text::{Font, Line};

type HANDLE = *mut c_void;
type HDC = HANDLE;
type HFONT = HANDLE;
type HBITMAP = HANDLE;
type HGDIOBJ = HANDLE;
type BOOL = i32;
type UINT = u32;
type DWORD = u32;
type WORD = u16;
type LONG = i32;
type LPCWSTR = *const u16;

/// `typedef struct tagSIZE { LONG cx; LONG cy; } SIZE;`
#[repr(C)]
#[derive(Default)]
struct SIZE {
    cx: LONG,
    cy: LONG,
}

/// `typedef struct tagTEXTMETRICW { LONG tmHeight; LONG tmAscent; LONG tmDescent; LONG tmInternalLeading;
/// LONG tmExternalLeading; LONG tmAveCharWidth; LONG tmMaxCharWidth; LONG tmWeight; LONG tmOverhang;
/// LONG tmDigitizedAspectX; LONG tmDigitizedAspectY; WCHAR tmFirstChar; WCHAR tmLastChar;
/// WCHAR tmDefaultChar; WCHAR tmBreakChar; BYTE tmItalic; BYTE tmUnderlined; BYTE tmStruckOut;
/// BYTE tmPitchAndFamily; BYTE tmCharSet; } TEXTMETRICW;`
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

/// `BITMAPINFOHEADER` followed by one (unused) colour entry; see `win.rs`.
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

#[link(name = "gdi32")]
extern "system" {
    /// `HFONT CreateFontW(int cHeight, int cWidth, int cEscapement, int cOrientation, int cWeight, DWORD bItalic,
    /// DWORD bUnderline, DWORD bStrikeOut, DWORD iCharSet, DWORD iOutPrecision, DWORD iClipPrecision,
    /// DWORD iQuality, DWORD iPitchAndFamily, LPCWSTR pszFaceName);`
    fn CreateFontW(height: i32, width: i32, escapement: i32, orientation: i32, weight: i32, italic: DWORD, underline: DWORD, strike: DWORD, charset: DWORD, out_precision: DWORD, clip_precision: DWORD, quality: DWORD, pitch: DWORD, face: LPCWSTR) -> HFONT;
    /// `HDC CreateCompatibleDC(HDC);`
    fn CreateCompatibleDC(hdc: HDC) -> HDC;
    /// `BOOL DeleteDC(HDC);`
    fn DeleteDC(hdc: HDC) -> BOOL;
    /// `HBITMAP CreateDIBSection(HDC, const BITMAPINFO *, UINT usage, VOID **ppvBits, HANDLE hSection, DWORD offset);`
    fn CreateDIBSection(hdc: HDC, info: *const BITMAPINFO, usage: UINT, bits: *mut *mut c_void, section: HANDLE, offset: DWORD) -> HBITMAP;
    /// `HGDIOBJ SelectObject(HDC, HGDIOBJ);`
    fn SelectObject(hdc: HDC, obj: HGDIOBJ) -> HGDIOBJ;
    /// `BOOL DeleteObject(HGDIOBJ);`
    fn DeleteObject(obj: HGDIOBJ) -> BOOL;
    /// `int SetBkMode(HDC, int mode);`
    fn SetBkMode(hdc: HDC, mode: i32) -> i32;
    /// `COLORREF SetTextColor(HDC, COLORREF);`
    fn SetTextColor(hdc: HDC, color: DWORD) -> DWORD;
    /// `UINT SetTextAlign(HDC, UINT align);`
    fn SetTextAlign(hdc: HDC, align: UINT) -> UINT;
    /// `BOOL GetTextMetricsW(HDC, LPTEXTMETRICW);`
    fn GetTextMetricsW(hdc: HDC, tm: *mut TEXTMETRICW) -> BOOL;
    /// `BOOL GetTextExtentPoint32W(HDC, LPCWSTR, int c, LPSIZE);`
    fn GetTextExtentPoint32W(hdc: HDC, s: LPCWSTR, n: i32, size: *mut SIZE) -> BOOL;
    fn GetTextExtentExPointW(hdc: HDC, s: LPCWSTR, n: i32, max: i32, fit: *mut i32, dx: *mut i32, size: *mut SIZE) -> BOOL;
    /// `BOOL ExtTextOutW(HDC, int x, int y, UINT options, const RECT *, LPCWSTR, UINT c, const INT *dx);`
    fn ExtTextOutW(hdc: HDC, x: i32, y: i32, options: UINT, rect: *const c_void, s: LPCWSTR, n: UINT, dx: *const i32) -> BOOL;
    /// `BOOL GdiFlush(void);` — finish queued drawing before the DIB bits are read.
    fn GdiFlush() -> BOOL;
}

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
/// Draw the characters in the order given: we lay bidirectional text out ourselves.
const ETO_IGNORELANGUAGE: UINT = 0x1000;
const DIB_RGB_COLORS: UINT = 0;

thread_local! {
    /// Fonts are reused across lines: GDI font creation is slow.
    static FONTS: RefCell<HashMap<(Font, u32), HFONT>> = RefCell::new(HashMap::new());
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The GDI font for a style at a pixel size (negative height = em size in pixels).
fn font_for(font: Font, px: f32) -> HFONT {
    let key = (font, (px * 4.0).round().max(1.0) as u32);
    FONTS.with(|fonts| {
        let mut map = fonts.borrow_mut();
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

/// Render one line into an alpha mask with the same geometry as the CoreText path.
pub fn render(s: &str, size: f32, font: Font, scale: f32) -> Line {
    let scale = if scale.is_finite() && scale > 0.0 { scale.max(0.25) } else { 1.0 };
    let px = size * scale;
    // Drawn in visual order (Arabic in its contextual forms), each UTF-16 unit tagged with the
    // byte index of the character it came from.
    let visual = crate::shape::visual_indexed(s);
    let mut text: Vec<u16> = Vec::with_capacity(s.len());
    let mut unit_byte: Vec<usize> = Vec::with_capacity(s.len());
    for &(b, c) in &visual {
        let mut buf = [0u16; 2];
        for &u in c.encode_utf16(&mut buf).iter() {
            text.push(u);
            unit_byte.push(b);
        }
    }
    unsafe {
        let hdc = CreateCompatibleDC(std::ptr::null_mut());
        if hdc.is_null() {
            return Line { mask: Mask { w: 1, h: 1, data: vec![0] }, width: 0.0, ascent: size * 0.9, descent: size * 0.3, pad: 0, glyphs: Vec::new() };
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

        // A top-down 32-bit DIB to draw into; GDI needs a real surface for anti-aliasing.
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
            ExtTextOutW(hdc, pad as i32, ascent + 1, ETO_IGNORELANGUAGE, std::ptr::null(), text.as_ptr(), text.len() as UINT, std::ptr::null());
            GdiFlush();
            // White on black: any channel is the coverage.
            for (d, &p) in data.iter_mut().zip(pixels.iter()) {
                *d = (p & 0xFF) as u8;
            }
            SelectObject(hdc, old_bitmap);
            DeleteObject(dib);
        }
        // Where each character landed: the running extents GDI reports for every UTF-16 unit.
        let mut ends = vec![0i32; text.len()];
        let mut fit = 0i32;
        let mut total = SIZE::default();
        let measured = !text.is_empty() && GetTextExtentExPointW(hdc, text.as_ptr(), text.len() as i32, i32::MAX, &mut fit, ends.as_mut_ptr(), &mut total) != 0;
        let mut glyphs = Vec::new();
        if measured {
            let mut left = 0i32;
            let mut k = 0usize;
            while k < ends.len() {
                // For a UTF-16 surrogate pair, GDI reports the full pair's advance on the low surrogate (`ends[k + 1]`).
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
        Line { mask: Mask { w, h, data }, width: width / scale, ascent: (ascent + 1) as f32 / scale, descent: descent as f32 / scale, pad, glyphs }
    }
}
