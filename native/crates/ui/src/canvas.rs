//! A pixel canvas with anti-aliased shapes. Everything ModelDive shows is drawn here.
//!
//! Pixels are premultiplied BGRA words (0xAARRGGBB), the layout the operating system blits fastest.
//! Shapes are drawn by coverage: each pixel's distance to the shape's edge sets how much of the
//! colour it takes, which gives smooth edges at any size.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Color {
        Color { r: r as f32 / 255.0, g: g as f32 / 255.0, b: b as f32 / 255.0, a: 1.0 }
    }
    pub const fn rgba(r: u8, g: u8, b: u8, a: f32) -> Color {
        Color { r: r as f32 / 255.0, g: g as f32 / 255.0, b: b as f32 / 255.0, a }
    }
    pub fn hex(v: u32) -> Color {
        Color::rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
    }
    pub fn with_alpha(self, a: f32) -> Color {
        Color { a: self.a * a, ..self }
    }
    pub fn mix(self, other: Color, t: f32) -> Color {
        let l = |a: f32, b: f32| a + (b - a) * t;
        Color { r: l(self.r, other.r), g: l(self.g, other.g), b: l(self.b, other.b), a: l(self.a, other.a) }
    }
    pub const TRANSPARENT: Color = Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
    pub const WHITE: Color = Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 };
    pub const BLACK: Color = Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 };
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect { x, y, w, h }
    }
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
    pub fn inset(&self, d: f32) -> Rect {
        Rect::new(self.x + d, self.y + d, (self.w - 2.0 * d).max(0.0), (self.h - 2.0 * d).max(0.0))
    }
    pub fn pad(&self, l: f32, t: f32, r: f32, b: f32) -> Rect {
        Rect::new(self.x + l, self.y + t, (self.w - l - r).max(0.0), (self.h - t - b).max(0.0))
    }
    pub fn intersect(&self, o: &Rect) -> Rect {
        if !(self.x.is_finite() && self.y.is_finite() && self.w.is_finite() && self.h.is_finite() && o.x.is_finite() && o.y.is_finite() && o.w.is_finite() && o.h.is_finite()) {
            return Rect::default();
        }
        let x = self.x.max(o.x);
        let y = self.y.max(o.y);
        let r = self.right().min(o.right());
        let b = self.bottom().min(o.bottom());
        Rect::new(x, y, (r - x).max(0.0), (b - y).max(0.0))
    }
    /// Split off the top `h` pixels: (top, rest).
    pub fn take_top(&self, h: f32) -> (Rect, Rect) {
        let h = h.min(self.h);
        (Rect::new(self.x, self.y, self.w, h), Rect::new(self.x, self.y + h, self.w, self.h - h))
    }
    pub fn take_left(&self, w: f32) -> (Rect, Rect) {
        let w = w.min(self.w);
        (Rect::new(self.x, self.y, w, self.h), Rect::new(self.x + w, self.y, self.w - w, self.h))
    }
    pub fn take_right(&self, w: f32) -> (Rect, Rect) {
        let w = w.min(self.w);
        (Rect::new(self.right() - w, self.y, w, self.h), Rect::new(self.x, self.y, self.w - w, self.h))
    }
    pub fn take_bottom(&self, h: f32) -> (Rect, Rect) {
        let h = h.min(self.h);
        (Rect::new(self.x, self.bottom() - h, self.w, h), Rect::new(self.x, self.y, self.w, self.h - h))
    }
    /// Split into `n` equal columns with `gap` between.
    pub fn columns(&self, n: usize, gap: f32) -> Vec<Rect> {
        let w = ((self.w - gap * (n.saturating_sub(1)) as f32) / n.max(1) as f32).max(0.0);
        (0..n).map(|i| Rect::new(self.x + i as f32 * (w + gap), self.y, w, self.h)).collect()
    }
    pub fn rows(&self, n: usize, gap: f32) -> Vec<Rect> {
        let h = ((self.h - gap * (n.saturating_sub(1)) as f32) / n.max(1) as f32).max(0.0);
        (0..n).map(|i| Rect::new(self.x, self.y + i as f32 * (h + gap), self.w, h)).collect()
    }
}

/// Which pixel centres of a row a fill may touch, and a run inside that is known to be fully
/// covered (`true`) or untouched (`false`).
struct Span {
    from: f32,
    to: f32,
    inner: Option<(f32, f32, bool)>,
}

impl Span {
    const ALL: Span = Span { from: f32::MIN, to: f32::MAX, inner: None };
}

/// An alpha mask (text, icons) to be drawn in a colour.
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// Pixels copied out of a canvas, and where they were.
#[derive(Default, Clone)]
pub struct Grabbed {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub px: Vec<u32>,
}

pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u32>,
    /// Optional externally-owned pixel surface (e.g. locked macOS `IOSurface`) for zero-copy
    /// direct rendering. When non-null, all drawing reads and writes `ext_ptr` with row pitch
    /// `ext_stride` (in `u32` pixels) instead of `self.px`.
    ext_ptr: *mut u32,
    ext_stride: usize,
    /// Logical-to-pixel scale (2 on a Retina screen). Drawing calls take logical units.
    pub scale: f32,
    clip: Vec<Rect>,
    /// Smoothly resampled pictures from earlier frames (content hash, box → pixels), so a
    /// picture that did not change is not resampled again every frame.
    resampled: Vec<(u64, Vec<u32>, u32)>,
    frame: u32,
}

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn pack(c: Color, coverage: f32) -> (f32, f32, f32, f32) {
    let a = clamp01(c.a * coverage);
    (clamp01(c.r) * a, clamp01(c.g) * a, clamp01(c.b) * a, a)
}

/// Premultiplied source for `blend8`: colour `c` at `coverage`, packed like a pixel.
#[inline]
fn pack8(c: Color, coverage: f32) -> u32 {
    let a = clamp01(c.a * coverage);
    let q = |v: f32| (clamp01(v) * a * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    ((a * 255.0 + 0.5).clamp(0.0, 255.0) as u32) << 24 | q(c.r) << 16 | q(c.g) << 8 | q(c.b)
}

/// Per-channel saturating addition of two packed 4×u8 pixels (matches NEON `vqaddq_u8`).
#[inline(always)]
fn add_sat_u8x4(a: u32, b: u32) -> u32 {
    let lo = (a & 0x00FF_00FF) + (b & 0x00FF_00FF);
    let hi = ((a >> 8) & 0x00FF_00FF) + ((b >> 8) & 0x00FF_00FF);
    let lo_sat = (lo & 0x00FF_00FF) | (((lo & 0x0100_0100) >> 8).wrapping_mul(0xFF));
    let hi_sat = (hi & 0x00FF_00FF) | (((hi & 0x0100_0100) >> 8).wrapping_mul(0xFF));
    lo_sat | (hi_sat << 8)
}

/// `blend` in integers, two channels at a time (within one step of it), saturating per channel.
#[inline]
fn blend8(dst: &mut u32, src: u32) {
    if src == 0 {
        return;
    }
    let sa = src >> 24;
    if sa == 0xFF {
        *dst = src;
        return;
    }
    let inv = 255 - sa;
    let d = *dst;
    let mul = |v: u32| {
        let t = v * inv + 0x0080_0080;
        ((t + ((t >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF
    };
    *dst = add_sat_u8x4(mul(d & 0x00FF_00FF) | (mul((d >> 8) & 0x00FF_00FF) << 8), src);
}

/// Blend a constant premultiplied pixel `src` over a contiguous slice `dst`.
/// Uses ARM64 NEON (4 pixels per iteration) on Apple Silicon / aarch64 and SWAR elsewhere.
#[inline]
fn blend_row(dst: &mut [u32], src: u32) {
    if src == 0 || dst.is_empty() {
        return;
    }
    let sa = src >> 24;
    if sa == 0xFF {
        dst.fill(src);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let inv = (255 - sa) as u8;
        let n = dst.len();
        let mut i = 0usize;
        unsafe {
            let inv_v = vdup_n_u8(inv);
            let v128 = vdupq_n_u16(128);
            let src_v = vreinterpretq_u8_u32(vdupq_n_u32(src));
            let base = dst.as_mut_ptr() as *mut u8;
            while i + 4 <= n {
                let ptr = base.add(i * 4);
                let v = vld1q_u8(ptr);
                let p_lo = vaddq_u16(vmull_u8(vget_low_u8(v), inv_v), v128);
                let p_hi = vaddq_u16(vmull_u8(vget_high_u8(v), inv_v), v128);
                let o_lo = vshrn_n_u16(vaddq_u16(p_lo, vshrq_n_u16(p_lo, 8)), 8);
                let o_hi = vshrn_n_u16(vaddq_u16(p_hi, vshrq_n_u16(p_hi, 8)), 8);
                let res = vqaddq_u8(vcombine_u8(o_lo, o_hi), src_v);
                vst1q_u8(ptr, res);
                i += 4;
            }
        }
        for p in &mut dst[i..] {
            blend8(p, src);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { blend_row_avx2(dst, src, (255 - sa) as u16) };
            return;
        }
        let inv = 255 - sa;
        for p in dst {
            let d = *p;
            let t0 = (d & 0x00FF_00FF) * inv + 0x0080_0080;
            let r0 = ((t0 + ((t0 >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
            let t1 = ((d >> 8) & 0x00FF_00FF) * inv + 0x0080_0080;
            let r1 = ((t1 + ((t1 >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
            *p = add_sat_u8x4(r0 | (r1 << 8), src);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let inv = 255 - sa;
        for p in dst {
            let d = *p;
            let t0 = (d & 0x00FF_00FF) * inv + 0x0080_0080;
            let r0 = ((t0 + ((t0 >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
            let t1 = ((d >> 8) & 0x00FF_00FF) * inv + 0x0080_0080;
            let r1 = ((t1 + ((t1 >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
            *p = add_sat_u8x4(r0 | (r1 << 8), src);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_row_avx2(dst: &mut [u32], src: u32, inv: u16) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let mut i = 0usize;
    let inv_v = _mm256_set1_epi16(inv as i16);
    let v128 = _mm256_set1_epi16(128);
    let mask_lo = _mm256_set1_epi16(0x00FF);
    let src_v = _mm256_set1_epi32(src as i32);
    let base = dst.as_mut_ptr() as *mut __m256i;
    while i + 8 <= n {
        let ptr = base.add(i / 8);
        let d = _mm256_loadu_si256(ptr);
        let d_even = _mm256_and_si256(d, mask_lo);
        let d_odd = _mm256_srli_epi16(d, 8);
        let t_even = _mm256_add_epi16(_mm256_mullo_epi16(d_even, inv_v), v128);
        let r_even = _mm256_srli_epi16(_mm256_add_epi16(t_even, _mm256_srli_epi16(t_even, 8)), 8);
        let t_odd = _mm256_add_epi16(_mm256_mullo_epi16(d_odd, inv_v), v128);
        let r_odd = _mm256_srli_epi16(_mm256_add_epi16(t_odd, _mm256_srli_epi16(t_odd, 8)), 8);
        let scaled = _mm256_or_si256(r_even, _mm256_slli_epi16(r_odd, 8));
        let res = _mm256_adds_epu8(scaled, src_v);
        _mm256_storeu_si256(ptr, res);
        i += 8;
    }
    for p in &mut dst[i..] {
        blend8(p, src);
    }
}

/// Premultiply `(rb_col = (r<<16)|b, ag_col = (255<<16)|g)` by `sa` (`1..=254`) and blend over `dst`.
#[inline(always)]
fn blend_mask_px(dst: &mut u32, rb_col: u32, ag_col: u32, sa: u32) {
    let t_rb = rb_col * sa + 0x0080_0080;
    let s_rb = ((t_rb + ((t_rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let t_ag = ag_col * sa + 0x0080_0080;
    let s_ag = ((t_ag + ((t_ag >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let src = s_rb | (s_ag << 8);
    let inv = 255 - sa;
    let d = *dst;
    let d_rb = (d & 0x00FF_00FF) * inv + 0x0080_0080;
    let o_rb = ((d_rb + ((d_rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let d_ag = ((d >> 8) & 0x00FF_00FF) * inv + 0x0080_0080;
    let o_ag = ((d_ag + ((d_ag >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    *dst = add_sat_u8x4(o_rb | (o_ag << 8), src);
}

/// Blend an alpha mask row `src_row` tinted with `solid` / `(rb_col, ag_col)` and opacity `ca`
/// (`1..=255`) over `dst_row`. Uses ARM64 NEON 4-pixel SIMD with 8-byte zero-skip on aarch64.
#[inline]
fn blend_mask_row(dst_row: &mut [u32], src_row: &[u8], solid: u32, rb_col: u32, ag_col: u32, ca: u32) {
    let len = dst_row.len().min(src_row.len());
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let v128 = vdupq_n_u16(128);
            let v255 = vdupq_n_u8(255);
            let col_v = vreinterpretq_u8_u32(vdupq_n_u32(solid));
            let col_lo = vget_low_u8(col_v);
            let col_hi = vget_high_u8(col_v);
            let solid_v = vdupq_n_u32(solid);
            let ca_v = vdup_n_u8(ca as u8);
            let k_idx = vld1q_u8([0u8, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3].as_ptr());
            let dbase = dst_row.as_mut_ptr() as *mut u8;
            let sbase = src_row.as_ptr();
            while i + 4 <= len {
                // Skip 8 transparent bytes at once when available (~70% of text glyph bounding box).
                if i + 8 <= len && std::ptr::read_unaligned(sbase.add(i) as *const u64) == 0 {
                    i += 8;
                    continue;
                }
                let k4 = std::ptr::read_unaligned(sbase.add(i) as *const u32);
                if k4 == 0 {
                    i += 4;
                    continue;
                }
                let dptr = dbase.add(i * 4);
                if ca == 255 && k4 == 0xFFFF_FFFF {
                    vst1q_u32(dptr as *mut u32, solid_v);
                    i += 4;
                    continue;
                }
                let raw_k = vreinterpretq_u8_u32(vdupq_n_u32(k4));
                let kv = if ca == 255 {
                    vqtbl1q_u8(raw_k, k_idx)
                } else {
                    let ks = vaddq_u16(vmull_u8(vget_low_u8(raw_k), ca_v), v128);
                    let scaled = vshrn_n_u16(vaddq_u16(ks, vshrq_n_u16(ks, 8)), 8);
                    vqtbl1q_u8(vcombine_u8(scaled, scaled), k_idx)
                };
                let s_lo_p = vaddq_u16(vmull_u8(col_lo, vget_low_u8(kv)), v128);
                let s_hi_p = vaddq_u16(vmull_u8(col_hi, vget_high_u8(kv)), v128);
                let s_lo = vshrn_n_u16(vaddq_u16(s_lo_p, vshrq_n_u16(s_lo_p, 8)), 8);
                let s_hi = vshrn_n_u16(vaddq_u16(s_hi_p, vshrq_n_u16(s_hi_p, 8)), 8);
                let inv = vsubq_u8(v255, kv);
                let dv = vld1q_u8(dptr);
                let d_lo_p = vaddq_u16(vmull_u8(vget_low_u8(dv), vget_low_u8(inv)), v128);
                let d_hi_p = vaddq_u16(vmull_u8(vget_high_u8(dv), vget_high_u8(inv)), v128);
                let d_lo = vshrn_n_u16(vaddq_u16(d_lo_p, vshrq_n_u16(d_lo_p, 8)), 8);
                let d_hi = vshrn_n_u16(vaddq_u16(d_hi_p, vshrq_n_u16(d_hi_p, 8)), 8);
                let res = vqaddq_u8(vcombine_u8(d_lo, d_hi), vcombine_u8(s_lo, s_hi));
                vst1q_u8(dptr, res);
                i += 4;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        if ca == 255 {
            while i + 8 <= len {
                let word = u64::from_ne_bytes([
                    src_row[i], src_row[i + 1], src_row[i + 2], src_row[i + 3],
                    src_row[i + 4], src_row[i + 5], src_row[i + 6], src_row[i + 7],
                ]);
                if word == 0 {
                    i += 8;
                    continue;
                }
                for j in 0..8 {
                    let k = src_row[i + j];
                    if k == 255 {
                        dst_row[i + j] = solid;
                    } else if k > 0 {
                        blend_mask_px(&mut dst_row[i + j], rb_col, ag_col, k as u32);
                    }
                }
                i += 8;
            }
        } else {
            while i + 8 <= len {
                let word = u64::from_ne_bytes([
                    src_row[i], src_row[i + 1], src_row[i + 2], src_row[i + 3],
                    src_row[i + 4], src_row[i + 5], src_row[i + 6], src_row[i + 7],
                ]);
                if word == 0 {
                    i += 8;
                    continue;
                }
                for j in 0..8 {
                    let k = src_row[i + j];
                    if k > 0 {
                        let t = ca * k as u32 + 128;
                        let sa = (t + (t >> 8)) >> 8;
                        if sa > 0 {
                            blend_mask_px(&mut dst_row[i + j], rb_col, ag_col, sa);
                        }
                    }
                }
                i += 8;
            }
        }
    }
    while i < len {
        let k = src_row[i];
        if k > 0 {
            let sa = if ca == 255 {
                k as u32
            } else {
                let t = ca * k as u32 + 128;
                (t + (t >> 8)) >> 8
            };
            if sa == 255 {
                dst_row[i] = solid;
            } else if sa > 0 {
                blend_mask_px(&mut dst_row[i], rb_col, ag_col, sa);
            }
        }
        i += 1;
    }
}

#[inline(always)]
fn scale_premul_px(v: u32, a: u32) -> u32 {
    if a == 255 || v == 0 {
        return v;
    }
    let lo = (v & 0x00FF_00FF) * a + 0x0080_0080;
    let lo = ((lo + ((lo >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let hi = ((v >> 8) & 0x00FF_00FF) * a + 0x0080_0080;
    let hi = ((hi + ((hi >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    lo | (hi << 8)
}

/// Alpha-blend a row of premultiplied BGRA pixels `src` (scaled by `a_u8` in `1..=255`) over `dst`.
/// Uses ARM64 NEON (4 pixels per iteration with single-instruction `vqtbl1q_u8` per-pixel alpha
/// broadcast and 4-pixel zero-skip) on Apple Silicon / aarch64.
#[inline]
fn blend_image_row(dst: &mut [u32], src: &[u32], a_u8: u32) {
    let n = dst.len().min(src.len());
    if n == 0 || a_u8 == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        unsafe {
            let v128 = vdupq_n_u16(128);
            let v255 = vdupq_n_u8(255);
            let alpha_idx = vld1q_u8([3u8, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15].as_ptr());
            let av = vdup_n_u8(a_u8 as u8);
            let dbase = dst.as_mut_ptr() as *mut u8;
            let sbase = src.as_ptr() as *const u8;
            while i + 4 <= n {
                let sptr = sbase.add(i * 4);
                let mut sv = vld1q_u8(sptr);
                let s64 = vreinterpretq_u64_u8(sv);
                if (vgetq_lane_u64(s64, 0) | vgetq_lane_u64(s64, 1)) == 0 {
                    i += 4;
                    continue;
                }
                if a_u8 < 255 {
                    let p_lo = vaddq_u16(vmull_u8(vget_low_u8(sv), av), v128);
                    let p_hi = vaddq_u16(vmull_u8(vget_high_u8(sv), av), v128);
                    let s_lo = vshrn_n_u16(vaddq_u16(p_lo, vshrq_n_u16(p_lo, 8)), 8);
                    let s_hi = vshrn_n_u16(vaddq_u16(p_hi, vshrq_n_u16(p_hi, 8)), 8);
                    sv = vcombine_u8(s_lo, s_hi);
                }
                let inv = vsubq_u8(v255, vqtbl1q_u8(sv, alpha_idx));
                let dptr = dbase.add(i * 4);
                let dv = vld1q_u8(dptr);
                let d_lo = vaddq_u16(vmull_u8(vget_low_u8(dv), vget_low_u8(inv)), v128);
                let d_hi = vaddq_u16(vmull_u8(vget_high_u8(dv), vget_high_u8(inv)), v128);
                let o_lo = vshrn_n_u16(vaddq_u16(d_lo, vshrq_n_u16(d_lo, 8)), 8);
                let o_hi = vshrn_n_u16(vaddq_u16(d_hi, vshrq_n_u16(d_hi, 8)), 8);
                let res = vqaddq_u8(vcombine_u8(o_lo, o_hi), sv);
                vst1q_u8(dptr, res);
                i += 4;
            }
        }
        for k in i..n {
            let v = src[k];
            if v != 0 {
                blend8(&mut dst[k], scale_premul_px(v, a_u8));
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (d, &v) in dst[..n].iter_mut().zip(&src[..n]) {
            if v != 0 {
                blend8(d, scale_premul_px(v, a_u8));
            }
        }
    }
}

/// Multi-stripe parallel fill so full-window Retina clears (~21–31 MB) and large opaque UI
/// regions (sidebar, cards, backdrops) saturate multi-core unified memory bandwidth instead of a
/// single core's ~20 GB/s ceiling.
///
/// On macOS, uses Apple's kernel-integrated Grand Central Dispatch (`dispatch_apply_f` on
/// `QOS_CLASS_USER_INTERACTIVE`) combined with `memset_pattern4` — zero spin-waiting, zero mutex
/// contention, guaranteed P-core scheduling, and zero idle daemon threads. On Linux/Windows, uses
/// a persistent adaptive-spin + `Condvar` worker pool.
mod par_clear {
    #[cfg(target_os = "macos")]
    use std::ffi::c_void;
    use std::sync::OnceLock;
    #[cfg(not(target_os = "macos"))]
    use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
    #[cfg(not(target_os = "macos"))]
    use std::sync::{Condvar, Mutex};

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn memset_pattern4(b: *mut c_void, pattern4: *const c_void, len: usize);
        fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
        fn dispatch_apply_f(iterations: usize, queue: *mut c_void, context: *mut c_void, work: extern "C" fn(*mut c_void, usize));
    }

    #[inline]
    unsafe fn fill_words(ptr: *mut u32, count: usize, val: u32) {
        if count == 0 {
            return;
        }
        #[cfg(target_os = "macos")]
        if count >= 256 {
            let pat = val;
            memset_pattern4(ptr as *mut c_void, &pat as *const u32 as *const c_void, count * 4);
            return;
        }
        std::slice::from_raw_parts_mut(ptr, count).fill(val);
    }

    #[inline]
    unsafe fn fill_stripe(ptr: *mut u32, stride: usize, x0: usize, w: usize, y0: usize, y1: usize, val: u32) {
        if y0 >= y1 || w == 0 {
            return;
        }
        if x0 == 0 && stride == w {
            fill_words(ptr.add(y0 * stride), (y1 - y0) * w, val);
        } else {
            for y in y0..y1 {
                fill_words(ptr.add(y * stride + x0), w, val);
            }
        }
    }

    #[cfg(target_os = "macos")]
    struct GcdJob {
        ptr: *mut u32,
        stride: usize,
        x0: usize,
        w: usize,
        y0: usize,
        h: usize,
        stripes: usize,
        val: u32,
    }

    #[cfg(target_os = "macos")]
    extern "C" fn gcd_work(ctx: *mut c_void, idx: usize) {
        unsafe {
            let j = &*(ctx as *const GcdJob);
            let ry0 = j.y0 + j.h * idx / j.stripes;
            let ry1 = j.y0 + j.h * (idx + 1) / j.stripes;
            fill_stripe(j.ptr, j.stride, j.x0, j.w, ry0, ry1, j.val);
        }
    }

    #[cfg(target_os = "macos")]
    fn stripe_count() -> usize {
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 6)))
    }

    #[cfg(not(target_os = "macos"))]
    struct Pool {
        workers: AtomicUsize,
        stripes: AtomicUsize,
        ptr: AtomicUsize,
        stride: AtomicUsize,
        x0: AtomicUsize,
        w: AtomicUsize,
        y0: AtomicUsize,
        h: AtomicUsize,
        val: AtomicUsize,
        gen: AtomicU64,
        done: AtomicUsize,
        parked: AtomicUsize,
        mu: Mutex<u64>,
        cv: Condvar,
    }

    #[cfg(not(target_os = "macos"))]
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    #[cfg(not(target_os = "macos"))]
    static BUSY: AtomicBool = AtomicBool::new(false);

    #[cfg(not(target_os = "macos"))]
    fn pool() -> &'static Pool {
        POOL.get_or_init(|| {
            let want_stripes = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 4));
            let want_workers = want_stripes - 1;
            let p: &'static Pool = Box::leak(Box::new(Pool {
                workers: AtomicUsize::new(0),
                stripes: AtomicUsize::new(1),
                ptr: AtomicUsize::new(0),
                stride: AtomicUsize::new(0),
                x0: AtomicUsize::new(0),
                w: AtomicUsize::new(0),
                y0: AtomicUsize::new(0),
                h: AtomicUsize::new(0),
                val: AtomicUsize::new(0),
                gen: AtomicU64::new(0),
                done: AtomicUsize::new(0),
                parked: AtomicUsize::new(0),
                mu: Mutex::new(0),
                cv: Condvar::new(),
            }));
            let mut spawned = 0usize;
            for _ in 0..want_workers {
                let idx = spawned + 1;
                let res = std::thread::Builder::new().name(format!("canvas-fill-{idx}")).spawn(move || {
                    let mut last_gen = 0u64;
                    loop {
                        let mut cur = p.gen.load(Ordering::Acquire);
                        if cur == last_gen {
                            for _ in 0..256 {
                                std::hint::spin_loop();
                                cur = p.gen.load(Ordering::Acquire);
                                if cur != last_gen {
                                    break;
                                }
                            }
                        }
                        if cur == last_gen {
                            let mut guard = p.mu.lock().unwrap_or_else(|e| e.into_inner());
                            p.parked.fetch_add(1, Ordering::SeqCst);
                            while p.gen.load(Ordering::Acquire) == last_gen {
                                guard = p.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            drop(guard);
                            p.parked.fetch_sub(1, Ordering::SeqCst);
                            cur = p.gen.load(Ordering::Acquire);
                        }
                        last_gen = cur;
                        let ptr = p.ptr.load(Ordering::Relaxed) as *mut u32;
                        let stride = p.stride.load(Ordering::Relaxed);
                        let x0 = p.x0.load(Ordering::Relaxed);
                        let w = p.w.load(Ordering::Relaxed);
                        let base_y = p.y0.load(Ordering::Relaxed);
                        let h = p.h.load(Ordering::Relaxed);
                        let val = p.val.load(Ordering::Relaxed) as u32;
                        let stripes = p.stripes.load(Ordering::Acquire).max(1);
                        let ry0 = base_y + h * idx / stripes;
                        let ry1 = base_y + h * (idx + 1) / stripes;
                        unsafe { fill_stripe(ptr, stride, x0, w, ry0, ry1, val) };
                        p.done.fetch_add(1, Ordering::Release);
                    }
                });
                if res.is_ok() {
                    spawned += 1;
                }
            }
            p.workers.store(spawned, Ordering::Release);
            p.stripes.store(spawned + 1, Ordering::Release);
            p
        })
    }

    /// Fill the pixel sub-rectangle `[x0..x1) × [y0..y1)` at `ptr` (row pitch `stride` in `u32`s)
    /// with `val`, automatically parallelising across cores for large regions.
    pub unsafe fn fill_subrect(ptr: *mut u32, stride: usize, x0: usize, y0: usize, x1: usize, y1: usize, val: u32) {
        let w = x1.saturating_sub(x0);
        let h = y1.saturating_sub(y0);
        if w == 0 || h == 0 {
            return;
        }
        if w.saturating_mul(h) < 400_000 || h < 28 {
            fill_stripe(ptr, stride, x0, w, y0, y1, val);
            return;
        }
        #[cfg(target_os = "macos")]
        {
            const QOS_CLASS_USER_INTERACTIVE: isize = 0x21;
            let stripes = stripe_count();
            let job = GcdJob { ptr, stride, x0, w, y0, h, stripes, val };
            let q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply_f(stripes, q, &job as *const GcdJob as *mut c_void, gcd_work);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let p = pool();
            let workers = p.workers.load(Ordering::Acquire);
            if workers == 0 || BUSY.swap(true, Ordering::Acquire) {
                fill_stripe(ptr, stride, x0, w, y0, y1, val);
                return;
            }
            let stripes = workers + 1;
            p.ptr.store(ptr as usize, Ordering::Relaxed);
            p.stride.store(stride, Ordering::Relaxed);
            p.x0.store(x0, Ordering::Relaxed);
            p.w.store(w, Ordering::Relaxed);
            p.y0.store(y0, Ordering::Relaxed);
            p.h.store(h, Ordering::Relaxed);
            p.val.store(val as usize, Ordering::Relaxed);
            p.done.store(0, Ordering::Relaxed);
            let next = p.gen.load(Ordering::Relaxed).wrapping_add(1);
            p.gen.store(next, Ordering::Release);
            fence(Ordering::SeqCst);
            if p.parked.load(Ordering::SeqCst) > 0 {
                let mut guard = p.mu.lock().unwrap_or_else(|e| e.into_inner());
                *guard = next;
                p.cv.notify_all();
            }
            fill_stripe(ptr, stride, x0, w, y0, y0 + h / stripes, val);
            let mut spins = 0u32;
            while p.done.load(Ordering::Acquire) < workers {
                if spins < 512 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
            BUSY.store(false, Ordering::Release);
        }
    }

    /// Fill `w × h` pixels at `ptr` (row pitch `stride` in `u32`s) with `val` across cores.
    pub unsafe fn clear(ptr: *mut u32, stride: usize, w: usize, h: usize, val: u32) {
        fill_subrect(ptr, stride, 0, 0, w, h, val);
    }
}

impl Canvas {
    pub fn new(w: usize, h: usize, scale: f32) -> Canvas {
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        let Some(n) = w.checked_mul(h) else {
            return Canvas { w: 0, h: 0, px: Vec::new(), ext_ptr: std::ptr::null_mut(), ext_stride: 0, scale, clip: Vec::new(), resampled: Vec::new(), frame: 0 };
        };
        Canvas { w, h, px: vec![0; n], ext_ptr: std::ptr::null_mut(), ext_stride: 0, scale, clip: Vec::new(), resampled: Vec::new(), frame: 0 }
    }

    /// Bind an externally-owned pixel buffer (e.g. a locked `IOSurface`) as the active draw target
    /// for one frame so pixels are rasterised directly with zero intermediate copy.
    ///
    /// # Safety
    /// `ptr` must be valid for reads and writes of `stride_px * h` `u32` pixels (with
    /// `stride_px >= w`), properly aligned to `u32`, and remain valid until `detach_external()`.
    pub unsafe fn attach_external(&mut self, ptr: *mut u32, stride_px: usize, w: usize, h: usize, scale: f32) {
        debug_assert!(!ptr.is_null() && stride_px >= w);
        self.ext_ptr = ptr;
        self.ext_stride = stride_px;
        self.w = w;
        self.h = h;
        self.scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        self.clip.clear();
        self.next_frame();
    }

    /// Release any externally-bound pixel buffer (must be called before unlocking the OS surface).
    pub fn detach_external(&mut self) {
        self.ext_ptr = std::ptr::null_mut();
        self.ext_stride = 0;
        if self.w.checked_mul(self.h).is_none_or(|n| self.px.len() < n) {
            self.w = 0;
            self.h = 0;
        }
    }

    /// Row `y` of the active pixel surface (owned `px` or attached external surface).
    #[inline(always)]
    pub fn row(&self, y: usize) -> &[u32] {
        assert!(y < self.h, "Canvas::row y={y} out of bounds (h={})", self.h);
        if self.ext_ptr.is_null() {
            let start = y * self.w;
            &self.px[start..start + self.w]
        } else {
            unsafe { std::slice::from_raw_parts(self.ext_ptr.add(y * self.ext_stride), self.w) }
        }
    }

    /// Mutable row `y` of the active pixel surface (owned `px` or attached external surface).
    #[inline(always)]
    pub fn row_mut(&mut self, y: usize) -> &mut [u32] {
        assert!(y < self.h, "Canvas::row_mut y={y} out of bounds (h={})", self.h);
        if self.ext_ptr.is_null() {
            let start = y * self.w;
            &mut self.px[start..start + self.w]
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ext_ptr.add(y * self.ext_stride), self.w) }
        }
    }

    pub fn resize(&mut self, w: usize, h: usize, scale: f32) {
        let Some(n) = w.checked_mul(h) else { return };
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        self.ext_ptr = std::ptr::null_mut();
        self.ext_stride = 0;
        if w != self.w || h != self.h || self.px.len() != n {
            self.w = w;
            self.h = h;
            if n > self.px.capacity() {
                // Grow with headroom so dragging a window larger does not reallocate on every pixel.
                let target = n.saturating_add(n / 2);
                self.px.reserve(target.saturating_sub(self.px.len()));
            }
            self.px.resize(n, 0);
            if self.px.capacity() > n.saturating_mul(4).max(65_536) {
                self.px.shrink_to(n.saturating_add(n / 2));
            }
        }
        self.scale = scale;
        self.clip.clear();
        self.next_frame();
    }

    /// A new frame begins: resampled pictures unused for a few frames are dropped.
    pub fn next_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        let f = self.frame;
        self.resampled.retain(|e| f.wrapping_sub(e.2) < 3);
    }

    /// Size in logical units.
    pub fn size(&self) -> (f32, f32) {
        (self.w as f32 / self.scale, self.h as f32 / self.scale)
    }

    pub fn clear(&mut self, c: Color) {
        let v = pixel(c);
        if self.w == 0 || self.h == 0 {
            return;
        }
        if self.ext_ptr.is_null() {
            if self.px.len() >= self.w.saturating_mul(self.h) {
                unsafe { par_clear::clear(self.px.as_mut_ptr(), self.w, self.w, self.h, v) };
            } else {
                self.px.fill(v);
            }
        } else {
            unsafe { par_clear::clear(self.ext_ptr, self.ext_stride, self.w, self.h, v) };
        }
    }

    pub fn push_clip(&mut self, r: Rect) {
        let base = self.clip_rect();
        self.clip.push(base.intersect(&r));
    }

    pub fn pop_clip(&mut self) {
        self.clip.pop();
    }

    /// Everything drawn until `zoom_out` is `k` times as large, lines and words too: a point at
    /// (x, y) then lands where (x · k, y · k) was. Returns what `zoom_out` needs.
    pub fn zoom_in(&mut self, k: f32) -> (f32, Vec<Rect>) {
        let c = self.clip_rect();
        let before = (self.scale, std::mem::take(&mut self.clip));
        self.clip.push(Rect::new(c.x / k, c.y / k, c.w / k, c.h / k));
        self.scale *= k;
        before
    }

    pub fn zoom_out(&mut self, before: (f32, Vec<Rect>)) {
        (self.scale, self.clip) = before;
    }

    pub fn clip_rect(&self) -> Rect {
        self.clip.last().copied().unwrap_or(Rect::new(0.0, 0.0, self.w as f32 / self.scale, self.h as f32 / self.scale))
    }

    /// The pixel box (x0, y0, x1, y1) of a logical rectangle, cut to the clip and the canvas.
    fn pixel_box(&self, r: Rect) -> Option<(usize, usize, usize, usize)> {
        let r = r.intersect(&self.clip_rect());
        let s = self.scale;
        let x0 = (r.x * s).floor().max(0.0) as usize;
        let y0 = (r.y * s).floor().max(0.0) as usize;
        let x1 = ((r.right() * s).ceil() as usize).min(self.w);
        let y1 = ((r.bottom() * s).ceil() as usize).min(self.h);
        (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
    }

    /// Fill by a coverage function of the pixel centre in device pixels.
    fn fill_by(&mut self, bounds: Rect, c: Color, coverage: impl Fn(f32, f32) -> f32) {
        self.fill_rows(bounds, c, |_| Span::ALL, coverage);
    }

    /// Fill row by row. For each row, `row` says which pixel centres can be touched at all and,
    /// optionally, a run known to be fully covered (or fully empty), which skips the coverage
    /// function there. This keeps big fills and long lines cheap.
    fn fill_rows(&mut self, bounds: Rect, c: Color, row: impl Fn(f32) -> Span, coverage: impl Fn(f32, f32) -> f32) {
        let Some((x0, y0, x1, y1)) = self.pixel_box(bounds) else { return };
        let clip = self.clip_rect();
        let s = self.scale;
        let (cx0, cy0, cx1, cy1) = (clip.x * s, clip.y * s, clip.right() * s, clip.bottom() * s);
        // Pixels the clip leaves whole.
        let (fx0, fx1) = (cx0.ceil().max(0.0) as usize, cx1.floor().max(0.0) as usize);
        let (fy0, fy1) = (cy0.ceil().max(0.0) as usize, cy1.floor().max(0.0) as usize);
        let packed8 = pack8(c, 1.0);
        let opaque = (packed8 >> 24) == 0xFF;
        let to_px = |v: f32, lo: usize, hi: usize| (v.max(lo as f32).min(hi as f32)) as usize;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            #[cfg(test)]
            let span = if tests::GENERIC.with(|g| g.get()) { Span::ALL } else { row(py) };
            #[cfg(not(test))]
            let span = row(py);
            // Pixel x has its centre at x + 0.5.
            let xa = to_px((span.from - 0.5).ceil(), x0, x1);
            let xb = to_px((span.to - 0.5).floor() + 1.0, xa, x1);
            if xa >= xb {
                continue;
            }
            let (mut ia, mut ib, full) = match span.inner {
                Some((lo, hi, full)) if y >= fy0 && y < fy1 => {
                    let ia = to_px((lo - 0.5).ceil(), xa.max(fx0), xb);
                    let ib = to_px((hi - 0.5).floor() + 1.0, ia, xb.min(fx1).max(ia));
                    (ia, ib, full)
                }
                _ => (xb, xb, false),
            };
            if ia >= ib {
                ia = xb;
                ib = xb;
            }
            let inside_clip = y >= fy0 && y < fy1 && xa >= fx0 && xb <= fx1;
            let line = self.row_mut(y);
            if inside_clip {
                for x in xa..ia {
                    let k = coverage(x as f32 + 0.5, py);
                    if k > 0.0 {
                        blend8(&mut line[x], pack8(c, k.min(1.0)));
                    }
                }
            } else {
                let cy0_k = (py - cy0 + 0.5).clamp(0.0, 1.0);
                let cy1_k = (cy1 - py + 0.5).clamp(0.0, 1.0);
                for x in xa..ia {
                    let px = x as f32 + 0.5;
                    // Soft edge where the clip cuts through a pixel.
                    let k = coverage(px, py) * ((px - cx0 + 0.5).clamp(0.0, 1.0)) * ((cx1 - px + 0.5).clamp(0.0, 1.0)) * cy0_k * cy1_k;
                    if k > 0.0 {
                        blend8(&mut line[x], pack8(c, k.min(1.0)));
                    }
                }
            }
            if full {
                if opaque {
                    line[ia..ib].fill(packed8);
                } else if packed8 != 0 {
                    blend_row(&mut line[ia..ib], packed8);
                }
            }
            if inside_clip {
                for x in ib..xb {
                    let k = coverage(x as f32 + 0.5, py);
                    if k > 0.0 {
                        blend8(&mut line[x], pack8(c, k.min(1.0)));
                    }
                }
            } else {
                let cy0_k = (py - cy0 + 0.5).clamp(0.0, 1.0);
                let cy1_k = (cy1 - py + 0.5).clamp(0.0, 1.0);
                for x in ib..xb {
                    let px = x as f32 + 0.5;
                    // Soft edge where the clip cuts through a pixel.
                    let k = coverage(px, py) * ((px - cx0 + 0.5).clamp(0.0, 1.0)) * ((cx1 - px + 0.5).clamp(0.0, 1.0)) * cy0_k * cy1_k;
                    if k > 0.0 {
                        blend8(&mut line[x], pack8(c, k.min(1.0)));
                    }
                }
            }
        }
    }

    /// A tiny square of `size` logical units, blended without anti-aliasing (stars, particles).
    pub fn point(&mut self, x: f32, y: f32, size: f32, c: Color) {
        if !(x.is_finite() && y.is_finite() && size.is_finite() && size > 0.0) {
            return;
        }
        let clip = self.clip_rect();
        if !clip.contains(x, y) {
            return;
        }
        let s = self.scale;
        let n = (size * s).clamp(1.0, 256.0) as usize;
        let px = ((x * s).max(0.0) as usize).min(self.w);
        let py = ((y * s).max(0.0) as usize).min(self.h);
        let packed = pack8(c, 1.0);
        let x1 = px.saturating_add(n).min(self.w);
        if px >= x1 {
            return;
        }
        for yy in py..py.saturating_add(n).min(self.h) {
            let row = self.row_mut(yy);
            for p in &mut row[px..x1] {
                blend8(p, packed);
            }
        }
    }

    pub fn fill_rect(&mut self, r: Rect, c: Color) {
        let s = self.scale;
        let (ax, ay, bx, by) = (r.x * s, r.y * s, r.right() * s, r.bottom() * s);
        if !(ax.is_finite() && ay.is_finite() && bx.is_finite() && by.is_finite()) || bx <= ax || by <= ay {
            return;
        }
        #[cfg(test)]
        let use_fast = !tests::GENERIC.with(|g| g.get());
        #[cfg(not(test))]
        let use_fast = true;
        if use_fast {
            let clip = self.clip_rect();
            let (cx0, cy0, cx1, cy1) = (clip.x * s, clip.y * s, clip.right() * s, clip.bottom() * s);
            let is_int = |v: f32| (v - v.round()).abs() < 1e-3;
            if is_int(ax) && is_int(ay) && is_int(bx) && is_int(by) && is_int(cx0) && is_int(cy0) && is_int(cx1) && is_int(cy1) {
                let x0 = ax.round().max(cx0.round()).max(0.0) as usize;
                let y0 = ay.round().max(cy0.round()).max(0.0) as usize;
                let x1 = (bx.round().min(cx1.round()).max(0.0) as usize).min(self.w);
                let y1 = (by.round().min(cy1.round()).max(0.0) as usize).min(self.h);
                if x0 < x1 && y0 < y1 {
                    let packed8 = pack8(c, 1.0);
                    if packed8 == 0 {
                        return;
                    }
                    if packed8 >> 24 == 0xFF {
                        if self.ext_ptr.is_null() {
                            if self.px.len() >= self.w.saturating_mul(self.h) {
                                unsafe { par_clear::fill_subrect(self.px.as_mut_ptr(), self.w, x0, y0, x1, y1, packed8) };
                            }
                        } else {
                            unsafe { par_clear::fill_subrect(self.ext_ptr, self.ext_stride, x0, y0, x1, y1, packed8) };
                        }
                    } else {
                        for y in y0..y1 {
                            blend_row(&mut self.row_mut(y)[x0..x1], packed8);
                        }
                    }
                }
                return;
            }
        }
        let row = |py: f32| Span { from: f32::MIN, to: f32::MAX, inner: (py - 0.5 >= ay && py + 0.5 <= by).then_some((ax + 0.5, bx - 0.5, true)) };
        self.fill_rows(r, c, row, |px, py| ((px - ax + 0.5).clamp(0.0, 1.0)) * ((bx - px + 0.5).clamp(0.0, 1.0)) * ((py - ay + 0.5).clamp(0.0, 1.0)) * ((by - py + 0.5).clamp(0.0, 1.0)));
    }

    pub fn fill_round_rect(&mut self, r: Rect, radius: f32, c: Color) {
        let s = self.scale;
        let rad = (radius * s).min(r.w * s / 2.0).min(r.h * s / 2.0).max(0.0);
        #[cfg(test)]
        let use_fast = !tests::GENERIC.with(|g| g.get());
        #[cfg(not(test))]
        let use_fast = true;
        // Fast split for large opaque pixel-aligned rounded cards/panels: draw only the top & bottom
        // rounded corner bands through SDF coverage and parallel-fill the flat middle span directly.
        if use_fast {
            let (ax, ay, bx, by) = (r.x * s, r.y * s, r.right() * s, r.bottom() * s);
            let packed8 = pack8(c, 1.0);
            if packed8 >> 24 == 0xFF && ax.is_finite() && ay.is_finite() && bx.is_finite() && by.is_finite() && bx > ax && by > ay {
                let clip = self.clip_rect();
                let (cx0, cy0, cx1, cy1) = (clip.x * s, clip.y * s, clip.right() * s, clip.bottom() * s);
                let is_int = |v: f32| (v - v.round()).abs() < 1e-3;
                let cap = (rad + 1.0).ceil();
                if is_int(ax) && is_int(ay) && is_int(bx) && is_int(by) && is_int(cx0) && is_int(cy0) && is_int(cx1) && is_int(cy1) && (by - ay) > cap * 2.0 + 32.0 {
                    let x0 = ax.round().max(cx0.round()).max(0.0) as usize;
                    let x1 = (bx.round().min(cx1.round()).max(0.0) as usize).min(self.w);
                    let mid_y0 = (ay + cap).round().max(cy0.round()).max(0.0) as usize;
                    let mid_y1 = ((by - cap).round().min(cy1.round()).max(0.0) as usize).min(self.h);
                    if x0 < x1 && mid_y0 < mid_y1 && (x1 - x0).saturating_mul(mid_y1 - mid_y0) >= 64_000 {
                        if self.ext_ptr.is_null() {
                            if self.px.len() >= self.w.saturating_mul(self.h) {
                                unsafe { par_clear::fill_subrect(self.px.as_mut_ptr(), self.w, x0, mid_y0, x1, mid_y1, packed8) };
                            }
                        } else {
                            unsafe { par_clear::fill_subrect(self.ext_ptr, self.ext_stride, x0, mid_y0, x1, mid_y1, packed8) };
                        }
                        let (cx, cy) = ((r.x + r.w / 2.0) * s, (r.y + r.h / 2.0) * s);
                        let (hx, hy) = (r.w * s / 2.0 - rad, r.h * s / 2.0 - rad);
                        let row = |py: f32| {
                            let qy = (py - cy).abs() - hy;
                            let outer = if qy <= 0.0 {
                                hx + rad + 0.6
                            } else if qy < rad + 0.6 {
                                hx + ((rad + 0.6).powi(2) - qy * qy).max(0.0).sqrt()
                            } else {
                                return Span { from: 1.0, to: 0.0, inner: None };
                            };
                            let half = if qy <= 0.0 {
                                if qy <= rad - 0.5 { hx + rad - 0.5 } else { -1.0 }
                            } else if qy < rad - 0.5 {
                                hx + ((rad - 0.5).powi(2) - qy * qy).max(0.0).sqrt()
                            } else {
                                -1.0
                            };
                            Span { from: cx - outer, to: cx + outer, inner: (half > 0.0).then_some((cx - half, cx + half, true)) }
                        };
                        let cov = |px: f32, py: f32| {
                            let qx = (px - cx).abs() - hx;
                            let qy = (py - cy).abs() - hy;
                            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - rad;
                            (0.5 - outside).clamp(0.0, 1.0)
                        };
                        let cap_l = cap / s;
                        self.fill_rows(Rect::new(r.x, r.y, r.w, cap_l), c, row, cov);
                        self.fill_rows(Rect::new(r.x, r.bottom() - cap_l, r.w, cap_l), c, row, cov);
                        return;
                    }
                }
            }
        }
        let (cx, cy) = ((r.x + r.w / 2.0) * s, (r.y + r.h / 2.0) * s);
        let (hx, hy) = (r.w * s / 2.0 - rad, r.h * s / 2.0 - rad);
        let row = |py: f32| {
            let qy = (py - cy).abs() - hy;
            let outer = if qy <= 0.0 {
                hx + rad + 0.6
            } else if qy < rad + 0.6 {
                hx + ((rad + 0.6).powi(2) - qy * qy).max(0.0).sqrt()
            } else {
                return Span { from: 1.0, to: 0.0, inner: None };
            };
            let half = if qy <= 0.0 {
                if qy <= rad - 0.5 { hx + rad - 0.5 } else { -1.0 }
            } else if qy < rad - 0.5 {
                hx + ((rad - 0.5).powi(2) - qy * qy).max(0.0).sqrt()
            } else {
                -1.0
            };
            Span {
                from: cx - outer,
                to: cx + outer,
                inner: (half > 0.0).then_some((cx - half, cx + half, true)),
            }
        };
        self.fill_rows(r, c, row, |px, py| {
            let qx = (px - cx).abs() - hx;
            let qy = (py - cy).abs() - hy;
            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - rad;
            (0.5 - outside).clamp(0.0, 1.0)
        });
    }

    /// A rounded outline `width` wide, inside the rectangle.
    pub fn stroke_round_rect(&mut self, r: Rect, radius: f32, width: f32, c: Color) {
        let s = self.scale;
        let rad = (radius * s).min(r.w * s / 2.0).min(r.h * s / 2.0).max(0.0);
        let (cx, cy) = ((r.x + r.w / 2.0) * s, (r.y + r.h / 2.0) * s);
        let (hx, hy) = (r.w * s / 2.0 - rad, r.h * s / 2.0 - rad);
        let w = width * s;
        let coverage = |px: f32, py: f32| {
            let qx = (px - cx).abs() - hx;
            let qy = (py - cy).abs() - hy;
            let d = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - rad;
            let outer = (0.5 - d).clamp(0.0, 1.0);
            let inner = (0.5 - (d + w)).clamp(0.0, 1.0);
            outer - inner
        };
        // Only the band along the outline is visited: four corner boxes and four edge strips,
        // on whole pixels so that no pixel is drawn twice.
        let (x0, y0) = ((r.x * s).floor(), (r.y * s).floor());
        let (x1, y1) = ((r.right() * s).ceil(), (r.bottom() * s).ceil());
        let band = (rad + w + 2.0).ceil();
        let (bx, by) = (band.min(((x1 - x0) / 2.0).floor()), band.min(((y1 - y0) / 2.0).floor()));
        let edge = (w + 2.0).ceil();
        let (ex, ey) = (edge.min(bx), edge.min(by));
        let px_rect = |a: f32, b: f32, c2: f32, d: f32| Rect::new((a + 0.01) / s, (b + 0.01) / s, (c2 - a - 0.02) / s, (d - b - 0.02) / s);
        let mut parts = [Rect::default(); 8];
        let mut n = 0usize;
        parts[n] = px_rect(x0, y0, x0 + bx, y0 + by);
        n += 1;
        parts[n] = px_rect(x1 - bx, y0, x1, y0 + by);
        n += 1;
        parts[n] = px_rect(x0, y1 - by, x0 + bx, y1);
        n += 1;
        parts[n] = px_rect(x1 - bx, y1 - by, x1, y1);
        n += 1;
        if x1 - bx > x0 + bx {
            parts[n] = px_rect(x0 + bx, y0, x1 - bx, y0 + ey);
            n += 1;
            parts[n] = px_rect(x0 + bx, y1 - ey, x1 - bx, y1);
            n += 1;
        }
        if y1 - by > y0 + by {
            parts[n] = px_rect(x0, y0 + by, x0 + ex, y1 - by);
            n += 1;
            parts[n] = px_rect(x1 - ex, y0 + by, x1, y1 - by);
            n += 1;
        }
        for part in &parts[..n] {
            if part.w > 0.0 && part.h > 0.0 {
                self.fill_rows(*part, c, |_| Span::ALL, coverage);
            }
        }
    }

    pub fn fill_circle(&mut self, x: f32, y: f32, radius: f32, c: Color) {
        let s = self.scale;
        let (cx, cy, rr) = (x * s, y * s, radius * s);
        let row = |py: f32| {
            let dy = py - cy;
            let outer = ((rr + 0.6).powi(2) - dy * dy).max(0.0).sqrt();
            let inner = (rr - 0.6).powi(2) - dy * dy;
            Span { from: cx - outer, to: cx + outer, inner: (inner > 0.0).then(|| (cx - inner.sqrt(), cx + inner.sqrt(), true)) }
        };
        self.fill_rows(Rect::new(x - radius - 1.0, y - radius - 1.0, radius * 2.0 + 2.0, radius * 2.0 + 2.0), c, row, |px, py| {
            let d = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - rr;
            (0.5 - d).clamp(0.0, 1.0)
        });
    }

    /// The pixels under `r` (cut to the canvas) and their pixel box, to `paste` back later.
    pub fn copy(&self, r: Rect) -> Option<((usize, usize, usize, usize), Vec<u32>)> {
        let s = self.scale;
        let x0 = (r.x * s).floor().max(0.0) as usize;
        let y0 = (r.y * s).floor().max(0.0) as usize;
        let x1 = ((r.right() * s).ceil().max(0.0) as usize).min(self.w);
        let y1 = ((r.bottom() * s).ceil().max(0.0) as usize).min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        let mut out = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            out.extend_from_slice(&self.row(y)[x0..x1]);
        }
        Some(((x0, y0, x1, y1), out))
    }

    /// Make a pixel box fully transparent (premultiplied zero), for GPU content the window
    /// composites under the canvas (`surface::layer`).
    pub fn clear_px(&mut self, (x0, y0, x1, y1): (usize, usize, usize, usize)) {
        let (x1, y1) = (x1.min(self.w), y1.min(self.h));
        if x0 >= x1 {
            return;
        }
        for y in y0..y1 {
            self.row_mut(y)[x0..x1].fill(0);
        }
    }

    /// Put back pixels taken with `copy`. False (and nothing drawn) when they no longer fit.
    pub fn paste(&mut self, (x0, y0, x1, y1): (usize, usize, usize, usize), px: &[u32]) -> bool {
        let w = x1.saturating_sub(x0);
        let h = y1.saturating_sub(y0);
        if x1 > self.w || y1 > self.h || w == 0 || h == 0 || w.checked_mul(h) != Some(px.len()) {
            return false;
        }
        for (k, y) in (y0..y1).enumerate() {
            self.row_mut(y)[x0..x1].copy_from_slice(&px[k * w..(k + 1) * w]);
        }
        true
    }

    /// A small filled circle (a scatter point): the same coverage as `fill_circle`, in a tight
    /// loop with no per-row spans. Dots the clip cuts fall back to `fill_circle`.
    pub fn fill_dot(&mut self, x: f32, y: f32, radius: f32, c: Color) {
        if !(x.is_finite() && y.is_finite() && radius.is_finite() && radius > 0.0) {
            return;
        }
        let s = self.scale;
        let (cx, cy, rr) = (x * s, y * s, radius * s);
        let clip = self.clip_rect();
        let (x0, y0) = ((cx - rr - 1.0).floor(), (cy - rr - 1.0).floor());
        let (x1, y1) = ((cx + rr + 1.0).ceil(), (cy + rr + 1.0).ceil());
        let inside = x0 >= (clip.x * s).ceil().max(0.0) && y0 >= (clip.y * s).ceil().max(0.0) && x1 <= (clip.right() * s).floor().min(self.w as f32) && y1 <= (clip.bottom() * s).floor().min(self.h as f32);
        if !inside || rr > 8.0 {
            self.fill_circle(x, y, radius, c);
            return;
        }
        let (outer2, inner2) = ((rr + 0.5).powi(2), (rr - 0.5).max(0.0).powi(2));
        let full = pack8(c, 1.0);
        for py in y0 as usize..y1 as usize {
            let dy = py as f32 + 0.5 - cy;
            let line = self.row_mut(py);
            for (px, p) in line.iter_mut().enumerate().take(x1 as usize).skip(x0 as usize) {
                let dx = px as f32 + 0.5 - cx;
                let d2 = dx * dx + dy * dy;
                if d2 >= outer2 {
                    continue;
                }
                if d2 <= inner2 {
                    blend8(p, full);
                } else {
                    blend8(p, pack8(c, (rr + 0.5 - d2.sqrt()).clamp(0.0, 1.0)));
                }
            }
        }
    }

    pub fn stroke_circle(&mut self, x: f32, y: f32, radius: f32, width: f32, c: Color) {
        let s = self.scale;
        let (cx, cy, rr, w) = (x * s, y * s, radius * s, width * s / 2.0);
        let row = |py: f32| {
            let dy = py - cy;
            let outer = ((rr + w + 0.6).powi(2) - dy * dy).max(0.0).sqrt();
            let hole = (rr - w - 0.6).max(0.0).powi(2) - dy * dy;
            Span { from: cx - outer, to: cx + outer, inner: (hole > 0.0).then(|| (cx - hole.sqrt(), cx + hole.sqrt(), false)) }
        };
        self.fill_rows(Rect::new(x - radius - width, y - radius - width, (radius + width) * 2.0, (radius + width) * 2.0), c, row, |px, py| {
            let d = (((px - cx).powi(2) + (py - cy).powi(2)).sqrt() - rr).abs() - w;
            (0.5 - d).clamp(0.0, 1.0)
        });
    }

    /// A straight line with round ends.
    pub fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, c: Color) {
        let s = self.scale;
        let (ax, ay, bx, by) = (x0 * s, y0 * s, x1 * s, y1 * s);
        let hw = (width * s / 2.0).max(0.5);
        let (dx, dy) = (bx - ax, by - ay);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        let pad = width / 2.0 + 1.0;
        let bounds = Rect::new(x0.min(x1) - pad, y0.min(y1) - pad, (x1 - x0).abs() + 2.0 * pad, (y1 - y0).abs() + 2.0 * pad);
        // Thin lines keep their brightness by spreading over a pixel's width.
        let fade = (width * s).min(1.0);
        // Each row only needs the few pixels near the line.
        let len = len2.sqrt();
        let reach = hw + 0.75;
        let row = |py: f32| {
            if dy.abs() < 1e-3 * len {
                return Span::ALL;
            }
            let xc = ax + (py - ay) * dx / dy;
            let half = reach * len / dy.abs();
            Span { from: xc - half, to: xc + half, inner: None }
        };
        self.fill_rows(bounds, c, row, |px, py| {
            let t = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
            let (qx, qy) = (ax + t * dx - px, ay + t * dy - py);
            let d = (qx * qx + qy * qy).sqrt() - hw;
            (0.5 - d).clamp(0.0, 1.0) * fade
        });
    }

    pub fn polyline(&mut self, points: &[(f32, f32)], width: f32, c: Color) {
        for w in points.windows(2) {
            self.line(w[0].0, w[0].1, w[1].0, w[1].1, width, c);
        }
    }

    /// The area under a line down to `base` (for area charts).
    pub fn fill_under(&mut self, points: &[(f32, f32)], base: f32, c: Color) {
        let s = self.scale;
        for w in points.windows(2) {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            if x1 <= x0 {
                continue;
            }
            let bounds = Rect::new(x0, y0.min(y1).min(base), x1 - x0, (y0.max(y1).max(base) - y0.min(y1).min(base)).max(1.0));
            let (ax, bx) = (x0 * s, x1 * s);
            let (ay, by, bs) = (y0 * s, y1 * s, base * s);
            self.fill_by(bounds, c, |px, py| {
                if px < ax || px >= bx {
                    return 0.0;
                }
                let t = (px - ax) / (bx - ax);
                let top = ay + (by - ay) * t;
                let (lo, hi) = if top < bs { (top, bs) } else { (bs, top) };
                ((py - lo + 0.5).clamp(0.0, 1.0)) * ((hi - py + 0.5).clamp(0.0, 1.0))
            });
        }
    }

    /// Draw a mask whose top-left pixel lands at device pixel (x, y).
    pub fn draw_mask_px(&mut self, mask: &Mask, x: i64, y: i64, c: Color) {
        let clip = self.clip_rect();
        let s = self.scale;
        if mask.w == 0 || mask.h == 0 || mask.data.len() < mask.w.saturating_mul(mask.h) {
            return;
        }
        let cx0 = ((clip.x * s).floor() as i64).max(0);
        let cy0 = ((clip.y * s).floor() as i64).max(0);
        let cx1 = ((clip.right() * s).ceil() as i64).min(self.w as i64);
        let cy1 = ((clip.bottom() * s).ceil() as i64).min(self.h as i64);
        if cx0 >= cx1 || cy0 >= cy1 {
            return;
        }
        let mh = mask.h as i64;
        let mw = mask.w as i64;
        let my0 = cy0.saturating_sub(y).max(0);
        let my1 = cy1.saturating_sub(y).min(mh);
        let mx0 = cx0.saturating_sub(x).max(0);
        let mx1 = cx1.saturating_sub(x).min(mw);
        if my0 >= my1 || mx0 >= mx1 {
            return;
        }
        let cr = (clamp01(c.r) * 255.0 + 0.5) as u32;
        let cg = (clamp01(c.g) * 255.0 + 0.5) as u32;
        let cb = (clamp01(c.b) * 255.0 + 0.5) as u32;
        let ca = (clamp01(c.a) * 255.0 + 0.5) as u32;
        if ca == 0 {
            return;
        }
        let solid = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
        let rb_col = (cr << 16) | cb;
        let ag_col = (255u32 << 16) | cg;
        let dx0 = (x + mx0) as usize;
        let dx1 = (x + mx1) as usize;
        let sx0 = mx0 as usize;
        let sx1 = mx1 as usize;
        for my in my0..my1 {
            let py = (y + my) as usize;
            let dst_row = &mut self.row_mut(py)[dx0..dx1];
            let src_row = &mask.data[my as usize * mask.w + sx0..my as usize * mask.w + sx1];
            blend_mask_row(dst_row, src_row, solid, rb_col, ag_col, ca);
        }
    }

    /// Draw a premultiplied BGRA pixel buffer (e.g. color emoji glyphs) whose top-left lands at
    /// device pixel `(x, y)`, respecting the active clip rectangle and `alpha` (`0.0..=1.0`).
    pub fn draw_color_px(&mut self, src: &[u32], sw: usize, sh: usize, x: i64, y: i64, alpha: f32) {
        let Some(need) = sw.checked_mul(sh) else { return };
        if sw == 0 || sh == 0 || src.len() < need {
            return;
        }
        let a_u8 = (clamp01(alpha) * 255.0 + 0.5) as u32;
        if a_u8 == 0 {
            return;
        }
        let clip = self.clip_rect();
        let s = self.scale;
        let cx0 = ((clip.x * s).floor() as i64).max(0);
        let cy0 = ((clip.y * s).floor() as i64).max(0);
        let cx1 = ((clip.right() * s).ceil() as i64).min(self.w as i64);
        let cy1 = ((clip.bottom() * s).ceil() as i64).min(self.h as i64);
        if cx0 >= cx1 || cy0 >= cy1 {
            return;
        }
        let my0 = cy0.saturating_sub(y).max(0);
        let my1 = cy1.saturating_sub(y).min(sh as i64);
        let mx0 = cx0.saturating_sub(x).max(0);
        let mx1 = cx1.saturating_sub(x).min(sw as i64);
        if my0 >= my1 || mx0 >= mx1 {
            return;
        }
        let dx0 = (x + mx0) as usize;
        let dx1 = (x + mx1) as usize;
        let sx0 = mx0 as usize;
        let sx1 = mx1 as usize;
        for my in my0..my1 {
            let py = (y + my) as usize;
            let dst_row = &mut self.row_mut(py)[dx0..dx1];
            let src_row = &src[my as usize * sw + sx0..my as usize * sw + sx1];
            blend_image_row(dst_row, src_row, a_u8);
        }
    }

    /// Draw an image (premultiplied BGRA, `iw`×`ih`) stretched into a logical rectangle.
    /// `smooth` interpolates; otherwise each source pixel becomes a sharp block (heatmaps).
    /// Copy the pixels under a logical rectangle (for caching a finished region).
    pub fn grab(&self, r: Rect) -> Grabbed {
        let Some((x0, y0, x1, y1)) = self.pixel_box(r) else { return Grabbed::default() };
        let mut px = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            px.extend_from_slice(&self.row(y)[x0..x1]);
        }
        Grabbed { x: x0, y: y0, w: x1 - x0, h: y1 - y0, px }
    }

    /// Refresh the part of a grabbed picture under a logical rectangle from the canvas.
    pub fn grab_into(&self, g: &mut Grabbed, r: Rect) {
        let Some((x0, y0, x1, y1)) = self.pixel_box(r) else { return };
        let (x0, y0, x1, y1) = (x0.max(g.x), y0.max(g.y), x1.min(g.x + g.w), y1.min(g.y + g.h));
        if x0 >= x1 || y0 >= y1 || g.px.len() < g.w * g.h {
            return;
        }
        for y in y0..y1 {
            let at = (y - g.y) * g.w + (x0 - g.x);
            g.px[at..at + (x1 - x0)].copy_from_slice(&self.row(y)[x0..x1]);
        }
    }

    /// Put grabbed pixels back where they came from.
    pub fn put(&mut self, g: &Grabbed) {
        if g.w == 0 || g.h == 0 || g.x.saturating_add(g.w) > self.w || g.y.saturating_add(g.h) > self.h || g.px.len() < g.w.saturating_mul(g.h) {
            return;
        }
        for row in 0..g.h {
            let dst = &mut self.row_mut(g.y + row)[g.x..g.x + g.w];
            dst.copy_from_slice(&g.px[row * g.w..(row + 1) * g.w]);
        }
    }

    pub fn draw_image(&mut self, img: &[u32], iw: usize, ih: usize, r: Rect, smooth: bool) {
        self.draw_image_alpha(img, iw, ih, r, smooth, 1.0);
    }

    /// Draw a premultiplied BGRA image stretched into `r` with an extra opacity multiplier `alpha`
    /// (`0.0..=1.0`), reusing the resampled cache across alpha changes without re-hashing or
    /// reallocating when fading images in or out.
    pub fn draw_image_alpha(&mut self, img: &[u32], iw: usize, ih: usize, r: Rect, smooth: bool, alpha: f32) {
        let Some(need) = iw.checked_mul(ih) else { return };
        if iw == 0 || ih == 0 || img.len() < need {
            return;
        }
        let a_u8 = (clamp01(alpha) * 255.0 + 0.5) as u32;
        if a_u8 == 0 {
            return;
        }
        let Some((x0, y0, x1, y1)) = self.pixel_box(r) else { return };
        let s = self.scale;
        let (rx, ry, rw, rh) = (r.x * s, r.y * s, r.w * s, r.h * s);
        if rw <= 0.0 || rh <= 0.0 {
            return;
        }
        // Fast-path 1:1 blits (icons, exact-size surfaces) without hashing or resampling every frame.
        let one_to_one = (rw - iw as f32).abs() < 0.5 && (rh - ih as f32).abs() < 0.5 && (rx - rx.round()).abs() < 0.25 && (ry - ry.round()).abs() < 0.25;
        if !smooth || one_to_one {
            // Exact 1:1 contiguous row blit (icons, sprites): zero column-index Vec, full NEON SIMD.
            if one_to_one {
                let ix0 = ((x0 as f32 + 0.5 - rx).max(0.0) as usize).min(iw - 1);
                let bw = (x1 - x0).min(iw - ix0);
                for y in y0..y1 {
                    let iy = (((y as f32 + 0.5 - ry) / rh * ih as f32).max(0.0) as usize).min(ih - 1);
                    let src_row = &img[iy * iw + ix0..iy * iw + ix0 + bw];
                    let dst_row = &mut self.row_mut(y)[x0..x0 + bw];
                    blend_image_row(dst_row, src_row, a_u8);
                }
                return;
            }
            // Nearest pixel: the source column of every target column is the same on each row.
            let cols: Vec<usize> = (x0..x1).map(|x| (((x as f32 + 0.5 - rx) / rw * iw as f32).max(0.0) as usize).min(iw - 1)).collect();
            for y in y0..y1 {
                let iy = (((y as f32 + 0.5 - ry) / rh * ih as f32).max(0.0) as usize).min(ih - 1);
                let src = &img[iy * iw..(iy + 1) * iw];
                let dst_row = &mut self.row_mut(y)[x0..x1];
                for (dst, &sc) in dst_row.iter_mut().zip(&cols) {
                    let v = scale_premul_px(src[sc], a_u8);
                    blend8(dst, v);
                }
            }
            return;
        }
        // Cheap metadata + strided pixel fingerprint (O(1) bounded work per frame instead of
        // hashing every pixel of multi-megapixel images on every redraw).
        let mut key = 0xcbf2_9ce4_8422_2325u64;
        let mix = |k: &mut u64, v: u64| {
            *k = (*k ^ v).wrapping_mul(0x0100_0000_01b3);
        };
        mix(&mut key, img.as_ptr() as usize as u64);
        mix(&mut key, img.len() as u64);
        for v in [iw as u32, ih as u32, x0 as u32, y0 as u32, x1 as u32, y1 as u32, rx.to_bits(), ry.to_bits(), rw.to_bits(), rh.to_bits()] {
            mix(&mut key, v as u64);
        }
        let step = (need / 128).max(1);
        let mut idx = 0usize;
        while idx < need {
            mix(&mut key, img[idx] as u64);
            idx += step;
        }
        mix(&mut key, img[need - 1] as u64);
        let bw = x1 - x0;
        let bh = y1 - y0;
        let Some(expected_len) = bw.checked_mul(bh) else { return };
        let f = self.frame;
        let pos = match self.resampled.iter().position(|e| e.0 == key && e.1.len() == expected_len) {
            Some(p) => p,
            None => {
                let mut out = Vec::with_capacity(expected_len);
                // Precompute x sample coordinates and weights once instead of per pixel.
                let xs: Vec<(usize, usize, u32)> = (x0..x1)
                    .map(|x| {
                        let fx = ((x as f32 + 0.5 - rx) / rw * iw as f32 - 0.5).clamp(0.0, iw as f32 - 1.0);
                        let ix = fx as usize;
                        let jx = (ix + 1).min(iw - 1);
                        let tx = ((fx - ix as f32) * 256.0 + 0.5) as u32;
                        (ix, jx, tx.min(256))
                    })
                    .collect();
                for y in y0..y1 {
                    let fy = ((y as f32 + 0.5 - ry) / rh * ih as f32 - 0.5).clamp(0.0, ih as f32 - 1.0);
                    let iy = fy as usize;
                    let jy = (iy + 1).min(ih - 1);
                    let ty = (((fy - iy as f32) * 256.0 + 0.5) as u32).min(256);
                    let row0 = &img[iy * iw..(iy + 1) * iw];
                    let row1 = &img[jy * iw..(jy + 1) * iw];
                    for &(ix, jx, tx) in &xs {
                        out.push(lerp4_fixed(row0[ix], row0[jx], row1[ix], row1[jx], tx, ty));
                    }
                }
                if self.resampled.len() >= 24 {
                    self.resampled.remove(0);
                }
                self.resampled.push((key, out, f));
                self.resampled.len() - 1
            }
        };
        self.resampled[pos].2 = f;
        let w = self.w;
        let Canvas { px, ext_ptr, ext_stride, resampled, .. } = self;
        let src = &resampled[pos].1;
        if src.len() != expected_len {
            return;
        }
        for (k, y) in (y0..y1).enumerate() {
            let row = &src[k * bw..(k + 1) * bw];
            let dst = if ext_ptr.is_null() {
                &mut px[y * w + x0..y * w + x1]
            } else {
                unsafe { std::slice::from_raw_parts_mut(ext_ptr.add(y * *ext_stride + x0), bw) }
            };
            if a_u8 == 255 && row.iter().all(|v| v >> 24 == 0xFF) {
                dst.copy_from_slice(row);
            } else {
                blend_image_row(dst, row, a_u8);
            }
        }
    }

    /// Fill a triangle given in logical units (3D views).
    pub fn fill_triangle(&mut self, p: [(f32, f32); 3], c: Color) {
        if !p.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
            return;
        }
        let s = self.scale;
        let q = [(p[0].0 * s, p[0].1 * s), (p[1].0 * s, p[1].1 * s), (p[2].0 * s, p[2].1 * s)];
        let area = (q[1].0 - q[0].0) * (q[2].1 - q[0].1) - (q[2].0 - q[0].0) * (q[1].1 - q[0].1);
        if area.abs() < 1e-6 {
            return;
        }
        let minx = p.iter().map(|v| v.0).fold(f32::MAX, f32::min);
        let maxx = p.iter().map(|v| v.0).fold(f32::MIN, f32::max);
        let miny = p.iter().map(|v| v.1).fold(f32::MAX, f32::min);
        let maxy = p.iter().map(|v| v.1).fold(f32::MIN, f32::max);
        let edge = |a: (f32, f32), b: (f32, f32), x: f32, y: f32| {
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len = (dx * dx + dy * dy).sqrt().max(1e-6);
            -(((x - a.0) * dy - (y - a.1) * dx) / len * area.signum())
        };
        self.fill_by(Rect::new(minx - 1.0, miny - 1.0, maxx - minx + 2.0, maxy - miny + 2.0), c, |x, y| {
            let e0 = edge(q[0], q[1], x, y);
            let e1 = edge(q[1], q[2], x, y);
            let e2 = edge(q[2], q[0], x, y);
            (e0.min(e1).min(e2) + 0.5).clamp(0.0, 1.0)
        });
    }
}

/// Integer fixed-point bilinear interpolation of 4 premultiplied BGRA pixels (`tx`, `ty` in `0..=256`),
/// processing two 8-bit channels at a time (SWAR).
#[inline(always)]
fn lerp4_fixed(a: u32, b: u32, c: u32, d: u32, tx: u32, ty: u32) -> u32 {
    if (a | b | c | d) == 0 {
        return 0;
    }
    let ix = 256 - tx;
    let iy = 256 - ty;
    let lerp2 = |p: u32, q: u32, w0: u32, w1: u32| -> u32 {
        let rb = ((p & 0x00FF_00FF) * w0 + (q & 0x00FF_00FF) * w1 + 0x0080_0080) >> 8;
        let ag = (((p >> 8) & 0x00FF_00FF) * w0 + ((q >> 8) & 0x00FF_00FF) * w1 + 0x0080_0080) >> 8;
        (rb & 0x00FF_00FF) | ((ag & 0x00FF_00FF) << 8)
    };
    let top = lerp2(a, b, ix, tx);
    let bot = lerp2(c, d, ix, tx);
    lerp2(top, bot, iy, ty)
}

/// A colour as an opaque premultiplied pixel.
pub fn pixel(c: Color) -> u32 {
    let (r, g, b, a) = pack(c, 1.0);
    ((a * 255.0 + 0.5).clamp(0.0, 255.0) as u32) << 24
        | ((r * 255.0 + 0.5).clamp(0.0, 255.0) as u32) << 16
        | ((g * 255.0 + 0.5).clamp(0.0, 255.0) as u32) << 8
        | (b * 255.0 + 0.5).clamp(0.0, 255.0) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    thread_local! {
        pub static GENERIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn draw(generic: bool) -> Vec<u32> {
        GENERIC.with(|g| g.set(generic));
        let mut c = Canvas::new(300, 200, 2.0);
        c.clear(Color::hex(0x101010));
        c.push_clip(Rect::new(3.3, 2.7, 140.0, 95.0));
        let col = Color::hex(0x3fa0ff);
        c.fill_rect(Rect::new(10.3, 5.6, 50.2, 30.7), col);
        c.fill_rect(Rect::new(20.3, 15.6, 50.2, 30.7), col.with_alpha(0.5));
        c.fill_round_rect(Rect::new(60.2, 10.1, 70.5, 40.3), 9.0, col.with_alpha(0.7));
        c.fill_round_rect(Rect::new(1.0, 50.0, 160.0, 60.0), 12.0, Color::hex(0xff8040));
        c.stroke_round_rect(Rect::new(30.4, 40.2, 80.0, 30.0), 6.0, 1.5, Color::WHITE);
        c.stroke_round_rect(Rect::new(35.4, 45.2, 30.0, 20.0), 1.0, 1.0, Color::WHITE.with_alpha(0.4));
        c.fill_circle(40.0, 30.0, 17.3, col.with_alpha(0.6));
        c.fill_circle(100.0, 70.0, 2.2, Color::WHITE);
        c.stroke_circle(120.0, 40.0, 13.0, 1.5, Color::WHITE);
        for (i, &(a, b, w)) in [(0.0, 0.0, 0.8), (10.0, 90.0, 1.0), (5.0, 50.0, 2.5), (0.0, 40.0, 0.7), (60.0, 1.0, 1.2)].iter().enumerate() {
            c.line(2.0 + i as f32, 3.0, 2.0 + a + 130.0 - i as f32 * 20.0, 3.0 + b, w, Color::hex(0xe0558a).with_alpha(0.8));
        }
        c.line(10.0, 60.0, 140.0, 60.4, 1.0, Color::WHITE);
        c.line(70.0, 5.0, 70.3, 95.0, 1.0, Color::WHITE);
        c.px
    }

    #[test]
    fn outline_bands_match_a_full_fill() {
        for (r, rad, w, sc) in [(Rect::new(3.3, 4.7, 90.2, 41.5), 8.0, 1.0, 2.0), (Rect::new(1.0, 1.0, 30.0, 12.0), 6.0, 1.5, 1.0), (Rect::new(2.6, 2.2, 50.0, 18.4), 20.0, 2.0, 1.5)] {
            let mut a = Canvas::new(220, 120, sc);
            let mut b = Canvas::new(220, 120, sc);
            let c = Color::hex(0x3a8ee6).with_alpha(0.8);
            a.stroke_round_rect(r, rad, w, c);
            let s = sc;
            let rr = (rad * s).min(r.w * s / 2.0).min(r.h * s / 2.0);
            let (cx, cy) = ((r.x + r.w / 2.0) * s, (r.y + r.h / 2.0) * s);
            let (hx, hy) = (r.w * s / 2.0 - rr, r.h * s / 2.0 - rr);
            b.fill_by(r.inset(-1.0), c, |px, py| {
                let qx = (px - cx).abs() - hx;
                let qy = (py - cy).abs() - hy;
                let d = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - rr;
                (0.5 - d).clamp(0.0, 1.0) - (0.5 - (d + w * s)).clamp(0.0, 1.0)
            });
            assert_eq!(a.px, b.px, "outline {r:?} radius {rad} width {w} scale {sc}");
        }
    }

    #[test]
    fn dots_match_circles() {
        let mut a = Canvas::new(60, 40, 2.0);
        let mut b = Canvas::new(60, 40, 2.0);
        a.clear(Color::hex(0x202020));
        b.clear(Color::hex(0x202020));
        for (i, r) in [0.6f32, 1.5, 2.2, 3.4].iter().enumerate() {
            let c = Color::hex(0x3a8ee6).with_alpha(0.3 + i as f32 * 0.2);
            a.fill_dot(4.0 + i as f32 * 6.3, 8.2, *r, c);
            b.fill_circle(4.0 + i as f32 * 6.3, 8.2, *r, c);
        }
        let worst = a.px.iter().zip(&b.px).flat_map(|(x, y)| [0, 8, 16, 24].map(|s| (((x >> s) & 255) as i32 - ((y >> s) & 255) as i32).abs())).max().unwrap_or(0);
        assert!(worst <= 2, "dots and circles differ by {worst}");
    }

    #[test]
    fn fast_paths_match_the_exact_fill() {
        let (fast, exact) = (draw(false), draw(true));
        let mut worst = 0i32;
        for (a, b) in fast.iter().zip(&exact) {
            for sh in [0, 8, 16, 24] {
                worst = worst.max((((a >> sh) & 255) as i32 - ((b >> sh) & 255) as i32).abs());
            }
        }
        assert!(worst <= 1, "fast and exact fills differ by {worst}");
    }

    #[test]
    fn external_strided_surface_matches_owned_canvas() {
        let (w, h, stride) = (180usize, 120usize, 256usize);
        let paint = |c: &mut Canvas| {
            c.clear(Color::hex(0x141820));
            c.fill_rect(Rect::new(4.0, 6.0, 50.0, 30.0), Color::hex(0x3fa0ff));
            c.fill_round_rect(Rect::new(15.5, 12.2, 48.0, 26.0), 8.0, Color::hex(0xff8040).with_alpha(0.7));
            c.stroke_round_rect(Rect::new(10.0, 32.0, 60.0, 20.0), 5.0, 1.5, Color::WHITE);
            c.fill_dot(30.0, 42.0, 3.0, Color::hex(0x39d9c6));
            c.point(12.0, 10.0, 2.0, Color::WHITE.with_alpha(0.6));
            let img = vec![pixel(Color::rgba(0x39, 0xd9, 0xc6, 0.8)); 16];
            c.draw_image_alpha(&img, 4, 4, Rect::new(50.0, 10.0, 24.0, 24.0), true, 0.6);
            let mask = Mask { w: 8, h: 6, data: vec![180; 48] };
            c.draw_mask_px(&mask, 20, 20, Color::WHITE);
        };
        let mut owned = Canvas::new(w, h, 2.0);
        paint(&mut owned);
        let mut ext_buf = vec![0xDEAD_BEEFu32; stride * h];
        let mut ext = Canvas::new(1, 1, 2.0);
        unsafe { ext.attach_external(ext_buf.as_mut_ptr(), stride, w, h, 2.0) };
        paint(&mut ext);
        ext.detach_external();
        for y in 0..h {
            assert_eq!(&ext_buf[y * stride..y * stride + w], &owned.px[y * w..(y + 1) * w], "row {y} mismatch");
            assert!(ext_buf[y * stride + w..y * stride + stride].iter().all(|&p| p == 0xDEAD_BEEF), "row {y} overwrote padding");
        }
    }

    #[test]
    fn neon_image_blend_matches_scalar() {
        let mut src = Vec::with_capacity(67);
        for i in 0..67u32 {
            let a = if i % 7 == 0 { 0 } else if i % 11 == 0 { 255 } else { (i * 37) & 255 };
            let r = (a * ((i * 19) & 255)) / 255;
            let g = (a * ((i * 53) & 255)) / 255;
            let b = (a * ((i * 97) & 255)) / 255;
            src.push((a << 24) | (r << 16) | (g << 8) | b);
        }
        for alpha in [1u32, 64, 128, 200, 255] {
            let mut fast: Vec<u32> = (0..67u32).map(|i| 0xFF00_0000 | (((i * 13) & 255) << 16) | (((i * 29) & 255) << 8) | ((i * 43) & 255)).collect();
            let mut scalar = fast.clone();
            blend_image_row(&mut fast, &src, alpha);
            for (d, &v) in scalar.iter_mut().zip(&src) {
                if v != 0 {
                    blend8(d, scale_premul_px(v, alpha));
                }
            }
            assert_eq!(fast, scalar, "mismatch at alpha={alpha}");
        }
    }

    #[test]
    fn neon_mask_blend_matches_scalar() {
        let mask: Vec<u8> = (0..73u32)
            .map(|i| if i % 9 == 0 { 0 } else if i % 13 == 0 { 255 } else { ((i * 41) & 255) as u8 })
            .collect();
        let (cr, cg, cb) = (0x39u32, 0xd9u32, 0xc6u32);
        let solid = 0xFF00_0000 | (cr << 16) | (cg << 8) | cb;
        let rb_col = (cr << 16) | cb;
        let ag_col = (255u32 << 16) | cg;
        for ca in [1u32, 77, 160, 255] {
            let mut fast: Vec<u32> = (0..73u32).map(|i| 0xFF00_0000 | (((i * 17) & 255) << 16) | (((i * 31) & 255) << 8) | ((i * 59) & 255)).collect();
            let mut scalar = fast.clone();
            blend_mask_row(&mut fast, &mask, solid, rb_col, ag_col, ca);
            for (d, &k) in scalar.iter_mut().zip(&mask) {
                if k > 0 {
                    let sa = if ca == 255 {
                        k as u32
                    } else {
                        let t = ca * k as u32 + 128;
                        (t + (t >> 8)) >> 8
                    };
                    if sa == 255 {
                        *d = solid;
                    } else if sa > 0 {
                        blend_mask_px(d, rb_col, ag_col, sa);
                    }
                }
            }
            assert_eq!(fast, scalar, "mask blend mismatch at ca={ca}");
        }
    }

    #[test]
    fn saturating_blend_never_wraps_channels_and_point_clamps() {
        assert_eq!(add_sat_u8x4(0xFFFF_FFFF, 0x0101_0101), 0xFFFF_FFFF);
        assert_eq!(add_sat_u8x4(0x00FF_00FF, 0x0002_0003), 0x00FF_00FF);
        let mut px = 0xFFFF_FFFFu32;
        blend8(&mut px, 0x8080_8080);
        assert_eq!(px, 0xFFFF_FFFF);
        // Point near exact edge must not panic.
        let mut c = Canvas::new(10, 10, 1.0);
        c.point(9.999999, 9.999999, 2.0, Color::WHITE);
        c.point(10.0, 10.0, 2.0, Color::WHITE);
        // Resize down shrinks excessive capacity.
        let mut big = Canvas::new(1000, 1000, 1.0);
        let cap_big = big.px.capacity();
        big.resize(100, 100, 1.0);
        assert!(big.px.capacity() < cap_big);
    }
}
