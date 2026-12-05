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

#[inline]
fn blend(dst: &mut u32, (r, g, b, a): (f32, f32, f32, f32)) {
    if a <= 0.0 {
        return;
    }
    let d = *dst;
    let inv = 1.0 - a;
    let da = ((d >> 24) & 0xFF) as f32;
    let dr = ((d >> 16) & 0xFF) as f32;
    let dg = ((d >> 8) & 0xFF) as f32;
    let db = (d & 0xFF) as f32;
    let o = |s: f32, d: f32| (s * 255.0 + d * inv + 0.5).clamp(0.0, 255.0) as u32;
    *dst = (o(a, da) << 24) | (o(r, dr) << 16) | (o(g, dg) << 8) | o(b, db);
}

/// Premultiplied source for `blend8`: colour `c` at `coverage`, packed like a pixel.
#[inline]
fn pack8(c: Color, coverage: f32) -> u32 {
    let a = clamp01(c.a * coverage);
    let q = |v: f32| (clamp01(v) * a * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    ((a * 255.0 + 0.5).clamp(0.0, 255.0) as u32) << 24 | q(c.r) << 16 | q(c.g) << 8 | q(c.b)
}

/// `blend` in integers, two channels at a time (within one step of it).
#[inline]
fn blend8(dst: &mut u32, src: u32) {
    let inv = 255 - (src >> 24);
    let d = *dst;
    let mul = |v: u32| {
        let t = v * inv + 0x0080_0080;
        ((t + ((t >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF
    };
    *dst = (mul(d & 0x00FF_00FF) | (mul((d >> 8) & 0x00FF_00FF) << 8)).wrapping_add(src);
}

impl Canvas {
    pub fn new(w: usize, h: usize, scale: f32) -> Canvas {
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        let Some(n) = w.checked_mul(h) else {
            return Canvas { w: 0, h: 0, px: Vec::new(), scale, clip: Vec::new(), resampled: Vec::new(), frame: 0 };
        };
        Canvas { w, h, px: vec![0; n], scale, clip: Vec::new(), resampled: Vec::new(), frame: 0 }
    }

    pub fn resize(&mut self, w: usize, h: usize, scale: f32) {
        let Some(n) = w.checked_mul(h) else { return };
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        if w != self.w || h != self.h {
            self.w = w;
            self.h = h;
            if n > self.px.capacity() {
                // Grow with headroom so dragging a window larger does not reallocate on every pixel.
                let target = n.saturating_add(n / 2);
                self.px.reserve(target.saturating_sub(self.px.len()));
            }
            self.px.resize(n, 0);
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
        self.px.fill(v);
    }

    pub fn push_clip(&mut self, r: Rect) {
        let base = self.clip_rect();
        self.clip.push(base.intersect(&r));
    }

    pub fn pop_clip(&mut self) {
        self.clip.pop();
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
        let packed = pack(c, 1.0);
        let opaque = c.a >= 1.0;
        let solid = pixel(c);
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
            let line = &mut self.px[y * self.w..(y + 1) * self.w];
            let edge = |x: usize, line: &mut [u32]| {
                let px = x as f32 + 0.5;
                let mut k = coverage(px, py);
                // Soft edge where the clip cuts through a pixel.
                k *= ((px - cx0 + 0.5).clamp(0.0, 1.0)) * ((cx1 - px + 0.5).clamp(0.0, 1.0)) * ((py - cy0 + 0.5).clamp(0.0, 1.0)) * ((cy1 - py + 0.5).clamp(0.0, 1.0));
                if k > 0.0 {
                    blend(&mut line[x], pack(c, k.min(1.0)));
                }
            };
            for x in xa..ia {
                edge(x, line);
            }
            if full {
                if opaque {
                    line[ia..ib].fill(solid);
                } else {
                    for p in &mut line[ia..ib] {
                        blend(p, packed);
                    }
                }
            }
            for x in ib..xb {
                edge(x, line);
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
        let (px, py) = ((x * s) as usize, (y * s) as usize);
        let packed = pack(c, 1.0);
        for yy in py..py.saturating_add(n).min(self.h) {
            for xx in px..px.saturating_add(n).min(self.w) {
                blend(&mut self.px[yy * self.w + xx], packed);
            }
        }
    }

    pub fn fill_rect(&mut self, r: Rect, c: Color) {
        let s = self.scale;
        let (ax, ay, bx, by) = (r.x * s, r.y * s, r.right() * s, r.bottom() * s);
        let row = |py: f32| Span { from: f32::MIN, to: f32::MAX, inner: (py - 0.5 >= ay && py + 0.5 <= by).then_some((ax + 0.5, bx - 0.5, true)) };
        self.fill_rows(r, c, row, |px, py| ((px - ax + 0.5).clamp(0.0, 1.0)) * ((bx - px + 0.5).clamp(0.0, 1.0)) * ((py - ay + 0.5).clamp(0.0, 1.0)) * ((by - py + 0.5).clamp(0.0, 1.0)));
    }

    pub fn fill_round_rect(&mut self, r: Rect, radius: f32, c: Color) {
        let s = self.scale;
        let rad = (radius * s).min(r.w * s / 2.0).min(r.h * s / 2.0).max(0.0);
        let (cx, cy) = ((r.x + r.w / 2.0) * s, (r.y + r.h / 2.0) * s);
        let (hx, hy) = (r.w * s / 2.0 - rad, r.h * s / 2.0 - rad);
        let row = |py: f32| {
            let qy = (py - cy).abs() - hy;
            let half = if qy <= 0.0 { hx + rad - 0.5 } else if qy <= rad - 0.5 { hx } else { -1.0 };
            Span { from: f32::MIN, to: f32::MAX, inner: (half > 0.0).then_some((cx - half, cx + half, true)) }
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
        let mut parts = vec![
            px_rect(x0, y0, x0 + bx, y0 + by),
            px_rect(x1 - bx, y0, x1, y0 + by),
            px_rect(x0, y1 - by, x0 + bx, y1),
            px_rect(x1 - bx, y1 - by, x1, y1),
        ];
        if x1 - bx > x0 + bx {
            parts.push(px_rect(x0 + bx, y0, x1 - bx, y0 + ey));
            parts.push(px_rect(x0 + bx, y1 - ey, x1 - bx, y1));
        }
        if y1 - by > y0 + by {
            parts.push(px_rect(x0, y0 + by, x0 + ex, y1 - by));
            parts.push(px_rect(x1 - ex, y0 + by, x1, y1 - by));
        }
        for part in parts {
            if part.w > 0.0 && part.h > 0.0 {
                self.fill_rows(part, c, |_| Span::ALL, coverage);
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
            out.extend_from_slice(&self.px[y * self.w + x0..y * self.w + x1]);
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
            self.px[y * self.w + x0..y * self.w + x1].fill(0);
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
            self.px[y * self.w + x0..y * self.w + x1].copy_from_slice(&px[k * w..(k + 1) * w]);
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
            let line = &mut self.px[py * self.w..(py + 1) * self.w];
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
        for my in my0..my1 {
            let py = (y + my) as usize;
            let row = &mut self.px[py * self.w..(py + 1) * self.w];
            let src = &mask.data[my as usize * mask.w..(my as usize + 1) * mask.w];
            for mx in mx0..mx1 {
                let k = src[mx as usize];
                if k > 0 {
                    blend(&mut row[(x + mx) as usize], pack(c, k as f32 / 255.0));
                }
            }
        }
    }

    /// Draw an image (premultiplied BGRA, `iw`×`ih`) stretched into a logical rectangle.
    /// `smooth` interpolates; otherwise each source pixel becomes a sharp block (heatmaps).
    /// Copy the pixels under a logical rectangle (for caching a finished region).
    pub fn grab(&self, r: Rect) -> Grabbed {
        let Some((x0, y0, x1, y1)) = self.pixel_box(r) else { return Grabbed::default() };
        let mut px = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            px.extend_from_slice(&self.px[y * self.w + x0..y * self.w + x1]);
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
            g.px[at..at + (x1 - x0)].copy_from_slice(&self.px[y * self.w + x0..y * self.w + x1]);
        }
    }

    /// Put grabbed pixels back where they came from.
    pub fn put(&mut self, g: &Grabbed) {
        if g.w == 0 || g.h == 0 || g.x.saturating_add(g.w) > self.w || g.y.saturating_add(g.h) > self.h || g.px.len() < g.w.saturating_mul(g.h) {
            return;
        }
        for row in 0..g.h {
            let at = (g.y + row) * self.w + g.x;
            self.px[at..at + g.w].copy_from_slice(&g.px[row * g.w..(row + 1) * g.w]);
        }
    }

    pub fn draw_image(&mut self, img: &[u32], iw: usize, ih: usize, r: Rect, smooth: bool) {
        let Some(need) = iw.checked_mul(ih) else { return };
        if iw == 0 || ih == 0 || img.len() < need {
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
            // Nearest pixel: the source column of every target column is the same on each row.
            let cols: Vec<usize> = (x0..x1).map(|x| (((x as f32 + 0.5 - rx) / rw * iw as f32).max(0.0) as usize).min(iw - 1)).collect();
            for y in y0..y1 {
                let iy = (((y as f32 + 0.5 - ry) / rh * ih as f32).max(0.0) as usize).min(ih - 1);
                let src = &img[iy * iw..(iy + 1) * iw];
                let row = y * self.w;
                for (k, x) in (x0..x1).enumerate() {
                    let v = src[cols[k]];
                    let px = &mut self.px[row + x];
                    if v >> 24 == 0xFF {
                        *px = v;
                    } else {
                        let a = ((v >> 24) & 0xFF) as f32 / 255.0;
                        let (r, g, b) = (((v >> 16) & 0xFF) as f32 / 255.0, ((v >> 8) & 0xFF) as f32 / 255.0, (v & 0xFF) as f32 / 255.0);
                        blend(px, (r, g, b, a));
                    }
                }
            }
            return;
        }
        let mut key = 0xcbf2_9ce4_8422_2325u64;
        for v in img.iter().chain(&[iw as u32, ih as u32, x0 as u32, y0 as u32, x1 as u32, y1 as u32, rx.to_bits(), ry.to_bits(), rw.to_bits(), rh.to_bits()]) {
            key = (key ^ *v as u64).wrapping_mul(0x0100_0000_01b3);
        }
        let bw = x1 - x0;
        let bh = y1 - y0;
        let Some(expected_len) = bw.checked_mul(bh) else { return };
        let f = self.frame;
        let pos = match self.resampled.iter().position(|e| e.0 == key && e.1.len() == expected_len) {
            Some(p) => p,
            None => {
                let mut out = Vec::with_capacity(expected_len);
                for y in y0..y1 {
                    let fy = ((y as f32 + 0.5 - ry) / rh * ih as f32 - 0.5).clamp(0.0, ih as f32 - 1.0);
                    for x in x0..x1 {
                        let fx = ((x as f32 + 0.5 - rx) / rw * iw as f32 - 0.5).clamp(0.0, iw as f32 - 1.0);
                        let (ix, iy) = (fx as usize, fy as usize);
                        let (jx, jy) = ((ix + 1).min(iw - 1), (iy + 1).min(ih - 1));
                        let get = |xx: usize, yy: usize| img[yy * iw + xx];
                        out.push(lerp4(get(ix, iy), get(jx, iy), get(ix, jy), get(jx, jy), fx - ix as f32, fy - iy as f32));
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
        let Canvas { px, resampled, .. } = self;
        let src = &resampled[pos].1;
        if src.len() != expected_len {
            return;
        }
        for (k, y) in (y0..y1).enumerate() {
            let row = &src[k * bw..(k + 1) * bw];
            let dst = &mut px[y * w + x0..y * w + x1];
            if row.iter().all(|v| v >> 24 == 0xFF) {
                dst.copy_from_slice(row);
            } else {
                for (d, &v) in dst.iter_mut().zip(row) {
                    let a = ((v >> 24) & 0xFF) as f32 / 255.0;
                    let (r, g, b) = (((v >> 16) & 0xFF) as f32 / 255.0, ((v >> 8) & 0xFF) as f32 / 255.0, (v & 0xFF) as f32 / 255.0);
                    blend(d, (r, g, b, a));
                }
            }
        }
    }

    /// Fill a triangle given in logical units (3D views).
    pub fn fill_triangle(&mut self, p: [(f32, f32); 3], c: Color) {
        if !p.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
            return;
        }
        let s = self.scale;
        let q: Vec<(f32, f32)> = p.iter().map(|&(x, y)| (x * s, y * s)).collect();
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

fn lerp4(a: u32, b: u32, c: u32, d: u32, tx: f32, ty: f32) -> u32 {
    let ch = |v: u32, s: u32| ((v >> s) & 0xFF) as f32;
    let mut out = 0u32;
    for sh in [0u32, 8, 16, 24] {
        let top = ch(a, sh) + (ch(b, sh) - ch(a, sh)) * tx;
        let bot = ch(c, sh) + (ch(d, sh) - ch(c, sh)) * tx;
        out |= ((top + (bot - top) * ty + 0.5) as u32).min(255) << sh;
    }
    out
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
}
