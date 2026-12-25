//! The film's stage: the backdrop, the camera, soft lights and dots, plates, and text that is
//! always kept inside the window. Drawn straight into the canvas, so it is sharp at any size.

use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{lerp, phase, Ease};
use modeldive_ui::{Font, Ui};

/// The film's own colours: the app's, a little deeper.
#[derive(Clone, Copy)]
pub struct Pal {
    pub dark: bool,
    pub top: Color,
    pub bottom: Color,
    pub ink: Color,
    pub ink2: Color,
    pub muted: Color,
    pub teal: Color,
    pub blue: Color,
    pub violet: Color,
    pub amber: Color,
    pub dust: Color,
    pub surface: Color,
    pub line: Color,
}

impl Pal {
    pub fn new(dark: bool) -> Pal {
        if dark {
            Pal {
                dark,
                top: Color::hex(0x0b111c),
                bottom: Color::hex(0x05070c),
                ink: Color::hex(0xf4f7fb),
                ink2: Color::hex(0xc3ccdb),
                muted: Color::hex(0x8d99ae),
                teal: Color::hex(0x39d9c6),
                blue: Color::hex(0x5b9bff),
                violet: Color::hex(0x9a86ff),
                amber: Color::hex(0xf2a65a),
                dust: Color::hex(0x6f87ad),
                surface: Color::hex(0x141a26),
                line: Color::hex(0x2c3648),
            }
        } else {
            Pal {
                dark,
                top: Color::hex(0xfbfcfe),
                bottom: Color::hex(0xe8eef6),
                ink: Color::hex(0x10151f),
                ink2: Color::hex(0x3b4456),
                muted: Color::hex(0x596377),
                teal: Color::hex(0x0f8f84),
                blue: Color::hex(0x2563eb),
                violet: Color::hex(0x6b52d6),
                amber: Color::hex(0xc4661a),
                dust: Color::hex(0x8393ad),
                surface: Color::hex(0xffffff),
                line: Color::hex(0xcdd6e4),
            }
        }
    }

    pub fn page(&self) -> Color {
        self.top.mix(self.bottom, 0.5)
    }
}

/// A light behind the scene: place (0 to 1 of the window), reach and colour (alpha = strength).
#[derive(Clone, Copy)]
pub struct Light {
    pub at: (f32, f32),
    pub reach: f32,
    pub color: Color,
}

struct Rows(*mut u32);
// SAFETY: each thread writes its own rows only (see `backdrop`).
unsafe impl Send for Rows {}

/// Fill the window: a gradient from top to bottom with soft lights in it. The colours are worked
/// out every 16 pixels and joined smoothly, with a little noise so the steps between shades of
/// the screen cannot be seen.
pub fn backdrop(canvas: &mut Canvas, pal: &Pal, lights: &[Light]) {
    const CELL: usize = 16;
    let (w, h) = (canvas.w, canvas.h);
    if w < 2 || h < 2 {
        return;
    }
    let (gw, gh) = (w / CELL + 2, h / CELL + 2);
    let aspect = w as f32 / h as f32;
    let mut grid = vec![[0i32; 3]; gw * gh];
    for gy in 0..gh {
        let y = (gy * CELL) as f32 / h as f32;
        let base = pal.top.mix(pal.bottom, y.min(1.0));
        for gx in 0..gw {
            let x = (gx * CELL) as f32 / w as f32;
            let mut c = [base.r, base.g, base.b];
            for l in lights {
                let (dx, dy) = ((x - l.at.0) * aspect.max(1.0), (y - l.at.1) / aspect.min(1.0));
                let k = (1.0 - (dx * dx + dy * dy) / (l.reach * l.reach)).max(0.0);
                let k = k * k * k * l.color.a;
                for (v, t) in c.iter_mut().zip([l.color.r, l.color.g, l.color.b]) {
                    *v += (t - *v) * k;
                }
            }
            grid[gy * gw + gx] = c.map(|v| (v.clamp(0.0, 1.0) * 254.0 * 65536.0) as i32);
        }
    }
    let noise = noise();
    let first = canvas.row_mut(0).as_mut_ptr();
    // SAFETY: both pointers are into the same surface; the canvas keeps its rows `stride` apart.
    let stride = unsafe { canvas.row_mut(1).as_mut_ptr().offset_from(first) } as usize;
    let paint = |rows: Rows, y0: usize, y1: usize| {
        let mut left = [[0i32; 3]; 2];
        for y in y0..y1 {
            // SAFETY: `y < h`, and rows of `w` pixels lie `stride` apart from `first`; every row
            // belongs to exactly one thread.
            let line = unsafe { std::slice::from_raw_parts_mut(rows.0.add(y * stride), w) };
            let (gy, fy) = (y / CELL, (y % CELL) as i32);
            let at = |gx: usize| {
                let (a, b) = (grid[gy * gw + gx], grid[(gy + 1) * gw + gx]);
                [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) / CELL as i32 * fy)
            };
            let grain = &noise[(y % 64) * 64..(y % 64) * 64 + 64];
            left[0] = at(0);
            for (gx, seg) in line.chunks_mut(CELL).enumerate() {
                left[1] = at(gx + 1);
                let [a, b] = left;
                let step = [0, 1, 2].map(|k| (b[k] - a[k]) / CELL as i32);
                let grain = &grain[(gx * CELL) % 64..(gx * CELL) % 64 + CELL];
                for (i, (p, n)) in seg.iter_mut().zip(grain).enumerate() {
                    let i = i as i32;
                    let r = (a[0] + step[0] * i + n) >> 16;
                    let g = (a[1] + step[1] * i + n) >> 16;
                    let b = (a[2] + step[2] * i + n) >> 16;
                    *p = 0xFF00_0000 | (r as u32) << 16 | (g as u32) << 8 | b as u32;
                }
                left[0] = left[1];
            }
        }
    };
    let threads = if w * h > 900_000 { 4 } else { 1 };
    std::thread::scope(|s| {
        for t in 1..threads {
            let rows = Rows(first);
            let paint = &paint;
            s.spawn(move || paint(rows, h * t / threads, h * (t + 1) / threads));
        }
        paint(Rows(first), 0, h / threads);
    });
}

fn noise() -> &'static [i32] {
    static N: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();
    N.get_or_init(|| {
        let mut x = 0x2545_F491u32;
        (0..64 * 64)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x & 0xFFFF) as i32
            })
            .collect()
    })
}

/// A soft round light: place, radius, `hard` (1 fades all the way from its middle, larger values
/// give a firmer edge) and colour.
#[derive(Clone, Copy)]
pub struct Glow {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub hard: f32,
    pub color: Color,
}

/// One soft light. On a dark backdrop it adds light; on a light one it tints.
pub fn spark(canvas: &mut Canvas, dark: bool, x: f32, y: f32, radius: f32, hard: f32, color: Color) {
    let (w, h, scale) = (canvas.w, canvas.h, canvas.scale);
    glow_rows(&mut |y| canvas.row_mut(y).as_mut_ptr(), (w, 0, h), scale, dark, &Glow { x, y, radius, hard, color });
}

/// Many lights at once, in order, shared between threads by bands of the window.
pub fn sparks(canvas: &mut Canvas, dark: bool, list: &[Glow]) {
    let (w, h, scale) = (canvas.w, canvas.h, canvas.scale);
    if h < 2 || w * h < 900_000 {
        for g in list {
            spark(canvas, dark, g.x, g.y, g.radius, g.hard, g.color);
        }
        return;
    }
    let first = canvas.row_mut(0).as_mut_ptr();
    // SAFETY: both pointers are into the same surface; the canvas keeps its rows `stride` apart.
    let stride = unsafe { canvas.row_mut(1).as_mut_ptr().offset_from(first) } as usize;
    // Bands are thin and taken in turn, so that every thread has a part of the busy middle.
    const BAND: usize = 48;
    const THREADS: usize = 4;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = |rows: Rows| loop {
        let y0 = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) * BAND;
        if y0 >= h {
            return;
        }
        let y1 = (y0 + BAND).min(h);
        for g in list {
            // SAFETY: rows of `w` pixels lie `stride` apart from `first`, and `glow_rows` only asks
            // for rows from `y0` to `y1`, a band that belongs to this thread alone.
            glow_rows(&mut |y| unsafe { rows.0.add(y * stride) }, (w, y0, y1), scale, dark, g);
        }
    };
    std::thread::scope(|s| {
        for _ in 1..THREADS {
            let rows = Rows(first);
            let work = &work;
            s.spawn(move || work(rows));
        }
        work(Rows(first));
    });
}

/// Draw a light into the rows `y_from..y_to` of a surface `w` pixels wide.
fn glow_rows(row_at: &mut dyn FnMut(usize) -> *mut u32, (w, y_from, y_to): (usize, usize, usize), s: f32, dark: bool, g: &Glow) {
    let c = g.color;
    let (cx, cy, r) = (g.x * s, g.y * s, (g.radius * s).max(0.8));
    if !(cx.is_finite() && cy.is_finite() && r.is_finite()) || c.a <= 0.004 {
        return;
    }
    let (x0, x1) = (((cx - r).floor().max(0.0) as usize).min(w), ((cx + r).ceil().max(0.0) as usize).min(w));
    let (y0, y1) = (((cy - r).floor().max(0.0) as usize).clamp(y_from, y_to), ((cy + r).ceil().max(0.0) as usize).clamp(y_from, y_to));
    if x0 >= x1 {
        return;
    }
    let inv = 1.0 / (r * r);
    let col = [c.r, c.g, c.b].map(|v| (v.clamp(0.0, 1.0) * 255.0) as u32);
    let top = c.a.clamp(0.0, 1.0) * 256.0;
    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        let rest = 1.0 - dy * dy * inv;
        if rest <= 0.0 {
            continue;
        }
        let half = (rest.sqrt() * r).ceil();
        let (a, b) = ((((cx - half).floor().max(0.0)) as usize).max(x0), ((cx + half).ceil().max(0.0) as usize).min(x1));
        if a >= b {
            continue;
        }
        // SAFETY: the caller gives the start of a row of `w` pixels, and `a..b` is inside it.
        let row = unsafe { std::slice::from_raw_parts_mut(row_at(py).add(a), b - a) };
        for (i, p) in row.iter_mut().enumerate() {
            let dx = (a + i) as f32 + 0.5 - cx;
            let k = ((rest - dx * dx * inv) * g.hard).clamp(0.0, 1.0);
            let k = (k * k * top) as u32;
            let d = *p;
            let (dr, dg, db) = ((d >> 16) & 255, (d >> 8) & 255, d & 255);
            let (r, g, b) = if dark {
                ((dr + ((col[0] * k) >> 8)).min(255), (dg + ((col[1] * k) >> 8)).min(255), (db + ((col[2] * k) >> 8)).min(255))
            } else {
                let u = 256 - k;
                ((dr * u + col[0] * k) >> 8, (dg * u + col[1] * k) >> 8, (db * u + col[2] * k) >> 8)
            };
            *p = 0xFF00_0000 | r << 16 | g << 8 | b;
        }
    }
}

/// A flat four-sided plate (its corners in order), without smoothed edges: draw its outline too.
pub fn plate(canvas: &mut Canvas, q: [(f32, f32); 4], c: Color) {
    let s = canvas.scale;
    if c.a <= 0.004 || q.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
        return;
    }
    let q = q.map(|p| (p.0 * s, p.1 * s));
    let y0 = q.iter().fold(f32::MAX, |a, p| a.min(p.1)).max(0.0).ceil() as usize;
    let y1 = (q.iter().fold(f32::MIN, |a, p| a.max(p.1)).max(0.0).ceil() as usize).min(canvas.h);
    let k = (c.a.clamp(0.0, 1.0) * 256.0) as u32;
    let u = 256 - k;
    let add = [c.r, c.g, c.b].map(|v| (v.clamp(0.0, 1.0) * 255.0) as u32 * k);
    if y0 >= y1 || canvas.h < 2 {
        return;
    }
    let w = canvas.w;
    let first = canvas.row_mut(0).as_mut_ptr();
    // SAFETY: both pointers are into the same surface; the canvas keeps its rows `stride` apart.
    let stride = unsafe { canvas.row_mut(1).as_mut_ptr().offset_from(first) } as usize;
    let work = |rows: Rows, from: usize, to: usize| {
        for y in from..to {
            let py = y as f32 + 0.5;
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for i in 0..4 {
                let (a, b) = (q[i], q[(i + 1) % 4]);
                if (a.1 <= py) != (b.1 <= py) {
                    let x = a.0 + (b.0 - a.0) * (py - a.1) / (b.1 - a.1);
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
            let (a, b) = ((lo.max(0.0) as usize).min(w), (hi.max(0.0) as usize).min(w));
            if a >= b {
                continue;
            }
            // SAFETY: `y` is a row of the surface that belongs to this thread alone, `a..b` is inside it.
            for p in unsafe { std::slice::from_raw_parts_mut(rows.0.add(y * stride + a), b - a) } {
                let d = *p;
                let r = (((d >> 16) & 255) * u + add[0]) >> 8;
                let g = (((d >> 8) & 255) * u + add[1]) >> 8;
                let b = ((d & 255) * u + add[2]) >> 8;
                *p = 0xFF00_0000 | r << 16 | g << 8 | b;
            }
        }
    };
    let wide = q.iter().fold(f32::MIN, |a, p| a.max(p.0)).min(w as f32) - q.iter().fold(f32::MAX, |a, p| a.min(p.0)).max(0.0);
    let rows = y1 - y0;
    let threads = if wide * rows as f32 > 500_000.0 { 4 } else { 1 };
    std::thread::scope(|s| {
        for t in 1..threads {
            let (part, work) = (Rows(first), &work);
            s.spawn(move || work(part, y0 + rows * t / threads, y0 + rows * (t + 1) / threads));
        }
        work(Rows(first), y0, y0 + rows / threads);
    });
}

/// Where the camera is: it turns around `target` at a distance.
#[derive(Clone, Copy, Debug)]
pub struct Cam {
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub target: [f32; 3],
}

impl Cam {
    pub const fn new(yaw: f32, pitch: f32, dist: f32) -> Cam {
        Cam { yaw, pitch, dist, target: [0.0; 3] }
    }
    pub const fn to(mut self, target: [f32; 3]) -> Cam {
        self.target = target;
        self
    }
    pub fn mix(self, o: Cam, k: f32) -> Cam {
        Cam {
            yaw: lerp(self.yaw, o.yaw, k),
            pitch: lerp(self.pitch, o.pitch, k),
            dist: lerp(self.dist, o.dist, k),
            target: [0, 1, 2].map(|i| lerp(self.target[i], o.target[i], k)),
        }
    }
}

/// A camera set up for a part of the window.
#[derive(Clone, Copy)]
pub struct View {
    sin_yaw: f32,
    cos_yaw: f32,
    sin_pitch: f32,
    cos_pitch: f32,
    dist: f32,
    target: [f32; 3],
    pub center: (f32, f32),
    /// Points on screen for one unit at the distance of 3.
    pub unit: f32,
}

/// A point on screen: x, y, how large things are there (1 at the distance of 3), and its depth.
#[derive(Clone, Copy)]
pub struct Spot {
    pub x: f32,
    pub y: f32,
    pub k: f32,
    pub z: f32,
}

impl View {
    pub fn new(cam: Cam, stage: Rect) -> View {
        // One unit is half the stage's height, or less when it is narrow.
        let unit = (stage.h * 0.5).min(stage.w * 0.5 / 1.42);
        View {
            sin_yaw: cam.yaw.sin(),
            cos_yaw: cam.yaw.cos(),
            sin_pitch: cam.pitch.sin(),
            cos_pitch: cam.pitch.cos(),
            dist: cam.dist,
            target: cam.target,
            center: (stage.x + stage.w * 0.5, stage.y + stage.h * 0.5),
            unit,
        }
    }

    /// None when the point is behind the camera or too close to it.
    pub fn at(&self, p: [f32; 3]) -> Option<Spot> {
        let [x, y, z] = [p[0] - self.target[0], p[1] - self.target[1], p[2] - self.target[2]];
        let (x, z) = (x * self.cos_yaw + z * self.sin_yaw, z * self.cos_yaw - x * self.sin_yaw);
        let (y, z) = (y * self.cos_pitch - z * self.sin_pitch, z * self.cos_pitch + y * self.sin_pitch);
        let depth = z + self.dist;
        if depth < 0.12 {
            return None;
        }
        let k = 3.0 / depth;
        Some(Spot { x: self.center.0 + x * self.unit * k, y: self.center.1 + y * self.unit * k, k, z: depth })
    }
}

/// How visible something is that comes at `a` and goes at `b` (seconds), with fades.
pub fn shown(t: f32, a: f32, b: f32, fade: f32) -> f32 {
    phase(t, a, fade, Ease::OutCubic) * (1.0 - phase(t, b - fade * 0.7, fade * 0.7, Ease::InQuad))
}

pub fn smooth(t: f32, a: f32, d: f32) -> f32 {
    phase(t, a, d, Ease::InOutCubic)
}

/// Every piece of text on screen in this frame, so a test can see that none overlap or are cut.
#[derive(Default)]
pub struct Words {
    pub placed: Vec<(Rect, String)>,
}

/// Where text stands in its place.
#[derive(Clone, Copy, PartialEq)]
pub enum Stand {
    Left,
    Middle,
}

impl Words {
    fn note(&mut self, r: Rect, s: &str, alpha: f32) {
        if alpha > 0.3 {
            self.placed.push((r, s.to_string()));
        }
    }

    /// One line, made smaller when it would not fit `r`. Returns the space it took.
    #[allow(clippy::too_many_arguments)]
    pub fn line(&mut self, ui: &mut Ui, r: Rect, s: &str, size: f32, font: Font, c: Color, stand: Stand) -> Rect {
        let mut size = size;
        let mut w = ui.text_width(s, size, font);
        while w > r.w && size > 8.0 {
            size = (size * (r.w / w).max(0.9)).floor().max(8.0).min(size - 0.5);
            w = ui.text_width(s, size, font);
        }
        let x = match stand {
            Stand::Left => r.x,
            Stand::Middle => r.x + (r.w - w) * 0.5,
        };
        let took = Rect::new(x, r.y + (r.h - size * 1.2) * 0.5, w, size * 1.2);
        if c.a > 0.01 {
            // Room for slanted ends; the place itself is what must stay clear.
            let around = Rect::new(took.x - 2.0, r.y, took.w + 4.0, r.h);
            ui.label_center(around, s, size, font, c);
            self.note(took, s, c.a);
        }
        took
    }

    /// A headline that rises into place word by word, in the middle of `r`.
    pub fn headline(&mut self, ui: &mut Ui, r: Rect, s: &str, size: f32, c: Color, t: f32, alpha: f32) {
        if alpha <= 0.01 {
            return;
        }
        let font = Font::Bold;
        let mut size = size;
        while ui.text_width(s, size, font) > r.w && size > 14.0 {
            size -= 1.0;
        }
        let words: Vec<&str> = s.split_whitespace().collect();
        let total = ui.text_width(s, size, font);
        let space = if words.len() > 1 {
            let bare: f32 = words.iter().map(|w| ui.text_width(w, size, font)).sum();
            (total - bare) / (words.len() - 1) as f32
        } else {
            0.0
        };
        // By its own letters: a line that is not translated yet still reads the right way.
        let rtl = ui.state.rtl && s.chars().any(|c| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFEFC));
        let mut x = if rtl { r.x + (r.w + total) * 0.5 } else { r.x + (r.w - total) * 0.5 };
        for (i, w) in words.iter().enumerate() {
            let ww = ui.text_width(w, size, font);
            let k = phase(t, i as f32 * 0.09, 0.7, Ease::OutCubic);
            if rtl {
                x -= ww;
            }
            if k > 0.01 {
                let y = r.y + (1.0 - k) * size * 0.5;
                ui.label_center(Rect::new(x - 3.0, y, ww + 6.0, r.h), w, size, font, c.with_alpha(k * alpha));
            }
            if rtl {
                x -= space;
            } else {
                x += ww + space;
            }
        }
        self.note(Rect::new(r.x + (r.w - total) * 0.5, r.y + (r.h - size * 1.2) * 0.5, total, size * 1.2), s, alpha * phase(t, 0.0, 0.5, Ease::Linear));
    }

    /// The caption: up to three lines above `bottom`, on a soft plate so it reads over anything.
    pub fn caption(&mut self, ui: &mut Ui, pal: &Pal, stage: Rect, bottom: f32, s: &str, size: f32, alpha: f32) {
        if alpha <= 0.01 {
            return;
        }
        let w = (stage.w - 56.0).min(size * 40.0);
        let mut size = size;
        let mut lines = ui.text.wrap(s, w, size, Font::Medium, ui.canvas.scale);
        while lines.len() > 2 && size > 13.0 {
            size -= 1.0;
            lines = ui.text.wrap(s, w, size, Font::Medium, ui.canvas.scale);
        }
        // Two lines of about the same length, never one word alone.
        if lines.len() == 2 {
            let mut narrow = w;
            while narrow > w * 0.5 {
                narrow -= size;
                let tried = ui.text.wrap(s, narrow, size, Font::Medium, ui.canvas.scale);
                if tried.len() > 2 {
                    break;
                }
                lines = tried;
            }
        }
        let lh = size * 1.42;
        let wide = lines.iter().map(|l| ui.text_width(l, size, Font::Medium)).fold(0.0, f32::max);
        let h = lh * lines.len() as f32;
        let r = Rect::new(stage.x + (stage.w - wide) * 0.5 - 16.0, bottom - h - 12.0, wide + 32.0, h + 12.0);
        ui.canvas.fill_round_rect(r, 12.0, pal.page().with_alpha(0.62 * alpha));
        for (i, l) in lines.iter().enumerate() {
            let lr = Rect::new(r.x + 8.0, r.y + 6.0 + i as f32 * lh, r.w - 16.0, lh);
            ui.label_center(lr, l, size, Font::Medium, pal.ink2.with_alpha(alpha));
        }
        self.note(Rect::new(r.x + 16.0, r.y + 6.0, wide, h), s, alpha);
    }
}
