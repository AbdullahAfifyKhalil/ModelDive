//! Branded launch intro: progressive SVG-stroke drawing of the ModelDive logo, typewriter
//! tagline, and an "an [Afify] application" footer styled after Al Qebabat's splash choreography.
//!
//! Zero external crates: includes a small clean-room SVG path parser + 4×4 supersampled even-odd
//! rasteriser for `assets/afify_company.svg` and arc-length progressive stroke tracing for the
//! ModelDive squircle, three isometric layers, and folded dive chevron.

use std::cell::RefCell;

use modeldive_ui::canvas::{pixel, Canvas, Color, Rect};
use modeldive_ui::{Font, Key, Ui};

use crate::lang;

const AFIFY_SVG: &str = include_str!("../../assets/afify_company.svg");
const AFIFY_VB_X: f32 = 1540.0;
const AFIFY_VB_Y: f32 = 1180.0;
const AFIFY_VB_W: f32 = 1100.0;
const AFIFY_VB_H: f32 = 350.0;

const DRAW_SECS: f32 = 2.25;
const HOLD_SECS: f32 = 0.22;
const EXIT_SECS: f32 = 0.30;
const SKIP_EXIT_SECS: f32 = 0.14;

/// State of the full-window launch intro overlay.
#[derive(Default)]
pub struct Intro {
    pub active: bool,
    started: Option<f64>,
    skip_at: Option<f64>,
    /// Optional frozen normalized progress `0.0..=1.0` for deterministic snapshots (`MODELDIVE_INTRO_AT`).
    frozen: Option<f32>,
}

thread_local! {
    static REPLAY_REQUEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ask `Studio` to replay the branded launch intro on the next frame (used by About).
pub fn request_play() {
    REPLAY_REQUEST.with(|c| c.set(true));
}

pub(crate) fn take_play() -> bool {
    REPLAY_REQUEST.with(|c| c.replace(false))
}

impl Intro {
    /// Start (or replay) the launch intro from the beginning.
    pub fn play(&mut self) {
        self.active = true;
        self.started = None;
        self.skip_at = None;
        self.frozen = None;
    }

    /// Freeze at a specific normalised progress `0.0..=1.0` (used by off-screen snapshots & tests).
    pub fn freeze_at(&mut self, progress: f32) {
        self.active = true;
        self.started = Some(0.0);
        self.skip_at = None;
        self.frozen = Some(progress.clamp(0.0, 1.0));
    }

    /// True while the intro is actively animating (false when idle or frozen for a snapshot).
    pub fn is_animating(&self) -> bool {
        self.active && self.frozen.is_none()
    }

    /// Dismiss immediately (or trigger a fast fade if playing interactively).
    pub fn dismiss(&mut self, now: f64) {
        if !self.active {
            return;
        }
        if self.frozen.is_some() {
            self.active = false;
            self.frozen = None;
            return;
        }
        if self.skip_at.is_none() {
            self.skip_at = Some(now);
        }
    }

    /// Draw the launch intro over `bounds`. Returns `true` while it is still active.
    pub fn draw(&mut self, ui: &mut Ui, bounds: Rect, allow_escape: bool) -> bool {
        if !self.active {
            return false;
        }
        let now = ui.input.time;
        let elapsed = if let Some(p) = self.frozen {
            p * DRAW_SECS
        } else {
            let t0 = *self.started.get_or_insert(now);
            (now - t0).max(0.0) as f32
        };

        // Allow skipping with click (below the macOS titlebar drag band) or Esc / Space / Enter.
        let skip_key = (allow_escape && ui.input.key(Key::Escape))
            || ui.input.key(Key::Enter)
            || ui.input.text.contains(' ');
        let skip_click = ui.input.pressed && ui.input.mouse.1 >= 52.0 && bounds.contains(ui.input.mouse.0, ui.input.mouse.1);
        if self.frozen.is_none() && self.skip_at.is_none() && (skip_key || skip_click) {
            self.skip_at = Some(now);
        }

        // Compute overall fade-out (`exit_t`: 0 = fully visible, 1 = gone).
        let exit_t = if let Some(st) = self.skip_at {
            ((now - st).max(0.0) as f32 / SKIP_EXIT_SECS).clamp(0.0, 1.0)
        } else if self.frozen.is_some() {
            0.0
        } else if elapsed >= DRAW_SECS + HOLD_SECS {
            ((elapsed - DRAW_SECS - HOLD_SECS) / EXIT_SECS).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if exit_t >= 1.0 {
            self.active = false;
            self.started = None;
            self.skip_at = None;
            return false;
        }

        if self.frozen.is_none() {
            ui.state.animating = true;
        }

        // Keep empty macOS topbar draggable even while the intro plays.
        if !ui.state.fullscreen {
            let tb = Rect::new(bounds.x, bounds.y, bounds.w, 52.0_f32.min(bounds.h));
            ui.set_titlebar(tb, &[]);
        }

        let fade_out = 1.0 - ease_in_cubic(exit_t);
        let scale_out = 1.0 - 0.015 * ease_in_cubic(exit_t);
        let t = ui.theme.clone();
        let dark = t.dark;

        // Opaque backdrop that dissolves cleanly into the live workspace during exit.
        ui.canvas.fill_rect(bounds, t.page.with_alpha(fade_out));

        // Subtle atmospheric ambient glow behind the logo lockup.
        let p = (elapsed / DRAW_SECS).clamp(0.0, 1.0);
        let glow_a = ease_out_cubic((p / 0.65).clamp(0.0, 1.0)) * fade_out;
        let cx = bounds.x + bounds.w * 0.5;
        let footer_h = if bounds.h < 560.0 { 44.0 } else { 58.0 };
        let cy = bounds.y + bounds.h * 0.455;
        let aura_r = bounds.w.min(bounds.h).clamp(320.0, 620.0) * 0.34;
        if glow_a > 0.005 {
            draw_ambient_glow(ui.canvas, cx, cy, aura_r, dark, glow_a);
        }

        // Responsive hero logo dimensions (matching Al Qebabat's balanced proportions).
        let compact = bounds.w < 640.0 || bounds.h < 540.0;
        let logo_sz = (if compact { 126.0 } else { 164.0 }) * scale_out;
        let logo_r = Rect::new(cx - logo_sz * 0.5, cy - logo_sz * 0.62, logo_sz, logo_sz);

        // 1. Progressive SVG-stroke ModelDive logo (0.00 -> 0.85 completes all strokes + fill).
        let logo_p = (p / 0.85).clamp(0.0, 1.0);
        draw_modeldive_logo_svg(ui, logo_r, logo_p, fade_out);

        // 2. Centered brand wordmark ("Model" + cyan "Dive") fading & rising cleanly.
        let brand_p = ease_out_cubic(((p - 0.10) / 0.36).clamp(0.0, 1.0));
        let word_y = logo_r.bottom() + (if compact { 18.0 } else { 24.0 }) + 8.0 * (1.0 - brand_p);
        let title_sz = (if compact { 25.0 } else { 31.0 }) * scale_out;
        let brand_a = brand_p * fade_out;
        if brand_a > 0.01 {
            let w_model = ui.text_width("Model", title_sz, Font::Bold);
            let w_dive = ui.text_width("Dive", title_sz, Font::Bold);
            let total_w = w_model + w_dive;
            let x0 = cx - total_w * 0.5;
            let dive_col = if dark { Color::rgb(0x39, 0xd9, 0xc6) } else { Color::rgb(0x16, 0x9b, 0x90) };
            ui.label(Rect::new(x0, word_y, w_model + 4.0, title_sz * 1.25), "Model", title_sz, Font::Bold, t.ink.with_alpha(brand_a));
            ui.label(Rect::new(x0 + w_model, word_y, w_dive + 4.0, title_sz * 1.25), "Dive", title_sz, Font::Bold, dive_col.with_alpha(brand_a));
        }

        // 3. Typewriter tagline beneath wordmark (0.20 -> 0.86), styled like Al Qebabat's writing.
        let sub_p = ((p - 0.18) / 0.68).clamp(0.0, 1.0);
        let sub_y = word_y + title_sz * 1.32 + 4.0;
        let sub_sz = (if compact { 13.5 } else { 15.5 }) * scale_out;
        if sub_p > 0.005 && fade_out > 0.01 {
            let full = lang::tr("Look inside every model");
            let chars: Vec<char> = full.chars().collect();
            let shown = ((chars.len() as f32 * ease_out_quad(sub_p)).round() as usize).min(chars.len());
            let visible: String = chars[..shown].iter().collect();
            let sub_col = t.ink2.with_alpha(0.88 * fade_out);
            let tw = ui.text_width(&visible, sub_sz, Font::Medium);
            let full_w = ui.text_width(&full, sub_sz, Font::Medium).max(tw);
            let tx = if ui.state.rtl { cx + full_w * 0.5 - tw } else { cx - full_w * 0.5 };
            ui.label(Rect::new(tx, sub_y, tw + 8.0, sub_sz * 1.4), &visible, sub_sz, Font::Medium, sub_col);
            // Subtle writing pen cursor while typing.
            if shown < chars.len() {
                let caret_x = if ui.state.rtl { tx - 3.0 } else { tx + tw + 2.0 };
                let accent = if dark { Color::rgb(0x39, 0xd9, 0xc6) } else { Color::rgb(0x16, 0x9b, 0x90) };
                ui.canvas.fill_round_rect(Rect::new(caret_x, sub_y + 2.0, 2.0, sub_sz * 1.05), 1.0, accent.with_alpha(0.85 * fade_out));
            }
        }

        // 4. Footer: "an  [Afify SVG wordmark]  application" — always LTR, tinted to muted ink,
        // fading & sliding gently upward just like Al Qebabat's creditRow.
        let foot_p = ease_out_cubic(((p - 0.36) / 0.58).clamp(0.0, 1.0));
        let foot_a = foot_p * fade_out;
        if foot_a > 0.01 {
            let prev_rtl = ui.state.rtl;
            ui.state.rtl = false;
            let lead = if dark {
                Color::rgb(0xe8, 0xec, 0xf4).with_alpha(0.76 * foot_a)
            } else {
                Color::rgb(0x3b, 0x42, 0x52).with_alpha(0.78 * foot_a)
            };
            let mark_h = (if compact { 24.0 } else { 30.0 }) * scale_out;
            let mark_w = mark_h * (AFIFY_VB_W / AFIFY_VB_H);
            let txt_sz = (if compact { 13.0 } else { 15.0 }) * scale_out;
            let gap = if compact { 7.0 } else { 9.0 };
            let w_an = ui.text_width("an", txt_sz, Font::Medium);
            let w_app = ui.text_width("application", txt_sz, Font::Medium);
            let row_w = w_an + gap + mark_w + gap + w_app;
            let row_x = cx - row_w * 0.5;
            let row_cy = bounds.bottom() - footer_h * 0.56 + 7.0 * (1.0 - foot_p);

            ui.label(Rect::new(row_x, row_cy - txt_sz * 0.65, w_an + 2.0, txt_sz * 1.3), "an", txt_sz, Font::Medium, lead);
            let mark_r = Rect::new(row_x + w_an + gap, row_cy - mark_h * 0.52, mark_w, mark_h);
            draw_afify_mark(ui, mark_r, lead);
            ui.label(
                Rect::new(mark_r.right() + gap, row_cy - txt_sz * 0.65, w_app + 4.0, txt_sz * 1.3),
                "application",
                txt_sz,
                Font::Medium,
                lead,
            );
            ui.state.rtl = prev_rtl;
        }

        // Subtle skip hint in bottom-right corner once the logo is halfway drawn.
        let hint_a = ease_out_cubic(((p - 0.55) / 0.30).clamp(0.0, 1.0)) * 0.45 * fade_out;
        if hint_a > 0.02 && bounds.w >= 680.0 {
            let hint = lang::tr("Press Esc to skip");
            let hw = ui.text_width(&hint, 11.0, Font::Regular);
            let hx = if ui.state.rtl { bounds.x + 18.0 } else { bounds.right() - hw - 18.0 };
            ui.label(Rect::new(hx, bounds.bottom() - 28.0, hw + 4.0, 18.0), &hint, 11.0, Font::Regular, t.muted.with_alpha(hint_a));
        }

        true
    }
}

// ---------------------------------------------------------------------------------------------
// Smooth radial ambient glow (cached, band-free)

fn draw_ambient_glow(canvas: &mut Canvas, cx: f32, cy: f32, radius: f32, dark: bool, alpha: f32) {
    if radius < 8.0 || alpha <= 0.004 {
        return;
    }
    const N: usize = 128;
    // Cached dual-lobe Gaussian glow (teal top-left + violet bottom-right) with zero concentric banding.
    thread_local! {
        static GLOW_DARK: Vec<u32> = build_glow_tex(N, true);
        static GLOW_LIGHT: Vec<u32> = build_glow_tex(N, false);
    }
    let rect = Rect::new(cx - radius, cy - radius, radius * 2.0, radius * 2.0);
    let mut draw = |src: &[u32]| {
        if (alpha - 1.0).abs() < 0.01 {
            canvas.draw_image(src, N, N, rect, true);
        } else {
            let scaled: Vec<u32> = src
                .iter()
                .map(|&px| {
                    let a = ((px >> 24) & 0xff) as f32 * alpha;
                    let r = ((px >> 16) & 0xff) as f32 * alpha;
                    let g = ((px >> 8) & 0xff) as f32 * alpha;
                    let b = (px & 0xff) as f32 * alpha;
                    ((a.round().min(255.0) as u32) << 24)
                        | ((r.round().min(255.0) as u32) << 16)
                        | ((g.round().min(255.0) as u32) << 8)
                        | (b.round().min(255.0) as u32)
                })
                .collect();
            canvas.draw_image(&scaled, N, N, rect, true);
        }
    };
    if dark {
        GLOW_DARK.with(|v| draw(v));
    } else {
        GLOW_LIGHT.with(|v| draw(v));
    }
}

fn build_glow_tex(n: usize, dark: bool) -> Vec<u32> {
    let mut out = vec![0u32; n * n];
    let peak = if dark { 0.135f32 } else { 0.095f32 };
    for py in 0..n {
        let ny = (py as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        for px in 0..n {
            let nx = (px as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let r2 = nx * nx + ny * ny;
            if r2 >= 1.0 {
                continue;
            }
            let d1 = (nx + 0.10).powi(2) + (ny + 0.12).powi(2);
            let d2 = (nx - 0.12).powi(2) + (ny - 0.12).powi(2);
            let edge = (1.0 - r2).powi(2);
            let w1 = (-d1 * 4.2).exp() * edge;
            let w2 = (-d2 * 4.5).exp() * edge * 0.85;
            let w = w1 + w2;
            if w <= 1e-4 {
                continue;
            }
            let r = (0x39 as f32 * w1 + 0x6f as f32 * w2) / w;
            let g = (0xd9 as f32 * w1 + 0x5b as f32 * w2) / w;
            let b = (0xc6 as f32 * w1 + 0xef as f32 * w2) / w;
            let a = (w * peak).clamp(0.0, 1.0);
            out[py * n + px] = pixel(Color::rgba(r.round() as u8, g.round() as u8, b.round() as u8, a));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Progressive SVG-stroke ModelDive logo

fn ease_in_quad(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t
}

fn ease_out_quad(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t) * (1.0 - t)
}

fn ease_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

fn ease_in_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * t
}

/// Sample the superellipse squircle `|2x|^5 + |2y|^5 = 1` in `[-0.5, 0.5]`.
fn squircle_points(n: usize) -> Vec<(f32, f32)> {
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let ang = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * (i as f32 / n as f32);
        let (ca, sa) = (ang.cos(), ang.sin());
        let x = 0.5 * ca.signum() * ca.abs().powf(0.4);
        let y = 0.5 * sa.signum() * sa.abs().powf(0.4);
        pts.push((x, y));
    }
    pts
}

/// Rounded isometric rhombus contour matching `icon.rs`'s exact `(bw, bh, round)` plates.
fn rounded_rhombus_points(cy: f32, bw: f32, bh: f32, round: f32) -> Vec<(f32, f32)> {
    // Vertices: Top, Right, Bottom, Left (clockwise).
    let verts = [(0.0, cy - bh), (bw, cy), (0.0, cy + bh), (-bw, cy)];
    rounded_polygon_points(&verts, round, 7)
}

/// Rounded dive chevron matching `icon.rs`'s exact 4-point paper arrow.
fn chevron_points() -> Vec<(f32, f32)> {
    let (ax, ay) = (0.0, -0.185);
    let verts = [
        (ax, ay + 0.150),
        (ax + 0.092, ay - 0.105),
        (ax, ay - 0.052),
        (ax - 0.092, ay - 0.105),
    ];
    rounded_polygon_points(&verts, 0.018, 6)
}

/// Build a smooth closed polyline around `verts` with quadratic corner fillets of radius `r`.
fn rounded_polygon_points(verts: &[(f32, f32)], r: f32, segs: usize) -> Vec<(f32, f32)> {
    let n = verts.len();
    let mut out = Vec::with_capacity(n * (segs + 2));
    for i in 0..n {
        let prev = verts[(i + n - 1) % n];
        let curr = verts[i];
        let next = verts[(i + 1) % n];
        let (dx1, dy1) = (prev.0 - curr.0, prev.1 - curr.1);
        let (dx2, dy2) = (next.0 - curr.0, next.1 - curr.1);
        let l1 = (dx1 * dx1 + dy1 * dy1).sqrt().max(1e-5);
        let l2 = (dx2 * dx2 + dy2 * dy2).sqrt().max(1e-5);
        let trim = r.min(l1 * 0.38).min(l2 * 0.38);
        let p0 = (curr.0 + dx1 / l1 * trim, curr.1 + dy1 / l1 * trim);
        let p2 = (curr.0 + dx2 / l2 * trim, curr.1 + dy2 / l2 * trim);
        for s in 0..=segs {
            let t = s as f32 / segs as f32;
            let u = 1.0 - t;
            let x = u * u * p0.0 + 2.0 * u * t * curr.0 + t * t * p2.0;
            let y = u * u * p0.1 + 2.0 * u * t * curr.1 + t * t * p2.1;
            out.push((x, y));
        }
    }
    if let Some(&first) = out.first() {
        out.push(first);
    }
    out
}

/// Draw a closed polyline progressively from `0.0` to `progress` with a soft glowing pen head.
fn stroke_progressive(
    canvas: &mut Canvas,
    pts: &[(f32, f32)],
    origin_x: f32,
    origin_y: f32,
    body: f32,
    progress: f32,
    width: f32,
    color: Color,
    tip_glow: bool,
) {
    let progress = progress.clamp(0.0, 1.0);
    if pts.len() < 2 || progress <= 0.001 || color.a <= 0.003 {
        return;
    }
    let map = |p: (f32, f32)| (origin_x + (p.0 + 0.5) * body, origin_y + (p.1 + 0.5) * body);
    let mut total = 0.0f32;
    let mut segs = Vec::with_capacity(pts.len() - 1);
    for w in pts.windows(2) {
        let a = map(w[0]);
        let b = map(w[1]);
        let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        segs.push((a, b, len));
        total += len;
    }
    if total <= 1e-4 {
        return;
    }
    let mut rem = total * progress;
    let mut tip = segs[0].0;
    for (a, b, len) in segs {
        if rem <= 0.0 {
            break;
        }
        if rem >= len {
            canvas.line(a.0, a.1, b.0, b.1, width, color);
            tip = b;
            rem -= len;
        } else {
            let f = (rem / len.max(1e-5)).clamp(0.0, 1.0);
            let c = (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f);
            canvas.line(a.0, a.1, c.0, c.1, width, color);
            tip = c;
            break;
        }
    }
    if tip_glow && progress < 0.995 {
        let tip_a = color.a * (1.0 - ((progress - 0.85) / 0.15).clamp(0.0, 1.0));
        canvas.fill_circle(tip.0, tip.1, width * 2.4, color.with_alpha(tip_a * 0.28));
        canvas.fill_circle(tip.0, tip.1, width * 1.15, Color::rgb(255, 255, 255).with_alpha(tip_a * 0.92));
    }
}

/// Build an antialiased 4×4 supersampled alpha mask for a normalized `[-0.5, 0.5]` closed polygon.
fn rasterise_norm_poly_mask(pts: &[(f32, f32)], px: usize) -> Vec<u8> {
    if pts.len() < 3 || px == 0 {
        return Vec::new();
    }
    let scale = px as f32;
    let mut edges = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        let (mut x0, mut y0) = ((a.0 + 0.5) * scale, (a.1 + 0.5) * scale);
        let (mut x1, mut y1) = ((b.0 + 0.5) * scale, (b.1 + 0.5) * scale);
        if (y1 - y0).abs() < 1e-5 {
            continue;
        }
        if y0 > y1 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
        }
        edges.push(Edge { x0, y0, x1, y1 });
    }
    rasterise_edges_mask(&edges, px, px)
}

/// Draw a cached alpha mask tinted with `color` into `r`.
fn draw_tinted_mask(canvas: &mut Canvas, mask: &[u8], w: usize, h: usize, r: Rect, color: Color) {
    if mask.is_empty() || w == 0 || h == 0 || color.a <= 0.003 {
        return;
    }
    let mut img = Vec::with_capacity(mask.len());
    for &m in mask {
        if m == 0 {
            img.push(0);
        } else {
            let a = color.a * (m as f32 / 255.0);
            img.push(pixel(Color { r: color.r, g: color.g, b: color.b, a }));
        }
    }
    canvas.draw_image(&img, w, h, r, true);
}

struct LogoMasks {
    px: usize,
    squircle: Vec<u8>,
    layers: [Vec<u8>; 3],
    chevron: Vec<u8>,
}

struct LogoPaths {
    squircle: Vec<(f32, f32)>,
    layers: [Vec<(f32, f32)>; 3],
    chevron: Vec<(f32, f32)>,
    masks: Option<LogoMasks>,
    icon_cache: Option<(Vec<u32>, usize)>,
}

impl LogoPaths {
    fn new() -> Self {
        let (bw, bh, round) = (0.315, 0.128, 0.032);
        Self {
            squircle: squircle_points(144),
            layers: [
                rounded_rhombus_points(0.205, bw, bh, round),
                rounded_rhombus_points(0.085, bw, bh, round),
                rounded_rhombus_points(-0.035, bw, bh, round),
            ],
            chevron: chevron_points(),
            masks: None,
            icon_cache: None,
        }
    }

    fn ensure_masks(&mut self, px: usize) {
        if self.masks.as_ref().is_some_and(|m| m.px == px) {
            return;
        }
        self.masks = Some(LogoMasks {
            px,
            squircle: rasterise_norm_poly_mask(&self.squircle, px),
            layers: [
                rasterise_norm_poly_mask(&self.layers[0], px),
                rasterise_norm_poly_mask(&self.layers[1], px),
                rasterise_norm_poly_mask(&self.layers[2], px),
            ],
            chevron: rasterise_norm_poly_mask(&self.chevron, px),
        });
    }
}

thread_local! {
    static LOGO_PATHS: RefCell<Option<LogoPaths>> = const { RefCell::new(None) };
}

fn draw_modeldive_logo_svg(ui: &mut Ui, r: Rect, progress: f32, alpha: f32) {
    if alpha <= 0.003 {
        return;
    }
    let body = r.w * 0.8047;
    let ox = r.x + (r.w - body) * 0.5;
    let oy = r.y + (r.h - body) * 0.5;
    let body_r = Rect::new(ox, oy, body, body);
    let stroke_w = (r.w * 0.017).clamp(1.6, 3.0);
    let px = (r.w * ui.canvas.scale).round().clamp(64.0, 512.0) as usize;
    let body_px = (body * ui.canvas.scale).round().clamp(48.0, 420.0) as usize;

    LOGO_PATHS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let lp = guard.get_or_insert_with(LogoPaths::new);
        lp.ensure_masks(body_px);

        // Once the strokes finish (`progress >= 0.72`), smoothly crossfade in the exact
        // pixel-perfect SDF-shaded `icon::render` so the resting icon matches the app icon 1:1.
        let finish_blend = ease_out_cubic(((progress - 0.68) / 0.32).clamp(0.0, 1.0));
        let vector_fade = (1.0 - finish_blend * 0.85) * alpha;

        // 1. Squircle background fill + progressive perimeter stroke.
        let sq_stroke = ease_out_quad((progress / 0.55).clamp(0.0, 1.0));
        let sq_fill = ease_in_quad(((progress - 0.12) / 0.62).clamp(0.0, 1.0));
        if sq_fill * vector_fade > 0.004 {
            if let Some(m) = lp.masks.as_ref() {
                draw_tinted_mask(ui.canvas, &m.squircle, m.px, m.px, body_r, Color::rgb(0x13, 0x19, 0x2e).with_alpha(sq_fill * vector_fade * 0.94));
            }
        }
        let rim = if ui.theme.dark { Color::rgb(0x52, 0x72, 0xb8) } else { Color::rgb(0x3a, 0x4f, 0x82) };
        stroke_progressive(ui.canvas, &lp.squircle, ox, oy, body, sq_stroke, stroke_w * 0.9, rim.with_alpha(0.85 * vector_fade), true);

        // 2. Three stacked isometric layers: bottom Violet -> middle Blue -> top Teal.
        let layer_specs = [
            (0.05f32, 0.55f32, Color::rgb(0x6f, 0x5b, 0xef)),
            (0.16, 0.68, Color::rgb(0x3f, 0x8c, 0xf5)),
            (0.27, 0.80, Color::rgb(0x39, 0xd9, 0xc6)),
        ];
        for (idx, &(start, end, col)) in layer_specs.iter().enumerate() {
            let lp_t = ((progress - start) / (end - start)).clamp(0.0, 1.0);
            if lp_t <= 0.001 {
                continue;
            }
            let fill_a = ease_in_quad(lp_t) * vector_fade;
            if fill_a > 0.004 {
                if let Some(m) = lp.masks.as_ref() {
                    draw_tinted_mask(ui.canvas, &m.layers[idx], m.px, m.px, body_r, col.with_alpha(fill_a * 0.92));
                }
            }
            stroke_progressive(
                ui.canvas,
                &lp.layers[idx],
                ox,
                oy,
                body,
                ease_out_quad(lp_t),
                stroke_w,
                col.with_alpha(vector_fade),
                true,
            );
        }

        // 3. Folded white Dive Chevron entering smoothly from slightly above.
        let chev_t = ((progress - 0.38) / 0.56).clamp(0.0, 1.0);
        if chev_t > 0.001 {
            let drop = (1.0 - ease_out_cubic(chev_t)) * body * 0.06;
            let fill_a = ease_in_quad(chev_t) * vector_fade;
            if fill_a > 0.004 {
                if let Some(m) = lp.masks.as_ref() {
                    let chev_r = Rect::new(ox, oy - drop, body, body);
                    draw_tinted_mask(ui.canvas, &m.chevron, m.px, m.px, chev_r, Color::rgb(0xf4, 0xf7, 0xfd).with_alpha(fill_a));
                }
            }
            stroke_progressive(
                ui.canvas,
                &lp.chevron,
                ox,
                oy - drop,
                body,
                ease_out_quad(chev_t),
                stroke_w * 0.95,
                Color::rgb(255, 255, 255).with_alpha(vector_fade),
                true,
            );
        }

        // 4. Crossfade the exact supersampled ModelDive icon cleanly on top as drawing completes.
        if finish_blend * alpha > 0.01 {
            if lp.icon_cache.as_ref().map(|c| c.1) != Some(px) {
                lp.icon_cache = Some((crate::icon::render(px).px, px));
            }
            if let Some((img, n)) = lp.icon_cache.as_ref() {
                let a = (finish_blend * alpha).clamp(0.0, 1.0);
                if a >= 0.995 {
                    ui.canvas.draw_image(img, *n, *n, r, true);
                } else {
                    let mut tinted = Vec::with_capacity(img.len());
                    let k = (a * 256.0).round() as u32;
                    for &w in img {
                        let pa = ((w >> 24) * k) >> 8;
                        let pr = (((w >> 16) & 255) * k) >> 8;
                        let pg = (((w >> 8) & 255) * k) >> 8;
                        let pb = ((w & 255) * k) >> 8;
                        tinted.push((pa << 24) | (pr << 16) | (pg << 8) | pb);
                    }
                    ui.canvas.draw_image(&tinted, *n, *n, r, true);
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Clean-room SVG path parser & 4×4 supersampled even-odd rasteriser for `afify_company.svg`

type SubPath = Vec<(f32, f32)>;

fn parse_afify_paths(svg: &str) -> Vec<SubPath> {
    let mut all = Vec::new();
    let mut rest = svg;
    while let Some(idx) = rest.find(" d=\"") {
        let after = &rest[idx + 4..];
        let Some(end) = after.find('"') else { break };
        parse_path_d(&after[..end], &mut all);
        rest = &after[end + 1..];
    }
    all
}

fn parse_path_d(d: &str, out: &mut Vec<SubPath>) {
    let bytes = d.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let skip_sep = |i: &mut usize| {
        while *i < len && (bytes[*i].is_ascii_whitespace() || bytes[*i] == b',') {
            *i += 1;
        }
    };
    let next_num = |i: &mut usize| -> Option<f32> {
        skip_sep(i);
        if *i >= len {
            return None;
        }
        let start = *i;
        if bytes[*i] == b'+' || bytes[*i] == b'-' {
            *i += 1;
        }
        let mut saw_digit = false;
        while *i < len && bytes[*i].is_ascii_digit() {
            saw_digit = true;
            *i += 1;
        }
        if *i < len && bytes[*i] == b'.' {
            *i += 1;
            while *i < len && bytes[*i].is_ascii_digit() {
                saw_digit = true;
                *i += 1;
            }
        }
        if !saw_digit {
            *i = start;
            return None;
        }
        if *i < len && (bytes[*i] == b'e' || bytes[*i] == b'E') {
            let e_pos = *i;
            *i += 1;
            if *i < len && (bytes[*i] == b'+' || bytes[*i] == b'-') {
                *i += 1;
            }
            let d_start = *i;
            while *i < len && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
            if *i == d_start {
                *i = e_pos;
            }
        }
        d[start..*i].parse::<f32>().ok()
    };

    let mut cmd = b' ';
    let mut cur = (0.0f32, 0.0f32);
    let mut sub_start = (0.0f32, 0.0f32);
    let mut poly: SubPath = Vec::new();
    let flush = |poly: &mut SubPath, out: &mut Vec<SubPath>| {
        if poly.len() >= 3 {
            out.push(std::mem::take(poly));
        } else {
            poly.clear();
        }
    };

    while i < len {
        skip_sep(&mut i);
        if i >= len {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
        }
        match cmd {
            b'M' | b'm' => {
                let Some(x) = next_num(&mut i) else { break };
                let Some(y) = next_num(&mut i) else { break };
                flush(&mut poly, out);
                cur = if cmd == b'm' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                sub_start = cur;
                poly.push(cur);
                cmd = if cmd == b'm' { b'l' } else { b'L' };
            }
            b'L' | b'l' => {
                let Some(x) = next_num(&mut i) else { break };
                let Some(y) = next_num(&mut i) else { break };
                cur = if cmd == b'l' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                poly.push(cur);
            }
            b'H' | b'h' => {
                let Some(x) = next_num(&mut i) else { break };
                cur.0 = if cmd == b'h' { cur.0 + x } else { x };
                poly.push(cur);
            }
            b'V' | b'v' => {
                let Some(y) = next_num(&mut i) else { break };
                cur.1 = if cmd == b'v' { cur.1 + y } else { y };
                poly.push(cur);
            }
            b'Q' | b'q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i)) else { break };
                let p1 = if cmd == b'q' { (cur.0 + x1, cur.1 + y1) } else { (x1, y1) };
                let p2 = if cmd == b'q' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                flatten_quad(cur, p1, p2, &mut poly);
                cur = p2;
            }
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) =
                    (next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i), next_num(&mut i))
                else {
                    break;
                };
                let p1 = if cmd == b'c' { (cur.0 + x1, cur.1 + y1) } else { (x1, y1) };
                let p2 = if cmd == b'c' { (cur.0 + x2, cur.1 + y2) } else { (x2, y2) };
                let p3 = if cmd == b'c' { (cur.0 + x, cur.1 + y) } else { (x, y) };
                flatten_cubic(cur, p1, p2, p3, &mut poly);
                cur = p3;
            }
            b'Z' | b'z' => {
                if poly.last().copied() != Some(sub_start) {
                    poly.push(sub_start);
                }
                flush(&mut poly, out);
                cur = sub_start;
                cmd = b' ';
            }
            _ => {
                i += 1;
            }
        }
    }
    flush(&mut poly, out);
}

fn flatten_quad(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), out: &mut SubPath) {
    let chord = ((p2.0 - p0.0).powi(2) + (p2.1 - p0.1).powi(2)).sqrt();
    let ctrl = ((p1.0 - p0.0).powi(2) + (p1.1 - p0.1).powi(2)).sqrt() + ((p2.0 - p1.0).powi(2) + (p2.1 - p1.1).powi(2)).sqrt();
    let steps = (((ctrl - chord) * 0.7).sqrt().ceil() as usize + 3).clamp(3, 14);
    for s in 1..=steps {
        let t = s as f32 / steps as f32;
        let u = 1.0 - t;
        out.push((u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0, u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1));
    }
}

fn flatten_cubic(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32), out: &mut SubPath) {
    let chord = ((p3.0 - p0.0).powi(2) + (p3.1 - p0.1).powi(2)).sqrt();
    let poly_l = ((p1.0 - p0.0).powi(2) + (p1.1 - p0.1).powi(2)).sqrt()
        + ((p2.0 - p1.0).powi(2) + (p2.1 - p1.1).powi(2)).sqrt()
        + ((p3.0 - p2.0).powi(2) + (p3.1 - p2.1).powi(2)).sqrt();
    let steps = (((poly_l - chord) * 0.7).sqrt().ceil() as usize + 4).clamp(4, 18);
    for s in 1..=steps {
        let t = s as f32 / steps as f32;
        let u = 1.0 - t;
        let x = u * u * u * p0.0 + 3.0 * u * u * t * p1.0 + 3.0 * u * t * t * p2.0 + t * t * t * p3.0;
        let y = u * u * u * p0.1 + 3.0 * u * u * t * p1.1 + 3.0 * u * t * t * p2.1 + t * t * t * p3.1;
        out.push((x, y));
    }
}

struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

/// Rasterise all `afify_company.svg` paths using even-odd fill with 4×4 supersampling into a
/// compact alpha mask (`0..=255` per pixel).
fn rasterise_afify_mask(w: usize, h: usize) -> Vec<u8> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let paths = parse_afify_paths(AFIFY_SVG);
    let sx = w as f32 / AFIFY_VB_W;
    let sy = h as f32 / AFIFY_VB_H;
    let mut edges = Vec::new();
    for sp in &paths {
        let n = sp.len();
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let a = sp[i];
            let b = sp[(i + 1) % n];
            let (mut x0, mut y0) = ((a.0 - AFIFY_VB_X) * sx, (a.1 - AFIFY_VB_Y) * sy);
            let (mut x1, mut y1) = ((b.0 - AFIFY_VB_X) * sx, (b.1 - AFIFY_VB_Y) * sy);
            if (y1 - y0).abs() < 1e-5 {
                continue;
            }
            if y0 > y1 {
                std::mem::swap(&mut x0, &mut x1);
                std::mem::swap(&mut y0, &mut y1);
            }
            edges.push(Edge { x0, y0, x1, y1 });
        }
    }
    rasterise_edges_mask(&edges, w, h)
}

/// Even-odd 4×4 supersampled scanline rasteriser producing a compact `w * h` alpha mask.
fn rasterise_edges_mask(edges: &[Edge], w: usize, h: usize) -> Vec<u8> {
    let mut mask = vec![0u8; w * h];
    let mut xs = Vec::with_capacity(64);
    let mut row_acc = vec![0u8; w];
    for py in 0..h {
        row_acc.fill(0);
        for sy_i in 0..4 {
            let y = py as f32 + (sy_i as f32 + 0.5) * 0.25;
            xs.clear();
            for e in edges {
                if y >= e.y0 && y < e.y1 {
                    let t = (y - e.y0) / (e.y1 - e.y0);
                    xs.push(e.x0 + (e.x1 - e.x0) * t);
                }
            }
            if xs.len() < 2 {
                continue;
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            for pair in xs.chunks_exact(2) {
                let x_a = pair[0].clamp(0.0, w as f32);
                let x_b = pair[1].clamp(0.0, w as f32);
                if x_b <= x_a {
                    continue;
                }
                let ix0 = (x_a.floor() as usize).min(w);
                let ix1 = (x_b.ceil() as usize).min(w);
                for (px, acc) in row_acc.iter_mut().enumerate().take(ix1).skip(ix0) {
                    let left = (px as f32).max(x_a);
                    let right = ((px + 1) as f32).min(x_b);
                    let cov = ((right - left).clamp(0.0, 1.0) * 4.0).round() as u8;
                    *acc = acc.saturating_add(cov);
                }
            }
        }
        let dst = &mut mask[py * w..(py + 1) * w];
        for (d, &a) in dst.iter_mut().zip(&row_acc) {
            *d = ((a as u16 * 255) / 16).min(255) as u8;
        }
    }
    mask
}

thread_local! {
    static AFIFY_MASK: RefCell<Option<(usize, usize, Vec<u8>)>> = const { RefCell::new(None) };
}

/// Draw the Afify Arabic calligraphy wordmark (`assets/afify_company.svg`) tinted with `color`.
pub fn draw_afify_mark(ui: &mut Ui, r: Rect, color: Color) {
    if r.w < 4.0 || r.h < 2.0 || color.a <= 0.003 {
        return;
    }
    let pw = (r.w * ui.canvas.scale).round().clamp(16.0, 512.0) as usize;
    let ph = (r.h * ui.canvas.scale).round().clamp(8.0, 256.0) as usize;
    AFIFY_MASK.with(|cell| {
        let mut guard = cell.borrow_mut();
        let needs = guard.as_ref().is_none_or(|(w, h, _)| *w != pw || *h != ph);
        if needs {
            *guard = Some((pw, ph, rasterise_afify_mask(pw, ph)));
        }
        if let Some((w, h, mask)) = guard.as_ref() {
            draw_tinted_mask(ui.canvas, mask, *w, *h, r, color);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::canvas::Canvas;
    use modeldive_ui::text::Text;
    use modeldive_ui::ui::{Input, Theme, UiState};

    #[test]
    fn afify_svg_parses_and_rasterises_cleanly() {
        let paths = parse_afify_paths(AFIFY_SVG);
        assert!(paths.len() >= 10, "expected wordmark + ornament + ribbon paths, got {}", paths.len());
        let mask = rasterise_afify_mask(160, 52);
        let lit = mask.iter().filter(|&&a| a > 20).count();
        assert!(lit > 1000 && lit < mask.len() - 500, "unexpected Afify mark coverage: {lit}/{}", mask.len());
    }

    #[test]
    fn intro_renders_every_phase_and_skips_on_escape() {
        let mut intro = Intro::default();
        let mut canvas = Canvas::new(1280, 800, 1.0);
        let mut text = Text::new();
        let mut state = UiState::default();
        let theme = Theme::dark();
        let bounds = Rect::new(0.0, 0.0, 1280.0, 800.0);

        for &prog in &[0.0f32, 0.35, 0.72, 1.0] {
            intro.freeze_at(prog);
            let input = Input { time: (prog * DRAW_SECS) as f64, ..Default::default() };
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &input, theme: &theme, state: &mut state, blocked: None };
            assert!(intro.draw(&mut ui, bounds, true));
        }

        // Interactive skip via Escape fades out cleanly.
        intro.play();
        let input0 = Input { time: 0.4, keys: vec![Key::Escape], ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &input0, theme: &theme, state: &mut state, blocked: None };
        let _ = intro.draw(&mut ui, bounds, true);
        assert!(intro.skip_at.is_some());

        let input1 = Input { time: 0.4 + SKIP_EXIT_SECS as f64 + 0.05, ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &input1, theme: &theme, state: &mut state, blocked: None };
        assert!(!intro.draw(&mut ui, bounds, true));
        assert!(!intro.active);
    }
}
