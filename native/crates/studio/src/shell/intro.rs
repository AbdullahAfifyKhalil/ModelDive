//! Branded launch intro: piece-by-piece assembly of the actual SDF-shaded ModelDive app logo
//! (dark navy squircle, three isometric layers, and two-facet white Dive Arrow), typewriter
//! tagline, and an "an [Afify] application" calligraphy footer.
//!
//! Zero external crates: uses `crate::icon::render_parts` for the exact 5-part ModelDive icon
//! and a small clean-room SVG path parser + 4×4 supersampled even-odd rasteriser for
//! `assets/afify_company.svg`.

use std::cell::RefCell;
use std::sync::{OnceLock, atomic::{AtomicBool, Ordering}};

use modeldive_ui::canvas::{Canvas, Color, Mask, Rect};
use modeldive_ui::{Font, Key, Ui};

use crate::icon::IconParts;
use crate::lang;

static PREWARM_STARTED: AtomicBool = AtomicBool::new(false);
static PREWARM_PARTS_328: OnceLock<IconParts> = OnceLock::new();
static PREWARM_AFIFY_189_60: OnceLock<Mask> = OnceLock::new();

/// Pre-rasterise the launch intro's 5-part SDF icon and Afify calligraphy SVG mask on a
/// background thread during startup so the intro plays at a locked 120 Hz (< 0.7 ms/frame)
/// with zero mid-animation spikes.
pub(crate) fn prewarm() {
    if PREWARM_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new().name("intro-prewarm".into()).spawn(|| {
        let _ = PREWARM_PARTS_328.set(crate::icon::render_parts(328));
        let _ = PREWARM_AFIFY_189_60.set(Mask { w: 189, h: 60, data: rasterise_afify_mask(189, 60) });
    });
}

const AFIFY_SVG: &str = include_str!("../../assets/afify_company.svg");
const AFIFY_VB_X: f32 = 1540.0;
const AFIFY_VB_Y: f32 = 1180.0;
const AFIFY_VB_W: f32 = 1100.0;
const AFIFY_VB_H: f32 = 350.0;

const DRAW_SECS: f32 = 1.75;
const HOLD_SECS: f32 = 0.28;
const EXIT_SECS: f32 = 0.26;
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
        prewarm();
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

    /// True while the intro's opaque backdrop covers the entire window (so the workspace behind it
    /// does not need to be painted until the dissolve fade-out begins).
    pub fn is_opaque(&self, now: f64) -> bool {
        if !self.active || self.skip_at.is_some() {
            return false;
        }
        if self.frozen.is_some() {
            return true;
        }
        match self.started {
            None => true,
            Some(t0) => ((now - t0).max(0.0) as f32) < DRAW_SECS + HOLD_SECS,
        }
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
        self.draw_inner(ui, bounds, allow_escape, true)
    }

    /// Draw the launch intro onto a canvas already cleared to `theme.page` (skips the redundant
    /// full-screen opaque backdrop fill during the opaque intro phase).
    pub fn draw_on_page(&mut self, ui: &mut Ui, bounds: Rect, allow_escape: bool) -> bool {
        self.draw_inner(ui, bounds, allow_escape, false)
    }

    fn draw_inner(&mut self, ui: &mut Ui, bounds: Rect, allow_escape: bool, paint_backdrop: bool) -> bool {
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

        // Allow skipping with Esc immediately, or with click/Enter/Space once the intro has been
        // visible for 0.22 s (prevents the click that triggered "Replay intro" or a Finder launch
        // double-click from cancelling the intro on its very first frame).
        let skip_esc = allow_escape && ui.input.key(Key::Escape);
        let skip_after_start = elapsed >= 0.22
            && (ui.input.key(Key::Enter)
                || ui.input.text.contains(' ')
                || (ui.input.pressed && ui.input.mouse.1 >= 52.0 && bounds.contains(ui.input.mouse.0, ui.input.mouse.1)));
        if self.frozen.is_none() && self.skip_at.is_none() && (skip_esc || skip_after_start) {
            self.skip_at = Some(now);
        }

        // Compute overall fade-out (`exit_t`: 0 = fully visible, 1 = gone).
        let reduced = ui.state.reduced_motion && self.frozen.is_none();
        let (hold_until, exit_dur) = if reduced { (0.45f32, 0.12f32) } else { (DRAW_SECS + HOLD_SECS, EXIT_SECS) };
        let exit_t = if let Some(st) = self.skip_at {
            ((now - st).max(0.0) as f32 / SKIP_EXIT_SECS).clamp(0.0, 1.0)
        } else if self.frozen.is_some() {
            0.0
        } else if elapsed >= hold_until {
            ((elapsed - hold_until) / exit_dur).clamp(0.0, 1.0)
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
            if reduced && exit_t == 0.0 && self.skip_at.is_none() {
                ui.wake_in(((hold_until - elapsed).max(0.04)) as f64);
            } else {
                ui.state.animating = true;
            }
        }

        // Keep empty macOS topbar draggable even while the intro plays.
        if !ui.state.fullscreen {
            let tb = Rect::new(bounds.x, bounds.y, bounds.w, 52.0_f32.min(bounds.h));
            ui.set_titlebar(tb, &[]);
        }

        let fade_out = 1.0 - ease_in_cubic(exit_t);
        let scale_out = if reduced { 1.0 } else { 1.0 - 0.015 * ease_in_cubic(exit_t) };
        let t = ui.theme.clone();
        let dark = t.dark;

        // Opaque backdrop that dissolves cleanly into the live workspace during exit.
        if paint_backdrop || fade_out < 0.999 {
            ui.canvas.fill_rect(bounds, t.page.with_alpha(fade_out));
        }

        // Clean hero layout on `theme.page` — keep raster & font sizes steady during fade-out so
        // caches never thrash on `scale_out`; only the destination `logo_r` scales slightly.
        let p = if reduced { 1.0 } else { (elapsed / DRAW_SECS).clamp(0.0, 1.0) };
        let cx = bounds.x + bounds.w * 0.5;
        let footer_h = if bounds.h < 560.0 { 44.0 } else { 58.0 };
        let cy = bounds.y + bounds.h * 0.455;
        let compact = bounds.w < 640.0 || bounds.h < 540.0;
        let base_logo_sz = if compact { 126.0 } else { 164.0 };
        let logo_sz = base_logo_sz * scale_out;
        let logo_r = Rect::new(cx - logo_sz * 0.5, cy - logo_sz * 0.62, logo_sz, logo_sz);

        // 1. Actual ModelDive app logo assembling piece by piece (body -> 3 layers -> dive arrow).
        draw_modeldive_logo(ui, logo_r, base_logo_sz, p, fade_out);

        // 2. Centered brand wordmark ("Model" + cyan "Dive") — always LTR even in RTL locales.
        let brand_p = ease_out_cubic(((p - 0.10) / 0.36).clamp(0.0, 1.0));
        let word_y = logo_r.bottom() + (if compact { 18.0 } else { 24.0 }) + 8.0 * (1.0 - brand_p);
        let title_sz = if compact { 25.0 } else { 31.0 };
        let brand_a = brand_p * fade_out;
        if brand_a > 0.01 {
            let prev_rtl = ui.state.rtl;
            ui.state.rtl = false;
            let w_model = ui.text_width("Model", title_sz, Font::Bold);
            let w_dive = ui.text_width("Dive", title_sz, Font::Bold);
            let total_w = w_model + w_dive;
            let x0 = cx - total_w * 0.5;
            let dive_col = if dark { Color::rgb(0x39, 0xd9, 0xc6) } else { Color::rgb(0x16, 0x9b, 0x90) };
            ui.label(Rect::new(x0, word_y, w_model + 4.0, title_sz * 1.25), "Model", title_sz, Font::Bold, t.ink.with_alpha(brand_a));
            ui.label(Rect::new(x0 + w_model, word_y, w_dive + 4.0, title_sz * 1.25), "Dive", title_sz, Font::Bold, dive_col.with_alpha(brand_a));
            ui.state.rtl = prev_rtl;
        }

        // 3. Typewriter tagline beneath wordmark (0.18 -> 0.86).
        let sub_p = ((p - 0.18) / 0.68).clamp(0.0, 1.0);
        let sub_y = word_y + title_sz * 1.32 + 4.0;
        let sub_sz = if compact { 13.5 } else { 15.5 };
        if sub_p > 0.005 && fade_out > 0.01 {
            let full = lang::tr_s("Look inside every model");
            let total_chars = full.chars().count();
            let shown = ((total_chars as f32 * ease_out_quad(sub_p)).round() as usize).min(total_chars);
            let cut = full.char_indices().nth(shown).map_or(full.len(), |(i, _)| i);
            let visible = &full[..cut];
            let sub_col = t.ink2.with_alpha(0.88 * fade_out);
            let tw = ui.text_width(visible, sub_sz, Font::Medium);
            let full_w = ui.text_width(full, sub_sz, Font::Medium).max(tw);
            let tx = if ui.state.rtl { cx + full_w * 0.5 - tw } else { cx - full_w * 0.5 };
            ui.label(Rect::new(tx, sub_y, tw + 8.0, sub_sz * 1.4), visible, sub_sz, Font::Medium, sub_col);
            // Subtle writing pen cursor while typing.
            if shown < total_chars {
                let caret_x = if ui.state.rtl { tx - 3.0 } else { tx + tw + 2.0 };
                let accent = if dark { Color::rgb(0x39, 0xd9, 0xc6) } else { Color::rgb(0x16, 0x9b, 0x90) };
                ui.canvas.fill_round_rect(Rect::new(caret_x, sub_y + 2.0, 2.0, sub_sz * 1.05), 1.0, accent.with_alpha(0.85 * fade_out));
            }
        }

        // 4. Footer: "an  [Afify SVG wordmark]  application" — always LTR, steady raster size.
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
            let mark_h = if compact { 24.0 } else { 30.0 };
            let mark_w = mark_h * (AFIFY_VB_W / AFIFY_VB_H);
            let txt_sz = if compact { 13.0 } else { 15.0 };
            let gap = if compact { 7.0 } else { 9.0 };
            let w_an = ui.text_width("an", txt_sz, Font::Medium);
            let w_app = ui.text_width("application", txt_sz, Font::Medium);
            let row_w = w_an + gap + mark_w + gap + w_app;
            let row_x = cx - row_w * 0.5;
            let row_cy = bounds.bottom() - footer_h * 0.56 + 7.0 * (1.0 - foot_p);

            ui.label(Rect::new(row_x, row_cy - txt_sz * 0.65, w_an + 2.0, txt_sz * 1.3), "an", txt_sz, Font::Medium, lead);
            let mark_r = Rect::new(row_x + w_an + gap, row_cy - mark_h * 0.52, mark_w, mark_h);
            // Smooth right-to-left calligraphy stroke reveal matching the Arabic wordmark flow.
            let reveal_p = ease_out_cubic(((p - 0.42) / 0.46).clamp(0.0, 1.0));
            if reveal_p >= 0.995 {
                draw_afify_mark(ui, mark_r, lead);
            } else if reveal_p > 0.01 {
                let vis_w = mark_r.w * reveal_p;
                let clip = Rect::new(mark_r.right() - vis_w, mark_r.y - 2.0, vis_w + 1.0, mark_r.h + 4.0);
                ui.canvas.push_clip(clip);
                draw_afify_mark(ui, mark_r, lead);
                ui.canvas.pop_clip();
                let pen_x = mark_r.right() - vis_w;
                let glow = if dark { Color::rgb(0x39, 0xd9, 0xc6) } else { Color::rgb(0x16, 0x9b, 0x90) };
                ui.canvas.fill_round_rect(
                    Rect::new(pen_x - 1.0, mark_r.y + 3.0, 2.0, (mark_r.h - 6.0).max(4.0)),
                    1.0,
                    glow.with_alpha((1.0 - reveal_p) * 0.72 * fade_out),
                );
            }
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
            let hint = lang::tr_s("Press Esc to skip");
            let hw = ui.text_width(hint, 11.0, Font::Regular);
            let hx = if ui.state.rtl { bounds.x + 18.0 } else { bounds.right() - hw - 18.0 };
            ui.label(Rect::new(hx, bounds.bottom() - 28.0, hw + 4.0, 18.0), hint, 11.0, Font::Regular, t.muted.with_alpha(hint_a));
        }

        true
    }
}

// ---------------------------------------------------------------------------------------------
// Easing helpers & piece-by-piece assembly of the actual ModelDive app logo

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

thread_local! {
    static ICON_PARTS_CACHE: RefCell<Option<IconParts>> = const { RefCell::new(None) };
}

/// Map normalized ModelDive icon coordinates `[-0.5, 0.5]` onto the exact screen pixel location
/// produced by `crate::icon::render_parts` (where `body = size * 0.8047`).
#[inline]
fn icon_pt(r: Rect, nx: f32, ny: f32) -> (f32, f32) {
    (r.x + r.w * (0.5 + nx * 0.8047), r.y + r.h * (0.5 + ny * 0.8047))
}

/// Trace a polyline progressively from `0.0..=1.0` of its total arc length, painting a subtle glow,
/// a crisp core stroke, and a luminous leading pen tip while drawing.
fn draw_progressive_stroke(
    canvas: &mut Canvas,
    pts: &[(f32, f32)],
    progress: f32,
    width: f32,
    stroke: Color,
    tip: Color,
) {
    let prog = progress.clamp(0.0, 1.0);
    if pts.len() < 2 || prog <= 0.001 || stroke.a <= 0.003 {
        return;
    }
    let mut total = 0.0f32;
    for pair in pts.windows(2) {
        total += (pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1);
    }
    if total <= 1e-4 {
        return;
    }
    let target = total * prog;
    let mut acc = 0.0f32;
    let mut head = pts[0];
    let glow_col = stroke.with_alpha(stroke.a * 0.28);
    for pair in pts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let seg = (b.0 - a.0).hypot(b.1 - a.1);
        if seg <= 1e-5 {
            continue;
        }
        if acc + seg <= target {
            canvas.line(a.0, a.1, b.0, b.1, width * 2.4, glow_col);
            canvas.line(a.0, a.1, b.0, b.1, width, stroke);
            acc += seg;
            head = b;
        } else {
            let frac = ((target - acc) / seg).clamp(0.0, 1.0);
            let end = (a.0 + (b.0 - a.0) * frac, a.1 + (b.1 - a.1) * frac);
            canvas.line(a.0, a.1, end.0, end.1, width * 2.4, glow_col);
            canvas.line(a.0, a.1, end.0, end.1, width, stroke);
            head = end;
            break;
        }
    }
    if prog > 0.02 && prog < 0.985 {
        let tip_a = (1.0 - ((prog - 0.85) / 0.135).clamp(0.0, 1.0)) * tip.a;
        canvas.fill_circle(head.0, head.1, width * 2.2, tip.with_alpha(tip_a * 0.32));
        canvas.fill_circle(head.0, head.1, width * 1.15, tip.with_alpha(tip_a));
    }
}

/// Build the closed superellipse perimeter (`|2x|^5 + |2y|^5 = 1`) matching `icon.rs`, starting at
/// top-center and sweeping clockwise.
fn squircle_polyline(r: Rect) -> Vec<(f32, f32)> {
    const N: usize = 96;
    let mut pts = Vec::with_capacity(N + 1);
    for i in 0..=N {
        let theta = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * (i as f32 / N as f32);
        let (s, c) = theta.sin_cos();
        let nx = 0.5 * c.signum() * c.abs().powf(0.4);
        let ny = 0.5 * s.signum() * s.abs().powf(0.4);
        pts.push(icon_pt(r, nx, ny));
    }
    pts
}

/// Build a smoothly filleted isometric rhombus contour matching the plates in `icon.rs`.
fn rhombus_polyline(r: Rect, cy: f32) -> Vec<(f32, f32)> {
    let bw = 0.315f32;
    let bh = 0.128f32;
    let verts = [
        (0.0, cy - bh), // top
        (bw, cy),       // right
        (0.0, cy + bh), // bottom
        (-bw, cy),      // left
    ];
    let trim = 0.14f32;
    let mut pts = Vec::with_capacity(32);
    for i in 0..4 {
        let prev = verts[(i + 3) % 4];
        let curr = verts[i];
        let next = verts[(i + 1) % 4];
        let a = (curr.0 + (prev.0 - curr.0) * trim, curr.1 + (prev.1 - curr.1) * trim);
        let b = (curr.0 + (next.0 - curr.0) * trim, curr.1 + (next.1 - curr.1) * trim);
        for s in 0..=5 {
            let t = s as f32 / 5.0;
            let u = 1.0 - t;
            let nx = u * u * a.0 + 2.0 * u * t * curr.0 + t * t * b.0;
            let ny = u * u * a.1 + 2.0 * u * t * curr.1 + t * t * b.1;
            pts.push(icon_pt(r, nx, ny));
        }
    }
    if let Some(&first) = pts.first() {
        pts.push(first);
    }
    pts
}

/// Build the folded navigation Dive Arrow contour matching `icon.rs`.
fn arrow_polyline(r: Rect) -> Vec<(f32, f32)> {
    let (ax, ay) = (0.0f32, -0.185f32);
    let raw = [
        (ax, ay + 0.150),          // tip (bottom)
        (ax + 0.092, ay - 0.105),  // right wing
        (ax, ay - 0.052),          // top notch
        (ax - 0.092, ay - 0.105),  // left wing
        (ax, ay + 0.150),          // close at tip
    ];
    raw.iter().map(|&(nx, ny)| icon_pt(r, nx, ny)).collect()
}

fn draw_parts(canvas: &mut Canvas, parts: &IconParts, r: Rect, p: f32, fade_out: f32) {
    let scale = canvas.scale;
    let is_native = (r.w * scale - parts.size as f32).abs() < 0.5
        && (r.h * scale - parts.size as f32).abs() < 0.5;
    let snap_rect = |x: f32, y: f32, w: f32, h: f32| {
        if is_native {
            Rect::new((x * scale).round() / scale, (y * scale).round() / scale, w, h)
        } else {
            Rect::new(x, y, w, h)
        }
    };
    let stroke_w = (r.w / 164.0 * 2.2).clamp(1.5, 2.8);

    // Subtle expanding completion ring right as the Dive Arrow locks into place (0.82 -> 1.00).
    if p > 0.80 {
        let rp = ease_out_cubic(((p - 0.80) / 0.20).clamp(0.0, 1.0));
        let ring_a = (1.0 - rp) * 0.42 * fade_out;
        if ring_a > 0.005 {
            let pad = -r.w * (0.04 + 0.12 * rp);
            let rr = Rect::new(r.x + pad, r.y + pad, r.w - pad * 2.0, r.h - pad * 2.0);
            canvas.stroke_round_rect(rr, rr.w * 0.24, 1.6, Color::rgb(0x39, 0xd9, 0xc6).with_alpha(ring_a));
        }
    }

    // 1. Dark navy squircle: trace its superellipse outline (0.00 -> 0.34), then bloom the SDF body (0.16 -> 0.42).
    let sq_trace = ease_out_cubic((p / 0.34).clamp(0.0, 1.0));
    let body_fill = ease_out_cubic(((p - 0.16) / 0.26).clamp(0.0, 1.0));
    if body_fill > 0.002 {
        let body_r = snap_rect(r.x, r.y, r.w, r.h);
        canvas.draw_image_alpha(&parts.body, parts.size, parts.size, body_r, true, body_fill * fade_out);
    }
    let sq_stroke_fade = 1.0 - ease_out_quad(((p - 0.36) / 0.22).clamp(0.0, 1.0));
    if sq_trace > 0.002 && sq_stroke_fade > 0.005 {
        let sq_pts = squircle_polyline(r);
        let sq_col = Color::rgb(0x4f, 0x8f, 0xff).with_alpha(0.92 * sq_stroke_fade * fade_out);
        let sq_tip = Color::rgb(0x7a, 0xf2, 0xe8).with_alpha(fade_out);
        draw_progressive_stroke(canvas, &sq_pts, sq_trace, stroke_w, sq_col, sq_tip);
    }

    // 2. Three stacked isometric layers: each visibly draws its rounded diamond contour, then fills
    //    with its crisp SDF-shaded plate as the outline completes.
    let layer_specs = [
        (0.205f32, 0.20f32, 0.46f32, 0.35f32, 0.56f32, Color::rgb(0x8e, 0x7b, 0xff)),
        (0.085f32, 0.32f32, 0.58f32, 0.47f32, 0.68f32, Color::rgb(0x5b, 0xa8, 0xff)),
        (-0.035f32, 0.44f32, 0.70f32, 0.59f32, 0.80f32, Color::rgb(0x45, 0xf0, 0xdc)),
    ];
    for (idx, &(cy, s0, s1, f0, f1, stroke_rgb)) in layer_specs.iter().enumerate() {
        let lt = ease_out_cubic(((p - s0) / (s1 - s0)).clamp(0.0, 1.0));
        let lf = ease_out_cubic(((p - f0) / (f1 - f0)).clamp(0.0, 1.0));
        if lf > 0.002 {
            let dy = (1.0 - lf) * 5.0;
            let lr = snap_rect(r.x, r.y + dy, r.w, r.h);
            canvas.draw_image_alpha(&parts.layers[idx], parts.size, parts.size, lr, true, lf * fade_out);
        }
        let outline_fade = 1.0 - ease_out_quad(((p - f1) / 0.14).clamp(0.0, 1.0));
        if lt > 0.002 && outline_fade > 0.005 {
            let dy = (1.0 - lf) * 5.0;
            let shifted = Rect::new(r.x, r.y + dy, r.w, r.h);
            let pts = rhombus_polyline(shifted, cy);
            let col = stroke_rgb.with_alpha(0.95 * outline_fade * fade_out);
            let tip = Color::WHITE.with_alpha(fade_out);
            draw_progressive_stroke(canvas, &pts, lt, stroke_w * 0.92, col, tip);
        }
    }

    // 3. Folded two-facet white Dive Arrow: traces its chevron silhouette + spine (0.58 -> 0.86),
    //    then locks in with its two-facet white SDF fill (0.74 -> 0.94).
    let at = ease_out_cubic(((p - 0.58) / 0.28).clamp(0.0, 1.0));
    let af = ease_out_cubic(((p - 0.74) / 0.20).clamp(0.0, 1.0));
    if af > 0.002 {
        let dy = -(1.0 - af) * 6.0;
        let ar = snap_rect(r.x, r.y + dy, r.w, r.h);
        canvas.draw_image_alpha(&parts.arrow, parts.size, parts.size, ar, true, af * fade_out);
    }
    let arrow_outline_fade = 1.0 - ease_out_quad(((p - 0.90) / 0.10).clamp(0.0, 1.0));
    if at > 0.002 && arrow_outline_fade > 0.005 {
        let dy = -(1.0 - af) * 6.0;
        let shifted = Rect::new(r.x, r.y + dy, r.w, r.h);
        let pts = arrow_polyline(shifted);
        let col = Color::WHITE.with_alpha(0.96 * arrow_outline_fade * fade_out);
        let tip = Color::rgb(0x7a, 0xf2, 0xe8).with_alpha(fade_out);
        draw_progressive_stroke(canvas, &pts, at, stroke_w * 0.9, col, tip);
        if at > 0.55 {
            let spine_p = ((at - 0.55) / 0.45).clamp(0.0, 1.0);
            let top = icon_pt(shifted, 0.0, -0.185 - 0.052);
            let bot = icon_pt(shifted, 0.0, -0.185 + 0.150);
            let mid = (top.0 + (bot.0 - top.0) * spine_p, top.1 + (bot.1 - top.1) * spine_p);
            canvas.line(top.0, top.1, mid.0, mid.1, stroke_w * 0.7, Color::rgb(0x39, 0xd9, 0xc6).with_alpha(0.85 * arrow_outline_fade * fade_out));
        }
    }
}

fn logo_px(size: f32, scale: f32) -> usize {
    (size * scale).round().clamp(64.0, 1024.0) as usize
}

static WARM_PARTS: std::sync::Mutex<Option<IconParts>> = std::sync::Mutex::new(None);

/// Draw the logo of this size in the background, so its first frame costs nothing (the film).
pub(crate) fn warm_logo(size: f32, scale: f32) {
    let px = logo_px(size, scale);
    let _ = std::thread::Builder::new().name("logo".into()).spawn(move || {
        let parts = crate::icon::render_parts(px);
        if let Ok(mut w) = WARM_PARTS.lock() {
            *w = Some(parts);
        }
    });
}

pub(crate) fn draw_modeldive_logo(ui: &mut Ui, r: Rect, base_sz: f32, p: f32, fade_out: f32) {
    if fade_out <= 0.003 {
        return;
    }
    // Size cached parts from steady-state `base_sz` so exit scaling never re-rasterizes.
    let px = logo_px(base_sz, ui.canvas.scale);
    if px == 328 {
        if let Some(parts) = PREWARM_PARTS_328.get() {
            draw_parts(ui.canvas, parts, r, p, fade_out);
            return;
        }
    }
    ICON_PARTS_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.as_ref().map(|c| c.size) != Some(px) {
            let ready = WARM_PARTS.lock().ok().and_then(|mut w| w.take_if(|p| p.size == px));
            *guard = Some(ready.unwrap_or_else(|| crate::icon::render_parts(px)));
        }
        if let Some(parts) = guard.as_ref() {
            draw_parts(ui.canvas, parts, r, p, fade_out);
        }
    });
}

/// Draw a cached alpha mask tinted with `color` into `r`. Uses direct NEON `draw_mask_px`
/// whenever `r` matches the mask's native pixel size (zero `Vec<u32>` conversion, zero resample),
/// falling back to `draw_image` only when smoothly scaled during the exit dissolve.
fn draw_tinted_mask(canvas: &mut Canvas, mask: &Mask, r: Rect, color: Color) {
    if mask.data.is_empty() || mask.w == 0 || mask.h == 0 || color.a <= 0.003 {
        return;
    }
    let s = canvas.scale;
    let rw = r.w * s;
    let rh = r.h * s;
    if (rw - mask.w as f32).abs() < 0.75 && (rh - mask.h as f32).abs() < 0.75 {
        let left = (r.x * s).round() as i64;
        let top = (r.y * s).round() as i64;
        canvas.draw_mask_px(mask, left, top, color);
        return;
    }
    thread_local! {
        static MASK_SCRATCH: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    }
    let base_a = (color.a.clamp(0.0, 1.0) * 255.0).round() as u32;
    let cr = (color.r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let cg = (color.g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let cb = (color.b.clamp(0.0, 1.0) * 255.0).round() as u32;
    MASK_SCRATCH.with(|cell| {
        let mut img = cell.borrow_mut();
        img.clear();
        img.reserve(mask.data.len());
        for &m in &mask.data {
            if m == 0 {
                img.push(0);
            } else {
                let a = (base_a * m as u32 + 127) / 255;
                let pr = (cr * a + 127) / 255;
                let pg = (cg * a + 127) / 255;
                let pb = (cb * a + 127) / 255;
                img.push((a << 24) | (pr << 16) | (pg << 8) | pb);
            }
        }
        canvas.draw_image(&img, mask.w, mask.h, r, true);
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
    static AFIFY_MASK: RefCell<Option<Mask>> = const { RefCell::new(None) };
}

/// Draw the Afify Arabic calligraphy wordmark (`assets/afify_company.svg`) tinted with `color`.
pub fn draw_afify_mark(ui: &mut Ui, r: Rect, color: Color) {
    if r.w < 4.0 || r.h < 2.0 || color.a <= 0.003 {
        return;
    }
    let pw = (r.w * ui.canvas.scale).round().clamp(16.0, 512.0) as usize;
    let ph = (r.h * ui.canvas.scale).round().clamp(8.0, 256.0) as usize;
    if pw == 189 && ph == 60 {
        if let Some(mask) = PREWARM_AFIFY_189_60.get() {
            draw_tinted_mask(ui.canvas, mask, r, color);
            return;
        }
    }
    AFIFY_MASK.with(|cell| {
        let mut guard = cell.borrow_mut();
        let needs = guard.as_ref().is_none_or(|m| m.w != pw || m.h != ph);
        if needs {
            *guard = Some(Mask { w: pw, h: ph, data: rasterise_afify_mask(pw, ph) });
        }
        if let Some(mask) = guard.as_ref() {
            draw_tinted_mask(ui.canvas, mask, r, color);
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
    fn icon_parts_render_five_non_empty_layers() {
        let parts = crate::icon::render_parts(164);
        assert_eq!(parts.size, 164);
        assert!(parts.body.iter().any(|&p| (p >> 24) > 200));
        for (i, layer) in parts.layers.iter().enumerate() {
            assert!(layer.iter().any(|&p| (p >> 24) > 200), "layer {i} should be non-empty");
        }
        assert!(parts.arrow.iter().any(|&p| (p >> 24) > 200));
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
