//! What the window shows before a model is open: a structured, visually clear Welcome/Home screen
//! with distinct elevated cards, an unmistakable "Start here" learning path, color-coded goal
//! cards, and strict single-line horizontally scrollable starter strips — plus an instant-demo
//! prompt whenever the user opens a model-only view with no model loaded.
use std::path::PathBuf;

use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{self, lerp, looped, pulse, wave, Path};
use modeldive_ui::{id, Cursor, Font, Ui};

use crate::components::learn;
use crate::lang::{self, mark, tr, tr_s, trf};
use crate::settings::{Experience, UserGoal, WorkspaceModule};
use crate::workspace::Target;
use crate::{open, Studio};

/// Shorten a path for display (`$HOME` → `~`) and collapse duplicates cleanly without disk I/O.
/// Cached across frames so Welcome does zero HashSet / PathBuf / home_dir allocations at 120 Hz.
fn clean_recent(paths: &[String]) -> std::sync::Arc<[(String, String, String)]> {
    use std::cell::RefCell;
    use std::sync::Arc;
    thread_local! {
        static CACHE: RefCell<(Vec<String>, Arc<[(String, String, String)]>)> = RefCell::new((Vec::new(), Arc::from([])));
    }
    CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.0.as_slice() == paths {
            return Arc::clone(&guard.1);
        }
        let home = crate::settings::home_dir();
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for p in paths {
            let trimmed = p.trim_end_matches(['/', '\\']);
            let norm = if trimmed.is_empty() { p.as_str() } else { trimmed };
            if !seen.insert(norm.to_string()) {
                continue;
            }
            let path = std::path::Path::new(norm);
            let name = modeldive_core::source::display_name(path);
            let display = if !home.as_os_str().is_empty() {
                match path.strip_prefix(&home) {
                    Ok(rel) if rel.as_os_str().is_empty() => "~".to_string(),
                    Ok(rel) => format!("~/{}", rel.display()),
                    Err(_) => norm.to_string(),
                }
            } else {
                norm.to_string()
            };
            out.push((p.clone(), name, display));
        }
        let arc: Arc<[(String, String, String)]> = Arc::from(out);
        guard.0 = paths.to_vec();
        guard.1 = Arc::clone(&arc);
        arc
    })
}

/// Keep the trailing segments of a long path (`…/parent/file`) so recent paths stay readable.
/// Cached by `(path, max_w_px, scale)` so Welcome never splits/formats paths every frame.
fn fit_path(ui: &mut Ui, path: &str, max_w: f32) -> String {
    use std::cell::RefCell;
    use std::collections::HashMap;
    let key_w = max_w.round().max(0.0) as u32;
    let key_s = (ui.canvas.scale * 16.0).round() as u16;
    thread_local! {
        static CACHE: RefCell<HashMap<(String, u32, u16), String>> = RefCell::new(HashMap::new());
    }
    if let Some(hit) = CACHE.with(|c| c.borrow().iter().find(|((p, w, s), _)| p == path && *w == key_w && *s == key_s).map(|(_, v)| v.clone())) {
        return hit;
    }
    let result = if ui.text_width(path, 11.5, Font::Regular) <= max_w {
        path.to_string()
    } else {
        let sep = if path.contains('\\') && !path.contains('/') { '\\' } else { '/' };
        let parts: Vec<&str> = path.split(sep).filter(|s| !s.is_empty()).collect();
        if parts.len() <= 1 {
            path.to_string()
        } else {
            let mut best = format!("…{sep}{}", parts[parts.len() - 1]);
            for take in 2..=parts.len().min(3) {
                let cand = format!("…{sep}{}", parts[parts.len() - take..].join(&sep.to_string()));
                if ui.text_width(&cand, 11.5, Font::Regular) <= max_w {
                    best = cand;
                } else {
                    break;
                }
            }
            best
        }
    };
    CACHE.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() > 64 {
            m.clear();
        }
        m.insert((path.to_string(), key_w, key_s), result.clone());
    });
    result
}

/// Short format tag and accent color for a recent model path so file kinds stand out at a glance.
fn recent_tag(path: &str, palette: &[Color; 8], series: Color) -> (&'static str, Color) {
    let low = path.to_ascii_lowercase();
    if low.ends_with(".gguf") {
        ("GGUF", series)
    } else if low.ends_with(".onnx") {
        ("ONNX", palette[2])
    } else if low.ends_with(".safetensors") {
        ("SAFE", palette[3])
    } else if low.ends_with(".pt") || low.ends_with(".pth") || low.ends_with(".bin") {
        ("PT", palette[1])
    } else if low.ends_with(".mlpackage") || low.ends_with(".mlmodel") {
        ("CoreML", palette[4])
    } else {
        ("MODEL", palette[0])
    }
}

/// Pure-vector glowing sparkle emblem for the Learning Path card header.
fn draw_learning_header_icon(c: &mut Canvas, r: Rect, t: f32, col: Color, dark: bool) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let p = pulse(t, 2.8);
    c.fill_round_rect(r, 7.0, col.with_alpha(if dark { 0.22 } else { 0.12 }));
    // 4-point vector star / sparkle that gently breathes.
    let arm = 5.2 + p * 1.1;
    let mid = 1.8;
    let pts = [
        (cx, cy - arm),
        (cx + mid, cy - mid),
        (cx + arm, cy),
        (cx + mid, cy + mid),
        (cx, cy + arm),
        (cx - mid, cy + mid),
        (cx - arm, cy),
        (cx - mid, cy - mid),
        (cx, cy - arm),
    ];
    c.polyline(&pts, 1.4, col);
    c.fill_circle(cx, cy, 1.8 + p * 0.5, col);
}

/// Live miniature pure-vector motion graphic previewing each step of the ML & AI Learning Path.
/// Runs smoothly at native refresh rate (and freezes on a crisp hero pose under reduced_motion).
fn draw_lesson_motion(c: &mut Canvas, r: Rect, step_idx: usize, t: f32, accent: Color, palette: &[Color; 8], hot: bool, dark: bool) {
    let bg_a = if hot {
        if dark { 0.22 } else { 0.13 }
    } else if dark {
        0.14
    } else {
        0.08
    };
    c.fill_round_rect(r, 9.0, accent.with_alpha(bg_a));
    if hot {
        c.stroke_round_rect(r, 9.0, 1.0, accent.with_alpha(0.38));
    }
    c.push_clip(r.inset(1.0));

    let spd = if hot { 1.35 } else { 1.0 };
    let tm = t * spd;
    match step_idx {
        0 => {
            // Step 1: Meet a Neural Network — 3-layer network with glowing travelling signal pulses.
            let x0 = r.x + r.w * 0.19;
            let x1 = r.x + r.w * 0.50;
            let x2 = r.x + r.w * 0.81;
            let l0 = [(x0, r.y + r.h * 0.24), (x0, r.y + r.h * 0.50), (x0, r.y + r.h * 0.76)];
            let l1 = [(x1, r.y + r.h * 0.22), (x1, r.y + r.h * 0.50), (x1, r.y + r.h * 0.78)];
            let l2 = [(x2, r.y + r.h * 0.34), (x2, r.y + r.h * 0.66)];
            let edge_col = accent.with_alpha(if dark { 0.32 } else { 0.26 });
            for &a in &l0 {
                for &b in &l1 {
                    c.line(a.0, a.1, b.0, b.1, 0.9, edge_col);
                }
            }
            for &a in &l1 {
                for &b in &l2 {
                    c.line(a.0, a.1, b.0, b.1, 0.9, edge_col);
                }
            }
            // Travelling forward-pass signal dots across layer 0 -> 1 -> 2.
            let phase = looped(tm, 2.2);
            let pairs = [(l0[0], l1[1], l2[0]), (l0[2], l1[2], l2[1])];
            for (pi, &(a, b, d)) in pairs.iter().enumerate() {
                let ph = (phase + pi as f32 * 0.45) % 1.0;
                let (px, py) = if ph < 0.5 {
                    let k = ph * 2.0;
                    (lerp(a.0, b.0, k), lerp(a.1, b.1, k))
                } else {
                    let k = (ph - 0.5) * 2.0;
                    (lerp(b.0, d.0, k), lerp(b.1, d.1, k))
                };
                c.fill_circle(px, py, 3.2, accent.with_alpha(0.28));
                c.fill_circle(px, py, 1.8, accent);
            }
            let wave0 = (1.0 - (phase - 0.05).abs() * 3.0).clamp(0.0, 1.0);
            let wave1 = (1.0 - (phase - 0.50).abs() * 3.0).clamp(0.0, 1.0);
            let wave2 = (1.0 - (phase - 0.92).abs() * 3.0).clamp(0.0, 1.0);
            for &p in &l0 {
                c.fill_circle(p.0, p.1, 2.3 + wave0 * 0.6, accent.with_alpha(0.65 + wave0 * 0.35));
            }
            for &p in &l1 {
                c.fill_circle(p.0, p.1, 2.3 + wave1 * 0.7, accent.with_alpha(0.65 + wave1 * 0.35));
            }
            for &p in &l2 {
                c.fill_circle(p.0, p.1, 2.5 + wave2 * 0.8, accent.with_alpha(0.70 + wave2 * 0.30));
            }
        }
        1 => {
            // Step 2: How Words Become Numbers — colorful token slices converting into pulsing ID bars.
            let spread = 1.6 * (0.5 + 0.5 * wave(tm, 2.6, 0.0));
            let cols = [accent, palette[0], palette[3]];
            let ws = [11.0, 10.0, 12.0];
            let total = ws[0] + ws[1] + ws[2] + (2.0 + spread) * 2.0;
            let mut sx = r.x + (r.w - total) * 0.5;
            let top_y = r.y + r.h * 0.20;
            let bot_y = r.y + r.h * 0.62;
            let scan = looped(tm, 2.4);
            for i in 0..3 {
                let col = cols[i];
                let lit = (1.0 - (scan * 3.0 - i as f32).abs()).clamp(0.0, 1.0);
                let top_pill = Rect::new(sx, top_y, ws[i], 8.0);
                c.fill_round_rect(top_pill, 3.0, col.with_alpha(0.30 + lit * 0.45));
                c.stroke_round_rect(top_pill, 3.0, 0.9, col.with_alpha(0.65 + lit * 0.35));
                // Connector dot dropping downward.
                let mid_x = sx + ws[i] * 0.5;
                let dot_y = lerp(top_pill.bottom() + 2.0, bot_y - 2.0, (scan + i as f32 * 0.28) % 1.0);
                c.fill_circle(mid_x, dot_y, 1.3, col.with_alpha(0.75));
                // Numeric token bar underneath.
                let bar_w = (ws[i] * (0.65 + 0.35 * (0.5 + 0.5 * wave(tm, 2.2, i as f32 * 1.1)))).max(5.0);
                let bot_pill = Rect::new(mid_x - bar_w * 0.5, bot_y, bar_w, 7.5);
                c.fill_round_rect(bot_pill, 2.5, col.with_alpha(0.55 + lit * 0.40));
                sx += ws[i] + 2.0 + spread;
            }
        }
        2 => {
            // Step 3: Watch an AI Think Live — animated softmax probability bars streaming live.
            let bx = r.x + 7.0;
            let max_w = (r.w - 14.0).max(16.0);
            let ys = [r.y + r.h * 0.21, r.y + r.h * 0.46, r.y + r.h * 0.71];
            let frac0 = 0.62 + 0.28 * (0.5 + 0.5 * wave(tm, 2.4, 0.0));
            let frac1 = 0.28 + 0.24 * (0.5 + 0.5 * wave(tm, 2.4, 2.1));
            let frac2 = 0.14 + 0.18 * (0.5 + 0.5 * wave(tm, 2.4, 4.2));
            let fracs = [frac0, frac1, frac2];
            for (i, (&yy, &f)) in ys.iter().zip(&fracs).enumerate() {
                let track = Rect::new(bx, yy, max_w, 5.5);
                c.fill_round_rect(track, 2.75, accent.with_alpha(if dark { 0.14 } else { 0.10 }));
                let fw = (max_w * f).max(6.0);
                let fill = Rect::new(bx, yy, fw, 5.5);
                let alpha = if i == 0 { 0.92 } else if i == 1 { 0.55 } else { 0.34 };
                c.fill_round_rect(fill, 2.75, accent.with_alpha(alpha));
                if i == 0 {
                    let tip_p = pulse(tm, 1.6);
                    c.fill_circle(bx + fw, yy + 2.75, 2.2 + tip_p * 1.0, accent.with_alpha(0.35));
                    c.fill_circle(bx + fw, yy + 2.75, 1.6, accent);
                }
            }
        }
        3 => {
            // Step 4: Attention & Inside Layers — curved Bézier attention arcs with gliding light particles.
            let base_y = r.bottom() - 8.5;
            let xs = [r.x + r.w * 0.16, r.x + r.w * 0.38, r.x + r.w * 0.61, r.x + r.w * 0.84];
            let from = (xs[3], base_y);
            let arcs = [
                (xs[0], r.y + 5.0, 0.85, 1.5),
                (xs[1], r.y + 10.5, 0.50, 1.1),
                (xs[2], r.y + 15.5, 0.32, 0.9),
            ];
            for (ai, &(tx, peak_y, alpha, width)) in arcs.iter().enumerate() {
                let ctrl = ((from.0 + tx) * 0.5, peak_y);
                let pts = motion::bezier(from, ctrl, (tx, base_y), 12);
                c.polyline(&pts, width, accent.with_alpha(alpha));
                if ai < 2 {
                    let path = Path::new(pts);
                    motion::particles(c, &path, tm * 0.85 + ai as f32 * 0.45, 1, 0.55, 2.0, accent);
                }
            }
            for (i, &tx) in xs.iter().enumerate() {
                let focus = i == 3 || i == 0;
                c.fill_circle(tx, base_y, if focus { 2.6 } else { 2.0 }, accent.with_alpha(if focus { 0.95 } else { 0.55 }));
            }
        }
        _ => {
            // Step 5: Interactive Course & ML Algorithms — cascading animated sorting / loss bars.
            let n = 6usize;
            let pad = 6.5;
            let gap = 2.5;
            let bw = ((r.w - pad * 2.0 - gap * (n - 1) as f32) / n as f32).max(2.5);
            let max_h = (r.h - 11.0).max(10.0);
            let sweep = looped(tm, 2.4) * n as f32;
            for i in 0..n {
                let h_frac = 0.25 + 0.72 * (0.5 + 0.5 * wave(tm, 2.2, i as f32 * 0.72));
                let bh = (max_h * h_frac).max(4.0);
                let bx = r.x + pad + i as f32 * (bw + gap);
                let by = r.bottom() - 5.5 - bh;
                let dist = (sweep - i as f32).abs().min(n as f32 - (sweep - i as f32).abs());
                let lit = (1.0 - dist * 0.8).clamp(0.0, 1.0);
                c.fill_round_rect(Rect::new(bx, by, bw, bh), 1.8, accent.with_alpha(0.36 + lit * 0.60));
            }
        }
    }

    c.pop_clip();
}

/// One of the engines the app is made of, and the page where it is at work.
struct Engine {
    title: &'static str,
    what: &'static str,
    view: &'static str,
    /// The page needs an open model.
    model: bool,
}

impl Engine {
    /// Where this engine works for the model that is open: some have a page of their own per kind.
    fn page(&self, kind: Option<crate::ModelKind>) -> &'static str {
        use crate::ModelKind as K;
        let Some(kind) = kind else { return self.view };
        let runs = match kind {
            K::Network(_) => "Live network",
            K::Encoder => "Encode",
            _ => "Live",
        };
        match self.view {
            "Live" => runs,
            "3-D world" if !matches!(kind, K::TextGeneration | K::Unknown) => runs,
            "What it relies on" => match kind {
                K::TextGeneration | K::Unknown => "Attribution",
                K::TextToSpeech | K::ImageGeneration => "Benchmark",
                _ => self.view,
            },
            v => v,
        }
    }
}

const ENGINES: [Engine; 8] = [
    Engine { title: mark("Reading models"), what: mark("Opens every common model file, looks at any weight, and never runs code hidden in a file."), view: "Tensors", model: true },
    Engine { title: mark("Running models"), what: mark("Text, pictures, sound, tables, graphs, forecasts, games and biology, on your processor or graphics card."), view: "Live", model: true },
    Engine { title: mark("Training models"), what: mark("From nothing, by fine-tuning with LoRA, or by teaching any kind of model in Mindbreaker, with your own data."), view: "Train", model: false },
    Engine { title: mark("Editing models"), what: mark("Mindbreaker: move, silence or change any part of any model, and see what it does."), view: "Mindbreaker", model: true },
    Engine { title: mark("Converting models"), what: mark("Makes models smaller, changes their format, merges them and adds adapters."), view: "Convert", model: false },
    Engine { title: mark("Analysing models"), what: mark("Shows what an answer relies on, how healthy the weights are and how good the model is."), view: "What it relies on", model: true },
    Engine { title: mark("Models in 3-D"), what: mark("Every model at work in 3-D, on the screen or in a headset. Language models become a world to walk through."), view: "3-D world", model: true },
    Engine { title: mark("Pipelines you draw"), what: mark("Connects models, data and tools into one flow with blocks you drag."), view: "Canvas", model: false },
];

const MINDBREAKER_H: f32 = 132.0;

thread_local! {
    static BANNER: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
}

/// Where Home drew Mindbreaker's card (for the tour).
pub fn banner_rect() -> Option<Rect> {
    BANNER.with(|c| c.get())
}

/// The card of the page where a model is taken apart, with a stack of blocks that opens beside it.
fn mindbreaker_card(ui: &mut Ui, r: Rect, time: f32) -> bool {
    BANNER.with(|c| c.set(Some(r)));
    let hov = ui.hover(r);
    // Always dark, like the stage it opens.
    ui.canvas.fill_round_rect(r, 14.0, Color::hex(0x10131F));
    ui.canvas.stroke_round_rect(r, 14.0, 1.0, Color::hex(0xEC4899).with_alpha(if hov { 0.8 } else { 0.35 }));
    let wide = r.w >= 560.0;
    let art_w = if wide { (r.w * 0.38).min(330.0) } else { 0.0 };
    if wide {
        let art = ui.at(r, r.w - art_w - 8.0, art_w, r.y + 6.0, r.h - 12.0);
        ui.canvas.push_clip(art);
        crate::components::motion_previews::anim_apart(ui, art, time, Color::hex(0xEC4899));
        ui.canvas.pop_clip();
        if !ui.state.reduced_motion {
            ui.state.next_wake = Some(ui.state.next_wake.map_or(0.05, |w| w.min(0.05)));
        }
    }
    let text_w = (r.w - art_w - 44.0).max(60.0);
    let title = tr("Mindbreaker");
    let tw = ui.text_width(&title, 18.0, Font::Bold);
    ui.label(ui.at(r, 18.0, text_w, r.y + 14.0, 24.0), &title, 18.0, Font::Bold, Color::WHITE);
    let word = tr("New");
    let nw = ui.text_width(&word, 10.5, Font::Bold) + 14.0;
    let pill = ui.at(r, 28.0 + tw, nw, r.y + 18.0, 17.0);
    ui.canvas.fill_round_rect(pill, 8.5, Color::hex(0xEC4899));
    ui.label_center(pill, &word, 10.5, Font::Bold, Color::WHITE);
    let text = tr("Take a model apart with your mouse. Drag its blocks, change its weights, find a habit and remove it, teach it with your data, and see both answers side by side.");
    let lines = ui.text.wrap(&text, text_w, 12.0, Font::Regular, ui.canvas.scale);
    for (i, line) in lines.iter().take(3).enumerate() {
        ui.label(ui.at(r, 18.0, text_w, r.y + 42.0 + i as f32 * 17.0, 17.0), line, 12.0, Font::Regular, Color::hex(0xC3C8D8));
    }
    if lines.len() > 3 {
        ui.tooltip(r, text);
    }
    let go = tr("Take a model apart");
    let gw = (ui.text_width(&go, 12.0, Font::Bold) + 26.0).min(text_w);
    let b = ui.at(r, 18.0, gw, r.bottom() - 34.0, 24.0);
    ui.canvas.fill_round_rect(b, 7.0, if hov { Color::hex(0xF472B6) } else { Color::hex(0xEC4899) });
    ui.label_center(b, &go, 12.0, Font::Bold, Color::WHITE);
    if hov {
        ui.set_cursor(Cursor::Hand);
    }
    ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, &go, false)
}

/// Pure-vector icon badge for each workflow card (zero font-glyph/emoji dependency across OSes),
/// with gentle interactive micro-motion when hovered.
fn draw_workflow_icon(c: &mut Canvas, r: Rect, wf_idx: usize, col: Color, t: f32, hovered: bool) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let m = if hovered { wave(t, 1.6, 0.0) } else { 0.0 };
    match wf_idx % 6 {
        0 => {
            // Eye / live neural trace
            c.stroke_circle(cx + m * 1.4, cy, 3.0, 1.5, col);
            c.fill_circle(cx + m * 1.4, cy, 1.1, col);
            c.polyline(&[(cx - 7.0, cy), (cx - 3.5, cy - 4.2), (cx, cy - 5.0), (cx + 3.5, cy - 4.2), (cx + 7.0, cy)], 1.4, col);
            c.polyline(&[(cx - 7.0, cy), (cx - 3.5, cy + 4.2), (cx, cy + 5.0), (cx + 3.5, cy + 4.2), (cx + 7.0, cy)], 1.4, col);
        }
        1 => {
            // Math wave / gradient curve ("Learn ML math & algorithms visually")
            let d = m * 1.3;
            c.polyline(&[(cx - 6.5, cy + 3.5 - d), (cx - 3.0, cy - 4.0 + d), (cx + 0.5, cy + 3.0 - d), (cx + 3.5, cy - 3.0 + d), (cx + 6.5, cy + 1.0)], 1.5, col);
        }
        2 => {
            // Compress / quantise sliders ("Shrink a model for my computer")
            c.line(cx - 6.0, cy - 3.5, cx + 6.0, cy - 3.5, 1.4, col);
            c.fill_circle(cx - 2.0 + m * 2.2, cy - 3.5, 2.2, col);
            c.line(cx - 6.0, cy + 3.5, cx + 6.0, cy + 3.5, 1.4, col);
            c.fill_circle(cx + 2.5 - m * 2.2, cy + 3.5, 2.2, col);
        }
        3 => {
            // Magnifier / debug trace ("Find why a model got it wrong")
            let dx = m * 0.9;
            c.stroke_circle(cx - 1.5 + dx, cy - 1.5 - dx * 0.5, 4.5, 1.5, col);
            c.line(cx + 2.0 + dx, cy + 2.0 - dx * 0.5, cx + 6.2 + dx, cy + 6.2 - dx * 0.5, 1.7, col);
        }
        4 => {
            // Fine-tune / rising trend
            c.polyline(&[(cx - 6.0, cy + 4.5), (cx - 1.5, cy + 1.0), (cx + 1.5, cy + 2.5), (cx + 6.0, cy - 4.0 - m.abs() * 1.2)], 1.5, col);
            c.fill_circle(cx + 6.0, cy - 4.0 - m.abs() * 1.2, 2.0, col);
        }
        _ => {
            // Bio / 3-D helix nodes
            c.stroke_circle(cx - 3.5, cy - 3.5 + m * 1.0, 2.3, 1.4, col);
            c.stroke_circle(cx + 3.5, cy + 3.5 - m * 1.0, 2.3, 1.4, col);
            c.line(cx - 1.8, cy - 1.8 + m * 0.8, cx + 1.8, cy + 1.8 - m * 0.8, 1.4, col);
            c.fill_circle(cx + 3.5, cy - 3.5, 2.0, col);
            c.fill_circle(cx - 3.5, cy + 3.5, 2.0, col);
        }
    }
}

/// Crisp pure-vector icons for Hero action buttons and starter pills — including authentic
/// brand marks for Hugging Face and Kaggle that render identically across macOS, Windows, and Linux.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HeroIcon {
    PlayDemo,
    Folder,
    HuggingFace,
    Kaggle,
    Zoo,
    Personalise,
    BioHelix,
    Tutorial,
    Algorithms,
}

#[inline]
fn fill_quad(c: &mut Canvas, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32), col: Color) {
    c.fill_triangle([p0, p1, p2], col);
    c.fill_triangle([p0, p2, p3], col);
}

/// Official Hugging Face mascot vector mark (reused on Home and Datasets).
pub(crate) fn draw_hf_brand_icon(c: &mut Canvas, r: Rect) {
    let s = r.w.min(r.h);
    let ox = r.x + (r.w - s) * 0.5;
    let oy = r.y + (r.h - s) * 0.5;
    let cx = ox + s * 0.5;
    let cy = oy + s * 0.5;

    let hf_yellow = Color::hex(0xffd21e);
    let hf_light = Color::hex(0xffe56b);
    let hf_outline = Color::hex(0xc47700);
    let hf_blush = Color::hex(0xff725c);
    let hf_dark = Color::hex(0x2b180b);
    let hf_tongue = Color::hex(0xe8483c);

    let fx = cx;
    let fy = cy - 0.04 * s;
    let fr = 0.41 * s;

    c.fill_circle(fx, fy, fr, hf_yellow);
    c.fill_circle(fx, fy - 0.14 * fr, fr * 0.68, hf_light.with_alpha(0.45));
    c.stroke_circle(fx, fy, fr, (s * 0.055).max(0.85), hf_outline);

    c.fill_circle(fx - 0.54 * fr, fy + 0.10 * fr, 0.20 * fr, hf_blush.with_alpha(0.68));
    c.fill_circle(fx + 0.54 * fr, fy + 0.10 * fr, 0.20 * fr, hf_blush.with_alpha(0.68));

    let eye_sw = (s * 0.082).max(1.05);
    for side in [-1.0_f32, 1.0_f32] {
        let ex = fx + side * 0.34 * fr;
        let ey = fy - 0.13 * fr;
        let ew = 0.19 * fr;
        let eh = 0.13 * fr;
        let pts = [
            (ex - ew, ey + eh * 0.45),
            (ex - ew * 0.55, ey - eh * 0.35),
            (ex, ey - eh * 0.65),
            (ex + ew * 0.55, ey - eh * 0.35),
            (ex + ew, ey + eh * 0.45),
        ];
        c.polyline(&pts, eye_sw, hf_dark);
    }

    let my0 = fy + 0.08 * fr;
    let my1 = fy + 0.43 * fr;
    let mw = 0.32 * fr;
    let chord_sw = ((my1 - my0) / 3.8).max(0.9);
    for k in 0..=6 {
        let u = k as f32 / 6.0;
        let yy = lerp(my0, my1, u);
        let hw = mw * (1.0 - u * u).max(0.0).sqrt();
        c.line(fx - hw, yy, fx + hw, yy, chord_sw, hf_dark);
    }
    c.fill_circle(fx, fy + 0.34 * fr, 0.125 * fr, hf_tongue);
    c.line(fx - mw * 0.96, my0, fx + mw * 0.96, my0, (s * 0.048).max(0.75), hf_dark);

    let pad_out = (s * 0.048).max(0.7);
    for side in [-1.0_f32, 1.0_f32] {
        let hx = fx + side * 0.66 * fr;
        let hy = fy + 0.65 * fr;
        let tips = [
            (hx + side * 0.28 * fr, hy - 0.17 * fr),
            (hx + side * 0.15 * fr, hy - 0.35 * fr),
            (hx - side * 0.03 * fr, hy - 0.35 * fr),
            (hx - side * 0.24 * fr, hy - 0.13 * fr),
        ];
        c.fill_circle(hx, hy, 0.24 * fr + pad_out, hf_outline);
        for &(tx, ty) in &tips {
            c.line(hx, hy, tx, ty, 0.19 * fr + pad_out * 1.45, hf_outline);
        }
        c.fill_circle(hx, hy, 0.215 * fr, hf_yellow);
        for &(tx, ty) in &tips {
            c.line(hx, hy, tx, ty, 0.135 * fr, hf_yellow);
        }
    }
}

/// Official Kaggle geometric lowercase "k" brand mark (reused on Home and Datasets).
pub(crate) fn draw_kaggle_brand_icon(c: &mut Canvas, r: Rect, dark: bool) {
    let s = r.w.min(r.h);
    let ox = r.x + (r.w - s) * 0.5;
    let oy = r.y + (r.h - s) * 0.5;
    let kg_col = if dark { Color::hex(0x20beff) } else { Color::hex(0x0c9ee0) };
    c.fill_round_rect(
        Rect::new(ox + 0.25 * s, oy + 0.10 * s, 0.15 * s, 0.80 * s),
        (s * 0.025).max(0.45),
        kg_col,
    );
    fill_quad(
        c,
        (ox + 0.63 * s, oy + 0.34 * s),
        (ox + 0.825 * s, oy + 0.34 * s),
        (ox + 0.385 * s, oy + 0.68 * s),
        (ox + 0.385 * s, oy + 0.525 * s),
        kg_col,
    );
    fill_quad(
        c,
        (ox + 0.47 * s, oy + 0.595 * s),
        (ox + 0.59 * s, oy + 0.50 * s),
        (ox + 0.84 * s, oy + 0.90 * s),
        (ox + 0.66 * s, oy + 0.90 * s),
        kg_col,
    );
}

fn draw_hero_icon(c: &mut Canvas, r: Rect, icon: HeroIcon, fg: Color, primary: bool, dark: bool) {
    let s = r.w.min(r.h);
    let ox = r.x + (r.w - s) * 0.5;
    let oy = r.y + (r.h - s) * 0.5;
    let cx = ox + s * 0.5;
    let cy = oy + s * 0.5;

    match icon {
        HeroIcon::PlayDemo => {
            let col = if primary {
                fg
            } else if dark {
                Color::hex(0x60a5fa)
            } else {
                Color::hex(0x2563eb)
            };
            // Crisp play triangle shifted slightly left-of-center to balance the corner spark.
            let tri = [
                (ox + 0.22 * s, oy + 0.19 * s),
                (ox + 0.22 * s, oy + 0.81 * s),
                (ox + 0.74 * s, oy + 0.50 * s),
            ];
            c.fill_triangle(tri, col);
            // Tiny 4-point "instant" sparkle at upper-right.
            let sx = ox + 0.80 * s;
            let sy = oy + 0.20 * s;
            let arm = (0.14 * s).max(1.8);
            let sw = (0.075 * s).max(1.0);
            c.line(sx - arm, sy, sx + arm, sy, sw, col.with_alpha(0.92));
            c.line(sx, sy - arm, sx, sy + arm, sw, col.with_alpha(0.92));
            c.fill_circle(sx, sy, (0.055 * s).max(0.8), col);
        }
        HeroIcon::Folder => {
            let stroke = if primary {
                fg
            } else if dark {
                Color::hex(0x60a5fa)
            } else {
                Color::hex(0x2563eb)
            };
            let fill = if primary {
                fg.with_alpha(0.24)
            } else if dark {
                Color::hex(0x3b82f6).with_alpha(0.32)
            } else {
                Color::hex(0x60a5fa).with_alpha(0.26)
            };
            let tab_fill = if primary {
                fg.with_alpha(0.45)
            } else if dark {
                Color::hex(0x60a5fa).with_alpha(0.60)
            } else {
                Color::hex(0x3b82f6).with_alpha(0.50)
            };
            let sw = (0.075 * s).max(1.1);
            // Back folder tab.
            let tab = Rect::new(ox + 0.08 * s, oy + 0.18 * s, 0.36 * s, 0.22 * s);
            c.fill_round_rect(tab, (0.11 * s).max(1.5), tab_fill);
            c.stroke_round_rect(tab, (0.11 * s).max(1.5), sw * 0.85, stroke);
            // Main folder pocket.
            let body = Rect::new(ox + 0.08 * s, oy + 0.29 * s, 0.84 * s, 0.53 * s);
            c.fill_round_rect(body, (0.14 * s).max(2.0), fill);
            c.stroke_round_rect(body, (0.14 * s).max(2.0), sw, stroke);
            // Subtle inner sheet crease indicating an open folder.
            c.line(
                ox + 0.20 * s,
                oy + 0.43 * s,
                ox + 0.80 * s,
                oy + 0.43 * s,
                (0.06 * s).max(0.9),
                stroke.with_alpha(0.55),
            );
        }
        HeroIcon::HuggingFace => {
            draw_hf_brand_icon(c, r);
        }
        HeroIcon::Kaggle => {
            draw_kaggle_brand_icon(c, r, dark);
        }
        HeroIcon::Zoo => {
            // 2x2 curated model gallery tiles.
            let tile = 0.34 * s;
            let gap = 0.10 * s;
            let x0 = cx - tile - gap * 0.5;
            let y0 = cy - tile - gap * 0.5;
            let rad = (0.10 * s).max(1.6);
            let cols = if dark {
                [Color::hex(0x60a5fa), Color::hex(0x34d399), Color::hex(0xfbbf24), Color::hex(0xa78bfa)]
            } else {
                [Color::hex(0x2563eb), Color::hex(0x0d9488), Color::hex(0xd97706), Color::hex(0x7c3aed)]
            };
            let pos = [(x0, y0), (x0 + tile + gap, y0), (x0, y0 + tile + gap), (x0 + tile + gap, y0 + tile + gap)];
            for (&(px, py), col) in pos.iter().zip(cols) {
                c.fill_round_rect(Rect::new(px, py, tile, tile), rad, col.with_alpha(0.88));
            }
        }
        HeroIcon::Personalise => {
            // Sleek horizontal tuning sliders.
            let sw = (0.09 * s).max(1.1);
            let y1 = oy + 0.34 * s;
            let y2 = oy + 0.68 * s;
            c.line(ox + 0.12 * s, y1, ox + 0.88 * s, y1, sw, fg.with_alpha(0.75));
            c.line(ox + 0.12 * s, y2, ox + 0.88 * s, y2, sw, fg.with_alpha(0.75));
            c.fill_circle(ox + 0.64 * s, y1, (0.14 * s).max(2.0), fg);
            c.fill_circle(ox + 0.36 * s, y2, (0.14 * s).max(2.0), fg);
        }
        HeroIcon::BioHelix => {
            // Compact double-helix emblem for AlphaFold / RCSB PDB bio links.
            let col = if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) };
            let col2 = if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) };
            let sw = (0.095 * s).max(1.15);
            let mut p1 = [(0.0f32, 0.0f32); 7];
            let mut p2 = [(0.0f32, 0.0f32); 7];
            for i in 0..7 {
                let u = i as f32 / 6.0;
                let px = ox + (0.14 + u * 0.72) * s;
                let a = u * std::f32::consts::TAU * 0.75;
                let amp = 0.24 * s;
                p1[i] = (px, cy - a.sin() * amp);
                p2[i] = (px, cy + a.sin() * amp);
            }
            for &idx in &[1usize, 3, 5] {
                c.line(p1[idx].0, p1[idx].1, p2[idx].0, p2[idx].1, sw * 0.7, col.with_alpha(0.55));
            }
            c.polyline(&p1, sw, col);
            c.polyline(&p2, sw, col2);
        }
        HeroIcon::Tutorial => {
            // Compact learning play badge for Interactive Tutorial.
            let col = if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) };
            c.fill_circle(cx, cy, 0.42 * s, col.with_alpha(if dark { 0.25 } else { 0.14 }));
            c.stroke_circle(cx, cy, 0.42 * s, (0.075 * s).max(1.0), col);
            c.fill_triangle(
                [
                    (cx - 0.13 * s, cy - 0.19 * s),
                    (cx - 0.13 * s, cy + 0.19 * s),
                    (cx + 0.20 * s, cy),
                ],
                col,
            );
        }
        HeroIcon::Algorithms => {
            // Three ascending crisp algorithm chart bars.
            let col = if dark { Color::hex(0x818cf8) } else { Color::hex(0x4f46e5) };
            let bw = 0.18 * s;
            let gap = 0.09 * s;
            let x0 = cx - (bw * 3.0 + gap * 2.0) * 0.5;
            let base = oy + 0.84 * s;
            for (i, &hf) in [0.34f32, 0.58, 0.72].iter().enumerate() {
                let bh = hf * s;
                c.fill_round_rect(
                    Rect::new(x0 + i as f32 * (bw + gap), base - bh, bw, bh),
                    (0.06 * s).max(1.0),
                    col.with_alpha(0.70 + i as f32 * 0.15),
                );
            }
        }
    }
}

fn hero_icon_button_width(ui: &mut Ui, label: &str) -> f32 {
    ui.text_width(label, 12.5, Font::Medium) + 46.0
}

fn hero_icon_button(ui: &mut Ui, r: Rect, label: &str, primary: bool, icon: HeroIcon) -> bool {
    let t = ui.theme.clone();
    let wid = ui.auto_id("hero-btn", label);
    let hover = ui.hover(r);
    let ht = ui.animate_hover(wid, hover);
    let pressed = hover && ui.input.down;

    let brand_accent = match icon {
        HeroIcon::HuggingFace => Color::hex(0xe09600),
        HeroIcon::Kaggle => Color::hex(0x20beff),
        _ => t.series,
    };

    let (bg, border, fg) = if primary {
        let base = if t.high_contrast && t.dark {
            t.series
        } else if t.dark {
            Color::hex(0x256abf)
        } else {
            t.series_strong
        };
        let mut bg = if ht > 0.0 { base.mix(Color::WHITE, 0.10 * ht) } else { base };
        if pressed {
            bg = bg.mix(t.ink, 0.08);
        }
        (bg, None, t.on_accent)
    } else {
        let base = if t.dark { Color::hex(0x1b2435) } else { t.page };
        let mut bg = if ht > 0.0 {
            base.mix(brand_accent, if t.dark { 0.16 } else { 0.09 } * ht)
        } else {
            base
        };
        if pressed {
            bg = bg.mix(t.ink, 0.06);
        }
        let bd_base = t.border.with_alpha(if t.dark { 0.85 } else { 0.90 });
        let bd = if ht > 0.0 {
            bd_base.mix(brand_accent.with_alpha(0.75), ht)
        } else {
            bd_base
        };
        let fg = if ht > 0.0 { t.ink } else { t.ink.mix(t.ink2, 0.12) };
        (bg, Some(bd), fg)
    };

    ui.canvas.fill_round_rect(r, 8.0, bg);
    if ui.theme.high_contrast {
        if let Some(bd) = border {
            ui.canvas.stroke_round_rect(r, 8.0, 1.0, bd);
        }
    }

    let icon_r = ui.at(r, 10.0, 18.0, r.y + (r.h - 18.0) * 0.5, 18.0);
    draw_hero_icon(ui.canvas, icon_r, icon, fg, primary, t.dark);
    let text_r = ui.at(r, 34.0, (r.w - 44.0).max(12.0), r.y, r.h);
    ui.label(text_r, label, 12.5, Font::Medium, fg);

    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, label, false)
}

#[derive(Clone, Copy)]
enum StarterKind {
    Hub(&'static str),
    AlphaFold(&'static str),
    Pdb(&'static str),
    Dataset(&'static str),
    Kaggle,
    Go(&'static str),
}

impl StarterKind {
    fn accent(self, palette: &[Color; 8], series: Color) -> Color {
        match self {
            StarterKind::Go("Start here" | "Tutorial" | "Algorithms") => series,
            StarterKind::Hub(_) | StarterKind::Dataset(_) => Color::hex(0xe09600),
            StarterKind::AlphaFold(_) | StarterKind::Pdb(_) => palette[3],
            StarterKind::Kaggle => Color::hex(0x20beff),
            StarterKind::Go(_) => palette[1],
        }
    }

    fn icon(self) -> HeroIcon {
        match self {
            StarterKind::Hub(_) | StarterKind::Dataset(_) => HeroIcon::HuggingFace,
            StarterKind::Kaggle => HeroIcon::Kaggle,
            StarterKind::AlphaFold(_) | StarterKind::Pdb(_) => HeroIcon::BioHelix,
            StarterKind::Go("Start here" | "Tutorial") => HeroIcon::Tutorial,
            StarterKind::Go("Algorithms") => HeroIcon::Algorithms,
            StarterKind::Go(_) => HeroIcon::Zoo,
        }
    }
}

const SIMPLE_STARTERS: [(&str, StarterKind, &str); 6] = [
    (mark("Start From Zero"), StarterKind::Go("Start here"), ""),
    (mark("1,041 Algorithms"), StarterKind::Go("Algorithms"), ""),
    (mark("HF Qwen2.5-0.5B"), StarterKind::Hub("Qwen/Qwen2.5-0.5B-Instruct"), "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    (mark("DeepMind AlphaFold p53"), StarterKind::AlphaFold("P04637"), "https://alphafold.ebi.ac.uk/entry/P04637"),
    (mark("Open from Kaggle…"), StarterKind::Kaggle, "https://www.kaggle.com"),
    (mark("Ready models"), StarterKind::Hub(""), "https://huggingface.co/models"),
];

const WELCOME_STARTERS: [(&str, StarterKind, &str); 13] = [
    (mark("HF Qwen2.5-0.5B"), StarterKind::Hub("Qwen/Qwen2.5-0.5B-Instruct"), "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    (mark("DeepMind AlphaFold p53"), StarterKind::AlphaFold("P04637"), "https://alphafold.ebi.ac.uk/entry/P04637"),
    (mark("DeepMind SigLIP"), StarterKind::Hub("google/siglip-base-patch16-224"), "https://huggingface.co/google/siglip-base-patch16-224"),
    (mark("DeepMind Flan-T5"), StarterKind::Hub("google/flan-t5-small"), "https://huggingface.co/google/flan-t5-small"),
    (mark("HF SmolLM2-360M"), StarterKind::Hub("HuggingFaceTB/SmolLM2-360M-Instruct"), "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"),
    (mark("HF MiniLM Embeddings"), StarterKind::Hub("sentence-transformers/all-MiniLM-L6-v2"), "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
    (mark("HF Whisper Tiny"), StarterKind::Hub("openai/whisper-tiny"), "https://huggingface.co/openai/whisper-tiny"),
    (mark("RCSB PDB 1UBQ"), StarterKind::Pdb("1UBQ"), "https://www.rcsb.org/structure/1UBQ"),
    (mark("HF Dataset · GSM8K"), StarterKind::Dataset("openai/gsm8k"), "https://huggingface.co/datasets/openai/gsm8k"),
    (mark("Open from Kaggle…"), StarterKind::Kaggle, "https://www.kaggle.com"),
    (mark("Ready models"), StarterKind::Hub(""), "https://huggingface.co/models"),
    (mark("Model Zoo"), StarterKind::Go("Model zoo"), ""),
    (mark("1,041 Algorithms"), StarterKind::Go("Algorithms"), ""),
];

/// Ready models (`crate::ready`) that work on a page: its label, repository and address.
fn ready_links_for(view_name: &'static str) -> Vec<(&'static str, &'static str, String)> {
    let shelves: &[&str] = match view_name {
        "Listen" => &["Turn speech into text", "Recognise a sound"],
        "Speak" => &["Read text aloud", "Make music"],
        "See" => &["Recognise a picture", "Match pictures and words"],
        "Generate" => &["Make a picture"],
        "Encode" => &["Understand a text", "Search by meaning"],
        "Text to text" => &["Translate", "Shorten a text"],
        "Forecast" => &["Predict the future"],
        "Live network" => &["Predict from a table", "Recognise a picture"],
        _ => &["Chat"],
    };
    let mut out = Vec::new();
    for s in shelves {
        out.extend(crate::ready::entries().filter(|(p, _)| p == s).take(5 / shelves.len()).map(|(_, e)| (e.name, e.repo, format!("https://huggingface.co/{}", e.repo))));
    }
    out
}

impl Studio {
    /// Generate (if needed) and open the built-in instant <1 MB Qwen2 demo transformer off the UI thread.
    pub(crate) fn open_demo_model(&mut self) {
        self.ctx.opening = Some(crate::open_demo());
    }

    pub(crate) fn welcome(&mut self, ui: &mut Ui, r: Rect) {
        enum Act {
            OpenFile,
            DemoModel,
            Hub,
            HubRepo(&'static str),
            Kaggle,
            Workflow(usize),
            Lesson(&'static str, bool),
            Personalise,
            Film,
            FilmSeen,
            BioAlphaFold(&'static str),
            BioPdb(&'static str),
            DatasetHub(&'static str),
            Go(&'static str),
            OpenRecent(String),
        }
        let advanced = self.ctx.settings.is_advanced();
        // Start a quiet one-time background scan of local Ollama / LM Studio / Hugging Face models
        // when Advanced mode is active (never during snapshots, probes, or tests).
        if advanced
            && !self.welcome_zoo_started
            && !self.in_snapshot
            && !cfg!(test)
            && std::env::var("MODELDIVE_FIRST_RUN").as_deref() != Ok("0")
            && std::env::var_os("MODELDIVE_STARTUP_PROBE").is_none()
        {
            self.welcome_zoo_started = true;
            self.welcome_zoo_stream = Some(crate::jobs::Stream::spawn(move |send, _p| {
                modeldive_analysis::zoo::scan(&[], &mut |e| send(e));
            }));
        }
        if let Some(s) = self.welcome_zoo_stream.as_mut() {
            let open_s = s.pump();
            self.welcome_zoo.append(&mut s.items);
            if !open_s {
                self.welcome_zoo_stream = None;
            }
        }
        let t = ui.theme.clone();
        let exp = self.ctx.settings.experience;
        let goal = self.ctx.settings.goal;
        let has_learn = self.ctx.settings.has_module(WorkspaceModule::Learn);
        let has_bio = self.ctx.settings.has_module(WorkspaceModule::Bio);
        let has_ai_tools = self.ctx.settings.has_module(WorkspaceModule::Run)
            || self.ctx.settings.has_module(WorkspaceModule::Inspect)
            || self.ctx.settings.has_module(WorkspaceModule::Build);
        let beginner_first = matches!(exp, Experience::Beginner | Experience::Learner) || goal == UserGoal::LearnAi;
        let show_learning_path = !advanced && has_learn && beginner_first;
        let recent_limit = self.ctx.settings.recent_limit;
        let lessons_done = learn::completed_count(&self.ctx.settings);
        let lesson_flags: [bool; 6] = std::array::from_fn(|i| self.ctx.settings.lesson_done(learn::LEARNING_PATH[i].id));
        let next_lesson = lesson_flags.iter().position(|&d| !d);
        let ordered_wf = super::workflows::ordered_for(exp, goal);
        let wf_shown_count = if advanced { ordered_wf.len() } else { 4 };

        let recent = clean_recent(&self.ctx.recent);
        let local_models: Vec<(String, String, String, String)> = if advanced {
            self.welcome_zoo
                .iter()
                .filter(|e| matches!(e.place.as_str(), "ollama" | "lmstudio" | "huggingface"))
                .take(4)
                .map(|e| {
                    let src = match e.place.as_str() {
                        "ollama" => "Ollama",
                        "lmstudio" => "LM Studio",
                        _ => "HF Cache",
                    }
                    .to_string();
                    (e.path.display().to_string(), e.name.clone(), src, crate::util::bytes(e.bytes as f64))
                })
                .collect()
        } else {
            Vec::new()
        };

        // Curated starter pills (tailored to active modules in Simple, full 12 in Advanced).
        let starters: Vec<(&'static str, StarterKind, &'static str)> = if advanced {
            WELCOME_STARTERS.to_vec()
        } else {
            let mut picked: Vec<_> = SIMPLE_STARTERS
                .iter()
                .copied()
                .filter(|&(_, kind, _)| match kind {
                    StarterKind::AlphaFold(_) | StarterKind::Pdb(_) => has_bio,
                    StarterKind::Go("Start here" | "Tutorial" | "Algorithms") => has_learn,
                    StarterKind::Hub(_) | StarterKind::Go("Model zoo") => has_ai_tools || has_learn,
                    StarterKind::Dataset(_) | StarterKind::Kaggle => has_bio || has_ai_tools,
                    _ => true,
                })
                .collect();
            if has_bio && !picked.iter().any(|p| matches!(p.1, StarterKind::Pdb(_))) {
                picked.push((mark("RCSB PDB 1UBQ"), StarterKind::Pdb("1UBQ"), "https://www.rcsb.org/structure/1UBQ"));
            }
            if picked.len() < 3 {
                SIMPLE_STARTERS.to_vec()
            } else {
                picked
            }
        };

        // People who had the app before the film existed are told about it once, quietly.
        let offer_film = self.ctx.settings.onboarding_done && !self.ctx.settings.film_seen;
        let mut act: Option<Act> = None;
        ui.scroll(id("welcome-scroll"), r, |ui, a| {
            let pad = if a.w < 460.0 { 16.0 } else { 24.0 };
            let col_w = 800.0f32.min((a.w - pad * 2.0).max(240.0)).min(a.w);
            let x0 = a.x + (a.w - col_w).max(0.0) * 0.5;
            let mut y = a.y + if a.w < 460.0 { 16.0 } else { 22.0 };

            if offer_film {
                let card = Rect::new(x0, y, col_w, 48.0);
                ui.canvas.fill_round_rect(card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
                let inner = card.pad(14.0, 8.0, 10.0, 8.0);
                let watch = tr("Watch");
                let later = tr("Not now");
                let (later_w, watch_w) = (ui.button_width(&later), ui.button_width(&watch).max(78.0));
                let (no, rest) = ui.trail(inner, later_w);
                let (yes, rest) = ui.trail(rest.pad(0.0, 0.0, 0.0, 0.0), watch_w + 8.0);
                let yes = Rect::new(yes.x + if ui.state.rtl { 8.0 } else { 0.0 }, yes.y, watch_w, yes.h);
                let text = tr_s("New: a short film that shows what you can do here.");
                let room = (rest.w - 10.0).max(60.0);
                let mut size = 13.0;
                while ui.text_width(text, size, Font::Medium) > room && size > 10.5 {
                    size -= 0.5;
                }
                let place = ui.at(rest, 0.0, room, rest.y, rest.h);
                ui.label(place, text, size, Font::Medium, t.ink);
                if ui.text_width(text, size, Font::Medium) > room {
                    ui.tooltip(place, text);
                }
                if ui.button(yes, &watch, modeldive_ui::ButtonKind::Normal) {
                    act = Some(Act::Film);
                }
                if ui.button(no, &later, modeldive_ui::ButtonKind::Ghost) {
                    act = Some(Act::FilmSeen);
                }
                y += 48.0 + 12.0;
            }

            // =========================================================================
            // 1. HERO ACTION CARD — unmistakable soft-tinted starting point
            // =========================================================================
            let hero_pad = if col_w < 420.0 { 14.0 } else { 20.0 };
            let hero_inner_w = (col_w - hero_pad * 2.0).max(160.0);
            let hero_title = if beginner_first && !advanced {
                tr_s("Understand AI from the inside out")
            } else {
                tr_s("Look inside a model")
            };
            let intro = if beginner_first && !advanced {
                tr_s("Start in seconds with the built-in offline Demo AI — watch how words become tokens, see live predictions, and explore 100+ visual ML lessons with zero setup.")
            } else {
                tr_s("Open any AI model file or folder — or try the built-in instant demo to explore live chat, attention, quantisation, and 3-D views right away.")
            };
            let intro_lines = ui.text.wrap(intro, hero_inner_w, 13.5, Font::Regular, ui.canvas.scale);
            let intro_lh = 13.5 * 1.5;
            let intro_h = intro_lines.len().max(1) as f32 * intro_lh;
            let hero_h = 16.0 + 32.0 + 6.0 + intro_h + 14.0 + 34.0 + 10.0 + 18.0 + 14.0;
            let hero_card = Rect::new(x0, y, col_w, hero_h);
            let hero_bg = if t.dark {
                Color::hex(0x131b29)
            } else {
                Color::hex(0xf3f7ff)
            };
            ui.canvas.fill_round_rect(hero_card, 14.0, hero_bg);
            ui.canvas.stroke_round_rect(
                hero_card,
                14.0,
                1.0,
                t.series.with_alpha(if t.dark { 0.30 } else { 0.22 }),
            );
            let h_in = Rect::new(hero_card.x + hero_pad, hero_card.y + 16.0, hero_inner_w, hero_h - 30.0);

            // Hero header row: bold title + info ? + quiet trailing Personalise pill.
            let pers_lbl = tr("Personalise");
            let pers_w = (ui.text_width(&pers_lbl, 11.5, Font::Medium) + 34.0).clamp(90.0, 162.0);
            let show_pers = h_in.w >= 360.0;
            // The film: with its name where there is room, else only the play sign.
            let film_lbl = tr("Watch the film");
            let film_full = ui.text_width(&film_lbl, 11.5, Font::Medium) + 34.0;
            let film_w = if h_in.w >= 560.0 { film_full } else { 28.0 };
            let max_title_w = (h_in.w - 26.0 - film_w - 8.0 - if show_pers { pers_w + 10.0 } else { 0.0 }).max(110.0);
            let mut title_size = if col_w < 420.0 { 19.5 } else { 22.5 };
            while title_size > 14.5 && ui.text_width(hero_title, title_size, Font::Bold) > max_title_w {
                title_size -= 0.5;
            }
            let title_w = ui.text_width(hero_title, title_size, Font::Bold).min(max_title_w);
            ui.label(ui.at(h_in, 0.0, title_w + 4.0, h_in.y, 30.0), hero_title, title_size, Font::Bold, t.ink);
            crate::components::help::info(
                ui,
                ui.at(h_in, title_w + 8.0, 16.0, h_in.y + 7.0, 16.0),
                hero_title,
                || {
                    lang::shortcuts(&lang::tr(
                        "### Getting Started\n- **Open a model…**: Memory-maps local `GGUF`, `Safetensors`, `ONNX`, `PyTorch`, `MLX`, or `CoreML` files in milliseconds.\n- **Try Demo Model (Instant)**: Generates a real 4-layer Transformer (<1 MB) offline in 0.1 s so every view works right away.\n- **What do you want to do?**: Pick any goal to launch a step-by-step guided strip across the exact views you need.\n> Press `⌘K` anytime to jump to any tool by typing plain English, or `⌘V` to paste a Hugging Face URL.",
                    ))
                },
            );
            {
                let right = if show_pers { pers_w + 8.0 } else { 0.0 };
                let fr = ui.at(h_in, h_in.w - right - film_w, film_w, h_in.y + 2.0, 26.0);
                let over = ui.hover(fr);
                let ink = if over { t.series_strong } else { t.ink2 };
                ui.canvas.fill_round_rect(fr, 7.0, if over { t.series.with_alpha(0.16) } else { t.page });
                ui.canvas.stroke_round_rect(fr, 7.0, 1.0, if over { t.series.with_alpha(0.55) } else { t.border });
                let sign = ui.at(fr, 8.0, 12.0, fr.y + 7.0, 12.0);
                ui.canvas.fill_triangle([(sign.x + 2.0, sign.y + 0.5), (sign.x + 2.0, sign.y + 11.5), (sign.x + 11.0, sign.y + 6.0)], ink);
                if film_w > 28.0 {
                    ui.label(ui.at(fr, 25.0, fr.w - 31.0, fr.y, fr.h), &film_lbl, 11.5, Font::Medium, ink);
                }
                if over {
                    ui.set_cursor(Cursor::Hand);
                    ui.tooltip(fr, tr("A short film that shows what you can do here"));
                }
                if ui.clicked(fr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, fr, &film_lbl, false) {
                    act = Some(Act::Film);
                }
            }
            if show_pers {
                let pr = ui.at(h_in, h_in.w - pers_w, pers_w, h_in.y + 2.0, 26.0);
                let phov = ui.hover(pr);
                let pfg = if phov { t.series_strong } else { t.ink2 };
                ui.canvas.fill_round_rect(pr, 7.0, if phov { t.series.with_alpha(0.16) } else { t.page });
                ui.canvas.stroke_round_rect(pr, 7.0, 1.0, if phov { t.series.with_alpha(0.55) } else { t.border });
                if phov {
                    ui.set_cursor(Cursor::Hand);
                    ui.tooltip(pr, trf("Current profile: {} · {} — click to re-run setup", &[&tr(exp.short()), &tr(goal.short())]));
                }
                let pir = ui.at(pr, 8.0, 13.0, pr.y + (pr.h - 13.0) * 0.5, 13.0);
                draw_hero_icon(ui.canvas, pir, HeroIcon::Personalise, pfg, false, t.dark);
                ui.label(ui.at(pr, 25.0, (pr.w - 31.0).max(20.0), pr.y, pr.h), &pers_lbl, 11.5, Font::Medium, pfg);
                if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, &pers_lbl, false) {
                    act = Some(Act::Personalise);
                }
            }

            // Breathable subtitle with comfortable 1.5x line height.
            let sub_top = h_in.y + 38.0;
            for (i, line) in intro_lines.iter().enumerate() {
                ui.label(Rect::new(h_in.x, sub_top + i as f32 * intro_lh, h_in.w, intro_lh), line, 13.5, Font::Regular, t.ink2);
            }

            // Single-line horizontally scrollable primary action strip with crisp brand & action icons.
            let by = sub_top + intro_h + 14.0;
            let open_l = tr_s("Open a model…");
            let demo_l = tr_s("Try Demo Model (Instant)");
            let hf = tr_s("Open from Hugging Face…");
            let kg = tr_s("Open from Kaggle…");
            let hero_btns: [(&str, bool, HeroIcon, u8); 4] = if beginner_first && !advanced {
                [
                    (demo_l, true, HeroIcon::PlayDemo, 0),
                    (open_l, false, HeroIcon::Folder, 1),
                    (hf, false, HeroIcon::HuggingFace, 2),
                    (kg, false, HeroIcon::Kaggle, 3),
                ]
            } else {
                [
                    (open_l, true, HeroIcon::Folder, 1),
                    (demo_l, false, HeroIcon::PlayDemo, 0),
                    (hf, false, HeroIcon::HuggingFace, 2),
                    (kg, false, HeroIcon::Kaggle, 3),
                ]
            };
            let hero_widths: [f32; 4] = [
                hero_icon_button_width(ui, hero_btns[0].0),
                hero_icon_button_width(ui, hero_btns[1].0),
                hero_icon_button_width(ui, hero_btns[2].0),
                hero_icon_button_width(ui, hero_btns[3].0),
            ];
            let hero_total_w = hero_widths.iter().sum::<f32>() + 24.0;
            let btn_strip_r = Rect::new(h_in.x, by, h_in.w, 34.0);
            crate::components::hstrip(ui, id("welcome-hero-btns"), btn_strip_r, hero_total_w, hero_bg, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for (i, &(lbl, primary, icon, tag)) in hero_btns.iter().enumerate() {
                    let w = hero_widths[i];
                    let br = ui.at(sr, ox - sx, w, sr.y, 34.0);
                    if hero_icon_button(ui, br, lbl, primary, icon) {
                        act = Some(match tag {
                            0 => Act::DemoModel,
                            1 => Act::OpenFile,
                            2 => Act::Hub,
                            _ => Act::Kaggle,
                        });
                    }
                    ox += w + 8.0;
                }
            });

            let tip_y = by + 44.0;
            ui.label(
                ui.at(h_in, 0.0, h_in.w, tip_y, 18.0),
                &lang::shortcuts(tr_s("Drop a model or .modeldive.json bundle, or press ⌘V to paste any Hugging Face URL")),
                11.5,
                Font::Regular,
                t.muted,
            );
            y += hero_h + 18.0;

            // The newest thing the app can do: the open model (or a small one) in pieces.
            let moment = if ui.state.reduced_motion || self.in_snapshot || ui.input.time <= 0.001 { 2.2 } else { ui.input.time as f32 };
            if mindbreaker_card(ui, Rect::new(x0, y, col_w, MINDBREAKER_H), moment) {
                act = Some(Act::Lesson("Mindbreaker", true));
            }
            y += MINDBREAKER_H + 18.0;

            // =========================================================================
            // 2. STEP-BY-STEP LEARNING PATH CARD — live animated motion graphics + icons
            // =========================================================================
            let reduced = ui.state.reduced_motion;
            let anim_t = if reduced || self.in_snapshot || ui.input.time <= 0.001 {
                1.35
            } else {
                ui.input.time as f32
            };
            if show_learning_path {
                if !reduced && !self.in_snapshot {
                    // Throttle passive Learning Path icon animations to ~20 fps via `next_wake`
                    // instead of `animating = true` (120 Hz continuous CPU burn while idle).
                    ui.state.next_wake = Some(ui.state.next_wake.map_or(0.05, |w| w.min(0.05)));
                }
                let row_h = 54.0;
                let row_gap = 6.0;
                let n_steps = learn::LEARNING_PATH.len();
                let card_h = 16.0 + 26.0 + 8.0 + 5.0 + 12.0 + n_steps as f32 * row_h + (n_steps.saturating_sub(1)) as f32 * row_gap + 14.0;
                let card = Rect::new(x0, y, col_w, card_h);
                let card_bg = if t.dark { Color::hex(0x141923) } else { t.page };
                ui.canvas.fill_round_rect(card, 14.0, card_bg);
                ui.canvas.stroke_round_rect(card, 14.0, 1.0, t.border);

                let hdr_y = card.y + 15.0;
                let hdr_icon = ui.at(card, 18.0, 24.0, hdr_y, 24.0);
                draw_learning_header_icon(ui.canvas, hdr_icon, anim_t, t.series, t.dark);
                let hdr_lbl = tr("Start learning ML & AI — step by step");
                let prog_lbl = trf("{} / {} completed", &[&lessons_done, &n_steps]);
                let prog_w = ui.text_width(&prog_lbl, 11.5, Font::Bold) + 18.0;
                ui.label(ui.at(card, 50.0, (card.w - prog_w - 74.0).max(80.0), hdr_y + 1.0, 22.0), &hdr_lbl, 14.0, Font::Bold, t.ink);
                let prog_col = if lessons_done == n_steps { t.good } else { t.series_strong };
                let prog_pill = ui.at(card, card.w - prog_w - 18.0, prog_w, hdr_y + 1.0, 22.0);
                ui.canvas.fill_round_rect(prog_pill, 11.0, prog_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                ui.label_center(prog_pill, &prog_lbl, 11.5, Font::Bold, prog_col);

                // Clean slim progress track.
                let bar = Rect::new(card.x + 18.0, hdr_y + 31.0, (card.w - 36.0).max(40.0), 5.0);
                ui.canvas.fill_round_rect(bar, 2.5, t.wash);
                let fill_k = lessons_done as f32 / n_steps as f32;
                if fill_k > 0.0 {
                    ui.canvas.fill_round_rect(ui.at(bar, 0.0, bar.w * fill_k, bar.y, bar.h), 2.5, t.good);
                }

                let step_accents = [t.series, t.palette[2], t.palette[3], t.palette[1], t.palette[4], t.palette[5]];
                let mut ly = bar.bottom() + 12.0;
                let arrow_s = if ui.state.rtl { "←" } else { "→" };
                for (i, lesson) in learn::LEARNING_PATH.iter().enumerate() {
                    let done = lesson_flags[i];
                    let is_next = next_lesson == Some(i);
                    let accent = step_accents[i % step_accents.len()];
                    let row = Rect::new(card.x + 12.0, ly, card.w - 24.0, row_h);
                    let hov = ui.hover(row);
                    if is_next {
                        ui.canvas.fill_round_rect(row, 10.0, accent.with_alpha(if hov { if t.dark { 0.20 } else { 0.12 } } else if t.dark { 0.14 } else { 0.07 }));
                        ui.canvas.stroke_round_rect(row, 10.0, 1.0, accent.with_alpha(if hov { 0.65 } else { 0.40 }));
                    } else if hov {
                        ui.canvas.fill_round_rect(row, 10.0, accent.with_alpha(if t.dark { 0.12 } else { 0.055 }));
                        ui.canvas.stroke_round_rect(row, 10.0, 1.0, accent.with_alpha(0.42));
                    } else {
                        ui.canvas.fill_round_rect(row, 10.0, t.surface.with_alpha(if t.dark { 0.55 } else { 0.65 }));
                        ui.canvas.stroke_round_rect(row, 10.0, 1.0, t.border.with_alpha(0.55));
                    }
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }

                    // Leading live animated mini motion-graphic thumbnail (48x38) illustrating the concept!
                    let thumb = ui.at(row, 9.0, 48.0, row.y + (row.h - 38.0) * 0.5, 38.0);
                    draw_lesson_motion(ui.canvas, thumb, (i + 5) % 6, anim_t, accent, &t.palette, is_next || hov, t.dark);

                    // Trailing cue: prominent "Start →" pill on active next step (with gentle pulse glide), green "Done" pill on completed, chevron on upcoming.
                    let trail_w = if is_next {
                        let lbl = format!("{} {arrow_s}", if i == 0 { tr("Start") } else { tr("Continue") });
                        let pw = (ui.text_width(&lbl, 11.5, Font::Bold) + 18.0).clamp(68.0, 114.0);
                        if row.w > 280.0 {
                            let nudge = if reduced { 0.0 } else { pulse(anim_t, 2.0) * 2.0 };
                            let pr = ui.at(row, row.w - pw - 10.0 + if hov { nudge } else { 0.0 }, pw, row.y + (row.h - 26.0) * 0.5, 26.0);
                            ui.canvas.fill_round_rect(pr, 7.0, accent);
                            ui.label_center(pr, &lbl, 11.5, Font::Bold, Color::WHITE);
                            pw + 20.0
                        } else {
                            14.0
                        }
                    } else if done {
                        let lbl = tr("Done");
                        let pw = (ui.text_width(&lbl, 11.0, Font::Bold) + 16.0).clamp(48.0, 88.0);
                        if row.w > 260.0 {
                            let pr = ui.at(row, row.w - pw - 10.0, pw, row.y + (row.h - 22.0) * 0.5, 22.0);
                            ui.canvas.fill_round_rect(pr, 11.0, t.good.with_alpha(if t.dark { 0.22 } else { 0.14 }));
                            ui.label_center(pr, &lbl, 11.0, Font::Bold, t.good);
                            pw + 20.0
                        } else {
                            14.0
                        }
                    } else {
                        let ch_r = ui.at(row, row.w - 24.0, 14.0, row.y + (row.h - 14.0) * 0.5, 14.0);
                        let ccx = ch_r.x + 7.0;
                        let ccy = ch_r.y + 7.0;
                        let ccol = if hov { accent } else { t.muted.with_alpha(0.65) };
                        if ui.state.rtl {
                            ui.canvas.line(ccx + 2.0, ccy - 3.8, ccx - 2.0, ccy, 1.4, ccol);
                            ui.canvas.line(ccx - 2.0, ccy, ccx + 2.0, ccy + 3.8, 1.4, ccol);
                        } else {
                            ui.canvas.line(ccx - 2.0, ccy - 3.8, ccx + 2.0, ccy, 1.4, ccol);
                            ui.canvas.line(ccx + 2.0, ccy, ccx - 2.0, ccy + 3.8, 1.4, ccol);
                        }
                        30.0
                    };

                    // Crisp 2-line step header: small step number / check badge + bold title on line 1, clear explanation on line 2.
                    let content_x = 67.0;
                    let text_w = (row.w - content_x - trail_w).max(60.0);
                    let badge = ui.at(row, content_x, 18.0, row.y + 8.0, 18.0);
                    let bcx = badge.x + 9.0;
                    let bcy = badge.y + 9.0;
                    if done {
                        ui.canvas.fill_circle(bcx, bcy, 8.5, t.good.with_alpha(if t.dark { 0.28 } else { 0.16 }));
                        ui.canvas.polyline(&[(bcx - 3.2, bcy + 0.2), (bcx - 0.6, bcy + 2.8), (bcx + 3.6, bcy - 2.4)], 1.6, t.good);
                    } else if is_next || hov {
                        ui.canvas.fill_circle(bcx, bcy, 8.5, accent);
                        ui.label_center(badge, &lesson.step.to_string(), 10.0, Font::Bold, Color::WHITE);
                    } else {
                        ui.canvas.fill_circle(bcx, bcy, 8.5, accent.with_alpha(if t.dark { 0.20 } else { 0.12 }));
                        ui.label_center(badge, &lesson.step.to_string(), 10.0, Font::Bold, accent);
                    }

                    let ltitle = tr(lesson.title);
                    let lsum = tr(lesson.summary);
                    let r_title = ui.at(row, content_x + 24.0, (text_w - 24.0).max(40.0), row.y + 8.0, 18.0);
                    let r_sum = ui.at(row, content_x, text_w, row.y + 29.0, 17.0);
                    ui.canvas.push_clip(r_title);
                    ui.label(
                        r_title,
                        &ltitle,
                        13.0,
                        if is_next { Font::Bold } else { Font::Medium },
                        if done { t.ink2 } else { t.ink },
                    );
                    ui.canvas.pop_clip();
                    ui.canvas.push_clip(r_sum);
                    ui.label(r_sum, &lsum, 11.5, Font::Regular, if is_next { t.ink2 } else { t.muted });
                    ui.canvas.pop_clip();
                    if hov {
                        ui.tooltip(row, lsum);
                    }
                    if ui.clicked(row) | ui.a11y_control(modeldive_ui::a11y::Role::Button, row, &ltitle, done) {
                        act = Some(Act::Lesson(lesson.view, lesson.needs_model));
                    }
                    ly += row_h + row_gap;
                }
                y += card_h + 18.0;
            }

            // =========================================================================
            // 3. COLOR-CODED GOAL CARDS ("What do you want to do?")
            // =========================================================================
            ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("What do you want to do?").to_uppercase(), 11.0, Font::Bold, t.muted);
            y += 22.0;

            let wf_cols = if col_w >= 480.0 { 2 } else { 1 };
            let wgap = 10.0;
            let ww = if wf_cols == 2 { (col_w - wgap) * 0.5 } else { col_w };
            let mut max_sum_h = 34.0f32;
            for &wf_i in ordered_wf.iter().take(wf_shown_count) {
                let wf = &super::workflows::WORKFLOWS[wf_i];
                let lines = ui.text.wrap(tr_s(wf.summary), (ww - 28.0).max(60.0), 12.0, Font::Regular, ui.canvas.scale);
                max_sum_h = max_sum_h.max(lines.len().max(1) as f32 * 17.5);
            }
            let wf_card_h = (12.0 + 26.0 + 8.0 + max_sum_h + 12.0).ceil();
            let wf_rows = wf_shown_count.div_ceil(wf_cols);
            let wf_accents = [t.series, t.palette[2], t.palette[1], t.palette[3], t.palette[4], t.palette[5]];
            let grid_r = Rect::new(x0, y, col_w, wf_rows as f32 * wf_card_h + (wf_rows.saturating_sub(1)) as f32 * wgap);

            for (pos, &wf_idx) in ordered_wf.iter().take(wf_shown_count).enumerate() {
                let wf = &super::workflows::WORKFLOWS[wf_idx];
                let col = if wf_cols == 2 { pos % 2 } else { 0 };
                let row = if wf_cols == 2 { pos / 2 } else { pos };
                let wr = ui.at(grid_r, col as f32 * (ww + wgap), ww, y + row as f32 * (wf_card_h + wgap), wf_card_h);
                let accent = wf_accents[pos % wf_accents.len()];
                let whov = ui.hover(wr);
                ui.canvas.fill_round_rect(
                    wr,
                    12.0,
                    if whov { accent.with_alpha(if t.dark { 0.14 } else { 0.06 }) } else { t.surface },
                );
                ui.canvas.stroke_round_rect(
                    wr,
                    12.0,
                    1.0,
                    if whov { accent.with_alpha(0.55) } else { t.border },
                );
                if whov {
                    ui.set_cursor(Cursor::Hand);
                }

                // Top header inside card: colored 26x26 vector icon badge + bold title + hover arrow.
                let icon_r = ui.at(wr, 13.0, 26.0, wr.y + 12.0, 26.0);
                ui.canvas.fill_round_rect(icon_r, 7.0, accent.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                if whov && !reduced && !self.in_snapshot {
                    ui.state.animating = true;
                }
                draw_workflow_icon(ui.canvas, icon_r, wf_idx, accent, anim_t, whov && !reduced);

                let wt = tr_s(wf.title);
                let ws = tr_s(wf.summary);
                let title_r = ui.at(wr, 46.0, (wr.w - 66.0).max(40.0), wr.y + 12.0, 26.0);
                ui.canvas.push_clip(title_r);
                ui.label(title_r, wt, 13.5, Font::Bold, if whov { accent } else { t.ink });
                ui.canvas.pop_clip();

                if whov {
                    let ar = ui.at(wr, wr.w - 22.0, 16.0, wr.y + 12.0, 26.0);
                    ui.label_center(ar, if ui.state.rtl { "←" } else { "→" }, 13.0, Font::Bold, accent);
                }

                // Breathable description underneath with comfortable 1.45x line height.
                let sum_lines = ui.text.wrap(ws, (wr.w - 28.0).max(40.0), 12.0, Font::Regular, ui.canvas.scale);
                for (li, line) in sum_lines.iter().take(3).enumerate() {
                    ui.label(
                        ui.at(wr, 14.0, (wr.w - 28.0).max(40.0), wr.y + 45.0 + li as f32 * 17.5, 17.5),
                        line,
                        12.0,
                        Font::Regular,
                        t.ink2,
                    );
                }
                if ui.clicked(wr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, wr, wt, false) {
                    act = Some(Act::Workflow(wf_idx));
                }
            }
            y += grid_r.h + 18.0;

            // The engines the app is made of, each with the page where it works.
            ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Eight engines, all our own").to_uppercase(), 11.0, Font::Bold, t.muted);
            y += 22.0;
            let e_cols = if col_w >= 720.0 { 4 } else if col_w >= 430.0 { 2 } else { 1 };
            let ew = (col_w - wgap * (e_cols as f32 - 1.0)) / e_cols as f32;
            let texts: Vec<Vec<String>> = ENGINES.iter().map(|e| ui.text.wrap(tr_s(e.what), (ew - 28.0).max(60.0), 11.5, Font::Regular, ui.canvas.scale)).collect();
            let eh = 46.0 + texts.iter().map(Vec::len).max().unwrap_or(2) as f32 * 16.0 + 10.0;
            for (i, e) in ENGINES.iter().enumerate() {
                let (col, row) = (i % e_cols, i / e_cols);
                let er = ui.at(Rect::new(x0, y, col_w, eh), col as f32 * (ew + wgap), ew, y + row as f32 * (eh + wgap), eh);
                let accent = t.palette[i % t.palette.len()];
                let hov = ui.hover(er);
                ui.canvas.fill_round_rect(er, 12.0, if hov { accent.with_alpha(if t.dark { 0.14 } else { 0.07 }) } else { t.surface });
                ui.canvas.stroke_round_rect(er, 12.0, 1.0, if hov { accent.with_alpha(0.6) } else { t.border });
                let tile = ui.at(er, 12.0, 26.0, er.y + 11.0, 26.0);
                ui.canvas.fill_round_rect(tile, 7.0, accent.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                super::icons::draw_for_view(ui, e.view, tile.inset(6.0), accent);
                let title = tr_s(e.title);
                ui.label(ui.at(er, 45.0, er.w - 55.0, er.y + 11.0, 26.0), title, 13.0, Font::Bold, if hov { accent } else { t.ink });
                for (k, line) in texts[i].iter().enumerate() {
                    ui.label(ui.at(er, 14.0, er.w - 28.0, er.y + 44.0 + k as f32 * 16.0, 16.0), line, 11.5, Font::Regular, t.ink2);
                }
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(er) | ui.a11y_control(modeldive_ui::a11y::Role::Button, er, title, false) {
                    act = Some(Act::Lesson(e.page(self.ctx.model.as_ref().map(|m| m.kind)), e.model));
                }
            }
            y += ENGINES.len().div_ceil(e_cols) as f32 * (eh + wgap) - wgap + 18.0;

            // =========================================================================
            // 4. READY LINKS & INSTANT DEMOS — strictly ONE horizontally scrollable line!
            // =========================================================================
            ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Ready links & instant demos").to_uppercase(), 11.0, Font::Bold, t.muted);
            y += 24.0;
            let starter_tag = |kind: StarterKind| -> &'static str {
                match kind {
                    StarterKind::Go(_) => "Instant",
                    StarterKind::AlphaFold(_) | StarterKind::Pdb(_) => "~1 MB ↓",
                    StarterKind::Hub(repo) if repo.contains("0.5B") || repo.contains("flan-t5") => "~1 GB ↓",
                    StarterKind::Hub(repo) if repo.contains("360M") || repo.contains("siglip") => "~700 MB ↓",
                    StarterKind::Hub(_) | StarterKind::Dataset(_) => "HF ↓",
                    StarterKind::Kaggle => "Web",
                }
            };
            let starter_widths: Vec<f32> = starters
                .iter()
                .map(|&(raw_label, kind, _)| {
                    let tag = starter_tag(kind);
                    ui.text_width(tr_s(raw_label), 12.0, Font::Medium) + ui.text_width(tag, 10.0, Font::Regular) + 52.0
                })
                .collect();
            let starter_total_w: f32 = starter_widths.iter().sum::<f32>() + (starters.len().saturating_sub(1)) as f32 * 8.0;
            let strip_r = Rect::new(x0, y, col_w, 32.0);
            crate::components::hstrip(ui, id("welcome-starters"), strip_r, starter_total_w, t.page, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for (&(raw_label, kind, tip), &w) in starters.iter().zip(&starter_widths) {
                    let label = tr_s(raw_label);
                    let tag = starter_tag(kind);
                    let tag_w = ui.text_width(tag, 10.0, Font::Regular) + 10.0;
                    let lr = ui.at(sr, ox - sx, w, sr.y + 1.0, 30.0);
                    let lhov = ui.hover(lr);
                    let accent_col = kind.accent(&t.palette, t.series);
                    ui.canvas.fill_round_rect(
                        lr,
                        8.0,
                        if lhov { accent_col.with_alpha(if t.dark { 0.20 } else { 0.10 }) } else { t.surface },
                    );
                    ui.canvas.stroke_round_rect(
                        lr,
                        8.0,
                        1.0,
                        if lhov { accent_col.with_alpha(0.55) } else { t.border },
                    );
                    let icon_r = ui.at(lr, 8.0, 15.0, lr.y + (lr.h - 15.0) * 0.5, 15.0);
                    draw_hero_icon(ui.canvas, icon_r, kind.icon(), accent_col, false, t.dark);
                    ui.label(
                        ui.at(lr, 28.0, (lr.w - 36.0 - tag_w).max(16.0), lr.y, lr.h),
                        label,
                        12.0,
                        Font::Medium,
                        if lhov { t.ink } else { t.ink2 },
                    );
                    let tag_r = ui.at(lr, lr.w - tag_w - 6.0, tag_w, lr.y + 6.0, 18.0);
                    ui.canvas.fill_round_rect(tag_r, 5.0, t.wash.with_alpha(if t.dark { 0.9 } else { 0.75 }));
                    ui.label_center(tag_r, tag, 10.0, Font::Regular, t.muted);
                    if lhov {
                        ui.set_cursor(Cursor::Hand);
                        if !tip.is_empty() {
                            ui.tooltip(lr, tip);
                        }
                    }
                    if ui.clicked(lr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, lr, label, false) {
                        act = Some(match kind {
                            StarterKind::Hub(repo) => Act::HubRepo(repo),
                            StarterKind::AlphaFold(acc) => Act::BioAlphaFold(acc),
                            StarterKind::Pdb(pdb_id) => Act::BioPdb(pdb_id),
                            StarterKind::Dataset(ds) => Act::DatasetHub(ds),
                            StarterKind::Kaggle => Act::Kaggle,
                            StarterKind::Go(target) => Act::Go(target),
                        });
                    }
                    ox += w + 8.0;
                }
            });
            y += 32.0;

            // =========================================================================
            // 5. FOUND ON THIS COMPUTER (Advanced) — crisp rounded list card
            // =========================================================================
            let shown_local = local_models.len();
            if shown_local > 0 {
                y += 24.0;
                ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Found on this computer").to_uppercase(), 11.0, Font::Bold, t.muted);
                y += 22.0;
                let row_h = 38.0;
                let list_card = Rect::new(x0, y, col_w, shown_local as f32 * row_h + 8.0);
                ui.canvas.fill_round_rect(list_card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(list_card, 12.0, 1.0, t.border);
                let mut ry = list_card.y + 4.0;
                for (idx, (raw, name, src, size_s)) in local_models.iter().enumerate() {
                    if idx > 0 {
                        ui.canvas.fill_rect(Rect::new(list_card.x + 14.0, ry, list_card.w - 28.0, 1.0), t.border.with_alpha(0.45));
                    }
                    let row = Rect::new(list_card.x + 4.0, ry + 1.0, list_card.w - 8.0, row_h - 2.0);
                    if ui.hover(row) {
                        ui.canvas.fill_round_rect(row, 8.0, t.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let sw = ui.text_width(size_s, 11.5, Font::Regular) + 8.0;
                    let bw = ui.text_width(src, 10.5, Font::Medium) + 16.0;
                    let name_w = (row.w - sw - bw - 36.0).max(80.0);
                    let nr = ui.at(row, 12.0, name_w, row.y, row.h);
                    ui.canvas.push_clip(nr);
                    ui.label(nr, name, 13.0, Font::Medium, t.ink);
                    ui.canvas.pop_clip();
                    let br = ui.at(row, row.w - sw - bw - 16.0, bw, row.y + (row.h - 20.0) * 0.5, 20.0);
                    ui.badge(br.x, br.y, src, t.series_strong);
                    ui.label_right(ui.at(row, row.w - sw - 10.0, sw, row.y, row.h), size_s, 11.5, Font::Regular, t.muted);
                    ui.tooltip(row, raw.clone());
                    if ui.clicked(row) {
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    ry += row_h;
                }
                y += list_card.h;
            }

            // =========================================================================
            // 6. RECENT MODELS — crisp rounded card with format tags & clean paths
            // =========================================================================
            let shown_recent = recent.len().min(recent_limit).min(if advanced { 8 } else { 5 });
            if shown_recent > 0 {
                y += 24.0;
                ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Recent").to_uppercase(), 11.0, Font::Bold, t.muted);
                y += 22.0;
                let row_h = 38.0;
                let list_card = Rect::new(x0, y, col_w, shown_recent as f32 * row_h + 8.0);
                ui.canvas.fill_round_rect(list_card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(list_card, 12.0, 1.0, t.border);
                let mut ry = list_card.y + 4.0;
                let name_col = (list_card.w * 0.34).clamp(110.0, 210.0);
                for (idx, (raw, name, display)) in recent.iter().take(shown_recent).enumerate() {
                    if idx > 0 {
                        ui.canvas.fill_rect(Rect::new(list_card.x + 14.0, ry, list_card.w - 28.0, 1.0), t.border.with_alpha(0.45));
                    }
                    let row = Rect::new(list_card.x + 4.0, ry + 1.0, list_card.w - 8.0, row_h - 2.0);
                    let hov = ui.hover(row);
                    if hov {
                        ui.canvas.fill_round_rect(row, 8.0, t.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let (tag, tag_col) = recent_tag(raw, &t.palette, t.series);
                    let tag_w = (ui.text_width(tag, 10.0, Font::Bold) + 14.0).max(46.0);
                    let tag_r = ui.at(row, 10.0, tag_w, row.y + (row.h - 20.0) * 0.5, 20.0);
                    ui.canvas.fill_round_rect(tag_r, 5.0, tag_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                    ui.label_center(tag_r, tag, 10.0, Font::Bold, tag_col);

                    let name_x = 18.0 + tag_w;
                    let nr = ui.at(row, name_x, name_col, row.y, row.h);
                    ui.canvas.push_clip(nr);
                    ui.label(nr, name, 13.0, Font::Medium, if hov { t.series_strong } else { t.ink });
                    ui.canvas.pop_clip();

                    let path_x = name_x + name_col + 10.0;
                    let path_w = (row.w - path_x - 12.0).max(40.0);
                    if path_w >= 60.0 {
                        let shown = fit_path(ui, display, path_w);
                        let pr = ui.at(row, path_x, path_w, row.y, row.h);
                        ui.canvas.push_clip(pr);
                        ui.label(pr, &shown, 11.5, Font::Regular, t.muted);
                        ui.canvas.pop_clip();
                    }
                    ui.tooltip(row, raw.clone());
                    if ui.clicked(row) {
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    ry += row_h;
                }
                y += list_card.h;
            }
            (y + 32.0 - a.y).max(0.0)
        });
        match act {
            Some(Act::OpenFile) => modeldive_ui::request_open(true),
            Some(Act::DemoModel) => {
                self.open_demo_model();
                self.go(crate::workspace::Target { view: "Live".into(), run: true, ..Default::default() });
            }
            Some(Act::Hub) => self.open_hub(""),
            Some(Act::HubRepo(repo)) => self.open_hub(repo),
            Some(Act::Kaggle) => self.open_kaggle_browser(""),
            Some(Act::Workflow(idx)) => self.start_workflow(idx),
            Some(Act::Lesson(view, needs_model)) => {
                if needs_model && self.ctx.model.is_none() && self.ctx.opening.is_none() {
                    self.open_demo_model();
                }
                self.go(Target { view: view.into(), ..Default::default() });
            }
            Some(Act::Personalise) => self.open_onboarding(),
            Some(Act::Film) => super::film::request_play(),
            Some(Act::FilmSeen) => self.ctx.settings.film_seen = true,
            Some(Act::BioAlphaFold(acc)) => {
                self.go(Target {
                    view: "Bioinformatics".into(),
                    action: Some(("alphafold".into(), modeldive_core::obj! { "uniprot" => acc })),
                    ..Default::default()
                });
            }
            Some(Act::BioPdb(pdb_id)) => {
                self.go(Target {
                    view: "Bioinformatics".into(),
                    action: Some(("pdb".into(), modeldive_core::obj! { "id" => pdb_id })),
                    ..Default::default()
                });
            }
            Some(Act::DatasetHub(ds)) => {
                self.go(Target {
                    view: "Data".into(),
                    action: Some(("open_hf_dataset".into(), modeldive_core::obj! { "repo" => ds })),
                    ..Default::default()
                });
            }
            Some(Act::Go(view)) => self.go(Target { view: view.into(), ..Default::default() }),
            Some(Act::OpenRecent(raw)) => self.ctx.opening = Some(open(PathBuf::from(raw))),
            None => {}
        }
    }

    /// Shown when a user opens a model-specific view before loading any model.
    /// Explains what the view does and offers instant 1-click Demo Model, Open, Hugging Face,
    /// Kaggle, Model Zoo, and recent models on clean single-line scrollable strips.
    pub(crate) fn model_needed(&mut self, ui: &mut Ui, r: Rect, name: &'static str, hint: &'static str, pane: &str) {
        enum Act {
            DemoModel,
            OpenFile,
            Hub,
            HubRepo(&'static str),
            Kaggle,
            Zoo,
            OpenRecent(String),
        }
        let t = ui.theme.clone();
        let disp_name = super::sidebar::display_name(name);
        let body = crate::components::header::header(ui, r, tr_s(disp_name), tr_s(hint));
        let recent = clean_recent(&self.ctx.recent);
        let ready = ready_links_for(name);
        let mut act: Option<Act> = None;
        let scroll_id = id(&format!("model-needed-scroll-{pane}"));
        ui.scroll(scroll_id, body, |ui, a| {
            let pad = if a.w < 460.0 { 4.0 } else { 8.0 };
            let col_w = 960.0f32.min((a.w - pad * 2.0).max(240.0)).min(a.w);
            let x0 = a.x;
            let mut y = a.y + 4.0;

            let labels = [tr("Try the demo model"), tr("Open a model…"), tr("Hugging Face…"), tr("Kaggle…"), tr("Model zoo")];
            let names: Vec<&str> = labels.iter().map(String::as_str).collect();
            let (pressed, h) = crate::components::showcase::draw(
                ui,
                Rect::new(x0, y, col_w, a.h),
                name,
                &lang::trf("{} needs an open model", &[&tr_s(disp_name)]),
                &tr("The demo model comes with the app, is under 1 MB and opens at once: enough to see how this page works. A model of your own can be a file, a folder, or a page on Hugging Face or Kaggle."),
                &names,
            );
            act = pressed.map(|i| match i {
                0 => Act::DemoModel,
                1 => Act::OpenFile,
                2 => Act::Hub,
                3 => Act::Kaggle,
                _ => Act::Zoo,
            });
            y += h + 22.0;

            // Strict single-line horizontally scrollable Hugging Face & DeepMind starter strip.
            ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Ready models for this page"), 12.5, Font::Bold, t.ink);
            y += 24.0;
            let rwidths: Vec<f32> = ready.iter().map(|(l, _, _)| ui.text_width(l, 12.0, Font::Medium) + 40.0).collect();
            let rtotal: f32 = rwidths.iter().sum::<f32>() + (ready.len().saturating_sub(1)) as f32 * 8.0;
            crate::components::hstrip(ui, id("model-needed-links"), Rect::new(x0, y, col_w, 32.0), rtotal, t.page, |ui, sr, sx| {
                let mut ox = 0.0f32;
                let hf_acc = Color::hex(0xe09600);
                for (&(label, repo, ref tip), &w) in ready.iter().zip(&rwidths) {
                    let pr = ui.at(sr, ox - sx, w, sr.y + 1.0, 30.0);
                    let hov = ui.hover(pr);
                    ui.canvas.fill_round_rect(pr, 8.0, if hov { hf_acc.with_alpha(if t.dark { 0.20 } else { 0.10 }) } else { t.surface });
                    ui.canvas.stroke_round_rect(pr, 8.0, 1.0, if hov { hf_acc.with_alpha(0.55) } else { t.border });
                    let icon_r = ui.at(pr, 8.0, 15.0, pr.y + (pr.h - 15.0) * 0.5, 15.0);
                    draw_hero_icon(ui.canvas, icon_r, HeroIcon::HuggingFace, hf_acc, false, t.dark);
                    ui.label(ui.at(pr, 28.0, (pr.w - 35.0).max(16.0), pr.y, pr.h), label, 12.0, Font::Medium, if hov { t.ink } else { t.ink2 });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                        ui.tooltip(pr, tip.as_str());
                    }
                    if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, label, false) {
                        act = Some(Act::HubRepo(repo));
                    }
                    ox += w + 8.0;
                }
            });
            y += 32.0;

            let shown_recent = recent.len().min(self.ctx.settings.recent_limit).min(4);
            if shown_recent > 0 {
                y += 24.0;
                ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Recent").to_uppercase(), 11.0, Font::Bold, t.muted);
                y += 22.0;
                let row_h = 38.0;
                let list_card = Rect::new(x0, y, col_w, shown_recent as f32 * row_h + 8.0);
                ui.canvas.fill_round_rect(list_card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(list_card, 12.0, 1.0, t.border);
                let mut ry = list_card.y + 4.0;
                let name_col = (list_card.w * 0.34).clamp(110.0, 200.0);
                for (idx, (raw, mname, display)) in recent.iter().take(shown_recent).enumerate() {
                    if idx > 0 {
                        ui.canvas.fill_rect(Rect::new(list_card.x + 14.0, ry, list_card.w - 28.0, 1.0), t.border.with_alpha(0.45));
                    }
                    let row = Rect::new(list_card.x + 4.0, ry + 1.0, list_card.w - 8.0, row_h - 2.0);
                    let hov = ui.hover(row);
                    if hov {
                        ui.canvas.fill_round_rect(row, 8.0, t.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let (tag, tag_col) = recent_tag(raw, &t.palette, t.series);
                    let tag_w = (ui.text_width(tag, 10.0, Font::Bold) + 14.0).max(46.0);
                    let tag_r = ui.at(row, 10.0, tag_w, row.y + (row.h - 20.0) * 0.5, 20.0);
                    ui.canvas.fill_round_rect(tag_r, 5.0, tag_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                    ui.label_center(tag_r, tag, 10.0, Font::Bold, tag_col);

                    let name_x = 18.0 + tag_w;
                    let nr = ui.at(row, name_x, name_col, row.y, row.h);
                    ui.canvas.push_clip(nr);
                    ui.label(nr, mname, 13.0, Font::Medium, if hov { t.series_strong } else { t.ink });
                    ui.canvas.pop_clip();

                    let path_x = name_x + name_col + 10.0;
                    let path_w = (row.w - path_x - 12.0).max(40.0);
                    if path_w >= 60.0 {
                        let shown = fit_path(ui, display, path_w);
                        let pr = ui.at(row, path_x, path_w, row.y, row.h);
                        ui.canvas.push_clip(pr);
                        ui.label(pr, &shown, 11.5, Font::Regular, t.muted);
                        ui.canvas.pop_clip();
                    }
                    ui.tooltip(row, raw.clone());
                    if ui.clicked(row) {
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    ry += row_h;
                }
                y += list_card.h;
            }
            (y + 32.0 - a.y).max(0.0)
        });
        match act {
            Some(Act::DemoModel) => {
                self.open_demo_model();
                self.go(crate::workspace::Target { view: "Live".into(), run: true, ..Default::default() });
            }
            Some(Act::OpenFile) => modeldive_ui::request_open(true),
            Some(Act::Hub) => self.open_hub(""),
            Some(Act::HubRepo(repo)) => self.use_model_here(repo),
            Some(Act::Kaggle) => self.open_kaggle_browser(""),
            Some(Act::Zoo) => self.go(Target { view: "Model zoo".into(), ..Default::default() }),
            Some(Act::OpenRecent(raw)) => self.ctx.opening = Some(open(PathBuf::from(raw))),
            None => {}
        }
    }
}

#[cfg(test)]
mod engine_tests {
    use super::ENGINES;
    use crate::ModelKind::{self, *};
    use modeldive_engine::graph::Family;

    #[test]
    fn every_engine_has_a_page_for_every_kind_of_model() {
        let all = crate::views::all();
        let kinds: [ModelKind; 17] = [TextGeneration, Translation, SpeechToText, TextToSpeech, Encoder, VisionEncoder, ImageGeneration, Network(Family::Convolutional), Network(Family::Recurrent), Network(Family::Mlp), Network(Family::Autoencoder), Policy, Forecaster, Gnn, Generative, Recommender, Unknown];
        for e in &ENGINES {
            assert!(all.iter().any(|v| v.name() == e.view), "no page {}", e.view);
            for k in kinds {
                let page = e.page(Some(k));
                let v = all.iter().find(|v| v.name() == page).unwrap_or_else(|| panic!("no page {page}"));
                assert!(v.applies(k), "{}: {page} does not open {k:?}", e.title);
            }
        }
    }
}
