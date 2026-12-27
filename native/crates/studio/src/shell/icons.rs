//! Crisp 14×14 monochrome vector icons for every sidebar view, drawn directly onto `Canvas`.
//!
//! Zero external assets or icon fonts: every icon uses the same ~1.35 px stroke weight and
//! optical inset as `Home`, `Settings` and `About`, automatically tinted by row state and
//! mirrored cleanly in RTL layouts.

use std::cell::RefCell;
use std::collections::HashMap;

use modeldive_ui::canvas::{Canvas, Color, Mask, Rect};
use modeldive_ui::Ui;

/// Semantic icon glyph for each sidebar entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Icon {
    Home,
    Apart,
    Settings,
    About,
    Grid,
    Matrix,
    Layers,
    Map,
    Mri,
    Sigma,
    Pulse,
    Shield,
    ShieldAlert,
    Card,
    Rocket,
    Branch,
    Scatter,
    Tokens,
    Book,
    Sparkle,
    Play,
    Vector,
    Exchange,
    Waveform,
    Speaker,
    Trend,
    Graph,
    Star,
    Eye,
    Chat,
    BellCurve,
    Gauge,
    Bars,
    Alert,
    Clock,
    Server,
    Headset,
    Cube,
    Chip,
    Lens,
    Neuron,
    Search,
    Arcs,
    Loop,
    Target,
    Splice,
    Wheel,
    Prism,
    Split,
    Flask,
    Fingerprint,
    Leaf,
    Lock,
    Paper,
    Valley,
    Robot,
    Database,
    Funnel,
    Dna,
    Link,
    Pencil,
    Nodes,
    Cloud,
    Record,
    Terminal,
    Plugin,
    Note,
    Code,
    Undo,
    Redo,
    ChevronLeft,
    ChevronRight,
}

/// Map every Studio view name to its semantic sidebar icon.
pub fn for_view(name: &str) -> Icon {
    match name {
        "Home" => Icon::Home,
        "Hugging Face" => Icon::Cloud,
        "Kaggle" => Icon::Database,
        "Settings" => Icon::Settings,
        "About" => Icon::About,
        "Overview" => Icon::Grid,
        "Tensors" => Icon::Matrix,
        "Architecture" => Icon::Layers,
        "Architecture map" => Icon::Map,
        "Model MRI" => Icon::Mri,
        "Math" => Icon::Sigma,
        "Health" => Icon::Pulse,
        "Trust" => Icon::Shield,
        "Red-team bench" => Icon::ShieldAlert,
        "Model card" => Icon::Card,
        "Deploy" => Icon::Rocket,
        "Experts" | "Routing" => Icon::Branch,
        "Embeddings" | "Embedding space" => Icon::Scatter,
        "Tokenizer" | "Tokenization space" | "Inspect tokens" => Icon::Tokens,
        "Start here" | "Tutorial" | "Guided investigations" | "How it learns" => Icon::Book,
        "Explain this screen" | "Generate" => Icon::Sparkle,
        "Live" | "Live network" | "Watch mode" => Icon::Play,
        "Encode" => Icon::Vector,
        "Text to text" | "Convert" => Icon::Exchange,
        "Listen" | "Sound of the model" => Icon::Waveform,
        "Speak" => Icon::Speaker,
        "Forecast" => Icon::Trend,
        "Graph" | "Circuits" => Icon::Graph,
        "Recommend" => Icon::Star,
        "See" => Icon::Eye,
        "Chat" => Icon::Chat,
        "Perplexity" => Icon::BellCurve,
        "Calibration" | "Benchmark" => Icon::Gauge,
        "Eval" => Icon::Bars,
        "Failures" => Icon::Alert,
        "Profiler" | "Thought timeline" | "Time machine" => Icon::Clock,
        "Serve" => Icon::Server,
        "Headset" => Icon::Headset,
        "Models" | "Model zoo" | "3-D world" | "Datasets 3-D" => Icon::Cube,
        "Hardware" => Icon::Chip,
        "Logit lens" => Icon::Lens,
        "Neuron biographies" => Icon::Neuron,
        "Concept search" => Icon::Search,
        "Attention" | "Heads" => Icon::Arcs,
        "State" => Icon::Loop,
        "Attribution" => Icon::Target,
        "What it relies on" => Icon::Bars,
        "Mindbreaker" => Icon::Apart,
        "Patching" | "Model surgery" | "Franken-model" => Icon::Splice,
        "Steering" => Icon::Wheel,
        "Features" | "Probes" => Icon::Prism,
        "Compare" | "Arena" => Icon::Split,
        "What-if lab" => Icon::Flask,
        "Fingerprint" => Icon::Fingerprint,
        "Cost & carbon" => Icon::Leaf,
        "Memorisation & privacy" => Icon::Lock,
        "Paper mode" => Icon::Paper,
        "Loss landscape" | "Train" | "Training runs" => Icon::Valley,
        "Agent lab" => Icon::Robot,
        "Datasets" => Icon::Database,
        "Data prep" => Icon::Funnel,
        "Bioinformatics" => Icon::Dna,
        "Dataset link" => Icon::Link,
        "Edit" => Icon::Pencil,
        "Design" | "Canvas" => Icon::Nodes,
        "Upstream" => Icon::Cloud,
        "Recordings" => Icon::Record,
        "Script console" | "Code lab" => Icon::Terminal,
        "Plugins" => Icon::Plugin,
        "Annotations" => Icon::Note,
        "Algorithms" => Icon::Code,
        _ => Icon::Grid,
    }
}

/// Draw the 14×14 icon for view `name` inside `r` in colour `c`.
pub fn draw_for_view(ui: &mut Ui, name: &str, r: Rect, c: Color) {
    draw(ui, for_view(name), r, c);
}

const ICON_PAD: i64 = 2;

thread_local! {
    static ICON_CACHE: RefCell<HashMap<(Icon, u16, u16, u16), Mask>> = RefCell::new(HashMap::new());
}

fn ensure_mask(map: &mut HashMap<(Icon, u16, u16, u16), Mask>, icon: Icon, pw: usize, ph: usize, s: f32) -> (Icon, u16, u16, u16) {
    let sc_key = (s * 16.0).round().clamp(1.0, u16::MAX as f32) as u16;
    let key = (icon, pw as u16, ph as u16, sc_key);
    if map.len() > 512 && !map.contains_key(&key) {
        map.clear();
    }
    map.entry(key).or_insert_with(|| {
        let mw = pw + (ICON_PAD as usize) * 2;
        let mh = ph + (ICON_PAD as usize) * 2;
        let mut scratch = Canvas::new(mw, mh, s);
        let pad_l = ICON_PAD as f32 / s;
        draw_vector(&mut scratch, icon, Rect::new(pad_l, pad_l, pw as f32 / s, ph as f32 / s), Color::WHITE);
        let data: Vec<u8> = scratch.px.iter().map(|&p| (p >> 24) as u8).collect();
        Mask { w: mw, h: mh, data }
    });
    key
}

/// Pre-rasterise the 14×14 sidebar icon for `name` at display `scale` into the thread-local cache.
pub(crate) fn prewarm_view(name: &str, scale: f32) {
    if !scale.is_finite() || scale <= 0.0 {
        return;
    }
    let px = (14.0 * scale).round().clamp(1.0, 256.0) as usize;
    let icon = for_view(name);
    ICON_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        ensure_mask(&mut map, icon, px, px, scale);
    });
}

/// Draw a specific 14×14 monochrome vector icon inside `r` in colour `c`.
/// Rasterises each `(icon, size, scale)` once into a cached alpha `Mask` and blits it via
/// `Canvas::draw_mask_px`, avoiding ~100 SDF shape passes per frame in the sidebar.
pub fn draw(ui: &mut Ui, icon: Icon, r: Rect, c: Color) {
    let s = ui.canvas.scale;
    if r.w <= 0.0 || r.h <= 0.0 || !s.is_finite() || s <= 0.0 {
        return;
    }
    let pw = (r.w * s).round().clamp(1.0, 256.0) as usize;
    let ph = (r.h * s).round().clamp(1.0, 256.0) as usize;
    let left = (r.x * s).round() as i64 - ICON_PAD;
    let top = (r.y * s).round() as i64 - ICON_PAD;
    ICON_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        let key = ensure_mask(&mut map, icon, pw, ph, s);
        if let Some(mask) = map.get(&key) {
            ui.canvas.draw_mask_px(mask, left, top, c);
        }
    });
}

/// An icon larger than the sidebar's 14 points: the same drawing, scaled up.
pub fn draw_big(ui: &mut Ui, icon: Icon, r: Rect, c: Color) {
    let s = ui.canvas.scale;
    if r.w <= 0.0 || !r.w.is_finite() || !s.is_finite() || s <= 0.0 {
        return;
    }
    let px = (r.w * s).round().clamp(1.0, 256.0) as usize;
    let (left, top) = ((r.x * s).round() as i64 - ICON_PAD, (r.y * s).round() as i64 - ICON_PAD);
    ICON_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        let key = ensure_mask(&mut map, icon, px, px, px as f32 / 14.0);
        if let Some(mask) = map.get(&key) {
            ui.canvas.draw_mask_px(mask, left, top, c);
        }
    });
}

fn draw_vector(cv: &mut Canvas, icon: Icon, r: Rect, c: Color) {
    let x = r.x;
    let y = r.y;
    let w = r.w;
    let h = r.h;
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let sw = 1.3;

    match icon {
        Icon::Home => {
            cv.polyline(&[(x + 1.5, y + 7.2), (cx, y + 1.8), (x + w - 1.5, y + 7.2)], 1.4, c);
            cv.polyline(
                &[
                    (x + 3.2, y + 6.4),
                    (x + 3.2, y + h - 1.8),
                    (x + w - 3.2, y + h - 1.8),
                    (x + w - 3.2, y + 6.4),
                ],
                1.4,
                c,
            );
        }
        Icon::Settings => {
            for (ky, kx) in [(0.24f32, 0.34f32), (0.50, 0.68), (0.76, 0.42)] {
                let ly = y + h * ky;
                let lx = x + w * kx;
                if lx - 2.3 > x + 1.2 {
                    cv.line(x + 1.2, ly, lx - 2.3, ly, sw, c);
                }
                if x + w - 1.2 > lx + 2.3 {
                    cv.line(lx + 2.3, ly, x + w - 1.2, ly, sw, c);
                }
                cv.stroke_circle(lx, ly, 2.2, sw, c);
            }
        }
        Icon::About => {
            cv.stroke_circle(cx, cy, w.min(h) * 0.5 - 1.0, 1.35, c);
            cv.fill_circle(cx, y + 4.3, 1.0, c);
            cv.line(cx, y + 6.5, cx, y + h - 3.4, 1.4, c);
        }
        Icon::Grid => {
            let s = 4.6;
            for (ox, oy) in [(1.6, 1.6), (7.8, 1.6), (1.6, 7.8), (7.8, 7.8)] {
                cv.stroke_round_rect(Rect::new(x + ox, y + oy, s, s), 1.2, 1.2, c);
            }
        }
        Icon::Matrix => {
            // Left and right square brackets + 2×2 interior dots.
            cv.polyline(&[(x + 4.2, y + 2.0), (x + 2.0, y + 2.0), (x + 2.0, y + h - 2.0), (x + 4.2, y + h - 2.0)], sw, c);
            cv.polyline(&[(x + w - 4.2, y + 2.0), (x + w - 2.0, y + 2.0), (x + w - 2.0, y + h - 2.0), (x + w - 4.2, y + h - 2.0)], sw, c);
            for (ox, oy) in [(5.2, 5.0), (8.8, 5.0), (5.2, 9.0), (8.8, 9.0)] {
                cv.fill_circle(x + ox, y + oy, 1.1, c);
            }
        }
        Icon::Layers => {
            // 3 stacked diamond planes.
            cv.polyline(&[(cx, y + 1.8), (x + w - 1.6, y + 4.8), (cx, y + 7.8), (x + 1.6, y + 4.8), (cx, y + 1.8)], 1.2, c);
            cv.polyline(&[(x + 1.8, y + 7.6), (cx, y + 10.4), (x + w - 1.8, y + 7.6)], 1.2, c);
            cv.polyline(&[(x + 1.8, y + 10.2), (cx, y + 12.8), (x + w - 1.8, y + 10.2)], 1.2, c);
        }
        Icon::Map => {
            // Connected architecture flowchart: top node branching to 2 bottom nodes.
            cv.stroke_round_rect(Rect::new(cx - 2.4, y + 1.4, 4.8, 3.4), 1.0, 1.2, c);
            cv.stroke_round_rect(Rect::new(x + 1.4, y + 9.2, 4.4, 3.4), 1.0, 1.2, c);
            cv.stroke_round_rect(Rect::new(x + w - 5.8, y + 9.2, 4.4, 3.4), 1.0, 1.2, c);
            cv.line(cx, y + 4.8, cx, y + 7.0, 1.15, c);
            cv.polyline(&[(x + 3.6, y + 9.2), (x + 3.6, y + 7.0), (x + w - 3.6, y + 7.0), (x + w - 3.6, y + 9.2)], 1.15, c);
        }
        Icon::Mri => {
            // Vertical slice frame + glowing horizontal scan plane.
            cv.stroke_round_rect(Rect::new(x + 2.4, y + 1.8, w - 4.8, h - 3.6), 2.0, 1.2, c);
            cv.line(x + 1.0, cy, x + w - 1.0, cy, 1.45, c);
            cv.line(x + 4.4, y + 4.4, x + w - 4.4, y + 4.4, 1.0, c.with_alpha(0.65));
            cv.line(x + 4.4, y + h - 4.4, x + w - 4.4, y + h - 4.4, 1.0, c.with_alpha(0.65));
        }
        Icon::Sigma => {
            cv.polyline(
                &[
                    (x + w - 2.4, y + 2.2),
                    (x + 2.6, y + 2.2),
                    (x + 7.6, cy),
                    (x + 2.6, y + h - 2.2),
                    (x + w - 2.4, y + h - 2.2),
                ],
                1.4,
                c,
            );
        }
        Icon::Pulse => {
            cv.polyline(
                &[
                    (x + 1.2, cy + 0.5),
                    (x + 4.0, cy + 0.5),
                    (x + 5.6, y + 2.6),
                    (x + 8.2, y + h - 2.6),
                    (x + 10.0, cy + 0.5),
                    (x + w - 1.2, cy + 0.5),
                ],
                1.35,
                c,
            );
        }
        Icon::Shield => {
            cv.polyline(
                &[
                    (cx, y + 1.5),
                    (x + w - 2.2, y + 3.4),
                    (x + w - 2.4, y + 8.0),
                    (cx, y + h - 1.5),
                    (x + 2.4, y + 8.0),
                    (x + 2.2, y + 3.4),
                    (cx, y + 1.5),
                ],
                1.25,
                c,
            );
            cv.polyline(&[(x + 4.9, cy + 0.2), (x + 6.5, cy + 1.9), (x + 9.4, cy - 1.4)], 1.25, c);
        }
        Icon::ShieldAlert => {
            cv.polyline(
                &[
                    (cx, y + 1.5),
                    (x + w - 2.2, y + 3.4),
                    (x + w - 2.4, y + 8.0),
                    (cx, y + h - 1.5),
                    (x + 2.4, y + 8.0),
                    (x + 2.2, y + 3.4),
                    (cx, y + 1.5),
                ],
                1.25,
                c,
            );
            cv.line(cx, y + 4.6, cx, y + 8.0, 1.3, c);
            cv.fill_circle(cx, y + 10.1, 0.9, c);
        }
        Icon::Card => {
            cv.stroke_round_rect(Rect::new(x + 1.6, y + 2.2, w - 3.2, h - 4.4), 2.0, 1.25, c);
            cv.line(x + 4.0, y + 5.6, x + w - 4.0, y + 5.6, 1.2, c);
            cv.line(x + 4.0, y + 8.4, x + w - 5.6, y + 8.4, 1.1, c);
        }
        Icon::Rocket => {
            // Upward launch arrow into tray.
            cv.line(cx, y + 2.2, cx, y + 9.4, 1.35, c);
            cv.polyline(&[(x + 4.0, y + 5.2), (cx, y + 2.0), (x + w - 4.0, y + 5.2)], 1.35, c);
            cv.polyline(&[(x + 2.2, y + 9.4), (x + 2.2, y + h - 2.0), (x + w - 2.2, y + h - 2.0), (x + w - 2.2, y + 9.4)], 1.25, c);
        }
        Icon::Branch => {
            // Router / MoE splitter: left node branching to 3 right nodes.
            cv.fill_circle(x + 2.8, cy, 1.6, c);
            for ry in [y + 3.0, cy, y + h - 3.0] {
                cv.line(x + 4.2, cy, x + w - 4.2, ry, 1.15, c);
                cv.fill_circle(x + w - 2.8, ry, 1.4, c);
            }
        }
        Icon::Scatter => {
            for (px, py, rad) in [(3.4, 9.6, 1.3), (5.8, 5.2, 1.5), (9.8, 3.6, 1.4), (10.4, 9.2, 1.2), (7.6, 10.6, 1.1)] {
                cv.fill_circle(x + px, y + py, rad, c);
            }
        }
        Icon::Tokens => {
            cv.stroke_round_rect(Rect::new(x + 1.4, y + 2.8, 5.2, 3.6), 1.5, 1.15, c);
            cv.stroke_round_rect(Rect::new(x + 7.8, y + 2.8, 4.8, 3.6), 1.5, 1.15, c);
            cv.stroke_round_rect(Rect::new(x + 1.4, y + 7.8, 7.2, 3.6), 1.5, 1.15, c);
            cv.fill_circle(x + 11.2, y + 9.6, 1.4, c);
        }
        Icon::Book => {
            cv.polyline(&[(cx, y + 3.2), (x + 1.8, y + 2.4), (x + 1.8, y + h - 2.8), (cx, y + h - 2.0)], 1.25, c);
            cv.polyline(&[(cx, y + 3.2), (x + w - 1.8, y + 2.4), (x + w - 1.8, y + h - 2.8), (cx, y + h - 2.0)], 1.25, c);
            cv.line(cx, y + 3.2, cx, y + h - 2.0, 1.2, c);
        }
        Icon::Sparkle => {
            // 4-point star + small secondary twinkle.
            cv.polyline(
                &[
                    (cx - 0.8, y + 1.8),
                    (cx + 0.6, cy - 1.2),
                    (x + w - 2.0, cy),
                    (cx + 0.6, cy + 1.2),
                    (cx - 0.8, y + h - 1.8),
                    (cx - 2.2, cy + 1.2),
                    (x + 1.8, cy),
                    (cx - 2.2, cy - 1.2),
                    (cx - 0.8, y + 1.8),
                ],
                1.2,
                c,
            );
            cv.fill_circle(x + w - 2.6, y + 3.0, 1.0, c);
        }
        Icon::Play => {
            cv.stroke_circle(cx, cy, w.min(h) * 0.5 - 1.0, 1.25, c);
            cv.polyline(&[(x + 5.6, y + 4.4), (x + 10.2, cy), (x + 5.6, y + h - 4.4), (x + 5.6, y + 4.4)], 1.25, c);
        }
        Icon::Vector => {
            cv.line(x + 2.2, cy, x + w - 2.4, cy, 1.35, c);
            cv.polyline(&[(x + w - 5.4, y + 3.8), (x + w - 2.2, cy), (x + w - 5.4, y + h - 3.8)], 1.35, c);
            cv.fill_circle(x + 2.6, cy, 1.4, c);
        }
        Icon::Exchange => {
            cv.line(x + 2.2, y + 4.8, x + w - 2.4, y + 4.8, 1.25, c);
            cv.polyline(&[(x + w - 4.8, y + 2.6), (x + w - 2.2, y + 4.8), (x + w - 4.8, y + 7.0)], 1.25, c);
            cv.line(x + w - 2.2, y + 9.4, x + 2.4, y + 9.4, 1.25, c);
            cv.polyline(&[(x + 4.8, y + 7.2), (x + 2.2, y + 9.4), (x + 4.8, y + 11.6)], 1.25, c);
        }
        Icon::Waveform => {
            for (ox, hh) in [(2.2, 3.0), (4.6, 7.6), (7.0, 10.2), (9.4, 6.2), (11.8, 3.4)] {
                cv.line(x + ox, cy - hh * 0.5, x + ox, cy + hh * 0.5, 1.35, c);
            }
        }
        Icon::Speaker => {
            cv.polyline(&[(x + 2.0, y + 5.2), (x + 4.4, y + 5.2), (x + 7.6, y + 2.4), (x + 7.6, y + h - 2.4), (x + 4.4, y + h - 5.2), (x + 2.0, y + h - 5.2), (x + 2.0, y + 5.2)], 1.2, c);
            cv.polyline(&[(x + 9.8, y + 4.6), (x + 11.0, cy), (x + 9.8, y + h - 4.6)], 1.25, c);
            cv.polyline(&[(x + 11.6, y + 3.0), (x + 13.0, cy), (x + 11.6, y + h - 3.0)], 1.15, c.with_alpha(0.75));
        }
        Icon::Trend => {
            cv.polyline(&[(x + 1.8, y + 10.8), (x + 5.2, y + 7.4), (x + 7.6, y + 8.8), (x + w - 2.2, y + 3.2)], 1.35, c);
            cv.polyline(&[(x + w - 5.4, y + 3.2), (x + w - 2.2, y + 3.2), (x + w - 2.2, y + 6.4)], 1.3, c);
        }
        Icon::Graph => {
            let pts = [(x + 3.2, y + 3.4), (x + w - 3.2, y + 3.8), (x + 3.8, y + h - 3.2), (x + w - 3.2, y + h - 3.4)];
            cv.line(pts[0].0, pts[0].1, pts[1].0, pts[1].1, 1.1, c);
            cv.line(pts[0].0, pts[0].1, pts[2].0, pts[2].1, 1.1, c);
            cv.line(pts[1].0, pts[1].1, pts[3].0, pts[3].1, 1.1, c);
            cv.line(pts[0].0, pts[0].1, pts[3].0, pts[3].1, 1.1, c);
            for (px, py) in pts {
                cv.fill_circle(px, py, 1.6, c);
            }
        }
        Icon::Star => {
            let mut poly = Vec::with_capacity(11);
            for i in 0..=10 {
                let rad = if i % 2 == 0 { 5.4 } else { 2.4 };
                let a = (i as f32 * std::f32::consts::PI / 5.0) - std::f32::consts::FRAC_PI_2;
                poly.push((cx + a.cos() * rad, cy + a.sin() * rad));
            }
            cv.polyline(&poly, 1.2, c);
        }
        Icon::Eye => {
            cv.polyline(&[(x + 1.4, cy), (x + 4.4, y + 3.6), (x + w - 4.4, y + 3.6), (x + w - 1.4, cy), (x + w - 4.4, y + h - 3.6), (x + 4.4, y + h - 3.6), (x + 1.4, cy)], 1.25, c);
            cv.fill_circle(cx, cy, 1.8, c);
        }
        Icon::Chat => {
            cv.stroke_round_rect(Rect::new(x + 1.6, y + 2.2, w - 3.2, 8.2), 2.6, 1.25, c);
            cv.polyline(&[(x + 4.2, y + 10.2), (x + 3.4, y + 12.6), (x + 6.6, y + 10.2)], 1.2, c);
        }
        Icon::BellCurve => {
            cv.polyline(&[(x + 1.4, y + 11.2), (x + 3.6, y + 10.2), (x + 5.4, y + 5.0), (cx, y + 2.8), (x + 8.6, y + 5.0), (x + 10.4, y + 10.2), (x + w - 1.4, y + 11.2)], 1.35, c);
        }
        Icon::Gauge => {
            let mut arc = Vec::with_capacity(11);
            for i in 0..=10 {
                let a = std::f32::consts::PI + (i as f32 / 10.0) * std::f32::consts::PI;
                arc.push((cx + a.cos() * 5.2, cy + 2.2 + a.sin() * 5.2));
            }
            cv.polyline(&arc, 1.3, c);
            cv.line(cx, cy + 2.2, cx + 3.0, cy - 1.6, 1.35, c);
            cv.fill_circle(cx, cy + 2.2, 1.4, c);
        }
        Icon::Bars => {
            cv.line(x + 3.2, y + h - 2.2, x + 3.2, y + 7.2, 2.0, c);
            cv.line(cx, y + h - 2.2, cx, y + 3.0, 2.0, c);
            cv.line(x + w - 3.2, y + h - 2.2, x + w - 3.2, y + 5.2, 2.0, c);
        }
        Icon::Alert => {
            cv.polyline(&[(cx, y + 2.0), (x + w - 1.6, y + h - 2.0), (x + 1.6, y + h - 2.0), (cx, y + 2.0)], 1.25, c);
            cv.line(cx, y + 5.6, cx, y + 8.6, 1.3, c);
            cv.fill_circle(cx, y + 10.4, 0.85, c);
        }
        Icon::Clock => {
            cv.stroke_circle(cx, cy, w.min(h) * 0.5 - 1.2, 1.25, c);
            cv.polyline(&[(cx, y + 4.0), (cx, cy), (cx + 2.8, cy + 1.6)], 1.3, c);
        }
        Icon::Server => {
            cv.stroke_round_rect(Rect::new(x + 1.6, y + 2.2, w - 3.2, 4.4), 1.4, 1.2, c);
            cv.stroke_round_rect(Rect::new(x + 1.6, y + 7.6, w - 3.2, 4.4), 1.4, 1.2, c);
            cv.fill_circle(x + 4.0, y + 4.4, 0.9, c);
            cv.fill_circle(x + 4.0, y + 9.8, 0.9, c);
        }
        Icon::Headset => {
            // VR goggles outline.
            cv.stroke_round_rect(Rect::new(x + 1.4, y + 3.6, w - 2.8, 6.8), 2.4, 1.3, c);
            cv.polyline(&[(x + 5.2, y + 10.4), (cx, y + 8.2), (x + w - 5.2, y + 10.4)], 1.25, c);
        }
        Icon::Cube => {
            // Isometric 3-D cube.
            cv.polyline(&[(cx, y + 1.4), (x + w - 2.0, y + 4.2), (x + w - 2.0, y + h - 4.2), (cx, y + h - 1.4), (x + 2.0, y + h - 4.2), (x + 2.0, y + 4.2), (cx, y + 1.4)], 1.2, c);
            cv.polyline(&[(x + 2.0, y + 4.2), (cx, cy), (x + w - 2.0, y + 4.2)], 1.15, c);
            cv.line(cx, cy, cx, y + h - 1.4, 1.15, c);
        }
        Icon::Chip => {
            cv.stroke_round_rect(Rect::new(x + 3.4, y + 3.4, w - 6.8, h - 6.8), 1.5, 1.25, c);
            for off in [5.0, 9.0] {
                cv.line(x + off, y + 1.2, x + off, y + 3.2, 1.15, c);
                cv.line(x + off, y + h - 3.2, x + off, y + h - 1.2, 1.15, c);
                cv.line(x + 1.2, y + off, x + 3.2, y + off, 1.15, c);
                cv.line(x + w - 3.2, y + off, x + w - 1.2, y + off, 1.15, c);
            }
        }
        Icon::Lens => {
            cv.stroke_circle(x + 6.0, y + 6.0, 3.8, 1.3, c);
            cv.line(x + 8.8, y + 8.8, x + w - 1.6, y + h - 1.6, 1.45, c);
            cv.fill_circle(x + 6.0, y + 6.0, 1.1, c);
        }
        Icon::Neuron => {
            cv.fill_circle(cx, cy, 2.2, c);
            for (dx, dy) in [(-4.8, -3.4), (4.8, -3.4), (-5.0, 3.6), (5.0, 3.6), (0.0, -5.2)] {
                cv.line(cx, cy, cx + dx, cy + dy, 1.15, c);
                cv.fill_circle(cx + dx, cy + dy, 1.0, c);
            }
        }
        Icon::Search => {
            cv.stroke_circle(x + 5.8, y + 5.8, 3.8, 1.3, c);
            cv.line(x + 8.6, y + 8.6, x + w - 1.8, y + h - 1.8, 1.45, c);
        }
        Icon::Arcs => {
            // Attention arcs between token nodes.
            for ox in [2.6, cx, x + w - 2.6] {
                cv.fill_circle(ox, y + h - 3.0, 1.4, c);
            }
            cv.polyline(&[(x + 2.6, y + h - 4.4), (x + 4.8, y + 5.6), (cx, y + h - 4.4)], 1.2, c);
            cv.polyline(&[(x + 2.6, y + h - 4.4), (cx, y + 2.2), (x + w - 2.6, y + h - 4.4)], 1.25, c);
        }
        Icon::Loop => {
            cv.stroke_circle(cx, cy, 4.6, 1.25, c);
            cv.polyline(&[(cx + 2.2, y + 2.2), (cx + 4.8, y + 4.6), (cx + 1.6, y + 5.2)], 1.25, c);
        }
        Icon::Target => {
            cv.stroke_circle(cx, cy, 5.2, 1.2, c);
            cv.stroke_circle(cx, cy, 2.4, 1.2, c);
            cv.fill_circle(cx, cy, 1.0, c);
        }
        Icon::Apart => {
            // Three slabs of a stack, the middle one pulled out.
            for (dx, dy) in [(-1.4, 2.6), (2.2, 6.0), (-1.4, 9.4)] {
                cv.stroke_round_rect(Rect::new(x + 2.4 + dx, y + dy, w - 5.4, 2.4), 1.0, 1.15, c);
            }
        }
        Icon::Splice => {
            // Precision surgical cross / patch.
            cv.stroke_round_rect(Rect::new(x + 2.0, y + 2.0, w - 4.0, h - 4.0), 2.2, 1.2, c);
            cv.line(cx, y + 4.4, cx, y + h - 4.4, 1.35, c);
            cv.line(x + 4.4, cy, x + w - 4.4, cy, 1.35, c);
        }
        Icon::Wheel => {
            cv.stroke_circle(cx, cy, 5.2, 1.25, c);
            cv.fill_circle(cx, cy, 1.3, c);
            cv.line(cx, cy, cx, y + 2.0, 1.2, c);
            cv.line(cx, cy, cx - 4.0, cy + 3.0, 1.2, c);
            cv.line(cx, cy, cx + 4.0, cy + 3.0, 1.2, c);
        }
        Icon::Prism => {
            cv.polyline(&[(cx, y + 1.8), (x + w - 2.0, cy), (cx, y + h - 1.8), (x + 2.0, cy), (cx, y + 1.8)], 1.3, c);
            cv.fill_circle(cx, cy, 1.2, c);
        }
        Icon::Split => {
            cv.stroke_round_rect(Rect::new(x + 1.6, y + 2.2, w - 3.2, h - 4.4), 2.0, 1.25, c);
            cv.line(cx, y + 2.2, cx, y + h - 2.2, 1.25, c);
        }
        Icon::Flask => {
            cv.polyline(&[(x + 5.2, y + 2.0), (x + w - 5.2, y + 2.0)], 1.25, c);
            cv.polyline(&[(x + 5.8, y + 2.0), (x + 5.8, y + 5.6), (x + 2.4, y + h - 2.0), (x + w - 2.4, y + h - 2.0), (x + w - 5.8, y + 5.6), (x + w - 5.8, y + 2.0)], 1.25, c);
            cv.line(x + 4.2, y + 9.2, x + w - 4.2, y + 9.2, 1.1, c);
        }
        Icon::Fingerprint => {
            for rad in [2.2, 4.2, 6.0] {
                let mut arc = Vec::with_capacity(9);
                for i in 0..=8 {
                    let a = -std::f32::consts::PI * 0.85 + (i as f32 / 8.0) * std::f32::consts::PI * 0.9;
                    arc.push((cx + a.cos() * rad, cy + 1.5 + a.sin() * rad));
                }
                cv.polyline(&arc, 1.15, c);
            }
        }
        Icon::Leaf => {
            cv.polyline(&[(x + 2.4, y + h - 2.4), (x + 3.4, y + 5.4), (x + w - 2.2, y + 2.2), (x + w - 3.4, y + 8.8), (x + 2.4, y + h - 2.4)], 1.25, c);
            cv.line(x + 2.4, y + h - 2.4, x + 9.4, y + 4.8, 1.15, c);
        }
        Icon::Lock => {
            cv.stroke_round_rect(Rect::new(x + 2.4, y + 6.2, w - 4.8, 5.8), 1.6, 1.25, c);
            cv.polyline(&[(x + 4.6, y + 6.2), (x + 4.6, y + 3.6), (cx, y + 2.2), (x + w - 4.6, y + 3.6), (x + w - 4.6, y + 6.2)], 1.25, c);
            cv.fill_circle(cx, y + 9.1, 1.0, c);
        }
        Icon::Paper => {
            cv.polyline(&[(x + 2.6, y + 1.6), (x + 8.6, y + 1.6), (x + w - 2.6, y + 4.8), (x + w - 2.6, y + h - 1.6), (x + 2.6, y + h - 1.6), (x + 2.6, y + 1.6)], 1.25, c);
            cv.line(x + 4.6, y + 7.0, x + w - 4.6, y + 7.0, 1.1, c);
            cv.line(x + 4.6, y + 9.6, x + w - 5.6, y + 9.6, 1.1, c);
        }
        Icon::Valley => {
            cv.polyline(&[(x + 1.6, y + 3.2), (x + 4.6, y + 8.6), (cx, y + 10.6), (x + w - 4.4, y + 8.0), (x + w - 1.6, y + 4.2)], 1.3, c);
            cv.fill_circle(cx, y + 9.0, 1.5, c);
        }
        Icon::Robot => {
            cv.line(cx, y + 1.4, cx, y + 3.6, 1.2, c);
            cv.stroke_round_rect(Rect::new(x + 2.0, y + 3.8, w - 4.0, 7.8), 2.2, 1.25, c);
            cv.fill_circle(x + 5.2, y + 7.6, 1.1, c);
            cv.fill_circle(x + w - 5.2, y + 7.6, 1.1, c);
        }
        Icon::Database => {
            cv.stroke_round_rect(Rect::new(x + 2.2, y + 1.8, w - 4.4, 3.6), 1.8, 1.2, c);
            cv.polyline(&[(x + 2.2, y + 3.8), (x + 2.2, y + 10.6), (x + 4.6, y + 12.0), (x + w - 4.6, y + 12.0), (x + w - 2.2, y + 10.6), (x + w - 2.2, y + 3.8)], 1.2, c);
            cv.line(x + 2.2, y + 7.6, x + w - 2.2, y + 7.6, 1.1, c);
        }
        Icon::Funnel => {
            cv.polyline(&[(x + 1.8, y + 2.4), (x + w - 1.8, y + 2.4), (x + 8.4, y + 7.4), (x + 8.4, y + h - 2.0), (x + 5.6, y + h - 3.2), (x + 5.6, y + 7.4), (x + 1.8, y + 2.4)], 1.2, c);
        }
        Icon::Dna => {
            // Double-helix crossing waves + base-pair rungs.
            let mut a = Vec::with_capacity(9);
            let mut b = Vec::with_capacity(9);
            for i in 0..=8 {
                let f = i as f32 / 8.0;
                let py = y + 1.6 + f * (h - 3.2);
                let dx = (f * std::f32::consts::TAU).sin() * 3.4;
                a.push((cx + dx, py));
                b.push((cx - dx, py));
            }
            cv.polyline(&a, 1.2, c);
            cv.polyline(&b, 1.2, c);
            for idx in [2, 6] {
                cv.line(a[idx].0, a[idx].1, b[idx].0, b[idx].1, 1.0, c.with_alpha(0.75));
            }
        }
        Icon::Link => {
            cv.stroke_round_rect(Rect::new(x + 1.6, y + 4.4, 6.4, 5.2), 2.5, 1.25, c);
            cv.stroke_round_rect(Rect::new(x + 6.0, y + 4.4, 6.4, 5.2), 2.5, 1.25, c);
        }
        Icon::Pencil => {
            cv.line(x + 2.6, y + h - 2.6, x + w - 2.8, y + 2.8, 1.45, c);
            cv.polyline(&[(x + 2.0, y + h - 2.0), (x + 4.4, y + h - 2.4), (x + 2.4, y + h - 4.4), (x + 2.0, y + h - 2.0)], 1.15, c);
        }
        Icon::Nodes => {
            cv.line(x + 3.0, y + h - 3.0, x + w - 3.0, y + 3.0, 1.25, c);
            cv.stroke_round_rect(Rect::new(x + 1.6, y + h - 4.8, 3.4, 3.4), 0.8, 1.2, c);
            cv.stroke_round_rect(Rect::new(x + w - 5.0, y + 1.6, 3.4, 3.4), 0.8, 1.2, c);
            cv.fill_circle(cx, cy, 1.4, c);
        }
        Icon::Cloud => {
            cv.polyline(&[(x + 3.2, y + 9.2), (x + 1.8, y + 7.6), (x + 3.2, y + 5.6), (x + 5.6, y + 3.4), (x + 9.4, y + 4.2), (x + w - 1.8, y + 7.0), (x + w - 3.0, y + 9.2), (x + 3.2, y + 9.2)], 1.2, c);
            cv.line(cx, y + 8.6, cx, y + 12.2, 1.25, c);
        }
        Icon::Record => {
            cv.stroke_circle(cx, cy, 5.2, 1.25, c);
            cv.fill_circle(cx, cy, 2.3, c);
        }
        Icon::Terminal => {
            cv.stroke_round_rect(Rect::new(x + 1.4, y + 2.2, w - 2.8, h - 4.4), 2.0, 1.2, c);
            cv.polyline(&[(x + 3.8, y + 5.0), (x + 6.4, cy), (x + 3.8, y + 9.0)], 1.25, c);
            cv.line(x + 7.6, y + 9.0, x + 10.6, y + 9.0, 1.25, c);
        }
        Icon::Plugin => {
            cv.stroke_round_rect(Rect::new(x + 2.2, y + 3.4, w - 4.4, h - 5.4), 2.0, 1.25, c);
            cv.line(x + 5.0, y + 1.6, x + 5.0, y + 3.4, 1.3, c);
            cv.line(x + w - 5.0, y + 1.6, x + w - 5.0, y + 3.4, 1.3, c);
        }
        Icon::Note => {
            cv.stroke_round_rect(Rect::new(x + 2.2, y + 2.0, w - 4.4, h - 4.0), 1.8, 1.25, c);
            cv.line(x + 4.4, y + 5.4, x + w - 4.4, y + 5.4, 1.1, c);
            cv.line(x + 4.4, y + 8.2, x + w - 6.0, y + 8.2, 1.1, c);
        }
        Icon::Code => {
            // Crisp `< / >` chevrons for Algorithms.
            cv.polyline(&[(x + 4.6, y + 4.0), (x + 1.6, cy), (x + 4.6, y + h - 4.0)], 1.3, c);
            cv.polyline(&[(x + w - 4.6, y + 4.0), (x + w - 1.6, cy), (x + w - 4.6, y + h - 4.0)], 1.3, c);
            cv.line(x + 8.2, y + 3.0, x + 5.8, y + h - 3.0, 1.25, c);
        }
        Icon::Undo | Icon::Redo => {
            let sc = w.min(h) / 14.0;
            let stroke = (1.45 * sc).max(1.2);
            let dir: f32 = if matches!(icon, Icon::Undo) { -1.0 } else { 1.0 };
            let tip_x = cx + dir * 4.4 * sc;
            let top_y = cy - 1.8 * sc;
            let arc_cx = cx - dir * 1.1 * sc;
            let arc_r = 2.9 * sc;
            let arc_cy = top_y + arc_r;
            let tail_x = cx + dir * 1.2 * sc;
            let mut pts = Vec::with_capacity(20);
            pts.push((tip_x, top_y));
            for i in 0..=16 {
                let t = i as f32 / 16.0;
                let ang = -std::f32::consts::FRAC_PI_2 + t * std::f32::consts::PI;
                pts.push((arc_cx - dir * arc_r * ang.cos(), arc_cy + arc_r * ang.sin()));
            }
            pts.push((tail_x, top_y + 2.0 * arc_r));
            cv.polyline(&pts, stroke, c);
            let wing = 2.5 * sc;
            cv.polyline(&[(tip_x - dir * wing, top_y - wing), (tip_x, top_y), (tip_x - dir * wing, top_y + wing)], stroke, c);
        }
        Icon::ChevronLeft | Icon::ChevronRight => {
            let sc = w.min(h) / 14.0;
            let stroke = (1.5 * sc).max(1.25);
            let d: f32 = if matches!(icon, Icon::ChevronLeft) { -1.0 } else { 1.0 };
            cv.polyline(&[(cx - d * 2.0 * sc, cy - 4.1 * sc), (cx + d * 2.0 * sc, cy), (cx - d * 2.0 * sc, cy + 4.1 * sc)], stroke, c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::{Canvas, Input, Text, Theme, UiState};

    #[test]
    fn every_view_renders_its_sidebar_icon_cleanly() {
        let _env = crate::shell::tour::first_run_env(Some("0"));
        let studio = crate::Studio::new(None);
        let mut canvas = Canvas::new(64, 64, 2.0);
        let mut text = Text::new();
        let theme = Theme::dark();
        let input = Input::default();
        let mut state = UiState::default();
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
        let r = Rect::new(4.0, 4.0, 14.0, 14.0);
        for name in studio.view_names() {
            draw_for_view(&mut ui, name, r, Color::WHITE);
        }
        draw_for_view(&mut ui, "Home", r, Color::WHITE);
    }
}
