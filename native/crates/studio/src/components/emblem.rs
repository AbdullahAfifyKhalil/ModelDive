//! What a page looks like at a glance: its icon in a tile, and a small moving picture of what the
//! page does. Both live in the shared page header, so every page has them.
//!
//! Every picture is a pure function of time. It plays when the page opens and again while the
//! pointer is over it, then rests on a finished frame, so an open page costs nothing. With
//! reduced motion it is always the finished frame.

use std::cell::RefCell;
use std::f32::consts::TAU;

use modeldive_ui::canvas::Rect;
use modeldive_ui::motion::{ease, lerp, phase, Ease};
use modeldive_ui::Ui;

use crate::shell::icons::{self, Icon};

/// How long a picture plays after its page opens, in seconds.
const PLAY: f32 = 9.0;
/// The frame it rests on.
const REST: f32 = 2.6;
pub const TILE: f32 = 42.0;
pub const STRIP_W: f32 = 190.0;
pub const STRIP_H: f32 = 56.0;

/// The pictures. Pages about the same idea share one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Motif {
    Network,
    Cells,
    Sound,
    Forecast,
    Bars,
    Clusters,
    Tokens,
    Helix,
    Descent,
    Exchange,
    Apart,
    Scan,
    Look,
    Sort,
    Signals,
    Arcs,
    Sum,
    Funnel,
    Loop,
}

fn motif(icon: Icon) -> Motif {
    match icon {
        Icon::Home | Icon::Layers | Icon::Map | Icon::Branch | Icon::Neuron | Icon::Nodes | Icon::Graph | Icon::Play => Motif::Network,
        Icon::Waveform | Icon::Speaker | Icon::Record => Motif::Sound,
        Icon::Trend | Icon::Clock => Motif::Forecast,
        Icon::Bars | Icon::BellCurve | Icon::Gauge | Icon::Leaf | Icon::Star => Motif::Bars,
        Icon::Scatter | Icon::Target | Icon::Vector => Motif::Clusters,
        Icon::Tokens | Icon::Chat | Icon::Book | Icon::Paper | Icon::Card | Icon::Note | Icon::Pencil => Motif::Tokens,
        Icon::Dna => Motif::Helix,
        Icon::Valley | Icon::Wheel => Motif::Descent,
        Icon::Apart => Motif::Apart,
        Icon::Exchange | Icon::Splice | Icon::Split | Icon::Plugin | Icon::Link => Motif::Exchange,
        Icon::Pulse | Icon::Mri | Icon::Shield | Icon::ShieldAlert | Icon::Alert | Icon::Fingerprint | Icon::Lock => Motif::Scan,
        Icon::Eye | Icon::Lens | Icon::Search | Icon::Prism | Icon::Sparkle => Motif::Look,
        Icon::Code | Icon::Terminal => Motif::Sort,
        Icon::Server | Icon::Cloud | Icon::Rocket | Icon::Headset | Icon::Chip => Motif::Signals,
        Icon::Arcs => Motif::Arcs,
        Icon::Sigma => Motif::Sum,
        Icon::Funnel => Motif::Funnel,
        Icon::Robot | Icon::Flask | Icon::Loop | Icon::Settings => Motif::Loop,
        _ => Motif::Cells,
    }
}

thread_local! {
    /// Pages on screen (two in split view): name, when its picture began, when it was last drawn.
    static PLAYING: RefCell<Vec<(&'static str, f64, f64)>> = const { RefCell::new(Vec::new()) };
}

/// The moment to draw for page `name`, waking the next frame while it plays.
fn moment(ui: &mut Ui, name: &'static str, hovered: bool) -> f32 {
    let now = ui.input.time;
    if ui.state.reduced_motion || now <= 0.0 {
        return REST;
    }
    let t = PLAYING.with(|p| {
        let mut p = p.borrow_mut();
        // A page that was not in the frame before this one has just been opened.
        let before = p.iter().map(|e| e.2).filter(|l| *l < now).fold(f64::NEG_INFINITY, f64::max);
        p.retain(|e| e.2 >= before && e.2 <= now);
        let i = p.iter().position(|e| e.0 == name).unwrap_or_else(|| {
            p.push((name, now, now));
            p.len() - 1
        });
        let e = &mut p[i];
        e.2 = now;
        if hovered && (now - e.1) as f32 >= PLAY {
            e.1 = now;
        }
        (now - e.1) as f32
    });
    if t >= PLAY {
        return REST;
    }
    ui.wake_in(1.0 / 30.0);
    t
}

/// The page's icon in a tile. The icon is drawn from side to side as the page opens, and a light
/// runs once around the tile.
pub fn tile(ui: &mut Ui, r: Rect, name: &'static str) {
    let hovered = ui.hover(r);
    let t = moment(ui, name, hovered);
    let c = ui.theme.series;
    ui.canvas.fill_round_rect(r, 11.0, c.with_alpha(if ui.theme.dark { 0.18 } else { 0.11 }));
    let k = ease(Ease::OutCubic, t / 0.7);
    let side = r.w * 0.58;
    let i = Rect::new(r.x + (r.w - side) / 2.0, r.y + (r.h - side) / 2.0 + (1.0 - k) * 4.0, side, side);
    let strong = ui.theme.series_strong;
    ui.canvas.push_clip(Rect::new(r.x, r.y, r.w * k, r.h));
    match name {
        "Hugging Face" => crate::shell::welcome::draw_hf_brand_icon(ui.canvas, i.inset(-3.0)),
        "Kaggle" => crate::shell::welcome::draw_kaggle_brand_icon(ui.canvas, i.inset(-3.0), ui.theme.dark),
        _ => icons::draw_big(ui, icons::for_view(name), i, strong),
    }
    ui.canvas.pop_clip();
    let run = phase(t, 0.3, 1.5, Ease::InOutCubic);
    if run > 0.0 && run < 1.0 {
        for n in 0..9 {
            let (x, y) = around(r, run - n as f32 * 0.018);
            ui.canvas.fill_circle(x, y, 1.9 - n as f32 * 0.16, strong.with_alpha(1.0 - n as f32 * 0.105));
        }
    }
}

/// A point on the edge of `r`, `k` of the way round from the top left.
fn around(r: Rect, k: f32) -> (f32, f32) {
    let k = k.rem_euclid(1.0) * 4.0;
    let f = k.fract();
    match k as usize {
        0 => (r.x + r.w * f, r.y),
        1 => (r.right(), r.y + r.h * f),
        2 => (r.right() - r.w * f, r.bottom()),
        _ => (r.x, r.bottom() - r.h * f),
    }
}

/// The moving picture of page `name` inside `r`.
pub fn strip(ui: &mut Ui, r: Rect, name: &'static str) {
    let hovered = ui.hover(r);
    let t = moment(ui, name, hovered);
    ui.canvas.push_clip(r);
    draw(ui, motif(icons::for_view(name)), r, t);
    ui.canvas.pop_clip();
}

/// The same picture as large as `r` allows, at moment `t` (`None`: the finished frame).
pub fn large(ui: &mut Ui, r: Rect, name: &str, t: Option<f32>) {
    let k = (r.w / STRIP_W).min(r.h / STRIP_H).max(0.2);
    let (w, h) = (STRIP_W, STRIP_H);
    let at = Rect::new((r.x + (r.w - w * k) / 2.0) / k, (r.y + (r.h - h * k) / 2.0) / k, w, h);
    let before = ui.canvas.zoom_in(k);
    ui.canvas.push_clip(at.inset(-6.0));
    draw(ui, motif(icons::for_view(name)), at, t.map_or(REST, |t| t.rem_euclid(PLAY)));
    ui.canvas.pop_clip();
    ui.canvas.zoom_out(before);
}

/// A steady pseudo-random number in 0..1.
fn noise(n: usize) -> f32 {
    ((n as f32 * 12.9898 + 4.1).sin() * 43758.547).rem_euclid(1.0)
}

fn bump(x: f32) -> f32 {
    (1.0 - x * x).max(0.0)
}

fn draw(ui: &mut Ui, m: Motif, r: Rect, t: f32) {
    let th = ui.theme;
    let (a, b, c, d) = (th.series, th.palette[1], th.palette[2], th.palette[3]);
    let faint = th.axis;
    let cy = r.y + r.h / 2.0;
    let come = ease(Ease::OutCubic, t / 0.9);
    let cv = &mut *ui.canvas;
    match m {
        Motif::Network => {
            let layers = [3usize, 5, 5, 2];
            let at = |l: usize, i: usize| (r.x + 12.0 + l as f32 * (r.w - 24.0) / 3.0, cy + (i as f32 - (layers[l] - 1) as f32 / 2.0) * 11.5);
            let front = (t * 1.25).rem_euclid(4.6) - 0.4;
            for l in 0..3 {
                for i in 0..layers[l] {
                    for j in 0..layers[l + 1] {
                        let (p, q) = (at(l, i), at(l + 1, j));
                        cv.line(p.0, p.1, lerp(p.0, q.0, come), lerp(p.1, q.1, come), 0.8, faint.with_alpha(0.55));
                        let k = front - l as f32;
                        if (0.0..1.0).contains(&k) && noise(l * 31 + i * 7 + j) > 0.45 {
                            cv.fill_circle(lerp(p.0, q.0, k), lerp(p.1, q.1, k), 1.6, b);
                        }
                    }
                }
            }
            for (l, n) in layers.iter().enumerate() {
                for i in 0..*n {
                    let p = at(l, i);
                    let lit = bump((front - l as f32) * 1.6) * (0.4 + 0.6 * noise(l * 9 + i));
                    cv.fill_circle(p.0, p.1, 3.2 + lit * 1.6, a.mix(b, lit));
                }
            }
        }
        Motif::Cells => {
            let (cols, rows) = (15usize, 4usize);
            let (w, h) = (r.w / cols as f32, r.h / rows as f32);
            for x in 0..cols {
                for y in 0..rows {
                    let seen = phase(t, (x + y) as f32 * 0.045, 0.4, Ease::OutCubic);
                    let wave = 0.5 + 0.5 * (x as f32 * 0.55 + y as f32 * 0.8 - t * 2.4).sin();
                    let v = (0.25 + 0.75 * noise(x * 13 + y * 5)) * (0.35 + 0.65 * wave);
                    let q = Rect::new(r.x + x as f32 * w + 1.5, r.y + y as f32 * h + 1.5, w - 3.0, h - 3.0);
                    cv.fill_round_rect(q, 2.5, if (x + y) % 5 == 0 { b } else { a }.with_alpha(v * seen));
                }
            }
        }
        Motif::Sound => {
            let n = 38;
            let w = r.w / n as f32;
            for i in 0..n {
                let x = i as f32 / n as f32;
                let env = (x * std::f32::consts::PI).sin();
                let v = ((x * 19.0 - t * 5.0).sin() * 0.5 + (x * 7.0 + t * 3.1).sin() * 0.5).abs();
                let h = (3.0 + (r.h - 6.0) * env * (0.15 + 0.85 * v)) * come;
                cv.fill_round_rect(Rect::new(r.x + i as f32 * w + 1.0, cy - h / 2.0, w - 2.0, h), 1.4, a.mix(b, x));
            }
        }
        Motif::Forecast => {
            let f = |x: f32| cy + ((x * 11.0).sin() * 0.55 + (x * 27.0).sin() * 0.2) * r.h * 0.36 - (x - 0.5) * r.h * 0.3;
            let now = 0.62;
            let known = phase(t, 0.0, 1.0, Ease::InOutCubic) * now;
            let next = phase(t.rem_euclid(4.5), 1.1, 1.3, Ease::OutCubic);
            let line: Vec<(f32, f32)> = (0..=60).map(|i| i as f32 / 60.0 * known).map(|x| (r.x + x * r.w, f(x))).collect();
            for band in [3.0f32, 2.0, 1.0] {
                for i in 0..24 {
                    let k = i as f32 / 24.0;
                    if k > next {
                        break;
                    }
                    let x = now + (1.0 - now) * k;
                    let h = band * 5.5 * k + 1.0;
                    cv.fill_rect(Rect::new(r.x + x * r.w, f(x) - h, r.w * (1.0 - now) / 24.0 + 0.5, h * 2.0), b.with_alpha(0.16));
                }
            }
            cv.polyline(&line, 1.8, a);
            if next > 0.0 {
                let ahead: Vec<(f32, f32)> = (0..=24).map(|i| now + (1.0 - now) * next * i as f32 / 24.0).map(|x| (r.x + x * r.w, f(x))).collect();
                cv.polyline(&ahead, 1.8, b);
            }
        }
        Motif::Bars => {
            let n = 11;
            let w = r.w / n as f32;
            for i in 0..n {
                let x = (i as f32 - 5.0) / 3.0;
                let v = (-x * x / 2.0).exp() * 0.8 + 0.12 + 0.07 * (t * 1.9 + i as f32 * 1.3).sin();
                let h = r.h * v * phase(t, i as f32 * 0.05, 0.8, Ease::OutBack);
                cv.fill_round_rect(Rect::new(r.x + i as f32 * w + 2.5, r.bottom() - h, w - 5.0, h), 3.0, if i == 5 { b } else { a.with_alpha(0.55 + 0.4 * v) });
            }
        }
        Motif::Clusters => {
            let homes = [(0.2f32, 0.4f32, a), (0.52, 0.66, b), (0.82, 0.32, c)];
            for i in 0..48 {
                let (hx, hy, col) = homes[i % 3];
                let k = phase(t, noise(i) * 0.5, 1.3, Ease::InOutCubic);
                let turn = noise(i + 90) * TAU + t * 0.5;
                let away = noise(i + 200).sqrt();
                let to = (r.x + hx * r.w + turn.cos() * away * 20.0, r.y + hy * r.h + turn.sin() * away * 13.0);
                let from = (r.x + noise(i + 40) * r.w, r.y + noise(i + 60) * r.h);
                cv.fill_circle(lerp(from.0, to.0, k), lerp(from.1, to.1, k), 2.0, faint.mix(col, k));
            }
        }
        Motif::Tokens => {
            let widths = [30.0f32, 18.0, 38.0, 24.0, 32.0, 20.0, 34.0, 26.0];
            let cols = [a, b, c, d];
            for row in 0..2 {
                let mut x = r.x;
                for i in 0..5 {
                    let n = i + row * 3;
                    let w = widths[n % 8];
                    let k = phase(t.rem_euclid(5.0), (i + row * 5) as f32 * 0.16, 0.45, Ease::OutBack);
                    if k <= 0.0 || x + w > r.right() {
                        break;
                    }
                    let q = Rect::new(x, r.y + 5.0 + row as f32 * 25.0 + (1.0 - k) * 9.0, w, 19.0);
                    let col = cols[n % 4];
                    cv.fill_round_rect(q, 5.0, col.with_alpha(0.2 * k.min(1.0)));
                    cv.stroke_round_rect(q, 5.0, 1.2, col.with_alpha(0.9 * k.min(1.0)));
                    cv.fill_round_rect(Rect::new(q.x + 6.0, q.y + 8.0, w - 12.0, 3.0), 1.5, col.with_alpha(k.min(1.0)));
                    x += w + 6.0;
                }
            }
        }
        Motif::Helix => {
            let n = 26;
            for i in 0..n {
                let x = r.x + 4.0 + i as f32 * (r.w - 8.0) / (n - 1) as f32;
                let q = i as f32 * 0.5 + t * 1.5;
                let (y0, y1) = (cy + q.sin() * r.h * 0.4 * come, cy - q.sin() * r.h * 0.4 * come);
                let near = 0.5 + 0.5 * q.cos();
                cv.line(x, y0, x, y1, 1.0, faint.with_alpha(0.7));
                cv.fill_circle(x, y0, 1.6 + 1.5 * near, a.with_alpha(0.5 + 0.5 * near));
                cv.fill_circle(x, y1, 3.1 - 1.5 * near, b.with_alpha(1.0 - 0.5 * near));
            }
        }
        Motif::Descent => {
            let f = |x: f32| r.y + 6.0 + (r.h - 14.0) * (1.0 - (2.0 * x - 1.15).powi(2) * 0.72 - 0.1 * (x * 17.0).sin()).clamp(0.0, 1.0);
            let curve: Vec<(f32, f32)> = (0..=70).map(|i| i as f32 / 70.0).map(|x| (r.x + x * r.w, f(x))).collect();
            cv.fill_under(&curve, r.bottom(), a.with_alpha(0.12));
            cv.polyline(&curve, 1.7, a);
            let q = t.rem_euclid(4.5);
            // Steps get smaller as the slope does.
            let place = |n: f32| 0.02 + 0.55 * (1.0 - (-n * 0.42).exp());
            let steps = (q * 3.0).min(9.0);
            for i in 0..=steps as usize {
                let x = place(i as f32);
                cv.fill_circle(r.x + x * r.w, f(x) - 3.0, 1.6, b.with_alpha(0.5));
            }
            let x = place(steps);
            cv.fill_circle(r.x + x * r.w, f(x) - 4.5, 4.4, b);
        }
        Motif::Exchange => {
            let k = ease(Ease::InOutCubic, 0.5 - 0.5 * (t * 1.35).cos());
            for i in 0..4 {
                let y = r.y + 4.0 + i as f32 * 13.0;
                let lift = (k * std::f32::consts::PI).sin() * 5.0;
                let (l, q) = (r.x + 8.0, r.right() - 68.0);
                let (x0, x1) = if i % 2 == 0 { (lerp(l, q, k), lerp(q, l, k)) } else { (l, q) };
                cv.fill_round_rect(Rect::new(x0, y - lift * (i % 2 == 0) as u8 as f32, 60.0, 9.0), 3.0, a.with_alpha(0.55 + 0.1 * i as f32));
                cv.fill_round_rect(Rect::new(x1, y + lift * (i % 2 == 0) as u8 as f32, 60.0, 9.0), 3.0, b.with_alpha(0.55 + 0.1 * i as f32));
            }
        }
        Motif::Apart => {
            // A stack of blocks opens, one leaves, and comes back somewhere else.
            let open = ease(Ease::InOutCubic, 0.5 - 0.5 * (t * 1.2).cos());
            let w = 15.0;
            for i in 0..7 {
                let gap = lerp(1.5, 9.0, open);
                let x = r.x + r.w / 2.0 + (i as f32 - 3.0) * (w * 0.62 + gap) - w / 2.0;
                let out = i == 4;
                let y = if out { lerp(9.0, 1.0, open) } else { 9.0 };
                let slab = Rect::new(x, r.y + y, w, r.h - 18.0);
                cv.fill_round_rect(slab, 3.5, if out { b.with_alpha(0.9) } else { a.with_alpha(0.28 + 0.08 * i as f32) });
                cv.stroke_round_rect(slab, 3.5, 1.0, if out { b } else { a.with_alpha(0.75) });
            }
        }
        Motif::Scan => {
            let beat = |x: f32| {
                let p = (x * 3.0).fract();
                cy + 4.0 - if (0.4..0.47).contains(&p) { (p - 0.4) * 340.0 } else if (0.47..0.56).contains(&p) { 23.8 - (p - 0.47) * 390.0 } else if (0.56..0.62).contains(&p) { -11.3 + (p - 0.56) * 188.0 } else { 0.0 }
            };
            let head = (t * 0.42).rem_euclid(1.25);
            let all: Vec<(f32, f32)> = (0..=130).map(|i| i as f32 / 130.0).map(|x| (r.x + x * r.w, beat(x))).collect();
            cv.polyline(&all, 1.1, faint);
            let lit: Vec<(f32, f32)> = all.iter().copied().filter(|p| ((p.0 - r.x) / r.w - head) <= 0.0).collect();
            if lit.len() > 1 {
                cv.polyline(&lit, 1.9, a);
            }
            if let Some(p) = lit.last().filter(|_| head < 1.0) {
                cv.fill_circle(p.0, p.1, 6.5, b.with_alpha(0.25));
                cv.fill_circle(p.0, p.1, 3.0, b);
            }
        }
        Motif::Look => {
            let g = 7.0;
            let (cols, rows) = ((r.w / g) as usize, (r.h / g) as usize);
            let lens = (r.x + r.w * (0.5 + 0.36 * (t * 0.85 - 1.2).sin()), cy + (t * 1.3).sin() * 6.0);
            for x in 0..cols {
                for y in 0..rows {
                    let (px, py) = (r.x + (x as f32 + 0.5) * g, r.y + (y as f32 + 0.5) * g);
                    let near = 1.0 - ((px - lens.0).hypot(py - lens.1) / 24.0).min(1.0);
                    let v = noise(x * 17 + y * 29);
                    let col = faint.mix(if v > 0.6 { b } else { a }, (near * 2.2).min(1.0));
                    cv.fill_circle(px, py, 1.2 + near * 1.9 * v, col);
                }
            }
            cv.stroke_circle(lens.0, lens.1, 21.0, 1.8, a);
            cv.line(lens.0 + 15.0, lens.1 + 15.0, lens.0 + 22.0, lens.1 + 22.0, 2.6, a);
        }
        Motif::Sort => {
            let n = 12;
            let w = r.w / n as f32;
            // Every bar slides from a shuffled place to its own, then the shuffle comes back.
            let q = t.rem_euclid(5.2);
            for i in 0..n {
                let start = (i * 7 + 5) % n;
                let k = phase(q, 0.5 + i as f32 * 0.13, 0.55, Ease::InOutCubic) - phase(q, 4.6, 0.6, Ease::InOutCubic);
                let x = r.x + lerp(start as f32, i as f32, k) * w;
                let h = (i + 1) as f32 / n as f32 * (r.h - 6.0);
                let moving = bump(k * 2.0 - 1.0);
                cv.fill_round_rect(Rect::new(x + 2.0, r.bottom() - h, w - 4.0, h), 2.5, a.mix(b, moving));
            }
        }
        Motif::Signals => {
            let hub = (r.x + r.w / 2.0, cy);
            for i in 0..6 {
                let side = if i < 3 { -1.0 } else { 1.0 };
                let p = (hub.0 + side * (r.w * 0.42 - (i % 3 == 1) as u8 as f32 * -6.0), cy + ((i % 3) as f32 - 1.0) * 20.0);
                cv.line(hub.0, hub.1, lerp(hub.0, p.0, come), lerp(hub.1, p.1, come), 1.0, faint);
                let k = (t * 0.7 + i as f32 * 0.37).fract();
                let k2 = if i % 2 == 0 { k } else { 1.0 - k };
                cv.fill_circle(lerp(hub.0, p.0, k2), lerp(hub.1, p.1, k2), 2.2, b);
                cv.fill_round_rect(Rect::new(p.0 - 7.0, p.1 - 5.0, 14.0, 10.0), 3.0, a.with_alpha(0.85 * come));
            }
            let ring = (t * 0.8).fract();
            cv.stroke_circle(hub.0, hub.1, 11.0 + ring * 12.0, 1.3, a.with_alpha(1.0 - ring));
            cv.fill_circle(hub.0, hub.1, 10.0, a);
        }
        Motif::Arcs => {
            let n = 8;
            let x = |i: usize| r.x + 10.0 + i as f32 * (r.w - 20.0) / (n - 1) as f32;
            let base = r.bottom() - 8.0;
            let to = 1 + (t * 1.1) as usize % (n - 1);
            let k = ease(Ease::OutCubic, (t * 1.1).fract() * 1.8);
            for from in 0..to {
                let strength = 0.25 + 0.75 * noise(from * 5 + to * 11);
                let (x0, x1) = (x(to), x(from));
                let high = ((x0 - x1) * 0.33).min(r.h - 14.0);
                let pts: Vec<(f32, f32)> = (0..=20).map(|s| s as f32 / 20.0 * k).map(|s| (lerp(x0, x1, s), base - 4.0 * high * s * (1.0 - s) * 0.95)).collect();
                cv.polyline(&pts, 0.8 + strength * 1.8, b.with_alpha(0.3 + 0.7 * strength));
            }
            for i in 0..n {
                cv.fill_circle(x(i), base, if i == to { 5.0 } else { 3.6 }, if i == to { b } else { a });
            }
        }
        Motif::Sum => {
            let end = r.right() - 20.0;
            let q = t.rem_euclid(3.6);
            for i in 0..3 {
                let y = cy + (i as f32 - 1.0) * 19.0;
                let col = [a, b, c][i];
                let go = phase(q, 0.5 + i as f32 * 0.2, 0.9, Ease::InOutCubic);
                cv.line(r.x + 62.0, y, end, cy, 1.0, faint);
                cv.fill_round_rect(Rect::new(r.x + 4.0, y - 7.0, 24.0, 14.0), 4.0, col.with_alpha(0.3));
                cv.fill_round_rect(Rect::new(r.x + 38.0, y - 7.0, 24.0, 14.0), 4.0, col);
                cv.line(r.x + 31.0, y - 2.0, r.x + 35.0, y + 2.0, 1.2, th.muted);
                cv.line(r.x + 35.0, y - 2.0, r.x + 31.0, y + 2.0, 1.2, th.muted);
                cv.fill_circle(lerp(r.x + 62.0, end, go), lerp(y, cy, go), 3.2 * (1.0 - phase(q, 1.7, 0.2, Ease::Linear)), col);
            }
            let full = phase(q, 1.4, 0.5, Ease::OutBack);
            cv.stroke_circle(end, cy, 13.0, 1.5, a);
            cv.fill_circle(end, cy, 10.5 * full.max(0.0), a);
        }
        Motif::Funnel => {
            let neck = 7.0;
            let half = |x: f32| lerp(r.h * 0.48, neck, ease(Ease::Smooth, (x / 0.6).min(1.0)));
            for s in [-1.0f32, 1.0] {
                let edge: Vec<(f32, f32)> = (0..=30).map(|i| i as f32 / 30.0).map(|x| (r.x + x * r.w, cy + s * half(x))).collect();
                cv.polyline(&edge, 1.4, faint);
            }
            for i in 0..42 {
                let x = (noise(i) + t * 0.16).fract();
                let keep = i % 3 != 0;
                if !keep && x > 0.5 {
                    continue;
                }
                let y = cy + (noise(i + 70) * 2.0 - 1.0) * (half(x) - 4.0);
                let col = if keep { a.mix(b, ((x - 0.5) * 4.0).clamp(0.0, 1.0)) } else { th.muted.with_alpha(1.0 - x * 2.0) };
                cv.fill_circle(r.x + x * r.w, y, 2.0, col);
            }
        }
        Motif::Loop => {
            let stops = 4;
            let q = t * 0.75;
            let on = |k: f32| {
                let s = k * TAU;
                (r.x + r.w / 2.0 + s.cos() * r.w * 0.42, cy + (2.0 * s).sin() * r.h * 0.34)
            };
            let path: Vec<(f32, f32)> = (0..=80).map(|i| on(i as f32 / 80.0 * come)).collect();
            cv.polyline(&path, 1.3, faint);
            for i in 0..stops {
                let k = i as f32 / stops as f32 + 0.06;
                let near = bump(((q * 0.45 - k + 0.5).rem_euclid(1.0) - 0.5) * 7.0);
                let p = on(k);
                cv.fill_circle(p.0, p.1, 5.0 + near * 2.5, a.mix(b, near));
            }
            for n in 0..8 {
                let p = on(q * 0.45 - n as f32 * 0.008);
                cv.fill_circle(p.0, p.1, 3.0 - n as f32 * 0.3, b.with_alpha(1.0 - n as f32 * 0.11));
            }
        }
    }
}

/// The icon for a card titled `title` (English), from the words in it.
fn for_title(title: &str) -> Option<Icon> {
    let l = title.to_lowercase();
    let has = |w: &[&str]| w.iter().any(|w| l.contains(w));
    Some(if has(&["loss", "learning rate", "forecast", "over time"]) {
        Icon::Trend
    } else if has(&["memory", "hardware", "ram"]) && !has(&["param", "program", "framework"]) {
        Icon::Chip
    } else if has(&["compar", "before", "side-by-side", "overlap", "versus", "against"]) {
        Icon::Split
    } else if has(&["tree", "branch", "route", "routing", "expert", "merge"]) {
        Icon::Branch
    } else if has(&["check", "verif", "fidelity", "safety", "licen", "trust"]) {
        Icon::Shield
    } else if has(&["layer", "block", "stack"]) {
        Icon::Layers
    } else if has(&["number type", "accuracy", "distribution", "metric", "score", "rate", "values", "spread", "result", "evidence"]) {
        Icon::Bars
    } else if has(&["token", "vocabul"]) {
        Icon::Tokens
    } else if has(&["matrix", "tensor", "weight", "heat", "adapter"]) {
        Icon::Matrix
    } else if has(&["pipeline", "input", "output", "flow", "network", "architecture", "component"]) {
        Icon::Map
    } else if has(&["family", "kind", "about", "summary", "verdict", "report"]) {
        Icon::Card
    } else if has(&["setting", "hyper", "option", "recipe", "blueprint", "roadmap"]) {
        Icon::Settings
    } else if has(&["note", "prompt", "generation", "guess", "answer"]) {
        Icon::Chat
    } else if has(&["run", "session", "history", "recent"]) {
        Icon::Clock
    } else if has(&["protein", "dna", "gene", "phylogen"]) {
        Icon::Dna
    } else if has(&["steer", "direction"]) {
        Icon::Wheel
    } else if has(&["file", "dataset", "data"]) {
        Icon::Database
    } else if has(&["complexity", "time", "speed", "profile"]) {
        Icon::Gauge
    } else {
        return None;
    })
}

/// Draws a card's icon in `r` (the hook behind `Ui::panel`); false when the title suggests none.
pub fn panel_icon(ui: &mut Ui, title: &str, r: Rect) -> bool {
    let Some(icon) = crate::lang::english_of(title).and_then(|t| for_title(&t)) else { return false };
    let c = ui.theme.series;
    ui.canvas.fill_round_rect(r, 6.0, c.with_alpha(if ui.theme.dark { 0.18 } else { 0.10 }));
    icons::draw(ui, icon, r.inset((r.w - 14.0) / 2.0), c);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every picture draws at any moment, at any size, and really moves.
    #[test]
    fn pictures_move() {
        use modeldive_ui::canvas::Canvas;
        use modeldive_ui::{Input, Text, Theme, UiState};
        let all = [
            Motif::Network, Motif::Cells, Motif::Sound, Motif::Forecast, Motif::Bars, Motif::Clusters, Motif::Tokens, Motif::Helix, Motif::Descent, Motif::Exchange, Motif::Apart, Motif::Scan, Motif::Look, Motif::Sort, Motif::Signals, Motif::Arcs, Motif::Sum, Motif::Funnel, Motif::Loop,
        ];
        for m in all {
            let frame = |t: f32, w: f32, h: f32| {
                let mut cv = Canvas::new(400, 120, 2.0);
                let mut st = UiState::default();
                let input = Input::default();
                let (mut text, theme) = (Text::new(), Theme::light());
                let mut ui = Ui { canvas: &mut cv, text: &mut text, input: &input, theme: &theme, state: &mut st, blocked: None };
                draw(&mut ui, m, Rect::new(5.0, 2.0, w, h), t);
                cv.px.clone()
            };
            let (x, y) = (frame(1.7, STRIP_W, STRIP_H), frame(2.3, STRIP_W, STRIP_H));
            assert!(x != y, "{m:?} stands still");
            for t in [0.0, 0.01, 4.99, 8.9] {
                frame(t, 3.0, 2.0);
                frame(t, STRIP_W, STRIP_H);
            }
        }
    }

    #[test]
    fn titles_have_icons() {
        assert_eq!(for_title("Memory to run"), Some(Icon::Chip));
        assert_eq!(for_title("Parameters"), None);
        assert_eq!(for_title("Trees"), Some(Icon::Branch));
    }
}
