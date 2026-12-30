//! What stands on the big stage of a page in space before it has been run: a large moving picture
//! of the kind of thing that will stand there, the one press that makes it, and one sentence.
//! The picture carries no figures: only the number of layers is taken from the open model. While
//! the work runs the same picture stays, with what is happening under it.
//!
//! It moves for a while after the page opens and whenever the pointer is over it, then rests
//! where it is, so a page left open costs nothing.

use std::cell::RefCell;
use std::f32::consts::TAU;

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{audit, ButtonKind, Ui};

use super::stagecraft as sc;

/// Which picture stands there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ghost {
    /// A corridor of layers with threads running through it to one answer.
    World,
    /// A cloud of words, some of them joined by a path.
    Galaxy,
    /// A valley with a ball rolling to its floor.
    Land,
    /// Steps rising layer by layer, one column for every word.
    Steps,
    /// Two kinds of texts drawing apart, floor by floor.
    Apart,
    /// A disc of neurons around the chosen one, and what makes it fire above it.
    Neuron,
    /// Slices of weights and the light that reads them.
    Scan,
}

/// The first sentence of `text`, in scripts with their own full stop too. A very long one ends
/// where it pauses, never inside a word.
pub fn first_sentence(text: &str) -> String {
    if let Some((i, c)) = text.char_indices().find(|(i, c)| *i >= 12 && matches!(c, '。' | '।' | '۔')) {
        return text[..i + c.len_utf8()].to_string();
    }
    let say = sc::one_sentence(text);
    let Some(cut) = say.strip_suffix('…').filter(|_| !text.starts_with(say.as_str())) else { return say };
    let pause = |of: &[char]| cut.char_indices().rfind(|(i, c)| *i > cut.len() / 2 && of.contains(c)).map(|(i, _)| cut[..i].trim_end().to_string());
    let mut short = pause(&['—', '–', ';', '；', '؛']).or_else(|| pause(&[',', '，', '、', '،'])).unwrap_or(say);
    // Nor inside brackets that would stay open.
    if let Some(i) = short.rfind(['(', '（']).filter(|i| !short[*i..].contains([')', '）'])) {
        short.truncate(i);
        short.truncate(short.trim_end().len());
    }
    short
}

/// The page's header with only the first sentence of `full` under the title; pointing at it (or
/// at the ⓘ) says the rest.
pub fn header(ui: &mut Ui, r: Rect, title: &str, full: &str) -> Rect {
    let say = first_sentence(full);
    let body = super::header(ui, r, title, &say);
    if say.len() < full.len() {
        let line = ui.at(r, 0.0, (r.w * 0.6).min(860.0), r.y + 28.0, (body.y - r.y - 44.0).max(18.0));
        ui.tooltip(line, full.to_string());
    }
    body
}

/// How long the picture moves by itself after its page opens, in seconds.
const PLAY: f64 = 24.0;

thread_local! {
    /// The pictures on screen: which, how far each has moved, when it began and was last drawn.
    static MOVED: RefCell<Vec<(Ghost, f32, f64, f64)>> = const { RefCell::new(Vec::new()) };
}

/// The moment of the picture to draw, waking the next frame while it moves.
fn moment(ui: &mut Ui, g: Ghost, awake: bool) -> f32 {
    /// A moment at which every picture is well composed.
    const REST: f32 = 3.4;
    let now = ui.input.time;
    if ui.state.reduced_motion || now <= 0.0 {
        return REST;
    }
    let (at, moving) = MOVED.with(|m| {
        let mut m = m.borrow_mut();
        m.retain(|e| now >= e.3 && now - e.3 < PLAY * 4.0);
        let i = m.iter().position(|e| e.0 == g).unwrap_or_else(|| {
            m.push((g, REST, now, now));
            m.len() - 1
        });
        let e = &mut m[i];
        let gap = now - e.3;
        // Not drawn for a while (another page was open): it starts moving again.
        if gap > PLAY / 2.0 {
            e.2 = now;
        }
        let moving = awake || now - e.2 < PLAY;
        if moving {
            e.1 += gap.min(0.1) as f32;
        }
        e.3 = now;
        (e.1, moving)
    });
    if moving {
        ui.state.animating = true;
    }
    at
}

/// The stage before anything was run. `parts` is the number of layers of the open model; `say`
/// is the sentence under the picture; the press carries out the page's `action`. True when pressed.
pub fn stage(ui: &mut Ui, r: Rect, g: Ghost, parts: usize, say: &str, action: &'static str, label: &str) -> bool {
    let short = first_sentence(say);
    let w = (ui.button_width(label) + 34.0).clamp(150.0, (r.w - 24.0).max(150.0));
    let mut b = Rect::new(r.x + (r.w - w) / 2.0, r.bottom() - 48.0, w, 40.0);
    if r.h < 220.0 {
        // A low window: the picture has all of it, the press lies on it, the words come on hover.
        sc::ground(ui, r);
        art(ui, r, r.inset(6.0), g, parts, false);
        ui.tooltip(r, say.to_string());
    } else {
        b.y = picture(ui, r, g, parts, &short, say, false, 58.0).y - 52.0;
    }
    audit::bind(action);
    ui.button(b, label, ButtonKind::Primary)
}

/// How the page's own button looks: while the stage above asks for the same press, it steps back.
pub fn beside(empty: bool) -> ButtonKind {
    if empty { ButtonKind::Normal } else { ButtonKind::Primary }
}

/// The same stage while the work runs: what is happening, and how far it is when that is known.
pub fn working(ui: &mut Ui, r: Rect, g: Ghost, parts: usize, message: &str, k: f32) {
    let foot = picture(ui, r, g, parts, message, message, true, 34.0);
    ui.state.animating = true;
    if k > 0.0 {
        let w = (r.w * 0.4).clamp(100.0, 360.0);
        ui.progress(Rect::new(r.x + (r.w - w) / 2.0, foot.y - 18.0, w, 5.0), k);
    } else {
        ui.spinner(r.x + r.w / 2.0, foot.y - 20.0, 8.0);
    }
}

/// The ground, the sentence, and the picture in what is left above `over` points of room.
#[allow(clippy::too_many_arguments)]
fn picture(ui: &mut Ui, r: Rect, g: Ghost, parts: usize, say: &str, full: &str, awake: bool, over: f32) -> Rect {
    sc::ground(ui, r);
    let foot = sc::caption(ui, r, say, full, 14.0);
    art(ui, r, Rect::new(r.x + 12.0, r.y + 12.0, r.w - 24.0, foot.y - over - r.y - 16.0), g, parts, awake);
    foot
}

/// The picture in `a`, moving while the stage `r` is pointed at.
fn art(ui: &mut Ui, r: Rect, a: Rect, g: Ghost, parts: usize, awake: bool) {
    if a.w < 120.0 || a.h < 60.0 {
        return;
    }
    let hovered = ui.hover(r);
    let t = moment(ui, g, awake || hovered);
    ui.canvas.push_clip(a);
    draw(ui, a, g, parts, t);
    ui.canvas.pop_clip();
    // The picture shows what will come, and must not be taken for a result.
    let (says, c) = (crate::lang::tr("Example"), ui.theme.warning);
    let w = ui.text_width(&says, 11.5, modeldive_ui::Font::Medium) + 14.0;
    let at = ui.at(r, 12.0, w, r.y + 12.0, 20.0);
    ui.badge(at.x, at.y, &says, c);
}

/// Where the eye stands: everything is turned about the upright line, tipped, and made smaller
/// with distance.
struct Eye {
    x: f32,
    y: f32,
    size: f32,
    turn: f32,
    tip: f32,
}

impl Eye {
    /// The eye that sees all of `about` in `r`, as large as it goes, at `turn` and wherever else
    /// it turns to (`also`), so that the picture keeps its size while it moves.
    fn on(r: Rect, turn: f32, tip: f32, also: &[f32], about: &[[f32; 3]]) -> Eye {
        let (mut lo, mut hi) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
        for a in also.iter().chain([&turn]) {
            let e = Eye { x: 0.0, y: 0.0, size: 1.0, turn: *a, tip };
            for p in about {
                let q = e.see(*p);
                lo = (lo.0.min(q.0), lo.1.min(q.1));
                hi = (hi.0.max(q.0), hi.1.max(q.1));
            }
        }
        let size = (r.w / (hi.0 - lo.0).max(0.1)).min(r.h / (hi.1 - lo.1).max(0.1)) * 0.96;
        Eye { x: r.x + r.w / 2.0 - (lo.0 + hi.0) / 2.0 * size, y: r.y + r.h / 2.0 - (lo.1 + hi.1) / 2.0 * size, size, turn, tip }
    }

    /// The place on the page of a point (y is up), and how large things are there.
    fn see(&self, p: [f32; 3]) -> (f32, f32, f32) {
        let (s, c) = self.turn.sin_cos();
        let (x, z) = (p[0] * c - p[2] * s, p[0] * s + p[2] * c);
        let (ts, tc) = self.tip.sin_cos();
        let (y, z) = (p[1] * tc + z * ts, z * tc - p[1] * ts);
        let k = 4.6 / (4.6 + z).max(0.6);
        (self.x + x * k * self.size, self.y - y * k * self.size, k)
    }
}

/// A steady number in 0..1 for place `n`.
fn noise(n: usize) -> f32 {
    ((n as f32 * 12.9898 + 4.1).sin() * 43758.547).rem_euclid(1.0)
}

fn quad(ui: &mut Ui, p: [(f32, f32, f32); 4], c: Color) {
    let q = p.map(|v| (v.0, v.1));
    ui.canvas.fill_triangle([q[0], q[1], q[2]], c);
    ui.canvas.fill_triangle([q[0], q[2], q[3]], c);
    if c.a >= 1.0 {
        // Over the seam between the two.
        ui.canvas.fill_triangle([q[0], q[1], q[3]], c);
        ui.canvas.fill_triangle([q[1], q[2], q[3]], c);
    }
}

fn outline(ui: &mut Ui, p: [(f32, f32, f32); 4], w: f32, c: Color) {
    let q: Vec<(f32, f32)> = p.iter().chain(&p[..1]).map(|v| (v.0, v.1)).collect();
    ui.canvas.polyline(&q, w, c);
}

/// The eight corners of a box about the middle.
fn corners(x: f32, y0: f32, y1: f32, z: f32) -> [[f32; 3]; 8] {
    std::array::from_fn(|i| [if i & 1 == 0 { -x } else { x }, if i & 2 == 0 { y0 } else { y1 }, if i & 4 == 0 { -z } else { z }])
}

/// The rim of a round thing, and what stands over it.
fn drum(x: f32, y0: f32, y1: f32, z: f32) -> Vec<[f32; 3]> {
    (0..24).map(|i| i as f32 / 12.0 * TAU).flat_map(|a| [[a.cos() * x, y0, a.sin() * z], [a.cos() * x, y1, a.sin() * z]]).collect()
}

/// 1 at the middle, 0 from one away.
fn near(x: f32) -> f32 {
    (1.0 - x.abs()).max(0.0).powi(2)
}

/// Draw picture `g` in `r` at moment `t`.
pub fn draw(ui: &mut Ui, r: Rect, g: Ghost, parts: usize, t: f32) {
    let th = ui.theme.clone();
    let (blue, warm, third, fourth) = (th.series, th.palette[1], th.palette[2], th.palette[3]);
    let paper = th.surface;
    match g {
        Ghost::World => {
            let n = parts.clamp(3, 32);
            // Long and seen from the side: it stretches with the room.
            let half = (r.w / r.h.max(1.0) * 0.72).clamp(1.0, 2.6);
            let eye = Eye::on(r, 0.42 + 0.10 * (t * 0.35).sin(), 0.22, &[0.32, 0.52], &[corners(1.2 * half, -0.42, 0.42, 0.42), corners(0.78 * half, -0.62, 0.62, 0.62)].concat());
            let size = eye.size;
            let front = (t * 0.42).rem_euclid(1.35) * 2.0 - 1.15;
            let threads = 6;
            let thread = |k: usize, u: f32| {
                let a = k as f32 / threads as f32 * TAU;
                let x = u * half;
                // They swim along the corridor and meet in the answer.
                let open = 1.0 - ((u - 0.86) / 0.3).clamp(0.0, 1.0);
                [x, (a + u * 2.2).sin() * 0.36 * open, (a + u * 2.2).cos() * 0.36 * open]
            };
            // Far walls first.
            let mut walls: Vec<usize> = (0..n).collect();
            let place = |i: usize| -0.78 + 1.56 * i as f32 / (n - 1) as f32;
            walls.sort_by(|a, b| eye.see([place(*a) * half, 0.0, 0.0]).2.total_cmp(&eye.see([place(*b) * half, 0.0, 0.0]).2));
            for k in 0..threads {
                let line: Vec<(f32, f32)> = (0..=48).map(|i| eye.see(thread(k, -1.12 + 2.28 * i as f32 / 48.0))).map(|p| (p.0, p.1)).collect();
                ui.canvas.polyline(&line, 1.8, th.axis);
            }
            for i in walls {
                let x = place(i) * half;
                let lit = near((place(i) - front) * 4.0);
                let (h, d) = (0.62, 0.62);
                let p = [[x, -h, -d], [x, h, -d], [x, h, d], [x, -h, d]].map(|p| eye.see(p));
                quad(ui, p, blue.with_alpha(if th.dark { 0.13 } else { 0.10 } + 0.34 * lit));
                outline(ui, p, 1.4 + lit, blue.with_alpha(0.55 + 0.45 * lit));
            }
            for k in 0..threads {
                let p = eye.see(thread(k, front.clamp(-1.12, 1.16)));
                ui.canvas.fill_circle(p.0, p.1, 5.0 * p.2 * (size / 220.0).clamp(0.6, 1.6), warm);
                let s = eye.see(thread(k, -1.12));
                ui.canvas.fill_circle(s.0, s.1, 6.0 * (size / 220.0).clamp(0.6, 1.6), third);
            }
            let e = eye.see([1.16 * half, 0.0, 0.0]);
            let beat = near((front - 1.12) * 5.0);
            ui.canvas.fill_circle(e.0, e.1, size * (0.13 + 0.05 * beat), warm.with_alpha(0.20));
            ui.canvas.fill_circle(e.0, e.1, size * (0.075 + 0.02 * beat), warm);
        }
        Ghost::Galaxy => {
                        let hues = [blue, warm, third, fourth, th.palette[4], th.palette[5]];
            let wide = (r.w / r.h.max(1.0)).clamp(1.0, 1.9) / 1.4;
            let eye = Eye::on(r, t * 0.16, 0.32, &[], &drum(0.95 * wide + 0.26, -0.42, 0.42, 0.95 * wide + 0.26));
            let mut dots: Vec<(f32, f32, f32, Color)> = (0..620)
                .map(|i| {
                    let c = i % hues.len();
                    let a = c as f32 / hues.len() as f32 * TAU;
                    let mid = [a.cos() * 0.95 * wide, (noise(c + 900) - 0.5) * 0.9, a.sin() * 0.95 * wide];
                    let d = 0.42 * noise(i * 3 + 1).sqrt();
                    let (u, v) = (noise(i * 3 + 2) * TAU, noise(i * 3) * 2.0 - 1.0);
                    let s = (1.0 - v * v).sqrt();
                    let p = eye.see([mid[0] + d * s * u.cos(), mid[1] + d * v, mid[2] + d * s * u.sin()]);
                    (p.0, p.1, p.2, hues[c])
                })
                .collect();
            dots.sort_by(|a, b| a.2.total_cmp(&b.2));
            for (x, y, k, c) in dots {
                let front = ((k - 0.72) / 0.6).clamp(0.0, 1.0);
                ui.canvas.fill_dot(x, y, 1.4 + 2.6 * front, c.with_alpha(0.28 + 0.62 * front));
            }
            // A sentence: a path from word to word.
            let path: Vec<(f32, f32)> = (0..6)
                .map(|i| {
                    let a = (i as f32 * 1.9 + 0.4) % TAU;
                    let p = eye.see([a.cos() * 0.8 * wide, (noise(i + 40) - 0.5) * 0.9, a.sin() * 0.8 * wide]);
                    (p.0, p.1)
                })
                .collect();
            ui.canvas.polyline(&path, 2.0, th.ink.with_alpha(0.45));
            for p in &path {
                ui.canvas.fill_circle(p.0, p.1, 5.5, th.ink);
                ui.canvas.fill_circle(p.0, p.1, 3.2, paper);
            }
            let u = (t * 0.7).rem_euclid(5.0);
            let (i, f) = (u as usize, u.fract());
            let (a, b) = (path[i], path[i + 1]);
            ui.canvas.fill_circle(a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f, 6.5, warm);
        }
        Ghost::Land => {
            let eye = Eye::on(r, 0.6 + t * 0.10, 0.55, &[0.0, 0.4, 0.785, 1.2], &[[-1.1, 0.95, -1.1], [1.1, 0.95, -1.1], [1.1, 0.95, 1.1], [-1.1, 0.95, 1.1], [0.0, 0.2, 1.1], [0.0, 0.2, -1.1], [1.1, 0.2, 0.0], [-1.1, 0.2, 0.0], [0.0, -0.42, 0.0]]);
            let f = |x: f32, z: f32| 0.52 * (x * x + z * z) + 0.11 * (x * 4.1).sin() * (z * 3.3).cos() - 0.35;
            let n = 26usize;
            let at = |i: usize| -1.1 + 2.2 * i as f32 / n as f32;
            let mut cells: Vec<(f32, usize, usize)> = (0..n * n).map(|k| (eye.see([at(k % n), 0.0, at(k / n)]).2, k % n, k / n)).collect();
            cells.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, i, j) in cells {
                let c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(a, b)| [at(a), f(at(a), at(b)), at(b)]);
                let h = ((c[0][1] + 0.4) / 1.3).clamp(0.0, 1.0);
                let p = c.map(|p| eye.see(p));
                quad(ui, p, paper.mix(blue.mix(warm, h), 0.30 + 0.45 * h.max(1.0 - h * 2.0)));
                outline(ui, p, 0.7, paper.with_alpha(0.55));
            }
            // The ball: down the slope in turns, slower and slower.
            let u = (t * 0.13).rem_euclid(1.0);
            let ball = |u: f32| {
                let d = 0.98 * (1.0 - u).powf(1.8);
                let a = 0.7 + u * 5.0;
                let (x, z) = (d * a.cos(), d * a.sin());
                [x, f(x, z) + 0.05, z]
            };
            let trail: Vec<(f32, f32)> = (0..=40).map(|i| eye.see(ball(u * i as f32 / 40.0))).map(|p| (p.0, p.1)).collect();
            ui.canvas.polyline(&trail, 2.4, th.ink.with_alpha(0.7));
            let p = eye.see(ball(u));
            ui.canvas.fill_circle(p.0, p.1, 10.0 * p.2, th.ink);
            ui.canvas.fill_circle(p.0, p.1, 7.0 * p.2, warm);
        }
        Ghost::Steps => {
            let rows = parts.clamp(3, 7);
            let cols = 9usize;
            let eye = Eye::on(r, -0.55 + 0.12 * (t * 0.3).sin(), 0.48, &[-0.67, -0.43], &corners(1.25, 0.0, 0.86, 0.75));
            let (dx, dz) = (2.5 / cols as f32, 1.5 / rows as f32);
            // A swell that runs over the words: higher layers know more.
            let high = |i: usize, j: usize| {
                let come = ((t * 1.3 - i as f32 * 0.35).rem_euclid(cols as f32 * 0.35 + 3.0) * 1.2 - j as f32 * 0.12).clamp(0.0, 1.0);
                0.08 + 0.62 * (j as f32 + 1.0) / rows as f32 * come
            };
            let corner = |i: usize, j: usize| (-1.25 + i as f32 * dx, -0.75 + j as f32 * dz);
            let mut cells: Vec<(f32, usize, usize)> = (0..rows * cols).map(|k| { let (x, z) = corner(k % cols, k / cols); (eye.see([x, 0.0, z]).2, k % cols, k / cols) }).collect();
            cells.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, i, j) in cells {
                let (x, z) = corner(i, j);
                let (x1, z1, h) = (x + dx * 0.8, z + dz * 0.8, high(i, j));
                let base = paper.mix(blue, 0.25 + 0.6 * h / 0.7);
                let see = |p: [f32; 3]| eye.see(p);
                // The side turned to the eye is one of the two along the words.
                let side = if eye.turn > 0.0 { x } else { x1 };
                quad(ui, [see([side, 0.0, z]), see([side, h, z]), see([side, h, z1]), see([side, 0.0, z1])], base.mix(th.ink, 0.22));
                quad(ui, [see([x, 0.0, z]), see([x, h, z]), see([x1, h, z]), see([x1, 0.0, z])], base.mix(th.ink, 0.10));
                quad(ui, [see([x, h, z]), see([x1, h, z]), see([x1, h, z1]), see([x, h, z1])], base);
            }
            let top = |i: usize| { let (x, z) = corner(i, rows - 1); eye.see([x + dx * 0.4, high(i, rows - 1) + 0.12, z + dz * 0.4]) };
            for i in 0..cols - 1 {
                let (a, b) = (top(i), top(i + 1));
                let arc: Vec<(f32, f32)> = (0..=10).map(|k| k as f32 / 10.0).map(|u| (a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u - (u * (1.0 - u)) * r.h * 0.16)).collect();
                ui.canvas.polyline(&arc, 1.8, warm.with_alpha(0.55));
            }
            for i in 0..cols {
                let p = top(i);
                ui.canvas.fill_circle(p.0, p.1, 6.0 * p.2, warm);
            }
        }
        Ghost::Apart => {
            let floors = parts.clamp(3, 7);
            let eye = Eye::on(r, 0.5 + 0.35 * (t * 0.25).sin(), 0.38, &[0.15, 0.85], &corners(1.15, -0.78, 0.86, 0.5));
            let open = 0.65 + 0.35 * (t * 0.7).sin();
            for l in 0..floors {
                let u = l as f32 / (floors - 1) as f32;
                let y = -0.78 + 1.56 * u;
                let p = [[-1.15, y, -0.5], [1.15, y, -0.5], [1.15, y, 0.5], [-1.15, y, 0.5]].map(|p| eye.see(p));
                quad(ui, p, th.axis.with_alpha(0.16));
                outline(ui, p, 1.0, th.axis.with_alpha(0.9));
                for k in 0..16 {
                    let (with, c) = if k % 2 == 0 { (1.0, blue) } else { (-1.0, warm) };
                    let (a, d) = (noise(k * 7 + 3) * TAU, 0.36 * noise(k * 5 + 1).sqrt());
                    let q = eye.see([with * 0.72 * u * open + d * a.cos(), y + 0.03, d * a.sin()]);
                    ui.canvas.fill_circle(q.0, q.1, 6.0 * q.2 * (eye.size / 220.0).clamp(0.6, 1.5), c.with_alpha(0.9));
                }
            }
            // The direction found, on the floor where they are furthest apart.
            let (a, b) = (eye.see([-1.0, 0.84, 0.0]), eye.see([1.0, 0.84, 0.0]));
            ui.canvas.line(a.0, a.1, b.0, b.1, 3.0, th.ink.with_alpha(0.8));
            let (vx, vy) = ((b.0 - a.0) * 0.05, (b.1 - a.1) * 0.05);
            ui.canvas.fill_triangle([(b.0 + vx, b.1 + vy), (b.0 - vx - vy, b.1 - vy + vx), (b.0 - vx + vy, b.1 - vy - vx)], th.ink);
        }
        Ghost::Neuron => {
                        let wide = (r.w / r.h.max(1.0)).clamp(1.0, 1.8) / 1.35;
            let eye = Eye::on(r, t * 0.14, 0.5, &[], &drum(1.05 * wide, -0.25, 0.80, 1.05 * wide));
            for i in 1..260usize {
                let (d, a) = ((i as f32 / 260.0).sqrt() * 1.05, i as f32 * 2.399_963);
                let p = eye.see([d * a.cos() * wide, -0.25, d * a.sin() * wide]);
                let ring = near(((t * 0.45).rem_euclid(1.4) - d) * 4.0);
                ui.canvas.fill_circle(p.0, p.1, (2.4 + 2.6 * ring) * p.2 * (eye.size / 220.0).clamp(0.7, 1.5), paper.mix(blue, 0.45 + 0.55 * ring));
            }
            let heart = eye.see([0.0, -0.25, 0.0]);
            let beat = near((t * 0.45).rem_euclid(1.4) * 3.0);
            for k in 0..5 {
                let a = k as f32 / 5.0 * TAU + t * 0.10;
                let p = eye.see([a.cos() * 0.72 * wide, 0.72 + 0.06 * (t * 0.9 + k as f32 * 1.7).sin(), a.sin() * 0.72]);
                ui.canvas.line(heart.0, heart.1, p.0, p.1, 1.8, warm.with_alpha(0.55));
                let u = (t * 0.6 + k as f32 * 0.21).fract();
                ui.canvas.fill_circle(p.0 + (heart.0 - p.0) * u, p.1 + (heart.1 - p.1) * u, 3.4, warm);
                // What makes it fire: a line of words, the one it fires on lit.
                let w = eye.size * 0.34 * p.2;
                let h = eye.size * 0.085 * p.2;
                let card = Rect::new(p.0 - w / 2.0, p.1 - h / 2.0, w, h);
                ui.canvas.fill_round_rect(card, h * 0.35, paper);
                ui.canvas.stroke_round_rect(card, h * 0.35, 1.3, warm.with_alpha(0.7));
                for (j, share) in [0.26, 0.18, 0.30].into_iter().enumerate() {
                    let x = card.x + w * [0.09, 0.40, 0.62][j];
                    ui.canvas.fill_round_rect(Rect::new(x, card.y + h * 0.38, w * share, h * 0.24), h * 0.12, if j == k % 3 { warm } else { th.axis });
                }
            }
            ui.canvas.fill_circle(heart.0, heart.1, eye.size * (0.10 + 0.05 * beat), warm.with_alpha(0.22));
            ui.canvas.fill_circle(heart.0, heart.1, eye.size * (0.06 + 0.015 * beat), warm);
        }
        Ghost::Scan => {
            let n = parts.clamp(3, 9);
            let half = (r.w / r.h.max(1.0) * 0.66).clamp(0.9, 2.2);
            let eye = Eye::on(r, 0.62 + 0.10 * (t * 0.3).sin(), 0.20, &[0.52, 0.72], &corners(1.08 * half, -0.80, 0.80, 0.72));
            let light = (t * 0.5).sin() * 1.08;
            let place = |i: usize| -0.86 + 1.72 * i as f32 / (n - 1) as f32;
            let beam = |ui: &mut Ui| {
                let x = light * half;
                let p = [[x, -0.80, -0.72], [x, 0.80, -0.72], [x, 0.80, 0.72], [x, -0.80, 0.72]].map(|p| eye.see(p));
                quad(ui, p, warm.with_alpha(0.18));
                outline(ui, p, 2.0, warm);
            };
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| eye.see([place(*a) * half, 0.0, 0.0]).2.total_cmp(&eye.see([place(*b) * half, 0.0, 0.0]).2));
            // The light stands between the slices it is passing.
            let depth = eye.see([light * half, 0.0, 0.0]).2;
            let mut shone = false;
            for i in order {
                let x = place(i) * half;
                if !shone && eye.see([x, 0.0, 0.0]).2 > depth {
                    beam(ui);
                    shone = true;
                }
                let lit = near((place(i) - light) * 2.6);
                let p = [[x, -0.64, -0.56], [x, 0.64, -0.56], [x, 0.64, 0.56], [x, -0.64, 0.56]].map(|p| eye.see(p));
                quad(ui, p, paper.mix(blue, 0.10 + 0.10 * lit));
                let (rows, cols) = (9usize, 8usize);
                for c in 0..rows * cols {
                    let (a, b) = ((c % cols) as f32, (c / cols) as f32);
                    let (z, y) = (-0.52 + 1.04 * a / cols as f32, -0.60 + 1.20 * b / rows as f32);
                    let (dz, dy) = (1.04 / cols as f32 * 0.86, 1.20 / rows as f32 * 0.86);
                    let q = [[x, y, z], [x, y + dy, z], [x, y + dy, z + dz], [x, y, z + dz]].map(|p| eye.see(p));
                    // Even cells until the light comes by: nothing has been read yet.
                    quad(ui, q, blue.with_alpha(0.16 + lit * 0.75 * noise(i * 97 + c)));
                }
                outline(ui, p, 1.2 + lit, blue.with_alpha(0.55 + 0.45 * lit));
            }
            if !shone {
                beam(ui);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_sentence_ends_where_the_script_ends_it() {
        assert_eq!(first_sentence("重みを断面として見せます。一枚が一つの層です。"), "重みを断面として見せます。");
        assert_eq!(first_sentence("The weights as scan slices, one per block. Drag to orbit."), "The weights as scan slices, one per block.");
        let long = format!("Open any model and look inside it: {} — attention, the lens and all of the other pages of the app.", "its files, its weights, ".repeat(7));
        let short = first_sentence(&long);
        assert!(short.len() < long.len() && !short.ends_with('…') && long.starts_with(&short), "{short}");
        let open = format!("The text is split into bytes, joined by the learned merges (the trees, {} the words) and shown.", "the leaves, ".repeat(14));
        assert_eq!(first_sentence(&open), "The text is split into bytes, joined by the learned merges");
    }

    #[test]
    fn near_things_are_larger() {
        let eye = Eye { x: 0.0, y: 0.0, size: 100.0, turn: 0.4, tip: 0.3 };
        assert!(eye.see([0.0, 0.0, -1.0]).2 > eye.see([0.0, 0.0, 1.0]).2);
    }
}
