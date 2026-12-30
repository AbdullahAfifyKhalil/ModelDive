//! Drawing shared by the Build pages (Design, Convert, Datasets, Canvas, Agent lab, Train):
//! a clock for what always moves a little, solid shapes in space, links a signal runs along,
//! machines, and short words that fold onto two lines.

use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{self, Path};
use modeldive_ui::{Font, Ui};

/// The time that quiet movement follows. It asks for the next frame itself, at a slow pace, so a
/// page left open costs little; where motion is unwanted, or no clock runs, it stands at a
/// moment that shows everything.
pub fn clock(ui: &mut Ui) -> f32 {
    if ui.state.reduced_motion || ui.input.time <= 0.0 {
        return 1.3;
    }
    ui.wake_in(1.0 / 30.0);
    // Kept small, so that the fractions of it stay exact after a day.
    (ui.input.time % 3600.0) as f32
}

/// A solid slab standing on the page: its front, the top and the side that go back in space.
/// `back` is how far it goes; `strength` 0 to 1 is how full its colour is.
pub fn slab(c: &mut Canvas, front: Rect, back: f32, col: Color, ground: Color, strength: f32) {
    let (dx, dy) = (back, back * 0.5);
    let (x0, y0, x1, y1) = (front.x, front.y, front.right(), front.bottom());
    let face = ground.mix(col, strength);
    let top = face.mix(Color::WHITE, 0.32);
    let side = face.mix(Color::BLACK, 0.16);
    c.fill_triangle([(x0, y0), (x1, y0), (x1 + dx, y0 - dy)], top);
    c.fill_triangle([(x0, y0), (x1 + dx, y0 - dy), (x0 + dx, y0 - dy)], top);
    c.fill_triangle([(x1, y0), (x1 + dx, y0 - dy), (x1 + dx, y1 - dy)], side);
    c.fill_triangle([(x1, y0), (x1 + dx, y1 - dy), (x1, y1)], side);
    // Where two triangles of one face meet, a line hides the seam.
    c.line(x0, y0, x1 + dx, y0 - dy, 1.0, top);
    c.line(x1, y0, x1 + dx, y1 - dy, 1.0, side);
    c.fill_rect(front, face);
    let edge = face.mix(Color::BLACK, 0.28).with_alpha(0.55);
    c.polyline(&[(x0, y0), (x0 + dx, y0 - dy), (x1 + dx, y0 - dy), (x1 + dx, y1 - dy), (x1, y1), (x0, y1), (x0, y0), (x1, y0), (x1, y1)], 1.0, edge);
    c.line(x1, y0, x1 + dx, y0 - dy, 1.0, edge);
}

/// A link and the signal that runs along it.
pub fn link(c: &mut Canvas, points: Vec<(f32, f32)>, time: f32, line: Color, dot: Color, dots: usize) {
    c.polyline(&points, 1.6, line);
    let path = Path::new(points);
    let speed = 46.0 / path.length().max(24.0);
    motion::particles(c, &path, time, dots.max(1), speed, 3.2, dot);
}

/// A smooth link between two points that leaves and arrives level.
pub fn curve(a: (f32, f32), b: (f32, f32)) -> Vec<(f32, f32)> {
    let bend = (b.0 - a.0).abs().max(30.0) * 0.5 * if b.0 >= a.0 { 1.0 } else { -1.0 };
    (0..=22)
        .map(|k| {
            let u = k as f32 / 22.0;
            let v = 1.0 - u;
            let (p, q) = (a.0 + bend, b.0 - bend);
            (v * v * v * a.0 + 3.0 * v * v * u * p + 3.0 * v * u * u * q + u * u * u * b.0, v * v * v * a.1 + 3.0 * v * v * u * a.1 + 3.0 * v * u * u * b.1 + u * u * u * b.1)
        })
        .collect()
}

/// Words in the middle of `r`, on up to `most` lines of `size`; what does not fit is on hover.
/// Returns the height used.
pub fn folded(ui: &mut Ui, r: Rect, s: &str, size: f32, font: Font, col: Color, most: usize) -> f32 {
    let scale = ui.canvas.scale;
    let lines = ui.text.wrap(s, r.w, size, font, scale);
    let step = size * 1.32;
    let n = lines.len().min(most.max(1));
    for (i, l) in lines.iter().take(n).enumerate() {
        let cut = i + 1 == n && lines.len() > n;
        let text = if cut { format!("{}…", l.trim_end()) } else { l.to_string() };
        ui.label_center(Rect::new(r.x, r.y + i as f32 * step, r.w, step), &text, size, font, col);
        if cut {
            ui.tooltip(r, s.to_string());
        }
    }
    n as f32 * step
}

/// One step of a graph drawn small. `at` is its place in any units: the picture is stretched to
/// the room there is.
pub struct Step {
    pub at: (f32, f32),
    pub name: String,
    pub color: Color,
}

/// A graph as plates joined by links that signals run along. `lit` is the step whose turn it is.
/// Returns the place of every plate.
pub fn steps(ui: &mut Ui, r: Rect, list: &[Step], links: &[(usize, usize)], time: f32, lit: Option<usize>) -> Vec<Rect> {
    let t = ui.theme.clone();
    // The different places along each side, in order: a graph fills its room whatever its shape.
    let places = |v: Vec<f32>| {
        let mut v = v;
        v.sort_by(f32::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 1.0);
        v
    };
    let (xs, ys) = (places(list.iter().map(|s| s.at.0).collect()), places(list.iter().map(|s| s.at.1).collect()));
    let near = |v: &[f32], x: f32| v.iter().position(|a| (a - x).abs() < 1.0).unwrap_or(0) as f32;
    let (cw, ch) = (r.w / xs.len().max(1) as f32, r.h / ys.len().max(1) as f32);
    let pw = (cw - (cw * 0.24).clamp(8.0, 46.0)).min(178.0);
    // Two steps of one row may stand closer than two rows do: a plate is as high as its row lets it.
    let ph = (ch - 8.0).clamp(6.0, 54.0);
    let plates: Vec<Rect> = list.iter().map(|s| Rect::new(r.x + (near(&xs, s.at.0) + 0.5) * cw - pw / 2.0, r.y + (near(&ys, s.at.1) + 0.5) * ch - ph / 2.0, pw, ph)).collect();
    for (a, b) in links {
        let (Some(p), Some(q)) = (plates.get(*a), plates.get(*b)) else { continue };
        let c = list[*a].color;
        let way = curve((p.right(), p.y + p.h / 2.0), (q.x, q.y + q.h / 2.0));
        link(ui.canvas, way, time + *a as f32 * 0.31, c.with_alpha(0.4), c, 1);
    }
    for (k, (s, b)) in list.iter().zip(&plates).enumerate() {
        if lit == Some(k) {
            ui.canvas.fill_round_rect(b.inset(-4.0), 13.0, s.color.with_alpha(0.28));
        }
        ui.canvas.fill_round_rect(*b, (ph * 0.22).min(10.0), t.surface.mix(s.color, if t.dark { 0.34 } else { 0.15 }));
        ui.canvas.stroke_round_rect(*b, (ph * 0.22).min(10.0), if lit == Some(k) { 2.2 } else { 1.3 }, s.color);
        let lines = if ph >= 42.0 { 3 } else if ph >= 30.0 { 2 } else { 1 };
        if pw >= 56.0 && ph >= 15.0 {
            let size = if pw >= 120.0 && ph >= 34.0 { 12.0 } else { 10.5 };
            let scale = ui.canvas.scale;
            let used = ui.text.wrap(&s.name, pw - 12.0, size, Font::Medium, scale).len().min(lines) as f32 * size * 1.32;
            folded(ui, Rect::new(b.x + 6.0, b.y + (ph - used) / 2.0, pw - 12.0, used), &s.name, size, Font::Medium, t.ink, lines);
        } else {
            ui.tooltip(*b, s.name.clone());
        }
    }
    plates
}

/// What kind of computer a name stands for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Machine {
    Processor,
    Laptop,
    Card,
    Rack,
}

impl Machine {
    pub fn of(name: &str) -> Machine {
        let low = name.to_lowercase();
        if low.contains("cpu") {
            Machine::Processor
        } else if low.contains("apple") {
            Machine::Laptop
        } else if low.contains("a100") || low.contains("h100") {
            Machine::Rack
        } else {
            Machine::Card
        }
    }
}

/// A machine in `r` (about 44 by 34 points). `turn` is how far its moving part has gone round.
pub fn machine(c: &mut Canvas, r: Rect, kind: Machine, turn: f32, col: Color) {
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    let k = (r.w / 44.0).min(r.h / 34.0);
    let soft = col.with_alpha(0.22);
    let mut fan = |x: f32, y: f32, radius: f32| {
        c.stroke_circle(x, y, radius, 1.3, col);
        for b in 0..3 {
            let a = (turn + b as f32 / 3.0) * std::f32::consts::TAU;
            c.line(x, y, x + a.cos() * radius * 0.78, y + a.sin() * radius * 0.78, 1.8, col);
        }
    };
    match kind {
        Machine::Card => {
            fan(cx - 9.0 * k, cy, 7.0 * k);
            fan(cx + 9.0 * k, cy, 7.0 * k);
            let b = Rect::new(cx - 20.0 * k, cy - 11.0 * k, 40.0 * k, 22.0 * k);
            c.fill_round_rect(b, 4.0, soft);
            c.stroke_round_rect(b, 4.0, 1.4, col);
            c.line(b.x + 7.0 * k, b.bottom() + 2.5 * k, b.x + 24.0 * k, b.bottom() + 2.5 * k, 2.4, col);
        }
        Machine::Rack => {
            for i in 0..3 {
                let b = Rect::new(cx - 17.0 * k, cy - 15.5 * k + i as f32 * 10.8 * k, 34.0 * k, 9.0 * k);
                c.fill_round_rect(b, 2.5, soft);
                c.stroke_round_rect(b, 2.5, 1.3, col);
                let lit = ((turn * 3.0) as usize) % 3 == i;
                c.fill_circle(b.x + 5.5 * k, b.y + b.h / 2.0, 1.9 * k, if lit { col } else { col.with_alpha(0.4) });
                c.line(b.x + 12.0 * k, b.y + b.h / 2.0, b.right() - 5.0 * k, b.y + b.h / 2.0, 1.3, col.with_alpha(0.6));
            }
        }
        Machine::Laptop => {
            let s = Rect::new(cx - 14.0 * k, cy - 13.0 * k, 28.0 * k, 19.0 * k);
            c.fill_round_rect(s, 3.0, soft);
            c.stroke_round_rect(s, 3.0, 1.4, col);
            c.fill_round_rect(Rect::new(cx - 20.0 * k, cy + 8.5 * k, 40.0 * k, 3.6 * k), 1.8, col);
            let path = Path::new((0..=16).map(|i| { let u = i as f32 / 16.0; (s.x + 4.0 * k + u * (s.w - 8.0 * k), s.y + s.h / 2.0 + (u * 9.5).sin() * 4.5 * k) }).collect());
            c.polyline(&path.points, 1.2, col.with_alpha(0.55));
            let p = path.at(turn.fract());
            c.fill_circle(p.0, p.1, 2.2 * k, col);
        }
        Machine::Processor => {
            let b = Rect::new(cx - 11.0 * k, cy - 11.0 * k, 22.0 * k, 22.0 * k);
            for i in 0..4 {
                let d = -7.5 * k + i as f32 * 5.0 * k;
                c.line(cx + d, b.y - 4.0 * k, cx + d, b.y, 1.4, col);
                c.line(cx + d, b.bottom(), cx + d, b.bottom() + 4.0 * k, 1.4, col);
                c.line(b.x - 4.0 * k, cy + d, b.x, cy + d, 1.4, col);
                c.line(b.right(), cy + d, b.right() + 4.0 * k, cy + d, 1.4, col);
            }
            c.fill_round_rect(b, 3.5, soft);
            c.stroke_round_rect(b, 3.5, 1.4, col);
            let lit = ((turn * 4.0) as usize) % 4;
            for i in 0..4 {
                let q = Rect::new(b.x + 4.0 * k + (i % 2) as f32 * 7.6 * k, b.y + 4.0 * k + (i / 2) as f32 * 7.6 * k, 6.2 * k, 6.2 * k);
                c.fill_round_rect(q, 1.5, col.with_alpha(if [0, 1, 3, 2][lit] == i { 1.0 } else { 0.35 }));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_machine_is_known_by_its_name() {
        assert_eq!(Machine::of("CPU (8 cores, SIMD)"), Machine::Processor);
        assert_eq!(Machine::of("Apple M3 Max (GPU, 40-core)"), Machine::Laptop);
        assert_eq!(Machine::of("NVIDIA RTX 4090 24 GB"), Machine::Card);
        assert_eq!(Machine::of("8× H100 (one node, data-parallel)"), Machine::Rack);
    }

    #[test]
    fn a_curve_begins_and_ends_where_it_is_told() {
        let c = curve((10.0, 5.0), (90.0, 60.0));
        assert_eq!(c[0], (10.0, 5.0));
        assert!((c[22].0 - 90.0).abs() < 1e-3 && (c[22].1 - 60.0).abs() < 1e-3);
    }
}
