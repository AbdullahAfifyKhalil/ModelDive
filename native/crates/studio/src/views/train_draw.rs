//! The pictures of training: what a recipe does, drawn as data going through a network and the
//! error coming back, and a finished run drawn as the way its loss fell.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::Path;
use modeldive_ui::{Font, Ui};

use super::build_parts::{clock, link, slab};
use crate::components::stagecraft;
use crate::lang::tr;

/// The kind of network a recipe trains.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Net {
    Dense,
    Grid,
    Recurrent,
    Decoder,
}

impl Net {
    /// By the place of the network in the list of ready ones; anything else is a language model.
    pub fn of(source: usize) -> Net {
        match source {
            0 => Net::Dense,
            1 => Net::Grid,
            2 | 3 => Net::Recurrent,
            _ => Net::Decoder,
        }
    }
}

/// What the recipe picture says.
pub struct Recipe<'a> {
    pub data: &'a str,
    pub ready: bool,
    pub net: Net,
    pub network: &'a str,
    pub optimiser: &'a str,
    pub rate: &'a str,
    /// The shape of the learning rate over a run, 0 to 1, from its schedule.
    pub schedule: &'a dyn Fn(f32) -> f32,
}

/// The learning rate over a run as a part of its highest: a warm-up over the first `warm` part,
/// then the schedule.
pub fn rate_at(schedule: &str, warm: f32, u: f32) -> f32 {
    if u < warm {
        return u / warm.max(1e-3);
    }
    let v = ((u - warm) / (1.0 - warm).max(1e-3)).clamp(0.0, 1.0);
    match schedule {
        "cosine" => 0.5 * (1.0 + (std::f32::consts::PI * v).cos()),
        "linear" => 1.0 - v,
        _ => 1.0,
    }
}

/// Data on one side, the network in the middle, the error at the end, and the way back that
/// changes the weights.
pub fn recipe(ui: &mut Ui, r: Rect, p: &Recipe) {
    let t = ui.theme.clone();
    let time = clock(ui);
    // The picture runs left to right in every language, like the graphs elsewhere.
    let rtl = std::mem::replace(&mut ui.state.rtl, false);
    let h = (r.h - 76.0).clamp(60.0, 170.0);
    let cy = r.y + (r.h - 62.0) / 2.0;
    let word = |ui: &mut Ui, cx: f32, w: f32, y: f32, s: &str, font: Font, c: Color| {
        let b = Rect::new(cx - w / 2.0, y, w, 17.0);
        ui.label_center(b, s, 12.0, font, c);
        ui.tooltip(b, s.to_string());
    };
    let third = r.w / 3.0;
    let foot = cy + h / 2.0 + 10.0;

    // The data: a table whose rows go out one after another.
    let dc = t.palette[2];
    let dw = (third * 0.5).min(84.0);
    let dx = r.x + third * 0.5;
    let table = Rect::new(dx - dw / 2.0, cy - h / 2.0, dw, h);
    let rows = 6;
    let turn = (time * 1.4) as usize % rows;
    for k in 0..rows {
        let rh = h / rows as f32;
        let on = p.ready && k == turn;
        for c in 0..3 {
            let cell = Rect::new(table.x + c as f32 * dw / 3.0, table.y + k as f32 * rh, dw / 3.0 - 2.5, rh - 2.5);
            ui.canvas.fill_round_rect(cell, 3.0, dc.with_alpha(if on { 0.95 } else if p.ready { 0.32 } else { 0.13 }));
        }
    }
    word(ui, dx, third - 8.0, foot, p.data, Font::Bold, if p.ready { t.ink } else { t.muted });

    // The network, in the shape of its kind.
    let nc = t.series;
    let nx = r.x + third * 1.5;
    let nw = (third * 0.78).min(190.0);
    let pulse = |k: usize, n: usize| {
        let u = (time * 0.5).fract() * (n as f32 + 0.6);
        (1.0 - (u - k as f32 - 0.5).abs()).clamp(0.0, 1.0)
    };
    match p.net {
        Net::Dense => {
            let sizes = [4usize, 6, 5, 3];
            let place = |l: usize, k: usize| (nx - nw / 2.0 + nw * l as f32 / 3.0, cy + (k as f32 - (sizes[l] - 1) as f32 / 2.0) * h / 6.0);
            for l in 0..3 {
                for a in 0..sizes[l] {
                    for b in 0..sizes[l + 1] {
                        let (p0, p1) = (place(l, a), place(l + 1, b));
                        ui.canvas.line(p0.0, p0.1, p1.0, p1.1, 0.8, nc.with_alpha(0.12 + 0.3 * pulse(l, 4)));
                    }
                }
            }
            for (l, &n) in sizes.iter().enumerate() {
                for k in 0..n {
                    let (x, y) = place(l, k);
                    ui.canvas.fill_circle(x, y, (h / 17.0).max(3.0), t.surface);
                    ui.canvas.fill_circle(x, y, (h / 17.0).max(3.0), nc.with_alpha(0.4 + 0.6 * pulse(l, 4)));
                }
            }
        }
        Net::Grid | Net::Decoder => {
            let n = if p.net == Net::Grid { 4 } else { 3 };
            for k in 0..n {
                // Grids get smaller as they go; the blocks of a language model are all alike.
                let s = if p.net == Net::Grid { 1.0 - 0.17 * k as f32 } else { 0.86 };
                let w = nw / n as f32 * 0.52;
                let b = Rect::new(nx - nw / 2.0 + nw * (k as f32 + 0.16) / n as f32, cy - h * s / 2.0 + 4.0, w, h * s - 8.0);
                slab(ui.canvas, b, w * 0.42, nc, t.surface, 0.42 + 0.5 * pulse(k, n));
                if p.net == Net::Grid {
                    let c = (4 - k).max(2);
                    for g in 1..c {
                        let y = b.y + b.h * g as f32 / c as f32;
                        ui.canvas.line(b.x, y, b.right(), y, 1.0, t.surface.with_alpha(0.7));
                    }
                }
            }
        }
        Net::Recurrent => {
            let n = 3;
            for k in 0..n {
                let x = nx - nw / 2.0 + nw * (k as f32 + 0.5) / n as f32;
                let radius = (nw / n as f32 * 0.32).min(h * 0.24);
                if k + 1 < n {
                    link(ui.canvas, vec![(x + radius, cy + 6.0), (x + nw / n as f32 - radius, cy + 6.0)], time, nc.with_alpha(0.5), nc, 1);
                }
                ui.canvas.fill_circle(x, cy + 6.0, radius, nc.with_alpha(0.25 + 0.6 * pulse(k, n)));
                // The state goes round.
                let ring: Vec<(f32, f32)> = (0..=20).map(|j| { let a = std::f32::consts::PI * (0.85 + 1.3 * j as f32 / 20.0); (x + a.cos() * radius * 0.8, cy + 6.0 - radius * 0.75 + a.sin() * radius * 0.8) }).collect();
                ui.canvas.polyline(&ring, 1.6, nc);
                let (px, py) = Path::new(ring).at((time * 0.6 + k as f32 * 0.3).fract());
                ui.canvas.fill_circle(px, py, 3.0, t.ink);
            }
        }
    }
    word(ui, nx, third - 8.0, foot, p.network, Font::Bold, t.ink);

    // The learning rate: how big each step is, from the start of the run to its end.
    let ec = t.palette[1];
    let ex = r.x + third * 2.5;
    let ew = (third * 0.72).min(170.0);
    let plot = Rect::new(ex - ew / 2.0, cy - h / 2.0 + 6.0, ew, h - 12.0);
    let line: Vec<(f32, f32)> = (0..=48).map(|k| { let u = k as f32 / 48.0; (plot.x + u * plot.w, plot.bottom() - (p.schedule)(u).clamp(0.0, 1.0) * plot.h) }).collect();
    ui.canvas.fill_under(&line, plot.bottom(), ec.with_alpha(0.14));
    ui.canvas.polyline(&line, 2.4, ec);
    let u = (time * 0.16).fract();
    ui.canvas.fill_circle(plot.x + u * plot.w, plot.bottom() - (p.schedule)(u).clamp(0.0, 1.0) * plot.h, 5.0, ec);
    word(ui, ex, third - 8.0, foot, &format!("{} · {}", p.optimiser, p.rate), Font::Bold, t.ink);
    ui.tooltip(plot, tr("How big each step is. A loss that jumps about or grows means it is too big; one that hardly moves means it is too small."));

    // Forward, and back.
    let ways = [((table.right() + 6.0, cy), (nx - nw / 2.0 - 8.0, cy)), ((nx + nw / 2.0 + 10.0, cy), (plot.x - 8.0, cy))];
    for (a, b) in ways {
        if b.0 > a.0 + 6.0 {
            link(ui.canvas, vec![a, b], time, t.axis, if p.ready { dc } else { t.muted }, 2);
        }
    }
    let low = foot + 24.0;
    if low + 14.0 < r.bottom() {
        let back: Vec<(f32, f32)> = (0..=26).map(|k| { let v = k as f32 / 26.0; (ex + (nx - ex) * v, low + 14.0 * (std::f32::consts::PI * v).sin()) }).collect();
        ui.canvas.polyline(&back, 1.6, ec.with_alpha(0.5));
        ui.canvas.fill_triangle([(nx, low - 5.0), (nx - 5.0, low + 5.0), (nx + 6.0, low + 5.0)], ec.with_alpha(0.7));
        let path = Path::new(back);
        for k in 0..3 {
            let (x, y) = path.at((time * 0.35 + k as f32 / 3.0).fract());
            ui.canvas.fill_circle(x, y, 3.0, ec);
        }
    }
    ui.state.rtl = rtl;
}

/// A finished run as the hill its loss came down, with a ball that rolls to the end; the losses
/// on rows it never saw are points beside the way.
pub fn descent(ui: &mut Ui, r: Rect, loss: &[f32], val: &[f32], low: &str) {
    let t = ui.theme.clone();
    let points: Vec<f32> = smooth(loss, 72);
    if points.len() < 2 || r.w < 60.0 {
        return;
    }
    let time = clock(ui);
    let top = points.iter().chain(val.iter().filter(|v| v.is_finite())).copied().fold(0.0f32, f32::max).max(1e-6);
    let floor = r.bottom() - 4.0;
    let at = |u: f32, v: f32| (r.x + u * r.w, floor - (v / top).clamp(0.0, 1.0) * (r.h - 24.0));
    let way: Vec<(f32, f32)> = points.iter().enumerate().map(|(i, v)| at(i as f32 / (points.len() - 1) as f32, *v)).collect();
    ui.canvas.fill_under(&way, floor, t.series.with_alpha(0.16));
    ui.canvas.line(r.x, floor, r.right(), floor, 1.0, t.axis);
    ui.canvas.polyline(&way, 2.6, t.series);
    let n = val.len();
    if n > 1 {
        let step = n.div_ceil(24);
        for i in (0..n).step_by(step).filter(|i| val[*i].is_finite()) {
            let (x, y) = at(i as f32 / (n - 1) as f32, val[i]);
            ui.canvas.fill_circle(x, y, 2.6, t.palette[1]);
        }
    }
    // The ball starts again after it has rested at the end.
    let u = if ui.input.time <= 0.0 || ui.state.reduced_motion { 1.0 } else { (time * 0.24).rem_euclid(1.6).min(1.0) };
    let path = Path::new(way);
    if u < 1.0 {
        ui.canvas.polyline(&path.part(0.0, u), 3.6, t.ink.with_alpha(0.35));
    }
    let (x, y) = path.at(u);
    ui.canvas.fill_circle(x, y - 6.0, 7.5, t.surface);
    ui.canvas.fill_circle(x, y - 6.0, 6.0, t.ink);
    let w = ui.text_width(low, 11.5, Font::Bold) + 20.0;
    let end = at(1.0, *points.last().unwrap_or(&0.0));
    stagecraft::chip(ui, Rect::new(r.right() - w, (end.1 - 42.0).max(r.y), w, 24.0), low, Some(t.series));
}

/// Several runs as the ways their losses fell, the newest in front. Returns the one pressed.
pub fn trails(ui: &mut Ui, r: Rect, runs: &[(String, Vec<f32>)]) -> Option<usize> {
    let t = ui.theme.clone();
    let time = clock(ui);
    let ways: Vec<Vec<f32>> = runs.iter().map(|x| smooth(&x.1, 72)).collect();
    let top = ways.iter().flatten().copied().fold(0.0f32, f32::max).max(1e-6);
    let n = ways.len().max(1) as f32;
    // Each run stands a little behind the one after it.
    let (dx, dy) = ((r.w * 0.18 / n).min(34.0), (r.h * 0.36 / n).min(44.0));
    let (w, h) = (r.w - dx * (n - 1.0), r.h - dy * (n - 1.0) - 6.0);
    let mut hit = None;
    for (i, way) in ways.iter().enumerate().filter(|x| x.1.len() > 1) {
        let back = n - 1.0 - i as f32;
        let (x0, foot) = (r.x + back * dx, r.bottom() - 4.0 - back * dy);
        let c = t.palette[i % t.palette.len()];
        let pts: Vec<(f32, f32)> = way.iter().enumerate().map(|(k, v)| (x0 + w * k as f32 / (way.len() - 1) as f32, foot - v / top * h * 0.94)).collect();
        // What stands behind shows through a little.
        ui.canvas.fill_under(&pts, foot, t.surface.with_alpha(0.86));
        ui.canvas.fill_under(&pts, foot, c.with_alpha(0.16));
        ui.canvas.line(x0, foot, x0 + w, foot, 1.0, t.axis);
        ui.canvas.polyline(&pts, 2.2, c);
        let base = Rect::new(x0, foot - dy.max(18.0), w, dy.max(18.0));
        if ui.hover(base) {
            ui.set_cursor(modeldive_ui::Cursor::Hand);
        }
        ui.tooltip(base, runs[i].0.clone());
        if ui.clicked(base) {
            hit = Some(i);
        }
        let (x, y) = Path::new(pts).at((time * 0.16 + i as f32 * 0.13).fract());
        ui.canvas.fill_circle(x, y - 4.0, 5.0, c);
    }
    hit
}

/// The shape to look for in one of the charts of a run: 0 the loss, 1 the learning rate, 2 the
/// pull of each step, 3 the layers. A drawing, not a measurement.
pub fn sign(ui: &mut Ui, r: Rect, what: usize) {
    use modeldive_ui::motion::hash01;
    let t = ui.theme.clone();
    let time = clock(ui);
    let floor = r.bottom();
    let line = |f: &dyn Fn(f32) -> f32| -> Vec<(f32, f32)> { (0..=60).map(|k| { let u = k as f32 / 60.0; (r.x + u * r.w, floor - f(u).clamp(0.0, 1.0) * r.h) }).collect() };
    let u = (time * 0.18).fract();
    ui.canvas.line(r.x, floor, r.right(), floor, 1.0, t.axis);
    let fall = |u: f32| 0.06 + 0.86 * (-4.2 * u).exp();
    match what {
        0 => {
            let (a, b) = (line(&fall), line(&|u| fall(u) + 0.05 + 0.55 * (u - 0.45).max(0.0).powf(1.4)));
            let turn = r.x + 0.5 * r.w;
            ui.canvas.fill_rect(Rect::new(turn, r.y, r.right() - turn, r.h), t.warning.with_alpha(0.1));
            ui.canvas.line(turn, r.y, turn, floor, 1.4, t.warning);
            for (way, c) in [(a, t.palette[0]), (b, t.palette[1])] {
                ui.canvas.polyline(&way, 2.4, c);
                let (x, y) = Path::new(way).at(u);
                ui.canvas.fill_circle(x, y, 4.5, c);
            }
        }
        1 => {
            // Three sizes of step down the same bowl.
            let bowl = line(&|u| 0.05 + 3.4 * (u - 0.5) * (u - 0.5));
            ui.canvas.polyline(&bowl, 2.0, t.palette[2]);
            let n = (time * 1.6) as usize % 9;
            let at = |x: f32| (r.x + x * r.w, floor - (0.05 + 3.4 * (x - 0.5) * (x - 0.5)).clamp(0.0, 1.0) * r.h - 5.0);
            for (keep, c, from) in [(0.62f32, t.good, 0.04f32), (-0.93, t.critical, 0.94)] {
                let pts: Vec<(f32, f32)> = (0..=n).map(|k| at(0.5 + (from - 0.5) * keep.powi(k as i32))).collect();
                ui.canvas.polyline(&pts, 1.2, c.with_alpha(0.55));
                for p in &pts {
                    ui.canvas.fill_circle(p.0, p.1, 3.4, c);
                }
            }
        }
        2 => {
            let way = line(&|u| { let k = (u * 60.0) as u32; 0.1 + 0.14 * hash01(k, 7) + 0.75 * (-(u - 0.74).powi(2) * 2600.0).exp() });
            ui.canvas.fill_under(&way, floor, t.palette[3].with_alpha(0.14));
            ui.canvas.polyline(&way, 2.0, t.palette[3]);
            let (x, y) = (r.x + 0.74 * r.w, floor - 0.9 * r.h);
            ui.canvas.stroke_circle(x, y, 8.0 + 3.0 * (time * 3.0).sin(), 1.6, t.critical);
        }
        _ => {
            let n = 7;
            let h = r.h / n as f32;
            for k in 0..n {
                let quiet = k == 4;
                let live = if quiet { 0.05 } else { 0.45 + 0.4 * (time * 1.7 + k as f32 * 1.1).sin().abs() };
                let b = Rect::new(r.x + r.w * 0.16, r.y + k as f32 * h + 2.0, r.w * 0.62, (h - 9.0).max(5.0));
                slab(ui.canvas, Rect::new(b.x, b.y + 5.0, b.w, b.h), 14.0, if quiet { t.muted } else { t.series }, t.surface, live);
            }
        }
    }
}

/// At most `most` values, each the average of the ones around it.
fn smooth(v: &[f32], most: usize) -> Vec<f32> {
    let v: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if v.len() < 2 {
        return v;
    }
    let n = most.min(v.len());
    let half = (v.len() / n).max(1);
    (0..n)
        .map(|k| {
            let c = k * (v.len() - 1) / (n - 1).max(1);
            let part = &v[c.saturating_sub(half)..(c + half + 1).min(v.len())];
            part.iter().sum::<f32>() / part.len() as f32
        })
        .collect()
}

/// A hundred answers as a hundred dots: the right ones full, the wrong ones hollow.
pub fn answers(ui: &mut Ui, r: Rect, right: f32, good: Color) {
    let t = ui.theme.clone();
    let n = (right * 100.0).round() as usize;
    let step = (r.w / 10.0).min(r.h / 10.0);
    for k in 0..100 {
        let b = ui.at(r, (k % 10) as f32 * step, step, r.y + (k / 10) as f32 * step, step);
        let (x, y) = (b.x + step / 2.0, b.y + step / 2.0);
        if k < n {
            ui.canvas.fill_circle(x, y, step * 0.36, good);
        } else {
            ui.canvas.stroke_circle(x, y, step * 0.3, 1.4, t.warning);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rate_warms_up_and_follows_its_schedule() {
        assert_eq!(rate_at("constant", 0.2, 0.1), 0.5);
        assert_eq!(rate_at("constant", 0.2, 0.9), 1.0);
        assert!((rate_at("cosine", 0.0, 0.5) - 0.5).abs() < 1e-6);
        assert!(rate_at("linear", 0.1, 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_long_loss_is_drawn_with_few_points_and_keeps_its_fall() {
        let v: Vec<f32> = (0..5000).map(|i| 3.0 - i as f32 * 0.0005).collect();
        let s = smooth(&v, 72);
        assert_eq!(s.len(), 72);
        assert!(s[0] > 2.9 && s[71] < 0.6);
        assert!(smooth(&[f32::NAN, 1.0], 72).len() < 2);
    }
}
