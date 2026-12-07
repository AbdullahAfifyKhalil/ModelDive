//! Charts: line, bar, histogram, heatmap, scatter and a 3D point cloud. Thin marks, quiet axes,
//! a hover read-out on every chart.

use crate::canvas::{pixel, Color, Rect};
use crate::text::Font;
use crate::ui::{Cursor, Ui};

/// Round numbers for an axis between lo and hi.
pub fn ticks(lo: f32, hi: f32, want: usize) -> Vec<f32> {
    if !(hi > lo) || !lo.is_finite() || !hi.is_finite() {
        return vec![lo];
    }
    let raw = (hi - lo) / want.max(1) as f32;
    let mag = 10f32.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    let mut v = (lo / step).ceil() * step;
    let mut out = Vec::new();
    while v <= hi + step * 1e-3 && out.len() < 50 {
        out.push(if v.abs() < step * 1e-6 { 0.0 } else { v });
        v += step;
    }
    out
}

/// An axis range that never zooms into noise: at least 5% of the values' size wide (or 0.001
/// around zero), centred on the data, then widened to round tick steps. A nearly flat series
/// (49.99–50.00) is drawn as the flat line it is, with tick labels that differ.
pub fn sane_range(lo: f32, hi: f32) -> (f32, f32) {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return (0.0, 1.0);
    }
    let mid = (lo + hi) / 2.0;
    let min_span = (mid.abs() * 0.05).max(1e-3);
    let (lo, hi) = if hi - lo < min_span { (mid - min_span / 2.0, mid + min_span / 2.0) } else { (lo, hi) };
    let t = ticks(lo, hi, 4);
    if t.len() >= 2 {
        let step = t[1] - t[0];
        if step > 0.0 {
            return ((lo / step).floor() * step, (hi / step).ceil() * step);
        }
    }
    (lo, hi)
}

pub fn fmt(v: f32) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if a >= 1e6 || a < 1e-3 {
        format!("{v:.2e}")
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

pub struct Series<'a> {
    pub name: &'a str,
    pub values: &'a [f32],
    pub color: Color,
}

/// Where the plot goes inside a chart rectangle, leaving room for axis labels.
fn plot_area(r: Rect) -> Rect {
    r.pad(46.0, 8.0, 10.0, 24.0)
}

fn range(values: impl Iterator<Item = f32>) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for v in values.filter(|v| v.is_finite()) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo > hi {
        return (0.0, 1.0);
    }
    sane_range(lo, hi)
}

fn axes(ui: &mut Ui, p: Rect, ylo: f32, yhi: f32, xlabels: &dyn Fn(usize) -> Option<String>, xcount: usize) {
    let t = ui.theme.clone();
    let span = (yhi - ylo).abs().max(1e-12);
    for v in ticks(ylo, yhi, 4) {
        let y = p.bottom() - (v - ylo) / span * p.h;
        ui.canvas.fill_rect(Rect::new(p.x, y.round(), p.w, 1.0), t.grid);
        ui.label_right(Rect::new(p.x - 46.0, y - 8.0, 40.0, 16.0), &fmt(v), 11.0, Font::Regular, t.muted);
    }
    ui.canvas.fill_rect(Rect::new(p.x, p.bottom(), p.w, 1.0), t.axis);
    // A handful of x labels, evenly spread.
    let n = xcount.max(1);
    let every = (n as f32 / (p.w / 70.0).max(1.0)).ceil().max(1.0) as usize;
    for i in (0..n).step_by(every) {
        if let Some(s) = xlabels(i) {
            let x = p.x + if n > 1 { i as f32 / (n - 1) as f32 * p.w } else { p.w / 2.0 };
            ui.label_center(Rect::new(x - 35.0, p.bottom() + 4.0, 70.0, 16.0), &s, 11.0, Font::Regular, t.muted);
        }
    }
}

/// A line chart of one or more series sharing an x axis (index). Returns the hovered index.
pub fn line_chart(ui: &mut Ui, r: Rect, series: &[Series], xlabel: &dyn Fn(usize) -> String) -> Option<usize> {
    if !ui.state.a11y_skip {
        let names: Vec<&str> = series.iter().map(|s| s.name).collect();
        let n = series.iter().map(|s| s.values.len()).max().unwrap_or(0);
        let summary = series.iter().map(|s| { let (lo, hi) = range(s.values.iter().copied()); format!("{}: {} points, {} to {}", s.name, s.values.len(), fmt(lo), fmt(hi)) }).collect::<Vec<_>>().join("; ");
        let rows = (0..n).map(|i| { let mut l = xlabel(i); for s in series { if let Some(v) = s.values.get(i) { l.push_str(&format!(", {}: {}", s.name, fmt(*v))); } } l });
        crate::a11y::chart(ui, r, &format!("Line chart: {}", names.join(", ")), &summary, rows);
    }
    let t = ui.theme.clone();
    let p = plot_area(r);
    let n = series.iter().map(|s| s.values.len()).max().unwrap_or(0);
    if n == 0 {
        ui.label_center(r, "No data", 13.0, Font::Regular, t.muted);
        return None;
    }
    let (lo, hi) = range(series.iter().flat_map(|s| s.values.iter().copied()));
    let (lo, hi) = if lo > 0.0 && lo < hi * 0.25 { (0.0, hi) } else { (lo, hi) };
    let pad = (hi - lo) * 0.06;
    let (lo, hi) = (lo - if lo == 0.0 { 0.0 } else { pad }, hi + pad);
    axes(ui, p, lo, hi, &|i| Some(xlabel(i)), n);
    let x_of = |i: usize| p.x + if n > 1 { i as f32 / (n - 1) as f32 * p.w } else { p.w / 2.0 };
    let yspan = (hi - lo).max(1e-12);
    let y_of = |v: f32| p.bottom() - (v - lo) / yspan * p.h;
    for s in series {
        let pts: Vec<(f32, f32)> = s.values.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(i, &v)| (x_of(i), y_of(v))).collect();
        if series.len() == 1 {
            ui.canvas.fill_under(&pts, p.bottom(), s.color.with_alpha(0.10));
        }
        ui.canvas.polyline(&pts, 2.0, s.color);
        if pts.len() <= 40 {
            for &(x, y) in &pts {
                ui.canvas.fill_circle(x, y, 3.0, s.color);
            }
        }
    }
    // Hover: a crosshair and the values at that index.
    if p.w > 0.0 && p.h > 0.0 && ui.hover(p.pad(-6.0, -6.0, -6.0, -6.0)) {
        let k = ((ui.input.mouse.0 - p.x) / p.w * (n - 1).max(1) as f32).round().clamp(0.0, (n - 1) as f32) as usize;
        let x = x_of(k);
        ui.canvas.fill_rect(Rect::new(x, p.y, 1.0, p.h), t.axis);
        let mut tip = xlabel(k);
        for s in series {
            if let Some(&v) = s.values.get(k) {
                if v.is_finite() {
                    ui.canvas.fill_circle(x, y_of(v), 4.5, t.surface);
                    ui.canvas.fill_circle(x, y_of(v), 3.5, s.color);
                }
                tip.push_str(&format!("\n{}: {}", s.name, fmt(v)));
            }
        }
        ui.tip(tip, Rect::new(x - 6.0, p.y, 12.0, p.h));
        return Some(k);
    }
    None
}

/// Vertical bars, one per value. `colors` may give each bar its own colour.
pub fn bar_chart(ui: &mut Ui, r: Rect, values: &[f32], label: &dyn Fn(usize) -> String, color: &dyn Fn(usize) -> Color) -> Option<usize> {
    bar_chart_inner(ui, r, values, label, color, true)
}

fn bar_chart_inner(ui: &mut Ui, r: Rect, values: &[f32], label: &dyn Fn(usize) -> String, color: &dyn Fn(usize) -> Color, show_xlabels: bool) -> Option<usize> {
    if !ui.state.a11y_skip {
        let (lo, hi) = range(values.iter().copied());
        let summary = format!("{} bars, {} to {}", values.len(), fmt(lo), fmt(hi));
        crate::a11y::chart(ui, r, "Bar chart", &summary, values.iter().enumerate().map(|(i, v)| format!("{}: {}", label(i), fmt(*v))));
    }
    let t = ui.theme.clone();
    let p = plot_area(r);
    let n = values.len();
    if n == 0 {
        ui.label_center(r, "No data", 13.0, Font::Regular, t.muted);
        return None;
    }
    let (lo, hi) = range(values.iter().copied());
    let (lo, hi) = (lo.min(0.0), hi.max(0.0) * 1.05 + 1e-9);
    axes(ui, p, lo, hi, &|_| None, n);
    let slot = p.w / n as f32;
    let gap = if slot > 6.0 { (slot * 0.2).min(6.0) } else { 0.0 };
    let yspan = (hi - lo).max(1e-12);
    let zero = p.bottom() - (0.0 - lo) / yspan * p.h;
    let mut hovered = None;
    for (i, &v) in values.iter().enumerate() {
        let hit = Rect::new(p.x + i as f32 * slot, p.y, slot, p.h);
        let hover = ui.hover(hit);
        if !v.is_finite() {
            if hover {
                hovered = Some(i);
                ui.tip(format!("{}\n{}", label(i), fmt(v)), hit);
            }
            continue;
        }
        let x = p.x + i as f32 * slot + gap / 2.0;
        let y = p.bottom() - (v - lo) / yspan * p.h;
        let (top, h) = if y < zero { (y, zero - y) } else { (zero, y - zero) };
        let bar = Rect::new(x, top, (slot - gap).max(1.0), h.max(1.0));
        let c = color(i);
        let col = if hover { c.mix(t.ink, 0.15) } else { c };
        ui.canvas.fill_round_rect(bar, 3.0f32.min(bar.w * 0.35).min(bar.h * 0.35), col);
        if hover {
            hovered = Some(i);
            ui.tip(format!("{}\n{}", label(i), fmt(v)), bar);
        }
    }
    if show_xlabels && slot >= 28.0 {
        for i in 0..n {
            let x = p.x + i as f32 * slot;
            ui.label_center(Rect::new(x, p.bottom() + 4.0, slot, 16.0), &label(i), 11.0, Font::Regular, t.muted);
        }
    }
    hovered
}

/// A histogram from bin counts over [lo, hi].
pub fn histogram(ui: &mut Ui, r: Rect, counts: &[f32], lo: f32, hi: f32, color: Color) {
    let n = counts.len().max(1);
    let w = (hi - lo) / n as f32;
    let label = |i: usize| format!("{} … {}", fmt(lo + i as f32 * w), fmt(lo + (i + 1) as f32 * w));
    bar_chart_inner(ui, r, counts, &label, &|_| color, false);
    let t = ui.theme.clone();
    let p = plot_area(r);
    ui.label(Rect::new(p.x, p.bottom() + 4.0, 80.0, 16.0), &fmt(lo), 11.0, Font::Regular, t.muted);
    ui.label_right(Rect::new(p.right() - 80.0, p.bottom() + 4.0, 80.0, 16.0), &fmt(hi), 11.0, Font::Regular, t.muted);
}

/// A heatmap of `rows`×`cols` values. `diverging` centres the colours on zero.
/// Returns the hovered (row, col).
pub fn heatmap(ui: &mut Ui, r: Rect, values: &[f32], rows: usize, cols: usize, diverging: bool, cell_label: &dyn Fn(usize, usize, f32) -> String) -> Option<(usize, usize)> {
    heatmap_dir(ui, r, values, rows, cols, diverging, false, cell_label)
}

/// `heatmap` whose columns run right to left when `mirror` is set (a token axis in a right-to-left
/// interface). Rows, values and the returned (row, column) stay in logical order.
#[allow(clippy::too_many_arguments)]
pub fn heatmap_dir(ui: &mut Ui, r: Rect, values: &[f32], rows: usize, cols: usize, diverging: bool, mirror: bool, cell_label: &dyn Fn(usize, usize, f32) -> String) -> Option<(usize, usize)> {
    if !ui.state.a11y_skip {
        let (lo, hi) = range(values.iter().copied());
        let summary = format!("{rows} by {cols} cells, {} to {}", fmt(lo), fmt(hi));
        let cells = (0..rows.min(40)).flat_map(|i| (0..cols.min(40)).map(move |j| (i, j))).filter_map(|(i, j)| values.get(i * cols + j).map(|&v| cell_label(i, j, v)));
        crate::a11y::chart(ui, r, "Heat map", &summary, cells);
    }
    let t = ui.theme.clone();
    let Some(total) = rows.checked_mul(cols) else {
        ui.label_center(r, "No data", 13.0, Font::Regular, t.muted);
        return None;
    };
    if rows == 0 || cols == 0 || values.len() < total {
        ui.label_center(r, "No data", 13.0, Font::Regular, t.muted);
        return None;
    }
    let (lo, hi) = range(values.iter().copied());
    let span = lo.abs().max(hi.abs()).max(1e-12);
    let colour = |v: f32| {
        let c = if !v.is_finite() {
            t.critical
        } else if diverging {
            t.diverging(v / span)
        } else {
            t.sequential((v - lo) / (hi - lo).max(1e-12))
        };
        pixel(c)
    };
    let logical = |c: usize| if mirror { cols - 1 - c } else { c };
    let img: Vec<u32> = (0..rows * cols).map(|i| colour(values[(i / cols) * cols + logical(i % cols)])).collect();
    ui.canvas.draw_image(&img, cols, rows, r, false);
    ui.canvas.stroke_round_rect(r, 4.0, 1.0, t.border);
    if r.w > 0.0 && r.h > 0.0 && cols > 0 && rows > 0 && ui.hover(r) {
        let cv = (((ui.input.mouse.0 - r.x) / r.w) * cols as f32).floor().clamp(0.0, cols as f32 - 1.0) as usize;
        let rr = (((ui.input.mouse.1 - r.y) / r.h) * rows as f32).floor().clamp(0.0, rows as f32 - 1.0) as usize;
        let cw = r.w / cols as f32;
        let ch = r.h / rows as f32;
        if cw >= 3.0 && ch >= 3.0 {
            ui.canvas.stroke_round_rect(Rect::new(r.x + cv as f32 * cw, r.y + rr as f32 * ch, cw, ch), 2.0f32.min(cw * 0.3).min(ch * 0.3), 1.5, t.ink);
        }
        let c = logical(cv);
        ui.tip(cell_label(rr, c, values[rr * cols + c]), Rect::new(r.x + cv as f32 * cw, r.y + rr as f32 * ch, cw, ch));
        ui.set_cursor(Cursor::Arrow);
        return Some((rr, c));
    }
    None
}

/// A colour legend bar for a heatmap.
pub fn legend_bar(ui: &mut Ui, r: Rect, lo: f32, hi: f32, diverging: bool) {
    let t = ui.theme.clone();
    let steps = 64;
    let img: Vec<u32> = (0..steps)
        .map(|i| {
            let k = i as f32 / (steps - 1) as f32;
            pixel(if diverging { t.diverging(k * 2.0 - 1.0) } else { t.sequential(k) })
        })
        .collect();
    let bar = Rect::new(r.x + 40.0, r.y + 4.0, r.w - 80.0, 8.0);
    ui.canvas.draw_image(&img, steps, 1, bar, true);
    ui.label_right(Rect::new(r.x, r.y, 36.0, 16.0), &fmt(lo), 11.0, Font::Regular, t.muted);
    ui.label(Rect::new(bar.right() + 4.0, r.y, 36.0, 16.0), &fmt(hi), 11.0, Font::Regular, t.muted);
}

/// A 2D scatter plot; returns the hovered point index.
pub fn scatter(ui: &mut Ui, r: Rect, points: &[(f32, f32)], color: &dyn Fn(usize) -> Color, label: &dyn Fn(usize) -> String) -> Option<usize> {
    if !ui.state.a11y_skip {
        let (xl, xh) = range(points.iter().map(|p| p.0));
        let (yl, yh) = range(points.iter().map(|p| p.1));
        let summary = format!("{} points, x {} to {}, y {} to {}", points.len(), fmt(xl), fmt(xh), fmt(yl), fmt(yh));
        crate::a11y::chart(ui, r, "Scatter plot", &summary, points.iter().enumerate().map(|(i, p)| format!("{}: {}, {}", label(i), fmt(p.0), fmt(p.1))));
    }
    let t = ui.theme.clone();
    let p = r.inset(10.0);
    let (xlo, xhi) = range(points.iter().map(|p| p.0));
    let (ylo, yhi) = range(points.iter().map(|p| p.1));
    let xspan = (xhi - xlo).max(1e-12);
    let yspan = (yhi - ylo).max(1e-12);
    let map = |(x, y): (f32, f32)| (p.x + (x - xlo) / xspan * p.w, p.bottom() - (y - ylo) / yspan * p.h);
    let mut best = None;
    let mut best_d = 64.0;
    let radius = if points.len() > 2000 { 1.6 } else { 3.0 };
    for (i, &q) in points.iter().enumerate() {
        if !q.0.is_finite() || !q.1.is_finite() {
            continue;
        }
        let (x, y) = map(q);
        ui.canvas.fill_dot(x, y, radius, color(i).with_alpha(0.75));
        let d = (x - ui.input.mouse.0).powi(2) + (y - ui.input.mouse.1).powi(2);
        if d < best_d {
            best_d = d;
            best = Some(i);
        }
    }
    if ui.hover(r) {
        if let Some(i) = best {
            let (x, y) = map(points[i]);
            ui.canvas.stroke_circle(x, y, 6.0, 1.5, t.ink);
            ui.tip(label(i), Rect::new(x - 7.0, y - 7.0, 14.0, 14.0));
            return Some(i);
        }
    }
    None
}

/// A 3D view's camera: drag to turn, scroll to zoom. Kept by the app between frames.
#[derive(Debug, Clone, Copy)]
pub struct Orbit {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub auto: bool,
}

impl Default for Orbit {
    fn default() -> Self {
        Orbit { yaw: 0.6, pitch: 0.35, zoom: 1.0, auto: true }
    }
}

/// What `cloud3d_cached` keeps between frames: the drawn cloud and where each point landed.
#[derive(Default)]
pub struct CloudCache {
    key: Option<(u64, [u32; 7])>,
    pixels: Vec<u32>,
    box_px: (usize, usize, usize, usize),
    placed: Vec<(usize, f32, f32)>,
    age: u32,
    last_mouse: (f32, f32),
    last_time: f64,
}

/// Points in 3D (already centred, roughly unit size) drawn with depth shading. Returns hovered index.
pub fn cloud3d(ui: &mut Ui, wid: u64, r: Rect, orbit: &mut Orbit, points: &[[f32; 3]], color: &dyn Fn(usize) -> Color, label: &dyn Fn(usize) -> String) -> Option<usize> {
    cloud3d_cached(ui, wid, r, orbit, &mut CloudCache::default(), 0, points, color, label)
}

/// `cloud3d` that redraws the cloud only when the camera, the area or `version` (the caller's
/// colours and points) change; otherwise it copies last frame's pixels. While it turns by itself
/// it redraws every third frame (a slow drift), at once when dragged or zoomed.
#[allow(clippy::too_many_arguments)]
pub fn cloud3d_cached(ui: &mut Ui, wid: u64, r: Rect, orbit: &mut Orbit, cache: &mut CloudCache, version: u64, points: &[[f32; 3]], color: &dyn Fn(usize) -> Color, label: &dyn Fn(usize) -> String) -> Option<usize> {
    if !ui.state.a11y_skip {
        crate::a11y::chart(ui, r, "3-D point cloud", &format!("{} points", points.len()), points.iter().enumerate().map(|(i, p)| format!("{}: {}, {}, {}", label(i), fmt(p[0]), fmt(p[1]), fmt(p[2]))));
    }
    let t = ui.theme.clone();
    let before = *orbit;
    if ui.hover(r) {
        if ui.input.pressed {
            ui.state.active = Some(wid);
            cache.last_mouse = ui.input.mouse;
            orbit.auto = false;
        }
        if ui.input.scroll.1 != 0.0 && !ui.state.scroll_consumed {
            orbit.zoom = (orbit.zoom * (1.0 + ui.input.scroll.1 * 0.004)).clamp(0.3, 8.0);
            ui.state.scroll_consumed = true;
        }
        ui.set_cursor(Cursor::Grab);
    }
    if ui.state.active == Some(wid) {
        if ui.input.down {
            let (dx, dy) = (ui.input.mouse.0 - cache.last_mouse.0, ui.input.mouse.1 - cache.last_mouse.1);
            orbit.yaw += dx * 0.01;
            orbit.pitch = (orbit.pitch + dy * 0.01).clamp(-1.5, 1.5);
            cache.last_mouse = ui.input.mouse;
        } else {
            ui.state.active = None;
        }
    }
    let now = ui.input.time;
    let dt = if cache.last_time > 0.0 && now >= cache.last_time {
        (now - cache.last_time).clamp(0.0, 0.1) as f32
    } else {
        1.0 / 60.0
    };
    cache.last_time = now;
    if orbit.auto && !ui.state.reduced_motion {
        orbit.yaw += 0.24 * dt;
        ui.state.animating = true;
    }
    let moved_by_user = before.pitch != orbit.pitch || before.zoom != orbit.zoom || (!before.auto || !orbit.auto) && before.yaw != orbit.yaw;
    let key = (version, [r.x.to_bits(), r.y.to_bits(), r.w.to_bits(), r.h.to_bits(), ui.canvas.scale.to_bits(), t.dark as u32, points.len() as u32]);
    let fresh = cache.key == Some(key) && !moved_by_user && cache.age < 2 && !cache.pixels.is_empty();
    if fresh && ui.canvas.paste(cache.box_px, &cache.pixels) {
        cache.age += 1;
    } else {
        cache.age = 0;
        cache.key = Some(key);
        ui.canvas.fill_round_rect(r, t.radius, t.inset);
        let (sy, cy) = orbit.yaw.sin_cos();
        let (sp, cp) = orbit.pitch.sin_cos();
        let s = r.w.min(r.h) * 0.36 * orbit.zoom;
        let (cx, ccy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
        let project = |p: [f32; 3]| {
            let x = p[0] * cy - p[2] * sy;
            let z = p[0] * sy + p[2] * cy;
            let y = p[1] * cp - z * sp;
            let z = p[1] * sp + z * cp;
            let persp = 3.0 / (3.0 + z).max(0.15);
            (cx + x * s * persp, ccy - y * s * persp, z)
        };
        ui.canvas.push_clip(r);
        for (axis, name) in [([1.0, 0.0, 0.0], "x"), ([0.0, 1.0, 0.0], "y"), ([0.0, 0.0, 1.0], "z")] {
            let (x0, y0, _) = project([0.0; 3]);
            let (x1, y1, _) = project(axis);
            ui.canvas.line(x0, y0, x1, y1, 1.0, t.axis);
            ui.label(Rect::new(x1 + 3.0, y1 - 8.0, 20.0, 16.0), name, 11.0, Font::Regular, t.muted);
        }
        let mut order: Vec<(usize, (f32, f32, f32))> = points
            .iter()
            .enumerate()
            .filter(|(_, p)| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            .map(|(i, &p)| (i, project(p)))
            .collect();
        order.sort_by(|a, b| b.1 .2.total_cmp(&a.1 .2));
        let radius = if points.len() > 3000 { 1.5 } else if points.len() > 500 { 2.2 } else { 3.2 };
        cache.placed.clear();
        // While it moves, a large cloud is drawn with about 15,000 of its points (the eye cannot
        // follow 40,000 moving points); standing still, every point is drawn.
        let stride = if orbit.auto || ui.state.active == Some(wid) { points.len().div_ceil(15_000).max(1) } else { 1 };
        for &(i, (x, y, z)) in order.iter().filter(|(i, _)| i % stride == 0) {
            let depth = ((1.0 - z) * 0.5).clamp(0.25, 1.0);
            ui.canvas.fill_dot(x, y, radius * (0.7 + depth * 0.5), color(i).with_alpha(0.35 + depth * 0.6));
            cache.placed.push((i, x, y));
        }
        ui.canvas.pop_clip();
        match ui.canvas.copy(r) {
            Some((b, px)) => {
                cache.box_px = b;
                cache.pixels = px;
            }
            None => cache.pixels.clear(),
        }
    }
    if ui.hover(r) && ui.state.active != Some(wid) {
        let (mx, my) = ui.input.mouse;
        let mut best = None;
        let mut best_d = 49.0;
        for &(i, x, y) in &cache.placed {
            let d = (x - mx).powi(2) + (y - my).powi(2);
            if d < best_d {
                best_d = d;
                best = Some((i, x, y));
            }
        }
        if let Some((i, x, y)) = best {
            ui.canvas.stroke_circle(x, y, 6.0, 1.5, t.ink);
            ui.tip(label(i), Rect::new(x - 7.0, y - 7.0, 14.0, 14.0));
            return Some(i);
        }
    }
    None
}

#[cfg(test)]
mod range_tests {
    use super::*;

    #[test]
    fn flat_series_get_a_sensible_span() {
        let (lo, hi) = sane_range(49.99, 50.0);
        assert!(hi - lo >= 2.4 && lo <= 49.99 && hi >= 50.0, "{lo}..{hi}");
        let labels: Vec<String> = ticks(lo, hi, 4).into_iter().map(fmt).collect();
        assert!(labels.windows(2).all(|w| w[0] != w[1]), "{labels:?}");
        let (lo, hi) = sane_range(0.0, 0.0);
        assert!(hi > lo);
        let (lo, hi) = sane_range(-3.0, 17.0);
        assert!(lo <= -3.0 && hi >= 17.0 && hi - lo <= 30.0);
    }
}
