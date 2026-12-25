//! What the cards draw: value tiles, and one picture per kind of operation, `q` (0 → 1) of the
//! way through happening.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::{ease, Ease};
use modeldive_ui::{Font, Theme, Ui};

use super::build::{cut, pct};
use super::ex::num;
use super::{Calc, Motion, Stage, Vals};
use crate::lang::{tr, trf};

const TILE: f32 = 52.0;

fn sign(t: &Theme, v: f32) -> Color {
    if v < 0.0 {
        t.diverge[0]
    } else {
        t.diverge[1]
    }
}

fn span(v: &[f32]) -> f32 {
    v.iter().filter(|x| x.is_finite()).fold(1e-12, |m, x| m.max(x.abs()))
}

/// At most `n` values, the largest of each stretch, so peaks are never skipped.
fn squeeze(v: &[f32], n: usize) -> Vec<f32> {
    if v.len() <= n || n == 0 {
        return v.to_vec();
    }
    (0..n)
        .map(|i| {
            let (a, b) = (i * v.len() / n, ((i + 1) * v.len() / n).max(i * v.len() / n + 1));
            v[a..b].iter().copied().filter(|x| x.is_finite()).max_by(|x, y| x.abs().total_cmp(&y.abs())).unwrap_or(0.0)
        })
        .collect()
}

/// The shape of a vector in a few bars.
pub fn mini(ui: &mut Ui, r: Rect, v: &[f32], c: Color) {
    let n = ((r.w / 4.0) as usize).clamp(1, 64);
    let v = squeeze(v, n);
    let (m, neg) = (span(&v), v.iter().any(|x| *x < 0.0));
    let w = (r.w / v.len().max(1) as f32).min(14.0);
    let base = if neg { r.y + r.h / 2.0 } else { r.bottom() };
    let full = if neg { r.h / 2.0 } else { r.h };
    for (i, x) in v.iter().enumerate() {
        if !x.is_finite() {
            continue;
        }
        let h = (x.abs() / m * full).max(1.0);
        let y = if *x < 0.0 { base } else { base - h };
        ui.canvas.fill_rect(Rect::new(r.x + i as f32 * w, y, (w - 1.0).max(1.0), h), c.with_alpha(if *x < 0.0 { 0.45 } else { 0.85 }));
    }
}

/// Which elements a row of `cap` tiles shows: the used ones, then the first others.
fn chosen(len: usize, used: &[usize], cap: usize) -> Vec<usize> {
    let mut v: Vec<usize> = used.iter().copied().filter(|&i| i < len).collect();
    v.sort_unstable();
    v.dedup();
    v.truncate(cap);
    // Fill beside what is used, so a window of neighbours reads as one.
    let start = if v.len() == 1 { v[0].saturating_sub(cap / 2).min(len.saturating_sub(cap)) } else { 0 };
    let mut i = start;
    while v.len() < cap.min(len) && i < len {
        if !v.contains(&i) {
            v.push(i);
        }
        i += 1;
    }
    v.sort_unstable();
    v
}

fn is_grid(v: &Vals) -> bool {
    v.pick.is_none() && v.shape.len() == 2 && v.shape[0] > 1 && v.shape[1] > 1
}

fn dims(s: &[usize]) -> String {
    s.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" × ")
}

pub fn height(_ui: &mut Ui, v: &Vals, _w: f32) -> f32 {
    if v.data.is_empty() && v.pick.is_none() {
        0.0
    } else if is_grid(v) {
        20.0 + v.shape[0].min(4) as f32 * 23.0 + 14.0
    } else {
        20.0 + 26.0 + 14.0
    }
}

/// A named vector or matrix as tiles; `hit` gets each tile's element and place. Returns the height.
#[allow(clippy::too_many_arguments)]
pub fn vals(ui: &mut Ui, r: Rect, v: &Vals, data: &[f32], used: &[usize], c: Color, pulse: f32, hit: &mut dyn FnMut(usize, Rect)) -> f32 {
    let t = ui.theme.clone();
    // Label: symbol, words, shape.
    let node = super::math_tex::parse(&v.tex);
    let st = super::Style { var: c, ink: c, num: c, op: c, sym: Box::new(|_: &str| c), hot: None, glow: c };
    let shape = dims(v.whole.as_ref().unwrap_or(&v.shape));
    let sw = ui.text_width(&shape, 10.0, Font::Mono) + 4.0;
    let m = super::math_tex::measure(ui, &node, 13.0);
    super::math_tex::draw(ui, &node, r.x, r.y + 12.0, 13.0, &st, &mut Vec::new(), None);
    ui.label(Rect::new(r.x + m.w + 8.0, r.y, (r.w - m.w - sw - 16.0).max(0.0), 16.0), &v.label, 11.0, Font::Regular, t.ink2);
    ui.label_right(Rect::new(r.right() - sw, r.y, sw, 16.0), &shape, 10.0, Font::Mono, t.muted);
    if data.is_empty() {
        return 20.0;
    }
    let y0 = r.y + 20.0;
    let m = span(data);
    let tile = |ui: &mut Ui, rect: Rect, x: f32, on: bool| {
        let k = if x.is_finite() { (x.abs() / m).sqrt() * 0.42 } else { 0.0 };
        ui.canvas.fill_round_rect(rect, 5.0, t.inset.mix(sign(&t, x), k));
        if pulse > 0.0 {
            ui.canvas.fill_round_rect(rect, 5.0, c.with_alpha(0.22 * pulse));
        }
        if on {
            ui.canvas.stroke_round_rect(rect, 5.0, 1.5, c);
        }
        let s = num(x as f64);
        let size = if ui.text_width(&s, 11.5, Font::Mono) > rect.w - 4.0 { 9.5 } else { 11.5 };
        ui.label_center(rect, &s, size, Font::Mono, t.ink);
    };
    if is_grid(v) {
        let (rows, cols) = (v.shape[0], v.shape[1]);
        let nw = if v.names.is_empty() { 0.0 } else { (r.w * 0.2).min(74.0) };
        let cap = (((r.w - nw) / (TILE - 2.0)) as usize).clamp(1, 8);
        let ur: Vec<usize> = used.iter().map(|e| e / cols).collect();
        let uc: Vec<usize> = used.iter().map(|e| e % cols).collect();
        let (rs, cs) = (chosen(rows, &ur, 4), chosen(cols, &uc, cap));
        let w = ((r.w - nw) / cs.len() as f32).min(74.0);
        for (i, &row) in rs.iter().enumerate() {
            let y = y0 + i as f32 * 23.0;
            if let Some(n) = v.names.get(row) {
                ui.label(Rect::new(r.x, y, nw - 4.0, 20.0), &cut(n, 12), 10.0, Font::Mono, if ur.contains(&row) { t.ink } else { t.muted });
            }
            for (j, &col) in cs.iter().enumerate() {
                let e = row * cols + col;
                let rect = Rect::new(r.x + nw + j as f32 * w, y, w - 3.0, 20.0);
                tile(ui, rect, data.get(e).copied().unwrap_or(f32::NAN), used.contains(&e));
                hit(e, rect);
            }
        }
        let y = y0 + rs.len() as f32 * 23.0;
        if rs.len() < rows || cs.len() < cols {
            ui.label(Rect::new(r.x, y - 1.0, r.w, 12.0), &trf("{} of {} shown", &[&dims(&[rs.len(), cs.len()]), &dims(&[rows, cols])]), 9.5, Font::Regular, t.muted);
        }
        return y - r.y + 14.0;
    }
    let named = !v.names.is_empty();
    let tw = if named { 66.0 } else { TILE };
    let cap = ((r.w / tw) as usize).clamp(1, 10);
    let show = chosen(data.len(), used, cap);
    let note = (show.len() < data.len()).then(|| trf("{} of {} shown", &[&show.len(), &data.len()]));
    let w = (r.w / cap as f32).min(tw + 14.0);
    for (k, &e) in show.iter().enumerate() {
        let rect = Rect::new(r.x + k as f32 * w, y0, w - 4.0, 24.0);
        tile(ui, rect, data[e], used.contains(&e));
        let name = v.names.get(e).map(|n| cut(n, 9)).unwrap_or_else(|| e.to_string());
        ui.label_center(Rect::new(rect.x - 2.0, y0 + 25.0, rect.w + 4.0, 11.0), &name, 9.0, Font::Mono, if used.contains(&e) { t.ink2 } else { t.muted });
        hit(e, rect);
    }
    // The count goes after the words when there is room for both.
    if let Some(n) = note {
        let nw = ui.text_width(&n, 9.5, Font::Regular) + 4.0;
        let used_w = super::math_tex::measure(ui, &node, 13.0).w + 8.0 + ui.text_width(&v.label, 11.0, Font::Regular);
        if used_w + nw + sw + 18.0 < r.w {
            ui.label_right(Rect::new(r.right() - sw - 8.0 - nw, r.y, nw, 16.0), &n, 9.5, Font::Regular, t.muted);
        }
    }
    60.0
}

fn caption(ui: &mut Ui, r: Rect, s: &str) {
    let t = ui.theme.clone();
    ui.label_center(r, s, 10.5, Font::Regular, t.muted);
}

/// The operation happening.
pub fn operation(ui: &mut Ui, r: Rect, s: &Stage, calc: Option<&Calc>, focus: usize, q: f32) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 9.0, t.wash);
    let b = r.pad(12.0, 9.0, 12.0, 8.0);
    ui.canvas.push_clip(r);
    let e = ease(Ease::InOutCubic, q);
    match &s.motion {
        Motion::Terms => match calc {
            Some(c) => terms(ui, b, c, q),
            None => mini(ui, b, &s.output.data, t.series.with_alpha(0.7)),
        },
        Motion::Bars { before, after, names, hot } => bars(ui, b, before, after, names, hot.or(Some(focus)), e),
        Motion::Curve(f, name) => {
            // The point the shown result takes: the first value of the calculation.
            let x = calc.and_then(|c| {
                let mut x = None;
                c.ex.walk(&mut |e| {
                    if let super::Ex::Var { v, .. } = e {
                        x.get_or_insert(*v);
                    }
                });
                x
            });
            curve(ui, b, *f, name, x.unwrap_or(0.0), e);
        }
        Motion::Merge(a, c) => merge(ui, b, a, c, &s.output.data, focus, e),
        Motion::Turn { from, angle } => turn(ui, b, *from, *angle, e),
        Motion::Lookup { rows, row } => lookup(ui, b, *rows, *row, &s.output.data, e),
        Motion::Draw { p, at, names, chosen } => draw_token(ui, b, p, *at, names, *chosen, e),
        Motion::Slide { seq, window, step, at } => slide(ui, b, seq, *window, *step, *at, focus, &s.output.data, e),
        Motion::Heat { rows, cols, data, boxed } => heat(ui, b, *rows, *cols, data, *boxed, e),
        Motion::Points { pts, hot, line } => points(ui, b, pts, hot, *line, e),
        Motion::Path(p) => path(ui, b, p, q),
    }
    ui.canvas.pop_clip();
}

/// Each term a bar growing in turn; the running sum moves along the line below them.
fn terms(ui: &mut Ui, r: Rect, c: &Calc, q: f32) {
    let t = ui.theme.clone();
    let parts = c.ex.parts();
    if parts.is_empty() {
        return;
    }
    let n = parts.len() as f32;
    let mut acc = 0.0;
    let mut runs = vec![0.0];
    for p in &parts {
        acc += p.value;
        runs.push(acc);
    }
    let m = parts.iter().map(|p| p.value.abs()).fold(1e-12, f64::max);
    let line_h = 34.0;
    let area = Rect::new(r.x, r.y, r.w, (r.h - line_h).max(20.0));
    let neg = parts.iter().any(|p| p.value < 0.0);
    let base = if neg { area.y + area.h / 2.0 } else { area.bottom() };
    let full = if neg { area.h / 2.0 } else { area.h };
    let w = (area.w / n).min(110.0);
    let x0 = area.x + (area.w - w * n) / 2.0;
    ui.canvas.line(area.x, base, area.right(), base, 1.0, t.axis);
    for (i, p) in parts.iter().enumerate() {
        let k = ((q * (n + 0.6) - i as f32) / 0.9).clamp(0.0, 1.0);
        let h = ((p.value.abs() / m) as f32 * (full - 13.0)).max(1.5) * ease(Ease::OutCubic, k);
        let bar = Rect::new(x0 + i as f32 * w + w * 0.18, if p.value < 0.0 { base } else { base - h }, w * 0.64, h);
        let col = if p.rest.is_some() { t.muted } else { sign(&t, p.value as f32) };
        ui.canvas.fill_round_rect(bar, 3.0, col.with_alpha(0.85));
        if k > 0.6 && w > 34.0 {
            let y = if p.value < 0.0 { bar.bottom() + 1.0 } else { bar.y - 12.0 };
            ui.label_center(Rect::new(bar.x - 8.0, y.clamp(area.y - 2.0, area.bottom() - 10.0), bar.w + 16.0, 11.0), &num(p.value), 9.5, Font::Mono, t.ink2);
        }
    }
    // The running sum.
    let (lo, hi) = runs.iter().fold((0f64, 0f64), |(a, b), v| (a.min(*v), b.max(*v)));
    let pos = |v: f64| r.x + 6.0 + ((v - lo) / (hi - lo).max(1e-12)) as f32 * (r.w - 12.0);
    let y = r.bottom() - 9.0;
    ui.canvas.line(r.x, y, r.right(), y, 1.0, t.axis);
    ui.canvas.line(pos(0.0), y - 4.0, pos(0.0), y + 4.0, 1.0, t.muted);
    let f = (q * (n + 0.6)).min(n);
    let i = (f.floor() as usize).min(parts.len() - 1);
    let now = runs[i] + (runs[i + 1] - runs[i]) * (f - i as f32).clamp(0.0, 1.0) as f64;
    if q > 0.0 {
        let (a, b) = (pos(0.0), pos(now));
        ui.canvas.line(a, y, b, y, 3.0, t.good);
        ui.canvas.fill_circle(b, y, 5.0, t.good);
        let s = num(now);
        let w = ui.text_width(&s, 11.0, Font::Mono);
        ui.label(Rect::new((b - w / 2.0).clamp(r.x, (r.right() - w).max(r.x)), y - 20.0, w + 4.0, 13.0), &s, 11.0, Font::Mono, t.good);
    }
}

fn bars(ui: &mut Ui, r: Rect, a: &[f32], b: &[f32], names: &[String], hot: Option<usize>, q: f32) {
    let t = ui.theme.clone();
    let len = a.len().max(b.len());
    if len == 0 {
        return;
    }
    // Every bar, or the ones that end largest when there are many.
    let cap = ((r.w / 30.0) as usize).clamp(4, 40);
    let mut pick: Vec<usize> = (0..len).collect();
    if len > cap {
        let key = |i: usize| b.get(i).filter(|x| x.is_finite()).map_or(0.0, |x| x.abs());
        pick.sort_by(|&x, &y| key(y).total_cmp(&key(x)));
        pick.truncate(cap);
        if let Some(h) = hot.filter(|h| *h < len && !pick.contains(h)) {
            pick.pop();
            pick.push(h);
        }
        pick.sort_unstable();
    }
    let fin = |x: Option<&f32>| x.copied().filter(|v| v.is_finite());
    let (ma, mb) = (span(a), span(b));
    let neg = pick.iter().any(|&i| fin(a.get(i)).unwrap_or(0.0) < 0.0 || fin(b.get(i)).unwrap_or(0.0) < 0.0);
    let area = Rect::new(r.x, r.y + 12.0, r.w, (r.h - 40.0).max(10.0));
    let base = if neg { area.y + area.h / 2.0 } else { area.bottom() };
    let full = if neg { area.h / 2.0 } else { area.h };
    let w = (r.w / pick.len() as f32).min(64.0);
    let x0 = r.x + (r.w - w * pick.len() as f32) / 2.0;
    ui.canvas.line(r.x, base, r.right(), base, 1.0, t.axis);
    for (k, &i) in pick.iter().enumerate() {
        let (va, vb) = (fin(a.get(i)), fin(b.get(i)));
        let (ha, hb) = (va.unwrap_or(0.0) / ma, vb.unwrap_or(0.0) / mb);
        let h = (ha + (hb - ha) * q) * (full - 2.0);
        let x = x0 + k as f32 * w;
        let on = hot == Some(i);
        // Where it stood before, as an outline.
        if va.is_some() && ha != 0.0 {
            let y = if ha < 0.0 { base } else { base - ha * full };
            ui.canvas.stroke_round_rect(Rect::new(x + w * 0.16, y, w * 0.68, (ha.abs() * full).max(1.0)), 2.0, 1.0, t.muted.with_alpha(0.35));
        }
        let bar = Rect::new(x + w * 0.16, if h < 0.0 { base } else { base - h }, w * 0.68, h.abs().max(1.0));
        ui.canvas.fill_round_rect(bar, 2.0, if on { t.good } else { t.series.with_alpha(0.75) });
        let v = if q < 0.5 { va } else { vb };
        if w >= 36.0 || on {
            let s = v.map_or("−∞".into(), |v| num(v as f64));
            ui.label_center(Rect::new(x - 12.0, r.bottom() - 27.0, w + 24.0, 12.0), &s, 9.5, Font::Mono, if on { t.good } else { t.ink2 });
        }
        let name = names.get(i).cloned().unwrap_or_else(|| i.to_string());
        if w >= 26.0 || on {
            ui.label_center(Rect::new(x, r.bottom() - 13.0, w, 12.0), &cut(&name, (w / 6.2) as usize), 9.5, Font::Mono, if on { t.ink } else { t.muted });
        }
    }
    if pick.len() < len {
        ui.label(Rect::new(r.x, r.y - 4.0, r.w, 12.0), &trf("{} of {} shown", &[&pick.len(), &len]), 9.5, Font::Regular, t.muted);
    }
}

fn curve(ui: &mut Ui, r: Rect, f: fn(f64) -> f64, name: &str, x: f64, q: f32) {
    let t = ui.theme.clone();
    let half = (x.abs() * 1.25).clamp(3.0, 1e6);
    let n = 90;
    let ys: Vec<f64> = (0..=n).map(|i| f(-half + 2.0 * half * i as f64 / n as f64)).collect();
    let (mut lo, mut hi) = ys.iter().filter(|v| v.is_finite()).fold((0f64, 0f64), |(a, b), v| (a.min(*v), b.max(*v)));
    if hi - lo < 1e-9 {
        (lo, hi) = (lo - 1.0, hi + 1.0);
    }
    let px = |v: f64| r.x + ((v + half) / (2.0 * half)) as f32 * r.w;
    let py = |v: f64| r.bottom() - 12.0 - ((v - lo) / (hi - lo)) as f32 * (r.h - 20.0);
    ui.canvas.line(r.x, py(0.0), r.right(), py(0.0), 1.0, t.axis);
    ui.canvas.line(px(0.0), r.y, px(0.0), r.bottom() - 8.0, 1.0, t.axis);
    let pts: Vec<(f32, f32)> = ys.iter().enumerate().filter(|(_, y)| y.is_finite()).map(|(i, y)| (r.x + i as f32 / n as f32 * r.w, py(*y))).collect();
    ui.canvas.polyline(&pts, 2.0, t.series);
    // Up from x to the curve, then across to y.
    let y = f(x);
    let (gx, gy) = (px(x), py(y));
    let up = (q * 2.0).min(1.0);
    let across = (q * 2.0 - 1.0).max(0.0);
    ui.canvas.line(gx, py(0.0), gx, py(0.0) + (gy - py(0.0)) * up, 1.5, t.palette[1]);
    if across > 0.0 {
        ui.canvas.line(gx, gy, gx + (px(0.0) - gx) * across, gy, 1.5, t.good);
    }
    ui.canvas.fill_circle(gx, py(0.0) + (gy - py(0.0)) * up, 5.0, t.good);
    let side = if gx > r.x + r.w / 2.0 { r.x } else { r.x + r.w / 2.0 };
    ui.label_center(Rect::new(side, r.bottom() - 12.0, r.w / 2.0, 12.0), &format!("{name}({}) = {}", num(x), if q > 0.9 { num(y) } else { "…".into() }), 11.0, Font::Mono, t.ink2);
}

/// a, b and a + b: the second row settles onto the first.
fn merge(ui: &mut Ui, r: Rect, a: &[f32], b: &[f32], out: &[f32], focus: usize, q: f32) {
    let t = ui.theme.clone();
    let len = out.len().max(1);
    let cap = ((r.w / 26.0) as usize).clamp(4, 32).min(len);
    let start = focus.saturating_sub(cap / 2).min(len - cap.min(len));
    let w = r.w / cap as f32;
    let get = |v: &[f32], i: usize| v.get(i).copied().unwrap_or(0.0);
    let m = (start..start + cap).fold(1e-12f32, |m, i| m.max(get(a, i).abs()).max(get(out, i).abs()).max(get(b, i).abs()));
    let base = r.y + (r.h - 14.0) / 2.0;
    let full = (r.h - 14.0) / 2.0 - 2.0;
    ui.canvas.line(r.x, base, r.right(), base, 1.0, t.axis);
    let span = |v0: f32, v1: f32| {
        let (y0, y1) = (base - v0 / m * full, base - v1 / m * full);
        (y0.min(y1), (y0 - y1).abs().max(1.0))
    };
    for k in 0..cap {
        let i = start + k;
        let x = r.x + k as f32 * w;
        let (va, vb) = (get(a, i), get(b, i));
        let on = i == focus;
        let (y, h) = span(0.0, va);
        ui.canvas.fill_rect(Rect::new(x + w * 0.12, y, w * 0.36, h), t.palette[0].with_alpha(if on { 1.0 } else { 0.55 }));
        // b starts beside a at zero and moves to a's tip.
        let from = va * q;
        let (y, h) = span(from, from + vb);
        ui.canvas.fill_rect(Rect::new(x + w * (0.52 - 0.04 * q), y, w * 0.36, h), t.palette[1].with_alpha(if on { 1.0 } else { 0.55 }));
        if q > 0.9 {
            let y = base - get(out, i) / m * full;
            ui.canvas.line(x + w * 0.08, y, x + w * 0.92, y, 2.0, t.good);
        }
        if w > 22.0 {
            ui.label_center(Rect::new(x, r.bottom() - 11.0, w, 11.0), &i.to_string(), 9.0, Font::Mono, if on { t.ink } else { t.muted });
        }
    }
}

fn turn(ui: &mut Ui, r: Rect, (a, b): (f32, f32), angle: f64, q: f32) {
    let t = ui.theme.clone();
    let rad = (r.h / 2.0 - 6.0).max(10.0);
    let (cx, cy) = (r.x + rad + 20.0, r.y + r.h / 2.0);
    let len = (a * a + b * b).sqrt().max(1e-9);
    ui.canvas.stroke_circle(cx, cy, rad, 1.0, t.axis);
    ui.canvas.line(cx - rad, cy, cx + rad, cy, 1.0, t.grid);
    ui.canvas.line(cx, cy - rad, cx, cy + rad, 1.0, t.grid);
    let start = b.atan2(a);
    // Whole turns are left out of the picture; the number says them.
    let sweep = (angle % std::f64::consts::TAU) as f32;
    let tip = |ang: f32| (cx + ang.cos() * rad * 0.92, cy - ang.sin() * rad * 0.92);
    let arc: Vec<(f32, f32)> = (0..=24).map(|i| { let g = start + sweep * q * i as f32 / 24.0; (cx + g.cos() * rad * 0.45, cy - g.sin() * rad * 0.45) }).collect();
    ui.canvas.polyline(&arc, 2.0, t.palette[2]);
    let (x, y) = tip(start);
    ui.canvas.line(cx, cy, x, y, 2.0, t.palette[0].with_alpha(0.45));
    let (x, y) = tip(start + sweep * q);
    ui.canvas.line(cx, cy, x, y, 2.5, t.good);
    ui.canvas.fill_circle(x, y, 4.5, t.good);
    let g = start + sweep * q;
    let tx = cx + rad + 22.0;
    let w = (r.right() - tx).max(0.0);
    let line = |ui: &mut Ui, k: f32, s: &str, c: Color| ui.label(Rect::new(tx, cy - 26.0 + k * 18.0, w, 16.0), s, 12.0, Font::Mono, c);
    line(ui, 0.0, &format!("({}, {})", num(a as f64), num(b as f64)), t.palette[0]);
    line(ui, 1.0, &format!("↻ {} rad = {}°", num(angle), num(angle.to_degrees())), t.palette[2]);
    line(ui, 2.0, &format!("({}, {})", num((g.cos() * len) as f64), num((g.sin() * len) as f64)), t.good);
}

fn lookup(ui: &mut Ui, r: Rect, rows: usize, row: usize, out: &[f32], q: f32) {
    let t = ui.theme.clone();
    let n = 9usize;
    let h = (r.h - 4.0) / n as f32;
    let v = squeeze(out, 40);
    let m = span(&v);
    let tw = r.w * 0.62;
    let mid = n / 2;
    for i in 0..n {
        let id = row as i64 + i as i64 - mid as i64;
        if id < 0 || id >= rows as i64 {
            continue;
        }
        let y = r.y + 2.0 + i as f32 * h;
        let on = i == mid;
        ui.label_right(Rect::new(r.x, y, 60.0, h), &id.to_string(), 9.5, Font::Mono, if on { t.ink } else { t.muted });
        let line = Rect::new(r.x + 68.0, y + 1.5, tw, h - 3.0);
        ui.canvas.fill_round_rect(line, 2.0, if on { t.series.with_alpha(0.25) } else { t.inset });
    }
    // The row slides out as the token's vector.
    let y = r.y + 2.0 + mid as f32 * h;
    let line = Rect::new(r.x + 68.0 + q * (r.w - 68.0 - tw).max(0.0), y - q * 3.0, tw, h + q * 6.0);
    ui.canvas.fill_round_rect(line, 3.0, t.surface);
    ui.canvas.stroke_round_rect(line, 3.0, 1.5, t.good);
    let w = (line.w - 6.0) / v.len().max(1) as f32;
    for (k, x) in v.iter().enumerate() {
        ui.canvas.fill_rect(Rect::new(line.x + 3.0 + k as f32 * w, line.y + 2.5, (w - 0.8).max(0.8), line.h - 5.0), t.inset.mix(sign(&t, *x), (x.abs() / m).sqrt()));
    }
}

fn draw_token(ui: &mut Ui, r: Rect, p: &[f32], at: f32, names: &[String], chosen: usize, q: f32) {
    let t = ui.theme.clone();
    let total: f32 = p.iter().sum::<f32>().max(1e-9);
    let strip = Rect::new(r.x, r.y + r.h * 0.38, r.w, (r.h * 0.34).min(40.0));
    let mut x = strip.x;
    for (i, v) in p.iter().enumerate() {
        let w = v / total * strip.w;
        let on = i == chosen;
        let col = t.palette[i % 6];
        ui.canvas.fill_rect(Rect::new(x, strip.y, (w - 1.0).max(0.6), strip.h), col.with_alpha(if on && q > 0.9 { 0.95 } else { 0.45 }));
        if w > 26.0 {
            let n = names.get(i).cloned().unwrap_or_else(|| i.to_string());
            ui.label_center(Rect::new(x, strip.y, w, strip.h), &cut(&n, (w / 7.5) as usize), 11.0, Font::Mono, t.ink);
            ui.label_center(Rect::new(x, strip.bottom() + 2.0, w, 12.0), &pct(v / total), 9.5, Font::Mono, t.muted);
        }
        x += w;
    }
    // The pointer swings and settles on the drawn number.
    let k = (at / total).clamp(0.0, 1.0);
    let swing = (1.0 - q) * (q * 9.0).sin() * 0.35;
    let px = strip.x + (k + swing).clamp(0.0, 1.0) * strip.w;
    ui.canvas.fill_triangle([(px - 6.0, strip.y - 12.0), (px + 6.0, strip.y - 12.0), (px, strip.y - 1.0)], t.good);
    ui.canvas.line(px, strip.y, px, strip.bottom(), 2.0, t.good);
    let s = num(at as f64);
    let w = ui.text_width(&s, 11.0, Font::Mono);
    ui.label(Rect::new((px - w / 2.0).clamp(r.x, (r.right() - w).max(r.x)), strip.y - 27.0, w + 4.0, 13.0), &s, 11.0, Font::Mono, t.good);
}

#[allow(clippy::too_many_arguments)]
fn slide(ui: &mut Ui, r: Rect, seq: &[f32], window: usize, step: usize, at: usize, focus: usize, out: &[f32], q: f32) {
    let t = ui.theme.clone();
    let cap = ((r.w / 20.0) as usize).clamp(8, 48).max(window).min(seq.len().max(1));
    let start = (at + window / 2).saturating_sub(cap / 2).min(seq.len().saturating_sub(cap));
    let w = r.w / cap as f32;
    let m = span(&seq[start..(start + cap).min(seq.len())]);
    let (y1, y2) = (r.y + r.h * 0.12, r.y + r.h * 0.64);
    let h = r.h * 0.26;
    for k in 0..cap {
        let Some(v) = seq.get(start + k) else { break };
        let c = Rect::new(r.x + k as f32 * w, y1, w - 1.5, h);
        ui.canvas.fill_round_rect(c, 2.0, t.inset.mix(sign(&t, *v), (v.abs() / m).sqrt()));
    }
    // The window comes in from the left and stops where the shown result is made.
    let stop = (at.saturating_sub(start)) as f32;
    let pos = (stop * q).floor().max(0.0);
    let pos = if step > 1 { (pos / step as f32).floor() * step as f32 } else { pos };
    let pos = if q >= 1.0 { stop } else { pos };
    let win = Rect::new(r.x + pos * w - 1.0, y1 - 3.0, window as f32 * w + 1.0, h + 6.0);
    ui.canvas.fill_round_rect(win, 4.0, t.palette[1].with_alpha(0.18));
    ui.canvas.stroke_round_rect(win, 4.0, 2.0, t.palette[1]);
    if out.is_empty() {
        return;
    }
    let mo = span(out);
    let done = focus as f32 * q;
    let n = ((r.w / w) as usize).min(out.len());
    let os = focus.saturating_sub(n / 2).min(out.len() - n);
    for k in 0..n {
        let i = os + k;
        let c = Rect::new(r.x + k as f32 * w, y2, w - 1.5, h);
        let on = i as f32 <= done;
        ui.canvas.fill_round_rect(c, 2.0, if on { t.inset.mix(sign(&t, out[i]), (out[i].abs() / mo).sqrt()) } else { t.inset });
        if i == focus && q > 0.9 {
            ui.canvas.stroke_round_rect(c.inset(-1.0), 3.0, 2.0, t.good);
            ui.canvas.line(win.x + win.w / 2.0, win.bottom(), c.x + c.w / 2.0, c.y, 1.5, t.good.with_alpha(0.7));
        }
    }
}

fn heat(ui: &mut Ui, r: Rect, rows: usize, cols: usize, data: &[f32], boxed: Option<(usize, usize, usize, usize)>, q: f32) {
    let t = ui.theme.clone();
    if rows == 0 || cols == 0 || data.len() < rows * cols {
        return;
    }
    let (sr, sc) = (rows.div_ceil(64), cols.div_ceil(96));
    let (nr, nc) = (rows.div_ceil(sr), cols.div_ceil(sc));
    let cell = (r.h / nr as f32).min(r.w / nc as f32);
    // Long thin matrices stretch across instead of shrinking to a thread.
    let (cw, ch) = if cell * (nc as f32) < r.w * 0.3 && nc > 1 { ((r.w * 0.6 / nc as f32).min(28.0), (r.h / nr as f32).min(28.0)) } else { (cell.min(30.0), cell.min(30.0)) };
    let (x0, y0) = (r.x + (r.w - cw * nc as f32) / 2.0, r.y + (r.h - ch * nr as f32) / 2.0);
    let m = span(data);
    for i in 0..nr {
        for j in 0..nc {
            let v = data[(i * sr) * cols + j * sc];
            let gap = if cw > 5.0 { 1.0 } else { 0.0 };
            ui.canvas.fill_rect(Rect::new(x0 + j as f32 * cw, y0 + i as f32 * ch, cw - gap, ch - gap), t.inset.mix(sign(&t, v), if v.is_finite() { (v.abs() / m).sqrt() } else { 0.0 }));
        }
    }
    if let Some((br, bc, bh, bw)) = boxed {
        // The box walks there row by row.
        let total = br * nc.max(1) + bc;
        let k = (total as f32 * q) as usize;
        let (cr, cc) = if q >= 1.0 { (br, bc) } else { (k / nc.max(1), k % nc.max(1)) };
        let b = Rect::new(x0 + cc as f32 / sc as f32 * cw - 1.0, y0 + cr as f32 / sr as f32 * ch - 1.0, bw as f32 / sc as f32 * cw + 1.0, bh as f32 / sr as f32 * ch + 1.0);
        ui.canvas.stroke_round_rect(b, 2.0, 2.0, t.good);
    }
}

fn points(ui: &mut Ui, r: Rect, pts: &[(f32, f32, usize)], hot: &[usize], line: Option<(f32, f32)>, q: f32) {
    let t = ui.theme.clone();
    let fin: Vec<&(f32, f32, usize)> = pts.iter().filter(|p| p.0.is_finite() && p.1.is_finite()).collect();
    if fin.is_empty() {
        return;
    }
    let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for p in &fin {
        (x0, x1, y0, y1) = (x0.min(p.0), x1.max(p.0), y0.min(p.1), y1.max(p.1));
    }
    let (dx, dy) = ((x1 - x0).max(1e-9), (y1 - y0).max(1e-9));
    let at = |x: f32, y: f32| (r.x + 8.0 + (x - x0) / dx * (r.w - 16.0), r.bottom() - 6.0 - (y - y0) / dy * (r.h - 12.0));
    let step = pts.len().div_ceil(1500);
    for p in pts.iter().step_by(step).filter(|p| p.0.is_finite() && p.1.is_finite()) {
        let (x, y) = at(p.0, p.1);
        ui.canvas.fill_circle(x, y, 2.6, t.palette[p.2 % 8].with_alpha(0.6));
    }
    if let Some((a, b)) = line {
        // y = a + b x, drawn across.
        let xe = x0 + dx * q;
        let (p, e) = (at(x0, a + b * x0), at(xe, a + b * xe));
        ui.canvas.line(p.0, p.1, e.0, e.1, 2.0, t.good);
    }
    if let Some((&first, others)) = hot.split_first() {
        if let Some(p) = pts.get(first) {
            let (x, y) = at(p.0, p.1);
            for (k, o) in others.iter().filter_map(|&o| pts.get(o)).enumerate() {
                let (ox, oy) = at(o.0, o.1);
                let g = (q * others.len() as f32 - k as f32).clamp(0.0, 1.0);
                ui.canvas.line(x, y, x + (ox - x) * g, y + (oy - y) * g, 1.5, t.good.with_alpha(0.8));
                ui.canvas.fill_circle(ox, oy, 4.0, t.palette[o.2 % 8]);
            }
            ui.canvas.fill_circle(x, y, 6.0, t.good);
        }
    }
}

fn path(ui: &mut Ui, r: Rect, p: &[(String, bool)], q: f32) {
    let t = ui.theme.clone();
    if p.is_empty() {
        return caption(ui, r, &tr("One leaf: no question to ask"));
    }
    let shown = p.len().min(5);
    let h = r.h / shown as f32;
    let k = q * shown as f32;
    for (i, (ask, yes)) in p.iter().take(shown).enumerate() {
        let a = (k - i as f32 + 0.3).clamp(0.15, 1.0);
        let y = r.y + i as f32 * h;
        let c = if *yes { t.good } else { t.palette[1] };
        let pill = Rect::new(r.x + i as f32 * 14.0, y + 2.0, (r.w - shown as f32 * 14.0 - 50.0).max(60.0), (h - 5.0).min(24.0));
        ui.canvas.fill_round_rect(pill, 6.0, t.surface.with_alpha(a));
        ui.canvas.stroke_round_rect(pill, 6.0, 1.0, c.with_alpha(a));
        ui.label(pill.pad(8.0, 0.0, 6.0, 0.0), ask, 11.0, Font::Mono, t.ink.with_alpha(a));
        if k > i as f32 + 0.6 {
            ui.label(Rect::new(pill.right() + 8.0, pill.y, 46.0, pill.h), &if *yes { tr("yes") } else { tr("no") }, 11.0, Font::Medium, c);
        }
    }
    if p.len() > shown {
        ui.label_right(Rect::new(r.x, r.bottom() - 11.0, r.w, 11.0), &trf("and {} more questions", &[&(p.len() - shown)]), 9.5, Font::Regular, t.muted);
    }
}
