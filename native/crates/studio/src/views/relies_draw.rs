//! "What it relies on", drawn on the input itself: a heat map over a picture, a band under a
//! series, coloured words, a sized graph; and the list of parts with their bars.

use modeldive_engine::rely::{Part, Picture, Shown, Spot};
use modeldive_ui::canvas::{pixel, Color, Rect};
use modeldive_ui::{Font, Ui};

use super::relies_input::{known, Ready};
use crate::lang::{tr, trf};

/// Whether an input has a picture of its own, beside the list of its parts.
pub fn has_view(s: &Shown) -> bool {
    !matches!(s, Shown::Numbers(_) | Shown::Items(_))
}

/// The height the input asks for in a column `w` wide.
pub fn height(s: &Shown, w: f32) -> f32 {
    match s {
        Shown::Picture(p) => (w * p.h as f32 / p.w.max(1) as f32).clamp(120.0, 360.0),
        Shown::Series(_, f) => 170.0 + 40.0 * (*f).min(4) as f32,
        Shown::Words(l) => 14.0 + 42.0 * (l.iter().map(|x| x.chars().count() as f32 * 8.2 + 21.0).sum::<f32>() / w.max(80.0)).ceil(),
        Shown::Graph { .. } => (w * 0.75).clamp(220.0, 380.0),
        _ => 0.0,
    }
}

/// A part's name, by where it lies.
pub fn part_name(p: &Part, rate: f32) -> String {
    match p.spot {
        Spot::Tile(_) => {
            let (r, c) = p.name.split_once(':').unwrap_or(("", ""));
            trf("row {}, column {}", &[&r, &c])
        }
        Spot::Span(a, b) if rate > 0.0 => trf("{} s", &[&format!("{:.1}–{:.1}", a as f32 / rate, b as f32 / rate)]),
        Spot::Span(a, b) if b - a == 1 => trf("step {}", &[&(a + 1)]),
        Spot::Span(a, b) => trf("steps {}", &[&format!("{}–{}", a + 1, b)]),
        _ if p.name.trim().is_empty() => "·".into(),
        _ => known(&p.name),
    }
}

/// How strongly a part is coloured: its weight against the largest one.
fn tint(ui: &Ui, k: f32, most: f32) -> Color {
    ui.theme.diverge[usize::from(k >= 0.0)].with_alpha(most * k.abs().min(1.0))
}

/// A picture on the page, resampled once for its size.
#[derive(Default)]
pub struct Pixels {
    key: (usize, usize, u64),
    px: Vec<u32>,
}

impl Pixels {
    /// Draw `p` as large as fits; returns where it went.
    pub fn draw(&mut self, ui: &mut Ui, r: Rect, p: &Picture) -> Rect {
        let k = (r.w / p.w.max(1) as f32).min(r.h / p.h.max(1) as f32);
        let (w, h) = (p.w as f32 * k, p.h as f32 * k);
        let at = Rect::new(r.x + (r.w - w) / 2.0, r.y, w, h);
        let s = ui.canvas.scale;
        let (sw, sh) = ((w * s).round().max(1.0) as usize, (h * s).round().max(1.0) as usize);
        let sum = p.px.iter().step_by((p.px.len() / 509).max(1)).fold(p.px.len() as u64, |a, v| a.wrapping_mul(1_099_511_628_211).wrapping_add(u64::from(*v)));
        if self.key != (sw, sh, sum) && sw * sh < 20_000_000 && p.w * p.h > 0 {
            // Small pictures keep their square points.
            self.px = if p.w < 64 { (0..sw * sh).map(|i| p.px[(i / sw * p.h / sh) * p.w + i % sw * p.w / sw]).collect() } else { super::see_vit::resample(&p.px, p.w, p.h, sw, sh) };
            self.key = (sw, sh, sum);
        }
        ui.canvas.draw_image(&self.px, sw, sh, at, false);
        at
    }
}

/// The input with every part coloured by `values`; a part in `out` is marked as taken out.
/// Returns the part that was clicked.
pub fn on_input(ui: &mut Ui, r: Rect, ready: &Ready, shown: &Shown, values: &[f32], out: &[bool], pixels: &mut Pixels) -> Option<usize> {
    let t = ui.theme.clone();
    let parts = &ready.bench.subject.parts;
    let most = values.iter().fold(1e-12f32, |a, v| a.max(v.abs()));
    let k = |i: usize| values.get(i).map_or(0.0, |v| v / most);
    let gone = |i: usize| out.get(i).copied().unwrap_or(false);
    let mut hit = None;
    let mut over = None;
    match shown {
        Shown::Picture(p) => {
            let at = pixels.draw(ui, r, p);
            for (i, part) in parts.iter().enumerate() {
                let Spot::Tile([x, y, w, h]) = part.spot else { continue };
                let c = Rect::new(at.x + x * at.w, at.y + y * at.h, w * at.w, h * at.h);
                if k(i) != 0.0 {
                    // A quiet veil first, so that a colour is seen on any picture.
                    let a = k(i).abs().min(1.0);
                    let veil = pixel(ui.theme.surface.mix(t.diverge[usize::from(k(i) >= 0.0)], a).with_alpha(0.28 + 0.4 * a));
                    ui.canvas.draw_image(&[veil], 1, 1, c, false);
                }
                if gone(i) {
                    ui.canvas.stroke_round_rect(c.inset(1.0), 2.0, 1.5, t.warning);
                }
                if ui.hover(c) {
                    over = Some(i);
                    ui.canvas.stroke_round_rect(c.inset(0.5), 1.0, 1.5, t.ink);
                    if ui.clicked(c) {
                        hit = Some(i);
                    }
                }
            }
        }
        Shown::Series(v, f) => {
            let f = (*f).max(1);
            let steps = v.len() / f;
            let from = parts.iter().filter_map(|p| if let Spot::Span(a, _) = p.spot { Some(a) } else { None }).min().unwrap_or(0);
            let ahead = &ready.ahead;
            let wide = (steps - from + ahead.len()).max(1) as f32;
            let plot = Rect::new(r.x, r.y + 4.0, r.w, r.h - 44.0);
            let x_of = |s: usize| plot.x + (s - from) as f32 / wide * plot.w;
            let by_channel = parts.iter().any(|p| matches!(p.spot, Spot::Entry(..)));
            for (i, part) in parts.iter().enumerate() {
                let Spot::Span(a, b) = part.spot else { continue };
                let c = Rect::new(x_of(a), plot.y, x_of(b) - x_of(a), plot.h);
                let tone = tint(ui, k(i), 0.22);
                ui.canvas.fill_rect(c.pad(0.5, 0.0, 0.5, 0.0), tone);
                let band = Rect::new(c.x + 0.5, plot.bottom() + 4.0, (c.w - 1.0).max(1.0), 14.0);
                let ground = t.muted.with_alpha(0.16);
                ui.canvas.fill_round_rect(band, 2.0, ground);
                let tone = tint(ui, k(i), 0.95);
                ui.canvas.fill_round_rect(band, 2.0, tone);
                if gone(i) {
                    ui.canvas.stroke_round_rect(Rect::new(c.x + 1.0, c.y, (c.w - 2.0).max(1.0), c.h + 20.0), 3.0, 1.5, t.warning);
                }
                let all = Rect::new(c.x, c.y, c.w, c.h + 20.0);
                if ui.hover(all) {
                    over = Some(i);
                    if ui.clicked(all) {
                        hit = Some(i);
                    }
                }
            }
            // Every channel on its own scale when they are the parts, else all on one.
            let rows = if by_channel { f.min(8) } else { 1 };
            for row in 0..rows {
                let lane = Rect::new(plot.x, plot.y + plot.h / rows as f32 * row as f32, plot.w, plot.h / rows as f32);
                let mine = |c: usize| !by_channel || c == row;
                let vals = v.iter().enumerate().skip(from * f).filter(|(i, _)| mine(i % f)).map(|x| *x.1).chain(if by_channel { &[][..] } else { &ahead[..] }.iter().copied());
                let (lo, hi) = vals.fold((f32::INFINITY, f32::NEG_INFINITY), |a, x| (a.0.min(x), a.1.max(x)));
                let y_of = |x: f32| lane.bottom() - 4.0 - (x - lo) / (hi - lo).max(1e-9) * (lane.h - 8.0);
                for c in (0..f).filter(|c| mine(*c)) {
                    let ink = if by_channel { t.ink2.mix(t.diverge[usize::from(k(row) >= 0.0)], k(row).abs()) } else { [t.ink2, t.series, t.muted][c % 3] };
                    if steps - from > (plot.w * 2.0) as usize {
                        // A long recording: the lowest and highest value of every column.
                        for px in 0..plot.w as usize {
                            let (a, b) = (from + (px as f32 / plot.w * wide) as usize, from + ((px + 1) as f32 / plot.w * wide) as usize);
                            let s = &v[(a * f).min(v.len())..(b.max(a + 1) * f).min(v.len())];
                            let (l, h) = s.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, x| (a.0.min(*x), a.1.max(*x)));
                            if l <= h {
                                ui.canvas.fill_rect(Rect::new(plot.x + px as f32, y_of(h), 1.0, (y_of(l) - y_of(h)).max(1.0)), ink);
                            }
                        }
                    } else {
                        let pts: Vec<(f32, f32)> = (from..steps).map(|s| (x_of(s) + plot.w / wide / 2.0, y_of(v[s * f + c]))).collect();
                        ui.canvas.polyline(&pts, 1.6, ink);
                    }
                }
                if !by_channel && !ahead.is_empty() {
                    let pts: Vec<(f32, f32)> = ahead.iter().enumerate().map(|(i, a)| (plot.x + ((steps - from + i) as f32 + 0.5) / wide * plot.w, y_of(*a))).collect();
                    ui.canvas.polyline(&pts, 2.0, t.series);
                    ui.canvas.fill_rect(Rect::new(x_of(steps), plot.y, 1.0, plot.h), t.axis);
                }
                if by_channel {
                    let all = lane;
                    if ui.hover(all) {
                        over = Some(row);
                        if ui.clicked(all) {
                            hit = Some(row);
                        }
                    }
                }
            }
            let low = Rect::new(plot.x, plot.bottom() + 20.0, plot.w, 16.0);
            let (a, b) = if ready.rate > 0.0 { (trf("{} s", &[&"0"]), trf("{} s", &[&format!("{:.1}", steps as f32 / ready.rate)])) } else { (trf("step {}", &[&(from + 1)]), if ahead.is_empty() { trf("step {}", &[&steps]) } else { tr("the forecast") }) };
            // Time runs from left to right in every language.
            let (a, b) = if ui.state.rtl { (b, a) } else { (a, b) };
            let (first, last) = (ui.at(low, 0.0, 160.0, low.y, 16.0), ui.at(low, low.w - 160.0, 160.0, low.y, 16.0));
            ui.label(first, &a, 10.5, Font::Regular, t.muted);
            ui.label_right(last, &b, 10.5, Font::Regular, t.muted);
        }
        Shown::Words(_) => {
            let (mut x, mut y) = (0.0, r.y + 4.0);
            for (i, part) in parts.iter().enumerate() {
                let name = if part.name.is_empty() { "·" } else { &part.name };
                let w = (ui.text_width(name, 14.5, Font::Regular) + 14.0).clamp(24.0, r.w);
                if x + w > r.w && x > 0.0 {
                    x = 0.0;
                    y += 42.0;
                }
                let c = ui.at(r, x, w, y, 26.0);
                let ground = t.muted.with_alpha(0.16);
                ui.canvas.fill_round_rect(c, 5.0, ground);
                let tone = tint(ui, k(i), 0.62);
                ui.canvas.fill_round_rect(c, 5.0, tone);
                ui.label_center(c, name, 14.5, Font::Regular, if gone(i) { t.muted } else { t.ink });
                if gone(i) {
                    ui.canvas.fill_rect(Rect::new(c.x + 5.0, c.y + 13.0, c.w - 10.0, 1.5), t.warning);
                }
                if ui.hover(c) {
                    over = Some(i);
                    if ui.clicked(c) {
                        hit = Some(i);
                    }
                }
                x += w + 5.0;
            }
        }
        Shown::Graph { nodes, links, focus } => {
            let inner = r.inset(22.0);
            let place = |i: usize| ready.places.get(i).copied().unwrap_or_default();
            let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
            // The frame holds every node, so that nothing jumps when one is taken out.
            let framed: Vec<usize> = if let Shown::Graph { nodes, .. } = &ready.shown { nodes.clone() } else { nodes.clone() };
            for n in &framed {
                let p = place(*n);
                (0..2).for_each(|a| { lo[a] = lo[a].min(p[a]); hi[a] = hi[a].max(p[a]) });
            }
            let at = |i: usize| {
                let p = place(i);
                (inner.x + (p[0] - lo[0]) / (hi[0] - lo[0]).max(1e-6) * inner.w, inner.y + (p[1] - lo[1]) / (hi[1] - lo[1]).max(1e-6) * inner.h)
            };
            let (mx, my) = ui.input.mouse;
            for (a, b) in links {
                let (p, q) = (at(*a), at(*b));
                ui.canvas.line(p.0, p.1, q.0, q.1, 1.0, t.axis);
            }
            for (i, part) in parts.iter().enumerate() {
                let Spot::Link(a, b) = part.spot else { continue };
                let (p, q) = (at(a), at(b));
                let ink = if gone(i) { t.warning.with_alpha(0.5) } else { t.muted.mix(t.diverge[usize::from(k(i) >= 0.0)], (k(i).abs() * 1.5).min(1.0)) };
                ui.canvas.line(p.0, p.1, q.0, q.1, 1.5 + 5.0 * k(i).abs(), ink);
                // Close to the line, between its ends.
                let (dx, dy) = (q.0 - p.0, q.1 - p.1);
                let s = (((mx - p.0) * dx + (my - p.1) * dy) / (dx * dx + dy * dy).max(1e-6)).clamp(0.15, 0.85);
                let (cx, cy) = (p.0 + dx * s, p.1 + dy * s);
                if ui.hover(r) && (mx - cx).hypot(my - cy) < 5.0 {
                    over = Some(i);
                    if ui.clicked(r) {
                        hit = Some(i);
                    }
                }
            }
            let small = framed.len() > 40;
            for n in &framed {
                let p = at(*n);
                let part = parts.iter().position(|x| x.spot == Spot::Node(*n));
                let w = part.map_or(0.0, k);
                let size = if small { 3.0 } else { 5.5 } + 8.0 * w.abs();
                let there = nodes.contains(n);
                let fill = if part.is_some() && w != 0.0 { t.muted.mix(t.diverge[usize::from(w >= 0.0)], (w.abs() * 1.6).min(1.0)) } else if Some(*n) == *focus { t.series } else { t.muted };
                ui.canvas.fill_circle(p.0, p.1, size + 1.5, t.surface);
                if there {
                    ui.canvas.fill_circle(p.0, p.1, size, fill);
                } else {
                    ui.canvas.stroke_circle(p.0, p.1, size, 1.5, t.warning);
                }
                if Some(*n) == *focus {
                    ui.canvas.stroke_circle(p.0, p.1, size + 3.5, 1.5, t.series);
                }
                if !small || Some(*n) == *focus {
                    let name = ready.node_names.get(*n).cloned().unwrap_or_else(|| (n + 1).to_string());
                    ui.label_center(Rect::new(p.0 - 40.0, p.1 + size + 2.0, 80.0, 13.0), &name, 10.0, Font::Regular, t.ink2);
                }
                if let Some(i) = part.filter(|_| (mx - p.0).hypot(my - p.1) < size + 4.0 && ui.hover(r)) {
                    over = Some(i);
                    if ui.clicked(r) {
                        hit = Some(i);
                    }
                }
            }
        }
        _ => {}
    }
    if let Some(i) = over {
        ui.set_cursor(modeldive_ui::Cursor::Hand);
        let act = if gone(i) { tr("Click to put it back") } else { tr("Click to take it out") };
        let v = values.get(i).filter(|_| most > 1e-12).map(|v| format!(": {v:+.3}")).unwrap_or_default();
        ui.tip_here(format!("{}{}\n{act}", part_name(&parts[i], ready.rate), crate::util::ltr(v)));
    }
    hit
}

/// One line of the list.
pub struct Row {
    pub name: String,
    /// Its own value (a column's number), between the name and the bar.
    pub detail: String,
    pub value: f32,
    pub error: f32,
    pub text: String,
    /// The same part in the pinned run.
    pub pinned: Option<f32>,
    pub out: bool,
}

pub const ROW: f32 = 26.0;

/// The parts with a bar each, from a common zero. Returns the row that was clicked.
pub fn bars(ui: &mut Ui, r: Rect, rows: &[Row]) -> Option<usize> {
    let t = ui.theme.clone();
    let details = rows.iter().any(|x| !x.detail.is_empty());
    let size = |ui: &mut Ui, f: &dyn Fn(&Row) -> &str, s: f32| rows.iter().map(|x| ui.text_width(f(x), s, Font::Regular)).fold(0.0f32, f32::max);
    let name_w = (size(ui, &|x| &x.name, 12.5) + 14.0).clamp(50.0, r.w * 0.36);
    let detail_w = if details { (size(ui, &|x| &x.detail, 12.0) + 14.0).clamp(40.0, r.w * 0.2) } else { 0.0 };
    let text_w = (size(ui, &|x| &x.text, 12.0) + 10.0).clamp(44.0, r.w * 0.3);
    let bar_w = (r.w - name_w - detail_w - text_w - 12.0).max(30.0);
    let ends = |x: &Row| [x.value - x.error, x.value + x.error, x.pinned.unwrap_or(0.0)];
    let lo = rows.iter().flat_map(ends).fold(0.0f32, f32::min);
    let hi = rows.iter().flat_map(ends).fold(0.0f32, f32::max);
    let scale = bar_w / (hi - lo).max(1e-12);
    let zero = name_w + detail_w + -lo * scale;
    let mut hit = None;
    for (i, x) in rows.iter().enumerate() {
        let y = r.y + i as f32 * ROW;
        let line = Rect::new(r.x, y, r.w, ROW);
        if ui.hover(line) {
            ui.canvas.fill_round_rect(line, 5.0, t.wash);
            ui.set_cursor(modeldive_ui::Cursor::Hand);
            if ui.text_width(&x.name, 12.5, Font::Regular) > name_w - 10.0 {
                ui.tip_here(x.name.clone());
            }
            if ui.clicked(line) {
                hit = Some(i);
            }
        }
        let ink = if x.out { t.muted } else { t.ink };
        ui.label(ui.at(line, 4.0, name_w - 10.0, y, ROW), &x.name, 12.5, Font::Regular, ink);
        if x.out {
            ui.canvas.fill_rect(ui.at(line, 4.0, (name_w - 14.0).min(60.0), y + ROW / 2.0, 1.5), t.warning);
        }
        if details {
            ui.label(ui.at(line, name_w, detail_w - 6.0, y, ROW), &x.detail, 12.0, Font::Regular, t.ink2);
        }
        let len = (x.value * scale).abs();
        let from = if x.value >= 0.0 { zero } else { zero - len };
        if len > 0.0 {
            let tone = t.diverge[usize::from(x.value >= 0.0)].with_alpha(if x.out { 0.35 } else { 0.9 });
            ui.canvas.fill_round_rect(ui.at(line, from, len.max(1.5), y + 7.0, ROW - 14.0), 2.0, tone);
        }
        if x.error > 0.0 {
            let (a, b) = (zero + (x.value - x.error) * scale, zero + (x.value + x.error) * scale);
            ui.canvas.fill_rect(ui.at(line, a, (b - a).max(1.0), y + ROW / 2.0 - 0.5, 1.0), t.ink2);
        }
        if let Some(p) = x.pinned {
            ui.canvas.fill_rect(ui.at(line, zero + p * scale - 1.0, 2.0, y + 4.0, ROW - 8.0), t.ink);
        }
        ui.label_right(ui.at(line, r.w - text_w - 4.0, text_w, y, ROW), &x.text, 12.0, Font::Medium, ink);
    }
    let base = ui.at(r, zero - 0.5, 1.0, r.y, rows.len() as f32 * ROW);
    ui.canvas.fill_rect(base, t.axis);
    hit
}
