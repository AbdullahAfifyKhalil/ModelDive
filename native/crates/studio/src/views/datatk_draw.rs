//! Drawing for Data prep: the profile (summary cards, column table with small histograms,
//! correlation heat map), every chart of the gallery from its `datatk::chart` data, code boxes.

use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::charts;
use modeldive_ui::{Font, Ui};

use crate::lang::{tr, trf};

fn f(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(f64::NAN)
}

fn nums(j: Option<&Json>) -> Vec<f64> {
    j.and_then(Json::as_array).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()).unwrap_or_default()
}

pub fn short(x: f64) -> String {
    if !x.is_finite() {
        return "-".into();
    }
    let a = x.abs();
    if a >= 1e6 {
        format!("{:.2}M", x / 1e6)
    } else if a >= 1e4 {
        format!("{:.1}k", x / 1e3)
    } else if x.fract() == 0.0 {
        format!("{}", x as i64)
    } else if a >= 100.0 {
        format!("{x:.1}")
    } else {
        format!("{x:.3}")
    }
}

/// Every column in one row: what it holds, how much is empty, its middle and range, and its shape
/// (a small histogram, or its commonest words). Returns the height.
pub fn columns_table(ui: &mut Ui, r: Rect, cols: &[Json]) -> f32 {
    let t = ui.theme.clone();
    let heads = [tr("Column"), tr("Holds"), tr("Empty"), tr("Distinct"), tr("Middle"), tr("From, to"), tr("Shape")];
    let shares = if r.w >= 560.0 { [0.21, 0.11, 0.1, 0.11, 0.1, 0.17, 0.2] } else { [0.26, 0.14, 0.12, 0.0, 0.13, 0.0, 0.35] };
    let mut x = 0.0;
    let xs: Vec<f32> = shares.iter().map(|s| { let a = x; x += s * r.w; a }).collect();
    let at = |ui: &Ui, k: usize, y: f32, h: f32| ui.at(r, xs[k], (shares[k] * r.w - 8.0).max(0.0), y, h);
    for (i, h) in heads.iter().enumerate().filter(|x| shares[x.0] > 0.0) {
        let c = at(ui, i, r.y, 18.0);
        ui.label(c, h, 11.5, Font::Medium, t.muted);
    }
    ui.divider_h(r.x, r.right(), r.y + 22.0);
    let mut y = r.y + 26.0;
    for c in cols {
        let n = c.get("numeric").filter(|x| !x.is_null());
        let put = |ui: &mut Ui, k: usize, s: &str, font: Font, col: Color| {
            if shares[k] > 0.0 {
                let c = at(ui, k, y, 30.0);
                ui.label(c, s, 12.5, font, col);
            }
        };
        let name = c.get("name").and_then(Json::as_str).unwrap_or("");
        put(ui, 0, name, Font::Medium, t.ink);
        let tip = at(ui, 0, y, 30.0);
        if ui.text_width(name, 12.5, Font::Medium) > tip.w {
            ui.tooltip(tip, name);
        }
        put(ui, 1, &kind_word(c.get("type").and_then(Json::as_str).unwrap_or("")), Font::Regular, t.ink2);
        let miss = f(c, "missing_percent");
        put(ui, 2, &if miss > 0.0 { super::depth_parts::pct(miss / 100.0) } else { crate::lang::digits("0") }, Font::Mono, if miss > 0.0 { t.warning } else { t.muted });
        put(ui, 3, &crate::lang::quantity(&short(f(c, "unique"))), Font::Mono, t.ink2);
        let shape = at(ui, 6, y + 3.0, 24.0);
        if let Some(n) = n {
            put(ui, 4, &crate::lang::quantity(&short(f(n, "median"))), Font::Mono, t.ink);
            put(ui, 5, &trf("{} to {}", &[&short(f(n, "min")), &short(f(n, "max"))]), Font::Mono, t.ink2);
            let counts: Vec<f32> = nums(n.at(&["histogram", "counts"])).iter().map(|&v| v as f32).collect();
            spark(ui, shape, &counts, t.series);
            if ui.hover(shape) {
                ui.tooltip(shape, trf("Average {}, spread {}", &[&short(f(n, "mean")), &short(f(n, "std"))]));
            }
        } else if let Some(top) = c.get("top").and_then(Json::as_array) {
            let all: Vec<String> = top.iter().take(6).map(|v| format!("{} ×{}", v.get("value").and_then(Json::as_str).unwrap_or("").trim(), v.get("count").and_then(Json::as_i64).unwrap_or(0))).collect();
            let wide = ui.at(r, xs[4], r.w - xs[4], y, 30.0);
            ui.label(wide, &all.join(", "), 12.0, Font::Regular, t.ink2);
            ui.tooltip(wide, all.join("\n"));
        }
        y += 30.0;
    }
    y - r.y
}

/// What a column holds, in everyday words, from its type's name.
pub fn kind_word(name: &str) -> String {
    match name {
        "integer" | "int" => tr("whole number"),
        "float" => tr("number"),
        "boolean" | "bool" => tr("yes or no"),
        "datetime" => tr("date"),
        "struct" => tr("fields"),
        "null" => tr("nothing"),
        "text" => tr("text"),
        "list" => tr("list"),
        "image" => tr("picture"),
        "audio" => tr("sound"),
        "mixed" => tr("mixed"),
        other => crate::lang::tr_dyn(other),
    }
}

fn spark(ui: &mut Ui, r: Rect, counts: &[f32], c: Color) {
    let max = counts.iter().copied().fold(0.0f32, f32::max);
    if counts.is_empty() || max <= 0.0 {
        return;
    }
    let w = r.w / counts.len() as f32;
    for (i, &v) in counts.iter().enumerate() {
        let h = (v / max) * r.h;
        ui.canvas.fill_rect(Rect::new(r.x + i as f32 * w, r.bottom() - h, (w - 0.6).max(0.6), h), c);
    }
}

/// Which number columns move together: the strongest pairs first. Returns the height.
pub fn links(ui: &mut Ui, r: Rect, c: &Json) -> f32 {
    let t = ui.theme.clone();
    let mut y = r.y;
    ui.label(ui.at(r, 0.0, r.w, y, 18.0), &tr("Columns that move together"), 12.5, Font::Bold, t.ink);
    y += 24.0;
    let pairs = strongest(c);
    if pairs.is_empty() {
        return 24.0 + ui.paragraph(ui.at(r, 0.0, r.w, y, 18.0), &tr("There are not two columns of numbers to compare."), 12.0, Font::Regular, t.muted);
    }
    for (a, b, v) in pairs.iter().take(8) {
        let words = format!("{a} × {b}");
        let h = ui.paragraph_height(r.w - 50.0, &words, 12.0, Font::Regular);
        ui.paragraph(ui.at(r, 0.0, r.w - 50.0, y, h), &words, 12.0, Font::Regular, t.ink2);
        ui.label(ui.at(r, r.w - 44.0, 44.0, y, 18.0), &crate::util::ltr(crate::lang::digits(&format!("{v:.2}"))), 12.0, Font::Mono, t.ink);
        let line = ui.at(r, 0.0, r.w, y + h + 2.0, 4.0);
        super::depth_parts::bar(ui, line, v.abs() as f32, if *v < 0.0 { t.palette[1] } else { t.series });
        y += h + 13.0;
    }
    y += ui.paragraph(ui.at(r, 0.0, r.w, y, 18.0), &tr("0 is no link, 1 is a straight line, and below 0 one rises while the other falls."), 11.5, Font::Regular, t.muted);
    y - r.y
}

/// The pairs of a correlation matrix, the strongest first.
pub fn strongest(c: &Json) -> Vec<(String, String, f64)> {
    let names: Vec<&str> = c.get("columns").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).collect();
    let mut out = Vec::new();
    for (i, row) in c.get("matrix").and_then(Json::as_array).unwrap_or(&[]).iter().enumerate() {
        for (j, v) in nums(Some(row)).into_iter().enumerate().skip(i + 1).filter(|x| x.1.is_finite()) {
            if let (Some(a), Some(b)) = (names.get(i), names.get(j)) {
                out.push((a.to_string(), b.to_string(), v));
            }
        }
    }
    out.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
    out
}

fn correlation(ui: &mut Ui, r: Rect, c: &Json) {
    let t = ui.theme.clone();
    let names: Vec<String> = c.get("columns").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|x| x.as_str().map(String::from)).collect();
    let m: Vec<Vec<f64>> = c.get("matrix").and_then(Json::as_array).unwrap_or(&[]).iter().map(|row| nums(Some(row))).collect();
    let k = names.len();
    if k == 0 {
        ui.label(r, &tr("No numeric columns to correlate"), 12.0, Font::Regular, t.muted);
        return;
    }
    let label_w = 80.0f32.min(r.w * 0.3);
    let side = ((r.w - label_w).min(r.h - 30.0) / k as f32).max(4.0);
    let vals: Vec<f32> = m.iter().flat_map(|row| row.iter().map(|&v| if v.is_finite() { v as f32 } else { 0.0 })).collect();
    let grid = Rect::new(r.x + label_w, r.y, side * k as f32, side * k as f32);
    let names2 = names.clone();
    charts::heatmap(ui, grid, &vals, k, k, true, &|a, b, v| format!("{} × {}: {:.3}", names2[a], names2[b], v));
    for (i, n) in names.iter().enumerate() {
        if side >= 11.0 {
            ui.label_right(Rect::new(r.x, grid.y + i as f32 * side + (side - 14.0) / 2.0, label_w - 6.0, 14.0), n, 10.5, Font::Regular, t.muted);
        }
    }
    charts::legend_bar(ui, Rect::new(grid.x, grid.bottom() + 8.0, grid.w.min(200.0), 12.0), -1.0, 1.0, true);
}

struct Axes {
    plot: Rect,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}

impl Axes {
    fn new(ui: &mut Ui, r: Rect, (x0, x1): (f64, f64), (y0, y1): (f64, f64), xlabel: &str, ylabel: &str) -> Axes {
        let t = ui.theme.clone();
        let plot = r.pad(56.0, 24.0, 12.0, 34.0);
        let (x0, x1) = if x1 > x0 { (x0, x1) } else { (x0 - 1.0, x0 + 1.0) };
        let (y0, y1) = if y1 > y0 { (y0, y1) } else { (y0 - 1.0, y0 + 1.0) };
        let a = Axes { plot, x0, x1, y0, y1 };
        for v in charts::ticks(y0 as f32, y1 as f32, 5) {
            let y = a.y(v as f64);
            ui.canvas.line(plot.x, y, plot.right(), y, 1.0, t.grid);
            ui.label_right(Rect::new(r.x, y - 7.0, 50.0, 14.0), &charts::fmt(v), 10.5, Font::Regular, t.muted);
        }
        for v in charts::ticks(x0 as f32, x1 as f32, 6) {
            let x = a.x(v as f64);
            ui.canvas.line(x, plot.bottom(), x, plot.bottom() + 4.0, 1.0, t.axis);
            ui.label_center(Rect::new(x - 40.0, plot.bottom() + 6.0, 80.0, 14.0), &charts::fmt(v), 10.5, Font::Regular, t.muted);
        }
        ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.axis);
        ui.label_center(Rect::new(plot.x, plot.bottom() + 20.0, plot.w, 14.0), xlabel, 11.0, Font::Medium, t.ink2);
        ui.label(Rect::new(plot.x, r.y - 2.0, plot.w, 12.0), ylabel, 10.5, Font::Medium, t.muted);
        a
    }
    fn x(&self, v: f64) -> f32 {
        self.plot.x + ((v - self.x0) / (self.x1 - self.x0)) as f32 * self.plot.w
    }
    fn y(&self, v: f64) -> f32 {
        self.plot.bottom() - ((v - self.y0) / (self.y1 - self.y0)) as f32 * self.plot.h
    }
}

fn range(v: &[f64]) -> (f64, f64) {
    let lo = v.iter().copied().filter(|x| x.is_finite()).fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().filter(|x| x.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    if lo.is_finite() { (lo, hi) } else { (0.0, 1.0) }
}

fn pad(r: (f64, f64)) -> (f64, f64) {
    let d = (r.1 - r.0).abs().max(1e-9) * 0.04;
    (r.0 - d, r.1 + d)
}

/// Where a drawn chart maps data to the screen, so the view can turn a drag into a brush.
#[derive(Clone, Debug)]
pub struct Plot {
    pub rect: Rect,
    pub x: (f64, f64),
    pub y: (f64, f64),
    pub xcol: String,
    /// Scatter: brushes x and y; others brush x only.
    pub ycol: Option<String>,
    /// Parallel coordinates: (screen x, column, lo, hi) of each axis (brushed vertically).
    pub axes: Vec<(f32, String, f64, f64)>,
}

impl Plot {
    fn of(a: &Axes, xcol: &str, ycol: Option<&str>) -> Plot {
        Plot { rect: a.plot, x: (a.x0, a.x1), y: (a.y0, a.y1), xcol: xcol.into(), ycol: ycol.map(String::from), axes: Vec::new() }
    }
    pub fn data_x(&self, px: f32) -> f64 {
        self.x.0 + ((px - self.rect.x) / self.rect.w.max(1.0)) as f64 * (self.x.1 - self.x.0)
    }
    pub fn data_y(&self, py: f32) -> f64 {
        self.y.0 + ((self.rect.bottom() - py) / self.rect.h.max(1.0)) as f64 * (self.y.1 - self.y.0)
    }
}

/// Draw any chart of the gallery from its data; returns its mapping when it can be brushed.
pub fn chart(ui: &mut Ui, r: Rect, c: &Json) -> Option<Plot> {
    let mut plot = None;
    let t = ui.theme.clone();
    let kind = c.get("kind").and_then(Json::as_str).unwrap_or("");
    let s = |k: &str| c.get(k).and_then(Json::as_str).unwrap_or("").to_string();
    let pal = t.palette;
    match kind {
        "histogram" => {
            let series = c.get("series").and_then(Json::as_array).unwrap_or(&[]);
            let (lo, hi) = (f(c, "lo"), f(c, "hi"));
            let all: Vec<Vec<f64>> = series.iter().map(|s| nums(s.get("counts"))).collect();
            let max = all.iter().flatten().copied().fold(0.0, f64::max);
            let a = Axes::new(ui, r, (lo, hi), (0.0, max * 1.05), &s("x"), &tr("Count"));
            let n = all.first().map_or(0, Vec::len).max(1);
            let bw = (hi - lo) / n as f64;
            for (k, counts) in all.iter().enumerate() {
                let col = if all.len() == 1 { t.series } else { pal[k % 8].with_alpha(0.55) };
                for (i, &v) in counts.iter().enumerate() {
                    let (xa, xb) = (a.x(lo + i as f64 * bw), a.x(lo + (i + 1) as f64 * bw));
                    let yt = a.y(v);
                    ui.canvas.fill_rect(Rect::new(xa + 0.5, yt, (xb - xa - 1.0).max(0.8), a.plot.bottom() - yt), col);
                    if ui.hover(Rect::new(xa, a.plot.y, xb - xa, a.plot.h)) {
                        ui.tip_here(format!("{} – {}: {}", short(lo + i as f64 * bw), short(lo + (i + 1) as f64 * bw), v));
                    }
                }
            }
            let sel = nums(c.get("selected"));
            for (i, &v) in sel.iter().enumerate() {
                if v > 0.0 {
                    let (xa, xb) = (a.x(lo + i as f64 * bw), a.x(lo + (i + 1) as f64 * bw));
                    let yt = a.y(v);
                    ui.canvas.fill_rect(Rect::new(xa + 0.5, yt, (xb - xa - 1.0).max(0.8), a.plot.bottom() - yt), t.series_strong);
                }
            }
            legend(ui, r, &tr("Count"), series.iter().map(|s| s.get("name").and_then(Json::as_str).unwrap_or("").to_string()).collect(), &pal);
            plot = Some(Plot::of(&a, &s("x"), None));
        }
        "box" | "violin" => {
            let groups = c.get("groups").and_then(Json::as_array).unwrap_or(&[]);
            let (lo, hi) = pad((f(c, "lo"), f(c, "hi")));
            let a = Axes::new(ui, r, (0.0, groups.len().max(1) as f64), (lo, hi), "", &s("y"));
            let w = a.plot.w / groups.len().max(1) as f32;
            for (i, g) in groups.iter().enumerate() {
                let cx = a.plot.x + (i as f32 + 0.5) * w;
                let col = pal[i % 8];
                if kind == "violin" {
                    let xs = nums(g.get("kde_x"));
                    let ds = nums(g.get("kde"));
                    let dmax = ds.iter().copied().fold(0.0, f64::max).max(1e-12);
                    let half = w * 0.42;
                    let mut left: Vec<(f32, f32)> = xs.iter().zip(&ds).map(|(&x, &d)| (cx - (d / dmax) as f32 * half, a.y(x))).collect();
                    let right: Vec<(f32, f32)> = xs.iter().zip(&ds).rev().map(|(&x, &d)| (cx + (d / dmax) as f32 * half, a.y(x))).collect();
                    left.extend(right);
                    for p in left.windows(2) {
                        ui.canvas.line(p[0].0, p[0].1, p[1].0, p[1].1, 1.5, col);
                    }
                }
                let bw = if kind == "violin" { w * 0.12 } else { w * 0.4 };
                let (q1, q3, med) = (a.y(f(g, "q1")), a.y(f(g, "q3")), a.y(f(g, "median")));
                ui.canvas.fill_rect(Rect::new(cx - bw / 2.0, q3, bw, q1 - q3), col.with_alpha(0.25));
                ui.canvas.stroke_round_rect(Rect::new(cx - bw / 2.0, q3, bw, q1 - q3), 2.0, 1.2, col);
                ui.canvas.line(cx - bw / 2.0, med, cx + bw / 2.0, med, 2.0, col);
                let (wl, wh) = (a.y(f(g, "whisker_lo")), a.y(f(g, "whisker_hi")));
                ui.canvas.line(cx, q1, cx, wl, 1.0, col);
                ui.canvas.line(cx, q3, cx, wh, 1.0, col);
                ui.canvas.line(cx - bw / 4.0, wl, cx + bw / 4.0, wl, 1.0, col);
                ui.canvas.line(cx - bw / 4.0, wh, cx + bw / 4.0, wh, 1.0, col);
                for o in nums(g.get("outliers")) {
                    ui.canvas.stroke_circle(cx, a.y(o), 2.5, 1.0, col);
                }
                let name = g.get("name").and_then(Json::as_str).unwrap_or("");
                ui.label_center(Rect::new(cx - w / 2.0, a.plot.bottom() + 6.0, w, 14.0), if name.is_empty() { "all" } else { name }, 11.0, Font::Regular, t.ink2);
                if ui.hover(Rect::new(cx - w / 2.0, a.plot.y, w, a.plot.h)) {
                    ui.tip_here(format!("n {} · q1 {} · median {} · q3 {} · mean {}", short(f(g, "n")), short(f(g, "q1")), short(f(g, "median")), short(f(g, "q3")), short(f(g, "mean"))));
                }
            }
        }
        "scatter" => {
            let xs = nums(c.get("xs"));
            let ys = nums(c.get("ys"));
            let colors: Vec<String> = c.get("color").and_then(Json::as_array).unwrap_or(&[]).iter().map(|x| x.as_str().unwrap_or("").to_string()).collect();
            // The commonest first, as in the histogram, so a class keeps its colour.
            let mut count: std::collections::HashMap<&String, usize> = std::collections::HashMap::new();
            colors.iter().for_each(|c| *count.entry(c).or_default() += 1);
            let mut order: Vec<(&String, usize)> = count.into_iter().collect();
            order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let keys: Vec<String> = order.into_iter().map(|x| x.0.clone()).collect();
            let a = Axes::new(ui, r, pad(range(&xs)), pad(range(&ys)), &s("x"), &s("y"));
            let sel: Vec<bool> = c.get("sel").and_then(Json::as_array).map(|v| v.iter().map(|b| b.as_bool().unwrap_or(false)).collect()).unwrap_or_default();
            for (i, (&x, &y)) in xs.iter().zip(&ys).enumerate() {
                if x.is_finite() && y.is_finite() {
                    let col = colors.get(i).and_then(|k| keys.iter().position(|q| q == k)).map_or(t.series, |p| pal[p % 8]);
                    let col = match sel.get(i) {
                        Some(true) => t.series_strong,
                        Some(false) => col.with_alpha(0.18),
                        None => col.with_alpha(0.75),
                    };
                    ui.canvas.fill_dot(a.x(x), a.y(y), 2.2, col);
                }
            }
            plot = Some(Plot::of(&a, &s("x"), Some(&s("y"))));
            if let Some(fit) = c.get("fit").and_then(Json::as_array) {
                let (ia, ib) = (fit[0].as_f64().unwrap_or(0.0), fit[1].as_f64().unwrap_or(0.0));
                let x0 = a.x0;
                let x1 = a.x1;
                ui.canvas.line(a.x(x0), a.y(ia + ib * x0).clamp(a.plot.y, a.plot.bottom()), a.x(x1), a.y(ia + ib * x1).clamp(a.plot.y, a.plot.bottom()), 1.2, t.ink2.with_alpha(0.6));
            }
            ui.label_right(Rect::new(a.plot.x, a.plot.y, a.plot.w - 4.0, 14.0), &format!("r = {}", short(f(c, "pearson"))), 11.0, Font::Medium, t.ink2);
            legend(ui, r, &s("y"), keys, &pal);
        }
        "pair" => {
            let cols = c.get("columns").and_then(Json::as_array).unwrap_or(&[]);
            let k = cols.len();
            if k == 0 {
                return None;
            }
            let side = (r.w.min(r.h) - 30.0) / k as f32;
            let vals: Vec<Vec<f64>> = cols.iter().map(|c| nums(c.get("values"))).collect();
            let ranges: Vec<(f64, f64)> = vals.iter().map(|v| pad(range(v))).collect();
            for i in 0..k {
                for j in 0..k {
                    let cell = Rect::new(r.x + 20.0 + j as f32 * side, r.y + i as f32 * side, side - 4.0, side - 4.0);
                    ui.canvas.stroke_round_rect(cell, 2.0, 1.0, t.border);
                    let px = |v: f64, rg: (f64, f64), lo: f32, span: f32| lo + ((v - rg.0) / (rg.1 - rg.0)) as f32 * span;
                    if i == j {
                        let (lo, hi) = ranges[i];
                        let bins = 20;
                        let mut h = vec![0.0f32; bins];
                        for &v in vals[i].iter().filter(|v| v.is_finite()) {
                            h[(((v - lo) / (hi - lo)) * bins as f64).clamp(0.0, bins as f64 - 1.0) as usize] += 1.0;
                        }
                        spark(ui, cell.inset(4.0), &h, t.series);
                        ui.label(Rect::new(cell.x + 4.0, cell.y + 2.0, cell.w, 14.0), cols[i].get("name").and_then(Json::as_str).unwrap_or(""), 10.5, Font::Medium, t.ink2);
                    } else {
                        for (&x, &y) in vals[j].iter().zip(&vals[i]) {
                            if x.is_finite() && y.is_finite() {
                                ui.canvas.fill_dot(px(x, ranges[j], cell.x + 2.0, cell.w - 4.0), cell.bottom() - 2.0 - (px(y, ranges[i], 0.0, cell.h - 4.0)), 1.2, t.series.with_alpha(0.6));
                            }
                        }
                    }
                }
            }
        }
        "heatmap" => correlation(ui, r, c),
        "timeseries" => {
            let ts = nums(c.get("t"));
            let vs = nums(c.get("values"));
            let a = Axes::new(ui, r, range(&ts), pad(range(&vs)), &format!("{} ({})", s("x"), crate::lang::tr_dyn(&s("every"))), &trf("mean of {}", &[&s("y")]));
            let pts: Vec<(f32, f32)> = ts.iter().zip(&vs).filter(|(_, v)| v.is_finite()).map(|(&x, &y)| (a.x(x), a.y(y))).collect();
            ui.canvas.polyline(&pts, 1.6, t.series);
            let labels: Vec<String> = c.get("labels").and_then(Json::as_array).unwrap_or(&[]).iter().map(|x| x.as_str().unwrap_or("").to_string()).collect();
            if let (Some(fl), Some(ll)) = (labels.first(), labels.last()) {
                ui.label(Rect::new(a.plot.x, a.plot.bottom() + 20.0, 120.0, 14.0), fl, 10.5, Font::Regular, t.muted);
                ui.label_right(Rect::new(a.plot.right() - 120.0, a.plot.bottom() + 20.0, 120.0, 14.0), ll, 10.5, Font::Regular, t.muted);
            }
            for (i, p) in pts.iter().enumerate() {
                if ui.hover(Rect::new(p.0 - 3.0, a.plot.y, 6.0, a.plot.h)) {
                    ui.canvas.fill_dot(p.0, p.1, 3.0, t.series_strong);
                    ui.tip_here(format!("{}: {}", labels.get(i).cloned().unwrap_or_default(), short(vs[i])));
                }
            }
        }
        "bar" => {
            let labels: Vec<String> = c.get("labels").and_then(Json::as_array).unwrap_or(&[]).iter().map(|x| x.as_str().unwrap_or("").to_string()).collect();
            let counts: Vec<f32> = nums(c.get("counts")).iter().map(|&v| v as f32).collect();
            let series = t.series;
            let strong = t.series_strong;
            let sel = nums(c.get("selected"));
            charts::bar_chart(ui, r.pad(0.0, 0.0, 0.0, 8.0), &counts, &|i| match sel.get(i) { Some(&k) if k > 0.0 => format!("{} ({} sel.)", labels.get(i).cloned().unwrap_or_default(), k), _ => labels.get(i).cloned().unwrap_or_default() }, &|i| match sel.get(i) { Some(&k) if k > 0.0 => strong, Some(_) => series.with_alpha(0.35), None => series });
        }
        "ecdf" => {
            let series = c.get("series").and_then(Json::as_array).unwrap_or(&[]);
            let all: Vec<f64> = series.iter().flat_map(|s| nums(s.get("x"))).collect();
            let a = Axes::new(ui, r, pad(range(&all)), (0.0, 1.0), &s("x"), &tr("Share of rows ≤ x"));
            for (k, sr) in series.iter().enumerate() {
                let xs = nums(sr.get("x"));
                let ps = nums(sr.get("p"));
                let mut pts = Vec::with_capacity(xs.len() * 2);
                let mut prev = 0.0;
                for (&x, &p) in xs.iter().zip(&ps) {
                    pts.push((a.x(x), a.y(prev)));
                    pts.push((a.x(x), a.y(p)));
                    prev = p;
                }
                ui.canvas.polyline(&pts, 1.5, if series.len() == 1 { t.series } else { pal[k % 8] });
            }
            legend(ui, r, &tr("Share of rows ≤ x"), series.iter().map(|s| s.get("name").and_then(Json::as_str).unwrap_or("").to_string()).collect(), &pal);
        }
        "qq" => {
            let q = nums(c.get("theoretical"));
            let o = nums(c.get("ordered"));
            let a = Axes::new(ui, r, pad(range(&q)), pad(range(&o)), &tr("Normal quantiles"), &trf("ordered {}", &[&s("x")]));
            for (&x, &y) in q.iter().zip(&o) {
                ui.canvas.fill_dot(a.x(x), a.y(y), 2.0, t.series.with_alpha(0.8));
            }
            if let Some(fit) = c.get("fit").and_then(Json::as_array) {
                let (slope, ic) = (fit[0].as_f64().unwrap_or(1.0), fit[1].as_f64().unwrap_or(0.0));
                ui.canvas.line(a.x(a.x0), a.y(ic + slope * a.x0).clamp(a.plot.y, a.plot.bottom()), a.x(a.x1), a.y(ic + slope * a.x1).clamp(a.plot.y, a.plot.bottom()), 1.2, t.critical.with_alpha(0.8));
            }
            ui.label_right(Rect::new(a.plot.x, a.plot.y, a.plot.w - 4.0, 14.0), &format!("r = {:.4}", f(c, "r")), 11.0, Font::Medium, t.ink2);
        }
        "missingness" => {
            let names: Vec<String> = c.get("columns").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|x| x.as_str().map(String::from)).collect();
            let cells: Vec<bool> = c.get("missing").and_then(Json::as_array).unwrap_or(&[]).iter().map(|x| x.as_bool().unwrap_or(false)).collect();
            let share = nums(c.get("share"));
            let k = names.len().max(1);
            let rows = cells.len() / k;
            let grid = r.pad(0.0, 40.0, 0.0, 6.0);
            let cw = grid.w / k as f32;
            let rh = grid.h / rows.max(1) as f32;
            ui.canvas.fill_rect(grid, t.wash);
            for i in 0..rows {
                for j in 0..k {
                    if cells[i * k + j] {
                        ui.canvas.fill_rect(Rect::new(grid.x + j as f32 * cw, grid.y + i as f32 * rh, cw.max(1.0), rh.max(1.0)), t.critical.with_alpha(0.8));
                    }
                }
            }
            for (j, n) in names.iter().enumerate() {
                let x = grid.x + j as f32 * cw;
                ui.label_center(Rect::new(x, r.y, cw, 14.0), n, 10.5, Font::Medium, t.ink2);
                ui.label_center(Rect::new(x, r.y + 16.0, cw, 14.0), &format!("{:.1}%", share.get(j).copied().unwrap_or(0.0) * 100.0), 10.5, Font::Mono, t.muted);
            }
        }
        "kde" => {
            let grid = nums(c.get("grid"));
            let series = c.get("series").and_then(Json::as_array).unwrap_or(&[]);
            let curves: Vec<Vec<f64>> = series.iter().map(|s| nums(s.get("density"))).collect();
            let sel = nums(c.get("selected"));
            let max = curves.iter().flatten().chain(&sel).copied().fold(0.0, f64::max);
            let a = Axes::new(ui, r, range(&grid), (0.0, max * 1.08), &trf("{} (bandwidth {})", &[&s("x"), &short(f(c, "bandwidth"))]), &tr("Density"));
            if !sel.is_empty() {
                let poly: Vec<(f32, f32)> = grid.iter().zip(&sel).map(|(&x, &d)| (a.x(x), a.y(d))).collect();
                ui.canvas.fill_under(&poly, a.plot.bottom(), t.series_strong.with_alpha(0.35));
            }
            for (k, cv) in curves.iter().enumerate() {
                let pts: Vec<(f32, f32)> = grid.iter().zip(cv).map(|(&x, &d)| (a.x(x), a.y(d))).collect();
                ui.canvas.polyline(&pts, 1.8, if curves.len() == 1 { t.series } else { pal[k % 8] });
            }
            if ui.hover(a.plot) {
                let x = a.x0 + ((ui.input.mouse.0 - a.plot.x) / a.plot.w) as f64 * (a.x1 - a.x0);
                let i = grid.partition_point(|g| *g < x).min(grid.len().saturating_sub(1));
                ui.canvas.line(ui.input.mouse.0, a.plot.y, ui.input.mouse.0, a.plot.bottom(), 1.0, t.axis);
                ui.tip_here(format!("{}: {}", short(x), curves.first().and_then(|c| c.get(i)).map_or("?".into(), |d| short(*d))));
            }
            legend(ui, r, &tr("Density"), series.iter().map(|s| s.get("name").and_then(Json::as_str).unwrap_or("").to_string()).collect(), &pal);
            plot = Some(Plot::of(&a, &s("x"), None));
        }
        "parallel" => {
            let axes = c.get("axes").and_then(Json::as_array).unwrap_or(&[]);
            let lines = c.get("lines").and_then(Json::as_array).unwrap_or(&[]);
            let colors: Vec<String> = c.get("color").and_then(Json::as_array).unwrap_or(&[]).iter().map(|x| x.as_str().unwrap_or("").to_string()).collect();
            let mut keys = colors.clone();
            keys.sort();
            keys.dedup();
            let sel: Vec<bool> = c.get("sel").and_then(Json::as_array).map(|v| v.iter().map(|b| b.as_bool().unwrap_or(false)).collect()).unwrap_or_default();
            let k = axes.len();
            if k < 2 {
                ui.label(r, &tr("Parallel coordinates need two numeric columns"), 12.0, Font::Regular, t.muted);
                return None;
            }
            let area = r.pad(30.0, 30.0, 34.0, 30.0);
            let ax: Vec<f32> = (0..k).map(|i| area.x + area.w * i as f32 / (k - 1) as f32).collect();
            let yof = |v: f64| area.bottom() - v as f32 * area.h;
            // Unselected first, the selection on top.
            for pass in 0..2 {
                for (li, l) in lines.iter().enumerate() {
                    let on = sel.get(li).copied();
                    if (pass == 1) != (on == Some(true)) {
                        continue;
                    }
                    let v = nums(Some(l));
                    let pts: Vec<(f32, f32)> = v.iter().enumerate().filter(|(_, x)| x.is_finite()).map(|(i, &x)| (ax[i], yof(x))).collect();
                    let col = colors.get(li).and_then(|q| keys.iter().position(|x| x == q)).map_or(t.series, |p| pal[p % 8]);
                    let col = match on {
                        Some(true) => t.series_strong.with_alpha(0.8),
                        Some(false) => col.with_alpha(0.07),
                        None => col.with_alpha(0.22),
                    };
                    ui.canvas.polyline(&pts, 1.0, col);
                }
            }
            let mut pa = Vec::new();
            for (i, a) in axes.iter().enumerate() {
                ui.canvas.line(ax[i], area.y, ax[i], area.bottom(), 1.5, t.axis);
                let name = a.get("name").and_then(Json::as_str).unwrap_or("");
                ui.label_center(Rect::new(ax[i] - 60.0, r.y + 4.0, 120.0, 14.0), name, 11.0, Font::Medium, t.ink2);
                ui.label_center(Rect::new(ax[i] - 50.0, area.y - 16.0, 100.0, 12.0), &short(f(a, "hi")), 10.0, Font::Regular, t.muted);
                ui.label_center(Rect::new(ax[i] - 50.0, area.bottom() + 4.0, 100.0, 12.0), &short(f(a, "lo")), 10.0, Font::Regular, t.muted);
                pa.push((ax[i], name.to_string(), f(a, "lo"), f(a, "hi")));
            }
            legend(ui, Rect::new(r.x, r.bottom() - 16.0, r.w, 20.0), "", keys, &pal);
            plot = Some(Plot { rect: area, x: (0.0, 1.0), y: (0.0, 1.0), xcol: String::new(), ycol: None, axes: pa });
        }
        "sankey" => {
            let stages = c.get("stages").and_then(Json::as_array).unwrap_or(&[]);
            let links = c.get("links").and_then(Json::as_array).unwrap_or(&[]);
            let k = stages.len();
            if k < 2 {
                return None;
            }
            let area = r.pad(20.0, 20.0, 30.0, 10.0);
            let total: f64 = stages[0].get("nodes").and_then(Json::as_array).unwrap_or(&[]).iter().map(|n| f(n, "count")).sum::<f64>().max(1.0);
            let gap = 6.0f32;
            let nw = 14.0f32;
            // Node boxes: (top, height) per stage and node.
            let mut boxes: Vec<Vec<(f32, f32)>> = Vec::new();
            for st in stages {
                let nodes = st.get("nodes").and_then(Json::as_array).unwrap_or(&[]);
                let avail = area.h - gap * (nodes.len().saturating_sub(1)) as f32;
                let mut y = area.y;
                let mut b = Vec::new();
                for n in nodes {
                    let h = (f(n, "count") / total) as f32 * avail;
                    b.push((y, h));
                    y += h + gap;
                }
                boxes.push(b);
            }
            let xs: Vec<f32> = (0..k).map(|i| area.x + (area.w - nw) * i as f32 / (k - 1) as f32).collect();
            let mut out_used: Vec<Vec<f32>> = boxes.iter().map(|b| vec![0.0; b.len()]).collect();
            let mut in_used = out_used.clone();
            for l in links {
                let (s0, a, b, n, sel) = (f(l, "stage") as usize, f(l, "from") as usize, f(l, "to") as usize, f(l, "count"), f(l, "selected"));
                let (Some(&(ya, ha)), Some(&(yb, hb))) = (boxes.get(s0).and_then(|v| v.get(a)), boxes.get(s0 + 1).and_then(|v| v.get(b))) else { continue };
                let na: f64 = stages[s0].get("nodes").and_then(Json::as_array).and_then(|v| v.get(a)).map_or(1.0, |x| f(x, "count")).max(1.0);
                let nb: f64 = stages[s0 + 1].get("nodes").and_then(Json::as_array).and_then(|v| v.get(b)).map_or(1.0, |x| f(x, "count")).max(1.0);
                let (wa, wb) = ((n / na) as f32 * ha, (n / nb) as f32 * hb);
                let (y0, y1) = (ya + out_used[s0][a], yb + in_used[s0 + 1][b]);
                out_used[s0][a] += wa;
                in_used[s0 + 1][b] += wb;
                let (x0, x1) = (xs[s0] + nw, xs[s0 + 1]);
                let band = |ui: &mut Ui, top0: f32, h0: f32, top1: f32, h1: f32, col: Color| {
                    // A smooth band as a strip of triangles.
                    let steps = 10;
                    let at = |i: usize| {
                        let u = i as f32 / steps as f32;
                        let e = u * u * (3.0 - 2.0 * u);
                        let x = x0 + (x1 - x0) * u;
                        ((x, top0 + (top1 - top0) * e), (x, top0 + h0 + (top1 + h1 - top0 - h0) * e))
                    };
                    for i in 0..steps {
                        let ((ax, at0), (_, ab)) = at(i);
                        let ((bx, bt), (_, bb)) = at(i + 1);
                        ui.canvas.fill_triangle([(ax, at0), (bx, bt), (bx, bb)], col);
                        ui.canvas.fill_triangle([(ax, at0), (bx, bb), (ax, ab)], col);
                    }
                };
                let col = pal[a % 8];
                band(ui, y0, wa, y1, wb, col.with_alpha(if sel > 0.0 { 0.15 } else { 0.32 }));
                if sel > 0.0 {
                    band(ui, y0, wa * (sel / n) as f32, y1, wb * (sel / n) as f32, t.series_strong.with_alpha(0.75));
                }
                let mid = Rect::new(x0 + (x1 - x0) * 0.4, (y0 + y1) / 2.0, (x1 - x0) * 0.2, ((wa + wb) / 2.0).max(4.0));
                if ui.hover(mid) {
                    let nm = |st: usize, i: usize| stages[st].get("nodes").and_then(Json::as_array).and_then(|v| v.get(i)).and_then(|x| x.get("name")).and_then(Json::as_str).unwrap_or("").to_string();
                    ui.tip_here(format!("{} → {}: {}", nm(s0, a), nm(s0 + 1, b), short(n)));
                }
            }
            for (si, st) in stages.iter().enumerate() {
                let nodes = st.get("nodes").and_then(Json::as_array).unwrap_or(&[]);
                ui.label_center(Rect::new(xs[si] - 60.0 + nw / 2.0, r.y + 4.0, 120.0, 14.0), st.get("column").and_then(Json::as_str).unwrap_or(""), 11.0, Font::Medium, t.ink2);
                for (ni, n) in nodes.iter().enumerate() {
                    let (y, h) = boxes[si][ni];
                    ui.canvas.fill_rect(Rect::new(xs[si], y, nw, h.max(1.0)), if si == 0 { pal[ni % 8] } else { t.ink2 });
                    if h >= 11.0 {
                        let lr = if si + 1 == k { Rect::new(xs[si] - 126.0, y + h / 2.0 - 7.0, 120.0, 14.0) } else { Rect::new(xs[si] + nw + 4.0, y + h / 2.0 - 7.0, 120.0, 14.0) };
                        let label = format!("{} · {}", n.get("name").and_then(Json::as_str).unwrap_or(""), short(f(n, "count")));
                        if si + 1 == k { ui.label_right(lr, &label, 10.5, Font::Regular, t.ink); } else { ui.label(lr, &label, 10.5, Font::Regular, t.ink); }
                    }
                }
            }
        }
        _ => {}
    }
    plot
}

/// The names of the colours, on the line of the name of the height scale (`beside`).
fn legend(ui: &mut Ui, r: Rect, beside: &str, names: Vec<String>, pal: &[Color; 8]) {
    if names.len() < 2 {
        return;
    }
    let items: Vec<(String, Color)> = names.into_iter().take(12).enumerate().map(|(i, n)| (if n.trim().is_empty() || n == "null" { tr("empty") } else { n }, pal[i % 8])).collect();
    let dx = 56.0 + if beside.is_empty() { 0.0 } else { ui.text_width(beside, 10.5, Font::Medium) + 18.0 };
    // Right to left the name of the scale stands at the right end of the line.
    let x = if ui.state.rtl { r.x + 12.0 } else { r.x + dx };
    let w = if ui.state.rtl { r.w - 12.0 - (dx - 44.0) } else { r.w - dx - 12.0 };
    crate::components::legend(ui, Rect::new(x, r.y - 6.0, w, 20.0), &items);
}

/// Text of a script or file, whole: it scrolls when it is longer than the box.
pub fn code_box(ui: &mut Ui, b: Rect, text: &str) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(b, 8.0, t.inset);
    ui.scroll(modeldive_ui::id("dtk-code-text"), b.inset(8.0), |ui, a| {
        let mut y = a.y + 2.0;
        for line in text.lines() {
            // Code reads from the left in every language.
            y += ui.paragraph(Rect::new(a.x + 4.0, y, a.w - 12.0, 16.0), if line.is_empty() { " " } else { line }, 11.0, Font::Mono, t.ink);
        }
        y - a.y + 8.0
    });
}

/// Words drawn through `tr_dyn` (column types, time-series buckets, reader messages).
pub const DYNAMIC: [&str; 11] = [crate::lang::mark("integer"), crate::lang::mark("float"), crate::lang::mark("text"), crate::lang::mark("boolean"), crate::lang::mark("datetime"), crate::lang::mark("day"), crate::lang::mark("week"), crate::lang::mark("month"), crate::lang::mark("year"), crate::lang::mark("raw"), crate::lang::mark("reading")];
