//! The picture of a dataset. A table is drawn whole: every column is an upright shape as wide as
//! it holds many rows at that height, and every row is a line that passes through all of them,
//! coloured by its label. Texts and conversations are drawn as a field of strips, one for each
//! row, as long as the row is and coloured by who speaks. The row that is read stands out.

use modeldive_core::datasets::stats::{self, ChatShape, ColumnInfo, ColumnType};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::Path;
use modeldive_ui::{Cursor, Font, Ui};

use super::build_parts::clock;
use crate::lang::{digits, tr};

/// Bins along a column's height.
const BINS: usize = 28;
/// The most rows drawn as lines or strips: more would be one flat colour.
const MOST: usize = 420;

/// One column, worked out once when the data opens.
pub struct Shape {
    pub name: String,
    /// How many rows lie at each height, the fullest being 1.
    bins: Vec<f32>,
    /// The words at the foot and the head of the shape.
    low: String,
    high: String,
    /// The few values it takes, and the share of the rows each has; empty for numbers.
    pub words: Vec<(String, f32)>,
    /// Every row's height, 0 to 1; not a number where the cell is empty.
    at: Vec<f32>,
    pub missing: f32,
    /// What the column's card shows, in the form Data prep's cards read.
    pub card: Json,
}

/// Everything the picture needs.
pub struct Shapes {
    pub columns: Vec<Shape>,
    /// Each row as pieces: who speaks and how many characters.
    strips: Vec<Vec<(u8, usize)>>,
    /// Which class each row belongs to.
    class: Vec<u8>,
    pub classes: Vec<String>,
}

fn number(v: f64) -> String {
    let s = super::datatk_draw::short((v * 1000.0).round() / 1000.0);
    match s.split_once('.') {
        Some((whole, part)) if part.bytes().all(|b| b.is_ascii_digit()) => {
            let part = part.trim_end_matches('0');
            if part.is_empty() { whole.to_string() } else { format!("{whole}.{part}") }
        }
        _ => s,
    }
}

fn text_of(v: &Json) -> Option<String> {
    match v {
        Json::Null => None,
        Json::Str(s) if s.trim().is_empty() => None,
        Json::Str(s) => Some(s.clone()),
        other => Some(other.to_compact()),
    }
}

pub fn shapes(rows: &[Json], schema: &[ColumnInfo], chat: &ChatShape, labels: &[String]) -> Shapes {
    let columns = schema.iter().map(|c| column(rows, c)).collect::<Vec<_>>();
    // The classes, the commonest first: the first seven have a colour of their own.
    let label = labels.first();
    let classes: Vec<String> = label.map(|l| stats::class_balance(rows, l).into_iter().take(7).map(|b| b.0).collect()).unwrap_or_default();
    let class = rows
        .iter()
        .map(|r| label.and_then(|l| r.get(l)).and_then(text_of).and_then(|s| classes.iter().position(|c| *c == s)).map_or(7, |k| k as u8))
        .collect();
    let strips = rows.iter().take(MOST).map(|r| strip(r, chat)).collect();
    Shapes { columns, strips, class, classes }
}

fn strip(row: &Json, chat: &ChatShape) -> Vec<(u8, usize)> {
    let long = |v: &Json| text_of(v).map_or(0, |s| s.chars().count());
    if !chat.kind.is_empty() {
        let v = row.get(&chat.column).unwrap_or(&Json::Null);
        if stats::is_messages(v) {
            return v
                .as_array()
                .unwrap_or(&[])
                .iter()
                .map(|m| {
                    let who = match stats::message_role(m) {
                        Some("system") => 2,
                        Some("user" | "human" | "prompter") => 0,
                        _ => 1,
                    };
                    (who, stats::message_text(m).chars().count())
                })
                .collect();
        }
        return vec![(0, long(v)), (1, row.get(&chat.response_column).map_or(0, long))];
    }
    row.as_object().unwrap_or(&[]).iter().enumerate().map(|(k, (_, v))| ((k % 6) as u8, long(v))).collect()
}

fn column(rows: &[Json], c: &ColumnInfo) -> Shape {
    let missing = c.null_percent();
    let cell = |r: &Json| r.get(&c.name).and_then(text_of);
    let mut card = obj! { "name" => c.name.as_str(), "type" => c.kind.name(), "missing_percent" => missing as f64, "unique" => c.distinct };
    let v: Vec<f64> = rows.iter().map(|r| r.get(&c.name).filter(|v| matches!(v, Json::Int(_) | Json::Float(_))).and_then(Json::as_f64).unwrap_or(f64::NAN)).collect();
    // A column of numbers with a few words among them still stands by its numbers.
    let mostly = c.kind == ColumnType::Mixed && v.iter().filter(|x| x.is_finite()).count() * 2 > v.len();
    if matches!(c.kind, ColumnType::Int | ColumnType::Float) || mostly {
        let n = stats::numeric(v.iter().copied());
        let wide = (n.max - n.min).max(1e-12);
        let at: Vec<f32> = v.iter().map(|x| if n.max > n.min { ((x - n.min) / wide) as f32 } else if x.is_finite() { 0.5 } else { f32::NAN }).collect();
        let mut sorted: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
        sorted.sort_by(f64::total_cmp);
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN);
        let counts = Json::Array(n.histogram.iter().map(|x| Json::from(*x as f64)).collect());
        card.insert("numeric", obj! { "min" => n.min, "max" => n.max, "mean" => n.mean, "std" => n.std, "median" => median, "histogram" => obj! { "counts" => counts } });
        return Shape { name: c.name.clone(), bins: bins(&at), low: number(n.min), high: number(n.max), words: Vec::new(), at, missing, card };
    }
    // A few different values stand one over another; many are placed by how long they are.
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let values: Vec<Option<String>> = rows.iter().map(cell).collect();
    for v in values.iter().flatten() {
        if counts.len() > 4000 {
            break;
        }
        *counts.entry(v.clone()).or_default() += 1;
    }
    let mut top: Vec<(String, usize)> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let brief = |s: &str| super::depth_parts::short(s, 40);
    card.insert("top", Json::Array(top.iter().take(6).map(|(s, n)| obj! { "value" => brief(s), "count" => *n }).collect()));
    let all = values.iter().flatten().count().max(1) as f32;
    if top.len() <= 12 {
        let n = top.len().max(1) as f32;
        let at: Vec<f32> = values.iter().map(|v| v.as_ref().and_then(|v| top.iter().position(|t| t.0 == *v)).map_or(f32::NAN, |k| 1.0 - (k as f32 + 0.5) / n)).collect();
        let words = top.iter().map(|(s, k)| (brief(s), *k as f32 / all)).collect();
        return Shape { name: c.name.clone(), bins: Vec::new(), low: String::new(), high: String::new(), words, at, missing, card };
    }
    let long: Vec<f32> = values.iter().map(|v| v.as_ref().map_or(f32::NAN, |s| s.chars().count() as f32)).collect();
    let (lo, hi) = long.iter().filter(|x| x.is_finite()).fold((f32::MAX, 0.0f32), |a, &x| (a.0.min(x), a.1.max(x)));
    let at: Vec<f32> = long.iter().map(|x| if hi > lo { (x - lo) / (hi - lo) } else { x * 0.0 + 0.5 }).collect();
    // Nearly every text different: how long they are says more than the commonest ones.
    if hi > lo && top.first().is_some_and(|t| t.1 * 20 <= values.len()) {
        let counts = Json::Array(bins(&at).iter().map(|x| Json::from(*x as f64)).collect());
        card.insert("lengths", obj! { "min" => lo as f64, "max" => hi as f64, "counts" => counts });
    }
    Shape { name: c.name.clone(), bins: bins(&at), low: format!("{}", lo as i64), high: format!("{}", hi as i64), words: Vec::new(), at, missing, card }
}

fn bins(at: &[f32]) -> Vec<f32> {
    let mut b = vec![0.0f32; BINS];
    for x in at.iter().filter(|x| x.is_finite()) {
        b[((x * BINS as f32) as usize).min(BINS - 1)] += 1.0;
    }
    let most = b.iter().copied().fold(1.0f32, f32::max);
    b.iter_mut().for_each(|x| *x /= most);
    b
}

/// What the picture is told each time it is drawn.
pub struct Look<'a> {
    /// The rows that pass the filter, in order.
    pub matches: &'a [usize],
    pub selected: Option<usize>,
    /// The row that is read.
    pub row: Option<&'a Json>,
    /// How far the lines have been drawn in, 0 to 1.
    pub grown: f32,
}

/// Whether the rows are better drawn as lines through the columns than as strips.
pub fn is_table(s: &Shapes, chat: &ChatShape) -> bool {
    chat.kind.is_empty() && s.columns.len() >= 2
}

fn tint(ui: &Ui, class: u8) -> Color {
    if class < 7 { ui.theme.palette[class as usize] } else { ui.theme.muted }
}

/// Every nth of the rows, so that no more than `MOST` are drawn; the one read is always there.
fn drawn(look: &Look) -> Vec<usize> {
    let step = look.matches.len().div_ceil(MOST).max(1);
    look.matches.iter().copied().step_by(step).collect()
}

/// The table: columns as shapes, rows as lines. Returns the row that was clicked.
pub fn table(ui: &mut Ui, r: Rect, s: &Shapes, label: Option<&str>, look: &Look) -> Option<usize> {
    let t = ui.theme.clone();
    let time = clock(ui);
    let rtl = ui.state.rtl;
    // As many columns as have room; the label is always the last of them.
    let fit = ((r.w / 128.0) as usize).clamp(2, s.columns.len());
    let mut which: Vec<usize> = (0..s.columns.len()).filter(|&k| Some(s.columns[k].name.as_str()) != label).take(if label.is_some() { fit - 1 } else { fit }).collect();
    which.extend(s.columns.iter().position(|c| Some(c.name.as_str()) == label));
    let slot = r.w / which.len() as f32;
    let (top, foot) = (r.y + 34.0, r.bottom() - 26.0);
    let high = (foot - top).max(20.0);
    let x_of = |k: usize| { let u = (k as f32 + 0.5) * slot; if rtl { r.right() - u } else { r.x + u } };
    let y_of = |v: f32| foot - v * high;
    let line_of = |row: usize| -> Vec<(f32, f32)> { which.iter().enumerate().filter_map(|(k, &c)| s.columns[c].at.get(row).filter(|v| v.is_finite()).map(|v| (x_of(k), y_of(*v)))).collect() };

    // The shapes behind.
    let half = (slot * 0.26).min(46.0);
    for (k, &c) in which.iter().enumerate() {
        let col = &s.columns[c];
        let x = x_of(k);
        let ground = t.palette[c % t.palette.len()].with_alpha(if t.dark { 0.26 } else { 0.17 });
        for b in 0..col.bins.len().saturating_sub(1) {
            // The outline runs smoothly from bin to bin.
            let (y0, y1) = (y_of((b as f32 + 0.5) / BINS as f32), y_of((b as f32 + 1.5) / BINS as f32));
            let (w0, w1) = (2.0 + col.bins[b] * half, 2.0 + col.bins[b + 1] * half);
            ui.canvas.fill_triangle([(x - w0, y0), (x + w0, y0), (x + w1, y1)], ground);
            ui.canvas.fill_triangle([(x - w0, y0), (x + w1, y1), (x - w1, y1)], ground);
        }
        ui.canvas.line(x, top, x, foot, 1.0, t.axis.with_alpha(0.7));
    }

    // The rows. Those the filter leaves out are not drawn; the grown part is.
    let rows = drawn(look);
    let mouse = ui.input.mouse;
    let inside = ui.hover(r);
    let mut near: Option<(f32, usize)> = None;
    let thin = if rows.len() > 150 { 1.0 } else { 1.4 };
    let faint = (26.0 / (rows.len() as f32).sqrt().max(1.0)).clamp(0.16, 0.7) * 0.34 + 0.08;
    for &i in &rows {
        let pts = line_of(i);
        if pts.len() < 2 {
            continue;
        }
        if inside {
            for w in pts.windows(2) {
                let (a, b) = if w[0].0 <= w[1].0 { (w[0], w[1]) } else { (w[1], w[0]) };
                if mouse.0 >= a.0 && mouse.0 <= b.0 {
                    let y = a.1 + (b.1 - a.1) * (mouse.0 - a.0) / (b.0 - a.0).max(0.1);
                    let d = (y - mouse.1).abs();
                    if d < 9.0 && near.is_none_or(|n| d < n.0) {
                        near = Some((d, i));
                    }
                }
            }
        }
        let c = tint(ui, s.class.get(i).copied().unwrap_or(7)).with_alpha(faint);
        if look.grown < 1.0 {
            let part = Path::new(pts).part(0.0, look.grown);
            ui.canvas.polyline(&part, thin, c);
        } else {
            ui.canvas.polyline(&pts, thin, c);
        }
    }

    // The few values a column takes stand over the lines, as large as they are common.
    for (k, &c) in which.iter().enumerate() {
        let col = &s.columns[c];
        let x = x_of(k);
        let n = col.words.len() as f32;
        for (j, (word, share)) in col.words.iter().enumerate() {
            let y = y_of(1.0 - (j as f32 + 0.5) / n);
            let radius = 5.0 + 17.0 * share.sqrt();
            let color = if Some(col.name.as_str()) == label && j < 7 { t.palette[j] } else { t.palette[c % t.palette.len()] };
            ui.canvas.fill_circle(x, y, radius, t.surface);
            ui.canvas.fill_circle(x, y, radius, color.with_alpha(0.85));
            if high / n >= 2.0 * radius + 4.0 {
                let w = slot - 14.0;
                ui.label_center(Rect::new(x - w / 2.0, y + radius + 1.0, w, 15.0), word, 11.5, Font::Medium, t.ink);
            }
            ui.tooltip(Rect::new(x - radius, y - radius, radius * 2.0, radius * 2.0), format!("{word} · {}", super::depth_parts::pct(*share as f64)));
        }
        let head = Rect::new(x - slot / 2.0 + 4.0, r.y, slot - 8.0, 17.0);
        ui.label_center(head, &col.name, 12.5, Font::Bold, t.ink);
        ui.tooltip(head, col.name.clone());
        if !col.high.is_empty() {
            ui.label_center(Rect::new(head.x, r.y + 17.0, head.w, 14.0), &digits(&col.high), 11.0, Font::Mono, t.muted);
            ui.label_center(Rect::new(head.x, foot + 3.0, head.w, 14.0), &digits(&col.low), 11.0, Font::Mono, t.muted);
        }
        if col.missing > 0.0 {
            let say = format!("{} {}", tr("Empty"), super::depth_parts::pct(col.missing as f64 / 100.0));
            let w = ui.text_width(&say, 10.5, Font::Medium) + 12.0;
            let b = Rect::new(x - w / 2.0, foot + 16.0, w, 15.0);
            ui.canvas.fill_round_rect(b, 7.5, t.surface.mix(t.warning, if t.dark { 0.35 } else { 0.2 }));
            ui.label_center(b, &say, 10.5, Font::Medium, t.ink);
        }
    }

    // The row pointed at, and the row that is read with its values written where it passes.
    let mut hit = None;
    if let Some((_, i)) = near {
        ui.set_cursor(Cursor::Hand);
        let pts = line_of(i);
        ui.canvas.polyline(&pts, 2.4, tint(ui, s.class.get(i).copied().unwrap_or(7)));
        if ui.clicked(r) {
            hit = Some(i);
        }
    }
    if let (Some(i), Some(row)) = (look.selected, look.row) {
        let pts = line_of(i);
        if pts.len() >= 2 && look.grown >= 1.0 {
            ui.canvas.polyline(&pts, 5.0, t.surface);
            ui.canvas.polyline(&pts, 2.8, t.ink);
            let path = Path::new(pts);
            let (x, y) = path.at((time * 0.22).fract());
            ui.canvas.fill_circle(x, y, 5.0, t.series);
        }
        for (k, &c) in which.iter().enumerate() {
            let col = &s.columns[c];
            let Some(v) = col.at.get(i).filter(|v| v.is_finite()) else { continue };
            let (x, y) = (x_of(k), y_of(*v));
            ui.canvas.fill_circle(x, y, 5.5, t.ink);
            ui.canvas.fill_circle(x, y, 3.0, t.surface);
            if !col.words.is_empty() {
                continue;
            }
            let Some(say) = row.get(&col.name).and_then(text_of) else { continue };
            let shown = super::depth_parts::short(&say, 22);
            let w = (ui.text_width(&shown, 12.0, Font::Bold) + 16.0).min(slot - 14.0);
            let b = Rect::new(if rtl { x - 12.0 - w } else { x + 12.0 }, (y - 11.0).clamp(top - 8.0, foot - 14.0), w, 22.0);
            ui.canvas.fill_round_rect(b, 11.0, t.ink);
            ui.label_center(b, &shown, 12.0, Font::Bold, t.page);
            ui.tooltip(b, say);
        }
    }
    hit
}

/// How many rows each class has, as piles: one dot for a row, or for several where there are
/// many. Returns the height used.
pub fn piles(ui: &mut Ui, r: Rect, classes: &[(String, usize)]) -> f32 {
    let t = ui.theme.clone();
    let most = classes.iter().map(|c| c.1).max().unwrap_or(1).max(1);
    let total: usize = classes.iter().map(|c| c.1).sum::<usize>().max(1);
    let slot = (r.w / classes.len().max(1) as f32).min(230.0);
    let (room, high) = (slot - 22.0, r.h - 48.0);
    // The largest dot with which the tallest pile still fits; then several rows to a dot.
    let mut each = 1;
    let (step, across) = loop {
        let n = most.div_ceil(each);
        let step: Option<f32> = (3..=40).rev().map(|k| k as f32).find(|s| n.div_ceil((room / s).floor().max(1.0) as usize) as f32 * s <= high);
        match step {
            Some(s) if s >= 5.0 || each >= 1_000_000 => break (s, (room / s).floor().max(1.0) as usize),
            None if each >= 1_000_000 => break (3.0, (room / 3.0).floor().max(1.0) as usize),
            _ => each *= if each.to_string().starts_with('2') { 5 } else { 2 },
        }
    };
    // No higher than the tallest pile is.
    let high = (most.div_ceil(each).div_ceil(across) as f32 * step + 6.0).min(high);
    for (k, (name, n)) in classes.iter().enumerate() {
        let b = ui.at(r, k as f32 * slot, slot, r.y, r.h);
        let color = if k < 7 { t.palette[k] } else { t.muted };
        let foot = b.y + high;
        for d in 0..n.div_ceil(each) {
            let p = ui.at(b, 8.0 + (d % across) as f32 * step, step, foot - (d / across + 1) as f32 * step, step);
            ui.canvas.fill_circle(p.x + step / 2.0, p.y + step / 2.0, step * 0.42, color.with_alpha(0.85));
        }
        ui.canvas.fill_rect(ui.at(b, 4.0, slot - 14.0, foot + 2.0, 1.5), t.axis);
        ui.label(ui.at(b, 8.0, slot - 18.0, foot + 7.0, 18.0), name, 13.0, Font::Bold, t.ink);
        // A narrow pile says only how many; its share is there on hover.
        let many = crate::util::thousands(*n as u64);
        let whole = format!("{many} · {}", super::depth_parts::pct(*n as f64 / total as f64));
        let fits = ui.text_width(&whole, 11.5, Font::Regular) <= slot - 18.0;
        ui.label(ui.at(b, 8.0, slot - 18.0, foot + 26.0, 16.0), if fits { &whole } else { &many }, 11.5, Font::Regular, t.ink2);
        ui.tooltip(b, format!("{name}\n{whole}"));
    }
    if each > 1 {
        let say = format!("● = {}", crate::lang::trf("{} rows", &[&crate::util::thousands(each as u64)]));
        ui.label_right(ui.at(r, r.w - 160.0, 160.0, r.y, 16.0), &say, 11.5, Font::Regular, t.muted);
    }
    high + 48.0
}

/// What is wrong with the rows, one by one, found once when the data opens.
pub struct Flaws {
    /// Rows that repeat an earlier one exactly.
    pub twice: Vec<bool>,
    /// The columns whose cell is empty, for each row.
    pub gaps: Vec<Vec<u16>>,
    /// The columns that hold the same value everywhere.
    pub flat: Vec<u16>,
}

/// The colours a repeated row and an empty cell are lit in.
pub fn flaw_colors(ui: &Ui) -> (Color, Color) {
    (ui.theme.palette[4], ui.theme.palette[1])
}

/// Several rows to a strip where there are more rows than strips: how many.
fn rows_to_a_strip(rows: usize, most: usize) -> usize {
    rows.div_ceil(most.max(1)).max(1)
}

/// Every row as a strip of its cells: a repeated row and an empty cell are lit. A strip that
/// stands for several rows is lit when one of them is. Returns the row that was clicked.
pub fn flaws(ui: &mut Ui, r: Rect, columns: usize, f: &Flaws) -> Option<usize> {
    const LOW: f32 = 7.0;
    let t = ui.theme.clone();
    let time = clock(ui);
    let rows = f.twice.len();
    if rows == 0 || columns == 0 || r.h < LOW || r.w < 20.0 {
        return None;
    }
    let widest = ((r.w / 90.0) as usize).clamp(1, 8);
    let each = rows_to_a_strip(rows, (r.h / LOW) as usize * widest);
    let strips = rows.div_ceil(each);
    let across = (1..=widest).find(|k| r.h / strips.div_ceil(*k) as f32 >= 9.0).unwrap_or(widest);
    let down = strips.div_ceil(across);
    let step = (r.h / down as f32).min(24.0);
    let w = (r.w - 14.0 * (across - 1) as f32) / across as f32;
    let cell = w / columns as f32;
    let (again, gap) = flaw_colors(ui);
    // A light goes down the strips, as if they were being read.
    let light = (time * 0.12).fract() * 1.2 * strips as f32;
    let mut hit = None;
    for n in 0..strips {
        let b = ui.at(r, (n / down) as f32 * (w + 14.0), w, r.y + (n % down) as f32 * step, step);
        let of = n * each..((n + 1) * each).min(rows);
        let twice = of.clone().find(|&i| f.twice[i]);
        let holed = of.clone().find(|&i| !f.gaps[i].is_empty());
        let near = (1.0 - (light - n as f32).abs() / (strips as f32 * 0.05).max(2.0)).max(0.0);
        let over = ui.hover(b);
        let h = (step - 2.0).clamp(3.0, 18.0);
        let y = b.y + (step - h) / 2.0;
        let base = if twice.is_some() { again.with_alpha(0.8 + 0.2 * near) } else { t.series.with_alpha(if over { 0.5 } else { 0.18 + 0.25 * near }) };
        if cell >= 5.0 {
            for c in 0..columns {
                let flat = twice.is_none() && f.flat.contains(&(c as u16));
                ui.canvas.fill_round_rect(ui.at(b, c as f32 * cell, cell - 1.5, y, h), 2.0, if flat { t.muted.with_alpha(0.55) } else { base });
            }
        } else {
            ui.canvas.fill_round_rect(ui.at(b, 0.0, w, y, h), 2.0, base);
        }
        for i in of.clone() {
            for &c in &f.gaps[i] {
                let x = c as f32 * cell;
                let cw = (cell - 1.5).max(3.0);
                ui.canvas.fill_round_rect(ui.at(b, x.min(w - cw), cw, y - 0.5, h + 1.0), 2.0, gap);
            }
        }
        if over {
            ui.set_cursor(Cursor::Hand);
            let i = twice.or(holed).unwrap_or(of.start);
            ui.tooltip(b, crate::lang::trf("Row {}", &[&(i + 1)]));
            if ui.clicked(b) {
                hit = Some(i);
            }
        }
    }
    if each > 1 {
        let say = format!("▬ = {}", crate::lang::trf("{} rows", &[&crate::util::thousands(each as u64)]));
        ui.label_right(ui.at(r, r.w - 160.0, 160.0, r.bottom() + 2.0, 14.0), &say, 11.0, Font::Regular, t.muted);
    }
    hit
}

/// Texts and conversations: a field of strips, each as long as its row. Returns the one clicked.
pub fn field(ui: &mut Ui, r: Rect, s: &Shapes, look: &Look) -> Option<usize> {
    let t = ui.theme.clone();
    let time = clock(ui);
    let rows: Vec<usize> = look.matches.iter().copied().filter(|&i| i < s.strips.len()).collect();
    if rows.is_empty() {
        return None;
    }
    // Strips as thick as lets every row be seen, in as many columns as that takes.
    let across = (1..=8usize).find(|&k| r.h / rows.len().div_ceil(k) as f32 >= if k < 8 { 9.0 } else { 0.0 }).unwrap_or(8);
    let down = rows.len().div_ceil(across);
    let step = (r.h / down as f32).min(26.0);
    let w = (r.w - 14.0 * (across - 1) as f32) / across as f32;
    let len = |i: usize| s.strips[i].iter().map(|p| p.1).sum::<usize>() as f32;
    let mut lens: Vec<f32> = rows.iter().map(|&i| len(i)).collect();
    lens.sort_by(f32::total_cmp);
    // A few very long rows do not press all others flat: they end at the edge.
    let most = lens[(lens.len() - 1) * 95 / 100].max(1.0);
    let mut hit = None;
    for (n, &i) in rows.iter().enumerate() {
        let b = ui.at(r, (n / down) as f32 * (w + 14.0), w, r.y + (n % down) as f32 * step, step);
        let on = look.selected == Some(i);
        let over = ui.hover(b);
        if over {
            ui.set_cursor(Cursor::Hand);
            ui.tooltip(b, crate::lang::trf("Row {}", &[&(i + 1)]));
        }
        if ui.clicked(b) {
            hit = Some(i);
        }
        let grown = (look.grown * 1.6 - 0.6 * n as f32 / rows.len() as f32).clamp(0.0, 1.0);
        let thick = (step - 2.0).clamp(1.5, 18.0);
        let mut x = 0.0;
        for (who, chars) in &s.strips[i] {
            let pw = (*chars as f32 / most * w * grown).min(w - x);
            if pw <= 0.3 {
                continue;
            }
            let c = [t.series, t.palette[2], t.muted, t.palette[3], t.palette[4], t.palette[1]][*who as usize % 6];
            ui.canvas.fill_round_rect(ui.at(b, x, (pw - 1.0).max(1.0), b.y + (step - thick) / 2.0, thick), (thick / 2.0).min(4.0), c.with_alpha(if on || over { 1.0 } else { 0.55 }));
            x += pw;
        }
        if on {
            ui.canvas.stroke_round_rect(ui.at(b, -3.0, (x + 6.0).max(12.0), b.y - 1.0, step + 2.0), 5.0, 1.8, t.ink);
            let u = (time * 0.3).fract();
            let p = ui.at(b, (x * u).max(0.0), 1.0, b.y + step / 2.0, 1.0);
            ui.canvas.fill_circle(p.x, p.y, 3.5, t.surface);
        }
    }
    hit
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<Json> {
        (0..40).map(|i| obj! { "size" => i as f64, "kind" => if i % 4 == 0 { "tall" } else { "short" }, "note" => "x".repeat(i + 1) }).collect()
    }

    #[test]
    fn every_row_has_a_height_in_every_column() {
        let mut rows = rows();
        rows.push(obj! { "size" => Json::Null, "kind" => "short", "note" => "" });
        let schema = stats::schema(&rows);
        let s = shapes(&rows, &schema, &ChatShape::default(), &["kind".to_string()]);
        let col = |n: &str| s.columns.iter().find(|c| c.name == n).unwrap();
        assert_eq!((col("size").at[0], col("size").at[39]), (0.0, 1.0));
        assert!(col("size").at[40].is_nan() && col("note").at[40].is_nan(), "an empty cell has no place");
        assert_eq!(col("kind").words.len(), 2);
        assert_eq!(col("kind").words[0].0, "short");
        assert_eq!((col("note").at[0], col("note").at[39]), (0.0, 1.0), "a long text stands by its length");
        assert_eq!(s.classes, ["short", "tall"]);
        assert_eq!((s.class[0], s.class[1]), (1, 0));
    }

    #[test]
    fn many_rows_share_a_strip() {
        assert_eq!(rows_to_a_strip(83, 200), 1);
        assert_eq!(rows_to_a_strip(20_000, 400), 50);
        assert_eq!(rows_to_a_strip(0, 0), 1);
    }

    #[test]
    fn no_more_lines_are_drawn_than_can_be_seen() {
        let all: Vec<usize> = (0..10_000).collect();
        let look = Look { matches: &all, selected: None, row: None, grown: 1.0 };
        assert!(drawn(&look).len() <= MOST);
    }
}
