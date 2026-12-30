//! The pictures of Convert, one for each tab: numbers snapping onto fewer levels while the file
//! shrinks, two models guessing over the same words, tensors standing at different heights, a
//! number laid out bit by bit, two sets of weights becoming one, and the two thin matrices of an
//! adapter. Each fills the page; the choices are cards over it and the form is a band under it.

use super::*;
use crate::components::stagecraft;
use crate::views::build_parts::{clock, curve, link, slab};
use modeldive_ui::a11y::Role;
use modeldive_ui::motion::{hash01, phase, Ease};

/// The parts of a tab: the choices, the picture, and the two halves of the form.
pub(super) struct Parts {
    pub cards: Rect,
    pub stage: Rect,
    pub first: Rect,
    pub second: Rect,
}

/// Cut a tab into its parts. In a narrow place the two halves of the form stand one over the
/// other, so `band` is then needed twice.
pub(super) fn parts(ui: &Ui, r: Rect, cards: f32, band: f32) -> Parts {
    let narrow = r.w < 700.0;
    let all = if narrow { 2.0 * band + 8.0 } else { band };
    let cards_r = Rect::new(r.x, r.y, r.w, cards);
    let top = r.y + if cards > 0.0 { cards + 10.0 } else { 0.0 };
    let stage = Rect::new(r.x, top, r.w, (r.bottom() - top - all - 10.0).max(180.0));
    let y = stage.bottom() + 10.0;
    let half = if narrow { r.w } else { (r.w - 12.0) / 2.0 };
    let first = ui.at(r, 0.0, half, y, band);
    let second = if narrow { ui.at(r, 0.0, half, y + band + 8.0, band) } else { ui.at(r, half + 12.0, half, y, band) };
    Parts { cards: cards_r, stage, first, second }
}

/// The least height a tab needs before it scrolls.
pub(super) fn least(w: f32, cards: f32, band: f32) -> f32 {
    cards + 20.0 + 260.0 + if w < 700.0 { 2.0 * band + 8.0 } else { band }
}

/// A choice with a small picture of its own: a wave drawn in as many steps as it has bits.
pub(super) fn step_card(ui: &mut Ui, b: Rect, label: &str, bits: f32, on: bool, tint: Color, tip: &str) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(b);
    ui.canvas.fill_round_rect(b, 10.0, if on { t.surface.mix(tint, 0.16) } else { t.surface });
    ui.canvas.stroke_round_rect(b, 10.0, if on { 1.6 } else { 1.0 }, if on { tint } else { t.border.with_alpha(if hover { 1.0 } else { 0.6 }) });
    let time = if on || hover { clock(ui) } else { 0.6 };
    let s = ui.at(b, 9.0, 30.0, b.y + 9.0, b.h - 18.0);
    let steps = bits.round().max(1.0);
    let pts: Vec<(f32, f32)> = (0..=30)
        .map(|i| {
            let u = i as f32 / 30.0;
            let v = 0.5 + 0.5 * (u * 6.4 + time * 1.6).sin();
            let v = if bits >= 12.0 { v } else { (v * steps).round() / steps };
            (s.x + u * s.w, s.bottom() - v * s.h)
        })
        .collect();
    ui.canvas.polyline(&pts, 1.7, tint);
    ui.label(ui.at(b, 46.0, b.w - 52.0, b.y, b.h), label, 12.5, Font::Medium, if on { t.ink } else { t.ink2 });
    if hover {
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(b, tip.to_string());
    }
    ui.clicked(b) | ui.a11y_control(Role::Button, b, label, on)
}

pub(super) fn step_card_width(ui: &mut Ui, label: &str) -> f32 {
    ui.text_width(label, 12.5, Font::Medium) + 60.0
}

/// What the quantising picture is told.
pub(super) struct Snap {
    /// How many different values are left; none for a plain cast.
    pub levels: Option<usize>,
    /// The levels crowd around zero (floating-point formats).
    pub crowded: bool,
    /// The new size as a share of the old one.
    pub ratio: f32,
    /// What stands under the two files: a name and a size each.
    pub from: (String, String),
    pub to: (String, String),
}

/// The level nearest to `v` (−1 to 1).
fn snapped(v: f32, levels: usize, crowded: bool) -> f32 {
    let half = (levels.max(2) - 1) as f32 / 2.0;
    if crowded {
        let u = v.abs().powf(1.0 / 1.7);
        return v.signum() * ((u * half).round() / half).powf(1.7);
    }
    ((v * half + half).round() - half) / half
}

/// One made-up weight: most lie near zero, a few far from it, as in a real model.
fn weight(i: u32) -> f32 {
    let s = hash01(i, 1) + hash01(i, 2) + hash01(i, 3) + hash01(i, 4) - 2.0;
    (s * 0.82).clamp(-0.98, 0.98)
}

/// Numbers snapping onto the levels that are left, and the file shrinking beside them.
pub(super) fn snap_picture(ui: &mut Ui, r: Rect, p: &Snap, accent: Color, good: Color) {
    let t = ui.theme.clone();
    let rtl = ui.state.rtl;
    let time = clock(ui);
    let files_w = (r.w * 0.36).clamp(170.0, 380.0);
    let plot = ui.at(r, 14.0, (r.w - files_w - 34.0).max(120.0), r.y, r.h);
    let mid = plot.y + plot.h / 2.0;
    let tall = plot.h * 0.48;
    let y_of = |v: f32| mid - v * tall;

    // The levels, where they are far enough apart to be seen as lines.
    if let Some(n) = p.levels.filter(|&n| n <= 64) {
        for k in 0..n {
            let half = (n - 1) as f32 / 2.0;
            let mut v = (k as f32 - half) / half;
            if p.crowded {
                v = v.signum() * v.abs().powf(1.7);
            }
            ui.canvas.line(plot.x, y_of(v), plot.right(), y_of(v), 1.0, accent.with_alpha(if n > 20 { 0.13 } else { 0.24 }));
        }
    }
    ui.canvas.line(plot.x, mid, plot.right(), mid, 1.0, t.axis.with_alpha(0.6));

    // The front runs across, everything behind it has snapped; then all go back and it starts again.
    let lap = time.rem_euclid(7.0);
    let front = if p.levels.is_some() { phase(lap, 0.0, 2.8, Ease::InOutCubic) * 1.12 } else { 0.0 };
    let back = phase(lap, 5.8, 1.0, Ease::InOutCubic);
    let n = (plot.w / 6.5) as u32;
    for i in 0..n {
        let u = (i as f32 + 0.5) / n as f32;
        let x = if rtl { plot.right() - u * plot.w } else { plot.x + u * plot.w };
        let v = weight(i);
        let to = p.levels.map_or(v, |l| snapped(v, l, p.crowded));
        let done = ((front - u) * 14.0).clamp(0.0, 1.0) * (1.0 - back);
        let y = y_of(v) + (y_of(to) - y_of(v)) * done;
        if done > 0.02 && (y_of(v) - y).abs() > 1.5 {
            // What the number lost: the way from where it was.
            ui.canvas.line(x, y_of(v), x, y, 1.2, t.palette[1].with_alpha(0.55 * done));
        }
        ui.canvas.fill_circle(x, y, 2.5 + 0.7 * done, t.muted.mix(accent, 0.25 + 0.75 * done));
    }
    if front > 0.0 && front < 1.1 && back == 0.0 {
        let u = front.min(1.0);
        let x = if rtl { plot.right() - u * plot.w } else { plot.x + u * plot.w };
        ui.canvas.fill_rect(Rect::new(x - 9.0, plot.y, 18.0, plot.h), accent.with_alpha(0.07));
        ui.canvas.line(x, plot.y, x, plot.bottom(), 1.6, accent.with_alpha(0.7));
    }

    // The two files, as high as they are large.
    let f = ui.at(r, r.w - files_w, files_w, r.y, r.h);
    let base = f.bottom() - 42.0;
    let high = (base - f.y - 26.0).max(40.0);
    let w = (f.w * 0.24).clamp(34.0, 78.0);
    let ratio = p.ratio.clamp(0.02, 1.3);
    let unit = high / ratio.max(1.0);
    let (ax, bx) = (f.w * 0.12, f.w * 0.62);
    let a = ui.at(f, ax, w, base - unit, unit);
    let h = (unit * ratio).max(5.0);
    let b = ui.at(f, bx, w, base - h, h);
    ui.canvas.line(f.x + 4.0, base, f.right() - 4.0, base, 1.0, t.axis.with_alpha(0.7));
    slab(ui.canvas, a, 16.0, t.muted, t.surface, 0.5);
    // Where the new file would have reached had nothing changed.
    let ghost = Rect::new(b.x, base - unit, b.w, unit);
    ui.canvas.stroke_round_rect(ghost, 3.0, 1.0, t.border);
    slab(ui.canvas, b, 16.0, accent, t.surface, 0.8);
    let (pa, pb) = if rtl { ((a.x, a.y + a.h * 0.3), (b.right() + 18.0, b.y + b.h * 0.3)) } else { ((a.right() + 16.0, a.y + a.h * 0.3), (b.x - 3.0, b.y + b.h * 0.3)) };
    link(ui.canvas, curve(pa, pb), time, accent.with_alpha(0.4), accent, 4);
    for (slot, (name, size), col) in [(a, &p.from, t.ink), (b, &p.to, good)] {
        let c = Rect::new(slot.x + slot.w / 2.0 + 4.0 - f.w * 0.24, base + 6.0, f.w * 0.48, 16.0);
        ui.label_center(c, size, 13.5, Font::Bold, col);
        ui.label_center(Rect::new(c.x, c.y + 17.0, c.w, 15.0), name, 11.0, Font::Regular, t.muted);
    }
}

/// Two models guess the next word over the same choices: where the two curves part, the smaller
/// one has moved. The scale under them is how far, with `measured` marked when it is known.
pub(super) fn guesses_picture(ui: &mut Ui, r: Rect, measured: Option<f64>, accent: Color) {
    let t = ui.theme.clone();
    let time = clock(ui);
    let base_col = t.palette[1];
    let plot = Rect::new(r.x + 24.0, r.y, r.w - 48.0, (r.h - 74.0).max(60.0));
    let drift = 0.5 + 0.5 * (time * 0.7).sin();
    let p = |u: f32| (-(u - 0.28).powi(2) / 0.0060).exp() * 0.92 + (-(u - 0.55).powi(2) / 0.0036).exp() * 0.42 + (-(u - 0.78).powi(2) / 0.0050).exp() * 0.2 + 0.02;
    let q = |u: f32| (-(u - 0.28 - 0.018 * drift).powi(2) / 0.0070).exp() * (0.92 - 0.24 * drift) + (-(u - 0.55 + 0.01 * drift).powi(2) / 0.0044).exp() * (0.42 + 0.2 * drift) + (-(u - 0.78).powi(2) / 0.0060).exp() * (0.2 + 0.07 * drift) + 0.02;
    let n = 120;
    let at = |u: f32, v: f32| (if ui.state.rtl { plot.right() - u * plot.w } else { plot.x + u * plot.w }, plot.bottom() - v * plot.h * 0.96);
    let mut a: Vec<(f32, f32)> = (0..=n).map(|i| at(i as f32 / n as f32, p(i as f32 / n as f32))).collect();
    let mut b: Vec<(f32, f32)> = (0..=n).map(|i| at(i as f32 / n as f32, q(i as f32 / n as f32))).collect();
    if ui.state.rtl {
        a.reverse();
        b.reverse();
    }
    ui.canvas.fill_under(&a, plot.bottom(), base_col.with_alpha(0.14));
    ui.canvas.fill_under(&b, plot.bottom(), accent.with_alpha(0.14));
    // The gap between them, hatched.
    for (x, y) in a.iter().zip(&b).step_by(2) {
        if (x.1 - y.1).abs() > 3.0 {
            ui.canvas.line(x.0, x.1, y.0, y.1, 1.2, t.critical.with_alpha(0.45));
        }
    }
    ui.canvas.polyline(&a, 2.4, base_col);
    ui.canvas.polyline(&b, 2.4, accent);
    ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.axis);

    // The scale: 0, 0.05 (hard to notice), 0.5 (the answers change), on a root so all have room.
    let s = Rect::new(plot.x, plot.bottom() + 30.0, plot.w, 10.0);
    let place = |v: f64| v.clamp(0.0, 1.0).sqrt() as f32;
    for (from, to, col) in [(0.0, 0.05, t.good), (0.05, 0.5, t.warning), (0.5, 1.0, t.critical)] {
        let (x0, x1) = (place(from) * s.w, place(to) * s.w);
        ui.canvas.fill_round_rect(ui.at(s, x0 + 1.0, x1 - x0 - 2.0, s.y, s.h), 4.0, col.with_alpha(0.55));
    }
    for v in [0.0, 0.05, 0.5] {
        let c = ui.at(s, place(v) * s.w - 24.0, 48.0, s.bottom() + 4.0, 15.0);
        ui.label_center(c, &crate::lang::digits(&format!("{v}")), 11.0, Font::Mono, t.muted);
    }
    ui.label(ui.at(s, 0.0, s.w * 0.6, s.y - 22.0, 16.0), &tr("KL divergence"), 11.5, Font::Bold, t.ink2);
    ui.tooltip(Rect::new(s.x, s.y - 22.0, s.w, 52.0), tr("0 means the same guesses. Under 0.05 is hard to notice when reading. Above 0.5 the answers change."));
    if let Some(v) = measured {
        let m = ui.at(s, place(v) * s.w - 1.0, 2.0, s.y, s.h);
        ui.canvas.line(m.x, s.y - 5.0, m.x, s.bottom() + 5.0, 2.4, t.ink);
        ui.canvas.fill_circle(m.x, s.y + 5.0, 7.0, t.surface);
        ui.canvas.fill_circle(m.x, s.y + 5.0, 5.0, t.ink);
        ui.label_center(Rect::new((m.x - 40.0).clamp(s.x, s.right() - 80.0), s.y - 22.0, 80.0, 16.0), &crate::lang::digits(&format!("{v:.4}")), 13.0, Font::Bold, t.ink);
    }
}

/// Every tensor as a tower as high as its bits: most stay low, the few that suffer rise.
pub(super) fn towers_picture(ui: &mut Ui, r: Rect, accent: Color) {
    let t = ui.theme.clone();
    let time = clock(ui);
    let rungs = [("Q4_K", 4.0f32), ("Q5_K", 5.0), ("Q6_K", 6.0), ("Q8_0", 8.0), ("F16", 16.0)];
    let names = 58.0;
    let plot = ui.at(r, names, r.w - names - 26.0, r.y + 16.0, r.h - 26.0);
    // The rungs are evenly spaced: what matters is one step up, not the exact share.
    let y_of = |k: f32| plot.bottom() - (0.24 + 0.72 * k / 4.0) * plot.h;
    for (k, (name, _)) in rungs.iter().enumerate() {
        let y = y_of(k as f32);
        ui.canvas.line(plot.x, y, plot.right(), y, 1.0, t.grid);
        ui.label(ui.at(r, 10.0, names - 14.0, y - 8.0, 16.0), name, 11.0, Font::Mono, t.muted);
    }
    let n = ((plot.w / 26.0) as u32).clamp(8, 44);
    let w = plot.w / n as f32;
    for i in 0..n {
        // One in six matters more than the rest, and those rise by one to three steps.
        let need = hash01(i, 9);
        let steps = if need > 0.83 { 1.0 + ((need - 0.83) * 17.0).floor().min(2.0) } else { 0.0 };
        let rise = phase((time - i as f32 * 0.03).rem_euclid(6.0), 0.2, 1.0, Ease::InOutCubic) * (1.0 - phase((time - i as f32 * 0.03).rem_euclid(6.0), 5.2, 0.7, Ease::InOutCubic));
        let top = y_of(steps * rise);
        let hot = if steps > 0.0 { rise } else { 0.0 };
        let b = ui.at(plot, i as f32 * w + w * 0.14, w * 0.6, top, plot.bottom() - top);
        slab(ui.canvas, b, (w * 0.2).min(7.0), t.muted.mix(accent, 0.25 + 0.75 * hot), t.surface, 0.42 + 0.4 * hot);
    }
}

/// How one number is kept in each type: the sign, the exponent and the fraction, bit by bit.
/// Returns the type that was clicked.
pub(super) fn bits_picture(ui: &mut Ui, r: Rect, chosen: usize, subs: &[String; 3], accent: Color) -> Option<usize> {
    let t = ui.theme.clone();
    let time = clock(ui);
    let kinds = [(1usize, 8usize, 7usize), (1, 5, 10), (1, 8, 23)];
    let (sign, exponent, fraction) = (t.palette[1], accent, t.palette[2]);
    let row_h = r.h / 3.0;
    let name_w = 110.0f32.min(r.w * 0.24);
    let cell = ((r.w - name_w - 30.0) / 32.0).min(row_h * 0.62);
    let mut hit = None;
    for (k, &(s, e, f)) in kinds.iter().enumerate() {
        let row = Rect::new(r.x + 6.0, r.y + k as f32 * row_h + 3.0, r.w - 12.0, row_h - 6.0);
        let on = k == chosen;
        if on {
            ui.canvas.fill_round_rect(row, 12.0, accent.with_alpha(if t.dark { 0.15 } else { 0.07 }));
            ui.canvas.stroke_round_rect(row, 12.0, 1.5, accent.with_alpha(0.7));
        } else if ui.hover(row) {
            ui.canvas.fill_round_rect(row, 12.0, t.wash);
        }
        if ui.hover(row) {
            ui.set_cursor(Cursor::Hand);
        }
        let name = DTYPES[k].to_uppercase();
        ui.label(ui.at(row, 14.0, name_w - 14.0, row.y + row.h / 2.0 - 18.0, 20.0), &name, 15.0, Font::Bold, if on { accent } else { t.ink });
        ui.label(ui.at(row, 14.0, name_w - 14.0, row.y + row.h / 2.0 + 3.0, 16.0), &subs[k], 11.0, Font::Regular, t.muted);
        let all = s + e + f;
        for i in 0..all {
            let col = if i < s { sign } else if i < s + e { exponent } else { fraction };
            // Bits come and go as different numbers are written into the same places.
            let beat = (time * 0.9 - i as f32 * 0.05).floor().max(0.0) as u32;
            let one = hash01(beat * 40 + i as u32, 7 + k as u32) > 0.5;
            let c = ui.at(row, name_w + i as f32 * cell, cell - 2.5, row.y + (row.h - cell * 1.25) / 2.0, cell * 1.25);
            ui.canvas.fill_round_rect(c, (cell * 0.2).min(5.0), col.with_alpha(if on { if one { 0.95 } else { 0.3 } } else if one { 0.5 } else { 0.17 }));
        }
        if ui.clicked(row) | ui.a11y_control(Role::Button, row, &name, on) {
            hit = Some(k);
        }
    }
    hit
}

/// One file cut into parts that move apart, or its label changing while the weights stay.
pub(super) fn file_picture(ui: &mut Ui, r: Rect, op: usize, accent: Color) {
    let t = ui.theme.clone();
    let time = clock(ui);
    let arrow = if ui.state.rtl { -1.0 } else { 1.0 };
    let cy = r.y + r.h * 0.5;
    let h = (r.h * 0.72).min(300.0);
    let w = (r.w * 0.17).clamp(60.0, 170.0);
    let a = ui.at(r, r.w * 0.16, w, cy - h / 2.0, h);
    let from = (if arrow > 0.0 { a.right() + 22.0 } else { a.x - 4.0 }, cy);
    slab(ui.canvas, a, 20.0, t.muted, t.surface, 0.42);
    let stripes = |ui: &mut Ui, b: Rect, first: usize, n: usize| {
        // The tensors inside, the same ones on both sides.
        for i in 0..n {
            let y = b.y + 10.0 + i as f32 * ((b.h - 14.0) / n as f32);
            let u = 0.35 + 0.6 * hash01((first + i) as u32, 3);
            ui.canvas.fill_round_rect(ui.at(b, 9.0, (b.w - 18.0) * u, y, ((b.h - 14.0) / n as f32 - 4.0).max(2.0)), 2.0, accent.with_alpha(0.55));
        }
    };
    stripes(ui, a, 0, 9);
    if op == 1 {
        let apart = 8.0 + 12.0 * (0.5 + 0.5 * (time * 1.1).sin());
        let ph = (h - 24.0) / 3.0;
        for k in 0..3 {
            let y = cy - h / 2.0 + 12.0 + k as f32 * ph + (k as f32 - 1.0) * apart;
            let b = ui.at(r, r.w * 0.64, w, y, ph - 6.0);
            let to = (if arrow > 0.0 { b.x - 4.0 } else { b.right() + 22.0 }, b.y + b.h / 2.0);
            link(ui.canvas, curve(from, to), time + k as f32 * 0.4, accent.with_alpha(0.4), accent, 3);
            slab(ui.canvas, b, 20.0, accent, t.surface, 0.34);
            stripes(ui, b, k * 3, 3);
        }
    } else {
        let b = ui.at(r, r.w * 0.64, w, cy - h / 2.0, h);
        let to = (if arrow > 0.0 { b.x - 4.0 } else { b.right() + 22.0 }, cy);
        link(ui.canvas, curve(from, to), time, accent.with_alpha(0.4), accent, 4);
        slab(ui.canvas, b, 20.0, accent, t.surface, 0.34);
        stripes(ui, b, 0, 9);
        // The label tied to each: the old one, and the new one being written.
        for (s, new) in [(a, false), (b, true)] {
            let l = Rect::new(s.x + s.w * 0.34, s.bottom() - s.h * 0.34, s.w * 0.9, s.h * 0.26);
            ui.canvas.fill_round_rect(l, 7.0, t.surface);
            ui.canvas.stroke_round_rect(l, 7.0, 1.5, if new { accent } else { t.muted });
            let k = if new { (time * 0.5).fract() } else { 1.0 };
            for j in 0..3 {
                let full = [0.8, 0.55, 0.68][j];
                let u = (k * 3.6 - j as f32).clamp(0.0, 1.0) * full;
                ui.canvas.fill_round_rect(ui.at(l, 9.0, ((l.w - 18.0) * u).max(1.0), l.y + l.h * (0.2 + 0.24 * j as f32), (l.h * 0.12).max(2.5)), 1.5, if new { accent } else { t.muted.with_alpha(0.7) });
            }
        }
    }
    for (x, name) in [(0.16, tr("Your file")), (0.64, tr("New file"))] {
        ui.label_center(ui.at(r, r.w * x - 30.0, w + 60.0, cy + h / 2.0 + 8.0, 18.0), &name, 12.5, Font::Bold, t.ink);
    }
}

/// How two weights become one under a merge method; `i` is the place in the matrix.
fn merged(method: &str, a: f32, b: f32, base: f32, slerp: f32, density: f32, i: u32) -> f32 {
    let (da, db) = (a - base, b - base);
    let kept = |d: f32, k: u32| if hash01(i, 50 + k) < density { d / density.max(0.05) } else { 0.0 };
    let strong = |d: f32| if d.abs() >= 1.0 - density { d } else { 0.0 };
    let vote = |x: f32, y: f32| if x * y < 0.0 { if x.abs() >= y.abs() { x } else { y } } else { (x + y) / if x != 0.0 && y != 0.0 { 2.0 } else { 1.0 } };
    match method {
        "linear" => (a + b) / 2.0,
        "slerp" => a * (1.0 - slerp) + b * slerp,
        "task_arithmetic" => base + (da + db) / 2.0,
        "ties" => base + vote(strong(da), strong(db)),
        "dare_ties" => base + vote(kept(da, 0), kept(db, 1)),
        _ => base + (kept(da, 0) + kept(db, 1)) / 2.0,
    }
}

/// Two small matrices of weights flowing into the one made of them, by the chosen rule.
pub(super) fn merge_picture(ui: &mut Ui, r: Rect, method: &str, slerp: f32, density: f32, accent: Color) {
    let t = ui.theme.clone();
    let time = clock(ui);
    let rtl = ui.state.rtl;
    let n = 9usize;
    let side = ((r.h - 78.0) / 2.0).min(r.w * 0.2).max(40.0);
    let big = (r.h * 0.6).min(r.w * 0.34).max(60.0);
    let gap = (r.h - 2.0 * side - 44.0).max(8.0) / 2.0;
    let a = ui.at(r, r.w * 0.12, side, r.y + gap, side);
    let b = ui.at(r, r.w * 0.12, side, a.bottom() + 40.0, side);
    let o = ui.at(r, r.w * 0.88 - big, big, r.y + (r.h - big) / 2.0 - 8.0, big);
    let wa = |i: u32| hash01(i, 21) * 2.0 - 1.0;
    let wb = |i: u32| hash01(i, 22) * 2.0 - 1.0;
    let base = |i: u32| (hash01(i, 23) * 2.0 - 1.0) * 0.25;
    // One place at a time is worked out: it is ringed in all three.
    let now = ((time * 3.0) as u32) % (n * n) as u32;
    let grid = |ui: &mut Ui, g: Rect, v: &dyn Fn(u32) -> f32, from: Option<u32>| {
        let c = g.w / n as f32;
        for i in 0..(n * n) as u32 {
            let cell = ui.at(g, (i as usize % n) as f32 * c, c - 2.0, g.y + (i as usize / n) as f32 * c, c - 2.0);
            let seen = from.is_none_or(|k| i <= k);
            let col = if seen { t.diverging(v(i).clamp(-1.0, 1.0)) } else { t.track };
            ui.canvas.fill_round_rect(cell, (c * 0.18).min(5.0), col);
            if i == now {
                ui.canvas.stroke_round_rect(cell.inset(-2.0), (c * 0.2).min(6.0), 2.0, t.ink);
            }
        }
    };
    for m in [a, b] {
        let (p, q) = if rtl { ((m.x - 6.0, m.y + m.h / 2.0), (o.right() + 8.0, o.y + o.h / 2.0)) } else { ((m.right() + 6.0, m.y + m.h / 2.0), (o.x - 8.0, o.y + o.h / 2.0)) };
        link(ui.canvas, curve(p, q), time, accent.with_alpha(0.4), accent, 4);
    }
    grid(ui, a, &wa, None);
    grid(ui, b, &wb, None);
    grid(ui, o, &|i| merged(method, wa(i), wb(i), base(i), slerp, density, i), Some(now));
    for (g, name) in [(a, tr("Model A")), (b, tr("Model B")), (o, tr("Merged"))] {
        ui.label_center(Rect::new(g.x - 30.0, g.bottom() + 4.0, g.w + 60.0, 18.0), &name, 12.5, Font::Bold, t.ink);
    }
    // The rule itself, between them.
    let rule = match method {
        "slerp" => format!("t = {slerp:.2}"),
        "ties" | "dare_ties" | "dare_linear" => format!("{:.0}%", density * 100.0),
        "task_arithmetic" => "W + Σ w·Δ".into(),
        _ => "Σ w·W".into(),
    };
    let w = ui.text_width(&rule, 13.0, Font::Mono) + 24.0;
    let mid = ui.at(r, r.w * 0.45 - w / 2.0, w, o.y + o.h / 2.0 - 15.0, 30.0);
    ui.canvas.fill_round_rect(mid, 15.0, t.surface);
    ui.canvas.stroke_round_rect(mid, 15.0, 1.4, accent);
    ui.label_center(mid, &rule, 13.0, Font::Mono, accent);
}

/// The model's square of weights and the two thin matrices of an adapter, as thin as the rank.
pub(in crate::views) fn lora_picture(ui: &mut Ui, r: Rect, mode: usize, rank: f32, accent: Color) {
    let t = ui.theme.clone();
    let time = clock(ui);
    let side = (r.h - 54.0).min(r.w * 0.24).max(50.0);
    let y = r.y + (r.h - side - 24.0) / 2.0;
    let cell = side / 14.0;
    let field = |ui: &mut Ui, b: Rect, seed: u32, col: Color, sweep: bool| {
        let (nx, ny) = ((b.w / cell).round().max(1.0) as usize, (b.h / cell).round().max(1.0) as usize);
        let (cw, ch) = (b.w / nx as f32, b.h / ny as f32);
        for i in 0..nx * ny {
            let (cx, cy) = (i % nx, i / nx);
            let wave = if sweep { (-((time * 0.45).fract() * (nx + ny) as f32 - (cx + cy) as f32).powi(2) / 5.0).exp() } else { 0.0 };
            let a = 0.14 + 0.5 * hash01(i as u32, seed) + 0.36 * wave;
            ui.canvas.fill_round_rect(ui.at(b, cx as f32 * cw, (cw - 1.5).max(1.0), b.y + cy as f32 * ch, (ch - 1.5).max(1.0)), 2.0, col.with_alpha(a.min(1.0)));
        }
    };
    // 1 to 256 as a thickness the eye can follow.
    let thin = |rk: f32| cell * (1.0 + 4.0 * (rk.max(1.0).log2() / 8.0).clamp(0.0, 1.0));
    let th = if mode == 0 { cell * 2.0 } else { thin(rank) };
    // B stands, A lies: their product is as large as the model's own square.
    let pair = |ui: &mut Ui, x: f32, th: f32, col: Color, seed: u32| {
        field(ui, ui.at(r, x, th, y, side), seed, col, true);
        field(ui, ui.at(r, x + th + 10.0, side * 0.8, y, th), seed + 1, col, true);
        ui.label_center(ui.at(r, x - 14.0, th + 28.0, y + side + 5.0, 18.0), "B", 12.5, Font::Bold, t.ink2);
        ui.label_center(ui.at(r, x + th + 10.0, side * 0.8, y + th + 4.0, 18.0), "A", 12.5, Font::Bold, t.ink2);
        th + 10.0 + side * 0.8
    };
    let square = |ui: &mut Ui, x: f32, seed: u32, col: Color, name: &str, sweep: bool| {
        field(ui, ui.at(r, x, side, y, side), seed, col, sweep);
        ui.label_center(ui.at(r, x - 20.0, side + 40.0, y + side + 5.0, 18.0), name, 12.5, Font::Bold, t.ink);
    };
    let symbol = |ui: &mut Ui, x: f32, s: &str| ui.label_center(ui.at(r, x - 20.0, 40.0, y + side / 2.0 - 16.0, 32.0), s, 24.0, Font::Bold, accent);
    let pw = th + 10.0 + side * 0.8;
    let to = if ui.state.rtl { "←" } else { "→" };
    match mode {
        0 => {
            let gap = ((r.w - 2.0 * side - pw) / 4.0).clamp(24.0, 90.0);
            let x = (r.w - 2.0 * side - pw - 2.0 * gap) / 2.0;
            square(ui, x, 31, t.muted, &tr("Model"), false);
            symbol(ui, x + side + gap / 2.0, "+");
            pair(ui, x + side + gap, th, accent, 33);
            symbol(ui, x + side + gap + pw + gap / 2.0, "=");
            square(ui, x + side + 2.0 * gap + pw, 31, t.muted.mix(accent, 0.55), &tr("Merged"), true);
        }
        1 => {
            let gap = ((r.w - 2.0 * side - pw) / 4.0).clamp(24.0, 90.0);
            let x = (r.w - 2.0 * side - pw - 2.0 * gap) / 2.0;
            square(ui, x, 31, t.muted.mix(accent, 0.55), &tr("Fine-tuned"), false);
            symbol(ui, x + side + gap / 2.0, "−");
            square(ui, x + side + gap, 31, t.muted, &tr("Model"), false);
            symbol(ui, x + 2.0 * side + 1.5 * gap, to);
            pair(ui, x + 2.0 * side + 2.0 * gap, th, accent, 33);
        }
        _ => {
            let wide = cell * 5.0;
            let aw = wide + 10.0 + side * 0.8;
            let gap = 110.0f32.min(r.w * 0.12);
            let x = (r.w - aw - pw - gap) / 2.0;
            pair(ui, x, wide, t.muted, 33);
            symbol(ui, x + aw + gap / 2.0, to);
            pair(ui, x + aw + gap, th, accent, 33);
        }
    }
}

/// A line of words that says something went wrong, whole and clear. Returns its height.
pub(super) fn trouble(ui: &mut Ui, r: Rect, text: &str) -> f32 {
    let t = ui.theme.clone();
    let h = ui.paragraph_height(r.w - 44.0, text, 12.0, Font::Medium).max(16.0) + 16.0;
    let b = Rect::new(r.x, r.y, r.w, h);
    ui.canvas.fill_round_rect(b, 9.0, t.surface.mix(t.critical, if t.dark { 0.2 } else { 0.09 }));
    ui.canvas.stroke_round_rect(b, 9.0, 1.2, t.critical.with_alpha(0.6));
    let c = ui.at(b, 12.0, 16.0, b.y + 9.0, 16.0);
    ui.canvas.stroke_circle(c.x + 8.0, c.y + 8.0, 7.5, 1.6, t.critical);
    ui.canvas.line(c.x + 8.0, c.y + 4.0, c.x + 8.0, c.y + 9.0, 1.8, t.critical);
    ui.canvas.fill_circle(c.x + 8.0, c.y + 12.0, 1.2, t.critical);
    ui.paragraph(ui.at(b, 36.0, b.w - 46.0, b.y + 8.0, h - 10.0), text, 12.0, Font::Medium, t.critical);
    h
}

/// Choices as round pills on one ground. Returns the one pressed.
pub(super) fn pills(ui: &mut Ui, wid: &str, r: Rect, names: &[String], chosen: usize) -> Option<usize> {
    let t = ui.theme.clone();
    let ws: Vec<f32> = names.iter().map(|n| stagecraft::pill_width(ui, n)).collect();
    let all = ws.iter().sum::<f32>() + 8.0;
    let mut hit = None;
    crate::components::hstrip(ui, id(wid), r, all, t.page, |ui, sr, sx| {
        let back = ui.at(sr, -sx, all, sr.y + (sr.h - 34.0) / 2.0, 34.0);
        ui.canvas.fill_round_rect(back, 17.0, t.surface);
        let mut x = 4.0;
        for (k, (n, &w)) in names.iter().zip(&ws).enumerate() {
            if stagecraft::pill(ui, ui.at(back, x, w, back.y + 3.0, 28.0), n, k == chosen) {
                hit = Some(k);
            }
            x += w;
        }
    });
    hit
}

pub(super) fn pills_width(ui: &mut Ui, names: &[String]) -> f32 {
    names.iter().map(|n| stagecraft::pill_width(ui, n)).sum::<f32>() + 8.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_snaps_to_the_nearest_of_the_levels_left() {
        for levels in [3usize, 4, 8, 16, 256] {
            let step = 2.0 / (levels - 1) as f32;
            for i in 0..200 {
                let v = weight(i);
                let s = snapped(v, levels, false);
                assert!((s - v).abs() <= step / 2.0 + 1e-5, "{levels} {v} {s}");
                let place = (s + 1.0) / step;
                assert!((place - place.round()).abs() < 1e-3, "{levels} {s} is not a level");
            }
        }
        assert_eq!(snapped(0.0, 3, true), 0.0);
    }

    #[test]
    fn merging_follows_the_method() {
        assert_eq!(merged("linear", 1.0, 0.0, 0.3, 0.5, 0.5, 0), 0.5);
        assert_eq!(merged("slerp", 1.0, 0.0, 0.3, 0.25, 0.5, 0), 0.75);
        assert_eq!(merged("ties", 1.0, 0.1, 0.0, 0.5, 0.5, 0), 1.0, "the small change is dropped");
        assert!(merged("ties", 0.9, -0.6, 0.0, 0.5, 0.5, 0) > 0.0, "the larger side wins the vote");
    }
}
