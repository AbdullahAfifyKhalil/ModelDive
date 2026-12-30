//! The model card as a picture (the page itself is in `creative3`): a ring with one piece for
//! every line of the card, coloured by how the line is known, and the lines as tiles.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{filled_by, source_color, tr_dyn_section, Card, Line, ModelCard, Source};
use crate::components::stagecraft as sc;
use crate::lang::tr;
use crate::Ctx;

impl ModelCard {
    /// The card as a picture: a ring with one piece for every line, coloured by how the line is
    /// known, the four kinds beside it, and the lines themselves as tiles.
    pub(super) fn lines(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect, card: &Card) {
        let t = ui.theme.clone();
        let now = ui.input.time;
        let opened = *self.opened.get_or_insert(now);
        // The ring closes as the page opens.
        let grown = if ui.state.reduced_motion || now <= 0.0 { 1.0 } else { ((now - opened) / 1.1).clamp(0.0, 1.0) as f32 };
        if grown < 1.0 {
            ui.state.animating = true;
        }
        let grown = 1.0 - (1.0 - grown).powi(3);
        sc::ground(ui, area);
        let c = card.counts();
        let all: Vec<&Line> = card.sections.iter().flat_map(|(_, l)| l).collect();
        let pointed = self.pointed.take();
        let wide = area.w >= 760.0 && area.h >= 260.0;
        let ring_box = if wide { ui.at(area, 0.0, (area.w * 0.34).min(400.0), area.y, area.h) } else { Rect::new(area.x, area.y, area.w, 136.0f32.min(area.h * 0.45)) };

        // The ring.
        let kinds = [(Source::Measured, tr("Measured")), (Source::File, tr("From the files")), (Source::Claimed, tr("Only claimed")), (Source::Missing, tr("Missing"))];
        let pills_h = if wide { 4.0 * 34.0 + 20.0 } else { 0.0 };
        let side = if wide { (ring_box.w - 48.0).min(ring_box.h - pills_h - 40.0) } else { ring_box.h - 24.0 }.max(60.0);
        let ring = if wide { Rect::new(ring_box.x + (ring_box.w - side) / 2.0, ring_box.y + ((ring_box.h - pills_h - side) / 2.0).max(16.0), side, side) } else { ui.at(ring_box, 12.0, side, ring_box.y + 12.0, side) };
        let (cx, cy, thick) = (ring.x + side / 2.0, ring.y + side / 2.0, (side * 0.10).clamp(9.0, 26.0));
        let rad = side / 2.0 - thick / 2.0 - 5.0;
        let n = all.len().max(1);
        let each = std::f32::consts::TAU / n as f32;
        let gap = (each * 0.14).min(0.035);
        let turn = if ui.state.rtl { -1.0 } else { 1.0 };
        // Which piece the pointer is on.
        let (mx, my) = (ui.input.mouse.0 - cx, ui.input.mouse.1 - cy);
        let far = (mx * mx + my * my).sqrt();
        let mut lit = pointed;
        if ui.hover(ring) && (far - rad).abs() < thick {
            let a = (my.atan2(mx * turn) + std::f32::consts::FRAC_PI_2).rem_euclid(std::f32::consts::TAU);
            lit = Some(((a / each) as usize).min(n - 1));
        }
        for (i, l) in all.iter().enumerate() {
            let (a0, a1) = (i as f32 * each + gap, (i + 1) as f32 * each - gap);
            let a1 = a0 + (a1 - a0) * (grown * 1.6 - 0.6 * i as f32 / n as f32).clamp(0.0, 1.0);
            let dim = self.only.is_some_and(|o| o != l.source);
            let on = lit == Some(i);
            let steps = (((a1 - a0) * rad / 5.0) as usize).max(2);
            let at = |k: usize, d: f32| {
                let a = a0 + (a1 - a0) * k as f32 / steps as f32 - std::f32::consts::FRAC_PI_2;
                (cx + a.cos() * d * turn, cy + a.sin() * d)
            };
            let col = source_color(&t, l.source);
            // A hole in the ring is pale, with only its edge drawn.
            let hole = l.source == Source::Missing;
            let full = if hole { if on { 0.45 } else { 0.18 } } else { 1.0 };
            let paint = t.surface.mix(col, if dim { full * 0.2 } else { full });
            let half = thick / 2.0 + if on { 3.0 } else { 0.0 };
            for k in 0..steps {
                // Each step runs on into the next, both ways across, so that no seam shows.
                let far = (k + 2).min(steps);
                let (p, q, u, v) = (at(k, rad - half), at(k, rad + half), at(far, rad + half), at(far, rad - half));
                for tri in [[p, q, u], [p, u, v], [p, q, v], [q, u, v]] {
                    ui.canvas.fill_triangle(tri, paint);
                }
            }
            if hole {
                let edge: Vec<(f32, f32)> = (0..=steps).map(|k| at(k, rad + half)).chain((0..=steps).rev().map(|k| at(k, rad - half))).chain([at(0, rad + half)]).collect();
                ui.canvas.polyline(&edge, 1.2, t.surface.mix(col, if dim { 0.25 } else { 0.8 }));
            }
        }
        // In the middle: how much of the card is measured, or the piece pointed at.
        let mid = Rect::new(cx - rad + thick, cy - 34.0, (rad - thick) * 2.0, 68.0);
        let share = format!("{} / {}", crate::lang::digits(&c[0].to_string()), crate::lang::digits(&n.to_string()));
        let size = (side * 0.13).clamp(15.0, 34.0);
        match lit.and_then(|i| all.get(i)).filter(|_| mid.w > 110.0) {
            Some(l) => {
                let name = tr_dyn_section(&l.label);
                let h = ui.paragraph_height(mid.w, &name, 13.0, Font::Bold).min(54.0);
                for (k, line) in ui.text.wrap(&name, mid.w, 13.0, Font::Bold, ui.canvas.scale).iter().take(3).enumerate() {
                    ui.label_center(Rect::new(mid.x, cy - h / 2.0 - 10.0 + 18.0 * k as f32, mid.w, 18.0), line, 13.0, Font::Bold, t.ink);
                }
                ui.label_center(Rect::new(mid.x, cy + h / 2.0 - 6.0, mid.w, 18.0), &tr(l.source.word()), 12.0, Font::Medium, source_color(&t, l.source));
            }
            None => {
                // The word under the number only where it fits: the list beside a small ring says it too.
                let word = ui.text_width(&kinds[0].1, 12.0, Font::Medium) <= mid.w - 4.0;
                ui.label_center(Rect::new(mid.x, cy - size * if word { 0.95 } else { 0.6 }, mid.w, size * 1.2), &share, size, Font::Bold, t.ink);
                if word {
                    ui.label_center(Rect::new(mid.x, cy + size * 0.35, mid.w, 18.0), &kinds[0].1, 12.0, Font::Medium, t.ink2);
                }
            }
        }

        // The four kinds: how many, and a press shows only those.
        let (px, pw) = if wide { (24.0, ring_box.w - 36.0) } else { (side + 28.0, ring_box.w - side - 40.0) };
        let py = if wide { (ring.bottom() + 20.0).min(area.bottom() - pills_h) } else { ring_box.y + 14.0 };
        let ph = if wide { 34.0 } else { (ring_box.h - 20.0) / 4.0 };
        for (k, (kind, label)) in kinds.iter().enumerate() {
            let b = ui.at(ring_box, px, pw, py + k as f32 * ph, ph - 4.0);
            let on = self.only == Some(*kind);
            let col = source_color(&t, *kind);
            if on || ui.hover(b) {
                ui.canvas.fill_round_rect(b, 8.0, col.with_alpha(if on { 0.18 } else { 0.08 }));
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            let dot = ui.at(b, 10.0, 12.0, b.y + b.h / 2.0 - 6.0, 12.0);
            ui.canvas.fill_circle(dot.x + 6.0, dot.y + 6.0, 6.0, if *kind == Source::Missing { col.with_alpha(0.2) } else { col });
            if *kind == Source::Missing {
                ui.canvas.stroke_circle(dot.x + 6.0, dot.y + 6.0, 5.3, 1.4, col);
            }
            ui.label(ui.at(b, 32.0, b.w - 80.0, b.y, b.h), label, 13.0, Font::Medium, t.ink);
            let count = crate::lang::digits(&c[k].to_string());
            let cw = ui.text_width(&count, 15.0, Font::Bold);
            ui.label(ui.at(b, b.w - cw - 10.0, cw + 2.0, b.y, b.h), &count, 15.0, Font::Bold, t.ink);
            modeldive_ui::audit::bind("only");
            if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &format!("{label} {count}"), on) {
                self.only = (!on).then_some(*kind);
            }
        }

        // The lines, as tiles under the name of their part.
        let only = self.only;
        let tiles = if wide { ui.at(area, ring_box.w + 6.0, area.w - ring_box.w - 18.0, area.y + 8.0, area.h - 16.0) } else { Rect::new(area.x + 12.0, ring_box.bottom() + 4.0, area.w - 20.0, (area.bottom() - ring_box.bottom() - 10.0).max(30.0)) };
        let mut pointed_now = None;
        ui.scroll(id("card-scroll"), tiles, |ui, a| {
            let w = a.w - 12.0;
            let gap = 8.0;
            let cols = ((w + gap) / 208.0).floor().max(1.0) as usize;
            let tw = (w - gap * (cols - 1) as f32) / cols as f32;
            let th = 56.0;
            let mut y = a.y + 4.0;
            let (mut shown, mut at) = (0, 0);
            for (name, lines) in &card.sections {
                let first = at;
                at += lines.len();
                let lines: Vec<(usize, &Line)> = lines.iter().enumerate().map(|(k, l)| (first + k, l)).filter(|(_, l)| only.is_none_or(|o| l.source == o)).collect();
                if lines.is_empty() {
                    continue;
                }
                shown += lines.len();
                ui.label(ui.at(a, 2.0, w, y, 20.0), &tr_dyn_section(name), 12.5, Font::Bold, t.ink2);
                y += 24.0;
                for (k, (i, l)) in lines.iter().enumerate() {
                    let b = ui.at(a, (k % cols) as f32 * (tw + gap), tw, y + (k / cols) as f32 * (th + gap), th);
                    if b.bottom() < tiles.y || b.y > tiles.bottom() {
                        continue;
                    }
                    let col = source_color(&t, l.source);
                    let page = filled_by(l);
                    let hot = ui.hover(b) && ui.hover(tiles);
                    if hot {
                        pointed_now = Some(*i);
                    }
                    let on = hot || lit == Some(*i);
                    let empty = l.source == Source::Missing;
                    if !empty {
                        ui.canvas.fill_round_rect(b, 9.0, t.surface.mix(col, if on { 0.20 } else if t.dark { 0.12 } else { 0.07 }));
                    }
                    ui.canvas.stroke_round_rect(b, 9.0, if on { 1.6 } else { 1.0 }, col.with_alpha(if on { 1.0 } else if empty { 0.55 } else { 0.28 }));
                    ui.canvas.fill_round_rect(ui.at(b, 0.0, 4.0, b.y + 12.0, b.h - 24.0), 2.0, col.with_alpha(if empty { 0.4 } else { 1.0 }));
                    let label = tr_dyn_section(&l.label);
                    let value = if l.value.is_empty() { tr("not known") } else { tr_dyn_section(&l.value) };
                    let act = page.map(|_| tr("Fill it"));
                    let aw = act.as_ref().map_or(0.0, |x| ui.button_width(x).min(tw * 0.5));
                    let tx = tw - 26.0;
                    ui.label(ui.at(b, 14.0, tx, b.y + 7.0, 17.0), &label, 11.5, Font::Medium, t.ink2);
                    ui.label(ui.at(b, 14.0, tx - if aw > 0.0 { aw } else { 0.0 }, b.y + 26.0, 21.0), &value, 14.0, if empty { Font::Regular } else { Font::Bold }, if empty { t.muted } else { t.ink });
                    let mut tip = format!("{label}: {value}\n{}", tr(l.source.word()));
                    if !l.from.is_empty() {
                        tip += &format!(" · {}", tr_dyn_section(&l.from));
                    }
                    if hot {
                        ui.tooltip(b, tip);
                    }
                    if let (Some(v), Some(text)) = (page, act) {
                        let at = ui.at(b, tw - aw - 6.0, aw, b.y + 25.0, 24.0);
                        if crate::components::act::button(ui, "open", at, &text, ButtonKind::Ghost) {
                            ctx.open_in(v, crate::workspace::Target::new());
                        }
                        ui.tooltip(at, crate::lang::tr_dyn(v));
                    }
                }
                y += lines.len().div_ceil(cols) as f32 * (th + gap) + 10.0;
            }
            if shown == 0 {
                ui.label(Rect::new(a.x, y, a.w, 24.0), &tr("No line of this kind."), 12.5, Font::Regular, t.muted);
                y += 30.0;
            }
            y - a.y + 8.0
        });
        self.pointed = pointed_now;
        if pointed_now != pointed {
            ui.state.animating = true;
        }
    }
}
