//! What stands in a page before there is anything to show: the page's own moving picture, what to
//! do in a sentence or two, and the buttons that do it. One look for every such page.

use crate::components::motion_previews;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Font, Ui};

/// Draw the card at the top of `r`; returns the pressed button and the height used.
pub fn draw(ui: &mut Ui, r: Rect, view: &str, title: &str, text: &str, buttons: &[&str]) -> (Option<usize>, f32) {
    let t = ui.theme;
    let guide = motion_previews::guide_for(view);
    let accent = Color::hex(guide.accent_hex);
    let w = r.w.min(960.0);
    let pad = 18.0;
    let inner_w = w - pad * 2.0;
    let stacked = inner_w < 600.0;
    let stage_w = if stacked { inner_w } else { (inner_w * 0.42).clamp(230.0, 380.0) };
    let info_w = if stacked { inner_w } else { inner_w - stage_w - 24.0 };
    let title_h = ui.paragraph_height(info_w, title, 17.0, Font::Bold);
    let text_h = ui.paragraph_height(info_w, text, 13.0, Font::Regular);
    // Buttons wrap to as many rows as they need.
    let widths: Vec<f32> = buttons.iter().map(|b| (ui.button_width(b) + 6.0).min(info_w)).collect();
    let mut places = Vec::new();
    let (mut x, mut y) = (0.0f32, 0.0f32);
    for bw in &widths {
        if x > 0.0 && x + bw > info_w {
            x = 0.0;
            y += 40.0;
        }
        places.push((x, y));
        x += bw + 8.0;
    }
    let buttons_h = if buttons.is_empty() { 0.0 } else { y + 34.0 };
    let info_h = title_h + 8.0 + text_h + 18.0 + buttons_h;
    let stage_h = if stacked { 170.0 } else { info_h.max(190.0) };
    let h = pad * 2.0 + if stacked { stage_h + 16.0 + info_h } else { stage_h };
    let card = ui.at(r, 0.0, w, r.y, h);
    ui.canvas.fill_round_rect(card, 12.0, t.surface);
    if t.high_contrast {
        ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
    }
    let inner = card.inset(pad);
    let stage = ui.at(inner, 0.0, stage_w, inner.y, stage_h);
    motion_previews::draw_preview(ui, stage, guide.kind, accent);
    let info = if stacked { Rect::new(inner.x, inner.y + stage_h + 16.0, info_w, info_h) } else { ui.at(inner, stage_w + 24.0, info_w, inner.y + ((stage_h - info_h) / 2.0).max(0.0), info_h) };
    ui.paragraph(Rect::new(info.x, info.y, info.w, title_h), title, 17.0, Font::Bold, t.ink);
    ui.paragraph(Rect::new(info.x, info.y + title_h + 8.0, info.w, text_h), text, 13.0, Font::Regular, t.ink2);
    let by = info.y + title_h + 8.0 + text_h + 18.0;
    let mut pressed = None;
    for (i, b) in buttons.iter().enumerate() {
        let (bx, row) = places[i];
        if ui.button(ui.at(info, bx, widths[i], by + row, 34.0), b, if i == 0 { ButtonKind::Primary } else { ButtonKind::Normal }) {
            pressed = Some(i);
        }
    }
    (pressed, h)
}
