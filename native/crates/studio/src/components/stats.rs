//! Numbers and labels: stat cards, key–value rows, small chips and colour legends.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

/// The width a button needs for this label, never less than `least`.
pub fn button_width(ui: &mut Ui, label: &str, least: f32) -> f32 {
    ui.button_width(label).max(least)
}

/// A seamless open typographic metric column (no boxed tile border — just a crisp leading rule).
pub fn stat(ui: &mut Ui, r: Rect, label: &str, value: &str) {
    let t = ui.theme.clone();
    let rule_x = if ui.state.rtl { r.right() - 1.5 } else { r.x };
    ui.canvas.fill_rect(Rect::new(rule_x, r.y + 8.0, 1.5, (r.h - 16.0).max(16.0)), t.border.with_alpha(0.65));
    let tx = if ui.state.rtl { r.x + 6.0 } else { r.x + 12.0 };
    let tw = (r.w - 18.0).max(0.0);
    ui.label(Rect::new(tx, r.y + 8.0, tw, 16.0), label, 11.0, Font::Regular, t.muted);
    ui.label(Rect::new(tx, r.y + 26.0, tw, 28.0), &crate::lang::quantity(value), 18.5, Font::Bold, t.ink);
}

/// Rows of "key  value" pairs; returns the height used.
pub fn pairs(ui: &mut Ui, r: Rect, items: &[(String, String)]) -> f32 {
    let t = ui.theme.clone();
    let key_w = (r.w * 0.42).min(220.0);
    for (i, (k, v)) in items.iter().enumerate() {
        let y = r.y + i as f32 * 26.0;
        if v.is_empty() {
            ui.label(ui.at(r, 0.0, r.w, y, 24.0), k, 12.0, Font::Regular, t.muted);
        } else {
            ui.label(ui.at(r, 0.0, key_w - 8.0, y, 24.0), k, 12.5, Font::Regular, t.ink2);
            ui.label(ui.at(r, key_w, r.w - key_w, y, 24.0), v, 12.5, Font::Mono, t.ink);
        }
        if i + 1 < items.len() {
            ui.canvas.fill_rect(Rect::new(r.x, y + 25.0, r.w, 1.0), t.grid);
        }
    }
    items.len() as f32 * 26.0
}

/// `pairs` where each row offers "✦ Ask" while the pointer is on it: the assistant gets the row
/// and `about` (what the table is). Returns the height used.
pub fn pairs_ask(ui: &mut Ui, r: Rect, items: &[(String, String)], about: &str) -> f32 {
    let pw = super::ask::width(ui);
    let h = pairs(ui, ui.at(r, 0.0, (r.w - pw - 6.0).max(40.0), r.y, r.h), items);
    for (i, (k, v)) in items.iter().enumerate() {
        let row = Rect::new(r.x, r.y + i as f32 * 26.0, r.w, 25.0);
        if ui.hover(row) || i == 0 && std::env::var_os("MODELDIVE_SHOW_ASK").is_some() {
            let data = format!("{about}\nrow: {k} = {v}\nthe whole table:\n{}", items.iter().map(|(a, b)| format!("{a}: {b}")).collect::<Vec<_>>().join("\n"));
            super::ask::pill(ui, ui.at(row, row.w - pw, pw, row.y + 2.0, 21.0), &crate::lang::trf("Explain “{}”: how is it worked out, and what does it mean for me?", &[k]), k, &data);
        }
    }
    h
}

/// "label value" chips in a row from the leading edge; returns the width used.
pub fn chips(ui: &mut Ui, r: Rect, items: &[(String, String)]) -> f32 {
    let t = ui.theme.clone();
    let mut x = 0.0;
    for (k, v) in items {
        let s = if k.is_empty() { v.clone() } else { format!("{k} {v}") };
        let w = ui.text_width(&s, 11.5, Font::Medium) + 16.0;
        if x + w > r.w {
            break;
        }
        let c = ui.at(r, x, w, r.y, r.h.min(22.0));
        ui.canvas.fill_round_rect(c, c.h / 2.0, t.wash);
        ui.label_center(c, &s, 11.5, Font::Medium, t.ink2);
        x += w + 6.0;
    }
    x
}

/// Coloured squares with their names, from the leading edge; returns the width used.
pub fn legend(ui: &mut Ui, r: Rect, items: &[(String, Color)]) -> f32 {
    let t = ui.theme.clone();
    let mut x = 0.0;
    for (name, color) in items {
        let w = ui.text_width(name, 12.5, Font::Regular);
        ui.canvas.fill_round_rect(ui.at(r, x, 12.0, r.y + (r.h - 12.0) / 2.0, 12.0), 3.0, *color);
        ui.label(ui.at(r, x + 18.0, w + 4.0, r.y, r.h), name, 12.5, Font::Regular, t.ink2);
        x += w + 40.0;
    }
    x
}

/// `stat` that takes you to `view` when clicked (a stat that has a view of its own).
pub fn stat_link(ui: &mut Ui, ctx: &mut crate::Ctx, r: Rect, label: &str, value: &str, view: &'static str) {
    let clickable = ctx.views_here.is_empty() || ctx.views_here.contains(&view);
    let hov = clickable && ui.hover(r);
    if hov {
        let t = ui.theme.clone();
        ui.canvas.fill_round_rect(r, 7.0, t.wash);
        ui.set_cursor(modeldive_ui::Cursor::Hand);
        ui.tooltip(r, crate::lang::trf("Open in {}", &[&crate::lang::tr_dyn(crate::shell::sidebar::display_name(view))]));
    }
    stat(ui, r, label, value);
    if clickable && ui.clicked(r) {
        ctx.open_in(view, crate::workspace::Target::new());
    }
}
