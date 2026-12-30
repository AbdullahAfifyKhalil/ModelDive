//! The app's building blocks, shared by every view so spacing, sizes, wording and behaviour match:
//! the view header, empty / loading / error states, the prompt box, layer and head pickers, stat
//! chips and key–value pairs, the legend, the "Open in…" menu and glossary terms in running text.

pub mod act;
pub mod ask;
pub mod emblem;
pub mod hosted_task;
pub mod header;
pub mod help;
pub mod learn;
pub mod motion_previews;
mod open_in;
mod pickers;
mod prompt;
pub mod remote;
mod states;
mod stats;
pub mod terms;
pub mod client_tokens;
pub mod tokens;
pub mod why;
pub mod results;
pub mod readout;
pub mod showcase;
pub mod stagecraft;
pub mod table;
pub mod waiting;
pub mod playback;
pub mod practice;
pub mod recorder;

pub use header::{header, header_actions};
pub use open_in::{open_in_menu, width as open_in_width, OpenIn};
pub use pickers::{head_picker, layer_slider, segmented, segmented_strip, segmented_fit, segmented_width};
pub use prompt::prompt_box;
pub use states::{empty, empty_button, error, error_retry, need_engine, working};
pub use stats::{button_width, chips, legend, pairs, pairs_ask, stat, stat_link};

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Cursor, Font, Ui};

/// Natural width of the compact Simple / Advanced app-wide layout toggle.
pub fn disclosure_width(ui: &mut Ui) -> f32 {
    let sw = ui.text_width(&crate::lang::tr("Simple"), 12.0, Font::Medium) + 18.0;
    let aw = ui.text_width(&crate::lang::tr("Advanced"), 12.0, Font::Medium) + 18.0;
    sw + aw + 6.0
}

/// Compact small-rounded 2-segment toggle ("Simple" | "Advanced") for app-wide progressive disclosure.
/// Returns `true` when toggled between Simple and Advanced mode.
pub fn disclosure_toggle(ui: &mut Ui, r: Rect, advanced: &mut bool) -> bool {
    let t = ui.theme.clone();
    let simple_lbl = crate::lang::tr("Simple");
    let adv_lbl = crate::lang::tr("Advanced");
    let sw_raw = ui.text_width(&simple_lbl, 12.0, Font::Medium) + 18.0;
    let aw_raw = ui.text_width(&adv_lbl, 12.0, Font::Medium) + 18.0;
    let inner_w = (r.w - 4.0).max(2.0);
    let inner_h = (r.h - 4.0).max(1.0);
    let sw = (inner_w * sw_raw / (sw_raw + aw_raw).max(1.0)).floor().max(1.0);
    let aw = (inner_w - sw).max(1.0);

    ui.canvas.fill_round_rect(r, 8.0, t.wash);
    if t.high_contrast {
        ui.canvas.stroke_round_rect(r, 8.0, 1.0, t.border);
    }

    let r_simple = ui.at(r, 2.0, sw, r.y + 2.0, inner_h);
    let r_adv = ui.at(r, 2.0 + sw, aw, r.y + 2.0, inner_h);

    let (active_r, inactive_r) = if *advanced { (r_adv, r_simple) } else { (r_simple, r_adv) };
    if ui.hover(inactive_r) {
        ui.canvas.fill_round_rect(inactive_r, 6.0, t.surface.with_alpha(0.55));
    }
    ui.canvas.fill_round_rect(active_r, 6.0, t.inset);
    if t.high_contrast {
        ui.canvas.stroke_round_rect(active_r, 6.0, 1.0, t.border);
    }

    ui.label_center(
        r_simple,
        &simple_lbl,
        12.0,
        if !*advanced { Font::Bold } else { Font::Medium },
        if !*advanced { t.ink } else { t.muted },
    );
    ui.label_center(
        r_adv,
        &adv_lbl,
        12.0,
        if *advanced { Font::Bold } else { Font::Medium },
        if *advanced { t.series_strong } else { t.muted },
    );

    if ui.hover(r) {
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(r, crate::lang::tr("Switch the whole app between Simple (calm, essential tools) and Advanced (all 96 pro views & controls)"));
    }

    let hit_simple = ui.clicked(r_simple) | ui.a11y_control(Role::Button, r_simple, &simple_lbl, !*advanced);
    let hit_adv = ui.clicked(r_adv) | ui.a11y_control(Role::Button, r_adv, &adv_lbl, *advanced);
    let prev = *advanced;
    if hit_simple {
        *advanced = false;
    } else if hit_adv {
        *advanced = true;
    }
    *advanced != prev
}

/// Natural width of a compact small-rounded starter/option pill.
pub fn pill_width(ui: &mut Ui, label: &str) -> f32 {
    ui.text_width(label, 11.5, Font::Medium) + 18.0
}

/// Compact small-rounded (`radius = 6.0`) clickable pill/chip with optional tooltip and a11y button.
pub fn small_pill(ui: &mut Ui, r: Rect, label: &str, active: bool, tip: Option<&str>) -> bool {
    let t = ui.theme.clone();
    let hov = ui.hover(r);
    let bg = if active {
        t.series.with_alpha(if t.dark { 0.20 } else { 0.14 })
    } else if hov {
        t.inset.mix(t.ink, 0.08)
    } else {
        t.inset
    };
    ui.canvas.fill_round_rect(r, 7.0, bg);
    if t.high_contrast {
        let border = if active { t.series } else { t.border };
        ui.canvas.stroke_round_rect(r, 7.0, 1.0, border);
    }
    ui.label_center(
        r.pad(4.0, 0.0, 4.0, 0.0),
        label,
        11.5,
        if active { Font::Bold } else { Font::Medium },
        if active { t.series_strong } else { t.ink },
    );
    if hov {
        ui.set_cursor(Cursor::Hand);
        if let Some(s) = tip {
            ui.tooltip(r, s);
        }
    }
    ui.clicked(r) | ui.a11y_control(Role::Button, r, label, active)
}

/// Single-line horizontally scrollable strip for pills, chips, quick-start buttons, and tags.
/// Keeps elements strictly on ONE clean line (never wrapping into ragged multi-line rows), with
/// trackpad horizontal scroll, Shift+wheel support, smooth easing, RTL mirroring, and clickable
/// edge chevrons whenever items extend past `r.w`.
pub fn hstrip<F: FnOnce(&mut Ui, Rect, f32)>(
    ui: &mut Ui,
    wid: u64,
    r: Rect,
    total_w: f32,
    fade_bg: modeldive_ui::canvas::Color,
    draw: F,
) {
    let cur_key = wid ^ 0x4853_5452_0001;
    let tgt_key = wid ^ 0x4853_5452_0002;
    let max_scroll = (total_w - r.w).max(0.0);
    if max_scroll <= 0.5 {
        ui.state.floats.remove(&cur_key);
        ui.state.floats.remove(&tgt_key);
        ui.canvas.push_clip(r);
        draw(ui, r, 0.0);
        ui.canvas.pop_clip();
        return;
    }

    let btn_w = 24.0f32.min(r.w * 0.16);
    let btn_gap = 6.0;
    // Measure current scroll first against conservative viewport width so chevrons never overlap pills.
    let mut cur = ui.state.floats.get(&cur_key).copied().unwrap_or(0.0).max(0.0);
    let mut tgt = ui.state.floats.get(&tgt_key).copied().unwrap_or(cur).max(0.0);
    let can_prev = cur > 1.0;
    let lead_pad = if can_prev { btn_w + btn_gap } else { 0.0 };
    let est_view_w = (r.w - lead_pad).max(40.0);
    let can_next = cur < (total_w - est_view_w).max(0.0) - 1.0;
    let trail_pad = if can_next { btn_w + btn_gap } else { 0.0 };
    let view_w = (r.w - lead_pad - trail_pad).max(40.0);
    let view_r = ui.at(r, lead_pad, view_w, r.y, r.h);
    let max_scroll = (total_w - view_r.w).max(0.0);
    cur = cur.clamp(0.0, max_scroll);
    tgt = tgt.clamp(0.0, max_scroll);

    let rtl = ui.state.rtl;
    let hovered = ui.hover(r);
    if hovered {
        let (dx, dy) = ui.input.scroll;
        let horiz = if rtl { dx } else { -dx };
        if horiz.abs() > 0.01 {
            tgt = (tgt + horiz).clamp(0.0, max_scroll);
            if ui.input.scroll_precise {
                cur = tgt;
            }
            ui.state.scroll_consumed = true;
        } else if ui.input.shift && dy.abs() > 0.01 && !ui.state.scroll_consumed {
            tgt = (tgt - dy).clamp(0.0, max_scroll);
            ui.state.scroll_consumed = true;
        }
    }

    // Draw items strictly clipped inside `view_r` (completely separate from the edge chevron buttons).
    ui.canvas.push_clip(view_r);
    draw(ui, view_r, cur);
    // Subtle 14px fade right inside the clipped edge(s) when more items extend beyond view_r.
    let fade_slices = 4;
    let fade_w = 14.0f32.min(view_r.w * 0.15);
    let fsw = fade_w / fade_slices as f32;
    if can_next {
        let veil = ui.at(view_r, view_r.w - fade_w, fade_w, view_r.y, view_r.h);
        for s in 0..fade_slices {
            let k = (s + 1) as f32 / fade_slices as f32;
            let sr = ui.at(veil, s as f32 * fsw, fsw + 0.5, veil.y, veil.h);
            ui.canvas.fill_rect(sr, fade_bg.with_alpha(k * 0.85));
        }
    }
    if can_prev {
        let veil = ui.at(view_r, 0.0, fade_w, view_r.y, view_r.h);
        for s in 0..fade_slices {
            let k = (fade_slices - s) as f32 / fade_slices as f32;
            let sr = ui.at(veil, s as f32 * fsw, fsw + 0.5, veil.y, veil.h);
            ui.canvas.fill_rect(sr, fade_bg.with_alpha(k * 0.85));
        }
    }
    ui.canvas.pop_clip();

    let prev_r = ui.at(r, 0.0, btn_w, r.y + (r.h - 24.0) * 0.5, 24.0);
    let next_r = ui.at(r, r.w - btn_w, btn_w, r.y + (r.h - 24.0) * 0.5, 24.0);
    let t = ui.theme.clone();
    let step = (view_r.w * 0.65).max(120.0);
    let draw_arrow = |ui: &mut Ui, br: Rect, point_trailing: bool, tip: &str| -> bool {
        let hov = ui.hover(br);
        ui.canvas.fill_round_rect(br, 6.0, if hov { t.wash } else { t.surface });
        ui.canvas.stroke_round_rect(br, 6.0, 1.0, if hov { t.axis } else { t.border });
        let cx = br.x + br.w * 0.5;
        let cy = br.y + br.h * 0.5;
        let col = if hov { t.ink } else { t.ink2 };
        let point_right = if rtl { !point_trailing } else { point_trailing };
        if point_right {
            ui.canvas.line(cx - 2.0, cy - 3.8, cx + 2.2, cy, 1.5, col);
            ui.canvas.line(cx + 2.2, cy, cx - 2.0, cy + 3.8, 1.5, col);
        } else {
            ui.canvas.line(cx + 2.0, cy - 3.8, cx - 2.2, cy, 1.5, col);
            ui.canvas.line(cx - 2.2, cy, cx + 2.0, cy + 3.8, 1.5, col);
        }
        if hov {
            ui.set_cursor(Cursor::Hand);
            ui.tooltip(br, tip.to_string());
        }
        ui.clicked(br) | ui.a11y_control(Role::Button, br, tip, false)
    };

    if can_prev && draw_arrow(ui, prev_r, false, &crate::lang::tr("Scroll left")) {
        tgt = (tgt - step).clamp(0.0, max_scroll);
    }
    if can_next && draw_arrow(ui, next_r, true, &crate::lang::tr("Scroll right")) {
        tgt = (tgt + step).clamp(0.0, max_scroll);
    }

    if ui.state.reduced_motion {
        cur = tgt;
    } else if (tgt - cur).abs() > 0.35 {
        let dt = ui.dt();
        let alpha = 1.0 - (-18.0 * dt).exp();
        cur += (tgt - cur) * alpha;
        ui.state.animating = true;
    } else {
        cur = tgt;
    }
    ui.state.floats.insert(cur_key, cur);
    ui.state.floats.insert(tgt_key, tgt);
}
