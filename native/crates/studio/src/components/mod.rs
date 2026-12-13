//! The app's building blocks, shared by every view so spacing, sizes, wording and behaviour match:
//! the view header, empty / loading / error states, the prompt box, layer and head pickers, stat
//! chips and key–value pairs, the legend, the "Open in…" menu and glossary terms in running text.

pub mod act;
pub mod ask;
pub mod header;
pub mod help;
pub mod learn;
mod open_in;
mod pickers;
mod prompt;
pub mod remote;
mod states;
mod stats;
pub mod terms;
pub mod client_tokens;
pub mod tokens;
pub mod table;
pub mod playback;
pub mod recorder;

pub use header::{header, header_actions};
pub use open_in::{open_in_menu, width as open_in_width, OpenIn};
pub use pickers::{head_picker, layer_slider, segmented, segmented_fit, segmented_width};
pub use prompt::prompt_box;
pub use states::{empty, error, error_retry, need_engine, working};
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

    ui.canvas.fill_round_rect(r, 6.0, t.wash);
    ui.canvas.stroke_round_rect(r, 6.0, 1.0, t.border.with_alpha(0.55));

    let r_simple = ui.at(r, 2.0, sw, r.y + 2.0, inner_h);
    let r_adv = ui.at(r, 2.0 + sw, aw, r.y + 2.0, inner_h);

    let (active_r, inactive_r) = if *advanced { (r_adv, r_simple) } else { (r_simple, r_adv) };
    if ui.hover(inactive_r) {
        ui.canvas.fill_round_rect(inactive_r, 5.0, t.wash);
    }
    ui.canvas.fill_round_rect(active_r, 5.0, t.surface);
    ui.canvas.stroke_round_rect(active_r, 5.0, 1.0, t.border);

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
        ui.tooltip(r, crate::lang::tr("Switch the whole app between Simple (calm, essential tools) and Advanced (all 92 pro views & controls)"));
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
        t.series.with_alpha(0.16)
    } else if hov {
        t.wash
    } else {
        t.surface
    };
    let border = if active {
        t.series.with_alpha(0.65)
    } else if hov {
        t.axis
    } else {
        t.border
    };
    ui.canvas.fill_round_rect(r, 6.0, bg);
    ui.canvas.stroke_round_rect(r, 6.0, 1.0, border);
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
