//! The title and line under it that open every view, with optional action buttons on the
//! trailing side, and an "Ask AI" button that opens the assistant about the view (the shell
//! attaches the view's context). Glossary terms in the line under the title are underlined
//! and explained.

use crate::lang::tr;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Cursor, Font, Ui};

thread_local! {
    static ASKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ASK_RECT: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static DRAWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CURRENT_VIEW: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// The shell calls this before a view draws; `ask_drawn` then says whether the view showed an
/// "Ask AI" entry (the guard test renders every view and checks it).
pub fn begin_view() {
    DRAWN.with(|c| c.set(false));
    CURRENT_VIEW.with(|c| c.set(None));
}

/// Variant of `begin_view` that records the canonical view name so `ⓘ` help guides resolve
/// accurately across all 25 UI languages and renamed display titles.
pub fn begin_view_named(name: &'static str) {
    DRAWN.with(|c| c.set(false));
    CURRENT_VIEW.with(|c| c.set(Some(name)));
}

/// Did the view drawn since `begin_view` show the "Ask AI" button?
pub fn ask_drawn() -> bool {
    DRAWN.with(|c| c.get())
}

/// The shared "Ask AI" button at the trailing end of a toolbar row `r` (views without the page
/// header put it in their own toolbar). Returns the row without the button.
pub fn ask_chip(ui: &mut Ui, r: Rect) -> Rect {
    // One per view: a view that nests another part with its own chip shows it once.
    if ask_drawn() {
        return r;
    }
    let t = ui.theme.clone();
    let ask = format!("✦ {}", tr("Explain this"));
    let aw = ui.text_width(&ask, 12.0, Font::Medium) + 20.0;
    let h = r.h.min(26.0);
    let b = ui.at(r, r.w - aw, aw, r.y + (r.h - h) / 2.0, h);
    let hover = ui.hover(b);
    if hover {
        ui.canvas.fill_round_rect(b, 6.0, t.series.with_alpha(0.14));
        ui.set_cursor(Cursor::Hand);
    }
    ui.label_center(b, &ask, 12.0, Font::Medium, if hover { t.series_strong } else { t.muted });
    if hover {
        ui.tooltip(b, tr("Ask the assistant about this view (it gets what the view shows)"));
    }
    ASK_RECT.with(|c| c.set(Some(b)));
    DRAWN.with(|c| c.set(true));
    if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &ask, false) {
        ASKED.with(|c| c.set(true));
    }
    let rest = ui.at(r, 0.0, (r.w - aw - 8.0).max(0.0), r.y, r.h);
    // Beside it: the ideas behind the view.
    match CURRENT_VIEW.with(|c| c.get()) {
        Some(v) => super::why::chip(ui, rest, v),
        None => rest,
    }
}

/// Was a header's "Ask AI" clicked this frame? (Read once, by the shell.)
pub fn take_ask() -> bool {
    ASKED.with(|c| c.replace(false))
}

/// Where the last header drew its "Ask AI" button (scripted flows).
pub fn ask_rect() -> Option<Rect> {
    ASK_RECT.with(|c| c.get())
}

/// The page title and a line under it; returns the area below.
pub fn header(ui: &mut Ui, r: Rect, title: &str, subtitle: &str) -> Rect {
    header_actions(ui, r, title, subtitle, &[]).0
}

/// `header` with buttons beside the title (trailing side); returns the area below and the index of
/// a button clicked this frame.
pub fn header_actions(ui: &mut Ui, r: Rect, title: &str, subtitle: &str, actions: &[String]) -> (Rect, Option<usize>) {
    header_bound(ui, r, title, subtitle, actions, &[])
}

/// `header_actions` whose buttons are view actions (`components::act`): `binds[i]` is the action
/// of `actions[i]`.
pub fn header_bound(ui: &mut Ui, r: Rect, title: &str, subtitle: &str, actions: &[String], binds: &[&'static str]) -> (Rect, Option<usize>) {
    let t = ui.theme.clone();
    let mut clicked = None;
    // "Ask AI" first, at the trailing edge.
    let rest = ask_chip(ui, Rect::new(r.x, r.y - 2.0, r.w, 28.0));
    let mut used = r.w - rest.w;
    for (i, a) in actions.iter().enumerate() {
        let w = ui.button_width(a).max(88.0);
        let b = ui.at(r, r.w - used - w, w, r.y - 2.0, 28.0);
        if let Some(name) = binds.get(i) {
            modeldive_ui::audit::bind(name);
        }
        if ui.button(b, a, ButtonKind::Ghost) {
            clicked = Some(i);
        }
        used += w + 6.0;
    }
    let title_w = ui.text_width(title, 20.5, Font::Bold);
    let max_title_w = (r.w - used - 26.0).max(80.0);
    ui.label(ui.at(r, 0.0, max_title_w, r.y, 26.0), title, 20.5, Font::Bold, t.ink);
    let info_x = title_w.min(max_title_w) + 8.0;
    if info_x + 18.0 < r.w - used {
        let ir = ui.at(r, info_x, 16.0, r.y + 5.0, 16.0);
        let canonical = CURRENT_VIEW.with(|c| c.get()).unwrap_or(title);
        crate::components::help::info(ui, ir, title, || crate::components::help::view_guide(canonical, subtitle));
    }
    let h = if subtitle.is_empty() { 0.0 } else { super::terms::paragraph(ui, ui.at(r, 0.0, r.w.min(860.0), r.y + 30.0, 40.0), subtitle, 13.0, Font::Regular, t.ink2) };
    let div_y = r.y + 34.0 + h + 8.0;
    ui.canvas.fill_rect(Rect::new(r.x, div_y, r.w, 1.0), t.border.with_alpha(0.5));
    (r.pad(0.0, 34.0 + h + 20.0, 0.0, 0.0), clicked)
}
