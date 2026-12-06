//! "Ask the assistant" about one thing: a small "✦ Ask" pill beside an item (a health problem, a
//! history row, a glossary term, a token, a generated output…) or a button on an error. A click
//! leaves a request the shell turns into a prefilled question with the item's data attached
//! (and, when asked for, the view's context too).

use crate::lang::tr;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Cursor, Font, Ui};

/// A question about an item: (question, attachment label, attachment data, add the view's context).
pub type Request = (String, String, String, bool);

thread_local! {
    static REQ: std::cell::RefCell<Option<Request>> = const { std::cell::RefCell::new(None) };
}

/// Leave a request for the shell (the last one in a frame wins).
pub fn request(question: &str, label: &str, data: &str, with_view: bool) {
    REQ.with(|c| *c.borrow_mut() = Some((question.to_string(), label.to_string(), data.to_string(), with_view)));
}

/// The request left this frame (read once, by the shell).
pub fn take() -> Option<Request> {
    REQ.with(|c| c.borrow_mut().take())
}

/// Width of the pill.
pub fn width(ui: &mut Ui) -> f32 {
    ui.text_width(&format!("✦ {}", tr("Ask")), 11.5, Font::Medium) + 16.0
}

/// A "✦ Ask" pill at `r`; a click asks `question` about the item. True when clicked.
pub fn pill(ui: &mut Ui, r: Rect, question: &str, label: &str, data: &str) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(r);
    ui.canvas.fill_round_rect(r, 6.0, t.series.with_alpha(if hover { 0.22 } else { 0.1 }));
    ui.label_center(r, &format!("✦ {}", tr("Ask")), 11.5, Font::Medium, t.series_strong);
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    ui.tooltip(r, tr("Ask the assistant about this (it gets the item's data)"));
    let hit = ui.clicked(r);
    if hit {
        request(question, label, data, false);
    }
    hit
}

/// A button "✦ Ask why this failed" at `r` for an error; the view's context goes along.
pub fn why_failed(ui: &mut Ui, r: Rect, error: &str, what: &str) -> bool {
    let label = format!("✦ {}", tr("Ask why this failed"));
    let hit = ui.button(r, &label, modeldive_ui::ButtonKind::Normal);
    if hit {
        let data = if what.is_empty() { format!("error: {error}") } else { format!("{what}\nerror: {error}") };
        request(&tr("Why did this fail, and how can I fix it?"), &tr("error"), &data, true);
    }
    hit
}

/// Width of the "Ask why this failed" button.
pub fn why_width(ui: &mut Ui) -> f32 {
    ui.button_width(&format!("✦ {}", tr("Ask why this failed")))
}
