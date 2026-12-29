//! What a view shows when it has nothing yet, is working, or failed.

use crate::lang::tr;
use std::sync::Arc;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::{Ctx, Engine, EngineState};

/// The engine, or a card saying why it is not ready yet.
pub fn need_engine(ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Option<Arc<Engine>> {
    if super::remote::run_choice(ui, ctx, r) {
        return None;
    }
    let m = ctx.model.as_mut()?;
    let e = m.engine();
    if e.is_some() {
        return e;
    }
    let t = ui.theme.clone();
    page_ask(ui, r);
    let card = ui.at(r, 0.0, r.w.min(560.0), r.y, 112.0);
    let bar_x = if ui.state.rtl { card.right() - 2.5 } else { card.x };
    match m.engine_state() {
        EngineState::Loading(k, msg) => {
            ui.canvas.fill_round_rect(Rect::new(bar_x, card.y + 8.0, 2.5, 76.0), 1.5, t.series);
            ui.label(Rect::new(card.x + 16.0, card.y + 8.0, card.w - 32.0, 22.0), &tr("Preparing the engine"), 15.0, Font::Bold, t.ink);
            ui.label(Rect::new(card.x + 16.0, card.y + 34.0, card.w - 32.0, 20.0), &msg, 13.0, Font::Regular, t.ink2);
            ui.progress(Rect::new(card.x + 16.0, card.y + 66.0, (card.w - 32.0).min(360.0), 5.0), k);
            ui.state.animating = true;
        }
        EngineState::Failed(e) if e == tr("Cancelled") || e == "Cancelled" => {
            // Loading was cancelled (jobs popover): offer to start again.
            ui.canvas.fill_round_rect(Rect::new(bar_x, card.y + 8.0, 2.5, 72.0), 1.5, t.muted);
            ui.label(Rect::new(card.x + 16.0, card.y + 8.0, card.w - 32.0, 22.0), &tr("Loading was cancelled"), 15.0, Font::Bold, t.ink);
            let again = tr("Load again");
            let w = ui.button_width(&again);
            if ui.button(ui.at(card.inset(16.0), 0.0, w, card.y + 44.0, 32.0), &again, modeldive_ui::ButtonKind::Primary) {
                m.engine = None;
            }
        }
        EngineState::Failed(e) => {
            ui.canvas.fill_round_rect(Rect::new(bar_x, card.y + 8.0, 2.5, 72.0), 1.5, t.critical);
            ui.label(Rect::new(card.x + 16.0, card.y + 8.0, card.w - 32.0, 22.0), &tr("This model cannot run here"), 15.0, Font::Bold, t.critical);
            ui.paragraph(Rect::new(card.x + 16.0, card.y + 36.0, card.w - 32.0, 60.0), &e, 13.0, Font::Regular, t.ink2);
        }
        _ => {}
    }
    None
}

/// Message shown when a view has nothing to show (yet, or for this kind of model) — open directly on the canvas.
pub fn empty(ui: &mut Ui, r: Rect, title: &str, body: &str) {
    let t = ui.theme.clone();
    page_ask(ui, r);
    let text_w = r.w.clamp(120.0, 560.0);
    let body_h = ui.paragraph_height(text_w, body, 13.0, Font::Regular);
    let box_r = ui.at(r, 0.0, text_w, r.y + 4.0, (54.0 + body_h).min(r.h.max(80.0)));
    ui.label(Rect::new(box_r.x, box_r.y, text_w, 22.0), title, 15.0, Font::Bold, t.ink);
    ui.paragraph(Rect::new(box_r.x, box_r.y + 26.0, text_w, body_h + 8.0), body, 13.0, Font::Regular, t.muted);
}

/// `empty` with the one press that fills it; true when it is pressed.
pub fn empty_button(ui: &mut Ui, r: Rect, title: &str, body: &str, button: &str) -> bool {
    empty(ui, r, title, body);
    let text_w = r.w.clamp(120.0, 560.0);
    let h = ui.paragraph_height(text_w, body, 13.0, Font::Regular);
    let w = ui.button_width(button).max(120.0);
    ui.button(ui.at(r, 0.0, w, r.y + 44.0 + h, 34.0), button, modeldive_ui::ButtonKind::Primary)
}

/// A failure, in words.
pub fn error(ui: &mut Ui, r: Rect, e: &str) {
    error_card(ui, r, e, false);
}

/// A failure with a Retry button; true when it is clicked.
pub fn error_retry(ui: &mut Ui, r: Rect, e: &str) -> bool {
    error_card(ui, r, e, true)
}

fn error_card(ui: &mut Ui, r: Rect, e: &str, retry: bool) -> bool {
    let t = ui.theme.clone();
    page_ask_beside(ui, r, 640.0);
    // The same height as before the Ask button (callers lay out below it).
    let card = ui.at(r, 0.0, r.w.min(640.0), r.y, if retry { 116.0 } else { 84.0 });
    let bar_x = if ui.state.rtl { card.right() - 2.5 } else { card.x };
    ui.canvas.fill_round_rect(Rect::new(bar_x, card.y + 8.0, 2.5, (card.h - 16.0).max(28.0)), 1.5, t.critical);
    let aw = super::ask::why_width(ui).min(card.w * 0.5);
    ui.label(ui.at(card, 16.0, card.w - aw - 36.0, card.y + 8.0, 22.0), &tr("That did not work"), 14.0, Font::Bold, t.critical);
    super::ask::why_failed(ui, ui.at(card, card.w - aw - 8.0, aw, card.y + 6.0, 26.0), e, "");
    ui.paragraph(Rect::new(card.x + 16.0, card.y + 34.0, card.w - 32.0, 44.0), e, 12.5, Font::Regular, t.ink2);
    if !retry {
        return false;
    }
    let label = tr("Try again");
    let w = ui.button_width(&label).max(96.0);
    ui.button(ui.at(card, 16.0, w, card.bottom() - 34.0, 28.0), &label, ButtonKind::Normal)
}

/// The page's "Ask AI" for the states that fill a view (loading, empty, error): at the trailing
/// end of the first row, when the card leaves room for it.
pub fn page_ask(ui: &mut Ui, r: Rect) {
    page_ask_beside(ui, r, 80.0);
}

/// `page_ask` beside a card `card` wide: left out where the two would touch.
pub fn page_ask_beside(ui: &mut Ui, r: Rect, card: f32) {
    // "Explain this" brings the rest of the header's row with it (Show me, Results, Why).
    if r.w > card + 420.0 && !super::header::ask_drawn() {
        super::header::ask_chip(ui, Rect::new(r.x, r.y, r.w, 28.0));
    }
}

/// A spinner and what is happening, with progress when it is known.
pub fn working(ui: &mut Ui, r: Rect, message: &str, k: f32) {
    let t = ui.theme.clone();
    page_ask(ui, r);
    ui.spinner(if ui.state.rtl { r.right() - 12.0 } else { r.x + 12.0 }, r.y + 14.0, 8.0);
    ui.label(ui.at(r, 30.0, (r.w - 160.0).max(120.0), r.y + 2.0, 24.0), message, 13.0, Font::Regular, t.ink2);
    if k > 0.0 {
        ui.progress(ui.at(r, 30.0, (r.w - 30.0).min(320.0), r.y + 30.0, 4.0), k);
    }
}
