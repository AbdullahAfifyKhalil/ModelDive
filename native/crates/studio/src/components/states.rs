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
    let card = Rect::new(r.x, r.y, r.w.min(560.0), 120.0);
    let card = ui.at(r, 0.0, card.w, card.y, card.h);
    ui.card(card);
    match m.engine_state() {
        EngineState::Loading(k, msg) => {
            ui.label(Rect::new(card.x + 20.0, card.y + 18.0, card.w - 40.0, 22.0), &tr("Preparing the engine"), 15.0, Font::Bold, t.ink);
            ui.label(Rect::new(card.x + 20.0, card.y + 46.0, card.w - 40.0, 20.0), &msg, 13.0, Font::Regular, t.ink2);
            ui.progress(Rect::new(card.x + 20.0, card.y + 82.0, card.w - 40.0, 6.0), k);
            ui.state.animating = true;
        }
        EngineState::Failed(e) if e == tr("Cancelled") || e == "Cancelled" => {
            // Loading was cancelled (jobs popover): offer to start again.
            ui.label(Rect::new(card.x + 20.0, card.y + 18.0, card.w - 40.0, 22.0), &tr("Loading was cancelled"), 15.0, Font::Bold, t.ink);
            let again = tr("Load again");
            let w = ui.button_width(&again);
            if ui.button(ui.at(card.inset(20.0), 0.0, w, card.y + 60.0, 32.0), &again, modeldive_ui::ButtonKind::Primary) {
                m.engine = None;
            }
        }
        EngineState::Failed(e) => {
            ui.label(Rect::new(card.x + 20.0, card.y + 18.0, card.w - 40.0, 22.0), &tr("This model cannot run here"), 15.0, Font::Bold, t.critical);
            ui.paragraph(Rect::new(card.x + 20.0, card.y + 48.0, card.w - 40.0, 60.0), &e, 13.0, Font::Regular, t.ink2);
        }
        _ => {}
    }
    None
}

/// Message shown when a view has nothing to show (yet, or for this kind of model).
pub fn empty(ui: &mut Ui, r: Rect, title: &str, body: &str) {
    let t = ui.theme.clone();
    page_ask(ui, r);
    let card_w = r.w.min(580.0);
    let text_w = (card_w - 44.0).max(120.0);
    let body_h = ui.paragraph_height(text_w, body, 13.0, Font::Regular);
    let card_h = (68.0 + body_h).max(100.0).min(r.h.max(100.0));
    let card = ui.at(r, 0.0, card_w, r.y, card_h);
    ui.card(card);
    ui.label(Rect::new(card.x + 22.0, card.y + 18.0, text_w, 22.0), title, 15.0, Font::Bold, t.ink);
    ui.paragraph(Rect::new(card.x + 22.0, card.y + 46.0, text_w, body_h + 8.0), body, 13.0, Font::Regular, t.ink2);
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
    page_ask(ui, r);
    // The same height as before the Ask button (callers lay out below it).
    let card = ui.at(r, 0.0, r.w.min(640.0), r.y, if retry { 124.0 } else { 90.0 });
    ui.card(card);
    let aw = super::ask::why_width(ui).min(card.w * 0.5);
    ui.label(ui.at(card, 20.0, card.w - aw - 50.0, card.y + 14.0, 22.0), &tr("That did not work"), 14.0, Font::Bold, t.critical);
    super::ask::why_failed(ui, ui.at(card, card.w - aw - 14.0, aw, card.y + 10.0, 26.0), e, "");
    ui.paragraph(Rect::new(card.x + 20.0, card.y + 42.0, card.w - 40.0, 44.0), e, 12.5, Font::Regular, t.ink2);
    if !retry {
        return false;
    }
    let label = tr("Try again");
    let w = ui.button_width(&label).max(96.0);
    ui.button(ui.at(card, 20.0, w, card.bottom() - 42.0, 28.0), &label, ButtonKind::Normal)
}

/// The page's "Ask AI" for the states that fill a view (loading, empty, error): at the trailing
/// end of the first row, when the card leaves room for it.
pub fn page_ask(ui: &mut Ui, r: Rect) {
    if r.w > 760.0 && !super::header::ask_drawn() {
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
