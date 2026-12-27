//! Controls that are view actions: a view draws its button, drop-down, tabs, checkbox or slider
//! through these, naming the action it does, so the control and the action share one
//! definition (the name must be one the view's `actions()` declares). The widget library records
//! the binding; `tests/actions_audit.rs` checks every control of the views in `BOUND_VIEWS`.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{audit, ButtonKind, Ui};

/// Views whose every control goes through this helper (the guard checks them).
pub const BOUND_VIEWS: &[&str] = &["Hardware", "Tokenizer", "Perplexity", "Chat", "Live", "State", "Tensors", "Health", "Embeddings", "Logit lens", "Attention", "Attribution", "What it relies on", "Routing", "Patching", "Steering", "Algorithms", "Guided investigations", "Paper mode", "Memorisation & privacy", "Probes", "Model card", "Thought timeline", "How it learns", "Experts", "Mindbreaker"];

pub fn button(ui: &mut Ui, action: &'static str, r: Rect, label: &str, kind: ButtonKind) -> bool {
    audit::bind(action);
    ui.button(r, label, kind)
}

pub fn button_enabled(ui: &mut Ui, action: &'static str, r: Rect, label: &str, kind: ButtonKind, enabled: bool) -> bool {
    audit::bind(action);
    ui.button_enabled(r, label, kind, enabled)
}

pub fn dropdown(ui: &mut Ui, action: &'static str, wid: u64, r: Rect, options: &[String], chosen: usize) -> Option<usize> {
    audit::bind(action);
    ui.dropdown(wid, r, options, chosen)
}

pub fn tabs(ui: &mut Ui, action: &'static str, r: Rect, options: &[&str], chosen: usize) -> Option<usize> {
    audit::bind(action);
    ui.segmented(r, options, chosen)
}

pub fn checkbox(ui: &mut Ui, action: &'static str, r: Rect, label: &str, on: &mut bool) -> bool {
    audit::bind(action);
    ui.checkbox(r, label, on)
}

pub fn slider(ui: &mut Ui, action: &'static str, wid: u64, r: Rect, value: &mut f32, lo: f32, hi: f32) -> bool {
    audit::bind(action);
    ui.slider(wid, r, value, lo, hi)
}

pub fn text_field(ui: &mut Ui, action: &'static str, wid: u64, r: Rect, value: &mut String, placeholder: &str) -> bool {
    audit::bind(action);
    ui.text_field(wid, r, value, placeholder)
}

pub fn text_area(ui: &mut Ui, action: &'static str, wid: u64, r: Rect, value: &mut String, placeholder: &str) -> bool {
    audit::bind(action);
    ui.text_area(wid, r, value, placeholder)
}
