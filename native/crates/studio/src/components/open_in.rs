//! "Open in…": the one way to take a selection (a tensor, a layer and head, a token, a prompt, a
//! dataset row) to another view. A small button opens a list of views; right-clicking the item
//! itself opens the same list at the pointer.

use crate::lang::tr;

use modeldive_ui::canvas::Rect;
use modeldive_ui::ui::Popup;
use modeldive_ui::{Cursor, Font, Ui};

use crate::workspace::Target;
use crate::Ctx;

/// A view to offer (its English name) and what to carry there.
pub type OpenIn = (&'static str, Target);

/// An "Open in ▾" button at `r` (and a right-click menu on `item`, when given). Choosing a view
/// calls `ctx.open_in`. Returns true when a view was chosen.
pub fn open_in_menu(ui: &mut Ui, ctx: &mut Ctx, r: Rect, item: Option<Rect>, wid: u64, choices: &[OpenIn]) -> bool {
    // Only views that apply to the open model are offered.
    // "Ask the assistant" carries the item (from the first choice's target) to the assistant.
    let about = choices.first().map(|(_, t)| t.clone());
    let choices: Vec<&OpenIn> = choices.iter().filter(|(v, _)| ctx.views_here.is_empty() || ctx.views_here.contains(v)).collect();
    if choices.is_empty() && about.is_none() {
        return false;
    }
    let t = ui.theme.clone();
    let label = tr("Open in…");
    let hover = ui.hover(r);
    ui.canvas.fill_round_rect(r, 6.0, if hover { t.wash.mix(t.ink, 0.06) } else { t.wash });
    ui.label_center(r, &label, 11.5, Font::Medium, t.series_strong);
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    let mut names: Vec<String> = choices.iter().map(|(v, _)| tr_view(v)).collect();
    if about.is_some() {
        names.push(format!("✦ {}", tr("Ask the assistant")));
    }
    if ui.state.popup.as_ref().is_some_and(|p| p.wid == wid) {
        ui.state.popup_alive = true;
    }
    let open = |ui: &mut Ui, at: Rect| {
        let w = names.iter().map(|o| ui.text_width(o, 13.0, Font::Regular) + 40.0).fold(at.w.max(160.0), f32::max).min(360.0);
        let h = names.len() as f32 * 28.0 + 8.0;
        let (cw, ch) = ui.canvas.size();
        let x = if ui.state.rtl { (at.right() - w).max(4.0) } else { at.x.min(cw - w - 4.0) };
        let y = if at.bottom() + 4.0 + h > ch - 8.0 { at.y - 4.0 - h } else { at.bottom() + 4.0 };
        ui.state.popup = Some(Popup { wid, rect: Rect::new(x, y, w, h), options: names.clone(), chosen: usize::MAX, fresh: true, offset: 0.0 });
        ui.state.popup_alive = true;
    };
    if ui.clicked(r) {
        open(ui, r);
    } else if let Some(item) = item.filter(|i| ui.input.right && ui.hover(*i)) {
        let (mx, my) = ui.input.mouse;
        let _ = item;
        open(ui, Rect::new(mx, my, 1.0, 1.0));
    }
    match ui.state.picked {
        Some((w, i)) if w == wid => {
            ui.state.picked = None;
            if let Some((view, target)) = choices.get(i).copied() {
                ctx.open_in(view, target.clone());
                return true;
            }
            if let (true, Some(t)) = (i == choices.len(), about.as_ref()) {
                let (label, data) = describe(t);
                ctx.ask_draft = Some((tr("Explain this:"), Some((label, data))));
                return true;
            }
            false
        }
        _ => false,
    }
}

/// A short label and the data the assistant gets for a selected item.
pub fn describe(t: &Target) -> (String, String) {
    let mut parts: Vec<String> = Vec::new();
    let mut data: Vec<String> = Vec::new();
    if let Some(n) = &t.tensor {
        parts.push(format!("{} {n}", tr("tensor")));
        data.push(format!("tensor: {n}"));
    }
    if let Some(l) = t.layer {
        parts.push(crate::lang::trf("layer {}", &[&l]));
        data.push(format!("layer: {l}"));
    }
    if let Some(h) = t.head {
        parts.push(crate::lang::trf("head {}", &[&h]));
        data.push(format!("head: {h}"));
    }
    if let Some(k) = t.token {
        parts.push(crate::lang::trf("token {}", &[&k]));
        data.push(format!("token position: {k}"));
    }
    if let (Some(d), Some(r)) = (&t.dataset, t.row) {
        parts.push(crate::lang::trf("row {}", &[&r]));
        data.push(format!("dataset: {d}, row {r}"));
    }
    if let Some(p) = &t.prompt {
        if parts.is_empty() {
            parts.push(format!("“{}”", p.chars().take(40).collect::<String>()));
        }
        data.push(format!("prompt: {p}"));
    }
    if let Some(f) = &t.file {
        data.push(format!("file: {f}"));
    }
    if let Some(a) = &t.about {
        if t.prompt.is_some() && a.starts_with("A wrong benchmark answer") {
            parts.insert(0, tr("wrong answer"));
        }
        data.push(a.clone());
    }
    let label = if parts.is_empty() { tr("selection") } else { parts.join(" · ") };
    (label, data.join("\n"))
}

/// A view's user-facing display name in the user's language.
fn tr_view(name: &str) -> String {
    crate::lang::tr_dyn(crate::shell::sidebar::display_name(name))
}

/// Width of the "Open in…" button.
pub fn width(ui: &mut Ui) -> f32 {
    ui.text_width(&tr("Open in…"), 11.5, Font::Medium) + 18.0
}
