//! Choosing a layer, a head, or one of a few options. The layer and head pickers read and write
//! the shared selection, so every view is on the same layer.

use crate::lang::{tr, trf};

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui};

use crate::workspace::Workspace;

/// Natural width of a translated `segmented` control.
pub fn segmented_width(ui: &mut Ui, options: &[&'static str]) -> f32 {
    options.iter().map(|o| ui.text_width(&tr(o), 12.5, Font::Medium) + 22.0).sum::<f32>() + 4.0
}

/// `Ui::segmented` with the options translated. The row grows when the words need more room
/// than it was given (towards the trailing side).
pub fn segmented(ui: &mut Ui, r: Rect, options: &[&'static str], chosen: usize) -> Option<usize> {
    let words: Vec<String> = options.iter().map(|o| tr(o)).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let need: f32 = words.iter().map(|w| ui.text_width(w, 12.5, Font::Medium) + 22.0).sum::<f32>() + 4.0;
    let w = r.w.max(need);
    let r = if ui.state.rtl { Rect::new(r.right() - w, r.y, w, r.h) } else { Rect::new(r.x, r.y, w, r.h) };
    ui.segmented(r, &words, chosen)
}

/// `Ui::segmented` with the options translated, constrained strictly within `r` so it never
/// overflows into neighbouring controls on narrow windows.
pub fn segmented_fit(ui: &mut Ui, r: Rect, options: &[&'static str], chosen: usize) -> Option<usize> {
    let words: Vec<String> = options.iter().map(|o| tr(o)).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    ui.segmented(r, &words, chosen)
}

/// `segmented` for a row that may be narrower than its words: it then scrolls sideways.
pub fn segmented_strip(ui: &mut Ui, wid: &str, r: Rect, options: &[&'static str], chosen: usize) -> Option<usize> {
    let need = segmented_width(ui, options);
    if need <= r.w {
        return segmented(ui, r, options, chosen);
    }
    let page = ui.theme.page;
    let mut hit = None;
    super::hstrip(ui, id(wid), r, need, page, |ui, view, scroll| {
        let row = ui.at(view, -scroll, need, view.y, view.h);
        hit = segmented(ui, row, options, chosen);
    });
    hit
}

/// "Layer N" and a slider over `count` layers, bound to the shared layer (`fallback` when none is
/// chosen yet). Returns the layer shown.
pub fn layer_slider(ui: &mut Ui, r: Rect, wid: &str, ws: &mut Workspace, count: usize, fallback: usize) -> usize {
    let t = ui.theme.clone();
    if count == 0 {
        return 0;
    }
    let li = ws.layer_in(count).unwrap_or(fallback.min(count - 1));
    let label = trf("Layer {}", &[&li]);
    let lw = (ui.text_width(&label, 13.5, Font::Bold) + 14.0).max(90.0);
    ui.label(ui.at(r, 0.0, lw, r.y, r.h), &label, 13.5, Font::Bold, t.ink);
    let mut v = li as f32;
    let sw = (r.w - lw - 10.0).clamp(60.0, 500.0);
    if ui.slider(id(wid), ui.at(r, lw, sw, r.y + (r.h - 22.0) / 2.0, 22.0), &mut v, 0.0, (count - 1) as f32) || v.round() as usize != li {
        ws.layer = Some((v.round() as usize).min(count - 1));
    }
    ws.layer_in(count).unwrap_or(li)
}

/// A drop-down of `count` heads bound to the shared head. Returns the head shown.
pub fn head_picker(ui: &mut Ui, r: Rect, wid: &str, ws: &mut Workspace, count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    let h = ws.head.unwrap_or(0).min(count - 1);
    let options: Vec<String> = (0..count).map(|i| trf("head {}", &[&i])).collect();
    if let Some(i) = ui.dropdown(id(wid), r, &options, h) {
        ws.head = Some(i);
        return i;
    }
    h
}
