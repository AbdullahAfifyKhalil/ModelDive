//! "Practice data": the built-in sets offered beside a file field, one press each.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use crate::components::{pill_width, small_pill};
use crate::lang::{tr, trf};
use crate::practice_data;

/// A caption and a pill for each set that is for one of `uses`, wrapped to the width. Returns the
/// chosen file's path (written to the data folder) and the height drawn.
pub fn row(ui: &mut Ui, r: Rect, uses: &[&str]) -> (Option<Result<String, String>>, f32) {
    let muted = ui.theme.muted;
    let caption = tr("Practice data");
    let cw = ui.text_width(&caption, 11.0, Font::Medium) + 10.0;
    ui.label(ui.at(r, 0.0, cw, r.y + 4.0, 16.0), &caption, 11.0, Font::Medium, muted);
    let (mut x, mut y, mut chosen) = (cw, r.y, None);
    for p in practice_data::ALL.iter().filter(|p| p.uses.iter().any(|u| uses.contains(u))) {
        let label = tr(p.title);
        let w = pill_width(ui, &label).min(r.w);
        if x > 0.0 && x + w > r.w {
            (x, y) = (0.0, y + 28.0);
        }
        if small_pill(ui, ui.at(r, x, w, y, 24.0), &label, false, Some(&tr(p.about))) {
            chosen = Some(practice_data::path(p.name).map(|p| p.to_string_lossy().to_string()).map_err(|e| trf("The practice data could not be written: {}", &[&e])));
        }
        x += w + 6.0;
    }
    (chosen, y + 28.0 - r.y)
}
