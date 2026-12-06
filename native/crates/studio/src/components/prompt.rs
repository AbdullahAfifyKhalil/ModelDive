//! The one-line prompt with its Run button that the "look inside" views share. It is bound to the
//! shared prompt: what is typed here is the prompt in every other view.

use crate::lang::tr;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Ui};

use crate::workspace::{PromptSync, Workspace};

/// A prompt field with a Run button, kept in step with the workspace. `field` is the field's id and
/// the button's label. Returns true when the user asks to run, or when the prompt was changed in
/// another view (so the result follows it).
pub fn prompt_box(ui: &mut Ui, r: Rect, field: (&str, &str), ws: &mut Workspace, sync: &mut PromptSync, text: &mut String, running: bool) -> bool {
    let (wid, label) = field;
    let from_elsewhere = sync.pull(ws, text);
    let bw = ui.button_width(label).max(110.0);
    let (button, field) = ui.trail(r, bw);
    let field = if ui.state.rtl { field.pad(10.0, 0.0, 0.0, 0.0) } else { field.pad(0.0, 0.0, 10.0, 0.0) };
    modeldive_ui::audit::bind("run");
    let enter = ui.text_field(id(wid), field, text, &tr("A prompt to look at"));
    sync.push(ws, text);
    if running {
        ui.spinner(button.x + button.w / 2.0, button.y + button.h / 2.0, 8.0);
        return false;
    }
    modeldive_ui::audit::bind("run");
    ((ui.button(button, label, ButtonKind::Primary) || enter) && !text.trim().is_empty()) || (from_elsewhere && !text.trim().is_empty())
}
