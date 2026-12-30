//! Every page flat or in space: the switch "2-D | 3-D" of the top bar.
//!
//! A page that draws a 3-D stage of its own (`Scene3d`) is shown flat by looking at the same
//! scene straight on from far away, without depth. A page that is flat by nature is shown in
//! space as the scene it gives a headset (`View::scene`, else the room laid out from its data,
//! else the model itself). Nothing is computed twice: both ways show the page's own content.

use std::cell::Cell;
use std::collections::HashMap;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Cursor, Font, Ui};

use crate::lang::tr;

thread_local! {
    static FLAT: Cell<bool> = const { Cell::new(false) };
    static STAGE: Cell<bool> = const { Cell::new(false) };
}

/// Stages drawn from now on look straight on, without depth.
pub fn set_flat(on: bool) {
    FLAT.with(|f| f.set(on));
}

pub fn flat() -> bool {
    FLAT.with(|f| f.get())
}

/// A 3-D stage was drawn (the stage calls this).
pub fn note_stage() {
    STAGE.with(|s| s.set(true));
}

/// Was a 3-D stage drawn since the last call?
pub fn take_stage() -> bool {
    STAGE.with(|s| s.replace(false))
}

/// What the person chose for each page, what each page is by nature, and the stage that shows
/// a flat page in space.
#[derive(Default)]
pub struct Dims {
    choice: HashMap<&'static str, bool>,
    native: HashMap<&'static str, bool>,
    pub stage: Option<crate::views::f3d::Stage>,
}

impl Dims {
    /// Is this page in 3-D by nature (it drew a stage the last time)?
    pub fn native(&self, view: &str) -> bool {
        self.native.get(view).copied().unwrap_or(false)
    }
    pub fn set_native(&mut self, view: &'static str, three: bool) {
        self.native.insert(view, three);
    }
    /// What was chosen for this page, if anything.
    pub fn choice(&self, view: &str) -> Option<bool> {
        // MODELDIVE_DIM=2d|3d shows every page that way (pictures taken from the command line).
        static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let forced = *FORCED.get_or_init(|| std::env::var("MODELDIVE_DIM").ok().map(|v| v.eq_ignore_ascii_case("3d")));
        match forced {
            Some(three) if three != self.native(view) => Some(three),
            Some(_) => None,
            None => self.choice.get(view).copied(),
        }
    }
    /// Is the page shown in 3-D now?
    pub fn three(&self, view: &str) -> bool {
        self.choice(view).unwrap_or(self.native(view))
    }
    pub fn choose(&mut self, view: &'static str, three: bool) {
        // Choosing what the page is anyway is no choice: it follows the page again.
        if three == self.native(view) {
            self.choice.remove(view);
        } else {
            self.choice.insert(view, three);
        }
    }
}

/// How wide the switch is: both sides as wide as the longer of the two words.
pub fn switch_width(ui: &mut Ui) -> f32 {
    let w = ui.text_width(&tr("2-D"), 12.0, Font::Bold).max(ui.text_width(&tr("3-D"), 12.0, Font::Bold));
    ((w + 20.0) * 2.0).max(88.0)
}

/// The switch itself; returns the side pressed.
pub fn switch(ui: &mut Ui, r: Rect, three: bool) -> Option<bool> {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 8.0, t.inset);
    let mut out = None;
    for (k, (label, tip)) in [(tr("2-D"), tr("Show this page flat")), (tr("3-D"), tr("Show this page in space"))].into_iter().enumerate() {
        let half = ui.at(r, k as f32 * r.w / 2.0 + 2.0, r.w / 2.0 - 4.0, r.y + 2.0, r.h - 4.0);
        let on = (k == 1) == three;
        let hover = ui.hover(half);
        if on {
            ui.canvas.fill_round_rect(half, 6.0, t.surface);
        }
        ui.label_center(half, &label, 12.0, if on { Font::Bold } else { Font::Medium }, if on { t.ink } else if hover { t.ink } else { t.muted });
        if hover {
            ui.set_cursor(Cursor::Hand);
            ui.tooltip(half, tip.clone());
        }
        if (ui.clicked(half) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, half, &tip, on)) && !on {
            out = Some(k == 1);
        }
    }
    out
}
