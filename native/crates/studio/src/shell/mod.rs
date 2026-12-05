//! The window around the views: top bar, sidebar, status bar, command palette, welcome page and
//! the app-wide shortcuts. Every part works through the `View` trait, never on a particular view.

pub mod history;
pub mod hub;
pub mod icons;
pub mod kaggle;
pub mod palette;
pub mod sidebar;
mod statusbar;
mod topbar;
pub mod tour;
mod welcome;
pub mod ask;
mod crash_notice;

use modeldive_ui::Ui;

use crate::Studio;

impl Studio {
    /// ⌘[ / ⌘] back and forward, ⌘K the command palette, ⌘, Settings.
    pub(crate) fn shortcuts(&mut self, ui: &mut Ui) {
        if ui.input.command_key('k') {
            self.palette.toggle(ui);
            return;
        }
        if self.modal_open() {
            return;
        }
        if ui.input.command_key('[') {
            self.back();
        }
        if ui.input.command_key(']') {
            self.forward();
        }
        if ui.input.command_key(',') {
            self.go(crate::workspace::Target { view: "Settings".into(), ..Default::default() });
        }
    }
}
