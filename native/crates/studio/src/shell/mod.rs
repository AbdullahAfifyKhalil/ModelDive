//! The window around the views: top bar, sidebar, status bar, command palette, welcome page and
//! the app-wide shortcuts. Every part works through the `View` trait, never on a particular view.

pub mod history;
pub mod hub;
pub mod icons;
pub mod intro;
pub mod kaggle;
pub mod palette;
pub mod port;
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
    /// ⌘[ / ⌘] back and forward, ⌘K the command palette, ⌘, Settings, ⇧⌘I / ⇧⌘E Import & Export.
    pub(crate) fn shortcuts(&mut self, ui: &mut Ui) {
        if self.intro.active {
            return;
        }
        if ui.input.command_key('k') {
            self.palette.toggle(ui);
            return;
        }
        if ui.input.command_shift_key('i') {
            self.port.show(port::Tab::Import);
            return;
        }
        if ui.input.command_shift_key('e') {
            self.port.show(port::Tab::Export);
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
