//! The window around the views: top bar, sidebar, status bar, command palette, welcome page and
//! the app-wide shortcuts. Every part works through the `View` trait, never on a particular view.

pub mod film;
pub mod history;
pub mod hub;
pub mod icons;
pub mod intro;
pub mod kaggle;
pub mod onboarding;
pub mod palette;
pub mod port;
pub mod ready_page;
pub mod sidebar;
mod statusbar;
pub(crate) mod topbar;
pub mod guide;
pub mod tour;
pub mod update_ui;
pub(crate) mod welcome;
pub mod workflows;
pub mod ask;
mod crash_notice;

use modeldive_ui::{Key, Ui};

use crate::Studio;

impl Studio {
    /// ⌘[ / ⌘] (or Alt+←/→) back and forward, ⌘Z / ⇧⌘Z (or Ctrl+Y) undo and redo, ⇧⌘H history,
    /// ⌘K command palette, ⌘, Settings, ⇧⌘I / ⇧⌘E Import & Export.
    pub(crate) fn shortcuts(&mut self, ui: &mut Ui) {
        if self.intro.active || self.film.active {
            return;
        }
        let blocking_modal = self.onboarding.open || self.tour.open || self.ctx.update.modal_open;
        if !blocking_modal && ui.input.command_key('k') {
            if !self.palette.open {
                self.close_overlays();
            }
            self.palette.toggle(ui);
            return;
        }
        if !blocking_modal && ui.input.command_shift_key('h') {
            self.toggle_history_topbar();
            return;
        }
        if !blocking_modal && ui.input.command_shift_key('i') {
            self.close_overlays();
            self.port.show(port::Tab::Import);
            return;
        }
        if !blocking_modal && ui.input.command_shift_key('e') {
            self.close_overlays();
            self.port.show(port::Tab::Export);
            return;
        }
        if ui.input.command_shift_key('a') && !self.modal_open() {
            self.set_advanced_layout(!self.ctx.settings.advanced_controls);
            return;
        }
        if self.modal_open() {
            return;
        }
        // App-wide Undo / Redo when no text input is actively focused (focused text fields keep
        // their native per-field text undo/redo inside `Ui::apply_undo_redo`).
        if !self.text_field_focused {
            if ui.input.command_exact_key('z', false) {
                self.undo();
                return;
            }
            if ui.input.command_exact_key('z', true) || (!cfg!(target_os = "macos") && ui.input.command_exact_key('y', false)) {
                self.redo();
                return;
            }
        }
        // Global Paste (⌘V / Ctrl+V when no text field is focused): open a pasted Hugging Face or
        // Kaggle URL, `.modeldive.json` workspace bundle, or local model path directly.
        if ui.state.focus.is_none() {
            if let Some(pasted) = ui.input.paste.as_deref().map(str::trim).filter(|s| !s.is_empty() && !s.contains('\n')) {
                if pasted.starts_with("hf://") || pasted.contains("huggingface.co/") || pasted.contains("hf.co/") {
                    self.open_hub(pasted);
                    return;
                }
                if pasted.starts_with("kaggle://") || pasted.contains("kaggle.com/models/") || pasted.contains("kaggle.com/datasets/") {
                    self.open_kaggle_browser(pasted);
                    return;
                }
                // Refuse UNC / SMB network paths (`\\server\share` or `//server/share`) so pasting
                // a remote path cannot trigger implicit SMB/NTLM authentication or freeze the UI.
                if pasted.starts_with("\\\\") || pasted.starts_with("//") {
                    return;
                }
                let p = std::path::Path::new(pasted);
                if p.exists() {
                    if port::is_bundle_path(p) {
                        self.port.open_dropped_bundle(p, &mut self.ctx);
                    } else {
                        self.ctx.opening = Some(crate::open(p.to_path_buf()));
                    }
                    return;
                }
            }
        }
        let alt_back = ui.state.focus.is_none() && ui.input.option && ui.input.key(if ui.state.rtl { Key::Right } else { Key::Left });
        let alt_fwd = ui.state.focus.is_none() && ui.input.option && ui.input.key(if ui.state.rtl { Key::Left } else { Key::Right });
        if ui.input.command_key('[') || alt_back {
            self.back();
        }
        if ui.input.command_key(']') || alt_fwd {
            self.forward();
        }
        if ui.input.command_key(',') {
            self.go(crate::workspace::Target { view: "Settings".into(), ..Default::default() });
        }
        if ui.input.command_key('\\') {
            self.toggle_split();
        }
    }
}
