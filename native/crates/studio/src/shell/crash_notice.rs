//! "ModelDive quit unexpectedly last time": shown on the launch after a crash, with a button that
//! shows the crash report in the file manager. The report never leaves the computer.

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::lang::tr;
use crate::Studio;

impl Studio {
    pub(crate) fn crash_notice(&mut self, ui: &mut Ui, all: Rect, allow_escape: bool) {
        if self.in_snapshot {
            return;
        }
        let Some(report) = crate::crash::pending() else { return };
        let t = ui.theme.clone();
        let msg = tr("ModelDive quit unexpectedly last time. A crash report was saved on this computer; nothing was sent.");
        let show = tr("Show crash report");
        let close = tr("Dismiss");
        let (sw, cw) = (ui.button_width(&show), ui.button_width(&close));
        let tw = ui.text_width(&msg, 13.0, Font::Regular).min((all.w - sw - cw - 80.0).max(80.0)).max(80.0);
        let w = (tw + sw + cw + 48.0).min(all.w - 16.0);
        let r = Rect::new(all.x + (all.w - w) / 2.0, all.y + 60.0, w, 44.0);
        ui.canvas.fill_round_rect(Rect::new(r.x, r.y + 2.0, r.w, r.h), 10.0, modeldive_ui::Color::rgba(0, 0, 0, 0.12));
        ui.canvas.fill_round_rect(r, 10.0, t.surface);
        ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.critical);
        let label_w = (r.w - sw - cw - 48.0).max(40.0);
        let lr = ui.at(r, 16.0, label_w, r.y, r.h);
        ui.canvas.push_clip(lr);
        ui.label(lr, &msg, 13.0, Font::Regular, t.ink);
        ui.canvas.pop_clip();
        let show_r = ui.at(r, 24.0 + label_w, sw, r.y + 8.0, r.h - 16.0);
        let close_r = ui.at(r, 32.0 + label_w + sw, cw, r.y + 8.0, r.h - 16.0);
        if ui.button(show_r, &show, ButtonKind::Primary) {
            crate::crash::reveal(&report);
        }
        ui.tooltip(show_r, report.display().to_string());
        if ui.button(close_r, &close, ButtonKind::Ghost) || (allow_escape && ui.input.key(modeldive_ui::Key::Escape)) {
            crate::crash::dismiss();
        }
    }
}
