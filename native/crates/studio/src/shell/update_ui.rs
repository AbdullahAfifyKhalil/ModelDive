//! Calm, unmistakable in-app GitHub Release update UI:
//! - A non-intrusive top-of-workspace Update Bar whenever a newer release is available (or while
//!   downloading/verifying/restarting), offering a 1-click "Update now" button right on launch.
//! - A sleek cross-OS "Update available" modal sheet showing version diff, SHA-256 verification
//!   details, scrollable GitHub release notes, "Skip this version", and 1-click "Update & restart".

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use crate::lang::{tr, trf};
use crate::updater::ReleaseInfo;
use crate::{util, Studio};

/// Draw a crisp pure-Canvas upward arrow inside `r` (avoids missing Unicode glyphs on Linux).
pub(crate) fn draw_update_arrow(ui: &mut Ui, cx: f32, cy: f32, size: f32, color: Color) {
    let s = size * 0.5;
    ui.canvas.line(cx, cy + s * 0.85, cx, cy - s * 0.65, 1.7, color);
    ui.canvas.polyline(&[(cx - s * 0.68, cy - s * 0.05), (cx, cy - s * 0.78), (cx + s * 0.68, cy - s * 0.05)], 1.7, color);
}

fn draw_download_arrow(ui: &mut Ui, cx: f32, cy: f32, size: f32, color: Color) {
    let s = size * 0.5;
    ui.canvas.line(cx, cy - s * 0.78, cx, cy + s * 0.55, 1.7, color);
    ui.canvas.polyline(&[(cx - s * 0.65, cy + s * 0.02), (cx, cy + s * 0.72), (cx + s * 0.65, cy + s * 0.02)], 1.7, color);
}

fn draw_check_mark(ui: &mut Ui, cx: f32, cy: f32, color: Color) {
    ui.canvas.polyline(&[(cx - 3.8, cy + 0.2), (cx - 1.0, cy + 3.0), (cx + 4.2, cy - 2.8)], 1.6, color);
}

fn draw_close_x(ui: &mut Ui, r: Rect, tip: &str) -> bool {
    let t = ui.theme.clone();
    let hov = ui.hover(r);
    if hov {
        ui.canvas.fill_round_rect(r, 6.0, t.wash);
        ui.set_cursor(Cursor::Hand);
    }
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let d = 3.8;
    let col = if hov { t.ink } else { t.muted };
    ui.canvas.line(cx - d, cy - d, cx + d, cy + d, 1.4, col);
    ui.canvas.line(cx + d, cy - d, cx - d, cy + d, 1.4, col);
    if hov {
        ui.tooltip(r, tip.to_string());
    }
    ui.clicked(r) | ui.a11y_control(Role::Button, r, tip, false)
}

impl Studio {
    /// Open the in-app Update Details modal (closing transient overlays cleanly).
    pub fn open_update_modal(&mut self) {
        self.close_overlays();
        self.ctx.update.modal_open = true;
        self.ctx.update.modal_just_opened = true;
    }

    /// Trigger the appropriate update action for `rel`: verified in-app download + install when
    /// a signed/checksummed OS asset is attached, or opening the GitHub Release page otherwise.
    pub(crate) fn trigger_update(&mut self, rel: ReleaseInfo) {
        if rel.can_auto_install() {
            self.ctx.update.request_download = Some(rel);
        } else {
            modeldive_ui::sys::reveal(&rel.html_url);
        }
    }

    /// Cancel an active update download if running.
    pub(crate) fn cancel_update_download(&mut self) {
        if let Some(job) = &self.ctx.update.download {
            job.cancel();
        }
        self.ctx.update.download = None;
        self.ctx.update.status = Some(tr("Update cancelled."));
    }

    /// Draw a calm, non-intrusive top-of-workspace Update Bar whenever a newer GitHub Release is
    /// ready (or actively downloading/installing). Returns the remaining `Rect` below the bar so
    /// no view content ever overlaps it.
    pub(crate) fn update_banner(&mut self, ui: &mut Ui, area: Rect) -> Rect {
        if self.intro.active || self.onboarding.open || self.tour.open {
            return area;
        }
        if area.h < 280.0 || area.w < 340.0 {
            return area;
        }
        let downloading = self.ctx.update.download.is_some();
        let restarting = self.ctx.update.restart_at.is_some();
        let visible_info = self.ctx.update.visible_update(&self.ctx.settings).cloned();
        let show_available = visible_info.is_some() && !self.ctx.update.banner_dismissed;
        if !downloading && !restarting && !show_available {
            return area;
        }

        let t = ui.theme.clone();
        let (strip, rest) = area.take_top(46.0);
        let pill = strip.pad(20.0, 10.0, 20.0, 0.0);
        if pill.w < 200.0 || pill.h < 26.0 {
            return area;
        }

        ui.canvas.fill_round_rect(pill, 9.0, t.good.with_alpha(if t.dark { 0.16 } else { 0.10 }));
        ui.canvas.stroke_round_rect(pill, 9.0, 1.0, t.good.with_alpha(if t.dark { 0.36 } else { 0.28 }));

        // Leading circular vector icon badge.
        let icon_r = ui.at(pill, 10.0, 20.0, pill.y + (pill.h - 20.0) * 0.5, 20.0);
        let icx = icon_r.x + 10.0;
        let icy = icon_r.y + 10.0;
        ui.canvas.fill_circle(icx, icy, 9.5, t.good.with_alpha(if t.dark { 0.28 } else { 0.18 }));

        if restarting {
            draw_check_mark(ui, icx, icy, t.good);
            let msg = tr("Update installed — restarting ModelDive…");
            ui.label(ui.at(pill, 38.0, (pill.w - 48.0).max(60.0), pill.y, pill.h), &msg, 12.5, Font::Medium, t.good);
            return rest;
        }

        if let Some((frac, note)) = self.ctx.update.download.as_ref().map(|j| j.progress.get()) {
            draw_download_arrow(ui, icx, icy, 9.5, t.good);
            let cancel_lbl = tr("Cancel");
            let cancel_w = ui.button_width(&cancel_lbl).clamp(64.0, 96.0);
            let cancel_r = ui.at(pill, pill.w - cancel_w - 8.0, cancel_w, pill.y + (pill.h - 24.0) * 0.5, 24.0);
            if ui.button(cancel_r, &cancel_lbl, ButtonKind::Ghost) {
                self.cancel_update_download();
            }
            let bar_w = (pill.w * 0.24).clamp(72.0, 160.0);
            let show_bar = pill.w >= 460.0;
            let bar_x = pill.w - cancel_w - 16.0 - if show_bar { bar_w + 10.0 } else { 0.0 };
            if show_bar {
                ui.progress(ui.at(pill, bar_x, bar_w, pill.y + (pill.h - 5.0) * 0.5, 5.0), frac);
            }
            let status = if note.is_empty() { tr("Downloading & verifying installer…") } else { note };
            let txt_w = (bar_x - 46.0).max(60.0);
            let txt_r = ui.at(pill, 38.0, txt_w, pill.y, pill.h);
            ui.canvas.push_clip(txt_r);
            ui.label(txt_r, &status, 12.0, Font::Medium, t.ink);
            ui.canvas.pop_clip();
            if !ui.state.reduced_motion {
                ui.state.animating = true;
            }
            return rest;
        }

        let Some(rel) = visible_info else {
            return area;
        };

        draw_update_arrow(ui, icx, icy, 9.5, t.good);

        let mut right_used = 8.0;

        // Quiet dismiss X button (hides banner for this session; Topbar Update button remains).
        let close_r = ui.at(pill, pill.w - right_used - 22.0, 22.0, pill.y + (pill.h - 22.0) * 0.5, 22.0);
        if draw_close_x(ui, close_r, &tr("Dismiss for now")) {
            self.ctx.update.banner_dismissed = true;
        }
        right_used += 26.0;

        // Primary 1-click Update CTA.
        let cta_lbl = if rel.can_auto_install() {
            tr("Update now")
        } else {
            tr("Download on GitHub")
        };
        let cta_w = (ui.text_width(&cta_lbl, 12.0, Font::Bold) + 22.0).clamp(88.0, 176.0);
        let cta_r = ui.at(pill, pill.w - right_used - cta_w, cta_w, pill.y + (pill.h - 24.0) * 0.5, 24.0);
        let cta_hov = ui.hover(cta_r);
        if cta_hov {
            ui.set_cursor(Cursor::Hand);
        }
        ui.canvas.fill_round_rect(cta_r, 6.0, if cta_hov { t.good } else { t.good.with_alpha(0.90) });
        ui.label_center(cta_r, &cta_lbl, 12.0, Font::Bold, Color::WHITE);
        let cta_tip = if rel.can_auto_install() {
            trf("Download, verify SHA-256, and install ModelDive v{}", &[&rel.version])
        } else {
            tr("Open GitHub Releases to download this update")
        };
        if cta_hov {
            ui.tooltip(cta_r, cta_tip.clone());
        }
        if ui.clicked(cta_r) | ui.a11y_control(Role::Button, cta_r, &cta_lbl, false) {
            self.trigger_update(rel.clone());
        }
        right_used += cta_w + 8.0;

        // Secondary "Details" button opens the in-app Release Notes modal.
        if pill.w >= 460.0 {
            let det_lbl = tr("Details");
            let det_w = (ui.text_width(&det_lbl, 11.5, Font::Medium) + 18.0).clamp(58.0, 108.0);
            let det_r = ui.at(pill, pill.w - right_used - det_w, det_w, pill.y + (pill.h - 24.0) * 0.5, 24.0);
            let det_hov = ui.hover(det_r);
            if det_hov {
                ui.canvas.fill_round_rect(det_r, 6.0, t.good.with_alpha(0.18));
                ui.set_cursor(Cursor::Hand);
            }
            ui.label_center(det_r, &det_lbl, 11.5, Font::Medium, if det_hov { t.ink } else { t.ink2 });
            if ui.clicked(det_r) | ui.a11y_control(Role::Button, det_r, &det_lbl, false) {
                self.open_update_modal();
            }
            right_used += det_w + 8.0;
        }

        // Title + optional 1-line summary highlight from GitHub release notes.
        let headline = trf("ModelDive v{} is available", &[&rel.version]);
        let head_w = ui.text_width(&headline, 12.5, Font::Bold);
        let text_x = 38.0;
        let text_avail = (pill.w - text_x - right_used - 8.0).max(40.0);
        let hl_r = ui.at(pill, text_x, head_w.min(text_avail) + 4.0, pill.y, pill.h);
        ui.canvas.push_clip(hl_r);
        ui.label(hl_r, &headline, 12.5, Font::Bold, t.ink);
        ui.canvas.pop_clip();

        let rem_w = text_avail - head_w - 14.0;
        if rem_w >= 110.0 {
            let summary = rel.summary_line();
            let sub = if !summary.is_empty() {
                summary
            } else {
                trf("v{} → v{}", &[&env!("CARGO_PKG_VERSION"), &rel.version])
            };
            let sr = ui.at(pill, text_x + head_w + 12.0, rem_w, pill.y, pill.h);
            ui.canvas.push_clip(sr);
            ui.label(sr, &sub, 11.5, Font::Regular, t.muted);
            ui.canvas.pop_clip();
        }

        rest
    }

    /// Draw the centered "Update available" modal when open (shows GitHub release notes,
    /// verification metadata, progress, Skip version, and 1-click Update & restart).
    pub(crate) fn update_modal_frame(&mut self, ui: &mut Ui, all: Rect, handle_escape: bool) {
        if !self.ctx.update.modal_open {
            return;
        }
        let Some(rel) = self.ctx.update.info.clone() else {
            self.ctx.update.modal_open = false;
            self.ctx.update.modal_just_opened = false;
            return;
        };
        let just_opened = std::mem::replace(&mut self.ctx.update.modal_just_opened, false);
        let t = ui.theme.clone();
        let downloading = self.ctx.update.download.is_some();
        let restarting = self.ctx.update.restart_at.is_some();
        let dl_prog = self.ctx.update.download.as_ref().map(|j| j.progress.get());

        // Dim backdrop.
        ui.canvas.fill_rect(all, Color::rgba(4, 6, 12, if t.dark { 0.64 } else { 0.42 }));

        // Responsive card geometry safe for compact Linux tiling panes as well as desktop.
        let compact = all.w < 740.0 || all.h < 540.0;
        let pad_outer = if compact { 12.0 } else { 28.0 };
        let avail_w = (all.w - 8.0).max(240.0);
        let avail_h = (all.h - 8.0).max(240.0);
        let card_w = (all.w - pad_outer * 2.0).clamp(320.0f32.min(avail_w), 580.0f32.min(avail_w));
        let card_h = (all.h - pad_outer * 2.0).clamp(320.0f32.min(avail_h), 470.0f32.min(avail_h));
        let card = Rect::new(all.x + (all.w - card_w) * 0.5, all.y + (all.h - card_h) * 0.5, card_w, card_h);
        ui.exclude_from_titlebar(card);

        // Card elevation + surface.
        ui.canvas.fill_round_rect(
            Rect::new(card.x, card.y + 10.0, card.w, card.h),
            16.0,
            Color::rgba(0, 0, 0, if t.dark { 0.44 } else { 0.20 }),
        );
        ui.canvas.fill_round_rect(card, 14.0, t.surface);
        ui.canvas.stroke_round_rect(card, 14.0, 1.0, t.border);

        let mut close_modal = false;
        let mut skip_version = false;
        let mut start_update = false;
        let mut cancel_dl = false;

        if !restarting && (handle_escape || (!just_opened && ui.input.pressed && !ui.hover(card))) {
            close_modal = true;
        }

        // Prevent the same click that opened the modal from triggering a button inside it.
        let prev_blk = ui.blocked;
        if just_opened {
            ui.blocked = Some(all);
        }

        let inner = card.inset(if compact { 16.0 } else { 24.0 });

        // ---- 1. Header ----
        let (hdr, rest) = inner.take_top(48.0);
        let badge = ui.at(hdr, 0.0, 36.0, hdr.y + 4.0, 36.0);
        ui.canvas.fill_round_rect(badge, 10.0, t.good.with_alpha(if t.dark { 0.22 } else { 0.14 }));
        draw_update_arrow(ui, badge.x + 18.0, badge.y + 18.0, 15.0, t.good);

        let title = trf("ModelDive v{} is available", &[&rel.version]);
        let sub = trf("Installed v{} → latest v{} on GitHub Releases", &[&env!("CARGO_PKG_VERSION"), &rel.version]);
        let title_r = ui.at(hdr, 46.0, (hdr.w - 80.0).max(80.0), hdr.y + 2.0, 22.0);
        ui.canvas.push_clip(title_r);
        ui.label(title_r, &title, if compact { 16.0 } else { 18.0 }, Font::Bold, t.ink);
        ui.canvas.pop_clip();
        let sub_r = ui.at(hdr, 46.0, (hdr.w - 80.0).max(80.0), hdr.y + 25.0, 18.0);
        ui.canvas.push_clip(sub_r);
        ui.label(sub_r, &sub, 12.0, Font::Regular, t.muted);
        ui.canvas.pop_clip();

        if !restarting {
            let close_r = ui.at(hdr, hdr.w - 28.0, 28.0, hdr.y + 4.0, 28.0);
            if draw_close_x(ui, close_r, &tr("Close")) {
                close_modal = true;
            }
        }

        // ---- 2. Package & SHA-256 verification strip ----
        let (meta_r, rest) = rest.pad(0.0, 10.0, 0.0, 0.0).take_top(30.0);
        ui.canvas.fill_round_rect(meta_r, 8.0, t.wash.with_alpha(if t.dark { 0.65 } else { 0.75 }));
        let mut mx = 10.0;
        if rel.can_auto_install() {
            let sha_lbl = tr("SHA-256 verified");
            let sw = ui.text_width(&sha_lbl, 11.0, Font::Bold) + 24.0;
            let sr = ui.at(meta_r, mx, sw, meta_r.y + 5.0, 20.0);
            ui.canvas.fill_round_rect(sr, 10.0, t.good.with_alpha(if t.dark { 0.22 } else { 0.14 }));
            let chk_box = ui.at(sr, 6.0, 10.0, sr.y + 5.0, 10.0);
            draw_check_mark(ui, chk_box.x + 5.0, chk_box.y + 5.0, t.good);
            ui.label(ui.at(sr, 19.0, sw - 22.0, sr.y, sr.h), &sha_lbl, 11.0, Font::Bold, t.good);
            mx += sw + 10.0;
        }
        let pkg_text = match (&rel.asset_name, rel.asset_size) {
            (Some(name), Some(sz)) => format!("{name} · {}", util::bytes(sz as f64)),
            (Some(name), None) => name.clone(),
            (None, _) => tr("Download package directly from GitHub Releases"),
        };
        let pr = ui.at(meta_r, mx, (meta_r.w - mx - 10.0).max(40.0), meta_r.y, meta_r.h);
        ui.canvas.push_clip(pr);
        ui.label(pr, &pkg_text, 11.5, Font::Regular, t.ink2);
        ui.canvas.pop_clip();

        // ---- 3. Footer reserved at bottom ----
        let (footer, mid) = rest.pad(0.0, 12.0, 0.0, 0.0).take_bottom(46.0);

        // Optional live download progress strip above footer.
        let notes_area = if let Some((frac, note)) = &dl_prog {
            let (prog_r, top_mid) = mid.take_bottom(42.0);
            let msg = if note.is_empty() { tr("Downloading & verifying installer…") } else { note.clone() };
            ui.label(Rect::new(prog_r.x, prog_r.y + 2.0, prog_r.w, 18.0), &msg, 12.0, Font::Medium, t.good);
            ui.progress(Rect::new(prog_r.x, prog_r.y + 24.0, prog_r.w, 6.0), *frac);
            if !ui.state.reduced_motion {
                ui.state.animating = true;
            }
            top_mid.pad(0.0, 0.0, 0.0, 8.0)
        } else if restarting {
            let (prog_r, top_mid) = mid.take_bottom(30.0);
            ui.label(prog_r, &tr("Update installed — restarting ModelDive…"), 12.5, Font::Bold, t.good);
            top_mid.pad(0.0, 0.0, 0.0, 8.0)
        } else {
            mid.pad(0.0, 0.0, 0.0, 10.0)
        };

        // ---- 4. Scrollable GitHub Release Notes ----
        ui.label(Rect::new(notes_area.x, notes_area.y, notes_area.w, 18.0), &tr("What's new"), 11.5, Font::Bold, t.muted);
        let box_r = notes_area.pad(0.0, 22.0, 0.0, 0.0);
        ui.canvas.fill_round_rect(box_r, 10.0, t.page);
        ui.canvas.stroke_round_rect(box_r, 10.0, 1.0, t.border.with_alpha(0.7));
        let notes_src = rel.notes.clone();
        ui.scroll(id("update-notes-scroll"), box_r.inset(10.0), |ui, area| {
            let mut y = area.y;
            let trimmed = notes_src.trim();
            if trimmed.is_empty() {
                let fallback = tr("This release includes new features, improvements, and bug fixes. Click View on GitHub for full release details.");
                let h = ui.paragraph(Rect::new(area.x, y, area.w, 100.0), &fallback, 12.5, Font::Regular, t.ink2);
                return h + 8.0;
            }
            for raw in trimmed.lines() {
                let line = raw.trim();
                if line.is_empty() {
                    y += 6.0;
                    continue;
                }
                if line.starts_with("<!--") || line.starts_with("---") {
                    continue;
                }
                if let Some(h) = line.strip_prefix("### ").or_else(|| line.strip_prefix("## ")).or_else(|| line.strip_prefix("# ")) {
                    let clean = h.replace("**", "").replace('`', "");
                    let ph = ui.paragraph(Rect::new(area.x, y, area.w, 60.0), &clean, 13.0, Font::Bold, t.ink);
                    y += ph + 5.0;
                } else if let Some(b) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
                    let clean = b.replace("**", "").replace('`', "");
                    let bullet_r = ui.at(area, 4.0, 6.0, y + 6.0, 6.0);
                    ui.canvas.fill_circle(bullet_r.x + 2.5, bullet_r.y + 2.5, 2.2, t.good);
                    let ph = ui.paragraph(ui.at(area, 16.0, (area.w - 18.0).max(40.0), y, 200.0), &clean, 12.5, Font::Regular, t.ink2);
                    y += ph + 4.0;
                } else {
                    let clean = line.replace("**", "").replace('`', "");
                    let ph = ui.paragraph(Rect::new(area.x, y, area.w, 200.0), &clean, 12.5, Font::Regular, t.ink2);
                    y += ph + 4.0;
                }
            }
            y - area.y + 8.0
        });

        // ---- 5. Footer actions ----
        ui.canvas.fill_rect(Rect::new(footer.x, footer.y, footer.w, 1.0), t.border);
        let nav = footer.pad(0.0, 12.0, 0.0, 0.0);

        let skip_lbl = tr("Skip this version");
        let skip_w = ui.button_width(&skip_lbl).clamp(108.0, 160.0);
        if !downloading && !restarting && ui.button(ui.at(nav, 0.0, skip_w, nav.y, 32.0), &skip_lbl, ButtonKind::Ghost) {
            skip_version = true;
        }

        let mut right_x = nav.w;
        if downloading {
            let c_lbl = tr("Cancel");
            let cw = ui.button_width(&c_lbl).clamp(80.0, 120.0);
            right_x -= cw;
            if ui.button(ui.at(nav, right_x, cw, nav.y, 32.0), &c_lbl, ButtonKind::Normal) {
                cancel_dl = true;
            }
        } else {
            let primary_lbl = if rel.can_auto_install() {
                trf("Install & restart v{}", &[&rel.version])
            } else {
                tr("Download on GitHub")
            };
            let pw = ui.button_width(&primary_lbl).clamp(136.0, 224.0).min(nav.w - 16.0);
            right_x -= pw;
            if ui.button_enabled(ui.at(nav, right_x, pw, nav.y, 32.0), &primary_lbl, ButtonKind::Primary, !restarting) {
                start_update = true;
            }
            let gh_lbl = tr("View on GitHub");
            let gw = ui.button_width(&gh_lbl).clamp(96.0, 150.0);
            if right_x - gw - 8.0 >= skip_w + 8.0 {
                right_x -= gw + 8.0;
                if ui.button(ui.at(nav, right_x, gw, nav.y, 32.0), &gh_lbl, ButtonKind::Ghost) {
                    modeldive_ui::sys::reveal(&rel.html_url);
                }
            }
        }

        ui.blocked = prev_blk;

        if skip_version {
            self.ctx.settings.skipped_update_version = rel.version;
            self.ctx.settings.save();
            self.saved = self.ctx.settings.clone();
            self.ctx.update.banner_dismissed = true;
            self.ctx.update.modal_open = false;
            self.ctx.update.modal_just_opened = false;
        } else if cancel_dl {
            self.cancel_update_download();
        } else if start_update {
            self.trigger_update(rel);
        } else if close_modal {
            self.ctx.update.modal_open = false;
            self.ctx.update.modal_just_opened = false;
        }
    }
}
