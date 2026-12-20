//! The bar along the top: the app's name, the open model and its engine, grouped workspace tools,
//! Simple/Advanced mode switch, Tour, Ask AI, and Open….
use crate::lang;

use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Ui};

use crate::{util, EngineState, Studio};

/// Crisp 12×12 pure-vector icons for the topbar command controls (avoids OS glyph fallbacks).
fn draw_folder_icon(ui: &mut Ui, r: Rect, col: Color) {
    let x = r.x + 1.0;
    let y = r.y + 2.0;
    let w = (r.w - 2.0).max(8.0);
    let h = (r.h - 4.0).max(7.0);
    // Folder tab
    ui.canvas.fill_round_rect(Rect::new(x, y, w * 0.44, 3.0), 1.0, col);
    // Folder body
    ui.canvas.stroke_round_rect(Rect::new(x, y + 1.8, w, h - 1.8), 1.8, 1.35, col);
}

fn draw_tray_arrow(ui: &mut Ui, r: Rect, up: bool, col: Color) {
    let cx = r.x + r.w * 0.5;
    let top = r.y + 1.5;
    let bot = r.bottom() - 2.0;
    let mid_y = bot - 3.2;
    // Tray base
    ui.canvas.line(r.x + 1.5, bot, r.right() - 1.5, bot, 1.35, col);
    ui.canvas.line(r.x + 1.5, bot - 2.8, r.x + 1.5, bot, 1.35, col);
    ui.canvas.line(r.right() - 1.5, bot - 2.8, r.right() - 1.5, bot, 1.35, col);
    // Arrow shaft
    ui.canvas.line(cx, top + 0.5, cx, mid_y, 1.35, col);
    // Arrowhead
    if up {
        ui.canvas.line(cx, top + 0.3, cx - 2.8, top + 3.1, 1.35, col);
        ui.canvas.line(cx, top + 0.3, cx + 2.8, top + 3.1, 1.35, col);
    } else {
        ui.canvas.line(cx, mid_y, cx - 2.8, mid_y - 2.8, 1.35, col);
        ui.canvas.line(cx, mid_y, cx + 2.8, mid_y - 2.8, 1.35, col);
    }
}

fn draw_search_icon(ui: &mut Ui, r: Rect, col: Color) {
    let cx = r.x + r.w * 0.44;
    let cy = r.y + r.h * 0.44;
    let rad = (r.w.min(r.h) * 0.31).max(3.2);
    ui.canvas.stroke_circle(cx, cy, rad, 1.35, col);
    let d = rad * 0.72;
    ui.canvas.line(cx + d, cy + d, r.right() - 1.5, r.bottom() - 1.5, 1.45, col);
}

fn draw_topbar_divider(ui: &mut Ui, slot: Rect, col: Color) {
    let x = (slot.x + slot.w * 0.5).round();
    ui.canvas.fill_rect(Rect::new(x, slot.y + (slot.h - 18.0) * 0.5, 1.0, 18.0), col);
}

/// Crisp vector navigation chevron (auto-mirrors in RTL: Back points left in LTR, right in RTL).
pub(crate) fn draw_chevron_nav(ui: &mut Ui, r: Rect, back: bool, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let point_left = if ui.state.rtl { !back } else { back };
    if point_left {
        ui.canvas.line(cx + 2.2, cy - 4.2, cx - 2.3, cy, 1.55, col);
        ui.canvas.line(cx - 2.3, cy, cx + 2.2, cy + 4.2, 1.55, col);
    } else {
        ui.canvas.line(cx - 2.2, cy - 4.2, cx + 2.3, cy, 1.55, col);
        ui.canvas.line(cx + 2.3, cy, cx - 2.2, cy + 4.2, 1.55, col);
    }
}

/// Crisp vector history clock icon (ring + hands).
fn draw_history_icon(ui: &mut Ui, r: Rect, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let rad = (r.w.min(r.h) * 0.42).clamp(4.0, 5.2);
    ui.canvas.stroke_circle(cx, cy, rad, 1.35, col);
    // Clock hands: 12 o'clock to center to ~4 o'clock.
    ui.canvas.line(cx, cy - rad * 0.58, cx, cy, 1.35, col);
    let hx = if ui.state.rtl { cx - rad * 0.48 } else { cx + rad * 0.48 };
    ui.canvas.line(cx, cy, hx, cy + rad * 0.30, 1.35, col);
}

/// Crisp vector curved Undo / Redo arrow (auto-mirrors in RTL).
pub(crate) fn draw_undo_redo_icon(ui: &mut Ui, r: Rect, undo: bool, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let dir: f32 = if (undo && !ui.state.rtl) || (!undo && ui.state.rtl) { -1.0 } else { 1.0 };
    // Smooth U-turn arc from bottom to top with arrowhead pointing in `dir`.
    let pts = [
        (cx - dir * 1.0, cy + 3.5),
        (cx + dir * 2.0, cy + 3.5),
        (cx + dir * 3.8, cy + 2.2),
        (cx + dir * 4.1, cy + 0.1),
        (cx + dir * 2.5, cy - 1.9),
        (cx - dir * 3.5, cy - 1.9),
    ];
    for w in pts.windows(2) {
        ui.canvas.line(w[0].0, w[0].1, w[1].0, w[1].1, 1.4, col);
    }
    let tip = pts[pts.len() - 1];
    ui.canvas.line(tip.0, tip.1, tip.0 - dir * 2.3, tip.1 - 2.3, 1.4, col);
    ui.canvas.line(tip.0, tip.1, tip.0 - dir * 2.3, tip.1 + 2.3, 1.4, col);
}

impl Studio {
    pub(crate) fn topbar(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.page);
        ui.canvas.fill_rect(Rect::new(r.x, r.bottom() - 1.0, r.w, 1.0), t.border.with_alpha(0.62));
        // Room for the macOS window traffic lights when windowed (unified toolbar ends at x=79);
        // normal margin in Full Screen and on Windows/Linux.
        let left_pad = if cfg!(target_os = "macos") && !ui.state.fullscreen { 92.0 } else { 14.0 };
        let inner = r.pad(left_pad, 0.0, 14.0, 0.0);
        let (left, rest) = ui.lead(inner, 134.0);
        let brand = ui.at(left, 0.0, 126.0, left.y + 8.0, left.h - 16.0);
        let brand_hov = ui.hover(brand);
        if brand_hov {
            ui.canvas.fill_round_rect(brand.pad(-6.0, 0.0, -4.0, 0.0), 8.0, t.wash.with_alpha(0.75));
            ui.set_cursor(Cursor::Hand);
        }
        // Crisp 24×24 ModelDive app icon beside the brand name (prewarmed off-thread for 48 px Retina).
        let icon_sz = 24.0;
        let px = (icon_sz * ui.canvas.scale).round() as usize;
        let ir = ui.at(left, 0.0, icon_sz, left.y + (left.h - icon_sz) / 2.0, icon_sz);
        if px == 48 {
            if let Some(img) = PREWARM_ICON_48.get() {
                ui.canvas.draw_image(img, 48, 48, ir, true);
            } else {
                TOPBAR_ICON.with(|c| {
                    let mut b = c.borrow_mut();
                    if b.as_ref().map(|i| i.1) != Some(px) {
                        *b = Some((crate::icon::render_fast(px).px, px));
                    }
                    if let Some((img, n)) = b.as_ref() {
                        ui.canvas.draw_image(img, *n, *n, ir, true);
                    }
                });
            }
        } else {
            TOPBAR_ICON.with(|c| {
                let mut b = c.borrow_mut();
                if b.as_ref().map(|i| i.1) != Some(px) {
                    *b = Some((crate::icon::render_fast(px).px, px));
                }
                if let Some((img, n)) = b.as_ref() {
                    ui.canvas.draw_image(img, *n, *n, ir, true);
                }
            });
        }
        ui.label(ui.at(left, icon_sz + 8.0, left.w - icon_sz - 8.0, left.y, left.h), "ModelDive", 15.0, Font::Bold, t.ink);
        if ui.clicked(brand) {
            self.go_home();
        }
        let ctrl_h = 30.0;
        let ctrl_y = r.y + (r.h - ctrl_h) * 0.5;
        let mut exclude = vec![brand];
        // On Wayland compositors without server-side decorations (e.g. GNOME/Mutter), draw crisp
        // native-looking vector Minimize / Maximize / Close window controls at the trailing edge.
        let rest = if ui.state.needs_csd_controls && !ui.state.fullscreen {
            let mut cur = rest;
            let btn_sz = 28.0;
            let btns = [
                (modeldive_ui::WindowAction::Close, lang::tr("Close"), true),
                (modeldive_ui::WindowAction::ToggleMaximize, lang::tr("Maximise"), false),
                (modeldive_ui::WindowAction::Minimize, lang::tr("Minimise"), false),
            ];
            for (act, tip, is_close) in btns {
                let (slot, next_r) = ui.trail(cur, btn_sz + 4.0);
                let br = Rect::new(if ui.state.rtl { slot.x + 4.0 } else { slot.x }, r.y + (r.h - btn_sz) * 0.5, btn_sz, btn_sz);
                let bhov = ui.hover(br);
                if bhov {
                    let bg = if is_close { t.critical.with_alpha(0.18) } else { t.wash };
                    ui.canvas.fill_round_rect(br, 6.0, bg);
                    ui.set_cursor(Cursor::Hand);
                    ui.tooltip(br, tip.clone());
                }
                let col = if bhov && is_close { t.critical } else if bhov { t.ink } else { t.muted };
                let cx = br.x + br.w * 0.5;
                let cy = br.y + br.h * 0.5;
                match act {
                    modeldive_ui::WindowAction::Close => {
                        ui.canvas.line(cx - 4.0, cy - 4.0, cx + 4.0, cy + 4.0, 1.4, col);
                        ui.canvas.line(cx + 4.0, cy - 4.0, cx - 4.0, cy + 4.0, 1.4, col);
                    }
                    modeldive_ui::WindowAction::ToggleMaximize => {
                        ui.canvas.stroke_round_rect(Rect::new(cx - 4.5, cy - 4.5, 9.0, 9.0), 1.5, 1.3, col);
                    }
                    modeldive_ui::WindowAction::Minimize => {
                        ui.canvas.line(cx - 4.5, cy + 1.0, cx + 4.5, cy + 1.0, 1.4, col);
                    }
                }
                if ui.clicked(br) | ui.a11y_control(modeldive_ui::a11y::Role::Button, br, &tip, false) {
                    ui.state.window_action = Some(act);
                }
                exclude.push(br);
                cur = next_r;
            }
            let (_, next_r) = ui.trail(cur, 6.0);
            next_r
        } else {
            rest
        };

        // 1. Primary CTA: `[folder] Open…` (softened to secondary while on Home so the Hero card owns the sole primary CTA).
        let open_label = lang::tr("Open…");
        let open_txt_w = ui.text_width(&open_label, 12.5, Font::Bold);
        let open_w = (open_txt_w + 42.0).max(96.0);
        let (open_r, rest) = ui.trail(rest, open_w);
        let open_btn = Rect::new(open_r.x, ctrl_y, open_w, ctrl_h);
        TOPBAR_OPEN.with(|c| c.set(Some(open_btn)));
        let open_hov = ui.hover(open_btn);
        let on_home = self.showing_welcome && !self.hub.open && !self.kaggle.open;
        let (open_bg, open_border, open_fg) = if on_home {
            (
                if open_hov { t.wash } else { t.surface },
                if open_hov { t.series.with_alpha(0.55) } else { t.border },
                if open_hov { t.ink } else { t.ink2 },
            )
        } else {
            (
                if open_hov { t.series_strong } else { t.series },
                Color::WHITE.with_alpha(if t.dark { 0.14 } else { 0.18 }),
                Color::WHITE,
            )
        };
        ui.canvas.fill_round_rect(open_btn, 8.0, open_bg);
        if t.high_contrast {
            ui.canvas.stroke_round_rect(open_btn, 8.0, 1.0, open_border);
        }
        if open_hov {
            ui.set_cursor(Cursor::Hand);
            ui.tooltip(open_btn, lang::shortcuts(&lang::tr("Open a model file or folder (⌘O)")));
        }
        let open_content_w = 13.0 + 6.0 + open_txt_w;
        let open_dx = ((open_btn.w - open_content_w) * 0.5).max(10.0);
        draw_folder_icon(ui, ui.at(open_btn, open_dx, 13.0, open_btn.y + (open_btn.h - 13.0) * 0.5, 13.0), open_fg);
        ui.label(ui.at(open_btn, open_dx + 19.0, open_txt_w + 4.0, open_btn.y, open_btn.h), &open_label, 12.5, Font::Bold, open_fg);
        let open_hit = ui.clicked(open_btn) | ui.a11y_control(modeldive_ui::a11y::Role::Button, open_btn, &open_label, false);
        if open_hit || (!self.modal_open() && ui.input.command_key('o')) {
            modeldive_ui::request_open(true);
        }

        // 2. "Ask AI" framed accent pill beside Open, with cleanly aligned inline status dot.
        let look = self.assistant_look(ui.input.time);
        let ask = lang::tr("Ask AI");
        let dot_extra = if matches!(look, super::ask::Look::Thinking | super::ask::Look::NeedsSetup) { 12.0 } else { 0.0 };
        let ask_w = (ui.text_width(&ask, 12.5, Font::Medium) + 38.0 + dot_extra).max(88.0);
        let (ask_slot, rest) = ui.trail(rest, ask_w + 8.0);
        let ask_r = Rect::new(if ui.state.rtl { ask_slot.x + 8.0 } else { ask_slot.x }, ctrl_y, ask_w, ctrl_h);
        TOPBAR_ASK.with(|c| c.set(Some(ask_r)));
        if super::ask::ask_button(ui, ask_r, look, &ask, &super::ask::ask_tip(look)) {
            self.toggle_assistant();
        }
        exclude.push(ask_r);
        exclude.push(open_btn);

        // Leading History & Undo/Redo pill clusters right beside the ModelDive brand
        // (always visible in both Simple and Advanced modes; auto-mirrors cleanly in RTL).
        TOPBAR_HISTORY.with(|c| c.set(None));
        let rest = if rest.w >= 96.0 {
            let seg = 28.0;
            let nav_w = seg * 3.0;
            let (nav_slot, mut rest_after) = ui.lead(rest, nav_w + 8.0);
            let nav_r = ui.at(nav_slot, 0.0, nav_w, ctrl_y, ctrl_h);
            ui.canvas.fill_round_rect(nav_r, 8.0, t.inset);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(nav_r, 8.0, 1.0, t.border);
            }

            // Back button
            let can_back = self.history.can_back();
            let back_r = ui.at(nav_r, 0.0, seg, nav_r.y, nav_r.h);
            let bhov = ui.hover(back_r);
            if bhov && can_back {
                ui.canvas.fill_round_rect(back_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, t.wash);
                ui.set_cursor(Cursor::Hand);
            }
            let bcol = if !can_back { t.muted.with_alpha(0.36) } else if bhov { t.ink } else { t.ink2 };
            draw_chevron_nav(ui, Rect::new(back_r.x + (back_r.w - 12.0) * 0.5, back_r.y + (back_r.h - 12.0) * 0.5, 12.0, 12.0), true, bcol);
            let btip = self
                .history
                .peek_back()
                .map(|e| lang::shortcuts(&lang::trf("Back to {} (⌘[)", &[&lang::tr_dyn(super::sidebar::display_name(&e.target.view))])))
                .unwrap_or_else(|| lang::shortcuts(lang::tr_s("Back (⌘[)")));
            if bhov {
                ui.tooltip(back_r, btip.clone());
            }
            if (can_back && ui.clicked(back_r)) | (ui.a11y_control(modeldive_ui::a11y::Role::Button, back_r, lang::tr_s("Back"), false) && can_back) {
                self.back();
            }
            ui.canvas.fill_rect(ui.at(nav_r, seg, 1.0, nav_r.y + 6.0, nav_r.h - 12.0), t.border.with_alpha(0.55));

            // Forward button
            let can_fwd = self.history.can_forward();
            let fwd_r = ui.at(nav_r, seg, seg, nav_r.y, nav_r.h);
            let fhov = ui.hover(fwd_r);
            if fhov && can_fwd {
                ui.canvas.fill_round_rect(fwd_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, t.wash);
                ui.set_cursor(Cursor::Hand);
            }
            let fcol = if !can_fwd { t.muted.with_alpha(0.36) } else if fhov { t.ink } else { t.ink2 };
            draw_chevron_nav(ui, Rect::new(fwd_r.x + (fwd_r.w - 12.0) * 0.5, fwd_r.y + (fwd_r.h - 12.0) * 0.5, 12.0, 12.0), false, fcol);
            let ftip = self
                .history
                .peek_forward()
                .map(|e| lang::shortcuts(&lang::trf("Forward to {} (⌘])", &[&lang::tr_dyn(super::sidebar::display_name(&e.target.view))])))
                .unwrap_or_else(|| lang::shortcuts(lang::tr_s("Forward (⌘])")));
            if fhov {
                ui.tooltip(fwd_r, ftip.clone());
            }
            if (can_fwd && ui.clicked(fwd_r)) | (ui.a11y_control(modeldive_ui::a11y::Role::Button, fwd_r, lang::tr_s("Forward"), false) && can_fwd) {
                self.forward();
            }
            ui.canvas.fill_rect(ui.at(nav_r, seg * 2.0, 1.0, nav_r.y + 6.0, nav_r.h - 12.0), t.border.with_alpha(0.55));

            // History popover trigger
            let hist_r = ui.at(nav_r, seg * 2.0, seg, nav_r.y, nav_r.h);
            let hist_on = self.results.open && self.results.anchor_top;
            let hhov = ui.hover(hist_r);
            if hist_on || hhov {
                ui.canvas.fill_round_rect(hist_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, if hist_on { t.series.with_alpha(0.16) } else { t.wash });
            }
            if hhov {
                ui.set_cursor(Cursor::Hand);
            }
            let hcol = if hist_on { t.series_strong } else if hhov { t.ink } else { t.ink2 };
            draw_history_icon(ui, Rect::new(hist_r.x + (hist_r.w - 12.0) * 0.5, hist_r.y + (hist_r.h - 12.0) * 0.5, 12.0, 12.0), hcol);
            let htip = lang::shortcuts(lang::tr_s("History — visited views, actions & saved runs (⇧⌘H)"));
            if hhov {
                ui.tooltip(hist_r, htip.clone());
            }
            TOPBAR_HISTORY.with(|c| c.set(Some(nav_r)));
            if ui.clicked(hist_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, hist_r, lang::tr_s("History"), hist_on) {
                self.toggle_history_topbar();
            }
            exclude.push(nav_r);

            // Undo / Redo pill group beside Navigation.
            let undo_w = seg * 2.0;
            if rest_after.w >= undo_w + 10.0 {
                let (u_slot, r_after_u) = ui.lead(rest_after, undo_w + 8.0);
                let u_grp = ui.at(u_slot, 0.0, undo_w, ctrl_y, ctrl_h);
                ui.canvas.fill_round_rect(u_grp, 8.0, t.inset);
                if t.high_contrast {
                    ui.canvas.stroke_round_rect(u_grp, 8.0, 1.0, t.border);
                }

                let can_u = self.can_undo();
                let undo_r = ui.at(u_grp, 0.0, seg, u_grp.y, u_grp.h);
                let uhov = ui.hover(undo_r);
                if uhov && can_u {
                    ui.canvas.fill_round_rect(undo_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, t.wash);
                    ui.set_cursor(Cursor::Hand);
                }
                let ucol = if !can_u { t.muted.with_alpha(0.36) } else if uhov { t.ink } else { t.ink2 };
                draw_undo_redo_icon(ui, Rect::new(undo_r.x + (undo_r.w - 12.0) * 0.5, undo_r.y + (undo_r.h - 12.0) * 0.5, 12.0, 12.0), true, ucol);
                let utip = self
                    .undo_label()
                    .map(|l| lang::shortcuts(&lang::trf("Undo: {} (⌘Z)", &[&l])))
                    .unwrap_or_else(|| lang::shortcuts(lang::tr_s("Nothing to undo (⌘Z)")));
                if uhov {
                    ui.tooltip(undo_r, utip.clone());
                }
                if (can_u && ui.clicked(undo_r)) | (ui.a11y_control(modeldive_ui::a11y::Role::Button, undo_r, lang::tr_s("Undo"), false) && can_u) {
                    self.undo();
                }
                ui.canvas.fill_rect(ui.at(u_grp, seg, 1.0, u_grp.y + 6.0, u_grp.h - 12.0), t.border.with_alpha(0.55));

                let can_r = self.can_redo();
                let redo_r = ui.at(u_grp, seg, seg, u_grp.y, u_grp.h);
                let rhov = ui.hover(redo_r);
                if rhov && can_r {
                    ui.canvas.fill_round_rect(redo_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, t.wash);
                    ui.set_cursor(Cursor::Hand);
                }
                let rcol = if !can_r { t.muted.with_alpha(0.36) } else if rhov { t.ink } else { t.ink2 };
                draw_undo_redo_icon(ui, Rect::new(redo_r.x + (redo_r.w - 12.0) * 0.5, redo_r.y + (redo_r.h - 12.0) * 0.5, 12.0, 12.0), false, rcol);
                let rtip = self
                    .redo_label()
                    .map(|l| lang::shortcuts(&lang::trf("Redo: {} (⇧⌘Z)", &[&l])))
                    .unwrap_or_else(|| lang::shortcuts(lang::tr_s("Nothing to redo (⇧⌘Z)")));
                if rhov {
                    ui.tooltip(redo_r, rtip.clone());
                }
                if (can_r && ui.clicked(redo_r)) | (ui.a11y_control(modeldive_ui::a11y::Role::Button, redo_r, lang::tr_s("Redo"), false) && can_r) {
                    self.redo();
                }
                exclude.push(u_grp);
                rest_after = r_after_u;
            }
            rest_after
        } else {
            rest
        };

        // Seamless grouped toolbar clusters beside Ask AI on roomy windows.
        // Simple mode keeps the chrome calm (Simple|Advanced · Tour · Ask AI · Open…);
        // Advanced mode adds the unified [Split | Import | Export] pill and [Search ⌘K] field.
        let advanced = self.ctx.settings.is_advanced();
        TOPBAR_MODE.with(|c| c.set(None));
        let tour_txt = lang::tr("Tour");
        let tour_txt_w = ui.text_width(&tour_txt, 12.0, Font::Medium);
        let tour_w = (tour_txt_w + 34.0).max(68.0);
        let mode_w = crate::components::disclosure_width(ui).clamp(124.0, 178.0);
        let rest = if r.w >= 760.0 && rest.w >= mode_w + tour_w + 30.0 {
            // Subtle vertical divider separating AI/Open from Workspace Controls.
            let (div1, rest) = ui.trail(rest, 14.0);
            draw_topbar_divider(ui, div1, t.border.with_alpha(0.65));

            // 3. Framed subtle `▶ Tour` button.
            let (tr_slot, rest2) = ui.trail(rest, tour_w + 6.0);
            let tour_r = Rect::new(if ui.state.rtl { tr_slot.x + 6.0 } else { tr_slot.x }, ctrl_y, tour_w, ctrl_h);
            let hover = ui.hover(tour_r);
            let tour_bg = if self.tour.open {
                t.series.with_alpha(0.14)
            } else if hover {
                t.wash
            } else {
                t.surface
            };
            let tour_bd = if self.tour.open {
                t.series.with_alpha(0.45)
            } else {
                t.border.with_alpha(if hover { 0.95 } else { 0.72 })
            };
            ui.canvas.fill_round_rect(tour_r, 8.0, tour_bg);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(tour_r, 8.0, 1.0, tour_bd);
            }
            if hover {
                ui.set_cursor(Cursor::Hand);
            }
            let tour_col = if self.tour.open { t.series_strong } else if hover { t.ink } else { t.ink2 };
            let tri_box = ui.at(tour_r, 10.0, 10.0, tour_r.y + (tour_r.h - 10.0) * 0.5, 10.0);
            let tcx = tri_box.x + 4.2;
            let tcy = tri_box.y + 5.0;
            ui.canvas.fill_triangle([(tcx - 2.3, tcy - 3.8), (tcx + 3.6, tcy), (tcx - 2.3, tcy + 3.8)], tour_col);
            ui.label(ui.at(tour_r, 23.0, tour_txt_w + 4.0, tour_r.y, tour_r.h), &tour_txt, 12.0, Font::Medium, tour_col);
            let tip = lang::tr("Take the interactive app tour");
            if hover {
                ui.tooltip(tour_r, tip.clone());
            }
            if ui.clicked(tour_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, tour_r, &tip, self.tour.open) {
                self.open_tour(0);
            }
            exclude.push(tour_r);

            // 4. Global Simple | Advanced workspace layout switcher (matching 30 pt height).
            let (mode_slot, mut rest_next) = ui.trail(rest2, mode_w + 6.0);
            let mode_r = Rect::new(if ui.state.rtl { mode_slot.x + 6.0 } else { mode_slot.x }, ctrl_y, mode_w, ctrl_h);
            TOPBAR_MODE.with(|c| c.set(Some(mode_r)));
            let mut adv_val = self.ctx.settings.advanced_controls;
            if crate::components::disclosure_toggle(ui, mode_r, &mut adv_val) {
                self.set_advanced_layout(adv_val);
            }
            exclude.push(mode_r);

            if advanced {
                // 5. Unified framed utility pill: [Split | Import | Export] with crisp vector icons.
                let show_split = r.w >= 960.0 && (!self.showing_welcome || self.ctx.model.is_some());
                let sp_txt = lang::tr_s("Split");
                let imp_txt = lang::tr_s("Import");
                let exp_txt = lang::tr_s("Export");
                let sp_full_w = (12.0 + 5.0 + ui.text_width(sp_txt, 12.0, Font::Medium) + 18.0).max(66.0);
                let imp_full_w = (12.0 + 5.0 + ui.text_width(imp_txt, 12.0, Font::Medium) + 18.0).max(66.0);
                let exp_full_w = (12.0 + 5.0 + ui.text_width(exp_txt, 12.0, Font::Medium) + 18.0).max(66.0);
                let full_group_w = (if show_split { sp_full_w } else { 0.0 }) + imp_full_w + exp_full_w;
                let compact_group_w = (if show_split { 32.0 } else { 0.0 }) + 32.0 + 32.0;
                let model_margin = if self.ctx.model.is_some() { 180.0 } else { 36.0 };
                let compact_tools = rest_next.w < full_group_w + 20.0 + model_margin;

                if rest_next.w >= compact_group_w + 22.0 {
                    // Subtle vertical divider separating Mode/Tour from Advanced workspace tools.
                    let (div2, r_after_div) = ui.trail(rest_next, 14.0);
                    draw_topbar_divider(ui, div2, t.border.with_alpha(0.65));
                    rest_next = r_after_div;

                    let sp_w = if show_split { if compact_tools { 32.0 } else { sp_full_w } } else { 0.0 };
                    let imp_w = if compact_tools { 32.0 } else { imp_full_w };
                    let exp_w = if compact_tools { 32.0 } else { exp_full_w };
                    let group_w = sp_w + imp_w + exp_w;
                    let (grp_slot, r_after_grp) = ui.trail(rest_next, group_w + 6.0);
                    let grp_r = Rect::new(if ui.state.rtl { grp_slot.x + 6.0 } else { grp_slot.x }, ctrl_y, group_w, ctrl_h);
                    ui.canvas.fill_round_rect(grp_r, 8.0, t.inset);
                    if t.high_contrast {
                        ui.canvas.stroke_round_rect(grp_r, 8.0, 1.0, t.border);
                    }

                    // Carve segments in reading order from leading edge of `grp_r` (mirrors automatically in RTL).
                    let mut lead_dx = 0.0;
                    if show_split {
                        let sp_r = ui.at(grp_r, lead_dx, sp_w, grp_r.y, grp_r.h);
                        lead_dx += sp_w;
                        let split_on = self.split_view.is_some();
                        let sphov = ui.hover(sp_r);
                        if sphov || split_on {
                            ui.canvas.fill_round_rect(sp_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, if split_on { t.series.with_alpha(0.16) } else { t.wash });
                        }
                        if sphov {
                            ui.set_cursor(Cursor::Hand);
                        }
                        let sp_col = if split_on { t.series_strong } else if sphov { t.ink } else { t.ink2 };
                        let icon_w = 12.0;
                        if compact_tools {
                            let glyph_r = Rect::new(sp_r.x + (sp_r.w - icon_w) * 0.5, sp_r.y + (sp_r.h - 10.0) * 0.5, icon_w, 10.0);
                            ui.canvas.stroke_round_rect(glyph_r, 2.0, 1.25, sp_col);
                            ui.canvas.fill_rect(Rect::new((glyph_r.x + icon_w * 0.5).round(), glyph_r.y + 1.0, 1.0, 8.0), sp_col);
                        } else {
                            let tw = ui.text_width(sp_txt, 12.0, Font::Medium);
                            let dx = ((sp_r.w - (icon_w + 5.0 + tw)) * 0.5).max(8.0);
                            let glyph_r = ui.at(sp_r, dx, icon_w, sp_r.y + (sp_r.h - 10.0) * 0.5, 10.0);
                            ui.canvas.stroke_round_rect(glyph_r, 2.0, 1.25, sp_col);
                            ui.canvas.fill_rect(Rect::new((glyph_r.x + icon_w * 0.5).round(), glyph_r.y + 1.0, 1.0, 8.0), sp_col);
                            ui.label(ui.at(sp_r, dx + icon_w + 5.0, tw + 2.0, sp_r.y, sp_r.h), sp_txt, 12.0, Font::Medium, sp_col);
                        }
                        let sptip = lang::shortcuts(lang::tr_s("Open a synced side-by-side companion view (⌘\\)"));
                        if sphov {
                            ui.tooltip(sp_r, sptip.clone());
                        }
                        if ui.clicked(sp_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, sp_r, &sptip, split_on) {
                            self.toggle_split();
                        }
                        // Inner divider after Split
                        let sep = ui.at(grp_r, lead_dx, 1.0, grp_r.y + 6.0, grp_r.h - 12.0);
                        ui.canvas.fill_rect(sep, t.border.with_alpha(0.65));
                    }

                    // Import segment
                    let imp_r = ui.at(grp_r, lead_dx, imp_w, grp_r.y, grp_r.h);
                    lead_dx += imp_w;
                    let imp_on = self.port.open && self.port.active_tab() == super::port::Tab::Import;
                    let imp_hov = ui.hover(imp_r);
                    if imp_hov || imp_on {
                        ui.canvas.fill_round_rect(imp_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, if imp_on { t.series.with_alpha(0.16) } else { t.wash });
                    }
                    if imp_hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    let imp_col = if imp_on { t.series_strong } else if imp_hov { t.ink } else { t.ink2 };
                    if compact_tools {
                        draw_tray_arrow(ui, Rect::new(imp_r.x + (imp_r.w - 12.0) * 0.5, imp_r.y + (imp_r.h - 12.0) * 0.5, 12.0, 12.0), false, imp_col);
                    } else {
                        let tw = ui.text_width(imp_txt, 12.0, Font::Medium);
                        let dx = ((imp_r.w - (12.0 + 5.0 + tw)) * 0.5).max(8.0);
                        draw_tray_arrow(ui, ui.at(imp_r, dx, 12.0, imp_r.y + (imp_r.h - 12.0) * 0.5, 12.0), false, imp_col);
                        ui.label(ui.at(imp_r, dx + 17.0, tw + 2.0, imp_r.y, imp_r.h), imp_txt, 12.0, Font::Medium, imp_col);
                    }
                    let imp_tip = lang::shortcuts(lang::tr_s("Import workspace bundle, model, notes or recipes (⇧⌘I)"));
                    if imp_hov {
                        ui.tooltip(imp_r, imp_tip.clone());
                    }
                    if ui.clicked(imp_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, imp_r, &imp_tip, imp_on) {
                        self.close_overlays();
                        self.port.show(super::port::Tab::Import);
                    }
                    let sep2 = ui.at(grp_r, lead_dx, 1.0, grp_r.y + 6.0, grp_r.h - 12.0);
                    ui.canvas.fill_rect(sep2, t.border.with_alpha(0.65));

                    // Export segment
                    let exp_r = ui.at(grp_r, lead_dx, exp_w, grp_r.y, grp_r.h);
                    let exp_on = self.port.open && self.port.active_tab() == super::port::Tab::Export;
                    let exp_hov = ui.hover(exp_r);
                    if exp_hov || exp_on {
                        ui.canvas.fill_round_rect(exp_r.pad(2.0, 2.0, 2.0, 2.0), 6.0, if exp_on { t.series.with_alpha(0.16) } else { t.wash });
                    }
                    if exp_hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    let exp_col = if exp_on { t.series_strong } else if exp_hov { t.ink } else { t.ink2 };
                    if compact_tools {
                        draw_tray_arrow(ui, Rect::new(exp_r.x + (exp_r.w - 12.0) * 0.5, exp_r.y + (exp_r.h - 12.0) * 0.5, 12.0, 12.0), true, exp_col);
                    } else {
                        let tw = ui.text_width(exp_txt, 12.0, Font::Medium);
                        let dx = ((exp_r.w - (12.0 + 5.0 + tw)) * 0.5).max(8.0);
                        draw_tray_arrow(ui, ui.at(exp_r, dx, 12.0, exp_r.y + (exp_r.h - 12.0) * 0.5, 12.0), true, exp_col);
                        ui.label(ui.at(exp_r, dx + 17.0, tw + 2.0, exp_r.y, exp_r.h), exp_txt, 12.0, Font::Medium, exp_col);
                    }
                    let exp_tip = lang::shortcuts(lang::tr_s("Export report, workspace bundle, notes or recipes (⇧⌘E)"));
                    if exp_hov {
                        ui.tooltip(exp_r, exp_tip.clone());
                    }
                    if ui.clicked(exp_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, exp_r, &exp_tip, exp_on) {
                        self.close_overlays();
                        self.port.show(super::port::Tab::Export);
                    }
                    exclude.push(grp_r);
                    rest_next = r_after_grp;
                }

                // 6. Sleek inset command-palette pill: `[🔍 Search   ⌘K]` when wide, or compact `[🔍]` button.
                let search_txt = lang::tr_s("Search");
                let kbd = format!("{}K", lang::MOD);
                let txt_w = ui.text_width(search_txt, 12.0, Font::Regular);
                let kbd_w = (ui.text_width(&kbd, 10.5, Font::Medium) + 10.0).max(26.0);
                let full_sw = (10.0 + 12.0 + 6.0 + txt_w + 12.0 + kbd_w + 8.0).clamp(112.0, 168.0);
                let full_search = rest_next.w >= full_sw + 16.0 + model_margin;
                if full_search || rest_next.w >= 46.0 + if self.ctx.model.is_some() { 120.0 } else { 12.0 } {
                    let sw = if full_search { full_sw } else { 32.0 };
                    let (s_slot, r_after) = ui.trail(rest_next, sw + 8.0);
                    let s_r = Rect::new(if ui.state.rtl { s_slot.x + 8.0 } else { s_slot.x }, ctrl_y, sw, ctrl_h);
                    let shov = ui.hover(s_r);
                    ui.canvas.fill_round_rect(s_r, 8.0, if shov { t.inset.mix(t.ink, 0.06) } else { t.inset });
                    if t.high_contrast {
                        ui.canvas.stroke_round_rect(s_r, 8.0, 1.0, t.border);
                    }
                    if shov {
                        ui.set_cursor(Cursor::Hand);
                        ui.tooltip(s_r, lang::shortcuts(&lang::tr("Search all views, workflows, and actions (⌘K)")));
                    }
                    let scol = if shov { t.ink } else { t.muted };
                    if full_search {
                        draw_search_icon(ui, ui.at(s_r, 9.0, 12.0, s_r.y + (s_r.h - 12.0) * 0.5, 12.0), scol);
                        ui.label(ui.at(s_r, 26.0, txt_w + 4.0, s_r.y, s_r.h), search_txt, 12.0, Font::Regular, if shov { t.ink } else { t.ink2 });
                        let key_r = ui.at(s_r, s_r.w - kbd_w - 6.0, kbd_w, s_r.y + (s_r.h - 18.0) * 0.5, 18.0);
                        ui.canvas.fill_round_rect(key_r, 4.5, t.surface);
                        if t.high_contrast {
                            ui.canvas.stroke_round_rect(key_r, 4.5, 1.0, t.border);
                        }
                        ui.label_center(key_r, &kbd, 10.5, Font::Medium, t.muted);
                    } else {
                        draw_search_icon(ui, Rect::new(s_r.x + (s_r.w - 12.0) * 0.5, s_r.y + (s_r.h - 12.0) * 0.5, 12.0, 12.0), scol);
                    }
                    if ui.clicked(s_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, s_r, search_txt, self.palette.open) {
                        if !self.palette.open {
                            self.close_overlays();
                        }
                        self.palette.toggle(ui);
                    }
                    exclude.push(s_r);
                    rest_next = r_after;
                }
            }

            // Crisp green update action button whenever a newer GitHub Release is available (or installing).
            if let Some(rel) = self.ctx.update.visible_update(&self.ctx.settings).cloned() {
                let dl_frac = self.ctx.update.download.as_ref().map(|j| j.progress.get().0);
                let ulbl = if let Some(frac) = dl_frac {
                    format!("{}%", (frac * 100.0).round().clamp(0.0, 100.0) as u32)
                } else if rest_next.w >= 148.0 {
                    lang::trf("Update v{}", &[&rel.version])
                } else {
                    format!("v{}", rel.version)
                };
                let txt_w = ui.text_width(&ulbl, 12.0, Font::Bold);
                let uw = (txt_w + 30.0).clamp(64.0, 156.0);
                if rest_next.w >= uw + 10.0 {
                    let (u_slot, r_after) = ui.trail(rest_next, uw + 6.0);
                    let u_r = Rect::new(if ui.state.rtl { u_slot.x + 6.0 } else { u_slot.x }, ctrl_y, uw, ctrl_h);
                    let uhov = ui.hover(u_r);
                    ui.canvas.fill_round_rect(u_r, 8.0, t.good.with_alpha(if uhov || self.ctx.update.modal_open { 0.24 } else { 0.14 }));
                    if t.high_contrast {
                        ui.canvas.stroke_round_rect(u_r, 8.0, 1.0, t.good);
                    }
                    let utip = lang::trf("ModelDive {} is available — click to download & install", &[&rel.version]);
                    if uhov {
                        ui.set_cursor(Cursor::Hand);
                        ui.tooltip(u_r, utip.clone());
                    }
                    let icon_box = ui.at(u_r, 8.0, 10.0, u_r.y + (u_r.h - 10.0) * 0.5, 10.0);
                    super::update_ui::draw_update_arrow(ui, icon_box.x + 5.0, icon_box.y + 5.0, 9.0, t.good);
                    ui.label(ui.at(u_r, 21.0, txt_w + 4.0, u_r.y, u_r.h), &ulbl, 12.0, Font::Bold, t.good);
                    if ui.clicked(u_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, u_r, &utip, self.ctx.update.modal_open) {
                        self.open_update_modal();
                    }
                    exclude.push(u_r);
                    rest_next = r_after;
                }
            }
            self.topbar_overflow = false;
            rest_next
        } else {
            // Narrow window (< 760 pt): expose Tour, Import, Export, Split, Search & Update inside a compact `⋯` overflow menu.
            let more_w = 32.0;
            let (m_slot, rest2) = ui.trail(rest, more_w + 6.0);
            let more_r = Rect::new(if ui.state.rtl { m_slot.x + 6.0 } else { m_slot.x }, ctrl_y, more_w, ctrl_h);
            let mhov = ui.hover(more_r);
            ui.canvas.fill_round_rect(more_r, 8.0, if self.topbar_overflow { t.series.with_alpha(0.18) } else if mhov { t.inset.mix(t.ink, 0.08) } else { t.inset });
            if t.high_contrast {
                ui.canvas.stroke_round_rect(more_r, 8.0, 1.0, if self.topbar_overflow { t.series } else { t.border });
            }
            if mhov {
                ui.set_cursor(Cursor::Hand);
            }
            ui.label_center(more_r, "⋯", 16.0, Font::Bold, if self.topbar_overflow { t.series_strong } else if mhov { t.ink } else { t.ink2 });
            if self.ctx.update.visible_update(&self.ctx.settings).is_some() {
                let dot_x = if ui.state.rtl { more_r.x + 5.0 } else { more_r.right() - 5.0 };
                ui.canvas.fill_circle(dot_x, more_r.y + 6.0, 3.0, t.good);
            }
            let more_tip = lang::tr("More actions");
            if mhov {
                ui.tooltip(more_r, more_tip.clone());
            }
            if ui.clicked(more_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, more_r, &more_tip, self.topbar_overflow) {
                let next = !self.topbar_overflow;
                self.jobs_open = false;
                self.results.open = false;
                self.topbar_overflow = next;
            }
            TOPBAR_MORE.with(|c| c.set(Some(more_r)));
            exclude.push(more_r);
            rest2
        };
        // Always keep the empty top bar acting as a native macOS titlebar (drag to move / expand
        // to full screen at the top edge, double-click to Fill) so WindowServer never drops the
        // CGS drag region while centered modals are open.
        if !ui.state.fullscreen {
            ui.set_titlebar(r, &exclude);
        }
        let mid = if ui.state.rtl { rest.pad(12.0, 0.0, 0.0, 0.0) } else { rest.pad(0.0, 0.0, 12.0, 0.0) };
        if let Some(job) = self.ctx.opening.as_mut() {
            let (k, m) = job.progress.get();
            let sr = ui.at(mid, 0.0, 20.0, mid.y, mid.h);
            ui.spinner(sr.x + 10.0, sr.y + sr.h / 2.0, 7.0);
            ui.label(ui.at(mid, 26.0, (mid.w - 26.0).max(0.0), mid.y, mid.h), &format!("{m}…"), 13.0, Font::Regular, t.ink2);
            let _ = k;
        } else if let Some(m) = self.ctx.model.as_mut() {
            let name = m.name();
            let full_w = ui.text_width(&name, 14.0, Font::Medium);
            let max_name_w = (mid.w - 64.0).max(40.0).min(mid.w);
            let w = full_w.min(max_name_w);
            let name_r = ui.at(mid, 0.0, w, mid.y, mid.h);
            ui.canvas.push_clip(name_r);
            ui.label(name_r, &name, 14.0, Font::Medium, t.ink);
            ui.canvas.pop_clip();
            if full_w > w && ui.hover(name_r) {
                ui.tooltip(name_r, name.clone());
            }
            let rtl = ui.state.rtl;
            let mut x = if rtl { mid.right() - w - 12.0 } else { mid.x + w + 12.0 };
            let params = m.summary.get("params").and_then(Json::as_f64).unwrap_or(0.0);
            let fmt = m.summary.get("format").and_then(Json::as_str).unwrap_or("").to_string();
            let label = chip_label(m.kind, m.summary.at(&["kind", "label"]).and_then(Json::as_str).unwrap_or(""), m.family.family).to_string();
            // Screen readers: the model name and its chips as read-only text in a group.
            let group = modeldive_ui::id("topbar.model");
            let mut gn = modeldive_ui::a11y::Node::new(group, modeldive_ui::a11y::Role::Group, &crate::lang::tr("Open model"), mid);
            gn.value = Some(name.clone());
            ui.a11y_node(gn);
            let text_node = |ui: &mut Ui, r: Rect, s: &str, k: u64| {
                let mut n = modeldive_ui::a11y::Node::new(group ^ (k + 1).rotate_left(17), modeldive_ui::a11y::Role::StaticText, s, r);
                n.parent = Some(group);
                ui.a11y_node(n);
            };
            text_node(ui, name_r, &name, 0);
            for (k, (s, c)) in [(util::count(params), t.series_strong), (lang::tr_dyn(&fmt.to_uppercase()), t.ink2), (lang::tr_dyn(&label), t.ink2)].into_iter().enumerate() {
                if s.is_empty() {
                    continue;
                }
                let by = mid.y + (mid.h - 20.0) / 2.0;
                let bw = ui.text_width(&s, 11.5, Font::Medium) + 14.0;
                if rtl {
                    if x - bw > mid.x + 60.0 {
                        ui.badge(x - bw, by, &s, c);
                        text_node(ui, Rect::new(x - bw, by, bw, 20.0), &s, k as u64 + 1);
                        x -= bw + 6.0;
                    }
                } else if x + bw < mid.right() - 60.0 {
                    let drawn_w = ui.badge(x, by, &s, c);
                    text_node(ui, Rect::new(x, by, drawn_w, 20.0), &s, k as u64 + 1);
                    x += drawn_w + 6.0;
                }
            }
            match m.status_state() {
                EngineState::Loading(k, msg) => {
                    let avail = if rtl { (x - mid.x).max(0.0) } else { (mid.right() - x).max(0.0) };
                    let bar_w = 108.0;
                    if avail >= bar_w + 16.0 {
                        let pr = ui.at(mid, mid.w - bar_w - 8.0, bar_w, mid.y + mid.h / 2.0 - 2.0, 4.0);
                        ui.progress(pr, k);
                        let msg_w = (ui.text_width(&msg, 12.0, Font::Regular) + 8.0).min(168.0);
                        if avail >= bar_w + msg_w + 26.0 {
                            ui.label_right(ui.at(mid, mid.w - bar_w - 16.0 - msg_w, msg_w, mid.y, mid.h), &msg, 12.0, Font::Regular, t.muted);
                        }
                        if !ui.state.reduced_motion {
                            ui.state.animating = true;
                        }
                    }
                }
                EngineState::Ready => {
                    let ready = lang::tr("● Engine ready");
                    let rw = ui.text_width(&ready, 12.0, Font::Regular) + 14.0;
                    let pad = 16.0;
                    let fits = if rtl { x > mid.x + rw + pad } else { x + rw + pad < mid.right() };
                    if fits {
                        let rr = ui.at(mid, mid.w - rw - pad, rw, mid.y, mid.h);
                        if rtl {
                            ui.label(rr, &ready, 12.0, Font::Regular, t.good);
                        } else {
                            ui.label_right(rr, &ready, 12.0, Font::Regular, t.good);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Popover menu anchored under the narrow-window Topbar `⋯` button so every toolbar command
    /// remains reachable below 760 pt.
    pub(crate) fn topbar_overflow_popover(&mut self, ui: &mut Ui, top: Rect, allow_escape: bool) {
        if !self.topbar_overflow {
            return;
        }
        let t = ui.theme.clone();
        let anchor = TOPBAR_MORE.with(|c| c.get()).unwrap_or(Rect::new(top.right() - 40.0, top.y, 32.0, top.h));
        let has_split = !self.showing_welcome || self.ctx.model.is_some();
        let update_ver = self.ctx.update.visible_update(&self.ctx.settings).map(|r| r.version.clone());
        let rows = 6usize + usize::from(has_split) + usize::from(update_ver.is_some());
        let mw = 236.0f32.min(top.w - 24.0);
        let mh = 12.0 + rows as f32 * 30.0;
        let mx = if ui.state.rtl {
            anchor.x.clamp(top.x + 8.0, (top.right() - mw - 8.0).max(top.x + 8.0))
        } else {
            (anchor.right() - mw).clamp(top.x + 8.0, (top.right() - mw - 8.0).max(top.x + 8.0))
        };
        let card = Rect::new(mx, top.bottom() + 4.0, mw, mh);
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 3.0, card.w, card.h), 8.0, modeldive_ui::canvas::Color::rgba(0, 0, 0, 0.2));
        ui.canvas.fill_round_rect(card, 8.0, t.surface);
        ui.canvas.stroke_round_rect(card, 8.0, 1.0, t.border);

        let mut y = card.y + 6.0;
        let mut clicked_any = false;
        let mut item = |ui: &mut Ui, label: &str, col: modeldive_ui::canvas::Color| -> bool {
            let r = Rect::new(card.x + 6.0, y, card.w - 12.0, 28.0);
            y += 30.0;
            let hov = ui.hover(r);
            if hov {
                ui.canvas.fill_round_rect(r, 5.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.label(ui.at(r, 10.0, r.w - 20.0, r.y, r.h), label, 12.5, Font::Regular, if hov { t.ink } else { col });
            ui.clicked(r)
        };

        let mode_lbl = if self.ctx.settings.is_advanced() {
            lang::tr("Switch to Simple layout")
        } else {
            lang::tr("Switch to Advanced layout")
        };
        if item(ui, &mode_lbl, t.series_strong) {
            self.set_advanced_layout(!self.ctx.settings.advanced_controls);
            clicked_any = true;
        }
        let tour_l = lang::tr("Take the interactive app tour");
        if item(ui, &tour_l, t.ink2) {
            self.open_tour(0);
            clicked_any = true;
        }
        let setup_l = lang::tr("Personalise workspace");
        if item(ui, &setup_l, t.ink2) {
            self.open_onboarding();
            clicked_any = true;
        }
        let search_l = format!("{} ({}K)", lang::tr_s("Search"), lang::MOD);
        if item(ui, &search_l, t.ink2) {
            self.close_overlays();
            self.palette.toggle(ui);
            clicked_any = true;
        }
        let imp_l = format!("↓ {}", lang::tr_s("Import"));
        if item(ui, &imp_l, t.ink2) {
            self.close_overlays();
            self.port.show(super::port::Tab::Import);
            clicked_any = true;
        }
        let exp_l = format!("↑ {}", lang::tr_s("Export"));
        if item(ui, &exp_l, t.ink2) {
            self.close_overlays();
            self.port.show(super::port::Tab::Export);
            clicked_any = true;
        }
        if has_split {
            let sp_l = format!("{} ({}\\)", lang::tr_s("Split"), lang::MOD);
            if item(ui, &sp_l, t.ink2) {
                self.toggle_split();
                clicked_any = true;
            }
        }
        if let Some(ver) = update_ver {
            let ul = lang::trf("Update available (v{})", &[&ver]);
            if item(ui, &ul, t.good) {
                self.open_update_modal();
                clicked_any = true;
            }
        }

        if clicked_any || (allow_escape && ui.input.key(modeldive_ui::Key::Escape)) || (ui.input.pressed && !ui.hover(card) && !ui.hover(anchor)) {
            self.topbar_overflow = false;
        }
    }
}

static PREWARM_ICON_48: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();

/// Pre-render the 48 px Retina topbar icon on a background thread during startup so Frame 0
/// never pays the SDF rasterisation cost on the main thread.
pub(crate) fn prewarm_icon() {
    if PREWARM_ICON_48.get().is_some() {
        return;
    }
    let _ = std::thread::Builder::new().name("topbar-icon".into()).spawn(|| {
        let _ = PREWARM_ICON_48.get_or_init(|| crate::icon::render_fast(48).px);
    });
}

thread_local! {
    static TOPBAR_ASK: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static TOPBAR_OPEN: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static TOPBAR_MODE: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static TOPBAR_MORE: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static TOPBAR_HISTORY: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static TOPBAR_ICON: std::cell::RefCell<Option<(Vec<u32>, usize)>> = const { std::cell::RefCell::new(None) };
}

/// Where the top bar drew the Navigation & History pill last (anchors the top History popover).
pub fn history_rect() -> Option<Rect> {
    TOPBAR_HISTORY.with(|c| c.get())
}

/// Where the top bar drew "Ask AI" last (scripted flows and tour spotlight).
pub fn ask_rect() -> Option<Rect> {
    TOPBAR_ASK.with(|c| c.get())
}

/// Where the top bar drew "Open…" last (tour spotlight).
pub fn open_rect() -> Option<Rect> {
    TOPBAR_OPEN.with(|c| c.get())
}

/// Where the top bar drew the "Simple | Advanced" layout switch last (tour spotlight).
pub fn mode_rect() -> Option<Rect> {
    TOPBAR_MODE.with(|c| c.get())
}

/// Where the top bar drew the compact "…" overflow button last (tour spotlight fallback).
pub fn more_rect() -> Option<Rect> {
    TOPBAR_MORE.with(|c| c.get())
}

/// The model-kind chip: the registry family when it is known (it names every kind, text-to-text,
/// vision, CLIP…), else the modality guess, else the runner kind.
pub fn chip_label<'a>(kind: crate::ModelKind, guess: &'a str, family: &'static modeldive_engine::family::Family) -> &'a str {
    if family.id != "unknown" {
        family.name
    } else if !guess.is_empty() && !guess.starts_with("Unknown") {
        guess
    } else if kind != crate::ModelKind::Unknown {
        kind.title()
    } else {
        guess
    }
}

#[cfg(test)]
mod tests {
    use super::chip_label;
    use crate::ModelKind;
    use modeldive_engine::family::{self, FAMILIES};

    const KINDS: &[ModelKind] = &[ModelKind::TextGeneration, ModelKind::Translation, ModelKind::SpeechToText, ModelKind::Encoder, ModelKind::VisionEncoder, ModelKind::Unknown];

    #[test]
    fn every_family_shows_its_own_name_for_every_kind() {
        for f in FAMILIES.iter().filter(|f| f.id != "unknown") {
            for &k in KINDS {
                for guess in ["", "Language model", "Vision model", "Unknown model type"] {
                    assert_eq!(chip_label(k, guess, f), f.name, "{} / {k:?} / {guess}", f.id);
                }
            }
        }
        assert_eq!(chip_label(ModelKind::TextGeneration, "Language model", family::by_id("text2text")), family::by_id("text2text").name);
    }

    #[test]
    fn unknown_family_falls_back_to_guess_then_kind() {
        let u = family::unknown();
        for &k in KINDS.iter().filter(|k| **k != ModelKind::Unknown) {
            assert_eq!(chip_label(k, "", u), k.title());
            assert_eq!(chip_label(k, "Unknown model type", u), k.title());
            assert_eq!(chip_label(k, "Vision model", u), "Vision model");
        }
    }
}
