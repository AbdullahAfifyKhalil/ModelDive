//! The bar along the top: the app's name, the open model and its engine, Open….
use crate::lang;

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::{util, EngineState, Studio};

impl Studio {
    pub(crate) fn topbar(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.page);
        ui.canvas.fill_rect(Rect::new(r.x, r.bottom() - 1.0, r.w, 1.0), t.border.with_alpha(0.5));
        // Room for the macOS window traffic lights when windowed (unified toolbar ends at x=79);
        // normal margin in Full Screen and on Windows/Linux.
        let left_pad = if cfg!(target_os = "macos") && !ui.state.fullscreen { 92.0 } else { 14.0 };
        let inner = r.pad(left_pad, 0.0, 14.0, 0.0);
        let (left, rest) = ui.lead(inner, 152.0);
        let brand = ui.at(left, 0.0, 128.0, left.y + 8.0, left.h - 16.0);
        if ui.hover(brand) {
            ui.set_cursor(modeldive_ui::Cursor::Hand);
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
        let open_label = lang::tr("Open…");
        let open_w = (ui.text_width(&open_label, 13.0, Font::Medium) + 28.0).max(96.0);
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
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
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
        let (open_r, rest) = ui.trail(rest, open_w);
        let open_btn = Rect::new(open_r.x, r.y + (r.h - 30.0) / 2.0, open_w, 30.0);
        TOPBAR_OPEN.with(|c| c.set(Some(open_btn)));
        if ui.button(open_btn, &open_label, ButtonKind::Primary) || (!self.modal_open() && ui.input.command_key('o')) {
            modeldive_ui::request_open(true);
        }
        // "Ask AI" beside Open, showing the assistant's state.
        let look = self.assistant_look(ui.input.time);
        let ask = lang::tr("Ask AI");
        let ask_w = ui.text_width(&format!("✦ {ask}"), 13.0, Font::Medium) + 30.0;
        let (ask_r, rest) = ui.trail(rest, ask_w + 8.0);
        let ask_r = Rect::new(if ui.state.rtl { ask_r.x + 8.0 } else { ask_r.x }, r.y + (r.h - 30.0) / 2.0, ask_w, 30.0);
        TOPBAR_ASK.with(|c| c.set(Some(ask_r)));
        if super::ask::ask_button(ui, ask_r, look, &ask, &super::ask::ask_tip(look)) {
            self.toggle_assistant();
        }
        // Seamless toolbar items beside Ask AI on roomy windows.
        // Simple mode keeps the chrome calm (Simple|Advanced · Tour · Ask AI · Open…);
        // Advanced mode adds Import, Export, Split, and Search.
        exclude.push(ask_r);
        exclude.push(open_btn);
        let advanced = self.ctx.settings.is_advanced();
        TOPBAR_MODE.with(|c| c.set(None));
        let rest = if r.w >= 760.0 {
            // Pure-Canvas vector play triangle + Tour label (avoids emoji play glyphs on Linux).
            let tour_txt = lang::tr("Tour");
            let tour_txt_w = ui.text_width(&tour_txt, 12.5, Font::Medium);
            let tour_w = (tour_txt_w + 30.0).max(62.0);
            let (tr_slot, rest2) = ui.trail(rest, tour_w + 4.0);
            let tour_r = Rect::new(if ui.state.rtl { tr_slot.x + 4.0 } else { tr_slot.x }, r.y + (r.h - 28.0) / 2.0, tour_w, 28.0);
            let hover = ui.hover(tour_r);
            if hover || self.tour.open {
                ui.canvas.fill_round_rect(tour_r, 6.0, if self.tour.open { t.series.with_alpha(0.16) } else { t.wash });
            }
            if hover {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            let tour_col = if self.tour.open { t.series_strong } else if hover { t.ink } else { t.ink2 };
            let tri_box = ui.at(tour_r, 8.0, 10.0, tour_r.y + (tour_r.h - 10.0) * 0.5, 10.0);
            let tcx = tri_box.x + 4.0;
            let tcy = tri_box.y + 5.0;
            ui.canvas.fill_triangle([(tcx - 2.4, tcy - 4.0), (tcx + 3.8, tcy), (tcx - 2.4, tcy + 4.0)], tour_col);
            ui.label(ui.at(tour_r, 21.0, tour_txt_w + 4.0, tour_r.y, tour_r.h), &tour_txt, 12.5, Font::Medium, tour_col);
            let tip = lang::tr("Take the interactive app tour");
            if hover {
                ui.tooltip(tour_r, tip.clone());
            }
            if ui.clicked(tour_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, tour_r, &tip, self.tour.open) {
                self.open_tour(0);
            }
            exclude.push(tour_r);

            // Global Simple | Advanced workspace layout switcher (always 1 click away).
            let mode_w = crate::components::disclosure_width(ui).clamp(118.0, 176.0);
            let (mode_slot, mut rest_next) = ui.trail(rest2, mode_w + 6.0);
            let mode_r = Rect::new(if ui.state.rtl { mode_slot.x + 6.0 } else { mode_slot.x }, r.y + (r.h - 28.0) / 2.0, mode_w, 28.0);
            TOPBAR_MODE.with(|c| c.set(Some(mode_r)));
            let mut adv_val = self.ctx.settings.advanced_controls;
            if crate::components::disclosure_toggle(ui, mode_r, &mut adv_val) {
                self.set_advanced_layout(adv_val);
            }
            exclude.push(mode_r);

            if advanced {
                // Two separate toolbar buttons side-by-side in reading order: [↓ Import] [↑ Export]
                // (compact ↓ / ↑ icons below 1040 pt). Carve Export first from the trailing edge so
                // Import sits immediately before Export in both LTR and RTL layouts.
                let compact_port = r.w < 1120.0;
                let exp_lbl = if compact_port {
                    "↑".to_string()
                } else {
                    format!("↑ {}", lang::tr_s("Export"))
                };
                let exp_w = (ui.text_width(&exp_lbl, 12.5, Font::Medium) + if compact_port { 14.0 } else { 18.0 }).max(30.0);
                let (exp_slot, rest_exp) = ui.trail(rest_next, exp_w + 4.0);
                let exp_r = Rect::new(if ui.state.rtl { exp_slot.x + 4.0 } else { exp_slot.x }, r.y + (r.h - 28.0) / 2.0, exp_w, 28.0);
                let exp_on = self.port.open && self.port.active_tab() == super::port::Tab::Export;
                let exp_hov = ui.hover(exp_r);
                if exp_hov || exp_on {
                    ui.canvas.fill_round_rect(exp_r, 6.0, if exp_on { t.series.with_alpha(0.16) } else { t.wash });
                }
                if exp_hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                ui.label_center(exp_r, &exp_lbl, 12.5, Font::Medium, if exp_on { t.series_strong } else if exp_hov { t.ink } else { t.ink2 });
                let exp_tip = lang::shortcuts(lang::tr_s("Export report, workspace bundle, notes or recipes (⇧⌘E)"));
                if exp_hov {
                    ui.tooltip(exp_r, exp_tip.clone());
                }
                if ui.clicked(exp_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, exp_r, &exp_tip, exp_on) {
                    self.close_overlays();
                    self.port.show(super::port::Tab::Export);
                }
                exclude.push(exp_r);

                let imp_lbl = if compact_port {
                    "↓".to_string()
                } else {
                    format!("↓ {}", lang::tr_s("Import"))
                };
                let imp_w = (ui.text_width(&imp_lbl, 12.5, Font::Medium) + if compact_port { 14.0 } else { 18.0 }).max(30.0);
                let (imp_slot, rest3) = ui.trail(rest_exp, imp_w + 4.0);
                let imp_r = Rect::new(if ui.state.rtl { imp_slot.x + 4.0 } else { imp_slot.x }, r.y + (r.h - 28.0) / 2.0, imp_w, 28.0);
                let imp_on = self.port.open && self.port.active_tab() == super::port::Tab::Import;
                let imp_hov = ui.hover(imp_r);
                if imp_hov || imp_on {
                    ui.canvas.fill_round_rect(imp_r, 6.0, if imp_on { t.series.with_alpha(0.16) } else { t.wash });
                }
                if imp_hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                ui.label_center(imp_r, &imp_lbl, 12.5, Font::Medium, if imp_on { t.series_strong } else if imp_hov { t.ink } else { t.ink2 });
                let imp_tip = lang::shortcuts(lang::tr_s("Import workspace bundle, model, notes or recipes (⇧⌘I)"));
                if imp_hov {
                    ui.tooltip(imp_r, imp_tip.clone());
                }
                if ui.clicked(imp_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, imp_r, &imp_tip, imp_on) {
                    self.close_overlays();
                    self.port.show(super::port::Tab::Import);
                }
                exclude.push(imp_r);
                rest_next = rest3;

                // Split-pane toggle (crisp vector split glyph + Split, ⌘\) when viewing any view.
                // Drawing the split glyph directly avoids a ~4.5 ms CoreText fallback font cascade on U+25EB.
                if r.w >= 960.0 && (!self.showing_welcome || self.ctx.model.is_some()) {
                    let split_on = self.split_view.is_some();
                    let show_txt = r.w >= 1140.0;
                    let sp_txt = lang::tr_s("Split");
                    let icon_w = 12.0;
                    let txt_w = if show_txt { ui.text_width(sp_txt, 12.5, Font::Medium) } else { 0.0 };
                    let sp_w = if show_txt { (icon_w + 5.0 + txt_w + 16.0).max(58.0) } else { 30.0 };
                    let (sp_slot, r_after) = ui.trail(rest_next, sp_w + 4.0);
                    let sp_r = Rect::new(if ui.state.rtl { sp_slot.x + 4.0 } else { sp_slot.x }, r.y + (r.h - 28.0) / 2.0, sp_w, 28.0);
                    let sphov = ui.hover(sp_r);
                    if sphov || split_on {
                        ui.canvas.fill_round_rect(sp_r, 6.0, if split_on { t.series.with_alpha(0.16) } else { t.wash });
                    }
                    if sphov {
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                    }
                    let sp_col = if split_on { t.series_strong } else if sphov { t.ink } else { t.ink2 };
                    let glyph_r = if show_txt {
                        ui.at(sp_r, 8.0, icon_w, sp_r.y + (sp_r.h - 10.0) * 0.5, 10.0)
                    } else {
                        Rect::new(sp_r.x + (sp_r.w - icon_w) * 0.5, sp_r.y + (sp_r.h - 10.0) * 0.5, icon_w, 10.0)
                    };
                    ui.canvas.stroke_round_rect(glyph_r, 2.0, 1.2, sp_col);
                    ui.canvas.fill_rect(Rect::new((glyph_r.x + icon_w * 0.5).round(), glyph_r.y + 1.0, 1.0, 8.0), sp_col);
                    if show_txt {
                        ui.label(ui.at(sp_r, 8.0 + icon_w + 5.0, txt_w + 2.0, sp_r.y, sp_r.h), sp_txt, 12.5, Font::Medium, sp_col);
                    }
                    let sptip = lang::shortcuts(lang::tr_s("Open a synced side-by-side companion view (⌘\\)"));
                    if sphov {
                        ui.tooltip(sp_r, sptip.clone());
                    }
                    if ui.clicked(sp_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, sp_r, &sptip, split_on) {
                        self.toggle_split();
                    }
                    exclude.push(sp_r);
                    rest_next = r_after;
                }

                // Quiet borderless "Search ⌘K" trigger on roomy windows in Advanced mode.
                if r.w >= 1220.0 {
                    let search_lbl = format!("{} {}K", lang::tr_s("Search"), lang::MOD);
                    let sw = (ui.text_width(&search_lbl, 12.0, Font::Regular) + 18.0).clamp(72.0, 136.0);
                    let (s_slot, r_after) = ui.trail(rest_next, sw + 4.0);
                    let s_r = Rect::new(if ui.state.rtl { s_slot.x + 4.0 } else { s_slot.x }, r.y + (r.h - 28.0) / 2.0, sw, 28.0);
                    let shov = ui.hover(s_r);
                    if shov {
                        ui.canvas.fill_round_rect(s_r, 6.0, t.wash);
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                        ui.tooltip(s_r, lang::shortcuts(&lang::tr("Search all views, workflows, and actions (⌘K)")));
                    }
                    ui.label_center(s_r, &search_lbl, 12.0, Font::Regular, if shov { t.ink } else { t.muted });
                    if ui.clicked(s_r) {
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
                } else if r.w >= 920.0 {
                    lang::trf("Update v{}", &[&rel.version])
                } else {
                    format!("v{}", rel.version)
                };
                let txt_w = ui.text_width(&ulbl, 12.0, Font::Bold);
                let uw = (txt_w + 28.0).clamp(62.0, 152.0);
                let (u_slot, r_after) = ui.trail(rest_next, uw + 6.0);
                let u_r = Rect::new(if ui.state.rtl { u_slot.x + 6.0 } else { u_slot.x }, r.y + (r.h - 28.0) / 2.0, uw, 28.0);
                let uhov = ui.hover(u_r);
                ui.canvas.fill_round_rect(u_r, 6.0, t.good.with_alpha(if uhov || self.ctx.update.modal_open { 0.24 } else { 0.14 }));
                ui.canvas.stroke_round_rect(u_r, 6.0, 1.0, t.good.with_alpha(if uhov || self.ctx.update.modal_open { 0.60 } else { 0.32 }));
                let utip = lang::trf("ModelDive {} is available — click to download & install", &[&rel.version]);
                if uhov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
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
            self.topbar_overflow = false;
            rest_next
        } else {
            // Narrow window (< 760 pt): expose Tour, Import, Export, Split, Search & Update inside a compact `⋯` overflow menu.
            let more_w = 32.0;
            let (m_slot, rest2) = ui.trail(rest, more_w + 4.0);
            let more_r = Rect::new(if ui.state.rtl { m_slot.x + 4.0 } else { m_slot.x }, r.y + (r.h - 28.0) / 2.0, more_w, 28.0);
            let mhov = ui.hover(more_r);
            if mhov || self.topbar_overflow {
                ui.canvas.fill_round_rect(more_r, 6.0, if self.topbar_overflow { t.series.with_alpha(0.16) } else { t.wash });
            }
            if mhov {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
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
                    let rw = ui.text_width(&ready, 12.0, Font::Regular) + 12.0;
                    let fits = if rtl { x > mid.x + rw } else { x + rw < mid.right() };
                    if fits {
                        ui.label_right(ui.at(mid, mid.w - rw, rw, mid.y, mid.h), &ready, 12.0, Font::Regular, t.good);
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
    static TOPBAR_ICON: std::cell::RefCell<Option<(Vec<u32>, usize)>> = const { std::cell::RefCell::new(None) };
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
