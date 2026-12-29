//! `modeldive_ui::App` implementation (frame loop, layout, overlays, drop) for `Studio`.

use std::path::PathBuf;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, NoticeKind, Ui};

use crate::{
    assistant, catalog, components, icon, jobs, lang, notes, open, open_kaggle, open_remote, recordings, settings, shell, views, workspace,
    EngineState, Studio,
};

impl modeldive_ui::App for Studio {
    fn title(&self) -> String {
        match &self.ctx.model {
            Some(m) => format!("{} — ModelDive", m.name()),
            None => "ModelDive".into(),
        }
    }

    fn busy(&self) -> bool {
        if std::env::var_os("MODELDIVE_BUSY_LOG").is_some() {
            let jobs: Vec<String> = jobs::active().iter().map(|a| a.label.clone()).collect();
            modeldive_core::log::diag(&format!("busy: api {} opening {} view {} assistant {} jobs {:?} hold {}", self.api_active(), self.ctx.opening.is_some(), self.views.get(self.section).is_some_and(|v| v.busy()), self.assistant.busy(), jobs, self.views.get(self.section).is_some_and(|v| v.snapshot_hold())));
        }
        self.intro.is_animating() || self.film.is_animating() || self.ctx.update.busy() || self.report_job.is_some() || self.port.busy() || self.api_active() || self.ctx.opening.is_some() || self.views.get(self.section).is_some_and(|v| v.busy()) || self.split_view.and_then(|i| self.views.get(i)).is_some_and(|v| v.busy()) || self.assistant.busy() || self.xr.as_ref().is_some_and(|x| !x.hub().peers().is_empty()) || (!jobs::active().is_empty() && !self.views.get(self.section).is_some_and(|v| v.snapshot_hold()))
    }

    fn should_close(&mut self) -> bool {
        if self.in_snapshot || self.headless || modeldive_ui::probing() || self.ctx.update.restart_at.is_some() {
            return true;
        }
        let active_jobs = jobs::active();
        if !active_jobs.is_empty() {
            let recently_warned = self
                .close_warned_at
                .is_some_and(|at| at.elapsed() < std::time::Duration::from_secs(5));
            if !recently_warned {
                self.close_warned_at = Some(std::time::Instant::now());
                self.ctx.notify(
                    modeldive_ui::NoticeKind::Warning,
                    lang::trf("{} background jobs are still running — close again within 5 s to quit anyway.", &[&active_jobs.len()]),
                );
                return false;
            }
        }
        // Flush state cleanly right before window closes.
        if self.ctx.settings != self.saved {
            self.ctx.settings.save();
            self.saved = self.ctx.settings.clone();
        }
        if self.ctx.ws != self.saved_ws {
            if let Some(m) = &self.ctx.model {
                self.ctx.ws.save(&m.path);
            }
            self.saved_ws = self.ctx.ws.clone();
        }
        self.flush_history_sync();
        recordings::finish_all();
        assistant::cli::end_all();
        if let Some(s) = self.server.take() {
            s.stop();
        }
        self.xr = None;
        true
    }

    fn appearance(&self) -> Option<bool> {
        if let Some(d) = self.snapshot_dark.or(self.forced_dark) {
            return Some(d);
        }
        match self.ctx.settings.appearance {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    fn icon(&self) -> Option<Vec<u8>> {
        Some(icon::png(512))
    }

    fn frame(&mut self, ui: &mut Ui) {
        components::help::begin_frame();
        components::help::set_enabled(self.ctx.settings.hover_explanations);
        components::terms::set_hover_enabled(self.ctx.settings.hover_explanations);
        self.poll();
        self.rec_tick();
        // MODELDIVE_RECTS_OUT=file: where the last frame drew its click targets (real-window
        // scripts read it), rewritten when it changes.
        if let Some(p) = std::env::var_os("MODELDIVE_RECTS_OUT") {
            let mut j = shell::ask::rects_json();
            j.insert("view", self.current());
            j.insert("focus", ui.state.focus.map(|f| f as i64));
            j.insert("key_field_focused", ui.state.focus.is_some() && (ui.state.focus == Some(modeldive_ui::id("prov-key")) || ui.state.focus == Some(modeldive_ui::id("assistant-key"))));
            let text = j.to_compact();
            thread_local! { static LAST: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) }; }
            if LAST.with(|l| *l.borrow() != text) {
                let _ = std::fs::write(&p, &text);
                LAST.with(|l| *l.borrow_mut() = text);
            }
        }
        if let Some(m) = &self.ctx.model {
            jobs::set_need(views::hardware::job_need(m), &m.name());
        }
        if ui.input.dialog_cancelled {
            components::results::cancelled();
            if self.port.wants_path() {
                self.port.cancel_path();
            } else {
                if let Some(v) = self.views.get_mut(self.section) {
                    v.cancel_path();
                }
                if let Some(ci) = self.split_view.filter(|&i| i != self.section) {
                    if let Some(cv) = self.views.get_mut(ci) {
                        cv.cancel_path();
                    }
                }
            }
        }
        let showing_view = !self.kaggle.open
            && !self.hub.open
            && !self.port.open
            && !(self.ctx.model.is_none()
                && (self.ctx.opening.is_some()
                    || self.showing_welcome
                    || self.views.get(self.section).is_some_and(|v| !v.works_without_model())));
        let split_companion = self.split_view.filter(|&i| i != self.section && !self.kaggle.open && !self.hub.open && !self.port.open);
        let drop_modal_blocked = self.intro.active || self.film.active || self.onboarding.open || self.tour.open || self.ctx.update.modal_open;
        for path in ui.input.dropped.clone() {
            if self.port.wants_path() {
                if let Some(act) = self.port.path_chosen(&path, &mut self.ctx) {
                    self.apply_port_action(act);
                }
            } else if drop_modal_blocked {
                continue;
            } else if path.strip_prefix("save:").is_some_and(|p| components::results::saved(&mut self.ctx, p)) {
                continue;
            } else if let Some(p) = path.strip_prefix("save:") {
                let comp_wants = split_companion.is_some_and(|ci| self.views.get(ci).is_some_and(|v| v.wants_path()));
                if comp_wants {
                    if let Some(cv) = split_companion.and_then(|ci| self.views.get_mut(ci)) {
                        cv.save_to(&mut self.ctx, p);
                    }
                } else if let Some(v) = self.views.get_mut(self.section) {
                    v.save_to(&mut self.ctx, p);
                }
            } else if shell::port::is_bundle_path(std::path::Path::new(&path)) {
                self.close_overlays();
                self.port.open_dropped_bundle(std::path::Path::new(&path), &mut self.ctx);
            } else if showing_view && self.views.get(self.section).is_some_and(|v| v.wants_path() || v.accepts_drop(&path)) {
                if let Some(v) = self.views.get_mut(self.section) {
                    v.path_chosen(&mut self.ctx, &path);
                }
            } else if let Some(ci) = split_companion.filter(|&ci| self.views.get(ci).is_some_and(|v| v.wants_path() || v.accepts_drop(&path))) {
                if let Some(cv) = self.views.get_mut(ci) {
                    cv.path_chosen(&mut self.ctx, &path);
                }
            } else {
                self.ctx.opening = Some(open(PathBuf::from(path)));
            }
        }
        let t = ui.theme.clone();
        let (w, h) = ui.canvas.size();
        ui.canvas.clear(t.page);
        let all = Rect::new(0.0, 0.0, w, h);
        ui.state.rtl = lang::rtl();
        ui.state.panel_icon = Some(components::emblem::panel_icon);
        if self.film_frame(ui, all) {
            return;
        }
        // Fast path while the launch intro backdrop is 100% opaque: skip drawing the occluded
        // workspace behind it so the intro runs effortlessly at full 120 Hz until fade-out starts.
        if !self.in_snapshot && self.intro.is_opaque(ui.input.time) {
            ui.state.modal_active = true;
            let _ = self.intro.draw_on_page(ui, all, true);
            // Spread cold workspace glyph/icon warm-up (~0.6–1.2 ms/frame) across early opaque
            // intro frames so the dissolve into Welcome never hits a cold-cache frame spike.
            self.prewarm_workspace_step(ui);
            self.api_tick();
            self.server_tick();
            self.xr_tick();
            return;
        }
        let (top, body) = all.take_top(52.0);
        let (status, body) = body.take_bottom(26.0);
        let side_w = if w < 820.0 { 184.0 } else { 224.0 };
        let (side, main) = ui.lead(body, side_w);
        if !self.intro.active
            && !self.onboarding.open
            && !self.tour.open
            && !self.ctx.update.modal_open
            && !self.palette.open
            && !self.port.open
            && ui.input.command_key('j')
        {
            self.toggle_assistant();
        }
        self.shortcuts(ui);
        if !self.intro.active && !self.film.active && !self.onboarding.open && !self.tour.open && !self.pending_first_run_onboarding && !self.pending_first_run_tour {
            self.first_run();
        }
        let pref_w = assistant::width(&self.ctx.settings);
        let avail_w = main.w - 420.0;
        self.assistant_waits = self.ctx.settings.assistant_open && !self.assistant_called && main.w - pref_w.min(avail_w).max(280.0) < 600.0;
        let show_assistant = self.ctx.settings.assistant_open && !self.assistant_waits;
        let assistant_drawer = show_assistant && avail_w < 280.0;
        let (panel, view_main) = if show_assistant && !assistant_drawer {
            ui.trail(main, pref_w.min(avail_w).max(280.0))
        } else if assistant_drawer {
            let drawer_w = main.w.min(360.0);
            let (p, _) = ui.trail(main, drawer_w);
            (p, main)
        } else {
            (Rect::default(), main)
        };
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum EscTarget {
            None,
            Intro,
            Palette,
            Confirm,
            Port,
            Update,
            Onboarding,
            Tour,
            Popover,
            Idea,
            Browser,
            AssistantDrawer,
            CrashNotice,
            Guide,
            SidebarFilter,
        }
        let has_confirm = self.ctx.confirm.as_ref().is_some_and(|c| !c.pending().is_empty());
        let has_popover = self.jobs_open || self.results.open || self.topbar_overflow;
        let has_browser = self.kaggle.open || self.hub.open;
        let has_crash = !self.in_snapshot && crate::crash::pending().is_some();
        // Strictly mirrors top-to-bottom draw Z-order; active dropdown/menu popups own Escape first.
        let esc_target = if !ui.input.key(modeldive_ui::Key::Escape) || ui.state.popup.is_some() {
            EscTarget::None
        } else if self.intro.active {
            EscTarget::Intro
        } else if has_confirm {
            EscTarget::Confirm
        } else if self.palette.open {
            EscTarget::Palette
        } else if self.port.open {
            EscTarget::Port
        } else if self.ctx.update.modal_open {
            EscTarget::Update
        } else if self.tour.open {
            EscTarget::Tour
        } else if self.onboarding.open {
            EscTarget::Onboarding
        } else if has_popover {
            EscTarget::Popover
        } else if self.idea.is_open() {
            EscTarget::Idea
        } else if has_browser {
            EscTarget::Browser
        } else if assistant_drawer {
            EscTarget::AssistantDrawer
        } else if has_crash {
            EscTarget::CrashNotice
        } else if self.guide.playing() {
            EscTarget::Guide
        } else {
            EscTarget::SidebarFilter
        };
        // While a modal overlay (intro, onboarding, update, import/export, palette, tour, popovers) or confirmation sheet is open,
        // prevent underlying views from catching clicks meant for the overlay.
        let blocked = ui.blocked;
        let sheet_rect = components::client_tokens::sheet_bounds(&self.ctx);
        let modal_blocked = if self.intro.active
            || self.onboarding.open
            || self.ctx.update.modal_open
            || self.port.open
            || self.palette.open
            || self.tour.open
            || self.jobs_open
            || self.results.open
            || self.topbar_overflow
            || self.idea.is_open()
        {
            Some(all)
        } else if blocked.is_none() {
            // The guide's card takes the clicks on it; the page beside it stays in reach.
            sheet_rect.or(self.guide.card())
        } else {
            blocked
        };
        ui.blocked = modal_blocked;
        // When the interactive spotlight tour is open (and no higher modal is above it), leave its
        // highlighted live UI landmark clickable while everything dimmed outside stays blocked.
        let tour_active = self.tour.open
            && !self.intro.active
            && !self.onboarding.open
            && !self.ctx.update.modal_open
            && !self.port.open
            && !self.palette.open;
        if tour_active {
            ui.state.spotlight_hole = self.tour.interactive_hole();
            ui.state.spotlight_card = self.tour.card_rect();
        } else {
            ui.state.spotlight_hole = None;
            ui.state.spotlight_card = None;
        }
        // Keep sidebar FocusMode strictly synced with the global Simple/Advanced setting
        // (even when changed from Settings → General or an Assistant capability call).
        if !self.ctx.settings.advanced_controls && self.sidebar_state.focus != shell::sidebar::FocusMode::Simple {
            self.sidebar_state.focus = shell::sidebar::FocusMode::Simple;
        } else if self.ctx.settings.advanced_controls && self.sidebar_state.focus == shell::sidebar::FocusMode::Simple {
            self.sidebar_state.focus = shell::sidebar::FocusMode::All;
        }
        self.guide_before(ui);
        self.sidebar(ui, side, esc_target == EscTarget::SidebarFilter);
        let prev_a11y_skip = ui.state.a11y_skip;
        if assistant_drawer {
            if ui.blocked.is_none() {
                ui.blocked = Some(main);
            }
            // Hide dimmed background view controls from screen readers while the opaque
            // slide-over Assistant drawer covers `main`.
            ui.state.a11y_skip = true;
        }
        let view_main = self.update_banner(ui, view_main);
        let view_main = if self.workflow.is_active() {
            let (wf_bar, rest_main) = view_main.take_top(36.0);
            if let Some(act) = self.workflow.draw_bar(ui, wf_bar) {
                self.apply_workflow_action(act);
            }
            rest_main
        } else {
            view_main
        };
        let content = view_main.inset(20.0);
        // Prevent split pane from ever duplicating the primary view.
        if self.split_view == Some(self.section) {
            self.split_view = None;
        }
        let split_idx = self.split_view.filter(|_| !self.kaggle.open && !self.hub.open && !(self.ctx.model.is_none() && self.showing_welcome) && content.w >= 640.0);
        let mut ask_override_view: Option<&'static str> = None;

        if self.kaggle.open {
            components::header::begin_view();
            match self.kaggle.draw_with_escape(ui, &mut self.ctx, content, esc_target == EscTarget::Browser) {
                Some(shell::kaggle::Action::OpenModel(spec, version, files, licence)) => self.ctx.opening = Some(open_kaggle(*spec, version, files, licence)),
                Some(shell::kaggle::Action::OpenDataset(path, three_d)) => {
                    let view = if three_d { "Datasets 3-D" } else { "Datasets" };
                    if let Some(i) = self.views.iter().position(|v| v.name() == view) {
                        self.views[i].act(&mut self.ctx, "open", &modeldive_core::obj! { "path" => path });
                    }
                    self.select(view);
                }
                None => {}
            }
            if components::header::take_ask() {
                let label = lang::tr("Open from Kaggle");
                self.ctx.ask_draft = Some((lang::trf("Explain what {} is showing right now.", &[&label]), Some((label, "Browsing Kaggle datasets, models, and competitions in ModelDive.".into()))));
            }
        } else if self.hub.open {
            components::header::begin_view();
            match self.hub.draw_with_escape(ui, &mut self.ctx, content, esc_target == EscTarget::Browser) {
                Some(shell::hub::Action::Open(info, chosen)) => self.ctx.opening = Some(open_remote(*info, chosen)),
                Some(shell::hub::Action::Use { repo, hosted }) => self.use_model(&repo, hosted),
                None => {}
            }
            if components::header::take_ask() {
                let label = lang::tr("Models from Hugging Face");
                self.ctx.ask_draft = Some((lang::trf("Explain what {} is showing right now.", &[&label]), Some((label, "Choosing a Hugging Face model to use, download or run on Hugging Face from ModelDive.".into()))));
            }
        } else if self.ctx.model.is_none() && self.ctx.opening.is_some() {
            ui.spinner(content.x + content.w / 2.0, content.y + content.h / 2.5, 14.0);
        } else if self.ctx.model.is_none() && self.showing_welcome {
            self.welcome(ui, view_main);
        } else {
            // Compute primary & optional companion split pane rectangles + RTL-aware draggable divider.
            let (primary_r, companion_r) = if split_idx.is_some() {
                let div_w = 12.0;
                let lead_w = ((content.w - div_w) * self.split_ratio).clamp(260.0, (content.w - div_w - 260.0).max(260.0));
                let rtl = ui.state.rtl;
                let div_x = if rtl { content.right() - lead_w - div_w } else { content.x + lead_w };
                let div_r = Rect::new(div_x, content.y, div_w, content.h);
                if ui.hover(div_r) || self.split_dragging {
                    ui.set_cursor(modeldive_ui::Cursor::ResizeH);
                }
                if ui.hover(div_r) && ui.input.pressed {
                    self.split_dragging = true;
                }
                if !ui.input.down {
                    self.split_dragging = false;
                }
                if self.split_dragging {
                    let raw = if rtl {
                        (content.right() - ui.input.mouse.0) / (content.w - div_w).max(1.0)
                    } else {
                        (ui.input.mouse.0 - content.x) / (content.w - div_w).max(1.0)
                    };
                    self.split_ratio = raw.clamp(0.28, 0.72);
                }
                let lx = div_r.x + div_w * 0.5;
                ui.canvas.fill_rect(Rect::new(lx - 0.5, div_r.y, 1.0, div_r.h), if self.split_dragging || ui.hover(div_r) { t.series } else { t.border });
                let (p_r, c_r) = if rtl {
                    let p_r = Rect::new(div_r.right() + 4.0, content.y, (content.right() - div_r.right() - 4.0).max(200.0), content.h);
                    let c_r = Rect::new(content.x, content.y, (div_r.x - content.x - 4.0).max(200.0), content.h);
                    (p_r, c_r)
                } else {
                    let p_r = Rect::new(content.x, content.y, (lead_w - 4.0).max(200.0), content.h);
                    let c_r = Rect::new(div_r.right() + 4.0, content.y, (content.right() - div_r.right() - 4.0).max(200.0), content.h);
                    (p_r, c_r)
                };
                (p_r, Some(c_r))
            } else {
                (content, None)
            };

            // Primary pane.
            if self.ctx.model.is_none() && self.views.get(self.section).is_some_and(|v| !v.works_without_model()) {
                let (name, hint) = self.views.get(self.section).map(|v| (v.name(), v.hint())).unwrap_or(("", ""));
                components::header::begin_view_named(name);
                let mn_r = Rect::new(primary_r.x, primary_r.y, primary_r.w, (view_main.bottom() - primary_r.y).max(primary_r.h));
                if companion_r.is_some() {
                    ui.canvas.push_clip(mn_r);
                }
                self.model_needed(ui, mn_r, name, hint, "primary");
                if companion_r.is_some() {
                    ui.canvas.pop_clip();
                }
                if components::header::take_ask() {
                    ask_override_view = Some(name);
                }
            } else if let Some(v) = self.views.get_mut(self.section) {
                let origin = self.view_origin.get(v.name()).copied();
                let name = v.name();
                components::header::begin_view_named(name);
                modeldive_ui::audit::in_view(true);
                // Track beginner Learning Path progress as the user explores real views.
                if let Some(lid) = components::learn::lesson_for_view(name) {
                    let counts = self.ctx.model.is_some() || v.works_without_model();
                    if counts {
                        self.ctx.settings.mark_lesson_done(lid);
                    }
                }
                // Full-page scrollable views extend flush to the status bar divider so scrolling
                // content is never sliced off mid-row by an invisible bottom margin.
                let view_r = if matches!(name, "Settings" | "About") {
                    Rect::new(primary_r.x, primary_r.y, primary_r.w, (view_main.bottom() - primary_r.y).max(primary_r.h))
                } else {
                    primary_r
                };
                if companion_r.is_some() {
                    ui.canvas.push_clip(view_r);
                }
                let recurrent = self.ctx.model.as_ref().is_some_and(|m| modeldive_engine::family::recurrent(m.family.family.id));
                let under = views::course::projects::strip(ui, &mut self.ctx, view_r, name);
                let (after_guide, guide_action) = if under.y > view_r.y {
                    (under, components::learn::BannerAction::None)
                } else {
                    components::learn::draw_banner(ui, &self.ctx.settings, under, name, recurrent)
                };
                let full = after_guide;
                let pane_content = if components::recorder::INLINE.contains(&name) {
                    let (rep, open) = self.rec_inline.entry(name).or_default();
                    components::recorder::strip(ui, &mut self.ctx, full, name, rep, open)
                } else {
                    full
                };
                let clipped = pane_content.h < full.h;
                if clipped {
                    ui.canvas.push_clip(Rect::new(full.x - 20.0, full.y - 20.0, full.w + 40.0, pane_content.bottom() - full.y + 24.0));
                }
                let strip = Rect::new(full.x, pane_content.bottom(), full.w, full.bottom() - pane_content.bottom());
                let before = ui.blocked;
                if clipped && before.is_none() {
                    ui.blocked = Some(strip);
                }
                // Flat or in space (the top bar's switch): a page with a stage of its own is looked
                // at straight on; a flat page is shown as the scene it gives a headset.
                let (native3, want3) = (self.dims.native(name), self.dims.choice(name));
                let in_space = !native3 && want3 == Some(true);
                crate::dims::set_flat(native3 && want3 == Some(false));
                crate::dims::take_stage();
                let draw_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if in_space {
                        let stage = self.dims.stage.get_or_insert_with(views::f3d::Stage::with_nav);
                        // The page's scene, taken again once a second so that a live page stays live.
                        let key = format!("{name}|{}", ui.input.time as u64);
                        if stage.needs_key(&key) {
                            let model = self.ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
                            let weights = |t: &str| self.ctx.model.as_ref().and_then(|m| self.ctx.xr.reading.of(&m.source).get(t).cloned());
                            let scene = v.scene(&self.ctx).or_else(|| crate::xr::data_rooms::room(name, &model, &v.data(&self.ctx), &weights)).unwrap_or_else(|| crate::xr::fallback_scene(&self.ctx, name));
                            stage.set(key, scene, ui.input.time);
                        }
                        let ctl = stage.draw_controls_rects(pane_content);
                        stage.draw(ui, &mut self.ctx, pane_content, &ctl, false);
                        stage.draw_controls(ui, pane_content);
                        ui.state.animating = true;
                    } else {
                        jobs::with_origin(origin, || v.draw(ui, &mut self.ctx, pane_content));
                    }
                }));
                crate::dims::set_flat(false);
                if !in_space {
                    self.dims.set_native(name, crate::dims::take_stage());
                }
                if draw_res.is_err() {
                    let msg = format!("View \"{name}\" encountered an internal error and recovered.");
                    let Ui { canvas, text, .. } = ui;
                    canvas.fill_round_rect(Rect::new(pane_content.x + 16.0, pane_content.y + 16.0, (pane_content.w - 32.0).max(200.0), 56.0), 10.0, t.surface);
                    text.draw(canvas, &msg, pane_content.x + 30.0, pane_content.y + 50.0, 14.0, Font::Medium, t.ink);
                }
                if clipped && ui.blocked == Some(strip) {
                    ui.blocked = before;
                }
                if clipped {
                    ui.canvas.pop_clip();
                }
                notes::set_here(name);
                views::notes::badge(ui, &mut self.ctx, pane_content, name);
                if companion_r.is_some() {
                    ui.canvas.pop_clip();
                }
                if components::header::take_ask() {
                    ask_override_view = Some(name);
                }
                match guide_action {
                    components::learn::BannerAction::None => {}
                    components::learn::BannerAction::Go(target) => {
                        self.ctx.go = Some(workspace::Target { view: target.into(), ..Default::default() });
                    }
                    components::learn::BannerAction::GoGlossary => {
                        self.ctx.open_in("Tutorial", workspace::Target::new().term(""));
                    }
                    components::learn::BannerAction::DismissAll => {
                        self.ctx.settings.learning_hints = false;
                    }
                }
                modeldive_ui::audit::in_view(false);
            }

            // Optional side-by-side companion pane.
            if let (Some(sec_idx), Some(comp_r)) = (split_idx, companion_r) {
                ui.state.rtl = lang::rtl();
                let (bar_r, comp_body) = comp_r.take_top(34.0);
                ui.canvas.fill_round_rect(Rect::new(bar_r.x, bar_r.y, bar_r.w, 28.0), 7.0, t.surface);
                ui.canvas.stroke_round_rect(Rect::new(bar_r.x, bar_r.y, bar_r.w, 28.0), 7.0, 1.0, t.border);

                // Cached companion dropdown choices (avoids allocating 90 translated strings twice/frame).
                let cache_key = (self.section, sec_idx, self.ctx.model.is_some(), lang::code());
                if self.split_dd_cache.as_ref().is_none_or(|(k, _, _)| *k != cache_key) {
                    let cur_primary = self.views.get(self.section).map(|v| v.name()).unwrap_or("");
                    let mut indices = Vec::new();
                    let mut labels = Vec::new();
                    for (i, v) in self.views.iter().enumerate() {
                        if i != self.section
                            && v.name() != cur_primary
                            && !shell::sidebar::is_footer_view(v.name())
                            && (self.ctx.model.is_some() || v.works_without_model() || i == sec_idx)
                        {
                            indices.push(i);
                            labels.push(lang::tr(shell::sidebar::display_name(v.name())));
                        }
                    }
                    self.split_dd_cache = Some((cache_key, indices, labels));
                }
                let (_, cand_indices, opts) = self.split_dd_cache.as_ref().unwrap();
                let cur_pos = cand_indices.iter().position(|&i| i == sec_idx).unwrap_or(0);
                let dd_w = (bar_r.w * 0.44).clamp(110.0, 196.0);
                let dd_r = ui.at(bar_r, 2.0, dd_w, bar_r.y + 1.0, 26.0);
                let picked_next = ui.dropdown(modeldive_ui::id("split-companion-dd"), dd_r, opts, cur_pos).and_then(|p| cand_indices.get(p).copied());
                if let Some(new_i) = picked_next {
                    self.split_view = Some(new_i);
                }

                // Truthful workspace sync badge: only shown when BOTH panes actively sync `ctx.ws`.
                let active_sec = self.split_view.unwrap_or(sec_idx);
                let both_sync = self.views.get(self.section).is_some_and(|v| v.syncs_workspace())
                    && self.views.get(active_sec).is_some_and(|v| v.syncs_workspace());
                let close_r = ui.at(bar_r, bar_r.w - 26.0, 24.0, bar_r.y + 2.0, 24.0);
                let swap_r = ui.at(bar_r, bar_r.w - 54.0, 24.0, bar_r.y + 2.0, 24.0);
                let sync_off = dd_w + 10.0;
                let sync_w = (bar_r.w - sync_off - 60.0).max(0.0);
                if both_sync && sync_w >= 86.0 {
                    let sync_txt = format!(
                        "● {} · L{} H{} · #{}",
                        lang::tr_s("Synced"),
                        self.ctx.ws.layer.unwrap_or(0),
                        self.ctx.ws.head.unwrap_or(0),
                        self.ctx.ws.token.unwrap_or(0)
                    );
                    ui.label(ui.at(bar_r, sync_off, sync_w, bar_r.y, 28.0), &sync_txt, 11.0, modeldive_ui::Font::Mono, t.good);
                }
                let mut do_swap = false;
                let mut do_close = false;
                if ui.button(swap_r, "⇄", modeldive_ui::ButtonKind::Ghost) {
                    do_swap = true;
                }
                if ui.hover(swap_r) {
                    ui.tooltip(swap_r, lang::tr("Swap left and right views"));
                }
                if ui.button(close_r, "×", modeldive_ui::ButtonKind::Ghost) {
                    do_close = true;
                }
                if ui.hover(close_r) {
                    ui.tooltip(close_r, lang::shortcuts(&lang::tr("Close split view (⌘\\)")));
                }

                // Draw companion view clipped cleanly to `comp_body`.
                if self.ctx.model.is_none() && self.views.get(active_sec).is_some_and(|v| !v.works_without_model()) {
                    let (cname, chint) = self.views.get(active_sec).map(|v| (v.name(), v.hint())).unwrap_or(("", ""));
                    components::header::begin_view_named(cname);
                    ui.canvas.push_clip(comp_body);
                    self.model_needed(ui, comp_body, cname, chint, "companion");
                    ui.canvas.pop_clip();
                    if components::header::take_ask() {
                        ask_override_view = Some(cname);
                    }
                } else if let Some(cv) = self.views.get_mut(active_sec) {
                    let cname = cv.name();
                    components::header::begin_view_named(cname);
                    ui.canvas.push_clip(comp_body);
                    let comp_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        cv.draw(ui, &mut self.ctx, comp_body);
                    }));
                    if comp_res.is_err() {
                        let msg = format!("Companion view \"{cname}\" encountered an internal error.");
                        let Ui { canvas, text, .. } = ui;
                        canvas.fill_round_rect(Rect::new(comp_body.x + 12.0, comp_body.y + 12.0, (comp_body.w - 24.0).max(160.0), 48.0), 8.0, t.surface);
                        text.draw(canvas, &msg, comp_body.x + 24.0, comp_body.y + 40.0, 13.0, Font::Medium, t.ink);
                    }
                    ui.canvas.pop_clip();
                    if components::header::take_ask() {
                        ask_override_view = Some(cname);
                    }
                }
                if do_swap {
                    if let Some(sv) = self.split_view {
                        let prev = self.section;
                        self.section = sv;
                        self.split_view = Some(prev);
                    }
                }
                if do_close {
                    self.split_view = None;
                }
            }
        }
        // A view with dense charts may have switched mirroring off for itself.
        ui.state.rtl = lang::rtl();
        ui.state.a11y_skip = prev_a11y_skip;
        ui.blocked = modal_blocked;
        if let Some(w) = self.ctx.model.as_mut().and_then(|m| m.memory_warning.take()) {
            self.ctx.notify(modeldive_ui::NoticeKind::Warning, w);
        }
        // Topbar stays clickable while only its own `⋯` overflow popover or top-anchored History popover is open.
        let bar_blocked = ui.blocked;
        let full_modal = self.intro.active || self.onboarding.open || self.ctx.update.modal_open || self.port.open || self.palette.open || self.tour.open;
        if !full_modal && !self.jobs_open && (!self.results.open || self.results.anchor_top) {
            ui.blocked = blocked;
        }
        self.topbar(ui, top);
        // Status bar stays clickable even when its own popover is open (so clicking History/Jobs toggles it closed).
        if !full_modal && !self.topbar_overflow && !(self.results.open && self.results.anchor_top) {
            ui.blocked = blocked;
        } else {
            ui.blocked = bar_blocked;
        }
        self.statusbar(ui, status);
        ui.blocked = bar_blocked;
        if let Some(vname) = ask_override_view {
            let context = self.view_context(vname);
            let label = lang::tr(shell::sidebar::display_name(vname));
            self.ctx.ask_draft = Some((lang::trf("Explain what {} is showing right now.", &[&label]), Some((label, context))));
        } else if components::header::take_ask() {
            self.ask_about_view();
        }
        if let Some((q, label, mut data, with_view)) = components::ask::take() {
            if with_view {
                let view = self.current();
                let context = self.view_context(view);
                data = format!("view: {view}\n{data}\n\n{context}");
            }
            self.ctx.ask_draft = Some((q, Some((label, data))));
        }
        if let Some((q, attach)) = self.ctx.ask_draft.take() {
            self.assistant.prefill(&q, attach);
            self.show_assistant();
            ui.state.focus = Some(modeldive_ui::id("assistant-input"));
            ui.state.animating = true;
        }
        if let Some(m) = &self.ctx.model {
            let key = m.path.display().to_string();
            self.assistant.for_model(&key);
        }
        if self.assistant.waiting_engine {
            // A question for the open model: load its engine, then ask; if it cannot load, say why.
            let ready = self.ctx.model.as_mut().map(|m| (m.engine().is_some(), m.engine_state()));
            match ready {
                Some((true, _)) => {
                    let settings = self.ctx.settings.clone();
                    let snap = self.snapshot();
                    self.assistant.resume(&settings, snap);
                }
                Some((false, EngineState::Failed(e))) => self.assistant.engine_failed(&e),
                Some((false, _)) => ui.state.animating = true,
                None => self.assistant.waiting_engine = false,
            }
        }
        if show_assistant {
            let mut close_drawer = false;
            if assistant_drawer {
                ui.canvas.fill_rect(main, modeldive_ui::Color::rgba(0, 0, 0, 0.28));
                let shadow_x = if ui.state.rtl { panel.right() } else { panel.x - 8.0 };
                ui.canvas.fill_rect(Rect::new(shadow_x, panel.y, 8.0, panel.h), modeldive_ui::Color::rgba(0, 0, 0, 0.14));
                if esc_target == EscTarget::AssistantDrawer || (ui.input.pressed && ui.hover(main) && !ui.hover(panel.inset(-4.0))) {
                    close_drawer = true;
                }
            }
            let info = self.assistant_info();
            if let Some(q) = self.ctx.ask.take() {
                let snap = self.snapshot();
                self.assistant.ask(&q, &self.ctx.settings, snap);
            }
            // Move `Settings` out with a zero-allocation placeholder instead of cloning `Settings`
            // and `Vec<Provider>` every frame while the assistant panel is open, temporarily
            // swapping the real `Settings` back in whenever `take_snapshot` queries views.
            let mut settings = std::mem::replace(&mut self.ctx.settings, settings::Settings::empty_placeholder());
            let mut assistant = std::mem::take(&mut self.assistant);
            let actions = {
                let me = std::cell::RefCell::new(&mut *self);
                let take_snapshot = |s: &mut settings::Settings| {
                    let mut m = me.borrow_mut();
                    std::mem::swap(&mut m.ctx.settings, s);
                    let snap = m.snapshot();
                    std::mem::swap(&mut m.ctx.settings, s);
                    snap
                };
                assistant.draw(ui, panel, &mut settings, &info, &take_snapshot)
            };
            self.assistant = assistant;
            self.ctx.settings = settings;
            if close_drawer {
                self.ctx.settings.assistant_open = false;
                ui.state.focus = None;
            }
            for a in actions {
                match a {
                    assistant::PanelAction::AddKey => {
                        self.open_key_settings();
                        ui.state.focus = Some(modeldive_ui::id("prov-key"));
                    }
                    assistant::PanelAction::Go(v) => self.ctx.open_in(&v, self.ctx.ws.target(&v)),
                    assistant::PanelAction::Close => self.ctx.settings.assistant_open = false,
                }
            }
        } else if self.ctx.ask.is_some() {
            self.show_assistant();
            ui.state.animating = true;
        }
        // Hand-offs asked for while drawing, and glossary terms clicked in any view.
        if let Some(term) = components::terms::take_click() {
            self.ctx.open_in("Tutorial", workspace::Target::new().term(term));
        }
        components::why::follow(&self.ctx);
        components::results::follow(self, ui);
        self.idea.poll();
        views::course::follow(&mut self.ctx);
        if let Some(target) = self.ctx.go.take() {
            self.go(target);
        }
        if self.ctx.ws != self.saved_ws {
            catalog::events::bump();
            let now = std::time::Instant::now();
            let since = *self.ws_dirty_at.get_or_insert(now);
            // Debounce disk writes while scrubbing sliders or playback timelines.
            if !ui.input.down || since.elapsed() >= std::time::Duration::from_millis(500) {
                if let Some(m) = &self.ctx.model {
                    self.ctx.ws.save(&m.path);
                }
                self.saved_ws = self.ctx.ws.clone();
                self.ws_dirty_at = None;
            }
        } else {
            self.ws_dirty_at = None;
        }
        ui.blocked = blocked;
        ui.state.spotlight_hole = None;
        ui.state.spotlight_card = None;
        self.crash_notice(ui, all, esc_target == EscTarget::CrashNotice);
        if shell::tour::take_open() {
            self.open_tour(0);
        }
        if shell::onboarding::take_open() {
            self.open_onboarding();
        }
        if shell::intro::take_play() {
            self.close_overlays();
            self.intro.play();
        }
        if shell::film::take_play() {
            self.play_film();
        }
        if let Some(tab) = shell::port::take_open() {
            self.close_overlays();
            self.port.show(tab);
        }
        self.topbar_overflow_popover(ui, top, esc_target == EscTarget::Popover);
        self.status_popovers(ui, top, status, esc_target == EscTarget::Popover);
        if !self.intro.active && !self.onboarding.open {
            self.idea.draw(ui, &mut self.ctx, all, esc_target == EscTarget::Idea);
        }
        if !self.intro.active {
            self.guide_frame(ui, if show_assistant && !assistant_drawer { view_main } else { main }, esc_target == EscTarget::Guide);
            self.onboarding_frame(ui, all, esc_target == EscTarget::Onboarding);
            self.tour_frame(ui, all, main, esc_target == EscTarget::Tour);
            self.update_modal_frame(ui, all, esc_target == EscTarget::Update);
        }
        if let Some(act) = self.port.draw(ui, &mut self.ctx, all, esc_target == EscTarget::Port) {
            self.apply_port_action(act);
        }
        self.palette_frame(ui, all, esc_target == EscTarget::Palette);
        components::client_tokens::sheet_with_escape(ui, &self.ctx, all, esc_target == EscTarget::Confirm);
        if self.ctx.settings.hover_explanations {
            components::terms::draw_card(ui, ui.input.time as f32);
            components::help::draw_card(ui);
        } else {
            let _ = components::terms::take_hover();
            components::help::begin_frame();
            ui.state.tooltip = None;
            ui.state.tooltip_avoid = None;
        }
        // The end of the film, as it gives way to what is behind it.
        if self.film.active {
            self.film.draw(ui, all);
        }
        let intro_running = self.intro.draw(ui, all, esc_target == EscTarget::Intro);
        if !intro_running && self.pending_first_run_onboarding {
            self.pending_first_run_onboarding = false;
            self.open_onboarding();
            ui.state.animating = true;
        } else if !intro_running && self.pending_first_run_tour {
            self.pending_first_run_tour = false;
            self.open_tour(0);
            ui.state.animating = true;
        }
        // Keep `ui.state.modal_active` truthful through `ui.finish()` so Wayland CSD compositors
        // (GNOME/Mutter on Ubuntu, Fedora, Debian, Pop!_OS) never hijack clicks on open modals.
        if self.intro.active
            || self.film.active
            || self.onboarding.open
            || self.tour.open
            || self.ctx.update.modal_open
            || self.port.open
            || self.palette.open
            || self.jobs_open
            || self.results.open
            || self.topbar_overflow
            || self.idea.is_open()
        {
            ui.state.modal_active = true;
        }
        // Calls from the API, MCP and the assistant, then the server's on/off switch (skipped in snapshots).
        if !self.in_snapshot {
            self.api_tick();
            self.server_tick();
            self.xr_tick();
        }
        // Remember whether a text input held focus this frame so ⌘Z/⇧⌘Z next frame stays inside
        // text fields when editing text and routes to app/view Undo/Redo otherwise.
        self.text_field_focused = ui.state.focus_is_text;
        self.capture_undo_frame(ui.input.down);
        if let Some(since) = self.history_dirty_at {
            if !self.in_snapshot && (!ui.input.down || since.elapsed() >= std::time::Duration::from_millis(250)) {
                self.history.save_with_undo_async(self.undo.to_json());
                self.history_dirty_at = None;
            }
        }
        if self.ctx.settings != self.saved && !self.in_snapshot && !self.onboarding.open {
            let now = std::time::Instant::now();
            let since = *self.settings_dirty_at.get_or_insert(now);
            // Debounce and flush settings asynchronously off the UI thread while dragging sliders.
            if !ui.input.down || since.elapsed() >= std::time::Duration::from_millis(400) {
                self.ctx.settings.save_async();
                self.saved = self.ctx.settings.clone();
                self.settings_dirty_at = None;
            }
        } else {
            self.settings_dirty_at = None;
        }
        if let Some((msg, since)) = self.ctx.notice.clone() {
            let since = if since == 0.0 { ui.input.time } else { since };
            self.ctx.notice = Some((msg.clone(), since));
            let r = notice(ui, self.ctx.notice_kind_of(&msg), &msg, w, h);
            if ui.input.time - since > 6.0 || ui.clicked(r) {
                self.ctx.notice = None;
                self.ctx.notice_kind = None;
            } else {
                ui.wake_in((6.0 - (ui.input.time - since)).clamp(0.1, 6.0));
            }
        }
    }
}

/// A short message that goes away by itself. Good news and plain facts take the start of the bar
/// along the bottom, so they cover nothing; what went wrong gets a card in the corner above it.
fn notice(ui: &mut Ui, kind: NoticeKind, msg: &str, w: f32, h: f32) -> Rect {
    let t = ui.theme.clone();
    let col = match kind {
        NoticeKind::Success => t.good,
        NoticeKind::Info => t.series_strong,
        NoticeKind::Warning => t.warning,
        NoticeKind::Error => t.critical,
    };
    let quiet = matches!(kind, NoticeKind::Success | NoticeKind::Info);
    let mark = |ui: &mut Ui, c: Rect| {
        let (x, y) = (c.x + c.w / 2.0, c.y + c.h / 2.0);
        ui.canvas.fill_circle(x, y, 7.5, col.with_alpha(0.2));
        match kind {
            NoticeKind::Success => {
                ui.canvas.line(x - 3.4, y + 0.2, x - 1.0, y + 2.8, 1.6, col);
                ui.canvas.line(x - 1.0, y + 2.8, x + 3.6, y - 2.6, 1.6, col);
            }
            NoticeKind::Info => {
                ui.canvas.fill_circle(x, y - 3.2, 1.0, col);
                ui.canvas.line(x, y - 0.8, x, y + 3.6, 1.6, col);
            }
            _ => {
                ui.canvas.line(x, y - 3.8, x, y + 0.8, 1.6, col);
                ui.canvas.fill_circle(x, y + 3.4, 1.0, col);
            }
        }
    };
    let bar = Rect::new(0.0, h - 26.0, w, 26.0);
    if quiet {
        let room = (w * 0.62).max(w.min(300.0));
        let tw = ui.text_width(msg, 11.5, Font::Medium);
        let r = ui.at(bar, 0.0, room, bar.y + 1.0, 25.0);
        ui.canvas.fill_rect(r, t.page);
        let icon = ui.at(bar, 12.0, 16.0, bar.y + 5.0, 16.0);
        mark(ui, icon);
        ui.label(ui.at(bar, 34.0, room - 44.0, bar.y, 26.0), msg, 11.5, Font::Medium, t.ink);
        if tw > room - 44.0 {
            ui.tooltip(r, msg.to_string());
        }
        return r;
    }
    let tw = ui.text_width(msg, 12.5, Font::Regular).clamp(120.0, (w - 90.0).clamp(120.0, 420.0));
    let full = ui.paragraph_height(tw, msg, 12.5, Font::Regular);
    let th = full.min(120.0);
    let whole = Rect::new(0.0, 0.0, w, h);
    let cw = tw + 54.0;
    let r = ui.at(whole, w - cw - 14.0, cw, h - 26.0 - 12.0 - th - 22.0, th + 22.0);
    ui.canvas.fill_round_rect(r, 11.0, t.surface);
    ui.canvas.stroke_round_rect(r, 11.0, 1.0, col.with_alpha(0.55));
    let icon = ui.at(r, 14.0, 16.0, r.y + 12.0, 16.0);
    mark(ui, icon);
    let body = ui.at(r, 40.0, tw + 2.0, r.y + 11.0, th);
    ui.canvas.push_clip(body);
    ui.paragraph(body, msg, 12.5, Font::Regular, t.ink);
    ui.canvas.pop_clip();
    if full > th {
        ui.tooltip(r, msg.to_string());
    }
    r
}

impl Studio {
    /// Play the introduction film over the whole window. It counts as seen from its first
    /// moment, so it never comes back by itself, even when the app is closed during it.
    pub(crate) fn play_film(&mut self) {
        self.close_overlays();
        self.pending_film = false;
        self.film.play();
        if !self.ctx.settings.film_seen {
            self.ctx.settings.film_seen = true;
        }
    }

    /// The film, while it covers the window: nothing behind it is drawn. True when this frame is done.
    fn film_frame(&mut self, ui: &mut Ui, all: Rect) -> bool {
        // It takes over as the logo starts to dissolve, so the workspace never shows between them.
        if self.pending_film && !self.intro.is_opaque(ui.input.time) {
            self.play_film();
            if !self.in_snapshot {
                self.ctx.settings.save_async();
                self.saved = self.ctx.settings.clone();
            }
        }
        if !self.film.active {
            return false;
        }
        if !self.film.is_opaque() {
            // It is leaving: keys and clicks meant for it do not reach the window behind.
            let i = ui.input;
            if i.pressed || i.right || i.down || !i.keys.is_empty() || !i.text.is_empty() || !i.shortcuts.is_empty() {
                let quiet = modeldive_ui::Input { mouse: i.mouse, time: i.time, ..Default::default() };
                let mut under = Ui { canvas: &mut *ui.canvas, text: &mut *ui.text, input: &quiet, theme: ui.theme, state: &mut *ui.state, blocked: ui.blocked };
                modeldive_ui::App::frame(self, &mut under);
                return true;
            }
            return false;
        }
        ui.state.modal_active = true;
        self.film.draw(ui, all);
        self.intro.draw(ui, all, false);
        if !self.in_snapshot {
            self.api_tick();
            self.server_tick();
            self.xr_tick();
        }
        true
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        if self.onboarding.open {
            self.onboarding.restore_preview(&mut self.ctx.settings);
        }
        if self.ctx.settings != self.saved && !self.in_snapshot {
            self.ctx.settings.save();
        }
        if self.ctx.ws != self.saved_ws && !self.in_snapshot {
            if let Some(m) = &self.ctx.model {
                self.ctx.ws.save(&m.path);
            }
        }
        if self.history_dirty_at.is_some() && !self.in_snapshot {
            self.history.save_with_undo(self.undo.to_json());
        }
    }
}
