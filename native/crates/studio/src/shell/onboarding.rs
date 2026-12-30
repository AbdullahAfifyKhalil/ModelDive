//! Personalised 5-step customisation onboarding pipeline that tailors ModelDive's workspace
//! modules, visual style, language, guidance depth, live token pace, and landing screen to the
//! user's exact needs and detected hardware — with live preview behind the modal.
//!
//! Pure zero-dependency vector UI on `Canvas` — crisp on macOS, Windows, X11, and Wayland
//! (no emoji/symbol glyphs that can render as tofu on minimal Linux distros), with full
//! keyboard navigation (`←/→`, `↑/↓`, `1-5`, `Enter`, `Escape`), RTL mirroring, and
//! `reduced_motion` support.

use std::f32::consts::TAU;

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{ease, Ease};
use modeldive_ui::{id, sys, ButtonKind, Cursor, Font, Key, Ui};

use crate::assistant::{cli, connect};
use crate::components;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::settings::{beginner_start, Customization, Experience, Settings, UserGoal, WorkspaceModule, START_HERE, START_VIEWS};
use crate::util;
use crate::workspace::Target;
use crate::Studio;

/// Total number of customisation onboarding steps.
pub const STEPS: usize = 5;
/// Connecting an AI for the assistant.
pub const STEP_CONNECT: usize = 1;
pub const STEP_MODULES: usize = 2;
pub const STEP_STYLE: usize = 3;

thread_local! {
    static OPEN_REQUESTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ask the shell to open the customisation onboarding pipeline on this frame (callable from any view).
pub fn request_open() {
    OPEN_REQUESTED.with(|c| c.set(true));
}

/// Consume a pending open request from a view (called once per frame by the shell).
pub fn take_open() -> bool {
    OPEN_REQUESTED.with(|c| c.replace(false))
}

/// What was chosen on the "Connect your AI" step. Nothing of it is stored until setup finishes.
#[derive(Default)]
pub struct Connect {
    /// A tool or local server; None leaves the assistant's provider as it is.
    pub pick: Option<connect::Pick>,
    /// A pasted key (only in memory until setup finishes).
    pub key: String,
    /// The service the key is for, when its beginning does not say.
    pub key_for: Option<String>,
    checks: cli::Checks,
}

impl Connect {
    /// The service a pasted key would be stored for.
    pub fn key_service(&self) -> Option<String> {
        if self.key.trim().is_empty() {
            return None;
        }
        crate::settings::provider_for_key(&self.key).map(String::from).or_else(|| self.key_for.clone())
    }

    /// Store the choice. False when a key could not be kept.
    fn apply(&self, s: &mut Settings) -> bool {
        if let Some(p) = &self.pick {
            p.apply(s);
        } else if let Some(name) = self.key_service() {
            return connect::save_key(s, &name, &self.key);
        }
        true
    }
}

/// State for the personalised customisation onboarding modal.
pub struct Onboarding {
    pub open: bool,
    pub step: usize,
    pub experience: Experience,
    pub goal: UserGoal,
    pub modules: Vec<WorkspaceModule>,
    pub appearance: usize,
    pub language: String,
    pub advanced: bool,
    pub learning_hints: bool,
    pub live_pace: usize,
    pub assistant_open: bool,
    pub start_view: String,
    pub connect: Connect,
    /// Snapshot of live-previewed settings so clicking Skip / Escape restores them cleanly.
    orig_appearance: usize,
    orig_language: String,
    orig_advanced: bool,
    orig_modules: Vec<WorkspaceModule>,
    /// Cached machine snapshot read once when the modal opens (avoid sysctl/registry every frame).
    machine: Option<sys::Machine>,
    /// Override trackers so changing Experience/Goal never clobbers explicit user tweaks.
    layout_overridden: bool,
    pace_overridden: bool,
    hints_overridden: bool,
    modules_overridden: bool,
    start_overridden: bool,
    /// The present provider has no key yet (read once when the modal opens: keys are slow to read).
    key_missing: bool,
    /// Suppresses outside-click self-dismiss on the exact frame opened by a button click.
    just_opened: bool,
    /// Smooth 0..1 entrance transition when switching steps.
    transition: f32,
    last_time: Option<f64>,
    /// Recently copied MCP client snippet badge ("claude" | "antigravity" | "codex") + timestamp.
    mcp_copied: Option<(&'static str, f64)>,
}

impl Default for Onboarding {
    fn default() -> Self {
        Self {
            open: false,
            step: 0,
            experience: Experience::Beginner,
            goal: UserGoal::LearnAi,
            modules: WorkspaceModule::defaults_for(UserGoal::LearnAi),
            appearance: 0,
            language: String::new(),
            advanced: false,
            learning_hints: true,
            live_pace: 3,
            assistant_open: true,
            start_view: UserGoal::LearnAi.start_view().to_string(),
            connect: Connect::default(),
            orig_appearance: 0,
            orig_language: String::new(),
            orig_advanced: false,
            orig_modules: Vec::new(),
            machine: None,
            layout_overridden: false,
            pace_overridden: false,
            hints_overridden: false,
            modules_overridden: false,
            start_overridden: false,
            key_missing: true,
            just_opened: false,
            transition: 1.0,
            last_time: None,
            mcp_copied: None,
        }
    }
}

impl Onboarding {
    /// Open the customisation onboarding wizard pre-filled from the user's current settings.
    pub fn show_from_settings(&mut self, s: &crate::settings::Settings) {
        self.open = true;
        self.step = 0;
        self.experience = s.experience;
        self.goal = s.goal;
        self.modules = if s.workspace_modules.is_empty() {
            WorkspaceModule::defaults_for(s.goal)
        } else {
            s.workspace_modules.clone()
        };
        self.appearance = s.appearance;
        self.language = if s.language.is_empty() {
            crate::lang::code().to_string()
        } else {
            s.language.clone()
        };
        self.advanced = s.advanced_controls;
        self.learning_hints = s.learning_hints;
        self.live_pace = if !s.onboarding_done && s.live_pace == 0 {
            match s.experience {
                Experience::Beginner => 3,
                Experience::Learner => 2,
                Experience::Builder | Experience::Researcher => 0,
            }
        } else {
            s.live_pace.min(6)
        };
        self.assistant_open = s.assistant_open;
        self.start_view = s.effective_start_view().to_string();
        self.connect = Connect::default();

        self.orig_appearance = s.appearance;
        self.orig_language = s.language.clone();
        self.orig_advanced = s.advanced_controls;
        self.orig_modules = s.workspace_modules.clone();
        self.machine = Some(sys::machine());

        self.layout_overridden = false;
        self.pace_overridden = false;
        self.hints_overridden = false;
        self.modules_overridden = !s.workspace_modules.is_empty();
        self.start_overridden = !s.start_view.is_empty();
        if !self.start_overridden {
            self.start_view = self.suggested_start().to_string();
        }
        self.key_missing = s.provider().needs_key && s.provider().key(s).is_empty();
        self.just_opened = true;
        self.transition = 0.0;
        self.last_time = None;
    }

    /// Restore any live-previewed settings back to their pre-onboarding values.
    pub(crate) fn restore_preview(&self, s: &mut crate::settings::Settings) {
        s.appearance = self.orig_appearance;
        s.language = self.orig_language.clone();
        let restore_lang = if self.orig_language.is_empty() { crate::lang::system() } else { self.orig_language.as_str() };
        crate::lang::set(restore_lang);
        s.advanced_controls = self.orig_advanced;
        s.workspace_modules = self.orig_modules.clone();
    }

    pub fn close(&mut self) {
        self.open = false;
        self.just_opened = false;
        // A pasted key does not stay in memory.
        self.connect = Connect::default();
    }

    pub fn go_step(&mut self, step: usize) {
        self.step = step.min(STEPS - 1);
        self.transition = 0.0;
    }

    /// The first screen for these choices: someone new to AI who came to learn starts at the
    /// very beginning.
    fn suggested_start(&self) -> &'static str {
        if self.experience == Experience::Beginner && self.goal == UserGoal::LearnAi {
            beginner_start()
        } else {
            self.goal.start_view()
        }
    }

    pub fn set_experience(&mut self, exp: Experience) {
        self.experience = exp;
        if !self.start_overridden {
            self.start_view = self.suggested_start().to_string();
        }
        if !self.hints_overridden {
            self.learning_hints = matches!(exp, Experience::Beginner | Experience::Learner);
        }
        if !self.layout_overridden {
            // Simple is the calm default for beginners, learners, and builders;
            // researchers default to Advanced (and can flip Simple | Advanced anytime).
            self.advanced = matches!(exp, Experience::Researcher);
        }
        if !self.pace_overridden {
            self.live_pace = match exp {
                Experience::Beginner => 3, // Calm 4 tok/s
                Experience::Learner => 2,  // Steady 8 tok/s
                Experience::Builder | Experience::Researcher => 0, // Full speed
            };
        }
    }

    pub fn set_goal(&mut self, goal: UserGoal) {
        self.goal = goal;
        if !self.modules_overridden {
            self.modules = WorkspaceModule::defaults_for(goal);
        }
        if !self.start_overridden {
            self.start_view = self.suggested_start().to_string();
        }
    }

    /// Apply a goal preset explicitly clicked by the user (updates modules & start view too).
    pub fn apply_goal_preset(&mut self, goal: UserGoal) {
        self.goal = goal;
        self.modules = WorkspaceModule::defaults_for(goal);
        self.modules_overridden = false;
        if !self.start_overridden {
            self.start_view = self.suggested_start().to_string();
        }
    }

    /// Toggle an individual workspace module on/off (keeps at least 1 active).
    pub fn toggle_module(&mut self, m: WorkspaceModule) {
        self.modules_overridden = true;
        if let Some(pos) = self.modules.iter().position(|&x| x == m) {
            if self.modules.len() > 1 {
                self.modules.remove(pos);
            }
        } else {
            self.modules.push(m);
        }
    }

    pub fn has_module(&self, m: WorkspaceModule) -> bool {
        self.modules.contains(&m)
    }

    pub fn to_customization(&self) -> Customization {
        Customization {
            experience: self.experience,
            goal: self.goal,
            workspace_modules: self.modules.clone(),
            appearance: self.appearance,
            language: self.language.clone(),
            advanced_controls: self.advanced,
            learning_hints: self.learning_hints,
            live_pace: self.live_pace,
            assistant_open: self.assistant_open,
            start_view: self.start_view.clone(),
        }
    }

    fn tick(&mut self, now: f64, snapshot_mode: bool, reduced_motion: bool) {
        if snapshot_mode || reduced_motion {
            self.transition = 1.0;
            self.last_time = Some(now);
            return;
        }
        let dt = match self.last_time {
            Some(prev) if now >= prev => ((now - prev) as f32).clamp(0.0, 0.05),
            _ => 1.0 / 60.0,
        };
        self.last_time = Some(now);
        self.transition = (self.transition + dt * 3.6).min(1.0);
    }
}

/// Outcome action when the user completes onboarding.
enum FinishAction {
    /// Apply customisation and open the chosen workspace (loading instant demo AI if helpful).
    LaunchWorkspace,
    /// Apply customisation and immediately launch the visual interactive App Tour.
    LaunchTour,
    /// Close without applying live-previewed overrides (marks onboarding done so it won't nag).
    Skip,
}

impl Studio {
    /// Open the personalised customisation onboarding pipeline (closing transient overlays cleanly).
    pub fn open_onboarding(&mut self) {
        self.close_overlays();
        self.onboarding.show_from_settings(&self.ctx.settings);
    }

    /// Draw the 5-step customisation onboarding modal when open and apply live previews / completion.
    pub(crate) fn onboarding_frame(&mut self, ui: &mut Ui, all: Rect, handle_escape: bool) {
        if !self.onboarding.open {
            return;
        }
        let just_opened = std::mem::replace(&mut self.onboarding.just_opened, false);
        let popup_open = ui.state.popup.is_some();
        let t = ui.theme.clone();
        let reduced = ui.state.reduced_motion;
        self.onboarding.tick(ui.input.time, self.in_snapshot, reduced);
        if self.onboarding.transition < 0.999 && !self.in_snapshot && !reduced {
            ui.state.animating = true;
        }

        // Calm dim backdrop.
        let scrim = Color::rgba(4, 6, 12, if t.dark { 0.66 } else { 0.44 });
        ui.canvas.fill_rect(all, scrim);

        // Responsive centered card (clean from compact 680×500 panes up to ultrawide displays).
        let compact = all.w < 760.0 || all.h < 560.0;
        let pad_outer = if compact { 12.0 } else { 26.0 };
        let avail_w = (all.w - 8.0).max(240.0);
        let avail_h = (all.h - 8.0).max(260.0);
        let card_w = (all.w - pad_outer * 2.0).clamp(320.0f32.min(avail_w), 720.0f32.min(avail_w));
        let card_h = (all.h - pad_outer * 2.0).clamp(390.0f32.min(avail_h), 600.0f32.min(avail_h));
        let slide_y = if reduced { 0.0 } else { (1.0 - ease(Ease::OutCubic, self.onboarding.transition)) * 8.0 };
        let card = Rect::new(
            all.x + (all.w - card_w) / 2.0,
            all.y + (all.h - card_h) / 2.0 + slide_y,
            card_w,
            card_h,
        );
        ui.exclude_from_titlebar(card);

        // Soft elevation shadow & crisp card body.
        ui.canvas.fill_round_rect(
            Rect::new(card.x, card.y + 10.0, card.w, card.h),
            18.0,
            Color::rgba(0, 0, 0, if t.dark { 0.44 } else { 0.20 }),
        );
        ui.canvas.fill_round_rect(card, 16.0, t.surface);
        ui.canvas.stroke_round_rect(card, 16.0, 1.0, t.border);

        let mut finish: Option<FinishAction> = None;
        // Track module changes from both keyboard navigation and step UI so live preview stays in sync.
        let prev_modules = self.onboarding.modules.clone();

        // While a key is typed, the arrows move in its field.
        let typing = self.onboarding.step == STEP_CONNECT && ui.state.focus == Some(id("ob-key"));
        // Keyboard navigation (disabled while a dropdown popup is open so the popup owns keys).
        if !popup_open {
            if handle_escape {
                finish = Some(FinishAction::Skip);
            } else if !typing && ui.input.key(Key::Left) && self.onboarding.step > 0 {
                self.onboarding.go_step(self.onboarding.step - 1);
            } else if !typing && ui.input.key(Key::Right) && self.onboarding.step + 1 < STEPS {
                self.onboarding.go_step(self.onboarding.step + 1);
            } else if ui.input.key(Key::Up) {
                if self.onboarding.step == 0 {
                    let i = self.onboarding.experience.index();
                    let prev = if i == 0 { Experience::ALL.len() - 1 } else { i - 1 };
                    self.onboarding.set_experience(Experience::from_index(prev));
                } else if self.onboarding.step == STEP_MODULES {
                    let i = self.onboarding.goal.index();
                    let prev = if i == 0 { UserGoal::ALL.len() - 1 } else { i - 1 };
                    self.onboarding.apply_goal_preset(UserGoal::from_index(prev));
                }
            } else if ui.input.key(Key::Down) {
                if self.onboarding.step == 0 {
                    let next = (self.onboarding.experience.index() + 1) % Experience::ALL.len();
                    self.onboarding.set_experience(Experience::from_index(next));
                } else if self.onboarding.step == STEP_MODULES {
                    let next = (self.onboarding.goal.index() + 1) % UserGoal::ALL.len();
                    self.onboarding.apply_goal_preset(UserGoal::from_index(next));
                }
            } else if ui.input.key(Key::Enter) && ui.state.focus.is_none() {
                if self.onboarding.step + 1 < STEPS {
                    self.onboarding.go_step(self.onboarding.step + 1);
                } else {
                    finish = Some(FinishAction::LaunchWorkspace);
                }
            } else if !ui.input.command {
                if let Some(ch) = ui.input.text.chars().find(|c| ('1'..='5').contains(c)) {
                    let idx = (ch as u8 - b'1') as usize;
                    match self.onboarding.step {
                        0 if idx < Experience::ALL.len() => self.onboarding.set_experience(Experience::from_index(idx)),
                        STEP_MODULES if idx < WorkspaceModule::ALL.len() => self.onboarding.toggle_module(WorkspaceModule::ALL[idx]),
                        _ => {}
                    }
                }
            }
        }

        // Click outside the card skips cleanly (skip the opening click or clicks inside open dropdown popups).
        if !just_opened && !popup_open && ui.input.pressed && !ui.hover(card) {
            finish = Some(FinishAction::Skip);
        }

        // Prevent the opening click from clicking straight through onto a card or button inside the modal.
        let prev_blk = ui.blocked;
        if just_opened {
            ui.blocked = Some(all);
        }

        let inset = if compact { 16.0 } else { 26.0 };
        let inner = card.inset(inset);

        // ---- 1. Header bar: Step progress pill + title + live Language picker + Close button ----
        let (hdr, rest) = inner.take_top(30.0);
        let step_label = trf("Step {} of {}", &[&(self.onboarding.step + 1), &STEPS]);
        let badge_w = ui.text_width(&step_label, 11.5, Font::Bold) + 20.0;
        let badge_r = ui.at(hdr, 0.0, badge_w, hdr.y + 3.0, 24.0);
        ui.canvas.fill_round_rect(badge_r, 12.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
        ui.canvas.stroke_round_rect(badge_r, 12.0, 1.0, t.series.with_alpha(0.42));
        ui.label_center(badge_r, &step_label, 11.5, Font::Bold, t.series_strong);

        let close_r = ui.at(hdr, hdr.w - 28.0, 28.0, hdr.y + 1.0, 28.0);
        if draw_close_btn(ui, close_r, &tr("Skip setup")) {
            finish = Some(FinishAction::Skip);
        }

        // Live language switcher right in the header so users can switch languages on Step 1.
        let lang_w = if compact { 108.0 } else { 132.0 };
        let show_lang = hdr.w - badge_w - 38.0 >= lang_w + 80.0;
        if show_lang {
            let lang_names: Vec<String> = crate::lang::languages().iter().map(|l| l.native.to_string()).collect();
            let cur_lang = crate::lang::languages().iter().position(|l| l.code == crate::lang::code()).unwrap_or(0);
            let lang_r = ui.at(hdr, hdr.w - 34.0 - lang_w, lang_w, hdr.y + 2.0, 26.0);
            if let Some(i) = ui.dropdown(id("ob-lang"), lang_r, &lang_names, cur_lang) {
                let code = crate::lang::languages()[i].code.to_string();
                self.onboarding.language = code.clone();
                crate::lang::set(&code);
            }
        }

        let tag = tr("Personalise ModelDive");
        let tag_x = badge_w + 10.0;
        let tag_right_pad = 36.0 + if show_lang { lang_w + 8.0 } else { 0.0 };
        let tag_w = (hdr.w - tag_x - tag_right_pad).max(40.0);
        let tag_r = ui.at(hdr, tag_x, tag_w, hdr.y, hdr.h);
        ui.canvas.push_clip(tag_r);
        ui.label(tag_r, &tag, 12.5, Font::Medium, t.muted);
        ui.canvas.pop_clip();

        // Clickable 5-segment progress track under header.
        let (prog_bar, rest) = rest.pad(0.0, 8.0, 0.0, 0.0).take_top(10.0);
        let seg_gap = 6.0;
        let seg_w = (prog_bar.w - seg_gap * (STEPS as f32 - 1.0)) / STEPS as f32;
        let step_names = [mark("Experience"), mark("Connect your AI"), mark("Workspace modules"), mark("Style & pace"), mark("Ready")];
        for (i, &sname) in step_names.iter().enumerate() {
            let hit = ui.at(prog_bar, i as f32 * (seg_w + seg_gap), seg_w, prog_bar.y, 10.0);
            let sr = Rect::new(hit.x, hit.y + 3.0, hit.w, 4.0);
            let done = i <= self.onboarding.step;
            let hov = ui.hover(hit);
            if hov {
                ui.set_cursor(Cursor::Hand);
                ui.tooltip(hit, tr(sname));
            }
            ui.canvas.fill_round_rect(
                sr,
                2.0,
                if done {
                    t.series
                } else if hov {
                    t.series.with_alpha(0.35)
                } else {
                    t.wash
                },
            );
            if ui.clicked(hit) {
                self.onboarding.go_step(i);
            }
        }

        // ---- 2. Footer reserved at bottom ----
        let (footer, body) = rest.pad(0.0, 12.0, 0.0, 0.0).take_bottom(44.0);
        let body = body.pad(0.0, 0.0, 0.0, 10.0);

        // ---- 3. Step Content ----
        match self.onboarding.step {
            0 => draw_step_experience(ui, body, &mut self.onboarding, compact),
            STEP_CONNECT => draw_step_connect(ui, body, &mut self.onboarding, &self.ctx.settings),
            STEP_MODULES => draw_step_modules(ui, body, &mut self.onboarding, compact),
            STEP_STYLE => draw_step_style(ui, body, &mut self.onboarding, compact),
            _ => draw_step_ready(ui, body, &mut self.onboarding, compact),
        }

        // Live preview behind the modal whenever appearance, layout, or modules differ from current settings!
        if self.ctx.settings.appearance != self.onboarding.appearance {
            self.ctx.settings.appearance = self.onboarding.appearance;
        }
        if self.ctx.settings.advanced_controls != self.onboarding.advanced {
            self.set_advanced_layout(self.onboarding.advanced);
        }
        if self.onboarding.modules != prev_modules
            || (self.onboarding.modules_overridden && self.ctx.settings.workspace_modules != self.onboarding.modules)
        {
            self.ctx.settings.workspace_modules = self.onboarding.modules.clone();
        }

        // ---- 4. Footer navigation ----
        ui.canvas.fill_rect(Rect::new(footer.x, footer.y, footer.w, 1.0), t.border);
        let nav = footer.pad(0.0, 10.0, 0.0, 0.0);
        let (prev_arrow, next_arrow) = if ui.state.rtl { ("→", "←") } else { ("←", "→") };

        let left_lbl = if self.onboarding.step == 0 {
            tr("Skip for now")
        } else {
            format!("{prev_arrow} {}", tr("Back"))
        };
        let left_w = ui.button_width(&left_lbl).clamp(86.0, 148.0);
        let left_r = ui.at(nav, 0.0, left_w, nav.y, 32.0);
        if ui.button(left_r, &left_lbl, ButtonKind::Ghost) {
            if self.onboarding.step == 0 {
                finish = Some(FinishAction::Skip);
            } else {
                self.onboarding.go_step(self.onboarding.step - 1);
            }
        }

        if self.onboarding.step + 1 < STEPS {
            let next_lbl = format!("{} {next_arrow}", tr("Continue"));
            let next_w = ui.button_width(&next_lbl).clamp(112.0, 180.0);
            let next_r = ui.at(nav, nav.w - next_w, next_w, nav.y, 32.0);
            if ui.button(next_r, &next_lbl, ButtonKind::Primary) {
                self.onboarding.go_step(self.onboarding.step + 1);
            }
        } else {
            let start_v = self.onboarding.start_view.as_str();
            let use_demo = self.ctx.model.is_none() && start_view_wants_demo(start_v);
            let primary_lbl = if use_demo {
                tr("Try with Instant Demo AI")
            } else {
                tr("Open my workspace")
            };
            let primary_w = ui.button_width(&primary_lbl).clamp(140.0, (nav.w - left_w - 16.0).clamp(140.0, 240.0));
            let primary_r = ui.at(nav, nav.w - primary_w, primary_w, nav.y, 32.0);
            if ui.button(primary_r, &primary_lbl, ButtonKind::Primary) {
                finish = Some(FinishAction::LaunchWorkspace);
            }

            let tour_lbl = tr("Watch app tour");
            let tour_w = ui.button_width(&tour_lbl).clamp(110.0, 168.0);
            if nav.w - left_w - primary_w - tour_w >= 24.0 {
                let tour_r = ui.at(nav, nav.w - primary_w - tour_w - 8.0, tour_w, nav.y, 32.0);
                if ui.button(tour_r, &tour_lbl, ButtonKind::Normal) {
                    finish = Some(FinishAction::LaunchTour);
                }
            }
        }

        ui.blocked = prev_blk;

        // ---- 5. Apply completion action (or restore live-preview snapshot on Skip) ----
        if let Some(act) = finish {
            let custom = self.onboarding.to_customization();
            if !matches!(act, FinishAction::Skip) && !self.onboarding.connect.apply(&mut self.ctx.settings) {
                self.ctx.notify(modeldive_ui::NoticeKind::Error, tr("The API key could not be stored. Add it in Settings → Assistant."));
            }
            match act {
                FinishAction::Skip => {
                    self.onboarding.restore_preview(&mut self.ctx.settings);
                    // First-time users who skip setup must always land in calm Simple mode.
                    if !self.ctx.settings.onboarding_done {
                        self.ctx.settings.advanced_controls = false;
                    }
                    self.set_advanced_layout(self.ctx.settings.advanced_controls);
                    self.onboarding.close();
                    ui.state.focus = None;
                    self.ctx.settings.onboarding_done = true;
                    self.ctx.settings.assistant_welcomed = true;
                    self.ctx.settings.save();
                    self.saved = self.ctx.settings.clone();
                }
                FinishAction::LaunchTour => {
                    self.onboarding.close();
                    ui.state.focus = None;
                    let lang_code = custom.language.clone();
                    self.ctx.settings.apply_customization(custom);
                    self.set_advanced_layout(self.ctx.settings.advanced_controls);
                    if !lang_code.is_empty() {
                        crate::lang::set(&lang_code);
                    }
                    self.ctx.settings.save();
                    self.saved = self.ctx.settings.clone();
                    if self.ctx.model.is_none() {
                        self.open_demo_model();
                    }
                    self.open_tour(0);
                }
                FinishAction::LaunchWorkspace => {
                    self.onboarding.close();
                    ui.state.focus = None;
                    let lang_code = custom.language.clone();
                    self.ctx.settings.apply_customization(custom);
                    self.set_advanced_layout(self.ctx.settings.advanced_controls);
                    if !lang_code.is_empty() {
                        crate::lang::set(&lang_code);
                    }
                    self.ctx.settings.save();
                    self.saved = self.ctx.settings.clone();
                    let target = self.ctx.settings.effective_start_view();
                    if target == "Home" {
                        self.showing_welcome = true;
                        self.hub.open = false;
                        self.kaggle.open = false;
                    } else {
                        if self.ctx.model.is_none() && start_view_wants_demo(target) {
                            self.open_demo_model();
                        }
                        self.go(Target { view: target.into(), ..Default::default() });
                    }
                }
            }
        }
    }
}

fn start_view_wants_demo(view: &str) -> bool {
    matches!(view, "Chat" | "Live" | "Tutorial" | "Architecture map" | "Hardware")
}

fn start_view_label(view: &'static str) -> String {
    if view == "Home" {
        tr("Home")
    } else {
        tr(crate::shell::sidebar::display_name(view))
    }
}

fn draw_step_experience(ui: &mut Ui, area: Rect, ob: &mut Onboarding, compact: bool) {
    let t = ui.theme.clone();
    let title = tr("How familiar are you with ML & AI?");
    let sub = tr("We'll tune explanations, layout, and speed to match — you can change anything anytime.");
    let (head, list) = area.take_top(if compact { 48.0 } else { 58.0 });
    ui.label(Rect::new(head.x, head.y, head.w, 26.0), &title, if compact { 18.0 } else { 20.5 }, Font::Bold, t.ink);
    ui.paragraph(Rect::new(head.x, head.y + 26.0, head.w, head.h - 26.0), &sub, 12.5, Font::Regular, t.muted);

    let gap = if compact { 7.0 } else { 10.0 };
    let n = Experience::ALL.len();
    let row_h = ((list.h - gap * (n as f32 - 1.0)) / n as f32).clamp(48.0, 76.0);
    let colors = [t.good, t.series, t.palette[2], t.palette[4]];

    for (i, &exp) in Experience::ALL.iter().enumerate() {
        let r = Rect::new(list.x, list.y + i as f32 * (row_h + gap), list.w, row_h);
        let selected = ob.experience == exp;
        let col = colors[i % colors.len()];
        let (label, sub) = if exp == Experience::Beginner { (mark("I know nothing about AI yet"), mark("Start from zero: plain words, small steps, no course needed first")) } else { (exp.label(), exp.subtitle()) };
        if draw_option_card(ui, r, selected, false, col, &tr(label), &tr(sub), OptionGlyph::Experience(i), compact) {
            ob.set_experience(exp);
        }
    }
}

fn draw_step_connect(ui: &mut Ui, area: Rect, ob: &mut Onboarding, settings: &Settings) {
    let t = ui.theme.clone();
    let current = settings.provider();
    let connected = match current.kind {
        crate::settings::ApiKind::Local => false,
        crate::settings::ApiKind::Cli => cli::ready(current) == Some(true),
        _ => current.needs_key && !ob.key_missing,
    };
    ui.scroll(id("ob-connect-scroll"), area, |ui, a| {
        let w = a.w - 8.0;
        let a = ui.at(a, 0.0, w, a.y, a.h);
        let mut y = a.y;
        ui.label(Rect::new(a.x, y, w, 26.0), &tr("Connect your AI"), 20.0, Font::Bold, t.ink);
        y += 28.0;
        y += ui.paragraph(Rect::new(a.x, y, w, 80.0), &tr("The assistant explains every screen and works the app for you. It needs an AI to answer: use one you already have."), 12.5, Font::Regular, t.muted) + 10.0;
        let head = |ui: &mut Ui, y: &mut f32, s: &str| {
            ui.label(Rect::new(a.x, *y, w, 18.0), s, 13.0, Font::Bold, t.ink);
            *y += 24.0;
        };
        head(ui, &mut y, &tr("On this computer"));
        let chosen = ob.connect.pick.as_ref().map(|p| p.provider.clone());
        let (h, pick) = connect::rows(ui, Rect::new(a.x, y, w, 0.0), settings, &mut ob.connect.checks, connect::Style::Choose, chosen.as_deref(), &mut |_, _| {});
        if let Some(p) = pick {
            // A second click takes the choice back.
            ob.connect.pick = if chosen.as_deref() == Some(p.provider.as_str()) { None } else { Some(p) };
            ob.connect.key.clear();
        }
        y += h + 8.0;

        head(ui, &mut y, &tr("Or paste an API key"));
        let key_services: Vec<&crate::settings::Provider> = settings.providers.iter().filter(|p| p.needs_key).collect();
        let known = crate::settings::provider_for_key(&ob.connect.key);
        let ask = known.is_none() && !ob.connect.key.trim().is_empty();
        let line = Rect::new(a.x, y, w, 30.0);
        let menu_w = if ask { (w * 0.4).min(220.0) } else { 0.0 };
        ui.secret_field(id("ob-key"), ui.at(line, 0.0, w - menu_w - if ask { 8.0 } else { 0.0 }, y, 30.0), &mut ob.connect.key, &tr("paste the key"));
        if !ob.connect.key.trim().is_empty() {
            ob.connect.pick = None;
        }
        if ask {
            let mut names = vec![tr("Which service?")];
            names.extend(key_services.iter().map(|p| tr_dyn(&p.name)));
            let at = ob.connect.key_for.as_ref().and_then(|n| key_services.iter().position(|p| p.name == *n)).map_or(0, |i| i + 1);
            if let Some(i) = ui.dropdown(id("ob-key-for"), ui.at(line, w - menu_w, menu_w, y, 30.0), &names, at) {
                ob.connect.key_for = i.checked_sub(1).map(|i| key_services[i].name.clone());
            }
        }
        y += 36.0;
        let hint = match ob.connect.key_service() {
            Some(n) => trf("This key will be kept for {} when you finish.", &[&tr_dyn(&n)]),
            None if ask => tr("Several services have keys like this. Choose the one it is from, or it will not be kept."),
            None => tr("From Anthropic, OpenAI, Google Gemini, OpenRouter, Groq, Hugging Face and others."),
        };
        y += ui.paragraph(Rect::new(a.x, y, w, 60.0), &hint, 11.5, Font::Regular, if ask && ob.connect.key_for.is_none() { t.notice(modeldive_ui::NoticeKind::Warning).1 } else { t.muted }) + 10.0;

        let later = if connected { trf("Keep using {}", &[&tr_dyn(&current.name)]) } else { tr("Later") };
        let later_sub = if connected { tr("Nothing changes.") } else { tr("The app works without it. You can connect any time from the assistant's panel.") };
        let on = ob.connect.pick.is_none() && ob.connect.key.trim().is_empty();
        let text_w = w - 50.0;
        let sub_h = ui.paragraph_height(text_w, &later_sub, 11.0, Font::Regular);
        let row = Rect::new(a.x, y, w, 34.0 + sub_h);
        if ui.hover(row) {
            ui.set_cursor(Cursor::Hand);
        }
        ui.canvas.fill_round_rect(row, 10.0, if on { t.series.with_alpha(if t.dark { 0.18 } else { 0.10 }) } else if ui.hover(row) { t.wash } else { t.surface });
        ui.canvas.stroke_round_rect(row, 10.0, if on { 1.6 } else { 1.0 }, if on { t.series } else { t.border });
        let dot = ui.at(row, 13.0, 14.0, y + row.h / 2.0 - 7.0, 14.0);
        ui.canvas.stroke_circle(dot.x + 7.0, dot.y + 7.0, 7.0, if on { 1.8 } else { 1.2 }, if on { t.series } else { t.muted });
        if on {
            ui.canvas.fill_circle(dot.x + 7.0, dot.y + 7.0, 3.6, t.series);
        }
        ui.label(ui.at(row, 38.0, text_w, y + 8.0, 19.0), &later, 13.0, Font::Bold, t.ink);
        ui.paragraph(ui.at(row, 38.0, text_w, y + 27.0, sub_h + 2.0), &later_sub, 11.0, Font::Regular, t.muted);
        if ui.clicked(row) | ui.a11y_control(Role::Button, row, &later, on) {
            ob.connect.pick = None;
            ob.connect.key.clear();
        }
        y += row.h + 12.0;
        y += ui.paragraph(Rect::new(a.x, y, w, 100.0), &tr("Where your words go: when you ask, your question and what is on screen are sent to the service you chose. Nothing is sent before you ask or press Test. Ollama, LM Studio and a model you open in ModelDive answer on this computer."), 11.5, Font::Regular, t.muted);
        y - a.y + 10.0
    });
}

fn draw_step_modules(ui: &mut Ui, area: Rect, ob: &mut Onboarding, compact: bool) {
    let t = ui.theme.clone();
    let title = tr("Customise what you need");
    let sub = tr("Pick a quick focus preset or toggle the exact toolkits you want in your workspace.");
    let (head, rest) = area.take_top(if compact { 44.0 } else { 54.0 });
    ui.label(Rect::new(head.x, head.y, head.w, 24.0), &title, if compact { 18.0 } else { 20.5 }, Font::Bold, t.ink);
    ui.paragraph(Rect::new(head.x, head.y + 24.0, head.w, head.h - 24.0), &sub, 12.0, Font::Regular, t.muted);

    // Quick goal preset pills (wraps cleanly onto 2 rows on narrow panes so no preset is ever dropped).
    let mut px = 0.0f32;
    let mut py = 0.0f32;
    let mut pill_rows = 1usize;
    for &goal in &UserGoal::ALL {
        let lbl = tr(goal.short());
        let pw = components::pill_width(ui, &lbl).min(rest.w);
        if px > 0.0 && px + pw > rest.w {
            px = 0.0;
            py += 28.0;
            pill_rows += 1;
        }
        px += pw + 6.0;
    }
    let presets_h = if pill_rows > 1 { py + 32.0 } else if compact { 32.0 } else { 38.0 };
    let (presets_r, list) = rest.take_top(presets_h);
    let mut px = 0.0f32;
    let mut py = presets_r.y + 2.0;
    for &goal in &UserGoal::ALL {
        let lbl = tr(goal.short());
        let pw = components::pill_width(ui, &lbl).min(presets_r.w);
        if px > 0.0 && px + pw > presets_r.w {
            px = 0.0;
            py += 28.0;
        }
        let active = ob.goal == goal && !ob.modules_overridden;
        let tip = tr(goal.subtitle());
        if components::small_pill(ui, ui.at(presets_r, px, pw, py, 24.0), &lbl, active, Some(&tip)) {
            ob.apply_goal_preset(goal);
        }
        px += pw + 6.0;
    }

    // 5 multi-select workspace module cards (scrolls cleanly on very short compact panes).
    let gap = if compact { 6.0 } else { 8.0 };
    let n = WorkspaceModule::ALL.len();
    let natural_row_h = ((list.h - gap * (n as f32 - 1.0)) / n as f32).clamp(48.0, 62.0);
    let total_h = n as f32 * natural_row_h + gap * (n as f32 - 1.0);
    let colors = [t.good, t.series, t.palette[4], t.palette[2], Color::hex(0x14b8a6)];
    if total_h > list.h + 1.0 {
        ui.scroll(id("ob-modules-scroll"), list, |ui, a| {
            for (i, &m) in WorkspaceModule::ALL.iter().enumerate() {
                let r = Rect::new(a.x, a.y + i as f32 * (natural_row_h + gap), a.w, natural_row_h);
                let selected = ob.has_module(m);
                let col = colors[i % colors.len()];
                if draw_option_card(ui, r, selected, true, col, &tr(m.label()), &tr(m.subtitle()), OptionGlyph::Module(i), compact) {
                    ob.toggle_module(m);
                }
            }
            total_h + 4.0
        });
    } else {
        for (i, &m) in WorkspaceModule::ALL.iter().enumerate() {
            let r = Rect::new(list.x, list.y + i as f32 * (natural_row_h + gap), list.w, natural_row_h);
            let selected = ob.has_module(m);
            let col = colors[i % colors.len()];
            if draw_option_card(ui, r, selected, true, col, &tr(m.label()), &tr(m.subtitle()), OptionGlyph::Module(i), compact) {
                ob.toggle_module(m);
            }
        }
    }
}

fn draw_step_style(ui: &mut Ui, area: Rect, ob: &mut Onboarding, compact: bool) {
    let t = ui.theme.clone();
    let title = tr("Tune your style & comfort");
    let sub = tr("Changes preview live right behind this window — switch anything anytime.");
    let (head, rest) = area.take_top(if compact { 46.0 } else { 54.0 });
    ui.label(Rect::new(head.x, head.y, head.w, 24.0), &title, if compact { 18.0 } else { 20.5 }, Font::Bold, t.ink);
    ui.paragraph(Rect::new(head.x, head.y + 24.0, head.w, head.h - 24.0), &sub, 12.0, Font::Regular, t.muted);

    let gap = if compact { 7.0 } else { 10.0 };
    let card_h = if compact { 66.0 } else { 76.0 };
    let r4_h = if compact { 74.0 } else { 84.0 };
    let total_h = 2.0 + 3.0 * (card_h + gap) + r4_h;
    let draw_cards = |ui: &mut Ui, box_r: Rect, ob: &mut Onboarding| {
        let mut y = box_r.y + 2.0;

        // 1. Live Appearance (System | Light | Dark).
        let r1 = Rect::new(box_r.x, y, box_r.w, card_h);
        draw_setting_card_bg(ui, r1, false);
        let seg_w = (r1.w * 0.42).clamp(160.0, 236.0);
        let lbl_w = (r1.w - seg_w - 34.0).max(80.0);
        ui.label(ui.at(r1, 14.0, lbl_w, r1.y + 10.0, 20.0), &tr("Appearance"), 13.5, Font::Bold, t.ink);
        ui.paragraph(ui.at(r1, 14.0, lbl_w, r1.y + 30.0, card_h - 34.0), &tr("Follow the system, or always light or dark."), 11.5, Font::Regular, t.muted);
        let seg_r = ui.at(r1, r1.w - seg_w - 12.0, seg_w, r1.y + (card_h - 28.0) * 0.5, 28.0);
        if let Some(i) = components::segmented_fit(ui, seg_r, &[mark("System"), mark("Light"), mark("Dark")], ob.appearance) {
            ob.appearance = i;
        }
        y += card_h + gap;

        // 2. Workspace layout (Simple | Advanced).
        let r2 = Rect::new(box_r.x, y, box_r.w, card_h);
        draw_setting_card_bg(ui, r2, true);
        let toggle_w = components::disclosure_width(ui).min(r2.w * 0.44);
        let lbl_w = (r2.w - toggle_w - 34.0).max(80.0);
        ui.label(ui.at(r2, 14.0, lbl_w, r2.y + 10.0, 20.0), &tr("Workspace layout"), 13.5, Font::Bold, t.ink);
        let lay_desc = if ob.advanced {
            tr("All 96 views, full controls, and telemetry in the top and status bars.")
        } else {
            tr("Calm, focused workspace with essential tools — zero distractions.")
        };
        ui.paragraph(ui.at(r2, 14.0, lbl_w, r2.y + 30.0, card_h - 34.0), &lay_desc, 11.5, Font::Regular, t.muted);
        let toggle_r = ui.at(r2, r2.w - toggle_w - 12.0, toggle_w, r2.y + (card_h - 28.0) * 0.5, 28.0);
        if components::disclosure_toggle(ui, toggle_r, &mut ob.advanced) {
            ob.layout_overridden = true;
        }
        y += card_h + gap;

        // 3. Live token pace (Calm | Steady | Full speed).
        let r3 = Rect::new(box_r.x, y, box_r.w, card_h);
        draw_setting_card_bg(ui, r3, false);
        let pace_w = (r3.w * 0.44).clamp(168.0, 248.0);
        let lbl_w = (r3.w - pace_w - 34.0).max(80.0);
        ui.label(ui.at(r3, 14.0, lbl_w, r3.y + 10.0, 20.0), &tr("Live token speed"), 13.5, Font::Bold, t.ink);
        let pace_suffix = match ob.live_pace {
            0 => " · Max",
            1 | 2 => " · ~8 tok/s",
            _ => " · ~4 tok/s",
        };
        let pace_hint = format!("{}{pace_suffix}", tr("How fast words stream while watching the model think."));
        ui.paragraph(ui.at(r3, 14.0, lbl_w, r3.y + 30.0, card_h - 34.0), &pace_hint, 11.5, Font::Regular, t.muted);
        let pace_idx = match ob.live_pace {
            0 => 2,
            1 | 2 => 1,
            _ => 0,
        };
        let pace_r = ui.at(r3, r3.w - pace_w - 12.0, pace_w, r3.y + (card_h - 28.0) * 0.5, 28.0);
        if let Some(i) = components::segmented_fit(ui, pace_r, &[mark("Calm"), mark("Steady"), mark("Full speed")], pace_idx) {
            ob.live_pace = match i {
                0 => 3, // 4 tok/s
                1 => 2, // 8 tok/s
                _ => 0, // Full native speed
            };
            ob.pace_overridden = true;
        }
        y += card_h + gap;

        // 4. Guidance & Assistant toggles.
        let r4 = Rect::new(box_r.x, y, box_r.w, r4_h);
        draw_setting_card_bg(ui, r4, false);
        let row_gap = if compact { 28.0 } else { 32.0 };
        let chk1 = ui.at(r4, 14.0, r4.w - 28.0, r4.y + 10.0, 24.0);
        if ui.checkbox(chk1, &tr("Show plain-English beginner guides inside views"), &mut ob.learning_hints) {
            ob.hints_overridden = true;
        }
        let chk2 = ui.at(r4, 14.0, r4.w - 28.0, r4.y + 10.0 + row_gap, 24.0);
        ui.checkbox(chk2, &tr("Open the AI Assistant panel when I start"), &mut ob.assistant_open);
    };
    if total_h > rest.h + 1.0 {
        ui.scroll(id("ob-style-scroll"), rest, |ui, a| {
            draw_cards(ui, a, ob);
            total_h + 6.0
        });
    } else {
        draw_cards(ui, rest, ob);
    }
}

fn draw_step_ready(ui: &mut Ui, area: Rect, ob: &mut Onboarding, compact: bool) {
    let t = ui.theme.clone();
    let title = tr("Your workspace is ready");
    let sub = tr("Everything below is tuned for your needs and this device — you can re-open setup anytime.");
    let (head, rest) = area.take_top(if compact { 46.0 } else { 54.0 });
    ui.label(Rect::new(head.x, head.y, head.w, 24.0), &title, if compact { 18.0 } else { 20.5 }, Font::Bold, t.ink);
    ui.paragraph(Rect::new(head.x, head.y + 24.0, head.w, head.h - 24.0), &sub, 12.0, Font::Regular, t.muted);

    let gap = if compact { 8.0 } else { 10.0 };
    let hw_h = if compact { 64.0 } else { 72.0 };
    let prof_h = if compact { 104.0 } else { 120.0 };
    let mcp_h = if compact { 78.0 } else { 86.0 };
    let start_h = if compact { 60.0 } else { 68.0 };
    let total_h = 2.0 + hw_h + gap + prof_h + gap + mcp_h + gap + start_h + 4.0;

    let draw_ready_cards = |ui: &mut Ui, box_r: Rect, ob: &mut Onboarding| {
        let mut y = box_r.y + 2.0;

        // 1. Live Hardware & Model Fit card (uses our cross-OS CPU/RAM/GPU probe).
        let hw = Rect::new(box_r.x, y, box_r.w, hw_h);
        ui.canvas.fill_round_rect(hw, 10.0, t.good.with_alpha(if t.dark { 0.13 } else { 0.08 }));
        ui.canvas.stroke_round_rect(hw, 10.0, 1.0, t.good.with_alpha(0.35));
        let (chip, mem_total) = {
            let mach = ob.machine.get_or_insert_with(sys::machine);
            (mach.chip.clone(), mach.memory)
        };
        let gpu = sys::gpu_info();
        let hw_line = match &gpu {
            Some(g) if g.vram_total > 0 && g.name.eq_ignore_ascii_case(&chip) => {
                format!("{} · {} · GPU ({})", chip, util::mem_bytes(mem_total as f64), util::mem_bytes(g.vram_total as f64))
            }
            Some(g) if g.vram_total > 0 => format!("{} · {} · {} ({})", chip, util::mem_bytes(mem_total as f64), g.name, util::mem_bytes(g.vram_total as f64)),
            Some(g) if !g.name.eq_ignore_ascii_case(&chip) => format!("{} · {} · {}", chip, util::mem_bytes(mem_total as f64), g.name),
            _ => format!("{} · {}", chip, util::mem_bytes(mem_total as f64)),
        };
        let vram_gb = gpu.as_ref().map(|g| g.vram_total >> 30).unwrap_or(0);
        let ram_gb = mem_total >> 30;
        let fit_note = if vram_gb >= 16 || ram_gb >= 32 {
            tr("Ready for 7B–32B local models, fast GPU offload, and full visual labs.")
        } else if vram_gb >= 6 || ram_gb >= 16 {
            tr("Great for 1B–8B local models and smooth interactive inspections.")
        } else {
            tr("Built-in offline Demo AI and compact 0.5B–3B models will run smoothly.")
        };
        ui.label(ui.at(hw, 14.0, hw.w - 28.0, hw.y + 8.0, 16.0), &tr("Detected hardware"), 11.0, Font::Medium, t.good);
        let hw_r = ui.at(hw, 14.0, hw.w - 28.0, hw.y + 24.0, 20.0);
        ui.canvas.push_clip(hw_r);
        ui.label(hw_r, &hw_line, 13.0, Font::Bold, t.ink);
        ui.canvas.pop_clip();
        ui.label(ui.at(hw, 14.0, hw.w - 28.0, hw.y + 44.0, 18.0), &fit_note, 11.5, Font::Regular, t.muted);
        y += hw_h + gap;

        // 2. Profile summary + enabled Workspace Modules chips.
        let prof = Rect::new(box_r.x, y, box_r.w, prof_h);
        ui.canvas.fill_round_rect(prof, 10.0, t.series.with_alpha(if t.dark { 0.13 } else { 0.07 }));
        ui.canvas.stroke_round_rect(prof, 10.0, 1.0, t.series.with_alpha(0.30));

        let col_w = (prof.w - 28.0) / 3.0;
        ui.label(ui.at(prof, 14.0, col_w - 6.0, prof.y + 8.0, 15.0), &tr("Experience"), 10.5, Font::Medium, t.muted);
        ui.label(ui.at(prof, 14.0, col_w - 6.0, prof.y + 23.0, 20.0), &tr(ob.experience.short()), 13.0, Font::Bold, t.ink);

        let layout_lbl = if ob.advanced { tr("Advanced") } else { tr("Simple") };
        ui.label(ui.at(prof, 14.0 + col_w, col_w - 6.0, prof.y + 8.0, 15.0), &tr("Workspace layout"), 10.5, Font::Medium, t.muted);
        ui.label(ui.at(prof, 14.0 + col_w, col_w - 6.0, prof.y + 23.0, 20.0), &layout_lbl, 13.0, Font::Bold, t.ink);

        let theme_lbl = tr([mark("System"), mark("Light"), mark("Dark")][ob.appearance.min(2)]);
        ui.label(ui.at(prof, 14.0 + col_w * 2.0, col_w - 6.0, prof.y + 8.0, 15.0), &tr("Appearance"), 10.5, Font::Medium, t.muted);
        ui.label(ui.at(prof, 14.0 + col_w * 2.0, col_w - 6.0, prof.y + 23.0, 20.0), &theme_lbl, 13.0, Font::Bold, t.ink);

        let div_y = prof.y + 48.0;
        ui.canvas.fill_rect(Rect::new(prof.x + 14.0, div_y, prof.w - 28.0, 1.0), t.border.with_alpha(0.55));
        ui.label(ui.at(prof, 14.0, prof.w - 28.0, div_y + 7.0, 16.0), &tr("Active workspace modules"), 11.0, Font::Medium, t.muted);

        let mod_items: Vec<(String, f32)> = WorkspaceModule::ALL
            .iter()
            .filter(|&&m| ob.has_module(m))
            .map(|&m| {
                let txt = tr(m.short());
                let cw = ui.text_width(&txt, 11.0, Font::Medium) + 18.0;
                (txt, cw)
            })
            .collect();
        let mod_tot: f32 = mod_items.iter().map(|(_, cw)| *cw).sum::<f32>() + (mod_items.len().saturating_sub(1)) as f32 * 6.0;
        let mod_bg = if t.dark { Color::hex(0x162235) } else { t.surface };
        crate::components::hstrip(ui, id("ob-active-mods"), Rect::new(prof.x + 14.0, div_y + 25.0, (prof.w - 28.0).max(60.0), 24.0), mod_tot, mod_bg, |ui, sr, sx| {
            let mut cx = 0.0f32;
            for (txt, cw) in &mod_items {
                let cr = ui.at(sr, cx - sx, *cw, sr.y + 1.0, 22.0);
                ui.canvas.fill_round_rect(cr, 11.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                ui.label_center(cr, txt, 11.0, Font::Medium, t.series_strong);
                cx += *cw + 6.0;
            }
        });
        y += prof_h + gap;

        // 3. Connect AI Agents via MCP right during onboarding (1-click Cursor + Copy for Claude Code / Antigravity / Codex / OpenCode).
        let mcp = Rect::new(box_r.x, y, box_r.w, mcp_h);
        let mcp_accent = Color::hex(0x0284C7);
        ui.canvas.fill_round_rect(mcp, 10.0, mcp_accent.with_alpha(if t.dark { 0.14 } else { 0.07 }));
        ui.canvas.stroke_round_rect(mcp, 10.0, 1.0, mcp_accent.with_alpha(0.32));
        ui.label(ui.at(mcp, 14.0, mcp.w - 28.0, mcp.y + 8.0, 18.0), &tr("Connect AI Agents (MCP)"), 13.0, Font::Bold, t.ink);
        ui.label(
            ui.at(mcp, 14.0, mcp.w - 28.0, mcp.y + 26.0, 16.0),
            &tr("Link ModelDive's 690+ tools to Cursor, Claude Code, Antigravity, Codex, or OpenCode."),
            11.0,
            Font::Regular,
            t.muted,
        );
        let exe = crate::views::serve::exe();
        let mcp_copied = ob.mcp_copied;
        let is_copied = |key: &str| mcp_copied.is_some_and(|(k, ts)| k == key && ui.input.time - ts < 1.8);
        let btn_y = mcp.y + mcp_h - 36.0;
        let btn_gap = 6.0;
        let mut bx = 14.0;
        let cur_lbl = &tr("Install in Cursor");
        let cur_w = ui.button_width(cur_lbl).max(114.0);
        if ui.button(ui.at(mcp, bx, cur_w, btn_y, 26.0), cur_lbl, ButtonKind::Primary) {
            crate::views::serve::open_external_url(&crate::views::serve::cursor_mcp_deeplink(&exe));
        }
        bx += cur_w + btn_gap;
        let claude_lbl = if is_copied("claude") { tr("Copied") } else { "Claude Code".to_string() };
        let claude_w = ui.button_width(&claude_lbl).max(90.0);
        if bx + claude_w <= mcp.w - 14.0 && ui.button(ui.at(mcp, bx, claude_w, btn_y, 26.0), &claude_lbl, ButtonKind::Ghost) {
            ui.state.clipboard_out = Some(format!("claude mcp add modeldive -- {exe} mcp"));
            ob.mcp_copied = Some(("claude", ui.input.time));
        }
        bx += claude_w + btn_gap;
        let agy_lbl = if is_copied("antigravity") { tr("Copied") } else { "Antigravity".to_string() };
        let agy_w = ui.button_width(&agy_lbl).max(86.0);
        if bx + agy_w <= mcp.w - 14.0 && ui.button(ui.at(mcp, bx, agy_w, btn_y, 26.0), &agy_lbl, ButtonKind::Ghost) {
            ui.state.clipboard_out = Some(format!("{{\n  \"mcpServers\": {{\n    \"modeldive\": {{\n      \"command\": \"{exe}\",\n      \"args\": [\"mcp\"]\n    }}\n  }}\n}}"));
            ob.mcp_copied = Some(("antigravity", ui.input.time));
        }
        bx += agy_w + btn_gap;
        let codex_lbl = if is_copied("codex") { tr("Copied") } else { "Codex".to_string() };
        let codex_w = ui.button_width(&codex_lbl).max(66.0);
        if bx + codex_w <= mcp.w - 14.0 && ui.button(ui.at(mcp, bx, codex_w, btn_y, 26.0), &codex_lbl, ButtonKind::Ghost) {
            ui.state.clipboard_out = Some(format!("codex mcp add modeldive -- {exe} mcp"));
            ob.mcp_copied = Some(("codex", ui.input.time));
        }
        bx += codex_w + btn_gap;
        let oc_lbl = if is_copied("opencode") { tr("Copied") } else { "OpenCode".to_string() };
        let oc_w = ui.button_width(&oc_lbl).max(80.0);
        if bx + oc_w <= mcp.w - 14.0 && ui.button(ui.at(mcp, bx, oc_w, btn_y, 26.0), &oc_lbl, ButtonKind::Ghost) {
            ui.state.clipboard_out = Some(format!("opencode mcp add modeldive --global -- {exe} mcp"));
            ob.mcp_copied = Some(("opencode", ui.input.time));
        }
        y += mcp_h + gap;

        // 4. Starting Screen picker ("Start ModelDive in").
        let sr = Rect::new(box_r.x, y, box_r.w, start_h);
        draw_setting_card_bg(ui, sr, false);
        let drop_w = (sr.w * 0.42).clamp(150.0, 230.0);
        let lbl_w = (sr.w - drop_w - 34.0).max(80.0);
        ui.label(ui.at(sr, 14.0, lbl_w, sr.y + 10.0, 20.0), &tr("Start ModelDive in"), 13.5, Font::Bold, t.ink);
        ui.paragraph(ui.at(sr, 14.0, lbl_w, sr.y + 30.0, start_h - 34.0), &tr("Choose which screen opens right after setup."), 11.5, Font::Regular, t.muted);
        let mut views: Vec<&'static str> = START_VIEWS.to_vec();
        if beginner_start() == START_HERE && !views.contains(&START_HERE) {
            views.insert(1, START_HERE);
        }
        let opts: Vec<String> = views.iter().map(|&v| start_view_label(v)).collect();
        let cur = views.iter().position(|&v| v == ob.start_view).unwrap_or(0);
        let drop_r = ui.at(sr, sr.w - drop_w - 12.0, drop_w, sr.y + (start_h - 28.0) * 0.5, 28.0);
        if let Some(i) = ui.dropdown(id("ob-start-view"), drop_r, &opts, cur) {
            ob.start_view = views[i].to_string();
            ob.start_overridden = true;
        }
    };
    if total_h > rest.h + 1.0 {
        ui.scroll(id("ob-ready-scroll"), rest, |ui, a| {
            draw_ready_cards(ui, a, ob);
            total_h + 6.0
        });
    } else {
        draw_ready_cards(ui, rest, ob);
    }
}

fn draw_setting_card_bg(ui: &mut Ui, r: Rect, tinted: bool) {
    let t = ui.theme.clone();
    let fill = if tinted {
        t.wash.with_alpha(if t.dark { 0.55 } else { 0.65 })
    } else {
        t.surface
    };
    ui.canvas.fill_round_rect(r, 10.0, fill);
    ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
}

#[derive(Clone, Copy)]
enum OptionGlyph {
    Experience(usize),
    Module(usize),
}

#[allow(clippy::too_many_arguments)]
fn draw_option_card(
    ui: &mut Ui,
    r: Rect,
    selected: bool,
    checkbox: bool,
    accent: Color,
    title: &str,
    subtitle: &str,
    glyph: OptionGlyph,
    compact: bool,
) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(r);
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    let fill = if selected {
        accent.with_alpha(if t.dark { 0.18 } else { 0.11 })
    } else if hover {
        t.wash
    } else {
        t.surface
    };
    let stroke = if selected {
        accent
    } else if hover {
        t.axis
    } else {
        t.border
    };
    ui.canvas.fill_round_rect(r, 10.0, fill);
    ui.canvas.stroke_round_rect(r, 10.0, if selected { 1.6 } else { 1.0 }, stroke);

    // Leading circular vector emblem.
    let icon_sz = if compact { 26.0 } else { 32.0 };
    let icon_r = ui.at(r, 12.0, icon_sz, r.y + (r.h - icon_sz) * 0.5, icon_sz);
    let icx = icon_r.x + icon_r.w * 0.5;
    let icy = icon_r.y + icon_r.h * 0.5;
    ui.canvas.fill_circle(icx, icy, icon_sz * 0.5, accent.with_alpha(if selected { 0.28 } else { 0.14 }));
    draw_option_glyph(ui.canvas, icx, icy, glyph, if selected { accent } else { t.ink2 });

    // Trailing indicator: crisp checkbox (multi-select modules) or radio dot (single-select experience).
    let ind_r = ui.at(r, r.w - 28.0, 16.0, r.y + (r.h - 16.0) * 0.5, 16.0);
    if checkbox {
        if selected {
            ui.canvas.fill_round_rect(ind_r, 4.0, accent);
            let cx = ind_r.x + 8.0;
            let cy = ind_r.y + 8.0;
            ui.canvas.polyline(&[(cx - 3.6, cy + 0.2), (cx - 0.9, cy + 3.0), (cx + 3.8, cy - 2.6)], 1.8, Color::rgb(255, 255, 255));
        } else {
            ui.canvas.stroke_round_rect(ind_r, 4.0, 1.3, t.muted);
        }
    } else {
        let rcx = ind_r.x + 8.0;
        let rcy = ind_r.y + 8.0;
        ui.canvas.stroke_circle(rcx, rcy, 7.0, if selected { 1.8 } else { 1.2 }, if selected { accent } else { t.muted });
        if selected {
            ui.canvas.fill_circle(rcx, rcy, 3.6, accent);
        }
    }

    // Text column.
    let tx = 12.0 + icon_sz + 12.0;
    let tw = (r.w - tx - 36.0).max(60.0);
    let title_y = r.y + (r.h - if compact { 30.0 } else { 34.0 }) * 0.5;
    let tr1 = ui.at(r, tx, tw, title_y, 17.0);
    let tr2 = ui.at(r, tx, tw, title_y + 17.0, 15.0);
    ui.canvas.push_clip(tr1);
    ui.label(tr1, title, if compact { 12.5 } else { 13.5 }, Font::Bold, t.ink);
    ui.canvas.pop_clip();
    ui.canvas.push_clip(tr2);
    ui.label(tr2, subtitle, if compact { 10.5 } else { 11.5 }, Font::Regular, t.muted);
    ui.canvas.pop_clip();

    ui.clicked(r) | ui.a11y_control(if checkbox { Role::CheckBox } else { Role::Button }, r, title, selected)
}

/// Pure-Canvas vector icons for each experience and workspace module option (zero font-glyph dependencies).
fn draw_option_glyph(c: &mut Canvas, cx: f32, cy: f32, glyph: OptionGlyph, col: Color) {
    match glyph {
        OptionGlyph::Experience(0) => {
            // Sprout / fresh start: stem + two clean leaves.
            c.line(cx, cy + 6.0, cx, cy - 3.0, 1.7, col);
            c.fill_circle(cx - 3.5, cy - 2.5, 2.8, col);
            c.fill_circle(cx + 3.5, cy - 4.0, 2.6, col);
        }
        OptionGlyph::Experience(1) => {
            // Open book / learning: two angled pages.
            c.polyline(&[(cx - 6.5, cy - 3.0), (cx, cy - 1.0), (cx + 6.5, cy - 3.0)], 1.6, col);
            c.polyline(&[(cx - 6.5, cy + 4.5), (cx, cy + 6.0), (cx + 6.5, cy + 4.5)], 1.6, col);
            c.line(cx, cy - 1.0, cx, cy + 6.0, 1.4, col);
            c.line(cx - 6.5, cy - 3.0, cx - 6.5, cy + 4.5, 1.4, col);
            c.line(cx + 6.5, cy - 3.0, cx + 6.5, cy + 4.5, 1.4, col);
        }
        OptionGlyph::Experience(2) => {
            // Builder cube / blocks.
            let pts = [(cx, cy - 6.5), (cx + 6.0, cy - 3.0), (cx + 6.0, cy + 3.5), (cx, cy + 6.8), (cx - 6.0, cy + 3.5), (cx - 6.0, cy - 3.0), (cx, cy - 6.5)];
            c.polyline(&pts, 1.5, col);
            c.line(cx, cy, cx, cy + 6.8, 1.3, col);
            c.line(cx, cy, cx + 6.0, cy - 3.0, 1.3, col);
            c.line(cx, cy, cx - 6.0, cy - 3.0, 1.3, col);
        }
        OptionGlyph::Experience(_) => {
            // Research node network.
            let r = 5.5;
            for i in 0..3 {
                let a = (i as f32 / 3.0) * TAU - 0.5;
                let nx = cx + a.cos() * r;
                let ny = cy + a.sin() * r;
                c.line(cx, cy, nx, ny, 1.4, col);
                c.fill_circle(nx, ny, 2.2, col);
            }
            c.fill_circle(cx, cy, 2.6, col);
        }
        OptionGlyph::Module(0) => {
            // 4-point discovery spark built from 8 triangles around center.
            let r = 6.2;
            let ir = 2.0;
            let c0 = (cx, cy);
            c.fill_triangle([c0, (cx, cy - r), (cx + ir, cy - ir)], col);
            c.fill_triangle([c0, (cx, cy - r), (cx - ir, cy - ir)], col);
            c.fill_triangle([c0, (cx + r, cy), (cx + ir, cy - ir)], col);
            c.fill_triangle([c0, (cx + r, cy), (cx + ir, cy + ir)], col);
            c.fill_triangle([c0, (cx, cy + r), (cx + ir, cy + ir)], col);
            c.fill_triangle([c0, (cx, cy + r), (cx - ir, cy + ir)], col);
            c.fill_triangle([c0, (cx - r, cy), (cx - ir, cy + ir)], col);
            c.fill_triangle([c0, (cx - r, cy), (cx - ir, cy - ir)], col);
        }
        OptionGlyph::Module(1) => {
            // Chat bubble.
            c.stroke_round_rect(Rect::new(cx - 6.5, cy - 5.0, 13.0, 9.0), 3.0, 1.5, col);
            c.line(cx - 2.5, cy + 4.0, cx - 5.0, cy + 6.8, 1.5, col);
        }
        OptionGlyph::Module(2) => {
            // Eye / inspect inside.
            c.polyline(&[(cx - 7.0, cy), (cx - 3.0, cy - 4.0), (cx + 3.0, cy - 4.0), (cx + 7.0, cy), (cx + 3.0, cy + 4.0), (cx - 3.0, cy + 4.0), (cx - 7.0, cy)], 1.5, col);
            c.fill_circle(cx, cy, 2.3, col);
        }
        OptionGlyph::Module(3) => {
            // Sliders / tune & build.
            c.line(cx - 6.0, cy - 3.2, cx + 6.0, cy - 3.2, 1.5, col);
            c.fill_circle(cx + 2.0, cy - 3.2, 2.4, col);
            c.line(cx - 6.0, cy + 3.2, cx + 6.0, cy + 3.2, 1.5, col);
            c.fill_circle(cx - 2.2, cy + 3.2, 2.4, col);
        }
        OptionGlyph::Module(_) => {
            // DNA double helix twist.
            let mut s1 = Vec::with_capacity(9);
            let mut s2 = Vec::with_capacity(9);
            for i in 0..=8 {
                let k = i as f32 / 8.0;
                let y = cy - 6.0 + k * 12.0;
                let dx = (k * TAU).sin() * 4.2;
                s1.push((cx + dx, y));
                s2.push((cx - dx, y));
            }
            c.polyline(&s1, 1.5, col);
            c.polyline(&s2, 1.5, col);
        }
    }
}

fn draw_close_btn(ui: &mut Ui, r: Rect, tip: &str) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(r);
    if hover {
        ui.canvas.fill_round_rect(r, 7.0, t.wash);
        ui.set_cursor(Cursor::Hand);
    }
    let col = if hover { t.ink } else { t.muted };
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let d = 4.4;
    ui.canvas.line(cx - d, cy - d, cx + d, cy + d, 1.6, col);
    ui.canvas.line(cx + d, cy - d, cx - d, cy + d, 1.6, col);
    ui.tooltip(r, tip.to_string());
    ui.clicked(r) | ui.a11y_control(Role::Button, r, tip, false)
}
