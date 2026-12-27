//! Interactive In-App Spotlight Tour.
//!
//! Instead of a disconnected slideshow modal, this tour spotlights the real live UI controls
//! across ModelDive (Top bar `Open…`, `Simple | Advanced`, Sidebar & `Filter views`, live
//! Workspace views, `Ask AI`, and `Settings`) using a 4-strip scrim cutout, glowing focus frame,
//! smooth spotlight glide, and a compact anchored coachmark popover with a directional pointer.
//!
//! The bright spotlight cutout stays genuinely interactive: users can click the highlighted
//! controls directly (toggle Simple/Advanced live, search or pick views in the sidebar, load the
//! instant demo AI, switch real views, or open Ask AI) and receive immediate feedback.

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{ease, lerp, pulse, Ease};
use modeldive_ui::{ButtonKind, Cursor, Font, Key, Ui};

use crate::lang::{self, mark, tr, trf};
use crate::workspace::Target;
use crate::Studio;

/// Total number of interactive tour stops.
pub const CHAPTERS: usize = 7;

thread_local! {
    static OPEN_REQUESTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ask the shell to open the interactive app tour on this frame (callable from any view).
pub fn request_open() {
    OPEN_REQUESTED.with(|c| c.set(true));
}

/// Consume a pending open request from a view (called once per frame by the shell).
pub fn take_open() -> bool {
    OPEN_REQUESTED.with(|c| c.replace(false))
}

/// Which real UI landmark a tour stop spotlights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Anchor {
    TopbarOpen,
    TopbarMode,
    SidebarNav,
    Workspace,
    Mindbreaker,
    TopbarAsk,
    SidebarSettings,
}

/// Which side of the spotlight the floating coachmark popover attaches to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Placement {
    Below,
    Above,
    Right,
    Left,
    InsideCorner,
}

struct StepMeta {
    location: &'static str,
    title: &'static str,
    body: &'static str,
    try_prompt: &'static str,
    done_prompt: &'static str,
    anchor: Anchor,
}

const STEPS: [StepMeta; CHAPTERS] = [
    StepMeta {
        location: mark("Top bar"),
        title: mark("Open a model — or try the demo"),
        body: mark("Use Open… anytime to pick a local model file. No file handy? Load the instant offline demo right below."),
        try_prompt: mark("Click Open… above, or load the instant demo"),
        done_prompt: mark("Model ready — let's take a quick look around"),
        anchor: Anchor::TopbarOpen,
    },
    StepMeta {
        location: mark("Top bar"),
        title: mark("Simple or Advanced, anytime"),
        body: mark("Simple keeps everyday tools calm and clear. Switch to Advanced whenever you want all 96 pro views."),
        try_prompt: mark("Try clicking Simple or Advanced above"),
        done_prompt: mark("Switched live! Watch the sidebar update"),
        anchor: Anchor::TopbarMode,
    },
    StepMeta {
        location: mark("Sidebar"),
        title: mark("Jump to any view in seconds"),
        body: mark("Tools are grouped here by task. Type in Filter views to search, or click any item to switch screens."),
        try_prompt: mark("Try typing in Filter views or clicking a view"),
        done_prompt: mark("Nice! Press ⌘K anytime to jump even faster"),
        anchor: Anchor::SidebarNav,
    },
    StepMeta {
        location: mark("Workspace"),
        title: mark("Every page shows you around"),
        body: mark("The first time you open a page, a pointer acts out the most important things to do there. Press Show me at the top of a page to see them again."),
        try_prompt: mark("Try switching between live views below"),
        done_prompt: mark("Every view reacts live as you explore"),
        anchor: Anchor::Workspace,
    },
    StepMeta {
        location: mark("New"),
        title: mark("Mindbreaker: take any model apart"),
        body: mark("Drag the pieces of a model, change its weights, teach it with your data, and compare both answers. The original file never changes."),
        try_prompt: mark("Click it to take a model apart"),
        done_prompt: mark("There it is: drag a block and ask both"),
        anchor: Anchor::Mindbreaker,
    },
    StepMeta {
        location: mark("Top bar"),
        title: mark("Ask AI about what's on screen"),
        body: mark("Stuck on a chart or term? Open Ask AI anytime — it sees your active view and explains it clearly."),
        try_prompt: mark("Try clicking Ask AI above"),
        done_prompt: mark("Ask AI is open — it reads the screen with you"),
        anchor: Anchor::TopbarAsk,
    },
    StepMeta {
        location: mark("Settings"),
        title: mark("Personalise ModelDive anytime"),
        body: mark("Change language, theme, active modules, or re-run the setup wizard here whenever your workflow shifts."),
        try_prompt: mark("Click Settings to open it, or finish the tour"),
        done_prompt: mark("You're all set — make ModelDive yours"),
        anchor: Anchor::SidebarSettings,
    },
];

/// State for the interactive in-app spotlight tour.
pub struct Tour {
    pub open: bool,
    pub step: usize,
    /// Suppresses outside-click self-dismiss on the exact frame the tour was opened by a click.
    just_opened: bool,
    /// Accumulated animation time within the current step (seconds).
    pub elapsed: f32,
    /// Smooth spotlight glide progress 0..1 when moving between stops.
    transition: f32,
    /// Last wall-clock `ui.input.time` seen, for smooth dt integration.
    last_time: Option<f64>,
    /// Previous and current spotlight rects for smooth gliding between UI landmarks.
    prev_spot: Option<Rect>,
    cur_spot: Option<Rect>,
    /// Interactive cutout rect exposed to `UiState::spotlight_hole` on the next frame.
    hole_rect: Option<Rect>,
    /// Floating coachmark popover rect exposed to `UiState::spotlight_card` on the next frame.
    popover_rect: Option<Rect>,
    /// Per-step interactive completion flags.
    completed: [bool; CHAPTERS],
    /// Baseline snapshots captured when entering a step so real user interactions are detected.
    step_initialized: bool,
    baseline_advanced: bool,
    baseline_view: &'static str,
    baseline_filter: String,
    baseline_assistant: bool,
}

impl Default for Tour {
    fn default() -> Self {
        Tour {
            open: false,
            step: 0,
            just_opened: false,
            elapsed: 0.0,
            transition: 1.0,
            last_time: None,
            prev_spot: None,
            cur_spot: None,
            hole_rect: None,
            popover_rect: None,
            completed: [false; CHAPTERS],
            step_initialized: false,
            baseline_advanced: false,
            baseline_view: "",
            baseline_filter: String::new(),
            baseline_assistant: false,
        }
    }
}

impl Tour {
    /// Open the tour at stop `step` (clamped to `0..CHAPTERS`).
    pub fn show(&mut self, step: usize) {
        self.open = true;
        self.just_opened = true;
        self.completed = [false; CHAPTERS];
        self.prev_spot = None;
        self.cur_spot = None;
        self.hole_rect = None;
        self.popover_rect = None;
        self.go_step(step);
        self.last_time = None;
    }

    /// Close the tour overlay and clear live spotlight geometry.
    pub fn close(&mut self) {
        self.open = false;
        self.just_opened = false;
        self.hole_rect = None;
        self.popover_rect = None;
        self.step_initialized = false;
    }

    /// Jump to a specific stop, smoothly gliding the spotlight from its previous location.
    pub fn go_step(&mut self, step: usize) {
        self.prev_spot = self.cur_spot;
        self.step = step.min(CHAPTERS - 1);
        self.elapsed = 0.0;
        self.transition = 0.0;
        self.step_initialized = false;
    }

    /// Advance to the next stop (returns `false` when already on the last stop).
    pub fn next(&mut self) -> bool {
        if self.step + 1 < CHAPTERS {
            self.go_step(self.step + 1);
            true
        } else {
            false
        }
    }

    /// Return to the previous stop (returns `false` when already on the first stop).
    pub fn prev(&mut self) -> bool {
        if self.step > 0 {
            self.go_step(self.step - 1);
            true
        } else {
            false
        }
    }

    /// Bright cutout rect inside which real underlying UI widgets remain clickable.
    pub(crate) fn interactive_hole(&self) -> Option<Rect> {
        if self.open && !self.just_opened {
            self.hole_rect
        } else {
            None
        }
    }

    /// Bounding rect of the floating coachmark popover card (wins hit-tests over `interactive_hole`).
    pub(crate) fn card_rect(&self) -> Option<Rect> {
        if self.open {
            self.popover_rect
        } else {
            None
        }
    }

    /// Whether the user has completed the live interactive prompt for `step`.
    pub fn is_step_done(&self, step: usize) -> bool {
        self.completed.get(step).copied().unwrap_or(false)
    }

    /// Step internal clocks from `ui.input.time`.
    fn tick(&mut self, now: f64, snapshot_mode: bool, reduced_motion: bool) {
        if snapshot_mode || reduced_motion {
            if self.elapsed < 0.01 {
                self.elapsed = 1.2;
            }
            self.transition = 1.0;
            self.last_time = Some(now);
            return;
        }
        let dt = match self.last_time {
            Some(prev) if now >= prev => ((now - prev) as f32).clamp(0.0, 0.05),
            _ => 1.0 / 60.0,
        };
        self.last_time = Some(now);
        self.transition = (self.transition + dt * 3.4).min(1.0);
        self.elapsed += dt;
    }
}

impl Studio {
    /// Open the interactive spotlight tour (closing transient popovers/palette cleanly).
    pub fn open_tour(&mut self, step: usize) {
        self.close_overlays();
        self.tour.show(step);
    }

    /// Resolve the real live screen rectangle for the active tour stop.
    fn resolve_tour_spotlight(&self, anchor: Anchor, all: Rect, main: Rect) -> Rect {
        let raw = match anchor {
            Anchor::TopbarOpen => super::topbar::open_rect().unwrap_or_else(|| Rect::new(all.right() - 108.0, all.y + 8.0, 96.0, 32.0)),
            Anchor::TopbarMode => super::topbar::mode_rect()
                .or_else(super::topbar::more_rect)
                .unwrap_or_else(|| Rect::new(all.right() - 280.0, all.y + 10.0, 130.0, 28.0)),
            Anchor::SidebarNav => super::sidebar::nav_rect().unwrap_or_else(|| Rect::new(all.x + 8.0, all.y + 52.0, 210.0, (all.h * 0.45).max(120.0))),
            Anchor::Workspace => {
                let inset = if main.w > 200.0 && main.h > 160.0 { 10.0 } else { 4.0 };
                main.inset(inset)
            }
            Anchor::Mindbreaker => {
                let card = super::welcome::banner_rect().filter(|r| self.is_welcome() && r.y >= main.y && r.bottom() <= main.bottom());
                card.or_else(super::sidebar::new_page_rect).unwrap_or_else(|| main.inset(10.0))
            }
            Anchor::TopbarAsk => super::topbar::ask_rect()
                .or_else(super::topbar::more_rect)
                .unwrap_or_else(|| Rect::new(all.right() - 200.0, all.y + 8.0, 86.0, 32.0)),
            Anchor::SidebarSettings => super::sidebar::settings_rect()
                .or_else(super::sidebar::nav_rect)
                .unwrap_or_else(|| Rect::new(all.x + 10.0, all.bottom() - 84.0, 200.0, 32.0)),
        };
        let pad = if anchor == Anchor::Workspace { 0.0 } else { 6.0 };
        clamp_rect(
            Rect::new(raw.x - pad, raw.y - pad, raw.w + pad * 2.0, raw.h + pad * 2.0),
            all,
        )
    }

    /// Draw the interactive in-app spotlight tour overlay and handle live user interactions.
    pub(crate) fn tour_frame(&mut self, ui: &mut Ui, all: Rect, main: Rect, handle_escape: bool) {
        if !self.tour.open {
            return;
        }
        let just_opened = std::mem::replace(&mut self.tour.just_opened, false);
        let t = ui.theme.clone();
        let reduced = ui.state.reduced_motion;
        self.tour.tick(ui.input.time, self.in_snapshot, reduced);
        if !self.in_snapshot && !reduced {
            if self.tour.transition < 0.999 {
                ui.state.animating = true;
            } else {
                // Throttle steady ring pulse to ~30 fps via next_wake instead of continuous 120 Hz burn.
                ui.state.next_wake = Some(ui.state.next_wake.map_or(0.033, |w| w.min(0.033)));
            }
        }

        let step = self.tour.step.min(CHAPTERS - 1);
        let meta = &STEPS[step];

        // On entering a stop, record live baselines so we recognise when the user tries the control.
        if !self.tour.step_initialized {
            self.tour.step_initialized = true;
            self.tour.baseline_advanced = self.ctx.settings.advanced_controls;
            self.tour.baseline_view = self.current();
            self.tour.baseline_filter = self.sidebar_state.filter.clone();
            self.tour.baseline_assistant = self.ctx.settings.assistant_open;
            // Mindbreaker's card is on Home while no model is open.
            if step == 4 && self.ctx.model.is_none() {
                self.go_home();
                self.tour.baseline_view = self.current();
            }
            // Step 3 (Workspace): show a live interactive view right away if the user is still on Home.
            if step == 3 && self.is_welcome() {
                let target_view = if self.ctx.model.is_some() { "Overview" } else { "Tutorial" };
                self.go(Target { view: target_view.into(), ..Default::default() });
                self.tour.baseline_view = self.current();
            }
        }

        // Detect live real interactions the user performed through the spotlight cutout!
        match step {
            0 if self.ctx.model.is_some() || self.ctx.opening.is_some() => self.tour.completed[0] = true,
            1 if self.ctx.settings.advanced_controls != self.tour.baseline_advanced => self.tour.completed[1] = true,
            2 if self.current() != self.tour.baseline_view || self.sidebar_state.filter != self.tour.baseline_filter => self.tour.completed[2] = true,
            3 if self.current() != self.tour.baseline_view => self.tour.completed[3] = true,
            4 if self.current() == "Mindbreaker" || (self.ctx.model.is_some() && self.tour.baseline_view != self.current()) => self.tour.completed[4] = true,
            5 if self.ctx.settings.assistant_open || self.ctx.settings.assistant_open != self.tour.baseline_assistant => self.tour.completed[5] = true,
            6 if self.current() == "Settings" => self.tour.completed[6] = true,
            _ => {}
        }
        let step_done = self.tour.completed[step];

        // Compute the live target spotlight rect and smoothly glide from the previous stop.
        let target_spot = self.resolve_tour_spotlight(meta.anchor, all, main);
        let k = if reduced || self.in_snapshot { 1.0 } else { ease(Ease::OutCubic, self.tour.transition) };
        let spot = match self.tour.prev_spot {
            Some(prev) if k < 0.999 => lerp_rect(prev, target_spot, k),
            _ => target_spot,
        };
        self.tour.cur_spot = Some(spot);
        self.tour.hole_rect = Some(target_spot);

        // ---- 1. 4-Strip Spotlight Cutout Scrim (leaves the real UI control 100% bright!) ----
        let scrim = Color::rgba(6, 9, 16, if t.dark { 0.60 } else { 0.42 });
        let top_h = (spot.y - all.y).max(0.0);
        let bot_h = (all.bottom() - spot.bottom()).max(0.0);
        let left_w = (spot.x - all.x).max(0.0);
        let right_w = (all.right() - spot.right()).max(0.0);
        if top_h > 0.0 {
            ui.canvas.fill_rect(Rect::new(all.x, all.y, all.w, top_h), scrim);
        }
        if bot_h > 0.0 {
            ui.canvas.fill_rect(Rect::new(all.x, spot.bottom(), all.w, bot_h), scrim);
        }
        if left_w > 0.0 {
            ui.canvas.fill_rect(Rect::new(all.x, spot.y, left_w, spot.h), scrim);
        }
        if right_w > 0.0 {
            ui.canvas.fill_rect(Rect::new(spot.right(), spot.y, right_w, spot.h), scrim);
        }

        // ---- 2. Crisp Animated Focus Ring Around the Real UI Target ----
        let glow_k = if reduced { 0.45 } else { pulse(self.tour.elapsed, 2.2) };
        let ring_col = if step_done { t.good } else { t.series };
        let halo_expand = 3.0 + glow_k * 3.5;
        let halo = Rect::new(
            spot.x - halo_expand,
            spot.y - halo_expand,
            spot.w + halo_expand * 2.0,
            spot.h + halo_expand * 2.0,
        );
        ui.canvas.stroke_round_rect(halo, 12.0, 2.5, ring_col.with_alpha(0.32 + 0.25 * (1.0 - glow_k)));
        ui.canvas.stroke_round_rect(spot, 10.0, 2.0, ring_col.with_alpha(0.95));

        // The tour's own pointer goes to the control and presses it, again and again, until it is tried.
        if !step_done && meta.anchor != Anchor::Workspace {
            let goal = (target_spot.x + target_spot.w * 0.5, target_spot.y + (target_spot.h * 0.5).min(60.0));
            let time = if reduced { 0.0 } else { self.tour.elapsed };
            let way = if reduced { 1.0 } else { ease(Ease::InOutCubic, (time / 0.9).min(1.0)) };
            let from = self.tour.prev_spot.map_or((all.x + all.w * 0.5, all.y + all.h * 0.6), |p| (p.x + p.w * 0.5, p.y + (p.h * 0.5).min(60.0)));
            let at = (lerp(from.0, goal.0, way), lerp(from.1, goal.1, way));
            let beat = ((time - 0.9).max(0.0) % 2.4) / 2.4;
            if time > 0.9 && beat < 0.35 {
                let k = beat / 0.35;
                ui.canvas.stroke_circle(goal.0, goal.1, 5.0 + 24.0 * k, 2.2, t.series.with_alpha(0.75 * (1.0 - k)));
            }
            super::guide::pointer(ui.canvas, at, if time > 0.9 && beat < 0.08 { 1.05 } else { 1.25 }, 1.0);
        }

        // ---- 3. Measure Dynamic Coachmark Card Height (airy typography, zero clipping) ----
        let card_w = (all.w - 24.0).clamp(248.0, 384.0);
        let pad_x = if card_w < 300.0 { 16.0 } else { 22.0 };
        let inner_w = (card_w - pad_x * 2.0).max(160.0);
        let title_str = tr(meta.title);
        let body_str = tr(meta.body);
        let title_size = if card_w < 300.0 { 15.5 } else { 17.0 };
        let body_size = if card_w < 300.0 { 13.0 } else { 13.5 };
        let title_lh = title_size * 1.35;
        let body_lh = body_size * 1.65; // Spacious, calm reading rhythm — never condensed.
        let title_lines = ui.text.wrap(&title_str, inner_w, title_size, Font::Bold, ui.canvas.scale);
        let body_lines = ui.text.wrap(&body_str, inner_w, body_size, Font::Regular, ui.canvas.scale);
        let title_h = (title_lines.len().max(1) as f32) * title_lh;
        let body_h = (body_lines.len().max(1) as f32) * body_lh;

        // Interactive action / live status strip height.
        let strip_h = match step {
            0 if !step_done => 40.0,
            3 => 40.0,
            _ => {
                let prompt = if step_done { lang::shortcuts(&tr(meta.done_prompt)) } else { tr(meta.try_prompt) };
                let p_lines = ui.text.wrap(&prompt, (inner_w - 38.0).max(100.0), 12.5, Font::Medium, ui.canvas.scale).len().max(1);
                (p_lines as f32 * 18.0 + 18.0).max(36.0)
            }
        };

        let header_h = 24.0;
        let footer_h = 34.0;
        let card_h = (18.0 + header_h + 14.0 + title_h + 10.0 + body_h + 16.0 + strip_h + 18.0 + 1.0 + 12.0 + footer_h + 16.0)
            .min((all.h - 20.0).max(180.0));

        // ---- 4. Smart Anchor Positioning (always points right at the spotlight, never clips) ----
        let (card, placement) = place_coachmark(meta.anchor, spot, all, main, card_w, card_h, ui.state.rtl, self.ctx.settings.assistant_open);
        self.tour.popover_rect = Some(card);

        // ---- 5. Keyboard Shortcuts & Outside-Dim-Area Click Dismissal ----
        let prev_blk = ui.blocked;
        ui.blocked = None;
        let mut close_now = false;
        let mut load_demo = false;
        let mut switch_view: Option<&'static str> = None;

        // Never hijack typing keys while the user is actively typing in a spotlighted text box (e.g. Filter views).
        let typing = ui.state.focus.is_some();
        if handle_escape && ui.input.key(Key::Escape) {
            close_now = true;
        } else if !typing {
            let rtl = ui.state.rtl;
            let go_next = ui.input.key(if rtl { Key::Left } else { Key::Right });
            let go_prev = ui.input.key(if rtl { Key::Right } else { Key::Left });
            if go_next {
                if !self.tour.next() {
                    close_now = true;
                }
            } else if go_prev {
                self.tour.prev();
            } else if ui.input.key(Key::Enter) && !just_opened && !self.tour.next() {
                close_now = true;
            }
            for ch in ui.input.text.chars() {
                if let Some(d) = ch.to_digit(10) {
                    let idx = d as usize;
                    if (1..=CHAPTERS).contains(&idx) {
                        self.tour.go_step(idx - 1);
                    }
                }
            }
        }
        // Clicking the dimmed backdrop (outside both the floating card AND the bright spotlight hole) closes cleanly.
        let (mx, my) = ui.input.mouse;
        if !just_opened && ui.input.pressed && !card.contains(mx, my) && !spot.contains(mx, my) {
            close_now = true;
        }

        // ---- 6. Card Surface, Drop Shadow & Directional Pointer Beak ----
        let card_bg = if t.dark { Color::hex(0x161b24) } else { t.page };
        let card_border = if t.dark { Color::rgba(255, 255, 255, 0.14) } else { t.border };
        // Soft layered elevation shadow.
        ui.canvas.fill_round_rect(Rect::new(card.x - 1.0, card.y + 8.0, card.w + 2.0, card.h + 4.0), 16.0, Color::rgba(0, 0, 0, if t.dark { 0.45 } else { 0.16 }));
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 3.0, card.w, card.h + 2.0), 14.0, Color::rgba(0, 0, 0, if t.dark { 0.30 } else { 0.08 }));
        ui.canvas.fill_round_rect(card, 14.0, card_bg);
        ui.canvas.stroke_round_rect(card, 14.0, 1.0, card_border);
        draw_pointer_beak(ui.canvas, card, spot, placement, card_bg, card_border);

        // ---- 7. Card Contents ----
        let mut y = card.y + 18.0;
        let row_r = Rect::new(card.x + pad_x, y, inner_w, header_h);

        // Location pill ("Top bar", "Sidebar", "Workspace", "Settings") + step counter ("1 / 6").
        let loc_txt = tr(meta.location);
        let loc_w = ui.text_width(&loc_txt, 11.5, Font::Bold) + 20.0;
        let loc_r = ui.at(row_r, 0.0, loc_w.min(inner_w * 0.55), row_r.y + 1.0, 22.0);
        ui.canvas.fill_round_rect(loc_r, 11.0, t.series.with_alpha(if t.dark { 0.20 } else { 0.12 }));
        ui.label_center(loc_r, &loc_txt, 11.5, Font::Bold, t.series_strong);

        let count_txt = trf("{} of {}", &[&(step + 1).to_string(), &CHAPTERS.to_string()]);
        let count_w = ui.text_width(&count_txt, 12.0, Font::Medium) + 8.0;
        let count_r = ui.at(row_r, loc_r.w + 8.0, count_w.min((inner_w - loc_r.w - 36.0).max(30.0)), row_r.y, header_h);
        ui.label(count_r, &count_txt, 12.0, Font::Medium, t.muted);

        // Clean vector close × button on trailing edge.
        let close_r = ui.at(row_r, row_r.w - 24.0, 24.0, row_r.y, 24.0);
        let close_hov = ui.hover(close_r);
        if close_hov {
            ui.canvas.fill_round_rect(close_r, 6.0, t.wash);
            ui.set_cursor(Cursor::Hand);
        }
        let ccx = close_r.x + close_r.w * 0.5;
        let ccy = close_r.y + close_r.h * 0.5;
        let ccol = if close_hov { t.ink } else { t.muted };
        ui.canvas.line(ccx - 4.2, ccy - 4.2, ccx + 4.2, ccy + 4.2, 1.5, ccol);
        ui.canvas.line(ccx + 4.2, ccy - 4.2, ccx - 4.2, ccy + 4.2, 1.5, ccol);
        let close_tip = tr("Close tour (Esc)");
        ui.tooltip(close_r, close_tip.clone());
        if ui.clicked(close_r) | ui.a11y_control(Role::Button, close_r, &close_tip, false) {
            close_now = true;
        }
        y += header_h + 14.0;

        // Title — crisp & roomy.
        for (i, line) in title_lines.iter().enumerate() {
            let lr = Rect::new(card.x + pad_x, y + i as f32 * title_lh, inner_w, title_lh);
            ui.label(lr, line, title_size, Font::Bold, t.ink);
        }
        y += title_h + 10.0;

        // Body — calm, human, spacious 1.65× line height.
        for (i, line) in body_lines.iter().enumerate() {
            let lr = Rect::new(card.x + pad_x, y + i as f32 * body_lh, inner_w, body_lh);
            ui.label(lr, line, body_size, Font::Regular, t.ink2);
        }
        y += body_h + 16.0;

        // Interactive live action / status strip.
        let strip_r = Rect::new(card.x + pad_x, y, inner_w, strip_h);
        match step {
            0 if !step_done => {
                // One-click instant Demo AI right inside Step 1 so beginners never hit a blank wall.
                let btn_lbl = tr("Try Demo Model (Instant)");
                if ui.button(strip_r, &btn_lbl, ButtonKind::Normal) {
                    load_demo = true;
                }
            }
            3 => {
                // Live view-switcher chips so the user literally tours real views right behind the card!
                let picks: [&'static str; 3] = if self.ctx.model.is_some() {
                    ["Overview", "Live", "Chat"]
                } else {
                    ["Tutorial", "Algorithms", "Hardware"]
                };
                let cur_view = self.current();
                let gap = 8.0;
                let pill_w = ((strip_r.w - gap * 2.0) / 3.0).max(52.0);
                for (i, &vname) in picks.iter().enumerate() {
                    let pr = ui.at(strip_r, i as f32 * (pill_w + gap), pill_w, strip_r.y + 4.0, 32.0);
                    let active = cur_view == vname;
                    let hov = ui.hover(pr);
                    let bg = if active {
                        t.series.with_alpha(if t.dark { 0.26 } else { 0.14 })
                    } else if hov {
                        t.wash
                    } else {
                        t.surface
                    };
                    let bd = if active { t.series } else { t.border };
                    ui.canvas.fill_round_rect(pr, 8.0, bg);
                    ui.canvas.stroke_round_rect(pr, 8.0, if active { 1.3 } else { 1.0 }, bd);
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    let lbl = tr(vname);
                    ui.label_center(pr, &lbl, 12.0, if active { Font::Bold } else { Font::Medium }, if active { t.series_strong } else { t.ink });
                    if ui.clicked(pr) | ui.a11y_control(Role::Tab, pr, &lbl, active) {
                        switch_view = Some(vname);
                    }
                }
            }
            _ => {
                // Calm live feedback pill: subtle pulsing blue prompt -> crisp green checkmark when tried!
                let pill_col = if step_done { t.good } else { t.series };
                let bg_alpha = if step_done {
                    if t.dark { 0.20 } else { 0.11 }
                } else if t.dark {
                    0.14
                } else {
                    0.07
                };
                ui.canvas.fill_round_rect(strip_r, 9.0, pill_col.with_alpha(bg_alpha));
                ui.canvas.stroke_round_rect(strip_r, 9.0, 1.0, pill_col.with_alpha(if step_done { 0.45 } else { 0.24 }));
                let icon_box = ui.at(strip_r, 12.0, 14.0, strip_r.y + (strip_r.h - 14.0) * 0.5, 14.0);
                let icx = icon_box.x + 7.0;
                let icy = icon_box.y + 7.0;
                if step_done {
                    // Pure-vector checkmark (works on every Linux/Windows/macOS font setup).
                    ui.canvas.line(icx - 4.0, icy + 0.5, icx - 1.0, icy + 3.5, 1.8, t.good);
                    ui.canvas.line(icx - 1.0, icy + 3.5, icx + 4.5, icy - 3.0, 1.8, t.good);
                } else {
                    let r_dot = 3.2 + if reduced { 0.0 } else { glow_k * 1.1 };
                    ui.canvas.fill_circle(icx, icy, r_dot + 2.5, t.series.with_alpha(0.22));
                    ui.canvas.fill_circle(icx, icy, r_dot, t.series);
                }
                let prompt = if step_done {
                    lang::shortcuts(&tr(meta.done_prompt))
                } else {
                    tr(meta.try_prompt)
                };
                let text_r = ui.at(strip_r, 32.0, (strip_r.w - 42.0).max(60.0), strip_r.y + 9.0, (strip_r.h - 16.0).max(18.0));
                let p_lines = ui.text.wrap(&prompt, text_r.w, 12.5, Font::Medium, ui.canvas.scale);
                for (i, line) in p_lines.iter().enumerate() {
                    ui.label(
                        Rect::new(text_r.x, text_r.y + i as f32 * 18.0, text_r.w, 18.0),
                        line,
                        12.5,
                        Font::Medium,
                        if step_done { t.good } else { t.series_strong },
                    );
                }
            }
        }
        y += strip_h + 18.0;

        // Hairline divider + Footer controls (Skip/Back · 6 progress dots · Next/Finish).
        ui.canvas.fill_rect(Rect::new(card.x + pad_x, y, inner_w, 1.0), t.border.with_alpha(0.75));
        y += 13.0;
        let nav = Rect::new(card.x + pad_x, y, inner_w, footer_h);
        let (prev_arrow, next_arrow) = if ui.state.rtl { ("→", "←") } else { ("←", "→") };
        let prev_lbl = if step > 0 { format!("{prev_arrow} {}", tr("Back")) } else { tr("Skip tour") };
        let prev_w = ui.button_width(&prev_lbl).clamp(72.0, 118.0);
        let prev_r = ui.at(nav, 0.0, prev_w, nav.y + 1.0, 32.0);
        if ui.button(prev_r, &prev_lbl, ButtonKind::Ghost) {
            if step > 0 {
                self.tour.prev();
            } else {
                close_now = true;
            }
        }

        let is_last = step + 1 >= CHAPTERS;
        let next_lbl = if is_last { tr("Finish tour") } else { format!("{} {next_arrow}", tr("Next")) };
        let next_w = ui.button_width(&next_lbl).clamp(84.0, 132.0);
        let next_r = ui.at(nav, nav.w - next_w, next_w, nav.y + 1.0, 32.0);
        if ui.button(next_r, &next_lbl, ButtonKind::Primary) {
            if is_last {
                close_now = true;
            } else {
                self.tour.next();
            }
        }

        // Center clickable progress dots (active expands into a smooth pill).
        let dots_area_x = prev_w + 6.0;
        let dots_area_w = (nav.w - prev_w - next_w - 12.0).max(0.0);
        if dots_area_w >= 68.0 {
            let mut total_w = 0.0f32;
            for i in 0..CHAPTERS {
                total_w += if i == step { 18.0 } else { 7.0 };
                if i + 1 < CHAPTERS {
                    total_w += 6.0;
                }
            }
            let mut dx = dots_area_x + (dots_area_w - total_w) * 0.5;
            let cy = nav.y + 17.0;
            for i in 0..CHAPTERS {
                let active = i == step;
                let done = self.tour.completed[i];
                let dw = if active { 18.0 } else { 7.0 };
                let hit = ui.at(nav, dx - 2.0, dw + 4.0, nav.y + 4.0, 26.0);
                let pill = ui.at(nav, dx, dw, cy - 3.5, 7.0);
                let hov = ui.hover(hit);
                let col = if active {
                    t.series
                } else if done {
                    t.good.with_alpha(0.75)
                } else if hov {
                    t.ink2
                } else {
                    t.muted.with_alpha(0.38)
                };
                ui.canvas.fill_round_rect(pill, 3.5, col);
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                let tip = trf("{}. {}", &[&(i + 1).to_string(), &tr(STEPS[i].title)]);
                ui.tooltip(hit, tip.clone());
                if ui.clicked(hit) | ui.a11y_control(Role::Tab, hit, &tip, active) {
                    self.tour.go_step(i);
                }
                dx += dw + 6.0;
            }
        }

        ui.blocked = prev_blk;

        if load_demo {
            self.open_demo_model();
            self.tour.completed[0] = true;
        }
        if let Some(view) = switch_view {
            self.go(Target { view: view.into(), ..Default::default() });
            self.tour.completed[3] = true;
        }
        if close_now {
            self.tour.close();
            if !self.ctx.settings.tour_seen {
                self.ctx.settings.tour_seen = true;
                // The tour has just shown the Home page.
                if !self.ctx.settings.guides_seen.iter().any(|g| g == "Home") {
                    self.ctx.settings.guides_seen.push("Home".into());
                }
                self.ctx.settings.save();
                self.saved = self.ctx.settings.clone();
            }
            ui.state.focus = None;
        }
    }
}

/// Place the floating coachmark popover beside/below/above the spotlighted landmark without
/// ever overlapping the target or clipping outside the window (LTR, RTL, and compact panes).
fn place_coachmark(
    anchor: Anchor,
    spot: Rect,
    all: Rect,
    main: Rect,
    card_w: f32,
    card_h: f32,
    rtl: bool,
    assistant_open: bool,
) -> (Rect, Placement) {
    let margin = 14.0;
    let gap = 16.0;
    let min_x = all.x + margin;
    let max_x = (all.right() - margin - card_w).max(min_x);
    let min_y = all.y + margin;
    let max_y = (all.bottom() - margin - card_h).max(min_y);

    if anchor == Anchor::Workspace {
        // Float calmly in the bottom-trailing corner of the bright workspace so the live view stays open.
        let x = if rtl {
            (main.x + 20.0).clamp(min_x, max_x)
        } else {
            (main.right() - card_w - 20.0).clamp(min_x, max_x)
        };
        let y = (main.bottom() - card_h - 20.0).clamp(min_y, max_y);
        return (Rect::new(x, y, card_w, card_h), Placement::InsideCorner);
    }

    let order: [Placement; 4] = match anchor {
        Anchor::TopbarOpen | Anchor::TopbarMode | Anchor::TopbarAsk => [Placement::Below, Placement::Above, Placement::Left, Placement::Right],
        Anchor::SidebarNav | Anchor::SidebarSettings | Anchor::Mindbreaker => {
            if rtl {
                [Placement::Left, Placement::Below, Placement::Above, Placement::Right]
            } else {
                [Placement::Right, Placement::Below, Placement::Above, Placement::Left]
            }
        }
        Anchor::Workspace => [Placement::InsideCorner; 4],
    };

    for &pl in &order {
        let candidate = match pl {
            Placement::Below => {
                let y = spot.bottom() + gap;
                if y + card_h > all.bottom() - margin {
                    continue;
                }
                // If Ask AI is open during Step 5, nudge the card toward the main canvas so it doesn't cover the live drawer.
                let desired_x = if anchor == Anchor::TopbarAsk && assistant_open {
                    if rtl { spot.right() + 18.0 } else { spot.x - card_w - 18.0 }
                } else {
                    spot.x + spot.w * 0.5 - card_w * 0.5
                };
                Rect::new(desired_x.clamp(min_x, max_x), y, card_w, card_h)
            }
            Placement::Above => {
                let y = spot.y - gap - card_h;
                if y < all.y + margin {
                    continue;
                }
                let x = (spot.x + spot.w * 0.5 - card_w * 0.5).clamp(min_x, max_x);
                Rect::new(x, y, card_w, card_h)
            }
            Placement::Right => {
                let x = spot.right() + gap;
                if x + card_w > all.right() - margin {
                    continue;
                }
                let y = (spot.y + spot.h * 0.5 - card_h * 0.5).clamp(min_y, max_y);
                Rect::new(x, y, card_w, card_h)
            }
            Placement::Left => {
                let x = spot.x - gap - card_w;
                if x < all.x + margin {
                    continue;
                }
                let y = (spot.y + spot.h * 0.5 - card_h * 0.5).clamp(min_y, max_y);
                Rect::new(x, y, card_w, card_h)
            }
            Placement::InsideCorner => Rect::new((all.x + (all.w - card_w) * 0.5).clamp(min_x, max_x), (all.y + (all.h - card_h) * 0.5).clamp(min_y, max_y), card_w, card_h),
        };
        return (candidate, pl);
    }

    // Compact / tiny tiling window fallback: center cleanly inside the window.
    let cx = (all.x + (all.w - card_w) * 0.5).clamp(min_x, max_x);
    let cy = (all.y + (all.h - card_h) * 0.5).clamp(min_y, max_y);
    (Rect::new(cx, cy, card_w, card_h), Placement::InsideCorner)
}

/// Draw a crisp pure-vector triangular pointer beak connecting `card` directly to `spot`.
pub(super) fn draw_pointer_beak(c: &mut Canvas, card: Rect, spot: Rect, pl: Placement, fill: Color, border: Color) {
    let s = 8.0f32;
    let margin = 24.0f32;
    match pl {
        Placement::Below => {
            if card.w < margin * 2.0 + s * 2.0 {
                return;
            }
            let ax = (spot.x + spot.w * 0.5).clamp(card.x + margin, card.right() - margin);
            let y = card.y;
            c.fill_triangle([(ax - s, y + 1.0), (ax + s, y + 1.0), (ax, y - s)], fill);
            c.line(ax - s, y, ax, y - s, 1.1, border);
            c.line(ax, y - s, ax + s, y, 1.1, border);
        }
        Placement::Above => {
            if card.w < margin * 2.0 + s * 2.0 {
                return;
            }
            let ax = (spot.x + spot.w * 0.5).clamp(card.x + margin, card.right() - margin);
            let y = card.bottom();
            c.fill_triangle([(ax - s, y - 1.0), (ax + s, y - 1.0), (ax, y + s)], fill);
            c.line(ax - s, y, ax, y + s, 1.1, border);
            c.line(ax, y + s, ax + s, y, 1.1, border);
        }
        Placement::Right => {
            if card.h < margin * 2.0 + s * 2.0 {
                return;
            }
            let ay = (spot.y + spot.h * 0.5).clamp(card.y + margin, card.bottom() - margin);
            let x = card.x;
            c.fill_triangle([(x + 1.0, ay - s), (x + 1.0, ay + s), (x - s, ay)], fill);
            c.line(x, ay - s, x - s, ay, 1.1, border);
            c.line(x - s, ay, x, ay + s, 1.1, border);
        }
        Placement::Left => {
            if card.h < margin * 2.0 + s * 2.0 {
                return;
            }
            let ay = (spot.y + spot.h * 0.5).clamp(card.y + margin, card.bottom() - margin);
            let x = card.right();
            c.fill_triangle([(x - 1.0, ay - s), (x - 1.0, ay + s), (x + s, ay)], fill);
            c.line(x, ay - s, x + s, ay, 1.1, border);
            c.line(x + s, ay, x, ay + s, 1.1, border);
        }
        Placement::InsideCorner => {}
    }
}

fn lerp_rect(a: Rect, b: Rect, k: f32) -> Rect {
    Rect::new(lerp(a.x, b.x, k), lerp(a.y, b.y, k), lerp(a.w, b.w, k), lerp(a.h, b.h, k))
}

fn clamp_rect(r: Rect, bounds: Rect) -> Rect {
    let x0 = r.x.max(bounds.x);
    let y0 = r.y.max(bounds.y);
    let x1 = r.right().min(bounds.right()).max(x0);
    let y1 = r.bottom().min(bounds.bottom()).max(y0);
    Rect::new(x0, y0, x1 - x0, y1 - y0)
}

/// Unit tests that need `MODELDIVE_FIRST_RUN` set (or unset) hold this while they run: the
/// environment is one for the whole test process, and tests run in parallel. The old value comes
/// back on drop.
#[cfg(test)]
pub(crate) struct FirstRunEnv {
    before: Option<String>,
    _alone: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
pub(crate) fn first_run_env(value: Option<&str>) -> FirstRunEnv {
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let before = std::env::var("MODELDIVE_FIRST_RUN").ok();
    set_first_run(value);
    FirstRunEnv { before, _alone }
}

#[cfg(test)]
fn set_first_run(value: Option<&str>) {
    match value {
        Some(v) => std::env::set_var("MODELDIVE_FIRST_RUN", v),
        None => std::env::remove_var("MODELDIVE_FIRST_RUN"),
    }
}

#[cfg(test)]
impl Drop for FirstRunEnv {
    fn drop(&mut self) {
        set_first_run(self.before.as_deref());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::{Canvas, Input, Text, Theme, UiState};

    #[test]
    fn tour_steps_navigate_and_bound_cleanly() {
        let mut t = Tour::default();
        assert!(!t.open);
        t.show(0);
        assert!(t.open);
        assert_eq!(t.step, 0);
        for expected in 1..CHAPTERS {
            assert!(t.next());
            assert_eq!(t.step, expected);
        }
        assert!(!t.next());
        assert_eq!(t.step, CHAPTERS - 1);
        assert!(t.prev());
        assert_eq!(t.step, CHAPTERS - 2);
        t.go_step(99);
        assert_eq!(t.step, CHAPTERS - 1);
        t.close();
        assert!(!t.open);
        assert!(t.interactive_hole().is_none());
    }

    #[test]
    fn tour_renders_all_stops_in_light_dark_compact_and_rtl() {
        let _env = first_run_env(Some("0"));
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        for (dark, w, h) in [(false, 1280usize, 820usize), (true, 1280, 820), (true, 680, 500)] {
            for step in 0..CHAPTERS {
                studio.open_tour(step);
                let mut canvas = Canvas::new(w, h, 1.0);
                let mut text = Text::new();
                let mut state = UiState::default();
                let theme = if dark { Theme::dark() } else { Theme::light() };
                let input = Input { time: 2.0 + step as f64, ..Default::default() };
                let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
                modeldive_ui::App::frame(&mut studio, &mut ui);
                ui.finish();
                assert!(studio.tour.open, "step {step} stayed open");
                assert!(studio.tour.card_rect().is_some(), "step {step} placed its coachmark card");
                assert!(studio.tour.cur_spot.is_some(), "step {step} spotlighted a real UI landmark");
            }
        }
        // RTL rendering check (use UiState::rtl directly on tour_frame instead of mutating
        // process-global crate::lang::set so parallel unit tests never observe a transient locale).
        studio.open_tour(2);
        let mut canvas = Canvas::new(1280, 820, 1.0);
        let mut text = Text::new();
        let mut state = UiState { rtl: true, ..Default::default() };
        let theme = Theme::dark();
        let input = Input { time: 2.0, ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
        let all = Rect::new(0.0, 0.0, 1280.0, 820.0);
        let main = Rect::new(0.0, 44.0, 1072.0, 752.0);
        studio.tour_frame(&mut ui, all, main, true);
        ui.finish();
        assert!(studio.tour.open);
        assert!(studio.tour.card_rect().is_some());
        assert!(studio.tour.cur_spot.is_some());
    }

    #[test]
    fn spotlight_cutout_allows_real_live_interaction_with_topbar_mode_switch() {
        let _env = first_run_env(Some("0"));
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        studio.set_advanced_layout(false);
        let mut state = UiState::default();

        // Open tour on Step 1 (Simple | Advanced spotlight) and render one frame to capture real rect.
        studio.open_tour(1);
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[Input { time: 1.0, ..Default::default() }], &mut state);
        let mode_r = super::super::topbar::mode_rect().expect("Topbar Simple | Advanced switch rect must be recorded");
        assert!(studio.tour.interactive_hole().is_some(), "Spotlight cutout hole must be active");
        assert!(!studio.tour.is_step_done(1));

        // Click the right half ("Advanced") directly through the bright spotlight cutout!
        let adv_x = mode_r.x + mode_r.w * 0.78;
        let adv_y = mode_r.y + mode_r.h * 0.5;
        let press = Input { mouse: (adv_x, adv_y), pressed: true, down: true, time: 1.5, ..Default::default() };
        let release = Input { mouse: (adv_x, adv_y), released: true, down: false, time: 1.55, ..Default::default() };
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[press, release], &mut state);

        assert!(studio.tour.open, "Clicking inside the spotlight cutout must NOT dismiss the tour");
        assert!(studio.ctx.settings.is_advanced(), "Clicking the real spotlighted switch must flip Simple -> Advanced live!");
        assert!(studio.tour.is_step_done(1), "Tour must detect the live interaction and mark Step 2 complete");
    }

    #[test]
    fn first_run_desktop_launch_chains_intro_then_tour_once_for_existing_onboarded_user() {
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        studio.ctx.settings.onboarding_done = true;
        studio.ctx.settings.tour_seen = false;
        assert!(!studio.intro.active, "Studio::new must never auto-play intro");
        assert!(!studio.tour.open, "Studio::new must never auto-open tour");

        let _env = first_run_env(None);
        studio.prepare_desktop_launch();
        assert!(studio.intro.active, "Desktop launch plays intro");
        assert!(!studio.tour.open, "Tour waits until intro finishes");

        let mut canvas = Canvas::new(1280, 820, 1.0);
        let mut text = Text::new();
        let mut state = UiState::default();
        let theme = Theme::dark();

        for t in [0.0, 5.0] {
            let input = Input { time: t, ..Default::default() };
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
            modeldive_ui::App::frame(&mut studio, &mut ui);
            ui.finish();
        }

        assert!(!studio.intro.active, "Intro finished cleanly");
        assert!(studio.tour.open, "Interactive tour opened automatically right after intro");
        assert_eq!(studio.tour.step, 0);
        assert!(state.modal_active, "modal_active must remain true while Tour is open (Wayland CSD protection)");

        let esc = Input { keys: vec![Key::Escape], time: 5.5, ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &esc, state: &mut state, blocked: None };
        modeldive_ui::App::frame(&mut studio, &mut ui);
        ui.finish();
        assert!(!studio.tour.open);
        assert!(studio.ctx.settings.tour_seen, "Marked seen once closed/completed");

        studio.prepare_desktop_launch();
        for t in [6.0, 11.0] {
            let input = Input { time: t, ..Default::default() };
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
            modeldive_ui::App::frame(&mut studio, &mut ui);
            ui.finish();
        }
        assert!(!studio.tour.open, "Tour stays closed on subsequent launches");
    }

    #[test]
    fn clicking_topbar_tour_button_opens_and_stays_open_across_os() {
        let _env = first_run_env(Some("0"));
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        let mut state = UiState::default();

        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
        let tour_btn = state
            .a11y_tree
            .iter()
            .find(|n| n.label == "Take the interactive app tour")
            .expect("Topbar Tour button must exist")
            .rect;

        let cx = tour_btn.x + tour_btn.w * 0.5;
        let cy = tour_btn.y + tour_btn.h * 0.5;
        let press = Input { mouse: (cx, cy), pressed: true, down: true, time: 1.0, ..Default::default() };
        let release = Input { mouse: (cx, cy), released: true, down: false, time: 1.05, ..Default::default() };
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[press, release], &mut state);
        assert!(studio.tour.open, "Clicking Topbar Tour must open and STAY open (never same-frame self-dismiss)");
        assert!(state.modal_active, "modal_active must be true while Tour is open so Wayland CSD never steals clicks");

        // Clicking on the dimmed area outside both the card AND the spotlight closes the tour cleanly.
        let outside = Input { mouse: (10.0, 10.0), pressed: true, down: true, time: 1.5, ..Default::default() };
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[outside], &mut state);
        assert!(!studio.tour.open, "Clicking dimmed scrim outside spotlight and card dismisses Tour");
    }

    #[test]
    fn tour_handles_linux_tiling_wm_tiny_panes_fractional_dpi_and_reduced_motion() {
        let _env = first_run_env(Some("0"));
        let mut studio = Studio::new(None);
        studio.in_snapshot = false;
        let mut state = UiState { reduced_motion: true, ..Default::default() };
        for (w, h, scale) in [(320.0, 260.0, 1.0), (680.0, 500.0, 1.25), (1024.0, 700.0, 1.5)] {
            for step in 0..CHAPTERS {
                studio.open_tour(step);
                let input = Input { time: 2.0 + step as f64 * 0.5, ..Default::default() };
                let _ = modeldive_ui::render_offscreen_with(&mut studio, w, h, scale, true, &[input], &mut state);
                assert!(studio.tour.open);
                assert!((studio.tour.transition - 1.0).abs() < 1e-4, "reduced_motion must settle transitions immediately");
                let e0 = studio.tour.elapsed;
                let input2 = Input { time: 2.5 + step as f64 * 0.5, ..Default::default() };
                let _ = modeldive_ui::render_offscreen_with(&mut studio, w, h, scale, true, &[input2], &mut state);
                assert!((studio.tour.elapsed - e0).abs() < 1e-4, "reduced_motion must freeze Tour beat clock");
                if crate::jobs::active().is_empty() {
                    assert!(!state.animating, "reduced_motion must freeze passive Tour animations");
                }
            }
        }
    }

    #[test]
    fn first_run_onboarding_starts_after_intro_and_tunes_workspace() {
        use crate::settings::{Experience, UserGoal};
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        studio.ctx.settings.onboarding_done = false;
        studio.ctx.settings.film_seen = true;
        studio.ctx.settings.tour_seen = false;
        assert!(!studio.onboarding.open, "Studio::new must never auto-open onboarding");

        let _env = first_run_env(None);
        studio.prepare_desktop_launch();
        assert!(studio.intro.active);
        assert!(!studio.onboarding.open);

        let mut state = UiState::default();
        let _ = modeldive_ui::render_offscreen_with(
            &mut studio,
            1280.0,
            820.0,
            1.0,
            false,
            &[Input { time: 0.0, ..Default::default() }, Input { time: 5.0, ..Default::default() }],
            &mut state,
        );
        assert!(!studio.intro.active);
        assert!(studio.onboarding.open, "Brand-new user lands in Personalised Onboarding right after intro");
        assert!(state.modal_active, "modal_active must be true while Onboarding is open");

        studio.onboarding.set_experience(Experience::Beginner);
        assert!(!studio.onboarding.advanced, "Beginner defaults to Simple layout");
        studio.onboarding.go_step(crate::shell::onboarding::STEP_MODULES);
        studio.onboarding.apply_goal_preset(UserGoal::LearnAi);
        studio.onboarding.go_step(crate::shell::onboarding::STEP_STYLE);
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[Input { time: 5.5, ..Default::default() }], &mut state);
        assert!(studio.onboarding.open);
        studio.onboarding.go_step(crate::shell::onboarding::STEPS - 1);
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[Input { time: 5.8, ..Default::default() }], &mut state);
        assert!(studio.onboarding.open);

        let _ = modeldive_ui::render_offscreen_with(
            &mut studio,
            1280.0,
            820.0,
            1.0,
            false,
            &[Input { keys: vec![Key::Enter], time: 6.0, ..Default::default() }],
            &mut state,
        );
        assert!(!studio.onboarding.open);
        assert!(studio.ctx.settings.onboarding_done);
        assert!(studio.ctx.settings.is_simple());
        assert_eq!(studio.ctx.settings.experience, Experience::Beginner);
        assert_eq!(studio.ctx.settings.goal, UserGoal::LearnAi);
        assert_eq!(studio.ctx.settings.live_pace, 3, "Beginner gets calm 4 tok/s pace");
        assert!(studio.ctx.settings.learning_hints);
    }
}
