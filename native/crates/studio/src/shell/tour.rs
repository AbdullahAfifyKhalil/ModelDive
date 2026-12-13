//! Interactive App Tour with real-time motion graphics explaining ModelDive's features.
//!
//! Pure zero-dependency vector & 3-D motion graphics built on `modeldive_ui::motion` and
//! `Canvas`. Supports keyboard navigation (←/→, Space, 1–8, Enter, Escape), interactive
//! hands-on widgets inside each motion scene, live spotlights on shell controls, RTL mirroring,
//! and responsive scaling from 680×500 upward.

use std::f32::consts::{PI, TAU};

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::motion::{self, ease, hash01, lerp, looped, phase, pulse, wave, Ease, Path};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Key, Ui};

use crate::lang::{mark, tr, trf};
use crate::workspace::Target;
use crate::Studio;

/// Total number of tour chapters.
pub const CHAPTERS: usize = 8;

/// Visual motion beat loop cycle duration (seconds).
const BEAT_LOOP_SECS: f32 = 9.0;

thread_local! {
    static OPEN_REQUESTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TOUR_ICON: std::cell::RefCell<Option<(Vec<u32>, usize)>> = const { std::cell::RefCell::new(None) };
}

/// Ask the shell to open the interactive app tour on this frame (callable from any view).
pub fn request_open() {
    OPEN_REQUESTED.with(|c| c.set(true));
}

/// Consume a pending open request from a view (called once per frame by the shell).
pub fn take_open() -> bool {
    OPEN_REQUESTED.with(|c| c.replace(false))
}

/// Optional hand-off action when the user clicks a chapter's "Try it" button.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Hub,
    Go(&'static str),
    AskAi,
}

/// Which shell control a chapter highlights with an animated spotlight ring behind the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Spotlight {
    None,
    TopbarOpen,
    TopbarAsk,
}

struct ChapterMeta {
    tag: &'static str,
    title: &'static str,
    body: &'static str,
    chips: [&'static str; 3],
    hint: &'static str,
    try_label: Option<&'static str>,
    spotlight: Spotlight,
}

const META: [ChapterMeta; CHAPTERS] = [
    ChapterMeta {
        tag: mark("Studio Overview"),
        title: mark("Welcome to ModelDive"),
        body: mark("A native, zero-dependency studio for inspecting, running, visualising and training AI models locally or directly from Hugging Face — across 36 formats and 2,029 architectures."),
        chips: [mark("Zero-dependency Rust"), mark("36 formats · 2,029 archs"), mark("92 live views")],
        hint: mark("Hover orbiting nodes"),
        try_label: None,
        spotlight: Spotlight::None,
    },
    ChapterMeta {
        tag: mark("Zero-Copy Loading"),
        title: mark("Open locally or stream from Hugging Face"),
        body: mark("ModelDive memory-maps local files and fetches remote weights by byte range, so even massive models open in milliseconds without filling your RAM."),
        chips: [mark("Instant mmap"), mark("Hugging Face streaming"), mark("Kaggle integration")],
        hint: mark("Click a source"),
        try_label: Some(mark("Browse Hugging Face")),
        spotlight: Spotlight::TopbarOpen,
    },
    ChapterMeta {
        tag: mark("Live Everywhere"),
        title: mark("Watch every token think in real time"),
        body: mark("Run text, vision, audio and multimodal models with a built-in inference engine — inspect live token probabilities, attention arcs, entropy and KV-cache flow at every step."),
        chips: [mark("Built-in engine"), mark("Live token probabilities"), mark("Record & replay")],
        hint: mark("Drag temperature"),
        try_label: Some(mark("Open Live")),
        spotlight: Spotlight::None,
    },
    ChapterMeta {
        tag: mark("Deep Interpretability"),
        title: mark("Look inside every layer and equation"),
        body: mark("Trace residual streams, attention heads, logit lens predictions, activation patching, SAE features and MoE expert routing alongside live interactive LaTeX equations."),
        chips: [mark("Attention & Logit Lens"), mark("SAE & activation patching"), mark("Live LaTeX math")],
        hint: mark("Click any layer"),
        try_label: Some(mark("Open Architecture Map")),
        spotlight: Spotlight::None,
    },
    ChapterMeta {
        tag: mark("3-D & Spatial"),
        title: mark("Walk inside your model in 3-D and VR"),
        body: mark("Fly through a real-time 3-D neural architecture, slice weight tensors like a medical MRI scan, and stream the scene directly to a WebXR VR headset."),
        chips: [mark("Walk-inside 3-D world"), mark("Weight tensor MRI"), mark("WebXR VR headsets")],
        hint: mark("Drag to orbit 3-D"),
        try_label: Some(mark("Open 3-D World")),
        spotlight: Spotlight::None,
    },
    ChapterMeta {
        tag: mark("Algorithms & Science"),
        title: mark("1,041 algorithms, AlphaFold DB & CellGemma"),
        body: mark("Explore 1,041 interactive animated algorithms with live code, fold and inspect 3-D AlphaFold protein structures, and run single-cell perturbation models in Bio."),
        chips: [mark("1,041 interactive algos"), mark("AlphaFold 3-D viewer"), mark("Live CellGemma")],
        hint: mark("Switch lab mode"),
        try_label: Some(mark("Open Algorithms")),
        spotlight: Spotlight::None,
    },
    ChapterMeta {
        tag: mark("Build & Optimise"),
        title: mark("Train, fine-tune, quantise & merge locally"),
        body: mark("Design neural architectures visually, train LoRA adapters with live loss telemetry, quantise models down to 2-bit precision, and merge weights on your own hardware."),
        chips: [mark("Visual model designer"), mark("LoRA & fine-tuning"), mark("GGUF & 2-bit quantise")],
        hint: mark("Pick a precision"),
        try_label: Some(mark("Open Design")),
        spotlight: Spotlight::None,
    },
    ChapterMeta {
        tag: mark("Connected Studio"),
        title: mark("Ask AI, OpenAI API, MCP & 25 languages"),
        body: mark("Chat with an AI assistant that sees your current view, expose any open model via a local OpenAI-compatible API and MCP server, and work in 25 languages with native RTL."),
        chips: [mark("Ask AI (⌘J)"), mark("Local OpenAI & MCP"), mark("25 languages · RTL")],
        hint: mark("Hover endpoints"),
        try_label: Some(mark("Open Ask AI")),
        spotlight: Spotlight::TopbarAsk,
    },
];

/// State for the interactive App Tour overlay.
pub struct Tour {
    pub open: bool,
    pub step: usize,
    pub paused: bool,
    /// Suppresses outside-click self-dismiss on the exact frame the tour was opened by a click.
    just_opened: bool,
    /// Accumulated animation time within the current chapter (seconds).
    pub elapsed: f32,
    /// Transition progress 0..1 when entering a chapter.
    transition: f32,
    /// Last wall-clock `ui.input.time` seen, for smooth dt integration.
    last_time: Option<f64>,
    // ---- per-scene interactive state ----
    /// Scene 0: hovered/selected satellite node (0..6).
    selected_node: Option<usize>,
    /// Scene 1: active model source (0 = Local, 1 = Hugging Face, 2 = Kaggle).
    source_mode: usize,
    /// Scene 2: live interactive sampling temperature (0.1..2.0).
    pub temperature: f32,
    /// Scene 3: clicked layer index (0..6); None auto-cycles.
    pub pinned_layer: Option<usize>,
    /// Scene 4: interactive 3-D camera yaw/pitch (radians) & dragging state.
    pub yaw: f32,
    pub pitch: f32,
    dragging_3d: bool,
    drag_last: (f32, f32),
    /// Scene 5: 0 = Algorithms race, 1 = AlphaFold & CellGemma bio lab.
    pub lab_mode: usize,
    /// Scene 6: active quantisation tier (0 = BF16, 1 = Q8_0, 2 = Q4_K, 3 = 2-bit).
    pub quant_tier: usize,
}

impl Default for Tour {
    fn default() -> Self {
        Tour {
            open: false,
            step: 0,
            paused: false,
            just_opened: false,
            elapsed: 0.0,
            transition: 1.0,
            last_time: None,
            selected_node: None,
            source_mode: 1,
            temperature: 0.7,
            pinned_layer: None,
            yaw: 0.45,
            pitch: 0.34,
            dragging_3d: false,
            drag_last: (0.0, 0.0),
            lab_mode: 0,
            quant_tier: 2,
        }
    }
}

impl Tour {
    /// Open the tour at chapter `step` (clamped to `0..CHAPTERS`).
    pub fn show(&mut self, step: usize) {
        self.open = true;
        self.just_opened = true;
        self.go_step(step);
        self.last_time = None;
    }

    /// Close the tour overlay.
    pub fn close(&mut self) {
        self.open = false;
        self.just_opened = false;
        self.dragging_3d = false;
    }

    /// Jump to a specific chapter, resetting its beat timer and entrance transition.
    pub fn go_step(&mut self, step: usize) {
        self.step = step.min(CHAPTERS - 1);
        self.elapsed = 0.0;
        self.transition = 0.0;
        self.dragging_3d = false;
    }

    /// Advance to the next chapter (returns `false` when already on the last chapter).
    pub fn next(&mut self) -> bool {
        if self.step + 1 < CHAPTERS {
            self.go_step(self.step + 1);
            true
        } else {
            false
        }
    }

    /// Return to the previous chapter (returns `false` when already on the first chapter).
    pub fn prev(&mut self) -> bool {
        if self.step > 0 {
            self.go_step(self.step - 1);
            true
        } else {
            false
        }
    }

    /// Replay the current chapter's motion graphic from t = 0.
    pub fn replay(&mut self) {
        self.elapsed = 0.0;
        self.transition = 0.0;
        self.paused = false;
    }

    /// Step internal clocks from `ui.input.time`.
    fn tick(&mut self, now: f64, snapshot_mode: bool, reduced_motion: bool) {
        if snapshot_mode || reduced_motion {
            // Deterministic lively pose for snapshots and reduced-motion accessibility.
            if self.elapsed < 0.01 {
                self.elapsed = 2.6;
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
        self.transition = (self.transition + dt * 2.8).min(1.0);
        if !self.paused {
            self.elapsed += dt;
            if self.step == 4 && !self.dragging_3d {
                self.yaw += dt * 0.42;
            }
        }
    }

    /// Resolve the chapter's "Try it" action.
    fn try_action(&self) -> Option<Action> {
        match self.step {
            1 => Some(Action::Hub),
            2 => Some(Action::Go("Live")),
            3 => Some(Action::Go("Architecture map")),
            4 => Some(Action::Go("3-D world")),
            5 => Some(Action::Go(if self.lab_mode == 1 { "Bioinformatics" } else { "Algorithms" })),
            6 => Some(Action::Go("Design")),
            7 => Some(Action::AskAi),
            _ => None,
        }
    }
}

impl Studio {
    /// Open the interactive app tour (closing transient popovers/palette cleanly).
    pub fn open_tour(&mut self, step: usize) {
        self.close_overlays();
        self.tour.show(step);
    }

    /// Draw the interactive App Tour modal when open and execute any triggered action.
    pub(crate) fn tour_frame(&mut self, ui: &mut Ui, all: Rect, handle_escape: bool) {
        if !self.tour.open {
            return;
        }
        let just_opened = std::mem::replace(&mut self.tour.just_opened, false);
        let t = ui.theme.clone();
        let reduced = ui.state.reduced_motion;
        self.tour.tick(ui.input.time, self.in_snapshot, reduced);
        if (!self.tour.paused || self.tour.transition < 0.999) && !self.in_snapshot && !reduced {
            ui.state.animating = true;
        }

        // Dim scrim over the whole window.
        let scrim = Color::rgba(4, 6, 12, if t.dark { 0.68 } else { 0.48 });
        ui.canvas.fill_rect(all, scrim);

        // Optional animated spotlight ring on the relevant shell button behind the tour card.
        let meta = &META[self.tour.step];
        draw_spotlight(ui.canvas, meta.spotlight, self.tour.elapsed, t.series);

        // Responsive centered card geometry (safe even in narrow tiling WM panes on Linux).
        let compact = all.w < 780.0 || all.h < 560.0;
        let pad_outer = if compact { 12.0 } else { 28.0 };
        let avail_w = (all.w - 8.0).max(200.0);
        let avail_h = (all.h - 8.0).max(220.0);
        let card_w = (all.w - pad_outer * 2.0).clamp(320.0f32.min(avail_w), 860.0f32.min(avail_w));
        let card_h = (all.h - pad_outer * 2.0).clamp(340.0f32.min(avail_h), 618.0f32.min(avail_h));
        let slide_y = if reduced { 0.0 } else { (1.0 - ease(Ease::OutCubic, self.tour.transition)) * 10.0 };
        let card = Rect::new(
            all.x + (all.w - card_w) / 2.0,
            all.y + (all.h - card_h) / 2.0 + slide_y * 0.35,
            card_w,
            card_h,
        );
        ui.exclude_from_titlebar(card);

        // Soft ambient drop shadow & elevated surface card.
        ui.canvas.fill_round_rect(
            Rect::new(card.x, card.y + 10.0, card.w, card.h),
            18.0,
            Color::rgba(0, 0, 0, if t.dark { 0.45 } else { 0.22 }),
        );
        ui.canvas.fill_round_rect(
            Rect::new(card.x, card.y + 3.0, card.w, card.h),
            16.0,
            Color::rgba(0, 0, 0, if t.dark { 0.3 } else { 0.12 }),
        );
        ui.canvas.fill_round_rect(card, 16.0, t.surface);
        ui.canvas.stroke_round_rect(card, 16.0, 1.0, t.border);

        // Keyboard navigation (← / →, PageUp / PageDown, Home / End, Space, 1..8, Enter, Escape).
        let mut close_now = handle_escape;
        let mut action: Option<Action> = None;
        if ui.input.key(Key::Right) || ui.input.key(Key::PageDown) {
            if !self.tour.next() {
                close_now = true;
            }
        } else if ui.input.key(Key::Left) || ui.input.key(Key::PageUp) {
            self.tour.prev();
        } else if ui.input.key(Key::Home) {
            self.tour.go_step(0);
        } else if ui.input.key(Key::End) {
            self.tour.go_step(CHAPTERS - 1);
        } else if ui.input.key(Key::Enter) && ui.state.focus.is_none() {
            if !self.tour.next() {
                close_now = true;
            }
        } else if !ui.input.command {
            if ui.input.text.contains(' ') {
                self.tour.paused = !self.tour.paused;
            } else if let Some(ch) = ui.input.text.chars().find(|c| ('1'..='8').contains(c)) {
                self.tour.go_step((ch as u8 - b'1') as usize);
            }
        }

        // Click outside the card dismisses the tour (skip the opening click that launched it).
        if !just_opened && ui.input.pressed && !ui.hover(card) && !self.tour.dragging_3d {
            close_now = true;
        }

        // Prevent the opening click from firing buttons inside the newly opened tour modal.
        let prev_blk = ui.blocked;
        if just_opened {
            ui.blocked = Some(all);
        }

        let inset = if compact { 14.0 } else { 22.0 };
        let inner = card.inset(inset);

        // ---- 1. Header bar (step badge, tag, playback & close controls) ----
        let (hdr, rest) = inner.take_top(34.0);
        let step_badge = format!("{} / {}", self.tour.step + 1, CHAPTERS);
        let badge_w = ui.text_width(&step_badge, 11.5, Font::Bold) + 18.0;
        let badge_r = ui.at(hdr, 0.0, badge_w, hdr.y + 5.0, 24.0);
        ui.canvas.fill_round_rect(badge_r, 12.0, t.series.with_alpha(if t.dark { 0.24 } else { 0.14 }));
        ui.canvas.stroke_round_rect(badge_r, 12.0, 1.0, t.series.with_alpha(0.45));
        ui.label_center(badge_r, &step_badge, 11.5, Font::Bold, t.series_strong);

        let tag_text = tr(meta.tag);
        let tag_x = badge_w + 10.0;
        let tag_w = (hdr.w - tag_x - 120.0).max(40.0);
        ui.label(ui.at(hdr, tag_x, tag_w, hdr.y, hdr.h), &tag_text, 12.5, Font::Medium, t.muted);

        // Trailing controls rendered as pure vector glyphs (zero missing-font tofu on minimal Linux).
        let close_r = ui.at(hdr, hdr.w - 28.0, 28.0, hdr.y + 3.0, 28.0);
        if draw_icon_btn(ui, close_r, TourIcon::Close, &tr("Close tour"), false) {
            close_now = true;
        }
        let replay_r = ui.at(hdr, hdr.w - 62.0, 28.0, hdr.y + 3.0, 28.0);
        if draw_icon_btn(ui, replay_r, TourIcon::Replay, &tr("Replay animation"), false) {
            self.tour.replay();
        }
        let play_r = ui.at(hdr, hdr.w - 96.0, 28.0, hdr.y + 3.0, 28.0);
        let play_tip = if self.tour.paused { tr("Resume animation") } else { tr("Pause animation") };
        let play_icon = if self.tour.paused { TourIcon::Play } else { TourIcon::Pause };
        if draw_icon_btn(ui, play_r, play_icon, &play_tip, self.tour.paused) {
            self.tour.paused = !self.tour.paused;
        }

        // ---- 2. Footer bar reserved at bottom so stage & text always fit cleanly ----
        let (footer, middle) = rest.pad(0.0, 10.0, 0.0, 0.0).take_bottom(42.0);
        let middle = middle.pad(0.0, 0.0, 0.0, 10.0);

        // ---- 3. Motion Graphics Cinema Stage ----
        let min_stage = 150.0f32.min((middle.h * 0.52).max(52.0));
        let max_stage = 286.0f32.max(min_stage);
        let stage_h = (middle.h * if compact { 0.50 } else { 0.56 }).clamp(min_stage, max_stage);
        let (stage, copy_area) = middle.take_top(stage_h);
        draw_stage_shell(ui, stage, self.tour.step, self.tour.elapsed, self.tour.transition, meta.hint);
        // Motion graphics draw in standard LTR canvas coordinates for mathematical clarity.
        let prev_rtl = ui.state.rtl;
        ui.state.rtl = false;
        ui.canvas.push_clip(stage.inset(1.0));
        match self.tour.step {
            0 => draw_scene_overview(ui, stage, &mut self.tour),
            1 => draw_scene_loading(ui, stage, &mut self.tour),
            2 => draw_scene_live(ui, stage, &mut self.tour),
            3 => draw_scene_interpretability(ui, stage, &mut self.tour),
            4 => draw_scene_3d(ui, stage, &mut self.tour),
            5 => draw_scene_science(ui, stage, &mut self.tour),
            6 => draw_scene_train_quant(ui, stage, &mut self.tour),
            _ => draw_scene_connected(ui, stage, &mut self.tour),
        }
        ui.canvas.pop_clip();
        ui.state.rtl = prev_rtl;

        // ---- 4. Editorial Copy & Feature Highlight Pills ----
        let copy = copy_area.pad(2.0, if compact { 10.0 } else { 14.0 }, 2.0, 0.0);
        let title_str = tr(meta.title);
        let title_sz = if compact { 17.5 } else { 20.5 };
        ui.label(Rect::new(copy.x, copy.y, copy.w, title_sz + 8.0), &title_str, title_sz, Font::Bold, t.ink);

        let body_str = tr(meta.body);
        let body_sz = if compact { 12.5 } else { 13.5 };
        let body_y = copy.y + title_sz + 10.0;
        let body_h = ui.paragraph(
            Rect::new(copy.x, body_y, copy.w, (copy.bottom() - body_y - 30.0).max(28.0)),
            &body_str,
            body_sz,
            Font::Regular,
            t.ink2,
        );

        // 3 crisp feature highlight chips below the description.
        let chip_y = (body_y + body_h + if compact { 8.0 } else { 12.0 }).min(copy.bottom() - 24.0);
        if chip_y + 22.0 <= copy.bottom() + 4.0 {
            let mut cx = 0.0f32;
            let palette = [t.series, t.palette[2], t.palette[4]];
            for (i, &chip_key) in meta.chips.iter().enumerate() {
                let text = crate::lang::shortcuts(&tr(chip_key));
                let tw = ui.text_width(&text, 11.5, Font::Medium);
                let cw = (tw + 32.0).min(copy.w - cx);
                if cx + 48.0 > copy.w || cx + tw + 32.0 > copy.w + 2.0 {
                    break;
                }
                let cr = ui.at(copy, cx, cw, chip_y, 24.0);
                let accent = palette[i % palette.len()];
                ui.canvas.fill_round_rect(cr, 12.0, accent.with_alpha(if t.dark { 0.16 } else { 0.10 }));
                ui.canvas.stroke_round_rect(cr, 12.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));
                // Small glowing indicator dot inside chip.
                let dot_x = if ui.state.rtl { cr.right() - 10.0 } else { cr.x + 10.0 };
                ui.canvas.fill_circle(dot_x, cr.y + cr.h / 2.0, 2.8, accent);
                let label_r = Rect::new(if ui.state.rtl { cr.x + 8.0 } else { cr.x + 18.0 }, cr.y, (cr.w - 22.0).max(0.0), cr.h);
                ui.label(label_r, &text, 11.5, Font::Medium, t.ink);
                cx += cw + 8.0;
            }
        }

        // ---- 5. Footer Navigation Bar ----
        ui.canvas.fill_rect(Rect::new(footer.x, footer.y, footer.w, 1.0), t.border);
        let nav = footer.pad(0.0, 8.0, 0.0, 0.0);

        // Leading: Previous or Skip tour (arrows mirror naturally in RTL).
        let (prev_arrow, next_arrow) = if ui.state.rtl { ("→", "←") } else { ("←", "→") };
        let prev_label = if self.tour.step > 0 { format!("{prev_arrow} {}", tr("Previous")) } else { tr("Skip tour") };
        let prev_w = ui.button_width(&prev_label).clamp(84.0, 148.0);
        let prev_r = ui.at(nav, 0.0, prev_w, nav.y + 1.0, 32.0);
        if ui.button(prev_r, &prev_label, ButtonKind::Ghost) {
            if self.tour.step > 0 {
                self.tour.prev();
            } else {
                close_now = true;
            }
        }

        // Trailing: Primary Next / Finish + optional secondary "Try it" button.
        let is_last = self.tour.step + 1 >= CHAPTERS;
        let next_label = if is_last { tr("Start exploring") } else { format!("{} {next_arrow}", tr("Next")) };
        let next_w = ui.button_width(&next_label).clamp(96.0, 176.0);
        let next_r = ui.at(nav, nav.w - next_w, next_w, nav.y + 1.0, 32.0);
        if ui.button(next_r, &next_label, ButtonKind::Primary) {
            if is_last {
                close_now = true;
            } else {
                self.tour.next();
            }
        }

        let mut right_used = next_w + 8.0;
        if let Some(try_key) = meta.try_label {
            let try_text = if self.tour.step == 5 && self.tour.lab_mode == 1 {
                tr("Open Bio")
            } else {
                tr(try_key)
            };
            let try_w = ui.button_width(&try_text).clamp(96.0, 190.0);
            if nav.w - prev_w - right_used - try_w > 132.0 {
                let try_r = ui.at(nav, nav.w - right_used - try_w, try_w, nav.y + 1.0, 32.0);
                if ui.button(try_r, &try_text, ButtonKind::Normal) {
                    action = self.tour.try_action();
                    close_now = true;
                }
                right_used += try_w + 8.0;
            }
        }

        // Center: 8 clickable chapter dots (active expands to a sleek pill).
        let dots_area_x = prev_w + 8.0;
        let dots_area_w = (nav.w - prev_w - right_used - 16.0).max(0.0);
        if dots_area_w >= 96.0 {
            let mut total_w = 0.0f32;
            for i in 0..CHAPTERS {
                total_w += if i == self.tour.step { 24.0 } else { 8.0 };
                if i + 1 < CHAPTERS {
                    total_w += 7.0;
                }
            }
            let start_off = dots_area_x + (dots_area_w - total_w) / 2.0;
            let mut dx = start_off;
            let cy = nav.y + 17.0;
            for i in 0..CHAPTERS {
                let active = i == self.tour.step;
                let dw = if active { 24.0 } else { 8.0 };
                let hit = ui.at(nav, dx - 3.0, dw + 6.0, nav.y + 4.0, 26.0);
                let pill = ui.at(nav, dx, dw, cy - 4.0, 8.0);
                let hover = ui.hover(hit);
                let col = if active {
                    t.series
                } else if hover {
                    t.ink2
                } else {
                    t.muted.with_alpha(0.45)
                };
                ui.canvas.fill_round_rect(pill, 4.0, col);
                if hover {
                    ui.set_cursor(Cursor::Hand);
                }
                let tip = trf("{}. {}", &[&(i + 1).to_string(), &tr(META[i].title)]);
                ui.tooltip(hit, tip.clone());
                if ui.clicked(hit) | ui.a11y_control(Role::Tab, hit, &tip, active) {
                    self.tour.go_step(i);
                }
                dx += dw + 7.0;
            }
        }

        ui.blocked = prev_blk;

        if close_now {
            self.tour.close();
            if !self.ctx.settings.tour_seen {
                self.ctx.settings.tour_seen = true;
                self.ctx.settings.save();
                self.saved = self.ctx.settings.clone();
            }
            ui.state.focus = None;
        }
        if let Some(act) = action {
            match act {
                Action::Hub => self.open_hub(""),
                Action::Go(view) => self.go(Target { view: view.into(), ..Default::default() }),
                Action::AskAi => {
                    self.ctx.settings.assistant_open = true;
                    ui.state.focus = Some(id("assistant-input"));
                }
            }
        }
    }
}

/// Vector icons for the tour header (avoids missing-glyph tofu boxes on minimal Linux distros).
#[derive(Clone, Copy)]
enum TourIcon {
    Close,
    Replay,
    Play,
    Pause,
}

/// Compact circular/rounded icon button used in the tour header.
fn draw_icon_btn(ui: &mut Ui, r: Rect, icon: TourIcon, tip: &str, active: bool) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(r);
    if active || hover {
        ui.canvas.fill_round_rect(
            r,
            7.0,
            if active { t.series.with_alpha(0.2) } else { t.wash },
        );
    }
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    let col = if active { t.series_strong } else if hover { t.ink } else { t.muted };
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    match icon {
        TourIcon::Close => {
            let d = 4.4;
            ui.canvas.line(cx - d, cy - d, cx + d, cy + d, 1.6, col);
            ui.canvas.line(cx + d, cy - d, cx - d, cy + d, 1.6, col);
        }
        TourIcon::Pause => {
            ui.canvas.fill_round_rect(Rect::new(cx - 4.0, cy - 5.0, 2.7, 10.0), 1.0, col);
            ui.canvas.fill_round_rect(Rect::new(cx + 1.3, cy - 5.0, 2.7, 10.0), 1.0, col);
        }
        TourIcon::Play => {
            let tri = [(cx - 3.2, cy - 5.2), (cx + 4.8, cy), (cx - 3.2, cy + 5.2)];
            ui.canvas.fill_triangle(tri, col);
        }
        TourIcon::Replay => {
            // Open counter-clockwise arc + crisp triangular arrowhead.
            let rad = 5.2;
            let mut pts = Vec::with_capacity(14);
            for i in 0..=12 {
                let a = -PI * 0.65 + (i as f32 / 12.0) * (TAU * 0.76);
                pts.push((cx + a.cos() * rad, cy + a.sin() * rad));
            }
            ui.canvas.polyline(&pts, 1.5, col);
            if let Some(&(ax, ay)) = pts.first() {
                ui.canvas.fill_triangle([(ax - 1.5, ay - 2.6), (ax + 2.8, ay - 0.6), (ax - 0.8, ay + 2.4)], col);
            }
        }
    }
    ui.tooltip(r, tip.to_string());
    ui.clicked(r) | ui.a11y_control(Role::Button, r, tip, active)
}

/// Crisp 4-point vector star used on cinema badges instead of font-dependent `✦`.
fn draw_sparkle(c: &mut Canvas, cx: f32, cy: f32, r: f32, col: Color) {
    let ir = r * 0.34;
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

/// Animated pulsing ring spotlighting a real topbar button behind the tour overlay.
fn draw_spotlight(c: &mut Canvas, target: Spotlight, elapsed: f32, accent: Color) {
    let rect = match target {
        Spotlight::None => None,
        Spotlight::TopbarOpen => super::topbar::open_rect(),
        Spotlight::TopbarAsk => super::topbar::ask_rect(),
    };
    let Some(r) = rect else { return };
    let p = pulse(elapsed, 1.8);
    let expand = 3.0 + p * 6.0;
    let halo = Rect::new(r.x - expand, r.y - expand, r.w + expand * 2.0, r.h + expand * 2.0);
    c.stroke_round_rect(halo, 11.0, 2.2, accent.with_alpha(0.75 * (1.0 - p * 0.45)));
    let crisp = Rect::new(r.x - 2.5, r.y - 2.5, r.w + 5.0, r.h + 5.0);
    c.stroke_round_rect(crisp, 9.0, 1.8, Color::WHITE.with_alpha(0.85));
}

/// Recessed dark cinema backdrop with subtle glow, fine grid, and interactive hint pill.
fn draw_stage_shell(ui: &mut Ui, r: Rect, step: usize, elapsed: f32, transition: f32, hint_key: &'static str) {
    let bg = Color::hex(0x0b101a);
    let border = Color::rgba(148, 184, 255, 0.22);
    ui.canvas.fill_round_rect(r, 12.0, bg);

    ui.canvas.push_clip(r.inset(1.0));
    // Soft ambient radial glow tailored per chapter hue.
    let glow_colors = [
        Color::hex(0x3b82f6),
        Color::hex(0x22c55e),
        Color::hex(0x06b6d4),
        Color::hex(0xa855f7),
        Color::hex(0x6366f1),
        Color::hex(0x14b8a6),
        Color::hex(0xf59e0b),
        Color::hex(0xec4899),
    ];
    let accent = glow_colors[step % glow_colors.len()];
    let cx = r.x + r.w * (0.5 + 0.08 * wave(elapsed, 9.0, 0.0));
    let cy = r.y + r.h * 0.46;
    for (rad_k, alpha) in [(0.52, 0.08), (0.34, 0.09), (0.18, 0.08)] {
        ui.canvas.fill_circle(cx, cy, r.w.min(r.h) * rad_k, accent.with_alpha(alpha * ease(Ease::OutCubic, transition)));
    }
    // Subtle precision dot grid.
    let step_px = 24.0;
    let mut gx = r.x + 16.0;
    while gx < r.right() - 10.0 {
        let mut gy = r.y + 16.0;
        while gy < r.bottom() - 10.0 {
            ui.canvas.point(gx, gy, 1.2, Color::rgba(180, 204, 240, 0.11));
            gy += step_px;
        }
        gx += step_px;
    }
    // Thin animated shimmer bar along the bottom edge of the stage.
    let bar_k = looped(elapsed, BEAT_LOOP_SECS);
    ui.canvas.fill_rect(Rect::new(r.x, r.bottom() - 2.5, r.w, 2.5), Color::rgba(255, 255, 255, 0.07));
    ui.canvas.fill_rect(Rect::new(r.x, r.bottom() - 2.5, r.w * bar_k, 2.5), accent.with_alpha(0.75));
    ui.canvas.pop_clip();

    ui.canvas.stroke_round_rect(r, 12.0, 1.0, border);

    // Subtle interactive hint badge in the top-right corner of the stage (pure vector sparkle).
    let hint = tr(hint_key);
    let hw = ui.text_width(&hint, 10.5, Font::Medium) + 26.0;
    let hr = Rect::new(r.right() - hw - 10.0, r.y + 10.0, hw, 21.0);
    ui.canvas.fill_round_rect(hr, 10.5, Color::rgba(15, 23, 42, 0.78));
    ui.canvas.stroke_round_rect(hr, 10.5, 1.0, Color::rgba(148, 184, 255, 0.25));
    draw_sparkle(ui.canvas, hr.x + 11.0, hr.y + hr.h * 0.5, 4.0, accent);
    ui.label(Rect::new(hr.x + 19.0, hr.y, (hr.w - 24.0).max(0.0), hr.h), &hint, 10.5, Font::Medium, Color::hex(0xcbd5e1));
}

// =================================================================================================
// Scene 0 — Studio Overview: ModelDive Core + 6 Orbiting Capability Satellites
// =================================================================================================

fn draw_scene_overview(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    let k_in = ease(Ease::OutBack, tour.transition);
    let orbit_k = 0.78 + 0.22 * k_in;
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.48;
    let orbit_rx = (r.w * 0.34).min(220.0);
    let orbit_ry = (r.h * 0.33).min(86.0);

    // Concentric subtle radar rings.
    for (i, rad) in [38.0, 68.0, 102.0].iter().enumerate() {
        let a = 0.14 + 0.08 * pulse(t + i as f32 * 0.5, 3.0);
        ui.canvas.stroke_circle(cx, cy, rad * (0.85 + 0.15 * k_in), 1.0, Color::rgba(120, 180, 255, a));
    }

    let nodes: [(&str, &str, Color); 6] = [
        (mark("36 Formats"), mark("GGUF · Safetensors · ONNX · MLX"), Color::hex(0x38bdf8)),
        (mark("92 Views"), mark("Interpretability · MRI · Plots"), Color::hex(0x818cf8)),
        (mark("0 Crates"), mark("Pure native Rust engine"), Color::hex(0xf59e0b)),
        (mark("3-D & VR"), mark("Walk-inside world · WebXR"), Color::hex(0xc084fc)),
        (mark("1,041 Algos"), mark("Animated CS + AlphaFold Bio"), Color::hex(0x2dd4bf)),
        (mark("25 Langs"), mark("Native RTL · Local API & MCP"), Color::hex(0xf472b6)),
    ];

    let labels: Vec<String> = nodes.iter().map(|(lbl_k, _, _)| tr(lbl_k)).collect();
    let widths: Vec<f32> = labels.iter().map(|lbl| (ui.text_width(lbl, 11.5, Font::Bold) + 22.0).max(78.0)).collect();

    let mut hovered = None;
    let mut positions = [(0.0f32, 0.0f32); 6];
    for (i, pos) in positions.iter_mut().enumerate() {
        let angle = (i as f32 / 6.0) * TAU + t * 0.22 - PI * 0.5;
        let nx = cx + angle.cos() * orbit_rx * orbit_k;
        let ny = cy + angle.sin() * orbit_ry * orbit_k;
        *pos = (nx, ny);
        let w = widths[i];
        let pill_r = Rect::new(nx - w / 2.0, ny - 14.0, w, 28.0);
        if ui.hover(pill_r) {
            hovered = Some(i);
            ui.set_cursor(Cursor::Hand);
            if ui.clicked(pill_r) {
                tour.selected_node = Some(i);
            }
        }
    }
    let active = hovered.or(tour.selected_node);

    // Curved Bézier particle streams from satellites to core.
    for (i, &(nx, ny)) in positions.iter().enumerate() {
        let col = nodes[i].2;
        let hot = active == Some(i);
        let mid = ((nx + cx) * 0.5 + (cy - ny) * 0.16, (ny + cy) * 0.5 + (nx - cx) * 0.12);
        let pts = motion::bezier((nx, ny), mid, (cx, cy), 18);
        ui.canvas.polyline(&pts, if hot { 2.0 } else { 1.1 }, col.with_alpha(if hot { 0.72 } else { 0.26 }));
        let path = Path::new(pts);
        motion::particles(ui.canvas, &path, t + i as f32 * 0.37, if hot { 4 } else { 2 }, if hot { 0.75 } else { 0.35 }, if hot { 3.2 } else { 2.2 }, col);
    }

    // Centerpiece: crisp SDF-rendered ModelDive app emblem with glowing aura.
    let p = pulse(t, 2.4);
    ui.canvas.fill_circle(cx, cy, 34.0 + p * 5.0, Color::rgba(56, 189, 248, 0.14));
    ui.canvas.fill_circle(cx, cy, 27.0, Color::hex(0x0f172a));
    ui.canvas.stroke_circle(cx, cy, 27.0, 1.5, Color::rgba(56, 189, 248, 0.55));
    let icon_sz = 44.0;
    let px = (icon_sz * ui.canvas.scale).round().max(32.0) as usize;
    TOUR_ICON.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.as_ref().map(|g| g.1) != Some(px) {
            *guard = Some((crate::icon::render(px).px, px));
        }
        if let Some((img, n)) = guard.as_ref() {
            ui.canvas.draw_image(img, *n, *n, Rect::new(cx - icon_sz / 2.0, cy - icon_sz / 2.0, icon_sz, icon_sz), true);
        }
    });

    // Draw satellite pills on top of curves.
    for (i, &(nx, ny)) in positions.iter().enumerate() {
        let (_, _, col) = nodes[i];
        let lbl = &labels[i];
        let hot = active == Some(i);
        let w = widths[i];
        let pill = Rect::new(nx - w / 2.0, ny - 13.0, w, 26.0);
        ui.canvas.fill_round_rect(pill, 13.0, if hot { col.with_alpha(0.28) } else { Color::rgba(15, 23, 42, 0.90) });
        ui.canvas.stroke_round_rect(pill, 13.0, if hot { 1.6 } else { 1.0 }, col.with_alpha(if hot { 0.95 } else { 0.45 }));
        let dot_x = if ui.state.rtl { pill.right() - 10.0 } else { pill.x + 10.0 };
        ui.canvas.fill_circle(dot_x, ny, 3.0, col);
        let lbl_r = Rect::new(if ui.state.rtl { pill.x + 4.0 } else { pill.x + 16.0 }, pill.y, (pill.w - 20.0).max(0.0), pill.h);
        ui.label(lbl_r, lbl, 11.0, Font::Medium, Color::hex(0xf8fafc));
    }

    // Bottom readout strip showing details of hovered/selected satellite (or auto-cycling highlight).
    let show_i = active.unwrap_or(((t / 2.4) as usize) % nodes.len());
    let (lbl_k, detail_k, col) = nodes[show_i];
    let cap = format!("{}  ·  {}", tr(lbl_k), tr(detail_k));
    let cw = (ui.text_width(&cap, 11.5, Font::Medium) + 24.0).min(r.w - 24.0);
    let cr = Rect::new(cx - cw / 2.0, r.bottom() - 32.0, cw, 22.0);
    ui.canvas.fill_round_rect(cr, 11.0, Color::rgba(15, 23, 42, 0.85));
    ui.canvas.stroke_round_rect(cr, 11.0, 1.0, col.with_alpha(0.42));
    ui.label_center(cr, &cap, 11.0, Font::Medium, Color::hex(0xe2e8f0));
}

// =================================================================================================
// Scene 1 — Zero-Copy Loading: Local mmap / Hugging Face / Kaggle -> Tensor Vault + Flat RAM Gauge
// =================================================================================================

fn draw_scene_loading(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    let sources: [(&str, &str, Color); 3] = [
        (mark("Local Disk"), mark("mmap · zero-copy"), Color::hex(0x38bdf8)),
        ("Hugging Face", mark("HTTP 206 stream"), Color::hex(0xfacc15)),
        ("Kaggle", mark("Models & datasets"), Color::hex(0x2dd4bf)),
    ];

    let left_x = r.x + 20.0;
    let card_w = (r.w * 0.25).clamp(112.0, 160.0);
    let card_h = ((r.h - 68.0) / 3.0).clamp(38.0, 52.0);
    let gap = 10.0;
    let total_h = card_h * 3.0 + gap * 2.0;
    let start_y = r.y + (r.h - total_h) * 0.52;

    // Central Tensor Vault box.
    let vault_w = (r.w * 0.27).clamp(124.0, 178.0);
    let vault_h = (r.h * 0.62).clamp(116.0, 152.0);
    let vault = Rect::new(r.x + r.w * 0.43, r.y + (r.h - vault_h) * 0.52, vault_w, vault_h);

    // Draw streaming Bézier curves from each source into the Tensor Vault.
    for (i, (_, _, col)) in sources.iter().enumerate() {
        let sy = start_y + i as f32 * (card_h + gap) + card_h * 0.5;
        let active = tour.source_mode == i;
        let p0 = (left_x + card_w, sy);
        let p2 = (vault.x, vault.y + vault.h * (0.28 + i as f32 * 0.22));
        let p1 = ((p0.0 + p2.0) * 0.5, (p0.1 + p2.1) * 0.5 - 10.0);
        let pts = motion::bezier(p0, p1, p2, 20);
        ui.canvas.polyline(&pts, if active { 2.4 } else { 1.1 }, col.with_alpha(if active { 0.85 } else { 0.22 }));
        if active {
            let path = Path::new(pts);
            motion::particles(ui.canvas, &path, t, 5, 0.72, 3.6, *col);
        }
    }

    // Source cards (clickable).
    for (i, (name, sub, col)) in sources.iter().enumerate() {
        let cr = Rect::new(left_x, start_y + i as f32 * (card_h + gap), card_w, card_h);
        let active = tour.source_mode == i;
        let hover = ui.hover(cr);
        if hover {
            ui.set_cursor(Cursor::Hand);
        }
        if ui.clicked(cr) {
            tour.source_mode = i;
        }
        ui.canvas.fill_round_rect(cr, 9.0, if active { col.with_alpha(0.20) } else { Color::rgba(15, 23, 42, 0.88) });
        ui.canvas.stroke_round_rect(cr, 9.0, if active { 1.6 } else { 1.0 }, col.with_alpha(if active { 0.95 } else if hover { 0.6 } else { 0.28 }));
        ui.canvas.fill_circle(cr.x + 12.0, cr.y + cr.h * 0.36, 3.2, *col);
        ui.label(Rect::new(cr.x + 20.0, cr.y + 4.0, cr.w - 24.0, 18.0), &crate::lang::tr_dyn(name), 11.5, Font::Bold, Color::hex(0xf8fafc));
        ui.label(Rect::new(cr.x + 20.0, cr.y + 21.0, cr.w - 24.0, 16.0), &tr(sub), 10.0, Font::Regular, Color::hex(0x94a3b8));
    }

    // Tensor Vault card showing animated tensor blocks & format pills.
    let active_col = sources[tour.source_mode].2;
    ui.canvas.fill_round_rect(vault, 12.0, Color::rgba(15, 23, 42, 0.92));
    ui.canvas.stroke_round_rect(vault, 12.0, 1.5, active_col.with_alpha(0.65));
    ui.label_center(Rect::new(vault.x, vault.y + 8.0, vault.w, 18.0), &tr("Zero-Copy Vault"), 11.5, Font::Bold, Color::hex(0xf8fafc));
    let fmts = ["GGUF", "Safetensors", "PyTorch", "ONNX", "MLX", "CoreML"];
    let grid = vault.pad(10.0, 30.0, 10.0, 10.0);
    let cols = 2;
    let rows = 3;
    let cw = (grid.w - 6.0) / cols as f32;
    let ch = (grid.h - 10.0) / rows as f32;
    for (idx, fmt) in fmts.iter().enumerate() {
        let col_i = idx % cols;
        let row_i = idx / cols;
        let cell = Rect::new(grid.x + col_i as f32 * (cw + 6.0), grid.y + row_i as f32 * (ch + 5.0), cw, ch);
        let shimmer = pulse(t + idx as f32 * 0.45, 2.6);
        ui.canvas.fill_round_rect(cell, 5.0, active_col.with_alpha(0.10 + 0.14 * shimmer));
        ui.canvas.stroke_round_rect(cell, 5.0, 1.0, active_col.with_alpha(0.25 + 0.35 * shimmer));
        ui.label_center(cell, fmt, 10.0, Font::Medium, Color::hex(0xe2e8f0));
    }

    // Right column: Disk/Remote Size vs Flat RAM Usage comparison bars.
    let right_x = vault.right() + 18.0;
    let right_w = (r.right() - right_x - 18.0).max(96.0);
    let meter = Rect::new(right_x, vault.y, right_w, vault.h);
    ui.canvas.fill_round_rect(meter, 10.0, Color::rgba(15, 23, 42, 0.85));
    ui.canvas.stroke_round_rect(meter, 10.0, 1.0, Color::rgba(148, 184, 255, 0.2));
    ui.label(Rect::new(meter.x + 10.0, meter.y + 8.0, meter.w - 20.0, 16.0), &tr("Memory Footprint"), 11.0, Font::Bold, Color::hex(0xf8fafc));

    // Model file size bar (14.2 GB).
    let bw = (meter.w - 20.0).max(40.0);
    let y1 = meter.y + 34.0;
    ui.label(Rect::new(meter.x + 10.0, y1, bw, 14.0), &trf("Model weights: {}", &[&"14.2 GB"]), 10.0, Font::Regular, Color::hex(0x94a3b8));
    ui.canvas.fill_round_rect(Rect::new(meter.x + 10.0, y1 + 16.0, bw, 10.0), 5.0, Color::rgba(255, 255, 255, 0.10));
    let fill1 = ease(Ease::OutCubic, phase(t, 0.1, 1.0, Ease::OutCubic));
    ui.canvas.fill_round_rect(Rect::new(meter.x + 10.0, y1 + 16.0, bw * 0.92 * fill1, 10.0), 5.0, Color::hex(0x64748b));

    // ModelDive RAM bar (184 MB — tiny & green!).
    let y2 = y1 + 40.0;
    let ram_mb = match tour.source_mode {
        0 => 142,
        1 => 184,
        _ => 168,
    };
    ui.label(Rect::new(meter.x + 10.0, y2, bw, 14.0), &trf("Active RAM: {} MB", &[&ram_mb]), 10.0, Font::Bold, Color::hex(0x4ade80));
    ui.canvas.fill_round_rect(Rect::new(meter.x + 10.0, y2 + 16.0, bw, 10.0), 5.0, Color::rgba(255, 255, 255, 0.10));
    let ram_w = (bw * 0.14 + 3.0 * pulse(t, 2.0)).min(bw);
    ui.canvas.fill_round_rect(Rect::new(meter.x + 10.0, y2 + 16.0, ram_w, 10.0), 5.0, Color::hex(0x22c55e));

    let badge_y = meter.bottom() - 26.0;
    let speed_full = tr("⚡ Opens in < 50 ms");
    let speed_txt = speed_full.trim_start_matches('⚡').trim_start();
    // Crisp vector lightning bolt (avoids emoji scaling / missing glyph on minimal Linux).
    let bx = meter.x + 14.0;
    let by = badge_y + 8.0;
    let bolt_col = Color::hex(0x38bdf8);
    ui.canvas.fill_triangle([(bx + 1.2, by - 5.5), (bx - 3.2, by + 0.6), (bx + 0.6, by + 0.6)], bolt_col);
    ui.canvas.fill_triangle([(bx - 0.4, by - 0.6), (bx + 3.4, by - 0.6), (bx - 1.2, by + 5.5)], bolt_col);
    ui.label(Rect::new(meter.x + 22.0, badge_y, (bw - 12.0).max(20.0), 16.0), speed_txt, 10.5, Font::Medium, Color::hex(0x38bdf8));
}

// =================================================================================================
// Scene 2 — Live Inference: Token Stream, Attention Arcs, Live Temperature Slider & Softmax Bars
// =================================================================================================

fn draw_scene_live(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    let pad = 16.0;
    let left_w = (r.w * 0.52).max(160.0);
    let left = Rect::new(r.x + pad, r.y + 38.0, left_w - pad, r.h - 80.0);
    let right = Rect::new(left.right() + 14.0, r.y + 38.0, (r.right() - left.right() - pad - 14.0).max(120.0), r.h - 80.0);

    // Token chips streaming across the left stage with animated attention arcs above them.
    let tokens = ["The", "neural", "weights", "reveal", "how", "models", "think"];
    let cycle = (looped(t, 5.6) * (tokens.len() as f32)) as usize;
    let active_tok = cycle.min(tokens.len() - 1);
    let chip_y = left.y + left.h * 0.54;
    let mut centers = Vec::with_capacity(tokens.len());
    let mut tx = left.x;
    for (i, tok) in tokens.iter().enumerate() {
        let tw = ui.text_width(tok, 11.5, Font::Medium) + 14.0;
        if tx + tw > left.right() {
            break;
        }
        let cr = Rect::new(tx, chip_y, tw, 24.0);
        let is_cur = i == active_tok;
        let seen = i <= active_tok;
        let col = if is_cur { Color::hex(0x06b6d4) } else if seen { Color::hex(0x38bdf8) } else { Color::hex(0x475569) };
        ui.canvas.fill_round_rect(cr, 6.0, col.with_alpha(if is_cur { 0.30 } else if seen { 0.14 } else { 0.08 }));
        ui.canvas.stroke_round_rect(cr, 6.0, if is_cur { 1.5 } else { 1.0 }, col.with_alpha(if is_cur { 0.95 } else if seen { 0.45 } else { 0.20 }));
        ui.label_center(cr, tok, 11.0, if is_cur { Font::Bold } else { Font::Regular }, Color::hex(if seen { 0xf8fafc } else { 0x64748b }));
        centers.push((cr.x + cr.w * 0.5, cr.y));
        tx += tw + 5.0;
    }

    // Curved attention arcs connecting previous tokens to the currently generated token.
    if let Some(&(dst_x, dst_y)) = centers.get(active_tok.min(centers.len().saturating_sub(1))) {
        for (i, &(src_x, src_y)) in centers.iter().enumerate() {
            if i >= active_tok {
                break;
            }
            let w = 0.25 + 0.75 * hash01(i as u32 + 7, active_tok as u32 + 13);
            let arc_h = 22.0 + (active_tok - i) as f32 * 11.0;
            let ctrl = ((src_x + dst_x) * 0.5, (src_y - arc_h).max(left.y + 4.0));
            let pts = motion::bezier((src_x, src_y), ctrl, (dst_x, dst_y), 18);
            let col = Color::hex(0x06b6d4).mix(Color::hex(0xa855f7), w);
            ui.canvas.polyline(&pts, 1.0 + w * 1.8, col.with_alpha(0.35 + w * 0.55));
            let path = Path::new(pts);
            motion::particles(ui.canvas, &path, t + i as f32 * 0.2, 2, 0.85, 2.3, col);
        }
    }

    // Live scrolling entropy sparkline beneath token chips.
    let spark = Rect::new(left.x, chip_y + 34.0, left.w, (left.bottom() - chip_y - 34.0).max(26.0));
    if spark.h >= 24.0 {
        ui.canvas.fill_round_rect(spark, 7.0, Color::rgba(15, 23, 42, 0.75));
        ui.canvas.stroke_round_rect(spark, 7.0, 1.0, Color::rgba(148, 184, 255, 0.16));
        let mut pts = Vec::with_capacity(28);
        for i in 0..28 {
            let f = i as f32 / 27.0;
            let sx = spark.x + 8.0 + f * (spark.w - 16.0);
            let base = (0.35 + 0.28 * (f * 7.0 + t * 2.2).sin() + 0.15 * (f * 13.0 - t * 1.4).cos()) * (0.45 + 0.4 * tour.temperature);
            let sy = spark.bottom() - 6.0 - base.clamp(0.08, 0.92) * (spark.h - 14.0);
            pts.push((sx, sy));
        }
        ui.canvas.polyline(&pts, 1.8, Color::hex(0x22d3ee));
        if let Some(&(lx, ly)) = pts.last() {
            ui.canvas.fill_circle(lx, ly, 3.2, Color::hex(0x67e8f9));
        }
        ui.label(Rect::new(spark.x + 8.0, spark.y + 3.0, spark.w - 16.0, 14.0), &tr("Entropy H(p)"), 9.5, Font::Medium, Color::hex(0x94a3b8));
    }

    // Right panel: Live Top-5 Next-Token Probabilities computed dynamically from `tour.temperature`!
    ui.canvas.fill_round_rect(right, 10.0, Color::rgba(15, 23, 42, 0.85));
    ui.canvas.stroke_round_rect(right, 10.0, 1.0, Color::rgba(148, 184, 255, 0.22));
    ui.label(Rect::new(right.x + 10.0, right.y + 7.0, right.w - 20.0, 16.0), &tr("Top-5 Next Token"), 11.0, Font::Bold, Color::hex(0xf8fafc));

    let raw_logits: [(&str, f32); 5] = [
        ("clearly", 3.6 + 0.35 * wave(t, 4.0, 0.0)),
        ("step", 2.9 + 0.30 * wave(t, 3.3, 0.25)),
        ("locally", 2.4 + 0.25 * wave(t, 4.5, 0.5)),
        ("deeply", 1.9 + 0.20 * wave(t, 3.8, 0.7)),
        ("fast", 1.3 + 0.20 * wave(t, 5.0, 0.9)),
    ];
    let temp = tour.temperature.clamp(0.1, 2.0);
    let max_l = raw_logits.iter().map(|(_, l)| *l / temp).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = raw_logits.iter().map(|(_, l)| ((*l / temp) - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-6);

    let bar_top = right.y + 28.0;
    let row_h = ((right.h - 34.0) / 5.0).clamp(16.0, 26.0);
    for (i, ((tok, _), e)) in raw_logits.iter().zip(&exps).enumerate() {
        let p = e / sum;
        let ry = bar_top + i as f32 * row_h;
        let lbl_w = 54.0;
        let pct_w = 36.0;
        let track_x = right.x + 10.0 + lbl_w;
        let track_w = (right.w - 20.0 - lbl_w - pct_w).max(24.0);
        ui.label(Rect::new(right.x + 10.0, ry, lbl_w, row_h), tok, 10.5, Font::Mono, Color::hex(0xe2e8f0));
        ui.canvas.fill_round_rect(Rect::new(track_x, ry + row_h * 0.28, track_w, 8.0), 4.0, Color::rgba(255, 255, 255, 0.08));
        let col = if i == 0 { Color::hex(0x06b6d4) } else { Color::hex(0x6366f1).mix(Color::hex(0x06b6d4), 1.0 - i as f32 * 0.2) };
        ui.canvas.fill_round_rect(Rect::new(track_x, ry + row_h * 0.28, (track_w * p).max(4.0), 8.0), 4.0, col);
        ui.label_right(Rect::new(track_x + track_w + 4.0, ry, pct_w - 4.0, row_h), &format!("{:.0}%", p * 100.0), 10.0, Font::Mono, Color::hex(0x94a3b8));
    }

    // Bottom interactive Temperature slider inside the stage!
    let ctrl = Rect::new(r.x + pad, r.bottom() - 34.0, r.w - pad * 2.0, 24.0);
    let label = trf("Temperature: {}", &[&format!("{:.2}", tour.temperature)]);
    let lw = ui.text_width(&label, 11.0, Font::Mono) + 10.0;
    ui.label(Rect::new(ctrl.x, ctrl.y, lw, ctrl.h), &label, 11.0, Font::Mono, Color::hex(0x67e8f9));
    let track = Rect::new(ctrl.x + lw + 8.0, ctrl.y + 9.0, (ctrl.w - lw - 16.0).max(80.0), 6.0);
    let hit = Rect::new(track.x - 8.0, ctrl.y, track.w + 16.0, ctrl.h);
    let norm = ((tour.temperature - 0.1) / 1.9).clamp(0.0, 1.0);
    if ui.hover(hit) {
        ui.set_cursor(Cursor::Hand);
    }
    if ui.input.down && (ui.hover(hit) || ui.state.active == Some(id("tour-temp"))) {
        ui.state.active = Some(id("tour-temp"));
        let k = ((ui.input.mouse.0 - track.x) / track.w.max(1.0)).clamp(0.0, 1.0);
        tour.temperature = 0.1 + k * 1.9;
    } else if !ui.input.down && ui.state.active == Some(id("tour-temp")) {
        ui.state.active = None;
    }
    ui.canvas.fill_round_rect(track, 3.0, Color::rgba(255, 255, 255, 0.14));
    ui.canvas.fill_round_rect(Rect::new(track.x, track.y, track.w * norm, track.h), 3.0, Color::hex(0x06b6d4));
    ui.canvas.fill_circle(track.x + track.w * norm, track.y + 3.0, 7.0, Color::WHITE);
    ui.canvas.stroke_circle(track.x + track.w * norm, track.y + 3.0, 7.0, 2.0, Color::hex(0x06b6d4));
}

// =================================================================================================
// Scene 3 — Deep Interpretability: Interactive Transformer Stack + Attention Heatmap + Logit Lens
// =================================================================================================

fn draw_scene_interpretability(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    let pad = 16.0;
    let auto_layer = ((looped(t, 6.0) * 6.0) as usize).min(5);
    let cur = tour.pinned_layer.unwrap_or(auto_layer);

    let stack_w = (r.w * 0.24).clamp(108.0, 152.0);
    let stack = Rect::new(r.x + pad, r.y + 34.0, stack_w, r.h - 48.0);
    let row_h = ((stack.h - 20.0) / 6.0).clamp(18.0, 28.0);

    // Vertical glowing residual stream beam through the layer stack.
    let beam_x = stack.x + 14.0;
    ui.canvas.line(beam_x, stack.y + 8.0, beam_x, stack.bottom() - 8.0, 2.5, Color::rgba(168, 85, 247, 0.35));
    let stream_path = Path::new(vec![(beam_x, stack.bottom() - 10.0), (beam_x, stack.y + 10.0)]);
    motion::particles(ui.canvas, &stream_path, t, 4, 0.65, 3.2, Color::hex(0xc084fc));

    // Clickable layer cards L5 (top) down to L0 (bottom).
    let mut cur_y = stack.y + stack.h * 0.5;
    for l in 0..6 {
        let rev = 5 - l;
        let ly = stack.y + rev as f32 * (row_h + 3.5);
        let lr = Rect::new(stack.x + 24.0, ly, stack.w - 24.0, row_h);
        let active = l == cur;
        if active {
            cur_y = lr.y + lr.h * 0.5;
        }
        let hover = ui.hover(lr);
        if hover {
            ui.set_cursor(Cursor::Hand);
        }
        if ui.clicked(lr) {
            tour.pinned_layer = if tour.pinned_layer == Some(l) { None } else { Some(l) };
        }
        let col = Color::hex(0xa855f7);
        ui.canvas.fill_round_rect(lr, 6.0, if active { col.with_alpha(0.32) } else { Color::rgba(15, 23, 42, 0.85) });
        ui.canvas.stroke_round_rect(lr, 6.0, if active { 1.5 } else { 1.0 }, col.with_alpha(if active { 0.95 } else if hover { 0.55 } else { 0.22 }));
        ui.label(Rect::new(lr.x + 8.0, lr.y, lr.w - 12.0, lr.h), &trf("Layer {}", &[&l]), 10.5, if active { Font::Bold } else { Font::Regular }, Color::hex(if active { 0xf8fafc } else { 0x94a3b8 }));
    }

    // Center: 6×6 Attention Head Heatmap for the active layer.
    let heat_side = (r.h - 72.0).min(r.w * 0.32).clamp(108.0, 170.0);
    let heat = Rect::new(stack.right() + 26.0, r.y + (r.h - heat_side) * 0.54, heat_side, heat_side);
    // Connecting pulse from active layer to heatmap.
    let conn = motion::bezier((stack.right(), cur_y), ((stack.right() + heat.x) * 0.5, cur_y), (heat.x, heat.y + heat.h * 0.5), 14);
    ui.canvas.polyline(&conn, 1.8, Color::rgba(192, 132, 252, 0.72));
    motion::particles(ui.canvas, &Path::new(conn), t, 2, 0.9, 2.5, Color::hex(0xe879f9));

    ui.label(Rect::new(heat.x, heat.y - 18.0, heat.w, 16.0), &trf("Attention · L{}", &[&cur]), 10.5, Font::Bold, Color::hex(0xe2e8f0));
    ui.canvas.fill_round_rect(heat.inset(-3.0), 8.0, Color::rgba(15, 23, 42, 0.9));
    let cell_sz = heat.w / 6.0;
    for row in 0..6 {
        for col_i in 0..6 {
            let v = if col_i > row {
                0.04
            } else if col_i == 0 && cur >= 3 {
                0.78 + 0.15 * pulse(t + row as f32 * 0.3, 2.4)
            } else if row == col_i && cur < 3 {
                0.85
            } else {
                0.15 + 0.65 * hash01((row * 7 + cur * 13) as u32, (col_i * 11 + 5) as u32)
            };
            let cr = Rect::new(heat.x + col_i as f32 * cell_sz + 1.5, heat.y + row as f32 * cell_sz + 1.5, cell_sz - 3.0, cell_sz - 3.0);
            let c = Color::hex(0x1e1b4b).mix(Color::hex(0xe879f9), v.clamp(0.0, 1.0));
            ui.canvas.fill_round_rect(cr, 3.0, c);
        }
    }

    // Right: Logit Lens readout + Live Math equation card.
    let right_x = heat.right() + 20.0;
    let right_w = (r.right() - right_x - pad).max(116.0);
    let lens = Rect::new(right_x, heat.y, right_w, heat.h * 0.58);
    ui.canvas.fill_round_rect(lens, 9.0, Color::rgba(15, 23, 42, 0.88));
    ui.canvas.stroke_round_rect(lens, 9.0, 1.0, Color::rgba(192, 132, 252, 0.35));
    ui.label(Rect::new(lens.x + 10.0, lens.y + 6.0, lens.w - 20.0, 16.0), &trf("Logit Lens (L{})", &[&cur]), 10.5, Font::Bold, Color::hex(0xe879f9));

    let preds: [[(&str, f32); 2]; 6] = [
        [("the", 0.31), ("a", 0.19)],
        [("city", 0.38), ("capital", 0.24)],
        [("Europe", 0.44), ("France", 0.33)],
        [("France", 0.56), ("Paris", 0.34)],
        [("Paris", 0.81), ("Lyon", 0.11)],
        [("Paris", 0.96), ("France", 0.02)],
    ];
    for (i, (tok, prob)) in preds[cur].iter().enumerate() {
        let py = lens.y + 26.0 + i as f32 * 26.0;
        if py + 20.0 > lens.bottom() {
            break;
        }
        ui.label(Rect::new(lens.x + 10.0, py, 56.0, 18.0), tok, 10.5, Font::Mono, Color::hex(0xf8fafc));
        let bw = (lens.w - 98.0).max(20.0);
        ui.canvas.fill_round_rect(Rect::new(lens.x + 62.0, py + 5.0, bw, 7.0), 3.5, Color::rgba(255, 255, 255, 0.08));
        ui.canvas.fill_round_rect(Rect::new(lens.x + 62.0, py + 5.0, (bw * prob).max(4.0), 7.0), 3.5, Color::hex(0xc084fc));
        ui.label_right(Rect::new(lens.right() - 34.0, py, 26.0, 18.0), &format!("{:.0}%", prob * 100.0), 9.5, Font::Mono, Color::hex(0xcbd5e1));
    }

    // Equation banner card below Logit Lens.
    let eq = Rect::new(right_x, lens.bottom() + 10.0, right_w, (heat.bottom() - lens.bottom() - 10.0).max(34.0));
    ui.canvas.fill_round_rect(eq, 9.0, Color::rgba(88, 28, 135, 0.24));
    ui.canvas.stroke_round_rect(eq, 9.0, 1.0, Color::rgba(192, 132, 252, 0.42));
    ui.label_center(eq, "softmax(QKᵀ / √dₖ) · V", 11.5, Font::Mono, Color::hex(0xf5d0fe));
}

// =================================================================================================
// Scene 4 — 3-D Walk-Inside World, MRI Weight Slice & WebXR: Interactive Orbitable 3-D Neural Tower
// =================================================================================================

fn draw_scene_3d(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    // Interactive drag-to-orbit on the stage!
    if ui.hover(r) {
        ui.set_cursor(Cursor::Grab);
        if ui.input.pressed {
            tour.dragging_3d = true;
            tour.drag_last = ui.input.mouse;
        }
    }
    if tour.dragging_3d {
        if ui.input.down {
            let dx = ui.input.mouse.0 - tour.drag_last.0;
            let dy = ui.input.mouse.1 - tour.drag_last.1;
            tour.yaw += dx * 0.012;
            tour.pitch = (tour.pitch + dy * 0.008).clamp(-0.65, 0.85);
            tour.drag_last = ui.input.mouse;
        } else {
            tour.dragging_3d = false;
        }
    }

    let cx = r.x + r.w * 0.46;
    let cy = r.y + r.h * 0.52;
    let fov = r.w.min(r.h) * 1.45;
    let (cyaw, syaw) = (tour.yaw.cos(), tour.yaw.sin());
    let (cpit, spit) = (tour.pitch.cos(), tour.pitch.sin());
    let project = |x: f32, y: f32, z: f32| -> (f32, f32, f32) {
        let rx = x * cyaw - z * syaw;
        let rz = x * syaw + z * cyaw;
        let ry = y * cpit - rz * spit;
        let rz2 = y * spit + rz * cpit + 4.4;
        let s = fov / rz2.max(1.0);
        (cx + rx * s, cy - ry * s, rz2)
    };

    // 5 stacked 3-D neural slabs (Embed, Attention, FFN, MoE, LM Head).
    let slabs: [(&str, f32, Color); 5] = [
        ("Embed", -0.84, Color::hex(0x38bdf8)),
        ("Attention", -0.42, Color::hex(0x818cf8)),
        ("MLP / FFN", 0.00, Color::hex(0xa855f7)),
        ("MoE", 0.42, Color::hex(0x2dd4bf)),
        ("LM Head", 0.84, Color::hex(0xf472b6)),
    ];

    // Draw vertical glowing data-flow rails between corners.
    let half = 0.72;
    let corners = [(-half, -half), (half, -half), (half, half), (-half, half)];
    for &(kx, kz) in &corners {
        let a = project(kx, -0.84, kz);
        let b = project(kx, 0.84, kz);
        ui.canvas.line(a.0, a.1, b.0, b.1, 1.0, Color::rgba(148, 184, 255, 0.22));
    }

    // Draw each 3-D slab wireframe + pulsing interior neuron nodes.
    let scan_y = lerp(-0.92, 0.92, pulse(t, 3.6));
    for (si, (name, y, col)) in slabs.iter().enumerate() {
        let near_scan = (1.0 - (y - scan_y).abs() * 2.4).clamp(0.0, 1.0);
        let p: Vec<(f32, f32)> = corners.iter().map(|&(kx, kz)| {
            let q = project(kx, *y, kz);
            (q.0, q.1)
        }).collect();
        for edge in 0..4 {
            let a = p[edge];
            let b = p[(edge + 1) % 4];
            ui.canvas.line(a.0, a.1, b.0, b.1, 1.2 + near_scan * 1.4, col.with_alpha(0.55 + near_scan * 0.42));
        }
        // Interior grid neurons.
        for gx in -1..=1 {
            for gz in -1..=1 {
                let (nx, ny, nz) = project(gx as f32 * 0.42, *y, gz as f32 * 0.42);
                let sz = (12.0 / nz).clamp(1.8, 4.2) * (1.0 + near_scan * 0.45);
                ui.canvas.fill_circle(nx, ny, sz, col.with_alpha(0.45 + near_scan * 0.55));
            }
        }
        // Clean right-side floating callout aligned with the slab height, outside the wireframe.
        let edge_x = p.iter().map(|q| q.0).fold(f32::NEG_INFINITY, f32::max);
        let edge_y = project(0.0, *y, 0.0).1;
        let lx = (edge_x + 18.0).min(r.right() - 82.0);
        if lx > edge_x + 4.0 {
            ui.canvas.line(edge_x + 3.0, edge_y, lx - 4.0, edge_y, 1.0, col.with_alpha(0.35 + near_scan * 0.45));
            ui.label(Rect::new(lx, edge_y - 8.0, 80.0, 16.0), name, 10.5, if near_scan > 0.3 { Font::Bold } else { Font::Medium }, col.with_alpha(0.75 + near_scan * 0.25));
        }
        let _ = si;
    }

    // Animated MRI laser scan plane sweeping vertically through the 3-D tower.
    let mh = half * 1.15;
    let mri_pts: Vec<(f32, f32)> = [(-mh, -mh), (mh, -mh), (mh, mh), (-mh, mh)]
        .iter()
        .map(|&(kx, kz)| {
            let q = project(kx, scan_y, kz);
            (q.0, q.1)
        })
        .collect();
    for e in 0..4 {
        let a = mri_pts[e];
        let b = mri_pts[(e + 1) % 4];
        ui.canvas.line(a.0, a.1, b.0, b.1, 2.0, Color::rgba(34, 211, 238, 0.85));
    }

    // WebXR VR status pill in the bottom-left corner of the stage.
    let xr_lbl = tr("MRI Scan · WebXR Ready");
    let xr_w = (ui.text_width(&xr_lbl, 10.0, Font::Medium) + 32.0).clamp(136.0, (r.w - 28.0).max(136.0));
    let xr_r = Rect::new(r.x + 14.0, r.bottom() - 32.0, xr_w, 22.0);
    ui.canvas.fill_round_rect(xr_r, 11.0, Color::rgba(15, 23, 42, 0.84));
    ui.canvas.stroke_round_rect(xr_r, 11.0, 1.0, Color::rgba(99, 102, 241, 0.48));
    ui.canvas.fill_circle(xr_r.x + 11.0, xr_r.y + 11.0, 3.2, Color::hex(0x22d3ee).with_alpha(0.55 + 0.45 * pulse(t, 1.4)));
    ui.label(Rect::new(xr_r.x + 20.0, xr_r.y, xr_r.w - 24.0, xr_r.h), &xr_lbl, 10.0, Font::Medium, Color::hex(0xe2e8f0));
}

// =================================================================================================
// Scene 5 — 1,041+ Interactive Algorithms + AlphaFold 3-D Protein & CellGemma Lab
// =================================================================================================

fn draw_scene_science(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    // Interactive lab mode toggle pills top-left.
    let modes = [(mark("Algorithms (1,041)"), 0usize), (mark("AlphaFold & Bio"), 1usize)];
    let mut mx = r.x + 14.0;
    for (lbl_k, idx) in modes {
        let lbl = tr(lbl_k);
        let w = ui.text_width(&lbl, 10.5, Font::Bold) + 20.0;
        let br = Rect::new(mx, r.y + 10.0, w, 22.0);
        let active = tour.lab_mode == idx;
        if ui.hover(br) {
            ui.set_cursor(Cursor::Hand);
        }
        if ui.clicked(br) {
            tour.lab_mode = idx;
        }
        let col = if idx == 0 { Color::hex(0x14b8a6) } else { Color::hex(0x38bdf8) };
        ui.canvas.fill_round_rect(br, 11.0, if active { col.with_alpha(0.28) } else { Color::rgba(15, 23, 42, 0.80) });
        ui.canvas.stroke_round_rect(br, 11.0, 1.0, col.with_alpha(if active { 0.9 } else { 0.25 }));
        ui.label_center(br, &lbl, 10.5, Font::Medium, Color::hex(if active { 0xf8fafc } else { 0x94a3b8 }));
        mx += w + 8.0;
    }

    let body = r.pad(16.0, 42.0, 16.0, 14.0);
    if tour.lab_mode == 0 {
        // Animated Quicksort / Mergesort bars + Complexity curve.
        let left = Rect::new(body.x, body.y, body.w * 0.58, body.h);
        let right = Rect::new(left.right() + 14.0, body.y, (body.w - left.w - 14.0).max(96.0), body.h);

        let n = 18usize;
        let progress = ease(Ease::InOutCubic, looped(t, 4.5));
        let pivot = ((progress * n as f32) as usize).min(n - 1);
        let bar_w = (left.w - (n as f32 - 1.0) * 3.0) / n as f32;
        for i in 0..n {
            let unsorted = hash01(i as u32 + 3, 19);
            let sorted = (i + 1) as f32 / n as f32;
            let k = phase(progress, (i as f32 / n as f32) * 0.55, 0.45, Ease::OutBack);
            let val = lerp(unsorted, sorted, k).clamp(0.12, 1.0);
            let bh = val * (left.h - 24.0);
            let bx = left.x + i as f32 * (bar_w + 3.0);
            let by = left.bottom() - bh;
            let col = if i == pivot {
                Color::hex(0xf59e0b)
            } else if i < pivot {
                Color::hex(0x14b8a6)
            } else {
                Color::hex(0x38bdf8).with_alpha(0.65)
            };
            ui.canvas.fill_round_rect(Rect::new(bx, by, bar_w.max(3.0), bh), 3.0, col);
        }
        ui.label(Rect::new(left.x, left.y, left.w, 16.0), &tr("Live Sort & Graph Visualiser"), 10.5, Font::Bold, Color::hex(0x5eead4));

        // Complexity curve box on the right.
        ui.canvas.fill_round_rect(right, 9.0, Color::rgba(15, 23, 42, 0.85));
        ui.canvas.stroke_round_rect(right, 9.0, 1.0, Color::rgba(45, 212, 191, 0.25));
        ui.label(Rect::new(right.x + 10.0, right.y + 6.0, right.w - 20.0, 16.0), &tr("Complexity Curves"), 10.5, Font::Bold, Color::hex(0xf8fafc));
        let plot = right.pad(12.0, 28.0, 12.0, 16.0);
        let mut n2_pts = Vec::with_capacity(20);
        let mut nlog_pts = Vec::with_capacity(20);
        for i in 0..20 {
            let f = i as f32 / 19.0;
            let px = plot.x + f * plot.w;
            n2_pts.push((px, plot.bottom() - (f * f) * plot.h));
            nlog_pts.push((px, plot.bottom() - (f * (1.0 + f * 3.0).ln() / (4.0f32).ln()) * plot.h * 0.52));
        }
        ui.canvas.polyline(&n2_pts, 1.6, Color::hex(0xf43f5e).with_alpha(0.7));
        ui.canvas.polyline(&nlog_pts, 2.2, Color::hex(0x2dd4bf));
        let dot_k = looped(t, 3.2);
        let (dx, dy) = Path::new(nlog_pts).at(dot_k);
        ui.canvas.fill_circle(dx, dy, 3.8, Color::hex(0x5eead4));
        ui.label(Rect::new(plot.x, plot.y, plot.w, 14.0), "O(n²) vs O(n log n)", 9.5, Font::Mono, Color::hex(0x94a3b8));
    } else {
        // AlphaFold 3-D pLDDT-colored protein helix + CellGemma gene perturbation vectors.
        let left = Rect::new(body.x, body.y, body.w * 0.56, body.h);
        let right = Rect::new(left.right() + 14.0, body.y, (body.w - left.w - 14.0).max(106.0), body.h);

        let cy = left.y + left.h * 0.54;
        let residues = 28usize;
        let mut backbone = Vec::with_capacity(residues);
        for i in 0..residues {
            let f = i as f32 / (residues - 1) as f32;
            let ang = f * TAU * 3.2 + t * 1.4;
            let x = left.x + 14.0 + f * (left.w - 28.0);
            let y = cy + ang.sin() * (left.h * 0.28);
            let z = ang.cos();
            backbone.push((x, y, z, i));
        }
        for w in backbone.windows(2) {
            let plddt = 0.5 + 0.5 * (w[0].3 as f32 * 0.35).cos();
            let col = if plddt > 0.75 { Color::hex(0x2563eb) } else if plddt > 0.45 { Color::hex(0x38bdf8) } else { Color::hex(0xfacc15) };
            ui.canvas.line(w[0].0, w[0].1, w[1].0, w[1].1, 3.0, col.with_alpha(0.85));
        }
        for &(x, y, z, i) in &backbone {
            let plddt = 0.5 + 0.5 * (i as f32 * 0.35).cos();
            let col = if plddt > 0.75 { Color::hex(0x3b82f6) } else if plddt > 0.45 { Color::hex(0x38bdf8) } else { Color::hex(0xfacc15) };
            ui.canvas.fill_circle(x, y, 3.6 + (z + 1.0) * 1.5, col);
        }
        ui.label(Rect::new(left.x, left.y, left.w, 16.0), &tr("AlphaFold 3-D Structure · pLDDT"), 10.5, Font::Bold, Color::hex(0x7dd3fc));

        // CellGemma perturbation card on right.
        ui.canvas.fill_round_rect(right, 9.0, Color::rgba(15, 23, 42, 0.85));
        ui.canvas.stroke_round_rect(right, 9.0, 1.0, Color::rgba(56, 189, 248, 0.3));
        ui.label(Rect::new(right.x + 10.0, right.y + 6.0, right.w - 20.0, 16.0), &tr("CellGemma Perturb"), 10.5, Font::Bold, Color::hex(0xf8fafc));
        let genes = [("+TP53", 0.82, true), ("−MYC", 0.71, false), ("+SOX2", 0.54, true), ("−CDK2", 0.43, false)];
        let rh = ((right.h - 32.0) / 4.0).clamp(18.0, 28.0);
        for (i, (g, mag, up)) in genes.iter().enumerate() {
            let gy = right.y + 28.0 + i as f32 * rh;
            let anim = mag * (0.78 + 0.22 * pulse(t + i as f32 * 0.4, 2.2));
            let col = if *up { Color::hex(0x22c55e) } else { Color::hex(0xf43f5e) };
            ui.label(Rect::new(right.x + 10.0, gy, 48.0, rh), g, 10.0, Font::Mono, col);
            let bw = (right.w - 70.0).max(20.0);
            ui.canvas.fill_round_rect(Rect::new(right.x + 60.0, gy + rh * 0.3, bw, 7.0), 3.5, Color::rgba(255, 255, 255, 0.08));
            ui.canvas.fill_round_rect(Rect::new(right.x + 60.0, gy + rh * 0.3, bw * anim, 7.0), 3.5, col);
        }
    }
}

// =================================================================================================
// Scene 6 — Train, Fine-Tune & Quantise: Loss Landscape + Interactive Precision Grid
// =================================================================================================

fn draw_scene_train_quant(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    let pad = 16.0;
    let left_w = (r.w * 0.48).max(150.0);
    let left = Rect::new(r.x + pad, r.y + 36.0, left_w - pad, r.h - 50.0);
    let right = Rect::new(left.right() + 14.0, r.y + 36.0, (r.right() - left.right() - pad - 14.0).max(130.0), r.h - 50.0);

    // Left: Loss Landscape curve with rolling gradient-descent orb.
    ui.canvas.fill_round_rect(left, 10.0, Color::rgba(15, 23, 42, 0.84));
    ui.canvas.stroke_round_rect(left, 10.0, 1.0, Color::rgba(245, 158, 11, 0.28));
    ui.label(Rect::new(left.x + 10.0, left.y + 7.0, left.w - 20.0, 16.0), &tr("LoRA Fine-Tune Loss"), 10.5, Font::Bold, Color::hex(0xfbbf24));

    let plot = left.pad(12.0, 28.0, 12.0, 24.0);
    let mut curve = Vec::with_capacity(32);
    for i in 0..32 {
        let f = i as f32 / 31.0;
        let loss = (-3.2 * f).exp() * 0.85 + 0.10 + 0.04 * (f * 14.0).sin() * (1.0 - f);
        curve.push((plot.x + f * plot.w, plot.bottom() - loss.clamp(0.05, 0.96) * plot.h));
    }
    ui.canvas.polyline(&curve, 2.2, Color::hex(0xf59e0b));
    let k = ease(Ease::OutCubic, looped(t, 4.2));
    let path = Path::new(curve);
    let (bx, by) = path.at(k);
    ui.canvas.fill_circle(bx, by, 7.0, Color::rgba(251, 191, 36, 0.28));
    ui.canvas.fill_circle(bx, by, 3.8, Color::hex(0xfde68a));
    let cur_loss = lerp(2.42, 0.34, k);
    ui.label(Rect::new(left.x + 10.0, left.bottom() - 20.0, left.w - 20.0, 16.0), &trf("Loss: {}  ·  LoRA r=16", &[&format!("{cur_loss:.2}")]), 10.0, Font::Mono, Color::hex(0xfde68a));

    // Right: Interactive Quantisation Picker (BF16 / Q8_0 / Q4_K / 2-bit) + animated VRAM bar.
    ui.canvas.fill_round_rect(right, 10.0, Color::rgba(15, 23, 42, 0.84));
    ui.canvas.stroke_round_rect(right, 10.0, 1.0, Color::rgba(245, 158, 11, 0.28));
    let tiers: [(&str, f32, &str, Color); 4] = [
        ("BF16", 1.00, "14.0 GB", Color::hex(0x38bdf8)),
        ("Q8_0", 0.54, "7.5 GB", Color::hex(0x818cf8)),
        ("Q4_K", 0.29, "4.1 GB", Color::hex(0x22c55e)),
        ("2-bit", 0.16, "2.2 GB", Color::hex(0xf59e0b)),
    ];
    let pw = ((right.w - 20.0 - 12.0) / 4.0).max(28.0);
    for (i, (lbl, _, _, col)) in tiers.iter().enumerate() {
        let br = Rect::new(right.x + 10.0 + i as f32 * (pw + 4.0), right.y + 8.0, pw, 22.0);
        let active = tour.quant_tier == i;
        if ui.hover(br) {
            ui.set_cursor(Cursor::Hand);
        }
        if ui.clicked(br) {
            tour.quant_tier = i;
        }
        ui.canvas.fill_round_rect(br, 6.0, if active { col.with_alpha(0.30) } else { Color::rgba(255, 255, 255, 0.06) });
        ui.canvas.stroke_round_rect(br, 6.0, 1.0, col.with_alpha(if active { 0.95 } else { 0.25 }));
        ui.label_center(br, lbl, 9.5, Font::Bold, Color::hex(if active { 0xf8fafc } else { 0x94a3b8 }));
    }

    let (_, ratio, gb, col) = tiers[tour.quant_tier];
    // Animated weight quantisation grid showing discrete bit levels.
    let grid = Rect::new(right.x + 12.0, right.y + 38.0, right.w - 24.0, (right.h - 82.0).max(32.0));
    let cols = 8usize;
    let rows = 3usize;
    let cw = grid.w / cols as f32;
    let ch = grid.h / rows as f32;
    let levels = match tour.quant_tier {
        0 => 32.0,
        1 => 16.0,
        2 => 6.0,
        _ => 3.0,
    };
    for rr in 0..rows {
        for cc in 0..cols {
            let raw = hash01(cc as u32 + 5, rr as u32 + 11);
            let q = (raw * levels).round() / levels;
            let cell = Rect::new(grid.x + cc as f32 * cw + 2.0, grid.y + rr as f32 * ch + 2.0, (cw - 4.0).max(2.0), (ch - 4.0).max(2.0));
            ui.canvas.fill_round_rect(cell, 3.0, col.with_alpha(0.18 + 0.72 * q));
        }
    }

    // VRAM footprint gauge at bottom of right card.
    let vy = right.bottom() - 34.0;
    ui.label(Rect::new(right.x + 12.0, vy, right.w - 24.0, 14.0), &trf("Model size: {}", &[&gb]), 10.0, Font::Bold, col);
    let bw = (right.w - 24.0).max(40.0);
    ui.canvas.fill_round_rect(Rect::new(right.x + 12.0, vy + 16.0, bw, 9.0), 4.5, Color::rgba(255, 255, 255, 0.10));
    ui.canvas.fill_round_rect(Rect::new(right.x + 12.0, vy + 16.0, bw * ratio, 9.0), 4.5, col);
}

// =================================================================================================
// Scene 7 — Connected Studio: Ask AI, Local OpenAI API, MCP Server & 25 Languages / RTL
// =================================================================================================

fn draw_scene_connected(ui: &mut Ui, r: Rect, tour: &mut Tour) {
    let t = tour.elapsed;
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.50;
    let dx = (r.w * 0.33).min(210.0);
    let dy = (r.h * 0.27).min(66.0);

    let endpoints: [(String, String, (f32, f32), Color); 4] = [
        (crate::lang::shortcuts(&tr("Ask AI (⌘J)")), tr("View-aware assistant"), (cx - dx, cy - dy), Color::hex(0xf472b6)),
        ("OpenAI /v1 API".into(), "POST /v1/chat/completions".into(), (cx + dx, cy - dy), Color::hex(0x38bdf8)),
        (tr("MCP Server"), tr("Claude & agent tools"), (cx - dx, cy + dy), Color::hex(0xa855f7)),
        (tr("25 Languages"), tr("Native RTL · العربية"), (cx + dx, cy + dy), Color::hex(0x2dd4bf)),
    ];

    let mut hovered = None;
    let card_widths: Vec<f32> = endpoints
        .iter()
        .map(|(title, sub, _, _)| {
            let tw = ui.text_width(title, 11.0, Font::Bold);
            let sw = ui.text_width(sub, 9.5, Font::Regular);
            (tw.max(sw) + 26.0).clamp(124.0, 188.0)
        })
        .collect();
    for (i, (_, _, (ex, ey), _)) in endpoints.iter().enumerate() {
        let w = card_widths[i];
        let er = Rect::new(ex - w / 2.0, ey - 19.0, w, 38.0);
        if ui.hover(er) {
            hovered = Some(i);
            ui.set_cursor(Cursor::Hand);
        }
    }

    // Bidirectional particle channels connecting ModelDive Hub to each endpoint.
    for (i, (_, _, (ex, ey), col)) in endpoints.iter().enumerate() {
        let hot = hovered == Some(i);
        let ctrl = ((cx + ex) * 0.5, cy);
        let pts = motion::bezier((cx, cy), ctrl, (*ex, *ey), 18);
        ui.canvas.polyline(&pts, if hot { 2.4 } else { 1.3 }, col.with_alpha(if hot { 0.85 } else { 0.35 }));
        let path = Path::new(pts);
        motion::particles(ui.canvas, &path, t + i as f32 * 0.25, if hot { 4 } else { 2 }, if hot { 0.85 } else { 0.45 }, if hot { 3.4 } else { 2.5 }, *col);
    }

    // Center hub pill.
    let hub = Rect::new(cx - 64.0, cy - 20.0, 128.0, 40.0);
    let p = pulse(t, 2.2);
    ui.canvas.fill_round_rect(hub.inset(-4.0 - p * 3.0), 14.0, Color::rgba(236, 72, 153, 0.14));
    ui.canvas.fill_round_rect(hub, 12.0, Color::hex(0x0f172a));
    ui.canvas.stroke_round_rect(hub, 12.0, 1.5, Color::rgba(244, 114, 182, 0.75));
    ui.label_center(hub, "ModelDive Hub", 12.0, Font::Bold, Color::hex(0xf8fafc));

    // Endpoint cards.
    for (i, (title, sub, (ex, ey), col)) in endpoints.iter().enumerate() {
        let hot = hovered == Some(i);
        let w = card_widths[i];
        let er = Rect::new(ex - w / 2.0, ey - 19.0, w, 38.0);
        ui.canvas.fill_round_rect(er, 10.0, if hot { col.with_alpha(0.24) } else { Color::rgba(15, 23, 42, 0.90) });
        ui.canvas.stroke_round_rect(er, 10.0, if hot { 1.6 } else { 1.0 }, col.with_alpha(if hot { 0.95 } else { 0.45 }));
        ui.label_center(Rect::new(er.x + 4.0, er.y + 3.0, er.w - 8.0, 17.0), title, 11.0, Font::Bold, Color::hex(0xf8fafc));
        ui.label_center(Rect::new(er.x + 4.0, er.y + 19.0, er.w - 8.0, 15.0), sub, 9.5, Font::Regular, Color::hex(0x94a3b8));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::{Canvas, Input, Text, Theme, UiState};

    #[test]
    fn tour_navigation_and_bounds() {
        let mut t = Tour::default();
        assert!(!t.open);
        t.show(0);
        assert!(t.open);
        assert_eq!(t.step, 0);
        assert!(!t.prev());
        for expected in 1..CHAPTERS {
            assert!(t.next());
            assert_eq!(t.step, expected);
        }
        assert!(!t.next());
        assert_eq!(t.step, CHAPTERS - 1);
        t.show(99);
        assert_eq!(t.step, CHAPTERS - 1);
        t.replay();
        assert_eq!(t.elapsed, 0.0);
        t.close();
        assert!(!t.open);
    }

    #[test]
    fn tour_renders_all_chapters_across_sizes_themes_and_rtl() {
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        let mut text = Text::new();
        let mut state = UiState::default();
        for &(w, h) in &[(680usize, 500usize), (1280usize, 820usize)] {
            for &dark in &[false, true] {
                for &rtl in &[false, true] {
                    state.rtl = rtl;
                    let theme = if dark { Theme::dark() } else { Theme::light() };
                    for step in 0..CHAPTERS {
                        studio.open_tour(step);
                        let mut canvas = Canvas::new(w, h, 1.0);
                        let input = Input { time: 2.5 + step as f64 * 0.3, ..Default::default() };
                        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
                        let all = Rect::new(0.0, 0.0, w as f32, h as f32);
                        studio.tour_frame(&mut ui, all, false);
                        assert!(studio.tour.open);
                    }
                }
            }
        }
    }

    #[test]
    fn tour_keyboard_navigation_and_escape() {
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        studio.open_tour(0);
        let mut text = Text::new();
        let mut state = UiState::default();
        let theme = Theme::dark();
        let mut canvas = Canvas::new(960, 640, 1.0);
        let all = Rect::new(0.0, 0.0, 960.0, 640.0);

        // Right arrow advances to chapter 1.
        let input = Input { keys: vec![Key::Right], time: 1.0, ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
        studio.tour_frame(&mut ui, all, false);
        assert_eq!(studio.tour.step, 1);

        // Pressing '5' jumps to chapter 4 (0-indexed).
        let input = Input { text: "5".into(), time: 2.0, ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
        studio.tour_frame(&mut ui, all, false);
        assert_eq!(studio.tour.step, 4);

        // Escape closes and marks `tour_seen = true`.
        let input = Input { keys: vec![Key::Escape], time: 3.0, ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &input, state: &mut state, blocked: None };
        studio.tour_frame(&mut ui, all, true);
        assert!(!studio.tour.open);
        assert!(studio.ctx.settings.tour_seen);
    }

    #[test]
    fn tour_try_actions_reference_real_views() {
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
        let studio = Studio::new(None);
        let names = studio.view_names();
        let mut tour = Tour::default();
        for step in 0..CHAPTERS {
            for lab in 0..=1 {
                tour.step = step;
                tour.lab_mode = lab;
                if let Some(Action::Go(view)) = tour.try_action() {
                    assert!(
                        names.iter().any(|n| n.eq_ignore_ascii_case(view)),
                        "Tour step {step} (lab={lab}) points to unknown view {view:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn first_run_tour_starts_after_intro_and_not_in_headless_new() {
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        studio.ctx.settings.onboarding_done = true;
        studio.ctx.settings.tour_seen = false;
        studio.ctx.settings.assistant_welcomed = true; // Must still show tour to onboarded users who haven't seen tour.
        assert!(!studio.tour.open, "Studio::new must never auto-open tour or mutate tour_seen");

        // Ensure first-run isn't blocked by other tests setting MODELDIVE_FIRST_RUN=0.
        let prev = std::env::var("MODELDIVE_FIRST_RUN").ok();
        std::env::remove_var("MODELDIVE_FIRST_RUN");
        studio.prepare_desktop_launch();
        if let Some(v) = prev {
            std::env::set_var("MODELDIVE_FIRST_RUN", v);
        }

        assert!(studio.intro.active, "Desktop launch plays branded intro first");
        assert!(!studio.tour.open, "Tour waits cleanly until intro finishes");

        let mut canvas = Canvas::new(1280, 800, 1.0);
        let mut text = Text::new();
        let mut state = UiState::default();
        let theme = Theme::dark();

        // Start intro at t=0, then jump past intro duration so it dissolves completely.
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

        // Closing the tour via Escape marks `tour_seen = true` so subsequent launches don't repeat.
        let esc = Input { keys: vec![Key::Escape], time: 5.5, ..Default::default() };
        let mut ui = Ui { canvas: &mut canvas, text: &mut text, theme: &theme, input: &esc, state: &mut state, blocked: None };
        modeldive_ui::App::frame(&mut studio, &mut ui);
        ui.finish();
        assert!(!studio.tour.open);
        assert!(studio.ctx.settings.tour_seen, "Marked seen once closed/completed");

        // Subsequent launch does NOT re-open the tour automatically.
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
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
        let mut studio = Studio::new(None);
        studio.in_snapshot = true;
        let mut state = UiState::default();

        // Frame 1: render shell and locate the Topbar Tour button via a11y tree.
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
        let tour_btn = state
            .a11y_tree
            .iter()
            .find(|n| n.label == "Take the interactive app tour")
            .expect("Topbar Tour button must exist")
            .rect;

        // Frame 2: click the Topbar Tour button (y ~ 26, outside centered card y ~ 100).
        // Regression guard: tour_frame() runs later on the SAME frame and MUST NOT self-dismiss!
        let cx = tour_btn.x + tour_btn.w * 0.5;
        let cy = tour_btn.y + tour_btn.h * 0.5;
        let press = Input { mouse: (cx, cy), pressed: true, down: true, time: 1.0, ..Default::default() };
        let release = Input { mouse: (cx, cy), released: true, down: false, time: 1.05, ..Default::default() };
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[press, release], &mut state);
        assert!(studio.tour.open, "Clicking Topbar Tour must open and STAY open (never same-frame self-dismiss)");
        assert!(state.modal_active, "modal_active must be true while Tour is open so Wayland CSD never steals clicks");

        // Frame 3: clicking outside the card on a SUBSEQUENT frame dismisses cleanly.
        let outside = Input { mouse: (10.0, 10.0), pressed: true, down: true, time: 1.5, ..Default::default() };
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[outside], &mut state);
        assert!(!studio.tour.open, "Clicking outside on a subsequent frame dismisses Tour");
    }

    #[test]
    fn tour_handles_linux_tiling_wm_tiny_panes_fractional_dpi_and_reduced_motion() {
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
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
        studio.ctx.settings.tour_seen = false;
        assert!(!studio.onboarding.open, "Studio::new must never auto-open onboarding");

        let prev = std::env::var("MODELDIVE_FIRST_RUN").ok();
        std::env::remove_var("MODELDIVE_FIRST_RUN");
        studio.prepare_desktop_launch();
        if let Some(v) = prev {
            std::env::set_var("MODELDIVE_FIRST_RUN", v);
        }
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

        // Step through 4-step customisation onboarding: pick Beginner + LearnAi modules, stay in Simple layout, confirm.
        studio.onboarding.set_experience(Experience::Beginner);
        assert!(!studio.onboarding.advanced, "Beginner defaults to Simple layout");
        studio.onboarding.go_step(1);
        studio.onboarding.apply_goal_preset(UserGoal::LearnAi);
        studio.onboarding.go_step(2);
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[Input { time: 5.5, ..Default::default() }], &mut state);
        assert!(studio.onboarding.open);
        studio.onboarding.go_step(crate::shell::onboarding::STEPS - 1);
        let _ = modeldive_ui::render_offscreen_with(&mut studio, 1280.0, 820.0, 1.0, false, &[Input { time: 5.8, ..Default::default() }], &mut state);
        assert!(studio.onboarding.open);

        // Press Enter on the final step -> applies customisation, closes onboarding, opens Tutorial/Demo.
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
