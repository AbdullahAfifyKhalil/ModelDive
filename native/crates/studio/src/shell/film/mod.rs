//! The introduction film: about a minute and a half that shows what the app is for, drawn live by
//! the app's own canvas, so it is sharp in any window. `script` holds the lines and the timing,
//! `forms` the dots, `scenes` the picture, `synth` the music, `narration` the voice.
//!
//! It plays once, after the logo of the first launch and before the setup. From then on it only
//! plays when asked for: from Home, About or the command palette.

pub mod adpcm;
pub mod export;
pub mod forms;
pub mod narration;
pub mod scenes;
pub mod script;
pub mod stage;
pub mod synth;
#[cfg(test)]
mod tests;

use std::process::{Child, Stdio};

use modeldive_ui::a11y::Role;
use modeldive_ui::audio::Player;
use modeldive_ui::canvas::{Color, Grabbed, Rect};
use modeldive_ui::motion::{phase, Ease};
use modeldive_ui::{Cursor, Font, Key, Ui};

use crate::lang::{mark, tr, tr_s, trf};
use narration::{Prep, Track};
use scenes::{Layout, Show};
use script::{Plan, CHAPTERS};
use stage::{smooth, Pal, Words};

/// The film waits this long for its sound before it goes on without it.
const WAIT_SECS: f32 = 5.0;
const EXIT_SECS: f32 = 0.38;

thread_local! {
    static REQUEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ask for the film on the next frame (Home and About use this).
pub fn request_play() {
    REQUEST.with(|c| c.set(true));
}
pub(crate) fn take_play() -> bool {
    REQUEST.with(|c| c.replace(false))
}

/// What the sound comes out of.
enum Output {
    /// No sound, or none yet: the film keeps its own time.
    Silent,
    Player(Player),
    /// Where the system's sound could not be opened: a player program, started again from the
    /// right place after a pause.
    Process { track: std::path::PathBuf, child: Option<Child> },
}

pub struct Film {
    pub active: bool,
    show: Option<Show>,
    /// The second of the film, and time that also runs while it waits for the sound.
    t: f32,
    amb: f32,
    last: Option<f64>,
    waited: f32,
    running: bool,
    pub paused: bool,
    pub muted: bool,
    pub captions: bool,
    prep: Option<Prep>,
    /// A voice that came after the film had begun: it joins at the next line.
    late: Option<Box<(Track, Option<Player>)>>,
    out: Output,
    leaving: Option<f64>,
    frozen: bool,
    /// Never make or open sound (tests, snapshots, export).
    quiet: bool,
    /// Only the picture, without buttons (the exported film).
    pub bare: bool,
    mouse: (f32, f32),
    moved: f64,
    /// A short dip after a jump to another chapter.
    jumped: f32,
    still: (usize, f64),
    under: Option<Grabbed>,
    /// The size of the logo that was made ready for the end.
    warmed: f32,
    /// Where the words of the last frame are.
    pub words: Words,
}

impl Default for Film {
    fn default() -> Self {
        Film {
            active: false,
            show: None,
            t: 0.0,
            amb: 0.0,
            last: None,
            waited: 0.0,
            running: false,
            paused: false,
            muted: false,
            captions: true,
            prep: None,
            late: None,
            out: Output::Silent,
            leaving: None,
            frozen: false,
            quiet: cfg!(test),
            bare: false,
            mouse: (-1.0, -1.0),
            moved: -10.0,
            jumped: 1.0,
            still: (usize::MAX, 0.0),
            under: None,
            warmed: 0.0,
            words: Words::default(),
        }
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if let Output::Process { child: Some(c), .. } = self {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Film {
    /// Start making the sound early, while the logo plays.
    pub fn prepare(&mut self) {
        if self.prep.is_none() && !self.quiet {
            self.prep = Some(narration::prepare(true));
        }
    }

    pub fn play(&mut self) {
        let (prep, captions, quiet) = (self.prep.take(), self.captions, self.quiet);
        self.silence();
        *self = Film { active: true, prep, captions, quiet, ..Film::default() };
        self.prepare();
    }

    /// Hold the film at one moment, without sound (snapshots and tests).
    pub fn freeze_at(&mut self, seconds: f32) {
        self.silence();
        *self = Film { active: true, frozen: true, quiet: true, running: true, t: seconds, amb: seconds, ..Film::default() };
    }

    /// Move a held film to another moment.
    pub fn hold(&mut self, seconds: f32) {
        (self.t, self.amb) = (seconds, seconds);
    }

    /// Draw with this timing instead of working it out from the texts (for the export).
    pub fn set_plan(&mut self, plan: Plan) {
        self.show = Some(Show::new(plan));
    }

    pub fn is_opaque(&self) -> bool {
        self.active && self.leaving.is_none()
    }
    pub fn is_animating(&self) -> bool {
        self.active && !self.frozen && !self.paused
    }
    pub fn seconds(&self) -> f32 {
        self.t
    }
    pub fn length(&self) -> f32 {
        self.show.as_ref().map_or(0.0, |s| s.plan.total)
    }

    /// End the sound and everything that is making it.
    fn silence(&mut self) {
        self.prep = None;
        self.late = None;
        self.out = Output::Silent;
    }

    pub fn dismiss(&mut self, now: f64) {
        if self.active && self.leaving.is_none() {
            self.silence();
            self.leaving = Some(now);
        }
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        if self.paused {
            self.hush();
        } else {
            self.sound_from(self.t);
        }
    }

    pub fn toggle_mute(&mut self) {
        self.muted = !self.muted;
        match &self.out {
            Output::Player(p) => p.mute(self.muted),
            Output::Process { .. } if self.muted => self.hush(),
            Output::Process { .. } => self.sound_from(self.t),
            Output::Silent => {}
        }
    }

    pub fn seek(&mut self, t: f32) {
        self.t = t.clamp(0.0, (self.length() - 0.05).max(0.0));
        self.jumped = 0.0;
        self.running = true;
        self.sound_from(self.t);
    }

    pub fn chapter(&self) -> usize {
        self.show.as_ref().map_or(0, |s| script::LINES[s.plan.beat_at(self.t)].chapter)
    }

    fn step_chapter(&mut self, by: i32) {
        let Some(show) = &self.show else { return };
        let c = self.chapter();
        let start = show.plan.chapter_start(c);
        // Back goes to the start of this chapter first, like every player.
        let to = if by < 0 && self.t > start + 1.5 { c } else { (c as i32 + by).clamp(0, CHAPTERS.len() as i32 - 1) as usize };
        let at = show.plan.chapter_start(to);
        self.seek(at);
    }

    fn hush(&mut self) {
        match &mut self.out {
            Output::Player(p) => p.pause(),
            Output::Process { child, .. } => {
                if let Some(mut c) = child.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
            Output::Silent => {}
        }
    }

    /// Let the sound go on from `t`, unless the film is paused.
    fn sound_from(&mut self, t: f32) {
        self.hush();
        if self.paused || !self.running {
            if let Output::Player(p) = &self.out {
                p.seek(t as f64);
            }
            return;
        }
        match &mut self.out {
            Output::Player(p) => {
                p.seek(t as f64);
                p.mute(self.muted);
                p.play();
            }
            Output::Process { track, child } if !self.muted => {
                // The rest of the sound as a file of its own, for programs that cannot seek.
                if let Ok(all) = std::fs::read(&*track) {
                    let skip = (44 + (t as f64 * synth::RATE as f64) as usize * 4).min(all.len());
                    let rest: Vec<i16> = all[skip..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
                    let file = track.with_file_name("rest.wav");
                    if modeldive_core::map::atomic_write(&file, &adpcm::wav(&rest, 2, synth::RATE)).is_ok() {
                        *child = crate::voice::player(&file).and_then(|mut c| c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok());
                    }
                }
            }
            _ => {}
        }
    }

    /// Take over a finished soundtrack at the same moment of the story.
    fn join(&mut self, track: Track, player: Option<Player>) {
        let to = match &self.show {
            Some(s) => s.plan.carry(self.t, &track.plan),
            None => self.t,
        };
        self.out = match (player, track.file) {
            (Some(p), _) => Output::Player(p),
            (None, Some(file)) => Output::Process { track: file, child: None },
            _ => Output::Silent,
        };
        self.show = Some(Show::new(track.plan));
        self.t = to;
        self.running = true;
        self.sound_from(to);
    }

    /// Move the film's clock by the time since the last frame, and keep it with the sound.
    fn tick(&mut self, now: f64) {
        let dt = self.last.map_or(0.0, |l| (now - l).clamp(0.0, 0.25) as f32);
        self.last = Some(now);
        self.jumped += dt;
        if let Output::Player(p) = &self.out {
            p.beat();
        }
        if self.frozen || self.paused {
            return;
        }
        self.amb += dt;
        if let Some(made) = self.prep.as_ref().and_then(Prep::poll) {
            self.prep = None;
            if self.running {
                self.late = Some(Box::new(made));
            } else {
                self.join(made.0, made.1);
            }
        }
        if !self.running {
            self.waited += dt;
            if self.prep.is_none() || self.waited > WAIT_SECS {
                self.running = true;
            }
            return;
        }
        let before = self.show.as_ref().map_or(0, |s| s.plan.beat_at(self.t));
        self.t += dt;
        if let Output::Player(p) = &self.out {
            // The sound leads. Small differences are taken back softly, so the picture never jerks.
            let off = p.position() as f32 - self.t;
            self.t += if off.abs() > 0.15 { off } else { off * (dt * 4.0).min(1.0) };
        }
        let after = self.show.as_ref().map_or(0, |s| s.plan.beat_at(self.t));
        if after != before {
            if let Some(made) = self.late.take() {
                self.join(made.0, made.1);
            }
        }
    }

    /// Draw the film over the whole window. False once it is over.
    pub fn draw(&mut self, ui: &mut Ui, all: Rect) -> bool {
        if !self.active {
            return false;
        }
        let now = ui.input.time;
        if self.show.is_none() {
            self.show = Some(Show::new(Plan::silent()));
        }
        self.tick(now);
        if self.running && !self.frozen && self.t >= self.length() {
            self.dismiss(now);
        }
        let gone = self.leaving.map_or(0.0, |at| ((now - at) as f32 / EXIT_SECS).clamp(0.0, 1.0));
        if gone >= 1.0 {
            self.active = false;
            self.show = None;
            self.under = None;
            return false;
        }
        // While it leaves, the window behind it is already drawn: keep that, and mix the two.
        let below = (gone > 0.0).then(|| ui.canvas.grab(all));
        let calm = ui.state.reduced_motion;
        let lay = Layout::new(all);
        self.words.placed.clear();
        let logo = Show::logo_places(&lay).0.w;
        if self.chapter() + 2 >= CHAPTERS.len() && self.warmed != logo {
            self.warmed = logo;
            super::intro::warm_logo(logo, ui.canvas.scale);
        }
        let mut show = self.show.take().unwrap_or_else(|| Show::new(Plan::silent()));
        if calm {
            self.draw_calm(ui, &lay, &show, now);
        } else {
            show.draw(ui, &mut self.words, &lay, self.t, self.amb, self.captions, 1.0);
        }
        let dip = 1.0 - smooth(self.jumped, 0.0, 0.35);
        if dip > 0.01 && !self.frozen {
            ui.canvas.fill_rect(all, Pal::new(ui.theme.dark).page().with_alpha(dip));
        }
        if !self.bare {
            self.controls(ui, all, &lay, &mut show, now);
        }
        self.show = Some(show);
        if let Some(b) = below {
            let k = 1.0 - (1.0 - gone) * (1.0 - gone);
            ui.canvas.draw_image_alpha(&b.px, b.w, b.h, all, false, k);
        }
        if self.leaving.is_some() || (self.is_animating() && !calm) || (dip > 0.01 && !self.frozen) {
            ui.state.animating = true;
        } else if self.is_animating() {
            // Calm pictures: only the clock and the dots of the chapters move.
            ui.wake_in(0.25);
        }
        true
    }

    /// One settled picture for each part of the story, with a soft change between them.
    fn draw_calm(&mut self, ui: &mut Ui, lay: &Layout, show: &Show, now: f64) {
        let stills = show.stills();
        let n = stills.iter().position(|s| self.t < s.1).unwrap_or(stills.len() - 1);
        if self.still.0 != n {
            // What was on screen stays below while the new picture comes.
            self.under = (self.still.0 != usize::MAX).then(|| self.under.take()).flatten();
            self.still = (n, now);
        }
        let at = stills[n].0;
        show.draw(ui, &mut self.words, lay, at, at, self.captions, 1.0);
        let k = if self.frozen { 1.0 } else { ((now - self.still.1) / 0.45).clamp(0.0, 1.0) as f32 };
        if k < 1.0 {
            if let Some(g) = &self.under {
                if g.w == ui.canvas.w && g.h == ui.canvas.h {
                    ui.canvas.draw_image_alpha(&g.px, g.w, g.h, lay.all, false, 1.0 - phase(k, 0.0, 1.0, Ease::InOutCubic));
                }
            }
            ui.state.animating = true;
        } else if self.under.is_none() || self.still.1 >= 0.0 {
            self.under = Some(ui.canvas.grab(lay.all));
            // Taken once per picture.
            self.still.1 = -1.0;
        }
    }

    fn controls(&mut self, ui: &mut Ui, all: Rect, lay: &Layout, show: &mut Show, now: f64) {
        let pal = Pal::new(ui.theme.dark);
        if ui.input.mouse != self.mouse {
            // The first position is where the pointer happened to be.
            if self.mouse.0 >= 0.0 {
                self.moved = now;
            }
            self.mouse = ui.input.mouse;
        }
        let keyboard = ui.state.focus.is_some() && ui.state.focus_visible;
        let lit = if self.paused || keyboard || self.frozen || ui.state.reduced_motion { 1.0 } else { 1.0 - 0.62 * smooth((now - self.moved) as f32, 2.2, 0.6) };
        let live = self.leaving.is_none();
        // The top: drag the window by it; close buttons where the desktop has none; Skip.
        let top = Rect::new(all.x, all.y, all.w, 52.0f32.min(all.h));
        if !ui.state.fullscreen {
            ui.set_titlebar(top, &[]);
        }
        let mut keep = Vec::new();
        let rest = super::topbar::window_controls(ui, top, top.pad(0.0, 0.0, 14.0, 0.0), &mut keep);
        let last = script::LINES[show.plan.beat_at(self.t)].shot == script::Shot::Logo;
        let skip = tr("Skip");
        let sw = ui.text_width(&skip, 13.5, Font::Medium) + 34.0;
        let (slot, _) = ui.trail(rest, sw);
        // In right-to-left languages the traffic lights of macOS are on this side.
        let slot = if ui.state.rtl && cfg!(target_os = "macos") && !ui.state.fullscreen { Rect::new(slot.x.max(all.x + 86.0), slot.y, slot.w, slot.h) } else { slot };
        let r = Rect::new(slot.x, all.y + 11.0, sw, 30.0);
        let over = ui.hover(r);
        ui.canvas.fill_round_rect(r, 15.0, pal.surface.with_alpha(if over { 0.95 } else { 0.6 }));
        ui.canvas.stroke_round_rect(r, 15.0, 1.0, pal.ink2.with_alpha(if over { 0.6 } else { 0.3 }));
        self.words.line(ui, r, &skip, 13.5, Font::Medium, pal.ink, stage::Stand::Middle);
        keep.push(r);
        for k in keep {
            ui.exclude_from_titlebar(k);
        }
        if over {
            ui.set_cursor(Cursor::Hand);
        }
        let mut leave = (ui.clicked(r) | ui.a11y_control(Role::Button, r, &skip, false)) || ui.input.key(Key::Escape);

        // The row below: play, the chapters, captions, sound.
        let cy = all.bottom() - 26.0;
        let row = Rect::new(all.x + 18.0, cy - 16.0, all.w - 36.0, 32.0);
        let ink = pal.ink2.with_alpha(lit);
        let (play, rest) = ui.lead(row, 32.0);
        let label = if self.paused { tr("Play") } else { tr("Pause") };
        if self.round(ui, play, &label, lit, &pal) {
            self.toggle_pause();
        }
        let (mx, my) = (play.x + play.w * 0.5, cy);
        if self.paused {
            ui.canvas.fill_triangle([(mx - 4.0, my - 6.5), (mx - 4.0, my + 6.5), (mx + 7.0, my)], ink);
        } else {
            for dx in [-4.6, 1.6] {
                ui.canvas.fill_round_rect(Rect::new(mx + dx, my - 6.0, 3.2, 12.0), 1.0, ink);
            }
        }
        let (sound, rest) = ui.trail(rest, 32.0);
        let label = if self.muted { tr("Turn sound on") } else { tr("Turn sound off") };
        if self.round(ui, sound, &label, lit, &pal) {
            self.toggle_mute();
        }
        let (mx, my) = (sound.x + 13.0, cy);
        ui.canvas.fill_rect(Rect::new(mx - 5.0, my - 2.6, 4.0, 5.2), ink);
        ui.canvas.fill_triangle([(mx - 3.5, my), (mx + 2.0, my - 6.2), (mx + 2.0, my + 6.2)], ink);
        if self.muted {
            ui.canvas.line(mx + 5.0, my - 3.5, mx + 12.0, my + 3.5, 1.6, ink);
            ui.canvas.line(mx + 12.0, my - 3.5, mx + 5.0, my + 3.5, 1.6, ink);
        } else {
            for r in [5.0f32, 9.0] {
                let arc: Vec<(f32, f32)> = (-4..=4).map(|i| (mx + 1.5 + r * (i as f32 * 0.2).cos(), my + r * (i as f32 * 0.2).sin())).collect();
                ui.canvas.polyline(&arc, 1.6, ink);
            }
        }
        let (cc, rest) = ui.trail(rest, 34.0);
        let label = if self.captions { tr("Hide captions") } else { tr("Show captions") };
        if self.round(ui, cc, &label, lit, &pal) {
            self.captions = !self.captions;
        }
        let q = Rect::new(cc.x + 8.0, cy - 6.5, 18.0, 13.0);
        ui.canvas.stroke_round_rect(q, 3.0, 1.5, ink);
        if self.captions {
            ui.canvas.fill_rect(Rect::new(q.x + 3.5, q.y + 7.5, 4.0, 1.8), ink);
            ui.canvas.fill_rect(Rect::new(q.x + 9.0, q.y + 7.5, 5.5, 1.8), ink);
        } else {
            ui.canvas.line(q.x - 1.0, q.bottom() + 2.0, q.right() + 1.0, q.y - 2.0, 1.5, ink);
        }
        // One dot for each chapter; the one that plays is a line that fills.
        let n = CHAPTERS.len();
        let now_at = self.chapter_in(show);
        let step = (rest.w / (n as f32 + 2.0)).min(26.0);
        let wide = step * 2.0;
        let total = step * (n - 1) as f32 + wide;
        let line = Rect::new(rest.x + (rest.w - total) * 0.5, cy - 14.0, total, 28.0);
        let mut x = 0.0;
        let mut go = None;
        for (c, name) in CHAPTERS.iter().enumerate() {
            let w = if c == now_at { wide } else { step };
            let hit = ui.at(line, x, w, line.y, line.h);
            let title = trf("Chapter {}: {}", &[&(c + 1), &tr_s(name)]);
            let over = ui.hover(hit);
            if over {
                ui.set_cursor(Cursor::Hand);
                ui.tooltip(hit, tr(name));
            }
            if ui.clicked(hit) | ui.a11y_control(Role::Button, hit, &title, c == now_at) {
                go = Some(show.plan.chapter_start(c));
            }
            let (mx, my) = (hit.x + hit.w * 0.5, cy);
            if c == now_at {
                let bar = Rect::new(hit.x + 4.0, my - 2.5, w - 8.0, 5.0);
                let (a, b) = (show.plan.chapter_start(c), show.plan.chapter_end(c));
                let k = ((self.t - a) / (b - a)).clamp(0.0, 1.0);
                ui.canvas.fill_round_rect(bar, 2.5, pal.muted.with_alpha(0.4 * lit));
                let done = ui.at(bar, 0.0, (bar.w * k).max(5.0), bar.y, bar.h);
                ui.canvas.fill_round_rect(done, 2.5, pal.teal.with_alpha(lit));
            } else {
                let col = if c < now_at { pal.teal } else { pal.muted };
                ui.canvas.fill_circle(mx, my, if over { 4.5 } else { 3.2 }, col.with_alpha(lit * if c < now_at { 0.8 } else { 0.6 }));
            }
            x += w;
        }
        if let Some(t) = go {
            if live {
                self.show = Some(Show::new(show.plan.clone()));
                self.seek(t);
            }
        }

        // At the end, the way in.
        if last {
            let since = self.t - show.plan.chapter_end(CHAPTERS.len() - 1) + (show.plan.beats[script::LINES.len() - 1].end - show.plan.beats[script::LINES.len() - 1].start);
            let k = phase(since, synth::LOGO_LOCK + 0.7, 0.6, Ease::OutCubic);
            let (_, place) = Show::logo_places(lay);
            let label = tr_s(mark("Dive in"));
            let size = 15.0;
            let w = ui.text_width(label, size, Font::Bold) + 48.0;
            let b = Rect::new(place.x + (place.w - w) * 0.5, place.y.min(all.bottom() - 92.0) + (1.0 - k) * 10.0, w, 40.0);
            if k > 0.01 {
                let over = ui.hover(b);
                let base = if over { pal.teal.mix(pal.ink, 0.12) } else { pal.teal };
                ui.canvas.fill_round_rect(b, 20.0, base.with_alpha(k));
                let on = if pal.dark { Color::hex(0x04211e) } else { Color::WHITE };
                self.words.line(ui, b, label, size, Font::Bold, on.with_alpha(k), stage::Stand::Middle);
                if over {
                    ui.set_cursor(Cursor::Hand);
                }
                if (ui.clicked(b) | ui.a11y_control(Role::Button, b, label, false)) || ui.input.key(Key::Enter) {
                    leave = true;
                }
            }
        }
        if !live || self.frozen {
            return;
        }
        // Keys that every player has. A focused button takes Space for itself.
        if ui.state.focus.is_none() && ui.input.text.contains(' ') {
            self.toggle_pause();
        }
        for (key, by) in [(Key::Left, -1), (Key::Right, 1)] {
            if ui.input.key(key) {
                self.show = Some(Show::new(show.plan.clone()));
                self.step_chapter(if ui.state.rtl { -by } else { by });
            }
        }
        if !ui.input.command {
            match ui.input.text.to_ascii_lowercase().as_str() {
                "m" => self.toggle_mute(),
                "c" => self.captions = !self.captions,
                _ => {}
            }
        }
        if leave {
            self.dismiss(now);
        }
    }

    fn chapter_in(&self, show: &Show) -> usize {
        script::LINES[show.plan.beat_at(self.t)].chapter
    }

    fn round(&self, ui: &mut Ui, r: Rect, label: &str, lit: f32, pal: &Pal) -> bool {
        let over = ui.hover(r);
        if over {
            ui.canvas.fill_round_rect(r, r.h * 0.5, pal.ink.with_alpha(0.1 * lit));
            ui.set_cursor(Cursor::Hand);
            ui.tooltip(r, label);
        }
        (ui.clicked(r) | ui.a11y_control(Role::Button, r, label, false)) && self.leaving.is_none()
    }
}
