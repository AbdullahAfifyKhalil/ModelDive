//! What a page that shows something happening is made of, so every such page looks and behaves
//! alike: a card with a small moving sign for each choice, a pill for each group of choices, the
//! ground the picture stands on, a chip that names where you are, one short sentence laid over
//! the bottom of the picture (the whole text on hover), and a player that walks the steps by
//! itself on the shared playback bar.

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Ui};

use super::playback::{transport, Event, Transport};
use crate::lang::{mark, tr};

/// The first sentence of a longer text: what stands under the picture.
pub fn one_sentence(note: &str) -> String {
    let mut end = note.len();
    for (i, _) in note.match_indices(". ") {
        // Not after a number or a short word such as "No." or "e.g.".
        if i >= 28 && !note[..i].ends_with(|c: char| c.is_ascii_digit()) {
            end = i + 1;
            break;
        }
    }
    let s = note[..end].trim().replace('\n', " ");
    if s.chars().count() > 190 {
        s.chars().take(190).collect::<String>() + "…"
    } else {
        s
    }
}

/// What a small sign shows, in a few strokes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sign {
    /// The double helix, turning.
    Helix,
    /// Dots that come and go: reads, cells, a population.
    Dots,
    /// A curve that levels off, with a point running along it.
    Curve,
    /// A chain that bends: a protein folding, an RNA making a hairpin.
    Chain,
    /// A tube whose bubbles rise: the bench.
    Tube,
    /// A table filled from its corner, its best path lit.
    Table,
    /// A row of letters with a window sliding along it.
    Letters,
    /// Short pieces landing on a line.
    Reads,
    /// A tree that grows its branches.
    Tree,
    /// Two rows of states and the path that hops between them.
    States,
    /// A ring of parts turning in space.
    Orbit,
}

/// Draw a sign in `r` (about 26 points square). `time` moves it; a still one is given a fixed time.
pub fn sign(ui: &mut Ui, r: Rect, kind: Sign, time: f32, c: Color) {
    let (cx, cy, h) = (r.x + r.w / 2.0, r.y + r.h / 2.0, r.h / 2.0 - 2.0);
    let soft = c.with_alpha(0.45);
    match kind {
        Sign::Dots => {
            for k in 0..9 {
                let (i, j) = ((k % 3) as f32 - 1.0, (k / 3) as f32 - 1.0);
                let a = 0.35 + 0.65 * (0.5 + 0.5 * (time * 2.2 + k as f32 * 1.7).sin());
                ui.canvas.fill_circle(cx + i * 7.0, cy + j * 7.0, 2.6, c.with_alpha(a));
            }
        }
        Sign::Curve => {
            let f = |u: f32| cy + h - 2.0 * h * (u * 3.0 / (0.6 + u * 3.0)) * 0.8;
            let pts: Vec<(f32, f32)> = (0..=12).map(|k| (r.x + 2.0 + (r.w - 4.0) * k as f32 / 12.0, f(k as f32 / 12.0))).collect();
            ui.canvas.polyline(&pts, 1.8, soft);
            let u = (time * 0.45).fract();
            ui.canvas.fill_circle(r.x + 2.0 + (r.w - 4.0) * u, f(u), 3.2, c);
        }
        Sign::Chain => {
            let bend = 0.5 + 0.5 * (time * 1.3).sin();
            let pts: Vec<(f32, f32)> = (0..7)
                .map(|k| {
                    let u = k as f32 / 6.0 - 0.5;
                    let a = u * (1.0 + 3.6 * bend);
                    (cx + a.sin() * h * 0.95, cy + h * 0.7 - a.cos() * h * 0.9 * (0.4 + 0.6 * bend) + h * 0.1)
                })
                .collect();
            ui.canvas.polyline(&pts, 1.6, soft);
            for p in &pts {
                ui.canvas.fill_circle(p.0, p.1, 2.4, c);
            }
        }
        Sign::Tube => {
            ui.canvas.stroke_round_rect(Rect::new(cx - 5.0, r.y + 2.0, 10.0, r.h - 4.0), 5.0, 1.5, soft);
            for k in 0..3 {
                let u = (time * 0.5 + k as f32 * 0.37).fract();
                ui.canvas.fill_circle(cx + (k as f32 - 1.0) * 2.0, r.bottom() - 5.0 - u * (r.h - 10.0), 1.8, c.with_alpha(1.0 - u * 0.7));
            }
        }
        Sign::Table => {
            // Filled by diagonals from the corner; the path along the middle stays lit.
            let s = (r.w - 4.0) / 3.0;
            let front = (time * 1.7) % 7.0;
            for k in 0..9 {
                let (i, j) = (k % 3, k / 3);
                let lit = (i + j) as f32 <= front;
                let a = if !lit { 0.16 } else if i == j { 1.0 } else { 0.5 };
                ui.canvas.fill_round_rect(Rect::new(r.x + 2.0 + i as f32 * s, r.y + 2.0 + j as f32 * s, s - 1.5, s - 1.5), 1.8, c.with_alpha(a));
            }
        }
        Sign::Letters => {
            let n = 6;
            let s = (r.w - 4.0) / n as f32;
            for k in 0..n {
                let tall = [0.9, 0.5, 0.7, 1.0, 0.6, 0.8][k];
                ui.canvas.fill_round_rect(Rect::new(r.x + 2.0 + k as f32 * s, cy + h * 0.55 - h * tall, s - 1.5, h * tall), 1.2, soft);
            }
            let at = (0.5 + 0.5 * (time * 1.4 - 1.2).sin()) * (n - 3) as f32;
            ui.canvas.stroke_round_rect(Rect::new(r.x + 1.0 + at * s, cy - h * 0.7, s * 3.0, h * 1.5), 3.0, 1.6, c);
        }
        Sign::Reads => {
            ui.canvas.line(r.x + 2.0, r.bottom() - 4.0, r.right() - 2.0, r.bottom() - 4.0, 1.5, soft);
            for k in 0..4 {
                let u = ((time * 0.55 + k as f32 * 0.25).fract() * 1.8).min(1.0);
                let ease = 1.0 - (1.0 - u) * (1.0 - u);
                let (x, w) = ([0.0, 0.35, 0.15, 0.5][k], [0.5, 0.5, 0.6, 0.45][k]);
                let rest = r.bottom() - 9.0 - (k % 3) as f32 * 5.0;
                ui.canvas.fill_round_rect(Rect::new(r.x + 2.0 + x * (r.w - 4.0), rest - (1.0 - ease) * 9.0, w * (r.w - 4.0), 3.0), 1.5, c.with_alpha(0.35 + 0.65 * ease));
            }
        }
        Sign::Tree => {
            let g = 0.5 + 0.5 * (time * 2.0).sin();
            let (x0, x1, x2) = (r.x + 3.0, cx - 1.0, r.right() - 4.0);
            ui.canvas.line(x0, cy, x0 + (x1 - x0) * (g * 2.0).min(1.0), cy, 1.6, c);
            let out = ((g - 0.35) / 0.65).clamp(0.0, 1.0);
            if out > 0.0 {
                for (dy, split) in [(-h * 0.55, h * 0.3), (h * 0.55, h * 0.3)] {
                    let y = cy + dy * out;
                    ui.canvas.line(x1, cy, x1, y, 1.6, c);
                    let xe = x1 + (x2 - x1) * out;
                    for s in [-split, split] {
                        ui.canvas.line(x1, y, xe, y + s * out, 1.3, soft);
                        ui.canvas.fill_circle(xe, y + s * out, 2.0, c);
                    }
                }
            }
        }
        Sign::States => {
            let n = 4;
            let s = (r.w - 6.0) / (n - 1) as f32;
            let row = |k: usize| if [0, 0, 1, 0][k] == 0 { cy - h * 0.45 } else { cy + h * 0.45 };
            let pts: Vec<(f32, f32)> = (0..n).map(|k| (r.x + 3.0 + k as f32 * s, row(k))).collect();
            let now = ((time * 1.6) as usize) % n;
            for k in 0..n {
                let x = r.x + 3.0 + k as f32 * s;
                ui.canvas.fill_circle(x, cy - h * 0.45, 2.2, soft);
                ui.canvas.fill_circle(x, cy + h * 0.45, 2.2, soft);
            }
            ui.canvas.polyline(&pts[..=now], 1.6, c);
            ui.canvas.fill_circle(pts[now].0, pts[now].1, 3.2, c);
        }
        Sign::Orbit => {
            // The path, and three parts going round it: the near ones larger.
            let ring: Vec<(f32, f32)> = (0..=18).map(|k| { let a = k as f32 / 18.0 * std::f32::consts::TAU; (cx + a.cos() * h * 0.95, cy + a.sin() * h * 0.5) }).collect();
            ui.canvas.polyline(&ring, 1.2, soft);
            for k in 0..3 {
                let a = k as f32 / 3.0 * std::f32::consts::TAU + time * 1.2;
                let near = 0.5 + 0.5 * a.sin();
                ui.canvas.fill_circle(cx + a.cos() * h * 0.95, cy + a.sin() * h * 0.5, 1.8 + 1.4 * near, c.with_alpha(0.55 + 0.45 * near));
            }
        }
        Sign::Helix => {
            for k in 0..7 {
                let u = k as f32 / 6.0;
                let a = u * 5.2 + time * 2.0;
                let x = r.x + 2.0 + (r.w - 4.0) * u;
                let (y1, y2) = (cy + a.sin() * h * 0.8, cy - a.sin() * h * 0.8);
                ui.canvas.line(x, y1, x, y2, 1.0, soft);
                let front = a.cos() > 0.0;
                ui.canvas.fill_circle(x, y1, if front { 2.4 } else { 1.7 }, c);
                ui.canvas.fill_circle(x, y2, if front { 1.7 } else { 2.4 }, soft);
            }
        }
    }
}

/// How wide a group's pill is.
pub fn pill_width(ui: &mut Ui, label: &str) -> f32 {
    ui.text_width(label, 12.0, Font::Bold) + 22.0
}

/// The pill of one group of choices (28 points high); the open one is filled.
pub fn pill(ui: &mut Ui, b: Rect, label: &str, on: bool) -> bool {
    let t = ui.theme.clone();
    if on {
        ui.canvas.fill_round_rect(b, b.h / 2.0, t.ink.with_alpha(0.9));
    } else if ui.hover(b) {
        ui.canvas.fill_round_rect(b, b.h / 2.0, t.wash);
        ui.set_cursor(Cursor::Hand);
    }
    ui.label_center(b, label, 12.0, Font::Bold, if on { t.page } else { t.ink2 });
    ui.clicked(b) | ui.a11y_control(Role::Tab, b, label, on)
}

/// How wide a choice's card is.
pub fn card_width(ui: &mut Ui, label: &str) -> f32 {
    ui.text_width(label, 12.5, Font::Medium) + 52.0
}

/// The card of one choice (36 points high): its sign, which moves when the card is the one
/// shown or pointed at, and its name. `tip` is what pointing at it says.
pub fn card(ui: &mut Ui, b: Rect, label: &str, kind: Sign, tint: Color, on: bool, tip: &str) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(b);
    ui.canvas.fill_round_rect(b, 10.0, if on { tint.with_alpha(0.16) } else { t.surface });
    ui.canvas.stroke_round_rect(b, 10.0, if on { 1.6 } else { 1.0 }, if on { tint } else { t.border.with_alpha(if hover { 1.0 } else { 0.6 }) });
    let time = if on || hover { ui.input.time as f32 } else { 0.6 };
    sign(ui, ui.at(b, 8.0, 26.0, b.y + 5.0, 26.0), kind, time, tint);
    ui.label(ui.at(b, 40.0, b.w - 46.0, b.y, b.h), label, 12.5, Font::Medium, if on { t.ink } else { t.ink2 });
    if hover {
        ui.set_cursor(Cursor::Hand);
        if !tip.is_empty() {
            ui.tooltip(b, tip.to_string());
        }
        ui.state.animating = true;
    }
    ui.clicked(b) | ui.a11y_control(Role::Button, b, label, on)
}

/// The ground a picture stands on.
pub fn ground(ui: &mut Ui, r: Rect) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 12.0, t.surface);
    ui.canvas.stroke_round_rect(r, 12.0, 1.0, t.border.with_alpha(0.55));
}

/// How wide a chip is.
pub fn chip_width(ui: &mut Ui, text: &str) -> f32 {
    ui.text_width(text, 11.5, Font::Bold) + 20.0
}

/// A small chip on the picture (24 points high): where you are, or one figure.
pub fn chip(ui: &mut Ui, r: Rect, text: &str, tint: Option<Color>) {
    let t = ui.theme.clone();
    match tint {
        Some(c) => {
            ui.canvas.fill_round_rect(r, 12.0, t.surface.mix(c, if t.dark { 0.26 } else { 0.13 }));
            ui.canvas.stroke_round_rect(r, 12.0, 1.0, c.with_alpha(0.45));
        }
        None => {
            ui.canvas.fill_round_rect(r, 12.0, t.inset.with_alpha(0.92));
        }
    }
    ui.label_center(r, text, 11.5, Font::Bold, t.ink);
}

/// A row of chips from the leading top corner of `area` (`from` points in); each may carry what
/// pointing at it says. Chips that do not fit are left out. Returns where the row ended.
pub fn chips(ui: &mut Ui, area: Rect, from: f32, items: &[(String, Option<Color>, String)]) -> f32 {
    let mut x = from;
    for (text, tint, tip) in items {
        let w = chip_width(ui, text);
        if x + w > area.w - 10.0 {
            break;
        }
        let r = ui.at(area, x, w, area.y + 10.0, 24.0);
        chip(ui, r, text, *tint);
        if !tip.is_empty() {
            ui.tooltip(r, tip.clone());
        }
        x += w + 6.0;
    }
    x
}

/// One sentence laid over the bottom of the picture in `area`, like the line under a film;
/// `full` is what pointing at it says when there is more. `lift` raises it from the bottom edge.
pub fn caption(ui: &mut Ui, area: Rect, say: &str, full: &str, lift: f32) -> Rect {
    let t = ui.theme.clone();
    let cap_w = (area.w - 40.0).clamp(120.0, 760.0);
    let scale = ui.canvas.scale;
    let lines = ui.text.wrap(say, cap_w - 28.0, 13.5, Font::Medium, scale);
    let shown = lines.len().clamp(1, 3);
    let cap_h = 16.0 + 19.0 * shown as f32;
    let cap = Rect::new(area.x + (area.w - cap_w) / 2.0, area.bottom() - cap_h - lift, cap_w, cap_h);
    ui.canvas.fill_round_rect(cap, 10.0, t.surface.with_alpha(0.94));
    ui.canvas.stroke_round_rect(cap, 10.0, 1.0, t.border.with_alpha(0.7));
    for (i, line) in lines.iter().take(3).enumerate() {
        ui.label_center(Rect::new(cap.x + 14.0, cap.y + 8.0 + 19.0 * i as f32, cap.w - 28.0, 18.0), line, 13.5, Font::Medium, t.ink);
    }
    if full.len() > say.len() || lines.len() > 3 {
        ui.tooltip(cap, full.to_string());
    }
    cap
}

/// Walks the steps of something by itself, on the shared playback bar.
#[derive(Debug, Clone, Copy)]
pub struct Player {
    pub playing: bool,
    /// When the step shown began.
    pub since: f64,
    /// Slow, normal or fast.
    pub pace: usize,
}

impl Default for Player {
    fn default() -> Self {
        Player { playing: false, since: 0.0, pace: 1 }
    }
}

impl Player {
    /// Start playing (a choice was made: it plays by itself). Where no clock runs (a picture
    /// drawn once), nothing would ever move, so it stays at rest and says so.
    pub fn play(&mut self, now: f64) -> bool {
        self.playing = now > 0.0;
        self.since = now;
        self.playing
    }

    pub fn stop(&mut self) {
        self.playing = false;
    }

    /// How far the step shown has come, 0 to 1 (1 when standing still): what moves inside a step.
    pub fn within(&self, now: f64, secs: [f64; 3]) -> f32 {
        if self.playing {
            ((now - self.since) / secs[self.pace.min(2)]).clamp(0.0, 1.0) as f32
        } else {
            1.0
        }
    }

    /// The bar in `r` (40 points high) for `n` steps, each `secs` long at the three speeds. Moves
    /// `step` as the person asks and as time passes; `tip` is what the rail says at a step.
    #[allow(clippy::too_many_arguments)]
    pub fn bar(&mut self, ui: &mut Ui, r: Rect, wid: u64, step: &mut usize, n: usize, secs: [f64; 3], accent: Color, tip: &dyn Fn(usize) -> String) {
        let now = ui.input.time;
        let n = n.max(1);
        *step = (*step).min(n - 1);
        let ink = ui.theme.ink;
        let speeds: Vec<String> = [mark("Slow"), mark("Normal"), mark("Fast")].iter().map(|s| tr(s)).collect();
        let moving = self.playing && *step + 1 < n;
        let position = *step as f32 + if moving { self.within(now, secs) } else { 0.0 };
        let digits = |k: usize| crate::lang::digits(&k.to_string());
        let bar = Transport { playing: self.playing, position, len: (n - 1).max(1), speeds: &speeds, speed: self.pace.min(2), start: true, ticks: None, segments: None, tip: Some(tip), count: format!("{} / {}", digits(*step + 1), digits(n)), extra_w: 0.0, ink, accent };
        let (events, _) = transport(ui, r, wid, &bar);
        for e in events {
            match e {
                Event::Start => {
                    *step = 0;
                    self.since = now;
                }
                Event::Back => {
                    self.playing = false;
                    *step = step.saturating_sub(1);
                }
                Event::Next => {
                    self.playing = false;
                    *step = (*step + 1).min(n - 1);
                }
                Event::Toggle => {
                    self.playing = !self.playing;
                    self.since = now;
                    if self.playing && *step + 1 >= n {
                        *step = 0;
                    }
                }
                Event::Speed(k) => self.pace = k.min(2),
                Event::Seek(p) => {
                    self.playing = false;
                    *step = (p.round().max(0.0) as usize).min(n - 1);
                }
            }
        }
        if self.playing {
            if now - self.since > secs[self.pace.min(2)] {
                self.since = now;
                if *step + 1 < n {
                    *step += 1;
                } else {
                    self.playing = false;
                }
            }
            ui.state.animating = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_sentence_stops_at_the_first_full_stop_but_not_after_a_number() {
        assert_eq!(one_sentence("The fork has opened 3 of 66 base pairs. The rest follows."), "The fork has opened 3 of 66 base pairs.");
        assert_eq!(one_sentence("Short. Too short to stop there, so it goes on."), "Short. Too short to stop there, so it goes on.");
        assert_eq!(one_sentence("No stop at all"), "No stop at all");
    }

    #[test]
    fn a_player_stands_still_until_started() {
        let mut p = Player::default();
        assert_eq!(p.within(5.0, [4.0, 2.0, 1.0]), 1.0);
        p.play(10.0);
        assert!(p.within(11.0, [4.0, 2.0, 1.0]) < 1.0);
        p.stop();
        assert_eq!(p.within(11.0, [4.0, 2.0, 1.0]), 1.0);
    }
}
