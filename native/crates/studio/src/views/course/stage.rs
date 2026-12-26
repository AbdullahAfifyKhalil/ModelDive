//! The drawing kit of the course: every picture is drawn on a 640 × 300 sheet that is scaled to
//! the room there is, with the same words, boxes, bars, curves and arrows, so scenes look alike
//! and stay short. A picture is a pure function of (scene, time, hand-set values): any moment can
//! be drawn again.
//!
//! Every text goes through `txt`, which keeps it inside the width it was given and notes its box:
//! the tests check that no two texts touch and none leaves the sheet.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::{self, ease, phase, pulse, Ease};
use modeldive_ui::{id2, Cursor, Font, Ui};

pub use crate::glossary::{c, white, BG, BLUE, GOLD, INK, MUTED, ORANGE, PANEL, PINK, PURPLE, TEAL};
pub use modeldive_ui::motion::{hash01, lerp, looped, wave};

pub const W: f32 = 640.0;
pub const H: f32 = 300.0;
/// The accent colours, in the order groups use them.
pub const HUES: [u32; 6] = [TEAL, ORANGE, BLUE, PINK, GOLD, PURPLE];

/// The values the hand sets in a "try it" scene.
pub type Hand = [f32; 4];

pub struct Stage<'a, 'b> {
    pub ui: &'a mut Ui<'b>,
    /// Where the sheet is, in window points, and its scale.
    x0: f32,
    y0: f32,
    pub k: f32,
    /// Seconds into the scene.
    pub t: f32,
    /// The scene (0, 1, 2…); in "try it" the number of scenes told before.
    pub n: usize,
    /// "Try it": the picture follows `v` instead of the clock.
    pub hands: bool,
    pub v: &'a mut Hand,
    /// A small picture without words (the lesson list).
    pub thumb: bool,
    /// What the hand's values come to, in words.
    pub result: String,
    /// The strip under the sheet where sliders go, and how many are drawn.
    strip: Rect,
    sliders: usize,
    pub boxes: Vec<(Rect, String)>,
    /// Tests: text measured this much wider, as other languages are.
    pub stretch: f32,
}

fn mixed(a: Color, k: f32) -> Color {
    a.with_alpha(a.a * k)
}

impl<'a, 'b> Stage<'a, 'b> {
    pub fn new(ui: &'a mut Ui<'b>, r: Rect, strip: Rect, t: f32, n: usize, hands: bool, v: &'a mut Hand) -> Stage<'a, 'b> {
        let k = (r.w / W).min(r.h / H).max(0.05);
        Stage { x0: r.x + (r.w - W * k) / 2.0, y0: r.y + (r.h - H * k) / 2.0, k, ui, t, n, hands, v, thumb: false, result: String::new(), strip, sliders: 0, boxes: Vec::new(), stretch: 1.0 }
    }

    // ---- time ----

    /// 0 → 1 from `start`, over `dur` seconds (1 at once when the hand is at work).
    pub fn on(&self, start: f32, dur: f32) -> f32 {
        if self.hands {
            1.0
        } else {
            phase(self.t, start, dur, Ease::InOutCubic)
        }
    }
    /// Seconds folded into a loop, 0..1 (still while the hand is at work).
    pub fn turn(&self, period: f32) -> f32 {
        if self.hands {
            0.35
        } else {
            looped(self.t, period)
        }
    }
    pub fn beat(&self, period: f32) -> f32 {
        if self.hands {
            1.0
        } else {
            pulse(self.t, period)
        }
    }

    // ---- shapes ----

    pub fn p(&self, x: f32, y: f32) -> (f32, f32) {
        (self.x0 + x * self.k, self.y0 + y * self.k)
    }
    pub fn r(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::new(self.x0 + x * self.k, self.y0 + y * self.k, w * self.k, h * self.k)
    }
    pub fn fill(&mut self, x: f32, y: f32, w: f32, h: f32, rad: f32, col: Color) {
        let r = self.r(x, y, w, h);
        self.ui.canvas.fill_round_rect(r, rad * self.k, col);
    }
    pub fn frame(&mut self, x: f32, y: f32, w: f32, h: f32, rad: f32, col: Color) {
        let r = self.r(x, y, w, h);
        self.ui.canvas.stroke_round_rect(r, rad * self.k, (1.4 * self.k).max(1.0), col);
    }
    /// A soft box: tinted ground and a line of the same colour.
    pub fn card(&mut self, x: f32, y: f32, w: f32, h: f32, col: u32, a: f32) {
        self.fill(x, y, w, h, 9.0, c(col).with_alpha(0.13 * a));
        self.frame(x, y, w, h, 9.0, c(col).with_alpha(0.55 * a));
    }
    pub fn dot(&mut self, x: f32, y: f32, rad: f32, col: Color) {
        let (x, y) = self.p(x, y);
        self.ui.canvas.fill_circle(x, y, (rad * self.k).max(0.8), col);
    }
    pub fn ring(&mut self, x: f32, y: f32, rad: f32, w: f32, col: Color) {
        let (x, y) = self.p(x, y);
        self.ui.canvas.stroke_circle(x, y, rad * self.k, (w * self.k).max(1.0), col);
    }
    pub fn line(&mut self, a: (f32, f32), b: (f32, f32), w: f32, col: Color) {
        let (a, b) = (self.p(a.0, a.1), self.p(b.0, b.1));
        self.ui.canvas.line(a.0, a.1, b.0, b.1, (w * self.k).max(0.7), col);
    }
    pub fn dashed(&mut self, a: (f32, f32), b: (f32, f32), col: Color) {
        let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        let n = (len / 8.0).max(1.0) as usize;
        for i in 0..n {
            let (u, v) = (i as f32 / n as f32, (i as f32 + 0.55) / n as f32);
            self.line((lerp(a.0, b.0, u), lerp(a.1, b.1, u)), (lerp(a.0, b.0, v), lerp(a.1, b.1, v)), 1.4, col);
        }
    }
    pub fn poly(&mut self, pts: &[(f32, f32)], w: f32, col: Color) {
        let v: Vec<(f32, f32)> = pts.iter().map(|q| self.p(q.0, q.1)).collect();
        self.ui.canvas.polyline(&v, (w * self.k).max(0.9), col);
    }
    pub fn under(&mut self, pts: &[(f32, f32)], base: f32, col: Color) {
        let v: Vec<(f32, f32)> = pts.iter().map(|q| self.p(q.0, q.1)).collect();
        let b = self.p(0.0, base).1;
        self.ui.canvas.fill_under(&v, b, col);
    }
    /// The first `k` of a polyline (a line being drawn).
    pub fn grow(&mut self, pts: &[(f32, f32)], k: f32, w: f32, col: Color) {
        let n = pts.len().saturating_sub(1) as f32 * k.clamp(0.0, 1.0);
        let i = n.floor() as usize;
        let mut v: Vec<(f32, f32)> = pts.iter().take(i + 1).copied().collect();
        if let (Some(a), Some(b)) = (pts.get(i), pts.get(i + 1)) {
            v.push((lerp(a.0, b.0, n.fract()), lerp(a.1, b.1, n.fract())));
        }
        self.poly(&v, w, col);
    }
    /// An arrow that grows with `k`.
    pub fn arrow(&mut self, a: (f32, f32), b: (f32, f32), k: f32, w: f32, col: Color) {
        if k <= 0.02 {
            return;
        }
        let to = self.p(lerp(a.0, b.0, k), lerp(a.1, b.1, k));
        let a = self.p(a.0, a.1);
        motion::arrow(self.ui.canvas, a, to, (w * self.k).max(1.0), (7.0 * self.k).max(4.5), col);
    }
    pub fn curve(&mut self, a: (f32, f32), b: (f32, f32), bend: f32, k: f32, w: f32, col: Color) {
        let (a, b) = (self.p(a.0, a.1), self.p(b.0, b.1));
        motion::curved_arrow(self.ui.canvas, a, b, bend, (w * self.k).max(1.0), (7.0 * self.k).max(4.5), col, k);
    }
    pub fn tick(&mut self, x: f32, y: f32, ok: bool, a: f32) {
        if ok {
            self.poly(&[(x - 5.0, y), (x - 1.0, y + 4.5), (x + 6.0, y - 5.0)], 2.4, c(TEAL).with_alpha(a));
        } else {
            self.line((x - 4.5, y - 4.5), (x + 4.5, y + 4.5), 2.4, c(PINK).with_alpha(a));
            self.line((x + 4.5, y - 4.5), (x - 4.5, y + 4.5), 2.4, c(PINK).with_alpha(a));
        }
    }

    // ---- words and numbers ----

    fn px(&self, size: f32) -> f32 {
        (size * self.k).max(9.5)
    }
    /// A text centred at (x, y), never wider than `w`: it shrinks a little, then takes two lines.
    pub fn txt(&mut self, x: f32, y: f32, w: f32, s: &str, size: f32, col: Color) {
        self.text(x, y, w, s, size, col, Font::Medium, 0.5);
    }
    /// As `txt`, from the left edge `x`.
    pub fn left(&mut self, x: f32, y: f32, w: f32, s: &str, size: f32, col: Color) {
        self.text(x + w / 2.0, y, w, s, size, col, Font::Medium, 0.0);
    }
    /// A line of code from the left edge `x`: it reads left to right in every language.
    pub fn code(&mut self, x: f32, y: f32, w: f32, s: &str, size: f32, col: Color) {
        self.text(x + w / 2.0, y, w, s, size, col, Font::Mono, 0.0);
    }
    pub fn mono(&mut self, x: f32, y: f32, w: f32, s: &str, size: f32, col: Color) {
        self.text(x, y, w, s, size, col, Font::Mono, 0.5);
    }
    #[allow(clippy::too_many_arguments)]
    fn text(&mut self, x: f32, y: f32, w: f32, s: &str, size: f32, col: Color, font: Font, align: f32) {
        if self.thumb || s.is_empty() || col.a < 0.02 {
            return;
        }
        let room = w * self.k;
        let mut px = self.px(size);
        let mut tw = self.ui.text_width(s, px, font) * self.stretch;
        // A line of code never breaks in two: it gets smaller instead.
        let code = matches!(font, Font::Mono) && align == 0.0;
        let least = if code { 7.0 } else { (size * self.k * 0.8).max(8.5) };
        while tw > room && px > least {
            px -= 0.5;
            tw = self.ui.text_width(s, px, font) * self.stretch;
        }
        let (cx, cy) = self.p(x, y);
        let lines: Vec<String> = if tw <= room { vec![s.to_string()] } else { self.ui.text.wrap(s, room / self.stretch, px, font, self.ui.canvas.scale) };
        let lh = px * 1.22;
        let n = lines.len() as f32;
        for (i, l) in lines.iter().enumerate() {
            let lw = (self.ui.text_width(l, px, font) * self.stretch).min(room.max(1.0) * 1.5);
            let lx = lerp(cx - room / 2.0, cx + room / 2.0 - lw, align);
            let r = Rect::new(lx, cy + (i as f32 - n / 2.0) * lh, lw, lh);
            self.boxes.push((Rect::new(r.x, r.y + lh * 0.14, r.w, lh * 0.72), l.clone()));
            // A hair wider, so rounding never cuts the last letter.
            self.ui.text.draw_in(self.ui.canvas, l, Rect::new(r.x - 2.0, r.y, r.w + 4.0, r.h), px, font, col, 0.5);
        }
    }
    /// A word in a rounded chip centred at (x, y).
    pub fn chip(&mut self, x: f32, y: f32, w: f32, s: &str, col: u32, a: f32) {
        self.fill(x - w / 2.0, y - 13.0, w, 26.0, 7.0, c(col).with_alpha(0.18 * a));
        self.frame(x - w / 2.0, y - 13.0, w, 26.0, 7.0, c(col).with_alpha(0.55 * a));
        self.txt(x, y, w - 8.0, s, 13.0, c(INK).with_alpha(a));
    }
    pub fn cell(&mut self, x: f32, y: f32, w: f32, h: f32, s: &str, col: u32, a: f32) {
        self.fill(x, y, w - 2.0, h - 2.0, 4.0, c(col).with_alpha(0.16 * a));
        self.mono(x + w / 2.0 - 1.0, y + h / 2.0 - 1.0, w - 5.0, s, 12.5, c(INK).with_alpha(a));
    }

    // ---- charts ----

    /// Bars side by side from the base line `y + h`; values 0..1.
    pub fn bars(&mut self, x: f32, y: f32, w: f32, h: f32, v: &[f32], col: impl Fn(usize) -> u32) {
        let step = w / v.len().max(1) as f32;
        self.line((x, y + h), (x + w, y + h), 1.0, white(0.2));
        for (i, b) in v.iter().enumerate() {
            let bh = (b.clamp(0.0, 1.0) * h).max(1.0);
            self.fill(x + step * (i as f32 + 0.14), y + h - bh, step * 0.72, bh, 3.0, c(col(i)).with_alpha(0.9));
        }
    }
    /// The two lines of a chart.
    pub fn axes(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.line((x, y), (x, y + h), 1.2, white(0.25));
        self.line((x, y + h), (x + w, y + h), 1.2, white(0.25));
    }
    /// Points of `f` over 0..1 in a chart box (f returns 0..1, up).
    pub fn plot(&self, x: f32, y: f32, w: f32, h: f32, f: impl Fn(f32) -> f32) -> Vec<(f32, f32)> {
        (0..=60).map(|i| i as f32 / 60.0).map(|u| (x + u * w, y + h - f(u).clamp(0.0, 1.0) * h)).collect()
    }
    /// A grid of cells coloured by value 0..1.
    pub fn heat(&mut self, x: f32, y: f32, cell: f32, cols: usize, v: &[f32], col: u32) {
        for (i, q) in v.iter().enumerate() {
            let (cx, cy) = (x + (i % cols) as f32 * cell, y + (i / cols) as f32 * cell);
            self.fill(cx, cy, cell - 1.0, cell - 1.0, 1.5, c(col).mix(c(PANEL), 1.0 - (0.08 + 0.92 * q.clamp(0.0, 1.0))));
        }
    }
    /// A small network of dots: every dot of a layer joined to the next. `lit` moves along it.
    pub fn net(&mut self, x: f32, y: f32, w: f32, h: f32, layers: &[usize], lit: f32) {
        let at = |l: usize, i: usize| (x + w * l as f32 / (layers.len() - 1).max(1) as f32, y + h * (i as f32 + 0.5) / layers[l] as f32);
        for l in 0..layers.len().saturating_sub(1) {
            for i in 0..layers[l] {
                for j in 0..layers[l + 1] {
                    let s = hash01((l * 31 + i * 7) as u32, j as u32);
                    self.line(at(l, i), at(l + 1, j), 0.6 + s, c(BLUE).with_alpha(0.12 + 0.3 * s));
                    let d = lit * (layers.len() - 1) as f32 - l as f32;
                    if (0.0..1.0).contains(&d) && s > 0.45 {
                        let (a, b) = (at(l, i), at(l + 1, j));
                        self.dot(lerp(a.0, b.0, d), lerp(a.1, b.1, d), 2.2, c(GOLD));
                    }
                }
            }
        }
        for (l, m) in layers.iter().enumerate() {
            for i in 0..*m {
                let q = at(l, i);
                self.dot(q.0, q.1, 7.0, c(PANEL));
                self.ring(q.0, q.1, 7.0, 1.6, c(if l == 0 { TEAL } else if l + 1 == layers.len() { ORANGE } else { BLUE }));
            }
        }
    }
    /// The three-part flow: words in boxes joined by arrows, arriving one after another.
    pub fn flow(&mut self, y: f32, words: &[(&str, u32)]) {
        let n = words.len() as f32;
        let (gap, w) = (34.0, (W - 40.0 - 34.0 * (n - 1.0)) / n);
        for (i, (s, col)) in words.iter().enumerate() {
            let a = self.on(0.2 + i as f32 * 0.8, 0.6);
            let x = 20.0 + i as f32 * (w + gap);
            self.card(x, y - 28.0, w, 56.0, *col, a);
            self.txt(x + w / 2.0, y, w - 12.0, s, 15.0, c(INK).with_alpha(a));
            if i > 0 {
                self.arrow((x - gap + 5.0, y), (x - 5.0, y), a, 1.8, white(0.55));
            }
        }
    }
    /// A sheet of paper with text lines.
    pub fn page(&mut self, x: f32, y: f32, w: f32, h: f32, col: u32, a: f32) {
        self.card(x, y, w, h, col, a);
        let rows = ((h - 14.0) / 9.0) as usize;
        for i in 0..rows {
            let l = (w - 16.0) * (0.55 + 0.45 * hash01(i as u32, x as u32));
            self.fill(x + 8.0, y + 9.0 + i as f32 * 9.0, l, 3.5, 1.5, c(col).with_alpha(0.45 * a));
        }
    }
    /// A person: head and shoulders.
    pub fn person(&mut self, x: f32, y: f32, s: f32, col: u32, a: f32) {
        self.dot(x, y - s * 0.55, s * 0.38, c(col).with_alpha(a));
        self.fill(x - s * 0.62, y - s * 0.05, s * 1.24, s * 0.75, s * 0.36, c(col).with_alpha(a));
    }
    /// A laptop with something on its screen.
    pub fn laptop(&mut self, x: f32, y: f32, w: f32, col: u32, a: f32) {
        let h = w * 0.6;
        self.card(x - w / 2.0, y - h, w, h, col, a);
        self.fill(x - w * 0.62, y + 3.0, w * 1.24, 7.0, 3.5, c(col).with_alpha(0.6 * a));
    }

    // ---- the hand ----

    /// One slider in the strip under the picture. `of` says how many there will be.
    pub fn slider(&mut self, i: usize, of: usize, label: &str, shown: &str, lo: f32, hi: f32) -> f32 {
        if self.hands && !self.thumb {
            let cols = self.strip.columns(of.max(1), 18.0);
            if let Some(b) = cols.get(self.sliders).copied() {
                self.sliders += 1;
                let vw = self.ui.text_width(shown, 12.0, Font::Mono);
                let size = 12.0;
                let top = Rect::new(b.x, b.y, b.w, 16.0);
                let label = fit(self.ui, label, (b.w - vw - 10.0).max(20.0), size);
                let l = self.ui.at(top, 0.0, (b.w - vw - 6.0).max(10.0), b.y, 16.0);
                self.ui.label(l, &label, size, Font::Medium, c(INK).with_alpha(0.85));
                let v = self.ui.at(top, b.w - vw - 4.0, vw + 4.0, b.y, 16.0);
                self.ui.text.draw_in(self.ui.canvas, shown, v, size, Font::Mono, c(TEAL), 0.5);
                self.track(id2("course-slider", i), Rect::new(b.x, b.y + 17.0, b.w, 22.0), i, lo, hi, &label, shown);
            }
        }
        self.v[i] = self.v[i].clamp(lo, hi);
        self.v[i]
    }
    /// As `slider`, in whole steps.
    pub fn pick(&mut self, i: usize, of: usize, label: &str, shown: &str, hi: usize) -> usize {
        self.slider(i, of, label, shown, 0.0, hi as f32);
        if !self.ui.input.down {
            self.v[i] = self.v[i].round();
        }
        self.v[i].round() as usize
    }
    /// The rail and knob in the stage's own colours (the theme's slider is made for light pages).
    #[allow(clippy::too_many_arguments)]
    fn track(&mut self, wid: u64, r: Rect, i: usize, lo: f32, hi: f32, label: &str, shown: &str) {
        use modeldive_ui::a11y::{Node, Role};
        modeldive_ui::audit::record("slider", label);
        let focused = self.ui.focus_stop(wid, r, false);
        let mut node = Node::new(wid, Role::Slider, label, r);
        node.value = Some(shown.to_string());
        self.ui.a11y_node(node);
        let hot = self.ui.hover(r);
        if hot {
            self.ui.set_cursor(Cursor::Hand);
            if self.ui.input.pressed {
                self.ui.state.active = Some(wid);
            }
        }
        let rtl = self.ui.state.rtl;
        if self.ui.state.active == Some(wid) {
            if self.ui.input.down {
                let u = ((self.ui.input.mouse.0 - r.x - 8.0) / (r.w - 16.0).max(1.0)).clamp(0.0, 1.0);
                self.v[i] = lerp(lo, hi, if rtl { 1.0 - u } else { u });
            } else {
                self.ui.state.active = None;
            }
        }
        if focused {
            use modeldive_ui::Key;
            let step = (hi - lo) / if hi - lo <= 24.0 && lo == 0.0 && hi.fract() == 0.0 && hi > 1.5 { hi } else { 20.0 };
            let (back, on) = if rtl { (Key::Right, Key::Left) } else { (Key::Left, Key::Right) };
            if self.ui.input.key(back) {
                self.v[i] = (self.v[i] - step).max(lo);
            }
            if self.ui.input.key(on) {
                self.v[i] = (self.v[i] + step).min(hi);
            }
            self.ui.focus_ring(r);
        }
        let u = ((self.v[i] - lo) / (hi - lo)).clamp(0.0, 1.0);
        let y = r.y + r.h / 2.0;
        let (a, b) = (r.x + 8.0, r.right() - 8.0);
        let x = if rtl { lerp(b, a, u) } else { lerp(a, b, u) };
        self.ui.canvas.fill_round_rect(Rect::new(a, y - 2.5, b - a, 5.0), 2.5, white(0.14));
        let done = if rtl { Rect::new(x, y - 2.5, b - x, 5.0) } else { Rect::new(a, y - 2.5, x - a, 5.0) };
        self.ui.canvas.fill_round_rect(done, 2.5, c(TEAL));
        self.ui.canvas.fill_circle(x, y, if hot || self.ui.state.active == Some(wid) { 8.5 } else { 7.5 }, c(INK));
        self.ui.canvas.fill_circle(x, y, 3.0, c(TEAL));
    }
    /// A point on the sheet to drag: `v[i]`, `v[i + 1]` hold its place.
    pub fn drag(&mut self, i: usize, lo: (f32, f32), hi: (f32, f32), col: u32) -> (f32, f32) {
        let wid = id2("course-drag", i);
        let (x, y) = (self.v[i].clamp(lo.0, hi.0), self.v[i + 1].clamp(lo.1, hi.1));
        let (px, py) = self.p(x, y);
        let hit = Rect::new(px - 16.0, py - 16.0, 32.0, 32.0);
        if self.hands && !self.thumb {
            if self.ui.hover(hit) || self.ui.state.active == Some(wid) {
                self.ui.set_cursor(Cursor::Hand);
            }
            if self.ui.hover(hit) && self.ui.input.pressed {
                self.ui.state.active = Some(wid);
            }
            if self.ui.state.active == Some(wid) {
                if self.ui.input.down {
                    let (mx, my) = self.ui.input.mouse;
                    self.v[i] = ((mx - self.x0) / self.k).clamp(lo.0, hi.0);
                    self.v[i + 1] = ((my - self.y0) / self.k).clamp(lo.1, hi.1);
                } else {
                    self.ui.state.active = None;
                }
            }
            self.ring(x, y, 15.0, 1.5, c(col).with_alpha(0.5));
        }
        self.dot(x, y, 8.0, c(col));
        self.dot(x, y, 3.0, c(INK));
        (x, y)
    }
    /// Something to click (true on the click).
    pub fn click(&mut self, x: f32, y: f32, w: f32, h: f32, label: &str) -> bool {
        if !self.hands || self.thumb {
            return false;
        }
        let r = self.r(x, y, w, h);
        if self.ui.hover(r) {
            self.ui.set_cursor(Cursor::Hand);
            self.frame(x, y, w, h, 7.0, white(0.6));
        }
        self.ui.clicked(r) | self.ui.a11y_control(modeldive_ui::a11y::Role::Button, r, label, false)
    }
}

/// `v` with an alpha multiplied in.
pub fn dim(v: u32, k: f32) -> Color {
    mixed(c(v), k)
}
/// Numbers as the pictures write them.
pub fn n0(v: f32) -> String {
    let s = format!("{v:.0}");
    if s == "-0" { "0".into() } else { s.replace('-', "−") }
}
pub fn n1(v: f32) -> String {
    let s = format!("{v:.1}");
    if s == "-0.0" { "0.0".into() } else { s.replace('-', "−") }
}
pub fn n2(v: f32) -> String {
    let s = format!("{v:.2}");
    if s == "-0.00" { "0.00".into() } else { s.replace('-', "−") }
}
pub fn pct(v: f32) -> String {
    format!("{:.0}%", v * 100.0)
}
pub fn soft(k: f32) -> f32 {
    ease(Ease::Smooth, k)
}

/// `s` cut with an ellipsis so it is no wider than `w`.
pub fn fit(ui: &mut Ui, s: &str, w: f32, size: f32) -> String {
    if ui.text_width(s, size, Font::Medium) <= w {
        return s.to_string();
    }
    let mut out = s.to_string();
    while out.pop().is_some() {
        let cut = format!("{}…", out.trim_end());
        if ui.text_width(&cut, size, Font::Medium) <= w {
            return cut;
        }
    }
    String::new()
}
