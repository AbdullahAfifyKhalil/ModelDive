//! Plays one lesson on the dark stage: its scenes with a spoken sentence each, something to try
//! by hand, a question, the formula with real numbers (foundations), and the way to the view
//! that shows it for real. The course page and the sheet over a view both use it.

use super::lessons::Lesson;
use super::stage::{self, *};
use super::{speech, SPEEDS};
use crate::components::playback::{transport, Event, Transport};
use crate::foundations::Evidence;
use crate::lang::{tr, tr_dyn, trf};
use crate::settings::Settings;
use crate::views::math_tex::{self, Kind, Node};
use crate::voice::{Speaker, State};
use modeldive_ui::canvas::Rect;
use modeldive_ui::motion::{phase, Ease};
use modeldive_ui::{id, Cursor, Font, Ui};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Scene(usize),
    Try,
    Quiz,
    Work,
    See,
}

/// What the person asked for that the player cannot do itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Out {
    None,
    /// The last step was reached: the lesson counts as done.
    Done,
    /// Open the view that shows it for real.
    Open,
    /// On to the next lesson.
    Next,
    /// Exercises about this lesson.
    Practise,
}

pub struct Player {
    pub lesson: &'static Lesson,
    pub step: usize,
    pub t: f32,
    pub playing: bool,
    pub speed: usize,
    pub hand: Hand,
    /// The answer chosen last.
    pub answer: Option<usize>,
    pub evidence: Option<Evidence>,
    /// Over a view: it ends on the user's own numbers, with nothing to open after it.
    pub sheet: bool,
    speaker: Speaker,
    spoken: Option<usize>,
    finished_at: Option<f32>,
    last_time: f64,
    scrub: bool,
    /// Boxes of the last picture's texts (tests).
    pub boxes: Vec<(Rect, String)>,
    pub stretch: f32,
    pub bounds: Rect,
}

/// Seconds a sentence needs to be read.
pub fn duration(text: &str) -> f32 {
    (text.chars().count() as f32 / 15.0 + 3.0).clamp(6.5, 16.0)
}

/// A number short enough for a formula.
pub fn short(v: f32) -> String {
    let a = v.abs();
    if !v.is_finite() {
        return "∞".into();
    }
    if a >= 1e5 || (a > 0.0 && a < 1e-3) {
        let e = a.log10().floor();
        let m = format!("{:.2}", v as f64 / 10f64.powi(e as i32));
        return format!("{}e{}", m.trim_end_matches('0').trim_end_matches('.'), e as i32).replace('-', "−");
    }
    let s = if a >= 100.0 { format!("{v:.1}") } else { format!("{v:.3}") };
    let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
    if s == "-0" { "0".into() } else { s.replace('-', "−") }
}

/// The letters of a node without its powers: `a_1` and `a1` are the same name.
fn name_of(n: &Node) -> String {
    match n {
        Node::Atom(s, _) => s.clone(),
        Node::Seq(v) => v.iter().map(name_of).collect(),
        Node::Scripts(b, _, sub) => name_of(b) + &sub.as_ref().map(|s| name_of(s)).unwrap_or_default(),
        Node::Sym(_, x) => name_of(x),
        _ => String::new(),
    }
}

/// The formula with every known name replaced by its number, each marked as symbol `v<i>`.
pub fn with_values(n: &Node, names: &[String], values: &[f32]) -> Node {
    let number = |i: usize| Node::Sym(format!("v{i}"), Box::new(Node::Atom(short(values[i]), Kind::Num)));
    let find = |s: &str| names.iter().position(|m| !s.is_empty() && m == s);
    let go = |x: &Node| Box::new(with_values(x, names, values));
    match n {
        Node::Atom(s, k) if *k != Kind::Op && *k != Kind::Num => find(s).map(number).unwrap_or_else(|| n.clone()),
        Node::Scripts(b, sup, sub) => match find(&name_of(n)) {
            Some(i) => match sup {
                Some(p) => {
                    let base = if values[i] < 0.0 { Node::Delim("(".into(), Box::new(number(i)), ")".into()) } else { number(i) };
                    Node::Scripts(Box::new(base), Some(go(p)), None)
                }
                None => number(i),
            },
            None => Node::Scripts(go(b), sup.as_ref().map(|x| go(x)), sub.clone()),
        },
        Node::Seq(v) => {
            let mut out: Vec<Node> = Vec::new();
            let is_number = |x: &Node| match x {
                Node::Sym(..) | Node::Atom(_, Kind::Num) => true,
                Node::Scripts(b, ..) => matches!(**b, Node::Sym(..) | Node::Delim(..)),
                Node::Delim(_, x, _) => matches!(**x, Node::Sym(..)),
                _ => false,
            };
            // Names written as two items, like `x1`, are joined first.
            let mut i = 0;
            while i < v.len() {
                let mut item = with_values(&v[i], names, values);
                if i + 1 < v.len() && matches!((&v[i], &v[i + 1]), (Node::Atom(_, Kind::Var), Node::Atom(_, Kind::Num))) {
                    if let Some(k) = find(&(name_of(&v[i]) + &name_of(&v[i + 1]))) {
                        item = number(k);
                        i += 1;
                    }
                }
                // Side by side means "times": say so between numbers.
                if out.last().is_some_and(is_number) && (is_number(&item) || matches!(item, Node::Sqrt(..))) {
                    out.push(Node::Atom("·".into(), Kind::Op));
                }
                // A negative number after a sign gets brackets.
                let negative = matches!(&item, Node::Sym(id, _) if id[1..].parse::<usize>().is_ok_and(|k| values.get(k).is_some_and(|v| *v < 0.0)));
                if negative && out.last().is_some_and(|p| matches!(p, Node::Atom(s, Kind::Op) if s != "=" && s != "(")) {
                    item = Node::Delim("(".into(), Box::new(item), ")".into());
                }
                out.push(item);
                i += 1;
            }
            Node::Seq(out)
        }
        Node::Frac(a, b) => Node::Frac(go(a), go(b)),
        Node::Sqrt(r, x) => Node::Sqrt(r.clone(), go(x)),
        Node::Big(s, a, b) => Node::Big(s.clone(), a.clone(), b.clone()),
        Node::Delim(l, x, r) => Node::Delim(l.clone(), go(x), r.clone()),
        Node::Sym(_, x) => with_values(x, names, values),
        Node::Matrix(rows) => Node::Matrix(rows.iter().map(|r| r.iter().map(|x| with_values(x, names, values)).collect()).collect()),
        Node::Accent(x, _) => find(&name_of(x)).map(number).unwrap_or_else(|| n.clone()),
        _ => n.clone(),
    }
}

/// A button in the stage's own colours.
pub fn stage_button(ui: &mut Ui, r: Rect, label: &str, strong: bool) -> bool {
    modeldive_ui::audit::record("button", label);
    let hot = ui.hover(r);
    let col = c(if strong { TEAL } else { INK });
    ui.canvas.fill_round_rect(r, 7.0, col.with_alpha(match (strong, hot) { (true, true) => 0.42, (true, false) => 0.28, (false, true) => 0.14, _ => 0.06 }));
    ui.canvas.stroke_round_rect(r, 7.0, 1.0, col.with_alpha(if strong { 0.75 } else { 0.2 }));
    let s = fit(ui, label, r.w - 12.0, 12.5);
    ui.label_center(r, &s, 12.5, Font::Medium, c(INK));
    if hot {
        ui.set_cursor(Cursor::Hand);
        if s != label {
            ui.tooltip(r, label);
        }
    }
    ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, label, false)
}

impl Player {
    pub fn new(lesson: &'static Lesson, evidence: Option<Evidence>, sheet: bool) -> Player {
        Player { lesson, step: 0, t: 0.0, playing: true, speed: 1, hand: lesson.hand, answer: None, evidence, sheet, speaker: Speaker::default(), spoken: None, finished_at: None, last_time: 0.0, scrub: false, boxes: Vec::new(), stretch: 1.0, bounds: Rect::default() }
    }

    pub fn steps(&self) -> Vec<Step> {
        let mut v: Vec<Step> = (0..self.lesson.say.len()).map(Step::Scene).collect();
        v.push(Step::Try);
        if self.lesson.quiz.is_some() {
            v.push(Step::Quiz);
        }
        if self.lesson.work.is_some() {
            v.push(Step::Work);
        }
        if !self.sheet {
            v.push(Step::See);
        }
        v
    }
    pub fn now(&self) -> Step {
        let s = self.steps();
        s[self.step.min(s.len() - 1)]
    }
    pub fn step_name(&self, s: Step) -> String {
        match s {
            Step::Scene(i) => trf("scene {} of {}", &[&(i + 1), &self.lesson.say.len()]),
            Step::Try => tr("Try it"),
            Step::Quiz => tr("One question"),
            Step::Work => tr("And here it is at work"),
            Step::See => tr("See it for real"),
        }
    }
    /// What is said (and written) at a step.
    pub fn words(&self, s: Step) -> String {
        match s {
            Step::Scene(i) => tr_dyn(self.lesson.say[i]),
            Step::Try => tr_dyn(self.lesson.task),
            Step::Quiz => self.lesson.quiz.as_ref().map(|q| tr_dyn(q.ask)).unwrap_or_default(),
            Step::Work => match &self.evidence {
                Some(e) if !e.what.is_empty() => e.what.clone(),
                _ => tr("An example with small numbers. Each value drops into its place in the formula."),
            },
            Step::See => trf("Now see it for real in {}.", &[&tr_dyn(crate::shell::sidebar::display_name(self.lesson.view))]),
        }
    }

    pub fn go(&mut self, step: usize) {
        self.step = step.min(self.steps().len() - 1);
        self.t = 0.0;
        self.finished_at = None;
        self.hush();
    }
    pub fn hush(&mut self) {
        self.speaker.stop();
        self.spoken = None;
    }
    pub fn error(&self) -> Option<String> {
        self.speaker.error.clone()
    }
    pub fn seconds(&self, s: Step) -> f32 {
        match s {
            Step::Scene(_) => duration(&self.words(s)),
            _ => 5.0,
        }
    }

    /// The clock and the voice. Scenes follow each other; from "try it" on the person leads.
    fn tick(&mut self, ui: &mut Ui, settings: &Settings, voice: usize) {
        let now = ui.input.time;
        let gap = now - self.last_time;
        if self.last_time > 0.0 && gap > 1.5 && !ui.state.reduced_motion {
            // Back after a while: say it again.
            self.hush();
        }
        let dt = if self.last_time > 0.0 { gap.clamp(0.0, 0.1) as f32 } else { 0.0 };
        self.last_time = now;
        self.speaker.beat();
        let state = self.speaker.poll();
        let step = self.now();
        if !self.playing {
            return;
        }
        let narrate = settings.course_voice && !speech::quiet();
        if narrate && self.spoken != Some(self.step) {
            let (how, fallback) = speech::how(settings, voice, SPEEDS[self.speed].1);
            let words = self.words(step);
            self.speaker.speak(&words, &how, fallback);
            self.spoken = Some(self.step);
            self.finished_at = None;
        } else if narrate && state == State::Finished && self.finished_at.is_none() {
            self.finished_at = Some(self.t);
        }
        if ui.state.reduced_motion {
            // Still pictures; the voice is kept alive with a slow beat.
            if narrate && matches!(state, State::Speaking | State::Fetching) {
                ui.wake_in(0.3);
            }
            return;
        }
        let moving = matches!(step, Step::Scene(_)) || (step == Step::Work && self.t < 8.0);
        if moving {
            ui.state.animating = true;
            self.t += dt * SPEEDS[self.speed].1;
        } else if narrate && matches!(state, State::Speaking | State::Fetching) {
            ui.wake_in(0.3);
        }
        if let Step::Scene(_) = step {
            let long = self.seconds(step);
            let over = if narrate { self.finished_at.is_some_and(|at| self.t > at + 0.8 && self.t >= long * 0.6) } else { self.t >= long };
            if over {
                self.go(self.step + 1);
            }
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, settings: &mut Settings, voice: usize, r: Rect) -> Out {
        let _digits = crate::lang::PlainDigits::hold();
        self.tick(ui, settings, voice);
        ui.canvas.fill_round_rect(r, 12.0, c(BG));
        ui.canvas.push_clip(r);
        let step = self.now();
        let last = self.step + 1 == self.steps().len();
        let mut out = if last { Out::Done } else { Out::None };
        let (bar, body) = r.take_bottom(44.0);
        let body = body.pad(18.0, 12.0, 18.0, 0.0);
        match step {
            Step::Scene(_) | Step::Try => self.picture(ui, body, step),
            Step::Quiz => self.question(ui, body),
            Step::Work => self.at_work(ui, body),
            Step::See => {
                if self.see(ui, body) {
                    out = Out::Open;
                }
            }
        }
        match self.controls(ui, settings, bar.pad(16.0, 4.0, 16.0, 8.0), last) {
            Out::None => {}
            o => out = o,
        }
        ui.canvas.pop_clip();
        out
    }

    fn toggle(&mut self) {
        self.playing = !self.playing;
        self.hush();
        if self.playing && settled(self.t) {
            self.t = 0.0;
        }
    }

    fn picture(&mut self, ui: &mut Ui, r: Rect, step: Step) {
        let words = self.words(step);
        let hands = step == Step::Try;
        let size = if r.w < 520.0 { 15.0 } else { 17.0 };
        let tw = r.w.min(820.0);
        let th = ui.paragraph_height(tw, &words, size, Font::Medium);
        let under = th + if hands { 42.0 + 24.0 + 14.0 } else { 18.0 };
        let (text, pic) = r.take_bottom(under.min(r.h * 0.6));
        let tx = Rect::new(r.x + (r.w - tw) / 2.0, text.y + 8.0, tw, th);
        let strip = Rect::new(tx.x.max(r.x) + tw * 0.04, tx.bottom() + 28.0, tw * 0.92, 42.0);
        let t = if ui.state.reduced_motion || (!hands && self.t > 3000.0) { 60.0 } else if hands { 6.0 } else { self.t };
        let n = match step {
            Step::Scene(i) => i,
            _ => self.lesson.say.len(),
        };
        let (result, boxes) = {
            let mut s = Stage::new(ui, pic, strip, t, n, hands, &mut self.hand);
            s.stretch = self.stretch;
            self.bounds = s.r(0.0, 0.0, W, H);
            (self.lesson.pic)(&mut s);
            (std::mem::take(&mut s.result), std::mem::take(&mut s.boxes))
        };
        self.boxes = boxes;
        // The sentence, centred under the picture.
        let lines = ui.text.wrap(&words, tw, size, Font::Medium, ui.canvas.scale);
        let a = if hands || ui.state.reduced_motion || !self.playing { 1.0 } else { 0.6 + 0.4 * phase(self.t, 0.0, 0.4, Ease::OutCubic) };
        for (i, l) in lines.iter().enumerate() {
            ui.label_center(Rect::new(tx.x, tx.y + i as f32 * size * 1.5, tw, size * 1.5), l, size, Font::Medium, c(INK).with_alpha(a));
        }
        if hands && !result.is_empty() {
            let rr = Rect::new(tx.x, tx.bottom() + 2.0, tw, 22.0);
            let s = fit(ui, &result, tw, 14.0);
            ui.label_center(rr, &s, 14.0, Font::Bold, c(GOLD));
        }
    }

    fn question(&mut self, ui: &mut Ui, r: Rect) {
        let Some(q) = self.lesson.quiz.as_ref() else { return };
        let w = r.w.min(640.0);
        let x = r.x + (r.w - w) / 2.0;
        let small = r.h < 330.0;
        let ask = tr_dyn(q.ask);
        let qs = if small { 16.0 } else { 20.0 };
        let qh = ui.paragraph_height(w, &ask, qs, Font::Bold);
        let pad = if small { 7.0 } else { 11.0 };
        let texts: Vec<(String, String)> = q.answers.iter().map(|a| (tr_dyn(a.0), tr_dyn(a.1))).collect();
        let hs = card_heights(ui, w, &texts, self.answer, pad);
        let total = qh + 14.0 + hs.iter().sum::<f32>() + 2.0 * 8.0;
        let mut y = r.y + ((r.h - total) / 2.0).max(0.0);
        for (i, l) in ui.text.wrap(&ask, w, qs, Font::Bold, ui.canvas.scale).iter().enumerate() {
            ui.label_center(Rect::new(x, y + i as f32 * qs * 1.5, w, qs * 1.5), l, qs, Font::Bold, c(INK));
        }
        y += qh + 14.0;
        answer_cards(ui, x, y, w, &texts, q.right, pad, &mut self.answer);
    }

    /// The formula, then the same formula with the numbers flying in.
    fn at_work(&mut self, ui: &mut Ui, r: Rect) {
        let Some((example, numbers)) = self.lesson.work else { return };
        let ev = self.evidence.as_ref();
        let own = ev.and_then(|e| e.formula.clone());
        // Values without a formula of their own belong to the example's only when they are the same names.
        let mut values: Vec<(String, f32)> = match ev {
            Some(e) if own.is_some() || !e.values.is_empty() => e.values.clone(),
            _ => numbers().into_iter().map(|(n, v)| (n.to_string(), v)).collect(),
        };
        values.truncate(10);
        let formula = own.unwrap_or_else(|| example.to_string());
        let node = math_tex::parse(&formula);
        let names: Vec<String> = values.iter().map(|v| name_of(&math_tex::parse(&v.0)).replace(['_', ' '], "")).collect();
        let nums: Vec<f32> = values.iter().map(|v| v.1).collect();
        let filled = with_values(&node, &names, &nums);
        let words = self.words(Step::Work);
        let tw = r.w.min(760.0);
        let th = ui.paragraph_height(tw, &words, 15.5, Font::Medium);
        for (i, l) in ui.text.wrap(&words, tw, 15.5, Font::Medium, ui.canvas.scale).iter().enumerate() {
            ui.label_center(Rect::new(r.x + (r.w - tw) / 2.0, r.y + i as f32 * 23.25, tw, 23.0), l, 15.5, Font::Medium, c(INK));
        }
        let area = r.pad(0.0, th + 8.0, 0.0, 8.0);
        let still = ui.state.reduced_motion || !self.playing && settled(self.t);
        let t = if still { 60.0 } else { self.t };
        // Chips along the bottom, in as many rows as they need.
        let cell = |ui: &mut Ui, i: usize| ui.text_width(&format!("{} = {}", values[i].0, short(values[i].1)), 14.0, Font::Mono) + 22.0;
        let widths: Vec<f32> = (0..values.len()).map(|i| cell(ui, i)).collect();
        let mut rows: Vec<Vec<usize>> = vec![vec![]];
        let mut used = 0.0;
        for (i, w) in widths.iter().enumerate() {
            if used + w > area.w && !rows[rows.len() - 1].is_empty() {
                rows.push(vec![]);
                used = 0.0;
            }
            used += w + 8.0;
            let n = rows.len() - 1;
            rows[n].push(i);
        }
        let chips_h = rows.len() as f32 * 34.0;
        let fields = area.pad(0.0, 0.0, 0.0, chips_h + 6.0);
        let mut chip_at = vec![(0.0, 0.0); values.len()];
        for (k, row) in rows.iter().enumerate() {
            let w: f32 = row.iter().map(|i| widths[*i] + 8.0).sum::<f32>() - 8.0;
            let mut x = area.x + (area.w - w) / 2.0;
            for i in row {
                let b = Rect::new(x, area.bottom() - chips_h + k as f32 * 34.0, widths[*i], 28.0);
                let col = c(if *i + 1 == values.len() { GOLD } else { HUES[*i % 4] });
                ui.canvas.fill_round_rect(b, 7.0, col.with_alpha(0.15));
                ui.canvas.stroke_round_rect(b, 7.0, 1.0, col.with_alpha(0.5));
                ui.text.draw_in(ui.canvas, &format!("{} = {}", names[*i], short(nums[*i])), b, 14.0, Font::Mono, c(INK), 0.5);
                chip_at[*i] = (b.x + b.w / 2.0, b.y + 14.0);
                x += widths[*i] + 8.0;
            }
        }
        let n = values.len();
        // The result comes last.
        let lands = |i: usize| 1.6 + 0.55 * i as f32 + if i + 1 == n { 0.5 } else { 0.0 };
        let arrived = move |i: usize| phase(t, lands(i), 0.7, Ease::InOutCubic);
        let hue = move |s: &str| {
            let i = s.trim_start_matches('v').parse::<usize>().unwrap_or(0);
            c(if i + 1 == n { GOLD } else { HUES[i % 4] }).with_alpha(if arrived(i) >= 1.0 { 1.0 } else { 0.0 })
        };
        let style = |hue: Box<dyn Fn(&str) -> modeldive_ui::canvas::Color>| math_tex::Style { var: c(TEAL), ink: c(INK), num: c(INK), op: c(MUTED), sym: hue, hot: None, glow: c(GOLD) };
        let half = fields.h / 2.0;
        let size = (half * 0.42).clamp(15.0, 34.0);
        let mut hits = Vec::new();
        for (k, f) in [&node, &filled].iter().enumerate() {
            let row = Rect::new(fields.x + 8.0, fields.y + k as f32 * half, fields.w - 16.0, half);
            // As `formula` shrinks it to fit, so that it can be centred.
            let mut s = size;
            let mut b = math_tex::measure(ui, f, s);
            while (b.w > row.w || b.a + b.d > row.h - 4.0) && s > 9.5 {
                s *= 0.94;
                b = math_tex::measure(ui, f, s);
            }
            let at = Rect::new(row.x + (row.w - b.w).max(0.0) / 2.0, row.y + (row.h - b.a - b.d) / 2.0, b.w + 2.0, row.h);
            let reveal = if k == 0 { phase(t, 0.0, 1.2, Ease::OutCubic) } else { 1.0 };
            if k == 1 && t < 1.0 {
                continue;
            }
            hits.clear();
            math_tex::formula(ui, f, at, s, &style(Box::new(hue)), reveal, &mut hits);
        }
        for h in &hits {
            let Some(i) = h.id.trim_start_matches('v').parse::<usize>().ok().filter(|i| *i < n) else { continue };
            let k = arrived(i);
            if k > 0.0 && k < 1.0 {
                let to = (h.rect.x + h.rect.w / 2.0, h.rect.y + h.rect.h / 2.0);
                let (x, y) = (lerp(chip_at[i].0, to.0, k), lerp(chip_at[i].1, to.1, k));
                ui.text.draw_in(ui.canvas, &short(nums[i]), Rect::new(x - 60.0, y - 12.0, 120.0, 24.0), 17.0, Font::Mono, c(if i + 1 == n { GOLD } else { HUES[i % 4] }), 0.5);
            }
        }
    }

    fn see(&mut self, ui: &mut Ui, r: Rect) -> bool {
        let guide = crate::components::motion_previews::guide_for(self.lesson.view);
        let words = self.words(Step::See);
        let w = r.w.min(560.0);
        let x = r.x + (r.w - w) / 2.0;
        let ph = (r.h - 96.0).clamp(80.0, 280.0);
        let y = r.y + ((r.h - ph - 90.0) / 2.0).max(0.0);
        crate::components::motion_previews::draw_preview(ui, Rect::new(x, y, w, ph), guide.kind, modeldive_ui::canvas::Color::hex(guide.accent_hex));
        let s = fit(ui, &words, w, 16.0);
        ui.label_center(Rect::new(x, y + ph + 8.0, w, 26.0), &s, 16.0, Font::Medium, c(INK));
        let label = trf("Open {}", &[&tr_dyn(crate::shell::sidebar::display_name(self.lesson.view))]);
        let bw = (ui.text_width(&label, 12.5, Font::Medium) + 36.0).clamp(140.0, w);
        stage_button(ui, Rect::new(x + (w - bw) / 2.0, y + ph + 42.0, bw, 34.0), &label, true)
    }

    /// The bar: `Out::Next` or `Out::Practise` when one of these was pressed.
    fn controls(&mut self, ui: &mut Ui, settings: &mut Settings, r: Rect, last: bool) -> Out {
        let steps = self.steps();
        // The strong button: what comes next, when the person leads.
        let mut out = Out::None;
        let step = self.now();
        let mut bar_r = r;
        let label = match step {
            Step::Scene(_) => None,
            _ if last && self.sheet => None,
            _ if last => Some(tr("Next lesson")),
            _ => Some(tr("Continue")),
        };
        if let Some(l) = label {
            let w = (ui.text_width(&l, 12.5, Font::Medium) + 30.0).min(r.w * 0.4);
            let b = ui.at(r, r.w - w, w, r.y, 30.0);
            if stage_button(ui, b, &l, true) {
                if last {
                    out = Out::Next;
                } else {
                    self.go(self.step + 1);
                }
            }
            bar_r = ui.at(r, 0.0, r.w - w - 12.0, r.y, r.h);
            if last && r.w > 520.0 && super::practice::drills_of(self.lesson).next().is_some() {
                let l = tr("Practise this");
                let w = (ui.text_width(&l, 12.5, Font::Medium) + 30.0).min(r.w * 0.3);
                if stage_button(ui, ui.at(bar_r, bar_r.w - w, w, r.y, 30.0), &l, false) {
                    out = Out::Practise;
                }
                bar_r = ui.at(bar_r, 0.0, bar_r.w - w - 12.0, r.y, r.h);
            }
        }
        // The voice switch.
        let vw = 30.0;
        let vr = ui.at(bar_r, bar_r.w - vw, vw, bar_r.y, 28.0);
        speaker_button(ui, vr, &mut settings.course_voice);
        if !settings.course_voice && self.spoken.is_some() {
            self.hush();
        }
        bar_r = ui.at(bar_r, 0.0, bar_r.w - vw - 8.0, bar_r.y, bar_r.h);
        let durs: Vec<f32> = steps.iter().map(|s| self.seconds(*s)).collect();
        let d = durs[self.step].max(1e-3);
        let speeds: Vec<String> = SPEEDS.iter().map(|s| s.0.to_string()).collect();
        let names: Vec<String> = steps.iter().map(|s| self.step_name(*s)).collect();
        let tip = |i: usize| names.get(i).cloned().unwrap_or_default();
        let bar = Transport {
            playing: self.playing && matches!(step, Step::Scene(_)),
            position: self.step as f32 + if matches!(step, Step::Scene(_)) { (self.t / d).clamp(0.0, 1.0) } else { 1.0 },
            len: steps.len(),
            speeds: &speeds,
            speed: self.speed,
            start: false,
            ticks: None,
            segments: Some(&durs),
            tip: Some(&tip),
            count: format!("{} / {}", self.step + 1, steps.len()),
            extra_w: 0.0,
            ink: c(INK),
            accent: c(TEAL),
        };
        let wid = id("course-rail");
        let was = self.scrub;
        let (events, _) = transport(ui, Rect::new(bar_r.x, bar_r.y, bar_r.w, 28.0), wid, &bar);
        self.scrub = ui.state.active == Some(wid);
        for e in events {
            match e {
                Event::Back if self.t > 1.5 && matches!(step, Step::Scene(_)) => self.go(self.step),
                Event::Back => self.go(self.step.saturating_sub(1)),
                Event::Next => {
                    if !last {
                        self.go(self.step + 1);
                    }
                }
                Event::Toggle if !matches!(step, Step::Scene(_)) => {
                    // Play from here means: hear the lesson again.
                    self.playing = true;
                    self.go(0);
                }
                Event::Toggle => self.toggle(),
                Event::Speed(k) => {
                    self.speed = k;
                    self.hush();
                }
                Event::Seek(p) => {
                    let i = (p.floor() as usize).min(steps.len() - 1);
                    if i != self.step {
                        self.go(i);
                    }
                    self.t = (p - i as f32).clamp(0.0, 1.0) * durs[i];
                    self.hush();
                    self.spoken = Some(self.step);
                    ui.state.animating = true;
                }
                Event::Start => self.go(0),
            }
        }
        if was && !self.scrub {
            // Say the scene from its start after a scrub.
            self.spoken = None;
            if settings.course_voice && self.playing && !speech::quiet() {
                self.t = 0.0;
            }
        }
        out
    }
}

/// Past the point where every picture has settled.
fn settled(t: f32) -> bool {
    t > 15.0
}

/// A small loudspeaker that turns the voice on and off.
fn speaker_button(ui: &mut Ui, r: Rect, on: &mut bool) {
    let label = if *on { tr("Voice on") } else { tr("Voice off") };
    let hot = ui.hover(r);
    let col = c(if *on { TEAL } else { MUTED });
    ui.canvas.fill_round_rect(r, 6.0, col.with_alpha(if hot { 0.28 } else { 0.12 }));
    let (x, y) = (r.x + r.w / 2.0 - 4.0, r.y + r.h / 2.0);
    ui.canvas.fill_rect(Rect::new(x - 5.0, y - 3.0, 4.0, 6.0), col);
    ui.canvas.fill_triangle([(x - 3.0, y), (x + 3.0, y - 7.0), (x + 3.0, y + 7.0)], col);
    if *on {
        for i in 1..3 {
            let q = 3.0 + 3.5 * i as f32;
            let pts: Vec<(f32, f32)> = (-4..=4).map(|j| j as f32 * 0.2).map(|g| (x + 1.0 + q * g.cos(), y + q * g.sin())).collect();
            ui.canvas.polyline(&pts, 1.5, col);
        }
    } else {
        ui.canvas.line(x + 6.0, y - 4.0, x + 13.0, y + 4.0, 1.6, col);
        ui.canvas.line(x + 13.0, y - 4.0, x + 6.0, y + 4.0, 1.6, col);
    }
    if hot {
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(r, label.clone());
    }
    modeldive_ui::audit::record("button", &label);
    if ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, &label, *on) {
        *on = !*on;
    }
}

/// A picture without words for the lesson list.
pub fn thumb(ui: &mut Ui, lesson: &'static Lesson, r: Rect, t: Option<f32>) {
    let _digits = crate::lang::PlainDigits::hold();
    ui.canvas.fill_round_rect(r, 8.0, c(BG));
    ui.canvas.push_clip(r);
    let mut hand = lesson.hand;
    let n = if t.is_some() { 0 } else { lesson.say.len() - 1 };
    let mut s = stage::Stage::new(ui, r.inset(4.0), Rect::default(), t.unwrap_or(6.0), n, false, &mut hand);
    s.thumb = true;
    (lesson.pic)(&mut s);
    ui.canvas.pop_clip();
}

/// Every card has room for its answer; the chosen one also for its explanation.
pub fn card_heights(ui: &mut Ui, w: f32, texts: &[(String, String)], chosen: Option<usize>, pad: f32) -> Vec<f32> {
    texts.iter().enumerate().map(|(i, t)| (ui.paragraph_height(w - 60.0, &t.0, 15.0, Font::Medium) + if chosen == Some(i) { ui.paragraph_height(w - 60.0, &t.1, 13.5, Font::Regular) + 2.0 } else { 0.0 }).max(22.0) + 2.0 * pad).collect()
}

/// The answers of a question, with the explanation under the chosen one. Returns the bottom.
pub fn answer_cards(ui: &mut Ui, x: f32, y: f32, w: f32, texts: &[(String, String)], right: usize, pad: f32, chosen: &mut Option<usize>) -> f32 {
    let hs = card_heights(ui, w, texts, *chosen, pad);
    let mut y = y;
    for (i, (answer, why)) in texts.iter().enumerate() {
        let card = Rect::new(x, y, w, hs[i]);
        let on = *chosen == Some(i);
        let good = i == right;
        let col = if on { c(if good { TEAL } else { ORANGE }) } else { c(INK) };
        let hot = ui.hover(card);
        ui.canvas.fill_round_rect(card, 10.0, col.with_alpha(if on { 0.16 } else if hot { 0.10 } else { 0.05 }));
        ui.canvas.stroke_round_rect(card, 10.0, 1.2, col.with_alpha(if on { 0.8 } else { 0.18 }));
        let badge = ui.at(card, 14.0, 24.0, y + pad, 24.0);
        let (bx, by) = (badge.x + 12.0, badge.y + 11.0);
        ui.canvas.stroke_circle(bx, by, 11.0, 1.5, col.with_alpha(0.7));
        if on && good {
            ui.canvas.polyline(&[(bx - 5.0, by), (bx - 1.0, by + 4.5), (bx + 6.0, by - 5.0)], 2.2, col);
        } else {
            ui.label_center(Rect::new(bx - 11.0, by - 11.0, 22.0, 22.0), ["A", "B", "C"][i.min(2)], 12.0, Font::Bold, col);
        }
        let tx = ui.at(card, 48.0, w - 60.0, y + pad, card.h);
        let h = ui.paragraph(tx, answer, 15.0, Font::Medium, c(INK));
        if on {
            ui.paragraph(Rect::new(tx.x, tx.y + h + 2.0, tx.w, card.h), why, 13.5, Font::Regular, col.mix(c(INK), 0.35));
        }
        if hot {
            ui.set_cursor(Cursor::Hand);
        }
        modeldive_ui::audit::record("answer", answer);
        if ui.clicked(card) | ui.a11y_control(modeldive_ui::a11y::Role::Button, card, answer, on) {
            *chosen = Some(i);
        }
        y += hs[i] + 8.0;
    }
    y
}

/// A small button that leads to a lesson, in the stage's colours. True when pressed.
pub fn learn_chip(ui: &mut Ui, r: Rect, label: &str, col: modeldive_ui::Color) -> bool {
    let hot = ui.hover(r);
    ui.canvas.fill_round_rect(r, r.h / 2.0, col.with_alpha(if hot { 0.28 } else { 0.14 }));
    ui.label_center(r, label, 12.0, Font::Medium, col);
    if hot {
        ui.set_cursor(Cursor::Hand);
    }
    ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, label, false)
}

/// One moment of a lesson drawn off-screen, for a second renderer (the headset): step `step`
/// (0-based, see [`Player::steps`]) at `t` seconds, without the app's controls. `hand` holds the
/// try-it values, `answer` the picked answer; both are left as the pointer changed them.
pub struct Still {
    pub step: usize,
    pub t: f32,
    pub hand: [f32; 4],
    pub answer: Option<usize>,
    /// The pointer over the picture, in its own points.
    pub input: modeldive_ui::Input,
}

/// Draws `still` of `lesson` over the whole of `canvas` (its size in points is pixels / scale).
pub fn draw_still(canvas: &mut modeldive_ui::Canvas, text: &mut modeldive_ui::Text, state: &mut modeldive_ui::UiState, theme: &modeldive_ui::Theme, lesson: &'static Lesson, evidence: Option<Evidence>, still: &mut Still) {
    let _digits = crate::lang::PlainDigits::hold();
    let (w, h) = (canvas.w as f32 / canvas.scale, canvas.h as f32 / canvas.scale);
    let mut p = Player::new(lesson, evidence, false);
    p.go(still.step.min(p.steps().len() - 1));
    p.t = still.t;
    p.playing = false;
    p.hand = still.hand;
    p.answer = still.answer;
    still.input.time = still.t as f64;
    let input = still.input.clone();
    let ui = &mut Ui { canvas, text, input: &input, theme, state, blocked: None };
    let r = Rect::new(0.0, 0.0, w, h);
    ui.canvas.fill_rect(r, c(BG));
    let body = r.inset(14.0);
    match p.now() {
        s @ (Step::Scene(_) | Step::Try) => p.picture(ui, body, s),
        Step::Quiz => p.question(ui, body),
        Step::Work => p.at_work(ui, body),
        Step::See => {
            p.see(ui, body);
        }
    }
    still.hand = p.hand;
    still.answer = p.answer;
}
