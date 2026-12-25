//! "Start here": a course from zero for someone who has never heard of a token. Short animated
//! lessons, each with a voice, something to try by hand, a question, and the view that shows the
//! real thing. `maths` holds the lessons behind `foundations::request`, which the shell opens as
//! a sheet over any view (`Sheet`).
//!
//! For snapshots: MODELDIVE_COURSE (lesson id or number) and MODELDIVE_COURSE_STEP (from 1) open
//! any step, MODELDIVE_T (seconds) freezes it; MODELDIVE_IDEA (id) opens the sheet over a view.

mod calc;
pub mod lessons;
pub mod maths;
mod pics_ai;
mod pics_math;
mod pics_net;
mod pics_use;
pub mod player;
pub mod speech;
mod stage;
#[cfg(test)]
mod tests;

use lessons::{Lesson, CHAPTERS, COURSE, MATHS};
use maths::FOUNDATIONS;
use player::{Out, Player};

use super::View;
use crate::foundations::Evidence;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::settings::Settings;
use crate::{Ctx, ModelKind};
use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

pub const SPEEDS: [(&str, f32); 4] = [("0.75×", 0.75), ("1×", 1.0), ("1.25×", 1.25), ("1.5×", 1.5)];

/// Every lesson, the course first, then the maths.
pub fn all() -> impl Iterator<Item = &'static Lesson> {
    COURSE.iter().chain(FOUNDATIONS.iter())
}
pub fn find(id: &str) -> Option<&'static Lesson> {
    all().find(|l| l.id == id)
}
/// The name a finished lesson has in the settings.
fn done_id(l: &Lesson) -> String {
    format!("{}-{}", if l.chapter == MATHS { "m" } else { "c" }, l.id)
}
fn done(s: &Settings, l: &Lesson) -> bool {
    s.lesson_done(&done_id(l))
}
fn after(l: &'static Lesson) -> Option<&'static Lesson> {
    let mut i = all().skip_while(|x| !std::ptr::eq(*x, l));
    i.next();
    i.next()
}

thread_local! {
    /// The view to go to once the demo model is open.
    static PENDING: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
    /// The lesson another view asked for.
    static WANTED: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

/// Open the course at a lesson (from the glossary, the Tutorial…).
pub fn open(ctx: &mut Ctx, id: &'static str) {
    WANTED.with(|w| w.set(Some(id)));
    ctx.open_in("Start here", Default::default());
}

/// Called by the shell each frame: go on to the view of a lesson when its model has loaded.
pub fn follow(ctx: &mut Ctx) {
    if PENDING.with(|p| p.get()).is_some() && ctx.opening.is_none() {
        let view = PENDING.with(|p| p.take());
        if let (Some(v), true) = (view, ctx.model.is_some()) {
            ctx.open_in(v, Default::default());
        }
    }
}

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[
    ("what-is-ai", "decision-tree"),
    ("learning", "gradient-descent-regression"),
    ("line", "linear-regression"),
    ("classify", "logistic-regression"),
    ("neighbours", "knn"),
    ("trees", "decision-tree"),
    ("clusters", "k-means"),
    ("reward", "q-learning"),
    ("pixels", "gaussian-blur"),
    ("filters", "sobel"),
    ("cnn", "canny"),
    ("sound", "fft"),
    ("speech", "dft"),
    ("recommend", "cosine-tfidf"),
    ("rag", "bm25-ranking"),
    ("forecast", "gaussian-process-reg"),
    ("graph-ai", "pagerank"),
    ("recurrence", "ema"),
    ("fourier-waves", "fft"),
    ("convolution", "convolution"),
];

/// Go to a lesson's view, with the built-in demo model when it needs one and none fits.
fn see(ctx: &mut Ctx, l: &Lesson) {
    let fits = !l.model || (ctx.model.is_some() && (ctx.views_here.is_empty() || ctx.views_here.contains(&l.view)));
    if fits {
        let action = RUNS.iter().find(|r| r.0 == l.id).map(|r| ("select".to_string(), modeldive_core::obj! { "id" => r.1 }));
        ctx.open_in(l.view, crate::workspace::Target { action, ..Default::default() });
    } else {
        PENDING.with(|p| p.set(Some(l.view)));
        ctx.opening = Some(crate::open_demo());
    }
}

#[derive(Default)]
pub struct Course {
    player: Option<Player>,
    chapter: Option<usize>,
    search: String,
    voice: usize,
    env_done: bool,
}

impl Course {
    fn play(&mut self, l: &'static Lesson, step: usize) {
        let speed = self.player.as_ref().map_or(1, |p| p.speed);
        let mut p = Player::new(l, None, false);
        p.speed = speed;
        p.step = step.min(p.steps().len() - 1);
        self.chapter = Some(l.chapter);
        self.player = Some(p);
    }

    /// Where to go on: the place left last, else the first lesson not done yet.
    fn resume(&self, s: &Settings) -> (&'static Lesson, usize) {
        if let Some((id, step)) = s.course_at.split_once(':') {
            if let Some(l) = find(id) {
                if !done(s, l) {
                    return (l, step.parse().unwrap_or(0));
                }
            }
        }
        (all().find(|l| !done(s, l)).unwrap_or(&COURSE[0]), 0)
    }

    fn apply_env(&mut self) {
        if self.env_done {
            return;
        }
        self.env_done = true;
        let Ok(v) = std::env::var("MODELDIVE_COURSE") else { return };
        let l = v.parse::<usize>().ok().and_then(|i| all().nth(i.saturating_sub(1))).or_else(|| find(&v));
        if let Some(l) = l {
            let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
            self.play(l, num("MODELDIVE_COURSE_STEP").map_or(0, |s| s as usize - 1));
            if let (Some(p), Some(t)) = (self.player.as_mut(), num("MODELDIVE_T")) {
                p.t = t;
                p.playing = false;
            }
        }
    }

    fn home(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = super::header(ui, r, &tr("Start here"), &tr("Learn AI from zero: short lessons you can watch, hear and touch. No maths needed, nothing to install."));
        // Go on where I stopped, and how far I am.
        let (next, step) = self.resume(&ctx.settings);
        let total = COURSE.len() + FOUNDATIONS.len();
        let count = all().filter(|l| done(&ctx.settings, l)).count();
        let row = Rect::new(body.x, body.y, body.w, 54.0);
        ui.canvas.fill_round_rect(row, 10.0, t.series.with_alpha(if t.dark { 0.14 } else { 0.08 }));
        let fresh = count == 0 && ctx.settings.course_at.is_empty();
        let label = if fresh { tr("Start") } else { tr("Go on") };
        let bw = ui.button_width(&label).max(96.0);
        let b = ui.at(row, row.w - bw - 12.0, bw, row.y + 11.0, 32.0);
        if ui.button(b, &label, ButtonKind::Primary) {
            self.play(next, step);
            return;
        }
        let tw = row.w - bw - 40.0;
        let title = tr_dyn(next.title);
        ui.label(ui.at(row, 14.0, tw, row.y + 7.0, 20.0), &title, 14.5, Font::Bold, t.ink);
        let of = trf("{} of {} lessons done", &[&count, &total]);
        let ow = ui.text_width(&of, 12.0, Font::Regular) + 10.0;
        ui.label(ui.at(row, 14.0, ow, row.y + 29.0, 18.0), &of, 12.0, Font::Regular, t.ink2);
        let pw = (tw - ow - 10.0).min(260.0);
        if pw > 40.0 {
            ui.progress(ui.at(row, 14.0 + ow, pw, row.y + 35.0, 6.0), count as f32 / total as f32);
        }
        let mut y = row.bottom() + 12.0;
        // Search, and the voice.
        let wide = body.w >= 640.0;
        let side = if wide { 232.0 } else { 0.0 };
        let sw = if wide { side } else { (body.w * 0.5).min(220.0) };
        ui.text_field(id("course-search"), ui.at(body, 0.0, sw, y, 30.0), &mut self.search, &tr("Search the lessons"));
        let names = speech::voices(&ctx.settings);
        self.voice = self.voice.min(names.len() - 1);
        let vl = tr("Voice on");
        let cw = ui.text_width(&vl, 13.0, Font::Regular) + 30.0;
        let mut on = ctx.settings.course_voice;
        if ui.checkbox(ui.at(body, body.w - cw, cw, y + 3.0, 24.0), &vl, &mut on) {
            ctx.settings.course_voice = on;
        }
        if wide {
            let dw = 200.0f32.min(body.w - side - cw - 40.0);
            if let Some(i) = ui.dropdown(id("course-voice"), ui.at(body, body.w - cw - 14.0 - dw, dw, y, 30.0), &names, self.voice) {
                self.voice = i;
            }
        }
        y += 40.0;
        let chapter = self.chapter.unwrap_or(next.chapter);
        let percent = |s: &Settings, i: usize| {
            let (mut n, mut k) = (0, 0);
            for l in all().filter(|l| l.chapter == i) {
                n += 1;
                k += usize::from(done(s, l));
            }
            (k, n)
        };
        let words = self.search.trim().to_lowercase();
        let hit = |l: &Lesson| {
            let has = |s: &str| s.to_lowercase().contains(&words) || tr_dyn(s).to_lowercase().contains(&words);
            has(l.title) || has(CHAPTERS[l.chapter]) || l.say.iter().any(|s| has(s))
        };
        let shown: Vec<&'static Lesson> = if words.is_empty() { all().filter(|l| l.chapter == chapter).collect() } else { all().filter(|l| hit(l)).collect() };
        let rest = Rect::new(body.x, y, body.w, (body.bottom() - y).max(60.0));
        let grid = if wide {
            let list = ui.at(rest, 0.0, side, rest.y, rest.h);
            let settings = &ctx.settings;
            let mut chosen = None;
            ui.scroll(id("course-chapters"), list, |ui, a| {
                let mut y = a.y;
                for (i, name) in CHAPTERS.iter().enumerate() {
                    let on = i == chapter && words.is_empty();
                    let name = tr_dyn(name);
                    let (k, n) = percent(settings, i);
                    let w = a.w - 8.0;
                    let h = ui.paragraph_height(w - 58.0, &name, 13.0, Font::Medium) + 14.0;
                    let item = ui.at(a, 0.0, w, y, h);
                    if on || ui.hover(item) {
                        ui.canvas.fill_round_rect(item, 8.0, if on { t.series.with_alpha(if t.dark { 0.2 } else { 0.1 }) } else { t.wash });
                    }
                    if ui.hover(item) {
                        ui.set_cursor(Cursor::Hand);
                    }
                    ui.paragraph(ui.at(item, 10.0, w - 58.0, y + 7.0, h), &name, 13.0, Font::Medium, if on { t.series_strong } else { t.ink });
                    let pc = if k == n { "✓".to_string() } else { trf("{}%", &[&(k * 100 / n.max(1))]) };
                    let pr = ui.at(item, w - 44.0, 38.0, y, h);
                    let col = if k > 0 { t.series_strong } else { t.muted };
                    ui.text.draw_in(ui.canvas, &pc, pr, 11.5, Font::Mono, col, if ui.state.rtl { 0.0 } else { 1.0 });
                    if ui.clicked(item) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, item, &name, on) {
                        chosen = Some(i);
                    }
                    y += h + 3.0;
                }
                y - a.y
            });
            if let Some(i) = chosen {
                self.chapter = Some(i);
                self.search.clear();
                ui.scroll_to_top(id("course-grid"));
            }
            ui.at(rest, side + 18.0, rest.w - side - 18.0, rest.y, rest.h)
        } else {
            let names: Vec<String> = (0..CHAPTERS.len()).map(|i| {
                let (k, n) = percent(&ctx.settings, i);
                format!("{}  {}/{}", tr_dyn(CHAPTERS[i]), k, n)
            }).collect();
            if let Some(i) = ui.dropdown(id("course-chapter"), Rect::new(rest.x, rest.y, rest.w, 30.0), &names, chapter) {
                self.chapter = Some(i);
                self.search.clear();
                ui.scroll_to_top(id("course-grid"));
            }
            rest.pad(0.0, 38.0, 0.0, 0.0)
        };
        if shown.is_empty() {
            ui.paragraph(grid, &tr("No lesson has these words. Try a simpler one, like token or loss."), 13.5, Font::Regular, t.ink2);
            return;
        }
        let mut chosen = None;
        let settings = &ctx.settings;
        ui.scroll(id("course-grid"), grid, |ui, a| {
            let w = a.w - 10.0;
            let cols = ((w + 14.0) / 214.0).floor().max(1.0) as usize;
            let cw = (w - 14.0 * (cols - 1) as f32) / cols as f32;
            let th = (cw * 300.0 / 640.0).round();
            let ch = th + 52.0;
            for (i, l) in shown.iter().enumerate() {
                let y = a.y + (i / cols) as f32 * (ch + 14.0);
                let card = ui.at(a, (i % cols) as f32 * (cw + 14.0), cw, y, ch);
                if card.bottom() < grid.y || card.y > grid.bottom() {
                    continue;
                }
                let hot = ui.hover(card) && ui.hover(grid);
                ui.canvas.fill_round_rect(card, 10.0, t.surface);
                ui.canvas.stroke_round_rect(card, 10.0, 1.0, if hot { t.series } else { t.border });
                let still = ui.state.reduced_motion || !hot;
                if hot {
                    ui.set_cursor(Cursor::Hand);
                    ui.state.animating |= !still;
                }
                let time = (!still).then(|| (ui.input.time as f32) % 8.0);
                player::thumb(ui, l, Rect::new(card.x + 5.0, card.y + 5.0, cw - 10.0, th - 5.0), time);
                let is_done = done(settings, l);
                let title = tr_dyn(l.title);
                let text = ui.at(card, 11.0, cw - if is_done { 44.0 } else { 22.0 }, card.y + th + 5.0, 42.0);
                let size = if ui.paragraph_height(text.w, &title, 13.5, Font::Medium) > 41.0 { 12.0 } else { 13.5 };
                ui.paragraph(text, &title, size, Font::Medium, t.ink);
                if is_done {
                    let k = ui.at(card, cw - 30.0, 18.0, card.y + th + 7.0, 18.0);
                    ui.canvas.fill_circle(k.x + 9.0, k.y + 9.0, 9.0, t.good);
                    ui.canvas.polyline(&[(k.x + 5.0, k.y + 9.0), (k.x + 8.0, k.y + 12.5), (k.x + 13.5, k.y + 5.5)], 1.8, Color::WHITE);
                }
                if ui.clicked(card) | ui.a11y_control(modeldive_ui::a11y::Role::Button, card, &title, is_done) {
                    chosen = Some(*l);
                }
            }
            shown.len().div_ceil(cols) as f32 * (ch + 14.0)
        });
        if let Some(l) = chosen {
            self.play(l, 0);
        }
    }

    fn lesson(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let Some(p) = self.player.as_mut() else { return };
        // A slim row: back, where I am, ask.
        let row = Rect::new(r.x, r.y - 4.0, r.w, 28.0);
        let row = crate::components::header::ask_chip(ui, row);
        let back = format!("{} {}", if ui.state.rtl { "›" } else { "‹" }, tr("All lessons"));
        let bw = ui.button_width(&back);
        let mut close = ui.button(ui.at(row, 0.0, bw, row.y, 28.0), &back, ButtonKind::Ghost);
        let title = format!("{} · {}", tr_dyn(p.lesson.title), p.step_name(p.now()));
        let tw = row.w - bw - 18.0;
        if tw > 60.0 {
            let s = stage::fit(ui, &title, tw, 14.0);
            let tr_ = ui.at(row, bw + 12.0, tw, row.y, 28.0);
            ui.label(tr_, &s, 14.0, Font::Bold, t.ink);
            if s != title {
                ui.tooltip(tr_, title);
            }
        }
        let stage = r.pad(0.0, 32.0, 0.0, 0.0);
        let out = p.draw(ui, &mut ctx.settings, self.voice, stage);
        let at = format!("{}:{}", p.lesson.id, p.step);
        if ctx.settings.course_at != at {
            ctx.settings.course_at = at;
        }
        let l = p.lesson;
        match out {
            Out::None => {}
            Out::Done => {
                ctx.settings.mark_lesson_done(&done_id(l));
            }
            Out::Open => {
                p.hush();
                see(ctx, l);
            }
            Out::Next => match after(l) {
                Some(n) => self.play(n, 0),
                None => close = true,
            },
        }
        if close {
            self.player = None;
        }
    }
}

impl View for Course {
    fn name(&self) -> &'static str {
        mark("Start here")
    }
    fn group(&self) -> &'static str {
        mark("Learn")
    }
    fn hint(&self) -> &'static str {
        mark("A course from zero: animated lessons with a voice, things to try, and the maths behind it")
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        // The course is not about the model: keep the place, silence the voice.
        if let Some(p) = self.player.as_mut() {
            p.hush();
        }
    }
    fn context(&self, ctx: &Ctx) -> String {
        let count = all().filter(|l| done(&ctx.settings, l)).count();
        match &self.player {
            None => format!("Start here: a beginner's course from zero. {count} of {} lessons done. Chapters: {}.", all().count(), CHAPTERS.join("; ")),
            Some(p) => format!("Start here (beginner's course), lesson \"{}\" in chapter \"{}\", step {} of {}. The lesson says: {} The person is a beginner: use simple words.", p.lesson.title, CHAPTERS[p.lesson.chapter], p.step + 1, p.steps().len(), p.lesson.say.join(" ")),
        }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("open_lesson", mark("Open a lesson"), "Open a lesson of the beginner's course by id, title (or part of it) or number, and play it.").str("name", "Lesson id, title, part of the title, or its number from 1.").req(),
            A::new("all_lessons", mark("Show all lessons"), "Show the course's chapters and lessons."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "open_lesson" => {
                let name = args.get("name").and_then(Json::as_str).unwrap_or("").trim().to_lowercase();
                let l = find(&name)
                    .or_else(|| name.parse::<usize>().ok().filter(|i| *i > 0).and_then(|i| all().nth(i - 1)))
                    .or_else(|| all().find(|l| !name.is_empty() && (l.title.to_lowercase().contains(&name) || tr_dyn(l.title).to_lowercase().contains(&name))));
                Some(match l {
                    Some(l) => {
                        self.play(l, 0);
                        format!("Opened the lesson \"{}\".", l.title)
                    }
                    None => format!("No lesson matches \"{name}\". Lessons: {}", all().map(|l| l.title).collect::<Vec<_>>().join(", ")),
                })
            }
            "all_lessons" => {
                self.player = None;
                Some("Showing all lessons.".into())
            }
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.apply_env();
        if let Some(l) = WANTED.with(|w| w.take()).and_then(find) {
            self.play(l, 0);
        }
        if self.player.is_some() {
            self.lesson(ui, ctx, r);
        } else {
            self.home(ui, ctx, r);
        }
    }
}

/// The lesson behind what a view shows, over that view.
#[derive(Default)]
pub struct Sheet {
    player: Option<Player>,
    env_done: bool,
}

impl Sheet {
    pub fn is_open(&self) -> bool {
        self.player.is_some()
    }
    pub fn close(&mut self) {
        self.player = None;
    }
    pub fn open(&mut self, id: &str, evidence: Evidence) {
        if let Some(l) = FOUNDATIONS.iter().find(|l| l.id == id) {
            self.player = Some(Player::new(l, Some(evidence), true));
        }
    }
    /// Read the request a view made, if any.
    pub fn poll(&mut self) {
        if !self.env_done {
            self.env_done = true;
            if let Ok(id) = std::env::var("MODELDIVE_IDEA") {
                self.open(&id, Evidence::default());
                let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
                if let Some(p) = self.player.as_mut() {
                    p.go(num("MODELDIVE_COURSE_STEP").map_or(0, |s| s as usize - 1));
                    if let Some(t) = num("MODELDIVE_T") {
                        p.t = t;
                        p.playing = false;
                    }
                }
            }
        }
        if let Some((id, ev)) = crate::foundations::take() {
            self.open(id, ev);
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, all: Rect, escape: bool) {
        let Some(p) = self.player.as_mut() else { return };
        ui.canvas.fill_rect(all, Color::hex(0x000000).with_alpha(0.55));
        let (w, h) = ((all.w - 32.0).min(1080.0), (all.h - 32.0).min(760.0));
        let r = Rect::new(all.x + (all.w - w) / 2.0, all.y + (all.h - h) / 2.0, w, h);
        ui.canvas.fill_round_rect(r, 14.0, stage::c(stage::BG));
        ui.canvas.stroke_round_rect(r, 14.0, 1.0, stage::white(0.14));
        let (top, body) = r.take_top(44.0);
        let label = tr("Close");
        let cw = ui.text_width(&label, 12.5, Font::Medium) + 28.0;
        let mut close = player::stage_button(ui, ui.at(top, top.w - cw - 12.0, cw, top.y + 9.0, 28.0), &label, false) || escape;
        let more = tr("All lessons");
        let mw = ui.text_width(&more, 12.5, Font::Medium) + 28.0;
        let mut course = false;
        let mut used = cw + 12.0;
        if top.w > 560.0 {
            course = player::stage_button(ui, ui.at(top, top.w - used - 8.0 - mw, mw, top.y + 9.0, 28.0), &more, false);
            used += mw + 8.0;
        }
        let title = format!("{} · {}", tr_dyn(p.lesson.title), p.step_name(p.now()));
        let tw = top.w - used - 36.0;
        let s = stage::fit(ui, &title, tw, 14.5);
        ui.label(ui.at(top, 20.0, tw, top.y + 9.0, 28.0), &s, 14.5, Font::Bold, stage::c(stage::INK));
        let out = p.draw(ui, &mut ctx.settings, 0, body.pad(1.0, 0.0, 1.0, 1.0));
        if out == Out::Done {
            ctx.settings.mark_lesson_done(&done_id(p.lesson));
        }
        if course {
            open(ctx, p.lesson.id);
            close = true;
        }
        if close {
            self.close();
        }
    }
}
