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
mod pics_build;
mod pics_code;
mod pics_data;
mod pics_deep;
mod pics_llm;
mod pics_math;
mod pics_net;
mod pics_paint;
pub(crate) mod pics_py;
mod pics_talk;
mod pics_use;
mod pics_work;
mod placement;
pub mod player;
pub mod practice;
pub mod projects;
pub mod speech;
mod stage;
#[cfg(test)]
mod tests;

use lessons::{Lesson, CHAPTERS, COURSE, LEVELS, MATHS};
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

/// Where lessons are written. The order of these lists and of the lessons in them is the order
/// within a chapter.
const BOOKS: [&[Lesson]; 11] = [COURSE, pics_data::LESSONS, pics_deep::LESSONS, pics_llm::LESSONS, pics_build::LESSONS, pics_code::LESSONS, pics_py::LESSONS, pics_talk::LESSONS, pics_paint::LESSONS, pics_work::LESSONS, FOUNDATIONS];

/// Every lesson in the order of the road (`LEVELS`), the maths last.
pub fn all() -> impl Iterator<Item = &'static Lesson> {
    LEVELS.iter().flat_map(|l| l.1).flat_map(|c| BOOKS.iter().flat_map(|b| b.iter()).filter(move |l| l.chapter == *c))
}
pub fn find(id: &str) -> Option<&'static Lesson> {
    all().find(|l| l.id == id)
}
/// The chapters in the order of the road.
fn road() -> impl Iterator<Item = (usize, &'static str)> {
    LEVELS.iter().flat_map(|l| l.1).map(|c| (*c, CHAPTERS[*c]))
}
/// The name a finished lesson has in the settings.
fn done_id(l: &Lesson) -> String {
    format!("{}-{}", if l.chapter == MATHS { "m" } else { "c" }, l.id)
}
fn done(s: &Settings, l: &Lesson) -> bool {
    s.lesson_done(&done_id(l))
}
/// What is done and where the reader stopped, after taking in what another screen (the headset)
/// says about it. Ids that are no lesson are left out.
/// `project` begins or goes on with one; the step it is at comes along in words.
pub fn progress(s: &mut Settings, finished: &str, at: Option<&str>, project: &str) -> Json {
    if let Some(p) = projects::find(project) {
        projects::begin(s, p, false);
    }
    for l in finished.split(',').filter_map(|i| find(i.trim())) {
        s.mark_lesson_done(&done_id(l));
    }
    if let Some((id, step)) = at.and_then(|a| a.split_once(':')) {
        if let (Some(l), Ok(k)) = (find(id), step.parse::<usize>()) {
            s.course_at = format!("{}:{}", l.id, k.min(12));
        }
    }
    let ids: Vec<Json> = all().filter(|l| done(s, l)).map(|l| Json::from(l.id)).collect();
    modeldive_core::obj! { "done" => Json::Array(ids), "at" => s.course_at.as_str(), "projects" => projects::list(s) }
}
/// Where a lesson can be tried in the headset: one of its worlds, and what to choose there.
pub fn world_of(l: &Lesson) -> Option<(&'static str, Option<&'static str>)> {
    world_for(l.view).map(|w| (w, if w == "Algorithms" { runs(l.id).map(|r| r.1) } else { None }))
}
pub(crate) fn world_for(view: &str) -> Option<&'static str> {
    match view {
        "Algorithms" => Some("Algorithms"),
        "Datasets 3-D" | "Datasets" | "Embedding space" => Some("Datasets 3-D"),
        "Bioinformatics" => Some("Bioinformatics"),
        "Live" | "Attention" | "Heads" | "Logit lens" | "Routing" | "Patching" | "Steering" | "Circuits" | "Features" | "Architecture map" | "Tokenizer" | "Inspect tokens" => Some("Live"),
        _ => None,
    }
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
    /// Somebody asked for the list of projects.
    static LIST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Open the course at a lesson (from the glossary, the Tutorial…).
pub fn open(ctx: &mut Ctx, id: &'static str) {
    WANTED.with(|w| w.set(Some(id)));
    ctx.open_in("Start here", Default::default());
}

/// Open the course at its projects.
fn show_projects(ctx: &mut Ctx) {
    LIST.with(|l| l.set(true));
    ctx.open_in("Start here", Default::default());
}
/// Views that have nothing to show until a model is open.
fn needs_model(view: &str) -> bool {
    all().any(|l| l.view == view && l.model) || ["Overview", "Eval", "Benchmark", "Live", "Attention", "Model card"].contains(&view)
}

/// Called by the shell each frame: go on to the view of a lesson when its model has loaded.
pub fn follow(ctx: &mut Ctx) {
    projects::follow(ctx);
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

fn runs(id: &str) -> Option<&'static (&'static str, &'static str)> {
    [RUNS, pics_data::RUNS, pics_deep::RUNS, pics_llm::RUNS, pics_build::RUNS, pics_code::RUNS, pics_py::RUNS, pics_talk::RUNS, pics_paint::RUNS, pics_work::RUNS].into_iter().flatten().find(|r| r.0 == id)
}

/// Go to a lesson's view, with the built-in demo model when it needs one and none fits.
fn see(ctx: &mut Ctx, l: &Lesson) {
    let fits = !l.model || (ctx.model.is_some() && (ctx.views_here.is_empty() || ctx.views_here.contains(&l.view)));
    if fits {
        let action = if l.view == "Code lab" {
            Some(("example".to_string(), modeldive_core::obj! { "id" => l.id }))
        } else {
            runs(l.id).map(|r| ("select".to_string(), modeldive_core::obj! { "id" => r.1 }))
        };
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
    tab: usize,
    desk: Option<practice::Desk>,
    exam: Option<placement::Exam>,
    projects: projects::Page,
    /// When the list of lessons was first drawn.
    opened: Option<f64>,
}

/// A ring that closes with `share`, and a tick once it is whole, in the square `r`.
fn ring(ui: &mut Ui, r: Rect, share: f32) {
    let t = ui.theme.clone();
    let (x, y, d) = (r.x + r.w / 2.0, r.y + r.h / 2.0, r.w / 2.0 - 2.0);
    if share >= 1.0 {
        ui.canvas.fill_circle(x, y, d + 1.5, t.good);
        ui.canvas.polyline(&[(x - d * 0.55, y), (x - d * 0.14, y + d * 0.45), (x + d * 0.6, y - d * 0.5)], 1.8, Color::WHITE);
        return;
    }
    ui.canvas.stroke_circle(x, y, d, 2.6, t.axis.with_alpha(0.55));
    if share > 0.0 {
        let arc: Vec<(f32, f32)> = (0..=24).map(|i| i as f32 / 24.0 * share * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2).map(|a| (x + a.cos() * d, y + a.sin() * d)).collect();
        ui.canvas.polyline(&arc, 2.6, t.series_strong);
    }
}

/// A tile with a lesson's picture, which plays when pointed at, how far one is, and a name.
/// True when it is pressed.
fn picture_tile(ui: &mut Ui, card: Rect, seen: Rect, l: &'static Lesson, name: &str, share: f32, tip: &str) -> bool {
    let t = ui.theme.clone();
    let hot = ui.hover(card) && ui.hover(seen);
    ui.canvas.fill_round_rect(card, 10.0, t.surface);
    ui.canvas.stroke_round_rect(card, 10.0, 1.0, if hot { t.series } else { t.border });
    if hot {
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(card, tip.to_string());
    }
    let plays = hot && !ui.state.reduced_motion;
    ui.state.animating |= plays;
    let time = plays.then(|| (ui.input.time as f32) % 8.0);
    player::thumb(ui, l, Rect::new(card.x + 5.0, card.y + 5.0, card.w - 10.0, card.h - 53.0), time);
    let foot = Rect::new(card.x, card.bottom() - 46.0, card.w, 44.0);
    ring(ui, ui.at(foot, 11.0, 20.0, foot.y + 12.0, 20.0), share);
    let tw = card.w - 50.0;
    let scale = ui.canvas.scale;
    let lines = ui.text.wrap(name, tw, 13.0, Font::Medium, scale);
    let n = lines.len().min(2);
    for (k, line) in lines.iter().take(2).enumerate() {
        ui.label(ui.at(foot, 40.0, tw, foot.y + 22.0 - 8.5 * n as f32 + 17.0 * k as f32, 17.0), line, 13.0, Font::Medium, t.ink);
    }
    ui.clicked(card) | ui.a11y_control(modeldive_ui::a11y::Role::Button, card, name, share >= 1.0)
}

/// A number that differs from one round to the next.
fn seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64)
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
        // The next one down the road from there, then whatever was left behind.
        let at = s.course_at.split(':').next().unwrap_or("");
        let on = all().skip_while(|l| l.id != at).find(|l| !done(s, l));
        (on.or_else(|| all().find(|l| !done(s, l))).unwrap_or(&COURSE[0]), 0)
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
        let total = all().count();
        let count = all().filter(|l| done(&ctx.settings, l)).count();
        if let Some(e) = self.exam.as_mut() {
            match e.draw(ui, body) {
                placement::Said::Nothing => {}
                placement::Said::Close => self.exam = None,
                placement::Said::StartAt(level) => {
                    self.exam = None;
                    if let Some(l) = LEVELS[level].1.first().and_then(|c| all().find(|l| l.chapter == *c)) {
                        self.play(l, 0);
                    }
                }
            }
            return;
        }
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
        // The road, the exercises, the projects; and for who knows something already, a way in.
        let waiting = practice::due(&ctx.settings, practice::today()).len();
        let second = if waiting > 0 { format!("{} · {}", tr("Practice"), waiting) } else { tr("Practice") };
        let tabs = [tr("Lessons"), second, tr("Projects")];
        let names: Vec<&str> = tabs.iter().map(String::as_str).collect();
        let level = tr("Find my level");
        let lw = ui.button_width(&level);
        let sw = (body.w - lw - 14.0).min(420.0);
        if let Some(i) = ui.segmented(ui.at(body, 0.0, sw, y, 32.0), &names, self.tab) {
            self.tab = i;
        }
        if ui.button(ui.at(body, body.w - lw, lw, y, 32.0), &level, ButtonKind::Ghost) {
            self.exam = Some(placement::Exam::default());
            return;
        }
        y += 44.0;
        if self.tab == 1 {
            self.practice(ui, ctx, Rect::new(body.x, y, body.w, (body.bottom() - y).max(80.0)));
            return;
        }
        if self.tab == 2 {
            let place = Rect::new(body.x, y, body.w, (body.bottom() - y).max(80.0));
            if let projects::Ask::Lesson(l) = self.projects.draw(ui, ctx, place) {
                self.play(l, 0);
            }
            return;
        }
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
                for (i, name) in road() {
                    if let Some(l) = LEVELS.iter().position(|l| l.1[0] == i && l.1.len() > 1) {
                        let title = format!("{} · {}", l + 1, tr_dyn(LEVELS[l].0));
                        let h = ui.paragraph_height(a.w - 28.0, &title, 11.5, Font::Bold);
                        ui.paragraph(ui.at(a, 10.0, a.w - 28.0, y + if y > a.y { 12.0 } else { 2.0 }, h), &title, 11.5, Font::Bold, t.muted);
                        y += h + if y > a.y { 18.0 } else { 8.0 };
                    }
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
                    // How much of it is done: a ring that closes, then a tick.
                    let pr = ui.at(item, w - 30.0, 18.0, y + h / 2.0 - 9.0, 18.0);
                    ring(ui, pr, k as f32 / n.max(1) as f32);
                    ui.tooltip(item, trf("{} of {} lessons done", &[&k, &n]));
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
            let order: Vec<usize> = road().map(|r| r.0).collect();
            let names: Vec<String> = order.iter().map(|i| {
                let (k, n) = percent(&ctx.settings, *i);
                format!("{}  {}/{}", tr_dyn(CHAPTERS[*i]), k, n)
            }).collect();
            let at = order.iter().position(|i| *i == chapter).unwrap_or(0);
            if let Some(i) = ui.dropdown(id("course-chapter"), Rect::new(rest.x, rest.y, rest.w, 30.0), &names, at) {
                self.chapter = Some(order[i]);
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
        let opened = *self.opened.get_or_insert(ui.input.time);
        ui.scroll(id("course-grid"), grid, |ui, a| {
            let w = a.w - 10.0;
            // As large as fits: the fewest columns whose rows all stay in view, else small ones.
            let most = ((w + 14.0) / 214.0).floor().max(1.0) as usize;
            let wide = |cols: usize| (w - 14.0 * (cols - 1) as f32) / cols as f32;
            let fits = |cols: &usize| wide(*cols) <= 620.0 && shown.len().div_ceil(*cols) as f32 * ((wide(*cols) * 300.0 / 640.0).round() + 66.0) <= grid.h + 14.0;
            let cols = (1..=most).find(fits).unwrap_or(most);
            let cw = wide(cols);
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
                // The lesson to go on with plays by itself for a while; any other when pointed at.
                let still = ui.state.reduced_motion || ui.input.time <= 0.0 || !(hot || l.id == next.id && ui.input.time - opened < 30.0);
                if hot {
                    ui.set_cursor(Cursor::Hand);
                }
                ui.state.animating |= !still;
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

    /// What is due today, and every chapter's exercises.
    fn practice(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let day = practice::today();
        let due = practice::due(&ctx.settings, day);
        let row = Rect::new(r.x, r.y, r.w, 62.0);
        ui.canvas.fill_round_rect(row, 10.0, t.wash);
        let (big, small) = if due.is_empty() {
            (tr("Nothing is due today."), tr("Finish a lesson and its questions come here. Right answers come back after days, wrong ones today."))
        } else {
            (trf("Today: {} questions from what you learned", &[&due.len()]), tr("Fresh numbers every time. You see at once if it is right, and why."))
        };
        let label = tr("Practise now");
        let bw = if due.is_empty() { 0.0 } else { ui.button_width(&label).max(96.0) };
        let tw = row.w - bw - 40.0;
        ui.label(ui.at(row, 14.0, tw, row.y + 9.0, 20.0), &big, 14.5, Font::Bold, t.ink);
        let small = stage::fit(ui, &small, tw, 12.0);
        ui.label(ui.at(row, 14.0, tw, row.y + 33.0, 18.0), &small, 12.0, Font::Regular, t.ink2);
        if bw > 0.0 && ui.button(ui.at(row, row.w - bw - 12.0, bw, row.y + 15.0, 32.0), &label, ButtonKind::Primary) {
            self.desk = Some(practice::Desk::new(due, seed()));
            return;
        }
        let list = Rect::new(r.x, row.bottom() + 12.0, r.w, (r.bottom() - row.bottom() - 12.0).max(40.0));
        let settings = &ctx.settings;
        let mut chosen = None;
        ui.scroll(id("practice-list"), list, |ui, a| {
            let w = a.w - 10.0;
            let cols = ((w + 14.0) / 214.0).floor().max(1.0) as usize;
            let cw = (w - 14.0 * (cols - 1) as f32) / cols as f32;
            let ch = (cw * 300.0 / 640.0).round() + 48.0;
            let mut k = 0;
            for (i, name) in road() {
                let items: Vec<practice::Item> = all().filter(|l| l.chapter == i).flat_map(practice::items_of).collect();
                let Some(first) = all().find(|l| l.chapter == i).filter(|_| !items.is_empty()) else { continue };
                let card = ui.at(a, (k % cols) as f32 * (cw + 14.0), cw, a.y + (k / cols) as f32 * (ch + 14.0), ch);
                k += 1;
                if card.bottom() < list.y || card.y > list.bottom() {
                    continue;
                }
                let name = tr_dyn(name);
                let firm = items.iter().filter(|x| x.firm(settings)).count();
                let share = firm as f32 / items.len() as f32;
                let press = picture_tile(ui, card, list, first, &name, share, &format!("{} · {}", tr("Practise"), trf("{} of {}", &[&firm, &items.len()])));
                if press {
                    chosen = Some(items);
                }
            }
            k.div_ceil(cols) as f32 * (ch + 14.0)
        });
        if let Some(mut items) = chosen {
            // The weakest first; among equals another order each time.
            let s = seed();
            let turn = s as usize % items.len();
            items.rotate_left(turn);
            items.sort_by_key(|x| x.run(&ctx.settings));
            items.truncate(10);
            self.desk = Some(practice::Desk::new(items, s));
        }
    }

    /// A round of exercises over the page.
    fn round(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let row = Rect::new(r.x, r.y - 4.0, r.w, 28.0);
        let back = format!("{} {}", if ui.state.rtl { "›" } else { "‹" }, tr("Practice"));
        let bw = ui.button_width(&back);
        let close = ui.button(ui.at(row, 0.0, bw, row.y, 28.0), &back, ButtonKind::Ghost);
        ui.label(ui.at(row, bw + 12.0, (row.w - bw - 18.0).max(1.0), row.y, 28.0), &tr("Practice"), 14.0, Font::Bold, t.ink);
        let Some(d) = self.desk.as_mut() else { return };
        let said = d.draw(ui, &mut ctx.settings, r.pad(0.0, 32.0, 0.0, 0.0));
        match said {
            practice::Ask::None if !close => {}
            practice::Ask::Lesson(l) => {
                self.desk = None;
                self.play(l, 0);
            }
            _ => {
                self.desk = None;
                self.tab = 1;
            }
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
            Out::Practise => {
                p.hush();
                self.desk = Some(practice::Desk::new(practice::items_of(l), seed()));
                self.player = None;
                return;
            }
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
            A::new("practise", mark("Practise"), "Start a round of exercises: what is due today, or the ones of one lesson.").str("lesson", "Lesson id; empty for what is due today."),
            A::new("find_level", mark("Find my level"), "Start the short placement test that says where on the road to begin."),
            A::new("project", mark("Start a project"), "Start or go on with a guided project (real work in the app's views, checked by the app): meet, program, clean, flowers, sales, writer, tune, judge, pages, helper, shrink, serve, yours. Empty shows the list with how far each one is.").str("id", "The project's id; empty for the list."),
            A::new("all_lessons", mark("Show all lessons"), "Show the course's chapters and lessons."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "open_lesson" => {
                let name = args.get("name").and_then(Json::as_str).unwrap_or("").trim().to_lowercase();
                let l = find(&name)
                    .or_else(|| name.parse::<usize>().ok().filter(|i| *i > 0).and_then(|i| all().nth(i - 1)))
                    .or_else(|| all().find(|l| !name.is_empty() && (l.title.to_lowercase().contains(&name) || tr_dyn(l.title).to_lowercase().contains(&name))));
                Some(match l {
                    Some(l) => {
                        self.desk = None;
                        self.play(l, 0);
                        format!("Opened the lesson \"{}\".", l.title)
                    }
                    None => format!("No lesson matches \"{name}\". Lessons: {}", all().map(|l| l.title).collect::<Vec<_>>().join(", ")),
                })
            }
            "project" => {
                let name = args.get("id").and_then(Json::as_str).unwrap_or("").trim();
                self.player = None;
                self.desk = None;
                self.exam = None;
                self.tab = 2;
                self.chapter = None;
                if let Some(p) = projects::find(name) {
                    self.projects.show(name);
                    projects::begin(&mut ctx.settings, p, false);
                }
                let list: Vec<String> = projects::PROJECTS.iter().map(|p| format!("{} \"{}\": step {} of {}", p.id, p.title, projects::at(&ctx.settings, p).map_or(0, |a| a.0), p.steps.len())).collect();
                Some(if name.is_empty() || projects::find(name).is_some() { list.join("; ") } else { format!("error: no project \"{name}\". Projects: {}", list.join("; ")) })
            }
            "practise" => {
                let name = args.get("lesson").and_then(Json::as_str).unwrap_or("").trim();
                let items = match (name.is_empty(), find(name)) {
                    (true, _) => practice::due(&ctx.settings, practice::today()),
                    (_, Some(l)) => practice::items_of(l),
                    _ => return Some(format!("error: no lesson \"{name}\"")),
                };
                let k = items.len();
                self.exam = None;
                self.desk = Some(practice::Desk::new(items, seed()));
                Some(format!("A round of {k} exercises."))
            }
            "find_level" => {
                (self.player, self.desk) = (None, None);
                self.exam = Some(placement::Exam::default());
                Some("The placement test is open.".into())
            }
            "all_lessons" => {
                (self.player, self.desk, self.exam, self.tab) = (None, None, None, 0);
                Some("Showing all lessons.".into())
            }
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.apply_env();
        if LIST.with(|l| l.take()) {
            self.player = None;
            self.desk = None;
            self.exam = None;
            self.tab = 2;
        }
        if let Some(l) = WANTED.with(|w| w.take()).and_then(find) {
            self.desk = None;
            self.play(l, 0);
        }
        if self.desk.is_some() {
            self.round(ui, ctx, r);
        } else if self.player.is_some() {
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
        if let Some(l) = find(id) {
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
