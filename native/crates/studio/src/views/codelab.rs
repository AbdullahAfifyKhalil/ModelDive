//! Code lab: write Python and run it here, with nothing to install. A small interpreter for
//! learners (`crate::minipy`) runs it; exercises check what a program does by running it next to
//! their solution.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::components::act;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::minipy::{self, Opts, Outcome};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Code, Cursor, Font, Theme, Ui};

use super::codelab_tasks::{advice, find, Task, PARTS, TASKS, VARY};
use super::course::pics_py::CODE;
use super::{header, ActionSpec, Section, View};
use crate::Ctx;

const FREE: &str = "# Write a program and press Run.\nname = \"Ada\"\nprint(\"Hello \" + name)\n\nfor i in range(3):\n    print(i, i * i)\n";
/// Longer programs are not kept or run.
const MOST: usize = 100_000;

/// What the check of an exercise found.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Right,
    /// The program stopped with an error, or a question to it did.
    Error,
    /// This gives that, but should give the other.
    Differs { what: String, got: String, want: String },
}

/// The same value, whether it was written 1 or 1.0, as a list or a tuple, in this order of a dict
/// or another.
fn same(a: &str, b: &str) -> bool {
    fn pieces(s: &str) -> Vec<String> {
        let s = s.trim();
        if s.starts_with('{') && s.ends_with('}') {
            // A dict: its entries in one fixed order.
            let (mut depth, mut from, mut v) = (0, 1, Vec::new());
            for (i, ch) in s.char_indices() {
                match ch {
                    '{' | '[' | '(' => depth += 1,
                    '}' | ']' | ')' => depth -= 1,
                    ',' if depth == 1 => {
                        v.push(s[from..i].trim().to_string());
                        from = i + 1;
                    }
                    _ => {}
                }
            }
            v.push(s[from..s.len() - 1].trim().to_string());
            v.sort();
            return v.iter().flat_map(|e| tokens(e)).collect();
        }
        tokens(s)
    }
    fn tokens(s: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut word = String::new();
        for ch in s.chars() {
            if ch.is_alphanumeric() || "._-+".contains(ch) {
                word.push(ch);
                continue;
            }
            if !word.is_empty() {
                out.push(std::mem::take(&mut word));
            }
            match ch {
                '(' => out.push("[".into()),
                ')' => out.push("]".into()),
                ' ' => {}
                _ => out.push(ch.to_string()),
            }
        }
        if !word.is_empty() {
            out.push(word);
        }
        out
    }
    let (a, b) = (pieces(a), pieces(b));
    a.len() == b.len()
        && a.iter().zip(&b).all(|(x, y)| x == y || matches!((x.parse::<f64>(), y.parse::<f64>()), (Ok(x), Ok(y)) if (x - y).abs() <= 1e-6 * y.abs().max(1.0)))
}

fn compare(t: &Task, mine: &Outcome, want: &Outcome) -> Verdict {
    if mine.err.is_some() {
        return Verdict::Error;
    }
    if t.asks.is_empty() {
        let lines = |o: &Outcome| o.out.trim_end().lines().map(|l| l.trim_end().to_string()).collect::<Vec<_>>();
        let (a, b) = (lines(mine), lines(want));
        for i in 0..a.len().max(b.len()) {
            if a.get(i) != b.get(i) {
                let line = |v: &[String]| v.get(i).cloned().unwrap_or_default();
                return Verdict::Differs { what: trf("Line {}", &[&(i + 1)]), got: line(&a), want: line(&b) };
            }
        }
        return Verdict::Right;
    }
    for (i, q) in t.asks.iter().enumerate() {
        let want = want.answers.get(i).and_then(|r| r.as_ref().ok()).cloned().unwrap_or_default();
        match mine.answers.get(i) {
            Some(Ok(got)) if same(got, &want) => {}
            Some(Ok(got)) => return Verdict::Differs { what: q.to_string(), got: got.clone(), want },
            Some(Err(e)) => return Verdict::Differs { what: q.to_string(), got: format!("{}: {}", e.kind, e.msg), want },
            None => return Verdict::Error,
        }
    }
    Verdict::Right
}

/// Run a program as an answer to an exercise, and again with other numbers in it.
pub fn judge(t: &Task, code: &str, stop: &Arc<AtomicBool>) -> (Outcome, Verdict) {
    let opts = |watch: bool| Opts { watch, asks: t.asks.iter().map(|s| s.to_string()).collect(), stop: stop.clone(), ..Default::default() };
    let mine = minipy::run(code, opts(true));
    let mut verdict = compare(t, &mine, &minipy::run(t.solution, opts(false)));
    for (_, from, to) in VARY.iter().filter(|v| v.0 == t.id) {
        let swap = |s: &str| s.lines().map(|l| if l.trim_end() == *from { *to } else { l }).collect::<Vec<_>>().join("\n");
        let other = swap(code);
        if verdict != Verdict::Right || other == code.lines().collect::<Vec<_>>().join("\n") {
            continue;
        }
        verdict = match compare(t, &minipy::run(&other, opts(false)), &minipy::run(&swap(t.solution), opts(false))) {
            Verdict::Differs { what, got, want } => Verdict::Differs { what: format!("{to}: {what}"), got, want },
            v => v,
        };
    }
    (mine, verdict)
}

/// What is kept between visits, in `codelab.json`.
#[derive(Default, Clone, PartialEq, Debug)]
struct Kept {
    /// The page that is open: empty for the free one, `x:` and a lesson, or `t:` and an exercise.
    at: String,
    /// What was written on each page.
    drafts: Vec<(String, String)>,
    done: Vec<String>,
    /// What `input()` reads.
    inputs: String,
}

impl Kept {
    fn path() -> PathBuf {
        crate::settings::dir().join("codelab.json")
    }
    fn read(j: &Json) -> Kept {
        let s = |k: &str| j.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let mut k = Kept { at: s("at"), inputs: s("inputs"), ..Default::default() };
        for d in j.get("drafts").and_then(Json::as_array).into_iter().flatten() {
            if let (Some(p), Some(c)) = (d.get("page").and_then(Json::as_str), d.get("code").and_then(Json::as_str)) {
                k.drafts.push((p.into(), c.chars().take(MOST).collect()));
            }
        }
        k.done = j.get("done").and_then(Json::as_array).into_iter().flatten().filter_map(|d| Some(find(d.as_str()?)?.id.to_string())).collect();
        if start_of(&k.at).is_none() {
            k.at.clear();
        }
        k
    }
    fn json(&self) -> Json {
        let drafts: Vec<Json> = self.drafts.iter().map(|(p, c)| obj! { "page" => p.clone(), "code" => c.clone() }).collect();
        let done: Vec<Json> = self.done.iter().map(|d| Json::from(d.clone())).collect();
        obj! { "at" => self.at.clone(), "inputs" => self.inputs.clone(), "drafts" => Json::Array(drafts), "done" => Json::Array(done) }
    }
}

/// What a page begins with; None: there is no such page.
fn start_of(page: &str) -> Option<&'static str> {
    if page.is_empty() {
        return Some(FREE);
    }
    if let Some(l) = page.strip_prefix("x:") {
        return CODE.iter().find(|c| c.0 == l).map(|c| c.1);
    }
    page.strip_prefix("t:").and_then(find).map(|t| t.start)
}

type Done = (Outcome, Option<Verdict>);

struct Running {
    slot: Arc<Mutex<Option<Done>>>,
    stop: Arc<AtomicBool>,
    since: Instant,
}

#[derive(Clone, Copy, PartialEq, Default)]
enum Side {
    #[default]
    Output,
    Steps,
    Solution,
}

#[derive(Default)]
pub struct CodeLab {
    ready: bool,
    kept: Kept,
    text: String,
    /// The text before "Start again", to bring it back.
    before: Option<String>,
    dirty: Option<Instant>,
    run: Option<Running>,
    out: Option<Outcome>,
    verdict: Option<Verdict>,
    /// The program that `out` belongs to: line marks go when the text changes.
    ran: String,
    side: Side,
    hint: bool,
    step: usize,
    play: Option<Instant>,
}

impl Drop for CodeLab {
    fn drop(&mut self) {
        self.halt();
        if self.dirty.is_some() {
            self.save();
        }
    }
}

fn colour(t: &Theme, kind: char) -> Color {
    match kind {
        'k' => t.series_strong,
        's' => t.good,
        'n' => t.warning,
        'c' => t.muted,
        'f' => t.series,
        _ => t.ink,
    }
}

impl CodeLab {
    fn load(&mut self) {
        if self.ready {
            return;
        }
        self.ready = true;
        self.kept = std::fs::read_to_string(Kept::path()).ok().and_then(|s| Json::parse(&s).ok()).map(|j| Kept::read(&j)).unwrap_or_default();
        self.text = self.written(&self.kept.at.clone());
    }
    fn written(&self, page: &str) -> String {
        self.kept.drafts.iter().find(|d| d.0 == page).map(|d| d.1.clone()).unwrap_or_else(|| start_of(page).unwrap_or("").to_string())
    }
    fn store(&mut self) {
        let (at, text) = (self.kept.at.clone(), self.text.clone());
        self.kept.drafts.retain(|d| d.0 != at);
        if Some(text.as_str()) != start_of(&at) {
            self.kept.drafts.push((at, text));
        }
        self.dirty = self.dirty.or(Some(Instant::now()));
    }
    fn save(&mut self) {
        self.dirty = None;
        #[cfg(test)]
        if std::env::var_os("MODELDIVE_SETTINGS_DIR").is_none() {
            return;
        }
        let _ = modeldive_core::map::atomic_write(&Kept::path(), self.kept.json().to_pretty().as_bytes());
    }
    fn halt(&mut self) {
        if let Some(r) = self.run.take() {
            r.stop.store(true, Ordering::Relaxed);
        }
    }
    fn open(&mut self, page: &str) -> bool {
        self.load();
        if start_of(page).is_none() {
            return false;
        }
        if self.kept.at != page {
            self.store();
            self.halt();
            self.kept.at = page.to_string();
            self.text = self.written(page);
            (self.out, self.verdict, self.before, self.hint, self.side) = (None, None, None, false, Side::Output);
            self.dirty = Some(Instant::now());
        }
        true
    }
    fn task(&self) -> Option<&'static Task> {
        self.kept.at.strip_prefix("t:").and_then(find)
    }
    fn title(&self) -> String {
        if let Some(t) = self.task() {
            return t.title.to_string();
        }
        self.kept.at.strip_prefix("x:").and_then(super::course::find).map_or(mark("My program").to_string(), |l| l.title.to_string())
    }

    fn start(&mut self, check: bool) {
        self.halt();
        self.store();
        self.save();
        let (code, stop) = (self.text.clone(), Arc::new(AtomicBool::new(false)));
        let task = self.task().filter(|_| check);
        let slot: Arc<Mutex<Option<Done>>> = Arc::default();
        let (to, halt) = (slot.clone(), stop.clone());
        let inputs: Vec<String> = self.kept.inputs.lines().map(String::from).collect();
        std::thread::spawn(move || {
            let done = match task {
                Some(t) => {
                    let (o, v) = judge(t, &code, &halt);
                    (o, Some(v))
                }
                None => (minipy::run(&code, Opts { inputs, watch: true, stop: halt, ..Default::default() }), None),
            };
            *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(done);
            modeldive_ui::wake();
        });
        self.ran = self.text.clone();
        if self.side == Side::Solution {
            self.side = Side::Output;
        }
        self.run = Some(Running { slot, stop, since: Instant::now() });
    }

    fn poll(&mut self) {
        let done = self.run.as_ref().and_then(|r| r.slot.lock().unwrap_or_else(|e| e.into_inner()).take());
        let Some((o, v)) = done else { return };
        self.run = None;
        self.step = 0;
        self.play = None;
        if v == Some(Verdict::Right) {
            if let Some(t) = self.task() {
                if !self.kept.done.iter().any(|d| d == t.id) {
                    self.kept.done.push(t.id.to_string());
                }
                crate::journal::note(crate::journal::CODE_SOLVED, obj! { "id" => t.id });
                self.save();
            }
        }
        (self.out, self.verdict) = (Some(o), v);
    }

    /// Every page in order: the free one, the exercises, the lessons' programs.
    fn pages() -> Vec<(String, &'static str)> {
        let mut v = vec![(String::new(), mark("My program"))];
        v.extend(TASKS.iter().map(|t| (format!("t:{}", t.id), t.title)));
        v.extend(CODE.iter().filter_map(|c| Some((format!("x:{}", c.0), super::course::find(c.0)?.title))));
        v
    }

    fn list(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let mut go: Option<String> = None;
        let (at, done) = (self.kept.at.clone(), self.kept.done.clone());
        ui.scroll(id("codelab-list"), area, |ui, a| {
            let w = a.w - 8.0;
            let mut y = a.y;
            let mut row = |ui: &mut Ui, y: &mut f32, page: String, title: &str, tick: Option<bool>| {
                let r = ui.at(a, 0.0, w, *y, 28.0);
                let on = at == page;
                if on {
                    ui.canvas.fill_round_rect(r, 7.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                } else if ui.hover(r) {
                    ui.canvas.fill_round_rect(r, 7.0, t.wash);
                    ui.set_cursor(Cursor::Hand);
                }
                let mut dx = 10.0;
                if let Some(ok) = tick {
                    let c = ui.at(r, 8.0, 14.0, r.y + 7.0, 14.0);
                    let (cx, cy) = (c.x + 7.0, c.y + 7.0);
                    if ok {
                        ui.canvas.fill_circle(cx, cy, 7.0, t.good);
                        ui.canvas.polyline(&[(cx - 3.0, cy), (cx - 0.8, cy + 2.4), (cx + 3.4, cy - 2.8)], 1.6, Color::WHITE);
                    } else {
                        ui.canvas.stroke_round_rect(c, 7.0, 1.3, t.border);
                    }
                    dx = 30.0;
                }
                let name = tr_dyn(title);
                ui.label(ui.at(r, dx, w - dx - 8.0, r.y, 28.0), &name, 12.5, if on { Font::Medium } else { Font::Regular }, if on { t.ink } else { t.ink2 });
                modeldive_ui::audit::bind(if tick.is_some() { "exercise" } else { "example" });
                if ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, &name, on) {
                    go = Some(page);
                }
                *y += 30.0;
            };
            let head = |ui: &mut Ui, y: &mut f32, s: &str, side: &str| {
                *y += 8.0;
                let r = ui.at(a, 10.0, w - 18.0, *y, 20.0);
                let sw = side.split_once('/').and_then(|(_, n)| n.parse::<f32>().ok()).unwrap_or(0.0) * 10.0 + 6.0;
                ui.label(ui.at(r, 0.0, r.w - sw, r.y, 20.0), s, 11.5, Font::Bold, t.muted);
                // How many are solved: a dot for each.
                if let Some((k, n)) = side.split_once('/').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))) {
                    let whole = ui.at(r, r.w - n as f32 * 10.0, n as f32 * 10.0, r.y, 20.0);
                    for i in 0..n {
                        let c = ui.at(whole, i as f32 * 10.0, 10.0, r.y, 20.0);
                        ui.canvas.fill_circle(c.x + 5.0, c.y + 10.0, 3.2, if i < k { t.good } else { t.muted.with_alpha(0.35) });
                    }
                    ui.tooltip(whole, side.to_string());
                }
                *y += 23.0;
            };
            row(ui, &mut y, String::new(), mark("My program"), None);
            for (i, p) in PARTS.iter().enumerate() {
                let of: Vec<&Task> = TASKS.iter().filter(|x| x.part == i).collect();
                let k = of.iter().filter(|x| done.iter().any(|d| d == x.id)).count();
                head(ui, &mut y, &tr_dyn(p), &format!("{k}/{}", of.len()));
                for x in of {
                    row(ui, &mut y, format!("t:{}", x.id), x.title, Some(done.iter().any(|d| d == x.id)));
                }
            }
            head(ui, &mut y, &tr("Programs from the lessons"), "");
            for c in CODE {
                if let Some(l) = super::course::find(c.0) {
                    row(ui, &mut y, format!("x:{}", c.0), l.title, None);
                }
            }
            y - a.y
        });
        if let Some(p) = go {
            self.open(&p);
        }
    }

    /// The exercise over the editor: what to do, and help. Returns its height.
    fn sheet(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, task: &'static Task) -> f32 {
        let t = ui.theme.clone();
        let w = r.w - 28.0;
        let (title, ask, hint) = (tr_dyn(task.title), tr_dyn(task.ask), tr_dyn(task.hint));
        let ah = ui.paragraph_height(w, &ask, 13.0, Font::Regular);
        let hh = if self.hint { ui.paragraph_height(w - 14.0, &hint, 12.5, Font::Regular) + 12.0 } else { 0.0 };
        let h = 12.0 + 22.0 + ah + hh + 44.0;
        let card = Rect::new(r.x, r.y, r.w, h);
        ui.canvas.fill_round_rect(card, 12.0, t.surface);
        ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
        ui.label(ui.at(card, 14.0, w, card.y + 9.0, 22.0), &title, 14.5, Font::Bold, t.ink);
        let mut y = card.y + 34.0;
        ui.paragraph(ui.at(card, 14.0, w, y, ah), &ask, 13.0, Font::Regular, t.ink);
        y += ah + 6.0;
        if self.hint {
            let b = ui.at(card, 14.0, w, y, hh - 6.0);
            ui.canvas.fill_round_rect(b, 7.0, t.warning.with_alpha(0.12));
            ui.paragraph(b.pad(8.0, 4.0, 6.0, 0.0), &hint, 12.5, Font::Regular, t.ink2);
            y += hh;
        }
        let mut dx = 14.0;
        if !self.hint {
            let s = tr("Give me a hint");
            let bw = ui.button_width(&s);
            self.hint = ui.button(ui.at(card, dx, bw, y, 28.0), &s, ButtonKind::Ghost);
            dx += bw + 6.0;
        }
        if let Some(l) = super::course::find(task.lesson) {
            let s = tr("Show me the lesson");
            let bw = ui.button_width(&s);
            if dx + bw < r.w - 10.0 {
                let b = ui.at(card, dx, bw, y, 28.0);
                ui.tooltip(b, tr_dyn(l.title));
                if ui.button(b, &s, ButtonKind::Ghost) {
                    super::course::open(ctx, l.id);
                }
            }
        }
        h
    }

    fn editor(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let mut top = r.y;
        let task = self.task();
        if let Some(x) = task {
            top += self.sheet(ui, ctx, r, x) + 10.0;
        }
        // The buttons under the editor: they may take two lines in a narrow window.
        let busy = self.run.is_some();
        let asks = self.text.contains("input(");
        let below = 42.0 + if asks { 76.0 } else { 0.0 };
        let area = Rect::new(r.x, top, r.w, (r.bottom() - top - below).max(60.0));
        let mut marks = Vec::new();
        let fresh = self.text == self.ran;
        if let (Some(o), true) = (&self.out, fresh) {
            if self.side == Side::Steps {
                if let Some(s) = o.steps.get(self.step) {
                    marks.push((s.line, t.series));
                }
            } else if let Some(e) = o.err.as_ref().filter(|e| e.line > 0) {
                marks.push((e.line, t.critical));
            }
        }
        let was = self.text.clone();
        let colours = |line: &str| minipy::colours(line).into_iter().map(|(k, s)| (colour(&t, k), s)).collect::<Vec<_>>();
        modeldive_ui::audit::bind("write");
        let sent = ui.code_area(id("codelab-code"), area, &mut self.text, &tr("Write your program here"), &Code { colours: &colours, marks });
        if self.text != was {
            if self.text.len() > MOST {
                self.text = was;
            } else {
                self.store();
                self.before = None;
            }
        }
        let mut y = area.bottom() + 8.0;
        if asks {
            let f = Rect::new(r.x, y, r.w, 68.0);
            let mut v = self.kept.inputs.clone();
            if act::text_area(ui, "write", id("codelab-inputs"), f, &mut v, &tr("What input() reads: one answer per line")) {
                self.start(false);
            }
            if v != self.kept.inputs {
                self.kept.inputs = v.chars().take(4000).collect();
                self.dirty = self.dirty.or(Some(Instant::now()));
            }
            y += 76.0;
        }
        let mut dx = 0.0;
        let mut run = sent;
        let mut check = false;
        if busy {
            let s = tr("Stop");
            let bw = ui.button_width(&s).max(84.0);
            if ui.button(ui.at(r, dx, bw, y, 32.0), &s, ButtonKind::Normal) {
                if let Some(x) = &self.run {
                    x.stop.store(true, Ordering::Relaxed);
                }
            }
            dx += bw + 8.0;
        } else {
            let s = tr("Run");
            let bw = ui.button_width(&s).max(84.0);
            let b = ui.at(r, dx, bw, y, 32.0);
            ui.tooltip(b, tr("Command or Ctrl with Enter runs it too"));
            run |= act::button(ui, "run", b, &s, if task.is_some() { ButtonKind::Normal } else { ButtonKind::Primary });
            dx += bw + 8.0;
            if task.is_some() {
                let s = tr("Check");
                let bw = ui.button_width(&s).max(84.0);
                check = act::button(ui, "check", ui.at(r, dx, bw, y, 32.0), &s, ButtonKind::Primary);
                dx += bw + 8.0;
            }
        }
        // Back to how the page began, and back again.
        let changed = Some(self.text.as_str()) != start_of(&self.kept.at);
        let label = if self.before.is_some() { tr("Bring mine back") } else { tr("Start again") };
        let bw = ui.button_width(&label);
        let offer = (changed || self.before.is_some()) && dx + bw <= r.w;
        if offer && ui.button(ui.at(r, dx, bw, y, 32.0), &label, ButtonKind::Ghost) {
            match self.before.take() {
                Some(b) => self.text = b,
                None => {
                    self.before = Some(std::mem::replace(&mut self.text, start_of(&self.kept.at).unwrap_or("").into()));
                }
            }
            self.store();
        }
        if offer {
            dx += bw + 8.0;
        }
        let s = tr("Copy");
        let bw = ui.button_width(&s);
        if dx + bw <= r.w && ui.button(ui.at(r, dx, bw, y, 32.0), &s, ButtonKind::Ghost) {
            ui.state.clipboard_out = Some(self.text.clone());
        }
        if (run || check) && !busy {
            self.start(check);
        }
    }

    /// Before a run: the program's own lines drawn small, read one after another; a line that
    /// prints sends its words down to the screen under them.
    fn waiting(&self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let time = super::build_parts::clock(ui);
        let lines: Vec<&str> = self.text.lines().collect();
        let lines: Vec<&str> = lines.iter().copied().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#')).take(14).collect();
        if r.h < 150.0 || r.w < 120.0 || lines.is_empty() {
            return;
        }
        let rtl = std::mem::replace(&mut ui.state.rtl, false);
        let code = Rect::new(r.x, r.y, r.w, r.h * 0.6);
        let step = (code.h / lines.len() as f32).min(56.0);
        let screen_h = r.h - step * lines.len() as f32 - 36.0;
        let screen = Rect::new(r.x, code.y + step * lines.len() as f32 + 34.0, r.w, screen_h);
        let longest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(1).max(24) as f32;
        let each = (r.w - 34.0) / longest;
        let turn = (time * 1.5) as usize % lines.len();
        let part = (time * 1.5).fract();
        ui.canvas.fill_round_rect(screen, 10.0, t.inset);
        ui.canvas.stroke_round_rect(screen, 10.0, 1.2, t.border);
        let mut printed = 0;
        let prints = lines.iter().filter(|l| l.contains("print(")).count().max(1);
        let out_step = ((screen_h - 20.0) / prints as f32).min(30.0);
        for (i, l) in lines.iter().enumerate() {
            let y = code.y + i as f32 * step;
            let says = l.contains("print(");
            let c = if says { t.palette[1] } else { t.series };
            let indent = (l.chars().count() - l.trim_start().chars().count()) as f32;
            if i == turn {
                ui.canvas.fill_round_rect(Rect::new(r.x, y + 1.0, r.w, step - 2.0), 6.0, c.with_alpha(0.12));
                ui.canvas.fill_triangle([(r.x + 6.0, y + step / 2.0 - 5.0), (r.x + 6.0, y + step / 2.0 + 5.0), (r.x + 14.0, y + step / 2.0)], c);
            }
            // Every word of the line is a bar as long as it is.
            let mut x = r.x + 24.0 + indent * each;
            for (k, w) in l.split_whitespace().enumerate() {
                let len = w.chars().count() as f32 * each;
                let thick = (step * 0.36).clamp(4.0, 10.0);
                ui.canvas.fill_round_rect(Rect::new(x, y + (step - thick) / 2.0, len.max(3.0), thick), thick / 2.0, c.with_alpha(if i == turn { 0.95 } else if k == 0 { 0.5 } else { 0.28 }));
                x += len + each;
            }
            if says {
                let len = ((l.trim().chars().count() as f32 - 7.0).max(3.0) * each * 0.7).min(screen.w - 30.0);
                let to = (screen.x + 14.0, screen.y + 14.0 + printed as f32 * out_step);
                if i <= turn {
                    let grown = if i == turn { ((part - 0.55) / 0.45).clamp(0.0, 1.0) } else { 1.0 };
                    let thick = (out_step * 0.45).clamp(3.0, 9.0);
                    ui.canvas.fill_round_rect(Rect::new(to.0, to.1, len * grown, thick), thick / 2.0, t.palette[1].with_alpha(0.8));
                }
                if i == turn && part < 0.55 {
                    let u = modeldive_ui::motion::ease(modeldive_ui::motion::Ease::InOutQuad, part / 0.55);
                    let from = (r.x + 24.0 + indent * each, y + step / 2.0);
                    ui.canvas.fill_circle(from.0 + (to.0 - from.0) * u, from.1 + (to.1 - from.1) * u, 5.0, t.palette[1]);
                }
                printed += 1;
            }
        }
        ui.state.rtl = rtl;
    }

    fn results(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.canvas.fill_round_rect(r, 12.0, t.surface);
        ui.canvas.stroke_round_rect(r, 12.0, 1.0, t.border);
        let r = r.pad(12.0, 10.0, 12.0, 10.0);
        let task = self.task();
        let mut names = vec![tr("Output"), tr("Step by step")];
        let mut sides = vec![Side::Output, Side::Steps];
        if task.is_some() {
            names.push(tr("Solution"));
            sides.push(Side::Solution);
        }
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let at = sides.iter().position(|s| *s == self.side).unwrap_or(0);
        if let Some(k) = ui.segmented(Rect::new(r.x, r.y, r.w.min(120.0 * refs.len() as f32), 28.0), &refs, at) {
            self.side = sides[k];
            self.play = None;
        }
        let mut body = Rect::new(r.x, r.y + 38.0, r.w, (r.h - 38.0).max(20.0));
        if self.side == Side::Solution {
            if let Some(x) = task {
                return Self::listing(ui, id("codelab-solution"), body, x.solution);
            }
        }
        if let Some(run) = &self.run {
            if run.since.elapsed().as_secs_f32() > 0.3 {
                ui.spinner(body.x + 12.0, body.y + 12.0, 7.0);
                ui.label(ui.at(body, 30.0, body.w - 30.0, body.y, 24.0), &tr("Running…"), 13.0, Font::Regular, t.ink2);
            }
            ui.wake_in(0.05);
            return;
        }
        let Some(o) = self.out.clone() else {
            let s = tr("Press Run. What the program prints comes here.");
            let h = ui.paragraph(body, &s, 13.0, Font::Regular, t.muted);
            self.waiting(ui, body.pad(0.0, h + 14.0, 0.0, 0.0));
            return;
        };
        if self.side == Side::Steps {
            return self.steps(ui, body, &o);
        }
        // The verdict of an exercise.
        let mut next = false;
        if let Some(v) = &self.verdict {
            let (head, text, c) = match v {
                Verdict::Right => (tr("Right."), if self.kept.done.len() == TASKS.len() { tr("That was the last one. Every exercise is solved.") } else { String::new() }, t.good),
                Verdict::Error => (tr("Not yet."), tr("The program stops with an error. Repair that first."), t.warning),
                Verdict::Differs { what, got, want } => {
                    let cut = |s: &str| if s.is_empty() { tr("nothing") } else if s.chars().count() > 160 { format!("{}…", s.chars().take(160).collect::<String>()) } else { s.to_string() };
                    (tr("Not yet."), trf("{} gives {}, but it should give {}.", &[&crate::util::ltr(what), &crate::util::ltr(cut(got)), &crate::util::ltr(cut(want))]), t.warning)
                }
            };
            let th = if text.is_empty() { 0.0 } else { ui.paragraph_height(body.w - 24.0, &text, 12.5, Font::Regular) + 4.0 };
            let bh = 34.0 + th;
            let b = Rect::new(body.x, body.y, body.w, bh);
            ui.canvas.fill_round_rect(b, 9.0, c.with_alpha(0.14));
            ui.label(ui.at(b, 12.0, body.w - 24.0, b.y + 6.0, 22.0), &head, 14.0, Font::Bold, t.ink);
            if !text.is_empty() {
                ui.paragraph(ui.at(b, 12.0, body.w - 24.0, b.y + 28.0, th), &text, 12.5, Font::Regular, t.ink2);
            }
            if *v == Verdict::Right && self.next_task().is_some() {
                let s = tr("Next exercise");
                let bw = ui.button_width(&s);
                next = ui.button(ui.at(b, body.w - bw - 4.0, bw, b.y + 3.0, 28.0), &s, ButtonKind::Primary);
            }
            body = Rect::new(body.x, body.y + bh + 8.0, body.w, (body.h - bh - 8.0).max(20.0));
        }
        ui.scroll(id("codelab-out"), body, |ui, a| {
            let w = a.w - 8.0;
            let mut y = a.y;
            if o.out.is_empty() && o.err.is_none() {
                let s = tr("It ran and printed nothing. print(…) shows a value.");
                y += ui.paragraph(ui.at(a, 0.0, w, y, 40.0), &s, 13.0, Font::Regular, t.muted) + 6.0;
            }
            y += Self::printed(ui, Rect::new(a.x, y, w, 0.0), a, &o.out);
            if let Some(e) = &o.err {
                y += 6.0;
                let stopped = e.kind == minipy::HALT;
                let head = if stopped { tr("Stopped") } else { format!("{}: {}", e.kind, e.msg) };
                let line = if e.line > 0 { trf("Line {}", &[&e.line]) } else { String::new() };
                let help = advice(&e.kind, &e.msg).map(tr_dyn).unwrap_or_default();
                // How the program got there: only worth a line when it was inside a function.
                let way = o.back.iter().rev().take(4).rev().map(|(f, l)| format!("{f} ({l})")).collect::<Vec<_>>().join(" → ");
                let hh = ui.paragraph_height(w - 24.0, &head, 13.0, Font::Mono);
                let ph = ui.paragraph_height(w - 24.0, &help, 13.0, Font::Regular);
                let bh = 20.0 + if line.is_empty() { 0.0 } else { 18.0 } + hh + ph + 6.0 + if way.is_empty() { 0.0 } else { 20.0 };
                let b = ui.at(a, 0.0, w, y, bh);
                ui.canvas.fill_round_rect(b, 9.0, t.critical.with_alpha(0.1));
                let mut by = b.y + 9.0;
                if !line.is_empty() {
                    ui.label(ui.at(b, 12.0, w - 24.0, by, 17.0), &line, 12.0, Font::Bold, t.critical);
                    by += 18.0;
                }
                ui.paragraph(ui.at(b, 12.0, w - 24.0, by, hh), &crate::util::ltr(&head), 13.0, Font::Mono, t.ink);
                by += hh + 5.0;
                ui.paragraph(ui.at(b, 12.0, w - 24.0, by, ph), &help, 13.0, Font::Regular, t.ink2);
                by += ph + 2.0;
                if !way.is_empty() {
                    ui.label(ui.at(b, 12.0, w - 24.0, by, 18.0), &crate::util::ltr(&way), 11.5, Font::Mono, t.muted);
                }
                y += bh + 6.0;
            }
            if !o.vars.is_empty() {
                y += 10.0;
                ui.label(ui.at(a, 0.0, w, y, 20.0), &tr("What the names hold at the end"), 12.0, Font::Bold, t.muted);
                y += 24.0;
                y += Self::names(ui, Rect::new(a.x, y, w, 0.0), &o.vars.iter().map(|(n, k, v)| (n.clone(), k.clone(), v.clone(), false)).collect::<Vec<_>>());
            }
            y - a.y
        });
        if next {
            if let Some(n) = self.next_task() {
                self.open(&format!("t:{}", n.id));
            }
        }
    }

    /// The next exercise that is not solved yet, after this one and then from the start.
    fn next_task(&self) -> Option<&'static Task> {
        let at = TASKS.iter().position(|t| format!("t:{}", t.id) == self.kept.at)?;
        let open = |t: &&'static Task| !self.kept.done.iter().any(|d| d == t.id);
        TASKS[at + 1..].iter().find(open).or_else(|| TASKS[..at].iter().find(open))
    }

    /// What a program printed, line under line, always from the left. Only the lines on the
    /// screen are drawn. Returns the height.
    fn printed(ui: &mut Ui, r: Rect, seen: Rect, s: &str) -> f32 {
        let t = ui.theme.clone();
        const LH: f32 = 19.0;
        let mut y = r.y;
        for line in s.lines() {
            // A long line goes on below.
            let parts = if line.len() < 40 { vec![line.to_string()] } else { ui.text.wrap(&line.chars().take(4000).collect::<String>(), r.w, 13.0, Font::Mono, ui.canvas.scale) };
            for p in parts.iter().map(String::as_str).chain(parts.is_empty().then_some("")) {
                if y + LH > seen.y - 20.0 && y < seen.y + 4000.0 {
                    ui.text.draw(ui.canvas, p, r.x, y + 14.0, 13.0, Font::Mono, t.ink);
                }
                y += LH;
            }
        }
        y - r.y
    }

    /// Names, kinds and values. The last field: it has just changed.
    fn names(ui: &mut Ui, r: Rect, rows: &[(String, String, String, bool)]) -> f32 {
        let t = ui.theme.clone();
        let nw = (r.w * 0.3).clamp(60.0, 130.0);
        let kw = if rows.iter().any(|x| !x.1.is_empty()) { 56.0 } else { 0.0 };
        let vw = r.w - nw - kw - 20.0;
        let mut y = r.y;
        for (n, k, v, new) in rows {
            let short: String = if v.chars().count() > 300 { format!("{}…", v.chars().take(300).collect::<String>()) } else { v.clone() };
            let vh = ui.paragraph_height(vw, &short, 12.5, Font::Mono).max(18.0);
            let b = Rect::new(r.x, y, r.w, vh + 8.0);
            if *new {
                ui.canvas.fill_round_rect(b, 6.0, t.series.with_alpha(0.14));
            }
            ui.canvas.fill_rect(Rect::new(b.x, b.bottom() - 0.5, b.w, 1.0), t.border.with_alpha(0.5));
            let fit = ((nw - 8.0) / ui.text_width("m", 12.5, Font::Mono)) as usize;
            let name = if n.chars().count() > fit { format!("{}…", n.chars().take(fit.saturating_sub(1)).collect::<String>()) } else { n.clone() };
            ui.text.draw(ui.canvas, &name, b.x + 6.0, y + 17.0, 12.5, Font::Mono, t.series_strong);
            if kw > 0.0 {
                ui.text.draw(ui.canvas, k, b.x + 6.0 + nw, y + 17.0, 11.5, Font::Regular, t.muted);
            }
            let rtl = std::mem::replace(&mut ui.state.rtl, false);
            ui.paragraph(Rect::new(b.x + 10.0 + nw + kw, y + 4.0, vw, vh), &short, 12.5, Font::Mono, t.ink);
            ui.state.rtl = rtl;
            y += vh + 8.0;
        }
        y - r.y
    }

    fn steps(&mut self, ui: &mut Ui, r: Rect, o: &Outcome) {
        let t = ui.theme.clone();
        let k = o.steps.len();
        if k == 0 {
            ui.paragraph(r, &tr("Nothing ran, so there are no steps."), 13.0, Font::Regular, t.muted);
            return;
        }
        self.step = self.step.min(k - 1);
        // Play goes on by itself, one line at a time.
        if let Some(p) = self.play {
            if p.elapsed().as_secs_f32() > 0.7 {
                self.step += 1;
                self.play = (self.step + 1 < k).then(Instant::now);
                self.step = self.step.min(k - 1);
            }
            ui.wake_in(0.05);
        }
        let row = Rect::new(r.x, r.y, r.w, 30.0);
        let rtl = ui.state.rtl;
        if act::button_enabled(ui, "step", ui.at(row, 0.0, 34.0, row.y, 30.0), if rtl { "›" } else { "‹" }, ButtonKind::Normal, self.step > 0) {
            self.step -= 1;
            self.play = None;
        }
        if act::button_enabled(ui, "step", ui.at(row, 40.0, 34.0, row.y, 30.0), if rtl { "‹" } else { "›" }, ButtonKind::Normal, self.step + 1 < k) {
            self.step += 1;
            self.play = None;
        }
        let s = if self.play.is_some() { tr("Pause") } else { tr("Play") };
        let bw = ui.button_width(&s).max(64.0);
        if ui.button(ui.at(row, 80.0, bw, row.y, 30.0), &s, ButtonKind::Normal) {
            self.play = match self.play.take() {
                Some(_) => None,
                None => {
                    if self.step + 1 >= k {
                        self.step = 0;
                    }
                    Some(Instant::now())
                }
            };
        }
        let count = trf("{} of {}", &[&(self.step + 1), &k]);
        let cw = ui.text_width(&count, 12.0, Font::Regular) + 8.0;
        let sx = 80.0 + bw + 10.0;
        if row.w > sx + cw + 60.0 {
            let mut v = self.step as f32;
            if act::slider(ui, "step", id("codelab-step"), ui.at(row, sx, row.w - sx - cw - 8.0, row.y + 5.0, 20.0), &mut v, 0.0, (k - 1).max(1) as f32) {
                self.step = (v.round() as usize).min(k - 1);
                self.play = None;
            }
        }
        ui.label_center(ui.at(row, row.w - cw, cw, row.y, 30.0), &count, 12.0, Font::Regular, t.ink2);
        let s = &o.steps[self.step];
        let last = self.step + 1 == k;
        let old = self.step.checked_sub(1).map(|i| &o.steps[i]);
        let area = Rect::new(r.x, r.y + 40.0, r.w, (r.h - 40.0).max(20.0));
        ui.scroll(id("codelab-steps"), area, |ui, a| {
            let w = a.w - 8.0;
            let mut y = a.y;
            let what = if s.inside.is_empty() { trf("Line {} runs next.", &[&s.line]) } else { trf("Line {} runs next, inside {}.", &[&s.line, &crate::util::ltr(&s.inside)]) };
            y += ui.paragraph(ui.at(a, 0.0, w, y, 40.0), &what, 13.0, Font::Medium, t.ink) + 8.0;
            let rows: Vec<_> = s.vars.iter().map(|(n, v)| (n.clone(), String::new(), v.clone(), old.is_some_and(|p| p.inside == s.inside && !p.vars.iter().any(|q| q.0 == *n && q.1 == *v)))).collect();
            if rows.is_empty() {
                y += ui.paragraph(ui.at(a, 0.0, w, y, 40.0), &tr("No name holds a value yet."), 12.5, Font::Regular, t.muted) + 4.0;
            }
            y += Self::names(ui, Rect::new(a.x, y, w, 0.0), &rows);
            let out = o.out.get(..s.printed).unwrap_or(&o.out);
            if !out.is_empty() {
                y += 12.0;
                ui.label(ui.at(a, 0.0, w, y, 20.0), &tr("Printed so far"), 12.0, Font::Bold, t.muted);
                y += 24.0;
                y += Self::printed(ui, Rect::new(a.x, y, w, 0.0), a, out);
            }
            if last && o.cut {
                y += 10.0;
                y += ui.paragraph(ui.at(a, 0.0, w, y, 40.0), &tr("The program ran on, but only its first steps are shown here."), 12.5, Font::Regular, t.muted);
            }
            y - a.y
        });
    }

    /// A program to read, with its colours.
    fn listing(ui: &mut Ui, wid: u64, r: Rect, code: &str) {
        let t = ui.theme.clone();
        ui.scroll(wid, r, |ui, a| {
            let scale = ui.canvas.scale;
            let mut y = a.y;
            for line in code.lines() {
                let size = (13.0 * (a.w - 10.0) / ui.text.width(line, 13.0, Font::Mono, scale).max(1.0)).clamp(9.5, 13.0);
                let mut x = a.x;
                for (k, s) in minipy::colours(line) {
                    ui.text.draw(ui.canvas, &s, x, y + 14.0, size, Font::Mono, colour(&t, k));
                    x += ui.text.width(&s, size, Font::Mono, scale);
                }
                y += 19.5;
            }
            y - a.y
        });
    }
}

impl View for CodeLab {
    fn name(&self) -> &'static str {
        mark("Code lab")
    }
    fn group(&self) -> &'static str {
        mark("Learn")
    }
    fn section(&self) -> Section {
        Section::Learn
    }
    fn hint(&self) -> &'static str {
        mark("Write Python and run it here, with nothing to install")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.run.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Code lab: a small Python for learners (math, random, statistics; no files, no numpy). {} of {} exercises solved.", self.kept.done.len(), TASKS.len());
        if !self.ready {
            return s;
        }
        s += &format!(" Open: \"{}\".", self.title());
        if let Some(t) = self.task() {
            s += &format!(" The exercise: {} Help with a hint first, not with the finished solution.", t.ask);
        }
        s += &format!("\nThe program:\n{}", self.text.chars().take(4000).collect::<String>());
        if let Some(o) = &self.out {
            s += &format!("\nIt printed:\n{}", o.out.chars().take(1500).collect::<String>());
            if let Some(e) = &o.err {
                s += &format!("\nIt stopped at line {} with {}: {}", e.line, e.kind, e.msg);
            }
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = obj! {
            "page" => self.kept.at.clone(), "title" => self.title(), "code" => self.text.clone(), "running" => self.run.is_some(),
            "solved" => Json::Array(self.kept.done.iter().map(|d| Json::from(d.clone())).collect()),
            "pages" => Json::Array(Self::pages().into_iter().map(|(p, t)| obj! { "page" => p, "title" => t }).collect()),
        };
        if let Some(t) = self.task() {
            j.insert("task", t.ask);
        }
        if let Some(o) = &self.out {
            j.insert("output", o.out.clone());
            j.insert("steps", o.ran as f64);
            j.insert("seconds", o.seconds);
            j.insert("variables", Json::Array(o.vars.iter().map(|(n, k, v)| obj! { "name" => n.clone(), "kind" => k.clone(), "value" => v.clone() }).collect()));
            if let Some(e) = &o.err {
                j.insert("error", obj! { "line" => e.line, "kind" => e.kind.clone(), "message" => e.msg.clone(), "advice" => advice(&e.kind, &e.msg).unwrap_or("") });
            }
        }
        match &self.verdict {
            Some(Verdict::Right) => j.insert("verdict", "right"),
            Some(Verdict::Error) => j.insert("verdict", "error"),
            Some(Verdict::Differs { what, got, want }) => j.insert("verdict", format!("{what} gives {got}, expected {want}")),
            None => {}
        };
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        let data = t("object", "page, title, code, output, error (line, kind, message, advice), variables, verdict of a check, solved, pages.");
        vec![
            ActionSpec::new("read", mark("Read the Code lab"), "The open program, what it printed, its error with advice, the variables, the exercises solved, and every page there is.").read_only().returns("data", data.clone()),
            ActionSpec::new("write", mark("Write a program"), "Put a program into the editor of the open page (a small Python: math, random and statistics only; no files, network or other modules).").str("code", "The whole program.").req().str("inputs", "What input() reads, one answer per line.").returns("data", data.clone()),
            ActionSpec::new("run", mark("Run the program"), "Run the program in the editor, or the given one (it replaces the editor's). It is stopped after ten seconds.").str("code", "A program to put into the editor first.").long().returns("data", data.clone()),
            ActionSpec::new("check", mark("Check the exercise"), "Run the program as an answer to the open exercise and say whether it is right.").long().returns("data", data.clone()),
            ActionSpec::new("exercise", mark("Open an exercise"), "Open an exercise by its id or title (ids: the pages that begin with t: in read).").str("id", "The exercise.").req().returns("data", data.clone()),
            ActionSpec::new("example", mark("Open a lesson's program"), "Open the program that belongs to a lesson, by the lesson's id (py-first, py-for…); empty for the free page.").str("id", "The lesson.").returns("data", data.clone()),
            ActionSpec::new("step", mark("Go to a step of the run"), "Show the program step by step: which line runs, what the names hold and what is printed so far.").int("step", "The step, from 1.").req().range(1.0, 800.0).returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        self.load();
        let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").trim_end();
        match action {
            "read" => Some(format!("Code lab, \"{}\".", self.title())),
            "write" | "run" => {
                if s("code").len() > MOST {
                    return Some("error: the program is too long".into());
                }
                if !s("code").is_empty() {
                    self.text = format!("{}\n", s("code"));
                    self.store();
                }
                if let Some(v) = args.get("inputs").and_then(Json::as_str) {
                    self.kept.inputs = v.into();
                }
                if action == "write" {
                    return Some("The program is in the editor.".into());
                }
                self.start(false);
                Some("The program runs.".into())
            }
            "check" => {
                if self.task().is_none() {
                    return Some("error: no exercise is open; open one with exercise".into());
                }
                self.start(true);
                Some("Checking the exercise.".into())
            }
            "exercise" => {
                let want = s("id").trim().trim_start_matches("t:").to_lowercase();
                let t = find(&want).or_else(|| TASKS.iter().find(|t| !want.is_empty() && (t.title.to_lowercase().contains(&want) || tr_dyn(t.title).to_lowercase().contains(&want))));
                Some(match t {
                    Some(t) => {
                        self.open(&format!("t:{}", t.id));
                        format!("Opened the exercise \"{}\": {}", t.title, t.ask)
                    }
                    None => format!("error: no exercise \"{want}\". Exercises: {}", TASKS.iter().map(|t| t.id).collect::<Vec<_>>().join(", ")),
                })
            }
            "example" => {
                let want = s("id").trim().trim_start_matches("x:");
                let page = if want.is_empty() { String::new() } else { format!("x:{want}") };
                Some(if self.open(&page) { format!("Opened \"{}\".", self.title()) } else { format!("error: no program for \"{want}\". There are: {}", CODE.iter().map(|c| c.0).collect::<Vec<_>>().join(", ")) })
            }
            "step" => {
                let k = self.out.as_ref().map_or(0, |o| o.steps.len());
                if k == 0 {
                    return Some("error: run a program first".into());
                }
                self.side = Side::Steps;
                self.step = (args.get("step").and_then(Json::as_f64).unwrap_or(1.0).max(1.0) as usize - 1).min(k - 1);
                let x = &self.out.as_ref()?.steps[self.step];
                Some(format!("Step {} of {k}: line {} runs next. {}", self.step + 1, x.line, x.vars.iter().map(|(n, v)| format!("{n} = {v}")).collect::<Vec<_>>().join(", ")))
            }
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.load();
        self.poll();
        if let Some(d) = self.dirty {
            if d.elapsed().as_secs_f32() > 1.0 {
                self.save();
            } else {
                ui.wake_in(1.0);
            }
        }
        let r = header(ui, r, &tr("Code lab"), &tr("Write Python and run it here, with nothing to install."));
        let gap = 12.0;
        if r.w >= 880.0 {
            let lw = 224.0;
            let list = ui.at(r, 0.0, lw, r.y, r.h);
            self.list(ui, list);
            let rest = r.w - lw - gap * 2.0;
            let ew = (rest * 0.55).floor();
            let e = ui.at(r, lw + gap, ew, r.y, r.h);
            let o = ui.at(r, lw + gap * 2.0 + ew, rest - ew, r.y, r.h);
            self.editor(ui, ctx, e);
            self.results(ui, o);
            return;
        }
        // No room beside: the list becomes a menu.
        let pages = Self::pages();
        let names: Vec<String> = pages.iter().map(|(p, t)| if p.strip_prefix("t:").is_some_and(|i| self.kept.done.iter().any(|d| d == i)) { format!("✓ {}", tr_dyn(t)) } else { tr_dyn(t) }).collect();
        let at = pages.iter().position(|p| p.0 == self.kept.at).unwrap_or(0);
        if let Some(k) = act::dropdown(ui, "exercise", id("codelab-pages"), ui.at(r, 0.0, r.w.min(340.0), r.y, 30.0), &names, at) {
            self.open(&pages[k].0);
        }
        let r = Rect::new(r.x, r.y + 40.0, r.w, (r.h - 40.0).max(80.0));
        if r.w >= 620.0 {
            let ew = ((r.w - gap) * 0.55).floor();
            let (e, o) = (ui.at(r, 0.0, ew, r.y, r.h), ui.at(r, ew + gap, r.w - gap - ew, r.y, r.h));
            self.editor(ui, ctx, e);
            self.results(ui, o);
        } else {
            let eh = (r.h * 0.6).floor();
            self.editor(ui, ctx, Rect::new(r.x, r.y, r.w, eh));
            self.results(ui, Rect::new(r.x, r.y + eh + gap, r.w, (r.h - eh - gap).max(60.0)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exercises_can_be_solved_and_are_not_solved_yet() {
        let stop = Arc::new(AtomicBool::new(false));
        let mut ids = std::collections::HashSet::new();
        for t in TASKS {
            assert!(ids.insert(t.id), "{} twice", t.id);
            assert!(t.part < PARTS.len() && super::super::course::find(t.lesson).is_some(), "{}: no lesson {}", t.id, t.lesson);
            for s in [t.title, t.ask, t.hint] {
                assert!(!s.contains(['—', '!']), "{s}");
            }
            let (o, v) = judge(t, t.solution, &stop);
            assert_eq!(v, Verdict::Right, "{}: {:?}", t.id, o.err);
            assert_ne!(judge(t, t.start, &stop).1, Verdict::Right, "{} is solved before it begins", t.id);
        }
        for (i, from, _) in VARY {
            let t = find(i).unwrap();
            assert!(t.start.lines().any(|l| l == *from) && t.solution.lines().any(|l| l == *from), "{i}: {from}");
        }
    }

    #[test]
    fn an_answer_written_down_by_hand_does_not_pass() {
        let stop = Arc::new(AtomicBool::new(false));
        let by_hand = |id: &str, code: &str| judge(find(id).unwrap(), code, &stop).1;
        assert!(matches!(by_hand("swap", "a = 3\nb = 8\na = 8\nb = 3\n"), Verdict::Differs { .. }));
        assert!(matches!(by_hand("minutes", "seconds = 200\nminutes = 3\nrest = 20\n"), Verdict::Differs { .. }));
        assert_eq!(by_hand("swap", "a = 3\nb = 8\na, b = b, a\n"), Verdict::Right);
        assert_eq!(by_hand("celsius", "def celsius(f):\n    return (f - 32) / 1.8\n"), Verdict::Right);
        assert_eq!(by_hand("celsius", "def celsius(f:\n"), Verdict::Error);
    }

    #[test]
    fn values_are_compared_as_values() {
        assert!(same("0", "0.0") && same("[1, 2]", "[1.0, 2.0]") && same("(1, 2)", "[1, 2]") && same("{'a': 1, 'b': 2}", "{'b': 2, 'a': 1.0}") && same("0.30000000000000004", "0.3"));
        assert!(!same("1", "2") && !same("[1, 2]", "[1, 2, 3]") && !same("'1'", "1") && !same("True", "1") && !same("", "0"));
    }

    #[test]
    fn every_lesson_program_runs() {
        for (l, c) in CODE {
            let o = minipy::run(c, Opts::default());
            assert!(super::super::course::find(l).is_some());
            // One is broken on purpose: it is there to be repaired.
            assert_eq!(o.err.is_some(), *l == "py-errors", "{l}: {:?}", o.err);
        }
        assert!(minipy::run(FREE, Opts::default()).err.is_none());
    }

    #[test]
    fn what_was_written_is_kept() {
        let mut c = CodeLab::default();
        c.ready = true;
        c.text = c.written("");
        c.text.push_str("print(1)\n");
        assert!(c.open("t:swap") && c.text == find("swap").unwrap().start);
        assert!(!c.open("t:none") && c.open(""));
        assert!(c.text.ends_with("print(1)\n"));
        c.kept.done.push("swap".into());
        let back = Kept::read(&Json::parse(&c.kept.json().to_pretty()).unwrap());
        assert_eq!(back, c.kept);
        assert_eq!(Kept::read(&Json::parse("{\"at\":\"t:gone\",\"done\":[\"gone\",3]}").unwrap()), Kept::default());
    }
}
