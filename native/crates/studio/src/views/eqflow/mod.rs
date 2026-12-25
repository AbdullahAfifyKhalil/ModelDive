//! Equations: what is running now, as living mathematics.
//!
//! A run is a list of `Stage`s, one card per operation: its name in plain words, the formula,
//! the same formula with the run's real numbers in it, small tiles of the vectors it reads and
//! writes, and a picture of the operation happening. Playing walks the cards: numbers fly from
//! the tiles into their places, the operation happens, the result travels on. The camera goes
//! from the whole pipeline to one card to one number ("where did this come from").
//!
//! Views build the stages (`lm`, `nets`, `families`, `algo`, `stats`, `biology`) from values
//! their own run holds. A calculation is an `Ex` tree, so the printed numbers and the printed
//! result come from one place; `Stage::check` compares them. A value a run does not hold is
//! said to be missing on its card, never made up.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::motion::{ease, Ease};
use modeldive_ui::{id2, ButtonKind, Cursor, Font, Theme, Ui};

use super::math_tex::{self, Hit, Node, Style};
use crate::components::{act, playback};
use crate::foundations::{self, Evidence};
use crate::lang::{mark, tr, trf};

pub mod algos;
mod algos_more;
mod algos_own;
mod algos_shape;
pub mod bio;
pub mod stats;
pub mod build;
pub mod ex;
pub mod families;
pub mod families2;
pub mod families3;
pub mod families4;
pub mod lm;
pub mod nets;
mod nets_more;
mod pics;
pub mod pane;

use build::Row;
use ex::{num, Ex};

type Link = Arc<dyn Fn(usize, usize) -> usize + Send + Sync>;
type Pick = Arc<dyn Fn(usize) -> Vec<f32> + Send + Sync>;
type Work = Arc<dyn Fn(usize, usize) -> Option<Calc> + Send + Sync>;

/// A named vector or matrix on a card.
#[derive(Clone)]
pub struct Vals {
    /// Its symbol, in the typesetter's LaTeX.
    pub tex: String,
    /// What it is, in plain words.
    pub label: String,
    /// The shape of what is held in `data` (row after row).
    pub shape: Vec<usize>,
    pub data: Row,
    /// Names of the elements (vector) or rows (matrix): token texts, classes, columns.
    pub names: Vec<String>,
    /// The stage that made it; element i here is element off + i there.
    pub from: Option<String>,
    pub off: usize,
    /// The shape of the whole, when `data` is a part of it.
    pub whole: Option<Vec<usize>>,
    pub pick: Option<Pick>,
    /// For picked values: (result, element here) → the element of the stage that made it.
    pub link: Option<Link>,
}

/// The working behind one result.
pub struct Calc {
    pub ex: Ex,
    /// The value the run holds.
    pub result: f64,
}

/// How a card shows its operation happening.
#[derive(Clone)]
pub enum Motion {
    /// Each term is a bar; they add up along the line below.
    Terms,
    /// Bars change from `before` to `after` (softmax, a norm, temperature, a cut).
    Bars { before: Row, after: Row, names: Vec<String>, hot: Option<usize> },
    /// A point runs along the curve of a function.
    Curve(fn(f64) -> f64, String),
    /// Two rows of values join into a third.
    Merge(Row, Row),
    /// A pair of values turns by an angle.
    Turn { from: (f32, f32), angle: f64 },
    /// One row of a table is picked out.
    Lookup { rows: usize, row: usize },
    /// A pointer falls on a line cut by probability.
    Draw { p: Row, at: f32, names: Vec<String>, chosen: usize },
    /// A small window slides over a longer row; `at` is where it stands for the shown result.
    Slide { seq: Row, window: usize, step: usize, at: usize },
    /// A picture (rows × columns) coloured by value; `boxed` marks (row, column, rows, columns).
    Heat { rows: usize, cols: usize, data: Row, boxed: Option<(usize, usize, usize, usize)> },
    /// Points on a plane: (x, y, group); a line from the first highlighted one to the others.
    Points { pts: Arc<Vec<(f32, f32, usize)>>, hot: Vec<usize>, line: Option<(f32, f32)> },
    /// Yes / no questions down a tree: (question, answer).
    Path(Arc<Vec<(String, bool)>>),
}

/// One operation of the run.
#[derive(Clone)]
pub struct Stage {
    pub id: String,
    /// Where it happens ("Layer 3 · head 2").
    pub group: String,
    pub title: String,
    pub plain: String,
    pub formula: String,
    pub inputs: Vec<Vals>,
    pub output: Vals,
    pub motion: Motion,
    /// The lesson behind it (`foundations::IDS`).
    pub idea: &'static str,
    pub calc: Option<Work>,
    /// The result shown first.
    pub focus: usize,
    /// Said on the card: what is missing, or changed by an intervention.
    pub note: Option<String>,
    /// Largest difference from the engine's own record of these values, where it has one.
    pub off_by: Option<f32>,
}

impl Stage {
    /// Work out result `i` from its printed parts: (from the calculation, held by the run).
    pub fn check(&self, i: usize, k: usize) -> Option<(f64, f64)> {
        let c = (self.calc.as_ref()?)(i, k)?;
        Some((c.ex.eval(), c.result))
    }
}

/// A list the host offers beside the cards (layer, head, column…).
pub struct Knob {
    pub name: String,
    pub options: Vec<String>,
    pub value: usize,
}

pub struct Opts<'a> {
    /// The view's name: evidence for a lesson says where it came from.
    pub view: &'a str,
    pub knobs: Vec<Knob>,
    /// Said beside the knobs ("token 12: ' cat'").
    pub status: String,
    /// The run is still going: values refresh in place.
    pub live: bool,
    /// The view action the controls belong to.
    pub action: &'static str,
}

pub enum Event {
    Knob(usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Zoom {
    Pipeline,
    Step,
    Number,
}

const ZOOMS: [&str; 3] = [mark("Pipeline"), mark("Step"), mark("Number")];
const SPEEDS: [f32; 4] = [0.5, 1.0, 2.0, 4.0];
/// Seconds one card takes at normal speed.
const CARD: f32 = 5.0;

/// One place in the "where did this come from" trail.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Hop {
    Made { stage: usize, elem: usize },
    Read { stage: usize, out: usize, input: usize, elem: usize },
}

/// A card's numbers, worked out once per (stage list, step, result, width).
struct Cooked {
    key: (u64, usize, usize, usize),
    rows: Vec<Row>,
    calc: Option<Calc>,
    sym: Node,
    sub: Node,
}

pub struct EqFlow {
    pub stages: Arc<Vec<Stage>>,
    rev: u64,
    key: String,
    pub step: usize,
    /// 0 → 1 through the card.
    p: f32,
    pub playing: bool,
    speed: usize,
    pub zoom: Zoom,
    /// Eased camera: 0 pipeline … 1 step; the step position.
    near: f32,
    slide: f32,
    /// The result looked at on the current card (None: the stage's own choice).
    focus: Option<usize>,
    trail: Vec<Hop>,
    scroll: f32,
    trace_scroll: f32,
    /// When new values arrived: their tiles glow for a moment.
    pulse: f32,
    cooked: Vec<Cooked>,
    frozen: bool,
    env: bool,
}

impl Default for EqFlow {
    fn default() -> Self {
        EqFlow { stages: Default::default(), rev: 0, key: String::new(), step: 0, p: 0.0, playing: true, speed: 1, zoom: Zoom::Step, near: 1.0, slide: 0.0, focus: None, trail: Vec::new(), scroll: 0.0, trace_scroll: 0.0, pulse: 0.0, cooked: Vec::new(), frozen: false, env: false }
    }
}

fn fade(c: Color, a: f32) -> Color {
    c.with_alpha(a.clamp(0.0, 1.0))
}

/// The colour of a card's k-th input.
fn hue(t: &Theme, k: usize) -> Color {
    t.palette[[0, 1, 4, 2, 3][k % 5]]
}

impl EqFlow {
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Show these stages. The same run going on keeps the step and the camera; `restart` begins
    /// at the first card.
    pub fn set(&mut self, key: String, stages: Arc<Vec<Stage>>, restart: bool) {
        if key == self.key {
            return;
        }
        let same = !self.stages.is_empty() && self.stages.len() == stages.len() && self.stages.iter().zip(stages.iter()).all(|(a, b)| a.id == b.id);
        let at = self.stages.get(self.step).map(|s| s.id.clone());
        self.key = key;
        self.stages = stages;
        self.rev += 1;
        self.cooked.clear();
        self.pulse = 1.0;
        if restart {
            self.step = 0;
            self.slide = 0.0;
            self.p = 0.0;
            self.trail.clear();
            self.focus = None;
        } else if !same {
            self.step = at.and_then(|id| self.stages.iter().position(|s| s.id == id)).unwrap_or(0);
            self.slide = self.step as f32;
            self.trail.clear();
            self.focus = None;
        }
        self.step = self.step.min(self.stages.len().saturating_sub(1));
        if !self.env && !self.stages.is_empty() {
            self.env = true;
            self.read_env();
        }
    }

    /// Snapshots choose the card, its moment and the camera by environment.
    fn read_env(&mut self) {
        let get = |k: &str| std::env::var(k).ok();
        if let Some(s) = get("MODELDIVE_EQ_STEP") {
            self.go(&s);
            self.slide = self.step as f32;
        }
        if let Some(t) = get("MODELDIVE_EQ_T").and_then(|v| v.parse::<f32>().ok()) {
            self.p = t.clamp(0.0, 1.0);
            self.frozen = true;
            self.playing = false;
        }
        if let Some(z) = get("MODELDIVE_EQ_ZOOM") {
            self.set_zoom(&z);
            self.near = if self.zoom == Zoom::Pipeline { 0.0 } else { 1.0 };
        }
        if let Some(e) = get("MODELDIVE_EQ_TRACE").and_then(|v| v.parse::<usize>().ok()) {
            self.trace(Some(e));
        }
    }

    /// To a card by number (from 1), id, or "next" / "back".
    pub fn go(&mut self, to: &str) -> bool {
        let last = self.stages.len().saturating_sub(1);
        let i = match to {
            "next" => (self.step + 1).min(last),
            "back" => self.step.saturating_sub(1),
            _ => match to.parse::<usize>() {
                Ok(n) => n.saturating_sub(1).min(last),
                Err(_) => match self.stages.iter().position(|s| s.id == to) {
                    Some(i) => i,
                    None => return false,
                },
            },
        };
        self.jump(i, 0.0);
        true
    }

    fn jump(&mut self, i: usize, p: f32) {
        if i != self.step {
            self.focus = None;
            self.scroll = 0.0;
            self.trail.clear();
            if self.zoom == Zoom::Number {
                self.zoom = Zoom::Step;
            }
        }
        self.step = i;
        self.p = p;
    }

    pub fn set_zoom(&mut self, z: &str) -> bool {
        self.zoom = match z.to_ascii_lowercase().as_str() {
            "pipeline" => Zoom::Pipeline,
            "step" => Zoom::Step,
            "number" => {
                if self.trail.is_empty() {
                    self.trace(None);
                }
                Zoom::Number
            }
            _ => return false,
        };
        true
    }

    /// Open the working behind result `elem` of the current card (None: the one on it now).
    pub fn trace(&mut self, elem: Option<usize>) -> bool {
        let Some(s) = self.stages.get(self.step) else { return false };
        let e = elem.or(self.focus).unwrap_or(s.focus).min(s.output.data.len().saturating_sub(1));
        self.focus = Some(e);
        self.trail = vec![Hop::Made { stage: self.step, elem: e }];
        self.trace_scroll = 0.0;
        self.zoom = Zoom::Number;
        true
    }

    /// The API's way in: `step`, `zoom`, `trace`, `playing`, `speed`.
    pub fn act(&mut self, args: &Json) -> Json {
        if let Some(s) = args.get("step") {
            let to = s.as_str().map(str::to_string).or_else(|| s.as_i64().map(|v| v.to_string()));
            if to.is_some_and(|t| !self.go(&t)) {
                return obj! { "error" => "no such step", "steps" => Json::Array(self.stages.iter().map(|s| Json::from(s.id.as_str())).collect()) };
            }
        }
        if let Some(z) = args.get("zoom").and_then(Json::as_str) {
            self.set_zoom(z);
        }
        if let Some(e) = args.get("trace").and_then(Json::as_i64) {
            self.trace(Some(e.max(0) as usize));
        }
        if let Some(p) = args.get("playing").and_then(Json::as_bool) {
            self.playing = p;
        }
        if let Some(v) = args.get("speed").and_then(Json::as_f64) {
            self.speed = SPEEDS.iter().position(|s| (*s as f64 - v).abs() < 0.26).unwrap_or(1);
        }
        self.data()
    }

    /// Every card in words and numbers.
    pub fn data(&self) -> Json {
        let cards = self
            .stages
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let f = if i == self.step { self.focus.unwrap_or(s.focus) } else { s.focus };
                let c = s.calc.as_ref().and_then(|c| c(f, 4));
                let mut j = obj! {
                    "id" => s.id.as_str(), "group" => s.group.as_str(), "title" => s.title.as_str(), "formula" => s.formula.as_str(), "idea" => s.idea,
                    "shape" => Json::Array(s.output.whole.as_ref().unwrap_or(&s.output.shape).iter().map(|&v| Json::from(v)).collect()),
                    "values" => Json::Array(s.output.data.iter().take(8).map(|&v| Json::from(v as f64)).collect()),
                };
                if let Some(c) = c {
                    j.insert("element", f);
                    j.insert("result", c.result);
                    j.insert("from_terms", c.ex.eval());
                }
                if let Some(n) = &s.note {
                    j.insert("note", n.as_str());
                }
                if let Some(e) = s.off_by {
                    j.insert("engine_difference", e as f64);
                }
                j
            })
            .collect();
        obj! { "step" => self.step + 1, "steps" => self.stages.len(), "playing" => self.playing, "zoom" => format!("{:?}", self.zoom).to_lowercase(), "cards" => Json::Array(cards) }
    }

    /// For the assistant: the card on stage.
    pub fn context(&self) -> String {
        let Some(s) = self.stages.get(self.step) else { return String::new() };
        let f = self.focus.unwrap_or(s.focus);
        let mut out = format!("Equations style, card {} of {}: {} ({}). {} Formula: {}. ", self.step + 1, self.stages.len(), s.title, s.group, s.plain, s.formula);
        if let Some(c) = s.calc.as_ref().and_then(|c| c(f, 5)) {
            let parts: Vec<String> = c.ex.parts().iter().map(|p| num(p.value)).collect();
            out.push_str(&format!("Result {} of {}: {} from the terms {}. ", f, s.output.data.len(), num(c.result), parts.join(", ")));
        }
        out
    }

    pub fn moving(&self) -> bool {
        if self.stages.is_empty() || self.frozen {
            return false;
        }
        let near = if self.zoom == Zoom::Pipeline { 0.0 } else { 1.0 };
        self.playing || self.p < 1.0 || self.pulse > 0.0 || (self.near - near).abs() > 0.002 || (self.slide - self.step as f32).abs() > 0.002
    }

    fn tick(&mut self, ui: &mut Ui) {
        let dt = ui.dt().clamp(0.0, 0.1);
        let last = self.stages.len().saturating_sub(1);
        let still = ui.state.reduced_motion;
        if self.frozen {
            self.pulse = 0.0;
            self.slide = self.step as f32;
            return;
        }
        if self.playing || self.p < 1.0 {
            self.p += dt * SPEEDS[self.speed] / CARD;
            if still {
                // No flight: the finished card, held as long as a moving one.
                self.p = self.p.max(if self.playing { 0.0 } else { 1.0 });
            }
            if self.p >= 1.0 {
                if self.playing && self.zoom != Zoom::Number {
                    let next = if self.step >= last { 0 } else { self.step + 1 };
                    if next == 0 {
                        self.slide = 0.0;
                    }
                    self.jump(next, 0.0);
                } else {
                    self.p = 1.0;
                }
            }
        }
        self.pulse = (self.pulse - dt * 2.5).max(0.0);
        let k = if still { 1.0 } else { 1.0 - (-dt * 9.0).exp() };
        let near = if self.zoom == Zoom::Pipeline { 0.0 } else { 1.0 };
        self.near += (near - self.near) * k;
        self.slide += (self.step as f32 - self.slide) * k;
        if (self.near - near).abs() < 0.002 {
            self.near = near;
        }
        if (self.slide - self.step as f32).abs() < 0.002 {
            self.slide = self.step as f32;
        }
        if self.moving() {
            ui.state.animating = true;
        }
    }

    fn cook(&mut self, ui: &mut Ui, stage: usize, elem: usize, width: f32) -> usize {
        let key = (self.rev, stage, elem, width as usize);
        if let Some(i) = self.cooked.iter().position(|c| c.key == key) {
            return i;
        }
        let s = &self.stages[stage];
        let rows = s.inputs.iter().map(|v| v.row(elem)).collect();
        let (mut calc, mut sub) = (None, Node::Seq(Vec::new()));
        for k in (2..=8).rev() {
            calc = s.calc.as_ref().and_then(|c| c(elem, k));
            let Some(c) = &calc else { break };
            sub = math_tex::parse(&format!("{} = {}", c.ex.tex(true), format_args!("\\sym{{out}}{{\\text{{{}}}}}", num(c.result))));
            if math_tex::measure(ui, &sub, 17.0).w <= width {
                break;
            }
        }
        let sym = math_tex::parse(&s.formula);
        if self.cooked.len() > 12 {
            self.cooked.clear();
        }
        self.cooked.push(Cooked { key, rows, calc, sym, sub });
        self.cooked.len() - 1
    }

    /// The whole component in `r`: knobs and camera above, cards, transport below.
    pub fn draw(&mut self, ui: &mut Ui, r: Rect, o: &Opts) -> Vec<Event> {
        let mut events = Vec::new();
        let t = ui.theme.clone();
        // Mathematics reads left to right in every language.
        let rtl = ui.state.rtl;
        ui.state.rtl = false;
        self.tick(ui);
        let (top, rest) = r.take_top(34.0);
        let (bar, mid) = rest.take_bottom(38.0);
        self.toolbar(ui, top, o, &mut events);
        if self.stages.is_empty() {
            ui.state.rtl = rtl;
            return events;
        }
        let mid = mid.pad(0.0, 6.0, 0.0, 4.0);
        ui.canvas.push_clip(mid);
        let trace_w = if self.zoom == Zoom::Number { (mid.w * 0.42).clamp(230.0, 430.0).min(mid.w) } else { 0.0 };
        let stage = if mid.w - trace_w < 300.0 && trace_w > 0.0 { Rect::new(mid.x, mid.y, 0.0, mid.h) } else { Rect::new(mid.x, mid.y, mid.w - trace_w - if trace_w > 0.0 { 10.0 } else { 0.0 }, mid.h) };
        if stage.w > 0.0 {
            self.cards(ui, stage, o);
        }
        if trace_w > 0.0 {
            let tr = if stage.w > 0.0 { Rect::new(mid.right() - trace_w, mid.y, trace_w, mid.h) } else { mid };
            self.trace_panel(ui, tr, o);
        }
        ui.canvas.pop_clip();
        // The rail: one segment per card.
        let speeds: Vec<String> = SPEEDS.iter().map(|s| if *s == 0.5 { "½×".into() } else { format!("{s:.0}×") }).collect();
        let stages = self.stages.clone();
        let tip = move |i: usize| stages.get(i).map(|s| format!("{} · {}", s.group, s.title)).unwrap_or_default();
        let step = self.step;
        let groups: Vec<bool> = self.stages.iter().scan((String::new(), false), |st, s| {
            if st.0 != s.group {
                *st = (s.group.clone(), !st.1);
            }
            Some(st.1)
        }).collect();
        let ticks = |i: usize| if i == step { t.series_strong } else if groups.get(i) == Some(&true) { t.palette[0].with_alpha(if i < step { 0.75 } else { 0.35 }) } else { t.palette[2].with_alpha(if i < step { 0.75 } else { 0.35 }) };
        let (evs, _) = playback::transport(ui, bar, id2("eqflow-rail", 0), &playback::Transport {
            playing: self.playing,
            position: self.step as f32 + self.p.min(0.999),
            len: self.stages.len(),
            speeds: &speeds,
            speed: self.speed,
            start: true,
            ticks: Some(&ticks),
            segments: None,
            tip: Some(&tip),
            count: format!("{} / {}", self.step + 1, self.stages.len()),
            extra_w: 0.0,
            ink: t.ink,
            accent: t.series,
        });
        for e in evs {
            self.frozen = false;
            match e {
                playback::Event::Start => {
                    self.jump(0, 0.0);
                    self.slide = 0.0;
                }
                playback::Event::Back => {
                    self.playing = false;
                    self.jump(self.step.saturating_sub(1), 0.0);
                }
                playback::Event::Next => {
                    self.playing = false;
                    self.jump((self.step + 1).min(self.stages.len() - 1), 0.0);
                }
                playback::Event::Toggle => {
                    self.playing = !self.playing;
                    if self.playing && self.zoom == Zoom::Number {
                        self.zoom = Zoom::Step;
                    }
                }
                playback::Event::Speed(k) => self.speed = k.min(3),
                playback::Event::Seek(x) => {
                    self.playing = false;
                    self.frozen = true;
                    let i = (x.floor() as usize).min(self.stages.len() - 1);
                    self.jump(i, (x - i as f32).clamp(0.0, 1.0));
                }
            }
            ui.state.animating = true;
        }
        ui.state.rtl = rtl;
        events
    }

    fn toolbar(&mut self, ui: &mut Ui, r: Rect, o: &Opts, events: &mut Vec<Event>) {
        let t = ui.theme.clone();
        let mut x = r.x;
        let zooms: Vec<String> = ZOOMS.iter().map(|z| tr(z)).collect();
        let zw: f32 = zooms.iter().map(|z| ui.text_width(z, 12.5, Font::Medium) + 22.0).sum::<f32>() + 4.0;
        let zw = zw.min(r.w * 0.5);
        modeldive_ui::audit::bind(o.action);
        if let Some(k) = super::segmented(ui, Rect::new(x, r.y + 3.0, zw, 28.0), &ZOOMS, self.zoom as usize) {
            self.set_zoom(["pipeline", "step", "number"][k]);
            if k == 2 {
                self.playing = false;
            }
            ui.state.animating = true;
        }
        x += zw + 12.0;
        for (i, k) in o.knobs.iter().enumerate() {
            let nw = ui.text_width(&k.name, 12.0, Font::Regular) + 6.0;
            let ow = k.options.iter().take(400).map(|s| s.chars().count()).max().unwrap_or(2) as f32 * 7.5 + 34.0;
            let ow = ow.clamp(56.0, 190.0);
            // Narrow: the list keeps its place, its name moves to the tip.
            let named = x + nw + ow <= r.right();
            if !named && x + ow > r.right() {
                break;
            }
            if named {
                ui.label(Rect::new(x, r.y, nw, r.h), &k.name, 12.0, Font::Regular, t.ink2);
                x += nw;
            }
            let b = Rect::new(x, r.y + 3.0, ow, 28.0);
            if let Some(v) = act::dropdown(ui, o.action, id2("eqflow-knob", i), b, &k.options, k.value) {
                events.push(Event::Knob(i, v));
            }
            if !named {
                ui.tooltip(b, k.name.clone());
            }
            x += ow + 10.0;
        }
        if !o.status.is_empty() && x + 60.0 < r.right() {
            ui.label(Rect::new(x, r.y, r.right() - x, r.h), &o.status, 12.0, Font::Regular, t.muted);
        }
    }

    /// Where card `i` stands: in the pipeline grid, and on the strip around the current card.
    fn place(&self, i: usize, r: Rect) -> (Rect, Rect) {
        let n = self.stages.len();
        let best = (1..=n)
            .map(|c| {
                let rows = n.div_ceil(c);
                let (w, h) = ((r.w - 10.0 * (c as f32 - 1.0)) / c as f32, (r.h - 12.0 * (rows as f32 - 1.0)) / rows as f32);
                (c, w.min(260.0), h.min(130.0))
            })
            .max_by(|a, b| (a.1 / 1.9).min(a.2).total_cmp(&(b.1 / 1.9).min(b.2)))
            .unwrap();
        let (cols, w, h) = best;
        let rows = n.div_ceil(cols);
        let (ox, oy) = ((r.w - cols as f32 * (w + 10.0) + 10.0) / 2.0, (r.h - rows as f32 * (h + 12.0) + 12.0) / 2.0);
        let grid = Rect::new(r.x + ox + (i % cols) as f32 * (w + 10.0), r.y + oy + (i / cols) as f32 * (h + 12.0), w, h);
        // The strip.
        let side = if r.w >= 900.0 { 112.0 } else if r.w >= 700.0 { 74.0 } else { 0.0 };
        let gap = if side > 0.0 { 26.0 } else { 0.0 };
        let main = Rect::new(r.x + side + gap, r.y, r.w - 2.0 * (side + gap), r.h);
        let sh = (r.h * 0.5).min(190.0);
        let prev = Rect::new(r.x, r.y + (r.h - sh) / 2.0, side, sh);
        let next = Rect::new(r.right() - side, prev.y, side, sh);
        let d = i as f32 - self.slide;
        let mix = |a: Rect, b: Rect, k: f32| Rect::new(a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k, a.w + (b.w - a.w) * k, a.h + (b.h - a.h) * k);
        let off = |a: Rect, s: f32| Rect::new(a.x + s * (side + r.w * 0.2), a.y, a.w, a.h);
        let strip = if d.abs() <= 1.0 {
            mix(main, if d < 0.0 { prev } else { next }, d.abs())
        } else if d.abs() <= 2.0 {
            let s = d.signum();
            mix(if s < 0.0 { prev } else { next }, off(if s < 0.0 { prev } else { next }, s), d.abs() - 1.0)
        } else {
            off(if d < 0.0 { prev } else { next }, d.signum())
        };
        (grid, strip)
    }

    /// The card on stage, large, as it is at this moment: for a second renderer (the headset).
    /// The window's own flow and camera stay as they were.
    pub fn draw_still(&mut self, ui: &mut Ui, r: Rect, view: &str, at: Option<f32>) {
        if let Some(p) = at {
            // The one who asks keeps the time: the window's own play would turn the card.
            self.p = p.clamp(0.0, 1.0);
            self.playing = false;
            self.pulse = 0.0;
        }
        let (near, slide, zoom) = (self.near, self.slide, self.zoom);
        (self.near, self.slide, self.zoom) = (1.0, self.step as f32, Zoom::Step);
        self.cards(ui, r, &Opts { view, knobs: Vec::new(), status: String::new(), live: false, action: "" });
        (self.near, self.slide, self.zoom) = (near, slide, zoom);
    }
    pub fn at(&self) -> usize {
        self.step.min(self.stages.len().saturating_sub(1))
    }

    fn cards(&mut self, ui: &mut Ui, r: Rect, o: &Opts) {
        let t = ui.theme.clone();
        let near = ease(Ease::InOutCubic, self.near);
        let n = self.stages.len();
        let mut rects = Vec::with_capacity(n);
        for i in 0..n {
            let (g, s) = self.place(i, r);
            rects.push(Rect::new(g.x + (s.x - g.x) * near, g.y + (s.y - g.y) * near, g.w + (s.w - g.w) * near, g.h + (s.h - g.h) * near));
        }
        // Wires, with the values travelling along the one being crossed.
        for i in 1..n {
            let (a, b) = (rects[i - 1], rects[i]);
            if a.right() < r.x - 40.0 || b.x > r.right() + 40.0 || a.w < 1.0 || b.w < 1.0 {
                continue;
            }
            let same_row = b.x >= a.right() - 1.0;
            let pts = if same_row { vec![(a.right(), a.y + a.h / 2.0), (b.x, b.y + b.h / 2.0)] } else { vec![(a.x + a.w / 2.0, a.bottom()), (a.x + a.w / 2.0, a.bottom() + 6.0), (b.x + b.w / 2.0, b.y - 6.0), (b.x + b.w / 2.0, b.y)] };
            let lit = i <= self.step;
            ui.canvas.polyline(&pts, if lit { 2.0 } else { 1.2 }, if lit { t.series.with_alpha(0.8) } else { t.axis });
            if i == self.step + 1 && self.p > 0.86 && self.p < 1.0 {
                let path = modeldive_ui::motion::Path::new(pts);
                let q = (self.p - 0.86) / 0.14;
                for j in 0..4 {
                    let k = q - j as f32 * 0.12;
                    if k > 0.0 {
                        let (x, y) = path.at(k.min(1.0));
                        ui.canvas.fill_circle(x, y, 3.5 - j as f32 * 0.5, t.series_strong.with_alpha(1.0 - j as f32 * 0.2));
                    }
                }
            }
        }
        let mut clicked = None;
        for (i, rect) in rects.iter().enumerate() {
            let c = *rect;
            if c.right() < r.x || c.x > r.right() || c.w < 8.0 || i == self.step {
                continue;
            }
            // The card being left or entered shows its small face until the camera is close.
            self.small(ui, c, i);
            if ui.clicked(c) {
                clicked = Some(i);
            }
        }
        let c = rects[self.step];
        let full = near > 0.55 && (self.slide - self.step as f32).abs() < 0.45;
        if full {
            // Laid out at its resting size and shown through the moving frame, so text does not reflow.
            let (_, rest) = {
                let slide = std::mem::replace(&mut self.slide, self.step as f32);
                let p = self.place(self.step, r);
                self.slide = slide;
                p
            };
            self.card(ui, rest, c, o);
        } else {
            self.small(ui, c, self.step);
            if ui.clicked(c) {
                clicked = Some(self.step);
            }
        }
        if let Some(i) = clicked {
            self.frozen = false;
            self.jump(i, 0.0);
            self.zoom = Zoom::Step;
            ui.state.animating = true;
        }
    }

    /// A card from afar: what it does and the shape of its result.
    fn small(&mut self, ui: &mut Ui, r: Rect, i: usize) {
        let t = ui.theme.clone();
        let stages = self.stages.clone();
        let s = &stages[i];
        let on = i == self.step;
        let hover = ui.hover(r);
        ui.canvas.fill_round_rect(r, 9.0, t.surface);
        ui.canvas.stroke_round_rect(r, 9.0, if on { 2.0 } else { 1.0 }, if on { t.series } else if hover { t.series.with_alpha(0.6) } else { t.axis });
        if hover {
            ui.set_cursor(Cursor::Hand);
            ui.tooltip(r, format!("{} · {}: {}", s.group, s.title, s.plain));
        }
        ui.a11y_control(modeldive_ui::a11y::Role::StaticText, r, &format!("{}. {}", i + 1, s.title), on);
        ui.canvas.push_clip(r.inset(1.0));
        let p = r.pad(8.0, 6.0, 8.0, 6.0);
        let mut y = p.y;
        if p.h > 64.0 {
            ui.label(Rect::new(p.x, y, p.w, 12.0), &s.group, 9.5, Font::Regular, t.muted);
            y += 14.0;
        }
        let size = if p.w > 130.0 { 12.0 } else { 11.0 };
        let room = (p.bottom() - y - if p.h > 46.0 { 24.0 } else { 0.0 }).max(size * 1.5);
        let lines = ((room / (size * 1.5)) as usize).clamp(1, 3);
        let title = format!("{}. {}", i + 1, s.title);
        ui.canvas.push_clip(Rect::new(p.x, y - 1.0, p.w, lines as f32 * size * 1.5 + 2.0));
        let h = ui.paragraph(Rect::new(p.x, y, p.w, room), &title, size, Font::Medium, t.ink).min(lines as f32 * size * 1.5);
        ui.canvas.pop_clip();
        y += h + 3.0;
        // The result as bars.
        let left = p.bottom() - y;
        if left > 14.0 && !s.output.data.is_empty() {
            let f = s.focus.min(s.output.data.len() - 1);
            let val = num(s.output.data[f] as f64);
            let vw = ui.text_width(&val, 11.0, Font::Mono);
            let bars = Rect::new(p.x, y, (p.w - vw - 6.0).max(0.0), left);
            pics::mini(ui, bars, &s.output.data, t.series);
            ui.label_right(Rect::new(p.right() - vw - 1.0, p.bottom() - 15.0, vw + 1.0, 14.0), &val, 11.0, Font::Mono, t.ink2);
        }
        ui.canvas.pop_clip();
    }

    /// The card on stage. `r` is where it rests, `seen` its frame now.
    fn card(&mut self, ui: &mut Ui, r: Rect, seen: Rect, o: &Opts) {
        let t = ui.theme.clone();
        let stages = self.stages.clone();
        let s = &stages[self.step];
        let r = Rect::new(seen.x + (seen.w - r.w) / 2.0, seen.y + (seen.h - r.h) / 2.0, r.w, r.h);
        ui.canvas.fill_round_rect(seen, 12.0, t.surface);
        ui.canvas.stroke_round_rect(seen, 12.0, 1.0, t.axis);
        ui.canvas.push_clip(seen.inset(1.0));
        let focus = self.focus.unwrap_or(s.focus).min(s.output.data.len().saturating_sub(1));
        let body = r.pad(18.0, 12.0, 18.0, 10.0);
        // Header: always in view.
        let why = tr("Why does this work?");
        let ww = ui.button_width(&why);
        let badge = format!("{}", self.step + 1);
        let bw = (ui.text_width(&badge, 13.0, Font::Medium) + 14.0).max(26.0);
        ui.canvas.fill_round_rect(Rect::new(body.x, body.y + 4.0, bw, 26.0), 13.0, t.series.with_alpha(0.16));
        ui.label_center(Rect::new(body.x, body.y + 4.0, bw, 26.0), &badge, 13.0, Font::Medium, t.series_strong);
        let wide = body.w > ww + 260.0;
        let tx = body.x + bw + 10.0;
        let tw = body.right() - tx - if wide { ww + 12.0 } else { 0.0 };
        ui.label(Rect::new(tx, body.y - 1.0, tw, 14.0), &s.group, 10.5, Font::Regular, t.muted);
        ui.label(Rect::new(tx, body.y + 13.0, tw, 22.0), &s.title, 16.0, Font::Medium, t.ink);
        let mut head = 42.0;
        let wr = if wide {
            Rect::new(body.right() - ww, body.y + 3.0, ww, 28.0)
        } else {
            head += 32.0;
            Rect::new(body.x, body.y + 40.0, ww.min(body.w), 28.0)
        };
        if act::button(ui, o.action, wr, &why, ButtonKind::Normal) {
            let c = s.calc.as_ref().and_then(|c| c(focus, 6));
            let mut values: Vec<(String, f32)> = Vec::new();
            if let Some(c) = &c {
                c.ex.walk(&mut |e| {
                    if let Ex::Var { tex, v, .. } = e {
                        if values.len() < 16 && !values.iter().any(|x| x.0 == *tex) {
                            values.push((tex.clone(), *v as f32));
                        }
                    }
                });
                values.push((s.output.tex.clone(), c.result as f32));
            }
            self.playing = false;
            foundations::request(s.idea, Evidence { view: o.view.into(), what: format!("{} · {}", s.group, s.title), formula: Some(s.formula.clone()), values });
        }
        let area = Rect::new(body.x, body.y + head, body.w, body.h - head);
        ui.canvas.push_clip(area.intersect(&seen));
        let two = area.w >= 720.0 && area.h < 470.0;
        let cw = if two { (area.w - 28.0) * 0.5 } else { area.w };
        let wheel = if ui.hover(area) && ui.input.scroll.1 != 0.0 { ui.input.scroll.1 } else { 0.0 };
        let mut tiles: Vec<((usize, usize), Rect)> = Vec::new();
        let mut hits: Vec<Hit> = Vec::new();
        let mut open: Option<Hop> = None;
        let k = self.cook(ui, self.step, focus, cw - 4.0);
        let (p, pulse) = (self.p, self.pulse);
        let phase = |a: f32, b: f32| ((p - a) / (b - a)).clamp(0.0, 1.0);
        let base = area.y - self.scroll;
        let mut y = base;
        let (lang_rtl, c) = (crate::lang::rtl(), &self.cooked[k]);
        // The words read in the language's direction.
        let words = |ui: &mut Ui, r: Rect, s: &str, size: f32, col: Color| {
            ui.state.rtl = lang_rtl;
            let h = ui.paragraph(r, s, size, Font::Regular, col);
            ui.state.rtl = false;
            h
        };
        y += words(ui, Rect::new(area.x, y, cw, 80.0), &s.plain, 13.0, t.ink2) + 14.0;
        // The formula.
        let n_in = s.inputs.len();
        let color = |id: &str| -> Color {
            match id.split(':').next().and_then(|v| v.parse::<usize>().ok()) {
                Some(k) => hue(&t, k),
                None if id == "out" => t.good,
                None => t.muted,
            }
        };
        let st = Style { var: t.ink, ink: t.ink2, num: t.ink, op: t.ink2, sym: Box::new(color), hot: None, glow: t.series.with_alpha(0.15) };
        let mut none = Vec::new();
        let b = math_tex::formula(ui, &c.sym, Rect::new(area.x + 2.0, y, cw - 4.0, 60.0), 20.0, &st, phase(0.0, 0.1) * 1.5, &mut none);
        y += b.a + b.d + 12.0;
        // What goes in.
        let uses = c.calc.as_ref().map(|c| c.ex.uses()).unwrap_or_default();
        let side_by_side = cw >= 560.0 && n_in > 1;
        let iw = if side_by_side { (cw - 16.0) / 2.0 } else { cw };
        let mut line_h: f32 = 0.0;
        for (k, v) in s.inputs.iter().enumerate() {
            let col = if side_by_side { k % 2 } else { 0 };
            if col == 0 && k > 0 {
                y += line_h;
                line_h = 0.0;
            }
            let used: Vec<usize> = uses.iter().filter(|u| u.0 == k).map(|u| u.1).collect();
            let cell = Rect::new(area.x + col as f32 * (iw + 16.0), y, iw, 90.0);
            let h = pics::vals(ui, cell, v, &c.rows[k], &used, hue(&t, k), if v.pick.is_none() { pulse } else { 0.0 }, &mut |e, rect| tiles.push(((k, e), rect)));
            line_h = line_h.max(h + 8.0);
        }
        y += line_h;
        let left_end = y;
        // Second column (short, wide stages): numbers and picture beside the words.
        let (x2, mut y) = if two { (area.x + cw + 28.0, base) } else { (area.x, y) };
        // The formula with the numbers in it: each appears when its value lands.
        let landing = |id: &str| -> f32 {
            let i = uses.iter().position(|u| format!("{}:{}", u.0, u.1) == id).unwrap_or(uses.len());
            let s = 0.08 + 0.24 * i as f32 / uses.len().max(1) as f32;
            ((p - s) / 0.12).clamp(0.0, 1.0)
        };
        if let Some(calc) = &c.calc {
            let st = Style {
                sym: Box::new(|id: &str| {
                    let c = color(id);
                    if id == "out" {
                        fade(c, phase(0.78, 0.84))
                    } else {
                        fade(c, if landing(id) >= 1.0 || id == "rest" && p > 0.36 { 1.0 } else { 0.0 })
                    }
                }),
                var: t.ink, ink: t.ink2, num: t.ink, op: t.ink2, hot: None, glow: t.series.with_alpha(0.15),
            };
            let b = math_tex::formula(ui, &c.sub, Rect::new(x2 + 2.0, y, cw - 4.0, 60.0), 17.0, &st, 1.0, &mut hits);
            y += b.a + b.d + 8.0;
            let mut left = 0;
            let mut worth = 0.0;
            calc.ex.walk(&mut |e| {
                if let Ex::Rest(k, v) = e {
                    (left, worth) = (*k, *v);
                }
            });
            if left > 0 {
                y += words(ui, Rect::new(x2, y, cw, 40.0), &trf("[…] stands for the other {} terms; together they are {}.", &[&left, &num(worth)]), 11.0, t.muted) + 4.0;
            }
        }
        if let Some(note) = &s.note {
            y += words(ui, Rect::new(x2, y, cw, 80.0), note, 12.0, t.warning) + 6.0;
        }
        // What comes out.
        let out_h = pics::height(ui, &s.output, cw) + if s.off_by.is_some() { 16.0 } else { 0.0 };
        let pic_h = (area.bottom() - y - out_h - 14.0).clamp(84.0, 190.0);
        let pic = Rect::new(x2, y, cw, pic_h);
        pics::operation(ui, pic, s, c.calc.as_ref(), focus, phase(0.36, 0.78));
        y += pic_h + 8.0;
        let shown = phase(0.76, 0.86);
        if !s.output.data.is_empty() {
            let mut outs = Vec::new();
            y += pics::vals(ui, Rect::new(x2, y, cw, 90.0), &s.output, &s.output.data, &[focus], t.good, pulse.max(if shown < 1.0 { shown } else { 0.0 }), &mut |e, rect| outs.push((e, rect)));
            for (e, rect) in outs {
                if ui.hover(rect) {
                    ui.set_cursor(Cursor::Hand);
                    ui.tooltip(rect, trf("{} · click to see where it comes from", &[&s.output.data[e]]));
                }
                if ui.clicked(rect) {
                    open = Some(Hop::Made { stage: self.step, elem: e });
                }
            }
        }
        if let Some(e) = s.off_by {
            let line = if e == 0.0 { tr("The same as the engine's own record.") } else { trf("Largest difference from the engine's own record: {}", &[&num(e as f64)]) };
            ui.label(Rect::new(x2, y, cw, 14.0), &line, 10.5, Font::Regular, t.muted);
            y += 16.0;
        }
        let content = y.max(left_end) - base;
        for (at, rect) in &tiles {
            if ui.hover(*rect) {
                ui.set_cursor(Cursor::Hand);
                let v = &s.inputs[at.0];
                ui.tooltip(*rect, format!("{} [{}] = {}", v.label, at.1, c.rows[at.0].get(at.1).copied().unwrap_or(f32::NAN)));
            }
            if ui.clicked(*rect) {
                open = Some(self.source(self.step, focus, at.0, at.1));
            }
        }
        // Numbers in flight, over everything.
        if p < 0.45 && !ui.state.reduced_motion {
            for h in &hits {
                let k = landing(&h.id);
                if k <= 0.0 || k >= 1.0 {
                    continue;
                }
                let Some(((i, e), from)) = tiles.iter().find(|x| format!("{}:{}", x.0 .0, x.0 .1) == h.id) else { continue };
                let q = ease(Ease::InOutCubic, k);
                let (ax, ay) = (from.x + from.w / 2.0, from.y + from.h / 2.0);
                let (bx, by) = (h.rect.x + h.rect.w / 2.0, h.rect.y + h.rect.h / 2.0);
                let lift = (q * std::f32::consts::PI).sin() * 16.0;
                let (cx, cy) = (ax + (bx - ax) * q, ay + (by - ay) * q - lift);
                let text = num(c.rows[*i].get(*e).copied().unwrap_or(0.0) as f64);
                let w = ui.text_width(&text, 12.0, Font::Mono) + 12.0;
                let pill = Rect::new(cx - w / 2.0, cy - 10.0, w, 20.0);
                ui.canvas.line(ax, ay, cx, cy, 1.5, hue(&t, *i).with_alpha(0.35 * (1.0 - q)));
                ui.canvas.fill_round_rect(pill, 10.0, hue(&t, *i));
                ui.label_center(pill, &text, 12.0, Font::Mono, t.on_accent);
            }
        }
        ui.canvas.pop_clip();
        // More below: scroll, and say so with a fade line.
        let over = (content - area.h).max(0.0);
        if over > 1.0 {
            self.scroll = (self.scroll - wheel).clamp(0.0, over);
            let track = Rect::new(r.right() - 7.0, area.y, 3.0, area.h);
            let th = (area.h / content * area.h).max(24.0);
            ui.canvas.fill_round_rect(Rect::new(track.x, track.y + (area.h - th) * self.scroll / over, 3.0, th), 1.5, t.muted.with_alpha(0.6));
        } else {
            self.scroll = 0.0;
        }
        ui.canvas.pop_clip();
        if let Some(h) = open {
            if let Hop::Made { stage, elem } = h {
                if stage == self.step {
                    self.focus = Some(elem);
                }
            }
            self.playing = false;
            self.trail = vec![h];
            self.trace_scroll = 0.0;
            self.zoom = Zoom::Number;
            ui.state.animating = true;
        }
    }

    /// Where an input's element was made: the stage before, or read from the model or the data.
    fn source(&self, stage: usize, out: usize, input: usize, elem: usize) -> Hop {
        let v = &self.stages[stage].inputs[input];
        let to = v.link.as_ref().map_or(v.off + elem, |l| l(out, elem));
        let made = v.from.as_ref().and_then(|id| self.stages.iter().position(|s| s.id == *id)).filter(|&i| to < self.stages[i].output.data.len());
        match made {
            Some(i) => Hop::Made { stage: i, elem: to },
            None => Hop::Read { stage, out, input, elem },
        }
    }

    /// "Where did this number come from": the terms of one value, and the way back through them.
    fn trace_panel(&mut self, ui: &mut Ui, r: Rect, _o: &Opts) {
        let t = ui.theme.clone();
        if self.trail.is_empty() {
            self.trace(None);
        }
        self.trail.retain(|h| match h {
            Hop::Made { stage, .. } | Hop::Read { stage, .. } => *stage < self.stages.len(),
        });
        let Some(&hop) = self.trail.last() else { return };
        ui.canvas.fill_round_rect(r, 12.0, t.surface);
        ui.canvas.stroke_round_rect(r, 12.0, 1.0, t.axis);
        let b = r.pad(14.0, 10.0, 14.0, 10.0);
        ui.canvas.push_clip(b);
        // The trail back.
        let mut x = b.x;
        let mut back = None;
        let from = self.trail.len().saturating_sub(4);
        for (i, h) in self.trail.iter().enumerate().skip(from) {
            let (text, last) = (num(self.value(*h)), i + 1 == self.trail.len());
            let w = ui.text_width(&text, 11.0, Font::Mono) + 14.0;
            if x + w > b.right() {
                break;
            }
            let c = Rect::new(x, b.y, w, 20.0);
            ui.canvas.fill_round_rect(c, 10.0, if last { t.series.with_alpha(0.2) } else { t.wash });
            ui.label_center(c, &text, 11.0, Font::Mono, if last { t.series_strong } else { t.ink2 });
            if !last {
                ui.label(Rect::new(x + w + 2.0, b.y, 12.0, 20.0), "←", 11.0, Font::Regular, t.muted);
                if ui.hover(c) {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(c) {
                    back = Some(i + 1);
                }
            }
            x += w + 16.0;
        }
        let mut y = b.y + 30.0;
        let mut go = None;
        match hop {
            Hop::Read { stage, input, elem, .. } => {
                let s = &self.stages[stage];
                let v = &s.inputs[input];
                ui.label(Rect::new(b.x, y, b.w, 30.0), &num(self.value(hop)), 24.0, Font::Medium, hue(&t, input));
                y += 36.0;
                let name = v.names.get(elem).map(|n| format!(" ({n})")).unwrap_or_default();
                ui.paragraph(Rect::new(b.x, y, b.w, 200.0), &trf("This number is read, not worked out here. It is element {} of {}{}.", &[&elem, &v.label, &name]), 13.0, Font::Regular, t.ink2);
            }
            Hop::Made { stage, elem } => {
                let stages = self.stages.clone();
                let s = &stages[stage];
                ui.label(Rect::new(b.x, y, b.w, 30.0), &num(self.value(hop)), 24.0, Font::Medium, t.good);
                y += 34.0;
                let name = s.output.names.get(elem).cloned().unwrap_or_else(|| elem.to_string());
                y += ui.paragraph(Rect::new(b.x, y, b.w, 40.0), &format!("{} · {} · {} [{}]", s.group, s.title, s.output.label, name), 12.0, Font::Regular, t.muted) + 8.0;
                let k = self.cook(ui, stage, elem, 100000.0);
                let c = &self.cooked[k];
                let st = Style { var: t.ink, ink: t.ink2, num: t.ink, op: t.ink2, sym: Box::new(|_: &str| t.ink), hot: None, glow: t.wash };
                let f = math_tex::formula(ui, &c.sym, Rect::new(b.x, y, b.w, 40.0), 15.0, &st, 1.0, &mut Vec::new());
                y += f.a + f.d + 10.0;
                match &c.calc {
                    None => {
                        ui.paragraph(Rect::new(b.x, y, b.w, 60.0), &s.note.clone().unwrap_or_else(|| tr("The run does not hold the working behind this value.")), 12.5, Font::Regular, t.ink2);
                    }
                    Some(calc) => {
                        let parts = calc.ex.parts();
                        ui.label(Rect::new(b.x, y, b.w, 16.0), &tr("It is made of"), 12.0, Font::Medium, t.ink);
                        y += 22.0;
                        let big = parts.iter().fold(1e-12f64, |a, p| a.max(p.value.abs()));
                        let list = Rect::new(b.x, y, b.w, b.bottom() - y);
                        ui.canvas.push_clip(list);
                        let over = (parts.len() as f32 * 40.0 - list.h).max(0.0);
                        if ui.hover(list) && ui.input.scroll.1 != 0.0 {
                            self.trace_scroll -= ui.input.scroll.1;
                        }
                        self.trace_scroll = self.trace_scroll.clamp(0.0, over);
                        y -= self.trace_scroll;
                        for p in &parts {
                            let row = Rect::new(b.x, y, b.w, 36.0);
                            y += 40.0;
                            if row.bottom() < list.y || row.y > list.bottom() {
                                continue;
                            }
                            // The factor worth following: one made by an earlier card, else any.
                            let next = p.at.iter().map(|a| self.source(stage, elem, a.0, a.1)).max_by_key(|h| matches!(h, Hop::Made { .. }));
                            let hover = next.is_some() && ui.hover(row);
                            ui.canvas.fill_round_rect(row, 7.0, if hover { t.selection } else { t.wash });
                            let val = num(p.value);
                            let vw = ui.text_width(&val, 12.0, Font::Mono) + 4.0;
                            let left = Rect::new(row.x + 8.0, row.y + 4.0, row.w - vw - 24.0, 18.0);
                            ui.canvas.push_clip(left);
                            match p.rest {
                                Some(n) => ui.label(left, &trf("the other {} terms", &[&n]), 11.5, Font::Regular, t.muted),
                                None => {
                                    math_tex::formula(ui, &math_tex::parse(&p.tex), Rect::new(left.x, left.y + 2.0, left.w, 16.0), 12.0, &st, 1.0, &mut Vec::new());
                                }
                            }
                            ui.canvas.pop_clip();
                            ui.label_right(Rect::new(row.right() - vw - 8.0, row.y + 4.0, vw, 18.0), &val, 12.0, Font::Mono, t.ink);
                            let bw = (row.w - 16.0) * (p.value.abs() / big) as f32;
                            ui.canvas.fill_round_rect(Rect::new(row.x + 8.0, row.bottom() - 8.0, bw.max(2.0), 3.5), 1.7, if p.value < 0.0 { t.diverge[0] } else { t.diverge[1] });
                            if hover {
                                ui.set_cursor(Cursor::Hand);
                            }
                            if ui.clicked(row) {
                                go = next;
                            }
                        }
                        ui.canvas.pop_clip();
                    }
                }
            }
        }
        ui.canvas.pop_clip();
        if let Some(n) = back {
            self.trail.truncate(n);
        }
        if let Some(h) = go {
            self.trail.push(h);
            self.trace_scroll = 0.0;
        }
        if back.is_some() || go.is_some() {
            ui.state.animating = true;
        }
    }

    fn value(&self, h: Hop) -> f64 {
        match h {
            Hop::Made { stage, elem } => self.stages[stage].output.data.get(elem).copied().unwrap_or(f32::NAN) as f64,
            Hop::Read { stage, out, input, elem } => {
                let s = &self.stages[stage];
                s.inputs[input].row(out).get(elem).copied().unwrap_or(f32::NAN) as f64
            }
        }
    }
}

/// Tests and builders: every stage's shown result (and a few others) from its own terms.
pub fn audit(stages: &[Stage]) -> Result<usize, String> {
    let mut checked = 0;
    for s in stages {
        if !foundations::IDS.contains(&s.idea) {
            return Err(format!("{}: no lesson called {}", s.id, s.idea));
        }
        if s.calc.is_none() && s.note.is_none() && s.output.data.is_empty() {
            return Err(format!("{}: neither numbers nor a note", s.id));
        }
        let n = s.output.data.len();
        if s.calc.is_some() && n > 0 {
            for i in [s.focus.min(n - 1), 0, n / 2, n - 1] {
                let Some((a, b)) = s.check(i, 5) else {
                    if i == s.focus {
                        return Err(format!("{}: no working for its own result {i}", s.id));
                    }
                    continue;
                };
                let tol = 2e-3 * b.abs().max(1.0).max(s.inputs.iter().flat_map(|v| v.data.iter()).fold(0f64, |m, x| if x.is_finite() { m.max(x.abs() as f64) } else { m }) * 0.05);
                // Not a number is an answer too (a value outside the table, a missing entry), when both say so.
                if a.is_nan() != b.is_nan() || (a - b).abs() > tol && a != b {
                    return Err(format!("{} [{i}]: its terms give {a}, the run holds {b}", s.id));
                }
                checked += 1;
            }
        }
        // The formula must parse to something with a size.
        if s.formula.is_empty() {
            return Err(format!("{}: no formula", s.id));
        }
    }
    Ok(checked)
}
