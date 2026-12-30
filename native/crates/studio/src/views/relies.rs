//! What it relies on: one page for every model that is not a language model. The input is cut into
//! parts, parts are blanked, the model runs again, and the page says which parts carry the answer,
//! whether that explanation holds, how steady the answer is, and which layers it needs.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::rely::{Blank, Flip, Level, Loss, Measure, Picture, Shown, Spot, Test, Unit, Weights};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::depth_parts::{numbers, pct, say, short, warn};
use super::relies_draw::{self as draw, part_name, Pixels, Row};
use super::relies_input::{self as input, Ask, Field, Got, Ready};
use super::{error, header, ActionSpec, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::{act, open_in_menu, segmented_strip};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::workspace::{FileSync, PromptSync, Target, AUDIO, PICTURE};
use crate::Ctx;

const TABS: [&str; 4] = [mark("Which parts"), mark("Is it true?"), mark("How steady"), mark("Layers")];
const TAB_KEYS: [&str; 4] = ["parts", "true", "steady", "layers"];
const SHOWN: [&str; 3] = [mark("Fair share"), mark("Blanked alone"), mark("Kept alone")];
const SHOWN_KEYS: [&str; 3] = ["share", "alone", "only"];
const CARE: [&str; 3] = [mark("Quick"), mark("Normal"), mark("Careful")];
const CARE_KEYS: [&str; 3] = ["quick", "normal", "careful"];
/// Orders of the parts, the seconds they may take, and random orders to compare with.
const EFFORT: [(usize, f64, usize); 3] = [(8, 5.0, 4), (32, 20.0, 10), (160, 150.0, 30)];
const MEASURES: [&str; 3] = [mark("Its score"), mark("Its chance"), mark("Its lead over the next")];
const BLANKS: [&str; 9] = [mark("The mean"), mark("Zero"), mark("A blurred picture"), mark("A straight line"), mark("Random noise"), mark("The mask token"), mark("Padding"), mark("The unknown token"), mark("Nothing (cut out)")];
const BLANK_KEYS: [&str; 9] = ["mean", "zero", "blur", "line", "noise", "mask", "pad", "unknown", "remove"];
const WAYS: [(&str, &str); 8] = [("links", mark("Links")), ("nodes", mark("Nodes")), ("words", mark("Words")), ("tokens", mark("Tokens")), ("time", mark("Stretches of time")), ("columns", mark("Columns")), ("action", mark("The action")), ("value", mark("The value it sees"))];
const SHAKE: [&str; 2] = [mark("Blank more parts"), mark("Add noise")];
const MOST: [f32; 4] = [0.25, 0.5, 1.0, 2.0];
/// Rows of the list before "and more".
const LISTED: usize = 40;

/// What a measurement belongs to.
type Key = (usize, Measure, usize);

struct Checked {
    test: Test,
}

struct Steady {
    noise: bool,
    levels: Vec<Level>,
    flip: Option<Flip>,
    least: Option<(f32, Option<String>)>,
    /// What the answer becomes at the smallest change found.
    becomes: Option<String>,
}

struct Without {
    out: Vec<bool>,
    scores: Arc<Vec<f32>>,
    shown: Shown,
    drawn: Option<Picture>,
}

/// A run kept to compare the next ones with.
struct Pin {
    what: String,
    names: Vec<String>,
    share: Vec<f32>,
    full: f32,
    empty: f32,
}

pub struct Relies {
    ask: Ask,
    made: Option<Ask>,
    /// Run was pressed.
    pressed: bool,
    tab: usize,
    shown: usize,
    care: usize,
    noise: bool,
    most: usize,
    output: Option<usize>,
    measure: Option<Measure>,
    field: Field,
    prep: Option<Job<Ready>>,
    weights: Option<(Key, Job<Weights>)>,
    test: Option<(Key, Job<Checked>)>,
    steady: Option<((Key, bool, usize), Job<Steady>)>,
    layers: Option<(Key, Job<Vec<Loss>>)>,
    out: Vec<bool>,
    /// Parts to take out once the subject is there (names given by an action).
    wanted: Vec<String>,
    without: Option<Job<Without>>,
    pin: Option<Pin>,
    choosing: bool,
    files: FileSync,
    prompts: PromptSync,
    pixels: [Pixels; 3],
}

impl Default for Relies {
    fn default() -> Self {
        let mut v = Relies {
            ask: Ask { which: usize::MAX, ..Ask::default() },
            made: None,
            pressed: false,
            tab: 0,
            shown: 0,
            care: 1,
            noise: false,
            most: 2,
            output: None,
            measure: None,
            field: Field::None,
            prep: None,
            weights: None,
            test: None,
            steady: None,
            layers: None,
            out: Vec::new(),
            wanted: Vec::new(),
            without: None,
            pin: None,
            choosing: false,
            files: FileSync::default(),
            prompts: PromptSync::default(),
            pixels: Default::default(),
        };
        // For pictures of the page: MODELDIVE_RELIES="tab=1,which=3,noise=1,out=0+2,input=…".
        for (k, x) in std::env::var("MODELDIVE_RELIES").unwrap_or_default().split(',').filter_map(|p| p.split_once('=')) {
            let n = x.parse().unwrap_or(0usize);
            match k {
                "tab" => v.tab = n.min(3),
                "which" => v.ask.which = n,
                "shown" => v.shown = n.min(2),
                "care" => v.care = n.min(2),
                "noise" => v.noise = n == 1,
                "way" => v.ask.cut.way = n,
                "parts" => v.ask.cut.parts = n,
                "input" => v.ask.input = x.to_string(),
                "out" => v.wanted = x.split('+').map(String::from).collect(),
                _ => {}
            }
        }
        v
    }
}

fn done<T>(j: &Option<Job<T>>) -> Option<&T> {
    j.as_ref()?.result.as_ref()?.as_ref().ok()
}

fn kept<K, T>(j: &Option<(K, Job<T>)>) -> Option<&T> {
    j.as_ref()?.1.result.as_ref()?.as_ref().ok()
}

/// A measured value: a chance as a percentage, anything else with the figures it needs.
fn fmt(v: f32, m: Measure) -> String {
    if m == Measure::Chance {
        return pct(f64::from(v));
    }
    let s = if v.abs() >= 1000.0 { format!("{v:.0}") } else if v.abs() >= 100.0 { format!("{v:.1}") } else if v.abs() >= 1.0 || v == 0.0 { format!("{v:.2}") } else if v.abs() >= 0.01 { format!("{v:.3}") } else if v.abs() < 1e-9 { "0".into() } else { format!("{v:.*}", (1.0 - v.abs().log10().floor()) as usize) };
    util::ltr(crate::lang::digits(&s))
}

fn signed(v: f32, m: Measure) -> String {
    let s = fmt(v, m);
    if v > 0.0 { util::ltr(format!("+{s}")) } else { s }
}

/// A layer's own name, or its number in words.
fn layer_name(s: &str) -> String {
    if s.parse::<usize>().is_ok() { trf("layer {}", &[&s]) } else { s.to_string() }
}

/// The page's name for an answer the engine names.
fn said(r: &Ready, name: &str) -> String {
    r.bench.subject.outputs.iter().position(|o| o == name).and_then(|i| r.outputs.get(i).cloned()).unwrap_or_else(|| input::known(name))
}

/// How alike two lists of weights are (Pearson's r).
fn alike(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().max(1) as f32;
    let (ma, mb) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma) * (x - ma);
        bb += (y - mb) * (y - mb);
    }
    if aa * bb > 0.0 { ab / (aa * bb).sqrt() } else { 0.0 }
}

/// Why the shares may mean nothing, in words.
fn doubts(w: &Weights) -> Vec<String> {
    let all: f32 = w.share.iter().map(|v| v.abs()).sum();
    let most = w.share.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let mut out = Vec::new();
    let size = w.full.abs().max(w.empty.abs()).max(1e-6);
    if all <= 1e-4 * size {
        out.push(tr("Blanking the input does not move this number at all, so there is nothing to share out. Choose another output, another input or another stand-in."));
    } else if w.difference().abs() < 0.1 * all {
        out.push(tr("The number is nearly the same with the whole input and with none of it: parts for it and against it cancel out. Read the bars one by one, not as shares of a whole. Another stand-in may tell more."));
    }
    if !w.exact && w.error.iter().fold(0.0f32, |a, v| a.max(*v)) > 0.35 * most && most > 0.0 {
        out.push(tr("The estimate is still rough: the thin lines on the bars are nearly as long as the bars. Choose Careful or fewer parts."));
    }
    out
}

impl Relies {
    fn ready(&self) -> Option<&Ready> {
        done(&self.prep)
    }
    fn weighed(&self) -> Option<&Weights> {
        kept(&self.weights)
    }
    fn key(&self, r: &Ready) -> Key {
        let s = &r.bench.subject;
        let m = self.measure.filter(|m| s.measures().contains(m)).unwrap_or(s.measures()[0]);
        (self.output.unwrap_or(r.answer).min(s.outputs.len().saturating_sub(1)), m, self.care)
    }
    /// Forget what was measured on the present input.
    fn clear(&mut self) {
        self.weights = None;
        self.test = None;
        self.steady = None;
        self.layers = None;
        self.without = None;
        self.out.clear();
    }
    fn start(&mut self, model: input::Held) {
        // Another input has its own answer; another cut of the same input keeps the chosen one.
        if self.made.as_ref().is_some_and(|m| m.input != self.ask.input || m.other != self.ask.other) {
            self.output = None;
        }
        self.clear();
        let ask = self.ask.clone();
        self.made = Some(ask.clone());
        self.prep = Some(Job::spawn_model(move |p| input::prepare(&model, &ask, p)).named(&tr("What it relies on")));
    }
    /// Take a part out of the input, or put it back.
    fn toggle(&mut self, i: usize) {
        let n = self.ready().map_or(0, |r| r.bench.n());
        self.out.resize(n, false);
        if let Some(o) = self.out.get_mut(i) {
            *o = !*o;
        }
    }
    /// Start whatever the open tab needs and does not have.
    fn follow_up(&mut self) {
        let wanted = std::mem::take(&mut self.wanted);
        let Some(r) = done(&self.prep) else {
            self.wanted = wanted;
            return;
        };
        if !wanted.is_empty() {
            let names = Self::names(r);
            self.out = r.bench.subject.parts.iter().enumerate().map(|(i, p)| wanted.iter().any(|w| *w == p.name || *w == names[i] || *w == i.to_string())).collect();
        }
        let (bench, key) = (r.bench.clone(), self.key(r));
        let (output, m, care) = key;
        let (orders, seconds, tries) = EFFORT[care];
        if self.weights.as_ref().is_none_or(|w| w.0 != key) {
            self.weights = Some((key, Job::spawn_model(move |p| {
                let orders = orders.min(bench.orders_in(seconds)).max(2);
                bench.weigh(output, m, orders, 1, &|f| p.set(f as f32, tr("Blanking parts and running again"))).map_err(|e| e.to_string())
            }).named(&tr("Weighing the parts"))));
            return;
        }
        if self.out.iter().any(|o| *o) && self.without.as_ref().is_none_or(|w| matches!(&w.result, Some(Ok(x)) if x.out != self.out)) {
            let (b, out) = (r.bench.clone(), self.out.clone());
            self.without = Some(Job::spawn_model(move |_| {
                let keep: Vec<bool> = out.iter().map(|o| !o).collect();
                let scores = b.read(&keep).map_err(|e| e.to_string())?;
                Ok(Without { scores, shown: (b.subject.show)(&keep), drawn: b.subject.drawn.as_ref().and_then(|d| d(&keep)), out })
            }));
        }
        let Some(Ok(w)) = self.weights.as_ref().and_then(|w| w.1.result.as_ref()) else { return };
        let bench = r.bench.clone();
        // One run of a slow model must not become an hour of them.
        let tries = tries.min((seconds / (bench.pace() * bench.n() as f64 * 2.0).max(1e-9)) as usize).max(3);
        match self.tab {
            1 if self.test.as_ref().is_none_or(|t| t.0 != key) => {
                let orders = [Weights::order(&w.share), Weights::order(&w.alone)];
                self.test = Some((key, Job::spawn_model(move |p| Ok(Checked { test: bench.curves(&orders, output, m, tries, 7, &|f| p.set(f as f32, tr("Taking parts out in order"))).map_err(|e| e.to_string())? })).named(&tr("Testing the explanation"))));
            }
            2 if self.steady.as_ref().is_none_or(|t| t.0 != (key, self.noise && bench.subject.noise, self.most)) => {
                let noise = self.noise && bench.subject.noise;
                let most = if noise { MOST[self.most] } else { MOST[self.most].min(1.0) };
                let share = w.share.clone();
                let tries = (tries * 2).clamp(6, 40);
                self.steady = Some(((key, noise, self.most), Job::spawn_model(move |p| {
                    let e = |e: modeldive_core::Error| e.to_string();
                    let levels = bench.shake(noise, most, 8, tries, output, m, 11, &|f| p.set(0.7 * f as f32, tr("Changing the input"))).map_err(e)?;
                    let whole = bench.whole().map_err(e)?;
                    let named = |s: &[f32]| if bench.subject.changed(&whole, s, output) { bench.subject.says(s) } else { None };
                    let last = |f: f64| p.set(0.7 + 0.3 * f as f32, tr("Looking for the smallest change"));
                    let (mut flip, mut least, mut becomes) = (None, None, None);
                    if noise {
                        least = bench.least_noise(most, tries, output, 13, &last).map_err(e)?.map(|(a, s)| (a, named(&s)));
                        becomes = least.as_ref().and_then(|l| l.1.clone());
                    } else {
                        flip = bench.flip(&share, output, &last).map_err(e)?;
                        becomes = flip.as_ref().and_then(|f| named(&f.scores)).or(becomes);
                    }
                    Ok(Steady { noise, levels, flip, least, becomes })
                }).named(&tr("Testing how steady the answer is"))));
            }
            3 if self.layers.as_ref().is_none_or(|t| t.0 != key) && !bench.subject.layers.is_empty() => {
                self.layers = Some((key, Job::spawn_model(move |p| bench.layers(output, m, &|f| p.set(f as f32, tr("Leaving out one layer at a time"))).map_err(|e| e.to_string())).named(&tr("Leaving out layers"))));
            }
            _ => {}
        }
    }
    fn names(r: &Ready) -> Vec<String> {
        let names: Vec<String> = r.bench.subject.parts.iter().map(|p| part_name(p, r.rate)).collect();
        // The same word twice: which of them is told by its number.
        names.iter().enumerate().map(|(i, n)| if names.iter().filter(|x| *x == n).count() > 1 { format!("{n} ({})", names[..=i].iter().filter(|x| *x == n).count()) } else { n.clone() }).collect()
    }
    /// The parts in words, by weight.
    fn verdict(r: &Ready, w: &Weights, key: Key, name: &str) -> String {
        let o = Weights::order(&w.share);
        let (names, name) = (Self::names(r), short(name, 60));
        let up: f32 = w.share.iter().map(|v| v.max(0.0)).sum();
        let Some(&top) = o.first() else { return String::new() };
        if w.share.iter().all(|v| v.abs() <= 1e-5 * w.full.abs().max(1e-6)) {
            return tr("No part counts for anything here.");
        }
        if up <= 0.0 {
            return trf("No part speaks for “{}”: all of them lower it.", &[&name]);
        }
        let low = o[o.len() - 1];
        if -w.share[low] > w.share[top] {
            return trf("The heaviest part speaks against “{}”: {} ({}). Most for it: {} ({}).", &[&name, &names[low], &signed(w.share[low], key.1), &names[top], &signed(w.share[top], key.1)]);
        }
        let mut sum = 0.0;
        let half = o.iter().take_while(|i| { let more = sum < up / 2.0; sum += w.share[**i].max(0.0); more }).count();
        let mut s = trf("“{}” rests most on {} ({}).", &[&name, &names[top], &signed(w.share[top], key.1)]);
        s.push(' ');
        s.push_str(&if half == 1 { tr("That part alone carries half of everything that speaks for it.") } else { trf("{} of the {} parts carry half of everything that speaks for it.", &[&half, &names.len()]) });
        if w.share[low] < -0.05 * up {
            s.push(' ');
            s.push_str(&trf("Most against it: {} ({}).", &[&names[low], &signed(w.share[low], key.1)]));
        }
        s
    }
    fn open_choices(&self, ctx: &Ctx) -> Vec<crate::components::OpenIn> {
        let mut t = Target::new();
        match self.field {
            Field::Text if !self.ask.input.is_empty() => t.prompt = Some(self.ask.input.clone()),
            Field::Picture | Field::Sound | Field::Table if std::path::Path::new(&self.ask.input).is_file() => t.file = Some(self.ask.input.clone()),
            _ => {}
        }
        t.about = Some(self.context(ctx));
        ["Live network", "See", "Forecast", "Recommend", "Graph", "Encode", "Live", "Listen", "Text to text", "Generate", "Architecture"].iter().map(|v| (*v, t.clone())).collect()
    }
}

/// The parts in order of weight as one shape: a dot for each, as far from the line as it
/// weighs (for it above, against it below), its doubt as a whisker and the pinned run as a dark
/// mark; the three heaviest carry their names. Returns the part clicked.
fn ranked(ui: &mut Ui, r: Rect, rows: &[Row]) -> Option<usize> {
    let t = ui.theme.clone();
    let n = rows.len();
    if n == 0 || r.w < 60.0 || r.h < 60.0 {
        return None;
    }
    crate::components::stagecraft::ground(ui, r);
    let plot = r.pad(18.0, 34.0, 18.0, 18.0);
    let most = rows.iter().map(|x| (x.value.abs() + x.error.abs()).max(x.pinned.map_or(0.0, f32::abs))).fold(1e-9f32, f32::max);
    let below = rows.iter().any(|x| x.value < 0.0 || x.pinned.is_some_and(|p| p < 0.0));
    let zero = if below { plot.y + plot.h * 0.6 } else { plot.bottom() };
    let reach = if below { plot.h * 0.4 } else { plot.h };
    let up = (zero - plot.y).min(reach * 1.5);
    let step = plot.w / n as f32;
    let rtl = ui.state.rtl;
    let x = |i: usize| if rtl { plot.right() - step * (i as f32 + 0.5) } else { plot.x + step * (i as f32 + 0.5) };
    let y = |v: f32| zero - v / most * if v >= 0.0 { up } else { reach };
    ui.canvas.line(plot.x, zero, plot.right(), zero, 1.0, t.axis);
    // The outline of the weights, so the fall from the heaviest part is one line.
    let mut edge: Vec<(f32, f32)> = (0..n).map(|i| (x(i), y(rows[i].value))).collect();
    edge.sort_by(|a, b| a.0.total_cmp(&b.0));
    if n > 1 {
        ui.canvas.fill_under(&edge, zero, t.diverge[1].with_alpha(0.1));
        ui.canvas.polyline(&edge, 1.2, t.ink2.with_alpha(0.35));
    }
    let mut clicked = None;
    for (i, row) in rows.iter().enumerate() {
        let c = t.diverge[usize::from(row.value >= 0.0)];
        let (px, py) = (x(i), y(row.value));
        let col = Rect::new(px - step / 2.0, r.y, step, r.h);
        let hover = ui.hover(col);
        ui.canvas.line(px, zero, px, py, if hover { 2.4 } else { 1.4 }, c.with_alpha(if row.out { 0.3 } else { 0.7 }));
        if row.error > 0.0 {
            ui.canvas.line(px, y(row.value - row.error), px, y(row.value + row.error), 1.0, t.ink2.with_alpha(0.6));
        }
        let rad = (step * 0.36).clamp(2.5, 7.0) + if hover { 1.5 } else { 0.0 };
        if row.out {
            // A part taken out: hollow.
            ui.canvas.fill_circle(px, py, rad, t.surface);
            ui.canvas.stroke_circle(px, py, rad, 1.5, c);
        } else {
            ui.canvas.fill_circle(px, py, rad, c);
        }
        if let Some(p) = row.pinned {
            ui.canvas.fill_rect(Rect::new(px - rad, y(p) - 1.0, rad * 2.0, 2.0), t.ink);
        }
        if hover {
            ui.set_cursor(modeldive_ui::Cursor::Hand);
            let mut tip = format!("{}  {}", row.name, row.text);
            if !row.detail.is_empty() {
                tip.push_str(&format!("\n{}", row.detail));
            }
            if row.error > 0.0 {
                tip.push_str(&format!("\n± {}", util::num(f64::from(row.error))));
            }
            ui.tip_here(tip);
        }
        if ui.clicked(col) | ui.a11y_control(modeldive_ui::a11y::Role::Button, col, &row.name, row.out) {
            clicked = Some(i);
        }
    }
    // The three heaviest carry their names, each on its own line.
    for (k, row) in rows.iter().enumerate().take(3.min(n)) {
        let text = format!("{}  {}", row.name, row.text);
        let w = ui.text_width(&text, 11.5, Font::Bold) + 16.0;
        let tag = Rect::new((x(k) + if rtl { -w - 10.0 } else { 10.0 }).clamp(r.x + 6.0, r.right() - w - 6.0), r.y + 8.0 + k as f32 * 24.0, w, 20.0);
        let c = t.diverge[usize::from(row.value >= 0.0)];
        ui.canvas.line(x(k), y(row.value), if rtl { tag.right() } else { tag.x }, tag.y + 10.0, 1.0, c.with_alpha(0.6));
        ui.canvas.fill_round_rect(tag, 10.0, t.surface.mix(c, 0.18));
        ui.canvas.stroke_round_rect(tag, 10.0, 1.0, c.with_alpha(0.6));
        ui.label_center(tag, &text, 11.5, Font::Bold, t.ink);
    }
    clicked
}

impl View for Relies {
    fn name(&self) -> &'static str {
        mark("What it relies on")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Which parts of the input and which layers carry the answer, and how steady it is")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        input::supports(kind)
    }
    fn reset(&mut self) {
        let fresh = Relies { tab: self.tab, care: self.care, shown: self.shown, ..Relies::default() };
        *self = fresh;
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        fn b<T>(j: Option<&Job<T>>) -> bool {
            j.is_some_and(|j| j.result.is_none())
        }
        b(self.prep.as_ref()) || b(self.weights.as_ref().map(|j| &j.1)) || b(self.test.as_ref().map(|j| &j.1)) || b(self.steady.as_ref().map(|j| &j.1)) || b(self.layers.as_ref().map(|j| &j.1)) || b(self.without.as_ref())
            // The next step is started on the frame after this one.
            || self.weighed().is_some() && (self.tab == 1 && self.test.is_none() || self.tab == 2 && self.steady.is_none() || self.tab == 3 && self.layers.is_none() && self.ready().is_some_and(|r| !r.bench.subject.layers.is_empty()))
            || self.ready().is_some() && self.weights.is_none()
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        match self.field {
            Field::Picture => PICTURE.contains(&ext.as_str()),
            Field::Sound => AUDIO.contains(&ext.as_str()),
            Field::Table => matches!(ext.as_str(), "csv" | "tsv" | "txt" | "npy"),
            _ => false,
        }
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.ask.input = path.to_string();
        self.made = None;
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &Target) {
        if let Some(f) = target.file.as_ref().or(target.prompt.as_ref()) {
            self.ask.input = f.clone();
        }
        if let Some(r) = target.row {
            self.ask.which = r;
        }
        if target.run {
            self.made = None;
        }
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let Some(r) = self.ready() else { return "What it relies on: parts of the input are blanked and the model runs again. Nothing measured yet. ".into() };
        let key = self.key(r);
        let name = r.outputs.get(key.0).cloned().unwrap_or_default();
        let mut s = format!("What it relies on. Input: {}. {} parts, blanked with: {}. Explained: {} of “{name}”. ", r.note, r.bench.n(), r.bench.subject.plan.blank.map_or("", Blank::key), key.1.key());
        if let Some(w) = self.weighed() {
            let names = Self::names(r);
            let list = |o: &[usize]| o.iter().map(|i| format!("{} {:+.4}", names[*i], w.share[*i])).collect::<Vec<_>>().join(", ");
            let mut o: Vec<usize> = (0..names.len()).collect();
            o.sort_by(|a, b| w.share[*b].abs().total_cmp(&w.share[*a].abs()));
            s.push_str(&format!("Whole input {:.4}, all blank {:.4}. Shapley shares ({}): {}. ", w.full, w.empty, if w.exact { "exact".to_string() } else { format!("{} sampled orders", w.orders) }, list(&o[..o.len().min(8)])));
            doubts(w).iter().for_each(|d| s.push_str(&format!("Warning: {d} ")));
        }
        if let Some(c) = kept(&self.test) {
            let g = &c.test.given[0];
            s.push_str(&format!("Removing the strongest first leaves a mean of {:.4}, a random order {:.4} (spread {:.4}); adding them first gives {:.4} against {:.4}. ", g.removed_area, c.test.random.removed_area, c.test.removed_spread, g.added_area, c.test.random.added_area));
        }
        if let Some(x) = kept(&self.steady) {
            s.push_str(&match (&x.flip, &x.least) {
                (Some(f), _) => format!("Blanking {} part(s) changes the answer{}. ", f.parts.len(), x.becomes.as_ref().map(|b| format!(" to “{b}”")).unwrap_or_default()),
                (_, Some(l)) => format!("Noise of {:.1}% of the input's spread changes the answer. ", l.0 * 100.0),
                _ => "No change tried turned the answer. ".to_string(),
            });
        }
        if let Some(l) = kept(&self.layers) {
            if let Some(x) = l.iter().max_by(|a, b| a.lost.abs().total_cmp(&b.lost.abs())) {
                s.push_str(&format!("It needs layer {} most: without it the number falls by {:.4}. ", x.name, x.lost));
            }
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(r) = self.ready() else { return Json::Null };
        let (output, m, _) = self.key(r);
        let num = |v: f32| Json::from(f64::from(v));
        let nums = |v: &[f32]| Json::Array(v.iter().map(|x| num(*x)).collect());
        let s = &r.bench.subject;
        let mut j = input::facts(r);
        j.insert("output", r.outputs.get(output).cloned());
        j.insert("measure", m.key());
        j.insert("outputs", Json::Array(r.outputs.iter().enumerate().take(200).map(|(i, o)| obj! { "name" => o.clone(), "value" => num(s.value(&r.whole, i, m)) }).collect()));
        let names = Self::names(r);
        if let Some(w) = self.weighed() {
            j.insert("whole_input", num(w.full));
            j.insert("all_blank", num(w.empty));
            j.insert("sum_of_shares", num(w.sum()));
            j.insert("exact", w.exact);
            j.insert("orders", w.orders);
            j.insert("warnings", Json::Array(doubts(w).into_iter().map(Json::from).collect()));
            j.insert("weights", Json::Array((0..names.len()).map(|i| obj! { "part" => names[i].clone(), "share" => num(w.share[i]), "standard_error" => num(w.error[i]), "blanked_alone" => num(w.alone[i]), "kept_alone" => num(w.only[i]), "input" => self.detail(r, i) }).collect()));
        }
        if let Some(c) = kept(&self.test) {
            let t = &c.test;
            let curve = |c: &modeldive_engine::rely::Curve| obj! { "removed" => nums(&c.removed), "added" => nums(&c.added), "removed_area" => num(c.removed_area), "added_area" => num(c.added_area) };
            j.insert("test", obj! { "parts_gone" => Json::Array(t.steps.iter().map(|s| Json::from(*s)).collect()), "by_share" => curve(&t.given[0]), "by_blanked_alone" => curve(&t.given[1]), "random" => curve(&t.random), "random_orders" => t.tries, "removed_spread" => num(t.removed_spread), "added_spread" => num(t.added_spread) });
        }
        if let Some(x) = kept(&self.steady) {
            let mut o = obj! { "change" => if x.noise { "noise" } else { "blank" }, "levels" => Json::Array(x.levels.iter().map(|l| obj! { "amount" => num(l.amount), "answer_changed" => num(l.changed), "mean" => num(l.mean), "low" => num(l.low), "high" => num(l.high) }).collect()), "becomes" => x.becomes.clone() };
            if let Some(f) = &x.flip {
                o.insert("smallest_parts", Json::Array(f.parts.iter().map(|i| Json::from(names[*i].clone())).collect()));
                o.insert("nothing_smaller", f.smallest);
            }
            if let Some(l) = &x.least {
                o.insert("smallest_noise", num(l.0));
            }
            j.insert("steady", o);
        }
        if let Some(l) = kept(&self.layers) {
            j.insert("layers", Json::Array(l.iter().map(|x| obj! { "layer" => x.name.clone(), "how" => if x.skips { "skipped" } else { "silenced" }, "value" => num(x.value), "lost" => num(x.lost), "answer_changed" => x.changed, "says" => x.says.clone() }).collect()));
        }
        if let Some(w) = done(&self.without).filter(|w| w.out == self.out && w.out.iter().any(|o| *o)) {
            j.insert("without", obj! { "parts" => Json::Array(w.out.iter().enumerate().filter(|o| *o.1).map(|(i, _)| Json::from(names[i].clone())).collect()), "value" => num(s.value(&w.scores, output, m)), "answer_changed" => s.changed(&r.whole, &w.scores, output), "says" => s.says(&w.scores) });
        }
        if let Some(p) = &self.pin {
            j.insert("pinned", obj! { "what" => p.what.clone(), "whole_input" => num(p.full), "all_blank" => num(p.empty), "weights" => Json::Array(p.names.iter().zip(&p.share).map(|(n, v)| obj! { "part" => n.clone(), "share" => num(*v) }).collect()) });
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let part = object(&[("part", ty("string", "The part's name.")), ("share", ty("number", "Its Shapley share of the difference between the whole input and none of it.")), ("standard_error", ty("number", "Of that estimate; 0 when exact.")), ("blanked_alone", ty("number", "How far the number falls when only this part is blanked.")), ("kept_alone", ty("number", "How far it rises when only this part is there."))]);
        let data = object(&[("weights", array_of(part, "Every part.")), ("whole_input", ty("number", "The number with the whole input.")), ("all_blank", ty("number", "And with every part blanked.")), ("sum_of_shares", ty("number", "Equals the difference of the two."))]);
        vec![
            A::new("run", mark("Measure what it relies on"), "Cut the input into parts, blank them, run the model again and share the answer out over the parts (Shapley shares, exact up to 10 parts). Without an input the model's own example is used.").str("input", "A file, a text or numbers, as the model reads them.").str("other", "The second text, or descriptions to choose between, with commas.").int("which", "Which row, digit, moment, node, user or starting point, from 0.").range(0.0, 1.0e9).long().returns("data", data),
            A::new("choose_file", mark("Choose the input file"), "Open the dialog to choose the input file.").path("file", "The file, when it is known."),
            A::new("explain", mark("Choose what is explained"), "Choose the output and which number of it is explained.").str("output", "Its name or place, from 0.").choice("measure", "score, chance or lead (how far it is ahead of the next).", &["score", "chance", "lead"]).long(),
            A::new("cut", mark("Choose how the input is cut"), "Choose the number of parts, what stands in for a blanked part, and the way to cut. `data` lists what fits this model.").int("parts", "About how many parts.").range(2.0, 256.0).choice("stand_in", "What replaces a blanked part.", &BLANK_KEYS).str("way", "One of `ways`.").long(),
            A::new("care", mark("Choose how careful to be"), "More orders of the parts give a smaller error and take longer.").choice("level", "quick, normal or careful.", &CARE_KEYS).req().long(),
            A::new("show", mark("Show a tab"), "Choose what the page shows; the measurement of that tab starts. `true` takes parts out in order of weight and compares with random orders; `steady` looks for the smallest change that turns the answer; `layers` leaves out one layer at a time.").choice("tab", "parts, true, steady or layers.", &TAB_KEYS).choice("weights", "Which weights the bars show.", &SHOWN_KEYS).long(),
            A::new("steady", mark("Test how steady the answer is"), "Change the input more and more and count how often the answer changes.").choice("change", "Blank more parts, or add noise.", &["blank", "noise"]).choice("most", "The strongest change, as a share of the parts or of the input's own spread.", &["25%", "50%", "100%", "200%"]).long(),
            A::new("skip_layers", mark("Skip or silence layers"), "Leave a layer out by passing its input on, or by setting its output to zero.").choice("how", "skip or silence.", &["skip", "silence"]).req().long(),
            A::new("take_out", mark("Take parts out"), "Blank these parts together and run once. An empty list puts everything back.").list("parts", "Names or places (from 0) of the parts.").req().long(),
            A::new("pin", mark("Pin this run"), "Keep this run to compare the next ones with; again to let it go."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let n = |k: &str| args.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        match action {
            "run" => {
                if let Some(v) = s("input") {
                    self.ask.input = v;
                }
                if let Some(v) = s("other") {
                    self.ask.other = v;
                }
                if let Some(v) = n("which") {
                    self.ask.which = v;
                }
                self.made = None;
                self.pressed = true;
                Some("measuring which parts of the input carry the answer".into())
            }
            "choose_file" => {
                if let Some(f) = s("file") {
                    self.ask.input = f;
                    self.made = None;
                    return Some("measuring the file".into());
                }
                self.choosing = true;
                modeldive_ui::request_open(false);
                Some("choose a file".into())
            }
            "explain" => {
                if let Some(m) = s("measure").and_then(|m| Measure::from_key(&m)) {
                    self.measure = Some(m);
                }
                let o = args.get("output").and_then(|v| v.as_str().map(String::from).or_else(|| v.as_i64().map(|i| i.to_string())));
                if let (Some(o), Some(r)) = (o, self.ready()) {
                    let at = r.outputs.iter().position(|x| *x == o).or_else(|| o.parse().ok().filter(|i| *i < r.outputs.len()));
                    let Some(at) = at else { return Some(format!("no output is called “{o}”; the first ones are: {}", r.outputs.iter().take(12).cloned().collect::<Vec<_>>().join(", "))) };
                    self.output = Some(at);
                }
                Some("explaining it".into())
            }
            "cut" => {
                if let Some(v) = n("parts") {
                    self.ask.cut.parts = v;
                }
                if let Some(v) = s("stand_in").and_then(|b| Blank::from_key(&b)) {
                    self.ask.cut.blank = Some(v);
                }
                if let (Some(w), Some(r)) = (s("way"), self.ready()) {
                    let ways = r.bench.subject.plan.ways.clone();
                    match ways.iter().position(|x| *x == w) {
                        Some(k) => self.ask.cut.way = k,
                        None => return Some(format!("this model can be cut by: {}", ways.join(", "))),
                    }
                }
                Some("cutting the input again".into())
            }
            "care" => {
                self.care = CARE_KEYS.iter().position(|k| s("level").as_deref() == Some(k))?;
                Some("measuring again".into())
            }
            "show" => {
                if let Some(k) = s("weights").and_then(|w| SHOWN_KEYS.iter().position(|k| *k == w)) {
                    self.shown = k;
                }
                if let Some(k) = s("tab").and_then(|w| TAB_KEYS.iter().position(|k| *k == w)) {
                    self.tab = k;
                }
                Some(format!("showing {}", TABS[self.tab]))
            }
            "steady" => {
                self.tab = 2;
                if let Some(c) = s("change") {
                    self.noise = c == "noise";
                }
                if let Some(k) = s("most").and_then(|m| ["25%", "50%", "100%", "200%"].iter().position(|x| *x == m)) {
                    self.most = k;
                }
                Some("changing the input step by step".into())
            }
            "skip_layers" => {
                self.tab = 3;
                self.ask.cut.silence = s("how").as_deref() == Some("silence");
                Some("leaving out one layer at a time".into())
            }
            "take_out" => {
                self.wanted = super::depth_parts::list(args.get("parts")).unwrap_or_default();
                if self.wanted.is_empty() {
                    self.out.clear();
                    return Some("every part is back".into());
                }
                Some(format!("running without {}", self.wanted.join(", ")))
            }
            "pin" => {
                self.pin_run();
                Some(if self.pin.is_some() { "this run is kept to compare with" } else { "nothing is kept" }.into())
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        super::depth_parts::tall(ui, id("relies-whole"), r, 620.0, |ui, r| self.whole(ui, ctx, r));
    }
}

impl Relies {
    fn whole(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let body = header(ui, r, &tr("What it relies on"), &tr("Parts of the input are blanked and the model runs again. What it can do without says little; what it cannot do without carries the answer."));
        if ctx.model.as_ref().is_some_and(|m| !input::supports(m.kind)) {
            let words = ctx.views_here.is_empty() || ctx.views_here.contains(&"Attribution");
            let (body_text, go, view) = if words {
                (tr("It takes apart pictures, table rows, series, sounds, graphs and texts that a model reads whole. For a language model, Attribution shows which words of the prompt, layers and heads the next word rests on."), tr("Open Attribution"), "Attribution")
            } else {
                (tr("It takes apart the input of models that read it whole, and it does not know how to run this one that way. Architecture shows how it is built."), tr("Open Architecture"), "Architecture")
            };
            modeldive_ui::audit::bind("run");
            if crate::components::empty_button(ui, body, &tr("This page is for other kinds of model"), &body_text, &go) {
                ctx.open_in(view, Target::new());
            }
            return;
        }
        let model = match input::held(ctx) {
            Got::Ready(m) => m,
            Got::Failed(e) => return error(ui, body, &e),
            Got::Loading(k, m) => return super::working(ui, body, &m, k),
        };
        let mut y = self.controls(ui, ctx, body, &model);
        let which = self.made.as_ref().is_some_and(|m| m.which != self.ask.which || m.cut != self.ask.cut);
        // One run of a voice or a painter takes seconds to minutes: it waits to be asked.
        if model.slow() && self.made.is_none() && !self.pressed && !std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") {
            let r = Rect::new(body.x, y, body.w, (body.bottom() - y).max(80.0));
            return super::empty(ui, r, &tr("Press Run"), &tr("Words are left out one group at a time, and the model speaks or paints again each time. That takes a while: a picture is painted in four steps, and there are more runs when you choose more parts."));
        }
        if self.made.is_none() || which {
            self.pressed = false;
            self.start(model);
        }
        if let Some(j) = self.prep.as_mut() {
            match j.done() {
                None => {
                    let (k, m) = j.progress.get();
                    let m = if m.is_empty() { tr("Running the model") } else { m };
                    return super::working(ui, Rect::new(body.x, y, body.w, body.bottom() - y), &m, k);
                }
                Some(Err(e)) => {
                    let e = e.clone();
                    return error(ui, Rect::new(body.x, y, body.w, body.bottom() - y), &e);
                }
                Some(Ok(_)) => {}
            }
        }
        // Finished jobs are collected here, so that the page may ask for them without changing.
        self.weights.iter_mut().for_each(|j| { j.1.running(); });
        self.test.iter_mut().for_each(|j| { j.1.running(); });
        self.steady.iter_mut().for_each(|j| { j.1.running(); });
        self.layers.iter_mut().for_each(|j| { j.1.running(); });
        self.without.iter_mut().for_each(|j| { j.running(); });
        self.follow_up();
        y += self.settings(ui, Rect::new(body.x, y, body.w, 46.0));
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "relies-tabs", Rect::new(body.x, y, body.w.min(560.0), 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        y += 40.0;
        let area = Rect::new(body.x, y, body.w, (body.bottom() - y).max(40.0));
        ui.scroll(id("relies"), area, |ui, a| self.page(ui, ctx, a));
    }
}

impl Relies {
    fn pin_run(&mut self) {
        if self.pin.take().is_some() {
            return;
        }
        let Some(r) = self.ready() else { return };
        let key = self.key(r);
        if let Some(w) = self.weighed() {
            let what = format!("{} · {}", short(&r.note, 40), r.outputs.get(key.0).cloned().unwrap_or_default());
            self.pin = Some(Pin { what, names: Self::names(r), share: w.share.clone(), full: w.full, empty: w.empty });
        }
    }

    /// The input and which of its rows; returns where the page goes on.
    fn controls(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect, model: &input::Held) -> f32 {
        let (field, second, counted) = input::fields(model);
        self.field = field;
        let mut y = body.y;
        let go_w = ui.button_width(&tr("Run"));
        let choices = self.ready().map_or(1, |r| r.choices);
        let which = self.ready().map_or(0, |r| r.which);
        let counted = counted.filter(|_| choices > 1);
        let step_text = counted.map(|c| format!("{} {}", tr(c), crate::lang::digits(&if matches!(model, input::Held::Net(_)) && c == "Digit" { which.to_string() } else { format!("{} / {choices}", which + 1) })));
        let step_w = step_text.as_ref().map_or(0.0, |s| ui.text_width(s, 12.5, Font::Medium) + 24.0 + 64.0);
        let pick = matches!(field, Field::Picture | Field::Sound | Field::Table);
        let pick_w = if pick { ui.button_width(&tr("Choose…")) + 8.0 } else { 0.0 };
        let mut run = false;
        let narrow = field != Field::None && body.w < 330.0 + step_w + pick_w + go_w;
        let row = Rect::new(body.x, y, body.w, 32.0);
        let field_w = if narrow { body.w - pick_w } else { body.w - step_w - pick_w - go_w - if step_w > 0.0 { 12.0 } else { 0.0 } - 8.0 };
        let mut x = 0.0;
        if field != Field::None {
            let hint = match field {
                Field::Picture => tr("A picture file (blank = the example)"),
                Field::Sound => tr("A recording (blank = the example)"),
                Field::Table => tr("A CSV file or numbers (blank = the example)"),
                _ => tr("A text (blank = the example)"),
            };
            match field {
                Field::Picture => self.files.pull(&ctx.ws, &mut self.ask.input, PICTURE),
                Field::Sound => self.files.pull(&ctx.ws, &mut self.ask.input, AUDIO),
                Field::Text => { self.prompts.pull(&ctx.ws, &mut self.ask.input); }
                _ => {}
            }
            let at = ui.at(row, 0.0, field_w, row.y, 32.0);
            run |= act::text_field(ui, "run", id("relies-input"), at, &mut self.ask.input, &hint);
            match field {
                Field::Picture | Field::Sound => self.files.push(&mut ctx.ws, &self.ask.input),
                Field::Text => self.prompts.push(&mut ctx.ws, &self.ask.input),
                _ => {}
            }
            x = field_w + 8.0;
            if pick {
                let at = ui.at(row, x, pick_w - 8.0, row.y, 32.0);
                if act::button(ui, "choose_file", at, &tr("Choose…"), ButtonKind::Normal) {
                    self.choosing = true;
                    modeldive_ui::request_open(false);
                }
                x += pick_w;
            }
        }
        if narrow {
            y += 38.0;
            x = 0.0;
        }
        if let Some(text) = step_text {
            let back = ui.at(row, x, 30.0, y, 32.0);
            let mid = ui.at(row, x + 32.0, step_w - 64.0, y, 32.0);
            let on = ui.at(row, x + step_w - 32.0, 30.0, y, 32.0);
            let (prev, next) = if ui.state.rtl { ("›", "‹") } else { ("‹", "›") };
            if act::button_enabled(ui, "run", back, prev, ButtonKind::Normal, which > 0) {
                self.ask.which = which - 1;
            }
            let ink = ui.theme.ink;
            ui.label_center(mid, &text, 12.5, Font::Medium, ink);
            if act::button_enabled(ui, "run", on, next, ButtonKind::Normal, which + 1 < choices) {
                self.ask.which = which + 1;
            }
            x += step_w + 12.0;
        }
        let at = ui.at(row, x, go_w, y, 32.0);
        run |= act::button(ui, "run", at, &tr("Run"), ButtonKind::Primary);
        y += 38.0;
        if let Some(hint) = second {
            run |= act::text_field(ui, "run", id("relies-other"), Rect::new(body.x, y, body.w, 32.0), &mut self.ask.other, &tr(hint));
            y += 38.0;
        }
        if run {
            self.made = None;
            self.pressed = true;
        }
        y + 2.0
    }

    /// The choices of what is explained and how, wrapped over as many rows as they need.
    fn settings(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let Some(ready) = done(&self.prep) else { return 0.0 };
        let (output, m, _) = self.key(ready);
        let s = &ready.bench.subject;
        // The likely outputs, when there are too many to list.
        let mut outs: Vec<usize> = (0..ready.outputs.len()).collect();
        if outs.len() > 40 {
            outs.sort_by(|a, b| s.value(&ready.whole, *b, m).total_cmp(&s.value(&ready.whole, *a, m)));
            outs.truncate(20);
            if !outs.contains(&output) {
                outs.push(output);
            }
        }
        let mut items: Vec<(&'static str, String, Vec<String>, usize)> = Vec::new();
        if outs.len() > 1 {
            let names = outs.iter().map(|i| format!("{}  {}", short(&ready.outputs[*i], 34), fmt(s.value(&ready.whole, *i, m), m))).collect();
            items.push(("explain", tr("Explain"), names, outs.iter().position(|o| *o == output).unwrap_or(0)));
        }
        let ms = s.measures();
        if ms.len() > 1 {
            items.push(("explain", tr("By"), ms.iter().map(|x| tr(MEASURES[*x as usize])).collect(), ms.iter().position(|x| *x == m).unwrap_or(0)));
        }
        let plan = &s.plan;
        if plan.ways.len() > 1 {
            items.push(("cut", tr("Look at"), plan.ways.iter().map(|w| WAYS.iter().find(|x| x.0 == *w).map_or_else(|| w.to_string(), |x| tr(x.1))).collect(), plan.way));
        }
        if plan.blanks.len() > 1 {
            items.push(("cut", tr("Blank with"), plan.blanks.iter().map(|b| tr(BLANKS[*b as usize])).collect(), plan.blanks.iter().position(|b| Some(*b) == plan.blank).unwrap_or(0)));
        }
        let mut sizes = plan.sizes.clone();
        if !sizes.is_empty() {
            if !sizes.contains(&plan.parts) {
                sizes.push(plan.parts);
                sizes.sort_unstable();
            }
            items.push(("cut", tr("Parts"), sizes.iter().map(|n| crate::lang::digits(&n.to_string())).collect(), sizes.iter().position(|n| *n == plan.parts).unwrap_or(0)));
        }
        items.push(("care", tr("Care"), CARE.iter().map(|c| tr(c)).collect(), self.care));
        let (ms, blanks) = (ms.to_vec(), plan.blanks.clone());
        let ink = ui.theme.ink2;
        let (mut x, mut y) = (0.0, r.y);
        let mut picked = None;
        for (k, (action, title, options, chosen)) in items.iter().enumerate() {
            let head = ui.text_width(title, 11.5, Font::Medium);
            let w = options.iter().map(|o| ui.text_width(o, 13.0, Font::Regular)).fold(head, f32::max) + 38.0;
            let w = w.clamp(78.0, if k == 0 && *action == "explain" { 250.0 } else { 190.0 }).min(r.w);
            if x + w > r.w && x > 0.0 {
                x = 0.0;
                y += 50.0;
            }
            let at = ui.at(r, x, w, y, 15.0);
            ui.label(at, title, 11.5, Font::Medium, ink);
            let at = ui.at(r, x, w, y + 16.0, 28.0);
            if let Some(i) = act::dropdown(ui, action, id(&format!("relies-set-{title}")), at, options, *chosen) {
                picked = Some((k, i));
            }
            x += w + 10.0;
        }
        if let Some((k, i)) = picked {
            let title = items[k].1.clone();
            if title == tr("Explain") {
                self.output = Some(outs[i]);
            } else if title == tr("By") {
                self.measure = Some(ms[i]);
            } else if title == tr("Look at") {
                self.ask.cut.way = i;
            } else if title == tr("Blank with") {
                self.ask.cut.blank = Some(blanks[i]);
            } else if title == tr("Parts") {
                self.ask.cut.parts = sizes[i];
            } else {
                self.care = i;
            }
        }
        y + 54.0 - r.y
    }

    /// The value the input has at a part (a column's number).
    fn detail(&self, r: &Ready, i: usize) -> Option<String> {
        let (Shown::Numbers(v), Spot::Entry(a, n)) = (&r.shown, &r.bench.subject.parts.get(i)?.spot) else { return None };
        (*n == 1).then(|| v.get(*a).map(|x| util::ltr(crate::lang::digits(&if x.fract() == 0.0 && x.abs() < 1e6 { format!("{x:.0}") } else { format!("{x:.2}") })))).flatten()
    }

    fn page(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let a = Rect::new(a.x, a.y, a.w - 6.0, a.h);
        match self.tab {
            0 => self.draw_parts(ui, ctx, a),
            1 => self.draw_test(ui, a),
            2 => self.draw_steady(ui, a),
            _ => self.draw_layers(ui, a),
        }
    }

    /// A line of progress or the error of a job that is not done; None when it is.
    fn waiting<T>(ui: &mut Ui, a: Rect, j: Option<&Job<T>>) -> Option<f32> {
        match j.map(|j| (&j.result, j.progress.get())) {
            None => Some(super::depth_parts::working(ui, a, 0.0, "")),
            Some((None, (k, m))) => Some(super::depth_parts::working(ui, a, k, &m)),
            Some((Some(Err(e)), _)) => {
                error(ui, a, e);
                Some(96.0)
            }
            Some((Some(Ok(_)), _)) => None,
        }
    }

    fn draw_parts(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut pixels = std::mem::take(&mut self.pixels);
        let mut clicked = None;
        let (mut pin, mut back, mut pick) = (false, false, None);
        let mut y = a.y;
        let choices = self.open_choices(ctx);
        if let Some(r) = done(&self.prep) {
            let key = self.key(r);
            let (output, m, _) = key;
            let s = &r.bench.subject;
            let name = r.outputs.get(output).cloned().unwrap_or_default();
            let f = |v: f32| fmt(v, m);
            let w = self.weighed();
            let none = vec![0.0; r.bench.n()];
            let values = w.map_or(&none, |w| [&w.share, &w.alone, &w.only][self.shown]);
            if let Some(w) = w {
                let how = if w.exact { tr("exact") } else { trf("{} orders", &[&w.orders]) };
                y += numbers(ui, Rect::new(a.x, y, a.w, 0.0), &[
                    (trf("{}: whole input", &[&short(&name, 24)]), f(w.full)),
                    (tr("With every part blank"), f(w.empty)),
                    (tr("The shares add up to"), format!("{} / {}", signed(w.sum(), m), signed(w.difference(), m))),
                    (tr("Runs of the model"), crate::lang::digits(&format!("{} · {how}", r.bench.runs()))),
                ]);
                y += say(ui, Rect::new(a.x, y, a.w, 0.0), &Self::verdict(r, w, key, &name), t.ink);
                for d in doubts(w) {
                    y += warn(ui, Rect::new(a.x, y, a.w, 0.0), &d);
                }
            } else if let Some(h) = Self::waiting(ui, Rect::new(a.x, y, a.w, 90.0), self.weights.as_ref().map(|w| &w.1)) {
                y += h + 6.0;
            }
            // The row of buttons over the bars.
            let line = Rect::new(a.x, y, a.w, 28.0);
            let mut x = 0.0;
            let mut row = y;
            let labels = SHOWN.map(tr);
            let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
            let sw = refs.iter().map(|l| ui.text_width(l, 13.0, Font::Medium) + 28.0).sum::<f32>().min(a.w);
            let at = ui.at(line, 0.0, sw, row, 28.0);
            pick = act::tabs(ui, "show", at, &refs, self.shown);
            x += sw + 10.0;
            let pl = if self.pin.is_some() { tr("Unpin") } else { tr("Pin this run") };
            let pw = ui.button_width(&pl);
            let ow = ui.text_width(&tr("Open in…"), 11.5, Font::Medium) + 24.0;
            if x + pw + ow + 10.0 > a.w {
                x = 0.0;
                row += 34.0;
            }
            let at = ui.at(line, x, pw, row, 28.0);
            pin = act::button_enabled(ui, "pin", at, &pl, ButtonKind::Normal, w.is_some() || self.pin.is_some());
            let at = ui.at(line, x + pw + 10.0, ow, row + 2.0, 24.0);
            open_in_menu(ui, ctx, at, None, id("relies-open"), &choices);
            y = row + 38.0;
            let what = [tr("A fair share: the part's effect averaged over every order in which parts can be put back. The shares add up exactly."), tr("How far the number falls when only this part is blanked. Parts that say the same thing hide each other."), tr("How far the number rises when only this part is there.")];
            y += say(ui, Rect::new(a.x, y, a.w, 0.0), &what[self.shown], t.ink2);

            let two = (draw::has_view(&r.shown) || r.drawn.is_some()) && a.w >= 720.0;
            let left = if two { (a.w * 0.56).min(760.0) } else { a.w };
            let mut ly = y;
            let gone = self.out.iter().filter(|o| **o).count();
            let without = done(&self.without).filter(|w| gone > 0 && w.out == self.out);
            if draw::has_view(&r.shown) {
                let shown = without.map_or(&r.shown, |w| &w.shown);
                let h = draw::height(&r.shown, left.min(640.0));
                let at = ui.at(a, 0.0, left, ly, h);
                clicked = draw::on_input(ui, at, r, shown, values, &self.out, &mut pixels[0]);
                ly += h + 8.0;
                let at = ui.at(a, 0.0, left, ly, 16.0);
                ly += Self::legend(ui, at) + 6.0;
            }
            if let Some(d) = &r.drawn {
                // What the model makes of it: with everything, and without the chosen parts.
                let now = without.and_then(|w| w.drawn.as_ref());
                let side = ((left - 12.0) / 2.0).min(220.0);
                let (o1, o2) = (ui.at(a, 0.0, side, ly + 20.0, side), ui.at(a, side + 12.0, side, ly + 20.0, side));
                let at = ui.at(a, 0.0, side, ly, 18.0);
                ui.label(at, &tr("What it makes"), 12.0, Font::Medium, t.ink2);
                pixels[1].draw(ui, o1, d);
                if let Some(n) = now {
                    let at = ui.at(a, side + 12.0, side, ly, 18.0);
                    ui.label(at, &tr("Without those parts"), 12.0, Font::Medium, t.ink2);
                    pixels[2].draw(ui, o2, n);
                }
                ly += side + 32.0;
            }
            // What happens without the parts that were clicked.
            let lane = |ui: &Ui, y: f32| ui.at(a, 0.0, left, y, 20.0);
            if gone > 0 {
                let text = match without {
                    Some(w) => {
                        let v = s.value(&w.scores, output, m);
                        let mut line = trf("Without the {} parts you took out: {}, before {}.", &[&gone, &f(v), &f(s.value(&r.whole, output, m))]);
                        line.push(' ');
                        line.push_str(&if !s.changed(&r.whole, &w.scores, output) { tr("The answer stays the same.") } else if let Some(x) = s.says(&w.scores) { trf("The answer becomes “{}”.", &[&said(r, &x)]) } else { tr("The answer changes.") });
                        line
                    }
                    None => tr("Running without those parts"),
                };
                let at = lane(ui, ly);
                ly += say(ui, at, &text, t.ink);
                let bw = ui.button_width(&tr("Put everything back"));
                let at = ui.at(a, 0.0, bw, ly, 28.0);
                back = act::button(ui, "take_out", at, &tr("Put everything back"), ButtonKind::Normal);
                ly += 38.0;
            } else {
                let at = lane(ui, ly);
                ly += say(ui, at, &tr("Click a part to take it out and see what the model says without it."), t.muted);
            }
            // The list.
            let rx = if two { left + 24.0 } else { 0.0 };
            let mut ry = if two { y } else { ly + 4.0 };
            let rw = (a.w - rx).min(860.0);
            if let Some(p) = &self.pin {
                let names = Self::names(r);
                let pinned: Vec<Option<f32>> = names.iter().map(|n| p.names.iter().position(|x| x == n).map(|i| p.share[i])).collect();
                let both: Vec<(f32, f32)> = pinned.iter().zip(w.map_or(&none, |w| &w.share)).filter_map(|(p, v)| Some(((*p)?, *v))).collect();
                let text = if both.len() < 2 { trf("Pinned: {}. It has other parts, so the bars cannot be compared.", &[&p.what]) } else {
                    let (x, z): (Vec<f32>, Vec<f32>) = both.into_iter().unzip();
                    trf("Pinned: {} (the dark marks). How alike the two are, from -1 to 1: {}.", &[&p.what, &util::ltr(format!("{:.2}", alike(&x, &z)))])
                };
                let at = ui.at(a, rx, rw, ry, 20.0);
                ry += say(ui, at, &text, t.ink2);
            }
            if w.is_some() {
                let mut o: Vec<usize> = (0..values.len()).collect();
                o.sort_by(|x, z| values[*z].abs().total_cmp(&values[*x].abs()).then(x.cmp(z)));
                let more = o.len().saturating_sub(LISTED);
                o.truncate(LISTED);
                let names = Self::names(r);
                let err = |i: usize| if self.shown == 0 { w.map_or(0.0, |w| w.error[i]) } else { 0.0 };
                let rows: Vec<Row> = o.iter().map(|&i| Row {
                    name: names[i].clone(),
                    detail: self.detail(r, i).unwrap_or_default(),
                    value: values[i],
                    error: err(i),
                    text: signed(values[i], m),
                    pinned: self.pin.as_ref().filter(|_| self.shown == 0).and_then(|p| Some(p.share[p.names.iter().position(|x| *x == names[i])?])),
                    out: self.out.get(i).copied().unwrap_or(false),
                }).collect();
                let at = ui.at(a, rx, rw, ry, if two { (ly - y - 30.0).clamp(240.0, 520.0) } else { 260.0 });
                modeldive_ui::audit::bind("take_out");
                if let Some(k) = ranked(ui, at, &rows) {
                    clicked = Some(o[k]);
                }
                ry += at.h + 6.0;
                if more > 0 {
                    let at = ui.at(a, rx, rw, ry, 18.0);
                    ui.label(at, &trf("and {} smaller ones", &[&more]), 12.0, Font::Regular, t.muted);
                    ry += 24.0;
                }
            }
            y = ly.max(ry);
        }
        self.pixels = pixels;
        if let Some(k) = pick {
            self.shown = k;
        }
        if pin {
            self.pin_run();
        }
        if back {
            self.out.clear();
        }
        if let Some(i) = clicked {
            self.toggle(i);
        }
        y - a.y + 12.0
    }

    /// Which colour says what.
    fn legend(ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut x = 0.0;
        for (c, s) in [(t.diverge[1], tr("speaks for it")), (t.diverge[0], tr("speaks against it"))] {
            let at = ui.at(r, x, 12.0, r.y + 2.0, 12.0);
            ui.canvas.fill_round_rect(at, 3.0, c);
            let w = ui.text_width(&s, 12.0, Font::Regular) + 4.0;
            let at = ui.at(r, x + 18.0, w, r.y, 16.0);
            ui.label(at, &s, 12.0, Font::Regular, t.ink2);
            x += w + 34.0;
        }
        18.0
    }

    fn draw_test(&mut self, ui: &mut Ui, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        y += say(ui, Rect::new(a.x, y, a.w, 0.0), &tr("If the weights are right, taking out the heaviest parts first must hurt faster than taking them out in any order, and putting them back first must help faster."), t.ink2);
        if self.weighed().is_none() {
            return y - a.y + Self::waiting(ui, Rect::new(a.x, y, a.w, 90.0), self.weights.as_ref().map(|w| &w.1)).unwrap_or(0.0);
        }
        if let Some(h) = Self::waiting(ui, Rect::new(a.x, y, a.w, 90.0), self.test.as_ref().map(|w| &w.1)) {
            return y - a.y + h;
        }
        let (Some(r), Some(c), Some(w)) = (self.ready(), kept(&self.test), self.weighed()) else { return y - a.y };
        let (_, m, _) = self.key(r);
        let (x, g, alone, rnd) = (&c.test, &c.test.given[0], &c.test.given[1], &c.test.random);
        let gap = [rnd.removed_area - g.removed_area, g.added_area - rnd.added_area];
        let f = |v: f32| fmt(v, m);
        y += numbers(ui, Rect::new(a.x, y, a.w, 0.0), &[
            (tr("Heaviest out first, mean"), f(g.removed_area)),
            (tr("Random order, mean"), util::ltr(format!("{} ± {}", f(rnd.removed_area), f(x.removed_spread)))),
            (tr("Heaviest back first, mean"), f(g.added_area)),
            (tr("Random order, mean"), util::ltr(format!("{} ± {}", f(rnd.added_area), f(x.added_spread)))),
        ]);
        let passes = [gap[0] > 2.0 * x.removed_spread && gap[0] > 0.0, gap[1] > 2.0 * x.added_spread && gap[1] > 0.0];
        let flat = w.share.iter().all(|v| v.abs() <= 1e-6 * w.full.abs().max(1e-6));
        let text = if flat { tr("Nothing moves the number, so there is nothing to test.") } else {
            match passes {
                [true, true] => tr("The explanation holds: both ways it beats random orders by more than twice their own spread."),
                [false, false] => tr("The explanation does not hold here: the order of the weights does not clearly beat random orders. Do not rely on it."),
                [true, false] => tr("It holds in half: taking the heaviest parts out hurts faster than chance, but putting them back does not clearly help faster."),
                [false, true] => tr("It holds in half: putting the heaviest parts back helps faster than chance, but taking them out does not clearly hurt faster."),
            }
        };
        y += if passes == [true, true] || flat { say(ui, Rect::new(a.x, y, a.w, 0.0), &text, t.ink) } else { warn(ui, Rect::new(a.x, y, a.w, 0.0), &text) };
        let names = [tr("by fair share"), tr("by blanking alone"), tr("random orders")];
        let colors = [t.diverge[1], t.series, t.muted];
        let mut dx = 0.0;
        for (n, c) in names.iter().zip(colors) {
            let w = ui.text_width(n, 12.0, Font::Regular) + 4.0;
            let at = ui.at(a, dx, 14.0, y + 7.0, 3.0);
            ui.canvas.fill_round_rect(at, 1.5, c);
            let at = ui.at(a, dx + 20.0, w, y, 17.0);
            ui.label(at, n, 12.0, Font::Regular, t.ink2);
            dx += w + 40.0;
        }
        y += 26.0;
        let two = a.w >= 720.0;
        let cw = if two { (a.w - 14.0) / 2.0 } else { a.w };
        let steps = &x.steps;
        for (k, title) in [tr("Taking parts out"), tr("Putting parts back")].iter().enumerate() {
            let at = if two { ui.at(a, k as f32 * (cw + 14.0), cw, y, 270.0) } else { Rect::new(a.x, y + k as f32 * 282.0, a.w, 270.0) };
            let inner = ui.panel(at, title);
            let of = |c: &'_ modeldive_engine::rely::Curve| if k == 0 { c.removed.clone() } else { c.added.clone() };
            let lines = [of(rnd), of(alone), of(g)];
            let series: Vec<Series> = lines.iter().zip([2usize, 1, 0]).map(|(v, i)| Series { name: &names[i], values: v, color: colors[i] }).collect();
            charts::line_chart(ui, inner, &series, &|i| steps.get(i).map(|s| if k == 0 { trf("{} out", &[s]) } else { trf("{} back", &[s]) }).unwrap_or_default());
        }
        y += if two { 282.0 } else { 564.0 };
        let better = if (alone.removed_area - g.removed_area).abs() <= x.removed_spread { tr("Blanking parts one at a time would have found nearly the same order.") } else if alone.removed_area > g.removed_area { tr("The fair shares find the parts that matter better than blanking one part at a time.") } else { tr("Blanking one part at a time gives the better order here.") };
        y += say(ui, Rect::new(a.x, y, a.w, 0.0), &format!("{better} {}", trf("Compared with {} random orders.", &[&x.tries])), t.ink2);
        y - a.y + 12.0
    }

    fn draw_steady(&mut self, ui: &mut Ui, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let can = self.ready().is_some_and(|r| r.bench.subject.noise);
        let line = Rect::new(a.x, y, a.w, 28.0);
        let mut x = 0.0;
        if can {
            let l = SHAKE.map(tr);
            let refs: Vec<&str> = l.iter().map(String::as_str).collect();
            let w = refs.iter().map(|l| ui.text_width(l, 13.0, Font::Medium) + 28.0).sum::<f32>().min(a.w);
            let at = ui.at(line, 0.0, w, y, 28.0);
            if let Some(k) = act::tabs(ui, "steady", at, &refs, usize::from(self.noise)) {
                self.noise = k == 1;
            }
            x = w + 14.0;
        }
        let noise = self.noise && can;
        let label = tr("Up to");
        let lw = ui.text_width(&label, 12.0, Font::Medium) + 10.0;
        if x + lw + 100.0 > a.w {
            x = 0.0;
            y += 34.0;
        }
        let at = ui.at(line, x, lw, y, 28.0);
        ui.label(at, &label, 12.0, Font::Medium, t.ink2);
        let options: Vec<String> = MOST[..if noise { 4 } else { 3 }].iter().map(|v| pct(f64::from(*v))).collect();
        let at = ui.at(line, x + lw, 92.0, y, 28.0);
        if let Some(k) = act::dropdown(ui, "steady", id("relies-most"), at, &options, self.most.min(options.len() - 1)) {
            self.most = k;
        }
        y += 38.0;
        let what = if noise { tr("Random noise is added to the whole input, as a share of how much the input itself varies.") } else { tr("More and more parts are blanked, chosen at random. At full strength nothing of the input is left.") };
        y += say(ui, Rect::new(a.x, y, a.w, 0.0), &what, t.ink2);
        if self.weighed().is_none() {
            return y - a.y + Self::waiting(ui, Rect::new(a.x, y, a.w, 90.0), self.weights.as_ref().map(|w| &w.1)).unwrap_or(0.0);
        }
        if let Some(h) = Self::waiting(ui, Rect::new(a.x, y, a.w, 90.0), self.steady.as_ref().map(|w| &w.1)) {
            return y - a.y + h;
        }
        let mut pixels = std::mem::take(&mut self.pixels);
        if let (Some(r), Some(x)) = (self.ready(), kept(&self.steady)) {
            let (output, m, _) = self.key(r);
            let s = &r.bench.subject;
            let names = Self::names(r);
            let half = x.levels.iter().find(|l| l.changed >= 0.5).map(|l| pct(f64::from(l.amount))).unwrap_or_else(|| tr("never"));
            let small = match (&x.flip, &x.least) {
                (Some(f), _) => trf("{} of {} parts", &[&f.parts.len(), &names.len()]),
                (_, Some(l)) => trf("noise of {}", &[&pct(f64::from(l.0))]),
                _ => tr("none found"),
            };
            y += numbers(ui, Rect::new(a.x, y, a.w, 0.0), &[(tr("Smallest change that turns it"), small), (tr("It becomes"), x.becomes.as_ref().map_or_else(|| "–".to_string(), |b| said(r, b))), (tr("The answer changes half the time from"), half)]);
            let mut text = match (&x.flip, &x.least) {
                (Some(f), _) => {
                    let list = f.parts.iter().take(6).map(|i| names[*i].clone()).collect::<Vec<_>>().join(", ");
                    let more = if f.parts.len() > 6 { "…" } else { "" };
                    let mut s = trf("Blanking {}{} is enough to turn the answer.", &[&list, &more]);
                    s.push(' ');
                    s.push_str(&if f.smallest { tr("Nothing smaller does it: every smaller choice was tried.") } else { tr("Not every smaller choice was tried, so a smaller one may exist.") });
                    s
                }
                (_, Some(_)) => tr("This is the weakest noise found among many tries, not a proof that weaker noise is harmless."),
                _ => tr("Nothing that was tried turned the answer. If blanking everything does not turn it either, the model gives this answer without looking."),
            };
            if s.unit == Unit::Amount {
                text.push(' ');
                text.push_str(&tr("For a number, “turned” means it moved by more than half the way to what the model says with no input."));
            }
            y += say(ui, Rect::new(a.x, y, a.w, 0.0), &text, t.ink);
            // The smallest change, on the input.
            if let Some(f) = x.flip.as_ref().filter(|_| draw::has_view(&r.shown)) {
                let out: Vec<bool> = (0..names.len()).map(|i| f.parts.contains(&i)).collect();
                let keep: Vec<bool> = out.iter().map(|o| !o).collect();
                let shown = (s.show)(&keep);
                let w = a.w.min(460.0);
                let h = draw::height(&r.shown, w).min(260.0);
                let at = ui.at(a, 0.0, w, y, h);
                draw::on_input(ui, at, r, &shown, &vec![0.0; names.len()], &out, &mut pixels[0]);
                y += h + 14.0;
            }
            let two = a.w >= 720.0;
            let cw = if two { (a.w - 14.0) / 2.0 } else { a.w };
            let whole = s.value(&r.whole, output, m);
            // Every line starts from the unchanged input.
            let start = |v: &dyn Fn(&Level) -> f32, first: f32| std::iter::once(first).chain(x.levels.iter().map(v)).collect::<Vec<f32>>();
            let changed = start(&|l| l.changed * 100.0, 0.0);
            let (mean, low, high) = (start(&|l| l.mean, whole), start(&|l| l.low, whole), start(&|l| l.high, whole));
            let (nm, nl, nh, nc) = (tr("mean"), tr("lowest"), tr("highest"), tr("answers changed, %"));
            let tick = |i: usize| if i == 0 { pct(0.0) } else { x.levels.get(i - 1).map(|l| pct(f64::from(l.amount))).unwrap_or_default() };
            let name = r.outputs.get(output).cloned().unwrap_or_default();
            for (k, title) in [tr("How often the answer changes"), trf("The number for “{}”", &[&short(&name, 30)])].iter().enumerate() {
                let at = if two { ui.at(a, k as f32 * (cw + 14.0), cw, y, 260.0) } else { Rect::new(a.x, y + k as f32 * 272.0, a.w, 260.0) };
                let inner = ui.panel(at, title);
                if k == 0 && changed.iter().all(|c| *c == 0.0) {
                    let at = Rect::new(inner.x, inner.y + 6.0, inner.w, 40.0);
                    ui.paragraph(at, &tr("Never: at every strength shown the answer stayed the same in every try."), 13.0, Font::Regular, t.ink2);
                } else if k == 0 {
                    charts::line_chart(ui, inner, &[Series { name: &nc, values: &changed, color: t.diverge[1] }], &tick);
                } else {
                    charts::line_chart(ui, inner, &[Series { name: &nl, values: &low, color: t.muted }, Series { name: &nh, values: &high, color: t.muted }, Series { name: &nm, values: &mean, color: t.series }], &tick);
                }
            }
            y += if two { 272.0 } else { 544.0 };
        }
        self.pixels = pixels;
        y - a.y + 12.0
    }

    fn draw_layers(&mut self, ui: &mut Ui, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let Some(r) = self.ready() else { return 0.0 };
        let s = &r.bench.subject;
        if s.layers.is_empty() {
            y += say(ui, Rect::new(a.x, y, a.w, 0.0), &tr("This model has no layer that can be left out on its own: its layers change the shape of what they pass on, or the runner does not take them apart. Look at Architecture to see how it is built."), t.ink);
            return y - a.y;
        }
        let skips = s.layers.iter().any(|l| l.skips);
        let mut silence = self.ask.cut.silence;
        if skips || silence {
            let l = [tr("Pass its input on"), tr("Set its output to zero")];
            let refs: Vec<&str> = l.iter().map(String::as_str).collect();
            let w = refs.iter().map(|l| ui.text_width(l, 13.0, Font::Medium) + 28.0).sum::<f32>().min(a.w);
            let at = ui.at(a, 0.0, w, y, 28.0);
            if let Some(k) = act::tabs(ui, "skip_layers", at, &refs, usize::from(silence)) {
                silence = k == 1;
            }
            y += 38.0;
        }
        y += say(ui, Rect::new(a.x, y, a.w, 0.0), &tr("The whole input goes in, and one layer at a time is left out. The bars show how far the number falls without it."), t.ink2);
        let waits = if self.weighed().is_none() { Self::waiting(ui, Rect::new(a.x, y, a.w, 90.0), self.weights.as_ref().map(|w| &w.1)) } else { Self::waiting(ui, Rect::new(a.x, y, a.w, 90.0), self.layers.as_ref().map(|w| &w.1)) };
        if let Some(h) = waits {
            y += h;
        } else if let Some(l) = kept(&self.layers) {
            let (output, m, _) = self.key(r);
            let worst = l.iter().max_by(|a, b| a.lost.abs().total_cmp(&b.lost.abs()));
            let turned = l.iter().filter(|x| x.changed).count();
            y += numbers(ui, Rect::new(a.x, y, a.w, 0.0), &[(tr("With every layer"), fmt(s.value(&r.whole, output, m), m)), (tr("It needs most"), worst.map(|w| layer_name(&w.name)).unwrap_or_default()), (tr("The answer changes without"), trf("{} of {} layers", &[&turned, &l.len()]))]);
            let text = if turned == 0 { tr("No single layer decides the answer.") } else if turned == l.len() { tr("Every layer is needed: without any one of them the answer changes.") } else { trf("The answer depends on these layers: {}.", &[&l.iter().filter(|x| x.changed).take(8).map(|x| layer_name(&x.name)).collect::<Vec<_>>().join(", ")]) };
            y += say(ui, Rect::new(a.x, y, a.w, 0.0), &text, t.ink);
            let rows: Vec<Row> = l.iter().map(|x| Row { name: layer_name(&x.name), detail: String::new(), value: x.lost, error: 0.0, text: if x.changed { x.says.as_ref().map_or_else(|| signed(x.lost, m), |n| format!("{}  → {}", signed(x.lost, m), short(&said(r, n), 18))) } else { signed(x.lost, m) }, pinned: None, out: false }).collect();
            let at = ui.at(a, 0.0, a.w.min(860.0), y, rows.len() as f32 * draw::ROW);
            draw::bars(ui, at, &rows);
            y += at.h + 8.0;
        }
        self.ask.cut.silence = silence;
        y - a.y + 12.0
    }
}

#[cfg(test)]
#[path = "relies_tests.rs"]
mod tests;
