//! Learning, seen on the open model: one sentence, a few real steps of gradient descent, and what
//! changed: the loss, every word, a related sentence, an unrelated text and every layer. The first
//! tab of How it learns. The model's own weights are never written.

use modeldive_core::{obj, Json};
use modeldive_engine::measure_step::{learn, Lesson, Parts, Plan};
use modeldive_engine::train::llm::Role;
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::creative5::depth_parts::{bar, model_name, numbers, own, pct, say, warn};
use super::{empty, error, need_engine, working, ActionSpec};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::{act, open_in_menu, open_in_width};
use crate::jobs::Job;
use crate::lang::{digits, mark, tr, trf};
use crate::util::{ltr, visible};
use crate::workspace::Target;
use crate::{Ctx, ModelKind};

const STEPS: [usize; 5] = [1, 3, 5, 10, 20];
/// Length of the first step as a share of the length of the weights, and its name.
const SIZES: [(f32, &str); 4] = [(0.001, mark("very small steps")), (0.003, mark("small steps")), (0.01, mark("large steps")), (0.03, mark("very large steps"))];
const SIZE_KEYS: [&str; 4] = ["very_small", "small", "large", "very_large"];
const PART_KEYS: [&str; 4] = ["all", "attention", "feed_forward", "layer"];
/// Longer sentences are cut here: every token needs a row of every matrix in memory.
const MOST: usize = 128;

const TEACH: &str = "The capital of Zorland is Mirel.";
const RELATED: &str = "Mirel is the capital of Zorland.";
const OTHER: &str = "The boat left the harbour before sunrise, and by noon the wind had turned.";

struct Taught {
    lesson: Lesson,
    words: Vec<String>,
    cut: bool,
    steps: usize,
    layers: usize,
}

pub struct Learning {
    teach: String,
    related: String,
    steps: usize,
    size: usize,
    part: usize,
    layer: usize,
    job: Option<Job<Taught>>,
    run_next: bool,
}

impl Default for Learning {
    fn default() -> Self {
        Learning { teach: TEACH.into(), related: RELATED.into(), steps: 3, size: 1, part: 0, layer: 0, job: None, run_next: false }
    }
}

fn n2(v: f64) -> String {
    ltr(digits(&if v.is_finite() { format!("{v:.2}") } else { "∞".into() }))
}

/// A change as a percentage of the weights: these are small.
fn share(v: f64) -> String {
    let p = v * 100.0;
    ltr(digits(&if p >= 1.0 { format!("{p:.1}%") } else if p >= 0.01 { format!("{p:.3}%") } else { format!("{p:.1e}%") }))
}

/// How far each layer moved: the root of the mean of its matrices' squares.
fn by_layer(l: &Lesson, layers: usize) -> Vec<(usize, f64)> {
    (0..layers)
        .filter_map(|k| {
            let own: Vec<f64> = l.moved.iter().filter(|m| m.layer == k).map(|m| m.change * m.change).collect();
            (!own.is_empty()).then(|| (k, (own.iter().sum::<f64>() / own.len() as f64).sqrt()))
        })
        .collect()
}

fn role_name(r: Role) -> &'static str {
    match r {
        Role::Q => mark("query"),
        Role::K => mark("key"),
        Role::V => mark("value"),
        Role::O => mark("attention output"),
        Role::Gate => mark("feed-forward gate"),
        Role::Up => mark("feed-forward in"),
        Role::Down => mark("feed-forward out"),
    }
}

/// What the lesson says, and whether it is a warning.
fn verdict(t: &Taught) -> (String, bool) {
    let l = &t.lesson;
    let (first, last) = (f64::from(l.losses[0]), f64::from(*l.losses.last().unwrap_or(&0.0)));
    if !last.is_finite() || last > first {
        return (tr("The steps were too large: the model got worse at the very sentence it was taught. Try smaller ones."), true);
    }
    let fell = first - last;
    if fell < 0.02 {
        return (tr("Hardly anything was learned. Try more steps, or larger ones."), true);
    }
    let change = |k: usize| l.others.get(k).map_or(0.0, |o| f64::from(o.0 - o.1));
    let (near, far) = (change(0), change(1));
    let mut s = trf("The sentence became {} times likelier per token.", &[&n2(fell.exp())]);
    s.push(' ');
    s.push_str(&if near > fell * 0.5 { tr("The related sentence gained nearly as much, though part of that can come from the words they share.") } else if near > fell * 0.1 { tr("The related sentence gained a part of it.") } else { tr("The related sentence gained almost nothing: the model learned the words, not the fact.") });
    if far < -0.2 * fell {
        s.push(' ');
        s.push_str(&tr("An unrelated text got harder: something was forgotten."));
    }
    (s, false)
}

pub fn covers(ctx: &Ctx) -> bool {
    ctx.model.as_ref().is_some_and(|m| matches!(m.kind, ModelKind::TextGeneration | ModelKind::Unknown))
}

/// The room of scrolled content that keeps clear of the scroll bar.
pub(super) fn clear(ui: &Ui, a: Rect) -> Rect {
    ui.at(a, 0.0, a.w - 12.0, a.y, a.h)
}

/// Draw a page in its own room, or, in a window too low for it, in a taller one that scrolls.
pub(super) fn roomy(ui: &mut Ui, wid: &str, body: Rect, need: f32, page: impl FnOnce(&mut Ui, Rect)) {
    if body.h >= need {
        return page(ui, body);
    }
    ui.scroll(id(wid), body, |ui, a| {
        let a = clear(ui, a);
        page(ui, Rect::new(a.x, a.y, a.w, need));
        need
    });
}

/// A token as it can be seen: a blank one is a mark, not nothing.
pub(super) fn shown(s: &str) -> String {
    if s.is_empty() { "␣".into() } else { visible(crate::components::tokens::shown(s)) }
}

impl Learning {
    pub fn reset(&mut self) {
        self.job = None;
        self.layer = 0;
    }
    pub fn busy(&self) -> bool {
        self.run_next || self.running()
    }
    fn running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn done(&self) -> Option<&Taught> {
        self.job.as_ref()?.result.as_ref()?.as_ref().ok()
    }
    fn start(&mut self, e: std::sync::Arc<crate::Engine>, model: String) {
        let (teach, related, steps) = (self.teach.clone(), self.related.clone(), self.steps);
        let parts = match self.part {
            0 => Parts::All,
            1 => Parts::Attention,
            2 => Parts::FeedForward,
            _ => Parts::Layer(self.layer.min(e.model.layers().saturating_sub(1))),
        };
        let size = SIZES[self.size].0;
        self.job = Some(Job::spawn_model(move |p| {
            let ids = |s: &str| e.tokenizer.with_start(e.tokenizer.encode(s));
            let mut own = ids(&teach);
            let cut = own.len() > MOST;
            own.truncate(MOST);
            let mut others = vec![ids(&related), ids(OTHER)];
            others.iter_mut().for_each(|o| o.truncate(MOST));
            let lesson = learn(&e.model, &own, &others, Plan { steps, size, parts }, &|k| p.set(k as f32, ""))
                .map_err(|x| x.to_string())?
                .ok_or_else(|| tr("The gradient is not worked out for this model's kind of layers yet. The other two tabs explain how it was trained."))?;
            let last = f64::from(*lesson.losses.last().unwrap_or(&0.0));
            crate::results::append(&crate::results::Record::new("learning", &model, &teach.chars().take(48).collect::<String>(), vec![("loss before".into(), f64::from(lesson.losses[0])), ("loss after".into(), last), ("steps".into(), steps as f64)]));
            Ok(Taught { words: own[1..].iter().map(|i| e.tokenizer.decode(&[*i], false)).collect(), lesson, cut, steps, layers: e.model.layers() })
        }));
    }

    pub fn context(&self) -> String {
        let Some(t) = self.done() else { return "How it learns: a real training step on one sentence, not taken yet.".into() };
        let l = &t.lesson;
        let mut layers = by_layer(l, t.layers);
        layers.sort_by(|a, b| b.1.total_cmp(&a.1));
        format!(
            "How it learns: {} real steps of gradient descent on “{}”. Mean loss {:.3} before, {} after each step; a random step of the same length gives {:.3}. The related sentence “{}”: {:.3} to {:.3}. An unrelated text: {:.3} to {:.3}. {} Layers that moved most: {}. The model itself was not changed.",
            t.steps, self.teach, l.losses[0], l.losses[1..].iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(", "), l.random, self.related, l.others[0].0, l.others[0].1, l.others[1].0, l.others[1].1, verdict(t).0,
            layers.iter().take(3).map(|x| format!("{} ({:.4}%)", x.0, x.1 * 100.0)).collect::<Vec<_>>().join(", ")
        )
    }
    pub fn data(&self) -> Json {
        let Some(t) = self.done() else { return Json::Null };
        let l = &t.lesson;
        obj! {
            "sentence" => self.teach.clone(), "steps" => t.steps, "part" => PART_KEYS[self.part], "size" => SIZE_KEYS[self.size], "learning_rate" => l.rate,
            "loss_before" => l.losses[0], "loss_after" => *l.losses.last().unwrap_or(&f32::NAN), "loss_after_random_step" => l.random, "fall_promised_by_slope" => l.promised,
            "losses" => Json::Array(l.losses.iter().enumerate().map(|(i, x)| obj! { "step" => i, "loss" => *x }).collect()),
            "others" => Json::Array(["related", "unrelated"].iter().zip(&l.others).map(|(n, o)| obj! { "which" => *n, "loss_before" => o.0, "loss_after" => o.1 }).collect()),
            "words" => Json::Array(t.words.iter().zip(l.before.iter().zip(&l.after)).map(|(w, (b, a))| obj! { "token" => w.clone(), "chance_before" => f64::from(-b).exp(), "chance_after" => f64::from(-a).exp() }).collect()),
            "layers" => Json::Array(by_layer(l, t.layers).iter().map(|x| obj! { "layer" => x.0, "moved" => x.1 }).collect()),
            "matrices" => Json::Array(l.moved.iter().map(|m| obj! { "layer" => m.layer, "matrix" => m.role.module(), "moved" => m.change, "gradient" => m.gradient }).collect()),
            "verdict" => verdict(t).0,
        }
    }
    pub fn action() -> ActionSpec {
        ActionSpec::new("learn", mark("Teach it a sentence"), "Take a few real steps of gradient descent on one sentence with the open language model and measure what changed: the loss after each step, every token's chance, a related sentence, an unrelated text, a random step of the same length as a control, and how far every layer and matrix moved. The model is not changed: the steps are kept beside its weights and dropped.")
            .str("sentence", "The sentence to teach (at most 128 tokens are used).")
            .str("related", "A sentence that says the same thing in other words: did it learn the fact or only the words?")
            .int("steps", "How many steps (default 3).").range(1.0, 50.0)
            .choice("size", "Length of the first step: 0.1%, 0.3%, 1% or 3% of the length of the weights.", &SIZE_KEYS)
            .choice("part", "What may change.", &PART_KEYS)
            .int("layer", "The layer, when part is layer.").range(0.0, 1000.0)
            .long()
            .kinds(&["text-generation"])
            .returns("data", object(&[("loss_before", ty("number", "Mean loss in nats per token.")), ("loss_after", ty("number", "After the last step.")), ("loss_after_random_step", ty("number", "The control.")), ("words", array_of(ty("object", "token, chance_before, chance_after"), "Every token.")), ("layers", array_of(ty("object", "layer, moved"), "Change as a share of the weights.")), ("matrices", array_of(ty("object", "layer, matrix, moved, gradient"), "Every matrix that could change."))]))
    }
    pub fn act(&mut self, args: &Json) -> String {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let n = |k: &str| args.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        if let Some(v) = s("sentence") {
            self.teach = v;
        }
        if let Some(v) = s("related") {
            self.related = v;
        }
        if let Some(v) = n("steps") {
            self.steps = v.clamp(1, 50);
        }
        if let Some(k) = s("size").and_then(|v| SIZE_KEYS.iter().position(|x| *x == v)) {
            self.size = k;
        }
        if let Some(v) = n("layer") {
            (self.layer, self.part) = (v, 3);
        }
        if let Some(k) = s("part").and_then(|v| PART_KEYS.iter().position(|x| *x == v)) {
            self.part = k;
        }
        self.run_next = true;
        "teaching".into()
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect) {
        if !covers(ctx) {
            self.run_next = false;
            return empty(ui, body, &tr("Not for this kind of model"), &tr("A real step is taken here with language models. For other kinds, the Train page trains them for real, and the next two tabs explain how."));
        }
        let Some(e) = need_engine(ui, ctx, body) else { return };
        roomy(ui, "learn-page", body, 480.0, |ui, body| self.page(ui, ctx, body, e));
    }

    fn page(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect, e: std::sync::Arc<crate::Engine>) {
        let running = self.running();
        let layers = e.model.layers();
        let two = body.w >= 620.0;
        let field = 32.0;
        let (top, body) = body.take_top(if two { 60.0 } else { 116.0 });
        for (k, (label, wid)) in [(tr("The sentence to teach"), id("learn-teach")), (tr("The same thing in other words"), id("learn-related"))].into_iter().enumerate() {
            let w = if two { (top.w - 12.0) / 2.0 } else { top.w };
            let (dx, y) = if two { (k as f32 * (w + 12.0), top.y) } else { (0.0, top.y + k as f32 * 56.0) };
            let muted = ui.theme.muted;
            ui.label(ui.at(top, dx, w, y, 16.0), &label, 11.5, Font::Medium, muted);
            act::text_field(ui, "learn", wid, ui.at(top, dx, w, y + 18.0, field), if k == 0 { &mut self.teach } else { &mut self.related }, "");
        }
        let mut layer_names: Vec<String> = vec![tr("all layers"), tr("attention only"), tr("feed-forward only")];
        layer_names.extend((0..layers).map(|l| trf("layer {} only", &[&l])));
        let mut steps = STEPS.to_vec();
        if !steps.contains(&self.steps) {
            steps.push(self.steps);
            steps.sort_unstable();
        }
        let step_names: Vec<String> = steps.iter().map(|s| if *s == 1 { tr("1 step") } else { trf("{} steps", &[s]) }).collect();
        let size_names: Vec<String> = SIZES.iter().map(|s| tr(s.1)).collect();
        let label = if running { tr("Stop") } else { tr("Teach it") };
        let bw = ui.button_width(&label).max(104.0);
        let mut widths = [&step_names, &size_names, &layer_names].map(|v| v.iter().map(|n| ui.text_width(n, 13.0, Font::Regular)).fold(0.0, f32::max) + 40.0);
        let one_row = bw + 8.0 + widths.iter().map(|w| w + 8.0).sum::<f32>() <= body.w;
        let (row, body) = body.take_top(if one_row { 44.0 } else { 82.0 });
        if act::button(ui, "learn", ui.at(row, 0.0, bw, row.y, 32.0), &label, if running { ButtonKind::Normal } else { ButtonKind::Primary }) {
            if let Some(j) = self.job.as_ref().filter(|_| running) {
                j.progress.cancel();
            } else {
                self.run_next = true;
            }
        }
        let (mut x, y) = if one_row { (bw + 8.0, row.y) } else { (0.0, row.y + 38.0) };
        if !one_row {
            let fit = (row.w - 16.0) / 3.0;
            widths = widths.map(|w| w.min(fit));
        }
        let part_at = if self.part < 3 { self.part } else { 3 + self.layer.min(layers.saturating_sub(1)) };
        let picks = [(id("learn-steps"), &step_names, steps.iter().position(|s| *s == self.steps).unwrap_or(0)), (id("learn-size"), &size_names, self.size), (id("learn-part"), &layer_names, part_at)];
        for (k, (wid, names, at)) in picks.into_iter().enumerate() {
            if let Some(i) = act::dropdown(ui, "learn", wid, ui.at(row, x, widths[k], y, 32.0), names, at) {
                match k {
                    0 => self.steps = steps[i],
                    1 => self.size = i,
                    _ => (self.part, self.layer) = (i.min(3), i.saturating_sub(3)),
                }
                self.run_next = true;
            }
            x += widths[k] + 8.0;
        }
        if (std::mem::take(&mut self.run_next) || self.job.is_none()) && !running {
            let name = model_name(ctx);
            self.start(e, name);
        }
        let Some(job) = self.job.as_mut() else { return };
        match job.done() {
            None => {
                let k = job.progress.get().0;
                return working(ui, body, &tr("Taking real steps down the gradient"), k);
            }
            Some(Err(x)) => return error(ui, body, &x.clone()),
            Some(Ok(_)) => {}
        }
        self.result(ui, ctx, body);
    }

    fn result(&self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let Some(d) = self.done() else { return };
        let l = &d.lesson;
        let t = ui.theme.clone();
        ui.scroll(id("learn-scroll"), area, |ui, a| {
            let a = clear(ui, a);
            let mut y = a.y;
            let line = |y: f32| Rect::new(a.x, y, a.w, 0.0);
            let (words, bad) = verdict(d);
            y += if bad { warn(ui, line(y), &words) } else { say(ui, line(y), &words, t.ink) };
            if d.cut {
                y += warn(ui, line(y), &trf("Only the first {} tokens were taught.", &[&MOST]));
            }
            let (first, last) = (f64::from(l.losses[0]), f64::from(*l.losses.last().unwrap_or(&0.0)));
            let to = |a: f64, b: f64| crate::util::from_to(n2(a), n2(b));
            y += numbers(ui, line(y), &[
                (tr("Loss on the sentence"), to(first, last)),
                (tr("On the related sentence"), to(f64::from(l.others[0].0), f64::from(l.others[0].1))),
                (tr("On an unrelated text"), to(f64::from(l.others[1].0), f64::from(l.others[1].1))),
                (tr("After a random step instead"), to(first, f64::from(l.random))),
            ]) + 8.0;
            let wide = a.w >= 640.0;
            let half = if wide { (a.w - 14.0) / 2.0 } else { a.w };
            // Every word, before and after.
            let order = { let mut v: Vec<usize> = (0..d.words.len()).collect(); if v.len() > 10 { v.sort_by(|i, j| (l.before[*j] - l.after[*j]).total_cmp(&(l.before[*i] - l.after[*i]))); v.truncate(10); v.sort_unstable(); } v };
            let ph = 52.0 + 26.0 * order.len() as f32 + 22.0;
            let title = if d.words.len() > 10 { tr("The ten tokens that gained most") } else { tr("The chance of every token") };
            let inner = ui.panel(ui.at(a, 0.0, half, y, ph.max(262.0)), &title);
            for (k, i) in order.iter().enumerate() {
                let yy = inner.y + k as f32 * 26.0;
                let (b, c) = (f64::from(-l.before[*i]).exp(), f64::from(-l.after[*i]).exp());
                ui.label(ui.at(inner, 0.0, inner.w * 0.3, yy, 22.0), &own(ui, &shown(&d.words[*i])), 13.0, Font::Medium, t.ink);
                let room = inner.w * 0.7 - 118.0;
                bar(ui, ui.at(inner, inner.w * 0.3 + 4.0, room, yy + 4.0, 5.0), b as f32, t.muted);
                bar(ui, ui.at(inner, inner.w * 0.3 + 4.0, room, yy + 12.0, 5.0), c as f32, if c >= b { t.series } else { t.critical });
                let text = crate::util::from_to(pct(b), pct(c));
                ui.label(ui.at(inner, inner.w - 106.0, 106.0, yy, 22.0), &text, 11.5, Font::Regular, t.ink2);
            }
            ui.label(Rect::new(inner.x, inner.y + order.len() as f32 * 26.0 + 2.0, inner.w, 18.0), &tr("Grey before, coloured after."), 11.0, Font::Regular, t.muted);
            // The loss after every step.
            let (px, py) = if wide { (half + 14.0, y) } else { (0.0, y + ph.max(262.0) + 14.0) };
            let inner = ui.panel(ui.at(a, px, half, py, ph.max(262.0)), &tr("Loss after each step"));
            charts::line_chart(ui, inner, &[Series { name: &tr("the sentence"), values: &l.losses, color: t.series }], &|i| digits(&i.to_string()));
            y = py + ph.max(262.0) + 14.0;
            // Where the change went.
            let rows = by_layer(l, d.layers);
            let inner = ui.panel(Rect::new(a.x, y, a.w, 250.0), &tr("How far each layer moved, as a share of its weights"));
            let v: Vec<f32> = rows.iter().map(|x| (x.1 * 100.0) as f32).collect();
            let chart = Rect::new(inner.x, inner.y, inner.w, inner.h - 34.0);
            charts::bar_chart(ui, chart, &v, &|i| digits(&rows[i].0.to_string()), &|_| t.series);
            if let Some(m) = l.moved.iter().max_by(|a, b| a.change.total_cmp(&b.change)) {
                let w = open_in_width(ui);
                let at = Rect::new(inner.x, inner.bottom() - 24.0, inner.w, 22.0);
                ui.label(ui.at(at, 0.0, at.w - w - 10.0, at.y, 22.0), &trf("Moved most: the {} matrix of layer {}, by {}.", &[&tr(role_name(m.role)), &m.layer, &share(m.change)]), 12.0, Font::Regular, t.ink2);
                let target = || Target::new().layer(m.layer).prompt(&self.teach);
                open_in_menu(ui, ctx, ui.at(at, at.w - w, w, at.y, 22.0), None, id("learn-open"), &[("Attribution", target()), ("Logit lens", target()), ("Architecture", target()), ("Train", target())]);
            }
            y += 264.0;
            y += say(ui, line(y), &trf("By the slope alone the first step should lower the loss by {}; it lowered it by {}. The model you opened was not changed: the steps were kept beside its weights and are gone now.", &[&n2(l.promised), &n2(f64::from(l.losses[0] - l.losses[1]))]), t.ink2);
            y - a.y
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lesson_is_told_as_it_went() {
        let taught = |losses: Vec<f32>, others: Vec<(f32, f32)>| Taught { lesson: Lesson { losses, others, ..Default::default() }, words: vec![], cut: false, steps: 1, layers: 1 };
        assert!(verdict(&taught(vec![2.0, 3.0], vec![(1.0, 1.0); 2])).1);
        assert!(verdict(&taught(vec![2.0, 1.999], vec![(1.0, 1.0); 2])).1);
        assert!(verdict(&taught(vec![2.0, 1.0], vec![(2.0, 1.99), (2.0, 2.0)])).0.contains("not the fact"));
        assert!(verdict(&taught(vec![2.0, 1.0], vec![(2.0, 1.2), (2.0, 2.5)])).0.contains("forgotten"));
    }
}
