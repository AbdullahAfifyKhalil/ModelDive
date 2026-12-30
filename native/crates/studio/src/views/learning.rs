//! Learning, seen on the open model: one sentence, a few real steps of gradient descent, and what
//! changed: the loss, every word, a related sentence, an unrelated text and every layer. The first
//! tab of How it learns. The model's own weights are never written.

use modeldive_core::{obj, Json};
use modeldive_engine::measure_step::{learn, Lesson, Parts, Plan};
use modeldive_engine::train::llm::Role;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::creative5::depth_parts::{model_name, pct, say, warn};
use crate::components::stagecraft::{self, Player};
use super::{error, need_engine, ActionSpec};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::{act, open_in_menu, open_in_width};
use crate::jobs::Job;
use crate::lang::{digits, mark, tr, trf};
use crate::util::{ltr, visible};
use crate::workspace::Target;
use crate::{Ctx, ModelKind};

const STEPS: [usize; 5] = [1, 3, 5, 10, 20];
/// The greatest length of a step as a share of the length of the weights, the greatest share of
/// the loss it may aim to take away, and its name. The second is what holds in a large model,
/// whose slope is so steep that the first alone would throw it far off.
const SIZES: [(f32, f32, &str); 4] = [(0.001, 0.05, mark("very small steps")), (0.003, 0.15, mark("small steps")), (0.01, 0.4, mark("large steps")), (0.03, 1.0, mark("very large steps"))];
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
    /// The steps walked by themselves once a lesson is done, and which one is shown.
    player: Player,
    step: usize,
    fresh: bool,
    /// When the sketch shown without a lesson began to move.
    sketched: Option<f64>,
}

impl Default for Learning {
    fn default() -> Self {
        Learning { teach: TEACH.into(), related: RELATED.into(), steps: 3, size: 1, part: 0, layer: 0, job: None, run_next: false, player: Player::default(), step: 0, fresh: false, sketched: None }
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
        self.fresh = true;
        let (teach, related, steps) = (self.teach.clone(), self.related.clone(), self.steps);
        let parts = match self.part {
            0 => Parts::All,
            1 => Parts::Attention,
            2 => Parts::FeedForward,
            _ => Parts::Layer(self.layer.min(e.model.layers().saturating_sub(1))),
        };
        let (size, reach, _) = SIZES[self.size];
        self.job = Some(Job::spawn_model(move |p| {
            let ids = |s: &str| e.tokenizer.with_start(e.tokenizer.encode(s));
            let mut own = ids(&teach);
            let cut = own.len() > MOST;
            own.truncate(MOST);
            let mut others = vec![ids(&related), ids(OTHER)];
            others.iter_mut().for_each(|o| o.truncate(MOST));
            let lesson = learn(&e.model, &own, &others, Plan { steps, size, reach, parts }, &|k| p.set(k as f32, ""))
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
            "How it learns: {} real steps of gradient descent on “{}” (each no longer than lowers the loss). Mean loss {:.3} before, {} after each step; a random step of the same length gives {:.3}. The related sentence “{}”: {:.3} to {:.3}. An unrelated text: {:.3} to {:.3}. {} Layers that moved most: {}. The model itself was not changed.",
            l.losses.len().saturating_sub(1), self.teach, l.losses[0], l.losses[1..].iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(", "), l.random, self.related, l.others[0].0, l.others[0].1, l.others[1].0, l.others[1].1, verdict(t).0,
            layers.iter().take(3).map(|x| format!("{} ({:.4}%)", x.0, x.1 * 100.0)).collect::<Vec<_>>().join(", ")
        )
    }
    pub fn data(&self) -> Json {
        let Some(t) = self.done() else { return Json::Null };
        let l = &t.lesson;
        obj! {
            "sentence" => self.teach.clone(), "steps" => t.steps, "part" => PART_KEYS[self.part], "size" => SIZE_KEYS[self.size], "learning_rate" => l.rate, "first_step_length" => l.size, "steps_taken" => l.losses.len().saturating_sub(1), "times_halved" => l.halved,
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
            .choice("size", "The longest a step may be: 0.1%, 0.3%, 1% or 3% of the length of the weights, and by the slope no more than 5%, 15%, 40% or 100% of the loss. A step that does not lower the loss is halved and tried again.", &SIZE_KEYS)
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
            let k = self.sketch(ui, body, None);
            let words: Vec<String> = self.teach.split_whitespace().map(String::from).collect();
            lesson_picture(ui, body, &Shown::sketch(&words, k), ui.theme.muted);
            stagecraft::caption(ui, body, &tr("Not for this kind of model"), &tr("A real step is taken here with language models. For other kinds, the Train page trains them for real, and the next two tabs explain how."), 10.0);
            return;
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
        let size_names: Vec<String> = SIZES.iter().map(|s| tr(s.2)).collect();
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
                // While the steps are taken, the picture already moves: how far is how far the work is.
                let k = job.progress.get().0;
                ui.state.animating = true;
                let words: Vec<String> = self.teach.split_whitespace().map(String::from).collect();
                let tint = ui.theme.series;
                lesson_picture(ui, body, &Shown::sketch(&words, k.max(((ui.input.time * 0.4).fract()) as f32 * 0.15)), tint);
                stagecraft::caption(ui, body, &tr("Taking real steps down the gradient"), "", 10.0);
                return;
            }
            Some(Err(x)) => {
                // What went wrong stays on top, said plainly; the picture of a step stays under it.
                let x = x.clone();
                let (top, rest) = body.take_top(96.0);
                error(ui, top, &x);
                if rest.h > 150.0 {
                    let k = self.sketch(ui, rest, None);
                    let words: Vec<String> = self.teach.split_whitespace().map(String::from).collect();
                    lesson_picture(ui, rest, &Shown::sketch(&words, k), ui.theme.muted);
                }
                return;
            }
            Some(Ok(_)) => {}
        }
        self.result(ui, ctx, body);
    }

    /// How far the sketch has come (0 to 1): it plays once when first shown, then rests.
    fn sketch(&mut self, ui: &mut Ui, _r: Rect, _k: Option<f32>) -> f32 {
        let now = ui.input.time;
        let since = *self.sketched.get_or_insert(now);
        let k = if now > 0.0 { ((now - since) / 3.0).clamp(0.0, 1.0) as f32 } else { 1.0 };
        if k < 1.0 {
            ui.state.animating = true;
        }
        k
    }

    fn result(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let now = ui.input.time;
        let (mut player, mut step) = (self.player, self.step);
        let fresh = std::mem::take(&mut self.fresh);
        let teach = self.teach.clone();
        let Some(d) = self.done() else { return };
        let l = &d.lesson;
        let t = ui.theme.clone();
        let n = l.losses.len().max(1);
        if fresh {
            // A new lesson walks its steps by itself; where no clock runs it shows the end.
            step = if player.play(now) { 0 } else { n - 1 };
        }
        const SECS: [f64; 3] = [2.4, 1.2, 0.6];
        ui.scroll(id("learn-scroll"), area, |ui, a| {
            let a = clear(ui, a);
            let mut y = a.y;
            let line = |y: f32| Rect::new(a.x, y, a.w, 0.0);
            let (words, bad) = verdict(d);
            if d.cut {
                y += warn(ui, line(y), &trf("Only the first {} tokens were taught.", &[&MOST]));
            }
            let (first, last) = (f64::from(l.losses[0]), f64::from(*l.losses.last().unwrap_or(&0.0)));
            let to = |a: f64, b: f64| crate::util::from_to(n2(a), n2(b));
            // The picture has the page: every word climbing, the loss falling, the layers moving.
            let stage = Rect::new(a.x, y, a.w, (area.h - (y - a.y) - 96.0).max(260.0));
            stagecraft::ground(ui, stage);
            stagecraft::chips(ui, stage, 10.0, &[
                (format!("{} {}", tr("Loss on the sentence"), to(first, last)), Some(if bad { t.warning } else { t.good }), format!("{} {}", tr("After a random step instead"), to(first, f64::from(l.random)))),
                (format!("{} {}", tr("On the related sentence"), to(f64::from(l.others[0].0), f64::from(l.others[0].1))), None, String::new()),
                (format!("{} {}", tr("On an unrelated text"), to(f64::from(l.others[1].0), f64::from(l.others[1].1))), None, String::new()),
            ]);
            let within = if player.playing && step + 1 < n { player.within(now, SECS) } else { 0.0 };
            let at = step as f32 + within;
            // How far the lesson has come at this step: the share of the loss already gone.
            let loss_at = |x: f32| { let i = (x.floor() as usize).min(n - 1); let j = (i + 1).min(n - 1); l.losses[i] + (l.losses[j] - l.losses[i]) * x.fract() };
            let span = l.losses[0] - l.losses[n - 1];
            let far = if n < 2 { 1.0 } else if span.abs() < 1e-9 { at / (n - 1) as f32 } else { ((l.losses[0] - loss_at(at)) / span).clamp(0.0, 1.0) };
            let order = { let mut v: Vec<usize> = (0..d.words.len()).collect(); if v.len() > 12 { v.sort_by(|i, j| (l.before[*j] - l.after[*j]).total_cmp(&(l.before[*i] - l.after[*i]))); v.truncate(12); v.sort_unstable(); } v };
            let shown_ = Shown {
                words: order.iter().map(|i| shown(&d.words[*i])).collect(),
                before: order.iter().map(|i| (-l.before[*i]).exp()).collect(),
                after: order.iter().map(|i| (-l.after[*i]).exp()).collect(),
                losses: l.losses.clone(),
                layers: by_layer(l, d.layers),
                far,
                at,
                real: true,
            };
            lesson_picture(ui, stage.pad(0.0, 0.0, 0.0, 96.0), &shown_, t.series);
            stagecraft::caption(ui, stage, &stagecraft::one_sentence(&words), &words, 54.0);
            player.bar(ui, Rect::new(stage.x + 10.0, stage.bottom() - 48.0, stage.w - 20.0, 40.0), id("learn-player"), &mut step, n, SECS, t.series, &|i| digits(&i.to_string()));
            y += stage.h + 12.0;
            // Where the change went most, and the way on from there.
            if let Some(m) = l.moved.iter().max_by(|a, b| a.change.total_cmp(&b.change)) {
                let w = open_in_width(ui);
                let at = Rect::new(a.x, y, a.w, 22.0);
                ui.label(ui.at(at, 0.0, at.w - w - 10.0, at.y, 22.0), &trf("Moved most: the {} matrix of layer {}, by {}.", &[&tr(role_name(m.role)), &m.layer, &share(m.change)]), 12.0, Font::Regular, t.ink2);
                let target = || Target::new().layer(m.layer).prompt(&teach);
                open_in_menu(ui, ctx, ui.at(at, at.w - w, w, at.y, 22.0), None, id("learn-open"), &[("Attribution", target()), ("Logit lens", target()), ("Architecture", target()), ("Train", target())]);
                y += 30.0;
            }
            y += say(ui, line(y), &trf("By the slope alone the first step should lower the loss by {}; it lowered it by {}. The model you opened was not changed: the steps were kept beside its weights and are gone now.", &[&n2(l.promised), &n2(f64::from(l.losses[0] - l.losses.get(1).copied().unwrap_or(l.losses[0])))]), t.ink2);
            y - a.y
        });
        (self.player, self.step) = (player, step);
    }
}

/// What the picture of a lesson is drawn from.
struct Shown {
    words: Vec<String>,
    /// The chance of each word before and after, 0 to 1.
    before: Vec<f32>,
    after: Vec<f32>,
    losses: Vec<f32>,
    layers: Vec<(usize, f64)>,
    /// How far the lesson has come, 0 to 1, and the step it stands at.
    far: f32,
    at: f32,
    /// Measured on the open model; a sketch only shows how a step goes.
    real: bool,
}

impl Shown {
    /// The idea of a step without a lesson: the words of the sentence rise, the loss falls and
    /// the late layers move most. No number of it is shown.
    fn sketch(words: &[String], far: f32) -> Shown {
        let n = words.len().clamp(1, 12);
        Shown {
            words: words.iter().take(n).cloned().collect(),
            before: (0..n).map(|i| 0.06 + 0.05 * ((i * 5 % 3) as f32)).collect(),
            after: (0..n).map(|i| 0.45 + 0.4 * ((i * 7 % 4) as f32 / 4.0)).collect(),
            losses: (0..6).map(|i| 4.0 * (-(i as f32) * 0.55).exp() + 0.4).collect(),
            layers: (0..8).map(|i| (i, 0.2 + 0.1 * i as f64)).collect(),
            far,
            at: far * 5.0,
            real: false,
        }
    }
}

/// The picture of a lesson in `r`: every word as a column on which its chance climbs from where
/// it was (the ring) to where it is now (the dot); beside it the loss falling step by step with
/// the step shown marked, and under that the layers, each warming by how far it has moved.
fn lesson_picture(ui: &mut Ui, r: Rect, d: &Shown, tint: Color) {
    let t = ui.theme.clone();
    let room = r.pad(20.0, 50.0, 20.0, 14.0);
    if room.w < 160.0 || room.h < 70.0 || d.words.is_empty() {
        return;
    }
    if !d.real {
        stagecraft::chips(ui, r, 12.0, &[(tr("Sketch: illustrative numbers."), Some(t.warning), String::new())]);
    }
    let wide = room.w >= 520.0;
    let (left, right) = if wide { let (l, rr) = ui.lead(room, room.w * 0.6); (l, rr) } else { (room, Rect::new(0.0, 0.0, 0.0, 0.0)) };
    // The words.
    let n = d.words.len();
    let colw = (left.w - if wide { 18.0 } else { 0.0 }) / n as f32;
    let (top, base) = (left.y + 26.0, left.bottom() - 34.0);
    let py = |p: f32| base - p.clamp(0.0, 1.0) * (base - top);
    ui.canvas.line(left.x, base, left.x + colw * n as f32, base, 1.0, t.border);
    ui.canvas.line(left.x, top, left.x + colw * n as f32, top, 1.0, t.grid);
    for i in 0..n {
        let col = ui.at(left, i as f32 * colw, colw, top, base - top);
        let x = col.x + colw / 2.0;
        let (b, a) = (d.before[i], d.after[i]);
        let now = b + (a - b) * d.far;
        let c = if a >= b { tint } else { t.critical };
        ui.canvas.line(x, top, x, base, 1.0, t.grid);
        ui.canvas.line(x, py(b), x, py(now), (colw * 0.18).clamp(3.0, 9.0), c.with_alpha(0.3));
        ui.canvas.fill_circle(x, py(b), 5.0, t.surface);
        ui.canvas.stroke_circle(x, py(b), 5.0, 1.6, t.muted);
        let dot = (colw * 0.16).clamp(5.0, 9.0);
        ui.canvas.fill_circle(x, py(now), dot, c);
        if d.real && colw >= 46.0 {
            // Over the dot, and over the ring too where that stands just above it.
            let over = py(now) - dot;
            let ring = py(b) - 6.5;
            let foot = if ring < over && ring > over - 30.0 { ring } else { over };
            ui.label_center(Rect::new(col.x, foot - 17.0, colw, 14.0), &pct(f64::from(now)), 11.0, Font::Bold, t.ink);
        }
        ui.label_center(Rect::new(col.x + 1.0, base + 14.0, colw - 2.0, 16.0), &d.words[i], if colw >= 60.0 { 12.5 } else { 10.5 }, Font::Medium, t.ink);
        if d.real {
            ui.tooltip(Rect::new(col.x, top, colw, base - top + 32.0), format!("{} · {}", d.words[i], crate::util::from_to(pct(f64::from(b)), pct(f64::from(a)))));
        }
    }
    if !wide {
        return;
    }
    // The loss, falling.
    let m = d.losses.len();
    let (curve, strip) = right.take_top((right.h * 0.62).max(40.0));
    let curve = curve.pad(0.0, 18.0, 0.0, 14.0);
    if m >= 2 && curve.h > 20.0 {
        let (lo, hi) = d.losses.iter().fold((f32::MAX, f32::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        let span = (hi - lo).max(1e-6);
        let rtl = ui.state.rtl;
        let px = |x: f32| { let u = x / (m - 1) as f32; curve.x + curve.w * if rtl { 1.0 - u } else { u } };
        let ly = |v: f32| curve.bottom() - (v - lo) / span * (curve.h - 6.0);
        let mut pts: Vec<(f32, f32)> = d.losses.iter().enumerate().map(|(i, v)| (px(i as f32), ly(*v))).collect();
        if rtl {
            pts.reverse();
        }
        ui.canvas.line(curve.x, curve.bottom(), curve.right(), curve.bottom(), 1.0, t.border);
        ui.canvas.fill_under(&pts, curve.bottom(), tint.with_alpha(0.14));
        ui.canvas.polyline(&pts, 2.0, tint);
        let at = d.at.clamp(0.0, (m - 1) as f32);
        let (i, j) = (at.floor() as usize, (at.floor() as usize + 1).min(m - 1));
        let v = d.losses[i] + (d.losses[j] - d.losses[i]) * at.fract();
        ui.canvas.line(px(at), ly(v), px(at), curve.bottom(), 1.2, tint.with_alpha(0.5));
        ui.canvas.fill_circle(px(at), ly(v), 6.0, tint);
        ui.canvas.stroke_circle(px(at), ly(v), 10.0, 1.5, tint.with_alpha(0.4));
        if d.real {
            ui.label(Rect::new(curve.x, curve.y - 18.0, curve.w, 14.0), &tr("Loss after each step"), 11.0, Font::Medium, t.ink2);
        }
    }
    // The layers, warming.
    let k = d.layers.len();
    if k > 0 && strip.h > 34.0 {
        let most = d.layers.iter().map(|x| x.1).fold(1e-12, f64::max);
        let cw = strip.w / k as f32;
        let cell_h = (strip.h - 26.0).clamp(10.0, 46.0);
        for (i, (layer, moved)) in d.layers.iter().enumerate() {
            let cell = ui.at(strip, i as f32 * cw, (cw - 2.0).max(1.5), strip.bottom() - cell_h, cell_h);
            let heat = ((moved / most) as f32).sqrt() * d.far;
            ui.canvas.fill_round_rect(cell, (cw / 4.0).min(5.0), t.track.mix(t.warning, heat));
            if d.real {
                ui.tooltip(cell, format!("{} · {}", trf("layer {}", &[layer]), share(*moved)));
            }
        }
        if d.real {
            ui.label(Rect::new(strip.x, strip.bottom() - cell_h - 18.0, strip.w, 14.0), &tr("How far each layer moved, as a share of its weights"), 11.0, Font::Medium, t.ink2);
        }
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
