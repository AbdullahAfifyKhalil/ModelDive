//! Experts: how alike the experts of a mixture are by their weights, held against chance, and
//! whether the difference matters: the model reads a text without each expert in turn, and the
//! rise of its loss is set beside how different that expert is.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::measure2::rank_agreement;
use modeldive_engine::model::{Controls, Record};
use modeldive_engine::{inspect, measure};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::creative5::depth_parts::{numbers, pct, say, warn};
use super::{empty, error, header, need_engine, working, ActionSpec, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::table::{Column, Table, Value};
use crate::components::{act, open_in_menu, open_in_width, segmented_strip};
use crate::jobs::Job;
use crate::lang::{digits, mark, tr, trf};
use crate::util::{ltr, thousands};
use crate::workspace::Target;
use crate::Ctx;

const NEURONS: &str = "Neuron biographies";
const TABS: [&str; 2] = [mark("How alike they are"), mark("Does the difference matter")];
const TAB_KEYS: [&str; 2] = ["alike", "matter"];
const TEXT: &str = "In 1987 the old bridge carried 41,300 cars a day. def area(r): return 3.14 * r * r. The nurse wrote down the dose, and the children sang on the way home.";

/// One layer with experts.
#[derive(Clone, Default)]
struct Layer {
    layer: usize,
    n: usize,
    similarity: Vec<f64>,
    distinct: Vec<f64>,
    norms: Vec<f64>,
    mean: f64,
    /// The likeness two random experts of this size would show, give or take (one deviation).
    chance: f64,
}

impl Layer {
    /// The expert most like `e`, and how alike the two are.
    fn nearest(&self, e: usize) -> Option<(usize, f64)> {
        (0..self.n).filter(|o| *o != e).map(|o| (o, self.similarity[e * self.n + o])).max_by(|a, b| a.1.total_cmp(&b.1))
    }
    fn closest(&self) -> Option<(usize, usize, f64)> {
        (0..self.n).filter_map(|e| self.nearest(e).map(|(o, s)| (e.min(o), e.max(o), s))).max_by(|a, b| a.2.total_cmp(&b.2))
    }
}

struct Matter {
    layer: usize,
    loss: f32,
    /// Rise of the loss without each expert, and its share of the work.
    worth: Vec<f32>,
    share: Vec<f32>,
    tokens: usize,
}

pub struct Experts {
    found: Option<Json>,
    compare: Option<Job<Vec<Layer>>>,
    matter: Option<Job<Matter>>,
    text: String,
    row: usize,
    tab: usize,
    run_next: bool,
    table: Table,
}

impl Default for Experts {
    fn default() -> Self {
        Experts { found: None, compare: None, matter: None, text: TEXT.into(), row: 0, tab: 0, run_next: false, table: Table::default() }
    }
}

fn num(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(0.0)
}

fn n2(v: f64) -> String {
    ltr(digits(&format!("{v:.2}")))
}

fn n4(v: f64) -> String {
    ltr(digits(&format!("{v:+.4}")))
}

/// The comparison as typed layers.
fn layers_of(found: &Json, compared: &Json) -> Vec<Layer> {
    let list = |j: &Json, k: &str| -> Vec<f64> { j.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().map(|v| v.as_f64().unwrap_or(0.0)).collect() };
    let sizes = found.get("layers").and_then(Json::as_array).unwrap_or(&[]);
    compared
        .get("layers")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let distinct = list(l, "distinctness");
            let similarity: Vec<f64> = l.get("similarity").and_then(Json::as_array).unwrap_or(&[]).iter().flat_map(|r| r.as_array().unwrap_or(&[]).iter().map(|v| v.as_f64().unwrap_or(0.0)).collect::<Vec<_>>()).collect();
            let size = sizes.get(i).map_or(0.0, |s| num(s, "params_per_expert"));
            Layer { layer: num(l, "layer") as usize, n: distinct.len(), similarity, distinct, norms: list(l, "norms"), mean: num(l, "mean_similarity"), chance: if size > 0.0 { size.sqrt().recip() } else { 0.0 } }
        })
        .collect()
}

/// What the likeness of a layer's experts says, and whether it is a warning.
fn alike(l: &Layer) -> (String, bool) {
    if let Some((a, b, s)) = l.closest().filter(|x| x.2 > 0.9) {
        return (trf("In layer {}, experts {} and {} are nearly copies ({} alike). One of them may be spare: the second tab shows what each is worth.", &[&l.layer, &a, &b, &pct(s)]), true);
    }
    if l.mean > 4.0 * l.chance.max(1e-6) && l.mean > 0.02 {
        (trf("The experts of layer {} share something: they are {} alike on average, and chance gives about {}.", &[&l.layer, &pct(l.mean), &pct(l.chance)]), false)
    } else {
        (trf("The experts of layer {} are no more alike than random weights: each went its own way.", &[&l.layer]), false)
    }
}

/// Whether being different goes with being needed, said only as strongly as the test allows.
fn matters(l: &Layer, m: &Matter) -> String {
    match rank_agreement(&l.distinct, &m.worth.iter().map(|w| f64::from(*w)).collect::<Vec<_>>(), 2000) {
        Some((r, p)) if p < 0.05 && r > 0.0 => trf("The more different an expert is, the more this text needs it (rank correlation {}, chance {}).", &[&n2(r), &pct(p)]),
        Some((r, p)) if p < 0.05 => trf("Here the experts that are most like the others are needed most (rank correlation {}, chance {}).", &[&n2(r), &pct(p)]),
        Some((r, p)) => trf("How different an expert is does not tell how much this text needs it (rank correlation {}; shuffled experts do as well {} of the time).", &[&n2(r), &pct(p)]),
        None => tr("Too few experts to say whether being different goes with being needed."),
    }
}

impl Experts {
    fn layers(&self) -> &[Layer] {
        self.compare.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).map_or(&[], Vec::as_slice)
    }
    fn worth(&self) -> Option<&Matter> {
        self.matter.as_ref()?.result.as_ref()?.as_ref().ok()
    }
    fn is_moe(&self) -> bool {
        self.found.as_ref().and_then(|j| j.get("is_moe")).and_then(Json::as_bool) == Some(true)
    }
    fn find(&mut self, ctx: &Ctx) -> bool {
        let Some(m) = ctx.model.as_ref() else { return false };
        if self.found.is_none() {
            self.found = Some(modeldive_analysis::experts::find(m.source.as_ref()));
        }
        self.is_moe()
    }
    fn start(&mut self, ctx: &Ctx) {
        let (Some(m), Some(found)) = (ctx.model.as_ref(), self.found.clone()) else { return };
        let source = m.source.clone();
        self.compare = Some(Job::spawn(move |p| crate::jobs::with_analysis(p, |progress| modeldive_analysis::experts::compare(source.as_ref(), progress).map(|j| layers_of(&found, &j)).map_err(|e| e.to_string()))));
    }
    fn measure(&mut self, e: Arc<crate::Engine>, layer: usize) {
        let text = self.text.clone();
        self.matter = Some(Job::spawn_model(move |p| {
            let mut ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
            ids.truncate(256);
            if ids.len() < 2 {
                return Err(tr("The text is too short to measure."));
            }
            let seen = inspect::probe(&e.model, &ids, &Controls::default(), Record { routing: true, ..Default::default() }).map_err(|x| x.to_string())?;
            let share = measure::loads(&seen, e.model.experts, e.model.experts_per_token, 0).into_iter().find(|l| l.layer == layer).map(|l| l.share).ok_or_else(|| trf("Layer {} reported no router choices.", &[&layer]))?;
            let (loss, worth) = measure::expert_worth(&e.model, &ids, layer, &|k| p.set(k as f32, "")).map_err(|x| x.to_string())?;
            Ok(Matter { layer, loss, worth, share, tokens: ids.len() })
        }));
    }
}

/// A row of values as beads on a thread: each value a bead as high as it is, the marked one
/// large with its figure, and a dashed line where `level` lies. Returns the bead pointed at.
fn beads(ui: &mut Ui, r: Rect, values: &[f32], name: &dyn Fn(usize) -> String, marked: Option<usize>, level: Option<f32>, figure: &dyn Fn(f32) -> String) -> Option<usize> {
    let t = ui.theme.clone();
    let n = values.len();
    if n == 0 || r.w < 40.0 || r.h < 50.0 {
        return None;
    }
    let plot = r.pad(16.0, 28.0, 16.0, 20.0);
    let (lo, hi) = values.iter().chain(level.iter()).fold((0.0f32, 1e-9f32), |a, v| (a.0.min(*v), a.1.max(*v)));
    let step = plot.w / n as f32;
    let rtl = ui.state.rtl;
    let x = |i: usize| if rtl { plot.right() - step * (i as f32 + 0.5) } else { plot.x + step * (i as f32 + 0.5) };
    let y = |v: f32| plot.bottom() - (v - lo) / (hi - lo).max(1e-9) * plot.h;
    ui.canvas.line(plot.x, y(0.0), plot.right(), y(0.0), 1.0, t.grid);
    if let Some(l) = level {
        let mut at = plot.x;
        while at < plot.right() {
            ui.canvas.line(at, y(l), (at + 5.0).min(plot.right()), y(l), 1.2, t.muted.with_alpha(0.7));
            at += 10.0;
        }
    }
    let mut pts: Vec<(f32, f32)> = (0..n).map(|i| (x(i), y(values[i]))).collect();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    if n > 1 {
        ui.canvas.fill_under(&pts, y(0.0), t.series.with_alpha(0.12));
        ui.canvas.polyline(&pts, 1.6, t.series.with_alpha(0.7));
    }
    let every = ((54.0 / step).ceil() as usize).max(1);
    let mut pointed = None;
    for i in 0..n {
        let on = marked == Some(i);
        let col = Rect::new(x(i) - step / 2.0, r.y, step, r.h);
        let hover = ui.hover(col);
        ui.canvas.line(x(i), y(0.0), x(i), y(values[i]), 1.0, t.series.with_alpha(0.35));
        ui.canvas.fill_circle(x(i), y(values[i]), if on { 7.0 } else if hover { 6.0 } else { 4.5 }, if on { t.series_strong } else { t.series });
        if i % every == 0 || on {
            ui.label_center(Rect::new(x(i) - 40.0, plot.bottom() + 4.0, 80.0, 15.0), &name(i), 10.5, if on { Font::Bold } else { Font::Regular }, if on { t.ink } else { t.muted });
        }
        if on {
            let text = crate::lang::quantity(&figure(values[i]));
            let w = ui.text_width(&text, 11.5, Font::Bold) + 14.0;
            let tag = Rect::new((x(i) - w / 2.0).clamp(r.x, r.right() - w), (y(values[i]) - 32.0).max(r.y), w, 20.0);
            ui.canvas.fill_round_rect(tag, 10.0, t.series_strong);
            ui.label_center(tag, &text, 11.5, Font::Bold, t.page);
        }
        if hover {
            ui.set_cursor(modeldive_ui::Cursor::Hand);
            ui.tip_here(format!("{}: {}", name(i), figure(values[i])));
            pointed = Some(i);
        }
    }
    pointed
}

impl View for Experts {
    fn name(&self) -> &'static str {
        mark("Experts")
    }
    fn group(&self) -> &'static str {
        mark("Model")
    }
    fn hint(&self) -> &'static str {
        mark("For mixture-of-experts models: how alike the experts are, and whether the difference matters")
    }
    fn reset(&mut self) {
        (self.found, self.compare, self.matter) = (None, None, None);
        self.row = 0;
    }
    fn busy(&self) -> bool {
        self.run_next || self.compare.as_ref().is_some_and(|j| j.result.is_none()) || self.matter.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn context(&self, _ctx: &Ctx) -> String {
        if !self.is_moe() {
            return "Experts: this model is dense, it has no experts.".into();
        }
        let Some(l) = self.layers().get(self.row) else { return "Experts: comparing.".into() };
        let mut s = format!("Experts, layer {} of {} layers with experts: {} experts, mean likeness {:.4} (cosine of their weights; chance about {:.4}). {} ", l.layer, self.layers().len(), l.n, l.mean, l.chance, alike(l).0);
        if let Some(m) = self.worth() {
            s.push_str(&format!("Loss on the text {:.3}; without each expert of layer {} it rises by {}. ", m.loss, m.layer, m.worth.iter().enumerate().map(|(e, w)| format!("{e}: {w:+.4}")).collect::<Vec<_>>().join(", ")));
            if let Some(l) = self.layers().iter().find(|l| l.layer == m.layer) {
                s.push_str(&matters(l, m));
            }
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let f = self.found.as_ref();
        let mut out = obj! { "is_moe" => self.is_moe(), "experts" => f.map(|j| num(j, "experts") as i64), "top_k" => f.map(|j| num(j, "top_k") as i64), "share_of_weights" => f.map(|j| num(j, "share")), "active_params" => f.map(|j| num(j, "active_params") as i64) };
        let layers = self.layers();
        out.insert("layers", Json::Array(layers.iter().map(|l| obj! { "layer" => l.layer, "mean_similarity" => l.mean, "similarity_by_chance" => l.chance, "closest_pair" => l.closest().map(|c| format!("{} and {}", c.0, c.1)), "closest_similarity" => l.closest().map(|c| c.2) }).collect()));
        if let Some(l) = layers.get(self.row) {
            let m = self.worth().filter(|m| m.layer == l.layer);
            out.insert("layer", l.layer);
            out.insert("verdict", alike(l).0);
            out.insert("each_expert", Json::Array((0..l.n).map(|e| obj! { "expert" => e, "distinctness" => l.distinct[e], "nearest" => l.nearest(e).map(|x| x.0), "nearest_similarity" => l.nearest(e).map(|x| x.1), "weight_length" => l.norms.get(e).copied(), "share_of_work" => m.and_then(|m| m.share.get(e)).map(|v| f64::from(*v)), "loss_rise_without" => m.and_then(|m| m.worth.get(e)).map(|v| f64::from(*v)) }).collect()));
            out.insert("similarity", Json::Array(l.similarity.chunks(l.n.max(1)).map(|r| Json::Array(r.iter().map(|v| Json::from(*v)).collect())).collect()));
            if let Some(m) = m {
                out.insert("loss_with_all", m.loss);
                out.insert("tokens", m.tokens);
                if let Some((r, p)) = rank_agreement(&l.distinct, &m.worth.iter().map(|w| f64::from(*w)).collect::<Vec<_>>(), 2000) {
                    out.insert("rank_correlation", r);
                    out.insert("chance_of_it", p);
                }
            }
        }
        out
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let data = object(&[("is_moe", ty("boolean", "Whether the model has experts.")), ("layers", array_of(ty("object", "layer, mean_similarity, similarity_by_chance, closest_pair, closest_similarity"), "Every layer with experts.")), ("each_expert", array_of(ty("object", "expert, distinctness, nearest, nearest_similarity, weight_length, share_of_work, loss_rise_without"), "The chosen layer's experts.")), ("similarity", array_of(ty("array", "One row."), "Expert by expert, of the chosen layer.")), ("rank_correlation", ty("number", "Between how different an expert is and what it is worth."))]);
        vec![
            A::new("compare", mark("Compare the experts"), "Find the experts and compare them layer by layer (cosine similarity of their weights), against the likeness random weights of that size would show.").long().returns("data", data.clone()),
            A::new("matter", mark("Measure whether the difference matters"), "Read a text without each expert of one layer in turn, and set the rise of the loss beside how different that expert is (rank correlation with a permutation test).").str("text", "The text (at most 256 tokens are used).").int("layer", "A layer with experts, as numbered in the model (default the one shown).").range(0.0, 1.0e4).long().returns("data", data.clone()),
            A::new("layer", mark("Choose a layer"), "Show one layer's expert × expert similarity and each expert's distinctness.").int("index", "Index into the layers with experts (0 = the first of them).").req().range(0.0, 1.0e4).returns("data", data.clone()),
            A::new("show", mark("Show the likeness or what it matters"), "Choose what the page shows.").choice("what", "alike or matter.", &TAB_KEYS).req(),
            A::new("read", mark("Read the experts"), "The experts found and how alike they are, as data.").read_only().returns("data", data),
            A::new("open", mark("Open the layer elsewhere"), "Open the chosen layer in Routing or Tensors, or, for a dense model, Neuron biographies.").choice("view", "Where.", &["Routing", "Tensors", NEURONS]).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action == "open" && args.get("view").and_then(Json::as_str) == Some(NEURONS) {
            ctx.open_in(NEURONS, Target::new());
            return Some(format!("opening {NEURONS}"));
        }
        if !self.find(ctx) {
            return Some("this model is dense: it has no experts".into());
        }
        let int = |k: &str| args.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        match action {
            "compare" => {
                if self.compare.is_none() {
                    self.start(ctx);
                }
                Some("comparing the experts".into())
            }
            "matter" => {
                if let Some(t) = args.get("text").and_then(Json::as_str) {
                    self.text = t.into();
                }
                if let Some(l) = int("layer") {
                    let known = self.found.as_ref().and_then(|f| f.get("layers")).and_then(Json::as_array).unwrap_or(&[]);
                    match known.iter().position(|x| num(x, "layer") as usize == l) {
                        Some(k) => self.row = k,
                        None => return Some(format!("layer {l} has no experts")),
                    }
                }
                (self.tab, self.run_next) = (1, true);
                Some("reading the text without each expert".into())
            }
            "layer" => {
                self.row = int("index")?;
                Some(format!("layer index {}", self.row))
            }
            "show" => {
                self.tab = TAB_KEYS.iter().position(|k| args.get("what").and_then(Json::as_str) == Some(k))?;
                Some(format!("showing {}", TABS[self.tab]))
            }
            "read" => Some("read".into()),
            "open" => {
                let view = args.get("view").and_then(Json::as_str)?.to_string();
                let layer = self.layers().get(self.row).map_or(0, |l| l.layer);
                ctx.open_in(&view, Target::new().layer(layer));
                Some(format!("opening layer {layer} in {view}"))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if ctx.model.is_none() {
            return;
        }
        let body = header(ui, r, &tr("Experts"), &tr("A mixture of experts keeps several feed-forward networks in a layer and uses a few for each token. See whether they learned different things, and whether that matters."));
        if !self.find(ctx) {
            self.run_next = false;
            let (title, why) = (tr("No experts"), tr("This model is dense: every token goes through the same feed-forward weights. Mixture-of-experts models (Mixtral, Qwen MoE, DeepSeek, gpt-oss…) route each token to a few of many experts. To see what the feed-forward neurons of this one react to, open Neuron biographies."));
            if !super::learning::covers(ctx) {
                return empty(ui, body, &title, &why);
            }
            modeldive_ui::audit::bind("open");
            modeldive_ui::audit::bind("open");
            if crate::components::empty_button(ui, body, &title, &why, &tr("Open Neuron biographies")) {
                ctx.open_in(NEURONS, Target::new());
            }
            return;
        }
        if self.compare.is_none() {
            self.start(ctx);
        }
        let Some(job) = self.compare.as_mut() else { return };
        let k = job.progress.get().0;
        let layers = match job.done() {
            None => return working(ui, body, &tr("Comparing the experts"), k),
            Some(Err(e)) => return error(ui, body, &e.clone()),
            Some(Ok(l)) => l.clone(),
        };
        if layers.is_empty() {
            return empty(ui, body, &tr("No experts"), &tr("The experts of this file could not be told apart."));
        }
        self.row = self.row.min(layers.len() - 1);
        let (row, body) = body.take_top(40.0);
        let names: Vec<String> = layers.iter().map(|l| trf("Layer {}", &[&l.layer])).collect();
        let w = 120.0f32.min(row.w * 0.35);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "experts-tabs", ui.at(row, 0.0, row.w - w - 10.0, row.y, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        if let Some(k) = act::dropdown(ui, "layer", id("experts-layer"), ui.at(row, row.w - w, w, row.y, 30.0), &names, self.row) {
            self.row = k;
        }
        if self.tab == 0 {
            self.draw_alike(ui, ctx, body, &layers);
        } else {
            self.draw_matter(ui, ctx, body, &layers);
        }
    }
}

impl Experts {
    fn draw_alike(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect, layers: &[Layer]) {
        let t = ui.theme.clone();
        let found = self.found.clone().unwrap_or(Json::Null);
        let mut row = self.row;
        let mut table = std::mem::take(&mut self.table);
        ui.scroll(id("experts-alike"), body, |ui, a| {
            let a = super::learning::clear(ui, a);
            let l = &layers[row];
            let mut y = a.y;
            let line = |y: f32| Rect::new(a.x, y, a.w, 0.0);
            let (words, bad) = alike(l);
            y += if bad { warn(ui, line(y), &words) } else { say(ui, line(y), &words, t.ink) };
            y += numbers(ui, line(y), &[
                (tr("Experts used per token"), trf("{} of {}", &[&num(&found, "top_k"), &l.n])),
                (tr("Mean likeness (chance)"), format!("{} ({})", pct(l.mean), pct(l.chance))),
                (tr("Weights held by experts"), pct(num(&found, "share"))),
                (tr("Parameters used per token"), thousands(num(&found, "active_params") as u64)),
            ]) + 8.0;
            let wide = a.w >= 640.0;
            let half = if wide { (a.w - 12.0) / 2.0 } else { a.w };
            let side = (half - 28.0).min(300.0);
            let inner = ui.panel(ui.at(a, 0.0, half, y, side + 52.0), &trf("Layer {}: how alike every two experts are", &[&l.layer]));
            let sim: Vec<f32> = l.similarity.iter().map(|v| *v as f32).collect();
            charts::heatmap(ui, Rect::new(inner.x, inner.y, side.min(inner.w), side.min(inner.h)), &sim, l.n, l.n, true, &|a, b, v| trf("expert {} vs {}: {}", &[&a, &b, &n2(f64::from(v))]));
            let (dx, yy) = if wide { (half + 12.0, y) } else { (0.0, y + side + 64.0) };
            let inner = ui.panel(ui.at(a, dx, half, yy, side + 52.0), &tr("Mean likeness of every layer"));
            let mean: Vec<f32> = layers.iter().map(|l| l.mean as f32).collect();
            modeldive_ui::audit::bind("layer");
            if let Some(k) = beads(ui, inner, &mean, &|i| trf("layer {}", &[&layers[i].layer]), Some(row), Some(l.chance as f32), &|v| pct(f64::from(v))) {
                if ui.input.pressed {
                    row = k;
                }
            }
            y = yy + side + 64.0;
            let cols = [Column::new(mark("Expert"), 0.7), Column::new(mark("Most like"), 0.9), Column::new(mark("How alike"), 1.0), Column::new(mark("Apart from the rest"), 1.3), Column::new(mark("Length of its weights"), 1.3)];
            let h = 30.0 + 26.0 * l.n.min(16) as f32;
            table.draw(ui, ctx, "experts-list", Rect::new(a.x, y, a.w, h), &cols, l.n, 26.0, &|e, c| {
                let near = l.nearest(e).unwrap_or_default();
                match c {
                    0 => Value::Num(e as f64, digits(&e.to_string())),
                    1 => Value::Num(near.0 as f64, digits(&near.0.to_string())),
                    2 => Value::Num(near.1, pct(near.1)),
                    3 => Value::Num(l.distinct[e], pct(l.distinct[e])),
                    _ => Value::Num(l.norms.get(e).copied().unwrap_or(0.0), n2(l.norms.get(e).copied().unwrap_or(0.0))),
                }
            }, None);
            y += h + 10.0;
            let w = open_in_width(ui);
            open_in_menu(ui, ctx, ui.at(a, 0.0, w, y, 22.0), None, id("experts-open-in"), &[(mark("Routing"), Target::new().layer(l.layer)), (mark("Tensors"), Target::new().layer(l.layer))]);
            y + 34.0 - a.y
        });
        self.row = row;
        self.table = table;
    }

    fn draw_matter(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect, layers: &[Layer]) {
        let t = ui.theme.clone();
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        if engine.model.experts == 0 {
            return empty(ui, body, &tr("Not measured for this model"), &tr("The file has experts, but this model runs them in a way that does not let one be left out."));
        }
        let l = &layers[self.row];
        let running = self.matter.as_ref().is_some_and(|j| j.result.is_none());
        let label = if running { tr("Stop") } else { tr("Measure") };
        let bw = ui.button_width(&label).max(100.0);
        let (row, body) = body.take_top(44.0);
        act::text_field(ui, "matter", id("experts-text"), ui.at(row, 0.0, row.w - bw - 10.0, row.y, 32.0), &mut self.text, &tr("A text to read"));
        if act::button(ui, "matter", ui.at(row, row.w - bw, bw, row.y, 32.0), &label, if running { ButtonKind::Normal } else { ButtonKind::Primary }) {
            match self.matter.as_ref().filter(|_| running) {
                Some(j) => j.progress.cancel(),
                None => self.run_next = true,
            }
        }
        let other = self.worth().is_some_and(|m| m.layer != l.layer);
        if (std::mem::take(&mut self.run_next) || self.matter.is_none() || other) && !running {
            self.measure(engine, l.layer);
        }
        let Some(job) = self.matter.as_mut() else { return };
        let k = job.progress.get().0;
        let m = match job.done() {
            None => return working(ui, body, &tr("Reading the text without each expert"), k),
            Some(Err(e)) => return error(ui, body, &e.clone()),
            Some(Ok(m)) => m,
        };
        ui.scroll(id("experts-matter"), body, |ui, a| {
            let a = super::learning::clear(ui, a);
            let mut y = a.y;
            let line = |y: f32| Rect::new(a.x, y, a.w, 0.0);
            y += say(ui, line(y), &matters(l, m), t.ink);
            let top = (0..l.n).max_by(|x, y| m.worth[*x].total_cmp(&m.worth[*y])).unwrap_or(0);
            let spare = m.worth.iter().filter(|w| **w < 0.001).count();
            y += numbers(ui, line(y), &[
                (tr("Loss with every expert"), n2(f64::from(m.loss))),
                (tr("Needed most"), trf("expert {} ({})", &[&top, &n4(f64::from(m.worth[top]))])),
                (tr("Experts this text can lose"), digits(&spare.to_string())),
                (tr("Tokens read"), digits(&m.tokens.to_string())),
            ]) + 8.0;
            let inner = ui.panel(Rect::new(a.x, y, a.w, 210.0), &tr("Loss added without each expert (nats per token)"));
            let most = (0..m.worth.len()).max_by(|a, b| m.worth[*a].total_cmp(&m.worth[*b]));
            beads(ui, inner, &m.worth, &|i| trf("expert {}", &[&i]), most, None, &|v| n4(f64::from(v)));
            y += 222.0;
            let cols = [Column::new(mark("Expert"), 0.7), Column::new(mark("Loss without it"), 1.1), Column::new(mark("Share of the work"), 1.1), Column::new(mark("Apart from the rest"), 1.2), Column::new(mark("Most like"), 0.9)];
            let h = 30.0 + 26.0 * l.n.min(16) as f32;
            self.table.draw(ui, ctx, "experts-worth", Rect::new(a.x, y, a.w, h), &cols, l.n, 26.0, &|e, c| match c {
                0 => Value::Num(e as f64, digits(&e.to_string())),
                1 => Value::Num(f64::from(m.worth[e]), n4(f64::from(m.worth[e]))),
                2 => Value::Num(f64::from(m.share[e]), pct(f64::from(m.share[e]))),
                3 => Value::Num(l.distinct[e], pct(l.distinct[e])),
                _ => Value::Num(l.nearest(e).map_or(-1.0, |x| x.0 as f64), l.nearest(e).map(|x| digits(&x.0.to_string())).unwrap_or_default()),
            }, None);
            y += h + 10.0;
            y += say(ui, line(y), &tr("The tokens of a missing expert go to the others, so a small rise can also mean that the others cover for it. Another text may need other experts."), t.ink2);
            y - a.y
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small mixture model on disk, to look at the page with: MODELDIVE_TINY_MOE=folder.
    #[test]
    #[ignore]
    fn write_a_model_to_look_at() {
        let Ok(dir) = std::env::var("MODELDIVE_TINY_MOE") else { return };
        let dir = std::path::PathBuf::from(dir);
        modeldive_engine::tiny::write(&dir, 6).unwrap();
        std::fs::copy(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_lm/tokenizer.json"), dir.join("tokenizer.json")).unwrap();
    }

    #[test]
    fn a_copied_expert_is_found_and_a_missing_one_costs_what_a_plain_run_says() {
        let dir = std::env::temp_dir().join(format!("modeldive-experts-{}", std::process::id()));
        modeldive_engine::tiny::write(&dir, 6).unwrap();
        let source = modeldive_core::open(&dir).unwrap();
        let found = modeldive_analysis::experts::find(source.as_ref());
        assert_eq!(found.get("is_moe").and_then(Json::as_bool), Some(true));
        let compared = crate::jobs::with_analysis(&crate::jobs::Progress::default(), |p| modeldive_analysis::experts::compare(source.as_ref(), p).map_err(|e| e.to_string())).unwrap();
        let layers = layers_of(&found, &compared);
        assert_eq!((layers.len(), layers[0].n), (2, 6));
        // Expert 5 was written as a near copy of expert 0; the others are independent.
        let (a, b, s) = layers[0].closest().unwrap();
        assert!((a, b) == (0, 5) && s > 0.95, "{a} {b} {s}");
        assert!(alike(&layers[0]).1);
        assert!(layers[0].similarity[6 + 2].abs() < 5.0 * layers[0].chance);
        // Leaving out an expert no token chose changes nothing.
        let m = modeldive_engine::model::Model::load(source.as_ref(), &|_, _| {}).unwrap();
        let ids: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 96).collect();
        let (loss, worth) = measure::expert_worth(&m, &ids, 0, &|_| {}).unwrap();
        let plain = inspect::perplexity(&m, &ids, 256).unwrap().losses;
        assert!((loss - plain.iter().sum::<f32>() / plain.len() as f32).abs() < 1e-3);
        assert_eq!(worth.len(), 6);
        assert!(worth.iter().any(|w| w.abs() > 1e-6));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
