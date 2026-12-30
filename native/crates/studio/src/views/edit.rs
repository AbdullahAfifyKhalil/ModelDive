//! Edit (Build): change a model's weights on a copy — remove or prune layers, heads and neurons,
//! replace a layer, bake a steering vector, project a behaviour direction out (or in), rewrite a
//! fact (ROME). Edits gather into a recipe; Preview runs it on the open model at runtime (no
//! copy), Apply writes the edited copy and compares it with the original; Export hands the copy
//! to Convert. All work is in `modeldive_engine::edit`.

use std::path::PathBuf;
use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::edit::{eval::Lm, ops};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, id2, ButtonKind, Font, Ui};

use super::{empty, error, need_engine, pairs, working, ActionSpec, Section, View};
use crate::components::act;
use crate::components::stagecraft::{self as sc, Sign};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::{Ctx, Engine, ModelKind};

const KINDS: [&str; 8] = [mark("Remove layers"), mark("Prune heads"), mark("Prune neurons"), mark("Replace layer"), mark("Steering vector"), mark("Direction"), mark("Fact (ROME)"), mark("Freeze")];
/// The small moving sign of each kind of edit.
const KIND_SIGNS: [Sign; 8] = [Sign::Reads, Sign::Dots, Sign::Dots, Sign::Table, Sign::Curve, Sign::States, Sign::Letters, Sign::Tube];
const KIND_IDS: [&str; 8] = ["remove_layers", "prune_heads", "prune_neurons", "replace_layer", "steer", "direction", "rome", "freeze"];
const BY: [&str; 3] = [mark("Magnitude"), mark("Activation"), mark("Gradient")];
const BY_IDS: [&str; 3] = ["magnitude", "activation", "gradient"];
const GOALS: [&str; 2] = [mark("Towards A"), mark("Towards B")];

#[derive(Default)]
struct Form {
    layers: String,
    count: String,
    by: usize,
    keep: String,
    from: String,
    towards: String,
    away: String,
    layer: String,
    strength: String,
    a: String,
    b: String,
    markers_a: String,
    markers_b: String,
    goal: usize,
    prompt: String,
    subject: String,
    target: String,
    paraphrases: String,
}

fn split(s: &str) -> Json {
    Json::Array(s.split('|').map(str::trim).filter(|x| !x.is_empty()).map(Json::from).collect())
}

fn put_num(j: &mut Json, k: &str, v: &str) {
    if let Ok(n) = v.trim().parse::<f64>() {
        j.insert(k, n);
    }
}

fn put_list(j: &mut Json, k: &str, v: &str) {
    let l: Vec<Json> = v.split(',').filter_map(|x| x.trim().parse::<i64>().ok()).map(Json::from).collect();
    if !l.is_empty() {
        j.insert(k, Json::Array(l));
    }
}

impl Form {
    fn json(&self, kind: usize) -> Json {
        let mut j = obj! { "kind" => KIND_IDS[kind] };
        match KIND_IDS[kind] {
            "remove_layers" => {
                put_list(&mut j, "layers", &self.layers);
                put_num(&mut j, "count", &self.count);
            }
            "prune_heads" | "prune_neurons" => {
                j.insert("by", BY_IDS[self.by]);
                put_num(&mut j, "keep", &self.keep);
            }
            "replace_layer" => {
                put_num(&mut j, "layer", &self.layer);
                j.insert("from", self.from.trim());
                put_num(&mut j, "from_layer", &self.count);
            }
            "steer" => {
                j.insert("towards", self.towards.as_str());
                j.insert("away", self.away.as_str());
                put_num(&mut j, "layer", &self.layer);
                put_num(&mut j, "strength", &self.strength);
            }
            "direction" => {
                j.insert("a", split(&self.a));
                j.insert("b", split(&self.b));
                j.insert("markers_a", split(&self.markers_a));
                j.insert("markers_b", split(&self.markers_b));
                j.insert("goal", if self.goal == 0 { "a" } else { "b" });
            }
            "rome" => {
                j.insert("prompt", self.prompt.as_str());
                j.insert("subject", self.subject.as_str());
                j.insert("target", self.target.as_str());
                j.insert("paraphrases", split(&self.paraphrases));
                put_num(&mut j, "layer", &self.layer);
            }
            _ => put_list(&mut j, "layers", &self.layers),
        }
        j
    }
}

pub struct Edit {
    kind: usize,
    form: Form,
    recipe: Vec<Json>,
    undo_stack: Vec<Vec<Json>>,
    redo_stack: Vec<Vec<Json>>,
    prompts: String,
    output: String,
    job: Option<Job<Json>>,
    job_kind: &'static str,
    result: Option<(&'static str, Json)>,
    report: usize,
    auto_done: bool,
    /// The kind whose picture is shown, and when it began to play.
    pic_kind: usize,
    pic_at: f64,
}

impl Default for Edit {
    fn default() -> Self {
        let mut e = Edit {
            kind: std::env::var("MODELDIVE_EDIT_KIND").ok().and_then(|k| k.parse().ok()).unwrap_or(0).min(KINDS.len() - 1),
            form: Form { count: "2".into(), keep: String::new(), strength: "4".into(), towards: "I love this, it is wonderful".into(), away: "I hate this, it is awful".into(), ..Default::default() },
            recipe: Vec::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            prompts: "The capital of France is|I think the weather today is".into(),
            output: String::new(),
            job: None,
            job_kind: "preview",
            result: None,
            report: std::env::var("MODELDIVE_EDIT_REPORT").ok().and_then(|k| k.parse().ok()).unwrap_or(0),
            auto_done: false,
            pic_kind: usize::MAX,
            pic_at: 0.0,
        };
        if let Some(r) = std::env::var("MODELDIVE_EDIT_RECIPE").ok().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| Json::parse(&t).ok()) {
            e.set_recipe(&r);
        }
        e
    }
}

impl Edit {
    fn push_undo(&mut self) {
        self.undo_stack.push(self.recipe.clone());
        if self.undo_stack.len() > 60 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn set_recipe(&mut self, r: &Json) {
        if let Some(a) = r.get("edits").and_then(Json::as_array) {
            self.recipe = a.to_vec();
        }
        if let Some(p) = r.get("prompts").and_then(Json::as_array) {
            self.prompts = p.iter().filter_map(Json::as_str).collect::<Vec<_>>().join("|");
        }
        if let Some(o) = r.get("output").and_then(Json::as_str) {
            self.output = o.to_string();
        }
    }

    fn recipe_json(&self) -> Json {
        obj! { "edits" => Json::Array(self.recipe.clone()), "prompts" => split(&self.prompts) }
    }

    fn default_output(ctx: &Ctx) -> String {
        ctx.model.as_ref().map(|m| modeldive_engine::edit::plan::default_out(&m.path).to_string_lossy().to_string()).unwrap_or_default()
    }

    fn start(&mut self, ctx: &mut Ctx, what: &'static str) -> Result<String, String> {
        if self.recipe.is_empty() {
            return Err(tr("Add at least one edit to the recipe first."));
        }
        if self.job.as_mut().is_some_and(|j| j.running()) {
            return Err(tr("An edit is already running."));
        }
        let path = ctx.model.as_ref().map(|m| m.path.clone()).ok_or_else(|| tr("Open a language model first."))?;
        let engine: Arc<Engine> = ctx.model.as_mut().and_then(|m| m.engine()).ok_or_else(|| tr("The model is still loading; try again in a moment."))?;
        if self.output.trim().is_empty() {
            self.output = Self::default_output(ctx);
        }
        let mut args = obj! { "model" => path.to_string_lossy().to_string(), "recipe" => self.recipe_json(), "output" => self.output.trim() };
        if let Ok(c) = std::env::var("MODELDIVE_EDIT_CALIBRATION") {
            args.insert("calibration", c.as_str());
            if let Some(Json::Object(_)) = args.get("recipe") {
                let mut r = self.recipe_json();
                r.insert("calibration", c.as_str());
                args.insert("recipe", r);
            }
        }
        self.job_kind = what;
        self.job = Some(
            Job::spawn_model(move |p| {
                let lm = Lm { model: &engine.model, tok: &engine.tokenizer };
                ops::run(what, &args, Some(&lm), &|f, m| p.set(f as f32, m.to_string())).map_err(|e| e.to_string())
            })
            .named(if what == "apply" { "Edit: apply" } else { "Edit: preview" }),
        );
        self.result = None;
        Ok(if what == "apply" { "writing the edited copy".into() } else { "previewing".into() })
    }

    fn pump(&mut self) {
        if let Some(j) = self.job.as_mut() {
            if let Some(Ok(v)) = j.done() {
                self.result = Some((self.job_kind, v.clone()));
            }
        }
    }

    fn draw_form(&mut self, ui: &mut Ui, r: Rect) {
        let f = &mut self.form;
        let cols = |n: usize| Rect::new(r.x, r.y + 16.0, r.w, 32.0).columns(n, 10.0);
        let row2 = |n: usize| Rect::new(r.x, r.y + 68.0, r.w, 32.0).columns(n, 10.0);
        match KIND_IDS[self.kind] {
            "remove_layers" => {
                let c = cols(2);
                field(ui, id("ed-layers"), c[0], &mut f.layers, &tr("Which layers, such as 14,15 (empty: the ones that matter least)"));
                field(ui, id("ed-count"), c[1], &mut f.count, &tr("How many to remove"));
            }
            "prune_heads" | "prune_neurons" => {
                let c = cols(2);
                if let Some(k) = super::segmented(ui, c[0], &BY, f.by) {
                    f.by = k;
                }
                field(ui, id("ed-keep"), c[1], &mut f.keep, &tr(if self.kind == 1 { "Heads to keep per layer" } else { "Neurons to keep per layer" }));
            }
            "replace_layer" => {
                let c = cols(3);
                field(ui, id("ed-layer"), c[0], &mut f.layer, &tr("Layer to replace"));
                field(ui, id("ed-from"), c[1], &mut f.from, &tr("Donor model folder"));
                field(ui, id("ed-fromlayer"), c[2], &mut f.count, &tr("Donor layer"));
            }
            "steer" => {
                let c = cols(2);
                field(ui, id("ed-towards"), c[0], &mut f.towards, &tr("Towards…"));
                field(ui, id("ed-away"), c[1], &mut f.away, &tr("Away from…"));
                let c = row2(2);
                field(ui, id("ed-slayer"), c[0], &mut f.layer, &tr("Layer (empty: middle)"));
                field(ui, id("ed-strength"), c[1], &mut f.strength, &tr("Strength"));
            }
            "direction" => {
                let c = cols(2);
                field(ui, id("ed-a"), c[0], &mut f.a, &tr("Prompts A, separated by |"));
                field(ui, id("ed-b"), c[1], &mut f.b, &tr("Prompts B, separated by |"));
                let c = row2(3);
                field(ui, id("ed-ma"), c[0], &mut f.markers_a, &tr("Words that show A (|)"));
                field(ui, id("ed-mb"), c[1], &mut f.markers_b, &tr("Words that show B (|)"));
                if let Some(k) = super::segmented(ui, c[2], &GOALS, f.goal) {
                    f.goal = k;
                }
            }
            "rome" => {
                let c = cols(3);
                field(ui, id("ed-prompt"), c[0], &mut f.prompt, &tr("Prompt with {} for the subject"));
                field(ui, id("ed-subject"), c[1], &mut f.subject, &tr("Subject"));
                field(ui, id("ed-target"), c[2], &mut f.target, &tr("New answer"));
                let c = row2(2);
                field(ui, id("ed-para"), c[0], &mut f.paraphrases, &tr("Paraphrases (|)"));
                field(ui, id("ed-rlayer"), c[1], &mut f.layer, &tr("Layer (empty: causal tracing)"));
            }
            _ => {
                let c = cols(1);
                field(ui, id("ed-freeze"), c[0], &mut f.layers, &tr("Layers to freeze for training (e.g. 0,1,2)"));
            }
        }
    }

    fn draw_recipe(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let inner = ui.panel(r, &tr("Recipe"));
        if self.recipe.is_empty() {
            ui.paragraph(inner, &tr("No edits yet. Choose a kind above, fill it in and press Add."), 12.5, Font::Regular, t.muted);
            return;
        }
        let mut drop = None;
        let mut pick = None;
        for (i, e) in self.recipe.iter().enumerate() {
            let y = inner.y + i as f32 * 46.0;
            if y + 40.0 > inner.bottom() {
                break;
            }
            let row = Rect::new(inner.x, y, inner.w, 40.0);
            let click_area = Rect::new(row.x, row.y, (row.w - 38.0).max(20.0), row.h);
            let hov = ui.hover(click_area);
            if i == self.report {
                ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(if t.dark { 0.20 } else { 0.12 }));
                ui.canvas.stroke_round_rect(row, 6.0, 1.0, t.series.with_alpha(0.45));
            } else if hov {
                ui.canvas.fill_round_rect(row, 6.0, t.wash);
            }
            if hov {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                if ui.clicked(click_area) {
                    pick = Some(i);
                }
            }
            let kind = e.get("kind").and_then(Json::as_str).unwrap_or("");
            let title = KIND_IDS.iter().position(|k| *k == kind).map(|k| tr(KINDS[k])).unwrap_or_else(|| kind.to_string());
            ui.label(Rect::new(row.x + 8.0, row.y + 2.0, row.w - 50.0, 18.0), &format!("{}. {title}", i + 1), 12.5, Font::Medium, t.ink);
            let detail: String = summary(e);
            ui.label(Rect::new(row.x + 8.0, row.y + 20.0, row.w - 50.0, 16.0), &detail, 10.5, Font::Regular, t.muted);
            if act::button(ui, "remove", Rect::new(row.right() - 34.0, row.y + 6.0, 28.0, 28.0), "×", ButtonKind::Ghost) {
                drop = Some(i);
            }
            let _ = id2("ed-row", i);
        }
        if let Some(i) = pick {
            self.report = i;
        }
        if let Some(i) = drop {
            self.push_undo();
            self.recipe.remove(i);
            self.report = self.report.min(self.recipe.len().saturating_sub(1));
        }
    }

    fn draw_result(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let Some((kind, res)) = self.result.clone() else {
            if let Some(j) = self.job.as_mut() {
                match j.done() {
                    None => {
                        let (f, m) = j.progress.get();
                        working(ui, r, &if self.job_kind == "apply" { tr("Writing the edited copy") } else { tr("Working out the edits on the open model") }, f);
                        ui.label(Rect::new(r.x, r.bottom() - 20.0, r.w, 18.0), &m, 11.0, Font::Regular, t.muted);
                    }
                    Some(Err(e)) => error(ui, r, &e.clone()),
                    Some(Ok(_)) => {}
                }
            } else {
                empty(ui, r, &tr("Nothing previewed yet"), &tr("Preview shows what the recipe does to the open model before any copy is written."));
            }
            return;
        };
        let top_h = 150.0f32.min(r.h * 0.4);
        let stats = Rect::new(r.x, r.y, r.w, top_h);
        let cmp = if kind == "apply" { res.get("compare") } else { res.get("preview") };
        let mut rows: Vec<(String, String)> = Vec::new();
        if let Some(c) = cmp {
            let f = |k: &str| c.get(k).and_then(Json::as_f64);
            if let (Some(a), Some(b)) = (f("perplexity_before"), f("perplexity_after")) {
                rows.push((tr("Perplexity before → after"), format!("{a:.3} → {b:.3}")));
            }
            if let Some(k) = f("kl") {
                rows.push((tr("KL to the original (per token)"), format!("{k:.5}")));
            }
            if let Some(n) = c.get("not_previewed").and_then(Json::as_array).filter(|a| !a.is_empty()) {
                rows.push((tr("Not in the preview"), n.iter().filter_map(Json::as_str).collect::<Vec<_>>().join("; ")));
            }
        }
        if let Some(o) = res.get("output") {
            rows.push((tr("Copy"), o.get("folder").and_then(Json::as_str).unwrap_or("").to_string()));
            rows.push((tr("Licence"), o.get("licence").and_then(Json::as_str).unwrap_or("").to_string()));
        }
        let gens = cmp.and_then(|c| c.get("generations")).and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        let p = ui.panel(stats, &tr(if kind == "apply" { "The copy against the original" } else { "Preview on the open model" }));
        pairs(ui, p, &rows);
        let rest = Rect::new(r.x, r.y + top_h + 10.0, r.w, r.h - top_h - 10.0);
        let halves = rest.columns(2, 12.0);
        let g = ui.panel(halves[0], &tr("Before / after"));
        let mut y = g.y;
        for row in &gens {
            if y + 40.0 > g.bottom() {
                break;
            }
            let pr = row.get("prompt").and_then(Json::as_str).unwrap_or("");
            ui.label(Rect::new(g.x, y, g.w, 16.0), pr, 11.5, Font::Medium, t.ink2);
            y += 18.0;
            for (tag, key, col) in [(tr("before"), "before", t.muted), (tr("after"), "after", t.ink)] {
                let text = format!("{tag}: {}", row.get(key).and_then(Json::as_str).unwrap_or("").replace('\n', " "));
                let h = ui.paragraph(Rect::new(g.x + 8.0, y, g.w - 8.0, (g.bottom() - y).max(0.0)), &text, 11.5, Font::Regular, col);
                y += h + 4.0;
            }
            y += 6.0;
        }
        let reports = res.get("reports").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        let i = self.report.min(reports.len().saturating_sub(1));
        if let Some(rep) = reports.get(i) {
            draw_report(ui, halves[1], rep);
        }
    }
}

fn summary(e: &Json) -> String {
    let mut parts = Vec::new();
    if let Some(Json::Object(o)) = Some(e) {
        for (k, v) in o.iter().filter(|(k, _)| k != "kind") {
            let s = match v {
                Json::Str(s) => s.chars().take(28).collect::<String>(),
                Json::Array(a) => format!("[{}]", a.len()),
                other => other.to_compact(),
            };
            if !s.is_empty() && s != "[0]" {
                parts.push(format!("{k} {s}"));
            }
        }
    }
    parts.join(" · ")
}

fn f(j: &Json, path: &[&str]) -> Option<f64> {
    j.at(path).and_then(Json::as_f64)
}

/// What one edit found: layer distances, head scores, search table, fact scores.
fn draw_report(ui: &mut Ui, r: Rect, rep: &Json) {
    let t = ui.theme.clone();
    match rep.get("kind").and_then(Json::as_str).unwrap_or("") {
        "remove_layers" => {
            let p = ui.panel(r, &tr("Layer similarity: angular distance across the block"));
            let n = rep.get("layers").and_then(Json::as_array).map_or(1, |a| a.len()).max(1);
            let row: Vec<f32> = rep.get("angular").and_then(Json::as_array).and_then(|a| a.get(n - 1)).and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_f64().unwrap_or(f64::NAN) as f32).filter(|v| v.is_finite()).collect()).unwrap_or_default();
            let first = f(rep, &["suggested", "first"]).map(|v| v as usize);
            let chosen: Vec<usize> = rep.get("layers").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).unwrap_or_default();
            let note = match first {
                Some(s) => trf("Removing layers {}–{} changes the stream least (distance {}).", &[&s, &(s + n - 1), &format!("{:.3}", f(rep, &["suggested", "angular_distance"]).unwrap_or(0.0))]),
                None => String::new(),
            };
            let h = ui.paragraph(Rect::new(p.x, p.y, p.w, 40.0), &note, 12.0, Font::Regular, t.ink2);
            let (accent, muted) = (t.series_strong, t.series);
            charts::bar_chart(ui, Rect::new(p.x, p.y + h + 6.0, p.w, p.h - h - 6.0), &row, &|i| format!("{i}"), &|i| if Some(i) == first || chosen.first() == Some(&i) { accent } else { muted });
        }
        "prune_heads" | "prune_neurons" | "shrink" => {
            let p = ui.panel(r, &trf("Importance ({})", &[&rep.get("by").and_then(Json::as_str).unwrap_or("")]));
            if let Some(h) = rep.get("head_scores").and_then(Json::as_array) {
                let rows = h.len();
                let cols = h.first().and_then(Json::as_array).map_or(0, |a| a.len());
                let vals: Vec<f32> = h.iter().flat_map(|r| r.as_array().unwrap_or(&[]).iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>()).collect();
                ui.label(Rect::new(p.x, p.y, p.w, 16.0), &tr("Heads: one row per layer"), 11.5, Font::Regular, t.ink2);
                charts::heatmap(ui, Rect::new(p.x, p.y + 20.0, p.w, p.h - 20.0), &vals, rows, cols, false, &|l, hh, v| format!("layer {l} head {hh}: {v:.4}"));
            } else if let Some(m) = rep.get("neuron_mean_score").and_then(Json::as_array) {
                let v: Vec<f32> = m.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
                ui.label(Rect::new(p.x, p.y, p.w, 16.0), &tr("Mean neuron importance per layer"), 11.5, Font::Regular, t.ink2);
                let c = t.palette[0];
                charts::bar_chart(ui, Rect::new(p.x, p.y + 20.0, p.w, p.h - 20.0), &v, &|i| format!("{i}"), &|_| c);
            }
        }
        "direction" => {
            let p = ui.panel(r, &tr("Direction search: layer × strength"));
            let mut rows: Vec<(String, String)> = Vec::new();
            if let (Some(a), Some(b)) = (f(rep, &["held_out", "rate_before"]), f(rep, &["held_out", "rate_after"])) {
                rows.push((tr("Held-out prompts leaning to A"), format!("{:.0}% → {:.0}%", a * 100.0, b * 100.0)));
            }
            if let (Some(a), Some(b)) = (f(rep, &["held_out", "log_odds_before"]), f(rep, &["held_out", "log_odds_after"])) {
                rows.push((tr("Mean log-odds A : B"), format!("{a:+.2} → {b:+.2}")));
            }
            if let Some(k) = f(rep, &["held_out", "kl"]) {
                rows.push((tr("KL on unrelated text"), format!("{k:.4}")));
            }
            if let Some(c) = rep.get("chosen") {
                rows.push((tr("Chosen"), format!("state {} · {} {}", c.get("state").and_then(Json::as_i64).unwrap_or(0), c.get("op").and_then(Json::as_str).unwrap_or(""), c.get("value").and_then(Json::as_f64).unwrap_or(0.0))));
            }
            let h = pairs(ui, Rect::new(p.x, p.y, p.w, 110.0), &rows);
            let mut cands: Vec<Json> = rep.get("candidates").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
            cands.sort_by(|a, b| f(b, &["score"]).unwrap_or(f64::NEG_INFINITY).total_cmp(&f(a, &["score"]).unwrap_or(f64::NEG_INFINITY)));
            let y0 = p.y + h + 10.0;
            let head = [tr("state"), tr("edit"), tr("A rate"), tr("log-odds"), tr("KL"), tr("perplexity")];
            let cw = p.w / head.len() as f32;
            for (k, s) in head.iter().enumerate() {
                ui.label(Rect::new(p.x + k as f32 * cw, y0, cw, 16.0), s, 11.0, Font::Medium, t.ink2);
            }
            for (i, c) in cands.iter().enumerate() {
                let y = y0 + 20.0 + i as f32 * 18.0;
                if y + 18.0 > p.bottom() {
                    break;
                }
                let cells = [
                    format!("{}", c.get("state").and_then(Json::as_i64).unwrap_or(0)),
                    format!("{} {}", c.get("kind").and_then(Json::as_str).unwrap_or(""), c.get("value").and_then(Json::as_f64).unwrap_or(0.0)),
                    format!("{:.0}%", f(c, &["rate"]).unwrap_or(0.0) * 100.0),
                    format!("{:+.2}", f(c, &["log_odds"]).unwrap_or(0.0)),
                    format!("{:.4}", f(c, &["kl"]).unwrap_or(0.0)),
                    format!("{:.2}", f(c, &["perplexity"]).unwrap_or(0.0)),
                ];
                for (k, s) in cells.iter().enumerate() {
                    ui.label(Rect::new(p.x + k as f32 * cw, y, cw, 16.0), s, 11.0, Font::Regular, if i == 0 { t.ink } else { t.muted });
                }
            }
        }
        "rome" => {
            let p = ui.panel(r, &tr("Fact edit: before and after"));
            let pct = |v: Option<f64>| v.map_or("—".to_string(), |x| format!("{:.0}%", x * 100.0));
            let pp = |v: Option<f64>| v.map_or("—".to_string(), |x| format!("{x:.4}"));
            let rows = vec![
                (tr("Layer"), format!("{}", rep.get("layer").and_then(Json::as_i64).unwrap_or(0))),
                (tr("Answer"), format!("{} → {}", rep.at(&["before", "answer"]).and_then(Json::as_str).unwrap_or(""), rep.at(&["after", "answer"]).and_then(Json::as_str).unwrap_or(""))),
                (tr("p(new answer)"), format!("{} → {}", pp(f(rep, &["before", "p_new"])), pp(f(rep, &["after", "p_new"])))),
                (tr("p(old answer)"), format!("{} → {}", pp(f(rep, &["before", "p_old"])), pp(f(rep, &["after", "p_old"])))),
                (tr("Efficacy"), format!("{} → {}", pct(f(rep, &["before", "efficacy"])), pct(f(rep, &["after", "efficacy"])))),
                (tr("Paraphrases"), format!("{} → {}", pct(f(rep, &["before", "paraphrase"])), pct(f(rep, &["after", "paraphrase"])))),
                (tr("Neighbourhood kept"), format!("{} → {}", pct(f(rep, &["before", "neighbourhood"])), pct(f(rep, &["after", "neighbourhood"])))),
            ];
            let h = pairs(ui, p, &rows);
            if let Some(tr_) = rep.at(&["trace", "at_subject"]).and_then(Json::as_array) {
                let v: Vec<f32> = tr_.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
                let l = rep.get("layer").and_then(Json::as_i64).unwrap_or(-1);
                let y = p.y + h + 8.0;
                ui.label(Rect::new(p.x, y, p.w, 16.0), &tr("Causal trace: answer restored by each layer at the subject"), 11.5, Font::Regular, t.ink2);
                let (a, m) = (t.series_strong, t.series);
                charts::bar_chart(ui, Rect::new(p.x, y + 20.0, p.w, (p.bottom() - y - 20.0).max(40.0)), &v, &|i| format!("{i}"), &|i| if i as i64 == l { a } else { m });
            }
        }
        "steer" => {
            let p = ui.panel(r, &tr("Steering vector baked into the weights"));
            let rows = vec![
                (tr("Layer"), format!("{}", rep.get("layer").and_then(Json::as_i64).unwrap_or(0))),
                (tr("Strength"), format!("{}", rep.get("strength").and_then(Json::as_f64).unwrap_or(0.0))),
                (tr("Vector norm"), format!("{:.3}", rep.get("norm").and_then(Json::as_f64).unwrap_or(0.0))),
                (tr("From"), rep.get("from").and_then(Json::as_str).unwrap_or("").to_string()),
            ];
            pairs(ui, p, &rows);
        }
        _ => {
            let p = ui.panel(r, &tr("Report"));
            ui.paragraph(p, &rep.to_compact().chars().take(1200).collect::<String>(), 11.0, Font::Regular, t.ink2);
        }
    }
}

impl Edit {
    fn as_pipeline(&self, ctx: &Ctx) -> crate::pipeline::Pipeline {
        let model = ctx.model.as_ref().map(|m| m.path.to_string_lossy().to_string()).unwrap_or_default();
        let out = if self.output.trim().is_empty() { Edit::default_output(ctx) } else { self.output.trim().to_string() };
        crate::pipeline::recipes::edit(&model, &out, &self.recipe_json())
    }
}

impl View for Edit {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Edit")
    }
    fn group(&self) -> &'static str {
        mark("Build")
    }
    fn hint(&self) -> &'static str {
        mark("Change the model's weights on a copy: prune, bake steering, edit a behaviour or a fact, and compare")
    }
    fn section(&self) -> Section {
        Section::Build
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::TextGeneration
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }
    fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }
    fn undo_label(&self) -> Option<String> {
        (!self.undo_stack.is_empty()).then(|| tr("Weight Editor recipe"))
    }
    fn redo_label(&self) -> Option<String> {
        (!self.redo_stack.is_empty()).then(|| tr("Weight Editor recipe"))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(std::mem::replace(&mut self.recipe, prev));
        self.report = self.report.min(self.recipe.len().saturating_sub(1));
        Some(tr("Weight Editor recipe"))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(std::mem::replace(&mut self.recipe, next));
        self.report = self.report.min(self.recipe.len().saturating_sub(1));
        Some(tr("Weight Editor recipe"))
    }
    fn reset(&mut self) {
        self.job = None;
        self.result = None;
        self.output.clear();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Edit view. Recipe: {}.", self.recipe_json().to_compact().chars().take(1500).collect::<String>());
        if let Some((k, r)) = &self.result {
            s.push_str(&format!(" Last {k}: {}", r.to_compact().chars().take(2000).collect::<String>()));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! { "recipe" => self.recipe_json(), "output" => self.output.as_str(), "running" => self.busy(),
               "result" => self.result.as_ref().map_or(Json::Null, |(k, r)| obj! { "kind" => *k, "value" => r.clone() }) }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        let res = t("object", "recipe {edits, prompts}, output, running, result {kind: preview|apply, value: {preview|compare, steps, reports, output}}.");
        vec![
            ActionSpec::new("open_in_canvas", mark("Open in canvas"), "Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block.").returns("data", crate::catalog::spec::t("object", "The view's state.")),
            ActionSpec::new("recipe", mark("Set the edit recipe"), "Replace the Edit view's recipe. edits is a list of {kind, …}: remove_layers {layers | count}, prune_heads / prune_neurons {by: magnitude|activation|gradient, keep | ratio, mode: structural|zero}, shrink {heads, intermediate, by}, replace_layer {layer, from, from_layer}, steer {towards, away, layer, strength, mode: bias|rank1, llama_compatible}, direction {a, b, markers_a, markers_b, goal: a|b, state, op: scale|add, value, keep_norm, max_kl}, rome {prompt with {}, subject, target, true_target, paraphrases, neighbours, layer}, memit {requests, layers}, freeze / unfreeze {layers}. prompts are compared before and after.")
                .any("edits", "The list of edits.").req().str("prompts", "Prompts to compare, separated by |.").path("output", "Folder for the edited copy (default: next to the model).").returns("data", res.clone()),
            ActionSpec::new("add", mark("Add an edit"), "Append one edit ({kind, …} as in recipe) to the recipe.").any("edit", "The edit.").req().returns("data", res.clone()),
            ActionSpec::new("clear", mark("Clear the recipe"), "Remove every edit from the recipe.").returns("data", res.clone()),
            ActionSpec::new("preview", mark("Preview the edits"), "Work out the recipe on the open model and show its effect at runtime, without writing a copy: generations before / after, perplexity and KL, and what each edit found (layer similarity, importance, direction search, causal trace and fact scores). One model job at a time.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("apply", mark("Apply to a copy"), "Write the edited model to a new folder (never over the original; streamed a tensor at a time), then load it and compare with the original (perplexity, KL, generations). The model's licence is shown in the report.").path("output", "Folder for the copy.").long().returns("data", res.clone()),
            ActionSpec::new("export", mark("Export the copy"), "Open the written copy in Convert (quantise to GGUF, cast, shard).").returns("data", res.clone()),
            ActionSpec::new("read", mark("Read the Edit state"), "The recipe and the last preview or apply result, as data.").read_only().returns("data", res),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "open_in_canvas" => {
                ctx.to_canvas = Some(self.as_pipeline(ctx));
                ctx.open_in("Canvas", crate::workspace::Target::new());
                Some("opened on the canvas".into())
            }
            "recipe" => {
                let mut r = args.clone();
                if let Some(Json::Str(s)) = args.get("edits") {
                    r.insert("edits", Json::parse(s).ok()?);
                }
                if let Some(p) = args.get("prompts").and_then(Json::as_str) {
                    self.prompts = p.to_string();
                }
                self.push_undo();
                self.set_recipe(&r);
                Some(format!("{} edits", self.recipe.len()))
            }
            "add" => {
                let e = match args.get("edit") {
                    Some(Json::Str(s)) => Json::parse(s).ok()?,
                    Some(e) => e.clone(),
                    None => return None,
                };
                self.push_undo();
                self.recipe.push(e);
                Some(format!("{} edits", self.recipe.len()))
            }
            "clear" => {
                if !self.recipe.is_empty() {
                    self.push_undo();
                    self.recipe.clear();
                }
                Some("cleared".into())
            }
            "preview" => Some(self.start(ctx, "preview").unwrap_or_else(|e| e)),
            "apply" => {
                if let Some(o) = args.get("output").and_then(Json::as_str) {
                    self.output = o.to_string();
                }
                Some(self.start(ctx, "apply").unwrap_or_else(|e| e))
            }
            "export" => Some(self.export(ctx).unwrap_or_else(|e| e)),
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        if !self.auto_done && std::env::var_os("MODELDIVE_AUTOSTART").is_some() && !self.recipe.is_empty() && ctx.model.as_mut().and_then(|m| m.engine()).is_some() {
            self.auto_done = true;
            let what = if std::env::var("MODELDIVE_EDIT_RUN").as_deref() == Ok("apply") { "apply" } else { "preview" };
            if let Err(e) = self.start(ctx, what) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        let (body, canvas_click) = crate::components::header::header_bound(ui, r, &tr("Edit"), &tr(self.hint()), &[tr("Open in canvas")], &["open_in_canvas"]);
        if canvas_click == Some(0) {
            self.act(ctx, "open_in_canvas", &Json::object());
        }
        let Some(_engine) = need_engine(ui, ctx, body) else { return };
        // The kinds of edit as cards with a moving sign each; in a narrow window, the plain strip.
        let labels: Vec<String> = KINDS.iter().map(|k| tr(k)).collect();
        let widths: Vec<f32> = labels.iter().map(|l| sc::card_width(ui, l)).collect();
        let kinds_h = if widths.iter().sum::<f32>() + 6.0 * (KINDS.len() - 1) as f32 <= body.w {
            let mut x = 0.0;
            for (k, (l, w)) in labels.iter().zip(&widths).enumerate() {
                let tint = ui.theme.palette[k % ui.theme.palette.len()];
                if sc::card(ui, ui.at(body, x, *w, body.y, 36.0), l, KIND_SIGNS[k], tint, k == self.kind, "") {
                    self.kind = k;
                }
                x += w + 6.0;
            }
            44.0
        } else {
            if let Some(k) = crate::components::segmented_strip(ui, "edit-kinds", Rect::new(body.x, body.y, body.w, 30.0), &KINDS, self.kind) {
                self.kind = k;
            }
            38.0
        };
        let form = Rect::new(body.x, body.y + kinds_h, body.w, if matches!(KIND_IDS[self.kind], "steer" | "direction" | "rome") { 102.0 } else { 50.0 });
        self.draw_form(ui, form);
        let by = form.bottom() + 6.0;
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let mut x = body.x;
        let mut btn = |ui: &mut Ui, name: &'static str, label: &str, kind: ButtonKind, on: bool| -> bool {
            let w = ui.button_width(label) + 8.0;
            let hit = act::button_enabled(ui, name, Rect::new(x, by, w, 32.0), label, kind, on);
            x += w + 10.0;
            hit
        };
        if btn(ui, "add", &tr("Add to recipe"), ButtonKind::Normal, true) {
            self.push_undo();
            self.recipe.push(self.form.json(self.kind));
            self.report = self.recipe.len() - 1;
        }
        if btn(ui, "preview", &tr("Preview"), ButtonKind::Normal, !running && !self.recipe.is_empty()) {
            if let Err(e) = self.start(ctx, "preview") {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        if btn(ui, "apply", &tr("Apply to a copy"), ButtonKind::Primary, !running && !self.recipe.is_empty()) {
            if let Err(e) = self.start(ctx, "apply") {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        let has_copy = matches!(&self.result, Some(("apply", _)));
        if btn(ui, "export", &tr("Export via Convert"), ButtonKind::Ghost, has_copy) {
            if let Err(e) = self.export(ctx) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        if running && btn(ui, "cancel", &tr("Cancel"), ButtonKind::Ghost, true) {
            if let Some(j) = &self.job {
                j.cancel();
            }
        }
        let rest_x = x;
        if self.output.is_empty() {
            self.output = Self::default_output(ctx);
        }
        ui.text_field(id("ed-out"), Rect::new(rest_x, by, (body.right() - rest_x).max(120.0), 32.0), &mut self.output, &tr("Folder for the edited copy"));
        let area = Rect::new(body.x, by + 44.0, body.w, (r.bottom() - by - 52.0).max(240.0));
        let lw = (area.w * 0.3).clamp(240.0, 380.0);
        let left = Rect::new(area.x, area.y, lw, area.h);
        ui.text_field(id("ed-prompts"), Rect::new(left.x, left.y, left.w, 32.0), &mut self.prompts, &tr("Prompts to compare, separated by |"));
        self.draw_recipe(ui, Rect::new(left.x, left.y + 42.0, left.w, left.h - 42.0));
        let right = Rect::new(area.x + lw + 14.0, area.y, area.w - lw - 14.0, area.h);
        if self.result.is_none() && self.job.is_none() && self.recipe.is_empty() {
            // Nothing yet: the model as a stack of layers, and what the chosen kind of edit does to
            // it, played once; one sentence under it and the button that tries one.
            let now = ui.input.time;
            if self.pic_kind != self.kind {
                self.pic_kind = self.kind;
                self.pic_at = now;
            }
            let k = if now > 0.0 { ((now - self.pic_at) / 1.6).clamp(0.0, 1.0) as f32 } else { 1.0 };
            if k < 1.0 {
                ui.state.animating = true;
            }
            sc::ground(ui, right);
            let low = right.h < 300.0;
            // Under the picture: the title, the button and room for two lines of the sentence.
            let pic = Rect::new(right.x + 20.0, right.y + 14.0, right.w - 40.0, (right.h - if low { 156.0 } else { 176.0 }).max(40.0));
            if pic.h >= 70.0 {
                stack_picture(ui, pic, self.kind, 1.0 - (1.0 - k) * (1.0 - k));
            }
            let title_y = if pic.h >= 70.0 { pic.bottom() + 4.0 } else { right.y + 10.0 };
            ui.label_center(Rect::new(right.x + 12.0, title_y, right.w - 24.0, 20.0), &tr("Try one: leave out a layer"), 15.0, Font::Bold, ui.theme.ink);
            let more = tr("The app measures which layer matters least, takes it out of a copy in memory, and shows how the answers to the prompts change. The model you opened stays as it is, and nothing is written until you press Apply.");
            if right.h >= 160.0 {
                sc::caption(ui, right, &sc::one_sentence(&more), &more, if low { 6.0 } else { 12.0 });
            }
            let go = tr("Preview it");
            let bw = ui.button_width(&go).max(120.0);
            if ui.button(Rect::new(right.x + (right.w - bw) / 2.0, title_y + 28.0, bw, 32.0), &go, ButtonKind::Primary) {
                self.push_undo();
                self.kind = 0;
                self.form.layers.clear();
                self.form.count = "1".into();
                self.recipe.push(self.form.json(0));
                self.report = 0;
                if let Err(e) = self.start(ctx, "preview") {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
            return;
        }
        self.draw_result(ui, right);
    }
}

/// The model as a stack of layers, and what an edit of `kind` does to it; `k` (0 to 1) is how far
/// the edit has come.
fn stack_picture(ui: &mut Ui, r: Rect, kind: usize, k: f32) {
    let t = ui.theme.clone();
    let n = 7usize;
    let sh = (r.h / (n as f32 + 0.5)).min(42.0);
    let sw = (r.w * 0.5).clamp(120.0, 420.0).min(r.w - 80.0);
    let (x0, y0) = (r.x + (r.w - sw) / 2.0, r.y + (r.h - sh * n as f32) / 2.0);
    let dir = if ui.state.rtl { -1.0 } else { 1.0 };
    let slab = |i: usize| Rect::new(x0, y0 + (n - 1 - i) as f32 * sh, sw, sh - 5.0);
    for i in 0..n {
        let mut b = slab(i);
        let mut c = t.surface.mix(t.series, 0.22 + 0.07 * i as f32);
        match KIND_IDS[kind] {
            // The layer that matters least slides out of the stack.
            "remove_layers" if i == 4 => {
                b.x += dir * k * (r.w - sw) * 0.42;
                c = c.with_alpha(1.0 - 0.75 * k);
            }
            // Another layer takes a layer's place.
            "replace_layer" if i == 3 => c = c.mix(t.palette[1], k),
            // The layers set hard from the bottom up.
            "freeze" if (i as f32) < k * n as f32 * 0.6 => c = t.surface.mix(t.muted, 0.5),
            _ => {}
        }
        ui.canvas.fill_round_rect(b, (b.h * 0.3).min(7.0), c);
        // The parts inside a layer: heads, or more and smaller neurons. Some go out.
        let parts = match KIND_IDS[kind] {
            "prune_heads" => 6,
            "prune_neurons" => 14,
            "rome" if i == 2 => 6,
            _ => 0,
        };
        for p in 0..parts {
            let cx = b.x + b.w * (p as f32 + 0.5) / parts as f32;
            let rad = (b.h * 0.28).min(b.w / parts as f32 * 0.32);
            if KIND_IDS[kind] == "rome" {
                // One place in one layer is rewritten.
                let hit = p == 3;
                ui.canvas.fill_circle(cx, b.y + b.h / 2.0, if hit { rad * (1.0 + 0.9 * k) } else { rad }, if hit { t.surface.mix(t.warning, k) } else { t.surface.with_alpha(0.8) });
            } else {
                let out = (i * 5 + p * 3) % 4 == 0;
                ui.canvas.fill_circle(cx, b.y + b.h / 2.0, rad, t.surface.with_alpha(if out { 0.9 - 0.75 * k } else { 0.9 }));
            }
        }
    }
    let (top, bottom, mid) = (y0 - 4.0, y0 + n as f32 * sh, x0 + sw / 2.0);
    match KIND_IDS[kind] {
        // A push added on the way up through the layers.
        "steer" => {
            let y = bottom - (bottom - top) * k;
            let x = if dir < 0.0 { x0 - 26.0 } else { x0 + sw + 26.0 };
            ui.canvas.line(x, bottom, x, y, 3.0, t.warning);
            ui.canvas.fill_triangle([(x - 7.0, y + 2.0), (x + 7.0, y + 2.0), (x, y - 10.0)], t.warning);
        }
        // One direction is taken out of what flows through.
        "direction" => {
            let half = sw * 0.62 * (1.0 - 0.8 * k);
            let y = (top + bottom) / 2.0;
            ui.canvas.line(mid - half, y + half * 0.35, mid + half, y - half * 0.35, 3.0, t.critical.with_alpha(1.0 - 0.6 * k));
        }
        _ => {}
    }
}

/// A text field with its name above it, so a bare "2" says what it counts.
fn field(ui: &mut Ui, key: u64, r: Rect, value: &mut String, name: &str) {
    let muted = ui.theme.muted;
    ui.label(Rect::new(r.x + 2.0, r.y - 16.0, r.w - 4.0, 15.0), name, 11.0, Font::Regular, muted);
    ui.text_field(key, r, value, "");
}

impl Edit {
    fn export(&mut self, ctx: &mut Ctx) -> Result<String, String> {
        let Some(("apply", r)) = &self.result else { return Err(tr("Apply the recipe to a copy first.")) };
        let folder = r.at(&["output", "folder"]).and_then(Json::as_str).ok_or_else(|| tr("Apply the recipe to a copy first."))?;
        let out = PathBuf::from(folder).join("model-Q8_0.gguf").to_string_lossy().to_string();
        ctx.open_in("Convert", crate::workspace::Target::new().action("paths", obj! { "input" => folder, "output" => out.as_str() }));
        Ok(format!("{folder} opened in Convert"))
    }
}
