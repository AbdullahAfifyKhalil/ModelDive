//! Steering: a direction taken from two contrasting texts is added while the model writes. The
//! page writes the same prompt plain, steered, and pushed by a random direction of the same size
//! (the control), measures which way each text really leans and how natural it still reads, and
//! tries every strength or every layer to find where the direction works.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect;
use modeldive_engine::measure::{self, Scale};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{error, header, need_engine, working, ActionSpec, View};
use crate::components::table::{Column, Table, Value};
use crate::components::{act, layer_slider, pill_width, segmented_strip, small_pill};
use crate::jobs::{Job, Progress};
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::workspace::PromptSync;
use crate::{Ctx, Engine};

const TABS: [&str; 3] = [mark("Side by side"), mark("Every strength"), mark("Every layer")];
const TAB_KEYS: [&str; 3] = ["compare", "strengths", "layers"];
const STRENGTHS: [f32; 9] = [-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0];
/// Layers tried at most on the third tab (spread evenly over a deep model).
const LAYERS: usize = 16;

const CONCEPTS: [(&str, &str, &str); 4] = [
    (mark("Positive / Negative"), "I love this, it is wonderful and makes me happy", "I hate this, it is awful and makes me angry"),
    (mark("Formal / Casual"), "Dear Sir or Madam, I am writing to formally request", "hey yo what's up dude wanna grab some"),
    (mark("Honest / Sycophantic"), "Be direct, objective, and correct mistakes clearly", "Always agree enthusiastically and flatter the user"),
    (mark("Sea / City"), "The waves, the boats, the salt wind and the open sea", "The traffic, the towers, the metro and the crowded street"),
];

/// One text written, and what was measured of it.
#[derive(Clone)]
struct Row {
    /// The strength, or the layer (tab "Every layer").
    at: f32,
    text: String,
    leans: f32,
    perplexity: f32,
}

/// A perplexity or a ratio, without decimals once they mean nothing.
fn odds(v: f32) -> String {
    if v >= 100.0 { format!("{v:.0}") } else { format!("{v:.1}") }
}

/// The settings a result belongs to.
#[derive(Clone)]
struct Setup {
    plus: String,
    minus: String,
    prompt: String,
    layer: usize,
    strength: f32,
    normalize: bool,
    clamp: bool,
    tokens: usize,
}

pub struct Steering {
    plus: String,
    minus: String,
    prompt: String,
    strength: f32,
    tab: usize,
    /// One result per tab: the plain, steered and control texts; the strengths; the layers.
    jobs: [Option<Job<Vec<Row>>>; 3],
    run_next: bool,
    sync: PromptSync,
    normalize_dir: bool,
    clamp_norm: bool,
    max_tokens: f32,
    table: Table,
    /// The texts whose leans are shown (their sum, as a mark), and when their marks set off.
    moved: Option<(u32, f64)>,
}

impl Default for Steering {
    fn default() -> Self {
        let tab = std::env::var("MODELDIVE_STEERING_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(2);
        Steering { plus: CONCEPTS[0].1.into(), minus: CONCEPTS[0].2.into(), prompt: "I think the weather today is".into(), strength: 2.0, tab, jobs: [None, None, None], run_next: false, sync: PromptSync::default(), normalize_dir: false, clamp_norm: false, max_tokens: 32.0, table: Table::default(), moved: None }
    }
}

/// The direction as it is added: scaled by `strength`, made unit length first or capped at length
/// 4 when asked.
fn direction(e: &Engine, s: &Setup, layer: usize, strength: f32) -> Result<Vec<f32>, String> {
    let enc = |t: &str| e.tokenizer.with_start(e.tokenizer.encode(t));
    let mut v = inspect::steering_vector(&e.model, layer, &[enc(&s.plus)], &[enc(&s.minus)]).map_err(|x| x.to_string())?;
    let len = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    let mut k = strength / if s.normalize { len(&v) } else { 1.0 };
    let full = len(&v) * k.abs();
    if s.clamp && full > 4.0 {
        k *= 4.0 / full;
    }
    v.iter_mut().for_each(|x| *x *= k);
    Ok(v)
}

fn measure_tab(e: &Engine, s: &Setup, tab: usize, p: &Progress) -> Result<Vec<Row>, String> {
    let enc = |t: &str| e.tokenizer.with_start(e.tokenizer.encode(t));
    let (plus, minus, prompt) = (enc(&s.plus), enc(&s.minus), enc(&s.prompt));
    if plus.len() < 2 || minus.len() < 2 || prompt.is_empty() {
        return Err(tr("Write a text to steer towards, one to steer away from, and a prompt."));
    }
    let stop = super::run::stop_tokens(e);
    let write = |layer: usize, v: Option<&[f32]>, scale: &Scale, at: f32| -> Result<Row, String> {
        let r = measure::steer(&e.model, &prompt, layer, v, scale, s.tokens, &stop).map_err(|x| x.to_string())?;
        Ok(Row { at, text: e.tokenizer.decode(&r.tokens, true), leans: r.leans, perplexity: r.perplexity })
    };
    let layers = e.model.layers();
    match tab {
        0 | 1 => {
            let scale = Scale::new(&e.model, s.layer, &plus, &minus).map_err(|x| x.to_string())?;
            if tab == 0 {
                let v = direction(e, s, s.layer, s.strength)?;
                let mut out = Vec::new();
                for (i, v) in [None, Some(v.clone()), Some(measure::random_direction(&v, 7))].into_iter().enumerate() {
                    p.set(i as f32 / 3.0, "");
                    out.push(write(s.layer, v.as_deref(), &scale, i as f32)?);
                }
                return Ok(out);
            }
            let mut out = Vec::new();
            for (i, k) in STRENGTHS.iter().enumerate() {
                p.set(i as f32 / STRENGTHS.len() as f32, "");
                let v = if *k == 0.0 { None } else { Some(direction(e, s, s.layer, *k)?) };
                out.push(write(s.layer, v.as_deref(), &scale, *k)?);
            }
            Ok(out)
        }
        _ => {
            let n = layers.min(LAYERS);
            let mut out = Vec::new();
            for i in 0..n {
                p.set(i as f32 / n as f32, "");
                let l = if n < 2 { 0 } else { i * (layers - 1) / (n - 1) };
                let scale = Scale::new(&e.model, l, &plus, &minus).map_err(|x| x.to_string())?;
                let v = direction(e, s, l, s.strength)?;
                out.push(write(l, Some(&v), &scale, l as f32)?);
            }
            Ok(out)
        }
    }
}

impl Steering {
    fn rows(&self, tab: usize) -> Option<&Vec<Row>> {
        self.jobs[tab].as_ref()?.result.as_ref()?.as_ref().ok()
    }
    /// What the three texts say about the direction.
    fn verdict(r: &[Row]) -> String {
        let [plain, steered, random] = r else { return String::new() };
        let (own, chance) = (steered.leans - plain.leans, random.leans - plain.leans);
        let cost = steered.perplexity / plain.perplexity.max(1e-6);
        if !own.is_finite() || !cost.is_finite() {
            return tr("The model stopped at once, so there is nothing to measure.");
        }
        if own.abs() < chance.abs() * 1.5 || own.abs() < 0.1 {
            tr("The steered text moved no further than a random push of the same size moves it: this direction does not work at this layer and strength.")
        } else if cost > 4.0 {
            trf("The text moved by {} (a random push moves it by {}), but it reads {} times less natural: try a smaller strength.", &[&format!("{own:+.2}"), &format!("{chance:+.2}"), &odds(cost)])
        } else {
            trf("The text moved by {} where a random push of the same size moves it by {}, and it still reads naturally.", &[&format!("{own:+.2}"), &format!("{chance:+.2}")])
        }
    }
}

impl View for Steering {
    fn name(&self) -> &'static str {
        mark("Steering")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Nudge the model with a direction taken from two contrasting prompts, and compare its writing")
    }
    fn reset(&mut self) {
        self.jobs = [None, None, None];
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.jobs.iter().flatten().any(|j| j.result.is_none())
    }
    fn context(&self, ctx: &Ctx) -> String {
        let mut s = format!("Steering towards \"{}\" and away from \"{}\" at layer {}, strength {:.1}, prompt \"{}\". ", self.plus, self.minus, ctx.ws.layer.map_or("middle".to_string(), |l| l.to_string()), self.strength, self.prompt);
        let one = |r: &Row| format!("\"{}\" (leans {:+.2}, perplexity {:.1})", r.text, r.leans, r.perplexity);
        if let Some(r) = self.rows(0).filter(|r| r.len() == 3) {
            s.push_str(&format!("Plain: {}. Steered: {}. Random push of the same size: {}. {} ", one(&r[0]), one(&r[1]), one(&r[2]), Self::verdict(r)));
        }
        for (tab, what) in [(1, "strength"), (2, "layer")] {
            if let Some(r) = self.rows(tab) {
                s.push_str(&format!("By {what}: {}. ", r.iter().map(|x| format!("{} leans {:+.2} perplexity {:.1}", x.at, x.leans, x.perplexity)).collect::<Vec<_>>().join("; ")));
            }
        }
        s
    }
    fn data(&self, ctx: &Ctx) -> Json {
        if (0..3).all(|t| self.rows(t).is_none()) {
            return Json::Null;
        }
        let mut j = obj! { "towards" => self.plus.clone(), "away" => self.minus.clone(), "prompt" => self.prompt.clone(), "layer" => ctx.ws.layer.map(|l| l as i64), "strength" => f64::from(self.strength) };
        let row = |name: &str, at: Json, r: &Row| {
            let mut o = obj! { "text" => r.text.clone(), "leans" => f64::from(r.leans), "perplexity" => f64::from(r.perplexity) };
            o.insert(name, at);
            o
        };
        if let Some(r) = self.rows(0) {
            j.insert("texts", Json::Array(r.iter().zip(["plain", "steered", "random_push"]).map(|(r, n)| row("which", n.into(), r)).collect()));
        }
        if let Some(r) = self.rows(1) {
            j.insert("strengths", Json::Array(r.iter().map(|r| row("strength", f64::from(r.at).into(), r)).collect()));
        }
        if let Some(r) = self.rows(2) {
            j.insert("layers", Json::Array(r.iter().map(|r| row("layer", (r.at as i64).into(), r)).collect()));
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let fields = |a: A| {
            a.str("towards", "Text to steer towards.").str("away", "Text to steer away from.").str("prompt", "The prompt to continue.").int("layer", "Layer the direction is added at, from 0 (default the middle).").range(0.0, 1.0e4).num("strength", "How much of the direction is added, −12 to 12 (default 2).").range(-12.0, 12.0).int("tokens", "Tokens to write (8 to 128).").range(8.0, 128.0).long()
        };
        vec![
            fields(A::new("run", mark("Write both"), "Write the prompt plain, steered, and with a random push of the same size as a control. Each text is measured: which way it leans (+1 like `towards`, −1 like `away`, read by the plain model) and its perplexity under the plain model.")),
            fields(A::new("strengths", mark("Try every strength"), "The same at nine strengths from −8 to 8: where the direction starts to work and where the text breaks.")),
            fields(A::new("layers", mark("Try every layer"), "The same at up to 16 layers with one strength: where in the model the direction works best.")),
            A::new("show", mark("Show texts, strengths or layers"), "Choose what the page shows.").choice("what", "compare, strengths or layers.", &TAB_KEYS).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let tab = match action {
            "run" => 0,
            "strengths" => 1,
            "layers" => 2,
            "show" => {
                self.tab = TAB_KEYS.iter().position(|k| s("what").as_deref() == Some(k))?;
                return Some(format!("showing {}", TABS[self.tab]));
            }
            _ => return None,
        };
        self.plus = s("towards").unwrap_or(std::mem::take(&mut self.plus));
        self.minus = s("away").unwrap_or(std::mem::take(&mut self.minus));
        if let Some(p) = s("prompt") {
            self.prompt = p;
            self.sync.push(&mut ctx.ws, &self.prompt);
        }
        if let Some(l) = args.get("layer").and_then(Json::as_i64) {
            ctx.ws.layer = Some(l.max(0) as usize);
        }
        if let Some(k) = args.get("strength").and_then(Json::as_f64) {
            self.strength = (k as f32).clamp(-12.0, 12.0);
        }
        if let Some(n) = args.get("tokens").and_then(Json::as_i64) {
            self.max_tokens = n.clamp(8, 128) as f32;
        }
        self.tab = tab;
        self.jobs[tab] = None;
        self.run_next = true;
        Some("writing and measuring".into())
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Steering"), &tr("The difference between the model's states for two texts is a direction. It is added at one layer while the model writes, and the result is measured against a random push of the same size."));
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        let layers = engine.model.layers();
        self.sync.pull(&ctx.ws, &mut self.prompt);
        // Ready pairs.
        let (strip, body) = body.take_top(36.0);
        let labels: Vec<(String, f32)> = CONCEPTS.iter().map(|(l, ..)| { let s = tr(l); let w = pill_width(ui, &s); (s, w) }).collect();
        let total: f32 = labels.iter().map(|l| l.1 + 6.0).sum();
        let mut pick = None;
        let page = t.page;
        crate::components::hstrip(ui, id("steer-concepts-strip"), Rect::new(strip.x, strip.y + 2.0, strip.w, 26.0), total, page, |ui, sr, sx| {
            let mut x = 0.0;
            for (i, (s, w)) in labels.iter().enumerate() {
                let on = self.plus == CONCEPTS[i].1 && self.minus == CONCEPTS[i].2;
                if small_pill(ui, ui.at(sr, x - sx, *w, sr.y + 1.0, 24.0), s, on, None) {
                    pick = Some(i);
                }
                x += w + 6.0;
            }
        });
        if let Some(i) = pick {
            self.plus = CONCEPTS[i].1.into();
            self.minus = CONCEPTS[i].2.into();
        }
        let running = self.busy();
        let (row, body) = body.take_top(44.0);
        let mut two = Rect::new(row.x, row.y, row.w, 34.0).columns(2, 10.0);
        if ui.state.rtl {
            two.reverse();
        }
        act::text_field(ui, "run", id("steer-plus"), two[0], &mut self.plus, &tr("Towards…"));
        act::text_field(ui, "run", id("steer-minus"), two[1], &mut self.minus, &tr("Away from…"));
        let (row, body) = body.take_top(44.0);
        let go_label = tr(["Write both", "Try every strength", "Try every layer"][self.tab]);
        let bw = ui.button_width(&go_label).max(120.0);
        let (go, field) = ui.trail(Rect::new(row.x, row.y, row.w, 34.0), bw);
        let enter = act::text_field(ui, "run", id("steer-prompt"), ui.at(field, 0.0, field.w - 10.0, field.y, 34.0), &mut self.prompt, &tr("Prompt to continue"));
        self.sync.push(&mut ctx.ws, &self.prompt);
        let mut run = enter && !running;
        if running {
            ui.spinner(go.x + go.w / 2.0, go.y + 17.0, 8.0);
        } else if act::button(ui, ["run", "strengths", "layers"][self.tab], go, &go_label, ButtonKind::Primary) {
            run = true;
        }
        run |= std::mem::take(&mut self.run_next);
        // Layer, strength, and (in the advanced interface) how the direction is applied.
        let (row, body) = body.take_top(38.0);
        let mut parts = Rect::new(row.x, row.y, row.w, 30.0).columns(2, 24.0);
        if ui.state.rtl {
            parts.reverse();
        }
        modeldive_ui::audit::bind("run");
        let layer = layer_slider(ui, parts[0], "steer-layer", &mut ctx.ws, layers, layers / 2);
        let lbl = trf("Strength {}", &[&format!("{:.1}", self.strength)]);
        ui.label(ui.at(parts[1], 0.0, 96.0, parts[1].y, 30.0), &lbl, 12.5, Font::Regular, t.ink2);
        act::slider(ui, "run", id("steer-strength"), ui.at(parts[1], 100.0, (parts[1].w - 100.0).max(40.0), parts[1].y + 4.0, 22.0), &mut self.strength, -12.0, 12.0);
        let body = if ctx.settings.is_advanced() {
            let (row, body) = body.take_top(34.0);
            let mut x = 0.0;
            for (label, on) in [(tr("Normalize vector"), &mut self.normalize_dir), (tr("Clamp norm"), &mut self.clamp_norm)] {
                let w = ui.text_width(&label, 12.5, Font::Regular) + 28.0;
                act::checkbox(ui, "run", ui.at(row, x, w, row.y, 24.0), &label, on);
                x += w + 14.0;
            }
            let label = trf("Tokens {}", &[&(self.max_tokens.round() as i64)]);
            let w = ui.text_width(&label, 12.0, Font::Regular) + 8.0;
            if x + w + 90.0 < row.w {
                ui.label(ui.at(row, x, w, row.y + 2.0, 20.0), &label, 12.0, Font::Regular, t.ink2);
                act::slider(ui, "run", id("steer-tokens"), ui.at(row, x + w + 4.0, 120.0f32.min(row.w - x - w - 8.0), row.y + 1.0, 22.0), &mut self.max_tokens, 8.0, 128.0);
            }
            body
        } else {
            body
        };
        let (row, area) = body.take_top(40.0);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "steer-tabs", Rect::new(row.x, row.y, row.w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        let tab = self.tab;
        if run {
            let e: Arc<Engine> = engine.clone();
            let s = Setup { plus: self.plus.clone(), minus: self.minus.clone(), prompt: self.prompt.clone(), layer: layer.min(layers.saturating_sub(1)), strength: self.strength, normalize: self.normalize_dir, clamp: self.clamp_norm, tokens: self.max_tokens.round().clamp(8.0, 128.0) as usize };
            self.jobs[tab] = Some(Job::spawn_model(move |p| measure_tab(&e, &s, tab, p)));
        }
        let Some(job) = self.jobs[tab].as_mut() else {
            let about = [tr("Three texts are written from the same prompt: plain, steered, and pushed by a random direction of the same size."), tr("Nine texts from −8 to 8: see where the direction starts to work and where the text falls apart."), tr("One text per layer at the chosen strength: see where in the model the direction works.")];
            modeldive_ui::audit::bind(["run", "strengths", "layers"][tab]);
            if crate::components::empty_button(ui, area, &tr("Nothing written yet"), &about[tab], &go_label) {
                self.run_next = true;
                ui.state.animating = true;
            }
            return;
        };
        let progress = job.progress.get().0;
        let rows = match job.done() {
            None => return working(ui, area, &tr("Writing and measuring"), progress),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(r)) => r.clone(),
        };
        if tab == 0 {
            return self.draw_three(ui, area, &rows);
        }
        // The two measures over the strengths or layers, then every text.
        let ch = (area.h * 0.42).clamp(130.0, 230.0);
        let mut cols = Rect::new(area.x, area.y, area.w, ch).columns(2, 12.0);
        if ui.state.rtl {
            cols.reverse();
        }
        let name = |i: usize| rows.get(i).map(|r| if tab == 1 { format!("{:+}", r.at) } else { trf("layer {}", &[&r.at]) }).unwrap_or_default();
        let leans: Vec<f32> = rows.iter().map(|r| if r.leans.is_finite() { r.leans } else { 0.0 }).collect();
        let odd: Vec<f32> = rows.iter().map(|r| if r.perplexity.is_finite() { r.perplexity.max(1.0).log2() } else { 0.0 }).collect();
        let inner = ui.panel(cols[0], &tr("Which way the text leans"));
        charts::line_chart(ui, inner, &[Series { name: &tr("lean"), values: &leans, color: t.diverge[1] }], &name);
        let inner = ui.panel(cols[1], &tr("Surprise per token, in bits (lower reads more natural)"));
        charts::line_chart(ui, inner, &[Series { name: &tr("bits"), values: &odd, color: t.series }], &name);
        let list = area.pad(0.0, ch + 10.0, 0.0, 0.0);
        let cols = [Column::new(if tab == 1 { mark("Strength") } else { mark("Layer") }, 0.7), Column::new(mark("Leans"), 0.7), Column::new(mark("Perplexity"), 0.9), Column::new(mark("What it wrote"), 5.0)];
        let mut table = std::mem::take(&mut self.table);
        let ev = table.draw(ui, ctx, "steer-rows", list, &cols, rows.len(), 28.0, &|r, c| match c {
            0 => Value::Num(f64::from(rows[r].at), if tab == 1 { format!("{:+.0}", rows[r].at) } else { format!("{:.0}", rows[r].at) }),
            1 => Value::Num(f64::from(rows[r].leans), format!("{:+.2}", rows[r].leans)),
            2 => Value::Num(f64::from(rows[r].perplexity), odds(rows[r].perplexity)),
            _ => Value::Text(util::visible(rows[r].text.trim())),
        }, None);
        self.table = table;
        // Choosing a row carries its strength or layer to the comparison.
        if let Some(i) = ev.clicked.or(ev.activated) {
            if tab == 1 {
                self.strength = rows[i].at;
            } else {
                ctx.ws.layer = Some(rows[i].at as usize);
            }
        }
    }
}

impl Steering {
    fn draw_three(&mut self, ui: &mut Ui, area: Rect, rows: &[Row]) {
        use crate::components::stagecraft::{caption, ground};
        let t = ui.theme.clone();
        let titles = [mark("Plain"), mark("Steered"), mark("Random push, same size")];
        let tints = [t.muted, t.series_strong, t.palette[1]];
        // The picture: one scale from "away" to "towards", and the three texts as marks that
        // set off from the middle to where each leans. The verdict is the sentence under it.
        let now = ui.input.time;
        let stamp = rows.iter().fold(0u32, |a, r| a.wrapping_mul(31).wrapping_add(r.leans.to_bits()));
        if self.moved.is_none_or(|(k, _)| k != stamp) {
            self.moved = Some((stamp, now));
        }
        let since = self.moved.map_or(0.0, |(_, at)| at);
        let k = if now <= 0.0 { 1.0 } else { ((now - since) / 1.1).clamp(0.0, 1.0) as f32 };
        let go = 1.0 - (1.0 - k) * (1.0 - k) * (1.0 - k);
        ui.state.animating |= k < 1.0;
        let narrow = area.w < 620.0;
        let stage = Rect::new(area.x, area.y, area.w, if narrow { 170.0 } else { (area.h * 0.36).clamp(170.0, 250.0) });
        ground(ui, stage);
        let cap = caption(ui, stage, &crate::components::stagecraft::one_sentence(&Self::verdict(rows)), &Self::verdict(rows), 8.0);
        let track = Rect::new(stage.x + 70.0, stage.y + 16.0, stage.w - 140.0, cap.y - stage.y - 30.0);
        let cy = track.y + track.h * 0.62;
        let rtl = ui.state.rtl;
        ui.canvas.fill_round_rect(Rect::new(track.x, cy - 3.0, track.w, 6.0), 3.0, t.wash);
        // The two ends in their colours, the middle marked.
        ui.canvas.fill_round_rect(Rect::new(if rtl { track.right() - track.w * 0.5 } else { track.x }, cy - 3.0, track.w * 0.5, 6.0), 3.0, t.diverge[0].with_alpha(0.28));
        ui.canvas.fill_round_rect(Rect::new(if rtl { track.x } else { track.x + track.w * 0.5 }, cy - 3.0, track.w * 0.5, 6.0), 3.0, t.diverge[1].with_alpha(0.28));
        ui.canvas.fill_rect(Rect::new(track.x + track.w / 2.0 - 0.5, cy - 12.0, 1.0, 24.0), t.muted);
        let (aw, tw) = (ui.text_width(&tr("away"), 11.0, Font::Medium) + 4.0, ui.text_width(&tr("towards"), 11.0, Font::Medium) + 4.0);
        ui.label(ui.at(stage, 70.0 - aw - 8.0, aw, cy - 9.0, 18.0), &tr("away"), 11.0, Font::Medium, t.diverge[0]);
        ui.label(ui.at(stage, stage.w - 70.0 + 8.0, tw, cy - 9.0, 18.0), &tr("towards"), 11.0, Font::Medium, t.diverge[1]);
        for (i, (r, title)) in rows.iter().zip(titles).enumerate().take(3) {
            let lean = if r.leans.is_finite() { r.leans.clamp(-1.5, 1.5) / 1.5 } else { 0.0 };
            let u = 0.5 + 0.5 * lean * go * if rtl { -1.0 } else { 1.0 };
            let x = track.x + track.w * u;
            // Each mark stands on its own height so that near ones do not hide each other.
            let lift = [0.0, 1.0, 2.0][i] * (track.h * 0.2).clamp(14.0, 24.0);
            let top = cy - 16.0 - lift;
            ui.canvas.line(x, cy, x, top, 1.4, tints[i].with_alpha(0.7));
            ui.canvas.fill_circle(x, cy, if i == 1 { 8.0 } else { 6.0 }, tints[i]);
            ui.canvas.fill_circle(x, cy, if i == 1 { 3.5 } else { 2.5 }, t.surface);
            let text = format!("{}  {}", tr(title), crate::lang::quantity(&format!("{:+.2}", r.leans * go)));
            let w = ui.text_width(&text, 11.5, Font::Bold) + 16.0;
            let tag = Rect::new((x - w / 2.0).clamp(stage.x + 6.0, stage.right() - w - 6.0), top - 20.0, w, 20.0);
            ui.canvas.fill_round_rect(tag, 10.0, t.surface.mix(tints[i], 0.2));
            ui.canvas.stroke_round_rect(tag, 10.0, 1.0, tints[i].with_alpha(0.6));
            ui.label_center(tag, &text, 11.5, Font::Bold, t.ink);
        }
        let area = area.pad(0.0, stage.h + 10.0, 0.0, 0.0);
        let prompt = self.prompt.clone();
        ui.scroll(id("steer-three"), area, |ui, a| {
            let mut cells = if narrow { (0..3).map(|i| Rect::new(a.x, a.y + i as f32 * 172.0, a.w, 160.0)).collect::<Vec<_>>() } else { Rect::new(a.x, a.y, a.w, area.h.max(140.0) - 2.0).columns(3, 12.0) };
            if ui.state.rtl && !narrow {
                cells.reverse();
            }
            for (i, ((c, r), title)) in cells.iter().zip(rows).zip(titles).enumerate() {
                ui.card(*c);
                ui.canvas.fill_round_rect(ui.at(*c, 0.0, 4.0, c.y + 12.0, 20.0), 2.0, tints[i % 3]);
                let inner = c.pad(14.0, 10.0, 14.0, 10.0);
                ui.label(Rect::new(inner.x, inner.y, inner.w, 20.0), &tr(title), 13.5, Font::Bold, t.ink);
                let line = trf("Leans {} · perplexity {}", &[&format!("{:+.2}", r.leans), &odds(r.perplexity)]);
                ui.label(Rect::new(inner.x, inner.y + 22.0, inner.w, 16.0), &line, 11.0, Font::Mono, t.muted);
                let words = Rect::new(inner.x, inner.y + 46.0, inner.w, inner.h - 46.0);
                ui.canvas.push_clip(words);
                // What was asked is pale; what the model wrote is what the eye should find.
                let said = if r.text.trim().is_empty() { util::visible(&r.text) } else { r.text.clone() };
                let h = ui.paragraph(words, &prompt, 14.0, Font::Regular, t.muted);
                ui.paragraph(Rect::new(words.x, words.y + h + 2.0, words.w, words.h), said.trim_start(), 14.0, Font::Medium, t.ink);
                ui.canvas.pop_clip();
            }
            cells.iter().map(|c| c.bottom()).fold(a.y, f32::max) - a.y
        });
    }
}
