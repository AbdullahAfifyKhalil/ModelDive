//! Routing: how a mixture-of-experts model shares its work. How evenly each layer spreads the
//! tokens and which experts idle, which words each expert is for, and what an expert is worth:
//! the model reads the text again without it and the rise of its loss is measured.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect;
use modeldive_engine::measure::{self, Load};
use modeldive_engine::model::{Controls, Record};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, Font, Ui};

use super::{empty, error, header, need_engine, working, ActionSpec, View};
use crate::components::table::{Column, Table, Value};
use crate::components::{prompt_box, segmented_strip, stat};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::workspace::PromptSync;
use crate::Ctx;

const TABS: [&str; 3] = [mark("Who does the work"), mark("Token by token"), mark("What each expert is worth")];
const TAB_KEYS: [&str; 3] = ["load", "tokens", "worth"];

const TEXTS: [(&str, &str); 4] = [
    (mark("Code and Arabic"), "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)  # و بالعربية"),
    (mark("A story"), "The old sailor told the children about the night the lighthouse went dark and the whole village rowed out with lamps."),
    (mark("Numbers"), "In 1987 the bridge carried 41,300 cars a day; by 2024 it carried 118,650, a rise of 187 percent."),
    (mark("Medicine"), "The patient received 5 mg of the drug twice a day and the fever fell within 48 hours."),
];

struct Res {
    ids: Vec<u32>,
    tokens: Vec<String>,
    routing: Vec<Vec<f32>>,
    loads: Vec<Load>,
    experts: usize,
    per_token: usize,
}

pub struct Routing {
    text: String,
    tab: usize,
    job: Option<Job<Arc<Res>>>,
    /// Loss with all experts and the rise without each, for one layer.
    worth: Option<(usize, Job<(f32, Vec<f32>)>)>,
    /// Which of the layers with experts is shown (they are not every layer, so not the shared one).
    row: usize,
    expert: usize,
    sync: PromptSync,
    table: Table,
}

impl Default for Routing {
    fn default() -> Self {
        Routing { text: TEXTS[0].1.into(), tab: 0, job: None, worth: None, row: 0, expert: 0, sync: PromptSync::default(), table: Table::default() }
    }
}

impl Routing {
    fn res(&self) -> Option<&Arc<Res>> {
        self.job.as_ref()?.result.as_ref()?.as_ref().ok()
    }
    /// The words an expert is used for, strongest first, each once.
    fn words(r: &Res, l: &Load, e: usize) -> String {
        let mut seen: Vec<&str> = Vec::new();
        for (p, _) in l.best.get(e).into_iter().flatten() {
            if let Some(w) = r.tokens.get(*p) {
                if !seen.contains(&w.as_str()) {
                    seen.push(w);
                }
            }
        }
        seen.iter().take(8).copied().collect::<Vec<_>>().join("  ")
    }
}

impl View for Routing {
    fn name(&self) -> &'static str {
        mark("Routing")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("For mixture-of-experts models: which experts each token is sent to, and what each is worth")
    }
    fn reset(&mut self) {
        self.job = None;
        self.worth = None;
        self.row = 0;
        self.expert = 0;
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.worth.as_ref().is_some_and(|j| j.1.result.is_none())
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Routing of \"{}\" through the experts. ", self.text);
        let Some(r) = self.res() else { return s };
        s.push_str(&format!("{} experts, {} chosen per token. ", r.experts, r.per_token));
        if let Some(l) = r.loads.get(self.row) {
            s.push_str(&format!("Layer {}: balance {:.2} (1 is even), {} experts idle. ", l.layer, l.balance, l.idle));
            s.push_str(&format!("Expert {} is used most for: {}. ", self.expert, Self::words(r, l, self.expert)));
        }
        if let Some((l, Some(Ok((all, w))))) = self.worth.as_ref().map(|(l, j)| (l, j.result.as_ref())) {
            s.push_str(&format!("Without an expert of layer {l} the loss ({all:.3}) rises by: {}.", w.iter().enumerate().map(|(e, v)| format!("{e}: {v:+.3}")).collect::<Vec<_>>().join(", ")));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(r) = self.res() else { return Json::Null };
        let mut j = obj! {
            "prompt" => self.text.clone(), "experts" => r.experts, "chosen_per_token" => r.per_token,
            "layers" => Json::Array(r.loads.iter().map(|l| obj! { "layer" => l.layer, "balance" => f64::from(l.balance), "idle" => l.idle, "share" => Json::Array(l.share.iter().map(|v| Json::from(f64::from(*v))).collect()) }).collect())
        };
        if let Some(l) = r.loads.get(self.row) {
            j.insert("layer", l.layer);
            j.insert("tokens", Json::Array(r.tokens.iter().enumerate().map(|(i, t)| obj! { "position" => i, "token" => t.clone(), "router" => Json::Array(r.routing[l.layer][i * r.experts..(i + 1) * r.experts].iter().map(|v| Json::from(f64::from(*v))).collect()) }).collect()));
        }
        if let Some((l, Some(Ok((all, w))))) = self.worth.as_ref().map(|(l, j)| (l, j.result.as_ref())) {
            j.insert("worth_layer", *l);
            j.insert("loss_with_all", f64::from(*all));
            j.insert("worth", Json::Array(w.iter().enumerate().map(|(e, v)| obj! { "expert" => e, "loss_rise_without" => f64::from(*v) }).collect()));
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        vec![
            A::new("run", mark("Route the prompt again"), "Mixture-of-experts models: route a prompt and report, per layer, each expert's share of the work, how even it is, which experts idle and the words each is used for.").str("prompt", "The text.").long(),
            A::new("worth", mark("Measure what each expert is worth"), "Read the text again without each expert of one layer in turn: how much the loss rises (nats per token).").int("layer", "A layer with experts, from 0 (default the one shown).").range(0.0, 1.0e4).long(),
            A::new("neurons", mark("Open Neuron biographies"), "Open the view for a model without experts: what its feed-forward neurons react to."),
            A::new("show", mark("Show the load, the tokens or the worth"), "Choose what the page shows, the layer and the expert.").choice("what", "load, tokens or worth.", &TAB_KEYS).int("layer", "A layer with experts.").range(0.0, 1.0e4).int("expert", "Expert, from 0.").range(0.0, 1.0e5),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action == "neurons" {
            ctx.open_in("Neuron biographies", crate::workspace::Target::new());
            return Some("opening Neuron biographies".into());
        }
        let int = |k: &str| args.get(k).and_then(Json::as_i64).map(|v| v.max(0) as usize);
        if action == "run" {
            self.job = None;
            self.worth = None;
            if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                self.text = p.to_string();
            }
            return Some(format!("routing \"{}\"", self.text));
        }
        if let (Some(l), Some(r)) = (int("layer"), self.res()) {
            match r.loads.iter().position(|x| x.layer == l) {
                Some(k) => self.row = k,
                None => return Some(format!("layer {l} has no experts")),
            }
        }
        match action {
            "worth" => {
                self.tab = 2;
                self.worth = None;
                Some("reading the text again without each expert".into())
            }
            "show" => {
                if let Some(k) = args.get("what").and_then(Json::as_str).and_then(|w| TAB_KEYS.iter().position(|k| *k == w)) {
                    self.tab = k;
                }
                if let Some(e) = int("expert") {
                    self.expert = e;
                }
                Some(format!("showing {}", TABS[self.tab]))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Routing"), &tr("A mixture of experts sends every token to a few of its feed-forward networks. See how evenly the work is shared, which words each expert is for, and what is lost without it."));
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        if engine.model.experts == 0 {
            modeldive_ui::audit::bind("neurons");
            if crate::components::empty_button(ui, body, &tr("No experts"), &tr("This model is dense: every token uses the same feed-forward weights. Open Neuron biographies to see what its feed-forward neurons react to."), &tr("Open Neuron biographies")) {
                ctx.open_in("Neuron biographies", crate::workspace::Target::new());
            }
            return;
        }
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let (row, body) = body.take_top(32.0);
        let mut x = 0.0;
        let mut pick = None;
        for (i, (name, text)) in TEXTS.iter().enumerate() {
            let s = tr(name);
            let w = crate::components::pill_width(ui, &s);
            if x + w > row.w {
                break;
            }
            if crate::components::small_pill(ui, ui.at(row, x, w, row.y, 24.0), &s, self.text == *text, None) {
                pick = Some(i);
            }
            x += w + 6.0;
        }
        if let Some(i) = pick {
            self.text = TEXTS[i].1.into();
        }
        if prompt_box(ui, Rect::new(body.x, body.y, body.w, 34.0), ("route-text", &tr("Route")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() || (pick.is_some() && !running) {
            self.worth = None;
            let e = engine.clone();
            let text = self.text.clone();
            self.job = Some(Job::spawn_model(move |_| {
                let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                if ids.is_empty() {
                    return Err(tr("The prompt produced no tokens."));
                }
                let p = inspect::probe(&e.model, &ids, &Controls::default(), Record { routing: true, ..Default::default() }).map_err(|x| x.to_string())?;
                let tokens = ids.iter().map(|&i| util::visible(&e.tokenizer.decode(&[i], false))).collect();
                let (experts, per_token) = (e.model.experts, e.model.experts_per_token);
                let loads = measure::loads(&p, experts, per_token, 24);
                Ok(Arc::new(Res { ids, tokens, routing: p.routing, loads, experts, per_token }))
            }));
        }
        let area = body.pad(0.0, 46.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        let res = match job.done() {
            None => return working(ui, area, &tr("Following every token"), 0.0),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(v)) => v.clone(),
        };
        if res.loads.is_empty() {
            return empty(ui, area, &tr("No routing recorded"), &tr("No layer of this model reported router choices."));
        }
        // The shared layer, when it is one with experts.
        if let Some(k) = ctx.ws.layer.and_then(|l| res.loads.iter().position(|x| x.layer == l)) {
            self.row = k;
        }
        self.row = self.row.min(res.loads.len() - 1);
        self.expert = self.expert.min(res.experts - 1);
        let load = &res.loads[self.row];
        let (row, area) = area.take_top(40.0);
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "route-tabs", Rect::new(row.x, row.y, row.w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        let (tiles, area) = area.take_top(62.0);
        let mut cols = tiles.columns(4, 10.0);
        if ui.state.rtl {
            cols.reverse();
        }
        stat(ui, cols[0], &tr("Experts · chosen per token"), &format!("{} · {}", res.experts, res.per_token));
        stat(ui, cols[1], &tr("Layer shown"), &load.layer.to_string());
        stat(ui, cols[2], &tr("Evenness (100% is even)"), &format!("{:.0}%", load.balance * 100.0));
        stat(ui, cols[3], &tr("Experts left idle"), &load.idle.to_string());
        let n = res.tokens.len();
        match self.tab {
            0 => {
                let (map_r, low) = area.take_top((area.h * 0.45).max(140.0));
                let usage: Vec<f32> = res.loads.iter().flat_map(|l| l.share.iter().copied()).collect();
                let inner = ui.panel(Rect::new(map_r.x, map_r.y, map_r.w, map_r.h - 12.0), &tr("Expert use per layer (rows: layers, columns: experts)"));
                if let Some((row, c)) = charts::heatmap(ui, inner, &usage, res.loads.len(), res.experts, false, &|r, c, v| trf("layer {}, expert {}: {}% on average", &[&res.loads[r].layer, &c, &format!("{:.1}", v * 100.0)])) {
                    if ui.input.pressed {
                        self.row = row;
                        self.expert = c;
                        ctx.ws.layer = Some(res.loads[row].layer);
                    }
                }
                let cols = [Column::new(mark("Expert"), 0.6), Column::new(mark("Share of the work"), 1.0), Column::new(mark("Used most for"), 4.0)];
                let mut table = std::mem::take(&mut self.table);
                let ev = table.draw(ui, ctx, "route-experts", low, &cols, res.experts, 26.0, &|e, c| match c {
                    0 => Value::Num(e as f64, e.to_string()),
                    1 => Value::Num(f64::from(load.share[e]), format!("{:.1}%", load.share[e] * 100.0)),
                    _ => Value::Text(Self::words(&res, load, e)),
                }, None);
                self.table = table;
                if let Some(e) = ev.clicked {
                    self.expert = e;
                }
            }
            1 => {
                let v = &res.routing[load.layer];
                let inner = ui.panel(area, &trf("Layer {}: the weight each token gives every expert", &[&load.layer]));
                ui.scroll(id("route-tokens"), inner, |ui, a| {
                    let step = (inner.h / n as f32).clamp(16.0, 30.0);
                    let (names, map) = Rect::new(a.x, a.y, a.w, step * n as f32).take_left(110.0);
                    charts::heatmap(ui, map, &v[..n * res.experts], n, res.experts, false, &|r, c, w| trf("“{}” → expert {}: {}%", &[&res.tokens[r], &c, &format!("{:.1}", w * 100.0)]));
                    for (i, tk) in res.tokens.iter().enumerate() {
                        ui.label_right(Rect::new(names.x, map.y + i as f32 * step, names.w - 6.0, step), tk, 11.0, Font::Mono, t.ink2);
                    }
                    step * n as f32 + 6.0
                });
            }
            _ => {
                if self.worth.as_ref().is_none_or(|w| w.0 != load.layer) {
                    let (e, r, l) = (engine.clone(), res.clone(), load.layer);
                    self.worth = Some((l, Job::spawn_model(move |p| measure::expert_worth(&e.model, &r.ids, l, &|f| p.set(f as f32, "")).map_err(|x| x.to_string()))));
                }
                let Some((_, job)) = self.worth.as_mut() else { return };
                let progress = job.progress.get().0;
                let (all, w) = match job.done() {
                    None => return working(ui, area, &tr("Reading the text without each expert"), progress),
                    Some(Err(e)) => return error(ui, area, &e.clone()),
                    Some(Ok(v)) => v.clone(),
                };
                let h = ui.paragraph(Rect::new(area.x, area.y, area.w.min(860.0), 40.0), &trf("With all its experts the model's loss on this text is {}. Each bar is how much it rises when one expert of layer {} may not be chosen and its tokens go to the others. A bar near zero is an expert this text does not need.", &[&format!("{all:.3}"), &load.layer]), 12.5, Font::Regular, t.ink2);
                let inner = ui.panel(area.pad(0.0, h + 14.0, 0.0, 0.0), &tr("Loss added without each expert (nats per token)"));
                let hit = charts::bar_chart(ui, inner, &w, &|i| i.to_string(), &|i| if i == self.expert { t.diverge[1] } else { t.series });
                if let Some(e) = hit.filter(|_| ui.input.pressed) {
                    self.expert = e;
                }
            }
        }
    }
}
