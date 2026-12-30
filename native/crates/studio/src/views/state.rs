//! State: what a recurrent language model (Mamba, RWKV) keeps from token to token.
//!
//! Such a model has no attention to look back with; each layer carries a fixed-size state that
//! every token updates. The heat map shows one layer's state over the prompt — its size, the
//! fraction kept from one token to the next (decay), or the input gate (Mamba's Δ, RWKV's
//! receptance) — with channels sorted so the ones that hold information longest are on top. The
//! side panel lists those channels with their half-life: how many tokens it takes them to forget
//! half of what they hold.

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_engine::inspect;
use modeldive_engine::model::{Controls, Record};
use modeldive_engine::recur::{half_life, Memory};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::{error, header, need_engine, working, View};
use crate::components::{layer_slider, prompt_box, segmented};
use crate::jobs::Job;
use crate::util;
use crate::workspace::PromptSync;
use crate::Ctx;

const TABS: [&str; 3] = [mark("State size"), mark("Kept per token"), mark("Gate")];

pub struct StateRes {
    tokens: Vec<String>,
    layers: Vec<Memory>,
    rwkv: bool,
    /// Floats of state per layer, and in all.
    per_layer: Vec<usize>,
}

pub struct StateView {
    text: String,
    job: Option<Job<Arc<StateRes>>>,
    sync: PromptSync,
    tab: usize,
}

impl Default for StateView {
    fn default() -> Self {
        let tab = std::env::var("MODELDIVE_STATE_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(2);
        StateView { text: "Alice put the key in the drawer. Later, Bob asked where the key was, and Alice said it was in the".into(), job: None, sync: PromptSync::default(), tab }
    }
}

/// Per channel: the mean half-life over the prompt (tokens; capped for display).
fn lives(m: &Memory, n: usize) -> Vec<f32> {
    let c = m.channels;
    (0..c).map(|ch| (0..n).map(|t| half_life(m.decay[t * c + ch]).min(1e4)).sum::<f32>() / n.max(1) as f32).collect()
}

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

fn life_text(h: f32) -> String {
    if h >= 1e4 {
        "∞".into()
    } else if h >= 100.0 {
        format!("{h:.0}")
    } else {
        format!("{h:.1}")
    }
}

impl View for StateView {
    fn name(&self) -> &'static str {
        mark("State")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("The recurrent state per layer over the prompt: which channels remember longest")
    }
    fn reset(&mut self) {
        self.job = None;
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn context(&self, ctx: &Ctx) -> String {
        let mut s = format!("State view on \"{}\", showing {}. ", self.text, TABS[self.tab]);
        if let Some(Some(Ok(res))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            let n = res.tokens.len();
            let all: Vec<String> = res.layers.iter().map(|m| format!("layer {} median half-life {} tokens", m.layer, life_text(median(lives(m, n))))).collect();
            s.push_str(&all.join("; "));
            if let Some(l) = ctx.ws.layer {
                s.push_str(&format!(". Layer {l} is selected."));
            }
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> modeldive_core::Json {
        use modeldive_core::{obj, Json};
        let Some(Some(Ok(res))) = self.job.as_ref().map(|j| j.result.as_ref()) else { return Json::Null };
        let n = res.tokens.len();
        let mean = |v: &[f32]| v.iter().map(|x| f64::from(*x)).sum::<f64>() / v.len().max(1) as f64;
        let rows = res.layers.iter().map(|m| {
            let c = m.channels.max(1);
            let per = |v: &[f32]| Json::Array(v.chunks(c).map(|x| Json::from(mean(x))).collect());
            let l = lives(m, n);
            let long = l.iter().filter(|h| **h > n as f32).count() as f64 / l.len().max(1) as f64;
            obj! { "layer" => m.layer, "channels" => m.channels, "median_half_life" => f64::from(median(l)), "share_outliving_the_text" => long, "size_per_token" => per(&m.norm), "gate_per_token" => per(&m.gate) }
        });
        obj! { "prompt" => self.text.clone(), "tokens" => Json::Array(res.tokens.iter().map(|t| Json::from(t.clone())).collect()), "layers" => Json::Array(rows.collect()) }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Read the state again"), "Recurrent models (Mamba, RWKV): read every layer's state over a prompt; the context lists memory half-lives.").str("prompt", "The text.").long(),
            A::new("layer", mark("Choose the layer"), "Choose the layer whose state the State view shows (the shared layer).").int("layer", "Layer number, from 0.").req(),
            A::new("tab", mark("Show size, decay or gate"), "Show one State tab: state size, memory decay (half-lives) or gates.").int("tab", "0 size, 1 decay, 2 gate.").req().range(0.0, 2.0),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        match action {
            "run" => {
                self.job = None;
                if let Some(p) = args.get("prompt").and_then(modeldive_core::Json::as_str) {
                    self.text = p.to_string();
                }
                Some(format!("reading the state for \"{}\"", self.text))
            }
            "layer" => {
                let l = args.get("layer").and_then(modeldive_core::Json::as_i64)?;
                _ctx.ws.layer = Some(l.max(0) as usize);
                Some(format!("layer {l}"))
            }
            "tab" => {
                self.tab = args.get("tab").and_then(modeldive_core::Json::as_i64).unwrap_or(0).clamp(0, 2) as usize;
                Some(format!("showing {}", TABS[self.tab]))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("State"), &tr("This model has no attention: each layer carries a fixed-size state that every token updates. Channels that keep most of their state per token remember longest; their half-life is how many tokens it takes to forget half."));
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        if !engine.model.blocks.iter().any(|b| b.recur.is_some() || b.mamba.is_some()) {
            return super::empty(ui, body, &tr("No recurrent layers"), &tr("The State view is for Mamba and RWKV models; this model mixes tokens with attention."));
        }
        let running = self.job.as_mut().is_some_and(|j| j.running());
        if prompt_box(ui, Rect::new(body.x, body.y, body.w, 34.0), ("state-text", &tr("Read")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() {
            let text = self.text.clone();
            let e = engine.clone();
            self.job = Some(Job::spawn_model(move |_| {
                let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                let p = inspect::probe(&e.model, &ids, &Controls::default(), Record { memory: true, ..Default::default() }).map_err(|x| x.to_string())?;
                let tokens = ids.iter().map(|&i| util::visible(&e.tokenizer.decode(&[i], false))).collect();
                let per_layer = e.model.blocks.iter().map(|b| b.state_floats()).collect();
                Ok(Arc::new(StateRes { tokens, layers: p.memory, rwkv: e.model.model_type.starts_with("rwkv"), per_layer }))
            }));
        }
        let area = body.pad(0.0, 46.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        let res = match job.done() {
            None => return working(ui, area, &tr("Reading the state of every layer"), 0.0),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(res)) => res.clone(),
        };
        let n = res.tokens.len();
        if res.layers.is_empty() || n == 0 {
            return super::empty(ui, area, &tr("No recurrent layers"), &tr("The State view is for Mamba and RWKV models; this model mixes tokens with attention."));
        }
        let (top, area) = area.take_top(36.0);
        modeldive_ui::audit::bind("tab");
        let seg_w = 420.0f32.min(top.w * 0.52);
        if let Some(k) = segmented(ui, Rect::new(top.x, top.y, seg_w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        modeldive_ui::audit::bind("layer");
        let slider_x = top.x + seg_w + 10.0;
        let li = layer_slider(ui, Rect::new(slider_x, top.y, (top.right() - slider_x).max(0.0), 30.0), "state-layer", &mut ctx.ws, res.layers.len(), res.layers.len() / 2);
        let m = &res.layers[li.min(res.layers.len() - 1)];
        let c = m.channels;
        if c == 0 || m.norm.len() < n * c || m.decay.len() < n * c || m.gate.len() < n * c {
            return super::empty(ui, area, &tr("No recurrent state recorded"), &tr("This layer reported no channel data."));
        }
        let life = lives(m, n);
        let mut order: Vec<usize> = (0..c).collect();
        order.sort_by(|a, b| life[*b].total_cmp(&life[*a]));
        let side = 280.0f32.min(area.w * 0.32);
        let map = Rect::new(area.x, area.y, area.w - side - 16.0, (area.h - 96.0).max(120.0));
        let gate_name = if res.rwkv { tr("receptance") } else { tr("Δ (step size)") };
        // The heat map: rows are channel bins (longest memory first), columns are tokens.
        let rows = c.min(64);
        let label_w = 64.0;
        let cell_w = ((map.w - label_w) / n as f32).max(1.0);
        let cell_h = (map.h - 24.0) / rows as f32;
        let value = |t: usize, ch: usize| -> f32 {
            match self.tab {
                0 => m.norm[t * c + ch],
                1 => m.decay[t * c + ch],
                _ => m.gate[t * c + ch],
            }
        };
        let mut grid = vec![0f32; rows * n];
        for (b, row) in grid.chunks_mut(n).enumerate() {
            let chans = &order[b * c / rows..((b + 1) * c / rows).max(b * c / rows + 1)];
            for (tk, v) in row.iter_mut().enumerate() {
                *v = chans.iter().map(|&ch| value(tk, ch)).sum::<f32>() / chans.len() as f32;
            }
        }
        let (lo, hi) = grid.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
        let (lo, hi) = if self.tab == 1 { (0.0, 1.0) } else { (lo.min(0.0), hi.max(1e-9)) };
        for (b, row) in grid.chunks(n).enumerate() {
            let y = map.y + 24.0 + b as f32 * cell_h;
            for (tk, v) in row.iter().enumerate() {
                let cell = Rect::new(map.x + label_w + tk as f32 * cell_w, y, (cell_w - 1.0).max(1.0), (cell_h - 0.5).max(1.0));
                let k = ((v - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0);
                ui.canvas.fill_rect(cell, t.sequential(k.powf(0.7)));
                if ui.hover(cell) {
                    let first = order[b * c / rows];
                    ui.tip_here(trf("Channel {} (half-life {} tokens), after “{}”: {}", &[&first, &life_text(life[first]), &res.tokens[tk], &format!("{v:.3}")]));
                }
            }
        }
        ui.label(Rect::new(map.x, map.y + 24.0, label_w - 6.0, 16.0), &tr("longest"), 11.0, Font::Regular, t.muted);
        ui.label(Rect::new(map.x, map.y + map.h - 16.0, label_w - 6.0, 16.0), &tr("shortest"), 11.0, Font::Regular, t.muted);
        // Token labels along the top, thinned to fit.
        let every = ((44.0 / cell_w).ceil() as usize).max(1);
        for (tk, s) in res.tokens.iter().enumerate().step_by(every) {
            ui.label(Rect::new(map.x + label_w + tk as f32 * cell_w, map.y, (cell_w * every as f32).max(40.0), 20.0), s, 10.5, Font::Mono, t.ink2);
        }
        // The gate per token, under the map.
        let strip = Rect::new(map.x + label_w, map.y + map.h + 26.0, map.w - label_w, 56.0);
        ui.label(Rect::new(map.x + label_w, map.y + map.h + 6.0, map.w - label_w, 16.0), &trf("{}, mean over the channels, per token", &[&gate_name]), 11.0, Font::Regular, t.muted);
        let gates: Vec<f32> = (0..n).map(|tk| (0..c).map(|ch| m.gate[tk * c + ch]).sum::<f32>() / c as f32).collect();
        let gmax = gates.iter().fold(1e-9f32, |a, v| a.max(v.abs()));
        let line: Vec<(f32, f32)> = gates.iter().enumerate().map(|(tk, g)| (strip.x + (tk as f32 + 0.5) * cell_w, strip.bottom() - g.abs() / gmax * (strip.h - 6.0))).collect();
        ui.canvas.fill_under(&line, strip.bottom(), t.series.with_alpha(0.18));
        ui.canvas.polyline(&line, 1.8, t.series);
        if let Some(peak) = (0..n).max_by(|a, b| gates[*a].abs().total_cmp(&gates[*b].abs())) {
            ui.canvas.fill_circle(line[peak].0, line[peak].1, 4.0, t.series_strong);
        }
        for (tk, g) in gates.iter().enumerate() {
            let col = Rect::new(strip.x + tk as f32 * cell_w, strip.y, cell_w.max(1.0), strip.h);
            if ui.hover(col) {
                ui.canvas.fill_circle(line[tk].0, line[tk].1, 3.5, t.ink);
                ui.tip_here(format!("“{}”: {g:.3}", res.tokens[tk]));
            }
        }
        // The side panel: the longest memories, and the state's size.
        let panel = Rect::new(area.right() - side, area.y, side, area.h);
        ui.card(panel);
        let mut y = panel.y + 12.0;
        let px = panel.x + 14.0;
        let pw = panel.w - 28.0;
        ui.label(Rect::new(px, y, pw, 20.0), &tr("Longest memory"), 14.0, Font::Bold, t.ink);
        y += 26.0;
        // How the longest memories fade: what is left of a state after so many tokens, one
        // curve per channel, the longest one marked.
        let plot = Rect::new(px, y, pw, ((panel.bottom() - y - 250.0).clamp(70.0, 150.0)).min(panel.h * 0.3));
        let span = (life[order[0]].min(1e4) * 6.0).clamp(8.0, (n as f32).max(8.0)).round();
        ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.grid);
        ui.canvas.line(plot.x, plot.y + plot.h / 2.0, plot.right(), plot.y + plot.h / 2.0, 1.0, t.grid.with_alpha(0.6));
        let top: Vec<usize> = order.iter().take(8).copied().collect();
        for (k, &ch) in top.iter().enumerate().rev() {
            let h = life[ch].clamp(1e-3, 1e4);
            let pts: Vec<(f32, f32)> = (0..=32)
                .map(|i| {
                    let u = i as f32 / 32.0;
                    (if ui.state.rtl { plot.right() - plot.w * u } else { plot.x + plot.w * u }, plot.bottom() - plot.h * 0.5f32.powf(u * span / h))
                })
                .collect();
            if k == 0 {
                let mut under = pts.clone();
                under.sort_by(|a, b| a.0.total_cmp(&b.0));
                ui.canvas.fill_under(&under, plot.bottom(), t.series.with_alpha(0.14));
            }
            ui.canvas.polyline(&pts, if k == 0 { 2.4 } else { 1.2 }, if k == 0 { t.series_strong } else { t.series.with_alpha(0.75 - k as f32 * 0.07) });
        }
        ui.label(Rect::new(plot.x, plot.bottom() + 2.0, plot.w / 2.0, 14.0), &crate::lang::digits("0"), 10.0, Font::Mono, t.muted);
        ui.label_right(Rect::new(plot.x + plot.w / 2.0, plot.bottom() + 2.0, plot.w / 2.0, 14.0), &trf("{} tokens", &[&(span as usize)]), 10.0, Font::Mono, t.muted);
        ui.tooltip(plot, tr("This model has no attention: each layer carries a fixed-size state that every token updates. Channels that keep most of their state per token remember longest; their half-life is how many tokens it takes to forget half."));
        y += plot.h + 22.0;
        // The same channels by name, two to a line.
        let cell_w = pw / 2.0;
        for (k, &ch) in top.iter().enumerate() {
            let cell = ui.at(Rect::new(px, y, pw, 18.0), (k % 2) as f32 * cell_w, cell_w - 6.0, y + (k / 2) as f32 * 20.0, 18.0);
            let dot_x = if ui.state.rtl { cell.right() - 4.0 } else { cell.x + 4.0 };
            ui.canvas.fill_circle(dot_x, cell.y + 9.0, if k == 0 { 4.0 } else { 3.0 }, if k == 0 { t.series_strong } else { t.series.with_alpha(0.75 - k as f32 * 0.07) });
            let text = Rect::new(if ui.state.rtl { cell.x } else { cell.x + 12.0 }, cell.y, cell.w - 12.0, 18.0);
            ui.label(text, &format!("{}  {}", ch, life_text(life[ch].min(1e4))), 11.5, if k == 0 { Font::Bold } else { Font::Mono }, if k == 0 { t.ink } else { t.ink2 });
            ui.tooltip(cell, format!("{}: {}", trf("channel {}", &[&ch]), trf("{} tokens", &[&life_text(life[ch].min(1e4))])));
        }
        y += top.len().div_ceil(2) as f32 * 20.0;
        y += 10.0;
        let stats = [
            (tr("median half-life"), trf("{} tokens", &[&life_text(median(life.clone()))])),
            (tr("channels"), c.to_string()),
            (tr("state, this layer"), util::bytes(res.per_layer.get(m.layer).copied().unwrap_or(0) as f64 * 4.0)),
            (tr("state, all layers"), util::bytes(res.per_layer.iter().sum::<usize>() as f64 * 4.0)),
        ];
        for (k, v) in stats {
            ui.label(Rect::new(px, y, pw * 0.6, 18.0), &k, 12.0, Font::Regular, t.muted);
            ui.label(Rect::new(px + pw * 0.6, y, pw * 0.4, 18.0), &v, 12.0, Font::Bold, t.ink);
            y += 22.0;
        }
        ui.paragraph(Rect::new(px, y + 6.0, pw, 60.0), &tr("The state does not grow with the text: the same number of floats at token 10 and token 10 000."), 11.5, Font::Regular, t.ink2);
    }
}
