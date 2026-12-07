//! Looking inside a running model: what every layer predicts, where attention goes, which parts
//! push the answer, which experts are chosen, which positions matter (patching), and steering.

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_engine::inspect::{self, Flow, Sampling, Session};
use modeldive_engine::model::{Controls, Record};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, id2, ButtonKind, Font, Ui};

use super::{empty, error, header, need_engine, working, View};
use crate::components::{disclosure_toggle, disclosure_width, layer_slider, open_in_menu, open_in_width, pill_width, prompt_box, small_pill, OpenIn};
use crate::jobs::Job;
use crate::util;
use crate::workspace::{PromptSync, Target};
use crate::{Ctx, Engine};

/// "run" with a prompt, as the assistant and the palette ask: set it and run again.
fn act_run(text: &mut String, args: &modeldive_core::Json) -> Option<String> {
    if let Some(p) = args.get("prompt").and_then(modeldive_core::Json::as_str) {
        *text = p.to_string();
    }
    Some(format!("running on \"{text}\""))
}

/// Where a layer and head can be taken from the inside views.
fn layer_head_choices(layer: usize, head: Option<usize>, here: &str) -> Vec<OpenIn> {
    let t = |h: Option<usize>| {
        let t = Target::new().layer(layer);
        match h {
            Some(h) => t.head(h),
            None => t,
        }
    };
    // Views the open model lacks (Encode for a language model, Patching for an encoder) are
    // left out by the menu itself.
    [mark("Attention"), mark("Heads"), mark("Logit lens"), mark("Encode"), mark("Patching"), mark("Steering"), mark("Live")].into_iter().filter(|v| *v != here).map(|v| (v, t(head))).collect()
}

fn token_texts(e: &Engine, ids: &[u32]) -> Vec<String> {
    ids.iter().map(|&i| util::visible(&e.tokenizer.decode(&[i], false))).collect()
}

// ---------------------------------------------------------------------------------------------

type LensResult = (Vec<String>, super::probe::Lens);

pub struct Lens {
    text: String,
    job: Option<Job<LensResult>>,
    sync: PromptSync,
}

impl Default for Lens {
    fn default() -> Self {
        Lens { text: "The capital of France is".into(), job: None, sync: PromptSync::default() }
    }
}

impl View for Lens {
    fn name(&self) -> &'static str {
        mark("Logit lens")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        use crate::ModelKind::*;
        matches!(kind, TextGeneration | Unknown | Encoder | Translation)
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("What the model would answer if it stopped at each layer: watch the answer form")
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
        let mut s = format!("Logit lens on \"{}\". ", self.text);
        if let Some(l) = ctx.ws.layer {
            s.push_str(&format!("Layer {l} is selected. "));
        }
        if let Some(Some(Ok((tokens, lens)))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            s.push_str(&format!("{} positions × {} rows (embed + layers). ", tokens.len(), lens.len()));
        }
        s
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Run the logit lens again"), "Run the logit lens on a prompt: what each layer would predict as the next token. The context then lists the guesses by layer.").str("prompt", "The text (default: the Workspace prompt).").long(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        (action == "run").then(|| {
            self.job = None;
            act_run(&mut self.text, args)
        })?
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let encoder = super::probe::is_encoder(ctx);
        let about = if super::probe::is_seq2seq(ctx) {
            tr("The decoder's layers, read through the output head: each column is a position of the written text (the decoder reads the source through cross-attention), a cell the token that layer would write next.")
        } else if encoder {
            tr("Each row is a layer, each column a position. Read through the masked-word head, a cell shows the word that layer would put at that position, shaded by how sure it is: an encoder sees both sides at once.")
        } else {
            tr("Each row is a layer, each column a position in the prompt. A cell shows the token that layer would predict next, shaded by how sure it is.")
        };
        let body = header(ui, r, &tr("Logit lens"), &about);
        let Some(vin) = super::probe::vlm_input(ui, ctx, body) else { return };
        let probe = match &vin {
            Some(_) => None,
            None => match super::probe::need_probe(ui, ctx, body) {
                Some(p) => Some(p),
                None => return,
            },
        };
        let running = self.job.as_mut().is_some_and(|j| j.running());
        if prompt_box(ui, Rect::new(body.x, body.y, body.w, 34.0), ("lens-text", &tr("Look")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() {
            let text = self.text.clone();
            let probe = probe.clone();
            self.job = Some(Job::spawn_model(move |_| match (vin, probe) {
                (Some(v), _) => {
                    // A picture and the prompt through the chat template; the lens at the shown positions.
                    let run = super::probe::vlm_run(&v, &text)?;
                    let model = &v.vlm.llm;
                    let p = inspect::probe(model, &run.ids, &run.controls, Record { states: true, ..Default::default() }).map_err(|x| x.to_string())?;
                    let d = model.hidden;
                    let lens = p
                        .states
                        .iter()
                        .map(|st| {
                            let rows: Vec<f32> = run.shown.iter().flat_map(|&q| st[q * d..(q + 1) * d].iter().copied()).collect();
                            let logits = model.logits(&rows, run.shown.len());
                            (0..run.shown.len()).map(|i| inspect::top_k(&modeldive_engine::model::softmax_vec(&logits[i * model.vocab..(i + 1) * model.vocab]), 5).into_iter().map(|(id, q)| (util::visible(&v.vlm.tokenizer.decode(&[id], false)), q)).collect()).collect()
                        })
                        .collect();
                    Ok((run.tokens, lens))
                }
                (None, None) => Err(tr("No model")),
                (None, Some(probe)) => match probe {
                super::probe::Probe::Llm(e) => {
                    let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                    let p = inspect::probe(&e.model, &ids, &Controls::default(), Record { states: true, ..Default::default() }).map_err(|x| x.to_string())?;
                    let lens = inspect::logit_lens(&e.model, &p, 5).into_iter().map(|layer| layer.into_iter().map(|top| top.into_iter().map(|(id, p)| (util::visible(&e.tokenizer.decode(&[id], false)), p)).collect()).collect()).collect();
                    Ok((token_texts(&e, &ids), lens))
                }
                super::probe::Probe::Enc(enc) => super::probe::encoder_lens(&enc, &text, 5),
                super::probe::Probe::S2s(m) => super::probe::s2s_pass(&m, &text).map(|p| (p.target, p.lens)),
                },
            }));
        }
        let area = body.pad(0.0, 48.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        match job.done() {
            None => working(ui, area, &tr("Reading every layer"), 0.0),
            Some(Err(e)) => error(ui, area, &e.clone()),
            Some(Ok((tokens, lens))) => {
                let (tokens, lens) = (tokens.clone(), lens.clone());
                let n = tokens.len();
                let rows = lens.len();
                let (row_r, area) = area.take_top(30.0);
                crate::components::tokens::token_row(ui, ctx, row_r, &tokens, &self.text, "Logit lens");
                let chosen_token = crate::components::tokens::chosen(ctx, n);
                let mut picked_token = None;
                let label_w = 70.0;
                let col_w = ((area.w - label_w) / n.max(1) as f32).clamp(54.0, 140.0);
                let row_h = 26.0;
                let chosen = ctx.ws.layer;
                let mut picked = None;
                // Positions follow the reading direction; layer names sit on the leading side.
                let rtl = ui.state.rtl;
                let col_x = move |a: Rect, c: usize| if rtl { a.x + (n - 1 - c) as f32 * col_w } else { a.x + label_w + c as f32 * col_w };
                let name_x = move |a: Rect| if rtl { a.x + n as f32 * col_w + 6.0 } else { a.x };
                ui.scroll(id("lens-grid"), area, |ui, a| {
                    // Column heads: the prompt tokens.
                    for (c, tk) in tokens.iter().enumerate() {
                        let cell = Rect::new(col_x(a, c), a.y, col_w - 2.0, 24.0);
                        if chosen_token == Some(c) {
                            ui.canvas.fill_round_rect(cell, 4.0, t.series.with_alpha(0.18));
                        }
                        crate::components::tokens::label(ui, cell, tk, 12.0, Font::Bold, t.ink, false);
                        if ui.clicked(cell) {
                            picked_token = Some(c);
                        }
                    }
                    // Last layer at the top, like reading down from the answer.
                    for (ri, layer) in lens.iter().enumerate().rev() {
                        let y = a.y + 28.0 + (rows - 1 - ri) as f32 * row_h;
                        let name = if ri == 0 { tr("embed") } else { trf("layer {}", &[&(ri - 1)]) };
                        let row = Rect::new(a.x, y, label_w + n as f32 * col_w, row_h);
                        // The shared layer is outlined; clicking a layer's name chooses it.
                        if ri > 0 && chosen == Some(ri - 1) {
                            ui.canvas.stroke_round_rect(row.inset(-1.0), 4.0, 2.0, t.series);
                        }
                        let name_r = Rect::new(name_x(a), y, label_w - 6.0, row_h);
                        if ri > 0 && ui.clicked(name_r) {
                            picked = Some(ri - 1);
                        }
                        ui.label(name_r, &name, 11.5, if ri > 0 && chosen == Some(ri - 1) { Font::Bold } else { Font::Regular }, t.ink2);
                        for (c, top) in layer.iter().enumerate() {
                            let cell = Rect::new(col_x(a, c), y + 1.0, col_w - 2.0, row_h - 2.0);
                            let Some((best, p)) = top.first() else { continue };
                            let p = *p;
                            ui.canvas.fill_round_rect(cell, 3.0, t.sequential(p.powf(0.6)));
                            let ink = if p > 0.45 { modeldive_ui::Color::WHITE } else { t.ink };
                            ui.label_center(cell.pad(3.0, 0.0, 3.0, 0.0), best, 11.5, Font::Mono, ink);
                            if ui.hover(cell) {
                                let list: Vec<String> = top.iter().map(|(w, p)| format!("{:>5.1}%  {}", p * 100.0, w)).collect();
                                ui.tip_here(trf("{}, after “{}”\n{}", &[&name, &crate::components::tokens::plain(&tokens[c]), &list.join("\n")]));
                            }
                        }
                    }
                    28.0 + rows as f32 * row_h + 10.0
                });
                if let Some(l) = picked {
                    ctx.ws.layer = Some(l);
                }
                if picked_token.is_some() {
                    ctx.ws.token = picked_token;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

/// Tokens and per-layer maps (heads × n × n); an encoder–decoder run keeps all three parts.
#[derive(Default)]
pub struct AttRes {
    tokens: Vec<String>,
    layers: Vec<Vec<f32>>,
    pass: Option<super::probe::S2sPass>,
    /// VLMs: rows cut to the shown positions and renormalised; (image tokens kept, image tokens
    /// in all, mean share of each row's attention the shown positions held before renormalising).
    cut: Option<(usize, usize, f32)>,
}

type AttentionResult = Arc<AttRes>;

pub struct Attention {
    text: String,
    job: Option<Job<AttentionResult>>,
    sync: PromptSync,
    /// Encoder–decoder models: which attention is shown.
    part: super::probe::Part,
}

impl Default for Attention {
    fn default() -> Self {
        Attention { text: "When Mary and John went to the store, John gave a drink to".into(), job: None, sync: PromptSync::default(), part: Default::default() }
    }
}

impl View for Attention {
    fn name(&self) -> &'static str {
        mark("Attention")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        use crate::ModelKind::*;
        matches!(kind, TextGeneration | Unknown | Encoder | Translation)
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Which earlier tokens every head looks at, layer by layer")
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
        let part = if super::probe::is_seq2seq(ctx) { format!(" Showing {:?}.", self.part) } else { String::new() };
        format!("Attention on \"{}\": layer {}, head {} selected.{part}", self.text, ctx.ws.layer.unwrap_or(0), ctx.ws.head.unwrap_or(0))
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Record attention again"), "Record every attention head on a prompt; the context then describes the chosen layer's heads.").str("prompt", "The text (default: the Workspace prompt).").long(),
            A::new("select", mark("Choose a layer, head and (encoder–decoder models) part: encoder, decoder or cross"), "Choose the layer and head to show (sets the Workspace selection), and for encoder-decoder models which attention: encoder, decoder or cross.").int("layer", "Layer, from 0.").range(0.0, 4096.0).int("head", "Head, from 0.").range(0.0, 4096.0).choice("part", "Which attention of an encoder-decoder model.", &["encoder", "decoder", "cross"]),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        match action {
            "run" => {
                self.job = None;
                act_run(&mut self.text, args)
            }
            "select" => {
                let n = |k: &str| args.get(k).and_then(modeldive_core::Json::as_i64).map(|v| v.max(0) as usize);
                ctx.ws.layer = n("layer").or(ctx.ws.layer);
                ctx.ws.head = n("head").or(ctx.ws.head);
                if let Some(p) = args.get("part").and_then(modeldive_core::Json::as_str) {
                    self.part = match p {
                        "decoder" => super::probe::Part::DecoderSelf,
                        "cross" => super::probe::Part::Cross,
                        _ => super::probe::Part::EncoderSelf,
                    };
                }
                Some(format!("layer {}, head {}, part {:?}", ctx.ws.layer.map_or("-".to_string(), |v| v.to_string()), ctx.ws.head.map_or("-".to_string(), |v| v.to_string()), self.part))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Attention"), &tr("Every head of the chosen layer, small; click one to see it large. Rows are the token looking, columns the tokens it looks at."));
        let Some(vin) = super::probe::vlm_input(ui, ctx, body) else { return };
        let probe = match &vin {
            Some(_) => None,
            None => match super::probe::need_probe(ui, ctx, body) {
                Some(p) => Some(p),
                None => return,
            },
        };
        let running = self.job.as_mut().is_some_and(|j| j.running());
        if prompt_box(ui, Rect::new(body.x, body.y, body.w, 34.0), ("att-text", &tr("Look")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() {
            let text = self.text.clone();
            let probe = probe.clone();
            self.job = Some(Job::spawn_model(move |_| match (vin, probe) {
                (Some(v), _) => {
                    // Rows and columns of the shown positions (image tokens subsampled; rows keep their full-sequence weights).
                    let run = super::probe::vlm_run(&v, &text)?;
                    let p = inspect::probe(&v.vlm.llm, &run.ids, &run.controls, Record { attention: true, ..Default::default() }).map_err(|x| x.to_string())?;
                    let mut layers = super::probe::pick_attention(p.attention, run.ids.len(), &run.shown);
                    let kept = super::probe::renormalise_rows(&mut layers, run.shown.len());
                    Ok(Arc::new(AttRes { layers, tokens: run.tokens, pass: None, cut: Some((run.shown_images, run.images, kept)) }))
                }
                (None, None) => Err(tr("No model")),
                (None, Some(probe)) => match probe {
                super::probe::Probe::Llm(e) => {
                    let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                    let p = inspect::probe(&e.model, &ids, &Controls::default(), Record { attention: true, ..Default::default() }).map_err(|x| x.to_string())?;
                    Ok(Arc::new(AttRes { tokens: token_texts(&e, &ids), layers: p.attention, pass: None, cut: None }))
                }
                super::probe::Probe::Enc(enc) => super::probe::encoder_attention(&enc, &text).map(|(tokens, layers)| Arc::new(AttRes { tokens, layers, pass: None, cut: None })),
                super::probe::Probe::S2s(m) => super::probe::s2s_pass(&m, &text).map(|p| Arc::new(AttRes { pass: Some(p), ..Default::default() })),
                },
            }));
        }
        let mut area = body.pad(0.0, 48.0, 0.0, 0.0);
        if matches!(probe, Some(super::probe::Probe::S2s(_))) {
            let (bar, rest) = area.take_top(36.0);
            super::probe::part_picker(ui, Rect::new(bar.x, bar.y, 420.0f32.min(bar.w), 28.0), &mut self.part);
            area = rest;
        }
        let Some(job) = self.job.as_mut() else { return };
        let res = match job.done() {
            None => return working(ui, area, &tr("Recording every head"), 0.0),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(v)) => v.clone(),
        };
        let (tokens, keys, layers): (&[String], &[String], &[Vec<f32>]) = match &res.pass {
            Some(p) => p.part(self.part),
            None => (&res.tokens, &res.tokens, &res.layers),
        };
        let n = tokens.len();
        let nc = keys.len();
        let count = layers.len();
        if count == 0 || n == 0 {
            return empty(ui, area, &tr("No attention"), &tr("This model has no attention layers to show."));
        }
        let (bar, rest) = area.take_top(40.0);
        let ow = open_in_width(ui);
        let (open_r, bar) = ui.trail(bar, ow);
        modeldive_ui::audit::bind("select");
        let li = layer_slider(ui, Rect::new(bar.x, bar.y, bar.w - 10.0, 30.0), "att-layer", &mut ctx.ws, count, 0);
        let a = &layers[li];
        let heads = if n > 0 && nc > 0 { a.len() / (n * nc) } else { 0 };
        if heads == 0 {
            return empty(ui, rest, &tr("No attention in this layer"), &tr("This layer mixes tokens another way (a convolution or a recurrent state)."));
        }
        let head = ctx.ws.head.unwrap_or(0).min(heads - 1);
        let choices = layer_head_choices(li, Some(head), "Attention");
        open_in_menu(ui, ctx, Rect::new(open_r.x, open_r.y + 3.0, open_r.w, 24.0), None, id("att-open-in"), &choices);
        let mut chosen_head = head;
        // Token axes follow the interface's reading direction (the first token is at the right
        // in a right-to-left language); the layer and head numbers do not.
        let rtl = ui.state.rtl;
        // The small maps lead (at the right in RTL), head 0 first in reading order — scrollable so 32–64+ head models never clip.
        let (grid, detail) = ui.lead(rest, (rest.w * 0.42).max(260.0));
        let cols = ((heads as f32).sqrt().ceil() as usize).clamp(1, 6);
        ui.scroll(id("att-heads-grid"), grid, |ui, ga| {
            let cell = ((ga.w - 8.0) / cols as f32).min(120.0);
            for h in 0..heads {
                let (cx, cy) = (h % cols, h / cols);
                let x = if rtl { ga.right() - (cx + 1) as f32 * cell + 6.0 } else { ga.x + cx as f32 * cell };
                let rr = Rect::new(x, ga.y + cy as f32 * (cell + 16.0) + 2.0, cell - 6.0, cell - 6.0);
                let m = &a[h * n * nc..(h + 1) * n * nc];
                charts::heatmap_dir(ui, rr, m, n, nc, false, rtl, &|q, k, v| trf("head {}: “{}” → “{}”  {}%", &[&h, &tokens[q], &keys[k], &format!("{:.1}", v * 100.0)]));
                if h == head {
                    ui.canvas.stroke_round_rect(rr.inset(-2.0), 4.0, 2.0, t.series);
                }
                ui.label_center(Rect::new(rr.x, rr.bottom(), rr.w, 16.0), &trf("head {}", &[&h]), 10.5, Font::Regular, t.muted);
                if ui.clicked(rr) {
                    chosen_head = h;
                }
            }
            let rows = heads.div_ceil(cols);
            rows as f32 * (cell + 16.0) + 8.0
        });
        if chosen_head != head || ctx.ws.head.is_none() {
            ctx.ws.head = Some(chosen_head);
        }
        let head = chosen_head;
        // The chosen head, large, with token labels.
        let d = if rtl { detail.pad(0.0, 0.0, 16.0, 0.0) } else { detail.pad(16.0, 0.0, 0.0, 0.0) };
        let label_w = 90.0;
        let side = (d.w - label_w).min(d.h - 230.0).max(120.0);
        let hm = if rtl { Rect::new(d.x, d.y + 20.0, side, side) } else { Rect::new(d.x + label_w, d.y + 20.0, side, side) };
        ui.label(Rect::new(d.x, d.y - 4.0, d.w, 20.0), &trf("Layer {}, head {}", &[&li, &head]), 13.5, Font::Bold, t.ink);
        if let (Some((kept, all, share)), None) = (res.cut, &res.pass) {
            // The image tokens are subsampled: say so, and that rows were renormalised.
            let note = trf("{} of {} image tokens shown (evenly spread); each row renormalised over the shown positions, which held {}% of its attention", &[&kept, &all, &format!("{:.0}", share * 100.0)]);
            ui.label_right(Rect::new(d.x, d.y - 3.0, d.w, 18.0), &note, 10.5, Font::Regular, t.muted);
        }
        let m = &a[head * n * nc..(head + 1) * n * nc];
        let tip = |q: usize, k: usize, v: f32| trf("“{}” looks at “{}”: {}%", &[&crate::components::tokens::plain(&tokens[q]), &crate::components::tokens::plain(&keys[k]), &format!("{:.1}", v * 100.0)]);
        let step = side / n as f32;
        let chosen_token = crate::components::tokens::chosen(ctx, n);
        // Rows too thin for labels: the map grows to 12 px a row and scrolls, labels kept.
        let row_h = if step >= 9.0 { step } else { 12.0 };
        let mut clicked = None;
        let label_w2 = label_w;
        let draw_rows = |ui: &mut Ui, hm: Rect, clicked: &mut Option<usize>| {
            charts::heatmap_dir(ui, hm, m, n, nc, false, rtl, &tip);
            for (i, tk) in tokens.iter().enumerate() {
                let lr = if rtl { Rect::new(hm.right() + 6.0, hm.y + i as f32 * row_h, label_w2 - 6.0, row_h) } else { Rect::new(hm.x - label_w2, hm.y + i as f32 * row_h, label_w2 - 6.0, row_h) };
                if chosen_token == Some(i) {
                    ui.canvas.fill_round_rect(lr, 3.0, t.series.with_alpha(0.18));
                }
                // Labels sit against the map (`label_right` is the trailing edge: the map's side).
                crate::components::tokens::label(ui, lr, tk, 11.0f32.min(row_h * 0.8), Font::Mono, t.ink2, true);
                if ui.clicked(lr) {
                    *clicked = Some(i);
                }
            }
        };
        if step >= 9.0 {
            draw_rows(ui, hm, &mut clicked);
        } else {
            let view = Rect::new(d.x, hm.y, d.w.min(side + label_w + 8.0), side);
            let content = row_h * n as f32;
            ui.scroll(id("att-rows"), view, |ui, a| {
                let big = if rtl { Rect::new(a.x, a.y, side, content) } else { Rect::new(a.x + label_w, a.y, side, content) };
                draw_rows(ui, big, &mut clicked);
                content
            });
        }
        if let Some(i) = clicked {
            ctx.ws.token = Some(i);
        }
        // Where the chosen (or last) token looks.
        let q = chosen_token.unwrap_or(n - 1);
        let row = &m[q * nc..(q + 1) * nc];
        let tr_r = Rect::new(d.x, hm.bottom() + 8.0, d.w, 26.0);
        crate::components::tokens::token_row(ui, ctx, tr_r, tokens, &self.text, "Attention");
        let lr = Rect::new(hm.x, tr_r.bottom() + 8.0, side, (d.bottom() - tr_r.bottom() - 8.0).max(80.0));
        if lr.h >= 80.0 {
            let title = if chosen_token.is_some() { trf("Where “{}” looks", &[&tokens[q]]) } else { tr("Where the last token looks") };
            let inner = ui.panel(Rect::new(d.x, lr.y, d.w, lr.h), &title);
            if rtl {
                let reversed: Vec<f32> = row.iter().rev().copied().collect();
                charts::bar_chart(ui, inner, &reversed, &|i| keys[nc - 1 - i].clone(), &|_| t.series);
            } else {
                charts::bar_chart(ui, inner, row, &|i| keys[i].clone(), &|_| t.series);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

struct AttributionResult {
    /// The prompt's tokens and the position explained.
    tokens: Vec<String>,
    at: usize,
    token: String,
    attention: Vec<f32>,
    feed_forward: Vec<f32>,
    through: Vec<f32>,
    top: Vec<(String, f32)>,
}

pub struct Attribution {
    text: String,
    target: String,
    job: Option<Job<AttributionResult>>,
    sync: PromptSync,
    /// The shared token the last run explained (None: the last position).
    at: Option<usize>,
}

impl Default for Attribution {
    fn default() -> Self {
        Attribution { text: "The Eiffel Tower is located in the city of".into(), target: String::new(), job: None, sync: PromptSync::default(), at: None }
    }
}

impl View for Attribution {
    fn name(&self) -> &'static str {
        mark("Attribution")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Which layers push the next token up or down (direct logit attribution)")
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

    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Attribution of the next token after \"{}\". ", self.text);
        if let Some(Some(Ok(res))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            let (best, v) = res.attention.iter().chain(res.feed_forward.iter()).enumerate().fold((0, 0f32), |a, (i, &v)| if v.abs() > a.1.abs() { (i, v) } else { a });
            s.push_str(&format!("Position {} (“{}”). ", res.at, res.tokens.get(res.at).map(String::as_str).unwrap_or("")));
            s.push_str(&format!("Explaining “{}”; the strongest single push is {:.2} (part {best}). Top guesses: {}.", res.token, v, res.top.iter().map(|(t, p)| format!("{t} {:.0}%", p * 100.0)).collect::<Vec<_>>().join(", ")));
        }
        s
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Explain the next token again"), "Attribute the next token (or a given target token) to the input tokens.").str("prompt", "The text.").str("token", "The target token to explain (default: the model's top guess).").long(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        (action == "run").then(|| {
            self.job = None;
            if let Some(t) = args.get("token").and_then(modeldive_core::Json::as_str) {
                self.target = t.to_string();
            }
            act_run(&mut self.text, args)
        })?
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Attribution"), &tr("For the next token, how much each layer's attention and feed-forward output raised (orange) or lowered (blue) its score, read through the output head."));
        let Some(vin) = super::probe::vlm_input(ui, ctx, body) else { return };
        let engine = match &vin {
            Some(_) => None,
            None => match need_engine(ui, ctx, body) {
                Some(e) => Some(e),
                None => return,
            },
        };
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let (target_r, pr) = Rect::new(body.x, body.y, body.w, 34.0).take_right(230.0);
        modeldive_ui::audit::bind("run");
        ui.text_field(id("dla-target"), target_r.pad(10.0, 0.0, 0.0, 0.0), &mut self.target, &tr("Token to explain (blank = top)"));
        // The shared token, when chosen, is the position whose next token is explained.
        let moved = !running && self.job.is_some() && ctx.ws.token != self.at;
        if prompt_box(ui, pr, ("dla-text", &tr("Explain")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() || moved {
            let e = engine.clone();
            let vin = vin;
            let text = self.text.clone();
            let target = self.target.clone();
            self.at = ctx.ws.token;
            let at = self.at;
            self.job = Some(Job::spawn_model(move |_| {
                // A VLM runs the picture and the prompt through its chat template; the strip shows
                // the text positions and a few image tokens.
                let run = match &vin {
                    Some(v) => Some(super::probe::vlm_run(v, &text)?),
                    None => None,
                };
                let (model, tokenizer) = match (&vin, &e) {
                    (Some(v), _) => (&v.vlm.llm, &v.vlm.tokenizer),
                    (None, Some(e)) => (&e.model, &e.tokenizer),
                    _ => return Err(tr("No model")),
                };
                let (ids, controls, tokens, shown) = match run {
                    Some(r) => (r.ids, r.controls, r.tokens, r.shown),
                    None => {
                        let ids = tokenizer.with_start(tokenizer.encode(&text));
                        let tokens = ids.iter().map(|&i| util::visible(&tokenizer.decode(&[i], false))).collect::<Vec<_>>();
                        let shown = (0..ids.len()).collect();
                        (ids, Controls::default(), tokens, shown)
                    }
                };
                if ids.is_empty() || shown.is_empty() {
                    return Err(tr("The prompt produced no tokens."));
                }
                let p = inspect::probe(model, &ids, &controls, inspect::record_all()).map_err(|x| x.to_string())?;
                let at_shown = at.map_or(shown.len() - 1, |a| a.min(shown.len() - 1));
                let last = shown[at_shown];
                let v = model.vocab;
                let tid = if target.trim().is_empty() {
                    inspect::argmax(&p.logits[last * v..(last + 1) * v])
                } else {
                    let mut t = tokenizer.encode(&target);
                    if t.is_empty() {
                        return Err(tr("That token is empty"));
                    }
                    // Prefer the form with a leading space, as it would follow a word.
                    let spaced = tokenizer.encode(&format!(" {}", target.trim()));
                    if spaced.len() == 1 {
                        t = spaced;
                    }
                    t[0]
                };
                let parts = inspect::direct_logit_attribution(model, &p, last, tid);
                let probs = p.probabilities(last, v);
                let top = inspect::top_k(&probs, 8).into_iter().map(|(i, q)| (util::visible(&tokenizer.decode(&[i], false)), q)).collect();
                Ok(AttributionResult {
                    tokens,
                    at: at_shown,
                    token: util::visible(&tokenizer.decode(&[tid], false)),
                    attention: parts.iter().map(|x| x.0).collect(),
                    feed_forward: parts.iter().map(|x| x.1).collect(),
                    through: inspect::token_through_layers(model, &p, last, tid),
                    top,
                })
            }));
        }
        let area = body.pad(0.0, 48.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        let res = match job.done() {
            None => return working(ui, area, &tr("Taking the answer apart"), 0.0),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(v)) => v,
        };
        // The prompt's tokens: click one to explain what comes after it.
        let (strip, area) = area.take_top(64.0);
        let mut x = strip.x;
        let mut clicked = None;
        for (i, tk) in res.tokens.iter().enumerate() {
            let w = ui.text_width(tk, 12.0, Font::Mono) + 12.0;
            if x + w > strip.right() {
                break;
            }
            let chip = ui.at(strip, x - strip.x, w, strip.y, 24.0);
            let on = i == res.at;
            ui.canvas.fill_round_rect(chip, 4.0, if on { t.series.with_alpha(0.25) } else { t.wash });
            crate::components::tokens::label(ui, chip, tk, 12.0, Font::Mono, t.ink, false);
            if ui.clicked(chip) {
                clicked = Some(i);
            }
            x += w + 4.0;
        }
        let (tokens, text) = (res.tokens.clone(), self.text.clone());
        crate::components::tokens::token_row(ui, ctx, Rect::new(strip.x, strip.y + 30.0, strip.w, 26.0), &tokens, &text, "Attribution");
        if clicked.is_some() {
            ctx.ws.token = clicked;
        }
        let Some(Ok(res)) = self.job.as_mut().and_then(|j| j.done()) else { return };
        let (right, left) = area.take_right(260.0);
        let left = left.pad(0.0, 0.0, 14.0, 0.0);
        let h = (left.h - 12.0) / 2.0;
        let c1 = Rect::new(left.x, left.y, left.w, h);
        let inner = ui.panel(c1, &trf("Push on “{}” from each layer", &[&res.token]));
        let n = res.attention.len();
        let both: Vec<f32> = (0..n * 2).map(|i| if i % 2 == 0 { res.attention[i / 2] } else { res.feed_forward[i / 2] }).collect();
        charts::bar_chart(ui, inner, &both, &|i| format!("{} · {}", trf("layer {}", &[&(i / 2)]), if i % 2 == 0 { tr("attention") } else { tr("feed-forward") }), &|i| {
            let v = both[i];
            let c = t.diverge[usize::from(v >= 0.0)];
            if i % 2 == 0 { c } else { c.with_alpha(0.6) }
        });
        let c2 = Rect::new(left.x, c1.bottom() + 12.0, left.w, h);
        let inner = ui.panel(c2, &trf("Probability of “{}” after each layer (logit lens)", &[&res.token]));
        charts::line_chart(ui, inner, &[Series { name: &tr("probability"), values: &res.through, color: t.series }], &|i| if i == 0 { tr("embed") } else { trf("layer {}", &[&(i - 1)]) });
        let inner = ui.panel(right, &tr("The model's top guesses"));
        let mut pick_target: Option<String> = None;
        for (i, (s, p)) in res.top.iter().enumerate() {
            let y = inner.y + i as f32 * 32.0;
            if y + 28.0 > inner.bottom() {
                break;
            }
            let row = Rect::new(inner.x - 4.0, y - 2.0, inner.w + 8.0, 28.0);
            let hov = ui.hover(row);
            if hov {
                ui.canvas.fill_round_rect(row, 5.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                if ui.clicked(row) {
                    pick_target = Some(s.clone());
                }
            }
            ui.label(Rect::new(inner.x, y, inner.w - 60.0, 20.0), s, 13.0, Font::Mono, if hov { t.series_strong } else { t.ink });
            ui.label_right(Rect::new(inner.x, y, inner.w, 20.0), &format!("{:.1}%", p * 100.0), 12.0, Font::Regular, t.ink2);
            ui.progress(Rect::new(inner.x, y + 21.0, inner.w, 3.0), *p);
        }
        if let Some(tok) = pick_target {
            self.target = tok;
        }
    }
}

// ---------------------------------------------------------------------------------------------

type RoutingResult = (Vec<String>, Vec<Vec<f32>>, usize);

pub struct Routing {
    text: String,
    job: Option<Job<RoutingResult>>,
    /// Which of the layers with experts is shown (they are not every layer, so not the shared one).
    layer: f32,
    sync: PromptSync,
}

impl Default for Routing {
    fn default() -> Self {
        Routing { text: "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)  # و بالعربية".into(), job: None, layer: 0.0, sync: PromptSync::default() }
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
        mark("For mixture-of-experts models: which experts each token is sent to")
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

    fn context(&self, _ctx: &Ctx) -> String {
        format!("Routing of \"{}\" through the experts; showing expert layer {}.", self.text, self.layer.round())
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Route the prompt again"), "Mixture-of-experts models: route a prompt and show which experts each token goes to.").str("prompt", "The text.").long(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        (action == "run").then(|| {
            self.job = None;
            act_run(&mut self.text, args)
        })?
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Routing"), &tr("How often each expert is chosen in each layer, and, for one layer, which experts every token goes to."));
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        if engine.model.experts == 0 {
            return empty(ui, body, &tr("No experts"), &tr("This model is dense: every token uses the same feed-forward weights."));
        }
        let running = self.job.as_mut().is_some_and(|j| j.running());
        if prompt_box(ui, Rect::new(body.x, body.y, body.w, 34.0), ("route-text", &tr("Route")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() {
            let e = engine.clone();
            let text = self.text.clone();
            self.job = Some(Job::spawn_model(move |_| {
                let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                let p = inspect::probe(&e.model, &ids, &Controls::default(), Record { routing: true, ..Default::default() }).map_err(|x| x.to_string())?;
                Ok((token_texts(&e, &ids), p.routing, e.model.experts))
            }));
        }
        let area = body.pad(0.0, 48.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        let (tokens, routing, experts) = match job.done() {
            None => return working(ui, area, &tr("Following every token"), 0.0),
            Some(Err(e)) => return error(ui, area, &e.clone()),
            Some(Ok(v)) => v.clone(),
        };
        let n = tokens.len();
        // Usage: layers × experts, mean router probability.
        let moe: Vec<(usize, &Vec<f32>)> = routing.iter().enumerate().filter(|(_, v)| v.len() >= n * experts && !v.is_empty()).collect();
        if moe.is_empty() {
            return empty(ui, area, &tr("No routing recorded"), &tr("No layer of this model reported router choices."));
        }
        let mut usage = Vec::with_capacity(moe.len() * experts);
        for (_, v) in &moe {
            for e in 0..experts {
                usage.push((0..n).map(|i| v[i * experts + e]).sum::<f32>() / n as f32);
            }
        }
        let h = (area.h - 12.0) / 2.0;
        let c1 = Rect::new(area.x, area.y, area.w, h);
        let inner = ui.panel(c1, &tr("Expert use per layer (rows: layers, columns: experts)"));
        let layer_ids: Vec<usize> = moe.iter().map(|(l, _)| *l).collect();
        if let Some((row, _)) = charts::heatmap(ui, inner, &usage, moe.len(), experts, false, &|r, c, v| trf("layer {}, expert {}: {}% on average", &[&layer_ids[r], &c, &format!("{:.1}", v * 100.0)])) {
            if ui.input.pressed {
                self.layer = row as f32;
                ctx.ws.layer = layer_ids.get(row).copied();
            }
        }
        // The shared layer, when it is one with experts.
        if let Some(k) = ctx.ws.layer.and_then(|l| layer_ids.iter().position(|&x| x == l)) {
            self.layer = k as f32;
        }
        let li = (self.layer.round() as usize).min(moe.len() - 1);
        let (l, v) = moe[li];
        let c2 = Rect::new(area.x, c1.bottom() + 12.0, area.w, h);
        let inner = ui.panel(c2, &trf("Layer {}: router weight per token (click a row above)", &[&l]));
        let (labels, map) = inner.take_left(110.0);
        let step = map.h / n as f32;
        charts::heatmap(ui, map, &v[..n * experts], n, experts, false, &|r, c, w| trf("“{}” → expert {}: {}%", &[&tokens[r], &c, &format!("{:.1}", w * 100.0)]));
        if step >= 9.0 {
            for (i, tk) in tokens.iter().enumerate() {
                ui.label_right(Rect::new(labels.x, map.y + i as f32 * step, labels.w - 6.0, step), tk, 11.0f32.min(step * 0.8), Font::Mono, t.ink2);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

/// `(dst_tokens, recovery_map, answer_label, wrong_label, dst_prompt)`
type PatchResult = (Vec<String>, Vec<Vec<f32>>, String, String, String);

/// Activation patching against an explicit input-embedding baseline (`Controls::inputs`, e.g.,
/// true zero-embedding ablation or Gaussian embedding noise), copying clean residual states at
/// each `(layer, pos)` back into the baseline run.
fn patching_map_with_inputs(
    model: &modeldive_engine::model::Model,
    clean: &[u32],
    base_inputs: &[(usize, Vec<f32>)],
    answer: u32,
    wrong: u32,
    progress: &crate::jobs::Progress,
) -> Result<Vec<Vec<f32>>, String> {
    if clean.is_empty() {
        return Err(tr("Activation patching needs non-empty prompts."));
    }
    let v = model.vocab;
    if (answer as usize) >= v || (wrong as usize) >= v {
        return Err(tr("Target token id is outside the model vocabulary."));
    }
    let n = clean.len();
    let diff = |logits: &[f32]| logits[(n - 1) * v + answer as usize] - logits[(n - 1) * v + wrong as usize];
    let clean_probe = inspect::probe(model, clean, &Controls::default(), modeldive_engine::model::Record { states: true, ..Default::default() })
        .map_err(|x| x.to_string())?;
    let clean_diff = diff(&clean_probe.logits);
    let base_controls = Controls { inputs: base_inputs.to_vec(), ..Default::default() };
    let corrupt_diff = diff(
        &inspect::probe(model, clean, &base_controls, modeldive_engine::model::Record::default())
            .map_err(|x| x.to_string())?
            .logits,
    );
    let delta = clean_diff - corrupt_diff;
    let span = delta.abs().max(1e-6) * if delta < 0.0 { -1.0 } else { 1.0 };
    let layers = model.layers();
    if layers == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![vec![0f32; n]; layers];
    for l in 0..layers {
        for pos in 0..n {
            if progress.cancelled() {
                return Err(tr("Stopped."));
            }
            let controls = Controls {
                inputs: base_inputs.to_vec(),
                patches: vec![(l, pos, clean_probe.state(Some(l), pos).to_vec())],
                ..Default::default()
            };
            let r = inspect::probe(model, clean, &controls, modeldive_engine::model::Record::default()).map_err(|x| x.to_string())?;
            out[l][pos] = (diff(&r.logits) - corrupt_diff) / span;
            progress.set((l * n + pos + 1) as f32 / (layers * n) as f32, tr("Patching"));
        }
    }
    Ok(out)
}

/// Build Gaussian-noised embedding inputs (3 × empirical embedding σ, Meng et al. causal tracing)
/// for non-BOS token positions using a deterministic Box-Muller PRNG.
fn gaussian_noise_inputs(model: &modeldive_engine::model::Model, ids: &[u32], start_pos: usize) -> Vec<(usize, Vec<f32>)> {
    let d = model.hidden;
    let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for (pos, &id) in ids.iter().enumerate() {
        if pos < start_pos || (id as usize) >= model.embed.rows {
            continue;
        }
        let mut row = vec![0f32; d];
        model.embed.row(id as usize, &mut row);
        for &v in &row {
            sum_sq += (v as f64) * (v as f64);
        }
        count += d;
        rows.push((pos, row));
    }
    let sigma = (sum_sq / count.max(1) as f64).sqrt().max(1e-4) as f32;
    let noise_std = 3.0 * sigma;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u01 = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (((rng >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)) as f32
    };
    for (_, row) in &mut rows {
        let mut i = 0;
        while i < row.len() {
            let u1 = next_u01().max(1e-7);
            let u2 = next_u01();
            let mag = (-2.0 * u1.ln()).sqrt() * noise_std;
            let theta = std::f32::consts::TAU * u2;
            row[i] += mag * theta.cos();
            if i + 1 < row.len() {
                row[i + 1] += mag * theta.sin();
            }
            i += 2;
        }
    }
    rows
}

/// Build true zero-embedding baseline inputs (`0.0` vectors) for all non-BOS token positions.
fn zero_embedding_inputs(model: &modeldive_engine::model::Model, ids: &[u32], start_pos: usize) -> Vec<(usize, Vec<f32>)> {
    let d = model.hidden;
    (start_pos..ids.len()).map(|pos| (pos, vec![0.0f32; d])).collect()
}

pub struct Patching {
    clean: String,
    corrupt: String,
    answer: String,
    wrong: String,
    job: Option<Job<PatchResult>>,
    /// Run as soon as drawn (asked for by `act`).
    run: bool,
    advanced: bool,
    ablation_mode: usize,
    threshold: f32,
}

impl Default for Patching {
    fn default() -> Self {
        Patching {
            clean: "The Eiffel Tower is in the city of".into(),
            corrupt: "The Colosseum is in the city of".into(),
            answer: "Paris".into(),
            wrong: "Rome".into(),
            job: None,
            run: false,
            advanced: false,
            ablation_mode: 0,
            threshold: 0.0,
        }
    }
}

impl View for Patching {
    fn name(&self) -> &'static str {
        mark("Patching")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Find where a fact lives: copy one layer at one position from a clean run into a corrupted one")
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
        let mut s = format!("Activation patching: clean \"{}\" (answer {}), corrupted \"{}\" (answer {}). ", self.clean, self.answer, self.corrupt, self.wrong);
        if let Some(l) = ctx.ws.layer {
            s.push_str(&format!("Layer {l} is selected. "));
        }
        if let Some(Some(Ok((tokens, map, _, _, _)))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            let mut best = (0, 0, 0f32);
            for (l, row) in map.iter().enumerate() {
                for (p, v) in row.iter().enumerate() {
                    if *v > best.2 {
                        best = (l, p, *v);
                    }
                }
            }
            s.push_str(&format!("Strongest recovery {:.0}% at layer {}, token “{}”.", best.2 * 100.0, best.0, tokens.get(best.1).map_or("", |t| t.as_str())));
        }
        s
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Patch every layer and position"), "Activation patching: copy activations from a clean prompt into a corrupted one, layer by layer and position by position, to find where the answer is decided.").str("clean", "The clean prompt.").str("corrupt", "The corrupted prompt (same number of tokens).").str("answer", "The right answer token.").str("wrong", "The wrong answer token.").long(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        if action != "run" {
            return None;
        }
        let s = |k: &str| args.get(k).and_then(modeldive_core::Json::as_str).map(String::from);
        self.clean = s("clean").unwrap_or(self.clean.clone());
        self.corrupt = s("corrupt").unwrap_or(self.corrupt.clone());
        self.answer = s("answer").unwrap_or(self.answer.clone());
        self.wrong = s("wrong").unwrap_or(self.wrong.clone());
        self.run = true;
        Some("patching".into())
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &Target) {
        // A prompt brought here becomes the clean prompt (the corrupted one stays the user's).
        if let Some(p) = &target.prompt {
            self.clean = p.clone();
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Activation patching"), &tr("Two prompts of the same length that differ in one fact. Each cell copies the clean run's state at that layer and position into the corrupted run; bright cells bring the clean answer back."));
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        // Top preset strip + Basic / Advanced toggle (persisted across views).
        self.advanced = ctx.settings.advanced_controls;
        let (strip, rest_body) = body.take_top(36.0);
        let dw = disclosure_width(ui).min(strip.w * 0.35);
        disclosure_toggle(ui, ui.at(strip, strip.w - dw, dw, strip.y + 1.0, 28.0), &mut self.advanced);
        if self.advanced != ctx.settings.advanced_controls {
            ctx.settings.advanced_controls = self.advanced;
            ctx.settings.save_async();
        }
        let avail_w = (strip.w - dw - 10.0).max(60.0);
        const PRESETS: [(&str, &str, &str, &str, &str); 3] = [
            (mark("Capital (Paris / Rome)"), "The Eiffel Tower is in the city of", "The Colosseum is in the city of", "Paris", "Rome"),
            (mark("IOI (Mary / John)"), "When Mary and John went to the store, John gave a drink to", "When Mary and John went to the store, Mary gave a drink to", "Mary", "John"),
            (mark("Country (Japan / Brazil)"), "Tokyo is the capital city of", "Brasilia is the capital city of", "Japan", "Brazil"),
        ];
        let mut px = 0.0f32;
        for (lbl, cl, co, ans, wr) in PRESETS {
            let s = tr(lbl);
            let pw = pill_width(ui, &s);
            if px + pw > avail_w {
                break;
            }
            let active = self.clean == cl && self.corrupt == co;
            if small_pill(ui, ui.at(strip, px, pw, strip.y + 3.0, 24.0), &s, active, None) {
                self.clean = cl.into();
                self.corrupt = co.into();
                self.answer = ans.into();
                self.wrong = wr.into();
            }
            px += pw + 6.0;
        }

        let rtl = ui.state.rtl;
        let mirror = move |a: Rect| if rtl { Rect::new(rest_body.x + rest_body.right() - a.right(), a.y, a.w, a.h) } else { a };
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let enc = |s: &str| engine.tokenizer.with_start(engine.tokenizer.encode(s));
        let (a, b) = (enc(&self.clean), enc(&self.corrupt));
        let same = a.len() == b.len();
        let can_run = !a.is_empty() && (self.ablation_mode != 0 || same);
        let (na, nb) = (a.len(), b.len());

        let mut trigger_run = self.run && can_run;
        let used_h: f32;
        if self.advanced {
            let rows = Rect::new(rest_body.x, rest_body.y, rest_body.w, 34.0 * 2.0 + 10.0).rows(2, 10.0);
            let halves: Vec<Rect> = rows[0].columns(2, 10.0).into_iter().map(mirror).collect();
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-clean"), halves[0], &mut self.clean, &tr("Clean prompt"));
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-corrupt"), halves[1], &mut self.corrupt, &tr("Corrupted prompt (same number of tokens)"));
            let bottom: Vec<Rect> = rows[1].columns(3, 10.0).into_iter().map(mirror).collect();
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-answer"), bottom[0], &mut self.answer, &tr("Clean answer"));
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-wrong"), bottom[1], &mut self.wrong, &tr("Corrupted answer"));
            if !running && crate::components::act::button_enabled(ui, "run", ui.at(bottom[2], 0.0, 120.0f32.min(bottom[2].w), bottom[2].y, 34.0), &tr("Patch"), ButtonKind::Primary, can_run) {
                trigger_run = true;
            }
            if !can_run && self.ablation_mode == 0 && bottom[2].w > 140.0 {
                ui.label(ui.at(bottom[2], 130.0, bottom[2].w - 130.0, bottom[2].y, 34.0), &trf("{} vs {} tokens: make them equal", &[&na, &nb]), 12.0, Font::Regular, t.warning);
            }
            // Advanced row 3: ablation mode selector + recovery highlight threshold.
            let adv_y = rest_body.y + 88.0;
            let adv_r = Rect::new(rest_body.x, adv_y, rest_body.w, 28.0);
            let mut ax = 0.0f32;
            for (k, lbl) in [(0usize, mark("Restore (clean → corrupt)")), (1, mark("Gaussian noise")), (2, mark("Zero baseline"))] {
                let s = tr(lbl);
                let w = pill_width(ui, &s);
                if ax + w > adv_r.w {
                    break;
                }
                if small_pill(ui, ui.at(adv_r, ax, w, adv_r.y + 2.0, 24.0), &s, self.ablation_mode == k, None) {
                    self.ablation_mode = k;
                }
                ax += w + 6.0;
            }
            let th_lbl = trf("Highlight ≥{}%", &[&format!("{:.0}", self.threshold * 100.0)]);
            let th_w = ui.text_width(&th_lbl, 11.5, Font::Medium) + 8.0;
            if ax + th_w + 90.0 <= adv_r.w {
                ui.label(ui.at(adv_r, ax + 6.0, th_w, adv_r.y + 4.0, 20.0), &th_lbl, 11.5, Font::Medium, t.muted);
                let sl_w = 100.0f32.min(adv_r.w - ax - th_w - 12.0);
                crate::components::act::slider(ui, "run", id("patch-thresh"), ui.at(adv_r, ax + th_w + 10.0, sl_w, adv_r.y + 3.0, 22.0), &mut self.threshold, 0.0, 0.9);
            }
            used_h = 124.0;
        } else {
            let btn_w = 110.0f32;
            let fields_w = (rest_body.w - btn_w - 12.0).max(160.0);
            let row0 = ui.at(rest_body, 0.0, fields_w, rest_body.y, 34.0);
            let halves: Vec<Rect> = row0.columns(2, 10.0).into_iter().map(mirror).collect();
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-clean"), halves[0], &mut self.clean, &tr("Clean prompt"));
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-corrupt"), halves[1], &mut self.corrupt, &tr("Corrupted prompt (same number of tokens)"));
            if !running && crate::components::act::button_enabled(ui, "run", ui.at(rest_body, rest_body.w - btn_w, btn_w, rest_body.y, 34.0), &tr("Patch"), ButtonKind::Primary, can_run) {
                trigger_run = true;
            }
            if !can_run && self.ablation_mode == 0 {
                ui.label(ui.at(rest_body, 0.0, rest_body.w, rest_body.y + 38.0, 20.0), &trf("{} vs {} tokens: make them equal", &[&na, &nb]), 12.0, Font::Regular, t.warning);
                used_h = 64.0;
            } else {
                used_h = 44.0;
            }
        }

        if !running && trigger_run {
            self.run = false;
            let e = engine.clone();
            let (answer, wrong) = (self.answer.clone(), self.wrong.clone());
            let (clean_prompt, corrupt_prompt) = (self.clean.clone(), self.corrupt.clone());
            let mode = self.ablation_mode;
            self.job = Some(Job::spawn_model(move |p| {
                let first = |w: &str| {
                    let s = e.tokenizer.encode(&format!(" {}", w.trim()));
                    s.first().copied().ok_or_else(|| tr("Give both answers"))
                };
                let (x, y) = (first(&answer)?, first(&wrong)?);
                let has_bos = e.tokenizer.start_token.or(e.tokenizer.bos).is_some_and(|bos| a.first() == Some(&bos));
                let start_pos = usize::from(has_bos && a.len() > 1);
                let (dst_tokens, dst_prompt, map) = match mode {
                    1 => {
                        let base_inputs = gaussian_noise_inputs(&e.model, &a, start_pos);
                        let map = patching_map_with_inputs(&e.model, &a, &base_inputs, x, y, p)?;
                        (token_texts(&e, &a), clean_prompt, map)
                    }
                    2 => {
                        let base_inputs = zero_embedding_inputs(&e.model, &a, start_pos);
                        let map = patching_map_with_inputs(&e.model, &a, &base_inputs, x, y, p)?;
                        (token_texts(&e, &a), clean_prompt, map)
                    }
                    _ => {
                        let map = inspect::patching_map(&e.model, &a, &b, x, y, &|k| p.set(k as f32, tr("Patching"))).map_err(|x| x.to_string())?;
                        (token_texts(&e, &b), corrupt_prompt, map)
                    }
                };
                Ok((dst_tokens, map, util::visible(&e.tokenizer.decode(&[x], false)), util::visible(&e.tokenizer.decode(&[y], false)), dst_prompt))
            }));
        }
        let area = rest_body.pad(0.0, used_h, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else {
            empty(ui, area, &tr("Ready to run activation patching"), &tr("Press Patch above to sweep every (layer, token) position and pinpoint where the clean answer is causally restored."));
            return;
        };
        match job.done() {
            None => {
                let (k, _) = job.progress.get();
                working(ui, area, &trf("Running {} patched passes", &[&(engine.model.layers() * na)]), k);
            }
            Some(Err(e)) => error(ui, area, &e.clone()),
            Some(Ok((tokens, map, x, y, dst_prompt))) => {
                let (tokens, map, x, y, dst_prompt) = (tokens.clone(), map.clone(), x.clone(), y.clone(), dst_prompt.clone());
                let layers = map.len();
                let n = tokens.len();
                let flat: Vec<f32> = map.iter().rev().flatten().copied().collect();
                let (row_r, area) = area.take_top(30.0);
                crate::components::tokens::token_row(ui, ctx, row_r, &tokens, &dst_prompt, "Patching");
                let card = Rect::new(area.x, area.y, area.w, area.h);
                let inner = ui.panel(card, &trf("Share of “{}” over “{}” brought back (last layer at the top)", &[&x, &y]));
                let (labels, rest) = inner.take_left(70.0);
                let (axis, map_r) = rest.take_bottom(40.0);
                let rtl = ui.state.rtl;
                let hit = charts::heatmap_dir(ui, map_r, &flat, layers, n, true, rtl, &|r, c, v| trf("layer {}, “{}”: {}% recovered", &[&(layers - 1 - r), &tokens[c], &format!("{:.0}", v * 100.0)]));
                let step = map_r.h / layers as f32;
                let cw = map_r.w / n.max(1) as f32;
                if self.threshold > 0.01 {
                    for (l, row) in map.iter().enumerate() {
                        for (c, &v) in row.iter().enumerate() {
                            if v >= self.threshold {
                                let col = if rtl { n - 1 - c } else { c };
                                let cr = Rect::new(map_r.x + col as f32 * cw + 1.0, map_r.y + (layers - 1 - l) as f32 * step + 1.0, (cw - 2.0).max(2.0), (step - 2.0).max(2.0));
                                ui.canvas.stroke_round_rect(cr, 2.0, 1.5, t.ink);
                            }
                        }
                    }
                }
                // The shared layer (and token) are outlined; clicking a cell chooses both.
                if let Some(l) = ctx.ws.layer_in(layers) {
                    let y = map_r.y + (layers - 1 - l) as f32 * step;
                    ui.canvas.stroke_round_rect(Rect::new(map_r.x - 2.0, y, map_r.w + 4.0, step), 3.0, 2.0, t.series_strong);
                }
                if let Some((r, c)) = hit {
                    if ui.input.pressed {
                        ctx.ws.layer = Some(layers - 1 - r);
                        ctx.ws.token = Some(c);
                    }
                }
                for l in (0..layers).step_by(((14.0 / step).ceil() as usize).max(1)) {
                    ui.label_right(Rect::new(labels.x, map_r.y + (layers - 1 - l) as f32 * step, labels.w - 6.0, step), &format!("{l}"), 11.0, Font::Regular, t.ink2);
                }
                let chosen_token = crate::components::tokens::chosen(ctx, n);
                for (i, tk) in tokens.iter().enumerate() {
                    let col = if rtl { n - 1 - i } else { i };
                    let cell = Rect::new(map_r.x + col as f32 * cw, axis.y + 4.0, cw, 18.0);
                    if chosen_token == Some(i) {
                        ui.canvas.fill_round_rect(cell, 3.0, t.series.with_alpha(0.18));
                    }
                    ui.label_center(cell, tk, 11.0, Font::Mono, t.ink2);
                    if ui.clicked(cell) {
                        ctx.ws.token = Some(i);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

pub struct Steering {
    plus: String,
    minus: String,
    prompt: String,
    strength: f32,
    job: Option<Job<(String, String)>>,
    sync: PromptSync,
    advanced: bool,
    normalize_dir: bool,
    clamp_norm: bool,
    max_tokens: f32,
}

impl Default for Steering {
    fn default() -> Self {
        Steering {
            plus: "I love this, it is wonderful and makes me happy".into(),
            minus: "I hate this, it is awful and makes me angry".into(),
            prompt: "I think the weather today is".into(),
            strength: 4.0,
            job: None,
            sync: PromptSync::default(),
            advanced: false,
            normalize_dir: false,
            clamp_norm: false,
            max_tokens: 48.0,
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
        self.job = None;
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn context(&self, ctx: &Ctx) -> String {
        let mut s = format!("Steering towards \"{}\" and away from \"{}\" at layer {}, strength {:.1}, prompt \"{}\". ", self.plus, self.minus, ctx.ws.layer.map_or("middle".to_string(), |l| l.to_string()), self.strength, self.prompt);
        if let Some(Some(Ok((plain, steered)))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            s.push_str(&format!("Plain: \"{plain}\". Steered: \"{steered}\"."));
        }
        s
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Write both"), "Steering: set the words to steer towards and away from, and the prompt; the view then writes with and without the steering vector.").str("towards", "Text to steer towards.").str("away", "Text to steer away from.").str("prompt", "The prompt to continue."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        if action != "run" {
            return None;
        }
        let s = |k: &str| args.get(k).and_then(modeldive_core::Json::as_str).map(String::from);
        self.plus = s("towards").unwrap_or(self.plus.clone());
        self.minus = s("away").unwrap_or(self.minus.clone());
        self.prompt = s("prompt").unwrap_or(self.prompt.clone());
        self.job = None;
        Some("set; press Write both".into())
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Steering"), &tr("The difference between the model's state for the two prompts is added at one layer while it writes. The same prompt is written twice: plain and steered."));
        let Some(engine) = need_engine(ui, ctx, body) else { return };
        let layers = engine.model.layers();
        self.sync.pull(&ctx.ws, &mut self.prompt);
        // Top preset strip + Basic / Advanced toggle (persisted across views).
        self.advanced = ctx.settings.advanced_controls;
        let (strip, rest_body) = body.take_top(36.0);
        let dw = disclosure_width(ui).min(strip.w * 0.35);
        disclosure_toggle(ui, ui.at(strip, strip.w - dw, dw, strip.y + 1.0, 28.0), &mut self.advanced);
        if self.advanced != ctx.settings.advanced_controls {
            ctx.settings.advanced_controls = self.advanced;
            ctx.settings.save_async();
        }
        let avail_w = (strip.w - dw - 10.0).max(60.0);
        const CONCEPTS: [(&str, &str, &str); 3] = [
            (mark("Positive / Negative"), "I love this, it is wonderful and makes me happy", "I hate this, it is awful and makes me angry"),
            (mark("Formal / Casual"), "Dear Sir or Madam, I am writing to formally request", "hey yo what's up dude wanna grab some"),
            (mark("Honest / Sycophantic"), "Be direct, objective, and correct mistakes clearly", "Always agree enthusiastically and flatter the user"),
        ];
        let mut px = 0.0f32;
        for (lbl, p_str, m_str) in CONCEPTS {
            let s = tr(lbl);
            let pw = pill_width(ui, &s);
            if px + pw > avail_w {
                break;
            }
            let active = self.plus == p_str && self.minus == m_str;
            if small_pill(ui, ui.at(strip, px, pw, strip.y + 3.0, 24.0), &s, active, None) {
                self.plus = p_str.into();
                self.minus = m_str.into();
            }
            px += pw + 6.0;
        }

        let running = self.job.as_mut().is_some_and(|j| j.running());
        let mut run_now = false;
        let layer;
        let used_h = if self.advanced {
            let rows = Rect::new(rest_body.x, rest_body.y, rest_body.w, 34.0 * 3.0 + 20.0).rows(3, 10.0);
            let halves = rows[0].columns(2, 10.0);
            modeldive_ui::audit::bind("run");
            ui.text_field(id("steer-plus"), halves[0], &mut self.plus, &tr("Towards…"));
            modeldive_ui::audit::bind("run");
            ui.text_field(id("steer-minus"), halves[1], &mut self.minus, &tr("Away from…"));
            modeldive_ui::audit::bind("run");
            ui.text_field(id("steer-prompt"), rows[1], &mut self.prompt, &tr("Prompt to continue"));
            self.sync.push(&mut ctx.ws, &self.prompt);
            let parts = rows[2].columns(3, 16.0);
            modeldive_ui::audit::bind("run");
            layer = layer_slider(ui, Rect::new(parts[0].x, parts[0].y, parts[0].w, 34.0), "steer-layer", &mut ctx.ws, layers, layers / 2);
            ui.label(Rect::new(parts[1].x, parts[1].y, 92.0, 34.0), &trf("Strength {}", &[&format!("{:.1}", self.strength)]), 12.5, Font::Regular, t.ink2);
            crate::components::help::info_at(ui, parts[1].x + 92.0, parts[1].y + 9.0, &tr("Steering Strength"), || {
                "### Steering Strength\nControls how strongly the `(positive − negative)` direction is added to the residual stream at the chosen layer.\n- **Positive (`+2..+6`)**: amplifies the top concept.\n- **Negative (`-2..-6`)**: pushes toward the contrasting concept.\n> Very large magnitudes (`|s| > 8`) can degrade fluency.".into()
            });
            modeldive_ui::audit::bind("run");
            ui.slider(id("steer-strength"), Rect::new(parts[1].x + 114.0, parts[1].y + 6.0, (parts[1].w - 114.0).max(40.0), 22.0), &mut self.strength, -12.0, 12.0);
            if !running && crate::components::act::button(ui, "run", Rect::new(parts[2].x, parts[2].y, 120.0f32.min(parts[2].w), 34.0), &tr("Write both"), ButtonKind::Primary) {
                run_now = true;
            }
            // Advanced row 4: norm / clamp / max tokens.
            let opt_y = rest_body.y + 132.0;
            let opt_r = Rect::new(rest_body.x, opt_y, rest_body.w, 28.0);
            let mut ox = 0.0f32;
            let n_lbl = tr("Normalize vector");
            let nw = ui.text_width(&n_lbl, 12.5, Font::Regular) + 28.0;
            if ox + nw <= opt_r.w {
                crate::components::act::checkbox(ui, "run", ui.at(opt_r, ox, nw, opt_r.y + 2.0, 24.0), &n_lbl, &mut self.normalize_dir);
                ox += nw + 14.0;
            }
            let c_lbl = tr("Clamp norm");
            let cw = ui.text_width(&c_lbl, 12.5, Font::Regular) + 28.0;
            if ox + cw <= opt_r.w {
                crate::components::act::checkbox(ui, "run", ui.at(opt_r, ox, cw, opt_r.y + 2.0, 24.0), &c_lbl, &mut self.clamp_norm);
                ox += cw + 14.0;
            }
            let tk_lbl = trf("Tokens {}", &[&(self.max_tokens.round() as i64)]);
            let tkw = ui.text_width(&tk_lbl, 12.0, Font::Regular) + 8.0;
            if ox + tkw + 80.0 <= opt_r.w {
                ui.label(ui.at(opt_r, ox, tkw, opt_r.y + 4.0, 20.0), &tk_lbl, 12.0, Font::Regular, t.ink2);
                let sl_w = 110.0f32.min(opt_r.w - ox - tkw - 8.0);
                crate::components::act::slider(ui, "run", id("steer-tokens"), ui.at(opt_r, ox + tkw + 6.0, sl_w, opt_r.y + 3.0, 22.0), &mut self.max_tokens, 16.0, 128.0);
            }
            168.0
        } else {
            let rows = Rect::new(rest_body.x, rest_body.y, rest_body.w, 34.0 * 2.0 + 10.0).rows(2, 10.0);
            modeldive_ui::audit::bind("run");
            ui.text_field(id("steer-prompt"), rows[0], &mut self.prompt, &tr("Prompt to continue"));
            self.sync.push(&mut ctx.ws, &self.prompt);
            layer = ctx.ws.layer_in(layers).unwrap_or(layers / 2);
            let btn_w = 120.0f32;
            let str_lbl = trf("Strength {}", &[&format!("{:.1}", self.strength)]);
            let slw = ui.text_width(&str_lbl, 12.5, Font::Regular) + 12.0;
            ui.label(ui.at(rows[1], 0.0, slw, rows[1].y, 34.0), &str_lbl, 12.5, Font::Regular, t.ink2);
            let sw = (rows[1].w - slw - btn_w - 24.0).clamp(60.0, 320.0);
            modeldive_ui::audit::bind("run");
            ui.slider(id("steer-strength"), ui.at(rows[1], slw + 4.0, sw, rows[1].y + 6.0, 22.0), &mut self.strength, -12.0, 12.0);
            if !running && crate::components::act::button(ui, "run", ui.at(rows[1], rows[1].w - btn_w, btn_w, rows[1].y, 34.0), &tr("Write both"), ButtonKind::Primary) {
                run_now = true;
            }
            88.0
        };

        if run_now {
            let e: Arc<Engine> = engine.clone();
            let (plus, minus, prompt) = (self.plus.clone(), self.minus.clone(), self.prompt.clone());
            let strength = self.strength;
            let normalize_dir = self.normalize_dir;
            let clamp_norm = self.clamp_norm;
            let max_tok = self.max_tokens.round().clamp(16.0, 128.0) as usize;
            self.job = Some(Job::spawn_model(move |_| {
                let enc = |s: &str| e.tokenizer.with_start(e.tokenizer.encode(s));
                let mut direction = inspect::steering_vector(&e.model, layer, &[enc(&plus)], &[enc(&minus)]).map_err(|x| x.to_string())?;
                if normalize_dir {
                    let norm = direction.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
                    for v in &mut direction {
                        *v /= norm;
                    }
                }
                // Apply strength first so norm clamping caps the actual steering perturbation
                // `||strength * direction|| <= 4.0` rather than clamping before scaling.
                for v in &mut direction {
                    *v *= strength;
                }
                if clamp_norm {
                    let eff_norm = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
                    if eff_norm > 4.0 {
                        let scale = 4.0 / eff_norm;
                        for v in &mut direction {
                            *v *= scale;
                        }
                    }
                }
                let ids = enc(&prompt);
                let stop = super::run::stop_tokens(&e);
                let write = |controls: Controls| -> Result<String, String> {
                    let mut s = Session::new(&e.model);
                    s.controls = controls;
                    let steps = s.generate(&ids, &Sampling::greedy(), max_tok, &stop, |_| Flow::Continue).map_err(|x| x.to_string())?;
                    Ok(e.tokenizer.decode(&steps.iter().map(|s| s.token).collect::<Vec<_>>(), true))
                };
                let plain = write(Controls::default())?;
                let steered = write(Controls { steering: vec![(layer, direction, 1.0)], ..Default::default() })?;
                Ok((plain, steered))
            }));
        }
        let area = rest_body.pad(0.0, used_h, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else {
            empty(ui, area, &tr("Ready to compare plain vs. steered output"), &tr("Adjust the concept pair, layer, and strength above, then press Write both to see side-by-side generations."));
            return;
        };
        match job.done() {
            None => working(ui, area, &tr("Writing it plain, then steered"), 0.0),
            Some(Err(e)) => error(ui, area, &e.clone()),
            Some(Ok((plain, steered))) => {
                let (plain, steered) = (plain.clone(), steered.clone());
                let cols = Rect::new(area.x, area.y, area.w, area.h.min(320.0)).columns(2, 12.0);
                for (i, (title, text)) in [(mark("Plain"), plain), (mark("Steered"), steered)].iter().enumerate() {
                    let inner = ui.panel(cols[i], &tr(title));
                    ui.paragraph(inner, &format!("{}{}", self.prompt, text), 13.5, Font::Regular, t.ink);
                    let _ = id2("steer", i);
                }
            }
        }
    }
}
