//! Looking inside a running model: what every layer predicts, where attention goes, which parts
//! push the answer, which experts are chosen, which positions matter (patching), and steering.

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_engine::inspect;
use modeldive_engine::measure::{lens_cells, LensCell};
use modeldive_engine::model::{Controls, Record};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{empty, error, header, need_engine, working, View};
use crate::components::{layer_slider, open_in_menu, open_in_width, pill_width, prompt_box, small_pill, OpenIn};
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

/// The word to follow as one token (as it would stand after another word), with its text.
fn watched(tk: &modeldive_engine::tokenizer::Tokenizer, word: &str) -> Result<Option<(u32, String)>, String> {
    if word.is_empty() {
        return Ok(None);
    }
    let spaced = tk.encode(&format!(" {word}"));
    let one = if spaced.len() == 1 { spaced[0] } else { tk.encode(word).first().copied().ok_or_else(|| tr("That token is empty"))? };
    Ok(Some((one, util::visible(&tk.decode(&[one], false)))))
}

/// Dark or white, whichever reads better on `c`.
fn ink_on(c: modeldive_ui::Color) -> modeldive_ui::Color {
    let light = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
    if light > 0.55 { modeldive_ui::Color::rgb(16, 20, 28) } else { modeldive_ui::Color::WHITE }
}

fn token_texts(e: &Engine, ids: &[u32]) -> Vec<String> {
    ids.iter().map(|&i| util::visible(&e.tokenizer.decode(&[i], false))).collect()
}

// ---------------------------------------------------------------------------------------------

struct LensResult {
    tokens: Vec<String>,
    lens: super::probe::Lens,
    /// Per state and position: how each layer stands beside the final answer (language models).
    cells: Vec<Vec<LensCell>>,
    /// The word followed, when it is not each position's own answer.
    watch: Option<String>,
}

/// What a cell's colour stands for.
const LENS_SHOW: [&str; 4] = [mark("Each layer's guess"), mark("Chance of the answer"), mark("Distance from the answer"), mark("Doubt")];
const LENS_KEYS: [&str; 4] = ["guess", "answer", "distance", "doubt"];

pub struct Lens {
    text: String,
    /// Follow this word through the layers instead of each position's own answer.
    watch: String,
    show: usize,
    job: Option<Job<LensResult>>,
    sync: PromptSync,
}

impl Default for Lens {
    fn default() -> Self {
        let show = std::env::var("MODELDIVE_LENS_SHOW").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(3);
        Lens { text: "The capital of France is".into(), watch: String::new(), show, job: None, sync: PromptSync::default() }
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
        if let Some(Some(Ok(r))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            s.push_str(&format!("{} positions × {} rows (embed + layers). ", r.tokens.len(), r.lens.len()));
            let at = crate::components::tokens::chosen(ctx, r.tokens.len()).unwrap_or(r.tokens.len().saturating_sub(1));
            let row = |l: usize| if l == 0 { "embed".to_string() } else { format!("layer {}", l - 1) };
            s.push_str(&format!("After “{}”: {}. ", r.tokens.get(at).map(String::as_str).unwrap_or(""), r.lens.iter().enumerate().filter_map(|(l, x)| x.get(at)?.first().map(|(w, p)| format!("{} “{w}” {:.0}%", row(l), p * 100.0))).collect::<Vec<_>>().join(", ")));
            if !r.cells.is_empty() {
                let settled = modeldive_engine::measure::settled(&r.cells);
                s.push_str(&format!("The answer stays on top from: {}. ", settled.iter().zip(&r.tokens).map(|(l, t)| format!("“{t}” {}", if *l >= r.cells.len() { "never".into() } else { row(*l) })).collect::<Vec<_>>().join(", ")));
            }
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> modeldive_core::Json {
        use modeldive_core::{obj, Json};
        let Some(Some(Ok(r))) = self.job.as_ref().map(|j| j.result.as_ref()) else { return Json::Null };
        let mut rows = Vec::new();
        for (l, layer) in r.lens.iter().enumerate() {
            for (i, top) in layer.iter().enumerate() {
                let mut o = obj! { "layer" => if l == 0 { "embed".to_string() } else { (l - 1).to_string() }, "position" => i, "after" => r.tokens.get(i).cloned(), "guess" => top.first().map(|t| t.0.clone()), "chance" => top.first().map(|t| f64::from(t.1)) };
                if let Some(c) = r.cells.get(l).and_then(|c| c.get(i)) {
                    o.insert("chance_of_answer", f64::from(c.answer));
                    o.insert("rank_of_answer", i64::from(c.rank));
                    o.insert("distance_bits", f64::from(c.gap));
                    o.insert("doubt_bits", f64::from(c.entropy));
                }
                rows.push(o);
            }
        }
        let settled: Vec<Json> = modeldive_engine::measure::settled(&r.cells).into_iter().zip(&r.tokens).map(|(l, t)| obj! { "after" => t.clone(), "settled_from_layer" => if l == 0 { Json::from("embed") } else if l >= r.cells.len() { Json::Null } else { Json::from(l as i64 - 1) } }).collect();
        obj! { "prompt" => self.text.clone(), "followed_word" => r.watch.clone(), "settled" => Json::Array(settled), "cells" => Json::Array(rows) }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Run the logit lens again"), "Run the logit lens on a prompt: what each layer would predict as the next token. The context then lists the guesses by layer.").str("prompt", "The text (default: the Workspace prompt).").str("follow", "Follow this word through the layers instead of each position's own answer (language models).").long(),
            A::new("show", mark("Choose what the lens shows"), "What the cells show: each layer's guess; the chance it gives the final answer (or the followed word); how far its whole distribution is from the final one, in bits; or its own doubt, in bits.").choice("what", "guess, answer, distance or doubt.", &LENS_KEYS).req(),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(modeldive_core::Json::as_str);
        match action {
            "run" => {
                self.job = None;
                if let Some(w) = s("follow") {
                    self.watch = w.to_string();
                }
                act_run(&mut self.text, args)
            }
            "show" => {
                self.show = LENS_KEYS.iter().position(|k| s("what") == Some(k))?;
                Some(format!("showing {}", LENS_SHOW[self.show]))
            }
            _ => None,
        }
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
        // Only a language model's layers can all be read beside its final answer.
        let deep = vin.is_some() || matches!(probe, Some(super::probe::Probe::Llm(_)));
        let mut enter = false;
        let line = Rect::new(body.x, body.y, body.w, 34.0);
        let line = if deep && body.w >= 560.0 {
            let (f, rest) = ui.trail(line, 180.0);
            enter = crate::components::act::text_field(ui, "run", id("lens-watch"), f, &mut self.watch, &tr("Follow a word…"));
            ui.at(rest, 0.0, rest.w - 10.0, rest.y, 34.0)
        } else {
            line
        };
        if prompt_box(ui, line, ("lens-text", &tr("Look")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.job.is_none() || (enter && !running) {
            let text = self.text.clone();
            let watch = self.watch.trim().to_string();
            let probe = probe.clone();
            self.job = Some(Job::spawn_model(move |_| match (vin, probe) {
                (Some(v), _) => {
                    // A picture and the prompt through the chat template; the lens at the shown positions.
                    let run = super::probe::vlm_run(&v, &text)?;
                    let model = &v.vlm.llm;
                    let p = inspect::probe(model, &run.ids, &run.controls, Record { states: true, ..Default::default() }).map_err(|x| x.to_string())?;
                    let d = model.hidden;
                    let followed = watched(&v.vlm.tokenizer, &watch)?;
                    let cells = lens_cells(model, &p.states, &run.shown, followed.as_ref().map(|w| w.0));
                    let lens = p
                        .states
                        .iter()
                        .map(|st| {
                            let rows: Vec<f32> = run.shown.iter().flat_map(|&q| st[q * d..(q + 1) * d].iter().copied()).collect();
                            let logits = model.logits(&rows, run.shown.len());
                            (0..run.shown.len()).map(|i| inspect::top_k(&modeldive_engine::model::softmax_vec(&logits[i * model.vocab..(i + 1) * model.vocab]), 5).into_iter().map(|(id, q)| (util::visible(&v.vlm.tokenizer.decode(&[id], false)), q)).collect()).collect()
                        })
                        .collect();
                    Ok(LensResult { tokens: run.tokens, lens, cells, watch: followed.map(|w| w.1) })
                }
                (None, None) => Err(tr("No model")),
                (None, Some(probe)) => match probe {
                super::probe::Probe::Llm(e) => {
                    let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                    let p = inspect::probe(&e.model, &ids, &Controls::default(), Record { states: true, ..Default::default() }).map_err(|x| x.to_string())?;
                    let lens = inspect::logit_lens(&e.model, &p, 5).into_iter().map(|layer| layer.into_iter().map(|top| top.into_iter().map(|(id, p)| (util::visible(&e.tokenizer.decode(&[id], false)), p)).collect()).collect()).collect();
                    let followed = watched(&e.tokenizer, &watch)?;
                    let shown: Vec<usize> = (0..ids.len()).collect();
                    let cells = lens_cells(&e.model, &p.states, &shown, followed.as_ref().map(|w| w.0));
                    Ok(LensResult { tokens: token_texts(&e, &ids), lens, cells, watch: followed.map(|w| w.1) })
                }
                super::probe::Probe::Enc(enc) => super::probe::encoder_lens(&enc, &text, 5).map(|(tokens, lens)| LensResult { tokens, lens, cells: Vec::new(), watch: None }),
                super::probe::Probe::S2s(m) => super::probe::s2s_pass(&m, &text).map(|p| LensResult { tokens: p.target, lens: p.lens, cells: Vec::new(), watch: None }),
                },
            }));
        }
        let area = body.pad(0.0, 48.0, 0.0, 0.0);
        let Some(job) = self.job.as_mut() else { return };
        match job.done() {
            None => working(ui, area, &tr("Reading every layer"), 0.0),
            Some(Err(e)) => error(ui, area, &e.clone()),
            Some(Ok(res)) => {
                let (tokens, lens) = (&res.tokens, &res.lens);
                let n = tokens.len();
                let rows = lens.len();
                let show = if res.cells.is_empty() { 0 } else { self.show };
                let area = if res.cells.is_empty() {
                    area
                } else {
                    let (bar, area) = area.take_top(38.0);
                    modeldive_ui::audit::bind("show");
                    if let Some(k) = crate::components::segmented_strip(ui, "lens-show", Rect::new(bar.x, bar.y, bar.w, 30.0), &LENS_SHOW, show) {
                        self.show = k;
                    }
                    area
                };
                let word = res.watch.clone();
                let settled = modeldive_engine::measure::settled(&res.cells);
                // The widest value of the two measures in bits, to colour them by.
                let top_of = |f: &dyn Fn(&LensCell) -> f32| res.cells.iter().flatten().map(f).fold(1e-6, f32::max);
                let (gap_max, doubt_max) = (top_of(&|c| c.gap), top_of(&|c| c.entropy));
                let (row_r, area) = area.take_top(30.0);
                crate::components::tokens::token_row(ui, ctx, row_r, tokens, &self.text, "Logit lens");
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
                            let deep = res.cells.get(ri).and_then(|x| x.get(c));
                            let (k, words) = match (show, deep) {
                                (1, Some(d)) => (d.answer, format!("{:.0}%", d.answer * 100.0)),
                                (2, Some(d)) => (d.gap / gap_max, format!("{:.1}", d.gap)),
                                (3, Some(d)) => (d.entropy / doubt_max, format!("{:.1}", d.entropy)),
                                _ => (*p, best.clone()),
                            };
                            let fill = t.sequential(k.clamp(0.0, 1.0).powf(0.6));
                            ui.canvas.fill_round_rect(cell, 3.0, fill);
                            ui.label_center(cell.pad(3.0, 0.0, 3.0, 0.0), &words, 11.5, Font::Mono, ink_on(fill));
                            // From here on the final answer stays on top.
                            if show <= 1 && ri > 0 && settled.get(c) == Some(&ri) {
                                ui.canvas.fill_rect(Rect::new(cell.x, cell.bottom() - 2.0, cell.w, 2.0), t.diverge[1]);
                            }
                            if ui.hover(cell) {
                                let mut list: Vec<String> = top.iter().map(|(w, p)| format!("{:>5.1}%  {}", p * 100.0, w)).collect();
                                if let Some(d) = deep {
                                    list.push(match &word {
                                        Some(w) => trf("“{}”: {}%, place {}", &[w, &format!("{:.1}", d.answer * 100.0), &d.rank]),
                                        None => trf("the final answer: {}%, place {}", &[&format!("{:.1}", d.answer * 100.0), &d.rank]),
                                    });
                                    list.push(trf("{} bits from the final layer, {} bits of doubt", &[&format!("{:.2}", d.gap), &format!("{:.2}", d.entropy)]));
                                }
                                ui.tip_here(trf("{}, after “{}”\n{}", &[&name, &crate::components::tokens::plain(&tokens[c]), &list.join("\n")]));
                            }
                        }
                    }
                    let mut y = a.y + 28.0 + rows as f32 * row_h + 10.0;
                    if !settled.is_empty() {
                        let late = settled.iter().filter(|l| **l + 1 >= rows).count();
                        let text = match (&word, show) {
                            (_, 2) => tr("How many bits this layer's whole list of guesses is from the last layer's. It reaches 0 at the top; a sudden drop is where the answer was worked out."),
                            (_, 3) => tr("How undecided each layer is, in bits: 0 is certain, one bit is a coin toss between two words."),
                            (Some(w), _) => trf("Following “{}”: the orange line marks where it takes the first place and keeps it.", &[w]),
                            _ => trf("The orange line marks the layer from which the final answer stays on top. {} of {} positions are decided only in the last layer.", &[&late, &n]),
                        };
                        y += ui.paragraph(Rect::new(a.x, y, area.w.min(860.0), 40.0), &text, 12.0, Font::Regular, t.ink2) + 8.0;
                    }
                    y - a.y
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

    /// Every head in numbers: how widely it looks, and how much of it goes to itself, the token
    /// before and the first token.
    fn data(&self, ctx: &Ctx) -> modeldive_core::Json {
        use modeldive_core::{obj, Json};
        let Some(Some(Ok(res))) = self.job.as_ref().map(|j| j.result.as_ref()) else { return Json::Null };
        let (tokens, keys, layers): (&[String], &[String], &[Vec<f32>]) = match &res.pass {
            Some(p) => p.part(self.part),
            None => (&res.tokens, &res.tokens, &res.layers),
        };
        let (n, nc) = (tokens.len(), keys.len());
        let square = !matches!((&res.pass, self.part), (Some(_), super::probe::Part::Cross));
        let mut rows = Vec::new();
        for (l, a) in layers.iter().enumerate().filter(|_| n * nc > 0) {
            for (h, m) in a.chunks_exact(n * nc).enumerate() {
                let mean = |f: &dyn Fn(usize) -> f32, from: usize| (from..n).map(f).sum::<f32>() as f64 / (n - from).max(1) as f64;
                let wide = mean(&|q| (-m[q * nc..(q + 1) * nc].iter().filter(|p| **p > 0.0).map(|p| p * p.ln()).sum::<f32>()).exp(), 0);
                let mut o = obj! { "layer" => l, "head" => h, "tokens_looked_at" => wide, "on_the_first_token" => mean(&|q| m[q * nc], 1.min(n - 1)) };
                if square {
                    o.insert("on_itself", mean(&|q| m[q * nc + q], 0));
                    o.insert("on_the_token_before", mean(&|q| if q > 0 { m[q * nc + q - 1] } else { 0.0 }, 1.min(n - 1)));
                }
                rows.push(o);
            }
        }
        let mut j = obj! { "prompt" => self.text.clone(), "tokens" => Json::Array(tokens.iter().map(|t| Json::from(t.clone())).collect()), "heads" => Json::Array(rows) };
        let (l, h) = (ctx.ws.layer.unwrap_or(0), ctx.ws.head.unwrap_or(0));
        if let Some(m) = layers.get(l).and_then(|a| a.get(h * n * nc..(h + 1) * n * nc)).filter(|m| !m.is_empty() && n <= 256) {
            j.insert("chosen", obj! { "layer" => l, "head" => h, "weights" => Json::Array(m.chunks(nc).map(|r| Json::Array(r.iter().map(|v| Json::from(f64::from(*v))).collect())).collect()) });
        }
        j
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
                // A layer or head the model does not have is said, not kept.
                if let Some(e) = ctx.model.as_mut().filter(|m| m.kind == crate::ModelKind::TextGeneration).and_then(|m| m.engine()) {
                    let (layers, heads) = (e.model.blocks.len(), e.model.heads());
                    if let Some(l) = n("layer").filter(|l| *l >= layers) {
                        return Some(format!("there is no layer {l}: the model has {layers}, counted from 0"));
                    }
                    if let Some(h) = n("head").filter(|h| *h >= heads) {
                        return Some(format!("there is no head {h}: each layer has {heads}, counted from 0"));
                    }
                }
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
        let cols = ((heads as f32).sqrt().ceil() as usize).clamp(1, 6);
        let (grid, detail) = ui.lead(rest, (rest.w * 0.42).max(260.0).min(cols as f32 * 120.0 + 12.0));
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
        // With room beside the map, the chosen token's row stands there and the map takes the height.
        let beside = d.w - label_w - (d.h - 64.0) > 240.0;
        let side = (d.w - label_w).min(if beside { d.h - 64.0 } else { d.h - 230.0 }).max(120.0);
        // The map stands on the reading side, its labels outside it.
        let hm = if rtl { Rect::new(d.right() - label_w - side, d.y + 20.0, side, side) } else { Rect::new(d.x + label_w, d.y + 20.0, side, side) };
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
            let view = ui.at(d, 0.0, d.w.min(side + label_w + 8.0), hm.y, side);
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
        let lr = if beside { Rect::new(hm.x, hm.y, side, side) } else { Rect::new(hm.x, tr_r.bottom() + 8.0, side, (d.bottom() - tr_r.bottom() - 8.0).max(80.0)) };
        if lr.h >= 80.0 {
            let title = if chosen_token.is_some() { trf("Where “{}” looks", &[&tokens[q]]) } else { tr("Where the last token looks") };
            let place = if beside { ui.at(d, label_w + side + 20.0, d.w - label_w - side - 20.0, lr.y, lr.h) } else { Rect::new(d.x, lr.y, d.w, lr.h) };
            let inner = ui.panel(place, &title);
            let from = (nc == n).then_some(q);
            looks(ui, inner, row, keys, from, rtl, &|k, v| tip(q, k, v));
        }
    }
}

/// Where one token looks, as a picture: the words stand in a row and a curve rises from the
/// looking token to each word it looks at, heavier the more it looks there; the one it looks at
/// most carries its share. `from` is the looking token's own place in the row (none when it
/// reads another text, as in cross-attention: then the looks come down from above).
fn looks(ui: &mut Ui, r: Rect, row: &[f32], keys: &[String], from: Option<usize>, rtl: bool, tip: &dyn Fn(usize, f32) -> String) {
    let t = ui.theme.clone();
    let n = row.len();
    if n == 0 || r.w < 40.0 || r.h < 22.0 {
        return;
    }
    let step = r.w / n as f32;
    let x = |i: usize| if rtl { r.right() - step * (i as f32 + 0.5) } else { r.x + step * (i as f32 + 0.5) };
    // A low picture keeps the looks and drops the words under them.
    let named = r.h >= 62.0;
    let base = r.bottom() - if named { 22.0 } else { 5.0 };
    let top = r.y + if named { 16.0 } else { 2.0 };
    let most = row.iter().fold(1e-9f32, |a, v| a.max(*v));
    let best = (0..n).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap_or(0);
    let live = ui.hover(r);
    if live {
        ui.state.animating = true;
    }
    let time = ui.input.time as f32;
    ui.canvas.line(r.x, base, r.right(), base, 1.0, t.grid);
    let origin = from.map(|q| (x(q), base)).unwrap_or((r.x + r.w / 2.0, top));
    // Weak looks first, so the strong ones lie on top.
    let mut order: Vec<usize> = (0..n).filter(|i| row[*i] >= 0.004).collect();
    order.sort_by(|a, b| row[*a].total_cmp(&row[*b]));
    for &i in &order {
        let k = row[i] / most;
        let c = t.series.with_alpha(0.14 + 0.86 * k);
        let width = 1.0 + 4.5 * k;
        let to = (x(i), base);
        let at = |u: f32| -> (f32, f32) {
            match from {
                // Along the row: a curve whose height follows the distance.
                Some(_) => {
                    let rise = (base - top - 4.0) * ((origin.0 - to.0).abs() / r.w).sqrt().clamp(0.16, 1.0);
                    (origin.0 + (to.0 - origin.0) * u, base - (u * std::f32::consts::PI).sin() * rise)
                }
                // From above: it falls onto the word, easing in.
                None => (origin.0 + (to.0 - origin.0) * u, origin.1 + (to.1 - origin.1) * u * u),
            }
        };
        if from == Some(i) {
            // Looking at itself: a small loop over its own word.
            ui.canvas.stroke_circle(to.0, base - 9.0, 8.0, width.min(3.5), c);
        } else {
            let pts: Vec<(f32, f32)> = (0..=24).map(|s| at(s as f32 / 24.0)).collect();
            ui.canvas.polyline(&pts, width, c);
            if live && k > 0.3 {
                let p = at((time * 0.6 + i as f32 * 0.13).fract());
                ui.canvas.fill_circle(p.0, p.1, 2.0 + 2.0 * k, t.series_strong);
            }
        }
    }
    let every = ((46.0 / step).ceil() as usize).max(1);
    for i in 0..n {
        let k = row[i] / most;
        let own = from == Some(i);
        ui.canvas.fill_circle(x(i), base, if own { 4.5 } else { 2.0 + 4.0 * k.sqrt() }, if own { t.palette[1] } else { t.series.with_alpha(0.3 + 0.7 * k) });
        if named && (i % every == 0 || i == best || own) {
            let lw = (step * every as f32).max(52.0);
            let lr = Rect::new(x(i) - lw / 2.0, base + 6.0, lw, 16.0);
            ui.label_center(lr, crate::components::tokens::plain(&keys[i]), 10.5, if i == best || own { Font::Bold } else { Font::Mono }, if i == best || own { t.ink } else { t.muted });
        }
        let col = Rect::new(x(i) - step / 2.0, r.y, step, r.h);
        if ui.hover(col) {
            ui.canvas.fill_rect(Rect::new(x(i) - 0.5, top, 1.0, base - top), t.axis.with_alpha(0.5));
            ui.tip_here(tip(i, row[i]));
        }
    }
    if !named {
        return;
    }
    // The word it looks at most carries its share.
    let share = crate::lang::digits(&format!("{:.0}%", row[best] * 100.0));
    let sw = ui.text_width(&share, 11.5, Font::Bold) + 14.0;
    let sx = (x(best) - sw / 2.0).clamp(r.x, r.right() - sw);
    let sy = if from == Some(best) { base - 40.0 } else { (base - 30.0 - 4.0).max(top) };
    let tag = Rect::new(sx, sy, sw, 20.0);
    ui.canvas.fill_round_rect(tag, 10.0, t.series_strong);
    ui.label_center(tag, &share, 11.5, Font::Bold, t.page);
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

    fn data(&self, _ctx: &Ctx) -> modeldive_core::Json {
        use modeldive_core::{obj, Json};
        let Some(Some(Ok((tokens, map, answer, wrong, prompt)))) = self.job.as_ref().map(|j| j.result.as_ref()) else { return Json::Null };
        let cells = map.iter().enumerate().flat_map(|(l, row)| row.iter().enumerate().map(move |(p, v)| obj! { "layer" => l, "position" => p, "token" => tokens.get(p).cloned(), "recovered" => f64::from(*v) }));
        obj! { "clean" => self.clean.clone(), "changed" => prompt.clone(), "answer" => answer.clone(), "wrong" => wrong.clone(), "cells" => Json::Array(cells.collect()) }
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
        // Top preset strip (global Simple/Advanced mode controls fine-grained fields below).
        self.advanced = ctx.settings.is_advanced();
        let (strip, rest_body) = body.take_top(36.0);
        let avail_w = strip.w;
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
        let (mut a, mut b) = (enc(&self.clean), enc(&self.corrupt));
        // The two must line up token by token: the longer loses its first words, so the ends,
        // where the question is asked, stay together.
        let cut = a.len().abs_diff(b.len());
        if cut > 0 && self.ablation_mode == 0 && a.len().min(b.len()) > 2 {
            let start = usize::from(a[0] == b[0] && engine.tokenizer.start_token.or(engine.tokenizer.bos) == Some(a[0]));
            let long = if a.len() > b.len() { &mut a } else { &mut b };
            long.drain(start..start + cut);
        }
        let same = a.len() == b.len();
        // A small model answers in a moment: open with a result.
        if self.job.is_none() && !self.run && same && self.ablation_mode == 0 && engine.model.hidden <= 512 && engine.model.layers() * a.len() <= 400 {
            self.run = true;
        }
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
                ui.label(ui.at(bottom[2], 130.0, bottom[2].w - 130.0, bottom[2].y, 34.0), &trf("{} and {} tokens: too different to line up", &[&na, &nb]), 12.0, Font::Regular, t.warning);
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
            // Not mirrored here: `mirror` turns each half round the whole row.
            let row0 = Rect::new(rest_body.x, rest_body.y, fields_w, 34.0);
            let halves: Vec<Rect> = row0.columns(2, 10.0).into_iter().map(mirror).collect();
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-clean"), halves[0], &mut self.clean, &tr("Clean prompt"));
            modeldive_ui::audit::bind("run");
            ui.text_field(id("patch-corrupt"), halves[1], &mut self.corrupt, &tr("Corrupted prompt (same number of tokens)"));
            if !running && crate::components::act::button_enabled(ui, "run", ui.at(rest_body, rest_body.w - btn_w, btn_w, rest_body.y, 34.0), &tr("Patch"), ButtonKind::Primary, can_run) {
                trigger_run = true;
            }
            if !can_run && self.ablation_mode == 0 {
                ui.label(ui.at(rest_body, 0.0, rest_body.w, rest_body.y + 38.0, 20.0), &trf("{} and {} tokens: too different to line up", &[&na, &nb]), 12.0, Font::Regular, t.warning);
                used_h = 64.0;
            } else if cut > 0 && self.ablation_mode == 0 {
                ui.label(ui.at(rest_body, 0.0, rest_body.w, rest_body.y + 38.0, 20.0), &trf("The longer prompt starts {} tokens later, so both line up from the end.", &[&cut]), 12.0, Font::Regular, t.muted);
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
                let (x, y) = (crate::components::tokens::shown(&x).to_string(), crate::components::tokens::shown(&y).to_string());
                let layers = map.len();
                let n = tokens.len();
                let flat: Vec<f32> = map.iter().rev().flatten().copied().collect();
                let (row_r, area) = area.take_top(30.0);
                crate::components::tokens::token_row(ui, ctx, row_r, &tokens, &dst_prompt, "Patching");
                let card = Rect::new(area.x, area.y, area.w, area.h);
                let inner = ui.panel(card, &trf("Share of “{}” over “{}” brought back (last layer at the top)", &[&x, &y]));
                // An even map is an answer too: say so.
                let best = flat.iter().copied().fold(f32::MIN, f32::max);
                let inner = if x == y || best < 0.05 {
                    let line = if x == y { tr("Both prompts give the same answer, so there is nothing to bring back. Try two whose answers differ.") } else { tr("No single place brings the answer back: this model does not keep the fact in one spot, or does not know it.") };
                    let used = ui.paragraph(Rect::new(inner.x, inner.y, inner.w, 40.0), &line, 12.0, Font::Regular, t.warning);
                    inner.pad(0.0, used + 8.0, 0.0, 0.0)
                } else {
                    inner
                };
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
