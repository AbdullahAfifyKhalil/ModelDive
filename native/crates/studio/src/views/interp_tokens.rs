//! Inspect tokens: every position's next-token probabilities, entropy and surprisal for a typed
//! or generated text, and forking: click a position, pick another token there, and the model
//! continues from it. The forks form a tree; any two branches can be read side by side.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::Sampling;
use modeldive_engine::interp::{self, TokenRow};
use modeldive_engine::model::Controls;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Color, Font, Ui};

use super::{error, header, need_engine, working, View};
use crate::components::prompt_box;
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::workspace::PromptSync;
use crate::{Ctx, Engine};

/// One line of text the model read: the root (the prompt and its continuation) or a fork.
#[derive(Clone)]
pub struct Branch {
    pub parent: Option<usize>,
    /// Position of the first token that differs from the parent.
    pub at: usize,
    pub ids: Vec<u32>,
    pub pieces: Vec<String>,
    pub rows: Vec<TokenRow>,
    /// Tokens of the typed prompt (the rest was written by the model).
    pub prompt_len: usize,
}

impl Branch {
    /// Mean surprisal (bits) of the model-written part.
    pub fn mean_surprisal(&self) -> f32 {
        let s: Vec<f32> = self.rows.iter().skip(self.prompt_len.max(1)).filter_map(|r| r.surprisal).collect();
        if s.is_empty() { 0.0 } else { s.iter().sum::<f32>() / s.len() as f32 }
    }
    pub fn text_from(&self, e: &Engine, from: usize) -> String {
        e.tokenizer.decode(&self.ids[from.min(self.ids.len())..], true)
    }
}

/// Words drawn as chips that wrap; returns the clicked chip and the height used.
#[allow(clippy::too_many_arguments)]
pub fn chips(ui: &mut Ui, r: Rect, pieces: &[String], fill: &dyn Fn(usize) -> Color, chosen: Option<usize>, mark_from: Option<usize>, tip: &dyn Fn(usize) -> String) -> (Option<usize>, f32) {
    let t = ui.theme.clone();
    let (h, gap) = (24.0, 3.0);
    let (mut x, mut y) = (0.0f32, 0.0f32);
    let mut clicked = None;
    let rtl = ui.state.rtl;
    for (i, p) in pieces.iter().enumerate() {
        let w = (ui.text_width(p, 13.0, Font::Mono) + 10.0).clamp(18.0, r.w.max(20.0));
        if x + w > r.w && x > 0.0 {
            x = 0.0;
            y += h + gap;
        }
        let cx = if rtl { r.right() - x - w } else { r.x + x };
        let cell = Rect::new(cx, r.y + y, w, h);
        let bg = fill(i);
        ui.canvas.fill_round_rect(cell, 4.0, bg);
        if mark_from == Some(i) {
            ui.canvas.fill_rect(Rect::new(if rtl { cell.right() } else { cell.x - 2.0 }, cell.y, 2.0, h), t.series);
        }
        if chosen == Some(i) {
            ui.canvas.stroke_round_rect(cell.inset(-1.5), 5.0, 2.0, t.ink);
        }
        let dark = bg.r * 0.3 + bg.g * 0.59 + bg.b * 0.11;
        let ink = if bg.a <= 0.6 { t.ink } else if dark < 0.5 { Color::WHITE } else { Color::rgb(16, 20, 28) };
        ui.label_center(cell, p, 13.0, Font::Mono, ink);
        if ui.hover(cell) {
            ui.tip_here(tip(i));
        }
        if ui.clicked(cell) {
            clicked = Some(i);
        }
        x += w + gap;
    }
    (clicked, y + h)
}

pub fn pieces(e: &Engine, ids: &[u32]) -> Vec<String> {
    ids.iter().map(|&i| util::visible(&e.tokenizer.decode(&[i], false))).collect()
}

fn make_branch(e: &Engine, parent: Option<usize>, at: usize, ids: Vec<u32>, prompt_len: usize) -> Result<Branch, String> {
    let rows = interp::token_report(&e.model, &ids, &Controls::default(), 8).map_err(|x| x.to_string())?;
    Ok(Branch { parent, at, pieces: pieces(e, &ids), ids, rows, prompt_len })
}

const WRITE: usize = 24;

pub struct InspectTokens {
    text: String,
    sync: PromptSync,
    /// Write a continuation after the typed text (otherwise only the typed text is read).
    continue_text: bool,
    branches: Vec<Branch>,
    job: Option<Job<Branch>>,
    /// The branch shown, the one it is compared with, the chosen position.
    current: usize,
    compare: Option<usize>,
    position: Option<usize>,
    run: bool,
}

impl Default for InspectTokens {
    fn default() -> Self {
        InspectTokens { text: "The capital of France is".into(), sync: PromptSync::default(), continue_text: true, branches: Vec::new(), job: None, current: 0, compare: None, position: None, run: true }
    }
}

impl InspectTokens {
    fn start(&mut self, e: Arc<Engine>) {
        let (text, cont) = (self.text.clone(), self.continue_text);
        self.branches.clear();
        self.current = 0;
        self.compare = None;
        self.position = None;
        self.job = Some(
            Job::spawn_model(move |_| {
                let prompt = e.tokenizer.with_start(e.tokenizer.encode(&text));
                if prompt.is_empty() {
                    return Err(tr("Type some text first."));
                }
                let n = prompt.len();
                let ids = if cont && n > 0 {
                    let last = prompt[n - 1];
                    interp::fork(&e.model, &prompt[..n - 1], last, &Sampling::greedy(), WRITE, &e.tokenizer.eos).map_err(|x| x.to_string())?
                } else {
                    prompt
                };
                make_branch(&e, None, 0, ids, n)
            })
            .named(&tr("Reading every token")),
        );
    }

    fn fork_at(&mut self, e: Arc<Engine>, position: usize, token: u32) {
        let Some(b) = self.branches.get(self.current) else { return };
        if position == 0 || position > b.ids.len() {
            return;
        }
        let prefix = b.ids[..position].to_vec();
        let (parent, prompt_len) = (self.current, b.prompt_len.min(position));
        self.job = Some(
            Job::spawn_model(move |_| {
                let ids = interp::fork(&e.model, &prefix, token, &Sampling::greedy(), WRITE, &e.tokenizer.eos).map_err(|x| x.to_string())?;
                make_branch(&e, Some(parent), position, ids, prompt_len)
            })
            .named(&tr("Writing the fork")),
        );
    }

    fn depth(&self, i: usize) -> usize {
        let mut d = 0;
        let mut k = i;
        while let Some(p) = self.branches.get(k).and_then(|b| b.parent) {
            d += 1;
            k = p;
        }
        d
    }
}

impl View for InspectTokens {
    fn name(&self) -> &'static str {
        mark("Inspect tokens")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("How sure the model was at every token, and what it would have written instead: fork from any position")
    }
    fn reset(&mut self) {
        self.job = None;
        self.branches.clear();
        self.run = true;
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn context(&self, ctx: &Ctx) -> String {
        let _ = ctx;
        let mut s = format!("Inspect tokens on \"{}\": {} branches. ", self.text, self.branches.len());
        if let Some(b) = self.branches.get(self.current) {
            s.push_str(&format!("Branch {} has {} tokens, mean surprisal of the written part {:.2} bits. ", self.current, b.ids.len(), b.mean_surprisal()));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        Json::Array(
            self.branches
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    obj! { "branch" => i as i64, "parent" => b.parent.map(|p| Json::from(p as i64)).unwrap_or(Json::Null), "fork_at" => b.at as i64,
                        "tokens" => Json::Array(b.rows.iter().zip(&b.pieces).map(|(r, p)| obj! { "text" => p.clone(), "p" => r.p.map(Json::from).unwrap_or(Json::Null), "surprisal_bits" => r.surprisal.map(Json::from).unwrap_or(Json::Null), "entropy_bits" => r.entropy.map(Json::from).unwrap_or(Json::Null) }).collect()),
                        "mean_surprisal_bits" => b.mean_surprisal() }
                })
                .collect(),
        )
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Read a text token by token"), "Read a text (and, unless continue is false, let the model write 24 more tokens greedily); every position gets its top next-token probabilities, entropy and surprisal. Starts a new fork tree.").str("prompt", "The text (default: the Workspace prompt).").long().bool("continue", "Let the model continue the text (default true)."),
            A::new("fork", mark("Fork at a position with another token"), "Replace the token at a position of the shown branch with another token and let the model continue greedily; the fork is added to the tree and shown.").int("position", "Position in the shown branch, from 1 (the token that will be replaced).").range(1.0, 100000.0).str("token", "The replacement token's text (its first token is used); default: the model's second choice there."),
            A::new("select", mark("Show a branch of the fork tree"), "Show one branch of the fork tree, optionally compared side by side with another.").int("branch", "Branch number, from 0 (the root).").range(0.0, 10000.0).int("compare", "Branch to compare with (optional).").range(0.0, 10000.0),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "run" => {
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    self.text = p.to_string();
                }
                if let Some(c) = args.get("continue").and_then(Json::as_bool) {
                    self.continue_text = c;
                }
                self.run = true;
                Some(format!("reading \"{}\"", self.text))
            }
            "fork" => {
                let e = ctx.model.as_mut()?.engine()?;
                let b = self.branches.get(self.current)?;
                let pos = args.get("position").and_then(Json::as_i64)?.max(1) as usize;
                let row = b.rows.get(pos.saturating_sub(1))?;
                let token = match args.get("token").and_then(Json::as_str) {
                    Some(t) => *e.tokenizer.encode(t).first()?,
                    None => row.next.iter().map(|x| x.0).find(|&t| Some(&t) != b.ids.get(pos))?,
                };
                self.fork_at(e, pos, token);
                Some(format!("forking at position {pos}"))
            }
            "select" => {
                let n = self.branches.len();
                let b = args.get("branch").and_then(Json::as_i64).map(|v| v.max(0) as usize).filter(|&v| v < n)?;
                self.current = b;
                self.compare = args.get("compare").and_then(Json::as_i64).map(|v| v.max(0) as usize).filter(|&v| v < n);
                Some(format!("branch {b}"))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Inspect tokens"), &tr("Each token is shaded by how surprised the model was to see it. Click a token to see what else it expected there, then click an alternative to fork: the model continues from it, and the forks form a tree you can compare."));
        if super::probe::is_encoder(ctx) || super::probe::is_seq2seq(ctx) {
            return super::empty(ui, body, &tr("For language models"), &tr("Token probabilities and forking need a model that writes text one token at a time."));
        }
        let Some(e) = need_engine(ui, ctx, body) else { return };
        let running = self.job.as_mut().is_some_and(|j| j.running());
        let (bar, rest) = body.take_top(40.0);
        let (check_r, bar) = ui.trail(bar, 190.0);
        if prompt_box(ui, Rect::new(bar.x, bar.y, bar.w - 8.0, 34.0), ("tokens-text", &tr("Read")), &mut ctx.ws, &mut self.sync, &mut self.text, running) || self.run {
            self.run = false;
            self.start(e.clone());
        }
        let mut cont = self.continue_text;
        if ui.checkbox(Rect::new(check_r.x, check_r.y + 6.0, check_r.w, 24.0), &tr("Let the model continue"), &mut cont) {
            self.continue_text = cont;
        }
        // A finished job adds its branch.
        if let Some(job) = self.job.as_mut() {
            match job.done() {
                None => {}
                Some(Ok(b)) => {
                    let b = b.clone();
                    let fork = b.parent.is_some();
                    self.branches.push(b);
                    if fork {
                        self.compare = Some(self.current);
                    }
                    self.current = self.branches.len() - 1;
                    self.job = None;
                }
                Some(Err(err)) => {
                    let err = err.clone();
                    if self.branches.is_empty() {
                        return error(ui, rest, &err);
                    }
                    self.job = None;
                }
            }
        }
        if self.branches.is_empty() {
            return working(ui, rest, &tr("Reading every token"), 0.0);
        }
        let cur = self.current.min(self.branches.len() - 1);
        let b = self.branches[cur].clone();
        // Left: the branch's tokens; right: the chosen position's distribution; below: the tree.
        let (main, side) = ui.lead(rest, (rest.w * 0.62).max(320.0));
        let side = if ui.state.rtl { side.pad(0.0, 0.0, 16.0, 0.0) } else { side.pad(16.0, 0.0, 0.0, 0.0) };
        ui.label(Rect::new(main.x, main.y, main.w, 20.0), &if b.parent.is_none() { trf("{} tokens. Each surprised the model by {} bits on average: pale ones it saw coming, strong ones it did not.", &[&b.ids.len(), &format!("{:.1}", b.mean_surprisal())]) } else { trf("Fork {}: {} tokens, {} bits of surprise per written token", &[&cur, &b.ids.len(), &format!("{:.1}", b.mean_surprisal())]) }, 12.0, Font::Bold, t.ink2);
        let fill = |i: usize| -> Color {
            match b.rows[i].surprisal {
                // On the dark page too the more surprising is the stronger colour, not the paler one.
                Some(s) if t.dark => t.inset.mix(t.series, 0.06 + 0.74 * (s / 12.0).clamp(0.0, 1.0)),
                Some(s) => t.sequential((s / 12.0).clamp(0.0, 1.0)),
                None => t.muted.with_alpha(0.15),
            }
        };
        let tip = |i: usize| -> String {
            let r = &b.rows[i];
            match (r.p, r.surprisal, r.entropy) {
                (Some(p), Some(s), Some(h)) => trf("“{}”: probability {}%, surprisal {} bits, entropy before it {} bits, rank {}", &[&crate::components::tokens::plain(&b.pieces[i]), &format!("{:.2}", p * 100.0), &format!("{s:.2}"), &format!("{h:.2}"), &(r.rank.unwrap_or(0) + 1)]),
                _ => trf("“{}”: the first token (nothing predicts it)", &[&crate::components::tokens::plain(&b.pieces[i])]),
            }
        };
        let chips_r = Rect::new(main.x, main.y + 26.0, main.w, main.h * 0.45);
        let mut picked = None;
        let mark_from = if b.parent.is_some() { Some(b.at) } else { Some(b.prompt_len) };
        let pos = self.position;
        ui.scroll(id("tokens-chips"), chips_r, |ui, a| {
            let (c, h) = chips(ui, a, &b.pieces, &fill, pos, mark_from, &tip);
            picked = c;
            h + 6.0
        });
        if let Some(p) = picked {
            self.position = Some(p);
        }
        // The fork tree.
        let tree_r = Rect::new(main.x, chips_r.bottom() + 10.0, main.w, main.bottom() - chips_r.bottom() - 10.0);
        ui.label(Rect::new(tree_r.x, tree_r.y, tree_r.w, 20.0), &tr("Fork tree (click to show; the outlined one is compared)"), 12.0, Font::Bold, t.ink2);
        let rows = tree_r.pad(0.0, 24.0, 0.0, 0.0);
        let compare_r = Rect::new(rows.x, rows.y + rows.h * 0.5, rows.w, rows.h * 0.5);
        let list_r = Rect::new(rows.x, rows.y, rows.w, if self.compare.is_some() { rows.h * 0.5 - 6.0 } else { rows.h });
        let mut select = None;
        let mut compare = None;
        let depths: Vec<usize> = (0..self.branches.len()).map(|i| self.depth(i)).collect();
        let branches = self.branches.clone();
        let (current, compared) = (cur, self.compare);
        ui.scroll(id("tokens-tree"), list_r, |ui, a| {
            for (i, br) in branches.iter().enumerate() {
                let y = a.y + i as f32 * 26.0;
                let indent = depths[i] as f32 * 16.0;
                let row = Rect::new(a.x, y, a.w, 24.0);
                if i == current {
                    ui.canvas.fill_round_rect(row, 4.0, t.series.with_alpha(0.15));
                }
                if compared == Some(i) {
                    ui.canvas.stroke_round_rect(row, 4.0, 1.5, t.series);
                }
                let label = match br.parent {
                    None => trf("{}: the text as read", &[&i]),
                    Some(_) => trf("{}: fork at {} → “{}”", &[&i, &br.at, &crate::components::tokens::plain(&br.pieces[br.at])]),
                };
                let lw = (a.w * 0.42).min(260.0);
                ui.label(Rect::new(a.x + indent + 4.0, y + 3.0, lw - indent, 18.0), &label, 12.0, Font::Regular, t.ink);
                let tail = util::visible(&br.pieces[br.at.max(br.prompt_len.min(br.pieces.len()))..].concat());
                ui.label(Rect::new(a.x + lw + 8.0, y + 3.0, a.w - lw - 70.0, 18.0), &tail, 12.0, Font::Mono, t.ink2);
                ui.label_right(Rect::new(a.right() - 62.0, y + 3.0, 58.0, 18.0), &format!("{:.2}", br.mean_surprisal()), 11.5, Font::Mono, t.muted);
                if ui.clicked(row) {
                    if ui.input.shift || ui.input.command { compare = Some(i) } else { select = Some(i) }
                }
            }
            branches.len() as f32 * 26.0 + 4.0
        });
        if let Some(i) = select {
            if i != self.current {
                self.compare = Some(self.current);
                self.current = i;
                self.position = None;
            }
        }
        if let Some(i) = compare {
            self.compare = Some(i);
        }
        // Side by side: the shown branch and the compared one.
        if let Some(c) = self.compare.filter(|&c| c < self.branches.len() && c != cur) {
            let other = &self.branches[c];
            let cols = compare_r.columns(2, 12.0);
            for (k, (br, idx)) in [(&b, cur), (other, c)].into_iter().enumerate() {
                let col = cols[k];
                ui.card(col);
                let inner = col.inset(10.0);
                ui.label(Rect::new(inner.x, inner.y, inner.w, 18.0), &trf("Branch {} ({} bits / token)", &[&idx, &format!("{:.2}", br.mean_surprisal())]), 12.0, Font::Bold, t.ink);
                let from = if br.parent.is_some() { br.at } else { br.prompt_len };
                let common = from.min(other.at.min(b.at)).min(br.ids.len());
                let txt = format!("…{}", br.text_from(&e, common.max(1) - 1));
                ui.paragraph(Rect::new(inner.x, inner.y + 22.0, inner.w, inner.h - 22.0), &txt, 12.5, Font::Regular, t.ink2);
            }
        }
        // The chosen position's distribution.
        let Some(p) = self.position.filter(|&p| p < b.rows.len()) else {
            ui.paragraph(side, &tr("Click a token to see the model's choices there."), 13.0, Font::Regular, t.muted);
            return;
        };
        let row = &b.rows[p];
        let before = if p > 0 { Some(&b.rows[p - 1]) } else { None };
        ui.label(Rect::new(side.x, side.y, side.w, 20.0), &trf("Position {}: “{}”", &[&p, &crate::components::tokens::plain(&b.pieces[p])]), 14.0, Font::Bold, t.ink);
        let mut y = side.y + 26.0;
        if let (Some(pp), Some(s), Some(h)) = (row.p, row.surprisal, row.entropy) {
            let items = vec![(tr("Probability"), format!("{:.2}%", pp * 100.0)), (tr("Surprisal"), format!("{s:.2} bits")), (tr("Entropy before"), format!("{h:.2} bits")), (tr("Rank"), format!("{}", row.rank.unwrap_or(0) + 1))];
            y += crate::components::pairs(ui, Rect::new(side.x, y, side.w, 90.0), &items) + 8.0;
        }
        let Some(before) = before else {
            ui.paragraph(Rect::new(side.x, y, side.w, 40.0), &tr("Nothing comes before the first token, so there is nothing to fork from."), 12.5, Font::Regular, t.muted);
            return;
        };
        ui.label(Rect::new(side.x, y, side.w, 18.0), &tr("What the model expected here (click to fork):"), 12.0, Font::Bold, t.ink2);
        y += 22.0;
        let mut fork = None;
        for &(tok, q) in &before.next {
            let rr = Rect::new(side.x, y, side.w, 24.0);
            let wbar = (side.w - 120.0).max(20.0) * q;
            let is_here = b.ids.get(p) == Some(&tok);
            ui.canvas.fill_round_rect(Rect::new(side.x + 110.0, y + 4.0, wbar.max(2.0), 16.0), 3.0, if is_here { t.series } else { t.series.with_alpha(0.45) });
            let piece = util::visible(&e.tokenizer.decode(&[tok], false));
            ui.label(Rect::new(side.x, y + 3.0, 106.0, 18.0), &piece, 12.5, Font::Mono, t.ink);
            ui.label(Rect::new(side.x + 114.0 + wbar, y + 3.0, 70.0, 18.0), &format!("{:.1}%", q * 100.0), 11.5, Font::Regular, t.muted);
            if !is_here && ui.clicked(rr) {
                fork = Some(tok);
            }
            y += 26.0;
        }
        if self.job.is_some() {
            ui.spinner(side.x + 8.0, y + 12.0, 6.0);
            ui.label(Rect::new(side.x + 20.0, y + 2.0, side.w - 20.0, 20.0), &tr("Writing the fork"), 12.0, Font::Regular, t.muted);
        } else if let Some(tok) = fork {
            self.fork_at(e.clone(), p, tok);
        }
    }
}
