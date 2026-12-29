//! Encode: running encoder-only models (BERT family) with task tabs chosen from the model's head —
//! Fill mask, Classify, Tag, Answer, Embed & compare — and a Live stage of their own. An encoder
//! is bidirectional: every token is read at once and every layer refines all of them in parallel,
//! so the stage reveals whole layers at a time (not token by token), draws attention arcs in both
//! directions, follows the focus token's guess sharpening through the layers, and for embedders
//! lays the sentence vectors out on a 2-D map with similarity lines.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::encoder::{cosine, softmax, Encoder, Pass, Task};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::media::{c, loading, stage, white, BLUE, GOLD, INK, MUTED, ORANGE, TEAL};
use super::View;
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::{Ctx, ModelKind};

const TABS: [&str; 6] = [mark("Fill mask"), mark("Classify"), mark("Tag"), mark("Answer"), mark("Embed & compare"), mark("Rerank")];

/// The Rerank tab: a query and candidates, one per line, sorted by how well each answers it.
pub const RERANK: usize = 5;

fn tab_task(i: usize) -> Task {
    [Task::FillMask, Task::Classify, Task::Tag, Task::Answer, Task::Embed, Task::Classify][i.min(5)]
}

/// One candidate's relevance: a cross-encoder reads query and passage together (one output: its
/// logit; several: the probability of the last, "relevant", label); an embedder compares vectors.
fn relevance(enc: &Encoder, query: &str, candidate: &str, query_vec: Option<&[f32]>) -> Result<f32, String> {
    let e = |x: modeldive_core::Error| x.to_string();
    if let Some(q) = query_vec {
        return Ok(cosine(q, &enc.embed(candidate).map_err(e)?));
    }
    let pass = enc.forward(query, Some(candidate), false).map_err(e)?;
    let out = enc.head_output(&pass).map_err(e)?;
    Ok(match out.len() {
        1 => out[0],
        _ => softmax(&out).last().copied().unwrap_or(0.0),
    })
}

/// Rerank: scores for every candidate line, best first. Rows hold (candidate, bar 0..1, score).
fn rerank(enc: &Encoder, query: &str, lines: &str, o: &mut Outcome) -> Result<(), String> {
    let candidates: Vec<&str> = lines.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if candidates.is_empty() {
        return Err(tr("Write the candidates, one per line"));
    }
    let query_vec = if enc.task == Task::Classify { None } else { Some(enc.embed(query).map_err(|e| e.to_string())?) };
    let mut scored = Vec::new();
    for c in &candidates {
        scored.push((c.to_string(), relevance(enc, query, c, query_vec.as_deref())?));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let logits = query_vec.is_none() && enc.labels.len() <= 1;
    // A logit has no fixed range: the bars run from the lowest score to the highest.
    let (lo, hi) = scored.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |m, s| (m.0.min(s.1), m.1.max(s.1)));
    for (c, v) in scored {
        let bar = if logits { if hi > lo { (v - lo) / (hi - lo) } else { 1.0 } } else { v.clamp(0.0, 1.0) };
        o.rows.push((c, bar, format!("{v:.3}")));
    }
    o.sentences = candidates.iter().map(|c| c.to_string()).collect();
    Ok(())
}

/// What one run produced, ready to draw.
#[derive(Default, Clone)]
pub struct Outcome {
    pub tab: usize,
    pub pieces: Vec<String>,
    /// Per layer: tokens × tokens, averaged over heads.
    pub attention: Vec<Vec<f32>>,
    /// Per layer (embeddings first) and token: how much the layer changed it (1 − cosine).
    pub change: Vec<Vec<f32>>,
    /// The token the stage follows (the mask, or the first token).
    pub focus: usize,
    /// Per layer (embeddings first): the masked-word head's top guess for the focus token.
    pub lens: Vec<(String, f32)>,
    /// Per layer: cosine of the pooled vector so far with the final one.
    pub pooled: Vec<f32>,
    /// Result rows: (text, value 0..1, note).
    pub rows: Vec<(String, f32, String)>,
    /// Embed & compare: sentences and their pairwise cosines.
    pub sentences: Vec<String>,
    pub sims: Vec<f32>,
    pub seconds: f64,
}

fn mean_heads(a: &[f32], n: usize) -> Vec<f32> {
    let per = n * n;
    if per == 0 || a.len() < per {
        return Vec::new();
    }
    let heads = a.len() / per;
    let mut out = vec![0f32; per];
    for h in 0..heads {
        for (o, v) in out.iter_mut().zip(&a[h * per..(h + 1) * per]) {
            *o += v / heads as f32;
        }
    }
    out
}

/// Run one tab's task on the text (and the second field: context, or sentences to compare).
pub fn compute(enc: &Encoder, tab: usize, text: &str, other: &str) -> Result<Outcome, String> {
    let task = tab_task(tab);
    let e = |x: modeldive_core::Error| x.to_string();
    // Rerank's stage shows the query read together with the best candidate.
    let first_line = other.lines().map(str::trim).find(|l| !l.is_empty());
    let pair = if tab == RERANK && enc.task == Task::Classify { first_line } else { (task == Task::Answer && !other.trim().is_empty()).then_some(other) };
    let pass: Pass = enc.forward(text, pair, true).map_err(e)?;
    let n = pass.encoding.ids.len();
    let d = enc.hidden;
    let mut o = Outcome { tab, seconds: pass.seconds, ..Default::default() };
    o.pieces = pass.encoding.ids.iter().map(|&i| enc.tokenizer.display(i)).collect();
    o.attention = pass.attention.iter().map(|a| mean_heads(a, n)).collect();
    o.focus = pass.encoding.ids.iter().position(|&i| Some(i) == enc.tokenizer.mask).unwrap_or(0);
    let mut prev: Option<&Vec<f32>> = None;
    for s in &pass.states {
        o.change.push((0..n).map(|t| prev.map_or(1.0, |p| 1.0 - cosine(&p[t * d..(t + 1) * d], &s[t * d..(t + 1) * d]))).collect());
        prev = Some(s);
        if enc.has_lens() {
            if let Some(l) = enc.vocab_logits(&s[o.focus * d..(o.focus + 1) * d], 1) {
                let g = enc.top(&l, 1);
                o.lens.push(g.first().map(|g| (g.text.clone(), g.p)).unwrap_or_default());
            }
        }
    }
    if let Some(last) = pass.states.last() {
        let fin = enc.pool(last, n);
        o.pooled = pass.states.iter().map(|s| cosine(&enc.pool(s, n), &fin)).collect();
    }
    if tab == RERANK {
        rerank(enc, text, other, &mut o)?;
        return Ok(o);
    }
    match task {
        Task::FillMask => {
            if enc.tokenizer.mask.is_none() || !pass.encoding.ids.iter().any(|&i| Some(i) == enc.tokenizer.mask) {
                return Err(trf("Put {} where a word should be guessed", &[&enc.tokenizer.mask_text().unwrap_or("[MASK]")]));
            }
            for (pos, guesses) in enc.fill_mask(&pass, 8) {
                for g in guesses {
                    o.rows.push((g.text.trim().to_string(), g.p, trf("position {}", &[&pos])));
                }
            }
        }
        Task::Classify | Task::Tag | Task::Answer if enc.task != task => return Err(tr("This model has no head for this task")),
        Task::Classify => {
            let p = softmax(&enc.head_output(&pass).map_err(e)?);
            let mut rows: Vec<(String, f32, String)> = p.iter().enumerate().map(|(i, &v)| (enc.label(i), v, String::new())).collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            o.rows = rows;
        }
        Task::Tag => {
            let out = enc.head_output(&pass).map_err(e)?;
            o.rows = enc.spans(&pass, &out).into_iter().map(|s| (s.text, s.score, s.label)).collect();
        }
        Task::Answer => {
            let out = enc.head_output(&pass).map_err(e)?;
            if let Some((s, _, score, text)) = enc.answer(&pass, &out) {
                o.focus = s;
                o.rows.push((text, score, String::new()));
            }
        }
        Task::Embed => {
            o.sentences = std::iter::once(text.to_string()).chain(other.split('|').map(|s| s.trim().to_string()).filter(|s| !s.is_empty())).collect();
            let vecs: Vec<Vec<f32>> = o.sentences.iter().map(|s| enc.embed(s).map_err(e)).collect::<Result<_, _>>()?;
            let k = vecs.len();
            o.sims = (0..k * k).map(|i| cosine(&vecs[i / k], &vecs[i % k])).collect();
            for (i, s) in o.sentences.iter().enumerate().skip(1) {
                o.rows.push((s.clone(), o.sims[i], String::new()));
            }
        }
    }
    Ok(o)
}

#[derive(Default)]
pub struct Encode {
    input: String,
    other: String,
    tab: Option<usize>,
    job: Option<Job<Outcome>>,
    out: Option<Outcome>,
    shown_at: Option<std::time::Instant>,
    sync: crate::workspace::PromptSync,
    run_next: bool,
}

/// The tabs this model has a head for (Embed & compare always; Fill mask when it has an MLM head).
fn tabs_for(enc: &Encoder) -> Vec<usize> {
    let mut t = Vec::new();
    if enc.has_lens() {
        t.push(0);
    }
    match enc.task {
        Task::Classify => t.push(1),
        Task::Tag => t.push(2),
        Task::Answer => t.push(3),
        _ => {}
    }
    t.push(4);
    // Cross-encoders (one output, or a reranker name) rerank first; embedders rerank by cosine.
    let cross = enc.task == Task::Classify && (enc.labels.len() <= 1 || enc.folder.to_string_lossy().to_lowercase().contains("rerank"));
    if cross {
        t.insert(0, RERANK);
    } else if matches!(enc.task, Task::Embed | Task::Classify) {
        t.push(RERANK);
    }
    t
}

fn example(enc: &Encoder, tab: usize) -> (String, String) {
    let mask = enc.tokenizer.mask_text().unwrap_or("[MASK]").to_string();
    if tab == RERANK {
        return ("How many people live in Berlin?".into(), "Berlin has a population of about 3.7 million people.\nBerlin is known for its museums and nightlife.\nThe capital of France is Paris.\nAround 3.7 million residents make Berlin Germany's largest city.".into());
    }
    match tab_task(tab) {
        Task::FillMask => (format!("Paris is the {mask} of France."), String::new()),
        Task::Answer => ("Where is the station?".into(), "The station is near the river, two streets from the old bridge.".into()),
        Task::Tag => ("John Smith works at Google in London.".into(), String::new()),
        Task::Classify => ("I love this movie, it is great.".into(), String::new()),
        Task::Embed => ("A man is playing a guitar.".into(), "A person plays an instrument. | The stock market fell sharply today. | Someone is strumming music.".into()),
    }
}

impl Encode {
    fn start(&mut self, enc: Arc<Encoder>, tab: usize) {
        let (text, other) = (self.input.clone(), self.other.clone());
        self.job = Some(Job::spawn_model(move |p| {
            p.set(0.3, tr("Reading the text"));
            compute(&enc, tab, &text, &other)
        }).named(&tr("Encode")));
        self.shown_at = None;
    }

    /// How far the stage has revealed (0 → embeddings, 1 → every layer).
    fn reveal(&self) -> f32 {
        if let Some(t) = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok()) {
            return (t / 2.0).clamp(0.0, 1.0);
        }
        self.shown_at.map_or(1.0, |s| (s.elapsed().as_secs_f32() / 2.0).min(1.0))
    }
}

impl View for Encode {
    fn name(&self) -> &'static str {
        mark("Encode")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Fill in masked words, classify, tag, answer or compare sentences, and watch all tokens refine together layer by layer")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::Encoder
    }
    fn busy(&self) -> bool {
        self.job.is_some()
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        *self = Encode::default();
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("run", mark("Encode"), "Run the open encoder model (BERT-style: embeddings, fill-mask, classification, tagging, answers) on a text; the result's context lists what it found.").str("prompt", "The text.").str("other", "A second text for pair tasks (similarity, cross-encoders, a question's context).").long(),
            A::new("tab", mark("Choose a task tab"), "Show one of the Encode tabs.").str("tab", "Tab name or its start: Embed, Similar, Fill mask, Classify, Tag, Rerank.").req(),
            A::new("rerank", mark("Rerank candidates for a query"), "Score candidate passages against a query and order them (rerankers and embedders).").str("query", "The query.").req().list("candidates", "The passages to rank.").req().long(),
        ]
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let Some(o) = &self.out else { return "Encode view: nothing run yet.".into() };
        let rows: Vec<String> = o.rows.iter().take(6).map(|(t, v, n)| format!("{t} {:.0}% {n}", v * 100.0)).collect();
        let lens: Vec<String> = o.lens.iter().map(|(t, p)| format!("{t} {:.0}%", p * 100.0)).collect();
        format!("Encode view, tab {}. Input \"{}\" ({} tokens). Results: {}. Focus token {} guess by layer: {}.", TABS[o.tab], self.input, o.pieces.len(), rows.join("; "), o.pieces.get(o.focus).cloned().unwrap_or_default(), lens.join(" → "))
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let Some(o) = &self.out else { return Json::Null };
        let n = o.sentences.len();
        let nums = |v: &[f32]| Json::Array(v.iter().map(|x| Json::from(f64::from(*x))).collect());
        obj! {
            "task" => TABS[o.tab], "input" => self.input.clone(), "seconds" => o.seconds, "pieces" => Json::Array(o.pieces.iter().map(|p| Json::from(p.clone())).collect()),
            "results" => Json::Array(o.rows.iter().map(|(t, v, note)| obj! { "text" => t.clone(), "value" => f64::from(*v), "note" => note.clone() }).collect()),
            "guess_by_layer" => Json::Array(o.lens.iter().enumerate().map(|(l, (t, p))| obj! { "layer" => l, "guess" => t.clone(), "chance" => f64::from(*p) }).collect()),
            "likeness_to_the_final_vector" => nums(&o.pooled),
            "sentences" => Json::Array(o.sentences.iter().map(|s| Json::from(s.clone())).collect()),
            "likeness" => Json::Array(if n > 0 { o.sims.chunks(n).map(nums).collect() } else { Vec::new() })
        }
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "run" => {
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    self.input = p.to_string();
                }
                if let Some(p) = args.get("other").and_then(Json::as_str) {
                    self.other = p.to_string();
                }
                self.run_next = true;
                Some("running".into())
            }
            "rerank" => {
                // {"query": "...", "candidates": ["...", ...] or "one\nper\nline"}
                self.tab = Some(RERANK);
                if let Some(q) = args.get("query").or(args.get("prompt")).and_then(Json::as_str) {
                    self.input = q.to_string();
                }
                match args.get("candidates") {
                    Some(Json::Array(list)) => self.other = list.iter().filter_map(Json::as_str).collect::<Vec<_>>().join("\n"),
                    Some(Json::Str(s)) => self.other = s.clone(),
                    _ => {}
                }
                self.out = None;
                self.run_next = true;
                Some(format!("reranking {} candidates", self.other.lines().filter(|l| !l.trim().is_empty()).count()))
            }
            "tab" => {
                let want = args.get("tab").and_then(Json::as_str).unwrap_or("").to_lowercase();
                let i = TABS.iter().position(|t| t.to_lowercase().starts_with(&want.chars().take(4).collect::<String>()))?;
                self.tab = Some(i);
                Some(format!("tab {}", TABS[i]))
            }
            _ => None,
        }
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(p) = &target.prompt {
            self.input = p.clone();
        }
        self.run_next |= target.run;
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if let Some(j) = self.job.as_mut() {
            if let Some(res) = j.done() {
                match res {
                    Ok(o) => {
                        self.out = Some(o.clone());
                        self.shown_at = Some(std::time::Instant::now());
                    }
                    Err(e) => ctx.notice = Some((e.clone(), 0.0)),
                }
                self.job = None;
            } else {
                ui.state.animating = true;
            }
        }
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let runner = m.encoder();
        let Some(enc) = loading(ui, r, runner, &tr("Loading the encoder")) else { return };
        let tabs = tabs_for(&enc);
        if std::env::var("MODELDIVE_ENCODE_TAB").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|t| tabs.contains(&t)) && self.tab.is_none() {
            self.tab = std::env::var("MODELDIVE_ENCODE_TAB").ok().and_then(|v| v.parse().ok());
        }
        let tab = self.tab.filter(|t| tabs.contains(t)).unwrap_or(tabs[0]);
        if self.input.is_empty() && self.out.is_none() {
            (self.input, self.other) = example(&enc, tab);
        }
        // Task tabs, and the hand-off of this text to the Look-inside views.
        let (bar, rest) = r.take_top(34.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let ow = crate::components::open_in_width(ui);
        let (open_r, bar) = ui.trail(bar, ow);
        let (_, bar) = ui.trail(bar, 8.0);
        let target = |run: bool| {
            let t = crate::workspace::Target::new().prompt(&self.input);
            let t = match ctx.ws.layer {
                Some(l) => t.layer(l),
                None => t,
            };
            if run {
                t.run()
            } else {
                t
            }
        };
        let choices: Vec<crate::components::OpenIn> = vec![(mark("Attention"), target(true)), (mark("Heads"), target(false)), (mark("Logit lens"), target(true)), (mark("Tokenizer"), target(false)), (mark("Benchmark"), target(false))];
        crate::components::open_in_menu(ui, ctx, Rect::new(open_r.x, open_r.y + 3.0, open_r.w, 26.0), None, id("enc-open-in"), &choices);
        let names: Vec<&'static str> = tabs.iter().map(|&i| TABS[i]).collect();
        let chosen = tabs.iter().position(|&t| t == tab).unwrap_or(0);
        if let Some(k) = super::segmented(ui, bar.pad(0.0, 2.0, 0.0, 4.0), &names, chosen) {
            if tabs[k] != tab {
                self.tab = Some(tabs[k]);
                (self.input, self.other) = example(&enc, tabs[k]);
                self.out = None;
            }
        }
        let tab = self.tab.filter(|t| tabs.contains(t)).unwrap_or(tabs[0]);
        // Inputs.
        let (line, rest) = rest.take_top(38.0);
        let go_w = ui.button_width(&tr("Encode")).max(110.0);
        let (go, field) = line.take_right(go_w);
        self.sync.pull(&ctx.ws, &mut self.input);
        let mut entered = ui.text_field(id("enc-input"), field.pad(0.0, 3.0, 10.0, 3.0), &mut self.input, &tr("Text to read"));
        self.sync.push(&mut ctx.ws, &self.input);
        let mut rest = rest;
        // NomicBERT was trained with task prefixes: one click puts one in front of the text.
        let prefixes = enc.task_prefixes();
        if !prefixes.is_empty() {
            let (row, r2) = rest.take_top(24.0);
            rest = r2;
            ui.label(Rect::new(row.x, row.y + 4.0, 110.0, 16.0), &tr("task prefix:"), 9.5, modeldive_ui::Font::Mono, crate::glossary::c(crate::glossary::MUTED));
            let mut x = row.x + 110.0;
            for p in prefixes {
                let w = ui.button_width(p.trim());
                if ui.button(Rect::new(x, row.y, w, 22.0), p.trim(), modeldive_ui::ButtonKind::Normal) {
                    let body = prefixes.iter().find_map(|q| self.input.strip_prefix(q)).unwrap_or(&self.input).to_string();
                    self.input = format!("{p}{body}");
                    entered = true;
                }
                x += w + 6.0;
            }
        }
        if tab == RERANK {
            let (block, r2) = rest.take_top(124.0);
            entered |= ui.text_area(id("enc-candidates"), block.pad(0.0, 3.0, go_w + 10.0, 6.0), &mut self.other, &tr("Candidates, one per line"));
            rest = r2;
        } else if matches!(tab_task(tab), Task::Answer | Task::Embed) {
            let (line2, r2) = rest.take_top(38.0);
            let hint = if tab_task(tab) == Task::Answer { tr("Context to find the answer in") } else { tr("Sentences to compare, separated by |") };
            entered |= ui.text_field(id("enc-other"), line2.pad(0.0, 3.0, go_w + 10.0, 3.0), &mut self.other, &hint);
            rest = r2;
        }
        entered |= std::mem::take(&mut self.run_next);
        let auto = self.out.is_none() && self.job.is_none() && std::env::var_os("MODELDIVE_AUTOSTART").is_some();
        if (ui.button(go.pad(0.0, 3.0, 0.0, 3.0), &tr("Encode"), ButtonKind::Primary) || entered || auto) && self.job.is_none() {
            self.start(enc.clone(), tab);
        }
        let area = rest.pad(0.0, 8.0, 0.0, 0.0);
        let rtl = ui.state.rtl;
        ui.state.rtl = false;
        let (left, right) = area.take_left((area.w * 0.36).max(240.0).min(area.w));
        let reveal = self.reveal();
        if reveal < 1.0 {
            ui.state.animating = true;
        }
        match &self.out {
            None => {
                let msg = if self.job.is_some() { tr("● reading all tokens at once") } else { tr("ready") };
                stage(ui, area, &[(mark("Layers"), enc.layers().to_string()), (mark("Hidden size"), enc.hidden.to_string())], &msg, self.job.is_some());
            }
            Some(o) => {
                draw_results(ui, left.pad(0.0, 0.0, 8.0, 0.0), o);
                draw_live(ui, right, o, reveal);
            }
        }
        ui.state.rtl = rtl;
    }
}

fn draw_results(ui: &mut Ui, r: Rect, o: &Outcome) {
    let t = ui.theme.clone();
    ui.canvas.fill_round_rect(r, 10.0, t.surface);
    let title = match tab_task(o.tab) {
        _ if o.tab == RERANK => tr("Candidates, most relevant first"),
        Task::FillMask => tr("Guesses for the masked word"),
        Task::Classify => tr("Labels"),
        Task::Tag => tr("Tagged spans"),
        Task::Answer => tr("Answer"),
        Task::Embed => tr("Similarity to the first sentence"),
    };
    ui.label(Rect::new(r.x + 14.0, r.y + 10.0, r.w - 28.0, 20.0), &title, 13.0, Font::Medium, t.ink);
    let mut y = r.y + 40.0;
    if o.rows.is_empty() {
        ui.label(Rect::new(r.x + 14.0, y, r.w - 28.0, 20.0), &tr("Nothing found"), 12.0, Font::Regular, t.muted);
    }
    for (text, v, note) in o.rows.iter().take(((r.h - 50.0) / 34.0).max(1.0) as usize) {
        let w = r.w - 28.0;
        ui.label(Rect::new(r.x + 14.0, y, w * 0.7, 18.0), text, 12.5, Font::Regular, t.ink);
        let value = if o.tab == RERANK {
            String::new()
        } else if tab_task(o.tab) == Task::Embed {
            format!("{v:.3}")
        } else {
            format!("{:.1}%", v * 100.0)
        };
        ui.label_right(Rect::new(r.x + 14.0, y, w, 18.0), &format!("{note}  {value}"), 11.5, Font::Mono, t.muted);
        ui.canvas.fill_rect(Rect::new(r.x + 14.0, y + 20.0, w, 5.0), t.border);
        ui.canvas.fill_rect(Rect::new(r.x + 14.0, y + 20.0, w * v.clamp(0.0, 1.0), 5.0), t.series);
        y += 34.0;
    }
}

fn draw_live(ui: &mut Ui, r: Rect, o: &Outcome, reveal: f32) {
    let layers = o.change.len();
    let shown = ((reveal * layers as f32).ceil() as usize).clamp(1, layers.max(1));
    let items = [
        (mark("Layers"), format!("{}/{}", shown.saturating_sub(1), layers.saturating_sub(1))),
        (mark("Tokens"), o.pieces.len().to_string()),
        (mark("Took"), format!("{:.0} ms", o.seconds * 1000.0)),
    ];
    let status = if reveal < 1.0 { tr("● all tokens refine together") } else { tr("bidirectional · done") };
    let inner = stage(ui, r, &items, &status, reveal < 1.0);
    if tab_task(o.tab) == Task::Embed {
        draw_map(ui, inner, o);
        return;
    }
    let n = o.pieces.len().max(1);
    let (arcs, grid) = inner.take_top((inner.h * 0.34).clamp(60.0, 170.0));
    let label_w = 70.0;
    let col = ((grid.w - label_w - 90.0) / n as f32).max(4.0);
    let x_of = |t: usize| grid.x + label_w + col * (t as f32 + 0.5);
    // Attention arcs of the newest revealed layer, both ways around the focus token: what it reads
    // (teal, above) and who reads it (orange, below the baseline).
    if let Some(a) = o.attention.get(shown.saturating_sub(2).min(o.attention.len().saturating_sub(1))) {
        let base = arcs.bottom() - 18.0;
        let f = o.focus.min(n - 1);
        for k in 0..n {
            for (w, dir, color) in [(a.get(f * n + k).copied().unwrap_or(0.0), -1.0, TEAL), (a.get(k * n + f).copied().unwrap_or(0.0), 1.0, ORANGE)] {
                if k == f || w < 0.02 {
                    continue;
                }
                let (x0, x1) = (x_of(f), x_of(k));
                let h = ((x1 - x0).abs() * 0.35).min(arcs.h - 30.0) * dir * if dir > 0.0 { 0.35 } else { 1.0 };
                let mut px = x0;
                let mut py = base;
                for s in 1..=16 {
                    let u = s as f32 / 16.0;
                    let x = x0 + (x1 - x0) * u;
                    let y = base + h * 4.0 * u * (1.0 - u);
                    ui.canvas.line(px, py, x, y, 1.0 + w * 3.0, c(color).with_alpha((0.25 + w).min(1.0)));
                    px = x;
                    py = y;
                }
            }
        }
        for (t, p) in o.pieces.iter().enumerate() {
            let color = if t == f { c(GOLD) } else { c(INK) };
            ui.label_center(Rect::new(x_of(t) - col / 2.0, base - 8.0, col, 16.0), p, 10.0, Font::Mono, color);
        }
    }
    // Layers × tokens: each layer refines every token at once; brighter = changed more.
    let rows = layers.max(1);
    let rh = ((grid.h - 10.0) / rows as f32).clamp(6.0, 26.0);
    for (l, ch) in o.change.iter().enumerate().take(shown) {
        let y = grid.y + 6.0 + l as f32 * rh;
        let name = if l == 0 { tr("embed") } else { trf("layer {}", &[&l]) };
        ui.label(Rect::new(grid.x + 8.0, y, label_w - 8.0, rh), &name, 9.5, Font::Mono, c(MUTED));
        let peak = ch.iter().copied().fold(1e-6, f32::max);
        for (t, v) in ch.iter().enumerate() {
            let a = if l == 0 { 0.25 } else { 0.15 + 0.85 * (v / peak) };
            ui.canvas.fill_rect(Rect::new(x_of(t) - col / 2.0 + 1.0, y + 1.0, col - 2.0, rh - 2.0), c(BLUE).with_alpha(a));
        }
        // The focus token's guess at this depth (logit lens through the masked-word head), and
        // how close the pooled vector is to its final form.
        let gx = grid.x + label_w + col * n as f32 + 6.0;
        if let Some((g, p)) = o.lens.get(l) {
            ui.label(Rect::new(gx, y, 84.0, rh), &format!("{} {:.0}%", g.trim(), p * 100.0), 9.5, Font::Mono, c(GOLD).with_alpha(0.35 + 0.65 * p));
        } else if let Some(p) = o.pooled.get(l) {
            ui.canvas.fill_rect(Rect::new(gx, y + rh * 0.3, 80.0 * p.clamp(0.0, 1.0), rh * 0.4), c(TEAL));
        }
    }
}

/// Embed & compare: sentences on a 2-D map (the two main directions of their vectors' similarity),
/// with a line between every pair as strong as their cosine.
fn draw_map(ui: &mut Ui, r: Rect, o: &Outcome) {
    let k = o.sentences.len();
    if k == 0 {
        return;
    }
    // Classical multidimensional scaling of 1 − cosine, by power iteration (k is small).
    let dist: Vec<f32> = o.sims.iter().map(|s| (1.0 - s).max(0.0)).collect();
    let mut b = vec![0f32; k * k];
    let row_mean: Vec<f32> = (0..k).map(|i| (0..k).map(|j| dist[i * k + j].powi(2)).sum::<f32>() / k as f32).collect();
    let all_mean = row_mean.iter().sum::<f32>() / k as f32;
    for i in 0..k {
        for j in 0..k {
            b[i * k + j] = -0.5 * (dist[i * k + j].powi(2) - row_mean[i] - row_mean[j] + all_mean);
        }
    }
    let mut axes: Vec<Vec<f32>> = Vec::new();
    for a in 0..2 {
        let mut v: Vec<f32> = (0..k).map(|i| ((i * 7 + a * 3 + 1) % 5) as f32 + 0.5).collect();
        let mut lambda = 0.0;
        for _ in 0..60 {
            let mut w: Vec<f32> = (0..k).map(|i| (0..k).map(|j| b[i * k + j] * v[j]).sum()).collect();
            for u in &axes {
                let dot: f32 = w.iter().zip(u).map(|(x, y)| x * y).sum();
                w.iter_mut().zip(u).for_each(|(x, y)| *x -= dot * y);
            }
            let norm = w.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm < 1e-9 {
                break;
            }
            lambda = norm;
            v = w.iter().map(|x| x / norm).collect();
        }
        let scale = lambda.sqrt();
        axes.push(v.iter().map(|x| x * scale).collect());
    }
    // Centre each axis and stretch it to the stage, so close pairs stay readable.
    let axis = |a: usize| -> Vec<f32> {
        let v: Vec<f32> = (0..k).map(|i| axes.get(a).map_or(0.0, |x| x[i])).collect();
        let mean = v.iter().sum::<f32>() / k as f32;
        let span = v.iter().fold(1e-6f32, |m, x| m.max((x - mean).abs()));
        // Half position, half rank: near points stay in order but no longer sit on each other.
        let mut idx: Vec<usize> = (0..k).collect();
        idx.sort_by(|a, b| v[*a].total_cmp(&v[*b]));
        let mut rank = vec![0f32; k];
        for (r, &i) in idx.iter().enumerate() {
            rank[i] = if k > 1 { r as f32 / (k - 1) as f32 * 2.0 - 1.0 } else { 0.0 };
        }
        v.iter().zip(&rank).map(|(x, r)| 0.5 * (x - mean) / span + 0.5 * r).collect()
    };
    let (ax, ay) = (axis(0), axis(1));
    let pts: Vec<(f32, f32)> = (0..k).map(|i| (ax[i], ay[i])).collect();
    let span = 1.0f32;
    let area = r.pad(40.0, 30.0, 40.0, 30.0);
    let place = |p: (f32, f32)| (area.x + area.w * (0.5 + 0.45 * p.0 / span), area.y + area.h * (0.5 + 0.45 * p.1 / span));
    // Similarity lines, with the number a third of the way along and lifted off the line; short
    // lines (close points) skip the number, the table on the left has it.
    for i in 0..k {
        for j in i + 1..k {
            let s = o.sims[i * k + j];
            let (a, b2) = (place(pts[i]), place(pts[j]));
            ui.canvas.line(a.0, a.1, b2.0, b2.1, 1.0 + 3.0 * s.max(0.0), c(TEAL).with_alpha(0.15 + 0.8 * s.max(0.0)));
            let (dx, dy) = (b2.0 - a.0, b2.1 - a.1);
            let len = (dx * dx + dy * dy).sqrt();
            if len > 90.0 {
                let (mx, my) = (a.0 + dx * (0.3 + 0.1 * (j % 3) as f32), a.1 + dy * (0.3 + 0.1 * (j % 3) as f32));
                let (nx, ny) = (-dy / len * 12.0, dx / len * 12.0);
                ui.label_center(Rect::new(mx + nx - 26.0, my + ny - 8.0, 52.0, 16.0), &format!("{s:.2}"), 10.0, Font::Mono, c(MUTED));
            }
        }
    }
    // Labels: placed top to bottom, each pushed down until it clears the ones already placed,
    // with a leader line back to its point when it moved.
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|a, b| place(pts[*a]).1.total_cmp(&place(pts[*b]).1));
    let mut placed: Vec<Rect> = Vec::new();
    for &i in &order {
        let (x, y) = place(pts[i]);
        let text: String = o.sentences[i].chars().take(40).collect();
        let w = ui.text_width(&text, 11.0, Font::Regular) + 6.0;
        let lx = if x + 12.0 + w > r.right() - 8.0 { x - 12.0 - w } else { x + 12.0 };
        let mut box_ = Rect::new(lx, y - 8.0, w, 17.0);
        while placed.iter().any(|p| p.x < box_.right() && box_.x < p.right() && p.y < box_.bottom() && box_.y < p.bottom()) {
            box_.y += 18.0;
        }
        if (box_.y - (y - 8.0)).abs() > 1.0 {
            let ax = if lx > x { box_.x } else { box_.right() };
            ui.canvas.line(x, y, ax, box_.y + 8.0, 1.0, white(0.35));
        }
        ui.label(box_, &text, 11.0, Font::Regular, c(INK));
        placed.push(box_);
    }
    for i in 0..k {
        let (x, y) = place(pts[i]);
        ui.canvas.fill_circle(x, y, if i == 0 { 7.0 } else { 5.0 }, if i == 0 { c(GOLD) } else { c(ORANGE) });
    }
}
