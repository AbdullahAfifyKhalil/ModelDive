//! Circuits: which components write the answer and from which tokens (the contribution graph,
//! with activation patching across positions), why one token rather than another (attribution
//! to the input by occlusion, gradient × input and integrated gradients), what each head and MLP
//! writes into the vocabulary (component lens), and the tuned lens against the plain one.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::interp::{self, Graph, Part, TunedLens};
use modeldive_engine::model::{softmax_vec, Controls};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Color, Font, Ui};

use super::interp_tokens::pieces;
use super::{empty, error, header, need_engine, working, View};
use crate::components::{layer_slider, open_in_menu, open_in_width, pill_width, prompt_box, segmented_fit, small_pill, OpenIn};
use crate::components::stagecraft;
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::workspace::{PromptSync, Target};
use crate::{Ctx, Engine};

/// The tuned-lens trainer's progress messages (from the engine), listed so they are translated.
#[allow(dead_code)]
const ENGINE_STEPS: [&str; 3] = [mark("Reading the corpus"), mark("Fitting the translators"), mark("Done")];

const TABS: [&str; 4] = [mark("Graph"), mark("Why A, not B"), mark("Component lens"), mark("Tuned lens")];

pub struct GraphRes {
    pub tokens: Vec<String>,
    pub graph: Graph,
    pub answer: String,
    /// The corrupted prompt's tokens when patching ran.
    pub corrupt: Vec<String>,
}

pub struct AttribRes {
    pub tokens: Vec<String>,
    pub a: String,
    pub b: String,
    pub r: interp::Attribution,
}

pub struct CompRes {
    pub layer: usize,
    pub token: String,
    pub rows: Vec<(String, Vec<(String, f32)>)>,
}

pub struct LensRes {
    /// Per state: plain top-1 (text, p), tuned top-1, KL plain, KL tuned (at the last position).
    pub rows: Vec<((String, f32), Option<(String, f32)>, f32, Option<f32>)>,
    pub note: String,
}

pub struct Circuits {
    tab: usize,
    text: String,
    sync: PromptSync,
    corrupt: String,
    a: String,
    b: String,
    graph: Option<Job<Arc<GraphRes>>>,
    attrib: Option<Job<Arc<AttribRes>>>,
    comp: Option<Job<Arc<CompRes>>>,
    lens: Option<Job<Arc<LensRes>>>,
    train: Option<Job<String>>,
    tuned: Option<Arc<TunedLens>>,
    tuned_path: Option<String>,
    run: bool,
    loading_path: bool,
    advanced: bool,
    edge_prune: f32,
    part_filter: usize,
    attrib_method: usize,
}

impl Default for Circuits {
    fn default() -> Self {
        Circuits {
            tab: 0,
            text: "When Mary and John went to the store, John gave a drink to".into(),
            sync: PromptSync::default(),
            corrupt: String::new(),
            a: String::new(),
            b: String::new(),
            graph: None,
            attrib: None,
            comp: None,
            lens: None,
            train: None,
            tuned: None,
            tuned_path: None,
            run: true,
            loading_path: false,
            advanced: false,
            edge_prune: 0.0,
            part_filter: 0,
            attrib_method: 0,
        }
    }
}

/// The first token of a word as the model would write it after text (a leading space unless the word has one).
pub fn word_token(e: &Engine, w: &str) -> Option<u32> {
    let w = if w.starts_with(' ') || w.is_empty() { w.to_string() } else { format!(" {w}") };
    e.tokenizer.encode(&w).first().copied()
}

fn piece(e: &Engine, id: u32) -> String {
    util::visible(&e.tokenizer.decode(&[id], false))
}

/// Where a tuned lens for the open model is kept.
pub fn lens_path(ctx: &Ctx) -> std::path::PathBuf {
    let name = ctx.model.as_ref().and_then(|m| m.path.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    crate::settings::dir().join("interp").join("lens").join(format!("{}.safetensors", name.replace(['/', '\\', ' '], "_")))
}

impl Circuits {
    fn start(&mut self, ctx: &Ctx, e: Arc<Engine>) {
        let text = self.text.clone();
        match self.tab {
            0 => {
                let corrupt = self.corrupt.clone();
                self.graph = Some(
                    Job::spawn_model(move |p| {
                        let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                        if ids.is_empty() {
                            return Err(tr("The prompt produced no tokens."));
                        }
                        let mut g = interp::contribution_graph(&e.model, &ids, &Controls::default(), None, 12).map_err(|x| x.to_string())?;
                        let mut corrupt_tokens = Vec::new();
                        let cids = e.tokenizer.with_start(e.tokenizer.encode(&corrupt));
                        if !corrupt.trim().is_empty() {
                            if cids.len() != ids.len() {
                                return Err(trf("The corrupted prompt must have as many tokens as the prompt ({} vs {}).", &[&cids.len(), &ids.len()]));
                            }
                            // The wrong answer: what the corrupted prompt predicts.
                            let probe = modeldive_engine::inspect::probe(&e.model, &cids, &Controls::default(), Default::default()).map_err(|x| x.to_string())?;
                            let v = e.model.vocab;
                            let last = &probe.logits[(cids.len() - 1) * v..];
                            let mut wrong = modeldive_engine::inspect::argmax(last);
                            if wrong == g.token {
                                wrong = modeldive_engine::inspect::top_k(&softmax_vec(last), 2).get(1).map_or(wrong, |x| x.0);
                            }
                            g.patching = modeldive_engine::inspect::patching_map(&e.model, &ids, &cids, g.token, wrong, &|f| p.set(f as f32, tr("Patching every layer and position"))).map_err(|x| x.to_string())?;
                            corrupt_tokens = pieces(&e, &cids);
                        }
                        Ok(Arc::new(GraphRes { tokens: pieces(&e, &ids), answer: piece(&e, g.token), graph: g, corrupt: corrupt_tokens }))
                    })
                    .named(&tr("Contribution graph")),
                );
            }
            1 => {
                let (a, b) = (self.a.clone(), self.b.clone());
                self.attrib = Some(
                    Job::spawn_model(move |p| {
                        let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                        if ids.is_empty() {
                            return Err(tr("The prompt produced no tokens."));
                        }
                        let probe = modeldive_engine::inspect::probe(&e.model, &ids, &Controls::default(), Default::default()).map_err(|x| x.to_string())?;
                        let v = e.model.vocab;
                        let top = modeldive_engine::inspect::top_k(&softmax_vec(&probe.logits[(ids.len() - 1) * v..]), 2);
                        if top.is_empty() {
                            return Err(tr("No candidate tokens were produced."));
                        }
                        let ta = if a.trim().is_empty() { top[0].0 } else { word_token(&e, &a).ok_or_else(|| tr("Type the token A."))? };
                        let tb = if b.trim().is_empty() { top.iter().map(|x| x.0).find(|&x| x != ta).unwrap_or(top[0].0) } else { word_token(&e, &b).ok_or_else(|| tr("Type the token B."))? };
                        let r = interp::contrastive(&e.model, &ids, &Controls::default(), ta, tb, 8, 0.1, &|f| p.set(f as f32, tr("Running the model with each token changed"))).map_err(|x| x.to_string())?;
                        Ok(Arc::new(AttribRes { tokens: pieces(&e, &ids), a: piece(&e, ta), b: piece(&e, tb), r }))
                    })
                    .named(&tr("Why A, not B")),
                );
            }
            2 => {
                let layer = ctx.ws.layer.unwrap_or(e.model.layers() / 2).min(e.model.layers().saturating_sub(1));
                self.comp = Some(
                    Job::spawn_model(move |_| {
                        let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                        if ids.is_empty() {
                            return Err(tr("The prompt produced no tokens."));
                        }
                        let (trace, _) = interp::full_trace(&e.model, &ids, &Controls::default()).map_err(|x| x.to_string())?;
                        let n = ids.len();
                        let rows = interp::component_lens(&e.model, &trace, layer, n - 1, 6).into_iter().map(|(p, top)| (p.label(), top.into_iter().map(|(id, q)| (piece(&e, id), q)).collect())).collect();
                        Ok(Arc::new(CompRes { layer, token: piece(&e, ids[n - 1]), rows }))
                    })
                    .named(&tr("Component lens")),
                );
            }
            _ => {
                if self.tuned.is_none() {
                    // A lens trained earlier for this model is picked up.
                    let p = lens_path(ctx);
                    if p.is_file() {
                        if let Ok(l) = TunedLens::load(&p) {
                            self.tuned = Some(Arc::new(l));
                            self.tuned_path = Some(p.display().to_string());
                        }
                    }
                }
                let tuned = self.tuned.clone();
                self.lens = Some(
                    Job::spawn_model(move |_| {
                        let ids = e.tokenizer.with_start(e.tokenizer.encode(&text));
                        if ids.is_empty() {
                            return Err(tr("The prompt produced no tokens."));
                        }
                        let (plain_kl, tuned_kl) = interp::lens_kl(&e.model, &ids, tuned.as_deref()).map_err(|x| x.to_string())?;
                        let (trace, _) = interp::full_trace(&e.model, &ids, &Controls::default()).map_err(|x| x.to_string())?;
                        let (n, d) = (ids.len(), e.model.hidden);
                        let top1 = |l: &[f32]| { let p = softmax_vec(l); let b = modeldive_engine::inspect::argmax(&p); (piece(&e, b), p[b as usize]) };
                        let rows = trace
                            .states
                            .iter()
                            .enumerate()
                            .map(|(i, s)| {
                                let h = &s[(n - 1) * d..n * d];
                                let plain = top1(&e.model.logits(h, 1));
                                let t = tuned.as_ref().map(|l| top1(&l.logits(&e.model, i, h, 1)));
                                (plain, t, plain_kl[i], tuned_kl.get(i).copied())
                            })
                            .collect();
                        Ok(Arc::new(LensRes { rows, note: tuned.map(|l| l.note.clone()).unwrap_or_default() }))
                    })
                    .named(&tr("Tuned lens")),
                );
            }
        }
    }

    fn train_lens(&mut self, ctx: &Ctx, e: Arc<Engine>) {
        let (_, texts) = super::interp_features::corpus_texts(ctx);
        let out = lens_path(ctx);
        self.train = Some(
            Job::spawn_model(move |p| {
                let docs: Vec<Vec<u32>> = texts.iter().map(|(t, _)| e.tokenizer.with_start(e.tokenizer.encode(t))).collect();
                let lens = interp::train_tuned_lens(&e.model, &docs, 2048, 0.01, &|f, m| p.set(f as f32, tr(m))).map_err(|x| x.to_string())?;
                lens.save(&out).map_err(|x| x.to_string())?;
                Ok(out.display().to_string())
            })
            .named(&tr("Training a tuned lens")),
        );
    }

    fn job_running(&mut self) -> bool {
        match self.tab {
            0 => self.graph.as_mut().is_some_and(|j| j.running()),
            1 => self.attrib.as_mut().is_some_and(|j| j.running()),
            2 => self.comp.as_mut().is_some_and(|j| j.running()),
            _ => self.lens.as_mut().is_some_and(|j| j.running()),
        }
    }

    fn has_job(&self) -> bool {
        match self.tab {
            0 => self.graph.is_some(),
            1 => self.attrib.is_some(),
            2 => self.comp.is_some(),
            _ => self.lens.is_some(),
        }
    }
}

impl View for Circuits {
    fn name(&self) -> &'static str {
        mark("Circuits")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Which heads and MLPs write the answer, from which tokens; why one token rather than another; tuned lens")
    }
    fn reset(&mut self) {
        self.graph = None;
        self.attrib = None;
        self.comp = None;
        self.lens = None;
        self.train = None;
        self.tuned = None;
        self.tuned_path = None;
        self.run = true;
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        [self.graph.as_ref().map(|j| j.result.is_none()), self.attrib.as_ref().map(|j| j.result.is_none()), self.comp.as_ref().map(|j| j.result.is_none()), self.lens.as_ref().map(|j| j.result.is_none()), self.train.as_ref().map(|j| j.result.is_none())].contains(&Some(true))
    }
    fn wants_path(&self) -> bool {
        self.loading_path
    }
    fn cancel_path(&mut self) {
        self.loading_path = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.loading_path = false;
        if let Ok(l) = TunedLens::load(std::path::Path::new(path)) {
            self.tuned = Some(Arc::new(l));
            self.tuned_path = Some(path.to_string());
            self.lens = None;
        }
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &Target) {
        if let Some(p) = &target.prompt {
            self.text = p.clone();
            self.run = true;
        }
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Circuits, tab {}, prompt \"{}\". ", TABS[self.tab], self.text);
        if let Some(Some(Ok(g))) = self.graph.as_ref().map(|j| j.result.as_ref()) {
            let top: Vec<String> = g.graph.nodes.iter().take(6).map(|(p, v)| format!("{} {:+.2}", p.label(), v)).collect();
            s.push_str(&format!("Answer \"{}\" (logit {:.2}); strongest direct contributions: {}. ", g.answer, g.graph.logit, top.join(", ")));
        }
        if let Some(Some(Ok(a))) = self.attrib.as_ref().map(|j| j.result.as_ref()) {
            s.push_str(&format!("Why \"{}\" rather than \"{}\": logit difference {:.2}. ", a.a, a.b, a.r.metric));
        }
        s
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut out = obj! { "tab" => TABS[self.tab], "prompt" => self.text.clone() };
        if let Some(Some(Ok(g))) = self.graph.as_ref().map(|j| j.result.as_ref()) {
            out.insert("graph", obj! { "answer" => g.answer.clone(), "logit" => g.graph.logit, "sum" => g.graph.sum,
                "nodes" => Json::Array(g.graph.nodes.iter().map(|(p, v)| obj! { "part" => p.label(), "value" => *v }).collect()),
                "edges" => Json::Array(g.graph.edges.iter().map(|(a, b, w)| obj! { "token" => g.tokens.get(*a).cloned().unwrap_or_default(), "node" => *b as i64, "weight" => *w }).collect()) });
        }
        if let Some(Some(Ok(a))) = self.attrib.as_ref().map(|j| j.result.as_ref()) {
            out.insert("attribution", obj! { "a" => a.a.clone(), "b" => a.b.clone(), "metric" => a.r.metric, "tokens" => a.tokens.clone(), "occlusion" => a.r.occlusion.clone(), "grad_input" => a.r.grad_input.clone(), "integrated" => a.r.integrated.clone(), "forwards" => a.r.forwards as i64, "exact" => a.r.exact });
        }
        if let Some(Some(Ok(l))) = self.lens.as_ref().map(|j| j.result.as_ref()) {
            out.insert("lens", Json::Array(l.rows.iter().map(|(p, t, kp, kt)| obj! { "plain" => p.0.clone(), "tuned" => t.as_ref().map(|x| Json::from(x.0.clone())).unwrap_or(Json::Null), "kl_plain" => *kp, "kl_tuned" => kt.map(Json::from).unwrap_or(Json::Null) }).collect()));
        }
        out
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("graph", mark("Build the contribution graph"), "Split the next token's logit into what every head and MLP wrote (direct logit attribution, final norm scale frozen; the parts sum to the logit) and draw the strongest as a graph from input tokens; optionally patch the residual stream from a corrupted prompt of the same length at every layer and position.").str("prompt", "The text (default: the shown prompt).").long().str("corrupt", "A corrupted prompt with the same number of tokens (optional)."),
            A::new("attribute", mark("Attribute A versus B to the input tokens"), "Why the model prefers token A over token B after a prompt: attribution of logit(A) − logit(B) to each input token by occlusion (zeroing the embedding), gradient × input and integrated gradients (8 steps; back-propagated through the model, with finite differences of whole forward passes for layer kinds back-propagation does not cover yet).").str("prompt", "The text (default: the shown prompt).").long().str("a", "Token A as text (default: the model's top choice).").str("b", "Token B as text (default: its second choice)."),
            A::new("components", mark("Read what each head and MLP writes"), "The component lens: the tokens each attention head and the MLP of a layer push up at the last position, read through the final norm and the output head.").str("prompt", "The text (default: the shown prompt).").long().int("layer", "Layer, from 0 (default: the Workspace layer).").range(0.0, 4096.0),
            A::new("lens", mark("Compare the tuned lens with the plain logit lens"), "Per layer at the last position, the plain logit lens's top guess and the tuned lens's, and each one's KL divergence from the model's final distribution (lower is closer). Uses the tuned lens trained for this model, if any.").str("prompt", "The text (default: the shown prompt).").long(),
            A::new("train_lens", mark("Train a tuned lens on the corpus"), "Fit a tuned lens (one affine translator per layer, ridge regression of the final residual state on each layer's, up to 2048 tokens of the chosen dataset or the built-in sample text) and save it for this model."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(str::to_string);
        if let Some(p) = s("prompt") {
            self.text = p;
        }
        match action {
            "graph" => {
                self.tab = 0;
                if let Some(c) = s("corrupt") {
                    self.corrupt = c;
                }
                self.graph = None;
                self.run = true;
                Some(format!("contribution graph for \"{}\"", self.text))
            }
            "attribute" => {
                self.tab = 1;
                self.a = s("a").unwrap_or_default();
                self.b = s("b").unwrap_or_default();
                self.attrib = None;
                self.run = true;
                Some(format!("attributing on \"{}\"", self.text))
            }
            "components" => {
                self.tab = 2;
                if let Some(l) = args.get("layer").and_then(Json::as_i64) {
                    ctx.ws.layer = Some(l.max(0) as usize);
                }
                self.comp = None;
                self.run = true;
                Some("component lens".into())
            }
            "lens" => {
                self.tab = 3;
                self.lens = None;
                self.run = true;
                Some("tuned vs plain lens".into())
            }
            "train_lens" => {
                self.tab = 3;
                let e = ctx.model.as_mut()?.engine()?;
                self.train_lens(ctx, e);
                Some("training a tuned lens".into())
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = header(ui, r, &tr("Circuits"), &tr("Who writes the answer: every head and MLP's direct push on the next token, the input tokens it reads from, and how the prediction forms through the layers."));
        if super::probe::is_encoder(ctx) || super::probe::is_seq2seq(ctx) {
            return empty(ui, body, &tr("For language models"), &tr("Circuits need a decoder language model (attention, recurrent or hybrid)."));
        }
        let Some(e) = need_engine(ui, ctx, body) else { return };
        let (tabs_r, rest) = body.take_top(40.0);
        self.advanced = ctx.settings.is_advanced();
        let tabs_w = tabs_r.w.clamp(160.0, 620.0);
        if let Some(i) = segmented_fit(ui, ui.at(tabs_r, 0.0, tabs_w, tabs_r.y, 30.0), &TABS, self.tab) {
            if i != self.tab {
                self.tab = i;
                self.run = !self.has_job();
            }
        }
        let running = self.job_running();
        let (prompt_r, rest) = rest.take_top(42.0);
        let changed = prompt_box(ui, Rect::new(prompt_r.x, prompt_r.y, prompt_r.w, 34.0), ("circuits-text", &tr("Look")), &mut ctx.ws, &mut self.sync, &mut self.text, running);
        // Tab-specific inputs (secondary comparison / pruning / tuning controls revealed in Advanced).
        let mut rest = rest;
        let mut go = changed || self.run;
        match self.tab {
            0 => {
                if self.advanced {
                    let (row, r2) = rest.take_top(40.0);
                    rest = r2;
                    let lbl_w = 186.0f32.min(row.w * 0.32);
                    ui.label(ui.at(row, 0.0, lbl_w, row.y + 8.0, 20.0), &tr("Corrupted prompt (optional)"), 12.0, Font::Regular, t.ink2);
                    let f = ui.at(row, lbl_w + 6.0, (row.w - lbl_w - 106.0).max(60.0), row.y, 32.0);
                    ui.text_field(id("circuits-corrupt"), f, &mut self.corrupt, &tr("Same length, one fact changed: patching shows where it travels"));
                    if ui.button(ui.at(row, row.w - 92.0, 92.0, row.y, 32.0), &tr("Patch"), ButtonKind::Normal) {
                        go = true;
                    }
                    let (flt, r3) = rest.take_top(34.0);
                    rest = r3;
                    let mut fx = 0.0f32;
                    let pr_lbl = trf("Edge prune {}%", &[&format!("{:.0}", self.edge_prune * 100.0)]);
                    let pr_w = ui.text_width(&pr_lbl, 11.5, Font::Medium) + 8.0;
                    ui.label(ui.at(flt, fx, pr_w, flt.y + 5.0, 20.0), &pr_lbl, 11.5, Font::Medium, t.muted);
                    fx += pr_w + 4.0;
                    let sl_w = 110.0f32.min((flt.w - fx).max(40.0));
                    ui.slider(id("circuits-prune"), ui.at(flt, fx, sl_w, flt.y + 4.0, 22.0), &mut self.edge_prune, 0.0, 0.85);
                    fx += sl_w + 14.0;
                    for (k, lbl) in [(0usize, mark("All")), (1, mark("Heads")), (2, mark("MLPs"))] {
                        let s = tr(lbl);
                        let w = pill_width(ui, &s);
                        if fx + w > flt.w {
                            break;
                        }
                        if small_pill(ui, ui.at(flt, fx, w, flt.y + 2.0, 24.0), &s, self.part_filter == k, None) {
                            self.part_filter = k;
                        }
                        fx += w + 6.0;
                    }
                    let exp_l = tr("Copy JSON");
                    let ew = pill_width(ui, &exp_l);
                    if fx + ew + 6.0 <= flt.w && small_pill(ui, ui.at(flt, flt.w - ew, ew, flt.y + 2.0, 24.0), &exp_l, false, Some(&tr("Copy the circuit graph data as JSON"))) {
                        ui.state.clipboard_out = Some(self.data(ctx).to_pretty());
                        ctx.notify(modeldive_ui::NoticeKind::Success, tr("Circuit graph JSON copied."));
                    }
                }
            }
            1 => {
                if self.advanced {
                    let (row, r2) = rest.take_top(40.0);
                    rest = r2;
                    let w = (row.w - 120.0) / 2.0;
                    ui.text_field(id("circuits-a"), Rect::new(row.x, row.y, (w - 8.0).max(60.0), 32.0), &mut self.a, &tr("Token A (default: the top choice)"));
                    ui.text_field(id("circuits-b"), Rect::new(row.x + w, row.y, (w - 8.0).max(60.0), 32.0), &mut self.b, &tr("Token B (default: the second)"));
                    if ui.button(Rect::new(row.right() - 110.0, row.y, 110.0, 32.0), &tr("Attribute"), ButtonKind::Primary) {
                        go = true;
                    }
                    let (flt, r3) = rest.take_top(32.0);
                    rest = r3;
                    let mut fx = 0.0f32;
                    for (k, lbl) in [(0usize, mark("All methods")), (1, mark("Occlusion")), (2, mark("Grad × input")), (3, mark("Integrated"))] {
                        let s = tr(lbl);
                        let w = pill_width(ui, &s);
                        if fx + w > flt.w {
                            break;
                        }
                        if small_pill(ui, ui.at(flt, fx, w, flt.y + 2.0, 24.0), &s, self.attrib_method == k, None) {
                            self.attrib_method = k;
                        }
                        fx += w + 6.0;
                    }
                }
            }
            2 => {
                let (row, r2) = rest.take_top(40.0);
                rest = r2;
                let before = ctx.ws.layer;
                layer_slider(ui, Rect::new(row.x, row.y, row.w, 30.0), "circuits-layer", &mut ctx.ws, e.model.layers(), e.model.layers() / 2);
                if ctx.ws.layer != before && before.is_some() {
                    go = true;
                }
                if self.comp.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).is_some_and(|c| Some(c.layer) != ctx.ws.layer) && !running {
                    go = true;
                }
                if self.advanced {
                    let (flt, r3) = rest.take_top(32.0);
                    rest = r3;
                    let mut fx = 0.0f32;
                    for (k, lbl) in [(0usize, mark("All")), (1, mark("Heads")), (2, mark("MLPs"))] {
                        let s = tr(lbl);
                        let w = pill_width(ui, &s);
                        if fx + w > flt.w {
                            break;
                        }
                        if small_pill(ui, ui.at(flt, fx, w, flt.y + 2.0, 24.0), &s, self.part_filter == k, None) {
                            self.part_filter = k;
                        }
                        fx += w + 6.0;
                    }
                }
            }
            _ => {
                if self.advanced {
                    let (row, r2) = rest.take_top(40.0);
                    rest = r2;
                    let training = self.train.as_mut().is_some_and(|j| j.running());
                    let (label, k) = match self.train.as_mut().map(|j| (j.progress.get(), j.done().cloned())) {
                        Some((_, Some(Ok(path)))) => {
                            if self.tuned_path.as_deref() != Some(path.as_str()) {
                                if let Ok(l) = TunedLens::load(std::path::Path::new(&path)) {
                                    self.tuned = Some(Arc::new(l));
                                    self.tuned_path = Some(path.clone());
                                    go = true;
                                }
                            }
                            (trf("Tuned lens: {}", &[&path]), None)
                        }
                        Some((_, Some(Err(err)))) => (err, None),
                        Some(((f, m), None)) => (m, Some(f)),
                        None => (self.tuned_path.clone().map(|p| trf("Tuned lens: {}", &[&p])).unwrap_or_else(|| tr("No tuned lens yet: train one on the corpus (the chosen dataset, or the built-in sample text), or load one.")), None),
                    };
                    let bw = 150.0;
                    if ui.button_enabled(Rect::new(row.x, row.y, bw, 32.0), &tr("Train on corpus"), ButtonKind::Primary, !training) {
                        self.train_lens(ctx, e.clone());
                    }
                    if ui.button(Rect::new(row.x + bw + 8.0, row.y, 90.0, 32.0), &tr("Load…"), ButtonKind::Normal) {
                        self.loading_path = true;
                        modeldive_ui::request_open(false);
                    }
                    let info = Rect::new(row.x + bw + 108.0, row.y + 6.0, (row.w - bw - 108.0).max(40.0), 20.0);
                    match k {
                        Some(f) => {
                            ui.progress(Rect::new(info.x, info.y + 18.0, info.w.min(300.0), 4.0), f);
                            ui.label(info, &label, 12.0, Font::Regular, t.ink2);
                        }
                        None => ui.label(info, &label, 12.0, Font::Regular, t.ink2),
                    }
                }
            }
        }
        if go && !running {
            self.run = false;
            self.start(ctx, e.clone());
        }
        let area = rest.pad(0.0, 4.0, 0.0, 0.0);
        match self.tab {
            0 => super::depth_parts::tall(ui, id("circuits-page"), area, 400.0, |ui, area| self.draw_graph(ui, ctx, area)),
            1 => self.draw_attrib(ui, area),
            2 => self.draw_comp(ui, area),
            _ => self.draw_lens(ui, ctx, area),
        }
    }
}

impl Circuits {
    fn draw_graph(&mut self, ui: &mut Ui, ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let Some(job) = self.graph.as_mut() else { return };
        let res = match job.done() {
            None => {
                let (f, m) = job.progress.get();
                return working(ui, area, &if m.is_empty() { tr("Splitting the logit over every head") } else { m.clone() }, f);
            }
            Some(Err(err)) => return error(ui, area, &err.clone()),
            Some(Ok(v)) => v.clone(),
        };
        let g = &res.graph;
        let answer = crate::components::tokens::shown(&res.answer).to_string();
        let said = {
            let note = if g.approximate { tr(" (the attention / MLP split is approximate for this architecture)") } else { String::new() };
            trf("Next token “{}”: logit {}, sum of the parts {}{}", &[&answer, &format!("{:.3}", g.logit), &format!("{:.3}", g.sum), &note])
        };
        let patched = !g.patching.is_empty();
        let (stage, below) = area.take_top(if patched { (area.h * 0.62).max(240.0) } else { area.h });
        stagecraft::ground(ui, stage);
        let mut chip_room = stage;
        if self.advanced {
            let ow = open_in_width(ui);
            let choices: Vec<OpenIn> = {
                let mut c: Vec<OpenIn> = Vec::new();
                if let Some((Part::Head(l, h), _)) = g.nodes.iter().find(|(p, _)| matches!(p, Part::Head(..))) {
                    c.push((mark("Heads"), Target::new().layer(*l).head(*h)));
                    c.push((mark("Attention"), Target::new().layer(*l).head(*h)));
                }
                c.push((mark("Patching"), Target::new().prompt(&self.text)));
                c
            };
            open_in_menu(ui, ctx, ui.at(stage, stage.w - ow - 12.0, ow, stage.y + 10.0, 24.0), None, id("circuits-open-in"), &choices);
            chip_room = ui.at(stage, 0.0, stage.w - ow - 16.0, stage.y, stage.h);
        }
        stagecraft::chips(ui, chip_room, 12.0, &[(said.clone(), Some(t.series), said.clone())]);
        let n = res.tokens.len();
        let rtl = ui.state.rtl;
        let keep_part = |p: &Part| match self.part_filter {
            1 => matches!(p, Part::Head(..)),
            2 => !matches!(p, Part::Head(..)),
            _ => true,
        };
        let shown_nodes: Vec<(usize, &(Part, f32))> = g.nodes.iter().enumerate().filter(|(_, (p, _))| keep_part(p)).collect();
        // What the strongest part does, in one sentence at the foot.
        let push = |p: &Part, v: f32| trf("{} pushes “{}” by {} (direct effect on the logit). Click to open it in Heads.", &[&p.label(), &answer, &format!("{v:+.3}")]);
        let mut foot = stage.bottom() - 12.0;
        if let Some((_, (p, v))) = shown_nodes.iter().max_by(|a, b| a.1 .1.abs().total_cmp(&b.1 .1.abs())) {
            foot = stagecraft::caption(ui, stage, &stagecraft::one_sentence(&push(p, *v)), "", 12.0).y - 10.0;
        }
        // From the ground up, the way the model works: the sentence as it is read, the parts at
        // the height of their layer, the answer on top.
        let mut pull = vec![0f32; n];
        for &(i, _, w) in &g.edges {
            if let Some(p) = pull.get_mut(i) {
                *p += w.abs();
            }
        }
        let faces: Vec<String> = res.tokens.iter().map(|k| crate::components::tokens::shown(k).to_string()).collect();
        let size = 13.0;
        let wide: Vec<f32> = faces.iter().map(|f| (ui.text_width(f, size, Font::Mono) + 6.0).clamp(12.0, 150.0)).collect();
        let room = stage.w - 40.0;
        // A text too long for the line keeps the tokens with the strongest wires, in reading order.
        let mut shown: Vec<usize> = (0..n).collect();
        if wide.iter().sum::<f32>() > room {
            shown.sort_by(|a, b| pull[*b].total_cmp(&pull[*a]));
            let mut used = 0.0;
            shown.retain(|i| {
                used += wide[*i];
                used <= room
            });
            shown.sort_unstable();
        }
        let cut = shown.len() < n;
        let line_y = foot - if cut { 46.0 } else { 30.0 };
        let total: f32 = shown.iter().map(|i| wide[*i]).sum();
        let stretch = if shown.is_empty() { 0.0 } else { ((room - total) / shown.len() as f32).clamp(0.0, 44.0) };
        let mut x = (stage.w - total - stretch * shown.len() as f32) / 2.0;
        let mut token_at: std::collections::HashMap<usize, Rect> = Default::default();
        for &i in &shown {
            // The model's text keeps its own direction, also in a right-to-left interface.
            token_at.insert(i, Rect::new(stage.x + x, line_y, wide[i] + stretch, 26.0));
            x += wide[i] + stretch;
        }
        // The parts stand in rows, the first layer lowest.
        let depth = |p: &Part| p.layer().map_or(0, |l| 2 * l as i64 + 1 + i64::from(matches!(p, Part::Mlp(_))));
        let mut levels: Vec<i64> = shown_nodes.iter().map(|(_, (p, _))| depth(p)).collect();
        levels.sort_unstable();
        levels.dedup();
        let out = Rect::new(stage.x + stage.w / 2.0 - 70.0, stage.y + 44.0, 140.0, 40.0);
        let (roof, floor) = (out.bottom() + 26.0, line_y - 34.0);
        let step = (floor - roof) / levels.len().max(1) as f32;
        let node_h = (step * 0.72).clamp(14.0, 36.0);
        let mut node_at: std::collections::HashMap<usize, Rect> = Default::default();
        for (row, level) in levels.iter().enumerate() {
            let here: Vec<usize> = shown_nodes.iter().filter(|(_, (p, _))| depth(p) == *level).map(|x| x.0).collect();
            let w = ((stage.w - 60.0) / here.len() as f32 - 10.0).min(150.0);
            for (k, orig) in here.iter().enumerate() {
                // One part alone swings from side to side, so the wires do not lie on each other.
                let u = if here.len() == 1 { 0.5 + 0.27 * (row as f32 * 2.4 + 0.9).sin() } else { (k as f32 + 0.5) / here.len() as f32 };
                let y = floor - (row as f32 + 0.5) * step;
                node_at.insert(*orig, ui.at(stage, 30.0 + u * (stage.w - 60.0) - w / 2.0, w, y - node_h / 2.0, node_h));
            }
        }
        let max_e = g.edges.iter().map(|e| e.2.abs()).fold(1e-6f32, f32::max);
        let max_n = shown_nodes.iter().map(|(_, n)| n.1.abs()).fold(1e-6f32, f32::max);
        let prune = self.edge_prune;
        let sign = |v: f32, a: f32| if v >= 0.0 { t.diverging(a) } else { t.diverging(-a) };
        // A wire leaves straight up and arrives straight up.
        let wire = |a: (f32, f32), b: (f32, f32)| -> Vec<(f32, f32)> {
            let m = (a.1 + b.1) / 2.0;
            (0..=20)
                .map(|k| {
                    let u = k as f32 / 20.0;
                    let v = 1.0 - u;
                    let (p, q, r, s) = (v * v * v, 3.0 * v * v * u, 3.0 * v * u * u, u * u * u);
                    ((p + q) * a.0 + (r + s) * b.0, p * a.1 + (q + r) * m + s * b.1)
                })
                .collect()
        };
        let grown = super::depth_parts::grow(ui, id("circuits-grow"), id(&said) ^ (n as u64), 1.2);
        let lively = super::depth_parts::grow(ui, id("circuits-live"), id(&said) ^ (n as u64), 14.0) < 1.0 || (ui.hover(stage) && ui.input.time > 0.0 && !ui.state.reduced_motion);
        let mut strong: Vec<(f32, Color, Vec<(f32, f32)>, f32)> = Vec::new();
        for &(i, k, w) in &g.edges {
            let s = w.abs() / max_e;
            let (Some(a), Some(b)) = (token_at.get(&i), node_at.get(&k)) else { continue };
            if s < prune {
                continue;
            }
            let pts = wire((a.x + a.w / 2.0, a.y), (b.x + b.w / 2.0, b.bottom()));
            let c = sign(w, 0.4 + 0.6 * s);
            let seen = ((pts.len() as f32 * (grown * 2.0).min(1.0)) as usize).max(2);
            ui.canvas.polyline(&pts[..seen], 0.7 + 4.5 * s, c.with_alpha(0.14 + 0.55 * s));
            strong.push((s, c, pts, 0.0));
        }
        for (orig, (_, v)) in &shown_nodes {
            let s = v.abs() / max_n;
            let Some(a) = node_at.get(orig) else { continue };
            let pts = wire((a.x + a.w / 2.0, a.y), (out.x + out.w / 2.0, out.bottom()));
            let c = sign(*v, 0.4 + 0.6 * s);
            let seen = ((pts.len() as f32 * (grown * 2.0 - 1.0).clamp(0.0, 1.0)) as usize).max(2);
            ui.canvas.polyline(&pts[..seen], 0.7 + 5.5 * s, c.with_alpha(0.14 + 0.55 * s));
            strong.push((s, c, pts, 0.5));
        }
        // The signal: up from the words through the first half of a beat, on to the answer in the second.
        if lively {
            let beat = (ui.input.time as f32 * 0.42).fract();
            for (s, c, pts, from) in strong.iter().filter(|x| x.0 >= 0.3) {
                let u = (beat - from) * 2.0;
                if (0.0..1.0).contains(&u) {
                    let at = u * (pts.len() - 1) as f32;
                    let (i, f) = (at as usize, at.fract());
                    let (a, b) = (pts[i], pts[(i + 1).min(pts.len() - 1)]);
                    let p = (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f);
                    ui.canvas.fill_circle(p.0, p.1, 6.0 + 5.0 * s, c.with_alpha(0.25));
                    ui.canvas.fill_circle(p.0, p.1, 2.5 + 3.0 * s, t.surface);
                    ui.canvas.stroke_circle(p.0, p.1, 2.5 + 3.0 * s, 1.8, *c);
                }
            }
            ui.state.animating = true;
        }
        // The sentence, every token warmed by how much is read from it.
        let chosen_tok = crate::components::tokens::chosen(ctx, n);
        let most = pull.iter().copied().fold(1e-6f32, f32::max);
        for &i in &shown {
            let rr = token_at[&i];
            let k = (pull[i] / most).sqrt();
            let cell = Rect::new(rr.x + 0.5, rr.y, rr.w - 1.0, rr.h);
            ui.canvas.fill_round_rect(cell, 4.0, if chosen_tok == Some(i) { t.series.with_alpha(0.35) } else { t.wash.mix(t.warning, 0.5 * k) });
            crate::components::tokens::label(ui, cell, &res.tokens[i], size, Font::Mono, t.ink, false);
        }
        if cut {
            ui.label_center(Rect::new(stage.x + 20.0, line_y + 28.0, stage.w - 40.0, 16.0), &trf("the {} of {} tokens that matter most", &[&shown.len(), &n]), 11.0, Font::Regular, t.muted);
        }
        let mut open_head = None;
        for (orig, (p, v)) in &shown_nodes {
            let rr = node_at[orig];
            let fill = sign(*v, 0.35 + 0.65 * v.abs() / max_n);
            ui.canvas.fill_round_rect(rr, node_h * 0.3, t.surface);
            ui.canvas.fill_round_rect(rr, node_h * 0.3, fill);
            let lum = 0.2126 * fill.r + 0.7152 * fill.g + 0.0722 * fill.b;
            let ink = if !t.dark && lum > 0.52 { t.ink } else { Color::WHITE };
            ui.label_center(rr, &format!("{}  {:+.2}", p.label(), v), 12.5f32.min(node_h * 0.6), Font::Mono, ink);
            if ui.hover(rr) {
                ui.canvas.stroke_round_rect(rr, node_h * 0.3, 1.6, t.ink);
                ui.tip_here(push(p, *v));
            }
            if ui.clicked(rr) {
                if let Part::Head(l, h) = p {
                    open_head = Some((*l, *h));
                }
            }
        }
        ui.canvas.fill_round_rect(out, 12.0, t.series);
        ui.label_center(out, &answer, 18.0, Font::Bold, Color::WHITE);
        ui.tooltip(out, said);
        if let Some((l, h)) = open_head {
            ctx.ws.layer = Some(l);
            ctx.ws.head = Some(h);
            ctx.open_in(mark("Heads"), Target::new().layer(l).head(h));
        }
        if patched {
            let below = below.pad(0.0, 8.0, 0.0, 0.0);
            ui.label(Rect::new(below.x, below.y, below.w, 18.0), &tr("Activation patching: how much of the answer each layer (row) and position (column) carries from the clean prompt into the corrupted one"), 12.0, Font::Bold, t.ink2);
            let layers = g.patching.len();
            let flat: Vec<f32> = g.patching.iter().flatten().copied().collect();
            let hm = Rect::new(below.x + 60.0, below.y + 22.0, below.w - 60.0, below.h - 30.0);
            let toks = res.tokens.clone();
            charts::heatmap_dir(ui, hm, &flat, layers, n, true, rtl, &|l, p, v| trf("layer {}, “{}”: {}% of the answer recovered", &[&l, &crate::components::tokens::plain(&toks[p]), &format!("{:.0}", v * 100.0)]));
        }
    }

    fn draw_attrib(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let Some(job) = self.attrib.as_mut() else { return };
        let res = match job.done() {
            None => {
                let (f, m) = job.progress.get();
                return working(ui, area, &if m.is_empty() { tr("Running the model with each token changed") } else { m.clone() }, f);
            }
            Some(Err(err)) => return error(ui, area, &err.clone()),
            Some(Ok(v)) => v.clone(),
        };
        let r = &res.r;
        let how = if r.exact {
            trf("{} passes in {} s: gradients back-propagated through the model (exact)", &[&r.forwards, &format!("{:.1}", r.seconds)])
        } else {
            trf("{} forward passes in {} s: gradients by central finite differences (two passes per token, two per token and step for integrated gradients)", &[&r.forwards, &format!("{:.1}", r.seconds)])
        };
        let methods: [(&str, &Vec<f32>); 3] = [(mark("Occlusion (zero the token's embedding)"), &r.occlusion), (mark("Gradient × input"), &r.grad_input), (mark("Integrated gradients (8 steps from zero)"), &r.integrated)];
        let selected_method = self.attrib_method;
        let picked: Vec<_> = methods.iter().enumerate().filter(|(i, _)| selected_method == 0 || selected_method == i + 1).map(|x| x.1).collect();
        // Ground above the line pushes toward A, below it toward B: a landscape for each way of
        // measuring, all standing on the same words.
        let head = trf("Why “{}” rather than “{}”: logit difference {} (all embeddings zeroed: {})", &[&res.a, &res.b, &format!("{:.3}", r.metric), &format!("{:.3}", r.baseline)]);
        let stage = Rect::new(area.x, area.y, area.w, area.h.max(300.0));
        stagecraft::ground(ui, stage);
        stagecraft::chips(ui, stage, 12.0, &[(head.clone(), Some(t.series), format!("{head}\n{how}"))]);
        let cap = stagecraft::caption(ui, stage, &trf("red pushes toward “{}”, blue toward “{}” (each row scaled to its largest value)", &[&res.a, &res.b]), "", 12.0);
        let grown = super::depth_parts::grow(ui, id("circuits-why"), id(&head) ^ selected_method as u64, 1.2);
        let room = Rect::new(stage.x + 20.0, stage.y + 44.0, stage.w - 40.0, cap.y - stage.y - 82.0);
        let n = res.tokens.len().max(1);
        let cw = room.w / n as f32;
        let each = room.h / picked.len().max(1) as f32;
        for (k, (name, vals)) in picked.iter().enumerate() {
            let lane = Rect::new(room.x, room.y + k as f32 * each, room.w, each - 6.0);
            let mid = lane.y + lane.h * 0.55;
            let reach = lane.h * 0.4;
            let m = vals.iter().map(|v| v.abs()).fold(1e-9f32, f32::max);
            ui.canvas.line(lane.x, mid, lane.right(), mid, 1.0, t.border);
            for up in [true, false] {
                let mut pts = vec![(lane.x, mid)];
                for i in 0..n {
                    let v = vals.get(i).copied().unwrap_or(0.0) / m;
                    let v = if up { v.max(0.0) } else { v.min(0.0) };
                    let c = Rect::new(lane.x + i as f32 * cw, mid, cw, 0.0);
                    pts.push((c.x + cw / 2.0, mid - v * reach * grown));
                }
                pts.push((lane.right(), mid));
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                let c = t.diverging(if up { 0.8 } else { -0.8 });
                ui.canvas.fill_under(&pts, mid, c.with_alpha(0.28));
                ui.canvas.polyline(&pts, 1.8, c);
            }
            // The token that weighs most is named where it stands.
            if let Some(i) = (0..vals.len()).max_by(|a, b| vals[*a].abs().total_cmp(&vals[*b].abs())) {
                let c = Rect::new(lane.x + i as f32 * cw, mid, cw, 0.0);
                let (x, y) = (c.x + cw / 2.0, mid - vals[i] / m * reach * grown);
                let hue = t.diverging(if vals[i] >= 0.0 { 0.8 } else { -0.8 });
                ui.canvas.fill_circle(x, y, 5.0, hue);
                let say = format!("“{}” {:+.3}", crate::components::tokens::plain(&res.tokens[i]), vals[i]);
                let w = ui.text_width(&say, 12.0, Font::Bold) + 8.0;
                let lx = if x + w + 12.0 < lane.right() { x + 10.0 } else { x - w - 10.0 };
                ui.label(Rect::new(lx, y - 9.0, w, 18.0), &say, 12.0, Font::Bold, t.ink);
            }
            for i in 0..n {
                let c = Rect::new(lane.x + i as f32 * cw, lane.y, cw, lane.h);
                if ui.hover(c) {
                    ui.canvas.fill_rect(c, t.ink.with_alpha(0.06));
                    ui.tooltip(c, trf("“{}”: {} toward “{}”", &[&crate::components::tokens::plain(&res.tokens[i]), &format!("{:+.3}", vals.get(i).copied().unwrap_or(0.0)), &res.a]));
                }
            }
            ui.label(ui.at(lane, 0.0, lane.w, lane.y, 16.0), &tr(name), 12.0, Font::Bold, t.ink2);
        }
        for (i, tok) in res.tokens.iter().enumerate() {
            let c = Rect::new(room.x + i as f32 * cw, room.bottom() + 4.0, cw, 22.0);
            let cell = Rect::new(c.x + 0.5, c.y, (c.w - 1.0).max(1.0), c.h);
            ui.canvas.fill_round_rect(cell, 4.0, t.wash);
            if cw >= 9.0 {
                crate::components::tokens::label(ui, cell, tok, 12.0, Font::Mono, t.ink, false);
            }
            ui.tooltip(cell, crate::components::tokens::plain(tok).to_string());
        }
    }

    fn draw_comp(&mut self, ui: &mut Ui, area: Rect) {
        let t = ui.theme.clone();
        let Some(job) = self.comp.as_mut() else { return };
        let res = match job.done() {
            None => return working(ui, area, &tr("Reading every head"), 0.0),
            Some(Err(err)) => return error(ui, area, &err.clone()),
            Some(Ok(v)) => v.clone(),
        };
        ui.label(Rect::new(area.x, area.y, area.w, 20.0), &trf("Layer {}, after “{}”: the tokens each component pushes up (its output alone through the final norm and the output head)", &[&res.layer, &crate::components::tokens::plain(&res.token)]), 12.5, Font::Bold, t.ink);
        let rows: Vec<(String, Vec<(String, f32)>)> = res
            .rows
            .iter()
            .filter(|(name, _)| match self.part_filter {
                1 => name.contains('H') || name.contains("head"),
                2 => name.contains("MLP") || name.contains("mlp"),
                _ => true,
            })
            .cloned()
            .collect();
        // The rows share the height of the page; what a part pushes hardest is the largest tile.
        let list = area.pad(0.0, 26.0, 0.0, 0.0);
        let rh = ((list.h - 4.0) / rows.len().max(1) as f32).clamp(26.0, 88.0);
        ui.scroll(id("circuits-comp"), list, |ui, a| {
            for (i, (name, top)) in rows.iter().enumerate() {
                let y = a.y + i as f32 * rh;
                ui.label(Rect::new(a.x, y + (rh - 22.0) / 2.0, 90.0, 18.0), name, 12.0, Font::Mono, t.ink2);
                let w = (a.w - 96.0) / top.len().max(1) as f32;
                for (k, (tok, p)) in top.iter().enumerate() {
                    let c = Rect::new(a.x + 96.0 + k as f32 * w, y + 1.0, w - 4.0, rh - 4.0);
                    ui.canvas.fill_round_rect(c, 6.0, t.sequential(p.powf(0.5)));
                    ui.label_center(c, &format!("{tok} {:.0}%", p * 100.0), if rh > 40.0 { 12.5 } else { 11.0 }, Font::Mono, if *p > 0.4 { Color::WHITE } else { t.ink });
                }
            }
            rows.len() as f32 * rh
        });
    }

    fn draw_lens(&mut self, ui: &mut Ui, _ctx: &mut Ctx, area: Rect) {
        let t = ui.theme.clone();
        let Some(job) = self.lens.as_mut() else { return };
        let res = match job.done() {
            None => return working(ui, area, &tr("Reading every layer"), 0.0),
            Some(Err(err)) => return error(ui, area, &err.clone()),
            Some(Ok(v)) => v.clone(),
        };
        let has_tuned = res.rows.iter().any(|r| r.1.is_some());
        let (table, chart) = ui.lead(area, (area.w * 0.55).max(300.0));
        let chart = if ui.state.rtl { chart.pad(0.0, 0.0, 12.0, 0.0) } else { chart.pad(12.0, 0.0, 0.0, 0.0) };
        let heads = [tr("Layer"), tr("Plain lens"), tr("Tuned lens")];
        let cw = [70.0, (table.w - 70.0) / 2.0, (table.w - 70.0) / 2.0];
        let mut x = table.x;
        for (h, w) in heads.iter().zip(cw) {
            ui.label(Rect::new(x, table.y, w, 18.0), h, 12.0, Font::Bold, t.ink2);
            x += w;
        }
        let rows = res.rows.clone();
        let rh = ((table.h - 26.0) / rows.len().max(1) as f32).clamp(24.0, 72.0);
        ui.scroll(id("circuits-lens"), table.pad(0.0, 22.0, 0.0, 0.0), |ui, a| {
            let n = rows.len();
            for (vi, (plain, tuned, kp, kt)) in rows.iter().enumerate().rev() {
                let y = a.y + (n - 1 - vi) as f32 * rh;
                let name = if vi == 0 { tr("embed") } else { trf("layer {}", &[&(vi - 1)]) };
                ui.label(Rect::new(a.x, y + (rh - 18.0) / 2.0, cw[0], 18.0), &name, 11.5, Font::Regular, t.ink2);
                let cell = |ui: &mut Ui, x: f32, w: f32, v: &(String, f32), kl: f32| {
                    let c = Rect::new(x, y + 1.0, w - 4.0, rh - 3.0);
                    ui.canvas.fill_round_rect(c, 5.0, t.sequential(v.1.powf(0.6)));
                    ui.label_center(c, &format!("{}  {:.0}%  KL {:.2}", v.0, v.1 * 100.0, kl), 11.0, Font::Mono, if v.1 > 0.45 { Color::WHITE } else { t.ink });
                };
                cell(ui, a.x + cw[0], cw[1], plain, *kp);
                if let (Some(tv), Some(k)) = (tuned, kt) {
                    cell(ui, a.x + cw[0] + cw[1], cw[2], tv, *k);
                }
            }
            n as f32 * rh
        });
        let plain: Vec<f32> = res.rows.iter().map(|r| r.2).collect();
        let tuned: Vec<f32> = res.rows.iter().map(|r| r.3.unwrap_or(0.0)).collect();
        ui.label(Rect::new(chart.x, chart.y, chart.w, 18.0), &tr("KL divergence from the final distribution, nats (mean over positions)"), 12.0, Font::Bold, t.ink2);
        let plain_name = tr("plain");
        let tuned_name = tr("tuned");
        let mut series = vec![Series { name: &plain_name, values: &plain, color: t.series }];
        if has_tuned {
            series.push(Series { name: &tuned_name, values: &tuned, color: t.diverging(-0.75) });
        }
        charts::line_chart(ui, Rect::new(chart.x, chart.y + 22.0, chart.w, (chart.h - 60.0).max(80.0)), &series, &|i| if i == 0 { tr("embed") } else { format!("{}", i - 1) });
        if !res.note.is_empty() {
            ui.label(Rect::new(chart.x, chart.y + 22.0 + (chart.h - 60.0).max(80.0) + 6.0, chart.w, 18.0), &res.note, 11.0, Font::Regular, t.muted);
        }
    }
}
