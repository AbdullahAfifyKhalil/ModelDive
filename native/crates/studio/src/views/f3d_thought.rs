//! F32 Thought timeline: while the model writes, every layer's guess for each next token (logit
//! lens: the residual stream after the layer, through the final norm and the output head) is
//! measured — the top guess, its probability, the probability of the token finally written and
//! the entropy. In 3-D this is a terrain: tokens along x, layers along z, height = how sure that
//! layer already is of the final token; the "thought line" joins, per token, the layer where the
//! answer settled (from there to the top every layer agrees). Columns appear live as tokens are
//! written, the run is recorded (Recordings) and the scene is the view's headset scene.
//!
//! What the run adds up to is measured too: the share of tokens each layer already has right (what
//! would be written if the model stopped there), which tokens the token before alone gives away
//! (the baseline: those need no thought), and a second prompt beside the first with a shuffle
//! test of whether its tokens really settle later.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::model::{softmax_vec, Controls, Record, Trace};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{charts, id, ButtonKind, Font, Ui};

use super::f3d::{mix, model_name, rgb, scene_spec, short, Stage};
use super::{ActionSpec, View};
use super::creative5::depth_parts as parts;
use super::learning::shown;
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::{act, open_in_menu, open_in_width, pill_width, segmented_strip, small_pill};
use crate::jobs::Stream;
use crate::lang::{digits, mark, tr, trf};
use crate::workspace::Target;
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

const SOURCE: &str = "Thought timeline";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cell {
    pub top: u32,
    pub top_text: String,
    pub p_top: f32,
    /// Probability of the token the model finally wrote.
    pub p_final: f32,
    /// Entropy of the layer's guess (nats).
    pub entropy: f32,
    /// Tokens this layer puts ahead of the one finally written.
    pub ahead: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Column {
    pub id: u32,
    pub text: String,
    /// One per layer output (layer 0 = after the first block), the last is the model's output.
    pub cells: Vec<Cell>,
    /// The model writes the same token when it sees only the token before.
    pub obvious: bool,
}

impl Column {
    /// The lowest layer from which every layer's top guess is the final token.
    pub fn settle(&self) -> usize {
        self.settle_by(Rule::First)
    }
    /// The same under another rule of what counts as having the token.
    pub fn settle_by(&self, rule: Rule) -> usize {
        let from = self.cells.iter().rposition(|c| !self.has(c, rule)).map_or(0, |l| l + 1);
        from.min(self.cells.len().saturating_sub(1))
    }
    fn has(&self, c: &Cell, rule: Rule) -> bool {
        match rule {
            Rule::First => c.top == self.id,
            Rule::Five => c.ahead < 5,
            Rule::Sure => c.p_final >= 0.5,
        }
    }
}

/// When a layer counts as having the token that is finally written.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Rule {
    /// It is the layer's first guess.
    #[default]
    First,
    /// It is among the layer's five first guesses.
    Five,
    /// The layer gives it at least half of the probability.
    Sure,
}
const RULES: [(Rule, &str, &str); 3] = [(Rule::First, "first", mark("First guess")), (Rule::Five, "five", mark("Among five")), (Rule::Sure, "sure", mark("Over 50%"))];

/// The share of tokens every layer already has: what stopping after that layer would get right.
fn right_by_layer(cols: &[Column], rule: Rule) -> Vec<f32> {
    let layers = cols.first().map_or(0, |c| c.cells.len());
    (0..layers).map(|l| cols.iter().filter(|c| c.has(&c.cells[l], rule)).count() as f32 / cols.len().max(1) as f32).collect()
}

fn mean_settle(cols: &[Column], rule: Rule) -> f64 {
    cols.iter().map(|c| c.settle_by(rule) as f64 + 1.0).sum::<f64>() / cols.len().max(1) as f64
}

/// How often shuffling the tokens between the two runs gives means at least as far apart.
fn shuffle_p(a: &[f64], b: &[f64]) -> f64 {
    let gap = |v: &[f64]| (v[..a.len()].iter().sum::<f64>() / a.len() as f64 - v[a.len()..].iter().sum::<f64>() / b.len() as f64).abs();
    if a.is_empty() || b.is_empty() {
        return 1.0;
    }
    let mut all: Vec<f64> = a.iter().chain(b).copied().collect();
    let real = gap(&all);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let rounds = 1999;
    let mut far = 0;
    for _ in 0..rounds {
        for i in (1..all.len()).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            all.swap(i, (s % (i as u64 + 1)) as usize);
        }
        far += usize::from(gap(&all) >= real - 1e-12);
    }
    (1 + far) as f64 / (1 + rounds) as f64
}

/// Logit lens of the last row of every state (skipping the embedding): one cell per layer.
pub fn lens_column(e: &Engine, states: &[Vec<f32>], rows: usize) -> Column {
    let d = e.model.hidden;
    let mut probs: Vec<Vec<f32>> = Vec::new();
    for s in states.iter().skip(1) {
        let last = &s[(rows - 1) * d..rows * d];
        probs.push(softmax_vec(&e.model.logits(last, 1)));
    }
    let fin = probs.last().cloned().unwrap_or_default();
    let id = (0..fin.len()).max_by(|a, b| fin[*a].total_cmp(&fin[*b])).unwrap_or(0) as u32;
    let cells = probs
        .iter()
        .map(|p| {
            let top = (0..p.len()).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap_or(0);
            let entropy = -p.iter().filter(|&&x| x > 0.0).map(|&x| x * x.ln()).sum::<f32>();
            Cell { top: top as u32, top_text: e.tokenizer.decode(&[top as u32], false), p_top: p[top], p_final: p[id as usize], entropy, ahead: p.iter().filter(|x| **x > p[id as usize]).count() as u32 }
        })
        .collect();
    Column { id, text: e.tokenizer.decode(&[id], false), cells, obvious: false }
}

/// What the model writes when it sees nothing but `before`.
fn from_one(e: &Engine, before: u32) -> Option<u32> {
    let ids = e.tokenizer.with_start(vec![before]);
    let mut cache = e.model.new_cache();
    let out = e.model.forward(&ids, &mut cache, &Controls::default(), Record::default(), &mut Trace::default()).ok()?;
    let v = e.model.vocab.min(out.len());
    let last = &out[out.len() - v..];
    (0..v).max_by(|a, b| last[*a].total_cmp(&last[*b])).map(|i| i as u32)
}

/// Write up to `n` tokens greedily after a prompt, every layer read for each. `each` stops it.
fn trace(e: &Engine, prompt: &str, n: usize, each: &mut dyn FnMut(usize, Column) -> bool) -> Result<(), String> {
    let mut chunk = e.tokenizer.with_start(e.tokenizer.encode(prompt));
    if chunk.is_empty() {
        return Err(tr("The prompt is empty."));
    }
    let mut cache = e.model.new_cache();
    for k in 0..n {
        let mut trace = Trace::default();
        let rec = Record { states: true, ..Default::default() };
        e.model.forward(&chunk, &mut cache, &Controls::default(), rec, &mut trace).map_err(|x| x.to_string())?;
        let mut col = lens_column(e, &trace.states, chunk.len());
        col.obvious = chunk.last().and_then(|b| from_one(e, *b)) == Some(col.id);
        let id = col.id;
        if !each(k, col) || e.tokenizer.eos.contains(&id) {
            break;
        }
        chunk = vec![id];
    }
    Ok(())
}

enum Msg {
    Col(bool, Column),
    Failed(String),
}

pub struct Thought {
    prompt: String,
    tokens: usize,
    cols: Vec<Column>,
    /// The prompt it is compared with, and what was written after it.
    second: String,
    other: Vec<Column>,
    rule: usize,
    tab: usize,
    /// The token whose layers are read in the second tab.
    token: usize,
    ran: (String, String),
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    stage: Stage,
    theme_dark: Option<bool>,
}

impl Default for Thought {
    fn default() -> Self {
        Thought { prompt: "The capital of France is".into(), tokens: 16, cols: Vec::new(), second: "If today is Monday, then the day after tomorrow is".into(), other: Vec::new(), rule: 0, tab: std::env::var("MODELDIVE_THOUGHT_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(2), token: 0, ran: Default::default(), stream: None, error: None, start_next: false, stage: Stage::default(), theme_dark: None }
    }
}

impl Thought {
    fn start(&mut self, e: Arc<Engine>, model: String) {
        self.cols.clear();
        self.other.clear();
        self.error = None;
        self.token = 0;
        self.ran = (self.prompt.clone(), self.second.trim().to_string());
        let mut runs = vec![(false, self.prompt.clone())];
        if !self.second.trim().is_empty() {
            runs.push((true, self.second.clone()));
        }
        let n = self.tokens.clamp(1, 64);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let of = runs.len() as f32;
                    for (i, (second, prompt)) in runs.iter().enumerate() {
                        let mut each = |k: usize, col: Column| {
                            let settle = col.settle();
                            let last = col.cells.last().cloned().unwrap_or_default();
                            if !second {
                                crate::recordings::push(SOURCE, &short(prompt, 40), &model, k, (k + 1) as f32 / n as f32, &col.text, &[("settle layer", settle as f64), ("p(final) at output", last.p_final as f64), ("entropy at output", last.entropy as f64), ("layers", col.cells.len() as f64)]);
                            }
                            p.set((i as f32 + (k + 1) as f32 / n as f32) / of, trf("Token {} of {}", &[&(k + 1), &n]));
                            send(Msg::Col(*second, col)) && !p.cancelled()
                        };
                        let end = trace(&e, prompt, n, &mut each);
                        if !second {
                            crate::recordings::finish(SOURCE);
                        }
                        if let Err(x) = end {
                            send(Msg::Failed(x));
                            return;
                        }
                        if p.cancelled() {
                            return;
                        }
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Thought timeline")),
        );
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                Msg::Col(false, c) => self.cols.push(c),
                Msg::Col(true, c) => self.other.push(c),
                Msg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn build(&self, ui: &Ui) -> Scene {
        let th = ui.theme;
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let n = self.cols.len().max(1);
        let layers = self.cols.first().map_or(1, |c| c.cells.len()).max(1);
        let (dx, dz) = (0.11f32, 0.07f32);
        let x0 = -(n as f32 - 1.0) * dx / 2.0;
        for (k, c) in self.cols.iter().enumerate() {
            let settle = c.settle_by(self.rule());
            for (l, cell) in c.cells.iter().enumerate() {
                let h = 0.012 + 0.42 * cell.p_final;
                let p = [x0 + k as f32 * dx, h / 2.0, -(l as f32) * dz];
                let colour = if l >= settle { mix(th.sequential(0.35 + 0.65 * cell.p_final), th.selection, 0.25) } else { rgb(th.sequential(0.1 + 0.6 * cell.p_final)) };
                let info = trf("Token {} “{}”, layer {}: top guess “{}” {}%, final token {}%, entropy {} nats", &[&k, &shown(&c.text), &(l + 1), &shown(&cell.top_text), &format!("{:.1}", cell.p_top * 100.0), &format!("{:.1}", cell.p_final * 100.0), &format!("{:.2}", cell.entropy)]);
                let mut node = Node::cube(format!("c{k}_{l}"), "lens", p, [dx * 0.42, h / 2.0, dz * 0.42], colour).pick(Pick { layer: Some(l), token: Some(k), ..Default::default() }).info(info);
                node.values = vec![cell.p_final, cell.p_top, cell.entropy];
                if l + 1 == layers {
                    node.label = c.text.clone();
                }
                nodes.push(node);
            }
            // The thought line: a glowing bead where this token settled.
            let s = &c.cells[settle.min(c.cells.len() - 1)];
            let bead = Node::sphere(format!("s{k}"), "settle", [x0 + k as f32 * dx, 0.012 + 0.42 * s.p_final + 0.03, -(settle as f32) * dz], 0.018, rgb(th.selection)).pick(Pick { layer: Some(settle), token: Some(k), ..Default::default() }).info(trf("Token “{}” settles at layer {} of {}", &[&shown(&c.text), &(settle + 1), &layers]));
            nodes.push(bead);
            if k > 0 {
                edges.push(Edge::new(format!("t{k}"), format!("s{}", k - 1), format!("s{k}"), 0.8, rgb(th.selection)).arc(0.02));
            }
        }
        // Layer ruler.
        for l in (0..layers).step_by((layers / 8).max(1)) {
            nodes.push(Node::sphere(format!("L{l}"), "label", [x0 - dx * 1.2, 0.0, -(l as f32) * dz], 0.006, rgb(th.muted)).label(trf("layer {}", &[&(l + 1)])).pick(Pick { layer: Some(l), ..Default::default() }));
        }
        Scene { source: SOURCE.into(), style: "thought".into(), title: tr("Thought timeline"), family: "text".into(), nodes, edges, timeline: Some((self.cols.len(), self.cols.len().saturating_sub(1))) }
    }

    fn rule(&self) -> Rule {
        RULES[self.rule.min(2)].0
    }

    /// What the run shows, in a sentence or two.
    fn verdict(&self) -> String {
        let Some(first) = self.cols.first() else { return String::new() };
        let (rule, layers) = (self.rule(), first.cells.len());
        let share = right_by_layer(&self.cols, rule);
        let one = |v: f64| crate::util::ltr(digits(&format!("{v:.1}")));
        let mut t = trf("Tokens settle at layer {} of {} on average.", &[&one(mean_settle(&self.cols, rule)), &layers]);
        if let Some(l) = share.iter().position(|s| *s >= 0.9) {
            t += " ";
            t += &if l + 1 == layers { tr("Only the last layer has nine tokens in ten: none of the layers could be left out.") } else { trf("From layer {} on, nine tokens in ten are already there.", &[&(l + 1)]) };
        }
        let easy = self.cols.iter().filter(|c| c.obvious).count();
        t += " ";
        t += &trf("The token before is enough for {} of {}.", &[&easy, &self.cols.len()]);
        if !self.other.is_empty() && self.stream.is_none() {
            let of = |c: &[Column]| c.iter().map(|c| c.settle_by(rule) as f64).collect::<Vec<_>>();
            let p = shuffle_p(&of(&self.cols), &of(&self.other));
            let other = one(mean_settle(&self.other, rule));
            t += " ";
            t += &if p < 0.05 { trf("After the second prompt they settle at layer {}: a real difference (p {}).", &[&other, &crate::util::ltr(format!("{p:.3}"))]) } else { trf("After the second prompt they settle at layer {}: no more apart than chance (p {}).", &[&other, &crate::util::ltr(format!("{p:.3}"))]) };
        }
        t
    }

    fn summary(&self) -> String {
        if self.cols.is_empty() {
            return format!("Thought timeline: nothing traced yet. The prompt is {:?}.\n", self.prompt);
        }
        let mut s = format!("Thought timeline for {:?}: {} tokens written. A layer has a token when it is {}. {}\n", self.ran.0, self.cols.len(), ["its first guess", "among its five first guesses", "given over half of the probability"][self.rule.min(2)], self.verdict());
        for (name, cols) in [("", &self.cols), ("second prompt, ", &self.other)] {
            for (k, c) in cols.iter().enumerate() {
                let last = c.cells.last().cloned().unwrap_or_default();
                s += &format!("{name}{k}: {:?} settles at layer {} of {} (p at output {:.1}%, entropy {:.2}{})\n", c.text, c.settle_by(self.rule()) + 1, c.cells.len(), last.p_final * 100.0, last.entropy, if c.obvious { ", the token before is enough" } else { "" });
            }
        }
        s
    }
}

impl View for Thought {
    fn name(&self) -> &'static str {
        mark("Thought timeline")
    }
    fn group(&self) -> &'static str {
        "Look inside"
    }
    fn hint(&self) -> &'static str {
        mark("Watch each layer's guess for every next word form while the model writes, in 3-D")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.stage.flying()
    }
    fn reset(&mut self) {
        self.cols.clear();
        self.other.clear();
        self.stream = None;
        self.error = None;
        self.start_next = false;
        self.stage = Stage::default();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary() + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        if self.cols.is_empty() {
            return Json::Null;
        }
        let rule = self.rule();
        let columns = |cols: &[Column]| {
            Json::Array(cols.iter().map(|c| obj! { "token" => c.text.clone(), "id" => c.id as i64, "settle_layer" => c.settle_by(rule) as i64 + 1, "token_before_is_enough" => c.obvious, "layers" => Json::Array(c.cells.iter().enumerate().map(|(l, x)| obj! { "layer" => l + 1, "top" => x.top_text.clone(), "p_top" => x.p_top as f64, "p_final" => x.p_final as f64, "entropy" => x.entropy as f64, "tokens_ahead" => x.ahead as i64 }).collect()) }).collect())
        };
        let (a, b) = (right_by_layer(&self.cols, rule), right_by_layer(&self.other, rule));
        let mut j = obj! {
            "prompt" => self.ran.0.clone(), "rule" => RULES[self.rule.min(2)].1, "verdict" => self.verdict(), "layers" => self.cols[0].cells.len(),
            "mean_settle_layer" => mean_settle(&self.cols, rule), "token_before_is_enough" => self.cols.iter().filter(|c| c.obvious).count(),
            "stopping_early" => Json::Array(a.iter().enumerate().map(|(l, v)| obj! { "after_layer" => l + 1, "right" => *v as f64, "right_second_prompt" => b.get(l).map(|v| *v as f64) }).collect()),
            "columns" => columns(&self.cols)
        };
        if !self.other.is_empty() {
            let of = |c: &[Column]| c.iter().map(|c| c.settle_by(rule) as f64).collect::<Vec<_>>();
            j.insert("second_prompt", self.ran.1.clone());
            j.insert("second_mean_settle_layer", mean_settle(&self.other, rule));
            j.insert("difference_p", shuffle_p(&of(&self.cols), &of(&self.other)));
            j.insert("second_columns", columns(&self.other));
        }
        j
    }
    fn actions(&self) -> Vec<ActionSpec> {
        let data = object(&[("mean_settle_layer", ty("number", "The layer (from 1) where tokens settle, on average.")), ("stopping_early", array_of(ty("object", "after_layer, right, right_second_prompt"), "The share of tokens each layer already has.")), ("token_before_is_enough", ty("integer", "Tokens the model also writes when it sees only the token before.")), ("difference_p", ty("number", "Shuffle test of the two prompts' settling layers.")), ("columns", array_of(ty("object", "token, settle_layer, layers"), "Every token with every layer's guess."))]);
        vec![
            ActionSpec::new("run", mark("Write and trace"), "Write `tokens` tokens greedily after `prompt`; for each, every layer's logit-lens guess (top token, its probability, probability of the final token, entropy), the layer where the answer settled and whether the token before alone gives it away. The same after a second prompt, with a shuffle test of the difference. Live, recorded.").str("prompt", "The prompt.").int("tokens", "How many tokens to write (1 to 64, default 16).").range(1.0, 64.0).str("second", "A prompt to compare with. Empty for none.").long().returns("data", data),
            ActionSpec::new("rule", mark("Choose when a layer has the token"), "What counts as having the token: it is the layer's first guess, among its five first, or given at least half of the probability.").choice("rule", "The rule.", &["first", "five", "sure"]).req(),
            ActionSpec::new("show", mark("Show the terrain, a token or the layers"), "Show the 3-D terrain, one token through the layers, or what stopping early would cost.").choice("tab", "What to show.", &["terrain", "token", "stopping"]).req().int("token", "Which token, from 1.").range(1.0, 64.0),
            ActionSpec::new("stop", mark("Stop writing"), "Stop after the current token."),
            scene_spec("The 3-D terrain (tokens × layers, height = probability of the final token): select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let text = |k: &str| args.get(k).and_then(Json::as_str);
        match action {
            "run" => {
                if let Some(p) = text("prompt") {
                    self.prompt = p.to_string();
                }
                if let Some(p) = text("second") {
                    self.second = p.to_string();
                }
                if let Some(n) = args.get("tokens").and_then(Json::as_i64) {
                    self.tokens = n.clamp(1, 64) as usize;
                }
                self.start_next = true;
                Some(format!("tracing {} tokens after {:?}", self.tokens, self.prompt))
            }
            "rule" => {
                self.rule = RULES.iter().position(|r| Some(r.1) == text("rule"))?;
                Some(self.verdict())
            }
            "show" => {
                self.tab = ["terrain", "token", "stopping"].iter().position(|t| Some(*t) == text("tab"))?;
                if let Some(k) = args.get("token").and_then(Json::as_i64) {
                    self.token = (k.max(1) as usize - 1).min(self.cols.len().saturating_sub(1));
                }
                Some(format!("showing {}", text("tab")?))
            }
            "stop" => {
                if let Some(s) = &self.stream {
                    s.progress.cancel();
                }
                Some("stopping".into())
            }
            "scene" => self.stage.op(args),
            _ => None,
        }
    }
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        self.stage.scene()
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let body = crate::components::waiting::header(ui, r, &tr("Thought timeline"), &tr("Which layer already knows the next token? Every layer's guess is read while the model writes, and a second prompt shows whether harder tokens take more layers."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        if std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") && self.cols.is_empty() && self.stream.is_none() && self.error.is_none() {
            self.start_next = true;
        }
        super::learning::roomy(ui, "thought-page", body, 470.0, |ui, body| self.page(ui, ctx, body, engine));
    }
}

impl Thought {
    fn page(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect, engine: Arc<Engine>) {
        let t = ui.theme;
        let running = self.stream.is_some();
        let mut y = body.y;
        // The two prompts, side by side when there is room.
        let wide = body.w > 760.0;
        let fw = if wide { (body.w - 10.0) / 2.0 } else { body.w };
        act::text_field(ui, "run", id("thought-prompt"), ui.at(body, 0.0, fw, y, 30.0), &mut self.prompt, &tr("Prompt"));
        if !wide {
            y += 36.0;
        }
        act::text_field(ui, "run", id("thought-second"), ui.at(body, if wide { fw + 10.0 } else { 0.0 }, fw, y, 30.0), &mut self.second, &tr("A second prompt to compare with (may be empty)"));
        y += 38.0;
        let label = if running { tr("Stop") } else { tr("Write and trace") };
        let bw = ui.button_width(&label).max(130.0);
        let asked = std::mem::take(&mut self.start_next);
        let (action, look) = if running { ("stop", ButtonKind::Normal) } else { ("run", crate::components::waiting::beside(self.error.is_none() && self.cols.is_empty())) };
        if act::button(ui, action, ui.at(body, 0.0, bw, y, 30.0), &label, look) || (asked && !running) {
            match &self.stream {
                Some(s) => s.progress.cancel(),
                None => self.start(engine.clone(), model_name(ctx)),
            }
        }
        let mut x = bw + 14.0;
        let name = trf("{} tokens", &[&self.tokens]);
        let nw = ui.text_width(&name, 12.0, Font::Medium) + 8.0;
        ui.label(ui.at(body, x, nw, y, 30.0), &name, 12.0, Font::Medium, t.ink2);
        x += nw;
        let mut v = self.tokens as f32;
        if act::slider(ui, "run", id("thought-n"), ui.at(body, x, 110.0, y + 5.0, 20.0), &mut v, 1.0, 64.0) {
            self.tokens = v.round() as usize;
        }
        x += 128.0;
        // When a layer has the token.
        let names: Vec<String> = RULES.iter().map(|r| tr(r.2)).collect();
        let need: f32 = names.iter().map(|n| pill_width(ui, n) + 6.0).sum();
        if x + need > body.w {
            x = 0.0;
            y += 36.0;
        }
        for (i, n) in names.iter().enumerate() {
            let w = pill_width(ui, n);
            modeldive_ui::audit::bind("rule");
            let at = ui.at(body, x, w, y + 2.0, 26.0);
            if small_pill(ui, at, n, self.rule == i, None) {
                self.rule = i;
            }
            ui.tooltip(at, tr("A layer has the token when it is its first guess, among its five first, or has over half of the probability."));
            x += w + 6.0;
        }
        y += 38.0;
        if let Some(s) = &self.stream {
            let (k, msg) = s.progress.get();
            y += parts::working(ui, Rect::new(body.x, y, body.w, 0.0), k, &msg);
            ui.state.animating = true;
        } else if !self.cols.is_empty() {
            let v = self.verdict();
            y += parts::say(ui, Rect::new(body.x, y, body.w, 0.0), &v, t.ink) + 8.0;
        }
        if let Some(e) = &self.error {
            return super::error(ui, ui.at(body, 0.0, body.w, y, 80.0), e);
        }
        if self.cols.is_empty() {
            let stage = Rect::new(body.x, y, body.w, (body.bottom() - y).max(120.0));
            if !running {
                self.start_next |= crate::components::waiting::stage(ui, stage, crate::components::waiting::Ghost::Steps, engine.model.layers(), &tr("Two prompts are ready: one asks for a fact, one for a small calculation. Press Write and trace."), "run", &tr("Write and trace"));
            }
            return;
        }
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "thought-tabs", Rect::new(body.x, y, body.w, 30.0), &TABS, self.tab) {
            self.tab = k;
        }
        y += 40.0;
        let stage = Rect::new(body.x, y, body.w, (body.bottom() - y).max(120.0));
        match self.tab {
            1 => self.one_token(ui, ctx, stage),
            2 => self.stopping(ui, stage),
            _ => {
                let key = format!("{}:{}:{}:{}", self.ran.0, self.cols.len(), t.dark, self.rule);
                if key != self.stage.s3.key || self.theme_dark != Some(t.dark) {
                    self.theme_dark = Some(t.dark);
                    let s = self.build(ui);
                    // A new column makes the terrain wider: frame it again.
                    if running || self.stage.s3.scene.as_ref().is_some_and(|o| o.nodes.len() != s.nodes.len()) {
                        self.stage.s3.scene = None;
                    }
                    self.stage.set(key, s, ui.input.time);
                }
                self.stage.draw(ui, ctx, stage, &[], running);
            }
        }
    }
}

const TABS: [&str; 3] = [mark("Terrain"), mark("One token"), mark("Stopping early")];

impl Thought {
    /// Every layer's guess for one token.
    fn one_token(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme;
        self.token = self.token.min(self.cols.len() - 1);
        let rule = self.rule();
        ui.scroll(id("thought-token"), r, |ui, a| {
            let a = super::learning::clear(ui, a);
            let mut y = a.y;
            // The written tokens; a click reads one.
            let (mut x, mut pick) = (0.0, None);
            for (k, c) in self.cols.iter().enumerate() {
                let label = short(&shown(&c.text), 18);
                let w = pill_width(ui, &label);
                if x + w > a.w && x > 0.0 {
                    x = 0.0;
                    y += 32.0;
                }
                modeldive_ui::audit::bind("show");
                if small_pill(ui, ui.at(a, x, w, y, 26.0), &label, k == self.token, None) {
                    pick = Some(k);
                }
                x += w + 6.0;
            }
            if let Some(k) = pick {
                self.token = k;
            }
            y += 38.0;
            let c = &self.cols[self.token];
            let settle = c.settle_by(rule);
            let ow = open_in_width(ui);
            let mut say = trf("“{}” is settled from layer {} of {}.", &[&shown(&c.text), &(settle + 1), &c.cells.len()]);
            if c.obvious {
                say += " ";
                say += &tr("The token before is enough to write it, so little was worked out here.");
            }
            let h = ui.paragraph(ui.at(a, 0.0, a.w - ow - 10.0, y + 4.0, 20.0), &say, 13.0, Font::Medium, t.ink).max(20.0);
            let prefix = format!("{}{}", self.ran.0, self.cols[..self.token].iter().map(|c| c.text.as_str()).collect::<String>());
            let target = Target::new().prompt(&prefix);
            open_in_menu(ui, ctx, ui.at(a, a.w - ow, ow, y, 28.0), None, id("thought-open"), &[("Attribution", target.clone()), ("Logit lens", target.clone()), ("Live", target)]);
            y += h.max(28.0) + 10.0;
            // Heading, then a line per layer from the output down.
            let (lw, gw, pw) = (70.0, (a.w * 0.24).clamp(90.0, 220.0), 58.0);
            let bw = (a.w - lw - gw - 2.0 * pw - 20.0).max(40.0);
            for (dx, w, s) in [(0.0, lw, tr("Layer")), (lw, gw, tr("First guess")), (lw + gw, bw, tr("Sure of the token written"))] {
                ui.label(ui.at(a, dx, w - 6.0, y, 18.0), &s, 11.5, Font::Bold, t.muted);
            }
            y += 24.0;
            for (l, cell) in c.cells.iter().enumerate().rev() {
                let has = c.has(cell, rule);
                if l == settle {
                    ui.canvas.fill_round_rect(ui.at(a, 0.0, a.w, y, 24.0), 6.0, t.wash);
                }
                ui.label(ui.at(a, 6.0, lw - 6.0, y, 24.0), &digits(&(l + 1).to_string()), 12.5, if l == settle { Font::Bold } else { Font::Regular }, t.ink2);
                let own = parts::own(ui, &shown(&cell.top_text));
                ui.label(ui.at(a, lw, gw - 8.0, y, 24.0), &own, 13.0, Font::Medium, if has { t.series_strong } else { t.ink });
                parts::bar(ui, ui.at(a, lw + gw, bw, y + 9.0, 6.0), cell.p_final, if has { t.series } else { t.muted });
                ui.label(ui.at(a, lw + gw + bw + 10.0, pw, y, 24.0), &parts::pct(f64::from(cell.p_final)), 12.0, Font::Regular, t.ink2);
                let place = if cell.ahead == 0 { String::new() } else { trf("{} ahead", &[&cell.ahead]) };
                ui.label(ui.at(a, lw + gw + bw + pw + 10.0, pw + 10.0, y, 24.0), &place, 11.5, Font::Regular, t.muted);
                y += 27.0;
            }
            y - a.y + 14.0
        });
    }

    /// The share of tokens each layer already has, for both prompts.
    fn stopping(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme;
        let rule = self.rule();
        let a = right_by_layer(&self.cols, rule);
        let b = right_by_layer(&self.other, rule);
        ui.scroll(id("thought-stop"), r, |ui, area| {
            let area = super::learning::clear(ui, area);
            let mut y = area.y;
            y += parts::say(ui, Rect::new(area.x, y, area.w, 0.0), &tr("If the model stopped after a layer and wrote that layer's guess, how many tokens would be the same? A model that is right early could be made faster by leaving the last layers out."), t.ink2) + 10.0;
            let inner = ui.panel(Rect::new(area.x, y, area.w, 260.0), &tr("Tokens each layer already has"));
            let (first, second) = (short(&self.ran.0, 34), short(&self.ran.1, 34));
            let mut series = vec![charts::Series { name: &first, values: &a, color: t.series }];
            if !b.is_empty() {
                series.push(charts::Series { name: &second, values: &b, color: t.warning });
            }
            let legend = series.iter().map(|s| (s.name.to_string(), s.color)).collect::<Vec<_>>();
            charts::line_chart(ui, Rect::new(inner.x, inner.y, inner.w, inner.h - 22.0), &series, &|i| digits(&(i + 1).to_string()));
            let mut x = 0.0;
            for (s, c) in legend {
                let w = ui.text_width(&s, 11.5, Font::Regular) + 26.0;
                ui.canvas.fill_round_rect(ui.at(inner, x, 10.0, inner.bottom() - 13.0, 4.0), 2.0, c);
                ui.label(ui.at(inner, x + 14.0, w, inner.bottom() - 20.0, 18.0), &s, 11.5, Font::Regular, t.ink2);
                x += w + 10.0;
            }
            y += 272.0;
            for (l, v) in a.iter().enumerate().rev() {
                ui.label(ui.at(area, 0.0, 90.0, y, 22.0), &trf("layer {}", &[&(l + 1)]), 12.0, Font::Regular, t.ink2);
                parts::bar(ui, ui.at(area, 94.0, (area.w - 240.0).max(40.0), y + 8.0, 6.0), *v, t.series);
                let text = match b.get(l) {
                    Some(w) => trf("{} and {}", &[&parts::pct(f64::from(*v)), &parts::pct(f64::from(*w))]),
                    None => parts::pct(f64::from(*v)),
                };
                ui.label(ui.at(area, area.w - 138.0, 138.0, y, 22.0), &text, 12.0, Font::Medium, t.ink);
                y += 25.0;
            }
            y - area.y + 12.0
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settle_is_the_lowest_layer_of_the_agreeing_top() {
        let cell = |top| Cell { top, ..Default::default() };
        let c = Column { id: 7, text: "x".into(), cells: vec![cell(1), cell(7), cell(2), cell(7), cell(7)], obvious: false };
        assert_eq!(c.settle(), 3);
        let c = Column { id: 7, text: "x".into(), cells: vec![cell(7), cell(7)], obvious: false };
        assert_eq!(c.settle(), 0);
    }

    #[test]
    fn rules_shares_and_the_shuffle_test() {
        let cell = |top, p_final, ahead| Cell { top, p_final, ahead, ..Default::default() };
        let c = Column { id: 7, text: "x".into(), cells: vec![cell(1, 0.01, 30), cell(1, 0.2, 3), cell(7, 0.3, 0), cell(7, 0.8, 0)], obvious: false };
        assert_eq!((c.settle_by(Rule::First), c.settle_by(Rule::Five), c.settle_by(Rule::Sure)), (2, 1, 3));
        let d = Column { cells: vec![cell(7, 0.9, 0); 4], ..c.clone() };
        assert_eq!(right_by_layer(&[c.clone(), d.clone()], Rule::First), [0.5, 0.5, 1.0, 1.0]);
        assert_eq!(mean_settle(&[c, d], Rule::First), 2.0);
        // Two sets fully apart, 5 and 5: the exact chance is 2 in C(10, 5) = 252.
        let p = shuffle_p(&[1.0; 5], &[9.0; 5]);
        assert!((p - 2.0 / 252.0).abs() < 0.006, "{p}");
        assert!(shuffle_p(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]) > 0.9);
    }

    #[test]
    fn stopping_early_is_what_the_layers_say() {
        let e = parts::tiny_engine();
        let mut cols = Vec::new();
        trace(&e, "Once upon a time", 6, &mut |_, c| {
            cols.push(c);
            true
        })
        .unwrap();
        assert!(!cols.is_empty());
        // The last layer is the model itself: always right, and what plain greedy writing gives.
        assert_eq!(right_by_layer(&cols, Rule::First).last(), Some(&1.0));
        let ids = e.tokenizer.with_start(e.tokenizer.encode("Once upon a time"));
        let plain = modeldive_engine::memo::continue_greedy(&e.model, &ids, cols.len(), &[], &mut |_| true).unwrap();
        assert_eq!(cols.iter().map(|c| c.id).collect::<Vec<_>>(), plain);
        // The token before alone: the same as writing one token after it.
        for w in cols.windows(2) {
            let alone = modeldive_engine::memo::continue_greedy(&e.model, &e.tokenizer.with_start(vec![w[0].id]), 1, &[], &mut |_| true).unwrap();
            assert_eq!(w[1].obvious, alone == [w[1].id]);
        }
    }
}
