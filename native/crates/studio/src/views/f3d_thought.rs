//! F32 Thought timeline: while the model writes, every layer's guess for each next token (logit
//! lens: the residual stream after the layer, through the final norm and the output head) is
//! measured — the top guess, its probability, the probability of the token finally written and
//! the entropy. In 3-D this is a terrain: tokens along x, layers along z, height = how sure that
//! layer already is of the final token; the "thought line" joins, per token, the layer where the
//! answer settled (from there to the top every layer agrees). Columns appear live as tokens are
//! written, the run is recorded (Recordings) and the scene is the view's headset scene.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::model::{softmax_vec, Controls, Record, Trace};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::f3d::{mix, model_name, rgb, scene_spec, short, Stage};
use super::{ActionSpec, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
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
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Column {
    pub id: u32,
    pub text: String,
    /// One per layer output (layer 0 = after the first block), the last is the model's output.
    pub cells: Vec<Cell>,
}

impl Column {
    /// The lowest layer from which every layer's top guess is the final token.
    pub fn settle(&self) -> usize {
        let mut s = self.cells.len();
        for (l, c) in self.cells.iter().enumerate().rev() {
            if c.top != self.id {
                break;
            }
            s = l;
        }
        s.min(self.cells.len().saturating_sub(1))
    }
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
            Cell { top: top as u32, top_text: e.tokenizer.decode(&[top as u32], false), p_top: p[top], p_final: p[id as usize], entropy }
        })
        .collect();
    Column { id, text: e.tokenizer.decode(&[id], false), cells }
}

enum Msg {
    Col(Column),
    Failed(String),
}

pub struct Thought {
    prompt: String,
    tokens: usize,
    cols: Vec<Column>,
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    stage: Stage,
    theme_dark: Option<bool>,
}

impl Default for Thought {
    fn default() -> Self {
        Thought { prompt: "The capital of France is".into(), tokens: 16, cols: Vec::new(), stream: None, error: None, start_next: false, stage: Stage::default(), theme_dark: None }
    }
}

impl Thought {
    fn start(&mut self, e: Arc<Engine>, model: String) {
        self.cols.clear();
        self.error = None;
        let prompt = self.prompt.clone();
        let n = self.tokens.clamp(1, 64);
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let mut ids = e.tokenizer.with_start(e.tokenizer.encode(&prompt));
                    if ids.is_empty() {
                        send(Msg::Failed(tr("The prompt is empty.")));
                        return;
                    }
                    let mut cache = e.model.new_cache();
                    let mut chunk = ids.clone();
                    let layers = e.model.layers();
                    for k in 0..n {
                        if p.cancelled() {
                            break;
                        }
                        p.set(k as f32 / n as f32, trf("Token {} of {}", &[&(k + 1), &n]));
                        let mut trace = Trace::default();
                        let rec = Record { states: true, ..Default::default() };
                        if let Err(x) = e.model.forward(&chunk, &mut cache, &Controls::default(), rec, &mut trace) {
                            send(Msg::Failed(x.to_string()));
                            return;
                        }
                        let col = lens_column(&e, &trace.states, chunk.len());
                        let settle = col.settle();
                        let last = col.cells.last().cloned().unwrap_or_default();
                        crate::recordings::push(SOURCE, &short(&prompt, 40), &model, k, (k + 1) as f32 / n as f32, &col.text, &[("settle layer", settle as f64), ("p(final) at output", last.p_final as f64), ("entropy at output", last.entropy as f64), ("layers", layers as f64)]);
                        let id = col.id;
                        if !send(Msg::Col(col)) {
                            return;
                        }
                        if e.tokenizer.eos.contains(&id) {
                            break;
                        }
                        ids.push(id);
                        chunk = vec![id];
                    }
                    crate::recordings::finish(SOURCE);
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
                Msg::Col(c) => self.cols.push(c),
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
            let settle = c.settle();
            for (l, cell) in c.cells.iter().enumerate() {
                let h = 0.012 + 0.42 * cell.p_final;
                let p = [x0 + k as f32 * dx, h / 2.0, -(l as f32) * dz];
                let colour = if l >= settle { mix(th.sequential(0.35 + 0.65 * cell.p_final), th.selection, 0.25) } else { rgb(th.sequential(0.1 + 0.6 * cell.p_final)) };
                let info = trf("Token {} “{}”, layer {}: top guess “{}” {}%, final token {}%, entropy {} nats", &[&k, &c.text, &(l + 1), &cell.top_text, &format!("{:.1}", cell.p_top * 100.0), &format!("{:.1}", cell.p_final * 100.0), &format!("{:.2}", cell.entropy)]);
                let mut node = Node::cube(format!("c{k}_{l}"), "lens", p, [dx * 0.42, h / 2.0, dz * 0.42], colour).pick(Pick { layer: Some(l), token: Some(k), ..Default::default() }).info(info);
                node.values = vec![cell.p_final, cell.p_top, cell.entropy];
                if l + 1 == layers {
                    node.label = c.text.clone();
                }
                nodes.push(node);
            }
            // The thought line: a glowing bead where this token settled.
            let s = &c.cells[settle.min(c.cells.len() - 1)];
            let bead = Node::sphere(format!("s{k}"), "settle", [x0 + k as f32 * dx, 0.012 + 0.42 * s.p_final + 0.03, -(settle as f32) * dz], 0.018, rgb(th.selection)).pick(Pick { layer: Some(settle), token: Some(k), ..Default::default() }).info(trf("Token “{}” settles at layer {} of {}", &[&c.text, &(settle + 1), &layers]));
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

    fn summary(&self) -> String {
        let mut s = format!("Thought timeline for {:?}: {} tokens written.\n", self.prompt, self.cols.len());
        for (k, c) in self.cols.iter().enumerate() {
            let last = c.cells.last().cloned().unwrap_or_default();
            s += &format!("{k}: {:?} settles at layer {} of {} (p at output {:.1}%, entropy {:.2})\n", c.text, c.settle() + 1, c.cells.len(), last.p_final * 100.0, last.entropy);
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
        self.stream = None;
        self.error = None;
        self.start_next = false;
        self.stage = Stage::default();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary() + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let cols = self
            .cols
            .iter()
            .map(|c| obj! { "token" => c.text.clone(), "id" => c.id as i64, "settle_layer" => c.settle() as i64, "layers" => Json::Array(c.cells.iter().map(|x| obj! { "top" => x.top_text.clone(), "p_top" => x.p_top as f64, "p_final" => x.p_final as f64, "entropy" => x.entropy as f64 }).collect()) })
            .collect();
        obj! { "prompt" => self.prompt.clone(), "columns" => Json::Array(cols) }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("run", mark("Write and trace"), "Write `tokens` tokens greedily after `prompt`; for each, every layer's logit-lens guess (top token, its probability, probability of the final token, entropy) and the layer where the answer settled. Live, recorded.").str("prompt", "The prompt.").int("tokens", "How many tokens to write (1–64, default 16).").long(),
            scene_spec("The 3-D terrain (tokens × layers, height = probability of the final token): select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "run" => {
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    self.prompt = p.to_string();
                }
                if let Some(n) = args.get("tokens").and_then(Json::as_i64) {
                    self.tokens = n.clamp(1, 64) as usize;
                }
                self.start_next = true;
                Some(format!("tracing {} tokens after {:?}", self.tokens, self.prompt))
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
        let t = ui.theme;
        let body = super::header(ui, r, &tr("Thought timeline"), &tr("Every layer's guess for the next word, measured while the model writes (logit lens). Tokens run left to right, layers front to back; a bar's height is how sure that layer already is of the word finally written. The bright beads join the layer where each word settled."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        if std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") && self.cols.is_empty() && self.stream.is_none() && self.error.is_none() {
            self.start_next = true;
        }
        let running = self.stream.is_some();
        let mut y = body.y;
        let bw = super::button_width(ui, &tr("Write and trace"), 130.0);
        crate::components::act::text_field(ui, "run", id("thought-prompt"), ui.at(body, 0.0, (body.w - bw - 12.0).max(120.0), y, 30.0), &mut self.prompt, &tr("Prompt"));
        let asked = std::mem::take(&mut self.start_next);
        if (crate::components::act::button_enabled(ui, "run", ui.at(body, body.w - bw, bw, y, 30.0), &tr("Write and trace"), ButtonKind::Primary, !running) || asked) && !running {
            self.start(engine.clone(), model_name(ctx));
        }
        y += 38.0;
        if let Some(s) = &self.stream {
            let (k, msg) = s.progress.get();
            ui.label(ui.at(body, 0.0, body.w, y, 16.0), &msg, 12.0, Font::Regular, t.ink2);
            ui.progress(ui.at(body, 0.0, body.w, y + 18.0, 4.0), k);
            ui.state.animating = true;
        } else if !self.cols.is_empty() {
            let mean = self.cols.iter().map(|c| c.settle() as f32 + 1.0).sum::<f32>() / self.cols.len() as f32;
            let text: String = self.cols.iter().map(|c| c.text.as_str()).collect();
            ui.label(ui.at(body, 0.0, body.w, y, 16.0), &trf("{} tokens · words settle at layer {} of {} on average · {}", &[&self.cols.len(), &format!("{mean:.1}"), &self.cols[0].cells.len(), &short(&text, 80)]), 12.0, Font::Regular, t.ink2);
        }
        y += 28.0;
        if let Some(e) = &self.error {
            return super::error(ui, ui.at(body, 0.0, body.w, y, 80.0), e);
        }
        let stage = Rect::new(body.x, y, body.w, (body.bottom() - y).max(120.0));
        if self.cols.is_empty() && !running {
            return super::empty(ui, stage, &tr("Nothing traced yet"), &tr("Write a prompt and press Write and trace."));
        }
        let key = format!("{}:{}:{}", self.prompt, self.cols.len(), t.dark);
        if !self.cols.is_empty() && (key != self.stage.s3.key || self.theme_dark != Some(t.dark)) {
            self.theme_dark = Some(t.dark);
            let s = self.build(ui);
            self.stage.set(key, s, ui.input.time);
        }
        self.stage.draw(ui, ctx, stage, &[], running);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settle_is_the_lowest_layer_of_the_agreeing_top() {
        let cell = |top| Cell { top, ..Default::default() };
        let c = Column { id: 7, text: "x".into(), cells: vec![cell(1), cell(7), cell(2), cell(7), cell(7)] };
        assert_eq!(c.settle(), 3);
        let c = Column { id: 7, text: "x".into(), cells: vec![cell(7), cell(7)] };
        assert_eq!(c.settle(), 0);
    }
}
