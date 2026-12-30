//! F31 Concept search + slider: where does a concept live in the model, and what happens when
//! it is turned up or down? Two sets of texts (with the concept / without it) run through the
//! model; per layer the concept direction is the difference of the mean residual streams
//! (averaged over each text's tokens), and the layer's separation is the Fisher ratio of the
//! texts' projections on it (plus how many texts the midpoint threshold sorts right). The search
//! finds the layer where the concept is clearest and the words its direction points to (through
//! the output head). The slider adds strength × direction to the residual stream after that
//! layer at every position and re-writes a test prompt live.
//!
//! In 3-D: a tower, one floor per layer; every text is a bead placed by its projection on the
//! concept direction (x) and on the strongest other direction (z, power iteration), coloured by
//! set; the floor of the chosen layer glows and a marker shows the slider's push.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::model::{Controls, Record, Trace};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui};

use super::f3d::{mix, model_name, rgb, scene_spec, short, Stage};
use super::{ActionSpec, View};
use crate::jobs::{Job, Stream};
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

const SOURCE: &str = "Concept search";

pub const POS: &str = "What a wonderful, happy day this has been!
I love this beautiful song, it makes me smile.
The children laughed with joy at the party.
We won the championship and everyone celebrated.
This is the best meal I have ever had, delicious!
She was thrilled and grateful for the lovely gift.";
pub const NEG: &str = "What a terrible, miserable day this has been.
I hate this awful song, it makes me sad.
The children cried in fear during the storm.
We lost the final and everyone was heartbroken.
This is the worst meal I have ever had, disgusting.
She was furious and bitter about the cruel insult.";

/// Mean residual stream over a text's tokens (the first left out), per layer output (layer 0 =
/// after block 0).
pub fn mean_states(e: &Engine, text: &str) -> Result<Vec<Vec<f32>>, String> {
    let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
    let ids: Vec<u32> = ids.into_iter().take(128).collect();
    if ids.is_empty() {
        return Err(tr("A text is empty."));
    }
    let d = e.model.hidden;
    let mut cache = e.model.new_cache();
    let mut tr_ = Trace::default();
    e.model.forward(&ids, &mut cache, &Controls::default(), Record { states: true, ..Default::default() }, &mut tr_).map_err(|x| x.to_string())?;
    let t = ids.len();
    // The first position is the attention sink (a few huge channels in many models): left out
    // of the mean when there is anything else.
    let from = usize::from(t > 1);
    let k = (t - from) as f32;
    Ok(tr_
        .states
        .iter()
        .skip(1)
        .map(|s| {
            let mut m = vec![0f32; d];
            for row in s.chunks(d).take(t).skip(from) {
                m.iter_mut().zip(row).for_each(|(a, b)| *a += b / k);
            }
            m
        })
        .collect())
}

/// One layer's concept measurement.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Floor {
    /// Mean(with) − mean(without).
    pub dir: Vec<f32>,
    pub norm: f32,
    /// (μ₊ − μ₋)² / (σ₊² + σ₋²) of the projections on the unit direction.
    pub fisher: f32,
    /// Texts the midpoint threshold sorts right, of all.
    pub correct: usize,
    /// Per text: projection on the unit direction and on the second axis.
    pub xy: Vec<(f32, f32)>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Measure one layer from the texts' mean states (`pos` first, then `neg`).
///
/// Fisher separation and classification accuracy are computed with Leave-One-Out
/// cross-validation (when each class has at least 2 texts) so high-dimensional
/// residual streams (`d >> n`) cannot inflate separation by in-sample overfitting.
/// The returned `dir`, `norm`, and `xy` use the full sample for 3-D display and steering.
pub fn floor(states: &[&[f32]], n_pos: usize) -> Floor {
    let d = states.first().map_or(0, |s| s.len());
    let n_total = states.len();
    let n_pos = n_pos.min(n_total);
    let n_neg = n_total - n_pos;
    let sum_range = |r: std::ops::Range<usize>| {
        let mut s = vec![0f32; d];
        for row in &states[r] {
            s.iter_mut().zip(row.iter()).for_each(|(a, b)| *a += *b);
        }
        s
    };
    let sum_pos = sum_range(0..n_pos);
    let sum_neg = sum_range(n_pos..n_total);
    let inv_pos = 1.0 / n_pos.max(1) as f32;
    let inv_neg = 1.0 / n_neg.max(1) as f32;
    let mp: Vec<f32> = sum_pos.iter().map(|v| v * inv_pos).collect();
    let mn: Vec<f32> = sum_neg.iter().map(|v| v * inv_neg).collect();
    let dir: Vec<f32> = mp.iter().zip(&mn).map(|(a, b)| a - b).collect();
    let norm = dot(&dir, &dir).sqrt().max(1e-12);
    let unit: Vec<f32> = dir.iter().map(|v| v / norm).collect();
    let proj_full: Vec<f32> = states.iter().map(|s| dot(s, &unit)).collect();
    let stats = |p: &[f32]| {
        let m = p.iter().sum::<f32>() / p.len().max(1) as f32;
        (m, p.iter().map(|x| (x - m).powi(2)).sum::<f32>() / p.len().max(1) as f32)
    };
    let (a_full, _) = stats(&proj_full[..n_pos]);
    let (b_full, _) = stats(&proj_full[n_pos..]);
    let mid_full = (a_full + b_full) / 2.0;

    // Leave-One-Out cross-validated Fisher separation and midpoint accuracy.
    let (fisher, correct) = if n_pos >= 2 && n_neg >= 2 {
        let mut loo_proj = Vec::with_capacity(n_total);
        let mut correct = 0usize;
        let inv_pos_loo = 1.0 / (n_pos - 1) as f32;
        let inv_neg_loo = 1.0 / (n_neg - 1) as f32;
        let mut dir_i = vec![0f32; d];
        for (i, s_i) in states.iter().enumerate() {
            let is_pos = i < n_pos;
            let mut norm_sq = 0.0f32;
            if is_pos {
                for j in 0..d {
                    let mp_j = (sum_pos[j] - s_i[j]) * inv_pos_loo;
                    let dj = mp_j - mn[j];
                    dir_i[j] = dj;
                    norm_sq += dj * dj;
                }
            } else {
                for j in 0..d {
                    let mn_j = (sum_neg[j] - s_i[j]) * inv_neg_loo;
                    let dj = mp[j] - mn_j;
                    dir_i[j] = dj;
                    norm_sq += dj * dj;
                }
            }
            let inv_n = 1.0 / norm_sq.sqrt().max(1e-12);
            let mut p_i = 0.0f32;
            let mut mid_i = 0.0f32;
            if is_pos {
                for j in 0..d {
                    let u = dir_i[j] * inv_n;
                    let mp_j = (sum_pos[j] - s_i[j]) * inv_pos_loo;
                    p_i += s_i[j] * u;
                    mid_i += 0.5 * (mp_j + mn[j]) * u;
                }
            } else {
                for j in 0..d {
                    let u = dir_i[j] * inv_n;
                    let mn_j = (sum_neg[j] - s_i[j]) * inv_neg_loo;
                    p_i += s_i[j] * u;
                    mid_i += 0.5 * (mp[j] + mn_j) * u;
                }
            }
            if is_pos == (p_i > mid_i) {
                correct += 1;
            }
            loo_proj.push(p_i);
        }
        let ((la, lva), (lb, lvb)) = (stats(&loo_proj[..n_pos]), stats(&loo_proj[n_pos..]));
        // Signed Fisher: if LOO means invert (la <= lb), separation is 0 rather than inflated by (-x)^2.
        let diff = (la - lb).max(0.0);
        (diff * diff / (lva + lvb).max(1e-12), correct)
    } else {
        let ((a, va), (b, vb)) = (stats(&proj_full[..n_pos]), stats(&proj_full[n_pos..]));
        let fisher = (a - b).powi(2) / (va + vb).max(1e-12);
        let correct = proj_full.iter().enumerate().filter(|(i, p)| (*i < n_pos) == (**p > mid_full)).count();
        (fisher, correct)
    };

    // Second axis: the strongest direction of the centred states with the concept removed.
    let inv_all = 1.0 / n_total.max(1) as f32;
    let all: Vec<f32> = sum_pos.iter().zip(&sum_neg).map(|(a, b)| (a + b) * inv_all).collect();
    let rest: Vec<Vec<f32>> = states
        .iter()
        .map(|s| {
            let c: Vec<f32> = s.iter().zip(&all).map(|(x, m)| x - m).collect();
            let k = dot(&c, &unit);
            c.iter().zip(&unit).map(|(x, u)| x - k * u).collect()
        })
        .collect();
    let mut v: Vec<f32> = (0..d).map(|i| ((i * 7919 % 97) as f32 / 97.0) - 0.5).collect();
    for _ in 0..12 {
        let mut nv = vec![0f32; d];
        for r in &rest {
            let k = dot(r, &v);
            nv.iter_mut().zip(r).for_each(|(a, b)| *a += k * b);
        }
        let l = dot(&nv, &nv).sqrt().max(1e-12);
        v = nv.iter().map(|x| x / l).collect();
    }
    let xy = states.iter().zip(&rest).map(|(s, r)| (dot(s, &unit) - mid_full, dot(r, &v))).collect();
    Floor { dir, norm, fisher, correct, xy }
}

fn direction_words(e: &Engine, f: &Floor) -> (Vec<(String, f32)>, Vec<(String, f32)>) {
    let unit: Vec<f32> = f.dir.iter().map(|v| v / f.norm.max(1e-12)).collect();
    let logits = e.model.logits(&unit, 1);
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let w = |i: &usize| (e.tokenizer.decode(&[*i as u32], false), logits[*i]);
    let up = idx.iter().take(10).map(w).collect();
    let down = idx.iter().rev().take(10).map(w).collect();
    (up, down)
}

enum Msg {
    Floors(Vec<Floor>, usize, usize, Vec<(String, f32)>, Vec<(String, f32)>),
    Progress(usize),
    Text(f32, String),
    Failed(String),
}

pub struct Concept {
    pos: String,
    neg: String,
    test: String,
    strength: f32,
    /// Chosen layer (None = the best).
    layer: Option<usize>,
    /// Number of positive texts captured when `floors` was computed (independent of later edits).
    n_pos: usize,
    floors: Vec<Floor>,
    words_layer: Option<usize>,
    words_up: Vec<(String, f32)>,
    words_down: Vec<(String, f32)>,
    words_job: Option<Job<(usize, Vec<(String, f32)>, Vec<(String, f32)>)>>,
    texts_done: usize,
    /// (strength, text) of the slider runs, newest last.
    written: Vec<(f32, String)>,
    search: Option<Stream<Msg>>,
    writer: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    write_next: bool,
    applied: f32,
    stage: Stage,
}

impl Default for Concept {
    fn default() -> Self {
        Concept { pos: POS.into(), neg: NEG.into(), test: "Today I went to the market and".into(), strength: 0.0, layer: None, n_pos: 0, floors: Vec::new(), words_layer: None, words_up: Vec::new(), words_down: Vec::new(), words_job: None, texts_done: 0, written: Vec::new(), search: None, writer: None, error: None, start_next: false, write_next: false, applied: f32::NAN, stage: Stage::default() }
    }
}

fn lines(s: &str) -> Vec<String> {
    s.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect()
}

/// Greedy continuation with an optional steering vector added after `layer`.
pub fn write_steered(e: &Engine, prompt: &str, layer: usize, dir: &[f32], strength: f32, n: usize, on: &mut dyn FnMut(&str) -> bool) -> Result<String, String> {
    let mut ids = e.tokenizer.with_start(e.tokenizer.encode(prompt));
    if ids.is_empty() {
        return Err(tr("The prompt is empty."));
    }
    let c = if strength != 0.0 { Controls { steering: vec![(layer, dir.to_vec(), strength)], ..Default::default() } } else { Controls::default() };
    let mut cache = e.model.new_cache();
    let mut chunk = ids.clone();
    let start = ids.len();
    for _ in 0..n {
        let mut tr_ = Trace::default();
        let lg = e.model.forward(&chunk, &mut cache, &c, Record::default(), &mut tr_).map_err(|x| x.to_string())?;
        let v = e.model.vocab;
        let last = &lg[(chunk.len() - 1) * v..chunk.len() * v];
        let tok = (0..v).max_by(|a, b| last[*a].total_cmp(&last[*b])).unwrap_or(0) as u32;
        if e.tokenizer.eos.contains(&tok) {
            break;
        }
        ids.push(tok);
        chunk = vec![tok];
        if !on(&e.tokenizer.decode(&ids[start..], true)) {
            break;
        }
    }
    Ok(e.tokenizer.decode(&ids[start..], true))
}

impl Concept {
    fn best(&self) -> Option<usize> {
        (0..self.floors.len()).max_by(|a, b| self.floors[*a].fisher.total_cmp(&self.floors[*b].fisher))
    }
    fn chosen(&self) -> Option<usize> {
        self.layer.filter(|l| *l < self.floors.len()).or_else(|| self.best())
    }

    fn start(&mut self, e: Arc<Engine>, model: String) {
        self.error = None;
        self.floors.clear();
        self.written.clear();
        self.texts_done = 0;
        let (pos, neg) = (lines(&self.pos), lines(&self.neg));
        if pos.is_empty() || neg.is_empty() {
            self.error = Some(tr("Give at least one text with the concept and one without."));
            return;
        }
        self.search = Some(
            Stream::spawn_model(
                move |send, p| {
                    let texts: Vec<&String> = pos.iter().chain(&neg).collect();
                    let mut states = Vec::new();
                    for (i, t) in texts.iter().enumerate() {
                        if p.cancelled() {
                            return;
                        }
                        p.set(i as f32 / texts.len() as f32, trf("Reading text {} of {}", &[&(i + 1), &texts.len()]));
                        match mean_states(&e, t) {
                            Ok(s) => states.push(s),
                            Err(x) => {
                                send(Msg::Failed(x));
                                return;
                            }
                        }
                        send(Msg::Progress(i + 1));
                    }
                    let layers = states[0].len();
                    let floors: Vec<Floor> = (0..layers).map(|l| floor(&states.iter().map(|s| &s[l][..]).collect::<Vec<_>>(), pos.len())).collect();
                    for (l, f) in floors.iter().enumerate() {
                        crate::recordings::push(SOURCE, &tr("Concept search"), &model, l, (l + 1) as f32 / layers as f32, &format!("layer {}", l + 1), &[("fisher separation", f.fisher as f64), ("direction norm", f.norm as f64), ("texts sorted right", f.correct as f64)]);
                    }
                    crate::recordings::finish(SOURCE);
                    let best = (0..layers).max_by(|a, b| floors[*a].fisher.total_cmp(&floors[*b].fisher)).unwrap_or(0);
                    let (up, down) = direction_words(&e, &floors[best]);
                    let mut rec = crate::results::Record::new("concept-search", &model, &format!("best layer {}", best + 1), vec![("best layer".into(), best as f64), ("fisher".into(), floors[best].fisher as f64)]);
                    rec.detail = obj! { "fisher" => Json::Array(floors.iter().map(|f| Json::from(f.fisher as f64)).collect()) };
                    crate::results::append(&rec);
                    send(Msg::Floors(floors, pos.len(), best, up, down));
                },
                Msg::Failed,
            )
            .named(&tr("Concept search")),
        );
    }

    fn refresh_words(&mut self, e: Arc<Engine>, layer: usize) {
        let Some(floor) = self.floors.get(layer).cloned() else { return };
        self.words_layer = Some(layer);
        self.words_job = Some(
            Job::spawn_model(move |_| {
                let (up, down) = direction_words(&e, &floor);
                Ok((layer, up, down))
            })
            .named(&tr("Concept words")),
        );
    }

    fn write(&mut self, e: Arc<Engine>) {
        let Some(l) = self.chosen() else { return };
        if let Some(w) = self.writer.take() {
            w.progress.cancel();
        }
        let dir = self.floors[l].dir.clone();
        let (prompt, s) = (self.test.clone(), self.strength);
        self.applied = s;
        self.written.push((s, String::new()));
        if self.written.len() > 6 {
            self.written.remove(0);
        }
        self.writer = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.0, trf("Writing with strength {}", &[&format!("{s:+.1}")]));
                    let r = write_steered(&e, &prompt, l, &dir, s, 24, &mut |t| !p.cancelled() && send(Msg::Text(s, t.to_string())));
                    if let Err(x) = r {
                        send(Msg::Failed(x));
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Concept slider")),
        );
    }

    fn pump(&mut self) {
        let finished_words = if let Some(job) = self.words_job.as_mut() {
            job.done().cloned()
        } else {
            None
        };
        if let Some(res) = finished_words {
            self.words_job = None;
            if let Ok((layer, up, down)) = res {
                if self.chosen() == Some(layer) {
                    self.words_layer = Some(layer);
                    self.words_up = up;
                    self.words_down = down;
                }
            }
        }
        for slot in [&mut self.search, &mut self.writer] {
            let Some(s) = slot.as_mut() else { continue };
            let open = s.pump();
            for m in std::mem::take(&mut s.items) {
                match m {
                    Msg::Floors(f, n_pos, best, u, d) => {
                        self.floors = f;
                        self.n_pos = n_pos;
                        self.words_layer = Some(best);
                        self.words_up = u;
                        self.words_down = d;
                        self.words_job = None;
                        self.write_next = true;
                    }
                    Msg::Progress(k) => self.texts_done = k,
                    Msg::Text(s, t) => {
                        if let Some(last) = self.written.iter_mut().rev().find(|w| w.0 == s) {
                            last.1 = t;
                        }
                    }
                    Msg::Failed(e) => self.error = Some(e),
                }
            }
            if !open {
                *slot = None;
            }
        }
    }

    fn build(&self, ui: &Ui) -> Scene {
        let th = ui.theme;
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let n_pos = self.n_pos;
        let chosen = self.chosen();
        let layers = self.floors.len().max(1);
        let dy = (1.6 / layers as f32).min(0.08);
        let fmax = self.floors.iter().map(|f| f.fisher).fold(1e-6, f32::max);
        for (l, f) in self.floors.iter().enumerate() {
            let y = l as f32 * dy;
            let sx = f.xy.iter().map(|p| p.0.abs()).fold(1e-6, f32::max);
            let sz = f.xy.iter().map(|p| p.1.abs()).fold(1e-6, f32::max);
            for (i, (x, z)) in f.xy.iter().enumerate() {
                let c = if i < n_pos { th.palette[0] } else { th.palette[1] };
                let id = format!("t{l}_{i}");
                nodes.push(Node::sphere(id.clone(), "text", [0.6 * x / sx, y, 0.35 * z / sz], 0.011, rgb(c)).alpha(if Some(l) == chosen { 1.0 } else { 0.7 }).pick(Pick { layer: Some(l), unit: Some(i), ..Default::default() }).info(trf("Layer {}, text {} ({}): projection {}", &[&(l + 1), &(i + 1), &if i < n_pos { tr("with the concept") } else { tr("without") }, &format!("{x:+.3}")])));
                if l > 0 {
                    edges.push(Edge::new(format!("r{l}_{i}"), format!("t{}_{i}", l - 1), id, 0.12, mix(c, th.page, 0.4)));
                }
            }
            let v = f.fisher / fmax;
            let mut bar = Node::cube(format!("f{l}"), "layer", [-0.85 - 0.15 * v, y, 0.0], [0.15 * v + 0.004, dy * 0.32, 0.02], if Some(l) == chosen { rgb(th.selection) } else { rgb(th.sequential(0.2 + 0.7 * v)) }).pick(Pick { layer: Some(l), ..Default::default() }).info(trf("Layer {}: separation {} (Fisher), {} of {} texts sorted right, direction length {}", &[&(l + 1), &format!("{:.2}", f.fisher), &f.correct, &f.xy.len(), &format!("{:.2}", f.norm)]));
            if Some(l) == chosen || l % 4 == 0 {
                bar.label = trf("layer {}", &[&(l + 1)]);
            }
            nodes.push(bar);
        }
        if let Some(l) = chosen {
            let y = l as f32 * dy;
            let f = &self.floors[l];
            let sx = f.xy.iter().map(|p| p.0.abs()).fold(1e-6, f32::max);
            // The slider's push, in the floor's units: strength × |direction| along x.
            let push = (self.strength * f.norm / sx * 0.6 * 0.5).clamp(-1.2, 1.2);
            nodes.push(Node::sphere("push", "marker", [push, y + 0.03, 0.0], 0.03, rgb(th.selection)).label(trf("strength {}", &[&format!("{:+.1}", self.strength)])).pick(Pick { layer: Some(l), ..Default::default() }));
            nodes.push(Node::sphere("axis-", "marker", [-0.7, y, 0.0], 0.006, rgb(th.palette[1])));
            nodes.push(Node::sphere("axis+", "marker", [0.7, y, 0.0], 0.006, rgb(th.palette[0])));
            edges.push(Edge::new("axis", "axis-", "axis+", 0.5, rgb(th.selection)));
        }
        Scene { source: SOURCE.into(), style: "concept".into(), title: tr("Concept search"), family: "text".into(), nodes, edges, timeline: None }
    }

    fn summary(&self) -> String {
        let (n_pos, n_neg) = if let Some(first) = self.floors.first() {
            (self.n_pos, first.xy.len().saturating_sub(self.n_pos))
        } else {
            (lines(&self.pos).len(), lines(&self.neg).len())
        };
        let mut s = format!("Concept search: {n_pos} texts with, {n_neg} without.\n");
        if let Some(b) = self.best() {
            s += &format!("Best layer {} (Fisher {:.2}, {} of {} sorted right). Chosen layer {}.\n", b + 1, self.floors[b].fisher, self.floors[b].correct, self.floors[b].xy.len(), self.chosen().map_or(0, |l| l + 1));
            s += &format!("Per layer Fisher: {}\n", self.floors.iter().map(|f| format!("{:.2}", f.fisher)).collect::<Vec<_>>().join(" "));
            s += &format!("Direction points to: {}\nAway from: {}\n", self.words_up.iter().map(|(w, _)| format!("{w:?}")).collect::<Vec<_>>().join(", "), self.words_down.iter().map(|(w, _)| format!("{w:?}")).collect::<Vec<_>>().join(", "));
        }
        for (st, t) in &self.written {
            s += &format!("strength {st:+.1}: {t:?}\n");
        }
        s
    }
}

impl View for Concept {
    fn name(&self) -> &'static str {
        mark("Concept search")
    }
    fn group(&self) -> &'static str {
        "Look inside"
    }
    fn hint(&self) -> &'static str {
        mark("Find where a concept lives in the model and turn it up or down with a slider, in 3-D")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.search.is_some() || self.writer.is_some() || self.words_job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn reset(&mut self) {
        self.layer = None;
        self.n_pos = 0;
        self.floors.clear();
        self.words_layer = None;
        self.words_up.clear();
        self.words_down.clear();
        self.words_job = None;
        self.texts_done = 0;
        self.written.clear();
        self.search = None;
        self.writer = None;
        self.error = None;
        self.start_next = false;
        self.write_next = false;
        self.applied = f32::NAN;
        self.stage = Stage::default();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary() + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! {
            "best_layer" => self.best().map(|l| l as i64),
            "layer" => self.chosen().map(|l| l as i64),
            "strength" => self.strength as f64,
            "layers" => Json::Array(self.floors.iter().map(|f| obj! { "fisher" => f.fisher as f64, "correct" => f.correct, "norm" => f.norm as f64 }).collect()),
            "points_to" => Json::Array(self.words_up.iter().map(|(w, _)| Json::from(w.clone())).collect()),
            "away_from" => Json::Array(self.words_down.iter().map(|(w, _)| Json::from(w.clone())).collect()),
            "written" => Json::Array(self.written.iter().map(|(s, t)| obj! { "strength" => *s as f64, "text" => t.clone() }).collect()),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("search", mark("Search the concept"), "Run the texts with the concept (`with`, one per line) and without it (`without`) through the model; per layer the concept direction (difference of mean residual streams), its Fisher separation and how many texts it sorts right; the best layer and the words the direction points to. Then writes the test prompt at the current strength. Live, recorded.")
                .str("with", "Texts with the concept, one per line.")
                .str("without", "Texts without it, one per line.")
                .str("test", "Prompt the slider re-writes.")
                .long(),
            ActionSpec::new("slide", mark("Set the concept strength"), "Add strength × the concept direction after the chosen layer (default the best one) at every position and re-write the test prompt (24 greedy tokens). 0 = the model as it is.").num("strength", "From −8 to 8.").req().int("layer", "Layer (0-based); omit for the best one.").long(),
            scene_spec("The concept tower (one floor per layer, texts placed by their projection): select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "search" => {
                for (k, slot) in [("with", &mut self.pos), ("without", &mut self.neg), ("test", &mut self.test)] {
                    if let Some(v) = args.get(k).and_then(Json::as_str) {
                        *slot = v.to_string();
                    }
                }
                self.start_next = true;
                Some("searching".into())
            }
            "slide" => {
                if let Some(s) = args.get("strength").and_then(Json::as_f64) {
                    self.strength = (s as f32).clamp(-8.0, 8.0);
                }
                if let Some(l) = args.get("layer").and_then(Json::as_i64) {
                    self.layer = Some(l.max(0) as usize);
                }
                if self.floors.is_empty() {
                    self.start_next = true;
                } else {
                    self.write_next = true;
                }
                Some(format!("strength {:+.1}", self.strength))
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
        let body = crate::components::waiting::header(ui, r, &tr("Concept search"), &tr("Write texts with a concept and texts without it. The model reads both; on every layer the difference of their mean residual streams is the concept's direction. The tower shows each text's position along it, layer by layer; the slider adds the direction (or takes it away) after the clearest layer and the test prompt is written again."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        if std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") && self.floors.is_empty() && self.search.is_none() && self.error.is_none() {
            self.start_next = true;
            if let Ok(s) = std::env::var("MODELDIVE_CONCEPT_STRENGTH") {
                self.strength = s.parse().unwrap_or(0.0);
            }
        }
        let searching = self.search.is_some();
        let (side, main) = ui.lead(body, 300.0f32.min(body.w * 0.36));
        let main = main.pad(12.0, 0.0, 0.0, 0.0);
        let mut y = side.y;
        let h = 92.0f32.min(((side.h - 300.0) / 2.0).max(50.0));
        crate::components::act::text_area(ui, "search", id("concept-pos"), ui.at(side, 0.0, side.w, y, h), &mut self.pos, &tr("Texts with the concept, one per line"));
        y += h + 6.0;
        crate::components::act::text_area(ui, "search", id("concept-neg"), ui.at(side, 0.0, side.w, y, h), &mut self.neg, &tr("Texts without it, one per line"));
        y += h + 6.0;
        crate::components::act::text_field(ui, "search", id("concept-test"), ui.at(side, 0.0, side.w, y, 30.0), &mut self.test, &tr("Test prompt"));
        y += 38.0;
        let asked = std::mem::take(&mut self.start_next);
        if (crate::components::act::button_enabled(ui, "search", ui.at(side, 0.0, side.w, y, 30.0), &tr("Search the concept"), crate::components::waiting::beside(self.error.is_none() && self.floors.is_empty()), !searching) || asked) && !searching {
            self.start(engine.clone(), model_name(ctx));
        }
        y += 40.0;
        ui.label(ui.at(side, 0.0, side.w, y, 16.0), &trf("Strength {}", &[&format!("{:+.1}", self.strength)]), 12.0, Font::Bold, t.ink2);
        y += 20.0;
        crate::components::act::slider(ui, "slide", id("concept-strength"), ui.at(side, 0.0, side.w, y, 22.0), &mut self.strength, -8.0, 8.0);
        y += 30.0;
        // Refresh promoted/suppressed words whenever the chosen layer changes.
        if let Some(l) = self.chosen() {
            if self.words_layer != Some(l) && self.search.is_none() {
                self.refresh_words(engine.clone(), l);
            }
        }
        // Re-write when the slider settles on a new value.
        if !self.floors.is_empty() && !ui.input.down && self.strength != self.applied && self.writer.is_none() {
            self.write_next = true;
        }
        if std::mem::take(&mut self.write_next) && !self.floors.is_empty() {
            self.write(engine.clone());
        }
        if let Some(s) = self.search.as_ref().or(self.writer.as_ref()) {
            let (k, msg) = s.progress.get();
            ui.label(ui.at(side, 0.0, side.w, y, 16.0), &msg, 12.0, Font::Regular, t.ink2);
            ui.progress(ui.at(side, 0.0, side.w, y + 18.0, 4.0), k);
            ui.state.animating = true;
            y += 28.0;
        }
        if let Some(b) = self.best() {
            let l = self.chosen().unwrap_or(b);
            let mut out = vec![{
                let f = &self.floors[b];
                // Half right is what a coin gives: say plainly that nothing was found.
                if f.correct * 4 < f.xy.len() * 3 {
                    trf("No clear direction: the best layer, {}, sorts {} of {} texts, and a coin sorts half.", &[&(b + 1), &f.correct, &f.xy.len()])
                } else {
                    trf("Clearest at layer {}: {} of {} texts sorted right, separation {}", &[&(b + 1), &f.correct, &f.xy.len(), &format!("{:.1}", f.fisher)])
                }
            }, trf("Points to: {}", &[&self.words_up.iter().take(6).map(|(w, _)| w.trim().to_string()).collect::<Vec<_>>().join(" · ")]), trf("Slider acts after layer {}", &[&(l + 1)])];
            for (s, text) in self.written.iter().rev().take(3) {
                out.push(format!("{s:+.1}: {}", short(text, 60)));
            }
            for line in out {
                if y + 18.0 > side.bottom() {
                    break;
                }
                y += ui.paragraph(ui.at(side, 0.0, side.w, y, side.bottom() - y), &line, 11.5, Font::Regular, t.ink) + 4.0;
            }
        }
        if let Some(e) = &self.error {
            return super::error(ui, main, e);
        }
        if self.floors.is_empty() {
            if searching {
                return crate::components::waiting::working(ui, main, crate::components::waiting::Ghost::Apart, engine.model.layers(), &trf("Reading text {} of {}", &[&self.texts_done, &(lines(&self.pos).len() + lines(&self.neg).len())]), -1.0);
            }
            self.start_next |= crate::components::waiting::stage(ui, main, crate::components::waiting::Ghost::Apart, engine.model.layers(), &tr(self.hint()), "search", &tr("Search the concept"));
            return;
        }
        let key = format!("{}:{:?}:{:.2}:{}", self.floors.len(), self.chosen(), self.strength, t.dark);
        if key != self.stage.s3.key {
            let s = self.build(ui);
            self.stage.set(key, s, ui.input.time);
        }
        self.stage.draw(ui, ctx, main, &[], self.busy());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_separates_two_clusters() {
        let a: Vec<Vec<f32>> = (0..4).map(|i| vec![1.0 + 0.01 * i as f32, 0.0, 0.1 * i as f32]).collect();
        let b: Vec<Vec<f32>> = (0..4).map(|i| vec![-1.0 - 0.01 * i as f32, 0.0, 0.1 * i as f32]).collect();
        let all: Vec<&[f32]> = a.iter().chain(&b).map(|v| &v[..]).collect();
        let f = floor(&all, 4);
        assert_eq!(f.correct, 8);
        assert!(f.fisher > 1000.0);
        assert!((f.dir[0] - 2.03).abs() < 1e-4 && f.dir[2].abs() < 1e-6);
    }

    #[test]
    fn floor_loo_avoids_high_dim_overfit() {
        // 8 mutually orthogonal unit basis vectors split arbitrarily 4 vs 4:
        // in-sample mean-difference gets 100% accuracy and huge Fisher, whereas LOO must NOT.
        let vecs: Vec<Vec<f32>> = (0..8)
            .map(|i| {
                let mut v = vec![0.0f32; 64];
                v[i] = 1.0;
                v
            })
            .collect();
        let all: Vec<&[f32]> = vecs.iter().map(|v| &v[..]).collect();
        let f = floor(&all, 4);
        assert_eq!(f.correct, 0, "orthogonal vectors have zero out-of-sample separation");
        assert!(f.fisher < 1e-6, "LOO Fisher must not inflate on noise: got {}", f.fisher);
    }
}
