//! F30 Neuron biographies: one MLP neuron's life story from real runs. Over a corpus (built-in
//! varied texts or the user's), the neuron's exact activation act(gate·x)·(up·x) at every token
//! (from the recorded residual stream, the layer's attention output and its MLP norm); its
//! strongest contexts, its activation distribution, the words its output weights push up and
//! down (the down-projection column through the output head, direct logit effect) and what
//! happens to the next word when it is driven harder (a real re-run with the neuron raised).
//! When no neuron is given the layer's most active one over the corpus is chosen.
//!
//! In 3-D: the layer's strongest neurons as a disc of beads (coloured by their peak), the chosen
//! neuron in the middle, its top contexts on a ring above (height and ribbon width = activation),
//! the words it promotes above and suppresses below, and the distribution as a bar panel.
//! Contexts arrive live; the run is recorded; the scene is the view's headset scene.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::model::{softmax_vec, Controls, FeedForward, Model, Record, Trace};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui};

use super::f3d::{mix, model_name, rgb, scene_spec, short, Stage};
use super::{ActionSpec, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

const SOURCE: &str = "Neuron biographies";

pub const CORPUS: &str = "The cat sat on the warm windowsill and watched the birds.
In 1969, astronauts landed on the Moon for the first time.
def add(a, b):\\n    return a + b
The stock market fell sharply after the bank raised interest rates.
She whispered a quiet prayer before the long journey home.
Water boils at 100 degrees Celsius at sea level.
Paris is the capital of France, and Berlin is the capital of Germany.
The recipe needs two cups of flour, three eggs and a pinch of salt.
He scored the winning goal in the final minute of the match.
Photosynthesis turns sunlight, water and carbon dioxide into sugar.
I can't believe how happy I am today!
The court ruled that the contract was invalid.
for i in range(10):\\n    print(i * i)
The violin played a slow, sad melody in the empty hall.
Rain is expected tomorrow across the northern regions.
Thank you so much for your help with the project.";

/// Every MLP intermediate neuron of `layer` at every token: act(gate·y)·(up·y) with
/// y = ff_norm(h + post_attn_norm(attn)), from `states[layer]` (the block's input) and
/// `attention_out[layer]`. Dense, sequential blocks only.
pub fn layer_neurons(m: &Model, layer: usize, states: &[Vec<f32>], attn_out: &[Vec<f32>], t: usize) -> Result<(Vec<f32>, usize), String> {
    let b = m.blocks.get(layer).ok_or_else(|| tr("No such layer."))?;
    let FeedForward::Dense(e) = &b.feed_forward else { return Err(tr("This layer has no dense MLP (mixture of experts or none).")) };
    if b.parallel || b.gemma_experts.is_some() || b.per_layer.is_some() {
        return Err(tr("This architecture's MLP input is not reconstructed here (parallel or per-layer blocks)."));
    }
    let d = m.hidden;
    let (h, a) = (states.get(layer).ok_or("states")?, attn_out.get(layer).ok_or("attention")?);
    let mut attn = a.clone();
    if let Some(n) = &b.post_attn_norm {
        n.apply(&mut attn, d);
    }
    let mut y: Vec<f32> = h.iter().zip(&attn).map(|(x, z)| x + m.residual_scale * z).collect();
    if let Some(n) = &b.ff_norm {
        n.apply(&mut y, d);
    }
    let up = e.up.forward(&y, t);
    let inner = match &e.gate {
        Some(g) => g.forward(&y, t).iter().zip(&up).map(|(&g, &u)| m.activation.apply(g) * u).collect(),
        None => up.iter().map(|&u| m.activation.apply(u)).collect(),
    };
    Ok((inner, e.up.rows))
}

/// A context where the neuron fired: text index, token index, activation, the text around it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hit {
    pub text: usize,
    pub token: usize,
    pub act: f32,
    pub before: String,
    pub word: String,
    pub after: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bio {
    pub layer: usize,
    pub neuron: usize,
    pub width: usize,
    pub hits: Vec<Hit>,
    /// Every activation over the corpus (one per token).
    pub acts: Vec<f32>,
    /// Peak |activation| of every neuron of the layer (the disc).
    pub peaks: Vec<f32>,
    pub promotes: Vec<(String, f32)>,
    pub suppresses: Vec<(String, f32)>,
    /// Next-word top 5 before and after raising the neuron, and by how much it was raised.
    pub steer: Option<(Vec<(String, f32)>, Vec<(String, f32)>, f32)>,
}

impl Bio {
    pub fn histogram(&self, bins: usize) -> (Vec<f32>, f32, f32) {
        let lo = self.acts.iter().copied().fold(f32::MAX, f32::min);
        let hi = self.acts.iter().copied().fold(f32::MIN, f32::max);
        let mut h = vec![0f32; bins];
        if self.acts.is_empty() || hi <= lo {
            return (h, lo, hi);
        }
        for &a in &self.acts {
            h[(((a - lo) / (hi - lo)) * bins as f32).min(bins as f32 - 1.0) as usize] += 1.0;
        }
        (h, lo, hi)
    }
}

enum Msg {
    Peaks(usize, Vec<f32>),
    Bio(Box<Bio>),
    Failed(String),
}

pub struct BioView {
    layer: usize,
    neuron: String,
    corpus: String,
    probe: String,
    bio: Option<Bio>,
    peaks_live: Vec<f32>,
    texts_done: usize,
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    stage: Stage,
}


impl Default for BioView {
    fn default() -> Self {
        BioView { layer: usize::MAX, neuron: String::new(), corpus: CORPUS.into(), probe: "My favourite thing is".into(), bio: None, peaks_live: Vec::new(), texts_done: 0, stream: None, error: None, start_next: false, stage: Stage::default() }
    }
}

fn top_tokens(e: &Engine, v: &[f32], k: usize, largest: bool) -> Vec<(String, f32)> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    if largest {
        idx.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
    } else {
        idx.sort_by(|a, b| v[*a].total_cmp(&v[*b]));
    }
    idx.into_iter().take(k).map(|i| (e.tokenizer.decode(&[i as u32], false), v[i])).collect()
}

/// Linearized direct logit effect of a residual-stream direction `dir`:
/// applies the model's `final_norm` linear gain (and LayerNorm centering, if applicable)
/// before unembedding through `head` (or tied `embed`) with `logit_scale` and `final_softcap`.
pub(crate) fn direct_logit_effect(m: &Model, dir: &[f32]) -> Vec<f32> {
    let mut x = dir.to_vec();
    if let Some(norm) = &m.final_norm {
        if norm.kind == modeldive_engine::ops::NormKind::Layer && !x.is_empty() {
            let mean = x.iter().sum::<f32>() / x.len() as f32;
            for v in &mut x {
                *v -= mean;
            }
        }
        if let Some(w) = &norm.weight {
            for (v, &wi) in x.iter_mut().zip(w.iter()) {
                *v *= if norm.offset { 1.0 + wi } else { wi };
            }
        }
    }
    m.unembed(&x, 1)
}

/// Insert `(act, text_idx, tok_idx)` into a bounded descending top-K list.
fn push_top_k(top: &mut Vec<(f32, u32, u16)>, item: (f32, u32, u16), k: usize) {
    if k == 0 {
        return;
    }
    if top.len() == k && item.0 <= top[k - 1].0 {
        return;
    }
    let pos = top.iter().position(|x| item.0 > x.0).unwrap_or(top.len());
    top.insert(pos, item);
    if top.len() > k {
        top.truncate(k);
    }
}

/// The biography of `neuron` (None = the layer's most active) at `layer` over `texts`.
/// Streams top-K activations per neuron in bounded memory rather than retaining the full
/// `tokens × width` activation matrix across the corpus.
pub fn biography(e: &Engine, layer: usize, neuron: Option<usize>, texts: &[String], probe: &str, live: &dyn Fn(usize, &[f32]) -> bool) -> Result<Bio, String> {
    const TOP_K: usize = 12;
    let m = &e.model;
    let mut all_ids: Vec<Vec<u32>> = Vec::with_capacity(texts.len());
    let mut peaks: Vec<f32> = Vec::new();
    let mut width = 0usize;
    // When `neuron` is specified we only need its own acts & top-K; otherwise we stream a
    // compact top-K buffer per neuron plus a bounded token sample for the winning neuron's histogram.
    let mut chosen_acts: Vec<f32> = Vec::new();
    let mut chosen_top: Vec<(f32, u32, u16)> = Vec::new();
    let mut per_neuron_top: Vec<Vec<(f32, u32, u16)>> = Vec::new();
    let mut sample_rows: Vec<Vec<f32>> = Vec::new();
    let mut sample_cap = 0usize;
    let mut tokens_seen = 0usize;

    for (i, text) in texts.iter().enumerate() {
        let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
        let ids: Vec<u32> = ids.into_iter().take(128).collect();
        if ids.is_empty() {
            continue;
        }
        let ti = all_ids.len() as u32;
        let mut cache = m.new_cache();
        let mut tr_ = Trace::default();
        m.forward(&ids, &mut cache, &Controls::default(), Record { states: true, parts: true, ..Default::default() }, &mut tr_).map_err(|x| x.to_string())?;
        let (inner, w) = layer_neurons(m, layer, &tr_.states, &tr_.attention_out, ids.len())?;
        if width == 0 {
            width = w;
            peaks.resize(w, 0.0);
            if let Some(j) = neuron {
                if j >= w {
                    return Err(trf("This layer has {} neurons.", &[&w]));
                }
            } else {
                per_neuron_top = vec![Vec::with_capacity(TOP_K); w];
                // Cap retained full rows for histogram sampling to <= ~8 MiB.
                sample_cap = (2_000_000 / w.max(1)).clamp(16, 512);
            }
        }
        for (tok_idx, row) in inner.chunks(w).enumerate() {
            for (p, &a) in peaks.iter_mut().zip(row) {
                *p = p.max(a.abs());
            }
            if let Some(j) = neuron {
                let a = row[j];
                chosen_acts.push(a);
                push_top_k(&mut chosen_top, (a, ti, tok_idx as u16), TOP_K);
            } else {
                for (n_idx, &a) in row.iter().enumerate() {
                    push_top_k(&mut per_neuron_top[n_idx], (a, ti, tok_idx as u16), TOP_K);
                }
                if sample_rows.len() < sample_cap {
                    sample_rows.push(row.to_vec());
                } else if sample_cap > 0 {
                    // Deterministic reservoir replacement so large corpora keep a balanced histogram sample.
                    let slot = (tokens_seen.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) >> 32) % (tokens_seen + 1);
                    if slot < sample_cap {
                        sample_rows[slot].copy_from_slice(row);
                    }
                }
            }
            tokens_seen += 1;
        }
        all_ids.push(ids);
        if !live(i + 1, &peaks) {
            return Err(tr("Stopped."));
        }
    }
    if width == 0 {
        return Err(tr("The corpus is empty."));
    }
    let j = match neuron {
        Some(j) if j < width => j,
        Some(_) => return Err(trf("This layer has {} neurons.", &[&width])),
        None => (0..width).max_by(|a, b| peaks[*a].total_cmp(&peaks[*b])).unwrap_or(0),
    };
    let top_entries = if neuron.is_some() { chosen_top } else { std::mem::take(&mut per_neuron_top[j]) };
    let acts = if neuron.is_some() {
        chosen_acts
    } else {
        sample_rows.iter().map(|row| row[j]).collect()
    };
    let hits: Vec<Hit> = top_entries
        .into_iter()
        .map(|(act, ti, tok)| {
            let ti = ti as usize;
            let t = tok as usize;
            let ids = &all_ids[ti];
            let from = t.saturating_sub(6);
            Hit {
                text: ti,
                token: t,
                act,
                before: e.tokenizer.decode(&ids[from..t], true),
                word: e.tokenizer.decode(&ids[t..t + 1], false),
                after: e.tokenizer.decode(&ids[t + 1..(t + 4).min(ids.len())], true),
            }
        })
        .collect();
    // What it writes: column j of the down projection, through final_norm gain and the output head.
    let FeedForward::Dense(ff) = &m.blocks[layer].feed_forward else { return Err(tr("This layer has no dense MLP (mixture of experts or none).")) };
    let mut col = vec![0f32; m.hidden];
    let mut row = vec![0f32; ff.down.cols];
    for (r, c) in col.iter_mut().enumerate() {
        ff.down.row(r, &mut row);
        *c = row[j];
    }
    let logits = direct_logit_effect(m, &col);
    let promotes = top_tokens(e, &logits, 8, true);
    let suppresses = top_tokens(e, &logits, 8, false);
    // Drive it: raise the neuron by twice its corpus peak on the probe prompt.
    let steer = if probe.trim().is_empty() {
        None
    } else {
        let ids = e.tokenizer.with_start(e.tokenizer.encode(probe));
        if ids.is_empty() {
            return Err(tr("The probe prompt produced no tokens."));
        }
        let amount = 2.0 * peaks[j].max(1e-3);
        let next = |c: &Controls| -> Result<Vec<f32>, String> {
            let mut cache = m.new_cache();
            let mut tr_ = Trace::default();
            let lg = m.forward(&ids, &mut cache, c, Record::default(), &mut tr_).map_err(|x| x.to_string())?;
            Ok(softmax_vec(&lg[(ids.len() - 1) * m.vocab..ids.len() * m.vocab]))
        };
        let base = next(&Controls::default())?;
        let up = next(&Controls { neuron_add: vec![(layer, j, amount)], ..Default::default() })?;
        Some((top_tokens(e, &base, 5, true), top_tokens(e, &up, 5, true), amount))
    };
    Ok(Bio { layer, neuron: j, width, hits, acts, peaks, promotes, suppresses, steer })
}

impl BioView {
    fn layer_of(&self, e: &Engine) -> usize {
        if self.layer == usize::MAX {
            e.model.layers() / 2
        } else {
            self.layer.min(e.model.layers().saturating_sub(1))
        }
    }

    fn start(&mut self, e: Arc<Engine>, model: String) {
        self.error = None;
        self.bio = None;
        self.peaks_live.clear();
        self.texts_done = 0;
        let layer = self.layer_of(&e);
        self.layer = layer;
        let neuron = self.neuron.trim().parse::<usize>().ok();
        let texts: Vec<String> = self.corpus.split('\n').map(|s| s.replace("\\n", "\n")).filter(|s| !s.trim().is_empty()).collect();
        let probe = self.probe.clone();
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let n = texts.len().max(1);
                    let live = |k: usize, peaks: &[f32]| {
                        p.set(k as f32 / n as f32 * 0.9, trf("Reading text {} of {}", &[&k, &n]));
                        let top = peaks.iter().copied().fold(0.0f32, f32::max);
                        crate::recordings::push(SOURCE, &trf("Layer {}", &[&(layer + 1)]), &model, k, k as f32 / n as f32, "", &[("texts read", k as f64), ("layer peak activation", top as f64)]);
                        !p.cancelled() && send(Msg::Peaks(k, peaks.to_vec()))
                    };
                    match biography(&e, layer, neuron, &texts, &probe, &live) {
                        Ok(b) => {
                            crate::recordings::push(SOURCE, &trf("Layer {}", &[&(layer + 1)]), &model, n + 1, 1.0, &format!("neuron {}", b.neuron), &[("neuron", b.neuron as f64), ("peak activation", b.hits.first().map_or(0.0, |h| h.act as f64))]);
                            crate::recordings::finish(SOURCE);
                            let mut rec = crate::results::Record::new("neuron-biography", &model, &format!("layer {} neuron {}", layer, b.neuron), vec![("peak".into(), b.hits.first().map_or(0.0, |h| h.act as f64))]);
                            rec.detail = obj! { "layer" => layer, "neuron" => b.neuron, "top" => Json::Array(b.hits.iter().map(|h| Json::from(format!("{}[{}]{}", h.before, h.word, h.after))).collect()) };
                            crate::results::append(&rec);
                            send(Msg::Bio(Box::new(b)));
                        }
                        Err(x) => {
                            crate::recordings::finish(SOURCE);
                            send(Msg::Failed(x));
                        }
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Neuron biographies")),
        );
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                Msg::Peaks(k, p) => {
                    self.texts_done = k;
                    self.peaks_live = p;
                }
                Msg::Bio(b) => {
                    self.neuron = b.neuron.to_string();
                    self.bio = Some(*b);
                }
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
        let peaks = self.bio.as_ref().map_or(&self.peaks_live, |b| &b.peaks);
        let layer = self.layer;
        // The disc: the 1500 strongest neurons on a golden-angle spiral, strongest inside.
        let mut order: Vec<usize> = (0..peaks.len()).collect();
        order.sort_by(|a, b| peaks[*b].total_cmp(&peaks[*a]));
        let top = peaks.iter().copied().fold(1e-6f32, f32::max);
        let chosen = self.bio.as_ref().map(|b| b.neuron);
        for (k, &i) in order.iter().take(1500).enumerate() {
            if Some(i) == chosen {
                continue;
            }
            let r = 0.12 + 0.85 * ((k as f32 + 1.0) / 1500.0).sqrt();
            let a = k as f32 * 2.399_963;
            let v = peaks[i] / top;
            nodes.push(Node::sphere(format!("n{i}"), "neuron", [r * a.cos(), 0.0, r * a.sin()], 0.006 + 0.012 * v, rgb(th.sequential(0.15 + 0.8 * v))).alpha(0.45 + 0.55 * v).pick(Pick { layer: Some(layer), unit: Some(i), ..Default::default() }).info(trf("Neuron {} of layer {}: peak |activation| {}", &[&i, &(layer + 1), &format!("{:.3}", peaks[i])])));
        }
        if let Some(b) = &self.bio {
            let peak = b.hits.first().map_or(1.0, |h| h.act.abs()).max(1e-6);
            nodes.push(Node::sphere("neuron", "neuron", [0.0, 0.08, 0.0], 0.07, rgb(th.selection)).label(trf("neuron {}", &[&b.neuron])).pick(Pick { layer: Some(layer), unit: Some(b.neuron), ..Default::default() }).info(trf("Neuron {} of layer {} ({} neurons): peak {}", &[&b.neuron, &(layer + 1), &b.width, &format!("{:.3}", peak)])));
            let n = b.hits.len().max(1);
            for (k, h) in b.hits.iter().enumerate() {
                let a = k as f32 / n as f32 * std::f32::consts::TAU;
                let v = (h.act / peak).clamp(-1.0, 1.0);
                let p = [0.62 * a.cos(), 0.25 + 0.45 * v.max(0.0), 0.62 * a.sin()];
                let id = format!("h{k}");
                nodes.push(Node::sphere(id.clone(), "context", p, 0.022 + 0.02 * v.abs(), mix(th.sequential(0.5), th.diverge[1], v.abs())).label(h.word.trim().to_string()).pick(Pick { layer: Some(layer), unit: Some(b.neuron), token: Some(h.token), ..Default::default() }).info(trf("{} at “{}”: …{}[{}]{}…", &[&format!("{:.3}", h.act), &h.word, &short(&h.before, 40), &h.word, &short(&h.after, 30)])));
                edges.push(Edge::new(format!("e{k}"), "neuron", id, 0.2 + 0.8 * v.abs(), rgb(th.diverge[1])).arc(0.05));
            }
            for (sign, list) in [(1.0f32, &b.promotes), (-1.0, &b.suppresses)] {
                let n = list.len().max(1);
                for (k, (w, v)) in list.iter().enumerate() {
                    let x = (k as f32 - (n as f32 - 1.0) / 2.0) * 0.14;
                    let id = format!("{}{k}", if sign > 0.0 { "up" } else { "dn" });
                    let c = if sign > 0.0 { th.diverge[1] } else { th.diverge[0] };
                    nodes.push(Node::sphere(id.clone(), "word", [x, 0.08 + sign * 0.55, -0.15], 0.025, rgb(c)).label(w.trim().to_string()).info(trf("Direct logit effect of the neuron's output on “{}”: {}", &[w, &format!("{v:+.3}")])));
                    edges.push(Edge::new(format!("w{id}"), "neuron", id, 0.35, rgb(c)));
                }
            }
            let (hist, lo, hi) = b.histogram(32);
            let mx = hist.iter().copied().fold(1.0f32, f32::max);
            let mut panel = Node::panel("hist", [0.0, 0.35, -0.95], 0.8, 0.28).bars(&hist.iter().map(|v| v / mx).collect::<Vec<_>>()).info(trf("Activation distribution over {} tokens, from {} to {}", &[&b.acts.len(), &format!("{lo:.3}"), &format!("{hi:.3}")]));
            panel.label = tr("distribution");
            nodes.push(panel);
        }
        Scene { source: SOURCE.into(), style: "neuron".into(), title: tr("Neuron biographies"), family: "text".into(), nodes, edges, timeline: None }
    }

    fn summary(&self) -> String {
        let Some(b) = &self.bio else { return format!("Neuron biography: layer {}, {} texts read.", self.layer.wrapping_add(1), self.texts_done) };
        let mut s = format!("Neuron {} of layer {} ({} neurons), {} tokens read.\nTop contexts:\n", b.neuron, b.layer + 1, b.width, b.acts.len());
        for h in &b.hits {
            s += &format!("  {:.3}  …{}[{}]{}…\n", h.act, h.before, h.word, h.after);
        }
        s += &format!("Promotes: {}\nSuppresses: {}\n", b.promotes.iter().map(|(w, v)| format!("{w:?} {v:+.2}")).collect::<Vec<_>>().join(", "), b.suppresses.iter().map(|(w, v)| format!("{w:?} {v:+.2}")).collect::<Vec<_>>().join(", "));
        if let Some((a, c, amt)) = &b.steer {
            s += &format!("Raised by {amt:.2} on {:?}: before {}; after {}\n", self.probe, a.iter().map(|(w, p)| format!("{w:?} {:.1}%", p * 100.0)).collect::<Vec<_>>().join(", "), c.iter().map(|(w, p)| format!("{w:?} {:.1}%", p * 100.0)).collect::<Vec<_>>().join(", "));
        }
        s
    }
}

impl View for BioView {
    fn name(&self) -> &'static str {
        mark("Neuron biographies")
    }
    fn group(&self) -> &'static str {
        "Look inside"
    }
    fn hint(&self) -> &'static str {
        mark("One MLP neuron's story: where it fires, what it writes, what driving it changes, in 3-D")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary() + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let Some(b) = &self.bio else { return obj! { "layer" => self.layer as i64, "texts_read" => self.texts_done } };
        let words = |l: &[(String, f32)]| Json::Array(l.iter().map(|(w, v)| obj! { "token" => w.clone(), "value" => *v as f64 }).collect());
        obj! {
            "layer" => b.layer, "neuron" => b.neuron, "width" => b.width, "tokens" => b.acts.len(),
            "contexts" => Json::Array(b.hits.iter().map(|h| obj! { "text" => h.text, "token" => h.token, "activation" => h.act as f64, "before" => h.before.clone(), "word" => h.word.clone(), "after" => h.after.clone() }).collect()),
            "promotes" => words(&b.promotes), "suppresses" => words(&b.suppresses),
            "steer" => b.steer.as_ref().map(|(a, c, amt)| obj! { "amount" => *amt as f64, "before" => words(a), "after" => words(c) }),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("write", mark("Write the biography"), "Read the corpus through the model and write one MLP neuron's biography: exact activation at every token, top 12 contexts, distribution, the words its output pushes up and down, and the next-word change when it is raised by twice its peak on the probe prompt. Live, recorded.")
                .int("layer", "Layer (0-based; default the middle one).")
                .int("neuron", "Neuron index in the layer's MLP; omit for the layer's most active one.")
                .str("corpus", "Texts, one per line (default: 16 varied built-in texts).")
                .str("probe", "Prompt used to show what driving the neuron does.")
                .long(),
            scene_spec("The biography constellation (layer disc, the neuron, contexts, words): select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "write" => {
                if let Some(l) = args.get("layer").and_then(Json::as_i64) {
                    self.layer = l.max(0) as usize;
                }
                match args.get("neuron").and_then(Json::as_i64) {
                    Some(n) => self.neuron = n.max(0).to_string(),
                    None => self.neuron.clear(),
                }
                if let Some(c) = args.get("corpus").and_then(Json::as_str) {
                    self.corpus = c.to_string();
                }
                if let Some(c) = args.get("probe").and_then(Json::as_str) {
                    self.probe = c.to_string();
                }
                self.start_next = true;
                Some("writing the biography".into())
            }
            "scene" => self.stage.op(args),
            _ => None,
        }
    }
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        self.stage.scene()
    }
    fn reset(&mut self) {
        self.layer = usize::MAX;
        self.bio = None;
        self.peaks_live.clear();
        self.texts_done = 0;
        self.stream = None;
        self.error = None;
        self.start_next = false;
        self.stage = Stage::default();
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        let t = ui.theme;
        let body = crate::components::waiting::header(ui, r, &tr("Neuron biographies"), &tr("Pick a layer (and a neuron, or leave it empty for the layer's most active one). The corpus runs through the model; the neuron's exact activation is measured at every token. In 3-D: the layer's neurons as a disc, the chosen one in the middle, its strongest contexts above it, the words it pushes up and down, and its distribution."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        if std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") && self.bio.is_none() && self.stream.is_none() && self.error.is_none() {
            self.start_next = true;
        }
        let layers = engine.model.layers();
        let layer = self.layer_of(&engine);
        let running = self.stream.is_some();
        let (side, main) = ui.lead(body, 300.0f32.min(body.w * 0.36));
        let main = main.pad(12.0, 0.0, 0.0, 0.0);
        let mut y = side.y;
        ui.label(ui.at(side, 0.0, side.w, y, 16.0), &trf("Layer {} of {}", &[&(layer + 1), &layers]), 12.0, Font::Bold, t.ink2);
        y += 20.0;
        let mut lv = layer as f32;
        if crate::components::act::slider(ui, "write", id("bio-layer"), ui.at(side, 0.0, side.w, y, 22.0), &mut lv, 0.0, (layers.max(2) - 1) as f32) {
            self.layer = lv.round() as usize;
        }
        y += 30.0;
        crate::components::act::text_field(ui, "write", id("bio-neuron"), ui.at(side, 0.0, side.w, y, 30.0), &mut self.neuron, &tr("Neuron (empty = most active)"));
        y += 38.0;
        crate::components::act::text_field(ui, "write", id("bio-probe"), ui.at(side, 0.0, side.w, y, 30.0), &mut self.probe, &tr("Probe prompt"));
        y += 38.0;
        let ch = 150.0f32.min((side.bottom() - y - 50.0).max(60.0));
        crate::components::act::text_area(ui, "write", id("bio-corpus"), ui.at(side, 0.0, side.w, y, ch), &mut self.corpus, &tr("Texts, one per line"));
        y += ch + 8.0;
        let asked = std::mem::take(&mut self.start_next);
        if (crate::components::act::button_enabled(ui, "write", ui.at(side, 0.0, side.w, y, 30.0), &tr("Write the biography"), crate::components::waiting::beside(self.error.is_none() && self.bio.is_none()), !running) || asked) && !running {
            self.start(engine.clone(), model_name(ctx));
        }
        y += 40.0;
        if let Some(s) = &self.stream {
            let (k, msg) = s.progress.get();
            ui.label(ui.at(side, 0.0, side.w, y, 16.0), &msg, 12.0, Font::Regular, t.ink2);
            ui.progress(ui.at(side, 0.0, side.w, y + 18.0, 4.0), k);
            ui.state.animating = true;
            y += 30.0;
        }
        if let Some(b) = &self.bio {
            let mut lines = vec![trf("Neuron {}, over {} tokens. It fires most on:", &[&b.neuron, &b.acts.len()])];
            for h in b.hits.iter().take(6) {
                lines.push(format!("{:+.2}  …{}[{}]{}", h.act, short(&h.before, 18), h.word.trim(), short(&h.after, 12)));
            }
            // Pieces that are not whole characters cannot be shown, so they are left out.
            let words = |l: &[(String, f32)]| l.iter().filter(|(w, _)| !w.contains('\u{fffd}') && !w.chars().any(char::is_control)).take(5).map(|(w, _)| crate::components::tokens::shown(if w.trim().is_empty() { w } else { w.trim() }).to_string()).collect::<Vec<_>>().join(" · ");
            lines.push(trf("Makes likelier: {}", &[&words(&b.promotes)]));
            lines.push(trf("Makes less likely: {}", &[&words(&b.suppresses)]));
            if let Some((a, c, _)) = &b.steer {
                let top = |l: &[(String, f32)]| l.first().map_or(String::new(), |x| format!("“{}” {:.0}%", crate::components::tokens::shown(&x.0), x.1 * 100.0));
                lines.push(trf("Turned up, the next token goes from {} to {}", &[&top(a), &top(c)]));
            }
            for l in lines {
                if y + 18.0 > side.bottom() {
                    break;
                }
                ui.label(ui.at(side, 0.0, side.w, y, 16.0), &l, 11.5, Font::Regular, t.ink);
                y += 18.0;
            }
        }
        if let Some(e) = &self.error {
            return super::error(ui, main, e);
        }
        if self.bio.is_none() && self.peaks_live.is_empty() {
            if running {
                return crate::components::waiting::working(ui, main, crate::components::waiting::Ghost::Neuron, 0, &tr("Reading the corpus…"), -1.0);
            }
            self.start_next |= crate::components::waiting::stage(ui, main, crate::components::waiting::Ghost::Neuron, 0, &tr(self.hint()), "write", &tr("Write the biography"));
            return;
        }
        let key = format!("{}:{}:{}:{}", layer, self.texts_done, self.bio.as_ref().map_or(usize::MAX, |b| b.neuron), t.dark);
        if (self.bio.is_some() || !self.peaks_live.is_empty()) && key != self.stage.s3.key {
            let s = self.build(ui);
            self.stage.set(key, s, ui.input.time);
        }
        self.stage.draw(ui, ctx, main, &[], running);
    }
}
