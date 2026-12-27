//! Behaviour directions and directional weight edits. A direction is the difference of the mean
//! residual state (last position) between two contrastive prompt sets, per layer. It can be
//! rescaled in everything the model writes into the residual stream — projected out (scale 0),
//! weakened, flipped or strengthened (scale > 1) — by editing the residual-writing weights
//! (attention output, MLP down projection and their biases, the token embeddings), or added at one
//! layer as a constant (a baked steering vector). The search scores (source layer, scale)
//! candidates with runtime controls first, so no copy is written until one is chosen.

use modeldive_core::{bail, obj, Json, Result};

use super::eval::{behaviour, kl, perplexity, Markers};
use super::plan::{layer_name, Op, Plan};
use crate::model::{Controls, Model, Projection, Record, Trace};

/// Mean last-position residual per state (0 = embeddings, l + 1 = after layer l).
pub fn mean_states(model: &Model, prompts: &[Vec<u32>]) -> Result<Vec<Vec<f64>>> {
    let d = model.hidden;
    let mut sum = vec![vec![0f64; d]; model.layers() + 1];
    for ids in prompts.iter().filter(|p| !p.is_empty()) {
        let mut cache = model.new_cache();
        let mut t = Trace::default();
        model.forward(ids, &mut cache, &Controls::default(), Record { states: true, ..Default::default() }, &mut t)?;
        let p = ids.len() - 1;
        for (s, st) in sum.iter_mut().zip(&t.states) {
            s.iter_mut().zip(&st[p * d..(p + 1) * d]).for_each(|(a, b)| *a += *b as f64);
        }
    }
    let n = prompts.len().max(1) as f64;
    sum.iter_mut().for_each(|s| s.iter_mut().for_each(|v| *v /= n));
    Ok(sum)
}

/// Difference of means A − B per state.
pub fn directions(model: &Model, a: &[Vec<u32>], b: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
    let (ma, mb) = (mean_states(model, a)?, mean_states(model, b)?);
    Ok(ma.iter().zip(&mb).map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q) as f32).collect()).collect())
}

pub fn unit(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt().max(1e-30);
    v.iter().map(|x| (*x as f64 / n) as f32).collect()
}

/// How well each state's direction separates held-out A from B prompts: the gap between the
/// mean projections over their pooled standard deviation (d′).
pub fn separation(model: &Model, dirs: &[Vec<f32>], a: &[Vec<u32>], b: &[Vec<u32>]) -> Result<Vec<f64>> {
    let d = model.hidden;
    let proj = |prompts: &[Vec<u32>]| -> Result<Vec<Vec<f64>>> {
        let mut out = vec![Vec::new(); dirs.len()];
        for ids in prompts.iter().filter(|p| !p.is_empty()) {
            let mut cache = model.new_cache();
            let mut t = Trace::default();
            model.forward(ids, &mut cache, &Controls::default(), Record { states: true, ..Default::default() }, &mut t)?;
            let p = ids.len() - 1;
            for (s, dir) in dirs.iter().enumerate() {
                let u = unit(dir);
                out[s].push(t.states[s][p * d..(p + 1) * d].iter().zip(&u).map(|(x, y)| *x as f64 * *y as f64).sum());
            }
        }
        Ok(out)
    };
    let (pa, pb) = (proj(a)?, proj(b)?);
    let stat = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
        (m, v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64)
    };
    Ok(pa
        .iter()
        .zip(&pb)
        .map(|(x, y)| {
            let ((m1, v1), (m2, v2)) = (stat(x), stat(y));
            (m1 - m2) / ((v1 + v2) / 2.0).sqrt().max(1e-9)
        })
        .collect())
}

/// One directional edit.
#[derive(Debug, Clone)]
pub enum DirEdit {
    /// Rescale the component along `dir` (made unit) in the residual writes of `layers`
    /// (and the embeddings when `embed`).
    Scale { dir: Vec<f32>, scale: f32, layers: Vec<usize>, embed: bool, keep_norm: bool },
    /// Add `strength × vector` to the residual after `layer` (a constant; baked as a bias).
    Add { vector: Vec<f32>, strength: f32, layer: usize },
    /// Rescale the component along `dir` by an own scale per layer, in what attention, the MLP or
    /// both write.
    Brush { dir: Vec<f32>, scales: Vec<(usize, f32)>, attention: bool, mlp: bool, keep_norm: bool },
}

impl DirEdit {
    /// The runtime controls that do the same as the weight edit (exactly, without norm keeping).
    pub fn controls(edits: &[DirEdit]) -> Controls {
        let mut c = Controls::default();
        for e in edits {
            match e {
                DirEdit::Scale { dir, scale, layers, embed, .. } => c.projections.push(Projection { dir: unit(dir), scale: *scale, layers: layers.clone(), embed: *embed, ..Default::default() }),
                DirEdit::Add { vector, strength, layer } => c.steering.push((*layer, vector.clone(), *strength)),
                DirEdit::Brush { dir, scales, attention, mlp, .. } => {
                    let u = unit(dir);
                    c.projections.extend(scales.iter().map(|&(l, s)| Projection { dir: u.clone(), scale: s, layers: vec![l], embed: false, skip_attention: !attention, skip_feed_forward: !mlp }));
                }
            }
        }
        c
    }
    pub fn describe(&self) -> Json {
        match self {
            DirEdit::Scale { scale, layers, embed, keep_norm, .. } => obj! { "kind" => "scale", "scale" => *scale, "layers" => layers.clone(), "embed" => *embed, "keep_norm" => *keep_norm },
            DirEdit::Brush { scales, attention, mlp, keep_norm, .. } => obj! { "kind" => "brush", "scales" => Json::Array(scales.iter().map(|(l, s)| obj! { "layer" => *l, "scale" => *s }).collect()), "attention" => *attention, "mlp" => *mlp, "keep_norm" => *keep_norm },
            DirEdit::Add { strength, layer, vector } => obj! { "kind" => "add", "strength" => *strength, "layer" => *layer, "norm" => vector.iter().map(|v| v * v).sum::<f32>().sqrt() },
        }
    }
}

/// Which tensors write into the residual stream in layer `l` (weight, bias) — o_proj and
/// down_proj under Hugging Face Llama / Qwen / Mistral names.
fn writers(plan: &Plan, l: usize) -> Vec<String> {
    ["self_attn.o_proj.weight", "self_attn.o_proj.bias", "mlp.down_proj.weight", "mlp.down_proj.bias"].iter().map(|t| layer_name(l, t)).filter(|n| plan.has(n)).collect()
}

pub fn embed_name(plan: &Plan) -> Option<String> {
    ["model.embed_tokens.weight", "transformer.wte.weight"].into_iter().find(|n| plan.has(n)).map(String::from)
}

/// Queue the weight edit on `plan`.
pub fn queue(plan: &mut Plan, e: &DirEdit) -> Result<()> {
    match e {
        DirEdit::Scale { dir, scale, layers, embed, keep_norm } => {
            let u = unit(dir);
            for &l in layers {
                let ws = writers(plan, l);
                if ws.iter().filter(|w| w.ends_with(".weight")).count() < 2 {
                    bail!("Layer {l}: no attention output / MLP down projection under Hugging Face names");
                }
                for w in ws {
                    plan.op(&w, Op::DirOut { dir: u.clone(), scale: *scale, keep_norm: *keep_norm && w.ends_with(".weight") })?;
                }
            }
            if *embed {
                let name = embed_name(plan).ok_or_else(|| modeldive_core::Error::new("No token embedding table found"))?;
                untie(plan, &name)?;
                plan.op(&name, Op::DirRows { dir: u, scale: *scale, keep_norm: *keep_norm })?;
            }
        }
        DirEdit::Brush { dir, scales, attention, mlp, keep_norm } => {
            let u = unit(dir);
            for &(l, scale) in scales {
                let ws: Vec<String> = writers(plan, l).into_iter().filter(|w| if w.contains("self_attn") { *attention } else { *mlp }).collect();
                if ws.iter().filter(|w| w.ends_with(".weight")).count() < usize::from(*attention) + usize::from(*mlp) {
                    bail!("Layer {l}: no attention output / MLP down projection under Hugging Face names");
                }
                for w in ws {
                    plan.op(&w, Op::DirOut { dir: u.clone(), scale, keep_norm: *keep_norm && w.ends_with(".weight") })?;
                }
            }
        }
        DirEdit::Add { vector, strength, layer } => {
            let name = layer_name(*layer, "mlp.down_proj.bias");
            plan.add_vector(&name, vector.iter().map(|v| v * strength).collect())?;
        }
    }
    Ok(())
}

/// A tied model gets its own output head (the original embeddings) before the input
/// embeddings change, so the output side stays as it was.
pub fn untie(plan: &mut Plan, embed: &str) -> Result<()> {
    if plan.has("lm_head.weight") {
        return Ok(());
    }
    let tied = plan.config.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(true);
    if !tied {
        return Ok(());
    }
    let e = plan.entry(embed)?.clone();
    let at = plan.entries.len();
    plan.entries.insert(at, ("lm_head.weight".into(), e));
    plan.config.insert("tie_word_embeddings", false);
    Ok(())
}

/// The automatic search.
pub struct Search<'a> {
    pub model: &'a Model,
    /// Held-out prompts and the markers that score the behaviour on them.
    pub held_out: &'a [Vec<u32>],
    pub markers: &'a Markers,
    /// Unrelated texts for KL and perplexity.
    pub neutral: &'a [Vec<u32>],
    /// +1: towards A (strengthen), −1: towards B (weaken).
    pub goal: f64,
    pub max_kl: f64,
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub state: usize,
    pub kind: &'static str,
    pub value: f32,
    pub rate: f64,
    pub log_odds: f64,
    pub kl: f64,
    pub perplexity: f64,
    pub score: f64,
}

impl Candidate {
    pub fn json(&self) -> Json {
        obj! { "state" => self.state, "kind" => self.kind, "value" => self.value, "rate" => self.rate, "log_odds" => self.log_odds, "kl" => self.kl, "perplexity" => self.perplexity, "score" => self.score }
    }
}

impl Search<'_> {
    pub fn baseline(&self) -> Result<Candidate> {
        let c = Controls::default();
        let (rate, lo) = behaviour(self.model, self.held_out, self.markers, &c)?;
        Ok(Candidate { state: 0, kind: "none", value: 0.0, rate, log_odds: lo, kl: 0.0, perplexity: perplexity(self.model, self.neutral, &c)?, score: 0.0 })
    }

    /// The edit a candidate stands for: scale over every layer + embeddings (as orthogonalisation
    /// does), or add at the state's layer.
    pub fn edit(&self, dirs: &[Vec<f32>], state: usize, kind: &str, value: f32) -> DirEdit {
        let layers = self.model.layers();
        if kind == "add" {
            DirEdit::Add { vector: dirs[state].clone(), strength: value, layer: state.saturating_sub(1).min(layers - 1) }
        } else {
            DirEdit::Scale { dir: dirs[state].clone(), scale: value, layers: (0..layers).collect(), embed: true, keep_norm: false }
        }
    }

    pub fn score(&self, base: &Candidate, dirs: &[Vec<f32>], state: usize, kind: &'static str, value: f32) -> Result<Candidate> {
        let c = DirEdit::controls(&[self.edit(dirs, state, kind, value)]);
        let (rate, lo) = behaviour(self.model, self.held_out, self.markers, &c)?;
        let k = kl((self.model, &Controls::default()), (self.model, &c), self.neutral)?;
        let ppl = perplexity(self.model, self.neutral, &c)?;
        // Moved towards the goal (log-odds, tempered), less a KL penalty; over the KL cap counts as useless.
        let gain = self.goal * (lo - base.log_odds);
        let score = if k > self.max_kl { f64::NEG_INFINITY } else { gain.clamp(0.0, 8.0) + 2.0 * self.goal * (rate - base.rate) - 4.0 * k };
        Ok(Candidate { state, kind, value, rate, log_odds: lo, kl: k, perplexity: ppl, score })
    }

    /// Grid over states and values. `kinds`: "scale" values are scales, "add" values are
    /// strengths on the raw difference-of-means vector.
    /// `progress(fraction, message)`: the message carries the candidate just scored as
    /// `name=value` words (a strength sweep the app records live).
    pub fn run(&self, dirs: &[Vec<f32>], states: &[usize], grid: &[(&'static str, f32)], progress: &dyn Fn(f64, &str)) -> Result<(Candidate, Vec<Candidate>)> {
        let base = self.baseline()?;
        let mut out = Vec::new();
        let total = states.len() * grid.len();
        for (i, &s) in states.iter().enumerate() {
            for (j, &(kind, v)) in grid.iter().enumerate() {
                modeldive_core::stop::check()?;
                let c = self.score(&base, dirs, s, kind, v)?;
                let msg = format!("direction · state {s} · {kind} {v} · strength={v} · rate={:.4} · log_odds={:.4} · kl={:.5} · perplexity={:.3}", c.rate, c.log_odds, c.kl, c.perplexity);
                out.push(c);
                progress((i * grid.len() + j + 1) as f64 / total.max(1) as f64, &msg);
            }
        }
        Ok((base, out))
    }
}

/// Default grid for a goal: weakening tries projecting out and flipping; strengthening tries
/// amplifying and adding.
pub fn default_grid(goal: f64) -> Vec<(&'static str, f32)> {
    if goal < 0.0 {
        vec![("scale", 0.0), ("scale", -0.5), ("scale", -1.0), ("add", -1.0), ("add", -2.0), ("add", -4.0)]
    } else {
        vec![("scale", 1.5), ("scale", 2.0), ("scale", 3.0), ("add", 1.0), ("add", 2.0), ("add", 4.0)]
    }
}

/// Up to `count` states spread over the middle of the model (directions are rarely clean at the
/// very first or last layers).
pub fn candidate_states(layers: usize, count: usize) -> Vec<usize> {
    let lo = (layers / 5).max(1);
    let hi = (layers * 4 / 5).max(lo + 1).min(layers);
    let count = count.max(1).min(hi - lo + 1);
    let mut v: Vec<usize> = (0..count).map(|i| lo + (hi - lo) * i / (count - 1).max(1)).collect();
    v.dedup();
    v
}
