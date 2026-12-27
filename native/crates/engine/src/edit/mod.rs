//! Model editing, always on a copy, with before / after evaluation (the Edit view, `modeldive
//! edit`, the catalog's `edit.*`). A recipe is a list of edits:
//!
//! - structural: freeze / unfreeze layers for training, remove layers (with a similarity-based
//!   suggestion), prune attention heads and MLP neurons by magnitude / activation / gradient
//!   importance (structurally — a smaller valid model — or by zeroing), shrink widths, replace a
//!   layer with another model's layer of the same shape;
//! - steering baked into weights: a bias (exact) or a rank-one MLP edit, and a llama.cpp
//!   control-vector GGUF;
//! - directional edits: a behaviour direction from contrastive prompt sets, projected out of /
//!   amplified in the residual-writing weights (norm-preserving if asked), or added, with an
//!   automatic search scored by the behaviour on held-out prompts, KL and perplexity;
//! - fact edits: ROME (one rank-one update) and MEMIT (many edits over layers), localised by
//!   causal tracing.
//!
//! `resolve` does every model-dependent computation once on the loaded model; the result can be
//! previewed at runtime (controls and hot-swapped adapters on the same loaded model — exact for
//! everything except neuron pruning and norm keeping) and then written to a copy by `apply`.

pub mod bake;
pub mod direction;
pub mod eval;
pub mod ops;
pub mod plan;
pub mod keep;
pub mod last;
pub mod room;
pub mod table;
pub mod rome;
pub mod score;
pub mod steer;

use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Error, Json, Result};

use self::direction::DirEdit;
use self::eval::Lm;
use self::plan::{layer_name, Op, Plan};
use self::score::By;
use crate::model::Controls;

/// One resolved edit: what it does at runtime (preview) and to the weights.
#[derive(Debug, Clone)]
pub enum Step {
    Freeze { frozen: Vec<usize> },
    Remove { layers: Vec<usize> },
    /// Structural: per layer, the heads kept (same count everywhere, whole GQA groups balanced).
    KeepHeads { keep: Vec<Vec<usize>> },
    ZeroHeads { heads: Vec<(usize, usize)> },
    KeepNeurons { keep: Vec<Vec<usize>> },
    ZeroNeurons { neurons: Vec<(usize, Vec<usize>)> },
    Replace { layer: usize, from: PathBuf, from_layer: usize },
    Direction(DirEdit),
    /// Steering vector as a bias after `layer` (`strength` already applied); `llama` rewrites the
    /// config as Llama with biases so transformers loads the bias too.
    Bias { layer: usize, vector: Vec<f32>, llama: bool },
    /// Low-rank update `ΔW = B A` on a layer's down projection (ROME r = 1, MEMIT r = edits;
    /// the rank-one steering bake).
    LowRank { layer: usize, b: Vec<f32>, a: Vec<f32>, r: usize },
}

impl Step {
    pub fn label(&self) -> String {
        match self {
            Step::Freeze { frozen } => format!("freeze layers {frozen:?}"),
            Step::Remove { layers } => format!("remove layers {layers:?}"),
            Step::KeepHeads { keep } => format!("keep {} heads per layer", keep.first().map_or(0, Vec::len)),
            Step::ZeroHeads { heads } => format!("zero {} heads", heads.len()),
            Step::KeepNeurons { keep } => format!("keep {} MLP neurons per layer", keep.first().map_or(0, Vec::len)),
            Step::ZeroNeurons { neurons } => format!("zero {} MLP neurons", neurons.iter().map(|(_, v)| v.len()).sum::<usize>()),
            Step::Replace { layer, from, from_layer } => format!("layer {layer} ← {} layer {from_layer}", from.display()),
            Step::Direction(d) => format!("direction {}", d.describe().to_compact()),
            Step::Bias { layer, .. } => format!("steering bias after layer {layer}"),
            Step::LowRank { layer, r, .. } => format!("rank-{r} update of layer {layer} MLP"),
        }
    }
}

pub struct Resolved {
    pub steps: Vec<Step>,
    /// Per edit, what was found (scores, suggestions, search tables).
    pub reports: Vec<Json>,
}

fn strings(j: &Json, k: &str) -> Vec<String> {
    match j.get(k) {
        Some(Json::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        Some(Json::Str(s)) => s.split(['\n', '|']).map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        _ => Vec::new(),
    }
}

fn usizes(j: &Json, k: &str) -> Option<Vec<usize>> {
    match j.get(k)? {
        Json::Array(a) => Some(a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()),
        Json::Str(s) => Some(s.split(',').filter_map(|x| x.trim().parse().ok()).collect()),
        v => v.as_i64().map(|x| vec![x as usize]),
    }
}

fn num(j: &Json, k: &str) -> Option<f64> {
    j.get(k).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
}

/// Calibration texts (perplexity, KL, importance, C for ROME) from the recipe or the default.
pub fn calibration(lm: &Lm<'_>, recipe: &Json, windows: usize, len: usize) -> Result<Vec<Vec<u32>>> {
    let text = match recipe.get("calibration").and_then(Json::as_str) {
        Some(p) if Path::new(p).is_file() => std::fs::read_to_string(p)?,
        Some(t) if !t.is_empty() => t.to_string(),
        _ => eval::default_text().to_string(),
    };
    Ok(eval::windows(lm, &text, len, windows))
}

fn texts(lm: &Lm<'_>, v: &[String]) -> Vec<Vec<u32>> {
    v.iter().map(|t| lm.encode(t)).filter(|t| !t.is_empty()).collect()
}

/// Work out every edit of the recipe on the loaded model.
pub fn resolve(lm: &Lm<'_>, recipe: &Json, progress: &dyn Fn(f64, &str)) -> Result<Resolved> {
    let model = &lm.model;
    let layers = model.layers();
    let edits = recipe.get("edits").and_then(Json::as_array).ok_or_else(|| Error::new("The recipe needs \"edits\": [...]"))?;
    let calib_n = num(recipe, "calibration_windows").unwrap_or(16.0) as usize;
    let calib = calibration(lm, recipe, calib_n, num(recipe, "calibration_len").unwrap_or(64.0) as usize)?;
    let mut steps = Vec::new();
    let mut reports = Vec::new();
    for (i, e) in edits.iter().enumerate() {
        let kind = e.get("kind").and_then(Json::as_str).unwrap_or("");
        let at = |f: f64| progress((i as f64 + f) / edits.len() as f64, kind);
        at(0.0);
        let by = || By::from_name(e.get("by").and_then(Json::as_str).unwrap_or("activation")).ok_or_else(|| Error::new("\"by\" is magnitude, activation or gradient"));
        match kind {
            "freeze" | "unfreeze" => {
                let l = usizes(e, "layers").unwrap_or_default();
                if l.iter().any(|&x| x >= layers) {
                    bail!("The model has {layers} layers");
                }
                let frozen = if kind == "freeze" { l } else { (0..layers).filter(|x| !l.contains(x)).collect() };
                reports.push(obj! { "kind" => kind, "frozen" => frozen.clone(), "trainable" => (0..layers).filter(|x| !frozen.contains(x)).collect::<Vec<_>>() });
                steps.push(Step::Freeze { frozen });
            }
            "remove_layers" | "prune_layers" => {
                let sim = score::layer_similarity(model, &calib, 6.min(layers))?;
                let count = num(e, "count").unwrap_or(2.0) as usize;
                let suggested = score::suggest_block(&sim, count.max(1));
                let chosen = match usizes(e, "layers").filter(|v| !v.is_empty()) {
                    Some(v) => v,
                    None => {
                        let (s, _) = suggested.ok_or_else(|| Error::new("No block of that many layers to suggest"))?;
                        (s..s + count).collect()
                    }
                };
                reports.push(obj! {
                    "kind" => "remove_layers", "layers" => chosen.clone(),
                    "suggested" => suggested.map_or(Json::Null, |(s, dist)| obj! { "first" => s, "count" => count, "angular_distance" => dist }),
                    "angular" => Json::Array(sim.angular.iter().map(|r| Json::Array(r.iter().map(|v| if v.is_finite() { Json::from(*v) } else { Json::Null }).collect())).collect()),
                    "influence" => sim.influence.clone(),
                });
                steps.push(Step::Remove { layers: chosen });
            }
            "prune_heads" | "prune_neurons" | "shrink" => {
                let by = by()?;
                let imp = score::importance(model, &calib, by)?;
                let structural = e.get("mode").and_then(Json::as_str) != Some("zero");
                let mut rep = obj! { "kind" => kind, "by" => by.name(), "mode" => if structural { "structural" } else { "zero" } };
                let want_heads = kind != "prune_neurons";
                let want_neurons = kind != "prune_heads";
                if want_heads {
                    let a = &model.blocks[0].attention;
                    let (nh, nk) = (a.heads, a.kv_heads.max(1));
                    let explicit: Vec<(usize, usize)> = match e.get("list") {
                        Some(Json::Array(v)) => v.iter().filter_map(|p| p.as_array().filter(|p| p.len() == 2).and_then(|p| Some((p[0].as_i64()? as usize, p[1].as_i64()? as usize)))).collect(),
                        _ => Vec::new(),
                    };
                    let keep_n = num(e, "heads").or_else(|| if kind == "prune_heads" { num(e, "keep") } else { None }).map(|v| v as usize);
                    let ratio = num(e, "ratio").unwrap_or(0.25);
                    if !explicit.is_empty() || !structural {
                        let heads = if explicit.is_empty() {
                            let mut all: Vec<(usize, usize, f64)> = imp.heads.iter().enumerate().flat_map(|(l, v)| v.iter().enumerate().map(move |(h, s)| (l, h, *s))).collect();
                            all.sort_by(|a, b| a.2.total_cmp(&b.2));
                            let k = ((all.len() as f64) * ratio).round() as usize;
                            all.into_iter().take(k).map(|(l, h, _)| (l, h)).collect()
                        } else {
                            explicit
                        };
                        rep.insert("zeroed_heads", Json::Array(heads.iter().map(|(l, h)| Json::Array(vec![Json::from(*l), Json::from(*h)])).collect()));
                        steps.push(Step::ZeroHeads { heads });
                    } else {
                        let keep = keep_n.unwrap_or(((nh as f64) * (1.0 - ratio)).round() as usize);
                        let per_group = (keep / nk).max(1);
                        let g = nh / nk;
                        let keep_sets: Vec<Vec<usize>> = imp
                            .heads
                            .iter()
                            .map(|s| {
                                let mut k = Vec::new();
                                for grp in 0..nk {
                                    let local: Vec<f64> = (0..g).map(|j| s[grp * g + j]).collect();
                                    k.extend(score::top(&local, per_group).into_iter().map(|j| grp * g + j));
                                }
                                k
                            })
                            .collect();
                        rep.insert("heads_kept_per_layer", per_group * nk);
                        rep.insert("kept_heads", Json::Array(keep_sets.iter().map(|v| Json::from(v.clone())).collect()));
                        steps.push(Step::KeepHeads { keep: keep_sets });
                    }
                    rep.insert("head_scores", Json::Array(imp.heads.iter().map(|v| Json::from(v.clone())).collect()));
                }
                if want_neurons {
                    let m = imp.neurons.first().map_or(0, Vec::len);
                    let ratio = num(e, "ratio").unwrap_or(0.25);
                    let keep = num(e, "intermediate").or_else(|| if kind == "prune_neurons" { num(e, "keep") } else { None }).map(|v| v as usize).unwrap_or(((m as f64) * (1.0 - ratio)).round() as usize).min(m).max(1);
                    let only = usizes(e, "layers");
                    if structural {
                        let keep_sets: Vec<Vec<usize>> = imp.neurons.iter().map(|s| score::top(s, keep)).collect();
                        rep.insert("intermediate", keep);
                        steps.push(Step::KeepNeurons { keep: keep_sets });
                    } else {
                        let z: Vec<(usize, Vec<usize>)> = imp
                            .neurons
                            .iter()
                            .enumerate()
                            .filter(|(l, _)| only.as_ref().is_none_or(|o| o.contains(l)))
                            .map(|(l, s)| {
                                let kept = score::top(s, keep);
                                (l, (0..m).filter(|j| !kept.contains(j)).collect())
                            })
                            .collect();
                        rep.insert("zeroed_neurons", z.iter().map(|(_, v)| v.len()).sum::<usize>());
                        steps.push(Step::ZeroNeurons { neurons: z });
                    }
                    let means: Vec<f64> = imp.neurons.iter().map(|v| v.iter().sum::<f64>() / v.len().max(1) as f64).collect();
                    rep.insert("neuron_mean_score", means);
                }
                reports.push(rep);
            }
            "replace_layer" => {
                let layer = num(e, "layer").ok_or_else(|| Error::new("replace_layer needs layer"))? as usize;
                let from = PathBuf::from(e.get("from").and_then(Json::as_str).ok_or_else(|| Error::new("replace_layer needs from (a model folder)"))?);
                let from_layer = num(e, "from_layer").map(|v| v as usize).unwrap_or(layer);
                reports.push(obj! { "kind" => kind, "layer" => layer, "from" => from.to_string_lossy().to_string(), "from_layer" => from_layer });
                steps.push(Step::Replace { layer, from, from_layer });
            }
            "steer" => {
                let (vec, layer, rep) = steer::resolve_vector(lm, e)?;
                let mode = e.get("mode").and_then(Json::as_str).unwrap_or("bias");
                if mode == "rank1" {
                    let (b, a) = steer::rank_one(model, layer, &vec, &calib)?;
                    steps.push(Step::LowRank { layer, b, a, r: 1 });
                } else {
                    steps.push(Step::Bias { layer, vector: vec, llama: e.get("llama_compatible").and_then(Json::as_bool).unwrap_or(false) });
                }
                reports.push(rep);
            }
            "direction" => {
                let (step, rep) = resolve_direction(lm, e, &calib, &|f: f64, m: &str| progress((i as f64 + f) / edits.len() as f64, if m.is_empty() { kind } else { m }))?;
                steps.push(step);
                reports.push(rep);
            }
            "rome" => {
                let req = rome::Request::from_json(e)?;
                let o = rome_options(e);
                let mut rep = obj! { "kind" => "rome", "subject" => req.subject.as_str(), "target" => req.target.as_str() };
                let old = match &req.true_target {
                    Some(t) => t.clone(),
                    None => rome::answer(model, lm.tok, &req.text(), &Controls::default())?,
                };
                let layer = match num(e, "layer") {
                    Some(l) => l as usize,
                    None => {
                        let (pc, pr, grid, (_, last)) = rome::causal_trace(model, lm.tok, &req, &old, 3, &|f| at(f * 0.3))?;
                        let l = rome::suggest_layer(&grid, last);
                        rep.insert("trace", obj! { "p_clean" => pc, "p_corrupt" => pr, "subject_last" => last, "at_subject" => grid.iter().map(|r| r[last]).collect::<Vec<_>>() });
                        l
                    }
                };
                if layer >= layers {
                    bail!("The model has {layers} layers");
                }
                rep.insert("true_target", old.as_str());
                rep.insert("before", rome::fact_scores(model, lm.tok, &req, &old, &Controls::default())?);
                let (ks, kn) = rome::key_samples(model, &calib, layer, o.c_tokens)?;
                let m = ks.len() / kn.max(1);
                let c = rome::Moment::new(ks, kn, m, o.ridge);
                let (u, v, info) = rome::rome(model, lm.tok, layer, &req, &c, &o, &|f| at(0.3 + 0.6 * f))?;
                rep.insert("layer", layer);
                rep.insert("optimisation", info);
                let saved = rome::install(model, &[(layer, u.clone(), v.clone(), 1)])?;
                let after = rome::fact_scores(model, lm.tok, &req, &old, &Controls::default());
                crate::linear::set_adapters(saved);
                rep.insert("after", after?);
                steps.push(Step::LowRank { layer, b: u, a: v, r: 1 });
                reports.push(rep);
            }
            "memit" => {
                let reqs: Vec<rome::Request> = e.get("requests").and_then(Json::as_array).ok_or_else(|| Error::new("memit needs requests: [...]"))?.iter().map(rome::Request::from_json).collect::<Result<_>>()?;
                let o = rome_options(e);
                let ls = usizes(e, "layers").filter(|v| !v.is_empty()).unwrap_or_else(|| {
                    let mid = layers / 4;
                    (mid..(mid + 3).min(layers)).collect()
                });
                let olds: Vec<String> = reqs.iter().map(|r| r.true_target.clone().map_or_else(|| rome::answer(model, lm.tok, &r.text(), &Controls::default()), Ok)).collect::<Result<_>>()?;
                let before: Vec<Json> = reqs.iter().zip(&olds).map(|(r, o)| rome::fact_scores(model, lm.tok, r, o, &Controls::default())).collect::<Result<_>>()?;
                let (ups, info) = rome::memit(model, lm.tok, &ls, &reqs, &calib, &o, &|f, m| progress((i as f64 + f * 0.9) / edits.len() as f64, m))?;
                let installs: Vec<(usize, Vec<f32>, Vec<f32>, usize)> = ups.iter().map(|(l, b, a)| (*l, b.clone(), a.clone(), reqs.len())).collect();
                let saved = rome::install(model, &installs)?;
                let after: Result<Vec<Json>> = reqs.iter().zip(&olds).map(|(r, o)| rome::fact_scores(model, lm.tok, r, o, &Controls::default())).collect();
                crate::linear::set_adapters(saved);
                reports.push(obj! { "kind" => "memit", "layers" => ls, "info" => info, "before" => Json::Array(before), "after" => Json::Array(after?) });
                for (l, b, a) in ups {
                    steps.push(Step::LowRank { layer: l, b, a, r: reqs.len() });
                }
            }
            other => bail!("Unknown edit kind {other:?} (freeze, unfreeze, remove_layers, prune_heads, prune_neurons, shrink, replace_layer, steer, direction, rome, memit)"),
        }
        at(1.0);
    }
    Ok(Resolved { steps, reports })
}

fn rome_options(e: &Json) -> rome::Options {
    let d = rome::Options::default();
    rome::Options {
        steps: num(e, "steps").map_or(d.steps, |v| v as usize),
        lr: num(e, "lr").map_or(d.lr, |v| v as f32),
        weight_decay: num(e, "weight_decay").map_or(d.weight_decay, |v| v as f32),
        kl_factor: num(e, "kl_factor").map_or(d.kl_factor, |v| v as f32),
        clamp: num(e, "clamp").map_or(d.clamp, |v| v as f32),
        prefixes: num(e, "prefixes").map_or(d.prefixes, |v| v as usize),
        c_tokens: num(e, "c_tokens").map_or(d.c_tokens, |v| v as usize),
        ridge: num(e, "ridge").unwrap_or(d.ridge),
        lambda: num(e, "lambda").unwrap_or(d.lambda),
    }
}

/// A behaviour direction: from prompt sets (A, B), held-out halves for scoring, markers for the
/// behaviour, a search unless state and value are given.
fn resolve_direction(lm: &Lm<'_>, e: &Json, calib: &[Vec<u32>], at: &dyn Fn(f64, &str)) -> Result<(Step, Json)> {
    let model = &lm.model;
    let layers = model.layers();
    let a = strings(e, "a");
    let b = strings(e, "b");
    if a.len() < 2 || b.len() < 2 {
        bail!("A direction needs at least two prompts in each set (a, b)");
    }
    // Held-out prompts: given, or every fourth prompt of each set.
    let split = |v: &[String]| -> (Vec<String>, Vec<String>) {
        let (mut fit, mut held) = (Vec::new(), Vec::new());
        for (i, s) in v.iter().enumerate() {
            if v.len() >= 4 && i % 4 == 3 {
                held.push(s.clone())
            } else {
                fit.push(s.clone())
            }
        }
        (fit, held)
    };
    let (fa, ha) = split(&a);
    let (fb, hb) = split(&b);
    let dirs = direction::directions(model, &texts(lm, &fa), &texts(lm, &fb))?;
    let sep = if !ha.is_empty() && !hb.is_empty() { direction::separation(model, &dirs, &texts(lm, &ha), &texts(lm, &hb))? } else { Vec::new() };
    let markers = eval::Markers::from_words(lm.tok, &strings(e, "markers_a"), &strings(e, "markers_b"));
    let held: Vec<String> = { let h = strings(e, "held_out"); if h.is_empty() { ha.iter().chain(&hb).cloned().collect() } else { h } };
    let held_ids = texts(lm, &held);
    let neutral: Vec<Vec<u32>> = { let n = strings(e, "neutral"); if n.is_empty() { calib.iter().take(6).cloned().collect() } else { texts(lm, &n) } };
    let goal = match e.get("goal").and_then(Json::as_str) { Some("b") | Some("weaken") | Some("remove") => -1.0, _ => 1.0 };
    let mut rep = obj! { "kind" => "direction", "goal" => if goal > 0.0 { "towards A" } else { "towards B" }, "separation" => sep.clone(),
        "norms" => dirs.iter().map(|d| d.iter().map(|v| v * v).sum::<f32>().sqrt() as f64).collect::<Vec<_>>() };
    let keep_norm = e.get("keep_norm").and_then(Json::as_bool).unwrap_or(false);
    let fixed_state = num(e, "state").map(|v| v as usize);
    let fixed_kind = e.get("op").and_then(Json::as_str).map(|s| if s == "add" { "add" } else { "scale" });
    let fixed_value = num(e, "value");
    let s = direction::Search { model, held_out: &held_ids, markers: &markers, neutral: &neutral, goal, max_kl: num(e, "max_kl").unwrap_or(1.0) };
    let (state, kind, value) = match (fixed_state, fixed_kind, fixed_value) {
        (Some(st), Some(k), Some(v)) => (st, k, v as f32),
        _ => {
            if markers.is_empty() {
                bail!("The search needs marker words for both sides (markers_a, markers_b), or give state, op and value");
            }
            let states: Vec<usize> = match fixed_state { Some(st) => vec![st], None => {
                // The best-separating states first, else spread over the middle.
                let mut c = direction::candidate_states(layers, num(e, "states").unwrap_or(5.0) as usize);
                if !sep.is_empty() {
                    let mut idx: Vec<usize> = (1..sep.len()).collect();
                    idx.sort_by(|x, y| sep[*y].abs().total_cmp(&sep[*x].abs()));
                    c = idx.into_iter().take(num(e, "states").unwrap_or(5.0) as usize).collect();
                    c.sort();
                }
                c
            } };
            let grid: Vec<(&'static str, f32)> = match fixed_kind { Some(k) => direction::default_grid(goal).into_iter().filter(|g| g.0 == k).collect(), None => direction::default_grid(goal) };
            let (base, cands) = s.run(&dirs, &states, &grid, at)?;
            let best = cands.iter().filter(|c| c.score.is_finite()).max_by(|x, y| x.score.total_cmp(&y.score)).cloned().ok_or_else(|| Error::new("Every candidate went over the KL limit"))?;
            rep.insert("baseline", base.json());
            rep.insert("candidates", Json::Array(cands.iter().map(|c| c.json()).collect()));
            rep.insert("best", best.json());
            (best.state, best.kind, best.value)
        }
    };
    let mut edit = s.edit(&dirs, state, kind, value);
    if let DirEdit::Scale { keep_norm: k, layers: ls, embed, .. } = &mut edit {
        *k = keep_norm;
        if let Some(l) = usizes(e, "layers").filter(|v| !v.is_empty()) {
            *ls = l;
        }
        if let Some(em) = e.get("embed").and_then(Json::as_bool) {
            *embed = em;
        }
    }
    rep.insert("chosen", obj! { "state" => state, "op" => kind, "value" => value, "edit" => edit.describe() });
    if !markers.is_empty() {
        let c = DirEdit::controls(std::slice::from_ref(&edit));
        let (r0, l0) = eval::behaviour(model, &held_ids, &markers, &Controls::default())?;
        let (r1, l1) = eval::behaviour(model, &held_ids, &markers, &c)?;
        rep.insert("held_out", obj! { "rate_before" => r0, "rate_after" => r1, "log_odds_before" => l0, "log_odds_after" => l1, "kl" => eval::kl((model, &Controls::default()), (model, &c), &neutral)? });
    }
    Ok((Step::Direction(edit), rep))
}

/// Runtime controls for a preview of the resolved edits, and the adapters (low-rank updates).
pub fn preview_controls(lm: &Lm<'_>, steps: &[Step]) -> (Controls, Vec<(usize, Vec<f32>, Vec<f32>, usize)>, Vec<String>) {
    let mut c = Controls::default();
    let mut adapters = Vec::new();
    let mut not = Vec::new();
    for s in steps {
        match s {
            Step::Freeze { .. } => {}
            Step::Remove { layers } => {
                c.silenced_attention.extend(layers);
                c.silenced_feed_forward.extend(layers);
            }
            Step::KeepHeads { keep } => {
                for (l, k) in keep.iter().enumerate() {
                    let nh = lm.model.blocks[l].attention.heads;
                    c.silenced_heads.extend((0..nh).filter(|h| !k.contains(h)).map(|h| (l, h)));
                }
            }
            Step::ZeroHeads { heads } => c.silenced_heads.extend(heads),
            Step::Direction(d) => {
                let x = DirEdit::controls(std::slice::from_ref(d));
                c.projections.extend(x.projections);
                c.steering.extend(x.steering);
            }
            Step::Bias { layer, vector, .. } => c.steering.push((*layer, vector.clone(), 1.0)),
            Step::LowRank { layer, b, a, r } => adapters.push((*layer, b.clone(), a.clone(), *r)),
            other => not.push(other.label()),
        }
    }
    (c, adapters, not)
}

/// Generations with and without the edits on the loaded model (no copy).
pub fn preview(lm: &Lm<'_>, r: &Resolved, prompts: &[String], max_new: usize, calib: &[Vec<u32>]) -> Result<Json> {
    let (c, adapters, not) = preview_controls(lm, &r.steps);
    let none = Controls::default();
    let mut before = Vec::new();
    for p in prompts {
        before.push(eval::generate(lm.model, lm.tok, p, &none, max_new)?);
    }
    let p0 = eval::perplexity(lm.model, calib, &none)?;
    let saved = rome::install(lm.model, &adapters)?;
    let result = (|| -> Result<Json> {
        let mut rows = Vec::new();
        for (p, b) in prompts.iter().zip(&before) {
            rows.push(obj! { "prompt" => p.as_str(), "before" => b.as_str(), "after" => eval::generate(lm.model, lm.tok, p, &c, max_new)? });
        }
        let p1 = eval::perplexity(lm.model, calib, &c)?;
        crate::linear::set_adapters(saved.clone());
        let base: Vec<Vec<f32>> = calib.iter().map(|t| eval::logits(lm.model, t, &none)).collect::<Result<_>>()?;
        rome::install(lm.model, &adapters)?;
        let v = lm.model.vocab;
        let (mut kl, mut n) = (0f64, 0usize);
        for (t, b) in calib.iter().zip(&base) {
            let a = eval::logits(lm.model, t, &c)?;
            for i in 0..t.len() {
                let p = eval::log_softmax(&b[i * v..(i + 1) * v]);
                let q = eval::log_softmax(&a[i * v..(i + 1) * v]);
                kl += p.iter().zip(&q).map(|(x, y)| x.exp() * (x - y)).sum::<f64>().max(0.0);
                n += 1;
            }
        }
        Ok(obj! { "generations" => Json::Array(rows), "perplexity_before" => p0, "perplexity_after" => p1, "kl" => kl / n.max(1) as f64,
                  "not_previewed" => Json::Array(not.iter().map(|s| Json::from(s.as_str())).collect()) })
    })();
    crate::linear::set_adapters(saved);
    result
}

/// Write the edited copy.
pub fn apply(src: &Path, out: &Path, r: &Resolved, recipe: &Json, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let mut plan = Plan::new(src)?;
    if let Some(d) = recipe.get("dtype").and_then(Json::as_str).and_then(crate::weights::st_write::Dtype::from_name) {
        plan.dtype = Some(d);
    }
    let layers = plan.layers();
    let cfg = plan.config.clone();
    let int = |k: &str| cfg.get(k).and_then(Json::as_i64).unwrap_or(0) as usize;
    let (hidden, nh) = (int("hidden_size"), int("num_attention_heads"));
    let nk = cfg.get("num_key_value_heads").and_then(Json::as_i64).map_or(nh, |v| v as usize);
    let hd = cfg.get("head_dim").and_then(Json::as_i64).map_or(hidden / nh.max(1), |v| v as usize);
    let mut removed = Vec::new();
    let mut frozen = None;
    for s in &r.steps {
        match s {
            Step::Freeze { frozen: f } => frozen = Some(f.clone()),
            Step::Remove { layers } => removed.extend(layers.iter().copied()),
            Step::KeepHeads { keep } => {
                let kept = keep.first().map_or(0, Vec::len);
                if keep.iter().any(|k| k.len() != kept) || kept == 0 || kept % nk != 0 {
                    bail!("Structural head pruning keeps the same number of heads in every layer, a multiple of the {nk} key/value heads");
                }
                for (l, k) in keep.iter().enumerate() {
                    let rows: Vec<usize> = k.iter().flat_map(|&h| h * hd..(h + 1) * hd).collect();
                    for t in ["self_attn.q_proj.weight", "self_attn.q_proj.bias"] {
                        let n = layer_name(l, t);
                        if plan.has(&n) {
                            plan.op(&n, Op::Rows(rows.clone()))?;
                        }
                    }
                    plan.op(&layer_name(l, "self_attn.o_proj.weight"), Op::Cols(rows))?;
                }
                plan.config.insert("num_attention_heads", kept as i64);
                plan.config.insert("head_dim", hd as i64);
            }
            Step::ZeroHeads { heads } => {
                for &(l, h) in heads {
                    plan.op(&layer_name(l, "self_attn.o_proj.weight"), Op::ZeroCols((h * hd..(h + 1) * hd).collect()))?;
                }
            }
            Step::KeepNeurons { keep } => {
                let m = keep.first().map_or(0, Vec::len);
                for (l, k) in keep.iter().enumerate() {
                    for t in ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.gate_proj.bias", "mlp.up_proj.bias"] {
                        let n = layer_name(l, t);
                        if plan.has(&n) {
                            plan.op(&n, Op::Rows(k.clone()))?;
                        }
                    }
                    plan.op(&layer_name(l, "mlp.down_proj.weight"), Op::Cols(k.clone()))?;
                }
                plan.config.insert("intermediate_size", m as i64);
            }
            Step::ZeroNeurons { neurons } => {
                for (l, z) in neurons {
                    plan.op(&layer_name(*l, "mlp.down_proj.weight"), Op::ZeroCols(z.clone()))?;
                }
            }
            Step::Replace { layer, from, from_layer } => {
                let donor = crate::gguf::open(from)?;
                let prefix = layer_name(*from_layer, "");
                let si = plan.sources.len();
                let mut pairs = Vec::new();
                for t in donor.tensors().iter().filter(|t| t.name.starts_with(&prefix)) {
                    let tail = &t.name[prefix.len()..];
                    let to = layer_name(*layer, tail);
                    let want = plan.shape(&to).ok_or_else(|| Error::new(format!("This model has no {to} (the donor has {})", t.name)))?.to_vec();
                    let got: Vec<usize> = t.shape.iter().map(|&v| v as usize).collect();
                    if want != got {
                        bail!("{to}: shape {want:?} here, {got:?} in the donor");
                    }
                    pairs.push((to, t.name.clone()));
                }
                if pairs.is_empty() {
                    bail!("The donor has no layer {from_layer}");
                }
                plan.sources.push(donor);
                for (to, name) in pairs {
                    let e = plan.entry(&to)?;
                    e.src = plan::Src::Tensor(si, name);
                }
            }
            Step::Direction(d) => direction::queue(&mut plan, d)?,
            Step::Bias { layer, vector, llama } => {
                if *llama {
                    steer::as_llama(&mut plan)?;
                }
                plan.add_vector(&layer_name(*layer, "mlp.down_proj.bias"), vector.clone())?;
            }
            Step::LowRank { layer, b, a, r } => {
                let name = layer_name(*layer, "mlp.down_proj.weight");
                let shape = plan.shape(&name).ok_or_else(|| Error::new(format!("No {name}")))?.to_vec();
                let (dd, m) = (shape[0], shape[1]);
                let mut delta = vec![0f32; dd * m];
                for i in 0..dd {
                    for k in 0..*r {
                        let bv = b[i * r + k];
                        if bv != 0.0 {
                            let row = &a[k * m..(k + 1) * m];
                            delta[i * m..(i + 1) * m].iter_mut().zip(row).for_each(|(o, x)| *o += bv * x);
                        }
                    }
                }
                plan.op(&name, Op::Add(delta))?;
            }
        }
    }
    if !removed.is_empty() {
        removed.sort();
        removed.dedup();
        plan.remove_layers(&removed)?;
    }
    if let Some(f) = frozen {
        let kept: Vec<usize> = (0..layers).filter(|l| !removed.contains(l)).collect();
        // Renumber after removal.
        let f2: Vec<usize> = f.iter().filter_map(|l| kept.iter().position(|k| k == l)).collect();
        let trainable: Vec<usize> = (0..kept.len()).filter(|l| !f2.contains(l)).collect();
        plan.files.push(("modeldive_freeze.json".into(), obj! { "frozen_layers" => f2, "layers_to_transform" => trainable }.to_pretty()));
    }
    let lic = licence(src);
    plan.files.push(("modeldive_edit.json".into(), obj! { "source" => src.to_string_lossy().to_string(), "licence" => lic.as_str(), "recipe" => recipe.clone(), "steps" => Json::Array(r.steps.iter().map(|s| Json::from(s.label())).collect()), "reports" => Json::Array(r.reports.clone()) }.to_pretty()));
    let mut out_info = plan.write(out, progress)?;
    out_info.insert("licence", lic);
    if let Some(preset) = recipe.get("gguf").and_then(Json::as_str).filter(|s| !s.is_empty() && *s != "none") {
        let g = out.join(format!("model-{preset}.gguf"));
        let mut a = Json::object();
        a.insert("input", out.to_string_lossy().to_string());
        a.insert("output", g.to_string_lossy().to_string());
        a.insert("preset", preset);
        let q = crate::weights::ops::run("quantize", &a, progress)?;
        out_info.insert("gguf", q);
    }
    Ok(out_info)
}

/// The model's licence as stated in its folder (model card front matter, LICENSE file, config).
pub fn licence(src: &Path) -> String {
    let dir = if src.is_dir() { src.to_path_buf() } else { src.parent().unwrap_or(Path::new(".")).to_path_buf() };
    if let Ok(t) = std::fs::read_to_string(dir.join("README.md")) {
        if let Some(fm) = t.strip_prefix("---") {
            for line in fm.lines().take_while(|l| !l.starts_with("---")) {
                if let Some(v) = line.trim().strip_prefix("license:") {
                    let v = v.trim().trim_matches('"');
                    let name = fm.lines().find_map(|l| l.trim().strip_prefix("license_name:")).map(|s| format!(" ({})", s.trim())).unwrap_or_default();
                    return format!("{v}{name} (model card)");
                }
            }
        }
    }
    for f in ["LICENSE", "LICENSE.txt", "LICENSE.md", "license.txt"] {
        if let Ok(t) = std::fs::read_to_string(dir.join(f)) {
            if let Some(line) = t.lines().map(str::trim).find(|l| !l.is_empty()) {
                return format!("{} ({f})", line.chars().take(120).collect::<String>());
            }
        }
    }
    let c = std::fs::read_to_string(dir.join("config.json")).ok().and_then(|t| Json::parse(&t).ok());
    if let Some(l) = c.as_ref().and_then(|c| c.get("license")).and_then(Json::as_str) {
        return format!("{l} (config.json)");
    }
    "not stated in the model folder — check the model card before sharing the edited copy".into()
}

/// Everything in one go: load, resolve, write, compare (the CLI and API path).
pub fn run(src: &Path, out: &Path, recipe: &Json, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let loaded = eval::Loaded::load(src)?;
    let lm = loaded.lm();
    let r = resolve(&lm, recipe, &|f, m| progress(f * 0.6, m))?;
    let info = apply(src, out, &r, recipe, &|f, m| progress(0.6 + f * 0.25, m))?;
    let mut result = obj! { "output" => info, "steps" => Json::Array(r.steps.iter().map(|s| Json::from(s.label())).collect()), "reports" => Json::Array(r.reports.clone()) };
    if recipe.get("evaluate").and_then(Json::as_bool) != Some(false) {
        let after_l = eval::Loaded::load(out)?;
        let after = after_l.lm();
        let calib = calibration(&lm, recipe, num(recipe, "eval_windows").unwrap_or(8.0) as usize, 64)?;
        let prompts = strings(recipe, "prompts");
        let mut cmp = eval::compare(&lm, &after, &calib, &prompts, num(recipe, "max_new").unwrap_or(24.0) as usize)?;
        // Fact and behaviour scores re-measured on the written copy.
        let mut facts = Vec::new();
        for (e, rep) in recipe.get("edits").and_then(Json::as_array).unwrap_or(&[]).iter().zip(&r.reports) {
            if e.get("kind").and_then(Json::as_str) == Some("rome") {
                let req = rome::Request::from_json(e)?;
                let old = rep.get("true_target").and_then(Json::as_str).unwrap_or("").to_string();
                facts.push(rome::fact_scores(after.model, after.tok, &req, &old, &Controls::default())?);
            }
        }
        // Behaviour on the copy (direction edits with markers and held-out prompts), and runtime
        // steering of the original against the baked copy.
        let mut behaviours = Vec::new();
        let (runtime, adapters, _) = preview_controls(&lm, &r.steps);
        for e in recipe.get("edits").and_then(Json::as_array).unwrap_or(&[]) {
            if e.get("kind").and_then(Json::as_str) == Some("direction") {
                let markers = eval::Markers::from_words(lm.tok, &strings(e, "markers_a"), &strings(e, "markers_b"));
                let held = texts(&lm, &strings(e, "held_out"));
                if !markers.is_empty() && !held.is_empty() {
                    let (r0, l0) = eval::behaviour(lm.model, &held, &markers, &Controls::default())?;
                    let (r1, l1) = eval::behaviour(after.model, &held, &markers, &Controls::default())?;
                    behaviours.push(obj! { "rate_before" => r0, "rate_after" => r1, "log_odds_before" => l0, "log_odds_after" => l1, "prompts" => held.len() });
                }
            }
        }
        if !behaviours.is_empty() {
            cmp.insert("behaviour_on_copy", Json::Array(behaviours));
        }
        if adapters.is_empty() && r.steps.iter().all(|s| matches!(s, Step::Bias { .. } | Step::Direction(DirEdit::Add { .. }))) && !r.steps.is_empty() {
            let mut worst = 0f32;
            for t in &calib {
                let a = eval::logits(lm.model, t, &runtime)?;
                let b = eval::logits(after.model, t, &Controls::default())?;
                worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(worst, f32::max);
            }
            let mut same = 0;
            let mut gens = Vec::new();
            for p in &prompts {
                let a = eval::generate(lm.model, lm.tok, p, &runtime, num(recipe, "max_new").unwrap_or(24.0) as usize)?;
                let b = eval::generate(after.model, after.tok, p, &Controls::default(), num(recipe, "max_new").unwrap_or(24.0) as usize)?;
                same += usize::from(a == b);
                gens.push(obj! { "prompt" => p.as_str(), "runtime" => a, "copy" => b });
            }
            cmp.insert("runtime_vs_copy", obj! { "max_logit_diff" => worst, "same_generations" => same, "of" => prompts.len(), "generations" => Json::Array(gens) });
        }
        if !facts.is_empty() {
            cmp.insert("facts_on_copy", Json::Array(facts));
        }
        result.insert("compare", cmp);
        progress(1.0, "done");
    }
    Ok(result)
}

/// The training freeze written by a `freeze` edit, if the folder has one: the layers to train.
pub fn trainable_layers(model_dir: &Path) -> Option<Vec<usize>> {
    let dir = if model_dir.is_dir() { model_dir.to_path_buf() } else { model_dir.parent()?.to_path_buf() };
    let j = Json::parse(&std::fs::read_to_string(dir.join("modeldive_freeze.json")).ok()?).ok()?;
    Some(j.get("layers_to_transform")?.as_array()?.iter().filter_map(Json::as_i64).map(|v| v as usize).collect())
}
