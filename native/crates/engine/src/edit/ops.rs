//! Every edit operation behind one JSON entry point, shared by the CLI (`modeldive edit`), the
//! catalog (API / MCP `edit.*`) and the Edit view's jobs.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Error, Json, Result};

use super::eval::Lm;
use super::{rome, score, steer};
use crate::model::Controls;

pub const OPS: &[&str] = &["apply", "preview", "layers", "importance", "direction", "trace", "control_vector", "licence"];

fn need<'a>(a: &'a Json, k: &str) -> Result<&'a str> {
    a.get(k).and_then(Json::as_str).filter(|s| !s.is_empty()).ok_or_else(|| Error::new(format!("\"{k}\" is required")))
}

fn num(a: &Json, k: &str, d: f64) -> f64 {
    a.get(k).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok()))).unwrap_or(d)
}

/// The recipe from `recipe` (an object, JSON text or a file) or the arguments themselves.
pub fn recipe_of(a: &Json) -> Result<Json> {
    match a.get("recipe") {
        Some(Json::Str(s)) if Path::new(s).is_file() => Json::parse(&std::fs::read_to_string(s)?),
        Some(Json::Str(s)) => Json::parse(s),
        Some(r @ Json::Object(_)) => Ok(r.clone()),
        _ => Ok(a.clone()),
    }
}

/// Run an operation; `lm` is a model that is already loaded for `model` (else it is loaded).
pub fn run(op: &str, a: &Json, lm: Option<&Lm<'_>>, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let model_path = PathBuf::from(need(a, "model")?);
    if op == "licence" {
        return Ok(obj! { "licence" => super::licence(&model_path) });
    }
    if op == "apply" && lm.is_none() {
        let out = a.get("output").and_then(Json::as_str).map(PathBuf::from).unwrap_or_else(|| super::plan::default_out(&model_path));
        return super::run(&model_path, &out, &recipe_of(a)?, progress);
    }
    let owned;
    let owned_lm;
    let lm = match lm {
        Some(l) => l,
        None => {
            owned = super::eval::Loaded::load(&model_path)?;
            owned_lm = owned.lm();
            &owned_lm
        }
    };
    let calib = super::calibration(lm, a, num(a, "calibration_windows", 12.0) as usize, num(a, "calibration_len", 64.0) as usize)?;
    match op {
        "apply" => {
            let recipe = recipe_of(a)?;
            let out = a.get("output").and_then(Json::as_str).map(PathBuf::from).unwrap_or_else(|| super::plan::default_out(&model_path));
            let r = super::resolve(lm, &recipe, &|f, m| progress(f * 0.7, m))?;
            let info = super::apply(&model_path, &out, &r, &recipe, &|f, m| progress(0.6 + f * 0.25, m))?;
            let mut res = obj! { "output" => info, "steps" => Json::Array(r.steps.iter().map(|s| Json::from(s.label())).collect()), "reports" => Json::Array(r.reports) };
            if recipe.get("evaluate").and_then(Json::as_bool) != Some(false) {
                progress(0.85, "comparing");
                let after = super::eval::Loaded::load(&out)?;
                let prompts: Vec<String> = match recipe.get("prompts") {
                    Some(Json::Array(v)) => v.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
                    _ => Vec::new(),
                };
                res.insert("compare", super::eval::compare(lm, &after.lm(), &calib, &prompts, num(a, "max_new", 24.0) as usize)?);
            }
            progress(1.0, "done");
            Ok(res)
        }
        "preview" => {
            let recipe = recipe_of(a)?;
            let r = super::resolve(lm, &recipe, &|f, m| progress(f * 0.8, m))?;
            let prompts: Vec<String> = match recipe.get("prompts").or_else(|| a.get("prompts")) {
                Some(Json::Array(v)) => v.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
                Some(Json::Str(s)) => s.split('|').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
                _ => Vec::new(),
            };
            let p = super::preview(lm, &r, &prompts, num(a, "max_new", 24.0) as usize, &calib)?;
            progress(1.0, "preview");
            Ok(obj! { "preview" => p, "steps" => Json::Array(r.steps.iter().map(|s| Json::from(s.label())).collect()), "reports" => Json::Array(r.reports) })
        }
        "layers" => {
            let sim = score::layer_similarity(lm.model, &calib, num(a, "max_n", 6.0) as usize)?;
            let n = num(a, "count", 2.0) as usize;
            let s = score::suggest_block(&sim, n);
            Ok(obj! {
                "suggested" => s.map_or(Json::Null, |(l, d)| obj! { "first" => l, "count" => n, "layers" => (l..l + n).collect::<Vec<_>>(), "angular_distance" => d }),
                "angular" => Json::Array(sim.angular.iter().map(|r| Json::Array(r.iter().map(|v| if v.is_finite() { Json::from(*v) } else { Json::Null }).collect())).collect()),
                "influence" => sim.influence,
            })
        }
        "importance" => {
            let by = score::By::from_name(a.get("by").and_then(Json::as_str).unwrap_or("activation")).ok_or_else(|| Error::new("by: magnitude, activation or gradient"))?;
            let imp = score::importance(lm.model, &calib, by)?;
            Ok(obj! { "by" => by.name(), "heads" => Json::Array(imp.heads.iter().map(|v| Json::from(v.clone())).collect()),
                      "neurons_mean" => imp.neurons.iter().map(|v| v.iter().sum::<f64>() / v.len().max(1) as f64).collect::<Vec<_>>() })
        }
        "direction" => {
            let mut e = recipe_of(a)?;
            e.insert("kind", "direction");
            let r = super::resolve(lm, &obj! { "edits" => Json::Array(vec![e]) }, progress)?;
            Ok(r.reports.into_iter().next().unwrap_or(Json::Null))
        }
        "trace" => {
            let req = rome::Request::from_json(a)?;
            let answer = match a.get("answer").and_then(Json::as_str) {
                Some(t) => if t.starts_with(' ') { t.to_string() } else { format!(" {t}") },
                None => rome::answer(lm.model, lm.tok, &req.text(), &Controls::default())?,
            };
            let (pc, pr, grid, (first, last)) = rome::causal_trace(lm.model, lm.tok, &req, &answer, num(a, "samples", 3.0) as usize, &|f| progress(f, "trace"))?;
            let (ids, _) = rome::locate(lm.tok, "", &req);
            Ok(obj! { "answer" => answer, "p_clean" => pc, "p_corrupt" => pr, "subject" => obj! { "first" => first, "last" => last },
                "tokens" => Json::Array(ids.iter().map(|&i| Json::from(lm.piece(i))).collect()),
                "grid" => Json::Array(grid.iter().map(|r| Json::from(r.clone())).collect()), "suggested_layer" => rome::suggest_layer(&grid, last) })
        }
        "control_vector" => {
            let out = PathBuf::from(need(a, "output")?);
            let e = recipe_of(a)?;
            let (v, layer, rep) = steer::resolve_vector(lm, &e)?;
            let mt = lm.model.model_type.clone();
            let mut w = steer::write_control_vector(&out, steer::gguf_arch(&mt), lm.model.layers(), &[(layer, v)])?;
            w.insert("vector", rep);
            Ok(w)
        }
        other => bail!("Unknown edit operation {other:?}; one of {}", OPS.join(", ")),
    }
}
