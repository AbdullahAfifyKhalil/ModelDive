//! Short real training runs that check and calibrate a design before the long run: pilot runs at
//! two or three small scales on the user's data (fit L = a·N^(−b), extrapolate to the design's
//! size with an interval), a learning-rate range test, the overfit-one-batch sanity check, and
//! grid / random hyperparameter search. Each run goes through the same training engine and
//! memory guard as the Train view; losses stream back step by step and the finished probe is
//! kept in the results store (kind `design_probe`) with its curves, so it can be replayed.

use modeldive_core::{obj, Json};

use super::{evaluate, num, Design, Registry};

pub const KINDS: [&str; 4] = ["pilot", "lr_range", "overfit", "search"];

#[derive(Debug, Clone)]
pub struct ProbeRun {
    pub label: String,
    pub spec: Json,
    /// The engine recipe (`run::Recipe::from_json` keys plus data keys rows / seq_len).
    pub recipe: Json,
    /// Parameters of this run's network (pilots fit against it).
    pub params: f64,
    /// The swept value (scale, learning rate, trial index).
    pub x: f64,
}

/// The Design recipe → the training engine's recipe keys.
pub fn engine_recipe(recipe: &Json, design: &Design) -> Json {
    let g = |k: &str| recipe.get(k).cloned().unwrap_or(Json::Null);
    let mut r = obj! {
        "optimizer" => g("optimizer"), "lr" => g("lr"), "schedule" => g("schedule"), "warmup" => g("warmup"), "batch" => g("batch"),
        "accumulation" => g("accumulation"), "clip" => g("clip"), "weight_decay" => g("weight_decay"), "seed" => g("seed"),
        "max_steps" => g("steps"), "eval_every" => g("eval_every"), "checkpoint_every" => 0, "epochs" => 1000,
    };
    if recipe.get("optimizer").and_then(Json::as_str) == Some("adam8bit") {
        r.insert("optimizer", "adamw");
    }
    if design.input.len() == 1 && design.family == "llm" {
        r.insert("seq_len", num(design.input[0].min(256.0)));
    }
    r
}

fn r64(x: f64) -> f64 {
    ((x / 64.0).round() * 64.0).max(64.0)
}

/// A smaller copy of a Llama-style config: width `hidden`, at most `layers` layers.
fn shrink(cfg: &Json, hidden: f64, layers: f64) -> Json {
    let mut c = cfg.clone();
    let heads = (hidden / 64.0).max(1.0);
    let kv_ratio = cfg.get("num_attention_heads").and_then(Json::as_f64).unwrap_or(1.0) / cfg.get("num_key_value_heads").and_then(Json::as_f64).unwrap_or(1.0);
    let kv = if (heads / kv_ratio).fract() == 0.0 { (heads / kv_ratio).max(1.0) } else { heads };
    c.insert("hidden_size", num(hidden));
    c.insert("num_attention_heads", num(heads));
    c.insert("num_key_value_heads", num(kv));
    c.insert("head_dim", 64);
    c.insert("intermediate_size", num(r64(8.0 / 3.0 * hidden)));
    let l = cfg.get("num_hidden_layers").and_then(Json::as_f64).unwrap_or(2.0).min(layers);
    c.insert("num_hidden_layers", num(l));
    c
}

/// Parameters of a Llama config with a 256-entry (byte) vocabulary, as the probes train it.
pub fn llama_params(c: &Json) -> f64 {
    let u = |k: &str| c.get(k).and_then(Json::as_f64).unwrap_or(0.0);
    let (d, l, h, kv, ff) = (u("hidden_size"), u("num_hidden_layers"), u("num_attention_heads"), u("num_key_value_heads"), u("intermediate_size"));
    let hd = if u("head_dim") > 0.0 { u("head_dim") } else { d / h };
    let tied = c.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false);
    256.0 * d * if tied { 1.0 } else { 2.0 } + l * (2.0 * d * hd * h + 2.0 * d * hd * kv + 3.0 * d * ff + 2.0 * d) + d
}

/// The runs a probe makes. `args`: steps, rows, lrs, batches, mode (grid|random), trials.
pub fn plan(kind: &str, design: &Design, reg: &Registry, recipe: &Json, args: &Json) -> Result<Vec<ProbeRun>, String> {
    let report = evaluate(design, reg);
    let spec = super::engine_spec(design, reg, &report)?;
    let base = engine_recipe(recipe, design);
    let steps = args.get("steps").and_then(Json::as_i64).unwrap_or(match kind {
        "overfit" => 120,
        "pilot" => 80,
        _ => 40,
    }) as f64;
    let mut runs = Vec::new();
    let with = |r: &Json, k: &str, v: Json| {
        let mut r = r.clone();
        r.insert(k, v);
        r
    };
    // Probes of big language models run on a small copy (same shape family) so they finish.
    let (small_spec, small_params) = match spec.get("decoder") {
        Some(cfg) => {
            let d = cfg.get("hidden_size").and_then(Json::as_f64).unwrap_or(128.0);
            let c = if d > 256.0 { shrink(cfg, 256.0, 4.0) } else { cfg.clone() };
            (obj! { "decoder" => c.clone() }, llama_params(&c))
        }
        None => (spec.clone(), report.params),
    };
    match kind {
        "pilot" => {
            let cfg = spec.get("decoder").ok_or("Pilot runs fit a scaling curve for Llama-style language-model designs (embedding → decoder layers → RMSNorm → head). Use the learning-rate test or search for other designs.")?;
            let d = cfg.get("hidden_size").and_then(Json::as_f64).unwrap_or(128.0).min(256.0);
            let mut widths: Vec<f64> = [0.25, 0.5, 1.0].iter().map(|s| r64(d * s)).collect();
            widths.dedup();
            if widths.len() < 2 {
                widths = vec![64.0, 128.0];
            }
            for w in widths {
                let c = shrink(cfg, w, 4.0);
                let n = llama_params(&c);
                runs.push(ProbeRun { label: format!("width {w}"), spec: obj! { "decoder" => c }, recipe: with(&base, "max_steps", num(steps)), params: n, x: n });
            }
        }
        "lr_range" => {
            let lrs: Vec<f64> = args.get("lrs").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_else(|| vec![1e-4, 3e-4, 1e-3, 3e-3, 1e-2]);
            for lr in lrs {
                let r = with(&with(&base, "lr", Json::from(lr)), "max_steps", num(steps));
                runs.push(ProbeRun { label: format!("lr {lr:e}"), spec: small_spec.clone(), recipe: with(&r, "warmup", num((steps * 0.1).round())), params: small_params, x: lr });
            }
        }
        "overfit" => {
            let batch = base.get("batch").and_then(Json::as_f64).unwrap_or(8.0).clamp(1.0, 16.0);
            let mut r = with(&base, "max_steps", num(steps));
            r.insert("rows", num(batch));
            r.insert("batch", num(batch));
            r.insert("warmup", 5);
            r.insert("clip", 0.0);
            r.insert("weight_decay", 0.0);
            r.insert("schedule", "constant");
            runs.push(ProbeRun { label: "one batch".into(), spec: small_spec.clone(), recipe: r, params: small_params, x: 0.0 });
        }
        "search" => {
            let list = |k: &str, d: &[f64]| args.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect::<Vec<_>>()).filter(|v| !v.is_empty()).unwrap_or_else(|| d.to_vec());
            let lrs = list("lrs", &[3e-4, 1e-3, 3e-3]);
            let batches = list("batches", &[8.0, 32.0]);
            let mut grid: Vec<(f64, f64)> = lrs.iter().flat_map(|l| batches.iter().map(move |b| (*l, *b))).collect();
            if args.get("mode").and_then(Json::as_str) == Some("random") {
                let trials = args.get("trials").and_then(Json::as_i64).unwrap_or(4).max(1) as usize;
                let mut rng = modeldive_engine::train::params::Rng::new(args.get("seed").and_then(Json::as_i64).unwrap_or(0) as u64);
                let (lo, hi) = (lrs.iter().cloned().fold(f64::INFINITY, f64::min).ln(), lrs.iter().cloned().fold(0.0, f64::max).ln());
                grid = (0..trials).map(|_| ((lo + (hi - lo) * rng.uniform() as f64).exp(), batches[rng.below(batches.len())])).collect();
            }
            for (i, (lr, b)) in grid.into_iter().enumerate() {
                let r = with(&with(&with(&base, "lr", Json::from(lr)), "batch", num(b)), "max_steps", num(steps));
                runs.push(ProbeRun { label: format!("lr {lr:.1e} · batch {b}"), spec: small_spec.clone(), recipe: r, params: small_params, x: i as f64 });
            }
        }
        other => return Err(format!("unknown probe \"{other}\" (pilot, lr_range, overfit, search)")),
    }
    Ok(runs)
}

/// Least squares on log L = log a − b log N; returns (a, b, residual sd in log space).
pub fn fit_power(points: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let p: Vec<(f64, f64)> = points.iter().filter(|(n, l)| *n > 0.0 && *l > 0.0 && l.is_finite()).map(|(n, l)| (n.ln(), l.ln())).collect();
    if p.len() < 2 {
        return None;
    }
    let m = p.len() as f64;
    let (mx, my) = (p.iter().map(|q| q.0).sum::<f64>() / m, p.iter().map(|q| q.1).sum::<f64>() / m);
    let sxx: f64 = p.iter().map(|q| (q.0 - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let slope = p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum::<f64>() / sxx;
    let icpt = my - slope * mx;
    let rss: f64 = p.iter().map(|q| (q.1 - icpt - slope * q.0).powi(2)).sum();
    let sd = if p.len() > 2 { (rss / (m - 2.0)).sqrt() } else { 0.05 };
    Some((icpt.exp(), -slope, sd))
}

/// The probe's verdict from the final loss of each run (mean of the last 5 steps).
pub fn summarise(kind: &str, runs: &[ProbeRun], curves: &[Vec<(usize, f32)>], target_params: f64) -> Json {
    let tail = |c: &Vec<(usize, f32)>| -> f64 {
        let k = c.len().clamp(1, 5);
        if c.is_empty() {
            f64::NAN
        } else {
            c[c.len() - k..].iter().map(|x| x.1 as f64).sum::<f64>() / k as f64
        }
    };
    let finals: Vec<f64> = curves.iter().map(tail).collect();
    let rows = Json::Array(runs.iter().zip(&finals).map(|(r, l)| obj! { "label" => r.label.as_str(), "params" => num(r.params), "x" => r.x, "final_loss" => if l.is_finite() { Json::from(*l) } else { Json::Null } }).collect());
    let mut out = obj! { "kind" => kind, "runs" => rows };
    match kind {
        "pilot" => {
            let pts: Vec<(f64, f64)> = runs.iter().zip(&finals).map(|(r, l)| (r.params, *l)).collect();
            if let Some((a, b, sd)) = fit_power(&pts) {
                let pred = a * target_params.powf(-b);
                // ±2 sd in log space, widened by how far the extrapolation reaches.
                let reach = (target_params / pts.iter().map(|p| p.0).fold(0.0, f64::max).max(1.0)).ln().max(0.0);
                let w = 2.0 * sd * (1.0 + reach / 3.0);
                out.insert("fit", obj! { "a" => a, "b" => b, "residual_sd" => sd, "target_params" => num(target_params), "predicted_loss" => pred, "low" => pred * (-w).exp(), "high" => pred * w.exp(),
                                        "note" => "Fit on short pilot runs at equal steps; the forecast is for the same number of steps and the same data. Treat the interval as rough." });
            }
        }
        "lr_range" | "search" => {
            if let Some((i, l)) = finals.iter().enumerate().filter(|(_, l)| l.is_finite()).min_by(|a, b| a.1.total_cmp(b.1)) {
                out.insert("best", obj! { "label" => runs[i].label.as_str(), "final_loss" => *l, "lr" => runs[i].recipe.get("lr").cloned().unwrap_or(Json::Null), "batch" => runs[i].recipe.get("batch").cloned().unwrap_or(Json::Null) });
            }
            let diverged: Vec<Json> = runs.iter().zip(curves).filter(|(_, c)| c.iter().any(|x| !x.1.is_finite()) || c.last().zip(c.first()).is_some_and(|(l, f)| l.1 > f.1 * 1.5)).map(|(r, _)| Json::from(r.label.as_str())).collect();
            out.insert("diverged", Json::Array(diverged));
        }
        "overfit" => {
            let first = curves.first().and_then(|c| c.first()).map_or(f64::NAN, |x| x.1 as f64);
            let last = finals.first().copied().unwrap_or(f64::NAN);
            let pass = last.is_finite() && (last < 0.2 * first || last < 0.05);
            out.insert("first_loss", first);
            out.insert("final_loss", last);
            out.insert("passed", pass);
            out.insert("meaning", if pass { "The network can memorise one batch: gradients flow and the loss is wired correctly." } else { "The network could not memorise one batch: look for a learning rate far off, a frozen or dead part, or a loss/label mismatch." });
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_fit_recovers_a_law() {
        let pts: Vec<(f64, f64)> = [1e5, 4e5, 1.6e6].iter().map(|n: &f64| (*n, 20.0 * n.powf(-0.1))).collect();
        let (a, b, sd) = fit_power(&pts).unwrap();
        assert!((a - 20.0).abs() < 1e-6 && (b - 0.1).abs() < 1e-9 && sd < 1e-9);
    }

    #[test]
    fn plans_for_each_kind() {
        let reg = Registry::builtin();
        let d = reg.template("tiny_llm").unwrap().design.clone();
        let recipe = super::super::estimate::recipe_defaults(&d);
        let p = plan("pilot", &d, &reg, &recipe, &Json::object()).unwrap();
        assert_eq!(p.len(), 2, "{:?}", p.iter().map(|r| &r.label).collect::<Vec<_>>());
        assert!(p[0].params < p[1].params);
        assert_eq!(plan("lr_range", &d, &reg, &recipe, &Json::object()).unwrap().len(), 5);
        let o = plan("overfit", &d, &reg, &recipe, &Json::object()).unwrap();
        assert_eq!(o[0].recipe.get("rows").and_then(Json::as_i64), Some(16));
        let s = plan("search", &d, &reg, &recipe, &obj! { "mode" => "random", "trials" => 3 }).unwrap();
        assert_eq!(s.len(), 3);
        let big = reg.template("llama2_7b").unwrap().design.clone();
        let p = plan("lr_range", &big, &reg, &recipe, &Json::object()).unwrap();
        assert!(p[0].params < 5e6, "probes shrink big models: {}", p[0].params);
        let cnn = reg.template("vit_b16").unwrap().design.clone();
        assert!(plan("overfit", &cnn, &reg, &recipe, &Json::object()).is_err());
        assert!(super::super::llama_config(&d, &reg).is_some());
    }
}
