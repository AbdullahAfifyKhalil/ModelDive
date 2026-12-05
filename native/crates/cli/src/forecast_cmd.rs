//! `modeldive forecast MODEL INPUT [h=N] [samples=N] [seed=S] [context=N] [target=COL] [time=COL]
//! [mode=forecast|forced|tokens|logits]`: run a time-series forecaster.
//!
//! INPUT is a CSV (pick `target=` and optionally `time=` columns) or a JSON object
//! `{channels: [[...]], time_features?: [[...]], static_categorical?: [..], static_real?: [..],
//! future?: [[...]], decoder?: [..]}` (the parity scripts write these).

use modeldive_core::{obj, Error, Json, Result};
use modeldive_engine::ts::{Forecaster, Input, Options, Runner, Table};

fn arr(v: &[f32]) -> Json {
    Json::Array(v.iter().map(|x| Json::from(*x as f64)).collect())
}

fn floats(j: &Json) -> Vec<f32> {
    j.as_array().map(|a| a.iter().map(|v| v.as_f64().map(|x| x as f32).unwrap_or(f32::NAN)).collect()).unwrap_or_default()
}

pub fn forecast_cmd(model: &std::path::Path, input: &str, rest: &[String]) -> Result<Json> {
    let opt = |k: &str| rest.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let m = Forecaster::open(model)?;
    let text = std::fs::read_to_string(input)?;
    let mode = opt("mode").unwrap_or_else(|| "forecast".into());
    let h: usize = opt("h").and_then(|v| v.parse().ok()).unwrap_or(0);
    let (inp, j) = if input.ends_with(".json") {
        let j = Json::parse(&text)?;
        let channels = j.get("channels").and_then(Json::as_array).map(|a| a.iter().map(floats).collect()).unwrap_or_default();
        let time_features = j.get("time_features").and_then(Json::as_array).map(|a| a.iter().map(floats).collect());
        let sc = j.get("static_categorical").map(floats).unwrap_or_default().into_iter().map(|v| v as usize).collect();
        let sr = j.get("static_real").map(floats).unwrap_or_default();
        (Input { channels, time_features, static_categorical: sc, static_real: sr }, j)
    } else {
        let t = Table::parse(&text);
        let target = opt("target").and_then(|n| t.find(&n)).or_else(|| (0..t.names.len()).rev().find(|&i| t.is_numeric(i))).ok_or_else(|| Error::new("No numeric column"))?;
        let time = opt("time").and_then(|n| t.find(&n)).or_else(|| t.time_column());
        let mut targets = vec![target];
        if m.channels() > 1 {
            targets = (0..t.names.len()).filter(|&i| t.is_numeric(i)).collect();
        }
        (m.input_from_table(&t, &targets, time, h), Json::object())
    };
    match mode.as_str() {
        "tokens" => {
            let Runner::Chronos(c) = &m.runner else { return Err(Error::new("tokens: Chronos models only")) };
            let ch = inp.channels.first().ok_or_else(|| Error::new("input has no channels"))?;
            let t = c.tokenize(ch);
            Ok(obj! { "ids" => Json::Array(t.ids.iter().map(|v| Json::from(*v as i64)).collect()), "scale" => t.scale as f64 })
        }
        "logits" => {
            let Runner::Chronos(c) = &m.runner else { return Err(Error::new("logits: Chronos models only")) };
            let ch = inp.channels.first().ok_or_else(|| Error::new("input has no channels"))?;
            let t = c.tokenize(ch);
            let dec: Vec<u32> = floats(j.get("decoder").unwrap_or(&Json::Null)).into_iter().map(|v| v as u32).collect();
            let l = c.forced_logits(&t.ids, &dec)?;
            Ok(obj! { "logits" => arr(&l), "vocab" => c.w.vocab as f64 })
        }
        "forced" => {
            let future: Option<Vec<Vec<f32>>> = j.get("future").and_then(Json::as_array).map(|a| a.iter().map(floats).collect());
            let d = match &m.runner {
                Runner::Tst(t) => t.forced(&inp, future.as_deref())?,
                Runner::PatchTst(p) => {
                    let f = p.forecast(&inp, &Options { horizon: p.prediction, samples: 1, channel: opt("channel").and_then(|v| v.parse().ok()).unwrap_or(0), ..Default::default() }, &mut |_| modeldive_engine::inspect::Flow::Continue)?;
                    if f.point {
                        let pt = f.samples.first().ok_or_else(|| Error::new("forecast produced no samples"))?;
                        return Ok(obj! { "point" => arr(pt) });
                    }
                    f.dists
                }
                Runner::Bolt(b) => {
                    let ch = inp.channels.first().ok_or_else(|| Error::new("input has no channels"))?;
                    let (q, _, _, _, _, _) = b.window(ch, false)?;
                    return Ok(obj! { "quantiles" => Json::Array(q.iter().map(|r| arr(r)).collect()) });
                }
                _ => return Err(Error::new("forced: not for this model")),
            };
            let p: Vec<Json> = d.iter().map(|d| Json::Array(vec![Json::from(d.p[0] as f64), Json::from(d.p[1] as f64), Json::from(d.p[2] as f64), Json::from(d.loc as f64), Json::from(d.scale as f64)])).collect();
            Ok(obj! { "params" => Json::Array(p), "kind" => d.first().map(|d| d.kind.title()).unwrap_or("") })
        }
        _ => {
            let samples: usize = opt("samples").and_then(|v| v.parse().ok()).unwrap_or(20);
            let seed: u64 = opt("seed").and_then(|v| v.parse().ok()).unwrap_or(0);
            let o = Options { horizon: h, samples, seed, context: opt("context").and_then(|v| v.parse().ok()), channel: opt("channel").and_then(|v| v.parse().ok()).unwrap_or(0) };
            let f = m.forecast(&inp, &o)?;
            let qs = [0.05f32, 0.1, 0.5, 0.9, 0.95];
            let mut out = obj! {
                "model" => m.describe(),
                "horizon" => f.horizon as f64,
                "context_start" => f.context_start as f64,
                "point" => arr(&f.point_forecast()),
                "seconds" => f.seconds,
            };
            out.insert("quantiles", Json::Object(qs.iter().map(|q| (format!("{q}"), arr(&f.quantiles(*q)))).collect()));
            if rest.iter().any(|a| a == "samples") {
                out.insert("samples", Json::Array(f.samples.iter().map(|s| arr(s)).collect()));
            }
            Ok(out)
        }
    }
}
