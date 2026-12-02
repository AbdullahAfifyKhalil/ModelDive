//! Model surgery by conversation (ROADMAP F35), Agent tracer (F49) and shareable replays (F45)
//! without a hosted model: the plan, the write confirmations the assistant would ask for, a
//! franken-model copy built through the catalog, the parity check with before / after, the
//! record opened as a trace, and a recording exported as one HTML page. Neutral behaviour only.

use std::time::Duration;

use modeldive_core::{obj, Json};
use modeldive_studio::catalog::headless;

#[test]
fn surgery_plans_asks_checks_and_traces() {
    let dir = std::env::temp_dir().join(format!("modeldive-surgery-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);

    // The changes surgery makes all wait for the user's yes in the assistant; the plan does not.
    let caps = modeldive_studio::Studio::new(None).capabilities();
    let cap = |n: &str| caps.iter().find(|c| c.name == n).unwrap_or_else(|| panic!("no capability {n}"));
    for n in ["view.franken_model.build", "view.edit.apply", "view.convert.lora", "view.convert.quantize", "view.convert.cast", "view.convert.merge"] {
        assert!(modeldive_studio::assistant::needs_yes(cap(n)), "{n} must ask first");
    }
    for n in ["view.model_surgery.plan", "view.model_surgery.check", "view.agent_lab.source"] {
        assert!(!modeldive_studio::assistant::needs_yes(cap(n)), "{n} should not ask");
    }

    let h = headless::spawn(None, false).expect("owner");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let call = |name: &str, args: Json| h.handle.call_wait(name, args, "test", Duration::from_secs(300), &mut |_, _| true).unwrap_or_else(|e| panic!("{name}: {} {}", e.code, e.message)).json;
    call("model.open", obj! { "path" => model });

    let out = dir.join("surgery").join("copy");
    let slices = format!("{model}:0-2");
    let plan = Json::Array(vec![obj! { "tool" => "view_franken_model_build", "args" => obj! { "slices" => slices.clone(), "output" => out.display().to_string() }, "why" => "copy both layers" }]);
    let said = call("view.model_surgery.plan", obj! { "request" => "copy the model", "steps" => plan });
    assert!(format!("{said:?}").contains("plan of 1 steps"), "{said:?}");

    // What the assistant does after the user allows the step: the call, then its report.
    let r = call("view.franken_model.build", obj! { "slices" => slices, "output" => out.display().to_string() });
    modeldive_studio::views::creative6::observe("view.franken_model.build", false, &r.to_compact(), 0.5);
    assert!(out.exists(), "franken build wrote nothing: {r:?}");

    let checked = call("view.model_surgery.check", obj! { "converted" => out.display().to_string() });
    let data = checked.get("data").cloned().unwrap_or(Json::Null);
    let verdict = data.get("parity").and_then(|p| p.get("verdict")).and_then(Json::as_str).unwrap_or("").to_string();
    assert_eq!(verdict, "identical", "{checked:?}");
    assert_eq!(data.get("steps").and_then(Json::as_array).and_then(|a| a.first()).and_then(|s| s.get("status")).and_then(Json::as_str), Some("done"));
    let before = data.get("before").and_then(|b| b.get("parameters")).and_then(Json::as_i64);
    assert!(before.is_some() && before == data.get("after").and_then(|b| b.get("parameters")).and_then(Json::as_i64), "{data:?}");

    // A shallower copy (the real Sonnet run's request: keep layer 0 only) is still compared:
    // same vocabulary, different depth.
    let half = dir.join("surgery").join("layer0");
    call("view.franken_model.build", obj! { "slices" => format!("{model}:0-1"), "output" => half.display().to_string() });
    let c2 = call("view.model_surgery.check", obj! { "converted" => half.display().to_string() });
    let p2 = c2.get("data").and_then(|d| d.get("parity")).cloned().unwrap_or(Json::Null);
    assert!(p2.get("error").is_none() && p2.get("kld_mean").and_then(Json::as_f64).is_some_and(|k| k > 0.0), "{p2:?}");
    assert_eq!(c2.get("data").and_then(|d| d.get("after")).and_then(|a| a.get("layers")).and_then(Json::as_i64), Some(1));

    // The record opens as a trace in Agent lab.
    let rec = modeldive_studio::results::load("surgery").into_iter().next().expect("surgery record");
    assert!(modeldive_studio::agentlab::traceable(&rec));
    let run = modeldive_studio::agentlab::from_record(&rec).expect("trace");
    assert_eq!(run.nodes.len(), 3, "request, build, verdict");
    let shown = call("view.agent_lab.source", obj! { "run" => format!("result:{}", rec.id) });
    assert!(format!("{shown:?}").contains("3 nodes"), "{shown:?}");

    // A recording as a shareable page.
    let mut rec = modeldive_studio::recordings::Recording::new("Train", "test run", "tiny");
    for i in 0..10 {
        rec.frames.push(modeldive_studio::recordings::Frame { t: i as f64, step: i, fraction: 0.1 * i as f32, note: String::new(), values: vec![("loss".into(), 1.0 / (1.0 + i as f64))] });
    }
    let p = modeldive_studio::recordings::export(&rec, "html").expect("html");
    let page = std::fs::read_to_string(&p).unwrap();
    assert!(page.contains("<!doctype html>") && page.contains("\"loss\"") && !page.contains("<script src"));
    let _ = std::fs::remove_dir_all(&dir);
}
