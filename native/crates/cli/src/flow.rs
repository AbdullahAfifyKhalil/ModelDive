//! `MODELDIVE_STEPS` for the snapshot command: a scripted walk through several views of the real
//! app in one process, to test hand-offs between them. Steps are separated by `|`:
//!
//! - `go VIEW` — open a view (as the sidebar or palette would; it enters the history)
//! - `act VIEW ACTION {json}` — one of a view's actions (as the assistant and palette do; `_` for spaces in VIEW)
//! - `call CAPABILITY {json}` — an app capability (assistant.open, assistant.state…)
//! - `input SCRIPT` — pointer and key events, in the MODELDIVE_INPUT language
//! - `back` / `forward` — ⌘[ / ⌘]
//! - `settle` — draw until background work is done
//! - `snap FILE.png` — draw and save a picture (after settling); `shot FILE.png` — without settling
//! - `film SECONDS EACH PREFIX` — let the page run and save a picture every EACH seconds
//!
//! Every step's record says which view is showing, the shared workspace and what the view tells
//! the assistant, so a test can check the selection travelled.

use modeldive_core::{obj, Json};

/// Draw until nothing is running (or `secs` pass).
fn settle(studio: &mut modeldive_studio::Studio, w: f32, h: f32, dark: bool, secs: u64) -> modeldive_ui::Canvas {
    let started = std::time::Instant::now();
    let mut canvas = modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &[]);
    let mut quiet = 0;
    while started.elapsed().as_secs() < secs {
        std::thread::sleep(std::time::Duration::from_millis(120));
        canvas = modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &[]);
        if modeldive_ui::App::busy(studio) {
            quiet = 0;
        } else {
            quiet += 1;
            if quiet > 4 {
                break;
            }
        }
    }
    canvas
}

fn record(studio: &modeldive_studio::Studio, step: &str) -> Json {
    let view = studio.current();
    obj! { "step" => step, "view" => view, "workspace" => studio.workspace().to_json(), "context" => studio.view_context(view), "rects" => modeldive_studio::shell::ask::rects_json() }
}

pub fn run(studio: &mut modeldive_studio::Studio, script: &str, w: f32, h: f32, dark: bool) -> Json {
    let mut out = Vec::new();
    for step in script.split('|').map(str::trim).filter(|s| !s.is_empty()) {
        let (cmd, rest) = step.split_once(' ').unwrap_or((step, ""));
        match cmd {
            "go" => studio.go(modeldive_studio::workspace::Target { view: rest.trim().to_string(), ..Default::default() }),
            // `open VIEW {"layer":3,"token":2,"prompt":"…","file":"…","run":true}`: what choosing
            // a view in an "Open in…" menu does.
            "open" => {
                let (view, json) = rest.split_once('{').map(|(v, j)| (v.trim(), format!("{{{j}"))).unwrap_or((rest.trim(), "{}".into()));
                let j = Json::parse(&json).unwrap_or_else(|_| Json::object());
                let n = |k: &str| j.get(k).and_then(Json::as_i64).filter(|v| *v >= 0).map(|v| v as usize);
                let st = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
                studio.go(modeldive_studio::workspace::Target { view: view.to_string(), layer: n("layer"), head: n("head"), unit: n("unit"), token: n("token"), tensor: st("tensor"), prompt: st("prompt"), file: st("file"), term: st("term"), run: j.get("run").and_then(Json::as_bool).unwrap_or(false), ..Default::default() });
            }
            // `cancel`: what the jobs popover's Cancel does, for every running job.
            "cancel" => {
                let active = modeldive_studio::jobs::active();
                let ids: Vec<u64> = active.iter().map(|a| a.id).collect();
                let what: Vec<Json> = active.iter().map(|a| Json::from(format!("{} {}", a.label, a.message))).collect();
                for id in &ids {
                    modeldive_studio::jobs::cancel(*id);
                }
                out.push(obj! { "step" => step, "cancelled" => Json::Array(what) });
                continue;
            }
            // `wait MS`: let background work run for a while, then draw a frame.
            "wait" => {
                std::thread::sleep(std::time::Duration::from_millis(rest.trim().parse().unwrap_or(500)));
                modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &crate::input_script("move 1,1"));
            }
            "act" => {
                let mut p = rest.splitn(3, ' ');
                let (view, action) = (p.next().unwrap_or(""), p.next().unwrap_or(""));
                let args = p.next().and_then(|j| Json::parse(j).ok()).unwrap_or_else(Json::object);
                // Views with a space in their name are written with `_` (Architecture_map).
                let said = studio.act(&view.replace('_', " "), action, &args).unwrap_or_default();
                out.push(obj! { "step" => step, "said" => said });
                continue;
            }
            // `call CAPABILITY {json}`: an app capability, as the API calls it (assistant.open…).
            "call" => {
                let (name, json) = rest.split_once(' ').unwrap_or((rest.trim(), "{}"));
                let args = Json::parse(json).unwrap_or_else(|_| Json::object());
                let result = match modeldive_studio::catalog::app_caps::call(studio, name.trim(), &args) {
                    Some(Ok(modeldive_studio::catalog::owner::Outcome::Done(v))) => v.json,
                    Some(Ok(_)) => Json::from("pending"),
                    Some(Err(e)) => Json::from(format!("error ({}): {}", e.code, e.message)),
                    None => Json::from("unknown capability"),
                };
                modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &[]);
                out.push(obj! { "step" => step, "result" => result, "rects" => modeldive_studio::shell::ask::rects_json() });
                continue;
            }
            "input" => {
                let frames = crate::input_script(rest);
                modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &frames);
            }
            "back" => {
                studio.back();
            }
            "forward" => {
                studio.forward();
            }
            "settle" => {
                settle(studio, w, h, dark, 600);
            }
            // `shot FILE.png`: draw once and save without waiting for background work (a job
            // caught in progress).
            "shot" => {
                let canvas = modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &[]);
                if let Err(e) = std::fs::write(rest.trim(), modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h)) {
                    out.push(obj! { "step" => step, "error" => e.to_string() });
                    continue;
                }
            }
            // `film SECONDS EACH PREFIX`: let the page run for some seconds of its own time and save
            // a picture every EACH seconds (PREFIX-0.png, PREFIX-1.png…), to see what moves.
            "film" => {
                let mut p = rest.splitn(3, ' ');
                let mut number = |or: f64| p.next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(or);
                let (seconds, each) = (number(2.0).clamp(0.1, 120.0), number(0.5).max(0.05));
                let prefix = p.next().unwrap_or("film").trim().to_string();
                for k in 0..=(seconds / each) as usize {
                    // The clock goes on from picture to picture; the frames between are drawn too,
                    // as pages move by the time since they were last drawn.
                    let from = 1.0 + (k as f64 - 1.0).max(0.0) * each;
                    let to = 1.0 + k as f64 * each;
                    let n = (((to - from) * 30.0).ceil() as usize).max(1);
                    let frames: Vec<modeldive_ui::Input> = (1..=n).map(|i| modeldive_ui::Input { time: from + (to - from) * i as f64 / n as f64, mouse: (1.0, 1.0), ..Default::default() }).collect();
                    let canvas = modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &frames);
                    let _ = std::fs::write(format!("{prefix}-{k}.png"), modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h));
                }
            }
            "snap" => {
                let canvas = settle(studio, w, h, dark, 600);
                if let Err(e) = std::fs::write(rest.trim(), modeldive_ui::png::encode(&canvas.px, canvas.w, canvas.h)) {
                    out.push(obj! { "step" => step, "error" => e.to_string() });
                    continue;
                }
            }
            _ => {
                out.push(obj! { "step" => step, "error" => "unknown step" });
                continue;
            }
        }
        // Draw once so the view reacts to what just happened.
        modeldive_ui::render_offscreen(studio, w, h, 2.0, dark, &[]);
        out.push(record(studio, step));
    }
    Json::Array(out)
}
