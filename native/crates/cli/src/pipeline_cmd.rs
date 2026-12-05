//! `modeldive pipeline run|validate|export|script|templates`: canvas pipelines without a window.

use std::sync::Arc;
use std::time::Duration;

use modeldive_core::{obj, Error, Json, Result};
use modeldive_studio::catalog::headless;
use modeldive_studio::pipeline::exec::{Opts, Shared, Status, Target};
use modeldive_studio::pipeline::{caps, script, templates, Pipeline};

fn flag<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>> {
    let Some(i) = args.iter().position(|a| a == name) else {
        return Ok(None);
    };
    let val = args
        .get(i + 1)
        .filter(|v| !v.starts_with("--"))
        .map(String::as_str)
        .ok_or_else(|| Error::new(format!("{name} requires a value")))?;
    Ok(Some(val))
}

/// The pipeline: FILE.mdpipe, or `--template ID`.
fn pipeline(args: &[String]) -> Result<Pipeline> {
    if let Some(t) = flag(args, "--template")? {
        return templates::build(t).ok_or_else(|| Error::new(format!("no template {t}; try: modeldive pipeline templates")));
    }
    let f = args.get(2).filter(|a| !a.starts_with("--")).ok_or_else(|| Error::new("usage: modeldive pipeline run FILE.mdpipe|--template ID [--set name=value]… [--target only|upto --node N] [--json] [--script out.sh] [--no-store]"))?;
    Pipeline::load(std::path::Path::new(f)).map_err(Error::new)
}

fn overrides(args: &[String]) -> Vec<(String, Json)> {
    args.iter().enumerate().filter(|(_, a)| *a == "--set").filter_map(|(i, _)| args.get(i + 1)).filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_string(), Json::parse(v).ok().filter(|j| !matches!(j, Json::Str(_))).unwrap_or_else(|| Json::from(v)))).collect()
}

pub fn run(args: &[String]) -> Result<crate::CliOut> {
    match args.get(1).map(String::as_str) {
        Some("templates") => Ok(crate::CliOut::Json(Json::Array(templates::TEMPLATES.iter().map(|(id, t, d)| obj! { "id" => *id, "title" => *t, "description" => *d }).collect()))),
        Some("validate") => {
            let p = pipeline(args)?;
            let mut c = modeldive_studio::catalog::standard();
            c.extend(caps::capabilities());
            let issues: Vec<Json> = p.validate(&c).into_iter().map(|i| obj! { "block" => i.node.map(Json::from).unwrap_or(Json::Null), "message" => i.message, "error" => i.error }).collect();
            Ok(crate::CliOut::Json(obj! { "ok" => !issues.iter().any(|i| i.get("error") == Some(&Json::Bool(true))), "issues" => Json::Array(issues) }))
        }
        Some("export") => {
            let p = pipeline(args)?;
            let mut c = modeldive_studio::catalog::standard();
            c.extend(caps::capabilities());
            let text = script::export(&p, &script::dry_calls(&p, &c, &overrides(args)), true);
            match flag(args, "--out")? {
                Some(f) => {
                    std::fs::write(f, &text)?;
                    Ok(crate::CliOut::Json(obj! { "written" => f }))
                }
                None => Ok(crate::CliOut::Raw(text)),
            }
        }
        Some("script") => {
            // modeldive pipeline script FILE.sh: every `modeldive call` line in one app session.
            let f = args.get(2).ok_or_else(|| Error::new("usage: modeldive pipeline script FILE.sh"))?;
            let text = std::fs::read_to_string(f)?;
            let h = headless::spawn(None, false).map_err(Error::new)?;
            let mut caller = modeldive_studio::pipeline::exec::HandleCaller { handle: h.handle.clone(), cancel: Default::default(), origin: "cli".into() };
            let calls = script::run(&text, &mut caller, &mut |i, n, name| eprintln!("[{}/{}] {name}", i + 1, n))?;
            Ok(crate::CliOut::Json(obj! { "ok" => calls.iter().all(|c| c.ok), "calls" => Json::Array(calls.into_iter().map(|c| obj! { "name" => c.name, "args" => c.args, "ok" => c.ok, "result" => c.result }).collect()) }))
        }
        Some("run") => {
            let p = pipeline(args)?;
            let target = match flag(args, "--target")? {
                None => Target::All,
                Some(t @ ("only" | "upto")) => {
                    let raw = flag(args, "--node")?.ok_or_else(|| Error::new(format!("--target {t} requires --node N")))?;
                    let n: u32 = raw.parse().map_err(|_| Error::new(format!("--node must be a block number, not {raw:?}")))?;
                    if t == "only" { Target::Only(n) } else { Target::UpTo(n) }
                }
                Some(other) => return Err(Error::new(format!("unknown --target {other:?} (expected only or upto)"))),
            };
            let script_out = flag(args, "--script")?;
            let h = headless::spawn(None, false).map_err(Error::new)?;
            let state: Shared = Default::default();
            let opts = Opts { target, overrides: overrides(args), ..Default::default() };
            // Statuses on stderr as they change.
            let (s2, done) = (state.clone(), Arc::new(std::sync::atomic::AtomicBool::new(false)));
            let d2 = done.clone();
            let names: Vec<(u32, String)> = p.nodes.iter().map(|n| (n.id, n.kind.slug())).collect();
            let watcher = std::thread::spawn(move || {
                let mut last: std::collections::HashMap<u32, String> = Default::default();
                while !d2.load(std::sync::atomic::Ordering::SeqCst) {
                    if let Ok(s) = s2.lock() {
                        for (id, name) in &names {
                            let st = s.status(*id);
                            let label = match &st {
                                Status::Running { progress, message } => format!("running {:.0}% {message}", progress * 100.0),
                                Status::Failed(e) => format!("failed: {e}"),
                                Status::Skipped(e) => format!("skipped: {e}"),
                                other => other.slug().to_string(),
                            };
                            if last.get(id) != Some(&label) && !matches!(st, Status::Running { .. } if last.get(id).is_some_and(|l| l.starts_with("running"))) {
                                eprintln!("#{id} {name}: {label}");
                                last.insert(*id, label);
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
            });
            let (report, rec) = caps::run_with_handle(&p, &h.handle, &opts, &state, !args.iter().any(|a| a == "--no-store"));
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = watcher.join();
            let s = state.lock().map_err(|_| Error::new("lost the run state"))?;
            if let Some(f) = script_out {
                std::fs::write(f, script::export(&p, &s.log, false))?;
            }
            let caps_list = caps::catalog_of(&h.handle);
            let calls: Vec<Json> = s.log.iter().map(|c| obj! { "name" => c.name.clone(), "args" => c.args.clone(), "ok" => c.ok, "result" => c.result.clone() }).collect();
            Ok(crate::CliOut::Json(obj! { "pipeline" => p.name.clone(), "ok" => report.ok(), "report" => caps::report_json(&report), "record" => rec.map(Json::from).unwrap_or(Json::Null), "blocks" => caps::blocks_json(&p, &caps_list, &s), "calls" => Json::Array(calls) }))
        }
        _ => Err(Error::new("usage: modeldive pipeline run|validate|export|script|templates …")),
    }
}
