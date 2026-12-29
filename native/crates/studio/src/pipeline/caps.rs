//! `pipeline.*` capabilities: list, validate, run (as a task whose calls go back through the
//! catalog), export as a script and run a script — over the API, MCP, the assistant and the CLI.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use modeldive_core::{obj, Json};

use super::exec::{self, CheckedHandleCaller, HandleCaller, Opts, Report, RunState, Shared, Status, Target};
use super::{script, templates, Pipeline};
use crate::catalog::owner::{CallContext, Handle, Outcome};
use crate::catalog::pending::JobWait;
use crate::catalog::spec::{t, ActionSpec};
use crate::catalog::{CallError, Capability, Value, VERSION};
use crate::Studio;

fn source(a: ActionSpec) -> ActionSpec {
    a.path("path", "A pipeline file (.mdpipe).")
        .choice("template", "A built-in template instead of a file.", &["quantise_fidelity_bench", "finetune_lora_export", "direction_edit_compare", "dataset_classifier"])
        .any("pipeline", "The pipeline itself, as JSON (the .mdpipe format), instead of a file.")
        .str("record", "Replay the pipeline stored with this results-store record (a pipeline run).")
        .any("set", "Values for Parameter blocks by name, e.g. {\"model\": \"/models/qwen\"}.")
}

fn specs() -> Vec<(ActionSpec, bool)> {
    let report = t("object", "done, cached, failed, skipped, cancelled, seconds, errors [{block, error}].");
    vec![
        (ActionSpec::new("pipeline.list", "List pipelines", "The built-in pipeline templates (id, title, description) and the pipelines saved from the canvas (name, path).").read_only(), false),
        (source(ActionSpec::new("pipeline.validate", "Check a pipeline", "Check a pipeline without running it: unknown blocks, wires of the wrong type, loops, inputs with no value. Returns the issues and the order the blocks would run in.")).read_only(), false),
        (source(ActionSpec::new("pipeline.run", "Run a pipeline", "Run a pipeline (a file, a template, inline JSON, or one stored with a past run) as a graph: blocks in dependency order, one call at a time through the catalog (one model job at a time), unchanged blocks from the cache. Progress names the block running; the result has each block's status, error and outputs. The run is stored in the results store with the graph, so it can be replayed (record)."))
            .choice("target", "all (default), only (one block, inputs from this session's last run) or upto (a block and what it depends on).", &["all", "only", "upto"])
            .int("node", "The block id for target only / upto.").range(0.0, 1.0e9)
            .bool("store", "Keep the run in the results store (default true).")
            .long().returns("report", report).returns("blocks", t("array", "Per block: id, title, block, status, error, seconds, outputs.")).returns("record", t("string", "The results-store record id.")), false),
        (source(ActionSpec::new("pipeline.export_script", "Export a pipeline as a script", "Export a pipeline as a shell script of `modeldive call` lines: the calls of a stored run (record) exactly, or a dry run of the graph. Optionally written to a file."))
            .path("save_to", "Also write the script here.").bool("overwrite", "Replace an existing file.").returns("script", t("string", "The script.")), true),
        (ActionSpec::new("pipeline.run_script", "Run a pipeline script", "Run a script of `modeldive call` lines (as pipeline.export_script writes) in this app session, in order, stopping at the first failure.").path("path", "The script file.").str("text", "The script itself, instead of a file.").long().returns("calls", t("array", "Each call: name, args, ok, result.")), false),
    ]
}

pub fn capabilities() -> Vec<Capability> {
    specs()
        .into_iter()
        .map(|(a, writes)| Capability { name: a.name.to_string(), version: VERSION, title: a.label.to_string(), description: a.description.to_string(), output: crate::catalog::spec::object(&a.result), params: a.params, long: a.long, read_only: a.read_only, open_world: false, writes, needs_model: false, model_optional: false, kinds: Vec::new(), view: None })
        .collect()
}

/// The pipeline an argument set names.
pub fn load(args: &Json) -> Result<Pipeline, CallError> {
    if let Some(j @ Json::Object(_)) = args.get("pipeline") {
        return Pipeline::from_json(j).map_err(CallError::bad);
    }
    if let Some(Json::Str(s)) = args.get("pipeline") {
        return Pipeline::from_json(&Json::parse(s).map_err(|e| CallError::bad(e.to_string()))?).map_err(CallError::bad);
    }
    if let Some(id) = args.get("record").and_then(Json::as_str) {
        let r = crate::results::load("pipeline").into_iter().find(|r| r.id == id).ok_or_else(|| CallError::new("not_found", format!("no pipeline run {id}")))?;
        return Pipeline::from_json(r.detail.get("pipeline").unwrap_or(&Json::Null)).map_err(CallError::bad);
    }
    if let Some(t) = args.get("template").and_then(Json::as_str) {
        return templates::build(t).ok_or_else(|| CallError::new("not_found", format!("no template {t}")));
    }
    if let Some(p) = args.get("path").and_then(Json::as_str) {
        let path = crate::catalog::util::readable(p)?;
        return Pipeline::load(&path).map_err(CallError::failed);
    }
    Err(CallError::bad("give path, template, pipeline or record"))
}

/// Parameter overrides from `set`.
pub fn overrides(args: &Json) -> Vec<(String, Json)> {
    args.get("set").and_then(Json::as_object).map(|o| o.to_vec()).unwrap_or_default()
}

/// The calls a stored run made (for the script), if `record` names one.
fn recorded_calls(args: &Json) -> Option<Vec<exec::CallRecord>> {
    let id = args.get("record").and_then(Json::as_str)?;
    let r = crate::results::load("pipeline").into_iter().find(|r| r.id == id)?;
    Some(r.detail.get("calls")?.as_array()?.iter().filter(|c| c.get("ok").and_then(Json::as_bool) != Some(false)).map(|c| exec::CallRecord { node: c.get("node").and_then(Json::as_i64).unwrap_or(0) as u32, name: c.get("name").and_then(Json::as_str).unwrap_or("").to_string(), args: c.get("args").cloned().unwrap_or(Json::object()), ok: true, result: Json::Null }).collect())
}

/// The blocks of a run as JSON.
pub fn blocks_json(p: &Pipeline, caps: &[Capability], s: &RunState) -> Json {
    Json::Array(
        p.nodes
            .iter()
            .map(|n| {
                let b = s.blocks.get(&n.id).cloned().unwrap_or_default();
                let err = match &b.status {
                    Status::Failed(e) | Status::Skipped(e) => e.clone(),
                    _ => String::new(),
                };
                let mut outs = Json::object();
                for (k, v) in &b.outputs {
                    outs.insert(k.clone(), v.clone());
                }
                obj! { "id" => n.id, "title" => n.display_title(caps), "block" => n.kind.slug(), "status" => b.status.slug(), "error" => err, "seconds" => b.seconds, "outputs" => outs }
            })
            .collect(),
    )
}

pub fn report_json(r: &Report) -> Json {
    obj! { "done" => r.done, "cached" => r.cached, "failed" => r.failed, "skipped" => r.skipped, "cancelled" => r.cancelled, "seconds" => r.seconds,
           "errors" => Json::Array(r.errors.iter().map(|(b, e)| obj! { "block" => *b, "error" => e.clone() }).collect()) }
}

/// The catalog a handle serves (a call first, so a fresh owner has listed it).
pub fn catalog_of(handle: &Handle) -> Vec<Capability> {
    let mut caps = handle.meta().caps;
    if caps.is_empty() {
        let _ = handle.call("app.info", Json::object(), "pipeline");
        caps = handle.meta().caps;
    }
    if caps.is_empty() {
        caps = crate::catalog::standard();
        caps.extend(capabilities());
    }
    caps
}

fn is_external_origin(origin: &str) -> bool {
    origin.starts_with("http")
        || origin.starts_with("mcp")
        || origin.starts_with("headset")
        || origin.starts_with("xr")
        || origin.starts_with("plugin:")
        || origin.starts_with("assistant")
}

/// Build the nested caller for a `pipeline.run` or `pipeline.run_script` invocation, threading the
/// invoking caller's identity/scopes/gate or failing closed if an external call lacks context.
fn pipeline_caller(handle: Handle, cancel: Arc<AtomicBool>, origin: &str, ctx: Option<CallContext>) -> Result<Box<dyn exec::Caller + Send>, CallError> {
    match ctx {
        Some(CallContext { caller, gate: Some(gate) }) => Ok(Box::new(CheckedHandleCaller {
            handle,
            cancel,
            origin: if origin.is_empty() { "pipeline".into() } else { format!("{origin} -> pipeline") },
            caller,
            gate,
        })),
        Some(CallContext { caller: Some(_), gate: None }) => {
            Err(CallError::new("forbidden", "missing authorization gate for pipeline execution"))
        }
        None | Some(CallContext { caller: None, gate: None }) if is_external_origin(origin) => {
            Err(CallError::new("forbidden", "missing caller authorization context for external pipeline execution"))
        }
        _ => Ok(Box::new(HandleCaller { handle, cancel, origin: if origin.is_empty() { "pipeline".into() } else { origin.to_string() } })),
    }
}

/// Run a pipeline through a catalog handle (the window's or a headless owner's) on this thread;
/// stores the run unless `store` is false. Returns the report and the record id.
pub fn run_with_handle(p: &Pipeline, handle: &Handle, opts: &Opts, state: &Shared, store: bool) -> (Report, Option<String>) {
    let caps = catalog_of(handle);
    let mut caller = HandleCaller { handle: handle.clone(), cancel: opts.cancel.clone(), origin: "pipeline".into() };
    let model = handle.meta().model.unwrap_or_default();
    run_with_caller(p, &caps, &mut caller, opts, state, store, &model)
}

/// Run through any caller and keep the run in the results store (with the graph).
pub fn run_with_caller(p: &Pipeline, caps: &[Capability], caller: &mut dyn exec::Caller, opts: &Opts, state: &Shared, store: bool, model: &str) -> (Report, Option<String>) {
    let report = exec::run(p, caps, caller, opts, state);
    let mut id = None;
    if store {
        if let Ok(s) = state.lock() {
            let rec = exec::record(p, &s, &report, model);
            if crate::results::append(&rec) {
                id = Some(rec.id.clone());
            }
        }
    }
    (report, id)
}

pub fn call(st: &mut Studio, name: &str, args: &Json) -> Option<Result<Outcome, CallError>> {
    if !name.starts_with("pipeline.") {
        return None;
    }
    let done = |j: Json| Ok(Outcome::Done(Value::json(j)));
    Some(match name {
        "pipeline.list" => done(obj! {
            "templates" => Json::Array(templates::TEMPLATES.iter().map(|(id, t, d)| obj! { "id" => *id, "title" => *t, "description" => *d }).collect()),
            "saved" => Json::Array(super::saved().into_iter().map(|(n, p)| obj! { "name" => n, "path" => p.display().to_string() }).collect()),
        }),
        "pipeline.validate" => load(args).and_then(|p| {
            let caps = crate::catalog::standard();
            let caps: Vec<Capability> = caps.into_iter().chain(capabilities()).collect();
            let issues: Vec<Json> = p.validate(&caps).into_iter().map(|i| obj! { "block" => i.node.map(Json::from).unwrap_or(Json::Null), "message" => i.message, "error" => i.error }).collect();
            done(obj! { "ok" => !issues.iter().any(|i| i.get("error").and_then(Json::as_bool) == Some(true)), "issues" => Json::Array(issues), "order" => p.topo_order().map(|o| Json::Array(o.into_iter().map(Json::from).collect())).unwrap_or(Json::Null), "blocks" => p.nodes.len() })
        }),
        "pipeline.export_script" => load(args).and_then(|p| {
            let (calls, dry) = match recorded_calls(args) {
                Some(c) => (c, false),
                None => (script::dry_calls(&p, &st.api_handle().map(|h| h.meta().caps).unwrap_or_else(crate::catalog::standard), &overrides(args)), true),
            };
            let text = script::export(&p, &calls, dry);
            let mut out = obj! { "script" => text.clone(), "calls" => calls.len(), "dry" => dry };
            if let Some(path) = args.get("save_to").and_then(Json::as_str) {
                let overwrite = args.get("overwrite").and_then(Json::as_bool).unwrap_or(false);
                let path = crate::catalog::util::writable(path, overwrite)?;
                crate::catalog::util::write_file_checked(&path, text.as_bytes(), overwrite)?;
                out.insert("written", path.display().to_string());
            }
            done(out)
        }),
        "pipeline.run" => (|| {
            let p = load(args)?;
            let Some(handle) = st.api_handle() else { return Err(CallError::new("unavailable", "the catalog is not running")) };
            let target = match (args.get("target").and_then(Json::as_str), args.get("node").and_then(Json::as_i64)) {
                (Some("only"), Some(n)) => Target::Only(n as u32),
                (Some("upto"), Some(n)) => Target::UpTo(n as u32),
                (Some("only" | "upto"), None) => return Err(CallError::bad("target only / upto needs node")),
                _ => Target::All,
            };
            let store = args.get("store").and_then(Json::as_bool).unwrap_or(true);
            let over = overrides(args);
            let cache = st.ctx.pipeline_cache.clone();
            let ctx = crate::catalog::owner::current_context();
            let origin = crate::catalog::owner::current_origin();
            // Fail closed synchronously if caller context is missing/invalid for an external call.
            let cancel = Arc::new(AtomicBool::new(false));
            let mut nested_caller = pipeline_caller(handle.clone(), cancel.clone(), &origin, ctx)?;
            Ok(Outcome::Pending(Box::new(JobWait::plain("Pipeline", move |prog, sink| {
                let state: Shared = Default::default();
                let finished = Arc::new(AtomicBool::new(false));
                // Watch the job's cancel and the run's progress from beside it.
                let (c2, f2, s2, pc, sk) = (cancel.clone(), finished.clone(), state.clone(), prog.clone(), sink.clone());
                let total = p.nodes.len().max(1);
                let watcher = std::thread::spawn(move || {
                    let mut seen = 0u64;
                    while !f2.load(Ordering::SeqCst) {
                        if pc.cancelled() {
                            c2.store(true, Ordering::SeqCst);
                        }
                        if let Ok(s) = s2.lock() {
                            if s.version != seen {
                                seen = s.version;
                                let fin = s.blocks.values().filter(|b| !matches!(b.status, Status::Queued | Status::Running { .. } | Status::Idle)).count();
                                let running = s.blocks.iter().find(|(_, b)| matches!(b.status, Status::Running { .. })).map(|(id, _)| *id);
                                pc.set(fin as f32 / total as f32, running.map(|r| format!("block {r} · block={r} · done={fin}")).unwrap_or_else(|| format!("done={fin}")));
                                if let Ok(mut q) = sk.lock() {
                                    q.push(obj! { "type" => "partial", "blocks" => Json::Array(s.blocks.iter().map(|(id, b)| obj! { "id" => *id, "status" => b.status.slug() }).collect()) });
                                }
                            }
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                });
                let opts = Opts { target, overrides: over, cache, cancel };
                let caps = catalog_of(&handle);
                let model = handle.meta().model.unwrap_or_default();
                let (report, rec) = run_with_caller(&p, &caps, nested_caller.as_mut(), &opts, &state, store, &model);
                finished.store(true, Ordering::SeqCst);
                let _ = watcher.join();
                if report.cancelled {
                    return Err("cancelled".into());
                }
                let caps = catalog_of(&handle);
                let s = state.lock().map_err(|_| "lost the run state".to_string())?;
                Ok(Value::json(obj! { "pipeline" => p.name.clone(), "ok" => report.ok(), "report" => report_json(&report), "blocks" => blocks_json(&p, &caps, &s), "record" => rec.map(Json::from).unwrap_or(Json::Null) }))
            }))))
        })(),
        "pipeline.run_script" => (|| {
            let text = match (args.get("text").and_then(Json::as_str), args.get("path").and_then(Json::as_str)) {
                (Some(t), _) => t.to_string(),
                (None, Some(p)) => std::fs::read_to_string(crate::catalog::util::readable(p)?).map_err(|e| CallError::failed(e.to_string()))?,
                _ => return Err(CallError::bad("give path or text")),
            };
            script::parse(&text).map_err(|e| CallError::bad(e.to_string()))?;
            let Some(handle) = st.api_handle() else { return Err(CallError::new("unavailable", "the catalog is not running")) };
            let ctx = crate::catalog::owner::current_context();
            let origin = crate::catalog::owner::current_origin();
            let mut nested_caller = pipeline_caller(handle, Default::default(), &origin, ctx)?;
            Ok(Outcome::Pending(Box::new(JobWait::plain("Pipeline script", move |prog, _| {
                let calls = script::run(&text, nested_caller.as_mut(), &mut |i, n, name| prog.set(i as f32 / n.max(1) as f32, name.to_string())).map_err(|e| e.to_string())?;
                let ok = calls.iter().all(|c| c.ok);
                Ok(Value::json(obj! { "ok" => ok, "calls" => Json::Array(calls.into_iter().map(|c| obj! { "name" => c.name, "args" => c.args, "ok" => c.ok, "result" => c.result }).collect()) }))
            }))))
        })(),
        _ => Err(CallError::new("not_found", format!("no capability named {name}"))),
    })
}
