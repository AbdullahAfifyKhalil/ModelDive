//! The capability API under `/v1` (and `/openapi.json`): every route is a catalog call.
//!
//! - `GET /v1/capabilities` — the catalog (`?applies=1`: only what applies to the open model)
//! - `POST /v1/call/{name}` — JSON arguments in, JSON result out. Long calls wait (up to
//!   `?timeout=` seconds, default 600); `?wait=0` returns 202 with the task at once; with
//!   `Accept: text/event-stream` the task's events stream, then the result.
//! - `GET /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/events` (SSE), `DELETE /v1/jobs/{id}`
//! - `GET /v1/snapshot/{view}.png?width=&height=&scale=&theme=&language=&settle_ms=`
//! - `GET /v1/models/current`, `/v1/results`, `/v1/results/{id}`, `/v1/workspace`, `/v1/views`,
//!   `/v1/log` (the audit log of calls)

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use modeldive_core::{obj, Json};

use super::http::{self, Request};
use super::ConnSlot;
use crate::catalog::clients::Caller;
use crate::catalog::confirm::Gate;
use crate::catalog::owner::{CallContext, Handle, Started};
use crate::catalog::scopes::Scope;
use crate::catalog::{CallError, Value};

fn fail(w: &mut impl Write, e: &CallError, cors: &[(&str, String)]) {
    http::json(w, e.status(), &e.to_json(), cors);
}

fn method_not_allowed(w: &mut impl Write, allow: &str, cors: &[(&str, String)]) {
    let mut h = cors.to_vec();
    h.push(("Allow", allow.into()));
    http::error_with(w, 405, "method_not_allowed", "method not allowed here", &h);
}

fn ok(w: &mut impl Write, j: &Json, cors: &[(&str, String)]) {
    http::json(w, 200, j, cors);
}

/// Who is calling and the checks that apply, for one request.
pub struct Who<'a> {
    pub caller: Option<Caller>,
    pub gate: &'a Gate,
}

impl Who<'_> {
    fn origin(&self) -> String {
        match &self.caller {
            Some(c) => format!("http [{}]", c.label()),
            None => "http".into(),
        }
    }
    fn ctx(&self) -> CallContext {
        CallContext { caller: self.caller.clone(), gate: Some(self.gate.clone()) }
    }
    fn check(&self, h: &Handle, name: &str, args: &Json) -> Result<(), CallError> {
        // Run spec::validate & check_paths BEFORE Gate::check / Confirmer::ask so invalid args
        // or forbidden paths never prompt the user.
        if let Some(cap) = h.meta().find(name) {
            crate::catalog::confirm::scopes_ok(self.caller.as_ref(), cap, args).inspect_err(|e| h.log_refused(&self.origin(), &cap.name, args, e))?;
        }
        let cap = h.preflight(name, args)?;
        self.gate
            .check(self.caller.as_ref(), &cap, args)
            .inspect_err(|e| h.log_refused(&self.origin(), &cap.name, args, e))
    }
}

fn quick(w: &mut impl Write, h: &Handle, who: &Who, name: &str, args: Json, cors: &[(&str, String)]) {
    if let Err(e) = who.check(h, name, &args) {
        return fail(w, &e, cors);
    }
    let started = match h.call_with_ctx(name, args, &who.origin(), Some(who.ctx())) {
        Ok(s) => s,
        Err(e) => return fail(w, &e, cors),
    };
    let res = match started {
        Started::Done(v) => Ok(v),
        Started::Task(id) => h.wait_task(id, Duration::from_secs(600), &mut |_, _| true),
    };
    match res {
        Ok(v) => ok(w, &v.with_image_inline(), cors),
        Err(e) => fail(w, &e, cors),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn handle(w: &mut impl Write, req: &Request, h: &Handle, port: u16, cors: &[(&str, String)], stop: &AtomicBool, who: &Who, slot: Option<&mut ConnSlot<'_>>) {
    let path = req.path.trim_end_matches('/');
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    let reads_only = matches!((req.method.as_str(), segs.as_slice()), ("GET", ["openapi.json"]) | ("GET", ["v1", "capabilities"]) | ("GET", ["v1", "jobs", _, "events"]));
    if segs == ["v1", "log"] {
        if let Some(c) = who.caller.as_ref().filter(|c| !c.scopes.contains(&Scope::Admin)) {
            return fail(w, &CallError::new("forbidden", format!("client \"{}\" lacks the admin scope needed for the audit log", c.name)), cors);
        }
    }
    if reads_only {
        if let Some(c) = who.caller.as_ref().filter(|c| !c.scopes.contains(&Scope::Read)) {
            return fail(w, &CallError::new("forbidden", format!("client \"{}\" lacks the read scope", c.name)), cors);
        }
    }
    match (req.method.as_str(), segs.as_slice()) {
        ("GET", ["openapi.json"]) => ok(w, &crate::catalog::openapi::document(&h.meta().caps, port), cors),
        ("GET", ["v1", "capabilities"]) => {
            let meta = h.meta();
            let only = req.param("applies").is_some_and(|v| v == "1" || v == "true");
            let caps: Vec<Json> = meta.caps.iter().filter(|c| !only || c.applies(meta.kind)).map(|c| c.to_json(meta.kind)).collect();
            ok(w, &obj! { "version" => crate::catalog::VERSION, "model" => meta.model.clone(), "kind" => meta.kind.map(crate::catalog::spec::kind_slug), "generation" => meta.generation, "count" => caps.len(), "capabilities" => Json::Array(caps) }, cors);
        }
        ("POST", ["v1", "call", name]) => call(w, req, h, who, name, cors, stop, slot),
        ("GET", ["v1", "jobs"]) => quick(w, h, who, "jobs.list", Json::object(), cors),
        ("GET", ["v1", "jobs", id]) => quick(w, h, who, "jobs.get", obj! { "id" => *id }, cors),
        ("DELETE", ["v1", "jobs", id]) => quick(w, h, who, "jobs.cancel", obj! { "id" => *id }, cors),
        ("GET", ["v1", "jobs", id, "events"]) => match crate::catalog::tasks::parse_id(id).and_then(|tid| h.tasks.get(tid).map(|t| (tid, t))) {
            Some((task_id, task)) => {
                if !task.can_access(who.caller.as_ref()) {
                    return fail(w, &CallError::new("forbidden", format!("task {id} belongs to another client")), cors);
                }
                if let Some(s) = slot {
                    if !s.promote_to_sse() {
                        return fail(w, &CallError::new("busy", "too many SSE connections"), cors);
                    }
                }
                let after = req.param("after").and_then(|a| a.parse::<u64>().ok()).or_else(|| req.header("last-event-id").and_then(|a| a.parse().ok()));
                stream_task(w, h, task_id, after, cors, stop);
            }
            None => fail(w, &CallError::new("not_found", format!("no task {id}")), cors),
        },
        ("GET", ["v1", "snapshot", file]) => {
            let view = file.strip_suffix(".png").unwrap_or(file);
            let mut args = obj! { "view" => view };
            for k in ["width", "height", "scale", "settle_ms"] {
                if let Some(v) = req.param(k).and_then(|v| v.parse::<i64>().ok()) {
                    args.insert(k, v);
                }
            }
            for k in ["theme", "language"] {
                if let Some(v) = req.param(k) {
                    args.insert(k, v);
                }
            }
            if let Err(e) = who.check(h, "snapshot.view", &args) {
                return fail(w, &e, cors);
            }
            let res = match h.call_with_ctx("snapshot.view", args, &who.origin(), Some(who.ctx())) {
                Ok(Started::Done(v)) => Ok(v),
                Ok(Started::Task(id)) => h.wait_task(id, Duration::from_secs(120), &mut |_, _| true),
                Err(e) => Err(e),
            };
            match res {
                Ok(Value { png: Some(png), .. }) => {
                    http::respond(w, 200, "image/png", cors, &png);
                }
                Ok(_) => fail(w, &CallError::failed("no picture"), cors),
                Err(e) => fail(w, &e, cors),
            }
        }
        ("GET", ["v1", "models", "current"]) => quick(w, h, who, "model.current", Json::object(), cors),
        ("GET", ["v1", "results"]) => {
            let mut args = Json::object();
            if let Some(k) = req.param("kind") {
                args.insert("kind", k);
            }
            if let Some(n) = req.param("limit").and_then(|v| v.parse::<i64>().ok()) {
                args.insert("limit", n);
            }
            quick(w, h, who, "results.list", args, cors)
        }
        ("GET", ["v1", "results", id]) => quick(w, h, who, "results.get", obj! { "id" => *id }, cors),
        ("GET", ["v1", "workspace"]) => quick(w, h, who, "workspace.get", Json::object(), cors),
        ("GET", ["v1", "views"]) => quick(w, h, who, "views.list", Json::object(), cors),
        ("GET", ["v1", "log"]) => {
            let log = h.log.lock().map(|l| l.iter().rev().map(|e| obj! { "when" => e.when.clone(), "origin" => e.origin.clone(), "capability" => e.name.clone(), "arguments" => e.args.clone(), "status" => e.status.clone(), "ms" => e.ms }).collect::<Vec<_>>()).unwrap_or_default();
            ok(w, &obj! { "calls" => Json::Array(log) }, cors)
        }
        (_, ["openapi.json"])
        | (_, ["v1", "capabilities"])
        | (_, ["v1", "jobs"])
        | (_, ["v1", "jobs", _, "events"])
        | (_, ["v1", "snapshot", _])
        | (_, ["v1", "models", "current"])
        | (_, ["v1", "results"])
        | (_, ["v1", "results", _])
        | (_, ["v1", "workspace"])
        | (_, ["v1", "views"])
        | (_, ["v1", "log"]) => method_not_allowed(w, "GET", cors),
        (_, ["v1", "call", _]) => method_not_allowed(w, "POST", cors),
        (_, ["v1", "jobs", _]) => method_not_allowed(w, "GET, DELETE", cors),
        _ => fail(w, &CallError::new("not_found", format!("no route for {} {}", req.method, req.path)), cors),
    }
}

#[allow(clippy::too_many_arguments)]
fn call(w: &mut impl Write, req: &Request, h: &Handle, who: &Who, name: &str, cors: &[(&str, String)], stop: &AtomicBool, slot: Option<&mut ConnSlot<'_>>) {
    let text = String::from_utf8_lossy(&req.body);
    let args = if text.trim().is_empty() {
        Json::object()
    } else {
        match Json::parse(&text) {
            Ok(j) => j,
            Err(_) => return fail(w, &CallError::bad("the body is not valid JSON"), cors),
        }
    };
    let wait = req.param("wait").is_none_or(|v| v != "0" && v != "false");
    let timeout = Duration::from_secs(req.param("timeout").and_then(|v| v.parse().ok()).unwrap_or(600u64).clamp(1, 7200));
    if let Err(e) = who.check(h, name, &args) {
        return fail(w, &e, cors);
    }
    let started = match h.call_with_ctx(name, args, &who.origin(), Some(who.ctx())) {
        Ok(s) => s,
        Err(e) => return fail(w, &e, cors),
    };
    match started {
        Started::Done(v) => ok(w, &v.with_image_inline(), cors),
        Started::Task(id) if !wait => {
            http::json(w, 202, &obj! { "task" => format!("t{id}"), "status" => "running", "events" => format!("/v1/jobs/t{id}/events"), "cancel" => format!("DELETE /v1/jobs/t{id}") }, cors);
        }
        Started::Task(id) if req.accepts("text/event-stream") => {
            if let Some(s) = slot {
                if !s.promote_to_sse() {
                    return fail(w, &CallError::new("busy", "too many SSE connections"), cors);
                }
            }
            stream_task(w, h, id, None, cors, stop);
        }
        Started::Task(id) => match h.wait_task(id, timeout, &mut |_, _| !stop.load(Ordering::Relaxed)) {
            Ok(v) => ok(w, &v.with_image_inline(), cors),
            Err(e) => fail(w, &e, cors),
        },
    }
}

/// Stream a task's events as SSE: `progress`, `partial`, `token` events, then `result` (or
/// `error`). A closed connection cancels nothing (follow again with `?after=`).
fn stream_task(w: &mut impl Write, h: &Handle, id: u64, after: Option<u64>, cors: &[(&str, String)], stop: &AtomicBool) {
    if !http::sse_start(w, cors) {
        return;
    }
    let mut seq = after;
    let mut idle = 0;
    while !stop.load(Ordering::Relaxed) {
        let Some((events, ended)) = h.tasks.events_after(id, seq, Duration::from_secs(1)) else { return };
        if stop.load(Ordering::Relaxed) {
            return;
        }
        if events.is_empty() && !ended {
            idle += 1;
            // A comment line now and then keeps proxies and clients from timing out.
            if idle % 15 == 0 && w.write_all(b": keep-alive\n\n").and_then(|_| w.flush()).is_err() {
                return;
            }
        }
        for (s, ev) in &events {
            seq = Some(*s);
            let kind = ev.get("type").and_then(Json::as_str).unwrap_or("progress");
            if !http::sse_event(w, Some(&s.to_string()), Some(kind), &ev.to_compact()) {
                return;
            }
        }
        if ended {
            let t = h.tasks.get(id);
            match t.and_then(|t| t.result) {
                Some(Ok(v)) => {
                    http::sse_event(w, None, Some("result"), &v.with_image_inline().to_compact());
                }
                Some(Err(e)) => {
                    http::sse_event(w, None, Some("error"), &e.to_json().to_compact());
                }
                None => {}
            }
            return;
        }
    }
}
