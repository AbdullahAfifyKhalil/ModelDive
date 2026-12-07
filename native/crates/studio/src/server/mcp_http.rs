//! MCP over Streamable HTTP (revision 2025-11-25) at `/mcp`.
//!
//! - `POST`: one JSON-RPC message. Notifications and responses → 202. `initialize` creates a
//!   session (`MCP-Session-Id` on the response); later requests must carry it (400 without, 404
//!   for an unknown or ended one). A request answers as `application/json`, or as an SSE stream
//!   when it may send progress first (a `tools/call` with a progress token, or a long tool).
//! - `GET`: an SSE stream of the session's own notifications (tool and resource list changes,
//!   resource updates, log messages).
//! - `DELETE`: ends the session.
//!
//! An unsupported `MCP-Protocol-Version` header is 400.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use modeldive_core::Json;

use super::http::{self, Request};
use crate::catalog::clients::Caller;
use crate::mcp::{self, Mcp, Session};

fn rpc_error(w: &mut impl Write, status: u16, message: &str, cors: &[(&str, String)]) {
    http::json(w, status, &mcp::error(&Json::Null, mcp::INVALID_REQUEST, message), cors);
}

/// Resolve the effective capability name for a `tools/call` message, unwrapping `tools_call`.
pub(super) fn resolved_tool_name(msg: &Json) -> &str {
    let tool = msg.at(&["params", "name"]).and_then(Json::as_str).unwrap_or("");
    if tool == crate::assistant::deferred::CALL {
        msg.at(&["params", "arguments", "name"]).and_then(Json::as_str).unwrap_or(tool)
    } else {
        tool
    }
}

/// `caller`: who the bearer token says is calling; a session belongs to the client that made it.
pub fn handle(
    w: &mut impl Write,
    req: &Request,
    m: &Arc<Mcp>,
    stop: &AtomicBool,
    caller: Option<Caller>,
    cors: &[(&str, String)],
    slot: &mut super::ConnSlot<'_>,
) {
    // 2026-07-28: a POST whose body declares its version in `_meta` (stateless).
    if req.method == "POST" {
        if let Ok(msg) = Json::parse(&String::from_utf8_lossy(&req.body)) {
            if let Some(v) = mcp::modern_version(&msg).map(str::to_string) {
                return super::mcp_modern::post(w, req, m, &msg, &v, caller, stop, cors, slot);
            }
        }
    }
    if let Some(v) = req.header("mcp-protocol-version").filter(|v| !mcp::SUPPORTED.contains(v)) {
        return rpc_error(w, 400, &format!("unsupported MCP-Protocol-Version {v}; this server speaks {}", mcp::SUPPORTED.join(", ")), cors);
    }
    let session_id = req.header("mcp-session-id").map(str::to_string);
    // Another client's session id is treated as unknown.
    let session_id = session_id.filter(|id| m.session(id).is_none_or(|s| s.caller().map(|c| c.id) == caller.as_ref().map(|c| c.id.clone())));
    let session_id = match (session_id, req.header("mcp-session-id")) {
        (None, Some(_)) => return rpc_error(w, 404, "no such session", cors),
        (s, _) => s,
    };
    match req.method.as_str() {
        "POST" => post(w, req, m, session_id, caller, cors, slot),
        "GET" => {
            if !req.accepts("text/event-stream") {
                http::error_with(w, 406, "not_acceptable", "GET /mcp needs Accept: text/event-stream", cors);
                return;
            }
            let Some(s) = session_id.as_deref().and_then(|id| m.session(id)) else {
                return rpc_error(w, if session_id.is_some() { 404 } else { 400 }, "no such session", cors);
            };
            if let Ok(mut c) = s.caller.lock() {
                *c = caller;
            }
            if !slot.promote_to_sse() {
                http::error_with(w, 503, "busy", "too many open event streams; try again shortly", cors);
                return;
            }
            let last = req.header("last-event-id").and_then(|v| v.strip_prefix("g-")).and_then(|v| v.parse().ok());
            listen(w, &s, stop, last, cors);
        }
        "DELETE" => match session_id {
            Some(id) if m.remove(&id) => {
                http::respond(w, 200, "", cors, b"");
            }
            Some(_) => rpc_error(w, 404, "no such session", cors),
            None => rpc_error(w, 400, "MCP-Session-Id is missing", cors),
        },
        _ => {
            let mut h = cors.to_vec();
            h.push(("Allow", "GET, POST, DELETE".into()));
            http::respond(w, 405, "", &h, b"");
        }
    }
}

fn post(
    w: &mut impl Write,
    req: &Request,
    m: &Arc<Mcp>,
    session_id: Option<String>,
    caller: Option<Caller>,
    cors: &[(&str, String)],
    slot: &mut super::ConnSlot<'_>,
) {
    let text = String::from_utf8_lossy(&req.body);
    let Ok(msg) = Json::parse(&text) else {
        http::json(w, 400, &mcp::error(&Json::Null, mcp::PARSE_ERROR, "not valid JSON"), cors);
        return;
    };
    let (is_request, is_init) = match mcp::classify(&msg) {
        mcp::Kind::Invalid(why) => return rpc_error(w, 400, why, cors),
        mcp::Kind::Request { method, .. } => (true, method == "initialize"),
        mcp::Kind::Notification { .. } | mcp::Kind::Response => (false, false),
    };
    let session = if is_init {
        let s = Session::new("http");
        if let Ok(mut c) = s.caller.lock() {
            *c = caller;
        }
        m.add(s.clone());
        s
    } else {
        match session_id.as_deref().map(|id| m.session(id)) {
            Some(Some(s)) => {
                if let Ok(mut c) = s.caller.lock() {
                    *c = caller;
                }
                s
            }
            Some(None) => return rpc_error(w, 404, "the session ended or is unknown; initialize again", cors),
            None => return rpc_error(w, 400, "MCP-Session-Id is missing (initialize first)", cors),
        }
    };
    let mut sid = cors.to_vec();
    sid.push(("MCP-Session-Id", session.id.clone()));
    if !is_request {
        let _ = m.handle(&session, &msg, &mut |_| true);
        http::respond(w, 202, "", &sid, b"");
        return;
    }
    // Stream when the call may take a while and the client can read a stream.
    let tool = resolved_tool_name(&msg);
    let long = msg.get("method").and_then(Json::as_str) == Some("tools/call")
        && (msg.at(&["params", "_meta", "progressToken"]).is_some() || m.handle.meta().find(tool).is_some_and(|c| c.long));
    if long && req.accepts("text/event-stream") {
        if !slot.promote_to_sse() {
            http::error_with(w, 503, "busy", "too many open event streams; try again shortly", &sid);
            return;
        }
        if !http::sse_start(w, &sid) {
            return;
        }
        let stream_id = crate::catalog::util::random_hex(4);
        let mut n = 0u64;
        // Prime the client with an event id (empty data), as the transport recommends.
        http::sse_event(w, Some(&format!("{stream_id}-0")), None, "");
        let mut alive = true;
        let mut progress = |j: Json| {
            n += 1;
            if alive {
                alive = http::sse_event(w, Some(&format!("{stream_id}-{n}")), Some("message"), &j.to_compact());
            }
            // A dropped stream is not a cancel (the client sends notifications/cancelled).
            true
        };
        let r = m.handle(&session, &msg, &mut progress);
        if let Some(r) = r {
            progress(r);
        }
        return;
    }
    match m.handle(&session, &msg, &mut |_| true) {
        Some(r) => {
            http::json(w, 200, &r, &sid);
        }
        None => {
            http::respond(w, 202, "", &sid, b"");
        }
    }
}

/// The session's notification stream (GET). Event ids are `g-N`, numbered per session; a
/// reconnect with `Last-Event-ID: g-N` first replays what was sent after N (from a buffer of
/// the last `mcp::REPLAY` events; older gaps are reported with a log message).
fn listen(w: &mut impl Write, s: &Session, stop: &AtomicBool, last: Option<u64>, cors: &[(&str, String)]) {
    let mut extra = cors.to_vec();
    extra.push(("MCP-Session-Id", s.id.clone()));
    if !http::sse_start(w, &extra) {
        return;
    }
    if let Some(last) = last {
        match s.replay_after(last) {
            Some(list) => {
                for (n, j) in list {
                    if !http::sse_event(w, Some(&format!("g-{n}")), Some("message"), &j.to_compact()) {
                        return;
                    }
                }
            }
            None => {
                let note = modeldive_core::obj! { "jsonrpc" => "2.0", "method" => "notifications/message", "params" => modeldive_core::obj! { "level" => "warning", "logger" => "modeldive", "data" => "some notifications were dropped while disconnected; re-read lists and resources" } };
                let n = s.record(&note);
                if !http::sse_event(w, Some(&format!("g-{n}")), Some("message"), &note.to_compact()) {
                    return;
                }
            }
        }
    }
    let started = Instant::now();
    let mut quiet = Instant::now();
    while !s.closed.load(Ordering::SeqCst) && !stop.load(Ordering::Relaxed) {
        match s.next_notification(Duration::from_millis(500)) {
            Some(j) => {
                let n = s.record(&j);
                if !http::sse_event(w, Some(&format!("g-{n}")), Some("message"), &j.to_compact()) {
                    return;
                }
                quiet = Instant::now();
            }
            None if quiet.elapsed() > Duration::from_secs(15) => {
                if w.write_all(b": keep-alive\n\n").and_then(|_| w.flush()).is_err() {
                    return;
                }
                quiet = Instant::now();
            }
            None => {}
        }
        // Close long streams now and then; the client reconnects (retry in ms).
        if started.elapsed() > Duration::from_secs(1800) {
            let _ = w.write_all(b"retry: 1000\n\n");
            return;
        }
    }
}
