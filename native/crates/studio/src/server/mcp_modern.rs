//! MCP revision 2026-07-28 over Streamable HTTP (`POST /mcp` with `_meta` protocol version):
//! stateless — no session, no GET stream, no resumability. The standard headers
//! (`MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name`) must match the body (400, -32020
//! HeaderMismatch otherwise); an unsupported version is 400 with -32022 and the versions this
//! server speaks; an unknown method is 404 with -32601. A request answers as JSON, or as an SSE
//! stream when it may send progress first; closing that stream cancels the request.
//! `subscriptions/listen` holds its response stream open: the acknowledgement first, then the
//! change notifications the client asked for, tagged with its subscription id.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use modeldive_core::Json;

use super::http::{self, Request};
use crate::catalog::clients::Caller;
use crate::mcp::{self, Listen, Mcp, Session};

fn rpc(w: &mut impl Write, status: u16, id: &Json, code: i64, message: &str, cors: &[(&str, String)]) {
    http::json(w, status, &mcp::error(id, code, message), cors);
}

/// A header value, decoding the `=?base64?…?=` sentinel.
fn header_value(v: &str) -> Option<String> {
    match v.strip_prefix("=?base64?").and_then(|r| r.strip_suffix("?=")) {
        Some(b) => crate::catalog::util::base64_decode(b).and_then(|d| String::from_utf8(d).ok()),
        None => Some(v.to_string()),
    }
}

/// Check the mirrored headers against the body. Err: the message for -32020.
pub fn validate(req: &Request, msg: &Json, version: &str) -> Result<(), String> {
    match req.header("mcp-protocol-version") {
        Some(h) if h == version => {}
        Some(h) => return Err(format!("Header mismatch: MCP-Protocol-Version '{h}' does not match body version '{version}'")),
        None => return Err("Header mismatch: MCP-Protocol-Version is missing".into()),
    }
    let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
    match req.header("mcp-method") {
        Some(h) if h == method => {}
        Some(h) => return Err(format!("Header mismatch: Mcp-Method '{h}' does not match body method '{method}'")),
        None => return Err("Header mismatch: Mcp-Method is missing".into()),
    }
    let name = match method {
        "tools/call" | "prompts/get" => msg.at(&["params", "name"]).and_then(Json::as_str),
        "resources/read" => msg.at(&["params", "uri"]).and_then(Json::as_str),
        _ => return Ok(()),
    };
    let Some(name) = name else { return Ok(()) };
    match req.header("mcp-name").map(header_value) {
        Some(Some(h)) if h == name => Ok(()),
        Some(Some(h)) => Err(format!("Header mismatch: Mcp-Name header value '{h}' does not match body value '{name}'")),
        Some(None) => Err("Header mismatch: Mcp-Name is not valid base64".into()),
        None => Err("Header mismatch: Mcp-Name is missing".into()),
    }
}

pub fn post(
    w: &mut impl Write,
    req: &Request,
    m: &Arc<Mcp>,
    msg: &Json,
    version: &str,
    caller: Option<Caller>,
    stop: &AtomicBool,
    cors: &[(&str, String)],
    slot: &mut super::ConnSlot<'_>,
) {
    let id = msg.get("id").cloned().unwrap_or(Json::Null);
    if version != mcp::MODERN {
        http::json(w, 400, &mcp::unsupported_version(&id, version), cors);
        return;
    }
    if let Err(e) = validate(req, msg, version) {
        return rpc(w, 400, &id, mcp::HEADER_MISMATCH, &e, cors);
    }
    let session = Session::new("http");
    if let Ok(mut c) = session.caller.lock() {
        *c = caller;
    }
    let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
    match mcp::classify(msg) {
        mcp::Kind::Invalid(why) => return rpc(w, 400, &id, mcp::INVALID_REQUEST, why, cors),
        mcp::Kind::Request { .. } => {}
        mcp::Kind::Notification { .. } | mcp::Kind::Response => {
            // No client notifications are defined over HTTP in this revision; accept and drop.
            http::respond(w, 202, "", cors, b"");
            return;
        }
    }
    if method == "subscriptions/listen" {
        let l = Listen::parse(&id, msg.get("params").unwrap_or(&Json::Null));
        if let Some(c) = session.caller().filter(|c| l.needs_read() && !c.scopes.contains(&crate::catalog::scopes::Scope::Read)) {
            return rpc(w, 403, &id, mcp::INVALID_REQUEST, &format!("client \"{}\" lacks the read scope needed for resource subscriptions", c.name), cors);
        }
        if !slot.promote_to_sse() {
            http::error_with(w, 503, "busy", "too many open event streams; try again shortly", cors);
            return;
        }
        return listen(w, m, session, &id, l, stop, cors);
    }
    let tool = super::mcp_http::resolved_tool_name(msg);
    let long = method == "tools/call"
        && (msg.at(&["params", "_meta", "progressToken"]).is_some() || m.handle.meta().find(tool).is_some_and(|c| c.long));
    if long && req.accepts("text/event-stream") {
        if !slot.promote_to_sse() {
            http::error_with(w, 503, "busy", "too many open event streams; try again shortly", cors);
            return;
        }
        if !http::sse_start(w, cors) {
            return;
        }
        let mut alive = true;
        // A closed stream cancels the request (the progress callback says so).
        let mut send = |j: Json| {
            if alive {
                alive = http::sse_event(w, None, Some("message"), &j.to_compact());
            }
            alive
        };
        if let Some(r) = m.handle(&session, msg, &mut send) {
            for n in drain(&session) {
                send(n);
            }
            send(r);
        }
        return;
    }
    match m.handle(&session, msg, &mut |_| true) {
        Some(r) => {
            let status = if r.at(&["error", "code"]).and_then(Json::as_i64) == Some(mcp::METHOD_NOT_FOUND) { 404 } else if r.at(&["error", "code"]).and_then(Json::as_i64) == Some(mcp::UNSUPPORTED_VERSION) { 400 } else { 200 };
            let logs = drain(&session);
            if logs.is_empty() || !req.accepts("text/event-stream") {
                http::json(w, status, &r, cors);
            } else if http::sse_start(w, cors) {
                // Log messages this request asked for, then the response.
                for n in logs {
                    http::sse_event(w, None, Some("message"), &n.to_compact());
                }
                http::sse_event(w, None, Some("message"), &r.to_compact());
            }
        }
        None => {
            http::respond(w, 202, "", cors, b"");
        }
    }
}

/// Request-scoped notifications the request queued (log messages).
fn drain(s: &Session) -> Vec<Json> {
    let mut out = Vec::new();
    while let Some(n) = s.next_notification(Duration::ZERO) {
        out.push(n);
    }
    out
}

fn listen(w: &mut impl Write, m: &Arc<Mcp>, session: Arc<Session>, id: &Json, l: Listen, stop: &AtomicBool, cors: &[(&str, String)]) {
    let ack = l.ack();
    session.listen(l);
    m.add(session.clone());
    if !http::sse_start(w, cors) || !http::sse_event(w, None, Some("message"), &ack.to_compact()) {
        m.remove(&session.id);
        return;
    }
    let mut quiet = Instant::now();
    let started = Instant::now();
    while !stop.load(Ordering::Relaxed) && !session.closed.load(Ordering::SeqCst) {
        match session.next_notification(Duration::from_millis(500)) {
            Some(n) => {
                if !http::sse_event(w, None, Some("message"), &n.to_compact()) {
                    break;
                }
                quiet = Instant::now();
            }
            None if quiet.elapsed() > Duration::from_secs(15) => {
                if w.write_all(b":\r\n\r\n").and_then(|_| w.flush()).is_err() {
                    break;
                }
                quiet = Instant::now();
            }
            None => {}
        }
        // End long streams gracefully now and then: a final response, then close.
        if started.elapsed() > Duration::from_secs(3600) {
            let end = mcp::modern_result(mcp::response(id, modeldive_core::obj! { "_meta" => modeldive_core::obj! { mcp::META_SUB => id.clone() } }));
            http::sse_event(w, None, Some("message"), &end.to_compact());
            break;
        }
    }
    m.remove(&session.id);
}

#[cfg(test)]
mod tests {
    #[test]
    fn sentinel_headers() {
        assert_eq!(super::header_value("plain").as_deref(), Some("plain"));
        assert_eq!(super::header_value("=?base64?SGVsbG8sIOS4lueVjA==?=").as_deref(), Some("Hello, 世界"));
        assert_eq!(super::header_value("=?base64?$$?="), None);
    }
}
