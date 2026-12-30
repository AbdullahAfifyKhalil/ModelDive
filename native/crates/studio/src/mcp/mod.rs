//! A Model Context Protocol server (JSON-RPC 2.0), written from the specification, revision
//! 2025-11-25 (older revisions 2025-06-18 and 2025-03-26 are accepted in negotiation).
//!
//! The protocol core here is transport-free: `Mcp::handle` takes one message and returns the
//! response (if any); request-scoped notifications (progress) go to a callback, session-wide
//! ones (tools/resources list changes, resource updates, log messages) to the session's outbox.
//! Transports: `stdio` (`modeldive mcp`) and Streamable HTTP (`server::mcp_http`, `/mcp`).
//!
//! Tools are the capability catalog (names with `_` for `.`), resources the open model, the
//! Workspace, results and every view's context and snapshot, prompts a few investigations.

pub mod prompts;
pub mod resources;
pub mod stdio;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use crate::catalog::owner::{CallContext, Handle, Started};
use crate::catalog::scopes::Scope;
use crate::catalog::{CallError, Capability, Value};

/// The newest legacy (initialize-based) revision, the default for `initialize`.
pub const PROTOCOL: &str = "2025-11-25";
/// The stateless revision: version, client info and capabilities in every request's `_meta`.
pub const MODERN: &str = "2026-07-28";
pub const SUPPORTED: [&str; 4] = ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"];
pub const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
pub const META_CLIENT: &str = "io.modelcontextprotocol/clientInfo";
pub const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";
pub const META_LOG: &str = "io.modelcontextprotocol/logLevel";
pub const META_SUB: &str = "io.modelcontextprotocol/subscriptionId";
/// 2026-07-28 error codes.
pub const HEADER_MISMATCH: i64 = -32020;
pub const UNSUPPORTED_VERSION: i64 = -32022;

/// The protocol version a modern request declares in `params._meta` (None: legacy message).
pub fn modern_version(msg: &Json) -> Option<&str> {
    msg.at(&["params", "_meta", META_VERSION]).and_then(Json::as_str)
}

pub fn unsupported_version(id: &Json, asked: &str) -> Json {
    let mut e = error(id, UNSUPPORTED_VERSION, "Unsupported protocol version");
    let data = obj! { "supported" => Json::Array(SUPPORTED.iter().map(|v| Json::from(*v)).collect()), "requested" => asked };
    if let Json::Object(fields) = &mut e {
        for (k, v) in fields.iter_mut() {
            if k == "error" {
                v.insert("data", data.clone());
            }
        }
    }
    e
}

/// What a `subscriptions/listen` asked for.
#[derive(Debug, Clone)]
pub struct Listen {
    pub id: Json,
    pub tools: bool,
    pub prompts: bool,
    pub resources: bool,
    pub uris: Vec<String>,
}

impl Listen {
    pub fn parse(id: &Json, params: &Json) -> Listen {
        let n = params.get("notifications").cloned().unwrap_or_default();
        let b = |k: &str| n.get(k).and_then(Json::as_bool).unwrap_or(false);
        let uris = n.get("resourceSubscriptions").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).take(64).map(str::to_string).collect();
        Listen { id: id.clone(), tools: b("toolsListChanged"), prompts: b("promptsListChanged"), resources: b("resourcesListChanged"), uris }
    }
    pub fn accepted(&self) -> Json {
        let mut j = Json::object();
        if self.tools {
            j.insert("toolsListChanged", true);
        }
        // Prompts never change here: the type is not honoured (omitted from the acknowledgement).
        if self.resources {
            j.insert("resourcesListChanged", true);
        }
        if !self.uris.is_empty() {
            j.insert("resourceSubscriptions", Json::Array(self.uris.iter().map(|u| Json::from(u.as_str())).collect()));
        }
        j
    }
    fn wants(&self, method: &str, params: &Json) -> bool {
        match method {
            "notifications/tools/list_changed" => self.tools,
            "notifications/prompts/list_changed" => self.prompts,
            "notifications/resources/list_changed" => self.resources,
            "notifications/resources/updated" => params.get("uri").and_then(Json::as_str).is_some_and(|u| self.uris.iter().any(|x| x == u)),
            _ => false,
        }
    }
    pub fn ack(&self) -> Json {
        obj! { "jsonrpc" => "2.0", "method" => "notifications/subscriptions/acknowledged", "params" => obj! { "_meta" => obj! { META_SUB => self.id.clone() }, "notifications" => self.accepted() } }
    }
    /// True if this subscription asks for resource list changes or specific resource URIs.
    pub fn needs_read(&self) -> bool {
        self.resources || !self.uris.is_empty()
    }
}

/// JSON-RPC error codes.
pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;
pub const RESOURCE_NOT_FOUND: i64 = -32002;

const LEVELS: [&str; 8] = ["debug", "info", "notice", "warning", "error", "critical", "alert", "emergency"];

/// One client's session.
pub struct Session {
    pub id: String,
    pub transport: &'static str,
    pub protocol: Mutex<String>,
    pub initialized: AtomicBool,
    /// Index into `LEVELS`; log messages at or above it are sent (none until setLevel).
    pub log_level: Mutex<Option<usize>>,
    pub subscriptions: Mutex<HashSet<String>>,
    /// Session-wide notifications waiting for the transport.
    outbox: Mutex<VecDeque<Json>>,
    ready: Condvar,
    /// Request id (compact JSON) → task id, for cancellation.
    inflight: Mutex<HashMap<String, u64>>,
    cancelled: Mutex<VecDeque<String>>,
    pub closed: AtomicBool,
    pub client: Mutex<String>,
    /// Who authenticated this session (None: a trusted local transport such as stdio).
    pub caller: Mutex<Option<crate::catalog::clients::Caller>>,
    /// 2026-07-28 listeners on this channel: change notifications go only to them, tagged.
    pub listens: Mutex<Vec<Listen>>,
    /// Opened with `initialize` (legacy): session-wide notifications go out untagged.
    pub legacy: AtomicBool,
    /// 2025-11-25 GET stream: the last events sent (id, message), bounded, for `Last-Event-ID`
    /// replay when the client reconnects.
    pub sent: Mutex<(u64, VecDeque<(u64, Json)>)>,
    /// When this session was created (for deterministic oldest-first eviction).
    pub created: Instant,
}

/// Events kept for replay per session.
pub const REPLAY: usize = 256;
/// Maximum concurrent MCP sessions per authenticated client.
const MAX_SESSIONS_PER_CLIENT: usize = 8;
/// Maximum concurrent MCP sessions overall.
const MAX_SESSIONS: usize = 64;

impl Session {
    pub fn new(transport: &'static str) -> Arc<Session> {
        Arc::new(Session {
            id: crate::catalog::util::random_hex(16),
            transport,
            protocol: Mutex::new(PROTOCOL.into()),
            initialized: AtomicBool::new(false),
            log_level: Mutex::new(None),
            subscriptions: Mutex::new(HashSet::new()),
            outbox: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            inflight: Mutex::new(HashMap::new()),
            cancelled: Mutex::new(VecDeque::new()),
            closed: AtomicBool::new(false),
            client: Mutex::new(String::new()),
            caller: Mutex::new(None),
            listens: Mutex::new(Vec::new()),
            legacy: AtomicBool::new(false),
            sent: Mutex::new((0, VecDeque::new())),
            created: Instant::now(),
        })
    }

    pub fn notify(&self, method: &str, params: Json) {
        let tagged: Vec<Json> = self
            .listens
            .lock()
            .map(|l| {
                l.iter()
                    .filter(|x| x.wants(method, &params))
                    .map(|x| {
                        let mut p = params.clone();
                        p.insert("_meta", obj! { META_SUB => x.id.clone() });
                        obj! { "jsonrpc" => "2.0", "method" => method, "params" => p }
                    })
                    .collect()
            })
            .unwrap_or_default();
        // Per MCP Lifecycle spec: legacy server-initiated list/resource notifications wait for
        // `notifications/initialized` (logging notifications are always permitted).
        let legacy = (self.legacy.load(Ordering::SeqCst) && self.initialized.load(Ordering::SeqCst)) || method == "notifications/message";
        if let Ok(mut o) = self.outbox.lock() {
            o.extend(tagged);
            if legacy {
                o.push_back(obj! { "jsonrpc" => "2.0", "method" => method, "params" => params });
            }
            while o.len() > 500 {
                o.pop_front();
            }
        }
        self.ready.notify_all();
    }

    /// Queue a message as it is (acknowledgements, final subscription responses).
    pub fn notify_raw(&self, msg: Json) {
        if let Ok(mut o) = self.outbox.lock() {
            o.push_back(msg);
            while o.len() > 500 {
                o.pop_front();
            }
        }
        self.ready.notify_all();
    }

    /// The next session-wide notification, waiting up to `wait`.
    pub fn next_notification(&self, wait: Duration) -> Option<Json> {
        let mut o = self.outbox.lock().ok()?;
        if o.is_empty() {
            o = self.ready.wait_timeout(o, wait).ok()?.0;
        }
        o.pop_front()
    }

    pub fn log(&self, level: &str, data: Json) {
        let want = self.log_level.lock().ok().and_then(|l| *l);
        let at = LEVELS.iter().position(|l| *l == level).unwrap_or(1);
        if want.is_some_and(|w| at >= w) {
            self.notify("notifications/message", obj! { "level" => level, "logger" => "modeldive", "data" => data });
        }
    }

    /// Start a `subscriptions/listen` on this channel (its URIs are watched for updates).
    pub fn listen(&self, l: Listen) {
        if let Ok(mut s) = self.subscriptions.lock() {
            for u in &l.uris {
                if s.len() < 64 {
                    s.insert(u.clone());
                }
            }
        }
        if let Ok(mut v) = self.listens.lock() {
            v.retain(|x| x.id != l.id);
            if v.len() >= 64 {
                v.remove(0);
            }
            v.push(l);
        }
    }

    pub fn unlisten(&self, id: &Json) -> bool {
        self.listens.lock().map(|mut v| {
            let n = v.len();
            v.retain(|x| &x.id != id);
            n != v.len()
        }).unwrap_or(false)
    }

    /// Number and keep an event for the GET stream; returns its id.
    pub fn record(&self, msg: &Json) -> u64 {
        let Ok(mut g) = self.sent.lock() else { return 0 };
        g.0 += 1;
        let n = g.0;
        g.1.push_back((n, msg.clone()));
        while g.1.len() > REPLAY {
            g.1.pop_front();
        }
        n
    }

    /// Events after `last` still in the buffer (None: some were already dropped).
    pub fn replay_after(&self, last: u64) -> Option<Vec<(u64, Json)>> {
        let g = self.sent.lock().ok()?;
        if g.1.front().is_some_and(|(first, _)| *first > last.saturating_add(1)) {
            return None;
        }
        Some(g.1.iter().filter(|(n, _)| *n > last).cloned().collect())
    }

    pub fn caller(&self) -> Option<crate::catalog::clients::Caller> {
        self.caller.lock().ok().and_then(|c| c.clone())
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.ready.notify_all();
    }
}

pub fn response(id: &Json, result: Json) -> Json {
    obj! { "jsonrpc" => "2.0", "id" => id.clone(), "result" => result }
}
pub fn error(id: &Json, code: i64, message: &str) -> Json {
    obj! { "jsonrpc" => "2.0", "id" => id.clone(), "error" => obj! { "code" => code, "message" => message } }
}

/// What kind of message a JSON value is.
pub enum Kind<'a> {
    Request { id: &'a Json, method: &'a str },
    Notification { method: &'a str },
    Response,
    Invalid(&'static str),
}

pub fn classify(msg: &Json) -> Kind<'_> {
    if !matches!(msg, Json::Object(_)) {
        return Kind::Invalid("a JSON-RPC message must be an object (batches are not part of this protocol revision)");
    }
    if msg.get("jsonrpc").and_then(Json::as_str) != Some("2.0") {
        return Kind::Invalid("jsonrpc must be \"2.0\"");
    }
    match (msg.get("id"), msg.get("method").and_then(Json::as_str)) {
        (Some(id), Some(method)) if matches!(id, Json::Str(_) | Json::Int(_)) => Kind::Request { id, method },
        (Some(_), Some(_)) => Kind::Invalid("the id must be a string or an integer"),
        (None, Some(method)) => Kind::Notification { method },
        (Some(_), None) if msg.get("result").is_some() || msg.get("error").is_some() => Kind::Response,
        _ => Kind::Invalid("not a request, notification or response"),
    }
}

/// The MCP server: the catalog behind it and its sessions.
pub struct Mcp {
    pub handle: Handle,
    pub sessions: Mutex<HashMap<String, Arc<Session>>>,
    next_watch: AtomicU64,
    pub gate: crate::catalog::confirm::Gate,
    local_scopes: Mutex<Option<Vec<crate::catalog::scopes::Scope>>>,
}

impl Mcp {
    pub fn new(handle: Handle) -> Arc<Mcp> {
        Mcp::with_gate(handle, Default::default())
    }

    pub fn with_gate(handle: Handle, gate: crate::catalog::confirm::Gate) -> Arc<Mcp> {
        Arc::new(Mcp { handle, sessions: Mutex::new(HashMap::new()), next_watch: AtomicU64::new(0), gate, local_scopes: Mutex::new(None) })
    }

    /// stdio (`modeldive mcp --allow …`): sessions act as a trusted local caller limited to
    /// these scopes.
    pub fn set_local_scopes(&self, scopes: Vec<crate::catalog::scopes::Scope>) {
        if let Ok(mut l) = self.local_scopes.lock() {
            *l = Some(scopes);
        }
    }

    pub fn local_caller(&self) -> Option<crate::catalog::clients::Caller> {
        self.local_scopes.lock().ok().and_then(|l| l.clone()).map(|s| crate::catalog::clients::Caller::local("stdio", s))
    }

    pub fn session(&self, id: &str) -> Option<Arc<Session>> {
        self.sessions.lock().ok()?.get(id).cloned()
    }

    pub fn add(self: &Arc<Self>, s: Arc<Session>) {
        if let Ok(mut m) = self.sessions.lock() {
            // Forget closed sessions; cap sessions per-client and globally so one client cannot
            // evict another client's active sessions.
            m.retain(|_, v| !v.closed.load(Ordering::SeqCst));
            let owner = s.caller().map(|c| c.id);
            let same_owner: Vec<(String, Instant)> = m
                .iter()
                .filter(|(_, v)| v.caller().map(|c| c.id) == owner)
                .map(|(k, v)| (k.clone(), v.created))
                .collect();
            if same_owner.len() >= MAX_SESSIONS_PER_CLIENT {
                if let Some((oldest_key, _)) = same_owner.into_iter().min_by_key(|(_, t)| *t) {
                    if let Some(old) = m.remove(&oldest_key) {
                        old.close();
                    }
                }
            }
            if m.len() >= MAX_SESSIONS {
                // Evict the oldest session from whichever client currently holds the most sessions.
                let mut counts: HashMap<Option<String>, usize> = HashMap::new();
                for v in m.values() {
                    *counts.entry(v.caller().map(|c| c.id)).or_insert(0) += 1;
                }
                let heaviest = counts.into_iter().max_by_key(|(_, n)| *n).map(|(k, _)| k);
                let victim = m
                    .iter()
                    .filter(|(_, v)| heaviest.as_ref().is_none_or(|h| &v.caller().map(|c| c.id) == h))
                    .min_by_key(|(_, v)| v.created)
                    .map(|(k, _)| k.clone());
                if let Some(k) = victim {
                    if let Some(old) = m.remove(&k) {
                        old.close();
                    }
                }
            }
            m.insert(s.id.clone(), s.clone());
        }
        self.watch(s);
    }

    pub fn remove(&self, id: &str) -> bool {
        match self.sessions.lock().ok().and_then(|mut m| m.remove(id)) {
            Some(s) => {
                s.close();
                true
            }
            None => false,
        }
    }

    fn reader(&self, caller: Option<crate::catalog::clients::Caller>) -> resources::Reader<'_> {
        resources::Reader { handle: &self.handle, gate: &self.gate, caller }
    }

    /// Watch for changes a session should hear about: the open model (which tools apply) and
    /// subscribed resources — woken by `catalog::events` (a call, a task, a Workspace change),
    /// with a check every 5 s for changes made elsewhere.
    fn watch(self: &Arc<Self>, s: Arc<Session>) {
        let me = self.clone();
        self.next_watch.fetch_add(1, Ordering::Relaxed);
        // What subscribed resources hold now (before anyone hears of the subscription), so the
        // first change is reported.
        let mut seen: HashMap<String, u64> = HashMap::new();
        for uri in s.subscriptions.lock().map(|x| x.iter().cloned().collect::<Vec<_>>()).unwrap_or_default() {
            if let Ok(c) = resources::read(&self.reader(s.caller()), &uri) {
                seen.insert(uri, hash(&c.to_compact()));
            }
        }
        let _ = std::thread::Builder::new().name("mcp-watch".into()).spawn(move || {
            let mut generation = me.handle.meta().generation;
            let mut tick = crate::catalog::events::now();
            while !s.closed.load(Ordering::SeqCst) {
                tick = crate::catalog::events::wait(tick, Duration::from_secs(5));
                if s.closed.load(Ordering::SeqCst) {
                    break;
                }
                // Check token revocation / expiry / live scopes so revoked clients stop streaming immediately.
                let mut can_read = true;
                let mut reader = s.caller();
                if let (Some(caller), Some(clients)) = (s.caller(), me.gate.clients.as_deref()) {
                    if !caller.trusted {
                        let now = crate::catalog::clients::now();
                        match clients.get(&caller.id) {
                            Some(c) if !c.revoked && !c.expired(now) => {
                                can_read = c.scopes.contains(&Scope::Read);
                                if let Some(r) = reader.as_mut() {
                                    r.scopes = c.scopes.clone();
                                }
                            }
                            _ => {
                                s.close();
                                me.remove(&s.id);
                                break;
                            }
                        }
                    } else {
                        can_read = caller.scopes.contains(&Scope::Read);
                    }
                }
                // Let a burst of changes settle into one check (at most four a second).
                std::thread::sleep(Duration::from_millis(250));
                if s.closed.load(Ordering::SeqCst) {
                    break;
                }
                let g = me.handle.meta().generation;
                if g != generation {
                    generation = g;
                    s.notify("notifications/tools/list_changed", Json::object());
                    if can_read {
                        s.notify("notifications/resources/list_changed", Json::object());
                    }
                }
                if !can_read {
                    continue;
                }
                let subs: Vec<String> = s.subscriptions.lock().map(|x| x.iter().cloned().collect()).unwrap_or_default();
                for uri in subs {
                    if let Ok(contents) = resources::read(&me.reader(reader.clone()), &uri) {
                        let h = hash(&contents.to_compact());
                        if seen.insert(uri.clone(), h).is_some_and(|old| old != h) {
                            s.notify("notifications/resources/updated", obj! { "uri" => uri.clone() });
                        }
                    }
                }
            }
        });
    }

    /// Handle one message. `progress` receives request-scoped notifications while a request
    /// runs; returns the response for a request (None for notifications, responses, and requests
    /// the client cancelled).
    pub fn handle(&self, session: &Session, msg: &Json, progress: &mut dyn FnMut(Json) -> bool) -> Option<Json> {
        let (id, method) = match classify(msg) {
            Kind::Invalid(why) => return Some(error(&Json::Null, INVALID_REQUEST, why)),
            Kind::Response => return None,
            Kind::Notification { method } => {
                self.notification(session, method, msg.get("params").unwrap_or(&Json::Null));
                return None;
            }
            Kind::Request { id, method } => (id, method),
        };
        let params = msg.get("params").cloned().unwrap_or_else(Json::object);
        if let Some(v) = modern_version(msg) {
            return self.handle_modern(session, id, method, v, &params, progress);
        }
        if method == "initialize" {
            session.legacy.store(true, Ordering::SeqCst);
        } else if method != "ping" && !session.initialized.load(Ordering::SeqCst) && !session.legacy.load(Ordering::SeqCst) {
            return Some(error(id, INVALID_REQUEST, "session not initialized; send initialize first"));
        }
        if method.starts_with("resources/") {
            if let Some(c) = session.caller().filter(|c| !c.scopes.contains(&Scope::Read)) {
                return Some(error(id, INVALID_REQUEST, &format!("client \"{}\" lacks the read scope needed for resources", c.name)));
            }
        }
        let r = match method {
            "initialize" => Ok(self.initialize(session, &params)),
            "ping" => Ok(Json::object()),
            "tools/list" => Ok(self.list_tools(&params)),
            "tools/call" => return self.call_tool(session, id, &params, progress),
            "resources/list" => Ok(obj! { "resources" => resources::list(&self.handle) }),
            "resources/templates/list" => Ok(obj! { "resourceTemplates" => resources::templates() }),
            "resources/read" => match params.get("uri").and_then(Json::as_str) {
                Some(uri) => resources::read(&self.reader(session.caller()), uri).map(|c| obj! { "contents" => c }).map_err(|e| (if e.code == "not_found" { RESOURCE_NOT_FOUND } else { INTERNAL_ERROR }, e.message)),
                None => Err((INVALID_PARAMS, "uri is missing".to_string())),
            },
            "resources/subscribe" | "resources/unsubscribe" => match params.get("uri").and_then(Json::as_str) {
                Some(uri) => {
                    if let Ok(mut s) = session.subscriptions.lock() {
                        if method.ends_with("unsubscribe") {
                            s.remove(uri);
                        } else if s.len() < 64 {
                            s.insert(uri.to_string());
                        }
                    }
                    Ok(Json::object())
                }
                None => Err((INVALID_PARAMS, "uri is missing".to_string())),
            },
            "prompts/list" => Ok(obj! { "prompts" => prompts::list() }),
            "prompts/get" => prompts::get(params.get("name").and_then(Json::as_str).unwrap_or(""), params.get("arguments").unwrap_or(&Json::Null)).map_err(|e| (INVALID_PARAMS, e)),
            "logging/setLevel" => match params.get("level").and_then(Json::as_str).and_then(|l| LEVELS.iter().position(|x| *x == l)) {
                Some(i) => {
                    if let Ok(mut l) = session.log_level.lock() {
                        *l = Some(i);
                    }
                    Ok(Json::object())
                }
                None => Err((INVALID_PARAMS, "unknown level".to_string())),
            },
            "completion/complete" => Ok(obj! { "completion" => obj! { "values" => Json::Array(Vec::new()), "hasMore" => false } }),
            other => Err((METHOD_NOT_FOUND, format!("method not found: {other}"))),
        };
        Some(match r {
            Ok(v) => response(id, v),
            Err((code, m)) => error(id, code, &m),
        })
    }

    /// A 2026-07-28 request: stateless, version and client in `_meta`, every result with
    /// `resultType`, lists cacheable, no ping / logging/setLevel / resources/subscribe.
    fn handle_modern(&self, session: &Session, id: &Json, method: &str, version: &str, params: &Json, progress: &mut dyn FnMut(Json) -> bool) -> Option<Json> {
        if version != MODERN {
            return Some(unsupported_version(id, version));
        }
        if let Some(name) = params.at(&["_meta", META_CLIENT, "name"]).and_then(Json::as_str) {
            if let Ok(mut c) = session.client.lock() {
                *c = name.chars().take(60).collect();
            }
        }
        // Logging only when this request asks for it.
        if let Ok(mut l) = session.log_level.lock() {
            *l = params.at(&["_meta", META_LOG]).and_then(Json::as_str).and_then(|x| LEVELS.iter().position(|y| *y == x));
        }
        if let Some(c) = session.caller().filter(|c| method.starts_with("resources/") && !c.scopes.contains(&crate::catalog::scopes::Scope::Read)) {
            return Some(error(id, INVALID_REQUEST, &format!("client \"{}\" lacks the read scope needed for resources", c.name)));
        }
        let cache = |mut j: Json, ttl: i64| {
            j.insert("ttlMs", ttl);
            j.insert("cacheScope", "private");
            j
        };
        let r: Result<Json, (i64, String)> = match method {
            "server/discover" => Ok(cache(obj! {
                "supportedVersions" => Json::Array(SUPPORTED.iter().map(|v| Json::from(*v)).collect()),
                "capabilities" => obj! { "tools" => obj! { "listChanged" => true }, "resources" => obj! { "subscribe" => true, "listChanged" => true }, "prompts" => obj! { "listChanged" => false } },
                "instructions" => INSTRUCTIONS,
            }, 60_000)),
            "tools/list" => Ok(cache(self.list_tools(params), 5_000)),
            "tools/call" => {
                let r = self.call_tool(session, id, params, progress)?;
                return Some(modern_result(r));
            }
            "resources/list" => Ok(cache(obj! { "resources" => resources::list(&self.handle) }, 5_000)),
            "resources/templates/list" => Ok(cache(obj! { "resourceTemplates" => resources::templates() }, 60_000)),
            "resources/read" => match params.get("uri").and_then(Json::as_str) {
                Some(uri) => resources::read(&self.reader(session.caller()), uri).map(|c| cache(obj! { "contents" => c }, 0)).map_err(|e| (if e.code == "not_found" { INVALID_PARAMS } else { INTERNAL_ERROR }, e.message)),
                None => Err((INVALID_PARAMS, "uri is missing".to_string())),
            },
            "prompts/list" => Ok(cache(obj! { "prompts" => prompts::list() }, 60_000)),
            "prompts/get" => prompts::get(params.get("name").and_then(Json::as_str).unwrap_or(""), params.get("arguments").unwrap_or(&Json::Null)).map_err(|e| (INVALID_PARAMS, e)),
            "completion/complete" => Ok(obj! { "completion" => obj! { "values" => Json::Array(Vec::new()), "hasMore" => false } }),
            "subscriptions/listen" => {
                let l = Listen::parse(id, params);
                if let Some(c) = session.caller().filter(|c| l.needs_read() && !c.scopes.contains(&crate::catalog::scopes::Scope::Read)) {
                    return Some(error(id, INVALID_REQUEST, &format!("client \"{}\" lacks the read scope needed for resource subscriptions", c.name)));
                }
                // stdio: acknowledge on the channel; the response comes when it ends.
                session.notify_raw(l.ack());
                session.listen(l);
                return None;
            }
            other => Err((METHOD_NOT_FOUND, format!("method not found in {MODERN}: {other}"))),
        };
        Some(match r {
            Ok(v) => modern_result(response(id, v)),
            Err((code, m)) => error(id, code, &m),
        })
    }

    fn notification(&self, session: &Session, method: &str, params: &Json) {
        match method {
            "notifications/initialized" => session.initialized.store(true, Ordering::SeqCst),
            "notifications/cancelled" => {
                let Some(rid) = params.get("requestId") else { return };
                // A 2026-07-28 subscription ends with a final response.
                if session.unlisten(rid) {
                    session.notify_raw(modern_result(response(rid, obj! { "_meta" => obj! { META_SUB => rid.clone() } })));
                    return;
                }
                let key = rid.to_compact();
                let task = {
                    let f = session.inflight.lock().unwrap_or_else(|e| e.into_inner());
                    let mut c = session.cancelled.lock().unwrap_or_else(|e| e.into_inner());
                    if !c.contains(&key) {
                        if c.len() >= 256 {
                            c.pop_front();
                        }
                        c.push_back(key.clone());
                    }
                    f.get(&key).copied()
                };
                if let Some(task) = task {
                    self.handle.tasks.cancel(task);
                }
            }
            _ => {}
        }
    }

    fn initialize(&self, session: &Session, params: &Json) -> Json {
        let asked = params.get("protocolVersion").and_then(Json::as_str).unwrap_or(PROTOCOL);
        let chosen = if SUPPORTED.contains(&asked) { asked } else { PROTOCOL };
        if let Ok(mut p) = session.protocol.lock() {
            *p = chosen.to_string();
        }
        if let Ok(mut c) = session.client.lock() {
            *c = params.at(&["clientInfo", "name"]).and_then(Json::as_str).unwrap_or("client").chars().take(60).collect();
        }
        obj! {
            "protocolVersion" => chosen,
            "capabilities" => obj! {
                "tools" => obj! { "listChanged" => true },
                "resources" => obj! { "subscribe" => true, "listChanged" => true },
                "prompts" => obj! { "listChanged" => false },
                "logging" => Json::object(),
            },
            "serverInfo" => obj! { "name" => "modeldive", "title" => "ModelDive", "version" => env!("CARGO_PKG_VERSION") },
            "instructions" => INSTRUCTIONS,
        }
    }

    /// The tools that apply to the open model.
    pub fn tools(&self) -> Vec<Capability> {
        let meta = self.handle.meta();
        meta.caps.iter().filter(|c| c.applies(meta.kind)).cloned().collect()
    }

    /// `tools/list`. By default every tool that applies (as before) plus `tools_search` and
    /// `tools_call`. `MODELDIVE_MCP_TOOLS=core` (or `_meta["io.modeldive/tools"] = "core"` on
    /// the request) lists only the small core the assistant uses plus those two, for clients
    /// that pay for every listed tool. Standard MCP paging: a `cursor` from `nextCursor`, pages
    /// of `MODELDIVE_MCP_PAGE_SIZE` tools (0 or unset: one page, so clients that never page see
    /// everything as before).
    fn list_tools(&self, params: &Json) -> Json {
        use crate::assistant::deferred;
        let core = std::env::var("MODELDIVE_MCP_TOOLS").is_ok_and(|v| v == "core") || params.at(&["_meta", "io.modeldive/tools"]).and_then(Json::as_str) == Some("core");
        let mut list: Vec<Json> = self.tools().iter().filter(|c| !core || deferred::is_core(c)).map(tool_json).collect();
        for t in deferred::meta_tools() {
            let read_only = t.get("name").and_then(Json::as_str) == Some(deferred::SEARCH);
            list.push(obj! {
                "name" => t.get("name").cloned().unwrap_or_default(),
                "description" => t.get("description").cloned().unwrap_or_default(),
                "inputSchema" => t.get("parameters").cloned().unwrap_or_default(),
                "annotations" => obj! { "readOnlyHint" => read_only, "idempotentHint" => read_only, "openWorldHint" => false },
            });
        }
        let size = std::env::var("MODELDIVE_MCP_PAGE_SIZE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let cursor = params.get("cursor").and_then(Json::as_str);
        let start = cursor.and_then(|c| c.parse::<usize>().ok()).unwrap_or(0).min(list.len());
        let size = if size == 0 && cursor.is_some() { 100 } else { size };
        if size == 0 {
            return obj! { "tools" => Json::Array(list) };
        }
        let end = (start + size).min(list.len());
        let mut out = obj! { "tools" => Json::Array(list[start..end].to_vec()) };
        if end < list.len() {
            out.insert("nextCursor", end.to_string());
        }
        out
    }

    fn call_tool(&self, session: &Session, id: &Json, params: &Json, progress: &mut dyn FnMut(Json) -> bool) -> Option<Json> {
        self.call_tool_inner(session, id, params, progress, true)
    }

    fn call_tool_inner(&self, session: &Session, id: &Json, params: &Json, progress: &mut dyn FnMut(Json) -> bool, allow_structured: bool) -> Option<Json> {
        use crate::assistant::deferred;
        let Some(name) = params.get("name").and_then(Json::as_str) else { return Some(error(id, INVALID_PARAMS, "name is missing")) };
        let caller = session.caller();
        let origin = match &caller {
            Some(c) => format!("mcp:{} [{}]", session.client.lock().map(|c| c.clone()).unwrap_or_default(), c.label()),
            None => format!("mcp:{}", session.client.lock().map(|c| c.clone()).unwrap_or_default()),
        };
        // The deferred-loading pair: search requires Scope::Read; a generic call unwraps into
        // the capability it names (same preflight, gate, scopes and confirmations).
        if name == deferred::SEARCH {
            if let Some(c) = caller.as_ref().filter(|c| !c.scopes.contains(&Scope::Read)) {
                let e = CallError::new("forbidden", format!("client \"{}\" lacks the read scope needed for tools_search", c.name));
                self.handle.log_refused(&origin, deferred::SEARCH, params.get("arguments").unwrap_or(&Json::Null), &e);
                return Some(response(id, tool_result_for(Err(e), false)));
            }
            let args = params.get("arguments").cloned().unwrap_or_else(Json::object);
            // `tools_search` declares no `outputSchema`, so omit `structuredContent` per MCP spec.
            return Some(response(id, tool_result_for(Ok(Value { json: deferred::search(&self.tools(), &args, &|_| None), png: None }), false)));
        }
        if name == deferred::CALL {
            let c = deferred::inner(&crate::assistant::Call { id: String::new(), name: name.to_string(), args: params.get("arguments").cloned().unwrap_or_else(Json::object) });
            if c.name.is_empty() || c.name == deferred::CALL || c.name == deferred::SEARCH {
                return Some(error(id, INVALID_PARAMS, "tools_call needs the name of a tool (find one with tools_search)"));
            }
            let mut p = params.clone();
            p.insert("name", c.name);
            p.insert("arguments", c.args);
            // `tools_call` declares no `outputSchema`, so omit `structuredContent` per MCP spec.
            return self.call_tool_inner(session, id, &p, progress, false);
        }
        let meta = self.handle.meta();
        let Some(cap) = meta.find(name).cloned() else { return Some(error(id, INVALID_PARAMS, &format!("Unknown tool: {name}"))) };
        let has_output_schema = allow_structured && !cap.output.is_null();
        let args = match params.get("arguments") {
            None | Some(Json::Null) => Json::object(),
            Some(a) => a.clone(),
        };
        let token = params.at(&["_meta", "progressToken"]).cloned();
        let key = id.to_compact();
        // Run spec::validate & check_paths BEFORE Gate::check / Confirmer::ask.
        if let Err(e) = crate::catalog::confirm::scopes_ok(caller.as_ref(), &cap, &args) {
            self.handle.log_refused(&origin, &cap.name, &args, &e);
            return Some(response(id, tool_result_for(Err(e), has_output_schema)));
        }
        if let Err(e) = self.handle.preflight(&cap.name, &args) {
            return Some(response(id, tool_result_for(Err(e), has_output_schema)));
        }
        if let Err(e) = self.gate.check(caller.as_ref(), &cap, &args) {
            self.handle.log_refused(&origin, &cap.name, &args, &e);
            session.log("warning", obj! { "tool" => cap.tool_name(), "ok" => false, "denied" => e.code });
            return Some(response(id, tool_result_for(Err(e), has_output_schema)));
        }
        // Check if cancelled before dispatch (and remove the cancelled id once handled).
        let cancelled_early = session
            .cancelled
            .lock()
            .map(|mut c| {
                let before = c.len();
                c.retain(|x| x != &key);
                c.len() != before
            })
            .unwrap_or(false);
        if cancelled_early {
            return None;
        }
        let started = std::time::Instant::now();
        let ctx = CallContext { caller: caller.clone(), gate: Some(self.gate.clone()) };
        let r = match self.handle.call_with_ctx(&cap.name, args, &origin, Some(ctx)) {
            Ok(Started::Done(v)) => Ok(v),
            Ok(Started::Task(task)) => {
                let already_cancelled = {
                    let mut f = session.inflight.lock().unwrap_or_else(|e| e.into_inner());
                    f.insert(key.clone(), task);
                    session.cancelled.lock().unwrap_or_else(|e| e.into_inner()).contains(&key)
                };
                if already_cancelled {
                    self.handle.tasks.cancel(task);
                }
                let mut text = String::new();
                let mut last = 0.0f64;
                let r = self.handle.wait_task(task, Duration::from_secs(3600), &mut |seq, ev| {
                    let Some(tok) = &token else { return true };
                    let (fraction, message) = match ev.get("type").and_then(Json::as_str) {
                        Some("progress") => (ev.get("progress").and_then(Json::as_f64).unwrap_or(0.0), ev.get("message").and_then(Json::as_str).unwrap_or("").to_string()),
                        Some("token") => {
                            text.push_str(ev.get("text").and_then(Json::as_str).unwrap_or(""));
                            let tail: String = text.chars().rev().take(80).collect::<Vec<_>>().into_iter().rev().collect();
                            (f64::NAN, tail)
                        }
                        Some("partial") => (f64::NAN, ev.get("context").and_then(Json::as_str).unwrap_or("").chars().take(200).collect()),
                        _ => return true,
                    };
                    // Progress must grow with every notification.
                    let _ = seq;
                    let p = if fraction.is_nan() { last } else { fraction * 100.0 }.max(last + 0.01);
                    last = p;
                    let mut n = obj! { "progressToken" => tok.clone(), "progress" => p, "message" => message };
                    if p <= 100.0 {
                        n.insert("total", 100.0);
                    }
                    progress(obj! { "jsonrpc" => "2.0", "method" => "notifications/progress", "params" => n })
                });
                if let Ok(mut f) = session.inflight.lock() {
                    f.remove(&key);
                }
                r
            }
            Err(e) => Err(e),
        };
        session.log(if r.is_ok() { "info" } else { "warning" }, obj! { "tool" => cap.tool_name(), "ok" => r.is_ok(), "ms" => started.elapsed().as_secs_f64() * 1000.0 });
        let was_cancelled = session
            .cancelled
            .lock()
            .map(|mut c| {
                let before = c.len();
                c.retain(|x| x != &key);
                c.len() != before
            })
            .unwrap_or(false);
        if was_cancelled {
            return None;
        }
        Some(match r {
            Err(e) if e.code == "not_found" && meta.find(name).is_none() => error(id, INVALID_PARAMS, &e.message),
            r => response(id, tool_result_for(r, has_output_schema)),
        })
    }
}

const INSTRUCTIONS: &str = "ModelDive opens machine-learning models (language, vision, speech, diffusion, classical) and shows how they work. Start with model_current (or model_open with a path or hf://owner/repo), then views_list to see what applies. No model in mind? models_ready lists Hugging Face models checked to run here by purpose, models_use opens one and starts it with an example, models_download keeps it. learn_why opens the lesson behind a view, and the view Start here is a course from zero. view_* tools act in the app's views (the user sees the same window); runner_* tools run the model directly; snapshot_view returns a picture of any view. tools_search finds tools by words or view (with their schemas) and tools_call runs any tool by name, for clients that list only the core (MODELDIVE_MCP_TOOLS=core). Long tools report progress and can be cancelled. A tool denied for lack of a scope, or by the user in the window, returns isError with code forbidden or denied.";

/// A 2026-07-28 response: `resultType` and the server's identity in the result's `_meta`.
pub fn modern_result(mut r: Json) -> Json {
    if let Json::Object(fields) = &mut r {
        for (k, v) in fields.iter_mut() {
            if k == "result" {
                if v.get("resultType").is_none() {
                    v.insert("resultType", "complete");
                }
                let mut meta = v.get("_meta").cloned().unwrap_or_else(Json::object);
                meta.insert(META_SERVER, obj! { "name" => "modeldive", "version" => env!("CARGO_PKG_VERSION") });
                v.insert("_meta", meta);
            }
        }
    }
    r
}

/// A tool definition as `tools/list` gives it.
pub fn tool_json(c: &Capability) -> Json {
    obj! {
        "name" => c.tool_name(),
        "title" => c.title.clone(),
        "description" => c.description.clone(),
        "inputSchema" => c.input_schema(),
        "outputSchema" => c.output.clone(),
        "annotations" => obj! {
            "title" => c.title.clone(),
            "readOnlyHint" => c.read_only,
            "destructiveHint" => !c.read_only && (c.writes || crate::catalog::scopes::base(c) == crate::catalog::scopes::Scope::Modify),
            "idempotentHint" => c.read_only,
            "openWorldHint" => c.open_world,
        },
    }
}

/// A call's outcome as a `tools/call` result: structured content (when `outputSchema` is declared),
/// its JSON as text, and the picture as an image block; failures are tool errors the model can read.
pub fn tool_result(r: Result<Value, CallError>) -> Json {
    tool_result_for(r, true)
}

pub fn tool_result_for(r: Result<Value, CallError>, has_output_schema: bool) -> Json {
    match r {
        Ok(v) => {
            let structured = match &v.json {
                Json::Object(_) => v.json.clone(),
                other => obj! { "value" => other.clone() },
            };
            let mut text = structured.to_compact();
            if text.len() > 200_000 {
                text = format!("{}… (truncated; the structured content has it all)", text.chars().take(200_000).collect::<String>());
            }
            let mut content = vec![obj! { "type" => "text", "text" => text }];
            if let Some(png) = &v.png {
                content.push(obj! { "type" => "image", "data" => crate::catalog::util::base64(png), "mimeType" => "image/png" });
            }
            let mut out = obj! { "content" => Json::Array(content), "isError" => false };
            if has_output_schema {
                out.insert("structuredContent", structured);
            }
            out
        }
        Err(e) => obj! { "content" => Json::Array(vec![obj! { "type" => "text", "text" => format!("{}: {}", e.code, e.message) }]), "isError" => true },
    }
}

fn hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The full listing still has every tool plus the search/call pair; the core listing is
    /// short; paging follows `cursor`/`nextCursor`; `tools_call` runs the tool it names.
    #[test]
    fn short_listing_search_and_generic_call() {
        let _dir = crate::settings::test_dir();
        let h = crate::catalog::headless::spawn(None, false).expect("owner");
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        h.handle.call_wait("model.open", obj! { "path" => model }, "test", Duration::from_secs(60), &mut |_, _| true).expect("open");
        let mcp = Mcp::new(h.handle.clone());
        let s = Session::new("test");
        assert!(mcp.tools().len() > 100);
        let rpc = |id: i64, method: &str, params: Json| obj! { "jsonrpc" => "2.0", "id" => id, "method" => method, "params" => params };
        // Uninitialized session rejects tools/list (allows ping and initialize).
        let uninit = mcp.handle(&s, &rpc(0, "tools/list", Json::object()), &mut |_| true).expect("err");
        assert_eq!(uninit.at(&["error", "code"]).and_then(Json::as_i64), Some(INVALID_REQUEST));
        assert!(mcp.handle(&s, &rpc(0, "ping", Json::object()), &mut |_| true).and_then(|r| r.get("result").cloned()).is_some());
        assert!(mcp.handle(&s, &rpc(0, "initialize", obj! { "protocolVersion" => PROTOCOL }), &mut |_| true).and_then(|r| r.get("result").cloned()).is_some());
        mcp.handle(&s, &obj! { "jsonrpc" => "2.0", "method" => "notifications/initialized" }, &mut |_| true);
        let list = |p: Json| mcp.handle(&s, &rpc(1, "tools/list", p), &mut |_| true).and_then(|r| r.get("result").cloned()).expect("result");
        let all = list(Json::object());
        let n_all = all.get("tools").and_then(Json::as_array).map_or(0, |t| t.len());
        assert_eq!(n_all, mcp.tools().len() + 2);
        assert!(all.get("nextCursor").is_none());
        let core = list(obj! { "_meta" => obj! { "io.modeldive/tools" => "core" } });
        let names: Vec<String> = core.get("tools").and_then(Json::as_array).unwrap().iter().filter_map(|t| t.get("name").and_then(Json::as_str).map(String::from)).collect();
        assert!(names.len() < 25 && names.contains(&"tools_search".to_string()) && names.contains(&"views_open".to_string()), "{names:?}");
        // Paging: a client that sends a cursor gets pages of 100 and a nextCursor.
        let mut seen = 0;
        let mut cursor = Some("0".to_string());
        while let Some(c) = cursor {
            let page = list(obj! { "cursor" => c });
            seen += page.get("tools").and_then(Json::as_array).map_or(0, |t| t.len());
            cursor = page.get("nextCursor").and_then(Json::as_str).map(String::from);
        }
        assert_eq!(seen, n_all);
        let call = |name: &str, args: Json| mcp.handle(&s, &rpc(2, "tools/call", obj! { "name" => name, "arguments" => args }), &mut |_| true).and_then(|r| r.get("result").cloned()).expect("result");
        let found = call("tools_search", obj! { "query" => "workspace get" });
        assert!(found.to_compact().contains("workspace_get"));
        let r = call("tools_call", obj! { "name" => "workspace_get", "arguments" => Json::object() });
        assert_eq!(r.get("isError").and_then(Json::as_bool), Some(false), "{}", r.to_compact());
    }

    #[test]
    fn replay_buffer_is_bounded() {
        let s = Session::new("test");
        for i in 0..(REPLAY + 10) {
            s.record(&obj! { "n" => i as i64 });
        }
        assert!(s.replay_after(0).is_none(), "the oldest were dropped: a gap");
        let tail = s.replay_after((REPLAY + 5) as u64).unwrap_or_default();
        assert_eq!(tail.len(), 5);
        assert_eq!(tail[0].0, (REPLAY + 6) as u64);
    }

    #[test]
    fn modern_versions_and_listen_filter() {
        let m = obj! { "jsonrpc" => "2.0", "id" => 1, "method" => "tools/list", "params" => obj! { "_meta" => obj! { META_VERSION => "2026-07-28" } } };
        assert_eq!(modern_version(&m), Some(MODERN));
        let e = unsupported_version(&Json::from(1), "1900-01-01");
        assert_eq!(e.at(&["error", "code"]).and_then(Json::as_i64), Some(UNSUPPORTED_VERSION));
        let l = Listen::parse(&Json::from(7), &obj! { "notifications" => obj! { "toolsListChanged" => true, "resourceSubscriptions" => Json::Array(vec![Json::from("a://b")]) } });
        let s = Session::new("test");
        s.listen(l);
        s.notify("notifications/tools/list_changed", Json::object());
        s.notify("notifications/resources/updated", obj! { "uri" => "a://other" });
        s.notify("notifications/resources/updated", obj! { "uri" => "a://b" });
        let a = s.next_notification(Duration::ZERO).unwrap_or_default();
        assert_eq!(a.at(&["params", "_meta", META_SUB]).and_then(Json::as_i64), Some(7));
        let b = s.next_notification(Duration::ZERO).unwrap_or_default();
        assert_eq!(b.at(&["params", "uri"]).and_then(Json::as_str), Some("a://b"));
        assert!(s.next_notification(Duration::ZERO).is_none(), "not legacy: no untagged copies");
    }
}
