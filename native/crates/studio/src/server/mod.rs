//! The local server: the OpenAI-compatible routes (`openai`), the capability API (`api`, under
//! `/v1`, with `/openapi.json`) and MCP over Streamable HTTP (`mcp_http`, `/mcp`), on one port.
//!
//! It listens on 127.0.0.1 only. Every route but `/health` needs a client token
//! (`Authorization: Bearer …`; `catalog::clients`), checked against the capability's scopes
//! (`catalog::scopes`) and, in the window, confirmed by the user (`catalog::confirm`). The
//! OpenAI-compatible routes need the `run` scope, unless the "allow model routes without a key
//! on this computer" switch (`Access::open_model_routes`, off by default) is on. Requests
//! with an `Origin` header that is not this computer are refused (DNS rebinding); no CORS
//! headers are sent unless `MODELDIVE_API_CORS` names an origin. Each connection has read and
//! write timeouts and size limits (`http::LIMITS`); at most `MAX_CONNECTIONS` at once.

pub mod api;
pub mod http;
pub mod mcp_http;
pub mod mcp_modern;
pub mod openai;
mod turns;

use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::catalog::clients::Clients;
use crate::catalog::confirm::{Confirmer, Gate};
use crate::catalog::owner::Handle;
use crate::catalog::scopes::Scope;
use crate::lang::trf;
use crate::mcp::Mcp;
use crate::Engine;

pub use openai::LogLine;

pub const MAX_CONNECTIONS: usize = 32;
/// Separate pool for long-lived SSE streams so idle event listeners never starve short RPC workers.
pub const MAX_SSE_CONNECTIONS: usize = 32;

/// Tracks whether a connection currently occupies an RPC worker slot or a long-lived SSE slot.
pub struct ConnSlot<'a> {
    rpc: &'a AtomicUsize,
    sse: &'a AtomicUsize,
    in_sse: bool,
}

impl<'a> ConnSlot<'a> {
    fn new(rpc: &'a AtomicUsize, sse: &'a AtomicUsize) -> Self {
        Self { rpc, sse, in_sse: false }
    }

    /// Move this connection from the short-RPC worker pool into the SSE pool. Returns `false` if
    /// the SSE pool is already full (leaving the connection in the RPC pool to return 503).
    pub fn promote_to_sse(&mut self) -> bool {
        if self.in_sse {
            return true;
        }
        if self.sse.fetch_add(1, Ordering::SeqCst) >= MAX_SSE_CONNECTIONS {
            self.sse.fetch_sub(1, Ordering::SeqCst);
            return false;
        }
        self.rpc.fetch_sub(1, Ordering::SeqCst);
        self.in_sse = true;
        true
    }
}

impl Drop for ConnSlot<'_> {
    fn drop(&mut self) {
        if self.in_sse {
            self.sse.fetch_sub(1, Ordering::SeqCst);
        } else {
            self.rpc.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// The engine the OpenAI routes use (set when the open model's engine is ready).
pub type EngineSlot = Arc<Mutex<Option<(Arc<Engine>, String)>>>;
/// The vision-language model the chat route answers with (set when the open VLM is ready).
pub type VlmSlot = Arc<Mutex<Option<(Arc<modeldive_engine::vlm::Vlm>, String)>>>;

pub struct Server {
    pub port: u16,
    stop: Arc<AtomicBool>,
    /// OpenAI-compatible requests.
    pub log: Arc<Mutex<Vec<LogLine>>>,
    pub served: Arc<AtomicU64>,
    pub engine: EngineSlot,
    /// Whether a question may load the open model (`LOAD_*`).
    pub loader: Arc<AtomicU8>,
    pub vlm: VlmSlot,
    pub mcp: Arc<Mcp>,
    pub open_model_routes: bool,
}

/// Who may call: the client tokens, the window's confirmer, and the keyless-model-routes switch.
#[derive(Clone)]
pub struct Access {
    pub clients: Arc<Clients>,
    pub confirm: Option<Arc<Confirmer>>,
    pub open_model_routes: bool,
    /// `--allow`: the most any token may do here (None: whatever its scopes say).
    pub ceiling: Option<Vec<Scope>>,
}

impl Access {
    /// Only the app's own token (tests, simple embedding).
    pub fn token(token: &str) -> Access {
        Access { clients: Arc::new(Clients::memory(token)), confirm: None, open_model_routes: false, ceiling: None }
    }
    pub fn gate(&self) -> Gate {
        Gate { clients: Some(self.clients.clone()), confirm: self.confirm.clone() }
    }
}

/// Who loads the open model when a question comes before anything has used it: nobody (there is
/// none, or it failed to load), the app on request, the app now.
pub const LOAD_NONE: u8 = 0;
pub const LOAD_CAN: u8 = 1;
pub const LOAD_ASKED: u8 = 2;

struct Shared {
    access: Access,
    gate: Gate,
    handle: Handle,
    mcp: Arc<Mcp>,
    engine: EngineSlot,
    loader: Arc<AtomicU8>,
    vlm: VlmSlot,
    log: Arc<Mutex<Vec<LogLine>>>,
    served: Arc<AtomicU64>,
    busy: turns::Turns,
    stop: Arc<AtomicBool>,
    open: AtomicUsize,
    sse_open: AtomicUsize,
    port: u16,
    cors: Option<String>,
}

impl Server {
    pub fn start(handle: Handle, token: String, port: u16, engine: EngineSlot) -> Result<Server, String> {
        Server::start_with(handle, Access::token(&token), port, engine)
    }

    pub fn start_with(handle: Handle, access: Access, port: u16, engine: EngineSlot) -> Result<Server, String> {
        Server::start_slots(handle, access, port, engine, Default::default())
    }

    /// As `start_with`, with the slot the vision-language chat route reads.
    pub fn start_slots(handle: Handle, access: Access, port: u16, engine: EngineSlot, vlm: VlmSlot) -> Result<Server, String> {
        let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| trf("Could not listen on port {}: {}", &[&port, &e]))?;
        let port = listener.local_addr().map(|a| a.port()).unwrap_or(port);
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let stop = Arc::new(AtomicBool::new(false));
        let gate = access.gate();
        let open_model_routes = access.open_model_routes;
        let mcp = Mcp::with_gate(handle.clone(), gate.clone());
        let shared = Arc::new(Shared {
            access,
            gate,
            handle,
            mcp: mcp.clone(),
            engine,
            loader: Arc::new(AtomicU8::new(LOAD_NONE)),
            vlm,
            log: Arc::new(Mutex::new(Vec::new())),
            served: Arc::new(AtomicU64::new(0)),
            busy: turns::Turns::default(),
            stop: stop.clone(),
            open: AtomicUsize::new(0),
            sse_open: AtomicUsize::new(0),
            port,
            cors: std::env::var("MODELDIVE_API_CORS").ok().filter(|o| !o.is_empty()),
        });
        let server = Server { port, stop: stop.clone(), log: shared.log.clone(), served: shared.served.clone(), engine: shared.engine.clone(), loader: shared.loader.clone(), vlm: shared.vlm.clone(), mcp, open_model_routes };
        std::thread::Builder::new()
            .name("modeldive-server".into())
            .spawn(move || {
                while !shared.stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let s = shared.clone();
                            if s.open.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                                s.open.fetch_sub(1, Ordering::SeqCst);
                                let mut stream = stream;
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                                http::error(&mut stream, 503, "busy", "too many connections");
                                continue;
                            }
                            let s_err = s.clone();
                            let spawned = std::thread::Builder::new().name("modeldive-conn".into()).spawn(move || {
                                let mut slot = ConnSlot::new(&s.open, &s.sse_open);
                                modeldive_engine::pool::below_interface();
                                connection(stream, &s, &mut slot);
                            });
                            if spawned.is_err() {
                                s_err.open.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(20)),
                        Err(_) => std::thread::sleep(Duration::from_millis(100)),
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        crate::journal::note(crate::journal::SERVER_ON, modeldive_core::obj! { "port" => port as i64 });
        Ok(server)
    }

    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    pub fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn set_engine(&self, e: Option<(Arc<Engine>, String)>) {
        if let Ok(mut s) = self.engine.lock() {
            *s = e;
        }
    }

    pub fn has_engine(&self) -> bool {
        self.engine.lock().map(|e| e.is_some()).unwrap_or(false) || self.vlm.lock().map(|e| e.is_some()).unwrap_or(false)
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Ok(s) = self.mcp.sessions.lock() {
            for v in s.values() {
                v.close();
            }
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}

fn valid_port(port: &str) -> bool {
    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok_and(|p| p >= 1)
}

/// Is an `Origin` authority or `Host` header strictly this computer?
fn local_host(host: &str) -> bool {
    if host.is_empty() || host.bytes().any(|b| b <= b' ' || b >= 127 || matches!(b, b'@' | b'/' | b'\\' | b'?' | b'#')) {
        return false;
    }
    let (name, port) = if let Some(rest) = host.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else { return false };
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            Some(p)
        } else {
            return false;
        };
        (format!("[{addr}]"), port)
    } else if let Some((addr, p)) = host.split_once(':') {
        (addr.to_string(), Some(p))
    } else {
        (host.to_string(), None)
    };
    if port.is_some_and(|p| !valid_port(p)) {
        return false;
    }
    matches!(name.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "[::1]")
}

fn local_origin(o: &str) -> bool {
    let Some(authority) = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://")) else {
        return false;
    };
    local_host(authority)
}

fn connection(mut stream: TcpStream, s: &Shared, slot: &mut ConnSlot<'_>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let peer_ip = stream.peer_addr().ok().map(|a| a.ip());
    let req = match http::read_request_tcp(&mut stream, http::LIMITS) {
        Ok(r) => r,
        Err(http::ParseError::Closed) => return,
        Err(e) => {
            http::error(&mut stream, e.status(), "bad_request", e.message());
            return;
        }
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let hosts: Vec<&str> = req.header_values("host").collect();
    if hosts.len() > 1 {
        http::error(&mut stream, 400, "bad_request", "duplicate Host header");
        return;
    }
    if hosts.is_empty() {
        http::error(&mut stream, 400, "bad_request", "missing Host header");
        return;
    }
    if hosts.first().is_some_and(|h| !local_host(h)) {
        http::error(&mut stream, 403, "forbidden_host", "requests with a non-local Host header are refused");
        return;
    }
    let origins: Vec<&str> = req.header_values("origin").collect();
    if origins.len() > 1 {
        http::error(&mut stream, 400, "bad_request", "duplicate Origin header");
        return;
    }
    let origin = origins.first().copied();
    let cors: Vec<(&str, String)> = match (&s.cors, origin) {
        (Some(allowed), Some(o)) if o == allowed => vec![
            ("Access-Control-Allow-Origin", o.to_string()),
            ("Access-Control-Expose-Headers", "MCP-Session-Id".into()),
            ("Vary", "Origin".into()),
        ],
        _ => Vec::new(),
    };
    if let Some(o) = origin {
        if !local_origin(o) && s.cors.as_deref() != Some(o) {
            http::error(&mut stream, 403, "forbidden_origin", "requests from web pages on other sites are refused");
            return;
        }
    }
    let path = req.path.clone();
    if req.method == "OPTIONS" {
        let mut extra = cors.clone();
        if !cors.is_empty() {
            extra.push(("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept, Mcp-Session-Id, MCP-Protocol-Version, Mcp-Method, Mcp-Name, Last-Event-ID".into()));
            extra.push(("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS".into()));
        }
        http::respond(&mut stream, 204, "", &extra, b"");
        return;
    }
    if req.method == "GET" && path == "/health" {
        http::respond(&mut stream, 200, "application/json", &cors, br#"{"status":"ok"}"#);
        return;
    }
    let ours = path == "/mcp" || path == "/openapi.json" || path.starts_with("/v1/");
    let model_route = openai::is_route(&req.method, path.trim_end_matches('/'));
    if !ours && !model_route {
        http::error_with(&mut stream, 404, "not_found", &format!("no route for {} {path}", req.method), &cors);
        return;
    }
    let ceiling_allows_run = s.access.ceiling.as_ref().is_none_or(|max| max.contains(&Scope::Run));
    let caller = if model_route && s.access.open_model_routes {
        if !ceiling_allows_run {
            http::error_with(&mut stream, 403, "forbidden", "the server scope ceiling lacks the run scope needed for model routes", &cors);
            return;
        }
        None
    } else {
        match s.access.clients.authenticate_from(req.bearer(), peer_ip) {
            Ok(mut c) => {
                if let Some(max) = &s.access.ceiling {
                    c.scopes.retain(|x| max.contains(x));
                }
                Some(c)
            }
            Err(e) => {
                let mut h = cors.clone();
                if e.status() == 401 {
                    h.push(("WWW-Authenticate", "Bearer realm=\"modeldive\"".into()));
                }
                http::json(&mut stream, e.status(), &modeldive_core::obj! { "error" => modeldive_core::obj! { "code" => e.code(), "message" => e.message(), "type" => if e.status() == 401 { "invalid_request_error" } else { "rate_limit_error" } } }, &h);
                return;
            }
        }
    };
    if model_route {
        if let Some(c) = caller.as_ref().filter(|c| !c.scopes.contains(&Scope::Run)) {
            http::error_with(&mut stream, 403, "forbidden", &format!("client \"{}\" lacks the run scope needed for the model routes", c.name), &cors);
            return;
        }
        let vlm = s.vlm.lock().ok().and_then(|e| e.clone());
        if let Some((vlm, name)) = vlm {
            // Local picture paths need the files scope (the app's own token has every scope).
            let files = caller.as_ref().is_some_and(|c| c.scopes.contains(&Scope::Files));
            let line = openai::handle_vlm(&mut stream, &req, &vlm, &name, &s.busy, &s.stop, files, &cors);
            let n = s.served.fetch_add(1, Ordering::Relaxed);
            crate::recordings::serve_request(&name, n as usize, &line);
            crate::journal::served(&line.route, line.status);
            if let Ok(mut l) = s.log.lock() {
                l.push(line);
                let n = l.len();
                if n > 200 {
                    l.drain(..n - 200);
                }
            }
            return;
        }
        let mut engine = s.engine.lock().ok().and_then(|e| e.clone());
        // The first question loads the open model: ask the app for it, and wait. A window that has
        // just started gets a moment to say that it can.
        let start = std::time::Instant::now();
        while engine.is_none() && s.loader.load(Ordering::SeqCst) == LOAD_NONE && start.elapsed() < Duration::from_millis(1200) {
            modeldive_ui::wake();
            std::thread::sleep(Duration::from_millis(40));
            engine = s.engine.lock().ok().and_then(|e| e.clone());
        }
        if engine.is_none() && s.loader.load(Ordering::SeqCst) != LOAD_NONE {
            s.loader.store(LOAD_ASKED, Ordering::SeqCst);
            let since = std::time::Instant::now();
            while engine.is_none() && s.loader.load(Ordering::SeqCst) != LOAD_NONE && !s.stop.load(Ordering::Relaxed) && since.elapsed() < Duration::from_secs(300) {
                modeldive_ui::wake();
                std::thread::sleep(Duration::from_millis(50));
                engine = s.engine.lock().ok().and_then(|e| e.clone());
            }
        }
        match engine {
            Some((engine, name)) => {
                let line = openai::handle(&mut stream, &req, &engine, &name, &s.busy, &s.stop, &cors);
                let n = s.served.fetch_add(1, Ordering::Relaxed);
                crate::recordings::serve_request(&name, n as usize, &line);
                crate::journal::served(&line.route, line.status);
                if let Ok(mut l) = s.log.lock() {
                    l.push(line);
                    let n = l.len();
                    if n > 200 {
                        l.drain(..n - 200);
                    }
                }
            }
            None => {
                http::error_with(&mut stream, 503, "unavailable", "the open model has no text-generation engine loaded (open a language model; the engine loads on first use)", &cors);
            }
        }
        return;
    }
    if path == "/mcp" {
        if req.method == "GET" && !slot.promote_to_sse() {
            http::error_with(&mut stream, 503, "busy", "too many SSE connections", &cors);
            return;
        }
        mcp_http::handle(&mut stream, &req, &s.mcp, &s.stop, caller, &cors, slot);
    } else {
        api::handle(&mut stream, &req, &s.handle, s.port, &cors, &s.stop, &api::Who { caller, gate: &s.gate }, Some(slot));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn origins_and_tokens() {
        assert!(super::local_origin("http://localhost:8765"));
        assert!(super::local_origin("https://localhost:8765"));
        assert!(super::local_origin("http://127.0.0.1"));
        assert!(super::local_origin("http://[::1]:9"));
        assert!(super::local_origin("http://[::1]"));
        assert!(!super::local_origin("localhost:8765"));
        assert!(!super::local_origin("http://http://localhost"));
        assert!(!super::local_origin("http://localhost@evil.example"));
        assert!(!super::local_origin("http://localhost/evil"));
        assert!(!super::local_origin("http://localhost:0"));
        assert!(!super::local_origin("http://localhost:99999"));
        assert!(!super::local_origin("http://[::1]evil"));
        assert!(!super::local_origin("https://evil.example"));
        assert!(!super::local_origin("http://localhost.evil.example"));
        assert!(super::local_host("localhost:8765"));
        assert!(super::local_host("[::1]:8765"));
        assert!(!super::local_host("localhost/path"));
        assert!(!super::local_host("localhost@evil"));
        assert!(!super::local_host("localhost:0"));
    }
}
