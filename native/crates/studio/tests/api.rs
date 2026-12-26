//! The capability catalog through its surfaces: the HTTP API (auth, limits, typed errors, SSE
//! job events, cancel, snapshots, OpenAPI) and MCP over both transports (initialize →
//! tools/list → a quick tool → a long job with progress and cancel → resources/read), driven by
//! our own minimal clients against a headless app with a tiny language model open.

use std::io::{BufRead, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};
use modeldive_studio::catalog::headless;
use modeldive_studio::catalog::owner::Handle;
use modeldive_studio::catalog::clients::Clients;
use modeldive_studio::catalog::scopes::Scope;
use modeldive_studio::server::{Access, Server};

const TOKEN: &str = "md_test_token_0123456789abcdef0123456789";

struct App {
    handle: Handle,
    port: u16,
    clients: std::sync::Arc<Clients>,
    _server: Server,
}

fn app() -> &'static App {
    static APP: OnceLock<App> = OnceLock::new();
    APP.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("modeldive-api-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
        let h = headless::spawn(None, true).expect("owner");
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        h.handle.call_wait("model.open", obj! { "path" => model }, "test", Duration::from_secs(60), &mut |_, _| true).expect("open");
        // The engine loads after the model opens; until then the model routes rightly answer 503.
        let t0 = Instant::now();
        while h.engine.lock().map(|e| e.is_none()).unwrap_or(false) {
            assert!(t0.elapsed() < Duration::from_secs(60), "the engine did not load");
            std::thread::sleep(Duration::from_millis(10));
        }
        let clients = std::sync::Arc::new(Clients::memory(TOKEN));
        let access = Access { clients: clients.clone(), confirm: None, open_model_routes: false, ceiling: None };
        let server = Server::start_with(h.handle.clone(), access, 0, h.engine.clone()).expect("server");
        App { handle: h.handle, port: server.port, clients, _server: server }
    })
}

/// One HTTP exchange: (status, headers lower-cased, body).
fn http(method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> (u16, Vec<(String, String)>, Vec<u8>) {
    // The tests run side by side: generations that meet stand in line in the server.
    let mut s = TcpStream::connect(("127.0.0.1", app().port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(60))).ok();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    // The server may refuse early (a body too large) and close: keep reading what it said.
    let _ = s.write_all(req.as_bytes()).and_then(|_| s.write_all(body));
    let mut all = Vec::new();
    let _ = s.read_to_end(&mut all);
    let end = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(all.len());
    let head = String::from_utf8_lossy(&all[..end]).to_string();
    let mut lines = head.split("\r\n");
    let status = lines.next().and_then(|l| l.split(' ').nth(1)).and_then(|c| c.parse().ok()).unwrap_or(0);
    let hs = lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.to_ascii_lowercase(), v.trim().to_string())).collect();
    (status, hs, all.get(end + 4..).unwrap_or(&[]).to_vec())
}

const AUTH: (&str, &str) = ("Authorization", "Bearer md_test_token_0123456789abcdef0123456789");

fn call(name: &str, args: &str) -> (u16, Json) {
    let (st, _, b) = http("POST", &format!("/v1/call/{name}"), &[AUTH], args.as_bytes());
    (st, Json::parse(&String::from_utf8_lossy(&b)).unwrap_or_default())
}

/// The data lines of an SSE body: (event, data).
fn sse(body: &[u8]) -> Vec<(String, String)> {
    let text = String::from_utf8_lossy(body);
    let mut out = Vec::new();
    for block in text.split("\n\n") {
        let mut ev = String::new();
        let mut data = String::new();
        for l in block.lines() {
            if let Some(e) = l.strip_prefix("event: ") {
                ev = e.to_string();
            } else if let Some(d) = l.strip_prefix("data: ") {
                data.push_str(d);
            }
        }
        if !data.is_empty() {
            out.push((ev, data));
        }
    }
    out
}

#[test]
fn http_auth_limits_and_errors() {
    let _ = app();
    assert_eq!(http("GET", "/health", &[], b"").0, 200);
    let (st, h, _) = http("GET", "/v1/capabilities", &[], b"");
    assert_eq!(st, 401);
    assert!(h.iter().any(|(k, _)| k == "www-authenticate"));
    assert_eq!(http("GET", "/v1/capabilities", &[("Authorization", "Bearer wrong")], b"").0, 401);
    assert_eq!(http("GET", "/mcp", &[("Authorization", "Bearer wrong")], b"").0, 401);
    // A web page elsewhere may not call in (DNS rebinding).
    assert_eq!(http("GET", "/v1/capabilities", &[AUTH, ("Origin", "https://evil.example")], b"").0, 403);
    // No CORS by default.
    let (_, h, _) = http("GET", "/v1/capabilities", &[AUTH, ("Origin", "http://localhost:3000")], b"");
    assert!(!h.iter().any(|(k, _)| k == "access-control-allow-origin"));
    // Limits and typed errors.
    let big = vec![b'x'; 17 << 20];
    let (st, _, _) = http("POST", "/v1/call/model.current", &[AUTH], &big);
    assert!(st == 413 || st == 0, "{st}");
    let (st, j) = call("model.current", "{nope");
    assert_eq!((st, j.at(&["error", "code"]).and_then(Json::as_str)), (400, Some("invalid_arguments")));
    let (st, j) = call("no.such.thing", "{}");
    assert_eq!((st, j.at(&["error", "code"]).and_then(Json::as_str)), (404, Some("not_found")));
    let (st, j) = call("tensors.list", r#"{"limit": "ten"}"#);
    assert_eq!((st, j.at(&["error", "code"]).and_then(Json::as_str)), (400, Some("invalid_arguments")));
    let (st, j) = call("tensors.list", r#"{"bogus": 1}"#);
    assert!(st == 400 && j.at(&["error", "message"]).and_then(Json::as_str).unwrap_or("").contains("unknown argument"));
    let (st, j) = call("runner.encode", r#"{"text":"x"}"#);
    assert_eq!((st, j.at(&["error", "code"]).and_then(Json::as_str)), (409, Some("not_applicable")));
    // Writing over a file needs overwrite; private settings are refused.
    let secret = std::env::var("MODELDIVE_SETTINGS_DIR").unwrap() + "/settings.json";
    let (st, j) = call("snapshot.view", &obj! { "view" => "Overview", "width" => 400, "height" => 300, "save_to" => secret }.to_compact());
    assert!(st == 403, "{st} {}", j.to_compact());
    // Garbage on the socket gets a 400, not a crash.
    let mut s = TcpStream::connect(("127.0.0.1", app().port)).unwrap();
    s.write_all(b"\x00\x01garbage\r\n\r\n").unwrap();
    let mut b = Vec::new();
    let _ = s.read_to_end(&mut b);
    assert!(String::from_utf8_lossy(&b).starts_with("HTTP/1.1 400"));
    assert_eq!(http("GET", "/health", &[], b"").0, 200);
}

#[test]
fn http_calls_jobs_and_snapshots() {
    let _ = app();
    let (st, j) = call("model.current", "");
    assert_eq!(st, 200, "{}", j.to_compact());
    assert_eq!(j.get("kind").and_then(Json::as_str), Some("text-generation"));
    let (st, j) = call("view.tensors.select", r#"{"name":"backbone.embeddings.weight"}"#);
    assert_eq!(st, 200, "{}", j.to_compact());
    let (_, ws) = call("workspace.get", "{}");
    assert_eq!(ws.get("tensor").and_then(Json::as_str), Some("backbone.embeddings.weight"));
    let (st, j) = call("runner.generate", r#"{"prompt":"hello","max_tokens":4,"chat":false}"#);
    assert_eq!(st, 200, "{}", j.to_compact());
    assert!(j.get("tokens").and_then(Json::as_array).is_some_and(|t| !t.is_empty()));
    // A long job: 202, then its events over SSE, ending with the result.
    let (st, _, b) = http("POST", "/v1/call/app.sleep?wait=0", &[AUTH], br#"{"ms": 600}"#);
    assert_eq!(st, 202);
    let task = Json::parse(&String::from_utf8_lossy(&b)).unwrap().get("task").and_then(Json::as_str).unwrap().to_string();
    let (st, h, b) = http("GET", &format!("/v1/jobs/{task}/events"), &[AUTH], b"");
    assert_eq!(st, 200);
    assert!(h.iter().any(|(k, v)| k == "content-type" && v.starts_with("text/event-stream")));
    let evs = sse(&b);
    assert!(evs.iter().any(|(e, _)| e == "progress"), "{evs:?}");
    assert!(evs.last().is_some_and(|(e, d)| e == "result" && d.contains("slept_ms")), "{evs:?}");
    // Cancel a running job.
    let (_, _, b) = http("POST", "/v1/call/app.sleep?wait=0", &[AUTH], br#"{"ms": 20000}"#);
    let task = Json::parse(&String::from_utf8_lossy(&b)).unwrap().get("task").and_then(Json::as_str).unwrap().to_string();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(http("DELETE", &format!("/v1/jobs/{task}"), &[AUTH], b"").0, 200);
    let t0 = Instant::now();
    loop {
        let (_, _, b) = http("GET", &format!("/v1/jobs/{task}"), &[AUTH], b"");
        let j = Json::parse(&String::from_utf8_lossy(&b)).unwrap_or_default();
        if j.get("status").and_then(Json::as_str) == Some("cancelled") {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "not cancelled: {}", j.to_compact());
        std::thread::sleep(Duration::from_millis(50));
    }
    // Streaming a call directly.
    let (st, _, b) = http("POST", "/v1/call/runner.generate", &[AUTH, ("Accept", "text/event-stream")], br#"{"prompt":"ab","max_tokens":6,"chat":false}"#);
    assert_eq!(st, 200);
    let evs = sse(&b);
    assert!(evs.iter().any(|(e, _)| e == "token"), "{evs:?}");
    assert!(evs.iter().any(|(e, _)| e == "result"));
    // Snapshot as PNG bytes.
    let (st, h, png) = http("GET", "/v1/snapshot/Overview.png?width=480&height=320&theme=dark", &[AUTH], b"");
    assert_eq!(st, 200);
    assert!(h.iter().any(|(k, v)| k == "content-type" && v == "image/png"));
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    // Resources and the documents.
    assert_eq!(http("GET", "/v1/models/current", &[AUTH], b"").0, 200);
    assert_eq!(http("GET", "/v1/results", &[AUTH], b"").0, 200);
    let (st, _, b) = http("GET", "/openapi.json", &[AUTH], b"");
    assert_eq!(st, 200);
    let doc = Json::parse(&String::from_utf8_lossy(&b)).unwrap();
    assert_eq!(doc.get("openapi").and_then(Json::as_str), Some("3.1.0"));
    let (_, _, b) = http("GET", "/v1/log", &[AUTH], b"");
    assert!(String::from_utf8_lossy(&b).contains("runner.generate"));
    // The OpenAI routes need a token too (scope run), sent as OpenAI clients send it.
    let (st, hs, _) = http("POST", "/v1/completions", &[], br#"{"prompt":"hi","max_tokens":3}"#);
    assert_eq!(st, 401);
    assert!(hs.iter().any(|(k, v)| k == "www-authenticate" && v.starts_with("Bearer")));
    assert_eq!(http("GET", "/v1/models", &[], b"").0, 401);
    let (st, _, b) = http("POST", "/v1/completions", &[AUTH], br#"{"prompt":"hi","max_tokens":3}"#);
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&b));
}

fn completion(body: &str) -> (u16, Json) {
    let (st, _, b) = http("POST", "/v1/completions", &[AUTH], body.as_bytes());
    (st, Json::parse(&String::from_utf8_lossy(&b)).unwrap_or(Json::Null))
}

/// Every form of `prompt`, one choice each in order; what is not supported is said, not ignored.
#[test]
fn completions_take_every_prompt_form() {
    let _ = app();
    let texts = |j: &Json| j.get("choices").and_then(Json::as_array).unwrap_or(&[]).iter().map(|c| (c.get("index").and_then(Json::as_i64).unwrap_or(-1), c.get("text").and_then(Json::as_str).unwrap_or("?").to_string())).collect::<Vec<_>>();
    let one = |p: &str| {
        let (st, j) = completion(&format!(r#"{{"prompt":{p},"max_tokens":4,"temperature":0}}"#));
        assert_eq!(st, 200, "{j:?}");
        texts(&j)
    };
    let (a, b) = (one("\"hi\""), one("\"you\""));
    let both = one(r#"["hi","you"]"#);
    assert_eq!(both, [(0, a[0].1.clone()), (1, b[0].1.clone())]);
    let ids = |t: &str| {
        let (_, _, b) = http("POST", "/tokenize", &[AUTH], format!(r#"{{"content":"{t}"}}"#).as_bytes());
        Json::parse(&String::from_utf8_lossy(&b)).unwrap().get("tokens").unwrap().to_compact()
    };
    let (x, y) = (ids("hi"), ids("you"));
    // Ids are taken as they are; the text form may add the model's start token.
    let (p, q) = (one(&x), one(&y));
    assert_eq!(one(&format!("[{x},{y}]")), [(0, p[0].1.clone()), (1, q[0].1.clone())]);
    let (st, j) = completion(r#"{"prompt":["hi","you"],"n":2,"max_tokens":2,"seed":1}"#);
    assert_eq!((st, texts(&j).iter().map(|t| t.0).collect::<Vec<_>>()), (200, vec![0, 1, 2, 3]));
    for bad in [
        r#"{"prompt":[]}"#, r#"{"prompt":[1,"a"]}"#, r#"{"prompt":["a",1]}"#, r#"{"prompt":[[1],2]}"#, r#"{"prompt":[96]}"#, r#"{"prompt":[-1]}"#, r#"{"prompt":[1.5]}"#, r#"{"prompt":[[]]}"#, r#"{"prompt":7}"#,
        r#"{"prompt":"a","n":17}"#, r#"{"prompt":"a","n":0}"#, r#"{"prompt":"a","n":1,"best_of":3}"#, r#"{"prompt":"a","suffix":"b"}"#, r#"{"prompt":"a","logit_bias":{"1":5}}"#, r#"{"prompt":"a","logprobs":21}"#,
    ] {
        let (st, j) = completion(bad);
        assert_eq!(st, 400, "{bad}: {j:?}");
    }
}

/// What evaluation harnesses ask: the prompt's own log-probabilities, with nothing written.
#[test]
fn completions_score_a_prompt() {
    let _ = app();
    let (st, j) = completion(r#"{"prompt":[40,41,42,43],"max_tokens":0,"echo":true,"logprobs":2}"#);
    assert_eq!(st, 200, "{j:?}");
    let c = &j.get("choices").and_then(Json::as_array).unwrap()[0];
    let lp = c.get("logprobs").unwrap();
    let list = |k: &str| lp.get(k).and_then(Json::as_array).unwrap().to_vec();
    let (tokens, own, top, offs) = (list("tokens"), list("token_logprobs"), list("top_logprobs"), list("text_offset"));
    assert_eq!((tokens.len(), own.len(), top.len(), offs.len()), (4, 4, 4, 4));
    assert!(own[0] == Json::Null && top[0] == Json::Null);
    let text = c.get("text").and_then(Json::as_str).unwrap();
    assert_eq!(tokens.iter().map(|t| t.as_str().unwrap()).collect::<String>(), text);
    assert_eq!(j.at(&["usage", "completion_tokens"]).and_then(Json::as_i64), Some(0));
    for i in 1..4 {
        let l = own[i].as_f64().unwrap();
        assert!(l < 0.0 && top[i].as_object().unwrap().len() >= 2);
        assert!((top[i].get(tokens[i].as_str().unwrap()).and_then(Json::as_f64).unwrap() - l).abs() < 1e-9, "the token itself is listed");
    }
    assert_eq!(offs.iter().map(|o| o.as_i64().unwrap()).collect::<Vec<_>>(), [0, 1, 2, 3]);
    // The greedy next token, scored as part of a longer prompt, has the same number.
    let (_, j) = completion(r#"{"prompt":[40,41,42,43],"max_tokens":1,"temperature":0,"echo":true,"logprobs":1}"#);
    let c = &j.get("choices").and_then(Json::as_array).unwrap()[0];
    let own2 = c.at(&["logprobs", "token_logprobs"]).and_then(Json::as_array).unwrap();
    assert!(own2.len() == 5 && (own2[3].as_f64().unwrap() - own[3].as_f64().unwrap()).abs() < 1e-6);
}

/// The streamed answer is the whole one in pieces, and so are its log-probabilities, also when a
/// long stop string holds text back.
#[test]
fn a_stream_loses_no_log_probability() {
    let _ = app();
    let body = |stream: bool, chat: bool| {
        let what = if chat { r#""messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2"# } else { r#""prompt":["hi","you"],"logprobs":2,"echo":true"# };
        format!(r#"{{{what},"max_tokens":9,"seed":5,"stop":["never written at all"],"stream":{stream}}}"#)
    };
    for (chat, path) in [(false, "/v1/completions"), (true, "/v1/chat/completions")] {
        let (st, _, b) = http("POST", path, &[AUTH], body(false, chat).as_bytes());
        assert_eq!(st, 200);
        let whole = Json::parse(&String::from_utf8_lossy(&b)).unwrap();
        let (_, _, b) = http("POST", path, &[AUTH], body(true, chat).as_bytes());
        let chunks: Vec<Json> = sse(&b).into_iter().filter_map(|(_, d)| Json::parse(&d).ok()).collect();
        for (i, c) in whole.get("choices").and_then(Json::as_array).unwrap().iter().enumerate() {
            let mine: Vec<&Json> = chunks.iter().filter_map(|c| c.get("choices").and_then(Json::as_array)?.first()).filter(|c| c.get("index").and_then(Json::as_i64) == Some(i as i64)).collect();
            let text: String = mine.iter().filter_map(|c| c.get("text").or_else(|| c.at(&["delta", "content"])).and_then(Json::as_str)).collect();
            assert_eq!(Some(text.as_str()), c.get("text").or_else(|| c.at(&["message", "content"])).and_then(Json::as_str));
            let key = if chat { "content" } else { "token_logprobs" };
            let lps: Vec<Json> = mine.iter().filter_map(|c| c.at(&["logprobs", key]).and_then(Json::as_array)).flatten().cloned().collect();
            assert!(lps.len() >= 9);
            assert_eq!(Json::Array(lps).to_compact(), c.at(&["logprobs", key]).unwrap().to_compact());
        }
    }
}

fn bearer(t: &str) -> String {
    format!("Bearer {t}")
}

/// Client tokens over HTTP and MCP: scopes, revoke, expiry, the audit log names the client.
#[test]
fn client_tokens_and_scopes() {
    let cs = &app().clients;
    let (reader, rtok) = cs.create("reader", vec![Scope::Read], None, None).expect("create");
    let (_, runtok) = cs.create("runner", vec![Scope::Run], None, None).expect("create");
    let ra = bearer(&rtok);
    let rh = [("Authorization", ra.as_str())];
    // Read-only client: reads work, changes and runs are 403 forbidden, the model routes too.
    assert_eq!(http("POST", "/v1/call/workspace.get", &rh, b"{}").0, 200);
    let (st, _, b) = http("POST", "/v1/call/workspace.set", &rh, br#"{"layer":1}"#);
    assert_eq!(st, 403, "{}", String::from_utf8_lossy(&b));
    assert!(String::from_utf8_lossy(&b).contains("forbidden"));
    assert_eq!(http("POST", "/v1/call/runner.generate", &rh, br#"{"prompt":"a","max_tokens":2,"chat":false}"#).0, 403);
    assert_eq!(http("POST", "/v1/completions", &rh, br#"{"prompt":"hi","max_tokens":2}"#).0, 403);
    assert_eq!(http("GET", "/v1/log", &rh, b"").0, 403, "the audit log needs admin");
    // Run client: the model routes and runners work; reading capabilities does not.
    let rn = bearer(&runtok);
    let nh = [("Authorization", rn.as_str())];
    assert_eq!(http("POST", "/v1/completions", &nh, br#"{"prompt":"hi","max_tokens":2}"#).0, 200);
    assert_eq!(http("GET", "/v1/capabilities", &nh, b"").0, 403);
    // MCP: a denial is a tool error, not a protocol error; the session belongs to its client.
    let mut h = vec![("Authorization", ra.as_str()), ("Accept", "application/json, text/event-stream"), ("Content-Type", "application/json")];
    let init = obj! { "jsonrpc" => "2.0", "id" => 1, "method" => "initialize", "params" => obj! { "protocolVersion" => "2025-11-25", "capabilities" => Json::object(), "clientInfo" => obj! { "name" => "scope-test", "version" => "1" } } };
    let (st, hs, _) = http("POST", "/mcp", &h, init.to_compact().as_bytes());
    assert_eq!(st, 200);
    let sid = hs.iter().find(|(k, _)| k == "mcp-session-id").map(|(_, v)| v.clone()).expect("session");
    h.push(("MCP-Session-Id", &sid));
    let call = obj! { "jsonrpc" => "2.0", "id" => 2, "method" => "tools/call", "params" => obj! { "name" => "workspace_set", "arguments" => obj! { "layer" => 2 } } };
    let (st, _, b) = http("POST", "/mcp", &h, call.to_compact().as_bytes());
    assert_eq!(st, 200);
    let j = Json::parse(&String::from_utf8_lossy(&b)).unwrap_or_default();
    assert_eq!(j.at(&["result", "isError"]).and_then(Json::as_bool), Some(true), "{j:?}");
    assert!(j.at(&["result", "content"]).map(|c| c.to_compact()).unwrap_or_default().contains("forbidden"));
    // Another client cannot use this session.
    let other = [("Authorization", rn.as_str()), ("Accept", "application/json, text/event-stream"), ("Content-Type", "application/json"), ("MCP-Session-Id", sid.as_str())];
    assert_eq!(http("POST", "/mcp", &other, call.to_compact().as_bytes()).0, 404);
    // The audit log names the client.
    let (_, _, b) = http("GET", "/v1/log", &[AUTH], b"");
    assert!(String::from_utf8_lossy(&b).contains(&format!("reader ({})", reader.id)), "{}", String::from_utf8_lossy(&b));
    // Refused calls are in the log with the reason (here: the missing scope).
    let log = String::from_utf8_lossy(&b).to_string();
    assert!(log.contains("workspace.set") && log.contains("forbidden: client") && log.contains("lacks the scope"), "{log}");
    // Revoked and expired tokens are refused.
    cs.revoke(&reader.id).expect("revoke");
    let (st, _, b) = http("POST", "/v1/call/workspace.get", &rh, b"{}");
    assert_eq!(st, 401);
    assert!(String::from_utf8_lossy(&b).contains("revoked"));
    let (_, ltok) = cs.create("limited", vec![Scope::Read], None, Some(2)).expect("create");
    let la = bearer(&ltok);
    let lh = [("Authorization", la.as_str())];
    assert_eq!(http("POST", "/v1/call/workspace.get", &lh, b"{}").0, 200);
    assert_eq!(http("POST", "/v1/call/workspace.get", &lh, b"{}").0, 200);
    assert_eq!(http("POST", "/v1/call/workspace.get", &lh, b"{}").0, 429, "per-token rate limit");
}

// ---------------------------------------------------------------------------------------------
// A minimal MCP client over both transports.

trait Transport {
    fn send(&mut self, msg: &Json) -> Vec<Json>;
}

struct Stdio {
    to_server: Sender<Vec<u8>>,
    from_server: Receiver<String>,
}

struct ChanReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}
impl Read for ChanReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let avail = self.fill_buf()?;
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}
impl BufRead for ChanReader {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(b) => {
                    self.buf = b;
                    self.pos = 0;
                }
                Err(_) => return Ok(&[]),
            }
        }
        Ok(&self.buf[self.pos..])
    }
    fn consume(&mut self, n: usize) {
        self.pos += n;
    }
}
struct ChanWriter(Sender<String>, Vec<u8>);
impl Write for ChanWriter {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.1.extend_from_slice(b);
        while let Some(i) = self.1.iter().position(|c| *c == b'\n') {
            let line: Vec<u8> = self.1.drain(..=i).collect();
            let _ = self.0.send(String::from_utf8_lossy(&line).trim().to_string());
        }
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Stdio {
    fn start() -> Stdio {
        let (tx, rx) = channel();
        let (otx, orx) = channel();
        let mcp = modeldive_studio::mcp::Mcp::new(app().handle.clone());
        std::thread::spawn(move || modeldive_studio::mcp::stdio::serve(mcp, ChanReader { rx, buf: Vec::new(), pos: 0 }, ChanWriter(otx, Vec::new())));
        Stdio { to_server: tx, from_server: orx }
    }
    /// Send without waiting (notifications, or a request whose replies are read later).
    fn post(&mut self, msg: &Json) {
        self.to_server.send(format!("{}\n", msg.to_compact()).into_bytes()).unwrap();
    }
    /// Messages until the response with `id` (or a timeout).
    fn until(&mut self, id: &Json, wait: Duration) -> Vec<Json> {
        let mut out = Vec::new();
        let end = Instant::now() + wait;
        while let Ok(line) = self.from_server.recv_timeout(end.saturating_duration_since(Instant::now())) {
            let j = Json::parse(&line).unwrap();
            let done = j.get("id") == Some(id);
            out.push(j);
            if done {
                break;
            }
        }
        out
    }
}
impl Transport for Stdio {
    fn send(&mut self, msg: &Json) -> Vec<Json> {
        self.post(msg);
        match msg.get("id") {
            Some(id) => self.until(&id.clone(), Duration::from_secs(60)),
            None => Vec::new(),
        }
    }
}

struct HttpMcp {
    session: Option<String>,
}
impl Transport for HttpMcp {
    fn send(&mut self, msg: &Json) -> Vec<Json> {
        let mut h = vec![AUTH, ("Accept", "application/json, text/event-stream"), ("Content-Type", "application/json"), ("MCP-Protocol-Version", "2025-11-25")];
        let sid = self.session.clone().unwrap_or_default();
        if self.session.is_some() {
            h.push(("MCP-Session-Id", &sid));
        }
        let (st, hs, body) = http("POST", "/mcp", &h, msg.to_compact().as_bytes());
        if let Some((_, v)) = hs.iter().find(|(k, _)| k == "mcp-session-id") {
            self.session = Some(v.clone());
        }
        if st == 202 {
            return Vec::new();
        }
        assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
        if hs.iter().any(|(k, v)| k == "content-type" && v.starts_with("text/event-stream")) {
            sse(&body).into_iter().filter_map(|(_, d)| Json::parse(&d).ok()).collect()
        } else {
            vec![Json::parse(&String::from_utf8_lossy(&body)).unwrap()]
        }
    }
}

fn rpc(id: i64, method: &str, params: Json) -> Json {
    obj! { "jsonrpc" => "2.0", "id" => id, "method" => method, "params" => params }
}

fn result_of(msgs: &[Json], id: i64) -> Json {
    msgs.iter().find(|m| m.get("id").and_then(Json::as_i64) == Some(id)).and_then(|m| m.get("result").cloned()).unwrap_or_else(|| panic!("no result for {id}: {msgs:?}"))
}

/// initialize → tools/list → a quick tool → a long tool with progress → resources/read.
fn session(t: &mut dyn Transport) {
    let init = t.send(&rpc(1, "initialize", obj! { "protocolVersion" => "2025-11-25", "capabilities" => Json::object(), "clientInfo" => obj! { "name" => "modeldive-test", "version" => "1" } }));
    let r = result_of(&init, 1);
    assert_eq!(r.get("protocolVersion").and_then(Json::as_str), Some("2025-11-25"));
    assert!(r.at(&["capabilities", "tools", "listChanged"]).is_some());
    t.send(&obj! { "jsonrpc" => "2.0", "method" => "notifications/initialized" });
    assert!(result_of(&t.send(&rpc(2, "ping", Json::object())), 2).as_object().is_some());
    let tools = result_of(&t.send(&rpc(3, "tools/list", Json::object())), 3);
    let tools = tools.get("tools").and_then(Json::as_array).unwrap().to_vec();
    let names: Vec<&str> = tools.iter().filter_map(|t| t.get("name").and_then(Json::as_str)).collect();
    for n in ["model_current", "view_logit_lens_run", "runner_generate", "snapshot_view", "app_sleep"] {
        assert!(names.contains(&n), "{n} missing from {names:?}");
    }
    assert!(!names.contains(&"runner_encode"), "encoder tools should not apply to a language model");
    for t in &tools {
        assert!(t.get("inputSchema").and_then(|s| s.get("type")).and_then(Json::as_str) == Some("object"));
        assert!(!t.get("description").and_then(Json::as_str).unwrap_or("").is_empty());
        assert!(t.at(&["annotations", "readOnlyHint"]).is_some());
    }
    let r = result_of(&t.send(&rpc(4, "tools/call", obj! { "name" => "model_current", "arguments" => Json::object() })), 4);
    assert_eq!(r.get("isError").and_then(Json::as_bool), Some(false));
    assert_eq!(r.at(&["structuredContent", "kind"]).and_then(Json::as_str), Some("text-generation"));
    let msgs = t.send(&rpc(5, "tools/call", obj! { "name" => "app_sleep", "arguments" => obj! { "ms" => 500 }, "_meta" => obj! { "progressToken" => "p5" } }));
    let progress: Vec<&Json> = msgs.iter().filter(|m| m.get("method").and_then(Json::as_str) == Some("notifications/progress")).collect();
    assert!(progress.len() >= 2, "{msgs:?}");
    let ps: Vec<f64> = progress.iter().filter_map(|p| p.at(&["params", "progress"]).and_then(Json::as_f64)).collect();
    assert!(ps.windows(2).all(|w| w[1] > w[0]), "progress must grow: {ps:?}");
    assert_eq!(result_of(&msgs, 5).at(&["structuredContent", "slept_ms"]).and_then(Json::as_i64), Some(500));
    let r = result_of(&t.send(&rpc(6, "tools/call", obj! { "name" => "snapshot_view", "arguments" => obj! { "view" => "Overview", "width" => 400, "height" => 300 } })), 6);
    assert!(r.get("content").and_then(Json::as_array).is_some_and(|c| c.iter().any(|x| x.get("type").and_then(Json::as_str) == Some("image"))));
    let r = result_of(&t.send(&rpc(7, "tools/call", obj! { "name" => "tensors_list", "arguments" => obj! { "limit" => "x" } })), 7);
    assert_eq!(r.get("isError").and_then(Json::as_bool), Some(true));
    let unknown = t.send(&rpc(8, "tools/call", obj! { "name" => "nope", "arguments" => Json::object() }));
    assert!(unknown.iter().any(|m| m.at(&["error", "code"]).and_then(Json::as_i64) == Some(-32602)));
    let res = result_of(&t.send(&rpc(9, "resources/list", Json::object())), 9);
    assert!(res.get("resources").and_then(Json::as_array).is_some_and(|r| r.len() > 5));
    let r = result_of(&t.send(&rpc(10, "resources/read", obj! { "uri" => "modeldive://model/overview" })), 10);
    assert!(r.at(&["contents"]).and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.get("text")).and_then(Json::as_str).unwrap_or("").contains("text-generation"));
    let r = result_of(&t.send(&rpc(11, "resources/read", obj! { "uri" => "modeldive://view/tensors/context" })), 11);
    assert!(r.at(&["contents"]).and_then(Json::as_array).is_some());
    let p = result_of(&t.send(&rpc(12, "prompts/list", Json::object())), 12);
    assert_eq!(p.get("prompts").and_then(Json::as_array).map(|p| p.len()), Some(4));
    let g = result_of(&t.send(&rpc(13, "prompts/get", obj! { "name" => "find_head_role", "arguments" => obj! { "layer" => "1", "head" => "0" } })), 13);
    assert!(g.get("messages").is_some());
    let bad = t.send(&rpc(14, "no/such", Json::object()));
    assert!(bad.iter().any(|m| m.at(&["error", "code"]).and_then(Json::as_i64) == Some(-32601)));
}

#[test]
fn mcp_over_stdio_with_cancel() {
    let mut t = Stdio::start();
    session(&mut t);
    // Cancel: start a long job, see progress, cancel it; no response follows, the task ends.
    t.post(&rpc(20, "tools/call", obj! { "name" => "app_sleep", "arguments" => obj! { "ms" => 30000 }, "_meta" => obj! { "progressToken" => 20 } }));
    let first = t.from_server.recv_timeout(Duration::from_secs(10)).expect("progress");
    assert!(first.contains("notifications/progress"), "{first}");
    t.post(&obj! { "jsonrpc" => "2.0", "method" => "notifications/cancelled", "params" => obj! { "requestId" => 20, "reason" => "test" } });
    let t0 = Instant::now();
    loop {
        let jobs = app().handle.tasks.list();
        if jobs.iter().any(|j| j.name == "app.sleep" && j.status == modeldive_studio::catalog::tasks::Status::Cancelled && j.origin.starts_with("mcp")) {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "the task was not cancelled");
        std::thread::sleep(Duration::from_millis(50));
    }
    let late = t.until(&Json::from(20), Duration::from_millis(800));
    assert!(!late.iter().any(|m| m.get("id").and_then(Json::as_i64) == Some(20)), "a cancelled request must not be answered: {late:?}");
    // Stdio framing: garbage gets a parse error, the session goes on.
    t.to_server.send(b"{not json\n".to_vec()).unwrap();
    let e = t.from_server.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(e.contains("-32700"), "{e}");
    assert!(result_of(&t.send(&rpc(21, "ping", Json::object())), 21).as_object().is_some());
}

#[test]
fn mcp_over_streamable_http() {
    let mut t = HttpMcp { session: None };
    session(&mut t);
    // Without the session id: 400; with an unknown one: 404; bad protocol header: 400.
    let h = [AUTH, ("Accept", "application/json, text/event-stream")];
    assert_eq!(http("POST", "/mcp", &h, rpc(1, "ping", Json::object()).to_compact().as_bytes()).0, 400);
    assert_eq!(http("POST", "/mcp", &[AUTH, ("MCP-Session-Id", "nope")], rpc(1, "ping", Json::object()).to_compact().as_bytes()).0, 404);
    let sid = t.session.clone().unwrap();
    assert_eq!(http("POST", "/mcp", &[AUTH, ("MCP-Session-Id", &sid), ("MCP-Protocol-Version", "1999-01-01")], rpc(1, "ping", Json::object()).to_compact().as_bytes()).0, 400);
    // Notifications are accepted with 202.
    assert_eq!(http("POST", "/mcp", &[AUTH, ("MCP-Session-Id", &sid)], br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).0, 202);
    // Ending the session.
    assert_eq!(http("DELETE", "/mcp", &[AUTH, ("MCP-Session-Id", &sid)], b"").0, 200);
    assert_eq!(http("POST", "/mcp", &[AUTH, ("MCP-Session-Id", &sid)], rpc(1, "ping", Json::object()).to_compact().as_bytes()).0, 404);
}

// ---------------------------------------------------------------------------------------------
// MCP revision 2026-07-28: stateless requests with `_meta`, over HTTP and stdio.

fn modern(id: i64, method: &str, mut params: Json) -> Json {
    params.insert("_meta", obj! { "io.modelcontextprotocol/protocolVersion" => "2026-07-28", "io.modelcontextprotocol/clientInfo" => obj! { "name" => "modern-test", "version" => "1" }, "io.modelcontextprotocol/clientCapabilities" => Json::object() });
    obj! { "jsonrpc" => "2.0", "id" => id, "method" => method, "params" => params }
}

fn modern_post(msg: &Json, extra: &[(&str, &str)]) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let method = msg.get("method").and_then(Json::as_str).unwrap_or("").to_string();
    let name = msg.at(&["params", "name"]).or_else(|| msg.at(&["params", "uri"])).and_then(Json::as_str).unwrap_or("").to_string();
    let mut h = vec![AUTH, ("Accept", "application/json, text/event-stream"), ("Content-Type", "application/json"), ("MCP-Protocol-Version", "2026-07-28"), ("Mcp-Method", method.as_str())];
    if !name.is_empty() {
        h.push(("Mcp-Name", name.as_str()));
    }
    for (k, v) in extra {
        h.retain(|(hk, _)| !hk.eq_ignore_ascii_case(k));
        h.push((k, v));
    }
    http("POST", "/mcp", &h, msg.to_compact().as_bytes())
}

fn body_json(b: &[u8]) -> Json {
    let text = String::from_utf8_lossy(b);
    if text.trim_start().starts_with('{') {
        return Json::parse(&text).unwrap_or_default();
    }
    // SSE: the last message.
    sse(b).last().and_then(|(_, d)| Json::parse(d).ok()).unwrap_or_default()
}

#[test]
fn mcp_2026_over_http() {
    let (st, hs, b) = modern_post(&modern(1, "server/discover", Json::object()), &[]);
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&b));
    assert!(!hs.iter().any(|(k, _)| k == "mcp-session-id"), "no sessions in 2026-07-28");
    let j = body_json(&b);
    assert_eq!(j.at(&["result", "resultType"]).and_then(Json::as_str), Some("complete"));
    assert!(j.at(&["result", "supportedVersions"]).map(|v| v.to_compact()).unwrap_or_default().contains("2026-07-28"));
    assert!(j.at(&["result", "_meta", "io.modelcontextprotocol/serverInfo", "name"]).is_some());
    let (_, _, b) = modern_post(&modern(2, "tools/list", Json::object()), &[]);
    let j = body_json(&b);
    assert!(j.at(&["result", "ttlMs"]).is_some() && j.at(&["result", "cacheScope"]).is_some());
    assert!(j.at(&["result", "tools"]).and_then(Json::as_array).is_some_and(|t| t.len() > 10));
    // Header checks.
    let call = modern(3, "tools/call", obj! { "name" => "workspace_get", "arguments" => Json::object() });
    let (st, _, b) = modern_post(&call, &[("Mcp-Name", "model_open")]);
    assert_eq!(st, 400);
    assert_eq!(body_json(&b).at(&["error", "code"]).and_then(Json::as_i64), Some(-32020));
    let (st, _, b) = modern_post(&call, &[("Mcp-Name", "=?base64?d29ya3NwYWNlX2dldA==?=")]);
    assert_eq!(st, 200, "base64 sentinel names: {}", String::from_utf8_lossy(&b));
    assert_eq!(body_json(&b).at(&["result", "isError"]).and_then(Json::as_bool), Some(false));
    // An unsupported version names the supported ones.
    let mut old = modern(4, "tools/list", Json::object());
    if let Some(Json::Object(_)) = old.get("params") {
        let mut p = old.get("params").cloned().unwrap_or_default();
        let mut m = p.get("_meta").cloned().unwrap_or_default();
        m.insert("io.modelcontextprotocol/protocolVersion", "1900-01-01");
        p.insert("_meta", m);
        old.insert("params", p);
    }
    let (st, _, b) = modern_post(&old, &[("MCP-Protocol-Version", "1900-01-01")]);
    assert_eq!(st, 400);
    let j = body_json(&b);
    assert_eq!(j.at(&["error", "code"]).and_then(Json::as_i64), Some(-32022));
    assert!(j.at(&["error", "data", "supported"]).is_some());
    // Unknown method: 404 with -32601; legacy-only methods are gone.
    let (st, _, _) = modern_post(&modern(5, "ping", Json::object()), &[]);
    assert_eq!(st, 404);
    // A long tool streams progress, then the result.
    let mut p = obj! { "name" => "app_sleep", "arguments" => obj! { "ms" => 300 } };
    p.insert("_meta", obj! { "progressToken" => "s1" });
    let mut msg = modern(6, "tools/call", Json::object());
    let mut params = msg.get("params").cloned().unwrap_or_default();
    params.insert("name", "app_sleep");
    params.insert("arguments", obj! { "ms" => 300 });
    let mut meta = params.get("_meta").cloned().unwrap_or_default();
    meta.insert("progressToken", "s1");
    params.insert("_meta", meta);
    msg.insert("params", params);
    let _ = p;
    let (st, hs, b) = modern_post(&msg, &[]);
    assert_eq!(st, 200);
    assert!(hs.iter().any(|(k, v)| k == "content-type" && v.starts_with("text/event-stream")));
    let evs = sse(&b);
    assert!(evs.iter().any(|(_, d)| d.contains("notifications/progress")), "{evs:?}");
    assert!(!evs.iter().any(|(_, d)| d.contains("\"id\":") && d.contains("event-id")));
    let last = body_json(&b);
    assert_eq!(last.at(&["result", "resultType"]).and_then(Json::as_str), Some("complete"));
    assert_eq!(last.at(&["result", "isError"]).and_then(Json::as_bool), Some(false));
}

#[test]
fn mcp_2026_subscription_over_http() {
    // Open a listen stream with a short read timeout: the acknowledgement comes first, then a
    // tools list change when the open model changes.
    let mut s = TcpStream::connect(("127.0.0.1", app().port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(20))).ok();
    let msg = modern(9, "subscriptions/listen", obj! { "notifications" => obj! { "toolsListChanged" => true, "promptsListChanged" => true, "resourceSubscriptions" => Json::Array(vec![Json::from("modeldive://workspace")]) } });
    let body = msg.to_compact();
    let req = format!("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: {}\r\nAccept: application/json, text/event-stream\r\nContent-Type: application/json\r\nMCP-Protocol-Version: 2026-07-28\r\nMcp-Method: subscriptions/listen\r\nContent-Length: {}\r\n\r\n{body}", AUTH.1, body.len());
    s.write_all(req.as_bytes()).expect("send");
    let mut r = std::io::BufReader::new(s);
    let mut seen = String::new();
    let start = Instant::now();
    let mut nudged = false;
    while start.elapsed() < Duration::from_secs(20) {
        let mut line = String::new();
        if r.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        seen.push_str(&line);
        if seen.contains("subscriptions/acknowledged") && !nudged {
            assert!(!seen.contains("promptsListChanged"), "prompts never change here: not acknowledged");
            nudged = true;
            // Change the Workspace: the subscribed resource is updated.
            assert_eq!(call("workspace.set", r#"{"layer":1}"#).0, 200);
        }
        if seen.contains("notifications/resources/updated") {
            break;
        }
    }
    assert!(seen.contains("\"io.modelcontextprotocol/subscriptionId\":9"), "{seen}");
    assert!(seen.contains("notifications/resources/updated"), "{seen}");
}

#[test]
fn mcp_2026_over_stdio() {
    let mut t = Stdio::start();
    let r = t.send(&modern(1, "server/discover", Json::object()));
    let d = result_of(&r, 1);
    assert_eq!(d.get("resultType").and_then(Json::as_str), Some("complete"));
    let r = t.send(&modern(2, "tools/call", obj! { "name" => "workspace_get", "arguments" => Json::object() }));
    assert_eq!(result_of(&r, 2).get("isError").and_then(Json::as_bool), Some(false));
    // A legacy request on the same server still works (dual-era).
    let r = t.send(&rpc(3, "initialize", obj! { "protocolVersion" => "2025-11-25", "capabilities" => Json::object(), "clientInfo" => obj! { "name" => "legacy", "version" => "1" } }));
    assert_eq!(result_of(&r, 3).get("protocolVersion").and_then(Json::as_str), Some("2025-11-25"));
}
