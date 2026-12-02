//! Bioinformatics view actions through the capability catalog: the typed arguments are checked by
//! the catalog guard (bad types and out-of-range values refused before the view sees them), and the
//! same actions round-trip over the HTTP API and MCP (stdio), each followed by a read of the state.

use std::io::{BufRead, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};
use modeldive_studio::catalog::clients::Clients;
use modeldive_studio::catalog::headless;
use modeldive_studio::catalog::owner::Handle;
use modeldive_studio::server::{Access, Server};

const TOKEN: &str = "md_test_token_bio0123456789abcdef012345678";

struct App {
    handle: Handle,
    port: u16,
    _server: Server,
}

fn app() -> &'static App {
    static APP: OnceLock<App> = OnceLock::new();
    APP.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("modeldive-bio-api-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
        let h = headless::spawn(None, true).expect("owner");
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        h.handle.call_wait("model.open", obj! { "path" => model }, "test", Duration::from_secs(60), &mut |_, _| true).expect("open");
        let clients = std::sync::Arc::new(Clients::memory(TOKEN));
        let access = Access { clients, confirm: None, open_model_routes: false, ceiling: None };
        let server = Server::start_with(h.handle.clone(), access, 0, h.engine.clone()).expect("server");
        App { handle: h.handle, port: server.port, _server: server }
    })
}

fn call(name: &str, args: &str) -> (u16, Json) {
    let mut s = TcpStream::connect(("127.0.0.1", app().port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(60))).ok();
    let req = format!("POST /v1/call/{name} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: {}\r\n\r\n{args}", args.len());
    s.write_all(req.as_bytes()).unwrap();
    let mut all = Vec::new();
    let _ = s.read_to_end(&mut all);
    let end = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(all.len());
    let head = String::from_utf8_lossy(&all[..end]).to_string();
    let st = head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    (st, Json::parse(&String::from_utf8_lossy(all.get(end + 4..).unwrap_or(&[]))).unwrap_or_default())
}

/// The view state inside an action result (the `data` field, or a JSON string in `message`).
fn state(j: &Json) -> Json {
    if let Some(d) = j.get("data") {
        if d.as_object().is_some() {
            return d.clone();
        }
        if let Some(s) = d.as_str() {
            return Json::parse(s).unwrap_or_default();
        }
    }
    for k in ["message", "result", "text"] {
        if let Some(s) = j.get(k).and_then(Json::as_str) {
            if let Ok(x) = Json::parse(s) {
                return x;
            }
        }
    }
    j.clone()
}

#[test]
fn bio_actions_over_http_with_guard() {
    let _ = app();
    // Guard: wrong types and out-of-range values are refused with a 4xx before the view runs.
    let (st, j) = call("view.bioinformatics.structure", r#"{"zoom":"big"}"#);
    assert!((400..500).contains(&st), "{st} {}", j.to_compact());
    let (st, _) = call("view.bioinformatics.structure", r#"{"zoom":50}"#);
    assert!((400..500).contains(&st));
    let (st, _) = call("view.bioinformatics.replay", "{}");
    assert!((400..500).contains(&st), "missing required step must be refused");
    let (st, _) = call("view.bioinformatics.algorithm", r#"{"id":"bio.nope"}"#);
    assert!((400..500).contains(&st), "unknown choice must be refused");
    // Round trips.
    let (st, j) = call("view.bioinformatics.structure", r#"{"yaw":1.2,"tilt":0.4,"zoom":2.0,"pick":3}"#);
    assert_eq!(st, 200, "{}", j.to_compact());
    let (_, r) = call("view.bioinformatics.read", "{}");
    let s = state(&r);
    assert_eq!(s.at(&["view", "pick"]).and_then(Json::as_i64), Some(3), "{}", r.to_compact());
    assert!((s.at(&["view", "zoom"]).and_then(Json::as_f64).unwrap() - 2.0).abs() < 1e-6);
    let (st, j) = call("view.bioinformatics.algorithm", r#"{"id":"bio.ml_phylogeny"}"#);
    assert_eq!(st, 200, "{}", j.to_compact());
    let (st, _) = call("view.bioinformatics.replay", r#"{"step":1}"#);
    assert_eq!(st, 200);
    let (_, r) = call("view.bioinformatics.read", "{}");
    let s = state(&r);
    assert_eq!(s.get("replay_step").and_then(Json::as_i64), Some(1), "{}", r.to_compact());
    assert_eq!(s.at(&["algorithm", "id"]).and_then(Json::as_str), Some("bio.ml_phylogeny"));
    let (st, _) = call("view.bioinformatics.align", r#"{"a":"GATTACA","b":"GCATGCU"}"#);
    assert_eq!(st, 200);
    let (st, _) = call("view.bioinformatics.brush", r#"{"from":2,"to":4}"#);
    assert_eq!(st, 200);
    let (_, r) = call("view.bioinformatics.read", "{}");
    assert_eq!(state(&r).get("brush").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).collect::<Vec<_>>()), Some(vec![2, 4]), "{}", r.to_compact());
}

// ---- MCP over stdio (in-process pipes)

struct ChanReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}
impl Read for ChanReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let b = self.fill_buf()?;
        let n = b.len().min(out.len());
        out[..n].copy_from_slice(&b[..n]);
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

fn rpc(tx: &Sender<Vec<u8>>, rx: &Receiver<String>, id: i64, method: &str, params: Json) -> Json {
    tx.send(format!("{}\n", obj! { "jsonrpc" => "2.0", "id" => id, "method" => method, "params" => params }.to_compact()).into_bytes()).unwrap();
    let end = Instant::now() + Duration::from_secs(60);
    while let Ok(line) = rx.recv_timeout(end.saturating_duration_since(Instant::now())) {
        let j = Json::parse(&line).unwrap();
        if j.get("id").and_then(Json::as_i64) == Some(id) {
            return j;
        }
    }
    panic!("no reply to {method}");
}

#[test]
fn bio_actions_over_mcp() {
    let (tx, rx) = channel();
    let (otx, orx) = channel();
    let mcp = modeldive_studio::mcp::Mcp::new(app().handle.clone());
    std::thread::spawn(move || modeldive_studio::mcp::stdio::serve(mcp, ChanReader { rx, buf: Vec::new(), pos: 0 }, ChanWriter(otx, Vec::new())));
    rpc(&tx, &orx, 1, "initialize", obj! { "protocolVersion" => "2025-11-25", "capabilities" => Json::object(), "clientInfo" => obj! { "name" => "bio-test", "version" => "1" } });
    tx.send(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n".to_vec()).unwrap();
    let tools = rpc(&tx, &orx, 2, "tools/list", Json::object());
    let names: Vec<String> = tools.at(&["result", "tools"]).and_then(Json::as_array).unwrap().iter().filter_map(|t| t.get("name").and_then(Json::as_str).map(String::from)).collect();
    for n in ["view_bioinformatics_structure", "view_bioinformatics_brush", "view_bioinformatics_replay", "view_bioinformatics_algorithm", "view_bioinformatics_alphafold", "view_bioinformatics_uniprot", "view_bioinformatics_pdb", "view_live_cell"] {
        assert!(names.iter().any(|x| x == n), "{n} missing");
    }
    let r = rpc(&tx, &orx, 3, "tools/call", obj! { "name" => "view_bioinformatics_algorithm", "arguments" => obj! { "id" => "bio.plddt_confidence" } });
    assert_eq!(r.at(&["result", "isError"]).and_then(Json::as_bool), Some(false), "{}", r.to_compact());
    let r = rpc(&tx, &orx, 4, "tools/call", obj! { "name" => "view_bioinformatics_algorithm", "arguments" => obj! { "id" => "bio.blast" } });
    assert_eq!(r.at(&["result", "isError"]).and_then(Json::as_bool), Some(false), "{}", r.to_compact());
    let r = rpc(&tx, &orx, 5, "tools/call", obj! { "name" => "view_bioinformatics_structure", "arguments" => obj! { "zoom" => "x" } });
    assert_eq!(r.at(&["result", "isError"]).and_then(Json::as_bool), Some(true), "guard must refuse: {}", r.to_compact());
    let r = rpc(&tx, &orx, 6, "tools/call", obj! { "name" => "view_bioinformatics_read", "arguments" => Json::object() });
    assert!(r.to_compact().contains("bio.blast"), "{}", r.to_compact());
    let r = rpc(&tx, &orx, 7, "tools/call", obj! { "name" => "view_live_cell", "arguments" => obj! { "context" => "clinical_tme", "kind" => "clinical", "perturbation" => "Anti-PD-1 therapy", "run" => false } });
    assert_eq!(r.at(&["result", "isError"]).and_then(Json::as_bool), Some(false), "{}", r.to_compact());
    assert!(r.to_compact().contains("clinical_tme"), "{}", r.to_compact());
}
