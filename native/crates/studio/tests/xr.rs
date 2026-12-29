//! Headset mode end to end, with no browser: a headless app with the tiny model and headset
//! mode on (this computer only), and our own WebSocket client playing the headset. Pairs with
//! the 6-digit code, receives the whole scene, then checks sync both ways (the app's selection
//! reaches the headset as state and a scene delta; the headset's selection reaches the app's
//! Workspace through the catalog), resume after a reconnect, origin and token checks, and that
//! removing the device in the app disconnects it.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};
use modeldive_studio::catalog::headless;
use modeldive_studio::catalog::owner::Handle;
use modeldive_studio::xr::scene::Scene;
use modeldive_studio::xr::ws::{self, Frame};

fn call(h: &Handle, name: &str, args: Json) -> Json {
    h.call_wait(name, args, "test", Duration::from_secs(60), &mut |_, _| true).unwrap_or_else(|e| panic!("{name}: {}", e.message)).json
}

fn http(port: u16, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(30))).ok();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(body);
    s.write_all(req.as_bytes()).unwrap();
    let mut all = Vec::new();
    let _ = s.read_to_end(&mut all);
    let text = String::from_utf8_lossy(&all).to_string();
    let status = text.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let body = text.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default();
    (status, body)
}

struct Client {
    s: TcpStream,
}

impl Client {
    fn open(port: u16) -> Client {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        s.set_read_timeout(Some(Duration::from_secs(30))).ok();
        let req = format!("GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: http://127.0.0.1:{port}\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut head = Vec::new();
        let mut b = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            s.read_exact(&mut b).expect("handshake");
            head.push(b[0]);
        }
        let head = String::from_utf8_lossy(&head).to_string();
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        assert!(head.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="), "{head}");
        Client { s }
    }
    fn send(&mut self, j: Json) {
        ws::write_masked(&mut self.s, &Frame::Text(j.to_compact()), Some([7, 1, 9, 3])).unwrap();
    }
    fn next(&mut self) -> Option<Json> {
        loop {
            match ws::read(&mut self.s, false) {
                Ok(Frame::Text(t)) => {
                    let j = Json::parse(&t).unwrap();
                    // Answer the server's pings like the page does.
                    if j.get("t").and_then(Json::as_str) == Some("ping") {
                        let ts = j.get("ts").cloned().unwrap_or_default();
                        self.send(obj! { "t" => "pong", "ts" => ts });
                        continue;
                    }
                    return Some(j);
                }
                Ok(Frame::Close) | Err(_) => return None,
                Ok(_) => {}
            }
        }
    }
    /// The next message of kind `t` that satisfies `ok`, within `secs`.
    fn wait(&mut self, t: &str, secs: u64, ok: impl Fn(&Json) -> bool) -> Json {
        let end = Instant::now() + Duration::from_secs(secs);
        while Instant::now() < end {
            let Some(m) = self.next() else { panic!("closed while waiting for {t}") };
            if m.get("t").and_then(Json::as_str) == Some(t) && ok(&m) {
                return m;
            }
        }
        panic!("no {t} within {secs} s");
    }
}

fn kind(m: &Json) -> &str {
    m.get("t").and_then(Json::as_str).unwrap_or("")
}

/// Keep the scene up to date from the stream until `ok` holds (or `secs` pass).
fn scene_until(c: &mut Client, scene: &mut Scene, state: &mut Json, secs: u64, what: &str, ok: impl Fn(&Scene, &Json) -> bool) {
    // Messages read while waiting for a result were not applied: start from the whole current state.
    c.send(obj! { "t" => "resync" });
    let end = Instant::now() + Duration::from_secs(secs);
    while !ok(scene, state) {
        assert!(Instant::now() < end, "{what}: not seen within {secs} s ({} nodes, family {:?}, title {:?}, view {:?}, ids {:?})", scene.nodes.len(), scene.family, scene.title, state.get("view"), scene.nodes.iter().take(40).map(|n| n.id.as_str()).collect::<Vec<_>>());
        let Some(m) = c.next() else { panic!("closed while waiting for {what}") };
        if std::env::var_os("XR_TRACE").is_some() {
            eprintln!("{what}: {} seq {:?} {} bytes", kind(&m), m.get("seq").and_then(Json::as_i64), m.to_compact().len());
        }
        match kind(&m) {
            "full" => {
                *scene = Scene::from_json(m.get("scene").unwrap());
                *state = m.get("state").cloned().unwrap_or_default();
            }
            "delta" => scene.apply(m.get("d").unwrap()),
            "scene" => *scene = Scene::from_json(m.get("scene").unwrap()),
            "state" => *state = m.get("state").cloned().unwrap_or_default(),
            _ => {}
        }
    }
}

#[test]
fn headset_sync_both_ways() {
    headset_sync(false);
}

/// The same round trip with real models on this computer too: a 1.5B transformer (every layer and
/// head), then a diffusion, vision, audio, graph and convolutional model.
#[test]
#[ignore = "needs local models under research/ and native/.work/"]
fn headset_sync_with_local_models() {
    headset_sync(true);
}

fn headset_sync(local_models: bool) {
    let dir = std::env::temp_dir().join(format!("modeldive-xr-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    std::env::set_var("MODELDIVE_XR", "1");
    std::env::set_var("MODELDIVE_XR_LAN", "0");
    std::env::set_var("MODELDIVE_XR_LOCAL_PORT", "0");
    std::env::set_var("MODELDIVE_ADB", "0");
    let h = headless::spawn(None, false).expect("owner");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    call(&h.handle, "model.open", obj! { "path" => model });

    // The running headset mode, from the Headset view's data.
    let end = Instant::now() + Duration::from_secs(20);
    let running = loop {
        let r = call(&h.handle, "view.headset.status", Json::object());
        if let Some(run) = r.at(&["data", "running"]) {
            break run.clone();
        }
        assert!(Instant::now() < end, "headset mode did not start: {}", r.to_pretty());
        std::thread::sleep(Duration::from_millis(200));
    };
    let port = running.get("local_port").and_then(Json::as_i64).unwrap() as u16;
    let code = running.get("pair_code").and_then(Json::as_str).unwrap().to_string();

    // The page, its script and the protocol are served; another site's page is refused.
    let (st, page) = http(port, "GET", "/", &[], "");
    assert_eq!(st, 200);
    assert!(page.contains("/xr.js"));
    let (st, js) = http(port, "GET", "/xr.js", &[], "");
    assert_eq!(st, 200);
    // Round three: grab offsets and per-part scale live on the GPU (a texture read by every
    // instanced program), hover/selection only redraw labels, comfort vignette in VR.
    for needle in ["uOffTex", "uploadOffsets", "offs.dirty = true", "S.labelsDirty = true", "drawComfort", "rebuilds_during_drag", "paintKeyboard", "PRESETS", "head_scale", "part: 'patch'", "part: 'direction'", "cycleColour"] {
        assert!(js.contains(needle), "xr.js lacks {needle}");
    }
    let hold = js.split("function holdPart").nth(1).and_then(|t| t.split("function ").next()).unwrap_or("");
    assert!(!hold.contains("S.dirty = true"), "dragging a part must not rebuild the scene");
    let (st, strings) = http(port, "GET", "/strings.json", &[], "");
    assert_eq!(st, 200);
    assert!(strings.contains("Comfort vignette"));
    assert_eq!(http(port, "GET", "/", &[("Origin", "https://evil.example")], "").0, 403);
    let (_, proto) = http(port, "GET", "/protocol", &[], "");
    assert!(proto.contains("\"delta\""));

    // Pairing: a wrong code is refused and triggers attempt-#1 backoff (429 on immediate retry);
    // after the 1 s backoff window, the shown code still works (no LAN DoS code reset).
    assert_eq!(http(port, "POST", "/pair", &[("Content-Type", "application/json")], r#"{"code":"abcd","name":"Test"}"#).0, 403);
    assert_eq!(http(port, "POST", "/pair", &[("Content-Type", "application/json")], &obj! { "code" => code.as_str(), "name" => "Test headset" }.to_compact()).0, 429);
    std::thread::sleep(Duration::from_millis(1100));
    let (st, body) = http(port, "POST", "/pair", &[("Content-Type", "application/json")], &obj! { "code" => code.as_str(), "name" => "Test headset" }.to_compact());
    assert_eq!(st, 200, "{body}");
    let paired = Json::parse(&body).unwrap();
    let token = paired.get("token").and_then(Json::as_str).unwrap().to_string();
    let device = paired.get("id").and_then(Json::as_str).unwrap().to_string();

    // An unknown token is told to pair again.
    let mut bad = Client::open(port);
    bad.send(obj! { "t" => "hello", "token" => "mdc_nope" });
    let m = bad.next().expect("bye");
    assert_eq!(kind(&m), "bye");
    assert_eq!(m.get("reason").and_then(Json::as_str), Some("unpaired"));

    // Join: welcome, then everything.
    let mut c = Client::open(port);
    c.send(obj! { "t" => "hello", "token" => token.as_str(), "mode" => "2d", "agent" => "test client" });
    let w = c.wait("welcome", 20, |_| true);
    assert_eq!(w.get("link").and_then(Json::as_str), Some("loopback"));
    let full = c.wait("full", 20, |_| true);
    let mut seq = full.get("seq").and_then(Json::as_i64).unwrap();
    // Keep our own copy of the scene from the full state and the deltas, as the page does, until
    // it shows the open model.
    let mut scene = Scene::from_json(full.get("scene").unwrap());
    let mut model = full.at(&["state", "model"]).cloned().unwrap_or_default();
    let end = Instant::now() + Duration::from_secs(45);
    while scene.nodes.len() < 3 || model.is_null() {
        assert!(Instant::now() < end, "the scene never showed the model: {} nodes", scene.nodes.len());
        let m = c.next().expect("message");
        if let Some(s) = m.get("seq").and_then(Json::as_i64) {
            assert_eq!(s, seq + 1, "ordered stream");
            seq = s;
        }
        match kind(&m) {
            "delta" => scene.apply(m.get("d").unwrap()),
            "scene" => scene = Scene::from_json(m.get("scene").unwrap()),
            "state" => model = m.at(&["state", "model"]).cloned().unwrap_or_default(),
            _ => {}
        }
    }
    assert!(scene.nodes.iter().any(|n| n.kind == "layer"), "a layer tower for the tiny model");

    // App → headset: the Workspace selection arrives as state, and the scene follows (the layer
    // tower lights the chosen layer).
    call(&h.handle, "workspace.set", obj! { "layer" => 1 });
    let end = Instant::now() + Duration::from_secs(10);
    let (mut got_state, mut got_scene) = (false, false);
    while !(got_state && got_scene) {
        assert!(Instant::now() < end, "no state/scene after workspace.set (state {got_state}, scene {got_scene})");
        let m = c.next().expect("message");
        if let Some(s) = m.get("seq").and_then(Json::as_i64) {
            assert_eq!(s, seq + 1, "ordered stream: {}", m.to_compact());
            seq = s;
        }
        match kind(&m) {
            "state" if m.at(&["state", "layer"]).and_then(Json::as_i64) == Some(1) => got_state = true,
            "delta" | "scene" if m.to_compact().contains("\"L1\"") => got_scene = true,
            _ => {}
        }
    }

    // Headset → app: a selection goes through the catalog to the Workspace, and comes back.
    // The hub broadcast (`state`) and the RPC `result` can arrive in either order.
    c.send(obj! { "t" => "select", "id" => "s1", "layer" => 0, "head" => 1 });
    let end = Instant::now() + Duration::from_secs(20);
    let (mut got_result, mut got_state) = (false, false);
    while !(got_result && got_state) {
        assert!(Instant::now() < end, "no result/state after select (result {got_result}, state {got_state})");
        let m = c.next().expect("message");
        match kind(&m) {
            "result" if m.get("id").and_then(Json::as_str) == Some("s1") => {
                assert_eq!(m.get("ok").and_then(Json::as_bool), Some(true), "{}", m.to_compact());
                got_result = true;
            }
            "state" if m.at(&["state", "layer"]).and_then(Json::as_i64) == Some(0) && m.at(&["state", "head"]).and_then(Json::as_i64) == Some(1) => {
                got_state = true;
            }
            _ => {}
        }
    }
    let ws_now = call(&h.handle, "workspace.get", Json::object());
    assert_eq!(ws_now.get("layer").and_then(Json::as_i64), Some(0), "{}", ws_now.to_compact());
    assert_eq!(ws_now.get("head").and_then(Json::as_i64), Some(1));

    // The viewer shows up in the app with its round trip.
    c.send(obj! { "t" => "stats", "fps" => 72.0, "mode" => "2d", "inputs" => "mouse", "head" => vec![0.1, 0.2, 0.3] });
    let end = Instant::now() + Duration::from_secs(10);
    loop {
        let r = call(&h.handle, "view.headset.status", Json::object());
        let v = r.at(&["data", "running", "viewers"]).and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        if v.iter().any(|p| p.get("fps").and_then(Json::as_f64) == Some(72.0) && p.get("rtt_ms").is_some()) {
            break;
        }
        assert!(Instant::now() < end, "viewer not listed with fps and rtt: {}", r.to_compact());
        let _ = c.next();
    }

    // Resume: a second connection that has seen `seq - 1` gets only what it missed.
    call(&h.handle, "workspace.set", obj! { "layer" => 2 });
    let mut c2 = Client::open(port);
    c2.send(obj! { "t" => "hello", "token" => token.as_str(), "have" => seq });
    let run = c2.wait("welcome", 10, |_| true).get("epoch").and_then(Json::as_str).unwrap_or("").to_string();
    // A number from another run of the app says nothing: the whole scene comes.
    let first = c2.next().expect("the scene");
    assert_eq!(kind(&first), "full", "{}", first.to_compact());
    drop(c2);
    let mut c2 = Client::open(port);
    c2.send(obj! { "t" => "hello", "token" => token.as_str(), "have" => seq, "epoch" => run.as_str() });
    c2.wait("welcome", 10, |_| true);
    let first = c2.next().expect("replay");
    assert_ne!(kind(&first), "full", "resumed, not restarted: {}", first.to_compact());
    assert!(first.get("seq").and_then(Json::as_i64).unwrap_or(0) > seq);
    drop(c2);
    // A headset never names a file of this computer.
    c.send(obj! { "t" => "call", "id" => "file", "name" => "view.models.add", "args" => obj! { "path" => "/etc/hosts" } });
    let r = c.wait("result", 20, |m| m.get("id").and_then(Json::as_str) == Some("file"));
    assert_eq!(r.at(&["error", "code"]).and_then(Json::as_str), Some("forbidden"), "{}", r.to_compact());

    // Round two: the headset opens Live and runs a prompt through the catalog (the view's own
    // action, listed in the state), and the scene that comes back carries the run's real data:
    // every layer and head, values on the nodes, top-k logits, attention heatmap, KV cache.
    let mut state = Json::object();
    c.send(obj! { "t" => "open", "id" => "o1", "view" => "Live" });
    let r = c.wait("result", 20, |m| m.get("id").and_then(Json::as_str) == Some("o1"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{}", r.to_compact());
    // State is only sent when it changes: ask for everything once.
    c.send(obj! { "t" => "resync" });
    scene_until(&mut c, &mut scene, &mut state, 30, "Live's actions in the state", |_, st| st.get("actions").and_then(Json::as_array).is_some_and(|a| a.iter().any(|x| x.get("name").and_then(Json::as_str) == Some("view.live.run"))));
    // A paired headset holds read + modify + run (user decision 2026-11-25), and running or
    // intervening is pre-approved for it: the run starts from the headset with nothing granted
    // app-side. The scopes are still re-read on every call: with "run" taken away in the app the
    // same call is refused, and works again when it is given back.
    let dev = call(&h.handle, "tokens.list", Json::object()).to_compact();
    assert!(dev.contains("\"run\""), "paired with run: {dev}");
    call(&h.handle, "tokens.scopes", obj! { "id" => device.as_str(), "scopes" => vec!["read", "modify"] });
    c.send(obj! { "t" => "call", "id" => "run0", "name" => "view.live.run", "args" => obj! { "prompt" => "The cat sat on the" } });
    let r = c.wait("result", 20, |m| m.get("id").and_then(Json::as_str) == Some("run0"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(false), "run scope removed: {}", r.to_compact());
    assert!(r.to_compact().contains("run"), "{}", r.to_compact());
    call(&h.handle, "tokens.scopes", obj! { "id" => device.as_str(), "scopes" => vec!["read", "modify", "run"] });
    c.send(obj! { "t" => "call", "id" => "run1", "name" => "view.live.run", "args" => obj! { "prompt" => "The cat sat on the" } });
    let r = c.wait("result", 60, |m| m.get("id").and_then(Json::as_str) == Some("run1"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "headset-started run: {}", r.to_compact());
    // The tiny model is a Mamba: the recurrent scene, with each layer's real state lane.
    scene_until(&mut c, &mut scene, &mut state, 180, "a recurrent scene with real state", |s, _| s.family == "recurrent" && s.nodes.iter().any(|n| n.id.starts_with('M') && n.kind == "panel" && n.values.iter().any(|v| *v != 0.0)) && s.nodes.iter().any(|n| n.id == "P.logits" && !n.values.is_empty()));
    let cfg = Json::parse(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm/config.json")).unwrap()).unwrap();
    let want_layers = cfg.get("num_hidden_layers").and_then(Json::as_i64).unwrap() as usize;
    assert_eq!(scene.nodes.iter().filter(|n| n.kind == "layer").count(), want_layers, "every layer");
    assert_eq!(scene.nodes.iter().filter(|n| n.kind == "panel" && n.id.starts_with('M')).count(), want_layers, "every layer's state");
    let logits = scene.nodes.iter().find(|n| n.id == "P.logits").unwrap();
    assert!(logits.values.iter().all(|p| (0.0..=1.0).contains(p)) && logits.values.windows(2).all(|w| w[0] >= w[1]), "top-k probabilities, sorted: {:?}", logits.values);
    assert!(scene.timeline.is_some_and(|(n, _)| n > 5), "timeline: {:?}", scene.timeline);
    // A per-part control from the headset: an intervention re-runs the model (catalog, scopes).
    c.send(obj! { "t" => "call", "id" => "iv1", "name" => "view.live.intervene", "args" => obj! { "layer" => 0, "part" => "mlp" } });
    let r = c.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("iv1"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "intervene: {}", r.to_compact());
    assert!(r.to_compact().contains("running again"), "{}", r.to_compact());
    c.send(obj! { "t" => "call", "id" => "iv2", "name" => "view.live.intervene", "args" => obj! { "clear" => true } });
    c.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("iv2"));
    scene_until(&mut c, &mut scene, &mut state, 180, "the re-run's scene", |s, _| s.nodes.iter().any(|n| n.id == "P.logits" && !n.values.is_empty()));
    // Stop the background re-run before scrubbing so newly streamed tokens cannot overwrite token=2.
    call(&h.handle, "view.live.stop", Json::object());
    // Headset scrubbing the timeline reaches the app and the scene follows.
    c.send(obj! { "t" => "select", "id" => "tl1", "token" => 2 });
    let r = c.wait("result", 20, |m| m.get("id").and_then(Json::as_str) == Some("tl1"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true));
    assert_eq!(call(&h.handle, "workspace.get", Json::object()).get("token").and_then(Json::as_i64), Some(2));
    // A call the device's scopes do not allow is refused, not run.
    c.send(obj! { "t" => "call", "id" => "bad1", "name" => "tokens.create", "args" => obj! { "name" => "x" } });
    let r = c.wait("result", 20, |m| m.get("id").and_then(Json::as_str) == Some("bad1"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(false), "{}", r.to_compact());
    // The USDZ room copy now has edges.
    c.send(obj! { "t" => "ticket" });
    let t = c.wait("ticket", 10, |_| true);
    let (st, usd) = http(port, "GET", t.get("url").and_then(Json::as_str).unwrap(), &[], "");
    assert_eq!(st, 200);
    assert!(usd.contains("def Cylinder"), "edges in the USDZ");

    // A transformer already on this computer (only in the local-models test): every layer, every head,
    // real attention values, heatmaps, KV cache.
    let qwen = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../research/separation/models/Qwen2.5-1.5B-Instruct");
    if local_models {
        assert!(std::path::Path::new(qwen).exists(), "{qwen} is not here");
        // The tiny model's re-run may still be writing: stop it before switching models.
        call(&h.handle, "view.live.stop", Json::object());
        std::thread::sleep(Duration::from_secs(1));
        call(&h.handle, "model.open", obj! { "path" => qwen });
        eprintln!("after open: model {} · view {} · hub scene {}", call(&h.handle, "model.current", Json::object()).get("name").map(|j| j.to_compact()).unwrap_or_default(), call(&h.handle, "views.current", Json::object()).to_compact().chars().take(80).collect::<String>(), call(&h.handle, "view.headset.status", Json::object()).at(&["data", "running", "scene"]).map(|j| j.to_compact()).unwrap_or_default());
        c.send(obj! { "t" => "open", "id" => "oq", "view" => "Live" });
        c.wait("result", 60, |m| m.get("id").and_then(Json::as_str) == Some("oq"));
        // The logit lens at every layer (Live's "guesses: every layer").
        call(&h.handle, "view.live.options", obj! { "guesses" => 2 });
        c.send(obj! { "t" => "call", "id" => "rq", "name" => "view.live.run", "args" => obj! { "prompt" => "The capital of France is" } });
        let _ = c.wait("result", 300, |m| m.get("id").and_then(Json::as_str) == Some("rq"));
        // A fresh connection gets the whole current scene (as the page does after a reconnect).
        let mut cq = Client::open(port);
        cq.s.set_read_timeout(Some(Duration::from_secs(60))).ok();
        cq.send(obj! { "t" => "hello", "token" => token.as_str() });
        cq.wait("welcome", 10, |_| true);
        let mut scene = Scene::default();
        scene_until(&mut cq, &mut scene, &mut state, 300, "a text scene with real attention", |s, _| s.family == "text" && s.nodes.iter().any(|n| n.id == "P.attention" && n.values.iter().any(|v| *v > 0.0)) && s.nodes.iter().any(|n| n.kind == "head" && n.info.contains('%')));
        let cfg = Json::parse(&std::fs::read_to_string(format!("{qwen}/config.json")).unwrap()).unwrap();
        let (nl, nh) = (cfg.get("num_hidden_layers").and_then(Json::as_i64).unwrap() as usize, cfg.get("num_attention_heads").and_then(Json::as_i64).unwrap() as usize);
        assert_eq!(scene.nodes.iter().filter(|n| n.kind == "layer").count(), nl, "every layer");
        assert_eq!(scene.nodes.iter().filter(|n| n.kind == "head").count(), nl * nh, "every head of every layer");
        let heat = scene.nodes.iter().find(|n| n.id == "P.attention").unwrap();
        let [rows, cols] = heat.grid.expect("a grid");
        assert_eq!(heat.values.len(), rows as usize * cols as usize);
        assert!(scene.nodes.iter().any(|n| n.kind == "kv" && n.info.contains("KB")), "KV cache per layer");
        assert!(scene.nodes.iter().any(|n| n.id == "P.heads" && n.grid.is_some()));
        // Dense real data: every hidden channel of the residual stream and of the MLP output at
        // every layer, top-5 logit lens per layer, KV cache entries, per-head arcs.
        let hidden = cfg.get("hidden_size").and_then(Json::as_i64).unwrap() as usize;
        let fields: Vec<_> = scene.nodes.iter().filter(|n| n.kind == "field" && (n.id.starts_with('R') || n.id.starts_with('F'))).collect();
        assert_eq!(fields.len(), 2 * nl, "residual + MLP fields per layer");
        assert!(fields.iter().all(|n| n.values.len() >= hidden && n.values.len() < hidden + 64 && n.values.iter().any(|v| *v != 0.0)), "every channel, real values: {:?}", fields.iter().map(|n| n.values.len()).collect::<Vec<_>>());
        assert_eq!(scene.nodes.iter().filter(|n| n.id.starts_with("LT")).count(), nl + 1, "logit lens top five at every state");
        assert!(scene.nodes.iter().filter(|n| n.id.starts_with("LT")).all(|n| n.values.len() == 5));
        assert!(scene.edges.iter().any(|e| e.id.starts_with("ha")), "per-head attention arcs");
        // Round seven: the prompt's tokens have their own columns (the inside of the prompt's
        // pass at every position, not only the tokens written afterwards), the lattice of every
        // token's strongest look per layer runs between them, and the console's confidences.
        let tokens = scene.nodes.iter().filter(|n| n.kind == "token").count();
        let columns = (0..tokens).filter(|i| scene.nodes.iter().any(|n| n.id == format!("st{i}.0"))).count();
        assert!(columns + 1 >= tokens && columns > 30, "a column for every token but the first: {columns} of {tokens}");
        let column = |i: usize| scene.nodes.iter().filter(|n| n.id.starts_with(&format!("st{i}."))).count();
        assert_eq!(column(1), nl + 1, "a prompt token's stream at every state");
        let lattice = scene.edges.iter().filter(|e| e.id.starts_with("ta")).count();
        assert!(lattice > columns * nl / 2, "lattice edges: {lattice} for {columns} columns × {nl} layers");
        let hud = scene.nodes.iter().find(|n| n.id == "HUD.run").expect("confidences for the console");
        assert!(!hud.values.is_empty() && hud.values.iter().all(|p| *p > 0.0 && *p <= 1.0) && hud.pick.token.is_some_and(|t| t > 20), "{:?} from {:?}", hud.values, hud.pick.token);
        eprintln!("round seven: {columns} columns of {tokens} tokens, {lattice} lattice edges");
        eprintln!("text (Qwen): {} nodes, {} edges, {} bytes as JSON", scene.nodes.len(), scene.edges.len(), scene.to_json().to_compact().len());

        // Round four, A (data): MLP intermediate neurons (top 16 per layer, gate/up values, DLA),
        // raw K/V of the token per layer, per-head direct logit attribution, all in the scene the
        // headset receives. Runs are driven app-side (the headset's pairing scopes are unchanged).
        scene_until(&mut cq, &mut scene, &mut state, 300, "neurons in the scene", |s, _| s.nodes.iter().any(|n| n.kind == "neuron"));
        let neurons: Vec<_> = scene.nodes.iter().filter(|n| n.kind == "neuron").collect();
        assert_eq!(neurons.len(), nl * 16, "16 neurons per dense layer");
        assert!(neurons.iter().all(|n| n.info.contains("gate") && n.info.contains("DLA") && n.pick.unit.is_some()), "{}", neurons[0].info);
        let fired = scene.nodes.iter().find(|n| n.id == "P.neurons").expect("neurons-firing panel");
        assert_eq!(fired.values.len(), 16);
        assert!(fired.values.windows(2).all(|w| w[0].abs() >= w[1].abs()), "strongest first: {:?}", fired.values);
        let dla = scene.nodes.iter().find(|n| n.id == "P.dla").expect("head DLA heatmap");
        assert_eq!(dla.grid, Some([nl as u16, nh as u16]));
        assert_eq!(scene.nodes.iter().filter(|n| n.id.starts_with("Kr") || n.id.starts_with("Vr")).count(), 2 * nl, "raw K and V per layer");
        assert!(scene.nodes.iter().filter(|n| n.id.starts_with("Kr")).all(|n| n.values.len() == 128 && n.values.iter().any(|v| *v != 0.0)));
        // Colour-by: DLA recolours the layers and heads (their info says so).
        call(&h.handle, "view.live.options", obj! { "colour" => "dla" });
        scene_until(&mut cq, &mut scene, &mut state, 60, "colour by DLA", |s, _| s.nodes.iter().filter(|n| n.kind == "layer").all(|n| n.info.contains("direct logit attribution")));
        // On demand: one backward pass, and the 4-bit quantisation error per layer and block.
        call(&h.handle, "view.live.stop", Json::object());
        std::thread::sleep(Duration::from_secs(2));
        call(&h.handle, "workspace.set", obj! { "layer" => 20 });
        let r = call(&h.handle, "view.live.gradient", Json::object());
        eprintln!("gradient: {}", r.to_compact());
        call(&h.handle, "view.live.options", obj! { "colour" => "gradient" });
        scene_until(&mut cq, &mut scene, &mut state, 300, "gradient colour-by", |s, _| s.nodes.iter().any(|n| n.id == "P.grad" && n.values.len() == nl + 1) && s.nodes.iter().any(|n| n.id == "R20" && n.info.contains("gradient")));
        call(&h.handle, "view.live.options", obj! { "colour" => "quant" });
        scene_until(&mut cq, &mut scene, &mut state, 300, "quantisation error", |s, _| s.nodes.iter().any(|n| n.id == "P.quant" && n.values.len() == nl && n.values.iter().all(|v| *v > 0.0 && *v < 1.0)) && s.nodes.iter().any(|n| n.kind == "terrain" && n.info.contains("4-bit")));
        let q = scene.nodes.iter().find(|n| n.id == "P.quant").unwrap();
        eprintln!("quant per layer: {}", q.info.chars().take(160).collect::<String>());

        // Round four, B (control): patching the residual after layer 6 from another run (at the
        // position where the prompts differ, "France" → "Italy") changes the answer (plain completion, greedy). The scene
        // shows the interventions with the answer before and after.
        call(&h.handle, "view.live.options", obj! { "temperature" => 0.0, "chat" => false, "colour" => "default" });
        call(&h.handle, "view.live.intervene", obj! { "clear" => true });
        // Started from the headset itself (round seven: paired with run, intervene pre-approved).
        c.send(obj! { "t" => "call", "id" => "patch1", "name" => "view.live.intervene", "args" => obj! { "part" => "patch", "layer" => 6, "source" => "The capital of Italy is" } });
        let r = c.wait("result", 120, |m| m.get("id").and_then(Json::as_str) == Some("patch1"));
        assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "headset intervention: {}", r.to_compact());
        assert!(r.to_compact().contains("running again"), "{}", r.to_compact());
        scene_until(&mut cq, &mut scene, &mut state, 600, "the patched run with its before/after", |s, _| s.nodes.iter().any(|n| n.id == "P.compare" && n.info.contains("before:") && n.info.contains("Rome")));
        let cmp = scene.nodes.iter().find(|n| n.id == "P.compare").unwrap();
        eprintln!("intervention: {}", cmp.info);
        let (before, after) = cmp.info.split_once("before:").unwrap().1.split_once("after:").unwrap();
        assert!(before.contains("Paris"), "unchanged model: {before}");
        assert!(after.trim_start().starts_with("Rome"), "patched: {after}");
        assert!(before.trim_start().starts_with("Paris"), "unchanged: {before}");
        // Per-part steering also re-runs: a head scale and a neuron add are accepted and logged.
        let r = call(&h.handle, "view.live.intervene", obj! { "part" => "head_scale", "layer" => 10, "head" => 3, "scale" => 2.0 });
        assert!(r.to_compact().contains("scaled L10 H3"), "{}", r.to_compact());
        let r = call(&h.handle, "view.live.intervene", obj! { "part" => "neuron", "layer" => 20, "unit" => 100, "scale" => 5.0 });
        assert!(r.to_compact().contains("neuron 100"), "{}", r.to_compact());
        let r = call(&h.handle, "view.live.intervene", obj! { "part" => "direction", "layer" => 18, "toward" => " Rome", "away" => " Paris", "scale" => 8.0 });
        assert!(r.to_compact().contains("toward"), "{}", r.to_compact());
        call(&h.handle, "view.live.stop", Json::object());
        call(&h.handle, "view.live.intervene", obj! { "clear" => true });
        call(&h.handle, "view.live.stop", Json::object());
        // The first connection sat unread through the long runs (its pings unanswered): reconnect.
        c = Client::open(port);
        c.send(obj! { "t" => "hello", "token" => token.as_str() });
        c.wait("welcome", 10, |_| true);

        // Round eight: the spaces' questions, asked by the headset with nothing running (they are
        // read-only capabilities: no approval, no scene change).
        let mut ask = |id: &str, name: &str, args: Json| -> Json {
            c.send(obj! { "t" => "call", "id" => id, "name" => name, "args" => args });
            let r = c.wait("result", 180, |m| m.get("id").and_then(Json::as_str) == Some(id));
            assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{name}: {}", r.to_compact().chars().take(400).collect::<String>());
            r.get("result").cloned().unwrap_or_default()
        };
        // Tokenization as you type: the tokens, the merges across each word, the pair left unjoined.
        let t0 = Instant::now();
        let t = ask("sp1", "spaces.tokenize", obj! { "text" => "The unbelievably lower capital" });
        let words = t.get("words").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        assert_eq!(t.get("tokens").and_then(Json::as_array).map(|a| a.len()), Some(5), "{}", t.to_compact().chars().take(300).collect::<String>());
        assert!(words.len() == 4 && words.iter().all(|w| w.get("agrees").and_then(Json::as_bool) == Some(true)), "the replay across each word ends at the tokenizer's own tokens");
        assert!(words[1].get("steps").and_then(Json::as_array).is_some_and(|s| s.len() >= 8) && words[1].get("blocked").and_then(Json::as_array).is_some_and(|b| b.len() == 1), "unbelie|vably: {}", words[1].to_compact().chars().take(300).collect::<String>());
        assert!(words[1].get("lattice").and_then(Json::as_array).is_some_and(|l| l.len() > 20));
        eprintln!("spaces.tokenize: {:.0} ms, {} words, word 2 has {} merges and {} lattice pieces", t0.elapsed().as_secs_f64() * 1000.0, words.len(), words[1].get("steps").and_then(Json::as_array).map_or(0, |a| a.len()), words[1].get("lattice").and_then(Json::as_array).map_or(0, |a| a.len()));
        let v = ask("sp2", "spaces.vocabulary", obj! { "count" => 500 });
        let rows = v.get("rows").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        assert!(rows.len() == 500 && rows.iter().any(|r| r.as_array().is_some_and(|r| r[2].as_i64().unwrap_or(0) >= 3 && r[3].as_i64().unwrap_or(-1) >= 0)), "the forest has trees with a depth and a rank");
        // Embedding: neighbours (exact scan first, the HNSW index once it is built — same answers),
        // an analogy, a direction, a UMAP of a sample.
        let near = |j: &Json| -> Vec<String> { j.get("near").and_then(Json::as_array).map(|a| a.iter().filter_map(|h| h.get("text").and_then(Json::as_str).map(str::to_string)).collect()).unwrap_or_default() };
        const WORDS: [&str; 8] = ["Paris", "water", "seven", "happy", "Monday", "computer", "king", "blue"];
        let mut exact: Vec<Option<Vec<String>>> = Vec::new();
        for (i, w) in WORDS.iter().enumerate() {
            let t0 = Instant::now();
            let a = ask(&format!("sx{i}"), "spaces.embedding", obj! { "op" => "neighbours", "word" => *w, "k" => 10 });
            let scanned = a.get("how").and_then(Json::as_str).is_some_and(|h| !h.contains("HNSW"));
            if i == 0 {
                eprintln!("spaces.embedding neighbours of Paris ({:.0} ms, {}): {:?}", t0.elapsed().as_secs_f64() * 1000.0, a.get("how").and_then(Json::as_str).unwrap_or(""), near(&a));
                assert!(near(&a).len() == 10 && near(&a).iter().any(|w| w.to_lowercase().contains("paris") || w.contains("France") || w.contains("London") || w.contains("Berlin")), "{:?}", near(&a));
            }
            exact.push(scanned.then(|| near(&a)));
        }
        let end = Instant::now() + Duration::from_secs(900);
        let secs = loop {
            let st = ask("sp4", "spaces.embedding", obj! { "op" => "status" });
            if st.get("index").and_then(Json::as_str) == Some("ready") {
                break st.get("seconds").and_then(Json::as_f64).unwrap_or(0.0);
            }
            assert!(Instant::now() < end, "the index was not built within 15 minutes");
            std::thread::sleep(Duration::from_secs(2));
        };
        let (mut shared, mut total, mut ms) = (0, 0, Vec::new());
        for (i, w) in WORDS.iter().enumerate() {
            let t0 = Instant::now();
            let a = ask(&format!("sy{i}"), "spaces.embedding", obj! { "op" => "neighbours", "word" => *w, "k" => 10 });
            ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert!(a.get("how").and_then(Json::as_str).is_some_and(|h| h.contains("HNSW")), "{}", a.to_compact().chars().take(200).collect::<String>());
            if let Some(e) = &exact[i] {
                shared += near(&a).iter().filter(|t| e.contains(t)).count();
                total += e.len();
            }
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        eprintln!("HNSW index: built in {secs:.1} s; recall@10 against the exact scan {shared}/{total}; a query takes {:.0} ms (median, round trip through the headset link)", ms[ms.len() / 2]);
        assert!(total == 0 || shared * 10 >= total * 9, "recall {shared}/{total}");
        let a = ask("sp5", "spaces.embedding", obj! { "op" => "analogy", "a" => "king", "b" => "man", "c" => "woman", "k" => 5 });
        eprintln!("king − man + woman: {:?}", near(&a));
        assert!(near(&a).iter().any(|w| w.to_lowercase().contains("queen")), "{:?}", near(&a));
        let d = ask("sp6", "spaces.embedding", obj! { "op" => "direction", "from" => "cold", "to" => "hot", "k" => 5 });
        assert!(d.get("along").and_then(Json::as_array).is_some_and(|a| a.len() == 5) && d.get("length").and_then(Json::as_f64).is_some_and(|l| l > 0.0), "{}", d.to_compact().chars().take(300).collect::<String>());
        let t0 = Instant::now();
        let u = ask("sp7", "spaces.embedding", obj! { "op" => "umap", "count" => 1500 });
        let (ids, xyz) = (u.get("ids").and_then(Json::as_array).map_or(0, |a| a.len()), u.get("xyz").and_then(Json::as_array).map_or(0, |a| a.len()));
        eprintln!("UMAP of {ids} tokens: {:.1} s, neighbours kept {:.0}%", t0.elapsed().as_secs_f64(), u.get("neighbours_kept").and_then(Json::as_f64).unwrap_or(0.0) * 100.0);
        assert!(ids == 1500 && xyz == 4500, "{ids} {xyz}");
        let sel = ask("sp8", "spaces.embedding", obj! { "op" => "select", "ids" => (0..10).map(|k| Json::from((4722 + k).to_string())).collect::<Vec<Json>>() });
        assert!(sel.get("tightness").and_then(Json::as_f64).is_some(), "{}", sel.to_compact().chars().take(200).collect::<String>());

        // Round nine: what the parts are, from the weights (`spaces.circuits`).
        let an = ask("ci0", "spaces.circuits", obj! { "op" => "anatomy" });
        let layers = an.get("layers").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        assert!(layers.len() == 28 && an.get("grouped").and_then(Json::as_bool) == Some(true) && an.get("positions").and_then(Json::as_str) == Some("rotary"), "{}", an.to_compact().chars().take(300).collect::<String>());
        assert!(layers[0].get("heads").and_then(Json::as_i64) == Some(12) && layers[0].get("kv_heads").and_then(Json::as_i64) == Some(2) && layers[0].get("norm_before_mixer").and_then(Json::as_bool) == Some(true) && layers[0].get("norm_after_mixer").and_then(Json::as_bool) == Some(false));
        assert_eq!(an.get("band_wavelengths").and_then(Json::as_array).map(|a| a.len()), Some(8));
        eprintln!("anatomy: {}", an.get("facts").map(|f| f.to_compact()).unwrap_or_default());
        let t0 = Instant::now();
        let hs = loop {
            let one = ask("ci1", "spaces.circuits", obj! { "op" => "heads" });
            if one.get("status").and_then(Json::as_str) == Some("ready") {
                break one;
            }
            assert!(t0.elapsed() < Duration::from_secs(120), "head statistics never came");
            std::thread::sleep(Duration::from_millis(300));
        };
        let hl = hs.get("layers").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        assert!(hl.len() == 28 && hl.iter().all(|l| l.as_array().is_some_and(|a| a.len() == 12)), "28 layers of 12 heads");
        let all: Vec<&Json> = hl.iter().flat_map(|l| l.as_array().unwrap().iter()).collect();
        let count = |k: &str, v: i64| all.iter().filter(|h| h.get(k).and_then(Json::as_i64) == Some(v)).count();
        eprintln!("heads from the weights ({:.2} s): QK by position {} / same token {} / avoids same {} / content {} / weak {}; OV copies {} / suppresses {} / other {}", hs.get("seconds").and_then(Json::as_f64).unwrap_or(0.0), count("qk", 0), count("qk", 1), count("qk", 2), count("qk", 3), count("qk", 4), count("ov", 0), count("ov", 1), count("ov", 2));
        assert!(count("ov", 0) > 0 && count("qk", 0) > 0 && count("qk", 3) > 0, "copying, positional and content heads all exist in a real model");
        assert!(all.iter().all(|h| h.get("bands").and_then(Json::as_array).is_some_and(|b| b.len() == 8)));
        let t0 = Instant::now();
        let hd = ask("ci2", "spaces.circuits", obj! { "op" => "head", "layer" => 3, "head" => 2, "text" => "The capital of France is" });
        let toks = hd.get("tokens").and_then(Json::as_array).map_or(0, |a| a.len());
        assert!(toks >= 5 && hd.get("qk").and_then(Json::as_array).map(|a| a.len()) == Some(toks * toks) && hd.get("ov").and_then(Json::as_array).map(|a| a.len()) == Some(toks * toks), "{toks}");
        assert_eq!(hd.get("kernel").and_then(Json::as_array).map(|a| a.len()), Some(33));
        assert_eq!(hd.get("shares_with").map(|s| s.to_compact()), Some("[0,1,3,4,5]".to_string()), "grouped keys and values");
        assert!(hd.at(&["reads", "v"]).and_then(Json::as_array).is_some_and(|a| a.len() == 5 && a.iter().all(|x| x.get("layer").and_then(Json::as_i64).is_some_and(|l| l < 3))), "reads earlier heads only");
        assert!(hd.at(&["read_by", "q"]).and_then(Json::as_array).is_some_and(|a| a.len() == 5 && a.iter().all(|x| x.get("layer").and_then(Json::as_i64).is_some_and(|l| l > 3))), "read by later heads only");
        eprintln!("head L3 H2 ({:.2} s, {} heads compared): {} · reads V {} · read by Q {}", t0.elapsed().as_secs_f64(), hd.get("compared").and_then(Json::as_i64).unwrap_or(0), hd.get("stat").map(|s| s.to_compact()).unwrap_or_default().chars().take(200).collect::<String>(), hd.at(&["reads", "v"]).map(|x| x.to_compact()).unwrap_or_default().chars().take(120).collect::<String>(), hd.at(&["read_by", "q"]).map(|x| x.to_compact()).unwrap_or_default().chars().take(120).collect::<String>());
        let t0 = Instant::now();
        let m = ask("ci3", "spaces.circuits", obj! { "op" => "mlp", "layer" => 14 });
        let cl = m.get("clusters").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        assert!(cl.len() == 12 && cl.iter().map(|c| c.get("size").and_then(Json::as_i64).unwrap_or(0)).sum::<i64>() == 8960 && m.get("assign").and_then(Json::as_str).map(|a| a.len()) == Some(8960), "12 districts over 8,960 neurons");
        assert!(cl.iter().all(|c| c.get("promotes").and_then(Json::as_array).is_some_and(|p| p.len() == 8)));
        eprintln!("MLP districts of L14 ({:.2} s): {}", t0.elapsed().as_secs_f64(), cl.iter().map(|c| format!("{}: {}", c.get("size").and_then(Json::as_i64).unwrap_or(0), c.get("promotes").and_then(Json::as_array).map(|p| p.iter().take(3).filter_map(|x| x.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join(" ")).unwrap_or_default())).collect::<Vec<_>>().join(" | "));
        let t0 = Instant::now();
        let ex = loop {
            let x = ask("ci4", "spaces.circuits", obj! { "op" => "examples", "layer" => 14, "unit" => 100 });
            if x.get("status").and_then(Json::as_str) == Some("ready") {
                break x;
            }
            assert!(t0.elapsed() < Duration::from_secs(300), "the corpus pass never finished");
            std::thread::sleep(Duration::from_millis(500));
        };
        let exs = ex.get("examples").and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
        assert!(!exs.is_empty() && ex.get("corpus_tokens").and_then(Json::as_i64).is_some_and(|n| n > 500), "{}", ex.to_compact().chars().take(300).collect::<String>());
        assert!(exs.windows(2).all(|w| w[0].get("act").and_then(Json::as_f64) >= w[1].get("act").and_then(Json::as_f64)), "strongest first");
        eprintln!("neuron L14 N100 over the corpus ({:.1} s for all neurons): {}", ex.get("seconds").and_then(Json::as_f64).unwrap_or(0.0), exs.iter().take(3).map(|e| format!("{:.2} …{}⟦{}⟧", e.get("act").and_then(Json::as_f64).unwrap_or(0.0), e.get("before").and_then(Json::as_str).unwrap_or(""), e.get("token").and_then(Json::as_str).unwrap_or(""))).collect::<Vec<_>>().join(" | "));
        // Arabic through a byte-level vocabulary: letters (with the bytes they are made of), not stand-ins.
        let ar = ask("ci5", "spaces.tokenize", obj! { "text" => "عاصمة" });
        let w0 = ar.at(&["words"]).and_then(Json::as_array).and_then(|w| w.first().cloned()).unwrap_or_default();
        assert!(w0.get("rtl").and_then(Json::as_bool) == Some(true) && w0.get("text").and_then(Json::as_str) == Some("عاصمة"), "{}", w0.to_compact().chars().take(300).collect::<String>());
        assert_eq!(w0.get("chars").and_then(Json::as_array).and_then(|c| c.first()).and_then(Json::as_str), Some("ع₁"));
        assert!(w0.get("steps").and_then(Json::as_array).is_some_and(|s| s.iter().any(|x| x.get("text").and_then(Json::as_str).is_some_and(|t| t.contains('\u{200d}')))), "merged letters keep their joining form");
        // The map of the vocabulary, on the real rows.
        let t0 = Instant::now();
        let u = ask("ci6", "spaces.embedding", obj! { "op" => "umap", "count" => 3000 });
        let kept = u.get("neighbours_kept").and_then(Json::as_f64).unwrap_or(0.0);
        eprintln!("UMAP of 3000 tokens on the real rows: {:.1} s, neighbours kept {:.0}% (umap-learn on the same kind of sample: 33%)", t0.elapsed().as_secs_f64(), kept * 100.0);
        assert!(kept > 0.2, "neighbours kept {kept}");

        // Round nine, the Labels setting: one value held by the app. A headset changes it with a
        // `labels` message, the app with the Headset view's action; either way every viewer's
        // state carries it.
        for mode in ["hover", "off", "all"] {
            c.send(obj! { "t" => "labels", "mode" => mode });
            let r = c.wait("labels", 10, |_| true);
            assert!(r.get("ok").and_then(Json::as_bool) == Some(true) && r.get("mode").and_then(Json::as_str) == Some(mode), "{}", r.to_compact());
            c.wait("state", 20, |m| m.at(&["state", "labels"]).and_then(Json::as_str) == Some(mode));
        }
        c.send(obj! { "t" => "labels", "mode" => "sometimes" });
        let r = c.wait("labels", 10, |_| true);
        assert!(r.get("ok").and_then(Json::as_bool) == Some(false) && r.get("mode").and_then(Json::as_str) == Some("all"), "an unknown mode changes nothing: {}", r.to_compact());
        let r = call(&h.handle, "view.headset.labels", obj! { "mode" => "hover" });
        assert!(r.to_compact().contains("hover"), "{}", r.to_compact());
        c.wait("state", 20, |m| m.at(&["state", "labels"]).and_then(Json::as_str) == Some("hover"));
        call(&h.handle, "view.headset.labels", obj! { "mode" => "all" });
        c.wait("state", 20, |m| m.at(&["state", "labels"]).and_then(Json::as_str) == Some("all"));
    }

    // Other families, with models already on this computer (only in the local-models test).
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.work");
    // Round six: ViT/DeiT in See (a picture through every layer), wav2vec 2.0 in Live (a
    // recording through the encoder) and a graph network in Live (message passing replayed), each
    // run app-side and checked for real values in the headset scene; the speech and graph styles
    // also move the shared clock (`ws.clock`).
    let picture = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../docs/screenshots/overview_light.jpg");
    let speech = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/sample_speech.wav");
    let gnn = format!("{root}/runners16/models/karate_gcn.pt");
    type Check = fn(&Scene) -> bool;
    let cnn = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../research/test-models/real/mobilenet_v2.onnx");
    let runs: [(String, &str, &str, &str, Json, Check); 6] = [
        // Round nine: the diffusion hall end to end on a tiny Stable Diffusion 1 file (the
        // descent: a landing per step with its latent as relief, the prompt's words as lanterns
        // sized by cross-attention, the shown step's latent channels and per-word maps).
        (format!("{root}/runners7/single/tiny_sd1.safetensors"), "Live", "diffusion", "view.live.run", obj! { "prompt" => "a red cat on a mat" }, |s| {
            s.style == "descent"
                && s.nodes.iter().filter(|n| n.kind == "terrain" && n.id.starts_with('S') && n.values.iter().any(|v| *v != 0.0)).count() >= 20
                && s.nodes.iter().any(|n| n.kind == "head" && n.id.contains(".h"))
                && s.nodes.iter().filter(|n| n.kind == "panel" && n.id.starts_with('C') && n.values.iter().any(|v| *v != 0.0)).count() >= 4
                && s.nodes.iter().any(|n| n.kind == "panel" && n.id.starts_with('X') && !n.values.is_empty())
                && ["P.sigmas", "P.time", "P.cross"].iter().all(|id| s.nodes.iter().any(|n| n.id == *id))
        }),
        (format!("{root}/runners4/models/tinyclip-8m"), "Live", "vision", "view.live.run", obj! { "prompt" => "a photo of a cat" }, |s| s.nodes.iter().any(|n| !n.values.is_empty() && n.values.iter().any(|v| *v != 0.0))),
        // DeiT-tiny: 12 layers, each a patch-attention plane with real values.
        (format!("{root}/runners4/models/deit-tiny"), "See", "vision", "", Json::object(), |s| {
            // Round eight, the nave: a relief floor per layer, a window per head per layer with its own
            // attention map, the picture in three colour grids, the classifier's pillars.
            s.style == "nave"
                && s.nodes.iter().filter(|n| n.kind == "terrain" && n.grid.is_some() && n.values.iter().any(|v| *v != 0.0)).count() >= 12
                && s.nodes.iter().filter(|n| n.id.starts_with('A') && n.kind == "panel" && n.values.iter().any(|v| *v > 0.0)).count() >= 36
                && ["IMG.r", "IMG.g", "IMG.b", "K0", "P.classes", "P.heads", "c11"].iter().all(|id| s.nodes.iter().any(|n| n.id == *id))
                && s.edges.iter().any(|e| e.id.starts_with("hb"))
        }),
        // wav2vec 2.0 base: 12 encoder layers with their real mean size, the sound band, words.
        (format!("{root}/runners13/models/wav2vec2-base-960h"), "Live", "audio", "view.live.run", obj! { "file" => speech }, |s| {
            // Round eight, the river: every layer's frame sizes over time (real, not a placeholder),
            // the layers × time landscape, the query frames' attention arcs, letters in time, words.
            s.style == "river"
                && s.nodes.iter().filter(|n| n.kind == "layer" && n.info.chars().any(|c| c.is_ascii_digit())).count() == 12
                && s.nodes.iter().any(|n| n.id == "P.wave" && n.values.iter().any(|v| *v > 0.0))
                && s.nodes.iter().any(|n| n.kind == "token")
                && (0..12).all(|l| s.nodes.iter().any(|n| n.id == format!("N{l}") && n.values.len() > 20 && n.values.iter().any(|v| *v > 0.0)))
                && s.nodes.iter().any(|n| n.id == "AT" && n.kind == "terrain")
                && s.nodes.iter().any(|n| n.id == "W0" && !n.label.is_empty())
                && s.edges.iter().any(|e| e.id.starts_with("aa"))
        }),
        // A trained GCN on Zachary's karate club (its bundled dataset): nodes with class probabilities, a panel per layer.
        (gnn, "Live", "graph", "view.live.run", Json::object(), |s| {
            // Round eight, the lift: every node again on every layer's floor, joined to itself below.
            s.style == "lift" && s.nodes.iter().filter(|n| n.kind == "point" && n.values.iter().any(|v| *v > 0.0)).count() > 10 && s.nodes.iter().any(|n| n.id == "P.l0" && !n.values.is_empty()) && s.nodes.iter().any(|n| n.id == "n5.1" && n.kind == "unit") && s.edges.iter().any(|e| e.id == "u5.1") && s.edges.iter().any(|e| e.id.starts_with('e'))
        }),
        // Round eight: a convolutional network in Live network — a bay per operator with its real
        // feature map as the floor and its strongest channels as windows.
        (cnn.to_string(), "Live network", "cnn", "view.live_network.run", obj! { "input" => picture }, |s| s.style == "nave" && s.nodes.iter().filter(|n| n.kind == "terrain" && n.values.iter().any(|v| *v != 0.0)).count() >= 10 && s.nodes.iter().any(|n| n.id.starts_with('C') && n.kind == "panel") && s.timeline.is_some()),
    ];
    for (path, view, family, action, args, check) in runs {
        if !local_models {
            break;
        }
        assert!(std::path::Path::new(&path).exists(), "{family} ({view}): {path} is not here");
        call(&h.handle, "model.open", obj! { "path" => path.as_str() });
        if view == "See" {
            // App-side: the picture is shared through the Workspace and the view starts at once.
            call(&h.handle, "views.open", obj! { "view" => "See", "file" => picture, "run" => true });
        } else {
            c.send(obj! { "t" => "open", "id" => "o2", "view" => view });
            c.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("o2"));
            // A network loads in the background: ask again until the run is taken.
            let end = Instant::now() + Duration::from_secs(120);
            loop {
                let r = call(&h.handle, action, args.clone());
                eprintln!("{family} {view}: {}", r.to_compact().chars().take(200).collect::<String>());
                if !r.to_compact().contains("still loading") || Instant::now() > end {
                    break;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        let t0 = Instant::now();
        scene_until(&mut c, &mut scene, &mut state, 300, family, |s, _| s.family == family && check(s));
        eprintln!("{family} ({view}, {}): {} nodes, {} edges, {} with values, {} values, {:.1} s", path.rsplit('/').next().unwrap_or(""), scene.nodes.len(), scene.edges.len(), scene.nodes.iter().filter(|n| !n.values.is_empty()).count(), scene.nodes.iter().map(|n| n.values.len()).sum::<usize>(), t0.elapsed().as_secs_f32());
        if view == "See" {
            // Round eight: the headset asks a patch instead of the class token (`look`, approved
            // for paired headsets like the other view-local controls); the picture runs again
            // and every floor says whose attention it now shows.
            c.send(obj! { "t" => "call", "id" => "look1", "name" => "view.see.look", "args" => obj! { "row" => 3, "col" => 4 } });
            let r = c.wait("result", 60, |m| m.get("id").and_then(Json::as_str) == Some("look1"));
            assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "headset look: {}", r.to_compact());
            scene_until(&mut c, &mut scene, &mut state, 120, "the patch's attention", |s, _| s.nodes.iter().any(|n| n.id == "S11" && n.info.contains("3,4")));
        }
        if family == "audio" || family == "graph" {
            let ws = call(&h.handle, "workspace.get", Json::object());
            let src = ws.at(&["clock", "source"]).and_then(Json::as_str).unwrap_or("").to_string();
            assert!(src == "live_audio" || src == "live_gnn", "{family}: the Live style moves the shared clock ({})", ws.to_compact());
        }
    }

    // Round five: several models running at once (model sessions), driven app-side, each a live
    // tower in the headset scene with its memory, tok/s and status; paused, resumed and unloaded
    // independently from the headset (the device was given "run" above, app-side).
    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let qwen_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../research/separation/models/Qwen2.5-1.5B-Instruct");
    let big = if local_models { qwen_path } else { tiny };
    let status = |h: &Handle| call(h, "view.models.status", Json::object()).at(&["data", "sessions"]).and_then(Json::as_array).map(|a| a.to_vec()).unwrap_or_default();
    let r = call(&h.handle, "view.models.add", obj! { "path" => big });
    eprintln!("add big: {}", r.get("message").map(|j| j.to_compact()).unwrap_or_default());
    let r = call(&h.handle, "view.models.add", obj! { "path" => tiny });
    eprintln!("add tiny: {}", r.get("message").map(|j| j.to_compact()).unwrap_or_default());
    let end = Instant::now() + Duration::from_secs(300);
    loop {
        let s = status(&h.handle);
        if s.len() == 2 && s.iter().all(|m| m.get("status").and_then(Json::as_str) == Some("ready")) {
            break;
        }
        assert!(Instant::now() < end, "two sessions not ready: {}", Json::Array(s).to_compact());
        std::thread::sleep(Duration::from_millis(200));
    }
    // The same prompt for both (comparison); both run at the same moment.
    // When both sessions use tiny_lm (~25k+ tok/s), generate enough tokens (within the 2048
    // action cap) so both threads reliably overlap in time even under CI scheduler jitter.
    let cmp_tokens = if big == tiny { 2048 } else { 40 };
    call(&h.handle, "view.models.run", obj! { "prompt" => "The capital of France is", "max_tokens" => cmp_tokens, "temperature" => 0.0 });
    // The tiny one writes far more tokens in the same time, so its run overlaps the big one's.
    if big != tiny {
        let ids: Vec<i64> = status(&h.handle).iter().filter_map(|m| m.get("id").and_then(Json::as_i64)).collect();
        call(&h.handle, "view.models.run", obj! { "id" => ids[1], "prompt" => "The capital of France is", "max_tokens" => 2000, "temperature" => 0.0 });
    }
    let end = Instant::now() + Duration::from_secs(600);
    let mut together = false;
    loop {
        let s = status(&h.handle);
        let running = s.iter().filter(|m| m.get("status").and_then(Json::as_str) == Some("running") && m.get("written").and_then(Json::as_i64).unwrap_or(0) > 0).count();
        together |= running == 2;
        if s.iter().all(|m| m.get("runs").and_then(Json::as_i64).unwrap_or(0) >= 1) {
            for m in &s {
                eprintln!("model session {}: {} tokens, {} tok/s, memory measured at load {} MB, KV {} KB, estimate {} MB, load {} s: {:?}", m.get("name").and_then(Json::as_str).unwrap_or(""), m.get("written").and_then(Json::as_i64).unwrap_or(0), m.get("tokens_per_second").and_then(Json::as_f64).unwrap_or(0.0), m.get("loaded_bytes").and_then(Json::as_i64).unwrap_or(0) / 1048576, m.get("cache_bytes").and_then(Json::as_i64).unwrap_or(0) / 1024, m.get("need_bytes").and_then(Json::as_i64).unwrap_or(0) / 1048576, m.get("load_seconds").and_then(Json::as_f64).unwrap_or(0.0), m.get("text").and_then(Json::as_str).unwrap_or("").chars().take(80).collect::<String>());
                assert!(m.get("written").and_then(Json::as_i64).unwrap_or(0) > 0 && m.get("tokens_per_second").and_then(Json::as_f64).unwrap_or(0.0) > 0.0, "{}", m.to_compact());
            }
            break;
        }
        assert!(Instant::now() < end, "runs did not finish: {}", Json::Array(s).to_compact());
        std::thread::sleep(Duration::from_millis(50));
    }
    let s = status(&h.handle);
    let span = |m: &Json| (m.get("started").and_then(Json::as_f64).unwrap_or(0.0), m.get("ended").and_then(Json::as_f64).unwrap_or(0.0));
    let ((a0, a1), (b0, b1)) = (span(&s[0]), span(&s[1]));
    eprintln!("both sessions writing at the same moment (polled): {together}; runs {:.3}–{:.3} s and {:.3}–{:.3} s (from the first start)", 0.0, a1 - a0.min(b0), b0 - a0.min(b0), b1 - a0.min(b0));
    assert!(a0 < b1 && b0 < a1, "the two runs overlap in time");
    if big != tiny {
        let s = status(&h.handle);
        assert!(s[0].get("text").and_then(Json::as_str).unwrap_or("").contains("Paris"), "Qwen session: {}", s[0].to_compact());
    }
    // The headset sees both as live towers with their panels, and the models in the state.
    let mut cm = Client::open(port);
    cm.s.set_read_timeout(Some(Duration::from_secs(60))).ok();
    cm.send(obj! { "t" => "hello", "token" => token.as_str() });
    cm.wait("welcome", 10, |_| true);
    let mut scene = Scene::default();
    scene_until(&mut cm, &mut scene, &mut state, 60, "two live model towers", |s, st| s.nodes.iter().filter(|n| n.id.starts_with('S') && n.id.ends_with(".P") && n.info.contains("tok/s")).count() == 2 && st.get("models").and_then(Json::as_array).is_some_and(|a| a.len() == 2));
    let ids: Vec<i64> = state.get("models").and_then(Json::as_array).unwrap().iter().filter_map(|m| m.get("id").and_then(Json::as_i64)).collect();
    // From the headset: run the big one again, pause it, check, resume; unload the tiny one.
    // `tiny_lm` can finish 2048 tokens in <50 ms on fast CPUs, so when `big == tiny` arm pause
    // first so the worker deterministically pauses on token 1 (still testing headset pause/resume).
    let run_tokens = if big == tiny { 2048 } else { 200 };
    if big == tiny {
        cm.send(obj! { "t" => "call", "id" => "mp", "name" => "view.models.pause", "args" => obj! { "id" => ids[0], "on" => true } });
        let r = cm.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("mp"));
        assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{}", r.to_compact());
        cm.send(obj! { "t" => "call", "id" => "mr", "name" => "view.models.run", "args" => obj! { "id" => ids[0], "prompt" => "Once upon a time", "max_tokens" => run_tokens } });
        let r = cm.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("mr"));
        assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{}", r.to_compact());
    } else {
        cm.send(obj! { "t" => "call", "id" => "mr", "name" => "view.models.run", "args" => obj! { "id" => ids[0], "prompt" => "Once upon a time", "max_tokens" => run_tokens } });
        let r = cm.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("mr"));
        assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{}", r.to_compact());
        std::thread::sleep(Duration::from_millis(300));
        cm.send(obj! { "t" => "call", "id" => "mp", "name" => "view.models.pause", "args" => obj! { "id" => ids[0], "on" => true } });
        let r = cm.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("mp"));
        assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{}", r.to_compact());
    }
    let end = Instant::now() + Duration::from_secs(30);
    while status(&h.handle).first().and_then(|m| m.get("status").and_then(Json::as_str).map(String::from)).as_deref() != Some("paused") {
        assert!(Instant::now() < end, "not paused: {}", Json::Array(status(&h.handle)).to_compact());
        std::thread::sleep(Duration::from_millis(50));
    }
    let a = status(&h.handle)[0].get("written").and_then(Json::as_i64).unwrap_or(0);
    std::thread::sleep(Duration::from_millis(800));
    assert_eq!(status(&h.handle)[0].get("written").and_then(Json::as_i64).unwrap_or(0), a, "paused: no tokens written");
    cm.send(obj! { "t" => "call", "id" => "mu", "name" => "view.models.unload", "args" => obj! { "id" => ids[1] } });
    cm.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("mu"));
    scene_until(&mut cm, &mut scene, &mut state, 30, "one tower after unload", |s, st| s.nodes.iter().filter(|n| n.id.ends_with(".P") && n.id.starts_with('S')).count() == 1 && st.get("models").and_then(Json::as_array).is_some_and(|a| a.len() == 1));
    call(&h.handle, "view.models.pause", obj! { "id" => ids[0], "on" => false });
    // A model that can never fit is refused with the reason; one that waits is queued.
    std::env::set_var("MODELDIVE_SESSIONS_BUDGET", "1000");
    let r = call(&h.handle, "view.models.add", obj! { "path" => tiny });
    assert!(r.to_compact().contains("Refused"), "{}", r.to_compact());
    std::env::remove_var("MODELDIVE_SESSIONS_BUDGET");
    call(&h.handle, "view.models.unload", Json::object());
    assert!(status(&h.handle).is_empty());

    // Round five: the Datasets 3-D scene reaches the page (points style, every row a point that
    // picks its row, the colour legend).
    let csv = dir.join("blobs.csv");
    let mut text = String::from("x,y,z,label\n");
    for i in 0..90 {
        let k = i % 3;
        let j = (i * 37 % 11) as f32 / 11.0;
        text.push_str(&format!("{},{},{},{}\n", k as f32 * 5.0 + j, (k as f32) * -3.0 + j * 0.5, j - k as f32, ["red", "green", "blue"][k]));
    }
    std::fs::write(&csv, text).unwrap();
    let r = call(&h.handle, "view.datasets_3_d.open", obj! { "path" => csv.display().to_string(), "method" => "pca" });
    eprintln!("datasets 3-d: {}", r.get("message").map(|j| j.to_compact()).unwrap_or_default());
    scene_until(&mut cm, &mut scene, &mut state, 120, "the dataset point cloud", |s, _| s.family == "dataset" && s.style == "points" && s.nodes.iter().filter(|n| n.kind == "point").count() == 90 && s.nodes.iter().any(|n| n.id == "lg0"));
    assert!(scene.nodes.iter().filter(|n| n.kind == "point").all(|n| n.pick.unit.is_some()), "every point picks its row");
    let legend: Vec<_> = scene.nodes.iter().filter(|n| n.id.starts_with("lg")).map(|n| n.label.clone()).collect();
    eprintln!("legend: {legend:?}");
    assert!(legend.len() >= 3, "{legend:?}");
    // Picking a row from the headset opens it in the view.
    cm.send(obj! { "t" => "call", "id" => "df", "name" => "view.datasets_3_d.focus", "args" => obj! { "row" => 7 } });
    let r = cm.wait("result", 30, |m| m.get("id").and_then(Json::as_str) == Some("df"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{}", r.to_compact());
    scene_until(&mut cm, &mut scene, &mut state, 30, "the picked row", |s, _| s.nodes.iter().any(|n| n.id == "r7" && !n.info.is_empty()));
    drop(cm);

    // Saved AR rooms: save over the connection, list, load back after a reconnect, undo.
    let room = obj! { "place" => obj! { "pos" => vec![0.2, 0.75, -1.1], "yaw" => 0.3, "scale" => 0.35 }, "lock_model" => true, "lock_me" => true, "dim" => 0.3, "shelf" => Json::Array(vec![obj! { "key" => "M1", "title" => "tiny", "off" => vec![1.6, 0.0, 0.0], "scale" => 1.0, "on" => true }]) };
    c.send(obj! { "t" => "room_save", "name" => "Test room", "room" => room.clone() });
    let r = c.wait("rooms", 10, |m| m.get("op").and_then(Json::as_str) == Some("room_save"));
    assert_eq!(r.get("ok").and_then(Json::as_bool), Some(true), "{}", r.to_compact());
    let mut moved = room.clone();
    moved.insert("lock_model", false);
    c.send(obj! { "t" => "room_save", "name" => "Test room", "room" => moved });
    c.wait("rooms", 10, |m| m.get("op").and_then(Json::as_str) == Some("room_save"));
    drop(c);
    let mut c = Client::open(port);
    c.send(obj! { "t" => "hello", "token" => token.as_str() });
    c.wait("welcome", 10, |_| true);
    c.send(obj! { "t" => "room_load", "name" => "Test room" });
    let r = c.wait("rooms", 10, |m| m.get("op").and_then(Json::as_str) == Some("room_load"));
    assert_eq!(r.at(&["room", "lock_model"]).and_then(Json::as_bool), Some(false), "latest save after reconnect");
    assert_eq!(r.at(&["room", "place", "scale"]).and_then(Json::as_f64), Some(0.35));
    assert!(r.get("rooms").and_then(Json::as_array).is_some_and(|a| a.iter().any(|x| x.get("name").and_then(Json::as_str) == Some("Test room"))));
    c.send(obj! { "t" => "room_undo", "name" => "Test room" });
    let r = c.wait("rooms", 10, |m| m.get("op").and_then(Json::as_str) == Some("room_undo"));
    assert_eq!(r.at(&["room", "lock_model"]).and_then(Json::as_bool), Some(true), "undo restores the previous save");
    let listed = call(&h.handle, "view.headset.status", Json::object());
    assert!(listed.to_compact().contains("Test room"), "the app lists the room");
    call(&h.handle, "view.headset.rooms", obj! { "op" => "delete", "name" => "Test room" });

    // Removing the device in the app disconnects it (either via explicit "bye" or immediate close).
    call(&h.handle, "view.headset.revoke", obj! { "device" => device.as_str() });
    let end = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(Instant::now() < end, "revoked device was not disconnected within 15 s");
        match c.next() {
            Some(m) if kind(&m) == "bye" => {
                assert_eq!(m.get("reason").and_then(Json::as_str), Some("unpaired"));
                break;
            }
            Some(_) => continue,
            None => break,
        }
    }

    call(&h.handle, "view.headset.switch", obj! { "on" => false });
    let _ = std::fs::remove_dir_all(&dir);
}

/// A small network is done before anyone looks: what it computed still reaches the page.
#[test]
fn a_quick_run_reaches_the_scene() {
    if std::env::var_os("MODELDIVE_SETTINGS_DIR").is_none() {
        std::env::set_var("MODELDIVE_SETTINGS_DIR", std::env::temp_dir().join(format!("modeldive-quick-{}", std::process::id())));
    }
    let h = headless::spawn(None, false).expect("owner").handle;
    // A file of one's own, not the ready example: no picture comes with it.
    call(&h, "model.open", obj! { "path" => concat!(env!("CARGO_MANIFEST_DIR"), "/assets/examples/cnn_digits.onnx") });
    call(&h, "views.open", obj! { "view" => "Live network" });
    let until = Instant::now() + Duration::from_secs(40);
    let mut last = String::new();
    while Instant::now() < until {
        let r = call(&h, "view.live_network.run", obj! {}).to_compact();
        if !r.contains("still loading") {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    while Instant::now() < until {
        // Nothing but time passes here: asking for the scene must not be what moves it on.
        std::thread::sleep(Duration::from_millis(900));
        last = call(&h, "views.scene", obj! { "view" => "Live network" }).to_compact();
        if last.contains("\"network\"") {
            return;
        }
    }
    panic!("the run never showed: {}", &last[..last.len().min(400)]);
}

/// For screenshots of the page (not run by default): a headless app with headset mode on this
/// computer only, the Datasets 3-D point cloud of a small CSV (or, with XR_HOLD_MODELS=1, two
/// live model sessions running), held for XR_HOLD_SECS; prints the port and pairing code.
/// `XR_HOLD_SECS=600 cargo test --release -p modeldive-studio --test xr hold_for_page -- --ignored --nocapture`
#[test]
#[ignore]
fn hold_for_page() {
    let dir = std::env::temp_dir().join(format!("modeldive-xr-hold-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    std::env::set_var("MODELDIVE_XR", "1");
    std::env::set_var("MODELDIVE_XR_LAN", "0");
    std::env::set_var("MODELDIVE_XR_LOCAL_PORT", std::env::var("XR_HOLD_PORT").unwrap_or_else(|_| "47871".into()));
    std::env::set_var("MODELDIVE_ADB", "0");
    let h = headless::spawn(None, false).expect("owner");
    let end = Instant::now() + Duration::from_secs(20);
    let running = loop {
        let r = call(&h.handle, "view.headset.status", Json::object());
        if let Some(run) = r.at(&["data", "running"]) {
            break run.clone();
        }
        assert!(Instant::now() < end);
        std::thread::sleep(Duration::from_millis(200));
    };
    if std::env::var("XR_HOLD_MODELS").as_deref() == Ok("1") {
        let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
        let qwen = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../research/separation/models/Qwen2.5-1.5B-Instruct");
        call(&h.handle, "model.open", obj! { "path" => qwen });
        call(&h.handle, "view.models.add", obj! { "path" => qwen });
        call(&h.handle, "view.models.add", obj! { "path" => tiny });
        std::thread::sleep(Duration::from_secs(5));
        call(&h.handle, "view.models.run", obj! { "prompt" => "The capital of France is", "max_tokens" => 64 });
    } else {
        call(&h.handle, "model.open", obj! { "path" => concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm") });
        let csv = dir.join("blobs.csv");
        let mut text = String::from("x,y,z,label\n");
        for i in 0..300 {
            let k = i % 4;
            let a = (i * 37 % 101) as f32 / 101.0;
            let b = (i * 53 % 97) as f32 / 97.0;
            text.push_str(&format!("{},{},{},{}\n", (k % 2) as f32 * 6.0 + a * 2.0, (k / 2) as f32 * 6.0 + b * 2.0, a * b * 3.0 + k as f32, ["cats", "dogs", "birds", "fish"][k]));
        }
        std::fs::write(&csv, text).unwrap();
        call(&h.handle, "view.datasets_3_d.open", obj! { "path" => csv.display().to_string(), "method" => "pca" });
        call(&h.handle, "view.datasets_3_d.focus", obj! { "row" => 5 });
    }
    eprintln!("HOLD port {} code {}", running.get("local_port").and_then(Json::as_i64).unwrap_or(0), running.get("pair_code").and_then(Json::as_str).unwrap_or(""));
    let secs = std::env::var("XR_HOLD_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    std::thread::sleep(Duration::from_secs(secs));
}

/// For working on the page (not run by default): a headless app with headset mode on this
/// computer only that does what a control file says. Every new line of `XR_CTL` is
/// `catalog.name {json args}` (or `sleep SECONDS`), called app-side in order; the answers go to
/// `XR_CTL.out`. Held for XR_HOLD_SECS.
/// `XR_CTL=/path/ctl XR_HOLD_PORT=47881 cargo test --release -p modeldive-studio --test xr hold_world -- --ignored --nocapture`
#[test]
#[ignore]
fn hold_world() {
    let ctl = std::path::PathBuf::from(std::env::var("XR_CTL").expect("XR_CTL"));
    if std::env::var("MODELDIVE_SETTINGS_DIR").is_err() {
        let dir = std::env::temp_dir().join(format!("modeldive-xr-world-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    }
    std::env::set_var("MODELDIVE_XR", "1");
    std::env::set_var("MODELDIVE_XR_LAN", "0");
    std::env::set_var("MODELDIVE_XR_LOCAL_PORT", std::env::var("XR_HOLD_PORT").unwrap_or_else(|_| "47881".into()));
    std::env::set_var("MODELDIVE_ADB", "0");
    let h = headless::spawn(None, false).expect("owner");
    let end = Instant::now() + Duration::from_secs(20);
    let running = loop {
        let r = call(&h.handle, "view.headset.status", Json::object());
        if let Some(run) = r.at(&["data", "running"]) {
            break run.clone();
        }
        assert!(Instant::now() < end);
        std::thread::sleep(Duration::from_millis(200));
    };
    let out = std::path::PathBuf::from(format!("{}.out", ctl.display()));
    let say = |line: String| {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&out) {
            let _ = writeln!(f, "{line}");
        }
    };
    say(format!("HOLD port {} code {}", running.get("local_port").and_then(Json::as_i64).unwrap_or(0), running.get("pair_code").and_then(Json::as_str).unwrap_or("")));
    let secs = std::env::var("XR_HOLD_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(3600);
    let until = Instant::now() + Duration::from_secs(secs);
    let mut done = 0;
    while Instant::now() < until {
        let text = std::fs::read_to_string(&ctl).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        // Only whole lines (the writer may be half way through the last one).
        let whole = if text.ends_with('\n') { lines.len() } else { lines.len().saturating_sub(1) };
        for line in lines.iter().take(whole).skip(done) {
            let line = line.trim();
            if let Some(s) = line.strip_prefix("sleep ") {
                std::thread::sleep(Duration::from_secs_f32(s.trim().parse().unwrap_or(1.0)));
            } else if line == "quit" {
                return;
            } else if !line.is_empty() && !line.starts_with('#') {
                let (name, args) = line.split_once(' ').unwrap_or((line, "{}"));
                // A refused or failed call is an answer too (the harness stays up).
                match h.handle.call_wait(name, Json::parse(args).unwrap_or_else(|_| Json::object()), "test", Duration::from_secs(600), &mut |_, _| true) {
                    Ok(r) => say(format!("{name}: {}", r.json.to_compact().chars().take(1500).collect::<String>())),
                    Err(e) => say(format!("{name}: ERROR {}", e.message)),
                }
            }
        }
        done = whole.max(done);
        std::thread::sleep(Duration::from_millis(150));
    }
}
