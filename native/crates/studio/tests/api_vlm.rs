//! The vision-language chat route of the API: a tiny random SmolVLM (the engine's runners10
//! fixture) behind POST /v1/chat/completions, a picture sent as a base64 data URL in an
//! `image_url` part, and local picture paths refused without the files scope (allowed with it).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};
use modeldive_studio::catalog::clients::Clients;
use modeldive_studio::catalog::headless;
use modeldive_studio::catalog::scopes::Scope;
use modeldive_studio::server::{Access, Server};

const TOKEN: &str = "md_test_token_vlm_0123456789abcdef012345678";

fn http(port: u16, path: &str, auth: &str, body: &[u8]) -> (u16, Json) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(120))).ok();
    let req = format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nAuthorization: Bearer {auth}\r\nContent-Type: application/json\r\n\r\n", body.len());
    let _ = s.write_all(req.as_bytes()).and_then(|_| s.write_all(body));
    let mut all = Vec::new();
    let _ = s.read_to_end(&mut all);
    let end = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(all.len());
    let head = String::from_utf8_lossy(&all[..end]).to_string();
    let status = head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let text = String::from_utf8_lossy(all.get(end + 4..).unwrap_or(&[])).to_string();
    // A chunked body: keep the JSON between the first '{' and the last '}'.
    let json = text.find('{').zip(text.rfind('}')).map(|(a, b)| &text[a..=b]).unwrap_or("");
    (status, Json::parse(json).unwrap_or_default())
}

fn ask(url: &str) -> Vec<u8> {
    let content = Json::Array(vec![obj! { "type" => "image_url", "image_url" => obj! { "url" => url } }, obj! { "type" => "text", "text" => "What is this?" }]);
    obj! { "model" => "smolvlm", "max_tokens" => 3, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => content }]) }.to_compact().into_bytes()
}

#[test]
fn vlm_chat_route_with_image_url() {
    let dir = std::env::temp_dir().join(format!("modeldive-api-vlm-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../engine/tests/fixtures/runners10/smolvlm");
    let h = headless::spawn(None, true).expect("owner");
    h.handle.call_wait("model.open", obj! { "path" => model }, "test", Duration::from_secs(60), &mut |_, _| true).expect("open");
    // The owner loads the vision-language model into the route's slot.
    let t0 = Instant::now();
    while h.vlm.lock().map(|s| s.is_none()).unwrap_or(true) {
        assert!(t0.elapsed() < Duration::from_secs(120), "the VLM did not load");
        std::thread::sleep(Duration::from_millis(100));
    }
    let clients = std::sync::Arc::new(Clients::memory(TOKEN));
    let (_, run) = clients.create("runner", vec![Scope::Run], None, None).expect("create");
    let (_, files) = clients.create("files", vec![Scope::Run, Scope::Files], None, None).expect("create");
    let access = Access { clients, confirm: None, open_model_routes: false, ceiling: None };
    let server = Server::start_slots(h.handle.clone(), access, 0, h.engine.clone(), h.vlm.clone()).expect("server");
    let port = server.port;

    // A tiny picture as a data URL.
    let (w, hgt) = (24usize, 16usize);
    let px: Vec<u32> = (0..w * hgt).map(|i| 0xFF00_0000 | (((i * 7) % 256) as u32) << 16 | (((i * 3) % 256) as u32) << 8 | 0x40).collect();
    let png = modeldive_ui::png::encode(&px, w, hgt);
    let data = format!("data:image/png;base64,{}", modeldive_studio::catalog::util::base64(&png));
    let (st, j) = http(port, "/v1/chat/completions", &run, &ask(&data));
    assert_eq!(st, 200, "{j:?}");
    assert_eq!(j.get("object").and_then(Json::as_str), Some("chat.completion"));
    assert!(j.at(&["choices"]).and_then(Json::as_array).is_some_and(|c| c.len() == 1), "{j:?}");
    let prompt_tokens = j.at(&["usage", "prompt_tokens"]).and_then(Json::as_i64).unwrap_or(0);
    let completion = j.at(&["usage", "completion_tokens"]).and_then(Json::as_i64).unwrap_or(-1);
    assert!(prompt_tokens > 10, "the picture's image tokens are in the prompt: {j:?}");
    assert!((1..=3).contains(&completion), "{j:?}");

    // A broken data URL is a 400 with the reason.
    let (st, j) = http(port, "/v1/chat/completions", &run, &ask("data:image/png;base64,@@@"));
    assert_eq!(st, 400);
    assert!(j.to_compact().contains("base64"), "{j:?}");

    // A local path: refused without the files scope, answered with it.
    let file = dir.join("pic.png");
    std::fs::write(&file, &png).expect("write");
    let path = file.to_string_lossy().to_string();
    let (st, j) = http(port, "/v1/chat/completions", &run, &ask(&path));
    assert_eq!(st, 400);
    assert!(j.to_compact().contains("files scope"), "{j:?}");
    let (st, j) = http(port, "/v1/chat/completions", &run, &ask(&format!("file://{path}")));
    assert_eq!(st, 400, "file:// URLs need the scope too: {j:?}");
    let (st, j) = http(port, "/v1/chat/completions", &files, &ask(&path));
    assert_eq!(st, 200, "{j:?}");
    // Web URLs are never fetched.
    let (st, j) = http(port, "/v1/chat/completions", &files, &ask("https://example.com/a.png"));
    assert_eq!(st, 400);
    assert!(j.to_compact().contains("data URL"), "{j:?}");
    drop(server);
    let _ = std::fs::remove_dir_all(&dir);
}
