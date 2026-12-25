//! A loopback stand-in for the Hub (API + range-serving `resolve/`), so these tests need no
//! internet: open a repository header-only, read one tensor, hit the cache, open offline, refuse
//! a gated repository, cancel a fetch.

use super::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

/// A safetensors file with two f32 tensors: "a" (2×3) and "big" (1 500 000 values).
pub fn sample_safetensors() -> Vec<u8> {
    let big = 1_500_000usize;
    let header = format!("{{\"a\":{{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]}},\"big\":{{\"dtype\":\"F32\",\"shape\":[{big}],\"data_offsets\":[24,{}]}}}}", 24 + big * 4);
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for i in 0..6 {
        out.extend_from_slice(&(i as f32).to_le_bytes());
    }
    for i in 0..big {
        out.extend_from_slice(&((i % 97) as f32 * 0.5).to_le_bytes());
    }
    out
}

struct Served {
    files: Vec<(String, Vec<u8>)>,
    gated: bool,
}

fn serve(state: Served) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = l.local_addr().map(|a| a.port()).unwrap_or(0);
    let state = std::sync::Arc::new(state);
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let state = state.clone();
            std::thread::spawn(move || {
                let mut r = BufReader::new(match s.try_clone() { Ok(c) => c, Err(_) => return });
                let mut line = String::new();
                let _ = r.read_line(&mut line);
                let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
                let mut range = None;
                loop {
                    let mut h = String::new();
                    if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = h.to_lowercase().strip_prefix("range: bytes=") {
                        let (a, b) = v.trim().split_once('-').unwrap_or(("0", ""));
                        range = Some((a.parse::<u64>().unwrap_or(0), b.parse::<u64>().ok()));
                    }
                }
                let mut s = s;
                let reply = |s: &mut std::net::TcpStream, status: &str, extra: &str, body: &[u8]| {
                    let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n", body.len());
                    let _ = s.write_all(body);
                };
                if state.gated {
                    reply(&mut s, "403 Forbidden", "X-Error-Code: GatedRepo\r\n", b"{\"error\":\"Access to model t/g is restricted.\"}");
                    return;
                }
                if path.starts_with("/api/models/t/m/revision/") {
                    let sib: Vec<String> = state.files.iter().map(|(n, b)| format!("{{\"rfilename\":\"{n}\",\"size\":{},\"blobId\":\"b{}\"}}", b.len(), b.len())).collect();
                    let body = format!("{{\"id\":\"t/m\",\"sha\":\"0123abcd\",\"pipeline_tag\":\"text-generation\",\"library_name\":\"transformers\",\"tags\":[\"license:mit\"],\"siblings\":[{}]}}", sib.join(","));
                    reply(&mut s, "200 OK", "Content-Type: application/json\r\n", body.as_bytes());
                    return;
                }
                let Some(name) = path.split("/resolve/").nth(1).and_then(|r| r.split_once('/')).map(|(_, n)| n.to_string()) else {
                    reply(&mut s, "404 Not Found", "", b"{\"error\":\"nope\"}");
                    return;
                };
                let Some((_, bytes)) = state.files.iter().find(|(n, _)| *n == name) else {
                    reply(&mut s, "404 Not Found", "", b"{}");
                    return;
                };
                match range {
                    Some((a, b)) => {
                        let b = b.unwrap_or(bytes.len() as u64 - 1).min(bytes.len() as u64 - 1);
                        let part = &bytes[a as usize..=b as usize];
                        reply(&mut s, "206 Partial Content", &format!("Content-Range: bytes {a}-{b}/{}\r\nETag: \"x\"\r\n", bytes.len()), part);
                    }
                    None => reply(&mut s, "200 OK", "", bytes),
                }
                let _ = r.read(&mut [0u8; 0]);
            });
        }
    });
    port
}

/// The remote tests share one root (the block cache is process-wide) and run one at a time.
pub(super) static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn loopback_hub_end_to_end() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("md-remote-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    set_root(&dir);
    let weights = sample_safetensors();
    let config = br#"{"model_type":"gpt2","architectures":["GPT2LMHeadModel"]}"#.to_vec();
    // PyTorch's layout before 1.6: a raw pickle, told apart by its first bytes only.
    let old = [&[0x80, 2, 0x8a, 10, 0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19, 0x2e, 0x80, 2][..], &[0u8; 80]].concat();
    let port = serve(Served { files: vec![("config.json".into(), config), ("model.safetensors".into(), weights.clone()), ("old.bin".into(), old)], gated: false });
    std::env::set_var("MODELDIVE_HUB_ENDPOINT", format!("http://127.0.0.1:{port}"));

    let info = hub::repo_info("t/m", "main").expect("info");
    assert_eq!(info.sha, "0123abcd");
    assert_eq!(info.license.as_deref(), Some("mit"));
    let chosen = hub::choose_files(&info, None);
    assert_eq!(chosen, vec!["config.json", "model.safetensors"]);
    let path = hub::materialize(&info, &chosen, &|_, _| {}).expect("materialize");
    // The type of a placeholder comes from the server's bytes, not from the empty file on disk.
    let alone = hub::materialize(&info, &["old.bin".into()], &|_, _| {}).expect("materialize");
    assert_eq!(crate::readers::file_format(&alone.join("old.bin")), Some("pytorch"));
    let path = hub::materialize(&info, &chosen, &|_, _| {}).expect("materialize");
    let _ = std::fs::remove_file(path.join("old.bin"));
    reset_stats(weights.len() as u64);
    let source = crate::open(&path).expect("open");
    assert_eq!(source.tensors().len(), 2);
    assert_eq!(source.config().get("model_type").and_then(Json::as_str), Some("gpt2"));
    let (fetched, _, _, _) = stats();
    // Header only: one block (1 MB + read-ahead) at most, much less than the file.
    assert!(fetched <= 2 * cache::BLOCK && fetched < weights.len() as u64, "fetched {fetched}");
    assert_eq!(source.read("a").expect("a").data, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let big = source.read_range("big", 1_499_990, 10).expect("tail");
    assert_eq!(big[9], ((1_499_999 % 97) as f32) * 0.5);
    // Not mapped while not streamed; mapped from RAM once streamed.
    assert!(source.mapped("big").is_none());

    let first = source.read_range("big", 0, 1_500_000).expect("whole");
    // Second open: everything from the cache.
    reset_stats(0);
    let again = crate::open(&path).expect("again");
    assert_eq!(again.read_range("big", 0, 1_500_000).expect("whole"), first);
    assert_eq!(stats().0, 0, "second read hit the network");

    // Offline: works from the cache, fails clearly for what is not cached.
    set_offline(true);
    let info2 = hub::repo_info("t/m", "main").expect("cached info");
    assert!(info2.from_cache);
    let off = crate::open(&path).expect("offline open");
    assert_eq!(off.read("a").expect("a").data[5], 5.0);
    set_offline(false);

    // Stream into memory: the mapping is the file's bytes.
    let stub = stub_folder(&path).expect("stub");
    set_stream(&stub, true);
    let streamed = crate::open(&path).expect("streamed");
    let m = streamed.mapped("a").expect("mapped");
    assert_eq!(m.bytes()[4..8], 1.0f32.to_le_bytes());
    set_stream(&stub, false);

    // Cancel: a set flag stops the fetch before it starts.
    cache().clear();
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    {
        let _g = crate::stop::install(flag);
        let r = lookup(&stub.join("model.safetensors")).expect("remote");
        let mut buf = vec![0u8; 16];
        let e = r.read_at(1000, &mut buf).expect_err("cancelled");
        assert!(e.0.contains("Cancelled"), "{e}");
    }

    // Gated repository: a typed error.
    let gport = serve(Served { files: vec![], gated: true });
    std::env::set_var("MODELDIVE_HUB_ENDPOINT", format!("http://127.0.0.1:{gport}"));
    match hub::repo_info("t/g", "main") {
        Err(RemoteError::Gated(m)) => assert!(m.contains("restricted")),
        other => panic!("expected gated, got {other:?}"),
    }
    std::env::remove_var("MODELDIVE_HUB_ENDPOINT");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A keep-alive server: many requests per connection, ranges, a chunked answer and a redirect.
fn serve_keepalive(data: std::sync::Arc<Vec<u8>>, conns: std::sync::Arc<std::sync::atomic::AtomicU64>) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = l.local_addr().map(|a| a.port()).unwrap_or(0);
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            conns.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let data = data.clone();
            std::thread::spawn(move || {
                let mut r = BufReader::new(match s.try_clone() { Ok(c) => c, Err(_) => return });
                let mut s = s;
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
                    let mut range = None;
                    loop {
                        let mut h = String::new();
                        if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                            break;
                        }
                        if let Some(v) = h.to_lowercase().strip_prefix("range: bytes=") {
                            let (a, b) = v.trim().split_once('-').unwrap_or(("0", "0"));
                            range = Some((a.parse::<usize>().unwrap_or(0), b.parse::<usize>().unwrap_or(0)));
                        }
                    }
                    if path == "/chunked" {
                        let _ = write!(s, "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
                    } else if path == "/moved" {
                        let _ = write!(s, "HTTP/1.1 302 Found\r\nLocation: /file\r\nContent-Length: 0\r\n\r\n");
                    } else if let Some((a, b)) = range {
                        let b = b.min(data.len() - 1);
                        let _ = write!(s, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {a}-{b}/{}\r\nContent-Length: {}\r\n\r\n", data.len(), b + 1 - a);
                        let _ = s.write_all(&data[a..=b]);
                    } else {
                        let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", data.len());
                        let _ = s.write_all(&data);
                    }
                }
            });
        }
    });
    port
}

#[test]
fn native_client_keeps_connections_and_streams_in_parallel() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("md-remote-test-{}", std::process::id()));
    set_root(&dir);
    let data: Vec<u8> = (0..(20 * cache::BLOCK as usize + 1234)).map(|i| (i * 31 % 251) as u8).collect();
    let data = std::sync::Arc::new(data);
    let conns = std::sync::Arc::new(AtomicU64::new(0));
    let port = serve_keepalive(data.clone(), conns.clone());
    let base = format!("http://127.0.0.1:{port}");
    let before = http::NATIVE_REQUESTS.load(Ordering::Relaxed);
    for i in 0..5u64 {
        let mut g = http::Get::new(&format!("{base}/file"));
        g.range = Some((i * 100, i * 100 + 99));
        let r = http::get(&g).expect("range");
        assert_eq!(r.status, 206);
        assert_eq!(r.body, data[(i * 100) as usize..(i * 100 + 100) as usize]);
    }
    assert_eq!(conns.load(Ordering::Relaxed), 1, "five ranges should share one connection");
    let c = http::get(&http::Get::new(&format!("{base}/chunked"))).expect("chunked");
    assert_eq!(c.body, b"hello world");
    let mut g = http::Get::new(&format!("{base}/moved"));
    g.range = Some((0, 9));
    let m = http::get(&g).expect("redirect");
    assert_eq!(m.body, data[..10]);
    assert!(m.effective_url.ends_with("/file"));
    assert!(http::NATIVE_REQUESTS.load(Ordering::Relaxed) >= before + 7);
    // A whole file over several connections at once, with nothing fetched twice.
    let f = RemoteFile::new(&format!("{base}/file"), data.len() as u64, "ka-test", "file");
    let fetched0 = STATS.fetched.load(Ordering::Relaxed);
    let all = f.read_all(&|_, _| {}).expect("read_all");
    assert_eq!(all.as_slice(), data.as_slice());
    let fetched = STATS.fetched.load(Ordering::Relaxed) - fetched0;
    assert!(fetched <= data.len() as u64 + 8 * cache::BLOCK, "fetched {fetched}");
    assert!(conns.load(Ordering::Relaxed) >= 2, "parallel parts use more than one connection");
}

#[path = "kaggle_tests.rs"]
mod kaggle_tests;
