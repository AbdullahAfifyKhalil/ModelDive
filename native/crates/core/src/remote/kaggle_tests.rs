//! A loopback stand-in for Kaggle's API (`/api/v1`) and its storage, with fake credentials, so
//! the authenticated flows are tested without an account: Basic auth reaches the API host and
//! never the storage host, dataset files download (and resume) into kagglehub's layout, a model
//! opens as a stub folder whose weights are read by range, a licence gate and unaccepted
//! competition rules come back as clear errors, and nothing works without credentials where
//! Kaggle needs them.

use super::super::kaggle::{self, Credentials, Kind};
use super::super::*;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex as M};

const USER: &str = "testuser";
const KEY: &str = "fakekey0123456789";

#[derive(Default)]
struct Seen {
    /// (path, authorization header) of every request.
    log: Vec<(String, Option<String>)>,
}

fn serve(files: Vec<(String, Vec<u8>)>, seen: Arc<M<Seen>>) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = l.local_addr().map(|a| a.port()).unwrap_or(0);
    let files = Arc::new(files);
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let (files, seen) = (files.clone(), seen.clone());
            std::thread::spawn(move || {
                let mut r = BufReader::new(match s.try_clone() { Ok(c) => c, Err(_) => return });
                let mut line = String::new();
                let _ = r.read_line(&mut line);
                let target = line.split_whitespace().nth(1).unwrap_or("/").to_string();
                let (mut range, mut auth, mut host) = (None, None, String::new());
                loop {
                    let mut h = String::new();
                    if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
                        break;
                    }
                    let low = h.to_lowercase();
                    if let Some(v) = low.strip_prefix("range: bytes=") {
                        let (a, b) = v.trim().split_once('-').unwrap_or(("0", ""));
                        range = Some((a.parse::<u64>().unwrap_or(0), b.parse::<u64>().ok()));
                    }
                    if low.starts_with("authorization:") {
                        auth = Some(h.split_once(':').map(|x| x.1.trim().to_string()).unwrap_or_default());
                    }
                    if let Some(v) = low.strip_prefix("host:") {
                        host = v.trim().to_string();
                    }
                }
                seen.lock().unwrap().log.push((format!("{host}{target}"), auth.clone()));
                let mut s = s;
                let reply = |s: &mut std::net::TcpStream, status: &str, extra: &str, body: &[u8]| {
                    let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n", body.len());
                    let _ = s.write_all(body);
                };
                let json = |s: &mut std::net::TcpStream, body: &str| reply(s, "200 OK", "Content-Type: application/json\r\n", body.as_bytes());
                let good = auth.as_deref() == Some(&format!("Basic {}", crate::datasets::base64(format!("{USER}:{KEY}").as_bytes())));
                let path = target.split('?').next().unwrap_or("").to_string();
                if let Some(name) = path.strip_prefix("/storage/") {
                    let Some((_, bytes)) = files.iter().find(|(n, _)| n == name) else { return reply(&mut s, "404 Not Found", "", b"") };
                    match range {
                        Some((a, b)) if (a as usize) < bytes.len() => {
                            let b = b.unwrap_or(bytes.len() as u64 - 1).min(bytes.len() as u64 - 1);
                            reply(&mut s, "206 Partial Content", &format!("Content-Range: bytes {a}-{b}/{}\r\nETag: \"etag-{name}\"\r\n", bytes.len()), &bytes[a as usize..=b as usize]);
                        }
                        Some(_) => reply(&mut s, "416 Range Not Satisfiable", "", b""),
                        None => reply(&mut s, "200 OK", &format!("ETag: \"etag-{name}\"\r\n"), bytes),
                    }
                    return;
                }
                let Some(api) = path.strip_prefix("/api/v1/") else { return reply(&mut s, "404 Not Found", "", b"") };
                let redirect = |s: &mut std::net::TcpStream, name: &str| reply(s, "302 Found", &format!("Location: http://localhost:{port}/storage/{name}?X-Goog-Signature=abc\r\n"), b"");
                let denied = |s: &mut std::net::TcpStream| reply(s, "401 Unauthorized", "Content-Type: application/json\r\n", br#"{"code":401,"message":"Unauthenticated"}"#);
                let forbidden = |s: &mut std::net::TcpStream| reply(s, "403 Forbidden", "Content-Type: application/json\r\n", br#"{"code":403,"message":"Permission denied on resource (or it may not exists)."}"#);
                match api {
                    "datasets/list" => json(&mut s, r#"[{"ref":"t/d","title":"Test data","totalBytes":40,"licenseName":"CC0: Public Domain","currentVersionNumber":3,"voteCount":2}]"#),
                    "datasets/view/t/d" => json(&mut s, r#"{"ref":"t/d","title":"Test data","subtitle":"Two columns","description":"A **small** table.","licenseName":"CC0: Public Domain","totalBytes":40,"currentVersionNumber":3,"versions":[{"versionNumber":3,"creationDate":"2026-01-02T00:00:00Z","versionNotes":"third"},{"versionNumber":2,"creationDate":"2025-01-02T00:00:00Z"}]}"#),
                    "datasets/list/t/d" => json(&mut s, r#"{"datasetFiles":[{"name":"data.csv","totalBytes":31}],"nextPageToken":""}"#),
                    a if a.starts_with("datasets/download/t/d/") => redirect(&mut s, a.rsplit('/').next().unwrap_or("")),
                    "models/t/m/get" => json(&mut s, r#"{"ref":"t/m","title":"Tiny","author":"Test","instances":[{"framework":"pyTorch","slug":"tiny","versionNumber":1,"licenseName":"MIT","totalUncompressedBytes":6000064}]}"#),
                    "models/t/m/pyTorch/tiny/1/files" => {
                        let list: Vec<String> = files.iter().filter(|(n, _)| n == "config.json" || n == "model.safetensors").map(|(n, b)| format!("{{\"name\":\"{n}\",\"size\":{}}}", b.len())).collect();
                        json(&mut s, &format!("{{\"files\":[{}],\"nextPageToken\":\"\"}}", list.join(",")))
                    }
                    a if a.starts_with("models/t/m/pyTorch/tiny/1/download/") => redirect(&mut s, a.rsplit('/').next().unwrap_or("")),
                    "models/t/gated/get" => json(&mut s, r#"{"ref":"t/gated","title":"Gated","instances":[{"framework":"jax","slug":"g","versionNumber":1,"licenseName":"Custom"}]}"#),
                    "models/t/gated/jax/g/1/files" => forbidden(&mut s),
                    _ if api.starts_with("competitions/") && !good => denied(&mut s),
                    "competitions/list" => json(&mut s, r#"[{"ref":"https://www.kaggle.com/competitions/open","title":"Open one","category":"Playground","deadline":"2030-01-01T00:00:00Z","reward":"Kudos","userHasEntered":true}]"#),
                    "competitions/data/list/closed" => forbidden(&mut s),
                    "competitions/data/list/open" => json(&mut s, r#"[{"name":"train.csv","totalBytes":31}]"#),
                    "competitions/data/download/open/train.csv" => redirect(&mut s, "data.csv"),
                    _ => reply(&mut s, "404 Not Found", "", br#"{"code":404,"message":"Not found"}"#),
                }
            });
        }
    });
    port
}

#[test]
fn loopback_kaggle_with_fake_credentials() {
    let _serial = super::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!("md-kaggle-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    set_root(&dir.join("root"));
    // Never the machine's own credentials or caches.
    std::env::set_var("KAGGLE_CONFIG_DIR", dir.join("no-config"));
    std::env::remove_var("KAGGLE_USERNAME");
    std::env::remove_var("KAGGLE_KEY");
    std::env::set_var("KAGGLEHUB_CACHE", dir.join("kagglehub"));
    let csv = b"a,b\n1,2\n3,4\n5,6\n7,8\n9,10\n11,12\n".to_vec();
    assert_eq!(csv.len(), 31);
    let weights = super::sample_safetensors();
    let config = br#"{"model_type":"gpt2","architectures":["GPT2LMHeadModel"]}"#.to_vec();
    let seen = Arc::new(M::new(Seen::default()));
    let port = serve(vec![("data.csv".into(), csv.clone()), ("config.json".into(), config), ("model.safetensors".into(), weights.clone())], seen.clone());
    std::env::set_var("MODELDIVE_KAGGLE_ENDPOINT", format!("http://127.0.0.1:{port}/api/v1"));

    // Without credentials: public metadata works, competitions say what is missing.
    kaggle::set_app_credentials(None);
    assert!(kaggle::credentials().is_none());
    let hits = kaggle::search_datasets("test", "hottest", "csv", "all", None, None, 1).expect("public search");
    assert_eq!(hits[0].handle, "t/d");
    let e = kaggle::search_competitions("x").expect_err("needs credentials");
    assert!(matches!(&e, RemoteError::Unauthorized(m) if m.starts_with("kaggle:credentials")), "{e:?}");
    assert!(e.to_string().contains("Kaggle needs your username and API key"), "{e}");

    // kaggle.json in KAGGLE_CONFIG_DIR is read (read only).
    std::fs::create_dir_all(dir.join("no-config")).unwrap();
    std::fs::write(dir.join("no-config/kaggle.json"), format!("{{\"username\":\"{USER}\",\"key\":\"{KEY}\"}}")).unwrap();
    assert_eq!(kaggle::credentials_source(), Some("kaggle.json"));
    std::fs::remove_file(dir.join("no-config/kaggle.json")).unwrap();
    // Environment next, the app's own entry first.
    std::env::set_var("KAGGLE_USERNAME", "envuser");
    std::env::set_var("KAGGLE_KEY", "envkey");
    assert_eq!(kaggle::credentials().map(|c| c.0.username), Some("envuser".into()));
    std::env::remove_var("KAGGLE_USERNAME");
    std::env::remove_var("KAGGLE_KEY");
    kaggle::set_app_credentials(Credentials::new(USER, KEY));
    assert_eq!(kaggle::credentials_source(), Some("app"));

    // Dataset page, then its file into the app's working folder, then a kept kagglehub copy.
    let info = kaggle::dataset_info("t/d", None).expect("dataset page");
    assert_eq!((info.version, info.versions.len(), info.license.as_str(), info.files.len()), (3, 2, "CC0: Public Domain", 1));
    let spec = kaggle::parse("kaggle://datasets/t/d").unwrap();
    let got = kaggle::fetch_for_datasets(&spec, 3, &info.files, false, &|_, _| {}).expect("fetch");
    assert_eq!(std::fs::read(&got).unwrap(), csv);
    let root_canon = std::fs::canonicalize(dir.join("root")).unwrap_or_else(|_| dir.join("root"));
    let got_canon = std::fs::canonicalize(&got).unwrap_or_else(|_| got.clone());
    assert!(got_canon.starts_with(&root_canon), "{got:?} not in {root_canon:?}");
    let ds = crate::datasets::open(&got, 100).expect("Datasets tab reads it");
    assert_eq!(ds.rows.len(), 6);
    // Resume: a partial download continues from where it stopped.
    let kept_dir = kaggle::layout_dir(&dir.join("kagglehub"), &spec, 3);
    std::fs::create_dir_all(&kept_dir).unwrap();
    std::fs::write(kept_dir.join("data.csv.part"), &csv[..10]).unwrap();
    std::fs::remove_file(&got).unwrap();
    let kept = kaggle::keep(&spec, 3, &info.files, &|_, _, _| {}).expect("keep");
    assert_eq!(kept, kept_dir);
    assert_eq!(std::fs::read(kept.join("data.csv")).unwrap(), csv);
    assert!(dir.join("kagglehub/datasets/t/d/versions/3.complete").is_file());
    assert_eq!(kaggle::local_copy(&spec, 3), Some(kept_dir.clone()));
    // A ranged preview of the first bytes, cut at a line end.
    let (head, size) = kaggle::head(&kaggle::download_url(&spec, 3, "data.csv"), kaggle::Gate::None, 12).expect("head");
    assert_eq!((head.as_slice(), size), (&b"a,b\n1,2\n3,4\n"[..], 31));

    // A model variation: stub folder, header-only open, weights by range.
    let minfo = kaggle::model_info("t/m").expect("model page");
    assert_eq!((minfo.instances[0].framework.as_str(), minfo.instances[0].license.as_str()), ("pyTorch", "MIT"));
    let mspec = kaggle::parse("kaggle:t/m/PyTorch/tiny").unwrap();
    reset_stats(weights.len() as u64);
    let path = kaggle::open_spec(&mspec, &|_, _| {}).expect("open model");
    assert!(kaggle::is_kaggle_stub(&path));
    let source = crate::open(&path).expect("reader");
    assert_eq!(source.tensors().len(), 2);
    assert_eq!(source.read("a").expect("a").data, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let (fetched, _, _, _) = stats();
    assert!(fetched < weights.len() as u64, "fetched {fetched} of {}", weights.len());
    let kept_model = kaggle::keep_stub(&path, &|_, _, _| {}).expect("keep model");
    assert_eq!(kept_model, dir.join("kagglehub/models/t/m/pyTorch/tiny/1"));
    assert_eq!(std::fs::read(kept_model.join("model.safetensors")).unwrap(), weights);
    // Now the kept copy opens as a plain folder.
    assert_eq!(kaggle::open_spec(&mspec, &|_, _| {}).expect("local"), kept_model);

    // Gates.
    let e = kaggle::instance_files("t/gated", "jax", "g", 1).expect_err("licence");
    assert!(matches!(&e, RemoteError::Gated(m) if m.starts_with("kaggle:licence")), "{e:?}");
    assert!(e.to_string().contains("licence"), "{e}");
    let e = kaggle::competition_files("closed").expect_err("rules");
    assert!(matches!(&e, RemoteError::Gated(m) if m.starts_with("kaggle:rules")), "{e:?}");
    let comps = kaggle::search_competitions("").expect("with credentials");
    assert_eq!((comps[0].slug.as_str(), comps[0].entered), ("open", true));
    let cspec = kaggle::parse("kaggle://competitions/open").unwrap();
    assert_eq!(cspec.kind, Kind::Competition);
    let cpath = kaggle::open_spec(&cspec, &|_, _| {}).expect("competition data");
    assert_eq!(std::fs::read(cpath).unwrap(), csv);

    // Credentials went to the API host only, never to storage.
    let log = seen.lock().unwrap().log.clone();
    let api_with = log.iter().filter(|(p, a)| p.contains("/api/v1/") && a.is_some()).count();
    let storage: Vec<_> = log.iter().filter(|(p, _)| p.contains("/storage/")).collect();
    assert!(api_with > 5, "{log:?}");
    assert!(!storage.is_empty());
    assert!(storage.iter().all(|(p, a)| a.is_none() && p.starts_with("localhost")), "{storage:?}");

    kaggle::set_app_credentials(None);
    std::env::remove_var("MODELDIVE_KAGGLE_ENDPOINT");
    std::env::remove_var("KAGGLEHUB_CACHE");
    std::env::remove_var("KAGGLE_CONFIG_DIR");
    let _ = std::fs::remove_dir_all(&dir);
}
