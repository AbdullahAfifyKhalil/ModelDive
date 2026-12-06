//! The format fixtures (crates/core/tests/fixtures) as runnable networks:
//! - every fixture with expected outputs builds, runs and matches its reference library;
//! - truncated and bit-flipped copies build and run without panicking, in bounded time.

use modeldive_core::Json;
use modeldive_engine::graph::{Flow, Network, Tensor};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../core/tests/fixtures")
}

fn models() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(fixture_dir()).map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    out.retain(|p| {
        let n = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        // An OpenVINO / NCNN .bin, checkpoint data shards, Darknet weights, MXNet / Paddle params belong to another file.
        (p.is_file() || p.is_dir()) && !n.ends_with(".csv") && !n.ends_with(".expected.json") && !n.ends_with(".bin") && !n.contains(".data-") && !n.ends_with(".weights") && !n.ends_with(".params") && !n.ends_with(".pdiparams")
    });
    out.sort();
    out
}

/// A fixture's stem: the name up to the first dot, without MXNet's `-symbol` / `-NNNN` suffix.
fn stem(name: &str) -> String {
    let s = name.split('.').next().unwrap_or("");
    match s.rsplit_once('-') {
        Some((a, b)) if b == "symbol" || !b.is_empty() && b.chars().all(|c| c.is_ascii_digit()) => a.to_string(),
        _ => s.to_string(),
    }
}

fn rows(path: &Path) -> Option<Vec<Vec<f32>>> {
    let text = std::fs::read_to_string(path).ok()?;
    Some(text.lines().map(|l| l.split(',').filter_map(|v| { let v = v.trim(); if v.eq_ignore_ascii_case("nan") { Some(f32::NAN) } else { v.parse().ok() } }).collect::<Vec<f32>>()).filter(|r| !r.is_empty()).collect())
}

/// Build and run a model on its fixture input (if any): the outputs in graph order.
fn run(model: &Path, input_of: &Path, deadline: Instant) -> Result<Vec<Vec<f32>>, String> {
    let net = Network::open(model).map_err(|e| e.0)?;
    let name = model.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let dir = input_of.parent().map(Path::to_path_buf).unwrap_or_default();
    let feeds = if let Some(r) = rows(&dir.join(format!("{name}.rows.csv"))).filter(|r| !r.is_empty()) {
        let width = r[0].len();
        if r.iter().any(|x| x.len() != width) {
            return Err("ragged rows".into());
        }
        vec![(net.inputs.first().map(|p| p.name.clone()).unwrap_or_default(), Tensor::new(vec![r.len(), width], r.concat()))]
    } else if dir.join(format!("{name}.input.csv")).exists() {
        net.feed_file(&dir.join(format!("{name}.input.csv"))).map_err(|e| e.0)?
    } else {
        net.feed_text("1").map_err(|e| e.0)?
    };
    let out = net.run(feeds, &mut |_| if Instant::now() > deadline { Flow::Stop } else { Flow::Continue }).map_err(|e| e.0)?;
    Ok(net.outputs.iter().map(|o| out.get(&o.name).map(|t| t.data.clone()).unwrap_or_default()).collect())
}

#[test]
fn fixtures_match_their_reference() {
    let mut checked = 0;
    for m in models() {
        let name = m.file_name().unwrap().to_string_lossy().to_string();
        let Ok(text) = std::fs::read_to_string(fixture_dir().join(format!("{name}.expected.json"))) else { continue };
        let exp = Json::parse(&text).unwrap();
        let Some(want) = exp.get("outputs").and_then(Json::as_array) else { continue };
        let got = run(&m, &m, Instant::now() + Duration::from_secs(60)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let tol = exp.get("tolerance").and_then(Json::as_f64);
        for (i, w) in want.iter().enumerate() {
            // `null`: an output with no numeric reference (string class labels).
            if matches!(w, Json::Null) {
                continue;
            }
            let w: Vec<f64> = w.as_array().unwrap_or(&[]).iter().filter_map(Json::as_f64).collect();
            let g = got.get(i).unwrap_or_else(|| panic!("{name}: output {i} missing"));
            assert_eq!(g.len(), w.len(), "{name}: output {i} length");
            for (k, (a, b)) in g.iter().zip(&w).enumerate() {
                let d = (*a as f64 - b).abs();
                let ok = match tol { Some(t) => d <= t + 1e-6, None => d / b.abs().max(1.0) <= 1e-4 };
                assert!(ok, "{name}: output {i}[{k}] = {a}, reference {b}");
            }
        }
        checked += 1;
    }
    assert!(checked >= 10, "only {checked} fixtures with outputs");
}

fn copy_dir(from: &Path, to: &Path) {
    let _ = std::fs::remove_dir_all(to);
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if src.is_dir() {
            copy_dir(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
}

fn files_in(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).map(|r| r.flatten().collect::<Vec<_>>()).unwrap_or_default() {
        let p = e.path();
        if p.is_dir() {
            out.extend(files_in(&p));
        } else {
            out.push(p);
        }
    }
    out.sort();
    out
}

#[test]
fn tflite_split_and_log_softmax_lower() {
    let net = Network::open(&fixture_dir().join("tflite_split.tflite")).unwrap();
    let ops: Vec<&str> = net.nodes.iter().map(|n| n.op.as_str()).collect();
    assert!(ops.contains(&"Split") && ops.contains(&"LogSoftmax"), "{ops:?}");
}

#[test]
fn mutated_fixtures_build_and_run_without_panics() {
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("run_mutations");
    std::fs::create_dir_all(&tmp).unwrap();
    for f in models() {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let stem = stem(&name);
        // Companion files (the .bin of an OpenVINO .xml, checkpoint shards, a Caffe prototxt, MXNet params) sit beside the copy.
        for e in std::fs::read_dir(fixture_dir()).unwrap().flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n != name && self::stem(&n) == stem && !n.ends_with(".csv") && !n.ends_with(".expected.json") && e.path().is_file() {
                std::fs::copy(e.path(), tmp.join(&n)).unwrap();
            }
        }
        if f.is_dir() {
            // A model folder: mutate the files inside a copy.
            let copy = tmp.join(&name);
            copy_dir(&f, &copy);
            for inner in files_in(&f) {
                let rel = inner.strip_prefix(&f).unwrap().to_path_buf();
                let bytes = std::fs::read(&inner).unwrap();
                let mut seed = 0x2545f4914f6cdd1du64 ^ bytes.len() as u64;
                let mut cases: Vec<Vec<u8>> = [0usize, 10, 60, 99].iter().map(|frac| bytes[..bytes.len() * frac / 100].to_vec()).collect();
                for _ in 0..10 {
                    let mut m = bytes.clone();
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if !m.is_empty() {
                        let span = if seed.is_multiple_of(2) { m.len().min(1024) } else { m.len() };
                        let at = (seed as usize >> 3) % span;
                        m[at] ^= 1 << (seed % 8);
                    }
                    cases.push(m);
                }
                for case in cases {
                    std::fs::write(copy.join(&rel), &case).unwrap();
                    let started = Instant::now();
                    let _ = run(&copy, &f, started + Duration::from_secs(2));
                    assert!(started.elapsed() < Duration::from_secs(20), "{name}: a mutated copy took {:?}", started.elapsed());
                }
                std::fs::write(copy.join(&rel), &bytes).unwrap();
            }
            continue;
        }
        let bytes = std::fs::read(&f).unwrap();
        // The mutated copy keeps the name, and its inputs sit beside it.
        for side in ["input.csv", "rows.csv"] {
            let s = fixture_dir().join(format!("{name}.{side}"));
            if s.exists() {
                std::fs::copy(&s, tmp.join(format!("{name}.{side}"))).unwrap();
            }
        }
        let target = tmp.join(&name);
        let mut seed = 0x2545f4914f6cdd1du64 ^ bytes.len() as u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut cases: Vec<Vec<u8>> = [0usize, 3, 10, 30, 60, 90, 99].iter().map(|frac| bytes[..bytes.len() * frac / 100].to_vec()).collect();
        for _ in 0..30 {
            let mut m = bytes.clone();
            for _ in 0..1 + (next() % 6) as usize {
                let span = if next() % 2 == 0 { m.len().min(1024) } else { m.len() };
                if span > 0 {
                    let at = (next() as usize) % span;
                    m[at] ^= 1 << (next() % 8);
                }
            }
            cases.push(m);
        }
        for case in cases {
            std::fs::write(&target, &case).unwrap();
            let started = Instant::now();
            let _ = run(&target, &target, started + Duration::from_secs(2));
            assert!(started.elapsed() < Duration::from_secs(20), "{name}: a mutated copy took {:?}", started.elapsed());
        }
    }
}

/// Shape constants come from the file: an op asked for a huge output refuses with a typed
/// error instead of allocating (or aborting on) gigabytes.
#[test]
fn hostile_shape_constants_are_refused() {
    use modeldive_engine::graph::{Family, Node, Port};
    use std::collections::HashMap;
    use std::sync::Arc;
    let big = 1usize << 20;
    let t = |shape: Vec<usize>, data: Vec<f32>| Arc::new(Tensor::new(shape, data));
    let cases: Vec<(&str, Vec<&str>, Vec<(&str, Arc<Tensor>)>, Json)> = vec![
        ("ConstantOfShape", vec!["s"], vec![("s", t(vec![3], vec![big as f32, big as f32, 4.0]))], Json::object()),
        ("Expand", vec!["x", "s"], vec![("s", t(vec![3], vec![big as f32, big as f32, 1.0]))], Json::object()),
        ("Tile", vec!["x", "s"], vec![("s", t(vec![1], vec![1e12]))], Json::object()),
        ("Range", vec!["a", "b", "c"], vec![("a", t(vec![], vec![0.0])), ("b", t(vec![], vec![1e12])), ("c", t(vec![], vec![1.0]))], Json::object()),
        ("Pad", vec!["x", "s"], vec![("s", t(vec![2], vec![0.0, 1e12]))], Json::object()),
        ("Resize", vec!["x", "", "s"], vec![("s", t(vec![1], vec![1e9]))], Json::object()),
        ("OneHot", vec!["x", "d", "v"], vec![("d", t(vec![], vec![1e12])), ("v", t(vec![2], vec![0.0, 1.0]))], Json::object()),
    ];
    for (op, ins, weights, attrs) in cases {
        let port = |n: &str| Port { name: n.into(), dims: vec![Some(1)], integer: false };
        let net = Network {
            nodes: vec![Node::new("n", op, &ins, &["y"], attrs)],
            weights: weights.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            inputs: vec![port("x")],
            outputs: vec![port("y")],
            family: Family::Other,
            params: 0,
            census: Vec::new(),
            origin: String::new(),
            labels: Vec::new(),
            feature_names: Vec::new(),
            vocab: Vec::new(),
            embedding: None,
            opset: 17,
            dtypes: HashMap::new(),
            torch: None,
        };
        let r = net.run(vec![("x".to_string(), Tensor::new(vec![1], vec![1.0]))], &mut |_| Flow::Continue);
        let e = r.err().unwrap_or_else(|| panic!("{op}: a huge shape constant ran"));
        assert!(e.0.contains("limit") || e.0.contains("does not end"), "{op}: {}", e.0);
    }
}
