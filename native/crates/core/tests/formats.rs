//! Every fixture in tests/fixtures opens, and truncated or bit-flipped copies never panic.

use std::path::{Path, PathBuf};

fn fixtures() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    out.retain(|p| {
        let n = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        (p.is_file() || p.is_dir()) && !n.ends_with(".csv") && !n.ends_with(".expected.json")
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

/// Files that belong with a fixture (an OpenVINO .bin, checkpoint shards, a Caffe prototxt, Darknet
/// weights, MXNet params): the same stem.
fn siblings(f: &Path) -> Vec<PathBuf> {
    let name = f.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let st = stem(&name);
    fixtures().into_iter().filter(|p| p != f && p.is_file() && p.file_name().is_some_and(|n| stem(&n.to_string_lossy()) == st)).collect()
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

/// Open a file and touch everything a view would: tensors, values, metadata, graph.
fn exercise(path: &Path) -> Result<usize, String> {
    let source = modeldive_core::open(path).map_err(|e| e.0)?;
    let _ = source.metadata();
    let _ = source.extras();
    let _ = source.graph();
    for t in source.tensors() {
        if t.readable && t.numel() < 1 << 22 {
            let _ = source.read(&t.name);
        }
    }
    Ok(source.tensors().len())
}

#[test]
fn fixtures_open() {
    let files = fixtures();
    assert!(!files.is_empty(), "no fixtures");
    for f in &files {
        let source = modeldive_core::open(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        assert_ne!(source.format(), "unknown", "{} was not identified", f.display());
        exercise(f).unwrap();
        // Feature names and class labels the reference library reports, when the file stores them.
        let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let Ok(text) = std::fs::read_to_string(f.with_file_name(format!("{name}.expected.json"))) else { continue };
        let Ok(expected) = modeldive_core::Json::parse(&text) else { continue };
        let extras = source.extras();
        for key in ["feature_names", "class_labels"] {
            if let Some(want) = expected.get(key) {
                assert_eq!(extras.get(key), Some(want), "{}: {key}", f.display());
            }
        }
    }
}

#[test]
fn mutated_fixtures_do_not_panic() {
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("mutations");
    std::fs::create_dir_all(&tmp).unwrap();
    for f in fixtures() {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        for s in siblings(&f) {
            std::fs::copy(&s, tmp.join(s.file_name().unwrap())).unwrap();
        }
        // A model folder: mutate each of its files in a copy of the folder.
        if f.is_dir() {
            let copy = tmp.join(&name);
            copy_dir(&f, &copy);
            for inner in files_in(&f) {
                let rel = inner.strip_prefix(&f).unwrap().to_path_buf();
                let bytes = std::fs::read(&inner).unwrap();
                let mut seed = 0x9e3779b97f4a7c15u64 ^ bytes.len() as u64;
                let mut cases: Vec<Vec<u8>> = [0usize, 5, 34, 89].iter().map(|frac| bytes[..bytes.len() * frac / 100].to_vec()).collect();
                for _ in 0..12 {
                    let mut m = bytes.clone();
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if !m.is_empty() {
                        let span = if seed.is_multiple_of(2) { m.len().min(512) } else { m.len() };
                        let at = (seed as usize >> 3) % span;
                        m[at] ^= 1 << (seed % 8);
                    }
                    cases.push(m);
                }
                for case in cases {
                    std::fs::write(copy.join(&rel), &case).unwrap();
                    let _ = exercise(&copy);
                }
                std::fs::write(copy.join(&rel), &bytes).unwrap();
            }
            continue;
        }
        let bytes = std::fs::read(&f).unwrap();
        let target = tmp.join(&name);
        let mut seed = 0x9e3779b97f4a7c15u64 ^ bytes.len() as u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut cases: Vec<Vec<u8>> = Vec::new();
        for frac in [0usize, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 99] {
            cases.push(bytes[..bytes.len() * frac / 100].to_vec());
        }
        for _ in 0..60 {
            let mut m = bytes.clone();
            for _ in 0..1 + (next() % 8) as usize {
                // Bias towards the header, where the structure lives.
                let span = if next() % 2 == 0 { m.len().min(512) } else { m.len() };
                if span > 0 {
                    let at = (next() as usize) % span;
                    m[at] ^= 1 << (next() % 8);
                }
            }
            cases.push(m);
        }
        for (k, case) in cases.into_iter().enumerate() {
            if std::env::var_os("MODELDIVE_MUTATION_TRACE").is_some() {
                eprintln!("{name} case {k}");
            }
            std::fs::write(&target, &case).unwrap();
            let _ = exercise(&target);
        }
    }
}

#[test]
fn unknown_files_get_a_preview() {
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("unknown.xyz");
    std::fs::write(&tmp, b"\x01\x02hello model world\x00\xff").unwrap();
    let s = modeldive_core::open(&tmp).unwrap();
    assert_eq!(s.format(), "unknown");
    assert!(s.metadata().get("hex").is_some());
    let engine = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("model.engine");
    std::fs::write(&engine, b"ftrt\x00\x00\x00\x00TensorRT version 10.3 sm_86").unwrap();
    let s = modeldive_core::open(&engine).unwrap();
    assert_eq!(s.format(), "tensorrt");
}

#[test]
fn identify_by_content() {
    use modeldive_core::readers::{identify, Identified};
    assert_eq!(identify(b"GGUF\x03\x00\x00\x00", "x.bin"), Identified::Known("gguf"));
    assert_eq!(identify(b"\x93NUMPY\x01\x00", "noext"), Identified::Known("npy"));
    assert_eq!(identify(b"\x00\x00\x00\x00TFL3", "m.lite"), Identified::Known("tflite"));
    assert_eq!(identify(b"random", "m.dat"), Identified::Unknown);
    assert_eq!(identify(b"\x00\x00\x05\x08\x01", "variables.index"), Identified::Known("tf_checkpoint"));
    assert_eq!(identify(b"\x08\x01\x12", "saved_model.pb"), Identified::Known("tf_savedmodel"));
    assert_eq!(identify(b"\x0a\x10", "frozen.pb"), Identified::Known("tf_graphdef"));
    assert_eq!(identify(b"<?xml version=\"1.0\"?>\n<net name=\"m\" version=\"11\">", "m.xml"), Identified::Known("openvino"));
    assert_eq!(identify(b"\x08\x04\x12\x10", "m.mlmodel"), Identified::Known("coreml"));
    // Content, not the file name: these sniff the same under any name.
    assert_eq!(identify(b"name: \"n\"\nlayer {\n name: \"c\"\n type: \"Convolution\"\n bottom: \"data\"\n top: \"c\"\n}", "net.txt"), Identified::Known("caffe"));
    assert_eq!(identify(b"\x0a\x01n\xa2\x06\x05\x0a\x01c\x12\x00", "m.caffemodel"), Identified::Known("caffe"));
    assert_eq!(identify(b"# yolo\n[net]\nwidth=416\n[convolutional]\nfilters=8\n", "model.txt"), Identified::Known("darknet"));
    assert_eq!(identify(b"7767517\n3 3\nInput data 0 1 data 0=4\n", "m.txt"), Identified::Known("ncnn"));
    assert_eq!(identify(&[0x12, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], "w.bin"), Identified::Known("mxnet"));
    assert_eq!(identify(b"{\n \"nodes\": [{\"op\": \"null\", \"name\": \"data\", \"inputs\": []}]", "net.json"), Identified::Known("mxnet"));
    assert_eq!(identify(b"\x0a\x20\x08\x00\x10\xff\x01", "inference.pdmodel"), Identified::Known("paddle"));
    assert_eq!(identify(b"\x0a\x20\x08\x00\x10\xff\x01", "__model__"), Identified::Known("paddle"));
}
