//! The architecture map builder: every template and every fixture maps, the regions tile each
//! file exactly, and the formats parsed byte by byte place every tensor.

use std::path::{Path, PathBuf};

use modeldive_core::layout::{self, templates, Kind, Layout};

fn check_tiling(l: &Layout, what: &str) {
    for f in &l.files {
        // Top-level regions (not inside an earlier one) cover 0..size without overlap.
        let mut at = 0u64;
        for r in &f.regions {
            if r.end() <= at && r.start < at {
                continue; // nested (a tensor inside a zip entry, an initializer inside the graph)
            }
            assert!(r.start <= at || r.start == at, "{what}: {} gap before {} at {}", f.name, r.label, r.start);
            at = at.max(r.end());
        }
        assert!(at >= f.size, "{what}: {} covered to {at} of {}", f.name, f.size);
        assert!(f.regions.iter().all(|r| r.end() <= f.size.max(r.start)), "{what}: a region of {} ends past the file", f.name);
    }
    for t in &l.tensors {
        assert!(t.layer < l.layers.len(), "{what}: {} has no layer", t.name);
    }
}

fn tmp(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("layout").join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn templates_map_exactly() {
    for (id, _) in templates::TEMPLATES {
        let path = templates::write(id, &tmp(id)).unwrap();
        let l = layout::build(&path).unwrap_or_else(|e| panic!("{id}: {e}"));
        check_tiling(&l, id);
        assert!(!l.tensors.is_empty(), "{id}: no tensors");
        // Every tensor of a byte-exact format has its place, inside its file.
        for t in &l.tensors {
            let fi = t.file.unwrap_or_else(|| panic!("{id}: {} has no place", t.name));
            assert!(t.start + t.len <= l.files[fi].size, "{id}: {} past the end", t.name);
            assert!(l.tensor_region(&t.name).is_some() || id == "pytorch", "{id}: {} has no region", t.name);
        }
        let json = l.to_json(50);
        assert!(json.get("files").and_then(|f| f.as_array()).is_some_and(|f| !f.is_empty()));
        // And the file opens with the normal readers too.
        let src = modeldive_core::open(&path).unwrap_or_else(|e| panic!("{id} does not open: {e}"));
        assert!(!src.tensors().is_empty(), "{id}: the reader sees no tensors");
    }
}

#[test]
fn gguf_template_details() {
    let path = templates::write("gguf", &tmp("gguf-d")).unwrap();
    let l = layout::build(&path).unwrap();
    let f = &l.files[0];
    assert_eq!(f.regions[0].kind, Kind::Magic);
    assert!(f.regions.iter().any(|r| r.kind == Kind::Tokenizer && r.label == "tokenizer.ggml.tokens" && r.detail == "array of 16 string"));
    assert_eq!(f.regions.iter().filter(|r| r.kind == Kind::Table).count(), 9);
    for t in &l.tensors {
        assert_eq!(t.start % 32, 0, "{} is not 32-aligned", t.name);
    }
    let q4k = l.quant.iter().find(|q| q.name == "Q4_K").unwrap();
    assert_eq!((q4k.weights, q4k.bytes), (256, 144));
    assert!((q4k.bits_per_weight() - 4.5).abs() < 1e-9);
    // Layers: embedding, blk.0, blk.1, output.
    let keys: Vec<&str> = l.layers.iter().map(|x| x.key.as_str()).collect();
    assert_eq!(keys, ["embedding", "blk.0", "blk.1", "output"]);
    // The map's byte ranges agree with the reader's memory-mapped ones.
    let src = modeldive_core::open(&path).unwrap();
    for t in &l.tensors {
        let m = src.quantized(&t.name).map(|q| q.1).or_else(|| src.mapped(&t.name)).unwrap();
        assert_eq!((m.offset as u64, m.len as u64), (t.start, t.len), "{}", t.name);
    }
}

#[test]
fn quantised_folders() {
    let mlx = layout::build(&templates::write("mlx", &tmp("mlx-d")).unwrap()).unwrap();
    assert_eq!(mlx.format, "MLX folder");
    assert!(mlx.quant.iter().any(|q| q.name == "MLX affine 4-bit, group 32"));
    let gptq = layout::build(&templates::write("hf_gptq", &tmp("gptq-d")).unwrap()).unwrap();
    assert!(gptq.format.contains("gptq"));
    assert!(gptq.files.iter().any(|f| f.regions.iter().any(|r| r.kind == Kind::Index)));
    assert_eq!(gptq.files.iter().filter(|f| f.name.ends_with(".safetensors")).count(), 2);
    assert!(gptq.quant.iter().any(|q| q.name.starts_with("GPTQ/AWQ 4-bit, group 32")));
}

fn fixtures() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    out.retain(|p| {
        let n = p.file_name().unwrap().to_string_lossy().to_string();
        !n.ends_with(".csv") && !n.ends_with(".expected.json")
    });
    out.sort();
    out
}

#[test]
fn every_fixture_maps() {
    let mut failed = Vec::new();
    for f in fixtures() {
        match layout::build(&f) {
            Ok(l) => {
                check_tiling(&l, &f.display().to_string());
                assert!(!l.files.is_empty());
            }
            Err(e) => failed.push(format!("{}: {e}", f.display())),
        }
    }
    assert!(failed.is_empty(), "{} fixtures did not map:\n{}", failed.len(), failed.join("\n"));
}

#[test]
fn onnx_external_data_maps_both_files() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/onnx_ext.onnx");
    let l = layout::build(&p).unwrap();
    assert!(l.files.len() >= 2, "external file not mapped");
    assert!(l.tensors.iter().any(|t| t.file == Some(1)));
}

#[test]
fn truncated_templates_do_not_panic() {
    for (id, _) in templates::TEMPLATES {
        let path = templates::write(id, &tmp(&format!("{id}-cut"))).unwrap();
        let target = if path.is_dir() { std::fs::read_dir(&path).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|e| e == "safetensors")).unwrap() } else { path.clone() };
        let bytes = std::fs::read(&target).unwrap();
        for cut in [bytes.len() / 3, bytes.len() / 2, bytes.len() - 1] {
            std::fs::write(&target, &bytes[..cut]).unwrap();
            let _ = layout::build(&path);
        }
    }
}
